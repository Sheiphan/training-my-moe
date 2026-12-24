#!/usr/bin/env python
"""Our model against Hugging Face `transformers` on real weights (inference spec task 27, journal 068).

    uv run --group realmodel python scripts/hf_parity.py --hf-dir <folder> [--device cpu] [--output out.json]

The folder is any checkpoint `hf_import.load_qwen3` accepts (dense Qwen3, Granite-3.0 MoE). Both implementations are loaded from the
same files in **float32** and compared on the same token ids:

  1. logits: max |difference|, the largest logit, their ratio, and whether the argmax agrees at every position;
  2. routing (MoE only): for every layer and token, the set of experts our router picks against `transformers`'; where the sets differ,
     the gap between that token's 8th and 9th router logit, because a tie broken differently is rounding, not a bug;
  3. greedy generation: up to 24 tokens from `generate()` (contiguous cache), from the engine (paged cache, default configuration) and
     from `transformers`' `generate(do_sample=False)`, each prompt, and where they first diverge if they do. `transformers` stops at the
     model's end-of-text token (`config.json` `eos_token_id`) and keeps it; the engine is given the same id as `stop_token_ids` and must
     match exactly. `generate()` has no stop token, so when `transformers` stopped early its text is compared as a prefix;
  4. a probe that this comparison can fail: one weight of ours is nudged and the logit difference must jump above the measured floor.

PASS CRITERIA (fixed before the first run on real weights, from the tiny-model tests, whose logit error is under 1e-4):
  max |dlogit| < 1e-3 and (max |dlogit| / max |logit|) < 1e-4; argmax equal at every position; every routing difference explained by a
  gap below 1e-4; all three greedy continuations identical; the probe's difference at least 10x the floor.
Exit code 1 if any fails. float32 only: in bfloat16 token equality is not a valid test (journal 065); use `scripts/gpu_smoke.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROMPTS = [
    "The capital of France is",
    "Mixture-of-experts models route each token to a few experts, which means that",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "In 1969, the first humans landed on the Moon. The mission, called Apollo 11, was launched",
    "Q: What is 17 times 23?\nA:",
    "Once upon a time, in a small village by the sea, there lived a fisherman who",
]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hf-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--new-tokens", type=int, default=24)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)

    from transformers import AutoModelForCausalLM

    from qwenmoe.config import EngineConfig
    from qwenmoe.infer.engine import Engine
    from qwenmoe.infer.request import SamplingParams
    from qwenmoe.infer.hf_import import load_qwen3
    from qwenmoe.model.generate import generate

    dev = args.device
    t0 = time.time()
    ours, tok = load_qwen3(args.hf_dir, dtype=torch.float32, max_seq_len=args.max_seq_len)
    ours = ours.to(dev)
    t1 = time.time()
    hf = AutoModelForCausalLM.from_pretrained(str(args.hf_dir), dtype=torch.float32).to(dev).eval()
    print(f"loaded ours in {t1 - t0:.1f}s and transformers in {time.time() - t1:.1f}s", flush=True)
    cfg = ours.config
    is_moe = cfg.ffn_type == "moe"
    raw_eos = json.loads((args.hf_dir / "config.json").read_text()).get("eos_token_id")
    eos = tuple(raw_eos) if isinstance(raw_eos, list) else (() if raw_eos is None else (raw_eos,))

    result: dict = {"hf_dir": str(args.hf_dir), "device": dev, "torch": torch.__version__,
                    "params": sum(x.numel() for x in ours.parameters()), "prompts": []}
    fails: list[str] = []

    routers: list[torch.Tensor] = []
    hooks = [b.moe.router.register_forward_hook(lambda m, i, o: routers.append(o.detach().float().cpu().reshape(-1, o.shape[-1])))
             for b in ours.blocks] if is_moe else []

    worst_abs = worst_rel = 0.0
    for text in PROMPTS:
        ids = tok.encode(text)
        x = torch.tensor([ids], device=dev)
        routers.clear()
        with torch.no_grad():
            got = ours(x)[0][0].float().cpu()
            out = hf(x, output_router_logits=is_moe)
            want = out.logits[0].float().cpu()
        diff = (got - want).abs()
        scale = want.abs().max().item()
        row = {"prompt": text, "tokens": len(ids), "max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
               "logit_scale": scale, "max_rel": diff.max().item() / scale,
               "argmax_equal": bool((got.argmax(-1) == want.argmax(-1)).all())}
        worst_abs, worst_rel = max(worst_abs, row["max_abs"]), max(worst_rel, row["max_rel"])

        if is_moe:
            k = cfg.top_k
            differing = unexplained = n_pairs = 0
            smallest_gap = None
            for layer, (mine, theirs) in enumerate(zip(routers, out.router_logits)):
                theirs = theirs.float().cpu().reshape(-1, mine.shape[-1])
                a, b = mine.topk(k, -1).indices.sort(-1).values, theirs.topk(k, -1).indices.sort(-1).values
                n_pairs += a.shape[0]
                bad = (a != b).any(-1)
                differing += int(bad.sum())
                if bad.any():
                    top = theirs.topk(k + 1, -1).values
                    gap = (top[:, k - 1] - top[:, k])[bad]
                    unexplained += int((gap >= 1e-4).sum())
                    smallest_gap = gap.min().item() if smallest_gap is None else min(smallest_gap, gap.min().item())
            row["routing"] = {"layer_token_pairs": n_pairs, "different_sets": differing, "unexplained": unexplained,
                              "smallest_8th_9th_gap_among_different": smallest_gap}
            if unexplained:
                fails.append(f"routing differs without a near-tie: {text!r}")
        result["prompts"].append(row)
        print(f"  {len(ids):3d} tokens  max|dlogit| {row['max_abs']:.2e}  scale {scale:.2f}  rel {row['max_rel']:.2e}  "
              f"argmax_equal {row['argmax_equal']}" + (f"  routing: {row['routing']['different_sets']}/{row['routing']['layer_token_pairs']} sets differ" if is_moe else ""), flush=True)
        if not row["argmax_equal"]:
            fails.append(f"argmax differs: {text!r}")
    for h in hooks:
        h.remove()
    result["worst_max_abs"], result["worst_max_rel"] = worst_abs, worst_rel
    if worst_abs >= 1e-3 or worst_rel >= 1e-4:
        fails.append(f"logit error above the criterion: abs {worst_abs:.2e}, rel {worst_rel:.2e}")

    # ---- greedy generation: generate(), the engine and transformers ------------------------------------------
    gen_rows = []
    for text in PROMPTS:
        ids = tok.encode(text)
        with torch.no_grad():
            want = hf.generate(torch.tensor([ids], device=dev), max_new_tokens=args.new_tokens, do_sample=False,
                               pad_token_id=0)[0].tolist()[len(ids):]
        # `generate()` returns text. Re-encoding text is not the inverse of decoding it (a BPE can merge differently), so compare
        # the text with the decoded ids of the other two instead of re-tokenizing it.
        mine_text = generate(ours, tok, text, max_new_tokens=args.new_tokens, temperature=0, use_kv_cache=True, device=dev)
        want_text = tok.decode(ids + want)
        stopped_early = len(want) < args.new_tokens and bool(want) and want[-1] in eos     # `generate()` cannot stop there
        if stopped_early:
            mine_text = mine_text[:len(want_text)]
        cap = ours.config.max_seq_len
        eng = Engine.from_model(ours, EngineConfig(block_size=16, num_blocks=64, max_num_seqs=4, max_num_batched_tokens=cap, prefill_chunk_tokens=cap))
        req = eng.add_request(ids, SamplingParams(max_new_tokens=args.new_tokens, stop_token_ids=eos))
        eng.run_until_idle()
        engine = req.output_ids

        def first_diff(a, b):
            return next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), None if len(a) == len(b) else min(len(a), len(b)))
        row = {"prompt": text, "generate_vs_hf": first_diff(mine_text, want_text), "engine_vs_hf": first_diff(engine, want),
               "generate_vs_engine": first_diff(mine_text, tok.decode(ids + engine)[:len(mine_text)] if stopped_early else tok.decode(ids + engine)),
               "new_tokens": len(want), "stopped_at_eos": stopped_early, "text": tok.decode(want)}       # first_diff on text is a character index; on ids, a token index
        gen_rows.append(row)
        print(f"  [{len(want)} tokens{', stopped at end-of-text' if stopped_early else ''}] generate: {'=' if row['generate_vs_hf'] is None else 'DIVERGES at ' + str(row['generate_vs_hf'])}   engine: "
              f"{'=' if row['engine_vs_hf'] is None else 'DIVERGES at ' + str(row['engine_vs_hf'])}   {text[:30]!r} -> {row['text'][:50]!r}", flush=True)
        if row["generate_vs_hf"] is not None or row["engine_vs_hf"] is not None or row["generate_vs_engine"] is not None:
            fails.append(f"greedy continuation differs: {text!r}")
    result["generation"] = gen_rows

    # ---- the probe: can this comparison see an error? --------------------------------------------------------
    ids = torch.tensor([tok.encode(PROMPTS[1])], device=dev)
    with torch.no_grad():
        base = (ours(ids)[0].float().cpu() - hf(ids).logits.float().cpu()).abs().max().item()
        weight = ours.final_norm.weight
        saved = weight.clone()
        weight.mul_(1.0001)
        nudged = (ours(ids)[0].float().cpu() - hf(ids).logits.float().cpu()).abs().max().item()
        weight.copy_(saved)
    result["probe"] = {"floor": base, "after_nudging_final_norm_by_1.0001": nudged, "ratio": nudged / max(base, 1e-30)}
    print(f"  probe: floor {base:.2e}; final-norm gain x1.0001 gives {nudged:.2e} ({result['probe']['ratio']:.0f}x the floor)")
    if nudged < 10 * base:
        fails.append("the probe is not visible above the floor: the comparison would miss small errors")

    result["failures"] = fails
    print("PASS" if not fails else "FAIL: " + "; ".join(fails))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
