#!/usr/bin/env python
"""Load the real Qwen3-1.7B into this project's model and check it against `transformers`.

    uv run --group realmodel python scripts/real_model_check.py --output runs/real_model/check.json

What it does, in order (all fp32, CPU for the two-implementation comparison so the oracle and the
subject share a device and neither involves MPS kernel differences):

1. load the config and weights, count parameters (analytic vs built vs the checkpoint's own tensors);
2. run both implementations on a few real sentences and compare the logits;
3. generate greedily from each and compare the tokens;
4. tabulate how this model's configuration differs from our own 300M checkpoint.

Needs the opt-in dependency group (`uv sync --group realmodel`) and the weights in the
Hugging Face cache (`python -c "from qwenmoe.infer.hf_import import download; download()"`).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from qwenmoe.infer import budget
from qwenmoe.infer.hf_import import download, load_qwen3
from qwenmoe.model.kv_cache import build_kv_cache
from qwenmoe.train.scaling import count_params
from scripts.check_capacity import estimate_params

SENTENCES = [
    "The capital of France is",
    "In 1969, the first humans landed on the Moon, and",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="Qwen/Qwen3-1.7B")
    p.add_argument("--new-tokens", type=int, default=24)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM

    directory = download(args.repo)
    t0 = time.perf_counter()
    model, tok = load_qwen3(directory, dtype=torch.float32)
    t_load = time.perf_counter() - t0
    cfg = model.config
    out: dict = {"repo": args.repo, "torch": torch.__version__, "load_seconds": t_load}

    # 1. parameters ------------------------------------------------------------------------
    built = sum(p.numel() for p in model.parameters())
    total, active = estimate_params(cfg)
    out["params"] = {"built": built, "analytic_total": total, "analytic_active": active,
                     "count_params_total": count_params(model).total}
    assert built == total == active == out["params"]["count_params_total"], out["params"]

    # 2./3. logits and greedy tokens against transformers -----------------------------------------
    ref = AutoModelForCausalLM.from_pretrained(directory, torch_dtype=torch.float32).eval()
    max_logit_err, rows = 0.0, []
    for text in SENTENCES:
        ids = torch.tensor([tok.encode(text)])
        with torch.no_grad():
            want = ref(ids).logits
            got = model(ids)[0]
            err = (got - want).abs().max().item()
            top_same = bool((got.argmax(-1) == want.argmax(-1)).all())
            want_tokens = ref.generate(ids, max_new_tokens=args.new_tokens, do_sample=False)[0].tolist()
            caches = build_kv_cache(model)               # greedy with the KV cache, on token ids (no text round trip)
            seq = ids
            logits = model(seq, kv_caches=caches)[0]
            for _ in range(args.new_tokens):
                seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
                logits = model(seq[:, -1:], kv_caches=caches, position_offset=seq.shape[1] - 1)[0]
        got_tokens = seq[0].tolist()
        rows.append({"prompt_tokens": ids.shape[1], "max_logit_error": err, "logit_scale": float(want.abs().max()), "argmax_all_positions_equal": top_same,
                     "greedy_tokens_equal": got_tokens == want_tokens,
                     "continuation": tok.decode(want_tokens[ids.shape[1]:])})
        max_logit_err = max(max_logit_err, err)
        print(f"{text[:36]!r:42} logit err {err:.2e}  argmax equal {top_same}  greedy tokens equal {rows[-1]['greedy_tokens_equal']}")
    out["parity"] = {"rows": rows, "max_logit_error": max_logit_err,
                     "logit_scale": max(r["logit_scale"] for r in rows)}

    # 4. configuration differences against our own checkpoint -----------------------------------------------
    own_ck = Path("runs/fineweb_300m/checkpoints/latest.pt")
    if own_ck.exists():
        own = torch.load(own_ck, map_location="cpu", weights_only=False)["model_config"]
        out["configs"] = {}
        for name, c in (("ours (fineweb_300m)", own), (args.repo, cfg)):
            ctx = 256
            kv = budget.kv_bytes_per_token(c, 4)
            wp = budget.weight_params(c)
            out["configs"][name] = {
                "d_model": c.d_model, "n_layers": c.n_layers, "n_heads": c.n_heads, "n_kv_heads": c.n_kv_heads,
                "head_dim": c.d_model // c.n_heads, "vocab": c.vocab_size, "ffn": c.ffn_type, "d_ff": c.d_ff,
                "experts": c.n_routed_experts, "top_k": c.top_k, "rope_theta": c.rope_theta,
                "params_total": wp.total, "params_active": wp.active, "kv_bytes_per_token_fp32": kv,
                "weight_bytes_read_per_step_fp32_all_experts": budget.weight_bytes_read_per_step(c, 4),
            }
    text = json.dumps(out, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
