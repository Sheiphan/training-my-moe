#!/usr/bin/env python
"""Speculative decoding, measured on a real checkpoint.  (inference spec task 14)

    uv run python scripts/bench_speculative.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --drafters ngram --output runs/infer_bench/speculative/ours.json
    uv run python scripts/bench_speculative.py --checkpoint runs/ablation_study/MTP_D1/checkpoints/step_600.pt --device mps \\
        --drafters mtp ngram --output runs/infer_bench/speculative/mtp_d1.json
    uv run --group realmodel python scripts/bench_speculative.py --hf-dir <Qwen3-1.7B folder> --max-seq-len 512 --device mps \\
        --drafters ngram --output runs/infer_bench/speculative/qwen3.json

Four measurements (`--only` picks some).

  verifycost   The *cost* side, with no drafter involved. One forward over `1 + k` tokens per request against one over a
               single token (`PagedRunner.verify` against `.decode`), batch sizes `--batch-sizes`, `k` in 1..`--max-k`:
               how much longer does a verify take than a decode step? Speedup = tokens per forward / this ratio (math doc 059).
  endtoend     The engine with speculation off and on, `B` requests added together, each `--new-tokens` long, for every
               drafter, every workload and `greedy` / `sampled` (seeded). Reports wall time, tokens per second, acceptance
               rate, tokens per forward, and whether the tokens equal the run without speculation. Runs alternate off/on,
               `--reps` times; the median is reported and all runs are kept.
  headaccuracy The MTP head on held-out corpus text with the true prefix: how often its argmax is the true token two ahead,
               how often the trunk's argmax is the true token one ahead, and how often the head and the trunk *agree* (the
               ceiling on greedy acceptance for a one-token draft).  Only for a checkpoint with `mtp_depth >= 1`.
  ngramcover   How often the n-gram drafter finds a match at all, on the prompts of each workload (no model).

Workloads. `fresh`: `--prompt-len` tokens cut from the web-text corpus, so the continuation is new text. `quote`:
a `--prompt-len // 2`-token passage, then its first 3/5 again, so the continuation can copy the rest. Both are built for this
measurement, so what they show is what *these* prompts do; real traffic mixes them in proportions this does not know.

Limits: one loaded laptop (wall-clock noise is a few per cent at best), `--reps` repetitions, no confidence intervals.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import MonotonicClock
from qwenmoe.infer.engine import Engine, PagedRunner
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.paged_cache import BlockPool, BlockTable
from qwenmoe.infer.request import Request, SamplingParams
from qwenmoe.infer.speculative import NgramDrafter
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")
SHAKESPEARE = Path(".cache/data/tiny_shakespeare.txt")        # the corpus of the char-level checkpoints


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--only", nargs="+", choices=["verifycost", "endtoend", "headaccuracy", "ngramcover"], default=None)
    p.add_argument("--drafters", nargs="+", choices=["ngram", "mtp"], default=["ngram"])
    p.add_argument("--workloads", nargs="+", choices=["fresh", "quote"], default=["fresh", "quote"])
    p.add_argument("--modes", nargs="+", choices=["greedy", "sampled"], default=["greedy", "sampled"])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--num-draft-tokens", type=int, default=4)
    p.add_argument("--max-k", type=int, default=4)
    p.add_argument("--prompt-len", type=int, default=48)
    p.add_argument("--new-tokens", type=int, default=48)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--cost-reps", type=int, default=15)
    p.add_argument("--head-windows", type=int, default=64)
    p.add_argument("--corpus", type=Path, default=None, help="text to cut prompts from (default: tiny Shakespeare for a char-level checkpoint, else the web-text corpus)")
    p.add_argument("--seed", type=int, default=14)
    p.add_argument("--output", type=Path, default=None)
    return p


def sync(device) -> None:
    kind = torch.device(device).type
    if kind == "mps":
        torch.mps.synchronize()
    elif kind == "cuda":
        torch.cuda.synchronize()


def median(xs):
    return statistics.median(xs)


def make_prompts(corpus: list[int], workload: str, n: int, length: int, rng: random.Random) -> list[list[int]]:
    out = []
    for _ in range(n):
        if workload == "fresh":
            s = rng.randrange(0, len(corpus) - length)
            out.append(corpus[s:s + length])
        else:
            half = length // 2
            s = rng.randrange(0, len(corpus) - half)
            passage = corpus[s:s + half]
            out.append(passage + passage[:(3 * half) // 5])
    return out


def pool_blocks(B: int, prompt_len: int, new_tokens: int, k: int, block_size: int) -> int:
    per = -(-(prompt_len + new_tokens + k + 1) // block_size) + 1
    return B * per + 8


def engine_config(B: int, args, max_seq_len: int, spec: str, block_size: int = 16) -> EngineConfig:
    blocks = max(pool_blocks(B, args.prompt_len, args.new_tokens, args.num_draft_tokens, block_size), -(-max_seq_len // block_size) + 1)   # and room for one full-length sequence
    return EngineConfig(block_size=block_size, num_blocks=blocks,
                        max_num_seqs=B, max_num_batched_tokens=max(2048, max_seq_len), prefill_chunk_tokens=256,
                        speculative=spec, num_draft_tokens=args.num_draft_tokens)


# ---- verifycost -------------------------------------------------------------------------------------------------------

def verifycost(model, corpus, args, device, max_seq_len) -> dict:
    """Time one forward over `1 + k` tokens per request, against one over a single token, with the engine's own runner."""
    rng = random.Random(args.seed)
    out = {"batch_sizes": args.batch_sizes, "max_k": args.max_k, "prompt_len": args.prompt_len, "rows": []}
    for B in args.batch_sizes:
        block_size = 16
        pool = BlockPool(pool_blocks(B, args.prompt_len, 8, args.max_k, block_size), block_size)
        runner = PagedRunner(model, pool)
        reqs = []
        prompts = make_prompts(corpus, "fresh", B, args.prompt_len, rng)
        for i, p in enumerate(prompts):
            r = Request(id=i, prompt_ids=list(p), params=SamplingParams(), arrival_time=0.0)
            r.block_table = BlockTable(pool)
            r.block_table.extend(len(p))
            r.scheduled_tokens = len(p)
            reqs.append(r)
        first = runner.prefill(reqs).argmax(-1).tolist()
        for r, t in zip(reqs, first):
            r.output_ids.append(t)
            r.num_computed_tokens = r.block_table.length
        L0 = [r.block_table.length for r in reqs]                  # cached length: every token but the last
        junk = [[corpus[(7 * i + j) % len(corpus)] for j in range(args.max_k)] for i in range(B)]

        def timed(k: int) -> float:
            """Median seconds for one verify of `k` draft tokens (k = 0: the engine's decode step), including the argmax + host copy."""
            ts = []
            for rep in range(args.cost_reps + 2):
                for r, l0 in zip(reqs, L0):
                    r.block_table.truncate(l0)
                    r.block_table.extend(1 + k)
                drafts = [j[:k] for j in junk]
                sync(device)
                t0 = time.perf_counter()
                logits = runner.decode(reqs) if k == 0 else runner.verify(reqs, drafts)
                logits.argmax(dim=-1).tolist()
                ts.append(time.perf_counter() - t0)
            return median(ts[2:])                                 # the first two are warm-up

        base = timed(0)
        row = {"B": B, "decode_ms": base * 1e3, "verify_ms": {}, "ratio": {}}
        for k in range(1, args.max_k + 1):
            t = timed(k)
            row["verify_ms"][k], row["ratio"][k] = t * 1e3, t / base
        out["rows"].append(row)
        print(f"verifycost B={B:2d}: decode {base * 1e3:7.2f} ms; verify/decode "
              + "  ".join(f"k={k}: {row['ratio'][k]:.2f}x" for k in range(1, args.max_k + 1)), flush=True)
        for r in reqs:
            r.block_table.free()
    return out


# ---- endtoend ---------------------------------------------------------------------------------------------------------

def run_once(model, spec: str, prompts, sps, args, max_seq_len, B) -> dict:
    eng = Engine.from_model(model, engine_config(B, args, max_seq_len, spec), MonotonicClock())
    reqs = [eng.add_request(p, sp) for p, sp in zip(prompts, sps)]
    device = next(model.parameters()).device
    sync(device)
    t_total = t_decode = 0.0
    decode_tokens = decode_iters = 0
    t0 = time.perf_counter()
    while eng.has_unfinished:
        before = sum(len(r.output_ids) for r in reqs)
        s0 = time.perf_counter()
        eng.step()
        dt = time.perf_counter() - s0
        t_total += dt
        if eng.stats[-1]["prefill_tokens"] == 0 and eng.stats[-1]["decode_tokens"] > 0:      # a pure decode / verify iteration (not the one that only retires)
            t_decode += dt
            decode_iters += 1
            decode_tokens += sum(len(r.output_ids) for r in reqs) - before
    sync(device)
    wall = time.perf_counter() - t0
    tokens = sum(len(r.output_ids) for r in reqs)
    sp = eng.spec_stats()
    it = max(1, sp["verify_iterations"] + sp["plain_iterations"]) if sp else 1
    return {"wall_s": wall, "tokens": tokens, "ms_per_decode_iteration": {k: 1e3 * v / it for k, v in sp["seconds"].items()} if sp else None, "tok_per_s": tokens / wall, "decode_s": t_decode, "decode_tokens": decode_tokens, "decode_iterations": decode_iters,
            "decode_tok_per_s": decode_tokens / t_decode if t_decode else None, "outputs": [r.output_ids for r in reqs],
            "spec": eng.spec_stats(), "iterations": eng.iteration}


def endtoend(model, corpus, args, device, max_seq_len, drafters) -> dict:
    out = {"args": {"new_tokens": args.new_tokens, "prompt_len": args.prompt_len, "num_draft_tokens": args.num_draft_tokens,
                    "reps": args.reps}, "points": []}
    for drafter in drafters:
        for workload in args.workloads:
            for mode in args.modes:
                for B in args.batch_sizes:
                    # the same prompt pool for every batch size (batch B takes the first B), so a change with B is the batch, not the text
                    prompts = make_prompts(corpus, workload, max(args.batch_sizes), args.prompt_len, random.Random(args.seed))[:B]
                    kw = dict(temperature=0.0) if mode == "greedy" else dict(temperature=0.8, top_k=40)
                    sps = [SamplingParams(max_new_tokens=args.new_tokens, seed=900 + i, **kw) for i in range(B)]
                    run_once(model, "off", prompts[:1], sps[:1], args, max_seq_len, B)            # warm-up, both paths
                    run_once(model, drafter, prompts[:1], sps[:1], args, max_seq_len, B)
                    offs, ons = [], []
                    for _ in range(args.reps):                                                      # alternate, so drift hits both
                        offs.append(run_once(model, "off", prompts, sps, args, max_seq_len, B))
                        ons.append(run_once(model, drafter, prompts, sps, args, max_seq_len, B))
                    same = [a["outputs"] == b["outputs"] for a, b in zip(offs, ons)]
                    n_req_diff = sum(x != y for x, y in zip(offs[0]["outputs"], ons[0]["outputs"]))
                    n_tok_diff = sum(1 for x, y in zip(offs[0]["outputs"], ons[0]["outputs"]) for i, j in zip(x, y) if i != j)
                    off_tps, on_tps = median([r["tok_per_s"] for r in offs]), median([r["tok_per_s"] for r in ons])
                    off_d, on_d = median([r["decode_tok_per_s"] for r in offs]), median([r["decode_tok_per_s"] for r in ons])
                    st = ons[0]["spec"]
                    brk = ons[-1]["ms_per_decode_iteration"]                  # the last repetition: the first pays the device's one-off cost of every new tensor shape
                    point = {"drafter": drafter, "workload": workload, "mode": mode, "B": B,
                             "off_tok_per_s": off_tps, "on_tok_per_s": on_tps, "speedup": on_tps / off_tps,
                             "off_decode_tok_per_s": off_d, "on_decode_tok_per_s": on_d, "decode_speedup": on_d / off_d,
                             "spec": st, "identical_runs": f"{sum(same)}/{len(same)}", "requests_differing": n_req_diff,
                             "tokens_differing": n_tok_diff, "off_runs": [{k: v for k, v in r.items() if k != "outputs"} for r in offs],
                             "on_runs": [{k: v for k, v in r.items() if k != "outputs"} for r in ons]}
                    out["points"].append(point)
                    print(f"{drafter:5s} {workload:5s} {mode:7s} B={B:2d}: {off_tps:7.1f} -> {on_tps:7.1f} tok/s  x{point['speedup']:.2f} "
                          f"(decode phase x{point['decode_speedup']:.2f})  accept {st['acceptance_rate'] if st['acceptance_rate'] is not None else float('nan'):.2f}  "
                          f"tok/fwd {st['tokens_per_row_forward']:.2f}  drafted rows {st['draft_row_fraction']:.2f}  "
                          f"same tokens {point['identical_runs']}  [ms/iter: " + " ".join(f"{k} {v:.1f}" for k, v in brk.items()) + "]", flush=True)
    return out


# ---- headaccuracy -----------------------------------------------------------------------------------------------------

@torch.no_grad()
def headaccuracy(model, corpus, args, device) -> dict:
    if not model.mtp_heads:
        return {"skipped": "the model has no MTP head"}
    rng = random.Random(args.seed + 1)
    S = min(model.config.max_seq_len, 128)
    tail = corpus[int(0.9 * len(corpus)):]                         # the last tenth: the validation split of a run with val_split_mode="tail"
    corpus = tail
    hits_head = hits_trunk1 = hits_trunk2 = agree = n = 0
    for _ in range(args.head_windows):
        s = rng.randrange(0, len(corpus) - S)
        ids = torch.tensor([corpus[s:s + S]], device=device)
        logits, extras = model(ids, return_hidden=True)
        hidden = extras["trunk_hidden"]
        out = model.mtp_heads[0](hidden[:, :S - 1], model.embedding(ids[:, 1:]), torch.arange(S - 1, device=device))
        head = model.lm_head(out).argmax(-1)[0]                    # head at i predicts token i + 2
        trunk = logits.argmax(-1)[0]                               # trunk at i predicts token i + 1
        tgt2 = ids[0, 2:]
        head, trunk1 = head[:S - 2], trunk[:S - 2]
        hits_head += int((head == tgt2).sum())
        hits_trunk1 += int((trunk[:S - 2] == ids[0, 1:S - 1]).sum())
        hits_trunk2 += int((trunk[1:S - 1] == tgt2).sum())         # the trunk's own prediction at i + 1 for token i + 2
        agree += int((head == trunk[1:S - 1]).sum())               # head's guess equals what the trunk will say one step later
        n += S - 2
    res = {"positions": n, "head_top1_accuracy_offset2": hits_head / n, "trunk_top1_accuracy_offset1": hits_trunk1 / n,
           "trunk_top1_accuracy_offset1_at_next_position": hits_trunk2 / n, "head_trunk_agreement": agree / n,
           "note": "agreement is teacher-forced (the prefix is the true text); in decoding the prefix is the model's own"}
    print(f"headaccuracy: head accuracy {res['head_top1_accuracy_offset2']:.3f}, trunk accuracy {res['trunk_top1_accuracy_offset1']:.3f}, "
          f"head == trunk next argmax {res['head_trunk_agreement']:.3f}  ({n} positions)", flush=True)
    return res


# ---- ngramcover -------------------------------------------------------------------------------------------------------

def ngramcover(corpus, args) -> dict:
    d = NgramDrafter()
    out = {}
    for workload in args.workloads:
        prompts = make_prompts(corpus, workload, 200, args.prompt_len, random.Random(args.seed + 2))
        found = [len(d.propose(Request(0, p, SamplingParams(), 0.0), args.num_draft_tokens)) for p in prompts]
        out[workload] = {"prompts": len(prompts), "with_a_match": sum(1 for f in found if f), "mean_draft_len": statistics.mean(found)}
        print(f"ngramcover {workload}: a match for {out[workload]['with_a_match']}/{len(prompts)} prompts, mean draft length {out[workload]['mean_draft_len']:.2f}")
    return out


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    if (args.checkpoint is None) == (args.hf_dir is None):
        p.error("give exactly one of --checkpoint and --hf-dir")
    device = select_device(args.device)
    if args.hf_dir is not None:
        from qwenmoe.infer.hf_import import load_qwen3

        model, tok = load_qwen3(args.hf_dir, max_seq_len=args.max_seq_len)
        label = str(args.hf_dir)
    else:
        from qwenmoe.model.transformer import QwenMoEModel

        ck = load_checkpoint(args.checkpoint)
        model = QwenMoEModel(ck["model_config"])
        model.load_state_dict(ck["model_state_dict"])
        tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
        label = str(args.checkpoint)
    model = to_inference(model, device, args.dtype)
    max_seq_len = model.config.max_seq_len
    want = set(args.only or ["verifycost", "endtoend", "headaccuracy", "ngramcover"])
    corpus_path = args.corpus or (SHAKESPEARE if type(tok).__name__ == "CharTokenizer" else CORPUS)
    corpus = tok.encode(corpus_path.read_text(errors="ignore")[:300_000])
    drafters = [d for d in args.drafters if d != "mtp" or model.mtp_heads]
    result = {"model": label, "corpus": str(corpus_path), "environment": describe_environment(device), "dtype": str(next(model.parameters()).dtype),
              "mtp_depth": getattr(model.config, "mtp_depth", 0), "args": {k: str(v) for k, v in vars(args).items()}}
    if "ngramcover" in want:
        result["ngramcover"] = ngramcover(corpus, args)
    if "headaccuracy" in want:
        result["headaccuracy"] = headaccuracy(model, corpus, args, device)
    if "verifycost" in want:
        result["verifycost"] = verifycost(model, corpus, args, device, max_seq_len)
    if "endtoend" in want:
        result["endtoend"] = endtoend(model, corpus, args, device, max_seq_len, drafters)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
