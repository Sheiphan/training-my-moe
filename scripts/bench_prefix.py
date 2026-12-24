#!/usr/bin/env python
"""What does prefix caching buy?  (inference spec task 12)

    uv run python scripts/bench_prefix.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --output runs/infer_bench/prefix/ours.json
    uv run --group realmodel python scripts/bench_prefix.py --hf-dir <Qwen3-1.7B folder> --max-seq-len 512 \\
        --device mps --rate 0.5 --n-requests 30 --output runs/infer_bench/prefix/qwen3.json

Two measurements.

  alone   One request with nothing else running, whose first `k` tokens (a multiple of the block size) are already in
          the prefix cache, against `k` = 0 .. the most the cache can supply. Time to first token against tokens
          cached: the cost of a prefill is `a + b * (tokens still to compute)`, so this is a straight line if the
          cost model of journal 056 holds, and it says what a hit is worth.
  sweep   An open-loop Poisson workload (`--prompt-len`-token prompts, `--out-len` new tokens) in which a fraction
          `f` of the requests start with the same `--shared-len` tokens (a system prompt). The same requests, in the
          same order, are replayed with the cache off, on, on, off (ABBA, so drift in the machine shows), for each `f` in `--fractions`: time to first token,
          end-to-end latency, throughput, and the cache's hit rate over tokens and blocks.

Limits: wall-clock on one laptop; `--n-requests` per point (5 warm up); p50 and p95 only.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import MonotonicClock, summarize
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.engine_bench import run_engine_workload
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.request import SamplingParams
from qwenmoe.infer.workload import Distribution, Workload
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--prompt-len", type=int, default=192)
    p.add_argument("--out-len", type=int, default=16)
    p.add_argument("--shared-len", type=int, default=160)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    p.add_argument("--rate", type=float, default=1.5)
    p.add_argument("--n-requests", type=int, default=60)
    p.add_argument("--warmup-requests", type=int, default=5)
    p.add_argument("--cached", type=int, nargs="+", default=[0, 32, 64, 128, 160, 176])
    p.add_argument("--alone-reps", type=int, default=5)
    p.add_argument("--only-alone", action="store_true", help="skip the sweep (re-measure the alone curve with more repetitions)")
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--output", type=Path, default=None)
    return p


def engine_for(model, args, caching: bool) -> Engine:
    cfg = EngineConfig(block_size=args.block_size, max_num_seqs=16, max_num_batched_tokens=max(2048, model.config.max_seq_len),
                       prefix_caching=caching, prefill_chunk_tokens=256)
    return Engine.from_model(model, cfg, MonotonicClock())


def alone(model, corpus, args) -> list[dict]:
    """TTFT of one request when its first k tokens are cached."""
    rng = random.Random(args.seed)
    out = []
    n = args.prompt_len
    for k in args.cached:
        times = []
        for rep in range(args.alone_reps + 1):                               # the first repetition warms up
            eng = engine_for(model, args, True)
            s0 = rng.randrange(0, len(corpus) - 2 * n)
            base = corpus[s0:s0 + n]
            eng.add_request(base, SamplingParams(max_new_tokens=1))        # computes and registers the full blocks of `base`
            eng.run_until_idle()
            s1 = rng.randrange(0, len(corpus) - 2 * n)
            second = base[:k] + corpus[s1:s1 + n - k]                         # its first k tokens are `base`'s
            t = eng.clock.now()
            r = eng.add_request(second, SamplingParams(max_new_tokens=1))
            eng.run_until_idle()
            if rep:
                times.append((r.token_times[0] - t, r.n_cached_tokens))
        assert len({c for _, c in times}) == 1, "the cache supplied a different amount on different repetitions"
        out.append({"requested_cached": k, "cached_tokens": times[0][1], "uncached_tokens": n - times[0][1],
                    "ttft_s": statistics.median(t for t, _ in times), "ttft_min_s": min(t for t, _ in times), "all_s": [t for t, _ in times]})
        print(f"alone: {times[0][1]:>4} of {n} prompt tokens cached: TTFT {out[-1]['ttft_s'] * 1e3:7.1f} ms   "
              f"min {out[-1]['ttft_min_s'] * 1e3:6.1f} ms   (all {[round(t * 1e3) for t, _ in times]})", flush=True)
    return out


def sweep(model, corpus, args) -> list[dict]:
    rows = []
    for f in args.fractions:
        w = Workload(arrival="poisson", rate_rps=args.rate, concurrency=None, prompt_len=Distribution.constant(args.prompt_len),
                     output_len=Distribution.constant(args.out_len), n_requests=args.n_requests, warmup_requests=args.warmup_requests,
                     seed=args.seed, shared_prefix_frac=f, shared_prefix_len=args.shared_len, name=f"shared{f}")
        for run, caching in enumerate((False, True, True, False)):      # ABBA: each condition twice, at opposite ends, so drift shows
            records, info = run_engine_workload(w, engine_for(model, args, caching), corpus, args.shared_len)
            s = summarize(records)
            pf = info["prefix"]
            row = {"shared_frac": f, "caching": caching, "run": run, "summary": s, "info": info}
            rows.append(row)
            print(f"sweep: shared {f:<4} cache {'on ' if caching else 'off'}: TTFT p50 {s['ttft_s']['p50'] * 1e3:7.1f} p95 {s['ttft_s']['p95'] * 1e3:7.1f} ms   "
                  f"e2e p50 {s['e2e_s']['p50']:5.2f} s   {s['output_tokens_per_s']:6.1f} tok/s   "
                  f"hit tokens {pf.get('token_hit_rate', 0) * 100:5.1f}%  blocks {pf.get('block_hit_rate', 0) * 100:5.1f}%   "
                  f"prefill tokens {info['prefill_tokens_total']}", flush=True)
    return rows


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
    corpus = tok.encode(CORPUS.read_text(errors="ignore")[:300_000])
    result = {"model": label, "environment": describe_environment(device), "dtype": str(next(model.parameters()).dtype),
              "args": {k: str(v) for k, v in vars(args).items()}, "alone": alone(model, corpus, args)}
    if not args.only_alone:
        result["sweep"] = sweep(model, corpus, args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
