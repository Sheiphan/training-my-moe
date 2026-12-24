#!/usr/bin/env python
"""Head-of-line blocking and the chunk-size trade-off (inference spec task 11).

    uv run python scripts/bench_chunked.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --output runs/infer_bench/chunked/ours.json
    uv run --group realmodel python scripts/bench_chunked.py --hf-dir <Qwen3-1.7B folder> --max-seq-len 512 \\
        --device mps --long-len 480 --shorts 4 --duration 60 --long-every 10 --chunks 0 64 --output runs/infer_bench/chunked/qwen3.json

A steady stream of short requests (`--shorts` closed-loop clients, each sending a `--short-prompt`-token prompt and
asking for `--short-out` tokens, then another) runs against the engine. Every `--long-every` seconds one long prompt
(`--long-len` tokens) arrives. For each chunk size in `--chunks` (0 means chunked prefill off: the whole prompt in one
iteration) it reports

  * the short requests' inter-token latency (the gap between one token and the next of the same request): p50, p99
    and max over all gaps, and over only the gaps that overlap a long prompt's prefill window (from the iteration that
    admitted it to the one that made its first token);
  * the long prompts' time to first token under that load, and, with nothing else running, alone;
  * the engine's total output tokens/s over the run.

Limits: wall-clock on one laptop; the first `--warmup` seconds are discarded; p99 needs about a hundred gaps, and the
printed counts say how many each figure rests on.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import MonotonicClock, percentile
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.request import SamplingParams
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
    p.add_argument("--shorts", type=int, default=6)
    p.add_argument("--short-prompt", type=int, default=16)
    p.add_argument("--short-out", type=int, default=48)
    p.add_argument("--long-len", type=int, default=224)
    p.add_argument("--long-out", type=int, default=4)
    p.add_argument("--long-every", type=float, default=4.0)
    p.add_argument("--duration", type=float, default=40.0)
    p.add_argument("--warmup", type=float, default=6.0)
    p.add_argument("--chunks", type=int, nargs="+", default=[0, 128, 64, 32])
    p.add_argument("--alone-reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=None)
    return p


def make_engine(model, chunk: int, shorts: int, budget: int) -> Engine:
    cfg = EngineConfig(max_num_seqs=shorts + 4, max_num_batched_tokens=budget,
                       chunked_prefill=chunk > 0, prefill_chunk_tokens=chunk if chunk > 0 else min(256, budget))
    return Engine.from_model(model, cfg, MonotonicClock())


def run_scenario(model, corpus, chunk: int, args) -> dict:
    budget = max(2048, args.max_seq_len)
    eng = make_engine(model, chunk, args.shorts, budget)
    clock, rng = eng.clock, random.Random(args.seed)
    window = lambda n: corpus[(s := rng.randrange(0, len(corpus) - n)): s + n]
    t0 = clock.now()
    live: list = []                                    # (request, is_long, submitted_at)
    all_reqs: list = []
    next_long = t0 + args.warmup / 2

    def submit(is_long: bool):
        n, out = (args.long_len, args.long_out) if is_long else (args.short_prompt, args.short_out)
        r = eng.add_request(window(n), SamplingParams(max_new_tokens=out))
        all_reqs.append((r, is_long))

    for _ in range(args.shorts):
        submit(False)
    n_long = 0
    while clock.now() - t0 < args.duration:
        now = clock.now()
        if now >= next_long:
            submit(True)
            n_long += 1
            next_long += args.long_every
        outstanding = sum(1 for r, is_long in all_reqs if not is_long and r.is_active)
        for _ in range(args.shorts - outstanding):
            submit(False)
        if eng.has_unfinished:
            eng.step()
        else:
            time.sleep(0.001)
    eng.run_until_idle()
    t_end = clock.now()

    keep = t0 + args.warmup
    shorts = [r for r, is_long in all_reqs if not is_long and r.arrival_time >= keep and r.state == "finished"]
    longs = [r for r, is_long in all_reqs if is_long and r.arrival_time >= keep and r.state == "finished"]
    windows = [(r.first_scheduled_time, r.token_times[0]) for r in longs]       # admission to first token
    gaps_all, gaps_in = [], []
    for r in shorts:
        for a, b in zip(r.token_times, r.token_times[1:]):
            gaps_all.append(b - a)
            if any(a < w1 and b > w0 for w0, w1 in windows):
                gaps_in.append(b - a)

    def dist(v):
        return None if not v else {"n": len(v), "p50": percentile(v, 50), "p95": percentile(v, 95), "p99": percentile(v, 99), "max": max(v)}

    tokens = sum(len(r.output_ids) for r, _ in all_reqs)
    return {"chunk": chunk, "short_itl_all_s": dist(gaps_all), "short_itl_during_long_prefill_s": dist(gaps_in),
            "long_ttft_s": dist([r.token_times[0] - r.arrival_time for r in longs]),
            "n_longs": len(longs), "n_shorts": len(shorts), "output_tokens_per_s": tokens / (t_end - t0),
            "iterations": len(eng.stats), "mean_batched_tokens": statistics.mean(s["batched_tokens"] for s in eng.stats),
            "max_batched_tokens": max(s["batched_tokens"] for s in eng.stats)}


def long_alone(model, corpus, chunk: int, args) -> dict:
    """The long prompt with nothing else running: how much does chunking slow its own first token?"""
    rng = random.Random(args.seed + 1)
    times = []
    for rep in range(args.alone_reps + 1):                               # first repetition warms up
        eng = make_engine(model, chunk, args.shorts, max(2048, args.max_seq_len))
        s = rng.randrange(0, len(corpus) - args.long_len)
        t = eng.clock.now()
        r = eng.add_request(corpus[s:s + args.long_len], SamplingParams(max_new_tokens=2))
        eng.run_until_idle()
        if rep:
            times.append(r.token_times[0] - t)
    return {"chunk": chunk, "ttft_s": statistics.median(times), "all_s": times,
            "iterations_to_first_token": -(-args.long_len // chunk) if chunk else 1}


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
        args.max_seq_len = model.config.max_seq_len
    model = to_inference(model, device, args.dtype)
    corpus = tok.encode(CORPUS.read_text(errors="ignore")[:300_000])
    result = {"model": label, "environment": describe_environment(device), "dtype": str(next(model.parameters()).dtype),
              "max_seq_len": model.config.max_seq_len, "args": {k: str(v) for k, v in vars(args).items()}, "alone": [], "scenarios": []}

    for chunk in args.chunks:
        a = long_alone(model, corpus, chunk, args)
        result["alone"].append(a)
        print(f"alone  chunk {chunk or 'off':>4}: long prompt ({args.long_len} tokens) TTFT {a['ttft_s'] * 1e3:7.1f} ms   "
              f"({a['iterations_to_first_token']} iteration(s))", flush=True)
    for chunk in args.chunks:
        s = run_scenario(model, corpus, chunk, args)
        result["scenarios"].append(s)
        a, d = s["short_itl_all_s"], s["short_itl_during_long_prefill_s"] or {}
        print(f"load   chunk {chunk or 'off':>4}: short ITL all p50 {a['p50'] * 1e3:6.1f} p99 {a['p99'] * 1e3:7.1f} max {a['max'] * 1e3:7.1f} ms (n={a['n']});  "
              f"during long prefill p50 {d.get('p50', float('nan')) * 1e3:6.1f} p99 {d.get('p99', float('nan')) * 1e3:7.1f} max {d.get('max', float('nan')) * 1e3:7.1f} ms (n={d.get('n', 0)});  "
              f"long TTFT p50 {s['long_ttft_s']['p50'] if s['long_ttft_s'] else float('nan'):5.2f} s (n={s['n_longs']});  {s['output_tokens_per_s']:6.1f} tok/s", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
