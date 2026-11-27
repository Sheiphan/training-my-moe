#!/usr/bin/env python
"""Throughput against tail latency for three servers on one workload (inference spec task 10).

    uv run python scripts/bench_engine.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --workload task3 --rates 0.3 0.6 1.2 2.4 --output runs/infer_bench/engine/ours_task3.json
    uv run --group realmodel python scripts/bench_engine.py --hf-dir <Qwen3-1.7B folder> --max-seq-len 512 \\
        --device mps --workload mixed --rates 0.5 1.0 --n-requests 24 --output runs/infer_bench/engine/qwen3_mixed.json

For each arrival rate the same Poisson workload (same seed, so the same requests at the same instants) is replayed
against

  baseline   `generate()` one request at a time (the task 3 harness: `GenerateBackend` through `bench.run_workload`)
  static     the static-batching server of `engine_bench.py` (up to `--max-num-seqs` requests per batch, returned together)
  engine     the continuous-batching engine (task 10)

and each is summarised with `bench.summarize`. `--workload task3` is task 3's request shape (64-token prompts, 48-token
outputs, constant); `mixed` has prompts uniform in 32-96 and outputs uniform in 8-48, where a static batch wastes slots.
Every `EngineConfig` field tasks 9-12 own has a flag here (`block_size`, `num_blocks`, `max_num_seqs`,
`max_num_batched_tokens`, `preemption`, `block_headroom`, `max_queue`, `chunked_prefill`, `prefill_chunk_tokens`,
`prefix_caching`, and since task 14 `speculative`, `num_draft_tokens`); a pool small enough to force preemption is just
`--num-blocks 40`.

Limits: wall-clock on one laptop, `--n-requests` requests per point (default 60, of which 5 warm up): p50 and p95 are
resolved at that size and p99 is not (it needs 100); nothing here is a confidence interval.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.config import EngineConfig
from qwenmoe.infer.backends import GenerateBackend
from qwenmoe.infer.bench import SLO, MonotonicClock, run_workload, summarize
from qwenmoe.infer.engine import Engine, jsonl_sink
from qwenmoe.infer.engine_bench import run_engine_workload, run_static_batch_workload
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.workload import Distribution, Workload
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")


def workload_shape(name: str) -> tuple[Distribution, Distribution]:
    if name == "task3":
        return Distribution.constant(64), Distribution.constant(48)
    if name == "mixed":
        return Distribution("uniform", 32, 96), Distribution("uniform", 8, 48)
    if name == "shared":                                   # a long prompt of which `--shared-len` tokens are common to a fraction of requests
        return Distribution.constant(192), Distribution.constant(16)
    raise ValueError(name)


def add_engine_flags(p: argparse.ArgumentParser) -> None:
    """Every `EngineConfig` field as a flag (shared with `scripts/serve.py`, task 18)."""
    d = EngineConfig()
    p.add_argument("--block-size", type=int, default=d.block_size)
    p.add_argument("--num-blocks", type=int, default=d.num_blocks)
    p.add_argument("--max-num-seqs", type=int, default=d.max_num_seqs)
    p.add_argument("--max-num-batched-tokens", type=int, default=d.max_num_batched_tokens)
    p.add_argument("--preemption", choices=["recompute"], default=d.preemption)
    p.add_argument("--block-headroom", type=int, default=d.block_headroom)
    p.add_argument("--max-queue", type=int, default=d.max_queue)
    p.add_argument("--chunked-prefill", action="store_true", default=d.chunked_prefill)
    p.add_argument("--prefill-chunk-tokens", type=int, default=d.prefill_chunk_tokens)
    p.add_argument("--prefix-caching", action="store_true", default=d.prefix_caching)
    p.add_argument("--speculative", choices=["off", "ngram", "mtp"], default=d.speculative, help="task 14: the drafter the engine verifies")
    p.add_argument("--num-draft-tokens", type=int, default=d.num_draft_tokens)
    p.add_argument("--weight-quant", choices=["none", "int8", "int4"], default=d.weight_quant,
                   help="task 16: weight-only quantization of a copy of the model (dequantize-then-matmul: smaller, not faster)")
    p.add_argument("--quant-group-size", type=int, default=d.quant_group_size)
    p.add_argument("--kv-quant", choices=["none", "int8"], default=d.kv_quant, help="task 16: int8 paged KV cache")
    p.add_argument("--moe-gather-threshold", type=int, default=d.moe_gather_threshold,
                   help="task 17: MoE layers use the gather expert path below this many tokens per forward (0 = off)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--max-seq-len", type=int, default=4096, help="context cap for --hf-dir (the pool must hold one full sequence)")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--workload", choices=["task3", "mixed", "shared"], default="task3")
    p.add_argument("--shared-frac", type=float, default=0.0, help="share of requests that start with the common prefix (workload shared)")
    p.add_argument("--shared-len", type=int, default=160, help="length of the common prefix in tokens")
    p.add_argument("--rates", type=float, nargs="+", default=[0.3, 0.6, 1.2, 2.4])
    p.add_argument("--n-requests", type=int, default=60)
    p.add_argument("--warmup-requests", type=int, default=5)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--systems", nargs="+", choices=["baseline", "static", "engine"], default=["baseline", "static", "engine"])
    p.add_argument("--slo-ttft", type=float, default=2.0, help="seconds, for goodput")
    p.add_argument("--slo-tpot", type=float, default=0.12, help="seconds per token, for goodput")
    p.add_argument("--stats-dir", type=Path, default=None, help="write the engine's per-iteration JSON lines here")
    p.add_argument("--output", type=Path, default=None)
    add_engine_flags(p)
    return p


def engine_config(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(block_size=args.block_size, num_blocks=args.num_blocks, max_num_seqs=args.max_num_seqs,
                        max_num_batched_tokens=args.max_num_batched_tokens, preemption=args.preemption,
                        block_headroom=args.block_headroom, max_queue=args.max_queue,
                        chunked_prefill=args.chunked_prefill, prefill_chunk_tokens=args.prefill_chunk_tokens,
                        prefix_caching=args.prefix_caching, speculative=args.speculative, num_draft_tokens=args.num_draft_tokens,
                        weight_quant=args.weight_quant, quant_group_size=args.quant_group_size, kv_quant=args.kv_quant,
                        moe_gather_threshold=args.moe_gather_threshold)


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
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
    config = engine_config(args)
    corpus_ids = tok.encode(CORPUS.read_text(errors="ignore")[:300_000])
    prompt_len, output_len = workload_shape(args.workload)
    slo = SLO(args.slo_ttft, args.slo_tpot)
    result = {"model": label, "environment": describe_environment(device), "dtype": str(next(model.parameters()).dtype),
              "workload": args.workload, "engine_config": dataclasses.asdict(config),
              "max_seq_len": model.config.max_seq_len, "n_requests": args.n_requests, "warmup_requests": args.warmup_requests,
              "slo": {"ttft_s": args.slo_ttft, "tpot_s": args.slo_tpot}, "points": []}

    for rate in args.rates:
        w = Workload(arrival="poisson", rate_rps=rate, concurrency=None, prompt_len=prompt_len, output_len=output_len,
                     n_requests=args.n_requests, warmup_requests=args.warmup_requests, seed=args.seed,
                     shared_prefix_frac=args.shared_frac, shared_prefix_len=args.shared_len, name=f"{args.workload}_{rate}")
        for system in args.systems:
            clock = MonotonicClock()
            info: dict = {}
            if system == "baseline":
                backend = GenerateBackend(model, tok, corpus_ids, device, use_kv_cache=True, shared_prefix_len=args.shared_len if args.shared_frac else 0)
                records = run_workload(w, backend, clock)
            elif system == "static":
                records, info = run_static_batch_workload(w, model, corpus_ids, clock, device, args.max_num_seqs,
                                                              args.shared_len if args.shared_frac else 0)
            else:
                sink = None
                if args.stats_dir is not None:
                    args.stats_dir.mkdir(parents=True, exist_ok=True)
                    path = args.stats_dir / f"{args.workload}_{rate}.jsonl"
                    path.write_text("")
                    sink = jsonl_sink(path)
                records, info = run_engine_workload(w, Engine.from_model(model, config, clock, sink), corpus_ids,
                                                args.shared_len if args.shared_frac else 0)
            s = summarize(records, slo)
            result["points"].append({"rate": rate, "system": system, "summary": s, "info": info})
            ttft, e2e = s.get("ttft_s") or {}, s.get("e2e_s") or {}
            print(f"{args.workload} rate {rate:<4} {system:<8} offered {s.get('offered_requests_per_s') or 0:5.2f}/s  "
                  f"{s.get('output_tokens_per_s') or 0:7.1f} tok/s  ttft p50 {ttft.get('p50', float('nan')):6.2f} p95 {ttft.get('p95', float('nan')):6.2f}  "
                  f"e2e p50 {e2e.get('p50', float('nan')):6.2f} p95 {e2e.get('p95', float('nan')):6.2f}  "
                  f"good {s.get('good_fraction', float('nan')):.2f}  {info or ''}", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
