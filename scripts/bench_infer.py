#!/usr/bin/env python
"""Replay a workload against today's `generate()` and record every request.

This is the baseline every later inference task is measured against. One
request at a time, no batching.

Give it a workload file:

    uv run python scripts/bench_infer.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt \\
        --workload runs/infer_bench/my_run/workload.json --use-kv-cache --output-dir runs/infer_bench/my_run

or ask for a simple closed-loop one (constant prompt and output length) and it
writes that file into `--output-dir` for you:

    uv run python scripts/bench_infer.py --checkpoint ... --prompt-len 64 --output-len 48 \\
        --n-requests 20 --warmup-requests 2 --use-kv-cache --output-dir runs/infer_bench/p64_cache

`--output-dir` receives `workload.json` (the exact requests) and `results.jsonl`
(a header with hardware, torch version, dtype and flags; one line per request;
a summary). `runs/` is git-ignored: the numbers a journal entry quotes are
copied into its verify script as labelled MEASURED inputs.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
from pathlib import Path

import torch

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.infer.backends import GenerateBackend
from qwenmoe.infer.bench import SLO, MonotonicClock, run_workload, summarize, write_jsonl
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.workload import Distribution, Workload
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None, help="one of our own checkpoints")
    p.add_argument("--hf-dir", type=Path, default=None,
                   help="a downloaded dense Qwen3 folder instead (needs `--group realmodel`)")
    p.add_argument("--max-seq-len", type=int, default=4096, help="context cap for --hf-dir")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--workload", type=Path, default=None, help="a workload.json; omit to build a closed-loop one")
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--output-len", type=int, default=48)
    p.add_argument("--n-requests", type=int, default=20)
    p.add_argument("--warmup-requests", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--use-kv-cache", action="store_true")
    p.add_argument("--no-per-token-timing", action="store_true",
                   help="skip the per-token forward hook (only the total time is then known)")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="text the prompts are cut from")
    p.add_argument("--corpus-chars", type=int, default=300_000)
    p.add_argument("--slo-ttft", type=float, default=None, help="seconds; with --slo-tpot, reports goodput")
    p.add_argument("--slo-tpot", type=float, default=None, help="seconds per output token")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.workload is not None:
        workload = Workload.load(args.workload)
    else:
        workload = Workload(
            arrival="closed", concurrency=1,
            prompt_len=Distribution.constant(args.prompt_len),
            output_len=Distribution.constant(args.output_len),
            n_requests=args.n_requests, warmup_requests=args.warmup_requests, seed=args.seed,
            name=args.output_dir.name,
        )
    workload.save(args.output_dir / "workload.json")

    if (args.checkpoint is None) == (args.hf_dir is None):
        p.error("give exactly one of --checkpoint and --hf-dir")
    if args.hf_dir is not None:
        from qwenmoe.infer.hf_import import load_qwen3

        model, tokenizer = load_qwen3(args.hf_dir, max_seq_len=args.max_seq_len)
        checkpoint = {"step": None, "model_config": model.config, "hf_dir": str(args.hf_dir)}
    else:
        checkpoint = load_checkpoint(args.checkpoint)
        model = QwenMoEModel(checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        tokenizer = build_tokenizer_from_meta(checkpoint["tokenizer_meta"])
    device = select_device(args.device)
    model = to_inference(model, device, args.dtype)

    text = args.corpus.read_text(errors="ignore")[: args.corpus_chars]
    corpus_ids = tokenizer.encode(text)
    logger.info("corpus: %d chars -> %d tokens", len(text), len(corpus_ids))

    backend = GenerateBackend(
        model, tokenizer, corpus_ids, device,
        use_kv_cache=args.use_kv_cache, shared_prefix_len=workload.shared_prefix_len,
        per_token_timing=not args.no_per_token_timing,
    )
    logger.info("device=%s kv_cache=%s workload=%s n=%d", device, args.use_kv_cache, workload.name, workload.n_requests)

    records = run_workload(workload, backend, MonotonicClock())
    slo = SLO(args.slo_ttft, args.slo_tpot) if args.slo_ttft is not None and args.slo_tpot is not None else None
    summary = summarize(records, slo)

    header = {
        "environment": describe_environment(device),
        "dtype": args.dtype,
        "python": platform.python_version(),
        "git_commit": _git_commit(),
        "checkpoint": str(args.checkpoint) if args.checkpoint else checkpoint["hf_dir"],
        "checkpoint_step": checkpoint["step"],
        "model": {"d_model": checkpoint["model_config"].d_model, "n_layers": checkpoint["model_config"].n_layers,
                  "vocab_size": checkpoint["model_config"].vocab_size,
                  "max_seq_len": checkpoint["model_config"].max_seq_len},
        "backend_flags": backend.flags,
        "prompt_source": {"corpus": str(args.corpus), "chars": len(text), "tokens": len(corpus_ids)},
        "workload": workload.to_dict(),
    }
    write_jsonl(args.output_dir / "results.jsonl", header, records, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
