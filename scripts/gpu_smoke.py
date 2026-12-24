#!/usr/bin/env python
"""Run the engine-equals-`generate()` check on this machine's device, first thing on a rented GPU (journal 065).

    uv run python scripts/gpu_smoke.py --tiny --device cuda                                   # seconds, no checkpoint
    uv run python scripts/gpu_smoke.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device cuda \\
        --dtype float32 bfloat16 --output runs/gpu/smoke.json
    uv run --group realmodel python scripts/gpu_smoke.py --hf-dir <Qwen3-1.7B folder> --device cuda --dtype bfloat16

In float32 every engine configuration must give each request the tokens `generate()` gives it alone. In bfloat16 token
equality is not a valid test (`generate()` disagrees with itself there), so the float32 model is loaded beside it and the engine
may be no further from float32 than `generate()` is. One pass through the HTTP server is checked too. Any `MISMATCH`, error or
configuration whose feature never ran makes the exit code 1. See `qwenmoe/infer/smoke.py`. Run it before measuring anything: a
fast wrong answer is not a result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.precision import DTYPES, to_inference
from qwenmoe.infer.smoke import run_smoke, tiny_model_and_tokenizer
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tiny", action="store_true", help="a small random model built here: checks the kernels, not your checkpoint")
    src.add_argument("--checkpoint", type=Path)
    src.add_argument("--hf-dir", type=Path)
    p.add_argument("--max-seq-len", type=int, default=128,
                   help="context cap for --hf-dir. SMALL ON PURPOSE: the check sizes its tight pool from this cap, and at 512 or more eight short "
                        "prompts never overflow it, so preemption and prefix reuse are `not_exercised` (measured on Qwen3-1.7B: 512 fails, 256 "
                        "leaves the combined row idle, 128 exercises every row). The serving cap is a different, larger number")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--require-device", action="store_true", help="fail if the asked-for device is not available (no silent CPU fallback)")
    p.add_argument("--dtype", nargs="+", choices=list(DTYPES), default=list(DTYPES))
    p.add_argument("--new-tokens", type=int, default=24)
    p.add_argument("--no-server", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    return p


def load(args):
    if args.tiny:
        return tiny_model_and_tokenizer()
    if args.hf_dir is not None:
        from qwenmoe.infer.hf_import import load_qwen3

        return load_qwen3(args.hf_dir, max_seq_len=args.max_seq_len)
    from qwenmoe.model.transformer import QwenMoEModel

    ck = load_checkpoint(args.checkpoint)
    model = QwenMoEModel(ck["model_config"])
    model.load_state_dict(ck["model_state_dict"])
    return model, build_tokenizer_from_meta(ck["tokenizer_meta"])


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    device = select_device(args.device)
    if args.require_device and args.device != "auto" and device != args.device:
        print(f"asked for {args.device}, only {device} is available: failing instead of checking the wrong device", file=sys.stderr)
        return 2
    report = {"environment": describe_environment(device), "source": "tiny" if args.tiny else str(args.checkpoint or args.hf_dir), "runs": []}
    for dtype in args.dtype:
        model, tok = load(args)                       # reloaded per dtype: converting down and back up would not restore the weights
        model = to_inference(model, device, dtype)
        truth = None if dtype == "float32" else to_inference(load(args)[0], device, "float32")       # a second copy: the yardstick
        print(f"{report['source']} on {device} in {dtype}")
        report["runs"].append(run_smoke(model, tok, device, truth_model=truth, n_new=args.new_tokens, serve=not args.no_server))
    report["passed"] = all(r["passed"] for r in report["runs"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("PASSED" if report["passed"] else "FAILED: see the rows marked MISMATCH or error above")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
