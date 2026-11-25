#!/usr/bin/env python
"""Does a weight-streaming matmul stay at memory bandwidth as the number of rows B grows?  (inference spec task 8)

    uv run python scripts/probe_skinny_matmul.py --device mps

Decode multiplies a (B, d) activation by a (d_ff, d) weight. The roofline says that costs the weight's bytes,
whatever B is, until B is large enough to be compute-bound. This times exactly that product for several B on
8 distinct weights (so no cache can hold them) and prints the time and the weight bytes streamed per second.
It is a probe of one kernel family on one machine, not a model of the whole step: wall-clock, median of
`--reps - 1` timed repetitions after one warm-up, and the figures move by up to 2x between sessions on a loaded
machine (the shape of the curve, not the numbers, is what repeats).
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

from qwenmoe.infer.hardware import _sync
from qwenmoe.train.trainer import select_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--d-model", type=int, default=2048)
    p.add_argument("--d-ff", type=int, default=6144)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--reps", type=int, default=7)
    args = p.parse_args()
    device = select_device(args.device)
    weights = [torch.randn(args.d_ff, args.d_model, device=device) for _ in range(8)]
    wbytes = args.d_ff * args.d_model * 4
    print(f"device {device}; one weight = {wbytes:,} bytes (fp32); 8 distinct weights, 5 passes each repetition")
    for B in args.rows:
        x = torch.randn(B, args.d_model, device=device)
        times = []
        for _ in range(args.reps):
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(5):
                for w in weights:
                    x @ w.t()
            _sync(device)
            times.append((time.perf_counter() - t0) / 40)
        t = statistics.median(times[1:])
        print(f"B={B:>3}  {t * 1e3:7.3f} ms per matmul   {wbytes / t / 1e9:6.1f} GB/s of weight   "
              f"{2 * B * args.d_model * args.d_ff / t / 1e9:8.1f} GFLOP/s")


if __name__ == "__main__":
    main()
