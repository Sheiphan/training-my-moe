"""Measure the two numbers a roofline needs from the device in front of you:
sustained memory bandwidth and sustained matmul throughput.

`qwenmoe.infer.budget` takes hardware figures as arguments and ships no table
of GPU specifications, so it can never assert a number about a named device.
This module is how you get arguments that are *measured here* rather than
copied from a datasheet. Both probes report the best of several repetitions
(the fastest run is the closest to what the hardware can sustain; the slower
ones include interference from other processes), together with the spread, so
a noisy measurement says it is noisy.

    uv run python -m qwenmoe.infer.hardware --device mps

What these are *not*: the bandwidth probe is a streaming copy, an upper-ish
bound for a real kernel's achieved bandwidth; the matmul probe is a large
square GEMM, far better shaped than the skinny `(batch, d_model)` matmuls of
a decode step. A decode step will not reach either figure. They are ceilings
for the roofline, not predictions.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass

import torch


def _sync(device: str) -> None:
    # Asynchronous devices return from a launch immediately; without a sync the
    # clock times Python's enqueue rate, not the work (journal 042's CUDA lesson).
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _time_best(fn, device: str, reps: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    times = []
    for _ in range(reps):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append(time.perf_counter() - t0)
    return times


@dataclass(frozen=True)
class Measurement:
    value: float            # best (fastest-run) figure
    median: float           # median over the repetitions
    unit: str
    reps: int
    detail: str             # what exactly was timed

    @property
    def spread(self) -> float:
        """`median / best`: 1.0 means every run matched the best."""
        return self.median / self.value if self.value else float("nan")


def measure_bandwidth(
    device: str, dtype: torch.dtype = torch.float32, megabytes: int = 256, reps: int = 20, warmup: int = 3
) -> Measurement:
    """Sustained copy bandwidth in bytes/s. One timed op writes `y = x * 2`,
    which reads `x` and writes `y`: `2 * nbytes` of traffic."""
    n = megabytes * 1024 * 1024 // torch.empty((), dtype=dtype).element_size()
    x = torch.ones(n, dtype=dtype, device=device)
    y = torch.empty_like(x)
    nbytes = x.element_size() * x.nelement()

    times = _time_best(lambda: torch.mul(x, 2.0, out=y), device, reps, warmup)
    best, med = min(times), statistics.median(times)
    return Measurement(
        value=2 * nbytes / best,
        median=2 * nbytes / med,
        unit="bytes/s",
        reps=reps,
        detail=f"torch.mul(x, 2, out=y), x and y each {megabytes} MiB of {dtype}; traffic = 2 x {nbytes:,} bytes",
    )


def measure_matmul_flops(
    device: str, dtype: torch.dtype = torch.float32, n: int = 4096, reps: int = 20, warmup: int = 3
) -> Measurement:
    """Sustained dense matmul throughput in FLOP/s: an `n x n @ n x n` GEMM,
    `2 n^3` FLOPs."""
    a = torch.randn(n, n, dtype=dtype, device=device)
    b = torch.randn(n, n, dtype=dtype, device=device)
    times = _time_best(lambda: torch.matmul(a, b), device, reps, warmup)
    flops = 2 * n**3
    best, med = min(times), statistics.median(times)
    return Measurement(
        value=flops / best,
        median=flops / med,
        unit="FLOP/s",
        reps=reps,
        detail=f"{n}x{n} @ {n}x{n} in {dtype}; {flops:,} FLOPs",
    )


def describe_environment(device: str) -> dict:
    info = {
        "device": device,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    if device.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
        info["cuda"] = torch.version.cuda
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--device", default="mps", help="cpu, mps or cuda")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--megabytes", type=int, default=256)
    p.add_argument("--matmul-n", type=int, default=4096)
    p.add_argument("--reps", type=int, default=20)
    args = p.parse_args()
    dtype = getattr(torch, args.dtype)

    bw = measure_bandwidth(args.device, dtype, args.megabytes, args.reps)
    fl = measure_matmul_flops(args.device, dtype, args.matmul_n, args.reps)
    print(json.dumps({
        "environment": describe_environment(args.device),
        "bandwidth": {**asdict(bw), "spread": bw.spread},
        "matmul": {**asdict(fl), "spread": fl.spread},
    }, indent=2))


if __name__ == "__main__":
    main()
