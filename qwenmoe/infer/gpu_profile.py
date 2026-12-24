"""What the GPU did during a profiled region, from `torch.profiler`'s device events (inference spec task 5, GPU half; journal 065).

`profile_decode.py` measured the host side on MPS, where the profiler reports no kernel durations. On CUDA it does: every kernel
and every memory copy is an event with a start and an end on the device. Four numbers follow, per decode step:

  busy time      the **union** of the device events' intervals (two streams working at once count once). Divided by the step's
                 wall time, this is how much of a step the GPU is doing anything at all: the rest is the host.
  kernel count   how many kernels the step launched.
  copy time      the share of device events that are memory copies (host to device, device to host, device to device).
  top kernels    by total duration.

The limits: the profiler adds overhead to the host (the profiled step is slower than a plain one, so a busy *fraction* of it is a
lower bound on the plain step's), and the event names come from the driver. Only `summarize_device_events` is tested here, on
made-up events: **nothing in this file has run against a real GPU.**
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from torch.autograd import DeviceType

TOP_KERNELS = 12


def union_length(intervals: Iterable[tuple[float, float]]) -> float:
    """Total length covered by the intervals, counting overlaps once."""
    total, end = 0.0, float("-inf")
    for a, b in sorted(intervals):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total


def is_copy(name: str) -> bool:
    return name.lower().startswith(("memcpy", "memset"))


def summarize_device_events(events, steps: int, wall_s_per_step: float) -> dict:
    """`events`: `prof.events()` (times in microseconds). `steps`: decode steps inside the profiled region."""
    if steps < 1 or wall_s_per_step <= 0:
        raise ValueError("steps >= 1 and a positive wall time per step are required")
    device = [e for e in events if e.device_type == DeviceType.CUDA and not getattr(e, "is_user_annotation", False)]
    if not device:
        return {"available": False, "why": "the profiler reported no CUDA device events (only CUDA does; MPS and CPU do not)"}
    spans = [(e.time_range.start, e.time_range.end) for e in device]
    kernels = [e for e in device if not is_copy(e.name)]
    copies = [e for e in device if is_copy(e.name)]
    busy = union_length(spans) / 1e6 / steps
    by_name: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for e in kernels:
        by_name[e.name][0] += 1
        by_name[e.name][1] += (e.time_range.end - e.time_range.start) / 1e6
    top = sorted(by_name.items(), key=lambda kv: -kv[1][1])[:TOP_KERNELS]
    return {"available": True, "steps": steps, "profiled_wall_s_per_step": wall_s_per_step,
            "gpu_busy_s_per_step": busy, "gpu_busy_fraction_of_profiled_step": busy / wall_s_per_step,
            "kernels_per_step": len(kernels) / steps, "copies_per_step": len(copies) / steps,
            "copy_s_per_step": union_length([(e.time_range.start, e.time_range.end) for e in copies]) / 1e6 / steps,
            "top_kernels": [{"name": n, "calls_per_step": c / steps, "s_per_step": s / steps} for n, (c, s) in top]}
