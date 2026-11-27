"""The GPU profiler summary (journal 065). The CUDA path cannot run here, so the arithmetic is tested on made-up events with the
fields `torch.profiler` really provides (checked against a real CPU event below)."""
from types import SimpleNamespace

import pytest
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from qwenmoe.infer.gpu_profile import summarize_device_events, union_length


def ev(name, start, end, device=DeviceType.CUDA, annotation=False):
    return SimpleNamespace(name=name, device_type=device, time_range=SimpleNamespace(start=start, end=end), is_user_annotation=annotation)


def test_overlapping_intervals_are_counted_once():
    assert union_length([(0, 10), (5, 12), (20, 25)]) == 17            # 0..12 and 20..25
    assert union_length([(0, 10), (2, 3), (10, 11)]) == 11             # contained, and touching
    assert union_length([(20, 25), (0, 10)]) == 15                     # order does not matter
    assert union_length([]) == 0


def test_the_summary_by_hand():
    # two steps. Kernels: gemm 0..100 and 300..400 us, attn 50..150 (overlaps the first gemm); one copy 500..520.
    events = [ev("gemm", 0, 100), ev("attn", 50, 150), ev("gemm", 300, 400), ev("Memcpy DtoH (Device -> Pinned)", 500, 520),
              ev("aten::mm", 0, 900, DeviceType.CPU), ev("ProfilerStep#1", 0, 1000, annotation=True)]
    s = summarize_device_events(events, steps=2, wall_s_per_step=0.001)
    busy = (150 + 100 + 20) / 1e6 / 2                                  # union 0..150, 300..400, 500..520
    assert s["available"] and s["gpu_busy_s_per_step"] == pytest.approx(busy)
    assert s["gpu_busy_fraction_of_profiled_step"] == pytest.approx(busy / 0.001)
    assert s["kernels_per_step"] == 1.5 and s["copies_per_step"] == 0.5 and s["copy_s_per_step"] == pytest.approx(20 / 1e6 / 2)
    assert [k["name"] for k in s["top_kernels"]] == ["gemm", "attn"]   # by total time: 200 us before 100 us
    assert s["top_kernels"][0] == {"name": "gemm", "calls_per_step": 1.0, "s_per_step": pytest.approx(200 / 1e6 / 2)}


def test_host_events_and_annotations_are_not_gpu_work():
    s = summarize_device_events([ev("aten::mm", 0, 10, DeviceType.CPU), ev("ProfilerStep#1", 0, 10, annotation=True)], 1, 0.001)
    assert s["available"] is False and "CUDA" in s["why"]


def test_bad_inputs_are_rejected():
    for steps, wall in ((0, 1.0), (1, 0.0)):
        with pytest.raises(ValueError):
            summarize_device_events([], steps, wall)


def test_a_real_profiler_event_has_the_fields_the_summary_reads():
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        torch.ones(8) @ torch.ones(8)
    e = prof.events()[0]
    assert isinstance(e.name, str) and e.device_type == DeviceType.CPU and e.time_range.end >= e.time_range.start
    assert hasattr(e, "is_user_annotation")
    assert summarize_device_events(prof.events(), 1, 0.001)["available"] is False
