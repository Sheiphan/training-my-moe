"""An analytic model of expert parallelism: where the tokens go, how much crosses the links, and what an unbalanced step costs
(inference spec task 17, Requirement 9.3-9.4; journal 062, math doc 062).

**Every number this module returns is ESTIMATED.** It is arithmetic on a load vector and on bandwidths and rates that the caller
supplies. No multi-device run exists anywhere in this repository; the load vector is the only measured input, and it comes from
real routing (`moe_stats`). Each result dataclass carries `label = "estimated"` so the word travels with the number.

The setting. A layer has `N` experts spread over `G` devices, `N / G` each, contiguous (expert `e` on device `e // (N / G)`).
Attention is data-parallel: every device holds some of the batch's tokens. A token's `k` (token, expert) pairs are sent to the
devices that hold its experts (the **dispatch** all-to-all), run there, and the results come back (the **combine** all-to-all).

What it models, and what it ignores:
  * Volume. If a pair's expert is on a uniformly random device, a fraction `(G - 1) / G` of the pairs cross a link. Each crossing
    carries one activation, `d_model * dtype_bytes`, in each direction. Time per direction = bytes per device / link bandwidth + latency.
  * Straggler. An expert FFN's time on a device is `max(compute time, weight-read time)` (the roofline of math doc 047): compute
    scales with the tokens it received, weight reading with the number of distinct experts it touched. The step waits for the
    slowest device, so a layer's time is the **maximum** over devices, not the mean. The cost of imbalance is that maximum over the
    maximum of the same total spread evenly.
  * Ignored: overlap of communication with compute, link contention, routing that depends on the source device, expert replication,
    and anything the interconnect topology does. Each makes the real number differ from these.
"""
from __future__ import annotations

from dataclasses import dataclass

LABEL = "estimated"


def place_experts(n_experts: int, n_devices: int) -> list[int]:
    """Device of each expert, contiguous blocks. `n_devices` must divide `n_experts`."""
    if n_devices < 1 or n_experts % n_devices != 0:
        raise ValueError(f"{n_devices} devices must divide {n_experts} experts")
    per = n_experts // n_devices
    return [e // per for e in range(n_experts)]


def device_loads(loads: list[float], n_devices: int) -> list[float]:
    """Pairs (tokens) landing on each device: the sum of its experts' loads."""
    placement = place_experts(len(loads), n_devices)
    out = [0.0] * n_devices
    for e, load in enumerate(loads):
        out[placement[e]] += load
    return out


def device_touched(loads: list[float], n_devices: int) -> list[int]:
    """Distinct experts with a nonzero load on each device (the experts whose weights it must read)."""
    placement = place_experts(len(loads), n_devices)
    out = [0] * n_devices
    for e, load in enumerate(loads):
        if load > 0:
            out[placement[e]] += 1
    return out


def imbalance(values: list[float]) -> float:
    """`max / mean`, zeros included; 1.0 for an all-zero list."""
    total = sum(values)
    return 1.0 if total == 0 else max(values) / (total / len(values))


def all_to_all_bytes_per_direction(n_pairs: float, d_model: int, dtype_bytes: float, n_devices: int) -> float:
    """Total bytes crossing links in the dispatch (the combine is the same size): `P * (G - 1) / G * d_model * dtype_bytes`."""
    return n_pairs * (n_devices - 1) / n_devices * d_model * dtype_bytes


@dataclass(frozen=True)
class EPEstimate:
    """One layer, one step, expert-parallel. Every field is estimated (see the module docstring)."""
    label: str
    n_devices: int
    pairs: float
    device_load: list[float]
    device_touched: list[int]
    load_imbalance: float                   # max device load / mean device load
    bytes_per_direction_per_device: float   # what each device sends in the dispatch (and receives back in the combine)
    t_comm: float                           # dispatch + combine, seconds (bandwidth term plus two latencies)
    t_expert: float                         # the busiest device's expert time, seconds
    t_expert_balanced: float                # the same total work spread evenly (max over devices of the *mean* load, mean touched)
    t_layer: float                          # t_comm + t_expert
    straggler_slowdown: float               # t_expert / t_expert_balanced: what imbalance costs the expert part


def estimate_layer(loads: list[float], *, n_devices: int, top_k: int, d_model: int, dtype_bytes: float, link_bandwidth: float,
                   flops_per_pair: float, bytes_per_expert: float, mem_bandwidth: float, peak_flops: float,
                   link_latency: float = 0.0) -> EPEstimate:
    """Estimate one MoE layer's expert-parallel step from a measured per-expert load vector `loads` (pairs per expert).

    `flops_per_pair`: FLOPs of one (token, expert) FFN (for SwiGLU `6 * d_model * d_ff`). `bytes_per_expert`: weight bytes of one expert.
    `link_bandwidth`, `mem_bandwidth` in bytes/s; `peak_flops` in FLOP/s. Everything returned is estimated.
    A device's expert time is `max(load * flops_per_pair / peak_flops, touched * bytes_per_expert / mem_bandwidth)`."""
    if link_bandwidth <= 0 or mem_bandwidth <= 0 or peak_flops <= 0:
        raise ValueError("bandwidths and peak must be positive")
    n_experts = len(loads)
    place_experts(n_experts, n_devices)                                      # validates
    pairs = float(sum(loads))
    dl, dt = device_loads(loads, n_devices), device_touched(loads, n_devices)
    t_dev = [max(l * flops_per_pair / peak_flops, t * bytes_per_expert / mem_bandwidth) for l, t in zip(dl, dt)]
    # the same total spread evenly: every device gets pairs / G pairs and touches the mean number of experts
    even_load = pairs / n_devices
    even_touched = sum(dt) / n_devices
    t_even = max(even_load * flops_per_pair / peak_flops, even_touched * bytes_per_expert / mem_bandwidth)
    per_device = all_to_all_bytes_per_direction(pairs, d_model, dtype_bytes, n_devices) / n_devices
    t_comm = 2 * (per_device / link_bandwidth + link_latency) if n_devices > 1 else 0.0
    t_expert = max(t_dev)
    return EPEstimate(label=LABEL, n_devices=n_devices, pairs=pairs, device_load=dl, device_touched=dt, load_imbalance=imbalance(dl),
                      bytes_per_direction_per_device=per_device, t_comm=t_comm, t_expert=t_expert, t_expert_balanced=t_even,
                      t_layer=t_comm + t_expert, straggler_slowdown=(t_expert / t_even) if t_even > 0 else 1.0)
