"""What a Mixture-of-Experts model reads and where its tokens go, measured from real routing
(inference spec task 17, Requirement 9; journal 062, math doc 062).

"MoE is cheap at inference" is true of FLOPs: a token runs through `top_k` of `N` experts. It is not automatically true of
**bytes**. A decode step reads the weights of every expert *any* token in the batch chose, so a batch of `T` tokens reads about
`N * (1 - (1 - k/N)^T)` experts per layer if routing were uniform, not `k`. At `T = 1` that equals a dense model with the same
active parameters; at `T = 8` of 8 experts it is about three times as many; the experts are mostly resident, not computed.
This module measures the real numbers.

`RoutingRecorder` hooks every `MoELayer` and keeps, per forward, the number of (token, expert) pairs routed to each expert.
`MoELayer` already caches that as `last_expert_counts` (written for the trainer's expert-utilization logging), so nothing in the model changed. Everything else here is
arithmetic on those counts.

The **imbalance factor** of a set of loads is `max(load) / mean(load)`, the mean taken over *all* experts, those that got no
tokens included: 1.0 is perfectly even, `N` is "one expert got everything".
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn as nn

import qwenmoe.model.moe as moe_module
from qwenmoe.config import ModelConfig
from qwenmoe.infer import budget


@dataclass
class RouteRecord:
    """One MoE layer's routing in one forward: `counts[e]` = pairs routed to expert `e`; `tokens` = real tokens that forward saw."""
    layer: int
    tokens: int
    counts: list[int]


class RoutingRecorder:
    """Context manager: while it is open every forward of every MoE layer appends a `RouteRecord` to `records`.

        with RoutingRecorder(model) as rec:
            ...run the model or the engine...
        summarize(rec.records, cfg)

    A forward with a `token_mask` counts only the real tokens (`MoELayer` drops padding before the router), so `tokens` is the
    number of real tokens, `counts.sum() / top_k`."""

    def __init__(self, model: nn.Module):
        self.layers = [(i, b.moe) for i, b in enumerate(model.blocks) if hasattr(b, "moe")]
        if not self.layers:
            raise ValueError("this model has no MoE layers (it is dense)")
        self.records: list[RouteRecord] = []
        self._handles = []

    def __enter__(self) -> "RoutingRecorder":
        for i, moe in self.layers:
            self._handles.append(moe.register_forward_hook(lambda m, inp, out, i=i: self._record(i, m)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _record(self, layer: int, moe: nn.Module) -> None:
        counts = moe.last_expert_counts.detach().cpu().tolist()
        self.records.append(RouteRecord(layer, sum(counts) // moe.top_k, counts))


class StackTimer:
    """Context manager (inference spec task 28, journal 069): times every call of `moe.py`'s `_stack_expert_weights`, the `torch.stack`
    that copies the weights of the experts a step touches into one tensor, once per weight matrix per layer, on *every* forward.

        with StackTimer(device) as st:
            ...run the engine...
        st.seconds, st.calls, st.bytes_copied

    It replaces the module-level function by a wrapper that synchronises the device before and after the call (otherwise an
    asynchronous device would be timed at launch, not at completion) and puts the original back on exit. The result of the call is the
    original's, unchanged. The synchronisation itself slows the run, so compare a timed run's `seconds` with the *same* run's total
    time, never with an unsynchronised run's."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.seconds = 0.0
        self.calls = 0
        self.bytes_copied = 0
        self._original = None

    def _sync(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def __enter__(self) -> "StackTimer":
        original = self._original = moe_module._stack_expert_weights

        def timed(routed_experts, expert_ids, name):
            self._sync()
            t = time.perf_counter()
            out = original(routed_experts, expert_ids, name)
            self._sync()
            self.seconds += time.perf_counter() - t
            self.calls += 1
            self.bytes_copied += out.numel() * out.element_size()
            return out

        moe_module._stack_expert_weights = timed
        return self

    def __exit__(self, *exc) -> None:
        moe_module._stack_expert_weights = self._original


# ---- arithmetic on counts -----------------------------------------------------------------------------------------

def distinct_touched(counts: list[int]) -> int:
    return sum(1 for c in counts if c > 0)


def imbalance_factor(loads: list[float]) -> float:
    """`max(load) / mean(load)` over all entries (zeros included). 1.0 is even. An all-zero list has no imbalance: 1.0."""
    total = sum(loads)
    return 1.0 if total == 0 else max(loads) / (total / len(loads))


def expected_touched_uniform(n_experts: int, top_k: int, tokens: int) -> float:
    """Distinct experts a layer touches for `tokens` tokens if every token picked its `top_k` experts uniformly and independently:
    an expert is missed by one token with probability `1 - k/N`, by all `T` with `(1 - k/N)^T`, so `N (1 - (1 - k/N)^T)`."""
    return n_experts * (1.0 - (1.0 - top_k / n_experts) ** tokens)


def routed_expert_bytes_read(touched_per_layer: float, cfg: ModelConfig, dtype_bytes: float) -> float:
    """Bytes of routed-expert weights one step reads when each layer touches `touched_per_layer` experts."""
    return cfg.n_layers * touched_per_layer * budget.params_per_routed_expert(cfg) * dtype_bytes


def step_weight_bytes(touched_per_layer: float, cfg: ModelConfig, dtype_bytes: float) -> float:
    """All weight bytes one decode step reads: the part every token uses plus the touched routed experts."""
    wp = budget.weight_params(cfg)
    return (wp.dense_read + cfg.n_layers * touched_per_layer * wp.per_expert) * dtype_bytes


def dense_equal_active_bytes(cfg: ModelConfig, dtype_bytes: float) -> float:
    """What a *dense* model with the same number of active parameters reads per step: all of them, always. For an MoE at `T = 1`
    this is exactly what it reads (`top_k` experts touched per layer); the MoE only reads more when `T > 1`."""
    return budget.weight_params(cfg).active * dtype_bytes


@dataclass
class PointSummary:
    """Routing statistics of all forwards that saw `tokens` tokens."""
    tokens: int
    forwards: int                                  # records (layer-forwards) behind this point
    touched_mean: float                            # distinct experts per layer, mean over records
    touched_uniform: float                         # the uniform-routing prediction for the same `tokens`
    imbalance_mean: float                          # mean over records of max/mean of that forward's per-expert counts
    per_layer_touched: dict[int, float] = field(default_factory=dict)


def summarize(records: list[RouteRecord], cfg: ModelConfig) -> dict[int, PointSummary]:
    """Group records by the number of tokens the forward saw. Returns `{tokens: PointSummary}`."""
    by_tokens: dict[int, list[RouteRecord]] = defaultdict(list)
    for r in records:
        by_tokens[r.tokens].append(r)
    out = {}
    for t, rs in sorted(by_tokens.items()):
        per_layer = defaultdict(list)
        for r in rs:
            per_layer[r.layer].append(distinct_touched(r.counts))
        out[t] = PointSummary(
            tokens=t, forwards=len(rs),
            touched_mean=sum(distinct_touched(r.counts) for r in rs) / len(rs),
            touched_uniform=expected_touched_uniform(cfg.n_routed_experts, cfg.top_k, t),
            imbalance_mean=sum(imbalance_factor(r.counts) for r in rs) / len(rs),
            per_layer_touched={l: sum(v) / len(v) for l, v in sorted(per_layer.items())},
        )
    return out


def aggregate_load(records: list[RouteRecord], layer: int) -> list[int]:
    """Total pairs per expert over every record of one layer (for the long-run imbalance factor of real text)."""
    rs = [r for r in records if r.layer == layer]
    return [sum(r.counts[e] for r in rs) for e in range(len(rs[0].counts))]


def bytes_vs_dense(touched_per_layer: float, cfg: ModelConfig, dtype_bytes: float) -> dict[str, float]:
    """The comparison of Requirement 9.2: weight bytes one step reads with `touched_per_layer` experts per layer, against a dense
    model of equal active parameters, and the ratio."""
    moe = step_weight_bytes(touched_per_layer, cfg, dtype_bytes)
    dense = dense_equal_active_bytes(cfg, dtype_bytes)
    return {"moe_bytes": moe, "dense_equal_active_bytes": dense, "ratio": moe / dense}


def binomial_sd_of_touched(n_experts: int, top_k: int, tokens: int) -> float:
    """Standard deviation of the distinct-expert count under uniform independent routing, for judging whether a measured mean
    differs from the uniform prediction: Var = N q (1 - q) + N (N - 1) (r - q^2) with q = P(an expert is touched) and r = P(two given
    experts are both touched)."""
    N, k, T = n_experts, top_k, tokens
    p_miss = (1 - k / N) ** T
    q = 1 - p_miss
    # both missed: each token must avoid both: C(N-2,k)/C(N,k) = (N-k)(N-k-1)/(N(N-1))
    both_miss = (((N - k) * (N - k - 1)) / (N * (N - 1))) ** T
    r = 1 - 2 * p_miss + both_miss
    var = N * q * (1 - q) + N * (N - 1) * (r - q * q)
    return math.sqrt(max(var, 0.0))


def simulate_uniform_routing(n_experts: int, top_k: int, tokens: int, trials: int = 20_000, seed: int = 0) -> dict[str, float]:
    """What a router that picks `top_k` of `n_experts` uniformly at random for each of `tokens` tokens would show, averaged over `trials`
    batches: mean distinct experts touched and mean imbalance factor (max/mean over all experts). Seeded, so a given call is repeatable.

    This is the baseline against which a *measured* imbalance should be read: with few tokens even a perfectly uniform router gives an
    uneven batch (16 pairs over 8 experts cannot be 2 each), so a measured factor of 2 at a batch of 8 is not evidence of a skewed router."""
    g = torch.Generator().manual_seed(seed)
    scores = torch.rand(trials, tokens, n_experts, generator=g)
    chosen = scores.topk(top_k, dim=-1).indices                                   # (trials, tokens, k): k distinct experts per token, uniformly
    counts = torch.zeros(trials, n_experts, dtype=torch.long).scatter_add_(1, chosen.reshape(trials, -1), torch.ones(trials, tokens * top_k, dtype=torch.long))
    touched = (counts > 0).sum(-1).float()
    imbalance = counts.max(-1).values.float() / (counts.sum(-1).float() / n_experts)
    return {"touched": float(touched.mean()), "imbalance": float(imbalance.mean()), "trials": trials}
