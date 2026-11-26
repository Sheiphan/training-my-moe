"""KV-cache budget and the decode-step roofline, as pure arithmetic
(inference-engineering spec, Requirement 1.1-1.3).

Nothing here constructs a model or allocates a tensor, so it cannot run out
of memory on the very configuration it is estimating (journal 037's lesson:
an estimator that built a real model OOM-killed itself on an absurd config).
Hardware figures -- memory bandwidth, peak FLOP/s, memory size -- are always
*arguments*. This module ships no table of GPU specifications, so it cannot
assert a number about a named device; feed it a measurement
(`qwenmoe.infer.hardware`) or a figure you have sourced and labelled.

The picture it computes. Decoding one token for each of `B` sequences needs:

  bytes moved  = the weights the step reads  +  B * (KV bytes per sequence)
  FLOPs        = B * (matmul FLOPs per token + attention FLOPs per token)

The weights are read once per step no matter how big `B` is, so batching
amortizes them. The KV cache is read once *per sequence*, so batching does
not amortize it. That asymmetry is the whole story of decode: see
`docs/math/inference-engineering/047-kv-budget-and-the-roofline.md` for the derivations.

Two things here are specific to *this* model and are easy to get wrong:

* MoE. A decode step reads the dense weights plus only the experts some
  token in the batch was routed to. `experts_touched_per_layer` is how a
  caller says how many that was; the default is "all of them", an upper bound.
* MLA. This repo's `MLAAttention` re-decompresses the *whole* cached latent
  into per-head K and V on every step (`w_uk`, `w_uv` over the cached
  length), so its decode FLOPs grow with context length in a way GQA's do not.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from qwenmoe.config import ModelConfig

# The analytic parameter formula (verified exact against the real models in
# journal 037) lives in the capacity-check script. Importing it keeps one
# formula in the repo instead of two. A library module importing from
# `scripts/` is a layering wart: if `estimate_params` ever moves into
# `qwenmoe/train/scaling.py`, change this one import.
from scripts.check_capacity import estimate_params


def _require_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------
def head_dim(cfg: ModelConfig) -> int:
    return cfg.d_model // cfg.n_heads


def rope_head_dim(cfg: ModelConfig) -> int:
    """MLA's decoupled-RoPE width (`MLAAttention.rope_head_dim`)."""
    return head_dim(cfg) // 2


def kv_elements_per_token_per_layer(cfg: ModelConfig) -> int:
    """Numbers one layer caches for one token.

    GQA stores post-RoPE K and V for each KV head: `2 * n_kv_heads * head_dim`.
    MLA stores one shared latent plus one shared decoupled-RoPE key:
    `mla_latent_dim + rope_head_dim` (`MLAAttention.kv_cache_elements_per_token`).
    """
    if cfg.attention_variant == "mla":
        assert cfg.mla_latent_dim is not None  # guaranteed by ModelConfig validation
        return cfg.mla_latent_dim + rope_head_dim(cfg)
    return 2 * cfg.n_kv_heads * head_dim(cfg)


def kv_bytes_per_token(cfg: ModelConfig, dtype_bytes: int) -> int:
    """KV-cache bytes for one token across every layer."""
    _require_positive("dtype_bytes", dtype_bytes)
    return cfg.n_layers * kv_elements_per_token_per_layer(cfg) * dtype_bytes


def kv_bytes(cfg: ModelConfig, n_tokens: int, dtype_bytes: int) -> int:
    """KV-cache bytes for `n_tokens` cached tokens of one sequence."""
    if n_tokens < 0:
        raise ValueError(f"n_tokens must be >= 0, got {n_tokens}")
    return n_tokens * kv_bytes_per_token(cfg, dtype_bytes)


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def params_per_routed_expert(cfg: ModelConfig) -> int:
    """One expert's parameters: gate/up/down for GLU variants, up/down for plain GELU."""
    return (2 if cfg.activation == "gelu" else 3) * cfg.d_model * cfg.d_ff


@dataclass(frozen=True)
class WeightParams:
    """Parameter counts split the way a decode step reads them.

    `dense_read` is everything a step reads in full regardless of routing:
    attention, norms, routers, shared experts, and the output head (the tied
    embedding table *is* the head). It excludes the input embedding table of
    an *untied* model, which a step touches only `B` rows of.
    `per_expert` is one routed expert; a layer has `n_routed` of them and a
    step reads only the ones some token chose.
    """

    total: int
    active: int
    dense_read: int
    per_expert: int
    n_layers: int
    n_routed: int
    top_k: int


def weight_params(cfg: ModelConfig) -> WeightParams:
    total, active = estimate_params(cfg)
    # A dense FFN has no routed experts: everything is read every step.
    per_expert = 0 if cfg.ffn_type == "dense" else params_per_routed_expert(cfg)
    untied_input_table = 0 if cfg.tie_word_embeddings else cfg.vocab_size * cfg.d_model
    # `active` already includes `top_k` routed experts per layer; strip them to
    # get the part of the model that does not depend on routing.
    dense_read = active - cfg.n_layers * cfg.top_k * per_expert - untied_input_table
    return WeightParams(
        total=total,
        active=active,
        dense_read=dense_read,
        per_expert=per_expert,
        n_layers=cfg.n_layers,
        n_routed=cfg.n_routed_experts,
        top_k=cfg.top_k,
    )


def weight_bytes(cfg: ModelConfig, dtype_bytes: int) -> int:
    """Bytes the weights occupy in memory (all experts resident)."""
    _require_positive("dtype_bytes", dtype_bytes)
    return weight_params(cfg).total * dtype_bytes


def _check_experts_touched(cfg: ModelConfig, experts_touched_per_layer: float | None) -> float:
    if experts_touched_per_layer is None:
        return float(cfg.n_routed_experts)
    # One token already touches `top_k` distinct experts in every layer, and no
    # layer has more than `n_routed_experts`.
    if not (cfg.top_k <= experts_touched_per_layer <= cfg.n_routed_experts):
        raise ValueError(
            f"experts_touched_per_layer must be in [top_k={cfg.top_k}, "
            f"n_routed_experts={cfg.n_routed_experts}], got {experts_touched_per_layer}"
        )
    return float(experts_touched_per_layer)


def weight_bytes_read_per_step(
    cfg: ModelConfig, dtype_bytes: int, experts_touched_per_layer: float | None = None
) -> float:
    """Weight bytes one decode step reads: the dense part plus the routed
    experts touched. `None` means all of them, an upper bound. A float is
    allowed so an expected value (e.g. measured over many steps) can be used.
    """
    _require_positive("dtype_bytes", dtype_bytes)
    wp = weight_params(cfg)
    touched = _check_experts_touched(cfg, experts_touched_per_layer)
    return (wp.dense_read + wp.n_layers * touched * wp.per_expert) * dtype_bytes


# ---------------------------------------------------------------------------
# FLOPs
# ---------------------------------------------------------------------------
def _mla_decompress_params(cfg: ModelConfig) -> int:
    """`w_uk` + `w_uv` parameters of one MLA layer."""
    assert cfg.mla_latent_dim is not None
    return 2 * cfg.mla_latent_dim * cfg.n_heads * head_dim(cfg)


def decode_flops_per_token(cfg: ModelConfig, context_len: int) -> int:
    """FLOPs to decode one token when `context_len` keys are attended
    (including the new token's own).

    Matmul FLOPs are `2 x` the parameters the token is multiplied by: every
    dense parameter plus `top_k` routed experts per layer (that is `active`),
    minus the input-embedding lookup of an untied model (a gather, not a
    multiply). The RMSNorm gains are counted as if they were matmul weights;
    they are `(2L + 1) * d` parameters, negligible next to the rest.

    Attention adds `2 * ctx * n_heads * (d_k + d_v)` per layer for `q.k` and
    `p.v`. MLA's `w_uk`/`w_uv` are applied to every cached position, not just
    the new token, so their `2 * ctx * params` is added and their one-token
    share is removed from the matmul term.
    """
    _require_positive("context_len", context_len)
    wp = weight_params(cfg)
    untied_input_table = 0 if cfg.tie_word_embeddings else cfg.vocab_size * cfg.d_model
    matmul_params = wp.active - untied_input_table

    hd = head_dim(cfg)
    if cfg.attention_variant == "mla":
        d_k, d_v = hd + rope_head_dim(cfg), hd
        decompress = _mla_decompress_params(cfg)
        matmul_params -= cfg.n_layers * decompress
        decompress_flops = cfg.n_layers * 2 * context_len * decompress
    else:
        d_k = d_v = hd
        decompress_flops = 0

    attn_flops = cfg.n_layers * 2 * context_len * cfg.n_heads * (d_k + d_v)
    return 2 * matmul_params + attn_flops + decompress_flops


# ---------------------------------------------------------------------------
# The decode step and its roofline
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DecodeStep:
    batch: int
    context_len: int
    weight_bytes_read: float
    kv_bytes_read: float
    flops: float

    @property
    def bytes_moved(self) -> float:
        return self.weight_bytes_read + self.kv_bytes_read

    @property
    def intensity(self) -> float:
        """FLOPs per byte moved."""
        return self.flops / self.bytes_moved

    def memory_time_s(self, mem_bw_bytes_s: float) -> float:
        _require_positive("mem_bw_bytes_s", mem_bw_bytes_s)
        return self.bytes_moved / mem_bw_bytes_s

    def compute_time_s(self, peak_flops_s: float) -> float:
        _require_positive("peak_flops_s", peak_flops_s)
        return self.flops / peak_flops_s

    def lower_bound_s(self, mem_bw_bytes_s: float, peak_flops_s: float | None = None) -> float:
        """No step can finish faster than its memory traffic at full bandwidth,
        nor than its FLOPs at full compute; the bound is the larger. With no
        `peak_flops_s` only the memory bound is returned, which is the whole
        bound whenever the step is memory-bound."""
        t_mem = self.memory_time_s(mem_bw_bytes_s)
        if peak_flops_s is None:
            return t_mem
        return max(t_mem, self.compute_time_s(peak_flops_s))

    def bound_by(self, mem_bw_bytes_s: float, peak_flops_s: float) -> Literal["memory", "compute"]:
        return "memory" if self.intensity < ridge_point(mem_bw_bytes_s, peak_flops_s) else "compute"


def decode_step(
    cfg: ModelConfig,
    batch: int,
    context_len: int,
    dtype_bytes: int,
    *,
    kv_dtype_bytes: int | None = None,
    experts_touched_per_layer: float | None = None,
) -> DecodeStep:
    """Bytes and FLOPs of one decode step for `batch` sequences, each with
    `context_len` cached tokens (the new token included in the attended keys).
    `kv_dtype_bytes` defaults to `dtype_bytes` (set it for a quantized cache)."""
    _require_positive("batch", batch)
    _require_positive("context_len", context_len)
    kv_dtype = dtype_bytes if kv_dtype_bytes is None else kv_dtype_bytes
    return DecodeStep(
        batch=batch,
        context_len=context_len,
        weight_bytes_read=weight_bytes_read_per_step(cfg, dtype_bytes, experts_touched_per_layer),
        kv_bytes_read=batch * kv_bytes(cfg, context_len, kv_dtype),
        flops=batch * decode_flops_per_token(cfg, context_len),
    )


def decode_step_lower_bound_s(
    cfg: ModelConfig,
    batch: int,
    context_len: int,
    dtype_bytes: int,
    mem_bw_bytes_s: float,
    *,
    peak_flops_s: float | None = None,
    kv_dtype_bytes: int | None = None,
    experts_touched_per_layer: float | None = None,
) -> float:
    step = decode_step(
        cfg, batch, context_len, dtype_bytes,
        kv_dtype_bytes=kv_dtype_bytes, experts_touched_per_layer=experts_touched_per_layer,
    )
    return step.lower_bound_s(mem_bw_bytes_s, peak_flops_s)


def arithmetic_intensity(
    cfg: ModelConfig,
    batch: int,
    context_len: int,
    dtype_bytes: int,
    *,
    kv_dtype_bytes: int | None = None,
    experts_touched_per_layer: float | None = None,
) -> float:
    return decode_step(
        cfg, batch, context_len, dtype_bytes,
        kv_dtype_bytes=kv_dtype_bytes, experts_touched_per_layer=experts_touched_per_layer,
    ).intensity


def ridge_point(mem_bw_bytes_s: float, peak_flops_s: float) -> float:
    """FLOPs per byte at which a device stops being memory-bound:
    `peak FLOP/s / bandwidth`."""
    _require_positive("mem_bw_bytes_s", mem_bw_bytes_s)
    _require_positive("peak_flops_s", peak_flops_s)
    return peak_flops_s / mem_bw_bytes_s


def intensity_ceiling(
    cfg: ModelConfig,
    context_len: int,
    dtype_bytes: int,
    *,
    kv_dtype_bytes: int | None = None,
) -> float:
    """The limit of arithmetic intensity as the batch grows without bound:
    `flops per token / KV bytes per sequence`. Weights amortize away; the KV
    cache does not. If this is below the device's ridge point, no batch size
    makes decode compute-bound."""
    kv_dtype = dtype_bytes if kv_dtype_bytes is None else kv_dtype_bytes
    return decode_flops_per_token(cfg, context_len) / kv_bytes(cfg, context_len, kv_dtype)


def crossover_batch(
    cfg: ModelConfig,
    context_len: int,
    dtype_bytes: int,
    mem_bw_bytes_s: float,
    peak_flops_s: float,
    *,
    kv_dtype_bytes: int | None = None,
    experts_touched_per_layer: float | None = None,
) -> float | None:
    """Smallest (real-valued) batch at which a decode step reaches the
    device's ridge point, or `None` if it never does.

    Intensity is `B f / (W + B K)` with `f` the FLOPs per token, `W` the
    weight bytes read and `K` the KV bytes per sequence. Setting it equal to
    the ridge `r` and solving: `B = r W / (f - r K)`, which exists only when
    `f > r K` (the intensity ceiling exceeds the ridge). `experts_touched`
    is held fixed; in a real MoE it grows with `B`, so this is a lower bound
    on the true crossover for a MoE.
    """
    r = ridge_point(mem_bw_bytes_s, peak_flops_s)
    kv_dtype = dtype_bytes if kv_dtype_bytes is None else kv_dtype_bytes
    f = decode_flops_per_token(cfg, context_len)
    k = kv_bytes(cfg, context_len, kv_dtype)
    w = weight_bytes_read_per_step(cfg, dtype_bytes, experts_touched_per_layer)
    if f <= r * k:
        return None
    return r * w / (f - r * k)


# ---------------------------------------------------------------------------
# How many sequences fit
# ---------------------------------------------------------------------------
def max_concurrent_sequences(
    cfg: ModelConfig,
    dtype_bytes: int,
    memory_bytes: int,
    context_len: int,
    reserve_frac: float = 0.1,
    *,
    kv_dtype_bytes: int | None = None,
) -> int:
    """How many sequences of `context_len` cached tokens fit in
    `memory_bytes` once the weights are resident and `reserve_frac` of memory
    is set aside for activations, workspace and fragmentation.

    The reserve is a caller's assumption, not a measured constant; journal 044
    measured an estimator that under-reported memory by 1.77-2.06x, so treat
    the answer as an upper bound until it is checked on the device.
    """
    if not (0.0 <= reserve_frac < 1.0):
        raise ValueError(f"reserve_frac must be in [0, 1), got {reserve_frac}")
    if memory_bytes < 0:
        raise ValueError(f"memory_bytes must be >= 0, got {memory_bytes}")
    _require_positive("context_len", context_len)
    kv_dtype = dtype_bytes if kv_dtype_bytes is None else kv_dtype_bytes
    per_sequence = kv_bytes(cfg, context_len, kv_dtype)
    available = memory_bytes * (1.0 - reserve_frac) - weight_bytes(cfg, dtype_bytes)
    if available <= 0:
        return 0
    return math.floor(available / per_sequence)
