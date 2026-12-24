"""Inference-engineering spec, task 2: `qwenmoe.infer.budget`.

Three kinds of test:
  * cross-checks against the *real* model and the *real* caches, so the
    formulas cannot drift from the code they describe;
  * a tiny config whose every figure is worked by hand in the comments, which
    is the same example `docs/math/inference-engineering/047-kv-budget-and-the-roofline.md` uses;
  * a check that nothing in the module builds a model.
"""
import dataclasses

import pytest
import torch

from configs.presets import SMOKE_TEST
from qwenmoe.config import ModelConfig
from qwenmoe.infer import budget
from qwenmoe.model.kv_cache import build_kv_cache
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.train.scaling import count_params
from scripts.check_capacity import kv_cache_bytes as capacity_kv_cache_bytes

VARIANTS = {
    "gqa": {},
    "gqa-mha": {"n_kv_heads": 4},
    "gqa-mqa": {"n_kv_heads": 1},
    "mla": {"attention_variant": "mla", "mla_latent_dim": 8},
    "untied": {"tie_word_embeddings": False},
    "gelu": {"activation": "gelu"},
}


def _cfg(name: str) -> ModelConfig:
    return dataclasses.replace(SMOKE_TEST, **VARIANTS[name])


# A tiny config small enough to work by hand. d_model=8, n_heads=2 -> head_dim=4.
TINY = ModelConfig(
    vocab_size=10, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=4,
    n_shared_experts=1, n_routed_experts=2, top_k=1, max_seq_len=16,
)
TINY_MLA = dataclasses.replace(TINY, attention_variant="mla", mla_latent_dim=4)


# ---------------------------------------------------------------------------
# KV cache bytes vs the real caches
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("batch,length", [(1, 1), (1, 7), (3, 12)])
def test_kv_bytes_equal_the_real_cache_nbytes(name, batch, length):
    cfg = _cfg(name)
    model = QwenMoEModel(cfg).eval()
    caches = build_kv_cache(model)
    ids = torch.randint(0, cfg.vocab_size, (batch, length))
    with torch.no_grad():
        model(ids, kv_caches=caches)
    real = sum(c.nbytes for c in caches)
    assert real == batch * budget.kv_bytes(cfg, length, dtype_bytes=4)


@pytest.mark.parametrize("name", ["gqa", "mla"])
def test_agrees_with_check_capacity_kv_cache_bytes(name):
    cfg = _cfg(name)
    assert budget.kv_bytes(cfg, 33, 4) * 5 == capacity_kv_cache_bytes(cfg, batch_size=5, seq_len=33)


def test_kv_bytes_by_hand():
    # GQA: 2 (K and V) x 1 kv head x head_dim 4 = 8 elements/token/layer
    assert budget.kv_elements_per_token_per_layer(TINY) == 8
    assert budget.kv_bytes_per_token(TINY, dtype_bytes=4) == 32
    assert budget.kv_bytes(TINY, 5, dtype_bytes=4) == 160
    # MLA: latent 4 + decoupled-RoPE key (head_dim // 2 = 2) = 6 elements
    assert budget.kv_elements_per_token_per_layer(TINY_MLA) == 6
    assert budget.kv_bytes_per_token(TINY_MLA, dtype_bytes=4) == 24
    # dtype scales it linearly
    assert budget.kv_bytes_per_token(TINY, dtype_bytes=2) == 16


def test_mla_cache_is_smaller_than_gqa_at_the_smoke_shape():
    assert budget.kv_bytes_per_token(_cfg("mla"), 4) < budget.kv_bytes_per_token(_cfg("gqa"), 4)


# ---------------------------------------------------------------------------
# Weights vs the real model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(VARIANTS))
def test_weight_params_match_the_real_model(name):
    cfg = _cfg(name)
    real = count_params(QwenMoEModel(cfg))
    wp = budget.weight_params(cfg)
    assert (wp.total, wp.active) == (real.total, real.active)
    untied = 0 if cfg.tie_word_embeddings else cfg.vocab_size * cfg.d_model
    # dense + routed experts reproduces active, and (all experts) total
    assert wp.dense_read + untied + cfg.n_layers * cfg.top_k * wp.per_expert == wp.active
    assert wp.dense_read + untied + cfg.n_layers * cfg.n_routed_experts * wp.per_expert == wp.total


def test_weight_bytes_by_hand():
    # Worked in docs/math/047: total 600 parameters, active 504, dense 408, expert 96.
    wp = budget.weight_params(TINY)
    assert (wp.total, wp.active, wp.dense_read, wp.per_expert) == (600, 504, 408, 96)
    assert budget.weight_bytes(TINY, 4) == 2400
    # all experts touched -> every weight is read
    assert budget.weight_bytes_read_per_step(TINY, 4) == 2400
    # one expert touched per layer -> dense + 1 expert
    assert budget.weight_bytes_read_per_step(TINY, 4, experts_touched_per_layer=1) == (408 + 96) * 4


def test_an_untied_model_does_not_read_its_input_embedding_table_in_full():
    tied, untied = _cfg("gqa"), _cfg("untied")
    table = tied.vocab_size * tied.d_model
    # The untied model stores one extra table but a step still reads only one full table (the head).
    assert budget.weight_bytes(untied, 4) - budget.weight_bytes(tied, 4) == table * 4
    assert budget.weight_bytes_read_per_step(untied, 4) == budget.weight_bytes_read_per_step(tied, 4)


def test_reading_fewer_experts_reads_fewer_bytes():
    cfg = _cfg("gqa")
    reads = [budget.weight_bytes_read_per_step(cfg, 4, t) for t in range(cfg.top_k, cfg.n_routed_experts + 1)]
    assert reads == sorted(reads) and len(set(reads)) == len(reads)
    assert reads[-1] == budget.weight_bytes_read_per_step(cfg, 4)  # None == all


@pytest.mark.parametrize("touched", [0, SMOKE_TEST.top_k - 0.5, SMOKE_TEST.n_routed_experts + 1])
def test_experts_touched_out_of_range_is_rejected(touched):
    with pytest.raises(ValueError):
        budget.weight_bytes_read_per_step(SMOKE_TEST, 4, experts_touched_per_layer=touched)


# ---------------------------------------------------------------------------
# FLOPs and the decode step, by hand
# ---------------------------------------------------------------------------
def test_decode_flops_by_hand_gqa():
    # matmul: 2 x active (504) = 1008. attention: 1 layer x 2 x ctx 5 x 2 heads x (4 + 4) = 160.
    assert budget.decode_flops_per_token(TINY, context_len=5) == 1008 + 160


def test_decode_flops_by_hand_mla_includes_the_decompression_of_the_whole_cache():
    wp = budget.weight_params(TINY_MLA)
    decompress = 2 * 4 * 2 * 4  # w_uk + w_uv = 2 x latent 4 x (n_heads 2 x head_dim 4) = 64 params
    ctx = 5
    # per-token matmul loses the one-token share of w_uk/w_uv ...
    matmul = 2 * (wp.active - decompress)
    # ... attention is q.k over (head_dim + rope = 6) and p.v over 4 ...
    attn = 2 * ctx * 2 * (6 + 4)
    # ... and w_uk/w_uv are applied to all `ctx` cached positions.
    assert budget.decode_flops_per_token(TINY_MLA, ctx) == matmul + attn + 2 * ctx * decompress


def test_mla_decode_flops_grow_faster_with_context_than_gqa():
    cfg_g, cfg_m = _cfg("gqa"), _cfg("mla")
    g = budget.decode_flops_per_token(cfg_g, 512) - budget.decode_flops_per_token(cfg_g, 1)
    m = budget.decode_flops_per_token(cfg_m, 512) - budget.decode_flops_per_token(cfg_m, 1)
    assert m > g


def _counted_attention_flops(cfg: ModelConfig, ctx: int) -> int:
    """FLOPs PyTorch counts for ONE decode token through layer 0's real attention
    module, with `ctx - 1` tokens already cached."""
    from torch.utils.flop_counter import FlopCounterMode

    model = QwenMoEModel(cfg).eval()
    attn = model.blocks[0].attn
    cache = build_kv_cache(model)[0]
    with torch.no_grad():
        attn(torch.randn(1, ctx - 1, cfg.d_model), torch.arange(ctx - 1), kv_cache=cache)
        with FlopCounterMode(display=False) as counter:
            attn(torch.randn(1, 1, cfg.d_model), torch.tensor([ctx - 1]), kv_cache=cache)
    return counter.get_total_flops()


@pytest.mark.parametrize("name", ["gqa", "gqa-mha", "mla"])
def test_context_dependent_flops_equal_what_torch_counts_in_the_real_attention(name):
    """An independent check of the FLOP model, not a restatement of it.

    The matmul part of `decode_flops_per_token` does not depend on context
    length, so the *difference* between two contexts is exactly the attention
    terms (scores, weighted sum, and for MLA the decompression of the cached
    latent). PyTorch's FLOP counter, run on the real module, must agree.
    Per layer, so scale by n_layers.
    """
    cfg = _cfg(name)
    lo, hi = 4, 33
    counted = _counted_attention_flops(cfg, hi) - _counted_attention_flops(cfg, lo)
    modelled = budget.decode_flops_per_token(cfg, hi) - budget.decode_flops_per_token(cfg, lo)
    assert modelled == counted * cfg.n_layers


def test_decode_step_by_hand():
    step = budget.decode_step(TINY, batch=3, context_len=5, dtype_bytes=4)
    assert step.weight_bytes_read == 2400
    assert step.kv_bytes_read == 3 * 160
    assert step.flops == 3 * 1168
    assert step.bytes_moved == 2880
    assert step.intensity == pytest.approx(3504 / 2880)
    assert step.memory_time_s(mem_bw_bytes_s=1000) == pytest.approx(2.88)
    assert step.compute_time_s(peak_flops_s=4000) == pytest.approx(3504 / 4000)
    # with ridge = 4000 / 1000 = 4 and intensity 1.2167, this step is memory-bound
    assert step.bound_by(1000, 4000) == "memory"
    assert step.lower_bound_s(1000, 4000) == pytest.approx(2.88)
    assert step.lower_bound_s(1000) == pytest.approx(2.88)
    assert budget.decode_step_lower_bound_s(TINY, 3, 5, 4, 1000) == pytest.approx(2.88)


def test_lower_bound_is_the_larger_of_the_two_times_when_compute_bound():
    step = budget.decode_step(TINY, batch=3, context_len=5, dtype_bytes=4)
    # absurdly slow compute makes the compute time the bound
    assert step.lower_bound_s(mem_bw_bytes_s=1e6, peak_flops_s=1.0) == pytest.approx(3504.0)
    assert step.bound_by(1e6, 1.0) == "compute"


def test_a_quantized_kv_cache_changes_only_the_kv_term():
    full = budget.decode_step(TINY, 3, 5, 4)
    quant = budget.decode_step(TINY, 3, 5, 4, kv_dtype_bytes=1)
    assert quant.weight_bytes_read == full.weight_bytes_read
    assert quant.kv_bytes_read == full.kv_bytes_read / 4
    assert quant.flops == full.flops


def test_intensity_rises_with_batch_but_never_passes_its_ceiling():
    ceiling = budget.intensity_ceiling(TINY, context_len=5, dtype_bytes=4)
    assert ceiling == pytest.approx(1168 / 160)  # 7.3: FLOPs per token over KV bytes per sequence
    values = [budget.arithmetic_intensity(TINY, b, 5, 4) for b in (1, 2, 8, 64, 4096, 10**7)]
    assert values == sorted(values)
    assert all(v < ceiling for v in values)
    assert values[-1] == pytest.approx(ceiling, rel=1e-3)


def test_crossover_batch_by_hand_and_when_it_does_not_exist():
    # ridge r = 4000/1000 = 4;  f = 1168, K = 160, W = 2400  ->  B = r W / (f - r K)
    b = budget.crossover_batch(TINY, 5, 4, mem_bw_bytes_s=1000, peak_flops_s=4000)
    assert b == pytest.approx(4 * 2400 / (1168 - 4 * 160))
    # at that batch the intensity equals the ridge
    step = budget.decode_step(TINY, batch=1, context_len=5, dtype_bytes=4)
    at_b = b * step.flops / (step.weight_bytes_read + b * 160)
    assert at_b == pytest.approx(4.0)
    # ridge 8 exceeds the ceiling 7.3: no batch size is ever compute-bound
    assert budget.crossover_batch(TINY, 5, 4, mem_bw_bytes_s=1000, peak_flops_s=8000) is None


# ---------------------------------------------------------------------------
# How many sequences fit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["gqa", "mla"])
def test_max_concurrent_sequences_is_exact_against_real_cache_bytes(name):
    """N sequences fit and N+1 do not, with the real caches' byte counts as the judge."""
    cfg = _cfg(name)
    length, dtype_bytes = 9, 4
    weights = budget.weight_bytes(cfg, dtype_bytes)
    memory = weights + 7 * budget.kv_bytes(cfg, length, dtype_bytes) + 100  # room for 7, with slack < 1 sequence
    n = budget.max_concurrent_sequences(cfg, dtype_bytes, memory, length, reserve_frac=0.0)
    assert n == 7

    def real_kv_bytes(batch: int) -> int:
        model = QwenMoEModel(cfg).eval()
        caches = build_kv_cache(model)
        with torch.no_grad():
            model(torch.randint(0, cfg.vocab_size, (batch, length)), kv_caches=caches)
        return sum(c.nbytes for c in caches)

    assert weights + real_kv_bytes(n) <= memory < weights + real_kv_bytes(n + 1)


def test_max_concurrent_sequences_edge_cases():
    cfg = _cfg("gqa")
    w = budget.weight_bytes(cfg, 4)
    assert budget.max_concurrent_sequences(cfg, 4, w - 1, 16) == 0          # weights alone do not fit
    assert budget.max_concurrent_sequences(cfg, 4, 0, 16) == 0
    roomy = budget.max_concurrent_sequences(cfg, 4, 10 * w, 16, reserve_frac=0.0)
    reserved = budget.max_concurrent_sequences(cfg, 4, 10 * w, 16, reserve_frac=0.5)
    assert reserved < roomy
    with pytest.raises(ValueError):
        budget.max_concurrent_sequences(cfg, 4, w, 16, reserve_frac=1.0)
    with pytest.raises(ValueError):
        budget.max_concurrent_sequences(cfg, 4, w, 0)


@pytest.mark.parametrize(
    "call",
    [
        lambda: budget.kv_bytes_per_token(TINY, 0),
        lambda: budget.kv_bytes(TINY, -1, 4),
        lambda: budget.decode_step(TINY, 0, 5, 4),
        lambda: budget.decode_step(TINY, 1, 0, 4),
        lambda: budget.ridge_point(0, 1),
        lambda: budget.ridge_point(1, 0),
    ],
)
def test_non_positive_inputs_are_rejected(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------------
# Pure arithmetic: it must be able to describe a model it could never build
# ---------------------------------------------------------------------------
def test_nothing_in_the_budget_module_builds_a_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("budget.py must not construct a model")

    monkeypatch.setattr(QwenMoEModel, "__init__", boom)
    monkeypatch.setattr(torch.nn.Linear, "__init__", boom)

    # ~1 trillion parameters: allocating this would be fatal, describing it must be free.
    huge = ModelConfig(
        vocab_size=200_000, d_model=16384, n_layers=120, n_heads=128, n_kv_heads=8, d_ff=32768,
        n_shared_experts=2, n_routed_experts=64, top_k=8, max_seq_len=131072,
    )
    assert budget.weight_bytes(huge, 2) > 10**12
    assert budget.kv_bytes_per_token(huge, 2) > 0
    assert budget.decode_step(huge, 64, 4096, 2).bytes_moved > 0
    assert budget.max_concurrent_sequences(huge, 2, 8 * 80 * 10**9, 4096) >= 0
