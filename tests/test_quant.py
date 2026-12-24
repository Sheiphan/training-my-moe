"""Quantization (inference spec task 16, Requirement 8).

Three oracles, from strongest to weakest.

1. **Arithmetic, exact.** Every weight reads back within half a quantization step of what was stored (`|w - q*s| <= s/2`,
   derived in math doc 061), a packed int4 byte round-trips every nibble, a 4-value example matches the hand computation.
2. **The fake-quant model.** A model whose weights were replaced, in plain `nn.Linear`s, by `dequantize(quantize(w))` is the
   *definition* of what the quantized model should compute. `QuantLinear` must equal it with `torch.equal`, which separates
   "the quantized layer does what it says" from "quantization costs quality" (the second is a measurement, not a test).
3. **Quality, as a stated measurement.** Whether the converted model still produces the original's tokens is an empirical
   fact about weights; tests here pin only what the tiny model's own numbers show (error ordering, and the engine's agreement
   with `generate()` *on the quantized model*), and `scripts/quantize.py` reports the real checkpoints.

KV cache: stored rows come back as `dequantize(quantize(row))`, within half a step, and the engine on an int8 cache is
row-independent (solo == batched == chunked == preempted), because a row is quantized on its own.

Tiny models need `quant_group_size` that divides their widths (32 for d_model, 12 for the MLA latent): the converter refuses
a non-dividing size instead of silently using another one, and a test pins that.
"""
import copy
import itertools

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwenmoe.config import EngineConfig
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.paged_cache import BlockPool, PagedBatch, PagedLatentKVCache, PagedLayerKVCache
from qwenmoe.infer.quant import (QMAX, QuantLinear, bytes_per_weight, count_quantized, dequantize_rows_int8, dequantize_weight,
                                 first_divergence, kv_bytes_per_token_per_layer, model_bytes, pack_int4, quantize_model, quantize_rows_int8,
                                 quantize_weight, unpack_int4)
from qwenmoe.infer.request import SamplingParams
from qwenmoe.model.generate import generate
from tests.test_infer_batch import PROMPTS, TOK, model_for, solo

N_NEW = 10


def expanded_scale(scale, n_in):
    g = n_in // scale.shape[1]
    return scale.float().repeat_interleave(g, dim=1)


# ---- (1) the arithmetic -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("group", [None, 8, 32, 64])
@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.float32])
def test_every_weight_reads_back_within_half_a_quantization_step(bits, group, scale_dtype):
    torch.manual_seed(0)
    w = torch.randn(24, 64) * 0.3
    w[3, 5] = 40.0                                   # an outlier: it widens only its own group's step
    w[7, :] = 0.0                                    # an all-zero row
    codes, scale = quantize_weight(w, bits, group, scale_dtype)
    err = (w - dequantize_weight(codes, scale, group)).abs()
    s = expanded_scale(scale, 64)
    assert bool((err <= s / 2 * (1 + 1e-6) + 1e-12).all()), float((err - s / 2).max())
    assert int(codes.abs().max()) == QMAX[bits]      # the largest value of a group uses the top code, so nothing is clipped
    assert bool((codes[7] == 0).all())
    assert bool((scale.float() > 0).all()), "a zero scale would be a 0/0 for the all-zero row"


@pytest.mark.parametrize("bits", [8, 4])
def test_the_largest_value_of_each_nonzero_group_uses_the_top_code(bits):
    torch.manual_seed(1)
    w = torch.randn(16, 64)
    codes, _ = quantize_weight(w, bits, 16)
    per_group_max = codes.reshape(16, 4, 16).abs().amax(-1)
    assert bool((per_group_max == QMAX[bits]).all())


def test_an_outlier_widens_only_its_own_groups_step():
    w = torch.full((1, 64), 0.1)
    w[0, 0] = 10.0
    _, scale = quantize_weight(w, 8, 16, torch.float32)
    assert float(scale[0, 0]) == pytest.approx(10.0 / 127)
    assert [float(x) for x in scale[0, 1:]] == [pytest.approx(0.1 / 127)] * 3


@pytest.mark.parametrize("bits,qmax", [(8, 127), (4, 7)])
def test_the_four_value_worked_example_of_the_math_doc(bits, qmax):
    """w = [0.9, -1.0, 0.3, 0.55], one group. s = max|w| / q_max = 1 / q_max; q = round(w / s). No value sits near a tie (a value
    exactly halfway between two codes, like 0.5 at q_max 7, rounds either way depending on how 1/7 is represented: the half-step
    bound holds for both, but a hand example should not depend on it)."""
    vals = [0.9, -1.0, 0.3, 0.55]
    w = torch.tensor([vals])
    codes, scale = quantize_weight(w, bits, None, torch.float32)
    s = 1.0 / qmax
    want = [round(x / s) for x in vals]
    assert codes.tolist() == [want]
    assert float(scale[0, 0]) == pytest.approx(s)
    back = dequantize_weight(codes, scale)
    assert [float(b) for b in back[0]] == [pytest.approx(c * s) for c in want]
    assert bool(((w - back).abs() <= s / 2 + 1e-7).all())


def test_a_scale_too_small_for_fp16_does_not_divide_by_zero():
    w = torch.full((2, 8), 1e-9)                       # amax / 127 underflows fp16
    codes, scale = quantize_weight(w, 8, None, torch.float16)
    assert torch.isfinite(dequantize_weight(codes, scale)).all()
    assert float((w - dequantize_weight(codes, scale)).abs().max()) <= 1e-9 * 1.001      # it all rounds to zero: error = |w|
    assert bool((scale.float() > 0).all())


def test_a_scale_that_overflows_fp16_is_an_error_not_infinities():
    with pytest.raises(ValueError, match="does not fit"):
        quantize_weight(torch.full((1, 8), 1e30), 8, None, torch.float16)


def test_bad_arguments_are_errors():
    w = torch.randn(4, 8)
    with pytest.raises(ValueError, match="divide"):
        quantize_weight(w, 8, 3)
    with pytest.raises(ValueError, match="bits"):
        quantize_weight(w, 5, 4)
    with pytest.raises(ValueError, match="matrix"):
        quantize_weight(torch.randn(8), 8, 4)


def test_packed_int4_round_trips_every_nibble_in_every_position():
    vals = list(range(-8, 8))
    pairs = torch.tensor([[a, b] for a, b in itertools.product(vals, vals)], dtype=torch.int8)        # all 256 byte values
    packed = pack_int4(pairs)
    assert packed.shape == (256, 1) and packed.dtype == torch.uint8
    assert sorted(packed.flatten().tolist()) == list(range(256))                    # a bijection onto the byte range
    assert torch.equal(unpack_int4(packed), pairs)
    row = torch.tensor([vals], dtype=torch.int8)
    assert torch.equal(unpack_int4(pack_int4(row)), row)                            # also along a long row


def test_int4_packing_puts_the_even_element_in_the_low_nibble():
    packed = pack_int4(torch.tensor([[3, -2]], dtype=torch.int8))
    assert int(packed[0, 0]) == (-2 + 8) * 16 + (3 + 8)


def test_int4_packing_rejects_odd_width_and_out_of_range_codes():
    with pytest.raises(ValueError, match="even"):
        pack_int4(torch.zeros(1, 3, dtype=torch.int8))
    with pytest.raises(ValueError, match="-8, 7"):
        pack_int4(torch.tensor([[8, 0]], dtype=torch.int8))


# ---- the layer --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [8, 4])
def test_forward_is_a_plain_linear_on_the_dequantized_weight(bits):
    torch.manual_seed(0)
    lin = nn.Linear(32, 20, bias=False)
    q = QuantLinear.from_linear(lin, bits, 16)
    x = torch.randn(3, 5, 32)
    assert torch.equal(q(x), F.linear(x, q.weight))
    assert q.weight.shape == lin.weight.shape and q.weight.dtype == torch.float32
    assert float((q.weight - lin.weight.detach()).abs().max()) <= float(expanded_scale(q.scale, 32).max()) / 2 * 1.001


@pytest.mark.parametrize("bits,group", [(8, 16), (4, 16), (4, None), (8, None)])
def test_stored_bytes_match_the_formula(bits, group):
    lin = nn.Linear(64, 10, bias=False)
    q = QuantLinear.from_linear(lin, bits, group)
    assert q.nbytes == pytest.approx(64 * 10 * bytes_per_weight(bits, group, 64, scale_bytes=2))
    assert model_bytes(q) == q.nbytes


def test_state_dict_round_trip_gives_the_same_outputs():
    torch.manual_seed(0)
    a = QuantLinear.from_linear(nn.Linear(32, 8, bias=False), 4, 16)
    b = QuantLinear.from_linear(nn.Linear(32, 8, bias=False), 4, 16)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 32)
    assert torch.equal(a(x), b(x))
    assert set(a.state_dict()) == {"qweight", "scale"}


def test_a_layer_with_a_bias_is_refused():
    with pytest.raises(ValueError, match="bias"):
        QuantLinear.from_linear(nn.Linear(8, 4, bias=True), 8, 4)


# ---- the converter ----------------------------------------------------------------------------------------------

def linear_names(model):
    return {n for n, m in model.named_modules() if isinstance(m, nn.Linear)}


def test_the_allow_list_is_exactly_what_the_docs_say():
    model = model_for("gqa_rope", mtp_depth=1)
    before = linear_names(model)
    q, rep = quantize_model(model, 8, 16)
    assert set(rep.converted) | {n for n, _ in rep.kept} == before
    assert all(n.endswith(".router.gate") or n.startswith("mtp_heads") for n, _ in rep.kept)
    assert rep.kept, "the router and the MTP head must be reported as kept"
    assert any(n == "lm_head" for n in rep.converted)
    assert all(leaf in {"w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down", "lm_head"} for leaf in (n.split(".")[-1] for n in rep.converted))
    assert count_quantized(q) == len(rep.converted)
    assert not any(n.endswith(".router.gate") for n in rep.converted)
    reasons = dict(rep.kept)
    assert "router" in reasons["blocks.0.moe.router.gate"]


def test_the_mtp_head_is_kept_whole_including_its_own_attention_and_ffn():
    model = model_for("gqa_rope", mtp_depth=1)
    inside = {n for n in linear_names(model) if n.startswith("mtp_heads")}
    assert {n.split(".", 2)[2] for n in inside} >= {"fuse", "attn.w_q", "ffn.w_gate"}       # it has allow-listed leaves to be tempted by
    q, rep = quantize_model(model, 8, 16)
    assert not [n for n in rep.converted if n.startswith("mtp_heads")]
    assert {n for n, _ in rep.kept if n.startswith("mtp_heads")} == inside
    assert count_quantized(q.mtp_heads) == 0


def test_things_that_are_not_converted_are_bit_identical_to_the_original():
    model = model_for("gqa_rope_qknorm_sigmoid", mtp_depth=1)
    q, _ = quantize_model(model, 4, 16)
    orig = dict(model.named_parameters())
    for name, p in q.named_parameters():                      # embedding, norms, router, MTP head: all the parameters left
        assert torch.equal(p, orig[name]), name
    assert torch.equal(q.embedding.weight, model.embedding.weight)


def test_model_bytes_counts_a_tied_weight_once():
    tied = model_for("gqa_rope", tie_word_embeddings=True)
    unique = sum(p.numel() * p.element_size() for p in tied.parameters())       # parameters() yields a shared weight once
    assert model_bytes(tied) == unique + sum(b.numel() * b.element_size() for b in tied.buffers())
    untied = model_for("gqa_rope", tie_word_embeddings=False)
    assert model_bytes(untied) - model_bytes(tied) == tied.embedding.weight.numel() * 4


def test_model_bytes_counts_one_tensor_registered_twice_once():
    """`buffers()` already skips the very same object; two *views* of one storage are different objects and must count once."""
    m = nn.Module()
    t = torch.zeros(10)
    m.register_buffer("a", t)
    m.register_buffer("b", t.view(10))
    m.register_buffer("c", torch.zeros(10))
    assert model_bytes(m) == 2 * 40


def test_the_original_model_is_untouched_unless_inplace():
    model = model_for("gqa_rope")
    state = {k: v.clone() for k, v in model.state_dict().items()}
    q, _ = quantize_model(model, 8, 16)
    assert q is not model and count_quantized(model) == 0
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
    same, _ = quantize_model(model, 8, 16, inplace=True)
    assert same is model and count_quantized(model) > 0


def test_a_group_size_that_does_not_divide_a_layer_names_the_layer():
    with pytest.raises(ValueError, match=r"lm_head: in_features 32 is not a multiple of group_size 64"):
        quantize_model(model_for("gqa_rope"), 8, 64)


def test_the_tied_lm_head_is_quantized_without_touching_the_embedding():
    model = model_for("gqa_rope", tie_word_embeddings=True)
    assert model.lm_head.weight is model.embedding.weight
    emb = model.embedding.weight.detach().clone()
    q, rep = quantize_model(model, 8, 16)
    assert "lm_head" in rep.converted and isinstance(q.lm_head, QuantLinear)
    assert torch.equal(q.embedding.weight, emb)
    with torch.no_grad():
        assert q(torch.tensor([[1, 2, 3]]))[0].shape[-1] == TOK.vocab_size


def fake_quant(model, bits, group):
    """The definition: the same model with every converted weight replaced, in a plain nn.Linear, by dequantize(quantize(w))."""
    fake = copy.deepcopy(model)
    q, rep = quantize_model(model, bits, group)
    for name in rep.converted:
        lin = fake.get_submodule(name)
        codes, scale = quantize_weight(lin.weight.data, bits, group)
        lin.weight = nn.Parameter(dequantize_weight(codes, scale, group))
    return fake, q


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("name,group", [("gqa_rope", 16), ("gqa_nope", 16), ("gqa_alibi", 16), ("gqa_rope_qknorm_sigmoid", 16), ("mla", 4)])
def test_quantized_model_equals_the_fake_quant_model_exactly(name, group, bits):
    model = model_for(name)
    fake, q = fake_quant(model, bits, group)
    ids = torch.tensor([[1, 5, 9, 3, 7, 2], [4, 4, 8, 1, 0, 6]])
    with torch.no_grad():
        assert torch.equal(q(ids)[0], fake(ids)[0])
    for p in PROMPTS[:4]:
        assert generate(q, TOK, p, max_new_tokens=8, temperature=0, use_kv_cache=True) == \
               generate(fake, TOK, p, max_new_tokens=8, temperature=0, use_kv_cache=True)


def test_the_explicit_trace_path_still_works_on_a_quantized_model():
    model = model_for("gqa_rope")
    q, _ = quantize_model(model, 8, 16)
    ids = torch.tensor([[1, 5, 9, 3, 7]])
    with torch.no_grad():
        fast = q(ids)[0]
        traced, _ = q.forward_with_trace(ids)
    assert torch.allclose(fast, traced, atol=1e-5)


def test_int4_costs_more_logit_error_than_int8_and_both_are_smaller():
    torch.manual_seed(0)
    model = model_for("gqa_rope")
    ids = torch.randint(0, TOK.vocab_size, (4, 12))
    with torch.no_grad():
        ref = model(ids)[0]
        err = {}
        for bits in (8, 4):
            q, rep = quantize_model(model, bits, 16)
            err[bits] = float((q(ids)[0] - ref).abs().mean())
            assert rep.bytes_after < rep.bytes_before
    assert 0 < err[8] < err[4]
    assert quantize_model(model, 4, 16)[1].bytes_after < quantize_model(model, 8, 16)[1].bytes_after


def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence([1, 2, 3], [1, 2]) is None            # compared on the common length
    assert first_divergence([], [1]) is None


def test_next_token_agreement_with_the_original_is_higher_for_int8_than_int4():
    """The greedy continuations of this tiny, high-entropy model drift apart within a few tokens even at int8 (its top two logits
    are close), which is why quality is measured as teacher-forced next-token agreement and perplexity on real checkpoints
    (`scripts/quantize.py`), not asserted as an equality here. What is stable is the ordering."""
    torch.manual_seed(0)
    model = model_for("gqa_rope")
    ids = torch.randint(0, TOK.vocab_size, (16, 16))
    with torch.no_grad():
        ref = model(ids)[0].argmax(-1)
        agree = {bits: float((quantize_model(model, bits, 16)[0](ids)[0].argmax(-1) == ref).float().mean()) for bits in (8, 4)}
    assert agree[8] > agree[4], agree


# ---- the engine -------------------------------------------------------------------------------------------------

def ecfg(model, **kw):
    cap = model.config.max_seq_len
    kw.setdefault("block_size", 4)
    kw.setdefault("prefill_chunk_tokens", cap)
    return EngineConfig(num_blocks=kw.pop("blocks", 64), max_num_seqs=4, max_num_batched_tokens=cap, **kw)


def run_engine(model, config, prompts=PROMPTS[:6]):
    eng = Engine.from_model(model, config)
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=N_NEW)) for p in prompts]
    eng.run_until_idle()
    return [r.output_ids for r in reqs], eng, reqs


def test_off_is_the_old_engine():
    model = model_for("gqa_rope")
    eng = Engine.from_model(model, ecfg(model))
    assert eng.runner.model is model and count_quantized(model) == 0 and eng.quant_report is None
    assert all(c.k_store.dtype == torch.float32 and c.kv_quant == "none" for c in eng.runner.caches)
    assert [c for c in eng.runner.caches if hasattr(c, "k_scale")] == []
    got, _, _ = run_engine(model, ecfg(model))
    assert got == [TOK.encode(t)[len(TOK.encode(p)):] for p, t in zip(PROMPTS[:6], solo(model, PROMPTS[:6], N_NEW))]


@pytest.mark.parametrize("weight_quant,bits", [("int8", 8), ("int4", 4)])
def test_the_engine_on_a_quantized_model_equals_generate_on_that_model(weight_quant, bits):
    model = model_for("gqa_rope")
    config = ecfg(model, weight_quant=weight_quant, quant_group_size=16)
    got, eng, _ = run_engine(model, config)
    q, _ = quantize_model(model, bits, 16)
    want = [TOK.encode(t)[len(TOK.encode(p)):] for p, t in zip(PROMPTS[:6], solo(q, PROMPTS[:6], N_NEW))]
    assert got == want
    assert count_quantized(model) == 0, "from_model must convert a copy, not the caller's model"
    assert eng.quant_report.bits == bits and eng.quant_report.bytes_after < eng.quant_report.bytes_before


def test_the_engine_refuses_a_group_size_that_does_not_divide_a_layer():
    model = model_for("gqa_rope")
    with pytest.raises(ValueError, match="group_size"):
        Engine.from_model(model, ecfg(model, weight_quant="int8", quant_group_size=64))


# ---- the KV cache -----------------------------------------------------------------------------------------------

def test_row_quantization_is_within_half_a_step_and_zero_rows_stay_zero():
    torch.manual_seed(0)
    x = torch.randn(5, 3, 16) * torch.tensor([0.01, 1.0, 100.0])[None, :, None]
    x[2, 1] = 0.0
    codes, scale = quantize_rows_int8(x)
    back = dequantize_rows_int8(codes, scale)
    assert codes.dtype == torch.int8 and scale.dtype == torch.float16 and scale.shape == (5, 3)
    assert bool(((x - back).abs() <= scale.float()[..., None] / 2 * (1 + 1e-6) + 1e-12).all())
    assert bool((back[2, 1] == 0).all())
    assert int(codes.abs().amax(-1)[0, 0]) == 127


def make_cache(kind="gqa", kv_quant="int8", blocks=8, bs=4, rows=2, H=2, d=8):
    pool = BlockPool(blocks, bs)
    batch = PagedBatch(pool, rows, 1, torch.device("cpu"))
    cache = PagedLayerKVCache(batch, H, d, torch.float32, kv_quant) if kind == "gqa" else PagedLatentKVCache(batch, 12, 4, torch.float32, kv_quant)
    return pool, batch, cache


def fill(pool, batch, cache, lengths, new_len):
    """A step of width `new_len` in which row b writes `lengths[b]` tokens (the rest of its row is left padding)."""
    from qwenmoe.infer.paged_cache import BlockTable
    tables = []
    for n in lengths:
        t = BlockTable(pool)
        t.extend(n)
        tables.append(t)
    batch.rebind(tables)
    batch.begin_step(new_len, list(lengths), extend=False)
    return tables


def test_int8_cache_returns_what_was_written_up_to_half_a_step_and_zero_padding():
    torch.manual_seed(0)
    pool, batch, cache = make_cache()
    fill(pool, batch, cache, [5, 3], 5)                          # row 1 has 3 real tokens in a width-5 step: 2 are padding
    k = torch.randn(2, 2, 5, 8)
    v = torch.randn(2, 2, 5, 8) * 5
    ko, vo = cache.append(k, v)
    assert ko.shape == (2, 2, 5, 8) and ko.dtype == torch.float32
    for got, want in ((ko, k), (vo, v)):
        codes, scale = quantize_rows_int8(want.transpose(1, 2))                              # (B, T, H, d), per (token, head)
        assert torch.equal(got.transpose(1, 2)[0], dequantize_rows_int8(codes, scale)[0])   # row 0: every token
        assert torch.equal(got.transpose(1, 2)[1, 2:], dequantize_rows_int8(codes, scale)[1, 2:])  # row 1's three real tokens
        assert float((got.transpose(1, 2)[0] - want.transpose(1, 2)[0]).abs().max()) <= float(scale.max()) / 2 * 1.001
    assert bool((ko[1, :, :2] == 0).all() and (vo[1, :, :2] == 0).all()), "left padding must read back as exact zeros"


def test_int8_cache_off_stores_in_the_model_dtype_and_is_the_old_path():
    pool, batch, cache = make_cache(kv_quant="none")
    assert cache.k_store.dtype == torch.float32 and not hasattr(cache, "k_scale")
    fill(pool, batch, cache, [4, 4], 4)
    k = torch.randn(2, 2, 4, 8)
    ko, _ = cache.append(k, k)
    assert torch.equal(ko, k)                                    # not "close": the very values


def test_the_mla_latent_cache_quantizes_per_token():
    torch.manual_seed(0)
    pool, batch, cache = make_cache("mla")
    fill(pool, batch, cache, [4, 4], 4)
    c = torch.randn(2, 4, 12)
    r = torch.randn(2, 1, 4, 4)
    co, ro = cache.append(c, r)
    assert co.shape == (2, 4, 12) and ro.shape == (2, 1, 4, 4)
    cc, cs = quantize_rows_int8(c)
    assert torch.equal(co, dequantize_rows_int8(cc, cs))
    assert float((ro - r).abs().max()) <= float(quantize_rows_int8(r)[1].max()) / 2 * 1.001


def test_copy_block_copies_the_scales_too():
    torch.manual_seed(0)
    pool, batch, cache = make_cache(rows=1)
    fill(pool, batch, cache, [4], 4)
    cache.append(torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
    src = batch.tables[0].blocks[0]
    dst = next(b for b in range(pool.num_blocks) if b != src)
    bs = pool.block_size
    assert float(cache.k_scale[src * bs:(src + 1) * bs].abs().min()) > 0 and float(cache.k_scale[dst * bs:(dst + 1) * bs].abs().max()) == 0
    cache.copy_block(src, dst)
    for store in (cache.k_store, cache.v_store, cache.k_scale, cache.v_scale):
        assert torch.equal(store[dst * bs:(dst + 1) * bs], store[src * bs:(src + 1) * bs])


@pytest.mark.parametrize("dtype_bytes", [4, 2])
def test_kv_bytes_per_token_follow_the_formula(dtype_bytes):
    pool, batch, cache = make_cache(rows=1)
    fill(pool, batch, cache, [4], 4)
    assert cache.nbytes == pool.n_used * pool.block_size * kv_bytes_per_token_per_layer(2, 8, "int8", dtype_bytes)
    assert kv_bytes_per_token_per_layer(2, 8, "none", dtype_bytes) == 2 * 2 * 8 * dtype_bytes
    assert kv_bytes_per_token_per_layer(2, 8, "int8", dtype_bytes) == 2 * 2 * (8 + 2)


@pytest.mark.parametrize("name", ["gqa_rope", "mla"])
def test_the_engine_builds_an_int8_cache_when_asked(name):
    model = model_for(name)
    eng = Engine.from_model(model, ecfg(model, kv_quant="int8"))
    assert all(c.kv_quant == "int8" for c in eng.runner.caches)
    stores = [c.k_store if hasattr(c, "k_store") else c.c_store for c in eng.runner.caches]
    assert all(st.dtype == torch.int8 for st in stores)


@pytest.mark.parametrize("name", ["gqa_rope", "gqa_alibi", "mla"])
def test_an_int8_kv_engine_is_row_independent_and_survives_every_feature(name):
    """Solo == batched == chunked == prefix-cached == preempted == speculative, all on the int8 cache: a row is quantized
    on its own, so nothing about the batch may change what it reads back."""
    model = model_for(name)
    base, _, _ = run_engine(model, ecfg(model, kv_quant="int8"))
    for p, expect in zip(PROMPTS[:6], base):
        alone, _, _ = run_engine(model, ecfg(model, kv_quant="int8"), [p])
        assert alone[0] == expect, p
    variants = [dict(chunked_prefill=True, prefill_chunk_tokens=5), dict(prefix_caching=True), dict(blocks=11),
                dict(speculative="ngram", num_draft_tokens=3)]
    for extra in variants:
        got, eng, reqs = run_engine(model, ecfg(model, kv_quant="int8", **extra))
        assert got == base, extra
        assert eng.pool.n_used == 0
    assert sum(r.n_preemptions for r in run_engine(model, ecfg(model, kv_quant="int8", blocks=11))[2]) > 0


def test_a_bad_kv_quant_is_an_error():
    pool = BlockPool(4, 4)
    with pytest.raises(ValueError, match="kv_quant"):
        PagedLayerKVCache(PagedBatch(pool, 1, 1, torch.device("cpu")), 2, 8, torch.float32, "int4")
