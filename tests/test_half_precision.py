"""Half precision must change the weights and the matmuls, not the positions and not the sampling (journal 065).

Two bugs, both found while adding `--dtype` for the GPU session, and both invisible to an "engine equals generate()" check
because the two sides shared them:

1. `model.to(torch.bfloat16)` also cast the position buffers, so RoPE ran with frequencies rounded to 8 bits instead of the
   model's own (a small measured effect on quality, journal 065);
2. sampling took its softmax and running sum in the logits' dtype, so in bf16 a large share of the probability mass sat on
   tokens a draw could never return.
"""
import pytest
import torch

from qwenmoe.model.generate import draw_from_cdf, filtered_probs
from qwenmoe.model.positional import AlibiBias, RotaryEmbedding
from tests.test_infer_batch import model_for

HALF = [torch.bfloat16, torch.float16]


def formula(head_dim, theta):
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))


@pytest.mark.parametrize("dtype", HALF)
@pytest.mark.parametrize("head_dim,theta", [(8, 10000.0), (128, 1e6)])
def test_rope_frequencies_stay_exact_when_the_module_is_converted(dtype, head_dim, theta):
    rope = RotaryEmbedding(head_dim, theta).to(dtype)
    assert rope.inv_freq.dtype == torch.float32
    assert torch.equal(rope.inv_freq, formula(head_dim, theta))
    assert not torch.equal(formula(head_dim, theta).to(dtype).float(), formula(head_dim, theta))   # the rounding the fix avoids is real


def test_every_way_of_converting_a_whole_model_keeps_the_positions():
    want = None
    for convert in (lambda m: m.to(torch.bfloat16), lambda m: m.half(), lambda m: m.to("cpu", torch.bfloat16),
                    lambda m: m.to(torch.bfloat16).to(torch.float32)):
        m = convert(model_for(max_seq_len=64))
        ropes = [x for x in m.modules() if isinstance(x, RotaryEmbedding)]
        assert ropes
        for r in ropes:
            want = formula(r.head_dim, r.theta)
            assert r.inv_freq.dtype == torch.float32 and torch.equal(r.inv_freq, want)
        assert "inv_freq" not in " ".join(m.state_dict())                      # still not saved in checkpoints


def test_the_weights_really_are_half_precision_after_conversion():
    m = model_for(max_seq_len=64).to(torch.bfloat16)
    assert {p.dtype for p in m.parameters()} == {torch.bfloat16}


def test_angles_far_along_a_sequence_are_the_float32_angles():
    positions = torch.arange(0, 4096, 511)
    full, half = RotaryEmbedding(128, 1e6), RotaryEmbedding(128, 1e6).to(torch.bfloat16)
    assert torch.equal(half.positional_trace(positions), full.positional_trace(positions))


def test_alibi_slopes_stay_exact_too():
    # 16 heads: every other slope is 2^(-k/2), which bf16 rounds (with 8 heads or fewer they are all exact powers of two)
    full = AlibiBias(16)
    half = AlibiBias(16).to(torch.bfloat16)
    assert half.slopes.dtype == torch.float32 and torch.equal(half.slopes, full.slopes)
    assert not torch.equal(full.slopes.to(torch.bfloat16).float(), full.slopes)


def test_the_float32_and_float64_paths_are_unchanged():
    rope = RotaryEmbedding(16)
    assert rope.inv_freq.dtype == torch.float32 and torch.equal(rope.inv_freq, formula(16, 10000.0))
    wide = RotaryEmbedding(16).double()                                        # as before: double() widens the float32 values
    assert wide.inv_freq.dtype == torch.float64 and torch.equal(wide.inv_freq, formula(16, 10000.0).double())


def test_a_converted_model_keeps_its_buffers_on_the_new_device():
    if not torch.backends.mps.is_available() and not torch.cuda.is_available():
        pytest.skip("needs an accelerator")
    dev = "cuda" if torch.cuda.is_available() else "mps"
    rope = RotaryEmbedding(16).to(dev, torch.bfloat16)
    assert rope.inv_freq.device.type == dev and rope.inv_freq.dtype == torch.float32


# ---- sampling ------------------------------------------------------------------------------------------------------------

def logits(vocab=4097):
    return torch.randn(1, vocab, generator=torch.Generator().manual_seed(0)) * 2.0


def test_probabilities_are_float32_whatever_the_logits_are():
    half = logits().to(torch.bfloat16)
    p = filtered_probs(half, 1.0, None, None)
    assert p.dtype == torch.float32 and torch.equal(p, filtered_probs(half.float(), 1.0, None, None))


@pytest.mark.parametrize("kw", [dict(top_k=None, top_p=None), dict(top_k=50, top_p=None), dict(top_k=None, top_p=0.9), dict(top_k=40, top_p=0.95, min_p=0.01)])
def test_float32_logits_give_exactly_the_old_probabilities(kw):
    x = logits(256)
    from qwenmoe.model.generate import filter_min_p, filter_top_k, filter_top_p

    s = x / 0.8
    if kw.get("top_k"):
        s = filter_top_k(s, kw["top_k"])
    if kw.get("top_p"):
        s = filter_top_p(s, kw["top_p"])
    if kw.get("min_p"):
        s = filter_min_p(s, kw["min_p"])
    assert torch.equal(filtered_probs(x, 0.8, **kw), torch.softmax(s, dim=-1))


def test_every_token_with_probability_can_be_drawn_from_half_precision_logits():
    """The failing case: a bf16 running sum over 4,097 tokens stops growing for small steps, so those tokens cannot be drawn."""
    p = filtered_probs(logits().to(torch.bfloat16), 1.0, None, None)
    cdf = p.cumsum(-1)
    step = torch.diff(cdf[0], prepend=cdf.new_zeros(1))
    assert float(p[0][step <= 0].sum()) < 1e-4
    # and what the old arithmetic did, for contrast: the same probabilities summed in bf16 lose a large share of the mass
    old = torch.softmax(logits().to(torch.bfloat16), dim=-1)
    old_step = torch.diff(old.cumsum(-1)[0], prepend=old.new_zeros(1))
    assert float(old.float()[0][old_step <= 0].sum()) > 0.2


def test_a_draw_given_half_precision_probabilities_is_the_float32_draw():
    p = torch.softmax(logits(), dim=-1)
    half = p.to(torch.bfloat16)
    us = torch.rand(200, 1, generator=torch.Generator().manual_seed(3))
    for u in us:
        assert int(draw_from_cdf(half, u[None])) == int(draw_from_cdf(half.float(), u[None]))
    assert len({int(draw_from_cdf(half, u[None])) for u in us}) > 100           # many distinct tokens, not a handful of big ones
