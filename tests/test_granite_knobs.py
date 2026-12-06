"""The four scalars Granite-3.0 MoE multiplies in (inference spec task 26, journal 067): `attention_scale`,
`embedding_multiplier`, `residual_multiplier`, `logits_scaling`. No `transformers` needed.

Each knob is checked against an independent statement of what it means, not against a copy of its own code:
dividing the logits by s; an embedding table whose rows were multiplied by m; an attention output matrix whose rows were
multiplied by r; queries multiplied by s*sqrt(head_dim). Models use `init_std=0.6`, because a default-init tiny model is
nearly context-blind and would let a knob that does nothing pass."""
import math

import pytest
import torch

from qwenmoe.config import ModelConfig
from qwenmoe.model.transformer import QwenMoEModel

KNOBS = dict(attention_scale=0.3, embedding_multiplier=3.0, residual_multiplier=0.5, logits_scaling=2.0)


def _cfg(**over):
    base = dict(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=16, n_shared_experts=0,
                n_routed_experts=4, top_k=2, max_seq_len=64, init_std=0.6, tie_word_embeddings=False)
    return ModelConfig(**(base | over))


def _pair(**over):
    """Two models with identical weights; the second has the knobs set."""
    torch.manual_seed(0)
    plain = QwenMoEModel(_cfg()).eval()
    other = QwenMoEModel(_cfg(**over)).eval()
    other.load_state_dict(plain.state_dict())
    return plain, other


IDS = torch.randint(0, 50, (2, 11), generator=torch.Generator().manual_seed(3))


def test_defaults_are_the_old_behaviour():
    c = ModelConfig(vocab_size=10)
    assert (c.attention_scale, c.embedding_multiplier, c.residual_multiplier, c.logits_scaling) == (None, 1.0, 1.0, 1.0)
    m = QwenMoEModel(_cfg())
    assert m.embedding_multiplier == 1.0 and m.logits_scaling == 1.0
    assert all(b.residual_multiplier == 1.0 and b.attn._sdpa_scale == {} for b in m.blocks)   # no kwarg reaches SDPA
    assert set(m.state_dict()) == set(QwenMoEModel(_cfg(**KNOBS)).state_dict())               # the knobs add no parameters


@pytest.mark.parametrize("bad", [dict(attention_scale=0.0), dict(attention_scale=-1.0), dict(embedding_multiplier=0.0),
                                 dict(residual_multiplier=-0.5), dict(logits_scaling=0.0)])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ValueError):
        _cfg(**bad)


def test_attention_scale_is_gqa_only_and_mtp_excludes_the_unmirrored_scalars():
    with pytest.raises(ValueError, match="GQA"):
        _cfg(attention_variant="mla", mla_latent_dim=8, attention_scale=0.3)
    with pytest.raises(ValueError, match="MTP"):
        _cfg(mtp_depth=1, embedding_multiplier=2.0)
    with pytest.raises(ValueError, match="MTP"):
        _cfg(mtp_depth=1, logits_scaling=2.0)
    _cfg(mtp_depth=1, residual_multiplier=2.0, attention_scale=0.3)       # these two are mirrored; allowed


def test_logits_scaling_divides_the_logits_exactly():
    plain, other = _pair(logits_scaling=4.0)
    with torch.no_grad():
        assert torch.equal(other(IDS)[0], plain(IDS)[0] / 4.0)
        assert torch.equal(other(IDS)[0].argmax(-1), plain(IDS)[0].argmax(-1))     # a temperature never changes the greedy token


def test_embedding_multiplier_equals_a_scaled_embedding_table():
    plain, other = _pair(embedding_multiplier=3.0)
    with torch.no_grad():
        plain.embedding.weight.mul_(3.0)
        assert torch.equal(other(IDS)[0], plain(IDS)[0])
        assert not torch.allclose(other(IDS)[0], _pair()[0](IDS)[0], atol=1e-2)      # and it does change the model


def test_residual_multiplier_equals_scaled_output_projections():
    """x + r*attn(x) is x + attn'(x) when w_o is multiplied by r; likewise r*experts is every expert's w_down times r."""
    plain, other = _pair(residual_multiplier=0.5)
    with torch.no_grad():
        for b in plain.blocks:
            b.attn.w_o.weight.mul_(0.5)
            for e in b.moe.routed_experts:
                e.w_down.weight.mul_(0.5)
        want = plain(IDS)[0]
        got = other(IDS)[0]
        assert (got - want).abs().max().item() < 1e-4 * max(1.0, want.abs().max().item())
        assert not torch.allclose(got, _pair()[0](IDS)[0], atol=1e-2)


def test_attention_scale_equals_scaled_queries():
    """scores = (s * sqrt(hd) * q) . k / sqrt(hd) = s * q.k, so scale s is the default scale with queries times s*sqrt(hd)."""
    s, hd = 0.3, 8
    plain, other = _pair(attention_scale=s)
    with torch.no_grad():
        for b in plain.blocks:
            b.attn.w_q.weight.mul_(s * math.sqrt(hd))
        want, got = plain(IDS)[0], other(IDS)[0]
        assert (got - want).abs().max().item() < 1e-4 * max(1.0, want.abs().max().item())
        assert not torch.allclose(got, _pair()[0](IDS)[0], atol=1e-2)


def test_the_default_scale_written_out_is_the_default_behaviour():
    plain, other = _pair(attention_scale=8 ** -0.5)
    with torch.no_grad():
        assert (other(IDS)[0] - plain(IDS)[0]).abs().max().item() < 1e-5


def test_cached_and_uncached_generation_agree_with_the_scalars_on():
    """Cached decoding feeds one token at a time through the masked SDPA call; uncached re-runs the causal one. Both must honour
    the scale, the multipliers and the logits scaling, so their greedy continuations must be identical."""
    from qwenmoe.model.generate import generate

    class Ids:                                              # text = space-separated token ids
        vocab_size = 50
        def encode(self, s): return [int(x) for x in s.split()]
        def decode(self, ids): return " ".join(str(i) for i in ids)

    _, m = _pair(**KNOBS)
    for prompt in ("5 9 11", "3", "7 7 20 41 2 8"):
        cached = generate(m, Ids(), prompt, max_new_tokens=12, temperature=0, use_kv_cache=True)
        plain = generate(m, Ids(), prompt, max_new_tokens=12, temperature=0, use_kv_cache=False)
        assert cached == plain
        assert len(cached.split()) > len(prompt.split())    # it generated something


def test_the_trace_path_honours_all_four_scalars():
    _, m = _pair(**KNOBS)
    with torch.no_grad():
        want = m(IDS[:1])[0]
        got, bundle = m.forward_with_trace(IDS[:1])
    assert (got - want).abs().max().item() < 1e-4 * max(1.0, want.abs().max().item())
    assert bundle.logits.shape == (11, 50)
    # the traced "embeddings" are what the first block consumes: the scaled lookup
    assert torch.equal(bundle.embeddings, m.embedding(IDS[:1])[0] * 3.0)


def test_the_real_granite_config_builds_to_the_derived_parameter_count():
    """Journal 066's arithmetic (written out again here) against the model this code builds from Granite-3.0-1B-A400M's real
    config.json, which is committed. Built on the meta device: no weights, no memory."""
    import json
    from pathlib import Path

    from qwenmoe.infer.hf_import import config_from_hf
    from qwenmoe.train.scaling import count_params

    path = Path(__file__).resolve().parents[1] / "journey_of_a_model" / "figures" / "066" / "granite_3_0_1b_a400m.config.json"
    hf = json.loads(path.read_text())
    cfg = config_from_hf(hf, max_seq_len=4096)
    V, d, L, E, k, f = 49_152, 1024, 24, 32, 8, 512
    attn = d * 1024 + 2 * d * 512 + 1024 * d                 # q (16 heads x 64), k and v (8 x 64), o
    fixed = attn + 2 * d + d * E                              # + two norms + router
    total = V * d + d + L * (fixed + E * 3 * d * f)           # tied: one embedding matrix
    active = V * d + d + L * (fixed + k * 3 * d * f)
    assert (total, active) == (1_334_625_280, 428_655_616)
    with torch.device("meta"):
        model = QwenMoEModel(cfg)
    assert sum(p.numel() for p in model.parameters()) == total          # parameters() counts the tied matrix once
    breakdown = count_params(model)
    assert (breakdown.total, breakdown.active) == (total, active)
    assert model.lm_head.weight is model.embedding.weight
    assert (cfg.n_routed_experts, cfg.top_k, cfg.n_shared_experts, cfg.n_layers) == (32, 8, 0, 24)
