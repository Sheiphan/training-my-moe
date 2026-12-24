"""`ffn_type="dense"`: a pretrained dense model's FFN in place of the MoE layer (inference spec
task 8a). Off by default; the default path is pinned elsewhere (tests/test_per_row_positions.py
compares against outputs recorded before the inference work began)."""
import copy

import pytest
import torch

from qwenmoe.config import ModelConfig
from qwenmoe.infer import budget
from qwenmoe.infer.batch import generate_batch
from qwenmoe.model.generate import generate
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.tokenizer.char import CharTokenizer
from qwenmoe.train.scaling import count_params
from scripts.check_capacity import estimate_params

TOK = CharTokenizer()
TOK.train("abcdefghijklmnopqrstuvwxyz ")


def dense_cfg(**kw):
    base = dict(vocab_size=TOK.vocab_size, d_model=32, n_layers=3, n_heads=4, n_kv_heads=2, d_ff=48,
                n_routed_experts=1, top_k=1, n_shared_experts=0, max_seq_len=64, ffn_type="dense", qk_norm=True)
    return ModelConfig(**{**base, **kw})


def dense_model(**kw):
    torch.manual_seed(0)
    return QwenMoEModel(dense_cfg(**kw)).eval()


# ---- config -----------------------------------------------------------------------------------------

def test_the_default_is_moe():
    assert ModelConfig(vocab_size=10).ffn_type == "moe"


@pytest.mark.parametrize("kw", [dict(n_routed_experts=2), dict(top_k=2, n_routed_experts=2), dict(n_shared_experts=1)])
def test_dense_refuses_expert_settings_it_would_ignore(kw):
    with pytest.raises(ValueError, match="no experts"):
        dense_cfg(**kw)


# ---- structure and counts ---------------------------------------------------------------------------

def test_a_dense_block_has_no_moe_and_the_expected_parameter_names():
    m = dense_model()
    assert all(b.moe is None for b in m.blocks)
    names = set(m.state_dict())
    assert "blocks.0.dense_ffn.w_gate.weight" in names and "blocks.0.dense_ffn.w_down.weight" in names
    assert not any(".moe." in n for n in names)


@pytest.mark.parametrize("kw", [dict(), dict(qk_norm=False), dict(tie_word_embeddings=False)])
def test_analytic_parameter_count_equals_the_built_model(kw):
    m = dense_model(**kw)
    real = sum(p.numel() for p in m.parameters())
    total, active = estimate_params(m.config)
    assert total == active == real == count_params(m).total == count_params(m).active


def test_budget_treats_a_dense_model_as_read_in_full():
    cfg = dense_cfg()
    wp = budget.weight_params(cfg)
    assert wp.per_expert == 0 and wp.total == wp.active == wp.dense_read
    assert budget.weight_bytes_read_per_step(cfg, 4) == wp.total * 4 == budget.weight_bytes(cfg, 4)
    step = budget.decode_step(cfg, 1, 10, 4)
    assert step.weight_bytes_read == wp.total * 4


# ---- behaviour ------------------------------------------------------------------------------------------

def test_a_dense_ffn_is_a_one_expert_moe():
    """softmax over one expert is exactly 1, so top-1-of-1 routing multiplies by 1."""
    dense = dense_model(qk_norm=False)
    moe_cfg = dense_cfg(ffn_type="moe", qk_norm=False)
    moe = QwenMoEModel(moe_cfg).eval()
    sd = {k: v for k, v in dense.state_dict().items() if "dense_ffn" not in k}
    moe.load_state_dict(sd, strict=False)
    for i, (bd, bm) in enumerate(zip(dense.blocks, moe.blocks)):
        for name in ("w_gate", "w_up", "w_down"):
            getattr(bm.moe.routed_experts[0], name).weight.data.copy_(getattr(bd.dense_ffn, name).weight.data)
    ids = torch.randint(0, TOK.vocab_size, (2, 9), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        torch.testing.assert_close(dense(ids)[0], moe(ids)[0], atol=1e-5, rtol=1e-4)


def test_cached_decode_matches_a_full_recompute():
    m = dense_model()
    ids = torch.randint(0, TOK.vocab_size, (1, 8), generator=torch.Generator().manual_seed(2))
    from qwenmoe.model.kv_cache import build_kv_cache
    with torch.no_grad():
        full = m(ids)[0]
        caches = build_kv_cache(m)
        steps = [m(ids[:, :5], kv_caches=caches)[0]] + [
            m(ids[:, i:i + 1], kv_caches=caches, position_offset=i)[0] for i in range(5, 8)
        ]
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=1e-5, rtol=1e-4)


def test_batched_generation_matches_generate_on_a_dense_model():
    m = dense_model()
    prompts = ["the quick", "a", "hello world and", "xyz"]
    got = generate_batch(m, TOK, prompts, max_new_tokens=8, temperature=0)
    assert got == [generate(m, TOK, p, max_new_tokens=8, temperature=0, use_kv_cache=True) for p in prompts]


def test_forward_with_trace_is_exempt_for_dense():
    m = dense_model()
    with pytest.raises(NotImplementedError, match="dense"):
        m.forward_with_trace(torch.zeros(1, 4, dtype=torch.long))
