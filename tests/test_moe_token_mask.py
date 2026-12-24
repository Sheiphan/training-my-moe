"""MoE routing ignores padding (inference spec task 7, Requirements 2.1, 2.2, 2.4).

A padded token is a token to a router. Without `token_mask` it is routed, counted in the
load statistics, folded into the balancer update and the aux loss, and makes experts that no
real token chose get read. This repo's routing is per token with no expert-capacity limit, so
a pad cannot evict a real token: real tokens' *outputs* are the same with or without the
mask (a test below pins that too). What leaks is everything around the outputs.
"""
import pytest
import torch

from qwenmoe.config import ModelConfig
from qwenmoe.model.attention import build_padding_mask
from qwenmoe.model.kv_cache import build_kv_cache
from qwenmoe.model.moe import MoELayer
from qwenmoe.model.transformer import QwenMoEModel

D, N = 16, 8
BASE = dict(vocab_size=40, d_model=D, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=24,
            n_routed_experts=N, n_shared_experts=1, top_k=2, max_seq_len=16)


def layer(**kw) -> MoELayer:
    torch.manual_seed(0)
    return MoELayer(ModelConfig(**{**BASE, **kw}))


def padded_batch(lengths=(3, 7, 5)):
    """Real tokens, and the same tokens left-padded with one fixed pad vector."""
    g = torch.Generator().manual_seed(1)
    real = [torch.randn(n, D, generator=g) for n in lengths]
    pad_vec = torch.randn(D, generator=g)
    W = max(lengths)
    x = torch.zeros(len(lengths), W, D)
    mask = torch.zeros(len(lengths), W, dtype=torch.bool)
    for b, r in enumerate(real):
        x[b, : W - len(r)] = pad_vec
        x[b, W - len(r):] = r
        mask[b, W - len(r):] = True
    return real, x, mask, pad_vec


# ---- the failing case, reproduced without the mask ------------------------------------------

def test_without_the_mask_padding_leaks_into_the_statistics():
    """The 'before' state: the same real tokens, with and without pad rows, no mask."""
    real, x, mask, _ = padded_batch()
    L = layer().eval()
    with torch.no_grad():
        L(x)
    assert int(L.last_expert_counts.sum()) == 21 * 2          # pads counted: 21 tokens x top-2
    assert int(L.last_expert_counts.sum()) != 15 * 2          # the real load is 15 x 2


def test_without_the_mask_padding_makes_extra_experts_get_read():
    real, x, mask, pad_vec = padded_batch()
    one = torch.zeros(1, 8, D)
    one[0, :] = pad_vec
    one[0, 7] = real[1][0]
    L = layer().eval()
    with torch.no_grad():
        L(one[:, 7:])
        alone = int((L.last_expert_counts > 0).sum())
        L(one)
        with_pads = int((L.last_expert_counts > 0).sum())
    assert alone == 2 and with_pads > alone                   # one token reads top_k experts; pads add more


def test_without_the_mask_the_balancer_and_aux_loss_see_the_pads():
    real, x, mask, _ = padded_batch()
    flat = torch.cat(real)[None]
    for kw, attr in [(dict(moe_balancing="loss_free"), "bias"), (dict(), None)]:
        padded, plain = layer(**kw).train(), layer(**kw).train()
        _, aux_p = padded(x)
        _, aux_u = plain(flat)
        if attr:
            assert not torch.equal(padded.balancer.bias, plain.balancer.bias)
        else:
            assert aux_p.item() != pytest.approx(aux_u.item(), abs=1e-4)


# ---- the fix -------------------------------------------------------------------------------------

def test_with_the_mask_statistics_equal_the_unpadded_run_exactly():
    real, x, mask, _ = padded_batch()
    L, ref = layer().eval(), layer().eval()
    with torch.no_grad():
        L(x, token_mask=mask)
        ref(torch.cat(real)[None])
    assert torch.equal(L.last_expert_counts, ref.last_expert_counts)
    assert int(L.last_expert_counts.sum()) == 15 * 2


def test_with_the_mask_experts_touched_equal_the_real_tokens_alone():
    real, x, mask, pad_vec = padded_batch()
    one = torch.zeros(1, 8, D)
    one[0, :] = pad_vec
    one[0, 7] = real[1][0]
    m = torch.zeros(1, 8, dtype=torch.bool)
    m[0, 7] = True
    L = layer().eval()
    with torch.no_grad():
        L(one[:, 7:])
        alone = L.last_expert_counts.clone()
        L(one, token_mask=m)
    assert torch.equal(L.last_expert_counts, alone) and int((alone > 0).sum()) == 2


@pytest.mark.parametrize("kw", [dict(moe_balancing="loss_free"), dict(moe_balancing="loss_free", router_scoring="sigmoid")])
def test_with_the_mask_the_loss_free_bias_update_equals_the_unpadded_run(kw):
    real, x, mask, _ = padded_batch()
    padded, plain = layer(**kw).train(), layer(**kw).train()
    padded(x, token_mask=mask)
    plain(torch.cat(real)[None])
    assert torch.equal(padded.balancer.bias, plain.balancer.bias)
    assert padded.balancer.bias.abs().sum() > 0               # the update really happened


@pytest.mark.parametrize("kw", [dict(), dict(router_z_loss_weight=0.01), dict(moe_balancing="loss_free", router_z_loss_weight=0.01)])
def test_with_the_mask_the_aux_loss_equals_the_unpadded_run(kw):
    real, x, mask, _ = padded_batch()
    padded, plain = layer(**kw).train(), layer(**kw).train()
    _, aux_p = padded(x, token_mask=mask)
    _, aux_u = plain(torch.cat(real)[None])
    assert torch.allclose(aux_p, aux_u, atol=1e-7)


def test_with_the_mask_pads_get_exact_zeros_and_real_tokens_are_unchanged():
    real, x, mask, _ = padded_batch()
    L = layer().eval()
    with torch.no_grad():
        out, _ = L(x, token_mask=mask)
        plain, _ = L(x)                                        # same layer, no mask
        assert (out[~mask] == 0).all()
        torch.testing.assert_close(out[mask], plain[mask], atol=1e-6, rtol=1e-5)   # real tokens: no output leak
        for b, r in enumerate(real):
            alone, _ = L(r[None])
            torch.testing.assert_close(out[b, mask[b]], alone[0], atol=1e-6, rtol=1e-5)


def test_an_all_true_mask_matches_no_mask_and_none_is_the_original_path():
    real, x, mask, _ = padded_batch()
    L = layer().eval()
    with torch.no_grad():
        none, aux_none = L(x)
        explicit, aux_explicit = L(x, token_mask=None)
        full, _ = L(x, token_mask=torch.ones_like(mask))
    assert torch.equal(none, explicit) and torch.equal(aux_none, aux_explicit)
    torch.testing.assert_close(full, none, atol=1e-6, rtol=1e-5)


def test_an_all_padding_batch_returns_zeros_touches_nothing_and_reports_zero_load():
    _, x, mask, _ = padded_batch()
    L = layer(moe_balancing="loss_free").train()
    L(x, token_mask=torch.ones_like(mask))                     # leaves non-zero counts behind
    assert L.last_expert_counts.sum() > 0
    bias_before = L.balancer.bias.clone()
    out, aux = L(x, token_mask=torch.zeros_like(mask))
    assert (out == 0).all() and aux is None
    assert int(L.last_expert_counts.sum()) == 0                # not the previous call's counts
    assert torch.equal(L.balancer.bias, bias_before)


def test_mask_validation():
    _, x, mask, _ = padded_batch()
    L = layer().eval()
    with pytest.raises(ValueError, match="bool"):
        L(x, token_mask=mask.long())
    with pytest.raises(ValueError, match="shape"):
        L(x, token_mask=mask[:, :-1])
    with pytest.raises(NotImplementedError, match="per-sequence"):
        layer(moe_balancing="loss_free", seq_balance_loss_weight=0.01)(x, token_mask=mask)


# ---- through the whole model --------------------------------------------------------------------------

def _model(**kw):
    torch.manual_seed(0)
    return QwenMoEModel(ModelConfig(**{**BASE, **kw})).eval()


def test_model_level_pads_are_kept_out_of_every_layers_load_and_rows_match_alone():
    model = _model()
    g = torch.Generator().manual_seed(5)
    lengths = [3, 7, 5]
    prompts = [torch.randint(1, 40, (n,), generator=g) for n in lengths]
    W = 7
    ids = torch.zeros(3, W, dtype=torch.long)
    valid = torch.zeros(3, W, dtype=torch.bool)
    pads = [W - n for n in lengths]
    for b, p in enumerate(prompts):
        ids[b, pads[b]:] = p
        valid[b, pads[b]:] = True
    positions = torch.arange(W)[None] - torch.tensor(pads)[:, None]
    attn = build_padding_mask(valid, W)
    with torch.no_grad():
        out = model(ids, positions=positions, attn_mask=attn, token_mask=valid)[0]
        counts = [blk.moe.last_expert_counts.sum().item() for blk in model.blocks]
        assert counts == [15 * 2, 15 * 2]                      # 15 real tokens x top-2, in every layer
        assert torch.isfinite(out).all()
        for b, p in enumerate(prompts):
            torch.testing.assert_close(out[b, pads[b]:], model(p[None])[0][0], atol=1e-5, rtol=1e-4)
        model(ids, positions=positions, attn_mask=attn)        # without token_mask the pads are counted
        assert [blk.moe.last_expert_counts.sum().item() for blk in model.blocks] == [21 * 2, 21 * 2]


def test_model_level_masked_decode_with_a_cache_matches_each_row_alone():
    model = _model()
    g = torch.Generator().manual_seed(6)
    lengths = [2, 6]
    prompts = [torch.randint(1, 40, (n,), generator=g) for n in lengths]
    nxt = torch.randint(1, 40, (2, 1), generator=g)
    W = 6
    ids = torch.zeros(2, W, dtype=torch.long)
    valid = torch.zeros(2, W, dtype=torch.bool)
    pads = [W - n for n in lengths]
    for b, p in enumerate(prompts):
        ids[b, pads[b]:] = p
        valid[b, pads[b]:] = True
    positions = torch.arange(W)[None] - torch.tensor(pads)[:, None]
    with torch.no_grad():
        caches = build_kv_cache(model)
        model(ids, kv_caches=caches, positions=positions, attn_mask=build_padding_mask(valid, W), token_mask=valid)
        kv_valid = torch.cat([valid, torch.ones(2, 1, dtype=torch.bool)], 1)
        step = model(nxt, kv_caches=caches, positions=(W - torch.tensor(pads))[:, None],
                     attn_mask=build_padding_mask(kv_valid, 1), token_mask=torch.ones(2, 1, dtype=torch.bool))[0]
        for b, p in enumerate(prompts):
            c = build_kv_cache(model)
            model(p[None], kv_caches=c)
            solo = model(nxt[b:b + 1], kv_caches=c, position_offset=len(p))[0]
            torch.testing.assert_close(step[b], solo[0], atol=1e-5, rtol=1e-4)
