"""Per-row positions and padding masks in the model (inference spec task 6,
Requirements 2.2, 2.4).

Three claims, each with its own tests:

1. **Absent arguments change nothing.** The new `positions` / `attn_mask`
   arguments default to `None`, and the model's outputs are then `torch.equal` to
   the outputs recorded from the code *before* the change
   (`tests/fixtures/pre_task6_forward_golden.pt`).
2. **Per-row positions are a generalisation, not a different model.** Giving every
   row the shared `arange` as a `(batch, seq)` tensor gives the shared-`arange`
   result; each row of a 2-D RoPE/ALiBi call equals the 1-D call for that row.
3. **A left-padded row equals the same row unpadded**, whichever other rows share
   the batch, for RoPE/NoPE/ALiBi x GQA/MLA x with and without a KV cache.
"""
import importlib.util
from pathlib import Path

import pytest
import torch

from qwenmoe.config import ModelConfig
from qwenmoe.model.attention import build_document_mask, build_padding_mask
from qwenmoe.model.kv_cache import build_kv_cache
from qwenmoe.model.positional import AlibiBias, RotaryEmbedding
from qwenmoe.model.transformer import QwenMoEModel

_FIX = Path(__file__).parent / "fixtures"
_spec = importlib.util.spec_from_file_location("make_pre_task6_golden", _FIX / "make_pre_task6_golden.py")
golden_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden_mod)

VARIANTS = list(golden_mod.VARIANTS)


# ---- 1. absent arguments change nothing ------------------------------------------------

@pytest.mark.parametrize("name", VARIANTS)
def test_outputs_equal_the_pre_change_recording(name):
    record = torch.load(golden_mod.GOLDEN, weights_only=False)
    now = golden_mod.cases(name)
    strict = record["torch"] == torch.__version__ and record["device"] == "cpu"
    assert set(now) == set(record["cases"][name])
    for key, tensor in now.items():
        old = record["cases"][name][key]
        if strict:
            assert torch.equal(tensor, old), f"{name}/{key}: not bit-identical to the pre-change output"
        else:  # another torch build: bit-equality is not promised, near-equality is
            torch.testing.assert_close(tensor, old, atol=1e-6, rtol=1e-5)


# ---- 2. per-row positions are a generalisation ----------------------------------------

def _model(name):
    return golden_mod.build(name)


@pytest.mark.parametrize("name", VARIANTS)
def test_every_row_given_the_shared_arange_matches_the_shared_path(name):
    model = _model(name)
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(0, 40, (3, 8), generator=g)
    positions = torch.arange(8).expand(3, 8).contiguous()
    with torch.no_grad():
        shared = model(ids)[0]
        per_row = model(ids, positions=positions)[0]
    assert torch.equal(shared, per_row)


@pytest.mark.parametrize("name", VARIANTS)
def test_per_row_positions_with_a_cache_match_the_shared_path(name):
    model = _model(name)
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, 40, (2, 9), generator=g)
    with torch.no_grad():
        a_caches, b_caches = build_kv_cache(model), build_kv_cache(model)
        a = [model(ids[:, :5], kv_caches=a_caches)[0]]
        b = [model(ids[:, :5], kv_caches=b_caches, positions=torch.arange(5).expand(2, 5).contiguous())[0]]
        for i in range(5, 9):
            a.append(model(ids[:, i : i + 1], kv_caches=a_caches, position_offset=i)[0])
            b.append(model(ids[:, i : i + 1], kv_caches=b_caches, positions=torch.full((2, 1), i))[0])
    assert torch.equal(torch.cat(a, 1), torch.cat(b, 1))


def test_rope_two_dimensional_positions_equal_the_one_dimensional_call_per_row():
    rope = RotaryEmbedding(8)
    q = torch.randn(3, 2, 5, 8)
    k = torch.randn(3, 2, 5, 8)
    pos = torch.tensor([[0, 1, 2, 3, 4], [-2, -1, 0, 1, 2], [7, 8, 9, 10, 11]])
    q2, k2 = rope.apply_to_qk(q, k, pos)
    for b in range(3):
        qb, kb = rope.apply_to_qk(q[b : b + 1], k[b : b + 1], pos[b])
        assert torch.equal(q2[b : b + 1], qb) and torch.equal(k2[b : b + 1], kb)


def test_alibi_two_dimensional_positions_equal_the_one_dimensional_bias_per_row():
    alibi = AlibiBias(4)
    qpos = torch.tensor([[0, 1, 2], [-1, 0, 1]])
    kpos = torch.tensor([[0, 1, 2, 3], [-1, 0, 1, 2]])
    bias = alibi.attention_bias_positions(qpos, kpos)
    assert bias.shape == (2, 4, 3, 4)
    for b in range(2):
        assert torch.equal(bias[b], alibi.attention_bias_positions(qpos[b], kpos[b]))
    # by hand, row 1, head 0: slope 2^-2 = 0.25; query pos 0 (i=1), key pos 2 (j=3) -> (2 - 0) * 0.25
    assert bias[1, 0, 1, 3].item() == pytest.approx(0.5)


# ---- the mask helper, by hand ---------------------------------------------------------------

def test_padding_mask_by_hand():
    valid = torch.tensor([[False, False, True, True], [True, True, True, True]])
    m = build_padding_mask(valid, q_len=4)
    assert m.shape == (2, 1, 4, 4)
    inf = float("-inf")
    # row 0: columns 0,1 are padding. Entry [i, j] is 0 if column j is a real token or is query i's own
    # column. (Causality is not this helper's job; the attention layer adds it.)
    assert m[0, 0].tolist() == [
        [0, inf, 0, 0],      # padded query 0: itself, plus the real columns (which causality will remove)
        [inf, 0, 0, 0],      # padded query 1: itself, plus the real columns
        [inf, inf, 0, 0],    # real query 2: real columns only
        [inf, inf, 0, 0],    # real query 3: real columns only
    ]
    # with causality added, every padded query sees only itself and every real query only the real
    # tokens at or before it -- and no row is entirely -inf
    causal = torch.triu(torch.full((4, 4), float("-inf")), diagonal=1)
    both = m[0, 0] + causal
    assert both[0].tolist() == [0, inf, inf, inf]
    assert both[1].tolist() == [inf, 0, inf, inf]
    assert both[2].tolist() == [inf, inf, 0, inf]
    assert both[3].tolist() == [inf, inf, 0, 0]
    assert (both > float("-inf")).any(dim=-1).all()
    assert (m[1] == 0).all()                                   # a full row hides nothing
    one = build_padding_mask(valid, q_len=1)                    # a decode step: the last column
    assert one.shape == (2, 1, 1, 4) and one[0, 0, 0].tolist() == [inf, inf, 0, 0]


# ---- 3. a left-padded row equals the same row unpadded ----------------------------------------

def _left_pad(prompts, width):
    """ids (B, W), positions (B, W) = column - pad (pads get negative positions), valid (B, W)."""
    B = len(prompts)
    ids = torch.zeros(B, width, dtype=torch.long)
    valid = torch.zeros(B, width, dtype=torch.bool)
    pads = []
    for b, p in enumerate(prompts):
        pad = width - len(p)
        ids[b, pad:] = p
        valid[b, pad:] = True
        pads.append(pad)
    positions = torch.arange(width)[None, :] - torch.tensor(pads)[:, None]
    return ids, positions, valid, pads


def _prompts(lengths, seed=4):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 40, (n,), generator=g) for n in lengths]


@pytest.mark.parametrize("name", VARIANTS)
def test_left_padded_rows_match_each_row_run_alone(name):
    model = _model(name)
    prompts = _prompts([3, 7, 5])
    ids, positions, valid, pads = _left_pad(prompts, 7)
    mask = build_padding_mask(valid, q_len=7)
    with torch.no_grad():
        batch = model(ids, positions=positions, attn_mask=mask)[0]
        assert torch.isfinite(batch).all()                       # padded positions stay finite
        for b, p in enumerate(prompts):
            alone = model(p[None])[0][0]
            torch.testing.assert_close(batch[b, pads[b]:], alone, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", VARIANTS)
def test_left_padded_cached_decode_matches_each_row_run_alone(name):
    model = _model(name)
    prompts = _prompts([2, 6, 4], seed=5)
    width = 6
    ids, positions, valid, pads = _left_pad(prompts, width)
    steps = torch.randint(1, 40, (3, 3), generator=torch.Generator().manual_seed(6))  # 3 fed tokens per row
    with torch.no_grad():
        caches = build_kv_cache(model)
        logits = [model(ids, kv_caches=caches, positions=positions,
                        attn_mask=build_padding_mask(valid, q_len=width))[0]]
        kv_valid = valid
        for t in range(3):
            kv_valid = torch.cat([kv_valid, torch.ones(3, 1, dtype=torch.bool)], dim=1)
            pos = (width + t - torch.tensor(pads))[:, None]
            logits.append(model(steps[:, t : t + 1], kv_caches=caches, positions=pos,
                                attn_mask=build_padding_mask(kv_valid, q_len=1))[0])
        for b, p in enumerate(prompts):
            solo_caches = build_kv_cache(model)
            solo = [model(p[None], kv_caches=solo_caches)[0][0]]
            for t in range(3):
                solo.append(model(steps[b : b + 1, t : t + 1], kv_caches=solo_caches,
                                  position_offset=len(p) + t)[0][0])
            got = torch.cat([logits[0][b, pads[b]:]] + [logits[1 + t][b] for t in range(3)], dim=0)
            torch.testing.assert_close(got, torch.cat(solo, dim=0), atol=1e-5, rtol=1e-4)
            assert all(torch.isfinite(x).all() for x in logits)


@pytest.mark.parametrize("name", ["gqa_rope", "gqa_alibi", "mla"])
def test_a_rows_output_does_not_depend_on_which_other_rows_share_the_batch(name):
    model = _model(name)
    a = _prompts([4], seed=7)[0]
    others = _prompts([2, 8], seed=8)
    outs = []
    with torch.no_grad():
        for other in others:
            ids, positions, valid, pads = _left_pad([a, other], 8)
            mask = build_padding_mask(valid, q_len=8)
            out = model(ids, positions=positions, attn_mask=mask)[0][0, pads[0]:]
            outs.append(out)
    torch.testing.assert_close(outs[0], outs[1], atol=1e-5, rtol=1e-4)


# ---- composing masks, and refusing what is ambiguous ---------------------------------------------

def test_a_zero_attn_mask_changes_nothing_and_composes_with_the_document_mask():
    model = _model("gqa_rope")
    ids = torch.randint(0, 40, (2, 8), generator=torch.Generator().manual_seed(9))
    seg = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1, 1, 1]])
    zeros = torch.zeros(2, 1, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(model(ids)[0], model(ids, attn_mask=zeros)[0], atol=1e-6, rtol=1e-5)
        assert torch.equal(model(ids, segment_ids=seg)[0], model(ids, segment_ids=seg, attn_mask=zeros)[0])
        # an attn_mask that hides column 0 from everyone (but itself) really changes the result
        hide = torch.zeros(2, 1, 8, 8)
        hide[:, :, 1:, 0] = float("-inf")
        assert not torch.equal(model(ids)[0], model(ids, attn_mask=hide)[0])
    assert build_document_mask(seg).shape == (2, 1, 8, 8)


def test_positions_must_match_the_ids_and_exclude_a_position_offset():
    model = _model("gqa_rope")
    ids = torch.randint(0, 40, (2, 5))
    with pytest.raises(ValueError, match="shape"):
        model(ids, positions=torch.arange(5))
    with pytest.raises(ValueError, match="position_offset"):
        model(ids, positions=torch.arange(5).expand(2, 5), position_offset=2)


def test_per_row_positions_are_refused_with_mtp_training():
    cfg = ModelConfig(**{**golden_mod.BASE, "mtp_depth": 1})
    model = QwenMoEModel(cfg).train()
    ids = torch.randint(0, 40, (2, 6))
    with pytest.raises(ValueError, match="MTP"):
        model(ids, targets=ids, positions=torch.arange(6).expand(2, 6))


# ---- what the pieces are each *for* (found while writing the tests above) -------------------------
#
# RoPE and ALiBi depend only on the *difference* between two positions, and NoPE on none. In a
# left-padded batch every row's tokens are shifted by a constant, so differences are unchanged: the
# shared `arange` is already right and only the MASK matters. Per-row positions earn their keep in
# the other layout, where rows of different true length decode in one step (what an engine does).

@pytest.mark.parametrize("name", VARIANTS)
def test_for_a_left_padded_batch_the_mask_is_what_matters_not_the_positions(name):
    model = _model(name)
    prompts = _prompts([3, 7, 5])
    ids, positions, valid, pads = _left_pad(prompts, 7)
    mask = build_padding_mask(valid, q_len=7)
    with torch.no_grad():
        shared_plus_mask = model(ids, attn_mask=mask)[0]
        per_row_plus_mask = model(ids, positions=positions, attn_mask=mask)[0]
        per_row_no_mask = model(ids, positions=positions)[0]
        for b, p in enumerate(prompts):
            alone = model(p[None])[0][0]
            real = slice(pads[b], None)
            torch.testing.assert_close(shared_plus_mask[b, real], alone, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(per_row_plus_mask[b, real], shared_plus_mask[b, real], atol=1e-5, rtol=1e-4)
    # without the mask the padding is attended to: the shortest row is visibly wrong
    err = (per_row_no_mask[0, pads[0]:] - model(prompts[0][None])[0][0]).abs().max().item()
    assert err > 1e-3, f"{name}: padding did not leak without a mask (max error {err:.1e}); is the test vacuous?"


@pytest.mark.parametrize("name", ["gqa_rope", "mla"])
def test_per_row_positions_matter_when_rows_of_different_length_decode_together(name):
    """Right-padded cache: row 0 holds 5 real tokens, row 1 holds 3 (columns 3, 4 are padding). The next
    token of row 0 is at position 5, of row 1 at position 3 -- both written to column 5."""
    # a larger init_std makes attention peaked, so a wrong position shows. At the default tiny init it is
    # nearly uniform and the error is ~1e-5, which would make this test prove nothing.
    torch.manual_seed(0)
    model = QwenMoEModel(ModelConfig(**{**golden_mod.BASE, **golden_mod.VARIANTS[name], "init_std": 0.6})).eval()
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(1, 40, (2, 5), generator=g)
    nxt = torch.randint(1, 40, (2, 1), generator=g)
    valid = torch.tensor([[True] * 5, [True, True, True, False, False]])
    with torch.no_grad():
        caches = build_kv_cache(model)
        model(ids, kv_caches=caches, attn_mask=build_padding_mask(valid, 5))   # prefill, positions = columns
        kv_valid = torch.cat([valid, torch.ones(2, 1, dtype=torch.bool)], dim=1)
        step_mask = build_padding_mask(kv_valid, q_len=1)
        import copy
        caches_shared = copy.deepcopy(caches)
        right = model(nxt, kv_caches=caches, positions=torch.tensor([[5], [3]]), attn_mask=step_mask)[0]
        wrong = model(nxt, kv_caches=caches_shared, position_offset=5, attn_mask=step_mask)[0]   # one shared position

        solo_caches = build_kv_cache(model)
        model(ids[1:2, :3], kv_caches=solo_caches)
        solo = model(nxt[1:2], kv_caches=solo_caches, position_offset=3)[0]
    torch.testing.assert_close(right[1], solo[0], atol=1e-5, rtol=1e-4)        # row 1 at its own position 3: correct
    assert (wrong[1] - solo[0]).abs().max().item() > 1e-3                      # at the shared position 5: wrong
    # row 0 is unaffected: its position is 5 either way
    torch.testing.assert_close(right[0], wrong[0], atol=1e-6, rtol=1e-5)
