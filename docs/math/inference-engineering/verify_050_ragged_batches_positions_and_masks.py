"""Reproduces every number in `050-ragged-batches-positions-and-masks.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_050_ragged_batches_positions_and_masks.py

  HAND      the left-padded layout of three prompts, the rotation identity behind RoPE,
            the mask of one padded row. Worked on paper, asserted against the real code.
  COMPUTED  deterministic runs of the real (tiny, seeded) model: how close a padded row is
            to the same row alone, with and without the mask, and in the other layout.
            These are float comparisons on a random model, not hardware measurements.
  CHECKED   what torch 2.13.0's fused attention does with a query row that sees nothing.

Nothing here is timed.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.model.attention import build_padding_mask  # noqa: E402
from qwenmoe.model.kv_cache import build_kv_cache  # noqa: E402
from qwenmoe.model.positional import AlibiBias, RotaryEmbedding, _alibi_slopes  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402

_spec = importlib.util.spec_from_file_location("golden", ROOT / "tests" / "fixtures" / "make_pre_task6_golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

INF = float("-inf")


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def left_pad(prompts, width):
    B = len(prompts)
    ids = torch.zeros(B, width, dtype=torch.long)
    valid = torch.zeros(B, width, dtype=torch.bool)
    pads = []
    for b, p in enumerate(prompts):
        pad = width - len(p)
        ids[b, pad:] = p
        valid[b, pad:] = True
        pads.append(pad)
    return ids, torch.arange(width)[None, :] - torch.tensor(pads)[:, None], valid, pads


# ---------------------------------------------------------------------------------------
hr("Part 1 -- three prompts, left-padded, by hand  (HAND)")
lengths = [3, 7, 5]
W = max(lengths)
pads_hand = [W - n for n in lengths]
print(f"  lengths {lengths}, width W = {W}, pads = W - length = {pads_hand}")
assert pads_hand == [4, 0, 2]
tokens = [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]
ids, positions, valid, pads = left_pad([torch.tensor(t) for t in tokens], W)
print("  position of column j in row b = j - pad_b   (pads get negative positions)")
for b in range(3):
    print(f"    row {b}: ids {ids[b].tolist()}  positions {positions[b].tolist()}  real {valid[b].int().tolist()}")
assert positions[0].tolist() == [-4, -3, -2, -1, 0, 1, 2]
assert positions[1].tolist() == [0, 1, 2, 3, 4, 5, 6]
assert positions[2].tolist() == [-2, -1, 0, 1, 2, 3, 4]
slots, real = len(lengths) * W, sum(lengths)
print(f"  slots = 3 x {W} = {slots}; real tokens = {real}; padding = {slots - real} = {(slots - real) / slots * 100:.2f}% of the work")
assert (slots, real, slots - real) == (21, 15, 6) and round((slots - real) / slots * 100, 2) == 28.57
print("  the real tokens of every row end in the same column (W-1): one slice logits[:, -1] is every row's next token")

# ---------------------------------------------------------------------------------------
hr("Part 2 -- why a constant shift of positions changes nothing  (HAND)")
# head_dim = 2 -> one frequency, inv_freq = theta^0 = 1, so a token at position p is rotated by p radians.
rope = RotaryEmbedding(2)
assert rope.inv_freq.tolist() == [1.0]
q0, k0 = torch.tensor([[[1.0, 0.0]]]), torch.tensor([[[1.0, 0.0]]])
for m, n in [(5, 3), (9, 7), (105, 103)]:
    q, _ = rope.apply_to_qk(q0, k0, torch.tensor([m]))
    _, k = rope.apply_to_qk(q0, k0, torch.tensor([n]))
    dot = (q * k).sum().item()
    print(f"  q at position {m:>3}, k at position {n:>3}: q.k = {dot:+.6f}   (hand: cos({m} - {n}) = cos({m - n}) = {math.cos(m - n):+.6f})")
    assert abs(dot - math.cos(m - n)) < 1e-4
print("  -> a score depends on m - n only. Shift every position of a row by the same amount and every score is unchanged.")
slopes = _alibi_slopes(4)
print(f"  ALiBi slopes for 4 heads: {slopes}  (2^-2, 2^-4, 2^-6, 2^-8)")
assert slopes == [0.25, 0.0625, 0.015625, 0.00390625]
bias = AlibiBias(4).attention_bias_positions(torch.tensor([[0]]), torch.tensor([[2]]))
print(f"  ALiBi bias for query pos 0, key pos 2, head 0 = (2 - 0) x 0.25 = {bias[0, 0, 0, 0].item()}  (a function of k - q only)")
assert bias[0, 0, 0, 0].item() == 0.5

# ---------------------------------------------------------------------------------------
hr("Part 3 -- the padding mask of one row, by hand  (HAND)")
valid4 = torch.tensor([[False, False, True, True]])
m = build_padding_mask(valid4, q_len=4)[0, 0]
causal = torch.triu(torch.full((4, 4), INF), diagonal=1)
both = m + causal
print("  row with 2 pads. mask entries (0 = may attend):")
for i in range(4):
    print(f"    query col {i}: padding mask {[int(x == 0) for x in m[i].tolist()]}   with causality {[int(x == 0) for x in both[i].tolist()]}")
assert m.tolist() == [[0, INF, 0, 0], [INF, 0, 0, 0], [INF, INF, 0, 0], [INF, INF, 0, 0]]
assert both.tolist() == [[0, INF, INF, INF], [INF, 0, INF, INF], [INF, INF, 0, INF], [INF, INF, 0, 0]]
assert (both > INF).any(dim=-1).all()
print("  padded queries see only themselves; real queries see only real tokens at or before them; no row is empty")

# ---------------------------------------------------------------------------------------
hr("Part 4 -- on the real model: a padded row against the same row alone  (COMPUTED)")
prompts = [torch.randint(1, 40, (n,), generator=torch.Generator().manual_seed(4 + n)) for n in lengths]
ids, positions, valid, pads = left_pad(prompts, W)
mask = build_padding_mask(valid, W)
print(f"  {'variant':<26} {'per-row pos + mask':>20} {'shared arange + mask':>22} {'positions, NO mask':>20}")
for name in golden.VARIANTS:
    model = golden.build(name)
    e = {"pr": 0.0, "sh": 0.0, "nm": 0.0}
    with torch.no_grad():
        per_row = model(ids, positions=positions, attn_mask=mask)[0]
        shared = model(ids, attn_mask=mask)[0]
        nomask = model(ids, positions=positions)[0]
        assert torch.isfinite(per_row).all()
        for b, p in enumerate(prompts):
            alone = model(p[None])[0][0]
            e["pr"] = max(e["pr"], (per_row[b, pads[b]:] - alone).abs().max().item())
            e["sh"] = max(e["sh"], (shared[b, pads[b]:] - alone).abs().max().item())
            e["nm"] = max(e["nm"], (nomask[b, pads[b]:] - alone).abs().max().item())
    print(f"  {name:<26} {e['pr']:>20.1e} {e['sh']:>22.1e} {e['nm']:>20.1e}")
    assert e["pr"] < 1e-5 and e["sh"] < 1e-5          # float noise
    assert e["nm"] > 1e-3                              # the padding is really attended to without the mask
print("  -> the MASK is what a left-padded batch needs; shared positions give the same answer to float noise.")

# ---------------------------------------------------------------------------------------
hr("Part 5 -- where per-row positions ARE needed: rows of different length decoding together  (COMPUTED)")
print("  cache columns 0-4. row 0: 5 real tokens. row 1: 3 real tokens + 2 pads. next tokens: row 0 at position 5, row 1 at position 3.")
for name in ["gqa_rope", "mla"]:
    torch.manual_seed(0)
    model = QwenMoEModel(ModelConfig(**{**golden.BASE, **golden.VARIANTS[name], "init_std": 0.6})).eval()
    g = torch.Generator().manual_seed(11)
    pre = torch.randint(1, 40, (2, 5), generator=g)
    nxt = torch.randint(1, 40, (2, 1), generator=g)
    v5 = torch.tensor([[True] * 5, [True, True, True, False, False]])
    with torch.no_grad():
        caches = build_kv_cache(model)
        model(pre, kv_caches=caches, attn_mask=build_padding_mask(v5, 5))
        shared_caches = copy.deepcopy(caches)
        step_mask = build_padding_mask(torch.cat([v5, torch.ones(2, 1, dtype=torch.bool)], 1), q_len=1)
        right = model(nxt, kv_caches=caches, positions=torch.tensor([[5], [3]]), attn_mask=step_mask)[0]
        wrong = model(nxt, kv_caches=shared_caches, position_offset=5, attn_mask=step_mask)[0]
        solo_c = build_kv_cache(model)
        model(pre[1:2, :3], kv_caches=solo_c)
        solo = model(nxt[1:2], kv_caches=solo_c, position_offset=3)[0]
    e_right = (right[1] - solo[0]).abs().max().item()
    e_wrong = (wrong[1] - solo[0]).abs().max().item()
    print(f"  {name:<9} row 1 vs the same row alone:  own position 3: {e_right:.1e}   shared position 5: {e_wrong:.1e}")
    assert e_right < 1e-5 and e_wrong > 0.1
    assert (right[0] - wrong[0]).abs().max().item() < 1e-5   # row 0 is at position 5 either way
print("  (init_std 0.6 so attention is peaked; at the default tiny init the wrong position moves logits by only ~1e-5)")

# ---------------------------------------------------------------------------------------
hr("Part 6 -- an all-masked query row  (CHECKED, torch %s)" % torch.__version__)
for dev in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
    q = torch.randn(1, 2, 4, 8, device=dev)
    k, v = torch.randn_like(q), torch.randn_like(q)
    m4 = torch.zeros(1, 1, 4, 4, device=dev)
    m4[:, :, 0, :] = INF
    fused = F.scaled_dot_product_attention(q, k, v, attn_mask=m4)
    explicit = torch.softmax(q @ k.transpose(-1, -2) / 8**0.5 + m4, dim=-1)
    print(f"  {dev}: fused SDPA row = {'finite zeros' if (fused[0, 0, 0] == 0).all() else 'other'};  explicit softmax row = "
          f"{'NaN' if torch.isnan(explicit[0, 0, 0]).any() else 'finite'}")
    assert torch.isfinite(fused).all() and (fused[0, 0, 0] == 0).all() and torch.isnan(explicit[0, 0, 0]).all()
print("  so the 'padded query sees itself' rule is defensive here, not a fix for a failure that was observed.")

# ---------------------------------------------------------------------------------------
hr("Part 7 -- arguments absent: bit-identical to the pre-change recording  (COMPUTED)")
rec = torch.load(golden.GOLDEN, weights_only=False)
same_build = rec["torch"] == torch.__version__
n_equal = n_total = 0
for name in golden.VARIANTS:
    now = golden.cases(name)
    for key, t in now.items():
        n_total += 1
        n_equal += int(torch.equal(t, rec["cases"][name][key]))
print(f"  recorded on torch {rec['torch']} (this run: {torch.__version__}); torch.equal on {n_equal} of {n_total} tensors")
if same_build:
    assert n_equal == n_total == 25
else:
    print("  (different torch build: bit-equality is not promised, so it is not asserted)")

print("\nALL CHECKS PASSED")
