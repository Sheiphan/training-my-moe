"""Reproduces every number in `051-moe-ignores-padding.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_051_moe_ignores_padding.py

  HAND      token counts, the share of routed load that is padding, and the expected number
            of distinct experts touched under uniform routing: derived on paper.
  COMPUTED  deterministic runs of the real, seeded `MoELayer` and `QwenMoEModel`: what a
            padded batch does with and without `token_mask`, and a simulation checking the
            hand formula. Float and counting comparisons, not hardware measurements.

Nothing is timed.
"""
from __future__ import annotations

import importlib.util
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.model.attention import build_padding_mask  # noqa: E402
from qwenmoe.model.moe import MoELayer  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402

_spec = importlib.util.spec_from_file_location("golden", ROOT / "tests" / "fixtures" / "make_pre_task6_golden.py")
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


D, N, K = 16, 8, 2
BASE = dict(vocab_size=40, d_model=D, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=24,
            n_routed_experts=N, n_shared_experts=1, top_k=K, max_seq_len=16)


def layer(**kw) -> MoELayer:
    torch.manual_seed(0)
    return MoELayer(ModelConfig(**{**BASE, **kw}))


lengths = [3, 7, 5]
g = torch.Generator().manual_seed(1)
real = [torch.randn(n, D, generator=g) for n in lengths]
pad_vec = torch.randn(D, generator=g)
W = max(lengths)
x = torch.zeros(3, W, D)
mask = torch.zeros(3, W, dtype=torch.bool)
for b, r in enumerate(real):
    x[b, : W - len(r)] = pad_vec
    x[b, W - len(r):] = r
    mask[b, W - len(r):] = True
flat_real = torch.cat(real)[None]

# ---------------------------------------------------------------------------------------
hr("Part 1 -- how much routed load is padding?  (HAND)")
slots, n_real = 3 * W, sum(lengths)
print(f"  slots = 3 x {W} = {slots}; real tokens = {n_real}; padding = {slots - n_real}")
print(f"  every token is routed to top-k = {K} experts, so the router's load is tokens x k:")
print(f"    with pads {slots} x {K} = {slots * K};  real only {n_real} x {K} = {n_real * K};  "
      f"padding's share = {(slots - n_real) * K} / {slots * K} = {(slots - n_real) / slots * 100:.2f}%")
assert (slots * K, n_real * K, (slots - n_real) * K) == (42, 30, 12) and round((slots - n_real) / slots * 100, 2) == 28.57

# ---------------------------------------------------------------------------------------
hr("Part 2 -- the failure, reproduced WITHOUT the mask  (COMPUTED)")
L = layer().eval()
with torch.no_grad():
    L(x)
counts_pad = L.last_expert_counts.clone()
print(f"  A. load counts with pads, no mask: {counts_pad.tolist()}  sum = {int(counts_pad.sum())}  (the real load is {n_real * K})")
assert int(counts_pad.sum()) == 42
Lr0 = layer().eval()
with torch.no_grad():
    Lr0(flat_real)
extra = (counts_pad - Lr0.last_expert_counts).tolist()
print(f"     the pads' share of that load, per expert: {extra}  -> the 6 identical pad tokens all pile onto experts "
      f"{[i for i, v in enumerate(extra) if v]}")
assert extra == [0, 0, 0, 0, 0, 6, 0, 6]
imb_pad, imb_real = counts_pad.max().item() / (42 / N), Lr0.last_expert_counts.max().item() / (30 / N)
print(f"     imbalance factor (busiest expert / mean): with pads {counts_pad.max().item()} / {42 / N:.2f} = {imb_pad:.2f};  "
      f"real only {Lr0.last_expert_counts.max().item()} / {30 / N:.2f} = {imb_real:.2f}")
assert round(imb_pad, 2) == 2.29 and round(imb_real, 2) == 1.6

one = torch.zeros(1, 8, D)
one[0, :] = pad_vec
one[0, 7] = real[1][0]
with torch.no_grad():
    L(one[:, 7:])
    touched_alone = int((L.last_expert_counts > 0).sum())
    L(one)
    touched_pads = int((L.last_expert_counts > 0).sum())
print(f"  D. experts read: one real token alone = {touched_alone}; the same token among 7 identical pads = {touched_pads}")
assert (touched_alone, touched_pads) == (2, 3)

b_pad, b_plain = layer(moe_balancing="loss_free").train(), layer(moe_balancing="loss_free").train()
b_pad(x)
b_plain(flat_real)
differ = [i for i in range(N) if b_pad.balancer.bias[i] != b_plain.balancer.bias[i]]
print(f"  B. loss-free bias after ONE training step: with pads  {[round(v, 2) for v in b_pad.balancer.bias.tolist()]}")
print(f"                                                without    {[round(v, 2) for v in b_plain.balancer.bias.tolist()]}   "
      f"({len(differ)} of {N} entries differ)")
assert len(differ) == 4
a_pad, a_plain = layer().train(), layer().train()
_, aux_pad = a_pad(x)
_, aux_plain = a_plain(flat_real)
print(f"  C. aux loss: with pads {aux_pad.item():.6f}   without {aux_plain.item():.6f}   (+{(aux_pad / aux_plain - 1).item() * 100:.1f}%)")
assert round(aux_pad.item(), 6) == 0.021571 and round(aux_plain.item(), 6) == 0.020259

with torch.no_grad():
    out_pad, _ = L(x)
    errs = [(out_pad[b, W - len(r):] - L(r[None])[0][0]).abs().max().item() for b, r in enumerate(real)]
print(f"  E. real tokens' OUTPUTS, padded vs alone: max error {max(errs):.1e}   <- no output leak: routing is per token and there is no capacity limit")
assert max(errs) < 1e-6

# ---------------------------------------------------------------------------------------
hr("Part 3 -- the fix: the same four quantities WITH token_mask  (COMPUTED)")
Lm, Lr = layer().eval(), layer().eval()
with torch.no_grad():
    Lm(x, token_mask=mask)
    Lr(flat_real)
print(f"  A. load counts: masked {Lm.last_expert_counts.tolist()} == unpadded {Lr.last_expert_counts.tolist()}; sum {int(Lm.last_expert_counts.sum())}")
assert torch.equal(Lm.last_expert_counts, Lr.last_expert_counts) and int(Lm.last_expert_counts.sum()) == 30
m1 = torch.zeros(1, 8, dtype=torch.bool)
m1[0, 7] = True
with torch.no_grad():
    Lm(one, token_mask=m1)
print(f"  D. experts read, one real token among 7 pads, masked: {int((Lm.last_expert_counts > 0).sum())}")
assert int((Lm.last_expert_counts > 0).sum()) == 2
bm, br = layer(moe_balancing="loss_free").train(), layer(moe_balancing="loss_free").train()
bm(x, token_mask=mask)
br(flat_real)
print(f"  B. loss-free bias: masked {[round(v, 2) for v in bm.balancer.bias.tolist()]} == unpadded; equal: {torch.equal(bm.balancer.bias, br.balancer.bias)}")
assert torch.equal(bm.balancer.bias, br.balancer.bias)
am, ar = layer().train(), layer().train()
_, aux_m = am(x, token_mask=mask)
_, aux_r = ar(flat_real)
print(f"  C. aux loss: masked {aux_m.item():.6f} == unpadded {aux_r.item():.6f}")
assert torch.allclose(aux_m, aux_r, atol=1e-7)
with torch.no_grad():
    out_m, _ = L(x, token_mask=mask)
print(f"  pad positions' MoE output: all exactly zero = {bool((out_m[~mask] == 0).all())}")
assert (out_m[~mask] == 0).all()

# ---------------------------------------------------------------------------------------
hr("Part 4 -- why padding raises the number of experts read  (HAND, then COMPUTED)")
print("  A token picks k of N experts. With uniform, independent routing an expert is missed by one token with")
print(f"  probability 1 - k/N = {1 - K / N}, by T tokens with ({1 - K / N})^T, so the expected number touched is")
print("      E[touched] = N * (1 - (1 - k/N)^T)")
hand = {T: N * (1 - (1 - K / N) ** T) for T in (1, 8, 21)}
for T, v in hand.items():
    print(f"    T = {T:>2}: {N} x (1 - 0.75^{T}) = {v:.3f}")
assert abs(hand[1] - 2.0) < 1e-12 and round(hand[8], 2) == 7.20 and round(hand[21], 2) == 7.98
gen = torch.Generator().manual_seed(2)
Lsim = layer().eval()
for T in (1, 8, 21):
    touched = []
    with torch.no_grad():
        for _ in range(400):
            xs = torch.randn(1, T, D, generator=gen)
            Lsim(xs)
            touched.append(int((Lsim.last_expert_counts > 0).sum()))
    print(f"    T = {T:>2}: simulated mean over 400 random batches (untrained router) = {statistics.mean(touched):.3f}")
    assert abs(statistics.mean(touched) - hand[T]) / hand[T] < 0.10
print("  (a trained router is not uniform, so this is an estimate of the *size* of the effect, not of any real model's number;")
print("   in the toy above all 7 pads share one vector, so they added only 1 expert)")
print(f"  weight bytes: one expert of the 300M config = 3 x 768 x 1536 x 4 = {3 * 768 * 1536 * 4:,} B; each extra expert touched is read in full")
assert 3 * 768 * 1536 * 4 == 14_155_776

# ---------------------------------------------------------------------------------------
hr("Part 5 -- through the whole model  (COMPUTED)")
model = QwenMoEModel(ModelConfig(**BASE)).eval()
gg = torch.Generator().manual_seed(5)
prompts = [torch.randint(1, 40, (n,), generator=gg) for n in lengths]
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
    masked_counts = [int(b.moe.last_expert_counts.sum()) for b in model.blocks]
    model(ids, positions=positions, attn_mask=attn)
    unmasked_counts = [int(b.moe.last_expert_counts.sum()) for b in model.blocks]
    err = max((out[b, pads[b]:] - model(p[None])[0][0]).abs().max().item() for b, p in enumerate(prompts))
print(f"  per-layer routed load: masked {masked_counts}, unmasked {unmasked_counts}")
print(f"  largest logit difference vs each row alone (masked run): {err:.1e}; all finite: {bool(torch.isfinite(out).all())}")
assert masked_counts == [30, 30] and unmasked_counts == [42, 42] and err < 1e-5

# ---------------------------------------------------------------------------------------
hr("Part 6 -- argument absent: nothing changed  (COMPUTED)")
rec = torch.load(golden.GOLDEN, weights_only=False)
n_equal = n_total = 0
for name in golden.VARIANTS:
    for key, t in golden.cases(name).items():
        n_total += 1
        n_equal += int(torch.equal(t, rec["cases"][name][key]))
print(f"  outputs recorded before task 6: torch.equal on {n_equal} of {n_total} tensors, after moving the MoE body into a helper")
if rec["torch"] == torch.__version__:
    assert n_equal == n_total == 25
with torch.no_grad():
    La = layer().eval()
    assert torch.equal(La(x)[0], La(x, token_mask=None)[0])
print("  MoELayer(x) is torch.equal to MoELayer(x, token_mask=None)")

print("\nALL CHECKS PASSED")
