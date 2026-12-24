"""Reproduces every number in `065-half-precision.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_065_half_precision.py

  HAND      how far a bf16 number can be from the value it stands for; what that does to RoPE's frequencies and to the angle
            between a query and a key; why a bf16 running sum of probabilities cannot reach half of 1,000 equal tokens; why
            counting stream events instead of tokens inflates the time per token.
  COMPUTED  the real `positional.py` and `generate.py` (as fixed, and the old arithmetic re-done beside them) and the smoke
            check on a tiny model on the CPU.
  MEASURED  Qwen3-1.7B perplexities on MPS (runs/infer_bench/gpu_prep/, git-ignored, so they are pinned here as inputs).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from qwenmoe.infer import smoke  # noqa: E402
from qwenmoe.infer.engine import PagedRunner  # noqa: E402
from qwenmoe.infer.loadtest import HttpResult  # noqa: E402
from qwenmoe.infer.precision import to_inference  # noqa: E402
from qwenmoe.model.generate import draw_from_cdf, filtered_probs  # noqa: E402
from qwenmoe.model.positional import RotaryEmbedding  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# =========================================================================================================
hr("Part 1 -- bf16 keeps 8 significant bits (HAND)")
# =========================================================================================================
# A bf16 number is 1 sign bit, 8 exponent bits, 7 stored fraction bits (8 significant bits with the leading 1). Rounding to the
# nearest one is off by at most half a spacing: a relative error of at most u = 2^-8.
u = 2.0 ** -8
eps = torch.finfo(torch.bfloat16).eps
assert eps == 2.0 ** -7 and u == eps / 2
# spacing of bf16 numbers in a binade [2^e, 2^(e+1)) is 2^(e-7)
for lo, spacing in ((0.5, 2.0 ** -8), (0.25, 2.0 ** -9), (0.125, 2.0 ** -10), (16.0, 2.0 ** -3)):
    x = torch.tensor(lo, dtype=torch.bfloat16)
    assert float(torch.nextafter(x, torch.tensor(float("inf"), dtype=torch.bfloat16)) - x) == spacing
    print(f"  numbers from {lo:g} are {spacing:g} apart")
print(f"  largest relative rounding error u = 2^-8 = {u:.6f}")

# =========================================================================================================
hr("Part 2 -- RoPE frequencies rounded to bf16 (HAND bound, COMPUTED)")
# =========================================================================================================
for head_dim, theta in ((64, 10000.0), (128, 1e6)):
    exact = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    rounded = exact.to(torch.bfloat16).float()
    rel = float(((rounded - exact).abs() / exact).max())
    assert 0 < rel <= u
    assert abs(rel - 3.65e-3) < 1e-5
    # the highest frequency is omega = 1 (exact in bf16); the angle that enters the attention score of a query at p and a key at
    # q is (p - q) * omega, so its error is (p - q) * (omega' - omega): it grows with the DISTANCE, not with the position
    worst = {d: float((d * (rounded - exact)).abs().max()) for d in (64, 1024, 4096)}
    print(f"  head_dim {head_dim:3d} theta {theta:g}: max relative error {rel:.2e}; worst angle error at distance 64 / 1024 / 4096: "
          + " / ".join(f"{worst[d]:.3f}" for d in (64, 1024, 4096)) + " rad")
    # the fix: converting the module leaves the frequencies exact
    rope = RotaryEmbedding(head_dim, theta).to(torch.bfloat16)
    assert rope.inv_freq.dtype == torch.float32 and torch.equal(rope.inv_freq, exact)
# the same pair of positions shifted together has the same error: only the difference matters
d_omega = float(((1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))).to(torch.bfloat16).float()
                 - 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)))[5])
assert abs(((3000 - 2990) * d_omega) - ((10 - 0) * d_omega)) < 1e-12

# MEASURED INPUTS (MPS, Qwen3-1.7B): perplexity on the 32 windows of 256 tokens of journal 061, bf16 weights.
FP32, OLD, FIXED = 17.162830560210026, 17.20836753570224, 17.197714252218947
assert round((OLD / FP32 - 1) * 100, 2) == 0.27 and round((FIXED / FP32 - 1) * 100, 2) == 0.20
print(f"  Qwen3, 256-token windows: bf16 perplexity +{(OLD / FP32 - 1):.2%} with rounded frequencies, +{(FIXED / FP32 - 1):.2%} fixed")
# MEASURED: six windows of 2,048 tokens, by position: (positions, fp32, bf16 fixed, bf16 rounded)
BY_POSITION = [((0, 256), 28.341, 28.355, 28.384), ((256, 512), 20.707, 20.698, 20.739), ((768, 1024), 17.019, 17.071, 17.020), ((1792, 2047), 15.466, 15.487, 15.478)]
for (a, b), f, fx, old in BY_POSITION:
    print(f"    positions {a:4d}-{b:4d}: fixed {fx / f - 1:+.2%}   rounded {old / f - 1:+.2%}")
assert all(abs(fx / f - 1) < 0.0035 and abs(old / f - 1) < 0.0035 for _, f, fx, old in BY_POSITION)    # all within a third of a percent
assert any(abs(old / f - 1) < abs(fx / f - 1) for _, f, fx, old in BY_POSITION)                          # no consistent winner at long range

# =========================================================================================================
hr("Part 3 -- a running sum of probabilities in bf16 (HAND, then COMPUTED)")
# =========================================================================================================
# 1,000 tokens of probability 0.001. Inverse-CDF sampling returns the first token whose cumulative value exceeds u. PyTorch adds
# in float32 and ROUNDS each cumulative value to bf16; a token whose rounded value equals its predecessor's can never be first.
# By hand, count the distinct bf16 values the sum passes through:
#   up to 0.25    spacing <= 2^-10 = 0.00098 < 0.001: every one of the 250 tokens gets its own value           -> 250
#   0.25 .. 0.5   spacing 2^-9 = 0.00195: 0.25 / 0.00195 = 128 values for 250 tokens                            -> 128
#   0.5 .. 1      spacing 2^-8 = 0.0039:  0.5  / 0.0039  = 128 values for 500 tokens                            -> 128
drawable_by_hand = 250 + int(0.25 / 2.0 ** -9) + int(0.5 / 2.0 ** -8)
p = torch.full((1000,), 0.001).to(torch.bfloat16)
cdf = p.cumsum(0)
assert torch.equal(cdf, p.float().cumsum(0).to(torch.bfloat16))                      # fp32 accumulation, bf16 output
step = torch.diff(cdf.float(), prepend=torch.zeros(1))
drawable = int((step > 0).sum())
print(f"  drawable tokens by hand {drawable_by_hand}, in torch {drawable}, of 1000: {1000 - drawable} can never be drawn")
assert drawable_by_hand == drawable == 506

# random logits at this project's vocabulary and at Qwen3's: the probability MASS on tokens that cannot be drawn
for V, expect in ((4097, 0.342), (151936, 0.865)):
    torch.manual_seed(0)
    logits = torch.randn(1, V) * 2.0
    true = torch.softmax(logits, dim=-1)[0]
    old_cdf = torch.softmax(logits.to(torch.bfloat16), dim=-1).cumsum(-1)[0]
    old_lost = float(true[torch.diff(old_cdf.float(), prepend=torch.zeros(1)) <= 0].sum())
    new = filtered_probs(logits.to(torch.bfloat16), 1.0, None, None)
    new_cdf = new.cumsum(-1)[0]
    new_lost = float(new[0][torch.diff(new_cdf, prepend=torch.zeros(1)) <= 0].sum())
    print(f"  V = {V:6d}: mass that can never be drawn: old {old_lost:.1%}, fixed {new_lost:.6%}")
    assert abs(old_lost - expect) < 0.006 and new_lost < 2e-3 and new.dtype == torch.float32
# a draw from half-precision probabilities is now the float32 draw
q = torch.softmax(torch.randn(1, 500, generator=torch.Generator().manual_seed(1)), dim=-1).to(torch.bfloat16)
assert all(int(draw_from_cdf(q, torch.tensor([[x]]))) == int(draw_from_cdf(q.float(), torch.tensor([[x]]))) for x in (0.01, 0.3, 0.5, 0.77, 0.999))

# =========================================================================================================
hr("Part 4 -- time per token needs a token count, not an event count (HAND, then COMPUTED)")
# =========================================================================================================
# TPOT = (finish - first token) / (n - 1). Six tokens that arrive in two events, first at 1.0 s, finished at 2.0 s:
by_tokens, by_events = (2.0 - 1.0) / (6 - 1), (2.0 - 1.0) / (2 - 1)
r = HttpResult(0, 0.0, 2.0, 200, token_times_s=[1.0, 1.5], output_tokens=6)
assert math.isclose(r.tpot_s, by_tokens) and math.isclose(by_tokens, 0.2)
r.output_tokens = None
assert math.isclose(r.tpot_s, by_events) and by_events / by_tokens == 5.0
print(f"  by tokens {by_tokens:.2f} s, by events {by_events:.2f} s: {by_events / by_tokens:.0f}x too slow")
# MEASURED: on this repository's server, 120 requests of journal 064's load produced 5,760 text events for 5,760 tokens, so that
# journal's TPOT figures, counted by events, are not affected.
assert 5760 == 120 * 48

# =========================================================================================================
hr("Part 5 -- what the smoke check compares in half precision (COMPUTED, tiny model, CPU)")
# =========================================================================================================


def tiny(dtype):
    m, tok = smoke.tiny_model_and_tokenizer()
    return to_inference(m, "cpu", dtype), tok


model, tok = tiny("bfloat16")
truth = tiny("float32")[0]
rep = smoke.run_smoke(model, tok, "cpu", truth_model=truth, serve=False, log=lambda *_: None)
exact = [r for r in rep["results"] if r["status"] != "ran"]
departed = sum(r["requests"] - r["matching"] for r in exact)
print(f"  generate() in bf16 is up to {rep['reference_error_logits']:.3f} logits from float32; {departed} request-configurations differ in some token")
for r in exact:
    print(f"    {r['name']:<36} {r['status']:<17} engine error {r['engine_error']:.3f}  yardstick {r['yardstick']:.3f}")
assert rep["passed"] and rep["reference_error_logits"] > 0.1
assert all(r["engine_error"] <= smoke.ERROR_FACTOR * r["yardstick"] for r in exact)
# a planted error that no argmax can see is still caught
original = PagedRunner.decode
PagedRunner.decode = lambda self, reqs: original(self, reqs) + 100.0
try:
    bad = smoke.run_smoke(model, tok, "cpu", truth_model=truth, serve=False, log=lambda *_: None)
finally:
    PagedRunner.decode = original
row = next(r for r in bad["results"] if r["name"] == "baseline")
assert row["status"] == "MISMATCH" and not bad["passed"]
print(f"  +100 on every decode logit: {row['status']} (engine error {row['engine_error']:.1f})")

print("\nverify_065_half_precision: all checks passed")
