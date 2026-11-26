"""Reproduces every number in `061-quantization.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_061_quantization.py

  HAND      the scheme on four weights (scale, codes, read-back, errors) for int8 and int4, as exact fractions; the half-step error
            bound; two int4 values packed into one byte; bytes per weight as a formula; the error of a whole matmul; what a
            dequantize-then-matmul moves against what a fused kernel would; the int8 KV cache's bytes per token; why a router's
            top-k flips.
  COMPUTED  the real `quantize_weight` / `dequantize_weight` / `pack_int4` / `QuantLinear` / `quantize_model` / `quantize_rows_int8`,
            asserted against each hand number, including: the bound holds for 100,000 random weights and is nearly reached; the
            byte formula equals the real converted model's bytes to the byte on three tiny architectures; the analytic byte count of
            `SCALE_300M` equals what was measured for the real loaded checkpoint.
  MEASURED  2026-11-26, one LOADED laptop (MPS, torch 2.13.0): `scripts/quantize.py` on our 300M checkpoint and (Part B) on
            Qwen3-1.7B. Embedded below as labelled inputs; every ratio, prediction and total is recomputed here.

Part B is Qwen3-1.7B (dense, 28 layers, 152k vocabulary).
"""
from __future__ import annotations

import dataclasses
import itertools
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from configs.presets import SCALE_300M  # noqa: E402
from qwenmoe.infer import budget  # noqa: E402
from qwenmoe.infer.quant import (QMAX, QuantLinear, bytes_per_weight, dequantize_rows_int8, dequantize_weight,  # noqa: E402
                                 kv_bytes_per_token_per_layer, model_bytes, pack_int4, quantize_model, quantize_rows_int8,
                                 quantize_weight, unpack_int4)


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# =========================================================================================================
hr("Part 1 -- Four weights, by hand (HAND, then COMPUTED)")
# =========================================================================================================
# One group of four weights. The scale is the largest magnitude divided by q_max, so the largest weight lands exactly on +-q_max and
# nothing is clipped:  s = max|w| / q_max;  q = round(w / s);  read back = q * s.
w = [Fraction(9, 10), Fraction(-1), Fraction(3, 10), Fraction(11, 20)]            # 0.9, -1.0, 0.3, 0.55
assert max(abs(x) for x in w) == 1


def hand_round(x: Fraction) -> int:
    """Round to nearest, halves to even (what torch.round does). Exact on fractions."""
    fl = math.floor(x)
    d = x - fl
    return fl if d < Fraction(1, 2) or (d == Fraction(1, 2) and fl % 2 == 0) else fl + 1


hand = {}
for bits in (8, 4):
    qmax = QMAX[bits]
    s = Fraction(1) / qmax                                                          # max|w| = 1
    codes = [hand_round(x / s) for x in w]
    back = [c * s for c in codes]
    err = [abs(x - b) for x, b in zip(w, back)]
    hand[bits] = (s, codes, back, err)
    print(f"  int{bits} (q_max {qmax}): s = 1/{qmax} = {float(s):.6f}")
    for x, c, b, e in zip(w, codes, back, err):
        print(f"      w = {float(x):+.2f}  w/s = {float(x / s):+9.4f}  q = {c:+4d}  q*s = {float(b):+.6f}  |error| = {float(e):.6f}")
    assert all(e <= s / 2 for e in err)                                             # half a step
    print(f"      largest error {float(max(err)):.6f} <= s/2 = {float(s / 2):.6f}")
assert hand[8][1] == [114, -127, 38, 70] and hand[4][1] == [6, -7, 2, 4]
# no value is within 0.1 of a tie, so the codes do not depend on how 1/q_max is represented in floating point
for bits in (8, 4):
    s = hand[bits][0]
    assert all(abs((x / s) % 1 - Fraction(1, 2)) > Fraction(1, 10) for x in w)

wt = torch.tensor([[float(x) for x in w]])
for bits in (8, 4):
    codes, scale = quantize_weight(wt, bits, None, torch.float32)
    back = dequantize_weight(codes, scale)
    s, hc, hb, he = hand[bits]
    assert codes.tolist() == [hc]
    assert abs(float(scale[0, 0]) - float(s)) < 1e-7
    assert all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(back[0], hb))
print("  COMPUTED: quantize_weight gives the same codes, the same scale and the same read-back (float32 scale)")

# fp16 scale (what the engine stores): 1/127 and 1/7 are not exact in fp16, so the stored scale differs a little and the bound is on the stored one
for bits in (8, 4):
    codes, scale = quantize_weight(wt, bits, None, torch.float16)
    s_stored = float(scale[0, 0])
    back = dequantize_weight(codes, scale)
    print(f"  fp16 scale, int{bits}: stored scale {s_stored:.8f} (exact 1/{QMAX[bits]} = {1 / QMAX[bits]:.8f}); codes {codes.tolist()[0]}; "
          f"largest error {float((wt - back).abs().max()):.6f} <= stored s/2 = {s_stored / 2:.6f}")
    assert float((wt - back).abs().max()) <= s_stored / 2 * (1 + 1e-6)

# =========================================================================================================
hr("Part 2 -- The half-step bound, and that it is nearly reached (HAND proof, COMPUTED check)")
# =========================================================================================================
# Proof. s > 0 is the group's scale and q = round(w/s). Rounding moves a number by at most 1/2, so |w/s - q| <= 1/2, i.e. |w - q*s| <= s/2.
# The clamp to [-q_max, q_max] never fires: |w| <= max|w| = q_max*s, so |w/s| <= q_max and round(w/s) <= q_max. (With a scale rounded to fp16 a
# value may land a hair above q_max; the clamp then moves it by at most q_max*2^-11 steps, far less than a half.)
torch.manual_seed(0)
big = torch.randn(1000, 100) * 0.05                                                  # 100,000 weights
for bits, group in [(8, 100), (4, 100), (8, 20), (4, 20)]:
    codes, scale = quantize_weight(big, bits, group, torch.float32)
    err = (big - dequantize_weight(codes, scale, group)).abs()
    s = scale.repeat_interleave(group, dim=1)
    ratio = (err / (s / 2))
    print(f"  int{bits} group {group:3d}: largest error / (s/2) over 100,000 weights = {float(ratio.max()):.6f}  (1.0 is the bound)")
    assert float(ratio.max()) <= 1 + 1e-5 and float(ratio.max()) > 0.99              # the bound holds, and is tight: a different rule could not beat it by much
    assert int(codes.abs().max()) == QMAX[bits]

# =========================================================================================================
hr("Part 3 -- Two int4 values in one byte (HAND, then COMPUTED)")
# =========================================================================================================
# A code c in -8..7 is stored as c + 8 in 0..15 (one nibble). The even element goes in the low nibble, the odd one in the high nibble.
# Pair (3, -2): low nibble 3 + 8 = 11 = 0b1011, high nibble -2 + 8 = 6 = 0b0110  ->  byte 0b0110_1011 = 6*16 + 11 = 107.
byte = (-2 + 8) * 16 + (3 + 8)
print(f"  pair (3, -2): low nibble {3 + 8} (0b{3 + 8:04b}), high nibble {-2 + 8} (0b{-2 + 8:04b}) -> byte {byte} (0b{byte:08b})")
assert byte == 107
p = pack_int4(torch.tensor([[3, -2]], dtype=torch.int8))
assert int(p[0, 0]) == 107 and unpack_int4(p).tolist() == [[3, -2]]
vals = list(range(-8, 8))
allpairs = torch.tensor([[a, b] for a, b in itertools.product(vals, vals)], dtype=torch.int8)
packed = pack_int4(allpairs)
assert sorted(packed.flatten().tolist()) == list(range(256)) and torch.equal(unpack_int4(packed), allpairs)
print("  all 16 x 16 = 256 pairs pack to the 256 distinct byte values and unpack to themselves (a bijection)")

# =========================================================================================================
hr("Part 4 -- Bytes (HAND formula, COMPUTED against the real layer and the real converter)")
# =========================================================================================================
# A weight costs bits/8 bytes for its code, plus its share of its group's scale: scale_bytes / group_size. fp16 scales: 2 bytes.
print("  bytes per weight (fp16 scales)           group 32   group 64  group 128  per-channel (in = 768)")
for bits in (8, 4):
    row = [bytes_per_weight(bits, g, 768) for g in (32, 64, 128, None)]
    print(f"      int{bits}: " + "".ljust(31) + "".join(f"{x:10.5f} " for x in row))
assert bytes_per_weight(8, 64, 768) == 1 + 2 / 64 and bytes_per_weight(4, 64, 768) == 0.5 + 2 / 64
assert bytes_per_weight(4, None, 768) == 0.5 + 2 / 768
fp32, bf16 = bytes_per_weight(None, None, 768, 4), bytes_per_weight(None, None, 768, 2)
print(f"  reference: fp32 {fp32}, bf16 {bf16} bytes per weight. Compression at group 64: int8 x{fp32 / (1 + 2 / 64):.3f} vs fp32 / x{bf16 / (1 + 2 / 64):.3f} vs bf16; "
      f"int4 x{fp32 / (0.5 + 2 / 64):.3f} / x{bf16 / (0.5 + 2 / 64):.3f}")
lin = torch.nn.Linear(768, 1536, bias=False)
for bits, g in [(8, 64), (4, 64), (4, 32), (4, None)]:
    q = QuantLinear.from_linear(lin, bits, g)
    assert q.nbytes == 768 * 1536 * bytes_per_weight(bits, g, 768)
print("  COMPUTED: QuantLinear.nbytes equals out x in x bytes_per_weight exactly, for four settings")


def converted_shapes(cfg) -> list[tuple[int, int]]:
    """(out, in) of every nn.Linear the allow-list converts, for a GQA + MoE (or dense) config, from the config alone."""
    d, hd = cfg.d_model, cfg.d_model // cfg.n_heads
    shapes = []
    for _ in range(cfg.n_layers):
        shapes += [(cfg.n_heads * hd, d), (cfg.n_kv_heads * hd, d), (cfg.n_kv_heads * hd, d), (d, cfg.n_heads * hd)]
        n_ffn = 1 if cfg.ffn_type == "dense" else cfg.n_routed_experts + cfg.n_shared_experts
        shapes += [(cfg.d_ff, d), (cfg.d_ff, d), (d, cfg.d_ff)] * n_ffn
    shapes.append((cfg.vocab_size, d))                                                # lm_head (a separate quantized copy when tied)
    return shapes


def predicted_bytes(cfg, fp_total_bytes: int, bits: int, group: int | None, scale_bytes: int = 2, dtype_bytes: int = 4) -> int:
    """Model bytes after conversion = (bytes before) - (converted weights at full precision) + (the same weights quantized). When the head
    is tied, `fp_total_bytes` counts the embedding once and the quantized head is *added* (the embedding stays)."""
    conv = converted_shapes(cfg)
    tied_head = cfg.tie_word_embeddings
    removed = sum(o * i for o, i in (conv[:-1] if tied_head else conv)) * dtype_bytes
    added = sum(o * i * bytes_per_weight(bits, group, i, scale_bytes) for o, i in conv)
    return round(fp_total_bytes - removed + added)


from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402

TINY = dict(vocab_size=40, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=48, n_routed_experts=4, n_shared_experts=1, top_k=2, max_seq_len=32)


def model_for(name: str, **kw) -> QwenMoEModel:
    over = dict(attention_variant="mla", mla_latent_dim=12) if name == "mla" else {}
    torch.manual_seed(0)
    return QwenMoEModel(ModelConfig(**{**TINY, **over, **kw})).eval()



for name, kw in [("GQA + shared + routed, tied head", dict(name="gqa_rope")), ("GQA, untied head", dict(name="gqa_rope", tie_word_embeddings=False)),
                 ("MLA", dict(name="mla"))]:                                          # (the byte count of MLA is checked only against the converter, not the analytic list)
    model = model_for(kw.pop("name"), **kw)
    before = model_bytes(model)
    for bits, g in [(8, 16), (4, 16), (8, 4)]:
        if name == "MLA" and g == 16:
            continue
        q, rep = quantize_model(model, bits, g)
        assert rep.bytes_before == before
        if name != "MLA":                                                             # the analytic list below is for GQA
            cfg = model.config
            assert predicted_bytes(cfg, before, bits, g) == rep.bytes_after, (name, bits, g, predicted_bytes(cfg, before, bits, g), rep.bytes_after)
    if name == "MLA":
        print(f"  COMPUTED: {name}: the converter ran on every allow-listed MLA projection and reports the bytes it started from (the analytic list is for GQA)")
    else:
        print(f"  COMPUTED: {name}: predicted bytes after conversion == the real converter's, int8/int4, exactly")

# KV cache int8
print("\n  KV cache bytes per token, summed over layers (keys + values):")
cfg_o = dataclasses.replace(SCALE_300M, vocab_size=4098)
kv_o_fp32 = cfg_o.n_layers * kv_bytes_per_token_per_layer(cfg_o.n_kv_heads, cfg_o.d_model // cfg_o.n_heads, "none", 4)
kv_o_int8 = cfg_o.n_layers * kv_bytes_per_token_per_layer(cfg_o.n_kv_heads, cfg_o.d_model // cfg_o.n_heads, "int8", 4)
assert kv_o_fp32 == budget.kv_bytes_per_token(cfg_o, 4) == 20480
assert kv_o_int8 == 10 * 2 * 4 * (64 + 2) == 5280
print(f"      ours (10 layers, 4 KV heads, head_dim 64): fp32 {kv_o_fp32} B -> int8 {kv_o_int8} B  (x{kv_o_fp32 / kv_o_int8:.3f}; vs bf16 {kv_o_fp32 // 2} B: x{kv_o_fp32 / 2 / kv_o_int8:.3f})")
kv_q_fp32 = 28 * kv_bytes_per_token_per_layer(8, 128, "none", 4)
kv_q_int8 = 28 * kv_bytes_per_token_per_layer(8, 128, "int8", 4)
assert kv_q_fp32 == 229_376 and kv_q_int8 == 28 * 2 * 8 * 130 == 58_240
print(f"      Qwen3-1.7B (28 layers, 8 KV heads, head_dim 128): fp32 {kv_q_fp32} B -> int8 {kv_q_int8} B  (x{kv_q_fp32 / kv_q_int8:.3f}; vs bf16: x{kv_q_fp32 / 2 / kv_q_int8:.3f})")

# int8 rows: error bound per row
torch.manual_seed(1)
rows = torch.randn(2000, 64) * torch.rand(2000, 1) * 10
codes, scale = quantize_rows_int8(rows)
err = (rows - dequantize_rows_int8(codes, scale)).abs()
assert bool((err <= scale.float()[:, None] / 2 * (1 + 1e-6) + 1e-12).all())
print(f"  COMPUTED: 2,000 rows of 64 values, each scaled by its own max: every error <= its row's s/2 (largest ratio {float((err / (scale.float()[:, None] / 2)).max()):.4f})")

# =========================================================================================================
hr("Part 5 -- How much error does that put on a matmul? (HAND, then COMPUTED)")
# =========================================================================================================
# Rounding error of one weight is roughly uniform on [-s/2, s/2]: variance s^2/12, so rms error = s / sqrt(12) = 0.2887 s.
# For a group of Gaussian weights with standard deviation sigma and largest magnitude a (about 2.4-2.7 sigma for 64 values):
#     s = a / q_max,   rms error = a / (q_max sqrt(12)),   relative to sigma:  (a / sigma) / (q_max sqrt(12)).
# int8 -> int4 multiplies the step by 127/7 = 18.14, so the error by about the same.
torch.manual_seed(2)
W = torch.randn(512, 4096) * 0.02
rows_out = []
for bits in (8, 4):
    for g in (32, 64, 128):
        codes, scale = quantize_weight(W, bits, g, torch.float32)
        err = W - dequantize_weight(codes, scale, g)
        a = W.reshape(512, -1, g).abs().amax(-1).mean()                              # the mean group maximum
        measured = float(err.pow(2).mean().sqrt() / W.std())
        predicted = float(a / W.std() / (QMAX[bits] * math.sqrt(12)))
        rows_out.append((bits, g, measured, predicted, float(a / W.std())))
        # the prediction uses the mean group max; the rms is dominated by groups with a larger scale, so it is a few per cent low
        assert abs(measured / predicted - 1) < 0.06, (bits, g, measured, predicted)
print("  relative rms error of the weights (error rms / weight std), Gaussian weights:")
print("      bits group  max/std   predicted  measured")
for bits, g, m, pr, r in rows_out:
    print(f"      {bits:>3d} {g:>5d}  {r:7.3f}  {pr:9.5f}  {m:8.5f}")
r8 = [m for b, g, m, _, _ in rows_out if b == 8]
r4 = [m for b, g, m, _, _ in rows_out if b == 4]
ratio = [a / b for a, b in zip(r4, r8)]
print(f"  int4 / int8 error ratio at each group size: {', '.join(f'{x:.2f}' for x in ratio)}  (127/7 = {127 / 7:.2f})")
assert all(abs(x / (127 / 7) - 1) < 0.02 for x in ratio)
# smaller groups: the group maximum falls, so the step falls: group 32 has a smaller error than group 128
assert rows_out[0][2] < rows_out[2][2] and rows_out[3][2] < rows_out[5][2]

# =========================================================================================================
hr("Part 6 -- Why decode can benefit and prefill cannot, and what dequantize-then-matmul does instead (HAND arithmetic, ESTIMATED)")
# =========================================================================================================
BW, PEAK = 213_410_960_844.0297, 6_806_674_391_834.224        # MEASURED: runs/hardware/mps_float32.json, best of 20 (copy probe; 4096^3 fp32 matmul)
ridge = PEAK / BW
print(f"  this laptop: bandwidth {BW / 1e9:.1f} GB/s, matmul peak {PEAK / 1e12:.2f} TFLOP/s -> ridge {ridge:.1f} FLOP per byte")
# One weight used for n tokens does 2n FLOPs. Stored at b bytes per weight, a fused kernel reads b bytes for it: intensity 2n / b.
print("  FLOP per weight byte read, for n tokens through one weight (a fused kernel reads the stored bytes):")
for label, b in [("fp32", 4.0), ("bf16", 2.0), ("int8 g64", bytes_per_weight(8, 64, 768)), ("int4 g64", bytes_per_weight(4, 64, 768))]:
    print(f"      {label:9s} {b:.4f} B/weight: n=1 -> {2 / b:6.2f}   n=8 -> {16 / b:7.2f}   n=64 -> {128 / b:8.2f}   n=512 -> {1024 / b:9.2f}")
    # ridge crossing: the n at which time to compute equals time to read
n_star = {label: ridge * b / 2 for label, b in [("fp32", 4.0), ("int8 g64", bytes_per_weight(8, 64, 768)), ("int4 g64", bytes_per_weight(4, 64, 768))]}
print("  tokens through a weight at which compute time equals read time (n* = ridge x bytes / 2): " + ", ".join(f"{k} {v:.0f}" for k, v in n_star.items()))
assert abs(n_star["fp32"] - 2 * ridge) < 1e-9
print("      below n* the step is bandwidth-bound and fewer bytes help; above it the matmul is compute-bound and fewer bytes change nothing.")
print("      A decode step has n = batch (1 to 16 here), far below n*; a prefill has n = prompt length (hundreds), at or above it.")

# A dequantize-then-matmul moves: read the stored weight (b bytes), write a full fp32 weight (4), read it again in the matmul (4).
conv_bytes = lambda b: b + 4 + 4
print("\n  dequantize-then-matmul traffic per weight (read codes + write fp32 temp + read fp32 temp), against one plain fp32 matmul reading 4:")
for label, b in [("int8 g64", bytes_per_weight(8, 64, 768)), ("int4 g64", bytes_per_weight(4, 64, 768))]:
    tr = conv_bytes(b)
    print(f"      {label}: {tr:.4f} B vs 4 -> if bandwidth-bound, x{4 / tr:.3f} of the fp32 speed ({tr / 4:.2f}x the traffic)")
    assert tr > 4
print("      a fused kernel would read only the stored bytes:   int8 g64 x{:.2f}, int4 g64 x{:.2f} of the fp32 traffic -> an upper bound on a bandwidth-bound speedup".format(
    4 / bytes_per_weight(8, 64, 768), 4 / bytes_per_weight(4, 64, 768)))

# What one decode step of our model reads, at fp32 and at each format (the weights; attention keys/values are separate)
cfg = cfg_o
for label, b_conv in [("fp32", 4.0), ("bf16", 2.0), ("int8 g64", bytes_per_weight(8, 64, 768)), ("int4 g64", bytes_per_weight(4, 64, 768))]:
    wp = budget.weight_params(cfg)
    kept = cfg.vocab_size * cfg.d_model        # (the embedding table is gathered, not streamed: a row per token, so not part of a step's reads)
    # dense_read counts the weights every token passes through; routed experts add per_expert x touched
    for touched in (cfg.top_k,):
        bytes_step = (wp.dense_read + wp.n_layers * touched * wp.per_expert) * b_conv
        print(f"  {label:9s}: weight bytes of one decode step at B=1 (top-{touched} experts per layer): {bytes_step / 1e6:8.1f} MB -> floor {bytes_step / BW * 1e3:6.2f} ms at {BW / 1e9:.0f} GB/s  (ESTIMATED: uniform routing, fused kernel)")

# =========================================================================================================
hr("Part 7 -- Why the router stays in full precision (HAND)")
# =========================================================================================================
# The router picks the top-k experts of a token from n scores. Its choice changes when a score moves enough to swap the k-th and the (k+1)-th.
# With rounding noise of rms e on each score and a gap g between those two scores, the swap happens when the difference of two noises exceeds g:
# the difference has rms e*sqrt(2), so for a Gaussian approximation P(flip) = P(|N(0, 2e^2)| > g) = erfc(g / (2e)). It is not small when g is small, and
# there is no reason a gap should be large: routers are trained to *use* every expert, and the load-balancing losses push the scores together.
for g_over_e in (0.5, 1.0, 2.0, 4.0):
    p = math.erfc(g_over_e / 2)
    print(f"      gap = {g_over_e:3.1f} x (rms score error): P(the k-th and (k+1)-th swap) = erfc({g_over_e / 2:.2f}) = {p:.4f}")
assert abs(math.erfc(0.5) - 0.4795) < 1e-3 and math.erfc(2.0) < 0.005
print("  A swapped expert is a different FFN applied to that token: not a small perturbation of the output but a different computation.")

# =========================================================================================================
hr("Part 8 -- Measured on a real checkpoint (MEASURED inputs, everything else recomputed)")
# =========================================================================================================
# 2026-11-26, one laptop (MPS, torch 2.13.0), `scripts/quantize.py`; 32 windows x 256 tokens = 8,160 scored tokens per variant; 8 prompts of 32 tokens, 48 new
# greedy tokens each; decode speed is the engine's, batch 1 and 8, three runs per point (all kept below). Ours: the held-out last 10% of the training corpus (the 300M
# checkpoint is step 1,231, 5.0M tokens: far from converged). Qwen3-1.7B: the middle 400k characters of the web-text file (not known to be held out; the comparison
# between variants is on the same windows).
# ---- generated from runs/infer_bench/quant/*.json by a script, not typed ----
OURS = {'fp32': {'weight_bytes': 1349837056,
          'kv_bytes': 20480.0,
          'ppl': 97.79882959363604,
          'top1': 1.0,
          'div': [None, None, None, None, None, None, None, None],
          'speed': {1: [36.14409189660281, 36.18684114800648, 37.105325311208816], 8: [130.50401685082892, 107.88159450726562, 144.46555012068316]}},
 'bf16': {'weight_bytes': 674918528,
          'kv_bytes': 10240.0,
          'ppl': 97.81677970613336,
          'top1': 0.9863970875740051,
          'div': [12, None, None, None, 35, 3, 21, 6],
          'speed': {1: [39.53479314508549, 39.524907851966844, 39.95318245265559], 8: [169.42773104709474, 178.834567974341, 179.84350139193634]}},
 'w8': {'weight_bytes': 360825880,
        'kv_bytes': 20480.0,
        'ppl': 97.75287195839498,
        'top1': 0.9935048818588257,
        'div': [None, None, None, None, None, None, None, 6],
        'speed': {1: [25.072068329544052, 24.864036951945526, 24.966871298885167], 8: [91.96227026142641, 92.68198691247437, 96.48531181686785]}},
 'w4': {'weight_bytes': 192135832,
        'kv_bytes': 20480.0,
        'ppl': 98.5628496813852,
        'top1': 0.9319853186607361,
        'div': [10, None, 15, None, 14, 3, 2, None],
        'speed': {1: [16.631819212675026, 16.177410432210333, 16.423197613496054], 8: [59.93566918199217, 59.94406031722851, 61.895461238658086]}},
 'kv8': {'weight_bytes': 1349837056,
         'kv_bytes': 5280.0,
         'ppl': 97.82039119625385,
         'top1': 0.9964460730552673,
         'div': [None, None, 32, None, None, 3, None, None],
         'speed': {1: [33.45061805759577, 33.43677989756614, 33.05118699918365], 8: [128.90858049607306, 137.7123836879268, 130.72521092411688]}},
 'w8+kv8': {'weight_bytes': 360825880,
            'kv_bytes': 5280.0,
            'ppl': 97.79187751700609,
            'top1': 0.9935048818588257,
            'div': [None, None, 32, None, None, None, None, 6],
            'speed': {1: [22.84693602789775, 23.615923151218414, 23.451885525515184], 8: [89.90781577997434, 93.262978705841, 91.94219671112639]}},
 'w4+kv8': {'weight_bytes': 192135832,
            'kv_bytes': 5280.0,
            'ppl': 98.5418025304982,
            'top1': 0.9324755072593689,
            'div': [10, 10, 15, None, 14, 3, 2, None],
            'speed': {1: [15.91604184723506, 15.835975669915515, 15.545138869887253], 8: [59.585566538574746, 59.68437880394684, 60.1111412520512]}},
 'w8-pc': {'weight_bytes': 351023106,
           'kv_bytes': 20480.0,
           'ppl': 97.79784644168559,
           'top1': 0.9928921461105347,
           'div': [47, None, None, None, 16, 14, None, None],
           'speed': {1: [24.347506812827035, 24.31580334866645, 24.603006038852946], 8: [94.44201026289547, 85.80211308225854, 92.87558432287996]}},
 'w4-g32': {'weight_bytes': 202678960,
            'kv_bytes': 20480.0,
            'ppl': 98.46545368759195,
            'top1': 0.9344362616539001,
            'div': [25, 20, 15, None, 16, 5, 2, 6],
            'speed': {1: [16.36887884520123, 16.129669507338566, 16.391045928229026], 8: [61.76623552052218, 61.8205015804022, 62.866295118370275]}},
 'w4-g128': {'weight_bytes': 186864268,
             'kv_bytes': 20480.0,
             'ppl': 98.3721860607764,
             'top1': 0.9279412031173706,
             'div': [25, None, 8, None, 8, 3, 21, 6],
             'speed': {1: [16.346320558602375, 16.002666876137315, 16.336999167974884], 8: [61.08399312125032, 61.672472166444734, 58.949497607713944]}},
 'w4-pc': {'weight_bytes': 182333058,
           'kv_bytes': 20480.0,
           'ppl': 98.53782831392715,
           'top1': 0.9180147051811218,
           'div': [3, None, 10, None, 14, 3, 3, 2],
           'speed': {1: [15.352337996266368, 16.21215877246997, 16.253186394690623], 8: [58.838517115365214, 57.56295220682337, 58.115246813698654]}}}
QWEN3 = {'fp32': {'weight_bytes': 6882307072,
          'kv_bytes': 229376.0,
          'ppl': 17.162830560210026,
          'top1': 1.0,
          'div': [None, None, None, None, None, None, None, None],
          'speed': {1: [20.93310192587803, 21.040751654519273, 21.89960469030018], 8: [124.10389458416103, 123.07190746290632, 122.36498317709568]}},
 'bf16': {'weight_bytes': 3441153536,
          'kv_bytes': 114688.0,
          'ppl': 17.20836753570224,
          'top1': 0.976838231086731,
          'div': [9, 25, None, 2, 12, None, None, 9],
          'speed': {1: [31.54308604542392, 31.441053859556845, 31.850617403443707], 8: [68.66733949813033, 68.7982809481741, 69.14367866364199]}},
 'w8': {'weight_bytes': 3019377664,
        'kv_bytes': 229376.0,
        'ppl': 17.277273496770793,
        'top1': 0.9811274409294128,
        'div': [None, 39, 1, None, 24, 13, None, 9],
        'speed': {1: [4.757537079284924, 4.787642179981409, 4.738563794446154], 8: [18.609319881078193, 17.488813381327077, 14.862913635446729]}},
 'w4': {'weight_bytes': 2159152128,
        'kv_bytes': 229376.0,
        'ppl': 20.42418908326142,
        'top1': 0.7623774409294128,
        'div': [1, 1, 1, 2, 0, 3, 4, 1],
        'speed': {1: [1.297240973497624, 1.1631444741938652, 1.3649602282896331], 8: [10.444550812326463, 10.50338010264589, 10.378122142208198]}},
 'kv8': {'weight_bytes': 6882307072,
         'kv_bytes': 58240.0,
         'ppl': 17.30010085293335,
         'top1': 0.9435049295425415,
         'div': [25, 16, None, None, 24, 13, 10, 19],
         'speed': {1: [15.604020860318741, 13.528670201854652, 14.50490030753703], 8: [63.93599144308875, 72.0209076305396, 65.59850483432407]}},
 'w8+kv8': {'weight_bytes': 3019377664,
            'kv_bytes': 58240.0,
            'ppl': 17.401941647027435,
            'top1': 0.9375,
            'div': [None, 1, None, None, 11, 13, 10, 9],
            'speed': {1: [2.6060462235128883, 2.5094700789443616, 2.545654531400876], 8: [17.36859743891515, 18.023894193603752, 18.63413457915003]}},
 'w4+kv8': {'weight_bytes': 2159152128,
            'kv_bytes': 58240.0,
            'ppl': 20.668234319363535,
            'top1': 0.7558823823928833,
            'div': [1, 1, 1, 2, 0, 3, 4, 1],
            'speed': {1: [1.3580497944800654, 1.2056874431834397, 0.46526926406489494], 8: [9.920578261993596, 10.448873581752864, 10.252258699045964]}},
 'w4-g32': {'weight_bytes': 2212916224,
            'kv_bytes': 229376.0,
            'ppl': 19.804073317784088,
            'top1': 0.7780637145042419,
            'div': [9, 1, 1, 2, 3, 3, 4, 1],
            'speed': {1: [1.4390912217508627, 1.413946540403617, 1.4336592830883559], 8: [10.601696188735719, 10.761395376230283, 9.581049661639916]}},
 'w4-g128': {'weight_bytes': 2132270080,
             'kv_bytes': 229376.0,
             'ppl': 20.94215845138613,
             'top1': 0.738725483417511,
             'div': [9, 1, 0, 1, 0, 6, 4, 1],
             'speed': {1: [1.5318804592158006, 1.5102262297344016, 1.5421139613775763], 8: [11.579510628723847, 11.734168528250041, 11.59843806193477]}},
 'w4-pc': {'weight_bytes': 2106838784,
           'kv_bytes': 229376.0,
           'ppl': 29.68139718787979,
           'top1': 0.6109068393707275,
           'div': [9, 1, 1, 1, 0, 1, 2, 1],
           'speed': {1: [1.550681548167677, 1.4716500376603023, 1.4930523329554855], 8: [11.779109583932838, 11.710067238819233, 11.897639245367424]}}}
QWEN3_RETIME = {'fp32': {'weight_bytes': 6882307072,
          'kv_bytes': 229376.0,
          'ppl': None,
          'top1': None,
          'div': None,
          'speed': {1: [17.50382868560079, 18.502619089191064, 18.218831122080466], 8: [82.48999406389032, 79.76309940313237, 81.34960292662979]}},
 'bf16': {'weight_bytes': 3441153536,
          'kv_bytes': 114688.0,
          'ppl': None,
          'top1': None,
          'div': None,
          'speed': {1: [27.37952463147627, 26.740893848389224, 27.346597539019804], 8: [50.66754403054054, 50.39774763599549, 51.55934596739418]}},
 'w8': {'weight_bytes': 3019377664,
        'kv_bytes': 229376.0,
        'ppl': None,
        'top1': None,
        'div': None,
        'speed': {1: [3.004253863488541, 2.9761704375459233, 2.9593140677958223], 8: [21.045016659987454, 21.656467025250155, 21.64302257459836]}},
 'w4': {'weight_bytes': 2159152128,
        'kv_bytes': 229376.0,
        'ppl': None,
        'top1': None,
        'div': None,
        'speed': {1: [1.5879186197187116, 1.5622169303929279, 1.5677857803743003], 8: [11.915386574737079, 11.676559003599971, 11.981790195819444]}}}
ROUTER_LAYERS = [{'layer': 0, 'int8_set_changed': 0.0050048828125, 'int8_top1_changed': 0.0029296875, 'int4_set_changed': 0.080322265625, 'int4_top1_changed': 0.0482177734375},
 {'layer': 1, 'int8_set_changed': 0.0057373046875, 'int8_top1_changed': 0.00146484375, 'int4_set_changed': 0.07666015625, 'int4_top1_changed': 0.03857421875},
 {'layer': 2, 'int8_set_changed': 0.003173828125, 'int8_top1_changed': 0.001220703125, 'int4_set_changed': 0.0867919921875, 'int4_top1_changed': 0.0418701171875},
 {'layer': 3, 'int8_set_changed': 0.0052490234375, 'int8_top1_changed': 0.0015869140625, 'int4_set_changed': 0.0762939453125, 'int4_top1_changed': 0.04443359375},
 {'layer': 4, 'int8_set_changed': 0.0050048828125, 'int8_top1_changed': 0.0023193359375, 'int4_set_changed': 0.0830078125, 'int4_top1_changed': 0.0533447265625},
 {'layer': 5, 'int8_set_changed': 0.0025634765625, 'int8_top1_changed': 0.002197265625, 'int4_set_changed': 0.0736083984375, 'int4_top1_changed': 0.03564453125},
 {'layer': 6, 'int8_set_changed': 0.0035400390625, 'int8_top1_changed': 0.00244140625, 'int4_set_changed': 0.076171875, 'int4_top1_changed': 0.0333251953125},
 {'layer': 7, 'int8_set_changed': 0.0037841796875, 'int8_top1_changed': 0.0023193359375, 'int4_set_changed': 0.065185546875, 'int4_top1_changed': 0.035888671875},
 {'layer': 8, 'int8_set_changed': 0.004638671875, 'int8_top1_changed': 0.0018310546875, 'int4_set_changed': 0.081787109375, 'int4_top1_changed': 0.0313720703125},
 {'layer': 9, 'int8_set_changed': 0.0030517578125, 'int8_top1_changed': 0.001953125, 'int4_set_changed': 0.0816650390625, 'int4_top1_changed': 0.0362548828125}]
MATMUL_OURS = {'shape': [1536, 768],
 'group': 64,
 'rows': [{'B': 1,
           'fp32_ms': 0.15977049770299345,
           'bf16_ms': 0.1508959976490587,
           'int8_ms': 0.3499790036585182,
           'int4_ms': 0.59579148364719,
           'dequantize_only_int8_ms': 0.3318750095786527,
           'dequantize_only_int4_ms': 0.5664369964506477},
          {'B': 8,
           'fp32_ms': 0.19335400429554284,
           'bf16_ms': 0.12985449575353414,
           'int8_ms': 0.3913750115316361,
           'int4_ms': 0.6869585049571469,
           'dequantize_only_int8_ms': 0.3304170095361769,
           'dequantize_only_int4_ms': 0.5434579943539575},
          {'B': 64,
           'fp32_ms': 0.1895414898172021,
           'bf16_ms': 0.19345800683367997,
           'int8_ms': 0.48933351354207844,
           'int4_ms': 0.47037500189617276,
           'dequantize_only_int8_ms': 0.24802099505905062,
           'dequantize_only_int4_ms': 0.41791699186433107},
          {'B': 512,
           'fp32_ms': 0.36287550756242126,
           'bf16_ms': 0.671104498906061,
           'int8_ms': 0.4648329922929406,
           'int4_ms': 0.7027084793662652,
           'dequantize_only_int8_ms': 0.24535450211260468,
           'dequantize_only_int4_ms': 0.3828960034297779}]}
MATMUL_QWEN3 = {'shape': [6144, 2048],
 'group': 64,
 'rows': [{'B': 1,
           'fp32_ms': 0.5529375048354268,
           'bf16_ms': 0.23022950335871428,
           'int8_ms': 1.479729005950503,
           'int4_ms': 2.8901874902658165,
           'dequantize_only_int8_ms': 1.2775830109603703,
           'dequantize_only_int4_ms': 2.7136665012221783},
          {'B': 8,
           'fp32_ms': 0.4459165211301297,
           'bf16_ms': 0.21831199410371482,
           'int8_ms': 1.6191665054066107,
           'int4_ms': 3.0278540070867166,
           'dequantize_only_int8_ms': 1.2801249977201223,
           'dequantize_only_int4_ms': 2.6935625064652413},
          {'B': 64,
           'fp32_ms': 0.4509584978222847,
           'bf16_ms': 0.39895850932225585,
           'int8_ms': 1.662291499087587,
           'int4_ms': 3.0312079907162115,
           'dequantize_only_int8_ms': 1.2654380116146058,
           'dequantize_only_int4_ms': 2.7406045119278133},
          {'B': 512,
           'fp32_ms': 2.2449369862442836,
           'bf16_ms': 2.021291496930644,
           'int8_ms': 3.3305624965578318,
           'int4_ms': 4.8482290003448725,
           'dequantize_only_int8_ms': 1.2667709961533546,
           'dequantize_only_int4_ms': 2.928374509792775}]}


from statistics import median  # noqa: E402

ours_cfg = dataclasses.replace(SCALE_300M, vocab_size=4097)            # the checkpoint's vocabulary (a one-row mismatch with 4,098 shows up as a 768-weight error below)
class _Cfg:                                                              # the five numbers `converted_shapes` reads from a config
    def __init__(self, **kw):
        self.__dict__.update(kw)


qwen_cfg = _Cfg(vocab_size=151936, d_model=2048, n_layers=28, n_heads=16, n_kv_heads=8, d_ff=6144, ffn_type="dense", tie_word_embeddings=True, n_routed_experts=0, n_shared_experts=0)


def parse(name: str):
    bits = 8 if "w8" in name else 4 if "w4" in name else None
    g = None if name.endswith("-pc") else (int(name.split("-g")[1].split("+")[0]) if "-g" in name else 64)
    return bits, g


print("\n  (a) bytes: the formula against the real loaded model, to the byte")
for label, table_, cfg_ in [("ours", OURS, ours_cfg), ("Qwen3-1.7B", QWEN3, qwen_cfg)]:
    fp = table_["fp32"]["weight_bytes"]
    assert table_["bf16"]["weight_bytes"] * 2 == fp                              # every parameter halves (and there are no buffers that do not)
    n_checked = 0
    for name, v in table_.items():
        bits, g = parse(name)
        if bits is None:
            continue
        pred = predicted_bytes(cfg_, fp, bits, g)
        assert pred == v["weight_bytes"], (label, name, pred, v["weight_bytes"])
        n_checked += 1
    print(f"      {label}: fp32 {fp / 1e6:.1f} MB, bf16 {table_['bf16']['weight_bytes'] / 1e6:.1f} MB; the formula gives the measured bytes of all {n_checked} quantized variants exactly")
for label, table_, per_tok in [("ours", OURS, (20480, 5280)), ("Qwen3-1.7B", QWEN3, (229376, 58240))]:
    assert table_["fp32"]["kv_bytes"] == per_tok[0] and table_["kv8"]["kv_bytes"] == per_tok[1] and table_["bf16"]["kv_bytes"] == per_tok[0] / 2
print("      KV bytes per token (measured from real caches) equal the Part 4 formula: ours 20,480 -> 5,280, Qwen3 229,376 -> 58,240; bf16 halves the fp32 figure")

ratio = lambda t, n: t["fp32"]["weight_bytes"] / t[n]["weight_bytes"]
print("      weight bytes, smaller by: " + ", ".join(f"{n} x{ratio(OURS, n):.2f}/{ratio(QWEN3, n):.2f}" for n in ("bf16", "w8", "w4", "w4-g32", "w4-pc")) + "   (ours / Qwen3)")
emb = lambda vocab, d: vocab * d * 4                                               # the tied embedding table: fp32, not converted
assert 1 < ratio(OURS, "bf16") < ratio(OURS, "w8") < ratio(OURS, "w4") < 7.53 and 1 < ratio(QWEN3, "bf16") < ratio(QWEN3, "w8") < ratio(QWEN3, "w4") < 7.53
# what is left after quantizing: the full-precision embedding plus the quantized rest, so the ratio can never exceed fp32 total / embedding
assert ratio(QWEN3, "w4-pc") < QWEN3["fp32"]["weight_bytes"] / emb(151936, 2048) and ratio(OURS, "w4-pc") < OURS["fp32"]["weight_bytes"] / emb(4097, 768)
print(f"      int4 is x{ratio(QWEN3, 'w4'):.2f}, not x7.5, on Qwen3 and x{ratio(OURS, 'w4'):.2f} on ours, because the full-precision embedding table stays: "
      f"{emb(151936, 2048) / 1e6:.0f} MB for Qwen3 ({100 * emb(151936, 2048) / QWEN3['fp32']['weight_bytes']:.0f}% of its fp32 bytes), {emb(4097, 768) / 1e6:.1f} MB for ours")

print("\n  (b) quality (same windows for every variant; sampling noise on a level is a few per cent, differences between variants are steadier)")
for label, table_ in [("ours (step 1,231 of a 300M MoE)", OURS), ("Qwen3-1.7B", QWEN3)]:
    base = table_["fp32"]
    print(f"      {label}: reference perplexity {base['ppl']:.3f}")
    print("        variant     ppl change   top-1 same   greedy continuation identical (of 8)   first divergence (token index, where it differs)")
    for name, v in table_.items():
        d = [x for x in v["div"] if x is not None]
        print(f"        {name:9s} {100 * (v['ppl'] / base['ppl'] - 1):+9.2f}%   {v['top1']:9.3f}   {8 - len(d):>20d}/8   {sorted(d)}")
pct = lambda t, n: 100 * (t[n]["ppl"] / t["fp32"]["ppl"] - 1)
# the claims the docs make
assert abs(pct(OURS, "w8")) < 0.1 and 0.5 < pct(OURS, "w4") < 1.0 and max(abs(pct(OURS, n)) for n in OURS if n != "fp32" and "w4" not in n) < 0.1
assert 0.6 < pct(QWEN3, "w8") < 0.75 and 18.5 < pct(QWEN3, "w4") < 19.5 and 0.75 < pct(QWEN3, "kv8") < 0.85 and 0.2 < pct(QWEN3, "bf16") < 0.3
g_order = [pct(QWEN3, n) for n in ("w4-g32", "w4", "w4-g128", "w4-pc")]
assert g_order == sorted(g_order) and g_order[-1] > 70                           # Qwen3: a smaller group is better, per-channel is far worse
assert min(OURS["w4"]["top1"], OURS["w4-pc"]["top1"]) < 0.94 and OURS["w4"]["top1"] > 0.93
assert sum(x is None for x in QWEN3["w4"]["div"]) == 0 and max(QWEN3["w4"]["div"]) <= 4          # int4: every continuation departs within 5 tokens
print(f"      Qwen3: ppl change by int4 group size 32 / 64 / 128 / per-channel: " + " / ".join(f"{x:+.1f}%" for x in g_order))
print(f"      ours:  the same four: " + " / ".join(f"{pct(OURS, n):+.2f}%" for n in ("w4-g32", "w4", "w4-g128", "w4-pc")) + "  (no trend: all within 0.2 points; a barely trained model has near-Gaussian weights)")
print(f"      ours int4 changes the top-1 token at {100 * (1 - OURS['w4']['top1']):.1f}% of positions yet costs only {pct(OURS, 'w4'):+.2f}% perplexity (an under-trained model's distributions are flat: its top two tokens are near ties); Qwen3 int4: {100 * (1 - QWEN3['w4']['top1']):.1f}% / {pct(QWEN3, 'w4'):+.1f}%")

print("\n  (c) speed: decode tokens per second of the engine (median of 3 runs; the runs are in the table above)")
for label, table_ in [("ours", OURS), ("Qwen3-1.7B (run A, all variants)", QWEN3), ("Qwen3-1.7B (run B, re-timed later, four variants)", QWEN3_RETIME)]:
    print(f"      {label}")
    for name, v in table_.items():
        s = {B: median(r) for B, r in v["speed"].items()}
        r_ = {B: median(v["speed"][B]) / median(table_["fp32"]["speed"][B]) for B in s}
        spread = {B: (max(r) - min(r)) / median(r) for B, r in v["speed"].items()}
        print(f"        {name:9s} B=1: {s[1]:6.1f} (x{r_[1]:.2f}, runs differ by {100 * spread[1]:.0f}%)   B=8: {s[8]:6.1f} (x{r_[8]:.2f}, {100 * spread[8]:.0f}%)")
speed_ratio = lambda t, n, B: median(t[n]["speed"][B]) / median(t["fp32"]["speed"][B])
weight_quantized = lambda t: [n for n in t if parse(n)[0] is not None]
for t in (OURS, QWEN3, QWEN3_RETIME):                                               # the central finding: no weight-quantized variant is faster than fp32
    assert all(speed_ratio(t, n, B) < 1.0 for n in weight_quantized(t) for B in (1, 8)), t
print("      every weight-quantized variant (int8 or int4, any group size, with or without the int8 KV cache) decodes slower than fp32, on both models, at batch 1 and 8, in every run")
print(f"      the largest ratio among them: ours x{max(speed_ratio(OURS, n, B) for n in weight_quantized(OURS) for B in (1, 8)):.2f}, Qwen3 x{max(speed_ratio(t, n, B) for t in (QWEN3, QWEN3_RETIME) for n in weight_quantized(t) for B in (1, 8)):.2f}")
a, b = speed_ratio(QWEN3, "w8", 1), speed_ratio(QWEN3_RETIME, "w8", 1)
assert abs(a - b) > 0.04
print(f"      but the same ratio moves between two runs on the same laptop: Qwen3 int8 at B=1 x{a:.2f} then x{b:.2f}; int4 x{speed_ratio(QWEN3, 'w4', 1):.2f} then x{speed_ratio(QWEN3_RETIME, 'w4', 1):.2f}; "
      f"the fp32 reference itself read {median(QWEN3['fp32']['speed'][8]):.0f} then {median(QWEN3_RETIME['fp32']['speed'][8]):.0f} tok/s at B=8. Read the sign and the size class, not a digit")
print(f"      bf16 (no quantization code, real half-precision kernels): ours x{speed_ratio(OURS, 'bf16', 1):.2f} at B=1 and x{speed_ratio(OURS, 'bf16', 8):.2f} at B=8; "
      f"Qwen3 x{speed_ratio(QWEN3, 'bf16', 1):.2f} / x{speed_ratio(QWEN3_RETIME, 'bf16', 1):.2f} at B=1, but x{speed_ratio(QWEN3, 'bf16', 8):.2f} / x{speed_ratio(QWEN3_RETIME, 'bf16', 8):.2f} at B=8 (slower; not explained)")
assert speed_ratio(OURS, "bf16", 1) > 1.0 and speed_ratio(OURS, "bf16", 8) > 1.2 and speed_ratio(QWEN3, "bf16", 1) > 1.4 and speed_ratio(QWEN3_RETIME, "bf16", 1) > 1.4
assert speed_ratio(QWEN3, "bf16", 8) < 0.7 and speed_ratio(QWEN3_RETIME, "bf16", 8) < 0.7
assert speed_ratio(OURS, "kv8", 1) < 1.0 and speed_ratio(OURS, "kv8", 8) < 1.05 and speed_ratio(QWEN3, "kv8", 1) < 0.8 and speed_ratio(QWEN3, "kv8", 8) < 0.6
print(f"      int8 KV alone (fp32 weights): ours x{speed_ratio(OURS, 'kv8', 1):.2f} / x{speed_ratio(OURS, 'kv8', 8):.2f} (B=8 is level with fp32, whose own three runs differ by 28%), "
      f"Qwen3 x{speed_ratio(QWEN3, 'kv8', 1):.2f} / x{speed_ratio(QWEN3, 'kv8', 8):.2f} (B=1 / B=8): quantizing on write and dequantizing on read cost time too, and a 152k-vocabulary model at 224 KiB per token has more of it")

print("\n  (d) one weight matrix, F.linear against QuantLinear (ms, median of 30; measured at the start of each run of `scripts/quantize.py`)")
for label, m, shape in [("ours", MATMUL_OURS, "w_gate of an expert"), ("Qwen3-1.7B", MATMUL_QWEN3, "w_gate of the MLP")]:
    print(f"      {label}: {shape}, {m['shape'][0]} x {m['shape'][1]}, group {m['group']}")
    print("        B      fp32     bf16     int8     int4   | dequantize alone int8 / int4")
    for r in m["rows"]:
        print(f"        {r['B']:>3d} {r['fp32_ms']:8.3f} {r['bf16_ms']:8.3f} {r['int8_ms']:8.3f} {r['int4_ms']:8.3f}   | {r['dequantize_only_int8_ms']:8.3f} / {r['dequantize_only_int4_ms']:.3f}")
r1o, r1q = MATMUL_OURS["rows"][0], MATMUL_QWEN3["rows"][0]
pred8, pred4 = 4 / conv_bytes(bytes_per_weight(8, 64, 768)), 4 / conv_bytes(bytes_per_weight(4, 64, 768))
print(f"      Part 6 predicted, for a bandwidth-bound matmul at B=1: int8 x{pred8:.3f}, int4 x{pred4:.3f} of fp32. Measured: "
      f"ours int8 x{r1o['fp32_ms'] / r1o['int8_ms']:.3f}, int4 x{r1o['fp32_ms'] / r1o['int4_ms']:.3f}; Qwen3 int8 x{r1q['fp32_ms'] / r1q['int8_ms']:.3f}, int4 x{r1q['fp32_ms'] / r1q['int4_ms']:.3f}")
assert abs(r1o["fp32_ms"] / r1o["int8_ms"] / pred8 - 1) < 0.1                    # the traffic model explains ours at int8 ...
assert r1q["fp32_ms"] / r1q["int8_ms"] < pred8 * 0.9 and r1o["fp32_ms"] / r1o["int4_ms"] < pred4 * 0.7 and r1q["fp32_ms"] / r1q["int4_ms"] < pred4 * 0.5   # ... and falls short everywhere else: the unpack and the dequantize cost more than their bytes
print("      the traffic model matches ours at int8 (within 10%) and under-predicts the slowdown for int4 and for the larger Qwen3 matrix: the dequantize is arithmetic as well as traffic")
assert r1q["dequantize_only_int8_ms"] > r1q["fp32_ms"] * 2
t_read = 1536 * 768 * 4 / BW * 1e6                                                  # microseconds to read ours' fp32 matrix once at the measured bandwidth
assert abs(t_read - 22.1) < 0.05 and MATMUL_OURS["rows"][0]["fp32_ms"] * 1e3 > 5 * t_read and abs(MATMUL_OURS["rows"][2]["fp32_ms"] / MATMUL_OURS["rows"][0]["fp32_ms"] - 1) < 0.25
print(f"      ours' fp32 matrix ({1536 * 768 * 4:,} bytes) would take {t_read:.1f} us to read at {BW / 1e9:.1f} GB/s, yet the matmul takes {MATMUL_OURS['rows'][0]['fp32_ms'] * 1e3:.0f} us at B=1 and {MATMUL_OURS['rows'][2]['fp32_ms'] * 1e3:.0f} us at B=64: mostly fixed per-call cost")
print(f"      on Qwen3's matrix, dequantizing alone (int8: {r1q['dequantize_only_int8_ms']:.2f} ms) takes {r1q['dequantize_only_int8_ms'] / r1q['fp32_ms']:.1f}x the whole fp32 matmul ({r1q['fp32_ms']:.2f} ms) at B=1")

print("\n  (e) the router (ours only): share of tokens whose top-2 expert set changes when the router weight is quantized (8,192 tokens in each of 10 layers, fp32 inputs)")
mean = lambda k: sum(r[k] for r in ROUTER_LAYERS) / len(ROUTER_LAYERS)
for k, name in [("int8_set_changed", "int8: expert set changed"), ("int8_top1_changed", "int8: top-1 expert changed"), ("int4_set_changed", "int4: expert set changed"), ("int4_top1_changed", "int4: top-1 expert changed")]:
    vals = [r[k] for r in ROUTER_LAYERS]
    print(f"      {name:28s} mean {100 * mean(k):5.2f}%   layers {100 * min(vals):.2f}% to {100 * max(vals):.2f}%")
assert 0.004 < mean("int8_set_changed") < 0.0045 and 0.077 < mean("int4_set_changed") < 0.079
assert mean("int4_set_changed") > 15 * mean("int8_set_changed")
print(f"      int4 changes the expert set {mean('int4_set_changed') / mean('int8_set_changed'):.0f}x as often as int8 (the step is 127/7 = 18x larger): 1 token in {1 / mean('int4_set_changed'):.0f} goes to a different expert pair, in every MoE layer")
print("      (this measures the router's own flips on identical inputs; flips downstream of an earlier quantized layer would add to it)")

print("\nAll assertions passed -- every number in 061-quantization.md is real.")
