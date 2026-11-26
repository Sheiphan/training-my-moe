"""Reproduces every number in `047-kv-budget-and-the-roofline.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_047_kv_budget_and_the_roofline.py

Three kinds of number appear, and this script keeps them apart:

  MEASURED   the bandwidth and matmul throughput of the MPS device and the
             machine's memory size. A script cannot re-measure them on your
             machine and still reproduce the doc, so they are labelled inputs
             taken from one recorded run (command and date below). Re-run
             `uv run python -m qwenmoe.infer.hardware --device mps` and your
             figures will differ; the *derivations* downstream do not.

  EXACT      arithmetic on a config: bytes per token, parameter splits, FLOPs
             per token, intensity, the crossover batch. Asserted here against
             hand-worked values on a tiny config and against the real model
             and the real caches.

  COUNTED    FLOPs that PyTorch's own FLOP counter reports for the real
             attention module, as an independent check on the FLOP model.

Nothing in this file measures a decode step's wall-clock time. That is task 3
of the spec. The doc says so too.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from configs.presets import SCALE_300M, SMOKE_TEST  # noqa: E402
from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.infer import budget  # noqa: E402
from qwenmoe.model.kv_cache import build_kv_cache  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402
from qwenmoe.train.scaling import count_params  # noqa: E402
from scripts.check_capacity import estimate_params  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


# ----------------------------------------------------------------------
# MEASURED inputs. One run of
#   uv run python -m qwenmoe.infer.hardware --device mps --dtype float32
# on 2026-11-25: torch 2.13.0, macOS-27.2.1-arm64, 20 repetitions each, best run.
# Memory is `scripts.check_capacity.total_system_memory_bytes()` on the same machine.
# ----------------------------------------------------------------------
MEASURED_BW = 213_410_960_844.0297        # bytes/s  (median of the 20 runs: 207.0 GB/s, spread 0.970)
MEASURED_PEAK_FP32 = 6_806_674_391_834.224  # FLOP/s   (median: 6.655 TFLOP/s, spread 0.978)
MEASURED_MEMORY = 25_769_803_776          # bytes = 24 GiB of unified memory

TINY = ModelConfig(
    vocab_size=10, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=4,
    n_shared_experts=1, n_routed_experts=2, top_k=1, max_seq_len=16,
)
TINY_MLA = dataclasses.replace(TINY, attention_variant="mla", mla_latent_dim=4)
DT = 4  # bytes per fp32 element: the dtype this repo's models actually run in

# ----------------------------------------------------------------------
# Part 1 -- the tiny example, by hand, then against the real model
# ----------------------------------------------------------------------
hr("Part 1 -- KV cache bytes per token (TINY: d=8, H=2, H_kv=1, d_k=4, L=1)")

hd = TINY.d_model // TINY.n_heads
gqa_elems = 2 * TINY.n_kv_heads * hd
print(f"GQA elements/token/layer = 2 x H_kv x d_k = 2 x {TINY.n_kv_heads} x {hd} = {gqa_elems}")
assert gqa_elems == budget.kv_elements_per_token_per_layer(TINY) == 8
print(f"GQA bytes/token = L x elements x 4 = {TINY.n_layers} x {gqa_elems} x {DT} = {budget.kv_bytes_per_token(TINY, DT)}")
assert budget.kv_bytes_per_token(TINY, DT) == 32
S = 5
print(f"GQA bytes for S={S} cached tokens = {S} x 32 = {budget.kv_bytes(TINY, S, DT)}")
assert budget.kv_bytes(TINY, S, DT) == 160

rope_hd = hd // 2
mla_elems = TINY_MLA.mla_latent_dim + rope_hd
print(f"MLA elements/token/layer = latent + d_k/2 = {TINY_MLA.mla_latent_dim} + {rope_hd} = {mla_elems}")
assert mla_elems == budget.kv_elements_per_token_per_layer(TINY_MLA) == 6
assert budget.kv_bytes_per_token(TINY_MLA, DT) == 24
print(f"MLA bytes/token = 1 x {mla_elems} x 4 = 24   (GQA: 32; ratio {24 / 32:.3f})")


def real_cache_bytes(cfg: ModelConfig, batch: int, length: int) -> int:
    model = QwenMoEModel(cfg).eval()
    caches = build_kv_cache(model)
    with torch.no_grad():
        model(torch.randint(0, cfg.vocab_size, (batch, length)), kv_caches=caches)
    return sum(c.nbytes for c in caches)


real_gqa, real_mla = real_cache_bytes(TINY, 1, S), real_cache_bytes(TINY_MLA, 1, S)
print(f"REAL caches after {S} tokens: GQA {real_gqa} bytes, MLA {real_mla} bytes")
assert real_gqa == 160 and real_mla == 5 * 24 == 120

hr("Part 2 -- weights: resident vs read per step (TINY)")

pb = count_params(QwenMoEModel(TINY))
wp = budget.weight_params(TINY)
print(f"real model: total {pb.total}, active {pb.active}")
assert (pb.total, pb.active) == (wp.total, wp.active) == (600, 504)
# by hand: attention w_q 8x8=64, w_k 8x4=32, w_v 32, w_o 64 -> 192, + attn_norm 8 = 200
# expert = 3 x d x d_ff = 3 x 8 x 4 = 96 ; router 8x2 = 16 ; moe_norm 8 ; embedding 10x8 + final norm 8 = 88
attn = 64 + 32 + 32 + 64 + 8
expert = 3 * 8 * 4
embedding = 10 * 8 + 8
total_by_hand = embedding + attn + (8 + 16 + 1 * expert + 2 * expert)
active_by_hand = embedding + attn + (8 + 16 + 1 * expert + 1 * expert)
print(f"by hand: attention {attn}, expert {expert}, embedding {embedding} -> total {total_by_hand}, active {active_by_hand}")
assert (total_by_hand, active_by_hand, wp.per_expert) == (600, 504, 96)
print(f"dense part a step always reads = active - L x k x expert = 504 - 1 x 1 x 96 = {wp.dense_read}")
assert wp.dense_read == 408
for touched in (1, 2):
    b = budget.weight_bytes_read_per_step(TINY, DT, touched)
    print(f"read per step with {touched} expert(s) touched = (408 + {touched} x 96) x 4 = {b:.0f}")
assert budget.weight_bytes_read_per_step(TINY, DT, 1) == 2016
assert budget.weight_bytes_read_per_step(TINY, DT) == 2400 == budget.weight_bytes(TINY, DT)

hr("Part 3 -- FLOPs per decoded token (TINY, S=5)")

matmul = 2 * wp.active
attn_flops = TINY.n_layers * 2 * S * TINY.n_heads * (hd + hd)
print(f"matmul = 2 x active = 2 x {wp.active} = {matmul}")
print(f"attention = L x 2 x S x H x (d_k + d_v) = 1 x 2 x {S} x {TINY.n_heads} x ({hd} + {hd}) = {attn_flops}")
assert (matmul, attn_flops) == (1008, 160)
f_tiny = budget.decode_flops_per_token(TINY, S)
print(f"total = {matmul} + {attn_flops} = {f_tiny}")
assert f_tiny == 1168

decompress = 2 * TINY_MLA.mla_latent_dim * TINY_MLA.n_heads * hd
wp_m = budget.weight_params(TINY_MLA)
mla_matmul = 2 * (wp_m.active - decompress)
mla_attn = 2 * S * TINY_MLA.n_heads * ((hd + rope_hd) + hd)
mla_decomp = 2 * S * decompress
print(f"MLA: w_uk + w_uv = 2 x latent x H x d_k = {decompress} params (applied to all {S} cached positions)")
print(f"MLA: matmul {mla_matmul} + attention {mla_attn} + decompression {mla_decomp} = {mla_matmul + mla_attn + mla_decomp}")
assert budget.decode_flops_per_token(TINY_MLA, S) == mla_matmul + mla_attn + mla_decomp

hr("Part 4 -- the decode step and the roofline (TINY, B=3, toy hardware)")

BW_TOY, PEAK_TOY = 1000.0, 4000.0  # a toy device: 1000 bytes/s, 4000 FLOP/s, ridge 4
B = 3
step = budget.decode_step(TINY, B, S, DT)
print(f"weights read {step.weight_bytes_read:.0f} + KV read {B} x 160 = {step.kv_bytes_read:.0f} -> {step.bytes_moved:.0f} bytes")
print(f"FLOPs = {B} x {f_tiny} = {step.flops:.0f}")
print(f"intensity = {step.flops:.0f} / {step.bytes_moved:.0f} = {step.intensity:.5f}")
assert (step.bytes_moved, step.flops) == (2880, 3504) and abs(step.intensity - 3504 / 2880) < 1e-12
ridge = budget.ridge_point(BW_TOY, PEAK_TOY)
print(f"ridge = peak / bandwidth = {PEAK_TOY:.0f} / {BW_TOY:.0f} = {ridge}")
print(f"memory time {step.memory_time_s(BW_TOY):.3f} s, compute time {step.compute_time_s(PEAK_TOY):.3f} s -> bound by {step.bound_by(BW_TOY, PEAK_TOY)}")
assert ridge == 4.0 and step.bound_by(BW_TOY, PEAK_TOY) == "memory"
assert abs(step.lower_bound_s(BW_TOY, PEAK_TOY) - 2.88) < 1e-12

hr("Part 5 -- batching: ceiling and crossover (TINY)")

f, K, W = f_tiny, 160, 2400
ceiling = budget.intensity_ceiling(TINY, S, DT)
print(f"ceiling = f / K = {f} / {K} = {ceiling:.4f}   (intensity as B -> infinity)")
assert abs(ceiling - 7.3) < 1e-12
for Bv in (1, 2, 8, 64, 4096):
    ai = budget.arithmetic_intensity(TINY, Bv, S, DT)
    print(f"  B={Bv:5d}: intensity {ai:.4f}")
    assert ai < ceiling
b_star = budget.crossover_batch(TINY, S, DT, BW_TOY, PEAK_TOY)
by_hand = ridge * W / (f - ridge * K)
print(f"crossover B* = r W / (f - r K) = {ridge:.0f} x {W} / ({f} - {ridge:.0f} x {K}) = {by_hand:.4f}")
assert abs(b_star - by_hand) < 1e-9
ai_at = b_star * f / (W + b_star * K)
print(f"intensity at B* = {ai_at:.6f}  (must equal the ridge, {ridge})")
assert abs(ai_at - ridge) < 1e-9
assert budget.crossover_batch(TINY, S, DT, BW_TOY, 8000.0) is None
print("with ridge 8 > ceiling 7.3: crossover is None -- no batch size ever becomes compute-bound")

hr("Part 6 -- COUNTED: PyTorch's FLOP counter on the real attention modules")


def counted_attention_flops(cfg: ModelConfig, ctx: int) -> int:
    model = QwenMoEModel(cfg).eval()
    attn_mod = model.blocks[0].attn
    cache = build_kv_cache(model)[0]
    with torch.no_grad():
        attn_mod(torch.randn(1, ctx - 1, cfg.d_model), torch.arange(ctx - 1), kv_cache=cache)
        with FlopCounterMode(display=False) as fc:
            attn_mod(torch.randn(1, 1, cfg.d_model), torch.tensor([ctx - 1]), kv_cache=cache)
    return fc.get_total_flops()


def modelled_attention_flops(cfg: ModelConfig, ctx: int) -> int:
    d, hd_ = cfg.d_model, budget.head_dim(cfg)
    if cfg.attention_variant == "mla":
        lat, r = cfg.mla_latent_dim, budget.rope_head_dim(cfg)
        proj = d * lat + d * cfg.n_heads * hd_ + d * cfg.n_heads * r + d * r + cfg.n_heads * hd_ * d
        dec = 2 * lat * cfg.n_heads * hd_
        return 2 * proj + 2 * ctx * dec + 2 * ctx * cfg.n_heads * ((hd_ + r) + hd_)
    proj = 2 * d * d + 2 * d * cfg.n_kv_heads * hd_
    return 2 * proj + 2 * ctx * cfg.n_heads * (2 * hd_)


variants = {
    "GQA  (H_kv=2)": SMOKE_TEST,
    "MHA  (H_kv=4)": dataclasses.replace(SMOKE_TEST, n_kv_heads=4),
    "MLA  (latent 8)": dataclasses.replace(SMOKE_TEST, attention_variant="mla", mla_latent_dim=8),
}
print(f"{'variant':16s} {'S':>4s} {'counted':>9s} {'modelled':>9s}")
for name, cfg in variants.items():
    for ctx in (4, 16, 33):
        c, m = counted_attention_flops(cfg, ctx), modelled_attention_flops(cfg, ctx)
        print(f"{name:16s} {ctx:4d} {c:9d} {m:9d}")
        assert c == m
    lo, hi = 4, 33
    slope_counted = (counted_attention_flops(cfg, hi) - counted_attention_flops(cfg, lo)) * cfg.n_layers
    slope_budget = budget.decode_flops_per_token(cfg, hi) - budget.decode_flops_per_token(cfg, lo)
    assert slope_counted == slope_budget, (name, slope_counted, slope_budget)
print("budget.decode_flops_per_token's context-dependent part equals the counted growth: OK")

hr("Part 7 -- the real model, SCALE_300M, on the MEASURED hardware")

cfg = dataclasses.replace(SCALE_300M, vocab_size=4097)  # the vocab journal 044 used
real = count_params(QwenMoEModel(cfg))
wp = budget.weight_params(cfg)
print(f"real model: total {real.total:,}, active {real.active:,}")
assert (wp.total, wp.active) == (real.total, real.active) == (337_458_944, 125_122_304)
print(f"dense read {wp.dense_read:,} + per-expert {wp.per_expert:,} x {wp.n_layers} layers")

kv_elems = 2 * cfg.n_kv_heads * (cfg.d_model // cfg.n_heads)
print(f"KV: 2 x {cfg.n_kv_heads} x {cfg.d_model // cfg.n_heads} = {kv_elems} elements/layer -> {cfg.n_layers} x {kv_elems} x 4 = {cfg.n_layers * kv_elems * 4:,} bytes/token")
assert budget.kv_bytes_per_token(cfg, DT) == cfg.n_layers * kv_elems * DT == 20_480

r = budget.ridge_point(MEASURED_BW, MEASURED_PEAK_FP32)
print(f"MEASURED ridge = {MEASURED_PEAK_FP32 / 1e12:.4f} TFLOP/s / {MEASURED_BW / 1e9:.3f} GB/s = {r:.3f} FLOP/byte")
assert abs(r - 31.8947) < 1e-3

S_REAL = 256  # SCALE_300M's own max_seq_len
print(f"\ndecode step, S={S_REAL}, fp32, all experts counted as read (upper bound on bytes):")
print(f"{'B':>4s} {'weights MB':>11s} {'KV MB':>9s} {'FLOPs G':>9s} {'intensity':>10s} {'t_mem ms':>9s} {'t_cmp ms':>9s} {'bound':>8s} {'tok/s <=':>9s}")
expect = {1: 0.190, 4: 0.753, 16: 2.88, 64: 9.80}
for Bv in (1, 4, 16, 64):
    s = budget.decode_step(cfg, Bv, S_REAL, DT)
    lb = s.lower_bound_s(MEASURED_BW, MEASURED_PEAK_FP32)
    print(f"{Bv:4d} {s.weight_bytes_read / 1e6:11.2f} {s.kv_bytes_read / 1e6:9.2f} {s.flops / 1e9:9.3f} "
          f"{s.intensity:10.3f} {1e3 * s.memory_time_s(MEASURED_BW):9.3f} {1e3 * s.compute_time_s(MEASURED_PEAK_FP32):9.4f} "
          f"{s.bound_by(MEASURED_BW, MEASURED_PEAK_FP32):>8s} {Bv / lb:9.1f}")
    assert abs(s.intensity - expect[Bv]) < 0.006, (Bv, s.intensity)
    assert s.bound_by(MEASURED_BW, MEASURED_PEAK_FP32) == "memory"
s1 = budget.decode_step(cfg, 1, S_REAL, DT)
bytes_b1 = 1_349_835_776 + 5_242_880  # weights read + one sequence's KV, worked by hand
assert s1.bytes_moved == bytes_b1 == 1_355_078_656
print(f"B=1 floor: {bytes_b1:,} bytes / {MEASURED_BW / 1e9:.3f} GB/s = {1e3 * bytes_b1 / MEASURED_BW:.4f} ms")
assert abs(1e3 * s1.memory_time_s(MEASURED_BW) - 6.3497) < 0.001  # milliseconds at B=1

print("\ncrossover and ceiling:")
for ctx in (256, 1024):
    ceil = budget.intensity_ceiling(cfg, ctx, DT)
    cross_all = budget.crossover_batch(cfg, ctx, DT, MEASURED_BW, MEASURED_PEAK_FP32)
    cross_two = budget.crossover_batch(cfg, ctx, DT, MEASURED_BW, MEASURED_PEAK_FP32, experts_touched_per_layer=cfg.top_k)
    print(f"  S={ctx:5d}: ceiling {ceil:7.3f} vs ridge {r:.3f} -> crossover (all experts) {cross_all}, (2 touched) {cross_two}")
assert abs(budget.intensity_ceiling(cfg, 256, DT) - 49.230) < 0.01
assert abs(budget.crossover_batch(cfg, 256, DT, MEASURED_BW, MEASURED_PEAK_FP32) - 473.68) < 0.05
assert abs(budget.crossover_batch(cfg, 256, DT, MEASURED_BW, MEASURED_PEAK_FP32, experts_touched_per_layer=2) - 175.63) < 0.05
assert abs(budget.intensity_ceiling(cfg, 1024, DT) - 13.433) < 0.01
assert budget.crossover_batch(cfg, 1024, DT, MEASURED_BW, MEASURED_PEAK_FP32) is None
print("  (S=1024 exceeds SCALE_300M's trained max_seq_len of 256: arithmetic on the config, not a claim about the model)")

print("\nMoE: weight bytes a step reads, by experts touched per layer (B=1):")
dense_mb = wp.dense_read * DT / 1e6
for t in range(cfg.top_k, cfg.n_routed_experts + 1):
    rb = budget.weight_bytes_read_per_step(cfg, DT, t)
    print(f"  touched={t}: {rb / 1e6:9.2f} MB  (dense {dense_mb:.2f} MB + {t * cfg.n_layers} expert-layers x {wp.per_expert * DT / 1e6:.3f} MB)")
two = budget.weight_bytes_read_per_step(cfg, DT, 2)
allx = budget.weight_bytes_read_per_step(cfg, DT)
print(f"  all experts / two experts = {allx / two:.3f}x more bytes for identical FLOPs")
dense_b, expert_layer_b = 54_343_424 * DT, 3_538_944 * DT          # 217,373,696 and 14,155,776 bytes
assert dense_b == 217_373_696 and expert_layer_b == 14_155_776
assert two == dense_b + 20 * expert_layer_b == 500_489_216          # 2 experts x 10 layers
assert allx == dense_b + 80 * expert_layer_b == 1_349_835_776       # 8 experts x 10 layers

mla = dataclasses.replace(cfg, attention_variant="mla", mla_latent_dim=128)  # HYPOTHETICAL: no trained MLA 300M exists
print("\nHYPOTHETICAL MLA variant (latent 128, chosen here; never trained):")
print(f"  KV bytes/token {budget.kv_bytes_per_token(mla, DT):,} vs GQA {budget.kv_bytes_per_token(cfg, DT):,}"
      f"  ({budget.kv_bytes_per_token(cfg, DT) / budget.kv_bytes_per_token(mla, DT):.2f}x smaller)")
print(f"  decode FLOPs/token at S=256: {budget.decode_flops_per_token(mla, 256):,} vs GQA {budget.decode_flops_per_token(cfg, 256):,}"
      f"  ({budget.decode_flops_per_token(mla, 256) / budget.decode_flops_per_token(cfg, 256):.2f}x more)")
assert budget.kv_bytes_per_token(mla, DT) == 6_400
assert budget.decode_flops_per_token(mla, 256) == 1_267_196_928
print("  the same step on the MEASURED device, GQA vs hypothetical MLA:")
for Bv in (1, 64):
    for label, c in (("GQA", cfg), ("MLA", mla)):
        s = budget.decode_step(c, Bv, 256, DT)
        print(f"    B={Bv:3d} {label}: t_mem {1e3 * s.memory_time_s(MEASURED_BW):6.3f} ms, "
              f"t_cmp {1e3 * s.compute_time_s(MEASURED_PEAK_FP32):6.3f} ms -> {s.bound_by(MEASURED_BW, MEASURED_PEAK_FP32)}-bound")
assert budget.decode_step(mla, 1, 256, DT).bound_by(MEASURED_BW, MEASURED_PEAK_FP32) == "memory"
assert budget.decode_step(mla, 64, 256, DT).bound_by(MEASURED_BW, MEASURED_PEAK_FP32) == "compute"
assert budget.decode_step(cfg, 64, 256, DT).bound_by(MEASURED_BW, MEASURED_PEAK_FP32) == "memory"

hr("Part 8 -- how many sequences fit (MEASURED memory = 24 GiB)")

weights_resident = budget.weight_bytes(cfg, DT)
print(f"weights resident (all experts, fp32) = {weights_resident:,} bytes")
for label, c, ctx in (("GQA", cfg, 256), ("GQA", cfg, 1024), ("MLA (hypothetical)", mla, 1024)):
    n = budget.max_concurrent_sequences(c, DT, MEASURED_MEMORY, ctx)
    per = budget.kv_bytes(c, ctx, DT)
    avail = MEASURED_MEMORY * 0.9 - budget.weight_bytes(c, DT)
    print(f"  {label:20s} S={ctx:5d}: ({MEASURED_MEMORY:,} x 0.9 - {budget.weight_bytes(c, DT):,}) / {per:,} = {avail / per:.2f} -> {n}")
    assert n == int(avail // per) and n * per <= avail < (n + 1) * per
assert budget.max_concurrent_sequences(cfg, DT, MEASURED_MEMORY, 256) == 4166
assert budget.max_concurrent_sequences(cfg, DT, MEASURED_MEMORY, 1024) == 1041
assert budget.max_concurrent_sequences(mla, DT, MEASURED_MEMORY, 1024) == 3331

hr("Part 9 -- a discrepancy this work found in existing code")

# `scripts/check_capacity.estimate_params` omitted MLA's `w_q` (d x H x d_k per layer) until task 2
# of the inference spec. Reconstruct what the old formula returned and show the fix matches the real model.
mla_smoke = dataclasses.replace(SMOKE_TEST, attention_variant="mla", mla_latent_dim=8)
real_mla_smoke = count_params(QwenMoEModel(mla_smoke))
missing = mla_smoke.n_layers * mla_smoke.d_model * mla_smoke.n_heads * (mla_smoke.d_model // mla_smoke.n_heads)
print(f"SMOKE_TEST + MLA: real total {real_mla_smoke.total:,}")
print(f"  old estimate_params = real - missing w_q = {real_mla_smoke.total:,} - {missing:,} = {real_mla_smoke.total - missing:,}")
print(f"  fixed estimate_params                    = {estimate_params(mla_smoke)[0]:,}")
assert estimate_params(mla_smoke) == (real_mla_smoke.total, real_mla_smoke.active)
assert missing == 8192

print("\nAll assertions passed.")
