"""Reproduces every number in `053-batched-generation.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_053_batched_generation.py

  HAND      slot accounting for a left-padded batch; the expected longest prompt of B uniform prompts; the expected
            number of experts B tokens touch; the roofline floor per batch size for both models.
  COMPUTED  the real `generate_batch` on a tiny random model (slot counts must equal the hand formula); a Monte Carlo
            check of the expected-experts formula.
  MEASURED  one session on 2026-11-25 (MPS, torch 2.13.0, fp32, `scripts/bench_batch.py`, `scripts/probe_skinny_matmul.py`
            and one interleaved A/B). Embedded as labelled inputs; every ratio is recomputed here.

Part B is Qwen3-1.7B. Its B=32 cells and its ragged B=16 cell are NOT used: see Part 8.
"""
from __future__ import annotations

import dataclasses
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from configs.presets import SCALE_300M  # noqa: E402
from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.infer import budget  # noqa: E402
from qwenmoe.infer.batch import generate_batch  # noqa: E402
from qwenmoe.infer.hf_import import config_from_hf  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402
from qwenmoe.tokenizer.char import CharTokenizer  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


HF = {"model_type": "qwen3", "vocab_size": 151936, "hidden_size": 2048, "num_hidden_layers": 28,
      "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 6144,
      "rope_theta": 1000000, "rms_norm_eps": 1e-06, "tie_word_embeddings": True, "hidden_act": "silu",
      "attention_bias": False, "use_sliding_window": False, "rope_scaling": None}
REAL = config_from_hf(HF)
OURS = dataclasses.replace(SCALE_300M, vocab_size=4097)

# MEASURED, session 3 (runs/hardware/mps_float32_session3.json)
BW, PEAK = 220548798514.9622, 5674078732776.747
# MEASURED, scripts/bench_batch.py: (B, decode step s, prefill+1 s, total s for N tokens, tokens/s, slot waste, mean prompt len, prefill width)
N_NEW = 32
OURS_EQUAL = [(1, 0.03235, 0.0975, 1.0896, 29.37, 0.0, 64, 64), (2, 0.03683, 0.1403, 1.2612, 50.75, 0.0, 64, 64),
              (4, 0.05254, 0.1378, 1.7666, 72.46, 0.0, 64, 64), (8, 0.07006, 0.1989, 2.3647, 108.26, 0.0, 64, 64),
              (16, 0.07408, 0.2857, 2.5189, 203.26, 0.0, 64, 64), (32, 0.08075, 0.4759, 2.9792, 343.72, 0.0, 64, 64)]
OURS_RAGGED = [(1, 0.03072, 0.1463, 1.0878, 29.42, 0.0, 94, 94), (2, 0.03754, 0.1909, 1.3535, 47.28, 0.2172, 64.5, 91),
               (4, 0.04673, 0.2195, 1.7189, 74.47, 0.2277, 81.75, 115), (8, 0.06593, 0.3161, 2.337, 109.54, 0.2744, 80.75, 123),
               (16, 0.06955, 0.454, 2.6102, 196.15, 0.2642, 82.3125, 123), (32, 0.07847, 0.7527, 3.1854, 321.47, 0.3359, 74.59375, 125)]
QWEN_EQUAL = [(1, 0.05513, 0.1616, 1.8707, 17.11, 0.0, 64, 64), (2, 0.05537, 0.2792, 2.0075, 31.88, 0.0, 64, 64),
              (4, 0.06564, 0.4137, 2.4987, 51.23, 0.0, 64, 64), (8, 0.105, 0.6994, 3.9542, 64.74, 0.0, 64, 64),
              (16, 0.09126, 1.4755, 4.3044, 118.95, 0.0, 64, 64)]
QWEN_RAGGED = [(1, 0.05496, 0.1964, 1.8662, 17.15, 0.0, 65, 65), (2, 0.05411, 0.4361, 2.1135, 30.28, 0.06, 81.5, 119),
               (4, 0.06604, 0.7489, 2.7839, 45.98, 0.1731, 88.5, 118), (8, 0.10316, 1.407, 4.6574, 54.97, 0.3055, 67.625, 119)]
# the cells excluded from every conclusion (Part 8): (B, step s) -- ragged B=16 twice, and B=32 from the first (contended) run
EXCLUDED = {"qwen3 ragged B=16 (run 2)": 2.11445, "qwen3 ragged B=16 (rerun alone)": 2.10194,
            "qwen3 equal B=32 (run 1)": 6.01688, "qwen3 ragged B=32 (run 1)": 30.30498}

# ---------------------------------------------------------------------------------------
hr("Part 1 -- slots: what a left-padded batch computes  (HAND, then the real code)")
lengths, N = [3, 5, 9], 4
B, W = len(lengths), max(lengths)
m = sum(lengths) / B
computed = B * W + B * (N - 1)                       # one prefill of B x W slots, then N-1 steps of B slots
real = sum(lengths) + B * (N - 1)                    # every row still live in every step
wasted = computed - real
print(f"  prompts of {lengths} tokens, N={N} new tokens: B={B}, width W={W}, mean length {m:.4f}")
print(f"  slots computed = B*W + B*(N-1) = {B}*{W} + {B}*{N - 1} = {computed}")
print(f"  slots real     = sum(len) + B*(N-1) = {sum(lengths)} + {B * (N - 1)} = {real}")
print(f"  waste          = B*(W - mean) = {B}*({W} - {m:.4f}) = {B * (W - m):.4f} slots = {wasted}/{computed} = {wasted / computed:.4f}")
assert (computed, real, wasted) == (36, 26, 10) and abs(B * (W - m) - wasted) < 1e-9
tok = CharTokenizer()
tok.train("abcdefghijklmnopqrstuvwxyz ")
torch.manual_seed(0)
tiny = QwenMoEModel(ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=32,
                                max_seq_len=64, n_routed_experts=4, top_k=2, n_shared_experts=1)).eval()
prompts = ["abc", "abcde", "abcdefghi"]
_, st = generate_batch(tiny, tok, prompts, max_new_tokens=N, temperature=0, return_stats=True)
print(f"  real generate_batch: prefill width {st.prefill_width}, forward calls {st.forward_calls}, slots {st.slots_computed} computed / "
      f"{st.slots_real} real, waste {st.waste_fraction:.4f}")
assert (st.prefill_width, st.forward_calls, st.slots_computed, st.slots_real) == (W, N, computed, real)
assert abs(st.waste_fraction - wasted / computed) < 1e-12
print("  general form: waste fraction = (W - mean)/(W + N - 1), independent of B  [every decode step is all real, so it dilutes the padding]")
assert abs((W - m) / (W + N - 1) - wasted / computed) < 1e-12

# ---------------------------------------------------------------------------------------
hr("Part 2 -- the longest of B random prompts sets the width  (HAND, exact)")
LO, HI = 32, 128
span = HI - LO + 1
mean_len = (LO + HI) / 2
print(f"  prompt lengths uniform on the integers {LO}..{HI}: {span} values, mean {mean_len}")
print("  E[max of B] = HI - sum_{m=LO}^{HI-1} F(m)^B, with F(m) = (m - LO + 1)/span   (P(max <= m) = F(m)^B)")


def expected_max(Bn: int) -> float:
    return HI - sum(((mm - LO + 1) / span) ** Bn for mm in range(LO, HI))


assert abs(expected_max(1) - mean_len) < 1e-9                       # B=1: the max is the sample itself
brute = sum(max(a, b) for a in range(LO, HI + 1) for b in range(LO, HI + 1)) / span ** 2
assert abs(expected_max(2) - brute) < 1e-9                          # B=2 by enumerating all 97*97 pairs
print(f"  check: B=1 gives {expected_max(1)} (the mean); B=2 gives {expected_max(2):.4f}, enumerating all {span}^2 pairs gives {brute:.4f}")
print(f"\n  {'B':>3} {'E[width]':>9} {'expected waste (W-80)/(W+31)':>30} | {'measured width':>14} {'measured waste':>15} {'(W-m)/(W+31) from the row':>26}")
for (Bn, _s, _p, _t, _tp, waste, ml, width) in OURS_RAGGED:
    ew = expected_max(Bn)
    pred = (ew - mean_len) / (ew + N_NEW - 1)
    row_formula = (width - ml) / (width + N_NEW - 1)
    print(f"  {Bn:>3} {ew:9.2f} {pred:30.4f} | {width:14} {waste:15.4f} {row_formula:26.4f}")
    if Bn in (2, 4, 8, 16):
        assert abs(row_formula - waste) < 5e-5, (Bn, row_formula, waste)      # the same formula, fed the row's own width and mean
print("  The measured waste equals (W - mean)/(W + N - 1) fed with that row's width and mean, to 4 decimals, for B = 2, 4, 8, 16.")
w32 = OURS_RAGGED[-1]
print(f"  B=32 is the exception: the formula gives {(w32[7] - w32[6]) / (w32[7] + N_NEW - 1):.4f}, the row says {w32[5]:.4f}. The row's three "
      "numbers are each a median over 3 repetitions, and a median of a ratio is not the ratio of medians.")
assert abs((w32[7] - w32[6]) / (w32[7] + N_NEW - 1) - w32[5]) > 5e-3
print("  Expected waste climbs with B (the maximum of more prompts is longer) towards (HI-mean)/(HI+N-1):")
limit = (HI - mean_len) / (HI + N_NEW - 1)
print(f"  limit as B -> infinity = ({HI} - {mean_len}) / ({HI} + {N_NEW - 1}) = {limit:.4f}")
assert abs(limit - 48 / 159) < 1e-12 and expected_max(2000) > HI - 0.1

# ---------------------------------------------------------------------------------------
hr("Part 3 -- experts a batch touches, and the roofline floor per B  (HAND; Monte Carlo as a check)")
Nx, kx = OURS.n_routed_experts, OURS.top_k
print(f"  our MoE: N={Nx} routed experts, top-{kx}. If every token chose its {kx} experts uniformly at random, a given expert is missed by")
print(f"  one token with probability 1 - k/N = {1 - kx / Nx}, by B tokens with (1 - k/N)^B, so E[experts touched] = N (1 - (1 - k/N)^B).")
print("  ASSUMPTION: uniform routing. The real router is not uniform (journal 049's load counts), so this under-counts the skew.")


def e_touched(Bn: int) -> float:
    return Nx * (1 - (1 - kx / Nx) ** Bn)


rng = random.Random(0)
for Bn in (2, 4):
    trials = 20000
    got = sum(len({e for _ in range(Bn) for e in rng.sample(range(Nx), kx)}) for _ in range(trials)) / trials
    print(f"  Monte Carlo B={Bn}, {trials} trials: {got:.3f}   formula: {e_touched(Bn):.3f}")
    assert abs(got - e_touched(Bn)) < 0.03
assert e_touched(1) == kx and abs(e_touched(2) - 3.5) < 1e-12

CTX = statistics.mean(range(65, 96))                  # the timed steps feed positions 65..95 of a 64-token prompt
print(f"\n  context during the timed decode steps: mean of 65..95 = {CTX} attended keys per sequence")
ridge = PEAK / BW
print(f"  ridge point = {PEAK:,.0f} FLOP/s / {BW:,.0f} B/s = {ridge:.2f} FLOP/B\n")
FLOOR = {}
print(f"  {'model':<6} {'B':>3} {'E':>6} {'weights MB':>11} {'KV MB':>8} {'FLOP/B':>7} {'floor ms':>9} {'bound':>7}")
for name, cfg, rows in (("ours", OURS, OURS_EQUAL), ("qwen3", REAL, QWEN_EQUAL)):
    for (Bn, *_rest) in rows:
        E = e_touched(Bn) if cfg.ffn_type == "moe" else None
        s = budget.decode_step(cfg, Bn, int(CTX), 4, experts_touched_per_layer=E)
        FLOOR[(name, Bn)] = s.lower_bound_s(BW, PEAK)
        print(f"  {name:<6} {Bn:>3} {(f'{E:6.2f}' if E is not None else '     -')} {s.weight_bytes_read / 1e6:11.1f} {s.kv_bytes_read / 1e6:8.1f} "
              f"{s.intensity:7.2f} {FLOOR[(name, Bn)] * 1e3:9.2f} {s.bound_by(BW, PEAK):>7}")
        assert s.bound_by(BW, PEAK) == "memory"
        # the floor is bytes / bandwidth: recompute it from the parts
        assert abs(FLOOR[(name, Bn)] - (s.weight_bytes_read + s.kv_bytes_read) / BW) < 1e-12
for name, cfg in (("ours", OURS), ("qwen3", REAL)):
    ctx_all = int(CTX)
    cross = budget.crossover_batch(cfg, ctx_all, 4, BW, PEAK, experts_touched_per_layer=(cfg.n_routed_experts if cfg.ffn_type == "moe" else None))
    ceil = budget.intensity_ceiling(cfg, ctx_all, 4)
    print(f"  {name}: intensity ceiling {ceil:.2f} FLOP/B; "
          + (f"compute-bound only above B = {cross:,.0f} (all experts read)" if cross else "never compute-bound at any B"))
    assert cross is None or cross > 32
print("  So on this device both models should stay memory-bound for the whole sweep: no knee is predicted below B=32.")

# ---------------------------------------------------------------------------------------
hr("Part 4 -- MEASURED against the floor, our MoE (Part A)")
print(f"  {'B':>3} {'measured ms':>12} {'floor ms':>9} {'ratio':>6} {'tok/s':>7} {'speedup':>8} {'efficiency':>11}")
base = OURS_EQUAL[0]
ratios = []
for (Bn, step, _p, tot, tps, *_r) in OURS_EQUAL:
    ratio = step / FLOOR[("ours", Bn)]
    ratios.append(ratio)
    speed = tps / base[4]
    print(f"  {Bn:>3} {step * 1e3:12.2f} {FLOOR[('ours', Bn)] * 1e3:9.2f} {ratio:6.1f} {tps:7.1f} {speed:8.2f} {speed / Bn * 100:10.0f}%")
    assert abs(tps - Bn * N_NEW / tot) < 0.02 * tps                          # throughput = B N / t_N (rounded inputs)
print(f"  measured/floor stays between {min(ratios):.1f} and {max(ratios):.1f} at every B")
g_meas = OURS_EQUAL[-1][1] / OURS_EQUAL[0][1]
g_floor = FLOOR[("ours", 32)] / FLOOR[("ours", 1)]
print(f"  B=1 -> B=32 growth: measured {g_meas:.2f}x, floor {g_floor:.2f}x (the floor's growth comes from more experts' bytes, then KV)")
assert 10 < min(ratios) and max(ratios) < 15 and abs(g_meas - 2.50) < 0.01 and abs(g_floor - 2.79) < 0.01
last = OURS_EQUAL[-1][4] / OURS_EQUAL[-2][4]
print(f"  last doubling (B=16 -> 32): throughput x{last:.2f} (perfect would be x2); 32 sequences give x{OURS_EQUAL[-1][4] / base[4]:.1f}, not x32")
assert abs(last - 1.69) < 0.01
print("  The level is ~12x the floor (host-bound, journal 049); the growth with B tracks the floor's growth within 12%. That agreement is observed, not explained.")

# ---------------------------------------------------------------------------------------
hr("Part 5 -- MEASURED against the floor, Qwen3-1.7B (Part B)")
print(f"  {'B':>3} {'measured ms':>12} {'floor ms':>9} {'ratio':>6} {'tok/s':>7} {'speedup':>8} {'efficiency':>11}")
qb = QWEN_EQUAL[0]
for (Bn, step, _p, tot, tps, *_r) in QWEN_EQUAL:
    speed = tps / qb[4]
    print(f"  {Bn:>3} {step * 1e3:12.2f} {FLOOR[('qwen3', Bn)] * 1e3:9.2f} {step / FLOOR[('qwen3', Bn)]:6.2f} {tps:7.1f} {speed:8.2f} {speed / Bn * 100:10.0f}%")
print("  The floor says: weights are 6,882 MB of every step whatever B is, so step time should be flat (31.3 -> 32.5 ms). It is not:")
rise = QWEN_EQUAL[-1][1] / QWEN_EQUAL[0][1]
print(f"  measured step rises {rise:.2f}x from B=1 to B=16 while the floor rises {FLOOR[('qwen3', 16)] / FLOOR[('qwen3', 1)]:.3f}x, and B=8 ({QWEN_EQUAL[3][1] * 1e3:.1f} ms) is SLOWER than B=16 ({QWEN_EQUAL[4][1] * 1e3:.1f} ms).")
assert QWEN_EQUAL[3][1] > QWEN_EQUAL[4][1] and rise > 1.5 and FLOOR[("qwen3", 16)] / FLOOR[("qwen3", 1)] < 1.05
print("  The roofline does not predict this. Part 7 tests one cause.")

# ---------------------------------------------------------------------------------------
hr("Part 6 -- MEASURED: the price of the general path at B=1 (interleaved A/B, 5 repetitions each)")
AB = {"ours": {"generate": [32.6, 31.2, 28.3, 28.7, 28.8], "batch": [39.8, 31.7, 30.7, 31.6, 31.0]},
      "qwen3": {"generate": [46.9, 49.0, 51.1, 47.8, 47.2], "batch": [59.2, 55.0, 51.5, 52.0, 53.0]}}
for name, d in AB.items():
    g, b = statistics.median(d["generate"]), statistics.median(d["batch"])
    print(f"  {name:<6} generate() {g:.2f} ms   generate_batch(B=1) {b:.2f} ms   +{b - g:.2f} ms = +{(b / g - 1) * 100:.1f}%")
    assert 0.05 < b / g - 1 < 0.15 and all(x > y for x, y in zip(sorted(d["batch"])[:3], sorted(d["generate"])[:3]))
print("  Both runs of both models lose about a tenth per step for the additive mask, the position tensors and the token mask, even with no padding.")
q_gen = statistics.median(AB["qwen3"]["generate"])
print(f"  Machine state moves a step by more than that between sessions: Qwen3 generate() was 40.91 ms in journal 052's session, {q_gen:.1f} ms here (+{(q_gen / 40.91 - 1) * 100:.0f}%).")
assert q_gen / 40.91 - 1 > 0.10
q_bat = statistics.median(AB["qwen3"]["batch"])
print(f"  Against the B=1 floor ({FLOOR[('qwen3', 1)] * 1e3:.2f} ms), in THIS session: generate() {q_gen / (FLOOR[('qwen3', 1)] * 1e3):.2f}x, generate_batch {q_bat / (FLOOR[('qwen3', 1)] * 1e3):.2f}x"
      " (journal 052 recorded 1.29x for generate() in an earlier session)")
assert round(q_gen / (FLOOR[("qwen3", 1)] * 1e3), 2) == 1.53 and round(q_bat / (FLOOR[("qwen3", 1)] * 1e3), 2) == 1.69

# ---------------------------------------------------------------------------------------
hr("Part 7 -- MEASURED: does a skinny fp32 matmul stay at memory bandwidth?  (two runs of probe_skinny_matmul.py)")
WBYTES = 6144 * 2048 * 4
SK1 = {1: 0.256, 2: 0.258, 4: 0.405, 8: 0.828, 16: 0.403, 32: 0.796, 64: 0.781}      # ms per (B,2048)@(2048,6144) product, run 1
SK2 = {1: 0.253, 2: 0.241, 4: 0.277, 8: 0.406, 16: 0.279, 32: 0.361, 64: 0.612}      # run 2, same session, later
print(f"  one weight = 6144 x 2048 x 4 = {WBYTES:,} bytes; copy probe says {BW / 1e9:.1f} GB/s")
print(f"  {'B':>3} {'run1 ms':>8} {'GB/s':>6} {'run2 ms':>8} {'GB/s':>6}")
for Bn in SK1:
    print(f"  {Bn:>3} {SK1[Bn]:8.3f} {WBYTES / (SK1[Bn] * 1e-3) / 1e9:6.1f} {SK2[Bn]:8.3f} {WBYTES / (SK2[Bn] * 1e-3) / 1e9:6.1f}")
assert WBYTES == 50_331_648
for sk in (SK1, SK2):
    assert WBYTES / (sk[1] * 1e-3) > 0.85 * BW and WBYTES / (sk[2] * 1e-3) > 0.85 * BW      # B=1, 2 stream at ~the probe's bandwidth
    assert sk[8] > sk[16] and sk[8] > 1.4 * sk[1]                                              # B=8 is slower than B=16, in both runs
print("  What repeats in both runs: B = 1 and 2 stream the weight at about the probe's bandwidth; B = 8 is much slower than B = 16.")
print("  What does not repeat: the size of the dip (B=8: 0.828 ms then 0.406 ms; B=4: 0.405 then 0.277). Load on the machine moves it.")
per_step = lambda sk, Bn: 28 * 3 * (sk[Bn] - sk[1])      # 28 layers x (gate, up, down) FFN products, extra time over B=1
meas_extra = (QWEN_EQUAL[3][1] - QWEN_EQUAL[0][1]) * 1e3
print(f"\n  If only the FFN products slow down (28 layers x 3 matrices), the extra step time at B=8 over B=1 would be")
print(f"  run 1: {per_step(SK1, 8):.1f} ms   run 2: {per_step(SK2, 8):.1f} ms   against the whole-step extra measured: {meas_extra:.1f} ms")
assert 45 < per_step(SK1, 8) < 50 and 12 < per_step(SK2, 8) < 14 and 49 < meas_extra < 51
print("  Run 1 happens to match; run 2 explains a quarter of it. So: CONSISTENT with kernel behaviour, not a measured attribution.")

# ---------------------------------------------------------------------------------------
hr("Part 8 -- cells excluded, and why  (MEASURED)")
for k, v in EXCLUDED.items():
    print(f"  {k:<34} step {v:9.4f} s = {v / FLOOR[('qwen3', 16)]:7.1f}x the B=16 floor")
print("  - The first Qwen3 sweep left 13.5 of 14.3 GB of swap in use (read right after it) and gave a NEGATIVE step time (ragged B=4: -29.08 ms, a t_N below t_1).")
print("  - Ragged B=16 repeated (2.11 s, 2.10 s) when run alone with ~10 GB free, so it is not a one-off swap spike; but a probe run between the two gave 0.15-0.20 s for")
print("    ragged B=16 at N=16, and the same probe run afterwards gave 2.7-4.0 s at N=16 and N=32 alike. It depends on the machine's state, not on B, width or N. Cause not found.")
print("  - Qwen3 fp32 at B=32 needs 2.3 GB for the prefill logits alone (32 x 128 x 151,936 x 4 bytes), next to 6.9 GB of weights, on a 24 GB machine.")
logits = 32 * 128 * 151936 * 4
print(f"    = {logits:,} bytes = {logits / 2 ** 30:.2f} GiB")
assert logits == 2_489_319_424
first_run = {1: 0.05908, 2: 0.07039, 4: 0.08881, 8: 0.11656, 16: 0.10693}      # first (contended) Qwen3 sweep, equal prompts, step s
diffs = {Bn: first_run[Bn] / next(r[1] for r in QWEN_EQUAL if r[0] == Bn) - 1 for Bn in first_run}
print("  first (contended) vs second Qwen3 run, equal prompts, same cells: " + ", ".join(f"B={b}: {d * 100:+.0f}%" for b, d in diffs.items()))
assert max(diffs.values()) > 0.30 and max(diffs, key=diffs.get) == 4
print("  None of these cells appears in any conclusion above.")
print("\nALL CHECKS PASSED")
