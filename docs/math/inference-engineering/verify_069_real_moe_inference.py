"""Reproduces every number in `069-real-moe-inference.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_069_real_moe_inference.py

  HAND      what a batch of tokens does to a 32-expert, top-8 layer: the distinct experts touched (the overlap of two tokens' expert sets,
            enumerated, then the closed form), the bytes a step reads, why the imbalance factor can never exceed N/k, the prediction from
            each expert's own popularity on a four-expert example, the expert-parallel slowdown of one token (exact, by enumeration),
            and the bytes the per-step expert-weight copy moves.
  COMPUTED  the real `moe_stats`, `budget` and `ep_model` functions on Granite-3.0-1B-A400M's own `config.json` (committed in
            `journey_of_a_model/figures/066/`), each asserted against its hand number.
  MEASURED  pinned inputs from the real-weights runs of journal 069 (`runs/infer_bench/real_moe/bench_moe_granite_*`, git-ignored;
            where the JSON is present the pins are re-read and compared, otherwise that check prints SKIP). A pin is never recomputed
            from a formula here; what is derived from it is.
  SIMULATED one Monte Carlo (the long-run imbalance of a perfectly uniform router), seeded, asserted within a stated band.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from qwenmoe.infer import budget, moe_stats  # noqa: E402
from qwenmoe.infer.hf_import import config_from_hf  # noqa: E402

RUNS = ROOT / "runs" / "infer_bench" / "real_moe"
N, K, L, D, F = 32, 8, 24, 1024, 512            # experts, top-k, layers, d_model, d_ff: read from the config below and asserted equal


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def close(a, b, tol=1e-6, what=""):
    ok = abs(a - b) <= tol * max(1.0, abs(b))
    print(f"  {'ok ' if ok else 'BAD'} {what}: {a:.6g}  (expected {b:.6g})")
    assert ok, what


def check(cond: bool, what: str) -> None:
    print(f"  {'ok ' if cond else 'BAD'} {what}")
    assert cond, what


cfg = config_from_hf(json.loads((ROOT / "journey_of_a_model" / "figures" / "066" / "granite_3_0_1b_a400m.config.json").read_text()), max_seq_len=4096)
assert (cfg.n_routed_experts, cfg.top_k, cfg.n_layers, cfg.d_model, cfg.d_ff) == (N, K, L, D, F)

# ---- MEASURED pins (journal 069; laptop, float32; counts on the CPU, timings on MPS) -------------------------------------------------
TOUCHED = {1: 8.0, 2: 13.164, 4: 20.088, 8: 25.422, 16: 29.159, 32: 31.049}           # experts touched per layer, mean over 3,384 layer-forwards
IMBALANCE_DECODE = {1: 4.00, 2: 3.77, 4: 3.24, 8: 3.02, 16: 2.81, 32: 2.71}
LONG_RUN_IMBALANCE, LONG_RUN_TOKENS = 2.552, 8192                                       # per layer, 32 held-out windows of 256 tokens
POPULARITY_PREDICTION = {2: 13.27, 4: 19.73, 8: 25.59, 16: 29.32, 32: 31.06}            # computed from the long-run per-expert loads (checked below if the JSON exists)
ALWAYS_ON = {"always_on_layers": {1: 8, 2: 26}}                                          # layer -> the expert that every one of the 8,192 tokens chose
BW = 213_410_960_844.0297                                                               # copy bandwidth of this laptop (runs/hardware/mps_float32.json)
STEP_MS = {1: 62.394, 2: 72.863, 4: 112.450, 8: 149.194, 16: 208.217, 32: 190.761}      # decode step, unsynchronised median
STEP_MS_TIMED = {1: 81.630, 2: 93.202, 4: 135.568, 8: 158.009, 16: 200.489, 32: 194.901}
STACK_MS = {1: 21.102, 2: 28.842, 4: 38.824, 8: 48.454, 16: 55.779, 32: 58.652}         # the copy, per decode step, median
MICRO = {1: (2.244, 1.635), 2: (2.836, 4.526), 4: (3.299, 8.425), 8: (4.944, 20.666), 16: (5.949, 37.502),
         32: (4.824, 71.870), 64: (5.407, 140.800), 128: (5.838, 279.062)}              # layer 12: (batched ms, gather ms) at T tokens
GATHER_ENGINE_TOK_S = {1: (11.8, 14.5), 2: (19.9, 11.6), 4: (24.4, 11.7), 8: (40.6, 15.1), 16: (74.6, 16.5)}   # off, on


# =====================================================================================================================
hr("Part 1: how many experts does a batch touch? (HAND, then COMPUTED)")
# Two tokens, each choosing 8 of 32. A and B are the two sets; touched = |A u B| = 16 - |A n B|. For a fixed A, the overlap |A n B|
# is hypergeometric: B takes j of A's 8 experts and 8-j of the other 24.
den = math.comb(32, 8)
pmf = {j: math.comb(8, j) * math.comb(24, 8 - j) / den for j in range(9)}
close(sum(pmf.values()), 1.0, 1e-12, "the overlap distribution sums to 1")
mean_overlap = sum(j * p for j, p in pmf.items())
close(mean_overlap, 8 * 8 / 32, 1e-12, "mean overlap = k*k/N = 2")
close(16 - mean_overlap, 14.0, 1e-12, "mean experts touched by 2 tokens = 16 - 2 = 14")
close(moe_stats.expected_touched_uniform(N, K, 2), 14.0, 1e-12, "closed form N(1-(1-k/N)^T) at T=2 (= 32 * (1 - 0.5625))")
var_overlap = sum((j - mean_overlap) ** 2 * p for j, p in pmf.items())
close(var_overlap, 8 * 0.25 * 0.75 * 24 / 31, 1e-12, "overlap variance = n (K/N)(1-K/N)(N-n)/(N-1) = 36/31")
close(math.sqrt(var_overlap), 1.0777, 1e-4, "spread of the touched count at T=2 (the bench prints 1.08)")
close(moe_stats.binomial_sd_of_touched(N, K, 2), math.sqrt(var_overlap), 1e-9, "the code's spread formula equals the enumeration at T=2")
print("\n  T   closed form N(1-(3/4)^T)")
for T in (1, 2, 4, 8, 16, 32):
    e = moe_stats.expected_touched_uniform(N, K, T)
    close(e, 32 * (1 - 0.75 ** T), 1e-12, f"T={T}")
close(moe_stats.expected_touched_uniform(N, K, 1), 8.0, 1e-12, "one token touches exactly k = 8")
close(32 * 0.75 ** 32, 0.003213, 1e-3, "the expected number of experts 32 tokens leave untouched: 32 * 0.75^32 = 0.0032")
check(moe_stats.expected_touched_uniform(N, K, 32) > 31.996, "so 32 tokens touch 31.997 of the 32 experts")

print("\n  measured touched against the uniform prediction (MEASURED means; the spread is the *per-layer-forward* sd, so the mean's error is ~sd/58):")
for T, got in TOUCHED.items():
    uni = moe_stats.expected_touched_uniform(N, K, T)
    sd = moe_stats.binomial_sd_of_touched(N, K, T)
    print(f"    T={T:2d}: measured {got:6.2f}  uniform {uni:6.2f}  ({100 * (got - uni) / uni:+5.1f}%)  per-forward sd {sd:.2f}")
    check(got <= uni + 1e-9, f"T={T}: not above the uniform prediction")
check(abs(TOUCHED[8] - moe_stats.expected_touched_uniform(N, K, 8)) > 2 * moe_stats.binomial_sd_of_touched(N, K, 8) / math.sqrt(3384),
      "at T=8 the deficit (3.4 experts) is far outside the standard error of the mean over 3,384 forwards (0.025)")

# =====================================================================================================================
hr("Part 2: the bytes a step reads (HAND, then COMPUTED)")
V = 49_152
attn = D * 1024 + 2 * D * 512 + 1024 * D                       # q (16 heads of 64), k and v (8 heads of 64), o
per_layer_fixed = attn + 2 * D + D * N                          # + two RMSNorm gains + the router
dense_read = V * D + D + L * per_layer_fixed                    # tied embedding = the output head; + final norm
per_expert = 3 * D * F
check(attn == 3_145_728, "attention per layer: 1,048,576 + 524,288 + 524,288 + 1,048,576 = 3,145,728")
close(dense_read, 126_665_728, 1e-12, "read by every step regardless of routing: 50,331,648 + 1,024 + 24 * (3,145,728 + 2,048 + 32,768)")
close(per_expert, 1_572_864, 1e-12, "one expert: 3 * 1024 * 512")
active = dense_read + L * K * per_expert
close(active, 428_655_616, 1e-12, "active parameters: 126,665,728 + 24 * 8 * 1,572,864")
wp = budget.weight_params(cfg)
check((wp.active, wp.dense_read, wp.per_expert) == (428_655_616, 126_665_728, 1_572_864), "budget.weight_params agrees")
total = dense_read + L * N * per_expert
close(total, 1_334_625_280, 1e-12, "total parameters")
print("\n  fp32 bytes one step reads when each layer touches t experts: 4 * (126,665,728 + 24 * t * 1,572,864)")
print("  B    touched   MB read    x dense-equal (1,714.6 MB)    uniform-prediction x")
for B, t in TOUCHED.items():
    mine = moe_stats.bytes_vs_dense(t, cfg, 4)
    uni = moe_stats.bytes_vs_dense(moe_stats.expected_touched_uniform(N, K, B), cfg, 4)
    hand = 4 * (dense_read + L * t * per_expert)
    close(mine["moe_bytes"], hand, 1e-12, f"B={B}: bytes read, by hand")
    print(f"  {B:2d}  {t:7.3f}  {mine['moe_bytes'] / 1e6:9.1f}   x{mine['ratio']:.2f}                      x{uni['ratio']:.2f}")
close(moe_stats.dense_equal_active_bytes(cfg, 4), 1_714_622_464, 1e-12, "dense-equal bytes (fp32): 4 * 428,655,616")
close(moe_stats.bytes_vs_dense(TOUCHED[1], cfg, 4)["ratio"], 1.0, 1e-12, "at B=1 a step reads exactly the active parameters")
close(4 * total / 1e6, 5338.5, 1e-4, "all of it, resident (fp32, MB): the ceiling of the ratio is 3.11x")
close(total / active, 3.1135, 1e-4, "ceiling ratio total / active")
close(moe_stats.bytes_vs_dense(TOUCHED[32], cfg, 4)["ratio"], 3.0297, 1e-3, "B=32 measured ratio (x3.03)")
close(wp.active * 4 / BW * 1e3, 8.035, 1e-3, "roofline time of the B=1 step at the measured bandwidth: 1,714.6 MB / 213.4 GB/s = 8.0 ms")
close(STEP_MS[1] / (wp.active * 4 / BW * 1e3), 7.77, 1e-2, "the measured B=1 step (62.4 ms) is 7.8x its roofline (MEASURED / DERIVED: the gap is not attributed)")

# =====================================================================================================================
hr("Part 3: the imbalance factor cannot exceed N/k (HAND, then MEASURED)")
# A token chooses 8 distinct experts, so any one expert gets at most 1 pair per token: max load <= T. The mean load is T k / N.
close((1) / (K / N), 4.0, 1e-12, "max/mean <= T / (T k / N) = N/k = 32/8 = 4")
check(moe_stats.imbalance_factor([1] * 8 + [0] * 24) == 4.0, "one token: eight experts with 1, twenty-four with 0 -> 4.0 for any router")
check(moe_stats.imbalance_factor([5] * 32) == 1.0, "a perfectly even load -> 1.0")
close(moe_stats.imbalance_factor([8192] + [(8192 * 8 - 8192) / 31] * 31), 4.0, 1e-12,
      "an expert chosen by all 8,192 tokens, the other 57,344 pairs spread evenly: exactly the bound 4.0")
print("\n  MEASURED: layers 1 and 2 hit the bound; in each, one expert was chosen by every one of the 8,192 tokens")
for layer, e in ALWAYS_ON["always_on_layers"].items():
    print(f"    layer {layer}: expert {e}")
check(set(ALWAYS_ON["always_on_layers"]) == {1, 2}, "two layers (of 24) have an always-on expert")
check(all(v <= 4.0 for v in IMBALANCE_DECODE.values()), "no decode imbalance above 4.0")
uni_long = moe_stats.simulate_uniform_routing(N, K, LONG_RUN_TOKENS, trials=300, seed=0)
print(f"  SIMULATED: a perfectly uniform router over 8,192 tokens gives imbalance {uni_long['imbalance']:.4f} (300 trials, seed 0); measured {LONG_RUN_IMBALANCE}")
check(1.03 < uni_long["imbalance"] < 1.05, "uniform router, 8,192 tokens: 1.04 (a skew-free router is nearly even at this size)")
check(LONG_RUN_IMBALANCE > 2 * uni_long["imbalance"], "the real router's skew is more than double what chance gives")

# =====================================================================================================================
hr("Part 4: the prediction from each expert's own popularity (HAND, then COMPUTED)")
# If tokens route independently and expert e is in a token's top-k with probability p_e (sum of p_e = k), then expert e is touched by T
# tokens with probability 1 - (1-p_e)^T, so E[touched] = sum_e [1 - (1-p_e)^T]. Linearity of expectation: exact, no independence between experts needed.
p = [0.9, 0.5, 0.4, 0.2]                                         # N = 4, k = 2 (sums to 2.0)
close(sum(p), 2.0, 1e-12, "four experts, k=2: popularities sum to k")
t2 = sum(1 - (1 - x) ** 2 for x in p)
close(t2, 0.99 + 0.75 + 0.64 + 0.36, 1e-12, "T=2 touched with these popularities: 0.99 + 0.75 + 0.64 + 0.36 = 2.74")
close(4 * (1 - (1 - 0.5) ** 2), 3.0, 1e-12, "the same four experts if all were p=0.5: 3.0")
check(t2 < 3.0, "popularity skew lowers the touched count (a concave function: Jensen)")
print("\n  Granite, MEASURED: touched per layer from the popularities of the held-out text, against the decode measurement and uniform")
print("   B   uniform   popularity   measured")
for B in (2, 4, 8, 16, 32):
    uni = moe_stats.expected_touched_uniform(N, K, B)
    print(f"  {B:2d}   {uni:6.2f}    {POPULARITY_PREDICTION[B]:6.2f}      {TOUCHED[B]:6.2f}")
    check(abs(POPULARITY_PREDICTION[B] - TOUCHED[B]) < 0.4, f"B={B}: the popularity prediction is within 0.4 experts of the measurement")
    check(abs(POPULARITY_PREDICTION[B] - TOUCHED[B]) < abs(uni - TOUCHED[B]), f"B={B}: and closer than uniform is")
counts_json = RUNS / "bench_moe_granite_cpu_fp32_counts.json"
if counts_json.exists():
    data = json.loads(counts_json.read_text())
    loads = [x["load"] for x in data["load"]["layers"]]
    tpl = data["load"]["tokens_per_layer"]
    for B in (2, 4, 8, 16, 32):
        pred = sum(sum(1 - (1 - v / tpl) ** B for v in layer) for layer in loads) / len(loads)
        close(round(pred, 2), POPULARITY_PREDICTION[B], 1e-9, f"B={B}: re-derived from the run's per-expert loads")
    for layer, e in ALWAYS_ON["always_on_layers"].items():
        check(loads[layer][e] == tpl, f"layer {layer}: expert {e} has load {tpl} = every token")
    for B, pt in zip(TOUCHED, data["routing"]["points"]):
        close(round(pt["touched_mean"], 3), TOUCHED[B], 1e-9, f"B={B}: touched pin equals the run")
    close(round(data["load"]["imbalance_mean"], 3), LONG_RUN_IMBALANCE, 1e-9, "long-run imbalance pin equals the run")
else:
    print("  SKIP the re-read of the run JSON (runs/ is git-ignored and absent)")

# =====================================================================================================================
hr("Part 5: expert parallelism at one token, exactly (HAND, then COMPUTED); every line is ESTIMATED arithmetic")
# One token puts 8 distinct experts on G devices of N/G consecutive experts each. Memory-bound, a device's time is its touched experts'
# bytes, so the layer waits for the device with the most: slowdown = E[max_g X_g] / (k/G), with (X_g) multivariate hypergeometric.
def straggler(G: int) -> float:
    per = N // G
    total, acc = math.comb(N, K), 0.0
    for xs in itertools.product(range(min(per, K) + 1), repeat=G):
        if sum(xs) != K:
            continue
        w = 1
        for x in xs:
            w *= math.comb(per, x)
        acc += w / total * max(xs)
    return acc / (K / G)

SIM = {2: 1.24, 4: 1.66, 8: 2.32}                              # the bench's own uniform-router sample at B=1 (MEASURED sampling, +-0.03)
MEAS = {2: 1.25, 4: 1.67, 8: 2.28}                             # measured loads, B=1
for G in (2, 4, 8):
    s = straggler(G)
    print(f"  G={G}: exact slowdown {s:.4f}; the bench's uniform sample {SIM[G]:.2f}; measured loads {MEAS[G]:.2f}")
    check(abs(s - SIM[G]) < 0.05, f"G={G}: the exact value agrees with the sample")
x2 = sum(math.comb(16, x) * math.comb(16, 8 - x) / den * max(x, 8 - x) for x in range(9)) / 4
close(straggler(2), x2, 1e-12, "G=2 by the closed hypergeometric sum")
check(1.0 < straggler(2) < straggler(4) < straggler(8) < 8, "slowdown grows with the number of devices and stays below G")
print("  (the 8-expert, top-2 model of journal 062 had x1.43, x2.29, x4.00 at the same device counts: eight picks spread over the devices more evenly than two do, so every penalty is smaller here)")
check(straggler(2) < 1.43 and straggler(4) < 2.29 and straggler(8) < 4.00, "smaller than 062's at every device count")

# =====================================================================================================================
hr("Part 6: the per-step expert-weight copy (HAND, then MEASURED)")
mat = D * F * 4                                                 # one expert's one matrix, fp32 bytes
close(mat, 2_097_152, 1e-12, "one expert matrix: 1024 * 512 * 4 = 2 MiB")
per_expert_bytes = 3 * mat
close(per_expert_bytes, 6_291_456, 1e-12, "one expert (gate, up, down): 6 MiB")
close(L * N * per_expert_bytes, 4_831_838_208, 1e-12, "stacking every expert of every layer (a prefill forward): 4.5 GiB")
close(L * N * per_expert_bytes / 2 ** 30, 4.5, 1e-12, "= 4.5 GiB")
print("\n  one decode step stacks 3 matrices x touched experts x 24 layers; the copy reads and writes each byte:")
print("   B   copied MB   at the measured 213.4 GB/s (read + write)   measured copy   measured / derived   implied GB/s   share of the step")
for B, t in TOUCHED.items():
    copied = 3 * L * t * mat
    derived_ms = 2 * copied / BW * 1e3
    implied = 2 * copied / (STACK_MS[B] * 1e-3) / 1e9
    share = STACK_MS[B] / STEP_MS_TIMED[B]
    print(f"  {B:2d}  {copied / 1e6:9.1f}   {derived_ms:7.2f} ms                              {STACK_MS[B]:7.2f} ms      x{STACK_MS[B] / derived_ms:4.2f}              {implied:5.0f}          {100 * share:4.1f}%")
    check(STACK_MS[B] >= derived_ms, f"B={B}: the measured copy is not faster than the bandwidth allows")
close(3 * L * TOUCHED[1] * mat, 1_207_959_552, 1e-12, "B=1: 1,207,959,552 bytes stacked per step (= 1.125 GiB), as the bench's derived field")
check(all(0.25 < STACK_MS[B] / STEP_MS_TIMED[B] < 0.32 for B in STACK_MS), "the copy is 26% to 31% of the synchronised step at every batch size")
check(all(0.5 < 2 * 3 * L * TOUCHED[B] * mat / (STACK_MS[B] * 1e-3) / BW < 0.8 for B in STACK_MS),
      "and it runs at 0.54 to 0.75 of the measured copy bandwidth: the copy is close to as fast as this memory allows, so only removing it helps")
bound = 1 / (1 - STACK_MS[1] / STEP_MS_TIMED[1])
close(bound, 1.3486, 1e-3, "an upper bound on the gain from a free copy at B=1: 1 / (1 - 21.102/81.630) = x1.35 (a bound, not measured)")

# =====================================================================================================================
hr("Part 7: the gather path's extra copy (HAND, then MEASURED)")
# P = 8 T pairs. When two pairs share an expert dispatch_gather indexes the stacked weights per pair: three matrices x P rows copied, then
# the batched matmuls read them again. T=1 has no sharing: nothing extra.
print("   T    pairs   extra bytes (copy r+w, then bmm read)   derived ms   measured gather - batched   measured / derived")
for T, (bat, gat) in MICRO.items():
    P = K * T
    if T == 1:
        print(f"  {T:3d}  {P:5d}   no sharing: nothing extra (both stack the same 8 experts)           layer: batched {bat:.3f} ms, gather {gat:.3f} ms (x{gat / bat:.2f})")
        continue
    extra = 3 * P * mat * 3                                    # copy reads + writes (2 P-matrices-worth) and the bmm reads (1)
    derived_ms = extra / BW * 1e3
    print(f"  {T:3d}  {P:5d}   {extra / 1e6:10.1f} MB                               {derived_ms:8.2f}     {gat - bat:9.2f} ms               x{(gat - bat) / derived_ms:4.2f}")
    check((gat - bat) > derived_ms * 0.9, f"T={T}: the measured extra is at least what the bytes explain")
close(3 * 16 * mat * 3 / BW * 1e3, 1.415, 1e-3, "T=2: 16 pairs x 3 matrices x 2 MiB x 3 passes = 302 MB, 1.415 ms (measured extra 1.69)")
print("\n  at T >= 8 the measured extra is 2.8x to 3.0x what the bytes explain; I did not isolate the rest (the one-row bmm shapes, the index gather on MPS) and call it unexplained")
saved_layer = (MICRO[1][0] - MICRO[1][1]) * L
saved_engine = 1e3 / GATHER_ENGINE_TOK_S[1][0] - 1e3 / GATHER_ENGINE_TOK_S[1][1]
print(f"  one-token saving: the layer measurement x 24 predicts {saved_layer:.1f} ms; the engine's decode rate (11.8 -> 14.5 tok/s) gives {saved_engine:.1f} ms")
check(abs(saved_layer - saved_engine) / saved_engine < 0.10, "the two agree within 10% (journal 062 had 6.3 predicted vs 6.4 for the 300M model)")
close(GATHER_ENGINE_TOK_S[1][1] / GATHER_ENGINE_TOK_S[1][0], 1.2288, 1e-3, "engine, B=1: x1.23 (median of three runs per side; the pins above are medians)")
check(all(v[1] < v[0] for k_, v in GATHER_ENGINE_TOK_S.items() if k_ >= 2), "from B=2 the gather path is slower in the engine at every batch size")

print("\nAll checks passed.")
