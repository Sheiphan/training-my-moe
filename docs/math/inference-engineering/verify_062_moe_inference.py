"""Reproduces every number in `062-moe-inference.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_062_moe_inference.py

  HAND      the distinct experts a batch touches (enumerated on four experts, then the closed form); the bytes a decode step reads and the
            ratio to a dense model of equal active parameters; the imbalance factor, and why a perfectly uniform router is uneven at a small
            batch; the expert-parallel arithmetic (volume, latency, the straggler) on one case worked by hand and on every one-token case;
            what the gather path copies.
  COMPUTED  the real `moe_stats`, `ep_model`, `dispatch_batched` / `dispatch_gather` and a tiny real model's router, asserted against each hand
            number, including: the uniform prediction and its spread are exact against enumeration; the gather path equals the grid path.
  MEASURED  2026-11-26, one laptop (MPS, torch 2.13.0), `scripts/bench_moe.py` on our 300M checkpoint (step 1,231). Embedded below as
            labelled inputs; every ratio, prediction and total is recomputed here. The expert-parallel figures are ESTIMATED: arithmetic on
            these measured loads and on assumed link numbers; no multi-device run exists.

Part B is Qwen3-1.7B, a *dense* model: it has no experts, so its role is the comparator (it reads every weight every step).
"""
from __future__ import annotations

import dataclasses
import itertools
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from configs.presets import SCALE_300M  # noqa: E402
from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.infer import budget, ep_model, moe_stats  # noqa: E402
from qwenmoe.model.moe import dispatch_batched, dispatch_gather, score_and_select  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


cfg = dataclasses.replace(SCALE_300M, vocab_size=4097)          # the checkpoint's vocabulary (verify_061 shows the bytes agree with 4,097)
N, K, L, D, DFF = cfg.n_routed_experts, cfg.top_k, cfg.n_layers, cfg.d_model, cfg.d_ff
assert (N, K, L, D, DFF) == (8, 2, 10, 768, 1536)

# =========================================================================================================
hr("Part 1 -- How many experts does a batch touch? (HAND, then COMPUTED)")
# =========================================================================================================
# "MoE is cheap at inference" is a statement about FLOPs: a token runs through k of N experts. A decode step must have the weights of every expert
# that ANY token in the batch chose. Take the smallest case by hand: N = 4 experts, k = 2, a batch of T = 2 tokens, every token picking one of the
# C(4,2) = 6 pairs of experts uniformly. There are 6 x 6 = 36 equally likely outcomes:
#   same pair for both tokens        6 outcomes  -> 2 distinct experts
#   the pairs share exactly one      24 outcomes -> 3 distinct experts   (each pair shares one expert with 4 of the other 5 pairs: 6 x 4)
#   disjoint pairs                   6 outcomes  -> 4 distinct experts   (each pair is disjoint from exactly 1 other)
subsets = list(itertools.combinations(range(4), 2))
touched = [len(set(a) | set(b)) for a, b in itertools.product(subsets, repeat=2)]
dist = {n: touched.count(n) for n in sorted(set(touched))}
assert dist == {2: 6, 3: 24, 4: 6} and len(touched) == 36
mean = sum(touched) / 36
var = sum((t - mean) ** 2 for t in touched) / 36
print(f"  4 experts, k = 2, T = 2: outcomes {dist}; mean = (6*2 + 24*3 + 6*4) / 36 = {mean}; variance = (6*4 + 24*9 + 6*16) / 36 - {mean}^2 = {var:.4f}, sd {math.sqrt(var):.4f}")
assert mean == 3.0 and abs(var - 1 / 3) < 1e-12
# The closed form, by linearity of expectation: expert e is missed by one token with probability 1 - k/N (the token's pair avoids it), by all T tokens
# with (1 - k/N)^T, so  E[touched] = N (1 - (1 - k/N)^T).   Here 4 (1 - (1/2)^2) = 3.
assert moe_stats.expected_touched_uniform(4, 2, 2) == 3.0
assert abs(moe_stats.binomial_sd_of_touched(4, 2, 2) - math.sqrt(1 / 3)) < 1e-12
print("  closed form: 4 (1 - (1 - 2/4)^2) = 3.0, and the spread formula gives sd 0.5774: both equal the enumeration (COMPUTED: moe_stats)")

print("\n  our model (N = 8, k = 2): distinct experts per layer if routing were uniform, E = 8 (1 - (3/4)^T), and its standard deviation")
UNI = {}
for T in (1, 2, 4, 8, 16, 32, 64):
    UNI[T] = (moe_stats.expected_touched_uniform(N, K, T), moe_stats.binomial_sd_of_touched(N, K, T))
    print(f"      T = {T:3d}: {UNI[T][0]:6.3f}  (sd {UNI[T][1]:.3f})")
assert UNI[1] == (2.0, 0.0) and abs(UNI[2][0] - 3.5) < 1e-12 and abs(UNI[8][0] - 8 * (1 - 0.75 ** 8)) < 1e-12 and UNI[64][0] > 7.9999
print("      one token touches exactly k = 2; eight tokens touch about 7.2 of 8; by 32 tokens a layer reads (almost) every expert")

# =========================================================================================================
hr("Part 2 -- Bytes a decode step reads, against a dense model of equal active parameters (HAND, then COMPUTED)")
# =========================================================================================================
per_expert = 3 * D * DFF                                                  # SwiGLU expert: gate, up, down
assert per_expert == 3_538_944 == budget.params_per_routed_expert(cfg)
print(f"  one routed expert: 3 x {D} x {DFF} = {per_expert:,} weights = {per_expert * 4 / 1e6:.2f} MB in fp32")
wp = budget.weight_params(cfg)
dense_equal = wp.active * 4
print(f"  weights every token passes through (attention, shared expert, norms, head): {wp.dense_read:,}; active parameters (that + top-{K} routed experts per layer): {wp.active:,}")
assert wp.active == wp.dense_read + L * K * per_expert
print(f"  a DENSE model with {wp.active:,} parameters reads all of them every step: {dense_equal / 1e6:.1f} MB (fp32)")
print("  our MoE reads dense_read + L x touched x per_expert:")
RATIO = {}
for T in (1, 2, 4, 8, 16, 32, 64):
    t = UNI[T][0]
    r = moe_stats.bytes_vs_dense(t, cfg, 4)
    RATIO[T] = r
    print(f"      T = {T:3d}: {t:6.3f} experts/layer -> {r['moe_bytes'] / 1e6:8.1f} MB = x{r['ratio']:.3f} the dense-equal bytes")
assert abs(RATIO[1]["ratio"] - 1.0) < 1e-12                               # one token: exactly what a dense model with the same active parameters reads
total_ratio = moe_stats.bytes_vs_dense(N, cfg, 4)["ratio"]
assert abs(total_ratio - (wp.dense_read + L * N * per_expert) / wp.active) < 1e-12
print(f"  every expert touched: {moe_stats.bytes_vs_dense(N, cfg, 4)['moe_bytes'] / 1e6:.1f} MB = x{total_ratio:.3f}: the ceiling is the whole model, total / active")
print("  FLOPs per token do not move with the batch (a token runs through k experts however many others there are); bytes per step do, up to x2.70")


# =========================================================================================================
hr("Part 3 -- The imbalance factor, and why a perfect router is uneven at a small batch (HAND, then COMPUTED)")
# =========================================================================================================
# imbalance = max(load) / mean(load), the mean over ALL N experts, those with no tokens included. 1.0 is perfectly even, N is "one expert got everything".
# One token (T = 1) sends one pair to each of k experts: loads [1, 1, 0, ..., 0]: max 1, mean k/N, so the factor is exactly N/k -- for ANY router.
print(f"  T = 1: loads are k ones and N - k zeros: max 1 / mean {K}/{N} = {N / K} for every router, perfect or not")
assert moe_stats.imbalance_factor([1, 1] + [0] * 6) == N / K == 4.0
# T = 2 on four experts (the 36 outcomes of Part 1): the factor is max load / 1 (mean = 4 pairs / 4 experts = 1)
imb = []
for a, b in itertools.product(subsets, repeat=2):
    loads = [0] * 4
    for e in a + b:
        loads[e] += 1
    imb.append(moe_stats.imbalance_factor(loads))
assert sorted(set(imb)) == [1.0, 2.0]                                     # same pair: loads (2,2,0,0): 2.0; sharing one: (2,1,1,0): 2.0; disjoint: (1,1,1,1): 1.0
print(f"  N = 4, k = 2, T = 2: same pair -> loads (2,2,0,0) 2.0 (6 outcomes); share one expert -> (2,1,1,0) 2.0 (24); disjoint -> (1,1,1,1) 1.0 (6). "
      f"Mean = (30 * 2 + 6 * 1) / 36 = {sum(imb) / 36:.4f}")
assert abs(sum(imb) / 36 - (30 * 2 + 6 * 1) / 36) < 1e-12              # 6 same-pair + 24 sharing-one = 30 outcomes at 2.0, and 6 disjoint at 1.0
assert sum(1 for x in imb if x == 2.0) == 30 and sum(1 for x in imb if x == 1.0) == 6
sim = moe_stats.simulate_uniform_routing(4, 2, 2, trials=40_000, seed=1)
assert abs(sim["imbalance"] - sum(imb) / 36) < 0.02
print(f"  COMPUTED: a seeded Monte Carlo of the same uniform router gives {sim['imbalance']:.4f} (40,000 trials)")
print("\n  our N = 8, k = 2: the imbalance a UNIFORM router shows by chance (Monte Carlo, 20,000 batches, seed 0), and what a long batch gives")
SIM = {}
for T in (1, 2, 4, 8, 16, 32, 64):
    SIM[T] = moe_stats.simulate_uniform_routing(N, K, T, trials=20_000, seed=0)
    print(f"      T = {T:3d}: imbalance {SIM[T]['imbalance']:.3f}")
assert SIM[1]["imbalance"] == 4.0 and SIM[8]["imbalance"] > 1.9 and SIM[64]["imbalance"] < 1.4
big = moe_stats.simulate_uniform_routing(N, K, 8192, trials=50, seed=0)
print(f"      T = 8192 tokens: {big['imbalance']:.3f}  (a router with no skew at all)")
assert big["imbalance"] < 1.06
print("      So a measured factor of 2 at a batch of 8 is mostly sample size (a uniform router gives about 2.0 there); skew has to be read against these numbers")

# =========================================================================================================
hr("Part 4 -- Expert parallelism: volume, latency and the straggler (HAND, then COMPUTED; every output ESTIMATED)")
# =========================================================================================================
# G devices hold N/G experts each. Attention is data-parallel, so each device holds some tokens. A pair (token, expert) whose expert is on another device
# must be SENT there (dispatch) and its result SENT BACK (combine): d_model x dtype bytes each way. If experts are on random devices, (G - 1)/G of the
# pairs cross a link: total bytes per direction = P (G - 1)/G x d x b, and each device sends 1/G of that.
# The expert FFN of a device takes max(compute, weight read): its pairs x FLOPs / peak, or its touched experts x bytes / memory bandwidth. A layer waits for the
# SLOWEST device, so its time is the maximum over devices; the cost of imbalance is that maximum over the maximum of the same work spread evenly.
KW = dict(top_k=2, d_model=1000, dtype_bytes=2, link_bandwidth=1e6, flops_per_pair=1e6, bytes_per_expert=1e6, mem_bandwidth=1e9, peak_flops=1e9, link_latency=0.001)
e = ep_model.estimate_layer([6, 2, 0, 0, 0, 0, 0, 0], n_devices=2, **KW)
print("  A case by hand: 8 experts on 2 devices, the step's 8 pairs all on experts 0 and 1 (loads 6 and 2):")
print("      device loads [8, 0]; imbalance 8 / mean 4 = 2.0; touched [2, 0]")
print("      dispatch per device: 8 pairs x 1/2 remote x 2000 bytes / 2 devices = 4000 bytes; 4000 / 1e6 = 4 ms, + 1 ms latency = 5 ms; two directions: 10 ms")
print("      device 0's expert time: max(8 pairs x 1e6 / 1e9 = 8 ms, 2 experts x 1e6 / 1e9 = 2 ms) = 8 ms; device 1: 0; the layer waits for 8 ms")
print("      the same 8 pairs spread evenly: 4 per device and 1 touched expert: max(4 ms, 1 ms) = 4 ms.  Straggler slowdown 8 / 4 = 2.0; layer time 10 + 8 = 18 ms")
assert e.label == "estimated" and e.device_load == [8, 0] and e.load_imbalance == 2.0 and e.bytes_per_direction_per_device == 4000
assert abs(e.t_comm - 0.010) < 1e-12 and abs(e.t_expert - 0.008) < 1e-12 and abs(e.t_expert_balanced - 0.004) < 1e-12
assert abs(e.straggler_slowdown - 2.0) < 1e-12 and abs(e.t_layer - 0.018) < 1e-12
print("  COMPUTED: ep_model.estimate_layer gives every one of those numbers")

# One token (T = 1) in the weight-bandwidth regime of a decode step. Its two experts are on one device with probability P_same, else on two. If both are
# on one device that device reads 2 experts while an even spread would have each device read k/G = 2/G: slowdown G; if on two devices each reads 1: slowdown G/2.
#   expected slowdown = P_same G + (1 - P_same) G/2 = (G/2) (1 + P_same),   P_same = G x C(N/G, 2) / C(N, 2)
print("\n  T = 1 on our 8 experts, bandwidth-bound (a decode step): enumerate all C(8,2) = 28 expert pairs through the real model")
BW, PEAK = 213_410_960_844.0297, 6_806_674_391_834.224                      # MEASURED: runs/hardware/mps_float32.json
flops_per_pair, bytes_per_expert = 6 * D * DFF, per_expert * 4
kw = dict(top_k=K, d_model=D, dtype_bytes=4, link_bandwidth=50e9, flops_per_pair=flops_per_pair, bytes_per_expert=bytes_per_expert, mem_bandwidth=BW, peak_flops=PEAK, link_latency=10e-6)
T1 = {}
for G in (2, 4, 8):
    sl = []
    for pair in itertools.combinations(range(N), 2):
        loads = [0] * N
        for x in pair:
            loads[x] += 1
        sl.append(ep_model.estimate_layer(loads, n_devices=G, **kw).straggler_slowdown)
    p_same = G * math.comb(N // G, 2) / math.comb(N, 2)
    T1[G] = statistics.mean(sl)
    formula = (G / 2) * (1 + p_same)
    print(f"      G = {G}: P(both experts on one device) = {G} x C({N // G},2) / C(8,2) = {p_same:.4f}; expected slowdown (G/2)(1 + P) = {formula:.4f}; enumerated through ep_model: {T1[G]:.4f}")
    assert abs(T1[G] - formula) < 1e-9
assert abs(T1[2] - 20 / 14) < 1e-9 and abs(T1[4] - 16 / 7) < 1e-9 and T1[8] == 4.0

print("\n  what the all-to-all costs at decode: the payload is tiny, so latency, not bandwidth, sets it")
for T, G in ((8, 8), (64, 8), (8, 2)):
    P = T * K
    per_dev = ep_model.all_to_all_bytes_per_direction(P, D, 4, G) / G
    print(f"      T = {T:3d}, G = {G}: {P} pairs -> {per_dev:8.0f} bytes per device per direction -> {per_dev / 50e9 * 1e6:6.3f} us at 50 GB/s (against the ASSUMED 10 us latency per direction)")
crossover = 50e9 * 10e-6 / (ep_model.all_to_all_bytes_per_direction(1, D, 4, 8) / 8)
print(f"      the bandwidth term only equals the latency term at {crossover:.0f} pairs ({crossover / K:.0f} tokens) for G = 8 at 50 GB/s")
assert 1400 < crossover < 1600

# =========================================================================================================
hr("Part 5 -- The gather path: what it copies (HAND arithmetic, ESTIMATED; then COMPUTED equality)")
# =========================================================================================================
# dispatch_batched sorts the P = T x k pairs, builds a padded (K, G) grid and runs three batched matmuls over the K distinct experts. dispatch_gather
# makes each PAIR a row of a batched matmul: its token against its expert. The K distinct experts' weights are stacked once; if some pair shares an
# expert the stack is indexed per pair, which COPIES P - K experts' weights (3 matrices each). If all pairs are distinct (always true for T = 1) nothing is
# copied. The extra bytes per layer are about (P - K) x 14.16 MB, written and read once more.
print("  per layer, fp32: pairs P = 2T, distinct experts K (uniform routing), copies P - K experts x 14.16 MB")
for T in (1, 2, 4, 8, 16):
    P, Kd = T * K, UNI[T][0] if T in UNI else moe_stats.expected_touched_uniform(N, K, T)
    print(f"      T = {T:3d}: P = {P:2d}, K = {Kd:5.2f}, copied {max(P - Kd, 0):6.2f} experts = {max(P - Kd, 0) * per_expert * 4 / 1e6:7.1f} MB extra")
assert 1 * K == UNI[1][0]                                                  # T = 1: P = 2 pairs and K = 2 distinct experts: no copy at all
# equality with the grid path on a tiny real model, T = 1 exactly and larger T to float tolerance
torch.manual_seed(0)
tiny = QwenMoEModel(ModelConfig(vocab_size=40, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=48, n_routed_experts=4, n_shared_experts=1, top_k=2, max_seq_len=32, init_std=0.6)).eval()
moe = tiny.blocks[0].moe
worst = 0.0
for T in (1, 2, 3, 5, 9, 17):
    x = torch.randn(T, 32)
    idx, w, _ = score_and_select(moe.router(x), moe.balancer, moe.top_k, moe.router_scoring)
    with torch.no_grad():
        diff = float((dispatch_batched(x, idx, w, moe.routed_experts, moe.activation) - dispatch_gather(x, idx, w, moe.routed_experts, moe.activation)).abs().max())
    worst = max(worst, diff)
    if T == 1:
        assert diff == 0.0
assert worst < 1e-5
print(f"  COMPUTED: on a tiny real MoE layer the two paths differ by exactly 0 at T = 1 and by at most {worst:.1e} up to T = 17 (different matmul shapes, different float rounding)")


# =========================================================================================================
hr("Part 6 -- Measured on our 300M checkpoint (MEASURED inputs; everything else recomputed; the EP figures ESTIMATED)")
# =========================================================================================================
# 2026-11-26, one laptop (MPS, torch 2.13.0, fp32), `scripts/bench_moe.py`. The checkpoint is step 1,231 of a planned 610,351 (5.0M tokens): its router is barely
# trained. Decode: B requests of 32 prompt tokens (cut from held-out text), 48 new greedy tokens each, three repetitions, only the forwards that saw exactly B tokens
# (decode steps; prefills carry 32 B). Long run: 32 windows x 256 held-out tokens teacher-forced.
# ---- generated from runs/infer_bench/moe/*.json by a script, not typed ----
ROUTING = [{'B': 1, 'forwards': 1410, 'touched_mean': 2.0, 'touched_uniform_exact': 2.0, 'touched_sd_uniform': 0.0, 'imbalance_mean': 4.0, 'imbalance_uniform_sim': 4.0},
 {'B': 2,
  'forwards': 1410,
  'touched_mean': 3.4205673758865247,
  'touched_uniform_exact': 3.5,
  'touched_sd_uniform': 0.5669467095138394,
  'imbalance_mean': 2.991489361702128,
  'imbalance_uniform_sim': 2.935800075531006},
 {'B': 4,
  'forwards': 1410,
  'touched_mean': 5.29645390070922,
  'touched_uniform_exact': 5.46875,
  'touched_sd_uniform': 0.8581138871565376,
  'imbalance_mean': 2.521276595744681,
  'imbalance_uniform_sim': 2.408250093460083},
 {'B': 8,
  'forwards': 1410,
  'touched_mean': 6.924822695035461,
  'touched_uniform_exact': 7.1990966796875,
  'touched_sd_uniform': 0.7344002189940823,
  'imbalance_mean': 2.1602836879432625,
  'imbalance_uniform_sim': 1.9808000326156616},
 {'B': 16,
  'forwards': 1410,
  'touched_mean': 7.825531914893617,
  'touched_uniform_exact': 7.919819233939052,
  'touched_sd_uniform': 0.27627674889205694,
  'imbalance_mean': 1.8710992907801418,
  'imbalance_uniform_sim': 1.6880749464035034},
 {'B': 32,
  'forwards': 1410,
  'touched_mean': 7.977304964539007,
  'touched_uniform_exact': 7.999196380594235,
  'touched_sd_uniform': 0.028338881285247454,
  'imbalance_mean': 1.7447695035460993,
  'imbalance_uniform_sim': 1.4828437566757202},
 {'B': 64,
  'forwards': 1410,
  'touched_mean': 8.0,
  'touched_uniform_exact': 7.999999919274481,
  'touched_sd_uniform': 0.0002841223533660284,
  'imbalance_mean': 1.6465868794326242,
  'imbalance_uniform_sim': 1.338296890258789}]
LOAD_LAYERS = [[2233, 1702, 2182, 2448, 1808, 2083, 2490, 1438],
 [2578, 2902, 1734, 1807, 2112, 1650, 1458, 2143],
 [2612, 3413, 1560, 1549, 1484, 2004, 1979, 1783],
 [1912, 1781, 2923, 1879, 2160, 1764, 1702, 2263],
 [1814, 1749, 2640, 2288, 1718, 2383, 2096, 1696],
 [2128, 1667, 1808, 2514, 2425, 1743, 2197, 1902],
 [2189, 1652, 2007, 2009, 2476, 1829, 2033, 2189],
 [2064, 1311, 2051, 2206, 1864, 1896, 2463, 2529],
 [2152, 2812, 1864, 1943, 1999, 2200, 1542, 1872],
 [2184, 1264, 2280, 2276, 1402, 2679, 1752, 2547]]
LOAD_SUMMARY = {'tokens_per_layer': 8192, 'imbalance_mean': 1.33681640625, 'per_forward_imbalance_mean': 1.398681640625}
MICRO = [{'T': 1, 'batched_ms': 1.8566249927971512, 'gather_ms': 1.2275829503778368, 'distinct_experts': 2, 'max_abs_diff': 0.0},
 {'T': 2, 'batched_ms': 2.0864579710178077, 'gather_ms': 2.8154374740552157, 'distinct_experts': 3, 'max_abs_diff': 0.0},
 {'T': 3, 'batched_ms': 2.1841459965799004, 'gather_ms': 3.6184584896545857, 'distinct_experts': 3, 'max_abs_diff': 0.0},
 {'T': 4, 'batched_ms': 2.3409585119225085, 'gather_ms': 4.5078329858370125, 'distinct_experts': 4, 'max_abs_diff': 0.0},
 {'T': 5, 'batched_ms': 2.7052084915339947, 'gather_ms': 6.141354475403205, 'distinct_experts': 6, 'max_abs_diff': 0.0},
 {'T': 6, 'batched_ms': 2.673375012818724, 'gather_ms': 6.297291460214183, 'distinct_experts': 6, 'max_abs_diff': 0.0},
 {'T': 8, 'batched_ms': 2.880249492591247, 'gather_ms': 10.818583512445912, 'distinct_experts': 7, 'max_abs_diff': 0.0},
 {'T': 12, 'batched_ms': 3.2868125126697123, 'gather_ms': 17.275208985665813, 'distinct_experts': 7, 'max_abs_diff': 0.0},
 {'T': 16, 'batched_ms': 3.5764579952228814, 'gather_ms': 20.907583500957116, 'distinct_experts': 8, 'max_abs_diff': 0.0},
 {'T': 32, 'batched_ms': 4.137687472393736, 'gather_ms': 40.59604197391309, 'distinct_experts': 8, 'max_abs_diff': 1.4901161193847656e-07},
 {'T': 64, 'batched_ms': 3.441500011831522, 'gather_ms': 82.24929150310345, 'distinct_experts': 8, 'max_abs_diff': 3.8743019104003906e-07},
 {'T': 128, 'batched_ms': 3.4760624985210598, 'gather_ms': 162.46714600129053, 'distinct_experts': 8, 'max_abs_diff': 4.76837158203125e-07}]
GATHER_A = {1: {'off': [30.331649886874796, 30.03570657032116, 31.16463050149634], 'on': [38.36079692049024, 38.15291584551625, 31.525694423066835], 'identical': 1},
 2: {'off': [28.685242055290626, 29.12918228123001, 55.03353244223401], 'on': [22.623357389376373, 38.49624976027021, 38.99565107312568], 'identical': 2},
 4: {'off': [76.99001920614135, 76.22447994617595, 83.40341216028195], 'on': [40.38873042724776, 27.08991211838372, 51.901361262441924], 'identical': 4},
 8: {'off': [140.0870809207871, 137.55962309140176, 142.45974054578193], 'on': [59.36167175828947, 60.010623112251785, 58.1755572826692], 'identical': 8},
 16: {'off': [248.74331403144657, 273.10304126728306, 263.5963805219482], 'on': [62.074232375815825, 67.76185257917518, 60.53732167263621], 'identical': 16}}
GATHER_B = {1: {'off': [31.57652340363187, 30.73006965328775, 31.048724308339683, 30.510931571360256, 30.949191065246296],
     'on': [37.85900604540363, 38.45436635326253, 38.55585101100073, 38.88203940617635, 38.61007562244896],
     'identical': 1},
 2: {'off': [52.40772496354293, 56.52091675287782, 57.188341349747304, 55.627698227370516, 54.41215260828044],
     'on': [55.508060475648065, 54.21785582533879, 54.03517225651233, 53.09509826383149, 53.95129520349942],
     'identical': 2},
 3: {'off': [78.21777384264821, 78.29412279474221, 78.71559942921989, 78.35587151884216, 79.19414622574759],
     'on': [49.45165363801315, 49.256588694826, 49.34102250793197, 48.930059105260625, 44.80275345260523],
     'identical': 3},
 4: {'off': [90.43782752143079, 89.9837945066502, 90.70194677621964, 89.72159386890837, 90.06050012275365],
     'on': [50.238751624112396, 50.66961432994958, 50.77815211486438, 50.21406031299152, 49.39950798732504],
     'identical': 4}}
EP_ROWS_LINK50 = [{'G': 2,
  'B': 1,
  'link_gb_s': 50.0,
  'straggler_measured': 1.476595744680851,
  'straggler_uniform_router': 1.426241134751773,
  'device_imbalance_measured': 1.476595744680851,
  't_comm_us': 20.061439999999997,
  't_expert_us': 97.94416613648865,
  't_expert_balanced_us': 66.33106352182949,
  'comm_share': 0.18414573068608053},
 {'G': 2,
  'B': 2,
  'link_gb_s': 50.0,
  'straggler_measured': 1.3300236406619386,
  'straggler_uniform_router': 1.33628841607565,
  'device_imbalance_measured': 1.3290780141843972,
  't_comm_us': 20.12288,
  't_expert_us': 149.6918043450081,
  't_expert_balanced_us': 113.44493594531335,
  'comm_share': 0.12515241018130382},
 {'G': 2,
  'B': 4,
  'link_gb_s': 50.0,
  'straggler_measured': 1.2017223910840933,
  'straggler_uniform_router': 1.197612293144208,
  'device_imbalance_measured': 1.2386524822695035,
  't_comm_us': 20.24576,
  't_expert_us': 209.7190646668907,
  't_expert_balanced_us': 175.6597100641924,
  'comm_share': 0.09119731904348222},
 {'G': 2,
  'B': 8,
  'link_gb_s': 50.0,
  'straggler_measured': 1.1099898682877405,
  'straggler_uniform_router': 1.0920499831138128,
  'device_imbalance_measured': 1.1868794326241134,
  't_comm_us': 20.49152,
  't_expert_us': 253.2811673769716,
  't_expert_balanced_us': 229.66542703090184,
  'comm_share': 0.07564204777460724},
 {'G': 2,
  'B': 16,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0235055724417426,
  'straggler_uniform_router': 1.0119554204660588,
  'device_imbalance_measured': 1.125354609929078,
  't_comm_us': 20.98304,
  't_expert_us': 264.9479076276196,
  't_expert_balanced_us': 259.53792726945625,
  'comm_share': 0.07341391323253442},
 {'G': 2,
  'B': 32,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0028368794326241,
  'straggler_uniform_router': 1.0,
  'device_imbalance_measured': 1.103058510638298,
  't_comm_us': 21.966079999999998,
  't_expert_us': 265.2301674723934,
  't_expert_balanced_us': 264.57156116792135,
  'comm_share': 0.07649207357136066},
 {'G': 2,
  'B': 64,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0,
  'straggler_uniform_router': 1.0,
  'device_imbalance_measured': 1.076739804964539,
  't_comm_us': 23.93216,
  't_expert_us': 265.32425408731797,
  't_expert_balanced_us': 265.32425408731797,
  'comm_share': 0.08273683429116833},
 {'G': 4,
  'B': 1,
  'link_gb_s': 50.0,
  'straggler_measured': 2.307801418439716,
  'straggler_uniform_router': 2.2879432624113476,
  'device_imbalance_measured': 2.307801418439716,
  't_comm_us': 20.04608,
  't_expert_us': 76.53946124114651,
  't_expert_balanced_us': 33.165531760914746,
  'comm_share': 0.216562136052404},
 {'G': 4,
  'B': 2,
  'link_gb_s': 50.0,
  'straggler_measured': 1.864775413711584,
  'straggler_uniform_router': 1.8404255319148937,
  'device_imbalance_measured': 2.021276595744681,
  't_comm_us': 20.092159999999996,
  't_expert_us': 104.38909925882244,
  't_expert_balanced_us': 56.72246797265667,
  'comm_share': 0.17456291400094612},
 {'G': 4,
  'B': 4,
  'link_gb_s': 50.0,
  'straggler_measured': 1.5150084430935495,
  'straggler_uniform_router': 1.4730158730158731,
  'device_imbalance_measured': 1.7351063829787234,
  't_comm_us': 20.184319999999996,
  't_expert_us': 129.745441980997,
  't_expert_balanced_us': 87.8298550320962,
  'comm_share': 0.1365081917364242},
 {'G': 4,
  'B': 8,
  'link_gb_s': 50.0,
  'straggler_measured': 1.1727321850726105,
  'straggler_uniform_router': 1.1269030732860519,
  'device_imbalance_measured': 1.5484042553191488,
  't_comm_us': 20.36864,
  't_expert_us': 132.6150837361967,
  't_expert_balanced_us': 114.83271351545092,
  'comm_share': 0.13317382137674577},
 {'G': 4,
  'B': 16,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0253968253968253,
  'straggler_uniform_router': 1.0132387706855792,
  'device_imbalance_measured': 1.396808510638298,
  't_comm_us': 20.73728,
  't_expert_us': 132.66212704365898,
  't_expert_balanced_us': 129.76896363472812,
  'comm_share': 0.13518487717555494},
 {'G': 4,
  'B': 32,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0033096926713947,
  'straggler_uniform_router': 1.0001013171225936,
  'device_imbalance_measured': 1.3282801418439716,
  't_comm_us': 21.474559999999997,
  't_expert_us': 132.66212704365898,
  't_expert_balanced_us': 132.28578058396067,
  'comm_share': 0.13932153604623254},
 {'G': 4,
  'B': 64,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0,
  'straggler_uniform_router': 1.0,
  'device_imbalance_measured': 1.280895390070922,
  't_comm_us': 22.949119999999997,
  't_expert_us': 132.66212704365898,
  't_expert_balanced_us': 132.66212704365898,
  'comm_share': 0.1474772578203251},
 {'G': 8,
  'B': 1,
  'link_gb_s': 50.0,
  'straggler_measured': 4.0,
  'straggler_uniform_router': 4.0,
  'device_imbalance_measured': 4.0,
  't_comm_us': 20.02688,
  't_expert_us': 66.33106352182949,
  't_expert_balanced_us': 16.582765880457373,
  'comm_share': 0.23190547601376846},
 {'G': 8,
  'B': 2,
  'link_gb_s': 50.0,
  'straggler_measured': 2.442080378250591,
  'straggler_uniform_router': 2.356028368794326,
  'device_imbalance_measured': 2.991489361702128,
  't_comm_us': 20.053759999999997,
  't_expert_us': 66.33106352182949,
  't_expert_balanced_us': 28.361233986328337,
  'comm_share': 0.2321444807366239},
 {'G': 8,
  'B': 4,
  'link_gb_s': 50.0,
  'straggler_measured': 1.5660722728807834,
  'straggler_uniform_router': 1.4828503883823032,
  'device_imbalance_measured': 2.521276595744681,
  't_comm_us': 20.107519999999997,
  't_expert_us': 66.33106352182949,
  't_expert_balanced_us': 43.9149275160481,
  'comm_share': 0.2326220442393295},
 {'G': 8,
  'B': 8,
  'link_gb_s': 50.0,
  'straggler_measured': 1.1734414049307667,
  'straggler_uniform_router': 1.121418439716312,
  'device_imbalance_measured': 2.1602836879432625,
  't_comm_us': 20.21504,
  't_expert_us': 66.33106352182949,
  't_expert_balanced_us': 57.41635675772546,
  'comm_share': 0.2335753913508211},
 {'G': 8,
  'B': 16,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0253968253968253,
  'straggler_uniform_router': 1.0120229652144546,
  'device_imbalance_measured': 1.8710992907801418,
  't_comm_us': 20.430079999999997,
  't_expert_us': 66.33106352182949,
  't_expert_balanced_us': 64.88448181736406,
  'comm_share': 0.2354749968787548},
 {'G': 8,
  'B': 32,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0033096926713947,
  'straggler_uniform_router': 1.0,
  'device_imbalance_measured': 1.7447695035460993,
  't_comm_us': 20.860159999999997,
  't_expert_us': 66.33106352182949,
  't_expert_balanced_us': 66.14289029198034,
  'comm_share': 0.2392460979146299},
 {'G': 8,
  'B': 64,
  'link_gb_s': 50.0,
  'straggler_measured': 1.0,
  'straggler_uniform_router': 1.0,
  'device_imbalance_measured': 1.6465868794326242,
  't_comm_us': 21.720319999999997,
  't_expert_us': 66.33106352182949,
  't_expert_balanced_us': 66.33106352182949,
  'comm_share': 0.24667778212269825}]
EP_LINK_SENSITIVITY = {(2, 1, 50.0): 20.061439999999997,
 (2, 1, 400.0): 20.007679999999997,
 (2, 32, 50.0): 21.966079999999998,
 (2, 32, 400.0): 20.24576,
 (4, 1, 50.0): 20.04608,
 (4, 1, 400.0): 20.00576,
 (4, 32, 50.0): 21.474559999999997,
 (4, 32, 400.0): 20.184319999999996,
 (8, 1, 50.0): 20.02688,
 (8, 1, 400.0): 20.00336,
 (8, 32, 50.0): 20.860159999999997,
 (8, 32, 400.0): 20.107519999999997}


print("\n  (a) distinct experts touched per layer per decode step (1,410 layer-forwards behind each row)")
shares = [[x / sum(layer) for x in layer] for layer in LOAD_LAYERS]                    # each expert's share of the pairs, per layer, from the long-run text
nonuniform = lambda T: statistics.mean(sum(1 - (1 - K * s) ** T for s in layer) for layer in shares)       # P(expert e in a token's set) = k x share_e
print("      B   measured   uniform(sd)      shortfall   with the measured popularity")
for r in ROUTING:
    B = r["B"]
    uni, sd = UNI[B]
    assert abs(r["touched_uniform_exact"] - uni) < 1e-12 and abs(r["touched_sd_uniform"] - sd) < 1e-9
    nu = nonuniform(B)
    print(f"    {B:3d}   {r['touched_mean']:7.3f}   {uni:6.3f} ({sd:.2f})   {uni - r['touched_mean']:+7.3f} ({100 * (uni - r['touched_mean']) / uni:4.1f}%)   {nu:7.3f}")
assert ROUTING[0]["touched_mean"] == 2.0 and all(r["touched_mean"] <= UNI[r["B"]][0] + 1e-6 for r in ROUTING)           # (at B = 64 both are 8 to within 3e-8)
mid = [r for r in ROUTING if r["B"] in (2, 4, 8)]
assert all(abs(nonuniform(r["B"]) - r["touched_mean"]) < abs(UNI[r["B"]][0] - r["touched_mean"]) for r in mid)
print("      measured routing touches FEWER experts than uniform routing at every batch size 2-16 (by up to 4%). Unequal expert popularity predicts part of the shortfall:")
print("      using each expert's long-run share, the prediction is closer to the measurement than the uniform one at B = 2, 4 and 8. It is a prediction for independent tokens;")
print("      the real tokens of one sequence are correlated, so it is not expected to close the gap, and does not")
assert all(r["B"] < 16 or abs(r["touched_mean"] - UNI[r["B"]][0]) < 0.2 for r in ROUTING)

print("\n  (b) bytes a decode step really reads (fp32), against a dense model with the same active parameters (500.5 MB)")
BYT = {}
for r in ROUTING:
    m = moe_stats.bytes_vs_dense(r["touched_mean"], cfg, 4)
    u = moe_stats.bytes_vs_dense(UNI[r["B"]][0], cfg, 4)
    BYT[r["B"]] = (m, u)
    print(f"      B = {r['B']:3d}: {m['moe_bytes'] / 1e6:7.1f} MB = x{m['ratio']:.2f} dense-equal   (uniform routing: x{u['ratio']:.2f})")
assert abs(BYT[1][0]["moe_bytes"] / 1e6 - 500.5) < 0.05 and abs(BYT[1][0]["ratio"] - 1) < 1e-12
assert [round(BYT[B][0]["ratio"], 2) for B in (2, 4, 8, 16, 32, 64)] == [1.40, 1.93, 2.39, 2.65, 2.69, 2.70]
assert [round(BYT[B][1]["ratio"], 2) for B in (2, 4, 8, 16, 32, 64)] == [1.42, 1.98, 2.47, 2.67, 2.70, 2.70]
print("      at B = 1 an MoE reads what a dense model of equal active parameters reads; at B = 8 about 2.4 times as much; by B = 32 it reads every expert (x2.70, the whole 1,350 MB)")

print("\n  (c) the imbalance factor, against what a uniform router shows by chance at the same batch")
print("      B    measured   uniform router   gap")
for r in ROUTING:
    s = SIM[r["B"]]["imbalance"]
    print(f"    {r['B']:3d}    {r['imbalance_mean']:6.3f}   {s:9.3f}        {r['imbalance_mean'] - s:+.3f}")
    assert abs(r["imbalance_uniform_sim"] - s) < 1e-9                             # the same seeded simulation the benchmark ran
assert ROUTING[0]["imbalance_mean"] == 4.0 and all(r["imbalance_mean"] >= SIM[r["B"]]["imbalance"] - 1e-9 for r in ROUTING)
gaps = [r["imbalance_mean"] - SIM[r["B"]]["imbalance"] for r in ROUTING[1:]]
assert gaps == sorted(gaps) and gaps[-1] > 0.3
print("      the measured factor is at or above the uniform one at every batch size, and the gap GROWS with the batch (0.05 at B = 2, 0.31 at B = 64): that is the router's skew,")
print("      which sample size cannot explain, and which is the part that matters for expert parallelism")

print("\n  (d) long run: 8,192 held-out tokens per layer, per-expert load")
imbs = [moe_stats.imbalance_factor(layer) for layer in LOAD_LAYERS]
assert all(sum(layer) == 2 * LOAD_SUMMARY["tokens_per_layer"] for layer in LOAD_LAYERS) and LOAD_SUMMARY["tokens_per_layer"] == 8192
assert abs(statistics.mean(imbs) - LOAD_SUMMARY["imbalance_mean"]) < 1e-12 and abs(LOAD_SUMMARY["imbalance_mean"] - 1.337) < 5e-4
top = max(max(layer) / sum(layer) for layer in LOAD_LAYERS)
bottom = min(min(layer) / sum(layer) for layer in LOAD_LAYERS)
print(f"      imbalance per layer: " + ", ".join(f"{x:.3f}" for x in imbs) + f"; mean {statistics.mean(imbs):.3f}")
print(f"      the busiest expert of any layer takes {top:.3f} of the pairs, the least-used {bottom:.3f} (uniform {1 / N:.3f})")
assert abs(top - 0.208) < 5e-4 and abs(bottom - 0.077) < 5e-4 and statistics.mean(imbs) > 1.25 > big["imbalance"] + 0.2
print(f"      a router with no skew would give {big['imbalance']:.3f} at this many tokens: the 1.337 is real skew of an under-trained router (layer 2: {imbs[2]:.3f}), not noise")

print("\n  (e) ESTIMATED expert parallelism from those loads (link 50 GB/s and 10 us latency per direction are ASSUMED; memory bandwidth and peak are this laptop's)")
rows = {(r["G"], r["B"]): r for r in EP_ROWS_LINK50}
print("      slowdown of the expert part of a decode step from the busiest device setting the pace (measured loads / a uniform router's loads)")
for G in (2, 4, 8):
    print(f"      G = {G}: " + ", ".join(f"B={B}: x{rows[(G, B)]['straggler_measured']:.2f}/x{rows[(G, B)]['straggler_uniform_router']:.2f}" for B in (1, 2, 4, 8, 16, 32)))
for G in (2, 4, 8):
    assert abs(rows[(G, 1)]["straggler_uniform_router"] - T1[G]) < 0.02              # the hand-derived T = 1 values (Part 4) are what a uniform router gives
    series = [rows[(G, B)]["straggler_measured"] for B in (1, 2, 4, 8, 16, 32)]
    assert series == sorted(series, reverse=True) and series[-1] < 1.01
    assert all(rows[(G, B)]["straggler_measured"] >= rows[(G, B)]["straggler_uniform_router"] - 0.01 for B in (4, 8, 16))
print("      at one token the answer is the Part 4 arithmetic (x1.43, x2.29, x4.00 for a uniform router; measured x1.48, x2.31, x4.00); it falls to x1.0 by B = 32 as every device")
print("      touches all of its experts. The measured router costs a little more than a uniform one at B = 4-8 (G = 8: x1.57 against x1.48 at B = 4)")
lat = EP_LINK_SENSITIVITY
for G in (2, 8):
    a, b = lat[(G, 1, 50.0)], lat[(G, 1, 400.0)]
    assert abs(a - b) / a < 0.02
    print(f"      all-to-all time at B = 1, G = {G}: {a:.2f} us at 50 GB/s, {b:.2f} us at 400 GB/s: the link bandwidth hardly matters; the assumed 2 x 10 us latency is almost all of it")
share = lambda B: [rows[(G, B)]["comm_share"] for G in (2, 4, 8)]
print(f"      (so the all-to-all share of a layer, {100 * min(share(1)):.0f}-{100 * max(share(1)):.0f}% at B = 1 and {100 * min(share(32)):.0f}-{100 * max(share(32)):.0f}% at B = 32 over G = 2, 4, 8, is set by the latency I assumed, not by bandwidth)")
assert (round(100 * min(share(1))), round(100 * max(share(1))), round(100 * min(share(32))), round(100 * max(share(32)))) == (18, 23, 8, 24)
long_run = {}
kw_long = dict(kw)
for G in (2, 4, 8):
    ests = [ep_model.estimate_layer(layer, n_devices=G, **kw_long) for layer in LOAD_LAYERS]
    long_run[G] = (statistics.mean(x.straggler_slowdown for x in ests), statistics.mean(x.load_imbalance for x in ests))
    assert abs(long_run[G][0] - long_run[G][1]) < 1e-9                              # compute-bound at thousands of tokens: the slowdown IS the device imbalance
print("      long run (8,192 tokens per layer, compute-bound): straggler slowdown = device imbalance = " + ", ".join(f"G={G}: x{long_run[G][0]:.3f}" for G in (2, 4, 8)))
assert abs(long_run[8][0] - 1.3368) < 5e-4 and abs(long_run[8][0] - statistics.mean(imbs)) < 1e-9

print("\n  (f) one MoE layer (the middle one, real hidden states): grid path against gather path")
print("      T   batched ms   gather ms   gather/batched   distinct experts")
for r in MICRO:
    print(f"    {r['T']:3d}   {r['batched_ms']:9.3f}   {r['gather_ms']:8.3f}   {r['gather_ms'] / r['batched_ms']:12.2f}   {r['distinct_experts']:8d}")
    assert r["max_abs_diff"] < 1e-5
m1 = next(r for r in MICRO if r["T"] == 1)
assert m1["max_abs_diff"] == 0.0 and m1["gather_ms"] < m1["batched_ms"] and all(r["gather_ms"] > r["batched_ms"] for r in MICRO if r["T"] >= 2)
m8 = next(r for r in MICRO if r["T"] == 8)
copied = 2 * 8 - m8["distinct_experts"]
bytes_ms = 2 * copied * per_expert * 4 / BW * 1e3                                   # copied experts' weights written and read once more
assert (m8["gather_ms"] - m8["batched_ms"]) > 3 * bytes_ms
print(f"      the gather path is faster only at T = 1 (x{m1['gather_ms'] / m1['batched_ms']:.2f}) and slower from T = 2. At T = 8 the copy of {copied} experts is {copied * per_expert * 4 / 1e6:.0f} MB; "
      f"reading and writing it again at {BW / 1e9:.0f} GB/s explains {bytes_ms:.1f} ms of the {m8['gather_ms'] - m8['batched_ms']:.1f} ms it costs more: the bytes get the direction, not the size")
print("      (batched matmuls of one row, (P, 1, d) x (P, d, d_ff), are poorly shaped for this device; I did not separate that from the copy)")

print("\n  (g) the engine, decode tokens per second, `moe_gather_threshold` off -> 17 (runs A: 3 reps; B: 5 reps, repeated because A's B = 2 baseline was noise)")
for label, G_ in (("A", GATHER_A), ("B", GATHER_B)):
    for B, v in G_.items():
        off, on = statistics.median(v["off"]), statistics.median(v["on"])
        spread = lambda xs: (max(xs) - min(xs)) / statistics.median(xs)
        print(f"      run {label}, B = {B:2d}: {off:6.1f} -> {on:6.1f} tok/s (x{on / off:.2f}); runs differ by {100 * spread(v['off']):3.0f}% / {100 * spread(v['on']):3.0f}%; greedy tokens identical for {v['identical']}/{B} requests")
        assert v["identical"] == B
b1 = [statistics.median(GATHER_A[1]["on"]) / statistics.median(GATHER_A[1]["off"]), statistics.median(GATHER_B[1]["on"]) / statistics.median(GATHER_B[1]["off"])]
assert all(1.2 < x < 1.3 for x in b1)
assert statistics.median(GATHER_B[2]["off"]) > 1.8 * statistics.median(GATHER_A[2]["off"][:2])        # run A's first two B = 2 baselines were about half of run B's
assert all(statistics.median(GATHER_B[B]["on"]) / statistics.median(GATHER_B[B]["off"]) < 0.7 for B in (3, 4))
# does the layer-level saving explain the engine's? one decode step at B = 1 saves (batched - gather) in each of the 10 layers
off1, on1 = statistics.median(GATHER_B[1]["off"]), statistics.median(GATHER_B[1]["on"])
step_saving_ms = 1e3 * (1 / off1 - 1 / on1)
predicted = L * (m1["batched_ms"] - m1["gather_ms"])
print(f"      B = 1: a step takes {1e3 / off1:.1f} ms plain and {1e3 / on1:.1f} ms with gather: {step_saving_ms:.1f} ms saved; the layer measurement (x {L} layers) predicts {predicted:.1f} ms")
assert abs(step_saving_ms - predicted) / predicted < 0.15
m2 = next(r for r in MICRO if r["T"] == 2)
print(f"      B = 2: the layer measurement predicts the gather path to cost {L * (m2['gather_ms'] - m2['batched_ms']):.1f} ms MORE per step, but the engine measured x{statistics.median(GATHER_B[2]['on']) / statistics.median(GATHER_B[2]['off']):.2f}: not reconciled")
print("      (the layer was timed on two adjacent tokens of one window; the engine's two rows are different sequences; I did not chase it)")

print("\n  Part B: Qwen3-1.7B is dense, so the comparator needs no run: it reads every weight at every batch size")
q_total = 6_882_307_072                                                              # MEASURED in verify_061: bytes of the loaded fp32 model
print(f"      {q_total / 1e6:.0f} MB per step at B = 1 and at B = 64 alike; our MoE reads x{BYT[1][0]['ratio']:.2f} to x{BYT[64][0]['ratio']:.2f} of ITS active parameters' bytes ({BYT[1][0]['moe_bytes'] / 1e6:.0f} to {BYT[64][0]['moe_bytes'] / 1e6:.0f} MB)")
assert BYT[64][0]["moe_bytes"] < q_total
print("\nAll assertions passed -- every number in 062-moe-inference.md is real.")
