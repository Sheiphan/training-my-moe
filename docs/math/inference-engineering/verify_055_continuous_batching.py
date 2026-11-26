"""Reproduces every number in `055-continuous-batching.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_055_continuous_batching.py

  HAND      a three-request timeline under static and continuous batching, the scheduler's admission and
            preemption arithmetic, the expected slot waste of a static batch, conservation checks on the measurements.
  COMPUTED  the real `Engine` (stub runner, iteration clock), the real `Scheduler`, and the real `generate_batch`
            slot counts, each asserted against the hand numbers.
  MEASURED  2026-11-25 on one laptop (MPS, torch 2.13.0, fp32): `scripts/bench_engine.py` (the sweep, loaded machine),
            `scripts/bench_engine_overhead.py` (quiet machine) and the back-to-back preemption runs. Embedded as labelled
            inputs; every ratio is recomputed here.

Part B is Qwen3-1.7B (dense; the scheduler, paging and engine are model-independent, so Part B shows the same shapes
with different absolute times).
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from qwenmoe.config import EngineConfig, ModelConfig  # noqa: E402
from qwenmoe.infer.batch import generate_batch  # noqa: E402
from qwenmoe.infer.bench import FakeClock  # noqa: E402
from qwenmoe.infer.engine import Engine  # noqa: E402
from qwenmoe.infer.paged_cache import BlockPool  # noqa: E402
from qwenmoe.infer.request import Request, SamplingParams  # noqa: E402
from qwenmoe.infer.scheduler import Scheduler  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402
from qwenmoe.tokenizer.char import CharTokenizer  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


class StubRunner:
    """Logits that put all mass on (last token + 1) % 16: no model, so only the schedule is under test."""

    def _logits(self, reqs):
        out = torch.zeros(len(reqs), 16)
        for i, r in enumerate(reqs):
            out[i, (r.tokens[-1] + 1) % 16] = 1.0
        return out

    prefill = decode = _logits


# ---------------------------------------------------------------------------------------
hr("Part 1 -- three requests, static against continuous  (HAND, then the real engine and real generate_batch)")
print("  A: 4-token prompt, 6 new tokens.  B: 4-token prompt, 2 new tokens.  C: 4-token prompt, 2 new tokens, arrives at t = 1.")
print("  Two slots. One iteration = one unit of time (the engine's two forwards in an iteration count as one unit here).")
print("\n  Continuous batching, by hand (iteration k starts at t = k-1):")
print("    1: A and B enter (prefill)            both have 1 token")
print("    2: A, B decode; B reaches 2 tokens: done.  C has arrived but both slots are taken")
print("    3: B's slot is freed at the START of the iteration: C enters at once (prefill) while A decodes")
print("    4: A and C decode; C reaches 2 tokens: done")
print("    5, 6: A decodes alone; at 6 A has 6 tokens: done.   7: A retired, pool empty")
clock = FakeClock()
cfg = EngineConfig(block_size=4, num_blocks=16, max_num_seqs=2, max_num_batched_tokens=16, prefill_chunk_tokens=16, block_headroom=0)
eng = Engine(StubRunner(), BlockPool(16, 4), cfg, 16, clock)
a = eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=6))
b = eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=2))
for it in range(1, 8):
    if it == 2:
        c = eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=2), arrival_time=clock.now())
    eng.step()
    clock.advance(1.0)
assert (a.token_times, b.token_times, c.token_times) == ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0], [2.0, 3.0])
ttft_c_cont = c.token_times[0] - c.arrival_time
e2e_b_cont = b.token_times[-1] - b.arrival_time
print(f"  real engine: A tokens at t = {a.token_times}; B at {b.token_times}; C at {c.token_times}")
print(f"  C: arrives {c.arrival_time}, first token {c.token_times[0]} -> TTFT {ttft_c_cont}.   B: returns at t = {b.token_times[-1]}")
assert ttft_c_cont == 1.0 and e2e_b_cont == 1.0

print("\n  Static batching, by hand: the server takes {A, B} at t = 0 and runs until the slowest row (A, 6 tokens) is done:")
T_static_1 = max(6, 2)
print(f"    batch 1 = iterations 1..{T_static_1}; it returns every response together at t = {T_static_1}  (B waits {T_static_1 - 2} extra iterations for A)")
print(f"    C arrived at t = 1 but the server is busy; batch 2 = {{C}} starts at t = {T_static_1}: its first token is at t = {T_static_1} -> TTFT {T_static_1 - 1}")
ttft_c_static = T_static_1 - c.arrival_time
e2e_b_static = T_static_1 - b.arrival_time
assert (ttft_c_static, e2e_b_static) == (5.0, 6.0)
print(f"    C: TTFT {ttft_c_static} against {ttft_c_cont} (x{ttft_c_static / ttft_c_cont:.0f});  B: returned after {e2e_b_static} against {e2e_b_cont}")

print("\n  Slots. A slot is one token position through the model. Static batch 1: prefill 2 rows x 4 = 8 slots, then 5 decode steps x 2 rows = 10.")
tok = CharTokenizer()
tok.train("abcdefghijklmnopqrstuvwxyz ")
torch.manual_seed(0)
tiny = QwenMoEModel(ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=32, max_seq_len=64,
                                n_routed_experts=4, top_k=2, n_shared_experts=1)).eval()
_, st1 = generate_batch(tiny, tok, ["abcd", "efgh"], max_new_tokens=[6, 2], temperature=0, return_stats=True)
_, st2 = generate_batch(tiny, tok, ["abcd"], max_new_tokens=[2], temperature=0, return_stats=True)
computed_static = 2 * 4 + 5 * 2 + (1 * 4 + 1 * 1)
real = (4 + 5) + (4 + 1) + (4 + 1)                                                   # A: prompt + 5 fed; B: prompt + 1 fed; C: prompt + 1 fed
print(f"    real generate_batch: batch 1 computed {st1.slots_computed} / real {st1.slots_real}; batch 2 computed {st2.slots_computed} / real {st2.slots_real}")
assert (st1.slots_computed, st1.slots_real, st2.slots_computed, st2.slots_real) == (18, 14, 5, 5)
tot_c, tot_r = st1.slots_computed + st2.slots_computed, st1.slots_real + st2.slots_real
print(f"    static: computed {tot_c}, real {tot_r}, wasted {tot_c - tot_r} (B's slot, idle for decode steps 2..5) = {(tot_c - tot_r) / tot_c:.4f}")
assert (tot_c, tot_r) == (computed_static, real) == (23, 19)
engine_slots = sum(s["batched_tokens"] for s in eng.stats)
print(f"    continuous: the engine pushed {engine_slots} slots through the model, every one real  (sum of batched_tokens per iteration)")
assert engine_slots == real == 19 and all(s["preemptions"] == 0 for s in eng.stats)

# ---------------------------------------------------------------------------------------
hr("Part 2 -- admission and preemption by hand  (HAND, then the real Scheduler)")
print("  4 blocks of 4 tokens (16 slots = one full sequence). Request 0 (arrives 0) and request 1 (arrives 1), each a 7-token prompt, 8 new tokens.")
print("  Admission: ceil(7/4) = 2 blocks each; 2 + 2 = 4: the pool is full, headroom 0.")
print("  Decode feeds slot 7 then slot 8 of each: length 7 -> 8 fits in the second block; length 8 needs a THIRD block (8 % 4 == 0).")
print("  Iteration 3: both need a block, none is free. Request 0 is served first (earlier arrival); the worst unserved request, request 1, is evicted,")
print("  which frees 2 blocks: request 0 takes one (3 held), 1 is free.")
cfg2 = EngineConfig(block_size=4, num_blocks=4, max_num_seqs=4, max_num_batched_tokens=16, prefill_chunk_tokens=16, block_headroom=0)
pool = BlockPool(4, 4)
s = Scheduler(cfg2, pool, 16)
r0 = Request(0, list(range(7)), SamplingParams(max_new_tokens=8), 0.0)
r1 = Request(1, list(range(7)), SamplingParams(max_new_tokens=8), 1.0)
s.add(r0)
s.add(r1)


def advance(plan):
    for r in plan.prefill + plan.decode:
        r.output_ids.append(0)
        if len(r.output_ids) >= r.params.max_new_tokens:
            r.state, r.finish_reason = "finished", "length"


rows = []
readmit = None
for t in range(0, 30):
    p = s.schedule(float(t))
    rows.append((t + 1, [r.id for r in p.prefill], [r.id for r in p.decode], [r.id for r in p.preempted], pool.n_used))
    if p.prefill and 1 in [r.id for r in p.prefill] and t > 0:
        readmit = (t + 1, p.prefill_tokens)
    advance(p)
    if s.is_idle:
        break
print(f"\n  {'iter':>4} {'prefill':>8} {'decode':>8} {'evicted':>8} {'blocks used':>12}")
for row in rows[:4] + rows[-3:]:
    print(f"  {row[0]:>4} {str(row[1]):>8} {str(row[2]):>8} {str(row[3]):>8} {row[4]:>12}")
assert rows[0] == (1, [0, 1], [], [], 4) and rows[1] == (2, [], [0, 1], [], 4) and rows[2] == (3, [], [0], [1], 3)
print(f"  request 1 evicted at iteration 3 holding {r1.n_preemptions} preemption, arrival time still {r1.arrival_time}")
tokens_at_eviction_prompt, gen_at_eviction = 7, 2
recompute = tokens_at_eviction_prompt + gen_at_eviction
kv_lost = recompute - 1
print(f"  it had generated {gen_at_eviction} tokens; its cache held 7 prompt + 1 fed = {kv_lost} tokens (the 2nd generated token was never fed back)")
print(f"  on re-admission it prefills prompt + generated = {recompute} tokens in one iteration, one more than the {kv_lost} it lost: it also samples the next token")
assert r1.n_recomputed_tokens == recompute == 9 and readmit is not None and readmit[1] == 9 and r1.arrival_time == 1.0
print(f"  real scheduler: re-admitted at iteration {readmit[0]} with prefill_tokens {readmit[1]}; r1.n_recomputed_tokens = {r1.n_recomputed_tokens}")
assert pool.n_used == 0 and s.is_idle

# ---------------------------------------------------------------------------------------
hr("Part 3 -- how many slots does a static batch waste?  (HAND; compared with the measured waste)")
LO_P, HI_P, LO_O, HI_O = 32, 96, 8, 48


def e_max(lo: int, hi: int, n: int) -> float:
    """E[max of n integers uniform on lo..hi] = hi - sum_{m=lo}^{hi-1} ((m-lo+1)/(hi-lo+1))^n  (math doc 053, Part 2)."""
    span = hi - lo + 1
    return hi - sum(((m - lo + 1) / span) ** n for m in range(lo, hi))


mu_p, mu_o = (LO_P + HI_P) / 2, (LO_O + HI_O) / 2
print(f"  mixed workload: prompt uniform {LO_P}..{HI_P} (mean {mu_p}), output uniform {LO_O}..{HI_O} (mean {mu_o})")
print("  a batch of n rows computes n*(W + T - 1) slots (W = longest prompt, T = longest output, prefill plus T-1 decode steps)")
print("  and n*(prompt + output - 1) of them are real, row by row. Expected waste fraction at batch size n:")
print("      1 - (mu_p + mu_o - 1) / (E[max prompt of n] + E[max output of n] - 1)")


def pred_waste(n: float) -> float:
    lo, hi = int(n), int(n) + 1 if n != int(n) else int(n)
    f = lambda k: 1 - (mu_p + mu_o - 1) / (e_max(LO_P, HI_P, k) + e_max(LO_O, HI_O, k) - 1)
    return f(lo) if lo == hi else f(lo) + (n - lo) * (f(hi) - f(lo))


assert abs(pred_waste(1)) < 1e-12                                                    # one row: its own maximum, no waste
print(f"  n = 1: {pred_waste(1):.4f} (a lone row wastes nothing)")
OURS_MIXED = [
    (0.5, 'baseline', 0.498, 15.02, 0.254, 1.344, 0.0265, 1.232, 2.057, 0.964, {}),
    (0.5, 'static', 0.498, 15.01, 0.216, 1.237, 0.0308, 1.249, 2.46, 1.0, {'mean_batch_size': 1.1111, 'slots_computed': 5579, 'slots_real': 5353, 'slot_waste_fraction': 0.0405}),
    (0.5, 'engine', 0.498, 14.99, 0.178, 0.218, 0.0373, 1.35, 2.208, 1.0, {'iterations': 1436, 'preemptions': 0, 'mean_running': 1.2507, 'mixed_iterations': 22}),
    (1.0, 'baseline', 0.996, 28.42, 1.023, 2.803, 0.0266, 1.644, 3.442, 0.836, {}),
    (1.0, 'static', 0.996, 29.46, 0.434, 1.344, 0.0311, 1.55, 2.726, 0.964, {'mean_batch_size': 1.3043, 'slots_computed': 5945, 'slots_real': 5353, 'slot_waste_fraction': 0.0996}),
    (1.0, 'engine', 0.996, 29.67, 0.113, 0.257, 0.0412, 1.361, 2.208, 1.0, {'iterations': 1102, 'preemptions': 0, 'mean_running': 1.6298, 'mixed_iterations': 38}),
    (2.0, 'baseline', 1.992, 33.52, 11.947, 20.176, 0.0263, 12.639, 21.062, 0.0, {}),
    (2.0, 'static', 1.992, 54.76, 0.676, 1.742, 0.0489, 2.204, 3.213, 0.873, {'mean_batch_size': 2.8571, 'slots_computed': 6935, 'slots_real': 5353, 'slot_waste_fraction': 0.2281}),
    (2.0, 'engine', 1.992, 56.97, 0.106, 0.199, 0.0577, 1.796, 2.955, 1.0, {'iterations': 583, 'preemptions': 0, 'mean_running': 3.0806, 'mixed_iterations': 54}),
    (4.0, 'baseline', 3.985, 32.54, 20.845, 34.722, 0.0267, 21.646, 35.629, 0.0, {}),
    (4.0, 'static', 3.985, 91.84, 1.704, 2.756, 0.0822, 3.973, 5.005, 0.455, {'mean_batch_size': 7.5, 'slots_computed': 7742, 'slots_real': 5353, 'slot_waste_fraction': 0.3086}),
    (4.0, 'engine', 3.985, 101.8, 0.16, 0.831, 0.1144, 3.194, 5.838, 0.527, {'iterations': 180, 'preemptions': 0, 'mean_running': 9.9778, 'mixed_iterations': 49}),
]
print(f"\n  {'rate':>5} {'mean batch':>11} {'predicted waste':>16} {'measured waste':>15}   (MEASURED, static server)")
for rate, system, _o, _tp, *_r, info in OURS_MIXED:
    if system != "static":
        continue
    n = info["mean_batch_size"]
    pw, mw = pred_waste(n), info["slot_waste_fraction"]
    measured_from_slots = 1 - info["slots_real"] / info["slots_computed"]
    assert abs(measured_from_slots - mw) < 1e-4
    print(f"  {rate:>5} {n:11.2f} {pw:16.4f} {mw:15.4f}")
print("  The prediction uses the MEAN batch size (batches are of many sizes) and the expected maximum, and one seed realises one set of lengths.")
print("  It rises with load as the formula says and lands within 1.2 points of the measurement at 2 and 4 req/s. At 0.5 and 1.0 req/s it is 2-5 points LOW;")
print("  there nearly every batch has one row and a handful of two-row batches decide the figure, and I did not investigate the gap further.")
preds = [pred_waste(i["mean_batch_size"]) for _, s_, *_x, i in OURS_MIXED if s_ == "static"]
meas = [i["slot_waste_fraction"] for _, s_, *_x, i in OURS_MIXED if s_ == "static"]
assert preds == sorted(preds) and meas == sorted(meas) and 0.0 < min(meas) and max(preds) > 0.15
assert all(abs(p - m) < 0.12 for p, m in zip(preds, meas))
print("  Constant lengths (the task-3 workload) have E[max] = mean, so the formula gives 0: the measured waste there is 0.0 at every rate.")
OURS_TASK3_STATIC_WASTE = [0.0, 0.0, 0.0, 0.0]
assert all(w == 0.0 for w in OURS_TASK3_STATIC_WASTE)

# ---------------------------------------------------------------------------------------
hr("Part 4 -- MEASURED: three servers on one workload (our model, loaded machine, 60 requests/point, 5 warm-up)")
OURS_TASK3 = [
    (0.3, 'baseline', 0.299, 14.1, 1.052, 5.386, 0.0363, 3.443, 7.684, 0.582, {}),
    (0.3, 'static', 0.299, 14.48, 0.266, 1.485, 0.0305, 1.786, 2.933, 1.0, {}),
    (0.3, 'engine', 0.299, 14.47, 0.196, 0.267, 0.046, 2.393, 2.95, 1.0, {'mean_running': 1.3181}),
    (0.6, 'baseline', 0.598, 28.09, 1.171, 3.445, 0.0262, 2.448, 4.633, 0.709, {}),
    (0.6, 'static', 0.598, 28.4, 0.435, 1.517, 0.0285, 1.828, 2.935, 1.0, {}),
    (0.6, 'engine', 0.598, 28.62, 0.105, 0.24, 0.0389, 1.957, 2.649, 1.0, {'mean_running': 1.5991}),
    (1.2, 'baseline', 1.195, 36.01, 13.915, 24.752, 0.0254, 15.319, 25.933, 0.0, {}),
    (1.2, 'static', 1.195, 54.9, 0.908, 1.616, 0.0329, 2.454, 3.263, 1.0, {}),
    (1.2, 'engine', 1.195, 56.19, 0.085, 0.207, 0.0411, 2.055, 2.765, 1.0, {'mean_running': 2.4913}),
    (2.4, 'baseline', 2.391, 35.9, 26.517, 46.962, 0.0253, 27.697, 48.158, 0.0, {}),
    (2.4, 'static', 2.391, 101.58, 1.26, 2.161, 0.0453, 3.292, 4.269, 0.891, {}),
    (2.4, 'engine', 2.391, 106.15, 0.097, 0.165, 0.0593, 2.862, 3.518, 1.0, {'mean_running': 5.7948}),
]
QWEN3_TASK3 = [
    (0.3, 'baseline', 0.304, 14.82, 0.883, 3.411, 0.0398, 2.754, 5.321, 0.76, {}),
    (0.3, 'static', 0.304, 14.81, 0.701, 1.874, 0.0402, 2.689, 3.813, 1.0, {}),
    (0.3, 'engine', 0.304, 14.71, 0.13, 0.268, 0.055, 2.757, 3.164, 1.0, {'mean_running': 1.4215}),
    (0.8, 'baseline', 0.811, 22.54, 15.296, 22.308, 0.0391, 17.137, 24.145, 0.0, {}),
    (0.8, 'static', 0.811, 36.17, 0.872, 2.128, 0.0445, 2.805, 4.287, 0.92, {}),
    (0.8, 'engine', 0.811, 37.29, 0.107, 0.152, 0.0617, 3.057, 3.894, 1.0, {'mean_running': 2.5397}),
]


def table(name, data, out_len):
    print(f"\n  {name}")
    print(f"  {'rate':>5} {'system':<9} {'tok/s':>7} {'= offered x out':>16} {'ttft p50':>9} {'ttft p95':>9} {'tpot p50':>9} {'e2e p50':>8} {'e2e p95':>8} {'good':>5}")
    for rate, system, off, tps, t50, t95, tp50, e50, e95, good, _info in data:
        cons = off * out_len
        print(f"  {rate:>5} {system:<9} {tps:7.1f} {tps / cons * 100:15.0f}% {t50:9.3f} {t95:9.3f} {tp50:9.4f} {e50:8.2f} {e95:8.2f} {good:5.2f}")


table("ours, task-3 workload (64-token prompts, 48 new tokens)", OURS_TASK3, 48)
table("Qwen3-1.7B, task-3 workload (512-token context cap, 8 sequences, 30 requests/point)", QWEN3_TASK3, 48)

by = lambda data, rate, system: next(r for r in data if r[0] == rate and r[1] == system)
print("\n  conservation: output tokens/s cannot exceed offered requests/s x 48. A server keeping up delivers ~100%; one that does not, less:")
for data, name in ((OURS_TASK3, "ours"), (QWEN3_TASK3, "Qwen3")):
    for rate in sorted({r[0] for r in data}):
        base, stat, eng_ = (by(data, rate, k) for k in ("baseline", "static", "engine"))
        assert max(r[3] / (r[2] * 48) for r in (base, stat, eng_)) < 1.03             # nobody delivers more than was offered (small sampling noise)
assert by(OURS_TASK3, 0.3, "engine")[3] / (0.299 * 48) > 0.95 and by(OURS_TASK3, 2.4, "baseline")[3] / (2.391 * 48) < 0.35
cap = by(OURS_TASK3, 1.2, "baseline")[3] / 48
print(f"  baseline capacity: it saturates at {by(OURS_TASK3, 1.2, 'baseline')[3]:.1f} tok/s at 1.2 and {by(OURS_TASK3, 2.4, 'baseline')[3]:.1f} at 2.4 = {cap:.2f} requests/s (one at a time: 1/service time)")
eng_cap = by(OURS_TASK3, 2.4, "engine")[3] / 48
print(f"  engine at 2.4/s delivers {by(OURS_TASK3, 2.4, 'engine')[3]:.1f} tok/s = {eng_cap:.2f} requests/s, {eng_cap / cap:.1f}x the baseline's capacity, and is itself at {by(OURS_TASK3, 2.4, 'engine')[3] / (2.391 * 48) * 100:.0f}% of the offered rate")

print("\n  What the engine buys, and what it costs (ours, task-3 workload, from the table):")
for rate in (0.3, 0.6, 1.2, 2.4):
    st, en = by(OURS_TASK3, rate, "static"), by(OURS_TASK3, rate, "engine")
    print(f"    rate {rate}: TTFT p50 static {st[4]:.3f} -> engine {en[4]:.3f} s (x{st[4] / en[4]:.1f} less);  TPOT p50 {st[6] * 1e3:.1f} -> {en[6] * 1e3:.1f} ms;  e2e p50 {st[7]:.2f} -> {en[7]:.2f} s;  tok/s {st[3]:.1f} -> {en[3]:.1f}")
    assert en[4] < st[4] and en[6] > st[6] * 0.99                                   # first token sooner, each later token not sooner
assert by(OURS_TASK3, 0.3, "engine")[7] > by(OURS_TASK3, 0.3, "static")[7]           # at light load the engine's end-to-end p50 is WORSE
print("  The engine moves delay from the first token to the later ones: it admits a newcomer at once (TTFT down 1.4x at 0.3/s to 13x at 2.4/s), and the newcomer then shares")
print("  every decode step with the others (TPOT up). At light load that is a net loss in end-to-end p50 (0.3/s: 2.39 s against static's 1.79 s).")
ttfts = [r[4] for r in OURS_TASK3 + OURS_MIXED + QWEN3_TASK3 if r[1] == "engine"]
print(f"  engine TTFT p50 across all {len(ttfts)} points: {min(ttfts):.3f}-{max(ttfts):.3f} s; prefill+1 of a 64-token prompt alone was 0.0975 s (journal 053): the first token costs about one prefill, plus up to one iteration of waiting")
assert 0.08 < min(ttfts) and max(ttfts) < 0.2

print("\n  At saturation (ours, mixed workload, 4 req/s):")
st, en, ba = (by(OURS_MIXED, 4.0, k) for k in ("static", "engine", "baseline"))
print(f"    tok/s: baseline {ba[3]:.1f}, static {st[3]:.1f}, engine {en[3]:.1f} (engine +{(en[3] / st[3] - 1) * 100:.0f}% over static)")
print(f"    TTFT p95: static {st[5]:.2f} s, engine {en[5]:.2f} s.   e2e p95: static {st[8]:.2f} s, engine {en[8]:.2f} s  <- the engine is NOT better here")
print(f"    good fraction (TTFT <= 2.0 s and TPOT <= 0.12 s): static {st[9]:.2f}, engine {en[9]:.2f}")
assert en[3] > st[3] and en[8] > st[8] and en[5] < st[5]

# ---------------------------------------------------------------------------------------
hr("Part 5 -- MEASURED on a quiet machine: the engine alone, and against concurrency")
GEN, BATCH1, ENG1 = 25.34, 27.53, 27.19                                               # ms per output token, medians of 7, alternated in one process
print(f"  one request, nobody else: generate() {GEN} ms/token, generate_batch B=1 {BATCH1}, engine {ENG1}")
print(f"  generate_batch over generate(): +{(BATCH1 / GEN - 1) * 100:.1f}%;  engine over generate(): +{(ENG1 / GEN - 1) * 100:.1f}%;  engine over generate_batch: {(ENG1 / BATCH1 - 1) * 100:+.1f}%")
print("  so alone the engine costs what the general path of task 8 costs; the paged cache and the scheduler add nothing this method can resolve.")
assert abs(ENG1 / BATCH1 - 1) < 0.02 and 0.05 < ENG1 / GEN - 1 < 0.12
CLOSED = [(1, 27.48, 35.3, 1.00), (2, 30.81, 62.3, 1.99), (4, 38.91, 98.8, 3.98), (8, 48.72, 157.3, 7.97), (16, 51.67, 291.6, 15.93)]
print(f"\n  closed loop, c clients each with one outstanding request (64-token prompts, 48 tokens):")
print(f"  {'c':>3} {'TPOT ms':>8} {'tok/s':>7} {'running':>8} {'running/TPOT':>13} {'speedup':>8} {'efficiency':>11}")
base_tps = CLOSED[0][2]
for c_, tpot, tps, running in CLOSED:
    ident = running / (tpot * 1e-3)
    print(f"  {c_:>3} {tpot:8.2f} {tps:7.1f} {running:8.2f} {ident:13.1f} {tps / base_tps:8.2f} {tps / base_tps / c_ * 100:10.0f}%")
    assert abs(ident / tps - 1) < 0.08                                                 # tokens/s = requests decoding / seconds per token, up to the prefill pauses
print("  tokens/s = (requests decoding) / (seconds per token) is an identity for a closed loop; the table obeys it to within 8%,")
print("  the rest being the iterations spent on prefills. Per-token latency doubles between 1 and 16 clients (27.5 -> 51.7 ms) while throughput rises 8.3x:")
assert abs(CLOSED[-1][2] / base_tps - 291.6 / 35.3) < 1e-9 and 1.8 < CLOSED[-1][1] / CLOSED[0][1] < 2.0

# ---------------------------------------------------------------------------------------
hr("Part 6 -- MEASURED: what does preemption cost?  (ours, mixed workload, 4 req/s, back to back)")
PRE = [
    ('ample pool (256 blocks), 16 seqs', 104.17, 0.159, 0.286, 8.6763, 0, 0, 3617),
    ('tight, 40 blocks',                  82.58, 3.186, 4.681, 6.4838, 13, 793, 4410),
    ('tight, 24 blocks',                  68.13, 5.317, 8.941, 3.9473, 15, 1038, 4655),
    ('control: ample pool, max 6 seqs',   75.09, 4.67, 6.267, 5.5432, 0, 0, 3617),
    ('control: ample pool, max 4 seqs',   69.39, 5.408, 8.57, 3.879, 0, 0, 3617),
]
print(f"  {'run':<34} {'tok/s':>7} {'ttft p50':>9} {'mean running':>13} {'preempts':>9} {'recomputed':>11} {'extra prefill':>14}")
for name, tps, t50, t95, mr, pre_n, rec, prefill_total in PRE:
    print(f"  {name:<34} {tps:7.1f} {t50:9.2f} {mr:13.2f} {pre_n:9} {rec:11} {rec / 3617 * 100:13.1f}%")
    assert prefill_total == 3617 + rec                                                  # prefill tokens = every prompt once + whatever was recomputed
print("  Throughput follows the mean concurrency the run achieved, not the pool as such. Interpolating the three no-preemption runs at each")
print("  tight run's own mean concurrency gives the throughput an unpreempted engine would have had there:")
ctl = [(PRE[4][4], PRE[4][1]), (PRE[3][4], PRE[3][1]), (PRE[0][4], PRE[0][1])]        # (mean running, tok/s), increasing
interp = lambda x: next(y0 + (x - x0) / (x1 - x0) * (y1 - y0) for (x0, y0), (x1, y1) in zip(ctl, ctl[1:]) if x0 <= x <= x1)
dev = {}
for name, tps, _t, _t95, mr, _p, rec, _pt in PRE[1:3]:
    ref = interp(mr)
    dev[name] = tps / ref - 1
    print(f"    {name:<20} measured {tps:6.2f} vs interpolated no-preemption {ref:6.2f}: {dev[name] * 100:+.1f}%   ({rec} tokens recomputed = {rec / 3617 * 100:.0f}% extra prefill)")
assert all(-0.05 < v < 0.0 for v in dev.values())
SWEEP_TIGHT = {"tight 40": 77.4, "tight 24": 61.0, "ample": 101.8}                    # the same three configurations, in the earlier (loaded) sweep session
spread = {k: abs(v / {"tight 40": 82.58, "tight 24": 68.13, "ample": 104.17}[k] - 1) for k, v in SWEEP_TIGHT.items()}
print(f"  but the same three configurations run in the earlier sweep session differ by {', '.join(f'{k}: {v * 100:.0f}%' for k, v in spread.items())}:")
print("  session-to-session variation (6-11% for tight pools) is larger than the 1-2% cost of preemption, which is therefore NOT resolved here.")
assert max(spread.values()) > max(abs(v) for v in dev.values())
print("  What is resolved: a small pool costs throughput through lost concurrency (104 -> 68 tok/s, -35%, at 24 blocks), and TTFT p50 goes 0.16 -> 5.3 s as requests queue for memory.")
assert 1 - PRE[2][1] / PRE[0][1] > 0.3 and PRE[2][2] > 20 * PRE[0][2]
print("\nALL CHECKS PASSED")
