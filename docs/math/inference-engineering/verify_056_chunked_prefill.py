"""Reproduces every number in `056-chunked-prefill.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_056_chunked_prefill.py

  HAND      a long prompt split into chunks beside decode rows (the scheduler's arithmetic), blocks after each chunk, the
            decode rows' reserved budget, a two-parameter cost model of a prefill iteration, and why a p99 over all gaps can
            get worse while the worst gap gets better.
  COMPUTED  the real `Scheduler`, asserted against each hand schedule.
  MEASURED  2026-11-25/26, one laptop (MPS, torch 2.13.0, fp32): `scripts/bench_chunked.py`. Embedded as labelled inputs;
            every ratio and prediction is recomputed here.

Part B is Qwen3-1.7B (dense; prefill there is compute-bound, ours is host-bound: that difference is the story).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from qwenmoe.config import EngineConfig  # noqa: E402
from qwenmoe.infer.paged_cache import BlockPool  # noqa: E402
from qwenmoe.infer.request import Request, SamplingParams  # noqa: E402
from qwenmoe.infer.scheduler import Scheduler  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def make(chunk, budget, seqs, blocks=16, bs=4):
    cfg = EngineConfig(block_size=bs, num_blocks=blocks, max_num_seqs=seqs, max_num_batched_tokens=budget, prefill_chunk_tokens=chunk,
                       block_headroom=0, chunked_prefill=True)
    pool = BlockPool(blocks, bs)
    return Scheduler(cfg, pool, 16), pool


def req(i, prompt, arrival=0.0, new=10, priority=0):
    return Request(i, list(range(prompt)), SamplingParams(max_new_tokens=new), arrival, priority)


def advance(plan):
    for r in plan.prefill + plan.decode:
        completes = r.num_computed_tokens + r.scheduled_tokens == len(r.tokens)
        r.num_computed_tokens = r.block_table.length
        if completes:
            r.output_ids.append(0)


# ---------------------------------------------------------------------------------------
hr("Part 1 -- a long prompt in chunks, beside two decoding requests  (HAND, then the real scheduler)")
print("  budget 6 tokens per iteration, chunk 4, blocks of 4 tokens. Two short requests are already decoding (1 token each per iteration).")
print("  A 10-token prompt arrives. Each iteration: decodes take 1 token each (2), the prompt takes min(left, chunk 4, budget 6 - 2 = 4).")
print("    iteration 1: chunk 4  (tokens 0-3)   batched 2 + 4 = 6      the prompt has 4 of 10")
print("    iteration 2: chunk 4  (tokens 4-7)   batched 2 + 4 = 6      8 of 10")
print("    iteration 3: chunk 2  (tokens 8-9)   batched 2 + 2 = 4      10 of 10: the chunk reaches the end -> its first token is sampled NOW")
print("    iteration 4: the prompt is a decode row: batched 3")
s, pool = make(chunk=4, budget=6, seqs=5)
d1, d2 = req(1, 2), req(2, 2, arrival=0.1)
s.add(d1)
s.add(d2)
advance(s.schedule(0.0))
long = req(3, 10, arrival=1.0, new=2)
s.add(long)
rows = []
for t in range(1, 5):
    p = s.schedule(float(t))
    rows.append((t, [r.id for r in p.decode], long.scheduled_tokens if long in p.prefill else 0, p.batched_tokens, len(long.output_ids)))
    advance(p)
    rows[-1] += (len(long.output_ids),)
print(f"\n  {'iter':>4} {'decoding':>10} {'chunk':>6} {'batched':>8} {'long tokens before':>19} {'after':>6}")
for r in rows:
    print(f"  {r[0]:>4} {str(r[1]):>10} {r[2]:>6} {r[3]:>8} {r[4]:>19} {r[5]:>6}")
assert [(r[2], r[3]) for r in rows] == [(4, 6), (4, 6), (2, 4), (0, 3)] and [r[5] for r in rows] == [0, 0, 1, 2]       # iteration 4: it is a decode row and makes its 2nd token
assert all(r[1][:2] == [1, 2] for r in rows), "the short requests decode in every iteration"
print("  The short requests decode in every iteration; without chunking the same prompt would be 10 tokens in ONE iteration.")

# ---------------------------------------------------------------------------------------
hr("Part 2 -- chunk boundaries against block boundaries  (HAND, then the real scheduler)")
print("  a 10-token prompt, blocks of 4 tokens: after each chunk the table holds ceil(length / 4) blocks")
for chunk, lengths in ((4, [4, 8, 10]), (3, [3, 6, 9, 10])):
    s, pool = make(chunk=chunk, budget=chunk, seqs=1)
    r = req(1, 10, new=2)
    s.add(r)
    seen, blocks = [], []
    for t in range(len(lengths)):
        p = s.schedule(float(t))
        seen.append(r.block_table.length)
        blocks.append(len(r.block_table.blocks))
        advance(p)
    want = [-(-n // 4) for n in lengths]
    print(f"  chunk {chunk}: table length {seen}, blocks {blocks}   (hand: lengths {lengths}, blocks {want})")
    assert seen == lengths and blocks == want
print("  chunk 4 = block size: every chunk boundary is a block boundary (blocks 1, 2, 3, the last holding the 2-token tail).")
print("  chunk 3: the 2nd chunk starts inside block 1 (token 3) and ends inside block 2, the 4th adds 1 token to a half-full block: 1, 2, 3, 3.")

# ---------------------------------------------------------------------------------------
hr("Part 3 -- decode rows are never starved by a prefilling request ahead of them  (HAND)")
print("  budget 6, chunk 6, four decode rows (priority 1) and a more urgent prefilling request (priority 0, so it is served first).")
print("  Without a reservation it would take min(left, 6, 6) = 6 tokens and leave 0 for the decodes. With it: 6 - 4 (decode rows still queued) = 2.")
s, pool = make(chunk=6, budget=6, seqs=5)
for i in range(1, 5):
    s.add(req(i, 1, priority=1))
advance(s.schedule(0.0))
big = req(5, 12, arrival=1.0, priority=0, new=2)
s.add(big)
p = s.schedule(1.0)
print(f"  real scheduler: decode rows {[r.id for r in p.decode]}, the prompt's chunk {big.scheduled_tokens}, batched {p.batched_tokens}")
assert [r.id for r in p.decode] == [1, 2, 3, 4] and big.scheduled_tokens == 2 and p.batched_tokens == 6
advance(p)
for t in range(2, 6):
    p = s.schedule(float(t))
    advance(p)
assert big.num_computed_tokens == 10 and big.output_ids == []
print("  after 5 iterations at 2 tokens each it has 10 of its 12 tokens: slower, but nobody else waits.")

# ---------------------------------------------------------------------------------------
hr("Part 4 -- a two-parameter cost model of one prefill iteration  (HAND; fitted on two points, tested on the rest)")
print("  Model: an iteration that computes m tokens takes  a + b*m   (a = fixed cost: weight reads, kernel launches, host work; b = per token).")
print("  A prompt of n tokens in k = ceil(n/c) chunks, alone, takes  k*a + n*b  to its first token. Two chunk sizes give a and b:")
print("      k1*a + n*b = T1,  k2*a + n*b = T2   =>   a = (T2 - T1)/(k2 - k1),   b = (T1 - k1*a)/n")
OURS_ALONE = [(0, 120.6, 1), (128, 174.9, 2), (64, 276.3, 4), (32, 372.1, 7), (16, 752.3, 14)]      # (chunk, TTFT ms, iterations)  MEASURED
QWEN_ALONE = [(0, 425.9, 1), (128, 493.1, 4), (64, 659.0, 8)]
models = {}
for name, alone, n in (("ours (224-token prompt)", OURS_ALONE, 224), ("Qwen3-1.7B (480-token prompt)", QWEN_ALONE, 480)):
    (c1, t1, k1), (c2, t2, k2) = alone[0], alone[2]                          # fit on whole-prompt and chunk 64
    a = (t2 - t1) / (k2 - k1)
    b = (t1 - k1 * a) / n
    models[name] = (a, b, n)
    print(f"\n  {name}: fitted on chunk off (k={k1}, {t1} ms) and chunk 64 (k={k2}, {t2} ms): a = {a:.1f} ms per iteration, b = {b:.3f} ms per token")
    print(f"  {'chunk':>6} {'k':>3} {'predicted ms':>13} {'measured ms':>12} {'error':>7}")
    for c, t, k in alone:
        pred = k * a + n * b
        print(f"  {c or 'off':>6} {k:>3} {pred:13.1f} {t:12.1f} {(pred / t - 1) * 100:+6.1f}%")
        if (c, t, k) not in (alone[0], alone[2]):
            assert abs(pred / t - 1) < 0.17, (name, c)
a_o, b_o, _ = models["ours (224-token prompt)"]
a_q, b_q, _ = models["Qwen3-1.7B (480-token prompt)"]
print(f"\n  The fixed cost per iteration is {a_o:.0f} ms for ours and {a_q:.0f} ms for Qwen3; the per-token cost is {b_o:.2f} and {b_q:.2f} ms.")
print(f"  At 64 tokens, ours spends {a_o / (a_o + 64 * b_o) * 100:.0f}% of an iteration on the fixed cost; Qwen3 spends {a_q / (a_q + 64 * b_q) * 100:.0f}%.")
print("  Ours is host-bound (task 5): cutting a prompt into pieces mostly multiplies the fixed cost. Qwen3's prefill is compute-bound: it pays per token.")
assert a_o / (a_o + 64 * b_o) > 0.6 > a_q / (a_q + 64 * b_q)

# ---------------------------------------------------------------------------------------
hr("Part 5 -- MEASURED: what the short requests feel  (a steady stream of short requests, a long prompt every few seconds)")
# (chunk, n all gaps, p50, p99, max ms, n during-prefill gaps, p50, p99, max ms, long TTFT p50 s, n longs, tokens/s)
OURS_LOAD = [(0, 4230, 45.3, 139.9, 189.4, 48, 157.7, 189.4, 189.4, 0.103, 9, 125.0), (128, 3948, 46.1, 146.6, 363.7, 108, 141.0, 363.7, 363.7, 0.216, 9, 120.3),
             (64, 3666, 48.9, 165.2, 229.0, 180, 131.0, 229.0, 229.0, 0.46, 9, 111.6), (32, 3384, 49.3, 157.8, 229.9, 330, 133.2, 229.9, 229.9, 0.871, 9, 102.9),
             (16, 2538, 49.8, 354.4, 518.3, 744, 129.9, 426.5, 518.3, 2.186, 9, 78.3)]
QWEN_LOAD = [(0, 3720, 46.9, 55.4, 418.9, 20, 417.1, 418.9, 418.9, 0.37, 5, 79.7), (128, 3596, 46.8, 171.0, 175.7, 64, 171.5, 175.7, 175.7, 0.917, 5, 77.5),
             (64, 3472, 46.9, 131.7, 135.9, 140, 129.5, 135.9, 135.9, 1.108, 5, 77.0)]
print("  6 (ours) / 4 (Qwen3) short requests decoding; ITL = the gap between one token of a request and its next. 'during' = gaps that overlap a long")
print("  prompt's prefill window (admission to first token). A long prompt every 4 s (ours, 224 tokens) / 10 s (Qwen3, 480 tokens).")
for name, load in (("ours", OURS_LOAD), ("Qwen3-1.7B", QWEN_LOAD)):
    base = load[0]
    print(f"\n  {name}")
    print(f"  {'chunk':>6} {'ITL p50 all':>12} {'during p50':>11} {'x normal':>9} {'during max':>11} {'n during':>9} {'long TTFT':>10} {'tok/s':>7} {'vs off':>7}")
    for chunk, n_all, p50, p99, mx, n_d, d50, d99, dmx, ttft, n_long, tps in load:
        print(f"  {chunk or 'off':>6} {p50:12.1f} {d50:11.1f} {d50 / p50:9.1f} {dmx:11.1f} {n_d:9} {ttft:10.3f} {tps:7.1f} {(tps / base[11] - 1) * 100:+6.1f}%")
o_off, o_64 = OURS_LOAD[0], OURS_LOAD[2]
q_off, q_128, q_64 = QWEN_LOAD
print("\n  The stall: a short request's gap while a long prompt prefills, against its normal gap:")
print(f"    ours  : {o_off[6]:.1f} ms against {o_off[2]:.1f} ms = {o_off[6] / o_off[2]:.1f}x;  best chunking (64): {o_64[6]:.1f} ms = {(1 - o_64[6] / o_off[6]) * 100:.0f}% shorter, but the worst gap went {o_off[8]:.0f} -> {o_64[8]:.0f} ms")
print(f"    Qwen3 : {q_off[6]:.1f} ms against {q_off[2]:.1f} ms = {q_off[6] / q_off[2]:.1f}x;  chunk 128: {q_128[6]:.1f} ms ({(1 - q_128[6] / q_off[6]) * 100:.0f}% shorter);  chunk 64: {q_64[6]:.1f} ms ({(1 - q_64[6] / q_off[6]) * 100:.0f}% shorter), worst gap {q_off[8]:.0f} -> {q_64[8]:.0f} ms")
assert 3.0 < o_off[6] / o_off[2] < 4.0 and 8.0 < q_off[6] / q_off[2] < 10.0
assert 0.1 < 1 - o_64[6] / o_off[6] < 0.2 and 0.55 < 1 - q_128[6] / q_off[6] < 0.65 and 0.65 < 1 - q_64[6] / q_off[6] < 0.75

print("\n  What the long prompt pays (TTFT p50 under that load) and what everyone pays (output tokens/s):")
for name, load in (("ours", OURS_LOAD), ("Qwen3", QWEN_LOAD)):
    for row in load[1:]:
        print(f"    {name:<6} chunk {row[0]:>3}: long TTFT x{row[9] / load[0][9]:5.1f}   throughput {(row[11] / load[0][11] - 1) * 100:+5.1f}%")
assert OURS_LOAD[4][9] / OURS_LOAD[0][9] > 20 and OURS_LOAD[4][11] / OURS_LOAD[0][11] < 0.65 and 2.5 < q_64[9] / q_off[9] < 3.5 and q_64[11] / q_off[11] > 0.95

print("\n  Does the cost model predict the stall itself?  A short request's gap during a long prefill is one iteration: its own decode step")
print("  (its normal gap) plus the chunk's forward, a + b*min(c, n):")
print(f"  {'':>6} {'chunk':>6} {'predicted ms':>13} {'measured ms':>12} {'error':>7}")
errs = {}
for name, load, (a_, b_, n_) in (("ours", OURS_LOAD, models["ours (224-token prompt)"]), ("Qwen3", QWEN_LOAD, models["Qwen3-1.7B (480-token prompt)"])):
    for chunk, n_all, p50, p99, mx, n_d, d50, *_ in load:
        pred = p50 + a_ + b_ * (min(chunk, n_) if chunk else n_)
        errs[(name, chunk)] = pred / d50 - 1
        print(f"  {name:>6} {chunk or 'off':>6} {pred:13.1f} {d50:12.1f} {errs[(name, chunk)] * 100:+6.1f}%")
assert all(abs(errs[("Qwen3", c)]) < 0.15 for c in (0, 128, 64)) and all(abs(errs[("ours", c)]) < 0.06 for c in (0, 128))
assert errs[("ours", 64)] < -0.05 and all(errs[("ours", c)] < -0.15 for c in (32, 16))
print("  Qwen3: within 15% at every chunk size. Ours: within 6% for the whole prompt and chunk 128, but it UNDER-predicts the stall by 8% at chunk 64 and 17-18% at 32 and 16:")
print("  the measured gap stops falling at ~130 ms while the model says it should keep falling to ~107. Something per iteration that the alone-prefill fit does not")
print("  contain is there once short requests share the iteration; I did not find it (candidates: the gather of the long prompt's growing prefix, a second forward's launches).")

# ---------------------------------------------------------------------------------------
hr("Part 6 -- why a p99 over ALL gaps can get worse while the worst gap gets better  (HAND, then the data)")
print("  Every gap that overlaps a prefill is slow. If those are a fraction f of all gaps, the p99 of all gaps is a gap from the slow group exactly when f > 1%,")
print("  and a gap from the normal group when f < 1%. Chunking makes the slow gaps shorter but far more numerous (one per chunk, per running request).")
print(f"  {'':>6} {'chunk':>6} {'f = n during / n all':>22} {'p99 all':>9} {'during p50':>11} {'p99 near the stall?':>20}")
for name, load in (("ours", OURS_LOAD), ("Qwen3", QWEN_LOAD)):
    for chunk, n_all, p50, p99, mx, n_d, d50, d99, dmx, *_ in load:
        f = n_d / n_all
        near = p99 > (p50 + d50) / 2
        print(f"  {name:>6} {chunk or 'off':>6} {f * 100:21.2f}% {p99:9.1f} {d50:11.1f} {str(near):>20}")
        assert near == (f > 0.01), (name, chunk, f, p99)
print("  Qwen3 with chunking off: 0.54% of gaps are stalled, so its p99 (55.4 ms) does not see the 417 ms stall at all. Turning chunking on makes the stall 171 -> 130 ms")
print("  and the p99 'worse' (55 -> 132-171 ms) only because the stalled gaps now exceed 1% of all gaps. The honest measures are the stall's own distribution and the max.")
assert QWEN_LOAD[0][5] / QWEN_LOAD[0][1] < 0.01 < QWEN_LOAD[1][5] / QWEN_LOAD[1][1]
print("\nALL CHECKS PASSED")
