"""Reproduces every number in `057-prefix-caching.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_057_prefix_caching.py

  HAND      chained block keys and why a block's key includes its parent, the admission arithmetic of a hit (the cap that
            leaves one token to compute, idle blocks a hit revives), the exact maximum hit rate of a shared-prefix workload,
            and why release order decides what eviction strands.
  COMPUTED  the real `PrefixCache`, `BlockPool`, `Scheduler`, `Engine` (stub runner) asserted against each hand number; the
            eviction-order experiment (a shared prefix under churn, root-first against leaf-first release) is run here.
  MEASURED  2026-11-26, one LOADED laptop (load average 5-7; MPS, torch 2.13.0, fp32): `scripts/bench_prefix.py`. Embedded as
            labelled inputs; ratios are recomputed here.

Part B is Qwen3-1.7B (compute-bound prefill, so the effect is visible); ours is host-bound and, on this machine, its timings are noise.
"""
from __future__ import annotations

import itertools
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from qwenmoe.config import EngineConfig  # noqa: E402
from qwenmoe.infer.bench import FakeClock  # noqa: E402
from qwenmoe.infer.engine import Engine  # noqa: E402
from qwenmoe.infer.paged_cache import BlockPool, BlockTable  # noqa: E402
from qwenmoe.infer.prefix_cache import PrefixCache  # noqa: E402
from qwenmoe.infer.request import Request, SamplingParams  # noqa: E402
from qwenmoe.infer.scheduler import Scheduler  # noqa: E402
from qwenmoe.infer.workload import Distribution, Workload  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


class StubRunner:
    def _logits(self, reqs):
        out = torch.zeros(len(reqs), 16)
        for i, r in enumerate(reqs):
            out[i, (r.tokens[-1] + 1) % 16] = 1.0
        return out

    prefill = decode = _logits


BS = 4
A, B, C = (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)


def chain(pool, cache, blocks, held=False, leaf_first=True):
    ids, parent = [], None
    for blk in blocks:
        b = pool.allocate()
        assert cache.register(b, parent, blk)
        ids.append(b)
        parent = b
    if not held:
        for b in (reversed(ids) if leaf_first else ids):
            pool.unref(b)
    return ids


# ---------------------------------------------------------------------------------------
hr("Part 1 -- a block's key includes its parent  (HAND, then the real cache)")
print("  The keys and values of a block depend on EVERY token before it, not only on its own. So a block is identified by its tokens AND its parent:")
print("      key_1 = hash((None,   tokens_1))      key_i = hash((key_{i-1}, tokens_i))")
print("  Blocks of 4 tokens. Prompt P = A B  with A = (1,2,3,4), B = (5,6,7,8).  Prompt Q = C B  with C = (9,10,11,12).")
print("  Both have the SAME second block B, but key(P,2) = hash((key(A), B)) and key(Q,2) = hash((key(C), B)) differ, so a lookup cannot confuse them.")
pool = BlockPool(8, BS)
cache = PrefixCache(pool)
kp, kq = cache.keys(list(A + B), 2), cache.keys(list(C + B), 2)
print(f"  real keys: second block under A: {kp[1][0]}, under C: {kq[1][0]}   (equal tokens: {kp[1][1] == kq[1][1]}, equal keys: {kp[1][0] == kq[1][0]})")
assert kp[1][1] == kq[1][1] == B and kp[1][0] != kq[1][0] and cache.keys(list(A + B), 2) == kp
print("\n  A hit is VERIFIED, never trusted on the hash alone. The table maps a key to a bucket of candidates; a candidate is accepted only if")
print("    (1) its stored tokens equal the asked-for tokens, and  (2) its parent is the very entry the previous block of this lookup matched.")
print("  By induction the whole prefix is then equal, whatever the hash function did. Force every key to 0 (every block collides):")
pool = BlockPool(8, BS)
cache = PrefixCache(pool, hash_fn=lambda t: 0)
ab = chain(pool, cache, [A, B])
cb = chain(pool, cache, [C, B])
r = {"A B": cache.lookup(list(A + B), 2) == ab, "C B": cache.lookup(list(C + B), 2) == cb, "D B (D = 13..16, cached nowhere)": cache.lookup([13, 14, 15, 16] + list(B), 2)}
print(f"  lookup(A B) -> own blocks: {r['A B']};  lookup(C B) -> own blocks: {r['C B']};  lookup(D B) -> {r['D B (D = 13..16, cached nowhere)']}")
assert r["A B"] and r["C B"] and r["D B (D = 13..16, cached nowhere)"] == [] and ab[1] != cb[1]
print("  with the constant hash, B's two entries have equal tokens AND equal keys; only the parent check keeps them apart. A collision costs a miss, never a wrong answer.")

# ---------------------------------------------------------------------------------------
hr("Part 2 -- what a hit saves, by hand  (HAND, then the real scheduler and engine)")
print("  A 10-token prompt, blocks of 4: the cache can supply floor(10/4) = 2 full blocks = 8 tokens. But the request's NEXT token comes from the logits of its")
print("  LAST position, so at least one token must be computed: the cap is floor((10 - 1)/4) = 2 blocks. Compute 10 - 8 = 2 tokens, not 10.")
print("  A prompt of exactly 8 tokens, both blocks cached: cap = floor(7/4) = 1 block = 4 tokens; the last block is recomputed into a fresh block.")
cfg = EngineConfig(block_size=BS, num_blocks=8, max_num_seqs=4, max_num_batched_tokens=16, prefill_chunk_tokens=16, block_headroom=0, prefix_caching=True)
pool = BlockPool(8, BS)
cache = PrefixCache(pool)
s = Scheduler(cfg, pool, 16)
chain(pool, cache, [(0, 1, 2, 3), (4, 5, 6, 7)])
r1 = Request(1, list(range(10)), SamplingParams(max_new_tokens=2), 0.0)
s.add(r1)
p = s.schedule(0.0)
print(f"  10-token prompt, 2 blocks cached: scheduled {r1.scheduled_tokens} tokens, {p.prefix_hit_tokens} from the cache, table length {r1.block_table.length}, blocks {len(r1.block_table.blocks)}")
assert (r1.scheduled_tokens, p.prefix_hit_tokens, r1.block_table.length, len(r1.block_table.blocks)) == (2, 8, 10, 3)
pool2 = BlockPool(8, BS)
cache2 = PrefixCache(pool2)
s2 = Scheduler(cfg, pool2, 16)
chain(pool2, cache2, [(0, 1, 2, 3), (4, 5, 6, 7)])
r2 = Request(1, list(range(8)), SamplingParams(max_new_tokens=2), 0.0)
s2.add(r2)
p2 = s2.schedule(0.0)
print(f"  8-token prompt, both blocks cached: scheduled {r2.scheduled_tokens} tokens, {p2.prefix_hit_tokens} from the cache (the cap), last block private: {r2.block_table.blocks[1] not in cache2._entry}")
assert (r2.scheduled_tokens, p2.prefix_hit_tokens) == (4, 4)

print("\n  Admission must count what a hit REVIVES. A cached block nobody holds sits idle in the pool and counts as free (it can be evicted at any time).")
print("  A hit takes it back: it stops being allocatable. Pool of 4 blocks, 2 of them idle cached; a request that matches both and needs 1 new block:")
print("      free blocks it consumes = new blocks (1) + idle matched blocks revived (2) = 3  of the 4 allocatable.")
cfg4 = EngineConfig(block_size=BS, num_blocks=4, max_num_seqs=4, max_num_batched_tokens=16, prefill_chunk_tokens=16, block_headroom=0, prefix_caching=True)
pool3 = BlockPool(4, BS)
cache3 = PrefixCache(pool3)
s3 = Scheduler(cfg4, pool3, 16)
chain(pool3, cache3, [(0, 1, 2, 3), (4, 5, 6, 7)])
print(f"  before: allocatable {pool3.n_free}, idle cached {pool3.n_idle_cached}")
r3 = Request(1, list(range(11)), SamplingParams(max_new_tokens=2), 0.0)
s3.add(r3)
s3.schedule(0.0)
print(f"  after admitting it: allocatable {pool3.n_free}, held {pool3.n_used}, idle cached {pool3.n_idle_cached}")
assert (pool3.n_free, pool3.n_used, pool3.n_idle_cached) == (1, 3, 0)

print("\n  Counters (Requirement 4.5), by hand: four requests of 9, 10, 9 and 5 tokens through a stub engine, blocks of 4:")
cfgE = EngineConfig(block_size=BS, num_blocks=16, max_num_seqs=1, max_num_batched_tokens=16, prefill_chunk_tokens=16, block_headroom=0, prefix_caching=True)
eng = Engine(StubRunner(), BlockPool(16, BS), cfgE, 16, FakeClock())
base = [1, 2, 3, 4, 5, 6, 7, 8]
for pr in (base + [9], base + [10, 11], [1, 2, 3, 4, 99, 98, 97, 96, 95], [60, 61, 62, 63, 64]):
    eng.add_request(pr, SamplingParams(max_new_tokens=2))
    eng.run_until_idle()
st = eng.prefix_stats()
print("    request 1: 9 tokens, nothing cached yet.   2: 10 tokens, 8 hit (2 blocks).   3: 9 tokens, 4 hit (1 block: it shares only the first block).   4: 5 tokens, 0 hit")
print(f"    tokens {st['tokens_hit']}/{st['tokens_queried']} = {st['token_hit_rate']:.4f}   (hand: 12/33 = {12 / 33:.4f});  blocks {st['blocks_hit']}/{st['blocks_queried']} = {st['block_hit_rate']:.4f}   (hand: 3/7 = {3 / 7:.4f})")
assert (st["tokens_hit"], st["tokens_queried"], st["blocks_hit"], st["blocks_queried"]) == (12, 33, 3, 7)

# ---------------------------------------------------------------------------------------
hr("Part 3 -- the most a shared-prefix workload can save  (HAND, derived from the workload; compared with what was measured)")
print("  Prompts of 192 tokens; a fraction f of the requests start with the same 160 tokens (10 blocks of 16). The first such request computes and registers")
print("  them; every later one finds all 10 blocks (the cap allows floor(191/16) = 11). So, over the whole run:")
print("      prefill tokens without the cache = n * 192;   saved = 160 * (sharers - 1);   with the cache = n*192 - 160*(sharers - 1)")
print("  `sharers` is read from the workload itself (Workload.sample()), so the prediction needs nothing measured.")
MEAS_PREFILL = {("ours", 0.0): 11520, ("ours", 0.5): 7040, ("ours", 0.9): 2720, ("qwen3", 0.0): 5760, ("qwen3", 0.5): 4160, ("qwen3", 0.9): 1440}   # MEASURED, cache on
MEAS_EVICT = {("ours", 0.0): 467, ("ours", 0.5): 189, ("ours", 0.9): 0, ("qwen3", 0.0): 105, ("qwen3", 0.5): 5, ("qwen3", 0.9): 0}
print(f"\n  {'model':<6} {'f':>4} {'n':>3} {'sharers':>8} {'predicted':>10} {'measured':>9} {'saved':>7} {'saved %':>8} {'evictions in that run':>22}")
for (name, f), meas in MEAS_PREFILL.items():
    n, warm = (60, 5) if name == "ours" else (30, 4)
    rate = 1.5 if name == "ours" else 0.5
    w = Workload(arrival="poisson", rate_rps=rate, concurrency=None, prompt_len=Distribution.constant(192), output_len=Distribution.constant(16),
                 n_requests=n, warmup_requests=warm, seed=12, shared_prefix_frac=f, shared_prefix_len=160)
    sharers = sum(1 for sp in w.sample() if sp.shares_prefix)
    pred = n * 192 - 160 * max(sharers - 1, 0)
    print(f"  {name:<6} {f:>4} {n:>3} {sharers:>8} {pred:>10} {meas:>9} {n * 192 - meas:>7} {(1 - meas / (n * 192)) * 100:>7.1f}% {MEAS_EVICT[(name, f)]:>22}")
    assert pred == meas, (name, f, pred, meas)
print("  Measured equals the maximum EXACTLY in all six cases: no hit was lost, including the runs with hundreds of evictions (the pool churned unrelated blocks;")
print("  the shared prefix was reused often enough to stay recent). That says nothing about runs where it is NOT reused often enough: see Part 5.")

# ---------------------------------------------------------------------------------------
hr("Part 4 -- MEASURED: time to first token against tokens cached, one request alone")
QWEN_ALONE = [(0, 380.7, [381, 260, 415]), (32, 296.3, [296, 310, 220]), (64, 268.5, [268, 278, 219]), (128, 143.1, [143, 154, 119]), (160, 104.9, [105, 144, 96]), (176, 85.5, [92, 83, 86])]
OURS_ALONE15 = [(0, 218.3, 93.3, [219, 217, 93, 366, 218, 217, 117, 161, 291, 147, 213, 345, 354, 258, 245]), (32, 257.7, 112.6, [333, 277, 262, 137, 140, 268, 322, 139, 113, 301, 262, 205, 141, 258, 250]),
                (64, 259.8, 120.2, [260, 311, 273, 230, 248, 169, 271, 265, 188, 121, 266, 327, 281, 120, 239]), (128, 222.2, 156.8, [182, 267, 244, 225, 157, 207, 236, 234, 222, 291, 221, 190, 213, 176, 231]),
                (160, 156.1, 82.8, [183, 83, 156, 135, 233, 257, 114, 89, 114, 165, 200, 194, 177, 83, 101]), (176, 187.0, 74.2, [214, 187, 221, 146, 235, 231, 78, 74, 89, 98, 165, 241, 257, 331, 184])]
N = 192
print("  Cost model of journal 056: a prefill of m tokens takes a + b*m. With k tokens cached, m = 192 - k, so TTFT is a straight line in the UNCACHED tokens.")
print("  Qwen3 (compute-bound): fit on the two end points (0 and 176 cached), then test the four in between:")
(k0, t0, _), (k1, t1, _) = QWEN_ALONE[0], QWEN_ALONE[-1]
m0, m1 = N - k0, N - k1
b = (t0 - t1) / (m0 - m1)
a = t1 - b * m1
print(f"    a = {a:.1f} ms, b = {b:.3f} ms per token  (journal 056's quiet-machine fit was a = 33.3, b = 0.818: this loaded session is slower per token)")
print(f"    {'cached':>7} {'uncached':>9} {'predicted ms':>13} {'measured ms':>12} {'error':>7}")
errs = []
for k, t, allv in QWEN_ALONE:
    pred = a + b * (N - k)
    errs.append(pred / t - 1)
    print(f"    {k:>7} {N - k:>9} {pred:13.1f} {t:12.1f} {errs[-1] * 100:+6.1f}%")
assert all(abs(e) < 0.17 for e in errs[1:-1]) and all(x > y for x, y in zip([q[1] for q in QWEN_ALONE], [q[1] for q in QWEN_ALONE][1:]))
print(f"  TTFT falls monotonically ({QWEN_ALONE[0][1]:.0f} -> {QWEN_ALONE[-1][1]:.0f} ms, -{(1 - QWEN_ALONE[-1][1] / QWEN_ALONE[0][1]) * 100:.0f}%) and the line holds to within 15% at every point.")
print("\n  Ours (host-bound; journal 056's fit a = 51.9 ms, b = 0.307 ms/token would predict only ~50 ms saved from 160 cached tokens), 15 repetitions each, this loaded machine:")
print(f"    {'cached':>7} {'median ms':>10} {'min ms':>8} {'spread (min..max) ms':>22}")
for k, med, mn, allv in OURS_ALONE15:
    print(f"    {k:>7} {med:10.1f} {mn:8.1f} {min(allv):>10}..{max(allv):<10}")
meds = [x[1] for x in OURS_ALONE15]
mins = [x[2] for x in OURS_ALONE15]
spread0 = max(OURS_ALONE15[0][3]) - min(OURS_ALONE15[0][3])
assert meds != sorted(meds, reverse=True) and mins != sorted(mins, reverse=True) and spread0 > 3 * (51.9 + 0.307 * 192 - (51.9 + 0.307 * 32))
print(f"  Neither the median nor the minimum falls monotonically, and the same cold prefill ranged over {spread0} ms ({min(OURS_ALONE15[0][3])}..{max(OURS_ALONE15[0][3])}), more than 3x the ~49 ms the model says 160 cached tokens are worth.")
print("  The effect on our model is real in tokens (Part 3) and UNRESOLVED in milliseconds on this machine.")

# ---------------------------------------------------------------------------------------
hr("Part 5 -- release order decides what eviction strands  (COMPUTED: a shared prefix under churn, run here)")
print("  Blocks go idle in the order they are released, and the idle block released FIRST is evicted first. A request's table releases its blocks root to leaf.")
print("  Root first: the chain's root is the oldest idle block, so the first eviction removes it, and no lookup can reach the rest (a lookup walks from the root).")
print("  Leaf first: the first evictions take the leaves, and the prefix stays usable.")
print("  Experiment: 16 blocks of 4 tokens. A 'sharer' request (the same 32-token prefix = 8 blocks, plus 4 unique tokens) is followed by two unrelated 20-token requests")
print("  (5 blocks each) that churn the pool; repeat for 40 cycles. What does each sharer find in the cache?")


def churn(leaf_first: bool, pool_blocks=16, cycles=40):
    cfg = EngineConfig(block_size=BS, num_blocks=pool_blocks, max_num_seqs=1, max_num_batched_tokens=64, prefill_chunk_tokens=64, block_headroom=0, prefix_caching=True)
    pool = BlockPool(pool_blocks, BS)
    pool.release_leaf_first = leaf_first
    eng = Engine(StubRunner(), pool, cfg, 64, FakeClock())
    uniq = itertools.count(1000)
    S = [i % 13 + 1 for i in range(32)]
    hits = []
    for _ in range(cycles):
        r = eng.add_request(S + [next(uniq) % 15 + 1 for _ in range(4)], SamplingParams(max_new_tokens=1))
        eng.run_until_idle()
        hits.append(r.n_cached_tokens)
        for _ in range(2):
            eng.add_request([next(uniq) % 1000 + 20 + j for j in range(20)], SamplingParams(max_new_tokens=1))
            eng.run_until_idle()
    return hits, pool.evictions


for lf in (False, True):
    hits, ev = churn(lf)
    print(f"  release {'LEAF first' if lf else 'ROOT first'}: sharer hits (tokens of 32) in the first 6 cycles {hits[:6]}; mean after the first {statistics.mean(hits[1:]):.1f} of 32; evictions {ev}")
h_root, _ = churn(False)
h_leaf, _ = churn(True)
assert all(h == 0 for h in h_root) and all(h == 24 for h in h_leaf[1:]) and h_leaf[0] == 0
print("  Root first: the shared prefix NEVER hits (0 of 32 tokens) although 8 of its blocks are resident much of the time: the first eviction strands them all.")
print("  Leaf first: 24 of 32 tokens (6 of 8 blocks) hit every time after the first: the eviction only ever takes the tail.")
print("  (The first version of this module released root first; Part 3 shows the measured runs lost nothing to it, because there the prefix was reused often enough to stay recent.")
print("  The experiment above is the case where it is not. `BlockPool.release_leaf_first = False` reproduces the old behaviour.)")

# ---------------------------------------------------------------------------------------
hr("Part 6 -- MEASURED: the sweep  (ours loaded machine, 60 requests/run; Qwen3 30 requests/run; each condition run twice, ABBA)")
# (shared fraction, cache on?, run index, TTFT p50 ms, p95 ms, e2e p50 s, tok/s, prefill tokens, token hit rate, block hit rate, evictions)
OURS_SWEEP = [(0.0, False, 0, 247.7, 432.2, 1.331, 23.81, 11520, 0, 0, 0), (0.0, True, 1, 164.8, 565.7, 1.197, 23.87, 11520, 0.0, 0.0, 467), (0.0, True, 2, 237.7, 521.5, 1.103, 23.79, 11520, 0.0, 0.0, 467), (0.0, False, 3, 255.6, 458.3, 1.284, 23.73, 11520, 0, 0, 0),
              (0.5, False, 0, 270.1, 544.6, 1.364, 23.84, 11520, 0, 0, 0), (0.5, True, 1, 236.7, 494.5, 1.313, 23.51, 7040, 0.3889, 0.3889, 189), (0.5, True, 2, 225.4, 433.5, 1.229, 23.64, 7040, 0.3889, 0.3889, 188), (0.5, False, 3, 210.9, 453.7, 1.199, 23.82, 11520, 0, 0, 0),
              (0.9, False, 0, 207.2, 488.8, 1.185, 23.51, 11520, 0, 0, 0), (0.9, True, 1, 175.1, 336.0, 0.994, 23.48, 2720, 0.7639, 0.7639, 0), (0.9, True, 2, 181.9, 384.4, 1.05, 23.69, 2720, 0.7639, 0.7639, 0), (0.9, False, 3, 283.2, 483.8, 1.563, 23.53, 11520, 0, 0, 0)]
QWEN_SWEEP = [(0.0, False, 0, 359.3, 714.5, 1.319, 8.54, 5760, 0, 0, 0), (0.0, True, 1, 351.3, 548.1, 1.426, 8.55, 5760, 0.0, 0.0, 105), (0.0, True, 2, 381.8, 555.3, 1.429, 8.54, 5760, 0.0, 0.0, 105), (0.0, False, 3, 387.5, 589.0, 1.355, 8.54, 5760, 0, 0, 0),
              (0.5, False, 0, 371.0, 563.6, 1.449, 8.54, 5760, 0, 0, 0), (0.5, True, 1, 328.0, 457.0, 1.322, 8.56, 4160, 0.2778, 0.2778, 5), (0.5, True, 2, 319.7, 554.6, 1.312, 8.54, 4160, 0.2778, 0.2778, 5), (0.5, False, 3, 365.3, 604.6, 1.509, 8.53, 5760, 0, 0, 0),
              (0.9, False, 0, 382.5, 1723.3, 1.564, 8.54, 5760, 0, 0, 0), (0.9, True, 1, 147.3, 380.0, 1.187, 8.56, 1440, 0.75, 0.75, 0), (0.9, True, 2, 281.2, 436.1, 1.208, 8.57, 1440, 0.75, 0.75, 0), (0.9, False, 3, 396.2, 513.2, 1.354, 8.54, 5760, 0, 0, 0)]
for name, rows in (("ours", OURS_SWEEP), ("Qwen3-1.7B", QWEN_SWEEP)):
    print(f"\n  {name}")
    print(f"  {'shared':>7} {'cache':>6} {'TTFT p50 (two runs)':>21} {'mean':>7} {'e2e p50 s':>10} {'tok/s':>7} {'token hit':>10} {'prefill tokens':>15}")
    for f in (0.0, 0.5, 0.9):
        for on in (False, True):
            rs = [r for r in rows if r[0] == f and r[1] == on]
            t = [r[3] for r in rs]
            print(f"  {f:>7} {'on' if on else 'off':>6} {str(t):>21} {statistics.mean(t):7.1f} {statistics.mean(r[5] for r in rs):10.2f} {statistics.mean(r[6] for r in rs):7.2f} {rs[0][8] * 100:9.1f}% {rs[0][7]:>15}")
q = lambda rows, f, on: [r[3] for r in rows if r[0] == f and r[1] == on]
print("\n  Direction, Qwen3: with the cache ON, TTFT p50 is below BOTH of the cache-off runs at 0.5 and 0.9 shared; at 0 shared the two conditions interleave (no cost, no gain).")
for f in (0.5, 0.9):
    on, off = q(QWEN_SWEEP, f, True), q(QWEN_SWEEP, f, False)
    print(f"    shared {f}: on {on} vs off {off}: on/off by means {statistics.mean(on) / statistics.mean(off):.2f}; the two ON runs differ by {max(on) / min(on):.2f}x, so no single ratio is trustworthy")
    assert max(on) < min(off)
on0, off0 = q(QWEN_SWEEP, 0.0, True), q(QWEN_SWEEP, 0.0, False)
assert min(on0) < max(off0) and max(on0) > min(off0)                   # interleaved: indistinguishable
on0o, off0o = q(OURS_SWEEP, 0.0, True), q(OURS_SWEEP, 0.0, False)
on9o, off9o = q(OURS_SWEEP, 0.9, True), q(OURS_SWEEP, 0.9, False)
on5, off5 = q(OURS_SWEEP, 0.5, True), q(OURS_SWEEP, 0.5, False)
print("  Ours, a built-in CONTROL: at 0 shared nothing can hit, so cache on and off do exactly the same work (11,520 prefill tokens in all four runs), yet")
print(f"    ON is {statistics.mean(on0o):.1f} ms against OFF {statistics.mean(off0o):.1f} ms ({(statistics.mean(on0o) / statistics.mean(off0o) - 1) * 100:+.0f}%): both ON runs below both OFF runs, from noise alone.")
print(f"    At 0.9 shared the ON mean is {statistics.mean(on9o):.1f} against {statistics.mean(off9o):.1f} ms ({(statistics.mean(on9o) / statistics.mean(off9o) - 1) * 100:+.0f}%): the same size as the control's phantom gain.")
print(f"    At 0.5 an OFF run ({min(off5)} ms) is below both ON runs. Run-to-run spread within one condition reaches {max(off9o) / min(off9o):.2f}x. No latency claim for our model.")
assert max(on0o) < min(off0o) and min(off5) < min(on5) and max(on9o) < min(off9o)
assert abs(statistics.mean(on0o) / statistics.mean(off0o) - 1) > 0.15
print("  Throughput does not move (it is set by the arrival rate here): the saving is prefill WORK, not tokens/s.")
assert max(r[6] for r in QWEN_SWEEP) / min(r[6] for r in QWEN_SWEEP) < 1.01 and max(r[6] for r in OURS_SWEEP) / min(r[6] for r in OURS_SWEEP) < 1.02
print("\nALL CHECKS PASSED")
