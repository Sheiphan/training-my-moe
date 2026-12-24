# 057 — Prefix caching: sharing KV blocks between requests, and the eviction order I got wrong

**Type:** implementation + experiment (task 12 of `.kiro/specs/inference-engineering/`; follow-up to [056](056-chunked-prefill.md)) · **Date:** 2026-11-26

> **Full derivation:** [`docs/math/inference-engineering/057-prefix-caching.md`](../../docs/math/inference-engineering/057-prefix-caching.md) — chained block keys, what a hit saves (the cap that leaves one token to compute), the exact maximum a
> shared-prefix workload can save, the eviction-order experiment, and the measurements.
> Reproduced by [`verify_057_prefix_caching.py`](../../docs/math/inference-engineering/verify_057_prefix_caching.py).

## TL;DR

- **What was built.** [`qwenmoe/infer/prefix_cache.py`](../../qwenmoe/infer/prefix_cache.py): chained block hashes, hits **verified** against stored token ids and the parent entry, reference counts, copy-on-write, an LRU
  of idle blocks, hit-rate counters. `EngineConfig(prefix_caching=True)`, off by default. A hit hands the new request the cached blocks and computes only the rest.
- **Correct.** Under greedy decoding every request equals `generate()` alone with the cache on, with **every hash forced to collide**, with tight pools and preemptions, in both chunked and unchunked mode. A cached block is
  never mutated by the requests that share it (its keys and values are compared with `torch.equal` before and after). 19 planted bugs: 18 caught, 1 equivalent (one of the 18, the old release-order default, only after I added a test for it).
- **The saving is exact, and it is work, not time.** For a workload where a fraction $f$ of requests share a 160-token prefix, prefill tokens fall by exactly $160\,(s-1)$ for $s$ sharers: **−39% and −76% on our
  model, −28% and −75% on Qwen3** (f = 0.5 and 0.9), and the measured totals equal that maximum to the token in all six runs.
- **Qwen3 shows it in time.** Alone, TTFT falls monotonically with tokens cached, 381 → 86 ms (−78%), along the straight line journal 056's cost model predicts (within 16% at every point). Under load, cache-ON runs are below both
  cache-OFF runs at 0.5 and 0.9 shared; one setting varied 1.9× between two identical runs, so I trust the direction, not a ratio.
- **Our model: no latency claim.** On this loaded machine the same cold prefill ranged 93–366 ms across 15 repetitions, and a control where the cache can never hit (identical work, 11,520 prefill tokens in all four runs) came out
  **20% "faster" with the cache on, from noise alone**. The 27% I measured at 0.9 shared is the same size, so it proves nothing.
- **A design flaw I found, measured and fixed.** `BlockTable.free` released a chain's blocks root first, so the chain's *root* was the oldest idle block and the first eviction stranded the whole chain. In a deterministic churn
  experiment a shared prefix **never hit** (0 of 32 tokens); releasing leaf first it hits 24 of 32 every time. Leaf first is now the default; the old order is selectable to measure it. The measured sweeps used the old order
  and lost nothing to it (their hits equal the maximum), but only because their prefix was reused often enough.
- **Tests:** 1046 passed, 2 skipped (+49 over 997).

## The question

Many prompts begin the same way: a system prompt, a few-shot preamble, the earlier turns of a chat. The keys and values for those tokens are already in memory, in blocks another request filled. Can a new request take
those blocks instead of computing them, without changing a single output token, and how much does that save?

## Terms

| Term | Meaning |
|---|---|
| **Prefix caching** | requests with the same leading tokens share the KV blocks those tokens fill |
| **Chained key** | a block's key is `hash((parent_key, tokens))`, so it depends on every token before it |
| **Verified hit** | a candidate block is accepted only if its stored tokens equal the asked-for ones and its parent is the entry the previous block matched |
| **Idle cached block** | a registered block nobody holds: still valid, reclaimable at any time |
| **Copy-on-write** | before writing into a block that is shared or registered, copy it and write the copy |
| **Strand** | a cached block whose ancestor was evicted: resident, but no lookup can reach it |

```mermaid
flowchart TD
    NEW["new request, tokens t"] --> LOOK["lookup: walk full blocks of t<br/>verify tokens + parent at each step"]
    LOOK -->|"longest verified prefix<br/>(capped: 1 token must be computed)"| ADOPT["adopt those blocks<br/>(refcount + 1, revive if idle)"]
    ADOPT --> COMP["compute only the rest<br/>(a prefill starting at token k)"]
    COMP --> REG["when a block fills:<br/>register it (key, tokens, parent)"]
    REG --> POOL[("BlockPool")]
    POOL -->|"released: idle but resident"| LRU["idle LRU"]
    LRU -->|"pool needs a block"| EVICT["evict the oldest idle block<br/>entry removed"]
```

## How it works

- **Registration.** After a forward pass, every full block of a request whose keys and values are written is registered ([`Engine._register_blocks`](../../qwenmoe/infer/engine.py)), generated tokens included. A block whose
  parent is not registered, or that duplicates an existing entry, is skipped.
- **Lookup at admission** ([`Scheduler._match_prefix`](../../qwenmoe/infer/scheduler.py#L184)): the longest verified prefix, capped so at least one token is computed (the next token comes from the last position's logits).
  Admission counts the idle blocks a hit revives, because a revived block stops being allocatable.
- **The runner needs no new code**: task 11 already made a prefill start at any token (`num_computed_tokens`), attending to blocks that are already stored.
- **Immutability.** Only full blocks are shared, and nobody appends to a full block. If a table is rolled back into a registered or shared block, [`BlockTable.extend`](../../qwenmoe/infer/paged_cache.py#L199) copies it first (one block more).
- **Eviction.** A registered block released by its last holder stays resident in an LRU of idle blocks; `allocate` takes the free list first and then evicts the oldest idle block, telling the cache. Only blocks nobody holds can be reclaimed.
- **Preemption gets cheaper.** An evicted request's full blocks stay resident, so on re-admission they are hits.

## Part A — our 300M MoE

**Exact accounting** (math doc Part 3): prompts of 192 tokens, 60 requests per run; the prefix is 160 tokens (10 blocks of 16).

| shared | sharers | prefill tokens, cache off | cache on | saved |
|---|---|---|---|---|
| 0 | 0 | 11,520 | 11,520 | 0% |
| 0.5 | 29 | 11,520 | 7,040 | 38.9% |
| 0.9 | 56 | 11,520 | 2,720 | 76.4% |

$11520-160\,(29-1)=7040$ and $11520-160\,(56-1)=2720$: the measured totals equal the maximum the workload allows, exactly. (At 0 shared there were 467 evictions of unrelated blocks and nothing to hit.)

**Time: unresolved.** The alone-TTFT curve (15 repetitions per point) is not monotone in cached tokens; the same cold prefill spans 93–366 ms against the ~49 ms the cost model says 160 cached tokens are worth. In the sweep, the control
at 0 shared shows cache ON 20% below OFF with identical work. I make no latency claim for this model on this machine; the work saved is real and exact, and on a quiet machine journal 056's model puts it near 50 ms of a
~110 ms prefill.

## Part B — Qwen3-1.7B

(30 requests per run, 512-token context cap, 0.5 req/s; the same exact accounting: 5,760 → 4,160 → 1,440 prefill tokens, −28% and −75%.)

- **Alone:** TTFT 380.7 / 296.3 / 268.5 / 143.1 / 104.9 / 85.5 ms for 0 / 32 / 64 / 128 / 160 / 176 cached tokens. Fitted on the end points, a = 58.7 ms and b = 1.677 ms per token (this loaded session is about 2× slower per token than
  journal 056's quiet one); the four points between are within 16% of the line. A prefill's cost is a straight line in the *uncached* tokens, so a hit's value is predictable.
- **Under load (cache off, on, on, off):** TTFT p50 at 0.5 shared: on 328.0 and 319.7 ms against off 371.0 and 365.3. At 0.9: on 147.3 and 281.2 against off 382.5 and 396.2. At 0 shared the conditions interleave (351.3/381.8 on, 359.3/387.5 off):
  no cost when nothing can hit. Throughput is unchanged (the arrival rate sets it).

### What carries over, and what does not

- **Carries over:** the correctness argument, the cap, the exact token accounting (it follows from the workload, not the model).
- **Does not carry over:** whether it shows up as time. Qwen3's compute-bound prefill makes it visible; ours is host-bound, so 160 saved tokens are worth only ~50 ms, below this machine's noise.
- **Not applicable:** nothing here depends on experts.

## What went wrong along the way

1. **The eviction order was backwards.** `BlockTable.free` released blocks root first, which makes the root the oldest idle block, so the first eviction strands every descendant. I noticed it while writing the failure-modes
   section, not from a test. A deterministic churn experiment (no model) shows the damage: a shared prefix **never** hits (0/32 tokens) with root-first release and hits 24/32 every time with leaf-first. Leaf first is now the default.
   I then checked whether it had affected the measurements I had already taken: it had not, because their measured prefill totals equal the theoretical maximum exactly; the prefix was reused often enough to stay recent.
2. **My claim that two conditions "interleave" was wrong for our model.** The verify script's first draft said so; the data show the ON runs below both OFF runs at 0 shared, which is a *control* for noise. I rewrote the
   analysis around it.
3. **My tests did not protect the very fix I had just made.** Re-running the mutation suite on the final code, "release order is root first again" survived all 47 tests: the release-order test set the
   attribute explicitly, so it never checked the default. I added the churn experiment as a test (the default keeps a shared prefix alive under churn; the old order never hits) and the planted bug now fails two tests.
   The other survivor, "preemption does not reset `n_registered_blocks`", is an equivalent mutant: admission always reassigns the field.
4. **A scenario error again.** My first copy-on-write assertion compared tensors of different shapes and my block-count arithmetic was muddled (after the copy the old block goes idle and the new one is held, so `n_used` is unchanged).
5. **A machine too loaded for our model's timings** (load average 5–7: a browser and the window server competing). I re-ran the alone curve with 15 repetitions and the minimum as an estimator, and it was still not monotone.

## Tests

`uv run pytest -q`: **1046 passed, 2 skipped** (+49 over 997). New: [`tests/test_prefix_cache.py`](../../tests/test_prefix_cache.py) (49): chained keys and lookup (longest verified prefix, the cap, no side effects); registration refusals; **forced
collisions** never return a block with other tokens and never splice a block onto the wrong parent; idle blocks resident and counted as free; LRU order follows release time; only idle blocks are reclaimed; a hit revives and protects a
block; leaf-first release keeps a prefix usable after an eviction and the old order is selectable; descendants of an evicted parent are unreachable but never misleading; copy-on-write (original untouched, prefix copied,
all or nothing, shared-but-unregistered copied); exact admission schedules (only the uncached remainder computed, at least one token always computed, shared blocks refcounted, idle blocks a hit revives, a preempted
request finds its own blocks, chunked admission); exact hit-rate counters; **cache off is task 10's engine exactly**; the `generate()` oracle for five variants × chunked and unchunked, concurrent shared prefixes, eviction and
preemption, a forced collision through the engine, shared blocks never mutated; and the churn experiment (the default release order keeps a shared prefix alive, the old one never hits); and a seeded random loop of 10 workloads with refcount, leak and registration invariants checked after every iteration. Of 19 planted bugs, 18
fail the tests and 1 is an equivalent mutant.

## Limits

- **No latency claim for our model**; Qwen3's TTFT ratios are rough (two identical runs differed by 1.9×), one loaded machine, 30–60 requests per run, p50 and p95 only.
- **Exact-match only**, and only full blocks: a shared prefix shorter than a block, or a difference inside a block, hits nothing.
- **Evicting a chain's root strands its descendants** (they stay resident, wasting blocks until evicted in turn) whenever the root is not touched while the leaves are. LRU by release time does not look at depth beyond the leaf-first order.
- **Block size 16 only** in the experiments; a larger block caches fewer, coarser prefixes.
- The first version's root-first release is reproducible with `BlockPool.release_leaf_first = False`.
- Not tested: a cache shared across engines, a persisted cache, or any security question (a hit reveals through latency that another request used the prefix).

## Questions that might come to mind

**Why does a hit still compute one token?** The request's next token is sampled from the logits at its last position, and a cached block provides keys and values, not logits.

**Why include the parent in the key?** A block's keys and values depend on all the earlier tokens, so the same tokens after a different prefix hold different keys and values.

**Is a hash collision dangerous?** Not here: a hit is verified against stored tokens and the parent entry, so a collision is a miss. The tests force every key to collide.

**Can prefix caching change outputs?** Not under greedy decoding: the tests compare every request with `generate()` alone.

## Sources

- Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs.* NeurIPS 2024. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).
- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
