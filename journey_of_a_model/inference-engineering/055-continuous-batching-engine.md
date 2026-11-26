# 055 — The continuous-batching engine: a new batch every iteration, and what it did and did not buy

**Type:** implementation + experiment (task 10 of `.kiro/specs/inference-engineering/`; follow-up to [054](054-paged-kv-cache.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/055-continuous-batching.md`](../../docs/math/inference-engineering/055-continuous-batching.md) — a three-request timeline by hand under
> static and continuous batching, the scheduler's admission and preemption arithmetic, the expected slot waste of a static batch, and the measurements.
> Reproduced by [`verify_055_continuous_batching.py`](../../docs/math/inference-engineering/verify_055_continuous_batching.py).

## TL;DR

- **What was built.** [`request.py`](../../qwenmoe/infer/request.py) (`SamplingParams`, `Request`, `QueueFull`), [`scheduler.py`](../../qwenmoe/infer/scheduler.py) (admission,
  preemption by recompute, cancellation, timeouts; no model inside it), [`engine.py`](../../qwenmoe/infer/engine.py) (`Engine`, `PagedRunner`, per-iteration JSON lines) and
  [`engine_bench.py`](../../qwenmoe/infer/engine_bench.py) (drivers that replay a workload against the engine and against a static-batching server). Whole-prompt prefill only here (chunking came in task 11: [056](056-chunked-prefill.md)).
  Every iteration forms a new batch: finished requests leave, waiting ones join, nothing drains.
- **Correct.** Under greedy decoding every request's tokens equal `generate()` alone, for every positional scheme and MLA, with an ample pool and with a pool tight
  enough to preempt, whatever the arrival order. Preempted requests recompute and finish with the unpreempted tokens. A seeded random loop checks the block invariants after every iteration.
- **Part A, our 300M MoE (60 requests per point, loaded machine, task-3 workload of 64-token prompts and 48 new tokens):**

  | req/s | system | tokens/s | TTFT p50 | TPOT p50 | e2e p50 | e2e p95 |
  |---|---|---|---|---|---|---|
  | 2.4 | baseline (one at a time) | 35.9 | 26.5 s | 25.3 ms | 27.7 s | 48.2 s |
  | 2.4 | static batching | 101.6 | 1.26 s | 45.3 ms | 3.29 s | 4.27 s |
  | 2.4 | **engine** | **106.2** | **0.097 s** | 59.3 ms | **2.86 s** | **3.52 s** |
  | 0.3 | static batching | 14.5 | 0.266 s | 30.5 ms | **1.79 s** | 2.93 s |
  | 0.3 | engine | 14.5 | 0.196 s | 46.0 ms | 2.39 s | 2.95 s |

  The baseline saturates at 0.75 requests/s (it does one thing at a time); the engine at 2.4/s delivers 2.9× that. **Its large, clear win is the first token**
  (TTFT p50 down 1.4× at 0.3/s to 13× at 2.4/s). Throughput is only 0% to +11% over static batching (+4.5% at 2.4/s) on this host-bound machine, per-token latency is **worse**, and
  **at light load the engine's end-to-end p50 is worse than static's** (2.39 s against 1.79 s). At saturation (mixed workload, 4/s) its end-to-end p95 is also worse (5.84 s against 5.00 s).
- **Part B, Qwen3-1.7B** (30 requests per point, 512-token context): the same shape. At 0.8/s TTFT p50 is 0.107 s against static's 0.872 s (8×), TPOT 61.7 against 44.5 ms, end-to-end p50
  3.06 s against 2.81 s.
- **Where the 'engine is slower per token' comes from.** Alone the engine costs what task 8's general path costs (27.2 ms/token against `generate()`'s 25.3 and `generate_batch` B=1's 27.5): the
  paged cache and scheduler add nothing this method resolves. The rest is concurrency: in a closed loop, 16 clients get 291.6 tokens/s (8.3× one client's 35.3) while each token takes 1.9× as long
  (27.5 → 51.7 ms). The engine moves delay from the first token to the later ones.
- **Preemption by recompute is cheap, at this scale, and I cannot resolve how cheap.** Against controls that hold concurrency down with an ample pool, tight pools lost 1.5% and 2.1% of throughput while
  re-prefilling 22% and 29% extra tokens, but the same configurations differed by 6% and 10% between two sessions, so the cost is below the noise. What is clear: a 24-block pool cost 35% of
  throughput through lost concurrency (104 → 68 tokens/s) and TTFT p50 went from 0.16 s to 5.3 s.
- **A real hole in earlier tests, found here.** Planting a bug in `batch.py` (hide each row's first real token in the decode mask) passed all 63 task-8 oracle tests, because at the default init a tiny model's greedy tokens
  barely depend on context. The shared test helper now uses `init_std=0.6`; the same planted bug now fails.
- **Tests:** 952 passed, 2 skipped (+55 over 897).

## The question

Static batching (task 8) forms a batch once. A row that finishes early keeps its slot, and a request that arrives while a batch runs waits for the whole batch. Continuous batching asks the
scheduler to decide again at every iteration. The questions: does it return exactly what `generate()` would, however requests come and go (including when memory runs out and a request is evicted); and
what does it buy on a real workload, measured against both the one-at-a-time baseline and static batching?

## Terms

| Term | Meaning |
|---|---|
| **Iteration** | one scheduling round: plan, prefill the newcomers (one forward), decode everyone else one token (a second forward), sample |
| **Continuous (iteration-level) batching** | the batch is re-formed every iteration |
| **Admission** | moving a request from `waiting` to `running`; needs a sequence slot, token budget and pool blocks, with `block_headroom` spare blocks left |
| **Preemption by recompute** | when the pool is empty, evict the worst unserved running request, free its blocks and requeue it; on return it re-prefills its prompt *and* its generated tokens |
| **Block headroom** | spare blocks kept free after each admission so running requests can grow |
| **TTFT / TPOT** | time to first token / time per output token after the first |
| **Goodput** | the share of requests meeting a stated TTFT and TPOT target |
| **Static server** (here) | takes whatever has arrived, up to a limit, runs it to the slowest row's end, returns all responses together |

```mermaid
flowchart TD
    ARR["arrivals"] --> W["waiting<br/>sorted by (priority, arrival, id)"]
    W -->|"admit: seq slot, token budget,<br/>blocks + headroom (strict FCFS)"| R["running"]
    R -->|"pool empty: evict the WORST<br/>unserved request"| W
    R -->|"stop / length / context"| F["finished"]
    R -->|"cancel / timeout"| A["aborted"]
    F -->|"next iteration:<br/>blocks freed"| POOL[("BlockPool")]
    A --> POOL
    R <-->|"extend / read"| POOL
```

## How it works

- **Layers.** `Scheduler` ([scheduler.py:117](../../qwenmoe/infer/scheduler.py#L117)) decides and touches no model. A `Runner` computes logits; [`PagedRunner`](../../qwenmoe/infer/engine.py#L55) runs the real model
  with every request's keys and values in the shared pool (task 9), re-pointing the paged batch at a different set of block tables each call (`PagedBatch.rebind`, and `begin_step(..., extend=False)` because the
  scheduler already reserved the slots). A stub runner with fixed logits lets the tests assert exact schedules. [`Engine.step`](../../qwenmoe/infer/engine.py#L160) ties them together.
- **Blocks are reserved when the plan is made**, so a forward never allocates and never fails for want of a block.
- **Liveness.** The constructor requires `max_num_batched_tokens ≥ max_seq_len` (a preempted request recomputes everything in one iteration) and a pool that holds one full sequence (so the best request can always
  progress by evicting the rest). The first admission into an empty batch needs no headroom, otherwise a request needing the whole pool could never run.
- **Left-aligned gather, mask from lengths.** A decode forward over rows of different lengths gets keys left-padded to the longest and a mask built from each row's length. RoPE and ALiBi depend only on position
  *differences* and attention derives key positions from the query position, so no per-row constant shift can change the output.
- **Statistics.** Each iteration appends one JSON object: running, waiting, prefill and decode tokens, blocks used, fragmentation, preemptions (Requirement 5.7).

## Part A — our 300M MoE

**The timeline by hand** (math doc Part 1): A (6 new tokens), B (2), C (2, arrives at t=1), two slots. Continuous: C's first token at t=2 (TTFT 1); static: at t=6 (TTFT 5), B returns at 6 instead of 1,
and the static server computes 23 slots for 19 real ones (B's slot idle for four decode steps). The real engine and the real `generate_batch` reproduce these counts.

**The sweep** (math doc Part 4), task-3 workload and a mixed one (prompts 32–96, outputs 8–48) at four rates each:

- The baseline's capacity is 0.75 requests/s: at 1.2/s and 2.4/s it delivers 36.0 and 35.9 tokens/s and its TTFT p50 is 13.9 s and 26.5 s.
- Static batching and the engine both keep up through 1.2/s and diverge in the first token: TTFT p50 0.908 → 0.085 s at 1.2/s.
- On the mixed workload static batching **wastes slots**: 4.1%, 10.0%, 22.8% and 30.9% at 0.5, 1, 2 and 4 req/s (0% on the constant-length task-3 workload). The expected-maximum formula of doc 053 predicts
  1.8%, 5.0%, 21.7% and 30.8% for the batch sizes seen: within 1.2 points at the two high rates, 2–5 points low at the two low ones, which I did not investigate.
- **Only near saturation does the engine's throughput gap show** (+4.5% over static at 2.4/s, +11% on the mixed workload at 4/s; 0–2% below that). On this machine a decode step barely grows with the batch (task 8), so there is
  little left for continuous batching to recover once static batching already has a full batch.

**Overhead alone and scaling with concurrency** (quiet machine, math doc Part 5): see TL;DR. The engine's tokens/s equals running/TPOT within 8% at every concurrency, which is a closed-loop identity and a check
on the measurement.

**Preemption** (math doc Part 6): 13 and 15 preemptions at 40 and 24 blocks; 793 and 1038 tokens recomputed. A preempted request restarts with its prompt plus what it had generated (9 tokens for the worked
example: 7 + 2), one more than the 8 tokens of cache it lost, because the re-prefill also samples the next token.

## Part B — Qwen3-1.7B

| req/s | system | tokens/s | TTFT p50 | TPOT p50 | e2e p50 | e2e p95 |
|---|---|---|---|---|---|---|
| 0.8 | baseline | 22.5 | 15.3 s | 39.1 ms | 17.1 s | 24.1 s |
| 0.8 | static | 36.2 | 0.872 s | 44.5 ms | 2.81 s | 4.29 s |
| 0.8 | engine | 37.3 | 0.107 s | 61.7 ms | 3.06 s | 3.89 s |

(Dense, so no experts to evict; 512-token context cap and at most 8 sequences to fit memory; one machine state.) The baseline delivers 22.5 of the offered 38.9 tokens/s (0.47 of 0.81 requests/s, so it has saturated);
the engine keeps up (96%). Same shape as Part A, slower tokens: first-token latency 8× lower, per-token latency higher.

### What carries over, and what does not

- **Carries over:** the scheduler, preemption and the whole accounting (a model-independent schedule), the first-token win, the per-token cost of concurrency, the light-load end-to-end loss.
- **Does not carry over:** the absolute times, and the closed-loop concurrency table (measured on our model only).
- **Not applicable:** nothing here depends on experts, so Part B runs the same engine as Part A. The real model's KV is 11× larger per token (229,376 B against 20,480 B), which is why it was run
  with a 512-token cap and at most 8 sequences.

## What went wrong along the way

1. **The tests could not fail, three ways.** Mutation-checking the first green run (planting 19 distinct bugs one at a time, over two runs) found: (a) with only two running requests, "evict the best remaining request" is indistinguishable
   from "evict the worst" (the fix: a three-request test); (b) "preemption does not stop admission" survived because strict FCFS stops the scan at the evicted request anyway, which masks the rule (the fix: a case where a
   better-ordered waiting request could use the freed space); (c) "decode mask hides each row's oldest token" survived because at the default init (std ~2e-5) a tiny model's logits are nearly flat and greedy tokens
   barely depend on the context. I changed the helper to `init_std=0.6`, and then tested the older task-8 `generate_batch` with the same planted bug: it too had passed all 63 tests. The helper is shared, so that
   weakness is fixed there too (the task 8 oracle was weaker than it looked).
2. **Equivalent mutants, not gaps.** Shifting decode positions by a constant, and ignoring left padding in prefill positions, survived and cannot be caught: RoPE and ALiBi use only position differences, and
   attention derives key positions from the query's (journal 050). Omitting the MoE `token_mask` at prefill also survived: pads reach only the load statistics, never a real token (journal 051).
3. **A mutation script that did not restore the file.** My first run crashed on a bad anchor before restoring `scheduler.py`, leaving a planted bug in place; I caught it from the unexpected "44 passed" and restored it.
   The script now restores in a `finally`.
4. **My own hook replaced the model's output.** In the overhead benchmark a forward hook returned a tuple; a returned value replaces the module's output, so `generate()` got `(None, None)`. Fixed by returning nothing.
5. **A wrong bound in a test.** I asserted a burst of eight 5-token prompts would all prefill in two iterations; the 32-token budget admits six at a time. The test now asserts the requests share iterations.
6. **My explanation of "slower per token" was a guess, then wrong.** I first read the engine's higher TPOT as overhead. Measured alone it costs the same as `generate_batch` B=1; the loaded sweep and concurrency
   explain the rest. Two sentences in my first draft of the verify script's commentary also said the opposite of what its own output showed (the waste prediction is low at *light* load) and were corrected.
7. **Preemption's cost is below the noise.** The controls give −1.5% and −2.1%, but two sessions of the same configuration differ by 6% and 10%. I report it as unresolved.
8. **The machine was loaded** (swap 9–13 GB) for the sweep. The three servers alternate within one workload point, but absolute times belong to that session; the overhead and closed-loop tables are from a quiet one.

## Tests

`uv run pytest -q`: **952 passed, 2 skipped** (+55 over 897). New: [`tests/test_scheduler.py`](../../tests/test_scheduler.py) (19: exact schedules from hand-derived expectations: admission limits, token budget, strict FCFS,
headroom, priorities, decode slots at block boundaries, eviction of the worst of three, no admission after an eviction, cancel, timeout, bounded queue, constructor refusals),
[`tests/test_engine.py`](../../tests/test_engine.py) (27: the exact timeline and per-iteration figures with a stub runner, JSON lines, cancel and timeout with a fake clock, the `generate()` oracle for five variants
with ample and tight pools, arrival-order independence, mid-run arrivals, stop tokens, the context limit, repetition penalty, a sampled request, priority, and a seeded random loop of 8 seeds that checks the block
invariants after every iteration), [`tests/test_engine_bench.py`](../../tests/test_engine_bench.py) (7) and one reachability test in `tests/test_infer_config.py` (the task 9 and 10 config fields move from the
"unwired" ledger to a test that reads them from `scripts/bench_engine.py`'s parser). The scheduler and engine tests were mutation-checked: of 19 planted bugs, 16 fail the tests (three of them only after the fixes in "What went wrong") and 3 are the equivalent mutants described there.

## Limits

- **Whole-prompt prefill.** A long prompt stalls every decode in its iteration, and an iteration with newcomers runs two forwards (task 11 splits prompts into chunks: [056](056-chunked-prefill.md) measures what that buys and costs).
- **Sampled requests are valid but not reproducible** (global random generator); seeds and stop strings are task 13.
- **One machine, one loaded session** for the sweep, 55 measured requests per point: p50 and p95 resolved, p99 not. No confidence intervals; the preemption controls are one run each.
- **No swapping to CPU**, only recompute. When written it did not share prefixes (added in task 12, [057](057-prefix-caching.md)) or speculate (task 14).
- Qwen3 results use a 512-token context cap and at most 8 sequences; nothing was run above that.
- The static server is the simplest sensible one (it does not wait to fill a batch); a better-tuned static server, or one that streams rows as they finish, would narrow some of these gaps.

## Questions that might come to mind

**Why is the engine's per-token latency worse if it is "better batching"?** Because it admits a newcomer immediately and then shares each decode step with everyone. Static batching makes the newcomer wait, which shows up
as TTFT instead. A user watching a stream sees the first token far sooner and the rest a little slower.

**Does continuous batching increase throughput?** Here, a little (+4–11% over a full static batch). Its main effects are on latency under load and on not wasting slots when lengths vary (up to 31% of a static
server's slots in the mixed workload). A device that is more memory-bound than this host-bound laptop would gain more from a bigger batch.

**What happens when the pool runs out?** The scheduler evicts the worst unserved request, frees its blocks and requeues it with its original arrival time; the engine never crashes and never touches another request's cache.

**Why recompute and not swap?** Recompute needs no CPU copy and no extra bookkeeping; swapping is out of scope for the first version.

## Sources

- Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.
  [usenix.org](https://www.usenix.org/conference/osdi22/presentation/yu).
- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
  [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model
  [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
