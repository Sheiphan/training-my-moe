# 054 — The paged KV cache: memory in blocks, and what gathering them back costs

**Type:** implementation + experiment (task 9 of `.kiro/specs/inference-engineering/`; follow-up to [053](053-batched-generation.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/054-paged-kv-cache.md`](../../docs/math/inference-engineering/054-paged-kv-cache.md) — fragmentation by hand (at most
> `b-1` wasted slots per sequence, `(b-1)/2` on average), block-table indexing, the gather layout of a ragged batch, the memory
> table and the cost measurements. Reproduced by [`verify_054_paged_kv_cache.py`](../../docs/math/inference-engineering/verify_054_paged_kv_cache.py).

## TL;DR

- **What was built.** [`qwenmoe/infer/paged_cache.py`](../../qwenmoe/infer/paged_cache.py): `BlockPool` (free list, reference counts,
  `OutOfBlocks`), `BlockTable` (with `truncate`), `PagedLayerKVCache` (GQA), `PagedLatentKVCache` (MLA), `build_paged_kv_cache`.
  `generate_batch(..., kv_pool=pool)` keeps its KV cache in blocks; default `None` is the old contiguous path, untouched.
  `Attention` and `MLAAttention` needed **no change**: the cache implements `append` / `length` / `nbytes` and returns an
  ordinary contiguous `(k, v)`.
- **Same tokens.** Greedy output through the paged cache equals the contiguous cache's, and `generate()` alone, for every
  positional scheme (RoPE, NoPE, ALiBi, QK-norm + sigmoid routing, MLA) at block sizes 1, 2, 3, 4, 16, ragged batches included. The
  gathered K and V are `torch.equal` to the contiguous cache's across block boundaries.
- **Part A, our 300M MoE, and Part B, Qwen3-1.7B: memory (computed exactly, 64 mixed-length sequences, mean 117.8 tokens).**

  | scheme | reserved / live | ours (max_seq_len 256) | Qwen3 (max_seq_len 4096, our importer's cap) |
  |---|---|---|---|
  | reserve `max_seq_len` per sequence | `max_seq_len / mean` | 2.17× (335.5 MB) | 34.8× (60,130 MB) |
  | one tensor padded to the longest | `max / mean` | 1.82× (280.5 MB) | 1.82× (3,141.5 MB) |
  | **paged, block size 16** | `≈ 1 + 15/(2·mean)` | **1.065×** (164.5 MB) | **1.065×** (1,842.3 MB) |

  The ratios do not depend on the model (bytes per token cancel); the **absolute** bytes do (KV per token: 20,480 B ours, 229,376 B Qwen3).
  Qwen3's 34.8× is an artifact of the 4096 cap I gave the importer; its own context is 40,960.
- **What the simple gather costs in time (measured, MPS, fp32):** a decode step is **+5.8% / +2.0%** slower (ours, B=1 / B=8; the
  second is inside the noise) and **+8.4% / +6.1%** (Qwen3). Per layer the paged append is 1.2-1.3× `torch.cat` at T=1024 and 2.5-3.9× at T=64; the excess over `cat`
  is a **roughly fixed 60-150 µs per layer, not bytes**. This is the cost of the *gather-then-attend* design, not of paging: a fused
  paged-attention kernel (not built; task 19's comparison with a real engine shows what one buys) would read blocks in place.
- **A cost I introduced and then removed.** My first `begin_step` spent about 0.8 ms per step on host work, and a `masked_fill` pass
  doubled the gather's traffic. Both are fixed (0.8 → 0.17 ms; append at T=1024 669 → 288 µs) and the table above is the final code.
- **Tests:** 897 passed, 2 skipped (+66 over 831); the paged tests were mutation-checked: five planted bugs each make them fail.

## The question

A contiguous KV cache has two costs. Every step `torch.cat` copies the whole prefix into a new tensor. And a batch of different-length
sequences is padded to the longest, so short rows reserve memory they never use; the usual alternative, reserving `max_seq_len` per
sequence up front, is worse still. Paging cuts memory into fixed blocks and gives each sequence a list of block ids, so a sequence
holds `ceil(length / block_size)` blocks and wastes at most `block_size - 1` slots. The questions: does it return exactly the same
K and V (so nothing else in the model changes), how much memory does it actually save on a mixed-length workload, and what does it cost?

## Terms

| Term | Meaning |
|---|---|
| **Block** | storage for `b` tokens' keys and values; the unit memory is handed out in |
| **Block table** | one sequence's list of block ids; position `p` is in `blocks[p // b]` at offset `p % b` |
| **Pool** | the set of blocks, with a free list and reference counts; running out raises `OutOfBlocks` (never the framework's OOM) |
| **Internal fragmentation** | reserved-but-unused slots inside a sequence's last block: `b·ceil(n/b) − n ≤ b − 1` |
| **Over-reservation** | memory a contiguous scheme holds beyond the live tokens (`max_seq_len` per sequence, or padding to the longest) |
| **Gather** | copying a sequence's scattered blocks into one contiguous tensor so attention can read it |
| **Fused paged attention** | a kernel that reads the blocks in place; not built here (task 19 compares with an engine that has one) |

```mermaid
flowchart LR
    NEW["new k, v<br/>(B, Hkv, new, d)"] -->|"write real tokens only<br/>(pads are not stored)"| STORE["per-layer storage<br/>blocks of b tokens"]
    TABLE["block tables<br/>(shared by all layers)"] --> STORE
    STORE -->|"gather prefix<br/>left-aligned, zeros before"| OUT["contiguous (k, v)<br/>same layout as the<br/>contiguous cache"]
    OUT --> ATT["Attention / MLAAttention<br/>unchanged"]
```

## How it works

- **One block table per sequence, shared by every layer;** one storage tensor per layer, indexed by block id.
  ([`PagedBatch`](../../qwenmoe/infer/paged_cache.py#L250) holds the tables and the step in flight.)
- **Only real tokens are stored.** In a left-padded prefill the padding columns are not written. `begin_step(new_len, counts)` says how
  many of each row's new columns are real (the last `counts[b]`), extends the tables, and builds the write and gather index tensors once
  per forward pass on the CPU, then moves them in two transfers ([`begin_step`](../../qwenmoe/infer/paged_cache.py#L282)).
- **The gather returns the contiguous cache's layout:** width `T = max row length`, each row's tokens in its last `n_b` columns,
  zeros before them (read from one extra, never-written slot). So `positions` and `attn_mask` from the engine are unchanged, and the
  pad columns are masked as before.
- **`OutOfBlocks` is all-or-nothing per row** (`extend` raises before changing anything), and `generate_batch` returns every block to
  the pool in a `finally`, also on error, so a failed request cannot leak blocks.

## Part A — our 300M MoE

Memory (exact; real `BlockPool` / `BlockTable` objects on seeded lengths; math doc Part 2):

| block size | reserved MB | reserved / live | `1 + (b−1)/(2·mean)` |
|---|---|---|---|
| 1 | 154.5 | 1.000 | 1.0000 |
| 4 | 156.2 | 1.011 | 1.0127 |
| 16 | 164.5 | 1.065 | 1.0636 |
| 32 | 173.7 | 1.124 | 1.1315 |
| 64 | 194.0 | 1.256 | 1.2673 |
| 128 | 241.2 | 1.561 | 1.5388 |

The approximation is Part 1's average waste `(b−1)/2` divided by the mean length; it holds to 2% until `b` is comparable to the
lengths (at `b = 128` a 57-token sequence wastes 71 slots, not 63.5). Larger blocks cost memory; `b = 16` costs 6.5% here.

Time (alternated in one process, 5 repetitions): step **26.86 → 28.41 ms** at B=1 (+5.8%, paged slower in every repetition) and
**46.86 → 47.80 ms** at B=8 (+2.0%, the ranges overlap: indistinguishable from noise).

## Part B — Qwen3-1.7B

Memory: the same ratios (they depend only on the lengths), with absolute sizes that show why paging matters for a real model: for
the same 64 sequences the live KV is 1,730 MB and paged b=16 reserves 1,842 MB, against 60,130 MB when each sequence reserves 4096 tokens.
Padding to the longest (what static batching does) reserves 3,141 MB: 1.82× live.

Time (3 repetitions): step **39.70 → 43.02 ms** at B=1 (+8.4%) and **59.13 → 62.75 ms** at B=8 (+6.1%); paged slower in every repetition
of both. Per layer, `cat` at T=1024 moves bytes at 179 GB/s (the copy probe measured 220.5 in 053's session) and the paged append at 150 GB/s.

**Does the micro-benchmark explain the step?** Predicted extra time is `begin_step` (once per step) plus `layers × (append − cat)`: 1.08 ms
against 0.94 measured (ours, B=8) and 2.98 ms against 3.62 (Qwen3, B=8). Within 25%, which is as much as I will claim: ours at B=1 pays
1.55 ms, more than predicted, because host-bound launches do not shrink with the batch.

### What carries over, and what does not

- **Carries over:** the fragmentation arithmetic and the whole memory table (model-independent ratios), the correctness oracle, the observation that the
  gather's excess is a per-layer constant.
- **Does not carry over:** the absolute costs: Qwen3's 28 layers pay the per-layer excess 2.8× as often as ours' 10, and at T=1024 its tensors are large enough that the
  append approaches the bandwidth-bound regime (150 against `cat`'s 179 GB/s).
- **Not applicable to a dense model:** MLA. The `PagedLatentKVCache` is tested on a tiny random MLA model, not on a real one (there is no MLA model here to pull in).

## What went wrong along the way

1. **My first `begin_step` cost about 0.8 ms per step.** It built the index tensors on the device and read `lengths.max()` back to the host. Building
   them on the CPU from the tables' python lengths and moving them in two transfers cut it to about 0.3 ms (0.17 ms in the final code, after the next change).
2. **The gather did an extra pass.** Zeroing pad columns with `masked_fill_` after the gather rewrote the whole result. Pointing pad columns at one
   never-written slot gives zeros for free: append at T=1024 fell from 669 to 286 µs (288 µs in the final code, within run-to-run noise). Measured back to back, with `cat` at T=1024 as a control
   (within 4.0% across the four runs), so it is the code, not the machine.
3. **A test guard fired on itself.** The random alloc/free/truncate loop asserted that `OutOfBlocks` was exercised, and for seed 0 it never was;
   the pools were too large. I shrank them until exhaustion is routine and made the assertion apply to every seed.
4. **The tests were mutation-checked.** The first version went green on the first run, which proves nothing. Five planted bugs (right-aligned gather,
   an off-by-one in the slot offset, padding reading real data, writing the wrong columns, writing the zero slot) each make the tests fail.
5. **Two recalled numbers, again.** The verify script first asserted a total of 7538 tokens (the sum is 7542), and the benchmark printed +5.7% for
   ours at B=1 from unrounded timings where the embedded rounded ones give +5.8%. Both are now derived by the script. The note about this in memory stands.
6. **The machine was loaded** (swap 9-13 GB in use during the runs). The step comparison alternates the two caches in one process so load hits both
   alike, but every absolute time here belongs to this session.

## Tests

`uv run pytest -q`: **897 passed, 2 skipped** (+66 over 831). New: [`tests/test_paged_cache.py`](../../tests/test_paged_cache.py) (63 tests: pool, table,
a seeded random alloc/free/truncate loop that checks the invariants after every operation, K/V `torch.equal` for GQA and MLA at block sizes 1-16,
ragged rows storing no padding, greedy equality across every variant, per-row limits, a stop token, `OutOfBlocks` with blocks returned, a pool exactly one
block too small) and [`tests/test_bench_paged.py`](../../tests/test_bench_paged.py) (3). The existing 63 batched-generation tests and the golden tests are unchanged
and pass: the default path is bit-identical.

## Limits

- **Gather, not a kernel.** This copies the prefix every step, as `torch.cat` does. It says nothing about what a fused paged-attention kernel would cost.
- One machine, one loaded session, 3-5 repetitions, batches 1 and 8 only; no percentiles.
- `fragmentation` counts a block shared between sequences once per owner, so it is meaningful only without prefix sharing (task 12 shares blocks; see [057](057-prefix-caching.md)).
- A finished row in a static batch still occupies its slot (the contiguous path does the same); continuous batching (task 10) is what removes that.
- Block tables are python lists and the index tensors are rebuilt each step: fine at these batch sizes, a cost that grows with the batch.
- MPS and fp32 only. `forward_with_trace` is not extended (spec: the trace path need not support paged caches).

## Questions that might come to mind

**Why does paging save memory if the gather copies everything anyway?** Two different things. The *storage* holds only live tokens plus at most `b−1` per
sequence; the *gather* makes a temporary contiguous copy for one layer at a time. The contiguous cache holds its padded tensor permanently.

**Why left-align the gathered tensor instead of right-padding?** So the layout equals the left-padded contiguous cache's, and `positions` and `attn_mask`
from task 6 need no change.

**Why is block size a trade-off?** Small blocks waste little memory but make tables and index tensors long; large blocks waste up to `b−1` per sequence.
At 16, the waste here is 6.5%.

**Is 1.065× the number to expect in a real server?** No: it is for this seeded snapshot of 64 sequences, assuming every sequence is part-way through its life.
A server with a different length mix will differ; Part 1's average waste `(b−1)/2` per sequence is what transfers.

**What is a block shared by two sequences?** The pool's reference counts support it; using it (prefix caching and copy-on-write) became task 12: [057](057-prefix-caching.md).

## Sources

- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
  [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
- Williams, Waterman, Patterson. *Roofline: an insightful visual performance model for multicore architectures.* CACM 2009.
  [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model
  [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
