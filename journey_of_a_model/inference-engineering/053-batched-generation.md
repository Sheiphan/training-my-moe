# 053 — Batched generation: what batching buys on our MoE and on a real model, and what it costs in padding

**Type:** experiment + tooling (task 8 of `.kiro/specs/inference-engineering/`; follow-up to [052](052-a-real-model-through-the-same-engine.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/053-batched-generation.md`](../../docs/math/inference-engineering/053-batched-generation.md) — slot accounting,
> the expected width of a ragged batch, experts touched, the floor per batch size, and the measurements.
> Reproduced by [`verify_053_batched_generation.py`](../../docs/math/inference-engineering/verify_053_batched_generation.py).

## TL;DR

- **What this entry is.** The code for static batched generation, [`generate_batch`](../../qwenmoe/infer/batch.py#L60), landed
  in 052's commit (it was written before the real-model detour). This entry is its **experiment**: tokens per second against
  batch size on both models, the padding it wastes, and a roofline prediction checked against the measurement.
  New code: [`scripts/bench_batch.py`](../../scripts/bench_batch.py) and [`scripts/probe_skinny_matmul.py`](../../scripts/probe_skinny_matmul.py).
- **Correct first.** On both models a ragged batch of 4 prompts (81, 85, 37, 65 tokens) returns, row for row, exactly what
  `generate()` returns for each prompt alone (greedy).
- **Part A, our 300M MoE (equal 64-token prompts, 32 new tokens, fp32, MPS):**

  | B | step | tokens/s | speedup | efficiency | step / floor |
  |---|---|---|---|---|---|
  | 1 | 32.35 ms | 29.4 | 1.00 | 100% | 14.2 |
  | 8 | 70.06 ms | 108.3 | 3.69 | 46% | 12.4 |
  | 32 | 80.75 ms | 343.7 | 11.70 | 37% | 12.7 |

  Batching works: 32 sequences give 11.7× the throughput for 2.5× the step time. It does not scale linearly (last doubling
  ×1.69), and the step stays **11-14× above its memory floor at every B**: our step is host-bound, so more rows add bytes
  on top of a large fixed cost.
- **Part B, Qwen3-1.7B (dense):**

  | B | step | tokens/s | speedup | step / floor |
  |---|---|---|---|---|
  | 1 | 55.13 ms | 17.1 | 1.00 | 1.76 |
  | 8 | 105.00 ms | 64.7 | 3.78 | 3.29 |
  | 16 | 91.26 ms | 119.0 | 6.95 | 2.80 |

  **The roofline predicted a flat step (31.3 → 32.5 ms) and was wrong**: the step rose 1.66× and B=8 was *slower* than B=16.
  A microbenchmark of one weight-streaming matmul shows the same irregular shape (B=1,2 at ~200 GB/s; B=8 far slower than
  B=16). That is consistent with the cause, not a proof of it.
- **Padding waste is measurable and rises with B.** With prompt lengths uniform on 32-128, 21.7% of slots are padding at B=2
  and 33.6% at B=32 (limit ~30% from the formula; the 33.6% is one seed). Throughput cost at B=32: 321.5 tokens/s ragged
  against 343.7 equal, −6.5%; prefill takes 1.58× longer.
- **The general path costs about 10% per step even with no padding** (interleaved A/B, B=1: +9.7% ours, +10.9% Qwen3).
- **Cells I could not measure, listed rather than hidden:** Qwen3 at B=32 (needs 2.3 GiB of logits for the prefill next to
  6.9 GB of weights on a 24 GB machine already swapping) and Qwen3 ragged B=16 (a 2.1 s step that reproduced twice and then
  did not follow any parameter). See "What went wrong".
- **Tests:** 831 passed, 2 skipped (+3, for the benchmark helpers); no model code changed.

## The question

Task 8 asks for static batching: put $B$ prompts through the model together. Two things have to be true for that to pay.
(1) **Correctness**: each row must get what it would get alone. (2) **Throughput**: a decode step reads the weights once
however many rows share it, so $B$ rows should cost much less than $B$ times one row. The roofline predicts how much less;
this entry measures it, on a model whose step is mostly overhead (ours) and on one whose step is mostly weights (Qwen3).

## Terms

| Term | Meaning |
|---|---|
| **Static batch** | $B$ prompts generated together from start to finish; nobody joins or leaves midway (task 10 changes that) |
| **Left padding** | shorter prompts get filler tokens on the *left* so every row's last real token is in the same column |
| **Slot** | one token position pushed through the model; a padded slot costs the same as a real one |
| **Waste fraction** | padded slots ÷ computed slots, $(W-\bar\ell)/(W+N-1)$ |
| **Step** | one decode forward pass; measured as $(t_N-t_1)/(N-1)$ where $t_n$ is the time to make $n$ tokens |
| **Floor** | bytes a step must read ÷ memory bandwidth ([047](047-the-kv-budget-and-the-decode-roofline.md)) |
| **Efficiency** | throughput speedup over $B$, as a percentage |
| **Host-bound** | the CPU issuing kernels, not the GPU moving bytes, sets the step time ([049](049-where-the-decode-step-goes.md)) |

```mermaid
flowchart LR
    P["B prompts<br/>(ragged lengths)"] --> PAD["left-pad to W<br/>positions = column - pad<br/>mask hides pads (050, 051)"]
    PAD --> PF["prefill: B x W slots"]
    PF --> DEC["decode steps:<br/>1 token per row,<br/>weights read once"]
    DEC --> OUT["B completions<br/>= generate() per row"]
    PF -. "padding waste (W - mean)/(W + N - 1)" .-> W["wasted slots"]
    DEC -. "step / floor" .-> R["roofline check"]
```

## How it was measured

[`bench_batch.py`](../../scripts/bench_batch.py#L61) times `generate_batch` twice per repetition on the *same* prompts, once
making 1 token and once making 32, so the decode step is the difference and prefill cancels. Prompts are cut from the
FineWeb-Edu corpus with exact lengths ([`Prepared`](../../scripts/bench_batch.py#L38) is a tokenizer shim for that). Scenarios:
`equal` (64 tokens, no padding) and `ragged` (uniform 32-128). The first repetition is a warm-up; the table reports the median
of the rest (3 for ours, 3 for Qwen3 in the rerun). **Wall-clock on a laptop, three repetitions: nothing here is a percentile.**

## Part A — our 300M MoE

Full table (equal prompts), from the math doc:

| B | step ms | floor ms | step / floor | tok/s | speedup | efficiency |
|---|---|---|---|---|---|---|
| 1 | 32.35 | 2.28 | 14.2 | 29.4 | 1.00 | 100% |
| 2 | 36.83 | 3.25 | 11.3 | 50.8 | 1.73 | 86% |
| 4 | 52.54 | 4.53 | 11.6 | 72.5 | 2.47 | 62% |
| 8 | 70.06 | 5.67 | 12.4 | 108.3 | 3.69 | 46% |
| 16 | 74.08 | 6.19 | 12.0 | 203.3 | 6.92 | 43% |
| 32 | 80.75 | 6.36 | 12.7 | 343.7 | 11.70 | 37% |

How the floor was built: weight bytes read per step use the **expected number of experts touched**,
$E=N(1-(1-k/N)^B)$ with $N=8$, $k=2$ (so $2.0, 3.5, 5.47, 7.20, 7.92, 8.0$ for the six batch sizes), **assuming uniform
routing, which is an assumption**; KV bytes are $B\times$ the per-sequence bytes at context 80.

What this says, and what it does not:

- **The step is host-bound, and batching helps anyway.** 32 rows share the host's fixed cost (the 60 syncs of 049 do not
  multiply by $B$), so throughput climbs even though the step is 12× its floor.
- **The step's growth matches the floor's growth within 12%** (measured 2.50×, floor 2.79× from B=1 to 32). I observed that;
  I did not establish that the growth is the experts' bytes. A host-bound step has no business tracking a byte count, so I
  would not build on this agreement.
- **Where scaling stops: not within B ≤ 32.** The last doubling still gave ×1.69. The roofline puts the knee (compute-bound)
  at B ≈ 165 for our model, beyond the run.
- **Padding.** Ragged prompts waste 21.7-33.6% of slots (B=2 to 32). Throughput falls from 343.7 to 321.5 tokens/s at B=32
  (−6.5%); the median prefill takes 752.7 ms against 475.9 ms (1.58× the time for 1.95× the slots; I did not
  investigate why prefill time grows less than the slot count).

## Part B — Qwen3-1.7B

| B | step ms | floor ms | step / floor | tok/s | speedup | efficiency |
|---|---|---|---|---|---|---|
| 1 | 55.13 | 31.29 | 1.76 | 17.1 | 1.00 | 100% |
| 2 | 55.37 | 31.37 | 1.76 | 31.9 | 1.86 | 93% |
| 4 | 65.64 | 31.54 | 2.08 | 51.2 | 2.99 | 75% |
| 8 | 105.00 | 31.87 | 3.29 | 64.7 | 3.78 | 47% |
| 16 | 91.26 | 32.54 | 2.80 | 119.0 | 6.95 | 43% |

The model is dense: every one of its 6,882 MB of weights is read at every $B$, so the floor is **flat** and the roofline's
prediction is "throughput scales almost linearly until $B\approx59$ (the knee)". **It does not**, and it is not noise: the
step rises 1.66× and B=8 is slower than B=16.

One cause tested: [`probe_skinny_matmul.py`](../../scripts/probe_skinny_matmul.py#L25) times $(B,2048)\times(2048,6144)$ products on
eight distinct weights. In two runs, $B=1,2$ stream the weight at 195-209 GB/s (the copy probe says 220), while $B=8$ is much
slower than $B=16$ (60.8 vs 124.9 GB/s, then 124.0 vs 180.4). If only the FFN products slowed down, the extra step time at B=8
would be 48.0 ms (run 1) or 12.9 ms (run 2) against 49.9 ms measured. **So the kernel's row-count dependence is real and
irregular, and it may be most of the effect, or a quarter of it; the machine's load moves it by up to 2×.** I did not isolate it
inside the model.

Padding at Qwen3: 6.0% (B=2), 17.3% (B=4), 30.5% (B=8) — the same formula as Part A.

### What carries over, and what does not

- **Carries over:** the accounting (slots, waste fraction), the correctness check, the cost of the general path (+9.7% / +10.9%).
- **Does not carry over:** the 12× host overhead (Qwen3 has no per-expert syncs), and the "step is flat in $B$" intuition:
  on this device and dtype, the real model is *not* flat either.
- **Not applicable to a dense model:** experts touched. That part of the math doc is Part A only.

## What went wrong along the way

1. **My roofline prediction for Qwen3 was wrong, and I had written "flat" with confidence.** The floor is flat; the step is
   not. The microbenchmark was added because the disagreement needed a candidate, and it supplies one, not a proof.
2. **Contaminated cells, caught by their shape.** The first Qwen3 sweep gave a negative step time (ragged B=4: −29.08 ms)
   and 6-30 s steps at B=32 with 13.5 of 14.3 GB of swap in use right after it. I reran on a quieter machine for B ≤ 16 and
   kept the first run's JSON as `qwen3_contended_swap.json` (git-ignored with the rest of `runs/`) for the comparison: the
   same cells differ by up to 35% between the two runs (equal B=4: 88.8 vs 65.6 ms).
3. **A cell I cannot explain.** Qwen3 ragged B=16 gave a 2.1 s step, again alone with ~10 GB free, so not a one-off swap
   spike. A probe between the two runs gave 0.15-0.20 s for that shape, and the same probe run afterwards gave 2.7-4.0 s at
   N=16 and N=32 alike. It follows the machine's state, not B, width or N. **Cause not found**, cell excluded from every
   conclusion (math doc Part 8).
4. **Comparing sessions.** 052's "Qwen3 at 1.29× its floor" came from a quieter session. In this session the same
   `generate()` is 1.53× its floor (47.8 ms against 40.91 ms before). Same code, +17%. I only trust within-session ratios,
   which is why the A/B in Part 6 interleaves the two paths in one process.
5. **A recalled number, the sixth time.** The verify script asserted 47.84 ms for a median it computes from rounded inputs
   (47.80). The assertion failed and was fixed by deriving the value. The memory note about this is still right.

## Tests

`uv run pytest -q`: **831 passed, 2 skipped** (+3 over 828: [`tests/test_bench_batch.py`](../../tests/test_bench_batch.py) pins the
benchmark's prompt-length shim, that the waste it reports equals Part 1's formula, and the timer). No model code changed. The
correctness oracle for batching (row = `generate()` alone, across attention/positional variants, cached and uncached) is
`tests/test_infer_batch.py`, 63 tests, from 052's commit. `verify_053_batched_generation.py` prints `ALL CHECKS PASSED`.

## Limits

- One machine, one session, 3 repetitions (2 for the contaminated first Qwen3 run); no percentiles, no confidence interval.
- **Uniform routing is assumed** for experts touched. The real router is skewed; the true floor for our model at B≥2 is
  somewhere between the top-2 and all-8 columns.
- The padded decode also scans padded key columns, which the slot count does not include.
- Qwen3 results stop at B=16 (equal) and B=8 (ragged); nothing here says what happens above.
- fp32 only. bf16/fp8 change the floor and the kernels' behaviour (task 16).

## Questions that might come to mind

**Why did you not just batch more until it saturates?** For our model, at B=32 it had not saturated (last doubling ×1.69).
For Qwen3 on this 24 GB laptop, B=32 does not fit in a way I could measure.

**Why is the 300M step so far above the floor and yet still faster per token than Qwen3?** Its step is smaller in absolute
terms (32 ms against 55 ms at B=1), even though it is 12× above its own floor; bytes still decide the absolute scale.

**Is the 10% cost of the general path avoidable?** Probably, by taking the fused `is_causal` fast path when no row is padded
and no mask is needed. That is a candidate, not a measured fix; I did not build it.

**Why static batching if it wastes slots?** It is the baseline: simple, correct, and the thing to beat. Task 10's
continuous batching removes the padding by refilling slots as rows finish
([Orca](https://www.usenix.org/conference/osdi22/presentation/yu)).

**Does this say anything about how an H100 behaves?** No. The shape of the problem (bytes against overhead) carries over;
every number here is this laptop's. Task 5's `[GPU]` half is still open.

## Sources

- Williams, Waterman, Patterson. *Roofline: an insightful visual performance model for multicore architectures.* CACM 2009.
  [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785).
- Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.
  [usenix.org](https://www.usenix.org/conference/osdi22/presentation/yu).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model
  [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
