# 047 — The KV budget and the decode roofline: how fast can one token possibly come out?

**Type:** tooling + analysis (task 2 of `.kiro/specs/inference-engineering/`; follow-up to [046](046-inference-engineering-begins.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/047-kv-budget-and-the-roofline.md`](../../docs/math/inference-engineering/047-kv-budget-and-the-roofline.md) —
> every formula derived, worked by hand on a 600-parameter model, then repeated on `SCALE_300M`. Every number below is
> reproduced by [`verify_047_kv_budget_and_the_roofline.py`](../../docs/math/inference-engineering/verify_047_kv_budget_and_the_roofline.py).

## TL;DR

- New [`qwenmoe/infer/budget.py`](../../qwenmoe/infer/budget.py): **pure arithmetic** that, from a `ModelConfig`, reports
  KV-cache bytes per token, the weight bytes a decode step reads, FLOPs per token, the step's arithmetic intensity,
  the device's ridge point, a time *floor*, and how many sequences fit in memory. It builds no model, so it cannot
  run out of memory on the config it describes. Hardware figures are always arguments.
- New [`qwenmoe/infer/hardware.py`](../../qwenmoe/infer/hardware.py) **measures** the two device numbers the roofline
  needs. On this machine (MPS, one run, 2026-11-25): **213.4 GB/s** copy bandwidth and **6.81 TFLOP/s** fp32 matmul.
- `SCALE_300M`, fp32, context 256, one sequence: the step must move **1,355,078,656 bytes**, so its floor is
  **6.35 ms, at most ~157 tokens/s**, while the arithmetic needs only **0.038 ms** of compute: **167× slack**.
  Arithmetic intensity is **0.19 FLOP/byte** against a ridge of **31.9**. Decode is bandwidth-bound by a wide margin.
- **Batching amortizes the weights but not the KV cache.** At batch 64 the floor is **7.90 ms**, only **1.24×**
  batch 1's, for 64× the tokens. But intensity has a ceiling of FLOPs-per-token over KV-bytes-per-sequence, and
  at context 1024 that ceiling (13.4) is **below the ridge (31.9)**: no batch size would ever make decode
  compute-bound there. At context 256 it first could at ~474 sequences.
- **A MoE's bytes are not its active parameters' bytes.** The same FLOPs read **500 MB** (two experts touched per
  layer) or **1,350 MB** (all eight): **2.70×**.
- **A bug in existing code, found and fixed.** `scripts/check_capacity.estimate_params` omitted MLA's `w_q`, so it
  under-counted MLA models by `L·d·H·d_k` (8,192 on the smoke config). It had only ever been checked against GQA.
- **Correction (added in [048](048-the-benchmark-harness-and-the-baseline.md)):** the batch-1 floor above reads all eight
  experts. One token touches only its top-2, so the batch-1 floor is about **2.35 ms**, not 6.35 ms, and "at most ~157
  tokens/s" holds only if every expert is read. The batch-64 figures are unaffected in kind.
- **Correction (added in [052](052-a-real-model-through-the-same-engine.md)):** the copy probe is not a strict ceiling.
  A read-only matrix-vector product (the real model's LM head) streamed at least 238 GB/s against the probe's 218 GB/s,
  so every "floor" here is a reference level, not a proven lower bound.
- **Nothing was timed.** Every time here is a floor. The real step is measured in task 3, and the gap will be
  reported as measured.
- **626 tests pass, 2 skipped.**

## The question

Before building any engine, how fast can *one decode step* possibly be on this machine, and what does running
several sequences together change? If a claimed speed-up of a later optimization exceeds what the floor allows, the
claim is wrong, and if the real step is 50× above the floor, the optimization to chase is overhead, not memory.

## Terms

- A **FLOP** is one floating-point operation. A multiply-add is counted as 2 (a convention, so a matrix with `P`
  parameters costs `2P` per token).
- **Memory bandwidth** is how many bytes per second the device can move between memory and its compute units.
- **Arithmetic intensity** is FLOPs performed per byte moved. A step with low intensity spends its time waiting for
  memory.
- The **ridge point** is the intensity at which a device's compute and memory limits are equal:
  peak FLOP/s divided by bandwidth. Below it a step is **memory-bound**, above it **compute-bound**.
- The **roofline model** (Williams, Waterman and Patterson, 2009) is this comparison, drawn as a graph with a sloped
  memory "roof" and a flat compute "roof".
- **Batch** here means how many sequences are decoded together in one step.

```mermaid
graph TD
    A["one decode step, batch B"] --> B["bytes moved<br/>= W (weights, read once)<br/>+ B x K (KV, read per sequence)"]
    A --> C["FLOPs = B x f"]
    B --> D["intensity I = B f / (W + B K)"]
    C --> D
    D --> E{"I below the ridge?<br/>(peak FLOP/s / bandwidth)"}
    E -- yes --> F["memory-bound:<br/>time floor = bytes / bandwidth"]
    E -- no --> G["compute-bound:<br/>time floor = FLOPs / peak"]
```

## The formulas (full derivations in the math doc)

For `K` the KV bytes one sequence reads, `W` the weight bytes the step reads, and `f` the FLOPs per token:

- **KV per token** (GQA) `= L · 2 · H_kv · d_k · bytes`; (MLA) `= L · (latent + d_k/2) · bytes`.
- **Intensity** `I = B f / (W + B K)`. As `B → ∞`, `I → f / K`: weights amortize away and the cache does not.
- **Crossover batch** `B* = r W / (f − r K)`, which exists only if `f > r K`.

**Worked, on a 600-parameter model.** `TINY` has `d=8`, one layer, 2 query heads, 1 KV head. Its GQA cache is
`2·1·4·4 = 32` bytes per token (160 at 5 tokens; a real `LayerKVCache` reports 160). A step for 3 sequences moves
`2400 + 3·160 = 2880` bytes and does `3·1168 = 3504` FLOPs, so `I = 1.217`. On a toy device whose ridge is 4 it
is memory-bound; its ceiling is `1168/160 = 7.3`, and the crossover batch is `4·2400/(1168 − 4·160) = 18.18`.
A ridge of 8 would exceed the ceiling, so no batch would ever cross.

## What the real model says (MEASURED hardware, DERIVED arithmetic)

Measured, one run: bandwidth 213.411 GB/s, peak 6.8067 TFLOP/s, so ridge **31.895**; memory 24 GiB. These are
*ceilings*, not predictions: the copy is the friendliest access pattern and a 4096³ matmul is far better shaped than
decode's skinny matmuls.

`SCALE_300M` (337,458,944 parameters, 125,122,304 active), fp32, context 256, KV cache 20,480 bytes per token:

| B | weights MB | KV MB | FLOPs (G) | intensity | floor (ms) | bound |
|---|---|---|---|---|---|---|
| 1 | 1349.84 | 5.24 | 0.258 | 0.190 | 6.350 | memory |
| 4 | 1349.84 | 20.97 | 1.032 | 0.753 | 6.423 | memory |
| 16 | 1349.84 | 83.89 | 4.130 | 2.880 | 6.718 | memory |
| 64 | 1349.84 | 335.54 | 16.519 | 9.801 | 7.897 | memory |

How many fit, with 10% of memory reserved (an **assumption**, not a measurement): **4,166** sequences at context
256, **1,041** at 1024. Journal 044 measured an earlier estimator under-reporting memory by 1.77-2.06×, so treat
these as upper bounds.

**A hypothetical MLA variant** (latent 128, chosen here, never trained) caches **3.2× less** (6,400 vs 20,480
bytes per token) but, because this repo's `MLAAttention` re-decompresses the whole cached latent every step, spends
**4.9× more FLOPs**. At batch 1 both are memory-bound with floors within 0.4%; at batch 64 the MLA variant is
**compute-bound** with an 11.9 ms floor against GQA's 7.9 ms. On this device it buys capacity, not time.

## Checking the model of FLOPs

The FLOP formulas are claims about real modules, so they were checked against something that did not read them:
PyTorch's `FlopCounterMode` on the real attention layer decoding one token. Counted and modelled FLOPs agree
**exactly** for GQA, MHA and MLA at contexts 4, 16 and 33, including MLA's growth from 32,000 to 100,672. The matmul
part is checked another way: the analytic parameter count equals `count_params` on the real model.

## A bug this work found

`estimate_params` is the analytic parameter formula journal 037 verified against both SCALE presets, and the
weight terms here depend on it. Both presets are GQA, so the MLA branch was never compared with a real model; its
test only asserted that it constructed. Comparing it now:

```
SMOKE_TEST + MLA: real total 275,328
  old estimate_params = real - missing w_q = 275,328 - 8,192 = 267,136
  fixed estimate_params                    = 275,328
```

The MLA branch omitted `w_q` ([`attention.py:355`](../../qwenmoe/model/attention.py#L361)). The one-term fix is in
[`scripts/check_capacity.py`](../../scripts/check_capacity.py), with a test comparing the formula with a real model
across six variants (GQA, untied, GELU, QK-norm, MLA, MLA untied). This changes `check_capacity.py`'s output for MLA
configs only (it under-estimated their memory). No earlier journal or math doc quotes an MLA *parameter count* from
this formula. The MLA aside in [`docs/math/037`](../../docs/math/moe-modernization/037-scale-presets-and-capacity-check.md) (Part 4.2)
checks the KV-cache formula, which was correct and is unchanged, so 037's statement that its asides verify the
`mla`/`gelu`/untied branches held for gelu, untied and the MLA *cache*, but not for the MLA parameter count. That doc
is not edited here.

## Two wrong numbers, caught by the assertions

While writing the verify script I typed two expected values from memory instead of working them out: `6.3250` ms for
the batch-1 floor (the arithmetic gives `1,355,078,656 / 213,410,960,844 = 6.3496` ms) and `695,728,640` bytes for
the two-expert read (the hand arithmetic gives `217,373,696 + 20 × 14,155,776 = 500,489,216`). Both assertions
failed on the first run, which is what they are for. The corrected assertions now contain the hand arithmetic, not a
remembered figure. Entry 044 recorded the same lesson: estimates in this project have been wrong before.

## What this changes

- New `qwenmoe/infer/budget.py` and `hardware.py`; nothing existing is modified except the one-line
  `estimate_params` fix.
- `docs/math/inference-engineering/047-*` and its verify script are new. The doc is **not yet registered in
  `build_architecture_footer.py`**: that needs a new "inference" era (the existing `hardware` era is labelled
  039-044) and rewrites every doc's footer, so it is left for a decision.
- The measurements themselves are in git-ignored `runs/hardware/`; the verify script embeds them as labelled
  MEASURED inputs with the command and date.

## Tests

**626 passed, 2 skipped.** This entry added 61: `tests/test_infer_budget.py` (55: KV bytes against the real caches,
parameter splits against `count_params`, hand-worked values, the independent FLOP-counter check, exactness of
`max_concurrent_sequences` against real cache byte counts, a test that no model is ever built, validation) and 6 in
`tests/test_check_capacity.py` (the MLA regression). `docs/math/run_all_verify.py` was run on the whole directory.

One departure from the spec: requirement 1.3 asked for a test where "N real sequences allocate and N+1 does not".
On a 24 GiB machine N+1 cannot be made to fail without actually exhausting memory, so the test instead gives
`max_concurrent_sequences` a budget derived from the real caches' byte counts and shows N fit and N+1 do not under
that budget. The requirement text was amended to match.

## Questions that might come to mind

**Is 157 tokens/s what I will see?** No. It is an upper bound under the assumptions above. The real step also pays
kernel launches, Python and sampling; the benchmark harness (task 3) will show how far below it the real step sits.

**Why can a longer context make decode *never* compute-bound?** Every sequence brings its own cache, which grows with
context, while FLOPs per token barely grow. Bytes per FLOP rise, so the intensity ceiling falls.

**Why is the MoE read a range?** FLOPs follow the `k` experts each token chose; bytes follow every expert *any* token
in the batch chose. How the touched count grows with batch size depends on routing and is measured in task 17.

**Why fp32?** It is what the repo's models run in on MPS. The functions take byte widths, but no half-precision
result here was measured.

## Sources

- Williams, Waterman, Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures.*
  CACM 52(4), 2009. [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
- Pope et al. *Efficiently Scaling Transformer Inference.* MLSys 2023. [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
- Google DeepMind. *How to Scale Your Model.* [jax-ml.github.io/scaling-book](https://jax-ml.github.io/scaling-book)
- Ainslie et al. *GQA.* [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- DeepSeek-AI. *DeepSeek-V2.* [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) (link carried over from
  [016](../qwen-moe-from-scratch/016-mla-attention.md))
