# 069 — MoE inference on a real router: fewer experts than chance, always-on experts, and a copy that takes 30% of the step

**Type:** experiment + small tooling (task 28 of `.kiro/specs/inference-engineering/`; follow-up to [062](062-moe-inference.md) and [068](068-the-real-moe-through-the-engine.md)) · **Date:** 2026-12-07

> **Full derivation:** [`docs/math/inference-engineering/069-real-moe-inference.md`](../../docs/math/inference-engineering/069-real-moe-inference.md): the touched-experts formula for 32 experts and top-8, the bytes of a step by hand, the `N/k` bound on the imbalance factor, the popularity prediction, the exact one-token expert-parallel slowdown, and the arithmetic of the per-step copy and of the gather path's extra copy.
> Reproduced by [`verify_069_real_moe_inference.py`](../../docs/math/inference-engineering/verify_069_real_moe_inference.py).

## TL;DR

- **The question.** Journal 062 measured MoE inference behaviour on our own 300M model, whose router had seen 0.2% of its planned training. Does it hold on a real, fully trained router? Model: **Granite-3.0-1B-A400M** (32 experts, top-8, no shared expert, 24 layers), real weights, float32, on this laptop; text: FineWeb-Edu (journal 068 verified our model matches `transformers` on these weights).
- **A step reads ×1.00 the active bytes at one token, ×2.53 at eight, ×3.03 at thirty-two** (measured: 1,715 → 4,345 → 5,195 MB in fp32; the ceiling is ×3.11, the whole model). Same shape as 062's ×1.00 / ×2.39 / ×2.69 at the same batch sizes.
- **Real routing touches fewer experts than a uniform router, and which experts are popular explains almost all of it.** At batch 8 a layer touches **25.4 of 32** against 28.8 for uniform (−11.7%; 062's model was −3.8% at most). Predicting from each expert's own long-run popularity gives **25.6**; at every batch size from 2 to 32 that is within 0.4 experts of the measurement.
- **The router is skewed and two layers contain a learned always-on expert.** Mean imbalance **2.55** over 8,192 held-out tokens per layer (a uniform router: 1.04; our 300M model: 1.34). The factor can never exceed `N/k = 4`; layers 1 and 2 sit exactly on it because **one expert in each was chosen by every one of the 8,192 tokens**: a shared expert the router invented, in a model that has none.
- **The per-step copy of expert weights is 26–31% of a measured decode step** at every batch size from 1 to 32 (21 ms of 82 ms at one token). It runs at 54–75% of this laptop's copy bandwidth, so it cannot be made much faster, only removed. This is the first profile of `_stack_expert_weights`, which journals 062 and 066 flagged. A free copy would give at most ×1.35 at one token (a bound, not measured).
- **The gather path (`moe_gather_threshold`) wins only at one token** here too: layer ×0.73 (×1.37 faster), engine ×1.22 faster at B=1, then slower at every batch size from 2 (×0.58 at B=2, ×0.22 at B=16). The bytes of its extra copy explain the direction and a third to a half of the size; the rest is **unexplained**.
- **Tests:** 4 new (`StackTimer`), 7 of 7 planted bugs caught; suite 1,752 passed, 2 skipped.

## The question

[062](062-moe-inference.md) asked what "an MoE is cheap at inference" means for the *bytes* a decode step reads, for how evenly the experts are used, and for spreading them over devices, and answered on a 300M model with 8 experts. Its limits section said the router was barely trained and that no real small MoE had been available. Journal 066 chose one (Granite-3.0-1B-A400M) and 067 and 068 imported and verified it. This entry re-runs the 062 measurements on it, labelling every difference between the two models, and adds the profile of the per-step expert copy.

## Terms

- **Experts touched.** The experts at least one token of the step chose; their weights must be read. **Dense-equal bytes**: what a dense model with the same number of *active* parameters reads (all of them, always).
- **Imbalance factor.** The busiest expert's load over the mean load over all experts. **Load**: (token, expert) pairs routed to an expert.
- **Always-on expert.** An expert chosen by every token. Defined here by the measurement (load = number of tokens), not by the architecture.
- **Popularity** $p_e$: the fraction of tokens that have expert $e$ in their top-8.
- **Stack copy.** `_stack_expert_weights`: a `torch.stack` of the touched experts' weight matrices into one tensor, three per layer per forward.
- **Gather path, straggler, expert parallelism:** as in [062](062-moe-inference.md).

## How it works

```mermaid
flowchart LR
    R["router: top-8 of 32 per token"] --> C["last_expert_counts"]
    C --> REC["RoutingRecorder"] --> ST["moe_stats: touched, imbalance,<br/>bytes vs dense-equal"]
    ST --> POP["popularity prediction<br/>sum_e 1-(1-p_e)^T"]
    ST --> EP["ep_model (ESTIMATED)"]
    D["dispatch_batched / dispatch_gather"] --> S["_stack_expert_weights<br/>(3 stacks per layer per forward)"]
    S --> TM["StackTimer: sync, time, sync"]
    TM --> SH["share of the decode step"]
```

What is new in the code:

- [`StackTimer`](../../qwenmoe/infer/moe_stats.py#L72): a context manager that replaces `moe.py`'s [`_stack_expert_weights`](../../qwenmoe/model/moe.py#L310) by a wrapper which synchronises the device, times the call, synchronises again, and counts calls and bytes. Restored on exit, also when the body raises. The synchronisation slows the run, so the copy is compared with the **same run's** step time.
- [`bench_moe.py`](../../scripts/bench_moe.py#L305) gains `--hf-dir` (a real model, as the other benchmarks have) and a `stack` section: per batch size the engine runs once unsynchronised and once under `StackTimer`, and the copy's seconds per decode step are taken from the second.

## What is different between the two models (so no number is compared without this)

| | 062's model | Granite-3.0-1B-A400M |
|---|---|---|
| experts N, top-k, shared | 8, 2, 1 | **32, 8, 0** |
| layers, d_model, d_ff | 10, 768, 1536 (read from the checkpoint's config) | 24, 1024, 512 |
| active / total parameters | 125.1M / 337.5M | **428.7M / 1,334.6M** |
| router training | 5.0M tokens (0.2% of plan) | fully trained by its authors |
| tokenizer, text | our BPE-4096; held-out tail of the corpus it trained on | Granite's; the middle 400k characters of the same FineWeb-Edu file (a different slice) |
| device for the timings | MPS | MPS (counts on the CPU, see below) |
| weights | bf16 not used; fp32 | fp32 |

The text differs, so the long-run skew is not strictly comparable. 062's active and total parameter counts are quoted from its journal; the layer, width and expert counts were read from the checkpoint.

## Results (all MEASURED unless marked; one laptop, ±20% on timings)

### Experts touched, bytes read (counts on the CPU in float32, 3 repetitions: 3,384 layer-forwards per row)

| batch | touched / uniform | MB read (fp32) | × dense-equal | imbalance, measured / uniform router by chance |
|---|---|---|---|---|
| 1 | 8.00 / 8.00 | 1,714.6 | ×1.00 | 4.00 / 4.00 |
| 2 | 13.16 / 14.00 | 2,494.3 | ×1.45 | 3.77 / 3.87 |
| 4 | 20.09 / 21.88 | 3,539.8 | ×2.06 | 3.24 / 2.98 |
| 8 | 25.42 / 28.80 | 4,345.3 | **×2.53** | 3.02 / 2.38 |
| 16 | 29.16 / 31.68 | 4,909.5 | ×2.86 | 2.81 / 1.97 |
| 32 | 31.05 / 32.00 | 5,194.9 | ×3.03 | 2.71 / 1.67 |

(Batch 64 was run first and failed: see "What went wrong".) For scale, the dense Qwen3-1.7B comparator of journal 062 reads 6,882 MB at every batch size; Granite reads less than that at every batch size here, and its *resident* size is 5,339 MB (derived).

- **The popularity prediction** ([math doc, Part 4](../../docs/math/inference-engineering/069-real-moe-inference.md)): $\sum_e[1-(1-p_e)^T]$ with $p_e$ from the held-out text's per-expert loads gives 13.27, 19.73, 25.59, 29.32, 31.06 at B=2…32, against measured 13.16, 20.09, 25.42, 29.16, 31.05. Journal 062 found this explained only part of its smaller deficit. A caveat: the popularities come from teacher-forced held-out text, the measured steps from generated continuations of those windows.
- **Long run** (8,192 tokens per layer): imbalance per layer 1.93 to 4.00, mean **2.552** (uniform router, 8,192 tokens: 1.040, SIMULATED). The busiest expert's share is at most 0.125 (= 1/k, the bound) and the least-used 0.0017 (uniform: 0.031). No expert had zero load, but layer 1 has 15 experts under 1% of the pairs.
- **Always-on experts:** layer 1's expert 8 and layer 2's expert 26 have load 8,192 = every token. I have not looked at what they compute.
- **Expert parallelism (ESTIMATED**: assumed 50 and 400 GB/s links and 10 µs latency; no multi-device run): one-token slowdown of the expert part **×1.25, ×1.67, ×2.28** on 2, 4, 8 devices (exact for a uniform router: ×1.24, ×1.66, ×2.31; 062's model: ×1.48, ×2.31, ×4.00). It falls with batch size and on 8 devices exceeds a uniform router's from B=4 (×1.50 against ×1.43; ×1.27 against ×1.12 at B=8). Long-run (compute-bound) loads: ×1.09, ×1.24, ×1.46.

### The per-step copy (MPS, float32)

| batch | decode step (unsynchronised, median) | step with every stack synchronised | the copy | share | implied copy rate |
|---|---|---|---|---|---|
| 1 | 62.4 ms | 81.6 ms | 21.1 ms | 25.9% | 114 GB/s |
| 2 | 72.9 | 93.2 | 28.8 | 30.9% | 138 |
| 4 | 112.5 | 135.6 | 38.8 | 28.6% | 156 |
| 8 | 149.2 | 158.0 | 48.5 | 30.7% | 158 |
| 16 | 208.2 | 200.5 | 55.8 | 27.8% | 158 |
| 32 | 190.8 | 194.9 | 58.7 | 30.1% | 160 |

The bytes copied are derived (3 matrices × touched experts × 24 layers × 2 MiB): 1.125 GiB at B=1, 4.5 GiB for a prefill that touches every expert. At the laptop's measured 213.4 GB/s, reading and writing them cannot take less than 11.3 ms at B=1, against 21.1 measured. 141 decode steps behind each row. The unsynchronised and synchronised runs differ by up to ±20% (B=16's synchronised step is *shorter*), which is why shares are taken within the synchronised run.

- **The remaining step is not explained.** A one-token step at the measured bandwidth would take 8.0 ms to read 1,715 MB; it takes 62 ms (×7.8). The copy accounts for 21 ms of the 54 ms difference; the rest is **unexplained** (a profile of the other 40 ms is task 29's job on a GPU).
- **Removing the copy:** at B=1 at most ×1.35 (`1/(1−21.1/81.6)`); a bound, since a grouped matmul has costs of its own, and not measured.

### The gather path (`moe_gather_threshold`)

| tokens | layer 12: batched / gather (ms) | extra (gather − batched) | what the bytes explain | engine decode tok/s, off → on |
|---|---|---|---|---|
| 1 | 2.244 / 1.635 (×0.73) | −0.61 | no extra copy | 11.8 → 14.5 (×1.23) |
| 2 | 2.836 / 4.526 | 1.69 | 1.42 ms | 19.9 → 11.6 (×0.58) |
| 4 | 3.299 / 8.425 | 5.13 | 2.83 | 24.4 → 11.7 (×0.48) |
| 8 | 4.944 / 20.666 | 15.72 | 5.66 | 40.6 → 15.1 (×0.37) |
| 16 | 5.949 / 37.502 | 31.55 | 11.32 | 74.6 → 16.5 (×0.22) |
| 128 | 5.838 / 279.062 | 273.22 | 90.56 | — |

Greedy tokens were identical with the gather path on for every request at every batch size (the same guarantee as 062). The crossover is **between 1 and 2 tokens**. The one-token saving predicted from the layer (0.61 ms × 24 layers = 14.6 ms) is within 10% of the engine's (84.7 → 69.0 ms = 15.8 ms; 062 had 6.3 predicted against 6.4). From T=8 the measured extra is 2.8–3.0× what the bytes of the extra copy explain: **unexplained** (one-row matmul shapes and the index gather on MPS were not separated).

## What was compared with 062, and what that does and does not say

- **Same direction, larger effect on this model:** touched counts below uniform (−11.7% at B=8 against −3.8% at most); imbalance above the uniform-router baseline at every batch size ≥4 (062: at every size too). Both models: ×1.00 bytes at one token, growing to ×2.4 (062, B=8) and ×2.5 (Granite, B=8).
- **Not the same model in five ways** (above): so "the real router is more skewed than the undertrained one" is a statement about these two models on two texts, not a finding about training; the long-run imbalance is 2.55 against 1.34 but each used a different slice and tokenizer, and the maximum possible is 4.0 for 32 experts and 4.0 for 8 (both `N/k = 4`).
- **The undertrained router was flatter, not more skewed.** 062 guessed a converged router would "very likely" be flatter. Granite does not support that guess: its long-run imbalance is higher (2.55 against 1.34), with the caveats above (different expert count, text and tokenizer, no shared expert, an unknown balancing recipe). I do not know why.

## What went wrong along the way

1. **The first run failed with MPS out of memory at batch 64** (14.55 GiB allocated, 15.56 GiB held by others, limit 30.19 GiB): a 2,048-token prefill through the batched expert grid. Kept as `bench_moe_granite_mps_fp32_first_run_oom_at_B64.log`. At B=32 a layer already touches 31.05 of 32 experts, so B=64 adds nothing; I dropped it.
2. **The second run failed in the long-run `load` section** (1,024 tokens teacher-forced; 11.54 GiB allocated, 18.64 GiB other). Kept as `…_second_run_oom_in_load_section.log`. Counts do not depend on the device, so the count sections (`routing`, `load`, `bytes`, `ep`) ran on the CPU in float32 and the timing sections (`micro`, `gather`, `stack`) on MPS; the `stack` run repeats the routing on MPS and its touched counts agree (to the printed digits) with the CPU run's.
3. **A number I wrote by hand in the verify script was wrong** (the bound for a free copy: I wrote ×1.3514 from a rounded 0.26 share; the figures give ×1.3486). The script asserts the derived value.
4. **Wrong first claim:** I expected the stack copy to be small next to the matmuls. On a CPU smoke run it was 49% of a one-token step and on MPS 26%.
5. **My own gather-vs-stack decode rates disagree by 36%** at B=1: 11.8 tok/s (84.7 ms/token) in the `gather` section against 62.4 ms (16 tok/s) in `stack`. The first divides total decode time by tokens, the second takes the median step; the first includes slow outliers. Both are in the JSON. I used each only inside its own comparison.

## Tests

- 4 new tests in [`tests/test_moe_inference.py`](../../tests/test_moe_inference.py) for `StackTimer`: three stacks per layer and the bytes equal `Σ touched × 3 × d_model × d_ff × 4` worked from the routing counts; the output is bit-identical and the function is put back; it is put back when the body raises; one token copies exactly `top_k` experts per layer.
- **7 planted bugs, all caught** (counting one call per layer, bytes ignoring element size, the wrapper changing the result, never restoring, restoring a stale function, seconds never accumulating, bytes from the number of experts instead of the tensor).
- `scripts/bench_moe.py` has no unit test of its own (as before); the `stack` section was run on a CPU smoke case and on the real model.
- Full suite: **1,752 passed, 2 skipped** (1,748 at the end of task 27, plus these 4). `run_all_verify.py`: all 54 scripts pass.

## Limits

- **One model, one text, one laptop.** All routing numbers are for Granite-3.0-1B-A400M on FineWeb-Edu text; timings are ±20% between runs on a machine that was not otherwise idle (load average about 3.8 when the runs started).
- **Eight to thirty-two requests, 48 new tokens each, 32 prompt tokens.** Real traffic has long prompts and longer outputs; the touched count in a long-context decode may differ.
- **The counts ran on the CPU and the timings on the GPU.** Routing decisions can differ between devices on near-ties; the two routing tables (CPU and the `stack` run's MPS copy) printed identical values to the shown digits, which is the only check I made.
- **Expert parallelism is arithmetic on assumed links.** **MPS timings are not CUDA timings:** the copy's share is for this device and dtype; on an H100 in bf16 both the copy and the matmuls change, and the share is not predicted. Task 29 (needs a rented GPU) is where that is measured.
- **Not measured:** bf16, int8/int4 experts (the quantized path dequantizes inside the same stack call, so that call would also include the dequantization; not run), prefill timing, long contexts, any other MoE.

## Questions that might come to mind

**Why do the popularities predict the touched count so well here and only partly in 062?** I don't know. In 062 consecutive tokens of one sequence routed alike (the prediction assumes independent tokens); here the decode batch mixes different prompts and the popularity comes from different text. I did not test either explanation.

**Is an always-on expert a problem?** For the bytes it is a gift: that expert is read every step regardless. For expert parallelism it is a hot spot on one device. Whether it behaves like a shared expert (a general, stable function) I did not examine.

**Why does the copy matter if the real fix is a different kernel?** Because it is a measurement, not a guess: before replacing the expert matmuls with a grouped GEMM, this says how much of the step is a pure copy (26–31% on this laptop) and how fast it already goes (54–75% of the bandwidth). The idea list in the task file keeps "remove the per-step copy" as a possible next step.

**Why are step times so far above the byte floor?** 62 ms against 8 ms at one token. The copy is a third of it; the rest I did not break down. I have not profiled the other 40 ms, so I do not say where it goes.

## Sources

[Granite 3.0 language models](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base), [Shazeer et al., sparsely-gated MoE](https://arxiv.org/abs/1701.06538), [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (shared experts), [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) (MoE inference).
