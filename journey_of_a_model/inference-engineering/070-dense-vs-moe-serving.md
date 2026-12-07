# 070 — Phase 6 closes: a real mixture of experts against a dense model, what the real router changed, and what the engine still lacks

**Type:** plan / decision + one measurement, no engine code (task 30 of `.kiro/specs/inference-engineering/`; closes Phase 6, tasks 25-28; follow-up to [069](069-moe-inference-on-real-routing.md)) · **Date:** 2026-12-07

> **Full derivation:** [`docs/math/inference-engineering/070-dense-vs-moe-serving.md`](../../docs/math/inference-engineering/070-dense-vs-moe-serving.md): the bytes of a step for each model and the floor they imply at this laptop's measured bandwidth.
> Reproduced by [`verify_070_dense_vs_moe.py`](../../docs/math/inference-engineering/verify_070_dense_vs_moe.py). Task 29 (the GPU session) is **not done** and is not simulated here.

## TL;DR

- **What Phase 6 did, on the laptop, no GPU:** chose a real MoE that fits (Granite-3.0-1B-A400M, [066](066-choosing-the-real-moe.md)), imported it ([067](067-importing-granite-moe.md)), proved the engine and our model correct on its real weights ([068](068-the-real-moe-through-the-engine.md)), and re-measured MoE inference behaviour on its trained router ([069](069-moe-inference-on-real-routing.md)).
- **The new measurement: dense against MoE, same laptop, same harness, same dtype.** Qwen3-1.7B must read **6,882 MB** per step; Granite reads **1,715 MB at one token and 4,910 MB at sixteen**, 4.0× down to 1.4× fewer bytes. Granite is **slower at every batch size**: 80.3 ms against 47.9 ms per decode step at one request (×1.68), 215 ms against 90 ms at sixteen (×2.40), and its throughput is about half (11.4 against 19.3 tok/s at one; 63 against 128 at sixteen).
- **Why, as far as it is known:** the dense model runs within **×1.48** of its byte floor at one token (32.2 ms); the MoE runs at **×10** of its own (8.0 ms). Journal 069's copy of expert weights is 29% of that gap; the other **71% (about 51 ms) is unexplained**, and I do not guess at it.
- **This is a statement about our MoE implementation on this laptop's GPU in float32, not about mixtures of experts.** Prefill (compute-bound) closes the gap: Granite is ×1.87 slower at one 64-token request and ×1.08 at sixteen.
- **What the real router changed relative to our 300M model's** (069 against 062): fewer experts touched than chance by more (−11.7% against −3.8%), predicted by per-expert popularity, a long-run skew of 2.55 against 1.34 (different text and expert counts), always-on experts in two layers. The byte curve and the one-token-only gather win did not change.
- **What the engine still lacks for MoE**, each tied to a measurement below; and an **explicit list of what was not measured**.
- **Tests:** no code changed; suite 1,752 passed, 2 skipped (as at 069). `run_all_verify.py`: all 55 verify scripts pass.

## The question

The spec's closing entry for the MoE phase asks four things: dense against MoE serving, what real routing changed, what the engine still lacks for MoE, and an explicit list of what was not measured. The first needs one number the earlier entries did not have: both models under the same conditions.

## Terms

- **Byte floor.** The bytes a decode step must read divided by this laptop's measured copy bandwidth (213.4 GB/s): a lower bound on the step, not a prediction. **× floor**: measured step ÷ floor.
- **Static batch (`generate_batch`).** `scripts/bench_batch.py`: B prompts generated together, decode step $=(t_{32}-t_1)/31$; the same harness for any model. Not the continuous-batching engine.
- **Dense / MoE, active parameters, touched experts:** as in [062](062-moe-inference.md) and [069](069-moe-inference-on-real-routing.md).

## How the comparison was made

```mermaid
flowchart LR
    Q["Qwen3-1.7B<br/>1,720,574,976 params, dense"] --> H["bench_batch.py<br/>MPS, fp32, median of 3<br/>64-token prompts, 32 new tokens"]
    G["Granite-3.0-1B-A400M<br/>1,334,625,280 params, 428,655,616 active"] --> H
    H --> S["decode step per batch size"]
    B["bytes a step reads<br/>(derived)"] --> F["floor = bytes / 213.4 GB/s"]
    S --> R["measured / floor"]
    F --> R
```

Both runs used identical arguments (`--device mps --batch-sizes 1 2 4 8 16 --ragged 32 64 --equal-len 64 --new-tokens 32 --reps 3`), one after the other, on a laptop with a load average of about 3.5 (not idle). The harness checks first that a ragged batch gives each row what `generate()` gives it alone; both models passed. Batch 32 was left out: it would prefill 2,048 tokens, the size at which Granite's batched expert grid ran the GPU out of memory in journal 069 (I did not try it here), and the same arguments had to apply to both.

## Results (MEASURED; ±20% between runs; DERIVED floors)

| batch | Qwen3 step | × floor (32.25 ms) | Granite step | × floor | Granite ÷ Qwen3 | tok/s Qwen3 / Granite | MB read: Qwen3 / Granite |
|---|---|---|---|---|---|---|---|
| 1 | 47.9 ms | 1.48 | 80.3 ms | 10.0 | **1.68** | 19.3 / 11.4 | 6,882 / 1,715 |
| 2 | 52.1 | 1.62 | 94.8 | 8.1 | 1.82 | 34.5 / 19.2 | 6,882 / 2,494 |
| 4 | 64.8 | 2.01 | 143.0 | 8.6 | 2.20 | 53.7 / 26.0 | 6,882 / 3,540 |
| 8 | 91.5 | 2.84 | 181.6 | 8.9 | 1.99 | 72.8 / 39.9 | 6,882 / 4,345 |
| 16 | 89.5 | 2.78 | 215.1 | 9.3 | **2.40** | 128.1 / 63.0 | 6,882 / 4,910 |

Granite's floors are 8.0, 11.7, 16.6, 20.4 and 23.0 ms. Granite's bytes use journal 069's measured touched-expert means (decode of generated text), not counts from this run. Prefill plus the first token for a 64-token prompt: 170 ms (Qwen3) against 318 ms (Granite) at one request, 1,328 against 1,437 at sixteen.

**What this does not say.** Nothing about quality (different size, data and tokenizer; no output was compared), nothing about other devices or dtypes, nothing about continuous batching (the engine's own B=1 Granite step was 62.4 ms in 069 against 80.3 ms in this harness; the harnesses are not mixed in any ratio), and not that "MoE is slower": the byte advantage that a roofline predicts exists on paper and does not appear on this stack.

## What the real router changed (069 against 062)

| | our 300M model (062) | Granite (069) | note |
|---|---|---|---|
| bytes read at one token / eight | ×1.00 / ×2.39 of the active bytes | ×1.00 / ×2.53 | the same shape |
| touched experts against uniform, largest deficit | −3.8% | −11.7% | popularity explains almost all of Granite's, part of 062's |
| long-run imbalance | 1.34 (8 experts) | 2.55 (32 experts), uniform 1.04 | different text, tokenizer and expert count: not strictly comparable |
| always-on expert | none reported | two layers (an expert chosen by all 8,192 tokens) | measured, not interpreted |
| gather path | ×1.25 at one token, slower from two | ×1.23 at one token, slower from two | unchanged |
| one-token expert-parallel slowdown, 2/4/8 devices (ESTIMATED) | ×1.48 / ×2.31 / ×4.00 | ×1.25 / ×1.67 / ×2.28 | eight picks spread more evenly than two |
| guess in 062 | "a converged router is very likely flatter" | **not supported**: the trained router is more skewed (caveats above) | I do not know why |

## What the engine still lacks for a mixture of experts

Each item names the evidence; none is built.

1. **No grouped-GEMM or fused-MoE kernel.** `_stack_expert_weights` copies the touched experts' weights every forward: 26-31% of a decode step at every batch size (069), at 54-75% of the copy bandwidth, so only removing it helps (a bound of ×1.35 at one token, not measured). The remaining 71% of the gap to the floor is unexplained; a profile would say whether a kernel is the fix.
2. **No expert parallelism or replication.** Every expert-parallel number in 062 and 069 is arithmetic on assumed links (one-token slowdown ×1.24-×2.31 on 2-8 devices for a uniform router); there is one device and no all-to-all.
3. **Quantized experts have not been run on a MoE.** `QuantLinear` dequantizes on every call and the stack reads that dequantized weight; whether a quantized Granite is faster or slower is unmeasured (journal 061 measured slower on the dense path).
4. **No stop at the model's end-of-text token** in `generate()` or the HTTP server (068); the engine honours `stop_token_ids` only when asked.
5. **No MTP drafting for Granite** (it has no MTP heads); n-gram speculation works on any model but was not measured on this one.
6. **Nothing is router-aware:** the scheduler does not know which experts a request will use, so it cannot group requests to reduce the experts a step touches. No evidence yet that it would help; the always-on experts and the skew make it a question, not a plan.

## What was NOT measured in Phase 6

- Anything on a GPU other than this laptop's MPS: no CUDA run exists (tasks 5, 19, 29 are open and need a rented GPU).
- Granite or Qwen3 in **vLLM or SGLang**, or any open engine, on any hardware.
- bf16 timings of the MoE (bf16 was checked for correctness against a float32 yardstick in 068, not for speed).
- **Continuous-batching engine throughput** for the dense-against-MoE comparison (the comparison used static batching).
- A quantized (int8/int4) Granite, in speed or quality.
- Long contexts (prompts here were 32-64 tokens; prefill was 2,048 tokens at most).
- Where the other 71% of Granite's B=1 step goes (no per-operation profile was taken).
- Quality of either model, and the answers of any prompt other than the six used for parity.
- Any MoE other than Granite (OLMoE, DeepSeek-V2-Lite and Qwen3-30B-A3B were considered in 066 and not run).
- Multi-device anything: expert parallelism, tensor parallelism, disaggregated serving.

## What went wrong in Phase 6

1. **I recommended a model without pricing the hardware** (journal 066's first pick, Qwen3-30B-A3B, needs an 80 GB card the user does not have); the user objected and the choice became Granite. The recommendation was withdrawn, the docs revised, and the rule saved: price the hardware before recommending a big-card model.
2. **I wrote memory claims with the wrong baseline** (journals 066/067: the old loader "needed 10.13 GiB" and "~170 GiB" for the 30B model, because I counted the mapped file as owned memory). 068 measured it and corrected the claims everywhere.
3. **The first real-weights parity run failed on my own script** (the engine was not given the model's end-of-text id). The first run's files are kept.
4. **Two benchmark runs ran out of GPU memory** (069) and are kept.
5. **Hand-computed numbers in verify scripts were wrong in several places** (several in 067, one in 069); each was recomputed from its formula before being asserted.
6. **My guess in 062 about a converged router was not supported** (above).

## Tests

No code changed in this entry. Suite: **1,752 passed, 2 skipped** (the count at 069). `uv run python docs/math/run_all_verify.py`: all 55 scripts pass, including the new `verify_070_dense_vs_moe.py`.

## Limits

- **One laptop, not idle** (load average about 3.5), **±20% between runs**, median of three repetitions, float32 on MPS only.
- **Static batching, short prompts** (64 tokens, 32 new tokens): decode steps here include the cost of the batched-expert path (`dispatch_batched`) and not the engine's small-batch gather path.
- **The byte floor ignores the KV cache and activations.** The dense model's multiple of its floor grows with batch size (1.48 to 2.8); I did not isolate why.
- **Granite's byte counts at each batch size come from journal 069's decode of generated text, not from these runs.**

## Questions that might come to mind

**So is the MoE a bad idea for serving?** This measurement does not say that. It says that on one laptop GPU in float32, with our implementation, reading fewer bytes did not make the step faster. The roofline says what is *possible*; the measured/floor column says how far each implementation is from it.

**Is Granite's slowness mostly the expert copy?** No: the copy is 29% of the gap between its step and its floor; the rest is unexplained.

**What would you do next?** Profile one Granite decode step per operation to attribute the unexplained 71%, then try removing the copy (the ideas list after task 30 in `tasks.md`). Task 29 needs a GPU.

## Sources

Journals [046](046-inference-engineering-begins.md) to [069](069-moe-inference-on-real-routing.md); [Qwen3 technical report](https://arxiv.org/abs/2505.09388); [Granite 3.0 models](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base); [DeepSeekMoE](https://arxiv.org/abs/2401.06066).
