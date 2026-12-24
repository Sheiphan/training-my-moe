# 052 — A real model through the same engine: Qwen3-1.7B, and where our measurements were specific to our model

**Type:** implementation + experiment (task 8a, added during task 8 of `.kiro/specs/inference-engineering/`; follow-up to [051](051-moe-routing-ignores-padding.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/052-a-real-model-through-the-same-engine.md`](../../docs/math/inference-engineering/052-a-real-model-through-the-same-engine.md) — the 1.72B
> parameter count by hand, the two configurations side by side, the floors and how far each model runs above its own.
> Reproduced by [`verify_052_a_real_model_through_the_same_engine.py`](../../docs/math/inference-engineering/verify_052_a_real_model_through_the_same_engine.py).

## TL;DR

- **Why this entry exists.** While starting task 8 you pointed out that our own checkpoints are small and weakly trained,
  and that a pretrained model of about a billion parameters would be "more aligned" for studying inference. Agreed, and the
  right form is **two parts per topic**: Part A on our 300M MoE, Part B on one pretrained model at small scale. The
  differing configurations are the point (new Requirement 15 in the spec).
- **The model: Qwen3-1.7B** (open weights, dense, 1,720,574,976 parameters). Chosen because its attention is already ours:
  GQA, per-head QK-norm, RMSNorm, rotate-half RoPE, tied embeddings. The only structural difference is a dense FFN, so the
  only model change is `ModelConfig.ffn_type="dense"` (default `"moe"`, bit-identical).
- **Correct on the real weights.** In fp32, our logits equal `transformers`' **bit for bit** (max error 0.0, logit scale
  ~29-33) and 24 greedy tokens are identical, on 3 prompts. Parameter count: hand = analytic = built = 1,720,574,976.
  A comparison that reads 0.0 could be blind, so it was probed: one weight +1e-3 gives 4.5e-05, one norm gain ×1.0001
  gives 4.7e-04, ours-fp32 vs `transformers`-bf16 gives 1.7.
- **Part B of tasks 3 and 5, measured in one session:**

  | | Our 300M MoE | Qwen3-1.7B (dense) |
  |---|---|---|
  | TPOT p50, cached, prompt 64 | 25.25 ms | 40.91 ms |
  | memory floor (batch 1) | 2.30 ms (top-2) / 6.19 ms (all 8) | 31.60 ms |
  | **measured / floor** | **10.98× / 4.08×** | **1.29×** |
  | host-device syncs per step | 60 | **0** |
  | host finished issuing after | 98% of the step | **13%** of the step |
  | KV bytes per token (fp32) | 20,480 | 229,376 (11.2×) |

- **The headline for studying inference: the roofline holds when the bytes dominate the overhead.** The 1.7B model runs
  at 1.29× its memory floor because a step has 31 ms of real weight traffic and the host needs only 5.4 ms to queue it.
  Our small MoE has 2-6 ms of traffic to hide 60 sync round trips behind, so it cannot. What I called "MoE overhead" in
  journal 049 is partly *small-model* overhead; the 60 syncs themselves are MoE-specific, the visibility of them is not.
- **A correction to 047-049:** the copy-bandwidth probe is not a ceiling. The real model's LM head streamed at least 238
  GB/s against the probe's 218. 047's journal and math doc now say so.
- **828 tests pass, 2 skipped** (+84 over 744, counting task 8's 63).

## The question

Which of the things we have measured are facts about inference, and which are facts about a 300M model we trained for
twenty minutes?

## Terms

- **Pretrained model:** one trained by someone else on far more data; here Qwen3-1.7B, from Alibaba's Qwen team.
- **Dense FFN:** one feed-forward block every token uses, as opposed to an MoE choosing a few of many.
- **Importer:** code that maps another library's parameter names and config onto our model.
- **Oracle:** an independent implementation whose answers ours must reproduce; here Hugging Face `transformers`.
- **Bit-identical:** equal to the last bit, not just close.

```mermaid
graph LR
    A["Part A<br/>our 300M MoE<br/>(weak, MoE, host-bound)"] --> C["what is general?"]
    B["Part B<br/>Qwen3-1.7B dense<br/>(strong, device-bound)"] --> C
    C --> D["the roofline holds when bytes dominate overhead;<br/>the 60 syncs are MoE-specific"]
```

## What changed

| | |
|---|---|
| `ModelConfig.ffn_type` | `"moe"` default, `"dense"` replaces each block's MoE layer with one SwiGLU FFN. Requires `n_routed_experts=1`, `top_k=1`, `n_shared_experts=0` (it refuses settings it would silently ignore). Inference only: the trainer's expert-load logging and `forward_with_trace` assume an MoE (the trace path raises `NotImplementedError`, said in the code). |
| `qwenmoe/infer/hf_import.py` | `config_from_hf` (refuses other model types, sliding windows, RoPE scaling, a head width that does not equal hidden/heads, a different RMSNorm eps; reads both the old `rope_theta` and transformers-5's `rope_parameters`), the name map, strict `load_state` (every parameter set exactly once, every shape checked), an `HFTokenizer` adapter, `download`, `load_qwen3` (skips the random init that the load overwrites: 104 s → about 20 s). |
| counting helpers | `count_params`, `estimate_params`, `budget.weight_params` know the dense FFN. |
| scripts | `--hf-dir` on `bench_infer.py` and `profile_decode.py`; new `scripts/real_model_check.py` (parity on the real weights). |
| dependencies | opt-in group: `uv sync --group realmodel` (`transformers`, `safetensors`). **Side effect:** resolving it moved `huggingface-hub` from 1.29.0 to 2.4.0 (a major version); the data-download tests still pass and the declared lower bound still allows it. torch is unchanged. |

## The configurations

| | Our 300M | Qwen3-1.7B |
|---|---|---|
| layers / width | 10 / 768 | 28 / 2048 |
| query / KV heads, head width | 12 / 4, 64 | 16 / 8, 128 |
| FFN | MoE 8 experts, top-2, 1 shared | dense, 6144 |
| vocabulary | 4,097 | 151,936 |
| RoPE base | 10,000 | 1,000,000 |
| parameters (total / active) | 337,458,944 / 125,122,304 | 1,720,574,976 / 1,720,574,976 |

What each difference changes for inference: the **vocabulary** makes the LM head 1.24 GB, 18% of every step's weight traffic,
and it is read in full each token; the **KV heads × head width × layers** make a token's cache 11× larger, which is what
limits concurrent sequences; the **dense FFN** means every weight is read every step and there is no routing, no
data-dependent shape, no sync.

## Part B of tasks 3 and 5

All fp32, MPS, same session, same hardware probe (218.35 GB/s copy bandwidth, 6.655 TFLOP/s). Our model first.

**Task 3 (baseline, `bench_infer.py`, closed loop, one client, prompt 64, 32 output tokens, cached, greedy).**
Our model: 10 measured requests, TTFT p50 69.5 ms, TPOT p50 25.25 ms, 37.4 tokens/s. Qwen3-1.7B: 6 measured requests,
TTFT p50 77.1 ms, TPOT p50 40.91 ms, 23.7 tokens/s. (Few requests: p95 and p99 are unresolved and not quoted.)

**Task 5 (profile, `profile_decode.py --hf-dir`, 16 steps × 3 repeats, p50 step 40.27 ms).**

- **Host-bound became device-bound.** The host returned from issuing the step after 5.42 ms, 13% of it; the rest is the
  device working through 6.9 GB.
- **0 syncs per step**, ~2,649 leaf operators (ours: 60 and 2,339). The issue work is comparable; it is hidden.
- **The FFN runs at its floor**: per layer 0.688 ms against 0.692 ms from its bytes (estimate from the hooks, minus one
  121 µs sync floor). **Attention runs at about 2×**: 0.469 ms against 0.231 ms. The LM head streamed at least 238 GB/s.
- Whole step: 6.901 GB in 40.27 ms = 171 GB/s, 78% of the copy probe.

### What carries over, and what does not

- **Carries over:** the method (hooks with a stated floor, operator counts, the issue-vs-device split); the idea that
  batch-1 decode is memory-bound by the intensity calculation (0.5 FLOP/byte against a ridge point of 30.5, for both models).
- **Does not carry over:** the 4-11× gap to the floor, the 60 syncs, host-boundness. They come from a small model plus an
  MoE dispatch that makes data-dependent shapes. A real dense model sits at 1.29×.
- **Task 17's target is now clearer:** it is not "make MoE fast" in general; it is "give the MoE path the property the dense
  path has", no host sync in the step.

## What went wrong along the way

1. **A bit-identical result nearly went unexamined.** Max error 0.0 across 28 layers is exactly what a comparison that
   compares a model with itself prints. It is not (distinct objects and tensors), and the probes above show a change of 1e-3 in
   one weight is visible, but I only know that because I checked.
2. **My config for "our" model was wrong in the verify script.** I wrote `qk_norm=False`; the checkpoint has QK-norm
   (1,280 more parameters: 10 layers × 2 × 64). The analytic count caught it. The script now builds ours from the
   `SCALE_300M` preset, as 047 did.
3. **A recalled number, the fifth time:** the script asserted a 2.307 ms floor; the arithmetic is 502,148,096 / 218,354,890,387
   = 2.300 ms (and so 10.98×, not 10.94×). The assertion caught it. A third assertion (the FFN ratio, 0.99 vs 1.00) was
   mine to correct the same way.
4. **047's "ceiling" was too strong** (above).
5. **Two sessions disagree again.** Journal 049's per-sync cost was 190 µs; this session's is 121 µs. Which is why every
   comparison in this entry is within one session, and why I re-ran our own model's baseline here rather than quote 048.

## Tests

**828 passed, 2 skipped** (+84): `tests/test_dense_ffn.py` (13: default `"moe"`, validation, parameter names, analytic
count = built = `count_params`, the budget on a dense model, **dense = one-expert MoE**, cached decode, `generate_batch`
parity on a dense model, trace exemption), `tests/test_hf_import.py` (8, skipped without the opt-in group: logits match
`transformers` for tied/untied embeddings × two RoPE bases, greedy tokens match batched and cached, config conversion and
refusals, the name map, strict loading, the tokenizer adapter), and task 8's `tests/test_infer_batch.py` (63; its journal
follows). The default-path guarantee is the pre-task-6 recording (`torch.equal` on 25 of 25 tensors), still passing.

## Limits

- fp32 only. bf16 is a later study; this repo's RMSNorm computes in the input dtype whereas `transformers` upcasts, so bf16
  would not match the reference.
- Small request counts in Part B (6 measured; the profile has 3 repeats of 16 steps). One prompt length. MPS only.
- One real model, dense. Anything about experts has no Part B (tasks 7, 17, 22). An MoE candidate, if wanted, is OLMoE-1B-7B
  (about 7B total parameters; 14 GB in bf16 on a 24 GiB machine; some model changes); not attempted.
- "Floors" are reference levels (above).

## Questions that might come to mind

**Why not load it as a 1-expert MoE and change nothing?** It is mathematically identical (tested), but it would pay the MoE
router, sort and syncs, so the timings would measure our dispatch rather than the model.

**Why does the 1.7B decode only 1.6× slower than our 300M?** Because the 300M step is mostly fixed overhead (journal 049),
not bytes. Per byte it must read, our step takes 25.25 ms / 0.502 GB = 50 ms/GB (top-2 experts) or 18.7 ms/GB (all 8), against
the real model's 40.91 ms / 6.90 GB = 5.9 ms/GB: 8.5× or 3.2× slower per byte.

**Where is the model stored?** The Hugging Face cache (`~/.cache/huggingface`, 3.4 GB), outside the repo.

## Sources

- Qwen Team, *Qwen3 Technical Report*, [arXiv:2505.09388](https://arxiv.org/abs/2505.09388).
- [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B): `config.json` and weights, fetched 2026-11-25.
- Hugging Face `transformers` 5.24.1 as the oracle.
