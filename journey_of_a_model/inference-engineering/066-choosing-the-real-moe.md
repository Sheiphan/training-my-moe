# 066 — Choosing the real MoE: four configs read, one chosen, and three things the plan did not know

**Type:** plan / decision, revised the same day after the user pointed out the first choice needed an 80 GB card (task 25 of `.kiro/specs/inference-engineering/`, Phase 6; follow-up to [065](065-preparing-for-the-gpu.md)). **This entry ships no code under `qwenmoe/`, `scripts/` or `tests/`.** It adds one evidence folder, [`journey_of_a_model/figures/066/`](../figures/066/) (four `config.json` copies, `hub_facts.json`, and a script that re-derives every number below). **Nothing was downloaded except those small files; no weights, no GPU.** · **Date:** 2026-12-06

## TL;DR

- **The question.** Phase 6 brings a *trained* mixture-of-experts through our engine. Which one, on which machine, and what does our model code lack to hold it? The plan's candidate table was written from memory; this entry replaces it with facts read from each model's `config.json`, its checkpoint index, the installed `transformers` 5.24.1 modelling code, and our own code.
- **Chosen (revised the same day): Granite-3.0-1B-A400M, on this laptop.** My first recommendation was Qwen3-30B-A3B on a rented GPU. That assumed an 80 GB card nobody had priced or offered, and the model cannot load on this Mac. Granite is the only candidate whose real weights fit here in float32 (5.16 GiB on disk, about 10.1 GiB peak while loading, against 24 GiB of RAM), so tasks 26-28 need **no GPU at all**, including a tight-tolerance parity check on real trained routing. Cost: four scalar knobs (attention scale, embedding, residual and logits multipliers) and a split of its fused expert tensors.
- **Granite is also the demonstration model for quantization** (see "Update" below): 90.5% of its weights are experts, the router is trained, and our int8/int4 code (journal 061) has so far only met an undertrained 300M router and dense Qwen3.
- **Conditional, not chosen:** Qwen3-30B-A3B (needs one knob, a decoupled `head_dim`, and an 80 GB card; its tokenizer is byte-identical to the dense Qwen3-1.7B's) stays available if such a card is ever rented. OLMoE (three knobs; 12.89 GiB, so a 24 GB card or a stretch on this Mac) and DeepSeek-V2-Lite (five or more changes, 29.26 GiB) are not chosen.
- **Three things the plan did not know, found by reading:** (1) the importer's loader builds an fp32 model first, **4 bytes per parameter** (about 114 GiB for Qwen3-30B-A3B, 25.8 GiB for OLMoE) even for a bf16 target, so it must build in the target dtype (**corrected 2026-12-07, journal 068**: I first added the file's size as well and wrote 170 GiB; the file is memory-mapped, not owned memory); (2) our expert dispatch copies expert weights every step, an **estimated 34.8 GiB per step with 16 tokens in flight**, 64% of the model, a first suspect for task 29; (3) a tiny random model saved by `transformers` has **exactly** the Hub's tensor names, so importer tests can use real file layouts with no download.
- **Corrections to the plan's memory-based table:** Granite is stored in **fp32** (5.54 GB, not ~2.6 GB); OLMoE also needs a different RMSNorm epsilon; DeepSeek-V2-Lite multiplies its attention scale by 1.59 through YaRN.

## The question

[design.md](../../.kiro/specs/inference-engineering/design.md) "Phase 6" lists four candidates and says plainly that their details are "from memory and must be checked against each `config.json`". Task 25 is that check, *before any code*, because each wrong guess costs a model knob, a test and a journal entry in tasks 26-28, or a failed first minute on a rented GPU.

## Terms

- **Mixture-of-experts (MoE).** A transformer whose feed-forward layer is replaced by many small feed-forward networks, the **experts**, plus a **router** that picks a few of them per token. Only the picked experts run.
- **Top-k.** How many experts each token uses (`num_experts_per_tok`). **Renormalised top-k** (`norm_topk_prob`): after picking the k largest router probabilities, divide them by their sum so they add to 1. Our `select_top_k` always does this.
- **Shared expert.** An expert every token uses, added to the routed ones (DeepSeek-V2 has 2; Qwen3-MoE has none).
- **Total vs active parameters.** Total counts every weight in the file. Active counts what one token touches: everything except the experts it did not pick.
- **GQA, `head_dim`.** Grouped-query attention shares key/value heads between query heads. `head_dim` is the width of one head. Our `Attention` assumes `head_dim = d_model / n_heads`; some models do not.
- **QK-norm.** An RMS normalisation of the query and key vectors before the dot product. Qwen3 normalises each head separately; OLMoE normalises the whole projection at once.
- **MLA.** DeepSeek's attention that caches one small latent per token instead of full keys and values (journal 016).
- **YaRN.** A way of rescaling RoPE frequencies (and the attention scale) so a model can be used at longer contexts ([paper](https://arxiv.org/abs/2309.00071)). DeepSeek-V2-Lite's config turns it on, so it affects results even at short context.
- **Interleaved vs rotate-half RoPE.** Two ways to pair the dimensions a rotation acts on: neighbours `(0,1), (2,3), …` or the two halves `(0, d/2), (1, d/2+1), …`. Ours is rotate-half; DeepSeek's code is interleaved. The two are the same model under a fixed permutation of weight rows.
- **GiB vs GB.** 1 GiB = 2³⁰ bytes, 1 GB = 10⁹. The Hub and model cards mix them; this entry says which it uses. A "60 GB" model is 56.87 GiB.

## How the choice was made

```mermaid
flowchart TD
    A["4 candidates<br/>(plan: from memory)"] --> B["read config.json,<br/>checkpoint index,<br/>transformers 5.24.1 code"]
    B --> C["list what our model code<br/>lacks, per candidate"]
    B --> D["derive parameters from the config,<br/>assert = Hub's measured count"]
    C --> E{"fits which machine?<br/>disk 38 GiB, RAM 24 GiB"}
    D --> E
    E -->|"57 GiB bf16: GPU only,<br/>1 knob"| F["GPU model:<br/>Qwen3-30B-A3B"]
    E -->|"5 GiB fp32: fits,<br/>4 scalar knobs"| G["optional laptop model:<br/>Granite-3.0-1B-A400M"]
    E -->|"29 GiB, 5+ changes"| H["DeepSeek-V2-Lite:<br/>option for task 29"]
    E -->|"13 GiB bf16 only,<br/>fp32 exceeds RAM"| I["OLMoE: not chosen"]
```

## 1. What the four configs say (measured: read from the Hub, fetched 2026-12-06)

Commit hashes and the raw files are in [`figures/066/`](../figures/066/). "Derived" columns are arithmetic from the config, **asserted equal** to the parameter count the Hub reports for the real safetensors files.

| | Qwen3-30B-A3B | OLMoE-1B-7B-0924 | Granite-3.0-1B-A400M-base | DeepSeek-V2-Lite |
|---|---|---|---|---|
| `model_type` | `qwen3_moe` | `olmoe` | `granitemoe` | `deepseek_v2` |
| layers / `d_model` | 48 / 2048 | 16 / 2048 | 24 / 1024 | 27 / 2048 |
| routed experts, top-k | 128, 8 | 64, 8 | 32, 8 | 64, 6 |
| expert width (SwiGLU) | 768 | 1024 | 512 | 1408 |
| shared experts | 0 | 0 | 0 | 2 |
| dense layers inside the stack | 0 (`mlp_only_layers=[]`, `decoder_sparse_step=1`) | 0 | 0 | 1 (layer 0, width 10,944) |
| `norm_topk_prob` | **true** | **false** | softmax over the top-k logits (= renormalised) | **false** |
| attention | GQA 32 q / 4 kv, `head_dim` **128** | MHA 16 / 16, head 128 | GQA 16 / 8, head 64 | MLA, 16 heads, latent 512, no query compression |
| QK-norm | per head | **whole projection width** | none | none |
| RoPE | θ = 1e6, no scaling | θ = 1e4 | θ = 1e4 | θ = 1e4, **YaRN** factor 40, `mscale` 0.707 |
| other | untied | `clip_qkv` null | scale multipliers (below); tied | `routed_scaling_factor` 1.0 |
| vocabulary | 151,936 | 50,304 | 49,152 | 102,400 |
| file dtype | bf16 | bf16 | **fp32** | bf16 |
| **total parameters** (derived = Hub) | **30,532,122,624** | 6,919,161,856 | 1,334,625,280 (+50,331,648 for a stored copy of the embedding = Hub's 1,384,956,928) | 15,706,484,224 |
| **active per token** (derived) | **3,353,032,704** (11.0%) | 1,282,017,280 (18.5%) | 428,655,616 (32.1%) | 2,661,150,208 (16.9%) |
| **weights on disk** (Hub file sizes) | **56.87 GiB** | 12.89 GiB | **5.16 GiB** | 29.26 GiB |
| KV cache per token, bf16 (derived) | 96.0 KiB | 128.0 KiB | 48.0 KiB | 30.4 KiB (latent) |
| license | Apache-2.0 | Apache-2.0 | Apache-2.0 | "other" (DeepSeek's own) |

Cross-checks that are independent of my arithmetic: the Qwen3-30B-A3B model card states "30.5B total, 3.3B activated, 48 layers, 32 Q / 4 KV heads, 128 experts, 8 activated"; the Granite card states 1.3B total and 400M active. Both agree with the derived rows.

**Worked derivation, Qwen3-30B-A3B** (the script reproduces all four):

- Attention per layer: `q` 2048×4096 + `k` 2048×512 + `v` 2048×512 + `o` 4096×2048 = 18,874,368, plus the two per-head norms (2×128) = 18,874,624. Two block norms 2×2048 = 4,096. Router 2048×128 = 262,144. Fixed part: **19,140,864**.
- One expert: 3 × 2048 × 768 = **4,718,592** (gate, up, down), i.e. 9,437,184 bytes = exactly 9 MiB in bf16.
- Layer: 19,140,864 + 128 × 4,718,592 = 623,120,640. Forty-eight layers: 29,909,790,720. Add the untied embedding and head 2 × 151,936 × 2048 = 622,329,856 and the final norm 2,048: **30,532,122,624**. The Hub says 30,532,122,624.
- Active: 19,140,864 + 8 × 4,718,592 = 56,889,600 per layer; ×48 = 2,730,700,800; plus 622,331,904 = **3,353,032,704**. That is the "A3B": 3.35 billion, 11.0% of the model, with 95.0% of all weights in experts.

One pleasant consequence: Qwen3-30B-A3B's KV cache per token (48 layers × 2 × 4 × 128 = 49,152 values = 96 KiB) is *smaller* than the dense Qwen3-1.7B's (112 KiB), because it has 4 KV heads instead of 8.

## 2. What our model code lacks, per candidate (read from our code and `transformers` 5.24.1)

"Knob" means a new off-by-default `ModelConfig` field with a bit-identical default test, per the `add-model-knob` checklist. "Import step" means a transformation in `hf_import.py`, no model change.

| candidate | new knobs | import steps / refusals |
|---|---|---|
| **Qwen3-30B-A3B** | **1:** `head_dim` decoupled from `d_model // n_heads` (set at `attention.py:127`, also `budget.py:56` and three scripts) | per-expert names map 1:1 (`mlp.gate.weight`, `mlp.experts.J.{gate,up,down}_proj.weight`); refuse `mlp_only_layers`≠[], `decoder_sparse_step`≠1, sliding window, rope scaling; **streaming loader** (below) |
| OLMoE | **3:** no top-k renormalisation; QK-norm over the whole projection (q: 2048 wide, k: 2048 wide); RMSNorm epsilon 1e-5 (the config is silent; `OlmoeConfig` defaults to 1e-05, our `RMSNorm` is fixed at 1e-6) | same names as Qwen3-MoE; refuse `clip_qkv`≠null |
| Granite | **4 scalars:** attention scale 0.015625 (= 1/64, where 1/√64 = 0.125 is the default), embedding ×12, residual-branch ×0.22, logits ÷6 | split fused `input_linear` (gate and up) and `output_linear` per expert; the file also stores `lm_head.weight` although embeddings are tied; fp32 file |
| DeepSeek-V2-Lite | **≥ 5:** first layer dense in an MoE stack (a second FFN width); no top-k renormalisation; latent RMSNorm (`kv_a_layernorm`) that our MLA lacks; YaRN frequencies; attention scale × mscale² = **1.5896** | split fused `kv_a_proj_with_mqa` into latent and rope key, `kv_b_proj` per head into `w_uk` and `w_uv`, fused `q_proj` into content and rope; **permute rope rows** (interleaved → rotate-half); split the 2 shared experts (stored as one MLP of width 2816) into two; refuse `routed_scaling_factor`≠1, group-limited routing |

Our MLA ([attention.py:311](../../qwenmoe/model/attention.py#L311)) happens to have the right head sizes for V2-Lite (content 128, rope 64, value 128 for `d_model` 2048 and 16 heads), but it has no layer norm on the latent, separate `w_kr`, and no scale knob.

## 3. The machine (measured 2026-12-06 evening)

| | free / total | what it decides |
|---|---|---|
| disk (`df /System/Volumes/Data`) | **38 GiB free** of 460 GiB (92% used; was 24 GB at plan time, 32 GiB at my last check, so it moves) | Granite 5.16 GiB leaves 32.8 GiB. OLMoE 12.89 leaves 25.1. DeepSeek-V2-Lite 29.26 leaves **8.7**, below the 10 GB our `watch_run` tests need. Qwen3-30B-A3B 56.87 does not fit. |
| RAM | 24 GiB | fp32 model: Granite 4.97 GiB fits, OLMoE 25.78 GiB does not |
| `runs/scale_300m*` | 11 GB + 3.7 GB, char-level TinyStories checkpoints no task uses | the plan's "free space first" candidate. **Not needed any more and not touched.** |

**The loader.** [`load_qwen3`](../../qwenmoe/infer/hf_import.py#L343) calls `read_safetensors`, which loads *every* tensor into one dict, and builds the model in the default dtype (float32) before `.to(dtype)`. Memory owned = 4 bytes per parameter for the fp32 model: Granite 4.97 GiB (fine); OLMoE 25.78 GiB (more than the 24 GiB of RAM); Qwen3-30B-A3B 113.74 GiB (derived; the rented machine's RAM is unknown, so the loader must not assume it). **Correction (journal 068, measured):** this paragraph first added the file's size (10.1, 38.7 and 170.6 GiB). `safetensors` maps the file, so it is reclaimable cache, not memory owned; Granite's old loader measured 5.34 GiB, not 10.1. Task 26 therefore adds a loader that builds the model directly in the target dtype and copies one tensor at a time. This is true for any real MoE and is not a model knob.

**On the GPU.** An "80 GB" card is about 74.5 GiB. Qwen3-30B-A3B's weights take 56.87 GiB, leaving about 17.6 GiB for the KV cache, activations and workspace; the KV cache costs 96 KiB per token, so at most about 190,000 tokens of cache before any other use (an upper bound, not a plan). A 48 GB card (44.7 GiB) cannot hold the weights; that is the multi-GPU territory of tasks 21-22.

## 4. Findings that change tasks 26-29

**(a) Tiny random models carry the real file layout.** I built a tiny random model of each family with `transformers` 5.24.1 and saved it. The tensor names are exactly the Hub's: `mlp.experts.J.{gate,up,down}_proj.weight` for Qwen3-MoE, OLMoE and DeepSeek-V2, the fused `block_sparse_moe.input_linear` / `output_linear` / `router.layer` for Granite. (Transformers 5 keeps the experts fused in memory, yet its saved files use per-expert names.) So task 26's name-map tests can run on a saved tiny model with no download, as task 8a did for dense Qwen3. This was checked by listing keys, not by loading the result into our model.

**(b) The expert dispatch copies weights every step. ESTIMATED, not measured.** [`dispatch_batched`](../../qwenmoe/model/moe.py#L322) and [`dispatch_gather`](../../qwenmoe/model/moe.py#L409) call `_stack_expert_weights` ([moe.py:310](../../qwenmoe/model/moe.py#L310)), which `torch.stack`s the weights of every expert that received a token into a new tensor, in every layer, every step. For our own 8-expert model that was cheap; at Qwen3-30B-A3B's scale it is the bulk of a step. Under the assumption that each token picks 8 of 128 experts uniformly and independently, `T` tokens touch `K = 128 · (1 − (1 − 8/128)^T)` distinct experts (worked: `T` = 16, `0.9375^16 = 0.3561`, `K = 82.4`), and each expert is 9 MiB:

| tokens in the step `T` | distinct experts `K` | copied per step (48 layers) |
|---|---|---|
| 1 | 8.0 | 3.38 GiB |
| 4 | 29.1 | 12.29 GiB |
| 16 | 82.4 | 34.77 GiB (64% of the model) |
| 64 | 125.9 | 53.13 GiB |
| 256 | 128.0 | 54.00 GiB (every expert weight) |

Real routing is skewed, so the true `K` is smaller; this is an upper-leaning estimate and the mechanism, not a measurement. A step that must read each expert's weights once now reads, writes and reads them again. This is the first thing task 29 should profile, and it is separate from the 43% token-to-expert movement of [044](../moe-modernization/044-forty-five-minutes-on-a-real-h100.md) (a training-time cost). Removing it (indexing into the parameters instead of stacking, or a grouped matmul) is a new task, not part of this plan; the plan only promised to measure and attribute.

**(c) The GPU model shares the dense model's tokenizer.** `tokenizer.json` sha256 `aeb13307…dae4` for both Qwen3-30B-A3B (Hub) and the local Qwen3-1.7B (snapshot `70d244c`). One `replay.py` workload file, one `HFTokenizer`, and a dense-vs-MoE comparison where the only difference is the model. OLMoE (50,304) and Granite (49,152) have their own vocabularies and would each need their own workload tokenisation.

## What the plan's table got wrong

| claim in design.md (from memory) | what the files say |
|---|---|
| Granite "~2.6 GB" | stored **fp32**, **5.54 GB** (5.16 GiB). 2.6 GB is the bf16 size of the same weights (2.49 GiB), which is not what is on the Hub. |
| OLMoE gaps: no renormalisation, full-width QK-norm | both true; it **also** needs RMSNorm eps 1e-5 (a third knob the table missed) |
| Granite gaps: scaling multipliers | true, but the attention one is a *scale* (1/64, not 1/√64), and the experts are fused tensors with a duplicate `lm_head` |
| DeepSeek-V2-Lite: "MLA dimensions that may not match", "possibly RoPE scaling" | dimensions match; the real gaps are the latent norm, interleaved RoPE (import-time permutation), fused projections, **YaRN is on, and multiplies the attention scale by 1.59** |
| Qwen3-30B-A3B: needs decoupled `head_dim`; same family as the dense model | confirmed on both counts, plus: the tokenizer is byte-identical |
| sizes ~60 / ~14 / ~31 GB | 61.07 / 13.84 / 31.41 GB (decimal), correct; they are 56.87 / 12.89 / 29.26 GiB |

## Update, 2026-12-06 (later the same day): the 80 GB card is not on the table

The first version of this entry chose Qwen3-30B-A3B for "the GPU". The user pointed out that they do not have an 80 GB card and that the model cannot load on this Mac. That was my gap: the plan said "rented GPU", and I picked a model that needs the most expensive class of card without pricing it or asking. The facts in sections 1-4 stand; the choice changes. Fit, from the weight sizes derived above (bf16 weights only, no KV cache or workspace):

| model | weights | 24 GB card (~22.3 GiB) | 48 GB card (~44.7 GiB) | 80 GB card (~74.5 GiB) | this Mac (24 GiB RAM) |
|---|---|---|---|---|---|
| **Granite-3.0-1B-A400M** | 2.49 GiB bf16 (5.16 fp32 on disk) | yes | yes | yes | **yes, fp32** |
| OLMoE-1B-7B | 12.89 GiB | yes | yes | yes | bf16 only, tight, unmeasured |
| DeepSeek-V2-Lite | 29.26 GiB | no | yes | yes | no |
| Qwen3-30B-A3B | 56.87 GiB | no | no | yes | no |

**Decision (the user's):** Granite-3.0-1B-A400M is the real MoE. The user also said they believe it fits in their memory, which agrees with the derived 10.1 GiB loader peak (file 5.16 GiB plus an fp32 model of 4.97 GiB). That is arithmetic; it has not been run, because nothing is downloaded yet. Before the download, free disk is re-measured (38 GiB at the last check; Granite needs 5.16 GiB).

**What Granite gives the study.** Real trained routing (32 experts, top-8, 24 layers) on the machine the work is done on; fp32 parity against `transformers` at a tight tolerance; every engine feature (paged cache, prefix cache, speculation, chunked prefill, the gather path) checked on real weights, with 429M active parameters so a run takes minutes, not hours. What it cannot give: anything about a model large enough to need several experts per device (expert parallelism stays estimated), or a CUDA number.

**Quantization as the demonstration (future work, not started).** The code exists ([061](061-quantization.md)): weight-only int8 and int4, group 64, fp16 scales; it converts expert, shared-expert, attention and head weights and never the router, norms or embedding. Stored bytes per weight are `bits/8 + 2/64` (derived): int8 **1.03125**, int4 **0.53125**, against 4 for fp32. For Granite's 1,207,959,552 expert weights that is **4.500 GiB fp32 → 1.160 GiB int8 → 0.598 GiB int4** (derived; the whole-model number and the quality cost are to be measured). Three things only a trained MoE can show, each a measurement for later: (1) the quality cost on a trained model with the experts quantized; (2) how often quantizing the **router** would change a token's top-8 set (journal 061 measured 7.81% at int4 on our undertrained router; a trained one is unknown, and the router stays excluded in the converter either way); (3) whether quantization is still slower at this expert count, since `_stack_expert_weights` reads `QuantLinear.weight`, which **dequantizes to float32 every step** (so the estimate in finding (b) is an under-count for quantized experts; unmeasured). Earlier runs found every weight-quantized variant slower than fp32 (061); nothing here says Granite will differ.

### What can be done later (noted at the user's request, none scheduled)

1. **Quantize Granite** as the demonstration: bytes, quality on a trained MoE, the router top-8 flip rate, the int8 KV cache.
2. **Stop dequantizing experts every step** (dequantize-once or a fused dequantize-matmul), to test whether quantized MoE can stop being slower.
3. **Remove the per-step expert-weight copy** in `_stack_expert_weights`; profile first.
4. **n-gram speculation on a real MoE** (Granite has no MTP heads).
5. **A bigger real MoE if hardware appears:** OLMoE (24 GB card), DeepSeek-V2-Lite (48 GB), Qwen3-30B-A3B (80 GB).
6. **Granite in vLLM and SGLang** on a rented GPU, if their versions support it (unchecked).

The same list is in `tasks.md` after task 30.

## What this changes

- **Task 26** imports **Granite** (four scalar knobs, fused-expert split, the duplicate `lm_head` check, a streaming loader, refusals), tested first on tiny random Granite models saved by `transformers`, then on the real weights on this laptop. Other families (Qwen3-MoE with its `head_dim` knob, OLMoE, DeepSeek) would be separate branches of the same importer, each with a name map, strict loading and refusals; none is scheduled.
- **Task 27** runs the matrix on tiny random Granite configs and then real-weight fp32 parity on this laptop.
- **Task 29** (`[GPU]`) is no longer pinned to an 80 GB card. It needs a GPU only for CUDA numbers, and Granite fits the smallest rental. It keeps the named first suspect (expert stacking).
- **design.md's candidate table** is superseded by section 1 above.

## What this rules out

- **Qwen3-30B-A3B** (the first choice, withdrawn): needs an 80 GB card, which is not available, and cannot load here.
- **DeepSeek-V2-Lite** stays the open engines' reference model but not ours first: five or more changes with the least-verified ones (YaRN, interleaved RoPE, MLA reshaping) all in one model, 29.26 GiB that nearly fills the disk, a non-Apache license. It remains task 29's optional extra.
- **OLMoE** loses to Granite on the laptop (it cannot be held in fp32) and costs three knobs; it is the next candidate if a 24 GB card is rented.
- **A fully trained-here MoE** was already out ([044](../moe-modernization/044-forty-five-minutes-on-a-real-h100.md), [045](../moe-modernization/045-what-to-optimize-next.md)).

## Tests

No code in `qwenmoe/`, `scripts/` or `tests/` changed, so the suite was **not re-run**; the last full run was 1675 passed, 2 skipped (journal 065, section 7). The derivation script `figures/066/derive_066.py` was run and its `assert`s hold: the four derived parameter totals equal the Hub's, and the two tokenizers match. No math document accompanies this entry: the only arithmetic is parameter counting, which the script holds, and nothing in the model is touched.

## Limits

- **No weights were downloaded**, so everything about tensor *contents* is unchecked: that Granite's stored `lm_head.weight` equals its embedding; which half of `input_linear` is gate and which is up (read from `GraniteMoeExperts`: `gate, up = linear(...).chunk(2)`, so gate first, to be confirmed against logits in task 26b); DeepSeek's interleaved-to-rotate-half permutation.
- OLMoE's epsilon is `transformers`' default for a config that does not state it. DeepSeek's YaRN `attention_factor` inside the rotary embedding was not read in full; the 1.5896 factor is the attention-scale part only.
- **Open-engine support is not checked.** vLLM and SGLang are not installed here; that Qwen3-30B-A3B runs in the versions on the rented machine is checked there ([design risk 3](../../.kiro/specs/inference-engineering/design.md)).
- The expert-copy table assumes uniform independent routing and counts only stacked expert weights. It is an estimate of a mechanism; the measured number comes from task 29.
- The config says `max_position_embeddings` 40,960; the model card says 32,768 native context. Neither is used (our engine caps context itself).
- Disk space moves (24 GB, 32 GiB, now 38 GiB): re-measure before any download. The "must not fall below 10 GB" figure is `watch_run`'s test threshold, not a physical limit.

## Questions that might come to mind

**Why not the model with the fewest changes, Qwen3-30B-A3B?** It was the first choice and has one knob, but it needs an 80 GB card and cannot load on this Mac. Fewest changes does not matter if the model cannot be run.

**Why Granite and not OLMoE?** OLMoE's weights do not fit in float32 (25.78 GiB against 24 GiB of RAM) and need three knobs, while Granite fits with room, costs four trivial scalars, and gives the only tight-tolerance real-weight check available on this machine.

**Is "A3B" really 3 billion?** 3.35 billion by the derivation, 3.3B on the model card.

**Why does the expert-copy cost grow with batch size, when MoE is meant to read less?** A single token reads 8 experts of 128 (6.25%). Sixteen tokens already touch about 64% of them. Mixture-of-experts saves memory traffic at small batch and gives most of it back at large batch; our stacking makes it worse by writing what it reads.

**Does this change anything already written?** No. Phases 0-5 and every earlier entry are untouched; this adds an entry beside them.

**What happens to the 300M checkpoint?** Nothing: it stays the correctness checkpoint ([065](065-preparing-for-the-gpu.md) section 7).

## Sources

- Hub files, fetched 2026-12-06: [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B), [allenai/OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924), [ibm-granite/granite-3.0-1b-a400m-base](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base), [deepseek-ai/DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite). Commit hashes are in [`hub_facts.json`](../figures/066/hub_facts.json).
- Yang et al., [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).
- Muennighoff et al., [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060).
- DeepSeek-AI, [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434).
- Peng et al., [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071).
- IBM, [Granite 3.0 Language Models](https://github.com/ibm-granite/granite-3.0-language-models/blob/main/paper.pdf) (the link the model card gives for its report; it is a PDF in IBM's repository, not an arXiv paper).
- `transformers` 5.24.1 modelling code: `qwen3_moe`, `olmoe`, `granitemoe`, `deepseek_v2` (installed in this repo's `realmodel` group).
