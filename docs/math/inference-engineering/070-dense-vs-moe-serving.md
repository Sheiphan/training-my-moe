# 070 — Dense against mixture-of-experts on one laptop: the bytes say Granite should win, the clock says it loses

**Companion to** [journal 070](../../../journey_of_a_model/inference-engineering/070-dense-vs-moe-serving.md). Every number below is
reproduced by [`verify_070_dense_vs_moe.py`](verify_070_dense_vs_moe.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code |
| **COMPUTED** | Parameter counts through the real `budget` / `moe_stats` functions: Qwen3-1.7B from its published shape, Granite from its committed `config.json` |
| **MEASURED** | Pinned inputs: the static-batch decode step of both models (`scripts/bench_batch.py`, MPS, float32, median of 3; git-ignored JSON, re-read by the script when present) and journal 069's touched-expert means |
| **DERIVED** | A floor: bytes ÷ this laptop's measured copy bandwidth (213.4 GB/s). A lower bound on a step, not a prediction of it |

## Part 1 — The bytes a step must read (HAND, then COMPUTED)

A decode step reads every weight it multiplies by. A **dense** model multiplies by all of them, so its step reads all of them whatever the batch. A **mixture of experts** reads the shared part plus the experts some token of the batch chose (journal 062, 069).

**Qwen3-1.7B** (28 layers, $d=2048$, 16 query and 8 key/value heads of width 128, $d_\text{ff}=6144$, vocabulary 151,936, tied embedding):

| piece | parameters |
|---|---|
| attention per layer: $2048\cdot2048 + 2\cdot2048\cdot1024 + 2048\cdot2048$ | $12{,}582{,}912$ |
| dense FFN per layer: $3\cdot2048\cdot6144$ | $37{,}748{,}736$ |
| per layer with the two RMSNorm gains and the per-head q/k norm gains | $50{,}336{,}000$ |
| tied embedding (also the output head): $151{,}936\cdot2048$ | $311{,}164{,}928$ |
| **total** $=311{,}164{,}928 + 28\cdot50{,}336{,}000 + 2{,}048$ | $\mathbf{1{,}720{,}574{,}976}$ |

(the number journal 052 asserts against the Hub). In fp32 a step reads **6,882,299,904 B**.

**Granite-3.0-1B-A400M** reads $4\,(126{,}665{,}728 + 24\,t\cdot1{,}572{,}864)$ bytes when each layer touches $t$ experts (math doc 069, Part 2). With journal 069's measured $t$:

| batch | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| $t$ (measured) | 8.00 | 13.16 | 20.09 | 25.42 | 29.16 |
| Granite MB | 1,714.6 | 2,494.3 | 3,539.8 | 4,345.3 | 4,909.5 |
| Qwen3 MB | 6,882.3 | 6,882.3 | 6,882.3 | 6,882.3 | 6,882.3 |
| Qwen3 ÷ Granite | 4.01 | 2.76 | 1.94 | 1.58 | 1.40 |

**On bytes, Granite reads less than Qwen3-1.7B at every batch size measured here.**

## Part 2 — The floor in milliseconds, and where each model stands (DERIVED from a MEASURED bandwidth)

At 213.4 GB/s a step cannot take less than bytes ÷ bandwidth: **32.25 ms** for Qwen3 (every batch size), **8.03 ms** for Granite at one token, rising to 23.0 ms at 16. Measured decode step $(t_{32}-t_1)/31$, equal-length 64-token prompts, median of 3:

| batch | Qwen3 step | × its floor | Granite step | × its floor | Granite ÷ Qwen3 (time) | tok/s Qwen3 / Granite |
|---|---|---|---|---|---|---|
| 1 | 47.9 ms | **1.48** | 80.3 ms | **10.0** | **1.68** | 19.3 / 11.4 |
| 2 | 52.1 | 1.62 | 94.8 | 8.1 | 1.82 | 34.5 / 19.2 |
| 4 | 64.8 | 2.01 | 143.0 | 8.6 | 2.20 | 53.7 / 26.0 |
| 8 | 91.5 | 2.84 | 181.6 | 8.9 | 1.99 | 72.8 / 39.9 |
| 16 | 89.5 | 2.78 | 215.1 | 9.3 | 2.40 | 128.1 / 63.0 |

The dense model runs within 1.5× of its byte floor at one token; the mixture of experts runs 8–10× above its own. **The model that reads 1.4 to 4 times fewer bytes is slower at every batch size**, by 1.7× to 2.4× per step, and its throughput is lower at every one (about 0.5–0.6× Qwen3's). The comparison is *not* about model quality: the two models differ in size, training data and tokenizer, and nothing here judges their outputs.

**Prefill plus the first token** (64-token prompts), compute-bound where Granite's 4× fewer active weights should help: one request 170.5 ms (Qwen3) against 318.5 ms (Granite), ×1.87; sixteen requests 1,327.7 against 1,436.7, ×1.08. The gap closes as the prefill grows.

## Part 3 — How much of the gap is the copy? (HAND on MEASURED pins)

Granite's B=1 step minus its byte floor is $80.31-8.03 = 72.3$ ms. Journal 069 measured the per-step expert-weight copy at **21.1 ms** at one token, in the engine: **29%** of that gap. The other 71% is **unexplained**: it is not attributed to dispatch overhead, kernel launches or anything else, because none of those was measured. The 21.1 ms was measured in the engine (62.4 ms step) and the 80.3 ms in the static-batch harness; the two harnesses are not mixed in any ratio, only compared here as orders of magnitude (the copy is a fixed cost of the expert path in both).

## Symbols

| Symbol | Meaning |
|---|---|
| $t$ | distinct experts a layer touches in a step |
| floor | bytes read ÷ measured bandwidth; the time a bandwidth-bound step cannot beat |
| × floor | measured step ÷ floor: how far a model is from its own roofline |

## Questions that might come to mind

**Does this show MoE is slower than dense?** No. It shows that **our MoE implementation on this laptop's GPU in float32** is slower than dense Qwen3-1.7B, per step, at the batch sizes and lengths measured, despite reading fewer bytes. A fused kernel, a GPU with different bandwidth/launch characteristics, or half precision could change it; none of that was measured.

**Why does Qwen3 sit at ×2.8 of its floor at 16 but ×1.5 at 1?** Not isolated: at 16 rows attention over the cache and the larger activations also move, which the weight-bytes floor leaves out.

**Why not use the engine's step?** The static-batch harness (`generate_batch`) is the one `bench_batch.py` runs for any model; it gave both models the same conditions. The engine's B=1 Granite step in journal 069 was 62.4 ms against 80.3 ms here, and the difference is the harness, not the model.

## Sources

Journals [052](../../../journey_of_a_model/inference-engineering/052-a-real-model-through-the-same-engine.md), [062](../../../journey_of_a_model/inference-engineering/062-moe-inference.md), [069](../../../journey_of_a_model/inference-engineering/069-moe-inference-on-real-routing.md); [Qwen3 technical report](https://arxiv.org/abs/2505.09388); [Granite 3.0 models](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [069 MoE inference on real routing](069-real-moe-inference.md) · next: (none yet: journal entries 039+ have no math doc)

**This doc adds to the architecture:** the bytes a decode step must read: Qwen3-1.7B's 1,720,574,976 parameters (built from its shape: 4 x 1,720,574,976 = 6,882,299,904 B every step) against Granite's shared part plus the experts touched (1,715 MB at one token, 4,910 MB at sixteen: 4.0 to 1.4 times fewer), the floor each implies at this laptop's measured 213.4 GB/s (32.25 ms against 8.03 ms at one token), and where each measured step sits above its own floor (Qwen3 x1.48, Granite x10.0 at one token; Granite's step 1.68 to 2.40 times Qwen3's); the expert copy of 069 accounts for 29% of Granite's gap, the rest is unexplained. (Code: `qwenmoe/infer/budget.py, scripts/bench_batch.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Dense against MoE on one laptop: the byte floor of a step, how far each model sits above it | [070 · Part 2 — The floor in milliseconds, and where eac...](070-dense-vs-moe-serving.md#part-2--the-floor-in-milliseconds-and-where-each-model-stands-derived-from-a-measured-bandwidth) | [journal 070](../../../journey_of_a_model/inference-engineering/070-dense-vs-moe-serving.md) | [`qwenmoe/infer/budget.py:119`](../../../qwenmoe/infer/budget.py#L119) |

**Verified by:** [`verify_070_dense_vs_moe.py`](verify_070_dense_vs_moe.py) (`uv run python docs/math/inference-engineering/verify_070_dense_vs_moe.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 069's touched-expert means and 062's byte arithmetic, 052's parameter count and 065's measured bandwidth**; the step times are MEASURED pins the script re-reads from the git-ignored JSON when it exists. See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-065). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["070 · Dense against MoE on one laptop"]
    DESC["<b>What this doc adds:</b><br/>the bytes a decode step must read: Qwen3-1.7B's<br/>1,720,574,976 parameters (built from its shape: 4 x<br/>1,720,574,976 = 6,882,299,904 B every step) against<br/>Granite's shared part plus the experts touched (1,715 MB<br/>at one token, 4,910 MB at sixteen: 4.0 to 1.4 times<br/>fewer), the floor each implies at this laptop's measured<br/>213.4 GB/s (32.25 ms against 8.03 ms at one token), and<br/>where each measured step sits above its own floor (Qwen3<br/>x1.48, Granite x10.0 at one token; Granite's step 1.68 to<br/>2.40 times Qwen3's); the expert copy of 069 accounts for<br/>29% of Granite's gap, the rest is unexplained"]
  end
  subgraph G_data["Data and tokens"]
    TOK["BPE tokenizer"]
    DATA["Data pipeline: pack, split, windows"]
    IDS["input_ids"]
  end
  subgraph G_model["Model"]
    EMB["Embedding"]
    FNORM["final RMSNorm"]
    HEAD["lm_head (tied to embedding)"]
    AUXC["combine aux losses (mean over layers)"]
    MTP["MTP heads: extra-token prediction"]
  end
  subgraph G_block["Decoder block x L"]
    N1["attn_norm (RMSNorm)"]
    POS["Positional: NoPE / RoPE / ALiBi"]
    ATTN["Attention: GQA, causal softmax"]
    MLA["MLA: latent-compressed KV (alt. to GQA)"]
    SDPA["Fused SDPA path"]
    QKN["QK-norm: RMSNorm on q, k"]
    DOCM["Document-boundary mask"]
    KVC["KV cache + position offset"]
    R1["residual add: x + attention"]
    N2["moe_norm (RMSNorm)"]
    ROUTER["Router: softmax, top-k"]
    EXPERTS["Routed SwiGLU experts"]
    SHARED["Shared expert (every token)"]
    AUXLOSS["Load-balancing aux loss"]
    SIG["Sigmoid scoring + router z-loss"]
    SEQBAL["Per-sequence balance loss"]
    BATCH["Batched expert dispatch"]
    R2["residual add: x + MoE"]
  end
  subgraph G_train["Training"]
    LOSS["Cross-entropy next-token loss"]
    OPT["AdamW + backward + step"]
    CLIP["param groups, tuned AdamW, grad clipping"]
    LR["LR schedule: warmup, stable, decay floor (WSD)"]
    MUON["Muon optimizer (hidden matrices)"]
    INIT["Principled init: trunc-normal, depth-scaled"]
    AUTOCAST["bf16 autocast"]
    ZLOSS["Output z-loss"]
    GACC["Gradient accumulation (fair re-match)"]
    SAMPLER["StepOffsetSampler + checkpoint retention"]
  end
  subgraph G_infer["Inference"]
    GEN["generate(): decode loop"]
    SAMP["min-p + repetition penalty"]
    CAP["Capacity, overload and faults: sustainable rate, replicas, bounded queue, watchdog"]
    STREAM["Streaming: per-request seeds, stop strings, incremental detokenization"]
    BUDGET["KV budget + decode roofline: bytes, FLOPs, floor"]
    BENCH["Benchmark harness: percentiles, open vs closed loop"]
    PROF["Decode profile: 60 host syncs per step"]
    PADMASK["Per-row positions + padding mask"]
    MOEPAD["MoE token_mask: pads never reach the router"]
    REAL["Real model: dense Qwen3-1.7B via hf_import"]
    BATCHGEN["Batched generation: slots, padding waste, roofline check"]
    PAGED["Paged KV cache: blocks, block tables, gather"]
    ENGINE["Continuous-batching engine: scheduler, preemption"]
    CHUNK["Chunked prefill: long prompts beside decode rows"]
    PREFIX["Prefix cache: chained block keys, verified hits, LRU"]
    SPEC["Speculative decoding: draft, verify in one forward, roll back"]
    QUANT["Quantization: int8/int4 weights, int8 KV cache, dequantize-then-matmul"]
    MOEINF["MoE at inference: experts touched, imbalance, expert-parallel straggler, gather path"]
    SERVE["Serving surface: HTTP + SSE, one engine thread, metrics, readiness, drain"]
    HALF["Half precision on a device: float32 positions and sampling, engine error against float32"]
    GRANITE["Real MoE import: Granite's four scalars, fused experts split, streaming loader"]
    DENSEMOE["Dense against MoE on one laptop: the byte floor of a step, how far each model sits above it"]
    MOEREAL["MoE inference on real routing: experts touched from popularity, the N/k imbalance bound, the per-step expert-weight copy"]
  end
  subgraph G_tool["Analysis and tooling"]
    SCALE["Scaling utils: count_params, Chinchilla budget"]
    ABL["Multi-seed bands, param-matched d_ff"]
    BUDG["MoE budget note"]
    PRES["BASELINE_V2 / FINEGRAINED presets"]
    BAL["Expert load, CV, routing entropy"]
    SPREAD["Attention-logit spread"]
    ROOF["MFU + roofline: why the MoE dispatch is slow"]
  end
  POS --> ATTN
  TOK -->|encode| IDS
  DATA -->|windows| IDS
  IDS --> EMB
  EMB --> N1
  N1 --> ATTN
  ATTN --> R1
  EMB -.->|skip| R1
  N1 -.->|or| MLA
  MLA -.-> R1
  SDPA -.->|same result| ATTN
  QKN -.->|norm q,k| ATTN
  DOCM -.->|block cross-doc| ATTN
  IDS -.->|eos ids| DOCM
  KVC -.->|reuse K,V| ATTN
  R1 --> N2
  N2 --> ROUTER
  N2 --> SHARED
  ROUTER -->|top-k| EXPERTS
  EXPERTS --> R2
  SHARED --> R2
  R1 -.->|skip| R2
  SIG -.->|scoring| ROUTER
  BATCH -.->|same result| EXPERTS
  ROUTER --> AUXLOSS
  AUXLOSS --> AUXC
  ROUTER --> SEQBAL
  SEQBAL --> AUXC
  R2 --> FNORM
  FNORM --> HEAD
  R2 --> MTP
  MTP -->|extra losses| LOSS
  HEAD -->|logits| LOSS
  DATA -->|targets| LOSS
  HEAD --> ZLOSS
  ZLOSS --> LOSS
  AUXC --> LOSS
  LOSS -->|grads| CLIP
  CLIP --> OPT
  CLIP --> MUON
  LR -.->|lr| OPT
  LR -.->|lr| MUON
  GACC -.->|loss / G| LOSS
  INIT -.-> EMB
  INIT -.-> ATTN
  INIT -.-> EXPERTS
  AUTOCAST -.->|whole forward| EMB
  HEAD -->|logits| GEN
  GEN -.->|append token| IDS
  SAMP -.-> GEN
  GEN -.-> KVC
  ROUTER -.-> BAL
  ATTN -.-> SPREAD
  STREAM -.->|merges, faster| TOK
  STREAM -.->|int32 tokens| DATA
  SAMPLER -.->|window offsets| DATA
  ROOF -.->|explains its cost| BATCH
  BUDGET -.->|sizes its bytes| KVC
  GEN -.->|timed by| BENCH
  BUDGET -.->|floor to compare| BENCH
  BENCH -.->|gap to explain| PROF
  PROF -.->|its syncs + re-stacking| BATCH
  PADMASK -.->|hides padding| ATTN
  PADMASK -.->|per-row positions| POS
  MOEPAD -.->|drops pads first| ROUTER
  PADMASK -.->|same batch| MOEPAD
  REAL -.->|same arithmetic| BUDGET
  REAL -.->|contrast: device-bound| PROF
  PADMASK -.->|makes ragged batches exact| BATCHGEN
  MOEPAD -.->|pads out of routing| BATCHGEN
  BUDGET -.->|floor per batch size| BATCHGEN
  REAL -.->|Part B model| BATCHGEN
  BATCHGEN -.->|same batch, paged storage| PAGED
  KVC -.->|same protocol, same K/V| PAGED
  BUDGET -.->|bytes it reserves| PAGED
  PAGED -.->|one block table per request| ENGINE
  BATCHGEN -.->|static -> continuous| ENGINE
  PADMASK -.->|ragged decode rows| ENGINE
  ENGINE -.->|same scheduler, smaller steps| CHUNK
  PAGED -.->|chunks write into blocks| CHUNK
  PAGED -.->|shares full blocks| PREFIX
  CHUNK -.->|prefill starts at any token| PREFIX
  ENGINE -.->|admission looks up a prefix| PREFIX
  ENGINE -.->|each event carries text| STREAM
  TOK -.->|token_bytes| STREAM
  ENGINE -.->|verify forward per decode row| SPEC
  PAGED -.->|truncate rolls the cache back| SPEC
  MTP -.->|the head as a drafter| SPEC
  STREAM -.->|one draw per committed token| SPEC
  ENGINE -.->|converts a copy of the model| QUANT
  PAGED -.->|int8 rows in blocks| QUANT
  BUDGET -.->|bytes per weight, bytes per token| QUANT
  ROUTER -.->|real routing counts| MOEINF
  EXPERTS -.->|which experts a step reads| MOEINF
  ENGINE -.->|gather threshold per forward| MOEINF
  BUDGET -.->|uniform-routing floor, measured| MOEINF
  ENGINE -.->|one thread owns it; add_request / cancel / step| SERVE
  STREAM -.->|text deltas become SSE events| SERVE
  SERVE -.->|a measured curve, an SLO, a bounded queue, a watchdog| CAP
  QUANT -.->|bf16, the one speedup: what it may round| HALF
  ENGINE -.->|checked against generate() on the device| HALF
  REAL -.->|a second family in the same importer| GRANITE
  ROUTER -.->|same weights: softmax over top-k logits = renormalised top-k| GRANITE
  EXPERTS -.->|fused tensors split into per-expert w_gate / w_up / w_down| GRANITE
  MOEINF -.->|the same measurements on a trained router| MOEREAL
  GRANITE -.->|the real MoE that is measured| MOEREAL
  EXPERTS -.->|the stacked expert weights copied every step| MOEREAL
  MOEREAL -.->|the real-router measurements it builds on| DENSEMOE
  REAL -.->|the dense model it is compared with| DENSEMOE
  BUDGET -.->|bytes a step must read| DENSEMOE
  DESC ~~~ TOK
  classDef foundation fill:#bfdbfe,stroke:#1d4ed8,color:#1f2937
  classDef modern fill:#bbf7d0,stroke:#15803d,color:#1f2937
  classDef evaluation fill:#e9d5ff,stroke:#7e22ce,color:#1f2937
  classDef hardware fill:#fed7aa,stroke:#c2410c,color:#1f2937
  classDef inference fill:#fecdd3,stroke:#be123c,color:#1f2937
  classDef cur fill:#fde68a,stroke:#b45309,stroke-width:4px,color:#111827,font-weight:bold
  classDef desc fill:#FBF9F3,stroke:#9ca3af,color:#111827,text-align:left
  class TOK,DATA,IDS,EMB,FNORM,HEAD,AUXC,N1,POS,ATTN,R1,N2,ROUTER,EXPERTS,SHARED,AUXLOSS,R2,LOSS,OPT,GEN,SCALE foundation
  class MTP,MLA,SDPA,QKN,DOCM,KVC,SIG,SEQBAL,BATCH,CLIP,LR,MUON,INIT,AUTOCAST,ZLOSS,SAMP modern
  class GACC,ABL,BUDG,PRES,BAL,SPREAD evaluation
  class SAMPLER,ROOF hardware
  class CAP,STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX,SPEC,QUANT,MOEINF,SERVE,HALF,GRANITE,MOEREAL inference
  class DENSEMOE cur
  class DESC desc
```

**How we got here (every doc up to and including this one):**

| | math doc | journal | what it added |
|---|---|---|---|
|  | [004 Attention (GQA)](../qwen-moe-from-scratch/004-attention-gqa.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/004-attention-gqa.md) | scaled dot-product attention with grouped K/V heads, the positional transform and the causal mask |
|  | [005 MoE layer](../qwen-moe-from-scratch/005-moe-layer.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/005-moe-layer.md) | the router, top-k selection, routed SwiGLU experts, the shared expert and the load-balancing aux loss |
|  | [006 Full model](../qwen-moe-from-scratch/006-full-model-assembly.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/006-full-model-assembly.md) | token embedding, pre-norm residual wiring, the final norm, the tied head and the cross-layer aux-loss combine; attention and MoE appear here as black boxes |
|  | [007 Tokenizers](../qwen-moe-from-scratch/007-tokenizers.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/007-tokenizers.md) | text to `input_ids`: byte-level BPE and the char tokenizer |
|  | [008 Data pipeline](../qwen-moe-from-scratch/008-data-pipeline.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/008-data-pipeline.md) | packing documents, train/val split, fixed slices and the shifted `(x, y)` windows |
|  | [009 Scaling utilities](../qwen-moe-from-scratch/009-scaling-law-utilities.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/009-scaling-law-utilities.md) | parameter counting (total vs active), the compute-optimal budget and throughput calibration |
|  | [010 Training loop](../qwen-moe-from-scratch/010-training-loop.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/010-training-loop.md) | the next-token cross-entropy loss, backward pass and AdamW step, carried through a real `Trainer.fit` |
|  | [011 Inference and generation](../qwen-moe-from-scratch/011-inference-generation.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/011-inference-generation.md) | the autoregressive decode loop (greedy, temperature, top-k, top-p) |
|  | [016 MLA attention](../qwen-moe-from-scratch/016-mla-attention.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/016-mla-attention.md) | Multi-Head Latent Attention: K/V compressed to a small latent, an alternative to GQA |
|  | [018 Optimizer hardening](../moe-modernization/018-optimizer-hardening.md) | [journal](../../../journey_of_a_model/moe-modernization/018-optimizer-hardening.md) | param groups (decay vs no-decay), tuned AdamW and gradient clipping |
|  | [019 LR schedule (WSD)](../moe-modernization/019-lr-schedule-wsd.md) | [journal](../../../journey_of_a_model/moe-modernization/019-lr-schedule-wsd.md) | warmup, stable and decay phases with a non-zero floor |
|  | [020 Muon optimizer](../moe-modernization/020-muon-optimizer.md) | [journal](../../../journey_of_a_model/moe-modernization/020-muon-optimizer.md) | orthogonalized momentum for the hidden weight matrices, AdamW for the rest |
|  | [021 Fused attention (SDPA)](../moe-modernization/021-fused-attention-sdpa.md) | [journal](../../../journey_of_a_model/moe-modernization/021-fused-attention-sdpa.md) | `F.scaled_dot_product_attention` as a drop-in for the explicit path |
|  | [022 QK-norm](../moe-modernization/022-qk-norm.md) | [journal](../../../journey_of_a_model/moe-modernization/022-qk-norm.md) | RMSNorm on each head's q and k before the scores, bounding the attention logits |
|  | [023 Principled init](../moe-modernization/023-principled-initialization.md) | [journal](../../../journey_of_a_model/moe-modernization/023-principled-initialization.md) | truncated-normal init and depth-aware scaling of the residual-writing projections |
|  | [024 Mixed precision and z-loss](../moe-modernization/024-mixed-precision-and-z-loss.md) | [journal](../../../journey_of_a_model/moe-modernization/024-mixed-precision-and-z-loss.md) | bf16 autocast for the forward pass and the output z-loss regularizer |
|  | [025 Sigmoid routing and router z-loss](../moe-modernization/025-moe-routing-sigmoid-and-router-z-loss.md) | [journal](../../../journey_of_a_model/moe-modernization/025-moe-routing-sigmoid-and-router-z-loss.md) | sigmoid expert scoring, the router z-loss and the config-driven aux weight |
|  | [026 Per-sequence balance loss](../moe-modernization/026-per-sequence-balance-loss.md) | [journal](../../../journey_of_a_model/moe-modernization/026-per-sequence-balance-loss.md) | DeepSeek-V3's complementary balance loss computed per sequence |
|  | [027 Batched expert dispatch](../moe-modernization/027-batched-expert-computation.md) | [journal](../../../journey_of_a_model/moe-modernization/027-batched-expert-computation.md) | run all experts in one batched op instead of a Python loop |
|  | [028 Multi-Token Prediction](../moe-modernization/028-multi-token-prediction.md) | [journal](../../../journey_of_a_model/moe-modernization/028-multi-token-prediction.md) | extra heads predicting tokens further ahead, chained causally |
|  | [029 KV cache](../moe-modernization/029-kv-cache.md) | [journal](../../../journey_of_a_model/moe-modernization/029-kv-cache.md) | append-and-reuse of K/V, the position offset and the mask that makes cached decoding exact |
|  | [030 Sampling controls](../moe-modernization/030-min-p-and-repetition-penalty.md) | [journal](../../../journey_of_a_model/moe-modernization/030-min-p-and-repetition-penalty.md) | min-p sampling and the repetition penalty |
|  | [031 Document-boundary masking](../moe-modernization/031-document-boundaries.md) | [journal](../../../journey_of_a_model/moe-modernization/031-document-boundaries.md) | stop attention crossing `<eos>` boundaries inside a packed sequence |
|  | [032 Multi-seed and param-matched ablations](../moe-modernization/032-multi-seed-and-param-matched-ablations.md) | [journal](../../../journey_of_a_model/moe-modernization/032-multi-seed-and-param-matched-ablations.md) | noise bands over seeds and bisecting `d_ff` to match parameter counts |
|  | [033 MoE budget note](../moe-modernization/033-ablation-menu-and-moe-budget-note.md) | [journal](../../../journey_of_a_model/moe-modernization/033-ablation-menu-and-moe-budget-note.md) | the sparse-MoE compute-budget bound between 20x active and 20x total |
|  | [034 Modernized presets](../moe-modernization/034-modernized-presets.md) | [journal](../../../journey_of_a_model/moe-modernization/034-modernized-presets.md) | the parameter-budget algebra behind `BASELINE_V2` and `FINEGRAINED` |
|  | [035 Balance metrics](../moe-modernization/035-modernized-presets-training-run.md) | [journal](../../../journey_of_a_model/moe-modernization/035-modernized-presets-training-run.md) | expert load, coefficient of variation and routing entropy |
|  | [036 Attention-logit spread](../moe-modernization/036-attention-logit-spread.md) | [journal](../../../journey_of_a_model/moe-modernization/036-visualizations-for-the-modernized-model.md) | the `spread` metric across depth and input scale |
|  | [037 Capacity check](../moe-modernization/037-scale-presets-and-capacity-check.md) | [journal](../../../journey_of_a_model/moe-modernization/037-scale-presets-and-capacity-check.md) | will it fit: parameter, optimizer-state, activation and KV-cache arithmetic |
|  | [038 Gradient accumulation](../moe-modernization/038-gradient-accumulation-fair-rematch.md) | [journal](../../../journey_of_a_model/moe-modernization/038-gradient-accumulation-fair-rematch.md) | why naively accumulating micro-batches changes the aux loss, and the fair re-match |
|  | [039 Incremental BPE and streaming prep](../moe-modernization/039-bpe-incremental-counts-and-streaming.md) | [journal](../../../journey_of_a_model/moe-modernization/039-real-pretraining-data-and-a-usable-bpe.md) | the pair table updated instead of recounted, and why block-wise encoding equals whole-corpus encoding (conditionally) |
|  | [041 Step-offset sampler, long-run arithmetic](../moe-modernization/041-step-offset-sampler-and-long-run-arithmetic.md) | [journal](../../../journey_of_a_model/moe-modernization/041-a-run-that-survives-the-night.md) | a seed mixer, with-replacement coverage and duplicates, validation coverage, checkpoint bytes and retention |
|  | [044 MFU and the roofline](../moe-modernization/044-mfu-and-the-roofline.md) | [journal](../../../journey_of_a_model/moe-modernization/044-forty-five-minutes-on-a-real-h100.md) | FLOPs per token, MFU from measured throughput, the profile shares, bytes-moved vs bandwidth, and the capacity-factor tail |
|  | [047 KV budget and the decode roofline](047-kv-budget-and-the-roofline.md) | [journal](../../../journey_of_a_model/inference-engineering/047-the-kv-budget-and-the-decode-roofline.md) | KV bytes per token (GQA and MLA), the weight bytes a decode step reads, FLOPs per token, arithmetic intensity, the batch ceiling and crossover |
|  | [048 Percentiles, queues and the baseline](048-percentiles-queues-and-the-baseline.md) | [journal](../../../journey_of_a_model/inference-engineering/048-the-benchmark-harness-and-the-baseline.md) | TTFT/TPOT/ITL, percentile interpolation and when p99 is resolved, Poisson arrivals, Lindley's queue recursion, Pollaczek-Khinchine, and the measured `generate()` baseline |
|  | [049 Where the decode step goes](049-where-the-decode-step-goes.md) | [journal](../../../journey_of_a_model/inference-engineering/049-where-the-decode-step-goes.md) | host-device syncs counted per operator, the cost of one sync, re-stacking traffic, what hooks and the profiler can and cannot resolve, and an estimated step budget |
|  | [050 Ragged batches: positions and masks](050-ragged-batches-positions-and-masks.md) | [journal](../../../journey_of_a_model/inference-engineering/050-per-row-positions-and-padding-masks.md) | left-padded layout of three prompts, why RoPE/ALiBi ignore a constant shift, the padding mask of one row, and where per-row positions are actually needed |
|  | [051 The MoE ignores padding](051-moe-ignores-padding.md) | [journal](../../../journey_of_a_model/inference-engineering/051-moe-routing-ignores-padding.md) | what a pad token does to a router's load counts, balancer, aux loss and expert reads, and the masked path that removes it |
|  | [052 A real model through the same engine](052-a-real-model-through-the-same-engine.md) | [journal](../../../journey_of_a_model/inference-engineering/052-a-real-model-through-the-same-engine.md) | Qwen3-1.7B's parameters by hand, its configuration next to ours, floors and how far each model runs above its own, and parity with transformers |
|  | [053 Batched generation](053-batched-generation.md) | [journal](../../../journey_of_a_model/inference-engineering/053-batched-generation.md) | slot accounting for a left-padded batch, the expected width of a ragged batch, experts touched, the floor per batch size against measured step times on both models, and what was excluded |
|  | [054 The paged KV cache](054-paged-kv-cache.md) | [journal](../../../journey_of_a_model/inference-engineering/054-paged-kv-cache.md) | internal fragmentation by hand (at most b-1 slots per sequence), reserved-vs-live memory for three schemes on a seeded mixed-length workload, block-table indexing, the gather layout of a ragged batch, and what the gather costs against torch.cat |
|  | [055 Continuous batching](055-continuous-batching.md) | [journal](../../../journey_of_a_model/inference-engineering/055-continuous-batching-engine.md) | a three-request timeline under static and continuous batching, admission and preemption arithmetic, the expected slot waste of a static batch, and what the engine bought against both baselines |
|  | [056 Chunked prefill](056-chunked-prefill.md) | [journal](../../../journey_of_a_model/inference-engineering/056-chunked-prefill.md) | a long prompt split into chunks beside decode rows (scheduler arithmetic), chunk and block boundaries, a two-parameter cost model of an iteration, and why a p99 over all gaps can get worse while the worst gap improves |
|  | [057 Prefix caching](057-prefix-caching.md) | [journal](../../../journey_of_a_model/inference-engineering/057-prefix-caching.md) | chained block keys and why a block's key includes its parent, verified hits and forced collisions, what a hit saves (the cap, idle blocks a hit revives), the exact maximum a shared-prefix workload can save, and how release order decides what eviction strands |
|  | [058 Sampling and streaming](058-sampling-and-streaming.md) | [journal](../../../journey_of_a_model/inference-engineering/058-sampling-and-streaming.md) | inverse-CDF sampling from one uniform number per token, why a request needs its own random stream, the UTF-8 arithmetic of a token that ends inside a character, and what a stop string forces a stream to hold back |
|  | [059 Speculative decoding](059-speculative-decoding.md) | [journal](../../../journey_of_a_model/inference-engineering/059-speculative-decoding.md) | the verify forward and the greedy rule, why a rolled-back cache is exact, expected tokens per forward as a series and a closed form, the proof that the rejection rule keeps the target distribution (and the coupling that makes a seeded request unchanged), what the MTP head is fed, and what a longer forward costs by the roofline |
|  | [061 Quantization](061-quantization.md) | [journal](../../../journey_of_a_model/inference-engineering/061-quantization.md) | the symmetric per-group scheme on four weights, the half-step error bound and that it is tight, two int4 values in one byte, bytes per weight and the exact byte count of a converted model, the rms error of a quantized matmul, why decode can benefit and prefill cannot, what dequantize-then-matmul moves instead, and why the router stays in full precision |
|  | [062 MoE at inference](062-moe-inference.md) | [journal](../../../journey_of_a_model/inference-engineering/062-moe-inference.md) | the distinct experts a batch touches (enumerated, then the closed form), the bytes a step reads against a dense model of equal active size, the imbalance factor and why a perfect router is uneven at a small batch, expert-parallel volume and the straggler worked by hand (and for every one-token case), and what the gather path copies |
|  | [063 The serving surface](063-serving-surface.md) | [journal](../../../journey_of_a_model/inference-engineering/063-the-serving-surface.md) | what a histogram stores and how a quantile is read back from it (eight observations by hand), the worst-case error of a bucket grid, why histograms add across replicas and percentiles do not, the bytes one SSE event costs on the wire, a queued request's wait from counting iterations (predicted, then measured), and Little's law over a closed loop |
|  | [064 Capacity, overload and faults](064-capacity-overload-and-faults.md) | [journal](../../../journey_of_a_model/inference-engineering/064-capacity-overload-and-faults.md) | the sustainable rate of one replica from a measured curve (the last point inside the SLO, the knee never interpolated), replicas for 3,000 users by the response-time law and Little's law (151, estimated), the refusals, a bounded queue at 5.19 req/s (p99 TTFT 15.9 s unbounded, 3.06, 2.52, 2.15 s for bounds 8, 4, 2) and a prediction about it that was wrong by 37% and 75%, what a kernel send buffer absorbs from a client that never reads (463,730 bytes against 6,320 when capped), and four faults with their end state read from the block pool |
|  | [065 Half precision at inference](065-half-precision.md) | [journal](../../../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md) | what bf16 rounds (8 significant bits), RoPE frequencies rounded by a dtype move and what that does to an attention score and to Qwen3's perplexity (+0.27% against +0.20% fixed), why a bf16 cumulative sum can draw only 506 of 1,000 equal tokens (34% and 87% of the mass lost on random logits), time per token by events against tokens, and the half-precision correctness criterion: the engine's logit error against float32 held to twice the plain model's |
|  | [067 Importing a real mixture-of-experts](067-granite-import.md) | [journal](../../../journey_of_a_model/inference-engineering/067-importing-granite-moe.md) | Granite-3.0 MoE's four scalars on small numbers (an attention scale of 1/64 against 1/8 as a softmax temperature: weights (0.504999, 0.306297, 0.188704) against (0.981647, 0.017979, 0.000373); the residual multiplier; why RMSNorm does not erase the embedding multiplier; a logits scaling that greedy decoding cannot see), the fused expert tensor split on a two-expert example, why softmax over the top-k logits equals the renormalised top-k, and the loader's memory (5.35 GiB derived, 5.36 measured; a bf16 target 2.77 GiB against 5.9-6.2 for an fp32 model first) |
|  | [069 MoE inference on real routing](069-real-moe-inference.md) | [journal](../../../journey_of_a_model/inference-engineering/069-moe-inference-on-real-routing.md) | the distinct experts a batch touches for 32 experts and top-8 (the hypergeometric overlap of two tokens, then 32(1-0.75^T)), the bytes a step reads (126,665,728 shared parameters + 24 layers of touched experts at 1,572,864 each: x1.00 at one token, x2.53 at eight, ceiling x3.11), why the imbalance factor can never exceed N/k = 4 and two of Granite's layers sit exactly on it (an expert every token chose), the touched count predicted from each expert's own popularity (a four-expert example worked by hand, then Granite: within 0.4 experts at every batch size where uniform is off by up to 3.4), the one-token expert-parallel slowdown by enumeration (x1.24, x1.66, x2.31 on 2, 4, 8 devices; ESTIMATED), the per-step expert-weight copy (1.125 GiB at one token, 4.5 GiB for a prefill; 26-31% of a measured decode step) and the gather path's extra copy against the bytes that explain it |
| **▶** | [070 Dense against MoE on one laptop](070-dense-vs-moe-serving.md) | [journal](../../../journey_of_a_model/inference-engineering/070-dense-vs-moe-serving.md) | the bytes a decode step must read: Qwen3-1.7B's 1,720,574,976 parameters (built from its shape: 4 x 1,720,574,976 = 6,882,299,904 B every step) against Granite's shared part plus the experts touched (1,715 MB at one token, 4,910 MB at sixteen: 4.0 to 1.4 times fewer), the floor each implies at this laptop's measured 213.4 GB/s (32.25 ms against 8.03 ms at one token), and where each measured step sits above its own floor (Qwen3 x1.48, Granite x10.0 at one token; Granite's step 1.68 to 2.40 times Qwen3's); the expert copy of 069 accounts for 29% of Granite's gap, the rest is unexplained |

<!-- arch-evolution:end -->
