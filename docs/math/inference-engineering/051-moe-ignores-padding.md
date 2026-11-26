# 051 — The MoE must ignore padding: what a pad token costs a router

**Companion to** [journal 051](../../../journey_of_a_model/inference-engineering/051-moe-routing-ignores-padding.md). Every number below is
reproduced by [`verify_051_moe_ignores_padding.py`](verify_051_moe_ignores_padding.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper, asserted against the real code (Parts 1 and 4) |
| **COMPUTED** | A deterministic run of the real, seeded `MoELayer` / `QwenMoEModel`; counting and float comparisons, not hardware measurements (Parts 2, 3, 5, 6) |

Nothing is timed.

A dense model computes each token independently of every other, so a padded token wastes arithmetic and does nothing
else (journal 050 showed the mask alone makes a real row exact). A Mixture-of-Experts layer has *shared state around*
the tokens: a count of which experts were used, a balancer that reads the count, an auxiliary loss that reads the
routing probabilities, and weights that are read only for the experts someone chose. A pad token reaches all of them.

```mermaid
graph TD
    X["x (B,S,d) + token_mask (B,S)"] --> R["real = positions where mask is True"]
    R --> G["x_real = x[real]"]
    G --> RT["router -> top-k"]
    RT --> CNT["load counts"]
    CNT --> BAL["balancer update"]
    RT --> AUX["aux loss"]
    RT --> EXP["routed experts<br/>(only chosen experts are read)"]
    G --> SH["shared experts"]
    EXP --> OUT["scatter back: real positions get the output,<br/>pad positions get exact zeros"]
    SH --> OUT
```

## Part 1 — How much of the routed load is padding? (HAND)

Three prompts of lengths $3,7,5$ padded to $7$ (journal 050): $21$ slots, $15$ real tokens. Every token is routed to
$k=2$ experts, so the router's load is $\text{tokens}\times k$:

$$
\text{with pads: }21\times2=42,\qquad\text{real only: }15\times2=30,\qquad
\text{padding's share}=\frac{12}{42}=28.57\%.
$$

## Part 2 — The failure, without the mask (COMPUTED)

The same real tokens through one seeded `MoELayer` (8 routed experts, $k=2$), with the pads present as ordinary tokens.

| | Quantity | With pads | Real tokens only |
|---|---|---|---|
| A | per-expert load | $[4,3,4,5,2,\mathbf{12},3,\mathbf{9}]$, sum 42 | $[4,3,4,5,2,6,3,3]$, sum 30 |
| A | busiest expert / mean | $12/5.25=\mathbf{2.29}$ | $6/3.75=1.60$ |
| B | loss-free bias after **one** training step | $[+,+,+,+,+,-,+,-]\times0.01$ | $[-,+,-,-,+,-,+,+]\times0.01$ (4 of 8 entries differ) |
| C | aux loss | $0.021571$ | $0.020259$ ($+6.5\%$) |
| D | distinct experts read for one real token among 7 pads | $3$ | $2$ |
| E | real tokens' **outputs** vs the row alone | max error $1.2\times10^{-7}$ | (the reference) |

Reading it:

- **A.** The pads add $[0,0,0,0,0,6,0,6]$: all six identical pad tokens go to the same two experts, so padding *piles up*
  load and makes the imbalance look worse.
- **B.** The loss-free balancer (DeepSeek-V3's bias update) nudges each expert's bias toward the mean load. Fed a load
  that is 29% padding, it nudges in the wrong direction for half the experts, and the next batch is routed differently.
- **C.** The aux loss is computed from the routing probabilities and the dispatch fractions of *all* tokens it is given.
- **D.** An expert's weights are read if any token chose it, so a pad that chooses a new expert costs a full expert read
  (one expert of the 300M config is $3\times768\times1536\times4=14{,}155{,}776$ bytes).
- **E.** The *outputs* are not affected. Routing here is per token and there is **no expert-capacity limit**, so a pad can
  take nothing away from a real token. (An implementation that drops tokens past a per-expert capacity would leak into
  the outputs too; this one does not, and the test says so rather than assuming it.)

## Part 3 — The fix (COMPUTED)

With `token_mask`, the layer picks out the real positions, runs the *whole* MoE computation on those tokens only, and
scatters the result back with exact zeros at the pad positions. Same four quantities, masked, against the unpadded run:

| | Masked | Unpadded run | Equal |
|---|---|---|---|
| A. load | $[4,3,4,5,2,6,3,3]$ | same | exactly |
| B. loss-free bias | $[-,+,-,-,+,-,+,+]\times0.01$ | same | exactly |
| C. aux loss | $0.020259$ | $0.020259$ | to $10^{-7}$ |
| D. experts read | $2$ | $2$ | exactly |
| pad outputs | all exactly $0$ | | |

Zero outputs at pad positions mean the block's residual connection $x+\text{MoE}(x)$ leaves a pad's hidden state
unchanged; it is never read by a real token (journal 050's mask) and never used (its logits are discarded).

## Part 4 — How many extra experts does padding make you read? (HAND, then COMPUTED)

If a token chooses $k$ of $N$ experts uniformly and independently, an expert is **missed** by one token with probability
$1-k/N$ and by $T$ tokens with $(1-k/N)^T$. Therefore

$$
\mathbb E[\text{experts touched}]=N\Big(1-\big(1-\tfrac kN\big)^{T}\Big).
$$

| $T$ tokens | $8\,(1-0.75^T)$ | Simulated (400 random batches, untrained router) |
|---|---|---|
| 1 | $2.000$ | $2.000$ |
| 8 | $7.199$ | $7.067$ |
| 21 | $7.981$ | $7.960$ |

One real token reads 2 experts; padding it to a batch of 8 or 21 slots would read almost **all 8**: $7.2/2=3.6\times$ (batch of 8) to $7.98/2\approx4\times$ (21) the expert
weight bytes, for the same real work. This is the number-of-experts-touched effect of journal 047 (500 MB vs 1,350 MB
per step) caused by padding alone. The uniform model is an assumption: a trained router is not uniform and real pads
are not independent (the toy above had identical pads, which added only one expert), so read this as the *scale* of
the effect, not a prediction for a given checkpoint. Task 17 measures real routing.

## Part 5 — Through the whole model (COMPUTED)

With `token_mask`, `attn_mask` and per-row `positions` (journal 050), per-layer routed load is $[30,30]$ (15 real tokens
$\times$ top-2, in each of the 2 layers); without `token_mask`, $[42,42]$. The masked run matches each row alone to
$6\times10^{-8}$ and every logit is finite.

## Part 6 — Argument absent: nothing changed (COMPUTED)

`MoELayer.forward` was refactored: its body moved, unchanged, into `_route_and_combine`, which the default path and the
masked path both call. Pinned two ways: the model outputs recorded before task 6 are still `torch.equal` on **25 of 25**
tensors, and `MoELayer(x)` is `torch.equal` to `MoELayer(x, token_mask=None)`.

## Questions that might come to mind

**Why not give pads to a single "null" expert instead of dropping them?** Dropping is cheaper and cannot be wrong: a null
expert still has to be routed to, counted somewhere, and excluded from the statistics.

**What if every token is padding?** The layer returns zeros, `None` for the aux loss, resets the reported load to zero
(rather than leaving the previous call's counts), and does not touch the balancer.

**Why is the per-sequence balance loss refused with a mask?** It reshapes the flat tokens back into `(batch, seq_len)`,
which assumes every row is a full sequence. Dropping pads breaks that layout, so it raises instead of computing a
quietly wrong number.

**Does the mask cost anything?** It adds a gather and a scatter (two index operations and a host sync to learn how many
tokens are real). Not measured here.

## Symbols

| Symbol | Meaning |
|---|---|
| $N$ | routed experts per layer (8 here) |
| $k$ | experts per token (2) |
| $T$ | tokens in the batch the router sees |
| $B,S$ | batch rows, padded sequence length |

## Sources

- Wang et al. *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.* 2024.
  [arXiv:2408.15664](https://arxiv.org/abs/2408.15664) (the bias update of Part 2B; link carried over from the repo's
  earlier journals).
- Fedus, Zoph, Shazeer. *Switch Transformers.* 2021. [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) (the aux loss of
  Part 2C; link carried over).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [050 Ragged batches: positions and masks](050-ragged-batches-positions-and-masks.md) · next: [052 A real model through the same engine](052-a-real-model-through-the-same-engine.md) →

**This doc adds to the architecture:** what a pad token does to a router's load counts, balancer, aux loss and expert reads, and the masked path that removes it. (Code: `qwenmoe/model/moe.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| MoE token_mask: pads never reach the router | [051 · Part 3 — The fix (COMPUTED)](051-moe-ignores-padding.md#part-3--the-fix-computed) | [journal 051](../../../journey_of_a_model/inference-engineering/051-moe-routing-ignores-padding.md) | [`qwenmoe/model/moe.py:469`](../../../qwenmoe/model/moe.py#L469) |

**Verified by:** [`verify_051_moe_ignores_padding.py`](verify_051_moe_ignores_padding.py) (`uv run python docs/math/inference-engineering/verify_051_moe_ignores_padding.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses doc 050's three-prompt batch**; the real seeded `MoELayer`, with and without `token_mask`. See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-057). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["051 · The MoE ignores padding"]
    DESC["<b>What this doc adds:</b><br/>what a pad token does to a router's load counts, balancer,<br/>aux loss and expert reads, and the masked path that<br/>removes it"]
  end
  subgraph G_data["Data and tokens"]
    TOK["BPE tokenizer"]
    DATA["Data pipeline: pack, split, windows"]
    IDS["input_ids"]
    STREAM["Incremental BPE trainer + streamed corpus prep"]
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
    BUDGET["KV budget + decode roofline: bytes, FLOPs, floor"]
    BENCH["Benchmark harness: percentiles, open vs closed loop"]
    PROF["Decode profile: 60 host syncs per step"]
    PADMASK["Per-row positions + padding mask"]
    MOEPAD["MoE token_mask: pads never reach the router"]
  end
  subgraph G_tool["Analysis and tooling"]
    SCALE["Scaling utils: count_params, Chinchilla budget"]
    ABL["Multi-seed bands, param-matched d_ff"]
    BUDG["MoE budget note"]
    PRES["BASELINE_V2 / FINEGRAINED presets"]
    BAL["Expert load, CV, routing entropy"]
    SPREAD["Attention-logit spread"]
    CAP["Capacity check: params, memory, KV"]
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
  class GACC,ABL,BUDG,PRES,BAL,SPREAD,CAP evaluation
  class STREAM,SAMPLER,ROOF hardware
  class BUDGET,BENCH,PROF,PADMASK inference
  class MOEPAD cur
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
| **▶** | [051 The MoE ignores padding](051-moe-ignores-padding.md) | [journal](../../../journey_of_a_model/inference-engineering/051-moe-routing-ignores-padding.md) | what a pad token does to a router's load counts, balancer, aux loss and expert reads, and the masked path that removes it |

<!-- arch-evolution:end -->
