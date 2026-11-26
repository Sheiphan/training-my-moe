# 050 — Ragged batches: what per-row positions and a padding mask are each for

**Companion to** [journal 050](../../../journey_of_a_model/inference-engineering/050-per-row-positions-and-padding-masks.md). Every number below is
reproduced by [`verify_050_ragged_batches_positions_and_masks.py`](verify_050_ragged_batches_positions_and_masks.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper, then asserted against the real code (Parts 1-3) |
| **COMPUTED** | A deterministic run of the real, seeded, tiny model; float comparisons, not hardware measurements (Parts 4, 5, 7) |
| **CHECKED** | A behaviour of the installed torch, probed directly (Part 6) |

Nothing here is timed.

The goal of the task is to decode several prompts of **different lengths** in one forward pass, so the weights are read
once for many sequences (journal 047). The design said this needs *two* things: a position for each token **per row**, and
a **mask** that hides padding. Part 4 shows that for the usual layout only the mask is needed, and Part 5 shows where the
positions are.

```mermaid
graph TD
    P["3 prompts, lengths 3, 7, 5"] --> L["left-pad to width 7"]
    L --> I["ids (3,7)"]
    L --> POS["positions (3,7) = column - pad<br/>pads get negative positions"]
    L --> V["valid (3,7) bool"]
    V --> M["build_padding_mask<br/>(3,1,7,7) additive"]
    I --> F["model(ids, positions=, attn_mask=)"]
    POS --> F
    M --> F
    F --> O["logits (3,7,V)<br/>real tokens end in column 6"]
```

## Part 1 — Three prompts, left-padded (HAND)

Lengths $3,7,5$; width $W=\max=7$; padding per row $=W-\text{length}=[4,0,2]$. Left-padding puts the padding *first*, so
every row's last real token sits in the **same column** $W-1$, and one slice `logits[:, -1]` is every row's next-token
prediction. Position of column $j$ in row $b$ is $j-\text{pad}_b$ (pads get negative positions):

| Row | ids (pad = 0) | positions | real |
|---|---|---|---|
| 0 | `0 0 0 0 1 2 3` | $-4,-3,-2,-1,0,1,2$ | `0 0 0 0 1 1 1` |
| 1 | `4 5 6 7 8 9 10` | $0,1,2,3,4,5,6$ | `1 1 1 1 1 1 1` |
| 2 | `0 0 11 12 13 14 15` | $-2,-1,0,1,2,3,4$ | `0 0 1 1 1 1 1` |

Work: $3\times7=21$ slots, $3+7+5=15$ real tokens, so **6 padding slots, $6/21=28.57\%$ of the work is wasted** in this
batch. (The static-batching waste that task 8 measures, and continuous batching's fix for it, start from this number.)

## Part 2 — Why shifting a row's positions changes nothing (HAND)

**RoPE.** Rotate each pair of channels by an angle proportional to the position. In two dimensions a token at position
$p$ has its query rotated by $R(p\omega)$, a rotation matrix. For a query at $m$ and a key at $n$ the score is

$$
(R(m\omega)\,q)^{\top}(R(n\omega)\,k)=q^{\top}R(m\omega)^{\top}R(n\omega)\,k=q^{\top}R\big((n-m)\omega\big)\,k ,
$$

because the transpose of a rotation is the rotation by the opposite angle and rotations add. **The score depends on $n-m$
only.** Worked with `head_dim=2` (one frequency, $\omega=1$), $q=k=(1,0)$: $q\cdot k=\cos(m-n)$.

| $m$ | $n$ | $q\cdot k$ | $\cos(m-n)$ |
|---|---|---|---|
| 5 | 3 | $-0.416147$ | $\cos 2=-0.416147$ |
| 9 | 7 | $-0.416147$ | $-0.416147$ |
| 105 | 103 | $-0.416147$ | $-0.416147$ |

**ALiBi** adds a bias $\text{slope}_h\cdot(n-m)$, again a function of the difference (slopes for 4 heads:
$2^{-2},2^{-4},2^{-6},2^{-8}$; query 0, key 2, head 0: $2\times0.25=0.5$). **NoPE** uses no position at all.

So in a left-padded batch, where every position of a row is shifted by the same constant, **no score changes**, and the
shared `arange` is as correct as the per-row positions.

## Part 3 — The mask of one padded row (HAND)

`build_padding_mask(valid, q_len)` is additive: $0$ where attention is allowed, $-\infty$ where it is not. Entry
$[i,j]$ is $0$ if column $j$ is a real token **or** is query $i$'s own column. For a row with two pads (`valid = F F T T`):

| Query column | Padding mask (1 = allowed) | After adding the causal mask |
|---|---|---|
| 0 (pad) | `1 0 1 1` | `1 0 0 0` |
| 1 (pad) | `0 1 1 1` | `0 1 0 0` |
| 2 (real) | `0 0 1 1` | `0 0 1 0` |
| 3 (real) | `0 0 1 1` | `0 0 1 1` |

Real queries see exactly the real tokens at or before them. A padded query sees only itself (its output is never read).
The helper does not impose causality; the attention module always adds it, and builds it from **column order** (a key may
not come after its query in the cache), so it does not depend on the pads' negative positions being sensible.

## Part 4 — On the real model (COMPUTED)

Three prompts as in Part 1 through the seeded tiny model, compared with each row run alone. Largest absolute logit
difference over the row's real positions:

| Variant | per-row positions + mask | shared `arange` + mask | positions, **no mask** |
|---|---|---|---|
| GQA + RoPE | $1.8\times10^{-7}$ | $1.8\times10^{-7}$ | $8.6\times10^{-2}$ |
| GQA + NoPE | $1.8\times10^{-7}$ | $1.8\times10^{-7}$ | $8.6\times10^{-2}$ |
| GQA + ALiBi | $1.8\times10^{-7}$ | $1.8\times10^{-7}$ | $8.6\times10^{-2}$ |
| GQA + RoPE + QK-norm + sigmoid router | $1.2\times10^{-7}$ | $1.2\times10^{-7}$ | $8.1\times10^{-2}$ |
| MLA | $1.8\times10^{-7}$ | $1.8\times10^{-7}$ | $3.9\times10^{-3}$ |

The first two columns are float noise and are **identical**: the shared `arange` is enough. The third is five orders of
magnitude larger: **without the mask the padding is attended to.** For this layout the mask is the whole fix.

## Part 5 — Where per-row positions are needed (COMPUTED)

Now a cache of width 5 where row 0 holds 5 real tokens and row 1 holds 3 (columns 3 and 4 are padding, to the *right*).
One decode step writes both new tokens to column 5, but the true next positions are **5 and 3**. If one shared position
(5) is used, row 1's query is rotated for position 5 while its cached keys were written at positions 0, 1, 2: the
distances become $5,4,3$ instead of $3,2,1$. With a larger init (`init_std` 0.6, so attention is peaked) row 1's logits
differ from the same row run alone by:

| Variant | own position (3) | shared position (5) |
|---|---|---|
| GQA + RoPE | $3.8\times10^{-6}$ | $11$ |
| MLA | $2.4\times10^{-6}$ | $0.99$ |

Row 0 is unaffected (its position is 5 either way). At the default tiny init attention is nearly uniform and the wrong
position moves the logits by only about $10^{-5}$, which is why the test uses the larger init: a test that cannot fail
proves nothing.

**Limit.** For ALiBi the keys' positions are taken as `positions[b, 0] + (column - first query column)`, which holds for
a left-padded batch and for any layout where each row's positions run consecutively across the columns. The right-padded
layout above breaks that for ALiBi (not for RoPE, whose keys carry their rotation from when they were written). The
paged cache (task 9) will need an explicit `key_positions` if it uses that layout with ALiBi.

## Part 6 — A query row that sees nothing (CHECKED, torch 2.13.0)

Why the helper lets a padded query see itself: a row of all $-\infty$ gives $\text{softmax}=0/0$.

| Device | fused `scaled_dot_product_attention`, all-masked row | explicit `softmax`, same row |
|---|---|---|
| CPU | finite zeros | NaN |
| MPS | finite zeros | NaN |

So on this torch build the fused kernel does not produce NaN; the explicit softmax (as in the trace path) does. The rule is
**defensive**: it removes a dependence on kernel behaviour that is not guaranteed across versions, and no failure was
observed that it fixes.

## Part 7 — Arguments absent: nothing changes (COMPUTED)

`positions` and `attn_mask` default to `None` and the 1-D code paths are the original code. Pinned by comparing the
current model with outputs recorded from the code **before** the change (5 variants: GQA with RoPE, NoPE, ALiBi,
RoPE+QK-norm+sigmoid, and MLA; each run as a full forward, a document-masked forward, a cached prefill, cached decode
steps, and an offset forward): `torch.equal` on **25 of 25** tensors (same torch build and device as the recording; on a
different build the test checks near-equality instead, since bit-equality across builds is not promised).

## Shape ledger

| Quantity | Shape |
|---|---|
| `positions` (per-row) | $(B,S)$ |
| RoPE angles | $(B,S,d_k)$, then `cos`, `sin` $(B,1,S,d_k)$ |
| ALiBi bias, per-row | $(B,H,S_q,S_k)$ (1-D case: $(H,S_q,S_k)$) |
| `attn_mask` / `build_padding_mask` | $(B,1,S_q,T)$, $T$ = keys incl. cache |
| causal mask (by columns) | $(1,S_q,T)$ |

## Questions that might come to mind

**Then why add `positions` at all?** Because the engine decodes rows of different true length in one step (Part 5), and
because "same answer to float noise" is weaker than "the same angles". It is cheap, default-off, and pinned both ways.

**Why left-pad, not right-pad?** Left-padding keeps every row's last real token in one column, so the next-token logits are
one slice; right-padding makes that slice differ per row.

**Does padding hurt the MoE?** Real tokens' outputs are not changed here (routing is per token with no capacity limit,
and Part 4's comparisons include the MoE layers). Padded tokens are still *routed*, and they still count in the load
statistics and, in training mode, the balancer. That is task 7.

## Symbols

| Symbol | Meaning |
|---|---|
| $B$, $S$, $T$ | batch rows, query tokens, key tokens (incl. cache) |
| $W$ | padded width |
| $\text{pad}_b$ | padding tokens in row $b$ |
| $m,n$ | positions of a query and a key |
| $\omega$ | a RoPE frequency |
| $R(\theta)$ | the 2-D rotation by $\theta$ |

## Sources

- Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021.
  [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Press, Smith, Lewis. *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation.* 2021.
  [arXiv:2108.12409](https://arxiv.org/abs/2108.12409)
- Both links are carried over from journal [003](../../../journey_of_a_model/qwen-moe-from-scratch/003-norm-and-positional.md).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [049 Where the decode step goes](049-where-the-decode-step-goes.md) · next: [051 The MoE ignores padding](051-moe-ignores-padding.md) →

**This doc adds to the architecture:** left-padded layout of three prompts, why RoPE/ALiBi ignore a constant shift, the padding mask of one row, and where per-row positions are actually needed. (Code: `qwenmoe/model/attention.py, positional.py, transformer.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Per-row positions + padding mask | [050 · Part 3 — The mask of one padded row (HAND)](050-ragged-batches-positions-and-masks.md#part-3--the-mask-of-one-padded-row-hand) | [journal 050](../../../journey_of_a_model/inference-engineering/050-per-row-positions-and-padding-masks.md) | [`qwenmoe/model/attention.py:86`](../../../qwenmoe/model/attention.py#L86) |

**Verified by:** [`verify_050_ragged_batches_positions_and_masks.py`](verify_050_ragged_batches_positions_and_masks.py) (`uv run python docs/math/inference-engineering/verify_050_ragged_batches_positions_and_masks.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** Hand-worked three-prompt layout; the real seeded tiny model compared with each row run alone. See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-057). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["050 · Ragged batches: positions and masks"]
    DESC["<b>What this doc adds:</b><br/>left-padded layout of three prompts, why RoPE/ALiBi ignore<br/>a constant shift, the padding mask of one row, and where<br/>per-row positions are actually needed"]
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
  class BUDGET,BENCH,PROF inference
  class PADMASK cur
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
| **▶** | [050 Ragged batches: positions and masks](050-ragged-batches-positions-and-masks.md) | [journal](../../../journey_of_a_model/inference-engineering/050-per-row-positions-and-padding-masks.md) | left-padded layout of three prompts, why RoPE/ALiBi ignore a constant shift, the padding mask of one row, and where per-row positions are actually needed |

<!-- arch-evolution:end -->
