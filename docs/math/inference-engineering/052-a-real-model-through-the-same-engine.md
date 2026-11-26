# 052 — A real model through the same engine: configuration differences, and where the roofline holds

**Companion to** [journal 052](../../../journey_of_a_model/inference-engineering/052-a-real-model-through-the-same-engine.md). Every number below is
reproduced by [`verify_052_a_real_model_through_the_same_engine.py`](verify_052_a_real_model_through_the_same_engine.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked from Qwen3-1.7B's published `config.json` fields, then asserted against this project's analytic helpers (Parts 1-3) |
| **COMPUTED** | Deterministic runs of the real code on a tiny random model (Parts 5, 6) |
| **MEASURED** | One session on this machine, 2026-11-25: MPS, torch 2.13.0, fp32 (Part 4) |
| **RECORDED** | `runs/real_model/check.json`, parity on the *real* weights (Part 7) |

Our own checkpoints are small and weakly trained, so what they show about inference may be specific to them. From here on
each topic is shown twice: **Part A** on our 300M MoE and **Part B** on one pretrained model, **Qwen3-1.7B**, run at small
scale. The two have different configurations, and the differences are the lesson.

```mermaid
graph LR
    HF["Qwen3-1.7B<br/>config.json + safetensors"] --> CFG["config_from_hf<br/>refuses what it does not understand"]
    HF --> MAP["map_name: HF names -> ours"]
    CFG --> M["QwenMoEModel(ffn_type='dense')"]
    MAP --> M
    M --> E["same engine: generate, generate_batch,<br/>bench, profile, budget"]
    REF["transformers' Qwen3<br/>(the oracle)"] -. "logits, tokens" .-> M
```

## Part 1 — Qwen3-1.7B's parameters, by hand (HAND)

From the config: $d=2048$, $L=28$ layers, $H=16$ query heads, $H_{kv}=8$, head width $d_k=128$, FFN width $6144$,
vocabulary $V=151{,}936$, tied embeddings, QK-norm.

| Piece | Arithmetic | Parameters |
|---|---|---|
| embedding (also the output head) | $151{,}936\times2048$ | $311{,}164{,}928$ |
| $W_q$ | $2048\times(16\cdot128)$ | $4{,}194{,}304$ |
| $W_k$, $W_v$ (each) | $2048\times(8\cdot128)$ | $2{,}097{,}152$ |
| $W_o$ | $(16\cdot128)\times2048$ | $4{,}194{,}304$ |
| QK-norm gains | $2\times128$ | $256$ |
| attention total | $4{,}194{,}304+2\times2{,}097{,}152+4{,}194{,}304+256$ | $12{,}583{,}168$ |
| FFN (gate, up, down) | $3\times2048\times6144$ | $37{,}748{,}736$ |
| one layer | $2048+12{,}583{,}168+2048+37{,}748{,}736$ | $50{,}336{,}000$ |
| **total** | $311{,}164{,}928+28\times50{,}336{,}000+2048$ | **$1{,}720{,}574{,}976$** |

The analytic helper `estimate_params`, `count_params` on the built model, and the hand sum agree to the digit. A dense
model uses **every** parameter every step, so total = active.

## Part 2 — The two configurations, side by side (HAND)

| | Our 300M | Qwen3-1.7B |
|---|---|---|
| layers / $d$ | 10 / 768 | 28 / 2048 |
| query / KV heads, head width | 12 / 4, 64 | 16 / 8, 128 |
| FFN | MoE: 8 experts, top-2, 1 shared, $d_{ff}=1536$ | dense, $d_{ff}=6144$ |
| vocabulary | 4,097 | 151,936 |
| RoPE base | 10,000 | 1,000,000 |
| parameters (total / active) | 337,458,944 / 125,122,304 | 1,720,574,976 / 1,720,574,976 |

The one structural difference is the FFN; attention, norms, RoPE and tying already match, which is why the import needs
almost no new model code.

**KV-cache bytes per token** $=L\cdot2\cdot H_{kv}\cdot d_k\cdot\text{bytes}$:

$$
\text{ours: }10\cdot2\cdot4\cdot64\cdot4=20{,}480,\qquad
\text{real: }28\cdot2\cdot8\cdot128\cdot4=229{,}376\ \ (112\ \text{KiB in bf16}),\qquad \tfrac{229{,}376}{20{,}480}=11.2\times .
$$

Real vocabularies and head counts make a token's KV about **11×** ours. That is what limits how many sequences fit in
memory at serving time (journal 047's Part 8), and our model understates it.

## Part 3 — Bytes a step must read, and the floor (HAND; bandwidth MEASURED)

This session's probe: copy bandwidth $218.35$ GB/s, fp32 matmul $6.655$ TFLOP/s, so the ridge point is
$6.6546\times10^{12}/2.1835\times10^{11}=30.48$ FLOP/byte. Batch 1, mean context 81:

| Model | Bytes read per step | Intensity | Floor $=\text{bytes}/218.35\ \text{GB/s}$ |
|---|---|---|---|
| ours, only top-2 experts read | $502{,}148{,}096$ | 0.503 | $2.300$ ms |
| ours, all 8 experts read | $1{,}351{,}494{,}656$ | 0.187 | $6.189$ ms |
| **Qwen3-1.7B** (every weight, every step) | $6{,}900{,}879{,}360$ | 0.501 | $\mathbf{31.604}$ ms |

(the real model's $6{,}882{,}299{,}904$ weight bytes $=1{,}720{,}574{,}976\times4$, plus $18{,}579{,}456$ of KV.) All three are far below
the ridge point, so all three are memory-bound at batch 1.

## Part 4 — How far above its floor does each model run? (MEASURED, one session)

Closed-loop `bench_infer.py`, prompt 64, cached, greedy, p50 time per output token, same session as the bandwidth probe:

| Model | TPOT p50 | Floor | Measured / floor |
|---|---|---|---|
| ours, vs top-2 floor | $25.25$ ms | $2.300$ ms | **10.98×** |
| ours, vs all-8 floor | $25.25$ ms | $6.189$ ms | **4.08×** |
| Qwen3-1.7B | $40.91$ ms | $31.604$ ms | **1.29×** |

The real model runs at **1.29×** its memory floor; our model at 4-11×. The profile of the real model says why
(`profile_decode.py --hf-dir`, p50 step $40.27$ ms):

- The host had finished issuing the step after **5.42 ms**, 13% of it. The **device** sets the pace. Our MoE was the
  opposite: the host was busy for 98% of the step (journal 049).
- **0** host-device syncs per step, against our 60. Those syncs came from `bincount`, `nonzero` and `.item()` in the MoE
  dispatch (journal 049); a dense FFN has no data-dependent shapes.
- About $2{,}649$ leaf operators per step against our $2{,}339$: the host's issue work is comparable. It is *hidden* here because
  the device has 31 ms of real memory traffic to do and the host needs 5 ms to queue it.

So **the roofline holds when the bytes dominate the overhead**, and fails when the overhead dominates the bytes. That is
a property of the *model's size relative to the per-step fixed costs*, not of MoE or dense as such: a 300M model has too
little work per step to hide 60 round trips.

Whole-step effective bandwidth: $6.901\ \text{GB}/40.27\ \text{ms}=171.4$ GB/s, 78% of the copy probe. Per layer, from
the synchronised hooks minus one sync floor ($121\ \mu$s here), an **estimate**:

| Piece | Time | Floor from its bytes | Ratio |
|---|---|---|---|
| FFN, per layer | $0.688$ ms | $0.692$ ms | $1.00\times$ |
| attention, per layer | $0.469$ ms | $0.231$ ms | $2.04\times$ |

The FFN, a plain large matmul stream, runs *at* its floor. Attention takes about twice its weight-bytes floor (smaller
matrices and more small operators).

**The copy probe is not a hard ceiling.** The LM head reads $1{,}244{,}659{,}712$ bytes and took at most $5.23$ ms
(hooked, so the true time is no longer): at least **238 GB/s**, 9% above the probe's $218$ GB/s. A read-only matrix-vector
product can stream faster than a copy that reads *and* writes. So every "floor" in journals 047-049 is a reference level
computed from a copy benchmark, not a proven lower bound, and journal 047's description of it as a ceiling was too strong.

## Part 5 — A dense FFN is a one-expert MoE (COMPUTED)

Softmax over one expert is exactly 1, and top-1-of-1 selects it, so an MoE layer with one expert multiplies its output by
$1$. Copying a dense model's FFN weights into a 1-expert MoE gives **identical** logits (maximum difference $0.0$). The
MoE form would still pay the router, the sort and the host syncs of journal 049, so a real dense model needs the dense path
for its timings to mean anything. This is why `ffn_type="dense"` exists rather than loading Qwen3 as a 1-expert MoE.

## Part 6 — Against `transformers`, on a tiny random Qwen3 (COMPUTED)

A random 2-layer Qwen3 built in `transformers`, saved, loaded here: max $|\text{ours}-\text{transformers}|$ over $3\times17$
positions $\times$ 100 logits $=0.0$ (and $<10^{-4}$ in the test suite for tied/untied embeddings and RoPE bases of
$10^4$ and $10^6$). The comparison can fail: on this model a $10^{-3}$ change to one weight gives $8.9\times10^{-4}$, one
norm gain times $1.0001$ gives $2.6\times10^{-5}$, and our model in bf16 against the fp32 reference gives $8.9\times10^{-3}$.

## Part 7 — The same check on the real weights (RECORDED)

| Prompt | Max logit error (logit scale) | argmax equal at every position | 24 greedy tokens equal |
|---|---|---|---|
| 5 tokens | $0.0$ (28.6) | yes | yes |
| 16 tokens | $0.0$ (29.0) | yes | yes |
| 17 tokens | $0.0$ (33.1) | yes | yes |

Bit-identical logits in fp32 on CPU, and parameters equal $1{,}720{,}574{,}976$. Both implementations call the same
matmul, attention and elementwise kernels in the same order, so exact equality is plausible; it was probed by the one-off
experiment recorded in the journal on the real model: one weight $+10^{-3}$ gives $4.5\times10^{-5}$, one norm gain
$\times1.0001$ gives $4.7\times10^{-4}$, and our fp32 against `transformers`' bf16 gives $1.7$.

## Questions that might come to mind

**Why Qwen3-1.7B and not a 1B?** It is the 1B-class model whose attention is exactly ours (so the only new model code is a
dense FFN) and whose head width equals hidden/heads (our attention assumes it). Qwen3-4B, from a third-party summary of
its config, has a head width of 128 against $2560/32=80$, so the importer refuses it.

**Why fp32?** Comparability with Part A and a clean oracle. This repo's RMSNorm computes in the input dtype whereas
`transformers` upcasts to fp32, so bf16 numerics would differ slightly from the reference. Quantisation and bf16 are task 16.

**What does this model not show?** Anything about experts. Tasks 7, 17 and 22 stay on our own MoE; their Part B says so.

## Symbols

| Symbol | Meaning |
|---|---|
| $d$, $L$, $H$, $H_{kv}$, $d_k$, $V$ | width, layers, query heads, KV heads, head width, vocabulary |
| TPOT | time per output token |

## Sources

- Qwen Team. *Qwen3 Technical Report.* 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) (architecture: GQA, QK-norm, SwiGLU, RoPE;
  link carried over from earlier journals). Dimensions are from the model's own `config.json`, fetched 2026-11-25.
- Model: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) on Hugging Face.

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [051 The MoE ignores padding](051-moe-ignores-padding.md) · next: [053 Batched generation](053-batched-generation.md) →

**This doc adds to the architecture:** Qwen3-1.7B's parameters by hand, its configuration next to ours, floors and how far each model runs above its own, and parity with transformers. (Code: `qwenmoe/infer/hf_import.py, qwenmoe/model/block.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Real model: dense Qwen3-1.7B via hf_import | [052 · Part 4 — How far above its floor does each model ...](052-a-real-model-through-the-same-engine.md#part-4--how-far-above-its-floor-does-each-model-run-measured-one-session) | [journal 052](../../../journey_of_a_model/inference-engineering/052-a-real-model-through-the-same-engine.md) | [`qwenmoe/infer/hf_import.py:196`](../../../qwenmoe/infer/hf_import.py#L196) |

**Verified by:** [`verify_052_a_real_model_through_the_same_engine.py`](verify_052_a_real_model_through_the_same_engine.py) (`uv run python docs/math/inference-engineering/verify_052_a_real_model_through_the_same_engine.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses the real `SCALE_300M` config and 047's budget arithmetic** for Part A; Part B is Qwen3-1.7B's published config. See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-057). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["052 · A real model through the same engine"]
    DESC["<b>What this doc adds:</b><br/>Qwen3-1.7B's parameters by hand, its configuration next to<br/>ours, floors and how far each model runs above its own,<br/>and parity with transformers"]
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
    REAL["Real model: dense Qwen3-1.7B via hf_import"]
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
  REAL -.->|same arithmetic| BUDGET
  REAL -.->|contrast: device-bound| PROF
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
  class BUDGET,BENCH,PROF,PADMASK,MOEPAD inference
  class REAL cur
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
| **▶** | [052 A real model through the same engine](052-a-real-model-through-the-same-engine.md) | [journal](../../../journey_of_a_model/inference-engineering/052-a-real-model-through-the-same-engine.md) | Qwen3-1.7B's parameters by hand, its configuration next to ours, floors and how far each model runs above its own, and parity with transformers |

<!-- arch-evolution:end -->
