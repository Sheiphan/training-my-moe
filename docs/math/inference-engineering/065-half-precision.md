# 065 — Half precision at inference: what bf16 rounds, why a cumulative sum stops, and what "the engine is right" means

**Companion to** [journal 065](../../../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md). Every number below is
reproduced by [`verify_065_half_precision.py`](verify_065_half_precision.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1–4) |
| **COMPUTED** | A run of the real `positional.py`, `generate.py` and `smoke.py` on a CPU (Parts 2, 3, 5) |
| **MEASURED** | Qwen3-1.7B on one laptop's GPU (Apple MPS), copied from `runs/infer_bench/gpu_prep/` (git-ignored) and pinned in the script. Not re-run by it |

## Part 1 — A bf16 number keeps 8 significant bits (HAND)

bfloat16 is 1 sign bit, 8 exponent bits and 7 stored fraction bits; with the implicit leading 1 that is **8 significant bits**. In the interval $[2^e, 2^{e+1})$ neighbouring numbers are $2^{e-7}$ apart:

| numbers from | spacing |
|---|---|
| 0.125 | $2^{-10} = 0.000977$ |
| 0.25 | $2^{-9} = 0.00195$ |
| 0.5 | $2^{-8} = 0.00391$ |
| 16 | $2^{-3} = 0.125$ |

Rounding to the nearest one is off by at most half a spacing, a **relative** error of at most $u = 2^{-8} = 0.39\%$. The range is that of float32, which is why bf16 rarely overflows; what it gives up is precision. Everything below follows from this one number.

## Part 2 — RoPE frequencies rounded to bf16 (HAND bound, COMPUTED, MEASURED)

**The bug.** RoPE stores its frequencies $\omega_i = \theta^{-2i/d}$ in a buffer, and `model.to(torch.bfloat16)` converts *every floating buffer*, so each $\omega_i$ became $\omega_i' = \omega_i(1+\delta_i)$ with $|\delta_i| \le u$. Measured over the frequencies this project uses, the largest $|\delta_i|$ is $3.65\times10^{-3}$ (below $u = 3.9\times10^{-3}$) both for $\theta = 10^4$ (our models) and $\theta = 10^6$ (Qwen3).

**What it changes.** RoPE rotates query at position $p$ by $p\,\omega$ and key at $k$ by $k\,\omega$; their dot product depends only on the **difference**, $(p-k)\,\omega$. So the error that reaches an attention score is

$$(p-k)\,(\omega' - \omega).$$

It grows with the **distance** between query and key, not with where they sit. At the highest frequencies the worst case is 0.028 rad at distance 64, 0.447 at 1,024 and 1.79 at 4,096 for $\theta=10^4$ (0.074, 1.18, 4.73 for $\theta=10^6$). Equivalently: the model attends with frequencies up to 0.37% different from the ones its weights were trained with.

**What it costs, measured (Qwen3-1.7B, bf16 weights, MPS).** On journal 061's 32 windows of 256 tokens, perplexity against float32 was **+0.27%** with rounded frequencies and **+0.20%** with exact ones. On six windows of 2,048 tokens, split by position:

| positions | fixed | rounded |
|---|---|---|
| 0–256 | +0.05% | +0.15% |
| 256–512 | −0.04% | +0.16% |
| 768–1,024 | +0.31% | +0.01% |
| 1,792–2,047 | +0.14% | +0.08% |

Every figure is within a third of a percent and **neither wins consistently** at long range. So the effect on quality is small and, past the first windows, not resolved by six windows. I first claimed the error "grows along the sequence" on the strength of the angle table above; the measurement does not support that as a statement about quality. The fix is right anyway: the buffers are not weights, rounding them saves nothing, and the model should use its own frequencies. [`positional.py`](../../../qwenmoe/model/positional.py) now recomputes them in float32 after any conversion to half precision (casting the rounded value back would keep the error). ALiBi's slopes are treated the same way.

## Part 3 — A cumulative sum in bf16 cannot reach most tokens (HAND, then COMPUTED)

**Inverse-CDF sampling** (journal 058) draws $u\in[0,1)$ and returns the first token whose cumulative probability exceeds $u$. A token whose cumulative value **equals its predecessor's** can therefore never be returned.

**The bug.** Probabilities were computed in the logits' type. PyTorch accumulates a bf16 `cumsum` in float32 and **rounds each output** to bf16. Take 1,000 tokens of probability 0.001 each and count the distinct values the running sum can take:

- up to 0.25 the spacing is at most $2^{-10} < 0.001$: all **250** tokens move the sum to a new value;
- from 0.25 to 0.5 the spacing is $2^{-9}$: $0.25/2^{-9} = $ **128** values for 250 tokens;
- from 0.5 to 1 the spacing is $2^{-8}$: $0.5/2^{-8} = $ **128** values for 500 tokens.

$250 + 128 + 128 = 506$ tokens can be drawn; **494 never can**. PyTorch gives exactly 506.

**On random logits** (seed 0, scale 2) the probability mass sitting on undrawable tokens was **34.2%** at our vocabulary (4,097) and **86.5%** at Qwen3's (151,936): a bf16 seeded sampler was not sampling the model's distribution at all, and the larger the vocabulary the worse. After the fix ([`generate.py`](../../../qwenmoe/model/generate.py) casts the logits to float32 before the softmax, and the probabilities before the sum) the figures are $4\times10^{-6}\,\%$ and $0.008\%$. For float32 logits the cast does nothing, so earlier results are bit-identical.

Greedy decoding was never affected (an argmax needs no sum), and no result in this study had used seeded sampling in half precision.

## Part 4 — Time per token needs a token count (HAND, then COMPUTED)

$\text{TPOT} = (t_\text{finish} - t_\text{first})/(n-1)$, where $n$ is the number of **tokens**. A server that puts several tokens in one stream event makes an event count too small. Six tokens in two events, first at 1.0 s, finished at 2.0 s: by tokens $1.0/5 = 0.2$ s; by events $1.0/1 = 1.0$ s, **5× too slow**. The load client now asks every server for a `usage` chunk and divides by the tokens it reports, and counts the answers that carried none.

Journal 064's curve counted events. On this repository's server, 120 requests of that load produced 5,760 events for 5,760 tokens (**MEASURED**), so its TPOT figures stand.

## Part 5 — "The engine is right" in half precision (COMPUTED)

The oracle for every engine feature is `generate()`: the same tokens. In float32 that holds exactly. In bf16 it does **not**, and not because of a bug: different kernel shapes (one token against a cache, several in a verify pass, a padded batch) round differently, and `generate()` disagrees with itself between its cached and uncached paths. On the 300M model on MPS I found a step where `generate()`'s bf16 logit was 0.45 from its float32 value while the engine's was closer to float32 than the reference's.

So the yardstick changes. Let $\ell^{32}(s)$ be the float32 logits after prefix $s$. For a set of prefixes $S$ and a way of computing $\ell$, the **error** is $E = \max_{s\in S}\max_v |\ell(s)_v - \ell^{32}(s)_v|$. A configuration passes if

$$E_\text{engine} \;\le\; 2\cdot\max\big(E_\text{generate, its own prefixes},\; E_\text{plain uncached, the engine's prefixes}\big).$$

The second term is needed because a drafter makes the engine read prefixes `generate()` never sees, some harder than others. The factor 2 is a **chosen allowance**, not a derivation.

On the tiny model on a CPU (random weights, so numerically unkind): `generate()` is up to 4.04 logits from float32, tokens differ from it in 32 of 64 request–configuration pairs, and in every configuration the engine's error **equals** the yardstick (4.92, 7.29, 10.19). Adding 100 to every decode logit changes no argmax and is still reported as a `MISMATCH`.

**What it cannot see.** A fault whose logit error stays below twice the model's own noise passes in bf16. The float32 run is exact and is the sharper test of bookkeeping (blocks, positions, rollback): run both.

```mermaid
flowchart TB
  P["precision of the run"] -->|float32| E["same tokens as generate()<br/>(ties only within 4 steps)"]
  P -->|bf16| T["load the float32 model too"]
  T --> R["reference error:<br/>generate() against float32"]
  T --> Q["plain error on the engine's<br/>own prefixes, against float32"]
  T --> G["engine error:<br/>every row it computed, against float32"]
  R --> C{"engine ≤ 2 × max(reference, plain)?"}
  Q --> C
  G --> C
  C -->|yes| OK["ok / within_precision"]
  C -->|no| M["MISMATCH"]
```

## Symbols

| Symbol | Meaning |
|---|---|
| $u$ | largest relative rounding error of bf16, $2^{-8}$ |
| $\omega_i$, $\theta$, $d$ | RoPE frequency $i$, its base, the head dimension |
| $p$, $k$ | positions of a query and a key |
| $n$ | output tokens of a request |
| $\ell(s)$ | the logits after token prefix $s$ |
| $E$ | largest absolute logit difference from float32 over a set of prefixes |

## Questions that might come to mind

**Why does a framework convert buffers at all?** `Module.to` treats every floating tensor a module holds alike. That is right for weights and wrong for constants whose precision matters; other libraries keep rotary frequencies in float32 for the same reason.

**Does this affect training?** The training runs used autocast, which leaves parameters and buffers in float32 and casts per operation, so no.

**Why not compare only tokens, with a bigger tie allowance?** I tried: the allowance has to be as large as the reference's own noise, at which point it excuses almost anything. Comparing logits with float32 measures the thing in question directly.

**Is 34% lost mass visible in practice?** Only with a per-request seed (inverse-CDF sampling); `torch.multinomial` is a different path. It would have looked like a model with a much smaller vocabulary than it has.

## Sources

- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" — [arXiv:2104.09864](https://arxiv.org/abs/2104.09864).
- Press, Smith, Lewis, "Train Short, Test Long" (ALiBi) — [arXiv:2108.12409](https://arxiv.org/abs/2108.12409).
- Kalamkar et al., "A Study of BFLOAT16 for Deep Learning Training" — [arXiv:1905.12322](https://arxiv.org/abs/1905.12322).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [064 Capacity, overload and faults](064-capacity-overload-and-faults.md) · next: [067 Importing a real mixture-of-experts](067-granite-import.md) →

**This doc adds to the architecture:** what bf16 rounds (8 significant bits), RoPE frequencies rounded by a dtype move and what that does to an attention score and to Qwen3's perplexity (+0.27% against +0.20% fixed), why a bf16 cumulative sum can draw only 506 of 1,000 equal tokens (34% and 87% of the mass lost on random logits), time per token by events against tokens, and the half-precision correctness criterion: the engine's logit error against float32 held to twice the plain model's. (Code: `qwenmoe/model/positional.py, qwenmoe/model/generate.py, qwenmoe/infer/smoke.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Half precision on a device: float32 positions and sampling, engine error against float32 | [065 · Part 1 — A bf16 number keeps 8 significant bits (...](065-half-precision.md#part-1--a-bf16-number-keeps-8-significant-bits-hand) | [journal 065](../../../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md) | [`qwenmoe/infer/smoke.py:281`](../../../qwenmoe/infer/smoke.py#L281) |

**Verified by:** [`verify_065_half_precision.py`](verify_065_half_precision.py) (`uv run python docs/math/inference-engineering/verify_065_half_precision.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 058's inverse-CDF sampling, 061's bf16 variant and 060's oracle**; the Qwen3 perplexities are MEASURED inputs (git-ignored, pinned in the script), everything else runs live on the CPU See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-065). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["065 · Half precision at inference"]
    DESC["<b>What this doc adds:</b><br/>what bf16 rounds (8 significant bits), RoPE frequencies<br/>rounded by a dtype move and what that does to an attention<br/>score and to Qwen3's perplexity (+0.27% against +0.20%<br/>fixed), why a bf16 cumulative sum can draw only 506 of<br/>1,000 equal tokens (34% and 87% of the mass lost on random<br/>logits), time per token by events against tokens, and the<br/>half-precision correctness criterion: the engine's logit<br/>error against float32 held to twice the plain model's"]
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
  class CAP,STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX,SPEC,QUANT,MOEINF,SERVE inference
  class HALF cur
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
| **▶** | [065 Half precision at inference](065-half-precision.md) | [journal](../../../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md) | what bf16 rounds (8 significant bits), RoPE frequencies rounded by a dtype move and what that does to an attention score and to Qwen3's perplexity (+0.27% against +0.20% fixed), why a bf16 cumulative sum can draw only 506 of 1,000 equal tokens (34% and 87% of the mass lost on random logits), time per token by events against tokens, and the half-precision correctness criterion: the engine's logit error against float32 held to twice the plain model's |

<!-- arch-evolution:end -->
