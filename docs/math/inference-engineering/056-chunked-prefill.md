# 056 — Chunked prefill: the schedule by hand, a cost model of one iteration, and why the p99 can lie

**Companion to** [journal 056](../../../journey_of_a_model/inference-engineering/056-chunked-prefill.md). Every number below is
reproduced by [`verify_056_chunked_prefill.py`](verify_056_chunked_prefill.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real scheduler (Parts 1–3) and the cost model (Part 4) |
| **COMPUTED** | A deterministic run of the real `Scheduler` |
| **MEASURED** | 2026-11-25/26, one laptop (MPS, torch 2.13.0, fp32), a steady stream of short requests with a long prompt injected every few seconds. Counts are printed beside every figure; p99 needs about a hundred gaps and the "during a long prefill" groups often have fewer |

## Part 1 — A long prompt in chunks, beside decoding requests (HAND)

**Terms.** *Prefill* computes the keys and values of a prompt (and produces its first token). *Decode* produces one token per request per iteration. *Head-of-line blocking*: a long
prefill occupies an iteration, so every request that is decoding waits for it to end before getting its next token. *Chunked prefill*: compute at most `prefill_chunk_tokens` of a prompt
per iteration and mix those chunks with everyone else's decode tokens.

**The idea that makes it small.** A request always has *uncomputed tokens*, $\text{len(tokens)}-\text{num\_computed}$. A decode step is the case where one is left; a prefill chunk is
the case where many are. An iteration computes at most $\min(\text{left},\,c,\,\text{budget})$ of them, and a token is **sampled only when the chunk reaches the end**.

Budget $6$ tokens, chunk $c=4$, blocks of $4$. Two short requests are already decoding (1 token each). A 10-token prompt arrives. Each iteration: decodes take $2$, the prompt takes
$\min(\text{left},\,4,\,6-2)$:

```
  iter   decoding  chunk  batched  long tokens before  after
     1     [1, 2]      4        6                   0      0
     2     [1, 2]      4        6                   0      0
     3     [1, 2]      2        4                   0      1       <- 4 + 4 + 2 = 10: the chunk reaches the end, its first token is sampled
     4  [1, 2, 3]      0        3                   1      2       <- now a decode row
```

The short requests decode in every iteration. Without chunking the same prompt would be $10$ tokens in one iteration.

```mermaid
gantt
    title Iterations 1-4 (each cell one iteration, the long prompt is 10 tokens)
    dateFormat X
    axisFormat %s
    section Whole prompt
    short requests wait       :crit, 0, 1
    10-token prefill          :0, 1
    section Chunked (c = 4)
    chunk 4 + 2 decodes       :0, 1
    chunk 4 + 2 decodes       :1, 2
    chunk 2 + 2 decodes       :2, 3
    long prompt decodes       :3, 4
```

## Part 2 — Chunk boundaries against block boundaries (HAND)

A 10-token prompt, blocks of 4: after each chunk the table holds $\lceil\text{length}/4\rceil$ blocks.

```
  chunk 4: table length [4, 8, 10], blocks [1, 2, 3]
  chunk 3: table length [3, 6, 9, 10], blocks [1, 2, 3, 3]
```

With $c=4$ equal to the block size every boundary is a block boundary. With $c=3$ the second chunk starts inside block 1 and ends inside block 2, and the fourth adds one token to a
half-full block. The paged cache (task 9) does not care: it writes each chunk into whichever slots the block table gives, and the gather returns the whole prefix.

## Part 3 — Decode rows are never starved (HAND)

Budget $6$, $c=6$, four decode rows (priority 1) and a more urgent prefilling request (priority 0, served first in the queue). Without a rule it takes $\min(\text{left},6,6)=6$ and
leaves nothing for the decodes. The scheduler reserves one token per decode row still waiting in the queue: $6-4=2$.

```
  real scheduler: decode rows [1, 2, 3, 4], the prompt's chunk 2, batched 6
```

After $5$ iterations at $2$ tokens each the prompt has $10$ of its $12$ tokens: slower, but nobody else waits.

## Part 4 — A cost model of one prefill iteration (HAND; fitted on two points, tested on the rest)

Let an iteration that computes $m$ tokens take $a+b\,m$: $a$ is a fixed cost (weight reads, kernel launches, host work) and $b$ a per-token cost. A prompt of $n$ tokens in
$k=\lceil n/c\rceil$ chunks, alone, takes $k\,a+n\,b$ to its first token. Two chunk sizes give both parameters:

$$a=\frac{T_2-T_1}{k_2-k_1},\qquad b=\frac{T_1-k_1 a}{n}.$$

Fitted on "chunking off" ($k=1$) and chunk 64, then asked about the others:

```
  ours (224-token prompt): a = 51.9 ms per iteration, b = 0.307 ms per token
   chunk   k  predicted ms  measured ms   error
     128   2         172.5        174.9   -1.4%
      32   7         432.0        372.1  +16.1%
      16  14         795.3        752.3   +5.7%
  Qwen3-1.7B (480-token prompt): a = 33.3 ms per iteration, b = 0.818 ms per token
     128   4         525.8        493.1   +6.6%
```

The fixed cost per iteration is $52$ ms for ours and $33$ ms for Qwen3; the per-token cost $0.31$ and $0.82$ ms. At a 64-token chunk, ours spends **73%** of an iteration on the fixed cost and Qwen3
**39%**. Ours is host-bound (task 5), so cutting a prompt into pieces mostly multiplies the fixed cost; Qwen3's prefill is compute-bound, so it pays per token.

**Does it predict the stall itself?** A short request's gap during a long prefill is one iteration: its normal gap plus the chunk's forward, $\text{normal}+a+b\,\min(c,n)$:

```
          chunk  predicted ms  measured ms   error
    ours    off         165.9        157.7   +5.2%
    ours    128         137.3        141.0   -2.7%
    ours     64         120.4        131.0   -8.1%
    ours     32         111.0        133.2  -16.7%
    ours     16         106.6        129.9  -17.9%
   Qwen3    off         472.8        417.1  +13.4%
   Qwen3    128         184.8        171.5   +7.8%
   Qwen3     64         132.5        129.5   +2.4%
```

Qwen3: within 15% at every chunk size. Ours: within 6% for the whole prompt and chunk 128, but it **under-predicts** by 8% at chunk 64 and 17–18% at 32 and 16: the measured gap stops falling
at about $130$ ms while the model says it should keep falling to about $107$. Something per iteration that the alone-prefill fit does not contain appears once short requests share the iteration.
I did not find it (candidates: gathering the long prompt's growing prefix, a second forward's launches).

## Part 5 — What the short requests feel (MEASURED)

Six (ours) or four (Qwen3) short requests decode in a closed loop; every 4 s (ours, a 224-token prompt) or 10 s (Qwen3, a 480-token prompt) a long prompt arrives. *ITL* is the gap between one
token of a request and its next. *During* means a gap that overlaps a long prompt's prefill window (from the iteration that admitted it to the one that made its first token).

```
  ours
   chunk  ITL p50 all  during p50  x normal  during max  n during  long TTFT   tok/s  vs off
     off         45.3       157.7       3.5       189.4        48      0.103   125.0   +0.0%
     128         46.1       141.0       3.1       363.7       108      0.216   120.3   -3.8%
      64         48.9       131.0       2.7       229.0       180      0.460   111.6  -10.7%
      32         49.3       133.2       2.7       229.9       330      0.871   102.9  -17.7%
      16         49.8       129.9       2.6       518.3       744      2.186    78.3  -37.4%

  Qwen3-1.7B
   chunk  ITL p50 all  during p50  x normal  during max  n during  long TTFT   tok/s  vs off
     off         46.9       417.1       8.9       418.9        20      0.370    79.7   +0.0%
     128         46.8       171.5       3.7       175.7        64      0.917    77.5   -2.8%
      64         46.9       129.5       2.8       135.9       140      1.108    77.0   -3.4%
```

- **The stall exists on both.** A short request's gap during a long prefill is $3.5\times$ its normal gap on ours and $8.9\times$ on Qwen3.
- **Qwen3: chunking cures it.** The stall's median falls $59\%$ (chunk 128) and $69\%$ (chunk 64); the worst gap $419\to136$ ms. The long prompt's first token takes $3.0\times$ longer under load ($0.37\to1.11$ s) and total
  throughput falls $3.4\%$.
- **Ours: chunking barely helps and costs a lot.** The best median stall is $17\%$ shorter ($157.7\to131.0$ ms), the worst gap did **not** fall ($189\to229$ ms at chunk 64; $364$ ms and $518$ ms at chunks 128 and 16,
  single runs that I read as noise but cannot prove), the long prompt's first token takes $4.5\times$ longer at chunk 64 and $21\times$ at chunk 16, and throughput falls $11\%$ and $37\%$. This is Part 4's fixed cost:
  at chunk 64, $73\%$ of the iteration is overhead.
- **Alone,** the long prompt's own first token: ours $120.6$ ms whole, $276.3$ ms at chunk 64 and $752.3$ ms at chunk 16; Qwen3 $425.9$, $493.1$ (128) and $659.0$ ms (64). Alone-versus-under-load comparisons carry about
  $\pm15\%$ (Qwen3's whole-prompt TTFT was $0.37$ s under load against $0.43$ s alone).

## Part 6 — Why a p99 over all gaps can get worse while the worst gap gets better (HAND, then the data)

Every gap that overlaps a prefill is slow. If those are a fraction $f$ of all gaps, the p99 of all gaps is a gap from the slow group exactly when $f>1\%$, and from the normal group when $f<1\%$.
Chunking makes the slow gaps shorter but far more numerous (one per chunk, per running request).

```
          chunk   f = n during / n all   p99 all  during p50  p99 near the stall?
    ours    off                  1.13%     139.9       157.7                 True
    ours     16                 29.31%     354.4       129.9                 True
   Qwen3    off                  0.54%      55.4       417.1                False
   Qwen3    128                  1.78%     171.0       171.5                 True
   Qwen3     64                  4.03%     131.7       129.5                 True
```

(All eight rows are in the script's output; "near the stall" matches $f>1\%$ in every one.) Qwen3 with chunking **off** has only $0.54\%$ of gaps stalled, so its p99 ($55.4$ ms) does not see the $417$ ms
stall at all. Turning chunking on makes the stall $171\to130$ ms and the p99 "worse" ($55\to132$–$171$ ms) only because the stalled gaps now exceed $1\%$ of all gaps. A p99 taken over all of a stream's
gaps measures how *often* it stalls as much as how badly. The honest measures are the stall's own distribution (its median and maximum, with the count) and what each request experiences.

## Questions that might come to mind

**Why does a chunk reach the end before a token is sampled?** Only the last position of a request's tokens has a logit that predicts a *new* token; a partial chunk's last position predicts a prompt token that is already known.

**Does chunking change the output?** No. Under greedy decoding every request equals `generate()` alone for chunk sizes 3, 4, 8 (on and off a block boundary), prompts shorter than, equal to and longer than the chunk, with ample and tight pools (tests/test_chunked_prefill.py).

**What happens if the pool runs out in the middle of a prompt?** The request can be evicted like any other; its progress is forgotten and it restarts. A hand-derived case is in the tests: another request's decode growth takes the blocks promised to a prompt still being prefilled.

**Why admit a prompt only if its whole block count is free, when only the first chunk is allocated?** So that an admitted prompt is not immediately starved. The blocks promised to prompts already in flight are subtracted, so two long prompts admitted together cannot each count the same free blocks.

## Symbols

| Symbol | Meaning |
|---|---|
| $c$ | `prefill_chunk_tokens` |
| $n$ | prompt length in tokens |
| $k$ | $\lceil n/c\rceil$, iterations to compute a prompt |
| $a$, $b$ | fixed cost per iteration, cost per token |
| $f$ | fraction of all inter-token gaps that overlap a long prefill |

## Sources

- Agrawal et al. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* OSDI 2024.
  [arXiv:2403.02310](https://arxiv.org/abs/2403.02310) (chunked prefills with stall-free batching: the same idea at scale).
- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
  [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model
  [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [055 Continuous batching](055-continuous-batching.md) · next: [057 Prefix caching](057-prefix-caching.md) →

**This doc adds to the architecture:** a long prompt split into chunks beside decode rows (scheduler arithmetic), chunk and block boundaries, a two-parameter cost model of an iteration, and why a p99 over all gaps can get worse while the worst gap improves. (Code: `qwenmoe/infer/scheduler.py, qwenmoe/infer/engine.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Chunked prefill: long prompts beside decode rows | [056 · Part 1 — A long prompt in chunks, beside decoding...](056-chunked-prefill.md#part-1--a-long-prompt-in-chunks-beside-decoding-requests-hand) | [journal 056](../../../journey_of_a_model/inference-engineering/056-chunked-prefill.md) | [`qwenmoe/infer/scheduler.py:201`](../../../qwenmoe/infer/scheduler.py#L201) |

**Verified by:** [`verify_056_chunked_prefill.py`](verify_056_chunked_prefill.py) (`uv run python docs/math/inference-engineering/verify_056_chunked_prefill.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 055's scheduler and engine, 054's paged cache and 049's host-bound versus device-bound split**; Part A is `SCALE_300M`, Part B is Qwen3-1.7B (052). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-057). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["056 · Chunked prefill"]
    DESC["<b>What this doc adds:</b><br/>a long prompt split into chunks beside decode rows<br/>(scheduler arithmetic), chunk and block boundaries, a<br/>two-parameter cost model of an iteration, and why a p99<br/>over all gaps can get worse while the worst gap improves"]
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
    BATCHGEN["Batched generation: slots, padding waste, roofline check"]
    PAGED["Paged KV cache: blocks, block tables, gather"]
    ENGINE["Continuous-batching engine: scheduler, preemption"]
    CHUNK["Chunked prefill: long prompts beside decode rows"]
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
  class BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE inference
  class CHUNK cur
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
| **▶** | [056 Chunked prefill](056-chunked-prefill.md) | [journal](../../../journey_of_a_model/inference-engineering/056-chunked-prefill.md) | a long prompt split into chunks beside decode rows (scheduler arithmetic), chunk and block boundaries, a two-parameter cost model of an iteration, and why a p99 over all gaps can get worse while the worst gap improves |

<!-- arch-evolution:end -->
