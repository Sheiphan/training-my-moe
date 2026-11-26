# 054 — The paged KV cache: fragmentation by hand, block-table indexing, the gather layout, and what the gather costs

**Companion to** [journal 054](../../../journey_of_a_model/inference-engineering/054-paged-kv-cache.md). Every number below is
reproduced by [`verify_054_paged_kv_cache.py`](verify_054_paged_kv_cache.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper on a small example, then asserted against the real `BlockPool` / `BlockTable` / `PagedBatch` (Parts 1, 3, 4) |
| **COMPUTED** | A deterministic run of real objects: the memory table (seeded lengths) and the `torch.equal` checks (Parts 2, 5). Recomputed, never embedded |
| **MEASURED** | One session on this machine, 2026-11-25: MPS, torch 2.13.0, fp32, a laptop under load (Part 6). Medians of 3–5 repetitions; no percentiles |

## Part 1 — Internal fragmentation: at most $b-1$ slots per sequence (HAND)

**Terms.** A *block* holds $b$ tokens' keys and values (the *block size*). A *block table* lists a sequence's blocks in order.
A sequence of $n$ tokens needs $\lceil n/b\rceil$ blocks, so it reserves $b\lceil n/b\rceil$ *slots* and uses $n$.
*Internal fragmentation* is the reserved-but-unused part inside the last block:

$$\text{waste}(n)=b\lceil n/b\rceil-n\in\{0,1,\dots,b-1\}.$$

It is $0$ when $n$ is a multiple of $b$ and $b-1$ when $n\equiv 1 \pmod b$. As $n$ grows by one the waste steps
$b-1,b-2,\dots,1,0,b-1,\dots$, so if a sequence is equally likely to end anywhere in a block, the average is
$\frac{(b-1)+(b-2)+\dots+0}{b}=\frac{b-1}{2}$.

**Worked example.** $b=4$, sequences of $5,8,9$ tokens: blocks $2,2,3$ (7 blocks = 28 slots), waste $3,0,3$.

```
  blocks = ceil(n/b)  = [2, 2, 3] -> 7 blocks = 28 slots; waste = slots - n = [3, 0, 3] = 6 slots
  fragmentation = 6/28 = 0.2143
  real pool: used 7, live tokens 22, fragmentation 0.2143
```

And by enumerating every length $n=1..8b$ with the real `BlockTable`:

```
     b  max waste  = b-1  mean waste  = (b-1)/2
     1          0      0       0.000      0.000
     4          3      3       1.500      1.500
    16         15     15       7.500      7.500
    64         63     63      31.500     31.500
```

**Terms for the other kind.** *External* fragmentation is free memory that exists but is split into pieces too small to
use. Paged storage has none by construction: every block is the same size, so any free block fits any request. What a
contiguous cache suffers instead is *over-reservation* (Part 2).

```mermaid
flowchart LR
    S["sequence, n = 9 tokens"] --> T["block table [7, 2, 5]"]
    T --> B1["block 7: tokens 0-3"]
    T --> B2["block 2: tokens 4-7"]
    T --> B3["block 5: token 8 + 3 unused slots"]
    B3 -. "waste = 3 = b - 1 - (n-1) mod b" .-> W["internal fragmentation"]
```

## Part 2 — What each scheme reserves against what is live (COMPUTED)

64 sequences, each part-way through its life: prompt uniform on $32..128$, then a uniform share of an output uniform on
$16..128$, seed 0. Lengths $42..214$, mean $117.8438$, total $7542$ tokens. KV bytes per token ($4$-byte floats):
$20{,}480$ for our model, $229{,}376$ for Qwen3-1.7B.

```
  ours (max_seq_len 256): 20,480 B/token, live 154.5 MB
    contiguous_max_length    reserved      335.5 MB   reserved/live   2.172
    contiguous_growing       reserved      280.5 MB   reserved/live   1.816
    paged_16                 reserved      164.5 MB   reserved/live   1.065
    paged_128                reserved      241.2 MB   reserved/live   1.561
  Qwen3-1.7B (max_seq_len 4096, importer cap): 229,376 B/token, live 1730.0 MB
    contiguous_max_length    reserved    60129.5 MB   reserved/live  34.758
    contiguous_growing       reserved     3141.5 MB   reserved/live   1.816
    paged_16                 reserved     1842.3 MB   reserved/live   1.065
```

(All block sizes are in the script's output.) The three contiguous-or-paged ratios:

- **Reserve `max_seq_len` per sequence** (the pre-paging norm): ratio $=\max\_seq\_len/\bar n$. $256/117.8438=2.1724$ for ours;
  $4096/117.8438=34.7579$ for Qwen3. An identity, not a measurement. The Qwen3 figure depends on the **4096 cap our importer
  chose**; its own context is $40{,}960$, which would make the ratio exactly $10\times$ larger ($348$).
- **One tensor padded to the longest** (what `generate_batch` does today): ratio $=\max n/\bar n=214/117.8438=1.8160$, for either model.
- **Paged**, block size $b$: the exact figure is the real pool's. Part 1's average waste gives the approximation
  $1+\frac{b-1}{2\bar n}$:

```
     b    exact   approx      gap
     1   1.0000   1.0000  +0.0000
     4   1.0114   1.0127  +0.0013
    16   1.0650   1.0636  -0.0013
    32   1.1244   1.1315  +0.0072
   128   1.5614   1.5388  -0.0225
```

The approximation holds to 2% while $b$ is small against the lengths. At $b=128$ it is off by $0.0225$: a 57-token sequence
occupies one 128-slot block and wastes $71$, not $63.5$, because the length does not end uniformly inside the block.
**Larger blocks waste more memory** and make fewer, bigger pieces to manage; $b=16$ costs $6.5\%$ here.

## Part 3 — Block-table indexing (HAND)

Position $p$ lives in `blocks[p // b]` at offset `p % b`; the flat slot in a layer's storage tensor is
$\text{blocks}[\lfloor p/b\rfloor]\cdot b+(p\bmod b)$. Block size $4$, table $[7,2,5]$, $p=10$: $\lfloor 10/4\rfloor=2\to$ block
$5$; $10\bmod4=2$; slot $=5\cdot4+2=22$. The real `BlockTable.slot(10)` returns $22$.

## Part 4 — The gather layout of a ragged batch (HAND)

A width-$6$ left-padded prefill whose rows hold $2,6,4$ real tokens, $b=4$, a pool that hands out blocks $0,1,2,3$ in order.
**Only real tokens are stored.** Row 0 takes block 0 (slots 0, 1); row 1 takes blocks 1, 2 (slots 4–7, 8, 9); row 2 takes block 3
(slots 12–15). One extra slot, number $16$ (after the $4\times4$ real ones), is never written and so always reads as zeros;
pad columns point at it. The gathered tensor is left-aligned, which is exactly the contiguous cache's layout, so the engine's
mask and positions are unchanged:

```
  gather index (row-major, width 6; padding -> the zero slot 16):
    [16, 16, 16, 16, 0, 1]
    [4, 5, 6, 7, 8, 9]
    [16, 16, 12, 13, 14, 15]
  real PagedBatch.begin_step: gather index equal; write slots [0, 1, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15]
  real source columns [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17]
  blocks used: 4 = sum of ceil(count/b); a contiguous cache would hold 3 x 6 = 18 token slots, this holds 16 (4 blocks x 4) with 12 live
```

The source columns say which of the $B\times\text{new\_len}$ new-token entries are real: row 0 keeps its last 2 columns
($4,5$), row 2 its last 4 ($14..17$ = row offset 12 plus columns $2..5$).

## Part 5 — The gathered K/V equal the contiguous cache's (COMPUTED)

```
  GQA, b = 3, appends of 5,1,1,3,1,1,1,4 tokens; width after each: [5, 6, 7, 10, 11, 12, 13, 17]; every K and V torch.equal to LayerKVCache's
  MLA, appends of 4,1,1,2,1: latent and shared RoPE key torch.equal to LatentKVCache's
```

The widths cross many block boundaries ($17>5b$). Greedy generation through the paged cache equals the contiguous cache
and `generate()` alone for every positional scheme and block sizes $1,2,3,4,16$ (the tests); here is only the K/V identity.

## Part 6 — What the gather costs (MEASURED)

**(a) The whole decode step** (`generate_batch`, 64-token prompts, 32 new tokens, block size 16; contiguous and paged
alternated in one process, so machine load hits both alike):

```
  model   B  contiguous ms  paged ms  delta ms  delta %  paged slower in every repetition?
  ours    1          26.86     28.41      1.55      5.8  yes
  ours    8          46.86     47.80      0.94      2.0  NO: ranges overlap
  qwen3   1          39.70     43.02      3.32      8.4  yes
  qwen3   8          59.13     62.75      3.62      6.1  yes
```

Ours at $B=8$ (+2.0%) cannot be told from noise: the repetitions' ranges overlap. (The benchmark script printed $5.7\%$ for
ours at $B=1$ from unrounded timings; the rounded inputs here give $5.8\%$.)

**(b) One layer**, batch 8, one token appended to a cache of $T$ tokens, `torch.cat` against write-and-gather. The paged cost
splits into *begin* (host: extend the tables, build the index tensors; **once per step**) and *append* (device: write one
token, gather $T+1$; **once per layer**):

```
  model      T   cat us  begin us  append us  append - cat  x cat  GB/s cat  GB/s paged
  qwen3     64     74.4     184.9      188.5         114.1   2.53     114.5        45.2
  qwen3    256    209.7     188.5      331.7         122.0   1.58     160.6       101.6
  qwen3   1024    749.3     210.0      896.6         147.3   1.20     179.3       149.8
  ours      64     38.8     165.0      153.0         114.2   3.94      54.9        13.9
  ours    1024    215.7     183.2      288.2          72.5   1.34     155.7       116.5
```

"GB/s" counts one read plus one write of the returned bytes $2\cdot B\,H_{kv}(T+1)\,d\cdot4$ each way. At Qwen3's $T=1024$ the
contiguous `cat` moves bytes at $179$ GB/s (the copy probe measured $220.5$ in the session of journal 053) and the paged append at
$150$: within $1.2\times$. The **excess** of append over `cat` is $60$–$150\,\mu$s per layer at every $T$ while `cat` itself
grows $10.1\times$: the price of paging at these sizes is a roughly fixed number of extra kernels per layer, not extra bytes.

**(c) Does the micro predict the step?** Predicted extra step time $=\text{begin}+L\,(\text{append}-\text{cat})$, with $L=10$
layers (ours) and $28$ (Qwen3), taken at the step's contexts $65..95$ by averaging $T=64$ and $T=128$:

```
  model   at T=64 ms  at T=128 ms  mean ms  measured B=8  measured B=1
  ours         1.307        0.845    1.076         0.940         1.550
  qwen3        3.380        2.583    2.981         3.620         3.320
```

Within 25% of the measured $B=8$ difference for both models. It is a batch-8 micro-benchmark, and ours at $B=1$ pays more than
predicted ($1.55$ against $1.08$ ms): host-bound launches do not shrink with the batch. Read the agreement as an order of
magnitude, not a model.

**(d) Two changes after the first version** (ours, batch 8, microseconds; the four runs were back to back, and the `cat` at $T=1024$
is the control):

```
  v1 (index tensors on the device, masked_fill)    begin  759.7- 839.2   append at T=1024  689.9   (cat at T=1024: 210.7)
  v2 (index tensors on the CPU)                    begin  245.3- 319.1   append at T=1024  668.6   (cat at T=1024: 207.4)
  v3 (+ a zero slot instead of masked_fill)        begin  158.4- 210.9   append at T=1024  285.5   (cat at T=1024: 215.1)
  final (the table above)                          begin  161.0- 183.2   append at T=1024  288.2   (cat at T=1024: 215.7)
```

`begin_step` cost about $0.8$ ms per step at first (index tensors built on the device plus a `.max()` read-back); building them on
the CPU and moving them in one transfer cut it to about $0.3$ ms. Pointing pad columns at a never-written zero slot, instead of
a `masked_fill_` pass over the gathered tensor, cut the append at $T=1024$ from $669$ to $286\,\mu$s (that pass was a third read-write
of the whole result). `cat` at $T=1024$ stays within $4.0\%$ across the four runs, so the change is the code, not the machine. (The
`append / cat` ratio at small $T$ is not a good way to see this: `cat` itself varied from $39$ to $122\,\mu$s at $T=64$ between runs.)
The table in (a)–(c) is the final code.

## Questions that might come to mind

**Why return a gathered tensor instead of reading blocks in place?** Because then `Attention` and `MLAAttention` need no change
and the equality with the contiguous cache is checkable with `torch.equal`. A fused paged-attention kernel (vLLM's) reads the
blocks directly and avoids this copy; no task builds one, and task 19 compares with an engine that has one. This module measures what the *simple* version costs.

**Does `torch.cat` also copy the whole prefix?** Yes: each append allocates a new $T+1$ tensor and copies. That is why the
paged cache is only $1.2$–$2\times$ it per layer rather than much worse: both pay the copy.

**Why are pad columns zeros and not garbage like the contiguous cache's?** They are masked either way, but zeros make the
equality with the contiguous cache a clean `torch.equal` on the real columns and "zero" on the rest.

**Why not just use a small block size?** Block size $1$ wastes nothing but makes the table as long as the sequence, so the
gather index and the per-step host work grow with the length. $16$ is vLLM's default; here it costs $6.5\%$ memory.

**What does `fragmentation` not count?** Blocks shared between sequences (task 11's prefix cache): a shared block's tokens would be
counted once per owner. The figure is meaningful without sharing.

## Symbols

| Symbol | Meaning |
|---|---|
| $b$ | block size, tokens per block |
| $n$, $\bar n$ | a sequence's length, the mean length |
| $T$ | tokens already in a layer's cache at a decode step |
| $B$ | rows (sequences) in the batch |
| $H_{kv}$, $d$, $L$ | KV heads, head width, layers |

## Sources

- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
  [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) (blocks, block tables, near-zero waste, the fused kernel this module does not have).
- Williams, Waterman, Patterson. *Roofline.* CACM 2009. [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
  (bytes against bandwidth for the GB/s figures).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model
  [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [053 Batched generation](053-batched-generation.md) · next: [055 Continuous batching](055-continuous-batching.md) →

**This doc adds to the architecture:** internal fragmentation by hand (at most b-1 slots per sequence), reserved-vs-live memory for three schemes on a seeded mixed-length workload, block-table indexing, the gather layout of a ragged batch, and what the gather costs against torch.cat. (Code: `qwenmoe/infer/paged_cache.py, scripts/bench_paged.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Paged KV cache: blocks, block tables, gather | [054 · Part 1 — Internal fragmentation: at most b-1 slot...](054-paged-kv-cache.md#part-1--internal-fragmentation-at-most-b-1-slots-per-sequence-hand) | [journal 054](../../../journey_of_a_model/inference-engineering/054-paged-kv-cache.md) | [`qwenmoe/infer/paged_cache.py:39`](../../../qwenmoe/infer/paged_cache.py#L39) |

**Verified by:** [`verify_054_paged_kv_cache.py`](verify_054_paged_kv_cache.py) (`uv run python docs/math/inference-engineering/verify_054_paged_kv_cache.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 047's KV bytes per token and 053's batch driver**; Part A is `SCALE_300M`, Part B is Qwen3-1.7B (052). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-057). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["054 · The paged KV cache"]
    DESC["<b>What this doc adds:</b><br/>internal fragmentation by hand (at most b-1 slots per<br/>sequence), reserved-vs-live memory for three schemes on a<br/>seeded mixed-length workload, block-table indexing, the<br/>gather layout of a ragged batch, and what the gather costs<br/>against torch.cat"]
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
  class BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN inference
  class PAGED cur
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
| **▶** | [054 The paged KV cache](054-paged-kv-cache.md) | [journal](../../../journey_of_a_model/inference-engineering/054-paged-kv-cache.md) | internal fragmentation by hand (at most b-1 slots per sequence), reserved-vs-live memory for three schemes on a seeded mixed-length workload, block-table indexing, the gather layout of a ragged batch, and what the gather costs against torch.cat |

<!-- arch-evolution:end -->
