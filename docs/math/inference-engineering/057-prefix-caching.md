# 057 — Prefix caching: chained keys, what a hit saves, the exact maximum, and release order

**Companion to** [journal 057](../../../journey_of_a_model/inference-engineering/057-prefix-caching.md). Every number below is
reproduced by [`verify_057_prefix_caching.py`](verify_057_prefix_caching.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1–3, 5) |
| **COMPUTED** | A deterministic run of the real `PrefixCache`, `BlockPool`, `Scheduler`, `Engine` (stub runner): including the eviction-order experiment of Part 5 |
| **MEASURED** | 2026-11-26, one **loaded** laptop (load average 5–7; MPS, torch 2.13.0, fp32). Each condition run twice in ABBA order, so drift is visible. 60 requests per run (ours), 30 (Qwen3) |

## Part 1 — A block's key includes its parent (HAND)

**Terms.** *Prefix caching*: requests that start with the same tokens (a system prompt, a few-shot preamble, earlier chat turns) share the KV blocks those tokens fill, so
they are computed once. Only *full* blocks are cached. A *hit* is a block the scheduler hands to a new request instead of computing it.

The keys and values of a block depend on **every token before it**, not only on its own. So a block is identified by its tokens *and its parent* (the block before it):

$$\text{key}_1=h\bigl(\text{None},\,\text{tokens}_1\bigr),\qquad \text{key}_i=h\bigl(\text{key}_{i-1},\,\text{tokens}_i\bigr).$$

Blocks of 4 tokens: $A=(1,2,3,4)$, $B=(5,6,7,8)$, $C=(9,10,11,12)$. Prompt $P=AB$ and prompt $Q=CB$ have the same second block, but $\text{key}(P,2)=h(\text{key}(A),B)$ and
$\text{key}(Q,2)=h(\text{key}(C),B)$ differ, so a lookup cannot confuse them. The keys of a prompt are computed from its tokens alone.

```mermaid
flowchart LR
    subgraph P["prompt P = A B"]
        A1["A<br/>key a"] --> B1["B<br/>key h(a, B)"]
    end
    subgraph Q["prompt Q = C B"]
        C1["C<br/>key c"] --> B2["B<br/>key h(c, B)"]
    end
    B1 -. "same tokens, different keys,<br/>different parents" .- B2
```

**A hit is verified, never trusted on the hash.** The table maps a key to a *bucket* of candidates. A candidate is accepted only if (1) its stored tokens equal the asked-for tokens **and**
(2) its parent is the very entry the previous block of this lookup matched (identity, not equality). By induction the whole prefix is then equal, whatever the hash function did. With every key forced to $0$:

```
  lookup(A B) -> own blocks: True;  lookup(C B) -> own blocks: True;  lookup(D B) -> []
```

B's two entries then have equal tokens **and** equal keys; only the parent check keeps them apart. A collision costs a miss, never a wrong answer.

## Part 2 — What a hit saves (HAND, then the real scheduler and engine)

A 10-token prompt, blocks of 4: the cache can supply $\lfloor10/4\rfloor=2$ full blocks $=8$ tokens. But the request's **next token comes from the logits of its last position**, so at least one token
must be computed: the cap is $\lfloor(10-1)/4\rfloor=2$ blocks. Compute $10-8=2$ tokens, not 10. A prompt of exactly 8 tokens with both blocks cached: cap $\lfloor7/4\rfloor=1$ block; the last block is
recomputed into a fresh, private block.

```
  10-token prompt, 2 blocks cached: scheduled 2 tokens, 8 from the cache, table length 10, blocks 3
  8-token prompt, both blocks cached: scheduled 4 tokens, 4 from the cache (the cap), last block private: True
```

**Admission must count what a hit revives.** A cached block nobody holds sits idle and counts as free (it can be evicted at any time). A hit takes it back, and it stops being allocatable. Pool of 4 blocks, 2 idle
cached; a request that matches both and needs 1 new block consumes new (1) + revived (2) $=3$ of the 4 allocatable:

```
  before: allocatable 4, idle cached 2
  after admitting it: allocatable 1, held 3, idle cached 0
```

**Counters** (Requirement 4.5), four requests of 9, 10, 9 and 5 tokens, blocks of 4: request 2 hits 8 tokens (2 blocks), request 3 hits 4 (it shares only the first block), the others 0.

```
    tokens 12/33 = 0.3636   (hand: 12/33 = 0.3636);  blocks 3/7 = 0.4286   (hand: 3/7 = 0.4286)
```

## Part 3 — The most a shared-prefix workload can save (HAND, derived from the workload)

Prompts of 192 tokens; a fraction $f$ of the requests start with the same 160 tokens (10 blocks of 16). The first such request computes and registers them; every later one finds all 10 (the cap allows
$\lfloor191/16\rfloor=11$). So over a whole run of $n$ requests with $s$ sharers:

$$\text{prefill tokens with the cache}=192\,n-160\,(s-1).$$

$s$ is read from the workload itself (`Workload.sample()`), so the prediction needs nothing measured:

```
  model     f   n  sharers  predicted  measured   saved  saved %  evictions in that run
  ours    0.5  60       29       7040      7040    4480    38.9%                    189
  ours    0.9  60       56       2720      2720    8800    76.4%                      0
  qwen3   0.5  30       11       4160      4160    1600    27.8%                      5
  qwen3   0.9  30       28       1440      1440    4320    75.0%                      0
```

(The $f=0$ rows, $11520$ and $5760$, are in the script's output.) **Measured equals the maximum exactly in all six cases**, including the runs with hundreds of evictions: the pool churned unrelated blocks while
the shared prefix was reused often enough to stay recent. That says nothing about a workload where it is *not* reused often enough: Part 5.

## Part 4 — Time to first token against tokens cached, one request alone (MEASURED)

With $k$ tokens cached, a prefill computes $m=192-k$ tokens, so by the cost model of [journal 056](../../../journey_of_a_model/inference-engineering/056-chunked-prefill.md) ($a+b\,m$) TTFT is a straight line in the uncached tokens.
**Qwen3**, fitted on the two end points and tested on the four between:

```
    a = 58.7 ms, b = 1.677 ms per token  (journal 056's quiet-machine fit was a = 33.3, b = 0.818: this loaded session is slower per token)
     cached  uncached  predicted ms  measured ms   error
          0       192         380.7        380.7   +0.0%
         32       160         327.0        296.3  +10.4%
         64       128         273.4        268.5   +1.8%
        128        64         166.0        143.1  +16.0%
        160        32         112.3        104.9   +7.1%
        176        16          85.5         85.5   +0.0%
```

TTFT falls monotonically ($381\to86$ ms, $-78\%$) and the line holds to about 16% at every point. **Ours**, host-bound, 15 repetitions per point on this loaded machine:

```
     cached  median ms   min ms   spread (min..max) ms
          0      218.3     93.3         93..366
        160      156.1     82.8         83..257
        176      187.0     74.2         74..331
```

(All six rows are in the script's output.) Neither the median nor the minimum falls monotonically, and the *same cold prefill* ranged over $273$ ms, more than $3\times$ the roughly $49$ ms that journal 056's model says
160 cached tokens are worth on our model. **The effect on our model is real in tokens (Part 3) and unresolved in milliseconds on this machine.**

## Part 5 — Release order decides what eviction strands (COMPUTED)

A registered block nobody holds stays resident and is reclaimed, least recently released first, only when the pool needs a block. Blocks go idle in the order they are **released**, and a request's table releases its
blocks from root to leaf. Root first makes the chain's root the oldest idle block, so the first eviction removes it, and no lookup can reach the rest (a lookup walks from the root; the descendants stay resident but stranded).
Leaf first evicts the leaves and the prefix stays usable.

Experiment: 16 blocks of 4 tokens. A *sharer* (the same 32-token prefix = 8 blocks, plus 4 unique tokens) is followed by two unrelated 20-token requests (5 blocks each) that churn the pool; 40 cycles.

```
  release ROOT first: sharer hits (tokens of 32) in the first 6 cycles [0, 0, 0, 0, 0, 0]; mean after the first 0.0 of 32; evictions 744
  release LEAF first: sharer hits (tokens of 32) in the first 6 cycles [0, 24, 24, 24, 24, 24]; mean after the first 24.0 of 32; evictions 510
```

Root first: the shared prefix **never** hits, although eight of its blocks are resident much of the time. Leaf first: 24 of 32 tokens (6 of 8 blocks) hit every time. **The first version of this module released root first.**
Part 3 shows the measured runs lost nothing to it (their prefix was reused often enough to stay recent); the experiment above is the case where it is not. `BlockPool.release_leaf_first = False` reproduces the old
behaviour. A second failure mode that remains: evicting the *root* of a chain strands its descendants (they stay resident, wasting blocks until evicted in their turn), whatever the release order, if the root is not touched while the leaves are.

## Part 6 — The sweep (MEASURED)

Open-loop Poisson, 192-token prompts, 16 new tokens, a fraction $f$ of requests sharing a 160-token prefix; the cache off, on, on, off for each $f$. TTFT p50 in ms for the two runs of each condition:

```
  Qwen3-1.7B
   shared  cache   TTFT p50 (two runs)    mean  e2e p50 s   tok/s  token hit  prefill tokens
      0.0    off        [359.3, 387.5]   373.4       1.34    8.54       0.0%            5760
      0.0     on        [351.3, 381.8]   366.6       1.43    8.54       0.0%            5760
      0.5    off        [371.0, 365.3]   368.1       1.48    8.54       0.0%            5760
      0.5     on        [328.0, 319.7]   323.9       1.32    8.55      27.8%            4160
      0.9    off        [382.5, 396.2]   389.4       1.46    8.54       0.0%            5760
      0.9     on        [147.3, 281.2]   214.2       1.20    8.57      75.0%            1440
```

- **Qwen3.** At 0 shared (nothing can hit) the two conditions interleave: no cost, no gain. At 0.5 and 0.9 the cache-ON runs are below *both* OFF runs (means $0.88\times$ and $0.55\times$), but the two ON runs at 0.9 differ by
  $1.91\times$, so **no single ratio is trustworthy**; the direction is.
- **Ours has a built-in control that kills any latency claim.** At 0 shared nothing can hit, so cache on and off do *exactly the same work* ($11{,}520$ prefill tokens in all four runs), yet ON measures
  $201.2$ ms against OFF $251.6$ ms ($-20\%$): both ON runs below both OFF runs, from noise alone. At 0.9 shared the ON mean is $178.5$ against $245.2$ ms ($-27\%$), the same size as that phantom gain; at 0.5 an OFF run is below both
  ON runs. **No latency claim for our model.**
- **Throughput does not move** (the arrival rate sets it here). The saving is prefill *work*: $-39\%$ and $-76\%$ of prefill tokens on ours, $-28\%$ and $-75\%$ on Qwen3.

## Questions that might come to mind

**Why cache only full blocks?** A partial block is still being written, and a block shared between requests must never change. Full blocks are immutable by construction: nobody appends to one.

**When is copy-on-write needed, then?** When a table is *rolled back* into a registered or shared block (speculative decoding rejects tokens, task 14) and the next write would land inside it. `BlockTable.extend` copies the block first,
taking one extra block; the cached original is untouched (tests compare its keys and values with `torch.equal` before and after).

**Does a hit change the output?** No: under greedy decoding every request equals `generate()` alone with the cache on, with collisions forced, with tight pools and preemptions (tests/test_prefix_cache.py).

**Why can a preempted request recompute cheaply now?** Its own full blocks stayed resident when it was evicted, so on re-admission they are hits.

**What does the cache not do?** It does not match inside a block, does not share across different models or dtypes, and does not use token content beyond exact equality.

## Symbols

| Symbol | Meaning |
|---|---|
| $h$ | the hash function (Python's `hash` by default; injectable) |
| $\text{key}_i$ | the chained key of block $i$ |
| $k$, $m$ | tokens cached, tokens still to compute |
| $a$, $b$ | fixed cost per iteration, cost per token ([056](056-chunked-prefill.md)) |
| $n$, $s$, $f$ | requests, requests that share the prefix, the shared fraction |

## Sources

- Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs.* NeurIPS 2024. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) (RadixAttention: reusing the KV cache across calls).
- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) (block-level prefix sharing).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [056 Chunked prefill](056-chunked-prefill.md) · next: (none yet: journal entries 039+ have no math doc)

**This doc adds to the architecture:** chained block keys and why a block's key includes its parent, verified hits and forced collisions, what a hit saves (the cap, idle blocks a hit revives), the exact maximum a shared-prefix workload can save, and how release order decides what eviction strands. (Code: `qwenmoe/infer/prefix_cache.py, qwenmoe/infer/paged_cache.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Prefix cache: chained block keys, verified hits, LRU | [057 · Part 1 — A block's key includes its parent (HAND)](057-prefix-caching.md#part-1--a-blocks-key-includes-its-parent-hand) | [journal 057](../../../journey_of_a_model/inference-engineering/057-prefix-caching.md) | [`qwenmoe/infer/prefix_cache.py:49`](../../../qwenmoe/infer/prefix_cache.py#L49) |

**Verified by:** [`verify_057_prefix_caching.py`](verify_057_prefix_caching.py) (`uv run python docs/math/inference-engineering/verify_057_prefix_caching.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 054's block pool, 055's scheduler, 056's prefill-from-any-token and its cost model**; Part A is `SCALE_300M`, Part B is Qwen3-1.7B (052). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-057). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["057 · Prefix caching"]
    DESC["<b>What this doc adds:</b><br/>chained block keys and why a block's key includes its<br/>parent, verified hits and forced collisions, what a hit<br/>saves (the cap, idle blocks a hit revives), the exact<br/>maximum a shared-prefix workload can save, and how release<br/>order decides what eviction strands"]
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
    PREFIX["Prefix cache: chained block keys, verified hits, LRU"]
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
  PAGED -.->|shares full blocks| PREFIX
  CHUNK -.->|prefill starts at any token| PREFIX
  ENGINE -.->|admission looks up a prefix| PREFIX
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
  class BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK inference
  class PREFIX cur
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
| **▶** | [057 Prefix caching](057-prefix-caching.md) | [journal](../../../journey_of_a_model/inference-engineering/057-prefix-caching.md) | chained block keys and why a block's key includes its parent, verified hits and forced collisions, what a hit saves (the cap, idle blocks a hit revives), the exact maximum a shared-prefix workload can save, and how release order decides what eviction strands |

<!-- arch-evolution:end -->
