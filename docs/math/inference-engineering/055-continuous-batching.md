# 055 — Continuous batching: a timeline by hand, the scheduler's arithmetic, static waste, and what it bought

**Companion to** [journal 055](../../../journey_of_a_model/inference-engineering/055-continuous-batching-engine.md). Every number below is
reproduced by [`verify_055_continuous_batching.py`](verify_055_continuous_batching.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1–3) |
| **COMPUTED** | A deterministic run of the real `Engine` (stub runner), `Scheduler` and `generate_batch` (Parts 1–2) |
| **MEASURED** | 2026-11-25, one laptop (MPS, torch 2.13.0, fp32): the sweep ran on a *loaded* machine; Part 5 on a quiet one; Part 6 back to back. 55 measured requests per point; p50 and p95 are resolved at that size, p99 is not |

## Part 1 — Three requests, static against continuous (HAND, then the real code)

**Terms.** A *slot* is one token position pushed through the model. *Static batching*: take a set of requests, run them
together until the slowest is done, return every response at once. *Continuous batching*: form the batch again at **every
iteration**, so a finished request leaves and a waiting one joins without the rest draining. An *iteration* is one
scheduling round (one prefill forward for newcomers and one decode forward for everyone else).

Requests: A (4-token prompt, 6 new tokens), B (4, 2), C (4, 2) arriving at $t=1$. Two slots; one iteration = one unit of time;
iteration $k$ starts at $t=k-1$.

```mermaid
gantt
    title Slot use, iterations 1-8 (each cell one iteration)
    dateFormat X
    axisFormat %s
    section Continuous, slot 1
    A decodes (6 tokens)      :0, 6
    section Continuous, slot 2
    B (2 tokens)              :0, 2
    C (2 tokens)              :2, 4
    section Static, slot 1
    A (6 tokens)              :0, 6
    C (alone, 2 tokens)       :6, 8
    section Static, slot 2
    B (2 tokens)              :0, 2
    B's slot idle             :2, 6
```

**Continuous, by hand.** 1: A and B prefill. 2: both decode; B has 2 tokens, done; C has arrived but both slots are taken. 3: B's
slot is freed at the *start* of the iteration, so C prefills at once while A decodes. 4: A and C decode; C done. 5, 6: A alone; A done.
7: A retired.

```
  real engine: A tokens at t = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]; B at [0.0, 1.0]; C at [2.0, 3.0]
  C: arrives 1.0, first token 2.0 -> TTFT 1.0.   B: returns at t = 1.0
```

**Static, by hand.** The server takes $\{A,B\}$ at $t=0$ and runs until the slowest row is done: $\max(6,2)=6$ iterations, returning both
at $t=6$ (B waits 4 extra). C arrived at $t=1$ but the server is busy; its batch starts at $t=6$, so its first token is at
$t=6$: TTFT $=6-1=5$, against $1$ (5×). B comes back after $6$, against $1$.

**Slots.** Static batch 1 prefills $2\times4=8$ slots then runs 5 decode steps of 2 rows $=10$: $18$ computed. Real: A's 4 prompt + 5 fed, B's 4 + 1:
$14$. Batch 2 (C alone): $4+1=5$ computed, $5$ real. Totals $23$ computed, $19$ real, **4 wasted** $=0.1739$: B's slot, idle for decode steps 2–5.
The real `generate_batch` reports exactly these. The engine pushed $19$ slots through the model, all real.

## Part 2 — Admission and preemption (HAND, then the real scheduler)

`Scheduler.schedule(now)` does four things in order ([scheduler.py:117](../../../qwenmoe/infer/scheduler.py#L117)): (0–1) abort timed-out
requests and retire finished or aborted ones, freeing their blocks; (2) give every running request the slot for the token it feeds,
**preempting** when the pool is empty; (3) admit waiting requests in order while `max_num_seqs`, `max_num_batched_tokens` and the pool
allow (strict FCFS: the first that does not fit stops the scan; none is admitted in an iteration that evicted someone); (4) return the plan.

**Preemption by recompute.** The victim is the *worst* request not yet served this iteration (highest priority number, then latest
arrival). Its blocks are freed and its progress forgotten; it returns to `waiting` **keeping its original arrival time**, so being
evicted does not send it to the back. When re-admitted it prefills its prompt *and the tokens it had already generated* in one go.

**Worked example.** 4 blocks of 4 tokens ($16$ slots = one full sequence). Requests 0 (arrives 0) and 1 (arrives 1), each a 7-token prompt, 8 new tokens.
Admission: $\lceil7/4\rceil=2$ blocks each, $2+2=4$: the pool is full. Decode feeds slot 7 then slot 8: length $7\to8$ stays in the second block; length 8 needs a
**third** block ($8\bmod4=0$). At iteration 3 both need one and none is free; request 0 is served first, so the worst unserved request, 1, is evicted;
that frees 2 blocks, request 0 takes one.

```
  iter  prefill   decode  evicted  blocks used
     1   [0, 1]       []       []            4
     2       []   [0, 1]       []            4
     3       []      [0]      [1]            3
     ...
    13       []      [1]       []            4
    15       []       []       []            0
  it had generated 2 tokens; its cache held 7 prompt + 1 fed = 8 tokens (the 2nd generated token was never fed back)
  on re-admission it prefills prompt + generated = 9 tokens in one iteration, one more than the 8 it lost: it also samples the next token
  real scheduler: re-admitted at iteration 9 with prefill_tokens 9; r1.n_recomputed_tokens = 9
```

**Why the constructor refuses some settings.** Whole-prompt prefill has no chunking, so a preempted request must fit one iteration's token budget when
re-admitted: `max_num_batched_tokens ≥ max_seq_len`. And one full-length sequence must fit the pool alone, so the best-priority request can always make
progress by evicting everyone else. Without both, a request could wait forever.

## Part 3 — How many slots does a static batch waste? (HAND)

A batch of $n$ rows computes $n\,(W+T-1)$ slots ($W$ the longest prompt, $T$ the longest output) and $n\,(\ell+o-1)$ of them are real, row by row
($\ell$ prompt, $o$ output). So the expected waste fraction is

$$1-\frac{\mu_p+\mu_o-1}{E[W_n]+E[T_n]-1},\qquad E[\max_n]=H-\sum_{m=L}^{H-1}\Bigl(\tfrac{m-L+1}{H-L+1}\Bigr)^{n}$$

(the expected-maximum formula of [doc 053](053-batched-generation.md), Part 2). The mixed workload has prompts uniform on $32..96$ ($\mu_p=64$) and outputs uniform on
$8..48$ ($\mu_o=28$). One row ($n=1$) wastes exactly $0$. Against the static server's measured waste, using its *mean* batch size:

```
   rate  mean batch  predicted waste  measured waste   (MEASURED, static server)
    0.5        1.11           0.0181          0.0405
    1.0        1.30           0.0495          0.0996
    2.0        2.86           0.2165          0.2281
    4.0        7.50           0.3078          0.3086
```

It rises with load as the formula says and lands within $1.2$ points at 2 and 4 req/s. At 0.5 and 1.0 req/s it is $2$–$5$ points **low**; there nearly every
batch has one row and a handful of two-row batches decide the figure. I did not investigate that gap further. Constant lengths (the task-3 workload) have
$E[\max]=\text{mean}$, so the formula gives $0$, and the measured waste is $0.0$ at every rate.

## Part 4 — Three servers on one workload (MEASURED)

The same Poisson workload (same seed, so the same requests at the same instants) against: **baseline** (`generate()`, one at a time), **static** (up to 16 requests per
batch, returned together) and the **engine**. Our model, task-3 workload (64-token prompts, 48 new tokens), 60 requests per point of which 5 warm up:

```
   rate system      tok/s  = offered x out  ttft p50  ttft p95  tpot p50  e2e p50  e2e p95  good
    0.3 baseline     14.1              98%     1.052     5.386    0.0363     3.44     7.68  0.58
    0.3 static       14.5             101%     0.266     1.485    0.0305     1.79     2.93  1.00
    0.3 engine       14.5             101%     0.196     0.267    0.0460     2.39     2.95  1.00
    1.2 baseline     36.0              63%    13.915    24.752    0.0254    15.32    25.93  0.00
    1.2 static       54.9              96%     0.908     1.616    0.0329     2.45     3.26  1.00
    1.2 engine       56.2              98%     0.085     0.207    0.0411     2.06     2.77  1.00
    2.4 baseline     35.9              31%    26.517    46.962    0.0253    27.70    48.16  0.00
    2.4 static      101.6              89%     1.260     2.161    0.0453     3.29     4.27  0.89
    2.4 engine      106.2              92%     0.097     0.165    0.0593     2.86     3.52  1.00
```

(0.6 req/s is in the script's output.) *good* is the share of requests with TTFT ≤ 2.0 s and TPOT ≤ 0.12 s. Two conservation checks:
output tokens/s cannot exceed offered requests/s $\times48$ (the column shows how much of it each server delivers); and the baseline saturates at $36.0$ and $35.9$ tok/s
$=0.75$ requests/s, which is $1/\text{service time}$ for a server that does one thing at a time. The engine at 2.4 req/s delivers $2.21$ requests/s, **2.9×** that, and is itself at $92\%$ of the offered rate.

**What the engine buys, and what it costs.**
- **First token:** TTFT p50 falls from $0.266$ to $0.196$ s at 0.3/s and from $1.260$ to $0.097$ s at 2.4/s: $1.4\times$ to $13\times$. It is about one prefill
  (a 64-token prompt alone took $0.0975$ s in journal 053) plus up to one iteration of waiting, and stays between $0.085$ and $0.196$ s across all 10 engine points.
- **Later tokens:** TPOT p50 *rises* ($30.5\to46.0$ ms at 0.3/s; $45.3\to59.3$ ms at 2.4/s). A newcomer joins immediately and then shares every decode step with the others.
  The engine moves delay from the first token to the later ones.
- **End to end:** a win under load ($3.29\to2.86$ s p50 at 2.4/s) and a **loss at light load** ($1.79\to2.39$ s at 0.3/s).
- **At saturation** (mixed workload, 4 req/s): tokens/s baseline $32.5$, static $91.8$, engine $101.8$ ($+11\%$ over static); TTFT p95 $2.76\to0.83$ s, but **end-to-end p95 $5.00\to5.84$ s,
  the engine is not better there**; good fraction $0.46\to0.53$.

**Part B, Qwen3-1.7B** (dense; 512-token context cap, at most 8 sequences, 30 requests per point):

```
   rate system      tok/s  = offered x out  ttft p50  ttft p95  tpot p50  e2e p50  e2e p95  good
    0.3 engine       14.7             101%     0.130     0.268    0.0550     2.76     3.16  1.00
    0.8 baseline     22.5              58%    15.296    22.308    0.0391    17.14    24.14  0.00
    0.8 static       36.2              93%     0.872     2.128    0.0445     2.81     4.29  0.92
    0.8 engine       37.3              96%     0.107     0.152    0.0617     3.06     3.89  1.00
```

The same shape with slower tokens: TTFT 8× lower than static at 0.8/s, TPOT higher ($44.5\to61.7$ ms), end-to-end p50 slightly worse ($2.81\to3.06$ s), p95 better ($4.29\to3.89$ s).

## Part 5 — The engine alone, and against concurrency (MEASURED, quiet machine)

One request, nobody else (median of 7, the three paths alternated in one process):

```
  generate() 25.34 ms/token   generate_batch B=1 27.53   engine 27.19
  generate_batch over generate(): +8.6%;  engine over generate(): +7.3%;  engine over generate_batch: -1.2%
```

So alone the engine costs what task 8's general path costs; the paged cache and the scheduler add nothing this method can resolve. In a closed loop ($c$ clients each keep one request outstanding):

```
    c  TPOT ms   tok/s  running  running/TPOT  speedup  efficiency
    1    27.48    35.3     1.00          36.4     1.00        100%
    2    30.81    62.3     1.99          64.6     1.76         88%
    4    38.91    98.8     3.98         102.3     2.80         70%
    8    48.72   157.3     7.97         163.6     4.46         56%
   16    51.67   291.6    15.93         308.3     8.26         52%
```

For a closed loop, tokens/s $=\dfrac{\text{requests decoding}}{\text{seconds per token}}$ is an identity, and the table obeys it within 8% (the gap is the iterations spent on prefills). Sixteen clients give $8.3\times$ the
throughput of one while each token takes $1.9\times$ as long. **This is why the loaded sweep's engine TPOT (46 ms at 0.3/s) looks bad against the baseline's 36 ms:** that machine ran every path ~40% slower than this one
(the baseline's own TPOT was 36 ms against 25 ms here), and the engine was running 1.3 requests at a time.

## Part 6 — What does preemption cost? (MEASURED, back to back)

Mixed workload, 4 req/s, engine only. Two controls hold concurrency down with an *ample* pool and `max_num_seqs` 6 and 4, so no preemption happens:

```
  run                                  tok/s  ttft p50  mean running  preempts  recomputed  extra prefill
  ample pool (256 blocks), 16 seqs     104.2      0.16          8.68         0           0           0.0%
  tight, 40 blocks                      82.6      3.19          6.48        13         793          21.9%
  tight, 24 blocks                      68.1      5.32          3.95        15        1038          28.7%
  control: ample pool, max 6 seqs       75.1      4.67          5.54         0           0           0.0%
  control: ample pool, max 4 seqs       69.4      5.41          3.88         0           0           0.0%
```

Throughput follows the mean concurrency the run achieved, not the pool as such. Interpolating the no-preemption runs at each tight run's own mean concurrency:

```
    tight, 40 blocks     measured  82.58 vs interpolated no-preemption  83.82: -1.5%   (793 tokens recomputed = 22% extra prefill)
    tight, 24 blocks     measured  68.13 vs interpolated no-preemption  69.62: -2.1%   (1038 tokens recomputed = 29% extra prefill)
```

Preemption by recompute costs about $1$–$2\%$ of throughput here even though it re-prefills $22$–$29\%$ more tokens. **That is smaller than the session-to-session variation of the same configurations**
(the earlier sweep session differed from this one by $6\%$ for 40 blocks and $10\%$ for 24), so it is **not resolved**. What is resolved: a small pool costs throughput through lost concurrency
($104\to68$ tok/s, $-35\%$, at 24 blocks), and TTFT p50 goes from $0.16$ to $5.3$ s as requests queue for memory.

## Questions that might come to mind

**Why do the continuous engine's per-token times get worse?** Because it admits newcomers immediately and then shares each decode step among more requests (Part 5: $27.5\to51.7$ ms from 1 to 16 clients).
Static batching makes those newcomers wait instead; the delay shows up as TTFT. A mixed iteration also runs two forwards (prefill then decode), so a newcomer's prefill briefly stalls the others; chunked prefill (task 11, [056](056-chunked-prefill.md)) is the fix for that, on a model where it pays.

**Why does preemption recompute the generated tokens too?** Their keys and values were in the blocks that were freed. Recomputing the prompt alone would leave the cache without them, and the next token would be wrong.

**Is the engine's output the same as `generate()`'s?** Under greedy decoding, yes, for every positional scheme, with ample and with tight pools (tests/test_engine.py). A sampled request draws from the global random generator,
so it is valid but not reproducible; per-request seeds are task 13.

**Why is `max_num_batched_tokens ≥ max_seq_len` required?** See Part 2: a preempted request recomputes everything in one iteration.

## Symbols

| Symbol | Meaning |
|---|---|
| $n$ | rows in a static batch |
| $W$, $T$ | longest prompt, longest output in a batch |
| $\ell$, $o$ | one row's prompt and output length |
| $\mu_p$, $\mu_o$ | mean prompt and output length |
| $L$, $H$ | low and high ends of a uniform integer range |
| $c$ | closed-loop clients |

## Sources

- Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.
  [usenix.org](https://www.usenix.org/conference/osdi22/presentation/yu) (iteration-level scheduling: the engine's central idea).
- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
  [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) (block-based admission, preemption by recompute).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model
  [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [054 The paged KV cache](054-paged-kv-cache.md) · next: [056 Chunked prefill](056-chunked-prefill.md) →

**This doc adds to the architecture:** a three-request timeline under static and continuous batching, admission and preemption arithmetic, the expected slot waste of a static batch, and what the engine bought against both baselines. (Code: `qwenmoe/infer/scheduler.py, qwenmoe/infer/engine.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Continuous-batching engine: scheduler, preemption | [055 · Part 2 — Admission and preemption (HAND, then the...](055-continuous-batching.md#part-2--admission-and-preemption-hand-then-the-real-scheduler) | [journal 055](../../../journey_of_a_model/inference-engineering/055-continuous-batching-engine.md) | [`qwenmoe/infer/engine.py:106`](../../../qwenmoe/infer/engine.py#L106) |

**Verified by:** [`verify_055_continuous_batching.py`](verify_055_continuous_batching.py) (`uv run python docs/math/inference-engineering/verify_055_continuous_batching.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 053's slot accounting and expected-maximum formula and 054's block pool**; Part A is `SCALE_300M`, Part B is Qwen3-1.7B (052). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-057). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["055 · Continuous batching"]
    DESC["<b>What this doc adds:</b><br/>a three-request timeline under static and continuous<br/>batching, admission and preemption arithmetic, the<br/>expected slot waste of a static batch, and what the engine<br/>bought against both baselines"]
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
  class BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED inference
  class ENGINE cur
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
| **▶** | [055 Continuous batching](055-continuous-batching.md) | [journal](../../../journey_of_a_model/inference-engineering/055-continuous-batching-engine.md) | a three-request timeline under static and continuous batching, admission and preemption arithmetic, the expected slot waste of a static batch, and what the engine bought against both baselines |

<!-- arch-evolution:end -->
