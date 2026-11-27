# 063 — The serving surface: what a histogram stores, what a grid can and cannot say, what an event costs on the wire, and how long a queued request waits

**Companion to** [journal 063](../../../journey_of_a_model/inference-engineering/063-the-serving-surface.md). Every number below is
reproduced by [`verify_063_serving.py`](verify_063_serving.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1–5) |
| **COMPUTED** | A deterministic run of the real `metrics.Registry`, `parse_text`, `quantile_from_buckets` and the grid constants |
| **MEASURED** | A real `InferenceServer` in the verify script's own process, a tiny model, sockets on 127.0.0.1, with a sleep inside the runner so that there is something to predict. Wall-clock on one laptop: every timing carries a tolerance and says so (Parts 4–6). Throughput of the 300M model through HTTP is in the journal, not here |

## Part 1 — A histogram stores counts per bucket; a quantile is read back by interpolation (HAND, then COMPUTED)

**What is stored.** Fix a list of edges $e_1<e_2<\dots<e_m$ (seconds). For each edge the histogram keeps one counter, *the number of observations $\le e_i$* ("`le`" is less-than-or-equal), and one more counter for $+\infty$ that equals the total, plus the sum of all observed values. The counts are **cumulative**, so they never decrease as $i$ grows, and the $+\infty$ count equals `_count`.

**Eight time-to-first-token observations**, in seconds, on the grid $0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30$:

$$0.03,\ 0.08,\ 0.12,\ 0.20,\ 0.40,\ 0.90,\ 1.50,\ 3.00.$$

By hand, how many are $\le$ each edge: nothing is $\le 0.025$; $0.03$ is $\le 0.05$ (1); $0.08$ joins at $0.1$ (2); $0.12$ and $0.20$ at $0.25$ (4); $0.40$ at $0.5$ (5); $0.90$ at $1$ (6); $1.50$ at $2.5$ (7); $3.00$ at $5$ (8), and nothing more after that. So

| edge | 0.005 | 0.01 | 0.025 | 0.05 | 0.1 | 0.25 | 0.5 | 1 | 2.5 | 5 | 10 | 30 | $+\infty$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cumulative count | 0 | 0 | 0 | 1 | 2 | 4 | 5 | 6 | 7 | 8 | 8 | 8 | 8 |

and the sum is $0.03+0.08+0.12+0.20+0.40+0.90+1.50+3.00=6.23$. (COMPUTED, `Registry.render` read back with `parse_text`: the same twelve counts, `+Inf` 8, sum 6.23.)

**Reading a quantile.** The $q$-quantile has *rank* $r=q\cdot n$ (here $n=8$). Find the first bucket whose cumulative count reaches $r$; call its edges $(a,b]$ and the cumulative counts at $a$ and $b$ $c_a$ and $c_b$. The estimate assumes the observations inside the bucket are evenly spread and interpolates:

$$\hat x_q = a + (b-a)\,\frac{r-c_a}{c_b-c_a}.$$

This is what PromQL's `histogram_quantile` does. If the rank falls beyond the last finite edge the estimate can only say "at least the last edge", and returns it (a **saturation**).

*Median.* $r=4$. The first count $\ge4$ is at $0.25$ ($c_b=4$); before it, at $0.1$, the count is $2$. So $\hat x_{0.5}=0.1+0.15\cdot\frac{4-2}{4-2}=0.25$. The exact median is the mean of the 4th and 5th values, $(0.20+0.40)/2=0.30$. The estimate is $0.05$ low.

*90th percentile.* $r=7.2$. Count 7 at $2.5$, count 8 at $5$: $\hat x_{0.9}=2.5+2.5\cdot\frac{7.2-7}{8-7}=3.0$. (COMPUTED: `quantile_from_buckets` gives $0.25$ and $3.0$.)

**The error is bounded by the bucket.** The true quantile is inside $(a,b]$ and so is the estimate, so $|\hat x_q-x_q|\le b-a$, and in ratio terms $\hat x_q/x_q$ and $x_q/\hat x_q$ are both $\le b/a$. Here $0.05\le0.15$ and $0\le2.5$. ✓

## Part 2 — How wrong can a grid be? (COMPUTED from the constants)

The worst relative error of any quantile read from a grid is its **widest ratio between neighbouring edges** (the first bucket $(0,e_1]$ has no lower edge, so it is bounded only by $e_1$ itself, absolutely). The script scans the real constants:

| grid | edges | widest interior ratio | between |
|---|---|---|---|
| `TTFT_BUCKETS` | 12, 0.005 to 30 s | **3.00** | 10 s and 30 s |
| `TPOT_BUCKETS` | 10, 0.001 to 1 s | **2.50** | 0.1 s and 0.25 s |
| `E2E_BUCKETS` | 13, 0.01 to 120 s | **3.00** | 10 s and 30 s |

My first end-to-end grid went $0.01, 0.05$, a ratio of $5$; this scan is what showed it, and $0.025$ was added. Without it the worst ratio would still be $5$ (the script asserts that arithmetic, so the reason for the extra edge is checkable). A grid is a decision about what can be measured: a p99 that lives between 10 s and 30 s can only be placed to within a factor of 3, and if that matters, an edge at the SLO threshold is the fix.

## Part 3 — Histograms add across replicas; percentiles do not (HAND, then COMPUTED)

Two replicas. The fast one served 100 requests: 90 at $0.04$ s and 10 at $0.4$ s. The slow one served 10: 5 at $0.4$ s and 5 at $3$ s. A dashboard wants the fleet's p95 over all 110.

A histogram is a vector of counts, so the fleet's histogram is the **element-wise sum** of the replicas' (the script asserts this equals the histogram of the union, exactly). Each replica's own p95 read from its buckets is $0.375$ s and $4.750$ s. Their mean is $\mathbf{2.562}$ s: it describes no request that happened. The p95 read from the *summed* histogram is $\mathbf{0.492}$ s; the exact p95 of all 110 requests is $\mathbf{0.4}$ s (the 105th smallest of 110: 90 values at 0.04 then 15 at 0.4 and 5 at 3, so the 105th is a 0.4). The summed histogram is off by $0.092$ s (inside the $0.25$–$0.5$ bucket); the average of percentiles is off by $2.16$ s. This is why the server exports buckets and not a precomputed percentile.

## Part 4 — What one SSE event costs on the wire (HAND, then MEASURED from a real stream)

A Server-Sent Events stream is `Content-Type: text/event-stream` and a body of events, each a line `data: <payload>` followed by a blank line (`\n\n`), the format the browser `EventSource` reads. Our payload is the OpenAI-style JSON chunk:

```
data: {"id": "cmpl-1", "object": "text_completion", "created": 1700000000, "model": "verify", "choices": [{"index": 0, "text": "e", "finish_reason": null}]}\n\n
```

By hand: `data: ` is 6 bytes, the closing blank line is 2, and the JSON is a fixed envelope plus the text. The script measures the envelope with an empty text (149 bytes for `cmpl-1` and `model: verify`), so **one event with one character of text is $6+149+1+2=158$ bytes**: 157 bytes of framing for 1 byte of content. A 12-token stream measured **1,914 bytes** on the wire, including the final `data: [DONE]` line, for 12 events. (MEASURED, asserted equal to the sum of its events.) Framing is about $157\times$ the content at one character per token; with a real tokenizer a token is typically a few characters, so it is on the order of tens of times, not a rounding error. It is also not a bottleneck: 158 bytes at 30 tokens per second is under 5 kB/s per stream. What it costs is one `send` and one client wake-up per token (`TCP_NODELAY` is set so each event leaves at once), which is what the journal's benchmark measures.

## Part 5 — A queued request's wait, predicted by counting iterations (HAND, then MEASURED)

One slot (`max_num_seqs=1`). Request A needs $n_A$ tokens: one prefill iteration (it makes token 1) and $n_A-1$ decode iterations, $n_A$ iterations in all. Request B arrives when A has completed $j$ iterations ($j$ may be fractional: B can arrive mid-iteration). A finishes at the end of iteration $n_A$; the next iteration retires A, admits B and runs B's prefill, which makes B's first token at the end of iteration $n_A+1$. So, with every iteration taking $\tau$ seconds,

$$\text{TTFT}_B=(n_A+1-j)\,\tau .$$

(This is what the course calculator `queuedTtft` computes, and a test replays it against the real engine with a stub runner and a clock that advances $\tau$ inside every forward.)

**Measured.** $n_A=10$; a 40 ms sleep in the runner; $j$ is read from the server (A makes one token per iteration, so `generated_tokens_total` at the instant B is sent is $j$): $j=2$. The first version of this check predicted with the sleep alone, $\tau=d=0.04$: 0.360 s against 0.452–0.459 s measured, **27% low in all three runs**. Systematic, so not noise: an iteration is the sleep *plus* the forward, the scheduling and the queue hand-offs. $\tau$ is therefore taken from A's own stream (time between its first and last token, divided by $n_A-1$): $0.0502$, $0.0549$, $0.0543$ s in three runs, about 10–15 ms above the sleep. Then:

| run | $\tau$ (s) | predicted (s) | measured (s) | |
|---|---|---|---|---|
| 1 | 0.0502 | 0.452 | 0.433 | −4% |
| 2 | 0.0549 | 0.494 | 0.479 | −3% |
| 3 | 0.0543 | 0.489 | 0.476 | −3% |

The script asserts within 20%. The remaining 3–4% is on the safe side of a prediction that counts whole iterations while B's request really arrives part-way through one.

*Why this matters for the queue bound.* A request that is admitted to a full engine waits about (iterations of the requests ahead) $\times\,\tau$. With `max_queue` $=Q$ waiting and $S$ slots, the last request admitted waits for roughly $\lceil Q/S\rceil$ service times. A bound that makes that wait longer than a client will stay connected (`request_timeout_s`) turns admitted requests into timeouts; `429` refuses them at once instead. That is arithmetic here, not a measurement of the 300M model.

## Part 6 — Little's law over a closed loop (MEASURED, with a tolerance)

$C=4$ client threads each send a request, wait for its answer and send the next immediately, 6 each, 8 tokens per request, 10 ms of sleep per iteration. At every instant (but for microseconds) exactly $C$ requests are in the system, so $L=C=4$. **Little's law** (Little, 1961) says $L=\lambda W$ for any stable system: arrival rate times mean time in the system. The server measures both without help: $\lambda$ is `requests_total{outcome="completed"}` over the window, $W$ is the end-to-end histogram's `_sum / _count`.

Measured: 24 requests in 1.14 s, $\lambda=21.07$/s, $W=0.170$ s, $\lambda W=\mathbf{3.58}$ against 4 clients: 10% under. The shortfall is expected, not a failure of the law: $W$ is measured from the request's arrival *inside the engine* to its last token, so it leaves out the client's TCP connect, the HTTP parse and the response write. I believe that accounts for it; I did not time those pieces separately. The script asserts within 35%.

## Sources

- Prometheus, [*Histograms and summaries*](https://prometheus.io/docs/practices/histograms/): cumulative `le` buckets, `histogram_quantile`, and why classic histograms aggregate across instances where quantiles do not.
- WHATWG HTML Living Standard, [*Server-sent events*](https://html.spec.whatwg.org/multipage/server-sent-events.html): the `text/event-stream` format.
- RFC 6585 §4 (`429 Too Many Requests`) and RFC 9110 §10.2.3 (`Retry-After`, on `429` and `503`); a readable summary: MDN, [`Retry-After`](https://developer.mozilla.org/docs/Web/HTTP/Headers/Retry-After).
- J. D. C. Little, *A Proof for the Queuing Formula: L = λW*, Operations Research 9(3), 1961.

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [062 MoE at inference](062-moe-inference.md) · next: (none yet: journal entries 039+ have no math doc)

**This doc adds to the architecture:** what a histogram stores and how a quantile is read back from it (eight observations by hand), the worst-case error of a bucket grid, why histograms add across replicas and percentiles do not, the bytes one SSE event costs on the wire, a queued request's wait from counting iterations (predicted, then measured), and Little's law over a closed loop. (Code: `qwenmoe/infer/metrics.py, qwenmoe/infer/server.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Serving surface: HTTP + SSE, one engine thread, metrics, readiness, drain | [063 · Part 1 — A histogram stores counts per bucket; a ...](063-serving-surface.md#part-1--a-histogram-stores-counts-per-bucket-a-quantile-is-read-back-by-interpolation-hand-then-computed) | [journal 063](../../../journey_of_a_model/inference-engineering/063-the-serving-surface.md) | [`qwenmoe/infer/server.py:126`](../../../qwenmoe/infer/server.py#L126) |

**Verified by:** [`verify_063_serving.py`](verify_063_serving.py) (`uv run python docs/math/inference-engineering/verify_063_serving.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 048's percentiles and queue arithmetic and 058's streams**; a tiny model with a sleep in the runner, so the arithmetic has something to predict (the 300M numbers are in the journal). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-063). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["063 · The serving surface"]
    DESC["<b>What this doc adds:</b><br/>what a histogram stores and how a quantile is read back<br/>from it (eight observations by hand), the worst-case error<br/>of a bucket grid, why histograms add across replicas and<br/>percentiles do not, the bytes one SSE event costs on the<br/>wire, a queued request's wait from counting iterations<br/>(predicted, then measured), and Little's law over a closed<br/>loop"]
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
  class SAMPLER,ROOF hardware
  class STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX,SPEC,QUANT,MOEINF inference
  class SERVE cur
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
| **▶** | [063 The serving surface](063-serving-surface.md) | [journal](../../../journey_of_a_model/inference-engineering/063-the-serving-surface.md) | what a histogram stores and how a quantile is read back from it (eight observations by hand), the worst-case error of a bucket grid, why histograms add across replicas and percentiles do not, the bytes one SSE event costs on the wire, a queued request's wait from counting iterations (predicted, then measured), and Little's law over a closed loop |

<!-- arch-evolution:end -->
