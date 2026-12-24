# 064 — Capacity planning, overload and faults: the sustainable rate, replicas for N users, a bounded queue, and a prediction that was wrong

**Companion to** [journal 064](../../../journey_of_a_model/inference-engineering/064-capacity-overload-and-faults.md). Every number below is
reproduced by [`verify_064_capacity.py`](verify_064_capacity.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real [`capacity.py`](../../../qwenmoe/infer/capacity.py) (Parts 1–3) |
| **MEASURED** | A number copied out of `runs/infer_bench/capacity/*.json` (git-ignored, so the verify script pins it, labelled). One laptop (Apple MPS, a *loaded* one: other users were logged in), our 300M MoE, open-loop Poisson arrivals over HTTP, 110 requests behind each p99. Nothing derived from it re-measures it |
| **COMPUTED** | Run live in the verify script, on a tiny model with a sleep in the runner, or on a raw socket pair (Parts 5–6). State is read from the block pool, not from a response |

## Part 1 — The sustainable rate of one replica (HAND, then COMPUTED)

**What is measured.** For each offered request rate $\lambda$ (requests per second, a Poisson process whose instants do not depend on earlier answers), the p99 time to first token and p99 time per output token over HTTP, and the mean end-to-end time $W$. Six points, 64-token prompts, 48 output tokens:

| offered $\lambda$ (req/s) | p99 TTFT (s) | p99 TPOT (s) | mean $W$ (s) | goodput (req/s) |
|---|---|---|---|---|
| 0.623 | 0.423 | 0.0867 | 2.505 | 0.61 |
| 1.246 | 0.538 | 0.0893 | 3.062 | 1.21 |
| 2.492 | 2.723 | 0.1273 | 5.762 | 2.34 |
| 3.740 | 4.965 | 0.1200 | 7.212 | 3.03 |
| 4.980 | 9.820 | 0.1043 | 9.698 | 3.27 |
| 6.230 | 15.895 | 0.1190 | 13.742 | 3.09 |

(The first sweep's 1.25 req/s point is not here: it overlapped with other commands I was running on the same laptop and read p99 TPOT 0.135 against the clean 0.089. It is kept in `sweep.json` and excluded from `curve.json`, with the reason written in the file.)

**The SLO** is the one of the earlier engine curves (task 10): p99 TTFT $\le 2.0$ s **and** p99 TPOT $\le 0.12$ s. It is a stated policy, not something the data chose; I did not move it after seeing the numbers.

**The rule.** Walk up from the lowest rate. A point is *inside* if both p99s are within their bounds (bounds inclusive) and it rejected nothing. The sustainable rate is the last point of the **unbroken** run from the bottom; the first point outside ends the search, **even if a later point is inside again**, because a latency curve that comes back is a measurement problem, not a better server. By hand:

- 0.623: $0.423\le2.0$ and $0.0867\le0.12$ — inside.
- 1.246: $0.538\le2.0$ and $0.0893\le0.12$ — inside.
- 2.492: $2.723>2.0$ (and $0.1273>0.12$) — **outside**. Stop. The row at 4.980 has p99 TPOT 0.1043, fine on its own, and is never consulted.

So the sustainable rate is $\mu_{\text{sus}} = 1.246$ req/s and the SLO is known to be broken at $2.492$. **The knee is somewhere in $(1.246, 2.492]$ and is not interpolated**: a straight line between two p99s on either side of a knee is made-up data, and this is where the curve bends hardest. The code returns the lower end and the upper bound, and says which.

Two other outcomes exist and are tested: if even the lowest point is outside, the plan **refuses** (Part 3); if every point is inside, the rate is reported as *at least* the last point, with a warning that the knee was not reached.

**Throughput saturates.** The goodput column tracks the offered rate at first (0.61 of 0.623) and then flattens at 3.0–3.3 req/s; offered rates of 3.7, 5.0 and 6.2 all deliver about the same. That plateau is the replica's capacity at this mix; the queue grows without bound beyond it (Part 4).

## Part 2 — Replicas for $N$ users (HAND, then COMPUTED)

**From users to a request rate.** $N$ users each cycle: think for $Z$ seconds, send a request, wait $R$ seconds for the answer. One cycle is $Z+R$ long and contains one request, so the fleet's arrival rate is

$$\lambda = \frac{N}{Z + R}.$$

This is Little's law $L=\lambda W$ applied to the cycle (the $N$ users are the things in the system, a cycle is $Z+R$). $R$ is the *response time at the operating point*, so it is a measured input: 3.062 s, the mean end-to-end time at the 1.246 req/s row. $Z=20$ s is a **stated** input; nothing here measured how people behave.

For $N=3000$: $\lambda = 3000/(20+3.062) = 130.08$ req/s.

**From a rate to replicas.** Run each replica at a fraction $u$ of its sustainable rate (here $u=0.7$), because a queue grows fast near the knee and the curve has no points between the ones measured:

$$\text{per replica} = u\,\mu_{\text{sus}} = 0.7\times1.246 = 0.8722,\qquad n = \left\lceil \frac{\lambda}{u\,\mu_{\text{sus}}}\right\rceil + s = \lceil 149.1\rceil + 1 = 151,$$

with $s=1$ spare so that losing or draining one replica does not break the SLO. **This is an estimate: 151 replicas of a laptop-MPS 300M model for 3,000 users with 20 s think time.** It is not a statement about any GPU; replace the curve and the count changes with it.

**What is in flight.** Little's law again: each replica holds $L=0.8722\times3.062=2.67$ requests on average, comfortably inside the 16-slot batch the curve was measured with (the plan warns if it is not). The same law applied to the curve's own points shows the knee as a *count*: $\lambda W$ is 1.5, 3.7, 13.5, 21.9, 31.7, 42.5 requests in the system at the six rows. At the knee it is close to the 16 slots; beyond it the extra requests are queueing.

**Sensitivity.** With $u=1.0$ and no spare, $\lceil130.08/1.246\rceil = 105$: the headroom policy is worth 46 replicas, and it is a policy, not physics.

## Part 3 — The refusals (HAND)

A planner that always returns a number is the one that gets a fleet sized wrong. `plan` refuses (raises `ExtrapolationError`) when:

1. **No measured point is inside the SLO.** With a p99 TTFT bound of 0.1 s the lowest point (0.423 s at 0.623 req/s) is already outside; any rate it printed would be an extrapolation downward.
2. **The mix differs.** A curve measured on 48 output tokens says nothing about 96. Unless `allow_rescale=True`, it refuses. With it, the rate is converted by the ratio of output tokens per request: $1.246\times48/96=0.623$ req/s per replica, and the plan prints `RESCALED` in its assumptions: *cost per request is proportional to its output tokens; prefill and the changed TTFT are ignored; the latency bounds were not re-measured*.
3. **(Warning, not refusal)** a p99 standing on fewer than 100 requests is flagged as a maximum, as in the benchmark harness.

The label is always `estimated` unless the caller supplies a `validated_rps` from a load test of the whole fleet at that scale. One laptop cannot provide that, so no plan here is validated.

## Part 4 — A bounded queue: what it did, and a prediction that was wrong (MEASURED, COMPUTED check)

**The experiment.** The same server (16 slots, 256 blocks) and the same open-loop Poisson load of 5.19 req/s, past the roughly 3.2 req/s it can serve; only `--max-queue` changes. 110 requests each.

| `max_queue` | admitted | 429 | shed | p99 TTFT (s) | p50 TTFT (s) | goodput (req/s) |
|---|---|---|---|---|---|---|
| 1000 | 110 | 0 | 0% | **15.945** | 11.035 | 2.80 |
| 8 | 83 | 27 | 24.5% | 3.058 | 1.109 | 3.28 |
| 4 | 79 | 31 | 28.2% | 2.519 | 0.345 | 3.15 |
| 2 | 76 | 34 | 30.9% | 2.148 | 0.247 | 3.14 |

**What the bound did.** Without it the queue reached 53 and admitted requests waited 11 s at the median; with it, the queue never passed its bound (sampled by the load test), every shed request was answered `429` with `Retry-After: 1` (asserted in `tests/test_faults.py`), and goodput did **not** fall (3.28 against 2.80): shedding did not cost useful work, it removed requests that would have waited so long they were useless. p99 TTFT fell monotonically with the bound, a factor of 5 from 1000 to 8.

**The prediction, and its failure.** A request admitted behind $Q$ others waits for $Q$ to be served at the service rate $\mu$, so I predicted $p_{99}\approx a+Q/\mu$. Fitting on the $Q=8$ run, $\mu=3.282$ and $a=3.058-8/3.282=0.620$ s, so:

$$Q=4:\ 0.620+4/3.282=1.84\text{ s},\qquad Q=2:\ 0.620+2/3.282=1.23\text{ s}.$$

Measured: **2.52 s (+37%)** and **2.15 s (+75%)**. The model is wrong, and wrong in the direction that matters: it said a queue of 4 would be inside the 2 s SLO and it was not. **No queue bound brought the tail inside the SLO at this load**; the floor is near 2 s however short the queue. So requirement 13.2's "admitted latency within SLO" is **not met** at 5.19 req/s with this server, only *much better than without a bound*.

**A hypothesis tested and not supported.** I guessed the floor was one long iteration: when several slots free at once, a burst of 64-token prefills runs in a single forward pass. Chunked prefill (256-token chunks) caps iteration length, so it should lower the tail. Measured at $Q=4$: p99 TTFT 2.543 s against 2.519 s unchunked: no change. **The cause of the floor is not isolated.** Candidates I did not test: handler-thread scheduling in a process with 16+ busy threads; the HTTP accept path; the wall-clock noise of a loaded laptop.

**The shed share.** In steady state the share that must be refused is $1-\mu/\lambda = 1-3.282/5.19 = 37\%$. The runs shed 24.5–31% because a 110-request run is about 21 s long, and the queue's filling transient is a large part of it. Smaller bounds shed more, as expected: 27, 31, 34.

## Part 5 — What a kernel buffer absorbs from a client that never reads (COMPUTED, raw sockets)

A streamed response is written event by event. If the peer never reads, the kernel buffers until it cannot, and only then does the server's write block. The measured sizes (one event is 158 bytes, math doc 063):

- **Burst** (the writer sends as fast as it can; peer receive buffer 1 KB): the default send buffer absorbed about 136 KB (~860 events); `SO_SNDBUF=4096` absorbed about 7 KB (~45 events). Reproduced live in the verify script.
- **Trickle** (one event every 3 ms, like a model generating): the default absorbed **463,730 bytes (2,935 events), blocking after 11.1 s**, because the kernel *grows* the send buffer while the writer is slow; capped at 4096 it blocked after 6,320 bytes and 0.15 s. This was a 20-second experiment, pinned as an input.

So how long a dead client holds KV blocks is decided, without the cap, by an OS autotuning limit. The 300M model's longest stream here (192 tokens × 158 B = 30 KB) never reaches even the burst figure, which is why that fault was harmless in the 300M experiment, and why a 3,000-token stream on the tiny model (480 KB) was needed to see it. **Linux was not measured**; `net.ipv4.tcp_wmem` differs.

## Part 6 — The faults, with end states read from the block pool (COMPUTED)

Each fault is injected into a live server (tiny model, a sleep in the runner) and the end state is asserted from the pool (`blocks_used == blocks_total - blocks_free == 0`, nothing waiting, running, tracked or streaming):

| fault | what a client sees | end state |
|---|---|---|
| a wedged step, **no** watchdog | `/healthz` 200, `/readyz` 200, new requests get no answer | recovers when the step returns; pool clean |
| a wedged step, `stall_timeout_s` | `/healthz` 500, `/readyz` 503, new requests 503 at once | recovers when the step returns; pool clean |
| 6 requests into 34 blocks | all 200, all `length`, preemptions > 0 | pool clean (preemption costs time, not correctness) |
| engine thread dies | every in-flight request gets an error event, new requests 503 in ~2 ms, `/healthz` 500 | **process not recoverable**; `serve.py` exits with code 1 and is restarted |

The measured 300M versions of these (stuck 4 s, 20-block pool, an injected exception on the 7th step) are in the journal.

```mermaid
flowchart LR
  A["measured curve<br/>(rate → p99s, W)"] --> B["walk up: last point<br/>inside the SLO"]
  B -->|none inside| X["REFUSE"]
  B --> C["μ_sus (knee not interpolated)"]
  U["N users, think Z"] --> D["λ = N/(Z+R)"]
  C --> E["per replica = u·μ_sus"]
  D --> F["n = ⌈λ / (u·μ_sus)⌉ + spare"]
  E --> F
  F --> G["ESTIMATED replicas + assumptions"]
  M["different mix"] -->|no rescale flag| X
```

## Symbols

| Symbol | Meaning |
|---|---|
| $\lambda$ | arrival rate, requests per second |
| $\mu_{\text{sus}}$ | the sustainable rate of one replica: the last measured point inside the SLO |
| $\mu$ | the service rate under overload (goodput) |
| $W$, $R$ | mean time a request spends in the system / the response time a user sees |
| $Z$ | think time between a user's requests |
| $N$ | concurrent users |
| $u$ | utilization cap: the fraction of $\mu_{\text{sus}}$ a replica is planned to carry |
| $s$ | spare replicas |
| $Q$ | the queue bound (`max_queue`) |
| $L$ | mean number in the system (Little's law, $L=\lambda W$) |

## Questions that might come to mind

**Why not interpolate the knee?** Because the p99 is not a smooth function between two measured rates, and the knee is exactly where it is least smooth. A made-up point there is the one most likely to be believed and most likely to be wrong.

**Why open loop?** A closed-loop client (N threads each waiting for its answer) slows when the server slows, so it can never offer more load than the server carries and shows no queue. Open loop is what makes overload visible ([Schroeder, Wierman, Harchol-Balter, NSDI 2006](https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale)).

**Is 151 replicas a real answer?** It is the arithmetic on one loaded laptop's curve with stated policy inputs. Its value is that every number in it is traceable and the assumptions are listed; the *structure* carries to a GPU, the figure does not.

**Why does shedding not reduce goodput?** Goodput counts requests that finished inside their SLO's reach; a request that waited 11 s was served but late. Refusing it early frees the slot for one that can still be useful.

## Sources

- John D. C. Little, "A Proof for the Queuing Formula: $L=\lambda W$", *Operations Research* 9(3), 1961 — [doi:10.1287/opre.9.3.383](https://pubsonline.informs.org/doi/10.1287/opre.9.3.383).
- Schroeder, Wierman, Harchol-Balter, "Open Versus Closed: A Cautionary Tale", NSDI 2006 — [usenix.org](https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale).
- Google SRE book, ch. 21 [Handling Overload](https://sre.google/sre-book/handling-overload/) and ch. 22 [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/).
- Kubernetes, [Liveness, Readiness, and Startup Probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/) and [Configure Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [063 The serving surface](063-serving-surface.md) · next: [065 Half precision at inference](065-half-precision.md) →

**This doc adds to the architecture:** the sustainable rate of one replica from a measured curve (the last point inside the SLO, the knee never interpolated), replicas for 3,000 users by the response-time law and Little's law (151, estimated), the refusals, a bounded queue at 5.19 req/s (p99 TTFT 15.9 s unbounded, 3.06, 2.52, 2.15 s for bounds 8, 4, 2) and a prediction about it that was wrong by 37% and 75%, what a kernel send buffer absorbs from a client that never reads (463,730 bytes against 6,320 when capped), and four faults with their end state read from the block pool. (Code: `qwenmoe/infer/capacity.py, qwenmoe/infer/loadtest.py, qwenmoe/infer/server.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Capacity, overload and faults: sustainable rate, replicas, bounded queue, watchdog | [064 · Part 1 — The sustainable rate of one replica (HAN...](064-capacity-overload-and-faults.md#part-1--the-sustainable-rate-of-one-replica-hand-then-computed) | [journal 064](../../../journey_of_a_model/inference-engineering/064-capacity-overload-and-faults.md) | [`qwenmoe/infer/capacity.py:190`](../../../qwenmoe/infer/capacity.py#L190) |

**Verified by:** [`verify_064_capacity.py`](verify_064_capacity.py) (`uv run python docs/math/inference-engineering/verify_064_capacity.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 063's server and 048's percentiles and SLO**; the curve and overload numbers are MEASURED inputs from `runs/infer_bench/capacity/` (git-ignored, pinned in the script, labelled), the faults and the socket buffers run live on a tiny model See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-065). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["064 · Capacity, overload and faults"]
    DESC["<b>What this doc adds:</b><br/>the sustainable rate of one replica from a measured curve<br/>(the last point inside the SLO, the knee never<br/>interpolated), replicas for 3,000 users by the<br/>response-time law and Little's law (151, estimated), the<br/>refusals, a bounded queue at 5.19 req/s (p99 TTFT 15.9 s<br/>unbounded, 3.06, 2.52, 2.15 s for bounds 8, 4, 2) and a<br/>prediction about it that was wrong by 37% and 75%, what a<br/>kernel send buffer absorbs from a client that never reads<br/>(463,730 bytes against 6,320 when capped), and four faults<br/>with their end state read from the block pool"]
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
  class STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX,SPEC,QUANT,MOEINF,SERVE inference
  class CAP cur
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
| **▶** | [064 Capacity, overload and faults](064-capacity-overload-and-faults.md) | [journal](../../../journey_of_a_model/inference-engineering/064-capacity-overload-and-faults.md) | the sustainable rate of one replica from a measured curve (the last point inside the SLO, the knee never interpolated), replicas for 3,000 users by the response-time law and Little's law (151, estimated), the refusals, a bounded queue at 5.19 req/s (p99 TTFT 15.9 s unbounded, 3.06, 2.52, 2.15 s for bounds 8, 4, 2) and a prediction about it that was wrong by 37% and 75%, what a kernel send buffer absorbs from a client that never reads (463,730 bytes against 6,320 when capped), and four faults with their end state read from the block pool |

<!-- arch-evolution:end -->
