# 049 — Where the decode step goes: syncs, launches and a profile you can trust

**Companion to** [journal 049](../../../journey_of_a_model/inference-engineering/049-where-the-decode-step-goes.md). Every number below is
reproduced by [`verify_049_where_the_decode_step_goes.py`](verify_049_where_the_decode_step_goes.py).

| Tag | Meaning |
|---|---|
| **HAND** | Arithmetic on the config, derived with the real `budget.py` and `moe.py` (Part 2) |
| **COUNTED** | How many host-device syncs the code performs, found by profiling each operator alone and a real layer (Part 1) |
| **MEASURED** | One run of [`scripts/profile_decode.py`](../../../scripts/profile_decode.py): MPS, torch 2.13.0, fp32, `fineweb_300m/latest.pt`, prompt 64, 32 steps × 5 repeats (Parts 3-5) |
| **ESTIMATE** | A count times a per-operation cost (Parts 4-5). Never a measurement of the step |

The question is the one journal 048 left open: a cached decode step measures **29.7 ms** here, 12.6× journal 047's 2.35 ms
memory floor for batch 1. What is the rest?

```mermaid
graph TD
    A["one decode step: 29.7 ms"] --> B["host: issue ~2,339 operators<br/>~2.5 us each = ~5.9 ms (estimate)"]
    A --> C["host waits for the device 60 times<br/>~0.19 ms each = ~11.4 ms (estimate)"]
    A --> D["device: bytes to move<br/>2.35 ms floor, 5.01 ms with re-stacking"]
    A --> E["everything else: ~12.4 ms<br/>(Python, dearer ops, device time beyond the floor)"]
```

## Part 1 — A host-device sync, and where the model makes them (COUNTED)

On MPS and CUDA the host (the Python process) *queues* work and moves on; the device runs it later. A **sync** is any
point where the host needs a value *back* (a Python number, a list, a tensor's shape that depends on data) and so must
wait until everything queued before it has finished. `tensor.item()` is a sync; so is `.tolist()` on a device tensor, and
so are several operators that internally read a value.

`dispatch_batched` ([`moe.py:322`](../../../qwenmoe/model/moe.py#L322)) needs `group_size`, the largest group of tokens any
expert received, as a Python integer, and the list of active expert ids, to build index tensors. It gets them with
`.item()` and `.tolist()`. Each suspect operator, profiled alone on MPS (events of `aten::_local_scalar_dense`, the
function `.item()` calls):

| Operator | Syncs per call |
|---|---|
| `torch.bincount(idx, minlength=N)` | 2 (internally reads the min and max) |
| `torch.nonzero(counts, as_tuple=True)` | 1 |
| `int(counts.max().item())` | 1 |
| `repeat_interleave`, `argsort(stable=True)`, `tolist()` of a tensor already on the host | 0 |

An MoE layer calls `bincount` twice (once for the routing statistic `last_expert_counts`, once inside the dispatch),
`nonzero` once and `.item()` once: **$2\times2+1+1=6$ syncs per layer, 60 per step** with 10 layers. Profiling a real
`MoELayer` forward on MPS gives 6, and the whole-step profile gives 60. (The profiler reports 120 if both `aten::item`
and `aten::_local_scalar_dense` are counted; each sync emits one of each.)

## Part 2 — The re-stacking traffic (HAND)

`dispatch_batched` also builds its batched matrices by `torch.stack`-ing the *active* experts' weights on every call
([`moe.py:310`](../../../qwenmoe/model/moe.py#L310)), three times (gate, up, down). `torch.stack` writes a **copy**, and the
`bmm` then reads that copy. One expert has $3\times768\times1536\times4=14{,}155{,}776$ bytes. At batch 1, $k=2$ experts are
active:

$$
\text{stacked}=2\times14{,}155{,}776=28{,}311{,}552\ \text{B},\qquad
\text{extra per layer}=\underbrace{28{,}311{,}552}_{\text{write the copy}}+\underbrace{28{,}311{,}552}_{\text{re-read it}}=56{,}623{,}104\ \text{B},
$$

and $\times10$ layers $=566{,}231{,}040$ B per step beyond the floor's own reads. With the floor's bytes at the profiled
mean context (81 tokens), $502{,}148{,}096$ B:

| | Bytes | Time at 213.41 GB/s |
|---|---|---|
| Floor, top-2 experts | 502,148,096 | 2.353 ms |
| Floor + re-stacking | 1,068,379,136 | **5.006 ms** (2.13×) |

So re-stacking more than doubles the memory time of the step, yet it still explains only $5.0/29.7=17\%$ of the measured
step. A test spies on `_stack_expert_weights` and confirms it runs 3 times per forward (per layer).

## Part 3 — Is the host the bottleneck? (MEASURED)

Two timings of the same step, p50 over 150 steps:

| | p50 |
|---|---|
| forward + argmax, then wait for the device | **29.71 ms** (33.7 tokens/s) |
| until forward + argmax *returned*, no wait | **29.13 ms** |

The host is occupied for $29.13/29.71=98.0\%$ of the step, and the device is finished $0.58$ ms after the host stops.
Either side could in principle be the limit; here the host sets the pace and the device idles between the host's
requests. This does not say the host's *work* is slow: most of its time is blocked at syncs.

## Part 4 — The price of one sync, and what measuring did to the step (MEASURED, ESTIMATE)

A wait with nothing queued costs $0.17\,\mu$s. A trivial operator followed by a wait costs **$190.3\,\mu$s**. So the
expense is the round trip to the device, about 0.19 ms **every time the host needs a value back**, and is independent of how much work was
queued before it. Issuing one trivial operator without waiting costs $2.54\,\mu$s.

This also tells us what the synchronised hooks did. A hook pair around each of 103 module calls forces a wait per call:

$$
103\times190.3\ \mu\text{s}=19.60\ \text{ms}\quad\text{against a measured inflation of}\quad 51.25-30.47=20.77\ \text{ms (94\%).}
$$

So **a hooked module whose time is about 0.19 ms per call is sitting on the floor of the measurement and is not
resolved**: the embedding (0.207 ms), LM head (0.206), final norm (0.176), the per-layer norms (0.174-0.175 ms per call)
and the router (0.156). Only the large items are readable from hooks: the MoE layer ($38.4$ of $51.2$ ms hooked, 75%),
inside it `dispatch_batched` ($2.39$ ms per layer) and attention ($0.50$ ms per layer, 10%). Hooked shares are shares of a
51 ms step, not of the real 30 ms one.

## Part 5 — The budget of one step (ESTIMATE)

| Line | Arithmetic | ms | Share |
|---|---|---|---|
| Step (p50, unhooked) | measured | 29.71 | 100% |
| Sync round trips | $60\times190.3\ \mu\text{s}$ | 11.42 | 38.4% |
| Issuing operators | $2{,}339\ \text{leaf ops}\times2.54\ \mu\text{s}$ | 5.93 | 20.0% |
| Everything else | $29.71-11.42-5.93$ | 12.36 | 41.6% |

"Everything else" is what remains if the two estimates were exact and additive: device execution beyond the memory
floor, Python overhead, and operators that cost more to issue than a trivial add. Part 2's re-stacking traffic (5.0 ms)
would sit in the device-time part of it. **The lines are estimates and need not add**: a sync's 0.19 ms is a floor, and
the wait after real work also contains that work. Cross-check: the profiler's own self time in the 60 sync calls is
11.94 ms, +5% against 11.42 ms. But the profiler makes a step take 154 ms (5.2×), so its *operator counts* are used and
its *times* are not.

Upper bound on what removing the syncs alone could buy: $29.71-11.42=18.29$ ms, i.e. 54.7 tokens/s, **1.62×**. It is a
bound under the assumption that nothing else changes (in particular that no other work has to be done to avoid the
syncs), not a prediction.

## Questions that might come to mind

**Why not profile with the PyTorch profiler's GPU timeline?** In torch 2.13.0 the profiler's activity types are `CPU`, `CUDA`, `HPU`, `MTIA` and `XPU`
(checked), with none for MPS, so only the host side can be requested: operator counts and CPU times, no device-side
kernel durations. (Apple's own tooling may show them; not tried.) That is why Part 4 builds a
latency-based estimate and says so.

**Why is the device idle if it has so little to do?** Because it is fed one small piece at a time, and every sync makes
the host wait for the previous piece to finish before it can queue the next. With 60 of them per step, the device is
mostly waiting for the host and the host for the device.

**Do the extra syncs matter on a CUDA GPU?** Not measured. The mechanism (a data-dependent shape forces a wait) is the
same; the size of the penalty is a measurement for the GPU session.

**Is the sync a bug?** It is a trade the code made for correctness on a batch of many tokens, where it handles any
routing and padding with a small number of `bmm`s. At batch 1 it costs a measurable fraction of the step. The fix, if
there is one, belongs to the MoE gather path (task 17) and has to keep greedy output identical.

## Symbols

| Symbol | Meaning |
|---|---|
| $k$ | experts chosen per token (2) |
| $N$ | routed experts per layer (8) |
| $L$ | layers (10) |
| BW | measured copy bandwidth, 213.41 GB/s (journal 047) |

## Sources

- No external source supports a number here: the profiler's behaviour on MPS (host operators only) and the cost of a sync
  were *measured* on this machine, and the doc says which parts are estimates. Not checked against PyTorch's documentation.
- Williams, Waterman, Patterson. *Roofline.* CACM 2009 (the memory floor of Parts 2-5), as in
  [047](047-kv-budget-and-the-roofline.md).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [048 Percentiles, queues and the baseline](048-percentiles-queues-and-the-baseline.md) · next: [050 Ragged batches: positions and masks](050-ragged-batches-positions-and-masks.md) →

**This doc adds to the architecture:** host-device syncs counted per operator, the cost of one sync, re-stacking traffic, what hooks and the profiler can and cannot resolve, and an estimated step budget. (Code: `scripts/profile_decode.py, qwenmoe/model/moe.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Decode profile: 60 host syncs per step | [049 · Part 1 — A host-device sync, and where the model ...](049-where-the-decode-step-goes.md#part-1--a-host-device-sync-and-where-the-model-makes-them-counted) | [journal 049](../../../journey_of_a_model/inference-engineering/049-where-the-decode-step-goes.md) | [`scripts/profile_decode.py:90`](../../../scripts/profile_decode.py#L90) |

**Verified by:** [`verify_049_where_the_decode_step_goes.py`](verify_049_where_the_decode_step_goes.py) (`uv run python docs/math/inference-engineering/verify_049_where_the_decode_step_goes.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses the real `SCALE_300M` config** (as 044 and 047); measured profile figures enter as labelled inputs. See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-057). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["049 · Where the decode step goes"]
    DESC["<b>What this doc adds:</b><br/>host-device syncs counted per operator, the cost of one<br/>sync, re-stacking traffic, what hooks and the profiler can<br/>and cannot resolve, and an estimated step budget"]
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
  class BUDGET,BENCH inference
  class PROF cur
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
| **▶** | [049 Where the decode step goes](049-where-the-decode-step-goes.md) | [journal](../../../journey_of_a_model/inference-engineering/049-where-the-decode-step-goes.md) | host-device syncs counted per operator, the cost of one sync, re-stacking traffic, what hooks and the profiler can and cannot resolve, and an estimated step budget |

<!-- arch-evolution:end -->
