# 069 — A real mixture of experts at inference: the experts a batch touches, the bytes a step reads, the skew, and the copy that takes a third of the step

**Companion to** [journal 069](../../../journey_of_a_model/inference-engineering/069-moe-inference-on-real-routing.md). Every number below is
reproduced by [`verify_069_real_moe_inference.py`](verify_069_real_moe_inference.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code |
| **COMPUTED** | A run of the real `moe_stats`, `budget` and `ep_model` functions, on Granite-3.0-1B-A400M's own `config.json` (committed in `journey_of_a_model/figures/066/`) |
| **MEASURED** | A pinned input from the real-weights runs of journal 069 (laptop, float32; `runs/infer_bench/real_moe/bench_moe_granite_*`, git-ignored). The script re-reads the JSON when it exists and compares; it never recomputes a measurement from a formula |
| **SIMULATED** | One seeded Monte Carlo (a uniform router's long-run imbalance) |
| **ESTIMATED** | Arithmetic on assumed link numbers (Part 5); no multi-device run exists |

Journal [062](../../../journey_of_a_model/inference-engineering/062-moe-inference.md) did this for our own 300M model (8 experts, top-2). The formulas are the same; this doc re-works them for **32 experts, top-8, no shared expert, 24 layers** (Granite) and adds two things 062 had no real data for: the **prediction from each expert's own popularity** (Part 4) and the **per-step expert-weight copy** (Part 6).

## Part 1 — How many experts does a batch touch? (HAND, then COMPUTED)

A decode step needs the weights of every expert *any* token chose. With one token, that is its $k=8$ experts. With two tokens, the sets $A$ and $B$ (8 of 32 each) overlap, and the step touches $|A\cup B| = 16 - |A\cap B|$.

For a fixed $A$, the overlap is **hypergeometric**: $B$ takes $j$ of $A$'s 8 experts and $8-j$ of the other 24,

$$P(|A\cap B|=j)=\frac{\binom{8}{j}\binom{24}{8-j}}{\binom{32}{8}},\qquad \mathbb E|A\cap B| = \frac{k\cdot k}{N}=\frac{8\cdot 8}{32}=2 .$$

So two tokens touch $16-2 = 14$ experts on average, and the spread is $\sqrt{8\cdot\tfrac14\cdot\tfrac34\cdot\tfrac{24}{31}}=\sqrt{36/31}=1.0776$ (the benchmark printed 1.08 for its per-forward spread).

**General $T$.** An expert is missed by one token with probability $1-k/N = 3/4$ and by all $T$ with $(3/4)^T$, so by linearity of expectation

$$\mathbb E[\text{touched}] = N\bigl(1-(1-k/N)^T\bigr) = 32\bigl(1-0.75^{T}\bigr).$$

| $T$ | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| uniform routing | 8 | 14 | 21.875 | 28.796 | 31.679 | 31.997 |
| **measured** (Granite, mean of 3,384 layer-forwards) | 8.00 | 13.16 | 20.09 | 25.42 | 29.16 | 31.05 |
| difference | 0 | −6.0% | −8.2% | −11.7% | −8.0% | −3.0% |

32 tokens leave $32\cdot0.75^{32}=0.0032$ experts untouched on average, so under uniform routing a batch of 32 touches the whole layer. The measured deficit at $T=8$ is 3.4 experts; the standard error of the mean over 3,384 forwards is $1.43/\sqrt{3384}\approx 0.025$ (a rough figure: the forwards are not fully independent). **Real routing touches fewer experts than a uniform router does, at every batch size above 1.**

## Part 2 — The bytes a step reads (HAND, then COMPUTED)

Every step reads the **dense part** in full: the embedding table (tied, so it is also the output head), attention, norms, routers. With $V=49{,}152$, $d=1024$, 24 layers:

| piece | parameters |
|---|---|
| tied embedding / head | $49{,}152\cdot1024 = 50{,}331{,}648$ |
| per layer: attention (q 1,048,576 + k 524,288 + v 524,288 + o 1,048,576) | $3{,}145{,}728$ |
| per layer: two RMSNorm gains + router ($1024\cdot32$) | $2{,}048 + 32{,}768$ |
| final norm | $1{,}024$ |
| **dense part** | $50{,}331{,}648 + 1{,}024 + 24(3{,}145{,}728+2{,}048+32{,}768) = \mathbf{126{,}665{,}728}$ |
| one expert (gate, up, down): $3\cdot1024\cdot512$ | $1{,}572{,}864$ |

Active parameters (8 experts per layer): $126{,}665{,}728 + 24\cdot8\cdot1{,}572{,}864 = \mathbf{428{,}655{,}616}$ — the figure from `config.json` (journal 066). Total: $126{,}665{,}728+24\cdot32\cdot1{,}572{,}864 = 1{,}334{,}625{,}280$.

A step in which each layer touches $t$ experts reads $4\,(126{,}665{,}728 + 24\,t\,1{,}572{,}864)$ bytes in fp32. At $t=8$ that is $1{,}714{,}622{,}464$ — **exactly the bytes of a dense model with the same active parameters**. The ratio can never exceed $1{,}334{,}625{,}280/428{,}655{,}616 = 3.1135$.

| $B$ | touched (measured) | MB read (fp32) | × dense-equal | × if routing were uniform |
|---|---|---|---|---|
| 1 | 8.000 | 1,714.6 | 1.00 | 1.00 |
| 2 | 13.164 | 2,494.3 | 1.45 | 1.53 |
| 4 | 20.088 | 3,539.8 | 2.06 | 2.22 |
| 8 | 25.422 | 4,345.3 | **2.53** | 2.83 |
| 16 | 29.159 | 4,909.5 | 2.86 | 3.09 |
| 32 | 31.049 | 5,194.9 | 3.03 | 3.11 |

**A byte-based floor for the B=1 step (DERIVED from a MEASURED bandwidth).** At the laptop's measured copy bandwidth (213.4 GB/s) 1,714.6 MB takes **8.04 ms**. The measured step took **62.4 ms**, 7.8 times that. The step is nowhere near bandwidth-bound on this GPU in fp32; Part 6 accounts for part of the gap and the rest is **not attributed**.

## Part 3 — The imbalance factor cannot exceed $N/k$ (HAND, then MEASURED)

The **imbalance factor** is the busiest expert's load over the mean load. A token chooses 8 *distinct* experts, so one expert receives at most one pair per token: $\max\text{load}\le T$. The mean load is $Tk/N$. Hence

$$\frac{\max\text{load}}{\text{mean load}} \le \frac{T}{Tk/N} = \frac Nk = \frac{32}{8} = 4 .$$

One token gives exactly 4.0 for *any* router (eight experts with one pair, twenty-four with none). An expert chosen by every token, the rest evenly loaded, also gives exactly 4.0 (verified with 8,192 tokens).

**Measured:** two layers of Granite's 24 reach the bound. In layer 1 expert 8, and in layer 2 expert 26, were chosen by **all 8,192** held-out tokens: the router has made them **always-on experts**, a learned shared expert in an architecture that has none. Over 8,192 tokens a perfectly uniform router would give imbalance $\approx 1.04$ (SIMULATED, 300 trials, seed 0); Granite's mean over the 24 layers is **2.552**, with a range of 1.93 to 4.00 by layer. No expert in any layer had zero load, but between 0 and 15 experts per layer (layer 1 has 15) took under 1% of the pairs (uniform would be 3.1% each).

## Part 4 — The prediction from each expert's own popularity (HAND, then COMPUTED)

Suppose tokens route independently and expert $e$ lies in a token's top-8 with probability $p_e$ (so $\sum_e p_e = k$). Expert $e$ is touched by $T$ tokens with probability $1-(1-p_e)^T$, so

$$\mathbb E[\text{touched}] = \sum_e\bigl[1-(1-p_e)^T\bigr].$$

By linearity of expectation this needs no independence *between experts*, only between tokens. Four experts, $k=2$, $p=(0.9, 0.5, 0.4, 0.2)$, $T=2$:

$$0.99 + 0.75 + 0.64 + 0.36 = 2.74 \quad\text{against}\quad 4\bigl(1-0.5^2\bigr)=3.00\ \text{for equal } p=0.5.$$

Unequal $p_e$ always lowers the sum (the function $1-(1-p)^T$ is concave, Jensen).

**On Granite** $p_e$ is each expert's share of the 8,192 held-out tokens in its layer (from the long-run loads); the decode steps are measured separately on generated text.

| $B$ | uniform | from popularity | measured |
|---|---|---|---|
| 2 | 14.00 | 13.27 | 13.16 |
| 4 | 21.88 | 19.73 | 20.09 |
| 8 | 28.80 | **25.59** | **25.42** |
| 16 | 31.68 | 29.32 | 29.16 |
| 32 | 32.00 | 31.06 | 31.05 |

The popularity prediction is within 0.4 experts of the measurement at every batch size and closer than the uniform prediction at every one. **On Granite the unequal popularity of the experts explains nearly all of the shortfall**; the sum is over per-layer popularities (the script re-derives the five predictions from the run's 24×32 loads when the JSON exists). Journal 062 found it explained only part on the 300M model.

## Part 5 — Expert parallelism at one token, exactly (HAND, then COMPUTED; ESTIMATED)

Put the 32 experts on $G$ devices in contiguous blocks of $32/G$. One token's 8 distinct experts land on the devices as a multivariate hypergeometric $(X_1,\dots,X_G)$ with probability $\prod_g\binom{32/G}{x_g}/\binom{32}{8}$. Memory-bound, a device's time is proportional to its touched experts, so the layer waits for the busiest: the slowdown is $\mathbb E[\max_g X_g]/(8/G)$.

| devices | exact (uniform router) | the benchmark's uniform sample | measured loads | journal 062 (8 experts, top-2) |
|---|---|---|---|---|
| 2 | 1.2362 | 1.24 | 1.25 | 1.43 |
| 4 | 1.6585 | 1.66 | 1.67 | 2.29 |
| 8 | 2.3116 | 2.32 | 2.28 | 4.00 |

Eight picks spread over the devices more evenly than two do, so every penalty is smaller than 062's. **Everything in this part is ESTIMATED:** the link bandwidths (50 and 400 GB/s) and the latency (10 µs) are assumptions and no multi-device run exists. With measured loads the penalty falls with batch size (G=8: ×2.28, 1.86, 1.50, 1.27, 1.10, 1.03 at B=1…32) and, on 8 devices, exceeds a uniform router's from B=4 (×1.50 against ×1.43; ×1.27 against ×1.12 at B=8). Over the long-run loads (compute-bound) the slowdown is the device imbalance: ×1.092, ×1.237, ×1.459 on 2, 4, 8 devices.

## Part 6 — The per-step expert-weight copy (HAND, then MEASURED)

`dispatch_batched` and `dispatch_gather` both call `_stack_expert_weights` three times per layer (gate, up, down): a `torch.stack` that **copies the touched experts' weights into one new tensor**, on every forward. One matrix is $1024\cdot512\cdot4 = 2{,}097{,}152$ B (2 MiB); one expert is 6 MiB; **stacking all 32 experts of all 24 layers is $24\cdot32\cdot6{,}291{,}456 = 4{,}831{,}838{,}208$ B = 4.5 GiB**, which is what a prefill forward copies.

A decode step stacks $3\cdot24\cdot t\cdot 2{,}097{,}152$ bytes; at $B=1$ ($t=8$) that is **1,207,959,552 B (1.125 GiB)**. Each byte is read and written, so at the measured 213.4 GB/s the copy cannot take less than $2\cdot1.208\text{e}9/2.134\text{e}{11} = 11.3$ ms.

| $B$ | copied (MB) | floor at 213.4 GB/s | **measured** | measured ÷ floor | implied GB/s | share of the synchronised step |
|---|---|---|---|---|---|---|
| 1 | 1,208 | 11.3 ms | 21.1 ms | 1.86 | 114 | 25.9% |
| 2 | 1,988 | 18.6 | 28.8 | 1.55 | 138 | 30.9% |
| 4 | 3,033 | 28.4 | 38.8 | 1.37 | 156 | 28.6% |
| 8 | 3,839 | 36.0 | 48.5 | 1.35 | 158 | 30.7% |
| 16 | 4,403 | 41.3 | 55.8 | 1.35 | 158 | 27.8% |
| 32 | 4,688 | 43.9 | 58.7 | 1.33 | 160 | 30.1% |

The measurement wraps each call in a synchronise-time-synchronise (`StackTimer`), which slows the run: compare the copy with **the same run's** step time (the "synchronised" step: 81.6 ms at B=1, against 62.4 ms unsynchronised), never with an unsynchronised one. **The copy is 26–31% of a real decode step at every batch size and runs at 0.54–0.75 of the copy bandwidth** (so it cannot be made much faster, only removed). A bound on what removing it could give at $B=1$: $1/(1-21.1/81.6)=1.35\times$ — a bound, **not measured**: a grouped matmul would have its own costs.

## Part 7 — The gather path's extra copy (HAND, then MEASURED)

`dispatch_gather` gives each (token, expert) pair its own row of a batched matmul. With $T$ tokens there are $P=8T$ pairs; when two pairs share an expert it indexes the stacked weights per pair, copying $P$ rows of three matrices, which the matmuls then read again: about $3\cdot P\cdot 2\text{ MiB}\cdot 3$ bytes moved. For $T=1$ all 8 pairs have their own expert, so nothing is copied beyond the stack that `dispatch_batched` also makes.

| $T$ | pairs | bytes moved | floor | measured extra (gather − batched, layer 12) | measured ÷ floor |
|---|---|---|---|---|---|
| 1 | 8 | 0 | — | **−0.61 ms** (gather 1.635 vs 2.244: ×0.73) | — |
| 2 | 16 | 302 MB | 1.42 ms | 1.69 ms | 1.19 |
| 4 | 32 | 604 MB | 2.83 | 5.13 | 1.81 |
| 8 | 64 | 1,208 MB | 5.66 | 15.72 | 2.78 |
| 16 | 128 | 2,416 MB | 11.32 | 31.55 | 2.79 |
| 32 | 256 | 4,832 MB | 22.64 | 67.05 | 2.96 |
| 64 | 512 | 9,664 MB | 45.28 | 135.39 | 2.99 |
| 128 | 1,024 | 19,327 MB | 90.56 | 273.22 | 3.02 |

**The bytes give the direction and about a third to a half of the size** from $T=8$: the measured extra is 2.8–3.0 times what the bytes explain. I did not isolate the rest (one-row matmul shapes, the index gather on MPS); it is **unexplained**.

**The one-token saving.** The layer measurement times 24 layers predicts $0.609\cdot24=14.6$ ms saved per step; the engine's decode rate (11.8 → 14.5 tok/s) gives $84.7-69.0=15.8$ ms: within 10%. The engine is slower with gather on at every batch size from 2 (×0.58 at B=2, ×0.22 at B=16).

## Symbols

| Symbol | Meaning |
|---|---|
| $N, k$ | routed experts per layer (32), experts per token (8) |
| $T, B$ | tokens in a forward; decode batch (one token per request, so $T=B$) |
| $p_e$ | probability that expert $e$ is in a token's top-$k$ ($\sum p_e = k$) |
| $t$ | distinct experts a layer touches in a step |
| $P$ | (token, expert) pairs, $kT$ |
| $G$ | devices in an expert-parallel group |

## Questions that might come to mind

**Is 11.7% below uniform a lot?** For the *bytes* it is a handful of percent (×2.53 against ×2.83 at B=8). It matters for explaining the curve, not for the conclusion that a step at B=8 reads 2.5 times the active bytes.

**Why does the imbalance of 4.0 at B=1 not mean the router is bad?** It is the bound $N/k$ and holds for every router; compare with the uniform column (4.00 as well).

**Why measure the always-on experts only on eval text?** Layers 1 and 2 saturate on 8,192 held-out tokens of FineWeb-Edu; whether they do on other text is not measured.

**Why is the copy's share so steady (26–31%)?** Not isolated, so I make no claim about why; the six measurements are all between 25.9% and 30.9% of their own run's step time, on a laptop whose timings vary by about ±20% between runs.

## Sources

[GraniteMoE / Granite 3.0 model card](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base), [Shazeer et al., sparsely-gated MoE](https://arxiv.org/abs/1701.06538), [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (shared experts), [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) (MoE inference), journals [062](../../../journey_of_a_model/inference-engineering/062-moe-inference.md) and [066](../../../journey_of_a_model/inference-engineering/066-choosing-the-real-moe.md).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [067 Importing a real mixture-of-experts](067-granite-import.md) · next: [070 Dense against MoE on one laptop](070-dense-vs-moe-serving.md) →

**This doc adds to the architecture:** the distinct experts a batch touches for 32 experts and top-8 (the hypergeometric overlap of two tokens, then 32(1-0.75^T)), the bytes a step reads (126,665,728 shared parameters + 24 layers of touched experts at 1,572,864 each: x1.00 at one token, x2.53 at eight, ceiling x3.11), why the imbalance factor can never exceed N/k = 4 and two of Granite's layers sit exactly on it (an expert every token chose), the touched count predicted from each expert's own popularity (a four-expert example worked by hand, then Granite: within 0.4 experts at every batch size where uniform is off by up to 3.4), the one-token expert-parallel slowdown by enumeration (x1.24, x1.66, x2.31 on 2, 4, 8 devices; ESTIMATED), the per-step expert-weight copy (1.125 GiB at one token, 4.5 GiB for a prefill; 26-31% of a measured decode step) and the gather path's extra copy against the bytes that explain it. (Code: `qwenmoe/infer/moe_stats.py, scripts/bench_moe.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| MoE inference on real routing: experts touched from popularity, the N/k imbalance bound, the per-step expert-weight copy | [069 · Part 4 — The prediction from each expert's own po...](069-real-moe-inference.md#part-4--the-prediction-from-each-experts-own-popularity-hand-then-computed) | [journal 069](../../../journey_of_a_model/inference-engineering/069-moe-inference-on-real-routing.md) | [`qwenmoe/infer/moe_stats.py:72`](../../../qwenmoe/infer/moe_stats.py#L72) |

**Verified by:** [`verify_069_real_moe_inference.py`](verify_069_real_moe_inference.py) (`uv run python docs/math/inference-engineering/verify_069_real_moe_inference.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 062's formulas for 32 experts and top-8, 067's Granite config and 065's measured bandwidth**; the run values are MEASURED pins the script re-reads from the git-ignored JSON when it exists; every expert-parallel number is ESTIMATED. See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-065). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["069 · MoE inference on real routing"]
    DESC["<b>What this doc adds:</b><br/>the distinct experts a batch touches for 32 experts and<br/>top-8 (the hypergeometric overlap of two tokens, then<br/>32(1-0.75^T)), the bytes a step reads (126,665,728 shared<br/>parameters + 24 layers of touched experts at 1,572,864<br/>each: x1.00 at one token, x2.53 at eight, ceiling x3.11),<br/>why the imbalance factor can never exceed N/k = 4 and two<br/>of Granite's layers sit exactly on it (an expert every<br/>token chose), the touched count predicted from each<br/>expert's own popularity (a four-expert example worked by<br/>hand, then Granite: within 0.4 experts at every batch size<br/>where uniform is off by up to 3.4), the one-token<br/>expert-parallel slowdown by enumeration (x1.24, x1.66,<br/>x2.31 on 2, 4, 8 devices; ESTIMATED), the per-step<br/>expert-weight copy (1.125 GiB at one token, 4.5 GiB for a<br/>prefill; 26-31% of a measured decode step) and the gather<br/>path's extra copy against the bytes that explain it"]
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
    GRANITE["Real MoE import: Granite's four scalars, fused experts split, streaming loader"]
    MOEREAL["MoE inference on real routing: experts touched from popularity, the N/k imbalance bound, the per-step expert-weight copy"]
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
  REAL -.->|a second family in the same importer| GRANITE
  ROUTER -.->|same weights: softmax over top-k logits = renormalised top-k| GRANITE
  EXPERTS -.->|fused tensors split into per-expert w_gate / w_up / w_down| GRANITE
  MOEINF -.->|the same measurements on a trained router| MOEREAL
  GRANITE -.->|the real MoE that is measured| MOEREAL
  EXPERTS -.->|the stacked expert weights copied every step| MOEREAL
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
  class CAP,STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX,SPEC,QUANT,MOEINF,SERVE,HALF,GRANITE inference
  class MOEREAL cur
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
|  | [065 Half precision at inference](065-half-precision.md) | [journal](../../../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md) | what bf16 rounds (8 significant bits), RoPE frequencies rounded by a dtype move and what that does to an attention score and to Qwen3's perplexity (+0.27% against +0.20% fixed), why a bf16 cumulative sum can draw only 506 of 1,000 equal tokens (34% and 87% of the mass lost on random logits), time per token by events against tokens, and the half-precision correctness criterion: the engine's logit error against float32 held to twice the plain model's |
|  | [067 Importing a real mixture-of-experts](067-granite-import.md) | [journal](../../../journey_of_a_model/inference-engineering/067-importing-granite-moe.md) | Granite-3.0 MoE's four scalars on small numbers (an attention scale of 1/64 against 1/8 as a softmax temperature: weights (0.504999, 0.306297, 0.188704) against (0.981647, 0.017979, 0.000373); the residual multiplier; why RMSNorm does not erase the embedding multiplier; a logits scaling that greedy decoding cannot see), the fused expert tensor split on a two-expert example, why softmax over the top-k logits equals the renormalised top-k, and the loader's memory (5.35 GiB derived, 5.36 measured; a bf16 target 2.77 GiB against 5.9-6.2 for an fp32 model first) |
| **▶** | [069 MoE inference on real routing](069-real-moe-inference.md) | [journal](../../../journey_of_a_model/inference-engineering/069-moe-inference-on-real-routing.md) | the distinct experts a batch touches for 32 experts and top-8 (the hypergeometric overlap of two tokens, then 32(1-0.75^T)), the bytes a step reads (126,665,728 shared parameters + 24 layers of touched experts at 1,572,864 each: x1.00 at one token, x2.53 at eight, ceiling x3.11), why the imbalance factor can never exceed N/k = 4 and two of Granite's layers sit exactly on it (an expert every token chose), the touched count predicted from each expert's own popularity (a four-expert example worked by hand, then Granite: within 0.4 experts at every batch size where uniform is off by up to 3.4), the one-token expert-parallel slowdown by enumeration (x1.24, x1.66, x2.31 on 2, 4, 8 devices; ESTIMATED), the per-step expert-weight copy (1.125 GiB at one token, 4.5 GiB for a prefill; 26-31% of a measured decode step) and the gather path's extra copy against the bytes that explain it |

<!-- arch-evolution:end -->
