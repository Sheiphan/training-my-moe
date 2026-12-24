# 067 — Importing a real mixture-of-experts: four scalars, a fused expert tensor, and the loader's memory

**Companion to** [journal 067](../../../journey_of_a_model/inference-engineering/067-importing-granite-moe.md). Every number below is
reproduced by [`verify_067_granite_import.py`](verify_067_granite_import.py). (Journal 066, the choice of model, has no math doc: its arithmetic is parameter counting, held by `journey_of_a_model/figures/066/derive_066.py`.)

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1-6) |
| **COMPUTED** | A run of the real `Attention`, `RMSNorm`, `QwenMoEModel`, `convert_tensor`, `SwiGLUExpert` and `select_top_k` on a CPU |
| **DERIVED** | Arithmetic from Granite's `config.json` (Part 7). Nothing was downloaded or measured on real weights |

IBM's Granite-3.0 MoE is a Qwen-style decoder (pre-norm RMSNorm, grouped-query attention, rotate-half RoPE, SwiGLU experts, softmax router) with **four extra scalars** and its experts **stored fused**. The first four parts say what each scalar does; Part 5 splits the fused tensor; Part 6 shows why its router matches ours; Part 7 is the memory the loader needs.

## Part 1 — The attention scale is a softmax temperature (HAND, then COMPUTED)

Attention weights for one query over keys $j$ are $p_j = \operatorname{softmax}_j(s\,q\!\cdot\!k_j)$. The default is $s = 1/\sqrt{d_h}$ for head width $d_h$. Granite's heads are 64 wide, so the default would be $1/8 = 0.125$; its config sets `attention_multiplier` $=0.015625 = 1/64$. That is **eight times smaller, so eight times flatter**: a softmax temperature, set by the model's author.

Take raw dot products $q\!\cdot\!k = (64, 32, 1)$.

| scale | scores $s\,q\!\cdot\!k$ | $e^{\text{score}}$ | sum | weights |
|---|---|---|---|---|
| $1/8$ | $(8,\ 4,\ 0.125)$ | $(2980.96,\ 54.598,\ 1.1331)$ | $3036.69$ | **$(0.981647,\ 0.017979,\ 0.000373)$** |
| $1/64$ | $(1,\ 0.5,\ 0.015625)$ | $(2.718282,\ 1.648721,\ 1.015748)$ | $5.382751$ | **$(0.504999,\ 0.306297,\ 0.188704)$** |

(Each weight is its exponential over the sum: $2.718282 / 5.382751 = 0.504999$.) At $1/8$ the first key takes 98% of the attention; at $1/64$ it takes half.

**Through the real module.** One head of width 2, no positional scheme, identity value and output maps, so the output is $\sum_j p_j x_j$. Tokens $x_0=(64,0)$, $x_1=(32,0)$, $x_2=(1,1)$, and $w_q$ keeps only the first coordinate, so $q_2 = (1,0)$ and $q_2\!\cdot\!k_j=(64,32,1)$. The last token's output, first coordinate:

$$0.504999\cdot 64 + 0.306297\cdot 32 + 0.188704\cdot 1 = 32.319936 + 9.801504 + 0.188704 = 42.310144,$$

second coordinate $0.188704$. `Attention(attention_scale=1/64)` returns $(42.3101,\ 0.1887)$. With `attention_scale=0.125` it returns $(63.4011,\ 0.0004)$, almost all of $x_0$.

**Equivalent form.** Scale $s$ on $q\!\cdot\!k$ is the default scale on queries multiplied by $s\sqrt{d_h}$:
$\frac{1}{\sqrt{d_h}}\,(s\sqrt{d_h}\,q)\!\cdot\!k = s\,q\!\cdot\!k$. The tests use this to check the knob against an independent statement: multiply $w_q$ by $s\sqrt{d_h}$ in a model with the default scale, and the logits match. (RoPE is linear, so the multiplier passes through it.)

## Part 2 — The residual multiplier (HAND, then COMPUTED)

Each block does $x \leftarrow x + r\cdot\text{attn}(\text{norm}(x))$ and then $x \leftarrow x + r\cdot\text{moe}(\text{norm}(x))$, with $r = 0.22$ in Granite. By hand, $x=(1,2)$ and a branch output $(4,-2)$:
$x + 0.22\,(4,-2) = (1+0.88,\ 2-0.44) = (1.88,\ 1.56)$.

Both branches end in a linear map ($w_o$; each expert's $w_{\text{down}}$, which the router weights multiply afterwards), so $r\cdot$branch is the same as multiplying those matrices by $r$. The real model with `residual_multiplier=0.22` and the same model with every $w_o$ and every expert $w_{\text{down}}$ multiplied by 0.22 differ by at most $2.0\times10^{-5}$ in the logits (float32 rounding).

## Part 3 — The embedding multiplier is not erased by the first norm (HAND, then COMPUTED)

Every block starts with RMSNorm, which divides by the root-mean-square, so $\operatorname{RMSNorm}(12e) = \operatorname{RMSNorm}(e)$ (up to its $\varepsilon$). With $e = (0.5, -1, 2, 0.25)$:
$\operatorname{rms}(e) = \sqrt{(0.25+1+4+0.0625)/4} = \sqrt{1.328125} = 1.152443$, and $e/\operatorname{rms} = (0.43386,\ -0.86772,\ 1.73544,\ 0.21693)$, for $e$ and for $12e$ alike.

So the multiplier $m=12$ does **not** change what the first sublayer sees. It changes the residual stream the sublayer outputs are *added to*: the stream starts $12\times$ larger, and each branch adds only $0.22\times$ its output. An unscaled branch output is therefore $12/0.22 = 54.5$ times smaller than the embedding it joins, and early layers change the stream by a small fraction. In the real model the knob does change the logits, and `embedding_multiplier=3` equals an embedding table whose rows were multiplied by 3, bit for bit.

## Part 4 — Logits scaling is a temperature that greedy decoding cannot see (HAND, then COMPUTED)

The logits are divided by $s_\ell = 6$. For logits $(2,1,-1)$:

| | $e^{\cdot}$ | sum | softmax |
|---|---|---|---|
| $s_\ell=1$ | $(7.389056,\ 2.718282,\ 0.367879)$ | $10.475217$ | $(0.705385,\ 0.259496,\ 0.035119)$ |
| $s_\ell=6$: logits $(0.333333,\ 0.166667,\ -0.166667)$ | $(1.395612,\ 1.181360,\ 0.846482)$ | $3.423455$ | $(0.407662,\ 0.345078,\ 0.247260)$ |

Dividing by a positive number preserves the order of the logits, so $\arg\max$ is unchanged: **greedy decoding cannot tell the knob exists**; only sampled tokens, probabilities and perplexity change. In the real model the scaled logits equal the unscaled logits divided by 6, bit for bit, and their argmax equals the unscaled argmax.

## Part 5 — The fused expert tensors, split by hand (HAND, then COMPUTED)

Granite stores each layer's experts as two tensors: `input_linear` of shape $(E,\ 2d_{ff},\ d)$ holding, per expert, the **gate** rows then the **up** rows, and `output_linear` of shape $(E,\ d,\ d_{ff})$. Hugging Face's code reads one expert as `gate, up = linear(x, input_linear[e]).chunk(2)`, so the first $d_{ff}$ rows are the gate.

Two experts, $d_{ff}=2$, $d=3$, `input_linear` filled with $1,\dots,24$ in order:

| expert | gate rows | up rows |
|---|---|---|
| 0 | $[1\,2\,3],\ [4\,5\,6]$ | $[7\,8\,9],\ [10\,11\,12]$ |
| 1 | $[13\,14\,15],\ [16\,17\,18]$ | $[19\,20\,21],\ [22\,23\,24]$ |

`convert_tensor` returns exactly these. Token $x=(1,0,-1)$ through expert 0 with $w_{\text{down}}=\begin{psmallmatrix}1&0\\0&1\\1&1\end{psmallmatrix}$:
gate $=(1-3,\ 4-6)=(-2,-2)$, up $=(7-9,\ 10-12)=(-2,-2)$; $\operatorname{silu}(-2) = -2\,\sigma(-2) = -2\times0.119203 = -0.238406$;
$h = \operatorname{silu}(\text{gate})\odot\text{up} = (0.476812,\ 0.476812)$; output $= (h_0,\ h_1,\ h_0+h_1) = (0.476812,\ 0.476812,\ 0.953623)$. Our `SwiGLUExpert` with the split weights gives this, and so does Hugging Face's one-matmul-then-chunk reading.

That token has gate $=$ up, so it cannot show a swapped split. Use $x=(1,0,0)$: gate $=(1,4)$, up $=(7,10)$.
Right: $h=(\operatorname{silu}(1)\cdot7,\ \operatorname{silu}(4)\cdot10)=(0.731059\cdot7,\ 3.928055\cdot10)=(5.117410,\ 39.280552)$, output $(5.117410,\ 39.280552,\ 44.397962)$.
Swapped (gate rows used as up): $h=(\operatorname{silu}(7)\cdot1,\ \operatorname{silu}(10)\cdot4)=(6.993623,\ 39.998184)$, output $(6.993623,\ 39.998184,\ 46.991807)$. They differ, so a swap is detectable; a mutation test that does it is caught.

## Part 6 — Granite's router equals ours (HAND, then COMPUTED)

Granite takes the top-$k$ router **logits** and applies a softmax to just those. Ours applies a softmax over **all** experts, takes the top-$k$ probabilities and divides them by their sum. They are the same, because the softmax denominator is common to every weight and cancels in the ratio.

Logits $(2,1,0,-1)$, $k=2$. Granite: $\operatorname{softmax}(2,1)=(e^2, e^1)/(e^2+e^1) = (7.389056,\ 2.718282)/10.107338 = (0.731059,\ 0.268941)$.
Ours: full-softmax numerators $(7.389056,\ 2.718282,\ 1,\ 0.367879)$, sum $11.475217$; the top two probabilities are $0.643914$ and $0.236883$, summing to $0.880797$; dividing gives $(0.731059,\ 0.268941)$. The factor $1/11.475217$ cancels.

## Part 7 — Granite's parameters and the loader's memory (DERIVED, then MEASURED)

Granite-3.0-1B-A400M: $V=49{,}152$, $d=1024$, $L=24$ layers, $E=32$ experts, top-8, $d_{ff}=512$, 16 query and 8 key/value heads of width 64, tied embeddings. Per layer: attention $1024\cdot1024 + 2\cdot1024\cdot512 + 1024\cdot1024 = 3{,}145{,}728$; two norms $2048$; router $1024\cdot32 = 32{,}768$; experts $32\cdot3\cdot1024\cdot512 = 50{,}331{,}648$. Total with one embedding matrix: $49{,}152\cdot1024 + 1024 + 24\cdot(3{,}145{,}728 + 2048 + 32{,}768 + 50{,}331{,}648) = $ **1,334,625,280**. The Hub reports 1,384,956,928 because the file also stores `lm_head.weight`, a copy of the embedding ($50{,}331{,}648$ values); the importer checks the copy and does not load it.

The file is fp32 ($4$ bytes per value), 5.16 GiB with the copy. **The streaming loader** builds the model directly in the target dtype and reads one tensor at a time. **Derived**, memory the process owns: the model (4.97 GiB in fp32, 2.49 in bf16) plus the held `lm_head` copy and the tensor being read, 192 MiB each at most: **5.35 GiB** in fp32 (2.86 as an upper bound in bf16). **Measured** later with the real weights (macOS `time -l`, peak memory footprint, 2026-12-07; journal 068): streaming fp32 **5.36 GiB** (5,755,753,296 B), streaming bf16 **2.77 GiB** (2,973,666,184 B); the old order (an fp32 model first, then `.to(bf16)`) 5.34 GiB in fp32 (5,729,805,024 B) and **5.9-6.2 GiB** in bf16 (6,315,775,160 and 6,644,553,128 B). The saving exists only when the target is narrower than fp32. The file is memory-mapped, never copied, so its 5.16 GiB is not in the footprint; resident size, which counts mapped pages, reads 10.5 GiB in every case and is not the right measure. (I first derived the old loader as $5.16 + 4.97 = 10.13$ GiB by adding the file; that was wrong.)

## Symbols

| Symbol | Meaning |
|---|---|
| $s$ | attention scale (`attention_scale`), default $1/\sqrt{d_h}$ |
| $d_h$ | head width, $d/n_{\text{heads}}$ |
| $r$ | residual multiplier (`residual_multiplier`) |
| $m$ | embedding multiplier (`embedding_multiplier`) |
| $s_\ell$ | logits scaling (`logits_scaling`), logits are divided by it |
| $E,\ k$ | routed experts, experts per token |
| $d,\ d_{ff}$ | model width, per-expert hidden width |
| $V,\ L$ | vocabulary size, layers |

## Questions that might come to mind

**Why would a model author set the attention scale to 1/64?** It is a hyperparameter in the model's config, so it was fixed when the weights were trained; inference must use the same value. I have not read IBM's reason for choosing it. Part 1 shows it is a temperature eight times higher than the default.

**Does `logits_scaling` matter if greedy decoding ignores it?** For sampling and for any probability or perplexity: yes. The same weights sampled at temperature 1 with and without it give different tokens.

**Why does the embedding multiplier survive the norm?** It does not survive the *first* norm's output, but the residual stream is never normalised in place: sublayer outputs are added to the raw stream. Part 3.

**Is the split exact?** It copies rows, so yes: no arithmetic. The only arithmetic difference between Hugging Face's one big matmul and our two is the order of floating-point additions, which the logit comparison bounds at $10^{-4}$ in fp32.

## Sources

- IBM, [Granite 3.0 Language Models](https://github.com/ibm-granite/granite-3.0-language-models/blob/main/paper.pdf) (the link given on the [model card](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base)).
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (SwiGLU).
- Su et al., [RoFormer](https://arxiv.org/abs/2104.09864) (rotary position embedding).
- `transformers` 5.24.1, `models/granitemoe/modeling_granitemoe.py`: `GraniteMoeTopKRouter`, `GraniteMoeExperts`, `GraniteMoeDecoderLayer`.

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [065 Half precision at inference](065-half-precision.md) · next: [069 MoE inference on real routing](069-real-moe-inference.md) →

**This doc adds to the architecture:** Granite-3.0 MoE's four scalars on small numbers (an attention scale of 1/64 against 1/8 as a softmax temperature: weights (0.504999, 0.306297, 0.188704) against (0.981647, 0.017979, 0.000373); the residual multiplier; why RMSNorm does not erase the embedding multiplier; a logits scaling that greedy decoding cannot see), the fused expert tensor split on a two-expert example, why softmax over the top-k logits equals the renormalised top-k, and the loader's memory (5.35 GiB derived, 5.36 measured; a bf16 target 2.77 GiB against 5.9-6.2 for an fp32 model first). (Code: `qwenmoe/infer/hf_import.py, qwenmoe/model/attention.py, qwenmoe/model/block.py, qwenmoe/model/transformer.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Real MoE import: Granite's four scalars, fused experts split, streaming loader | [067 · Part 1 — The attention scale is a softmax tempera...](067-granite-import.md#part-1--the-attention-scale-is-a-softmax-temperature-hand-then-computed) | [journal 067](../../../journey_of_a_model/inference-engineering/067-importing-granite-moe.md) | [`qwenmoe/infer/hf_import.py:200`](../../../qwenmoe/infer/hf_import.py#L200) |

**Verified by:** [`verify_067_granite_import.py`](verify_067_granite_import.py) (`uv run python docs/math/inference-engineering/verify_067_granite_import.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 062's router and 052's importer**; every number runs live on the CPU against the real modules; the parameter counts are DERIVED from `config.json` (journal 066), nothing was downloaded. See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-065). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["067 · Importing a real mixture-of-experts"]
    DESC["<b>What this doc adds:</b><br/>Granite-3.0 MoE's four scalars on small numbers (an<br/>attention scale of 1/64 against 1/8 as a softmax<br/>temperature: weights (0.504999, 0.306297, 0.188704)<br/>against (0.981647, 0.017979, 0.000373); the residual<br/>multiplier; why RMSNorm does not erase the embedding<br/>multiplier; a logits scaling that greedy decoding cannot<br/>see), the fused expert tensor split on a two-expert<br/>example, why softmax over the top-k logits equals the<br/>renormalised top-k, and the loader's memory (5.35 GiB<br/>derived, 5.36 measured; a bf16 target 2.77 GiB against<br/>5.9-6.2 for an fp32 model first)"]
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
  class CAP,STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX,SPEC,QUANT,MOEINF,SERVE,HALF inference
  class GRANITE cur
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
| **▶** | [067 Importing a real mixture-of-experts](067-granite-import.md) | [journal](../../../journey_of_a_model/inference-engineering/067-importing-granite-moe.md) | Granite-3.0 MoE's four scalars on small numbers (an attention scale of 1/64 against 1/8 as a softmax temperature: weights (0.504999, 0.306297, 0.188704) against (0.981647, 0.017979, 0.000373); the residual multiplier; why RMSNorm does not erase the embedding multiplier; a logits scaling that greedy decoding cannot see), the fused expert tensor split on a two-expert example, why softmax over the top-k logits equals the renormalised top-k, and the loader's memory (5.35 GiB derived, 5.36 measured; a bf16 target 2.77 GiB against 5.9-6.2 for an fp32 model first) |

<!-- arch-evolution:end -->
