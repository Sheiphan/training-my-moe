# 062 — Mixture-of-Experts at inference: the bytes a step reads, the imbalance of the load, and what the busiest expert costs

**Companion to** [journal 062](../../../journey_of_a_model/inference-engineering/062-moe-inference.md). Every number below is
reproduced by [`verify_062_moe_inference.py`](verify_062_moe_inference.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1–5) |
| **COMPUTED** | A deterministic run of the real `moe_stats`, `ep_model`, `dispatch_batched`, `dispatch_gather` and a tiny real MoE layer |
| **ESTIMATED** | Arithmetic on measured loads and on **assumed** link numbers, not a run: every expert-parallel figure (Parts 4 and 6e) and the gather path's byte copy (Part 5). No multi-device run exists in this repo |
| **MEASURED** | 2026-11-26, one laptop (MPS, torch 2.13.0, fp32), `scripts/bench_moe.py` on our 300M checkpoint (step 1,231 of a planned 610,351: a barely trained router). Counts of experts and loads do not depend on timing; every time does, and says so (Part 6) |

## Part 1 — How many experts does a batch touch? (HAND, then COMPUTED)

**The claim under test.** "A Mixture-of-Experts model is cheap at inference" is a statement about **FLOPs** (floating-point operations): a token runs through only $k$ of the $N$ experts. It is not automatically a statement about
**bytes**. A decode step needs the weights of every expert that *any* token in the batch chose, and reading weights is what decode spends its time on (math doc 047).

**The smallest case, by hand.** $N=4$ experts, $k=2$, a batch of $T=2$ tokens, each token picking one of the $\binom42=6$ pairs of experts uniformly: $6\times6=36$ equally likely outcomes.

| outcome | how many | distinct experts touched |
|---|---|---|
| both tokens pick the same pair | 6 | 2 |
| the two pairs share exactly one expert (each pair shares one with 4 of the other 5) | $6\times4=24$ | 3 |
| the pairs are disjoint (each pair is disjoint from exactly 1 other) | 6 | 4 |

Mean $=(6\cdot2+24\cdot3+6\cdot4)/36=3.0$; variance $=(6\cdot4+24\cdot9+6\cdot16)/36-3^2=0.3333$, standard deviation $0.5774$.

**The closed form.** By linearity of expectation, $E[\text{touched}]=\sum_e P(e\text{ is touched})$. A single token's pair misses expert $e$ with probability $1-k/N$; all $T$ tokens miss it with $(1-k/N)^T$ (tokens independent). So

$$E[\text{touched}]=N\left(1-\left(1-\frac kN\right)^T\right).$$

For $N=4,k=2,T=2$: $4(1-(1/2)^2)=3$. ✓ (COMPUTED: `moe_stats.expected_touched_uniform`, and `binomial_sd_of_touched` gives 0.5774.)

**Our model** ($N=8$, $k=2$, uniform routing): $E=8\,(1-(3/4)^T)$.

| tokens $T$ | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| distinct experts per layer | **2.000** | 3.500 | 5.469 | **7.199** | 7.920 | 7.999 | 8.000 |
| standard deviation | 0 | 0.567 | 0.858 | 0.734 | 0.276 | 0.028 | 0 |

One token touches exactly $k$; eight tokens touch about 7.2 of 8; by 32 tokens a layer reads all its experts.

## Part 2 — Bytes a decode step reads, against a dense model of equal active parameters (HAND, then COMPUTED)

One routed expert (SwiGLU) has gate, up and down matrices: $3\times768\times1536=3{,}538{,}944$ weights $=14.16$ MB in fp32. Every token passes through $54{,}343{,}424$ weights regardless of routing (attention, the shared expert, norms, the head), so
the **active** parameters are $54{,}343{,}424+10\cdot2\cdot3{,}538{,}944=125{,}122{,}304$, or 500.5 MB in fp32. A **dense** model with that many parameters reads all 500.5 MB every step. Our MoE reads

$$\text{bytes}(T)=\big(\text{dense\_read}+L\cdot E[\text{touched}(T)]\cdot\text{per\_expert}\big)\times4,$$

| tokens $T$ | experts per layer | MB read | × the dense-equal 500.5 MB |
|---|---|---|---|
| 1 | 2.000 | 500.5 | **×1.000** |
| 2 | 3.500 | 712.8 | ×1.424 |
| 4 | 5.469 | 991.5 | ×1.981 |
| 8 | 7.199 | 1,236.5 | **×2.471** |
| 16 | 7.920 | 1,338.5 | ×2.674 |
| 32 | 7.999 | 1,349.7 | ×2.697 |
| 64 | 8.000 | 1,349.8 | ×2.697 |

At one token the MoE reads *exactly* what a dense model of the same active size reads: the benefit is real there. Each added token adds experts, up to the ceiling total/active $=1349.8/500.5=2.697$, the whole model. **FLOPs per token never move with
the batch; bytes per step grow up to 2.70×.** (A bandwidth-bound decode step therefore costs more per token at small batches than a dense model's, and converges to it as the batch grows, because the weights are then shared by many tokens.)

## Part 3 — The imbalance factor, and why a perfect router is uneven at a small batch (HAND, then COMPUTED)

$$\text{imbalance}=\frac{\max_e \text{load}_e}{\text{mean}_e\ \text{load}_e},$$

the mean over **all** $N$ experts, those with no tokens included. 1.0 is perfectly even; $N$ means one expert got everything.

**One token.** Loads are $k$ ones and $N-k$ zeros: max $1$, mean $k/N$, so the factor is exactly $N/k=4.0$ for *any* router, perfect or not.

**Two tokens, four experts** (the 36 outcomes of Part 1): the same pair gives loads $(2,2,0,0)$, factor $2$ (6 outcomes); pairs sharing one expert give $(2,1,1,0)$, factor $2$ (24); disjoint pairs give $(1,1,1,1)$, factor $1$ (6). Mean $=(30\cdot2+6\cdot1)/36=1.8333$.
A seeded Monte Carlo of the same router gives 1.8355 (40,000 trials).

**Our $N=8,k=2$, a router with no skew at all** (Monte Carlo, 20,000 batches, seed 0):

| tokens $T$ | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 8,192 |
|---|---|---|---|---|---|---|---|---|
| imbalance by chance | 4.000 | 2.936 | 2.408 | **1.981** | 1.688 | 1.483 | 1.338 | **1.028** |

So a measured factor of 2 at a batch of 8 is mostly sample size. Skew has to be read against this table, not against 1.0.

## Part 4 — Expert parallelism: volume, latency and the straggler (HAND, then COMPUTED; every output ESTIMATED)

$G$ devices hold $N/G$ experts each, contiguously. Attention is data-parallel, so each device holds some of the batch's tokens. A (token, expert) **pair** whose expert is on another device is **sent** there (the **dispatch**) and its result **sent back**
(the **combine**): $d\cdot b$ bytes each way ($d$ the width, $b$ bytes per element). If experts sit on uniformly random devices, a fraction $(G-1)/G$ of the $P$ pairs cross a link:

$$\text{bytes per direction}=P\,\frac{G-1}{G}\,d\,b,\qquad\text{per device: }\tfrac1G\text{ of that}.$$

A device's expert FFN takes $\max(\text{compute},\text{weight read})$: its pairs × FLOPs ÷ peak, or its touched experts × bytes ÷ memory bandwidth (the roofline). The layer waits for the **slowest** device, so its time is the *maximum* over devices.
The cost of imbalance is that maximum divided by the maximum of the same work spread evenly: the **straggler slowdown**.

**A case by hand.** 8 experts on 2 devices; the step's 8 pairs all landed on experts 0 and 1 (loads 6 and 2). Take $d=1000$, 2-byte elements, a 1 MB/s link with 1 ms latency, $10^6$ FLOPs per pair, $10^9$ FLOP/s peak, $10^6$ bytes per expert, $10^9$ B/s memory.

- device loads $[8,0]$; imbalance $8/4=2.0$; touched $[2,0]$.
- dispatch per device: $8\times\tfrac12\times2000/2=4000$ bytes; $4000/10^6=4$ ms $+1$ ms latency $=5$ ms; two directions: **10 ms**.
- device 0: $\max(8\cdot10^6/10^9=8\text{ ms},\ 2\cdot10^6/10^9=2\text{ ms})=8$ ms; device 1: 0. The layer waits for **8 ms**.
- the same 8 pairs spread evenly: 4 per device, 1 touched expert: $\max(4,1)=4$ ms. Straggler slowdown $8/4=\mathbf{2.0}$; layer time $10+8=18$ ms.

`ep_model.estimate_layer` gives every one of those numbers.

**One token (a decode step at batch 1), bandwidth-bound.** The token's two experts are on the same device with probability $P_{\text{same}}=G\binom{N/G}{2}/\binom N2$, else on two. Both on one device: that device reads 2 experts while an even spread would have each
read $k/G=2/G$: slowdown $G$. On two devices: each reads 1: slowdown $G/2$. So

$$E[\text{slowdown}]=P_{\text{same}}\,G+(1-P_{\text{same}})\tfrac G2=\tfrac G2\,(1+P_{\text{same}}).$$

| $G$ | $P_{\text{same}}$ | $(G/2)(1+P_{\text{same}})$ | enumerated over all 28 expert pairs through `ep_model` |
|---|---|---|---|
| 2 | $2\binom42/28=0.4286$ | **1.4286** | 1.4286 |
| 4 | $4\binom22/28=0.1429$ | **2.2857** | 2.2857 |
| 8 | 0 | **4.0000** | 4.0000 |

**What the all-to-all costs at decode: the payload is tiny.** At $T=8$ tokens, $G=8$: 16 pairs, 5,376 bytes per device per direction, **0.108 µs at 50 GB/s**, against an *assumed* 10 µs latency per direction. At $T=64$: 0.860 µs. The bandwidth term only
equals the latency term at 1,488 pairs (744 tokens) for $G=8$ at 50 GB/s. So at decode the link's *latency*, not its bandwidth, sets the all-to-all — and the latency here is a number I assumed.

## Part 5 — The gather path: what it copies (HAND arithmetic, ESTIMATED; then COMPUTED equality)

`dispatch_batched` sorts the $P=Tk$ pairs, builds a padded $(K,G)$ grid and runs three batched matmuls over the $K$ distinct experts. `dispatch_gather` makes each **pair** a row of a batched matmul: its token against its expert. The $K$ distinct
experts' weights are stacked once; if any pair shares an expert, the stack is **indexed per pair**, which **copies $P-K$ experts' weights** (3 matrices each, 14.16 MB). If every pair has its own expert (always true for $T=1$) nothing is copied; the pairs are only
reordered to match the stack.

| $T$ | pairs $P$ | distinct $K$ (uniform) | copied experts $P-K$ | extra MB per layer (fp32) |
|---|---|---|---|---|
| 1 | 2 | 2.00 | 0.00 | 0.0 |
| 2 | 4 | 3.50 | 0.50 | 7.1 |
| 4 | 8 | 5.47 | 2.53 | 35.8 |
| 8 | 16 | 7.20 | 8.80 | 124.6 |
| 16 | 32 | 7.92 | 24.08 | 340.9 |

So the gather path can only win where there is no copy and no sort to save: at $T=1$. **COMPUTED:** on a tiny real MoE layer it equals the grid path *exactly* at $T=1$ and to $7.6\times10^{-6}$ up to $T=17$ (different matmul shapes, different float rounding).

## Part 6 — Measured on our 300M checkpoint (MEASURED; the expert-parallel figures ESTIMATED)

One laptop (MPS, torch 2.13.0, fp32). The checkpoint is **step 1,231 of a planned 610,351 (5.0M tokens)**: its router is barely trained, so its routing is *not* what a converged model's would be. **Decode:** $B$ requests of 32 prompt tokens (from held-out
text), 48 new greedy tokens each, three repetitions; only the forwards that saw exactly $B$ tokens are kept (1,410 layer-forwards behind each row). **Long run:** 32 windows × 256 held-out tokens, teacher-forced.

### (a) Distinct experts touched per layer per decode step

| $B$ | measured | uniform (sd) | shortfall | with the measured expert popularity |
|---|---|---|---|---|
| 1 | 2.000 | 2.000 (0) | 0 | 2.000 |
| 2 | 3.421 | 3.500 (0.57) | 0.079 (2.3%) | 3.481 |
| 4 | 5.296 | 5.469 (0.86) | 0.172 (3.2%) | 5.406 |
| 8 | **6.925** | 7.199 (0.73) | 0.274 (3.8%) | 7.109 |
| 16 | 7.826 | 7.920 (0.28) | 0.094 (1.2%) | 7.879 |
| 32 | 7.977 | 7.999 (0.03) | 0.022 (0.3%) | 7.997 |
| 64 | 8.000 | 8.000 | 0 | 8.000 |

Real routing touches **slightly fewer** experts than uniform routing (by up to 3.8%), because experts are not equally popular and a sequence's consecutive tokens route alike. Using each expert's long-run share $s_e$ (the probability a token's set contains $e$ is $k\,s_e$),
the prediction $\sum_e[1-(1-ks_e)^T]$ is closer to the measurement than the uniform one at $B=2,4,8$ but does not close the gap: it assumes independent tokens, and the tokens of one sequence are not. **The curve is the uniform one to within 4%.**

### (b) Bytes a decode step really reads (fp32)

| $B$ | MB read | × dense-equal (500.5 MB) | uniform routing would give |
|---|---|---|---|
| 1 | 500.5 | **×1.00** | ×1.00 |
| 2 | 701.6 | ×1.40 | ×1.42 |
| 4 | 967.1 | ×1.93 | ×1.98 |
| 8 | 1,197.6 | **×2.39** | ×2.47 |
| 16 | 1,325.1 | ×2.65 | ×2.67 |
| 32 | 1,346.6 | ×2.69 | ×2.70 |
| 64 | 1,349.8 | ×2.70 | ×2.70 |

**At $B=1$ an MoE reads what a dense model of equal active parameters reads; at $B=8$ about 2.4 times as much; by $B=32$ every expert** (the whole 1,350 MB). "MoE is cheap at inference" holds for FLOPs at every batch size and for bytes only at $B=1$.

### (c) The imbalance factor against what a uniform router shows by chance

| $B$ | measured | uniform router | gap |
|---|---|---|---|
| 1 | 4.000 | 4.000 | 0 |
| 2 | 2.991 | 2.936 | +0.056 |
| 4 | 2.521 | 2.408 | +0.113 |
| 8 | 2.160 | 1.981 | +0.179 |
| 16 | 1.871 | 1.688 | +0.183 |
| 32 | 1.745 | 1.483 | +0.262 |
| 64 | 1.647 | 1.338 | **+0.308** |

The measured factor is at or above the uniform one at every batch size, and **the gap grows with the batch**: that is the router's skew, which sample size cannot explain.

### (d) Long run: 8,192 held-out tokens per layer

Imbalance per layer: 1.216, 1.417, **1.667**, 1.427, 1.289, 1.228, 1.209, 1.235, 1.373, 1.308 — mean **1.337**. The busiest expert of any layer takes 0.208 of the pairs, the least-used 0.077 (uniform: 0.125). A router with no skew would give 1.028 at this many tokens
(Part 3), so the 1.337 is **real skew of an under-trained router**, not noise. A converged, load-balanced model would very likely be flatter; I did not measure one.

### (e) Expert parallelism, ESTIMATED from those loads

*Assumed:* link 50 GB/s (also 400), 10 µs latency per direction. *This laptop's:* memory bandwidth 213.4 GB/s, peak 6.81 TFLOP/s. Slowdown of the expert part of a decode step from the busiest device setting the pace (measured loads / a uniform router's loads):

| $G$ | $B=1$ | $B=2$ | $B=4$ | $B=8$ | $B=16$ | $B=32$ |
|---|---|---|---|---|---|---|
| 2 | ×1.48 / ×1.43 | ×1.33 / ×1.34 | ×1.20 / ×1.20 | ×1.11 / ×1.09 | ×1.02 / ×1.01 | ×1.00 / ×1.00 |
| 4 | ×2.31 / ×2.29 | ×1.86 / ×1.84 | ×1.52 / ×1.47 | ×1.17 / ×1.13 | ×1.03 / ×1.01 | ×1.00 / ×1.00 |
| 8 | ×4.00 / ×4.00 | ×2.44 / ×2.36 | ×1.57 / ×1.48 | ×1.17 / ×1.12 | ×1.03 / ×1.01 | ×1.00 / ×1.00 |

At one token the answer is the Part 4 arithmetic (×1.43, ×2.29, ×4.00 for a uniform router; measured ×1.48, ×2.31, ×4.00); it falls to ×1.0 by $B=32$ as every device touches all its experts. The measured router costs a little more than a uniform one at $B=4$–$8$.
**The link bandwidth hardly matters:** the all-to-all takes 20.06 µs at 50 GB/s and 20.01 µs at 400 GB/s at $B=1$, $G=2$ (20.03 and 20.00 at $G=8$), because it is almost entirely the *assumed* 2 × 10 µs latency. Its share of a layer is 18–23% at $B=1$ and 8–24% at $B=32$ (over $G=2,4,8$), set by
that assumption, so **that share is not a finding**. **Long run** (8,192 tokens per layer, compute-bound): the straggler slowdown equals the device imbalance, **×1.055, ×1.196, ×1.337** for $G=2,4,8$; at $G=8$ a device is one expert, so it is the 1.337 of (d).

### (f) One MoE layer (the middle one, real hidden states): grid path against gather path

| $T$ | batched ms | gather ms | gather ÷ batched | distinct experts |
|---|---|---|---|---|
| 1 | 1.857 | 1.228 | **0.66** | 2 |
| 2 | 2.086 | 2.815 | 1.35 | 3 |
| 4 | 2.341 | 4.508 | 1.93 | 4 |
| 8 | 2.880 | 10.819 | 3.76 | 7 |
| 16 | 3.576 | 20.908 | 5.85 | 8 |
| 32 | 4.138 | 40.596 | 9.81 | 8 |
| 128 | 3.476 | 162.467 | 46.74 | 8 |

The gather path is faster **only at $T=1$** (×0.66) and slower from $T=2$. At $T=8$ the copy of 9 experts is 127 MB; reading and writing it again at 213 GB/s explains 1.2 ms of the 7.9 ms it costs more: **the bytes get the direction, not the size**. Batched matmuls of one row, $(P,1,d)\times(P,d,d_{ff})$,
are poorly shaped for this device; I did not separate that from the copy. (The batched path's own time barely moves from $T=16$ to $T=128$ (3.6 ms to 3.5 ms): it is dominated by fixed per-call cost, consistent with math doc 049's finding that this device is host-bound.)

### (g) The engine, decode tokens per second, `moe_gather_threshold` off → 17

| $B$ | run A, off → on | run B (5 reps), off → on | greedy tokens identical |
|---|---|---|---|
| 1 | 30.3 → 38.2 (×1.26) | 30.9 → 38.6 (**×1.25**) | 1/1 |
| 2 | 29.1 → 38.5 (×1.32) *(baseline noise: runs differ by 90%)* | 55.6 → 54.0 (**×0.97**) | 2/2 |
| 3 | | 78.4 → 49.3 (×0.63) | 3/3 |
| 4 | 77.0 → 40.4 (×0.52) | 90.1 → 50.2 (×0.56) | 4/4 |
| 8 | 140.1 → 59.4 (×0.42) | | 8/8 |
| 16 | 263.6 → 62.1 (×0.24) | | 16/16 |

Run B was repeated because run A's $B=2$ baseline was noise (its three runs differ by 90%). **At $B=1$ the gather path is about 25% faster**, and the layer measurement explains it: a step takes 32.3 ms plain and 25.9 ms with gather, **6.4 ms saved**, and the layer measurement
× 10 layers predicts 6.3 ms. At $B=2$ the engine is level (×0.97) where the layer measurement predicts +7.3 ms: **not reconciled** (the layer was timed on two adjacent tokens of one window; the engine's rows are different sequences); I did not chase it. From $B=3$ it loses, and the
loss grows with $B$. Greedy tokens are identical in every run.

### Part B — Qwen3-1.7B is dense

Qwen3-1.7B has no experts, so it is the comparator and needs no run: it reads all its weights at every batch size, 6,882 MB per step (math doc 061) at $B=1$ and at $B=64$ alike. Our MoE reads 500 MB to 1,350 MB: **less than the dense model at every batch size,
and ×1.00 to ×2.70 of *its own* active parameters' bytes.** The MoE's byte advantage over a dense model of the same *total* size is real and large; the advantage over a dense model of the same *active* size exists only at batch 1.

### Summary

| | what was measured | verdict |
|---|---|---|
| experts touched | $B=8$: 6.9 of 8 per layer | within 4% of uniform (a little fewer) |
| bytes read | ×1.00 at $B=1$, ×2.39 at $B=8$, ×2.70 from $B=32$ vs a dense model of equal active size | the byte advantage is only at batch 1 |
| imbalance | long-run 1.337 against 1.028 for a skew-free router; the gap to uniform grows with $B$ | an under-trained router's real skew |
| expert-parallel straggler (ESTIMATED) | ×1.48 / ×2.31 / ×4.00 at $B=1$ for $G=2/4/8$; ×1.0 by $B=32$; long-run ×1.06 / ×1.20 / ×1.34 | large only at tiny batches |
| gather path | ×1.25 faster at $B=1$, level at 2, ×0.56–0.24 slower at 4–16 | useful for exactly one token per step |

## Sources

- Shazeer et al., [*Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*](https://arxiv.org/abs/1701.06538) (2017): top-$k$ gating over many experts.
- Lepikhin et al., [*GShard*](https://arxiv.org/abs/2006.16668) (2020): sharding experts across devices with all-to-all dispatch; top-2 routing.
- Fedus, Zoph, Shazeer, [*Switch Transformers*](https://arxiv.org/abs/2101.03961) (2021): top-1 routing and the load-balancing loss.
- Rajbhandari et al., [*DeepSpeed-MoE*](https://arxiv.org/abs/2201.05596) (2022): MoE inference systems, expert parallelism at inference.
- Dai et al., [*DeepSeekMoE*](https://arxiv.org/abs/2401.06066) (2024): fine-grained and shared experts, the architecture this repo's MoE follows.

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [061 Quantization](061-quantization.md) · next: [063 The serving surface](063-serving-surface.md) →

**This doc adds to the architecture:** the distinct experts a batch touches (enumerated, then the closed form), the bytes a step reads against a dense model of equal active size, the imbalance factor and why a perfect router is uneven at a small batch, expert-parallel volume and the straggler worked by hand (and for every one-token case), and what the gather path copies. (Code: `qwenmoe/infer/moe_stats.py, qwenmoe/infer/ep_model.py, qwenmoe/model/moe.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| MoE at inference: experts touched, imbalance, expert-parallel straggler, gather path | [062 · Part 1 — How many experts does a batch touch? (HA...](062-moe-inference.md#part-1--how-many-experts-does-a-batch-touch-hand-then-computed) | [journal 062](../../../journey_of_a_model/inference-engineering/062-moe-inference.md) | [`qwenmoe/infer/moe_stats.py:38`](../../../qwenmoe/infer/moe_stats.py#L38) |

**Verified by:** [`verify_062_moe_inference.py`](verify_062_moe_inference.py) (`uv run python docs/math/inference-engineering/verify_062_moe_inference.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 047's roofline, 005's MoE layer and 051's token mask**; Part A is `SCALE_300M` (the only MoE model here, step 1,231, an under-trained router), Part B is Qwen3-1.7B (052; dense: the comparator). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-063). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["062 · MoE at inference"]
    DESC["<b>What this doc adds:</b><br/>the distinct experts a batch touches (enumerated, then the<br/>closed form), the bytes a step reads against a dense model<br/>of equal active size, the imbalance factor and why a<br/>perfect router is uneven at a small batch, expert-parallel<br/>volume and the straggler worked by hand (and for every<br/>one-token case), and what the gather path copies"]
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
  class STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX,SPEC,QUANT inference
  class MOEINF cur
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
| **▶** | [062 MoE at inference](062-moe-inference.md) | [journal](../../../journey_of_a_model/inference-engineering/062-moe-inference.md) | the distinct experts a batch touches (enumerated, then the closed form), the bytes a step reads against a dense model of equal active size, the imbalance factor and why a perfect router is uneven at a small batch, expert-parallel volume and the straggler worked by hand (and for every one-token case), and what the gather path copies |

<!-- arch-evolution:end -->
