# 061 — Quantization: fewer bytes per weight, a bound on what it costs, and why it did not make decoding faster

**Companion to** [journal 061](../../../journey_of_a_model/inference-engineering/061-quantization.md). Every number below is
reproduced by [`verify_061_quantization.py`](verify_061_quantization.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1–3, 5, 7) |
| **COMPUTED** | A deterministic run of the real `quantize_weight`, `dequantize_weight`, `pack_int4`, `QuantLinear`, `quantize_model` and `quantize_rows_int8` (Parts 1–5) |
| **ESTIMATED** | Arithmetic from the roofline and a stated assumption, not a run (Part 6) |
| **MEASURED** | 2026-11-26, one laptop (MPS, torch 2.13.0), `scripts/quantize.py`. Perplexity, top-1 agreement, byte counts and router flips do not depend on timing; every time does, and says so (Part 8) |

## Part 1 — Four weights, by hand (HAND, then COMPUTED)

**The problem it attacks.** A decode step reads every weight once to make one token per request (math doc 049), so the bytes stored per weight set the floor on a step's time. **Weight-only quantization** stores each weight in
fewer bits and turns it back into a full-precision number when it is used. "Weight-only" means the activations (the numbers flowing through the model) stay in full precision.

**The scheme (symmetric, per group).** Cut each row of a weight matrix into **groups** of $g$ consecutive input features. For one group of weights $w_1\dots w_g$:

$$s=\frac{\max_i|w_i|}{q_{\max}},\qquad q_i=\operatorname{round}\!\left(\frac{w_i}{s}\right),\qquad \hat w_i=q_i\,s,$$

with $q_{\max}=127$ for int8 and $7$ for int4 (the codes $-q_{\max}\dots q_{\max}$ are used; the one extra int4 code, $-8$, is not). $s$ is the **scale** (the size of one step), $q_i$ the **code** that is stored, $\hat w_i$ what is read back.
The largest weight lands exactly on $\pm q_{\max}$, so nothing is clipped. "Symmetric" means zero is a code: no offset is stored.

**Worked example.** One group of four weights, $w=(0.9,\,-1.0,\,0.3,\,0.55)$; $\max|w|=1$ so $s=1/q_{\max}$.

| | $w$ | $w/s$ | $q$ | $\hat w=q\,s$ | $|w-\hat w|$ |
|---|---|---|---|---|---|
| **int8** ($s=1/127=0.007874$) | +0.90 | +114.3000 | +114 | +0.897638 | 0.002362 |
| | −1.00 | −127.0000 | −127 | −1.000000 | 0.000000 |
| | +0.30 | +38.1000 | +38 | +0.299213 | 0.000787 |
| | +0.55 | +69.8500 | +70 | +0.551181 | 0.001181 |
| **int4** ($s=1/7=0.142857$) | +0.90 | +6.3000 | +6 | +0.857143 | 0.042857 |
| | −1.00 | −7.0000 | −7 | −1.000000 | 0.000000 |
| | +0.30 | +2.1000 | +2 | +0.285714 | 0.014286 |
| | +0.55 | +3.8500 | +4 | +0.571429 | 0.021429 |

The largest error is 0.002362 at int8 (half a step is 0.003937) and 0.042857 at int4 (half a step is 0.071429). The example avoids values within 0.1 of a rounding tie on purpose: a value exactly halfway between two codes
(such as 0.5 at $q_{\max}=7$, where $0.5\times7=3.5$) rounds up or down depending on how $1/7$ is represented in floating point. The error bound below holds either way, but a hand example should not depend on it.
(I first wrote this example with 0.5 and 0.25 in it, and the test failed: float32 gave 3, float64 gave 4. The values above replaced them.)

**COMPUTED.** `quantize_weight` with a float32 scale gives the same codes, the same scale and the same read-back as the table. With the **fp16** scale the engine stores (a 16-bit float cannot hold $1/127$ exactly) the stored scale is
$0.00787354$ for int8 and $0.14282227$ for int4; the codes are the same four numbers, and the largest error is $0.002417$ and $0.043066$, still under half of the *stored* scale ($0.003937$, $0.071411$). The codes are computed from the
stored scale, not the exact one, so the bound is stated for the scale the dequantizer really uses.

```mermaid
flowchart LR
    W["group of g weights<br/>0.9 -1.0 0.3 0.55"] --> S["scale s = max|w| / q_max<br/>1/127 or 1/7"]
    W --> Q["codes q = round(w / s)<br/>114 -127 38 70"]
    S --> ST[("stored: codes + one fp16 scale per group")]
    Q --> ST
    ST --> D["read back w^ = q * s<br/>(each within s/2 of w)"]
    D --> M["F.linear(x, w^)<br/>dequantize-then-matmul"]
```

## Part 2 — The half-step bound, and that it is nearly reached (HAND proof, COMPUTED check)

**Claim.** For every weight in a group, $|w_i-\hat w_i|\le s/2$.

**Proof.** $s>0$ and $q_i=\operatorname{round}(w_i/s)$. Rounding a real number to the nearest integer moves it by at most $1/2$, so $|w_i/s-q_i|\le 1/2$; multiplying by $s$ gives $|w_i-q_is|\le s/2$. The clamp to $[-q_{\max},q_{\max}]$ never
fires: $|w_i|\le\max|w|=q_{\max}s$, so $|w_i/s|\le q_{\max}$ and the rounded value cannot exceed $q_{\max}$. (With the scale rounded to fp16 a value can land a hair above $q_{\max}$; the clamp then moves it by at most
$q_{\max}2^{-11}$ steps, about 0.06 of a step at int8, far less than a half.) $\blacksquare$

**It is tight.** The bound is reached when a weight sits exactly halfway between two codes. Over 100,000 random weights (float32 scales) the largest ratio error ÷ (s/2) is **0.999961** (int8, groups of 100), **0.999983** (int4, 100),
**0.999991** (int8, 20) and **0.999994** (int4, 20): the bound holds and no rule that rounds to a grid of this step could do much better. Every group's largest value used the top code ($127$ or $7$).

## Part 3 — Two int4 values in one byte (HAND, then COMPUTED)

An int4 code is $-8\dots7$; store $c+8\in0\dots15$, one **nibble** (4 bits). Put the even-indexed element of a pair in the low nibble and the odd-indexed one in the high nibble. For the pair $(3,-2)$: low nibble
$3+8=11=0\text{b}1011$, high nibble $-2+8=6=0\text{b}0110$, byte $=6\cdot16+11=107=0\text{b}01101011$. `pack_int4` gives 107 and `unpack_int4` returns $(3,-2)$. All $16\times16=256$ pairs pack to the 256 distinct byte values and
unpack to themselves: the map is a **bijection** (one-to-one and onto), so packing loses nothing and every nibble value, in both positions, round-trips.

## Part 4 — Bytes (HAND formula, COMPUTED against the real layer and the real converter)

**Bytes per weight.** A weight costs $b/8$ bytes for its code, plus its share of its group's scale, $z/g$ bytes ($z=2$ for an fp16 scale):

$$\text{bytes per weight}=\frac{b}{8}+\frac{z}{g}.$$

| bytes per weight (fp16 scales) | group 32 | group 64 | group 128 | per channel ($g=768$) |
|---|---|---|---|---|
| int8 | 1.06250 | **1.03125** | 1.01562 | 1.00260 |
| int4 | 0.56250 | **0.53125** | 0.51562 | 0.50260 |

fp32 is 4 bytes and bf16 2. At group 64: int8 is **×3.879** smaller than fp32 and ×1.939 than bf16; int4 is **×7.529** and ×3.765. `QuantLinear.nbytes` equals $\text{out}\times\text{in}\times$ this, exactly, for four settings.

**Whole model.** After conversion the model's bytes are (bytes before) − (the converted weights at full precision) + (the same weights quantized); the embedding table, norms, router and buffers are untouched. The formula
`predicted_bytes` reproduces the real converter's `bytes_after` **to the byte** on three tiny architectures (GQA with shared experts and a tied head, the same with an untied head, MLA), and, in Part 8, the bytes of the real loaded
checkpoints. A tied LM head is quantized as a separate copy: the embedding table (a lookup, not a matmul) stays in full precision, so the head's quantized bytes are *added* to the model, not swapped in.

**KV cache, int8.** One int8 per element and one fp16 scale per **row** — per (token, head) for keys and values, per token for MLA's latent and RoPE key: $2\,H\,(d+2)$ bytes per token per layer against $2\,H\,d\,e$ for $e$-byte elements.
Ours (10 layers, 4 KV heads, head dim 64): **20,480 B → 5,280 B** per token (×3.879; ×1.939 against bf16's 10,240). Qwen3-1.7B (28 layers, 8 KV heads, head dim 128): **229,376 B → 58,240 B** (×3.938; ×1.969 against bf16). 2,000
test rows, each scaled by its own max, have every error ≤ its row's $s/2$ (largest ratio 1.0000).

## Part 5 — How much error does that put on a matmul? (HAND, then COMPUTED)

Rounding error of one weight is roughly uniform on $[-s/2,\,s/2]$: variance $s^2/12$, so rms error $s/\sqrt{12}=0.2887\,s$. For Gaussian weights with standard deviation $\sigma$ whose group maximum is $a$ (about $2.3\sigma$ at $g=32$ to $2.8\sigma$ at $g=128$):

$$\frac{\text{rms error}}{\sigma}=\frac{a/\sigma}{q_{\max}\sqrt{12}}.$$

Weights drawn $\mathcal N(0,0.02^2)$, 512 × 4096, float32 scales:

| bits | group | $a/\sigma$ (mean group max) | predicted rms error ÷ σ | measured |
|---|---|---|---|---|
| 8 | 32 | 2.347 | 0.00533 | 0.00534 |
| 8 | 64 | 2.596 | 0.00590 | 0.00593 |
| 8 | 128 | 2.829 | 0.00643 | 0.00647 |
| 4 | 32 | 2.347 | 0.09679 | 0.09702 |
| 4 | 64 | 2.596 | 0.10708 | 0.10763 |
| 4 | 128 | 2.829 | 0.11668 | 0.11730 |

The prediction is within 1% (it uses the mean group maximum; the rms is dominated by groups with a larger one). Two lessons. **int4 has 18× the error of int8** ($127/7=18.14$; measured 18.16, 18.16, 18.14). **A smaller group has a smaller error**,
because the maximum of fewer values is smaller, so the step shrinks — and it costs bytes (Part 4). These are errors in *the weights* on idealised Gaussians; what they do to a trained model's outputs is a measurement (Part 8), and
the real answer is very different for a barely trained model and a trained one.

## Part 6 — Why decode can benefit and prefill cannot, and what dequantize-then-matmul does instead (HAND arithmetic, ESTIMATED)

A weight used for $n$ tokens does $2n$ FLOPs. A kernel that reads it stored at $b$ bytes does $2n/b$ FLOPs per byte read. This laptop measures 213.4 GB/s and 6.81 TFLOP/s (math doc 047), a **ridge** of 31.9 FLOP per byte:
above it a matmul is compute-bound and fewer bytes change nothing; below it it is bandwidth-bound and fewer bytes help. The tokens per weight at which they cross, $n^*=\text{ridge}\times b/2$:

| format | bytes per weight | FLOP/byte at $n=1$ | at 8 | at 64 | at 512 | $n^*$ |
|---|---|---|---|---|---|---|
| fp32 | 4.0000 | 0.50 | 4.00 | 32.00 | 256.00 | **64** |
| bf16 | 2.0000 | 1.00 | 8.00 | 64.00 | 512.00 | 32 |
| int8, g64 | 1.0312 | 1.94 | 15.52 | 124.12 | 992.97 | **16** |
| int4, g64 | 0.5312 | 3.76 | 30.12 | 240.94 | 1927.53 | **8** |

A decode step pushes $n=$ batch (1 to 16 here) tokens through each weight, far below $n^*$: **bandwidth-bound, so a fused low-precision kernel would help, up to the byte ratio**. A prefill pushes hundreds of tokens through: at or above
$n^*$, **compute-bound**, where fewer bytes change nothing. And quantization *lowers* $n^*$: at int4 a batch of 8 already saturates compute, so the benefit stops growing at small batches.

**What this repo's kernel does instead.** `QuantLinear.forward` is **dequantize-then-matmul**: read the stored weight ($b$ bytes), *write* a full fp32 weight (4 bytes), then `F.linear` *reads it again* (4 bytes): $b+8$ bytes per weight against the 4 an
fp32 matmul reads.

| | traffic per weight | if bandwidth-bound, speed vs fp32 |
|---|---|---|
| int8, g64 | 9.0312 B (2.26× the traffic) | **×0.443** |
| int4, g64 | 8.5312 B (2.13×) | **×0.469** |
| a *fused* kernel (not built) | 1.0312 / 0.5312 B | up to ×3.88 / ×7.53 |

So the design predicted "smaller, not faster", and Part 8 measures by how much. **ESTIMATED floor of one decode step of our model at batch 1** (top-2 of 8 experts per layer, uniform-routing assumption, weights only, fused kernel):
fp32 500.5 MB → 2.35 ms; bf16 250.2 MB → 1.17 ms; int8 129.0 MB → 0.60 ms; int4 66.5 MB → 0.31 ms at 213 GB/s. The measured step is tens of milliseconds, so on this laptop the step is not near its weight-bandwidth floor
(math doc 049: it is host-bound), which is a second reason a faster kernel would not show here.

## Part 7 — Why the router stays in full precision (HAND, then Part 8's measurement)

The router picks the top-$k$ of $n$ experts for a token from $n$ scores. Its choice changes when rounding noise swaps the $k$-th and the $(k{+}1)$-th scores. With rms noise $e$ on each score and a gap $\gamma$ between those two, the swap
happens when the difference of two noises ($\text{rms}=e\sqrt2$) exceeds $\gamma$: for a Gaussian approximation $P(\text{flip})=\operatorname{erfc}\!\big(\gamma/(2e)\big)$.

| gap $\gamma$ | $P(\text{swap})$ |
|---|---|
| $0.5\,e$ | 0.7237 |
| $1.0\,e$ | 0.4795 |
| $2.0\,e$ | 0.1573 |
| $4.0\,e$ | 0.0047 |

Nothing makes gaps large: routers are trained to use every expert, and the balancing losses push scores together. A swapped expert is a *different FFN* applied to that token, not a small perturbation of the output. The measured size of
the effect on our trained router is in Part 8(e).

## Part 8 — Measured (MEASURED)

One laptop (MPS, torch 2.13.0); `scripts/quantize.py`. Each variant is scored on the same 32 windows of 256 tokens (8,160 predictions); greedy continuations are 48 tokens from 8 prompts of 32; decode speed is the engine's, batch 1 and 8,
three runs per point (medians shown, every run kept in the verify script). **Ours** is the step-1,231 checkpoint of the 300M MoE — 5.0M tokens of a planned 2.5B, **far from converged** — scored on the held-out last 10% of its corpus.
**Qwen3-1.7B** (a fully trained dense model, 152k-token vocabulary) is scored on the middle 400,000 characters of the web-text file (not known to be held out; the *comparison* between variants is on identical windows).
A "variant" `w4-g32` is int4 weights with groups of 32, `pc` is one scale per output channel, `kv8` the int8 KV cache, `+` combines.

### (a) Bytes — the formula, against the real loaded models

| | fp32 | bf16 | int8 g64 | int4 g64 | int4 g32 | int4 per-channel |
|---|---|---|---|---|---|---|
| **ours**, weights | 1,349.8 MB | 674.9 MB | 360.8 MB (×3.74) | 192.1 MB (×7.03) | 202.7 MB (×6.66) | 182.3 MB (×7.40) |
| **Qwen3-1.7B**, weights | 6,882.3 MB | 3,441.2 MB | 3,019.4 MB (×2.28) | 2,159.2 MB (×3.19) | 2,212.9 MB (×3.11) | 2,106.8 MB (×3.27) |

`predicted_bytes` equals the measured bytes of **all 8 quantized variants of ours and all 7 of Qwen3, exactly**. (On ours it was off by 768 weights × bytes per weight until I used the checkpoint's real vocabulary, 4,097, not the 4,098
I had assumed: one row of the head. The doc's check caught it.) Qwen3 shrinks only ×2.28 at int8 because its fp32 **embedding table stays**: $151{,}936\times2048\times4=1{,}245$ MB, 18% of its fp32 bytes; ours keeps 12.6 MB. The KV
cache per token measured from real caches is 20,480 → 5,280 B (ours) and 229,376 → 58,240 B (Qwen3), the Part 4 formula.

### (b) Quality

**Ours (reference perplexity 97.799):**

| variant | ppl change | top-1 agrees | greedy continuations identical (of 8) | first divergence at token |
|---|---|---|---|---|
| bf16 | +0.02% | 0.986 | 3 | 3, 6, 12, 21, 35 |
| int8 g64 | **−0.05%** | 0.994 | 7 | 6 |
| int8 per-channel | −0.00% | 0.993 | 5 | 14, 16, 47 |
| int4 g64 | **+0.78%** | 0.932 | 3 | 2, 3, 10, 14, 15 |
| int4 g32 / g128 / per-channel | +0.68% / +0.59% / +0.76% | 0.934 / 0.928 / 0.918 | 1 / 2 / 2 | (as early as 2) |
| int8 KV only | +0.02% | 0.996 | 6 | 3, 32 |
| int8 + int8 KV / int4 + int8 KV | −0.01% / +0.76% | 0.994 / 0.932 | 6 / 2 | |

**Qwen3-1.7B (reference perplexity 17.163):**

| variant | ppl change | top-1 agrees | identical (of 8) | first divergence at token |
|---|---|---|---|---|
| bf16 | +0.27% | 0.977 | 3 | 2, 9, 9, 12, 25 |
| int8 g64 | **+0.67%** | 0.981 | 3 | 1, 9, 13, 24, 39 |
| int4 g64 | **+19.00%** | 0.762 | **0** | 0, 1, 1, 1, 1, 2, 3, 4 |
| int4 g32 / g128 / per-channel | **+15.4% / +22.0% / +72.9%** | 0.778 / 0.739 / 0.611 | 0 / 0 / 0 | within 9 tokens |
| int8 KV only | +0.80% | 0.944 | 2 | 10 to 25 |
| int8 + int8 KV | +1.39% | 0.938 | 3 | 1 to 13 |
| int4 + int8 KV | +20.42% | 0.756 | 0 | 0 to 4 |

*Correction (2026-11-27, [math doc 065](065-half-precision.md)): both bf16 rows above were measured with RoPE's frequencies also rounded to bf16, since fixed. Re-measured on the same windows: ours +0.02% (0.986), unchanged; Qwen3 **+0.20%** (0.977), not +0.27%. The first-divergence columns of those two rows were measured with the bug and are not updated.*

What this says. **A barely trained model is easy to quantize, a trained one is not.** Ours barely moves at int4 (+0.78%) even though int4 changes its top-1 token at 6.8% of positions: its distributions are flat (its top two tokens are
near ties), so swapping them costs little perplexity. Qwen3 int4 changes the top-1 token at 23.8% of positions and costs +19%, and **none of its eight greedy continuations survives past token 4**. On ours the group size does nothing
visible (+0.59% to +0.78%, inside the noise of a level); on Qwen3 it is decisive: **+15.4% / +19.0% / +22.0% at groups 32 / 64 / 128 and +72.9% with one scale per channel**, the Part 5 prediction (a smaller group has a smaller step) with
the stakes of a trained model. Part 5's Gaussians describe ours; Qwen3's weights have outliers a Gaussian does not. **bf16 is not free either**: greedy continuations stay identical for only 3 of 8 prompts on both models, as often as
int8 g64 does on Qwen3 and *less* often than int8 g64 does on ours (7 of 8), though its perplexity change is as small. "Greedy continuations identical" is a harsh test: one near-tie flips a token and the text diverges for good.
**The int8 KV cache** costs +0.80% on Qwen3 (more than int8 weights, +0.67%) and +0.02% on ours. *Hypothesis, not tested:* keys have a few large-magnitude channels, and quantizing a key *per token* (one scale for all channels of the row) wastes its
steps on them; [KIVI](https://arxiv.org/abs/2402.02750) quantizes keys *per channel* for that reason.

### (c) Speed — **no weight-quantized variant is faster than fp32**

Decode tokens per second of the engine, median of three runs; ratio to fp32 of the same run.

| | fp32 | bf16 | int8 g64 | int4 g64 | int8 KV only |
|---|---|---|---|---|---|
| **ours**, B=1 | 36.2 | 39.5 (**×1.09**) | 25.0 (×0.69) | 16.4 (×0.45) | 33.4 (×0.92) |
| **ours**, B=8 | 130.5 | 178.8 (**×1.37**) | 92.7 (×0.71) | 59.9 (×0.46) | 130.7 (×1.00) |
| **Qwen3**, B=1 (run A) | 21.0 | 31.5 (**×1.50**) | 4.8 (×0.23) | 1.3 (×0.06) | 14.5 (×0.69) |
| **Qwen3**, B=8 (run A) | 123.1 | 68.8 (×0.56) | 17.5 (×0.14) | 10.4 (×0.08) | 65.6 (×0.53) |
| **Qwen3**, B=1 (run B, later) | 18.2 | 27.3 (×1.50) | 3.0 (×0.16) | 1.6 (×0.09) | |
| **Qwen3**, B=8 (run B, later) | 81.3 | 50.7 (×0.62) | 21.6 (×0.27) | 11.9 (×0.15) | |

Every weight-quantized variant, with or without the int8 KV cache and at any group size, decodes slower than fp32 on both models at both batch sizes in every run (the largest ratio is ×0.71 on ours and ×0.27 on Qwen3). **The digits are not
stable:** the same ratio moves between two runs of the same laptop (Qwen3 int8 at B=1: ×0.23, then ×0.16; int4: ×0.06, then ×0.09), and fp32's own B=8 figure read 123 and then 81 tok/s. The 1-minute load average read 28 once during run A (at 17:02, while its fifth to seventh variants ran); run B was repeated at a load of about 2 to 4. Read the sign and the size class, not a digit. **bf16, which needs no quantization code, is the only thing that sped anything up** on this machine (×1.09 and ×1.37 on ours;
×1.50 at batch 1 on Qwen3), and then **slower at batch 8 on Qwen3 (×0.56 and ×0.62), which I did not explain.**

### (d) One weight matrix: why

`F.linear` against `QuantLinear` on one weight (ms, median of 30), batch 1 and larger:

| | B | fp32 | bf16 | int8 | int4 | dequantize alone, int8 / int4 |
|---|---|---|---|---|---|---|
| **ours**, an expert's `w_gate`, 1536 × 768 | 1 | 0.160 | 0.151 | 0.350 | 0.596 | 0.332 / 0.566 |
| | 64 | 0.190 | 0.193 | 0.489 | 0.470 | 0.248 / 0.418 |
| | 512 | 0.363 | 0.671 | 0.465 | 0.703 | 0.245 / 0.383 |
| **Qwen3**, the MLP's `w_gate`, 6144 × 2048 | 1 | 0.553 | 0.230 | 1.480 | 2.890 | 1.278 / 2.714 |
| | 64 | 0.451 | 0.399 | 1.662 | 3.031 | 1.265 / 2.741 |
| | 512 | 2.245 | 2.021 | 3.331 | 4.848 | 1.267 / 2.928 |

Part 6 predicted ×0.443 (int8) and ×0.469 (int4) of fp32 for a bandwidth-bound matmul. Measured at batch 1: **ours int8 ×0.457** (within 3% of the prediction), ours int4 ×0.268, Qwen3 int8 ×0.374, Qwen3 int4 ×0.191. The traffic model
explains ours at int8 and **under-predicts the slowdown everywhere else**: the dequantize, and the int4 unpacking, are arithmetic as well as traffic. On Qwen3's matrix, **dequantizing alone takes 2.3× the whole fp32 matmul** (1.28 ms against 0.55 ms).
Even at batch 512, where the matmul is compute-bound and weight bytes should not matter, the quantized layer is slower (3.33 ms against 2.25) because the dequantize still runs. And the fp32 matmul at batch 1 to 64 takes about the same time
(0.16 to 0.19 ms on ours): its 4,718,592-byte weight would take 22.1 µs to read at 213.4 GB/s, so the time is mostly fixed per-call cost, not weight bandwidth, at this size on this device.

### (e) The router

On our trained router (10 layers, top-2 of 8 experts, 8,192 tokens per layer, the same fp32 inputs, only the router weight quantized): the share of tokens whose **expert set** changes is **0.42%** at int8 (0.26% to 0.57% across layers) and
**7.81%** at int4 (6.52% to 8.68%); the share whose **top-1 expert** changes is 0.20% and 3.99%. int4 changes the expert set 19× as often as int8 (the step is 18× larger): one token in 13 would go to a different expert pair, in every MoE layer.
This measures the router's own flips on identical inputs; flips downstream of an earlier quantized layer would add to it. It is the evidence behind leaving the router in full precision: even at int8 it is nonzero, and at int4 it is large.

### Summary of Part 8

| | what was measured | verdict |
|---|---|---|
| bytes | formula vs real models, 15 variants | **exact**; int8 ×3.74 (ours) / ×2.28 (Qwen3: the embedding stays), int4 ×7.03 / ×3.19, KV int8 ×3.88–3.94 |
| quality, ours (barely trained) | int8 −0.05%, int4 +0.78% | easy to quantize; not representative |
| quality, Qwen3 | int8 +0.67%, int4 +19% (group 32: +15%, per-channel: +73%), int8 KV +0.80% | int8 is cheap, int4 is not |
| speed | every weight-quantized variant slower than fp32, ×0.71 at best (ours), ×0.27 (Qwen3) | **smaller, not faster**, as designed |
| bf16 | ×1.09–×1.37 (ours), ×1.50 at B=1 and ×0.56–0.62 at B=8 (Qwen3) | the only speedup; B=8 on Qwen3 unexplained |
| the router | int8 0.42%, int4 7.81% of tokens change expert set | keep it in full precision |

## Sources

- Dettmers, Lewis, Belkada, Zettlemoyer, [*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*](https://arxiv.org/abs/2208.07339) (2022): per-vector scales, and the outlier features that break plain quantization above about 6.7B parameters.
- Frantar, Ashkboos, Hoefler, Alistarh, [*GPTQ*](https://arxiv.org/abs/2210.17323) (2022): one-shot weight quantization using approximate second-order information; 3–4 bits per weight.
- Lin et al., [*AWQ: Activation-aware Weight Quantization*](https://arxiv.org/abs/2306.00978) (2023): protect the few weights that matter most, found from activation statistics.
- Xiao et al., [*SmoothQuant*](https://arxiv.org/abs/2211.10438) (2022): weight *and* activation int8, moving the difficulty from activations to weights.
- Micikevicius et al., [*FP8 Formats for Deep Learning*](https://arxiv.org/abs/2209.05433) (2022): the E4M3 and E5M2 formats.
- Liu et al., [*KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*](https://arxiv.org/abs/2402.02750) (2024): keys per channel, values per token.

None of these methods is implemented here: this repo has plain round-to-nearest, symmetric, per-group, weight-only, with an int8 per-row KV cache.

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [059 Speculative decoding](059-speculative-decoding.md) · next: [062 MoE at inference](062-moe-inference.md) →

**This doc adds to the architecture:** the symmetric per-group scheme on four weights, the half-step error bound and that it is tight, two int4 values in one byte, bytes per weight and the exact byte count of a converted model, the rms error of a quantized matmul, why decode can benefit and prefill cannot, what dequantize-then-matmul moves instead, and why the router stays in full precision. (Code: `qwenmoe/infer/quant.py, qwenmoe/infer/paged_cache.py, qwenmoe/infer/engine.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Quantization: int8/int4 weights, int8 KV cache, dequantize-then-matmul | [061 · Part 1 — Four weights, by hand (HAND, then COMPUTED)](061-quantization.md#part-1--four-weights-by-hand-hand-then-computed) | [journal 061](../../../journey_of_a_model/inference-engineering/061-quantization.md) | [`qwenmoe/infer/quant.py:121`](../../../qwenmoe/infer/quant.py#L121) |

**Verified by:** [`verify_061_quantization.py`](verify_061_quantization.py) (`uv run python docs/math/inference-engineering/verify_061_quantization.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 047's roofline, 054's paged cache and 055's engine**; Part A is `SCALE_300M` (step 1,231, barely trained), Part B is Qwen3-1.7B (052; fully trained, 152k vocabulary). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-065). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["061 · Quantization"]
    DESC["<b>What this doc adds:</b><br/>the symmetric per-group scheme on four weights, the<br/>half-step error bound and that it is tight, two int4<br/>values in one byte, bytes per weight and the exact byte<br/>count of a converted model, the rms error of a quantized<br/>matmul, why decode can benefit and prefill cannot, what<br/>dequantize-then-matmul moves instead, and why the router<br/>stays in full precision"]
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
  class STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX,SPEC inference
  class QUANT cur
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
| **▶** | [061 Quantization](061-quantization.md) | [journal](../../../journey_of_a_model/inference-engineering/061-quantization.md) | the symmetric per-group scheme on four weights, the half-step error bound and that it is tight, two int4 values in one byte, bytes per weight and the exact byte count of a converted model, the rms error of a quantized matmul, why decode can benefit and prefill cannot, what dequantize-then-matmul moves instead, and why the router stays in full precision |

<!-- arch-evolution:end -->
