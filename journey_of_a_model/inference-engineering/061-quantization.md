# 061 — Quantization: smaller weights and a smaller KV cache, what they cost in quality, and why they did not make decoding faster

**Type:** implementation + experiment (task 16 of `.kiro/specs/inference-engineering/`; follow-up to [059](059-speculative-decoding.md) and [060](060-checkpoint-one-oracle-every-configuration.md)) · **Date:** 2026-11-26

> **Full derivation:** [`docs/math/inference-engineering/061-quantization.md`](../../docs/math/inference-engineering/061-quantization.md): the scheme on four weights by hand, the half-step error bound and that it is tight, int4 packing, bytes per weight and the exact
> byte count of a converted model, the rms error of a quantized matmul, why decode can benefit and prefill cannot, what dequantize-then-matmul moves instead, why the router stays in full precision, and the measurements.
> Reproduced by [`verify_061_quantization.py`](../../docs/math/inference-engineering/verify_061_quantization.py).
> **Try it:** step 16 of [the inference course](../../site/inference/16-quantization.html) has a calculator that quantizes a group of weights you type, shows the codes and errors, and prices the formats.

## TL;DR

- **What was built.** [`qwenmoe/infer/quant.py`](../../qwenmoe/infer/quant.py): from-scratch **weight-only int8 and int4** quantization (symmetric, per group, fp16 scales, two int4 codes packed per byte), `QuantLinear`, and a converter with an allow-list
  (attention projections, expert, shared-expert and dense FFN weights, the LM head; **never** the router, norms, the embedding or the MTP heads). An **int8 KV cache** in the paged cache (one fp16 scale per token and head).
  `EngineConfig.weight_quant` / `quant_group_size` / `kv_quant` are wired to `Engine.from_model` and to `scripts/bench_engine.py`. **Off by default**, and nothing in `model/` knows quantization exists.
- **The error bound is proved, tight and tested.** Every weight reads back within half a quantization step of what was stored (`|w − q·s| ≤ s/2`); on 100,000 random weights the largest error reaches 0.99996 of it. The quantized model equals a
  "fake-quant" model (full-precision layers holding `dequantize(quantize(w))`) with `torch.equal`.
- **The byte formula is exact.** `bits/8 + scale_bytes/group` per weight predicts the real converted model's bytes **to the byte**, for all 15 quantized variants of the two real models measured.
- **Smaller, not faster: no weight-quantized variant decoded faster than fp32**, on either model, at batch 1 or 8, in any run. The kernel is dequantize-then-matmul, as designed. On our 300M MoE int8 runs at ×0.69–×0.71 and int4 at ×0.45; on
  Qwen3-1.7B int8 at ×0.14–×0.27 and int4 at ×0.06–×0.15 (the digits move between runs on this laptop; the sign and the size class do not). **bf16, which needs no quantization code, was the only thing that sped anything up** (×1.09 and ×1.37 on ours;
  ×1.50 at batch 1 on Qwen3, but ×0.56–0.62 at batch 8, which I did not explain).
- **Quality depends entirely on how trained the model is.** Our checkpoint is step 1,231 of a planned 610,351 (5.0M tokens): **int8 −0.05% perplexity, int4 +0.78%**. Qwen3-1.7B: **int8 +0.67%, int4 +19.0%** (group 32: +15.4%, group 128: +22.0%, one scale per
  channel: **+72.9%**), and none of its eight greedy continuations survives past token 4 at int4. The int8 KV cache costs +0.80% on Qwen3 (+0.02% on ours) and cuts KV bytes ×3.9.
- **The router measurement.** Quantizing our trained router changes the top-2 expert set of 0.42% of tokens at int8 and **7.81% at int4** (1 token in 13, in every MoE layer).
- **Tests:** 74 new in [`tests/test_quant.py`](../../tests/test_quant.py), 19 of 19 planted bugs caught; suite 1,400 passed, 2 skipped (was 1,322 + 2).

## The question

Decode reads every weight once to produce one token per request, so bytes per weight set the floor on a step ([049](049-where-the-decode-step-goes.md)). Storing weights in 8 or 4 bits instead of 32 should shrink that floor by 4× or 8×.
Does it, on this machine? What does it cost in quality? Does the cost depend on the model? And which layers can you not touch?

## Terms

- **Quantization.** Storing a number with fewer distinct values. A 32-bit float has about 4 billion; an int8 has 256. Analogy: rounding every price in a shop to the nearest 5 cents. Each price is a little off, and the shelf label is much shorter.
- **Weight-only quantization.** Only the stored weights are rounded; the activations (the numbers flowing through the model) stay in full precision. The weight is turned back into a full-precision number each time it is used.
- **Scale, code, group.** A *code* is the small integer that is stored. A *scale* is the real number one code step is worth. A *group* is a run of $g$ weights that share one scale (so an outlier only coarsens its own group).
- **Half-step bound.** Rounding to the nearest code moves a value by at most half a code step, so no weight is wrong by more than `scale / 2`.
- **Perplexity.** The exponential of the average negative log-probability the model gives the true next token; lower is better. A rise of 1% means the model is slightly more surprised by real text.
- **Top-1 agreement.** The share of positions where the quantized model's most likely next token equals the original's, given the same true text. "Teacher-forced", so one wrong token cannot snowball.
- **Dequantize-then-matmul.** Rebuild a full-precision weight from the codes, then run the ordinary matrix multiply. It saves memory but not the bytes the matmul reads.
- **Fused kernel.** One GPU routine that reads the codes and multiplies directly, never storing the rebuilt weight. This repo has none.
- **KV cache quantization.** The same trick on the stored keys and values, one scale per row.

## How it works

```mermaid
flowchart LR
    CK["fp32 checkpoint"] --> CV["quantize_model<br/>allow-list: q k v o, expert FFNs, lm_head"]
    CV --> QL["QuantLinear<br/>int8 codes or packed int4 + fp16 scales"]
    KEEP["kept in fp32: router, norms, embedding, MTP head"] --> M
    QL --> M["the same model code<br/>(.weight is a property: the dequantized matrix)"]
    M --> E["Engine"]
    E --> KV[("paged KV cache<br/>fp32, or int8 + scale per token and head")]
```

- **Nothing in `model/` changed.** `QuantLinear.weight` is a *property* returning the dequantized matrix, so `MoELayer`'s batched dispatch (which stacks `expert.w_gate.weight` across the active experts), the explicit trace path and everything else that
  reads `.weight` work as they are. With quantization off the modules are the old modules, so the default path is the old path by construction; the tests check it anyway.
- **The converter** swaps the allow-listed `nn.Linear`s and returns a report naming every `nn.Linear` it *kept* and why. A group size that does not divide a layer is an error naming the layer, never a silent fallback. `Engine.from_model` converts a deep copy; a caller short of memory converts in place first.
- **The tied head.** Qwen3 and our checkpoint share the embedding and the LM head weights. The head is quantized as a separate copy; the embedding (a lookup) stays full precision. That is why int4 Qwen3 is only ×3.19 smaller: the fp32 embedding is 1,245 MB, 18% of the model.
- **The KV cache** stores int8 codes and an fp16 scale per (token, head) (per token for MLA's latent). A row is quantized on its own, so the engine on an int8 cache stays row-independent: solo = batched = chunked = prefix-cached = preempted = speculative, tested on GQA, ALiBi and MLA.

## Part A — our 300M MoE

Measured on one laptop (MPS), the step-1,231 checkpoint (5.0M of a planned 2.5B tokens: **far from converged**), 8,160 held-out tokens, the same windows for every variant.

| variant | weights | ppl change | top-1 agrees | decode tok/s, B=1 / B=8 |
|---|---|---|---|---|
| fp32 | 1,349.8 MB | (97.799) | 1.000 | 36.2 / 130.5 |
| bf16 | 674.9 MB | +0.02% | 0.986 | 39.5 (×1.09) / 178.8 (×1.37) |
| int8, g64 | 360.8 MB (×3.74) | −0.05% | 0.994 | 25.0 (×0.69) / 92.7 (×0.71) |
| int4, g64 | 192.1 MB (×7.03) | +0.78% | 0.932 | 16.4 (×0.45) / 59.9 (×0.46) |
| int8 KV only | 1,349.8 MB | +0.02% | 0.996 | 33.4 (×0.92) / 130.7 (×1.00) |

- **Easy to quantize, but not representative.** int4 changes this model's top-1 token at 6.8% of positions yet costs only +0.78%, because its distributions are flat (its top two tokens are near ties). The group size has no visible effect (+0.59% to +0.78%).
- **Bytes.** KV per token 20,480 → 5,280 B (×3.88). The formula `predicted_bytes` matches the real loaded model's bytes exactly for all 8 quantized variants.
- **Speed.** Every weight-quantized variant is slower (×0.45–×0.71). One weight matrix (an expert's `w_gate`, 1536 × 768) takes 0.160 ms in fp32 and 0.350 ms through `QuantLinear` int8 at batch 1; dequantizing alone takes 0.332 ms. The traffic arithmetic
  (read codes, write an fp32 copy, read it again: 9.03 bytes per weight against 4) predicts ×0.443; the measured int8 ratio is ×0.457. int4 is worse than the arithmetic says (×0.268): unpacking is work too.
- **The router.** int8 changes the top-2 expert set for 0.42% of tokens, int4 for 7.81% (8,192 tokens in each of 10 layers).

## Part B — Qwen3-1.7B (a fully trained dense model, 152k vocabulary)

The same protocol, 8,160 tokens of web text (not known to be held out; the comparison between variants is on identical windows).

| variant | weights | ppl change | top-1 agrees | greedy identical (of 8) | decode tok/s, B=1 (run A / run B) |
|---|---|---|---|---|---|
| fp32 | 6,882.3 MB | (17.163) | 1.000 | 8 | 21.0 / 18.2 |
| bf16 | 3,441.2 MB | +0.27% | 0.977 | 3 | 31.5 (×1.50) / 27.3 (×1.50) |
| int8, g64 | 3,019.4 MB (×2.28) | +0.67% | 0.981 | 3 | 4.8 (×0.23) / 3.0 (×0.16) |
| int4, g64 | 2,159.2 MB (×3.19) | **+19.00%** | 0.762 | **0** | 1.3 (×0.06) / 1.6 (×0.09) |
| int4, g32 / g128 / per-channel | 2,212.9 / 2,132.3 / 2,106.8 MB | **+15.4% / +22.0% / +72.9%** | 0.778 / 0.739 / 0.611 | 0 / 0 / 0 | ×0.07 / ×0.07 / ×0.07 |
| int8 KV only | 6,882.3 MB | +0.80% | 0.944 | 2 | 14.5 (×0.69) |

*Correction (2026-11-27, [journal 065](065-preparing-for-the-gpu.md)): the bf16 quality rows in this entry were measured with RoPE's frequencies also rounded to bf16, a bug since fixed. Re-measured on the same windows with exact frequencies: ours +0.02% (top-1 0.986), unchanged; **Qwen3 +0.20%** (top-1 0.977), not +0.27%. The speed figures were not re-measured. The table is left as it was measured.*

- **int8 is cheap, int4 is not**, and the group size is decisive: halving the group from 64 to 32 recovers 3.6 points of perplexity for 54 MB; one scale per channel costs 54 points more. This is the Part 5 prediction (a smaller group, a smaller step) meeting weights with outliers.
- **The int8 KV cache costs more than int8 weights** on Qwen3 (+0.80% against +0.67%) and ×3.94 fewer KV bytes. *Hypothesis, not tested:* keys have a few large channels and I quantize per token; [KIVI](https://arxiv.org/abs/2402.02750) quantizes keys per channel.
- **Speed.** Dequantizing Qwen3's `w_gate` (6144 × 2048) alone takes 1.28 ms at int8, **2.3× the whole fp32 matmul** (0.55 ms); the whole model decodes at ×0.14–×0.27 (int8) and ×0.06–×0.15 (int4).
- **bf16 helps at batch 1 (×1.50 in both runs) and hurts at batch 8 (×0.56, ×0.62).** Not explained.

## What went wrong along the way

1. **My first worked example had a tie in it.** I chose `w = (0.5, −1.0, 0.25, 0.75)`; at int4 `0.5 × 7 = 3.5`, exactly halfway, and float32 rounded it to 3 where my float64 hand arithmetic gave 4. The half-step bound holds both ways, but a hand example must not depend on how `1/7` is represented. New values `(0.9, −1.0, 0.3, 0.55)` sit at least 0.1 from any tie.
2. **Greedy equality does not hold on the tiny model, and I had written a test that assumed it.** Even at int8 the tiny model's continuations drift within 5–8 characters (its top logits are close). The test became the stable thing, the ordering of next-token agreement (int8 above int4), and the real answer is measured.
3. **Four of 19 planted bugs survived my first quantization tests** (the MTP head converted unnoticed; a zero scale that happened to round-trip through NaN → 0; a byte counter that double-counts shared storage; an engine that ignored `kv_quant`, because every KV test compared int8 with int8). Each got a test that distinguishes it; 19 of 19 are now caught.
4. **The new bytes test failed without any mutation**, which made every mutant look "caught": the test counted parameters but the model also has buffers. Found only because most mutants failed on the *same* unrelated test.
5. **The byte formula was off by 768 weights on ours** until I used the checkpoint's real vocabulary (4,097, not the 4,098 I had assumed from a logged count): one row of the LM head.
6. **The speed numbers are noisy and I almost trusted them.** The load average hit 28 mid-run, and fp32's own batch-8 figure read 123 then 81 tok/s across two runs. I repeated the Qwen3 speed measurement later and report both runs and ranges. The sign (slower) and the size class are stable; the digits are not.
7. **A wrong assertion of mine** claimed Qwen3's int8 would be ×3.7 smaller; it is ×2.28, because the fp32 embedding (1,245 MB) stays. The assertion failed; the explanation went into the doc.

## Tests

- 74 new tests, [`tests/test_quant.py`](../../tests/test_quant.py): the half-step bound for every bits × group × scale-dtype combination, the four-value example, packed int4 round-tripping all 256 byte values, fp16 scale underflow and overflow, the converter's exact allow-list (router, norms,
  embedding and **all** of the MTP head kept, with the head's own `w_q` and `w_gate` as bait), the quantized model equal to the fake-quant model with `torch.equal` on five attention/routing variants at int8 and int4, the trace path agreeing with the fast path, the byte
  formula, the engine on a quantized model equal to `generate()` on that model, the engine refusing a non-dividing group size, the int8 KV cache (rows within half a step, exact zeros in padding, copy-on-write copying the scales, bytes per token, a GQA and an MLA layer),
  and the engine on an int8 KV cache row-independent across chunking, prefix caching, preemption and speculation.
- **Off is the old path.** `Engine.from_model` with the defaults converts nothing, builds float caches, and reproduces `generate()`; the `EngineConfig` wiring ledger now lists the three fields as wired by `scripts/bench_engine.py`.
- **19 planted bugs, all caught** (scale off by one, floor for round, swapped nibbles, nibble offset, dequantize without the scale, `lm_head` not converted, router converted, MTP head converted, a zero scale, per-tensor KV scale, double-counted storage, `copy_block` dropping scales,
  scales never written for GQA or MLA, a KV read without its scale, `nbytes` forgetting scales, int4 request converted at int8, the engine ignoring `kv_quant` and `weight_quant`).
- Three more in [`tests/test_site_inference.py`](../../tests/test_site_inference.py) replay the course calculator's arithmetic against the Python.
- `uv run pytest -q`: **1,400 passed, 2 skipped** (before: 1,322 + 2). `run_all_verify.py` and the site check are in the commit message.

## Limits

- **Round-to-nearest only.** No calibration data, no error-compensating methods (GPTQ, AWQ), no activation quantization (SmoothQuant, fp8), no int4 KV. A calibrated int4 would very likely do better than the +19% measured here; I did not test that.
- **No fused kernel**, so nothing here says what quantization does on a GPU with real low-precision kernels. This laptop's numbers say only that *this* implementation is smaller and slower.
- **A barely trained model** is Part A: its quality numbers are an easy case. Qwen3 is the realistic one, and its evaluation text is not known to be held out.
- **One machine, noisy.** Quality and byte numbers do not depend on timing; speed does, by up to ±35% between runs, so only signs and size classes are claimed.
- **Eight prompts** for the greedy-continuation test: a harsh and small sample, read as "agrees for how long", not a rate.
- **Perplexity through the paged cache**, so the "int8 KV" row means every attention read, in the prefill too, is of dequantized keys and values.

## Questions that might come to mind

**Why isn't it faster if it reads fewer bytes?** It does not read fewer bytes at the matmul: it reads the codes, writes a full fp32 weight, and the matmul reads that. Only a kernel that multiplies the codes directly would read fewer, and this repo has none. The arithmetic
predicts ×0.44; one matrix measured ×0.46 on ours and ×0.37 on Qwen3.

**Why is bf16 faster then?** bf16 is not quantization code: the device has real half-precision matmul kernels and the weights are simply 2 bytes each, read once. It helped at batch 1 on both models and on ours at batch 8; on Qwen3 at batch 8 it was slower, and I do not know why.

**Why is int4 fine on our model and terrible on Qwen3?** Ours is barely trained: its distributions are flat, so swapping near-tied tokens costs little perplexity. Qwen3 is sharply trained with large outliers in its weights; the same grid error moves its distributions much more.

**Why does the group size matter so much on Qwen3?** The step is the group's largest value divided by 7, so one outlier coarsens every weight in its group. Smaller groups confine the damage; one scale for a whole output channel lets a single outlier coarsen thousands.

**Why not quantize the router?** It picks experts by comparing scores that training pushed together; rounding noise flips the choice, and a flipped choice is a different feed-forward network for that token. Measured on ours: 7.81% of tokens at int4.

**Why not the embedding?** It is a lookup (one row per token), not a matmul, so quantizing it saves memory but not decode bandwidth; and the tied head is quantized as a separate copy.

## Sources

[LLM.int8()](https://arxiv.org/abs/2208.07339) (outlier features), [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978), [SmoothQuant](https://arxiv.org/abs/2211.10438), [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433),
[KIVI](https://arxiv.org/abs/2402.02750). None is implemented here; the math doc says what each does and what this repo's scheme is.
