# 062 — A mixture of experts at inference: the bytes a step reads, how evenly the experts are used, and what the busiest expert costs

**Type:** implementation + experiment (task 17 of `.kiro/specs/inference-engineering/`; follow-up to [061](061-quantization.md)) · **Date:** 2026-11-26

> **Full derivation:** [`docs/math/inference-engineering/062-moe-inference.md`](../../docs/math/inference-engineering/062-moe-inference.md): the distinct experts a batch touches (enumerated, then the closed form), the bytes a step reads against a dense model of equal active size,
> the imbalance factor and why a perfect router is uneven at a small batch, the expert-parallel arithmetic worked by hand, what the gather path copies, and the measurements.
> Reproduced by [`verify_062_moe_inference.py`](../../docs/math/inference-engineering/verify_062_moe_inference.py).
> **Try it:** step 17 of [the inference course](../../site/inference/17-moe-inference.html) has a calculator for the bytes a step reads at any batch size, and for the one-token expert-parallel slowdown.

## TL;DR

- **The question.** "A mixture of experts is cheap at inference" is true of FLOPs. Is it true of the **bytes** a decode step reads, of how **evenly** the experts are used, and of what **spreading them over devices** costs?
- **Bytes: only at batch 1.** A step needs the weights of every expert any token in the batch chose. On our 8-expert, top-2 model a layer touches `8 (1 − (3/4)^T)` experts under uniform routing: 2 at one token, 7.2 at eight, all 8 from 32. **Measured on real text and a real checkpoint, the curve follows that to within 4%**
  (6.93 at batch 8 against 7.20), so a step reads **500 MB at one token (exactly what a dense model with the same 125M active parameters reads), 1,198 MB at 8 (×2.39), 1,350 MB (×2.70, the whole model) from batch 32.**
- **The router is skewed, and that is real.** Over 8,192 held-out tokens per layer the imbalance factor is **1.337** (busiest expert 20.8% of the load, least-used 7.7%, against 12.5% if even; a skew-free router would give 1.028). At small batches even a *perfectly uniform* router is far from even (about 2.0 at batch 8),
  so the measured factor is read against that baseline: it sits above it at every size and the gap grows with the batch. The checkpoint is step 1,231 of a planned 610,351, so a converged model's router is very likely flatter (not measured).
- **Expert parallelism (all ESTIMATED).** For one token per step the slowdown from the busiest device setting the pace is `(G/2)(1 + P_same)`: **×1.43, ×2.29, ×4.00** on 2, 4, 8 devices (derived by hand, checked by enumerating all 28 expert pairs); measured loads give ×1.48, ×2.31, ×4.00. It falls to ×1.0 by batch 32.
  The all-to-all is almost entirely latency at decode (a 5 KB payload is 0.1 µs at 50 GB/s), so its share of a layer is set by a latency I assumed and **is not a finding**.
- **The gather expert path** (`moe_gather_threshold`, off by default): **×1.25 faster at one token per step, level at two, slower from three** (×0.56 at four, ×0.24 at sixteen): it copies the weights of any expert two pairs share. The layer measurement predicts the one-token saving to within 2% (6.3 ms predicted, 6.4 measured).
  Greedy tokens are identical in every run.
- **Tests:** 57 new in [`tests/test_moe_inference.py`](../../tests/test_moe_inference.py), 17 of 17 planted bugs caught; suite 1,466 passed, 2 skipped (was 1,400 + 2).

## The question

Serving a model like DeepSeek-V3 or Qwen3-30B-A3B is advertised as "only 3B active parameters": a token's arithmetic is small. A decode step, though, is limited by bytes (journals [047](047-the-kv-budget-and-the-decode-roofline.md) and [049](049-where-the-decode-step-goes.md)), and the bytes depend on which experts the whole
batch needs. This entry measures that on the one MoE model in the repo.

## Terms

- **Expert, top-k routing.** An MoE layer holds `N` small feed-forward networks (experts); a *router* scores them for each token and the token goes through its `k` best. Our layers: `N = 8`, `k = 2`, plus one shared expert every token uses.
- **Active parameters.** The weights a single token passes through: its `k` experts plus everything shared. Ours: 125.1M of 337.5M.
- **Touched experts.** The experts at least one token in the step chose. Their weights must be read.
- **Dense-equal bytes.** What a dense model with the same number of active parameters reads per step: all of them, always (500.5 MB in fp32 for ours).
- **Load, imbalance factor.** The load of an expert is how many (token, expert) pairs it received. The imbalance factor is the busiest expert's load over the mean over all experts (zeros included).
- **Expert parallelism (EP).** Experts spread over several devices. Tokens travel to their experts and back: the **dispatch** and the **combine**, together an **all-to-all**.
- **Straggler.** The slowest device in a layer. The layer's time is the maximum over devices.
- **Gather path.** A small-batch way to run the experts: each (token, expert) pair is one row of a batched matmul, with no sorting and no padded grid.

## How it works

```mermaid
flowchart LR
    R["router: top-2 of 8 per token"] --> C["last_expert_counts<br/>(pairs per expert)"]
    C --> REC["RoutingRecorder<br/>forward hooks on every MoELayer"]
    REC --> ST["moe_stats: touched, imbalance,<br/>bytes vs dense-equal"]
    REC --> EP["ep_model: all-to-all volume,<br/>straggler (ESTIMATED)"]
    R --> D{"tokens in the forward<br/>below gather_threshold?"}
    D -- yes --> G["dispatch_gather<br/>one row per pair"]
    D -- no --> B["dispatch_batched<br/>sorted, padded grid"]
```

- **No model change for the statistics.** `MoELayer` already caches `last_expert_counts` every forward (it was written for the trainer's expert-utilization logging). `RoutingRecorder` hooks every layer and records it, counting only *real* tokens (padding is dropped before the router). It equals a brute-force count from the explicit trace path.
- **The gather path.** `dispatch_gather` stacks the weights of the *distinct* experts once, then gives each pair its own row: if some pair shares an expert the stack is indexed per pair (**copying `P − K` experts' weights**), and if every pair has its own expert (always true for one token) nothing is
  copied. `MoELayer.gather_threshold` (0 = off, the default) selects it strictly below that many tokens. It is *not* a config field: `PagedRunner` sets it on every MoE layer for the duration of one forward and **restores it afterwards, even if the forward raises**, so a model shared with another runner is untouched.
- **`ep_model`** is arithmetic: given a load vector, a device count and link and memory numbers (arguments), it returns the dispatch volume, two latencies, each device's expert time as `max(compute, weight read)`, and the straggler slowdown. **Every result carries `label = "estimated"`.**

## Part A — our 300M MoE (the only MoE model here)

Measured on one laptop (MPS), the step-1,231 checkpoint. Decode: `B` requests of 32 prompt tokens, 48 new greedy tokens, three repetitions (1,410 layer-forwards behind each row).

| batch | experts touched per layer (measured / uniform) | MB read | × dense-equal | imbalance (measured / uniform router by chance) |
|---|---|---|---|---|
| 1 | 2.00 / 2.00 | 500.5 | ×1.00 | 4.00 / 4.00 |
| 2 | 3.42 / 3.50 | 701.6 | ×1.40 | 2.99 / 2.94 |
| 4 | 5.30 / 5.47 | 967.1 | ×1.93 | 2.52 / 2.41 |
| 8 | 6.93 / 7.20 | 1,197.6 | **×2.39** | 2.16 / 1.98 |
| 16 | 7.83 / 7.92 | 1,325.1 | ×2.65 | 1.87 / 1.69 |
| 32 | 7.98 / 8.00 | 1,346.6 | ×2.69 | 1.74 / 1.48 |
| 64 | 8.00 / 8.00 | 1,349.8 | ×2.70 | 1.65 / 1.34 |

- **Slightly fewer experts than uniform** (by up to 3.8%). Unequal expert popularity predicts part of it (the prediction `Σ_e [1 − (1 − k·s_e)^T]` from each expert's long-run share is closer at batches 2, 4 and 8) but not all: it assumes independent tokens, and the consecutive tokens of one sequence route alike.
- **At batch 1 the imbalance factor is `N/k = 4` for any router**, perfect or not (two ones and six zeros). The factor only means something against the uniform-router column.
- **Long run**: imbalance per layer 1.216 … 1.667 … 1.308, mean **1.337**; busiest expert 0.208 of the load, least-used 0.077.
- **Expert parallelism, ESTIMATED** (link 50 and 400 GB/s and 10 µs latency per direction are assumptions; memory bandwidth and peak are this laptop's): straggler slowdown of the expert part, measured loads / uniform router:

| devices | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---|---|---|---|---|---|---|
| 2 | ×1.48 / ×1.43 | ×1.33 / ×1.34 | ×1.20 / ×1.20 | ×1.11 / ×1.09 | ×1.02 / ×1.01 | ×1.00 |
| 4 | ×2.31 / ×2.29 | ×1.86 / ×1.84 | ×1.52 / ×1.47 | ×1.17 / ×1.13 | ×1.03 / ×1.01 | ×1.00 |
| 8 | ×4.00 / ×4.00 | ×2.44 / ×2.36 | ×1.57 / ×1.48 | ×1.17 / ×1.12 | ×1.03 / ×1.01 | ×1.00 |

  Over the long-run loads (compute-bound at thousands of tokens) the slowdown *is* the device imbalance: **×1.055, ×1.196, ×1.337**. The all-to-all time is 20.06 µs at 50 GB/s and 20.01 µs at 400 (batch 1, 2 devices): all of it is the assumed latency.
- **The gather path, one MoE layer** (middle layer, real hidden states): 1.857 ms (grid) against 1.228 ms (gather) at one token (×0.66), then slower: ×1.35 at two tokens, ×3.76 at eight, ×46.7 at 128. At eight tokens the copy of 9 experts is 127 MB; moving it again at 213 GB/s explains 1.2 ms of the 7.9 ms extra: **the bytes get the direction, not the size**
  (one-row batched matmuls are poorly shaped here; I did not separate that from the copy).
- **The gather path, the engine** (decode tok/s, off → on): B=1 30.9 → 38.6 (**×1.25**, five runs within 3%), B=2 55.6 → 54.0 (×0.97), B=3 ×0.63, B=4 90.1 → 50.2 (×0.56); in the first run B=8 ×0.42 and B=16 ×0.24. A step at B=1 takes 32.3 ms plain and 25.9 ms with gather: 6.4 ms saved; the layer measurement × 10 layers predicts 6.3 ms.
  At B=2 the layer measurement predicts +7.3 ms and the engine is level: **not reconciled**.

## Part B — Qwen3-1.7B (dense)

Qwen3-1.7B has no experts, so it is the comparator and needs no run: it reads all its weights, 6,882 MB, at every batch size. Our MoE reads 500 to 1,350 MB: **less than the dense model at every batch size**, and ×1.00 to ×2.70 of *its own* active parameters' bytes. The MoE's byte advantage over a dense model of the same *total* size is large and real;
the advantage over a dense model of the same *active* size exists only at batch 1. (No real MoE checkpoint small enough for this laptop was available, so none was measured; the one MoE here is also the one with an under-trained router.)

## What went wrong along the way

1. **I wired the gather threshold to the wrong place.** `PagedRunner._run` handled it, but `decode` (the path that matters most) has its own forward call, so the gather path never ran in decode. The test that asserts the gather path *actually ran* failed ("the gather path never ran, so the equality says nothing"); an equality-only test would have passed, since both paths give the same tokens. The threshold handling is now one context manager used by every forward.
2. **My first small-batch gather timing was noise.** Run A read the batch-2 baseline as 28.7, 29.1 and 55.0 tok/s, and "gather ×1.32 at B=2" was an artefact. Run B (five repetitions, spread under 10%) says ×0.97. Both runs are in the doc.
3. **I presented the all-to-all share as a result.** The sweep over link bandwidth showed no change at all (20.06 vs 20.01 µs) because the time was the latency I had put in. The share (18–23% at batch 1, 8–24% at batch 32) is now stated as set by an assumption. A second claim of mine, "7–8% at batch 32", was wrong for 8 devices (24%): the verify script now prints the range it computes.
4. **Wrong or vacuous lines in my first verify draft**: an outcome count written as 12 and 24 (the enumeration gives 30 and 6) and an assertion ending in `or True`.
5. **A tolerance too tight for a ceiling**: at batch 64 both the measurement and the formula are 8 experts, but the formula gives 7.99999997, and `measured ≤ uniform + 1e-9` failed.

## Tests

- 57 new tests, [`tests/test_moe_inference.py`](../../tests/test_moe_inference.py): the gather path equals the grid path (every activation, sigmoid routing, all-pairs-distinct and all-pairs-shared, quantized experts, the order of a token's experts); the threshold is strictly "below" (seven boundary cases) and 0 never gathers; the engine's greedy tokens equal the grid path's on GQA, ALiBi, QK-norm
  with sigmoid routing and MLA, **and the gather path really ran while the prefill rows still used the grid**; with chunking, prefix caching, speculation and preemption on; the runner restores every layer's threshold even if the forward raises; a model shared by two runners is not changed by one of them; the recorder's counts equal the trace's router decisions, count only real tokens, detach their hooks and refuse a dense model;
  the uniform prediction and its standard deviation are exact against enumeration for five `(N, k, T)`; the Monte Carlo agrees with enumeration; the bytes ratio is exactly 1 at `T = top_k`; the expert-parallel model reproduces a case worked by hand (loads 6 and 2: slowdown 2.0, layer 18 ms), a balanced case (1.0), one device (no communication), the bandwidth-bound regime and its refusals.
- **17 planted bugs, all caught** (threshold `<=`, gate weights ignored, pairs not reordered, wrong weight rows for shared experts, default threshold on, no restore, decode ignoring the threshold, the engine dropping the config value, pairs counted as tokens, imbalance over touched experts only, prediction off by one token, the spread formula's exponent, remote fraction `1/G`, one all-to-all direction, the mean device instead of the slowest, round-robin placement, no weight-read term).
- `tests/test_infer_config.py`: `moe_gather_threshold` moves from the "not yet wired" ledger to the fields `bench_engine.py` exposes. Three more tests in [`tests/test_site_inference.py`](../../tests/test_site_inference.py) replay the course calculator's arithmetic against the Python.
- `uv run pytest -q`: **1,466 passed, 2 skipped** (before: 1,400 passed + 2 skipped).

## Limits

- **One MoE model, an under-trained router.** All routing numbers are for a checkpoint at 0.2% of its planned training: its skew is real for *it* and not evidence about converged models. I could not measure a real small MoE.
- **Everything expert-parallel is arithmetic** on measured loads and assumed link numbers. No multi-device run exists here; the model ignores overlap of communication with compute, contention, and topology, and its latency is a guess.
- **Uniform-placement and contiguous-placement assumptions.** Experts sit on devices in contiguous blocks, and a token's source device is random. A router trained to be node-limited (as DeepSeek-V3's is) would change both.
- **The gather path is for one token.** It is not worth a threshold above 2 on this device; the layer-level and engine-level results disagree at batch 2 and I did not resolve it.
- **Decode only for the touched-experts curve**; the prefill (hundreds of tokens) touches every expert, as the formula says.
- **One laptop, ±20% timing.** The counts (experts, loads) do not depend on timing; the gather speeds do.

## Questions that might come to mind

**If bytes grow with the batch, why is batching still worth it?** Because the weights are *shared*: at batch 32 the step reads 1,350 MB for 32 tokens, 42 MB per token, against 500 MB per token at batch 1. Bytes per step grow, bytes per token fall.

**Why is the imbalance factor 4.0 at batch 1 for any router?** One token puts one pair on each of two experts and nothing on six: max 1 over mean 2/8. It is arithmetic, not skew; the factor only means something against what a uniform router gives at the same batch.

**Why does the link bandwidth not matter?** At decode a device sends kilobytes; the all-to-all is the cost of starting a transfer, which I set to 10 µs per direction. Bandwidth would take over only past about 700 tokens per step at 50 GB/s.

**Why is the gather path not just always faster, since it skips the sort?** Because when two pairs share an expert it must copy that expert's weights (14 MB each here), and the grid path's cost barely grows with the number of tokens while the copy grows with the pairs.

**Would a converged router be balanced?** Probably flatter: training adds a balancing loss and the model had seen 0.2% of its planned tokens. I did not measure one, so the 1.337 is a statement about this checkpoint.

## Sources

[Shazeer et al., sparsely-gated MoE](https://arxiv.org/abs/1701.06538), [GShard](https://arxiv.org/abs/2006.16668), [Switch Transformers](https://arxiv.org/abs/2101.03961), [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) (MoE inference and expert parallelism), [DeepSeekMoE](https://arxiv.org/abs/2401.06066).
