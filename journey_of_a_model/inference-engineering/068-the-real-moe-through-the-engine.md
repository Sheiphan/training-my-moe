# 068 — The real MoE through the engine: the matrix on a Granite-shaped model, and Granite's real weights against `transformers`

**Type:** implementation + experiment (task 27 of `.kiro/specs/inference-engineering/`, Phase 6; follow-up to [067](067-importing-granite-moe.md)). **The engine did not change.** First entry in which real Granite weights (5.2 GiB, fetched 2026-12-07) were loaded, on this laptop. **No math document**: the numbers here are test counts and measurements, nothing to derive (as for [060](060-checkpoint-one-oracle-every-configuration.md)). · **Date:** 2026-12-07

## TL;DR

- **The question.** Task 26 imported Granite on tiny random models. Does the engine, unchanged, serve a mixture-of-experts of that shape in every configuration, and is the import right on the real weights?
- **The engine needed nothing.** The engine matrix ([`tests/test_engine_matrix.py`](../../tests/test_engine_matrix.py)) now has a second model: a tiny random model with Granite's shape (8 experts, top-3, no shared expert, tied embeddings, all four scalars not 1). Every combination of chunked prefill, prefix cache, n-gram speculation, tight (preempting) pool and the small-batch expert path gives every request exactly the tokens `generate()` gives it: **32 combinations**, each also asserting that the features it turns on ran. Quantization joins the axis: int8 and int4 weights (every expert matrix converted, the router never), and an int8 KV cache. **69 tests, up from 29; 7 of 7 planted engine-side bugs caught.** What the matrix caught in the engine: nothing, because there was nothing to catch.
- **Real weights, fp32, against `transformers`, same files** ([`scripts/hf_parity.py`](../../scripts/hf_parity.py), six prompts of 5-28 tokens, CPU): max |logit difference| **5.4e-5 to 7.6e-5** at logit scales of 19-24 (relative **2.5e-6 to 3.1e-6**); the argmax agrees at all 108 positions; **the same top-8 experts for every token in every layer (0 of 2,592 layer-token pairs differ)**; the engine, `generate()` and `transformers` give identical greedy continuations on all six prompts (five of 24 tokens, one stopping at end-of-text after five). A probe (one norm gain × 1.0001) moves the difference to 2.2e-3, **40×** the floor, so the comparison can see small errors.
- **Every engine feature on the real model** ([`scripts/gpu_smoke.py`](../../scripts/gpu_smoke.py) `--hf-dir`): every row passes in float32 on CPU and on MPS (the int8-KV row is informational by design); in bfloat16 on MPS every row is within twice the `generate()` yardstick.
- **A correction to journals 066 and 067, found by measuring.** I wrote that the old loader needed "the file plus an fp32 model" (10.13 GiB for Granite, ~170 GiB for Qwen3-30B-A3B). The file is memory-mapped, so it is not memory the process owns. **Measured** (peak memory footprint): streaming **5.36 GiB** in fp32 against **5.34** the old way (no saving), and in bf16 **2.77 GiB against 5.9-6.2 GiB**. The claims are corrected where they were made.
- **Two gaps recorded, not fixed.** `generate()` has no end-of-text stop; the engine does (`stop_token_ids`), but the HTTP server does not set it from the model.

## The question

Task 27: add the real MoE family to the engine matrix as a model axis, including the gather path and quantization (router excluded); then measure parity with `transformers` on the real weights, in fp32 where memory allows (here it does: 5.2 GiB). The journal says what had to change in the engine, ideally nothing.

## Terms

(Matrix, oracle, router and expert are defined in [060](060-checkpoint-one-oracle-every-configuration.md) and [066](066-choosing-the-real-moe.md).)

- **Memory footprint vs resident size.** *Resident size* counts every page of the process that is in RAM, including pages of a memory-mapped file. *Footprint* (macOS `phys_footprint`) counts only memory the process owns (dirty and compressed), not clean pages of mapped files, which the system can drop and re-read. "Will it fit in 24 GiB?" is a question about footprint.
- **Memory-mapped file.** The operating system presents a file as if it were memory and loads pages on demand. `safetensors` reads weights this way.
- **End-of-text token (EOS).** A token the model emits to say it is finished. `transformers` stops there by default; it keeps the token in its output.
- **Yardstick.** The error of `generate()` itself in bfloat16 against float32 (journal [065](065-preparing-for-the-gpu.md)): a half-precision engine is judged against it, never by token equality.

## How it fits together

```mermaid
flowchart LR
    tiny["tiny random model,<br/>Granite shape<br/>(task 26's four scalars)"] --> M["engine matrix<br/>32 combinations + gather axis<br/>+ int8/int4 weights + int8 KV"]
    M -->|"every request = generate()"| ok["engine unchanged"]
    files["Granite-3.0-1B-A400M<br/>real weights, 5.2 GiB"] --> P["hf_parity.py<br/>fp32, CPU"]
    files --> S["gpu_smoke.py<br/>every engine feature,<br/>CPU and MPS, fp32 and bf16"]
    P --> HF["transformers, same files"]
    P -->|"logits, top-8 sets,<br/>greedy tokens, probe"| res["pass"]
```

## 1. The model axis

The matrix's oracle is `generate()` under greedy decoding with the contiguous KV cache, and each test also asserts that every feature it turned on actually ran (a prefix cache that never hits proves nothing). The Granite axis reuses all of that:

| axis | values | note |
|---|---|---|
| chunked prefill | off / on | 5-token chunks, so every prompt splits |
| prefix cache | off / on | |
| speculation | off / n-gram | Granite has no MTP head, so the MTP rows stay with the 300M-shaped model |
| pool | ample / tight | tight forces preemption (asserted) |
| **gather path** | off / `moe_gather_threshold` = 9 | a spy proves `dispatch_gather` ran when on and never when off |

That is 32 combinations on the Granite-shaped model. The quantized tests use `generate()` on the *same quantized model* as the oracle (quantization changes the model, not the engine), under chunked + prefix + n-gram + a preempting pool, with and without the gather path, at int8 and int4. They assert the structure as well: every expert `w_gate` / `w_up` / `w_down` of every layer is a `QuantLinear`, the router gate is a plain `nn.Linear` in every layer, the report lists the routers among the kept layers, and the caller's model is untouched. The int8 KV cache, with int8 weights, is row-independent (solo = batched) and survives chunking, prefix reuse, speculation, the gather path and preemption. Two guard tests: the four scalars change the output of this model (otherwise the axis would be the old model under a new name), and the quantized model differs from the float one (otherwise the quantized oracle would be trivial).

**Mutation check: 7 of 7.** The gather path without the router weights; without the all-distinct reorder; picking the wrong row per pair; the engine ignoring `moe_gather_threshold`; the router added to the quantization allow-list; `w_down` left out of it; the engine ignoring `weight_quant`. Each makes a matrix test fail. Bugs in the *shared* model code (the four scalars) cannot fail the matrix, since both sides of its oracle run that code; they are caught by [067](067-importing-granite-moe.md)'s tests and by the real-weight parity below.

## 2. The real weights

Downloaded with `hf_import.download` into the Hugging Face cache (config, tokenizer and safetensors only; disk was 39 GiB free before and 33 GiB after). The snapshot hash is the commit recorded in [066](066-choosing-the-real-moe.md)'s `hub_facts.json` (`d91cbed8…`).

**The importer worked on the first load.** The strict loader accepted every tensor: the stored `lm_head.weight` equals the embedding, the fused expert tensors split with the gate first, no tensor was missing, duplicated or unmapped. These were the three things 067 could not check.

**Parity** (`hf_parity.py`, measured, CPU, float32, both models from the same files). The pass criteria were written into the script before it ran on real data: max |Δlogit| < 1e-3 and relative < 1e-4, argmax equal everywhere, every routing difference explained by a near-tie, all greedy continuations identical, probe at least 10× the floor.

| prompt tokens | max \|Δlogit\| | logit scale | relative | top-8 sets that differ |
|---|---|---|---|---|
| 5 | 5.82e-05 | 19.11 | 3.04e-06 | 0 / 120 |
| 20 | 5.44e-05 | 21.60 | 2.52e-06 | 0 / 480 |
| 18 | 7.58e-05 | 24.19 | 3.13e-06 | 0 / 432 |
| 28 | 7.25e-05 | 23.16 | 3.13e-06 | 0 / 672 |
| 15 | 5.53e-05 | 20.60 | 2.68e-06 | 0 / 360 |
| 22 | 7.18e-05 | 24.13 | 2.97e-06 | 0 / 528 |

The criteria were passed by two to three orders of magnitude, which is what float32 rounding through 24 layers looks like; I did not need to widen any of them. Greedy: `generate()`, the engine (paged cache, default configuration, the model's end-of-text id as `stop_token_ids`) and `transformers` agree on all six prompts; for `Q: What is 17 times 23?\nA:` all three produce `\n381<|endoftext|>` and stop (a base model's answer; 17 × 23 is 391, not 381, which the parity check does not and should not care about). The probe: the same comparison after multiplying the final norm's gain by 1.0001 reads 2.15e-3 against a floor of 5.44e-5.

**The engine on the real model** (`gpu_smoke.py --hf-dir`, 128-token cap with 4-token blocks, as for Qwen3 in [065](065-preparing-for-the-gpu.md)): baseline, chunked prefill, prefix cache, n-gram speculation, tight pool, all four together, the gather path, and one pass through the HTTP server: `ok 8/8` on every row in float32 on CPU and on MPS. The int8 KV row is `ran`, not `ok`, by design (3/8 and 2/8 requests matched `generate()` token for token: an int8 cache changes the model). In bfloat16 on MPS no token equality is claimed; the error against float32 was 2.04-2.98 logits in every row against a yardstick of 2.85, inside the allowed factor of two. That yardstick is more than twice Qwen3-1.7B's (1.33, journal 065) at a logit scale near 20; I have not isolated why, and the entry makes no claim about it.

## 3. The loader's memory, measured, and what I had wrong

[067](067-importing-granite-moe.md) said the streaming loader's peak would be 5.35 GiB against 10.13 GiB for the old order, and [066](066-choosing-the-real-moe.md) that the old loader would need about 170 GiB for Qwen3-30B-A3B. Both added the file's size to the fp32 model's. With the real file in hand I measured peak memory in fresh processes ([`scripts/loader_memory.py`](../../scripts/loader_memory.py), `/usr/bin/time -l`, Granite, this laptop):

| | peak memory footprint | maximum resident size |
|---|---|---|
| streaming loader, fp32 | **5.36 GiB** (5,755,753,296 B) | 10.5 GiB |
| old order, fp32 | **5.34 GiB** (5,729,805,024 B) | 10.5 GiB |
| streaming loader, bf16 | **2.77 GiB** (2,973,666,184 B; 2,973,059,952, 2,969,963,400 and 2,970,717,064 on three more runs) | 7.9 GiB |
| old order, bf16 | **5.9-6.2 GiB** (6,315,775,160 and 6,644,553,128 B) | 10.5 GiB |

The derived 5.35 GiB for streaming fp32 was right. The old-order baseline was wrong: `safetensors` memory-maps the file, so its 5.16 GiB is never in the footprint (and resident size, which does count mapped pages, reads 10.5 GiB in every case, which is why it cannot be used). The real saving is the one you get from building directly in the narrower dtype: bf16 needs 2.77 GiB against 5.9-6.2 GiB, a factor of about 2.1-2.2. In fp32 there is none. For Qwen3-30B-A3B in bf16 the same reasoning gives (derived) 56.9 GiB against about 114 GiB, not 170. The corrections are in 066, 067, their index rows, the math doc 067 (Part 7, whose verify script now pins these measurements and asserts the ratios), the course lesson, `tasks.md` and the docstrings. The streaming loader is still the right design; its benefit is smaller than I said, and the figure I gave for the old loader was wrong.

## What went wrong along the way

- **The first parity run failed.** The script's `transformers` run stops at the model's end-of-text token (`eos_token_id` 0 in `config.json`) and the engine I compared it with did not, so for one prompt the engine kept generating past the point where the other stopped. The model was right; my comparison was not set up like `transformers`. The engine already supports `stop_token_ids`; the script now passes the model's, and `generate()`, which has no stop token, is compared as a prefix when `transformers` stopped early. The first run's log and JSON are kept (`runs/infer_bench/real_moe/…first_run_no_eos`).
- **A second bug in the same script, found on the tiny model.** I re-encoded `generate()`'s decoded text to compare token ids, but a BPE does not round-trip arbitrary text; the comparison is on text now.
- **The memory claim above**, with the wrong baseline, written in two journals before it was measured.
- **The matrix passed on its first run**, which proves little: the model code on both sides of its oracle is shared. The 7 planted bugs are what show it can fail at the engine's own plumbing.
- **I ran `git stash` and `git stash pop` in the working tree** to read a file from HEAD, which was unnecessary and risked your uncommitted spec edits. Nothing was lost (checked); I should have used `git show`.

## Tests

[`tests/test_engine_matrix.py`](../../tests/test_engine_matrix.py): 69 tests (29 before; 40 added: the 32 combinations, one test that the scalars are not inert, one that paged and contiguous batched generation agree, four quantized combinations, one that the quantized model differs, one for the int8 KV cache). [`tests/test_hf_parity.py`](../../tests/test_hf_parity.py): 4 new tests (the script passes on a tiny saved Granite; it fails when one imported weight is wrong: a router weight, an expert's down projection, the embedding). Full suite: 1748 passed, 2 skipped (1704 at the end of task 26, plus the 44 added here: 40 in the matrix, 4 in the parity file).

## Limits

- **Six short prompts** (5-28 tokens, up to 24 new tokens) on one machine. This is a correctness check of the import and the engine, not a statement about the model's quality or about long contexts: the engine ran at a 128-token cap in the smoke check and 256 in the parity run.
- **fp32 on CPU is the strict result.** MPS fp32 and bf16 rows are the smoke check's: token equality on MPS fp32, error against float32 on bf16.
- **The bf16 yardstick (2.85 logits) is large** and I did not look into why.
- **End-of-text is handled only where asked.** `generate()` has no stop token; the engine stops only if the request carries `stop_token_ids`; the HTTP server does not set it from the model (not checked whether a request can carry it). A completion served from this model runs on past `<|endoftext|>` until its token limit.
- The loader's footprint was measured on macOS with its own definition of footprint; Linux has no `phys_footprint`, and on a GPU machine the question is a different one (where the model lives).
- Nothing here is a performance statement: no timing was compared.

## Questions that might come to mind

**Why does the matrix need a Granite-shaped model if the engine never mentions experts?** Because the layers the engine calls do: a different number of experts and of experts per token, no shared expert, and the gather path all pass through code the 300M-shaped model exercised with other sizes. The matrix says they still agree with `generate()` there.

**Why test parity in fp32 on the CPU rather than on the GPU-like device?** Float32 on the CPU is the most deterministic setting available, and it separates "the import is wrong" from "half precision is noisy". The device and bf16 rows come from the smoke check.

**Does passing parity mean the model is good?** No. It says our implementation computes what `transformers` computes from the same file. Granite's own quality is Granite's.

**What is next?** Task 28 measures the MoE's inference behaviour with a trained router: experts touched per step, imbalance, the gather crossover, again, on real routing.

## Sources

- Reference implementation: `transformers` 5.24.1, `models/granitemoe`. Model: [ibm-granite/granite-3.0-1b-a400m-base](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base), commit `d91cbed802d85eb1b32374623331f6ab2b37403a`.
- IBM, [Granite 3.0 Language Models](https://github.com/ibm-granite/granite-3.0-language-models/blob/main/paper.pdf).
- Raw results (git-ignored): `runs/infer_bench/real_moe/` (parity, smoke on CPU and MPS, the first failing parity run).
