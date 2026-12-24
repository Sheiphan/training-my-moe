# 067 — Importing a real mixture-of-experts: four scalars, a fused expert tensor, and a loader that streams

**Type:** implementation + tests (task 26 of `.kiro/specs/inference-engineering/`, Phase 6; follow-up to [066](066-choosing-the-real-moe.md)). **Nothing was downloaded: no real Granite weight has been loaded yet.** Everything below is checked on tiny random models saved by `transformers` (the real tensor names, journal 066) and on the real `config.json` (committed). Real-weight parity is the next step. · **Date:** 2026-12-06

> **Full derivation:** [`docs/math/inference-engineering/067-granite-import.md`](../../docs/math/inference-engineering/067-granite-import.md): what each of the four scalars does on numbers small enough for paper, the fused-tensor split on a two-expert example, why Granite's router equals ours, and the loader's memory.
> Reproduced by [`verify_067_granite_import.py`](../../docs/math/inference-engineering/verify_067_granite_import.py).

## TL;DR

- **The question.** [066](066-choosing-the-real-moe.md) chose IBM's Granite-3.0-1B-A400M as the real MoE. What does our model code lack to hold it, and can that be built and proven without downloading it?
- **Four scalars, all off by default.** `ModelConfig.attention_scale`, `embedding_multiplier`, `residual_multiplier`, `logits_scaling` ([config.py:63](../../qwenmoe/config.py#L63)), used in both `forward` and `forward_with_trace`. With the defaults the arithmetic is the one that existed before: the 134 existing tests of config, attention, trace, importer and engine matrix pass unchanged.
- **A second family in the importer.** `model_type` `granitemoe` is converted with [`config_from_hf`](../../qwenmoe/infer/hf_import.py#L81), its fused expert tensors are split into our per-expert `w_gate` / `w_up` / `w_down` by [`convert_tensor`](../../qwenmoe/infer/hf_import.py#L200), and everything the model code does not have is refused (attention or MLP bias, rope scaling, a non-SiLU activation, a different RMSNorm epsilon, a head width that is not `d_model / heads`).
- **A loader that streams.** [`load_qwen3`](../../qwenmoe/infer/hf_import.py#L343) now builds the model directly in the target dtype and copies one tensor at a time ([`iter_safetensors`](../../qwenmoe/infer/hf_import.py#L281)). Measured later (journal 068, peak memory footprint, Granite): **2.77 GiB for bf16 against 5.9-6.2 GiB** for the old build-fp32-first order, and no difference in fp32 (5.36 against 5.34 GiB). My first claim here, "5.35 GiB against 10.13", had a wrong baseline (section 2). The weights are identical to the old order's, bit for bit (tested, in both fp32 and bf16).
- **Proven against `transformers`** on a tiny random Granite MoE with all four scalars non-trivial: logits agree to under 1e-4 (fp32), every token is routed to the same experts with the same weights in every layer, and greedy tokens equal `generate()`'s, with and without tied embeddings.
- **The parameter count is exact.** Built on the meta device from Granite's real `config.json`, the model has **1,334,625,280** parameters (428,655,616 active), equal to journal 066's derivation and to `count_params`.
- **29 new tests, 26 of 26 planted bugs caught.** One behaviour change for the dense path: a checkpoint whose stored `lm_head.weight` differs from its tied embedding now raises instead of silently overwriting the embedding.

## The question

Task 26's text asks for a second family in the importer, each architecture gap as an off-by-default knob, and tests on a tiny random model of the family: logits against `transformers`, greedy tokens, the analytic parameter count, and every refusal. The distinctive difficulty is that nothing about Granite can be checked against the real thing here until its 5.16 GiB are downloaded, so the tests have to be strong enough that a mapping bug cannot hide in the tiny model.

## Terms

(Mixture-of-experts, router, top-k, expert and GiB are defined in [066](066-choosing-the-real-moe.md).)

- **Residual stream.** The running vector `x` of each token that every sublayer adds its output to: `x ← x + branch(x)`. Layers do not replace it; they accumulate into it.
- **Multiplier.** A fixed number a model's author chose and trained with; it is part of the model, like a weight, and must be applied exactly at inference.
- **Fused tensor.** Several weight matrices stored as one array. Granite stores one layer's 32 experts' gate and up matrices as a single `(32, 1024, 1024)` tensor.
- **Streaming (a loader).** Reading a file one piece at a time into the final destination instead of reading it all into memory and then converting.
- **Meta device.** A PyTorch device whose tensors have shapes and dtypes but no storage, so a 1.3-billion-parameter model can be "built" to count its parameters.

## How it fits together

```mermaid
flowchart LR
    ids["token ids"] --> E["embedding lookup"]
    E -->|"x embedding_multiplier (12)"| X0["residual stream"]
    X0 --> B["block ×24"]
    B --> N["final RMSNorm"] --> H["lm_head (tied)"]
    H -->|"÷ logits_scaling (6)"| L["logits"]
    subgraph block
      direction TB
      n1["RMSNorm"] --> A["attention<br/>scores × attention_scale (1/64)"]
      A -->|"× residual_multiplier (0.22)"| a1["x + …"]
      a1 --> n2["RMSNorm"] --> M["router + 8 of 32 experts"]
      M -->|"× residual_multiplier (0.22)"| a2["x + …"]
    end
```

The values in brackets are Granite-3.0-1B-A400M's. Everything else is already ours: pre-norm RMSNorm, GQA with rotate-half RoPE at θ = 10,000, SwiGLU experts, a softmax router.

## 1. The four scalars

| field | where | meaning | default (old behaviour) | Granite |
|---|---|---|---|---|
| `attention_scale` | `Attention` ([attention.py:130](../../qwenmoe/model/attention.py#L130)): `scale=` on both SDPA calls, `*` instead of `/ sqrt(hd)` in the trace | scores are multiplied by this | `None` = 1/√head_dim, no kwarg passed | 0.015625 = 1/64 (default would be 1/8) |
| `embedding_multiplier` | `QwenMoEModel` ([transformer.py:158](../../qwenmoe/model/transformer.py#L158)) | lookup × this before block 0 | 1.0, operation skipped | 12 |
| `residual_multiplier` | `TransformerBlock` ([block.py:31](../../qwenmoe/model/block.py#L31)) | each branch output × this before it is added | 1.0, operation skipped | 0.22 |
| `logits_scaling` | `QwenMoEModel` ([transformer.py:176](../../qwenmoe/model/transformer.py#L176)) | logits ÷ this | 1.0, operation skipped | 6 |

Each is checked against an independent statement of what it means, not against a copy of its own code ([`tests/test_granite_knobs.py`](../../tests/test_granite_knobs.py)): logits scaling gives the unscaled logits divided by `s`, bit for bit (and so the same greedy token); the embedding multiplier equals an embedding table whose rows were multiplied; the residual multiplier equals every `w_o` and every expert `w_down` multiplied (the two branches end in linear maps); the attention scale equals `w_q` multiplied by `s·√head_dim`. Models use `init_std = 0.6`, because the default-init tiny models of this project are nearly context-blind and would let a knob that does nothing pass. Validation is tested too: all four must be positive; `attention_scale` is GQA-only (MLA has its own scale; the DeepSeek family would add it); the embedding and logits scalars are refused together with MTP heads, which do not mirror them.

Two things the numbers in the [math doc](../../docs/math/inference-engineering/067-granite-import.md) make concrete. The attention scale is a softmax temperature: on raw scores (64, 32, 1) a scale of 1/8 gives weights (0.981647, 0.017979, 0.000373), while Granite's 1/64 gives (0.504999, 0.306297, 0.188704). And greedy decoding cannot see `logits_scaling` at all, because dividing by a positive number keeps the order of the logits.

**Two choices worth stating.** The trace path ([`forward_with_trace`](../../qwenmoe/model/transformer.py#L233)) records each sublayer's output *before* the residual multiplier, and `embeddings` *after* the embedding multiplier (it is what block 0 consumes). And the default path does not multiply by 1.0: it skips the operation, so no extra kernel launch is added to a model that does not use the knob.

## 2. The importer

**Config.** `config_from_hf` dispatches on `model_type`. For `granitemoe` it carries over experts, top-k, widths and the four scalars, and raises `ValueError` for: attention bias, MLP bias, rope scaling (either spelling), an activation other than SiLU, an RMSNorm epsilon other than 1e-6, a stated `head_dim` that is not `d_model / heads`, and a `hidden_size` not divisible by the heads. Any other `model_type` is refused. `transformers` also has `granitemoeshared` (I believe the 3.1 generation, not checked); it is refused, deliberately, because its name map and shared experts are not implemented here.

**Names.** One tensor can now supply several of ours. `convert_tensor` returns `(our name, tensor)` pairs: the router goes to `blocks.i.moe.router.gate.weight`; `block_sparse_moe.input_linear.weight`, shape `(32, 1024, 1024)` = `(experts, 2·d_ff, d_model)`, is split per expert, gate rows `[:d_ff]` then up rows `[d_ff:]` (the order Hugging Face's `GraniteMoeExperts` reads with `.chunk(2)`); `output_linear.weight`, `(32, 1024, 512)`, gives each expert's `w_down`. Shapes are checked before splitting. A name that maps to nothing raises `KeyError`; a parameter set twice raises `ValueError` (this check is new and also applies to the dense family); a parameter never set raises `KeyError`, as before.

**The stored `lm_head.weight`.** Granite ties its embeddings, yet its file also stores `lm_head.weight` (the Hub's 1,384,956,928 parameters are 50,331,648 more than the model's 1,334,625,280). The importer holds it aside and, after loading, requires it to equal the embedding (in the model's dtype), else `ValueError`. Before this change a stored head in a tied dense checkpoint was copied over the embedding without a word. It never mattered for Qwen3-1.7B, whose file has no `lm_head.weight`; a checkpoint that disagreed with itself would have silently changed the embedding.

**The loader.** The old `load_qwen3` called `read_safetensors` (every tensor into one dict) and built the model in float32 before `.to(dtype)`. That is four bytes per parameter, even for a bf16 target. The new loader builds under `torch.set_default_dtype(dtype)` (restored afterwards, tested) and copies from `iter_safetensors`, a generator over `safe_open`: the model plus the held `lm_head` copy plus the tensor being read, **5.35 GiB** for Granite in fp32 (derived here; measured 5.36 in [068](068-the-real-moe-through-the-engine.md)).

**A correction to what I first wrote.** This paragraph said the old loader needed "the file plus an fp32 model", 5.16 + 4.97 = 10.13 GiB for Granite and about 170 GiB for Qwen3-30B-A3B. That added the file as if it were copied into memory. `safetensors` maps it, so its pages are reclaimable cache, not memory the process owns. Measured in 068 (macOS peak memory footprint): the old order 5.34 GiB in fp32, the same as streaming; in bf16 the old order 5.9-6.2 GiB against 2.77 GiB streaming. The saving is real only when the target dtype is narrower than fp32 (for Qwen3-30B-A3B in bf16, derived: 56.9 GiB streaming against about 114 GiB for an fp32 model first). Resident size reads 10.5 GiB in every case because it counts the mapped file. Position buffers stay float32 regardless ([065](065-preparing-for-the-gpu.md)): they are created float32 explicitly. The weights equal the old order's, because copying a float32 value into a bf16 parameter rounds once, exactly as converting afterwards did; the test compares every tensor of both paths, in fp32 and bf16, bit for bit, and fails if the loader reads the whole file.

**The name `load_qwen3` is now historical.** It loads any family in `FAMILIES` (dense Qwen3, Granite MoE), chosen by `config.json`. Renaming it would have touched every script that takes `--hf-dir`; the docstring says what it does, and `--hf-dir <granite folder>` therefore works in the benchmarks, the server and `gpu_session.py` as soon as the files exist.

## 3. Tests

[`tests/test_granite_import.py`](../../tests/test_granite_import.py) (14 tests; needs `--group realmodel`): a tiny random Granite MoE built in `transformers` (two layers, eight experts, top-3, all four scalars not 1, norm gains in 0.5-1.5, router and expert weights large enough that routing depends on the token), saved, loaded here:

- logits against `transformers` in fp32, tied and untied: max error under 1e-4, on logits whose scale is above 0.5;
- **the routing itself**: a forward hook on our router against `transformers`' `output_router_logits`, layer by layer: the logits agree, the chosen experts are identical, and the weights (Granite: softmax over the top-k logits; ours: softmax over all then renormalise) agree to 1e-5;
- greedy tokens equal `generate()` through `generate_batch` with the KV cache, three prompts of different lengths;
- the fused split, gate first, nothing lost (rebuilding the fused tensor from the pieces gives it back exactly);
- the config conversion and nine refusals; the name map, an unknown name, wrong shapes, a missing tensor, a duplicate; the tied-head check (equal accepted; different values and different shape refused); the untied head;
- the streaming loader against the old order (fp32 and bf16), and that it is lazy.

[`tests/test_granite_knobs.py`](../../tests/test_granite_knobs.py) (15 tests, no `transformers`): the defaults; each invalid value; the GQA-only and MTP restrictions; each scalar against its independent statement; the default scale written out equals the default; cached and uncached generation agree with the scalars on (the cached path uses the masked SDPA call); the trace path; and **the parameter count of the real Granite config**: built on the meta device from the committed `config.json`, 1,334,625,280 parameters (the tied matrix once), 428,655,616 active, equal to the derivation written again inside the test, to 066's, and to `count_params`.

**Mutation check: 26 of 26.** I planted each of these in turn and ran the new tests plus `test_config.py`: the scale dropped from the causal SDPA call and from the masked one; the trace dividing instead of multiplying; the attention branch's and the MoE branch's multiplier dropped, in `forward` and in the trace; the embedding multiplier dropped (forward and trace); the logits multiplied instead of divided (forward) and dropped (trace); gate and up swapped; up rows cut one row late; the down projection transposed; the router mapped to a wrong name; the tied-head check removed; duplicates accepted; each of the four scalars not carried from the config; the bias refusal and the epsilon refusal removed; the default dtype not restored; the loader reading the whole file; MLA allowed with a scale. Every one fails a test. All 14 import tests passed on the first run, which is why I ran this: a tiny model that passes everything is not evidence until something has been shown to fail it.

Full suite: **1704 passed, 2 skipped** (1675 before: 29 new, none removed; run with `--group realmodel`, 253 s). `docs/math/run_all_verify.py`: all verify scripts pass, including the new one.

## What went wrong along the way

- **My hand numbers were wrong, and the script caught them.** I wrote the attention weights for scale 1/64 as (0.504986, 0.306303, 0.188699); the formula gives (0.504999, 0.306297, 0.188704). The weights at scale 1/8 I had as (0.98001, 0.01795, 0.00204); the true values are (0.981647, 0.017979, 0.000373). The s = 6 probabilities were off in the fifth digit. All were recomputed from the formulas before the document was written, which is the standing rule (derive, never recall).
- **A "default scale" that was not.** The first module check compared Granite's 1/64 with `attention_scale=None`, but a head two wide has default 1/√2, not 1/8, so the "default" case was near one-hot for the wrong reason. The comparison now sets 1/8 explicitly.
- **A swap example that could not show a swap.** The first token I used to show a gate/up swap (all ones) saturates SiLU so completely that the swapped and unswapped outputs agree to 0.3%. It was replaced by a token whose gate and up values differ at SiLU's slope (right output (5.11741, 39.280552), swapped (6.993623, 39.998184)).
- **A memory claim with a wrong baseline.** I wrote that streaming cut Granite's load from 10.13 to 5.35 GiB. Measuring it (068) showed the old loader never used 10.13: the file is mapped, not copied. The correction is in section 2 and in the TL;DR.
- **A placeholder test.** I wrote, and deleted before it passed anything, a cached-decoding test whose body asserted only that a variable was not empty. It is replaced by a real cached-against-uncached greedy comparison.
- **The footer builder broke on my edit.** Three code references in `build_architecture_footer.py` (the residual add after attention, the one after the MoE, and the causal SDPA call) matched lines I had changed. They were updated to the new lines; the builder failing is how I found it.

## Limits

- **No real Granite weight has been loaded.** Unverified until the download: that the stored `lm_head.weight` equals the embedding (the importer will raise if not); that the fused-tensor gate-first order holds on the real file (it holds on `transformers`' own saved files and on its code); anything about the real model's behaviour. Nothing here says Granite's quality, speed or memory.
- **The loader's memory was derived here and measured afterwards** ([068](068-the-real-moe-through-the-engine.md)); the first derivation of the old loader was wrong (section 2).
- **The engine has not been run on this model.** Paging, the prefix cache, speculation and the gather path are exercised only through the existing tests on other models; the model axis of `tests/test_engine_matrix.py` is task 27.
- **Out of scope here, refused rather than guessed:** shared experts (Granite 3.1), MLA with a scale, MTP together with the embedding and logits scalars, rope scaling, biases.
- `transformers` 5.24.1 is the oracle; a different version may lay tensors out differently on save (the Hub's files, which this code reads, are fixed).

## Questions that might come to mind

**Why four knobs instead of one "Granite mode"?** Each is a different place in the model with a different test, and each default is the old behaviour; a mode flag would hide which scalar a result depends on. They are also reusable: DeepSeek-V2 needs the same attention scale (with a YaRN factor) when it is imported.

**Why does `forward` skip the multiplication at 1.0 instead of always multiplying?** The result is identical (multiplying by 1.0 is exact), but a model that does not use the knob should not pay for it, and `torch.compile` and CUDA graphs (task 5) will see one fewer operation per layer.

**Why check the stored `lm_head` instead of ignoring it?** Ignoring it would let a file that disagrees with itself load without comment. Checking costs one comparison of a 192 MiB tensor.

**Does this change the dense Qwen3 path?** `test_hf_import.py` passes unchanged (logits and greedy tokens against `transformers`, tied and untied); the old-order-versus-streaming comparison is tested on the Granite model, and the dense path runs the same code. It gains two checks: duplicate tensors and a tied head that differs from its embedding.

**What is next?** Task 27 puts a tiny random Granite on the engine matrix; the real weights (5.16 GiB, disk free 38 GiB at last measurement) are downloaded after the free disk is measured again, then fp32 parity against `transformers` on the real model is the first measurement.

## Sources

- IBM, [Granite 3.0 Language Models](https://github.com/ibm-granite/granite-3.0-language-models/blob/main/paper.pdf) (as linked from the [model card](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base)).
- `transformers` 5.24.1, `models/granitemoe/modeling_granitemoe.py` (router, experts, decoder layer, attention scale).
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202); Su et al., [RoFormer](https://arxiv.org/abs/2104.09864).
