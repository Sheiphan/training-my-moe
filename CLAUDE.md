# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Qwen-/DeepSeek-V2-era Mixture-of-Experts decoder-only transformer written from scratch in PyTorch (`qwenmoe/`), plus the material that explains it: an engineering journal (`journey_of_a_model/`), hand-derived math docs (`docs/math/`), notebooks, and static HTML pages (`site/`). No model library is wrapped. Python >= 3.12, managed with `uv`.

**Core convention: no fabricated numbers.** Every figure in the docs, notebooks and site comes from a real training log or a real forward pass through a real checkpoint. When a value is illustrative or a comparison is not apples-to-apples, the text says so where it is used. Keep to this when editing any doc.

## Commands

```bash
uv sync
uv run pytest -q                              # ~1750 tests
uv run pytest tests/test_moe.py -q            # one file
uv run pytest tests/test_moe.py::test_name -q # one test

# end-to-end smoke path (char-level tiny_shakespeare)
uv run python scripts/prepare_data.py --corpus tiny_shakespeare --tokenizer-type char
uv run python scripts/train.py --preset SMOKE_TEST --corpus tiny_shakespeare \
    --tokenizer-type char --total-tokens 200000 --output-dir runs/smoke_test
uv run python scripts/generate.py --checkpoint runs/smoke_test/checkpoints/step_1000.pt --prompt "ROMEO:"

uv run python docs/math/qwen-moe-from-scratch/verify_005_moe_layer.py   # one math-doc verify script (run from repo root)
uv run python docs/math/run_all_verify.py         # all of them; rewrites docs/math/verify-status.md, exits 1 on failure
uv run python site/check_site.py                  # every file the site/ pages reference exists and is git-tracked
uv run python scripts/build_inference_course.py [--check]   # regenerate (or check) site/inference/, the inference course
uv run python scripts/check_capacity.py --preset SCALE_300M   # will this config fit in memory on this machine?

# inference engineering (each bench takes --checkpoint runs/.../x.pt or --hf-dir <Qwen3-1.7B folder> (with `uv run --group realmodel`), and --device mps|cuda|cpu; see each script's docstring)
uv run python scripts/bench_infer.py --checkpoint <ckpt> --device mps      # baseline: TTFT, inter-token latency, tok/s of generate()
uv run python scripts/profile_decode.py --checkpoint <ckpt>                # where one decode step goes
# one benchmark per feature, same flags: scripts/bench_batch.py, bench_paged.py, bench_engine.py, bench_engine_overhead.py, bench_chunked.py, bench_prefix.py, bench_streaming.py, bench_speculative.py, quantize.py (task 16: perplexity, bytes, speed per quantization variant), bench_moe.py (task 17: experts touched, imbalance, estimated EP cost, gather path), bench_server.py (task 18: HTTP against in-process), load_test.py (task 23: open-loop sweep, overload, injected faults), capacity_plan.py (replicas from a measured curve; refuses to extrapolate) and replay.py (one workload file against ours / vLLM / SGLang). serve.py and the benchmarks take `--dtype float32|bfloat16`
uv run python scripts/serve.py --checkpoint <ckpt> --device mps --port 8000   # task 18: HTTP server; SIGTERM drains; task 23 adds --stall-timeout-s (watchdog), --socket-timeout-s, --send-buffer-bytes
uv run pytest tests/test_engine_matrix.py -q                               # the engine == generate() across every configuration (also on a Granite-shaped MoE)
uv run --group realmodel python scripts/hf_parity.py --hf-dir <Granite-3.0-1B-A400M folder>   # tasks 26-27: our model and engine against transformers on real weights, fp32
uv run --group realmodel python scripts/bench_moe.py --hf-dir <Granite folder> --device mps    # task 28: MoE measurements on the real router (--only picks sections; the stack section times the per-step expert copy)
uv run python scripts/gpu_smoke.py --tiny --device mps                     # the same on this machine's device, float32 and bfloat16 (task 5/19 preparation)
uv run --group realmodel python scripts/gpu_session.py ours --hf-dir <Qwen3-1.7B folder> [--checkpoint <ckpt>] --device mps --quick --max-seq-len 512 --name rehearsal   # the whole GPU session, small (--hf-dir: the model measured and compared; --checkpoint: our 300M model, correctness only); docs/runbook-gpu-session.md
uv run python scripts/watch_run.py runs/<name> [--once]       # health check of a live run's logs/train.jsonl
```

There is no linter or formatter configured. `main.py` is a placeholder.

`scripts/train.py` documents its long-run flags (WSD schedule, `--keep-last`/`--keep-every` checkpoint pruning, `--resume-from`, `--allow-schedule-change`) in its module docstring. Read that before launching a long run.

## Architecture

**Config is the single source of truth.** `qwenmoe/config.py` holds `ModelConfig`, `TrainConfig`, `DataConfig` as plain dataclasses with validation in `__post_init__`. There is no YAML or JSON layer. Named configs live in `configs/presets.py` as plain Python built with `dataclasses.replace`: `SMOKE_TEST` and `BASELINE` (original spec), `BASELINE_V2` and `FINEGRAINED` (modernized), `SCALE_100M` and `SCALE_300M` (scale-ups), and one-axis-off ablation variants (`POS_NOPE`, `ACT_GEGLU`, `MOE_LOSSFREE`, ...). Sizing constants such as `init_std` are recomputed per preset, so check them when adding a preset.

**Every modernization knob defaults to the pre-spec behavior.** Muon, WSD, bf16, sigmoid routing, router z-loss, MTP, QK-norm, KV cache, document masking, gradient accumulation and the rest are all off by default. A model built from an old config must stay bit-identical. Tests pin this. When adding a feature, add it as an off-by-default field and add a test that the default path is unchanged.

**Two forward paths per attention/MoE module.** `forward` is the fast production path (fused `F.scaled_dot_product_attention`, batched expert dispatch). `forward_with_trace` is an explicit, slower mirror that records intermediates into `TraceBundle`/`LayerTrace` (`qwenmoe/model/trace.py`). It is used by `qwenmoe/viz/`, `scripts/export_trace.py`, and the math-doc verify scripts. Both are mirrored across `Attention`, `MLAAttention`, `MoELayer`, `TransformerBlock` and `QwenMoEModel`. A change to the math in one path must be made in the other, and the two are tested to agree numerically.

**Layout of `qwenmoe/`:**
- `model/`: `rmsnorm`, `positional` (RoPE/NoPE/ALiBi behind one hook interface), `attention` (GQA and MLA), `moe` (router, experts, shared experts, `AuxLossBalancer` and `LossFreeBalancer`), `block`, `transformer`, `mtp`, `kv_cache`, `generate`
- `tokenizer/`: `CharTokenizer` and a from-scratch byte-level BPE, behind a `build_tokenizer` factory
- `data/`: corpus download, tokenize, cache, `TokenDataset`, fixed-slice and step-offset samplers
- `train/`: `trainer.py` (the large one: `Trainer`, `lr_multiplier`, checkpointing and pruning, JSON-lines logging), `optim.py` (AdamW param groups, Muon, `CombinedOptimizer`), `scaling.py` (param counts, Chinchilla budget), `compare.py` (compute-matched comparisons)
- `viz/`: trace capture (`capture_trace`), used by `scripts/export_trace.py` and the trace tests
- `infer/`: inference engineering (branch `inference-engineering`; spec in `.kiro/specs/inference-engineering/`; every `EngineConfig` knob is off by default, so the engine with everything off is the continuous-batching baseline):
  - Measuring: `budget` (KV bytes, roofline arithmetic, no model built), `hardware` (measures bandwidth and matmul throughput), `workload` + `bench` + `backends` (benchmark harness over `generate()`).
  - Batching and cache: `batch` (static batched generation, `generate_batch`), `paged_cache` (paged KV cache: `BlockPool`/`BlockTable`, gather-then-attend; `generate_batch(kv_pool=...)`).
  - The engine: `request` + `scheduler` + `engine` (continuous batching, preemption by recompute) with `engine_bench` (replays a workload against it and a static-batching server). Behind `EngineConfig`: `chunked_prefill`, `prefix_caching` (`prefix_cache`), `speculative` = off/ngram/mtp (`speculative`: drafters, one verify forward per decode row, rollback with `BlockTable.truncate`), `weight_quant` = none/int8/int4 and `kv_quant` = none/int8 (`quant`: `QuantLinear` stores codes and per-group scales and dequantizes before the matmul, so it saves memory but is measured *slower*; `quantize_model` converts a model, never the router, norms, embedding or MTP head), `moe_gather_threshold` (a small-batch expert path, `dispatch_gather`; `moe_stats` measures experts touched and imbalance from real routing, `ep_model` is an *estimated* expert-parallel model), and, via `Engine(tokenizer=...)`, `streaming` (per-request seeds `SamplingParams.seed`, stop strings, incremental detokenization, async iterator).
  - Serving: `server` (`InferenceServer`: `/v1/completions` with SSE, `/healthz`, `/readyz`, `/metrics`, 429/503 + `Retry-After`, disconnect => cancel, SIGTERM drain; **one engine thread owns all engine state**, handlers talk to it through queues) and `metrics` (Prometheus text, fixed histogram grids). Run with `scripts/serve.py`; `scripts/bench_server.py` measures HTTP against in-process. Task 23 adds `capacity` (sizing a fleet from a measured curve, labelled *estimated*, refusing to extrapolate) and `loadtest` (open-loop HTTP load and fault injectors), a watchdog for a wedged engine step, and `deploy/` (Dockerfile and Kubernetes manifests, run on a one-node minikube with a CPU test image by `deploy/verify_minikube.py`, never on a GPU or multi-node cluster; that script refuses any API server not on localhost) with `docs/runbook-inference-serving.md`.
  - Precision and devices (journal 065): `precision` (`--dtype`, `to_inference`), `smoke` (the correctness check for a device: **in bf16 do not expect token equality**, errors are judged against float32), `gpu_profile`. Position buffers (`positional._Float32Buffers`) and sampling stay float32 whatever the weights are; a new buffer or sampling path must keep that. Nothing has run on CUDA yet.
  - Real model: `hf_import` (a pretrained dense Qwen3 into `ModelConfig(ffn_type="dense")`, or Granite-3.0 MoE; needs the opt-in group `uv sync --group realmodel`, otherwise `uv sync` removes `transformers`).
  - **Plan (2026-12-06):** the 300M MoE is not trained further (`runs/fineweb_300m/checkpoints/step_1231.pt` stays as the correctness checkpoint, never the model measured against vLLM/SGLang). Phases 0-5 finish on dense Qwen3-1.7B; a real pretrained MoE is Phase 6 (tasks 25-30). Task 25 is done (journal 066, no code): the real MoE is **Granite-3.0-1B-A400M, on the laptop** (fits in fp32; no GPU needed for tasks 26-28; four scalar knobs plus a fused-expert split); Qwen3-30B-A3B was the first pick and was withdrawn (needs an 80 GB card). The loader builds the model in the target dtype and streams the file (the old one built an fp32 model first: 4 bytes per parameter even for bf16). Task 26 is done (journal 067): `hf_import` loads Granite MoE (`config.json` `model_type` `granitemoe`) through four new off-by-default `ModelConfig` scalars (`attention_scale`, `embedding_multiplier`, `residual_multiplier`, `logits_scaling`) and a streaming loader; checked on tiny random Granite models, then (task 27, journal 068) on the real weights: `uv run --group realmodel python scripts/hf_parity.py --hf-dir <Granite folder>` compares fp32 logits, routing and greedy tokens with `transformers` (max logit difference 7.6e-5); the engine passed the matrix unchanged. `generate()` and the HTTP server do not stop at the model's end-of-text token (`SamplingParams.stop_token_ids` does). Task 28 (journal 069): `scripts/bench_moe.py --hf-dir <Granite folder>` re-runs the MoE measurements on the real router (a step reads ×2.53 the active bytes at batch 8; real routing touches fewer experts than chance, predicted by each expert's popularity; two layers have an expert every token chooses) and `moe_stats.StackTimer` shows the per-step expert-weight copy (`_stack_expert_weights`) is 26-31% of a measured decode step on this laptop (MPS, fp32). Task 30 (journal 070) closes Phase 6 on the laptop: dense Qwen3-1.7B against Granite in the same `bench_batch.py` harness (MPS, fp32) shows Granite reading 1.4-4× fewer bytes yet taking 1.7-2.4× longer per decode step (×10 its byte floor against ×1.5 for the dense model; 71% of the MoE's gap is unexplained). The GPU run against vLLM/SGLang is task 29 (needs a rented GPU, not done). Quantizing Granite is the planned demonstration (journal 061 code). Source: the "Plan revision, 2026-12-06" block in `.kiro/specs/inference-engineering/tasks.md`.
  - The oracle for all of it is `generate()` under greedy decoding: `tests/test_engine_matrix.py` runs the engine over cache layout x chunked x prefix cache x speculation x pool size and requires every request to equal `generate()` alone. A new engine feature adds an axis there.

`scripts/train.py` builds `TrainConfig` by matching argparse destinations to dataclass field names, and a test fails if any `TrainConfig` field becomes unreachable from the CLI. Adding a `TrainConfig` field means adding a flag for it.

**Gitignored inputs.** `runs/` (checkpoints and logs), `.cache/` (prepared corpora) and `content/` are not tracked. The generated site data is committed, but regenerating it (`scripts/render_model_figure.py`, `render_tensor_walk.py`, `run_ablation_study.py`, `export_trace.py`, `docs/math/build_architecture_footer.py`) needs a local training run first. The two `render_*` scripts also shell out to `node`. `check_site.py` should pass after any change under `site/`.

## Branches are versions

Branches stack as project versions: root -> `moe-modernization` -> `scaling-improvements` -> `cuda-h100` -> `docs-and-site`, with `model-development` as a separate side branch. `main` is the GitHub default branch and follows the latest tip (`docs-and-site`). Manim was removed from the project's latest code; the older version branches still contain it as history. The plan is one squashed commit per version, which rewrites every branch above the one squashed. Use the `branch-versions` skill before squashing, rebasing or adding a branch.

## Docs conventions (journal and math docs)

- `journey_of_a_model/<spec>/NNN-*.md` is one numbered entry per implementation step, indexed in `journey_of_a_model/README.md`. `<spec>` is the folder named after the `.kiro/specs/` spec it belongs to (`qwen-moe-from-scratch` 001-016, `moe-modernization` 017-045, `inference-engineering` 046+). Entries 001-044 map 1:1 to tasks in `.kiro/specs/*/tasks.md`, which hold the requirements, design and task lists the project was built from. The journal's documentation standard is in that README: define every term, include a Mermaid diagram, a "Questions that might come to mind" section and sourced paper links, and give full derivations with worked numeric examples.
- `docs/math/<spec>/NNN-*.md` mirrors a journal number (same `<spec>` folder) and carries a runnable `verify_NNN_*.py` beside it that pins the doc's hand-computed numbers into the real `qwenmoe/` module and asserts them. A number in a math doc that its verify script doesn't reproduce is a bug in the doc. After editing a doc's numbers or the code it describes, run its verify script.
- Docs link to code as relative paths with a line anchor (e.g. `qwenmoe/model/block.py#L46`). Moving code can break those line anchors, so check the links in docs that cite code you changed.
- `site/inference/` is the inference course: one lesson page per implemented task of `.kiro/specs/inference-engineering/`, with a timeline. The pages are generated from `scripts/inference_course_lessons.py` by `scripts/build_inference_course.py`; the calculators' arithmetic is `site/inference/js/course-logic.js`, which `tests/test_site_inference.py` replays against the real Python (and which also syntax-checks every site script). A new inference task adds a lesson to that file, then rebuild.
- `site/` pages are plain HTML with vendored D3/KaTeX under `site/shared/lib/` and open from `file://` with no server or build step. Don't introduce a bundler or runtime fetches that break offline use.
