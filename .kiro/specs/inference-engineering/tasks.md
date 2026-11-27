# Implementation Plan

> Convention (carried over from the parent specs, Requirement 14): a task is
> not "done" until its journal entry exists (`journey_of_a_model/inference-engineering/NNN-slug.md`,
> numbering continues from **046**, assigned in task order, indexed in
> `journey_of_a_model/README.md`: every term defined before use, at least one
> Mermaid diagram, a "Questions that might come to mind" section, sourced
> paper links, full derivations with a hand-worked numeric example). Where the
> entry states hand-computed numbers it also gets a `docs/math/inference-engineering/NNN-*.md` and a
> `verify_NNN_*.py` beside it that pins them to the real module, and
> `uv run python docs/math/run_all_verify.py` stays green.
>
> Invariants for every task:
> - `uv run pytest -q` passes with a count `>=` the pre-task count (533
>   collected at branch time: 531 passed, 2 skipped).
> - Any touched existing path has a test pinning "new argument absent =>
>   `torch.equal` to today".
> - **No fabricated numbers.** Every figure in a doc comes from a recorded
>   run, with hardware, versions, flags and workload next to it. Estimates are
>   labelled estimated. Tasks tagged `[GPU]` need a rented GPU and are not
>   attempted on the laptop.
> - The oracle for every decode path is `generate()` under greedy decoding.
>
> Syllabus weeks refer to `inference_engineering/SYLLABUS.md`.

## Phase 0 - Foundations (syllabus weeks 1-2)

- [x] 1. Config scaffolding for the engine and server
  - Add `EngineConfig` and `ServeConfig` to `qwenmoe/config.py` with every
    field from design.md and the `__post_init__` validation listed there.
    Create the empty `qwenmoe/infer/` package (`__init__.py` only).
  - No behavior wired yet: every field is inert until its task below.
  - Extend `tests/test_config.py`: each default constructs; each invalid value
    raises `ValueError`. Extend the "every config field is reachable from the
    CLI" test to cover the new dataclasses (it will fail until each script that
    owns a field adds its flag, so mark unreachable fields with an explicit,
    reviewed allow-list that later tasks shrink to empty).
  - Journal: the branch decision (why `main` rather than `cuda-h100`, and how
    to rebase if that choice is reversed), the scope of this spec, and what is
    deliberately out of scope (a checkpoint exporter, swapping to CPU, a fused
    paged-attention kernel).
  - _Requirements: 3, 5, 7, 8, 10, 14.1_

- [x] 2. KV budget and roofline calculator
  - `qwenmoe/infer/budget.py`: `kv_bytes_per_token`, `weight_bytes`,
    `max_concurrent_sequences`, `decode_step_lower_bound_s`,
    `arithmetic_intensity`, as pure arithmetic with hardware as arguments
    (design.md). Reuse `train/scaling.py`'s parameter counts rather than
    re-deriving them. GQA and MLA both covered; MLA's size comes from the
    latent plus RoPE key (`MLAAttention.kv_cache_elements_per_token`).
  - Tests: GQA vs MLA bytes per token agree with a real `LayerKVCache` /
    `LatentKVCache` `nbytes` after one token; `max_concurrent_sequences` is
    exact (N real sequences allocate on this machine's CPU, N+1 does not);
    the estimate is pure arithmetic (no model built) so it cannot OOM.
  - Journal + math doc + verify script: prefill vs decode and why decode is
    bandwidth-bound; derive the KV formula and the decode-step lower bound;
    worked example for `BASELINE_V2` and `SCALE_300M` with **hardware inputs
    taken from a measurement on this machine**, building on
    `docs/math/moe-modernization/044-mfu-and-the-roofline.md`. MoE caveat: bytes read per step
    is not total weight bytes.
  - Syllabus weeks 1-2. _Requirements: 1.1, 1.2, 1.3, 14.1, 14.2_

- [x] 3. Workload definitions and the benchmark harness
  - `qwenmoe/infer/workload.py` (`Workload`, distributions, seeded sampler,
    JSON round-trip) and `qwenmoe/infer/bench.py` (`Backend` protocol,
    open- and closed-loop drivers, per-request records, p50/p95/p99, goodput
    against an SLO, JSON-lines output including hardware, torch version, dtype
    and flags). `scripts/bench_infer.py` runs a workload file against a backend.
  - First backend: a thin adapter over today's `generate(use_kv_cache=...)`,
    one request at a time. This is the **baseline every later task is
    measured against.**
  - Tests: percentile and goodput arithmetic on hand-built records; the
    workload sampler is deterministic given a seed; open-loop arrivals do not
    depend on completions (checked with a fake clock).
  - Experiment (laptop): measure the baseline. Tokens/s and TTFT/TPOT of
    `generate()` with and without the KV cache against prompt length, on a
    real checkpoint, recording device, dtype and torch version. Include the
    run's `workload.json` and raw JSON lines under `runs/`.
  - Journal: open vs closed loop, why means mislead, percentile definitions,
    the baseline numbers (measured) and their limits (single request, MPS or
    CPU caveats from journals 035 and 041).
  - Syllabus weeks 1 and 10. _Requirements: 1.4, 1.5, 1.6, 12.3, 14.3_

- [x] 4. Checkpoint - tests green, journal and math doc indexed, `run_all_verify.py`
  passes, `CLAUDE.md` still true.

## Phase 1 - Single-request speed (syllabus weeks 3-5)

- [x] 5. Decode profile and the cost of each piece (laptop, then `[GPU]`)
  - **Status: laptop half done (journal 049); the `[GPU]` half is not attempted and stays open for the GPU session.**
    Prepared (journal 065): CUDA device events and peak memory in `profile_decode.py`, untested on a GPU. **Not prepared:** the
    `torch.compile` / CUDA graphs comparison below.
  - Profile one decode step with the PyTorch profiler at batch 1 on the laptop:
    per-op time for embedding, attention, router, expert dispatch, expert
    GEMMs, LM head, sampling. Reuse `scripts/` profiling conventions from
    journal 044.
  - `[GPU]` (one short session, can share a session with task 20): repeat on
    CUDA, with and without `torch.compile` and CUDA graphs on the decode step.
    Record launch overhead as a fraction of step time at batch 1.
  - No new library code unless a fix is needed; if so it is off by default
    with a default-identical test.
  - Journal: reading a profiler trace, where decode time goes, which part is
    kernel launch overhead, and what is **not** measured.
  - Syllabus weeks 3-5. _Requirements: 1.4, 14.3_

## Phase 2 - The engine (syllabus weeks 6-8)

- [x] 6. Per-row positions and padding masks in the model
  - **Status: done (journal 050). `token_mask` is deferred to task 7, where `MoELayer` first honors it.**
  - **Start by reading `qwenmoe/model/positional.py`** and confirm whether
    `RoPE`, `NoPE` and `ALiBi` accept `(B, S)` positions; extend them if not.
  - `QwenMoEModel.forward` gains optional `positions`, `attn_mask`,
    `token_mask` (design.md). Thread them through `TransformerBlock`,
    `Attention` and `MLAAttention`. `attn_mask` composes with
    `document_mask`. `forward_with_trace` is unchanged.
  - Tests: arguments absent => `torch.equal` to today for
    rope/nope/alibi x GQA/MLA x with/without cache; per-row positions with all
    rows equal => `torch.equal` to the shared-arange path; a left-padded row
    matches the same row unpadded.
  - Journal + math doc + verify script: why a batch with different lengths
    needs per-row positions and a mask; the left-padding layout worked by hand
    for three prompts.
  - Syllabus week 7 prerequisite. _Requirements: 2.2, 2.4_

- [x] 7. MoE routing ignores padding
  - **Status: done (journal 051). This repo has no expert-capacity limit, so the leak is in the statistics, balancer, aux loss and experts read, not in real tokens' outputs.**
  - `MoELayer.forward` (both `dispatch_batched` and the loop path) honors
    `token_mask`: masked positions are dropped before routing, take no expert
    capacity, are excluded from load statistics and balancer updates, and
    receive zeros back. Default `None` => unchanged.
  - Tests: a real token's output is unchanged by adding pad rows (MoE config
    with capacity pressure, so a leak shows); `token_mask=None` =>
    `torch.equal`; balancer state is untouched by pads.
  - Journal: why padding is a correctness bug in a MoE and invisible in a
    dense model, with the failing case reproduced before the fix.
  - _Requirements: 2.1, 2.2, 2.4_

- [x] 8a. Real-model bridge (added during task 8; journal 052)
  - `ModelConfig.ffn_type` (`"moe"` default | `"dense"`), `qwenmoe/infer/hf_import.py` (config
    conversion with refusals, name map, strict loading, tokenizer adapter), opt-in `realmodel`
    dependency group. Dense support in `count_params`, `estimate_params`, `budget.py`,
    `scripts/profile_decode.py`; `forward_with_trace` exempt (stated in code).
  - Tests: default `"moe"` and unchanged outputs; validation; analytic parameter count equals the
    built model; a dense FFN equals a 1-expert MoE; logits and greedy tokens equal
    `transformers`' on a tiny random Qwen3 (tied/untied, two RoPE bases); refusals; strict loading.
  - Experiment: the real Qwen3-1.7B in fp32 on this machine: logit and greedy-token parity with
    `transformers`, parameters and KV bytes per token against our model, and its own baseline.
  - From here on every experiment journal has a Part A (our model) and a small Part B (this model),
    per Requirement 15. _Requirements: 15_

- [x] 8. Batched generation
  - `qwenmoe/infer/batch.py::generate_batch` per design.md: left-pad,
    per-row positions and masks, per-row stop tracking, per-row max length.
  - Tests: for 2-8 prompts of different lengths, greedy output equals
    `generate()` per prompt (parameterized over positional scheme, GQA/MLA,
    softmax/sigmoid routing, cache on/off); one row finishing early does not
    change the others; `generate()` itself is unchanged.
  - Experiment: tokens/s against batch size on the baseline workload; find
    where it stops scaling and compare with the roofline from task 2.
  - Journal: static batching, the pad waste in numbers, the roofline
    prediction vs measurement. Say plainly where they disagree.
  - Syllabus weeks 1 and 7. _Requirements: 2, 1.2_

- [x] 9. Paged KV cache
  - `qwenmoe/infer/paged_cache.py`: `BlockPool`, `BlockTable` (with
    `truncate`), `PagedLayerKVCache`, `PagedLatentKVCache`, `OutOfBlocks`;
    preallocated per-layer storage; `build_paged_kv_cache`. The cache
    implements `append`/`length`/`nbytes` so attention is unchanged; the
    gather returns contiguous `(k, v)` and the engine supplies the matching
    `attn_mask`.
  - Tests: gathered K/V are `torch.equal` to a contiguous cache's, across
    block boundaries, for GQA and MLA; greedy output equals the contiguous
    cache's, ragged batches included; exhaustion raises `OutOfBlocks`; every
    block freed exactly once under a seeded random alloc/free/truncate loop.
  - Experiment: for a mixed-length workload, memory **reserved vs live** for
    contiguous-with-max-length allocation, contiguous-with-growth and paged
    at several block sizes, and the decode-step time with gather. Measured on
    this machine, so the paging-vs-copy cost is separated in the write-up.
  - Journal + math doc + verify script: internal and external fragmentation,
    the worst-case waste per sequence (at most `block_size - 1` tokens) worked
    by hand, block-table indexing.
  - Syllabus week 6. _Requirements: 3_

- [x] 10. Continuous-batching engine
  - `qwenmoe/infer/request.py`, `scheduler.py`, `engine.py` per design.md:
    states, admission against `max_num_seqs`, `max_num_batched_tokens` and
    block headroom, FCFS within priority, preemption by recompute,
    cancellation, timeouts, per-iteration JSON-lines stats, injected clock.
    Whole-prompt prefill only in this task.
  - Tests (fake clock, stub model for schedules): exact admission and
    preemption schedules for hand-built arrivals; a preempted request keeps
    its arrival time and finishes; cancel frees blocks by the next step; the
    seeded random property loop (random arrivals, lengths, pool sizes) keeps
    every invariant in design.md. Oracle: every finished request equals
    `generate()` under greedy decoding.
  - Experiment: the engine on the task 3 workload against static batching
    (task 8) and the one-at-a-time baseline: throughput vs p99 latency curve.
  - Journal: iteration-level scheduling with a timeline drawn for three
    requests under static vs continuous batching, preemption cost, what the
    curve's knee means.
  - Syllabus week 7. _Requirements: 5.1, 5.2, 5.3, 5.5, 5.6, 5.7_

- [x] 11. Chunked prefill
  - Scheduler splits a long prompt into `prefill_chunk_tokens` chunks and
    schedules chunks together with decodes in one iteration (two forward calls
    per mixed iteration, per design.md). Off by default.
  - Tests: `chunked_prefill=False` => schedules and outputs identical to
    task 10; chunked greedy output equals the oracle for prompts shorter, equal
    to and longer than the chunk size, including a chunk boundary on a block
    boundary; a long prompt no longer blocks decodes (asserted from the
    schedule).
  - Experiment: TPOT p99 of short requests while a long prompt prefills, with
    chunking off and on.
  - Journal: head-of-line blocking, the chunk-size trade (smoother TPOT vs
    slower long-prompt TTFT) with measured numbers.
  - Syllabus week 7. _Requirements: 5.4, 5.6_

- [x] 12. Prefix caching
  - `qwenmoe/infer/prefix_cache.py`: chained block hashes, hit verified
    against stored token ids, refcounts, copy-on-write on a shared partial
    block, LRU of zero-ref blocks, hit-rate counters. Off by default.
  - Tests: disabled => identical to task 10; a hit produces the oracle's
    greedy output; shared blocks are never mutated; a forced hash collision is
    a miss, not a wrong answer; eviction only reclaims zero-ref blocks; the
    seeded property loop from task 10 still passes with the cache on.
  - Experiment: a workload with a shared system prompt at several shared
    fractions: TTFT and hit rate against the no-cache engine.
  - Journal: the chained-hash design, why a block's key includes its parent,
    copy-on-write, hit rate vs TTFT, the eviction policy's failure modes.
  - Syllabus week 6. _Requirements: 4_

- [x] 13. Per-request sampling and streaming
  - `Request` carries `SamplingParams`; the engine applies them per row using
    the existing `_sample_next` logic; per-request `torch.Generator` from the
    seed; `qwenmoe/infer/streaming.py` with incremental detokenization (no
    split multi-byte characters) and stop-string hold-back.
  - Tests: a mixed batch (greedy, sampled, different top-k/top-p/min-p)
    gives each row what it would get alone; a seeded request's output is
    identical regardless of batch-mates; stop strings spanning tokens; a
    multi-byte character split across tokens is emitted whole.
  - Journal: what a stop string must hold back and why, the detokenization
    boundary problem with byte-level BPE.
  - Syllabus weeks 7 and 9. _Requirements: 6_

- [x] 14. Speculative decoding
  - `qwenmoe/infer/speculative.py`: `NgramDrafter`, `MTPDrafter` (read
    `model/mtp.py` and `_mtp_losses` first, per design.md), verify forward,
    greedy and rejection-sampling acceptance, `BlockTable.truncate` rollback.
    Off by default; engine reports acceptance rate and tokens per forward.
  - Tests: greedy output is token-identical to non-speculative for every
    drafter, draft length and batch composition; rollback across a block
    boundary; a tiny-vocabulary distribution test of the sampling rule with
    the sample size and chi-square bound stated in the test.
  - Experiment: acceptance rate and end-to-end speedup against batch size, for
    each drafter on a real checkpoint, including the batch size where it stops
    helping. If acceptance is near zero, report it and the cause (design.md
    risk 5); do not tune it away.
  - Journal + math doc + verify script: the acceptance rule and a proof that
    it preserves the target distribution, the expected tokens per forward as a
    function of acceptance rate (worked by hand), why high batch sizes erode
    the gain.
  - Syllabus week 8. _Requirements: 7_

- [x] 15. Checkpoint - full suite and `run_all_verify.py` green; the engine
  reproduces `generate()` under greedy decoding in every configuration
  (cache paged/contiguous, chunked on/off, prefix cache on/off, speculation
  off/ngram/mtp) in one matrix test; update `CLAUDE.md` with the
  `qwenmoe/infer/` layout and commands.

## Phase 3 - Production shape (syllabus weeks 9-10)

- [x] 16. Quantization
  - `qwenmoe/infer/quant.py`: `QuantLinear` (int8, int4 packed, per-group
    scales), the converter and its allow-list (router, norms, embeddings
    excluded), int8 KV cache. `scripts/quantize.py`. Off by default.
  - Tests: quantization off => `torch.equal`; round-trip error bounded by half
    a quantization step per group; the converted model's greedy output equals
    the original's on a real checkpoint for a stated number of tokens, or the
    divergence point is reported; packed int4 round-trips every nibble.
  - Experiment: on one real checkpoint and eval slice, perplexity, bytes and
    decode tokens/s for fp32/bf16, int8, int4, and int8 KV. Report whether the
    kernel is dequantize-then-matmul (it is) and what that means for speed.
  - Journal + math doc + verify script: the quantization scheme and error
    bound derived, a 4-value worked example, why decode (bandwidth-bound)
    benefits and prefill does not, why the router stays in full precision.
  - Syllabus week 4. _Requirements: 8_

- [x] 17. MoE inference behavior
  - `qwenmoe/infer/moe_stats.py`: distinct experts touched per step by batch
    size, expert weight bytes read, per-expert load and the imbalance factor,
    computed from real routing. `qwenmoe/infer/ep_model.py`: the analytic
    all-to-all and straggler model (link bandwidth an argument, every output
    labelled estimated). The gather expert path behind
    `moe_gather_threshold`.
  - Tests: gather path greedy output equals `dispatch_batched`'s; threshold 0
    => `torch.equal` to today; the touched-experts count equals a brute-force
    count from the trace; the EP model reproduces a hand-worked case.
  - Experiment: on a real checkpoint and real text, the touched-experts curve
    against batch size and the measured imbalance factor; from them, the
    bytes actually read per step vs a dense model of equal active parameters.
  - Journal + math doc + verify script: why "MoE is cheap at inference" holds
    for FLOPs but not necessarily for bytes at small batch, the imbalance
    factor and the straggler cost, worked by hand.
  - Syllabus week 12. _Requirements: 9_

- [x] 18. Serving surface
  - `qwenmoe/infer/server.py`, `metrics.py`, `scripts/serve.py`: `/v1/completions`
    (documented subset) with SSE streaming, `/healthz`, `/readyz`,
    `/metrics` (Prometheus text), bounded queue with `429`/`503` and
    `Retry-After`, disconnect => abort, SIGTERM drain. Engine thread owns all
    engine state.
  - Tests (in-process server, `SMOKE_TEST` model, ephemeral port): complete
    and streamed responses match the engine; a mid-stream disconnect frees
    blocks; a full queue returns `429` with `Retry-After`; SIGTERM-style drain
    finishes in-flight requests and rejects new ones; `/readyz` is false until
    warm-up completes; the metrics text parses and the histograms are
    monotonic.
  - Experiment: `bench_infer.py` against the HTTP server vs in-process, to
    isolate HTTP and detokenization overhead. (Done as `scripts/bench_server.py`,
    which drives the engine workload instead of `bench_infer.py`'s `generate()`.)
  - Journal: the request path end to end (diagram), readiness vs liveness for
    a slow-loading model, why the engine thread is single.
  - Syllabus weeks 9 and 14. _Requirements: 10_

- [ ] 19. `[GPU]` The engine on CUDA and the open-engine baseline
  - One session on a single GPU (reusing the `cuda-h100` branch's setup and
    `check_capacity.py`): run the from-scratch engine on CUDA, then serve an
    **open MoE model** (smallest DeepSeek-V2-family checkpoint that fits) in
    vLLM and in SGLang. Replay the **same workload file** against all three
    (`bench_infer.py` over HTTP). Record every engine flag, version, dtype and
    the hardware.
  - Output: throughput-vs-p99-latency curves, the knee for each, and a
    cause attribution for each major gap by measurement (kernel, scheduler,
    block manager, CUDA graphs), or "unexplained."
  - Journal: a comparison with the apples-to-oranges list stated first (model,
    dtype, kernels, hardware), what the production engines do that this one
    does not, and which of the gaps this repo could close.
  - Prepared, not run (journal 065, 2026-11-27): the correctness check, replay client, session runner and launch scripts exist and our half was
    rehearsed on MPS; no CUDA GPU, vLLM or SGLang has been used. The runbook is `docs/runbook-gpu-session.md`.
  - Syllabus weeks 9-10. _Requirements: 12, 11.4_

- [ ] 20. Checkpoint - suite green; comparison entry reviewed for any number
  without a recorded run behind it.

## Phase 4 - Scaling across GPUs (syllabus weeks 11-13)

- [ ] 21. `[GPU]` Tensor parallelism scaling
  - Multi-GPU node: the open model at TP = 1, 2, 4 (and 8 where available) in
    one open engine, fixed workload. Record per-GPU throughput, TPOT, and the
    all-reduce share of step time from a profile.
  - Journal + math doc + verify script: derive the all-reduce volume and time
    from message size and the measured link bandwidth, predict the scaling,
    then compare with measurement and say where they disagree; why TP stays
    inside one interconnect domain.
  - Syllabus week 11. _Requirements: 11.1_

- [ ] 22. `[GPU]` Expert parallelism and disaggregation
  - On the same node: the open MoE model with expert parallelism on and off,
    recording throughput, TPOT and measured expert imbalance; then colocated vs
    prefill/decode-disaggregated on one workload, recording TTFT, TPOT,
    goodput and KV-transfer bytes and time. Compare the measured imbalance with
    task 17's prediction from this repo's checkpoint, labelling the model
    difference.
  - Journal: when disaggregation helped and the workload conditions where it
    did not; the inequality for "transfer KV vs recompute it" worked with the
    measured transfer cost.
  - Syllabus weeks 12-13. _Requirements: 11.2, 11.3, 11.4_

## Phase 5 - Production serving to thousands of users (syllabus weeks 14-16)

- [x] 23. Capacity planning, overload and failure handling
  - `qwenmoe/infer/capacity.py` and `scripts/capacity_plan.py` per design.md.
    A load-test driver that overloads the server, kills the engine thread
    mid-run, injects a stuck request, an out-of-blocks burst and a client that
    never reads.
  - Tests: capacity arithmetic against a hand-built curve (refuses to
    extrapolate); each injected fault ends in a defined state with no leaked
    blocks (asserted from pool stats).
  - Experiment: the overload run (bounded queue, `429`s, admitted-request
    latency vs the SLO) and each fault, recorded.
  - Deliverables: a runbook (`docs/` page: symptoms, dashboards, alerts,
    first actions) and a deployment spec (container + Kubernetes manifests:
    readiness vs liveness, rolling update that drains streams, autoscaling on
    queue depth or KV-cache use). The manifests are validated with a dry run
    where a cluster is available, and labelled untested otherwise.
  - Journal + math doc + verify script: the capacity arithmetic for a stated
    concurrency, from this repo's own measured curve, every assumption listed.
  - Done out of order (tasks 19-22 need a GPU), 2026-11-27: `capacity.py`, `loadtest.py`, `scripts/load_test.py`, `scripts/capacity_plan.py`,
    `deploy/`, `docs/runbook-inference-serving.md`, journal 064. The overload run did **not** bring admitted p99 TTFT inside the SLO at any queue bound
    tried (2, 4, 8); the manifests were run on a one-node minikube with a CPU test image (journal 064, "The manifests on a cluster"), which found a liveness-grace flaw
    (fixed); autoscaling and the alert rules were not exercised.
  - Syllabus weeks 14-15. _Requirements: 13_

- [ ] 24. Capstone report
  - One write-up in `journey_of_a_model/` that assembles the evidence:
    workload definitions, hardware and versions, the throughput-vs-latency
    curves, the ablation of each engine feature (paged, chunked, prefix,
    speculative, quantized) on one workload, the comparison with the open
    engines, the load-test and fault results, the capacity estimate for
    "thousands of concurrent users," and an explicit list of what was **not**
    measured.
  - Update `CLAUDE.md` (layout, commands, test count), `docs/math/verify-status.md`
    via `run_all_verify.py`, and the journal README index. If a site page
    is added, `uv run python site/check_site.py` passes.
  - Run the full verification once more: `uv run pytest -q`,
    `uv run python docs/math/run_all_verify.py`.
  - Syllabus week 16. _Requirements: 14_

## Dependency order

Tasks 1-3 are independent of the model hooks and can start immediately.
6 -> 7 -> 8 must go in that order (hooks, then MoE masking, then batching).
9 needs 6. 10 needs 8 and 9. 11, 12, 13 and 14 each need 10 (14 also needs the
rollback in 9). 16 and 17 need only the model and can run any time after 3.
18 needs 10 and 13. 19 needs 18. 21-22 need 19. 23 needs 18 and the curves from
19. 24 needs everything.
