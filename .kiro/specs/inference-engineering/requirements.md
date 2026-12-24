# Requirements Document

## Introduction

The `qwenmoe` package (see `.kiro/specs/qwen-moe-from-scratch/` and
`.kiro/specs/moe-modernization/`) trains a Qwen-/DeepSeek-V2-era MoE
decoder-only transformer. Its inference side stops at the research
prototype: `generate()` serves **one prompt at a time**, the KV cache is a
per-request `torch.cat` buffer, `position_offset` is a scalar, and nothing
measures latency, memory or throughput the way a serving system would.

This spec adds **inference engineering**: the path from "one token out of
one model" to "a service that streams tokens to thousands of concurrent
users", built from scratch in the same style as the rest of the repo, and
then compared honestly against production engines (vLLM, SGLang) on a
rented GPU. The study plan it implements is
`inference_engineering/SYLLABUS.md` (16 weeks, Phases 0-5). Every task here
maps to a syllabus week.

Every change is one of:

- a **new module** under `qwenmoe/infer/` (batched decode, paged KV cache,
  scheduler, engine, speculative decoding, quantization, serving surface,
  benchmark harness). New code, so nothing existing changes.
- a **new axis** on an existing module, behind an off-by-default field or
  argument (per-row positions in `QwenMoEModel.forward`, a cache interface
  that accepts a paged cache). The model built from an old config stays
  **bit-identical**.
- an **experiment** that measures something and writes it up, with no new
  library code (the vLLM/SGLang comparison, tensor/expert-parallel scaling,
  disaggregation, the capstone load test).

Audience and constraints carry over from the parents: a single learner, an
Apple-Silicon laptop (`mps`/`cpu`) for correctness work, and a **rented GPU
only for the tasks tagged `[GPU]`** (the `cuda-h100` branch's port is the
starting point). The project's central rule applies without change.

**No fabricated numbers.** Every throughput, latency, memory or cost figure
in a doc, notebook or journal entry comes from a measurement taken in this
repo, with the hardware, library versions, flags and workload recorded next
to it. A comparison that is not apples-to-apples (different model, different
dtype, different hardware) says so where it is used. Vendor and blog
benchmarks may be cited as claims, never as results.

## Assumptions & Defaults (flag anything wrong here at the approval gate)

- **Branch.** Work happens on `inference-engineering`, created from `main`
  (the tip that contains the math docs, `CLAUDE.md` and the Manim removal).
  The `branch-versions` skill says to branch from the latest *version* tip
  (`cuda-h100`), but that tip predates those files. If this branch should
  instead stack on `cuda-h100`, rebase it with
  `git rebase --onto cuda-h100 main inference-engineering` before the first
  journal entry and record the choice in journal 046.
- **Backward compatibility is a hard requirement.** After every task,
  `uv run pytest -q` passes with a count at or above the pre-task count
  (533 collected at branch time: 531 passed, 2 skipped). Every existing
  signature keeps working; every new argument defaults to today's behavior;
  a test pins "flag off => `torch.equal` to today" for each touched path.
- **`forward_with_trace` parity.** Any change to the math in `Attention`,
  `MLAAttention`, `MoELayer`, `TransformerBlock` or `QwenMoEModel` is made in
  both `forward` and `forward_with_trace`, or the trace path raises a clear
  `NotImplementedError` (the pattern MLA already uses). It never diverges
  silently.
- **No new runtime dependencies.** `pyproject.toml`'s dependency list does
  not grow. The HTTP surface uses the standard library (`asyncio`,
  `http.server`-level primitives). vLLM, SGLang, GuideLLM and Prometheus are
  tools for the `[GPU]`/deployment experiments, installed on the rented
  machine or in a container, never added to this project's dependencies.
- **Greedy decoding is the correctness oracle.** `temperature <= 0` has zero
  randomness, so every new decode path (batched, paged, chunked, prefix
  cached, speculative, quantized-vs-not where applicable) is tested to emit
  the token sequence the existing single-request `generate()` emits.
  Sampling paths are tested by distribution, not by sequence.
- **Config-as-code.** New knobs are fields on a plain dataclass in
  `qwenmoe/config.py` (`EngineConfig`, `ServeConfig`) with validation in
  `__post_init__`. No YAML/JSON layer. Any new CLI flag is reachable from
  the argparse destinations; the existing "every `TrainConfig` field has a
  flag" test is extended to the new dataclasses.
- **Two forward paths stay.** The fast path is the one the engine uses. The
  explicit trace path is not required to support paged or quantized
  variants; it raises `NotImplementedError` for them.
- **Docs conventions carry over unchanged.** Every task adds a numbered
  `journey_of_a_model/inference-engineering/NNN-*.md` entry (continuing from **046**, indexed in
  that folder's `README.md`: every term defined, a Mermaid diagram, a
  "Questions that might come to mind" section, sourced paper links, full
  derivations with worked numeric examples) and, where it states
  hand-computed numbers, a `docs/math/inference-engineering/NNN-*.md` with a runnable
  `verify_NNN_*.py` that pins those numbers to the real module and asserts
  them. `docs/math/run_all_verify.py` stays green.
- **Open questions** (answer at the approval gate or the defaults stand):
  1. Which open MoE architecture is the comparison target for the
     vLLM/SGLang experiments? Default: the smallest open DeepSeek-V2-family
     checkpoint that fits the rented GPU, because `qwenmoe` itself is not a
     supported architecture in those engines.
     **Answered 2026-12-06:** the dense-phase comparison (task 19) runs
     **Qwen3-1.7B in all three engines**, which is possible since task 8a
     imports it. The MoE comparison moves to Phase 6 (Requirement 16) on a
     model chosen in task 25; DeepSeek-V2-Lite is one candidate there.
  2. Is a loader/exporter for our checkpoints into an engine-readable format
     in scope? Default: **no**. It is a large separate project, and the
     comparison is made at the workload level (Requirement 12), not the
     weight level.
  3. GPU budget for the `[GPU]` tasks. Default: one single-GPU session per
     task, with the multi-GPU tasks (10, 11) only if a multi-GPU node is
     rented.

## Scope decisions (2026-12-06)

Recorded so that a later session knows why the plan changed. The figures are from the repo's own logs and journals,
except where marked as a web source or an estimate.

- **Our 300M MoE is not trained further.** The RunPod session (journal 044, one H100 for ~45 minutes, ~$2.60) was a
  measurement session, not a training run. It measured 6.6% MFU eager and 15.6% with `torch.compile` (a 3-step
  benchmark), and found that ~43% of a step's GPU time is MoE scatter/gather. The only 300M run on real English
  (`runs/fineweb_300m`, MPS, 1.1 h) reached 5.04M tokens, val loss 4.71 (perplexity 111) at step 1000. It was stable
  (grad norm about 1.3, expert max/mean 1.45) and still in warm-up. Finishing it (5B tokens) was **estimated** at
  ~$32-52 on one H100. Published reproductions of GPT-2-class models (llm.c, nanochat) already show where such a run
  lands, so the user chose to record the process rather than repeat the result. `step_1231.pt` remains the Part A
  checkpoint for correctness.
- **Dense first, MoE second.** Phases 0-5 finish on Qwen3-1.7B (dense). The engine is model-agnostic: it already
  serves our MoE and the dense Qwen3, so nothing written so far is redundant. A pretrained MoE becomes Phase 6
  (Requirement 16). Correctness carries over through the `generate()` oracle; MoE serving performance is separate work.

## Requirements

### Requirement 1: Inference measurement foundations (Phase 0)

**User Story:** As a learner, I want to compute and then measure what
decoding costs on a given machine, so that every later optimization can be
judged against a roofline instead of a feeling.

#### Acceptance Criteria

1. WHEN given a `ModelConfig`, a dtype and a context length THEN the system
   SHALL report weight bytes, KV-cache bytes per token (for GQA as
   `2 * n_layers * n_kv_heads * head_dim * dtype_bytes`, and for MLA from the
   latent plus decoupled-RoPE key size) and the **maximum concurrent
   sequences** that fit in a stated memory budget.
2. WHEN given a device's memory bandwidth and peak FLOPs (supplied by the
   caller or measured, never hard-coded as a claim about a named GPU) THEN
   the system SHALL report the decode-step time lower bound
   `(weight bytes read + KV bytes read) / bandwidth`, the arithmetic
   intensity, the ridge point and which side of it a batch size sits on.
3. WHEN the KV-budget estimate says N sequences fit in a stated memory budget
   THEN a test SHALL show, using the byte counts of **real** KV caches for N
   and N+1 sequences, that N fit inside that budget and N+1 do not. (The
   original wording asked for N real allocations to succeed and N+1 to fail
   on the test machine; that cannot be made to fail without exhausting the
   machine's memory, so the budget is a given number and the real caches are
   the judge. Amended during task 2.)
4. WHEN the benchmark harness runs a workload THEN it SHALL record, per
   request, arrival time, first-token time, per-token times and completion
   time, and report **TTFT, TPOT/ITL, end-to-end latency and throughput as
   p50/p95/p99** plus **goodput** against a stated SLO. Means alone SHALL NOT
   be the headline figure.
5. WHEN a workload is defined THEN it SHALL be a file (arrival process,
   prompt-length and output-length distributions, shared-prefix fraction,
   seed) recorded in the run's output directory, so a run is reproducible and
   two runs are comparable.
6. WHEN the harness writes results THEN it SHALL use JSON lines (the format
   `train/trainer.py` already logs), including the hardware, the torch
   version, the dtype and every engine flag.

### Requirement 2: Batched generation with ragged sequences (Phase 2 prerequisite)

**User Story:** As a learner, I want to decode several prompts of different
lengths in one forward pass, so that the weights are read once for many
tokens.

#### Acceptance Criteria

1. WHEN `generate_batch(model, tokenizer, prompts, ...)` is called with
   prompts of different token lengths THEN the system SHALL return one
   completion per prompt, each identical under greedy decoding to what
   `generate()` returns for that prompt alone.
2. WHEN a batch contains different lengths THEN every row SHALL use its own
   token positions (RoPE/NoPE/ALiBi) and an attention mask that hides padding,
   so a row's output does not depend on which other rows share its batch.
3. WHEN one row emits its stop condition or reaches `max_seq_len` THEN it
   SHALL stop contributing tokens while the other rows continue.
4. WHEN `QwenMoEModel.forward` is called without the new per-row position or
   padding-mask arguments THEN its output SHALL be `torch.equal` to today's,
   for every positional scheme (`rope`/`nope`/`alibi`), for GQA and MLA, with
   and without a KV cache.
5. WHEN `generate()` is called THEN its behavior and signature SHALL be
   unchanged.

### Requirement 3: Paged KV cache

**User Story:** As a learner, I want KV memory managed in fixed-size blocks,
so that concurrent sequences of unpredictable length do not fragment memory.

#### Acceptance Criteria

1. WHEN a `BlockPool` is created with a block size and block count THEN the
   system SHALL allocate, free and reference-count blocks, raise a clear
   `OutOfBlocks` error (never an OOM from the framework) when exhausted, and
   expose `used`, `free` and `fragmentation` figures.
2. WHEN a sequence grows THEN a per-sequence **block table** SHALL map its
   logical positions to physical blocks, allocating a new block only when the
   last one fills.
3. WHEN attention reads a paged cache THEN the keys/values it sees SHALL be
   exactly those a contiguous `LayerKVCache` would hold (`torch.equal`, same
   dtype), for GQA, and the latent plus RoPE key for MLA.
4. WHEN a model decodes greedily through a paged cache THEN the token
   sequence SHALL equal the contiguous-cache sequence, for every positional
   scheme, including across block boundaries and with ragged batches.
5. WHEN the paged cache implements the existing cache protocol (`append`,
   `length`, `nbytes`) THEN `Attention`/`MLAAttention` SHALL need no change to
   accept it beyond the per-row gather the cache performs itself.
6. WHEN the same workload runs on both caches THEN a measurement SHALL
   report the memory each reserves vs the memory live tokens use, so the
   fragmentation saving is a measured number, not the paper's.

### Requirement 4: Prefix caching

**User Story:** As a learner, I want requests that share a prompt prefix to
share its KV blocks, so that a repeated system prompt is computed once.

#### Acceptance Criteria

1. WHEN a prompt's leading full blocks match blocks already cached (keyed by
   a hash of the token ids in the block and the hash of the block before it)
   THEN the system SHALL reuse them, increment their reference counts and
   prefill only the remaining tokens.
2. WHEN a block is shared THEN it SHALL be immutable, and a sequence that
   needs to write into a shared block SHALL copy it first.
3. WHEN reference counts reach zero THEN the block SHALL stay resident as an
   evictable cache entry (LRU) until the pool needs it.
4. WHEN a request hits the prefix cache THEN its greedy output SHALL equal
   the output of the same request with the cache disabled.
5. WHEN the engine reports metrics THEN it SHALL report the prefix-cache hit
   rate over tokens and blocks.

### Requirement 5: Continuous-batching engine

**User Story:** As a learner, I want an engine that admits and retires
requests at every decode step, so that the GPU never waits for the slowest
request in a batch.

#### Acceptance Criteria

1. WHEN requests arrive at arbitrary times THEN the engine SHALL keep them in
   `waiting`, `running` and `finished` states and form a new batch at **every
   iteration**, adding newly arrived requests and removing finished ones
   without draining the batch.
2. WHEN the scheduler builds a batch THEN it SHALL respect
   `max_num_seqs` and `max_num_batched_tokens` and admit a request only if the
   block pool can hold its prompt plus a stated headroom.
3. WHEN the pool runs out of blocks mid-run THEN the engine SHALL **preempt**
   the lowest-priority running request (free its blocks, requeue it for
   recompute), never crash and never corrupt another request's cache.
4. WHERE `chunked_prefill` is on THE SYSTEM SHALL split a long prompt into
   chunks no larger than `prefill_chunk_tokens` and mix chunks with decode
   tokens in the same iteration; with it off, behavior is whole-prompt prefill.
5. WHEN a client cancels or a request exceeds its timeout THEN the engine
   SHALL free its blocks by the next iteration and report the reason.
6. WHEN any request set is run through the engine under greedy decoding THEN
   each request's tokens SHALL equal what `generate()` returns for it alone,
   independent of arrival order, batch composition, preemption or chunking.
7. WHEN the engine runs THEN it SHALL expose per-iteration figures (running,
   waiting, batched tokens, block-pool use, preemptions) as JSON lines.

### Requirement 6: Per-request sampling and streaming

**User Story:** As a learner, I want each request to carry its own sampling
settings and receive tokens as they are produced, as a real API does.

#### Acceptance Criteria

1. WHEN a request carries its own `temperature`, `top_k`, `top_p`, `min_p`,
   `repetition_penalty`, `seed`, `max_new_tokens` and stop strings THEN the
   engine SHALL apply them per row in a mixed batch, using the existing
   `_sample_next` logic per row, with no change to its single-row results.
2. WHEN a request has a `seed` THEN its sampled output SHALL be reproducible
   regardless of which other requests share its batch.
3. WHEN tokens are produced THEN the engine SHALL deliver them to the caller
   incrementally (an async iterator), with correct incremental detokenization
   for the byte-level BPE (no broken multi-byte characters mid-stream).
4. WHEN a stop string spans token boundaries THEN the engine SHALL stop at
   it, withhold the partial match from the stream until resolved, and not
   emit text past the stop.

### Requirement 7: Speculative decoding

**User Story:** As a learner, I want to draft several tokens cheaply and
verify them in one pass, so that one weight read can yield more than one
token.

#### Acceptance Criteria

1. WHERE speculative decoding is on THE SYSTEM SHALL support at least two
   drafters: an **n-gram / prompt-lookup** drafter (no extra weights) and the
   model's own **MTP head** (`qwenmoe/model/mtp.py`) as a drafter.
2. WHEN drafted tokens are verified THEN the verify step SHALL be one forward
   pass over all drafted positions with per-position acceptance, and the
   accepted prefix plus one corrected/bonus token SHALL be committed.
3. WHEN decoding greedily THEN the output SHALL be token-identical to
   non-speculative decoding for every drafter, draft length and batch
   composition.
4. WHEN decoding with temperature THEN acceptance SHALL use the
   rejection-sampling rule that preserves the target distribution, and a
   test SHALL show the empirical output distribution over many samples
   matches the non-speculative one within a stated statistical bound on a
   tiny vocabulary.
5. WHEN speculation runs THEN the engine SHALL report acceptance rate,
   tokens committed per forward pass, and the measured speedup versus
   non-speculative decoding **at each tested batch size**, including the
   batch size at which it stops helping.
6. WHEN rejected tokens were written to the KV cache THEN the cache SHALL be
   rolled back (positions and blocks) so the next step sees only committed
   tokens.

### Requirement 8: Quantization

**User Story:** As a learner, I want to shrink weights and the KV cache and
measure what it costs in quality and gains in speed.

#### Acceptance Criteria

1. WHERE weight quantization is on THE SYSTEM SHALL provide from-scratch
   **int8 and int4 weight-only** quantization with per-channel or per-group
   scales, applied to attention projections, expert and shared-expert FFN
   weights and the LM head, never to norms, embeddings or the router, and
   documented as such.
2. WHEN a model is quantized THEN the system SHALL report, on the same eval
   slice, perplexity before and after, bytes before and after, and decode
   tokens/s before and after on the machine used.
3. WHERE KV-cache quantization (int8) is on THE SYSTEM SHALL store and
   dequantize keys/values on read, and report the quality delta and the bytes
   per token saved.
4. WHEN quantization is off (the default) THEN every path SHALL be
   `torch.equal` to today's.
5. WHEN a number about speed from quantization is reported THEN the entry
   SHALL state whether the kernel is a real low-precision kernel or
   dequantize-then-matmul, since the second saves memory but not necessarily
   time.

### Requirement 9: MoE-specific inference behavior

**User Story:** As a learner, I want to see what is different about serving
a Mixture-of-Experts model, so that "MoE is cheap at inference" is something
I measured.

#### Acceptance Criteria

1. WHEN decoding with a small batch THEN the system SHALL provide a
   gather-based expert path that avoids sorted dispatch, selected by a
   threshold on tokens per step, with greedy output equal to
   `dispatch_batched`'s.
2. WHEN a workload is served THEN a measurement SHALL report, per layer, how
   many distinct experts are touched per decode step at each batch size, and
   from that the **bytes of expert weights actually read** versus a dense
   model of the same active-parameter count.
3. WHEN real text is run through a real checkpoint THEN the system SHALL
   report per-expert token load and the **imbalance factor** (busiest
   expert's load over the mean), and compute how much slower a step is when
   the busiest expert sets the pace, so expert-parallel cost is estimated
   from real routing, not an assumed uniform one.
4. WHEN modeling expert parallelism on a machine with no multi-GPU node THEN
   the system SHALL provide an analytic all-to-all cost model that takes link
   bandwidth as an input, and its docs SHALL label every output
   **estimated**.

### Requirement 10: Serving surface

**User Story:** As a learner, I want the engine behind an HTTP API with
health checks and metrics, so that it can be deployed and observed like a
service.

#### Acceptance Criteria

1. WHEN a client posts to `/v1/completions` (OpenAI-compatible shape, the
   subset the engine supports, documented) THEN the server SHALL return the
   completion, or stream server-sent events when `stream` is true.
2. WHEN the server runs THEN it SHALL expose `/healthz` (process alive),
   `/readyz` (model loaded, warmed up, engine loop running) and `/metrics`
   in Prometheus text format: queue depth, running requests, block-pool use,
   prefix hit rate, TTFT/TPOT/e2e histograms, preemptions, rejected requests.
3. WHEN the queue is full or the server is draining THEN it SHALL reject new
   requests with `429`/`503` and a `Retry-After`, never accept work it
   cannot start.
4. WHEN the process receives SIGTERM THEN it SHALL stop admitting requests,
   finish or time out in-flight streams within a configured grace period,
   then exit.
5. WHEN a client disconnects mid-stream THEN the engine SHALL cancel the
   request and free its blocks (Requirement 5.5).
6. WHEN the server is started with no GPU THEN it SHALL run on CPU/MPS, so
   the whole surface is testable on the laptop.

### Requirement 11: Multi-GPU scaling experiments `[GPU]`

**User Story:** As a learner, I want to measure tensor, expert and data
parallelism on real hardware, so that the scaling arguments in the docs have
measured numbers behind them.

#### Acceptance Criteria

1. WHEN an open engine (vLLM or SGLang) serves a model at tensor-parallel
   degree 1, 2, 4 (and 8 where the node allows) THEN the experiment SHALL
   record latency and throughput **per GPU** at a fixed workload, and the
   journal entry SHALL derive the expected all-reduce cost from message size
   and link bandwidth and compare it with what was measured.
2. WHEN an open MoE model is served with expert parallelism on and off THEN
   the experiment SHALL record throughput, TPOT and the measured expert load
   imbalance, with the engine flags and versions recorded.
3. WHEN prefill and decode run on separate GPU pools versus colocated, on the
   same workload THEN the experiment SHALL report TTFT, TPOT and goodput for
   both, the KV-transfer bytes and time, and state the workload conditions
   under which disaggregation did **not** help.
4. WHEN a result is compared with the from-scratch engine THEN the entry
   SHALL state every way the comparison is not apples-to-apples (model,
   dtype, kernels, hardware).

### Requirement 12: Engine comparison and benchmarking honesty `[GPU]`

**User Story:** As a learner, I want my engine and a production engine run on
the same workload, so that I learn what the production engine does that mine
does not.

#### Acceptance Criteria

1. WHEN the same workload file (Requirement 1.5) is replayed against the
   from-scratch engine and against vLLM and SGLang THEN each run SHALL record
   its throughput-vs-p99-latency curve and the point where latency leaves the
   flat region.
2. WHEN the curves are compared THEN the entry SHALL attribute each major gap
   to a named cause by measurement (kernel, scheduler, memory manager,
   CUDA graphs, quantization), or label it "unexplained" rather than guess.
3. WHEN a benchmark is reported THEN it SHALL be open-loop for latency
   claims, include warm-up exclusion, and state the arrival process.
4. (Added 2026-12-06.) WHEN the from-scratch engine is compared with an open
   engine THEN the primary comparison SHALL run **the same weights** in both
   (Qwen3-1.7B for the dense phase, the Requirement 16 model for the MoE
   phase), so model, tokenizer and dtype are not among the differences. A
   comparison on different models MAY be added but SHALL be labelled
   secondary.

### Requirement 13: Capacity planning, overload and failure handling

**User Story:** As a learner, I want to turn measured curves into a capacity
plan and show the system degrades gracefully, so that "thousands of users"
is arithmetic from my own numbers.

#### Acceptance Criteria

1. WHEN given a measured throughput-vs-latency curve, an SLO and a request
   mix (prompt/output length distribution, concurrency) THEN the system
   SHALL compute the replicas or GPUs needed, state every assumption, and
   label the result **estimated** unless validated by a load test.
2. WHEN the engine is overloaded THEN a load test SHALL show bounded queues,
   `429`s with `Retry-After`, and latency for admitted requests staying within
   SLO, rather than unbounded queueing.
3. WHEN a fault is injected (a killed replica, a stuck request, an
   out-of-blocks burst, a client that never reads) THEN the test SHALL show
   what the service does and record it in a runbook with the dashboards and
   alerts that would reveal it.
4. WHEN a deployment spec (container + Kubernetes manifests) is produced
   THEN it SHALL define readiness vs liveness for a model that takes minutes
   to load, a rolling update that does not drop streams, and an autoscaling
   signal that is queue depth or KV-cache use, not CPU.

### Requirement 14: Documentation and verification conventions

**User Story:** As a learner, I want every step written up and verified the
way the earlier steps were, so that the inference material is as trustworthy
as the training material.

#### Acceptance Criteria

1. WHEN a task completes THEN a `journey_of_a_model/inference-engineering/NNN-*.md` entry
   (numbering from 046) SHALL exist and be indexed in the README, following
   the journal standard in that README.
2. WHEN an entry states hand-computed numbers THEN a
   `docs/math/inference-engineering/NNN-*.md` and `verify_NNN_*.py` SHALL exist, and
   `uv run python docs/math/run_all_verify.py` SHALL pass.
3. WHEN a figure, table or sentence reports a measurement THEN it SHALL come
   from a run recorded under `runs/` (or a committed result file) and say so.
4. WHEN code cited by a doc moves THEN the doc's line anchors SHALL be
   updated.
5. WHEN a task is finished THEN `CLAUDE.md` SHALL be updated if the
   architecture section is no longer true (the `qwenmoe/infer/` layout, new
   commands, the test count).

### Requirement 15: A real pretrained model alongside our own (added during task 8)

**User Story:** As a learner, I want each inference topic shown on our own model and on one
small pretrained model, so that I can see which behaviours are specific to a weakly trained
300M MoE and which are general.

#### Acceptance Criteria

1. WHEN a task's journal reports a measurement THEN it SHALL have a **Part A** (our own
   model) and, where the topic applies to a dense model, a **Part B** (a pretrained model
   of about a billion parameters, run at small scale). WHERE the topic needs an MoE
   (routing, expert load, expert parallelism) Part B SHALL say it does not apply.
2. WHEN the pretrained model is loaded THEN, on its real weights in fp32, its logits SHALL
   match Hugging Face `transformers`' to a stated tolerance and its greedy tokens SHALL be
   identical to `transformers`' greedy tokens.
3. WHEN the two models' configurations differ THEN the journal SHALL tabulate the
   differences (width, depth, heads, KV heads, vocabulary, RoPE base, parameters, KV bytes
   per token) and what each difference changes for inference.
4. WHEN the importer meets a config it does not understand THEN it SHALL refuse with a
   `ValueError` rather than load it approximately.
5. WHEN the real-model dependencies are not installed THEN every other test SHALL still run.
   They are an opt-in group: `uv sync --group realmodel`.
6. (Added 2026-12-06.) WHERE Part B says "not applicable" because the topic needs an MoE, that holds only until
   Phase 6. Requirement 16 then supplies a **Part C** (a pretrained MoE) for those topics.

### Requirement 16: A real pretrained MoE through the same engine (Phase 6, added 2026-12-06)

**User Story:** As a learner, I want to serve a *trained* Mixture-of-Experts model with the engine I built on a dense
model, so that the MoE-specific inference topics (routing, expert load, bytes read, expert parallelism) rest on real
routing instead of a weakly trained router.

#### Acceptance Criteria

1. WHEN the MoE is chosen THEN the choice SHALL be made from each candidate's own `config.json` and model card, with
   a table of the architecture differences from `qwenmoe` and the knobs each would need, and with free disk and RAM
   measured before any download.
2. WHEN the importer meets the chosen MoE family THEN it SHALL map router, routed-expert and shared-expert weights
   onto the existing `MoELayer` names, load strictly, and refuse with a `ValueError` any config feature it does not
   implement (Requirement 15.4 carries over).
3. WHEN the family needs an architecture feature `qwenmoe` lacks THEN the feature SHALL be a `ModelConfig` field that
   is off by default, and a test SHALL pin that a model built without it is `torch.equal` to today's.
4. WHEN a tiny random model of the family is built THEN its logits SHALL match Hugging Face `transformers`' to a stated
   tolerance and its greedy tokens SHALL be identical, with no download in the test suite.
5. WHEN the real MoE runs through the engine THEN every configuration in the engine matrix SHALL equal `generate()`
   under greedy decoding (the family is added as a model axis), and the task 17 measurements SHALL be repeated on
   real routing and compared with journal 062, labelling every model difference.
6. WHEN MoE serving is measured on a GPU THEN it SHALL be compared with the dense phase on the same hardware and,
   where an open engine supports the architecture, against that engine on the same weights (Requirement 12.4).
