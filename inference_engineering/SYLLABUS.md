# Inference Engineering: from one token to thousands of users

A 16-week self-study syllabus. It runs from "what happens when a model emits one token" to "serve an MoE model to thousands of concurrent users and know when it is healthy."

It is built around this repo. `qwenmoe/` already has a KV cache (`model/kv_cache.py`), a generation loop (`model/generate.py`) and MoE routing (`model/moe.py`). Each phase has a lab that extends your own model first, then compares against a production engine (vLLM or SGLang) on a real GPU.

**Core convention (same as the rest of this repo): no fabricated numbers.** Every throughput, latency and memory figure you write down comes from a measurement you ran, with the hardware and software versions recorded. Engine release numbers and vendor benchmark claims change quickly; use the official changelogs, not blog posts.

## Hardware plan

You are on macOS, so plan for two tiers.

| Tier | What | Used for |
|---|---|---|
| Local (CPU / MPS) | `qwenmoe/`, `llama.cpp`, small models | Phases 0-2: mechanics, roofline math, from-scratch engine pieces |
| Rented GPU (1 GPU, then 4-8 GPU node) | vLLM, SGLang, Triton, NCCL | Phases 3-6: real kernels, real batching, real parallelism |

The repo's `cuda-h100` branch is the natural place for GPU work. Run `scripts/check_capacity.py` before any rented run.

## How each week works

1. **Read** (2-4 hours): the listed papers and docs.
2. **Derive** (1-2 hours): the back-of-envelope math on paper, in the style of `docs/math/`.
3. **Build or measure** (4-6 hours): the lab.
4. **Write** (1 hour): a short journal entry (`new-journal-entry` skill) with the measured numbers.
5. **Exit check**: you can answer the listed questions without notes.

---

## Where this repo has got to (updated 2026-12-06)

The labs below are being done in `qwenmoe/infer/`, one numbered journal entry per step (`journey_of_a_model/inference-engineering/046-` to `065-`; 060 is the task-15 checkpoint and has no math doc), each with a math doc and a runnable `verify_*.py` in `docs/math/`.
Until 2026-12-06 every week's lab was done twice: on our own 300M MoE and on a small pretrained model (Qwen3-1.7B). **Plan revision, 2026-12-06:** the 300M MoE is not trained further (its GPU findings are in journals 044 and 045); `runs/fineweb_300m/checkpoints/step_1231.pt` stays as the correctness checkpoint. The rest of Phases 0-5 finishes on **dense Qwen3-1.7B**: the GPU comparison (week 9-10) runs the *same* Qwen3-1.7B weights in our engine, vLLM and SGLang. A real pretrained MoE is a new **Phase 6** (spec tasks 25-30; nothing started). Entries already written are not rewritten. The spec is `.kiro/specs/inference-engineering/`.

| Week | Done | Entry | Exit-check question, and where it is answered |
|---|---|---|---|
| 1-2 | KV bytes, roofline, decode floor; benchmark harness and the measured baseline; where a decode step goes | [047](../journey_of_a_model/inference-engineering/047-the-kv-budget-and-the-decode-roofline.md), [048](../journey_of_a_model/inference-engineering/048-the-benchmark-harness-and-the-baseline.md), [049](../journey_of_a_model/inference-engineering/049-where-the-decode-step-goes.md) | |
| 3-5 | the decode profile (host-bound against device-bound) | [049](../journey_of_a_model/inference-engineering/049-where-the-decode-step-goes.md) | |
| 4 | weight-only int8 / int4 quantization (per-group scales, packed int4), an int8 KV cache, the error bound, why the router stays in full precision, and what dequantize-then-matmul does to speed | [061](../journey_of_a_model/inference-engineering/061-quantization.md) | *Why does int4 weight-only help decode more than prefill?* [Math doc 061, Part 6](../docs/math/inference-engineering/061-quantization.md): decode pushes a few tokens through each weight (bandwidth-bound: fewer bytes help, up to the byte ratio) and prefill pushes hundreds (compute-bound: they do not); quantization also lowers the crossover, to 8 tokens at int4. **But this repo's kernel is dequantize-then-matmul and measured slower than fp32 everywhere**; bf16 was the only speedup. |
| 6 | paged KV cache; prefix caching | [054](../journey_of_a_model/inference-engineering/054-paged-kv-cache.md), [057](../journey_of_a_model/inference-engineering/057-prefix-caching.md) | *With 16-token blocks, how much memory is wasted per sequence at worst?* At most 15 token slots (`b - 1`), 7.5 on average: [math doc 054, Part 1](../docs/math/inference-engineering/054-paged-kv-cache.md) |
| 7 | ragged batches (positions, masks), static batching, continuous batching with preemption, chunked prefill | [050](../journey_of_a_model/inference-engineering/050-per-row-positions-and-padding-masks.md), [053](../journey_of_a_model/inference-engineering/053-batched-generation.md), [055](../journey_of_a_model/inference-engineering/055-continuous-batching-engine.md), [056](../journey_of_a_model/inference-engineering/056-chunked-prefill.md) | *Draw the timeline of three requests under static vs continuous batching.* [Math doc 055, Part 1](../docs/math/inference-engineering/055-continuous-batching.md) (TTFT 5 against 1; 23 slots for 19 real) |
| 7, 9 (part) | per-request seeds and sampling settings, stop strings, incremental detokenization, a streaming API | [058](../journey_of_a_model/inference-engineering/058-sampling-and-streaming.md) | *Why must a stop string hold back text?* [058](../journey_of_a_model/inference-engineering/058-sampling-and-streaming.md) and math doc Part 4: a held suffix is exactly what could still begin a stop string, at most `len(stop) - 1` characters. |
| 8 | speculative decoding: n-gram and MTP drafters, one verify forward, rollback, the rejection rule and its proof | [059](../journey_of_a_model/inference-engineering/059-speculative-decoding.md) | *Why does speculative decoding speed up less (or hurt) at high batch sizes?* [Math doc 059, Parts 7-8](../docs/math/inference-engineering/059-speculative-decoding.md): the gain is the decode iterations saved and the price is a dearer iteration; a closed batch is as slow as its slowest row, and a longer verify costs time once the device has no idle bandwidth. Qwen3-1.7B: x3.2 for one repeating request, gone at batch 4. |
| 12 (local lab) | MoE inference behaviour: experts touched per step, bytes against a dense model of equal active size, the imbalance factor against a uniform router, the expert-parallel straggler and all-to-all (estimated), a small-batch gather expert path | [062](../journey_of_a_model/inference-engineering/062-moe-inference.md) | *At batch size 1, how many experts' weights are read per layer per token, and what does that do to the 'MoE is cheap at inference' claim?* [Math doc 062, Parts 1-2](../docs/math/inference-engineering/062-moe-inference.md): `top_k` (2 of 8) at one token, exactly what a dense model of equal active size reads; the claim holds for FLOPs and, for bytes, only at batch 1 (x2.39 at eight tokens, x2.70 from 32). |
| 12 (Phase 6, importer) | a real pretrained MoE enters the model code: Granite-3.0-1B-A400M's four scalars (attention scale 1/64 instead of 1/8, embedding ×12, residual ×0.22, logits ÷6), its fused expert tensors split per expert, a loader that streams (measured in 068: 2.77 GiB for bf16 against 5.9-6.2 for an fp32 model first; none saved in fp32); proven against `transformers` on a tiny random Granite (logits, per-layer routing, greedy tokens); **no real weight loaded yet** | [067](../journey_of_a_model/inference-engineering/067-importing-granite-moe.md) | *Why can greedy decoding not see `logits_scaling`?* [Math doc 067, Part 4](../docs/math/inference-engineering/067-granite-import.md): dividing by a positive number keeps the order of the logits |
| 12 (Phase 6, engine) | the engine, unchanged, serves a Granite-shaped MoE in every configuration (matrix: chunked, prefix, speculation, preemption, the small-batch expert path, int8/int4 weights with the router never quantized, int8 KV cache); the first real weights match `transformers` in fp32 (max logit difference 7.6e-5, identical top-8 experts everywhere, identical greedy tokens) | [068](../journey_of_a_model/inference-engineering/068-the-real-moe-through-the-engine.md) | *Is a loader that builds in the target dtype a memory saving?* [068, section 3](../journey_of_a_model/inference-engineering/068-the-real-moe-through-the-engine.md): only below fp32 (bf16 2.77 GiB against 5.9-6.2), measured; the file is mapped, not owned |
| 12 (Phase 6, real routing) | the MoE measurements of week 12 re-run on Granite: bytes ×2.53 of the active parameters at batch 8; a trained router touches fewer experts than chance and each expert's popularity predicts how many; imbalance is bounded by N/k and two layers reach the bound (an expert every token chose); the per-step expert-weight copy takes 26-31% of a decode step on this laptop; the gather path still wins only at one token | [069](../journey_of_a_model/inference-engineering/069-moe-inference-on-real-routing.md) | *Is the MoE's expert copy a big part of the step?* [069](../journey_of_a_model/inference-engineering/069-moe-inference-on-real-routing.md): 26-31% on this laptop, measured; a bound of ×1.35 on removing it |
| 12 (Phase 6, dense against MoE) | the closing comparison: Granite reads 1.4-4× fewer bytes per step than Qwen3-1.7B and is slower at every batch size on this laptop (×1.68 to ×2.40; ×10 its byte floor against ×1.5), what the real router changed, what the engine lacks for a MoE, and everything not measured | [070](../journey_of_a_model/inference-engineering/070-dense-vs-moe-serving.md) | *If a MoE reads fewer bytes, why is it slower here?* [070](../journey_of_a_model/inference-engineering/070-dense-vs-moe-serving.md): 29% is the expert copy, the other 71% of the gap to its byte floor is unexplained |
| 9 (part), 14 (part) | our own serving surface: an OpenAI-compatible completions subset with SSE streaming, liveness and readiness, bounded-queue back-pressure (429/503 with `Retry-After`), disconnect => abort, SIGTERM drain, Prometheus metrics; and what HTTP costs in front of the engine | [063](../journey_of_a_model/inference-engineering/063-the-serving-surface.md) | *What happens to in-flight streaming requests when a replica is drained?* [Journal 063](../journey_of_a_model/inference-engineering/063-the-serving-surface.md): `/readyz` goes 503 so the balancer stops sending, new requests get 503 with `Retry-After`, the in-flight ones finish for up to `drain_grace_s` (a test checks their text equals `generate()`), then the rest finish `cancelled` and their streams end properly. *When it is killed?* Not tested here: the streams just end. |
| 14 (part), 15 (part) | capacity planning from a measured curve (the sustainable rate, replicas for N users by the response-time law and Little's law, labelled estimated, refusing to extrapolate), an overload run with a bounded queue, a watchdog for a wedged engine, injected faults with the block pool read back, a runbook, and a container and Kubernetes spec, run on a one-node minikube with a CPU test image (rolling update, drain, pod delete, frozen process, disruption budget; not autoscaling, not a GPU) | [064](../journey_of_a_model/inference-engineering/064-capacity-overload-and-faults.md) | *Where does the arithmetic for "thousands of users" come from?* [Journal 064](../journey_of_a_model/inference-engineering/064-capacity-overload-and-faults.md): 3,000 users with 20 s think time is 130 req/s; one replica of the 300M model on a laptop sustains 1.246 req/s inside the SLO; 70% utilisation and one spare gives 151 replicas, **estimated**, from one loaded laptop's curve. |
| 9 (preparation) | before a rented GPU: a precision flag, a correctness check for the device (float32 exact; bfloat16 by logit error against float32), GPU profiling, a workload replay client for ours / vLLM / SGLang, a resumable session script (since 2026-12-06 it takes `--hf-dir`, so the session measures Qwen3-1.7B, with the 300M checkpoint kept for the correctness check only, and was rehearsed on MPS with Qwen3-1.7B: 13/13 steps); **nothing run on CUDA** | [065](../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md) | *Why can an engine not be checked token for token in bfloat16?* [Journal 065](../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md): `generate()` disagrees with itself across kernel shapes; at one step its logit sat 0.45 from float32. |
| 10 | the benchmark harness (open and closed loop, percentiles, goodput) | [048](../journey_of_a_model/inference-engineering/048-the-benchmark-harness-and-the-baseline.md) | |

**Not started:** the vLLM/SGLang half of week 9 (running real engines, now on Qwen3-1.7B in all three; only our own server exists), Phase 6, a real pretrained MoE (spec task 29, the GPU session; tasks 25-28 and 30 are done: task 25, the choice, task 26, the importer, task 27, the engine on the real weights, task 28, the MoE measurements on the real router and task 30, the closing comparison ([070](../journey_of_a_model/inference-engineering/070-dense-vs-moe-serving.md)) ([069](../journey_of_a_model/inference-engineering/069-moe-inference-on-real-routing.md)) ([068](../journey_of_a_model/inference-engineering/068-the-real-moe-through-the-engine.md)), are done (importer: [067](../journey_of_a_model/inference-engineering/067-importing-granite-moe.md), tested on a tiny random Granite, no real weights yet); task 25: [066](../journey_of_a_model/inference-engineering/066-choosing-the-real-moe.md): Granite-3.0-1B-A400M on the laptop; Qwen3-30B-A3B was withdrawn, no 80 GB card), weeks 11 and 13 and 16 (parallelism, disaggregation, the capstone), the multi-replica and cost halves of weeks 14-15 (one replica only; no router, no cluster run), the multi-GPU part of week 12 (everything about expert parallelism here is estimated), and the `[GPU]` halves of the
labs. Everything measured so far is on one MPS laptop; nothing here says what an H100 does.

## Phase 0. Foundations (Weeks 1-2): what inference actually costs

### Week 1: The decode loop and the memory wall
- Prefill vs decode: why one is compute-bound and the other memory-bandwidth-bound.
- Autoregressive generation, sampling (greedy, temperature, top-k, top-p, min-p), stop conditions, logits processors.
- The roofline model: arithmetic intensity (FLOPs per byte moved), ridge point, why batch size is the main lever on decode.
- Latency vocabulary: TTFT (time to first token), TPOT/ITL (time per output token / inter-token latency), end-to-end latency, throughput (tokens/s per GPU, per dollar), goodput (throughput that meets the SLO).
- **Derive:** per-token decode time lower bound = (weight bytes + KV bytes read) / memory bandwidth. Fill it in for `BASELINE_V2` and `SCALE_300M`.
- **Lab:** profile `scripts/generate.py` on your machine. Plot tokens/s against batch size and prompt length. Mark where it flattens.
- **Read:** Williams et al., *Roofline* (2009); the "Transformer Inference Arithmetic" and "How to Scale Your Model" write-ups; *Efficiently Scaling Transformer Inference* (Pope et al., 2022).
- **Exit check:** why does batching 32 requests cost almost nothing extra in decode time per step, up to a point? What breaks that?

### Week 2: Memory accounting
- Weights, activations, KV cache, workspace, CUDA context. Where every byte goes.
- KV cache size per token = 2 × layers × kv_heads × head_dim × bytes per element. Apply it to MHA, GQA and MLA, and see why GQA and MLA exist.
- Dtypes: fp32, bf16, fp16, fp8, int8, int4; what each does to bandwidth and accuracy.
- **Lab:** write `kv_budget.py` that, given a config and a GPU's memory, reports max concurrent sequences at a context length. Validate against a real run's OOM point.
- **Read:** GQA (Ainslie et al., 2023); DeepSeek-V2 (MLA); your own journal entries on the KV cache.
- **Exit check:** for your MoE, how much of GPU memory is weights vs KV at 32k context and 64 concurrent sequences? Which one limits you?

---

## Phase 1. Single-request speed (Weeks 3-5): make one stream fast

### Week 3: Attention kernels
- Why naive attention is memory-bound; IO-aware attention; tiling and online softmax.
- FlashAttention 1/2/3, FlashDecoding (splitting over the KV length for decode), why `F.scaled_dot_product_attention` picks different backends.
- **Lab:** implement tiled attention with online softmax in plain PyTorch, check against `forward_with_trace`, then in Triton.
- **Read:** FlashAttention (Dao et al., 2022); FlashAttention-2; FlashAttention-3; *Online normalizer calculation for softmax* (Milakov and Gimelshein).
- **Exit check:** where does FlashAttention save memory traffic, and does it reduce FLOPs?

### Week 4: Quantization
- Weight-only (AWQ, GPTQ) vs weight+activation (SmoothQuant, fp8); KV-cache quantization; calibration; outlier handling (LLM.int8()).
- What speeds up (bandwidth-bound decode) and what does not (compute-bound prefill without fast low-precision kernels).
- **Lab:** quantize one of your checkpoints to int8 and int4 weight-only. Measure perplexity and tokens/s. Report the quality-vs-speed table from your numbers.
- **Read:** LLM.int8(); GPTQ; AWQ; SmoothQuant; the fp8 formats (E4M3, E5M2) docs.
- **Exit check:** why does int4 weight-only help decode more than prefill?

### Week 5: Kernels, graphs and the framework tax
- Kernel fusion, CUDA graphs (removing launch overhead in decode), `torch.compile`, custom ops, Triton basics.
- Reading a profiler trace: Nsight Systems, the PyTorch profiler. Finding gaps between kernels.
- **Lab:** capture decode in a CUDA graph; measure launch overhead removed. Profile one MoE layer and find the router, dispatch and expert-GEMM time split.
- **Read:** the Triton tutorials; PyTorch CUDA graphs docs; the GPU MODE lectures.
- **Exit check:** at batch size 1, what fraction of a decode step is kernel launch overhead in your trace?

---

## Phase 2. The engine (Weeks 6-8): serve many requests on one GPU

### Week 6: KV cache management and PagedAttention
- Why contiguous per-sequence KV allocation wastes memory (internal and external fragmentation); block tables; paging.
- Prefix caching: hashing blocks, radix trees (SGLang's RadixAttention), cache eviction (LRU variants).
- **Lab:** replace `kv_cache.py`'s contiguous buffers with a block-table cache in a copy of the model. Test that outputs are bit-identical to the contiguous path (the repo's off-by-default convention).
- **Read:** *Efficient Memory Management for LLM Serving with PagedAttention* (Kwon et al., 2023); SGLang (Zheng et al., 2023).
- **Exit check:** with 16-token blocks, how much memory is wasted per sequence at worst?

### Week 7: Continuous batching and scheduling
- Static vs continuous (iteration-level) batching; the scheduler loop: waiting, running, swapped/preempted queues; admission control; preemption by recompute vs swap.
- Chunked prefill: why long prefills starve decodes, and how mixing chunks into decode batches smooths TPOT.
- Fairness, priorities, request cancellation, timeouts.
- **Lab:** write a minimal engine: request queue, scheduler, one model step per iteration, streaming output. Drive it with a synthetic Poisson arrival load.
- **Read:** Orca (Yu et al., OSDI 2022); Sarathi-Serve (Agrawal et al., 2024); the vLLM V1 architecture write-ups.
- **Exit check:** draw the timeline of three requests arriving at different times under static vs continuous batching.

### Week 8: Decoding algorithms that change the math
- Speculative decoding: draft-and-verify, acceptance rate, why the output distribution is unchanged. Variants: separate draft model, Medusa heads, EAGLE/EAGLE-3, n-gram / prompt lookup.
- Multi-token prediction heads (you already have `model/mtp.py`): reuse as a drafter.
- Constrained decoding (grammar/JSON), structured output, logit bias.
- **Lab:** add speculative decoding with your MTP head as the drafter. Measure acceptance rate and end-to-end speedup at several batch sizes. Find the batch size where it stops helping.
- **Read:** Leviathan et al. (2022); Chen et al. (2023); Medusa; EAGLE / EAGLE-3.
- **Exit check:** why does speculative decoding speed up less (or hurt) at high batch sizes?

---

## Phase 3. One engine in production shape (Weeks 9-10)

### Week 9: Running real engines
- vLLM and SGLang architecture tour: API server, tokenizer/detokenizer processes, engine core, scheduler, workers, model runner.
- OpenAI-compatible API, streaming (SSE), request validation, LoRA serving, multi-modal inputs.
- Configuration that matters: `max_num_seqs`, `max_num_batched_tokens`, GPU memory utilization, prefix caching, chunked prefill, quantization flags.
- **Lab:** serve a checkpoint (an open model of comparable architecture, plus your own if you write a loader) in vLLM and SGLang. Compare against your Week 7 engine on the same load.
- **Read:** vLLM and SGLang docs and design docs; TensorRT-LLM overview and where it fits (compiled engines, NVIDIA-specific).
- **Exit check:** which knob do you turn first when TTFT is high? When TPOT is high? When you OOM under load?

### Week 10: Benchmarking honestly
- Open-loop vs closed-loop load; arrival processes; realistic prompt/output length distributions; shared-prefix workloads; warmup; percentiles (p50/p95/p99), not means.
- Goodput under an SLO; throughput-latency curves (the "knee"); cost per million tokens.
- Tools: `vllm bench serve`, GuideLLM, custom Locust/k6 scripts.
- **Lab:** produce a throughput-vs-p99-latency curve for one engine, one model, one GPU. Record exact versions, flags, hardware, and the workload file.
- **Exit check:** why is average latency a misleading headline number? What would make your benchmark not apples-to-apples?

---

## Phase 4. Scaling one model across GPUs (Weeks 11-13)

### Week 11: Parallelism for dense models
- Tensor parallelism (Megatron column/row splits, two all-reduces per layer), pipeline parallelism (bubbles, micro-batching), data parallelism, sequence/context parallelism for long prompts.
- Interconnects: NVLink vs PCIe vs InfiniBand/RoCE; collective costs (all-reduce, all-gather, all-to-all); NCCL.
- **Derive:** time of an all-reduce for a given message size and bandwidth; when TP stops paying off.
- **Lab:** run a model with TP=1,2,4 (and 8 if available). Plot latency and throughput per GPU.
- **Read:** Megatron-LM; *Efficiently Scaling Transformer Inference*; NCCL docs.
- **Exit check:** why is TP kept inside one NVLink domain?

### Week 12: Serving MoE models
- Expert parallelism (EP) vs tensor parallelism for experts; all-to-all dispatch and combine; token imbalance and straggler experts; expert-parallel load balancing (EPLB), replicating hot experts.
- Why the current large-scale recipe pairs data-parallel attention with expert-parallel MoE layers ("wide EP"), and why decode is the stage that wants it.
- Kernels: grouped GEMM, fused MoE, DeepEP-style all-to-all kernels.
- **Lab (local):** use `MoELayer` and your trace tooling to measure expert load imbalance on real text at several batch sizes. Compute how much slower a step is when the busiest expert sets the pace.
- **Lab (GPU):** serve an open MoE model with EP on and off in vLLM or SGLang; compare.
- **Read:** DeepSeek-V3 technical report (inference deployment section); the SGLang large-scale EP post (96 H100); the vLLM large-scale-serving post; Mixtral, DeepSeekMoE.
- **Exit check:** at batch size 1, how many experts' weights are read per layer per token, and what does that do to the "MoE is cheap at inference" claim?

### Week 13: Disaggregated serving and KV transfer
- Prefill and decode have different bottlenecks, so run them on separate pools: independent scaling, no interference, tuned parallelism per phase. The cost is moving the KV cache between them.
- KV transfer fabrics and libraries (NIXL, Mooncake), KV cache offload to CPU/NVMe (LMCache), cache-aware routing.
- When disaggregation does not pay: short prompts, low load, slow interconnects.
- **Lab:** with 2 GPUs (or 2 nodes), run colocated vs disaggregated on the same workload. Report TTFT, TPOT, goodput.
- **Read:** DistServe (Zhong et al., OSDI 2024); Splitwise (Patel et al., 2024); Mooncake (Qin et al., 2024); the vLLM and SGLang disaggregation docs.
- **Exit check:** write the inequality that says when moving KV is cheaper than recomputing it.

---

## Phase 5. Production serving to thousands of users (Weeks 14-16)

### Week 14: The serving system around the engine
- Topology: gateway / load balancer, router (KV-cache-aware and prefix-aware routing), engine replicas, autoscaler, model registry/storage, observability.
- Kubernetes patterns: GPU scheduling, node pools, topology-aware placement, readiness vs liveness for a model that takes minutes to load, rolling updates without dropping streams. Reference stacks to study: NVIDIA Dynamo, llm-d, KServe, Ray Serve, vLLM production-stack.
- Cold start: weight loading (safetensors, GPU Direct, model caching on local NVMe), CUDA graph capture time, warmup.
- Multi-tenancy: per-tenant rate limits, quotas, priority classes, noisy-neighbour isolation; multi-LoRA.
- **Lab:** deploy one engine behind a router on Kubernetes (a managed GPU cluster or small rented one). Two replicas, readiness probes, a rolling update under load.
- **Exit check:** what happens to in-flight streaming requests when a replica is killed? When it is drained?

### Week 15: Capacity, cost, reliability
- Capacity planning from measured curves: tokens/s per GPU at the SLO → GPUs needed for N concurrent users and a given request mix. Do the arithmetic for "thousands of users" explicitly, from your own Week 10 numbers.
- Autoscaling signals: queue depth, KV cache utilization, running requests, not CPU.
- Overload behaviour: load shedding, 429s with `Retry-After`, bounded queues, backpressure to clients, timeouts, retries with jitter, hedging.
- Observability: Prometheus metrics from the engine (TTFT/TPOT histograms, queue time, cache hit rate, preemptions), distributed tracing, per-request logs, GPU health (DCGM, XID errors, ECC).
- Failure modes: OOM under long-context bursts, GPU falling off the bus, NCCL hangs, stuck requests, memory leaks over days.
- Cost levers: quantization, prefix caching, spot capacity for batch/offline traffic, batch API, right-sizing the GPU (memory-bandwidth-per-dollar for decode).
- **Lab:** load-test your deployment, kill a replica mid-test, overload it deliberately, and write a runbook with the dashboards and alerts you would want.
- **Exit check:** given a measured p99 TPOT curve, how many GPUs for 5,000 concurrent streams, and what do you do at 2x that?

### Week 16: Capstone
Serve your own MoE (or an open MoE of similar architecture) end to end:
1. A model loader and checkpoint-to-engine path.
2. Engine with paged KV, continuous batching, chunked prefill, prefix caching, and speculative decoding via MTP.
3. Containerized deployment, router, autoscaling on a real signal, dashboards.
4. A benchmark report: workload definition, hardware and versions, throughput-vs-latency curves, cost per million tokens, load test at your target concurrency, failure-injection results.
5. A write-up in `journey_of_a_model/` with every number sourced from a real run, and an honest list of what you did not measure.

---

## Reading list at a glance

**Foundations:** Roofline (Williams 2009) · Pope et al. 2022 · How to Scale Your Model
**Attention and memory:** FlashAttention 1/2/3 · GQA · DeepSeek-V2 (MLA) · PagedAttention · SGLang/RadixAttention
**Scheduling:** Orca · Sarathi-Serve
**Decoding:** Leviathan 2022 · Chen 2023 · Medusa · EAGLE / EAGLE-3
**Quantization:** LLM.int8() · GPTQ · AWQ · SmoothQuant
**Distributed:** Megatron-LM · DeepSeek-V3 · DeepSeekMoE · Mixtral
**Disaggregation:** DistServe · Splitwise · Mooncake
**Engines and platforms:** vLLM · SGLang · TensorRT-LLM · NVIDIA Dynamo · llm-d · KServe · llama.cpp (the local-hardware reference)

## Courses and seminars worth skimming alongside

- Jonas Geiping's *LLM Inference Optimization* seminar (Tübingen): reading list on speculative decoding, KV cache and PagedAttention.
- Stanford CS349D: research seminar on the systems behind AI inference at scale.
- DeepLearning.AI, *Fast and Efficient LLM Inference with vLLM*: short course.

## Sources used to update this syllabus (searched 2026-11-21)

- [Prefill-Decode Disaggregation on GPU Cloud (2026 guide)](https://www.spheron.network/blog/prefill-decode-disaggregation-gpu-cloud/)
- [SGLang vs vLLM (2026)](https://www.morphllm.com/comparisons/sglang-vs-vllm)
- [EPD Disaggregation in SGLang (LMSYS, Jan 2026)](https://www.lmsys.org/blog/2026-01-12-epd/)
- [vLLM Large Scale Serving: DeepSeek with Wide-EP](https://vllm.ai/blog/2025-12-17-large-scale-serving)
- [Scaling DeepSeek-style MoEs with vLLM and llm-d using Wide-EP (Red Hat)](https://developers.redhat.com/articles/2025/09/08/scaling-deepseek-style-moes-vllm-and-llm-d-using-wide-ep)
- [Deploying DeepSeek with PD Disaggregation and Large-Scale EP on 96 H100 GPUs (LMSYS)](https://lmsys.org/blog/2025-05-05-large-scale-ep/)
- [LLM Inference Optimization seminar (Geiping)](https://jonasgeiping.github.io//teaching/llm-inference-seminar)
- [Stanford CS349D](https://web.stanford.edu/class/cs349d/index.html)
- [Fast and Efficient LLM Inference with vLLM (DeepLearning.AI)](https://www.deeplearning.ai/short-courses/fast-and-efficient-llm-inference-with-vllm/)

Paper citations above are from memory of the literature, not from these pages. Verify titles, venues and years when you open each one.
