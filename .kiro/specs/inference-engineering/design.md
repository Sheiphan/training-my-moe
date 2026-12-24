# Design Document

## Overview

This adds one new package, `qwenmoe/infer/`, plus a handful of narrowly
scoped, off-by-default hooks in existing modules. It does not wrap vLLM or
SGLang. It rebuilds the same ideas (batched decode, paged KV cache, prefix
caching, continuous batching, speculative decoding, weight quantization,
an HTTP surface) in readable PyTorch, and then measures that implementation
against the real engines on the `[GPU]` tasks. The point is understanding,
so where a production system uses a fused kernel this design uses the
obvious PyTorch version and says what the gap costs.

Governing constraints:

1. **One oracle.** The existing single-request `generate()` under greedy
   decoding is the ground truth. Every new decode path is tested to emit the
   same token ids. Anything that cannot be tested this way (sampling,
   speculative acceptance) is tested by distribution with a stated bound.
2. **Default path unchanged.** Existing signatures, defaults and numerics
   are untouched. Each hook added to an existing module is an optional
   argument whose default reproduces today's output `torch.equal`.
3. **Trace parity.** `forward_with_trace` is not extended. Paged and ragged
   variants raise `NotImplementedError` from the trace path. (A *weight*-quantized
   model needs no exception: `QuantLinear.weight` is the dequantized matrix, so the
   explicit path runs unchanged and a test checks it against the fast path; the
   int8 KV cache lives in the paged cache, which the trace path never uses.)
4. **A synchronous core.** `Engine.step()` is a plain, deterministic
   function of the engine state. Threads, asyncio and HTTP wrap it and never
   contain scheduling logic, so the scheduler is unit-testable with a fake
   clock and no sleeping.
5. **No new dependencies.** Standard library for HTTP and metrics.

```mermaid
graph TD
    subgraph existing["existing (unchanged defaults)"]
        MODEL["model/transformer.py
        QwenMoEModel.forward"]
        ATT["model/attention.py
        Attention / MLAAttention"]
        MOE["model/moe.py
        MoELayer.forward"]
        KV["model/kv_cache.py
        LayerKVCache / LatentKVCache"]
        GEN["model/generate.py
        generate  (the oracle)"]
        MTP["model/mtp.py
        MTPHead"]
    end
    subgraph infer["new: qwenmoe/infer/"]
        BUD["budget.py
        KV budget + roofline"]
        WL["workload.py + bench.py
        arrivals, percentiles, goodput"]
        BAT["batch.py
        generate_batch (ragged)"]
        PAG["paged_cache.py
        BlockPool, block tables"]
        PFX["prefix_cache.py
        hashed blocks, LRU"]
        REQ["request.py
        Request, SamplingParams"]
        SCH["scheduler.py
        admit, preempt, chunk"]
        ENG["engine.py
        Engine.step()"]
        STR["streaming.py
        incremental detok, stop strings"]
        SPEC["speculative.py
        drafters + verify"]
        QNT["quant.py
        int8/int4 weights, int8 KV"]
        MST["moe_stats.py + ep_model.py
        load, imbalance, all-to-all model"]
        SRV["server.py + metrics.py
        HTTP, SSE, /metrics"]
        CAP["capacity.py
        curves -> replicas"]
    end
    BAT --> GEN
    PAG --> KV
    PFX --> PAG
    SCH --> PAG & PFX & REQ
    ENG --> SCH & BAT & STR & SPEC
    SPEC --> MTP
    ENG --> MODEL
    MODEL --> ATT & MOE
    QNT --> MODEL
    SRV --> ENG
    WL --> ENG & SRV
    CAP --> WL
    BUD --> MODEL
    MST --> MOE
```

## Hooks into existing modules

These are the only edits to existing files. Each one is an optional argument.

### `QwenMoEModel.forward` and per-row positions (Requirement 2)

Today `forward` builds one 1-D `positions = torch.arange(offset, offset +
seq_len)` shared by every row (`transformer.py`, around line 114). A ragged
batch needs a different position for each row's tokens. New optional
arguments:

```python
def forward(self, input_ids, targets=None, kv_caches=None, position_offset=0,
            positions: Tensor | None = None,      # (B, S) per-row positions; None -> today's arange
            attn_mask: Tensor | None = None,      # (B, 1, S, T) additive, hides padding / other rows
            token_mask: Tensor | None = None):    # (B, S) bool, False = padding, excluded from MoE routing
```

`positions=None` takes today's code path unchanged. With `positions` given,
the positional module must accept a `(B, S)` tensor. Whether `RoPE`,
`NoPE` and `ALiBi` in `model/positional.py` already broadcast over a batch
dimension is **not assumed**; task 6 reads that module and either confirms
it or extends it, behind the same default-identical test.

`attn_mask` composes with the existing `document_mask` the same way: an
additive `-inf` mask on top of the causal mask.

### Padding must not reach the experts (Requirement 2, 9)

A padded token is a real token to `MoELayer` unless told otherwise: it gets
routed, takes expert capacity, and distorts the load statistics and (in
training mode) the balancer. `token_mask` is threaded to `MoELayer.forward`,
which drops masked positions before routing and writes zeros back. It
defaults to `None`, meaning all tokens are real. Both `dispatch_batched` and
the loop fallback honor it. A test pins "padding does not change a real
token's output" with a MoE config (this is exactly the failure that a dense
model would not show).

### Cache protocol (Requirement 3)

`Attention` and `MLAAttention` call `kv_cache.append(k, v)` and read
`.length`. A paged cache implements the same three members, so the attention
modules need no edits:

```python
class PagedLayerKVCache:      # one per layer, holds block tables for the whole batch
    def append(self, k_new, v_new) -> tuple[Tensor, Tensor]: ...   # writes into blocks, returns gathered (k, v)
    @property
    def length(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
```

`append` writes the new keys/values into the sequences' blocks and returns
the **gathered, contiguous** `(k, v)` for the batch (padded to the longest
row, with the matching `attn_mask` supplied by the engine). This
gather-then-attend design is simple and correct. It is **not** how vLLM does
it (a fused paged-attention kernel reads blocks in place), and it copies the
whole prefix on every decode step. That copy is a known, deliberate cost; the
benchmark in task 9 measures it against `torch.cat` (journal 054) and task 19's comparison with a real engine
shows what a fused kernel buys.
A Triton paged-attention kernel is a stretch goal behind `[GPU]`, not part of
the required path.

## New modules

### `config.py` additions

```python
@dataclass
class EngineConfig:
    block_size: int = 16                  # tokens per KV block
    num_blocks: int = 256                 # pool size
    max_num_seqs: int = 16                # concurrent running requests
    max_num_batched_tokens: int = 2048    # tokens per iteration
    chunked_prefill: bool = False
    prefill_chunk_tokens: int = 256
    prefix_caching: bool = False
    preemption: Literal["recompute"] = "recompute"
    block_headroom: int = 1               # spare blocks required at admission
    speculative: Literal["off", "ngram", "mtp"] = "off"
    num_draft_tokens: int = 4
    weight_quant: Literal["none", "int8", "int4"] = "none"
    quant_group_size: int = 64
    kv_quant: Literal["none", "int8"] = "none"
    moe_gather_threshold: int = 0         # tokens/step below which the gather expert path runs; 0 = off
    max_queue: int = 128                  # waiting-queue bound

@dataclass
class ServeConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    request_timeout_s: float = 120.0
    drain_grace_s: float = 30.0
    retry_after_s: int = 1
```

Validation in `__post_init__`: positive sizes, `block_size` a power of two,
`num_blocks * block_size >= max_seq_len` of at least one sequence,
`prefill_chunk_tokens <= max_num_batched_tokens`, `num_draft_tokens >= 1`,
`int4` requires `quant_group_size` dividing every quantized `in_features`.
Each field gets a CLI flag on the scripts that use it, and the existing
"every config field is reachable from the CLI" test is extended.

### `budget.py` (Requirement 1.1-1.3)

Pure arithmetic, no model construction (the lesson of journal 037: an
estimator that builds a real model can OOM on the config it is estimating).

```python
def kv_bytes_per_token(cfg: ModelConfig, dtype_bytes: int) -> int
def weight_bytes(cfg: ModelConfig, dtype_bytes: int) -> int            # reuses train/scaling.py param counts
def max_concurrent_sequences(cfg, dtype_bytes, memory_bytes, context_len, reserve_frac) -> int
def decode_step_lower_bound_s(cfg, batch, context_len, dtype_bytes, mem_bw_bytes_s) -> float
def arithmetic_intensity(cfg, batch, context_len, dtype_bytes) -> float
```

Hardware figures are always arguments. The module ships no table of GPU
specs, so it cannot assert a number about a named device. The MoE case is
the subtle one: weight bytes *read per step* is not total weight bytes. It is
the dense weights plus the experts touched, which depends on batch size and
routing (Requirement 9.2). `budget.py` takes an `experts_touched` argument,
defaulting to "all" (an upper bound), and `moe_stats.py` supplies the
measured value.

### `workload.py` and `bench.py` (Requirement 1.4-1.6)

A workload is a small dataclass serialised next to the results:

```python
@dataclass
class Workload:
    arrival: Literal["poisson", "closed"]; rate_rps: float | None; concurrency: int | None
    prompt_len: Distribution; output_len: Distribution     # e.g. lognormal or empirical, with params
    shared_prefix_frac: float; shared_prefix_len: int
    n_requests: int; warmup_requests: int; seed: int
```

`bench.py` replays it against any `Backend` (`submit(request) -> async
token stream`): the in-process engine, the HTTP server, or an external
OpenAI-compatible endpoint, so the same workload file drives the from-scratch
engine, vLLM and SGLang. Percentiles are computed from per-request records,
warm-up requests are excluded, and **open-loop** (arrivals independent of
completions) is the default for latency claims, because closed-loop hides
queueing. Goodput is the rate of requests meeting a stated TTFT and TPOT SLO.

### `batch.py` (Requirement 2)

`generate_batch(model, tokenizer, prompts, ...) -> list[str]` left-pads to
the longest prompt, builds per-row `positions` (so a row's real tokens sit at
positions `0..len-1` regardless of padding), an `attn_mask` that hides
padding, and a `token_mask` for the MoE. It decodes with per-row stop
tracking. This is the first real consumer of the hooks above and the
stepping stone for the engine: the engine's forward is `generate_batch`'s
loop with a scheduler deciding the batch each step.

Left-padding keeps every row's *last* token in the same column, so the
next-token logits are one slice `logits[:, -1, :]`. The cost is wasted
compute on pads; continuous batching (below) removes most of it.

### `paged_cache.py` and `prefix_cache.py` (Requirements 3, 4)

```python
class BlockPool:
    def __init__(self, num_blocks, block_size, layout): ...    # one big tensor per layer: (num_blocks, block_size, ...)
    def allocate(self) -> int            # raises OutOfBlocks
    def free(self, block_id: int) -> None
    def ref(self, block_id) -> None; def unref(self, block_id) -> None
    stats: used, free, fragmentation
```

Storage is one preallocated tensor per layer of shape
`(num_blocks, block_size, n_kv_heads, head_dim)` for K and V (or
`(num_blocks, block_size, latent_dim)` and the RoPE key for MLA). Preallocating
removes the allocator from the hot loop, makes `OutOfBlocks` an explicit
condition the scheduler can react to, and makes "memory reserved vs memory
used" (Requirement 3.6) a simple count.

A `BlockTable` is a per-sequence list of physical block ids. Position `p`
lives in `block_table[p // block_size]` at offset `p % block_size`.

**Prefix cache.** A full block's key is `hash((parent_block_hash,
tuple(token_ids_in_block)))`, so a block is only reused when everything
before it matches too. A hit increments the reference count and skips
prefill for those tokens. Blocks are immutable once full and shared; a
sequence appending into a shared, partially-full block copies it first
(copy-on-write). A block whose refcount hits zero moves to an LRU list and
is reclaimed only when `allocate` finds the free list empty.

Hash collisions: a hit is **verified** against the stored token ids rather
than trusted on the hash alone, so a collision costs a miss, never a wrong
answer.

### `request.py`, `scheduler.py`, `engine.py` (Requirement 5)

```python
@dataclass
class SamplingParams: temperature, top_k, top_p, min_p, repetition_penalty, seed,
                      max_new_tokens, stop: tuple[str, ...]

@dataclass
class Request: id, prompt_ids, params, arrival_time, priority,
               state: Literal["waiting","running","finished","aborted"],
               output_ids, block_table, num_computed_tokens, finish_reason
```

`Scheduler.schedule() -> Plan` runs once per iteration:

1. Retire finished/aborted requests and free their blocks.
2. Keep running requests; for each, ensure a block exists for its next
   token. If the pool is empty, **preempt** the lowest-priority running
   request (latest arrival by default): free its blocks, set
   `num_computed_tokens = 0`, return it to the front of `waiting`
   (recompute on re-admission; prefix caching makes the recompute cheaper
   when on).
3. Admit waiting requests in order while `max_num_seqs`,
   `max_num_batched_tokens` and block headroom allow. A prompt longer than
   the remaining token budget is **chunked** when `chunked_prefill` is on, and
   waits otherwise.
4. Return a `Plan`: which requests prefill (and how many tokens each) and
   which decode.

`Engine.step()` takes the plan, runs the forward, samples, appends tokens,
updates states and emits events. Decision: with chunked prefill, an
iteration makes **two forward calls** (one for the prefill chunks, one for
the decode rows) rather than one fused variable-length call. The schedule
and the memory behavior are the same as production's, the code stays
shorter, and the cost (weights read twice per mixed iteration) is something
the write-up states and measures. A single varlen call is a stretch goal that
needs a flat-token layout for attention.

Fairness and starvation: waiting order is FCFS within priority; a preempted
request keeps its original arrival time, so it is not starved behind new
arrivals. Preemption is the only memory-pressure response in the first
version; swapping to CPU is out of scope.

Determinism: the engine takes a `clock` and a per-request `torch.Generator`
seeded from `SamplingParams.seed`, so a seeded request's samples do not
depend on its batch-mates (Requirement 6.2). Without a seed the engine uses
its own generator.

### `streaming.py` (Requirement 6)

An incremental detokenizer holds back bytes of an incomplete UTF-8 sequence
(the byte-level BPE can split a character across tokens) and emits text only
at character boundaries. Stop strings are matched on the **decoded text
stream** with a hold-back buffer of `len(longest_stop) - 1` characters, so a
partial match is not shown until it resolves; on a full match the text
before it is flushed and the request finishes with reason `stop`.

### `speculative.py` (Requirement 7)

```python
class Drafter(Protocol):
    def propose(self, req: Request, k: int) -> list[int]: ...

class NgramDrafter:   # prompt lookup: find the last n tokens earlier in the context, propose what followed
class MTPDrafter:     # run the model's MTPHead on the trunk hidden state of the last committed token
```

**Verify.** Feed `[last_committed, d1..dk]` in one forward. Position `i`'s
logits give the target distribution for draft `d_{i+1}`.

- *Greedy:* accept `d_{i+1}` while it equals the argmax at position `i`; at
  the first mismatch, commit the argmax instead. If all `k` match, commit
  the extra token from position `k`. Output is token-identical to plain
  greedy by construction.
- *Sampling:* the standard rejection rule. Accept `d` with probability
  `min(1, p_target(d) / q_draft(d))`; on rejection, resample from
  `norm(max(0, p_target - q_draft))`. This preserves the target
  distribution exactly. The n-gram drafter is deterministic, so `q` is a
  point mass and the rule reduces to "accept with probability
  `p_target(d)`."

**Rollback.** The verify forward wrote `k+1` positions into the cache.
After acceptance the engine truncates the block table to the committed
length (`BlockTable.truncate(n)`), freeing any block that is now empty, and
resets `num_computed_tokens`. A test covers a rejection that falls on a
block boundary.

**MTP caveat.** `MTPHead` was trained to predict tokens at offset +2, +3 from
the trunk's hidden state, and the project's checkpoints that have
`mtp_depth > 0` are the only ones that can use `MTPDrafter`. The
implementation must read `model/mtp.py` and `_mtp_losses` first to see
exactly what the head consumes (the chain in journal 028), because a drafter
that feeds it the wrong thing will "work" and accept almost nothing. The
task measures acceptance rate before claiming a speedup.

### `quant.py` (Requirement 8)

`QuantLinear(nn.Module)` stores an `int8` (or two int4 values packed in one
`uint8`) weight with per-group fp16/fp32 scales, and dequantizes in
`forward` before the matmul. A converter walks a model and swaps the
`nn.Linear` leaves whose names match an allow-list (attention projections,
`w_gate`/`w_up`/`w_down` of routed and shared experts, the LM head); norms,
embeddings and the router stay in full precision (the router's top-k is
sensitive to small logit shifts).

This is **dequantize-then-matmul**. It reduces resident memory and weight
bandwidth only if the dequantize is fused with the matmul, which this version
does not do. The results must say so (Requirement 8.5). A fused low-precision
kernel is the `[GPU]` stretch, and the honest expected outcome on a laptop is
"smaller, not faster," which is itself the lesson.

KV quantization stores int8 K/V plus a per-(token, head) scale inside the
paged cache and dequantizes in `append`'s gather.

### `moe_stats.py` and `ep_model.py` (Requirement 9)

`moe_stats` hooks `MoELayer` routing (the trace machinery already records
router decisions) to count, per layer and step, which experts are touched and
how many tokens each receives, then reports the distinct-experts-per-step
curve over batch size, bytes of expert weights read, and the imbalance
factor `max(load) / mean(load)`.

`ep_model` is arithmetic: given `E` experts over `G` devices, a measured
per-expert load, hidden size, dtype and a link bandwidth argument, it
estimates dispatch and combine all-to-all volume and time, and the step time
when the busiest device sets the pace. Everything it returns is labelled
**estimated**.

The gather-based expert path (Requirement 9.1) is for tiny batches: with
`T` tokens and top-`k` experts there are only `T*k` (token, expert) pairs, so
gather those experts' weights (or loop over the distinct experts) instead of
building the sorted capacity grid `dispatch_batched` uses. It is selected by
`moe_gather_threshold`; `0` keeps today's path.

### `server.py` and `metrics.py` (Requirement 10)

`ThreadingHTTPServer` handlers translate requests into `Engine.submit(...)`.
One **engine thread** loops `Engine.step()` and publishes token events to
per-request queues the handler threads drain, which keeps all model and
scheduler state single-threaded. SSE is written as chunked
`text/event-stream` with `data: {...}\n\n` events and a final `[DONE]`.
A client disconnect (a write that raises) triggers `Engine.abort(id)`.

`metrics.py` is a small counter/gauge/histogram registry that renders the
Prometheus text exposition format. Histogram buckets are fixed and
documented, because a bucket layout is a decision about what is measurable.

Lifecycle: `/readyz` is false until the model is loaded, a warm-up request
has completed, and the engine loop is running. On SIGTERM the server flips
`/readyz` to false (so a load balancer stops sending traffic), rejects new
work with `503 Retry-After`, waits up to `drain_grace_s` for in-flight
requests, aborts the rest, and exits.

### `capacity.py` (Requirement 13.1)

Input: a measured curve (offered load -> p99 TTFT/TPOT, from `bench.py`), an
SLO, a target concurrency or request rate and a request mix. Output: the
per-replica sustainable rate at the SLO (the last point on the curve inside
it), replicas needed with a stated headroom factor, and the arithmetic shown.
It refuses to extrapolate beyond the measured range and says so.

## The real-model track (Requirement 15)

Our own checkpoints are small and weakly trained, so measurements on them say little about a
real model's KV size, acceptance rates or quantisation behaviour. The engine therefore also
runs **Qwen3-1.7B**, an open dense model (28 layers, 16 query and 8 KV heads of width 128,
hidden size 2048, SwiGLU FFN of 6144, vocabulary 151,936, RoPE base 1e6, tied embeddings).

Why this model: its attention is the one `Attention` already implements (GQA, per-head QK-norm,
rotate-half RoPE, RMSNorm). The only structural difference is a dense FFN, so the only model
change is `ModelConfig.ffn_type="dense"` (default `"moe"`), which swaps each block's MoE layer for
one SwiGLU FFN. `qwenmoe/infer/hf_import.py` maps the Hugging Face names onto ours and refuses
configs it does not understand (a different model type, sliding windows, RoPE scaling, a head
width that does not divide the hidden size, as Qwen3-4B's does not).

What it cannot show: anything that needs experts. Those topics (tasks 7, 17, 22) stay on our own
MoE, and their Part B says "not applicable". If an MoE is wanted later, OLMoE-1B-7B (64 experts,
top-8, about 7B total parameters) is the candidate, at a cost of memory and some new model code.
**Superseded 2026-12-06:** a real MoE is now planned as Phase 6, with several candidates. See "Phase 6: a real
pretrained MoE" below.

**Dense first (2026-12-06).** Qwen3-1.7B is now also the model for task 19's open-engine comparison: the same
downloaded folder is loaded by our importer, by vLLM and by SGLang. Our 300M checkpoint (`runs/fineweb_300m/…/step_1231.pt`)
stays Part A, for correctness only, and is not trained further.

Correctness oracle: `transformers`' own Qwen3 implementation, on a tiny random model in the test
suite (no download) and on the real weights in the journal's experiment. Dtype: fp32 for parity
and for comparability with Part A; bf16 is a later study (task 16). This repo's RMSNorm computes in
the input dtype, whereas `transformers` upcasts to fp32 for the variance, so bf16 numerics would
differ slightly from the reference; fp32 does not.

## Phase 6: a real pretrained MoE (Requirement 16, added 2026-12-06)

**Why it is an extension, not a restart.** Nothing in `qwenmoe/infer/` is specific to the dense FFN or to our MoE. The
engine calls `QwenMoEModel`; paging, batching, chunking, the prefix cache, sampling, speculation and serving touch
attention and scheduling only. `MoELayer` already implements the common design: softmax router, top-k weights
renormalised to sum to 1 (`select_top_k`, `qwenmoe/model/moe.py`), and optional shared experts (`n_shared_experts` may
be 0). Our parameter names are `blocks.i.moe.router.gate.weight`, `blocks.i.moe.routed_experts.j.w_{gate,up,down}.weight`
and `blocks.i.moe.shared_experts.j.w_{gate,up,down}.weight`.

**Candidates.** The details below are **from memory and must be checked against each `config.json` in task 25**.
Sizes are bf16 weights.

| model | size | runs on the 24 GB laptop | gaps expected here |
|---|---|---|---|
| Qwen3-30B-A3B | ~60 GB | no | Head width × heads ≠ hidden size, which `Attention` assumes (`head_dim = d_model // n_heads`) and the importer refuses, so a decoupled `head_dim` knob is needed. Otherwise the family of the dense model already imported (same tokenizer), so dense-vs-MoE is the cleanest comparison. |
| OLMoE-1B-7B | ~14 GB | barely | No top-k renormalisation; QK-norm over the full projection width, not per head. |
| Granite-3.0-1B-A400M | ~2.6 GB | yes | Scaling multipliers on embeddings, attention, residuals and logits. |
| DeepSeek-V2-Lite | ~31 GB | no | MLA dimensions that may not match `MLAAttention`'s; first layer(s) dense in an MoE stack; no renormalisation; possibly RoPE scaling. The open engines' original target in the runbook. |

**Checked 2026-12-06 (task 25, journal 066): the table above is superseded** by the facts read from each `config.json`.
Corrections: Granite is stored in fp32 (5.54 GB, not ~2.6 GB); OLMoE also needs RMSNorm eps 1e-5; DeepSeek-V2-Lite's MLA
dimensions match but it needs a latent norm, interleaved-RoPE row permutation and YaRN (attention scale x1.59), and its
first layer is dense. Sizes in decimal GB were right. The recommendation below was **overturned the same day**: no 80 GB card is available, so the real MoE is **Granite-3.0-1B-A400M** on the laptop (journal 066, "Update").

**Default recommendation (task 25 confirms or overturns it).** Qwen3-30B-A3B on the GPU, developed on the laptop
with tiny random Qwen3-MoE configs for parity, exactly as task 8a tested the dense import without a download. A
laptop-sized real model (Granite or OLMoE) is optional and costs its own knobs.

**Importer.** `hf_import.py` grows a second family branch beside dense Qwen3, not a generic loader: one name map,
strict loading, refusal of anything unmapped. Each architecture gap is a `ModelConfig` field, off by default, made in
both `forward` and `forward_with_trace` (or the trace raises).

**Implemented 2026-12-06 (task 26, journal 067) for Granite, the model task 25 chose.** The four scalars are
`ModelConfig.attention_scale`, `embedding_multiplier`, `residual_multiplier`, `logits_scaling`; `hf_import.py` dispatches on
`model_type` (`FAMILIES`), splits Granite's fused expert tensors, checks its stored `lm_head.weight` against the tied
embedding, and loads by streaming (`load_qwen3` loads any supported family; the name is historical).
**Task 27 (journal 068):** the same engine, unchanged, passes the matrix on a Granite-shaped model and matches `transformers` on the
real weights (`scripts/hf_parity.py`).
**Task 28 (journal 069):** `scripts/bench_moe.py` takes `--hf-dir` and has a `stack` section; `moe_stats.StackTimer` times
`_stack_expert_weights`. On Granite the copy is 26-31% of a measured decode step (MPS, fp32).
**Task 30 (journal 070):** closes Phase 6 on the laptop. Dense Qwen3-1.7B against Granite in the same harness: Granite reads fewer bytes
and is slower (×1.68 to ×2.40 per step); the lack of a fused kernel, expert parallelism and a router-aware scheduler is listed, with
what was not measured. Task 29 stays open (needs a GPU).

**What the oracle covers and what it does not.** Greedy equality with `generate()` (and `generate()` with
`transformers`) proves the engine is *correct* on the MoE. It says nothing about speed. At 128 experts and top-8, our
`dispatch_batched` and `dispatch_gather` paths will be slow. Journal 044 found routing data movement to be ~43% of a
training step, and journal 062 found the gather path wins only at one token per step. Phase 6 measures that cost and
attributes it. It does not promise to remove it; a grouped-GEMM or fused-MoE kernel is out of scope unless added as its
own task.

**Risks.**
1. **Disk and memory.** On 2026-12-06 the laptop had 24 GB free (95% full) and 24 GB RAM. A 60 GB model is GPU-only;
   real-weight fp32 parity for it does not fit one 80 GB card, so its parity is bf16 against `transformers` bf16 with
   the tolerance stated (journal 065's rule: in bf16, judge against float32 where possible, never demand token
   equality).
2. **Unverified architecture details.** The table above is a starting point. Task 25 reads the configs before any
   code.
3. **Open-engine support.** vLLM and SGLang support for the chosen model and the installed versions are checked on
   the machine, not assumed.

## Testing strategy

- **Oracle tests.** For each decode path, a small CPU config (the existing
  `SMOKE_TEST` size) and several prompts of different lengths: the path's
  greedy output equals `generate()`'s. Parameterized over
  `rope`/`nope`/`alibi`, GQA/MLA, softmax/sigmoid routing.
- **Default-path tests.** Each hook has a test that calling it without the
  new argument is `torch.equal` to a captured pre-change output.
- **Scheduler tests** use a fake clock and a stub model that returns fixed
  logits, so arrival order, admission, preemption and chunking are asserted
  as exact schedules, not timings.
- **Property tests** (hypothesis is not a dependency, so a seeded random
  loop): random arrival times, lengths and pool sizes; invariants are that
  every block is freed exactly once, no block is in two live tables unless
  its refcount says so, and every finished request matches the oracle.
- **Distribution tests** for speculative sampling use a tiny vocabulary and
  enough samples that a stated chi-square bound is meaningful; the sample
  size and bound are in the test, not hidden.
- **Server tests** run the server on an ephemeral port in-process with the
  `SMOKE_TEST` model: streaming, disconnect, `429`, drain.

## Risks and where this design is least certain

1. **Padding in MoE** (above). If `token_mask` is skipped, ragged-batch
   outputs differ from the single-request oracle and the failure looks like a
   numerical bug. The oracle test with a MoE config catches it.
2. **Per-row positions in `positional.py`** may not broadcast over batch.
   Task 6 starts by reading it; if ALiBi's bias is built for one shared
   position vector it needs the larger change.
3. **Gather-then-attend cost.** The paged cache will be slower than the
   contiguous one on this machine. That is expected and measured, not a
   defect. The risk is the opposite: a reader concluding "paging is slow."
   The write-up must separate "paging saves memory" from "this gather is not
   a fused kernel."
4. **MPS vs CPU vs CUDA behavior differs.** Journal 035 measured a 13x MPS
   slowdown for one config, and journal 041 an MPS allocator growth that
   `empty_cache()` fixes. Benchmarks on MPS carry that caveat; only `[GPU]`
   results speak about GPU serving.
5. **Speculative decoding on a small, under-trained model.** The MTP head and
   the model are weak, so acceptance may be near zero. A low acceptance rate
   is a result, to be reported with its cause, not tuned away.
6. **Time-dependent tests** are a recurring source of flakiness; scheduler
   logic takes an injected clock and is never tested with `sleep`.
7. **Not apples-to-apples.** vLLM/SGLang cannot load `qwenmoe` checkpoints,
   so the engine comparison is at the workload level on a different (open)
   model. Every comparison table says so (Requirement 11.4, 12).

## What was built, and where it differs from this design (tasks 6-12, written 2026-11-26)

This document is the design as planned. Implementing tasks 6-12 changed some decisions; the journal entries (050-057) carry the evidence. Where this
document and the code disagree, the code and the entry below are right.

**Per-row positions (task 6, [050](../../../journey_of_a_model/inference-engineering/050-per-row-positions-and-padding-masks.md)).** `positional.py` accepts `(B, S)` positions. Attention derives
each key's position from the first query's (`positions[:, :1] + column - (kv_len - seq_len)`), so only position *differences* matter, and a constant shift per row is a
no-op for RoPE, NoPE and ALiBi. Consequence: a test that mutates positions by a constant cannot fail (an equivalent mutant), and the oracle tests need a model whose output
depends on context (`init_std=0.6`; at the default init a tiny model's greedy tokens barely do).

**The real-model track (task 8a, [052](../../../journey_of_a_model/inference-engineering/052-a-real-model-through-the-same-engine.md)).** Added during task 8 as Requirement 15: every topic gets a Part A on
our MoE and a small Part B on Qwen3-1.7B (dense, so MoE-only topics say "not applicable").

**Paged cache (task 9, [054](../../../journey_of_a_model/inference-engineering/054-paged-kv-cache.md)).**
- `BlockPool` is bookkeeping only (ids, reference counts, `OutOfBlocks`, stats). Per-layer storage lives in `PagedLayerKVCache` / `PagedLatentKVCache`: one tensor of
  `num_blocks * block_size + 1` token slots per layer, indexed by block id. The extra slot is never written, so padding columns read zeros without a mask pass.
- One block table per sequence, shared by every layer (`PagedBatch`); `begin_step(new_len, counts, extend)` prepares the write and gather indices once per forward, and `rebind` lets the
  engine point the same storage at a different set of tables every iteration.
- The gather returns the contiguous cache's left-padded layout, so `positions` and `attn_mask` are unchanged. It copies the prefix every step (the deliberate cost, measured at 2-8% of a decode step).
- `BlockTable.extend` is all-or-nothing.

**Engine (task 10, [055](../../../journey_of_a_model/inference-engineering/055-continuous-batching-engine.md)).**
- `Scheduler` has no model in it; a `Runner` protocol (`PagedRunner` for the real model, a stub for exact schedules) computes logits.
- Blocks are reserved when the plan is made, so a forward never allocates. The first admission into an empty batch needs no headroom.
- Liveness constraints checked in the constructor: the pool holds one full sequence; without chunking `max_num_batched_tokens >= max_seq_len` (a preempted request recomputes whole).
- Per-request seeds and stop *strings* are not in this task; stop token ids are. (They came in task 13, below.)

**Chunked prefill (task 11, [056](../../../journey_of_a_model/inference-engineering/056-chunked-prefill.md)).** A request always has uncomputed tokens; a decode step is the case where one is left. An iteration gives each running
request `min(uncomputed, chunk, budget left - decode rows still queued)` tokens and samples a token only when a chunk reaches the end of the request's tokens. Admission still requires the *whole* prompt's blocks and subtracts
blocks already promised to prompts in flight. With it off the scheduler takes the task 10 path unchanged. `max_num_seqs <= max_num_batched_tokens` is required with chunking.

**Prefix cache (task 12, [057](../../../journey_of_a_model/inference-engineering/057-prefix-caching.md)).**
- The key is chained exactly as designed. Verification compares stored tokens *and the parent entry by identity*, which by induction makes the whole prefix equal; a forced collision is a miss.
- At least one token is always computed (the next token comes from the last position's logits), so the lookup is capped at `(len - 1) // block_size` blocks.
- Idle cached blocks count as free (they can be evicted at any time), so admission counts the idle blocks a hit revives.
- Only *full* blocks are registered, generated tokens included. Copy-on-write is needed only when a table is rolled back into a registered or shared block (speculative decoding, task 14); ordinary decoding never writes into a full block.
- **Release order matters:** a table releases blocks leaf first (`BlockPool.release_leaf_first`, default `True`), so the oldest idle block is a leaf and eviction takes tails first. Root first strands every descendant of the first evicted block
  (measured: a shared prefix never hit under churn). The old order stays selectable so the difference can be measured.

**Sampling and streaming (task 13, [058](../../../journey_of_a_model/inference-engineering/058-sampling-and-streaming.md)).**
- `SamplingParams` gained `seed` and `stop_strings` (both default to "off"). A seeded request owns a CPU `torch.Generator` and draws **one uniform per sampled token**; the id comes from `draw_from_cdf` (inverse CDF on the device),
  not `torch.multinomial`. Unseeded requests keep the global generator and `multinomial`, bit for bit. (A first version copied the probabilities to the CPU for `multinomial`: dearer at a 152k vocabulary, cheaper at 4k; 058 has the numbers.)
- Text lives in `qwenmoe/infer/streaming.py`, not in the scheduler: the scheduler still sees only token ids. The engine takes an optional tokenizer, feeds each sampled token to a per-request `TokenStream` and puts the new text in
  `Event.text`. Stop strings need a tokenizer and are refused without one. A stop token id is a control token (kept in `output_ids`, never shown); a stop string ends the request after its last token was computed, so that token is kept too.
- The match rule for several stop strings is "the match that ends first, ties to the one that starts first": the only rule whose result does not depend on how the text was cut into pieces.
- `AsyncEngine` runs `step()` on the event loop's thread (no locking needed, a forward pass blocks other coroutines); a real server (task 18) would run the engine in its own thread.
- Not built: `n > 1`, log-probabilities, logit bias, constrained decoding, a batched sampler that groups rows with equal settings (the per-row loop costs 5% to 12% of a B=8 step; 058).

**Speculative decoding (task 14, [059](../../../journey_of_a_model/inference-engineering/059-speculative-decoding.md)).**
- A draft is **opportunistic**, chosen after the scheduler planned the iteration: it takes only the token budget left over (`max_num_batched_tokens` minus the plan's tokens), only free blocks (an `OutOfBlocks` shortens it, nothing is ever evicted
  for a draft), and at most what the request can still use (`min(num_draft_tokens, max_new_tokens - generated - 1, max_seq_len - len - 1)`). The scheduler is unchanged.
- The verify is `PagedRunner.verify`: the chunk layout of task 11 (`chunk_inputs`) with `1 + k` tokens per row. After acceptance `BlockTable.truncate(L + c - 1)` rolls the cache back to every committed token but the last. No copy-on-write was needed
  (the prefix cache registers only committed full blocks, after the rollback), so the note in the prefix-cache bullet above did not materialise.
- **Acceptance is "sample, then compare", not a separate rejection test.** Both drafters propose a single definite token (a point mass), where the standard rule collapses to: draw the target's token with the uniform number plain decoding would use, commit it,
  and call the guess accepted when they are equal. A seeded request therefore gets **the same tokens with speculation** (one uniform per committed token; the generator is rewound for positions that were not used). The general rule for a drafter that samples
  from a distribution `q` is `rejection_step`, tested by exact enumeration and a chi-square bound, but no drafter here uses it.
- `NgramDrafter` (prompt lookup) is stateless. `MTPDrafter` keeps a paged cache of the head's own attention and needs the trunk hidden state of every committed position (`PagedRunner(capture_hidden=True)`, `forward(return_hidden=True)`). It gives **one** draft
  token (one head), refuses `prefix_caching` (a hit skips positions the trunk never computed), and drops a request whose head cache falls out of step.
- Off by default: `speculative="off"` builds no drafter and the per-iteration record is the old one.
- Not built: a draft *model*, Medusa/EAGLE heads, a chain of MTP heads of depth > 1, adaptive draft length (the measurements say it is the first thing to add: sampled decoding with an n-gram drafter at 3-10% acceptance loses 15-35%), tree verification,
  a batched sampler for the verify rows.

**Quantization (task 16, [061](../../../journey_of_a_model/inference-engineering/061-quantization.md)).**
- `QuantLinear` keeps int8 codes (or two int4 codes per `uint8`) and one fp16 scale per group of `quant_group_size` input features. Its `.weight` is a **property** returning the dequantized matrix, so `MoELayer`'s batched dispatch (which stacks `expert.w_gate.weight`),
  the trace path and everything else that reads `.weight` work unchanged: nothing in `model/` knows quantization exists, so with it off every path is the old one by construction.
- The codes are computed from the scale **as stored** (after rounding it to fp16), so `|w - q*s| <= s/2` holds for the scale the dequantizer uses. The symmetric code range is `[-q_max, q_max]` (127 / 7); the one unused int4 code costs one level.
- The allow-list is by attribute name (`w_q w_k w_v w_o`, the MLA projections, `w_gate w_up w_down w_1 w_2`, `lm_head`); the router (`gate`), norms, the embedding and the MTP heads are never converted, and `quantize_model` reports every `nn.Linear` it kept and why. A group size that does not
  divide a layer is an error naming the layer. The tied LM head is quantized as a separate copy: the embedding table stays full precision.
- `Engine.from_model` converts a **deep copy** when `weight_quant != "none"`; a caller who cannot afford two models calls `quantize_model(..., inplace=True)` first. `kv_quant="int8"` is in the paged cache classes: one fp16 scale per (token, head) for keys and values, per token
  for MLA's latent and RoPE key; `append` quantizes what it writes and returns the dequantized prefix. A row is quantized on its own, so the engine on an int8 cache stays row-independent (solo = batched = chunked = prefix-cached = preempted = speculative; tested).
- **Dequantize-then-matmul, as designed: smaller, not faster.** Not built: a fused low-precision kernel, activation quantization (SmoothQuant, fp8), calibration-based methods (GPTQ, AWQ), a saved quantized checkpoint format, int4 KV.

**MoE inference behaviour (task 17, [062](../../../journey_of_a_model/inference-engineering/062-moe-inference.md)).**
- `moe_stats.RoutingRecorder` hooks every `MoELayer` and reads its cached `last_expert_counts` (pairs per expert), counting only real tokens; nothing in the model changed for the statistics. `moe_stats` also holds the uniform-routing prediction `N(1-(1-k/N)^T)` and its spread (exact against enumeration), the imbalance factor, bytes against a dense model of equal active
  parameters, and a seeded Monte Carlo of a *uniform* router, the baseline a measured imbalance has to be read against (with few tokens even a perfect router is uneven).
- `ep_model` is arithmetic and every result carries `label = "estimated"`: dispatch and combine volume `P (G-1)/G d b`, two latencies, each device's expert time as `max(compute, weight read)`, and the straggler slowdown (the slowest device over the same work spread evenly). Link bandwidth, latency, memory bandwidth and peak are arguments.
- `dispatch_gather` (the Requirement 9.1 path): each (token, expert) pair is a row of a batched matmul; the distinct experts' weights are stacked once and indexed per pair, which copies `P - K` experts when pairs share one and nothing when every pair is distinct (always, at one token). `MoELayer.gather_threshold` (0 = off) selects it strictly below that many tokens; it is **not** a config field
  but a run property that `PagedRunner` sets on the layers for one forward and restores afterwards, also on an exception, in every forward (`_run` and `decode`). `forward_with_trace` is unchanged.
- Measured result worth designing around: the gather path wins only at one token per step (x1.25) and loses from three; the expert-parallel all-to-all is latency, not bandwidth, at decode.
- Not built: a grouped-GEMM or fused-MoE kernel, expert replication (EPLB), node-limited routing, a multi-device run, and a measurement on a converged or real small MoE checkpoint.

**Not built.** A Triton paged-attention kernel (no task builds one; task 19's comparison with a real engine shows what one buys), a single variable-length forward call for mixed iterations (still two calls), swapping to CPU.

**Serving surface (task 18, [063](../../../journey_of_a_model/inference-engineering/063-the-serving-surface.md)).**
- `InferenceServer` is given an engine *factory* and calls it in the engine thread, so no other thread ever holds the engine; requests reach it as messages on one inbox, tokens leave on per-request queues. Admission (`add_request`, `QueueFull`) runs in that thread, so the handler waits for "admitted / queue full / invalid"; there is no `Engine.submit` or `Engine.abort`, the existing `add_request` and `cancel` are used.
- Disconnects are noticed by a failed write (streams) **and** by looking at the socket every 0.1 s on a clock (non-streaming requests write nothing until the end). The first version looked only when its queue was empty, which a busy request never lets happen; a test found it.
- Admit-or-reject and the in-flight count share one lock, so drain cannot miss a request between its check and its submit. Ready = loaded, one warm-up request run through the real path, loop running; `/readyz` is also false while draining or after a crash. A crash of `step()` is not isolated per request: it stops the engine thread and fails all in-flight requests.
- The documented subset is `COMPLETIONS_SUBSET` in `server.py`; `temperature` defaults to 0 (OpenAI's is 1); unknown fields are 400, not ignored.
- Metrics use fixed documented grids (`TTFT_BUCKETS`, `TPOT_BUCKETS`, `E2E_BUCKETS`; the widest neighbouring ratio is 3, 2.5 and 3); the warm-up is in no series. The registry has its own reference reader (`parse_text`, `quantile_from_buckets`) that the tests and the benchmark use.
- Measured: HTTP and detokenization are invisible at one client and about a tenth of throughput at four (about 4 points from a batch that averages 3.85 requests; the rest not isolated). Not built: TLS, authentication, per-client fairness, chunked uploads, `n > 1`, log-probabilities, a chat endpoint, per-request fault isolation.

**Capacity, overload and faults (task 23, [064](../../../journey_of_a_model/inference-engineering/064-capacity-overload-and-faults.md)).**
- `capacity.py` is pure arithmetic: the sustainable rate is the last point of the unbroken run inside the SLO (a later point that comes back inside is ignored; a point that rejected arrivals is outside; the knee between two points is never interpolated); `plan` refuses (`ExtrapolationError`) when no point is inside the SLO or the mix differs (`allow_rescale` converts by output tokens and says so), and labels everything `estimated` unless `validated_rps` from a fleet-scale test is given. Users become a rate by `N / (Z + R)`.
- `loadtest.py` holds the open-loop HTTP generator and the injectors (`fail_after`, `stall_after`, `NeverReads`, `burst`); `scripts/load_test.py` runs `sweep` and `overload` against a separate `serve.py` process and `faults` in process.
- Three `ServeConfig` knobs, each off by default: `stall_timeout_s` (a heartbeat stamped by the engine loop each iteration; `/healthz` 500 and `/readyz` 503 when stale, judged only once ready), `socket_timeout_s` (was a literal 60) and `send_buffer_bytes` (`SO_SNDBUF`). A request inside a hung step still has no deadline of its own, because timeouts are enforced by the engine thread between steps.
- Deployment: `deploy/Dockerfile` and `deploy/k8s/` (Deployment with startup, liveness and readiness probes that ask three different questions, `maxUnavailable: 0`, a termination grace above preStop plus the drain grace; a PDB; an HPA on `qwenmoe_queue_depth`, not CPU; alert rules). Checked by `tests/test_deploy_manifests.py` against `serve.py`'s own parser and the real `/metrics` page; run on a one-node minikube with a CPU test image (`deploy/verify_minikube.py`), never on a GPU or multi-node cluster.
- Measured (one loaded laptop, 300M, MPS): sustainable 1.246 req/s at p99 TTFT 2 s / TPOT 0.12 s; 151 replicas for 3,000 users at 20 s think time (estimated); a bounded queue cuts admitted p99 TTFT at 5.19 req/s from 15.9 s to 3.06/2.52/2.15 s (bounds 8/4/2) but **never inside the SLO**, a prediction for bounds 4 and 2 was 37% and 75% low and the floor is unexplained. Not built: a router, a cluster run, per-request fault isolation, SIGKILL testing.
- Seen on minikube: a rolling update with streams in flight finished all of them (a 1 s drain grace cut all of them); **a liveness kill used the pod's 90 s drain grace, so a frozen process took 124.1 s to be restarted**; the liveness and startup probes now set `terminationGracePeriodSeconds: 10` (38.7 s). `serve.py` exits 1 by itself when the engine thread dies.

**Preparation for the GPU (before tasks 5 `[GPU]` and 19, [065](../../../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md)). Nothing here has run on CUDA.**
- `precision.py`: one `--dtype {float32,bfloat16}` flag. Position buffers stay float32 under any conversion (`positional._Float32Buffers`) and sampling is computed in float32; both were bugs (the second made 34-87% of the probability mass undrawable in bf16 seeded sampling).
- `smoke.py` / `scripts/gpu_smoke.py`: float32 must reproduce `generate()`'s tokens; **in bf16 token equality is not required** (it does not hold for `generate()` against itself): the engine's largest logit error against float32 must be at most twice the plain model's on `generate()`'s path or on the engine's own prefixes. Each configuration must be seen to use its feature.
- `gpu_profile.py` (CUDA device events), `scripts/replay.py` (one client for three servers; counts tokens from stream usage, which `server.py` now sends on request), `scripts/gpu_session.py` and `scripts/gpu/`.
- Not prepared: `torch.compile` and CUDA graphs on the decode step (task 5 asks for them; the growing KV cache changes shapes every step, so it needs a static-shape decode path), tasks 21-22.

