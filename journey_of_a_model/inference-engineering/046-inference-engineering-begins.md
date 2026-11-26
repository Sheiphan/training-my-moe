# 046 — Inference engineering begins: what this version adds, and what it leaves alone

**Type:** plan / decision + tooling (scaffolding; task 1 of `.kiro/specs/inference-engineering/`) · **Date:** 2026-11-25

> **No math doc for this entry, deliberately.** It adds two config dataclasses and a decision record. There is no
> formula to derive and no hand-computed number to verify. The first derivation of the inference work is
> [047](047-the-kv-budget-and-the-decode-roofline.md).

## TL;DR

- Entries 001-045 built, trained and profiled a model. Nothing yet asked **how fast and how cheaply it can *serve*
  that model to many people at once.** That is *inference engineering*, and this entry opens it.
- The plan is a new spec, [`.kiro/specs/inference-engineering/`](../../.kiro/specs/inference-engineering/)
  (14 requirements, a design, 24 tasks), following the 16-week study plan in
  [`inference_engineering/SYLLABUS.md`](../../inference_engineering/SYLLABUS.md). It lives on a new branch,
  `inference-engineering`.
- **Branch decision:** the branch was cut from `main`, **not** from `cuda-h100` as the `branch-versions` skill's rule
  says ("branch from the latest version tip"). `cuda-h100` predates the math docs, `CLAUDE.md`, the project skills
  and the Manim removal, all of which this work uses. If the branch should stack on `cuda-h100` instead, one
  command does it (below).
- Shipped here: `EngineConfig` and `ServeConfig` in [`qwenmoe/config.py`](../../qwenmoe/config.py), an empty
  `qwenmoe/infer/` package, and a test ledger that records which later task wires each field. **Every field is inert.**
  No existing behavior changes.
- **626 tests pass, 2 skipped** (the suite was 531 passed and 2 skipped when the branch was cut). This entry accounts
  for 34 of the new tests; [047](047-the-kv-budget-and-the-decode-roofline.md) for the other 61.

## What "inference engineering" means here

Some terms, defined before use:

- **Inference** is running a trained model to produce output, as opposed to *training* it. No weights change.
- **Prefill** is the first stage of producing text: the model reads the whole prompt at once. **Decode** is the
  second: it produces one new token at a time, each depending on the last. Different bottlenecks live in each, and
  [047](047-the-kv-budget-and-the-decode-roofline.md) shows why.
- A **KV cache** stores each past token's attention keys and values so decode does not recompute them
  ([029](../moe-modernization/029-kv-cache.md)).
- **Serving** is running a model as a service many clients call at once. It adds queues, memory limits, and
  deadlines, and the interesting numbers become **latency** (how long one request waits) and **throughput**
  (how much work per second the machine finishes), which trade against each other.
- An **engine** is the program between the model and the clients: it decides which requests run together, where
  their caches live, and when to stop. [`generate()`](../../qwenmoe/model/generate.py) is not an engine; it serves one
  prompt at a time.

```mermaid
graph LR
    A["Phase 0<br/>measure what decode costs<br/>(entries 047...)"] --> B["Phase 1<br/>one stream, fast"]
    B --> C["Phase 2<br/>an engine:<br/>batching, paged KV cache,<br/>speculative decoding"]
    C --> D["Phase 3<br/>real engines,<br/>honest benchmarks"]
    D --> E["Phase 4<br/>many GPUs,<br/>MoE expert parallelism"]
    E --> F["Phase 5<br/>production: routers,<br/>overload, capacity"]
```

## What the code looked like before this entry (read, not assumed)

- `generate()` takes **one prompt string** and decodes `sequence[0]`; it has no batching.
- The KV cache is a per-request buffer grown with `torch.cat` ([`kv_cache.py`](../../qwenmoe/model/kv_cache.py)).
- `QwenMoEModel.forward` builds **one shared 1-D `positions`** for the whole batch
  ([`transformer.py:134`](../../qwenmoe/model/transformer.py#L134)), so a batch of prompts with different lengths
  cannot be run correctly yet. That is spec task 6.
- Padding tokens would be routed to experts like real tokens, which a dense model never has to worry about. That is
  spec task 7.

These are the reasons the spec's first tasks are measurement and the model hooks, not an engine.

## What changed

| | |
|---|---|
| [`EngineConfig`](../../qwenmoe/config.py) | 16 fields: block size and count for the paged cache (task 9), scheduler limits (10), chunked prefill (11), prefix caching (12), speculative decoding (14), quantization (16), the MoE gather path (17). Validation in `__post_init__`. `check_fits(model_config)` rejects a block pool that cannot hold one full-length sequence. |
| [`ServeConfig`](../../qwenmoe/config.py) | host, port, timeouts, drain grace, `Retry-After` (task 18). |
| `qwenmoe/infer/` | empty package for now. |
| `tests/test_infer_config.py` | 34 tests: defaults, every invalid value, and a **wiring ledger**. |

**The ledger.** [`test_train_script.py`](../../tests/test_train_script.py) fails if a `TrainConfig` field has no CLI
flag, because journal 041 found 12 of 24 had none and `--precision bf16` was silently ignored. The engine's scripts
do not exist yet, so the same test cannot run. Instead each field is listed in `tests/test_infer_config.py` with the
task that will give it a flag, and the test fails if the dataclass and the list disagree. Adding a field forces the
author to say where it will be wired, and the task that wires it deletes its rows and adds a real reachability test.

Every default is the *off* or most conservative value, so `EngineConfig()` changes nothing about training or
`generate()`.

## Decisions and what was left out on purpose

- **Own engine, not a wrapper.** Nothing here wraps vLLM or SGLang. They are the *comparison* (spec tasks 19-22),
  run on a rented GPU against the same workload file.
- **Not apples-to-apples, and the spec says so.** vLLM and SGLang cannot load `qwenmoe` checkpoints, so that
  comparison uses an open MoE model instead. Every comparison table will list the differences first.
- **Out of scope:** a checkpoint exporter into another engine's format, swapping KV blocks to CPU, and a fused
  paged-attention kernel. The paged cache will gather blocks into contiguous tensors, which the spec expects to
  be slower than a fused kernel; the write-up must not let "paging is slow" be read from "this gather is slow".
- **No new dependencies.** The HTTP server (task 18) uses the standard library.

To restack the branch on `cuda-h100` instead of `main`:
`git rebase --onto cuda-h100 main inference-engineering`.

## Tests

**626 passed, 2 skipped.** The count on `main` at branch time was 531 passed, 2 skipped (533 collected; `CLAUDE.md`
still says "~543", which is stale). 34 of the 95 new passing tests are this entry's
(`tests/test_infer_config.py`).

## Questions that might come to mind

**Why a whole new spec instead of adding to `moe-modernization`?** That spec's invariant is "every task changes the
model or its training and is a measurable axis." Inference work adds a *package* around the model and mostly
leaves the model alone, so it has different invariants (an oracle test against `generate()`, not a loss
comparison).

**Why put `EngineConfig` in `config.py`, when the other new code is in `qwenmoe/infer/`?** The repo's rule is that
`config.py` is the single source of truth for every knob, with no YAML layer. The dataclasses follow it.

**Why not start with the engine?** Because the engine's design depends on numbers nobody had yet (how much a decode
step *must* cost, how many sequences fit) and on two model changes (per-row positions, padding-safe routing). Those
are tasks 2, 6 and 7.

**This doc cites no paper.** It introduces no formula. The concepts it names (KV cache, prefill/decode, the roofline)
are introduced with their papers in 047 and in the entries that implement them.
