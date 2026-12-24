# 049 — Where the decode step goes: 60 syncs, 2,339 operators and a roofline that was never the limit

**Type:** experiment (task 5, laptop half, of `.kiro/specs/inference-engineering/`; follow-up to [048](048-the-benchmark-harness-and-the-baseline.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/049-where-the-decode-step-goes.md`](../../docs/math/inference-engineering/049-where-the-decode-step-goes.md) — every
> count and estimate worked out, with the line-by-line budget. Reproduced by
> [`verify_049_where_the_decode_step_goes.py`](../../docs/math/inference-engineering/verify_049_where_the_decode_step_goes.py).
>
> **Scope:** only the laptop half of task 5 was done. The `[GPU]` half (CUDA, `torch.compile`, CUDA graphs, launch
> overhead on a GPU) needs a rented GPU session and is **not attempted**. No library code changed; the new tool is
> [`scripts/profile_decode.py`](../../scripts/profile_decode.py).

## TL;DR

- Journal 048 left a gap: cached decode measured ~25 ms per token, 4-11× above journal 047's memory floor. This entry
  asks where the time goes. **Measured here (MPS, fp32, 300M checkpoint, one sequence): a normal step is 29.7 ms at p50**
  (33.7 tokens/s; the machine is in its slower state, see journal 048's drift note).
- **The host is the pace-setter.** The host returns from issuing the step after 29.1 ms; the device is done 0.6 ms
  later. The bytes the step must move (2.35 ms) are not what it waits for.
- **The model makes 60 host-device syncs per step, 6 per MoE layer:** two `torch.bincount` calls (2 each), one explicit
  `.item()` and one `torch.nonzero`. Counted by profiling each operator alone, then a real layer (6), then the whole step (60).
- **A sync costs about 0.19 ms** on this device (a trivial operator followed by a wait: 190.3 µs; a wait with nothing
  queued: 0.17 µs). So 60 syncs is **~11.4 ms ≈ 38% of the step** (estimate: count × latency; the profiler's own figure
  for those calls is 11.9 ms).
- **~2,339 leaf operators per step** (4,212 events incl. wrappers) at ~2.5 µs to issue ≈ **5.9 ms ≈ 20%** (estimate).
  The remaining ~12.4 ms (42%) is not separated here.
- **Re-stacking the active experts' weights on every call** (`torch.stack`, in `dispatch_batched`) moves 566 MB more per
  step than the floor: memory time 2.35 → **5.01 ms**. Real, but 17% of the step, not the main cost.
- **If the syncs alone could be removed with nothing else changing,** the step would be 18.3 ms, **1.62×** faster. An
  upper bound, not a prediction.
- **No numbers on a GPU,** and the profiler on MPS shows the host side only.

## The question

Journal 047 computed what the step *must* cost (a memory floor), journal 048 measured what it *does* cost, and they
differ by 4-12×. A fix aimed at the wrong thing (a faster kernel, a smaller cache) would do nothing if the time is not
in kernels. So before building an engine: where does one decode step go?

## Terms

- **Host / device:** the Python process on the CPU, and the GPU (here Apple's, via MPS) that does the tensor work.
- **Launch (issue / enqueue):** the host telling the device to run one operator. It returns immediately; the device runs
  it later. Costs a few microseconds of host time per operator regardless of its size.
- **Sync:** any point where the host needs a value *back* from the device (`.item()`, `.tolist()`, a data-dependent
  shape) and must wait for everything queued before it. A sync stalls the pipeline.
- **Host-bound:** the step's pace is set by the host (issuing and waiting), not by the device's arithmetic or memory.
- **Operator ("op"):** one PyTorch primitive (`aten::mm`, `aten::cat`, ...). A *leaf* op has no sub-ops inside it; a
  wrapper such as `aten::linear` calls leaf ops.
- **Hook:** PyTorch's way of running code before and after a module's forward. Used here to time modules.

```mermaid
sequenceDiagram
    participant H as host (Python)
    participant D as device (GPU)
    H->>D: issue op, op, op ... (microseconds each)
    H->>D: .item() — I need a number
    D-->>H: (device drains its queue, ~0.19 ms round trip)
    H->>D: issue op, op, op ...
    H->>D: nonzero — I need a shape
    D-->>H: (another round trip)
```

## What was measured, and how

`scripts/profile_decode.py` runs the loop `generate(use_kv_cache=True)` runs: prefill a 64-token prompt, then feed one
token at a time. MPS, torch 2.13.0, fp32, `runs/fineweb_300m/checkpoints/latest.pt`, 32 steps × 5 repeats with the first 2
steps of each repeat dropped. Raw output: `runs/infer_profile/mps_p64.json` (git-ignored; its numbers are embedded as
labelled inputs in the verify script, which re-checks them when the file exists). Three measurements, each with a stated
limit:

1. **Module times, with a wait around each** (hooks). Informative only for large items: every hooked call carries a ~0.19 ms
   floor, so 103 wrapped calls inflate the step from 30.5 to 51.2 ms (predicted by the floor: 19.6 of the measured 20.8 ms,
   94%). A module reading ~0.17-0.21 ms per call (embedding, LM head, final norm, the per-layer norms, the router) is
   **at the floor and not resolved**.
2. **Operator counts from `torch.profiler`.** The counts are used; the *times* are not, because the profiler makes a step
   take 154 ms (5.2×). Also: this torch build's profiler has no MPS activity type (only CPU, CUDA, HPU, MTIA, XPU), so
   device-side kernel time is unavailable.
3. **Per-operation host cost** of a trivial op: 2.54 µs to issue, 190.3 µs to issue-and-wait. Multiplying by counts
   gives the estimates. These are **estimates**, and the journal says so each time.

## Findings

### 1. The step is host-bound, not bandwidth-bound

| Timing | p50 |
|---|---|
| step, ending with a wait for the device | 29.71 ms |
| until `forward` + argmax returned (no wait) | 29.13 ms (98.0%) |
| memory floor, top-2 experts, batch 1 | 2.35 ms |
| memory floor with the re-stacking traffic | 5.01 ms |

The measured step is 12.6× the plain floor and 5.9× the floor-plus-restacking. Bandwidth is not the limit at batch 1;
confirming the inference journal 048 drew from the 4-11× gap.

### 2. Where the 60 syncs come from

`dispatch_batched` needs a Python integer (`group_size`) and a list (active expert ids) to build its index tensors, and
the layer counts expert use for logging. Per layer: `torch.bincount` ×2 → 4 syncs (it reads its input's min and max
internally), `.item()` ×1, `torch.nonzero` ×1 = **6**; ×10 layers = **60**, equal to the whole-step profile. The
attribution was checked on a real `MoELayer` forward (6 syncs), not just on the pieces.

### 3. The budget (estimates; lines need not be additive)

| Line | ms | Share |
|---|---|---|
| step | 29.71 | 100% |
| 60 syncs × 0.190 ms | 11.42 | 38.4% |
| 2,339 leaf ops × 2.54 µs | 5.93 | 20.0% |
| everything else (device time beyond the floor, Python, dearer ops, the re-stacking copies) | 12.36 | 41.6% |

Why only an estimate: a sync's 0.19 ms is a *floor* (a wait that also waits for real work contains that work), the
2.54 µs is for a trivial operator, and nothing here times the device. What the table does support: the sync stall is the
single largest *identified* cost, and ~42% of the step is unaccounted for.

### 4. What the hooked breakdown can and cannot say

Hooked (so, inflated), the MoE layer is 75% of the 51 ms, `dispatch_batched` alone 47% (2.39 ms per layer), attention
10% (0.50 ms per layer). The dense parts are all at the measurement floor. Reading: **the routed-expert dispatch, not
attention or the LM head, is where the time lives**, consistent with journal 044's finding that the MoE scatter/gather,
not the matmuls, dominated H100 training time. The hooked shares are shares of a 51 ms step, not the real 30 ms one.

## What went wrong along the way

1. **My first sync count was wrong by a factor of two.** The profiler reported 120 "syncs" per step; I had counted both
   `aten::item` and the `aten::_local_scalar_dense` it calls. The real number is 60. The script was fixed (counts only
   `_local_scalar_dense`) and re-run.
2. **My first read of the hooked table would have been wrong.** Embedding, LM head and final norm each showed ~0.2 ms. I
   first took that as their cost; it equals the cost of one wait. They are unresolved, not cheap.
3. **A fourth number typed from memory** (the verify script's expected 5.00 ms, arithmetic 5.006 → 5.01 ms; caught by the
   assertion). A memory file now records the rule.
4. **Three runs of the profile were made** (two while building the tool). Operator counts were identical in all three
   (4,212 / 2,339 / 60); the unhooked p50 step was 29.76, 29.30 and 29.71 ms. The final run's numbers are the ones quoted.

## What this changes

- New `scripts/profile_decode.py`; nothing in `qwenmoe/` is modified (the script wraps `dispatch_batched` and
  `_stack_expert_weights` for timing, restoring them in a `finally`).
- **Direction for later tasks:** a sync-free MoE path at small batch is the first thing worth trying; task 17 (MoE gather
  path) owns it, and it must keep greedy output identical to `generate()`. Batching (task 8) shrinks the per-token share
  of the syncs. Neither is a promise: the 1.62× bound assumes the sync removal costs nothing.
- Journal 048's baseline stays the comparison point; **re-measure it in the session** of any comparison.

## Limits

MPS only (the `[GPU]` half of task 5 is open); one checkpoint, one prompt length (64), one context window of 65-96 tokens,
batch 1. The estimates in finding 3 are estimates. The device-side time is not measured at all. "Everything else"
(42%) is not explained. CPU was not profiled.

## Tests

**687 passed, 2 skipped**, unchanged from journal 048 (this entry adds a tool and a verify script, no library code, so no
new tests; the verify script's assertions are the checks, and `run_all_verify.py` runs it).

## Questions that might come to mind

**Is this specific to Apple's GPU?** The *mechanism* (a data-dependent value forces a wait) is general; the 0.19 ms price
and the 2.5 µs issue cost are measured on MPS. On CUDA the numbers differ and are the GPU session's job to measure.

**Why not just remove the `.item()`?** There are six syncs per layer and only one is an explicit `.item()`; four come from
`bincount` and one from `nonzero`. A sync-free dispatch means different index-building code, which must give the same
outputs. That is task 17's work, not a one-line edit.

**Why is the re-stacking traffic not the main problem?** Because it moves 566 MB, i.e. 2.65 ms at the measured bandwidth.
Real, and removable by indexing the weights instead of copying them, but it is a sixth of the step.

**Does batching fix this?** It spreads the fixed sync and launch costs over more tokens, so per-token cost falls, but the
sync count per step stays 60 and a larger batch can touch more experts. Measured in tasks 8 and 17.

**Could `torch.compile` or CUDA graphs help?** Graphs target launch overhead but cannot capture data-dependent syncs.
That is the `[GPU]` half of this task, not attempted.

## Sources

- Roofline framing as in [047](047-the-kv-budget-and-the-decode-roofline.md) (Williams, Waterman, Patterson, CACM 2009).
- Journal [044](../moe-modernization/044-forty-five-minutes-on-a-real-h100.md): the H100 *training* profile that found scatter/gather dominating.
- No external source supports a number in this entry; the measurements are this machine's, and the profiler's MPS
  limitation was checked directly (`ProfilerActivity` has no MPS member in torch 2.13.0).
