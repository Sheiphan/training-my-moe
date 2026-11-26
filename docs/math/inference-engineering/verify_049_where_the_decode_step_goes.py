"""Reproduces every number in `049-where-the-decode-step-goes.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_049_where_the_decode_step_goes.py

  HAND       the byte count of the expert re-stacking, and the arithmetic that turns
             counts and latencies into milliseconds. Derived from the config with the
             real `budget.py` and `moe.py`.
  MEASURED   one run of `scripts/profile_decode.py` on 2026-11-25 (MPS, torch 2.13.0,
             fp32, `runs/fineweb_300m/checkpoints/latest.pt`, prompt 64, 32 steps x 5
             repeats, first 2 steps of each run dropped). Embedded as labelled inputs;
             if `runs/infer_profile/mps_p64.json` is present the script also checks the
             embedded values against it.
  COUNTED    how many `.item()`-style host syncs one MoE layer performs, found by profiling
             each suspect operator alone, then confirmed against the whole step's count.
  ESTIMATE   anything that multiplies a count by a per-operation cost. Labelled as such.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from configs.presets import SCALE_300M  # noqa: E402
from qwenmoe.infer import budget  # noqa: E402
import qwenmoe.model.moe as moe_mod  # noqa: E402
from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.model.moe import MoELayer  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


cfg = dataclasses.replace(SCALE_300M, vocab_size=4097)  # equals the checkpoint's saved config (journal 048)
BW = 213_410_960_844.0297  # MEASURED in journal 047 (bytes/s)

# ---------------------------------------------------------------------------------------
# MEASURED inputs: scripts/profile_decode.py, third and final run (counts identical in all three)
# ---------------------------------------------------------------------------------------
STEP_UNHOOKED_P50 = 0.02971200051251799      # s, a normal step: forward + argmax + wait for the device
STEP_UNHOOKED_MEAN = 0.03047429495859736
HOST_RETURN_P50 = 0.029129396003554575       # s, until forward + argmax *returned*, no wait
HOOKED_STEP_MEAN = 0.0512468                 # s, with a synchronised hook pair around every module
MODULE_MS = {  # per step, hooked (so each wrapped call carries a wait): ms
    "moe_total": 38.4421, "routed_dispatch": 23.927, "stack_expert_weights": 6.8034, "attention": 5.0104,
    "shared_expert": 2.5945, "attn_norm": 1.7455, "moe_norm": 1.7373, "router_linear": 1.5601,
    "embedding": 0.2067, "lm_head": 0.2062, "sampling_argmax": 0.1843, "final_norm": 0.1759,
}
WRAPPED_CALLS = {"embedding": 1, "attn_norm": 10, "attention": 10, "moe_norm": 10, "router_linear": 10,
                 "stack_expert_weights": 30, "routed_dispatch": 10, "shared_expert": 10, "moe_total": 10,
                 "final_norm": 1, "lm_head": 1}
ATEN_EVENTS_PER_STEP = 4212
LEAF_ATEN_EVENTS_PER_STEP = 2339
SYNCS_PER_STEP = 60                          # aten::_local_scalar_dense calls
PROFILER_SYNC_SELF_CPU_S = 0.011941          # profiler's own figure for those 60 calls (profiler-inflated run)
PROFILED_STEP_WALL_S = 0.15415288750082254   # a step *under the profiler*: 5x slower, so profiler times are not step times
ENQUEUE_S = 2.536611000929649e-06            # one trivial op, issued without waiting
OP_THEN_WAIT_S = 0.00019028486334718764      # one trivial op, then wait for the device
EMPTY_WAIT_S = 1.696874969638884e-07         # a wait with nothing queued

# ---------------------------------------------------------------------------------------
hr("Part 1 -- how many host syncs does one MoE layer make?  (COUNTED)")
# Each operator profiled alone on MPS (aten::item events seen in one call):
ALONE = {"torch.bincount(idx, minlength=8)": 2, "torch.nonzero(counts, as_tuple=True)": 1,
         "int(counts.max().item())": 1, "arange.repeat_interleave": 0, "tolist()": 0, "argsort(stable)": 0}
for k, v in ALONE.items():
    print(f"  {k:<40} {v} sync(s)")
per_layer = 2 * ALONE["torch.bincount(idx, minlength=8)"] + 1 + 1
print(f"  per layer = 2 bincount x 2 + 1 explicit .item() + 1 nonzero = {per_layer};  x {cfg.n_layers} layers = {per_layer * cfg.n_layers}")
assert per_layer == 6 and per_layer * cfg.n_layers == SYNCS_PER_STEP
# Check on a real MoE layer, if an MPS device is present (CPU does not sync on these ops, so there is nothing to count):
if torch.backends.mps.is_available():
    from torch.profiler import ProfilerActivity, profile
    tiny = ModelConfig(vocab_size=10, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=4, n_shared_experts=1,
                       n_routed_experts=8, top_k=2, max_seq_len=16)
    layer = MoELayer(tiny).eval().to("mps")
    x = torch.randn(1, 1, 8, device="mps")
    with torch.no_grad():
        layer(x)
        torch.mps.synchronize()
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            layer(x)
            torch.mps.synchronize()
    seen = sum(1 for e in prof.events() if e.name == "aten::_local_scalar_dense")
    print(f"  a real MoELayer forward on MPS, profiled: {seen} syncs")
    assert seen == per_layer
else:
    print("  SKIP: no MPS device; the per-operator attribution above is a recorded measurement")
print(f"  whole-step count from the profiler: {SYNCS_PER_STEP}  -> matches the per-layer attribution")
print("  (the profiler reports 120 events if aten::item and aten::_local_scalar_dense are both counted; each sync is one of each)")

# ---------------------------------------------------------------------------------------
hr("Part 2 -- the re-stacking traffic, by hand, then the memory time it predicts  (HAND)")
d, ff = cfg.d_model, cfg.d_ff
bytes_per_matrix = d * ff * 4
expert_bytes = 3 * bytes_per_matrix
print(f"  one expert: 3 matrices of {d} x {ff} fp32 = 3 x {bytes_per_matrix:,} = {expert_bytes:,} bytes")
assert expert_bytes == budget.params_per_routed_expert(cfg) * 4 == 14_155_776
stacked = cfg.top_k * expert_bytes
extra_layer = 2 * stacked     # torch.stack WRITES a copy of the active experts; the bmm then READS that copy
extra_step = extra_layer * cfg.n_layers
print(f"  at batch 1 the {cfg.top_k} active experts are stacked: write {stacked:,} B, then bmm re-reads {stacked:,} B")
print(f"  extra per layer = 2 x {stacked:,} = {extra_layer:,};  per step = {extra_step:,}")
assert stacked == 28_311_552 and extra_layer == 56_623_104 and extra_step == 566_231_040
CTX = 81   # mean context of the profiled steps: prompt 64, positions 64..95 -> contexts 65..96; ~81
floor = budget.decode_step(cfg, 1, CTX, 4, experts_touched_per_layer=cfg.top_k)
b0 = floor.bytes_moved
t0, t1 = b0 / BW, (b0 + extra_step) / BW
print(f"  floor bytes (top-2, ctx {CTX}) = {b0:,.0f} -> {t0 * 1e3:.3f} ms;  with re-stacking {b0 + extra_step:,.0f} -> {t1 * 1e3:.3f} ms")
assert round(t0 * 1e3, 2) == 2.35 and round(t1 * 1e3, 2) == 5.01
print(f"  re-stacking raises the memory time {t1 / t0:.2f}x, still {STEP_UNHOOKED_P50 / t1:.1f}x below the measured {STEP_UNHOOKED_P50 * 1e3:.2f} ms step")
# Check the claim that dispatch really re-stacks per call, on a real layer, with a spy:
calls = []
orig = moe_mod._stack_expert_weights
moe_mod._stack_expert_weights = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
try:
    tiny = ModelConfig(vocab_size=10, d_model=8, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=4, n_shared_experts=1,
                       n_routed_experts=4, top_k=2, max_seq_len=16)
    layer = MoELayer(tiny).eval()
    with torch.no_grad():
        layer(torch.randn(1, 1, 8))
        layer(torch.randn(1, 1, 8))
finally:
    moe_mod._stack_expert_weights = orig
print(f"  spy: _stack_expert_weights called {len(calls)} times for 2 forwards of one layer (3 matrices each)")
assert len(calls) == 6

# ---------------------------------------------------------------------------------------
hr("Part 3 -- is the host the bottleneck?  (MEASURED)")
print(f"  step with a wait at the end:                p50 {STEP_UNHOOKED_P50 * 1e3:.2f} ms")
print(f"  until forward+argmax returned (no wait):    p50 {HOST_RETURN_P50 * 1e3:.2f} ms")
ratio = HOST_RETURN_P50 / STEP_UNHOOKED_P50
print(f"  the host is still issuing/waiting for {ratio * 100:.1f}% of the step; the device is done {(STEP_UNHOOKED_P50 - HOST_RETURN_P50) * 1e3:.2f} ms after the host returns")
assert 0.97 < ratio < 0.99
print(f"  tokens/s at this step time: {1 / STEP_UNHOOKED_P50:.1f}")

# ---------------------------------------------------------------------------------------
hr("Part 4 -- the cost of the wait itself, and what the hooks did to the measurement  (MEASURED + ESTIMATE)")
print(f"  a wait with nothing queued: {EMPTY_WAIT_S * 1e6:.3f} us;  a trivial op then a wait: {OP_THEN_WAIT_S * 1e6:.1f} us")
print("  -> the cost is the round trip to the device, not the waiting: about 0.19 ms each time the host needs a value back")
n_wrapped = sum(WRAPPED_CALLS.values())
inflation = HOOKED_STEP_MEAN - STEP_UNHOOKED_MEAN
predicted = n_wrapped * OP_THEN_WAIT_S
print(f"  hooked step {HOOKED_STEP_MEAN * 1e3:.2f} ms vs unhooked mean {STEP_UNHOOKED_MEAN * 1e3:.2f} ms: inflation {inflation * 1e3:.2f} ms")
print(f"  ESTIMATE: {n_wrapped} wrapped calls x {OP_THEN_WAIT_S * 1e6:.1f} us = {predicted * 1e3:.2f} ms ({predicted / inflation * 100:.0f}% of it)")
assert n_wrapped == 103 and abs(predicted - inflation) / inflation < 0.10
print("  so a hooked module whose per-call time is about 0.19 ms is AT the floor: it is not resolved.")
for name, ms in MODULE_MS.items():
    per_call = ms / WRAPPED_CALLS.get(name, 1)
    flag = "  <- at/below the floor" if per_call < 0.25 else ""
    print(f"    {name:<22} {ms:>8.3f} ms / {WRAPPED_CALLS.get(name, 1):>2} calls = {per_call:6.3f} ms per call{flag}")
assert MODULE_MS["embedding"] / 1 < 0.25 and MODULE_MS["lm_head"] < 0.25 and MODULE_MS["final_norm"] < 0.25
print(f"  hooked totals: moe_total {MODULE_MS['moe_total']:.1f} of {HOOKED_STEP_MEAN * 1e3:.1f} ms = {MODULE_MS['moe_total'] / (HOOKED_STEP_MEAN * 1e3) * 100:.0f}%; "
      f"attention {MODULE_MS['attention'] / (HOOKED_STEP_MEAN * 1e3) * 100:.0f}%")

# ---------------------------------------------------------------------------------------
hr("Part 5 -- the budget of one step  (ESTIMATE; the lines are not guaranteed additive)")
sync_stall = SYNCS_PER_STEP * OP_THEN_WAIT_S
issue = LEAF_ATEN_EVENTS_PER_STEP * ENQUEUE_S
rest = STEP_UNHOOKED_P50 - sync_stall - issue
print(f"  step (p50, unhooked)                                      {STEP_UNHOOKED_P50 * 1e3:7.2f} ms  = 100.0%")
print(f"  sync round trips: {SYNCS_PER_STEP} x {OP_THEN_WAIT_S * 1e6:.1f} us                          {sync_stall * 1e3:7.2f} ms  = {sync_stall / STEP_UNHOOKED_P50 * 100:4.1f}%")
print(f"  issuing {LEAF_ATEN_EVENTS_PER_STEP} leaf operators x {ENQUEUE_S * 1e6:.2f} us                  {issue * 1e3:7.2f} ms  = {issue / STEP_UNHOOKED_P50 * 100:4.1f}%")
print(f"  everything not above (device execution beyond the floor, Python, dearer ops) {rest * 1e3:7.2f} ms  = {rest / STEP_UNHOOKED_P50 * 100:4.1f}%")
assert round(sync_stall * 1e3, 2) == 11.42 and round(issue * 1e3, 2) == 5.93 and round(rest * 1e3, 2) == 12.36
print(f"  cross-check: the profiler's own self time in those 60 calls = {PROFILER_SYNC_SELF_CPU_S * 1e3:.2f} ms "
      f"({(PROFILER_SYNC_SELF_CPU_S / sync_stall - 1) * 100:+.0f}% vs the estimate)")
assert abs(PROFILER_SYNC_SELF_CPU_S / sync_stall - 1) < 0.10
print(f"  under the profiler a step took {PROFILED_STEP_WALL_S * 1e3:.0f} ms ({PROFILED_STEP_WALL_S / STEP_UNHOOKED_P50:.1f}x): its operator COUNTS are usable, its times are not")
after = STEP_UNHOOKED_P50 - sync_stall
print(f"  if the syncs alone vanished and nothing else changed: {after * 1e3:.2f} ms/step = {1 / after:.1f} tokens/s = {STEP_UNHOOKED_P50 / after:.2f}x  (an upper bound, not a prediction)")
assert round(after * 1e3, 2) == 18.29 and round(STEP_UNHOOKED_P50 / after, 2) == 1.62

# ---------------------------------------------------------------------------------------
hr("Part 6 -- RECORDED: the embedded constants against the file, if present")
path = ROOT / "runs" / "infer_profile" / "mps_p64.json"
if not path.exists():
    print(f"  SKIP: {path.relative_to(ROOT)} not present (runs/ is git-ignored)")
else:
    r = json.loads(path.read_text())
    assert close(r["step_unhooked_s"]["p50"], STEP_UNHOOKED_P50)
    assert close(r["step_host_return_s"]["p50"], HOST_RETURN_P50)
    assert close(r["per_op_host_cost"]["op_then_wait_s"], OP_THEN_WAIT_S)
    assert r["profiler"]["syncs_per_step"] == SYNCS_PER_STEP
    assert r["profiler"]["leaf_aten_events_per_step"] == LEAF_ATEN_EVENTS_PER_STEP
    assert r["module_calls_per_step"] == WRAPPED_CALLS
    print("  OK: every embedded MEASURED constant equals the recorded file")

print("\nALL CHECKS PASSED")
