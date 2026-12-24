"""Reproduces every number in `070-dense-vs-moe-serving.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_070_dense_vs_moe.py

  HAND      the bytes a decode step must read for a dense model (every weight) and for a mixture of experts (the shared part plus the
            experts a batch touches), and the time that takes at this laptop's measured copy bandwidth: a floor, not a prediction.
  COMPUTED  the parameter counts of Qwen3-1.7B (built from its published shape: 1,720,574,976, as journal 052 asserts against the Hub) and
            of Granite-3.0-1B-A400M (its committed `config.json`), through the real `budget` and `moe_stats` functions.
  MEASURED  pinned inputs: the static-batch decode step of both models on this laptop (MPS, float32, `scripts/bench_batch.py`, median of
            3, 32 new tokens, 64-token equal-length prompts), and journal 069's touched-expert means. Where the run JSON exists the pins
            are re-read and compared, otherwise that check prints SKIP.
Nothing here predicts a step time; the floors are lower bounds and the measured / floor columns say how far each model is from its own.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from qwenmoe.infer import moe_stats  # noqa: E402
from qwenmoe.infer.hf_import import config_from_hf  # noqa: E402

RUNS = ROOT / "runs" / "infer_bench" / "real_moe"
BW = 213_410_960_844.0297                                  # MEASURED copy bandwidth of this laptop (runs/hardware/mps_float32.json)


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def close(a, b, tol=1e-6, what=""):
    ok = abs(a - b) <= tol * max(1.0, abs(b))
    print(f"  {'ok ' if ok else 'BAD'} {what}: {a:.6g}  (expected {b:.6g})")
    assert ok, what


def check(cond: bool, what: str) -> None:
    print(f"  {'ok ' if cond else 'BAD'} {what}")
    assert cond, what


# ---- MEASURED pins -------------------------------------------------------------------------------------------------------------------
BATCHES = (1, 2, 4, 8, 16)
STEP_MS = {                                                # decode step = (t_32 - t_1) / 31, equal-length prompts, median of 3
    "qwen3": {1: 47.876, 2: 52.099, 4: 64.839, 8: 91.493, 16: 89.518},
    "granite": {1: 80.308, 2: 94.769, 4: 142.956, 8: 181.633, 16: 215.058},
}
PREFILL_MS = {"qwen3": {1: 170.47, 16: 1327.65}, "granite": {1: 318.48, 16: 1436.71}}   # prefill plus the first token, 64-token prompts
TOK_S = {"qwen3": {1: 19.258, 2: 34.482, 4: 53.690, 8: 72.797, 16: 128.062}, "granite": {1: 11.392, 2: 19.151, 4: 26.001, 8: 39.922, 16: 62.953}}
TOUCHED = {1: 8.0, 2: 13.164, 4: 20.088, 8: 25.422, 16: 29.159}       # journal 069: experts touched per layer, decode of generated text

# =====================================================================================================================
hr("Part 1: bytes a step must read (HAND, then COMPUTED)")
# Qwen3-1.7B: 28 layers, d = 2048, 16 query heads and 8 key/value heads of width 128, d_ff = 6144, vocab 151,936, tied embedding.
L, d, hq, hkv, hd, ff, V = 28, 2048, 16, 8, 128, 6144, 151_936
attn = d * hq * hd + 2 * d * hkv * hd + hq * hd * d
ffn = 3 * d * ff
per_layer = attn + ffn + 2 * hd + 2 * d                    # + per-head q/k norm gains + two RMSNorm gains
dense = V * d + L * per_layer + d                          # tied table (also the head) + layers + final norm
close(attn, 12_582_912, 1e-12, "attention per layer: 4,194,304 + 2,097,152 + 2,097,152 + 4,194,304")
close(ffn, 37_748_736, 1e-12, "dense FFN per layer: 3 * 2048 * 6144")
close(per_layer, 50_336_000, 1e-12, "one layer")
close(V * d, 311_164_928, 1e-12, "the tied embedding table")
close(dense, 1_720_574_976, 1e-12, "total parameters (journal 052 asserts the same against the Hub)")
dense_bytes = 4 * dense
close(dense_bytes, 6_882_299_904, 1e-12, "fp32 bytes a dense step reads: every weight (the tied table is the output head, so all of it)")

g = config_from_hf(json.loads((ROOT / "journey_of_a_model" / "figures" / "066" / "granite_3_0_1b_a400m.config.json").read_text()), max_seq_len=4096)
print("\n  B   Qwen3 MB   Granite MB   Granite / Qwen3   (Granite bytes from journal 069's touched-expert means)")
moe_bytes = {}
for B in BATCHES:
    moe_bytes[B] = moe_stats.bytes_vs_dense(TOUCHED[B], g, 4)["moe_bytes"]
    print(f"  {B:2d}  {dense_bytes / 1e6:8.1f}  {moe_bytes[B] / 1e6:9.1f}   {moe_bytes[B] / dense_bytes:7.3f}")
close(moe_bytes[1], 1_714_622_464, 1e-12, "B=1: Granite reads its 428,655,616 active parameters")
check(all(moe_bytes[B] < dense_bytes for B in BATCHES), "Granite reads fewer bytes than Qwen3-1.7B at every batch size measured here")
close(dense_bytes / moe_bytes[1], 4.0140, 1e-3, "at one token Qwen3 must read 4.01x the bytes of Granite")
close(dense_bytes / moe_bytes[16], 1.4018, 1e-3, "at 16 tokens 1.40x")

# =====================================================================================================================
hr("Part 2: the floor in milliseconds, and where each model stands (DERIVED from a MEASURED bandwidth)")
floor_dense = dense_bytes / BW * 1e3
floor_moe = {B: moe_bytes[B] / BW * 1e3 for B in BATCHES}
close(floor_dense, 32.2500, 1e-3, "Qwen3 floor at every batch size here: 6,882.3 MB / 213.4 GB/s = 32.25 ms")
print("\n   B   Qwen3: measured  floor  x      Granite: measured  floor  x       Granite step / Qwen3 step   tok/s Qwen3 / Granite")
for B in BATCHES:
    qd, qm = STEP_MS["qwen3"][B], STEP_MS["granite"][B]
    print(f"  {B:2d}   {qd:7.1f} ms  {floor_dense:5.1f}  {qd / floor_dense:4.2f}      {qm:8.1f} ms  {floor_moe[B]:5.1f}  {qm / floor_moe[B]:5.2f}       {qm / qd:5.2f}                       {TOK_S['qwen3'][B]:6.1f} / {TOK_S['granite'][B]:6.1f}")
    check(qd >= floor_dense and qm >= floor_moe[B], f"B={B}: neither model beats its byte floor")
close(STEP_MS["qwen3"][1] / floor_dense, 1.4846, 1e-3, "B=1: the dense step is x1.48 its floor")
close(STEP_MS["granite"][1] / floor_moe[1], 9.9948, 1e-3, "B=1: the MoE step is x10.0 its floor")
close(STEP_MS["granite"][1] / STEP_MS["qwen3"][1], 1.6773, 1e-3, "B=1: Granite's step takes 1.68x as long as Qwen3's")
close(STEP_MS["granite"][16] / STEP_MS["qwen3"][16], 2.4023, 1e-3, "B=16: 2.40x")
check(all(STEP_MS["granite"][B] > STEP_MS["qwen3"][B] for B in BATCHES), "the model that reads fewer bytes is slower at every batch size measured")
check(all(TOK_S["granite"][B] < TOK_S["qwen3"][B] for B in BATCHES), "and has lower throughput at every one")
print("\n  Prefill plus the first token (64-token prompts): compute-bound, where Granite's 4x fewer active weights should help:")
for B in (1, 16):
    print(f"    B={B:2d}: Qwen3 {PREFILL_MS['qwen3'][B]:7.1f} ms, Granite {PREFILL_MS['granite'][B]:7.1f} ms (x{PREFILL_MS['granite'][B] / PREFILL_MS['qwen3'][B]:.2f})")
check(PREFILL_MS["granite"][16] / PREFILL_MS["qwen3"][16] < PREFILL_MS["granite"][1] / PREFILL_MS["qwen3"][1], "the gap narrows as the prefill grows (x1.87 at one request, x1.08 at sixteen)")

# =====================================================================================================================
hr("Part 3: what journal 069's copy accounts for at B=1 (HAND on MEASURED pins)")
STACK_MS_B1, STEP_MS_B1_ENGINE = 21.102, 62.394            # journal 069: the copy, and the engine's unsynchronised decode step
gap = STEP_MS["granite"][1] - floor_moe[1]
close(gap, 72.27, 1e-3, "B=1 static-batch step minus its byte floor: 80.31 - 8.03 = 72.3 ms")
close(STACK_MS_B1 / gap, 0.292, 1e-2, "the stack copy (21.1 ms, measured by journal 069 in the engine) is 29% of that gap; the rest is unexplained")
check(STEP_MS["granite"][1] > STEP_MS_B1_ENGINE, "this harness's B=1 step (80.3 ms) is slower than the engine's (62.4 ms): different harness, and the two are not mixed in any ratio above")

# =====================================================================================================================
hr("Part 4: re-read of the run JSON (MEASURED)")
q, m = RUNS / "dense_vs_moe_qwen3_1p7b_mps_fp32.json", RUNS / "dense_vs_moe_granite_mps_fp32.json"
if q.exists() and m.exists():
    for name, path in (("qwen3", q), ("granite", m)):
        data = json.loads(path.read_text())
        check(data["dtype"] == "torch.float32" and data["new_tokens"] == 32 and data["reps"] == 3, f"{name}: float32, 32 new tokens, 3 repetitions")
        check(data["parity_with_generate"]["equal"], f"{name}: the batch equals generate() alone on four ragged rows")
        rows = {r["B"]: r for r in data["scenarios"]["equal"]}
        for B in BATCHES:
            close(round(rows[B]["step_s"] * 1e3, 3), STEP_MS[name][B], 1e-9, f"{name} B={B}: step pin equals the run")
else:
    print("  SKIP the re-read (runs/ is git-ignored and absent)")

print("\nAll checks passed.")
