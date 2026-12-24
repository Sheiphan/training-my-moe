"""Reproduces every number in `048-percentiles-queues-and-the-baseline.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_048_percentiles_queues_and_the_baseline.py

Four kinds of number appear and the script keeps them apart:

  HAND       arithmetic worked on paper in the doc (percentiles of [1..5], a
             five-request queue). Asserted against the real `bench.py`.
  SIMULATED  long fake-clock runs of the queue, compared with the closed-form
             mean wait (Pollaczek-Khinchine). Seeded, so reproducible.
  MEASURED   what `scripts/bench_infer.py` recorded on this machine on
             2026-11-25 (MPS, torch 2.13.0, fp32, `runs/fineweb_300m/
             checkpoints/latest.pt`, git 73aa246 plus the uncommitted task-3
             code). A script cannot re-measure them and still reproduce the
             doc, so they are labelled inputs. Everything *derived* from them
             (ratios, floors, utilisation) is recomputed here with the real
             `budget.py`.
  RECORDED   per-request files under `runs/infer_bench/` (git-ignored). When
             present, the script re-checks the queue arithmetic against every
             recorded request; when absent it prints SKIP and stays green.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from configs.presets import SCALE_300M  # noqa: E402
import dataclasses  # noqa: E402

from qwenmoe.infer import budget  # noqa: E402
from qwenmoe.infer.bench import (  # noqa: E402
    BackendResult, FakeClock, RequestRecord, percentile, percentile_is_resolved, run_workload, summarize,
)
from qwenmoe.infer.workload import Distribution, Workload  # noqa: E402


def hr(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ----------------------------------------------------------------------
# Part 1 -- one request's timeline, by hand
# ----------------------------------------------------------------------
hr("Part 1 -- TTFT, TPOT, ITL, queue wait, end-to-end, on one request")
# Arrived at 1.0 s. The server was busy and started at 4.0 s. Tokens came out at
# 4.5, 5.0, 5.5; the request finished at 5.5.
r = RequestRecord(0, False, arrival_s=1.0, start_s=4.0, finish_s=5.5,
                  token_times_s=[4.5, 5.0, 5.5], prompt_tokens=10, output_tokens=3)
print(f"  queue = start - arrival = 4.0 - 1.0 = {r.queue_s}")
print(f"  TTFT  = first token - arrival = 4.5 - 1.0 = {r.ttft_s}")
print(f"  TPOT  = (finish - first) / (n - 1) = (5.5 - 4.5) / 2 = {r.tpot_s}")
print(f"  ITL   = {r.itl_s}   e2e = 5.5 - 1.0 = {r.e2e_s}")
assert r.queue_s == 3.0 and r.ttft_s == 3.5 and r.tpot_s == 0.5 and r.itl_s == [0.5, 0.5] and r.e2e_s == 4.5
assert close(r.ttft_s, r.queue_s + 0.5)  # TTFT = wait in line + service time to first token
print("  OK: TTFT = queue wait + (first token - start) = 3.0 + 0.5")

# ----------------------------------------------------------------------
# Part 2 -- percentiles by hand
# ----------------------------------------------------------------------
hr("Part 2 -- percentile by linear interpolation, and when a percentile means anything")
v = [1, 2, 3, 4, 5]
# n = 5, so indices 0..4. h = (n-1) q/100.
#   p50: h = 4*0.50 = 2.00 -> v[2]                         = 3
#   p95: h = 4*0.95 = 3.80 -> v[3] + 0.8 (v[4]-v[3])       = 4 + 0.8 = 4.8
#   p99: h = 4*0.99 = 3.96 -> 4 + 0.96 (5-4)               = 4.96
for q, expect in [(0, 1.0), (50, 3.0), (95, 4.8), (99, 4.96), (100, 5.0)]:
    got = percentile(v, q)
    print(f"  p{q:<3} of [1..5] = {got}   (hand: {expect})")
    assert close(got, expect)
print("  p99 of 5 values (4.96) is 96% of the way from the 4th to the max: it is the max, nearly.")
for n, q, want in [(20, 95, True), (19, 95, False), (100, 99, True), (99, 99, False)]:
    got = percentile_is_resolved(n, q)
    print(f"  n={n:<3} p{q}: resolved = {got}   (needs 1/(1-q/100) = {1 / (1 - q / 100):.0f} samples)")
    assert got is want

# 99 requests with TTFT 0.1 s and one with 10 s
recs = [RequestRecord(i, False, i, i, i + 0.1, [i + 0.1], 8, 1) for i in range(99)]
recs.append(RequestRecord(99, False, 99, 99, 109.0, [109.0], 8, 1))
s = summarize(recs)
mean = (99 * 0.1 + 10.0) / 100
print(f"  99 x 0.1 s and 1 x 10 s: mean = (9.9 + 10)/100 = {mean:.3f} s, p50 = {s['ttft_s']['p50']:.3f} s, max = {s['ttft_s']['max']:.1f} s")
assert close(s["ttft_s"]["mean"], mean) and close(s["ttft_s"]["p50"], 0.1) and close(s["ttft_s"]["max"], 10.0)
print("  The mean (0.199 s) describes nobody: 99 users waited 0.1 s and one waited 10 s.")

# ----------------------------------------------------------------------
# Part 3 -- Poisson arrivals
# ----------------------------------------------------------------------
hr("Part 3 -- a Poisson arrival process, and how far a 100-request sample strays")
wl = Workload("poisson", Distribution.constant(8), Distribution.constant(4), n_requests=5000, rate_rps=4.0, seed=7)
gaps = [b.arrival_s - a.arrival_s for a, b in zip(wl.sample(), wl.sample()[1:])]
mean_gap = statistics.mean(gaps)
print(f"  rate 4/s -> mean gap should be 1/4 = 0.25 s; 5000 sampled gaps: {mean_gap:.4f} s")
# Exponential gaps have sd = mean = 0.25, so the mean of 5000 has standard error 0.25/sqrt(5000).
se = 0.25 / 5000**0.5
print(f"  standard error of that mean = 0.25/sqrt(5000) = {se:.4f}; deviation = {abs(mean_gap - 0.25) / se:.2f} se")
assert abs(mean_gap - 0.25) < 4 * se
# The realised rate of n arrivals is (n-1)/span; its relative sd is about 1/sqrt(n-1).
print(f"  relative sd of a realised rate over n = 105 arrivals: 1/sqrt(104) = {1 / 104**0.5:.3f}  (about 10%)")
assert abs(1 / 104**0.5 - 0.098) < 0.001

# ----------------------------------------------------------------------
# Part 4 -- the queue, by hand (Lindley's recursion)
# ----------------------------------------------------------------------
hr("Part 4 -- one server, arrivals fixed in advance: start_i = max(arrival_i, finish_{i-1})")
arrivals = [0.0, 1.0, 2.0, 3.0, 10.0]
service = 2.0
hand_start, free = [], 0.0
for a in arrivals:
    st = max(a, free)
    hand_start.append(st)
    free = st + service
hand_queue = [st - a for st, a in zip(hand_start, arrivals)]
print(f"  arrivals {arrivals}, service {service} s each")
print(f"  starts   {hand_start}")
print(f"  waits    {hand_queue}")
assert hand_start == [0.0, 2.0, 4.0, 6.0, 10.0] and hand_queue == [0.0, 1.0, 2.0, 3.0, 0.0]


class _Fixed:
    name, flags = "fixed", {}

    def run(self, spec, clock):
        t0 = clock.now()
        clock.advance(service)
        return BackendResult([t0 + service], spec.prompt_len, 1)


class _Scheduled(Workload):  # a workload whose arrivals are the hand list
    pass


wl = Workload("poisson", Distribution.constant(8), Distribution.constant(1), n_requests=5, rate_rps=1.0, seed=1)
orig = Workload.sample


def _sample_hand(self):
    return [dataclasses.replace(sp, arrival_s=a) for sp, a in zip(orig(self), arrivals)]


Workload.sample = _sample_hand  # type: ignore[method-assign]
try:
    recs = run_workload(wl, _Fixed(), FakeClock())
finally:
    Workload.sample = orig  # type: ignore[method-assign]
print(f"  driver:  starts {[x.start_s for x in recs]}  waits {[x.queue_s for x in recs]}")
assert [x.start_s for x in recs] == hand_start and [x.queue_s for x in recs] == hand_queue
print("  OK: the harness reproduces the hand recursion; request 5 arrives to an idle server and waits 0.")

# ----------------------------------------------------------------------
# Part 5 -- how long the line gets: Pollaczek-Khinchine
# ----------------------------------------------------------------------
hr("Part 5 -- mean wait of an M/G/1 queue, and why 100 requests do not reach it")
# For Poisson arrivals at rate lam and i.i.d. service times S, a single server's mean wait
# in the long run is  Wq = lam E[S^2] / (2 (1 - rho)),  rho = lam E[S]  (needs rho < 1).
print("  M/D/1 (service always S = 1 s):  Wq = lam / (2 (1 - rho)),  rho = lam")
for lam, hand in [(0.5, 0.5), (0.9, 4.5), (0.95, 9.5)]:
    pk = lam * 1.0 / (2 * (1 - lam))
    print(f"    lam={lam}: Wq = {lam}/(2*{1 - lam:.2f}) = {pk:.2f}")
    assert close(pk, hand, 1e-12)
print("  Waiting time rises as 1/(1 - rho): 0.5 -> 4.5 -> 9.5 s as load goes 50% -> 90% -> 95%.")


def simulate(lam: float, n: int, draw, seed: int, skip: int = 0) -> float:
    rng = random.Random(seed)
    t = free = 0.0
    total = 0.0
    for i in range(n):
        t += rng.expovariate(lam)
        start = max(t, free)
        if i >= skip:
            total += start - t
        free = start + draw(rng)
    return total / (n - skip)


md1 = simulate(0.5, 1_000_000, lambda r: 1.0, seed=1, skip=1000)
mm1 = simulate(0.5, 1_000_000, lambda r: r.expovariate(1.0), seed=2, skip=1000)
print(f"  simulated 1,000,000 requests, rho = 0.5:  M/D/1 = {md1:.4f} (formula 0.5000)   M/M/1 = {mm1:.4f} (formula 1.0000)")
# M/M/1: E[S] = 1, E[S^2] = 2, so Wq = 0.5*2 / (2*0.5) = 1.0
assert abs(md1 - 0.5) / 0.5 < 0.02 and abs(mm1 - 1.0) / 1.0 < 0.03
# The same queue observed for only 105 requests from an empty start (what a benchmark sees):
short = [simulate(0.9, 105, lambda r: 1.0, seed=k, skip=5) for k in range(2000)]
print(f"  rho = 0.9, M/D/1, steady state 4.5 s; mean over requests 6..105 from an empty start, 2000 repeats: "
      f"mean {statistics.mean(short):.2f} s, p5 {percentile(short, 5):.2f}, p95 {percentile(short, 95):.2f}")
assert statistics.mean(short) < 4.5   # the transient has not built the long-run queue yet
print("  A 100-request run sits below the long-run mean: the queue has not had time to fill. Spread is wide.")

# ----------------------------------------------------------------------
# Part 6 -- MEASURED: the baseline
# ----------------------------------------------------------------------
hr("Part 6 -- MEASURED baseline: generate() on the 300M checkpoint, MPS, fp32, one request at a time")
# `scripts/bench_infer.py`, closed loop, concurrency 1, 22 requests (2 warm-up, 20 measured), 48 output tokens,
# greedy. p50 of TTFT and TPOT, output tokens/s over the window, p50 end-to-end. Run order = list order.
MEASURED = {  # (prompt_len, kv_cache): (ttft_p50, tpot_p50, tok_per_s, e2e_p50)  seconds / tokens-per-second
    (16, False): (0.059441, 0.055299, 17.0353, 2.655453),
    (16, True): (0.054584, 0.024881, 39.1602, 1.222795),
    (64, False): (0.071110, 0.063966, 14.4350, 3.105858),
    (64, True): (0.060647, 0.025232, 38.2530, 1.250965),
    (128, False): (0.075254, 0.074004, 13.4272, 3.547860),
    (128, True): (0.076595, 0.025476, 37.2628, 1.277362),
    (192, False): (0.092800, 0.096092, 10.4485, 4.600569),
    (192, True): (0.084938, 0.025506, 37.3146, 1.285019),
}
OUT = 48
print("  prompt  cache   TTFT p50   TPOT p50   tok/s   e2e p50   check: TTFT + 47 TPOT vs e2e")
for (P, cache), (ttft, tpot, tps, e2e) in MEASURED.items():
    recon = ttft + (OUT - 1) * tpot
    print(f"  {P:>5}  {'on ' if cache else 'off'}   {ttft * 1e3:7.2f} ms {tpot * 1e3:7.2f} ms {tps:7.2f} {e2e:8.3f} s  {recon:.3f} s")
    # p50s do not add exactly, but the reconstruction must land within 5% of the measured p50 e2e
    assert abs(recon - e2e) / e2e < 0.05
cached_tpots = [m[1] for k, m in MEASURED.items() if k[1]]
print(f"  cached TPOT p50 across prompt lengths 16..192: {min(cached_tpots) * 1e3:.2f}-{max(cached_tpots) * 1e3:.2f} ms")
assert max(cached_tpots) / min(cached_tpots) < 1.03  # flat to within 3%
print("  uncached / cached TPOT ratio:",
      ", ".join(f"{P}: {MEASURED[(P, False)][1] / MEASURED[(P, True)][1]:.2f}x" for P in (16, 64, 128, 192)))
assert [round(MEASURED[(P, False)][1] / MEASURED[(P, True)][1], 2) for P in (16, 64, 128, 192)] == [2.22, 2.54, 2.90, 3.77]
slope = (MEASURED[(192, False)][1] - MEASURED[(16, False)][1]) / (192 - 16)
print(f"  uncached TPOT grows {slope * 1e3:.3f} ms per extra prompt token (from 16 to 192); cached: no growth to within 3%")

# ---- the floor, from journal 047's arithmetic, on this checkpoint's config --------------------------
cfg = dataclasses.replace(SCALE_300M, vocab_size=4097)   # checked equal to the checkpoint's saved config
BW, PEAK = 213_410_960_844.0297, 6_806_674_391_834.224  # MEASURED in 047
print("\n  the floor for one decode step at batch 1 (journal 047 arithmetic, fp32):")
for P in (16, 64, 128, 192):
    ctx = P + OUT // 2  # mean context over the 48 decoded tokens
    all_e = budget.decode_step(cfg, 1, ctx, 4)
    top_k = budget.decode_step(cfg, 1, ctx, 4, experts_touched_per_layer=cfg.top_k)
    f_all, f_top = all_e.lower_bound_s(BW, PEAK), top_k.lower_bound_s(BW, PEAK)
    tpot = MEASURED[(P, True)][1]
    print(f"    prompt {P:>3} (mean ctx {ctx:>3}): all 8 experts read {f_all * 1e3:.3f} ms | only top-{cfg.top_k} read "
          f"{f_top * 1e3:.3f} ms | measured cached TPOT {tpot * 1e3:.2f} ms = {tpot / f_all:.1f}x / {tpot / f_top:.1f}x the floor")
    assert f_top < f_all and tpot > f_all
ctx64 = 64 + 24
f_all64 = budget.decode_step(cfg, 1, ctx64, 4).lower_bound_s(BW, PEAK)
f_top64 = budget.decode_step(cfg, 1, ctx64, 4, experts_touched_per_layer=cfg.top_k).lower_bound_s(BW, PEAK)
assert round(f_all64 * 1e3, 3) == 6.333 and round(f_top64 * 1e3, 3) == 2.354
assert round(MEASURED[(64, True)][1] / f_all64, 1) == 4.0 and round(MEASURED[(64, True)][1] / f_top64, 1) == 10.7

# ---- the observer effect of the per-token hook -----------------------------------------------
hr("Part 7 -- MEASURED: does timing every token change the answer? And does the machine drift?")
NOHOOK = {False: 2.900266, True: 1.247045}   # e2e p50, --no-per-token-timing, prompt 64
for cache in (False, True):
    hooked = MEASURED[(64, cache)][3]
    d = (hooked - NOHOOK[cache]) / NOHOOK[cache]
    print(f"  prompt 64, cache {'on ' if cache else 'off'}: e2e p50 with hook {hooked:.3f} s, without {NOHOOK[cache]:.3f} s ({d * 100:+.1f}%)")
assert abs((MEASURED[(64, True)][3] - NOHOOK[True]) / NOHOOK[True]) < 0.01
print("  cached: the hook costs 0.3% (inside noise). uncached: +7%, but the uncached e2e p50..max is 3.1..5.8 s, so unresolved.")
DRIFT_AFTER = 1.481213   # the SAME cell (prompt 64, cache on) re-run after the open-loop experiments (wall-clock gap not recorded)
print(f"  same cell re-run later: e2e p50 {MEASURED[(64, True)][3]:.3f} s -> {DRIFT_AFTER:.3f} s = {(DRIFT_AFTER / MEASURED[(64, True)][3] - 1) * 100:+.1f}%")
assert round((DRIFT_AFTER / MEASURED[(64, True)][3] - 1) * 100, 1) == 18.4

# ----------------------------------------------------------------------
# Part 8 -- MEASURED: open loop vs closed loop, cached, prompt 64, 48 output tokens
# ----------------------------------------------------------------------
hr("Part 8 -- MEASURED open loop: Poisson arrivals against the one-at-a-time baseline")
# 105 requests (5 warm-up, 100 measured). nominal = the rate in the workload file; realised = (n-1)/span of the arrivals.
OPEN = {  # name: (nominal, realised, E[S], E[S^2], queue mean, queue p99, ttft p50, ttft p99, good, goodput, max |Lindley - recorded|)
    "rho50":  (0.4, 0.3625, 1.5158, 2.3323, 0.4939, 3.6557, 0.2312, 3.7262, 79, 0.2882, 0.0055),
    "lam060": (0.6, 0.5813, 1.5034, 2.2679, 1.9114, 4.7773, 1.7201, 4.8723, 29, 0.1636, 0.0052),
    "rho90":  (0.72, 0.6526, 1.4902, 2.2266, 3.4000, 9.2273, 2.1652, 9.2904, 24, 0.1490, 0.0051),
}
print("  name     nominal  realised   rho=lam*E[S]   P-K Wq    measured mean wait   TTFT p50   TTFT p99   good/100")
for name, (nom, real, es, es2, qmean, qp99, t50, t99, good, gp, lind) in OPEN.items():
    rho = real * es
    pk = real * es2 / (2 * (1 - rho))
    print(f"  {name:<7} {nom:>6.2f}  {real:>8.4f}   {rho:>10.3f}   {pk:>7.3f}   {qmean:>14.3f} s   {t50:>7.3f}   {t99:>7.3f}   {good:>4}")
    assert rho < 1 and qmean < pk       # a 100-request run sits below the long-run mean (Part 5)
    assert abs(rho - {"rho50": 0.549, "lam060": 0.874, "rho90": 0.973}[name]) < 0.001
    assert lind < 0.01
closed_ttft = 0.060647
print(f"  closed loop, same request shape (Part 6): TTFT p50 {closed_ttft * 1e3:.1f} ms and nothing ever waits.")
print(f"  open loop at rho 0.55: TTFT p99 = {OPEN['rho50'][7]:.2f} s = {OPEN['rho50'][7] / closed_ttft:.0f}x the closed-loop p50, with the SAME per-request work.")
assert round(OPEN["rho50"][7] / closed_ttft) == 61
# goodput against the SLO (TTFT <= 1.0 s and TPOT <= 0.05 s): an arithmetic identity on the counts
for name, (_, _, _, _, _, _, _, _, good, gp, _) in OPEN.items():
    print(f"  {name}: goodput = good/window")
WINDOW = {"rho50": 274.09, "lam060": 177.28, "rho90": 161.13}
for name, w in WINDOW.items():
    good, gp = OPEN[name][8], OPEN[name][9]
    assert abs(good / w - gp) < 0.0006, (name, good / w, gp)
print("  OK: goodput 0.288 / 0.164 / 0.149 requests/s = 79/274.09, 29/177.28, 24/161.13")

# ---- RECORDED: re-check the queue arithmetic on every request, if the files are here --------------
hr("Part 9 -- RECORDED: Lindley's recursion against every recorded request")
for name, expected in [("rho50", OPEN["rho50"][10]), ("lam060", OPEN["lam060"][10]), ("rho90", OPEN["rho90"][10])]:
    path = ROOT / "runs" / "infer_bench" / "open" / name / "results.jsonl"
    if not path.exists():
        print(f"  SKIP {name}: {path.relative_to(ROOT)} not present (runs/ is git-ignored)")
        continue
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    reqs = [x for x in lines if x["type"] == "request"]
    free, worst = 0.0, 0.0
    for q in reqs:
        st = max(q["arrival_s"], free)
        worst = max(worst, abs(st - q["start_s"]))
        free = st + (q["finish_s"] - q["start_s"])
    print(f"  {name}: {len(reqs)} requests, max |predicted start - recorded start| = {worst * 1e3:.2f} ms")
    assert abs(worst - expected) < 5e-4
    summary = [x for x in lines if x["type"] == "summary"][0]
    assert summary["queue_s"]["n"] == 100

print("\nALL CHECKS PASSED")
