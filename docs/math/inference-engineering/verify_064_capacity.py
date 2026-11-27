"""Reproduces every number in `064-capacity-overload-and-faults.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_064_capacity.py

  HAND      the capacity arithmetic: the sustainable rate from a latency curve, the replicas for a request rate and for N users
            (the response-time law), Little's law for what is in flight, the mix rescale; and the three refusals.
  MEASURED  INPUTS, copied from runs/infer_bench/capacity/*.json (git-ignored, so they are pinned here, labelled): the six points of the
            HTTP sweep on a 300M model on MPS, and the four overload runs. Nothing downstream re-measures them; everything derived from
            them is computed here and checked against the real `capacity.py`. The one *prediction* made from them (a bounded queue's
            admitted latency) is checked against the later runs and is WRONG; the script asserts that it is wrong, because the doc says so.
  COMPUTED  live, on a tiny model, in this process: the watchdog against a wedged step, an out-of-blocks burst, a dead engine thread, and
            what a kernel send buffer absorbs from a peer that never reads. Every state is read from the block pool, not from a response.
"""
from __future__ import annotations

import dataclasses
import http.client
import json
import math
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from configs.presets import SMOKE_TEST  # noqa: E402
from qwenmoe.config import EngineConfig, ServeConfig  # noqa: E402
from qwenmoe.infer.bench import SLO  # noqa: E402
from qwenmoe.infer.capacity import Curve, ExtrapolationError, RequestMix, plan, sustainable_rate, users_to_rps  # noqa: E402
from qwenmoe.infer.engine import Engine  # noqa: E402
from qwenmoe.infer.loadtest import InjectedFault, burst, fail_after, http_completion, pool_state, stall_after, wait_idle  # noqa: E402
from qwenmoe.infer.metrics import parse_text, sample_value  # noqa: E402
from qwenmoe.infer.server import InferenceServer  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402
from qwenmoe.tokenizer.char import CharTokenizer  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# =========================================================================================================
hr("Part 1 -- the sustainable rate from a measured curve (HAND, then COMPUTED)")
# =========================================================================================================
# MEASURED INPUT: runs/infer_bench/capacity/curve.json, one replica (300M MoE, MPS, a loaded laptop), open-loop Poisson arrivals over HTTP,
# 64-token prompts, 48 output tokens, 110 requests behind each p99. (offered req/s, p99 TTFT s, p99 TPOT s, mean e2e s)
CURVE = [(0.623, 0.423, 0.0867, 2.505), (1.246, 0.538, 0.0893, 3.062), (2.492, 2.723, 0.1273, 5.762),
         (3.740, 4.965, 0.1200, 7.212), (4.980, 9.820, 0.1043, 9.698), (6.230, 15.895, 0.1190, 13.742)]
SLO_TTFT, SLO_TPOT = 2.0, 0.12                         # the SLO of the earlier engine curves (task 10): p99 TTFT <= 2 s and p99 TPOT <= 0.12 s
MIX = RequestMix(64, 48)
curve = Curve.from_rows([dict(offered_rps=r, ttft_p99_s=a, tpot_p99_s=b, e2e_mean_s=c, n=110) for r, a, b, c in CURVE], MIX, "the HTTP sweep", 16)

# By hand: walk up the curve and stop at the first point that breaks either bound.
#   0.623: 0.423 <= 2.0 and 0.0867 <= 0.12   inside
#   1.246: 0.538 <= 2.0 and 0.0893 <= 0.12   inside
#   2.492: 2.723 >  2.0                       OUTSIDE (and 0.1273 > 0.12 too)   <- the run ends here
# Later points (3.740 ... 6.230) are never consulted: 4.98 has TPOT 0.1043, which looks fine by itself; a curve that comes back is noise.
by_hand_rate, by_hand_upper = 1.246, 2.492
s = sustainable_rate(curve, SLO(SLO_TTFT, SLO_TPOT))
print(f"status {s.status}: sustainable {s.rate_rps} req/s, SLO broken at {s.upper_bound_rps} ({s.why_outside}); knee in ({s.rate_rps}, {s.upper_bound_rps}], not interpolated")
assert (s.status, s.rate_rps, s.upper_bound_rps) == ("knee_found", by_hand_rate, by_hand_upper)
assert "TTFT" in s.why_outside and "TPOT" in s.why_outside
# the achieved throughput saturates: goodput at the four highest points is 3.03, 3.27, 3.09 req/s (MEASURED, from the same files)
GOODPUT = [0.61, 1.21, 2.34, 3.03, 3.27, 3.09]
assert GOODPUT[3] / CURVE[3][0] < 0.85 and GOODPUT[0] / CURVE[0][0] > 0.95     # tracks the offered rate at first, then flattens at ~3.1-3.3

# =========================================================================================================
hr("Part 2 -- replicas for 3,000 users and for a request rate (HAND, then COMPUTED)")
# =========================================================================================================
USERS, THINK, CAP, SPARE = 3000, 20.0, 0.7, 1
R = 3.062                                              # mean e2e at the operating point (the 1.246 req/s row)
lam_by_hand = USERS / (THINK + R)                      # response-time law: N / (Z + R) = 3000 / 23.062 = 130.08
per_by_hand = CAP * by_hand_rate                       # 0.7 x 1.246 = 0.8722
base_by_hand = math.ceil(lam_by_hand / per_by_hand)    # 130.08 / 0.8722 = 149.1 -> 150
total_by_hand = base_by_hand + SPARE                   # 151
inflight_by_hand = per_by_hand * R                     # Little: L = lambda W = 0.8722 x 3.062 = 2.67 in flight per replica
print(f"lambda = {USERS}/({THINK}+{R}) = {lam_by_hand:.2f}/s; per replica {CAP} x {by_hand_rate} = {per_by_hand:.4f}; "
      f"ceil({lam_by_hand:.2f}/{per_by_hand:.4f}) = {base_by_hand}; + {SPARE} = {total_by_hand}; in flight {inflight_by_hand:.2f}")
p = plan(curve, SLO(SLO_TTFT, SLO_TPOT), MIX, users=USERS, think_time_s=THINK, utilization_cap=CAP, spare_replicas=SPARE)
assert p.replicas == total_by_hand == 151 and p.label == "estimated"
assert abs(p.target_rps - lam_by_hand) < 1e-9 and abs(p.in_flight_per_replica - inflight_by_hand) < 1e-9
assert users_to_rps(USERS, THINK, R) == lam_by_hand
assert p.in_flight_per_replica < curve.max_num_seqs        # 2.67 fits in the 16-slot batch the curve was measured with: no warning
assert not any("max_num_seqs" in w for w in p.warnings)
# Little's law at the curve's own points: L = lambda W requests in the system (a *mean*; the sweep's peak running count was larger)
for (rate, _, _, w), good in zip(CURVE, GOODPUT):
    print(f"  at {rate:5.3f} req/s: L = lambda W = {good:.2f} x {w:.2f} = {good * w:5.1f} requests in the system")
assert GOODPUT[1] * CURVE[1][3] < 16 < GOODPUT[5] * CURVE[5][3]   # under the knee the system holds fewer than 16; far past it, many more (a queue)
# sensitivity, by hand: halving the headroom-cap changes the count roughly in proportion (ceil makes it not exact)
assert plan(curve, SLO(SLO_TTFT, SLO_TPOT), MIX, users=USERS, think_time_s=THINK, utilization_cap=1.0, spare_replicas=0).replicas == math.ceil(lam_by_hand / by_hand_rate) == 105

# =========================================================================================================
hr("Part 3 -- the three refusals (HAND)")
# =========================================================================================================
for what, fn in (
    ("an SLO even the lowest measured rate breaks (p99 TTFT 0.1 s)", lambda: plan(curve, SLO(0.1, SLO_TPOT), MIX, target_rps=30)),
    ("a different request mix (96 output tokens against the measured 48)", lambda: plan(curve, SLO(SLO_TTFT, SLO_TPOT), RequestMix(64, 96), target_rps=30)),
):
    try:
        fn()
    except ExtrapolationError as exc:
        print(f"refused: {what}\n   {str(exc)[:110]}...")
    else:
        raise AssertionError(f"should have refused: {what}")
# and the rescale is only done on request, by the ratio of output tokens: 48/96 = 0.5 of the sustainable rate
pr = plan(curve, SLO(SLO_TTFT, SLO_TPOT), RequestMix(64, 96), target_rps=30, allow_rescale=True, utilization_cap=1.0, spare_replicas=0)
assert abs(pr.per_replica_rps - by_hand_rate * 0.5) < 1e-9 and any(a.startswith("RESCALED") for a in pr.assumptions)
print(f"with allow_rescale: {pr.per_replica_rps:.3f} req/s per replica (= {by_hand_rate} x 48/96), replicas {pr.replicas}, and the plan says RESCALED")
# a curve that never leaves the SLO is a lower bound, not a knee
nl = sustainable_rate(curve, SLO(100.0, 1.0))
assert (nl.status, nl.rate_rps, nl.upper_bound_rps) == ("never_left_slo", 6.23, None)

# =========================================================================================================
hr("Part 4 -- a bounded queue: what it did, and a prediction that was wrong (MEASURED inputs, COMPUTED check)")
# =========================================================================================================
# MEASURED INPUTS: the same server, an open-loop Poisson load of 5.19 req/s (past the ~3.2 req/s it can serve), 110 requests; only --max-queue differs.
# (max_queue, admitted ok, shed with 429, p99 TTFT of the admitted, p50 TTFT, goodput req/s)
OVERLOAD = {1000: (110, 0, 15.945, 11.035, 2.796), 8: (83, 27, 3.058, 1.109, 3.282), 4: (79, 31, 2.519, 0.345, 3.150), 2: (76, 34, 2.148, 0.247, 3.140)}
for q, (ok, shed, p99, p50, good) in OVERLOAD.items():
    assert ok + shed == 110
    print(f"  max_queue {q:>4}: admitted {ok:3d}  429 {shed:3d} ({shed / 110:5.1%})  p99 TTFT {p99:6.3f}  p50 {p50:5.3f}  goodput {good:.2f}")
# (a) the bound bounds: p99 falls monotonically with the bound; every shed request got a 429 with Retry-After (asserted in tests/test_faults.py)
assert OVERLOAD[1000][2] > OVERLOAD[8][2] > OVERLOAD[4][2] > OVERLOAD[2][2]
assert OVERLOAD[1000][2] / OVERLOAD[8][2] > 5                    # 15.9 s -> 3.06 s: a factor of 5 for a bound of 8
assert OVERLOAD[8][4] > OVERLOAD[1000][4]                        # and goodput did not fall: shedding did not cost useful work (3.28 > 2.80)
# (b) the first-order prediction: a request admitted behind Q others waits for Q to be served at the service rate mu, so p99 ~ a + Q / mu.
mu = OVERLOAD[8][4]                                              # take the service rate as the goodput under overload with Q = 8
a = OVERLOAD[8][2] - 8 / mu                                      # fit the constant on the Q = 8 run: 3.058 - 8/3.282 = 0.620
pred = {q: a + q / mu for q in (4, 2)}
print(f"  fitted a = {a:.3f} s from Q=8; predicted p99 TTFT: Q=4 -> {pred[4]:.2f} s, Q=2 -> {pred[2]:.2f} s")
err = {q: (OVERLOAD[q][2] - pred[q]) / pred[q] for q in (4, 2)}
print(f"  measured: Q=4 -> {OVERLOAD[4][2]:.2f} s ({err[4]:+.0%}), Q=2 -> {OVERLOAD[2][2]:.2f} s ({err[2]:+.0%})")
assert abs(pred[4] - 1.84) < 0.01 and abs(pred[2] - 1.23) < 0.01
assert err[4] > 0.3 and err[2] > 0.7                             # the prediction was low by 37% and 75%: the model is wrong, and the floor is not queue wait
# (c) so no queue bound brought the tail inside the 2.0 s SLO at this load; the shed share rises as the bound falls
assert min(v[2] for v in OVERLOAD.values()) > SLO_TTFT * 1.0 and OVERLOAD[8][1] < OVERLOAD[4][1] < OVERLOAD[2][1]
# (d) the steady-state share that must be shed is 1 - mu/lambda; a 110-request run ends before the queue's transient is over, so it sheds less
steady = 1 - mu / 5.19
print(f"  steady-state shed share 1 - mu/lambda = {steady:.0%}; measured {OVERLOAD[8][1] / 110:.0%} (a 21 s run: the transient fills the queue first)")
assert OVERLOAD[2][1] / 110 < steady
# (e) chunked prefill at Q=4 (MEASURED): p99 2.543 s against 2.519 s unchunked. The hypothesis "the tail is one long prefill iteration" predicted a drop; there was none.
assert abs(2.543 - OVERLOAD[4][2]) / OVERLOAD[4][2] < 0.02
print("  chunked prefill at Q=4: p99 2.543 s vs 2.519 s: no change; the cause of the ~2 s floor is NOT isolated")

# =========================================================================================================
hr("Part 5 -- what a kernel send buffer absorbs from a peer that never reads (COMPUTED, a raw socket pair)")
# =========================================================================================================


def absorbed(sndbuf: int | None) -> int:
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen(1)
    c = socket.socket()
    c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
    c.connect(ls.getsockname())
    sv, _ = ls.accept()
    if sndbuf:
        sv.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sndbuf)
    sv.setblocking(False)
    total = 0
    try:
        while total < 8_000_000:
            total += sv.send(b"x" * 158)                       # an SSE event for one character is 158 bytes (math doc 063)
    except BlockingIOError:
        pass
    for x in (c, sv, ls):
        x.close()
    return total


burst_default, burst_capped = absorbed(None), absorbed(4096)
print(f"  burst: default send buffer absorbed {burst_default:,} bytes (~{burst_default // 158} events); SO_SNDBUF=4096 absorbed {burst_capped:,} (~{burst_capped // 158})")
assert burst_capped < 16_384 < burst_default                   # the cap is what makes the write block within a few dozen events
# MEASURED INPUT (a 20 s experiment, not re-run here): writing one event every 3 ms, the default buffer absorbed 463,730 bytes before blocking, after 11.1 s,
# because the kernel grows the send buffer while the writer trickles; capped at 4096 it blocked after 6,320 bytes and 0.15 s.
TRICKLE_DEFAULT, TRICKLE_CAPPED = 463_730, 6_320
print(f"  trickle (MEASURED earlier): default {TRICKLE_DEFAULT:,} bytes = {TRICKLE_DEFAULT // 158} events; capped {TRICKLE_CAPPED:,} = {TRICKLE_CAPPED // 158} events")
assert TRICKLE_DEFAULT / TRICKLE_CAPPED > 50
# so the 300M model's longest stream here, 192 tokens x 158 B = 30 KB, never fills even the burst buffer: that fault is harmless at that size
assert 192 * 158 < burst_default

# =========================================================================================================
hr("Part 6 -- the faults, live on a tiny model; every end state read from the block pool (COMPUTED)")
# =========================================================================================================
tok = CharTokenizer()
tok.train("abcdefghijklmnopqrstuvwxyz ")
torch.manual_seed(0)
model = QwenMoEModel(dataclasses.replace(SMOKE_TEST, vocab_size=tok.vocab_size, max_seq_len=128, init_std=0.6)).eval()


def start(delay=0.0, blocks=64, seqs=4, max_queue=128, **serve_kw):
    def factory():
        eng = Engine.from_model(model, EngineConfig(block_size=4, num_blocks=blocks, max_num_seqs=seqs, max_num_batched_tokens=128,
                                                    prefill_chunk_tokens=128, max_queue=max_queue), tokenizer=tok)
        if delay:
            for name in ("prefill", "decode"):
                orig = getattr(eng.runner, name)
                setattr(eng.runner, name, lambda reqs, _o=orig: (time.sleep(delay), _o(reqs))[1])
        return eng
    srv = InferenceServer(factory, ServeConfig(port=0, **serve_kw), model_name="verify").start()
    assert srv.wait_ready(60)
    return srv


def get(srv, path):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    b = r.read()
    c.close()
    return r.status, b.decode()


def clean(srv):
    assert wait_idle(srv, 30)
    st = pool_state(srv)
    assert st["blocks_used"] == 0 and st["blocks_free"] == st["blocks_total"], st
    assert st["waiting"] == st["running"] == st["tracked_requests"] == st["open_streams"] == 0, st
    return st


# (a) a wedged step, without and with the watchdog
for label, kw in (("no watchdog", {}), ("stall_timeout_s=0.3", {"stall_timeout_s": 0.3})):
    srv = start(delay=0.01, **kw)
    gate = stall_after(srv.engine, 0)
    th = threading.Thread(target=lambda: http_completion(srv.port, {"prompt": "the quick", "max_tokens": 4}, timeout=30), daemon=True)
    th.start()
    gate.entered.wait(10)
    time.sleep(0.8)
    hz, rz = get(srv, "/healthz")[0], get(srv, "/readyz")[0]
    print(f"  wedged step, {label:<21}: /healthz {hz}, /readyz {rz}")
    assert (hz, rz) == ((200, 200) if not kw else (500, 503))
    gate.release()
    th.join(20)
    assert get(srv, "/healthz")[0] == 200 and get(srv, "/readyz")[0] == 200                 # the thread was never dead: it recovers
    clean(srv)
    srv.close()

# (b) an out-of-blocks burst: 34 blocks x 4 tokens = 136 slots; six requests of ~60 tokens do not fit together
srv = start(blocks=34)
res = burst(srv.port, [{"prompt": p, "max_tokens": 50} for p in ("the quick", "hello world", "jumps over", "ab cd", "xyz", "lorem ipsum")], timeout=120)
pre = sample_value(parse_text(get(srv, "/metrics")[1]), "qwenmoe_preemptions_total")
print(f"  burst into 34 blocks: statuses {sorted({r.status for r in res})}, finish {sorted({r.finish_reason for r in res})}, preemptions {pre:.0f}")
assert all(r.status == 200 and r.finish_reason == "length" for r in res) and pre > 0
clean(srv)
srv.close()

# (c) a dead engine thread
srv = start(delay=0.02)
fail_after(srv.engine, 4)
res = burst(srv.port, [{"prompt": "the quick", "max_tokens": 100} for _ in range(4)], timeout=30)
t0 = time.monotonic()
refused = http_completion(srv.port, {"prompt": "x", "max_tokens": 2}, timeout=10)
print(f"  dead engine thread: in-flight errors {[bool(r.error) for r in res]}, new request -> {refused.status} in {time.monotonic() - t0:.3f}s, "
      f"healthz {get(srv, '/healthz')[0]}, readyz {get(srv, '/readyz')[0]}, handlers in flight {srv._inflight}")
assert all(r.error and "engine failed" in r.error for r in res) and refused.status == 503 and refused.retry_after == "1"
assert isinstance(srv.fatal, InjectedFault) and get(srv, "/healthz")[0] == 500 and srv._inflight == 0
srv.close()

print("\nverify_064_capacity: all checks passed")
