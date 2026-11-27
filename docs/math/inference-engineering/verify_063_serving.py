"""Reproduces every number in `063-serving-surface.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_063_serving.py

  HAND      what a Prometheus histogram stores and how a quantile is read back from it (one worked set of eight observations); the worst-case
            error of a bucket grid (the widest ratio between neighbouring edges); why histograms add across replicas and p95s do not; the bytes
            one SSE event costs on the wire; the wait of a request queued behind another (Little's law and the engine's step count).
  COMPUTED  the real `metrics.Registry` / `parse_text` / `quantile_from_buckets` on the same observations, and the real grids' constants.
  MEASURED  a real `InferenceServer` in this process, tiny model, sockets on 127.0.0.1, with a sleep in the runner so the arithmetic has
            something to predict: the SSE bytes of a real stream; the TTFT of a queued request against its prediction; Little's law over a
            closed loop of 4 clients. Every timing here is wall-clock on whatever machine runs this, so those checks use a tolerance and say so.
"""
from __future__ import annotations

import dataclasses
import http.client
import json
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from configs.presets import SMOKE_TEST  # noqa: E402
from qwenmoe.config import EngineConfig, ServeConfig  # noqa: E402
from qwenmoe.infer.engine import Engine  # noqa: E402
from qwenmoe.infer.metrics import (E2E_BUCKETS, TPOT_BUCKETS, TTFT_BUCKETS, Registry, histogram_series, parse_text,  # noqa: E402
                                   quantile_from_buckets, sample_value)
from qwenmoe.infer.server import InferenceServer  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402
from qwenmoe.tokenizer.char import CharTokenizer  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# =========================================================================================================
hr("Part 1 -- a histogram stores counts per bucket; a quantile is read back by interpolation (HAND, then COMPUTED)")
# =========================================================================================================
# Eight time-to-first-token observations, in seconds, and the grid TTFT_BUCKETS = 0.005 0.01 0.025 0.05 0.1 0.25 0.5 1 2.5 5 10 30.
obs = [0.03, 0.08, 0.12, 0.20, 0.40, 0.90, 1.50, 3.00]
# "le" means less-than-or-equal and the count is CUMULATIVE. By hand, for each edge, how many observations are <= it:
by_hand = {0.005: 0, 0.01: 0, 0.025: 0, 0.05: 1,      # 0.03
           0.1: 2,                                    # + 0.08
           0.25: 4,                                   # + 0.12, 0.20
           0.5: 5,                                    # + 0.40
           1.0: 6,                                    # + 0.90
           2.5: 7,                                    # + 1.50
           5.0: 8, 10.0: 8, 30.0: 8}                  # + 3.00, then nothing more; +Inf is 8 too
assert list(by_hand) == list(TTFT_BUCKETS)
reg = Registry()
h = reg.histogram("ttft", "x", TTFT_BUCKETS)
for v in obs:
    h.observe(v)
(series,) = histogram_series(parse_text(reg.render()), "ttft").values()
assert [c for _, c in series["buckets"]] == list(by_hand.values()) + [8]
assert series["count"] == 8 and abs(series["sum"] - sum(obs)) < 1e-12
print("cumulative counts per edge:", list(by_hand.values()), "+Inf: 8   sum", round(series["sum"], 2), " (= 6.23)")
assert round(sum(obs), 2) == 6.23

# The median. Rank = 0.5 x 8 = 4. The first bucket whose cumulative count reaches 4 is le=0.25 (count 4); the one before it, le=0.1, holds 2.
# The estimate puts the rank-4 observation a fraction (4 - 2) / (4 - 2) = 1 of the way through (0.1, 0.25]: 0.1 + (0.25 - 0.1) x 1 = 0.25.
q50 = quantile_from_buckets(series["buckets"], 0.5)
assert abs(q50 - 0.25) < 1e-12
# The exact median of the eight values is the mean of the 4th and 5th: (0.20 + 0.40) / 2 = 0.30. The estimate is 0.05 low, inside the bucket.
exact50 = (0.20 + 0.40) / 2
assert abs(exact50 - 0.30) < 1e-12
# The 90th percentile. Rank = 7.2: le=2.5 has 7, le=5 has 8, so it lies in (2.5, 5]: 2.5 + 2.5 x (7.2 - 7) / (8 - 7) = 3.0.
q90 = quantile_from_buckets(series["buckets"], 0.9)
assert abs(q90 - 3.0) < 1e-12
print(f"p50 estimate {q50} (exact {exact50}), p90 estimate {q90}")
# The error is bounded by the width of the bucket the rank falls in: |estimate - truth| <= edge_hi - edge_lo, and in RATIO terms by edge_hi / edge_lo.
assert abs(q50 - exact50) <= 0.25 - 0.1 and abs(q90 - 3.0) <= 5.0 - 2.5

# =========================================================================================================
hr("Part 2 -- how wrong can a grid be? The widest ratio between neighbouring edges (COMPUTED from the constants)")
# =========================================================================================================
# If the true quantile is in (a, b] the estimate is in (a, b], so true/estimate and estimate/true are both <= b/a. The grid's worst case is its
# widest ratio. The first bucket (0, e0] has no lower edge, so its error is only bounded by e0 itself (an absolute bound).
worst = {}
for name, grid in (("TTFT", TTFT_BUCKETS), ("TPOT", TPOT_BUCKETS), ("E2E", E2E_BUCKETS)):
    ratios = [(b / a, a, b) for a, b in zip(grid, grid[1:])]
    r, a, b = max(ratios)
    worst[name] = (r, a, b)
    print(f"{name}: {len(grid)} edges {grid[0]} .. {grid[-1]}; widest interior ratio {r:.2f} between {a} and {b}")
assert math.isclose(worst["TTFT"][0], 3.0) and (worst["TTFT"][1], worst["TTFT"][2]) == (10.0, 30.0)
assert math.isclose(worst["TPOT"][0], 2.5)
assert math.isclose(worst["E2E"][0], 3.0) and (worst["E2E"][1], worst["E2E"][2]) == (10.0, 30.0)
# My first end-to-end grid went 0.01, 0.05: a ratio of 5, found by this very loop. 0.025 was added; without it the worst interior ratio would be
assert math.isclose(max(b / a for a, b in zip((0.01, 0.05, 0.1), (0.05, 0.1, 0.25))), 5.0)

# =========================================================================================================
hr("Part 3 -- histograms add across replicas; percentiles do not (HAND, then COMPUTED)")
# =========================================================================================================
# Two replicas, one fast and one slow, with a different number of requests each. A dashboard wants the fleet's p95.
fast = [0.04] * 90 + [0.4] * 10          # 100 requests: 90 at 40 ms, 10 at 400 ms
slow = [0.4] * 5 + [3.0] * 5             # 10 requests: 5 at 0.4 s, 5 at 3 s


def snap(values):
    r = Registry()
    hh = r.histogram("t", "x", TTFT_BUCKETS)
    for v in values:
        hh.observe(v)
    (s,) = histogram_series(parse_text(r.render()), "t").values()
    return s


sf, ss, su = snap(fast), snap(slow), snap(fast + slow)
summed = [(e, a + b) for (e, a), (_, b) in zip(sf["buckets"], ss["buckets"])]
assert summed == su["buckets"]                                   # exact: the union's histogram IS the sum of the histograms
p95_f, p95_s = quantile_from_buckets(sf["buckets"], 0.95), quantile_from_buckets(ss["buckets"], 0.95)
p95_union = quantile_from_buckets(su["buckets"], 0.95)
mean_of_p95 = (p95_f + p95_s) / 2
true_p95 = sorted(fast + slow)[math.ceil(0.95 * 110) - 1]
print(f"replica p95s {p95_f:.3f}, {p95_s:.3f}; mean of them {mean_of_p95:.3f}; histogram-sum p95 {p95_union:.3f}; exact p95 of all 110 requests {true_p95}")
assert abs(p95_union - true_p95) < abs(mean_of_p95 - true_p95)  # the sum of buckets is closer to the truth than the average of percentiles
assert abs(mean_of_p95 - true_p95) > 0.3                        # and the average of percentiles is far off, not just a little

# =========================================================================================================
hr("Part 4 -- what one SSE event costs on the wire (HAND, then MEASURED from a real stream)")
# =========================================================================================================
tok = CharTokenizer()
tok.train("abcdefghijklmnopqrstuvwxyz ")
torch.manual_seed(0)
model = QwenMoEModel(dataclasses.replace(SMOKE_TEST, vocab_size=tok.vocab_size, max_seq_len=128, init_std=0.6)).eval()


def build(delay=0.0, seqs=4, max_queue=128):
    eng = Engine.from_model(model, EngineConfig(block_size=4, num_blocks=64, max_num_seqs=seqs, max_num_batched_tokens=128,
                                                prefill_chunk_tokens=128, max_queue=max_queue), tokenizer=tok)
    if delay:
        for name in ("prefill", "decode"):
            orig = getattr(eng.runner, name)
            setattr(eng.runner, name, lambda reqs, _o=orig: (time.sleep(delay), _o(reqs))[1])
    return eng


def start(factory):
    s = InferenceServer(factory, ServeConfig(port=0), model_name="verify").start()
    assert s.wait_ready(60)
    return s


def post_stream(port, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("POST", "/v1/completions", body=json.dumps({**body, "stream": True}))
    raw = c.getresponse().read()
    c.close()
    return raw


srv = start(lambda: build())
raw = post_stream(srv.port, {"prompt": "the quick", "max_tokens": 12})
events = [e for e in raw.split(b"\n\n") if e]
assert events[-1] == b"data: [DONE]" and len(events) == 13 + 0       # 12 tokens -> 11 text events + 1 final chunk, + [DONE]
chunk_events = events[:-1]
# By hand, one event is:  "data: " (6) + JSON + "\n\n" (2). The JSON is {"id": "cmpl-N", "object": "text_completion", "created": 1700000000,
# "model": "verify", "choices": [{"index": 0, "text": "<one char>", "finish_reason": null}]}. Count it from the pieces, then compare:
payload = json.loads(chunk_events[0][6:])
envelope = len(json.dumps({**payload, "choices": [{"index": 0, "text": "", "finish_reason": None}]}).encode())
per_event = 6 + envelope + 2 + 1                                      # + the one-character text (all ASCII here)
assert len(chunk_events[0]) + 2 == per_event, (len(chunk_events[0]) + 2, per_event)
print(f"MEASURED: one event = 6 + {envelope} + 1 character + 2 = {per_event} bytes for 1 byte of text; "
      f"the whole 12-token stream = {len(raw)} bytes (incl. the [DONE] line) for {len(chunk_events)} events")
assert sum(len(e) + 2 for e in events) == len(raw)
srv.close()

# =========================================================================================================
hr("Part 5 -- a queued request's wait: predicted by counting steps, then measured (MEASURED, sleep-based)")
# =========================================================================================================
# One slot (max_num_seqs=1). Request A needs n_A tokens: one prefill iteration (makes token 1) + (n_A - 1) decode iterations = n_A iterations.
# Request B arrives while A runs. A finishes at the end of iteration n_A; the next iteration retires A, admits B and runs B's prefill, which makes
# B's first token: the end of iteration n_A + 1. If every iteration takes d seconds (a sleep in the runner makes d >> everything else) and A has
# completed j iterations when B arrives (j may be fractional: B can arrive mid-iteration), then
#       TTFT_B  =  (n_A + 1 - j) x d.
# j is READ, not assumed: A makes one token per iteration, so the server's generated_tokens_total at the instant B is sent is the number of iterations
# A has completed (the warm-up's tokens are not counted; verify_063 Part 6 and the tests rely on that).
d, n_a = 0.04, 10
srv = start(lambda: build(delay=d, seqs=1))
res = {}


def run_a():
    ca = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
    ca.request("POST", "/v1/completions", body=json.dumps({"prompt": "the quick", "max_tokens": n_a, "stream": True}))
    stamps = [time.monotonic() for line in ca.getresponse() if line.startswith(b"data: {")]
    res["a_iteration_s"] = (stamps[-1] - stamps[0]) / (len(stamps) - 1)         # A's own time per token = the engine's time per iteration


ta = threading.Thread(target=run_a)
ta.start()
end = time.monotonic() + 30
while sample_value(parse_text(srv.metrics.render()), "qwenmoe_running_requests") != 1 and time.monotonic() < end:
    time.sleep(0.002)
time.sleep(d * 1.5)                                                   # A has made its first token and is in its second iteration
j = sample_value(parse_text(srv.metrics.render()), "qwenmoe_generated_tokens_total")
t_arrive = time.monotonic()
c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
c.request("POST", "/v1/completions", body=json.dumps({"prompt": "ab cd", "max_tokens": 3, "stream": True}))
r = c.getresponse()
r.fp.readline()
ttft_b = time.monotonic() - t_arrive
r.read()
ta.join()
it = res["a_iteration_s"]
print(f"the sleep alone is d = {d}s per iteration; A's measured time per token (= per iteration, forward and scheduling included) is {it:.4f}s")
predicted = (n_a + 1 - j) * it
print(f"A had made j = {j:.0f} tokens when B was sent. B's TTFT: predicted {predicted:.3f}s (= (n_A + 1 - j) x iteration = (10 + 1 - {j:.0f}) x {it:.4f}), "
      f"measured {ttft_b:.3f}s ({(ttft_b - predicted) / predicted:+.0%})")
assert abs(ttft_b - predicted) / predicted < 0.2, (ttft_b, predicted)
srv.close()

# =========================================================================================================
hr("Part 6 -- Little's law over a closed loop: L = lambda x W (MEASURED, with a tolerance)")
# =========================================================================================================
# C clients each send a request, wait for its answer, and send the next at once. So exactly C requests are in the system at every instant, apart
# from the microseconds between a response and the next request: L = C. Little's law says L = lambda x W: throughput (requests per second) times
# the mean time a request spends in the system. The server counts both: requests_total gives lambda over the window, and the e2e histogram's
# _sum / _count gives W.
C, per_client = 4, 6
srv = start(lambda: build(delay=0.01, seqs=8))
t0 = time.monotonic()


def client():
    for _ in range(per_client):
        cc = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
        cc.request("POST", "/v1/completions", body=json.dumps({"prompt": "the quick", "max_tokens": 8}))
        cc.getresponse().read()
        cc.close()


ts = [threading.Thread(target=client) for _ in range(C)]
[t.start() for t in ts]
[t.join() for t in ts]
window = time.monotonic() - t0
parsed = parse_text(srv.metrics.render())
n_done = sample_value(parsed, "qwenmoe_requests_total", {"outcome": "completed"})
(e2e,) = histogram_series(parsed, "qwenmoe_e2e_seconds").values()
lam, w = n_done / window, e2e["sum"] / e2e["count"]
print(f"{int(n_done)} requests in {window:.2f}s -> lambda = {lam:.2f}/s; W = {w:.3f}s; L = lambda x W = {lam * w:.2f}   (clients: {C})")
assert n_done == C * per_client
assert abs(lam * w - C) / C < 0.35                                    # server-side W omits the client's connect and the last write: a bit under C
srv.close()

print("\nverify_063_serving: all checks passed")
