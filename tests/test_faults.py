"""Overload and fault handling (inference spec task 23, Requirement 13.2-13.3; math doc 064; journal 064).

Each test breaks one thing in a running `InferenceServer` and asserts two things: what the *client* sees (a status code, a
header, an error event, a bounded wait) and what state the *engine* is left in (blocks, queues, counters), read from the pool
itself and not from the response. "Ended in a defined state" means: every request got an answer, and the block pool is back to
all-free. The one fault that cannot meet the second half, a dead engine thread, is defined differently (below) and says so.
"""
import threading
import time

import pytest

from qwenmoe.infer.loadtest import (InjectedFault, NeverReads, burst, fail_after, http_completion, pool_state, run_open_loop,
                                    stall_after, summarize_http, wait_idle)
from tests.test_infer_batch import model_for
from tests.test_server import PROMPTS, build_engine, make, model, oracle  # noqa: F401  (fixtures)


def body(prompt="the quick", n=8, **kw):
    return {"prompt": prompt, "max_tokens": n, **kw}


def assert_idle_and_clean(run, expect_blocks=None):
    """The state every surviving fault must end in: nothing queued, nothing running, no handler in flight, no stream, no block held."""
    assert wait_idle(run.server, 30), pool_state(run.server)
    st = pool_state(run.server)
    assert st["blocks_used"] == 0 and st["blocks_free"] == st["blocks_total"], st
    assert st["waiting"] == st["running"] == st["tracked_requests"] == st["open_streams"] == 0, st


# ---- overload: the queue is bounded, the answer is 429, and the admitted requests stay fast -----------------------------

def _overload(make, max_queue, n=48, rate=80.0):
    run = make(delay=0.01, seqs=2, tokens=128, max_queue=max_queue, serve={"retry_after_s": 2})
    peak = {"queue": 0}
    stop = threading.Event()

    def sample():                                                   # the engine's own waiting list, sampled while the load runs
        while not stop.is_set():
            peak["queue"] = max(peak["queue"], len(run.server.engine.scheduler.waiting))
            time.sleep(0.002)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    results, realised = run_open_loop(run.port, [body(PROMPTS[i % 3], 8) for i in range(n)], rate, seed=1)
    stop.set()
    t.join()
    return run, results, realised, peak["queue"]


def test_overload_with_a_bounded_queue_sheds_with_429_and_keeps_admitted_latency_bounded(make):
    run, results, realised, peak = _overload(make, max_queue=3)
    row = summarize_http(results, realised)
    assert row["n_ok"] + row["n_shed"] == row["n"] == 48 and row["n_other"] == 0      # every request got a defined answer
    assert row["n_shed"] > 10 and row["n_ok"] > 6                                     # it shed a lot, and it still served some
    assert set(row["status"]) == {"200", "429"} and row["shed_without_retry_after"] == 0 and row["retry_after_values"] == ["2"]
    assert peak <= 3                                                                  # the queue never exceeded its bound
    assert run.value("rejected_requests_total", {"reason": "queue_full"}) == row["n_shed"]
    assert run.value("queue_depth") == 0
    # an admitted request waits behind at most `max_queue` others plus the running ones; one request takes ~9 iterations of 10 ms
    assert row["ttft_p99_s"] < 1.0, row
    assert_idle_and_clean(run)


def test_the_same_overload_with_no_practical_bound_queues_without_limit(make):
    """The contrast that makes the previous test mean something: remove the bound and the same load is not shed, it waits."""
    bounded = summarize_http(*_overload(make, max_queue=3)[1:3])
    run, results, realised, peak = _overload(make, max_queue=1000)
    row = summarize_http(results, realised)
    assert row["n_shed"] == 0 and row["n_ok"] == 48
    assert peak > 20                                                                  # the queue really grew
    assert row["ttft_p99_s"] > 2 * bounded["ttft_p99_s"], (row["ttft_p99_s"], bounded["ttft_p99_s"])
    assert_idle_and_clean(run)


# ---- a killed engine thread ---------------------------------------------------------------------------------------------

def test_a_dead_engine_thread_fails_every_request_fast_and_reports_it(make):
    """Defined state: the process is not recoverable (the engine and its pool died with the thread), so it must *say so* in a way
    a supervisor acts on: liveness 500, readiness 503, every in-flight request answered, every new one refused at once."""
    run = make(delay=0.02, seqs=4)
    fail_after(run.server.engine, 4)
    results = burst(run.port, [body(PROMPTS[i], 100) for i in range(4)], timeout=20)
    assert all(r.status in (200, 500, 503) for r in results) and not any(r.status == 0 for r in results), [r.error for r in results]
    assert all(r.finish_reason is None or r.error for r in results)                  # none of them "finished" normally
    assert all(r.e2e_s < 10 for r in results)                                        # nobody hung
    run.wait(lambda: run.server.fatal is not None, what="the engine thread to die")
    assert isinstance(run.server.fatal, InjectedFault)
    status, _, b = run.get("/healthz")
    assert status == 500 and b"engine_failed" in b
    assert run.get("/readyz")[0] == 503
    t0 = time.monotonic()
    status, headers, _ = run.post(body())
    assert status == 503 and headers["Retry-After"] == "1" and time.monotonic() - t0 < 1.0
    assert run.value("ready") == 0
    assert run.server._inflight == 0                                                  # no handler is left waiting on the dead thread


def test_a_dead_engine_thread_in_a_non_streaming_request_is_a_500_not_a_hang(make):
    run = make(delay=0.02)
    fail_after(run.server.engine, 2)
    t0 = time.monotonic()
    status, _, out = run.post(body(n=100))
    assert status == 500 and "engine failed" in out["error"]["message"] and time.monotonic() - t0 < 10


# ---- a stuck engine step: alive but not progressing ---------------------------------------------------------------------

def test_without_the_watchdog_a_stuck_step_is_invisible_to_liveness(make):
    """The gap the watchdog closes, pinned: the default (no `stall_timeout_s`) is the old behaviour, and the old behaviour reports
    healthy while the engine thread is wedged inside a step."""
    run = make(delay=0.01)
    stuck = stall_after(run.server.engine, 0)
    th = threading.Thread(target=lambda: run.post(body(n=4)), daemon=True)
    th.start()
    try:
        assert stuck.entered.wait(10)
        time.sleep(0.4)
        assert run.get("/healthz")[0] == 200 and run.get("/readyz")[0] == 200         # healthy, ready, and wedged
    finally:
        stuck.release()
        th.join(20)


def test_the_watchdog_fails_liveness_and_readiness_of_a_stuck_engine_and_recovers_when_it_moves(make):
    run = make(delay=0.01, serve={"stall_timeout_s": 0.3})
    assert run.get("/healthz")[0] == 200 and run.get("/readyz")[0] == 200
    stuck = stall_after(run.server.engine, 0)
    out = {}
    th = threading.Thread(target=lambda: out.update(r=run.post(body(n=4))), daemon=True)
    th.start()
    try:
        assert stuck.entered.wait(10)
        run.wait(lambda: run.get("/healthz")[0] == 500, what="liveness to fail")
        status, _, b = run.get("/healthz")
        assert status == 500 and b"engine_stalled" in b
        status, headers, b = run.get("/readyz")
        assert status == 503 and b"engine_stalled" in b and "Retry-After" in headers
        status, headers, _ = run.post(body())                                         # new work is refused at once, not queued behind a wedge
        assert status == 503 and "Retry-After" in headers
        assert run.value("rejected_requests_total", {"reason": "engine_stalled"}) == 1
        assert run.value("engine_heartbeat_age_seconds") > 0.3                        # the alert signal: it only grows while stuck
    finally:
        stuck.release()
        th.join(20)
    assert out["r"][0] == 200                                                        # the request that was inside the stuck step completes
    run.wait(lambda: run.get("/healthz")[0] == 200, what="liveness to recover")      # the thread was never dead: it recovers by itself
    assert run.get("/readyz")[0] == 200
    assert run.post(body())[0] == 200
    assert_idle_and_clean(run)


def test_the_watchdog_does_not_judge_a_model_that_is_still_loading(make):
    def slow_factory():
        time.sleep(0.8)
        return build_engine(model_for(max_seq_len=128))
    run = make(ready=False, factory=slow_factory, serve={"stall_timeout_s": 0.1})
    time.sleep(0.4)                                                                   # four stall timeouts into the load
    assert run.get("/healthz")[0] == 200                                              # alive (a startup probe covers the rest)
    assert run.get("/readyz")[0] == 503
    assert run.server.wait_ready(30)
    assert run.get("/healthz")[0] == 200 and run.get("/readyz")[0] == 200


def test_an_idle_engine_is_not_a_stalled_engine(make):
    run = make(serve={"stall_timeout_s": 0.2})
    time.sleep(0.8)                                                                   # four timeouts with no work at all
    assert run.get("/healthz")[0] == 200 and run.server.heartbeat_age < 0.2


# ---- a stuck request: the per-request deadline frees it ----------------------------------------------------------------

def test_a_request_that_outlives_its_deadline_is_aborted_and_its_blocks_come_back(make):
    run = make(delay=0.02, seqs=4, serve={"request_timeout_s": 0.4})
    got = {}
    th = threading.Thread(target=lambda: got.update(slow=run.post(body(n=120))), daemon=True)   # ~120 iterations of 20 ms: far over 0.4 s
    th.start()
    time.sleep(0.1)
    status, _, out = run.post(body(PROMPTS[3], 2))                                    # a short neighbour, admitted while the long one runs
    th.join(20)
    assert status == 200 and out["choices"][0]["finish_reason"] == "length"          # the neighbour is unharmed
    assert got["slow"][0] == 504 and got["slow"][2]["error"]["type"] == "timeout"
    assert run.value("requests_total", {"outcome": "timeout"}) == 1
    assert_idle_and_clean(run)


# ---- an out-of-blocks burst ---------------------------------------------------------------------------------------------

def test_a_burst_into_a_pool_that_cannot_hold_it_preempts_and_still_answers_every_request_correctly(make, model):
    # 34 blocks of 4 tokens = 136 slots: one full sequence (128) fits, but six requests of ~80 tokens each do not
    run = make(blocks=34, seqs=4, tokens=128)
    prompts = [PROMPTS[i] for i in range(6)]
    results = burst(run.port, [body(p, 50) for p in prompts], timeout=120)
    assert [r.status for r in results] == [200] * 6 and all(r.finish_reason == "length" for r in results)
    assert run.value("preemptions_total") > 0                                         # it really did run out and evict
    assert run.value("requests_total", {"outcome": "completed"}) == 6
    for p, r in zip(prompts, results):                                                # recompute changes timing, never the answer
        text = run.post(body(p, 50))[2]["choices"][0]["text"]                         # the same request served alone
        assert text == oracle(model, p, 50)
    assert_idle_and_clean(run)


def test_a_prompt_that_can_never_fit_is_a_400_not_a_queue_entry_that_waits_forever(make):
    run = make(blocks=34)
    status, _, out = run.post(body("a" * 200, 4))                                    # longer than max_seq_len (128)
    assert status == 400 and "max_seq_len" in out["error"]["message"]
    assert_idle_and_clean(run)


# ---- a client that never reads ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def long_model():
    return model_for(max_seq_len=4096)


def test_a_client_that_never_reads_is_dropped_and_its_blocks_freed_while_others_are_served(make, long_model):
    run = make(factory=lambda: build_engine(long_model, 0.001, blocks=1100, seqs=4, tokens=4096),
               serve={"socket_timeout_s": 0.5, "send_buffer_bytes": 4096})
    nr = NeverReads(run.port, body("the quick", 3000))                                 # ~160 bytes per token: far more than the buffers hold
    try:
        run.wait(lambda: (run.value("generated_tokens_total") or 0) > 50, what="the stream to start")
        t0 = time.monotonic()
        status, _, out = run.post(body(PROMPTS[3], 4))                                # another client, meanwhile
        assert status == 200 and out["choices"][0]["finish_reason"] == "length" and time.monotonic() - t0 < 5
        run.wait(lambda: run.value("requests_total", {"outcome": "cancelled"}) == 1, timeout=30, what="the stalled writer to be cancelled")
        assert (run.value("generated_tokens_total") or 0) < 3000                             # the engine stopped: it did not run the full 3000
    finally:
        nr.close()
    assert_idle_and_clean(run)


# ---- the load generator's own arithmetic -----------------------------------------------------------------------------

def test_summarize_http_separates_admitted_latency_from_shedding():
    from qwenmoe.infer.bench import percentile
    from qwenmoe.infer.loadtest import HttpResult

    def ok(i, ttft, e2e, n_events=5):
        r = HttpResult(i, float(i), float(i) + e2e, 200, finish_reason="length")
        r.token_times_s = [float(i) + ttft + k * 0.1 for k in range(n_events)]
        return r

    results = [ok(i, 0.1 * (i + 1), 1.0 + i) for i in range(10)]                         # TTFT 0.1 .. 1.0
    results.append(HttpResult(10, 10.0, 10.001, 429, retry_after="1"))                    # shed, with a Retry-After
    results.append(HttpResult(11, 11.0, 11.001, 429))                                     # shed WITHOUT one: counted
    results.append(HttpResult(12, 12.0, 12.5, 504, error=None))                           # neither admitted nor shed: "other"
    row = summarize_http(results, realised_rps=2.0)
    assert (row["n"], row["n_ok"], row["n_shed"], row["n_other"]) == (13, 10, 2, 1)
    assert row["rejected_fraction"] == pytest.approx(2 / 13) and row["status"] == {"200": 10, "429": 2, "504": 1}
    ttfts = [0.1 * (i + 1) for i in range(10)]
    assert row["ttft_p99_s"] == pytest.approx(percentile(ttfts, 99)) and row["ttft_p50_s"] == pytest.approx(percentile(ttfts, 50))
    assert row["ttft_p99_s"] > row["ttft_p50_s"] and row["e2e_mean_s"] == pytest.approx(sum(1.0 + i for i in range(10)) / 10)   # latencies exclude the shed
    assert row["retry_after_values"] == ["1"] and row["shed_without_retry_after"] == 1
    assert row["offered_rps"] == 2.0
    # warm-up results are dropped from the count
    assert summarize_http(results, 2.0, warmup=3)["n"] == 10
