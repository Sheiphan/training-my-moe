"""The serving surface (inference spec task 18, Requirement 10; math doc 063).

Every test starts a real `InferenceServer` on an ephemeral port in this process, with a tiny model, and talks to it over real
sockets with `http.client`. Four things make these tests mean something and not just "the server returns 200":

* the oracle is `generate()` (the engine's own oracle, task 15): a completion over HTTP must equal it, whoever shares its batch;
* a slow engine (a sleep in the runner) makes races deterministic: a request is *still running* when the test acts on it;
* each behaviour asserts its effect on the engine (blocks freed, queue depth, outcome counters), not only on the response;
* the metrics page is parsed back with the reference reader and checked as a scraper would: types declared, histograms cumulative.
"""
import http.client
import json
import queue
import socket
import threading
import time

import pytest

from qwenmoe.config import EngineConfig, ServeConfig
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.metrics import (E2E_BUCKETS, TPOT_BUCKETS, TTFT_BUCKETS, Registry, histogram_series, parse_text,
                                   quantile_from_buckets, sample_value)
from qwenmoe.infer.server import InferenceServer, _client_gone
from qwenmoe.model.generate import generate
from tests.test_engine import cfg
from tests.test_infer_batch import TOK, model_for

PROMPTS = ["the quick", "hello world and", "jumps over the lazy dog", "ab cd", "xyz", "lorem ipsum dolor"]


def oracle(model, prompt, n):
    out = generate(model, TOK, prompt, max_new_tokens=n, temperature=0, use_kv_cache=True)
    return out[len(prompt):] if out.startswith(prompt) else out


@pytest.fixture(scope="module")
def model():
    # a context of 128, not the 32 of the other tiny-model tests: a request meant to still be running when the test acts on it
    # must not end by "context" first (found when the disconnect tests saw the request finish before the client hung up)
    return model_for(max_seq_len=128)


def build_engine(model, delay=0.0, **kw):
    kw = {"blocks": 64, "seqs": 4, "tokens": 128, **kw}      # one full sequence must fit one iteration (check_fits)
    eng = Engine.from_model(model, cfg(**kw), tokenizer=TOK)
    if delay:
        for name in ("prefill", "decode"):
            orig = getattr(eng.runner, name)

            def slow(reqs, _orig=orig):
                time.sleep(delay)
                return _orig(reqs)
            setattr(eng.runner, name, slow)
    return eng


class Running:
    """A started server plus the small client the tests need."""

    def __init__(self, factory, **serve_kw):
        self.server = InferenceServer(factory, ServeConfig(port=0, **serve_kw)).start()

    @property
    def port(self):
        return self.server.port

    def conn(self, timeout=30):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def get(self, path):
        c = self.conn()
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, dict(r.getheaders()), body

    def post(self, body, raw=None):
        c = self.conn()
        c.request("POST", "/v1/completions", body=raw if raw is not None else json.dumps(body),
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, dict(r.getheaders()), (json.loads(data) if data and data[:1] in b"{[" else data)

    def stream(self, body):
        """(status, headers, [decoded `data:` payloads], raw bytes) of a streamed request, read to the end."""
        c = self.conn()
        c.request("POST", "/v1/completions", body=json.dumps({**body, "stream": True}), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        c.close()
        events = [e[len("data: "):] for e in raw.decode().split("\n\n") if e]
        return r.status, dict(r.getheaders()), events, raw

    def open_stream(self, body):
        c = self.conn()
        c.request("POST", "/v1/completions", body=json.dumps({**body, "stream": True}), headers={"Content-Type": "application/json"})
        return c, c.getresponse()

    @staticmethod
    def hang_up(c, resp):
        """Close for real: the response object holds its own reference to the socket, so `c.close()` alone does not hang up."""
        sock = c.sock or resp.fp.raw._sock                            # after a Connection: close response, http.client drops c.sock
        sock.shutdown(socket.SHUT_RDWR)
        resp.close()
        c.close()

    def metrics(self):
        status, _, body = self.get("/metrics")
        assert status == 200
        return parse_text(body.decode())

    def value(self, name, labels=None):
        return sample_value(self.metrics(), "qwenmoe_" + name, labels)

    def wait(self, predicate, timeout=20.0, what="condition"):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return
            time.sleep(0.01)
        raise AssertionError(f"timed out waiting for {what}")

    def close(self):
        self.server.close()


@pytest.fixture
def make(model):
    started = []

    def _make(delay=0.0, ready=True, factory=None, serve=None, **engine_kw):
        run = Running(factory or (lambda: build_engine(model, delay, **engine_kw)), **(serve or {}))
        started.append(run)
        if ready:
            assert run.server.wait_ready(60)
        return run

    yield _make
    for run in started:
        run.close()


# ---- complete and streamed responses equal the engine's oracle ---------------------------------------------------------

def test_a_complete_response_equals_generate(make, model):
    run = make()
    for prompt in PROMPTS[:3]:
        status, _, body = run.post({"prompt": prompt, "max_tokens": 9})
        assert status == 200
        assert body["object"] == "text_completion" and body["choices"][0]["index"] == 0
        assert body["choices"][0]["text"] == oracle(model, prompt, 9)
        assert body["choices"][0]["finish_reason"] == "length"
        assert body["usage"] == {"prompt_tokens": len(TOK.encode(prompt)), "completion_tokens": 9,
                                 "total_tokens": len(TOK.encode(prompt)) + 9}


def test_concurrent_requests_each_equal_generate(make, model):
    """Six clients at once share the engine's batches; each must still get exactly its own oracle text."""
    run = make()
    out = {}

    def go(p):
        out[p] = run.post({"prompt": p, "max_tokens": 8})

    threads = [threading.Thread(target=go, args=(p,)) for p in PROMPTS]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert set(out) == set(PROMPTS)
    for p, (status, _, body) in out.items():
        assert status == 200 and body["choices"][0]["text"] == oracle(model, p, 8), p


def test_a_streamed_response_is_sse_and_concatenates_to_the_complete_one(make, model):
    run = make()
    prompt = PROMPTS[1]
    status, headers, events, raw = run.stream({"prompt": prompt, "max_tokens": 10})
    assert status == 200
    assert headers["Content-Type"] == "text/event-stream" and headers["Cache-Control"] == "no-cache"
    assert raw.endswith(b"data: [DONE]\n\n") and events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert all(c["object"] == "text_completion" and len(c["choices"]) == 1 for c in chunks)
    assert len(chunks) > 3                                           # incremental: not the whole text in one event
    assert [c["choices"][0]["finish_reason"] for c in chunks[:-1]] == [None] * (len(chunks) - 1)
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    text = "".join(c["choices"][0]["text"] for c in chunks)
    assert text == oracle(model, prompt, 10)
    assert text == run.post({"prompt": prompt, "max_tokens": 10})[2]["choices"][0]["text"]


def test_the_first_chunk_arrives_before_the_last_token_is_made(make):
    """Streaming means bytes on the wire while the request is still running, not a buffered body sent at the end."""
    run = make(delay=0.05)
    c, resp = run.open_stream({"prompt": "the quick", "max_tokens": 12})
    t0 = time.monotonic()
    first = resp.fp.readline()
    t_first = time.monotonic() - t0
    assert first.startswith(b"data: ")
    rest = resp.read()
    t_all = time.monotonic() - t0
    c.close()
    assert t_first < 0.5 * t_all, (t_first, t_all)                  # 12 tokens at 50 ms: the first is long before the last


def test_stop_strings_truncate_complete_and_streamed_text(make, model):
    run = make()
    prompt = PROMPTS[2]
    full = oracle(model, prompt, 14)
    stop = full[4:6]
    cut = full.index(stop)
    status, _, body = run.post({"prompt": prompt, "max_tokens": 14, "stop": stop})
    assert body["choices"][0]["text"] == full[:cut] and body["choices"][0]["finish_reason"] == "stop"
    _, _, events, _ = run.stream({"prompt": prompt, "max_tokens": 14, "stop": [stop]})
    chunks = [json.loads(e) for e in events[:-1]]
    assert "".join(c["choices"][0]["text"] for c in chunks) == full[:cut]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_a_request_cut_off_by_the_context_window_reports_length(make, model):
    """The model's context is 128 tokens: a 120-token prompt leaves room for 8, whatever max_tokens says. That is a "length" finish."""
    run = make()
    prompt = "ab" * 60
    status, _, body = run.post({"prompt": prompt, "max_tokens": 20})
    assert status == 200 and body["choices"][0]["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 120, "completion_tokens": 8, "total_tokens": 128}
    assert body["choices"][0]["text"] == oracle(model, prompt, 8)
    _, _, events, _ = run.stream({"prompt": prompt, "max_tokens": 20})
    assert json.loads(events[-2])["choices"][0]["finish_reason"] == "length"


def test_a_seeded_sampled_request_is_reproducible(make):
    run = make()
    body = {"prompt": "the quick", "max_tokens": 12, "temperature": 1.5, "seed": 7}
    a, b = run.post(body)[2]["choices"][0]["text"], run.post(body)[2]["choices"][0]["text"]
    c = run.post({**body, "seed": 8})[2]["choices"][0]["text"]
    assert a == b and a != c


def test_prompt_as_token_ids_equals_the_text_prompt(make):
    run = make()
    ids = TOK.encode("hello world and")
    assert run.post({"prompt": ids, "max_tokens": 6})[2]["choices"][0]["text"] == \
        run.post({"prompt": "hello world and", "max_tokens": 6})[2]["choices"][0]["text"]


# ---- the documented subset: what is refused, and that a refusal costs the engine nothing ----------------------------------

BAD = [
    ({}, "prompt"),
    ({"prompt": ["a", "b"]}, "prompt"),
    ({"prompt": []}, "prompt"),
    ({"prompt": "the", "max_tokens": 0}, "max_tokens"),
    ({"prompt": "the", "max_tokens": "5"}, "max_tokens"),
    ({"prompt": "the", "max_tokens": True}, "max_tokens"),
    ({"prompt": "the", "temperature": -1}, None),
    ({"prompt": "the", "top_p": 0}, None),
    ({"prompt": "the", "n": 2}, "n"),
    ({"prompt": "the", "logprobs": 1}, "logprobs"),
    ({"prompt": "the", "best_of": 2}, "best_of"),
    ({"prompt": "the", "stream": "yes"}, "stream"),
    ({"prompt": "the", "stop": ["a", "b", "c", "d", "e"]}, "stop"),
    ({"prompt": "the", "stop": [1]}, "stop"),
    ({"prompt": [1, 2, 10_000]}, "prompt"),
    ({"prompt": [-1, 2]}, "prompt"),
    ({"prompt": "THE"}, "prompt"),                                      # a character the tokenizer has never seen
    ({"prompt": "a" * 5_000}, "prompt"),                                # no room under max_seq_len
]


@pytest.mark.parametrize("body,param", BAD, ids=[json.dumps(b)[:40] for b, _ in BAD])
def test_unsupported_or_invalid_requests_get_400_and_never_reach_the_engine(make, body, param):
    run = make()
    status, _, out = run.post(body)
    assert status == 400, out
    assert out["error"]["code"] == 400 and out["error"]["type"] == "invalid_request_error" and out["error"]["message"]
    if param is not None:
        assert out["error"]["param"] == param
    assert run.server.engine.pool.n_used == 0 and not run.server.engine.has_unfinished
    assert run.value("requests_total", {"outcome": "completed"}) is None        # nothing was admitted


def test_malformed_json_and_wrong_routes(make):
    run = make()
    assert run.post(None, raw="{not json")[0] == 400
    assert run.post(None, raw="[1, 2]")[0] == 400
    assert run.get("/v1/completions")[0] == 405 and run.get("/v1/completions")[1]["Allow"] == "POST"
    assert run.get("/nope")[0] == 404
    c = run.conn()
    c.request("POST", "/healthz", body="{}")
    assert c.getresponse().status == 405
    c.close()
    s = socket.create_connection(("127.0.0.1", run.port))        # an oversized body is refused from its header, unread
    s.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % ((1 << 20) + 1))
    assert s.recv(100).startswith(b"HTTP/1.1 413")
    s.close()


def test_ignored_fields_are_accepted_and_the_model_name_is_echoed(make):
    run = make()
    status, _, body = run.post({"prompt": "the", "max_tokens": 3, "model": "whatever", "user": "u", "n": 1, "echo": None})
    assert status == 400                                             # echo is not in the subset at all, even as null
    status, _, body = run.post({"prompt": "the", "max_tokens": 3, "model": "whatever", "user": "u", "n": 1})
    assert status == 200 and body["model"] == "qwenmoe"


# ---- stream usage (journal 065) -----------------------------------------------------------------------------------------

def test_a_stream_with_include_usage_ends_with_one_usage_chunk_before_done(make):
    run = make()
    base = {"prompt": "the quick brown", "max_tokens": 7}
    _, _, plain, _ = run.stream(base)
    _, _, events, _ = run.stream({**base, "stream_options": {"include_usage": True}})
    assert events[-1] == "[DONE]" and plain[-1] == "[DONE]"
    usage = json.loads(events[-2])
    assert usage["choices"] == [] and usage["usage"] == {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22}
    # everything before the usage chunk is what a stream without the option sends (the id and timestamp aside)
    strip = lambda evs: [{k: v for k, v in json.loads(e).items() if k not in ("id", "created")} for e in evs]
    assert strip(events[:-2]) == strip(plain[:-1])
    assert not any("usage" in json.loads(e) for e in plain[:-1])                       # absent by default


def test_include_usage_false_or_empty_leaves_the_stream_alone(make):
    run = make()
    for options in ({"include_usage": False}, {}):
        _, _, events, _ = run.stream({"prompt": "the", "max_tokens": 3, "stream_options": options})
        assert not any("usage" in json.loads(e) for e in events[:-1])


@pytest.mark.parametrize("options", [3, "yes", [], {"include_usage": 1}, {"include_usage": "true"}])
def test_malformed_stream_options_are_rejected(make, options):
    run = make()
    status, _, out = run.post({"prompt": "the", "max_tokens": 3, "stream": True, "stream_options": options})
    assert status == 400 and out["error"]["param"] == "stream_options"
    deadline = time.monotonic() + 5.0                  # the handler releases its slot just after it sends the 400: poll, do not race it
    while (run.server._inflight or run.server.engine.pool.n_used) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert run.server._inflight == 0 and run.server.engine.pool.n_used == 0


# ---- disconnect => abort ----------------------------------------------------------------------------------------------

def test_a_mid_stream_disconnect_aborts_the_request_and_frees_its_blocks(make):
    run = make(delay=0.03)
    c, resp = run.open_stream({"prompt": "the quick brown", "max_tokens": 200})
    assert resp.fp.readline().startswith(b"data: ")
    run.wait(lambda: run.server.engine.pool.n_used > 0, what="blocks held while running")
    run.hang_up(c, resp)                                             # the client hangs up with ~190 tokens still to go
    run.wait(lambda: run.value("requests_total", {"outcome": "cancelled"}) == 1, what="the abort")
    run.wait(lambda: run.server.engine.pool.n_used == 0, what="blocks freed")
    assert run.value("kv_blocks_used") == 0 and run.value("running_requests") == 0
    assert run.value("generated_tokens_total") < 100                # it stopped long before max_tokens
    assert run.value("http_in_flight_requests") == 0
    assert not run.server.engine.has_unfinished and not run.server.engine.requests    # and nothing leaked


def test_a_disconnect_while_a_non_streaming_request_waits_also_aborts_it(make):
    """No bytes are written until the end of a non-streaming request, so only polling the socket can see this hang-up."""
    run = make(delay=0.03)
    s = socket.create_connection(("127.0.0.1", run.port))
    body = json.dumps({"prompt": "the quick brown", "max_tokens": 200}).encode()
    s.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    run.wait(lambda: run.server.engine.pool.n_used > 0, what="the request running")
    s.close()
    run.wait(lambda: run.value("requests_total", {"outcome": "cancelled"}) == 1, what="the abort")
    run.wait(lambda: run.server.engine.pool.n_used == 0, what="blocks freed")
    assert run.value("generated_tokens_total") < 100


def test_a_disconnect_while_still_queued_removes_it_from_the_queue(make):
    run = make(delay=0.05, seqs=1)
    c1, r1 = run.open_stream({"prompt": "the quick", "max_tokens": 200})
    r1.fp.readline()
    s = socket.create_connection(("127.0.0.1", run.port))
    body = json.dumps({"prompt": "ab cd", "max_tokens": 5}).encode()
    s.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    run.wait(lambda: run.value("queue_depth") == 1, what="the second request queued")
    s.close()
    run.wait(lambda: run.value("queue_depth") == 0, what="the queued request removed")
    assert run.value("running_requests") == 1                       # the first is untouched
    run.hang_up(c1, r1)
    run.wait(lambda: run.server.engine.pool.n_used == 0)
    assert run.value("requests_total", {"outcome": "cancelled"}) == 2


def test_client_gone_distinguishes_eof_from_pending_bytes():
    a, b = socket.socketpair()
    assert not _client_gone(a)                                       # open, nothing to read
    b.sendall(b"GET / HTTP/1.1\r\n")
    assert not _client_gone(a)                                       # readable, but with data: a pipelined request, not a hang-up
    b.close()
    a.recv(100)
    assert _client_gone(a)                                           # readable, and the peek is EOF
    a.close()
    assert _client_gone(a)                                           # a closed local socket counts as gone


# ---- back-pressure ----------------------------------------------------------------------------------------------------

def test_a_full_queue_returns_429_with_retry_after_and_the_others_are_unharmed(make, model):
    run = make(delay=0.03, serve={"retry_after_s": 3}, seqs=1, max_queue=1)
    results = {}

    def go(name, prompt):
        results[name] = run.post({"prompt": prompt, "max_tokens": 6})

    a = threading.Thread(target=go, args=("a", "the quick"))
    a.start()
    run.wait(lambda: run.value("running_requests") == 1, what="A running")
    b = threading.Thread(target=go, args=("b", "ab cd"))
    b.start()
    run.wait(lambda: run.value("queue_depth") == 1, what="B waiting")
    status, headers, body = run.post({"prompt": "xyz", "max_tokens": 6})                # the queue (max_queue=1) is full
    assert status == 429 and headers["Retry-After"] == "3"
    assert body["error"]["type"] == "rate_limit_exceeded" and body["error"]["code"] == 429
    a.join(30), b.join(30)
    assert results["a"][0] == 200 and results["a"][2]["choices"][0]["text"] == oracle(model, "the quick", 6)
    assert results["b"][0] == 200 and results["b"][2]["choices"][0]["text"] == oracle(model, "ab cd", 6)
    assert run.value("rejected_requests_total", {"reason": "queue_full"}) == 1
    assert run.post({"prompt": "xyz", "max_tokens": 6})[0] == 200                       # and the queue accepts again


def test_a_request_that_outlives_request_timeout_s_is_aborted(make):
    run = make(delay=0.05, serve={"request_timeout_s": 0.3})
    status, _, body = run.post({"prompt": "the quick", "max_tokens": 100})
    assert status == 504 and body["error"]["type"] == "timeout"
    _, _, events, _ = run.stream({"prompt": "the quick", "max_tokens": 100})
    assert json.loads(events[-2])["choices"][0]["finish_reason"] == "timeout" and events[-1] == "[DONE]"
    run.wait(lambda: run.server.engine.pool.n_used == 0)
    assert run.value("requests_total", {"outcome": "timeout"}) == 2


# ---- readiness vs liveness --------------------------------------------------------------------------------------------

def test_readyz_is_false_until_the_warm_up_completes_while_healthz_is_true(make, model):
    gate = threading.Event()
    warm = threading.Event()

    def factory():
        gate.wait(30)                                                # a slow model load
        eng = build_engine(model)
        orig = eng.runner.decode

        def watch(reqs):
            warm.set()
            return orig(reqs)
        eng.runner.decode = watch
        return eng

    run = make(ready=False, factory=factory, serve={"retry_after_s": 2})
    for _ in range(3):                                               # still loading: alive, not ready, and refusing work
        assert run.get("/healthz")[0] == 200
        status, headers, body = run.get("/readyz")
        assert status == 503 and json.loads(body) == {"ready": False, "status": "loading"} and headers["Retry-After"] == "2"
        time.sleep(0.05)
    status, headers, body = run.post({"prompt": "the", "max_tokens": 2})
    assert status == 503 and headers["Retry-After"] == "2" and body["error"]["type"] == "service_unavailable"
    assert run.value("ready") is None or run.value("ready") == 0
    assert run.value("rejected_requests_total", {"reason": "not_ready"}) == 1
    gate.set()
    assert run.server.wait_ready(60)
    assert warm.is_set()                                             # the warm-up request really ran the model before readiness
    assert run.get("/readyz")[0] == 200 and run.value("ready") == 1
    assert run.post({"prompt": "the", "max_tokens": 2})[0] == 200
    # the warm-up is not a user request: it is in no counter
    assert run.value("requests_total", {"outcome": "completed"}) == 1
    assert run.value("generated_tokens_total") == 2


def test_an_engine_without_a_tokenizer_fails_loudly_not_silently(make, model):
    run = make(ready=False, factory=lambda: Engine.from_model(model, cfg(tokens=128)))
    run.wait(lambda: run.server.fatal is not None, what="the failure")
    assert "tokenizer" in str(run.server.fatal)
    assert run.get("/healthz")[0] == 500 and run.get("/readyz")[0] == 503


def test_an_engine_crash_fails_in_flight_requests_and_is_reported(make):
    run = make(delay=0.02)
    eng = run.server.engine
    orig = eng.runner.decode
    state = {"n": 0}

    def boom(reqs):
        state["n"] += 1
        if state["n"] == 4:
            raise RuntimeError("kaboom")
        return orig(reqs)
    eng.runner.decode = boom
    status, _, body = run.post({"prompt": "the quick", "max_tokens": 30})
    assert status == 500 and "kaboom" in body["error"]["message"]
    assert run.get("/healthz")[0] == 500 and run.get("/readyz")[0] == 503
    status, headers, _ = run.post({"prompt": "the", "max_tokens": 2})
    assert status == 503 and "Retry-After" in headers
    assert run.value("rejected_requests_total", {"reason": "engine_failed"}) == 1     # refused at the gate, not after queueing behind a dead thread


# ---- drain ------------------------------------------------------------------------------------------------------------

def test_drain_finishes_in_flight_requests_and_rejects_new_ones(make, model):
    run = make(delay=0.03, serve={"retry_after_s": 4})
    results = {}

    def go(p):
        results[p] = run.post({"prompt": p, "max_tokens": 10})

    threads = [threading.Thread(target=go, args=(p,)) for p in PROMPTS[:3]]
    [t.start() for t in threads]
    run.wait(lambda: run.value("running_requests") == 3, what="three running")
    summary = {}
    drainer = threading.Thread(target=lambda: summary.update(run.server.drain(grace_s=30)))
    drainer.start()
    run.wait(lambda: run.server.draining, what="draining")
    status, headers, body = run.get("/readyz")[0], run.get("/readyz")[1], json.loads(run.get("/readyz")[2])
    assert status == 503 and body["status"] == "draining" and headers["Retry-After"] == "4"
    assert run.get("/healthz")[0] == 200                              # still alive: a drain is not a failure
    status, headers, body = run.post({"prompt": "xyz", "max_tokens": 2})
    assert status == 503 and headers["Retry-After"] == "4" and "shutting down" in body["error"]["message"]
    drainer.join(60)
    [t.join(30) for t in threads]
    assert summary == {"in_flight_at_deadline": 0, "aborted": 0, "finished_within_grace": True}
    for p in PROMPTS[:3]:                                             # every in-flight request ran to completion, correctly
        status, _, body = results[p]
        assert status == 200 and body["choices"][0]["text"] == oracle(model, p, 10)
    assert run.value("rejected_requests_total", {"reason": "draining"}) == 1
    assert run.value("ready") == 0


def test_drain_cancels_what_is_left_after_the_grace_period(make):
    run = make(delay=0.05)
    out = {}
    t = threading.Thread(target=lambda: out.update(r=run.stream({"prompt": "the quick", "max_tokens": 500})))
    t.start()
    run.wait(lambda: run.value("running_requests") == 1)
    summary = run.server.drain(grace_s=0.2)
    t.join(30)
    assert summary["aborted"] == 1 and summary["in_flight_at_deadline"] == 1 and not summary["finished_within_grace"]
    _, _, events, _ = out["r"]
    assert json.loads(events[-2])["choices"][0]["finish_reason"] == "cancelled" and events[-1] == "[DONE]"
    assert run.server.engine.pool.n_used == 0 and not run.server.engine.has_unfinished


def test_drain_cannot_miss_a_request_between_its_check_and_its_submit(make):
    """Hammer the gate: every request is either answered 200 in full or refused 503; none is lost or cut off."""
    run = make(delay=0.005)
    results = []
    lock = threading.Lock()

    def client():
        for _ in range(6):
            r = run.post({"prompt": "the quick", "max_tokens": 4})
            with lock:
                results.append(r[0])

    threads = [threading.Thread(target=client) for _ in range(6)]
    [t.start() for t in threads]
    time.sleep(0.15)
    run.server.drain(grace_s=30)
    [t.join(60) for t in threads]
    assert set(results) <= {200, 503} and 200 in results and 503 in results
    admitted = results.count(200)
    assert run.value("requests_total", {"outcome": "completed"}) == admitted
    assert run.value("http_in_flight_requests") == 0 and run.server.engine.pool.n_used == 0


# ---- the metrics page -------------------------------------------------------------------------------------------------

def test_the_metrics_text_parses_and_its_histograms_are_monotonic(make):
    run = make()
    for p in PROMPTS:
        assert run.post({"prompt": p, "max_tokens": 6})[0] == 200
    run.post({"prompt": "the", "max_tokens": 0})                      # a 400, for the http counter
    text = run.get("/metrics")[2].decode()
    assert run.get("/metrics")[1]["Content-Type"].startswith("text/plain; version=0.0.4")
    parsed = parse_text(text)
    for name in ("ttft_seconds", "tpot_seconds", "e2e_seconds"):
        full = "qwenmoe_" + name
        assert parsed["types"][full] == "histogram" and parsed["help"][full]
        (series,) = histogram_series(parsed, full).values()
        counts = [c for _, c in series["buckets"]]
        edges = [e for e, _ in series["buckets"]]
        assert counts == sorted(counts), name                         # cumulative: never decreasing
        assert edges == sorted(edges) and edges[-1] == float("inf")
        assert counts[-1] == series["count"] == len(PROMPTS), name   # +Inf bucket equals _count; one observation per request
        assert series["sum"] > 0
    assert [e for e, _ in list(histogram_series(parsed, "qwenmoe_ttft_seconds").values())[0]["buckets"]][:-1] == list(TTFT_BUCKETS)
    assert [e for e, _ in list(histogram_series(parsed, "qwenmoe_tpot_seconds").values())[0]["buckets"]][:-1] == list(TPOT_BUCKETS)
    assert [e for e, _ in list(histogram_series(parsed, "qwenmoe_e2e_seconds").values())[0]["buckets"]][:-1] == list(E2E_BUCKETS)
    assert sample_value(parsed, "qwenmoe_requests_total", {"outcome": "completed"}) == len(PROMPTS)
    assert sample_value(parsed, "qwenmoe_generated_tokens_total") == 6 * len(PROMPTS) + 0
    assert sample_value(parsed, "qwenmoe_prompt_tokens_total") == sum(len(TOK.encode(p)) for p in PROMPTS)
    assert sample_value(parsed, "qwenmoe_http_requests_total", {"path": "/v1/completions", "code": "200"}) == len(PROMPTS)
    assert sample_value(parsed, "qwenmoe_http_requests_total", {"path": "/v1/completions", "code": "400"}) == 1
    for gauge in ("queue_depth", "running_requests", "kv_blocks_used", "kv_blocks_total", "http_in_flight_requests", "ready"):
        assert parsed["types"]["qwenmoe_" + gauge] == "gauge"
    assert sample_value(parsed, "qwenmoe_kv_blocks_total") == 64
    for name, kind in parsed["types"].items():
        assert kind != "counter" or name.endswith("_total")


def test_e2e_is_at_least_ttft_and_ttft_reflects_a_slow_engine(make):
    run = make(delay=0.05)
    for _ in range(3):
        run.post({"prompt": "the quick", "max_tokens": 5})
    parsed = run.metrics()
    ttft = list(histogram_series(parsed, "qwenmoe_ttft_seconds").values())[0]
    e2e = list(histogram_series(parsed, "qwenmoe_e2e_seconds").values())[0]
    tpot = list(histogram_series(parsed, "qwenmoe_tpot_seconds").values())[0]
    assert e2e["sum"] > ttft["sum"] >= 3 * 0.05                       # at least one 50 ms forward before the first token
    assert tpot["sum"] / tpot["count"] >= 0.045                       # a 50 ms step per token, minus timer slack
    assert quantile_from_buckets(ttft["buckets"], 0.5) >= 0.05


def test_the_prefix_hit_rate_and_preemption_series_move_with_the_engine(make, model):
    run = make(prefix_caching=True)
    run.post({"prompt": "xyz xyz xyz xyz ", "max_tokens": 3})
    assert run.value("prefix_cache_token_hit_rate") == 0              # nothing shared yet (the warm-up prompt shares nothing with it)
    run.post({"prompt": "xyz xyz xyz xyz q", "max_tokens": 3})
    assert run.value("prefix_cache_token_hit_rate") > 0
    small = model_for()                                               # context 32: 11 blocks of 4 force preemption with 4 running
    run2 = make(factory=lambda: build_engine(small, blocks=11, seqs=4))
    threads = [threading.Thread(target=lambda p=p: run2.post({"prompt": p, "max_tokens": 10})) for p in PROMPTS[:4]]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert run2.value("preemptions_total") >= 1
    assert run2.value("requests_total", {"outcome": "completed"}) == 4


def test_a_finished_server_leaks_nothing_per_request(make):
    run = make()
    for p in PROMPTS:
        run.post({"prompt": p, "max_tokens": 5})
    eng = run.server.engine
    assert eng.requests == {} and eng.stats == [] and run.server._streams == {}


# ---- metrics.py on its own --------------------------------------------------------------------------------------------

def test_registry_renders_exactly_the_prometheus_text_format():
    r = Registry()
    c = r.counter("hits_total", "How many.", ["kind"])
    g = r.gauge("depth", "Now.")
    h = r.histogram("lat_seconds", "How long.", (0.1, 0.5, 1.0))
    c.inc(labels={"kind": "a"})
    c.inc(2, labels={"kind": "a"})
    c.inc(labels={"kind": 'b"\\\n'})
    g.set(3)
    for v in (0.05, 0.1, 0.1, 0.3, 0.5, 2.0):
        h.observe(v)
    assert r.render() == (
        '# HELP hits_total How many.\n# TYPE hits_total counter\n'
        'hits_total{kind="a"} 3.0\n'
        'hits_total{kind="b\\"\\\\\\n"} 1.0\n'
        '# HELP depth Now.\n# TYPE depth gauge\ndepth 3.0\n'
        '# HELP lat_seconds How long.\n# TYPE lat_seconds histogram\n'
        'lat_seconds_bucket{le="0.1"} 3\n'                            # 0.05, 0.1, 0.1: "less than or equal" puts 0.1 in le="0.1"
        'lat_seconds_bucket{le="0.5"} 5\n'
        'lat_seconds_bucket{le="1.0"} 5\n'
        'lat_seconds_bucket{le="+Inf"} 6\n'
        'lat_seconds_sum 3.05\n'
        'lat_seconds_count 6\n')


def test_parse_text_round_trips_labels_with_awkward_characters():
    r = Registry()
    c = r.counter("x_total", "h", ["l"])
    for v in ('plain', 'quote"d', 'back\\slash', 'new\nline', 'trail\\', 'a,b=c}'):
        c.inc(labels={"l": v})
    got = {lab["l"] for _, lab, _ in parse_text(r.render())["samples"]}
    assert got == {'plain', 'quote"d', 'back\\slash', 'new\nline', 'trail\\', 'a,b=c}'}


def test_registry_rejects_misuse():
    r = Registry()
    with pytest.raises(ValueError, match="_total"):
        r.counter("bad", "h")
    c = r.counter("ok_total", "h", ["a"])
    with pytest.raises(ValueError, match="only goes up"):
        c.inc(-1, labels={"a": "x"})
    with pytest.raises(ValueError, match="labels"):
        c.inc(labels={"b": "x"})
    with pytest.raises(ValueError, match="already registered"):
        r.counter("ok_total", "h", ["a"])
    for bad in ((), (1.0, 1.0), (2.0, 1.0), (0.0, 1.0), (1.0, float("inf"))):
        with pytest.raises(ValueError):
            r.histogram("h_%d" % hash(bad), "h", bad)
    with pytest.raises(ValueError, match="NaN"):
        r.histogram("h2", "h", (1.0,)).observe(float("nan"))


def test_histogram_bucket_assignment_is_less_than_or_equal_on_every_edge():
    r = Registry()
    h = r.histogram("h", "h", TTFT_BUCKETS)
    for e in TTFT_BUCKETS:
        h.observe(e)                                                  # exactly on an edge
    h.observe(TTFT_BUCKETS[-1] * 2)                                   # beyond the last edge: only +Inf
    (s,) = histogram_series(parse_text(r.render()), "h").values()
    assert [c for _, c in s["buckets"]] == list(range(1, len(TTFT_BUCKETS) + 1)) + [len(TTFT_BUCKETS) + 1]
    assert s["count"] == len(TTFT_BUCKETS) + 1


def test_quantile_interpolates_inside_a_bucket_and_saturates_at_the_last_edge():
    r = Registry()
    h = r.histogram("h", "h", (1.0, 2.0, 4.0))
    for v in (0.5, 1.5, 1.5, 3.0):
        h.observe(v)
    (s,) = histogram_series(parse_text(r.render()), "h").values()
    # cumulative 1, 3, 4, 4. Rank for the median is 2: inside (1, 2], one of its two observations in: 1 + 1*(2-1)/(3-1) = 1.5
    assert quantile_from_buckets(s["buckets"], 0.5) == pytest.approx(1.5)
    assert quantile_from_buckets(s["buckets"], 1.0) == pytest.approx(4.0)
    h.observe(100.0)                                                  # beyond every finite edge: the estimate saturates
    (s,) = histogram_series(parse_text(r.render()), "h").values()
    assert quantile_from_buckets(s["buckets"], 0.99) == 4.0


def test_counters_are_exact_under_concurrent_increments():
    r = Registry()
    c = r.counter("n_total", "h")
    h = r.histogram("h_seconds", "h", (1.0,))

    def work():
        for _ in range(2000):
            c.inc()
            h.observe(0.5)

    threads = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert c.value() == 16000 and h.count() == 16000


# ---- scripts/serve.py: a real process, a real SIGTERM ---------------------------------------------------------------------

def _write_checkpoint(tmp_path, model):
    import torch

    from qwenmoe.config import TrainConfig
    from qwenmoe.train.trainer import save_checkpoint

    tok_path = tmp_path / "tokenizer.json"
    TOK.save(tok_path)
    path = tmp_path / "ckpt" / "step_1.pt"
    save_checkpoint(path, model, torch.optim.AdamW(model.parameters(), lr=1e-3), model.config,
                    TrainConfig(batch_size=2, seq_len=8, total_tokens=100, device="cpu"), step=1,
                    tokenizer_meta={"tokenizer_type": "char", "tokenizer_path": str(tok_path)})
    return path


def test_serve_py_serves_a_checkpoint_and_drains_on_sigterm(tmp_path, model):
    import os
    import re
    import signal
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    ckpt = _write_checkpoint(tmp_path, model)
    proc = subprocess.Popen([sys.executable, str(root / "scripts" / "serve.py"), "--checkpoint", str(ckpt), "--device", "cpu",
                             "--port", "0", "--max-num-batched-tokens", "128", "--prefill-chunk-tokens", "128", "--num-blocks", "64", "--block-size", "4",
                             "--drain-grace-s", "60", "--retry-after-s", "2"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=root, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: [lines.put(l) for l in proc.stdout], daemon=True).start()
    try:
        port = None
        end = time.monotonic() + 120
        while port is None and time.monotonic() < end:
            try:
                line = lines.get(timeout=max(0.1, end - time.monotonic()))
            except queue.Empty:
                break
            m = re.search(r"listening on http://[\d.]+:(\d+)", line)
            port = int(m.group(1)) if m else None
        assert port, "the server never announced its port"

        def get(path):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.read()

        assert get("/healthz")[0] == 200                           # alive from the moment the socket is bound ...
        end = time.monotonic() + 120
        while get("/readyz")[0] != 200 and time.monotonic() < end:  # ... ready only once the checkpoint is loaded and warm
            time.sleep(0.1)
        assert get("/readyz")[0] == 200
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request("POST", "/v1/completions", body=json.dumps({"prompt": "the quick", "max_tokens": 100, "stream": True}))
        resp = c.getresponse()
        assert resp.fp.readline().startswith(b"data: ")            # a stream is open and running
        proc.send_signal(signal.SIGTERM)
        rest = resp.read()                                         # it must still run to the end ...
        events = [e[6:] for e in (b"data: " + rest).decode().split("\n\n") if e]
        assert events[-1] == "[DONE]" and json.loads(events[-2])["choices"][0]["finish_reason"] in ("length", "stop")
        assert proc.wait(timeout=60) == 0                          # ... and the process then exits cleanly
        out = ""
        while not lines.empty():
            out += lines.get_nowait()
        assert "draining" in out and "'aborted': 0" in out
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
