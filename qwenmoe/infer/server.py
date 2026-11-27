"""An HTTP serving surface over the engine (inference spec task 18, Requirement 10; journal 063, math doc 063).

    client --HTTP--> handler thread --(inbox queue)--> ENGINE THREAD --(per-request queue)--> handler thread --SSE--> client
                       parse, validate, encode          owns Engine,        wait, write bytes,
                       decide 400/429/503                step() forever      watch for a closed socket

**The engine thread is the only thread that touches the engine.** The scheduler, the block pool, the prefix cache, the
random generators and the model are plain Python and torch objects with no locks: two threads calling `add_request` and
`step` at once would corrupt the waiting queue or free a block twice. So the engine is *built* in that thread (a factory is
passed in, not an engine), every request reaches it as a message in one `queue.Queue`, and every token leaves it as a message
in a per-request `queue.Queue`. A handler thread never calls `engine.anything`. This is the same rule `AsyncEngine`
(`streaming.py`) obeys by running `step()` on the event loop's thread, but here the HTTP handlers block on sockets, so they
need their own threads and the engine needs its own: a forward pass takes tens of milliseconds and must not wait for a
slow client's TCP window. It also settles *where a queue bound lives*: admission (`add_request`, which raises `QueueFull`)
runs in the engine thread between two steps, so the handler waits for a reply of "admitted", "queue full" or "invalid".

**Endpoints.**
  `POST /v1/completions`  the OpenAI-compatible subset documented in `COMPLETIONS_SUBSET` (below). `stream: true` answers with
                          Server-Sent Events: `Content-Type: text/event-stream`, one `data: {json}\\n\\n` per piece of new text,
                          a last chunk with `finish_reason`, then `data: [DONE]\\n\\n`.
  `GET /healthz`          *liveness*: 200 while the process and the engine thread are alive, even while the model is loading.
  `GET /readyz`           *readiness*: 200 only after the model is loaded, one warm-up request has run, and the engine loop is
                          running; 503 while loading, while draining and after a crash. A load balancer routes on this one.
  `GET /metrics`          Prometheus text (`metrics.py`).

**Back-pressure.** A full waiting queue (`EngineConfig.max_queue`) answers `429 Too Many Requests` and a server that is not
accepting (loading, draining, crashed) answers `503 Service Unavailable`; both carry `Retry-After: <ServeConfig.retry_after_s>`.
Rejecting early is the point: a request that would wait longer than its client will stay connected is cheaper refused.

**Disconnects.** A client that closes its socket is noticed two ways: a write fails (a stream), or the handler, which polls
every 0.1 s while it waits for the engine, sees the socket readable with nothing to read (EOF). Either way the handler sends
`cancel` and the engine frees the request's blocks at the start of its next iteration. Without this a hung-up client
keeps its KV blocks for the whole `max_tokens`.

**Draining (SIGTERM).** `drain()` stops admitting (new requests get 503, `/readyz` goes 503 so the balancer stops sending), lets
the requests already admitted finish for up to `drain_grace_s`, then cancels what is left and stops. The admit-or-reject
decision and the in-flight count share one lock, so a request is either rejected or counted: drain can never conclude
"nothing in flight" while a handler is between its check and its submit.

**Watchdog and slow clients (task 23).** Two faults the first version could not see. (1) The engine thread is alive but wedged inside
a step (a kernel that never returns): the handlers still answer, so `/healthz` said "ok" for a server that served nothing. With
`ServeConfig.stall_timeout_s` set, the engine loop stamps a heartbeat each iteration (idle ticks too), and `/healthz` fails
(500, `engine_stalled`), `/readyz` goes 503 and new requests are refused, while the engine thread is still not dead and recovers
by itself if the step ever returns. It is only judged once the server is ready, so a slow model load is not a stall. (2) A client
that stops reading: the handler blocks in `write`, cannot look for a closed socket, and the request keeps its KV blocks. The
socket timeout (`socket_timeout_s`, was a hard-coded 60) turns that block into a failed write and so a cancel; and the kernel's
send buffer absorbs a lot first (measured, journal 064), so `send_buffer_bytes` can cap it.

**What this is not.** One engine, one process, no TLS, no auth, no per-client fairness, no request isolation: an exception
inside `engine.step()` stops the engine thread, fails every in-flight request, and leaves `/healthz` and `/readyz` reporting it
(a supervisor should restart the process; `deploy/k8s/deployment.yaml` makes the kubelet do so). A request stuck inside a hung step
has no deadline of its own, because the per-request timeout is enforced by the engine thread between steps: the watchdog and the
restart are what end it. `Content-Length` bodies only (no chunked uploads), at most 1 MiB. HTTP handlers are
one thread each, so the number of simultaneous connections is bounded by threads, not by the engine's queue.
"""
from __future__ import annotations

import json
import queue
import select
import socket
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from qwenmoe.config import ServeConfig
from qwenmoe.infer.metrics import ServerMetrics
from qwenmoe.infer.request import QueueFull, SamplingParams

MAX_BODY_BYTES = 1 << 20
POLL_S = 0.1                       # how often a waiting handler looks at its socket and at the engine thread's health
MAX_STOP_STRINGS = 4

COMPLETIONS_SUBSET = {
    "accepted": {
        "prompt": "a string, or a list of token ids (a list of strings, i.e. a batch, is rejected)",
        "max_tokens": "integer >= 1, default 16",
        "temperature": "number >= 0, default 0 (greedy; OpenAI's default is 1)",
        "top_p": "number in (0, 1]", "seed": "integer: a private random stream for this request",
        "stop": "a string or a list of up to 4 strings",
        "stream": "boolean, default false",
        "stream_options": "{include_usage: boolean}: a streamed response then ends with one chunk carrying `usage` and an empty `choices`",
    },
    "extensions": {"top_k": "integer >= 1", "min_p": "number in (0, 1]", "repetition_penalty": "number > 0"},
    "ignored": ["model (echoed back, not checked)", "user"],
    "rejected_with_400": ["n != 1", "best_of", "logprobs", "echo: true", "suffix", "presence_penalty != 0", "frequency_penalty != 0",
                          "logit_bias", "any other field"],
}
_IGNORED = {"model", "user"}
_ACCEPTED = {"prompt", "n", "max_tokens", "temperature", "top_p", "seed", "stop", "stream", "stream_options", "top_k", "min_p", "repetition_penalty"}
_FINISH = {"length": "length", "context": "length", "stop": "stop", "timeout": "timeout", "cancelled": "cancelled"}
_OUTCOME = {"length": "completed", "context": "completed", "stop": "completed", "timeout": "timeout", "cancelled": "cancelled"}


class ClientGone(Exception):
    """The socket was closed by the client."""


class BadRequest(Exception):
    def __init__(self, message: str, param: str | None = None, status: int = 400):
        super().__init__(message)
        self.message, self.param, self.status = message, param, status


@dataclass
class WorkerError:
    """Put on a request's queue when the engine thread died."""
    error: BaseException


@dataclass
class _Submit:
    ids: list[int]
    params: SamplingParams
    timeout_s: float | None
    reply: "queue.Queue"


def _client_gone(sock: socket.socket) -> bool:
    """True if the peer has closed: the socket is readable and a peek returns EOF. Pending bytes (a pipelined request) are not EOF."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            return False
        return sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return True


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True            # a handler stuck on a dead client must not keep the process alive
    request_queue_size = 128         # the listen backlog is fixed at bind time (the default, 5, resets a burst of connects)


class InferenceServer:
    """The engine thread, the HTTP server, the queues between them, and the drain protocol.

    `engine_factory` is called *in the engine thread* and must return an `Engine` built with a tokenizer. The HTTP socket is
    listening before it is called, so `/healthz` answers (and `/readyz` says not ready) while a slow model loads.
    """

    def __init__(self, engine_factory: Callable[[], object], serve: ServeConfig | None = None, *, model_name: str = "qwenmoe",
                 warmup_prompt: str = "the quick brown fox", metrics: ServerMetrics | None = None):
        self.serve = serve or ServeConfig()
        self.model_name = model_name
        self.warmup_prompt = warmup_prompt
        self.metrics = metrics or ServerMetrics()
        self._factory = engine_factory
        self._inbox: queue.Queue = queue.Queue()
        self._streams: dict[int, queue.Queue] = {}          # engine thread only
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._gate = threading.Lock()                       # guards _draining and _inflight together
        self._draining = False
        self._inflight = 0
        self._idle = threading.Condition(self._gate)
        self.fatal: BaseException | None = None
        self._beat = time.monotonic()                       # the engine loop writes it every iteration (a float store: atomic)
        self.engine = None                                  # set by the engine thread; tests may read it, nothing else may write it
        self.tokenizer = None
        self.vocab_size: int | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []

    # ---- lifecycle ---------------------------------------------------------------------------------------------------
    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    @property
    def draining(self) -> bool:
        return self._draining

    @property
    def heartbeat_age(self) -> float:
        return time.monotonic() - self._beat

    @property
    def stalled(self) -> bool:
        """The engine loop is alive but has not finished an iteration for `stall_timeout_s`. Only judged once ready: a model that
        takes minutes to load is loading, not stuck (that is what a startup probe is for)."""
        limit = self.serve.stall_timeout_s
        return limit is not None and self._ready.is_set() and self.fatal is None and self.heartbeat_age > limit

    @property
    def is_ready(self) -> bool:
        return self._ready.is_set() and not self._draining and self.fatal is None and not self.stalled

    def start(self) -> "InferenceServer":
        handler = _make_handler(self)
        self._httpd = _HTTPServer((self.serve.host, self.serve.port), handler)
        for target, name in ((self._engine_main, "engine"), (self._httpd.serve_forever, "http")):
            t = threading.Thread(target=target, name=f"qwenmoe-{name}", daemon=True)
            t.start()
            self._threads.append(t)
        return self

    def wait_ready(self, timeout: float | None = None) -> bool:
        """Block until ready, or until the engine thread has failed (then there is nothing to wait for), or `timeout`."""
        end = None if timeout is None else time.monotonic() + timeout
        while not self._ready.is_set() and self.fatal is None and (end is None or time.monotonic() < end):
            self._ready.wait(0.02)
        return self.is_ready

    def drain(self, grace_s: float | None = None) -> dict:
        """Stop admitting, let in-flight requests finish for `grace_s` (default `serve.drain_grace_s`), cancel the rest."""
        grace = self.serve.drain_grace_s if grace_s is None else grace_s
        with self._gate:
            self._draining = True
        self.metrics.ready.set(0)
        deadline = time.monotonic() + grace
        with self._idle:
            while self._inflight > 0 and time.monotonic() < deadline:
                self._idle.wait(min(0.05, max(0.0, deadline - time.monotonic())))
            leftover = self._inflight
        aborted = 0
        if leftover:
            reply: queue.Queue = queue.Queue()
            self._inbox.put(("cancel_all", reply))
            aborted = self._reply(reply, default=0)
            with self._idle:                                  # the handlers still have to write the abort out
                end = time.monotonic() + 5.0
                while self._inflight > 0 and time.monotonic() < end:
                    self._idle.wait(0.05)
        return {"in_flight_at_deadline": leftover, "aborted": aborted, "finished_within_grace": leftover == 0}

    def close(self) -> None:
        self._stop.set()
        self._inbox.put(("stop",))
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        for t in self._threads:
            t.join(timeout=10)

    def shutdown(self, grace_s: float | None = None) -> dict:
        summary = self.drain(grace_s)
        self.close()
        return summary

    def __enter__(self) -> "InferenceServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- the gate: admit-or-reject and the in-flight count are one decision ---------------------------------------------
    def _enter(self) -> str | None:
        """Returns a rejection reason, or None after counting this request as in flight."""
        with self._gate:
            if self.fatal is not None:
                return "engine_failed"
            if self._draining:
                return "draining"
            if not self._ready.is_set():
                return "not_ready"
            if self.stalled:
                return "engine_stalled"
            self._inflight += 1
            self.metrics.in_flight.set(self._inflight)
            return None

    def _leave(self) -> None:
        with self._idle:
            self._inflight -= 1
            self.metrics.in_flight.set(self._inflight)
            self._idle.notify_all()

    # ---- the handler side of the queues --------------------------------------------------------------------------------
    def _reply(self, reply: queue.Queue, default=None):
        while True:
            try:
                return reply.get(timeout=POLL_S)
            except queue.Empty:
                if self.fatal is not None or self._stop.is_set():
                    return default

    def submit(self, ids: list[int], params: SamplingParams) -> tuple[str, object]:
        """Called from a handler thread. ("ok", (request_id, queue)) | ("queue_full", msg) | ("invalid", msg) | ("failed", msg)."""
        reply: queue.Queue = queue.Queue()
        self._inbox.put(_Submit(ids, params, self.serve.request_timeout_s, reply))
        out = self._reply(reply)
        return out if out is not None else ("failed", "the engine thread is not running")

    def cancel(self, request_id: int) -> None:
        self._inbox.put(("cancel", request_id))

    # ---- the engine thread ---------------------------------------------------------------------------------------------
    def _engine_main(self) -> None:
        try:
            engine = self._factory()
            if getattr(engine, "tokenizer", None) is None:
                raise ValueError("the engine needs a tokenizer: the server takes and returns text")
            self.engine, self.tokenizer = engine, engine.tokenizer
            model = getattr(engine.runner, "model", None)
            self.vocab_size = getattr(getattr(model, "config", None), "vocab_size", None) or getattr(engine.tokenizer, "vocab_size", None)
            self._warm_up(engine)
            self.metrics.blocks_total.set(engine.pool.num_blocks)
            prefix_base = dict(engine.prefix_stats())
            self._beat = time.monotonic()
            self._ready.set()
            self.metrics.ready.set(1)
            self._loop(engine, prefix_base)
        except BaseException as exc:                              # a dead engine thread must not leave handlers waiting
            self.fatal = exc
            self.metrics.ready.set(0)
            for q in list(self._streams.values()):
                q.put(WorkerError(exc))
            if not isinstance(exc, Exception):
                raise

    def _warm_up(self, engine) -> None:
        """One real request through the real path before `/readyz` says yes: the first forward pays one-time costs (kernel
        selection, lazy allocation) that the first user should not."""
        engine.add_request(engine.tokenizer.encode(self.warmup_prompt), SamplingParams(max_new_tokens=2))
        engine.run_until_idle()
        engine.requests.clear()
        engine.stats.clear()

    def _loop(self, engine, prefix_base: dict) -> None:
        m = self.metrics
        while not self._stop.is_set():
            self._beat = time.monotonic()
            cmds = []
            try:
                cmds.append(self._inbox.get(timeout=0 if engine.has_unfinished else 0.05))
                while True:
                    cmds.append(self._inbox.get_nowait())
            except queue.Empty:
                pass
            for cmd in cmds:
                self._handle(engine, cmd)
            if engine.has_unfinished:
                self._route(engine, engine.step())
                for row in engine.stats:
                    m.preemptions.inc(row["preemptions"])
                engine.stats.clear()
            self._beat = time.monotonic()                              # a step that never returns never reaches this line
            m.queue_depth.set(len(engine.scheduler.waiting))
            m.running.set(len(engine.scheduler.running))
            m.blocks_used.set(engine.pool.n_used)
            ps = engine.prefix_stats()
            if ps:
                q = ps["tokens_queried"] - prefix_base.get("tokens_queried", 0)
                m.prefix_hit_rate.set((ps["tokens_hit"] - prefix_base.get("tokens_hit", 0)) / q if q else 0.0)

    def _handle(self, engine, cmd) -> None:
        if isinstance(cmd, _Submit):
            try:
                r = engine.add_request(cmd.ids, cmd.params, timeout_s=cmd.timeout_s)
            except QueueFull as exc:
                cmd.reply.put(("queue_full", str(exc)))
            except ValueError as exc:
                cmd.reply.put(("invalid", str(exc)))
            else:
                q: queue.Queue = queue.Queue()
                self._streams[r.id] = q
                self.metrics.prompt_tokens.inc(len(cmd.ids))
                cmd.reply.put(("ok", (r.id, q)))
        elif cmd[0] == "cancel":
            self._streams.pop(cmd[1], None)                       # nobody is reading any more; the abort event still finalises it
            engine.cancel(cmd[1])
        elif cmd[0] == "cancel_all":
            ids = [i for i, r in engine.requests.items() if r.is_active]
            for i in ids:
                engine.cancel(i)                                  # keep the queues: their handlers are still connected and want the abort
            cmd[1].put(len(ids))

    def _route(self, engine, events) -> None:
        m = self.metrics
        for ev in events:
            q = self._streams.get(ev.request_id)
            if q is not None:
                q.put(ev)
            if ev.token_id is not None:
                m.tokens.inc()
            if ev.finished:
                self._streams.pop(ev.request_id, None)
                r = engine.requests.pop(ev.request_id, None)       # the server never needs a finished request again; do not leak it
                outcome = _OUTCOME.get(ev.reason, "completed")
                m.requests.inc(labels={"outcome": outcome})
                if outcome == "completed" and r is not None and r.token_times:
                    m.ttft.observe(r.token_times[0] - r.arrival_time)
                    m.e2e.observe((r.finish_time if r.finish_time is not None else r.token_times[-1]) - r.arrival_time)
                    if len(r.token_times) > 1:
                        m.tpot.observe((r.token_times[-1] - r.token_times[0]) / (len(r.token_times) - 1))


# ---- request parsing --------------------------------------------------------------------------------------------------

def _int(body: dict, key: str, default, lo: int | None = None):
    v = body.get(key, default)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, int):
        raise BadRequest(f"{key} must be an integer", key)
    if lo is not None and v < lo:
        raise BadRequest(f"{key} must be >= {lo}", key)
    return v


def _num(body: dict, key: str):
    v = body.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadRequest(f"{key} must be a number", key)
    return float(v)


def parse_completion_request(body, tokenizer, vocab_size: int | None) -> tuple[list[int], SamplingParams, bool]:
    """Validate a decoded JSON body against `COMPLETIONS_SUBSET`; returns (prompt ids, sampling params, stream)."""
    if not isinstance(body, dict):
        raise BadRequest("the body must be a JSON object")
    for key in body:
        if key in _ACCEPTED or key in _IGNORED:
            continue
        raise BadRequest(f"{key!r} is not supported by this server (see COMPLETIONS_SUBSET)", key)
    if body.get("n", 1) != 1:
        raise BadRequest("n must be 1", "n")
    if "prompt" not in body:
        raise BadRequest("prompt is required", "prompt")
    prompt = body["prompt"]
    if isinstance(prompt, str):
        try:
            ids = tokenizer.encode(prompt)
        except Exception as exc:                                  # e.g. a character the tokenizer has never seen
            raise BadRequest(f"the prompt cannot be tokenized: {exc}", "prompt") from exc
    elif isinstance(prompt, list) and prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
        ids = list(prompt)
        if min(ids) < 0 or (vocab_size is not None and max(ids) >= vocab_size):
            raise BadRequest(f"token ids must be in [0, {vocab_size})", "prompt")    # an out-of-range id would crash the engine thread
    else:
        raise BadRequest("prompt must be a string or a non-empty list of token ids", "prompt")
    stop = body.get("stop")
    if stop is None:
        stop = ()
    elif isinstance(stop, str):
        stop = (stop,)
    elif isinstance(stop, list) and len(stop) <= MAX_STOP_STRINGS and all(isinstance(s, str) for s in stop):
        stop = tuple(stop)
    else:
        raise BadRequest(f"stop must be a string or a list of at most {MAX_STOP_STRINGS} strings", "stop")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise BadRequest("stream must be a boolean", "stream")
    try:
        params = SamplingParams(max_new_tokens=_int(body, "max_tokens", 16, 1), temperature=_num(body, "temperature") or 0.0,
                                top_k=_int(body, "top_k", None, 1), top_p=_num(body, "top_p"), min_p=_num(body, "min_p"),
                                repetition_penalty=_num(body, "repetition_penalty") or 1.0, seed=_int(body, "seed", None),
                                stop_strings=stop)
    except ValueError as exc:
        raise BadRequest(str(exc)) from exc
    return ids, params, stream


def include_usage(body: dict) -> bool:
    """`stream_options.include_usage` of a request that already parsed (journal 065). Absent or false: the stream is unchanged."""
    opts = body.get("stream_options")
    if opts is None:
        return False
    if not isinstance(opts, dict):
        raise BadRequest("stream_options must be an object", "stream_options")
    want = opts.get("include_usage", False)
    if not isinstance(want, bool):
        raise BadRequest("stream_options.include_usage must be true or false", "stream_options")
    return want


# ---- HTTP -------------------------------------------------------------------------------------------------------------

def _make_handler(app: InferenceServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = app.serve.socket_timeout_s                      # an idle keep-alive connection or a stalled writer is dropped

        def log_message(self, *args) -> None:                    # the metrics are the log
            pass

        def setup(self) -> None:
            super().setup()
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # one SSE event, one packet
            if app.serve.send_buffer_bytes is not None:
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, app.serve.send_buffer_bytes)

        # -- plumbing
        def _count(self, code: int) -> None:
            path = self.path.split("?")[0]
            app.metrics.http.inc(labels={"path": path if path in ("/v1/completions", "/healthz", "/readyz", "/metrics") else "other",
                                         "code": str(code)})

        def _send(self, code: int, body: bytes, content_type: str, headers: dict | None = None) -> None:
            self._count(code)
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj, headers: dict | None = None) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json", headers)

        def _error(self, code: int, message: str, param: str | None = None, kind: str | None = None, headers: dict | None = None) -> None:
            kind = kind or {400: "invalid_request_error", 404: "not_found", 405: "method_not_allowed", 413: "invalid_request_error",
                            429: "rate_limit_exceeded", 503: "service_unavailable", 504: "timeout"}.get(code, "server_error")
            self._json(code, {"error": {"message": message, "type": kind, "param": param, "code": code}}, headers)

        def _retry(self) -> dict:
            return {"Retry-After": str(app.serve.retry_after_s)}

        # -- routes
        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/healthz":
                if app.fatal is not None:
                    self._json(500, {"status": "engine_failed", "error": repr(app.fatal)})
                elif app.stalled:
                    self._json(500, {"status": "engine_stalled", "heartbeat_age_s": round(app.heartbeat_age, 3)})
                else:
                    self._json(200, {"status": "ok"})
            elif path == "/readyz":
                if app.fatal is not None:
                    self._json(503, {"ready": False, "status": "engine_failed"}, self._retry())
                elif app.draining:
                    self._json(503, {"ready": False, "status": "draining"}, self._retry())
                elif app.stalled:
                    self._json(503, {"ready": False, "status": "engine_stalled"}, self._retry())
                elif not app._ready.is_set():
                    self._json(503, {"ready": False, "status": "loading"}, self._retry())
                else:
                    self._json(200, {"ready": True, "status": "ready"})
            elif path == "/metrics":
                app.metrics.heartbeat_age.set(app.heartbeat_age if app._ready.is_set() else 0.0)
                self._send(200, app.metrics.render().encode(), "text/plain; version=0.0.4; charset=utf-8")
            elif path == "/v1/completions":
                self._error(405, "use POST", headers={"Allow": "POST"})
            else:
                self._error(404, f"no such path {path}")

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                self.close_connection = True                      # we are not going to read what is coming
                return self._error(413 if length > 0 else 400, f"body must have a Content-Length of at most {MAX_BODY_BYTES} bytes")
            raw = self.rfile.read(length) if length else b""
            if path != "/v1/completions":
                return self._error(404 if path not in ("/healthz", "/readyz", "/metrics") else 405, f"no POST route {path}")
            reason = app._enter()
            if reason is not None:
                app.metrics.rejected.inc(labels={"reason": reason})
                return self._error(503, {"not_ready": "the model is still loading", "draining": "the server is shutting down",
                                         "engine_failed": "the engine has failed",
                                         "engine_stalled": "the engine has stopped making progress"}[reason], headers=self._retry())
            try:
                self._completions(raw)
            finally:
                app._leave()

        def do_PUT(self) -> None:
            self._error(405, "method not allowed")
        do_DELETE = do_PATCH = do_PUT

        # -- /v1/completions
        def _completions(self, raw: bytes) -> None:
            try:
                try:
                    body = json.loads(raw or b"null")
                except ValueError as exc:
                    raise BadRequest(f"the body is not valid JSON: {exc}") from exc
                ids, params, stream = parse_completion_request(body, app.tokenizer, app.vocab_size)
                usage = include_usage(body)
            except BadRequest as exc:
                return self._error(exc.status, exc.message, exc.param)
            status, payload = app.submit(ids, params)
            if status == "queue_full":
                app.metrics.rejected.inc(labels={"reason": "queue_full"})
                return self._error(429, payload, headers=self._retry())
            if status == "invalid":
                return self._error(400, payload, "prompt")
            if status != "ok":
                return self._error(503, payload, headers=self._retry())
            rid, q = payload
            created = int(time.time())
            cid = f"cmpl-{rid}"
            finished = False
            try:
                if stream:
                    finished = self._stream(cid, created, q, len(ids) if usage else None)
                else:
                    finished = self._complete(cid, created, q, len(ids))
            except (ClientGone, OSError):                         # BrokenPipe, ConnectionReset, a write timeout
                self.close_connection = True
            finally:
                if not finished:
                    app.cancel(rid)                               # the engine frees the blocks at the start of its next iteration

        def _events(self, q: queue.Queue):
            """Yield the request's engine events; and, at least every POLL_S, look for a closed socket. The look is on a clock,
            not only when the queue is empty: a request that makes a token every 30 ms never leaves the queue empty for 100 ms,
            and a non-streaming request writes nothing until the end, so a check that waited for quiet would never run."""
            last_look = time.monotonic()
            while True:
                try:
                    item = q.get(timeout=POLL_S)
                except queue.Empty:
                    item = None
                if time.monotonic() - last_look >= POLL_S:
                    last_look = time.monotonic()
                    if _client_gone(self.connection):
                        raise ClientGone()
                if item is None:
                    continue
                if isinstance(item, WorkerError):
                    raise RuntimeError(f"engine failed: {item.error!r}")
                yield item
                if item.finished:
                    return

        def _chunk(self, cid: str, created: int, text: str, finish: str | None) -> bytes:
            obj = {"id": cid, "object": "text_completion", "created": created, "model": app.model_name,
                   "choices": [{"index": 0, "text": text, "finish_reason": finish}]}
            return b"data: " + json.dumps(obj).encode() + b"\n\n"

        def _stream(self, cid: str, created: int, q: queue.Queue, usage_prompt_tokens: int | None = None) -> bool:
            self._count(200)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True                          # the end of an SSE body is the end of the connection
            self.wfile.flush()
            n_out = 0
            try:
                for ev in self._events(q):
                    n_out += ev.token_id is not None
                    if ev.finished:
                        self.wfile.write(self._chunk(cid, created, ev.text, _FINISH.get(ev.reason, ev.reason)))
                    elif ev.text:                                 # an event whose text is held back (stop-string prefix) has nothing to show
                        self.wfile.write(self._chunk(cid, created, ev.text, None))
                if usage_prompt_tokens is not None:               # tokens, which the text events above do not count one for one
                    self.wfile.write(b"data: " + json.dumps({
                        "id": cid, "object": "text_completion", "created": created, "model": app.model_name, "choices": [],
                        "usage": {"prompt_tokens": usage_prompt_tokens, "completion_tokens": n_out, "total_tokens": usage_prompt_tokens + n_out}}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                return True
            except RuntimeError as exc:                           # the engine died mid-stream
                self.wfile.write(b"data: " + json.dumps({"error": {"message": str(exc), "type": "server_error"}}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                return True

        def _complete(self, cid: str, created: int, q: queue.Queue, n_prompt: int) -> bool:
            text: list[str] = []
            n_out = 0
            reason = None
            try:
                for ev in self._events(q):
                    text.append(ev.text)
                    n_out += ev.token_id is not None
                    reason = ev.reason if ev.finished else reason
            except RuntimeError as exc:
                self._error(500, str(exc))
                return True
            if reason == "timeout":
                self._error(504, f"the request exceeded request_timeout_s={app.serve.request_timeout_s}")
            elif reason == "cancelled":
                self._error(503, "the request was cancelled because the server is shutting down", headers=self._retry())
            else:
                self._json(200, {"id": cid, "object": "text_completion", "created": created, "model": app.model_name,
                                 "choices": [{"index": 0, "text": "".join(text), "finish_reason": _FINISH.get(reason, reason)}],
                                 "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}})
            return True

    return Handler
