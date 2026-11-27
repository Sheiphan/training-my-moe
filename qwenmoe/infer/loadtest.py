"""An open-loop HTTP load generator and fault injectors (inference spec task 23, Requirement 13.2-13.3; journal 064).

Two jobs, kept together because the faults are only meaningful against a loaded server.

**Open loop over HTTP.** `run_open_loop` sends requests at Poisson-distributed instants that do not depend on when earlier
ones finish. This is what makes overload *visible*: a closed-loop client (N threads, each waiting for its answer) slows down
when the server does, so it can never offer more load than the server can carry and cannot show a queue growing. Each request
gets its own thread and its own connection, streams the answer (so TTFT is the arrival of the first event), and records the
status code. A `429` or `503` is a result, not an error: the point of a bounded queue is that it says no.

**Faults.** Each injector breaks one thing in a running `InferenceServer` and nothing else:

  * `fail_after(engine, n)`      the engine thread dies: the n-th call of `engine.step` raises `InjectedFault`.
  * `stall_after(engine, n)`     the engine thread hangs inside a step (a kernel that never returns) until `.release()` is called.
                                 The thread is alive and `/healthz` would say "ok" without the watchdog (`ServeConfig.stall_timeout_s`).
  * `NeverReads(port, body)`     a client that sends a streaming request and then never reads a byte (a mobile client in a tunnel).
  * `burst(...)`                 many requests at once into a small KV pool: not a fault in the code, a fault in the *sizing*.

`pool_state(server)` reads the block pool's counters. Read it only after the server has gone idle: the engine thread owns the
pool and these are plain integers, so a read mid-step can see half an update.
"""
from __future__ import annotations

import http.client
import json
import random
import socket
import threading
import time
from dataclasses import dataclass, field

from qwenmoe.infer.bench import percentile


class InjectedFault(RuntimeError):
    """What `fail_after` raises, so a test can tell an injected failure from a real one."""


@dataclass
class HttpResult:
    index: int
    arrival_s: float                 # the scheduled send time, seconds since the run started
    finish_s: float
    status: int                      # 0 if no response arrived
    retry_after: str | None = None
    token_times_s: list[float] = field(default_factory=list)      # arrival of each SSE event that carried text
    finish_reason: str | None = None
    error: str | None = None
    output_tokens: int | None = None          # from the stream's `usage` chunk; None if the server sent none
    requested_tokens: int | None = None

    @property
    def tokens(self) -> int:
        """Output tokens: the server's own count when it gave one, else the number of text events (which undercounts when
        one event carries several tokens, or a token adds no text)."""
        return self.output_tokens if self.output_tokens is not None else len(self.token_times_s)

    @property
    def ttft_s(self) -> float | None:
        return self.token_times_s[0] - self.arrival_s if self.token_times_s else None

    @property
    def tpot_s(self) -> float | None:
        """Time per output token after the first, by token count (`tokens`)."""
        n = self.tokens
        return (self.finish_s - self.token_times_s[0]) / (n - 1) if n > 1 and self.token_times_s else None

    @property
    def e2e_s(self) -> float:
        return self.finish_s - self.arrival_s


def http_completion(port: int, body: dict, *, host: str = "127.0.0.1", timeout: float = 120.0, t0: float | None = None,
                    arrival_s: float | None = None, index: int = 0) -> HttpResult:
    """One streaming `POST /v1/completions` on its own connection: `body` as given, plus `stream: true`. Put
    `stream_options: {include_usage: true}` in it to have the server count the tokens. Never raises: a failure is recorded."""
    t0 = time.monotonic() if t0 is None else t0
    arrival = (time.monotonic() - t0) if arrival_s is None else arrival_s
    res = HttpResult(index, arrival, arrival, 0, requested_tokens=body.get("max_tokens"))
    c = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        c.request("POST", "/v1/completions", body=json.dumps({**body, "stream": True}), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        res.status = r.status
        res.retry_after = r.getheader("Retry-After")
        if r.status != 200:
            res.error = f"HTTP {r.status}: {r.read(500).decode(errors='replace')}" if r.status not in (429, 503) else None
            r.read()
        else:
            for line in r:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                obj = json.loads(line[6:])
                if "error" in obj:
                    res.error = obj["error"]["message"] if isinstance(obj["error"], dict) else str(obj["error"])
                    continue
                if obj.get("usage") and obj["usage"].get("completion_tokens") is not None:
                    res.output_tokens = obj["usage"]["completion_tokens"]
                if not obj.get("choices"):                               # the usage chunk has none
                    continue
                ch = obj["choices"][0]
                if ch.get("text"):
                    res.token_times_s.append(time.monotonic() - t0)
                if ch.get("finish_reason"):
                    res.finish_reason = ch["finish_reason"]
    except Exception as exc:                                       # noqa: BLE001 - a failed request is a data point
        res.error = repr(exc)
    finally:
        c.close()
    res.finish_s = time.monotonic() - t0
    return res


def run_open_loop(port: int, bodies: list[dict], rate_rps: float, *, seed: int = 0, timeout: float = 120.0,
                  host: str = "127.0.0.1") -> tuple[list[HttpResult], float]:
    """Send `bodies` at Poisson instants of mean rate `rate_rps`; wait for all; return (results in send order, the realised rate)."""
    rng = random.Random(seed)
    t = 0.0
    offsets = []
    for _ in bodies:
        offsets.append(t)
        t += rng.expovariate(rate_rps)
    results: list[HttpResult | None] = [None] * len(bodies)
    threads: list[threading.Thread] = []
    t0 = time.monotonic()

    def send(i: int) -> None:
        results[i] = http_completion(port, bodies[i], host=host, timeout=timeout, t0=t0, arrival_s=offsets[i], index=i)

    for i, off in enumerate(offsets):
        delay = off - (time.monotonic() - t0)
        if delay > 0:
            time.sleep(delay)
        th = threading.Thread(target=send, args=(i,), daemon=True)
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    span = offsets[-1] - offsets[0]
    return results, (len(bodies) - 1) / span if span > 0 else float("nan")        # type: ignore[return-value]


def summarize_http(results: list[HttpResult], realised_rps: float, warmup: int = 0) -> dict:
    """One row of a capacity curve, from one open-loop run. Latencies are over the admitted (200) requests only; the share that
    was turned away is reported beside them, because a point that sheds load is not the same point as one that does not."""
    rs = [r for r in results[warmup:] if r is not None]
    ok = [r for r in rs if r.status == 200 and r.error is None and r.finish_reason in ("length", "stop")]
    shed = [r for r in rs if r.status in (429, 503)]
    other = [r for r in rs if r not in ok and r not in shed]
    by_status: dict[str, int] = {}
    for r in rs:
        by_status[str(r.status)] = by_status.get(str(r.status), 0) + 1
    ttft = [r.ttft_s for r in ok if r.ttft_s is not None]
    tpot = [r.tpot_s for r in ok if r.tpot_s is not None]
    window = (max(r.finish_s for r in rs) - min(r.arrival_s for r in rs)) if rs else 0.0
    row = {"offered_rps": realised_rps, "n": len(rs), "n_ok": len(ok), "n_shed": len(shed), "n_other": len(other),
           "rejected_fraction": len(shed) / len(rs) if rs else 0.0, "status": by_status,
           "goodput_rps": len(ok) / window if window > 0 else None, "window_s": window}
    if ttft:
        row.update(ttft_p50_s=percentile(ttft, 50), ttft_p99_s=percentile(ttft, 99), ttft_max_s=max(ttft))
    if tpot:
        row.update(tpot_p50_s=percentile(tpot, 50), tpot_p99_s=percentile(tpot, 99))
    if ok:
        row["e2e_mean_s"] = sum(r.e2e_s for r in ok) / len(ok)
        row["e2e_p99_s"] = percentile([r.e2e_s for r in ok], 99)
    if ok:
        total = sum(r.tokens for r in ok)
        row["output_tokens_per_s"] = total / window if window > 0 else None
        row["usage_missing"] = sum(1 for r in ok if r.output_tokens is None)          # counted by text events instead
        row["wrong_length"] = sum(1 for r in ok if r.output_tokens is not None and r.requested_tokens is not None and r.output_tokens != r.requested_tokens)
    errors = sorted({r.error for r in other if r.error})
    if errors:
        row["errors"] = [e[:300] for e in errors[:5]]
    retry = {r.retry_after for r in shed}
    row["retry_after_values"] = sorted(x for x in retry if x is not None)
    row["shed_without_retry_after"] = sum(1 for r in shed if r.retry_after is None)
    return row


# ---- fault injectors --------------------------------------------------------------------------------------------------

def fail_after(engine, n_steps: int) -> None:
    """From now on, the `n_steps`-th call of `engine.step()` raises `InjectedFault`. The engine thread calls the attribute each
    loop, so replacing it on the instance takes effect at once."""
    orig = engine.step
    calls = {"n": 0}

    def step():
        calls["n"] += 1
        if calls["n"] > n_steps:
            raise InjectedFault(f"injected failure on step {calls['n']}")
        return orig()

    engine.step = step


class stall_after:
    """From now on, after `n_steps` calls `engine.step()` blocks until `release()`. `entered` is set once a step is stuck."""

    def __init__(self, engine, n_steps: int = 0):
        self._orig = engine.step
        self._calls = 0
        self._n = n_steps
        self._gate = threading.Event()
        self.entered = threading.Event()
        engine.step = self._step
        self._engine = engine

    def _step(self):
        self._calls += 1
        if self._calls > self._n and not self._gate.is_set():
            self.entered.set()
            self._gate.wait()
        return self._orig()

    def release(self) -> None:
        self._gate.set()


class NeverReads:
    """Sends a streaming request on a raw socket with a tiny receive buffer, then reads nothing. `close()` hangs up."""

    def __init__(self, port: int, body: dict, host: str = "127.0.0.1", rcvbuf: int = 1024):
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)       # set before connect: it caps the advertised window
        self.sock.connect((host, port))
        payload = json.dumps({**body, "stream": True}).encode()
        self.sock.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                          + f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)

    def close(self) -> None:
        self.sock.close()


def burst(port: int, bodies: list[dict], timeout: float = 120.0) -> list[HttpResult]:
    """All requests at once (an arrival rate so high it is a step), each on its own thread."""
    results: list[HttpResult | None] = [None] * len(bodies)
    t0 = time.monotonic()

    def send(i: int) -> None:
        results[i] = http_completion(port, bodies[i], timeout=timeout, t0=t0, arrival_s=0.0, index=i)

    ths = [threading.Thread(target=send, args=(i,), daemon=True) for i in range(len(bodies))]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return results                                                # type: ignore[return-value]


def pool_state(server) -> dict:
    """The engine's block-pool counters. Read only when the server is idle."""
    pool = server.engine.pool
    return {"blocks_total": pool.num_blocks, "blocks_used": pool.n_used, "blocks_free": pool.n_free,
            "waiting": len(server.engine.scheduler.waiting), "running": len(server.engine.scheduler.running),
            "tracked_requests": len(server.engine.requests), "open_streams": len(server._streams)}


def wait_idle(server, timeout: float = 30.0) -> bool:
    """True once nothing is waiting or running in the engine and no handler is in flight."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not server.engine.has_unfinished and server._inflight == 0 and not server._streams:
            return True
        time.sleep(0.02)
    return False
