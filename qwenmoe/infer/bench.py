"""The benchmark harness: replay a workload against a backend, record what
happened to every request, and report percentiles and goodput (inference spec
Requirements 1.4 and 1.6).

Four words, defined once. Times are seconds from the start of the run.

* **TTFT** (time to first token): `first_token - arrival`. It *includes* the
  time a request spent waiting in line, because a user waits for that too.
* **TPOT** (time per output token): `(finish - first_token) / (n - 1)`, the
  average gap between the tokens *after* the first. Undefined for `n < 2`.
* **ITL** (inter-token latency): the individual gaps between consecutive
  tokens. TPOT is their mean; the ITLs are what a stall shows up in.
* **End-to-end latency**: `finish - arrival`.

Why percentiles and not means: a mean hides the requests that went badly, and
those are the ones a user remembers. The harness reports p50/p95/p99 and says
how many requests were behind each figure, because p99 of 20 requests is not a
p99, it is the maximum with a straight face (`percentile_is_resolved`).

**Goodput** is the rate of requests that met a stated service-level objective
(here: a TTFT bound and a TPOT bound), not the rate of all requests. A server
that answers everything, late, has high throughput and low goodput.

This first driver serves **one request at a time**, which is what today's
`generate()` can do. In open loop the arrival times still come from the
workload, not from completions, so when the backend is busy the next request
waits and the wait is counted in its TTFT: a single-server queue. A driver for
backends that overlap requests is added with the engine (task 10); the record
format and the summary are shared.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence

from qwenmoe.infer.workload import RequestSpec, Workload


# ---------------------------------------------------------------- clocks ----

class Clock(Protocol):
    def now(self) -> float: ...
    def sleep_until(self, t: float) -> None: ...


class MonotonicClock:
    """Real time, in seconds since construction."""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self._t0

    def sleep_until(self, t: float) -> None:
        remaining = t - self.now()
        if remaining > 0:
            time.sleep(remaining)


class FakeClock:
    """A clock that only moves when told to. Lets a test state exactly what
    the arrival times and service times are, with no real waiting."""

    def __init__(self) -> None:
        self._t = 0.0

    def now(self) -> float:
        return self._t

    def advance(self, dt: float) -> None:
        if dt < 0:
            raise ValueError("a clock cannot run backwards")
        self._t += dt

    def sleep_until(self, t: float) -> None:
        if t > self._t:
            self._t = t


# --------------------------------------------------------------- records ----

@dataclass
class BackendResult:
    """What a backend reports for one request. `token_times` are clock
    readings (the same clock the driver uses), one per output token, in order.
    A backend that cannot timestamp tokens returns an empty list; its TTFT and
    TPOT are then reported as missing rather than guessed."""

    token_times: list[float]
    prompt_tokens: int
    output_tokens: int


class Backend(Protocol):
    name: str
    flags: dict

    def run(self, spec: RequestSpec, clock: Clock) -> BackendResult: ...


@dataclass
class RequestRecord:
    request_id: int
    warmup: bool
    arrival_s: float          # scheduled (open loop) or issued (closed loop)
    start_s: float            # when the backend began working on it
    finish_s: float
    token_times_s: list[float]
    prompt_tokens: int
    output_tokens: int
    error: str | None = None

    @property
    def queue_s(self) -> float:
        return self.start_s - self.arrival_s

    @property
    def ttft_s(self) -> float | None:
        return self.token_times_s[0] - self.arrival_s if self.token_times_s else None

    @property
    def tpot_s(self) -> float | None:
        if len(self.token_times_s) < 2:
            return None
        return (self.finish_s - self.token_times_s[0]) / (len(self.token_times_s) - 1)

    @property
    def itl_s(self) -> list[float]:
        t = self.token_times_s
        return [b - a for a, b in zip(t, t[1:])]

    @property
    def e2e_s(self) -> float:
        return self.finish_s - self.arrival_s

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(queue_s=self.queue_s, ttft_s=self.ttft_s, tpot_s=self.tpot_s, e2e_s=self.e2e_s)
        return d


# ----------------------------------------------------------- the driver -----

def run_workload(workload: Workload, backend: Backend, clock: Clock | None = None) -> list[RequestRecord]:
    """Replay `workload` against `backend`, one request at a time.

    Open loop: request `i` arrives at its scheduled offset no matter how the
    earlier ones went. If the backend is still busy at that moment the request
    starts late, and `queue_s` records by how much. Closed loop: the single
    client sends request `i+1` the instant request `i` finishes.
    """
    if workload.arrival == "closed" and workload.concurrency != 1:
        raise ValueError(
            "this driver serves one request at a time, so closed loop needs concurrency == 1; "
            f"got {workload.concurrency} (concurrent clients arrive with the engine, task 10)"
        )
    clock = clock or MonotonicClock()
    specs = workload.sample()
    records: list[RequestRecord] = []
    for spec in specs:
        if spec.arrival_s is not None:
            clock.sleep_until(spec.arrival_s)       # idle until the request exists
            arrival = spec.arrival_s
        else:
            arrival = clock.now()                    # closed loop: sent when the last one returned
        start = clock.now()
        error = None
        try:
            result = backend.run(spec, clock)
        except Exception as exc:  # a failed request is a data point, not a crash of the run
            error = f"{type(exc).__name__}: {exc}"
            result = BackendResult([], spec.prompt_len, 0)
        finish = clock.now()
        records.append(
            RequestRecord(
                request_id=spec.request_id,
                warmup=spec.request_id < workload.warmup_requests,
                arrival_s=arrival,
                start_s=start,
                finish_s=finish,
                token_times_s=list(result.token_times),
                prompt_tokens=result.prompt_tokens,
                output_tokens=result.output_tokens,
                error=error,
            )
        )
    return records


# ------------------------------------------------------------ the numbers ---

def percentile(values: Sequence[float], q: float) -> float:
    """The `q`-th percentile (0..100) by linear interpolation between the two
    closest ranks.

    Sort the `n` values. The percentile sits at fractional index
    `h = (n - 1) * q / 100` (0-based). If `h` is `3.25`, the answer is the
    value at index 3 plus a quarter of the way to the value at index 4. This is
    the default of NumPy and of most spreadsheets (Hyndman and Fan's type 7).
    Other definitions (nearest-rank, for example) differ on small samples,
    which is one more reason to print `n` beside every percentile.
    """
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be in [0, 100], got {q}")
    s = sorted(values)
    h = (len(s) - 1) * q / 100
    lo = math.floor(h)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def percentile_is_resolved(n: int, q: float) -> bool:
    """A percentile is *resolved* once at least `1/(1 - q/100)` samples stand
    behind it: 20 for p95, 100 for p99. With fewer, the top sample alone
    decides the figure, so it is the maximum and should be read as one."""
    if q >= 100:
        return False
    return n >= 1 / (1 - q / 100) - 1e-9


@dataclass(frozen=True)
class SLO:
    """A request is *good* if its TTFT and TPOT are both within these bounds.
    A request with no TPOT (a single output token) is judged on TTFT alone."""

    ttft_s: float
    tpot_s: float

    def is_good(self, r: RequestRecord) -> bool:
        if r.error is not None or r.ttft_s is None:
            return False
        if r.ttft_s > self.ttft_s:
            return False
        return r.tpot_s is None or r.tpot_s <= self.tpot_s


def _dist(values: list[float]) -> dict | None:
    if not values:
        return None
    n = len(values)
    return {
        "n": n,
        "mean": sum(values) / n,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
        "p95_resolved": percentile_is_resolved(n, 95),
        "p99_resolved": percentile_is_resolved(n, 99),
    }


def summarize(records: Sequence[RequestRecord], slo: SLO | None = None) -> dict:
    """Percentiles, throughput and goodput over the *measured* (non-warm-up)
    requests. The window is from the first measured arrival to the last
    measured finish, so an idle tail is not counted and a backlog is."""
    measured = [r for r in records if not r.warmup]
    ok = [r for r in measured if r.error is None]
    out: dict = {"n_measured": len(measured), "n_failed": len(measured) - len(ok)}
    if not ok:
        return out
    window = max(r.finish_s for r in ok) - min(r.arrival_s for r in ok)
    tokens = sum(r.output_tokens for r in ok)
    # What was actually offered, not what the workload file asked for: a Poisson
    # process with rate 0.4 over 100 requests realises a rate that is typically
    # 10% off, and utilisation (busy time / window) moves with it.
    arrivals = sorted(r.arrival_s for r in ok)
    span = arrivals[-1] - arrivals[0]
    out.update(
        window_s=window,
        offered_requests_per_s=(len(ok) - 1) / span if span > 0 else None,
        utilization=sum(r.finish_s - r.start_s for r in ok) / window if window > 0 else None,
        requests_per_s=len(ok) / window if window > 0 else None,
        output_tokens_per_s=tokens / window if window > 0 else None,
        ttft_s=_dist([r.ttft_s for r in ok if r.ttft_s is not None]),
        tpot_s=_dist([r.tpot_s for r in ok if r.tpot_s is not None]),
        itl_s=_dist([x for r in ok for x in r.itl_s]),
        e2e_s=_dist([r.e2e_s for r in ok]),
        queue_s=_dist([r.queue_s for r in ok]),
    )
    if slo is not None:
        good = sum(1 for r in ok if slo.is_good(r))
        out.update(
            slo={"ttft_s": slo.ttft_s, "tpot_s": slo.tpot_s},
            good_requests=good,
            good_fraction=good / len(measured),
            goodput_requests_per_s=good / window if window > 0 else None,
        )
    return out


# ------------------------------------------------------------- the file -----

def write_jsonl(path: str | Path, header: dict, records: Sequence[RequestRecord], summary: dict) -> None:
    """One JSON object per line (the format `train/trainer.py` logs): a header
    (hardware, torch version, dtype, flags, the workload), every request, and a
    closing summary."""
    with open(path, "w") as f:
        f.write(json.dumps({"type": "header", **header}) + "\n")
        for r in records:
            f.write(json.dumps({"type": "request", **r.to_dict()}) + "\n")
        f.write(json.dumps({"type": "summary", **summary}) + "\n")


def read_jsonl(path: str | Path) -> tuple[dict, list[dict], dict]:
    header, requests, summary = {}, [], {}
    for line in Path(path).read_text().splitlines():
        obj = json.loads(line)
        kind = obj.pop("type")
        if kind == "header":
            header = obj
        elif kind == "request":
            requests.append(obj)
        elif kind == "summary":
            summary = obj
    return header, requests, summary
