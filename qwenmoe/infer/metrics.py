"""Prometheus-text metrics for the serving surface (inference spec task 18, Requirement 10.2; journal 063, math doc 063).

A metrics endpoint is a *contract with a scraper*: a plain-text page, re-read every few seconds, in a format the scraper parses
without being told what is in it. Three kinds of series are enough for an inference server.

* **Counter**: a number that only goes up (`requests_total`, `rejected_requests_total`, `preemptions_total`). The scraper
  turns it into a rate by subtracting two readings, so a counter must never move down: a restart resets it to zero and the
  scraper knows to treat that as a restart, not as a negative rate.
* **Gauge**: a number that goes up and down and means "now" (`queue_depth`, `running_requests`, `kv_blocks_used`).
* **Histogram**: a distribution kept as counts in a fixed list of buckets. Bucket `le="0.1"` counts the observations that
  were **less than or equal to 0.1** (cumulative, not "between 0.05 and 0.1"), so the bucket counts never decrease as `le`
  grows, the last bucket is `le="+Inf"` and equals `_count`, and `_sum` is the sum of the observed values. A scraper can then
  estimate any quantile by interpolating inside a bucket and can add histograms from several replicas, which a pre-computed
  p95 can never do (an average of p95s is not a p95). The cost is that the **bucket edges are decided up front** and a quantile
  is only as sharp as the buckets around it, so the edges are fixed here and documented (`TTFT_BUCKETS`, `TPOT_BUCKETS`,
  `E2E_BUCKETS`) rather than adapted to what happens to be observed.

Everything is thread-safe behind one lock: handler threads increment the rejection counters while the engine thread updates the
rest, and `/metrics` renders from yet another thread. The registry knows nothing about the engine; `ServerMetrics` below is the
set of series the server publishes, and the engine thread is the only writer of most of them.

`parse_text` reads the format back. It is the test's reference reader and what the benchmark uses to take a reading; it
understands exactly what `Registry.render` writes (HELP/TYPE comments, labels, `+Inf`), not the whole exposition format.
"""
from __future__ import annotations

import math
import threading
from bisect import bisect_left
from typing import Iterable, Sequence

# Bucket edges in seconds. Roughly 1-2.5-5 per decade, from the smallest time a CPU/MPS decode step can take up to a request
# that waits in a long queue. They are fixed so that two scrapes, and two replicas, add up; if they did not cover the range the
# quantile would saturate at the top edge (the `+Inf` bucket has no width to interpolate in). On this laptop a 300M-model decode
# step is ~0.03-0.1 s, which is why TPOT's grid is finer at the low end than TTFT's.
TTFT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
TPOT_BUCKETS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
E2E_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)


def _escape(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _unescape(v: str) -> str:
    out, i = [], 0
    while i < len(v):
        if v[i] == "\\" and i + 1 < len(v):
            out.append({"n": "\n", '"': '"', "\\": "\\"}.get(v[i + 1], v[i + 1]))
            i += 2
        else:
            out.append(v[i])
            i += 1
    return "".join(out)


def _fmt(x: float) -> str:
    if x == math.inf:
        return "+Inf"
    if x == -math.inf:
        return "-Inf"
    return repr(float(x))


def _labels(names: Sequence[str], values: Sequence[str], extra: str = "") -> str:
    parts = [f'{n}="{_escape(v)}"' for n, v in zip(names, values)]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


class _Metric:
    kind = ""

    def __init__(self, name: str, help_: str, labels: Sequence[str], lock: threading.Lock):
        self.name, self.help, self.label_names, self._lock = name, help_, tuple(labels), lock

    def _key(self, labels: dict | None) -> tuple[str, ...]:
        labels = labels or {}
        if set(labels) != set(self.label_names):
            raise ValueError(f"{self.name} takes labels {list(self.label_names)}, got {sorted(labels)}")
        return tuple(str(labels[n]) for n in self.label_names)


class Counter(_Metric):
    kind = "counter"

    def __init__(self, *a):
        super().__init__(*a)
        self._values: dict[tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, labels: dict | None = None) -> None:
        if amount < 0:
            raise ValueError("a counter only goes up")
        k = self._key(labels)
        with self._lock:
            self._values[k] = self._values.get(k, 0.0) + amount

    def value(self, labels: dict | None = None) -> float:
        with self._lock:
            return self._values.get(self._key(labels), 0.0)

    def _render(self) -> Iterable[str]:
        for k in sorted(self._values):
            yield f"{self.name}{_labels(self.label_names, k)} {_fmt(self._values[k])}"


class Gauge(_Metric):
    kind = "gauge"

    def __init__(self, *a):
        super().__init__(*a)
        self._values: dict[tuple[str, ...], float] = {}

    def set(self, value: float, labels: dict | None = None) -> None:
        k = self._key(labels)
        with self._lock:
            self._values[k] = float(value)

    def value(self, labels: dict | None = None) -> float:
        with self._lock:
            return self._values.get(self._key(labels), 0.0)

    def _render(self) -> Iterable[str]:
        if not self._values and not self.label_names:
            yield f"{self.name} 0.0"
        for k in sorted(self._values):
            yield f"{self.name}{_labels(self.label_names, k)} {_fmt(self._values[k])}"


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, name, help_, labels, lock, buckets: Sequence[float]):
        super().__init__(name, help_, labels, lock)
        b = [float(x) for x in buckets]
        if not b or b != sorted(set(b)) or b[0] <= 0 or math.isinf(b[-1]):
            raise ValueError(f"buckets must be positive, strictly increasing and finite (+Inf is implicit), got {list(buckets)}")
        self.buckets = tuple(b)
        # per label set: [count in (b[i-1], b[i]] for each i] + [count above b[-1]], sum
        self._counts: dict[tuple[str, ...], list[int]] = {}
        self._sums: dict[tuple[str, ...], float] = {}

    def observe(self, value: float, labels: dict | None = None) -> None:
        if math.isnan(value):
            raise ValueError("cannot observe NaN")
        k = self._key(labels)
        i = bisect_left(self.buckets, value)          # first edge >= value: value <= le  (the "less than or equal" rule)
        with self._lock:
            counts = self._counts.setdefault(k, [0] * (len(self.buckets) + 1))
            counts[i] += 1
            self._sums[k] = self._sums.get(k, 0.0) + value

    def count(self, labels: dict | None = None) -> int:
        with self._lock:
            return sum(self._counts.get(self._key(labels), []))

    def _render(self) -> Iterable[str]:
        for k in sorted(self._counts):
            running = 0
            for edge, c in zip(self.buckets + (math.inf,), self._counts[k]):
                running += c                          # cumulative: everything at or below this edge
                yield f'{self.name}_bucket{_labels(self.label_names, k, f"le={chr(34)}{_fmt(edge)}{chr(34)}")} {running}'
            yield f"{self.name}_sum{_labels(self.label_names, k)} {_fmt(self._sums[k])}"
            yield f"{self.name}_count{_labels(self.label_names, k)} {running}"


class Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._metrics: dict[str, _Metric] = {}

    def _add(self, m: _Metric) -> _Metric:
        if m.name in self._metrics:
            raise ValueError(f"metric {m.name!r} is already registered")
        self._metrics[m.name] = m
        return m

    def counter(self, name: str, help_: str, labels: Sequence[str] = ()) -> Counter:
        if not name.endswith("_total"):
            raise ValueError(f"counter {name!r} should end in _total")
        return self._add(Counter(name, help_, labels, self._lock))

    def gauge(self, name: str, help_: str, labels: Sequence[str] = ()) -> Gauge:
        return self._add(Gauge(name, help_, labels, self._lock))

    def histogram(self, name: str, help_: str, buckets: Sequence[float], labels: Sequence[str] = ()) -> Histogram:
        return self._add(Histogram(name, help_, labels, self._lock, buckets))

    def render(self) -> str:
        """Prometheus text exposition: one consistent snapshot (the whole page is rendered under the lock)."""
        lines: list[str] = []
        with self._lock:
            for m in self._metrics.values():
                lines.append(f"# HELP {m.name} {m.help}")
                lines.append(f"# TYPE {m.name} {m.kind}")
                lines.extend(m._render())
        return "\n".join(lines) + "\n"


# ---- reading the text back ----------------------------------------------------------------------------------------------

def _parse_labels(s: str) -> dict[str, str]:
    out: dict[str, str] = {}
    i = 0
    while i < len(s):
        eq = s.index("=", i)
        name = s[i:eq]
        assert s[eq + 1] == '"', f"label value must be quoted: {s!r}"
        j = eq + 2
        while s[j] != '"':
            j += 2 if s[j] == "\\" else 1                 # a backslash escapes the next character, so it cannot end the value
        out[name] = _unescape(s[eq + 2:j])
        i = j + 1
        if i < len(s):
            assert s[i] == ",", f"expected a comma in {s!r}"
            i += 1
    return out


def parse_text(text: str) -> dict:
    """`{"types": {name: kind}, "help": {name: text}, "samples": [(name, labels, value), ...]}`. Raises on anything malformed."""
    types: dict[str, str] = {}
    helps: dict[str, str] = {}
    samples: list[tuple[str, dict[str, str], float]] = []
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("# HELP "):
            name, _, rest = line[7:].partition(" ")
            helps[name] = rest
        elif line.startswith("# TYPE "):
            name, _, kind = line[7:].partition(" ")
            if kind not in ("counter", "gauge", "histogram"):
                raise ValueError(f"unknown metric type in {line!r}")
            types[name] = kind
        elif line.startswith("#"):
            continue
        else:
            if "{" in line:
                name, rest = line.split("{", 1)
                body, _, value = rest.rpartition("} ")
                labels = _parse_labels(body)
            else:
                name, _, value = line.partition(" ")
                labels = {}
            samples.append((name, labels, math.inf if value == "+Inf" else float(value)))
    return {"types": types, "help": helps, "samples": samples}


def histogram_series(parsed: dict, name: str) -> dict[tuple, dict]:
    """Group a parsed histogram into `{label tuple: {"buckets": [(le, cumulative count)], "sum": s, "count": c}}`."""
    out: dict[tuple, dict] = {}
    for sname, labels, value in parsed["samples"]:
        if not sname.startswith(name + "_"):
            continue
        base = tuple(sorted((k, v) for k, v in labels.items() if k != "le"))
        d = out.setdefault(base, {"buckets": [], "sum": None, "count": None})
        suffix = sname[len(name) + 1:]
        if suffix == "bucket":
            d["buckets"].append((math.inf if labels["le"] == "+Inf" else float(labels["le"]), value))
        elif suffix == "sum":
            d["sum"] = value
        elif suffix == "count":
            d["count"] = value
    return out


def sample_value(parsed: dict, name: str, labels: dict | None = None) -> float | None:
    """The value of one sample, or None if it is not there."""
    labels = labels or {}
    for sname, slabels, value in parsed["samples"]:
        if sname == name and slabels == labels:
            return value
    return None


def quantile_from_buckets(buckets: Sequence[tuple[float, float]], q: float) -> float:
    """The quantile a scraper would estimate: find the bucket the rank falls in and interpolate linearly inside it (what
    PromQL's `histogram_quantile` does). Above the last finite edge it returns that edge, which is the saturation to avoid."""
    total = buckets[-1][1]
    if total == 0:
        return math.nan
    rank = q * total
    prev_edge, prev_count = 0.0, 0.0
    for edge, count in buckets:
        if count >= rank:
            if math.isinf(edge):
                return prev_edge
            if count == prev_count:
                return edge
            return prev_edge + (edge - prev_edge) * (rank - prev_count) / (count - prev_count)
        prev_edge, prev_count = edge, count
    return prev_edge


# ---- the series the server publishes ------------------------------------------------------------------------------------

class ServerMetrics:
    """Every series Requirement 10.2 lists, plus the HTTP-level ones. Names carry the `qwenmoe_` prefix."""

    def __init__(self) -> None:
        r = self.registry = Registry()
        p = "qwenmoe_"
        self.queue_depth = r.gauge(p + "queue_depth", "Requests waiting for a slot in the engine.")
        self.running = r.gauge(p + "running_requests", "Requests the engine is generating for right now.")
        self.blocks_used = r.gauge(p + "kv_blocks_used", "KV-cache blocks currently held by requests.")
        self.blocks_total = r.gauge(p + "kv_blocks_total", "KV-cache blocks in the pool.")
        self.prefix_hit_rate = r.gauge(p + "prefix_cache_token_hit_rate",
                                       "Share of prompt tokens served from the prefix cache since the server became ready (0 when caching is off).")
        self.in_flight = r.gauge(p + "http_in_flight_requests", "Completion requests an HTTP handler is serving right now.")
        self.ready = r.gauge(p + "ready", "1 once the model is loaded, warmed up and the engine loop is running, and until draining starts.")
        self.heartbeat_age = r.gauge(p + "engine_heartbeat_age_seconds",
                                     "Seconds since the engine loop last finished an iteration (refreshed at scrape time; it only grows if the loop is stuck).")
        self.preemptions = r.counter(p + "preemptions_total", "Requests the engine evicted from the cache to make room (they are recomputed).")
        self.requests = r.counter(p + "requests_total", "Admitted requests by how they ended.", ["outcome"])
        self.rejected = r.counter(p + "rejected_requests_total", "Requests turned away before admission, by reason.", ["reason"])
        self.tokens = r.counter(p + "generated_tokens_total", "Output tokens produced.")
        self.prompt_tokens = r.counter(p + "prompt_tokens_total", "Prompt tokens of admitted requests.")
        self.http = r.counter(p + "http_requests_total", "HTTP responses by path and status code.", ["path", "code"])
        self.ttft = r.histogram(p + "ttft_seconds", "Time from arrival to the first output token.", TTFT_BUCKETS)
        self.tpot = r.histogram(p + "tpot_seconds", "Mean time per output token after the first, per request.", TPOT_BUCKETS)
        self.e2e = r.histogram(p + "e2e_seconds", "Time from arrival to the last output token.", E2E_BUCKETS)

    def render(self) -> str:
        return self.registry.render()
