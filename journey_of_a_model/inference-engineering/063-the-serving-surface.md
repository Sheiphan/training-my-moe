# 063 — The serving surface: an HTTP front for the engine, and what it costs

**Type:** implementation + experiment (task 18 of `.kiro/specs/inference-engineering/`; follow-up to [062](062-moe-inference.md)) · **Date:** 2026-11-27

> **Full derivation:** [`docs/math/inference-engineering/063-serving-surface.md`](../../docs/math/inference-engineering/063-serving-surface.md): what a histogram stores and how a quantile is read back (eight observations by hand), the worst-case error of a bucket grid, why histograms add across replicas and percentiles do not,
> the bytes one SSE event costs on the wire, a queued request's wait predicted by counting iterations, and Little's law over a closed loop.
> Reproduced by [`verify_063_serving.py`](../../docs/math/inference-engineering/verify_063_serving.py).
> **Try it:** step 18 of [the inference course](../../site/inference/18-serving-surface.html) has a calculator that turns a list of latencies into bucket counts and the quantile a scraper would read.

## TL;DR

- **The question.** Put the engine behind HTTP. What has to be true so that a client hanging up frees its memory, a full queue says no at once, a restart does not cut streams, and a load balancer knows when to send traffic? And what does the HTTP layer cost?
- **What was built.** [`server.py`](../../qwenmoe/infer/server.py) (`InferenceServer`: `POST /v1/completions` with SSE streaming, `/healthz`, `/readyz`, `/metrics`), [`metrics.py`](../../qwenmoe/infer/metrics.py) (counters, gauges, histograms rendered as Prometheus text, a reference reader), [`scripts/serve.py`](../../scripts/serve.py) (run it; SIGTERM drains) and
  [`scripts/bench_server.py`](../../scripts/bench_server.py). Standard library only (`ThreadingHTTPServer`, `queue`, `threading`). **One engine thread owns all engine state**; handlers talk to it through queues.
- **Cost, measured (one laptop, MPS, our 300M model, a 24-request closed loop, three runs).** With **one client** every variant ran 29.2-29.6 tok/s: in process with and without a tokenizer, over HTTP, and over HTTP streaming (HTTP and detokenization cost nothing you can see). With **four clients** HTTP cost about a tenth:
  in process 83.2, 83.6, 81.6 tok/s against 73.7, 72.1, 71.8 over HTTP (×0.86-0.89). **About 4 of those points are measured**: the engine's batch averaged 3.85 requests over HTTP against 4.00 in process (one run). The rest I did not isolate.
- **The floor, with a tiny model:** a whole one-token request over HTTP takes 1.6 ms, `GET /healthz` 0.12 ms, and a streamed token costs about 0.08 ms of HTTP, against the 32 ms a 300M decode step takes. These are at the noise level of the measurement, so read them as "well under a millisecond", not as three-digit facts.
- **Behaviour, each a test:** a full queue answers **429 with `Retry-After`** and the requests already admitted finish correctly; a client that hangs up, mid-stream or while waiting, has its blocks freed; a drain finishes in-flight requests, rejects new ones with 503, and cancels what is left after the grace period; `/readyz` is false until the warm-up request has run while `/healthz` is true;
  a crashed engine is reported and refuses work. A real `scripts/serve.py` process, sent a real SIGTERM mid-stream, finishes the stream and exits 0.
- **A bug the tests found in my own code:** the disconnect check ran only when a request's queue was empty, and a request making a token every 30 ms never leaves it empty for the 100 ms the check waited for. It now runs on a clock.
- **Tests:** 60 new (51 in [`tests/test_server.py`](../../tests/test_server.py), the rest in `tests/test_site_inference.py` and `tests/test_infer_config.py`), 25 of 25 planted bugs caught (24 at first: one survived and its test was strengthened); suite 1,526 passed, 2 skipped (was 1,466 + 2).

## The question

Until now the engine was a Python object in the same process as whoever used it. A service is that object plus everything that makes it safe to leave running: an interface other programs can call, a way to say "not now" that costs nothing, a way to stop without losing work, and numbers that say how it is doing. This entry builds
that surface and then measures what it costs, so that "the HTTP layer is cheap" is a measurement and not an assumption.

## Terms

- **HTTP, request, response, status code.** A client sends a request (a method such as `POST`, a path, headers, a body) over a TCP connection and gets a response (a status code such as 200, headers, a body). `4xx` means the client's request is the problem, `5xx` that the server is.
- **SSE (server-sent events).** One response that stays open and carries many small events. The response has `Content-Type: text/event-stream`; each event is a line `data: <text>` followed by a blank line. Ours also ends with `data: [DONE]`, as the OpenAI API does.
- **Thread, queue.** A thread is a stream of execution inside one process; a `queue.Queue` is the one structure here that threads may share safely: `put` from one, `get` from another.
- **Liveness and readiness.** *Alive*: the process is running and its engine thread has not died. *Ready*: it should be sent traffic. A model that takes minutes to load is alive and not ready; an orchestrator that restarts anything not ready would kill it before it finished loading.
- **Back-pressure.** Telling callers to slow down instead of absorbing work you cannot finish: `429 Too Many Requests` (the queue is full) and `503 Service Unavailable` (the server is not accepting), both with `Retry-After: <seconds>`.
- **Drain.** Stop accepting, finish what is running, leave. Used on SIGTERM (the signal a process manager sends before killing).
- **Counter, gauge, histogram.** A counter only goes up (requests served); a gauge is a number *now* (queue depth); a histogram is counts in fixed buckets, each bucket counting the observations *less than or equal to* its edge. See the math doc, Part 1.
- **Closed loop, open loop.** Closed: a fixed number of clients, each sending its next request when the last one is answered. Open: requests arrive on a schedule regardless of completions (journal [048](048-the-benchmark-harness-and-the-baseline.md)).

## How it works

```mermaid
flowchart LR
    C[client] -->|POST /v1/completions| H[handler thread]
    H -->|parse, validate, tokenize| H
    H -->|"_Submit(ids, params)"| I[(inbox queue)]
    I --> E["ENGINE THREAD<br/>add_request / cancel / step<br/>owns Engine, pool, model"]
    E -->|Event per token| Q[(per-request queue)]
    Q --> H2[same handler thread]
    H2 -->|"data: {...}"| C
    H2 -.->|socket closed: cancel| I
    E --> M[(metrics registry)]
    S[GET /metrics] --> M
```

**One engine thread.** The scheduler, block pool, prefix cache, random generators and model have no locks. The server *builds the engine in the engine thread* (it is handed a factory, not an engine), so nothing else ever holds a reference to it, and every request is a message. Admission (`add_request`, which raises `QueueFull`) runs in that thread between two
steps; the handler waits for "admitted", "queue full" or "invalid". The alternative, a lock around every engine call, would serialise the same work and make each handler wait on the forward pass.

**The request path.** A handler reads the body (at most 1 MiB), validates it against the documented subset ([`COMPLETIONS_SUBSET`](../../qwenmoe/infer/server.py)): a prompt that is a string or a list of token ids, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream`, with `top_k`, `min_p` and `repetition_penalty` as extensions; anything else is a 400, and so are a token id outside the vocabulary
(it would crash the engine thread) and a prompt with no room under `max_seq_len`. `temperature` defaults to 0, not OpenAI's 1, so that a request is deterministic unless it asks otherwise. The handler tokenizes text (outside the engine thread), submits, and drains its queue: a streaming response writes one SSE event per event with new text and a last chunk carrying `finish_reason`; a non-streaming one collects the text and answers once with a `usage` block.

**Disconnects.** A write to a closed socket raises, which covers a stream. A non-streaming request writes nothing until the end, so the handler also *looks*: every 0.1 s it checks whether its socket is readable with nothing to read (end of file). Either way it sends `cancel` and the engine frees the request's blocks at the start of its next iteration.

**Readiness and drain.** The socket is bound before the model loads, so `/healthz` answers while `/readyz` says `loading`. Ready means: the model is loaded, **one warm-up request has run through the real path** (the first forward pays one-time costs the first user should not), and the loop is running. `drain()` takes the one lock that also guards the in-flight count, so a request is either refused or counted: drain cannot conclude
"nothing in flight" while a handler sits between its check and its submit (a test hammers that gate). It waits for in-flight requests up to `drain_grace_s`, cancels the rest (they finish `cancelled`, and their streams end properly), and stops.

**Metrics.** Queue depth, running requests, KV blocks used and total, prefix-cache token hit rate, in-flight HTTP requests and readiness as gauges; requests by outcome (`completed`, `cancelled`, `timeout`), rejections by reason (`queue_full`, `draining`, `not_ready`, `engine_failed`), preemptions, tokens and HTTP responses by path and code as counters; time to first token, time per output token and end-to-end time as histograms on fixed documented grids
(`TTFT_BUCKETS`, `TPOT_BUCKETS`, `E2E_BUCKETS`; math doc Part 2: the widest gap between neighbouring edges is a factor of 3, 2.5 and 3, which bounds the relative error of any quantile read from them). The warm-up request is in no counter.

## Part A — what it costs (our 300M MoE, MPS, MEASURED)

[`scripts/bench_server.py`](../../scripts/bench_server.py) runs the same closed-loop workload (64-token prompts, 32 output tokens, 24 requests of which 4 warm up, real text from the corpus) four ways, each row differing from the one above by one thing:

| system | what it adds |
|---|---|
| `inproc-ids` | the engine in this process, token ids in and out |
| `inproc-text` | a tokenizer on the engine: incremental detokenization |
| `http` | `POST /v1/completions` from a **separate client process** (so client threads do not share the server's interpreter lock) |
| `http-stream` | `stream: true`: a socket write and a client read per token |

Output tokens per second, three runs (`runs/infer_bench/server/ours.json`, `ours_run2.json`, `ours_run3.json`; git-ignored):

| clients | `inproc-ids` | `inproc-text` | `http` | `http-stream` |
|---|---|---|---|---|
| 1 | 29.3, 29.4, 29.5 | 25.6, 29.5, 29.6 | 29.2, 29.5, 29.6 | 29.5, 29.3, 29.6 |
| 4 | 83.2, 83.6, 81.6 | 85.2, 85.2, 80.2 | 73.7, 72.1, 71.8 | 73.4, 76.2, 76.9 |

- **One client: nothing to see.** The one low cell (25.6) did not repeat. Time to first token is 0.070-0.079 s in every row. Detokenization and HTTP are below what this laptop can resolve.
- **Four clients: HTTP costs about a tenth** (×0.89, ×0.86 and ×0.88 against `inproc-ids` run by run for `http`; ×0.88, ×0.91, ×0.94 for streaming). Time to first token over HTTP streaming is 0.21 s against 0.12 s.
- **Part of it is the batch.** A fourth run, with the engine's per-iteration records collected, had the engine average **3.85 running requests over HTTP against 4.00 in process** (200 iterations against 192): a client's next request reaches the engine a moment after its last response, and the engine only looks at its inbox between steps, so a slot idles for part of a step. That run was on a loaded laptop (throughputs 81.9 / 75.0 / 67.9 / 64.4), so I use it for the batch size only. 3.85 of 4 is 4% fewer rows per iteration: **about 4 of the roughly 10 points**.
- **The rest I did not isolate.** Candidates: the handler and engine threads taking turns on the interpreter lock (a token is one queue hand-off to a waiting thread, times four), the client process competing for cores with an engine that is mostly waiting on the GPU, and the inbox being checked once per step. I did not test any of them. `inproc-text` shows no cost (and a TTFT 27 ms *lower* than `inproc-ids` at four clients in all three runs, which I also cannot explain).

**The floor** (`--floor-only`, a tiny model on CPU so that the model costs about 1 ms; `runs/infer_bench/server/tiny_floor.json`): `GET /healthz` 0.12 ms (p50); a one-token completion over HTTP 1.57 ms against 1.77 ms in process (so the HTTP request adds no measurable time; the difference is inside the spread); a 64-token completion 53.3 ms against 51.5 in process, and the streamed one 56.2 ms. Per token that is **+0.03 ms non-streaming and +0.08 ms streaming**, which is the size of the
noise in these medians. On the 300M model the same floor reads 0.17 ms per request and about 0 per streamed token against a 32 ms step. The conclusion that survives: the framing and the sockets cost well under a millisecond per request and per token here; the four-client gap is a queueing effect between the engine and its callers, not bytes.

**On the wire** (math doc Part 4): one SSE event with one character of text is 158 bytes (6 for `data: `, 149 of JSON envelope, 1 of text, 2 for the blank line), so framing is about 157 times the content at one character per token. At 30 tokens a second that is under 5 kB/s per stream.

## Part B — Qwen3-1.7B

Not run through HTTP. The server takes any `Engine` that has a tokenizer, and `scripts/serve.py --hf-dir` builds one from the Qwen3 loader exactly as `bench_engine.py` does, but I did not benchmark it: the question here is about the layer in front of the engine, which does not know what model is behind it, and the 300M numbers above already show the layer's cost is not in the model.

## What went wrong along the way

- **My non-streaming disconnect test failed, and it was right.** The handler looked for a closed socket only when its queue was empty (`queue.Empty` after 0.1 s). A request that makes a token every 30 ms never leaves the queue empty for 0.1 s, so the check never ran, and a non-streaming request writes nothing, so nothing else noticed. The check now runs on a clock. This is a bug a code review would have waved through.
- **My tests were hanging up on nothing.** `HTTPConnection.close()` does not close the socket while the response object (which streams) still holds its own reference. The server saw a live client and nothing aborted. The test helper shuts the socket down explicitly.
- **My tiny test model had a context of 32 tokens**, so "a request that is still running when the test acts on it" ended by context first (the first run of the disconnect tests saw requests *finish*). A 128-token model fixed it, and it added a requirement: `max_num_batched_tokens` must cover a full sequence. A request cut off by the context window reports `length`, with a test.
- **A mutant survived**: a crashed engine was still answered 503, through a different route (a failed admission instead of the gate). Externally identical. The test now asserts the rejection reason counter.
- **My first prediction of a queued request's wait was 27% low in every run.** I predicted with the 40 ms sleep in the runner; an iteration is the sleep plus the forward, scheduling and queue hand-offs (50-55 ms). Systematic error is information. Predicting from the measured iteration time lands within 4%.
- **My mutation run left a planted bug in the file** when I killed it half-way (the restore was in a `finally` that a kill skips). I caught it because the next run's assertion on the original text failed, then restored it and checked every original line was back. The script restores on SIGTERM now.
- **A first benchmark launch failed twice**: the client process was handed the concurrency list the parent had parsed, and the floor run encoded a corpus with a character tokenizer that had not seen it.
- **One wrong grid**: my first end-to-end bucket grid went from 0.01 to 0.05, a factor of 5; the scan of the grid constants in the verify script showed it and an edge was added.

## Tests

- [`tests/test_server.py`](../../tests/test_server.py): **51 tests**, every one over a real socket to an in-process server with a tiny model (ephemeral port), the oracle being `generate()`:
  complete and streamed responses equal `generate()` (six clients at once each get their own), SSE framing and incremental delivery, stop strings, seeded sampling, token-id prompts, the context-limited finish; 18 invalid or unsupported bodies each get a 400 and never reach the engine; malformed JSON, wrong routes, an oversized body;
  a mid-stream disconnect, a non-streaming disconnect and a queued disconnect each free their blocks and count as cancelled; a full queue answers 429 with `Retry-After` and the other requests finish correctly; the request timeout; readiness false until the warm-up runs while liveness is true; an engine with no tokenizer fails loudly; a crash is reported and refuses work;
  drain finishes in-flight requests, rejects new ones and cancels the rest after the grace period, and a hammer on the gate; the metrics text parses, histograms are cumulative and their `+Inf` equals the count, every grid is the documented one, the gauges move; the registry renders the exact Prometheus text (including escaping), rejects misuse, assigns on `<=`, and is exact under concurrent increments;
  and a real `scripts/serve.py` process drains on SIGTERM.
- [`tests/test_site_inference.py`](../../tests/test_site_inference.py): the lesson calculators replayed against the Python (bucket counts and quantiles against the real registry, the widest ratio, the queued-request wait against the engine with a stub runner and a clock).
- [`tests/test_infer_config.py`](../../tests/test_infer_config.py): the five `ServeConfig` fields moved from the "task 18" ledger to a reachability test; with no flag the defaults are unchanged.
- **Mutation check:** 25 planted bugs (never look for a closed socket, a disconnect that never cancels, the starved check, no `Retry-After`, a full queue answered 503, a drain that still admits or does not wait or never cancels, readiness ignoring a drain or the warm-up, no `[DONE]`, the last event's text dropped, a leaking in-flight gauge or request table, a TTFT not measured from arrival, `request_timeout_s` not passed, out-of-range token ids reaching the engine, preemptions not counted, a context finish reported as `stop`, a crashed engine still admitting, non-cumulative or `<` buckets, a sum that never grows, a counter that goes down, unescaped labels): **25 of 25 caught**, 24 on the first pass.
- Suite: 1,526 passed, 2 skipped (was 1,466 + 2).

## Limits

- **One engine, one process, no TLS, no authentication, no per-client fairness.** An exception inside `engine.step()` stops the engine thread and fails every in-flight request: there is no per-request isolation. A supervisor should restart the process; `/healthz` reports the failure.
- **Bodies are `Content-Length` only** (no chunked uploads) and at most 1 MiB. Handlers are one thread each, so connections are bounded by threads, not by the engine's queue.
- **The documented subset is small**: no `n > 1`, log-probabilities, `echo`, `best_of`, logit bias, batched prompts, or chat endpoint.
- **What is not measured:** a kill (as opposed to a drain) of a replica under load: the streams just end without `[DONE]`, which I did not test; a load balancer in front; more than four clients; the server on Qwen3; any machine but this laptop. The four-client gap is only about 40% explained.
- **The benchmark client is Python** (`http.client`, threads, a separate process), so its own overhead is inside every HTTP number.
- A `Retry-After` of a fixed second is a policy, not an estimate; the queue-wait arithmetic (math doc Part 5) says what a better one would be (iterations ahead times the iteration time) but nothing here uses it.

## Questions that might come to mind

**Why a thread, and not asyncio?** `AsyncEngine` (journal [058](058-sampling-and-streaming.md)) runs `step()` on the event loop, so a forward pass blocks every other coroutine for its duration, including the ones writing sockets. With a thread per handler and one engine thread, a slow client blocks only its own handler.

**Why does the engine thread build the engine?** So no other thread ever holds a reference to it. The invariant "only this thread touches engine state" is then true by construction rather than by discipline.

**Why is the warm-up request not counted in the metrics?** It is not a user request: counting it would put two tokens and a request in every server's totals, and its TTFT (the slowest of the server's life) in the histogram.

**Why 429 for a full queue and 503 for draining?** 429 says "you are sending too much, back off"; 503 says "I am not available". Both carry `Retry-After`, and both are things a load balancer or client can act on without parsing a body.

**Why does `/readyz` go false during a drain?** So the balancer stops sending new requests to a replica that is leaving, while the requests it already holds finish.

**Does the 10% mean HTTP is expensive?** Not in bytes or per-token time (well under a millisecond here). It means a closed-loop client that must wait for a response before sending its next request leaves a slot idle between them, and the engine admits only between steps. An open-loop client would not show that gap in the same way; I did not test one.

## Sources

- Prometheus, [*Histograms and summaries*](https://prometheus.io/docs/practices/histograms/): cumulative buckets, `histogram_quantile`, aggregation across instances.
- WHATWG HTML Living Standard, [*Server-sent events*](https://html.spec.whatwg.org/multipage/server-sent-events.html).
- RFC 6585 §4 (`429`) and RFC 9110 §10.2.3 (`Retry-After`); MDN, [`Retry-After`](https://developer.mozilla.org/docs/Web/HTTP/Headers/Retry-After).
- J. D. C. Little, *A Proof for the Queuing Formula: L = λW*, Operations Research 9(3), 1961.
- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (2023): the engine this surface sits in front of, as in vLLM's OpenAI-compatible server.
