# Runbook: the inference server (`scripts/serve.py`)

> Inference spec task 23, Requirement 13.3; journal [064](../journey_of_a_model/inference-engineering/064-capacity-overload-and-faults.md).
> Every behaviour below was **measured** by `scripts/load_test.py faults` on one laptop (300M model, MPS) or asserted by
> `tests/test_faults.py`. The Kubernetes behaviour marked **(minikube)** was observed once on a one-node laptop cluster with a CPU test image
> and a tiny model ([`deploy/verify_minikube.py`](../deploy/verify_minikube.py), journal 064, "The manifests on a cluster"). It was **not** observed on a GPU, on more than
> one node or with a real model; the alert thresholds are **not measured**; the `PrometheusRule` and the autoscaler were not exercised.

## What the server is, in four sentences

One process, one **engine thread** that owns the model, the scheduler and the KV block pool, and one HTTP handler thread per
connection. Handlers never touch the engine; they pass messages through queues. So the failure modes are few: the engine thread
dies, the engine thread is alive but stuck, the queue is full, the KV pool is full, a client misbehaves. Each has one signature
below.

## The four endpoints you look at first

| Endpoint | Healthy | What a failure means |
|---|---|---|
| `GET /healthz` | 200 `{"status":"ok"}` | 500 `engine_failed` (the engine thread died) or 500 `engine_stalled` (alive, no progress for `--stall-timeout-s`). **Restart the process.** |
| `GET /readyz` | 200 `{"ready":true}` | 503 `loading` (still starting), `draining` (SIGTERM received), `engine_stalled`, `engine_failed`. **Stop sending traffic; do not restart for this alone.** |
| `GET /metrics` | Prometheus text | the series below |
| `POST /v1/completions` | 200 | 429 (queue full) and 503 (not accepting), both with `Retry-After`; 504 (request deadline); 400 (bad request) |

## Dashboards: the series that matter

| Series | Read it as |
|---|---|
| `qwenmoe_ready` | 1 when the replica should get traffic |
| `qwenmoe_engine_heartbeat_age_seconds` | seconds since the engine loop finished an iteration; ~0 when healthy (idle ticks count), **only grows if the loop is stuck** |
| `qwenmoe_queue_depth` | requests waiting for a slot (the autoscaling signal) |
| `qwenmoe_running_requests` | requests in the batch (bounded by `--max-num-seqs`) |
| `qwenmoe_kv_blocks_used` / `qwenmoe_kv_blocks_total` | KV-pool occupancy |
| `qwenmoe_preemptions_total` | evictions: a request thrown out of the KV cache and recomputed (rate > 0 means the pool is too small for the load) |
| `qwenmoe_rejected_requests_total{reason}` | `queue_full` (429), `draining`, `not_ready`, `engine_failed`, `engine_stalled` (503) |
| `qwenmoe_requests_total{outcome}` | `completed`, `timeout`, `cancelled` |
| `qwenmoe_ttft_seconds`, `_tpot_seconds`, `_e2e_seconds` | histograms on fixed buckets. **Compute fleet percentiles from merged buckets (`sum by (le)`), never by averaging per-replica percentiles** (math doc 063, Part 4) |
| `qwenmoe_http_in_flight_requests` | handlers currently serving a completion |

Alert rules for all of these: [`deploy/k8s/prometheus-rules.yaml`](../deploy/k8s/prometheus-rules.yaml). Each alert's `runbook`
annotation points at one section below.

## Symptoms and first actions

### Engine stalled

**Alert:** `QwenmoeEngineStalled`. **Signature:** `/healthz` 500 `engine_stalled`, `/readyz` 503, `engine_heartbeat_age_seconds`
growing, new completions get 503 `engine_stalled` at once, requests already inside hang with no tokens.

**Measured** ([faults.json](../runs/infer_bench/capacity/faults.json), not tracked): with a step wedged for 4 s and no watchdog,
`/healthz` and `/readyz` both still said 200 and a new request got **no answer at all** within the client's 10 s timeout. With
`--stall-timeout-s 2` the same wedge gave 500, 503, and an immediate 503 to the new request; releasing the step brought both probes
back to 200 with the pool empty. So the watchdog turns an invisible hang into a visible one.

**First actions:** (1) confirm the heartbeat age is growing and not just high once (a long prefill takes seconds: a stall timeout
below the longest legitimate step will false-alarm); (2) look at the accelerator (`nvidia-smi`: a hung kernel shows 100% utilisation
with no progress, an XID error means a fault); (3) the kubelet restarts the pod after the liveness window; if it keeps recurring on
one node, cordon the node. **Do not** raise `--stall-timeout-s` to silence it.

### Replica not ready

**Alert:** `QwenmoeNotReady` (not ready for 5 minutes). **Signature:** `/readyz` 503. Read the body: `loading` means the model is
still loading or warming up (normal for minutes, not for ever); `draining` means SIGTERM was received (a rollout or an eviction);
`engine_failed` means the engine thread died: see below.

**First actions:** `loading` for longer than the startup probe window (15 min in the manifest): check the weight volume mount and
the logs for the load error. `draining` that never ends: the pod's `terminationGracePeriodSeconds` kills it at 90 s; if it keeps
being draining, a rollout is stuck. `engine_failed`: next section.

### Engine thread died

**Signature:** `/healthz` 500 `engine_failed` with the exception text, `qwenmoe_ready` 0, every new completion 503 + `Retry-After`.
**Measured:** with an injected exception on the 7th step, all four in-flight streams ended within the same 0.92 s with an error
event naming the failure (none hung), a new request was answered 503 in 2 ms, `/healthz` 500, `/readyz` 503, and no handler was
left in flight. **The pool is not recoverable**: the engine and its blocks die with the thread, so recovery is a process restart.
Under [`scripts/serve.py`](../scripts/serve.py) the restart does **not** wait for a probe: the main loop sees the dead engine, closes the
server and exits with code 1, so the container restarts at once (the injected-fault measurement above ran the server inside the load
test's own process, which is why it could still be probed). The 500 from `/healthz` is what a supervisor of an embedded server would act on.
A repeating exit shows up as a rising restart count and `CrashLoopBackOff`.

**First actions:** read the exception from `/healthz` or the pod log. A CUDA out-of-memory or an `OutOfBlocks`/assertion points at a
sizing or a code bug; do not just restart in a loop. There is **no per-request fault isolation**: one request that crashes a step
takes every in-flight request with it, so find the request shape that did it before re-admitting traffic.

### Shedding (429)

**Alert:** `QwenmoeShedding` (more than 1% of completions answered 429 for 5 minutes). **Signature:** `rejected_requests_total{reason="queue_full"}`
rising, `queue_depth` pinned at `--max-queue`, admitted-request TTFT flat.

This is the system working: the bound is what keeps admitted latency inside the SLO (journal 064: the same overload with the queue
bounded at 8 against 1000). It means the fleet is at or past its knee. **First action:** scale out (the HPA does this on
`queue_depth`); check that clients honour `Retry-After` and back off with jitter, or the 429s become a retry storm.

### Queue deep

**Alert:** `QwenmoeQueueDeep` (average queue depth above 2 for 2 minutes). Precedes shedding. **First action:** scale out; if the HPA
already is, the limit is the new replicas' load time (minutes): check the startup times.

### KV cache full

**Alerts:** `QwenmoeKvCacheNearlyFull`, `QwenmoePreempting`. **Signature:** `kv_blocks_used / kv_blocks_total` near 1,
`preemptions_total` rate above 0. **Measured:** a pool of 20 blocks with eight requests at once produced 11 preemptions and all eight
requests still completed correctly with the pool back to 0 used; preemption costs *time* (the evicted request is recomputed), not
correctness. **First actions:** long outputs or long prompts are holding blocks: check the request mix against the one the plan was
made for; raise `--num-blocks` if memory allows, or lower `--max-num-seqs`; more replicas also helps.

### SLO burn

**Alert:** `QwenmoeTtftSloBurn` (fleet p99 TTFT above the SLO for 5 minutes). **First actions:** look at `queue_depth` and
`rejected_requests_total` first: a queue building means capacity (scale out); a flat queue with high TTFT means the *work per
request* grew (longer prompts: check `prompt_tokens_total / requests_total`); a single slow replica means a hot node or a stall.

### Stuck request

**Alert:** `QwenmoeTimeouts`. A request that outlives `--request-timeout-s` is aborted by the engine between steps: the client gets
504 (non-streaming) or `finish_reason: "timeout"` (streaming) and its blocks come back. **Measured:** a request given a 1 s deadline
ended at 1.03 s, a short request admitted beside it was unharmed, and the pool was empty afterwards. **Limit:** this deadline is
enforced *by the engine thread*, so it cannot fire if the thread is wedged inside a step: that is the stalled case above.

### A client that never reads

No alert (it costs one connection). A client that sends a streaming request and stops reading fills the kernel's send buffers;
then the handler's write blocks, the handler cannot notice a hang-up, and the request holds its KV blocks until the socket timeout
(`--socket-timeout-s`) turns the blocked write into a failure and so a cancel. **Measured, and the measurement's limit:** with the
tiny test model (4096 context, 3000 tokens, `--send-buffer-bytes 4096`) the stalled writer was cancelled after the socket timeout
and the engine stopped generating (`tests/test_faults.py`). With the 300M model (256-token context, so at most ~30 KB of events)
the kernel absorbed the whole stream even with the send buffer set to 4096 and the request simply completed and freed its blocks:
at that output size this fault is harmless. It becomes real with long outputs.

**How much the kernel absorbs, measured** (a raw loopback socket pair on this Mac, peer never reading, its receive buffer set to 1 KB,
158-byte events like an SSE event for one character): writing in a burst, the sender was blocked after **about 136 KB** (~860
events); writing one event every 3 ms, it was blocked only after **463,730 bytes (~2,900 events) and 11 s**, because the kernel
grows the send buffer while the writer trickles. With `SO_SNDBUF` capped at 4096 it was blocked after **6,320 bytes and 0.15 s**.
So without `--send-buffer-bytes` the OS, not the server, decides how long a dead client holds blocks, and a generation that
trickles (all of them) gets the large end. Linux was **not** measured here; the autotuning limits differ by OS and by
`net.ipv4.tcp_wmem`, so measure on the deployment OS before choosing a value.

## Deploying and rolling out

* **Probes** ([`deployment.yaml`](../deploy/k8s/deployment.yaml)): startup `/readyz` for up to 15 minutes; liveness `/healthz`; readiness `/readyz`.
  They differ on purpose: liveness failure **restarts** the pod, readiness failure only **removes it from traffic**.
* **Rolling update:** `maxUnavailable: 0, maxSurge: 1`; a new pod must pass `/readyz` before an old one is touched. On SIGTERM the old pod
  flips `/readyz` to 503 (leaves the endpoints), refuses new work with 503 + `Retry-After`, lets in-flight streams finish for
  `--drain-grace-s` (60 s), cancels the rest, and exits. `terminationGracePeriodSeconds` (90) must exceed preStop (5) + drain grace + margin.
  **Streams longer than the drain grace are cut mid-answer**; set the grace above the p99 end-to-end time.
* **Observed (minikube):** a rolling update with four streams in flight finished all four and answered all 55 short requests, with never fewer
  than 3 ready endpoints; the same with `--drain-grace-s=1` cut all four (`finish_reason: cancelled`). Deleting a pod waited 31 s for its streams.
  Two evictions in a row: the second was refused by the disruption budget.
* **How long a broken replica takes to be replaced (minikube).** A frozen process left the endpoints in 3.3 s and was restarted after **38.7 s**
  (3 liveness failures at 10 s, then the probe's own 10 s grace). Before the probe-level `terminationGracePeriodSeconds` it took **124.1 s**,
  because the kubelet gave it the pod's 90 s drain grace. A wedged engine step adds the watchdog's 30 s in front (derived, not observed on the cluster).
* **CPU deployments:** set the torch thread count (`OMP_NUM_THREADS`); three pods each using every core of one machine ran about 20 times slower (minikube).
* **Autoscaling** (not exercised: it needs a custom-metrics adapter; without one the HPA reports `ScalingActive=False`): on `qwenmoe_queue_depth` (average per pod), not CPU. Scale-up is immediate, scale-down waits 10 minutes, because a new replica takes minutes to load.
* **Capacity:** `scripts/capacity_plan.py` turns a measured sweep into a replica count and **labels it estimated** (journal 064).

## What is not covered here

No TLS, no authentication, no per-client fairness or rate limit, no request isolation, no multi-replica routing policy (a plain
Service load-balances connections, not load; a router that picks by `queue_depth` would be better and is not built), no
disaggregated prefill/decode. A node loss is not the same as a drain and was **not tested**; neither was a `SIGKILL` of a serving process.
