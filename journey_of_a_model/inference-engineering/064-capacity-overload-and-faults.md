# 064 — Capacity, overload and faults: from a measured curve to a replica count, and what the server does when things go wrong

**Type:** implementation + experiment (task 23 of `.kiro/specs/inference-engineering/`; follow-up to [063](063-the-serving-surface.md)). Tasks 19–22 need a rented GPU and were skipped, not forgotten. · **Date:** 2026-11-27

> **Full derivation:** [`docs/math/inference-engineering/064-capacity-overload-and-faults.md`](../../docs/math/inference-engineering/064-capacity-overload-and-faults.md): the sustainable rate from a latency curve, replicas for $N$ users (the response-time law), Little's law for what is in flight, the refusals, a bounded queue and a prediction about it that was wrong, what a kernel buffer absorbs from a client that never reads, and the fault table.
> Reproduced by [`verify_064_capacity.py`](../../docs/math/inference-engineering/verify_064_capacity.py).
> **Try it:** step 23 of [the inference course](../../site/inference/23-capacity-and-faults.html) has a calculator that walks a latency curve to its sustainable rate and turns users into replicas.
> **Operate it:** [`docs/runbook-inference-serving.md`](../../docs/runbook-inference-serving.md); **deploy it:** [`deploy/`](../../deploy/) (run on a local minikube with a CPU test image; never on a GPU or a multi-node cluster; [`deploy/verify_minikube.py`](../../deploy/verify_minikube.py) reproduces it).

## TL;DR

- **The question.** "How many GPUs for thousands of users?" should be arithmetic on numbers I measured and numbers I chose, and the server should have a defined state after each way of being broken. Build the arithmetic, break the server on purpose five ways, and write down what happened.
- **What was built.** [`capacity.py`](../../qwenmoe/infer/capacity.py) (a curve, an SLO and a target in; replicas and every assumption out; **it refuses** rather than extrapolate), [`loadtest.py`](../../qwenmoe/infer/loadtest.py) (an open-loop HTTP generator and fault injectors), [`scripts/load_test.py`](../../scripts/load_test.py) and [`scripts/capacity_plan.py`](../../scripts/capacity_plan.py); three off-by-default `ServeConfig` knobs, a **watchdog** (`stall_timeout_s`), a **socket timeout** (`socket_timeout_s`, was hard-coded 60) and a **send-buffer cap** (`send_buffer_bytes`); a Dockerfile, Kubernetes manifests, alert rules and a runbook.
- **The capacity result (measured, one loaded laptop, MPS, our 300M model, open-loop Poisson over HTTP, 110 requests behind each p99).** With the SLO p99 TTFT ≤ 2 s and p99 TPOT ≤ 0.12 s, one replica is inside at 1.246 req/s and outside at 2.492; the knee is between them and is not interpolated. Goodput saturates at about 3.0–3.3 req/s. For **3,000 users with 20 s think time** the plan is **151 replicas, labelled estimated** (130.1 req/s, 70% utilisation cap, one spare). That is the arithmetic of a laptop's curve: the structure carries to a GPU, the figure does not.
- **Overload (measured).** At 5.19 req/s (past the ceiling), a queue bound of 1000 gave p99 TTFT of **15.9 s** for admitted requests; bounds of 8, 4 and 2 gave **3.06, 2.52 and 2.15 s**, with 25%, 28% and 31% of requests answered `429` and **goodput not lower** (3.28 against 2.80 req/s). **No bound got the tail inside the 2 s SLO**, so requirement 13.2 is only partly met. **My prediction for queue lengths 4 and 2 (1.84 and 1.23 s) was wrong by 37% and 75%**, and a hypothesis about why (long prefill iterations) was tested with chunked prefill and **not supported**. The floor is unexplained.
- **Faults (measured on the 300M model; each end state read from the block pool).** A wedged engine step was invisible to `/healthz` (200 for the whole 4 s) until the watchdog existed; then it was 500/503 and recovered when the step returned. A killed engine thread failed all four in-flight streams within 0.92 s and refused new requests in 2 ms; recovery is a process restart. A 20-block pool with eight requests caused 11 preemptions and every request still finished correctly. A request past its 1 s deadline ended at 1.03 s without harming its neighbour. **A client that never reads did not reproduce on the 300M model**: the kernel absorbed the whole stream.
- **A finding about the kernel:** writing one event every 3 ms to a client that never reads, the default send buffer absorbed **463,730 bytes before the write blocked (11 s)**; capped at 4 KB it blocked after 6,320 bytes (0.15 s). Without the cap, an OS autotuning limit decides how long a dead client holds KV blocks.
- **On a cluster (minikube, one node, a CPU test image; see "The manifests on a cluster").** A rolling update with four streams in flight finished all four and answered all 55 short requests, never below 3 ready pods; the same with a 1 s drain grace cut all four, so the test can see a drop. Deleting a pod waited for its streams. A disruption budget refused the second eviction. **It found a manifest flaw:** a frozen process was restarted only after **124.1 s**, because a liveness kill got the pod's 90 s drain grace; a probe-level `terminationGracePeriodSeconds: 10` made it **38.7 s**. The autoscaler could not be tested (no metrics adapter: `ScalingActive=False`). Unmeasured: anything on a GPU, more than one node, the `PrometheusRule`.
- **Tests:** 72 new (26 in `test_capacity.py`, 13 in `test_faults.py`, 15 in `test_deploy_manifests.py`, 6 in `test_infer_config.py`, 12 parity tests in `test_site_inference.py`); 32 of 32 planted bugs caught (the last three: the missing README copy in the Dockerfile, no probe grace, a probe grace as long as the drain grace); suite **1,598 passed, 2 skipped** (was 1,526 + 2).

## The question

Task 18 made the engine a service. A service has two further properties that are easy to claim and hard to have. It has a *size*: how many of them carry how much load. And it has *failure modes*: for each way it can break, what a client sees, what the operator sees, and whether the memory comes back. This entry puts a number on the first, from a curve I measured, and a table on the second, from faults I injected.

## Terms

- **Offered load, goodput.** Offered load is the arrival rate $\lambda$ the clients try; goodput is the rate of requests that finished and were useful. They agree until the server saturates, then goodput flattens while offered load keeps going.
- **Open loop, closed loop.** An open-loop client sends at instants that do not depend on answers (Poisson arrivals here); a closed-loop client waits for each answer before sending the next, so it slows with the server and can never overload it. Only open loop shows a queue growing.
- **SLO.** A service-level objective: here, p99 TTFT ≤ 2 s and p99 TPOT ≤ 0.12 s (the same bounds as the task-10 engine curves). A policy, chosen before looking.
- **Knee.** The offered rate at which latency stops being flat and starts to climb. The *sustainable rate* is the last measured point before it.
- **Little's law.** $L=\lambda W$: the mean number of requests in a system is the arrival rate times the mean time each spends there. It gives the in-flight count per replica and, rearranged, the users-to-rate law $\lambda=N/(Z+R)$.
- **Back-pressure, shedding.** Refusing work early (here `429`) rather than queueing it, so the work already admitted stays within its latency budget.
- **Liveness, readiness, startup probe.** Liveness asks "is this process worth keeping?" (failing restarts it); readiness asks "should traffic come here now?" (failing only removes it from the Service's endpoints); a startup probe holds the other two off while a slow start completes.
- **Watchdog.** A timer that notices something has stopped making progress. Here: the engine loop stamps a heartbeat each iteration; if the stamp goes stale for `stall_timeout_s`, liveness fails.
- **Runbook.** The page an on-call person reads: symptom, which dashboard shows it, which alert fires, first action.

## How it works

```mermaid
flowchart TB
  subgraph measure["measure (scripts/load_test.py)"]
    S["sweep: open-loop Poisson at 6 rates<br/>server in its own process"] --> C["curve: p99 TTFT, p99 TPOT, mean W per rate"]
    O["overload: one rate past the ceiling,<br/>max_queue varied"]
    F["faults: kill, wedge, deadline,<br/>out-of-blocks, never-reads"]
  end
  C --> P["capacity_plan.py<br/>(capacity.py)"]
  P -->|"refuses: no point inside the SLO,<br/>or a different mix"| R["no number"]
  P --> E["replicas, ESTIMATED,<br/>assumptions listed"]
  O --> Q["the admission bound (--max-queue)"]
  F --> RB["runbook + alerts"]
  E --> D["deploy/k8s: replicas, HPA on queue depth"]
  Q --> D
  RB --> D
```

**The capacity arithmetic** ([`capacity.py`](../../qwenmoe/infer/capacity.py), derived in the math doc). Walk the curve from the lowest rate; the sustainable rate $\mu_{\text{sus}}$ is the last point of the unbroken run inside the SLO (a later point that comes back inside is ignored). A target of $N$ users thinking $Z$ seconds with response time $R$ is $\lambda=N/(Z+R)$; replicas are $\lceil\lambda/(u\,\mu_{\text{sus}})\rceil+s$ for a utilisation cap $u$ and $s$ spares. The result is labelled *estimated* unless a load test of the fleet at that scale backs it. It raises `ExtrapolationError` instead of answering when no measured point is inside the SLO or the request mix differs (unless a rescale by output tokens is requested, and then the plan says so).

**Three server knobs, each defaulting to the task-18 behaviour** ([`config.py`](../../qwenmoe/config.py)):

| knob | default | what it fixes |
|---|---|---|
| `stall_timeout_s` | `None` (off) | an engine thread alive but wedged in a step: `/healthz` 500 `engine_stalled`, `/readyz` 503, new requests 503; only judged once ready |
| `socket_timeout_s` | 60 (was a literal) | a client that stops reading: the blocked write fails after this long and cancels the request |
| `send_buffer_bytes` | `None` (OS) | how much the kernel buffers for such a client (`SO_SNDBUF`) |

## Part A — what was measured (our 300M MoE, MPS)

All of it on one laptop that other people were logged into (load average 3.5–4.9 during the runs), so timings carry noise; the shapes are robust, the third digit is not.

**The curve.** [`scripts/load_test.py sweep`](../../scripts/load_test.py): the server as a separate `scripts/serve.py` process (a client thread in the server's process would fight the engine thread for the interpreter lock), 16 slots, 256 blocks of 16, `max_queue` 128, open-loop Poisson, 120 requests per rate with the first 10 discarded, streamed so TTFT is the first event.

| offered (req/s) | p99 TTFT (s) | p99 TPOT (s) | mean $W$ (s) | goodput | peak queue | inside SLO |
|---|---|---|---|---|---|---|
| 0.62 | 0.423 | 0.0867 | 2.51 | 0.61 | 0 | yes |
| 1.25 | 0.538 | 0.0893 | 3.06 | 1.21 | 0 | yes |
| 2.49 | 2.723 | 0.1273 | 5.76 | 2.34 | 7 | **no** |
| 3.74 | 4.965 | 0.1200 | 7.21 | 3.03 | 18 | no |
| 4.98 | 9.820 | 0.1043 | 9.70 | 3.27 | 36 | no |
| 6.23 | 15.895 | 0.1190 | 13.74 | 3.09 | 56 | no |

The first run of the 1.25 point read p99 TPOT 0.135 and mean $W$ 4.16 s, outside the SLO at the lowest rate. I had been running a socket experiment and the test suite at the same time. I re-ran the two low rates with nothing else running (the second table above) and excluded the contaminated point from the curve, keeping it in `sweep.json` and saying so in `curve.json`. I only trust the clean one because the contaminated one is explained by something I did; had it been unexplained I would have kept both.

**The plan.** `capacity_plan.py --users 3000 --think-s 20 --utilization-cap 0.7 --spare 1` on that curve: sustainable 1.246 req/s (knee between 1.246 and 2.492), $\lambda=3000/(20+3.062)=130.1$ req/s, 0.872 req/s per replica, $\lceil149.1\rceil+1=$ **151 replicas, estimated**, 2.67 requests in flight per replica. With an SLO of 0.1 s it exits 2 with `REFUSED`; with a different mix it exits 2 with `REFUSED`.

**Overload.** The same server at 5.19 req/s, only `--max-queue` differing (math doc 064, Part 4):

| `max_queue` | admitted | `429` | p99 TTFT (s) | p50 TTFT (s) | goodput |
|---|---|---|---|---|---|
| 1000 | 110 | 0 | 15.945 | 11.035 | 2.80 |
| 8 | 83 | 27 | 3.058 | 1.109 | 3.28 |
| 4 | 79 | 31 | 2.519 | 0.345 | 3.15 |
| 2 | 76 | 34 | 2.148 | 0.247 | 3.14 |

Every `429` carried `Retry-After: 1`; the server's peak queue equalled the bound. **The bound is what keeps the wait finite, and no bound I tried met the SLO.** I predicted 1.84 s for a bound of 4 and 1.23 s for 2 (a request admitted behind $Q$ others waits $Q/\mu$, constant fitted on the bound of 8); the measurements were 2.52 and 2.15. The hypothesis that the floor was one long iteration of simultaneous prefills was tested with chunked prefill at a bound of 4: p99 2.543 s against 2.519 s, no change. **The cause is not isolated.** The tail fell from 3.06 s (bound 8) to 2.52 s (4) to 2.15 s (2) while the shed count rose from 27 to 31 to 34; the manifest sets `--max-queue=4` as a judgment between them, and says to re-derive it on the real GPU.

**Faults** ([`scripts/load_test.py faults`](../../scripts/load_test.py), 300M model, each against a fresh server, end state read from the pool):

| fault | what a client saw | end state |
|---|---|---|
| engine thread dies (exception on step 7) | all 4 in-flight streams got an error event at 0.92 s (5–6 events each first); a new request got **503 in 2 ms** with `Retry-After`; `/healthz` 500 `engine_failed`, `/readyz` 503 | no handler left in flight; **pool abandoned with the process**; recovery is a restart (this ran an in-process server; `serve.py` itself exits with code 1 as soon as it sees the dead engine, so it does not wait for a liveness probe, which an earlier version of the runbook wrongly implied) |
| a step wedged 4 s, no watchdog | `/healthz` 200 and `/readyz` 200 throughout; a new request got **no answer within 10 s** | recovers when released; pool 256/256 free |
| the same, `stall_timeout_s=2` | `/healthz` 500 `engine_stalled`, `/readyz` 503, new request 503 | recovers when released; pool 256/256 free |
| a request with a 1 s deadline | ended at 1.03 s with `finish_reason: timeout` after 19 events; a short request beside it finished normally | pool 256/256 free |
| 8 requests into a 20-block pool | all 8 `200`/`length`; **11 preemptions** | pool 20/20 free |
| a client that never reads | **not reproduced**: 192 events (≈30 KB) fit in the kernel buffer even with `send_buffer_bytes=4096`, the request completed normally | pool 256/256 free |

The last row is a measurement of the experiment's limit, not of the fault. The behaviour was shown only on the tiny test model, whose 4096-token context lets a stream exceed the buffer: the stalled writer was cancelled after the socket timeout and the engine stopped generating (`tests/test_faults.py`). The raw-socket measurement above is what explains the gap.

## The manifests on a cluster

*(Added later the same day. The rest of this entry was written when no pod had been run.)*

**Setup.** minikube v1.38 on this laptop, Kubernetes 1.34.0, one node inside Docker Desktop. [`deploy/verify_minikube.py`](../../deploy/verify_minikube.py) applies the committed `deploy/k8s/` files to a throwaway namespace and refuses any API server that is not on localhost (the default context here is a production cluster; every call names `--context`). Patched, because a laptop cannot provide them: the image ([`Dockerfile.cputest`](../../deploy/Dockerfile.cputest): same code, user and entrypoint, CPU torch, 1.3 GB), `--device=cpu`, the resources (no GPU), a hostPath volume with a tiny checkpoint (d_model 384, 8 layers) and `OMP_NUM_THREADS=1`. Probes, preStop, grace periods, rollout strategy, the other serving flags, the replica count (3), the Service and the disruption budget are the committed ones. Numbers: `runs/infer_bench/capacity/k8s*.json` (git-ignored). **This says what Kubernetes does with these manifests and this server; it says nothing about CUDA, GPU memory or speed.**

| scenario | what happened |
|---|---|
| first rollout | 3 pods ready in 5.8 s, 0 restarts |
| rolling update, 4 streams of 1,900 tokens in flight plus a short request every second | **4/4 streams finished** (36.6–40.0 s each, longer than the 19.4 s rollout, so each was running when its pod was told to stop); **55/55** short requests 200; never fewer than 3 ready endpoints; each old pod logged `finished_within_grace: True` |
| control: the same with `--drain-grace-s=1` | **4/4 streams cut** (`cancelled`, after 828–1,773 of 1,900 tokens); the old pods logged 2, 1 and 1 requests aborted; short requests still 55/55 |
| delete a pod, 6 streams in flight | **6/6 finished**; the delete took 31.3 s because the pod waited for its streams |
| freeze a whole process (`SIGSTOP` from the node), **before the fix** | left the endpoints after 3.3 s; **restarted after 124.1 s**, ready again at 127.4 s |
| the same **after** the probe-level grace of 10 s | left the endpoints after 3.3 s; **restarted after 38.7 s**, ready at 44.3 s; events: 3 liveness failures, then `failed liveness probe, will be restarted` |
| two evictions in a row | the first accepted, the next two refused: `would violate the pod's disruption budget` |
| the autoscaler | `ScalingActive=False`, cannot fetch `qwenmoe_queue_depth`: no custom-metrics adapter. **Autoscaling is untested** |

**The flaw, and why 124 s.** Liveness needs 3 failures at 10 s intervals (30 s). The kubelet then stops the container as it would any other: the preStop hook, `SIGTERM`, and up to the pod's `terminationGracePeriodSeconds` before `SIGKILL`. That 90 s is sized for a healthy pod draining streams; a frozen process ignores `SIGTERM`, so the whole of it was spent waiting for nothing: 30 + 90 ≈ 124 s. The liveness and startup probes now carry their own grace of 10 s (30 + 10 ≈ 39 s measured). A test pins it. A wedged *engine* is the same case with a longer lead-in: the 30 s watchdog, then liveness.

**A frozen process is not a wedged engine step.** `SIGSTOP` stops every thread, so `/healthz` times out; a wedged step answers 500. Both fail the same probe, but only the first was produced on the cluster; the second is covered by the tests and the 300M experiment above.

**What the first two runs of the script got wrong** (my bugs, kept in `k8s_run1*`). I patched the Deployment to 2 replicas; the autoscaler's `minReplicas: 3` rightly scaled it to 3 and the script waited for 2 for ever. Then, with torch using every core in each of three pods, a token took 214 ms on an idle pod and about 2.6 s under load: streams sized on an idle calibration ran for two minutes, three were cut by the drain grace and one by the 120 s request timeout. That is the configured behaviour and says nothing about streams that fit. With one torch thread per pod (first rollout 5.8 s against 35.7 s) and a calibration taken under the test's own load, a token took 10.7 ms. For a CPU deployment of this server the thread count is a setting to make; on a GPU it is not the same question.

## What went wrong along the way

- **I contaminated a measurement** by running other things during the first sweep point. It read as a failure of the SLO at the lowest rate; the clean rerun did not. Lesson: while a timing run is going, run nothing.
- **My overload test shed almost everything.** At 400 req/s all 48 requests arrived in 0.12 s, so 5 were admitted and 43 refused; the test was a burst, not an overload. At 80 req/s it measured what its name said.
- **The never-reads test passed nothing at first**: the 3,000-token stream completed normally, because the kernel buffered all of it. That sent me to measure the buffer, found the 463,730-byte figure and the autotuning effect, and added the `send_buffer_bytes` knob so the bound is the server's and not the OS's.
- **A wrong prediction about the queue** (above), and a hypothesis I could have defended and was wrong about. The measurements are in; the cause is open.
- **A `--serve-args` flag that never ran**: argparse treated `--chunked-prefill` as its own option, the run exited with a usage error, and the monitor waiting on it timed out in silence. Now one quoted string.
- **`kubectl --dry-run=client` needs an API server.** The active context was a production cluster, so my first try used an empty kubeconfig to be certain nothing could be contacted, and failed to connect. You pointed out the manifests could be verified; the `minikube` context is local (127.0.0.1) and was stopped, so I started it and ran `--dry-run=server` against it with `--context minikube` on every command (four of five accepted; no CRD for the fifth). `minikube start` had switched the kubeconfig's current context; I put it back.
- **Building the image found a bug that `docker build --check` could not.** `pyproject.toml` names `README.md` as the readme and the Dockerfile never copied it, so the project install failed after about 50 minutes of dependency downloads (the lock file pulls the CUDA torch build, several GB). Fixed, with a test that every file the install reads and every wheel package is copied.
- **The first attempt at a cluster run filled the disk.** The 8.57 GB image, the failed first build's layers and the copy into minikube left 3.2 GB free of 460 GB; Docker Desktop's store returned I/O errors and four unrelated `test_watch_run.py` tests failed on their own free-disk floor. I stopped instead of pruning or resetting Docker, which holds other containers. With space freed (and a restart of the machine in between, which also cleared my scratch files) Docker recovered; I removed only my image and build cache and used a 1.3 GB CPU test image.

## Tests

[`tests/test_capacity.py`](../../tests/test_capacity.py) (26): every plan figure worked by hand in the test, the refusals, a point that comes back inside after a violation, inclusive bounds, rounding up with no spurious extra replica, more headroom never needing fewer replicas, the rescale. [`tests/test_faults.py`](../../tests/test_faults.py) (12): overload sheds with `429` and a bounded queue and bounded admitted latency, *and* the same load without the bound queues without limit; a dead engine thread; the watchdog on and off; the watchdog not judging a model that is still loading or one that is idle; a request past its deadline; an out-of-blocks burst whose answers equal the single-request oracle; a prompt that can never fit; a client that never reads. Each asserts the pool is empty and nothing is queued, running, tracked or streaming. [`tests/test_deploy_manifests.py`](../../tests/test_deploy_manifests.py) (14): the container args parse with `serve.py`'s own parser, every metric an alert or the autoscaler names exists on the real `/metrics` page, the three probes ask three different questions, the termination grace exceeds the preStop pause plus the drain grace, the startup window covers a slow load, autoscaling is not on CPU. Plus 8 in `test_infer_config.py` and 12 parity tests of the site calculator against the Python. **Mutation check:** 32 planted bugs (a violation that does not end the run, an exclusive SLO bound, round for ceil, a dropped spare, a users law without think time, an inverted rescale, an unchecked mix, no refusal, shedding counted as inside, an always-validated label, no utilisation cap; a watchdog that never fires or judges a loading model, a health or readiness endpoint that ignores a stall, a stalled engine that still admits, an ignored socket timeout or send-buffer cap, a zero heartbeat gauge; a p99 that is a p50 and a zero shed share; a changed default; seven broken manifests: rolling update, readiness threshold, termination grace, liveness path, an unknown flag, a missing metric, a dead runbook anchor; the Dockerfile with its README copy removed; and a liveness probe with no grace or with the pod's), all caught. One gap found before the run: nothing tested `summarize_http` directly, so a p99 that was a p50 would have passed; a direct test was added.

## Limits

- **One laptop, loaded, one model, one mix.** Nothing here speaks about a GPU or about any other request shape.
- **The cluster run is one node, CPU, a tiny model, minutes long.** Each scenario ran once (the frozen process once before and once after the fix). Nothing about node loss, a real load balancer, image pull time or a real model's load time.
- **The plan is an estimate.** The 151 assumes independent identical replicas, a free and perfectly balanced router, Poisson arrivals, a fixed mix and the stated think time. No multi-replica run was made.
- **No queue bound met the SLO**, and the floor is unexplained.
- **A replica kill (SIGKILL, node loss) was not tested**, only a dead engine thread and a drain; there is no per-request fault isolation.
- **Not measured on Linux:** the kernel-buffer behaviour. **Not exercised:** the `PrometheusRule` and autoscaling (the HPA needs a custom-metrics adapter whose rule is a sketch). The alert thresholds are starting points.
- **A request stuck inside a hung step has no deadline of its own**: the per-request timeout is enforced by the engine thread between steps. The watchdog and the restart are what end it.
- **Part B (Qwen3-1.7B) was not run** for this task.

## Questions that might come to mind

**Why is the sustainable rate not the knee?** The curve has points, not a function. The last measured point inside the SLO is a fact; anything between it and the first point outside is a guess. The plan uses the fact and reports the bracket.

**Why a utilisation cap of 0.7?** A policy, not a measurement: queues grow steeply near the knee, and the curve has nothing between 1.25 and 2.49. It is a parameter on the command line, and the math doc shows what it costs (151 against 105 replicas).

**Why does the watchdog only judge a ready server?** A model takes minutes to load and a watchdog that fired during the load would restart it forever. Loading is the startup probe's job.

**Why not retry a request after the engine dies?** The engine's state, including the request's KV blocks, died with it; and a request that crashed a step may crash the next one. A retry belongs to the client, which got an error event and a `503`.

## Sources

- Little, "A Proof for the Queuing Formula: $L=\lambda W$", *Operations Research* 9(3), 1961 — [doi:10.1287/opre.9.3.383](https://pubsonline.informs.org/doi/10.1287/opre.9.3.383).
- Schroeder, Wierman, Harchol-Balter, "Open Versus Closed: A Cautionary Tale", NSDI 2006 — [usenix.org](https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale).
- Google SRE book, [Handling Overload](https://sre.google/sre-book/handling-overload/) and [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/).
- Kubernetes, [Liveness, Readiness, and Startup Probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/).
