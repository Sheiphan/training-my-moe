# 048 — The benchmark harness and the baseline: how fast is today's `generate()`, honestly?

**Type:** tooling + experiment (task 3 of `.kiro/specs/inference-engineering/`; follow-up to [047](047-the-kv-budget-and-the-decode-roofline.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/048-percentiles-queues-and-the-baseline.md`](../../docs/math/inference-engineering/048-percentiles-queues-and-the-baseline.md) —
> percentiles, Lindley's queue recursion and the Pollaczek-Khinchine mean wait, derived and worked by hand, then the
> measured numbers. Every figure below is reproduced by
> [`verify_048_percentiles_queues_and_the_baseline.py`](../../docs/math/inference-engineering/verify_048_percentiles_queues_and_the_baseline.py).

## TL;DR

- New [`qwenmoe/infer/workload.py`](../../qwenmoe/infer/workload.py): a workload is a **file** (arrival process, prompt and
  output length distributions, shared-prefix fraction, seed). The same file gives the same requests at the same offsets.
- New [`qwenmoe/infer/bench.py`](../../qwenmoe/infer/bench.py): replays a workload against a backend and records, per
  request, arrival, start, every token time and finish. It reports **p50/p95/p99** of TTFT, TPOT, ITL, end-to-end and
  queue wait, throughput, utilisation and **goodput** against a stated SLO. It also says when a percentile has too few
  samples behind it to be a tail statement.
- New [`qwenmoe/infer/backends.py`](../../qwenmoe/infer/backends.py) and
  [`scripts/bench_infer.py`](../../scripts/bench_infer.py): a thin adapter over today's `generate()`, one request at a time.
  **This is the baseline every later task is measured against.**
- **Measured baseline** (MPS, fp32, 300M checkpoint, greedy, 48 output tokens): with the KV cache, **~25 ms per output
  token and ~37-39 tokens/s, flat from a 16- to a 192-token prompt**. Without it, **55 to 96 ms per token** (10-17
  tokens/s), rising with the prompt. Cached decode sits **4× to 11×** above journal 047's memory floor, so at batch 1
  the limit is overhead, not bandwidth.
- **Open loop changes the answer.** The same request (prompt 64, 48 tokens) has a closed-loop TTFT of 60.6 ms at p50.
  Under Poisson arrivals at 55% utilisation its TTFT **p99 is 3.73 s, 61× larger**, and at 97% utilisation the p99 is
  9.3 s. The work per request did not change; the queue did.
- **A correction to 047:** its batch-1 floor of 6.35 ms reads all eight experts. One token touches only its top-2, so
  the floor is about **2.35 ms**. 047's journal and math doc now say so.
- **The machine drifted 18%** between two runs of the same cell in the same session. Numbers from different sessions
  are not comparable.
- **687 tests pass, 2 skipped** (+61).

## The question

Every later task claims to make inference faster or cheaper. A claim like that is only as good as the number it is
measured against and the definition of the number. So before building anything: what does "the latency of a request"
mean, how do you measure it without lying, and what is today's `generate()` actually doing on this machine?

## Terms

- **TTFT** (time to first token): from the request's *arrival* to its first output token. Includes any wait in line.
- **TPOT** (time per output token): the average gap between tokens after the first, `(finish - first) / (n - 1)`.
- **ITL** (inter-token latency): each individual gap. TPOT is their mean; a stall shows up in an ITL, not in TPOT.
- **Percentile (p50, p95, p99):** the value that this fraction of requests stayed under. p99 is the latency that 1 in 100
  requests exceeds.
- **Open loop:** requests arrive on a schedule that does not depend on whether earlier ones finished. **Closed loop:** a
  client sends its next request only after the previous reply.
- **Poisson process:** a random arrival stream whose gaps are independent exponentials; the standard model of many
  independent users.
- **Utilisation (ρ):** the fraction of time the server is busy, `rate × mean service time`. A queue's wait blows up as ρ → 1.
- **Goodput:** the rate of requests that met a stated service-level objective (SLO), not the rate of all requests.
- **Warm-up:** the first requests of a run, executed but excluded from the numbers (first-use costs: allocator, kernel
  compilation).

```mermaid
graph LR
    A["workload.json"] --> B["bench.run_workload<br/>(open or closed loop)"]
    C["GenerateBackend<br/>forward hook = token clock"] --> B
    B --> D["results.jsonl<br/>header / request lines / summary"]
    D --> E["p50 p95 p99<br/>throughput, goodput"]
```

## How the harness works, and the decisions in it

**One request at a time, on purpose.** `generate()` cannot overlap requests, and the first backend is `generate()`. In
open loop the arrival times still come from the workload, so when the backend is busy the next request waits, and the wait
is part of its TTFT. That is a single-server queue, and the driver's start times are exactly Lindley's recursion
(math doc Part 4; it matches every recorded request to within 5.5 ms). Closed loop is limited to one client here; the
driver refuses more, and a driver for overlapping requests arrives with the engine in task 10.

**Timing tokens without touching `generate()`.** `generate()` runs one `model(...)` forward per output token, so a forward
*hook* fires once per token. The hook waits for the device first, because on MPS a forward returns when the work is
*queued*. Two stated limits: a token's timestamp is the end of its forward (sampling falls into the next gap), and the
wait removes whatever overlap the device would otherwise have. The second was measured: with the hook the cached e2e p50
is 1.251 s, without it 1.247 s (+0.3%); uncached 3.106 s against 2.900 s (+7.1%), which at 20 samples is inside that cell's
spread (p50 3.1 s, max 5.8 s), so unresolved.

**Exact prompt lengths.** A BPE's `decode` then `encode` need not return the same number of ids, so `GenerateBackend`
hands `generate()` a tokenizer wrapper whose `encode` returns the prepared ids. The prompt is a window of real text
(first 300k characters of the FineWeb-edu sample the model trained on), not random ids: a MoE's routing depends on the
tokens.

**Percentiles and their honesty.** Linear interpolation between the two nearest ranks (NumPy's default). A summary lists
`n` beside each figure and `p95_resolved`/`p99_resolved`: p95 needs 20 samples and p99 needs 100, or the "percentile" is
the maximum. The closed-loop cells here have 20 measured requests, so their p99 is *not* resolved and the tables below
quote p50 (and p95 where it is).

**The realised rate, not the nominal one.** After the first open-loop run I saw that a workload file saying
`rate_rps: 0.4` had actually offered 0.3625 over its 105 arrivals. That is not a bug: the realised rate of n Poisson
arrivals has a relative standard deviation of about `1/sqrt(n-1)`, ~10% here. `summarize` now reports
`offered_requests_per_s` and `utilization` computed from the records.

## What was measured

Hardware and software: Apple silicon, MPS, torch 2.13.0, fp32, `runs/fineweb_300m/checkpoints/latest.pt` (step 1231, the
`SCALE_300M` config with a 4097-token vocabulary: 10 layers, d_model 768, 8 routed experts, top-2), git `73aa246` plus the
uncommitted task-3 code. Greedy decoding, 48 output tokens, closed loop with one client, 22 requests per cell (2 warm-up).
Raw files are under the git-ignored `runs/infer_bench/`; each directory holds the exact `workload.json` and
`results.jsonl` (with a header recording the hardware, torch, dtype and flags).

| Prompt | KV cache | TTFT p50 | TPOT p50 | tokens/s | e2e p50 |
|---|---|---|---|---|---|
| 16 | off | 59.4 ms | 55.3 ms | 17.0 | 2.655 s |
| 16 | on | 54.6 ms | 24.9 ms | 39.2 | 1.223 s |
| 64 | off | 71.1 ms | 64.0 ms | 14.4 | 3.106 s |
| 64 | on | 60.6 ms | 25.2 ms | 38.3 | 1.251 s |
| 128 | off | 75.3 ms | 74.0 ms | 13.4 | 3.548 s |
| 128 | on | 76.6 ms | 25.5 ms | 37.3 | 1.277 s |
| 192 | off | 92.8 ms | 96.1 ms | 10.4 | 4.601 s |
| 192 | on | 84.9 ms | 25.5 ms | 37.3 | 1.285 s |

- **The cache removes the dependence on prompt length from decode.** Cached TPOT moves by under 3% across a 12× change
  in prompt length; uncached TPOT rises by 0.232 ms per extra prompt token, because each step re-encodes everything.
- **The cache is not a 100× win here.** It is 2.2× at a 16-token prompt and 3.8× at 192. The *uncached* step at a tiny
  context is already twice the cached one; this entry does not explain why. Task 5 profiles it.
- **TTFT is a prefill plus one step**, 55-93 ms, and grows with the prompt in both modes (as it must: prefill processes
  the whole prompt).

### How far is that from the floor?

Journal 047's floor for one batch-1 step on this config at the measured 213.4 GB/s (mean context = prompt + 24):

| Prompt | Floor if all 8 experts are read | Floor if only top-2 are read | Cached TPOT | Gap |
|---|---|---|---|---|
| 16 | 6.329 ms | 2.349 ms | 24.9 ms | 3.9× / 10.6× |
| 64 | 6.333 ms | 2.354 ms | 25.2 ms | 4.0× / 10.7× |
| 192 | 6.346 ms | 2.366 ms | 25.5 ms | 4.0× / 10.8× |

A single token is routed to its top-2 experts, so the right-hand floor is the relevant one for batch 1, and **047's
headline "at most 157 tokens/s" was too loose**: it assumed all eight experts are read. That statement is corrected in
047 (journal and math doc). Whether this repo's expert dispatch really skips the idle experts is not known from this
data (task 17 measures it). What is known: the measured step is 4-11× above the memory floor, so bandwidth does not
limit batch-1 decode on this device. The rest is launches, Python and small-kernel inefficiency. That is a hypothesis
until task 5's profile.

### Open loop against the same server

Cached, prompt 64, 48 output tokens, Poisson arrivals, 105 requests (5 warm-up). SLO for goodput: TTFT ≤ 1.0 s and
TPOT ≤ 0.05 s (**chosen here**, not derived).

| Run | Offered (realised) | ρ | Mean wait | TTFT p50 | TTFT p99 | Good of 100 | Goodput |
|---|---|---|---|---|---|---|---|
| `rho50` | 0.36 req/s | 0.55 | 0.49 s | 0.23 s | 3.73 s | 79 | 0.288 req/s |
| `lam060` | 0.58 req/s | 0.87 | 1.91 s | 1.72 s | 4.87 s | 29 | 0.164 req/s |
| `rho90` | 0.65 req/s | 0.97 | 3.40 s | 2.17 s | 9.29 s | 24 | 0.149 req/s |

- **Compare with closed loop's 60.6 ms TTFT p50 for the same request.** At 55% utilisation the median is 0.23 s and the
  p99 3.73 s. The mean wait (0.49 s) hides it: the p50 wait is 5 ms and the p99 3.66 s.
- **Offering more made goodput fall.** From 0.36 to 0.65 requests/s offered, requests completed rose but goodput dropped
  from 0.288 to 0.149 req/s: the server answered everything, late.
- **The theory is not "confirmed" by this data.** The Pollaczek-Khinchine long-run mean waits (0.94 s, 5.2 s, 26 s) are
  all above the measured ones (0.49 s, 1.9 s, 3.4 s). That is what the math doc's Part 5 predicts for runs of 100
  requests from an empty queue (a simulation of exactly that gives a mean of 3.1 s against a steady-state 4.5 s, with a
  5-95% spread of 1.1-7.0 s), so the data is consistent with the theory but cannot test it.

## What went wrong along the way

1. **I picked the "90% load" rate from the wrong service time.** I set 0.72 req/s from the closed-loop service time
   (1.25 s) and called the run `rho90`. In the open-loop session a request took 1.49 s, so the realised ρ was 0.97. The
   directory keeps its name; the table shows what happened. A fourth run (`lam060`) was added to get a point near 0.9.
2. **The first explanation was wrong.** I first read the longer service time as "the server runs slower after idling
   between requests". Re-running the same *closed-loop* cell (no idle gaps) gave e2e p50 1.481 s against 1.251 s earlier:
   **+18.4%, same code, same flags.** So the shift was the machine drifting over the session, not idleness. The cause of
   the drift was not isolated. Lesson recorded in the tool's docs: re-measure the baseline in the same session as the
   thing it is compared with.
3. **Again a number typed from memory.** In the verify script I asserted 2.357 ms for the top-2 floor at prompt 64; the
   arithmetic gives 2.354 ms. The assertion caught it (second time in this spec, after 047's two).
4. **047's batch-1 floor was too loose** (above).

## What this changes

- New `qwenmoe/infer/{workload,bench,backends}.py` and `scripts/bench_infer.py`. Nothing existing is modified except two
  correction notes in 047's journal and math doc.
- `docs/math/inference-engineering/048-*` and its verify script are new. As with 047 it is **not registered in `build_architecture_footer.py`**
  (needs the new "inference" era; still waiting for a decision).
- The baseline above is the reference for tasks 5-14, but each later comparison should **re-run the baseline in the same
  session**, for the drift reason.

## Limits of these numbers

MPS only (no CPU run; journals 035 and 041 record that MPS and CPU differ for this model). fp32 only. One checkpoint,
one session, greedy decoding. 20 measured requests per closed-loop cell, so p99 there is unresolved; 100 measured for
open loop, so p99 resolved but only just. Open loop used one request shape (prompt 64, output 48). Nothing here says
anything about a GPU.

## Tests

**687 passed, 2 skipped** (626 before this entry, so +61): `tests/test_infer_workload.py` (distribution bounds and
validation, seeded determinism, Poisson mean gap, arrivals independent of the length distribution, shared-prefix
fraction, JSON round trip, prompt materialisation) and `tests/test_infer_bench.py` (percentiles by hand and against
NumPy, record metrics, goodput and utilisation on hand-built records, the driver on a fake clock: open-loop arrivals do
not depend on service time, the wait counts in TTFT, closed loop chains requests, errors and warm-up are recorded, the
JSON-lines round trip, and the `generate()` backend: one timestamp per token, stops at the context limit, leaves no
hook behind, prefill sees exactly the requested prompt then one token per step). Existing paths are untouched, so the
"new argument absent" invariant is vacuous here. The tests deliberately do not assert any speed.

## Questions that might come to mind

**Why is TTFT measured from arrival?** Because the user waits for the line too; see the math doc. Starting the clock at
service start would show the same flat number at every load.

**Why not just report the mean?** Part 2 of the math doc: 99 requests at 0.1 s and one at 10 s have a mean of 0.199 s,
which describes no request.

**Why is the open-loop run so much worse when the server is only 55% busy?** Arrivals are random, so bursts happen; during
a burst requests queue behind a 1.5 s job, and a request that arrives right after a burst waits several jobs. The mean
wait (0.49 s) is small; the 99th percentile (3.66 s) is the burst.

**Is 38 tokens/s a good number?** It is this machine and this code. At batch 1 the measured 25.2 ms step is 4× the
6.33 ms floor (all experts read, 158 tokens/s) and 10.7× the 2.35 ms floor (top-2 only, 425 tokens/s). Neither is a
prediction; they bound what overhead removal could buy. Batching is where the larger gains are: 047 showed a batch of 64
costs only 1.24× a batch of 1 on the memory floor.

**Why does the uncached step cost twice the cached one even for a 16-token prompt?** Not known from this data.

## Sources

- Schroeder, Wierman, Harchol-Balter. *Open Versus Closed: A Cautionary Tale.* NSDI 2006.
  [usenix.org](https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale)
- Dean, Barroso. *The Tail at Scale.* CACM 56(2), 2013. [research.google](https://research.google/pubs/pub40801/)
- Lindley. *The theory of queues with a single server.* 1952.
  [doi:10.1017/S0305004100027638](https://doi.org/10.1017/S0305004100027638)
- Hyndman, Fan. *Sample Quantiles in Statistical Packages.* 1996.
  [doi:10.1080/00031305.1996.10473566](https://doi.org/10.1080/00031305.1996.10473566)
