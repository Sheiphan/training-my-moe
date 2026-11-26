"""Replaying a workload against a *concurrent* server (inference spec task 10, experiment).

`bench.run_workload` serves one request at a time, so it can only measure the baseline. A server that holds
many requests at once needs a driver that submits arrivals as they come and keeps stepping. Two servers are
driven here, so the same workload file can be run against all three systems the task compares:

* `run_engine_workload`: the continuous-batching engine (a new batch every iteration).
* `run_static_batch_workload`: the simplest static-batching server. When idle it takes up to `max_batch`
  queued requests (whatever has arrived, FCFS: it does not wait for more), runs them through `generate_batch`
  until the *last* one is done, and returns every response together. A request that arrives meanwhile waits
  for the whole batch; a row that finishes early keeps its slot. That is what "static" costs.
* the one-at-a-time baseline is `bench.run_workload` with `GenerateBackend`, unchanged.

All three produce `RequestRecord`s, so `bench.summarize` treats them alike.

Two conventions to state, because they decide what the numbers mean:
- `arrival_s` is the *scheduled* arrival (open loop), as in `run_workload`: a request that arrives while the
  server is mid-iteration is submitted when the iteration ends, but its arrival time is still the scheduled one,
  so the wait shows up in `queue_s` and TTFT.
- For the static server `finish_s` is when the whole batch returned, because that is when a static server can
  hand any response back; token times are per row (the forward that made each token). Its TPOT is therefore
  inflated by the wait for the batch, which is the point.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from qwenmoe.infer.batch import generate_batch
from qwenmoe.infer.bench import Clock, RequestRecord
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.hardware import _sync
from qwenmoe.infer.request import QueueFull, SamplingParams
from qwenmoe.infer.workload import RequestSpec, Workload, materialize_prompt
from qwenmoe.model.transformer import QwenMoEModel


def _record(spec: RequestSpec, workload: Workload, arrival, start, finish, times, prompt_tokens, output_tokens, error=None):
    return RequestRecord(request_id=spec.request_id, warmup=spec.request_id < workload.warmup_requests, arrival_s=arrival,
                         start_s=start, finish_s=finish, token_times_s=times, prompt_tokens=prompt_tokens,
                         output_tokens=output_tokens, error=error)


# ---- the continuous-batching engine -------------------------------------------------------------------------------

def run_engine_workload(workload: Workload, engine: Engine, corpus_ids: Sequence[int], shared_prefix_len: int = 0
                        ) -> tuple[list[RequestRecord], dict]:
    """Replay `workload` against `engine` on `engine.clock`. Open loop submits each request at its scheduled
    time; closed loop keeps `workload.concurrency` requests outstanding."""
    clock = engine.clock
    specs = workload.sample()
    t0 = clock.now()
    by_request: dict[int, tuple[RequestSpec, object]] = {}
    failed: list[tuple[RequestSpec, float, str]] = []
    nxt = 0

    def submit(spec: RequestSpec, arrival: float) -> None:
        ids = materialize_prompt(spec, corpus_ids, shared_prefix_len)
        try:
            r = engine.add_request(ids, SamplingParams(max_new_tokens=spec.output_len), arrival_time=arrival)
            by_request[r.id] = (spec, r)
        except (QueueFull, ValueError) as exc:
            failed.append((spec, arrival, f"{type(exc).__name__}: {exc}"))

    def outstanding() -> int:
        return sum(1 for _, r in by_request.values() if r.is_active)

    if workload.arrival == "closed":
        while nxt < len(specs) or engine.has_unfinished:
            while nxt < len(specs) and outstanding() < workload.concurrency:
                submit(specs[nxt], clock.now())
                nxt += 1
            if engine.has_unfinished:
                engine.step()
            elif nxt >= len(specs):
                break
    else:
        while nxt < len(specs) or engine.has_unfinished:
            now = clock.now() - t0
            while nxt < len(specs) and specs[nxt].arrival_s <= now:
                submit(specs[nxt], t0 + specs[nxt].arrival_s)
                nxt += 1
            if engine.has_unfinished:
                engine.step()
            elif nxt < len(specs):
                clock.sleep_until(t0 + specs[nxt].arrival_s)

    records: list[RequestRecord] = []
    for spec, r in by_request.values():
        done = r.finish_time if r.finish_time is not None else clock.now()
        err = None if r.state == "finished" else f"{r.state}: {r.finish_reason}"
        records.append(_record(spec, workload, r.arrival_time - t0, (r.first_scheduled_time or done) - t0, done - t0,
                               [t - t0 for t in r.token_times], len(r.prompt_ids), len(r.output_ids), err))
    for spec, arrival, err in failed:
        records.append(_record(spec, workload, arrival - t0, arrival - t0, arrival - t0, [], spec.prompt_len, 0, err))
    records.sort(key=lambda x: x.request_id)
    stats = engine.stats
    info = {
        "iterations": len(stats), "preemptions": sum(s["preemptions"] for s in stats),
        "mean_running": sum(s["running"] for s in stats) / len(stats) if stats else 0.0,
        "mean_batched_tokens": sum(s["batched_tokens"] for s in stats) / len(stats) if stats else 0.0,
        "peak_blocks_used": max((s["blocks_used"] for s in stats), default=0),
        "mixed_iterations": sum(1 for s in stats if s["prefill_tokens"] and s["decode_tokens"]),
        "preempted_requests": sum(1 for _, r in by_request.values() if r.n_preemptions),
        "recomputed_tokens": sum(r.n_recomputed_tokens for _, r in by_request.values()),
        "prefill_tokens_total": sum(st["prefill_tokens"] for st in stats),
        "prefix": engine.prefix_stats(),
    }
    return records, info


# ---- static batching ----------------------------------------------------------------------------------------------

class _IdsTokenizer:
    """`generate_batch` takes strings; the benchmark controls prompt lengths exactly, so a "prompt" is an index."""

    def __init__(self, prompts: list[list[int]]):
        self.prompts = prompts

    def encode(self, text: str) -> list[int]:
        return list(self.prompts[int(text)])

    def decode(self, ids) -> str:
        return ""


def run_static_batch_workload(workload: Workload, model: QwenMoEModel, corpus_ids: Sequence[int], clock: Clock, device: str,
                              max_batch: int, shared_prefix_len: int = 0) -> tuple[list[RequestRecord], dict]:
    """The static-batching server described in the module docstring (open loop only)."""
    if workload.arrival != "poisson":
        raise ValueError("the static-batching server is driven open loop")
    specs = workload.sample()
    model = model.to(device).eval()
    max_seq = model.config.max_seq_len
    t0 = clock.now()
    queue: list[RequestSpec] = []
    records: list[RequestRecord] = []
    slots = {"computed": 0, "real": 0, "batches": 0, "rows": 0}
    nxt = 0
    while nxt < len(specs) or queue:
        now = clock.now() - t0
        while nxt < len(specs) and specs[nxt].arrival_s <= now:
            queue.append(specs[nxt])
            nxt += 1
        if not queue:
            clock.sleep_until(t0 + specs[nxt].arrival_s)
            continue
        batch, queue = queue[:max_batch], queue[max_batch:]
        prompts = [materialize_prompt(s, corpus_ids, shared_prefix_len) for s in batch]
        limits = [min(s.output_len, max(0, max_seq - len(p))) for s, p in zip(batch, prompts)]
        times: list[float] = []

        def on_forward(_m, _i, _o) -> None:
            _sync(device)
            times.append(clock.now())

        start = clock.now()
        handle = model.register_forward_hook(on_forward)
        try:
            _, st = generate_batch(model, _IdsTokenizer(prompts), [str(i) for i in range(len(batch))], max_new_tokens=limits,
                                   temperature=0.0, device=device, return_stats=True)
        finally:
            handle.remove()
        _sync(device)
        finish = clock.now()
        slots["computed"] += st.slots_computed
        slots["real"] += st.slots_real
        slots["batches"] += 1
        slots["rows"] += len(batch)
        for spec, prompt, n in zip(batch, prompts, limits):
            # forward k produced token k for every row that still needed one; a row's n tokens are the first n forwards
            records.append(_record(spec, workload, spec.arrival_s, start - t0, finish - t0, [t - t0 for t in times[:n]],
                                   len(prompt), n))
    records.sort(key=lambda x: x.request_id)
    info = {"batches": slots["batches"], "mean_batch_size": slots["rows"] / max(slots["batches"], 1),
            "slots_computed": slots["computed"], "slots_real": slots["real"],
            "slot_waste_fraction": 1 - slots["real"] / slots["computed"] if slots["computed"] else 0.0}
    return records, info
