"""The continuous-batching engine (inference spec task 10, Requirement 5).

Static batching (task 8) forms a batch once and runs it until its slowest row is done; a row that finishes
early keeps its slot, and a request that arrives meanwhile waits for the whole batch. This engine forms a
batch at **every iteration**: finished requests leave, new ones join, nothing drains. One iteration is

    plan = scheduler.schedule(now)                    # who prefills, who decodes, who was preempted
    prefill the new requests (one forward, left-padded among themselves), sample each one's first token
    decode every running request one token (a second forward), sample

so a mixed iteration reads the weights **twice** (math doc 055 measures what that costs). A long prompt is
computed whole by default, or a chunk at a time with `chunked_prefill` (task 11, math doc 056).

Layers. `Scheduler` decides (no model). A `Runner` computes logits for the requests the scheduler picked; the
real one, `PagedRunner`, keeps every request's keys and values in the shared `BlockPool` through the paged
cache of task 9. A stub runner with fixed logits lets the tests assert exact schedules. `Engine` ties them
together, samples, tracks finish conditions and emits events and per-iteration statistics.

The oracle: under greedy decoding every finished request's tokens equal what `generate()` returns for that
prompt alone, whatever the arrival order, batch composition or preemptions (tests/test_engine.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Protocol

import torch

from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import Clock, MonotonicClock
from qwenmoe.infer.paged_cache import BlockPool, build_paged_kv_cache
from qwenmoe.infer.prefix_cache import PrefixCache
from qwenmoe.infer.request import Request, SamplingParams
from qwenmoe.infer.scheduler import Scheduler
from qwenmoe.infer.streaming import TokenStream
from qwenmoe.model.attention import build_padding_mask
from qwenmoe.model.generate import _sample_next
from qwenmoe.model.transformer import QwenMoEModel


class Runner(Protocol):
    """Computes next-token logits for requests whose block tables the scheduler has already extended."""

    def prefill(self, requests: list[Request]) -> torch.Tensor:
        """`(len(requests), vocab)` logits after each request's next `scheduled_tokens` tokens, starting at its
        `num_computed_tokens`. Without chunking that is the whole token list (prompt + anything generated)."""
        ...

    def decode(self, requests: list[Request]) -> torch.Tensor:
        """`(len(requests), vocab)` logits after feeding each request's last token."""
        ...


class PagedRunner:
    """Runs the real model with every request's KV in a shared `BlockPool` (task 9's paged cache)."""

    def __init__(self, model: QwenMoEModel, pool: BlockPool):
        self.model, self.pool = model.eval(), pool
        self.device = next(model.parameters()).device
        self.caches = build_paged_kv_cache(model, pool, 1)          # storage is allocated once; the rows change every call
        self.batch = self.caches[0].batch

    @torch.no_grad()
    def prefill(self, requests: list[Request]) -> torch.Tensor:
        # row b computes tokens[start_b : start_b + count_b]; earlier tokens (start_b of them) are already in its blocks.
        # Without chunking start is 0 and count is the whole token list, which is the left-padded prefill of task 8.
        starts = [r.num_computed_tokens for r in requests]
        counts = [r.scheduled_tokens for r in requests]
        W = max(counts)
        ids = torch.tensor([[0] * (W - c) + r.tokens[s:s + c] for r, s, c in zip(requests, starts, counts)], device=self.device)
        query_ok = torch.tensor([[False] * (W - c) + [True] * c for c in counts], device=self.device)
        pad = torch.tensor([W - c for c in counts], device=self.device)[:, None]
        positions = torch.tensor(starts, device=self.device)[:, None] + torch.arange(W, device=self.device)[None, :] - pad
        T = max(s + c for s, c in zip(starts, counts))                      # width of the gathered keys after this chunk is written
        key_ok = torch.tensor([[False] * (T - s - c) + [True] * (s + c) for s, c in zip(starts, counts)], device=self.device)
        self.batch.rebind([r.block_table for r in requests])
        self.batch.begin_step(W, counts, extend=False)
        logits, _ = self.model(ids, kv_caches=self.caches, positions=positions,
                               attn_mask=build_padding_mask(key_ok, W),
                               token_mask=query_ok if min(counts) < W else None)
        return logits[:, -1, :]

    @torch.no_grad()
    def decode(self, requests: list[Request]) -> torch.Tensor:
        lengths = [r.block_table.length for r in requests]          # already includes the slot for the fed token
        B, T = len(requests), max(lengths)
        ids = torch.tensor([[r.tokens[-1]] for r in requests], device=self.device)
        positions = torch.tensor([[n - 1] for n in lengths], device=self.device)
        valid = torch.tensor([[False] * (T - n) + [True] * n for n in lengths], device=self.device)
        self.batch.rebind([r.block_table for r in requests])
        self.batch.begin_step(1, extend=False)
        logits, _ = self.model(ids, kv_caches=self.caches, positions=positions, attn_mask=build_padding_mask(valid, 1))
        return logits[:, -1, :]


@dataclass
class Event:
    """One thing a client would see. `token_id` is None for an abort; `finished` marks the last event of a request.
    `text` (task 13) is the new text this event lets the client show: empty when the engine has no tokenizer, and
    empty while text is held back in case it becomes a stop string (the last event releases what was held)."""
    request_id: int
    time: float
    token_id: int | None = None
    finished: bool = False
    reason: str | None = None
    text: str = ""


class Engine:
    def __init__(self, runner: Runner, pool: BlockPool, config: EngineConfig, max_seq_len: int, clock: Clock | None = None,
                 stats_sink: Callable[[dict], None] | None = None, tokenizer=None):
        self.runner, self.pool, self.config, self.max_seq_len = runner, pool, config, max_seq_len
        self.tokenizer = tokenizer                                 # task 13: turns tokens into the text of `Event.text`; needed for stop strings
        self.clock = clock or MonotonicClock()
        if config.prefix_caching and pool.prefix_cache is None:
            PrefixCache(pool)                                      # attaches itself to the pool
        self.prefix_cache = pool.prefix_cache if config.prefix_caching else None
        self.scheduler = Scheduler(config, pool, max_seq_len)
        self.requests: dict[int, Request] = {}
        self.stats: list[dict] = []
        self._sink = stats_sink
        self._next_id = 0
        self.iteration = 0

    @classmethod
    def from_model(cls, model: QwenMoEModel, config: EngineConfig, clock: Clock | None = None,
                   stats_sink: Callable[[dict], None] | None = None, tokenizer=None) -> "Engine":
        config.check_fits(model.config)
        pool = BlockPool(config.num_blocks, config.block_size)
        return cls(PagedRunner(model, pool), pool, config, model.config.max_seq_len, clock, stats_sink, tokenizer)

    # ---- the client side -----------------------------------------------------------------
    def add_request(self, prompt_ids: list[int], params: SamplingParams | None = None, *, arrival_time: float | None = None,
                    priority: int = 0, timeout_s: float | None = None) -> Request:
        """Queue a request. `arrival_time` defaults to now; a driver replaying a schedule passes the scheduled time."""
        r = Request(id=self._next_id, prompt_ids=list(prompt_ids), params=params or SamplingParams(),
                    arrival_time=self.clock.now() if arrival_time is None else arrival_time,
                    priority=priority, timeout_s=timeout_s)
        if r.params.stop_strings and self.tokenizer is None:
            raise ValueError("stop_strings need an Engine built with a tokenizer (the engine compares text, not ids)")
        if r.params.seed is not None:
            r.generator = torch.Generator().manual_seed(r.params.seed)      # CPU generator: the same draws on every device
        if self.tokenizer is not None:
            r.stream = TokenStream(self.tokenizer, r.params.stop_strings)
        self.scheduler.add(r)                                       # may raise QueueFull / ValueError: then the id is not used
        self._next_id += 1
        self.requests[r.id] = r
        return r

    def cancel(self, request_id: int) -> bool:
        """The request's blocks are freed at the start of the next iteration."""
        return self.scheduler.cancel(request_id)

    @property
    def has_unfinished(self) -> bool:
        return not self.scheduler.is_idle

    # ---- one iteration -------------------------------------------------------------------
    def step(self) -> list[Event]:
        now = self.clock.now()
        plan = self.scheduler.schedule(now)
        events: list[Event] = []
        for r in plan.retired:
            if r.state == "aborted":
                r.finish_time = now
                events.append(Event(r.id, now, None, True, r.finish_reason, r.stream.flush() if r.stream is not None else ""))
        n_finished = 0
        n_partial = 0
        if plan.prefill:
            logits = self.runner.prefill(plan.prefill)
            # a chunk that does not reach the end of the request's tokens makes no token yet
            ends = [r.num_computed_tokens + r.scheduled_tokens == len(r.tokens) for r in plan.prefill]
            n_partial = sum(1 for e in ends if not e)
            for r, end in zip(plan.prefill, ends):
                if not end:
                    r.num_computed_tokens = r.block_table.length
            if any(ends):
                keep = [i for i, e in enumerate(ends) if e]
                n_finished += self._emit([plan.prefill[i] for i in keep], logits[keep], events)
        if plan.decode:
            n_finished += self._emit(plan.decode, self.runner.decode(plan.decode), events)
        if self.prefix_cache is not None:
            for r in plan.prefill + plan.decode:
                self._register_blocks(r)                           # blocks the forward just completed become cache entries
        if not plan.is_empty or plan.retired or plan.preempted:
            self.iteration += 1
            self._record({
                "iteration": self.iteration, "time": now, "running": len(self.scheduler.running),
                "waiting": len(self.scheduler.waiting), "prefill_requests": len(plan.prefill),
                "prefill_tokens": plan.prefill_tokens, "partial_prefills": n_partial,
                "decode_tokens": len(plan.decode), "prefix_hit_tokens": plan.prefix_hit_tokens,
                "batched_tokens": plan.batched_tokens, "blocks_used": self.pool.n_used, "blocks_total": self.pool.num_blocks,
                "block_fragmentation": round(self.pool.fragmentation, 6), "preemptions": len(plan.preempted),
                "preempted_ids": [r.id for r in plan.preempted], "retired": len(plan.retired), "finished": n_finished})
        return events

    def run_until_idle(self, max_iterations: int = 1_000_000) -> list[Event]:
        events: list[Event] = []
        for _ in range(max_iterations):
            if not self.has_unfinished:
                return events
            events += self.step()
        raise RuntimeError(f"engine still busy after {max_iterations} iterations")

    # ---- sampling and finish conditions --------------------------------------------------
    def _emit(self, reqs: list[Request], logits: torch.Tensor, events: list[Event]) -> int:
        if all(r.params.greedy_plain for r in reqs):
            tokens = logits.argmax(dim=-1).tolist()                  # one device-to-host copy for the whole batch
        else:
            drawn = []
            for r, row in zip(reqs, logits):                         # each row with its own settings and its own generator ...
                p = r.params
                history = torch.tensor(r.tokens, device=logits.device) if p.repetition_penalty != 1.0 else None
                drawn.append(_sample_next(row[None], p.temperature, p.top_k, p.top_p, p.min_p,
                                          p.repetition_penalty, history, generator=r.generator))
            tokens = torch.cat(drawn, dim=0)[:, 0].tolist()          # ... and one device-to-host copy for all of them (task 13)
        t = self.clock.now()                                         # after the copy: the device has finished
        done = 0
        for r, tok in zip(reqs, tokens):
            r.output_ids.append(tok)
            r.token_times.append(t)
            r.num_computed_tokens = r.block_table.length
            reason = self._finish_reason(r, tok)
            text = ""
            if r.stream is not None:
                if tok in r.params.stop_token_ids:
                    text = r.stream.flush()                        # a control token: kept in output_ids, never shown
                else:
                    text, hit = r.stream.push(tok)
                    if hit:
                        reason = "stop"                            # a stop string completed: it and the held text are dropped
                    elif reason:
                        text += r.stream.flush()                   # ended for another reason: held text was ordinary text
            if reason:
                r.state, r.finish_reason, r.finish_time = "finished", reason, t
                done += 1
            events.append(Event(r.id, t, tok, reason is not None, reason, text))
        return done

    def _finish_reason(self, r: Request, token: int) -> str | None:
        if token in r.params.stop_token_ids:
            return "stop"
        if len(r.output_ids) >= r.params.max_new_tokens:
            return "length"
        if len(r.prompt_ids) + len(r.output_ids) >= self.max_seq_len:      # generate() stops at max_seq_len too
            return "context"
        return None

    def _register_blocks(self, r: Request) -> None:
        """Register every full block of `r` whose keys and values have been written and that is not registered yet."""
        table, bs = r.block_table, self.pool.block_size
        if table is None:
            return
        for i in range(r.n_registered_blocks, table.length // bs):
            self.prefix_cache.register(table.blocks[i], table.blocks[i - 1] if i else None, r.tokens[i * bs:(i + 1) * bs])
        r.n_registered_blocks = table.length // bs

    def prefix_stats(self) -> dict:
        """Hit rates over tokens and full blocks, and the cache's size (Requirement 4.5). Empty if caching is off."""
        return self.prefix_cache.stats() if self.prefix_cache is not None else {}

    def _record(self, row: dict) -> None:
        self.stats.append(row)
        if self._sink is not None:
            self._sink(row)


def jsonl_sink(path) -> Callable[[dict], None]:
    """A stats sink that appends one JSON object per iteration to `path` (Requirement 5.7)."""
    def write(row: dict) -> None:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    return write
