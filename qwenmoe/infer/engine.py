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

import contextlib
import json
import time
from dataclasses import dataclass
from typing import Callable, Protocol

import torch

from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import Clock, MonotonicClock
from qwenmoe.infer.paged_cache import BlockPool, OutOfBlocks, build_paged_kv_cache, chunk_inputs
from qwenmoe.infer.prefix_cache import PrefixCache
from qwenmoe.infer.request import Request, SamplingParams
from qwenmoe.infer.quant import quantize_model
from qwenmoe.infer.scheduler import Scheduler
from qwenmoe.infer.speculative import MTPDrafter, NgramDrafter, commit_greedy, commit_sampled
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
    """Runs the real model with every request's KV in a shared `BlockPool` (task 9's paged cache).

    `capture_hidden` (task 14, off by default): keep the trunk's hidden states of the last forward in `last_hidden`,
    `(rows, width, d_model)` with the same left padding as the tokens, for an MTP drafter.

    `kv_quant` (task 16, `"none"` by default): `"int8"` stores the paged KV cache as int8 codes plus fp16 scales.

    `moe_gather_threshold` (task 17, 0 = off): during every forward each MoE layer uses `dispatch_gather` when it sees fewer tokens than
    this. It is set on the layers for the duration of the forward and restored, so a model shared with another runner is not changed."""

    def __init__(self, model: QwenMoEModel, pool: BlockPool, capture_hidden: bool = False, kv_quant: str = "none",
                 moe_gather_threshold: int = 0):
        self.model, self.pool = model.eval(), pool
        self.moe_gather_threshold = moe_gather_threshold
        self._moe_layers = [m for m in model.modules() if hasattr(m, "gather_threshold")] if moe_gather_threshold else []
        self.device = next(model.parameters()).device
        self.caches = build_paged_kv_cache(model, pool, 1, kv_quant)    # storage is allocated once; the rows change every call
        self.batch = self.caches[0].batch
        self.capture_hidden = capture_hidden
        self.last_hidden: torch.Tensor | None = None

    @contextlib.contextmanager
    def _gather(self):
        """Set the gather threshold on every MoE layer for one forward and put the old values back, whatever happens (a no-op when off)."""
        previous = [m.gather_threshold for m in self._moe_layers]
        for m in self._moe_layers:
            m.gather_threshold = self.moe_gather_threshold
        try:
            yield
        finally:
            for m, old in zip(self._moe_layers, previous):
                m.gather_threshold = old

    def _run(self, requests: list[Request], rows: list[list[int]], starts: list[int]) -> torch.Tensor:
        """One forward over `rows[b]`, the tokens at positions `starts[b] ...` of request `b` (whose blocks the scheduler has
        already extended to hold them). Returns the logits of **every** position, `(B, W, vocab)`, left-padded to the widest row."""
        counts = [len(x) for x in rows]
        W = max(counts)
        ids = torch.tensor([[0] * (W - c) + x for x, c in zip(rows, counts)], device=self.device)
        positions, query_ok, mask = chunk_inputs(starts, counts, self.device)
        self.batch.rebind([r.block_table for r in requests])
        self.batch.begin_step(W, counts, extend=False)
        with self._gather():
            logits, extras = self.model(ids, kv_caches=self.caches, positions=positions, attn_mask=mask,
                                        token_mask=query_ok if min(counts) < W else None, return_hidden=self.capture_hidden)
        if self.capture_hidden:
            self.last_hidden = extras["trunk_hidden"]
        return logits

    @torch.no_grad()
    def prefill(self, requests: list[Request]) -> torch.Tensor:
        # row b computes tokens[start_b : start_b + count_b]; earlier tokens (start_b of them) are already in its blocks.
        # Without chunking start is 0 and count is the whole token list, which is the left-padded prefill of task 8.
        starts = [r.num_computed_tokens for r in requests]
        rows = [r.tokens[s:s + r.scheduled_tokens] for r, s in zip(requests, starts)]
        return self._run(requests, rows, starts)[:, -1, :]

    @torch.no_grad()
    def verify(self, requests: list[Request], drafts: list[list[int]]) -> torch.Tensor:
        """Speculative decoding (task 14): feed each request its last committed token and its draft, `1 + len(draft)` tokens
        at the positions that follow what is cached, in one forward. `(B, W, vocab)`; row `b`'s real positions are the last
        `1 + len(drafts[b])` columns. The scheduler reserved one slot per request and the engine the draft's, so the table's
        length already counts all of them."""
        rows = [[r.tokens[-1]] + d for r, d in zip(requests, drafts)]
        starts = [r.block_table.length - len(x) for r, x in zip(requests, rows)]
        return self._run(requests, rows, starts)

    @torch.no_grad()
    def decode(self, requests: list[Request]) -> torch.Tensor:
        lengths = [r.block_table.length for r in requests]          # already includes the slot for the fed token
        B, T = len(requests), max(lengths)
        ids = torch.tensor([[r.tokens[-1]] for r in requests], device=self.device)
        positions = torch.tensor([[n - 1] for n in lengths], device=self.device)
        valid = torch.tensor([[False] * (T - n) + [True] * n for n in lengths], device=self.device)
        self.batch.rebind([r.block_table for r in requests])
        self.batch.begin_step(1, extend=False)
        with self._gather():
            logits, extras = self.model(ids, kv_caches=self.caches, positions=positions, attn_mask=build_padding_mask(valid, 1),
                                        return_hidden=self.capture_hidden)
        if self.capture_hidden:
            self.last_hidden = extras["trunk_hidden"]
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
                 stats_sink: Callable[[dict], None] | None = None, tokenizer=None, drafter=None):
        self.runner, self.pool, self.config, self.max_seq_len = runner, pool, config, max_seq_len
        if config.speculative != "off" and drafter is None:
            raise ValueError(f"speculative={config.speculative!r} needs a drafter (Engine.from_model builds one)")
        self.drafter = drafter if config.speculative != "off" else None   # task 14: off by default, and then nothing below changes
        if self.drafter is not None and self.drafter.needs_hidden and config.prefix_caching:
            raise ValueError("an MTP drafter needs the trunk state of every position, which a prefix-cache hit skips: "
                             "turn prefix_caching off or use the n-gram drafter")
        self.spec = {"rows": 0, "drafted_rows": 0, "drafted": 0, "accepted": 0, "committed": 0,
                     "verify_iterations": 0, "plain_iterations": 0}
        self.spec_seconds = {"propose": 0.0, "forward": 0.0, "commit": 0.0, "observe": 0.0}   # where a speculative decode iteration's host time goes
        self.tokenizer = tokenizer                                 # task 13: turns tokens into the text of `Event.text`; needed for stop strings
        self.clock = clock or MonotonicClock()
        if config.prefix_caching and pool.prefix_cache is None:
            PrefixCache(pool)                                      # attaches itself to the pool
        self.prefix_cache = pool.prefix_cache if config.prefix_caching else None
        self.scheduler = Scheduler(config, pool, max_seq_len)
        self.requests: dict[int, Request] = {}
        self.stats: list[dict] = []
        self.quant_report = None                                   # set by from_model when config.weight_quant converts the model
        self._sink = stats_sink
        self._next_id = 0
        self.iteration = 0

    @classmethod
    def from_model(cls, model: QwenMoEModel, config: EngineConfig, clock: Clock | None = None,
                   stats_sink: Callable[[dict], None] | None = None, tokenizer=None, drafter=None) -> "Engine":
        config.check_fits(model.config)
        quant_report = None
        if config.weight_quant != "none":
            # task 16: convert a deep copy (the caller's model is not touched). Callers who cannot afford two copies convert in
            # place with `quantize_model(..., inplace=True)` first and leave `weight_quant` at "none".
            model, quant_report = quantize_model(model, 8 if config.weight_quant == "int8" else 4, config.quant_group_size)
        pool = BlockPool(config.num_blocks, config.block_size)
        if config.speculative != "off" and drafter is None:
            drafter = NgramDrafter() if config.speculative == "ngram" else MTPDrafter(model, config.num_blocks, config.block_size)
        capture = config.speculative != "off" and drafter.needs_hidden
        eng = cls(PagedRunner(model, pool, capture_hidden=capture, kv_quant=config.kv_quant,
                                       moe_gather_threshold=config.moe_gather_threshold), pool, config, model.config.max_seq_len,
                  clock, stats_sink, tokenizer, drafter)
        eng.quant_report = quant_report                             # None unless config.weight_quant converted the model
        return eng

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
        if self.drafter is not None:
            for r in plan.retired + plan.preempted:
                self.drafter.release(r)                            # its draft state belongs to blocks that are gone
        for r in plan.retired:
            if r.state == "aborted":
                r.finish_time = now
                events.append(Event(r.id, now, None, True, r.finish_reason, r.stream.flush() if r.stream is not None else ""))
        n_finished = 0
        n_partial = 0
        if plan.prefill:
            starts, counts = [r.num_computed_tokens for r in plan.prefill], [r.scheduled_tokens for r in plan.prefill]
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
            if self.drafter is not None and self.drafter.needs_hidden:
                self.drafter.observe(plan.prefill, self.runner.last_hidden, starts, counts)
        spec = {"drafted": 0, "accepted": 0, "committed": 0}
        if plan.decode:
            if self.drafter is None:
                n_finished += self._emit(plan.decode, self.runner.decode(plan.decode), events)
            else:
                n_finished += self._decode_speculative(plan, events, spec)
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
                "preempted_ids": [r.id for r in plan.preempted], "retired": len(plan.retired), "finished": n_finished,
                **({"spec_drafted": spec["drafted"], "spec_accepted": spec["accepted"], "spec_committed": spec["committed"]}
                   if self.drafter is not None else {})})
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
            r.num_computed_tokens = r.block_table.length
            done += self._commit(r, [tok], t, events)
        return done

    def _commit(self, r: Request, toks: list[int], t: float, events: list[Event]) -> int:
        """Append the tokens one forward gave `r` (one, or several from a speculative verify), applying the finish rules
        token by token: a token that ends the request ends the commit, and the tokens after it are dropped. 1 if it finished."""
        for tok in toks:
            r.output_ids.append(tok)
            r.token_times.append(t)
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
            events.append(Event(r.id, t, tok, reason is not None, reason, text))
            if reason:
                return 1
        return 0

    # ---- speculative decoding (task 14) -----------------------------------------------------
    def _propose(self, plan) -> list[list[int]]:
        """One draft per decode row, best-first. A draft is *opportunistic*: it never evicts anybody, it takes only what is
        left of the iteration's token budget and of the free blocks, and it is never longer than the request can still use
        (the verify forward commits up to `k + 1` tokens and that must not pass `max_new_tokens` or `max_seq_len`)."""
        cfg = self.config
        spare = cfg.max_num_batched_tokens - plan.batched_tokens
        drafts = []
        for r in plan.decode:
            cap = min(cfg.num_draft_tokens, r.params.max_new_tokens - len(r.output_ids) - 1, self.max_seq_len - len(r.tokens) - 1)
            d = self.drafter.propose(r, cap)[:cap] if cap >= 1 and spare >= 1 else []
            d = d[:spare]
            n = len(d)
            while n > 0:
                try:
                    r.block_table.extend(n)                        # the draft's slots, on top of the fed token's
                    break
                except OutOfBlocks:
                    n -= 1
            drafts.append(d[:n])
            spare -= n
        return drafts

    def _decode_speculative(self, plan, events: list[Event], spec: dict) -> int:
        rows, sec = plan.decode, self.spec_seconds
        t0 = time.perf_counter()
        drafts = self._propose(plan)
        counts = [1 + len(d) for d in drafts]
        starts = [r.block_table.length - c for r, c in zip(rows, counts)]
        before = [len(r.tokens) for r in rows]
        t1 = time.perf_counter()
        if not any(drafts):
            logits = self.runner.decode(rows)                              # nothing to verify: an ordinary decode step
            done = self._emit(rows, logits, events)                        # (its host copy is where the device is waited for: all of it counts as "forward")
            t2 = time.perf_counter()
            commits = [1] * len(rows)
            self.spec["plain_iterations"] += 1
        else:
            logits = self.runner.verify(rows, drafts)                      # (B, W, vocab), one weight read for 1 + k tokens per row
            W = logits.shape[1]
            argmax = logits.argmax(dim=-1).tolist() if any(r.params.greedy_plain for r in rows) else None
            t2 = time.perf_counter()                                       # the host copy above waited for the device
            committed = []
            for b, (r, d, c) in enumerate(zip(rows, drafts, counts)):
                if r.params.greedy_plain:
                    committed.append(commit_greedy(argmax[b][W - c:], d))
                else:
                    committed.append(commit_sampled(logits[b, W - c:], d, r.params, r.tokens, r.generator))
            t = self.clock.now()
            done = 0
            for r, toks, L in zip(rows, committed, before):
                r.block_table.truncate(L + len(toks) - 1)                  # roll back the keys and values of rejected guesses
                r.num_computed_tokens = r.block_table.length
                done += self._commit(r, toks, t, events)
            commits = [len(x) for x in committed]
            self.spec["verify_iterations"] += 1
        t3 = time.perf_counter()
        for r, d, L, c in zip(rows, drafts, before, commits):
            r.n_drafted += len(d)
            r.n_draft_accepted += c - 1
            self.spec["rows"] += 1
            self.spec["drafted_rows"] += 1 if d else 0
            self.spec["drafted"] += len(d)
            self.spec["accepted"] += c - 1
            self.spec["committed"] += len(r.tokens) - L
        spec["drafted"] = sum(len(d) for d in drafts)
        spec["accepted"] = sum(c - 1 for c in commits)
        spec["committed"] = sum(len(r.tokens) - L for r, L in zip(rows, before))
        if self.drafter.needs_hidden:
            self.drafter.observe(rows, self.runner.last_hidden, starts, counts)
        t4 = time.perf_counter()
        sec["propose"] += t1 - t0
        sec["forward"] += t2 - t1
        sec["commit"] += t3 - t2
        sec["observe"] += t4 - t3
        return done

    def spec_stats(self) -> dict:
        """Requirement 7.5: over every decode row-step so far. `acceptance_rate` = guesses accepted / guesses made;
        `tokens_per_row_forward` = tokens committed / row-steps (a row-step with no draft is an ordinary decode and counts 1).
        Empty if speculation is off."""
        if self.drafter is None:
            return {}
        sp = self.spec
        return {"decode_row_steps": sp["rows"], "rows_with_draft": sp["drafted_rows"], "drafted": sp["drafted"],
                "accepted": sp["accepted"], "committed": sp["committed"],
                "acceptance_rate": sp["accepted"] / sp["drafted"] if sp["drafted"] else None,
                "tokens_per_row_forward": sp["committed"] / sp["rows"] if sp["rows"] else None,
                "draft_row_fraction": sp["drafted_rows"] / sp["rows"] if sp["rows"] else None,
                "verify_iterations": sp["verify_iterations"], "plain_iterations": sp["plain_iterations"],
                "seconds": dict(self.spec_seconds)}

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
