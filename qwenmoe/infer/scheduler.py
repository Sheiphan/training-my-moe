"""Who runs in this iteration (inference spec task 10, Requirement 5).

`Scheduler.schedule(now)` is called once per iteration and returns a `Plan`: which waiting requests are
prefilled, which running ones decode one token, who was preempted to make room and who was retired. It
touches no model: it reads and writes request states and the `BlockPool`, which is why its behaviour can be
asserted as exact schedules (tests/test_scheduler.py) and not as timings.

The four steps, in order (math doc 055 works an example by hand):

1. **Retire.** Finished and aborted requests give their blocks back. A request whose `timeout_s` has
   passed is aborted first.
2. **Keep running requests going.** Each needs one more token slot. A request whose last block is full needs
   a new block. When the pool has none, the **worst** unprocessed running request (highest `sort_key`: lowest
   priority, latest arrival) is *preempted*: its blocks are freed, its progress is forgotten, and it returns to
   `waiting`. When it is re-admitted it recomputes its prompt *and the tokens it had already generated* in one
   prefill. Preemption therefore costs recompute, never correctness; under greedy decoding the final tokens
   are the ones an unpreempted run would give (the tests check this).
3. **Admit** waiting requests in `sort_key` order while `max_num_seqs`, `max_num_batched_tokens` and the pool
   allow, keeping `block_headroom` blocks free after each admission. Strict FCFS: the first request that does
   not fit stops the scan, so a small request never overtakes a large one that is ahead of it. No request is
   admitted in an iteration that preempted anyone, which avoids evicting a request only to refill its space.
4. **Return the plan.**

Blocks are reserved here, when the plan is made (`BlockTable.extend`), so the forward pass never allocates and
never fails for want of a block.

Why these two limits make the engine live. Whole-prompt prefill has no chunking, so a preempted request must
fit in one iteration's token budget when it is re-admitted: `max_num_batched_tokens >= max_seq_len`. And a
sequence of `max_seq_len` tokens must fit in the pool alone, so that the best-priority request can always make
progress by evicting everyone else. The constructor checks both.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

from qwenmoe.config import EngineConfig
from qwenmoe.infer.paged_cache import BlockPool, BlockTable
from qwenmoe.infer.request import QueueFull, Request


@dataclass
class Plan:
    prefill: list[Request] = field(default_factory=list)     # whole prompt + anything generated before a preemption
    decode: list[Request] = field(default_factory=list)      # one token each
    preempted: list[Request] = field(default_factory=list)
    retired: list[Request] = field(default_factory=list)
    prefix_hit_tokens: int = 0                                  # tokens admitted requests took from the prefix cache this iteration

    @property
    def prefill_tokens(self) -> int:
        return sum(r.scheduled_tokens for r in self.prefill)

    @property
    def batched_tokens(self) -> int:
        return self.prefill_tokens + len(self.decode)

    @property
    def is_empty(self) -> bool:
        return not self.prefill and not self.decode


class Scheduler:
    def __init__(self, config: EngineConfig, pool: BlockPool, max_seq_len: int):
        if config.preemption != "recompute":
            raise ValueError(f"unsupported preemption mode {config.preemption!r}")
        if config.block_size != pool.block_size:
            raise ValueError(f"config.block_size {config.block_size} != pool.block_size {pool.block_size}")
        if config.chunked_prefill and config.max_num_seqs > config.max_num_batched_tokens:
            raise ValueError(
                f"max_num_seqs ({config.max_num_seqs}) > max_num_batched_tokens ({config.max_num_batched_tokens}): "
                "the decode rows alone could not fit one iteration"
            )
        if not config.chunked_prefill and config.max_num_batched_tokens < max_seq_len:
            raise ValueError(
                f"max_num_batched_tokens ({config.max_num_batched_tokens}) < max_seq_len ({max_seq_len}): a preempted request "
                "recomputes its whole sequence in one iteration, so it could never be re-admitted"
            )
        if pool.num_blocks * pool.block_size < max_seq_len:
            raise ValueError(
                f"the pool holds {pool.num_blocks * pool.block_size} tokens, fewer than one full-length sequence ({max_seq_len})"
            )
        if config.prefix_caching and pool.prefix_cache is None:
            raise ValueError("prefix_caching needs a PrefixCache attached to the pool (PrefixCache(pool))")
        self.cache = pool.prefix_cache if config.prefix_caching else None
        self.config, self.pool, self.max_seq_len = config, pool, max_seq_len
        self.waiting: list[Request] = []          # kept sorted by sort_key
        self.running: list[Request] = []

    # ---- intake --------------------------------------------------------------------------
    def add(self, request: Request) -> None:
        if len(self.waiting) >= self.config.max_queue:
            raise QueueFull(f"{len(self.waiting)} requests are waiting (max_queue {self.config.max_queue})")
        if not request.prompt_ids:
            raise ValueError("a request needs at least one prompt token")
        if len(request.prompt_ids) >= self.max_seq_len:
            raise ValueError(f"prompt of {len(request.prompt_ids)} tokens leaves no room under max_seq_len {self.max_seq_len}")
        request.state = "waiting"
        self._insert_waiting(request)

    def cancel(self, request_id: int, reason: str = "cancelled") -> bool:
        """Mark a request aborted; its blocks are freed at the start of the next `schedule`."""
        for r in self.waiting + self.running:
            if r.id == request_id and r.is_active:
                r.state, r.finish_reason = "aborted", reason
                return True
        return False

    @property
    def is_idle(self) -> bool:
        return not self.waiting and not self.running

    def _insert_waiting(self, r: Request) -> None:
        bisect.insort(self.waiting, r, key=lambda x: x.sort_key)

    # ---- one iteration -------------------------------------------------------------------
    def schedule(self, now: float) -> Plan:
        plan = Plan()
        bs = self.pool.block_size

        # 0 + 1. timeouts, then retire
        for r in self.waiting + self.running:
            if r.is_active and r.timeout_s is not None and now - r.arrival_time >= r.timeout_s:
                r.state, r.finish_reason = "aborted", "timeout"
        for r in [r for r in self.running if not r.is_active]:
            self._free(r)
            self.running.remove(r)
            plan.retired.append(r)
        for r in [r for r in self.waiting if not r.is_active]:
            self.waiting.remove(r)
            plan.retired.append(r)

        if self.config.chunked_prefill:
            return self._plan_chunked(plan, now)

        # 2. every running request needs a slot for the token it feeds this iteration
        queue = sorted(self.running, key=lambda x: x.sort_key)           # best first
        while queue:
            r = queue.pop(0)
            while r.block_table.length % bs == 0 and self.pool.n_free < 1:
                victim = queue.pop() if queue else r                      # the worst request not yet served
                self._preempt(victim)
                plan.preempted.append(victim)
                if victim is r:
                    break
            else:
                r.block_table.extend(1)
                r.scheduled_tokens = 1
                plan.decode.append(r)

        # 3. admit, strictly in order, unless this iteration already evicted someone
        if not plan.preempted:
            seqs_left = self.config.max_num_seqs - len(plan.decode)
            tokens_left = self.config.max_num_batched_tokens - len(plan.decode)
            for r in list(self.waiting):
                matched = self._match_prefix(r)                          # full blocks already computed by someone else
                cached = len(matched) * bs
                n = len(r.tokens) - cached                               # tokens this admission must compute
                # new blocks, plus matched blocks that are idle (a revived block stops being allocatable)
                blocks = -(-len(r.tokens) // bs) - len(matched) + sum(1 for b in matched if self.pool.refcount(b) == 0)
                # an empty batch has nobody to protect, so the first admission needs no headroom (else a request
                # that needs the whole pool could never run)
                headroom = 0 if not plan.decode and not plan.prefill else self.config.block_headroom
                if seqs_left < 1 or n > tokens_left or blocks + headroom > self.pool.n_free:
                    break
                self.waiting.remove(r)
                r.block_table = BlockTable(self.pool)
                r.block_table.adopt(matched)
                r.block_table.extend(n)
                self._note_hit(r, plan, matched)
                r.scheduled_tokens = n
                r.state = "running"
                if r.first_scheduled_time is None:
                    r.first_scheduled_time = now
                if r.n_preemptions:
                    r.n_recomputed_tokens += n
                self.running.append(r)
                plan.prefill.append(r)
                seqs_left -= 1
                tokens_left -= n
        return plan

    # ---- prefix caching (task 12) ----------------------------------------------------------
    def _match_prefix(self, r: Request) -> list[int]:
        """Cached full blocks holding the start of `r`'s tokens. At least one token is always left to compute, because
        the request's next token comes from the logits of its last position."""
        if self.cache is None:
            return []
        return self.cache.lookup(r.tokens, (len(r.tokens) - 1) // self.pool.block_size)

    def _note_hit(self, r: Request, plan: Plan, matched: list[int]) -> None:
        bs = self.pool.block_size
        r.num_computed_tokens = len(matched) * bs
        r.n_cached_tokens = len(matched) * bs
        r.n_registered_blocks = len(matched)
        plan.prefix_hit_tokens += len(matched) * bs
        if self.cache is not None:
            self.cache.note_query(len(r.tokens), len(r.tokens) // bs, len(matched))

    # ---- chunked prefill (task 11) -------------------------------------------------------
    def _plan_chunked(self, plan: Plan, now: float) -> Plan:
        """The same four steps, with one idea changed: a request always has *uncomputed tokens*
        (`len(tokens) - num_computed_tokens`), and an iteration computes at most `prefill_chunk_tokens` of them
        (a decode step is the case where one token is left). A token is sampled only when the chunk reaches the end.
        Decode rows are never starved by a prefill: a prefilling request may use only the budget that the decode rows
        still waiting in the queue do not need."""
        bs, chunk = self.pool.block_size, self.config.prefill_chunk_tokens
        tokens_left = self.config.max_num_batched_tokens
        queue = sorted(self.running, key=lambda x: x.sort_key)           # best first
        while queue:
            r = queue.pop(0)
            remaining = len(r.tokens) - r.num_computed_tokens
            if remaining == 1:
                n = 1
            else:
                reserved = sum(1 for x in queue if len(x.tokens) - x.num_computed_tokens == 1)
                n = min(remaining, chunk, tokens_left - reserved)
            if n < 1:
                r.scheduled_tokens = 0
                continue                                                  # no budget this iteration; it stays running, unscheduled
            while self._blocks_needed(r, n) > self.pool.n_free:
                victim = queue.pop() if queue else r                      # the worst request not yet served
                self._preempt(victim)
                plan.preempted.append(victim)
                if victim is r:
                    break
            else:
                r.block_table.extend(n)
                r.scheduled_tokens = n
                tokens_left -= n
                (plan.decode if remaining == 1 else plan.prefill).append(r)

        if not plan.preempted:
            seqs_left = self.config.max_num_seqs - len(self.running)
            # blocks already promised to prompts that are still being prefilled: they are not allocated yet, but a new
            # admission must not spend them
            committed = sum(max(0, -(-len(x.tokens) // bs) - len(x.block_table.blocks))
                            for x in self.running if len(x.tokens) - x.num_computed_tokens > 1)
            for r in list(self.waiting):
                matched = self._match_prefix(r)
                total = len(r.tokens) - len(matched) * bs                # tokens still to compute
                first = min(total, chunk, tokens_left)
                headroom = 0 if not self.running else self.config.block_headroom
                new_blocks = -(-len(r.tokens) // bs) - len(matched) + sum(1 for b in matched if self.pool.refcount(b) == 0)
                if seqs_left < 1 or first < 1 or new_blocks + headroom + committed > self.pool.n_free:
                    break
                self.waiting.remove(r)
                r.block_table = BlockTable(self.pool)
                r.block_table.adopt(matched)
                r.block_table.extend(first)
                self._note_hit(r, plan, matched)
                r.scheduled_tokens = first
                r.state = "running"
                if r.first_scheduled_time is None:
                    r.first_scheduled_time = now
                if r.n_preemptions:
                    r.n_recomputed_tokens += total
                self.running.append(r)
                plan.prefill.append(r)
                committed += max(0, -(-len(r.tokens) // bs) - len(r.block_table.blocks))
                seqs_left -= 1
                tokens_left -= first
        return plan

    def _blocks_needed(self, r: Request, n: int) -> int:
        """Blocks `r` must still take from the pool to hold `n` more tokens."""
        return -(-(r.block_table.length + n) // self.pool.block_size) - len(r.block_table.blocks)

    def _free(self, r: Request) -> None:
        if r.block_table is not None:
            r.block_table.free()
            r.block_table = None

    def _preempt(self, r: Request) -> None:
        self._free(r)
        r.num_computed_tokens = 0
        r.scheduled_tokens = 0
        r.n_registered_blocks = 0
        r.state = "waiting"
        r.n_preemptions += 1
        self.running.remove(r)
        self._insert_waiting(r)
