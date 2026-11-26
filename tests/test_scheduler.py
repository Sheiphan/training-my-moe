"""The scheduler as exact schedules (inference spec task 10, Requirement 5). No model is involved: requests are
hand-built, and `advance` plays the part of the engine (it gives each planned request one token and finishes it at
its limit). Every expectation below was worked out on paper first (math doc 055)."""
import pytest

from qwenmoe.config import EngineConfig
from qwenmoe.infer.paged_cache import BlockPool
from qwenmoe.infer.request import QueueFull, Request, SamplingParams
from qwenmoe.infer.scheduler import Scheduler

MAX_SEQ = 16


def make(num_blocks=16, block_size=4, **kw):
    cfg = EngineConfig(**{"block_size": block_size, "num_blocks": num_blocks, "max_num_seqs": 4, "max_num_batched_tokens": MAX_SEQ,
                          "prefill_chunk_tokens": MAX_SEQ, "block_headroom": 0, "max_queue": 8, **kw})
    pool = BlockPool(num_blocks, block_size)
    return Scheduler(cfg, pool, MAX_SEQ), pool


def req(i, prompt, arrival=0.0, new=2, priority=0, **kw):
    return Request(id=i, prompt_ids=list(range(prompt)), params=SamplingParams(max_new_tokens=new), arrival_time=arrival,
                   priority=priority, **kw)


def advance(plan):
    """What the engine does after the forward: one token per planned request, finish at the limit."""
    for r in plan.prefill + plan.decode:
        r.output_ids.append(0)
        r.num_computed_tokens = r.block_table.length
        if len(r.output_ids) >= r.params.max_new_tokens:
            r.state, r.finish_reason = "finished", "length"


def ids(rs):
    return [r.id for r in rs]


# ---- admission --------------------------------------------------------------------------

def test_admission_stops_at_max_num_seqs_and_resumes_when_a_slot_frees():
    s, pool = make(max_num_seqs=2)
    for i, n in enumerate([5, 6, 7]):
        s.add(req(i, n, arrival=float(i)))
    p0 = s.schedule(0.0)
    assert ids(p0.prefill) == [0, 1] and ids(p0.decode) == [] and p0.prefill_tokens == 11
    assert pool.n_used == 2 + 2                                      # ceil(5/4) + ceil(6/4)
    advance(p0)
    p1 = s.schedule(1.0)
    assert ids(p1.decode) == [0, 1] and ids(p1.prefill) == [] and ids(s.waiting) == [2]      # still no free sequence slot
    advance(p1)                                                       # both reach their 2-token limit
    p2 = s.schedule(2.0)
    assert ids(p2.retired) == [0, 1] and ids(p2.prefill) == [2] and p2.decode == []
    assert pool.n_used == 2                                           # only request 2's ceil(7/4) = 2 blocks remain


def test_the_token_budget_counts_decode_tokens_and_prompt_tokens_together():
    s, _ = make()                                                     # max_num_batched_tokens == 16
    s.add(req(0, 10, arrival=0.0, new=4))
    s.add(req(1, 8, arrival=1.0, new=4))
    p0 = s.schedule(0.0)
    assert ids(p0.prefill) == [0]                                     # 10 fits; 8 does not fit in the remaining 6
    advance(p0)
    p1 = s.schedule(1.0)
    assert ids(p1.decode) == [0] and ids(p1.prefill) == [1] and p1.batched_tokens == 1 + 8      # 16 - 1 decode = 15 left >= 8


def test_strict_fcfs_a_small_request_never_overtakes_a_large_one_ahead_of_it():
    s, _ = make(max_num_seqs=8)
    for i in range(2):
        s.add(req(i, 3, arrival=float(i), new=6))
    advance(s.schedule(0.0))
    s.add(req(2, 15, arrival=2.0))                                    # needs 15 tokens
    s.add(req(3, 3, arrival=3.0))                                     # would fit in the 14 left, but is behind request 2
    p = s.schedule(2.0)
    assert ids(p.decode) == [0, 1] and ids(p.prefill) == []          # 16 - 2 = 14 < 15, and request 3 must wait behind it
    assert ids(s.waiting) == [2, 3]


def test_headroom_blocks_stay_free_after_each_admission_except_into_an_empty_batch():
    s, pool = make(num_blocks=6, block_headroom=2)
    for i in range(3):
        s.add(req(i, 8, arrival=float(i)))                            # 2 blocks each
    p = s.schedule(0.0)
    # request 0 enters an empty batch: no headroom needed (2 free blocks would be left anyway: 6 - 2 = 4).
    # request 1 needs 2 + 2 headroom = 4 <= 4 free -> admitted. request 2 needs 4 > 2 free -> waits.
    assert ids(p.prefill) == [0, 1] and ids(s.waiting) == [2] and pool.n_free == 2


def test_a_request_that_needs_the_whole_pool_can_still_enter_an_empty_batch():
    s, pool = make(num_blocks=4, block_headroom=1)
    s.add(req(0, 15))                                                 # 4 blocks = the whole pool; 4 + 1 headroom > 4
    p = s.schedule(0.0)
    assert ids(p.prefill) == [0] and pool.n_free == 0


def test_priority_beats_arrival_and_arrival_breaks_ties():
    s, _ = make(max_num_seqs=1)
    s.add(req(0, 3, arrival=0.0, priority=2))
    s.add(req(1, 3, arrival=1.0, priority=0))
    s.add(req(2, 3, arrival=2.0, priority=0))
    assert ids(s.waiting) == [1, 2, 0]
    assert ids(s.schedule(2.0).prefill) == [1]


# ---- decode slots -----------------------------------------------------------------------

def test_a_decode_step_takes_a_new_block_exactly_when_the_last_one_is_full():
    s, pool = make(block_size=4)
    s.add(req(0, 4, new=8))                                           # 4 tokens fill block 0 exactly
    advance(s.schedule(0.0))
    assert pool.n_used == 1
    used = []
    for t in range(1, 6):
        plan = s.schedule(float(t))
        used.append(pool.n_used)
        advance(plan)
    # the table holds 5, 6, 7, 8, 9 tokens after the five reservations: blocks 2, 2, 2, 2, 3
    assert used == [2, 2, 2, 2, 3]


# ---- preemption -------------------------------------------------------------------------

def test_the_latest_arrival_is_preempted_keeps_its_arrival_time_and_returns_later():
    s, pool = make(num_blocks=4)
    r0, r1 = req(0, 7, arrival=0.0, new=8), req(1, 7, arrival=1.0, new=8)
    s.add(r0)
    s.add(r1)
    p0 = s.schedule(0.0)                                              # 2 blocks each: the pool (4) is full
    assert ids(p0.prefill) == [0, 1] and pool.n_free == 0
    advance(p0)
    p1 = s.schedule(1.0)                                              # length 7 -> feeding fills slot 8 of the 2nd block: no new block
    assert ids(p1.decode) == [0, 1] and p1.preempted == []
    advance(p1)
    p2 = s.schedule(2.0)                                              # length 8 -> both need a 3rd block, none free
    assert ids(p2.preempted) == [1] and ids(p2.decode) == [0] and p2.prefill == []
    assert (r1.state, r1.arrival_time, r1.num_computed_tokens, r1.block_table, r1.n_preemptions) == ("waiting", 1.0, 0, None, 1)
    assert ids(s.waiting) == [1] and pool.n_used == 3                 # request 0 now holds ceil(9/4) = 3 blocks
    assert len(r1.output_ids) == 2                                    # what it had generated is kept, to be recomputed
    advance(p2)
    p3 = s.schedule(3.0)
    assert ids(p3.decode) == [0] and p3.prefill == []                 # 9 tokens need 3 blocks, 1 free: not admitted yet
    # run request 0 to its limit; then request 1 is re-admitted and recomputes prompt + 2 generated tokens
    plan = p3
    for t in range(4, 20):
        advance(plan)
        plan = s.schedule(float(t))
        if plan.prefill:
            break
    assert ids(plan.prefill) == [1] and r0.state == "finished" and r0 in plan.retired
    assert plan.prefill_tokens == 9 and r1.n_recomputed_tokens == 9      # 7 prompt + 2 generated before the eviction


def test_the_victim_is_the_worst_of_several_not_merely_another_one():
    s, pool = make(num_blocks=6)
    rs = [req(i, 5, arrival=float(i), new=8) for i in range(3)]      # 2 blocks each: the pool (6) is full
    for r in rs:
        s.add(r)
    p0 = s.schedule(0.0)
    assert ids(p0.prefill) == [0, 1, 2] and pool.n_free == 0
    advance(p0)
    for t in range(1, 4):                                             # lengths 5 -> 8 stay inside the 2 blocks each
        plan = s.schedule(float(t))
        assert plan.preempted == [] and ids(plan.decode) == [0, 1, 2]
        advance(plan)
    plan = s.schedule(4.0)                                            # length 8: all three need a 3rd block; none free
    assert ids(plan.preempted) == [2], "the victim must be the latest arrival, not request 1"
    assert ids(plan.decode) == [0, 1] and pool.n_free == 0            # the two blocks it frees go to requests 0 and 1


def test_among_several_the_victim_is_the_lowest_priority_even_if_it_arrived_first():
    s, pool = make(num_blocks=6)
    rs = [req(0, 5, arrival=0.0, new=8, priority=0), req(1, 5, arrival=1.0, new=8, priority=1), req(2, 5, arrival=2.0, new=8, priority=0)]
    for r in rs:
        s.add(r)
    p0 = s.schedule(0.0)
    assert ids(p0.prefill) == [0, 2, 1]                               # priority first, then arrival
    advance(p0)
    for t in range(1, 4):
        advance(s.schedule(float(t)))
    plan = s.schedule(4.0)
    assert ids(plan.preempted) == [1] and ids(plan.decode) == [0, 2]


def test_nobody_is_admitted_in_an_iteration_that_preempted():
    s, pool = make(num_blocks=4)
    for i, arr in enumerate((0.0, 1.0)):
        s.add(req(i, 7, arrival=arr, new=8))
    advance(s.schedule(0.0))
    advance(s.schedule(1.0))
    s.add(req(2, 2, arrival=1.5))                                     # tiny: would fit in the 2 blocks the eviction frees
    p = s.schedule(2.0)
    assert ids(p.preempted) == [1] and p.prefill == []                # but it must wait one iteration
    assert ids(s.waiting) == [1, 2]                                   # request 1 (arrival 1.0) ahead of request 2 (1.5)


def test_a_worse_priority_request_is_preempted_before_a_later_arrival_of_better_priority():
    s, _ = make(num_blocks=4)
    a = req(0, 7, arrival=0.0, new=8, priority=1)                     # earlier but less urgent
    b = req(1, 7, arrival=1.0, new=8, priority=0)
    s.add(a)
    s.add(b)
    advance(s.schedule(0.0))
    advance(s.schedule(1.0))
    p = s.schedule(2.0)
    assert ids(p.preempted) == [0] and ids(p.decode) == [1]


def test_the_last_request_preempts_itself_if_it_alone_cannot_get_a_block():
    s, pool = make(num_blocks=4)
    r = req(0, 7, new=8)
    s.add(r)
    advance(s.schedule(0.0))
    # shrink the pool under it: another owner takes the free blocks, so the running request has nobody else to evict
    hog = [pool.allocate(), pool.allocate()]
    advance(s.schedule(1.0))                                          # 7 -> 8 tokens: still inside its 2 blocks
    p = s.schedule(2.0)                                               # needs a 3rd block; none free; no other request
    assert ids(p.preempted) == [0] and p.decode == [] and r.state == "waiting"
    for b in hog:
        pool.free(b)


def test_a_better_ordered_waiting_request_still_waits_one_iteration_after_an_eviction():
    s, pool = make(num_blocks=5, max_num_batched_tokens=24, prefill_chunk_tokens=24)
    r0 = req(0, 8, arrival=0.0, new=8, priority=0)                    # length 8: needs a 3rd block as soon as it decodes
    r1 = req(1, 10, arrival=1.0, new=8, priority=1)                   # the worst: the victim
    s.add(r0)
    s.add(r1)
    p0 = s.schedule(0.0)
    assert ids(p0.prefill) == [0, 1] and pool.n_free == 0             # 2 + 3 blocks: the pool (5) is full
    advance(p0)
    w = req(2, 2, arrival=2.0, new=4, priority=0)                     # small, and ahead of request 1 in the waiting order
    s.add(w)
    p1 = s.schedule(1.0)
    assert ids(p1.preempted) == [1] and ids(p1.decode) == [0]
    assert pool.n_free == 2                                           # 3 freed, 1 taken by request 0: room for w (1 block)...
    assert p1.prefill == [] and ids(s.waiting) == [2, 1]              # ...but nobody is admitted in an iteration that evicted
    advance(p1)
    p2 = s.schedule(2.0)
    assert 2 in ids(p2.prefill)                                       # the next iteration admits it


# ---- cancel, timeout, queue --------------------------------------------------------------

def test_cancelling_a_running_request_frees_its_blocks_by_the_next_iteration():
    s, pool = make()
    s.add(req(0, 9, new=6))
    advance(s.schedule(0.0))
    held = pool.n_used
    assert held == 3 and s.cancel(0)
    assert pool.n_used == held                                        # not yet: the free happens at the start of schedule()
    p = s.schedule(1.0)
    assert ids(p.retired) == [0] and pool.n_used == 0 and s.running == []
    assert s.waiting == [] and p.decode == []


def test_cancelling_a_waiting_request_removes_it_and_an_unknown_or_finished_one_returns_false():
    s, _ = make(max_num_seqs=1)
    r0, r1 = req(0, 3, new=1), req(1, 3, arrival=1.0)
    s.add(r0)
    s.add(r1)
    p = s.schedule(0.0)
    assert s.cancel(1) and not s.cancel(99)
    advance(p)                                                        # request 0 finished with its first token
    assert not s.cancel(0)                                            # already finished: nothing to cancel
    p1 = s.schedule(1.0)
    assert ids(p1.retired) == [0, 1] and s.is_idle
    assert (r0.finish_reason, r1.state, r1.finish_reason) == ("length", "aborted", "cancelled")


def test_a_timeout_aborts_waiting_and_running_requests_at_the_stated_time():
    s, pool = make(max_num_seqs=1)
    s.add(req(0, 3, arrival=0.0, new=9, timeout_s=5.0))
    s.add(req(1, 3, arrival=0.0, new=9, timeout_s=3.0))              # waits behind request 0
    advance(s.schedule(0.0))
    p = s.schedule(2.99)
    assert ids(p.decode) == [0] and ids(s.waiting) == [1]
    r1 = s.waiting[0]
    p = s.schedule(3.0)                                               # request 1's deadline: arrival 0 + 3.0
    assert r1.state == "aborted" and r1.finish_reason == "timeout" and ids(p.retired) == [1]
    p = s.schedule(5.0)
    assert ids(p.retired) == [0] and pool.n_used == 0 and s.is_idle


def test_the_waiting_queue_is_bounded():
    s, _ = make(max_queue=2, max_num_seqs=1)
    s.add(req(0, 3))
    s.add(req(1, 3))
    with pytest.raises(QueueFull):
        s.add(req(2, 3))
    s.schedule(0.0)                                                   # request 0 leaves the queue
    s.add(req(2, 3))


# ---- construction -----------------------------------------------------------------------

def test_constructor_refuses_settings_that_would_deadlock():
    pool = BlockPool(16, 4)
    ok = dict(block_size=4, num_blocks=16, max_num_batched_tokens=MAX_SEQ, prefill_chunk_tokens=MAX_SEQ)
    with pytest.raises(ValueError, match="never be re-admitted"):
        Scheduler(EngineConfig(**{**ok, "max_num_batched_tokens": 8, "prefill_chunk_tokens": 8}), pool, MAX_SEQ)
    with pytest.raises(ValueError, match="fewer than one full-length"):
        Scheduler(EngineConfig(**ok), BlockPool(2, 4), MAX_SEQ)
    # with chunking a preempted request is re-admitted a chunk at a time, so the whole-prompt budget rule no longer applies...
    small = {**ok, "max_num_batched_tokens": 8, "prefill_chunk_tokens": 8, "chunked_prefill": True, "max_num_seqs": 4}
    Scheduler(EngineConfig(**small), pool, MAX_SEQ)
    # ...but the decode rows alone must still fit an iteration
    with pytest.raises(ValueError, match="decode rows alone"):
        Scheduler(EngineConfig(**{**small, "max_num_seqs": 9}), pool, MAX_SEQ)
    with pytest.raises(ValueError, match="block_size"):
        Scheduler(EngineConfig(**ok), BlockPool(16, 8), MAX_SEQ)


def test_a_prompt_with_no_room_to_generate_is_refused():
    s, _ = make()
    with pytest.raises(ValueError):
        s.add(req(0, MAX_SEQ))
    with pytest.raises(ValueError):
        s.add(Request(id=1, prompt_ids=[], params=SamplingParams(), arrival_time=0.0))
