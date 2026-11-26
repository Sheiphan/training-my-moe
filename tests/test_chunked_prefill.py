"""Chunked prefill (inference spec task 11, Requirement 5.4).

A long prompt is computed `prefill_chunk_tokens` at a time, mixed with the decode rows of everyone else, instead of
in one iteration that stalls them. Four kinds of test: (1) exact schedules from the scheduler, worked out by hand
(math doc 056); (2) engine timelines with a stub runner; (3) the `generate()` oracle for prompts shorter than, equal
to and longer than the chunk, on and off a block boundary; (4) a seeded random loop with chunking on.
"""
import random

import pytest

from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import FakeClock
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.paged_cache import BlockPool
from qwenmoe.infer.request import Request, SamplingParams
from qwenmoe.infer.scheduler import Scheduler
from qwenmoe.model.generate import generate
from tests.test_engine import StubRunner
from tests.test_infer_batch import TOK, VARIANTS, model_for

MAX_SEQ = 16


def make(chunk=4, budget=6, seqs=5, blocks=16, bs=4, chunked=True, **kw):
    cfg = EngineConfig(block_size=bs, num_blocks=blocks, max_num_seqs=seqs, max_num_batched_tokens=budget,
                       prefill_chunk_tokens=chunk, block_headroom=0, chunked_prefill=chunked, **kw)
    pool = BlockPool(blocks, bs)
    return Scheduler(cfg, pool, MAX_SEQ), pool


def req(i, prompt, arrival=0.0, new=10, priority=0):
    return Request(id=i, prompt_ids=list(range(prompt)), params=SamplingParams(max_new_tokens=new), arrival_time=arrival, priority=priority)


def advance(plan):
    """What the engine does after the forward: a token only for a request whose chunk reached the end of its tokens."""
    for r in plan.prefill + plan.decode:
        completes = r.num_computed_tokens + r.scheduled_tokens == len(r.tokens)
        r.num_computed_tokens = r.block_table.length
        if completes:
            r.output_ids.append(0)
            if len(r.output_ids) >= r.params.max_new_tokens:
                r.state, r.finish_reason = "finished", "length"


def ids(rs):
    return [r.id for r in rs]


# ---- (1) exact schedules ---------------------------------------------------------------------------------------------

def test_a_long_prompt_is_split_into_chunks_beside_the_decode_rows_of_everyone_else():
    s, pool = make(chunk=4, budget=6)
    d1, d2 = req(1, 2, arrival=0.0), req(2, 2, arrival=0.1)
    s.add(d1)
    s.add(d2)
    p = s.schedule(0.0)
    assert ids(p.prefill) == [1, 2] and p.decode == [] and (d1.scheduled_tokens, d2.scheduled_tokens) == (2, 2)
    advance(p)                                                         # both now hold 1 generated token: decode state
    long = req(3, 10, arrival=1.0, new=2)
    s.add(long)
    expected = [                                                       # (decode ids, chunk of the long prompt, its blocks after, batched tokens)
        ([1, 2], 4, 1, 6),                                             # 2 decodes + chunk 4 = the whole budget of 6
        ([1, 2], 4, 2, 6),
        ([1, 2], 2, 3, 4),                                             # the last chunk: 10 = 4 + 4 + 2
    ]
    for t, (dec, chunk, blocks, batched) in enumerate(expected, start=1):
        p = s.schedule(float(t))
        assert ids(p.decode) == dec, f"iteration {t}: both short requests keep decoding"
        assert ids(p.prefill) == [3] and long.scheduled_tokens == chunk
        assert (len(long.block_table.blocks), p.batched_tokens) == (blocks, batched)
        advance(p)
    assert len(long.output_ids) == 1                                   # the first token came only with the last chunk
    p = s.schedule(4.0)
    assert ids(p.decode) == [1, 2, 3] and p.prefill == []             # now it decodes like the others


def test_without_chunking_the_same_prompt_takes_one_iteration_that_computes_it_whole():
    s, _ = make(chunk=4, budget=16, chunked=False)
    for i, arr in ((1, 0.0), (2, 0.1)):
        s.add(req(i, 2, arrival=arr))
    p = s.schedule(0.0)
    for r in p.prefill:
        r.output_ids.append(0)
    s.add(req(3, 10, arrival=1.0, new=2))
    p = s.schedule(1.0)
    assert ids(p.decode) == [1, 2] and ids(p.prefill) == [3] and p.prefill_tokens == 10     # 10 tokens at once: the stall


def test_a_chunk_boundary_on_a_block_boundary_and_one_inside_a_block():
    for chunk, lengths in ((4, [4, 8, 10]), (3, [3, 6, 9, 10])):        # table length after each chunk of a 10-token prompt, blocks of 4
        s, pool = make(chunk=chunk, budget=chunk, seqs=1)
        r = req(1, 10, new=2)
        s.add(r)
        seen, blocks = [], []
        for t in range(len(lengths)):
            p = s.schedule(float(t))
            seen.append(r.block_table.length)
            blocks.append(len(r.block_table.blocks))
            advance(p)
        assert seen == lengths
        assert blocks == [-(-n // 4) for n in lengths]                 # ceil(length / 4): a new block exactly when a chunk crosses a boundary
    # chunk 4 = block size: every boundary is a block boundary, so blocks fill exactly: 1, 2, then 3 for the 2-token tail
    # chunk 3: the 2nd chunk (3 -> 6) starts inside block 1 and ends inside block 2


def test_decode_rows_are_never_starved_by_a_prefilling_request_ahead_of_them():
    s, _ = make(chunk=6, budget=6, seqs=5)
    shorts = [req(i, 1, arrival=0.0, priority=1) for i in range(1, 5)]
    for r in shorts:
        s.add(r)
    advance(s.schedule(0.0))                                           # four 1-token prompts: now four decode rows
    long = req(5, 12, arrival=1.0, priority=0, new=2)                  # more urgent, so it is served before them in the queue
    s.add(long)
    p = s.schedule(1.0)
    assert ids(p.decode) == [1, 2, 3, 4] and long.scheduled_tokens == 2     # 6 - 4 decodes = 2 tokens of the prompt
    advance(p)
    for t in range(2, 6):
        p = s.schedule(float(t))
        assert ids(p.decode) == [1, 2, 3, 4], "a more urgent prefilling request must not take the decode rows' budget"
        assert long.scheduled_tokens == 2 and p.batched_tokens == 6
        advance(p)
    assert long.num_computed_tokens == 2 * 5 and long.output_ids == []        # 2 tokens a iteration for 5 iterations: 2 of its 12 are still to come


def test_admission_does_not_spend_blocks_promised_to_a_prompt_still_being_prefilled():
    s, pool = make(chunk=4, budget=8, blocks=4, seqs=4)                # 4 blocks of 4 = 16 slots
    a, b = req(1, 15, arrival=0.0, new=1), req(2, 6, arrival=1.0, new=1)
    s.add(a)
    s.add(b)
    p = s.schedule(0.0)
    # a (15 tokens = 4 blocks in all) is admitted with its first chunk (1 block allocated, 3 promised); b needs 2 blocks
    # and only 3 - 3 = 0 are unpromised: it must wait, or a would be starved of the blocks it was admitted on
    assert ids(p.prefill) == [1] and ids(s.waiting) == [2] and pool.n_used == 1


def test_a_request_mid_prefill_can_be_preempted_and_starts_over():
    # 6 blocks of 4. A: 7-token prompt, long output. B: 14-token prompt (4 blocks in all). By hand:
    #   it 0   A admitted with chunk 4 (1 block)
    #   it 1   A's chunk 3 -> 7 tokens, 2 blocks; B admitted (4 free >= 4 needed), first chunk 4: 1 block, 3 promised
    #   it 2   A decodes (7 -> 8, still in its 2nd block); B chunk 2 (4 -> 8): 2nd block
    #   it 3   A decodes (8 -> 9): TAKES a 3rd block; B chunk 3 (8 -> 12): the last free block
    #   it 4   A decodes (9 -> 10); B needs a 4th block for tokens 12-13: none free, nobody worse to evict -> B evicts itself
    s, pool = make(chunk=4, budget=8, blocks=6, seqs=4)
    a, b = req(1, 7, arrival=0.0, new=9), req(2, 14, arrival=1.0, new=2)
    s.add(a)
    advance(s.schedule(0.0))
    s.add(b)
    plans = []
    for t in range(1, 5):
        p = s.schedule(float(t))
        plans.append(p)
        if t < 4:
            advance(p)
    assert [r.id for r in plans[0].prefill] == [1, 2] and b.n_preemptions == 1
    assert b in plans[3].preempted and ids(plans[3].decode) == [1]
    assert b.num_computed_tokens == 0 and b.block_table is None and b.state == "waiting" and b.output_ids == []
    assert pool.n_used == 3                                            # only A's 3 blocks remain
    assert b.n_recomputed_tokens == 0                                  # counted when it is re-admitted, not when evicted


def test_a_chunk_that_needs_two_new_blocks_when_one_is_free_preempts_instead_of_raising():
    # 4 blocks of 4 = one full sequence. A 15-token prompt in chunks of 8: the first chunk takes 2 blocks, the second (7 tokens,
    # 8 -> 15) needs 2 more. Another owner takes one of the two free blocks in between, so only 1 is free for a need of 2.
    s, pool = make(chunk=8, budget=8, blocks=4, seqs=2)
    r = req(1, 15, new=2)
    s.add(r)
    advance(s.schedule(0.0))
    assert len(r.block_table.blocks) == 2 and pool.n_free == 2
    hog = pool.allocate()
    assert s._blocks_needed(r, 7) == 2 and pool.n_free == 1
    p = s.schedule(1.0)                                                # must not raise OutOfBlocks
    assert ids(p.preempted) == [1] and p.prefill == [] and r.state == "waiting" and r.num_computed_tokens == 0
    pool.free(hog)


def test_blocks_needed_is_the_new_blocks_a_chunk_will_cross_into():
    s, _ = make(chunk=8, budget=8, blocks=8, seqs=2)
    r = req(1, 9, new=2)
    s.add(r)
    s.schedule(0.0)                                                    # first chunk of 8: length 8, two blocks
    for n, need in ((1, 1), (4, 1), (5, 2), (8, 2)):                   # length 8 + n tokens against 2 blocks of 4
        assert s._blocks_needed(r, n) == need


def test_the_chunk_budget_never_exceeds_the_iteration_budget_or_the_chunk_size():
    s, _ = make(chunk=3, budget=7, seqs=6, blocks=32)
    for i in range(5):
        s.add(req(i, 11, arrival=float(i), new=3))
    for t in range(40):
        p = s.schedule(float(t))
        assert p.batched_tokens <= 7 and all(r.scheduled_tokens <= 3 for r in p.prefill)
        advance(p)
        if s.is_idle:
            break
    assert s.is_idle


# ---- (2) engine timelines with a stub runner ------------------------------------------------------------------------

def stub_engine(chunk, budget=6, seqs=4):
    clock = FakeClock()
    cfg = EngineConfig(block_size=4, num_blocks=16, max_num_seqs=seqs, max_num_batched_tokens=budget, prefill_chunk_tokens=chunk,
                       block_headroom=0, chunked_prefill=True)
    return Engine(StubRunner(), BlockPool(16, 4), cfg, 16, clock), clock


def test_the_long_prompts_first_token_comes_with_its_last_chunk_and_the_others_never_pause():
    eng, clock = stub_engine(chunk=4)
    short = eng.add_request([0, 1], SamplingParams(max_new_tokens=12))
    eng.step()                                                         # iteration 1: the short prompt prefills, first token
    long = eng.add_request([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], SamplingParams(max_new_tokens=2))
    history = []
    for _ in range(4):
        eng.step()
        history.append((len(short.output_ids), len(long.output_ids)))
    # iteration 2: long's chunk 1 (4 of 10), iteration 3: chunk 2 (8), iteration 4: chunk 3 (10) -> its first token, 5: decodes
    assert history == [(2, 0), (3, 0), (4, 1), (5, 2)]
    assert [s["prefill_tokens"] for s in eng.stats[1:5]] == [4, 4, 2, 0]
    assert [s["partial_prefills"] for s in eng.stats[1:5]] == [1, 1, 0, 0]
    assert [s["decode_tokens"] for s in eng.stats[1:5]] == [1, 1, 1, 2]


def test_partial_chunks_emit_no_token_event():
    eng, _ = stub_engine(chunk=3, budget=6)
    r = eng.add_request(list(range(8)), SamplingParams(max_new_tokens=2))
    events = eng.run_until_idle()
    assert [e.token_id for e in events if e.request_id == r.id] == [8, 9]                # exactly the two generated tokens
    assert [s["prefill_tokens"] for s in eng.stats[:3]] == [3, 3, 2]


def test_chunking_off_schedules_exactly_like_task_10_whatever_the_chunk_size_says():
    def run(**kw):
        clock = FakeClock()
        cfg = EngineConfig(block_size=4, num_blocks=16, max_num_seqs=2, max_num_batched_tokens=16, prefill_chunk_tokens=kw.pop("chunk", 16),
                           block_headroom=0, **kw)
        eng = Engine(StubRunner(), BlockPool(16, 4), cfg, 16, clock)
        reqs = [eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=n)) for n in (6, 2)]
        for it in range(1, 8):
            if it == 2:
                reqs.append(eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=2), arrival_time=clock.now()))
            eng.step()
            clock.advance(1.0)
        return [r.output_ids for r in reqs], [{k: v for k, v in s.items() if k != "partial_prefills"} for s in eng.stats]

    assert run() == run(chunk=3, chunked_prefill=False) == run(chunk=2, chunked_prefill=False)


# ---- (3) the oracle ---------------------------------------------------------------------------------------------------

def solo(model, prompt, n):
    return TOK.encode(generate(model, TOK, prompt, max_new_tokens=n, temperature=0, use_kv_cache=True))[len(TOK.encode(prompt)):]


def text(n):
    return ("abcdefghijklmnopqrstuvwxyz " * 3)[:n]


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("chunk", [3, 4, 8])                            # 4 and 8 are multiples of the block size 4; 3 is not
@pytest.mark.parametrize("blocks", [64, 9])                             # ample, and tight enough to preempt (a full sequence needs 8)
def test_every_request_equals_generate_alone_for_prompts_around_the_chunk_size(name, chunk, blocks):
    model = model_for(name)
    lengths = sorted({1, chunk - 1, chunk, chunk + 1, 2 * chunk, 2 * chunk + 1, 25})
    cfg = EngineConfig(block_size=4, num_blocks=blocks, max_num_seqs=4, max_num_batched_tokens=16, prefill_chunk_tokens=chunk,
                       block_headroom=1, chunked_prefill=True)
    eng = Engine.from_model(model, cfg)
    reqs = [(eng.add_request(TOK.encode(text(n)), SamplingParams(max_new_tokens=5)), n) for n in lengths]
    eng.run_until_idle()
    for r, n in reqs:
        assert r.output_ids == solo(model, text(n), 5), (name, chunk, blocks, n)
    assert eng.pool.n_used == 0 and all(r.state == "finished" for r, _ in reqs)
    assert any(s["partial_prefills"] for s in eng.stats), "no prompt was ever split: the chunked path was not exercised"


def test_one_request_alone_is_chunked_and_still_equals_generate():
    model = model_for("gqa_rope")
    for chunk in (1, 2, 5, 7):
        cfg = EngineConfig(block_size=4, num_blocks=64, max_num_seqs=1, max_num_batched_tokens=16, prefill_chunk_tokens=chunk,
                           chunked_prefill=True)
        eng = Engine.from_model(model, cfg)
        r = eng.add_request(TOK.encode(text(19)), SamplingParams(max_new_tokens=6))
        eng.run_until_idle()
        assert r.output_ids == solo(model, text(19), 6), chunk
        assert sum(1 for s in eng.stats if s["partial_prefills"]) == -(-19 // chunk) - 1      # all but the last chunk are partial


def test_a_request_with_a_repetition_penalty_and_a_stop_token_works_through_chunks():
    model = model_for("gqa_alibi")
    cfg = EngineConfig(block_size=4, num_blocks=64, max_num_seqs=4, max_num_batched_tokens=16, prefill_chunk_tokens=5, chunked_prefill=True)
    eng = Engine.from_model(model, cfg)
    base = solo(model, text(14), 8)
    a = eng.add_request(TOK.encode(text(14)), SamplingParams(max_new_tokens=8, stop_token_ids=(base[3],)))
    b = eng.add_request(TOK.encode(text(11)), SamplingParams(max_new_tokens=6, repetition_penalty=1.4))
    eng.run_until_idle()
    first = base.index(base[3])
    assert a.output_ids == base[: first + 1] and a.finish_reason == "stop"
    want = TOK.encode(generate(model, TOK, text(11), max_new_tokens=6, temperature=0, repetition_penalty=1.4))[len(TOK.encode(text(11))):]
    assert b.output_ids == want


# ---- (4) the random loop -----------------------------------------------------------------------------------------------

def test_random_chunked_runs_keep_every_invariant_and_match_the_oracle():
    total_preemptions, partials = 0, 0
    for seed in range(8):
        rng = random.Random(100 + seed)
        model = model_for("mla" if seed % 2 else "gqa_rope")
        chunk = rng.randint(1, 8)
        seqs = rng.randint(1, 5)
        budget = max(chunk, seqs, rng.randint(4, 16))
        cfg = EngineConfig(block_size=4, num_blocks=rng.randint(8, 10), max_num_seqs=seqs, max_num_batched_tokens=budget,
                           prefill_chunk_tokens=chunk, block_headroom=rng.randint(0, 2), chunked_prefill=True)
        eng = Engine.from_model(model, cfg)
        specs = []
        for _ in range(rng.randint(5, 10)):
            prompt = "".join(rng.choice("abcdefghij ") for _ in range(rng.randint(1, 22)))
            specs.append((rng.randint(0, 14), prompt, rng.randint(1, 10), rng.choice([0, 0, 1])))
        added = []
        for it in range(600):
            for at, prompt, new, prio in specs:
                if at == it:
                    added.append((eng.add_request(TOK.encode(prompt), SamplingParams(max_new_tokens=new), priority=prio), prompt, new))
            eng.step()
            sched, pool = eng.scheduler, eng.pool
            held = [b for r in sched.running if r.block_table for b in r.block_table.blocks]
            assert len(held) == len(set(held)) and pool.n_used == len(held), "a leak, or a block in two tables"
            assert all(r.block_table is None for r in sched.waiting)
            assert len(sched.running) <= cfg.max_num_seqs
            assert all(r.block_table.length == r.num_computed_tokens for r in sched.running if r.state == "running")
            if eng.stats:
                assert eng.stats[-1]["batched_tokens"] <= budget
            if it > 14 and not eng.has_unfinished:
                break
        assert not eng.has_unfinished and len(added) == len(specs) and eng.pool.n_used == 0
        for r, prompt, new in added:
            assert r.state == "finished" and r.output_ids == solo(model, prompt, new), (seed, chunk, prompt)
        total_preemptions += sum(r.n_preemptions for r, _, _ in added)
        partials += sum(s["partial_prefills"] for s in eng.stats)
    assert partials > 0 and total_preemptions > 0, "the loop never split a prompt or never preempted"
