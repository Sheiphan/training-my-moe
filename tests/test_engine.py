"""The continuous-batching engine (inference spec task 10, Requirement 5).

Three kinds of test. (1) An exact schedule from a stub runner whose logits are fixed, so the iteration-by-iteration
timeline of three requests is asserted, not timed. (2) The oracle: under greedy decoding every request equals
`generate()` alone, however the arrivals, pool size and preemptions fall. (3) A seeded random loop that checks the
block and batch invariants after every iteration.
"""
import json
import random

import pytest
import torch

from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import FakeClock
from qwenmoe.infer.engine import Engine, jsonl_sink
from qwenmoe.infer.paged_cache import BlockPool
from qwenmoe.infer.request import QueueFull, SamplingParams
from qwenmoe.model.generate import generate
from tests.test_infer_batch import PROMPTS, TOK, VARIANTS
from tests.test_infer_batch import model_for


def cfg(blocks=64, seqs=4, bs=4, tokens=32, headroom=1, **kw):
    return EngineConfig(block_size=bs, num_blocks=blocks, max_num_seqs=seqs, max_num_batched_tokens=tokens,
                        prefill_chunk_tokens=tokens, block_headroom=headroom, **kw)


class StubRunner:
    """Logits that put all mass on (last token + 1) % V: the model's answer is a pure function of the history."""
    V = 16

    def __init__(self):
        self.calls = []

    def _logits(self, reqs):
        out = torch.zeros(len(reqs), self.V)
        for i, r in enumerate(reqs):
            out[i, (r.tokens[-1] + 1) % self.V] = 1.0
        return out

    def prefill(self, reqs):
        self.calls.append(("prefill", [r.id for r in reqs]))
        return self._logits(reqs)

    def decode(self, reqs):
        self.calls.append(("decode", [r.id for r in reqs]))
        return self._logits(reqs)


def stub_engine(**kw):
    clock = FakeClock()
    c = cfg(seqs=kw.pop("seqs", 2), headroom=0, tokens=16, blocks=kw.pop("blocks", 16), **kw)
    pool = BlockPool(c.num_blocks, c.block_size)
    runner = StubRunner()
    return Engine(runner, pool, c, 16, clock), runner, clock


# ---- (1) the exact timeline of three requests (math doc 055, Part 2) ---------------------------------------------

def test_exact_timeline_of_three_requests_continuous_batching():
    eng, runner, clock = stub_engine()                                # 2 sequences at a time; blocks of 4 tokens
    a = eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=6))
    b = eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=2))
    events = []
    for it in range(1, 8):
        if it == 2:                                                   # C arrives at t = 1, between iterations 1 and 2
            c = eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=2), arrival_time=clock.now())
        events += eng.step()
        clock.advance(1.0)
    assert not eng.has_unfinished
    assert [(k, ids) for k, ids in runner.calls] == [
        ("prefill", [0, 1]),      # iteration 1: A and B enter together
        ("decode", [0, 1]),       # 2: B finishes (2 tokens); C has arrived but both slots are taken
        ("prefill", [2]),         # 3: B retired, C takes its slot at once: no waiting for A to finish
        ("decode", [0]),          #    (the same iteration: A decodes in its own forward)
        ("decode", [0, 2]),       # 4: C finishes
        ("decode", [0]),          # 5: C retired
        ("decode", [0]),          # 6: A finishes (6 tokens)
    ]
    assert a.token_times == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert b.token_times == [0.0, 1.0]
    assert c.token_times == [2.0, 3.0]
    assert [r.finish_reason for r in (a, b, c)] == ["length"] * 3
    assert c.first_scheduled_time == 2.0 and c.arrival_time == 1.0           # waited one iteration for a slot
    assert a.output_ids == [4, 5, 6, 7, 8, 9] and b.output_ids == [4, 5]      # stub: next = last + 1


def test_the_per_iteration_figures_of_that_timeline():
    eng, _, clock = stub_engine()
    eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=6))
    eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=2))
    for it in range(1, 8):
        if it == 2:
            eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=2), arrival_time=clock.now())
        eng.step()
        clock.advance(1.0)
    rows = [(s["running"], s["waiting"], s["prefill_tokens"], s["decode_tokens"], s["batched_tokens"], s["blocks_used"],
             s["retired"], s["finished"]) for s in eng.stats]
    assert rows == [
        (2, 0, 8, 0, 8, 2, 0, 0),     # 1: A, B prefilled: 4 tokens = 1 block each
        (2, 1, 0, 2, 2, 4, 0, 1),     # 2: both decode; each length 4 fills its block, so each takes a 2nd; B finishes
        (2, 0, 4, 1, 5, 3, 1, 0),     # 3: B retired (-2 blocks), C prefilled (+1), A decodes (length 5, no new block)
        (2, 0, 0, 2, 2, 4, 0, 1),     # 4: A (6) and C (4 -> a 2nd block) decode; C finishes
        (1, 0, 0, 1, 1, 2, 1, 0),     # 5: C retired
        (1, 0, 0, 1, 1, 3, 0, 1),     # 6: A's 9th token slot needs a 3rd block; A finishes
        (0, 0, 0, 0, 0, 0, 1, 0),     # 7: A retired; the pool is empty again
    ]
    assert [s["iteration"] for s in eng.stats] == list(range(1, 8)) and all(s["preemptions"] == 0 for s in eng.stats)


def test_stats_are_written_as_json_lines(tmp_path):
    clock = FakeClock()
    c = cfg(blocks=16, headroom=0, tokens=16)
    path = tmp_path / "stats.jsonl"
    eng = Engine(StubRunner(), BlockPool(16, 4), c, 16, clock, stats_sink=jsonl_sink(path))
    eng.add_request([0, 1, 2], SamplingParams(max_new_tokens=3))
    eng.run_until_idle()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == eng.stats and len(rows) == 4                       # prefill, decode, decode, retire
    assert {"iteration", "time", "running", "waiting", "batched_tokens", "blocks_used", "blocks_total", "preemptions"} <= set(rows[0])


def test_engine_level_cancel_frees_blocks_by_the_next_iteration_and_reports_the_reason():
    eng, _, clock = stub_engine()
    r = eng.add_request([0, 1, 2, 3, 4, 5], SamplingParams(max_new_tokens=9))
    eng.step()
    assert eng.pool.n_used == 2 and eng.cancel(r.id)
    assert eng.pool.n_used == 2
    events = eng.step()
    assert eng.pool.n_used == 0 and r.state == "aborted" and r.finish_reason == "cancelled"
    assert [(e.request_id, e.finished, e.reason, e.token_id) for e in events] == [(r.id, True, "cancelled", None)]
    assert not eng.has_unfinished


def test_a_timeout_uses_the_injected_clock():
    eng, _, clock = stub_engine()
    r = eng.add_request([0, 1, 2], SamplingParams(max_new_tokens=9), timeout_s=2.5)
    for _ in range(3):
        eng.step()
        clock.advance(1.0)                                            # after iteration 3 the clock reads 3.0
    assert r.state == "running"
    eng.step()                                                        # iteration 4 at t = 3.0 >= 2.5
    assert (r.state, r.finish_reason, r.finish_time) == ("aborted", "timeout", 3.0) and eng.pool.n_used == 0


def test_a_full_queue_is_an_error_and_does_not_use_an_id():
    eng, _, _ = stub_engine(max_queue=1, seqs=1)
    eng.add_request([0, 1, 2])
    with pytest.raises(QueueFull):
        eng.add_request([0, 1, 2])
    eng.step()
    assert eng.add_request([0, 1, 2]).id == 1                         # the refused one consumed no id


def test_a_request_may_not_ask_for_zero_tokens_or_a_bad_temperature():
    for bad in (dict(max_new_tokens=0), dict(temperature=-1.0), dict(top_p=0.0), dict(repetition_penalty=0.0)):
        with pytest.raises(ValueError):
            SamplingParams(**bad)


# ---- (2) the oracle: every request equals generate() alone -------------------------------------------------------

def solo(model, prompt, n, **kw):
    text = generate(model, TOK, prompt, max_new_tokens=n, temperature=0, use_kv_cache=True, **kw)
    return TOK.encode(text)[len(TOK.encode(prompt)):]


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("blocks", [64, 9])                           # ample, and tight enough to preempt (a full sequence needs 8)
def test_every_request_equals_generate_alone(name, blocks):
    model = model_for(name)
    eng = Engine.from_model(model, cfg(blocks=blocks, seqs=4))
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=8)) for p in PROMPTS[:6]]
    eng.run_until_idle()
    assert [r.output_ids for r in reqs] == [solo(model, p, 8) for p in PROMPTS[:6]]
    assert eng.pool.n_used == 0 and all(r.state == "finished" for r in reqs)
    if blocks == 9:
        assert sum(r.n_preemptions for r in reqs) > 0, "the tight pool never preempted, so recompute was not exercised"


def test_arrival_order_does_not_change_any_requests_tokens():
    model = model_for("gqa_rope")
    want = {p: solo(model, p, 7) for p in PROMPTS[:5]}
    for order in (PROMPTS[:5], PROMPTS[:5][::-1], [PROMPTS[i] for i in (2, 0, 4, 1, 3)]):
        eng = Engine.from_model(model, cfg(blocks=64, seqs=2))
        reqs = {p: eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=7)) for p in order}
        eng.run_until_idle()
        assert {p: r.output_ids for p, r in reqs.items()} == want


def test_requests_that_arrive_while_others_are_decoding_join_without_draining_the_batch():
    model = model_for("gqa_alibi")
    eng = Engine.from_model(model, cfg(blocks=64, seqs=4))
    first = eng.add_request(TOK.encode(PROMPTS[0]), SamplingParams(max_new_tokens=12))
    for _ in range(4):
        eng.step()
    assert len(first.output_ids) == 4
    late = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=6)) for p in PROMPTS[1:4]]
    eng.step()
    assert len(first.output_ids) == 5 and all(len(r.output_ids) == 1 for r in late)     # the old request kept decoding
    eng.run_until_idle()
    assert first.output_ids == solo(model, PROMPTS[0], 12)
    assert [r.output_ids for r in late] == [solo(model, p, 6) for p in PROMPTS[1:4]]


def test_a_preempted_request_recomputes_and_finishes_with_the_unpreempted_tokens():
    model = model_for("gqa_rope")
    eng = Engine.from_model(model, cfg(blocks=9, seqs=4, headroom=0))
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=14), arrival_time=float(i))
            for i, p in enumerate(PROMPTS[:4])]
    eng.run_until_idle()
    victims = [r for r in reqs if r.n_preemptions]
    assert victims and all(r.n_recomputed_tokens > 0 for r in victims)
    assert all(r.arrival_time == float(i) for i, r in enumerate(reqs))                  # eviction never rewrote an arrival time
    assert [r.output_ids for r in reqs] == [solo(model, p, 14) for p in PROMPTS[:4]]


def test_a_stop_token_ends_the_request_and_is_kept():
    model = model_for("gqa_rope")
    tokens = solo(model, PROMPTS[0], 10)
    eng = Engine.from_model(model, cfg())
    r = eng.add_request(TOK.encode(PROMPTS[0]), SamplingParams(max_new_tokens=10, stop_token_ids=(tokens[3],)))
    eng.run_until_idle()
    first = tokens.index(tokens[3])
    assert r.output_ids == tokens[: first + 1] and r.finish_reason == "stop"


def test_the_context_limit_ends_a_request_exactly_where_generate_does():
    model = model_for("gqa_rope")                                      # max_seq_len 32
    prompt = "a" * 29
    eng = Engine.from_model(model, cfg())
    r = eng.add_request(TOK.encode(prompt), SamplingParams(max_new_tokens=10))
    eng.run_until_idle()
    assert len(r.output_ids) == 3 and r.finish_reason == "context" and r.output_ids == solo(model, prompt, 10)
    with pytest.raises(ValueError):
        eng.add_request(TOK.encode("a" * 32))                          # no room to generate at all


def test_a_repetition_penalty_request_matches_generate_with_the_same_penalty():
    model = model_for("gqa_alibi")
    eng = Engine.from_model(model, cfg())
    mixed = [eng.add_request(TOK.encode(PROMPTS[0]), SamplingParams(max_new_tokens=8, repetition_penalty=1.4)),
             eng.add_request(TOK.encode(PROMPTS[1]), SamplingParams(max_new_tokens=8))]           # a plain greedy row beside it
    eng.run_until_idle()
    assert mixed[0].output_ids == solo(model, PROMPTS[0], 8, repetition_penalty=1.4)
    assert mixed[1].output_ids == solo(model, PROMPTS[1], 8)


def test_a_sampled_request_finishes_with_valid_tokens_beside_a_greedy_one():
    model = model_for("gqa_rope")
    eng = Engine.from_model(model, cfg())
    s = eng.add_request(TOK.encode(PROMPTS[0]), SamplingParams(max_new_tokens=9, temperature=0.9, top_k=5, top_p=0.9))
    g = eng.add_request(TOK.encode(PROMPTS[1]), SamplingParams(max_new_tokens=9))
    eng.run_until_idle()
    assert len(s.output_ids) == 9 and all(0 <= t < TOK.vocab_size for t in s.output_ids)
    assert g.output_ids == solo(model, PROMPTS[1], 9)                  # the sampled row did not disturb the greedy one


def test_cancelling_one_request_does_not_change_the_others():
    model = model_for("gqa_rope")
    eng = Engine.from_model(model, cfg(seqs=4))
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=9)) for p in PROMPTS[:4]]
    for _ in range(3):
        eng.step()
    assert eng.cancel(reqs[1].id)
    used = eng.pool.n_used
    eng.step()
    assert eng.pool.n_used < used + 4                                  # its blocks were freed at the start of this iteration
    eng.run_until_idle()
    assert reqs[1].state == "aborted" and reqs[1].finish_reason == "cancelled"
    for i in (0, 2, 3):
        assert reqs[i].output_ids == solo(model, PROMPTS[i], 9)
    assert eng.pool.n_used == 0


def test_priority_decides_who_is_served_first_but_never_changes_tokens():
    model = model_for("gqa_rope")
    eng = Engine.from_model(model, cfg(seqs=1))
    low = eng.add_request(TOK.encode(PROMPTS[0]), SamplingParams(max_new_tokens=4), priority=5, arrival_time=0.0)
    high = eng.add_request(TOK.encode(PROMPTS[1]), SamplingParams(max_new_tokens=4), priority=0, arrival_time=1.0)
    eng.run_until_idle()
    assert high.first_scheduled_time <= low.first_scheduled_time and high.token_times[0] <= low.token_times[0]
    assert (low.output_ids, high.output_ids) == (solo(model, PROMPTS[0], 4), solo(model, PROMPTS[1], 4))


# ---- (3) the random loop -----------------------------------------------------------------------------------------

def check_invariants(eng, c):
    sched, pool = eng.scheduler, eng.pool
    held = [b for r in sched.running if r.block_table for b in r.block_table.blocks]
    assert len(held) == len(set(held)), "a block is in two live tables"
    assert pool.n_used == len(held), "blocks are used that no running request holds (a leak)"
    assert all(pool.refcount(b) == 1 for b in held)
    assert all(r.block_table is None for r in sched.waiting), "a waiting request still holds blocks"
    assert len(sched.running) <= c.max_num_seqs
    if eng.stats:
        assert eng.stats[-1]["batched_tokens"] <= c.max_num_batched_tokens


def test_random_arrivals_lengths_and_pool_sizes_keep_every_invariant_and_match_the_oracle():
    total_preemptions = 0
    for seed in range(8):
        rng = random.Random(seed)
        model = model_for("mla" if seed % 2 else "gqa_rope")
        c = cfg(blocks=rng.randint(8, 12), seqs=rng.randint(1, 5), headroom=rng.randint(0, 2))
        eng = Engine.from_model(model, c)
        specs = []
        for i in range(rng.randint(4, 9)):
            prompt = "".join(rng.choice("abcdefghij ") for _ in range(rng.randint(1, 20)))
            specs.append((rng.randint(0, 14), prompt, rng.randint(1, 12), rng.choice([0, 0, 1])))     # (arrival iteration, text, new, priority)
        added = []
        for it in range(400):
            for at, prompt, new, prio in specs:
                if at == it:
                    added.append((eng.add_request(TOK.encode(prompt), SamplingParams(max_new_tokens=new), priority=prio), prompt, new))
            eng.step()
            check_invariants(eng, c)
            if it > 14 and not eng.has_unfinished:
                break
        assert not eng.has_unfinished and len(added) == len(specs)
        assert eng.pool.n_used == 0 and eng.pool.n_free == c.num_blocks
        for r, prompt, new in added:
            assert r.state == "finished"
            assert r.output_ids == solo(model, prompt, new), (seed, prompt)
        total_preemptions += sum(r.n_preemptions for r, _, _ in added)
    assert total_preemptions > 0, "no seed ever preempted, so the loop did not exercise eviction"
