"""Speculative decoding (inference spec task 14, Requirement 7).

The oracle is plain decoding: with speculation on, every request must finish with the tokens it gets with speculation
off, whatever the drafter, the draft length, the batch, the arrivals, the cache layout or the preemptions. Under
sampling the same holds for a *seeded* request (the draw for each committed token is the one plain decoding draws).

A drafter that guesses well is needed to exercise the interesting paths (accepting a long run, rejecting at each
possible position, rolling back across a block boundary), and a random tiny model never repeats itself on cue, so most
tests use `Script`: a drafter that proposes the true continuation (taken from a plain run), optionally wrong at a chosen
offset. That makes "all accepted", "rejected at j" and "rejected at once" deterministic instead of lucky.

Statistical test (`test_rejection_step_*`): a vocabulary of 4, `N = 40_000` draws, and a Pearson chi-square bound: with
3 degrees of freedom the 99.9th percentile is 16.27 (from the chi-square table), so a correct sampler fails one run in a
thousand; the seed is fixed, so the test is deterministic, and a wrong rule misses by far more (see the mutation list in
journal 059).
"""
import math

import pytest
import torch

from qwenmoe.config import EngineConfig
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.paged_cache import BlockPool, BlockTable, OutOfBlocks
from qwenmoe.infer.request import Request, SamplingParams
from qwenmoe.infer.speculative import (MTPDrafter, NgramDrafter, commit_greedy, commit_sampled, expected_tokens_per_forward,
                                       rejection_output_distribution, rejection_step)
from qwenmoe.model.kv_cache import build_kv_cache
from tests.test_infer_batch import PROMPTS, TOK, VARIANTS, model_for

V = TOK.vocab_size


def cfg(model, spec="ngram", k=4, blocks=64, seqs=4, bs=4, **kw):
    kw.setdefault("prefill_chunk_tokens", model.config.max_seq_len)
    return EngineConfig(block_size=bs, num_blocks=blocks, max_num_seqs=seqs, max_num_batched_tokens=model.config.max_seq_len,
                        speculative=spec, num_draft_tokens=k, **kw)


class Script:
    """Proposes the true continuation `truth[request id]` (what plain decoding produces), wrong at offset `wrong_at` of every draft
    if that is not None. Offset 0 is the token right after the last committed one."""
    needs_hidden = False

    def __init__(self, truth, wrong_at=None, limit=None):
        self.truth, self.wrong_at, self.limit = truth, wrong_at, limit
        self.proposed, self.asked = [], []

    def propose(self, req, k):
        self.asked.append((len(req.tokens), len(req.output_ids), k))
        n = len(req.output_ids)
        d = list(self.truth[req.id][n:n + (k if self.limit is None else min(k, self.limit))])
        if self.wrong_at is not None and self.wrong_at < len(d):
            d[self.wrong_at] = (d[self.wrong_at] + 1) % V
        self.proposed.append(len(d))
        return d

    def observe(self, rows, hidden, starts, counts):
        pass

    def release(self, req):
        pass


def run(model, prompts, n=12, spec="off", k=4, drafter=None, params=None, arrivals=None, **kw):
    """Add the prompts (optionally at given iterations), run to idle, return (outputs, engine, requests)."""
    c = cfg(model, spec, k, **kw)
    eng = Engine.from_model(model, c, drafter=drafter)
    reqs, pending = [], list(enumerate(prompts))
    it = 0
    while pending or eng.has_unfinished:
        while pending and (arrivals is None or arrivals[pending[0][0]] <= it):
            i, p = pending.pop(0)
            sp = params[i] if isinstance(params, list) else (params or SamplingParams(max_new_tokens=n))
            reqs.append(eng.add_request(TOK.encode(p), sp))
        eng.step()
        it += 1
        assert it < 2000
    return [r.output_ids for r in reqs], eng, reqs


# ---- the drafter -------------------------------------------------------------------------------------

def req(tokens):
    return Request(id=0, prompt_ids=list(tokens), params=SamplingParams(), arrival_time=0.0)


def test_ngram_proposes_what_followed_the_last_occurrence_of_the_suffix():
    d = NgramDrafter(max_n=2, min_n=1)
    assert d.propose(req([5, 6, 7, 8, 9, 5, 6]), 3) == [7, 8, 9]          # suffix (5,6) occurred at 0; 7 8 9 followed
    assert d.propose(req([5, 6, 7, 8, 9, 5, 6]), 2) == [7, 8]            # at most k


def test_ngram_prefers_the_longest_suffix_then_the_most_recent_occurrence():
    d = NgramDrafter(max_n=3, min_n=1)
    # suffix (1,2,3) occurs once, at 0 (then 4); the shorter suffix (3,) occurs later, at 4 (then 9). The longer suffix wins.
    assert d.propose(req([1, 2, 3, 4, 3, 9, 1, 2, 3]), 1) == [4]
    # no 3- or 2-gram match: the unigram (3,) occurs at 1 and at 4; the most recent earlier one (4) is followed by 9
    assert d.propose(req([7, 3, 4, 8, 3, 9, 6, 3]), 1) == [9]


def test_ngram_with_no_match_proposes_nothing():
    d = NgramDrafter()
    assert d.propose(req([1, 2, 3, 4]), 4) == []
    assert d.propose(req([1]), 4) == []


def test_ngram_continuation_may_run_into_the_suffix_itself():
    d = NgramDrafter(max_n=1, min_n=1)
    assert d.propose(req([4, 4, 4]), 3) == [4]                            # suffix (4,) last occurred at index 1; what followed it is tokens[2:] = [4]
    assert d.propose(req([4, 5, 4, 5, 4, 5]), 4) == [4, 5]               # suffix (5,) at index 3 is followed by the end; (4, 5) wins at 2: tokens[4:]


def test_ngram_bounds():
    with pytest.raises(ValueError):
        NgramDrafter(max_n=1, min_n=2)
    with pytest.raises(ValueError):
        NgramDrafter(max_n=3, min_n=0)


# ---- the greedy rule ---------------------------------------------------------------------------------

@pytest.mark.parametrize("target, draft, want", [
    ([1, 2, 3, 4], [1, 2, 3], [1, 2, 3, 4]),        # all accepted: k + 1 tokens, the last is the bonus
    ([1, 2, 3, 4], [1, 2, 9], [1, 2, 3]),           # the third guess is wrong: the model's own token replaces it
    ([1, 2, 3, 4], [9, 2, 3], [1]),                 # rejected at once: still one token
    ([5], [], [5]),                                 # no draft: an ordinary step
    ([1, 2, 3], [1, 9], [1, 2]),
])
def test_commit_greedy(target, draft, want):
    assert commit_greedy(target, draft) == want


def test_a_verify_always_commits_at_least_one_and_at_most_k_plus_one():
    for k in range(0, 5):
        for wrong in range(-1, k):
            draft = [7] * k
            target = [7] * (k + 1)
            if wrong >= 0:
                target[wrong] = 3
            got = commit_greedy(target, draft)
            assert 1 <= len(got) <= k + 1
            assert len(got) == (wrong if wrong >= 0 else k) + 1


# ---- the oracle: greedy output is identical with speculation on ----------------------------------------

@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("k", [1, 2, 4])
def test_ngram_greedy_is_token_identical_for_every_model_variant_and_draft_length(name, k):
    model = model_for(name)
    base, *_ = run(model, PROMPTS[:4], n=14)
    got, eng, _ = run(model, PROMPTS[:4], n=14, spec="ngram", k=k)
    assert got == base
    assert eng.spec_stats()["verify_iterations"] > 0, "no verify forward ran: this test proved nothing"


@pytest.mark.parametrize("wrong_at", [None, 0, 1, 2, 3])
@pytest.mark.parametrize("k", [1, 3, 5])
def test_scripted_drafts_accepted_or_rejected_at_every_offset_leave_the_output_unchanged(wrong_at, k):
    model = model_for()
    base, _, _ = run(model, PROMPTS[:4], n=14)
    script = Script(dict(enumerate(base)), wrong_at=wrong_at)
    got, eng, _ = run(model, PROMPTS[:4], n=14, spec="ngram", k=k, drafter=script)
    assert got == base
    st = eng.spec_stats()
    if wrong_at is None or wrong_at >= k:
        assert st["acceptance_rate"] == 1.0                                # every guess was right, so every one was accepted
    else:
        assert 0 < st["drafted"] and st["accepted"] < st["drafted"]       # a guess that is wrong at offset j is accepted up to j


def test_a_perfect_drafter_commits_k_plus_one_tokens_per_forward():
    model = model_for()
    base, _, _ = run(model, ["the quick"], n=21)
    k = 4
    got, eng, _ = run(model, ["the quick"], n=21, spec="ngram", k=k, drafter=Script(dict(enumerate(base))))
    assert got == base
    st = eng.spec_stats()
    # 21 tokens: 1 from the prefill, then 20 from decode steps of 5 tokens each (k + 1): exactly 4 verify forwards
    assert st["verify_iterations"] == 4 and st["plain_iterations"] == 0
    assert st["tokens_per_row_forward"] == k + 1 and st["acceptance_rate"] == 1.0


def test_arrivals_in_the_middle_and_a_small_batch_limit_do_not_change_the_output():
    model = model_for("gqa_alibi")
    arrivals = [0, 0, 2, 5, 6, 9]
    prompts = PROMPTS[:6]
    base, *_ = run(model, prompts, n=12, arrivals=arrivals, seqs=2)
    got, eng, _ = run(model, prompts, n=12, spec="ngram", k=3, arrivals=arrivals, seqs=2)
    assert got == base


@pytest.mark.parametrize("extra", [dict(chunked_prefill=True, prefill_chunk_tokens=5), dict(prefix_caching=True),
                                   dict(chunked_prefill=True, prefill_chunk_tokens=6, prefix_caching=True)])
def test_speculation_composes_with_chunked_prefill_and_prefix_caching(extra):
    model = model_for()
    prompts = ["the quick brown", "the quick brown fox", "the quick red", "the quick brown"]
    base, *_ = run(model, prompts, n=10, **extra)
    got, eng, _ = run(model, prompts, n=10, spec="ngram", k=3, **extra)
    assert got == base


def test_speculation_composes_with_preemption():
    model = model_for()
    base, _, breqs = run(model, PROMPTS[:5], n=12, blocks=10, seqs=5)
    assert sum(r.n_preemptions for r in breqs) > 0, "the pool is meant to be too small: this test needs preemptions"
    script = Script(dict(enumerate(base)), wrong_at=2)
    got, eng, reqs = run(model, PROMPTS[:5], n=12, spec="ngram", k=4, blocks=10, seqs=5, drafter=script)
    assert got == base
    got2, *_ = run(model, PROMPTS[:5], n=12, spec="ngram", k=4, blocks=10, seqs=5)
    assert got2 == base


# ---- the caps: a draft never lets a request run past what it may produce ---------------------------------

def test_a_long_draft_never_pushes_a_request_past_max_new_tokens():
    model = model_for()
    base, _, _ = run(model, ["abc"], n=12)
    for n in (1, 2, 3, 4, 7):
        script = Script(dict(enumerate(base)))
        got, _, reqs = run(model, ["abc"], n=n, spec="ngram", k=5, drafter=script)
        assert got == [base[0][:n]] and reqs[0].finish_reason == "length"
        assert all(done + k + 1 <= n for _, done, k in script.asked), "asked for more guesses than the request can still use"


def test_a_draft_stops_at_the_models_context_limit_like_plain_decoding():
    model = model_for()
    long_prompt = "the quick brown fox jumps over"[:28]                    # max_seq_len is 32: room for 3 more tokens
    base, _, breqs = run(model, [long_prompt], n=20)
    assert breqs[0].finish_reason == "context"
    script = Script(dict(enumerate(base)))
    got, _, reqs = run(model, [long_prompt], n=20, spec="ngram", k=5, drafter=script)
    assert got == base and reqs[0].finish_reason == "context"
    assert all(L + k <= model.config.max_seq_len - 1 for L, _, k in script.asked), "a draft was allowed to outrun the context"
    assert any(k > 0 for *_, k in script.asked)


def test_a_stop_token_inside_a_committed_run_ends_the_request_there():
    model = model_for()
    base, _, _ = run(model, ["the quick"], n=12)
    # a token that first appears at index >= 3: it is produced by a verify forward (the prefill makes only index 0), inside a run
    j = next(i for i in range(3, 10) if base[0][i] not in base[0][:i])
    stop, first = base[0][j], j
    assert 0 < first < 7, "the stop token must fall strictly inside the first verify's run of committed tokens"
    sp = SamplingParams(max_new_tokens=12, stop_token_ids=(stop,))
    want, _, wreqs = run(model, ["the quick"], params=sp)
    assert want[0] == base[0][:first + 1] and wreqs[0].finish_reason == "stop"
    got, _, reqs = run(model, ["the quick"], spec="ngram", k=5, drafter=Script(dict(enumerate(base))), params=sp)
    assert got == want and reqs[0].finish_reason == "stop"             # the guesses after the stop token were dropped


# ---- rollback ---------------------------------------------------------------------------------------

def test_truncate_across_a_block_boundary_frees_exactly_the_blocks_past_it():
    pool = BlockPool(8, 4)
    t = BlockTable(pool)
    t.extend(11)                                                        # 3 blocks, the last holds 3 of 4
    assert (len(t.blocks), pool.n_used) == (3, 3)
    t.truncate(8)                                                       # exactly 2 full blocks: the third is released
    assert (len(t.blocks), pool.n_used, t.length) == (2, 2, 8)
    t.extend(2)                                                         # grows again into a fresh block
    t.truncate(5)                                                       # mid-block: keeps both
    assert (len(t.blocks), pool.n_used, t.length) == (2, 2, 5)
    t.truncate(4)                                                       # a boundary from above
    assert (len(t.blocks), pool.n_used) == (1, 1)


def check_invariants(eng):
    bs = eng.pool.block_size
    for r in eng.scheduler.running:
        if r.block_table is None or r.state != "running":
            continue
        assert r.block_table.length == len(r.tokens) - 1, "after a step the cache holds every token but the last"
        assert len(r.block_table.blocks) == -(-r.block_table.length // bs), "a block past the committed length was not released"
    held = sum(len(r.block_table.blocks) for r in eng.scheduler.running if r.block_table is not None)
    assert eng.pool.n_used == held, "blocks leaked"


@pytest.mark.parametrize("wrong_at", [0, 1, 2, 4])
def test_blocks_and_lengths_are_consistent_after_every_speculative_step(wrong_at):
    model = model_for()
    base, *_ = run(model, PROMPTS[:3], n=14, bs=2)
    eng = Engine.from_model(model, cfg(model, "ngram", 5, bs=2, blocks=80), drafter=Script(dict(enumerate(base)), wrong_at=wrong_at))
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=14)) for p in PROMPTS[:3]]
    while eng.has_unfinished:
        eng.step()
        check_invariants(eng)
    assert [r.output_ids for r in reqs] == base


def test_the_cache_after_a_rollback_holds_the_keys_and_values_of_the_committed_tokens():
    """Stale keys left by a rejected guess would not always flip a token; compare the stored keys and values themselves with a
    plain contiguous forward over the committed tokens."""
    model = model_for()
    base, *_ = run(model, ["hello world and"], n=10, bs=2)
    eng = Engine.from_model(model, cfg(model, "ngram", 5, bs=2, blocks=80), drafter=Script(dict(enumerate(base)), wrong_at=1))
    r = eng.add_request(TOK.encode("hello world and"), SamplingParams(max_new_tokens=10))
    checked = 0
    while eng.has_unfinished:
        eng.step()
        if r.state != "running":
            break
        n = r.block_table.length
        ref = build_kv_cache(model)
        with torch.no_grad():
            model(torch.tensor([r.tokens[:n]]), kv_caches=ref)
        for layer, (paged, plain) in enumerate(zip(eng.runner.caches, ref)):
            slots = torch.tensor([r.block_table.slot(p) for p in range(n)])
            k = paged.k_store[slots].permute(1, 0, 2)[None]            # (1, kv_heads, n, head_dim)
            assert torch.allclose(k, plain.k, atol=1e-4), (layer, n)
            v = paged.v_store[slots].permute(1, 0, 2)[None]
            assert torch.allclose(v, plain.v, atol=1e-4), (layer, n)
        checked += 1
    assert checked >= 3


# ---- budget and blocks: a draft is opportunistic ------------------------------------------------------

def test_drafts_never_exceed_the_iterations_token_budget():
    model = model_for()
    base, *_ = run(model, PROMPTS[:4], n=12)
    budget = model.config.max_seq_len
    c = cfg(model, "ngram", 5)
    eng = Engine.from_model(model, c, drafter=Script(dict(enumerate(base))))
    for p in PROMPTS[:4]:
        eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=12))
    saw_trimmed = False
    while eng.has_unfinished:
        eng.step()
        row = eng.stats[-1]
        assert row["batched_tokens"] + row["spec_drafted"] <= budget
    # a budget the drafts would overrun: 4 decode rows use 4 of 10 tokens, so 6 are left for 4 rows asking for 5 each
    tight = EngineConfig(block_size=4, num_blocks=64, max_num_seqs=4, max_num_batched_tokens=10,
                         prefill_chunk_tokens=8, chunked_prefill=True, speculative="ngram", num_draft_tokens=5)
    eng = Engine.from_model(model, tight, drafter=Script(dict(enumerate(base))))
    for p in PROMPTS[:4]:
        eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=12))
    while eng.has_unfinished:
        eng.step()
        row = eng.stats[-1]
        assert row["batched_tokens"] + row["spec_drafted"] <= tight.max_num_batched_tokens
        saw_trimmed |= row["decode_tokens"] == 4 and 0 < row["spec_drafted"] <= 6
    assert saw_trimmed, "the budget never bound: this test proved nothing"
    assert [r.output_ids for r in eng.requests.values()] == base


def test_a_draft_is_trimmed_to_the_free_blocks_and_never_evicts_anyone():
    model = model_for()
    base, *_ = run(model, ["abc"], n=12, bs=2)
    # 17 blocks of 2 tokens = 34 slots: barely one sequence of 32. A perfect 5-token draft near the end does not fit.
    eng = Engine.from_model(model, cfg(model, "ngram", 5, bs=2, blocks=17), drafter=Script(dict(enumerate(base))))
    r = eng.add_request(TOK.encode("abc"), SamplingParams(max_new_tokens=12))
    while eng.has_unfinished:
        eng.step()
        check_invariants(eng)
    assert r.output_ids == base[0] and r.n_preemptions == 0
    pool = BlockPool(2, 4)
    t = BlockTable(pool)
    t.extend(7)
    with pytest.raises(OutOfBlocks):
        t.extend(2)                                                     # all-or-nothing: the engine catches this and shortens the draft
    assert t.length == 7


def test_the_engine_reports_acceptance_and_tokens_per_forward():
    model = model_for()
    base, *_ = run(model, PROMPTS[:2], n=13)
    got, eng, reqs = run(model, PROMPTS[:2], n=13, spec="ngram", k=3, drafter=Script(dict(enumerate(base)), wrong_at=2))
    st = eng.spec_stats()
    assert st["drafted"] == sum(r.n_drafted for r in reqs) and st["accepted"] == sum(r.n_draft_accepted for r in reqs)
    assert st["acceptance_rate"] == st["accepted"] / st["drafted"]
    assert st["committed"] == sum(len(o) - 1 for o in got)             # every token after the prefill's came from a decode row-step
    assert st["tokens_per_row_forward"] == st["committed"] / st["decode_row_steps"] > 1.0
    assert sum(row["spec_committed"] for row in eng.stats) == st["committed"]


# ---- off by default -----------------------------------------------------------------------------------

def test_speculation_is_off_by_default_and_changes_nothing():
    model = model_for()
    eng = Engine.from_model(model, EngineConfig(block_size=4, num_blocks=64, max_num_batched_tokens=32, prefill_chunk_tokens=32))
    assert eng.drafter is None and eng.spec_stats() == {}
    eng.add_request(TOK.encode("hello"), SamplingParams(max_new_tokens=4))
    eng.run_until_idle()
    assert not any(k.startswith("spec_") for row in eng.stats for k in row)       # the per-iteration record is the old one
    assert EngineConfig().speculative == "off"


def test_a_drafter_is_required_when_speculation_is_on():
    model = model_for()
    with pytest.raises(ValueError, match="drafter"):
        Engine(None, BlockPool(8, 4), cfg(model, "ngram"), 32)


# ---- sampling ----------------------------------------------------------------------------------------

SAMPLED = [
    dict(temperature=1.0),
    dict(temperature=0.8, top_k=5),
    dict(temperature=1.2, top_p=0.8),
    dict(temperature=0.7, min_p=0.1),
    dict(temperature=1.0, repetition_penalty=1.3),
    dict(temperature=0.0, repetition_penalty=1.3),                      # greedy, but not the plain argmax path
]


@pytest.mark.parametrize("kw", SAMPLED)
@pytest.mark.parametrize("wrong_at", [None, 0, 2])
def test_a_seeded_sampled_request_gets_the_same_tokens_with_speculation(kw, wrong_at):
    model = model_for()
    params = [SamplingParams(max_new_tokens=12, seed=100 + i, **kw) for i in range(3)]
    base, _, breqs = run(model, PROMPTS[:3], params=params)
    got, eng, reqs = run(model, PROMPTS[:3], spec="ngram", k=4, params=params, drafter=Script(dict(enumerate(base)), wrong_at=wrong_at))
    assert got == base
    for a, b in zip(reqs, breqs):                                       # one draw per committed token, no more and no fewer
        assert a.generator is None or torch.equal(a.generator.get_state(), b.generator.get_state())


@pytest.mark.parametrize("kw", SAMPLED[:4])
def test_seeded_sampling_with_the_real_ngram_drafter_matches_too(kw):
    model = model_for()
    params = [SamplingParams(max_new_tokens=16, seed=7 + i, **kw) for i in range(4)]
    base, *_ = run(model, PROMPTS[:4], params=params)
    got, eng, _ = run(model, PROMPTS[:4], spec="ngram", k=3, params=params)
    assert got == base


def test_the_generator_is_rewound_so_that_each_committed_token_costs_exactly_one_draw():
    torch.manual_seed(0)
    logits = torch.randn(5, 12)
    draft = [3, 3, 3, 3]
    p = SamplingParams(temperature=1.0)
    g1 = torch.Generator().manual_seed(9)
    out = commit_sampled(logits, draft, p, [1, 2], g1)
    g2 = torch.Generator().manual_seed(9)
    for _ in out:
        torch.rand(1, 1, generator=g2)
    assert torch.equal(g1.get_state(), g2.get_state())


def test_commit_sampled_equals_plain_sampling_token_by_token():
    """With a perfect draft (the tokens plain sampling draws from the same stream) every position is accepted and the committed
    tokens are exactly plain sampling's."""
    from qwenmoe.model.generate import _sample_next
    torch.manual_seed(1)
    logits = torch.randn(6, 15)
    p = SamplingParams(temperature=0.9, top_k=6)
    g = torch.Generator().manual_seed(3)
    plain = [_sample_next(logits[i:i + 1], 0.9, 6, None, generator=g).item() for i in range(6)]
    out = commit_sampled(logits, plain[:5], p, [], torch.Generator().manual_seed(3))
    assert out == plain


def test_rejection_output_distribution_is_exactly_the_target_for_any_draft_distribution():
    torch.manual_seed(2)
    for _ in range(200):
        p = torch.rand(6, dtype=torch.float64) ** 3
        q = torch.rand(6, dtype=torch.float64) ** 2
        p, q = p / p.sum(), q / q.sum()
        out = rejection_output_distribution(p, q)
        assert torch.allclose(out, p, atol=1e-12)
    p = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float64)
    q = torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float64)           # disjoint supports: always rejected, resampled from p
    assert torch.allclose(rejection_output_distribution(p, q), p, atol=1e-12)
    assert torch.allclose(rejection_output_distribution(p, p), p, atol=1e-12)


N_DRAWS, CHI2_999_DF3 = 40_000, 16.27


def chi_square(counts, p):
    expected = p * counts.sum()
    return float(((counts - expected) ** 2 / expected).sum())


@pytest.mark.parametrize("q_name", ["close", "far", "point_mass"])
def test_rejection_step_samples_the_target_distribution(q_name):
    p = torch.tensor([0.5, 0.25, 0.15, 0.10], dtype=torch.float64)
    q = {"close": torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64),
         "far": torch.tensor([0.05, 0.05, 0.1, 0.8], dtype=torch.float64),
         "point_mass": torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)}[q_name]
    g = torch.Generator().manual_seed(123)
    counts = torch.zeros(4, dtype=torch.float64)
    accepted = 0
    for _ in range(N_DRAWS):
        d = torch.multinomial(q, 1, generator=g).item()                 # the drafter draws its guess from q
        u1, u2 = torch.rand(2, generator=g).tolist()
        tok, acc = rejection_step(p, q, d, u1, u2)
        counts[tok] += 1
        accepted += acc
    assert chi_square(counts, p) < CHI2_999_DF3, (counts / N_DRAWS, p)
    # and the acceptance rate is sum_x min(p, q): the chance one guess survives
    assert accepted / N_DRAWS == pytest.approx(float(torch.minimum(p, q).sum()), abs=0.01)


def test_the_chi_square_test_can_fail():
    """The bound is meaningless unless a wrong sampler exceeds it: always accepting the draft (no verification) samples q, not p."""
    p = torch.tensor([0.5, 0.25, 0.15, 0.10], dtype=torch.float64)
    q = torch.tensor([0.05, 0.05, 0.1, 0.8], dtype=torch.float64)
    g = torch.Generator().manual_seed(123)
    counts = torch.zeros(4, dtype=torch.float64)
    for _ in range(N_DRAWS):
        counts[torch.multinomial(q, 1, generator=g).item()] += 1
    assert chi_square(counts, p) > 10 * CHI2_999_DF3


def test_expected_tokens_per_forward_is_the_sum_over_how_far_the_run_gets():
    for k in range(0, 7):
        for alpha in (0.0, 0.25, 0.5, 0.8, 1.0):
            exact = sum((alpha ** m * (1 - alpha) if m < k else alpha ** k) * (m + 1) for m in range(k + 1))   # E[m + 1], m = accepted guesses
            assert expected_tokens_per_forward(alpha, k) == pytest.approx(exact)
    assert expected_tokens_per_forward(0.0, 4) == 1.0 and expected_tokens_per_forward(1.0, 4) == 5.0
    with pytest.raises(ValueError):
        expected_tokens_per_forward(1.5, 2)


# ---- the model hooks ---------------------------------------------------------------------------------

def test_return_hidden_is_off_by_default_and_otherwise_the_pre_final_norm_state():
    model = model_for(mtp_depth=1)
    ids = torch.tensor([[1, 5, 9, 3, 2]])
    with torch.no_grad():
        _, extras = model(ids)
        logits, extras2 = model(ids, return_hidden=True)
    assert set(extras) == {"aux_loss"} and "trunk_hidden" in extras2
    assert torch.allclose(model.lm_head(model.final_norm(extras2["trunk_hidden"])), logits, atol=1e-6)


# ---- the MTP drafter ---------------------------------------------------------------------------------

def mtp_model(**kw):
    return model_for("gqa_rope", mtp_depth=1, **kw)


def reference_draft(model, tokens):
    """What the head predicts for the token after `tokens[-1]`'s successor, computed the way training does: the whole committed
    sequence through the trunk, then head 1 over positions 0 .. n-2 with the embedding of the NEXT token; its output at the last
    one. (`_mtp_losses`: position i fuses hidden[i] with embedding(input_ids[i + 1]) and predicts targets[i + 1].)"""
    ids = torch.tensor([tokens])
    n = ids.shape[1]
    with torch.no_grad():
        _, extras = model(ids, return_hidden=True)
        out = model.mtp_heads[0](extras["trunk_hidden"][:, :n - 1], model.embedding(ids[:, 1:]), torch.arange(n - 1))
        return model.lm_head(out[:, -1]).argmax(-1).item()


@pytest.mark.parametrize("extra", [dict(), dict(chunked_prefill=True, prefill_chunk_tokens=5)])
def test_mtp_drafter_proposes_what_the_training_time_head_predicts_at_every_step(extra):
    model = mtp_model()
    eng = Engine.from_model(model, cfg(model, "mtp", 1, **extra))
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=12)) for p in PROMPTS[:3]]
    seen = 0
    while eng.has_unfinished:
        eng.step()
        for r in reqs:
            if r.state == "running":
                got = eng.drafter.propose(r, 1)
                if got:                                                  # (mid-prefill requests have none yet)
                    assert got == [reference_draft(model, r.tokens)], (r.id, len(r.tokens))
                    seen += 1
    assert seen >= 15


def test_mtp_drafter_survives_preemption_and_stays_aligned():
    model = mtp_model()
    eng = Engine.from_model(model, cfg(model, "mtp", 1, blocks=10, seqs=5))
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=12)) for p in PROMPTS[:5]]
    seen = 0
    while eng.has_unfinished:
        eng.step()
        for r in reqs:
            if r.state == "running" and eng.drafter.propose(r, 1):
                assert eng.drafter.propose(r, 1) == [reference_draft(model, r.tokens)]
                seen += 1
    assert sum(r.n_preemptions for r in reqs) > 0 and seen > 10


@pytest.mark.parametrize("name", ["gqa_rope", "gqa_alibi", "mla"])
def test_mtp_greedy_is_token_identical(name):
    model = model_for(name, mtp_depth=1)
    base, *_ = run(model, PROMPTS[:5], n=12)
    got, eng, _ = run(model, PROMPTS[:5], n=12, spec="mtp", k=3)
    assert got == base
    assert eng.spec_stats()["verify_iterations"] > 0
    assert not eng.drafter._tables and eng.drafter.pool.n_used == 0, "head blocks leaked"


def test_mtp_drafts_one_token_even_when_asked_for_more():
    model = mtp_model()
    got, eng, reqs = run(model, ["the quick"], n=10, spec="mtp", k=5)
    assert eng.spec["drafted"] <= eng.spec["rows"]                      # at most one guess per decode row-step


def test_mtp_needs_a_model_with_heads_and_refuses_prefix_caching():
    with pytest.raises(ValueError, match="MTP heads"):
        MTPDrafter(model_for(), 8, 4)
    model = mtp_model()
    with pytest.raises(ValueError, match="prefix"):
        Engine.from_model(model, cfg(model, "mtp", 1, prefix_caching=True))


def test_mtp_seeded_sampling_matches_plain():
    model = mtp_model()
    params = [SamplingParams(max_new_tokens=10, temperature=1.0, seed=5 + i) for i in range(3)]
    base, *_ = run(model, PROMPTS[:3], params=params)
    got, *_ = run(model, PROMPTS[:3], spec="mtp", k=1, params=params)
    assert got == base
