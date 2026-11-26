"""The checkpoint matrix (inference spec task 15).

One oracle, `generate()` under greedy decoding with the contiguous KV cache, and every way the engine can be configured:

    cache layout   paged (always, in the engine) and contiguous (`generate()` itself); `generate_batch` with and without a pool
    chunked prefill   off / on (chunks of 5 tokens, so every prompt is split)
    prefix caching    off / on (the prompts share prefixes longer than a block)
    speculation       off / ngram / mtp
    pool              ample / tight enough to preempt

Each combination must give every request exactly the tokens `generate()` gives it alone. A combination that passes by not
using its feature proves nothing (a prefix cache that never hits, a drafter that never drafts), so each test also asserts the
feature ran: that is what separates this matrix from the per-feature files, which each test their feature alone.

The one combination the engine refuses, MTP with prefix caching, is in the matrix as a refusal.
"""
import itertools

import pytest

from qwenmoe.config import EngineConfig
from qwenmoe.infer.batch import generate_batch
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.paged_cache import BlockPool
from qwenmoe.infer.request import SamplingParams
from tests.test_infer_batch import TOK, model_for, solo

N_NEW = 10
BS = 4
# Shared prefixes of 12+ characters (three full blocks) so prefix caching has something to hit, and repeated text so an n-gram
# drafter has something to match once a prompt has been read.
# "the quick brown " is 16 characters, exactly four blocks, and appears twice: when the copy is admitted its whole prompt is
# in the cache, and the engine must still compute its last token (the logits of the last position give the first new one).
# The order matters: only four requests run at once, so the first four fill every slot and the prompts that share a prefix with
# one of them must come after, or nothing is cached when they are admitted and the prefix-cache half of the matrix tests nothing.
PROMPTS = ["the quick brown ", "ab ab ab ab ab ab", "xyz", "ab ab ab ab ab ab ab",
           "the quick brown fox", "the quick brown ", "the quick brown dog"]
POOLS = {"ample": 64, "tight": 11}        # a full sequence needs max_seq_len/BS blocks; 11 forces preemption with 4 running

COMBOS = [(chunked, prefix, spec, pool) for chunked, prefix, spec, pool
          in itertools.product([False, True], [False, True], ["off", "ngram", "mtp"], POOLS)
          if not (spec == "mtp" and prefix)]


def engine_config(model, chunked, prefix, spec, blocks):
    cap = model.config.max_seq_len
    return EngineConfig(block_size=BS, num_blocks=blocks, max_num_seqs=4, max_num_batched_tokens=cap,
                        chunked_prefill=chunked, prefill_chunk_tokens=5 if chunked else cap, prefix_caching=prefix,
                        speculative=spec, num_draft_tokens=3)


def oracle(model, prompts=PROMPTS, n=N_NEW):
    return [TOK.encode(t)[len(TOK.encode(p)):] for p, t in zip(prompts, solo(model, prompts, n))]


@pytest.fixture(scope="module")
def mtp_model():
    return model_for("gqa_rope", mtp_depth=1)


@pytest.fixture(scope="module")
def truth(mtp_model):
    return oracle(mtp_model)


@pytest.mark.parametrize("chunked,prefix,spec,pool", COMBOS)
def test_every_configuration_reproduces_generate(mtp_model, truth, chunked, prefix, spec, pool):
    model = mtp_model
    eng = Engine.from_model(model, engine_config(model, chunked, prefix, spec, POOLS[pool]))
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=N_NEW)) for p in PROMPTS]
    eng.run_until_idle()

    assert [r.output_ids for r in reqs] == truth
    assert eng.pool.n_used == 0 and all(r.state == "finished" for r in reqs)

    # ---- each feature that is on must have run, or the pass says nothing about it ----
    if chunked:
        assert sum(row["partial_prefills"] for row in eng.stats) > 0, "chunked prefill never split a prompt"
    if prefix:
        assert sum(row["prefix_hit_tokens"] for row in eng.stats) > 0, "the prefix cache never hit"
    if spec != "off":
        s = eng.spec_stats()
        assert s["drafted"] > 0, f"the {spec} drafter never drafted"
        assert s["verify_iterations"] > 0 and s["committed"] > 0
    else:
        assert eng.spec_stats() == {}
    if pool == "tight":
        assert sum(r.n_preemptions for r in reqs) > 0, "the tight pool never preempted, so recompute was not exercised"


def test_the_ngram_drafter_gets_some_guesses_right_in_this_workload(mtp_model, truth):
    """Otherwise acceptance, rollback after a partial accept and the n-gram bookkeeping would all be untested by the matrix."""
    eng = Engine.from_model(mtp_model, engine_config(mtp_model, False, False, "ngram", POOLS["ample"]))
    for p in PROMPTS:
        eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=N_NEW))
    eng.run_until_idle()
    s = eng.spec_stats()
    assert 0 < s["accepted"] < s["drafted"], s


def test_mtp_with_prefix_caching_is_refused_not_silently_wrong(mtp_model):
    with pytest.raises(ValueError, match="prefix"):
        Engine.from_model(mtp_model, engine_config(mtp_model, False, True, "mtp", POOLS["ample"]))


# ---- the two cache layouts, outside the engine ---------------------------------------------------------------

@pytest.mark.parametrize("name", ["gqa_rope", "gqa_alibi", "mla"])
def test_paged_and_contiguous_batched_generation_agree_with_generate(name):
    model = model_for(name)
    want = solo(model, PROMPTS[:4], N_NEW)
    contiguous = generate_batch(model, TOK, PROMPTS[:4], max_new_tokens=N_NEW, temperature=0, use_kv_cache=True)
    paged = generate_batch(model, TOK, PROMPTS[:4], max_new_tokens=N_NEW, temperature=0, use_kv_cache=True,
                           kv_pool=BlockPool(64, BS))
    assert contiguous == paged == want


# ---- the attention variants under the heaviest combination ---------------------------------------------------

@pytest.mark.parametrize("name", ["gqa_nope", "gqa_alibi", "gqa_rope_qknorm_sigmoid", "mla"])
def test_the_attention_and_routing_variants_survive_everything_at_once(name):
    """Chunked + prefix + ngram speculation + a pool tight enough to preempt, on each model variant."""
    model = model_for(name)
    eng = Engine.from_model(model, engine_config(model, True, True, "ngram", POOLS["tight"]))
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=N_NEW)) for p in PROMPTS]
    eng.run_until_idle()
    assert [r.output_ids for r in reqs] == oracle(model)
    assert eng.pool.n_used == 0
