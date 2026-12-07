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

Model axis (inference spec task 27, journal 068): the same matrix runs on a tiny random model of **Granite-3.0 MoE's shape** (no
shared expert, top-3 of 8, tied embeddings, and all four of its scalars not 1), with a further axis, the small-batch expert path
(`moe_gather_threshold`), and with int8/int4 weight and int8 KV quantization, whose oracle is `generate()` on the same
quantized model. Granite has no MTP head, so its combinations stop at off / ngram.
"""
import itertools

import pytest
import torch.nn as nn

from qwenmoe.config import EngineConfig
from qwenmoe.infer.batch import generate_batch
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.paged_cache import BlockPool
from qwenmoe.infer.quant import QuantLinear, quantize_model
from qwenmoe.infer.request import SamplingParams
from tests.test_infer_batch import TOK, model_for, solo
from tests.test_moe_inference import Spy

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


def engine_config(model, chunked, prefix, spec, blocks, **extra):
    cap = model.config.max_seq_len
    return EngineConfig(block_size=BS, num_blocks=blocks, max_num_seqs=4, max_num_batched_tokens=cap,
                        chunked_prefill=chunked, prefill_chunk_tokens=5 if chunked else cap, prefix_caching=prefix,
                        speculative=spec, num_draft_tokens=3, **extra)


def oracle(model, prompts=PROMPTS, n=N_NEW):
    return [TOK.encode(t)[len(TOK.encode(p)):] for p, t in zip(prompts, solo(model, prompts, n))]


@pytest.fixture(scope="module")
def mtp_model():
    return model_for("gqa_rope", mtp_depth=1)


@pytest.fixture(scope="module")
def truth(mtp_model):
    return oracle(mtp_model)


def check_configuration(model, truth, chunked, prefix, spec, pool, **extra):
    """Run `PROMPTS` through an engine with this configuration; every request must equal `truth` and every feature that is on must
    have run. Returns the engine and the requests."""
    eng = Engine.from_model(model, engine_config(model, chunked, prefix, spec, POOLS[pool], **extra))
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
    return eng, reqs


@pytest.mark.parametrize("chunked,prefix,spec,pool", COMBOS)
def test_every_configuration_reproduces_generate(mtp_model, truth, chunked, prefix, spec, pool):
    check_configuration(mtp_model, truth, chunked, prefix, spec, pool)


# ---- the model axis: a tiny random Granite-3.0 MoE -----------------------------------------------------------

GRANITE = dict(n_routed_experts=8, top_k=3, n_shared_experts=0, tie_word_embeddings=True, attention_scale=0.3,
               embedding_multiplier=3.0, residual_multiplier=0.5, logits_scaling=2.0)
GRANITE_COMBOS = [(chunked, prefix, spec, pool, gather) for chunked, prefix, spec, pool, gather
                  in itertools.product([False, True], [False, True], ["off", "ngram"], POOLS, [0, 9])]


@pytest.fixture(scope="module")
def granite_model():
    return model_for("gqa_rope", **GRANITE)


@pytest.fixture(scope="module")
def granite_truth(granite_model):
    return oracle(granite_model)


@pytest.mark.parametrize("chunked,prefix,spec,pool,gather", GRANITE_COMBOS)
def test_every_configuration_reproduces_generate_on_granite(granite_model, granite_truth, monkeypatch, chunked, prefix, spec, pool, gather):
    """The whole matrix, on a model with 8 experts, top-3, no shared expert and Granite's four scalars, with the small-batch expert
    path (`moe_gather_threshold`) as one more axis. `gather` off must leave the grid path; on, the gather path must have run."""
    spy = Spy(monkeypatch)
    check_configuration(granite_model, granite_truth, chunked, prefix, spec, pool, moe_gather_threshold=gather)
    assert spy.batched > 0 or gather > 0
    if gather:
        assert spy.gather > 0, "the gather path never ran, so this combination says nothing about it"
    else:
        assert spy.gather == 0 and spy.batched > 0


def test_granite_scalars_are_not_inert_in_this_matrix(granite_model, granite_truth):
    """If the four scalars changed nothing, the Granite axis would be the old model under another name."""
    plain = model_for("gqa_rope", **{**GRANITE, "attention_scale": None, "embedding_multiplier": 1.0,
                                       "residual_multiplier": 1.0, "logits_scaling": 1.0})
    assert oracle(plain) != granite_truth


def test_paged_and_contiguous_batched_generation_agree_with_generate_on_granite(granite_model):
    want = solo(granite_model, PROMPTS[:4], N_NEW)
    contiguous = generate_batch(granite_model, TOK, PROMPTS[:4], max_new_tokens=N_NEW, temperature=0, use_kv_cache=True)
    paged = generate_batch(granite_model, TOK, PROMPTS[:4], max_new_tokens=N_NEW, temperature=0, use_kv_cache=True,
                           kv_pool=BlockPool(64, BS))
    assert contiguous == paged == want


# ---- quantization on the Granite axis (the router is excluded by design) --------------------------------------

@pytest.mark.parametrize("gather", [0, 9])
@pytest.mark.parametrize("weight_quant,bits", [("int8", 8), ("int4", 4)])
def test_a_quantized_granite_engine_equals_generate_on_that_model_under_every_feature(
        granite_model, monkeypatch, weight_quant, bits, gather):
    """The oracle for a quantized engine is `generate()` on the same quantized model (quantization changes the model, not the
    engine). Chunked prefill, prefix cache, n-gram speculation, a pool that preempts, and the gather path, all at once."""
    quantized, report = quantize_model(granite_model, bits, 16)
    want = oracle(quantized)
    spy = Spy(monkeypatch)
    eng, _ = check_configuration(granite_model, want, True, True, "ngram", "tight", weight_quant=weight_quant,
                                 quant_group_size=16, moe_gather_threshold=gather)
    if gather:
        assert spy.gather > 0
    served = eng.runner.model
    assert served is not granite_model and not any(isinstance(m, QuantLinear) for m in granite_model.modules())
    for block in served.blocks:
        # every expert matrix is quantized; the router is not, ever
        assert isinstance(block.moe.router.gate, nn.Linear) and not isinstance(block.moe.router.gate, QuantLinear)
        experts = [getattr(e, n) for e in block.moe.routed_experts for n in ("w_gate", "w_up", "w_down")]
        assert len(experts) == 3 * 8 and all(isinstance(w, QuantLinear) for w in experts)
    assert {name for name, _ in report.kept} >= {f"blocks.{i}.moe.router.gate" for i in range(granite_model.config.n_layers)}
    assert report.bytes_after < report.bytes_before


def test_a_quantized_granite_differs_from_the_unquantized_one_so_the_oracle_is_not_trivial(granite_model, granite_truth):
    quantized, _ = quantize_model(granite_model, 4, 16)
    assert oracle(quantized) != granite_truth


def test_an_int8_kv_cache_on_granite_is_row_independent_and_survives_every_feature(granite_model):
    """Solo == batched == chunked == prefix-cached == preempted == speculative == gather, on the int8 cache and int8 weights."""
    base_cfg = dict(kv_quant="int8", weight_quant="int8", quant_group_size=16)

    def run(prompts, chunked=False, prefix=False, spec="off", pool="ample", **extra):
        eng = Engine.from_model(granite_model, engine_config(granite_model, chunked, prefix, spec, POOLS[pool], **base_cfg, **extra))
        reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=N_NEW)) for p in prompts]
        eng.run_until_idle()
        return [r.output_ids for r in reqs], eng, reqs

    base, eng0, _ = run(PROMPTS)
    assert all(c.kv_quant == "int8" for c in eng0.runner.caches)
    for p, expect in zip(PROMPTS, base):
        assert run([p])[0][0] == expect, p
    for extra in (dict(chunked=True), dict(prefix=True), dict(spec="ngram"), dict(moe_gather_threshold=9), dict(pool="tight")):
        got, eng, reqs = run(PROMPTS, **extra)
        assert got == base, extra
        assert eng.pool.n_used == 0
    assert sum(r.n_preemptions for r in run(PROMPTS, pool="tight")[2]) > 0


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
