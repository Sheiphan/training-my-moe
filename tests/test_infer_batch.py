"""Static batched generation (inference spec task 8, Requirement 2).

The oracle is `generate()` under greedy decoding: every row of a batch must be the string
`generate()` returns for that prompt alone, whichever other rows share the batch.
"""
import importlib.util
from pathlib import Path

import pytest
import torch

from qwenmoe.config import ModelConfig
from qwenmoe.infer.batch import BatchStats, generate_batch
from qwenmoe.model.generate import generate
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.tokenizer.char import CharTokenizer

_spec = importlib.util.spec_from_file_location(
    "golden", Path(__file__).parent / "fixtures" / "make_pre_task6_golden.py"
)
golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(golden)

VARIANTS = list(golden.VARIANTS)
TOK = CharTokenizer()
TOK.train("abcdefghijklmnopqrstuvwxyz ")

PROMPTS = ["the quick", "a", "hello world and", "xyz", "jumps over the lazy dog", "ab cd", "q", "lorem ipsum dolor"]


def model_for(name="gqa_rope", **kw):
    # init_std 0.6, not the default ~2e-5: at the default a tiny model's logits are nearly flat, so greedy tokens barely depend on
    # the context and an oracle test passes even when attention hides a token (found by planting that bug; math doc 055).
    cfg = {**golden.BASE, "vocab_size": TOK.vocab_size, **golden.VARIANTS[name], "init_std": 0.6, **kw}
    torch.manual_seed(0)
    return QwenMoEModel(ModelConfig(**cfg)).eval()


def solo(model, prompts, n, cache=True, **kw):
    return [generate(model, TOK, p, max_new_tokens=n, temperature=0, use_kv_cache=cache, **kw) for p in prompts]


# ---- the oracle: each row equals generate() alone -------------------------------------------------

@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("size", [2, 3, 5, 8])
def test_every_row_equals_generate_alone(name, cache, size):
    model = model_for(name)
    prompts = PROMPTS[:size]
    got = generate_batch(model, TOK, prompts, max_new_tokens=8, temperature=0, use_kv_cache=cache)
    assert got == solo(model, prompts, 8, cache)


def test_a_batch_of_one_is_generate():
    model = model_for()
    assert generate_batch(model, TOK, ["hello"], max_new_tokens=6, temperature=0) == solo(model, ["hello"], 6)


def test_a_row_does_not_depend_on_which_other_rows_share_its_batch():
    model = model_for("gqa_alibi")
    a = generate_batch(model, TOK, ["the quick", "a", "xyz"], max_new_tokens=8, temperature=0)[0]
    b = generate_batch(model, TOK, ["the quick", "jumps over the lazy dog", "q q q q"], max_new_tokens=8, temperature=0)[0]
    assert a == b == solo(model, ["the quick"], 8)[0]


def test_same_length_prompts_need_no_padding():
    model = model_for()
    prompts = ["abcd", "efgh", "ijkl"]
    got, stats = generate_batch(model, TOK, prompts, max_new_tokens=5, temperature=0, return_stats=True)
    assert got == solo(model, prompts, 5)
    assert stats.prefill_width == 4 and stats.slots_wasted == 0


# ---- rows finish at different times ---------------------------------------------------------------

def test_one_row_finishing_early_does_not_change_the_others():
    model = model_for()
    prompts = ["the quick", "a", "hello world and", "xyz"]
    limits = [2, 9, 5, 9]
    got = generate_batch(model, TOK, prompts, max_new_tokens=limits, temperature=0)
    assert got == [solo(model, [p], n)[0] for p, n in zip(prompts, limits)]
    assert len(got[0]) == len("the quick") + 2


def test_a_row_stops_at_the_models_context_and_the_rest_continue():
    model = model_for(max_seq_len=16)
    prompts = ["abcdefghijklmn", "ab", "hello there"]          # 14, 2 and 11 tokens
    got = generate_batch(model, TOK, prompts, max_new_tokens=10, temperature=0)
    assert got == solo(model, prompts, 10)
    assert len(got[0]) == 16 and len(got[1]) == 12 and len(got[2]) == 16


def test_a_prompt_already_at_the_context_limit_is_returned_unchanged():
    model = model_for(max_seq_len=16)
    long_prompt = "abcdefghijklmnop"                            # 16 tokens
    got = generate_batch(model, TOK, [long_prompt, "hi"], max_new_tokens=4, temperature=0)
    assert got[0] == long_prompt and got == solo(model, [long_prompt, "hi"], 4)


def test_zero_new_tokens_returns_the_prompts():
    model = model_for()
    assert generate_batch(model, TOK, ["ab", "cde"], max_new_tokens=0, temperature=0) == ["ab", "cde"]


def test_a_stop_token_ends_only_its_own_row():
    model = model_for()
    prompts = ["the quick", "a", "hello world and"]
    free = generate_batch(model, TOK, prompts, max_new_tokens=10, temperature=0)
    new_tokens = [TOK.encode(f)[len(TOK.encode(p)):] for f, p in zip(free, prompts)]
    # a token that row 1 makes at its 4th step and that no other row makes at all
    others = set(new_tokens[0]) | set(new_tokens[2])
    stop = next(t for t in new_tokens[1] if t not in others)
    k = new_tokens[1].index(stop)
    got = generate_batch(model, TOK, prompts, max_new_tokens=10, temperature=0, eos_id=stop)
    assert got[0] == free[0] and got[2] == free[2]
    assert TOK.encode(got[1])[len(TOK.encode("a")):] == new_tokens[1][: k + 1]      # stop token included, then nothing


# ---- slot accounting, by hand -------------------------------------------------------------------------

def test_slot_accounting_by_hand_with_a_cache():
    model = model_for()
    # lengths 2, 4, 3 -> width 4. Three tokens each: one prefill + two decode steps.
    got, s = generate_batch(model, TOK, ["ab", "abcd", "abc"], max_new_tokens=3, temperature=0, return_stats=True)
    assert isinstance(s, BatchStats) and s.prefill_width == 4 and s.forward_calls == 3
    assert s.slots_computed == 3 * 4 + 2 * 3 == 18
    assert s.slots_real == (2 + 4 + 3) + 2 * 3 == 15
    assert s.slots_wasted == 3 and s.waste_fraction == pytest.approx(3 / 18)
    assert s.generated == [3, 3, 3]


def test_slot_accounting_by_hand_without_a_cache():
    model = model_for()
    _, s = generate_batch(model, TOK, ["ab", "abcd", "abc"], max_new_tokens=3, temperature=0,
                          use_kv_cache=False, return_stats=True)
    assert s.forward_calls == 3
    assert s.slots_computed == 3 * (4 + 5 + 6) == 45               # the whole matrix, every step
    assert s.slots_real == 9 * 3 + (3 + 6) == 36                   # valid columns: prompts every step + tokens made so far


def test_finished_rows_count_as_waste_in_later_steps():
    model = model_for()
    _, s = generate_batch(model, TOK, ["abcd", "abcd"], max_new_tokens=[1, 4], temperature=0, return_stats=True)
    # prefill 2x4 = 8 slots (all real); 3 decode steps x 2 rows = 6 slots, of which only the second row is live
    assert s.slots_computed == 14 and s.slots_real == 8 + 3 and s.slots_wasted == 3


def test_padded_slots_are_kept_out_of_the_moe_in_every_decode_step():
    model = model_for()
    generate_batch(model, TOK, ["abcd", "abcd", "abcd"], max_new_tokens=[1, 2, 4], temperature=0)
    # the last step (t = 3) had one live row; every layer routed that one token to top-2 experts
    assert [int(b.moe.last_expert_counts.sum()) for b in model.blocks] == [model.config.top_k] * len(model.blocks)


# ---- sampling and the other controls ---------------------------------------------------------------------

def test_repetition_penalty_is_applied_per_row_and_matches_generate_under_greedy():
    # 1.6 changes nothing on this near-uniform tiny model (checked), so the penalty must be strong
    # enough to move the argmax; otherwise "matches generate()" would hold for a penalty that does nothing.
    model = model_for()
    prompts = ["the quick", "a", "hello world and"]
    got = generate_batch(model, TOK, prompts, max_new_tokens=8, temperature=0, repetition_penalty=5.0)
    assert got == solo(model, prompts, 8, repetition_penalty=5.0)
    assert got != generate_batch(model, TOK, prompts, max_new_tokens=8, temperature=0)


def test_top_k_one_is_greedy_and_seeded_sampling_is_reproducible():
    model = model_for()
    prompts = ["the quick", "a", "hello world and"]
    greedy = generate_batch(model, TOK, prompts, max_new_tokens=8, temperature=0)
    assert generate_batch(model, TOK, prompts, max_new_tokens=8, temperature=1.0, top_k=1) == greedy
    torch.manual_seed(3)
    a = generate_batch(model, TOK, prompts, max_new_tokens=8, temperature=1.0, top_p=0.9)
    torch.manual_seed(3)
    b = generate_batch(model, TOK, prompts, max_new_tokens=8, temperature=1.0, top_p=0.9)
    assert a == b and all(len(x) >= len(p) for x, p in zip(a, prompts))


# ---- validation -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw, match", [
    (dict(prompts=[]), "empty"),
    (dict(prompts=["a", ""]), "at least one token"),
    (dict(prompts=["a", "b"], max_new_tokens=[1]), "entries"),
    (dict(prompts=["a"], max_new_tokens=-1), "max_new_tokens"),
    (dict(prompts=["a"], temperature=-1.0), "temperature"),
    (dict(prompts=["a"], top_k=0), "top_k"),
    (dict(prompts=["a"], top_p=1.5), "top_p"),
    (dict(prompts=["a"], min_p=0.0), "min_p"),
    (dict(prompts=["a"], repetition_penalty=0.0), "repetition_penalty"),
])
def test_validation(kw, match):
    with pytest.raises(ValueError, match=match):
        generate_batch(model_for(), TOK, **{"max_new_tokens": 2, **kw})
