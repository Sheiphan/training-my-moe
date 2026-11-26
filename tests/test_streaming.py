"""Per-request sampling and streaming (inference spec task 13, Requirement 6; math doc 058).

(1) The detokenizer: a token that ends inside a UTF-8 character emits nothing until the character is complete, and the
pieces always add up to decoding the whole id sequence at once (a property over random ids). (2) The stop-string
filter: what it holds back, exactly, and that its result does not depend on how the text was cut (a property against a
one-character-at-a-time reference). (3) The engine: exact event schedules with a stub runner. (4) The oracle: a seeded
sampled request equals `generate()` driven by the same generator, whoever shares its batch. (5) The async iterator.
"""
import asyncio
import random

import pytest
import torch

from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import FakeClock
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.paged_cache import BlockPool
from qwenmoe.infer.request import SamplingParams
from qwenmoe.infer.streaming import (AsyncEngine, IncrementalDetokenizer, StopStringFilter, TokenStream, reference_truncate)
from qwenmoe.model.generate import _sample_next, draw_from_cdf, generate
from qwenmoe.tokenizer.bpe import ByteBPETokenizer
from tests.test_engine import StubRunner, cfg
from tests.test_infer_batch import PROMPTS, TOK, VARIANTS, model_for

EURO = "€"                                      # E2 82 AC: three bytes


def bpe_with_merges() -> ByteBPETokenizer:
    """A BPE trained on text with multi-byte characters, so some tokens end in the middle of one."""
    tok = ByteBPETokenizer(target_vocab_size=300)
    tok.train(("price 5" + EURO + " " + EURO * 6 + " 日本語 " * 8 + "café ") * 40)
    return tok


class PieceTokenizer:
    """Id i is the character `chars[i]`. It has no `token_bytes`, so it takes the window path of the detokenizer."""

    def __init__(self, chars="abcdefghijklmnop"):
        self.chars = chars

    def encode(self, text):
        return [self.chars.index(c) for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


class _NoBytes:
    """Hides `token_bytes` of a real tokenizer so the same ids go through the window path."""

    def __init__(self, tok):
        self._tok = tok

    def decode(self, ids):
        return self._tok.decode(ids)


# ---- (1) the detokenizer ----------------------------------------------------------------------------------------------

def test_a_character_split_across_tokens_is_emitted_when_complete_and_not_before():
    tok = ByteBPETokenizer(target_vocab_size=256)                  # untrained: one token per byte
    ids = tok.encode("5" + EURO + "!")
    assert ids == [53, 0xE2, 0x82, 0xAC, 33]
    d = IncrementalDetokenizer(tok)
    assert [d.push(i) for i in ids] == ["5", "", "", EURO, "!"]
    assert d.flush() == ""


def test_decoding_each_token_alone_would_corrupt_the_character():
    tok = ByteBPETokenizer(target_vocab_size=256)
    naive = "".join(tok.decode([i]) for i in tok.encode(EURO))
    assert naive == "���" and EURO not in naive      # the bug the detokenizer exists to avoid


def test_a_stream_that_ends_mid_character_shows_the_replacement_character_like_decode_does():
    tok = ByteBPETokenizer(target_vocab_size=256)
    ids = [53, 0xE2, 0x82]
    d = IncrementalDetokenizer(tok)
    got = "".join(d.push(i) for i in ids) + d.flush()
    assert got == tok.decode(ids) == "5�"


def test_the_reserved_document_separator_adds_no_text():
    tok = ByteBPETokenizer(target_vocab_size=256, eos_token=True)
    d = IncrementalDetokenizer(tok)
    assert d.push(tok.eos_id) == "" and d.push(65) == "A"


@pytest.mark.parametrize("seed", range(12))
def test_pieces_add_up_to_decoding_the_whole_sequence_for_any_ids(seed):
    tok = bpe_with_merges()
    rng = random.Random(seed)
    ids = [rng.randrange(tok.vocab_size) for _ in range(rng.randrange(1, 60))]       # random ids: random, often invalid, bytes
    for wrap in (tok, _NoBytes(tok)):                                                # the bytes path and the window path
        d = IncrementalDetokenizer(wrap)
        assert d.by_bytes == (wrap is tok)
        got = "".join(d.push(i) for i in ids) + d.flush()
        assert got == tok.decode(ids)


def test_pieces_add_up_for_real_text_with_merged_multibyte_tokens():
    tok = bpe_with_merges()
    text = "price 5" + EURO + " café 日本語 " + EURO * 4
    ids = tok.encode(text)
    assert any(len(tok.token_bytes(i)) > 1 and tok.token_bytes(i)[-1] >= 0x80 for i in ids)   # some token holds a partial character
    d = IncrementalDetokenizer(tok)
    assert "".join(d.push(i) for i in ids) + d.flush() == text


def test_token_bytes_rejects_unknown_ids():
    with pytest.raises(ValueError, match="out of range"):
        ByteBPETokenizer(target_vocab_size=256).token_bytes(999)


# ---- (2) the stop-string filter ----------------------------------------------------------------------------------------

def test_held_text_is_exactly_the_suffix_that_could_still_become_the_stop_string():
    f = StopStringFilter(["STOP"])
    assert f.feed("ab ST") == ("ab ", False) and f.held == "ST"
    assert f.feed("O") == ("", False) and f.held == "STO"
    assert f.feed("P and more") == ("", True) and f.matched == "STOP" and f.held == ""


def test_a_held_prefix_that_does_not_complete_is_released():
    f = StopStringFilter(["STOP"])
    assert f.feed("xST") == ("x", False)
    assert f.feed("ART") == ("START", False) and f.held == ""          # "ST" was ordinary text after all
    assert f.feed("ST") == ("", False) and f.flush() == "ST"           # and so is a prefix still held when the stream ends


def test_text_before_the_match_is_shown_and_text_after_is_not():
    f = StopStringFilter(["STOP"])
    assert f.feed("hello STOP world") == ("hello ", True)


def test_a_stop_string_inside_one_piece_and_the_overlapping_prefix_case():
    f = StopStringFilter(["aab"])
    assert f.feed("aaa") == ("a", False) and f.held == "aa"            # the longest suffix that begins "aab", not the first
    assert f.feed("b") == ("", True)                                   # "a" was shown by the first call: "a" + "" is the whole output
    assert reference_truncate("aaab", ["aab"]) == "a"


def test_with_several_stop_strings_the_match_that_ends_first_wins():
    # "bc" ends at 3 and "abcd" ends at 4: character by character the stream stops at "bc", so the result must not depend
    # on both arriving in one piece
    assert StopStringFilter(["abcd", "bc"]).feed("abcd") == ("a", True)
    f = StopStringFilter(["abcd", "bc"])
    assert [f.feed(c) for c in "abc"] == [("", False), ("", False), ("a", True)]     # one character at a time it stops at "bc" too
    assert reference_truncate("abcd", ["abcd", "bc"]) == "a"


def test_when_two_stop_strings_end_together_the_longer_one_is_removed():
    assert StopStringFilter(["cd", "bcd"]).feed("abcd") == ("a", True)
    assert reference_truncate("abcd", ["cd", "bcd"]) == "a"


def test_no_text_is_held_when_nothing_looks_like_a_stop_string():
    f = StopStringFilter(["STOP"])
    assert f.feed("hello world") == ("hello world", False) and f.held == ""


def test_the_filter_refuses_empty_stop_strings():
    with pytest.raises(ValueError):
        StopStringFilter([])
    with pytest.raises(ValueError):
        StopStringFilter(["ok", ""])


@pytest.mark.parametrize("seed", range(40))
def test_the_filter_does_not_depend_on_how_the_text_was_cut(seed):
    rng = random.Random(seed)
    stops = ["".join(rng.choice("ab") for _ in range(rng.randrange(1, 5))) for _ in range(rng.randrange(1, 4))]
    text = "".join(rng.choice("abc") for _ in range(rng.randrange(0, 40)))
    f, out, stopped = StopStringFilter(stops), "", False
    i = 0
    while i < len(text) and not stopped:
        j = min(len(text), i + rng.randrange(1, 6))
        piece, stopped = f.feed(text[i:j])
        out += piece
        assert len(f.held) <= max(len(s) for s in stops) - 1             # the hold-back is bounded
        i = j
    if not stopped:
        out += f.flush()
    assert out == reference_truncate(text, stops)
    assert stopped == any(text[:e].endswith(s) for s in stops for e in range(1, len(text) + 1))


# ---- the two together --------------------------------------------------------------------------------------------------

def test_a_stop_string_that_starts_inside_a_multibyte_character_stops_cleanly():
    tok = ByteBPETokenizer(target_vocab_size=256)
    s = TokenStream(tok, ["é!"])                                    # "é!" = C3 A9 21
    shown = ""
    for i in tok.encode("café! more"):
        text, hit = s.push(i)
        shown += text
        if hit:
            break
    assert shown == "caf" and s.stopped and s.matched == "é!" and s.text == "caf"


def test_a_stream_without_stop_strings_is_the_detokenizer():
    tok = bpe_with_merges()
    s = TokenStream(tok)
    ids = tok.encode("price 5" + EURO)
    assert "".join(s.push(i)[0] for i in ids) + s.flush() == "price 5" + EURO and not s.stopped


def test_pushing_after_a_stop_shows_nothing():
    s = TokenStream(PieceTokenizer(), ["cd"])
    assert [s.push(i) for i in (0, 2, 3, 4)] == [("a", False), ("", False), ("", True), ("", True)]
    assert s.flush() == "" and s.text == "a"


# ---- (3) the engine: exact schedules with a stub runner -----------------------------------------------------------------

def stub_engine(tokenizer, **kw):
    c = cfg(seqs=2, headroom=0, tokens=16, blocks=16, bs=4)
    pool = BlockPool(c.num_blocks, c.block_size)
    return Engine(StubRunner(), pool, c, 16, FakeClock(), tokenizer=tokenizer, **kw)


def texts(events):
    return [e.text for e in events]


def test_events_carry_the_new_text_and_the_last_one_releases_what_was_held():
    eng = stub_engine(PieceTokenizer())                                  # the stub continues a, b, c ...: token = last + 1
    r = eng.add_request([0], SamplingParams(max_new_tokens=5, stop_strings=("defz",)))
    events = eng.run_until_idle()
    assert [e.token_id for e in events] == [1, 2, 3, 4, 5]
    # "b", "c" shown; "d", "e", "f" could begin "defz" so they are held; the length limit then ends the request and
    # the last event releases them
    assert texts(events) == ["b", "c", "", "", "def"] and events[-1].reason == "length"
    assert r.stream.text == "bcdef"


def test_a_stop_string_ends_the_request_and_the_held_text_is_dropped():
    eng = stub_engine(PieceTokenizer())
    r = eng.add_request([0], SamplingParams(max_new_tokens=9, stop_strings=("def",)))
    events = eng.run_until_idle()
    assert [e.token_id for e in events] == [1, 2, 3, 4, 5]               # the token that completed it is kept in the ids
    assert texts(events) == ["b", "c", "", "", ""] and events[-1].finished and events[-1].reason == "stop"
    assert r.state == "finished" and r.finish_reason == "stop" and r.output_ids == [1, 2, 3, 4, 5]
    assert r.stream.text == "bc" and r.stream.matched == "def"


def test_a_stop_string_that_is_the_first_text_shows_nothing_at_all():
    eng = stub_engine(PieceTokenizer())
    eng.add_request([0], SamplingParams(max_new_tokens=9, stop_strings=("bc",)))
    events = eng.run_until_idle()
    assert texts(events) == ["", ""] and events[-1].reason == "stop"


def test_a_stop_token_id_is_kept_in_the_ids_but_not_shown_and_releases_held_text():
    eng = stub_engine(PieceTokenizer())
    r = eng.add_request([0], SamplingParams(max_new_tokens=9, stop_token_ids=(4,), stop_strings=("dxyz",)))
    events = eng.run_until_idle()
    assert r.output_ids == [1, 2, 3, 4] and events[-1].reason == "stop"
    assert texts(events) == ["b", "c", "", "d"]                          # "d" was held, 4 = "e" is the control token: not shown
    assert r.stream.text == "bcd"


def test_two_requests_stream_independently():
    eng = stub_engine(PieceTokenizer())
    a = eng.add_request([0], SamplingParams(max_new_tokens=4, stop_strings=("cd",)))
    b = eng.add_request([7], SamplingParams(max_new_tokens=4))
    events = eng.run_until_idle()
    shown = {r.id: "".join(e.text for e in events if e.request_id == r.id) for r in (a, b)}
    assert shown == {a.id: "b", b.id: "ijkl"} and a.finish_reason == "stop" and b.finish_reason == "length"


def test_a_cancelled_request_releases_its_held_text_with_the_abort_event():
    eng = stub_engine(PieceTokenizer())
    r = eng.add_request([0], SamplingParams(max_new_tokens=9, stop_strings=("defz",)))
    events = []
    for _ in range(4):                                                   # b, c, then d and e held
        events += eng.step()
    assert r.stream.filter.held == "de"
    eng.cancel(r.id)
    tail = eng.step()
    assert tail[-1].finished and tail[-1].reason == "cancelled" and tail[-1].text == "de"


def test_without_a_tokenizer_events_carry_no_text_and_stop_strings_are_refused():
    eng = stub_engine(None)
    eng.add_request([0], SamplingParams(max_new_tokens=3))
    assert texts(eng.run_until_idle()) == ["", "", ""]
    with pytest.raises(ValueError, match="tokenizer"):
        eng.add_request([0], SamplingParams(stop_strings=("x",)))
    assert eng._next_id == 1                                             # the refused request used no id


def test_sampling_params_validate_stop_strings_and_keep_the_old_defaults():
    p = SamplingParams()
    assert p.seed is None and p.stop_strings == ()
    with pytest.raises(ValueError, match="non-empty"):
        SamplingParams(stop_strings=("",))
    with pytest.raises(ValueError, match="tuple"):
        SamplingParams(stop_strings="abc")


# ---- (4) seeds and per-row sampling against generate() alone ------------------------------------------------------------

def engine_for(model, tokenizer=None, blocks=64, seqs=4, **kw):
    return Engine.from_model(model, cfg(blocks=blocks, seqs=seqs, **kw), FakeClock(), tokenizer=tokenizer)


def alone(model, prompt, n, seed, **kw):
    """What `generate()` returns for one request when its draws come from a generator with this seed."""
    g = torch.Generator().manual_seed(seed)
    out = generate(model, TOK, prompt, max_new_tokens=n, use_kv_cache=True, generator=g, **kw)
    return out[len(prompt):]


SAMPLERS = [
    dict(temperature=1.0, top_k=5),
    dict(temperature=0.8, top_p=0.9),
    dict(temperature=1.2, min_p=0.1),
    dict(temperature=1.0, top_k=8, top_p=0.95, min_p=0.05),
    dict(temperature=0.7, repetition_penalty=1.3),
]


@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("kw", SAMPLERS)
def test_a_seeded_sampled_request_equals_generate_with_the_same_generator(name, kw):
    model = model_for(name)
    eng = engine_for(model)
    r = eng.add_request(TOK.encode("the quick"), SamplingParams(max_new_tokens=10, seed=11, **kw))
    eng.run_until_idle()
    assert TOK.decode(r.output_ids) == alone(model, "the quick", 10, 11, **kw)


def test_a_mixed_batch_gives_every_row_what_it_would_get_alone():
    model = model_for("gqa_rope")
    eng = engine_for(model, seqs=8, blocks=96)
    specs = [("the quick", dict(temperature=0.0)),                       # greedy
             ("a", dict(temperature=1.0, top_k=3)),
             ("hello world and", dict(temperature=0.9, top_p=0.8)),
             ("xyz", dict(temperature=1.1, min_p=0.2)),
             ("jumps over the lazy dog", dict(temperature=0.0, repetition_penalty=1.4)),
             ("ab cd", dict(temperature=1.0, top_k=6, top_p=0.9, min_p=0.05)),
             ("q", dict(temperature=0.5, repetition_penalty=1.2)),
             ("lorem ipsum dolor", dict(temperature=1.0))]
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=9, seed=100 + i, **kw)) for i, (p, kw) in enumerate(specs)]
    eng.run_until_idle()
    for i, ((p, kw), r) in enumerate(zip(specs, reqs)):
        assert TOK.decode(r.output_ids) == alone(model, p, 9, 100 + i, **kw), (p, kw)


def test_a_seeded_output_is_identical_whoever_shares_the_batch():
    model = model_for("gqa_alibi")
    sp = SamplingParams(max_new_tokens=12, temperature=1.0, top_k=7, seed=5)
    outs = []
    for mates in ([], ["a"], ["jumps over the lazy dog", "q q", "xyz", "lorem ipsum dolor"]):
        eng = engine_for(model, seqs=8, blocks=96)
        for m in mates[:2]:                                              # mates that arrive before it ...
            eng.add_request(TOK.encode(m), SamplingParams(max_new_tokens=14, temperature=1.0, seed=99))
        target = eng.add_request(TOK.encode("the quick"), sp)
        for m in mates[2:]:                                              # ... and after it, with other settings
            eng.add_request(TOK.encode(m), SamplingParams(max_new_tokens=5, temperature=0.6, top_p=0.5, seed=7))
        eng.run_until_idle()
        outs.append(target.output_ids)
    assert outs[0] == outs[1] == outs[2] and len(outs[0]) == 12


def test_a_seeded_output_survives_preemption():
    model = model_for("gqa_rope")
    sp = SamplingParams(max_new_tokens=10, temperature=1.0, top_k=6, seed=3)
    eng = engine_for(model, seqs=4, blocks=64)
    solo = eng.add_request(TOK.encode("the quick"), sp)
    eng.run_until_idle()
    eng = engine_for(model, seqs=4, blocks=9, headroom=0)                # a pool so small that requests are evicted
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=10, temperature=1.0, top_k=6, seed=3 + i))
            for i, p in enumerate(["the quick", "hello world and", "jumps over the lazy dog", "lorem ipsum dolor"])]
    eng.run_until_idle()
    assert sum(r.n_preemptions for r in reqs) > 0
    assert reqs[0].output_ids == solo.output_ids


def test_different_seeds_differ_and_the_same_seed_repeats():
    model = model_for("gqa_rope")

    def run(seed):
        eng = engine_for(model)
        r = eng.add_request(TOK.encode("the quick"), SamplingParams(max_new_tokens=16, temperature=1.5, seed=seed))
        eng.run_until_idle()
        return r.output_ids

    assert run(1) == run(1) and run(1) != run(2) and run(2) != run(3)


def test_requests_without_a_seed_still_use_the_global_generator():
    model = model_for("gqa_rope")

    def run():
        torch.manual_seed(1234)
        eng = engine_for(model)
        r = eng.add_request(TOK.encode("the quick"), SamplingParams(max_new_tokens=10, temperature=1.0, top_k=5))
        assert r.generator is None
        eng.run_until_idle()
        return r.output_ids

    assert run() == run()


def test_without_a_generator_sampling_is_the_old_multinomial_draw():
    logits = torch.randn(3, 20)
    for args in (dict(temperature=1.0), dict(temperature=0.7, top_k=4), dict(temperature=1.0, top_p=0.6, min_p=0.1)):
        torch.manual_seed(9)
        base = _sample_next(logits, args["temperature"], args.get("top_k"), args.get("top_p"), args.get("min_p"))
        torch.manual_seed(9)
        none = _sample_next(logits, args["temperature"], args.get("top_k"), args.get("top_p"), args.get("min_p"), generator=None)
        torch.manual_seed(9)
        probs = torch.softmax(_filtered(logits, args), dim=-1)
        assert torch.equal(base, none) and torch.equal(base, torch.multinomial(probs, 1))


def _filtered(logits, args):
    from qwenmoe.model.generate import filter_min_p, filter_top_k, filter_top_p
    x = logits / args["temperature"]
    if args.get("top_k"):
        x = filter_top_k(x, args["top_k"])
    if args.get("top_p"):
        x = filter_top_p(x, args["top_p"])
    if args.get("min_p"):
        x = filter_min_p(x, args["min_p"])
    return x


def test_draw_from_cdf_by_hand():
    probs = torch.tensor([[0.5, 0.0, 0.25, 0.25]])                         # cdf = 0.5, 0.5, 0.75, 1.0
    expect = [(0.0, 0), (0.49, 0), (0.5, 2), (0.74, 2), (0.75, 3), (0.999, 3)]   # the first id whose cdf EXCEEDS u
    for u, want in expect:
        assert int(draw_from_cdf(probs, torch.tensor([[u]]))[0, 0]) == want, u


def test_draw_from_cdf_scales_u_by_the_total_not_by_one():
    # a float32 sum of 150k probabilities ends a hair off 1; the helper must use the actual total. Weights summing to 2 show it:
    w = torch.tensor([[1.0, 1.0]])
    assert [int(draw_from_cdf(w, torch.tensor([[u]]))[0, 0]) for u in (0.25, 0.49, 0.5, 0.75)] == [0, 0, 1, 1]


def test_draw_from_cdf_never_returns_a_token_with_probability_zero():
    probs = torch.tensor([[0.0, 0.7, 0.3, 0.0, 0.0]])
    assert {int(draw_from_cdf(probs, torch.tensor([[u / 100]]))[0, 0]) for u in range(100)} == {1, 2}
    # u rounding up to the total would land past the last id, which has probability 0: it goes to the likeliest token
    assert int(draw_from_cdf(probs, torch.tensor([[1.0]]))[0, 0]) == 1
    assert int(draw_from_cdf(probs, torch.tensor([[torch.nextafter(torch.tensor(1.0), torch.tensor(0.0)).item()]]))[0, 0]) in (1, 2)


def test_a_generator_supplies_exactly_one_uniform_per_row_and_the_token_follows_from_it():
    logits = torch.randn(2, 12)
    g = torch.Generator().manual_seed(21)
    got = _sample_next(logits, 1.0, None, None, generator=g)
    u = torch.rand(2, 1, generator=torch.Generator().manual_seed(21))
    assert torch.equal(got, draw_from_cdf(torch.softmax(logits, -1), u))
    cdf = torch.softmax(logits, -1).cumsum(-1)
    for row in range(2):                                                   # and by an explicit loop, not the library's search
        want = next(i for i in range(12) if cdf[row, i] > u[row, 0] * cdf[row, -1])
        assert int(got[row, 0]) == want
    assert torch.equal(g.get_state(), _advanced(21, 2))                    # two uniforms drawn, no more


def _advanced(seed, n):
    g = torch.Generator().manual_seed(seed)
    torch.rand(n, 1, generator=g)
    return g.get_state()


def test_top_k_is_respected_with_a_generator_and_the_frequencies_match_the_probabilities():
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0, -2.0]])
    g = torch.Generator().manual_seed(5)
    n = 6000
    counts = torch.zeros(5)
    for _ in range(n):
        counts[int(_sample_next(logits, 1.0, 3, None, generator=g)[0, 0])] += 1
    p = torch.softmax(logits[0, :3], -1)
    assert counts[3:].sum() == 0                                           # outside the top 3: never drawn
    sigma = (p * (1 - p) / n).sqrt()
    assert ((counts[:3] / n - p).abs() < 4 * sigma).all()


def test_a_seeded_request_does_not_touch_the_global_generator():
    model = model_for("gqa_rope")
    torch.manual_seed(77)
    expected = torch.rand(3)
    torch.manual_seed(77)
    eng = engine_for(model)
    eng.add_request(TOK.encode("the quick"), SamplingParams(max_new_tokens=6, temperature=1.0, seed=1))
    eng.run_until_idle()
    assert torch.equal(torch.rand(3), expected)


# ---- the engine with real text: bytes that split characters, end to end ------------------------------------------------------

def test_the_streamed_text_of_a_sampled_byte_model_equals_decoding_its_ids():
    tok = bpe_with_merges()
    model = model_for("gqa_rope", vocab_size=tok.vocab_size)
    eng = engine_for(model, tok, seqs=4, blocks=96)
    reqs = [eng.add_request([65 + i, 66], SamplingParams(max_new_tokens=24, temperature=1.5, seed=40 + i)) for i in range(4)]
    events = eng.run_until_idle()
    for r in reqs:
        shown = "".join(e.text for e in events if e.request_id == r.id)
        assert shown == tok.decode(r.output_ids) == r.stream.text


def test_a_preempted_request_never_repeats_or_loses_text():
    tok = bpe_with_merges()
    model = model_for("gqa_rope", vocab_size=tok.vocab_size)
    eng = engine_for(model, tok, seqs=4, blocks=9, headroom=0)
    reqs = [eng.add_request([65 + i, 66, 67, 68], SamplingParams(max_new_tokens=12, temperature=1.0, seed=i)) for i in range(4)]
    events = eng.run_until_idle()
    assert sum(r.n_preemptions for r in reqs) > 0
    for r in reqs:
        assert "".join(e.text for e in events if e.request_id == r.id) == tok.decode(r.output_ids)


# ---- (5) the async iterator ---------------------------------------------------------------------------------------------------

def collect(agen):
    async def go():
        return [c async for c in agen]
    return go()


def test_the_async_iterator_streams_each_request_and_ends_with_a_reason():
    eng = stub_engine(PieceTokenizer())
    server = AsyncEngine(eng)

    async def main():
        return await asyncio.gather(
            collect(server.generate([0], SamplingParams(max_new_tokens=4, stop_strings=("cd",)))),
            collect(server.generate("h", SamplingParams(max_new_tokens=4))),
        )

    a, b = asyncio.run(main())
    assert "".join(c.text for c in a) == "b" and a[-1].finished and a[-1].reason == "stop"
    assert "".join(c.text for c in b) == "ijkl" and [c.token_id for c in b] == [8, 9, 10, 11] and b[-1].reason == "length"
    assert not eng.has_unfinished


def test_chunks_arrive_one_iteration_at_a_time_not_all_at_the_end():
    eng = stub_engine(PieceTokenizer())
    server = AsyncEngine(eng)
    seen = []

    async def main():
        async for chunk in server.generate([0], SamplingParams(max_new_tokens=5)):
            seen.append((eng.iteration, chunk.text))

    asyncio.run(main())
    assert [t for _, t in seen] == ["b", "c", "d", "e", "f"]
    assert [i for i, _ in seen] == sorted(set(i for i, _ in seen)) and len({i for i, _ in seen}) == 5   # one chunk per iteration


def test_leaving_the_loop_early_cancels_the_request():
    eng = stub_engine(PieceTokenizer())
    server = AsyncEngine(eng)

    async def main():
        async for chunk in server.generate([0], SamplingParams(max_new_tokens=9)):
            break                                                        # the client went away after one chunk
        await asyncio.sleep(0)
        while eng.has_unfinished:                                        # the driver is still running; let it finish
            await asyncio.sleep(0)

    asyncio.run(main())
    r = eng.requests[0]
    assert r.state == "aborted" and r.finish_reason == "cancelled" and len(r.output_ids) < 9
    assert eng.pool.n_used == 0                                          # its blocks went back to the pool


def test_a_crashing_engine_raises_in_the_consumer_instead_of_hanging():
    eng = stub_engine(PieceTokenizer())

    def boom(reqs):
        raise RuntimeError("kernel failed")

    eng.runner.prefill = boom
    server = AsyncEngine(eng)

    async def main():
        return await asyncio.wait_for(collect(server.generate([0], SamplingParams(max_new_tokens=3))), timeout=5)

    with pytest.raises(RuntimeError, match="kernel failed"):
        asyncio.run(main())


def test_the_async_engine_needs_a_tokenizer():
    with pytest.raises(ValueError, match="tokenizer"):
        AsyncEngine(stub_engine(None))
