"""Reproduces every number in `058-sampling-and-streaming.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_058_sampling_and_streaming.py

  HAND      inverse-CDF sampling worked on four probabilities, why a global random generator couples a request to its
            batch-mates and a per-request stream does not, the bit arithmetic of one UTF-8 character and what a token that
            ends inside it must emit, and what a stop string forces a stream to hold back.
  COMPUTED  the real `draw_from_cdf`, `Engine`, `IncrementalDetokenizer`, `StopStringFilter` asserted against each hand number,
            plus two exhaustive checks (every short byte string; every short text, stop set and way of cutting it).
  MEASURED  2026-11-26, one LOADED laptop (load average 4-6, 11 GB of swap; MPS, torch 2.13.0, fp32): `scripts/bench_streaming.py`.
            Embedded as labelled inputs; every ratio and every total is recomputed here.

Part B is Qwen3-1.7B (a 152k-token vocabulary and a tokenizer that merged most multi-byte characters); ours has a 4,097-token vocabulary
and, trained on ASCII-folded text, merged none.
"""
from __future__ import annotations

import itertools
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from qwenmoe.config import EngineConfig, ModelConfig  # noqa: E402
from qwenmoe.infer.bench import FakeClock  # noqa: E402
from qwenmoe.infer.engine import Engine  # noqa: E402
from qwenmoe.infer.paged_cache import BlockPool  # noqa: E402
from qwenmoe.infer.request import SamplingParams  # noqa: E402
from qwenmoe.infer.streaming import IncrementalDetokenizer, StopStringFilter, TokenStream, reference_truncate  # noqa: E402
from qwenmoe.model.generate import _sample_next, draw_from_cdf  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402
from qwenmoe.tokenizer.bpe import ByteBPETokenizer  # noqa: E402
from qwenmoe.tokenizer.char import CharTokenizer  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# =========================================================================================================
hr("Part 1 -- Inverse-CDF sampling on four probabilities (HAND)")
# =========================================================================================================
probs = [0.5, 0.0, 0.25, 0.25]
cdf = list(itertools.accumulate(probs))
print(f"  probabilities {probs}   cumulative {cdf}")
assert cdf == [0.5, 0.5, 0.75, 1.0]
# id i owns the interval [cdf[i-1], cdf[i]); its width is its probability, and a zero-probability id owns an empty interval
widths = [cdf[0]] + [cdf[i] - cdf[i - 1] for i in range(1, 4)]
assert widths == probs
print(f"  interval widths {widths}  (id 1 owns [0.5, 0.5): nothing)")
hand = [(0.0, 0), (0.49, 0), (0.5, 2), (0.74, 2), (0.75, 3), (0.999, 3)]
print("  u      first id whose cumulative probability exceeds u")
for u, want in hand:
    by_loop = next(i for i, c in enumerate(cdf) if c > u)
    real = int(draw_from_cdf(torch.tensor([probs]), torch.tensor([[u]]))[0, 0])
    print(f"  {u:<6} {by_loop}  (draw_from_cdf: {real})")
    assert by_loop == want == real
# the total is used, not 1: weights that sum to 2
w = torch.tensor([[1.0, 1.0]])
assert [int(draw_from_cdf(w, torch.tensor([[u]]))[0, 0]) for u in (0.25, 0.49, 0.5, 0.75)] == [0, 0, 1, 1]
# a uniform that rounds up to the total would land past the last id, which here has probability 0
p0 = torch.tensor([[0.0, 0.7, 0.3, 0.0, 0.0]])
assert int(draw_from_cdf(p0, torch.tensor([[1.0]]))[0, 0]) == 1                       # the likeliest id, never a zero-probability one
assert {int(draw_from_cdf(p0, torch.tensor([[k / 1000]]))[0, 0]) for k in range(1000)} == {1, 2}
print("  zero-probability ids are never drawn: over u = 0, 0.001 ... 0.999 only ids 1 and 2 appear  OK")

g = torch.Generator().manual_seed(0)
N = 40_000
u_all = torch.rand(N, 1, generator=g)
drawn = draw_from_cdf(torch.tensor([probs]).expand(N, 4), u_all)[:, 0]
counts = torch.bincount(drawn, minlength=4).tolist()
print(f"  {N} draws: counts {counts}  frequencies {[round(c / N, 4) for c in counts]}")
for c, p in zip(counts, probs):
    sigma = math.sqrt(p * (1 - p) / N)
    assert abs(c / N - p) <= 4 * sigma + 1e-12, (c, p)
assert counts[1] == 0
print("  each frequency within 4 standard errors of its probability  OK")

# =========================================================================================================
hr("Part 2 -- Why a request needs its own random stream (HAND, then the real engine)")
# =========================================================================================================
print("""
  One global generator hands out one number per sampled token, to whoever samples next. Request X's k-th token then uses the
  (k + number of tokens its batch-mates sampled before that point)-th number: which depends on who else is in the batch and how
  the iterations interleave. A private generator, advanced exactly once per sampled token, makes X's k-th token a function of
  its own k-th number and its own logits, and of nothing else.""")
tok = CharTokenizer()
tok.train("abcdefghijklmnopqrstuvwxyz ")
torch.manual_seed(0)
tiny = QwenMoEModel(ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=32, max_seq_len=64,
                                n_routed_experts=4, top_k=2, n_shared_experts=1, init_std=0.6)).eval()


def engine():
    c = EngineConfig(block_size=4, num_blocks=64, max_num_seqs=8, max_num_batched_tokens=64, prefill_chunk_tokens=64)
    return Engine.from_model(tiny, c, FakeClock())


def run(mates: int, seed: int | None, global_seed: int = 0) -> list[int]:
    torch.manual_seed(global_seed)
    eng = engine()
    for j in range(mates):
        eng.add_request(tok.encode("hello"[: 3 + j % 3]), SamplingParams(max_new_tokens=9, temperature=1.0))
    x = eng.add_request(tok.encode("the quick"), SamplingParams(max_new_tokens=9, temperature=1.0, seed=seed))
    eng.run_until_idle()
    return x.output_ids


alone_global, mates_global = run(0, None), run(3, None)
print(f"  no seed:   alone  {alone_global}\n             with 3 sampled mates {mates_global}")
assert alone_global != mates_global, "the draws were shared with the mates, so the output should have changed"
alone_seed, mates_seed = run(0, 7), run(3, 7)
print(f"  seed 7:    alone  {alone_seed}\n             with 3 sampled mates {mates_seed}")
assert alone_seed == mates_seed
assert run(3, 7, global_seed=123) == alone_seed                      # nor does the global generator's state matter
assert run(0, 8) != alone_seed                                       # and a different seed is a different stream
print("  the seeded request is the same alone, with mates, and under another global seed; seed 8 differs  OK")

# a seeded request advances its generator exactly once per sampled token
eng = engine()
x = eng.add_request(tok.encode("the quick"), SamplingParams(max_new_tokens=9, temperature=1.0, seed=7))
eng.run_until_idle()
mirror = torch.Generator().manual_seed(7)
torch.rand(len(x.output_ids), 1, generator=mirror)
assert torch.equal(x.generator.get_state(), mirror.get_state())
print(f"  {len(x.output_ids)} tokens sampled, {len(x.output_ids)} uniform numbers drawn from its generator  OK")

# the same stream survives preemption by recompute: a pool too small for everyone
tight = EngineConfig(block_size=4, num_blocks=16, max_num_seqs=4, max_num_batched_tokens=64, prefill_chunk_tokens=64, block_headroom=0)
eng = Engine.from_model(tiny, tight, FakeClock())
reqs = [eng.add_request(tok.encode(p), SamplingParams(max_new_tokens=14, temperature=1.0, seed=7 if i == 0 else 50 + i))
        for i, p in enumerate(["the quick", "jumps over the lazy", "hello world and", "lorem ipsum dolor"])]
eng.run_until_idle()
pre = sum(r.n_preemptions for r in reqs)
alone14 = engine()
y = alone14.add_request(tok.encode("the quick"), SamplingParams(max_new_tokens=14, temperature=1.0, seed=7))
alone14.run_until_idle()
print(f"  tight pool: {pre} preemptions; request 0 equals its unpreempted self: {reqs[0].output_ids == y.output_ids}")
assert pre > 0 and reqs[0].output_ids == y.output_ids

# =========================================================================================================
hr("Part 3 -- A token can end inside a character (HAND, then the real detokenizer)")
# =========================================================================================================
euro = "€"
cp = ord(euro)
bits = format(cp, "016b")
print(f"  U+{cp:04X} = {bits}")
b1, b2, b3 = 0b11100000 | (cp >> 12), 0b10000000 | ((cp >> 6) & 0x3F), 0b10000000 | (cp & 0x3F)
print(f"  3-byte form 1110xxxx 10xxxxxx 10xxxxxx -> {b1:08b} {b2:08b} {b3:08b} = {b1:02X} {b2:02X} {b3:02X}")
assert bytes([b1, b2, b3]) == euro.encode("utf-8") == b"\xe2\x82\xac"
assert [(b >> 6) == 0b10 for b in (b1, b2, b3)] == [False, True, True]            # lead byte, then two continuation bytes
bpe = ByteBPETokenizer(target_vocab_size=256)                                      # untrained: one token per byte
ids = bpe.encode("5" + euro + "!")
d = IncrementalDetokenizer(bpe)
pieces = [d.push(i) for i in ids]
naive = [bpe.decode([i]) for i in ids]
print(f"  ids {ids}")
print(f"  decode each token alone : {naive}")
print(f"  incremental detokenizer : {pieces}  then flush {d.flush()!r}")
assert ids == [0x35, 0xE2, 0x82, 0xAC, 0x21] and pieces == ["5", "", "", euro, "!"]
assert naive == ["5", "�", "�", "�", "!"] and "".join(naive) != "5" + euro + "!"
assert "".join(pieces) == "5" + euro + "!"

# every byte string of length <= 2, and of length 3 over bytes from every class: pieces + flush equal decoding the whole thing
bad_checked = 0
for n in (1, 2):
    for bs in itertools.product(range(256), repeat=n):
        d = IncrementalDetokenizer(bpe)
        assert "".join(d.push(i) for i in bs) + d.flush() == bpe.decode(list(bs)), bs
        bad_checked += 1
classes = [0x41, 0x7F, 0x80, 0x82, 0x9F, 0xA9, 0xAC, 0xBF, 0xC2, 0xC3, 0xDF, 0xE0, 0xE2, 0xED, 0xEF, 0xF0, 0xF4, 0xF5, 0xFF]
for bs in itertools.product(classes, repeat=3):
    d = IncrementalDetokenizer(bpe)
    assert "".join(d.push(i) for i in bs) + d.flush() == bpe.decode(list(bs)), bs
    bad_checked += 1
print(f"  {bad_checked} byte strings (all of length 1 and 2, and {len(classes)}^3 of length 3): pieces + flush == decode of the whole  OK")
assert bad_checked == 256 + 256 ** 2 + len(classes) ** 3

# =========================================================================================================
hr("Part 4 -- What a stop string must hold back (HAND, then the real filter)")
# =========================================================================================================
print('  stop "STOP". Fed pieces, what is shown, what is held:')
f = StopStringFilter(["STOP"])
rows = []
for piece in ["ab ST", "O", "P and more"]:
    shown, hit = f.feed(piece)
    rows.append((piece, shown, f.held, hit))
    print(f"    fed {piece!r:14} shown {shown!r:8} held {f.held!r:6} stopped {hit}")
assert rows == [("ab ST", "ab ", "ST", False), ("O", "", "STO", False), ("P and more", "", "", True)]
# the bound: what is held is a proper prefix of a stop string, so shorter than the longest stop
assert all(len(h) <= len("STOP") - 1 for _, _, h, _ in rows)

print('  stop "aab", text "aaab": the held suffix is the LONGEST one that begins a stop string')
f = StopStringFilter(["aab"])
assert f.feed("aaa") == ("a", False) and f.held == "aa"
assert f.feed("b") == ("", True)
assert reference_truncate("aaab", ["aab"]) == "a"
print('    "aaa" -> shows "a", holds "aa"; "b" completes "aab"; the total shown is "a", the text cut at the match')

print('  two stop strings "abcd" and "bc", text "abcd": the match that ENDS first wins, not the one that starts first')
assert StopStringFilter(["abcd", "bc"]).feed("abcd") == ("a", True)
fc = StopStringFilter(["abcd", "bc"])
assert [fc.feed(c) for c in "abc"] == [("", False), ("", False), ("a", True)]
assert reference_truncate("abcd", ["abcd", "bc"]) == "a"
assert StopStringFilter(["cd", "bcd"]).feed("abcd") == ("a", True)                # one end: the longer match removes more
print('    in one piece or one character at a time the result is "a"  OK')

# exhaustive: every text up to length 7 over {a,b,c}, every stop set from a family, every way of cutting the text
stop_sets = [["a"], ["ab"], ["bc"], ["abc"], ["aab"], ["ab", "bc"], ["abc", "b"], ["aa", "bcb"], ["ca", "abc"], ["cab", "bab", "a"]]
cases = 0
for n in range(0, 8):
    for text in map("".join, itertools.product("abc", repeat=n)):
        for stops in stop_sets:
            want = reference_truncate(text, stops)
            for cuts in range(1 << max(n - 1, 0)):                              # each of the n-1 gaps is a cut or not
                pieces, cur = [], ""
                for k, ch in enumerate(text):
                    cur += ch
                    if k == n - 1 or (cuts >> k) & 1:
                        pieces.append(cur)
                        cur = ""
                flt, out, stopped = StopStringFilter(stops), "", False
                for pc in pieces:
                    shown, stopped = flt.feed(pc)
                    out += shown
                    assert len(flt.held) <= max(map(len, stops)) - 1
                    if stopped:
                        break
                if not stopped:
                    out += flt.flush()
                assert out == want, (text, stops, pieces)
                cases += 1
print(f"  {cases} (text, stop set, cutting) cases: the result is the text cut at the first match, however it was cut  OK")

# =========================================================================================================
hr("Part 5 -- The engine, event by event (HAND, then the real Engine with a stub runner)")
# =========================================================================================================


class Pieces:
    chars = "abcdefghijklmnop"

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


class Stub:
    """Puts all the probability on (last token + 1): the model's answer is a pure function of the history."""

    def _logits(self, reqs):
        out = torch.zeros(len(reqs), 16)
        for i, r in enumerate(reqs):
            out[i, (r.tokens[-1] + 1) % 16] = 1.0
        return out

    prefill = decode = _logits


def stub(params):
    c = EngineConfig(block_size=4, num_blocks=16, max_num_seqs=2, max_num_batched_tokens=16, prefill_chunk_tokens=16, block_headroom=0)
    pool = BlockPool(c.num_blocks, c.block_size)
    eng = Engine(Stub(), pool, c, 16, FakeClock(), tokenizer=Pieces())
    r = eng.add_request([0], params)
    return r, eng.run_until_idle()


print("  the stub continues a, b, c ...: prompt [0] produces tokens 1, 2, 3, 4, 5 = b, c, d, e, f")
cases = [
    ("stop 'defz', limit 5 tokens (a prefix of the stop is still held when the limit ends the request)", SamplingParams(max_new_tokens=5, stop_strings=("defz",)),
     ["b", "c", "", "", "def"], "length", "bcdef"),
    ("stop 'def'", SamplingParams(max_new_tokens=9, stop_strings=("def",)), ["b", "c", "", "", ""], "stop", "bc"),
    ("stop 'bc' (the first text)", SamplingParams(max_new_tokens=9, stop_strings=("bc",)), ["", ""], "stop", ""),
    ("stop token id 4 ('e') and stop string 'dxyz'", SamplingParams(max_new_tokens=9, stop_token_ids=(4,), stop_strings=("dxyz",)),
     ["b", "c", "", "d"], "stop", "bcd"),
]
for label, sp, want_texts, want_reason, want_total in cases:
    r, events = stub(sp)
    got = [e.text for e in events]
    print(f"    {label}\n      event texts {got}  reason {events[-1].reason}  shown {r.stream.text!r}  tokens {r.output_ids}")
    assert got == want_texts and events[-1].reason == want_reason and r.stream.text == want_total
    assert "".join(got) == want_total
print("  a stop string ends the request AFTER its last token was computed: that token stays in output_ids, its text is never shown  OK")

# the streamed text of a sampled byte-level model is exactly the decoded ids, split characters and all
bt = ByteBPETokenizer(target_vocab_size=300)
bt.train(("price 5" + euro + " " + euro * 6 + " 日本語 " * 8 + "café ") * 40)
torch.manual_seed(0)
bm = QwenMoEModel(ModelConfig(vocab_size=bt.vocab_size, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=32, max_seq_len=64,
                              n_routed_experts=4, top_k=2, n_shared_experts=1, init_std=0.6)).eval()
c = EngineConfig(block_size=4, num_blocks=64, max_num_seqs=8, max_num_batched_tokens=64, prefill_chunk_tokens=64)
eng = Engine.from_model(bm, c, FakeClock(), tokenizer=bt)
rs = [eng.add_request([65 + i, 66], SamplingParams(max_new_tokens=24, temperature=1.5, seed=40 + i)) for i in range(4)]
evs = eng.run_until_idle()
n_repl = 0
for r in rs:
    shown = "".join(e.text for e in evs if e.request_id == r.id)
    assert shown == bt.decode(r.output_ids)
    n_repl += shown.count("�")
print(f"  4 sampled requests of 24 random-byte tokens: streamed text == decode(ids) for all four ({n_repl} replacement characters, the same as decode gives)  OK")

print("\nPARTS 1-5 PASSED")

# =========================================================================================================
hr("Part 6 -- Measured on both models (MEASURED inputs, everything derived from them recomputed)")
# =========================================================================================================
# scripts/bench_streaming.py, 2026-11-26, MPS, fp32, one loaded laptop. (name, characters, tokens, tokens that decode to U+FFFD alone, tokens that show nothing)
OURS = {"english": (41, 10, 0, 0), "accents": (41, 29, 12, 6), "currency": (34, 23, 7, 4), "cjk": (13, 39, 39, 26),
        "cyrillic": (22, 38, 32, 16), "emoji": (22, 19, 12, 9)}
QWEN = {"english": (41, 9, 0, 0), "accents": (41, 15, 0, 0), "currency": (34, 16, 0, 0), "cjk": (13, 9, 0, 0),
        "cyrillic": (22, 9, 0, 0), "emoji": (22, 9, 4, 2)}
CORPUS = {"ours": (300_000, 87_033, 0), "qwen3": (300_000, 64_341, 0)}

print("  (a) The boundary problem on the real tokenizers (six short strings written for this test, so the counts describe THOSE strings)")
for name, rows in (("ours (4,097 tokens, trained on ASCII-folded text)", OURS), ("Qwen3-1.7B (151,669 tokens)", QWEN)):
    non_en = [v for k, v in rows.items() if k != "english"]
    toks, broken = sum(v[1] for v in non_en), sum(v[2] for v in non_en)
    print(f"  {name}: non-English strings: {broken} of {toks} tokens decode to U+FFFD alone = {broken / toks:.1%}")
    for k, (ch, tk, br, sil) in rows.items():
        print(f"      {k:9s} {ch:3d} chars -> {tk:3d} tokens ({tk / ch:.2f} per char), {br:3d} broken alone, {sil:3d} show nothing")
        assert sil <= br <= tk                                          # a silent token is one that does not finish a character, so it is broken alone; the byte that finishes one is broken alone too, but speaks
assert rows is QWEN
assert sum(v[2] for k, v in OURS.items() if k != "english") == 102 and sum(v[1] for k, v in OURS.items() if k != "english") == 148
assert sum(v[2] for k, v in QWEN.items() if k != "english") == 4 and sum(v[1] for k, v in QWEN.items() if k != "english") == 58
assert OURS["cjk"][1] == 3 * OURS["cjk"][0] and OURS["cjk"][2] == OURS["cjk"][1]            # each CJK character is 3 bytes = 3 tokens, every one broken alone
assert OURS["cjk"][3] == OURS["cjk"][1] - OURS["cjk"][0]                                    # and 2 of every 3 are silent: all but the byte that finishes the character
assert OURS["cyrillic"][2] == 2 * OURS["cyrillic"][3]                                       # 2-byte letters: both bytes broken alone, one silent (16 letters: 32 broken, 16 silent)
for k, (ch, tk, br) in CORPUS.items():
    print(f"  {k}: the English corpus sample: {tk} tokens for {ch} characters, {br} broken alone")
    assert br == 0

# recompute the counts from the real tokenizers when they are on this machine (git-ignored files: SKIP if absent)
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("bench_streaming", ROOT / "scripts" / "bench_streaming.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def recount(tokenizer, expect, label):
    for k, (ch, tk, br, sil) in expect.items():
        text = bench.SAMPLES[k]
        ids = tokenizer.encode(text)
        stream = TokenStream(tokenizer)
        pieces = [stream.push(i)[0] for i in ids]
        shown = "".join(pieces) + stream.flush()
        got = (len(text), len(ids), sum("\ufffd" in tokenizer.decode([i]) for i in ids), sum(p == "" for p in pieces))
        assert got == (ch, tk, br, sil), (label, k, got, (ch, tk, br, sil))
        assert shown == text == tokenizer.decode(ids)
    print(f"  {label}: all six strings recounted from the real tokenizer: identical  OK")


ckpt = ROOT / "runs" / "fineweb_300m" / "checkpoints" / "latest.pt"
if ckpt.exists():
    from qwenmoe.tokenizer.base import build_tokenizer_from_meta  # noqa: E402

    recount(build_tokenizer_from_meta(torch.load(ckpt, map_location="cpu", weights_only=False)["tokenizer_meta"]), OURS, "ours")
else:
    print("  SKIP: runs/fineweb_300m/checkpoints/latest.pt is not on this machine (git-ignored)")
snap = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots").glob("*/tokenizer.json"))
try:
    if not snap:
        raise FileNotFoundError
    from qwenmoe.infer.hf_import import HFTokenizer  # noqa: E402

    recount(HFTokenizer(snap[-1]), QWEN, "Qwen3")
except (FileNotFoundError, ImportError) as e:
    print(f"  SKIP: Qwen3's tokenizer.json or the opt-in `realmodel` group is not available ({type(e).__name__})")

print("\n  (b) Does a seeded request give the same tokens alone, in a batch of four with other settings, and from generate()?")
PARITY = {"ours": {"sampled": (20, 20, 20), "greedy": (20, 20, 20)}, "qwen3": {"sampled": (12, 12, 12), "greedy": (12, 12, 12)}}
NEW = 24
for m, modes in PARITY.items():
    for mode, (n, ab, ag) in modes.items():
        print(f"  {m:6s} {mode:8s}: {n} requests x {NEW} tokens: alone == batched {ab}/{n}, alone == generate() {ag}/{n}")
        assert ab == ag == n
tot = sum(v["sampled"][0] for v in PARITY.values()) * NEW
print(f"  {tot} sampled tokens compared per condition: no divergence (on MPS fp32, where a batch changes the matmul shapes)")
assert tot == 768

print("\n  (c) How much text does a stop string hold back in real generated text? (16 sampled requests per row, up to 64 tokens)")
# (label, stop strings, [ours: ended by stop, tokens streamed, tokens with text held, max held chars], [qwen3: same])
HOLD = [("newline", ("\n",), (15, 483, 0, 0), (8, 784, 0, 0)),
        ("blank line", ("\n\n",), (0, 1024, 15, 1), (5, 839, 10, 1)),
        ("sentence start", (". The",), (6, 780, 31, 1), (5, 787, 17, 1)),
        ("two strings", ("\n\n", ". The"), (7, 888, 94, 3), (9, 776, 42, 1))]
for label, stops, ours, qwen in HOLD:
    bound = max(map(len, stops)) - 1
    for who, (ended, events, held, mx) in (("ours", ours), ("qwen3", qwen)):
        print(f"  {label:15s} {who:6s} ended by stop {ended:2d}/16, text held after {held:3d}/{events} tokens = {held / events:5.2%}, max held {mx} chars (bound {bound})")
        assert mx <= bound and (held == 0 or bound > 0)
assert max(h[2][3] for h in HOLD) == 3 and all(h[2][3] <= max(map(len, h[1])) - 1 for h in HOLD)
print("  a one-character stop string never holds anything back; the longest hold seen is 3 characters of a 5-character stop (the bound is 4)  OK")
print("  in every one of the 8 runs the streamed text equals the full text cut at the first stop (reference_truncate): 0 mismatches")

print("\n  (d) What one sampled token costs (ms per call, median of 100 after 20 warm-ups; MPS; 4-6 load average, so +-20% drift: see the control)")
COST = {   # final run: ours (vocab 4,097) and Qwen3 (151,936)
    "ours": {"greedy, one argmax for 8 rows": 0.176, "one row, top-k 40, global generator": 0.263, "one row, top-k 40, own generator": 0.376,
             "one row, top-k 40, first design (CPU multinomial)": 0.216, "8 rows top-k+top-p, a host copy per row": 3.747,
             "8 rows top-k+top-p, one host copy": 2.807, "control: greedy again": 0.133},
    "qwen3": {"greedy, one argmax for 8 rows": 1.165, "one row, top-k 40, global generator": 1.096, "one row, top-k 40, own generator": 1.272,
              "one row, top-k 40, first design (CPU multinomial)": 1.873, "8 rows top-k+top-p, a host copy per row": 13.394,
              "8 rows top-k+top-p, one host copy": 11.792, "control: greedy again": 1.188},
}
EARLIER = {"ours": (3.672, 2.896), "qwen3": (13.189, 13.185)}      # the same two 8-row cases in the earlier run of the same session
STEP8 = {"ours": 70.06, "qwen3": 105.00}                            # decode step at B=8, journal 053 (equal prompts, fp32, MPS)
for who, c in COST.items():
    own, glob = c["one row, top-k 40, own generator"], c["one row, top-k 40, global generator"]
    first = c["one row, top-k 40, first design (CPU multinomial)"]
    drift = c["control: greedy again"] / c["greedy, one argmax for 8 rows"] - 1
    per_row, one = c["8 rows top-k+top-p, a host copy per row"], c["8 rows top-k+top-p, one host copy"]
    extra = per_row - c["greedy, one argmax for 8 rows"]
    e_per, e_one = EARLIER[who]
    print(f"  {who:6s} own generator vs global {own - glob:+.3f} ms/row; first design vs own generator {first - own:+.3f} ms/row;")
    print(f"         8 sampled rows {per_row:.3f} ms against one greedy argmax {c['greedy, one argmax for 8 rows']:.3f}: +{extra:.2f} ms = {extra / STEP8[who]:.1%} of a {STEP8[who]:.2f} ms B=8 step")
    print(f"         one host copy instead of 8: {one / per_row - 1:+.1%} here (control drifted {drift:+.1%}), {e_one / e_per - 1:+.1%} in the earlier run -> not resolved")
assert COST["ours"]["one row, top-k 40, first design (CPU multinomial)"] < COST["ours"]["one row, top-k 40, own generator"]       # ours: the first design was cheaper
assert COST["qwen3"]["one row, top-k 40, first design (CPU multinomial)"] > COST["qwen3"]["one row, top-k 40, own generator"]     # Qwen3: dearer
assert round((13.394 - 1.165) / 105.00, 3) == 0.116 and round((3.747 - 0.176) / 70.06, 3) == 0.051

print("\nALL CHECKS PASSED")
