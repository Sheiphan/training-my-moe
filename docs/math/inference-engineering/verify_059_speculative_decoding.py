"""Reproduces every number in `059-speculative-decoding.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_059_speculative_decoding.py

  HAND      the greedy rule on five positions; the expected tokens per forward as a sum and as a closed form; the proof that the
            rejection rule gives the target distribution, on two worked pairs (p, q) and on a point mass; what a verify writes
            into the cache and what rolling back frees; the roofline arithmetic of why a longer forward is nearly free until the
            device is compute-bound.
  COMPUTED  the real `commit_greedy`, `rejection_step`, `rejection_output_distribution`, `commit_sampled`, `expected_tokens_per_forward`,
            `BlockTable.truncate` and `Engine` (a stub runner with a known answer, and tiny real models) asserted against each hand
            number, including: a seeded sampled request equals itself without speculation, and the n-gram drafter's matches.
  MEASURED  2026-11-26, one LOADED laptop (MPS, torch 2.13.0, fp32): `scripts/bench_speculative.py` on our 300M checkpoint, on the
            tiny char-level checkpoint that has an MTP head, and (Part B) on Qwen3-1.7B. Embedded below as labelled inputs; every
            ratio, prediction and total is recomputed here.

Part B is Qwen3-1.7B (dense, no MTP head: only the n-gram drafter applies).
"""
from __future__ import annotations

import math
import random
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from qwenmoe.config import EngineConfig  # noqa: E402
from qwenmoe.infer.bench import FakeClock  # noqa: E402
from qwenmoe.infer.engine import Engine  # noqa: E402
from qwenmoe.infer.paged_cache import BlockPool, BlockTable  # noqa: E402
from qwenmoe.infer.request import Request, SamplingParams  # noqa: E402
from qwenmoe.infer.speculative import (NgramDrafter, commit_greedy, commit_sampled, expected_tokens_per_forward,  # noqa: E402
                                       rejection_output_distribution, rejection_step)
from qwenmoe.model.generate import draw_from_cdf  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# =========================================================================================================
hr("Part 1 -- One verify forward, committed by hand (HAND)")
# =========================================================================================================
# The model is fed [c, d1, d2, d3] (c = the last committed token): four positions in one forward. Position i's logits are the model's
# distribution for the token AFTER the i-th input, so its argmax t_i is the token the model would put there:
#    position 0 (input c)  -> t_0, compared with d1
#    position 1 (input d1) -> t_1, compared with d2   (meaningful only if d1 was right: it was fed as if it were)
#    position 2 (input d2) -> t_2, compared with d3
#    position 3 (input d3) -> t_3, the bonus: used only when all three guesses were right
draft = [4, 2, 5]
target = [4, 2, 3, 1]          # what the model itself says at the four positions
matches = [d == t for d, t in zip(draft, target)]
assert matches == [True, True, False]
m = 0
while m < len(draft) and matches[m]:
    m += 1
assert m == 2
commit = target[:m + 1]
print(f"  guesses {draft}; the model's own tokens {target}; leading matches m = {m}")
print(f"  commit target[0..m] = {commit}: two guesses accepted, then the model's own token where the third guess was wrong")
assert commit == [4, 2, 3] and commit_greedy(target, draft) == commit
# every k+1 case: between 1 and k+1 tokens, never 0
for k in range(0, 6):
    for wrong in [None] + list(range(k)):
        t = [7] * (k + 1)
        if wrong is not None:
            t[wrong] = 9
        got = commit_greedy(t, [7] * k)
        assert len(got) == (k + 1 if wrong is None else wrong + 1) and len(got) >= 1
print("  for k = 0..5 and every position of the first wrong guess: 1 <= committed <= k + 1, and exactly (position + 1) when wrong")

hr("Part 1b -- The same step through the real Engine with a stub model whose answer is known (COMPUTED)")


class Stub:
    """The model's token after a token x is (x + 1) % 16, always. `verify` answers at every position of a draft."""
    V = 16
    capture_hidden = False

    def _one(self, fed):
        row = torch.zeros(self.V)
        row[(fed + 1) % self.V] = 1.0
        return row

    def prefill(self, reqs):
        return torch.stack([self._one(r.tokens[-1]) for r in reqs])

    def decode(self, reqs):
        return torch.stack([self._one(r.tokens[-1]) for r in reqs])

    def verify(self, reqs, drafts):
        W = max(1 + len(d) for d in drafts)
        out = torch.zeros(len(reqs), W, self.V)
        for b, (r, d) in enumerate(zip(reqs, drafts)):
            fed = [r.tokens[-1]] + d
            for i, x in enumerate(fed):
                out[b, W - len(fed) + i] = self._one(x)
        return out


class Fixed:
    needs_hidden = False

    def __init__(self, guess):
        self.guess = guess

    def propose(self, req, k):
        return list(self.guess[:k]) if len(req.output_ids) == 1 else []     # only on the first decode step

    def observe(self, *a):
        pass

    def release(self, r):
        pass


def stub_engine(guess, block_size=4):
    cfg = EngineConfig(block_size=block_size, num_blocks=16, max_num_seqs=2, max_num_batched_tokens=16, prefill_chunk_tokens=16,
                       speculative="ngram", num_draft_tokens=3)
    pool = BlockPool(16, block_size)
    return Engine(Stub(), pool, cfg, 16, FakeClock(), drafter=Fixed(guess)), pool


# prompt of 6, first token 7 from the prefill, then ONE verify with guesses [8, 9, 11] (the model says 8, 9, 10, 11)
eng, pool = stub_engine([8, 9, 11])
r = eng.add_request([1, 2, 3, 4, 5, 6], SamplingParams(max_new_tokens=8))
ev = eng.step()
assert r.output_ids == [7] and r.block_table.length == 6 and pool.n_used == 2
print(f"  after the prefill: tokens {r.tokens}, cache holds {r.block_table.length} (every token but the last), blocks used {pool.n_used}")
ev = eng.step()
print(f"  one verify forward fed [7, 8, 9, 11] -> the model said [8, 9, 10, 11]; committed {r.output_ids[1:]} in ONE iteration")
assert r.output_ids == [7, 8, 9, 10], "two guesses accepted + the model's own token where the third was wrong"
assert [e.token_id for e in ev] == [8, 9, 10] and not any(e.finished for e in ev)
# L = 7 tokens before, 3 committed: the table ends at L + c - 1 = 9 slots -> ceil(9 / 4) = 3 blocks (it was extended to 7 + 3 = 10 slots, 3 blocks: none freed)
assert r.block_table.length == len(r.tokens) - 1 == 7 + 3 - 1 == 9 and pool.n_used == 3
assert (r.n_drafted, r.n_draft_accepted) == (3, 2)
st = eng.spec_stats()
print(f"  stats: drafted {st['drafted']}, accepted {st['accepted']}, acceptance rate {st['acceptance_rate']:.4f}, tokens per row-forward {st['tokens_per_row_forward']:.2f}")
assert st["decode_row_steps"] == 1 and st["acceptance_rate"] == 2 / 3 and st["tokens_per_row_forward"] == 3.0
eng.run_until_idle()
plain, _ = stub_engine([])
rp = plain.add_request([1, 2, 3, 4, 5, 6], SamplingParams(max_new_tokens=8))
plain.run_until_idle()
assert r.output_ids == rp.output_ids == [7, 8, 9, 10, 11, 12, 13, 14]
print(f"  the finished request equals the run without speculation: {r.output_ids}")

# =========================================================================================================
hr("Part 2 -- Rolling back a verify that wrote past what was kept (HAND, then the real BlockTable and Engine)")
# =========================================================================================================
bs = 4
L = 7                                    # tokens committed
held = L - 1                             # the cache holds all but the last: positions 0..5
k = 3
slots_after_extend = held + 1 + k        # the scheduler's slot for the fed token, then the draft's
blocks = lambda n: -(-n // bs)           # noqa: E731
print(f"  block size {bs}, {L} tokens committed: cache holds {held} -> {blocks(held)} blocks")
print(f"  step: +1 slot for the fed token, +{k} for the draft = {slots_after_extend} slots -> {blocks(slots_after_extend)} blocks")
c = 1                                    # rejected at once: only the model's own token is committed
keep = L + c - 1
print(f"  committed {c} token(s): keep {keep} slots -> {blocks(keep)} blocks; {blocks(slots_after_extend) - blocks(keep)} block(s) go back to the pool")
assert (blocks(held), blocks(slots_after_extend), blocks(keep)) == (2, 3, 2)
pool = BlockPool(8, bs)
t = BlockTable(pool)
t.extend(held)
assert pool.n_used == 2
t.extend(1 + k)
assert (t.length, pool.n_used) == (10, 3)
t.truncate(keep)
assert (t.length, len(t.blocks), pool.n_used) == (7, 2, 2)
print(f"  the real table: extend to {slots_after_extend} -> {len(t.blocks) + 1} blocks, truncate({keep}) -> {len(t.blocks)} blocks, pool in use {pool.n_used}")
# every possible number of committed tokens, from the same starting point
for c in range(1, k + 2):
    t2 = BlockTable(BlockPool(8, bs))
    t2.extend(slots_after_extend)
    t2.truncate(L + c - 1)
    assert t2.length == L + c - 1 and len(t2.blocks) == blocks(L + c - 1)
print(f"  committing 1..{k + 1} tokens leaves {[blocks(L + c - 1) for c in range(1, k + 2)]} blocks: the table always ends at len(tokens) - 1")

# the engine does the same: a rejection at once, across the boundary, returns the block
eng, pool = stub_engine([9, 10, 11])          # the model says 8: every guess is wrong
r = eng.add_request([1, 2, 3, 4, 5, 6], SamplingParams(max_new_tokens=8))
eng.step()
used_before = pool.n_used
eng.step()
assert r.output_ids == [7, 8] and r.block_table.length == 7 and pool.n_used == used_before == 2
print(f"  engine: guesses [9, 10, 11] against the model's 8 -> committed [8]; cache {r.block_table.length}, blocks {pool.n_used} (the third block was freed)")

# =========================================================================================================
hr("Part 3 -- Expected tokens per forward (HAND)")
# =========================================================================================================
# If every guess is accepted independently with probability alpha, the run of accepted guesses has length m with
#   P(m = j) = alpha^j (1 - alpha) for j < k,   P(m = k) = alpha^k,   and the forward commits m + 1 tokens.
alpha, k = Fraction(4, 5), 4
pm = [alpha ** j * (1 - alpha) for j in range(k)] + [alpha ** k]
assert sum(pm) == 1
E = sum(p * (j + 1) for j, p in enumerate(pm))
series = sum(alpha ** j for j in range(k + 1))
closed = (1 - alpha ** (k + 1)) / (1 - alpha)
print(f"  alpha = {alpha}, k = {k}: P(m) = {[str(p) for p in pm]}  (sum {sum(pm)})")
print(f"  E[m + 1] = {float(E):.4f}; as a series 1 + a + a^2 + a^3 + a^4 = {float(series):.4f}; closed form (1 - a^5)/(1 - a) = {float(closed):.4f}")
# by hand over the common denominator 625: 625 + 500 + 400 + 320 + 256 = 2101, so E = 2101/625
assert 625 + 500 + 400 + 320 + 256 == 2101
assert E == series == closed == Fraction(2101, 625) and abs(float(E) - 3.3616) < 1e-12
assert abs(expected_tokens_per_forward(0.8, 4) - 3.3616) < 1e-12
print("  table of E(alpha, k):          k=1    k=2    k=4    k=8")
for a in (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5), Fraction(19, 20)):
    row = [(1 - a ** (kk + 1)) / (1 - a) for kk in (1, 2, 4, 8)]
    assert all(abs(float(x) - expected_tokens_per_forward(float(a), kk)) < 1e-12 for x, kk in zip(row, (1, 2, 4, 8)))
    print(f"    alpha = {float(a):<5}          " + "  ".join(f"{float(x):5.3f}" for x in row))
print(f"  the ceiling as k grows is 1/(1 - alpha): {float(1 / (1 - alpha)):.1f} for alpha = 0.8, so a long draft stops paying: k=4 already gives {float(closed) / float(1 / (1 - alpha)) * 100:.0f}% of it")
rng = random.Random(0)
trials = 200_000
tot = 0
for _ in range(trials):
    mm = 0
    while mm < k and rng.random() < 0.8:
        mm += 1
    tot += mm + 1
print(f"  simulation of {trials:,} verify forwards with independent acceptance 0.8: {tot / trials:.4f} tokens (expect 3.3616)")
assert abs(tot / trials - 3.3616) < 0.02

# =========================================================================================================
hr("Part 4 -- Why the rejection rule keeps the target distribution (HAND, then the real functions)")
# =========================================================================================================
# The drafter draws d ~ q. Accept with probability min(1, p(d)/q(d)); otherwise draw the replacement from norm(max(0, p - q)).
# P(output = x) = q(x) min(1, p(x)/q(x))                      [d = x and accepted]
#               + P(reject) * max(0, p(x) - q(x)) / Z          [rejected, then x is drawn]
#   first term  = min(p(x), q(x))
#   P(reject)   = sum_d q(d) (1 - min(1, p(d)/q(d))) = sum_d (q(d) - min(p(d), q(d))) = 1 - sum min(p, q)
#   Z           = sum max(0, p - q) = sum (p - min(p, q)) = 1 - sum min(p, q)   -> P(reject)/Z = 1
#   so P(output = x) = min(p(x), q(x)) + max(0, p(x) - q(x)) = p(x).        QED, for every q.
p = [Fraction(1, 2), Fraction(1, 4), Fraction(3, 20), Fraction(1, 10)]
for name, q in (("close", [Fraction(2, 5), Fraction(3, 10), Fraction(1, 5), Fraction(1, 10)]),
                ("far", [Fraction(1, 20), Fraction(1, 20), Fraction(1, 10), Fraction(4, 5)])):
    mn = [min(a, b) for a, b in zip(p, q)]
    res = [max(Fraction(0), a - b) for a, b in zip(p, q)]
    z = sum(res)
    out = [a + (1 - sum(mn)) * r / z for a, r in zip(mn, res)]
    assert sum(mn) == 1 - z and out == p
    print(f"  q ({name}) = {[str(x) for x in q]}: sum min(p,q) = {sum(mn)} = P(accept); residual {[str(x) for x in res]}, Z = {z}")
    print(f"    P(output) = min + (1 - sum min) * residual / Z = {[str(x) for x in out]} = p")
    pt, qt = torch.tensor([float(x) for x in p], dtype=torch.float64), torch.tensor([float(x) for x in q], dtype=torch.float64)
    got = rejection_output_distribution(pt, qt)
    assert torch.allclose(got, pt, atol=1e-12) and abs(float(torch.minimum(pt, qt).sum()) - float(sum(mn))) < 1e-12
print("  the real rejection_output_distribution (a sum over every possible draft token, no sampling) equals p for both")
torch.manual_seed(5)
worst = 0.0
for _ in range(1000):
    a, b = torch.rand(7, dtype=torch.float64) ** 3, torch.rand(7, dtype=torch.float64) ** 2
    a, b = a / a.sum(), b / b.sum()
    worst = max(worst, float((rejection_output_distribution(a, b) - a).abs().max()))
print(f"  1000 random (p, q) pairs over 7 tokens: largest |output - p| = {worst:.2e}")
assert worst < 1e-12

print("\n  a draft that is ONE definite token (a point mass q = delta_d), which is what both drafters here propose:")
d = 2
q_pm = [Fraction(0)] * 4
q_pm[d] = Fraction(1)
acc = min(Fraction(1), p[d] / q_pm[d])
res = [max(Fraction(0), a - b) for a, b in zip(p, q_pm)]
z = sum(res)
print(f"    accept d = {d} with probability min(1, p(d)/1) = {acc}; otherwise draw from p with d removed: {[str(r / z) for r in res]}")
assert acc == p[d] and z == 1 - p[d]
# the coupling: draw t from p with the uniform u and commit t. t == d exactly when u lies in d's interval (width p(d)); otherwise t has
# the distribution of p conditioned on t != d, which is the residual. So 'sample, then compare' IS the rule, and one uniform does both jobs.
cond = [a / (1 - p[d]) if i != d else Fraction(0) for i, a in enumerate(p)]
assert cond == [r / z for r in res]
print("    'sample t from p with u, commit t, call it accepted when t == d' = the rule: P(t = d) = p(d) and, given t != d, t ~ residual")
pt = torch.tensor([float(x) for x in p], dtype=torch.float64)
gen = torch.Generator().manual_seed(11)
N = 40_000
for qname, q in (("close", [0.4, 0.3, 0.2, 0.1]), ("far", [0.05, 0.05, 0.1, 0.8]), ("point mass on id 2", [0.0, 0.0, 1.0, 0.0])):
    qt = torch.tensor(q, dtype=torch.float64)
    counts = torch.zeros(4, dtype=torch.float64)
    g = torch.Generator().manual_seed(123)
    for _ in range(N):
        dd = torch.multinomial(qt, 1, generator=g).item()
        u1, u2 = torch.rand(2, generator=g).tolist()
        counts[rejection_step(pt, qt, dd, u1, u2)[0]] += 1
    chi2 = float(((counts - pt * N) ** 2 / (pt * N)).sum())
    print(f"    q = {qname:20s}: counts {[int(c) for c in counts.tolist()]}, chi-square {chi2:6.2f}  (3 degrees of freedom; the 99.9th percentile is 16.27)")
    assert chi2 < 16.27
wrong = torch.zeros(4, dtype=torch.float64)                     # control: always accept the draft (sample q, never verify)
g = torch.Generator().manual_seed(123)
qt = torch.tensor([0.05, 0.05, 0.1, 0.8], dtype=torch.float64)
for _ in range(N):
    wrong[torch.multinomial(qt, 1, generator=g).item()] += 1
chi2w = float(((wrong - pt * N) ** 2 / (pt * N)).sum())
print(f"    control (no verification, the draft is used as is): chi-square {chi2w:,.0f}: the bound can fail")
assert chi2w > 16.27 * 10

# =========================================================================================================
hr("Part 5 -- A seeded request gets the same tokens with speculation (COMPUTED)")
# =========================================================================================================
# commit_sampled draws, for position i, the token plain decoding draws with the i-th uniform of the request's stream, commits tokens until
# the first one that differs from the guess, and leaves the generator exactly where plain decoding would: one draw per committed token.
torch.manual_seed(3)
logits = torch.randn(6, 13)
params = SamplingParams(temperature=0.9, top_k=6)
g_plain = torch.Generator().manual_seed(21)
from qwenmoe.model.generate import _sample_next  # noqa: E402

plain = [_sample_next(logits[i:i + 1], 0.9, 6, None, generator=g_plain).item() for i in range(6)]
print(f"  plain sampling, six positions, one uniform each: {plain}")
for label, guess in (("perfect guesses", plain[:5]), ("wrong at offset 2", plain[:2] + [(plain[2] + 1) % 13, 0, 0]),
                     ("wrong at once", [(plain[0] + 1) % 13] + plain[1:5])):
    g = torch.Generator().manual_seed(21)
    got = commit_sampled(logits, guess, params, [], g)
    g_ref = torch.Generator().manual_seed(21)
    for _ in got:
        torch.rand(1, 1, generator=g_ref)
    ok_prefix = got == plain[:len(got)]
    first_wrong = next((i for i, (a, b) in enumerate(zip(guess, plain)) if a != b), len(guess))
    assert ok_prefix and len(got) == first_wrong + 1 and torch.equal(g.get_state(), g_ref.get_state())
    print(f"    {label:18s}: committed {got} = plain[:{len(got)}]; generator advanced {len(got)} draw(s), as plain decoding would")
print("  (an unseeded request uses the global generator and is reproducible neither with nor without speculation)")

# =========================================================================================================
hr("Part 6 -- The prompt-lookup drafter (COMPUTED)")
# =========================================================================================================
d = NgramDrafter(max_n=3, min_n=1)


def req(tokens):
    return Request(id=0, prompt_ids=list(tokens), params=SamplingParams(), arrival_time=0.0)


tokens = [5, 6, 7, 8, 9, 5, 6]
got = d.propose(req(tokens), 4)
print(f"  context {tokens}: the last 2 tokens (5, 6) occurred at index 0, and 7, 8, 9, 5 followed -> proposal {got}")
assert got == [7, 8, 9, 5]
tokens = [1, 2, 3, 4, 3, 9, 1, 2, 3]
print(f"  context {tokens}: the 3-gram (1, 2, 3) occurred once, followed by 4; the 1-gram (3,) later, followed by 9 -> the longer match wins: {d.propose(req(tokens), 1)}")
assert d.propose(req(tokens), 1) == [4]
tokens = [10, 11, 12, 13]
assert d.propose(req(tokens), 4) == []
print(f"  context {tokens}: nothing repeats -> no draft; the row is an ordinary decode (an empty proposal costs nothing)")

# =========================================================================================================
hr("Part 6b -- What the MTP head is fed, and what it proposes (HAND indexing, COMPUTED on a tiny model with a head)")
# =========================================================================================================
# QwenMoEModel._mtp_losses, head 1: at position i it fuses  trunk_hidden[i]  with  embedding(input_ids[i + 1])  and predicts  targets[i + 1],
# the token at offset 2 from i. For a drafter that means: after the model has committed t_0 .. t_L, the head at position L - 1 takes the
# trunk state of t_{L-1} and the embedding of t_L, and proposes t_{L+1}. It is NOT given the logits, and NOT the token at its own position.
tokens_ = ["t0", "t1", "t2", "t3", "t4"]
L_ = 4
print(f"  committed {tokens_}: the head's last input pair is (hidden of {tokens_[L_ - 1]}, embedding of {tokens_[L_]}) and it proposes the token after {tokens_[L_]}")
print("  the head's attention also reads its own earlier fused states, so each position i < L - 1 needs its pair (hidden[i], embedding(t_{i+1})) cached")
from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402

torch.manual_seed(0)
mcfg = ModelConfig(vocab_size=27, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=48, n_routed_experts=4, n_shared_experts=1,
                   top_k=2, max_seq_len=32, init_std=0.6, mtp_depth=1)
model = QwenMoEModel(mcfg).eval()
eng = Engine.from_model(model, EngineConfig(block_size=4, num_blocks=32, max_num_seqs=2, max_num_batched_tokens=32, prefill_chunk_tokens=32,
                                            speculative="mtp", num_draft_tokens=1))
r = eng.add_request([3, 8, 1, 14, 9, 2], SamplingParams(max_new_tokens=8))


def reference(tokens):
    ids = torch.tensor([tokens])
    n = ids.shape[1]
    with torch.no_grad():
        _, ex = model(ids, return_hidden=True)
        out = model.mtp_heads[0](ex["trunk_hidden"][:, :n - 1], model.embedding(ids[:, 1:]), torch.arange(n - 1))
        return model.lm_head(out[:, -1]).argmax(-1).item()


print("  step  committed tokens so far                      drafter's proposal   head computed the training way over the whole sequence")
n_checked = 0
while eng.has_unfinished:
    eng.step()
    if r.state == "running":
        prop = eng.drafter.propose(r, 1)
        ref = reference(r.tokens)
        print(f"  {eng.iteration:3d}   {str(r.tokens):44s} {prop}             {[ref]}")
        assert prop == [ref]
        n_checked += 1
assert n_checked >= 6
print(f"  the incremental, cached, batched path and the whole-sequence path agree at all {n_checked} steps")
assert not eng.drafter._tables and eng.drafter.pool.n_used == 0
print("  every block of the head's cache went back to its pool when the request finished")

# =========================================================================================================
hr("Part 7 -- What a longer forward costs, by the roofline (HAND arithmetic, ESTIMATED; hardware numbers MEASURED)")
# =========================================================================================================
# A decode step for B requests reads the weights once and does B tokens of arithmetic; a verify of k+1 tokens each reads the same weights
# (more of the experts, see below) and does (k+1) B tokens of arithmetic. Roofline time = max(bytes / bandwidth, FLOPs / peak).
import dataclasses  # noqa: E402

from configs.presets import SCALE_300M  # noqa: E402
from qwenmoe.infer import budget  # noqa: E402

BW, PEAK = 213_410_960_844.0297, 6_806_674_391_834.224      # MEASURED: runs/hardware/mps_float32.json, best of 20 (copy probe; 4096^3 fp32 matmul)
hw = ROOT / "runs/hardware/mps_float32.json"
if hw.exists():
    import json
    d = json.loads(hw.read_text())
    assert d["bandwidth"]["value"] == BW and d["matmul"]["value"] == PEAK
cfg = dataclasses.replace(SCALE_300M, vocab_size=4097)           # the fineweb_300m checkpoint: SCALE_300M with its 4,097-token vocabulary
ctx, dtb = 96, 4                                                 # 48-token prompt + 48 generated, fp32
wp = budget.weight_params(cfg)
N, topk = cfg.n_routed_experts, cfg.top_k
f_tok = budget.decode_flops_per_token(cfg, ctx)
kv_seq = budget.kv_bytes(cfg, ctx, dtb)
assert budget.weight_bytes_read_per_step(cfg, dtb, float(topk)) == wp.active * dtb == (54_343_424 + 10 * 2 * 3_538_944) * dtb
print(f"  SCALE_300M: dense part {wp.dense_read:,} params, one expert {wp.per_expert:,}, {N} experts per layer, top-{topk}, {cfg.n_layers} layers")
print(f"  bytes of weights one token reads (dense + {topk} experts per layer, fp32): {(wp.dense_read + cfg.n_layers * topk * wp.per_expert) * dtb:,}")
print(f"  FLOPs per token at context {ctx}: {f_tok:,}; KV bytes per sequence: {kv_seq:,}")
print(f"  measured bandwidth {BW / 1e9:.1f} GB/s, matmul peak {PEAK / 1e12:.2f} TFLOP/s -> ridge {PEAK / BW:.1f} FLOP/byte")

# How many of a layer's N experts do n tokens touch? Assume each token picks top-k experts uniformly at random (an assumption: the real
# router is not uniform, task 17 measures it). An expert is untouched by one token with probability 1 - k/N, by n tokens (1 - k/N)^n.
def touched(n):
    return float(N * (1 - (1 - Fraction(topk, N)) ** n))


assert Fraction(N) * (1 - Fraction(3, 4) ** 5) == Fraction(781, 128) and abs(touched(5) - 6.1015625) < 1e-12
print(f"  experts touched per layer by n tokens (uniform routing): n=1: {touched(1):.2f}, n=2: {touched(2):.2f}, n=5: {touched(5):.4f}, n=16: {touched(16):.2f}")


def step_time(B, k):
    n = B * (k + 1)
    t_mem = (budget.weight_bytes_read_per_step(cfg, dtb, min(max(touched(n), topk), N)) + B * kv_seq) / BW
    t_comp = n * f_tok / PEAK
    return max(t_mem, t_comp), t_mem, t_comp


print("\n   B   k |  memory ms  compute ms | step ms | cost vs decode (c)")
c_table = {}
for B in (1, 2, 4, 8, 16, 32, 64):
    base = step_time(B, 0)[0]
    for k in (0, 2, 4):
        T, tm, tc = step_time(B, k)
        c_table[(B, k)] = T / base
        print(f"  {B:2d}  {k}  |  {tm * 1e3:9.3f}  {tc * 1e3:10.3f} | {T * 1e3:7.3f} | {T / base:5.3f}  {'(compute-bound)' if tc > tm else ''}")
assert abs(step_time(1, 0)[0] * 1e3 - 2.3545) < 1e-3 and abs(c_table[(1, 4)] - 2.156) < 1e-3 and abs(c_table[(8, 4)] - 1.090) < 1e-3
assert c_table[(64, 4)] > c_table[(32, 4)] > 1.0 and abs(c_table[(64, 4)] - 1.721) < 1e-3
assert step_time(64, 4)[2] > step_time(64, 4)[1] and step_time(32, 4)[2] < step_time(32, 4)[1]
n_star = (budget.weight_bytes_read_per_step(cfg, dtb) + 64 * kv_seq) * PEAK / BW / f_tok      # tokens at which 64 requests' step turns compute-bound
print(f"""
  Two effects. (1) For a MoE at small B a longer verify reads MORE WEIGHTS: B = 1 decodes with 2 experts per layer, but five tokens touch about 6
  of 8, so the step moves 2.2x the bytes; from B = 8 on the experts are all touched anyway and the extra tokens are almost free. (2) At large B
  the extra tokens are extra arithmetic: a step with all experts read and 64 contexts takes as long to compute as to stream at n* = {n_star:.0f} tokens,
  so B = 64 with k = 4 (320 tokens) is compute-bound and pays for every draft token, while B = 64 with k = 2 (192) is just over the line.""")
assert 180 < n_star < 195 and 192 > n_star and 64 * 3 > n_star > 64 * 2

# Break-even: speculation pays when tokens committed per forward exceeds the cost ratio, E(alpha, k) > c.
def breakeven_alpha(c, k):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_tokens_per_forward(mid, k) < c else (lo, mid)
    return hi


print("\n  break-even acceptance alpha* with E(alpha*, k) = c   (below it the draft costs more than it returns)")
for B in (1, 4, 16, 64):
    print(f"    B = {B:2d}:  " + "   ".join(f"k={k}: c={c_table[(B, k)]:.3f} alpha*={breakeven_alpha(c_table[(B, k)], k):.3f}" for k in (2, 4)))
a = breakeven_alpha(c_table[(1, 4)], 4)
assert abs(expected_tokens_per_forward(a, 4) - c_table[(1, 4)]) < 1e-9 and 0.5 < a < 0.6

# =========================================================================================================
hr("Part 8 -- Measured (MEASURED inputs embedded; every ratio recomputed here)")
# =========================================================================================================
# `scripts/bench_speculative.py`, 2026-11-26, one LOADED laptop (load average about 5; MPS, torch 2.13.0, fp32). Inputs, copied from
# runs/infer_bench/speculative/*.json (git-ignored): per point the tokens per second of each repetition with speculation off and on, the engine's
# counters (guesses made and accepted, tokens committed, decode row-steps, rows that had a draft), the iterations of each run and the
# seconds its decode iterations took. 48-token prompts, 48 new tokens, B requests added together, the same prompt pool for every B.
import statistics  # noqa: E402

OURS = {
    "ngramcover": {'fresh': (45, 200, 0.885), 'quote': (200, 200, 4)},
    "verifycost": {  # B: (decode ms, [verify/decode for k = 1..])
        1: (26.409625017549843, [1.1129039129312288, 1.1940343703772287, 1.213011012801166, 1.2606798837724837]),
        2: (28.969959006644785, [1.2120055124119262, 1.2696988967488787, 1.3033458214694453, 1.3425358312059512]),
        4: (34.274499979801476, [1.143359728731598, 1.1763616689167673, 1.413357599055863, 1.4538505312384602]),
        8: (37.32283299905248, [1.146709790694722, 1.1836599056272943, 1.2267568756208331, 1.2184018289910488]),
        16: (40.13212499557994, [1.1758171788522749, 1.1012696441224037, 1.10502912544143, 1.1287569994115325]),
    },
    "points": [  # drafter, workload, mode, B, off tok/s per rep, on tok/s per rep, drafted, accepted, committed, decode row-steps, rows with a draft, iterations off, iterations on, decode s off (median), decode s on (median), runs identical to plain
        ('ngram', 'fresh', 'greedy', 1, [31.345, 35.956, 35.6], [32.363, 39.966, 38.483], 71, 17, 47, 30, 18, 49, 32, 1.28285, 1.17524, '3/3'),
        ('ngram', 'fresh', 'greedy', 2, [50.809, 53.31, 64.272], [50.674, 56.748, 46.285], 126, 32, 94, 62, 33, 49, 34, 1.71237, 1.82516, '3/3'),
        ('ngram', 'fresh', 'greedy', 4, [91.3, 72.651, 93.227], [86.0, 95.144, 91.347], 239, 75, 188, 113, 62, 49, 34, 1.97675, 2.01524, '3/3'),
        ('ngram', 'fresh', 'greedy', 8, [131.548, 160.869, 163.656], [152.072, 195.589, 195.23], 442, 154, 376, 222, 116, 49, 34, 2.29178, 1.87266, '3/3'),
        ('ngram', 'fresh', 'greedy', 16, [270.903, 302.262, 281.357], [242.832, 330.839, 332.825], 898, 330, 752, 422, 237, 49, 37, 2.4168, 2.19393, '3/3'),
        ('ngram', 'fresh', 'sampled', 1, [33.728, 34.328, 33.934], [28.676, 29.492, 28.94], 67, 2, 47, 45, 17, 49, 47, 1.34814, 1.57328, '3/3'),
        ('ngram', 'fresh', 'sampled', 2, [61.136, 61.375, 61.159], [39.999, 41.381, 41.484], 161, 5, 94, 89, 43, 49, 47, 1.49781, 2.24767, '3/3'),
        ('ngram', 'fresh', 'sampled', 4, [99.013, 95.219, 98.813], [65.384, 64.352, 66.214], 272, 9, 188, 179, 73, 49, 48, 1.8642, 2.8541, '3/3'),
        ('ngram', 'fresh', 'sampled', 8, [154.834, 153.663, 158.787], [119.331, 129.768, 128.397], 473, 14, 376, 362, 126, 49, 49, 2.3847, 2.8959, '3/3'),
        ('ngram', 'fresh', 'sampled', 16, [281.614, 273.685, 258.745], [194.16, 227.614, 204.98], 939, 40, 752, 712, 254, 49, 49, 2.67448, 3.61499, '3/3'),
        ('ngram', 'quote', 'greedy', 1, [33.917, 30.421, 33.741], [34.141, 39.327, 41.435], 55, 19, 47, 28, 15, 49, 30, 1.35513, 1.13025, '3/3'),
        ('ngram', 'quote', 'greedy', 2, [49.505, 57.841, 61.972], [44.05, 63.452, 66.294], 110, 38, 94, 56, 29, 49, 30, 1.52299, 1.44094, '3/3'),
        ('ngram', 'quote', 'greedy', 4, [91.422, 98.12, 96.33], [95.007, 100.146, 94.868], 221, 69, 188, 119, 59, 49, 36, 1.8855, 1.93899, '3/3'),
        ('ngram', 'quote', 'greedy', 8, [146.698, 133.825, 138.246], [153.471, 177.716, 172.71], 406, 154, 376, 222, 109, 49, 38, 2.68594, 2.12636, '3/3'),
        ('ngram', 'quote', 'greedy', 16, [209.63, 268.847, 279.112], [177.437, 314.537, 269.014], 830, 312, 752, 440, 227, 49, 38, 2.69557, 2.69094, '3/3'),
        ('ngram', 'quote', 'sampled', 1, [28.706, 34.003, 33.958], [32.06, 25.155, 32.433], 28, 3, 47, 44, 7, 49, 46, 1.34805, 1.40553, '3/3'),
        ('ngram', 'quote', 'sampled', 2, [57.356, 60.635, 55.099], [45.522, 47.931, 44.181], 78, 7, 94, 87, 21, 49, 46, 1.59133, 2.03585, '3/3'),
        ('ngram', 'quote', 'sampled', 4, [89.526, 89.231, 87.349], [71.108, 64.997, 68.004], 164, 7, 188, 181, 43, 49, 49, 2.07748, 2.74793, '3/3'),
        ('ngram', 'quote', 'sampled', 8, [159.293, 163.159, 155.354], [132.29, 131.887, 133.321], 287, 12, 376, 364, 76, 49, 49, 2.30322, 2.80473, '3/3'),
        ('ngram', 'quote', 'sampled', 16, [292.73, 288.797, 292.041], [221.767, 226.001, 233.51], 664, 23, 752, 729, 177, 49, 49, 2.50808, 3.20784, '3/3'),
    ],
}

MTP_D1 = {
    "head": dict(positions=16128, head_acc=0.3787202380952381, trunk_acc=0.33934771825396826, trunk_acc_next=0.3401537698412698, agree=0.7393973214285714),
    "ngramcover": {'fresh': (159, 200, 3.01), 'quote': (200, 200, 4)},
    "verifycost": {  # B: (decode ms, [verify/decode for k = 1..])
        1: (5.252958013443276, [1.0760049864850605, 1.067922112784555, 1.1196230735172679, 1.0737521558157406]),
        4: (5.273541988572106, [1.0897008178196785, 1.124576233859444, 1.0819183769967982, 1.101236516351275]),
        16: (7.676375011214986, [1.0117405660396495, 0.8683514024246378, 0.8267301923162309, 0.9580042650952357]),
    },
    "points": [  # drafter, workload, mode, B, off tok/s per rep, on tok/s per rep, drafted, accepted, committed, decode row-steps, rows with a draft, iterations off, iterations on, decode s off (median), decode s on (median), runs identical to plain
        ('mtp', 'fresh', 'greedy', 1, [191.715, 192.717, 183.625], [258.126, 269.493, 252.666], 23, 23, 47, 24, 23, 49, 26, 0.24425, 0.17633, '3/3'),
        ('mtp', 'fresh', 'greedy', 4, [340.401, 699.588, 515.709], [670.533, 916.085, 961.939], 92, 92, 188, 96, 92, 49, 26, 0.31713, 0.20183, '3/3'),
        ('mtp', 'fresh', 'greedy', 16, [944.788, 1924.938, 2388.221], [1491.919, 3169.606, 3490.251], 371, 368, 752, 384, 371, 49, 26, 0.38624, 0.22435, '3/3'),
        ('mtp', 'fresh', 'sampled', 1, [169.295, 166.534, 173.731], [154.422, 162.787, 157.831], 36, 10, 47, 37, 36, 49, 39, 0.27751, 0.29524, '3/3'),
        ('mtp', 'fresh', 'sampled', 4, [565.224, 579.945, 575.418], [357.085, 452.598, 515.71], 142, 43, 188, 145, 142, 49, 39, 0.32075, 0.39259, '3/3'),
        ('mtp', 'fresh', 'sampled', 16, [1361.09, 1568.725, 1681.583], [789.424, 1213.607, 1318.505], 545, 195, 752, 557, 545, 49, 40, 0.47143, 0.61288, '3/3'),
        ('mtp', 'quote', 'greedy', 1, [194.683, 203.98, 204.229], [280.876, 275.286, 277.131], 24, 23, 47, 24, 24, 49, 26, 0.22948, 0.16576, '3/3'),
        ('mtp', 'quote', 'greedy', 4, [430.343, 724.067, 741.633], [747.22, 971.215, 896.855], 93, 92, 188, 96, 93, 49, 26, 0.25354, 0.20396, '3/3'),
        ('mtp', 'quote', 'greedy', 16, [1463.572, 2635.348, 2732.315], [1951.355, 3147.402, 2937.704], 376, 364, 752, 388, 376, 49, 28, 0.27933, 0.2479, '3/3'),
        ('mtp', 'quote', 'sampled', 1, [187.157, 181.989, 186.064], [186.993, 184.518, 187.837], 32, 14, 47, 33, 32, 49, 35, 0.252, 0.24835, '3/3'),
        ('mtp', 'quote', 'sampled', 4, [574.509, 577.345, 578.661], [416.938, 508.525, 487.574], 135, 50, 188, 138, 135, 49, 38, 0.31958, 0.3773, '3/3'),
        ('mtp', 'quote', 'sampled', 16, [1576.931, 1288.155, 1059.114], [971.769, 1259.189, 1086.795], 551, 190, 752, 562, 551, 49, 39, 0.56039, 0.67672, '3/3'),
        ('ngram', 'fresh', 'greedy', 1, [195.82, 172.884, 189.734], [558.191, 560.379, 557.293], 50, 33, 47, 14, 13, 49, 16, 0.24734, 0.07955, '3/3'),
        ('ngram', 'fresh', 'greedy', 4, [710.067, 710.932, 713.055], [642.883, 1446.954, 1430.08], 192, 136, 188, 52, 49, 49, 17, 0.25826, 0.12793, '3/3'),
        ('ngram', 'fresh', 'greedy', 16, [2693.423, 2714.607, 2733.065], [1653.276, 4745.828, 4801.918], 726, 552, 752, 200, 188, 49, 17, 0.27006, 0.14873, '3/3'),
        ('ngram', 'fresh', 'sampled', 1, [175.432, 174.319, 178.031], [173.173, 170.313, 163.816], 130, 8, 47, 39, 36, 49, 41, 0.26182, 0.27539, '3/3'),
        ('ngram', 'fresh', 'sampled', 4, [532.922, 543.62, 557.708], [236.766, 433.633, 421.052], 515, 27, 188, 161, 139, 49, 45, 0.33782, 0.44372, '3/3'),
        ('ngram', 'fresh', 'sampled', 16, [1466.395, 1463.087, 1556.714], [443.269, 990.976, 954.805], 2068, 104, 752, 648, 557, 49, 48, 0.50554, 0.78686, '3/3'),
        ('ngram', 'quote', 'greedy', 1, [186.4, 187.043, 181.099], [449.627, 454.344, 444.822], 51, 32, 47, 15, 13, 49, 17, 0.24677, 0.10079, '3/3'),
        ('ngram', 'quote', 'greedy', 4, [714.669, 720.347, 663.598], [981.998, 1220.614, 1400.948], 192, 132, 188, 56, 50, 49, 17, 0.25589, 0.15069, '3/3'),
        ('ngram', 'quote', 'greedy', 16, [2543.172, 2621.952, 2464.245], [1651.714, 4127.036, 4183.304], 728, 540, 752, 212, 191, 49, 18, 0.28739, 0.17408, '3/3'),
        ('ngram', 'quote', 'sampled', 1, [176.065, 177.424, 179.061], [159.892, 153.582, 147.989], 109, 4, 47, 43, 30, 49, 45, 0.2595, 0.30579, '3/3'),
        ('ngram', 'quote', 'sampled', 4, [569.789, 553.151, 578.014], [334.251, 420.053, 421.867], 416, 22, 188, 166, 116, 49, 45, 0.32343, 0.44307, '3/3'),
        ('ngram', 'quote', 'sampled', 16, [1502.341, 1485.405, 1573.398], [556.079, 982.333, 907.695], 1791, 99, 752, 653, 485, 49, 49, 0.49406, 0.82888, '3/3'),
    ],
}

QWEN3 = {
    "ngramcover": {'fresh': (51, 200, 1), 'quote': (200, 200, 4)},
    "verifycost": {  # B: (decode ms, [verify/decode for k = 1..])
        1: (44.49358399142511, [1.0353992838529162, 1.0852276365961961, 1.1055676477241623, 1.237802061889023]),
        4: (48.49304098752327, [1.3511912980915644, 1.4367465431770492, 1.3542389724439965, 1.448603914295582]),
        8: (64.60350000998005, [1.045105265414991, 1.1326114995029115, 1.157362480190071, 1.2538678244418962]),
        16: (66.13195899990387, [1.1590714712082422, 1.3193022452749945, 1.3349515019408889, 1.665519117657817]),
    },
    "points": [  # drafter, workload, mode, B, off tok/s per rep, on tok/s per rep, drafted, accepted, committed, decode row-steps, rows with a draft, iterations off, iterations on, decode s off (median), decode s on (median), runs identical to plain
        ('ngram', 'fresh', 'greedy', 1, [21.589, 21.433, 21.901], [25.129, 25.336, 24.635], 43, 9, 47, 38, 12, 49, 40, 2.14184, 1.82653, '3/3'),
        ('ngram', 'fresh', 'greedy', 4, [70.943, 75.205, 76.225], [49.916, 57.816, 59.647], 209, 53, 188, 135, 57, 49, 49, 2.38405, 3.15278, '3/3'),
        ('ngram', 'fresh', 'greedy', 8, [108.956, 111.831, 113.007], [93.511, 93.284, 98.338], 515, 86, 376, 290, 136, 49, 49, 3.13977, 3.63619, '3/3'),
        ('ngram', 'fresh', 'greedy', 16, [190.775, 204.214, 204.705], [129.291, 133.585, 136.85], 1116, 140, 752, 612, 295, 49, 49, 3.20002, 5.06315, '3/3'),
        ('ngram', 'fresh', 'sampled', 1, [21.493, 21.256, 20.536], [23.231, 21.905, 22.363], 50, 6, 47, 41, 13, 49, 43, 2.16063, 2.01372, '3/3'),
        ('ngram', 'fresh', 'sampled', 4, [65.889, 68.451, 68.372], [54.98, 56.294, 50.321], 260, 42, 188, 146, 68, 49, 46, 2.55992, 3.23689, '3/3'),
        ('ngram', 'fresh', 'sampled', 8, [95.924, 98.791, 100.084], [79.263, 84.068, 82.215], 526, 61, 376, 315, 140, 49, 48, 3.55737, 4.33323, '3/3'),
        ('ngram', 'fresh', 'sampled', 16, [153.0, 161.122, 166.619], [106.778, 115.67, 105.066], 1123, 112, 752, 640, 298, 49, 48, 4.072, 6.40229, '3/3'),
        ('ngram', 'quote', 'greedy', 1, [19.299, 18.977, 20.664], [64.167, 59.718, 61.899], 37, 37, 47, 10, 10, 49, 12, 2.40423, 0.57586, '3/3'),
        ('ngram', 'quote', 'greedy', 4, [46.656, 73.406, 77.959], [71.92, 78.856, 74.689], 174, 104, 188, 84, 46, 49, 39, 2.33816, 2.24997, '3/3'),
        ('ngram', 'quote', 'greedy', 8, [93.701, 105.167, 112.181], [120.713, 123.833, 105.844], 367, 226, 376, 150, 97, 49, 39, 3.14024, 2.7651, '3/3'),
        ('ngram', 'quote', 'greedy', 16, [178.309, 194.981, 195.049], [181.772, 191.017, 200.72], 662, 452, 752, 300, 176, 49, 39, 3.46563, 3.5233, '3/3'),
        ('ngram', 'quote', 'sampled', 1, [21.157, 21.106, 21.121], [72.517, 74.249, 73.274], 37, 37, 47, 10, 10, 49, 12, 2.19111, 0.57336, '3/3'),
        ('ngram', 'quote', 'sampled', 4, [65.698, 64.233, 70.922], [72.766, 71.749, 70.211], 170, 115, 188, 73, 44, 49, 44, 2.61356, 2.46748, '3/3'),
        ('ngram', 'quote', 'sampled', 8, [100.485, 99.267, 97.153], [94.555, 99.452, 102.639], 402, 190, 376, 186, 105, 49, 44, 3.55004, 3.40146, '3/3'),
        ('ngram', 'quote', 'sampled', 16, [154.546, 148.782, 151.252], [129.788, 130.479, 126.329], 795, 361, 752, 391, 209, 49, 44, 4.41366, 5.24545, '3/3'),
    ],
}

BLOCKS = [OURS, MTP_D1, QWEN3]


def med(xs):
    return statistics.median(xs)


def analyse(block):
    """One row per measured point, everything recomputed from the embedded counters."""
    rows = []
    for (drafter, workload, mode, B, off, on, drafted, accepted, committed, steps, with_draft, it_off, it_on, ds_off, ds_on, ident) in block["points"]:
        d_off, d_on = it_off - 2, it_on - 2          # decode iterations: the first iteration is the prefill, the last only retires
        r = dict(drafter=drafter, workload=workload, mode=mode, B=B, ident=ident,
                 speedup=med(on) / med(off), lo=min(b / a for a, b in zip(off, on)), hi=max(b / a for a, b in zip(off, on)),
                 accept=accepted / drafted if drafted else float("nan"), tpf=committed / steps, drafted_rows=with_draft / steps,
                 iter_ratio=d_off / d_on, c_eng=(ds_on / d_on) / (ds_off / d_off), decode_speedup=ds_off / ds_on, d_on=d_on, steps=steps, committed=committed)
        # the decode phase's speedup is (iterations saved) / (cost of an iteration): an identity, which checks the bookkeeping
        assert abs(r["decode_speedup"] - r["iter_ratio"] / r["c_eng"]) < 1e-9
        # one request: every row-step is an iteration. With a batch the run lasts as long as its SLOWEST row, so iterations saved <= tokens per row-forward
        assert B != 1 or d_on == steps
        assert r["iter_ratio"] <= r["tpf"] + 0.02, (r["iter_ratio"], r["tpf"])
        assert ident == f"{len(on)}/{len(on)}", "every repetition must have produced the same tokens as plain decoding"
        rows.append(r)
    return rows


def show(name, block, filt=lambda r: True, cols=("workload", "B")):
    rows = [r for r in analyse(block) if filt(r)]
    print(f"  {name}: " + ("drafter workload mode  B |  speedup (reps min-max) | guesses accepted | tokens/row-forward | rows with a draft | iterations saved | cost/iteration"))
    for r in rows:
        print(f"    {r['drafter']:5s} {r['workload']:5s} {r['mode']:7s} {r['B']:2d} |  x{r['speedup']:.2f} ({r['lo']:.2f}-{r['hi']:.2f})        |      {r['accept']:.3f}       |       {r['tpf']:.3f}        |       {r['drafted_rows']:.2f}        |      x{r['iter_ratio']:.2f}       |    {r['c_eng']:.2f}")
    return rows


print("\n  (a) The cost of a longer forward, measured: PagedRunner.verify over 1 + k tokens against .decode, median of 15 timed calls (ms; ratio)")
for name, block in (("our 300M", OURS), ("tiny char-level model with an MTP head", MTP_D1), ("Qwen3-1.7B", QWEN3)):
    print(f"      {name}: " + "; ".join(f"B={B}: decode {ms:.2f} ms, k=1..4 x" + "/".join(f"{x:.2f}" for x in rs) for B, (ms, rs) in block["verifycost"].items()))
allr = [x for block in (OURS, MTP_D1, QWEN3) for (_, rs) in block["verifycost"].values() for x in rs]
print(f"      across the three models, every B and k: the verify takes {min(allr):.2f}-{max(allr):.2f}x a decode step (the roofline of Part 7 says 1.0-2.2x for the MoE): a step that is host-bound is nearly flat in tokens")

print("\n  (b) Our 300M MoE, n-gram drafter, greedy: the output equals plain decoding in every repetition of every point, and what it buys")
g = show("greedy", OURS, lambda r: r["mode"] == "greedy")
print(f"      speedup range {min(r['speedup'] for r in g):.2f}-{max(r['speedup'] for r in g):.2f}; the spread between repetitions of one point reaches {max(r['hi'] - r['lo'] for r in g):.2f}: differences below that are not claims")
print(f"      acceptance {min(r['accept'] for r in g):.2f}-{max(r['accept'] for r in g):.2f} of guesses; {min(r['tpf'] for r in g):.2f}-{max(r['tpf'] for r in g):.2f} tokens per row-forward")
print("\n  (c) Same model, sampled (temperature 0.8, top-k 40, seeded; the tokens are still identical to plain decoding)")
sm = show("sampled", OURS, lambda r: r["mode"] == "sampled")
assert all(r["speedup"] < 1.0 for r in sm), "the claim 'every sampled point loses' is checked against the data"
print(f"      every sampled point is slower with speculation: x{min(r['speedup'] for r in sm):.2f}-x{max(r['speedup'] for r in sm):.2f}; acceptance {min(r['accept'] for r in sm):.2f}-{max(r['accept'] for r in sm):.2f}")
print("\n  (d) The tiny char-level model that has an MTP head (2 layers, d_model 64, 4 experts, top-2, one MTP head; 600 steps on tiny Shakespeare; vocabulary of 65 characters)")
h = MTP_D1["head"]
print(f"      the head, on the last tenth of the text with the true prefix ({h['positions']:,} positions): top-1 accuracy at offset 2 {h['head_acc']:.3f}; the trunk at offset 1 {h['trunk_acc']:.3f};")
print(f"      head's guess equals the trunk's own next argmax in {h['agree'] * 100:.1f}% of positions (the ceiling on greedy acceptance for a one-token draft, teacher-forced)")
mt = show("mtp", MTP_D1)


print("\n  (e) Repetitions: speculation and plain decoding alternate, 3 times per point. Is the first repetition different?")
n_pts = first_worst = 0
for block in BLOCKS:
    for (_, _, _, _, off, on, *_rest) in block["points"]:
        sp = [b / a for a, b in zip(off, on)]
        n_pts += 1
        first_worst += sp.index(min(sp)) == 0
print(f"      the first repetition has the lowest speedup in {first_worst} of {n_pts} points; if the three were exchangeable it would be about {n_pts / 3:.0f}")
assert first_worst > 1.5 * n_pts / 3
print("      (a new tensor shape costs the device a one-off setup, and the speculative path meets more shapes: a longer row and a wider verify. The cause is not isolated here;")
print("       the reported speedups are medians of three, so they are the warm ones.)")

# The engine's own timers (Engine.spec_seconds), median over the three speculative repetitions, milliseconds per speculative decode iteration
# at B = key: (drafter search, forward + host copy, commit, drafter update), fresh workload. Copied from the benchmark JSON.
BREAKDOWN = {
    "our 300M, n-gram, sampled": {1: (0.01, 34.15, 0.77, 0.0), 2: (0.02, 48.04, 1.86, 0.01), 4: (0.04, 58.28, 3.70, 0.01), 8: (0.07, 55.57, 6.02, 0.01), 16: (0.13, 66.06, 9.72, 0.02)},
    "tiny, MTP, greedy": {1: (0.0, 5.63, 0.01, 1.69), 4: (0.01, 6.42, 0.01, 1.85), 16: (0.02, 7.17, 0.03, 2.10)},
    "Qwen3-1.7B, n-gram, greedy": {1: (0.01, 48.03, 0.0, 0.0), 4: (0.03, 66.98, 0.02, 0.01), 8: (0.06, 77.24, 0.02, 0.01), 16: (0.12, 107.51, 0.04, 0.02)},
    "Qwen3-1.7B, n-gram, sampled": {1: (0.01, 34.77, 14.37, 0.01), 4: (0.03, 18.48, 55.12, 0.01), 8: (0.06, 15.66, 77.63, 0.01), 16: (0.12, 15.51, 121.62, 0.02)},
    "tiny, n-gram, greedy": {1: (0.01, 5.65, 0.01, 0.0), 4: (0.01, 8.48, 0.02, 0.0), 16: (0.03, 9.81, 0.03, 0.01)},
}
print("\n  (f) Where the engine's time goes in a speculative iteration (the engine's own timers, ms per iteration; fresh workload)")
for name, rows_ in BREAKDOWN.items():
    for B, (prop, fwd, com, obs) in rows_.items():
        tot = prop + fwd + com + obs
        print(f"      {name:26s} B={B:2d}: search {prop:5.2f}  forward {fwd:6.2f}  commit {com:5.2f}  drafter update {obs:5.2f}   | commit {com / tot * 100:4.1f}%  drafter update {obs / tot * 100:4.1f}% of {tot:.2f} ms")
mtp_share = [obs / (prop + fwd + com + obs) for (prop, fwd, com, obs) in BREAKDOWN["tiny, MTP, greedy"].values()]
assert all(0.22 <= x <= 0.235 for x in mtp_share), mtp_share
per_row = [com / B for B, (_, _, com, _) in BREAKDOWN["our 300M, n-gram, sampled"].items()]
assert all(0.55 <= x <= 0.95 for x in per_row), per_row                   # 0.6 to 0.9 ms of commit work per row
assert max(p + c for (p, _, c, _) in BREAKDOWN["tiny, n-gram, greedy"].values()) < 0.1     # the n-gram drafter's own host work is negligible
print(f"      commit work per row, our 300M sampled: " + ", ".join(f"{x:.2f}" for x in per_row) + " ms; the MTP head's update is " + "-".join(f"{x * 100:.0f}" for x in (min(mtp_share), max(mtp_share))) + "% of its iteration")

# In sampled mode nothing copies the logits to the host until the commit, so the device's wait lands in "commit", not "forward" (for Qwen3 the forward
# column shrinks from 107.5 to 15.5 ms at B = 16 while commit grows to 121.6). The honest comparison is the sum.
q_g, q_s = BREAKDOWN["Qwen3-1.7B, n-gram, greedy"], BREAKDOWN["Qwen3-1.7B, n-gram, sampled"]
extra = {B: (q_s[B][1] + q_s[B][2]) - (q_g[B][1] + q_g[B][2]) for B in q_g}
print("      Qwen3, forward + commit, sampled minus greedy (ms per iteration; the two runs draft differently, so this is the size of the sampling work, roughly): "
      + ", ".join(f"B={B}: {x:+.1f}" for B, x in extra.items()))
assert extra[16] > 25 and extra[1] < 3


print("\n  (g) Part B: Qwen3-1.7B (dense, no MTP head), n-gram drafter, 152k-token vocabulary; same prompts, same protocol")
qv = QWEN3["verifycost"]
print("      isolated verify / decode at k=4: " + ", ".join(f"B={B}: x{rs[3]:.2f}" for B, (_, rs) in qv.items()) + "  (k=1: " + ", ".join(f"x{rs[0]:.2f}" for _, rs in qv.values()) + ")")
qg = show("greedy", QWEN3, lambda r: r["mode"] == "greedy")
qs = show("sampled", QWEN3, lambda r: r["mode"] == "sampled")
fresh_big = [r for r in qg + qs if r["workload"] == "fresh" and r["B"] >= 4]
assert all(r["speedup"] < 1.0 for r in fresh_big)
print(f"      fresh text at B >= 4: every point is slower with speculation (x{min(r['speedup'] for r in fresh_big):.2f}-x{max(r['speedup'] for r in fresh_big):.2f}), greedy or sampled")
b1 = [r for r in qg + qs if r["workload"] == "quote" and r["B"] == 1]
assert all(r["accept"] == 1.0 and abs(r["tpf"] - 4.7) < 1e-9 and r["speedup"] > 3.0 for r in b1)
print("      one request on the quote workload: every guess accepted, 4.7 tokens per forward (47 tokens in 10 row-steps), speedup x" + "/x".join(f"{r['speedup']:.2f}" for r in b1) + " (greedy / sampled): ONE prompt, not a rate")
q_big = [r for r in qg if r["workload"] == "quote" and r["B"] >= 4]
print("      the same workload at B = 4, 8, 16 (acceptance " + ", ".join(f"{r['accept']:.2f}" for r in q_big) + ", tokens per forward " + ", ".join(f"{r['tpf']:.2f}" for r in q_big) + "): speedup " + ", ".join(f"x{r['speedup']:.2f}" for r in q_big))
assert all(0.95 <= r["speedup"] <= 1.2 for r in q_big)

print("\nAll assertions passed -- every number in 059-speculative-decoding.md is real.")
