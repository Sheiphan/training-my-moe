"""Speculative decoding (inference spec task 14, Requirement 7).

A decode step reads every weight to produce one token per request (math doc 052). Speculative decoding spends the
same weight read on **several** tokens: a cheap *drafter* guesses the next `k` tokens, the model then runs **one**
forward over `[last committed token, d_1 ... d_k]`, which gives its own distribution at every one of those `k + 1`
positions, and the engine keeps the guesses the model agrees with plus one token of the model's own.

    committed so far:  ... c            drafter guesses: d_1 d_2 d_3
    verify forward feeds   c  d_1 d_2 d_3          (k + 1 = 4 positions, one weight read)
    the model's token at   t_0 t_1 t_2 t_3         (t_i is what the model itself would put after the i-th input)
    d_1 == t_0 ?  d_2 == t_1 ?  d_3 == t_2 ?       first mismatch ends the run
    commit  t_0 .. t_m   where m = number of leading matches   -> between 1 and k + 1 tokens, never 0

`t_i` is *the model's own token* at position `i`: its argmax under greedy decoding, or a draw from its filtered
distribution under sampling. The committed tokens are always the model's, so under greedy decoding the output is the
one plain decoding gives (up to floating point, because a longer forward sums in a different order; the tests and
the benchmark count how often that matters). Under sampling this module draws `t_i` with the **same uniform number
the plain decoder would have used for that token** and commits it, which is the rejection-sampling rule for a
deterministic draft written as a coupling (math doc 059): the output has the target's distribution, and for a seeded
request it is the very same tokens as without speculation.

`rejection_step` is the general rule, for a drafter that samples its guess from a distribution `q`
(accept with probability `min(1, p/q)`, otherwise resample from the normalised positive part of `p - q`).
The drafters here propose one definite token (a point mass), where the rule collapses to the coupling above, so the
engine uses the coupling; the general rule is here because the proof (and the tiny-vocabulary distribution test the
spec asks for) is about it.

Drafters. `NgramDrafter` needs no weights: it looks for the last few committed tokens earlier in the same context
and proposes what followed them (prompt lookup). `MTPDrafter` uses the model's own multi-token-prediction head.
"""
from __future__ import annotations

import torch

from qwenmoe.infer.paged_cache import BlockPool, BlockTable, build_paged_attn_caches, chunk_inputs
from qwenmoe.infer.request import Request, SamplingParams
from qwenmoe.model.generate import apply_repetition_penalty, draw_from_cdf, filtered_probs
from qwenmoe.model.transformer import QwenMoEModel


# ---- drafters ---------------------------------------------------------------------------------------

class NgramDrafter:
    """Prompt-lookup drafting. Take the last `n` committed tokens (the longest `n <= max_n` that occurs earlier
    wins; ties go to the most recent earlier occurrence) and propose the up-to-`k` tokens that followed that
    occurrence. No weights, no state: a repeated phrase, a quoted passage or boilerplate is guessed for free; fresh
    text is not guessed at all (an empty proposal costs nothing: the row decodes normally)."""

    needs_hidden = False

    def __init__(self, max_n: int = 3, min_n: int = 1):
        if not 1 <= min_n <= max_n:
            raise ValueError(f"need 1 <= min_n <= max_n, got min_n={min_n}, max_n={max_n}")
        self.max_n, self.min_n = max_n, min_n

    def propose(self, req: Request, k: int) -> list[int]:
        toks = req.tokens
        for n in range(min(self.max_n, len(toks) - 1), self.min_n - 1, -1):
            suffix = toks[-n:]
            for i in range(len(toks) - n - 1, -1, -1):            # most recent earlier occurrence first
                if toks[i:i + n] == suffix:
                    return toks[i + n:i + n + k]
        return []

    def observe(self, rows, hidden, starts, counts) -> None:
        pass

    def release(self, req: Request) -> None:
        pass


class MTPDrafter:
    """Draft with the model's own MTP head (`qwenmoe/model/mtp.py`).

    What the head consumes (read from `QwenMoEModel._mtp_losses`): at position `i`, head 1 fuses the trunk's
    pre-final-norm hidden state of position `i` with the **embedding of token `i + 1`**, runs one attention + FFN block,
    and predicts token `i + 2`. So it is not a head on top of the logits; it needs the trunk hidden state of the last
    committed position **and the token the model has just committed after it**, which is why a drafter that is
    handed the wrong pair "works" and accepts nothing (design.md, risk 5).

    The head's attention reads the fused states of *all* earlier positions, so it has a cache of its own, one paged
    cache with its own pool (`block_size`, `num_blocks` as the engine's). After every target forward the engine calls
    `observe` with that forward's trunk hidden states; for each row the head is run over the newly *committed*
    positions (those whose next token is known) and its output at the last one is the draft for the following step.
    One head gives one draft token (`mtp_depth` heads would give a chain; the checkpoints here have depth 1).

    A position whose trunk state was computed from a rejected guess is never fed to the head. A row whose head cache
    cannot be kept in step (its first observed position is not 0, as after a prefix-cache hit) is dropped from
    drafting and says so in `n_unsynced`."""

    needs_hidden = True

    def __init__(self, model: QwenMoEModel, num_blocks: int, block_size: int):
        if not model.mtp_heads:
            raise ValueError("MTPDrafter needs a model with MTP heads (ModelConfig.mtp_depth >= 1)")
        self.model, self.head = model, model.mtp_heads[0]
        param = next(model.parameters())
        self.device = param.device
        self.pool = BlockPool(num_blocks, block_size)
        self.caches = build_paged_attn_caches([self.head.attn], self.pool, 1, param.device, param.dtype)
        self.batch = self.caches[0].batch
        self._tables: dict[int, BlockTable] = {}
        self._draft: dict[int, tuple[int, int]] = {}      # request id -> (draft token, len(tokens) it was made for)
        self._dead: set[int] = set()
        self.n_unsynced = 0

    def propose(self, req: Request, k: int) -> list[int]:
        made = self._draft.get(req.id)
        if k < 1 or made is None or made[1] != len(req.tokens):
            return []
        return [made[0]]

    @torch.no_grad()
    def observe(self, rows: list[Request], hidden: torch.Tensor, starts: list[int], counts: list[int]) -> None:
        """`hidden`: the trunk states `(len(rows), Wm, d_model)` of the forward that just ran, row `b` left-padded so its
        `counts[b]` real positions (`starts[b] ...`) are the last columns. Call after the tokens of that forward were
        committed (`row.tokens` is the committed sequence)."""
        work = []
        for b, (r, s, c) in enumerate(zip(rows, starts, counts)):
            if r.state != "running":
                self.release(r)                                    # finished or aborted this iteration
                continue
            if r.id in self._dead:
                continue
            table = self._tables.get(r.id)
            if table is None:
                table = self._tables[r.id] = BlockTable(self.pool)
            if table.length != s:                                  # a gap: the head never saw positions before `s`
                self._dead.add(r.id)
                self.n_unsynced += 1
                table.free()
                continue
            n_new = min(s + c - 1, len(r.tokens) - 2) - s + 1     # positions whose own hidden state AND next token are committed
            if n_new >= 1:
                work.append((b, r, s, c, n_new, table))
        if not work:
            return
        W, Wm, d = max(w[4] for w in work), hidden.shape[1], hidden.shape[2]
        h = torch.zeros(len(work), W, d, dtype=hidden.dtype, device=hidden.device)
        ids = torch.zeros(len(work), W, dtype=torch.long)
        for i, (b, r, s, c, n, _) in enumerate(work):
            h[i, W - n:] = hidden[b, Wm - c:Wm - c + n]
            ids[i, W - n:] = torch.tensor(r.tokens[s + 1:s + 1 + n])
        starts_w, counts_w = [w[2] for w in work], [w[4] for w in work]
        positions, _, mask = chunk_inputs(starts_w, counts_w, self.device)
        self.batch.rebind([w[5] for w in work])
        self.batch.begin_step(W, counts_w, extend=True)
        out = self.head(h, self.model.embedding(ids.to(self.device)), positions, kv_cache=self.caches[0], attn_mask=mask)
        drafts = self.model.lm_head(out[:, -1, :]).argmax(dim=-1).tolist()
        for (b, r, s, c, n, table), tok in zip(work, drafts):
            if table.length == len(r.tokens) - 1:                  # the head has seen every position that has a successor
                self._draft[r.id] = (tok, len(r.tokens))

    def release(self, req: Request) -> None:
        table = self._tables.pop(req.id, None)
        if table is not None:
            table.free()
        self._draft.pop(req.id, None)
        self._dead.discard(req.id)


# ---- acceptance: greedy and sampled with a point-mass draft -------------------------------------------

def commit_greedy(target: list[int], draft: list[int]) -> list[int]:
    """`target[i]` is the model's own token at verify position `i` (`len(draft) + 1` of them). Commit the model's
    tokens up to and including the first one that differs from the draft; if every guess matched, all
    `len(draft) + 1` (the last is the bonus token the verify forward gave for free). Never empty."""
    m = 0
    while m < len(draft) and target[m] == draft[m]:
        m += 1
    return target[:m + 1]


def commit_sampled(logits: torch.Tensor, draft: list[int], params: SamplingParams, tokens: list[int],
                   generator: torch.Generator | None) -> list[int]:
    """The tokens one request commits from one verify forward, for any sampling settings.

    `logits`: `(len(draft) + 1, vocab)` model logits at the verify positions. `tokens`: the request's committed
    tokens before this step (the repetition penalty at position `i` sees them plus `draft[:i]`, which is exactly the
    history plain decoding would have there, as long as the guesses before `i` were right; a later position is
    discarded anyway).

    Position `i` gets the filtered distribution (`filtered_probs`: temperature, top-k, top-p, min-p) and the `i`-th
    uniform number of the request's stream; the token is the inverse-CDF draw (`draw_from_cdf`). That is the token
    plain decoding draws at the same point of the same stream, so `commit_greedy` on these tokens commits what plain
    decoding would have, and a *seeded* request's generator is rewound and advanced by exactly the number of tokens
    committed: one draw per token, as without speculation. Unseeded requests use the global generator and are not
    reproducible either way."""
    k = len(draft)
    if params.repetition_penalty != 1.0:
        rows = [apply_repetition_penalty(logits[i:i + 1], torch.tensor(tokens + draft[:i], device=logits.device),
                                         params.repetition_penalty) for i in range(k + 1)]
        logits = torch.cat(rows, dim=0)
    if params.temperature <= 0:
        return commit_greedy(logits.argmax(dim=-1).tolist(), draft)
    probs = filtered_probs(logits, params.temperature, params.top_k, params.top_p, params.min_p)
    if generator is None:
        u = torch.rand(k + 1, 1)
    else:
        state = generator.get_state()
        u = torch.cat([torch.rand(1, 1, generator=generator) for _ in range(k + 1)])
    target = draw_from_cdf(probs, u.to(probs.device))[:, 0].tolist()
    committed = commit_greedy(target, draft)
    if generator is not None:
        generator.set_state(state)                                  # forget the draws for positions that were not used ...
        for _ in committed:
            torch.rand(1, 1, generator=generator)                   # ... and take exactly one per committed token
    return committed


# ---- the general rejection rule (a drafter that samples from q) ----------------------------------------

def rejection_step(p: torch.Tensor, q: torch.Tensor, d: int, u_accept: float, u_resample: float) -> tuple[int, bool]:
    """One position of speculative sampling (Leviathan et al. 2023; Chen et al. 2023). `p`: the target's
    distribution, `q`: the drafter's, both `(V,)`; `d`: the token the drafter drew from `q` (so `q[d] > 0`).

    Accept `d` with probability `min(1, p[d] / q[d])`. Otherwise draw the replacement from the residual
    `max(0, p - q)` renormalised. Returns `(token, accepted)`. The token has distribution `p` whatever `q` is
    (`rejection_output_distribution` shows it exactly; math doc 059 proves it)."""
    if q[d] <= 0:
        raise ValueError("the draft token has zero probability under q: it cannot have been drawn from it")
    accept = min(1.0, float(p[d] / q[d]))
    if u_accept < accept:
        return d, True
    residual = (p - q).clamp(min=0)
    if residual.sum() <= 0:
        return d, True                                              # p == q: acceptance was certain
    tok = draw_from_cdf(residual[None], torch.tensor([[u_resample]], dtype=residual.dtype))[0, 0].item()
    return tok, False


def rejection_output_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """The exact distribution of the token `rejection_step` returns when `d ~ q` and the two uniforms are random:
    sum over every possible draft token `d` of `q[d] * (accept * [token = d] + (1 - accept) * residual)`. No sampling."""
    out = torch.zeros_like(p)
    residual = (p - q).clamp(min=0)
    z = residual.sum()
    for d in range(p.numel()):
        if q[d] <= 0:
            continue
        accept = min(1.0, float(p[d] / q[d]))
        out[d] += q[d] * accept
        if z > 0:
            out += q[d] * (1.0 - accept) * residual / z
    return out


# ---- the numbers the engine reports --------------------------------------------------------------------

def expected_tokens_per_forward(alpha: float, k: int) -> float:
    """Expected tokens committed by one verify forward when every guess is accepted independently with
    probability `alpha` and `k` are proposed: `1 + alpha + alpha^2 + ... + alpha^k = (1 - alpha^(k+1)) / (1 - alpha)`
    (`k + 1` when `alpha == 1`). The `1` is the model's own token, which a verify forward always yields."""
    if not 0.0 <= alpha <= 1.0 or k < 0:
        raise ValueError(f"need 0 <= alpha <= 1 and k >= 0, got alpha={alpha}, k={k}")
    return float(k + 1) if alpha == 1.0 else (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def break_even_alpha(cost_ratio: float, k: int) -> float:
    """The acceptance probability at which speculation stops paying: the smallest `alpha` with
    `expected_tokens_per_forward(alpha, k) >= cost_ratio`, where `cost_ratio` is a verify forward's time over a plain
    decode step's (`c` in math doc 059). Below it the extra tokens cost more time than they return. By bisection, because `E` is
    increasing in `alpha`; 1.0 if even certain acceptance does not reach `cost_ratio`, 0.0 if no acceptance is needed."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if cost_ratio <= 1.0:
        return 0.0
    if expected_tokens_per_forward(1.0, k) < cost_ratio:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_tokens_per_forward(mid, k) < cost_ratio else (lo, mid)
    return hi
