"""Static batched generation: several prompts of different lengths in one forward pass
(inference spec task 8, Requirement 2).

`generate()` runs one sequence. Every decode step it reads all the weights to make one
token, which journal 047 showed is the expensive part. Decoding several sequences together
reads the weights once for all of them. This is the simplest way to do that, and the first
real consumer of the per-row positions and padding masks of tasks 6 and 7.

How a batch is laid out (math doc 052). The prompts are **left-padded** to the longest one,
so every row's last real token is in the same column and one slice of the logits is every
row's next token. Each row gets positions `column - pad` and a mask that hides its padding,
and a `token_mask` keeps the padding out of the MoE routing. Decoding then feeds one new
token per row per step through the KV cache. A row that has produced all it may (its own
`max_new_tokens`, the model's `max_seq_len`, or a stop token) stops contributing: its slot
in later steps is padding, masked out of attention and routing, but it still occupies the
batch. That wasted slot is what "static" batching costs, and `BatchStats` counts it.

Under greedy decoding each row's output is identical to `generate()` on that prompt alone;
that is the oracle for every decode path in this package (the tests check it). Under
sampling a row's tokens depend on the random numbers drawn for the whole batch, so a
sampled batch is *valid* but not equal to the sampled solo runs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from qwenmoe.infer.paged_cache import BlockPool, build_paged_kv_cache
from qwenmoe.model.attention import build_padding_mask
from qwenmoe.model.generate import _sample_next, apply_repetition_penalty
from qwenmoe.model.kv_cache import build_kv_cache
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.tokenizer.base import Tokenizer


@dataclass
class BatchStats:
    """What a batch did, in slots. A *slot* is one token position pushed through the
    model. `slots_real` counts the ones that carried a real token's work."""

    batch_size: int = 0
    prefill_width: int = 0
    forward_calls: int = 0
    slots_computed: int = 0
    slots_real: int = 0
    generated: list[int] = field(default_factory=list)

    @property
    def slots_wasted(self) -> int:
        return self.slots_computed - self.slots_real

    @property
    def waste_fraction(self) -> float:
        return self.slots_wasted / self.slots_computed if self.slots_computed else 0.0


@torch.no_grad()
def generate_batch(
    model: QwenMoEModel,
    tokenizer: Tokenizer,
    prompts: Sequence[str],
    max_new_tokens: int | Sequence[int] = 200,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    repetition_penalty: float = 1.0,
    device: str = "cpu",
    use_kv_cache: bool = True,
    eos_id: int | None = None,
    return_stats: bool = False,
    kv_pool: BlockPool | None = None,
):
    """One completion per prompt, as `generate()` would return for it alone (greedy).

    `max_new_tokens`: one int for every row, or one per row. A row also stops at the
    model's `max_seq_len`, exactly as `generate()` does, and at `eos_id` if given (the
    stop token is included in the output; `generate()` has no stop token, so for parity
    leave it `None`). `temperature <= 0` is greedy. `repetition_penalty` is applied per
    row, to that row's own tokens. A prompt already at `max_seq_len` produces no tokens
    and is returned as it came.

    `use_kv_cache=False` re-encodes the whole padded matrix every step (the cost the
    cache removes); both paths give the same tokens.

    `kv_pool` (inference spec task 9): keep the KV cache in blocks drawn from this
    `BlockPool` instead of one growing tensor per layer. Same tokens (the tests check it); the
    padding is not stored, and every block is returned to the pool before this function returns,
    also when it raises. `OutOfBlocks` is raised if the pool cannot hold the batch. Needs the
    cached path. Default `None`: the contiguous cache, unchanged.
    """
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if min_p is not None and not (0.0 < min_p <= 1.0):
        raise ValueError(f"min_p must be in (0, 1], got {min_p}")
    if repetition_penalty <= 0:
        raise ValueError(f"repetition_penalty must be > 0, got {repetition_penalty}")
    n = len(prompts)
    if n == 0:
        raise ValueError("prompts must not be empty")
    limits = [max_new_tokens] * n if isinstance(max_new_tokens, int) else list(max_new_tokens)
    if kv_pool is not None and not use_kv_cache:
        raise ValueError("kv_pool needs use_kv_cache=True")
    if len(limits) != n:
        raise ValueError(f"max_new_tokens has {len(limits)} entries for {n} prompts")
    if any(m < 0 for m in limits):
        raise ValueError("max_new_tokens must be >= 0")

    prompt_ids = [tokenizer.encode(p) for p in prompts]
    if any(len(ids) == 0 for ids in prompt_ids):
        raise ValueError("every prompt must encode to at least one token")

    model = model.to(device)
    model.eval()
    max_seq_len = model.config.max_seq_len
    # How many tokens each row may produce: its own limit, and what is left of the context
    # (`generate()` stops as soon as the sequence reaches max_seq_len).
    budget = [min(limits[i], max(0, max_seq_len - len(prompt_ids[i]))) for i in range(n)]
    rows = [i for i in range(n) if budget[i] > 0]
    stats = BatchStats(batch_size=len(rows), generated=[0] * n)
    outputs: list[list[int]] = [[] for _ in range(n)]

    if rows:
        made = _decode_rows(model, [prompt_ids[i] for i in rows], [budget[i] for i in rows], temperature, top_k,
                            top_p, min_p, repetition_penalty, device, use_kv_cache, eos_id, stats, kv_pool)
        for i, toks in zip(rows, made):
            outputs[i] = toks

    texts = [tokenizer.decode(prompt_ids[i] + outputs[i]) for i in range(n)]
    for i in range(n):
        stats.generated[i] = len(outputs[i])
    return (texts, stats) if return_stats else texts


def _decode_rows(model, ids_list, budgets, temperature, top_k, top_p, min_p, penalty, device, use_cache,
                 eos_id, stats, kv_pool=None) -> list[list[int]]:
    """Decode `len(ids_list)` rows, each allowed `budgets[b] >= 1` tokens; returns each row's new tokens."""
    B = len(ids_list)
    lengths = [len(x) for x in ids_list]
    W = max(lengths)
    pads = [W - n for n in lengths]
    stats.prefill_width = W

    prompt_mat = torch.zeros(B, W, dtype=torch.long, device=device)
    valid = torch.zeros(B, W, dtype=torch.bool, device=device)
    for b, ids in enumerate(ids_list):
        prompt_mat[b, pads[b]:] = torch.tensor(ids, dtype=torch.long, device=device)
        valid[b, pads[b]:] = True
    pad_t = torch.tensor(pads, device=device)[:, None]            # (B, 1); positions are column - pad

    T = max(budgets)                                              # forward passes that make a token
    live_until = list(budgets)                                    # row b makes tokens 0 .. live_until[b]-1
    tokens: list[torch.Tensor] = []                               # tokens[t]: (B,), the token made at step t
    paged = None
    if kv_pool is not None:
        caches = build_paged_kv_cache(model, kv_pool, B)
        paged = caches[0].batch
    else:
        caches = build_kv_cache(model) if use_cache else None
    kv_valid = valid

    def row_history(b: int, upto: int) -> torch.Tensor:
        real_prompt = prompt_mat[b, pads[b]:]
        return real_prompt if upto == 0 else torch.cat([real_prompt, torch.stack([tokens[s][b] for s in range(upto)])])

    try:
        for t in range(T):
            live = [t < live_until[b] for b in range(B)]              # does row b still need token t?
            if t == 0 or not use_cache:
                if t == 0:
                    ids, vmask = prompt_mat, valid
                else:                                                 # no cache: re-encode prompts + everything made so far
                    gen = torch.stack(tokens, dim=1)                                                  # (B, t)
                    gen_ok = torch.tensor([[s < live_until[b] for s in range(t)] for b in range(B)], device=device)
                    ids, vmask = torch.cat([prompt_mat, gen], dim=1), torch.cat([valid, gen_ok], dim=1)
                width = ids.shape[1]
                if paged is not None:
                    paged.begin_step(width, lengths)                      # the left padding is not stored
                pos = torch.arange(width, device=device)[None, :] - pad_t
                logits, _ = model(ids, kv_caches=caches, positions=pos,
                                  attn_mask=build_padding_mask(vmask, width), token_mask=vmask)
                stats.slots_computed += B * width
                stats.slots_real += sum(lengths) + sum(min(t, live_until[b]) for b in range(B))
            else:                                                     # cached decode: one new token per row
                step_live = torch.tensor([[x] for x in live], device=device)                         # (B, 1) bool
                if paged is not None:
                    paged.begin_step(1)                                   # a finished row still occupies its slot, as in the contiguous cache
                kv_valid = torch.cat([kv_valid, step_live], dim=1)
                pos = W + t - 1 - pad_t                                # the fed token sits in column W + t - 1
                logits, _ = model(tokens[t - 1][:, None], kv_caches=caches, positions=pos,
                                  attn_mask=build_padding_mask(kv_valid, 1), token_mask=step_live)
                stats.slots_computed += B
                stats.slots_real += sum(live)
            stats.forward_calls += 1

            last = logits[:, -1, :]
            if penalty != 1.0:                                        # per row, on that row's own tokens
                last = torch.cat([apply_repetition_penalty(last[b:b + 1], row_history(b, t), penalty) for b in range(B)])
            nxt = _sample_next(last, temperature, top_k, top_p, min_p)[:, 0]                           # (B,)
            tokens.append(nxt)

            if eos_id is not None:                                    # the one place values must reach the host each step
                host = nxt.tolist()
                for b in range(B):
                    if live[b] and host[b] == eos_id and live_until[b] > t + 1:
                        live_until[b] = t + 1
    finally:
        if paged is not None:
            paged.release()                                           # every block back to the pool, even on error

    host_tokens = torch.stack(tokens, dim=1).tolist()                                              # (B, T)
    return [host_tokens[b][: live_until[b]] for b in range(B)]
