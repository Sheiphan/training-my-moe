"""Prefix caching: requests that share a prompt prefix share its KV blocks (inference spec task 12, Requirement 4).

If a prompt starts with tokens the engine has already computed (a system prompt, a few-shot preamble, the earlier
turns of a chat), their keys and values are already in memory, in blocks some other request filled. Computing them
again is wasted work. This module remembers which full blocks hold which tokens, so the scheduler can hand a new
request those blocks instead of computing them.

**What is cached.** Only *full* blocks (`block_size` tokens), registered once the forward pass that filled them has
run. A block's keys and values depend on every token before it, not only on its own, so a block is identified by its
tokens *and its parent*: the block before it in the prompt.

**The key.** `hash((parent_hash, tuple(token_ids_in_block)))`, with the first block's parent hash `None`. Two blocks
with the same tokens but different earlier tokens have different keys, because the chain differs. The keys of a prompt can
be computed from its tokens alone, with nothing looked up.

**A hit is verified, never trusted on the hash.** The table maps a key to a *bucket* of candidate blocks. A candidate is
accepted only if its stored token ids equal the ones asked for **and** its parent is the very entry the previous block of
this lookup matched (identity, not equality). By induction the whole prefix is then equal, whatever the hash function did.
A collision therefore costs a miss, never a wrong answer (the tests force every key to collide).

**Immutability and copy-on-write.** A registered block must never change: another request may be reading it, or may
look it up later. Full blocks are never appended to, so ordinary decoding never writes into one. If a table is rolled
back into a registered or shared block (speculative decoding, task 14) the next write copies it first (`BlockTable.extend`).

**Eviction.** A registered block nobody holds stays resident (`BlockPool._evictable`) and is reclaimed, least recently
released first, only when the pool needs a block. Reclaiming a block removes its entry. Its *descendants* are not found and
removed: they stay as entries whose parent is dead, which no lookup can reach (a lookup walks from the first block and matches
parents by identity), so they are harmless and will be evicted in their turn. That is a cost of LRU on a chain: evicting a
shared prefix block can strand every block built on it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from qwenmoe.infer.paged_cache import BlockPool


@dataclass(eq=False)
class _Entry:
    """What a registered block holds. `parent` is the previous block's entry (None for the first block)."""
    block: int
    key: int
    tokens: tuple[int, ...]
    parent: "_Entry | None"
    alive: bool = True


class PrefixCache:
    def __init__(self, pool: BlockPool, hash_fn: Callable[[tuple], int] | None = None):
        self.pool = pool
        self.block_size = pool.block_size
        self._hash = hash_fn or hash
        self._table: dict[int, list[_Entry]] = {}          # key -> candidate entries (a bucket, for collisions)
        self._entry: dict[int, _Entry] = {}                # block id -> its entry
        self.tokens_queried = self.tokens_hit = 0
        self.blocks_queried = self.blocks_hit = 0
        pool.prefix_cache = self

    # ---- lookup --------------------------------------------------------------------------
    def keys(self, tokens: Sequence[int], max_blocks: int) -> list[tuple[int, tuple[int, ...]]]:
        """The chained (key, block tokens) pairs of the first `max_blocks` full blocks of `tokens`."""
        out, parent_key = [], None
        for i in range(min(max_blocks, len(tokens) // self.block_size)):
            block_tokens = tuple(tokens[i * self.block_size:(i + 1) * self.block_size])
            parent_key = self._hash((parent_key, block_tokens))
            out.append((parent_key, block_tokens))
        return out

    def lookup(self, tokens: Sequence[int], max_blocks: int) -> list[int]:
        """Block ids holding the longest verified prefix of `tokens`, at most `max_blocks` of them. No side effects:
        no reference is taken and no counter moves (the scheduler decides whether the request is admitted)."""
        matched: list[int] = []
        prev: _Entry | None = None
        for key, block_tokens in self.keys(tokens, max_blocks):
            hit = next((e for e in self._table.get(key, ()) if e.tokens == block_tokens and e.parent is prev), None)
            if hit is None:
                break
            matched.append(hit.block)
            prev = hit
        return matched

    def note_query(self, n_tokens: int, n_blocks: int, hit_blocks: int) -> None:
        """Counters for one admitted request: tokens and full blocks it asked about, and how many blocks were hits."""
        self.tokens_queried += n_tokens
        self.blocks_queried += n_blocks
        self.blocks_hit += hit_blocks
        self.tokens_hit += hit_blocks * self.block_size

    # ---- registration --------------------------------------------------------------------
    def register(self, block: int, parent_block: int | None, tokens: Sequence[int]) -> bool:
        """Record that `block` (held by someone, full, already written) holds `tokens` after the block `parent_block`.
        Returns False, and does nothing, if the parent is not itself registered, or an identical entry already exists
        (two requests computed the same block; the first one's stays)."""
        if len(tokens) != self.block_size:
            raise ValueError(f"only full blocks are registered: {len(tokens)} tokens, block size {self.block_size}")
        if block in self._entry:
            return False
        parent = None
        if parent_block is not None:
            parent = self._entry.get(parent_block)
            if parent is None:
                return False
        tokens = tuple(tokens)
        # recompute the chained key from the parent's key, exactly as `keys` does
        key = self._hash((parent.key if parent is not None else None, tokens))
        if any(e.tokens == tokens and e.parent is parent for e in self._table.get(key, ())):
            return False
        entry = _Entry(block, key, tokens, parent)
        self._table.setdefault(key, []).append(entry)
        self._entry[block] = entry
        self.pool.mark_registered(block)
        return True

    def forget(self, block: int) -> None:
        """The pool is reclaiming `block`: drop its entry. (Called by `BlockPool.allocate`.)"""
        entry = self._entry.pop(block, None)
        if entry is None:
            return
        entry.alive = False
        bucket = self._table[entry.key]
        bucket.remove(entry)
        if not bucket:
            del self._table[entry.key]

    def is_registered(self, block: int) -> bool:
        return block in self._entry

    # ---- figures -------------------------------------------------------------------------
    @property
    def n_entries(self) -> int:
        return len(self._entry)

    def stats(self) -> dict:
        return {"entries": self.n_entries, "idle_cached_blocks": self.pool.n_idle_cached, "evictions": self.pool.evictions,
                "tokens_queried": self.tokens_queried, "tokens_hit": self.tokens_hit,
                "token_hit_rate": self.tokens_hit / self.tokens_queried if self.tokens_queried else 0.0,
                "blocks_queried": self.blocks_queried, "blocks_hit": self.blocks_hit,
                "block_hit_rate": self.blocks_hit / self.blocks_queried if self.blocks_queried else 0.0}
