"""A paged KV cache: memory handed out in fixed-size blocks (inference spec task 9, Requirement 3).

The contiguous caches in `qwenmoe/model/kv_cache.py` give each batch one tensor per layer that
grows by `torch.cat`. That is simple, and it has two costs: every step copies the whole prefix
(`cat` allocates a new tensor), and a batch of different-length sequences is padded to the longest,
so short rows hold memory they never use. A *paged* cache cuts the memory into blocks of
`block_size` tokens and gives each sequence a list of block ids (its **block table**), so a
sequence holds only `ceil(length / block_size)` blocks and at most `block_size - 1` unused token
slots (math doc 054).

What this module is, and is not. Attention here still receives ordinary contiguous `(k, v)`:
`append` writes the new tokens into the sequences' blocks and **gathers** the whole prefix back
into one tensor (left-aligned, zeros where a row is shorter), so `Attention` / `MLAAttention` need
no change. That is NOT how vLLM does it (a fused kernel reads the blocks in place); this version
copies the prefix every step, as `torch.cat` does, and the benchmark separates the two costs.

Layout contract (the one `generate_batch` relies on). Row `b` holds `n_b` tokens; the gathered
tensor has width `T = max_b n_b` and row `b`'s tokens sit in the **last** `n_b` columns, with zeros
before them. That is exactly the layout of the left-padded contiguous cache, so the engine's
`attn_mask` and `positions` are unchanged; the pad columns are masked either way.

Block ids are shared across layers: one block table per sequence, one storage tensor per layer.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from qwenmoe.model.attention import MLAAttention


class OutOfBlocks(RuntimeError):
    """The pool has no free block. Raised by the pool, never by the framework's allocator."""


class BlockPool:
    """Which blocks are free, and how many references each used block has. Bookkeeping only: the
    per-layer storage lives in the caches (one tensor of `num_blocks * block_size` token slots each),
    indexed by the ids this pool hands out."""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1 or block_size < 1:
            raise ValueError(f"num_blocks and block_size must be >= 1, got {num_blocks}, {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free_ids = list(range(num_blocks - 1, -1, -1))     # pop() yields 0, 1, 2, ...
        self._refs = [0] * num_blocks
        self._live_tokens = 0

    # ---- allocation -------------------------------------------------------------------------
    def allocate(self) -> int:
        if not self._free_ids:
            raise OutOfBlocks(f"all {self.num_blocks} blocks (block_size {self.block_size}) are in use")
        block = self._free_ids.pop()
        self._refs[block] = 1
        return block

    def ref(self, block: int) -> None:
        """One more holder of `block` (prefix sharing, task 11)."""
        self._require_used(block)
        self._refs[block] += 1

    def unref(self, block: int) -> int:
        """One holder fewer; the block returns to the free list when none is left. Returns the count left."""
        self._require_used(block)
        self._refs[block] -= 1
        if self._refs[block] == 0:
            self._free_ids.append(block)
        return self._refs[block]

    def free(self, block: int) -> None:
        """Release a block held by exactly one owner. Freeing a free block, or a shared one, is an error."""
        self._require_used(block)
        if self._refs[block] != 1:
            raise ValueError(f"block {block} has {self._refs[block]} references; use unref")
        self.unref(block)

    def _require_used(self, block: int) -> None:
        if not 0 <= block < self.num_blocks:
            raise ValueError(f"block id {block} outside 0..{self.num_blocks - 1}")
        if self._refs[block] == 0:
            raise ValueError(f"block {block} is not allocated (double free?)")

    # ---- figures ----------------------------------------------------------------------------
    @property
    def n_used(self) -> int:
        return self.num_blocks - len(self._free_ids)

    @property
    def n_free(self) -> int:
        return len(self._free_ids)

    def refcount(self, block: int) -> int:
        return self._refs[block]

    def note_live(self, delta: int) -> None:
        """Tables report tokens they hold, so `fragmentation` can be computed."""
        self._live_tokens += delta

    @property
    def live_tokens(self) -> int:
        return self._live_tokens

    @property
    def fragmentation(self) -> float:
        """Internal fragmentation: the fraction of the token slots in *used* blocks that hold no token.
        0 when nothing is allocated. (Counts a block shared by several tables once per table's tokens,
        so it is meaningful only without prefix sharing.)"""
        slots = self.n_used * self.block_size
        return 0.0 if slots == 0 else 1.0 - self._live_tokens / slots

    def stats(self) -> dict:
        return {"used": self.n_used, "free": self.n_free, "live_tokens": self._live_tokens,
                "fragmentation": self.fragmentation}


class BlockTable:
    """One sequence's blocks. Token position `p` lives in `blocks[p // block_size]` at offset
    `p % block_size`; a new block is allocated only when the last one is full."""

    def __init__(self, pool: BlockPool):
        self.pool = pool
        self.blocks: list[int] = []
        self.length = 0

    def slot(self, p: int) -> int:
        """Flat token-slot index of position `p` in a per-layer storage tensor."""
        if not 0 <= p < self.length:
            raise IndexError(f"position {p} outside 0..{self.length - 1}")
        bs = self.pool.block_size
        return self.blocks[p // bs] * bs + p % bs

    def extend(self, n: int) -> list[int]:
        """Reserve room for `n` more tokens and return their slots. All or nothing: if the pool cannot
        supply every block needed, `OutOfBlocks` is raised and the table is unchanged."""
        if n < 0:
            raise ValueError("n must be >= 0")
        bs = self.pool.block_size
        need = -(-(self.length + n) // bs) - len(self.blocks)
        if need > self.pool.n_free:
            raise OutOfBlocks(f"need {need} more block(s), {self.pool.n_free} free")
        for _ in range(need):
            self.blocks.append(self.pool.allocate())
        start = self.length
        self.length += n
        self.pool.note_live(n)
        return [self.blocks[p // bs] * bs + p % bs for p in range(start, start + n)]

    def truncate(self, n: int) -> None:
        """Keep the first `n` tokens; blocks that are now empty return to the pool (speculative decoding, task 12)."""
        if not 0 <= n <= self.length:
            raise ValueError(f"cannot truncate a table of length {self.length} to {n}")
        keep = -(-n // self.pool.block_size)
        for block in self.blocks[keep:]:
            self.pool.unref(block)
        del self.blocks[keep:]
        self.pool.note_live(n - self.length)
        self.length = n

    def free(self) -> None:
        self.truncate(0)


@dataclass
class _Step:
    """What every layer needs for one forward pass, computed once on the host."""
    new_len: int
    write_src: torch.Tensor      # indices into the (B * new_len) flattened new tokens that are real
    write_dst: torch.Tensor      # the storage slots they go to
    gather_idx: torch.Tensor     # (B * T) storage slots to read back, row-major; left padding points at the zero slot
    width: int                   # T


class PagedBatch:
    """The block tables of one batch plus the step in flight, shared by every layer's cache.

    `begin_step(new_len, counts)` says how many of each row's `new_len` new columns are real (the
    last `counts[b]`; the rest are left padding and are not stored). If no step was begun when layer 0
    appends, every new column is taken as real: that is what a plain `model(ids, kv_caches=caches)` means."""

    def __init__(self, pool: BlockPool, n_rows: int, n_layers: int, device):
        if n_rows < 1 or n_layers < 1:
            raise ValueError("n_rows and n_layers must be >= 1")
        self.pool, self.n_layers, self.device = pool, n_layers, device
        self.tables = [BlockTable(pool) for _ in range(n_rows)]
        self._step: _Step | None = None
        self._layers_left = 0

    @property
    def n_rows(self) -> int:
        return len(self.tables)

    @property
    def max_length(self) -> int:
        return max(t.length for t in self.tables)

    def rebind(self, tables: list[BlockTable]) -> None:
        """Point the batch at a different set of sequences (the engine's running set changes every iteration).
        The per-layer storage is untouched; only which block tables the next step reads and writes changes."""
        if self._step is not None:
            raise RuntimeError("cannot rebind while a step is in flight")
        if not tables or any(t.pool is not self.pool for t in tables):
            raise ValueError("rebind needs at least one table, all from this batch's pool")
        self.tables = list(tables)

    def begin_step(self, new_len: int, counts: list[int] | None = None, extend: bool = True) -> None:
        """`extend=False`: the tables already hold the new tokens (a scheduler reserved their blocks when it
        planned the iteration), so write into their last `counts[b]` positions instead of extending."""
        if self._step is not None:
            raise RuntimeError("the previous step was not consumed by every layer")
        counts = [new_len] * self.n_rows if counts is None else list(counts)
        if len(counts) != self.n_rows or any(not 0 <= c <= new_len for c in counts):
            raise ValueError(f"counts must be {self.n_rows} values in 0..{new_len}, got {counts}")
        src, dst = [], []
        for b, (table, c) in enumerate(zip(self.tables, counts)):
            dst += table.extend(c) if extend else [table.slot(p) for p in range(table.length - c, table.length)]
            src += [b * new_len + new_len - c + j for j in range(c)]
        # Everything below is built on the CPU from python ints and moved in two transfers: the first version
        # built these on the device and read `lengths.max()` back, which cost ~0.8 ms of host work per step (math doc 054).
        lengths = torch.tensor([t.length for t in self.tables])
        width = max(t.length for t in self.tables)
        max_blocks = max(len(t.blocks) for t in self.tables)
        padded = [t.blocks + [0] * (max_blocks - len(t.blocks)) for t in self.tables]
        blocks = torch.tensor(padded, dtype=torch.long).view(self.n_rows, max_blocks)
        t = torch.arange(width)[None, :] - (width - lengths)[:, None]                        # token index per column
        pad = t < 0
        tc = t.clamp(min=0)
        bs = self.pool.block_size
        zero_slot = self.pool.num_blocks * bs                       # one extra, never-written slot: reads as zeros
        slots = torch.where(pad, zero_slot, blocks.gather(1, tc // bs) * bs + tc % bs).reshape(-1)
        ints = torch.cat([torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long), slots]).to(self.device)
        n = len(src)
        self._step = _Step(new_len=new_len, write_src=ints[:n], write_dst=ints[n:2 * n], gather_idx=ints[2 * n:],
                           width=width)
        self._layers_left = self.n_layers

    def take(self, new_len: int) -> _Step:
        """The step for a layer's `append` (beginning an all-real one if none is in flight)."""
        if self._step is None:
            self.begin_step(new_len)
        if self._step.new_len != new_len:
            raise ValueError(f"step was begun for {self._step.new_len} new columns, layer appended {new_len}")
        return self._step

    def layer_done(self) -> None:
        self._layers_left -= 1
        if self._layers_left == 0:
            self._step = None

    def release(self) -> None:
        """Return every block to the pool (also abandons a step in flight)."""
        for table in self.tables:
            table.free()
        self._step = None
        self._layers_left = 0


class PagedLayerKVCache:
    """One GQA layer's keys and values in blocks. Same protocol as `LayerKVCache`."""

    def __init__(self, batch: PagedBatch, n_kv_heads: int, head_dim: int, dtype: torch.dtype):
        self.batch, self.n_kv_heads, self.head_dim = batch, n_kv_heads, head_dim
        slots = batch.pool.num_blocks * batch.pool.block_size + 1      # +1: the always-zero slot padding reads from
        shape = (slots, n_kv_heads, head_dim)
        self.k_store = torch.zeros(shape, dtype=dtype, device=batch.device)
        self.v_store = torch.zeros(shape, dtype=dtype, device=batch.device)

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`k_new`, `v_new`: `(batch, n_kv_heads, new_len, head_dim)`. Returns the whole prefix as
        `(batch, n_kv_heads, T, head_dim)`, left-aligned, zeros in the padding."""
        B, H, new_len, d = k_new.shape
        st = self.batch.take(new_len)
        for store, new in ((self.k_store, k_new), (self.v_store, v_new)):
            flat = new.transpose(1, 2).reshape(B * new_len, H, d)
            store.index_copy_(0, st.write_dst, flat.index_select(0, st.write_src))
        out = []
        for store in (self.k_store, self.v_store):
            out.append(store.index_select(0, st.gather_idx).view(B, st.width, H, d).permute(0, 2, 1, 3))
        self.batch.layer_done()
        return out[0], out[1]

    @property
    def length(self) -> int:
        return self.batch.max_length

    @property
    def nbytes(self) -> int:
        """Bytes of the blocks currently allocated (what this layer holds), not of the whole pool."""
        token_bytes = 2 * self.n_kv_heads * self.head_dim * self.k_store.element_size()
        return self.batch.pool.n_used * self.batch.pool.block_size * token_bytes


class PagedLatentKVCache:
    """One MLA layer's latent and shared RoPE key in blocks. Same protocol as `LatentKVCache`."""

    def __init__(self, batch: PagedBatch, latent_dim: int, rope_dim: int, dtype: torch.dtype):
        self.batch, self.latent_dim, self.rope_dim = batch, latent_dim, rope_dim
        slots = batch.pool.num_blocks * batch.pool.block_size + 1
        self.c_store = torch.zeros((slots, latent_dim), dtype=dtype, device=batch.device)
        self.r_store = torch.zeros((slots, rope_dim), dtype=dtype, device=batch.device)

    def append(self, c_kv_new: torch.Tensor, k_rope_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`c_kv_new`: `(batch, new_len, latent_dim)`; `k_rope_new`: `(batch, 1, new_len, rope_dim)`.
        Returns `(batch, T, latent_dim)` and `(batch, 1, T, rope_dim)`."""
        B, new_len, _ = c_kv_new.shape
        st = self.batch.take(new_len)
        self.c_store.index_copy_(0, st.write_dst, c_kv_new.reshape(B * new_len, -1).index_select(0, st.write_src))
        self.r_store.index_copy_(0, st.write_dst, k_rope_new.reshape(B * new_len, -1).index_select(0, st.write_src))
        c = self.c_store.index_select(0, st.gather_idx).view(B, st.width, self.latent_dim)
        r = self.r_store.index_select(0, st.gather_idx).view(B, st.width, self.rope_dim)
        self.batch.layer_done()
        return c, r.unsqueeze(1)

    @property
    def length(self) -> int:
        return self.batch.max_length

    @property
    def nbytes(self) -> int:
        token_bytes = (self.latent_dim + self.rope_dim) * self.c_store.element_size()
        return self.batch.pool.n_used * self.batch.pool.block_size * token_bytes


def build_paged_kv_cache(model: nn.Module, pool: BlockPool, n_rows: int) -> list[PagedLayerKVCache | PagedLatentKVCache]:
    """One paged cache per transformer block, all sharing one `PagedBatch` of `n_rows` block tables
    (reachable as `caches[0].batch`). Storage is allocated now, on the model's device and dtype, so the
    hot loop never allocates. Pass the list to `QwenMoEModel.forward(..., kv_caches=...)`, and call
    `caches[0].batch.release()` when done to return the blocks."""
    param = next(model.parameters())
    batch = PagedBatch(pool, n_rows, len(model.blocks), param.device)
    caches: list[PagedLayerKVCache | PagedLatentKVCache] = []
    for block in model.blocks:
        attn = block.attn
        if isinstance(attn, MLAAttention):
            caches.append(PagedLatentKVCache(batch, attn.latent_dim, attn.rope_head_dim, param.dtype))
        else:
            caches.append(PagedLayerKVCache(batch, attn.n_kv_heads, attn.head_dim, param.dtype))
    return caches
