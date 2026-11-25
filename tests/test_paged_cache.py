"""Paged KV cache (inference spec task 9, Requirement 3).

Oracles: the contiguous caches of `qwenmoe/model/kv_cache.py` (same K/V, `torch.equal`), and greedy
`generate_batch` / `generate()` (same tokens). The block bookkeeping is checked with a seeded random
alloc / free / truncate loop whose invariants are written out in `check_invariants`.
"""
import random

import pytest
import torch

from qwenmoe.infer.batch import generate_batch
from qwenmoe.infer.paged_cache import (
    BlockPool, BlockTable, OutOfBlocks, PagedBatch, PagedLatentKVCache, PagedLayerKVCache, build_paged_kv_cache)
from qwenmoe.model.generate import generate
from qwenmoe.model.kv_cache import LatentKVCache, LayerKVCache
from tests.test_infer_batch import PROMPTS, TOK, VARIANTS, model_for

BLOCK_SIZES = [1, 2, 3, 4, 16]


# ---- the pool ---------------------------------------------------------------------------------

def test_pool_hands_out_distinct_blocks_then_raises_out_of_blocks():
    pool = BlockPool(3, 4)
    got = [pool.allocate() for _ in range(3)]
    assert sorted(got) == [0, 1, 2] and pool.n_used == 3 and pool.n_free == 0
    with pytest.raises(OutOfBlocks):
        pool.allocate()
    assert issubclass(OutOfBlocks, RuntimeError) and not issubclass(OutOfBlocks, MemoryError)


def test_a_freed_block_can_be_reallocated_and_a_double_free_is_an_error():
    pool = BlockPool(2, 4)
    a = pool.allocate()
    pool.free(a)
    assert pool.n_used == 0
    with pytest.raises(ValueError):
        pool.free(a)
    assert pool.allocate() == a                      # LIFO: the freed block comes back


def test_reference_counts_a_shared_block_is_freed_by_its_last_holder():
    pool = BlockPool(2, 4)
    a = pool.allocate()
    pool.ref(a)
    assert pool.refcount(a) == 2
    with pytest.raises(ValueError):
        pool.free(a)                                 # shared: free() is for a sole owner
    assert pool.unref(a) == 1 and pool.n_used == 1
    assert pool.unref(a) == 0 and pool.n_used == 0
    with pytest.raises(ValueError):
        pool.ref(a)


def test_pool_rejects_bad_sizes_and_unknown_ids():
    for bad in [(0, 4), (4, 0)]:
        with pytest.raises(ValueError):
            BlockPool(*bad)
    with pytest.raises(ValueError):
        BlockPool(2, 2).free(5)


def test_fragmentation_is_the_unused_share_of_the_used_blocks():
    pool = BlockPool(10, 4)
    assert pool.fragmentation == 0.0
    t = BlockTable(pool)
    t.extend(5)                                      # 2 blocks = 8 slots, 5 live
    assert pool.n_used == 2 and pool.fragmentation == pytest.approx(3 / 8)
    t.extend(3)                                      # fills them exactly
    assert pool.fragmentation == 0.0
    assert pool.stats() == {"used": 2, "free": 8, "live_tokens": 8, "fragmentation": 0.0}


# ---- block tables -----------------------------------------------------------------------------

def test_a_block_is_allocated_only_when_the_last_one_fills():
    pool = BlockPool(8, 4)
    t = BlockTable(pool)
    used = []
    for _ in range(9):
        t.extend(1)
        used.append(pool.n_used)
    assert used == [1, 1, 1, 1, 2, 2, 2, 2, 3]


def test_position_p_lives_in_block_p_div_bs_at_offset_p_mod_bs():
    pool = BlockPool(8, 4)
    t = BlockTable(pool)
    slots = t.extend(10)
    for p in range(10):
        assert t.slot(p) == slots[p] == t.blocks[p // 4] * 4 + p % 4
    with pytest.raises(IndexError):
        t.slot(10)


def test_extend_that_cannot_fit_changes_nothing():
    pool = BlockPool(2, 4)
    t = BlockTable(pool)
    t.extend(6)
    before = (list(t.blocks), t.length, pool.n_used, pool.live_tokens)
    with pytest.raises(OutOfBlocks):
        t.extend(3)                                  # would need a third block
    assert (t.blocks, t.length, pool.n_used, pool.live_tokens) == before


def test_truncate_frees_only_the_blocks_that_become_empty():
    pool = BlockPool(8, 4)
    t = BlockTable(pool)
    t.extend(10)                                     # blocks for 0-3, 4-7, 8-9
    t.truncate(8)
    assert t.length == 8 and pool.n_used == 2
    t.truncate(5)
    assert pool.n_used == 2
    t.truncate(4)
    assert pool.n_used == 1
    t.truncate(0)
    assert pool.n_used == 0 and t.blocks == []
    with pytest.raises(ValueError):
        t.truncate(1)


def check_invariants(pool, tables):
    held = [b for t in tables for b in t.blocks]
    assert len(held) == len(set(held)), "a block is held by two tables"
    assert pool.n_used == len(held) and pool.n_used + pool.n_free == pool.num_blocks
    for t in tables:
        assert len(t.blocks) == -(-t.length // pool.block_size)
    assert all(pool.refcount(b) == 1 for b in held)
    assert pool.live_tokens == sum(t.length for t in tables)


@pytest.mark.parametrize("seed", range(5))
def test_random_alloc_free_truncate_loop_frees_every_block_exactly_once(seed):
    rng = random.Random(seed)
    pool = BlockPool(rng.randint(3, 10), rng.choice([1, 2, 4, 8]))
    tables = [BlockTable(pool) for _ in range(rng.randint(1, 6))]
    raised = 0
    for _ in range(400):
        t = rng.choice(tables)
        op = rng.choice(["extend", "extend", "truncate", "free"])
        try:
            if op == "extend":
                t.extend(rng.randint(0, 6 * pool.block_size))
            elif op == "truncate":
                t.truncate(rng.randint(0, t.length))
            else:
                t.free()
        except OutOfBlocks:
            raised += 1
        check_invariants(pool, tables)
    for t in tables:
        t.free()
    assert pool.n_used == 0 and pool.n_free == pool.num_blocks and pool.live_tokens == 0
    assert all(pool.refcount(b) == 0 for b in range(pool.num_blocks))
    assert raised > 0, "the loop never exhausted the pool, so OutOfBlocks was not exercised"


# ---- the gathered K/V equal the contiguous cache's --------------------------------------------

def _batch(n_rows, pool, n_layers=1):
    return PagedBatch(pool, n_rows, n_layers, torch.device("cpu"))


@pytest.mark.parametrize("bs", BLOCK_SIZES)
def test_gqa_gathered_kv_equals_contiguous_across_block_boundaries(bs):
    g = torch.Generator().manual_seed(bs)
    B, H, d = 3, 2, 4
    pool = BlockPool(64, bs)
    paged = PagedLayerKVCache(_batch(B, pool), H, d, torch.float32)
    flat = LayerKVCache()
    for new_len in [5, 1, 1, 3, 1, 1, 1, 4]:          # a prefill, then steps of different sizes
        k, v = torch.randn(B, H, new_len, d, generator=g), torch.randn(B, H, new_len, d, generator=g)
        pk, pv = paged.append(k, v)
        fk, fv = flat.append(k, v)
        assert torch.equal(pk, fk) and torch.equal(pv, fv) and pk.dtype == fk.dtype
        assert paged.length == flat.length


@pytest.mark.parametrize("bs", BLOCK_SIZES)
def test_mla_gathered_latent_and_rope_key_equal_contiguous(bs):
    g = torch.Generator().manual_seed(10 + bs)
    B, L, R = 2, 6, 4
    pool = BlockPool(64, bs)
    paged = PagedLatentKVCache(_batch(B, pool), L, R, torch.float32)
    flat = LatentKVCache()
    for new_len in [4, 1, 1, 2, 1]:
        c, r = torch.randn(B, new_len, L, generator=g), torch.randn(B, 1, new_len, R, generator=g)
        (pc, pr), (fc, fr) = paged.append(c, r), flat.append(c, r)
        assert torch.equal(pc, fc) and torch.equal(pr, fr)
        assert pr.shape == fr.shape


@pytest.mark.parametrize("bs", [1, 3, 4])
def test_ragged_rows_store_no_padding_and_gather_left_aligned_with_zeros_before(bs):
    g = torch.Generator().manual_seed(7)
    B, H, d, W = 3, 2, 4, 6
    counts = [2, 6, 4]                               # real tokens per row in a width-6 left-padded prefill
    pool = BlockPool(64, bs)
    batch = _batch(B, pool)
    paged = PagedLayerKVCache(batch, H, d, torch.float32)
    flat = LayerKVCache()
    k, v = torch.randn(B, H, W, d, generator=g), torch.randn(B, H, W, d, generator=g)
    batch.begin_step(W, counts)
    pk, _ = paged.append(k, v)
    fk, _ = flat.append(k, v)
    for b, c in enumerate(counts):
        assert torch.equal(pk[b, :, W - c:], fk[b, :, W - c:])       # real columns identical
        assert torch.count_nonzero(pk[b, :, :W - c]) == 0            # padding is zeros, not stored data
    assert pool.n_used == sum(-(-c // bs) for c in counts)           # blocks for real tokens only
    for step in range(5):                                            # then decode: one token per row
        k1, v1 = torch.randn(B, H, 1, d, generator=g), torch.randn(B, H, 1, d, generator=g)
        pk, _ = paged.append(k1, v1)
        fk, _ = flat.append(k1, v1)
        for b, c in enumerate(counts):
            assert torch.equal(pk[b, :, W - c:], fk[b, :, W - c:])
    assert pool.n_used == sum(-(-(c + 5) // bs) for c in counts)


def test_a_step_must_be_consumed_by_every_layer_before_the_next_begins():
    pool = BlockPool(8, 4)
    batch = _batch(1, pool, n_layers=2)
    caches = [PagedLayerKVCache(batch, 1, 2, torch.float32) for _ in range(2)]
    batch.begin_step(3)
    with pytest.raises(RuntimeError):
        batch.begin_step(3)
    x = torch.zeros(1, 1, 3, 2)
    caches[0].append(x, x)
    caches[1].append(x, x)
    batch.begin_step(1)                              # fine now
    with pytest.raises(ValueError):
        caches[0].append(x, x)                       # begun for 1 new column, appended 3


def test_protocol_members_length_and_nbytes():
    pool = BlockPool(8, 4)
    batch = _batch(2, pool)
    c = PagedLayerKVCache(batch, 2, 4, torch.float32)
    assert c.length == 0 and c.nbytes == 0
    c.append(torch.zeros(2, 2, 5, 4), torch.zeros(2, 2, 5, 4))
    assert c.length == 5
    assert pool.n_used == 4                          # 2 rows x ceil(5/4)
    assert c.nbytes == 4 * 4 * (2 * 2 * 4 * 4)       # blocks x block_size x (K+V bytes per token)


def test_plain_forward_with_a_paged_cache_matches_the_contiguous_cache():
    model = model_for("gqa_rope")
    ids = torch.randint(0, TOK.vocab_size, (2, 7), generator=torch.Generator().manual_seed(0))
    flat = [LayerKVCache() for _ in model.blocks]
    paged = build_paged_kv_cache(model, BlockPool(32, 4), 2)
    with torch.no_grad():
        a = model(ids, kv_caches=flat)[0]
        b = model(ids, kv_caches=paged)[0]
        a2 = model(ids[:, -1:], kv_caches=flat, position_offset=7)[0]
        b2 = model(ids[:, -1:], kv_caches=paged, position_offset=7)[0]
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(a2, b2, atol=1e-6)


# ---- generation through the paged cache --------------------------------------------------------

def solo(model, prompts, n):
    return [generate(model, TOK, p, max_new_tokens=n, temperature=0, use_kv_cache=True) for p in prompts]


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("bs", BLOCK_SIZES)
def test_paged_batch_equals_contiguous_batch_and_generate_alone(name, bs):
    model = model_for(name)
    prompts = PROMPTS[:5]
    pool = BlockPool(400, bs)
    got = generate_batch(model, TOK, prompts, max_new_tokens=9, temperature=0, kv_pool=pool)
    assert got == generate_batch(model, TOK, prompts, max_new_tokens=9, temperature=0) == solo(model, prompts, 9)
    assert pool.n_used == 0


def test_paged_decoding_crosses_many_block_boundaries_with_ragged_per_row_limits():
    model = model_for("gqa_rope")
    prompts = ["a", "hello world and", "xyz", "jumps over the lazy dog"]
    limits = [14, 3, 9, 1]
    pool = BlockPool(400, 2)
    got = generate_batch(model, TOK, prompts, max_new_tokens=limits, temperature=0, kv_pool=pool)
    assert got == generate_batch(model, TOK, prompts, max_new_tokens=limits, temperature=0)
    assert pool.n_used == 0


def test_a_stop_token_and_repetition_penalty_work_through_the_paged_cache():
    model = model_for("gqa_alibi")
    plain = generate_batch(model, TOK, PROMPTS[:4], max_new_tokens=10, temperature=0)
    eos = TOK.encode(plain[0])[len(TOK.encode(PROMPTS[0])) + 2]
    kw = dict(max_new_tokens=10, temperature=0, eos_id=eos, repetition_penalty=1.3)
    assert generate_batch(model, TOK, PROMPTS[:4], kv_pool=BlockPool(300, 3), **kw) == generate_batch(model, TOK, PROMPTS[:4], **kw)


class SpyPool(BlockPool):
    peak = 0

    def allocate(self):
        block = super().allocate()
        self.peak = max(self.peak, self.n_used)
        return block


@pytest.mark.parametrize("bs", [1, 4, 16])
def test_padding_is_not_stored_peak_blocks_equal_the_hand_count(bs):
    model = model_for("gqa_rope")
    prompts = ["a", "hello world and", "xyz", "jumps over the lazy dog"]       # 1, 15, 3, 23 characters
    N = 6
    pool = SpyPool(500, bs)
    generate_batch(model, TOK, prompts, max_new_tokens=N, temperature=0, kv_pool=pool)
    lengths = [len(p) for p in prompts]
    # every row stores its real prompt and N-1 fed tokens (the last token made is never fed back)
    expected = sum(-(-(n + N - 1) // bs) for n in lengths)
    assert pool.peak == expected
    padded = len(prompts) * -(-(max(lengths) + N - 1) // bs)                    # what padding every row to the widest would take
    if bs == 1:
        assert expected < padded


def test_out_of_blocks_is_raised_and_every_block_is_returned():
    model = model_for("gqa_rope")
    pool = BlockPool(6, 4)                           # far too small for 4 rows
    with pytest.raises(OutOfBlocks):
        generate_batch(model, TOK, PROMPTS[:4], max_new_tokens=8, temperature=0, kv_pool=pool)
    assert pool.n_used == 0 and pool.live_tokens == 0
    assert generate_batch(model, TOK, PROMPTS[:1], max_new_tokens=2, temperature=0, kv_pool=pool)   # the pool is reusable


def test_a_pool_that_is_exactly_big_enough_works_and_one_block_less_does_not():
    model = model_for("gqa_rope")
    prompts, N, bs = ["abcd", "ef"], 5, 4
    need = sum(-(-(len(p) + N - 1) // bs) for p in prompts)                     # 2 + 2 = 4
    assert generate_batch(model, TOK, prompts, max_new_tokens=N, temperature=0, kv_pool=BlockPool(need, bs))
    with pytest.raises(OutOfBlocks):
        generate_batch(model, TOK, prompts, max_new_tokens=N, temperature=0, kv_pool=BlockPool(need - 1, bs))


def test_kv_pool_needs_the_cached_path():
    with pytest.raises(ValueError):
        generate_batch(model_for(), TOK, ["ab"], max_new_tokens=2, temperature=0, use_kv_cache=False, kv_pool=BlockPool(4, 4))
