"""Prefix caching (inference spec task 12, Requirement 4).

The properties that matter, in the order a failure would hurt: a hit must never give a wrong answer (verified against stored
tokens and parent identity, so a hash collision is a miss); a cached block must never change; only idle blocks may be reclaimed;
and with the cache on, every request still equals `generate()` alone. Hand-derived admission schedules and a seeded random loop
check the bookkeeping.
"""
import random

import pytest
import torch

from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import FakeClock
from qwenmoe.infer.engine import Engine, PagedRunner
from qwenmoe.infer.paged_cache import BlockPool, BlockTable, OutOfBlocks, PagedBatch, PagedLayerKVCache
from qwenmoe.infer.prefix_cache import PrefixCache
from qwenmoe.infer.request import Request, SamplingParams
from qwenmoe.infer.scheduler import Scheduler
from qwenmoe.model.generate import generate
from tests.test_engine import StubRunner
from tests.test_infer_batch import TOK, VARIANTS, model_for

BS = 4


def new_cache(blocks=16, hash_fn=None):
    pool = BlockPool(blocks, BS)
    return pool, PrefixCache(pool, hash_fn)


def put(pool, cache, tokens, held=True, leaf_first=True):
    """Allocate and register the full blocks of `tokens` as one chain, as the engine does; returns the block ids.
    With held=False the blocks are released afterwards, so they sit idle in the cache, leaf first like `BlockTable.free`
    (or root first with leaf_first=False, the order of the first version of the module)."""
    ids, parent = [], None
    for i in range(len(tokens) // BS):
        b = pool.allocate()
        assert cache.register(b, parent, tokens[i * BS:(i + 1) * BS])
        ids.append(b)
        parent = b
    if not held:
        for b in (reversed(ids) if leaf_first else ids):
            pool.unref(b)
    return ids


T = lambda *blocks: [t for b in blocks for t in b]
A, B, C, D = (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16)


# ---- keys and lookup ----------------------------------------------------------------------------------------------

def test_a_blocks_key_includes_its_parent_so_equal_tokens_after_different_prefixes_differ():
    _, cache = new_cache()
    k1 = cache.keys(T(A, C), 2)
    k2 = cache.keys(T(B, C), 2)
    assert k1[1][1] == k2[1][1] == C                                  # the same tokens in the second block...
    assert k1[1][0] != k2[1][0]                                       # ...under different keys
    assert cache.keys(T(A, C), 2) == k1                                # a pure function of the tokens


def test_lookup_returns_the_longest_verified_prefix_and_respects_the_cap():
    pool, cache = new_cache()
    ids = put(pool, cache, T(A, B, C), held=False)
    assert cache.lookup(T(A, B, C, D), 99) == ids
    assert cache.lookup(T(A, B, C, D), 2) == ids[:2]
    assert cache.lookup(T(A, B, D, C), 99) == ids[:2]                  # the third block differs: stop there
    assert cache.lookup(T(B, A, C), 99) == []                          # the first block differs: nothing
    assert cache.lookup(list(A) + [99], 99) == ids[:1]                 # a partial trailing block is not looked up


def test_lookup_has_no_side_effects():
    pool, cache = new_cache()
    ids = put(pool, cache, T(A, B), held=False)
    before = ([pool.refcount(b) for b in ids], pool.n_free, cache.stats())
    cache.lookup(T(A, B), 2)
    assert ([pool.refcount(b) for b in ids], pool.n_free, cache.stats()) == before


def test_registering_a_partial_block_or_an_orphan_or_a_duplicate_is_refused():
    pool, cache = new_cache()
    with pytest.raises(ValueError):
        cache.register(pool.allocate(), None, (1, 2, 3))
    orphan = pool.allocate()
    assert cache.register(orphan, 7, A) is False                       # block 7 is not registered
    first = pool.allocate()
    assert cache.register(first, None, A)
    dup = pool.allocate()
    assert cache.register(dup, None, A) is False and not cache.is_registered(dup)     # the first computation's block stays
    assert cache.register(first, None, A) is False                     # already registered


# ---- a hash collision is a miss, never a wrong answer --------------------------------------------------------------

def test_forced_collisions_never_return_a_block_with_other_tokens():
    pool, cache = new_cache(hash_fn=lambda t: 0)                       # every key is 0: one bucket for everything
    ab = put(pool, cache, T(A, B), held=False)
    cd = put(pool, cache, T(C, D), held=False)
    assert cache.lookup(T(A, B), 2) == ab and cache.lookup(T(C, D), 2) == cd
    assert cache.lookup(T(D, D), 2) == []                              # same key, different tokens: a miss
    assert cache.lookup(T(A, D), 2) == ab[:1]


def test_a_collision_cannot_splice_a_block_onto_the_wrong_parent():
    pool, cache = new_cache(hash_fn=lambda t: 0)
    ab = put(pool, cache, T(A, B), held=False)                         # chain A -> B
    cb = put(pool, cache, T(C, B), held=False)                         # chain C -> B: the same second block, another parent
    assert ab[1] != cb[1]
    assert cache.lookup(T(A, B), 2) == ab and cache.lookup(T(C, B), 2) == cb
    # the second block's tokens and (constant) key match both entries, so only the parent check tells them apart
    assert cache.lookup(T(D, B), 2) == []                              # D is cached nowhere: B alone must not hit


def test_with_the_real_hash_the_same_tokens_under_different_parents_do_not_cross_hit():
    pool, cache = new_cache()
    ab = put(pool, cache, T(A, B), held=False)
    assert cache.lookup(T(C, B), 2) == []
    assert cache.lookup(T(A, B), 2) == ab


# ---- the pool: idle blocks, LRU, eviction --------------------------------------------------------------------------

def test_a_released_registered_block_stays_resident_and_counts_as_free_but_not_used():
    pool, cache = new_cache(blocks=4)
    ids = put(pool, cache, T(A, B), held=True)
    assert pool.n_used == 2 and pool.n_free == 2 and pool.n_idle_cached == 0
    for b in ids:
        pool.unref(b)
    assert pool.n_used == 0 and pool.n_free == 4 and pool.n_idle_cached == 2          # still looked up, still allocatable
    assert cache.lookup(T(A, B), 2) == ids


def test_allocate_takes_the_free_list_first_then_evicts_the_least_recently_released():
    pool, cache = new_cache(blocks=4)
    first = put(pool, cache, T(A), held=False)[0]                      # released first
    second = put(pool, cache, T(B), held=False)[0]                     # released second
    assert pool.n_free == 4
    a, b = pool.allocate(), pool.allocate()                            # the two never-used blocks come first
    assert {a, b}.isdisjoint({first, second}) and pool.evictions == 0
    third = pool.allocate()                                            # now an idle block must go: the older one
    assert third == first and pool.evictions == 1
    assert cache.lookup(list(A), 1) == [] and cache.lookup(list(B), 1) == [second]


def test_only_blocks_nobody_holds_are_ever_reclaimed():
    pool, cache = new_cache(blocks=3)
    held = put(pool, cache, T(A, B, C), held=True)                     # registered AND held: refcount 1
    with pytest.raises(OutOfBlocks):
        pool.allocate()                                                # nothing is idle, so nothing may be taken
    assert all(cache.is_registered(b) and pool.refcount(b) == 1 for b in held)
    pool.unref(held[2])                                                # one becomes idle
    assert pool.allocate() == held[2]                                  # and only that one is reclaimed
    assert cache.lookup(T(A, B), 2) == held[:2]


def test_a_hit_revives_an_idle_block_and_protects_it_while_held():
    pool, cache = new_cache(blocks=3)
    ids = put(pool, cache, T(A, B), held=False)
    table = BlockTable(pool)
    table.adopt(cache.lookup(T(A, B), 2))
    assert [pool.refcount(b) for b in ids] == [1, 1] and pool.n_idle_cached == 0 and pool.n_used == 2
    pool.allocate()                                                    # the one free block
    with pytest.raises(OutOfBlocks):
        pool.allocate()                                                # the held cached blocks are not reclaimable
    table.free()
    assert pool.n_idle_cached == 2 and cache.lookup(T(A, B), 2) == ids


def test_lru_order_follows_release_time_not_registration_time():
    pool, cache = new_cache(blocks=2)
    a = put(pool, cache, T(A), held=False)[0]
    b = put(pool, cache, T(B), held=False)[0]
    t = BlockTable(pool)
    t.adopt([a])                                                       # touch A: it is held, then released AFTER B
    t.free()
    assert pool.allocate() == b                                        # so B is now the least recently released


def test_evicting_a_parent_strands_its_descendants_but_never_misleads_a_lookup():
    pool, cache = new_cache(blocks=4)
    ab = put(pool, cache, T(A, B), held=False, leaf_first=False)       # released root first: A is the oldest idle block
    pool.allocate(), pool.allocate()                                   # the two free blocks
    reclaimed = pool.allocate()                                        # evicts A
    assert reclaimed == ab[0] and cache.lookup(T(A, B), 2) == []       # B's entry survives but cannot be reached
    assert cache.is_registered(ab[1])
    cache.register(reclaimed, None, A)                                 # A is computed again, in a new block
    assert cache.lookup(T(A, B), 2) == [reclaimed]                     # B's parent entry is a different, dead one: B stays unreachable


def test_releasing_a_chain_leaf_first_evicts_the_leaf_and_keeps_the_prefix_usable():
    pool, cache = new_cache(blocks=5)
    abc = put(pool, cache, T(A, B, C), held=False)                     # leaf first: C is the oldest idle block
    assert list(pool._evictable) == [abc[2], abc[1], abc[0]]
    pool.allocate(), pool.allocate()                                   # the two free blocks
    assert pool.allocate() == abc[2]                                   # one eviction: the leaf
    assert cache.lookup(T(A, B, C), 3) == abc[:2], "the shared prefix must still hit after its tail was evicted"


def test_a_block_table_releases_its_blocks_leaf_first_and_the_old_order_is_selectable():
    for leaf_first, expected in ((True, [2, 1, 0]), (False, [0, 1, 2])):
        pool, cache = new_cache(blocks=4)
        pool.release_leaf_first = leaf_first
        table = BlockTable(pool)
        table.extend(3 * BS)
        parent = None
        for i, b in enumerate(table.blocks):
            cache.register(b, parent, (4 * i + 1, 4 * i + 2, 4 * i + 3, 4 * i + 4))
            parent = b
        ids = list(table.blocks)
        table.free()
        assert list(pool._evictable) == [ids[i] for i in expected]


def churn(leaf_first=None, pool_blocks=16, cycles=12):
    """A shared 32-token prefix (8 blocks) is used by every third request; the others are unrelated and churn a small pool.
    Returns how many tokens each sharer found cached."""
    import itertools

    cfg = EngineConfig(block_size=BS, num_blocks=pool_blocks, max_num_seqs=1, max_num_batched_tokens=64, prefill_chunk_tokens=64,
                       block_headroom=0, prefix_caching=True)
    pool = BlockPool(pool_blocks, BS)
    if leaf_first is not None:
        pool.release_leaf_first = leaf_first
    eng = Engine(StubRunner(), pool, cfg, 64, FakeClock())
    uniq = itertools.count(1000)
    prefix = [i % 13 + 1 for i in range(32)]
    hits = []
    for _ in range(cycles):
        r = eng.add_request(prefix + [next(uniq) % 15 + 1 for _ in range(4)], SamplingParams(max_new_tokens=1))
        eng.run_until_idle()
        hits.append(r.n_cached_tokens)
        for _ in range(2):
            eng.add_request([next(uniq) % 1000 + 20 + j for j in range(20)], SamplingParams(max_new_tokens=1))
            eng.run_until_idle()
    return hits


def test_the_default_release_order_is_leaf_first():
    assert BlockPool(4, BS).release_leaf_first is True


def test_under_churn_a_shared_prefix_keeps_hitting_with_the_default_order_and_never_with_the_old_one():
    # 16 blocks; each cycle a sharer (8 shared blocks + 1 unique) then two unrelated 5-block requests, which evict ~3 blocks per cycle.
    # Root first, that is the shared prefix's root: it is stranded entirely. Leaf first, only its tail is lost: 6 of 8 blocks still hit.
    assert churn(leaf_first=False)[1:] == [0] * 11
    assert churn()[1:] == [24] * 11                                   # the default: 6 blocks of 4 tokens
    assert churn(leaf_first=True) == churn()


# ---- copy-on-write -----------------------------------------------------------------------------------------------

def storage(pool, n_layers=1, heads=1, dim=2):
    batch = PagedBatch(pool, 1, n_layers, torch.device("cpu"))
    layer = PagedLayerKVCache(batch, heads, dim, torch.float32)
    pool.block_copier = layer.copy_block
    return batch, layer


def test_writing_into_a_registered_block_copies_it_first_and_leaves_the_original_untouched():
    pool, cache = new_cache(blocks=6)
    batch, layer = storage(pool)
    table = BlockTable(pool)
    batch.rebind([table])
    g = torch.Generator().manual_seed(0)
    k0, v0 = torch.randn(1, 1, BS, 2, generator=g), torch.randn(1, 1, BS, 2, generator=g)
    batch.begin_step(BS)
    layer.append(k0, v0)                                               # one full block of real keys and values
    block = table.blocks[0]
    assert cache.register(block, None, A) and pool.needs_copy_on_write(block)
    snapshot = layer.k_store[block * BS:(block + 1) * BS].clone()
    table.truncate(2)                                                  # roll back INTO the registered block (speculative rejection, task 14)
    used_before = pool.n_used
    new_k = torch.randn(1, 1, 1, 2, generator=g)
    batch.begin_step(1)                                                # extend(1): the next write lands inside block `block`
    layer.append(new_k, torch.randn(1, 1, 1, 2, generator=g))
    assert table.blocks[0] != block, "the table must have switched to a private copy"
    assert torch.equal(layer.k_store[block * BS:(block + 1) * BS], snapshot), "the cached block was mutated"
    copy = layer.k_store[table.blocks[0] * BS:(table.blocks[0] + 1) * BS]
    assert torch.equal(copy[:2], snapshot[:2]) and torch.equal(copy[2, 0], new_k[0, 0, 0])     # the prefix was copied, the new token written
    # the table now holds the private copy; the original, still registered, is idle and still what a lookup returns
    assert pool.n_used == used_before and pool.n_idle_cached == 1 and cache.lookup(A, 1) == [block]


def test_copy_on_write_needs_one_extra_block_and_is_all_or_nothing():
    pool, cache = new_cache(blocks=1)
    storage(pool)
    table = BlockTable(pool)
    table.extend(BS)
    cache.register(table.blocks[0], None, A)
    table.truncate(2)
    state = (list(table.blocks), table.length, pool.n_used)
    with pytest.raises(OutOfBlocks):
        table.extend(1)                                                # a copy needs a second block and the pool has one
    assert (table.blocks, table.length, pool.n_used) == state


def test_an_unshared_unregistered_block_is_written_in_place():
    pool, _ = new_cache(blocks=4)
    storage(pool)
    table = BlockTable(pool)
    table.extend(2)
    block = table.blocks[0]
    table.extend(1)
    assert table.blocks == [block] and not pool.needs_copy_on_write(block)


def test_a_shared_block_is_copied_even_when_it_is_not_registered():
    pool, _ = new_cache(blocks=4)
    storage(pool)
    a = BlockTable(pool)
    a.extend(2)
    shared = a.blocks[0]
    pool.ref(shared)
    b = BlockTable(pool)
    b.blocks, b.length = [shared], 2
    b.extend(1)
    assert b.blocks[0] != shared and a.blocks == [shared] and pool.refcount(shared) == 1


# ---- the scheduler: exact admissions with cached blocks ------------------------------------------------------------

def sched(blocks=8, chunk=None, seqs=4, headroom=0, budget=16, bs=BS):
    cfg = EngineConfig(block_size=bs, num_blocks=blocks, max_num_seqs=seqs, max_num_batched_tokens=budget, prefill_chunk_tokens=chunk or budget,
                       block_headroom=headroom, chunked_prefill=chunk is not None, prefix_caching=True)
    pool = BlockPool(blocks, bs)
    cache = PrefixCache(pool)
    return Scheduler(cfg, pool, 16), pool, cache


def req(i, tokens, arrival=0.0, new=2):
    return Request(i, list(tokens), SamplingParams(max_new_tokens=new), arrival)


def test_a_repeated_prompt_computes_only_what_is_not_cached():
    s, pool, cache = sched()
    prompt = list(range(10))                                           # 2 full blocks + 2 tokens
    put(pool, cache, prompt[:8], held=False)                           # an earlier request's blocks, now idle
    r = req(1, prompt)
    s.add(r)
    p = s.schedule(0.0)
    assert [x.id for x in p.prefill] == [1] and p.prefill_tokens == 2 and p.prefix_hit_tokens == 8
    assert r.num_computed_tokens == 8 and r.scheduled_tokens == 2 and r.block_table.length == 10
    assert len(r.block_table.blocks) == 3 and [pool.refcount(b) for b in r.block_table.blocks[:2]] == [1, 1]
    assert cache.stats()["tokens_queried"] == 10 and cache.stats()["tokens_hit"] == 8


def test_at_least_one_token_is_always_computed_even_if_the_whole_prompt_is_cached():
    s, pool, cache = sched()
    prompt = list(range(8))                                            # exactly 2 full blocks, both cached
    put(pool, cache, prompt, held=False)
    r = req(1, prompt)
    s.add(r)
    p = s.schedule(0.0)
    assert p.prefix_hit_tokens == 4 and r.scheduled_tokens == 4 and r.num_computed_tokens == 4   # the last block is recomputed
    assert len(r.block_table.blocks) == 2 and r.block_table.blocks[1] not in cache._entry         # into a fresh, private block


def test_two_requests_with_the_same_prefix_share_its_blocks():
    s, pool, cache = sched()
    prompt = list(range(8)) + [50]
    ids = put(pool, cache, prompt[:8], held=False)
    a, b = req(1, prompt, 0.0), req(2, prompt[:8] + [51], 0.1)
    s.add(a)
    s.add(b)
    s.schedule(0.0)
    assert a.block_table.blocks[:2] == b.block_table.blocks[:2] == ids
    assert [pool.refcount(x) for x in ids] == [2, 2]


def test_admission_counts_the_idle_blocks_a_hit_revives():
    s, pool, cache = sched(blocks=4, budget=16)
    ids = put(pool, cache, list(range(8)), held=False)                 # 2 idle cached blocks; 2 free
    # the request matches both (idle: reviving removes them from the allocatable pool) and needs 1 new block: 3 of 4
    r = req(1, list(range(8)) + [1, 2, 3])
    s.add(r)
    s.schedule(0.0)
    assert r.block_table.blocks[:2] == ids and pool.n_free == 1 and pool.n_used == 3
    # a second request needing two more blocks than are allocatable must wait
    r2 = req(2, [40 + i for i in range(9)])
    s.add(r2)
    p = s.schedule(1.0)
    assert 2 not in [x.id for x in p.prefill]


def test_a_preempted_request_finds_its_own_blocks_when_it_returns():
    s, pool, cache = sched(blocks=4)
    r = req(1, list(range(9)), new=6)
    s.add(r)
    s.schedule(0.0)
    for i in range(2):                                                 # the engine registers its two full blocks
        cache.register(r.block_table.blocks[i], r.block_table.blocks[i - 1] if i else None, r.tokens[i * BS:(i + 1) * BS])
    r.num_computed_tokens = 9
    r.output_ids.append(0)
    s._preempt(r)                                                      # as if the pool had run out
    assert pool.n_idle_cached == 2
    p = s.schedule(1.0)
    assert [x.id for x in p.prefill] == [1] and p.prefix_hit_tokens == 8 and r.n_recomputed_tokens == 2     # 10 tokens, 8 of them cached


def test_chunked_admission_with_a_cached_prefix_chunks_only_the_remainder():
    s, pool, cache = sched(chunk=4, budget=8, blocks=8)
    prompt = list(range(14))
    put(pool, cache, prompt[:8], held=False)
    r = req(1, prompt)
    s.add(r)
    p = s.schedule(0.0)
    assert r.num_computed_tokens == 8 and r.scheduled_tokens == 4 and r.block_table.length == 12
    r.num_computed_tokens = 12
    p = s.schedule(1.0)
    assert r.scheduled_tokens == 2 and r.block_table.length == 14


def test_prefix_caching_needs_a_cache_attached_to_the_pool():
    cfg = EngineConfig(block_size=BS, num_blocks=8, max_num_batched_tokens=16, prefill_chunk_tokens=16, prefix_caching=True)
    with pytest.raises(ValueError, match="PrefixCache"):
        Scheduler(cfg, BlockPool(8, BS), 16)


# ---- engine: exact counters with a stub runner --------------------------------------------------------------------------

def stub_engine(blocks=16, seqs=1):
    clock = FakeClock()
    cfg = EngineConfig(block_size=BS, num_blocks=blocks, max_num_seqs=seqs, max_num_batched_tokens=16, prefill_chunk_tokens=16,
                       block_headroom=0, prefix_caching=True)
    return Engine(StubRunner(), BlockPool(blocks, BS), cfg, 16, clock)


def test_hit_rate_counters_over_tokens_and_blocks_are_exact():
    eng = stub_engine()
    base = [1, 2, 3, 4, 5, 6, 7, 8]
    sequence = [base + [9], base + [10, 11], [1, 2, 3, 4, 99, 98, 97, 96, 95], [60, 61, 62, 63, 64]]
    for p in sequence:
        eng.add_request(p, SamplingParams(max_new_tokens=2))
        eng.run_until_idle()
    st = eng.prefix_stats()
    # request 1: 9 tokens, no hit.  2: 10 tokens, 8 cached (2 blocks).  3: 9 tokens, 4 cached (1 block).  4: 5 tokens, 0 cached.
    assert st["tokens_queried"] == 9 + 10 + 9 + 5 and st["tokens_hit"] == 8 + 4
    assert st["blocks_queried"] == 2 + 2 + 2 + 1 and st["blocks_hit"] == 2 + 1
    assert st["token_hit_rate"] == pytest.approx(12 / 33) and st["block_hit_rate"] == pytest.approx(3 / 7)


def test_per_iteration_stats_report_the_tokens_taken_from_the_cache():
    eng = stub_engine()
    for p in ([1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 10]):
        eng.add_request(p, SamplingParams(max_new_tokens=2))
        eng.run_until_idle()
    assert [s["prefix_hit_tokens"] for s in eng.stats if s["prefill_tokens"]] == [0, 8]
    assert [s["prefill_tokens"] for s in eng.stats if s["prefill_tokens"]] == [9, 1]           # the second prefill is 1 token, not 9


def test_disabled_the_engine_is_exactly_task_10s():
    def run(**kw):
        clock = FakeClock()
        cfg = EngineConfig(block_size=BS, num_blocks=16, max_num_seqs=2, max_num_batched_tokens=16, prefill_chunk_tokens=16, block_headroom=0, **kw)
        eng = Engine(StubRunner(), BlockPool(16, BS), cfg, 16, clock)
        reqs = [eng.add_request([1, 2, 3, 4, 5, 6, 7, 8, 9], SamplingParams(max_new_tokens=n)) for n in (3, 2, 3)]
        eng.run_until_idle()
        return [r.output_ids for r in reqs], eng.stats, eng.prefix_stats(), eng.pool.prefix_cache
    off_default, off_explicit = run(), run(prefix_caching=False)
    assert off_default == off_explicit
    assert off_default[2] == {} and off_default[3] is None and all(s["prefix_hit_tokens"] == 0 for s in off_default[1])
    assert off_default[1] != run(prefix_caching=True)[1], "with the cache on, identical prompts must schedule differently"


# ---- the oracle -------------------------------------------------------------------------------------------------------------

def solo(model, prompt, n):
    return TOK.encode(generate(model, TOK, prompt, max_new_tokens=n, temperature=0, use_kv_cache=True))[len(TOK.encode(prompt)):]


SHARED = "the quick brown fox "          # 20 characters: 5 blocks of 4


def sequence_prompts():
    return [SHARED + "a", SHARED + "b", SHARED + "a", SHARED + "abc", "zzz " + SHARED, SHARED + "a" * 6]


@pytest.mark.parametrize("name", list(VARIANTS))
@pytest.mark.parametrize("chunk", [None, 8])
def test_a_request_that_hits_the_cache_equals_generate_alone(name, chunk):
    model = model_for(name)
    cfg = EngineConfig(block_size=BS, num_blocks=64, max_num_seqs=1, max_num_batched_tokens=32, prefill_chunk_tokens=chunk or 32,
                       block_headroom=0, chunked_prefill=chunk is not None, prefix_caching=True)
    eng = Engine.from_model(model, cfg)
    done = []
    for p in sequence_prompts():
        r = eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=5))
        eng.run_until_idle()
        done.append((r, p))
    for r, p in done:
        assert r.output_ids == solo(model, p, 5), p
    cached = [r.n_cached_tokens for r, _ in done]
    # the cache registers every full block a request COMPUTED, generated tokens included, so a later prompt can hit a block made of an earlier
    # request's output; the hand lower bounds below are what the shared text alone guarantees (20 chars = 5 blocks, the last token never cached)
    assert cached[0] == 0 and cached[1] >= 20 and cached[2] >= 20 and cached[3] >= 20 and cached[4] == 0 and cached[5] >= 20
    assert eng.pool.n_used == 0


@pytest.mark.parametrize("name", ["gqa_rope", "gqa_alibi", "mla"])
def test_concurrent_requests_sharing_a_prefix_equal_generate_alone(name):
    model = model_for(name)
    cfg = EngineConfig(block_size=BS, num_blocks=64, max_num_seqs=4, max_num_batched_tokens=32, prefill_chunk_tokens=32,
                       block_headroom=1, prefix_caching=True)
    eng = Engine.from_model(model, cfg)
    prompts = [SHARED + s for s in ("a", "bc", "def", "a")]
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=6)) for p in prompts]
    eng.run_until_idle()
    assert [r.output_ids for r in reqs] == [solo(model, p, 6) for p in prompts]
    assert eng.pool.n_used == 0


@pytest.mark.parametrize("chunk", [None, 4])
def test_with_eviction_and_preemption_every_request_still_equals_generate(chunk):
    model = model_for("gqa_rope")
    cfg = EngineConfig(block_size=BS, num_blocks=9, max_num_seqs=3, max_num_batched_tokens=32, prefill_chunk_tokens=chunk or 32,
                       block_headroom=0, chunked_prefill=chunk is not None, prefix_caching=True)
    eng = Engine.from_model(model, cfg)
    prompts = [SHARED + "a" * i for i in range(1, 7)] + ["qq " + SHARED[:8] + "xy" * i for i in range(1, 4)]
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=9)) for p in prompts]
    eng.run_until_idle()
    assert [r.output_ids for r in reqs] == [solo(model, p, 9) for p in prompts]
    assert eng.pool.evictions > 0 or sum(r.n_preemptions for r in reqs) > 0, "the pool was never under pressure"
    assert eng.pool.n_used == 0


def test_a_forced_hash_collision_through_the_engine_is_a_miss_not_a_wrong_answer():
    model = model_for("gqa_rope")
    cfg = EngineConfig(block_size=BS, num_blocks=64, max_num_seqs=1, max_num_batched_tokens=32, prefill_chunk_tokens=32,
                       block_headroom=0, prefix_caching=True)
    pool = BlockPool(64, BS)
    cache = PrefixCache(pool, hash_fn=lambda t: 0)                     # every key collides
    eng = Engine(PagedRunner(model, pool), pool, cfg, model.config.max_seq_len, FakeClock())
    prompts = [SHARED + "a", "abcd efgh ijkl mnop " + "a", SHARED + "b", "abcd efgh ijkl mnop " + "b"]
    reqs = []
    for p in prompts:
        r = eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=5))
        eng.run_until_idle()
        reqs.append(r)
    assert [r.output_ids for r in reqs] == [solo(model, p, 5) for p in prompts]
    assert [r.n_cached_tokens for r in reqs][2:] == [20, 20], "true prefixes must still hit, through the collisions"


def test_cached_blocks_are_never_mutated_by_the_requests_that_share_them():
    model = model_for("gqa_rope")
    cfg = EngineConfig(block_size=BS, num_blocks=64, max_num_seqs=3, max_num_batched_tokens=32, prefill_chunk_tokens=32,
                       block_headroom=0, prefix_caching=True)
    pool = BlockPool(64, BS)
    runner = PagedRunner(model, pool)
    eng = Engine(runner, pool, cfg, model.config.max_seq_len, FakeClock())
    first = eng.add_request(TOK.encode(SHARED + "a"), SamplingParams(max_new_tokens=3))
    eng.run_until_idle()
    blocks = eng.prefix_cache.lookup(TOK.encode(SHARED + "a"), 5)
    assert len(blocks) == 5
    snap = [(c.k_store[b * BS:(b + 1) * BS].clone(), c.v_store[b * BS:(b + 1) * BS].clone()) for c in runner.caches for b in blocks]
    more = [eng.add_request(TOK.encode(SHARED + s), SamplingParams(max_new_tokens=8)) for s in ("b", "cd", "efg", "a")]
    eng.run_until_idle()
    assert all(r.n_cached_tokens >= 20 for r in more)
    now = [(c.k_store[b * BS:(b + 1) * BS], c.v_store[b * BS:(b + 1) * BS]) for c in runner.caches for b in blocks]
    assert all(torch.equal(a, b) and torch.equal(c, d) for (a, c), (b, d) in zip(snap, now)), "a shared block's keys or values changed"


# ---- the random loop ---------------------------------------------------------------------------------------------------------

def check(eng, cfg):
    sched, pool, cache = eng.scheduler, eng.pool, eng.prefix_cache
    holders = {}
    for r in sched.running:
        if r.block_table is not None:
            assert len(set(r.block_table.blocks)) == len(r.block_table.blocks), "a block twice in one table"
            for b in r.block_table.blocks:
                holders[b] = holders.get(b, 0) + 1
    assert all(pool.refcount(b) == n for b, n in holders.items()), "a refcount disagrees with the tables holding the block"
    assert pool.n_used == len(holders), "blocks are held that no table holds (a leak), or the reverse"
    assert pool.n_used + pool.n_free == pool.num_blocks
    assert all(r.block_table is None for r in sched.waiting)
    for b in range(pool.num_blocks):
        assert pool.is_registered(b) == cache.is_registered(b), "pool and cache disagree about a registration"
        if pool.refcount(b) == 0 and pool.is_registered(b):
            assert b in pool._evictable
        if pool.refcount(b) > 0:
            assert b not in pool._evictable, "a held block is marked evictable"
    assert all(r.block_table.length == r.num_computed_tokens for r in sched.running if r.state == "running")
    assert len(sched.running) <= cfg.max_num_seqs


def test_random_workloads_with_the_cache_on_keep_every_invariant_and_match_the_oracle():
    hits = evictions = preemptions = 0
    prefixes = ["the quick ", "a b c d e f g ", "hello world and "]
    for seed in range(10):
        rng = random.Random(200 + seed)
        model = model_for("mla" if seed % 2 else "gqa_rope")
        chunked = bool(seed % 3 == 0)
        seqs = rng.randint(1, 4)
        cfg = EngineConfig(block_size=BS, num_blocks=rng.randint(8, 12), max_num_seqs=seqs, max_num_batched_tokens=32,
                           prefill_chunk_tokens=rng.randint(max(seqs, 1), 8), block_headroom=rng.randint(0, 1),
                           chunked_prefill=chunked, prefix_caching=True)
        eng = Engine.from_model(model, cfg)
        specs = []
        for _ in range(rng.randint(6, 11)):
            prompt = rng.choice(prefixes) + "".join(rng.choice("abcdef ") for _ in range(rng.randint(0, 8)))
            specs.append((rng.randint(0, 25), prompt, rng.randint(1, 8)))
        added = []
        for it in range(800):
            for at, prompt, new in specs:
                if at == it:
                    added.append((eng.add_request(TOK.encode(prompt), SamplingParams(max_new_tokens=new)), prompt, new))
            eng.step()
            check(eng, cfg)
            if it > 25 and not eng.has_unfinished:
                break
        assert not eng.has_unfinished and len(added) == len(specs) and eng.pool.n_used == 0
        for r, prompt, new in added:
            assert r.state == "finished" and r.output_ids == solo(model, prompt, new), (seed, prompt)
        hits += eng.prefix_stats()["tokens_hit"]
        evictions += eng.pool.evictions
        preemptions += sum(r.n_preemptions for r, _, _ in added)
    assert hits > 0, "no seed ever hit the cache"
    assert evictions > 0 and preemptions > 0, "the loop never evicted or never preempted, so reclaiming was not exercised"
