"""The memory table of `scripts/bench_paged.py` (inference spec task 9), against hand arithmetic."""
from qwenmoe.config import ModelConfig
from scripts.bench_paged import memory_table, snapshot_lengths

CFG = ModelConfig(vocab_size=40, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=48, n_routed_experts=4,
                  n_shared_experts=1, top_k=2, max_seq_len=32)


def test_memory_table_matches_the_hand_count():
    # KV bytes per token = 2 (K and V) x 2 layers x 2 KV heads x head_dim 8 x 4 bytes = 256
    t = memory_table(CFG, [5, 8, 9], [4], 4)
    assert t["kv_bytes_per_token"] == 256
    assert t["live_bytes"] == 22 * 256                                   # 5 + 8 + 9 tokens
    s = {k: v["reserved_bytes"] for k, v in t["schemes"].items()}
    assert s["contiguous_max_length"] == 3 * 32 * 256                    # every sequence reserves max_seq_len = 32
    assert s["contiguous_growing"] == 3 * 9 * 256                        # padded to the longest, 9
    assert s["paged_4"] == (2 + 2 + 3) * 4 * 256                         # ceil(5/4) + ceil(8/4) + ceil(9/4) blocks of 4 tokens
    assert abs(t["schemes"]["paged_4"]["reserved_over_live"] - 28 / 22) < 1e-12


def test_block_size_one_reserves_exactly_what_is_live():
    t = memory_table(CFG, [3, 17, 4, 4], [1], 4)
    assert t["schemes"]["paged_1"]["reserved_over_live"] == 1.0


def test_snapshot_lengths_are_seeded_and_within_range():
    a = snapshot_lengths(40, (32, 128), (16, 128), 3)
    assert a == snapshot_lengths(40, (32, 128), (16, 128), 3) != snapshot_lengths(40, (32, 128), (16, 128), 4)
    assert all(32 <= n < 128 + 128 for n in a)
