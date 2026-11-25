"""Inference-engineering spec, task 1: `EngineConfig` and `ServeConfig`.

Every field is inert until the task that owns it lands, so these tests only
pin construction, validation, and a ledger that records which task wires
which field to a CLI flag -- the same discipline `test_train_script.py`
applies to `TrainConfig`, adapted to scripts that do not exist yet.
"""
import dataclasses

import pytest

from configs.presets import BASELINE, SMOKE_TEST
from qwenmoe.config import EngineConfig, ModelConfig, ServeConfig


def test_defaults_construct():
    EngineConfig()
    ServeConfig()


def test_engine_defaults_are_the_off_or_conservative_values():
    c = EngineConfig()
    assert c.chunked_prefill is False
    assert c.prefix_caching is False
    assert c.speculative == "off"
    assert c.weight_quant == "none"
    assert c.kv_quant == "none"
    assert c.moe_gather_threshold == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"block_size": 0},
        {"block_size": 3},          # not a power of two
        {"block_size": 12},
        {"num_blocks": 0},
        {"max_num_seqs": 0},
        {"max_num_batched_tokens": 0},
        {"block_headroom": -1},
        {"max_queue": 0},
        {"prefill_chunk_tokens": 0},
        {"prefill_chunk_tokens": 4096, "max_num_batched_tokens": 2048},
        {"num_draft_tokens": 0},
        {"quant_group_size": 1},
        {"quant_group_size": 63},   # odd: int4 pairs would not pack into whole bytes
        {"moe_gather_threshold": -1},
    ],
)
def test_engine_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        EngineConfig(**overrides)


@pytest.mark.parametrize("block_size", [1, 2, 4, 8, 16, 32, 64])
def test_engine_config_accepts_every_power_of_two_block_size(block_size):
    assert EngineConfig(block_size=block_size).block_size == block_size


@pytest.mark.parametrize(
    "overrides",
    [
        {"port": -1},
        {"port": 65536},
        {"request_timeout_s": 0},
        {"drain_grace_s": -1},
        {"retry_after_s": -1},
    ],
)
def test_serve_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        ServeConfig(**overrides)


def test_serve_config_accepts_port_zero_for_an_ephemeral_port():
    # The server tests (task 18) bind port 0 and read back the real port.
    assert ServeConfig(port=0).port == 0


def test_check_fits_accepts_a_pool_that_holds_one_full_sequence():
    # 256 blocks x 16 tokens = 4096 tokens >= BASELINE.max_seq_len (256)
    EngineConfig().check_fits(BASELINE)
    # exactly one sequence: boundary is inclusive
    EngineConfig(block_size=16, num_blocks=SMOKE_TEST.max_seq_len // 16).check_fits(SMOKE_TEST)


def test_check_fits_rejects_a_pool_smaller_than_one_sequence():
    too_small = EngineConfig(block_size=16, num_blocks=1)
    long_model = ModelConfig(vocab_size=10, d_model=8, n_heads=2, n_kv_heads=1, max_seq_len=1024)
    with pytest.raises(ValueError, match="not even one full-length"):
        too_small.check_fits(long_model)


# ---------------------------------------------------------------------------
# The wiring ledger.
#
# `scripts/train.py`'s `TrainConfig` has a test that fails when a field becomes
# unreachable from the CLI. The engine's scripts (`bench_infer.py`, `serve.py`)
# do not exist yet, so the same check cannot run. Until they do, every field
# is listed here with the task that wires it. Adding a field to either
# dataclass fails the test below, which forces the author to decide where it
# will get a flag. When a task adds its script, it deletes its rows from this
# ledger and adds a reachability test in the style of `test_train_script.py`.
# ---------------------------------------------------------------------------
ENGINE_FIELD_OWNER = {
    "block_size": "task 9",
    "num_blocks": "task 9",
    "max_num_seqs": "task 10",
    "max_num_batched_tokens": "task 10",
    "preemption": "task 10",
    "block_headroom": "task 10",
    "max_queue": "task 10",
    "chunked_prefill": "task 11",
    "prefill_chunk_tokens": "task 11",
    "prefix_caching": "task 12",
    "speculative": "task 14",
    "num_draft_tokens": "task 14",
    "weight_quant": "task 16",
    "quant_group_size": "task 16",
    "kv_quant": "task 16",
    "moe_gather_threshold": "task 17",
}
SERVE_FIELD_OWNER = {
    "host": "task 18",
    "port": "task 18",
    "request_timeout_s": "task 18",
    "drain_grace_s": "task 18",
    "retry_after_s": "task 18",
}


def test_every_engine_field_has_an_owning_task():
    fields = {f.name for f in dataclasses.fields(EngineConfig)}
    assert fields == set(ENGINE_FIELD_OWNER), (
        "EngineConfig fields and the wiring ledger disagree. Missing from the "
        f"ledger: {sorted(fields - set(ENGINE_FIELD_OWNER))}; stale in the "
        f"ledger: {sorted(set(ENGINE_FIELD_OWNER) - fields)}"
    )


def test_every_serve_field_has_an_owning_task():
    fields = {f.name for f in dataclasses.fields(ServeConfig)}
    assert fields == set(SERVE_FIELD_OWNER), (
        "ServeConfig fields and the wiring ledger disagree. Missing from the "
        f"ledger: {sorted(fields - set(SERVE_FIELD_OWNER))}; stale in the "
        f"ledger: {sorted(set(SERVE_FIELD_OWNER) - fields)}"
    )


def test_existing_configs_are_untouched():
    """The new dataclasses must not leak fields into the existing ones."""
    assert not any(f.name in ENGINE_FIELD_OWNER for f in dataclasses.fields(ModelConfig))
