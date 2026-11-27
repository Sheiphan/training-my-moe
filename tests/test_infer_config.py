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
        {"socket_timeout_s": 0},
        {"stall_timeout_s": 0},
        {"stall_timeout_s": -1.0},
        {"send_buffer_bytes": 0},
    ],
)
def test_serve_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        ServeConfig(**overrides)


def test_the_task_23_serve_knobs_default_to_the_task_18_behaviour():
    d = ServeConfig()
    assert (d.socket_timeout_s, d.stall_timeout_s, d.send_buffer_bytes) == (60.0, None, None)      # 60 s was the hard-coded timeout; no watchdog; OS buffers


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
}
SERVE_FIELD_OWNER = {
}
WIRED_BY_SERVE = {"host", "port", "request_timeout_s", "drain_grace_s", "retry_after_s",
                  "socket_timeout_s", "stall_timeout_s", "send_buffer_bytes"}      # tasks 18 and 23: scripts/serve.py


# Fields a script already exposes: the reachability test below reads them from the parser itself, so a new
# `EngineConfig` field that `scripts/bench_engine.py` forgets to expose fails there.
WIRED_BY_BENCH_ENGINE = {"block_size", "num_blocks", "max_num_seqs", "max_num_batched_tokens", "preemption", "block_headroom",
                         "max_queue", "chunked_prefill", "prefill_chunk_tokens", "prefix_caching", "speculative",
                         "num_draft_tokens", "weight_quant", "quant_group_size", "kv_quant", "moe_gather_threshold"}


def test_the_fields_tasks_9_and_10_own_are_reachable_from_bench_engine():
    from scripts.bench_engine import build_parser, engine_config

    dests = {a.dest for a in build_parser()._actions}
    assert WIRED_BY_BENCH_ENGINE <= dests, sorted(WIRED_BY_BENCH_ENGINE - dests)
    args = build_parser().parse_args(["--checkpoint", "x", "--block-size", "8", "--num-blocks", "99", "--max-num-seqs", "3",
                                      "--max-num-batched-tokens", "4096", "--block-headroom", "2", "--max-queue", "7",
                                      "--chunked-prefill", "--prefill-chunk-tokens", "64", "--prefix-caching",
                                      "--speculative", "ngram", "--num-draft-tokens", "3",
                                      "--weight-quant", "int4", "--quant-group-size", "32", "--kv-quant", "int8",
                                      "--moe-gather-threshold", "12"])
    cfg = engine_config(args)
    assert (cfg.block_size, cfg.num_blocks, cfg.max_num_seqs, cfg.max_num_batched_tokens, cfg.block_headroom, cfg.max_queue) == (8, 99, 3, 4096, 2, 7)
    assert (cfg.chunked_prefill, cfg.prefill_chunk_tokens, cfg.prefix_caching) == (True, 64, True)
    assert (cfg.speculative, cfg.num_draft_tokens) == ("ngram", 3)
    assert (cfg.weight_quant, cfg.quant_group_size, cfg.kv_quant) == ("int4", 32, "int8")
    assert cfg.moe_gather_threshold == 12


def test_every_engine_field_has_an_owning_task():
    fields = {f.name for f in dataclasses.fields(EngineConfig)}
    assert fields == set(ENGINE_FIELD_OWNER) | WIRED_BY_BENCH_ENGINE, (
        "EngineConfig fields and the wiring ledger disagree. Missing from the "
        f"ledger: {sorted(fields - set(ENGINE_FIELD_OWNER) - WIRED_BY_BENCH_ENGINE)}; stale in the "
        f"ledger: {sorted(set(ENGINE_FIELD_OWNER) - fields)}"
    )


def test_every_serve_field_has_an_owning_task():
    fields = {f.name for f in dataclasses.fields(ServeConfig)}
    assert fields == set(SERVE_FIELD_OWNER) | WIRED_BY_SERVE, (
        "ServeConfig fields and the wiring ledger disagree. Missing from the "
        f"ledger: {sorted(fields - set(SERVE_FIELD_OWNER) - WIRED_BY_SERVE)}; stale in the "
        f"ledger: {sorted(set(SERVE_FIELD_OWNER) - fields)}"
    )


def test_the_serve_fields_are_reachable_from_serve_py_and_reach_the_server():
    from scripts.serve import build_parser, serve_config

    dests = {a.dest for a in build_parser()._actions}
    assert WIRED_BY_SERVE <= dests, sorted(WIRED_BY_SERVE - dests)
    sc = serve_config(build_parser().parse_args(["--checkpoint", "x", "--host", "0.0.0.0", "--port", "9", "--request-timeout-s", "7.5",
                                                 "--drain-grace-s", "2", "--retry-after-s", "5",
                                                 "--socket-timeout-s", "9", "--stall-timeout-s", "30", "--send-buffer-bytes", "4096"]))
    assert (sc.host, sc.port, sc.request_timeout_s, sc.drain_grace_s, sc.retry_after_s) == ("0.0.0.0", 9, 7.5, 2.0, 5)
    assert (sc.socket_timeout_s, sc.stall_timeout_s, sc.send_buffer_bytes) == (9.0, 30.0, 4096)
    assert serve_config(build_parser().parse_args(["--checkpoint", "x"])) == ServeConfig()     # no flag: the defaults, unchanged
    # and every engine knob is available to the server too (one flag set, shared with the benchmarks)
    assert WIRED_BY_BENCH_ENGINE <= dests


def test_existing_configs_are_untouched():
    """The new dataclasses must not leak fields into the existing ones."""
    assert not any(f.name in ENGINE_FIELD_OWNER for f in dataclasses.fields(ModelConfig))
