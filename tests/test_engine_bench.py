"""The drivers that replay a workload against the engine and against a static-batching server (inference spec task 10)."""
import pytest

from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import FakeClock, summarize
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.engine_bench import run_engine_workload, run_static_batch_workload
from qwenmoe.infer.paged_cache import BlockPool
from qwenmoe.infer.workload import Distribution, Workload
from tests.test_engine import StubRunner
from tests.test_infer_batch import TOK, model_for

MODEL_IDS = list(range(2, TOK.vocab_size)) * 20                          # ids the tiny real model can embed

CORPUS = list(range(16)) * 40                                           # token ids the stub understands (vocab 16)


class TickingStub(StubRunner):
    """Each forward takes one second on the fake clock."""

    def __init__(self, clock):
        super().__init__()
        self.clock = clock

    def prefill(self, reqs):
        out = super().prefill(reqs)
        self.clock.advance(1.0)
        return out

    def decode(self, reqs):
        out = super().decode(reqs)
        self.clock.advance(1.0)
        return out


def engine(max_seqs=4, queue=128):
    clock = FakeClock()
    c = EngineConfig(block_size=4, num_blocks=64, max_num_seqs=max_seqs, max_num_batched_tokens=32, prefill_chunk_tokens=32,
                     block_headroom=0, max_queue=queue)
    return Engine(TickingStub(clock), BlockPool(64, 4), c, 32, clock)


def workload(**kw):
    base = dict(arrival="poisson", rate_rps=0.7, concurrency=None, prompt_len=Distribution.constant(5),
                output_len=Distribution("uniform", 2, 6), n_requests=12, warmup_requests=2, seed=3)
    return Workload(**{**base, **kw})


def test_open_loop_every_request_finishes_with_its_tokens_and_its_scheduled_arrival():
    w = workload()
    eng = engine()
    records, info = run_engine_workload(w, eng, CORPUS)
    specs = w.sample()
    assert [r.request_id for r in records] == list(range(12)) and all(r.error is None for r in records)
    for rec, spec in zip(records, specs):
        assert rec.arrival_s == spec.arrival_s                             # the scheduled time, not when the loop noticed it
        assert rec.output_tokens == spec.output_len == len(rec.token_times_s) and rec.prompt_tokens == 5
        assert rec.arrival_s <= rec.start_s <= rec.token_times_s[0] <= rec.finish_s
        assert rec.token_times_s == sorted(rec.token_times_s)
    assert [r.warmup for r in records] == [True, True] + [False] * 10
    assert info["iterations"] == len(eng.stats) > 0 and info["preemptions"] == 0
    assert eng.pool.n_used == 0 and summarize(records)["n_measured"] == 10


def test_a_burst_is_served_concurrently_not_one_after_another():
    w = workload(rate_rps=1000.0, n_requests=8, warmup_requests=0, output_len=Distribution.constant(5))
    records, info = run_engine_workload(w, engine(max_seqs=8), CORPUS)
    first_token_times = {round(r.token_times_s[0], 6) for r in records}
    # the iteration budget (32 tokens, 5 per prompt) admits at most 6 prompts at once, so 8 requests start in 3 or fewer
    # distinct iterations; one at a time they would need 8
    assert len(first_token_times) <= 3
    assert info["mean_running"] > 3                                         # a one-at-a-time server would show 1


def test_closed_loop_keeps_exactly_the_requested_concurrency():
    w = workload(arrival="closed", rate_rps=None, concurrency=3, n_requests=9, warmup_requests=0)
    eng = engine(max_seqs=8)
    records, _ = run_engine_workload(w, eng, CORPUS)
    assert len(records) == 9 and all(r.error is None for r in records)
    assert max(s["running"] + s["waiting"] for s in eng.stats) <= 3
    assert max(s["running"] + s["waiting"] for s in eng.stats) == 3


def test_a_full_queue_is_recorded_as_a_failed_request_not_a_crash():
    w = workload(rate_rps=1000.0, n_requests=6, warmup_requests=0)
    records, _ = run_engine_workload(w, engine(max_seqs=1, queue=2), CORPUS)
    failed = [r for r in records if r.error]
    assert failed and all("QueueFull" in r.error for r in failed) and len(records) == 6


# ---- the static-batching server -----------------------------------------------------------------------------------

class TickClock(FakeClock):
    """Every reading is 0.5 later than the last, so token times are distinct and increasing."""

    def now(self):
        self._t += 0.5
        return self._t


def test_static_server_batches_what_has_arrived_returns_together_and_counts_wasted_slots():
    model = model_for("gqa_rope")
    w = workload(rate_rps=1000.0, n_requests=6, warmup_requests=0, prompt_len=Distribution("uniform", 3, 9),
                 output_len=Distribution("uniform", 2, 7), seed=5)
    specs = w.sample()
    records, info = run_static_batch_workload(w, model, MODEL_IDS, TickClock(), "cpu", max_batch=4)
    assert info["batches"] == 2 and info["mean_batch_size"] == 3.0          # a burst: 4 arrive first, then the 2 that were left
    assert sorted(r.request_id for r in records) == list(range(6))
    for first, rows in ((0, records[:4]), (1, records[4:])):
        assert len({r.finish_s for r in rows}) == 1                         # a static batch returns every response together
        assert len({r.start_s for r in rows}) == 1
    for rec, spec in zip(records, specs):
        n = min(spec.output_len, model.config.max_seq_len - spec.prompt_len)
        assert rec.output_tokens == n == len(rec.token_times_s) and rec.token_times_s == sorted(rec.token_times_s)
        assert rec.start_s >= rec.arrival_s and rec.finish_s >= rec.token_times_s[-1]
    # slots: prefill B*W computed; every row's real tokens = prompt + (limit - 1) decode feeds
    real = sum(s.prompt_len + s.output_len - 1 for s in specs)
    assert info["slots_real"] == real and info["slots_computed"] > real
    assert info["slot_waste_fraction"] == pytest.approx(1 - real / info["slots_computed"])


def test_a_request_that_arrives_during_a_static_batch_waits_for_all_of_it():
    model = model_for("gqa_rope")
    w = workload(rate_rps=0.7, n_requests=4, warmup_requests=0, output_len=Distribution.constant(6), seed=9)
    records, _ = run_static_batch_workload(w, model, MODEL_IDS, TickClock(), "cpu", max_batch=2)
    for a, b in zip(records, records[1:]):
        if b.start_s < a.finish_s:                                          # b started before a's batch returned: they shared a batch
            assert b.start_s == a.start_s
        else:
            assert b.start_s >= a.finish_s


def test_the_static_server_is_open_loop_only():
    with pytest.raises(ValueError):
        run_static_batch_workload(workload(arrival="closed", rate_rps=None, concurrency=2), model_for(), CORPUS, FakeClock(), "cpu", 2)
