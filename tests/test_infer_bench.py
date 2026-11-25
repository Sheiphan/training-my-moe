"""Tests for `qwenmoe/infer/bench.py` and the `generate()` backend.
Spec: inference-engineering task 3, Requirements 1.4 and 1.6.

The arithmetic is checked on hand-built records, and the driver on a fake
clock, so no test depends on how fast this machine is."""
import json

import pytest
import torch

from qwenmoe.config import ModelConfig
from qwenmoe.infer.backends import GenerateBackend
from qwenmoe.infer.bench import (
    SLO,
    BackendResult,
    FakeClock,
    RequestRecord,
    percentile,
    percentile_is_resolved,
    read_jsonl,
    run_workload,
    summarize,
    write_jsonl,
)
from qwenmoe.infer.workload import Distribution, RequestSpec, Workload
from qwenmoe.model.generate import generate
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.tokenizer.char import CharTokenizer


# ---- percentile -----------------------------------------------------------------

def test_percentile_by_hand():
    v = [1, 2, 3, 4, 5]
    assert percentile(v, 0) == 1
    assert percentile(v, 50) == 3
    assert percentile(v, 100) == 5
    # h = (5-1)*0.95 = 3.8 -> 4 + 0.8*(5-4)
    assert percentile(v, 95) == pytest.approx(4.8)
    # h = 4*0.99 = 3.96 -> 4 + 0.96
    assert percentile(v, 99) == pytest.approx(4.96)
    assert percentile([10, 20], 50) == 15


def test_percentile_ignores_input_order_and_single_value():
    assert percentile([5, 1, 4, 2, 3], 50) == 3
    assert percentile([7], 99) == 7


def test_percentile_matches_numpy_on_random_data():
    import numpy as np

    rng = torch.Generator().manual_seed(0)
    v = torch.rand(137, generator=rng).tolist()
    for q in (1, 25, 50, 90, 95, 99, 99.9):
        assert percentile(v, q) == pytest.approx(float(np.percentile(v, q)))


@pytest.mark.parametrize("args", [([], 50), ([1, 2], -1), ([1, 2], 101)])
def test_percentile_rejects_bad_input(args):
    with pytest.raises(ValueError):
        percentile(*args)


def test_percentile_resolution_thresholds():
    assert percentile_is_resolved(20, 95) and not percentile_is_resolved(19, 95)
    assert percentile_is_resolved(100, 99) and not percentile_is_resolved(99, 99)
    assert percentile_is_resolved(2, 50) and not percentile_is_resolved(1, 50)


# ---- records -----------------------------------------------------------------------

def _rec(i, arrival, start, tokens, finish, warmup=False, error=None):
    return RequestRecord(i, warmup, arrival, start, finish, list(tokens), 10, len(tokens), error)


def test_record_metrics_by_hand():
    r = _rec(0, arrival=0.0, start=0.0, tokens=[1.0, 1.5, 2.0], finish=2.0)
    assert r.ttft_s == 1.0
    assert r.tpot_s == pytest.approx((2.0 - 1.0) / 2)
    assert r.itl_s == [0.5, 0.5]
    assert r.e2e_s == 2.0 and r.queue_s == 0.0


def test_ttft_includes_time_spent_waiting_in_line():
    # arrived at 1.0, but the server only started at 4.0; first token at 4.5
    r = _rec(1, arrival=1.0, start=4.0, tokens=[4.5, 5.0], finish=5.0)
    assert r.queue_s == 3.0
    assert r.ttft_s == 3.5


def test_single_token_request_has_a_ttft_but_no_tpot():
    r = _rec(0, 0.0, 0.0, [0.4], 0.4)
    assert r.ttft_s == 0.4 and r.tpot_s is None and r.itl_s == []


def test_request_without_token_times_reports_missing_not_a_guess():
    r = _rec(0, 0.0, 0.0, [], 1.0)
    assert r.ttft_s is None and r.tpot_s is None and r.e2e_s == 1.0


# ---- summary, throughput, goodput -----------------------------------------------------

def _four():
    # (arrival, start, tokens, finish); the window is 0 -> 10, so 4 requests / 10 s = 0.4 req/s
    return [
        _rec(0, 0.0, 0.0, [0.5, 1.0, 1.5], 1.5),     # ttft 0.5  tpot 0.5   good
        _rec(1, 2.0, 2.0, [2.4, 2.8, 3.2], 3.2),     # ttft 0.4  tpot 0.4   good
        _rec(2, 4.0, 4.0, [4.2, 4.4, 4.6], 4.6),     # ttft 0.2  tpot 0.2   good
        _rec(3, 5.0, 6.0, [9.0, 9.5, 10.0], 10.0),   # ttft 4.0  tpot 0.5   BAD on TTFT
    ]


def test_summary_throughput_goodput_and_percentiles():
    s = summarize(_four(), SLO(ttft_s=1.0, tpot_s=0.6))
    assert s["n_measured"] == 4 and s["n_failed"] == 0
    assert s["window_s"] == 10.0
    assert s["requests_per_s"] == pytest.approx(0.4)
    assert s["output_tokens_per_s"] == pytest.approx(12 / 10)
    # arrivals 0, 2, 4, 5: three gaps over a span of 5 s -> 0.6 offered, against 0.4 completed per window
    assert s["offered_requests_per_s"] == pytest.approx(0.6)
    # busy time 1.5 + 1.2 + 0.6 + 4.0 = 7.3 s of a 10 s window
    assert s["utilization"] == pytest.approx(0.73)
    assert s["good_requests"] == 3
    assert s["good_fraction"] == pytest.approx(0.75)
    assert s["goodput_requests_per_s"] == pytest.approx(0.3)
    # ttfts are [0.5, 0.4, 0.2, 4.0]; sorted [0.2, 0.4, 0.5, 4.0]
    assert s["ttft_s"]["p50"] == pytest.approx(0.45)             # midway between 0.4 and 0.5
    assert s["ttft_s"]["p99"] == pytest.approx(0.5 + 0.97 * 3.5)  # h = 3*0.99 = 2.97
    assert s["ttft_s"]["mean"] == pytest.approx(5.1 / 4)
    assert s["ttft_s"]["max"] == 4.0
    assert s["ttft_s"]["p99_resolved"] is False                   # 4 samples


def test_the_mean_hides_what_the_percentile_shows():
    # 99 requests with TTFT 0.1 s and one with 10 s: the mean is (9.9 + 10)/100 = 0.199 s, yet one user in a hundred waited 10 s
    recs = [_rec(i, i, i, [i + 0.1], i + 0.1) for i in range(99)] + [_rec(99, 99, 99, [109.0], 109.0)]
    s = summarize(recs)
    assert s["ttft_s"]["mean"] == pytest.approx((99 * 0.1 + 10.0) / 100)
    assert s["ttft_s"]["p50"] == pytest.approx(0.1)
    assert s["ttft_s"]["max"] == pytest.approx(10.0)
    assert s["ttft_s"]["p99_resolved"] is True


def test_warmup_requests_are_excluded_and_failures_are_counted():
    recs = _four()
    recs[0].warmup = True
    recs[1].error = "RuntimeError: boom"
    s = summarize(recs, SLO(1.0, 0.6))
    assert s["n_measured"] == 3 and s["n_failed"] == 1
    assert s["ttft_s"]["n"] == 2
    assert s["window_s"] == 10.0 - 4.0                              # first measured ok arrival is 4.0
    assert s["good_requests"] == 1                                  # request 2 good, request 3 bad, request 1 failed


def test_slo_judges_a_single_token_request_on_ttft_alone():
    assert SLO(1.0, 0.1).is_good(_rec(0, 0, 0, [0.5], 0.5))
    assert not SLO(0.4, 0.1).is_good(_rec(0, 0, 0, [0.5], 0.5))


def test_summary_of_nothing_measured_does_not_crash():
    assert summarize([]) == {"n_measured": 0, "n_failed": 0}


# ---- the driver, on a fake clock ---------------------------------------------------------

class _FixedService:
    """Takes `ttft` to the first token, then `tpot` per further token."""
    name, flags = "fake", {}

    def __init__(self, ttft, tpot, tokens=3):
        self.ttft, self.tpot, self.tokens = ttft, tpot, tokens

    def run(self, spec, clock):
        t0 = clock.now()
        times = [t0 + self.ttft + k * self.tpot for k in range(self.tokens)]
        clock.advance(times[-1] - t0)
        return BackendResult(times, spec.prompt_len, self.tokens)


def _poisson(n=6, rate=1.0, warmup=0):
    return Workload(arrival="poisson", rate_rps=rate, prompt_len=Distribution.constant(8),
                    output_len=Distribution.constant(3), n_requests=n, warmup_requests=warmup, seed=3)


def test_open_loop_arrivals_do_not_depend_on_how_long_requests_take():
    wl = _poisson()
    fast = run_workload(wl, _FixedService(0.01, 0.01), FakeClock())
    slow = run_workload(wl, _FixedService(30.0, 5.0), FakeClock())
    assert [r.arrival_s for r in fast] == [r.arrival_s for r in slow] == [s.arrival_s for s in wl.sample()]


def test_a_busy_server_makes_the_next_request_wait_and_ttft_counts_the_wait():
    wl = _poisson(n=5, rate=10.0)             # ~0.1 s apart
    recs = run_workload(wl, _FixedService(ttft=2.0, tpot=0.0, tokens=1), FakeClock())   # 2 s each
    for prev, cur in zip(recs, recs[1:]):
        assert cur.start_s == pytest.approx(max(cur.arrival_s, prev.finish_s))
        assert cur.start_s >= cur.arrival_s
    assert recs[-1].queue_s > 6.0             # four predecessors x 2 s, minus < 0.5 s of arrivals
    assert recs[-1].ttft_s == pytest.approx(recs[-1].queue_s + 2.0)


def test_an_idle_server_waits_for_the_next_arrival():
    wl = _poisson(n=3, rate=0.1)              # ~10 s apart, service is instant
    recs = run_workload(wl, _FixedService(0.01, 0.0, tokens=1), FakeClock())
    assert all(r.queue_s == 0.0 for r in recs)
    assert all(r.start_s == r.arrival_s for r in recs)


def test_closed_loop_sends_the_next_request_when_the_last_one_returns():
    wl = Workload(arrival="closed", concurrency=1, prompt_len=Distribution.constant(8),
                  output_len=Distribution.constant(3), n_requests=4)
    recs = run_workload(wl, _FixedService(1.0, 0.5, tokens=3), FakeClock())
    assert recs[0].arrival_s == 0.0
    for prev, cur in zip(recs, recs[1:]):
        assert cur.arrival_s == prev.finish_s and cur.queue_s == 0.0
    assert all(r.e2e_s == pytest.approx(2.0) for r in recs)       # 1.0 + 2 * 0.5


def test_closed_loop_with_more_than_one_client_is_refused_by_this_driver():
    wl = Workload(arrival="closed", concurrency=4, prompt_len=Distribution.constant(8),
                  output_len=Distribution.constant(3), n_requests=4)
    with pytest.raises(ValueError, match="one request at a time"):
        run_workload(wl, _FixedService(1.0, 0.5), FakeClock())


def test_warmup_flag_and_backend_errors_are_recorded():
    class Flaky(_FixedService):
        def run(self, spec, clock):
            if spec.request_id == 2:
                raise RuntimeError("out of memory")
            return super().run(spec, clock)

    recs = run_workload(_poisson(n=4, warmup=2), Flaky(0.1, 0.1), FakeClock())
    assert [r.warmup for r in recs] == [True, True, False, False]
    assert recs[2].error == "RuntimeError: out of memory" and recs[2].token_times_s == []
    assert recs[3].error is None


# ---- the file ------------------------------------------------------------------------------

def test_jsonl_round_trip(tmp_path):
    recs = _four()
    summary = summarize(recs, SLO(1.0, 0.6))
    write_jsonl(tmp_path / "r.jsonl", {"device": "cpu", "torch": "x"}, recs, summary)
    lines = (tmp_path / "r.jsonl").read_text().splitlines()
    assert [json.loads(line)["type"] for line in lines] == ["header"] + ["request"] * 4 + ["summary"]
    header, requests, back = read_jsonl(tmp_path / "r.jsonl")
    assert header == {"device": "cpu", "torch": "x"}
    assert [r["request_id"] for r in requests] == [0, 1, 2, 3]
    assert requests[3]["ttft_s"] == 4.0 and requests[3]["queue_s"] == 1.0
    assert back == summary


# ---- the generate() backend -------------------------------------------------------------------

def _tiny(max_seq_len=40):
    tok = CharTokenizer()
    tok.train("abcdefghijklmnopqrstuvwxyz ")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=32,
                      n_routed_experts=4, n_shared_experts=1, top_k=2, max_seq_len=max_seq_len)
    torch.manual_seed(0)
    return QwenMoEModel(cfg), tok


def _backend(use_kv_cache, per_token_timing=True, max_seq_len=40):
    model, tok = _tiny(max_seq_len)
    corpus = tok.encode("the quick brown fox jumps over the lazy dog " * 20)
    return GenerateBackend(model, tok, corpus, "cpu", use_kv_cache=use_kv_cache,
                           per_token_timing=per_token_timing), tok, corpus


@pytest.mark.parametrize("use_kv_cache", [False, True])
def test_backend_reports_one_timestamp_per_generated_token(use_kv_cache):
    backend, _, _ = _backend(use_kv_cache)
    clock = FakeClock()
    res = backend.run(RequestSpec(0, None, prompt_len=10, output_len=7, shares_prefix=False, prompt_seed=1), clock)
    assert res.prompt_tokens == 10 and res.output_tokens == 7 and len(res.token_times) == 7


def test_backend_stops_at_the_models_context_like_generate_does():
    backend, _, _ = _backend(True, max_seq_len=16)
    res = backend.run(RequestSpec(0, None, prompt_len=12, output_len=50, shares_prefix=False, prompt_seed=1), FakeClock())
    assert res.output_tokens == 4 and len(res.token_times) == 4            # 16 - 12


def test_backend_without_the_hook_gives_no_token_times_but_the_same_count():
    backend, _, _ = _backend(True, per_token_timing=False, max_seq_len=16)
    res = backend.run(RequestSpec(0, None, 12, 50, False, 1), FakeClock())
    assert res.token_times == [] and res.output_tokens == 4


def test_backend_leaves_no_hook_behind():
    backend, _, _ = _backend(False)
    backend.run(RequestSpec(0, None, 8, 3, False, 1), FakeClock())
    assert len(backend.model._forward_hooks) == 0


def test_backend_feeds_generate_the_exact_prompt_ids():
    """The wrapper must make `generate()` see the prepared ids, so the model
    does the same work as a direct `generate()` call on that prompt: the same
    number of forwards, and (greedy) the same tokens."""
    backend, tok, corpus = _backend(True)
    spec = RequestSpec(0, None, prompt_len=9, output_len=6, shares_prefix=False, prompt_seed=5)
    from qwenmoe.infer.workload import materialize_prompt

    ids = materialize_prompt(spec, corpus, 0)
    text = tok.decode(ids)
    assert tok.encode(text) == ids                                    # char-level round-trips, so a direct call is comparable
    direct = generate(backend.model, tok, text, max_new_tokens=6, temperature=0.0, device="cpu", use_kv_cache=True)

    seen = []
    handle = backend.model.register_forward_hook(lambda m, i, o: seen.append(i[0].shape))
    res = backend.run(spec, FakeClock())
    handle.remove()
    assert res.output_tokens == 6
    assert seen[0] == (1, 9)                                          # prefill saw exactly the 9 prompt ids
    assert all(s == (1, 1) for s in seen[1:])                         # then one token per step
    assert direct.startswith(text) and len(direct) == 9 + 6


def test_flags_record_what_was_run():
    backend, _, _ = _backend(True)
    f = backend.flags
    assert f["use_kv_cache"] is True and f["per_token_timing"] is True
    assert "torch.float32" in f["dtype"] and "greedy" in f["decoding"]
