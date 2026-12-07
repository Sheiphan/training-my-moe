"""MoE inference behaviour (inference spec task 17, Requirement 9).

  * the gather expert path equals `dispatch_batched` (to float tolerance, tokens exactly), is chosen only strictly below its threshold,
    and with the threshold at 0 (the default) nothing changes;
  * `RoutingRecorder` counts what the router chose: equal to a brute-force count from the explicit trace path;
  * the statistics are hand-worked: the uniform-routing prediction is exact (by enumeration), so is its spread;
  * the expert-parallel model reproduces a case worked by hand, and every result is labelled estimated.
"""
import itertools
import math

import pytest
import torch

import qwenmoe.model.moe as moe_module
from qwenmoe.config import EngineConfig
from qwenmoe.infer import budget, ep_model, moe_stats
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.quant import quantize_model
from qwenmoe.infer.request import SamplingParams
from qwenmoe.model.moe import dispatch_batched, dispatch_gather, score_and_select
from tests.test_infer_batch import PROMPTS, TOK, model_for

N_NEW = 10


# ---- the gather path --------------------------------------------------------------------------------------------

def routed(moe, x):
    idx, w, _ = score_and_select(moe.router(x), moe.balancer, moe.top_k, moe.router_scoring)
    return idx, w


@pytest.mark.parametrize("name", ["gqa_rope", "gqa_rope_qknorm_sigmoid"])
@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 17])
def test_gather_equals_batched_dispatch(name, T):
    torch.manual_seed(T)
    moe = model_for(name).blocks[0].moe
    x = torch.randn(T, moe.router.gate.in_features)
    idx, w = routed(moe, x)
    with torch.no_grad():
        a = dispatch_batched(x, idx, w, moe.routed_experts, moe.activation)
        b = dispatch_gather(x, idx, w, moe.routed_experts, moe.activation)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), float((a - b).abs().max())


@pytest.mark.parametrize("activation", ["swiglu", "geglu", "gelu"])
def test_gather_handles_every_expert_activation(activation):
    torch.manual_seed(0)
    moe = model_for("gqa_rope", activation=activation).blocks[0].moe
    x = torch.randn(6, moe.router.gate.in_features)
    idx, w = routed(moe, x)
    with torch.no_grad():
        assert torch.allclose(dispatch_batched(x, idx, w, moe.routed_experts, activation),
                              dispatch_gather(x, idx, w, moe.routed_experts, activation), atol=1e-5)


def test_gather_when_every_token_picks_the_same_experts_and_when_all_pairs_are_distinct():
    torch.manual_seed(0)
    moe = model_for("gqa_rope").blocks[0].moe
    x = torch.randn(4, moe.router.gate.in_features)
    same = torch.tensor([[1, 3]] * 4)                                  # four tokens, one expert pair: each expert is read for all four
    wts = torch.rand(4, 2)
    distinct = torch.tensor([[0, 1]])                                  # one token: no weight copy is needed
    with torch.no_grad():
        for idx, weights, xx in ((same, wts, x), (distinct, wts[:1], x[:1])):
            assert torch.allclose(dispatch_batched(xx, idx, weights, moe.routed_experts, moe.activation),
                                  dispatch_gather(xx, idx, weights, moe.routed_experts, moe.activation), atol=1e-5)
        used = dispatch_gather(x, same, wts, moe.routed_experts, moe.activation)
    assert bool((used != 0).any())


def test_gather_does_not_depend_on_the_order_of_a_tokens_experts():
    torch.manual_seed(0)
    moe = model_for("gqa_rope").blocks[0].moe
    x = torch.randn(3, moe.router.gate.in_features)
    idx = torch.tensor([[0, 2], [3, 1], [2, 0]])
    w = torch.rand(3, 2)
    with torch.no_grad():
        a = dispatch_gather(x, idx, w, moe.routed_experts, moe.activation)
        b = dispatch_gather(x, idx.flip(1), w.flip(1), moe.routed_experts, moe.activation)
    assert torch.allclose(a, b, atol=1e-6)


def test_gather_works_on_quantized_experts():
    """`QuantLinear.weight` is the dequantized matrix, which is what `_stack_expert_weights` reads."""
    model = model_for("gqa_rope")
    q, _ = quantize_model(model, 8, 16)
    moe = q.blocks[0].moe
    x = torch.randn(5, 32)
    idx, w = routed(moe, x)
    with torch.no_grad():
        assert torch.allclose(dispatch_batched(x, idx, w, moe.routed_experts, moe.activation),
                              dispatch_gather(x, idx, w, moe.routed_experts, moe.activation), atol=1e-5)


class Spy:
    def __init__(self, monkeypatch):
        self.gather = self.batched = 0
        real_g, real_b = moe_module.dispatch_gather, moe_module.dispatch_batched

        def g(*a, **k):
            self.gather += 1
            return real_g(*a, **k)

        def b(*a, **k):
            self.batched += 1
            return real_b(*a, **k)
        monkeypatch.setattr(moe_module, "dispatch_gather", g)
        monkeypatch.setattr(moe_module, "dispatch_batched", b)


@pytest.mark.parametrize("threshold,T,expect_gather", [(0, 1, False), (0, 4, False), (5, 4, True), (5, 5, False), (5, 6, False), (2, 1, True), (1, 1, False)])
def test_the_threshold_is_strictly_below(monkeypatch, threshold, T, expect_gather):
    moe = model_for("gqa_rope").blocks[0].moe
    moe.gather_threshold = threshold
    spy = Spy(monkeypatch)
    with torch.no_grad():
        moe(torch.randn(1, T, 32))
    assert (spy.gather, spy.batched) == ((1, 0) if expect_gather else (0, 1))


def test_default_is_off_and_the_runner_does_not_even_look_for_layers():
    model = model_for("gqa_rope")
    assert all(b.moe.gather_threshold == 0 for b in model.blocks)
    eng = Engine.from_model(model, EngineConfig(block_size=4, num_blocks=64, max_num_batched_tokens=32, prefill_chunk_tokens=32))
    assert eng.runner._moe_layers == [] and eng.runner.moe_gather_threshold == 0


def run(model, config, prompts=PROMPTS[:5]):
    eng = Engine.from_model(model, config)
    reqs = [eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=N_NEW)) for p in prompts]
    eng.run_until_idle()
    return [r.output_ids for r in reqs], eng


def cfg(model, **kw):
    cap = model.config.max_seq_len
    kw.setdefault("prefill_chunk_tokens", cap)
    return EngineConfig(block_size=4, num_blocks=64, max_num_seqs=4, max_num_batched_tokens=cap, **kw)


@pytest.mark.parametrize("name", ["gqa_rope", "gqa_alibi", "gqa_rope_qknorm_sigmoid", "mla"])
def test_greedy_output_is_the_same_with_the_gather_path(name, monkeypatch):
    model = model_for(name)
    base, _ = run(model, cfg(model))
    spy = Spy(monkeypatch)
    got, _ = run(model, cfg(model, moe_gather_threshold=9))
    assert got == base
    assert spy.gather > 0, "the gather path never ran, so the equality says nothing"
    assert spy.batched > 0, "prefill rows are wider than the threshold and must still use the grid"


def test_the_gather_path_with_chunking_prefix_caching_speculation_and_preemption(monkeypatch):
    model = model_for("gqa_rope")
    base, _ = run(model, cfg(model))
    spy = Spy(monkeypatch)
    got, eng = run(model, cfg(model, moe_gather_threshold=9, chunked_prefill=True, prefill_chunk_tokens=5, prefix_caching=True,
                              speculative="ngram", num_draft_tokens=3))
    assert got == base and spy.gather > 0 and eng.pool.n_used == 0


def test_the_runner_restores_every_layers_threshold_even_when_the_forward_raises():
    model = model_for("gqa_rope")
    eng = Engine.from_model(model, cfg(model, moe_gather_threshold=7))
    assert all(b.moe.gather_threshold == 0 for b in model.blocks)
    original = model.forward

    def boom(*a, **k):
        assert all(b.moe.gather_threshold == 7 for b in model.blocks)          # set during the forward
        raise RuntimeError("boom")
    model.forward = boom
    eng.add_request(TOK.encode("hello"), SamplingParams(max_new_tokens=3))
    with pytest.raises(RuntimeError, match="boom"):
        eng.step()
    model.forward = original
    assert all(b.moe.gather_threshold == 0 for b in model.blocks)


def test_a_model_shared_by_two_runners_is_not_changed_by_one_of_them():
    model = model_for("gqa_rope")
    on = Engine.from_model(model, cfg(model, moe_gather_threshold=9))
    off = Engine.from_model(model, cfg(model))
    for eng in (on, off):
        eng.add_request(TOK.encode("hello"), SamplingParams(max_new_tokens=3))
        eng.run_until_idle()
    assert all(b.moe.gather_threshold == 0 for b in model.blocks)


# ---- the recorder -----------------------------------------------------------------------------------------------

def test_the_recorder_counts_match_the_traces_router_decisions():
    model = model_for("gqa_rope")
    ids = torch.tensor([[1, 5, 9, 3, 7, 2, 4, 8]])
    with torch.no_grad():
        _, bundle = model.forward_with_trace(ids)
        with moe_stats.RoutingRecorder(model) as rec:
            model(ids)
    assert len(rec.records) == len(bundle.layers) == 2
    for r, layer in zip(rec.records, bundle.layers):
        brute = [0] * model.config.n_routed_experts
        for row in layer.topk_indices.tolist():
            for e in row:
                brute[e] += 1
        assert r.counts == brute and r.tokens == 8 and sum(r.counts) == 8 * model.config.top_k


def test_the_recorder_counts_real_tokens_only_and_detaches_its_hooks():
    model = model_for("gqa_rope")
    with moe_stats.RoutingRecorder(model) as rec:
        with torch.no_grad():
            model(torch.tensor([[0, 0, 1, 2, 3], [4, 5, 6, 7, 8]]), token_mask=torch.tensor([[False, False, True, True, True]] * 2))
    assert {r.tokens for r in rec.records} == {6}                         # two rows of five positions, two padded in each: 3 + 3 real
    n = len(rec.records)
    with torch.no_grad():
        model(torch.tensor([[1, 2, 3]]))
    assert len(rec.records) == n, "a closed recorder must not record"


def test_a_dense_model_has_nothing_to_record():
    class Dense:  # a model with no `moe` attributes on its blocks
        blocks = [object()]
    with pytest.raises(ValueError, match="dense"):
        moe_stats.RoutingRecorder(Dense())


def test_the_engines_decode_steps_are_recorded_with_one_token_per_row():
    model = model_for("gqa_rope")
    eng = Engine.from_model(model, cfg(model))
    for p in PROMPTS[:3]:
        eng.add_request(TOK.encode(p), SamplingParams(max_new_tokens=6))
    with moe_stats.RoutingRecorder(model) as rec:
        eng.run_until_idle()
    summary = moe_stats.summarize(rec.records, model.config)
    assert 3 in summary and summary[3].forwards >= 2 * 4                  # three rows decoding together: 2 layers x several steps
    assert all(s.touched_mean >= model.config.top_k for s in summary.values())


# ---- the statistics, by hand --------------------------------------------------------------------------------------

def test_imbalance_factor_by_hand():
    assert moe_stats.imbalance_factor([2, 2, 2, 2]) == 1.0
    assert moe_stats.imbalance_factor([8, 0, 0, 0]) == 4.0                # one expert got everything: N
    assert moe_stats.imbalance_factor([3, 1, 0, 0]) == pytest.approx(3 / 1.0)     # max 3, mean 4/4 = 1
    assert moe_stats.imbalance_factor([0, 0]) == 1.0
    assert moe_stats.distinct_touched([3, 1, 0, 0]) == 2


@pytest.mark.parametrize("N,k,T", [(4, 2, 1), (4, 2, 2), (4, 2, 3), (5, 1, 3), (6, 3, 2)])
def test_the_uniform_prediction_is_exact_by_enumeration(N, k, T):
    """Mean and standard deviation of the distinct-expert count over every equally likely assignment of k-subsets to T tokens."""
    subsets = list(itertools.combinations(range(N), k))
    counts = [len(set().union(*[set(s) for s in combo])) for combo in itertools.product(subsets, repeat=T)]
    mean = sum(counts) / len(counts)
    var = sum((c - mean) ** 2 for c in counts) / len(counts)
    assert moe_stats.expected_touched_uniform(N, k, T) == pytest.approx(mean)
    assert moe_stats.binomial_sd_of_touched(N, k, T) == pytest.approx(math.sqrt(var))


@pytest.mark.parametrize("N,k,T", [(4, 2, 1), (4, 2, 2), (4, 2, 3), (6, 3, 2)])
def test_the_uniform_simulation_matches_enumeration(N, k, T):
    subsets = list(itertools.combinations(range(N), k))
    touched, imb = [], []
    for combo in itertools.product(subsets, repeat=T):
        loads = [0] * N
        for sub in combo:
            for e in sub:
                loads[e] += 1
        touched.append(sum(1 for l in loads if l))
        imb.append(moe_stats.imbalance_factor(loads))
    sim = moe_stats.simulate_uniform_routing(N, k, T, trials=40_000, seed=1)
    assert sim["touched"] == pytest.approx(sum(touched) / len(touched), abs=0.02)
    assert sim["imbalance"] == pytest.approx(sum(imb) / len(imb), abs=0.02)
    assert moe_stats.simulate_uniform_routing(N, k, T, trials=500, seed=3) == moe_stats.simulate_uniform_routing(N, k, T, trials=500, seed=3)


def test_even_a_uniform_router_gives_an_uneven_small_batch():
    sim = moe_stats.simulate_uniform_routing(8, 2, 8, trials=20_000, seed=0)
    assert sim["imbalance"] > 1.5                                      # 16 pairs over 8 experts: the busiest expert is well above the mean of 2
    assert moe_stats.simulate_uniform_routing(8, 2, 512, trials=2_000, seed=0)["imbalance"] < 1.2       # and it evens out with many tokens


def test_the_uniform_prediction_for_the_300m_model_by_hand():
    # N = 8, k = 2: T = 1 -> 8 * (1 - 6/8) = 2; T = 2 -> 8 * (1 - (3/4)^2) = 3.5; T = 8 -> 8 * (1 - (3/4)^8)
    assert moe_stats.expected_touched_uniform(8, 2, 1) == pytest.approx(2.0)
    assert moe_stats.expected_touched_uniform(8, 2, 2) == pytest.approx(3.5)
    assert moe_stats.expected_touched_uniform(8, 2, 8) == pytest.approx(8 * (1 - 0.75 ** 8))


def test_bytes_against_a_dense_model_of_equal_active_parameters():
    cfg_ = model_for("gqa_rope").config
    one = moe_stats.bytes_vs_dense(cfg_.top_k, cfg_, 4)
    assert one["ratio"] == pytest.approx(1.0)                              # one token touches top_k experts: exactly the dense-equal bytes
    many = moe_stats.bytes_vs_dense(cfg_.n_routed_experts, cfg_, 4)
    assert many["ratio"] > 1.0
    per = budget.params_per_routed_expert(cfg_) * 4
    assert many["moe_bytes"] - one["moe_bytes"] == pytest.approx(cfg_.n_layers * (cfg_.n_routed_experts - cfg_.top_k) * per)
    assert moe_stats.routed_expert_bytes_read(3, cfg_, 4) == cfg_.n_layers * 3 * per


def test_summarize_groups_by_tokens_and_averages():
    cfg_ = model_for("gqa_rope").config
    recs = [moe_stats.RouteRecord(0, 1, [1, 1, 0, 0]), moe_stats.RouteRecord(1, 1, [0, 1, 1, 0]),
            moe_stats.RouteRecord(0, 3, [2, 2, 2, 0]), moe_stats.RouteRecord(1, 3, [3, 3, 0, 0])]
    s = moe_stats.summarize(recs, cfg_)
    assert s[1].touched_mean == 2 and s[3].touched_mean == pytest.approx((3 + 2) / 2)
    assert s[1].imbalance_mean == pytest.approx(2.0)                        # max 1 over mean 2/4: 2.0 in both
    assert s[3].imbalance_mean == pytest.approx((2 / 1.5 + 3 / 1.5) / 2)
    assert s[3].per_layer_touched == {0: 3.0, 1: 2.0}
    assert moe_stats.aggregate_load(recs, 0) == [3, 3, 2, 0]


# ---- the expert-parallel model ---------------------------------------------------------------------------------------

def test_placement_and_loads_by_hand():
    assert ep_model.place_experts(8, 2) == [0, 0, 0, 0, 1, 1, 1, 1]
    assert ep_model.place_experts(8, 4) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert ep_model.device_loads([6, 2, 0, 0, 0, 0, 0, 0], 2) == [8, 0]
    assert ep_model.device_touched([6, 2, 0, 0, 0, 0, 1, 0], 2) == [2, 1]
    with pytest.raises(ValueError, match="divide"):
        ep_model.place_experts(8, 3)


def test_the_all_to_all_volume_by_hand():
    # 8 pairs, 1000-wide activations of 2 bytes, 2 devices: half the pairs cross: 8 * 1/2 * 1000 * 2 = 8000 bytes per direction
    assert ep_model.all_to_all_bytes_per_direction(8, 1000, 2, 2) == 8000
    assert ep_model.all_to_all_bytes_per_direction(8, 1000, 2, 1) == 0
    assert ep_model.all_to_all_bytes_per_direction(8, 1000, 2, 4) == 8 * 3 / 4 * 2000


KW = dict(top_k=2, d_model=1000, dtype_bytes=2, link_bandwidth=1e6, flops_per_pair=1e6, bytes_per_expert=1e6, mem_bandwidth=1e9,
          peak_flops=1e9, link_latency=0.001)


def test_the_straggler_case_worked_by_hand():
    """E = 8 experts on G = 2 devices; the step's 8 pairs all landed on experts 0 and 1 (6 and 2), so device 0 holds all of them.

      device loads [8, 0]            -> imbalance 8 / mean 4 = 2.0; touched [2, 0]
      dispatch per device            -> 8 * 1/2 * 2000 / 2 = 4000 bytes; time 4000 / 1e6 = 4 ms + 1 ms latency = 5 ms; two directions: 10 ms
      device 0's expert time         -> max(8 pairs * 1e6 / 1e9 = 8 ms,  2 experts * 1e6 / 1e9 = 2 ms) = 8 ms;  device 1: 0; step waits for 8 ms
      the same pairs spread evenly   -> 4 pairs per device: max(4 ms, 1 touched expert * 1 ms) = 4 ms
      straggler slowdown             -> 8 / 4 = 2.0;  layer time = 10 + 8 = 18 ms"""
    e = ep_model.estimate_layer([6, 2, 0, 0, 0, 0, 0, 0], n_devices=2, **KW)
    assert e.label == "estimated"
    assert e.device_load == [8, 0] and e.device_touched == [2, 0] and e.load_imbalance == 2.0 and e.pairs == 8
    assert e.bytes_per_direction_per_device == 4000
    assert e.t_comm == pytest.approx(0.010) and e.t_expert == pytest.approx(0.008) and e.t_expert_balanced == pytest.approx(0.004)
    assert e.straggler_slowdown == pytest.approx(2.0) and e.t_layer == pytest.approx(0.018)


def test_a_balanced_load_has_no_straggler_and_one_device_has_no_communication():
    even = ep_model.estimate_layer([1] * 8, n_devices=2, **KW)
    assert even.straggler_slowdown == pytest.approx(1.0) and even.load_imbalance == 1.0
    solo = ep_model.estimate_layer([6, 2, 0, 0, 0, 0, 0, 0], n_devices=1, **KW)
    assert solo.t_comm == 0 and solo.straggler_slowdown == pytest.approx(1.0)


def test_in_the_bandwidth_bound_regime_imbalance_is_about_experts_touched_not_tokens():
    """With a huge compute peak, a device's time is its touched experts' weight bytes: [4 pairs on expert 0, 4 on expert 4] puts one
    expert on each device (even), while [2, 2, 2, 2, 0, ...] puts four on device 0 and none on device 1."""
    kw = dict(KW, peak_flops=1e18)
    even = ep_model.estimate_layer([4, 0, 0, 0, 4, 0, 0, 0], n_devices=2, **kw)
    skew = ep_model.estimate_layer([2, 2, 2, 2, 0, 0, 0, 0], n_devices=2, **kw)
    assert even.straggler_slowdown == pytest.approx(1.0)
    assert skew.t_expert == pytest.approx(4e6 / 1e9) and skew.t_expert_balanced == pytest.approx(2e6 / 1e9)
    assert skew.straggler_slowdown == pytest.approx(2.0)


def test_the_model_refuses_nonsense():
    with pytest.raises(ValueError, match="positive"):
        ep_model.estimate_layer([1] * 8, n_devices=2, **dict(KW, link_bandwidth=0))
    with pytest.raises(ValueError, match="divide"):
        ep_model.estimate_layer([1] * 8, n_devices=3, **KW)


# ---- StackTimer (task 28, journal 069) -----------------------------------------------------------------------------

def test_stack_timer_counts_three_stacks_per_layer_and_the_bytes_they_copy():
    """Every MoE layer of every forward stacks three weight matrices (gate, up, down) of the experts it touched: calls are
    `3 * layers`, and the bytes are `sum over layers of touched * 3 * d_model * d_ff * 4` (fp32), worked from the routing counts."""
    model = model_for("gqa_rope")
    cfg = model.config
    ids = torch.tensor([[3, 5, 7, 11, 13, 2]])
    with moe_stats.StackTimer("cpu") as st, moe_stats.RoutingRecorder(model) as rec, torch.no_grad():
        model(ids)
    assert st.calls == 3 * cfg.n_layers
    touched = sum(moe_stats.distinct_touched(r.counts) for r in rec.records)
    assert st.bytes_copied == touched * 3 * cfg.d_model * cfg.d_ff * 4
    assert st.seconds > 0


def test_stack_timer_does_not_change_the_output_and_puts_the_function_back():
    model = model_for("gqa_rope")
    ids = torch.tensor([[3, 5, 7, 11, 13, 2]])
    original = moe_module._stack_expert_weights
    with torch.no_grad():
        want = model(ids)[0]
        with moe_stats.StackTimer("cpu"):
            assert moe_module._stack_expert_weights is not original
            got = model(ids)[0]
    assert moe_module._stack_expert_weights is original
    assert torch.equal(got, want)


def test_stack_timer_restores_the_function_when_the_body_raises():
    original = moe_module._stack_expert_weights
    with pytest.raises(RuntimeError, match="boom"):
        with moe_stats.StackTimer("cpu"):
            raise RuntimeError("boom")
    assert moe_module._stack_expert_weights is original


def test_stack_timer_counts_only_the_experts_a_decode_step_touches():
    """One token touches `top_k` experts per layer, so a one-token forward copies `top_k / n_routed_experts` of what a forward that
    touches every expert copies."""
    model = model_for("gqa_rope")
    cfg = model.config
    with moe_stats.StackTimer("cpu") as one, torch.no_grad():
        model(torch.tensor([[3]]))
    assert one.bytes_copied == cfg.n_layers * cfg.top_k * 3 * cfg.d_model * cfg.d_ff * 4
