"""Capacity arithmetic (inference spec task 23, Requirement 13.1; math doc 064).

The oracle is a curve built by hand, small enough that every answer is worked on paper in the test (the expression is written
out, not a remembered constant). The things worth pinning are the *refusals*: a calculator that always returns a number is
the one that gets a fleet sized wrong.
"""
import math

import pytest

from qwenmoe.infer.bench import SLO
from qwenmoe.infer.capacity import (Curve, CurvePoint, ExtrapolationError, RequestMix, plan, sustainable_rate, users_to_rps)

MIX = RequestMix(64, 48)
# offered rps, p99 TTFT, p99 TPOT, mean e2e, n requests behind the p99s
ROWS = [(1, 0.2, 0.04, 2.0, 200), (2, 0.3, 0.05, 2.2, 200), (4, 0.9, 0.06, 2.8, 200), (6, 4.0, 0.09, 9.0, 200), (8, 20.0, 0.20, 30.0, 200)]
SLO_ = SLO(ttft_s=1.0, tpot_s=0.08)


def curve(rows=ROWS, mix=MIX, max_num_seqs=None):
    return Curve.from_rows([dict(offered_rps=r, ttft_p99_s=a, tpot_p99_s=b, e2e_mean_s=c, n=n) for r, a, b, c, n in rows], mix, "hand-built", max_num_seqs)


# ---- the sustainable rate -------------------------------------------------------------------------------------------

def test_the_sustainable_rate_is_the_last_point_inside_and_the_knee_is_not_interpolated():
    s = sustainable_rate(curve(), SLO_)
    assert s.status == "knee_found"
    assert s.rate_rps == 4                         # p99 TTFT 0.9 <= 1.0 and p99 TPOT 0.06 <= 0.08 at 4 req/s
    assert s.upper_bound_rps == 6                  # 4.0 s > 1.0 s and 0.09 s > 0.08 s at 6 req/s: both bounds are broken, both are named
    assert "TTFT 4s > 1s" in s.why_outside and "TPOT 0.09s > 0.08s" in s.why_outside


def test_a_point_that_comes_back_inside_after_a_violation_is_ignored():
    rows = ROWS[:3] + [(6, 4.0, 0.09, 9.0, 200), (8, 0.5, 0.05, 3.0, 200)]       # the 8 req/s point looks fine: a measurement problem
    assert sustainable_rate(curve(rows), SLO_).rate_rps == 4


def test_a_tpot_violation_alone_ends_the_run_and_is_named():
    rows = [(1, 0.2, 0.04, 2.0, 200), (2, 0.3, 0.09, 2.2, 200)]
    s = sustainable_rate(curve(rows), SLO_)
    assert (s.rate_rps, s.upper_bound_rps) == (1, 2)
    assert "TPOT" in s.why_outside and "TTFT" not in s.why_outside


def test_a_curve_that_never_leaves_the_slo_gives_a_lower_bound_not_a_knee():
    s = sustainable_rate(curve(), SLO(ttft_s=100.0, tpot_s=1.0))
    assert s.status == "never_left_slo" and s.rate_rps == 8 and s.upper_bound_rps is None
    p = plan(curve(), SLO(ttft_s=100.0, tpot_s=1.0), MIX, target_rps=10)
    assert any("lower bound" in w and "knee was not reached" in w for w in p.warnings)


def test_a_point_that_sheds_load_is_outside_the_slo_even_with_good_latency():
    rows = [dict(offered_rps=1, ttft_p99_s=.2, tpot_p99_s=.04, e2e_mean_s=2.0, n=200),
            dict(offered_rps=2, ttft_p99_s=.2, tpot_p99_s=.04, e2e_mean_s=2.0, n=200, rejected_fraction=0.05)]
    s = sustainable_rate(Curve.from_rows(rows, MIX, "x"), SLO_)
    assert s.rate_rps == 1 and "rejected" in s.why_outside


def test_no_point_inside_refuses_instead_of_extrapolating_downward():
    tight = SLO(ttft_s=0.1, tpot_s=0.08)
    assert sustainable_rate(curve(), tight).status == "no_point_inside"
    with pytest.raises(ExtrapolationError, match="lowest measured rate"):
        plan(curve(), tight, MIX, target_rps=5)


def test_the_slo_bound_is_inclusive():
    rows = [(1, 1.0, 0.08, 2.0, 200), (2, 1.0001, 0.08, 2.0, 200)]
    assert sustainable_rate(curve(rows), SLO_).rate_rps == 1


# ---- the plan: every number worked by hand -----------------------------------------------------------------------------

def test_replicas_for_a_request_rate():
    p = plan(curve(), SLO_, MIX, target_rps=30, utilization_cap=0.7, spare_replicas=1)
    per = 0.7 * 4                                                   # planned rate per replica: 2.8
    assert p.per_replica_rps == pytest.approx(per)
    assert p.replicas == math.ceil(30 / per) + 1 == 12              # ceil(10.714) = 11, plus the spare
    assert p.label == "estimated"
    assert p.in_flight_per_replica == pytest.approx(per * 2.8)      # Little's law with the mean e2e at 4 req/s


def test_replicas_for_concurrent_users_use_the_response_time_law():
    p = plan(curve(), SLO_, MIX, users=3000, think_time_s=20.0, utilization_cap=0.7, spare_replicas=1)
    lam = 3000 / (20.0 + 2.8)                                       # N / (Z + R) with R the mean e2e at the operating point
    assert p.target_rps == pytest.approx(lam)
    assert p.replicas == math.ceil(lam / (0.7 * 4)) + 1 == 48
    assert users_to_rps(3000, 20.0, 2.8) == pytest.approx(lam)


def test_the_replica_count_rounds_up_and_an_exact_fit_does_not_add_one():
    assert plan(curve(), SLO_, MIX, target_rps=2.8, spare_replicas=0).replicas == 1      # 2.8 / 2.8 = 1 exactly
    assert plan(curve(), SLO_, MIX, target_rps=2.81, spare_replicas=0).replicas == 2
    assert plan(curve(), SLO_, MIX, target_rps=2.8, spare_replicas=3).replicas == 4


def test_more_headroom_never_needs_fewer_replicas():
    counts = [plan(curve(), SLO_, MIX, target_rps=30, utilization_cap=u, spare_replicas=0).replicas for u in (1.0, 0.8, 0.6, 0.4)]
    assert counts == sorted(counts) and counts[0] == math.ceil(30 / 4) == 8


def test_the_per_replica_rate_never_exceeds_the_highest_measured_rate():
    for u in (1.0, 0.5):
        p = plan(curve(), SLO(ttft_s=100.0, tpot_s=1.0), MIX, target_rps=100, utilization_cap=u)
        assert p.per_replica_rps <= curve().max_rate


def test_the_plan_says_estimated_unless_a_load_test_of_that_size_backs_it():
    assert plan(curve(), SLO_, MIX, target_rps=30, validated_rps=30).label == "validated"
    p = plan(curve(), SLO_, MIX, target_rps=30, validated_rps=12)
    assert p.label == "estimated" and any("still an estimate" in w for w in p.warnings)


def test_the_rendering_lists_the_arithmetic_and_every_assumption():
    p = plan(curve(), SLO_, MIX, target_rps=30)
    text = p.render()
    assert text.startswith("PLAN (ESTIMATED): 12 replicas")
    assert "ceil(30 / 2.8) = 11" in text and "+ 1 spare" in text and "L = lambda W" in text
    assert len(p.assumptions) >= 6 and all(a in text for a in p.assumptions)
    assert any("not interpolated" in a for a in p.assumptions)


# ---- the mix -------------------------------------------------------------------------------------------------------------

def test_a_different_mix_is_refused_unless_a_rescale_is_asked_for():
    other = RequestMix(64, 96)
    with pytest.raises(ExtrapolationError, match="Re-measure"):
        plan(curve(), SLO_, other, target_rps=10)
    p = plan(curve(), SLO_, other, target_rps=10, allow_rescale=True, spare_replicas=0, utilization_cap=1.0)
    assert p.sustainable.rate_rps == 4                              # the measurement itself is untouched ...
    assert p.per_replica_rps == pytest.approx(4 * 48 / 96)          # ... the planned rate is converted by output tokens: 2 req/s
    assert p.replicas == math.ceil(10 / 2) == 5
    assert any(a.startswith("RESCALED") for a in p.assumptions)


def test_a_mix_within_tolerance_is_the_same_mix():
    assert plan(curve(), SLO_, RequestMix(70, 50), target_rps=10).replicas > 0          # +9% and +4%
    with pytest.raises(ExtrapolationError):
        plan(curve(), SLO_, RequestMix(64, 60), target_rps=10)                           # +25% output


# ---- warnings that keep an estimate honest -----------------------------------------------------------------------------

def test_a_p99_from_few_requests_is_flagged():
    rows = [(1, .2, .04, 2.0, 50), (2, .3, .05, 2.2, 50), (4, .9, .06, 2.8, 50), (6, 4.0, .09, 9.0, 50)]
    assert any("fewer than" in w and "maxima" in w for w in plan(curve(rows), SLO_, MIX, target_rps=5).warnings)
    assert not any("maxima" in w for w in plan(curve(), SLO_, MIX, target_rps=5).warnings)


def test_a_plan_that_needs_more_in_flight_than_the_batch_allows_is_flagged():
    assert any("max_num_seqs" in w for w in plan(curve(max_num_seqs=4), SLO_, MIX, target_rps=30, utilization_cap=1.0).warnings)   # 4 x 2.8 = 11.2 > 4
    assert not any("max_num_seqs" in w for w in plan(curve(max_num_seqs=16), SLO_, MIX, target_rps=30).warnings)                    # 2.8 x 2.8 = 7.84


# ---- inputs ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [dict(), dict(target_rps=1, users=1), dict(target_rps=1, utilization_cap=0), dict(target_rps=1, utilization_cap=1.2),
                                dict(target_rps=1, spare_replicas=-1), dict(users=10, think_time_s=-1)])
def test_bad_plan_inputs_are_rejected(kw):
    with pytest.raises(ValueError):
        plan(curve(), SLO_, MIX, **kw)


def test_bad_curves_are_rejected():
    with pytest.raises(ValueError, match="at least two"):
        curve(ROWS[:1])
    with pytest.raises(ValueError, match="strictly increasing"):
        curve([ROWS[1], ROWS[0]])
    with pytest.raises(ValueError, match="strictly increasing"):
        curve([ROWS[0], ROWS[0]])
    with pytest.raises(ValueError, match="positive"):
        curve([(1, 0.0, 0.04, 2.0, 200), (2, 0.3, 0.05, 2.2, 200)])
    with pytest.raises(ValueError):
        RequestMix(0, 10)


def test_a_bench_engine_file_is_read_per_system():
    def pt(rate, system, ttft):
        return {"rate": rate, "system": system, "summary": {"offered_requests_per_s": rate * 0.98, "n_measured": 55,
                                                          "ttft_s": {"p99": ttft}, "tpot_s": {"p99": 0.05}, "e2e_s": {"mean": 2.0}}, "info": {}}
    d = {"engine_config": {"max_num_seqs": 16}, "points": [pt(1, "baseline", 9.0), pt(1, "engine", 0.3), pt(2, "engine", 0.5), pt(2, "baseline", 20.0)]}
    c = Curve.from_bench_json(d, "engine", MIX, "file")
    assert [p.offered_rps for p in c.points] == [0.98, 1.96] and [p.ttft_p99_s for p in c.points] == [0.3, 0.5]
    assert c.max_num_seqs == 16 and c.points[0].n_requests == 55
    with pytest.raises(ValueError, match="no points"):
        Curve.from_bench_json(d, "nonesuch", MIX, "file")
