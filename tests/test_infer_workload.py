"""Tests for `qwenmoe/infer/workload.py`. Spec: inference-engineering task 3,
Requirement 1.5."""
import random

import pytest

from qwenmoe.infer.workload import Distribution, RequestSpec, Workload, materialize_prompt


def _wl(**kw):
    base = dict(
        arrival="poisson", rate_rps=2.0,
        prompt_len=Distribution("uniform", 10, 50), output_len=Distribution("lognormal", 3.0, 0.5, lo=1, hi=100),
        n_requests=200, seed=7,
    )
    base.update(kw)
    return Workload(**base)


# ---- Distribution -----------------------------------------------------------

def test_constant_is_constant():
    d = Distribution.constant(64)
    assert {d.sample(random.Random(i)) for i in range(20)} == {64}


def test_uniform_stays_inside_its_bounds_and_hits_both_ends():
    d = Distribution("uniform", 3, 6)
    rng = random.Random(0)
    seen = {d.sample(rng) for _ in range(500)}
    assert seen == {3, 4, 5, 6}


def test_lognormal_is_clipped_into_lo_hi():
    d = Distribution("lognormal", 4.0, 2.0, lo=5, hi=40)
    rng = random.Random(1)
    xs = [d.sample(rng) for _ in range(2000)]
    assert min(xs) == 5 and max(xs) == 40  # sigma=2 is wide enough to hit both clips


def test_lognormal_with_zero_sigma_is_exp_of_the_mean():
    # exp(3) = 20.0855 -> round -> 20
    assert Distribution("lognormal", 3.0, 0.0).sample(random.Random(0)) == 20


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kind="zipf", a=1.0),
        dict(kind="constant", a=1.0, lo=0),
        dict(kind="constant", a=1.0, lo=5, hi=4),
        dict(kind="uniform", a=5.0, b=4.0),
        dict(kind="lognormal", a=1.0, b=-0.1),
    ],
)
def test_distribution_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        Distribution(**kwargs)


# ---- Workload validation -----------------------------------------------------

@pytest.mark.parametrize(
    "overrides",
    [
        dict(rate_rps=None),
        dict(rate_rps=0.0),
        dict(concurrency=2),                              # poisson takes no concurrency
        dict(arrival="closed", rate_rps=None),            # closed needs concurrency
        dict(arrival="closed", rate_rps=1.0, concurrency=1),  # closed takes no rate
        dict(arrival="burst"),
        dict(n_requests=0),
        dict(warmup_requests=200),                        # must leave at least one measured request
        dict(warmup_requests=-1),
        dict(shared_prefix_frac=1.5),
        dict(shared_prefix_frac=0.5, shared_prefix_len=0),
        dict(shared_prefix_len=-1),
    ],
)
def test_workload_rejects_invalid(overrides):
    with pytest.raises(ValueError):
        _wl(**overrides)


# ---- sampling ----------------------------------------------------------------

def test_sampling_is_deterministic_given_the_seed():
    assert _wl().sample() == _wl().sample()
    assert _wl(seed=8).sample() != _wl().sample()


def test_poisson_arrivals_increase_and_have_the_right_mean_gap():
    specs = _wl(n_requests=5000, rate_rps=4.0).sample()
    t = [s.arrival_s for s in specs]
    assert all(b > a for a, b in zip(t, t[1:]))
    mean_gap = t[-1] / len(t)
    # E[gap] = 1/rate = 0.25 s; the standard error of 5000 exponential gaps is 0.25/sqrt(5000) = 0.0035
    assert abs(mean_gap - 0.25) < 5 * 0.0035


def test_changing_the_length_distribution_does_not_move_the_arrivals():
    a = _wl().sample()
    b = _wl(prompt_len=Distribution.constant(33), output_len=Distribution.constant(9)).sample()
    assert [s.arrival_s for s in a] == [s.arrival_s for s in b]
    assert [s.prompt_len for s in a] != [s.prompt_len for s in b]


def test_closed_loop_has_no_schedule():
    specs = _wl(arrival="closed", rate_rps=None, concurrency=1).sample()
    assert all(s.arrival_s is None for s in specs)


def test_shared_prefix_fraction_and_minimum_length():
    wl = _wl(n_requests=4000, shared_prefix_frac=0.25, shared_prefix_len=40,
             prompt_len=Distribution("uniform", 10, 50))
    specs = wl.sample()
    frac = sum(s.shares_prefix for s in specs) / len(specs)
    # Binomial(4000, 0.25): sd of the fraction = sqrt(0.25*0.75/4000) = 0.0068
    assert abs(frac - 0.25) < 5 * 0.0068
    assert all(s.prompt_len >= 41 for s in specs if s.shares_prefix)   # a private token beyond the prefix
    assert min(s.prompt_len for s in specs if not s.shares_prefix) < 41  # others keep the raw draw


def test_json_round_trip_is_exact(tmp_path):
    wl = _wl(shared_prefix_frac=0.1, shared_prefix_len=8, warmup_requests=3, name="rt")
    assert Workload.from_json(wl.to_json()) == wl
    wl.save(tmp_path / "w.json")
    loaded = Workload.load(tmp_path / "w.json")
    assert loaded == wl and loaded.sample() == wl.sample()


# ---- prompt content -----------------------------------------------------------

CORPUS = list(range(1000, 3000))


def test_materialize_gives_exactly_the_requested_length_from_the_corpus():
    spec = RequestSpec(0, None, prompt_len=37, output_len=5, shares_prefix=False, prompt_seed=123)
    ids = materialize_prompt(spec, CORPUS, shared_prefix_len=0)
    assert len(ids) == 37
    start = CORPUS.index(ids[0])
    assert ids == CORPUS[start : start + 37]              # a contiguous window of real tokens
    assert ids == materialize_prompt(spec, CORPUS, 0)     # deterministic


def test_shared_prefix_requests_start_with_identical_tokens_and_differ_after():
    a = RequestSpec(0, None, 30, 5, True, prompt_seed=1)
    b = RequestSpec(1, None, 30, 5, True, prompt_seed=2)
    pa, pb = materialize_prompt(a, CORPUS, 12), materialize_prompt(b, CORPUS, 12)
    assert len(pa) == len(pb) == 30
    assert pa[:12] == pb[:12] == CORPUS[:12]
    assert pa[12:] != pb[12:]


def test_materialize_rejects_a_prompt_with_no_private_part():
    with pytest.raises(ValueError):
        materialize_prompt(RequestSpec(0, None, 12, 5, True, 1), CORPUS, 12)


def test_materialize_rejects_a_corpus_that_is_too_short():
    with pytest.raises(ValueError):
        materialize_prompt(RequestSpec(0, None, 50, 5, False, 1), list(range(10)), 0)
