"""Capacity planning from a measured curve (inference spec task 23, Requirement 13.1; journal 064, math doc 064).

The question "how many GPUs for N thousand users?" is arithmetic on three things you measured and three you chose.

  measured   a **curve**: for each offered request rate, the p99 TTFT and p99 TPOT (and the mean end-to-end time) that one
             replica delivered, on the request mix you will serve. This is `bench.py` output, one row per rate.
  chosen     an **SLO** (a p99 TTFT bound and a p99 TPOT bound), a **target** (requests per second, or N users who think for
             Z seconds between requests), and a **headroom** policy (run each replica at no more than `utilization_cap` of
             what it can sustain, and keep `spare_replicas` extra so losing one does not break the SLO).

The result is a replica count with every step written out as a line of text, and the word **estimated** on it, because the
curve was measured on one replica and the count assumes replicas add up. Nothing here runs a model.

**The sustainable rate.** Walk the curve from the lowest offered rate upward. A point is *inside* the SLO if both p99s are within
their bounds. The sustainable rate is the last point of the unbroken run of points inside it: the first point outside ends the
search, even if a later, noisier point is inside again, because a latency curve that comes back is a measurement problem, not a
better server. Three outcomes, and only the middle one is a knee:

  * `no_point_inside`  even the lowest offered rate violates the SLO: the curve says nothing about a feasible rate. Refuses.
  * `knee_found`       the sustainable rate is the last point inside, and the first point outside is the upper bound. The true
                       knee is somewhere in between and is **not interpolated**: a straight line between two p99s on either
                       side of a knee is invented data.
  * `never_left_slo`   every point is inside. The sustainable rate is *at least* the last point; it is not that point. The plan
                       uses the last point (conservative) and says the knee was not reached.

**It refuses to extrapolate.** A plan needs a curve measured on the request mix it will serve. A curve measured on different
lengths raises `ExtrapolationError` unless `allow_rescale=True`, which converts the rate by the ratio of output tokens per
request (assumption stated in the plan: cost per request is proportional to its output tokens, prefill ignored). The per-replica
number is never read off beyond the highest measured rate.

**What replicas hide.** `replicas = ceil(target / (utilization_cap * sustainable)) + spare` assumes replicas are independent
and identical, a router that adds no latency and splits load evenly, and a mix that does not change with scale. Each is listed in
`Plan.assumptions`. Validated means a load test at that scale; this module cannot know that, so the label is `estimated` unless
the caller passes `validated_rps`, a rate a real load test of the whole fleet sustained.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from qwenmoe.infer.bench import SLO, percentile_is_resolved


class ExtrapolationError(ValueError):
    """The curve does not cover what was asked, and the plan would have to guess."""


@dataclass(frozen=True)
class RequestMix:
    """The shape of a request. Two mixes are the same if their means agree within `tolerance` (a relative difference)."""

    mean_prompt_tokens: float
    mean_output_tokens: float

    def __post_init__(self) -> None:
        if self.mean_prompt_tokens <= 0 or self.mean_output_tokens <= 0:
            raise ValueError("a request mix needs positive mean prompt and output lengths")

    def matches(self, other: "RequestMix", tolerance: float = 0.15) -> bool:
        return (abs(self.mean_prompt_tokens - other.mean_prompt_tokens) <= tolerance * other.mean_prompt_tokens
                and abs(self.mean_output_tokens - other.mean_output_tokens) <= tolerance * other.mean_output_tokens)


@dataclass(frozen=True)
class CurvePoint:
    offered_rps: float            # the arrival rate that was realised, not the one the workload file asked for
    ttft_p99_s: float
    tpot_p99_s: float
    e2e_mean_s: float             # mean end-to-end time at this load: the W of Little's law
    n_requests: int = 0           # how many requests stand behind the p99s; 0 = unknown
    rejected_fraction: float = 0.0  # share of arrivals turned away with 429/503 (a point that sheds load is not "inside")

    @property
    def p99_resolved(self) -> bool:
        return self.n_requests > 0 and percentile_is_resolved(self.n_requests, 99)


@dataclass(frozen=True)
class Curve:
    """A measured latency curve for one replica. `source` says where the numbers came from (a file, a run) so the plan can cite it."""

    points: tuple[CurvePoint, ...]
    mix: RequestMix
    source: str
    max_num_seqs: int | None = None      # the replica's batch limit, to check that the in-flight count the plan implies fits

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ValueError("a curve needs at least two points: one point is a measurement, not a curve")
        rates = [p.offered_rps for p in self.points]
        if any(r <= 0 for r in rates) or any(b <= a for a, b in zip(rates, rates[1:])):
            raise ValueError(f"offered rates must be positive and strictly increasing, got {rates}")
        if any(p.ttft_p99_s <= 0 or p.tpot_p99_s <= 0 or p.e2e_mean_s <= 0 for p in self.points):
            raise ValueError("latencies must be positive")

    @property
    def max_rate(self) -> float:
        return self.points[-1].offered_rps

    @classmethod
    def from_rows(cls, rows: Sequence[dict], mix: RequestMix, source: str, max_num_seqs: int | None = None) -> "Curve":
        """Rows as the load test writes them: {"offered_rps", "ttft_p99_s", "tpot_p99_s", "e2e_mean_s", "n", "rejected_fraction"}."""
        pts = tuple(CurvePoint(r["offered_rps"], r["ttft_p99_s"], r["tpot_p99_s"], r["e2e_mean_s"], r.get("n", 0),
                               r.get("rejected_fraction", 0.0)) for r in rows)
        return cls(pts, mix, source, max_num_seqs)

    @classmethod
    def from_bench_json(cls, d: dict, system: str, mix: RequestMix, source: str) -> "Curve":
        """The file `scripts/bench_engine.py` writes: `points` with a `system` and a `summary` from `bench.summarize`."""
        rows = []
        for p in d["points"]:
            if p["system"] != system:
                continue
            s = p["summary"]
            rows.append({"offered_rps": s["offered_requests_per_s"], "ttft_p99_s": s["ttft_s"]["p99"], "tpot_p99_s": s["tpot_s"]["p99"],
                         "e2e_mean_s": s["e2e_s"]["mean"], "n": s["n_measured"]})
        if not rows:
            raise ValueError(f"no points for system {system!r} in this file")
        return cls.from_rows(rows, mix, source, d.get("engine_config", {}).get("max_num_seqs"))


@dataclass(frozen=True)
class Sustainable:
    status: str                         # no_point_inside | knee_found | never_left_slo
    rate_rps: float                     # 0.0 for no_point_inside
    point: CurvePoint | None            # the last point inside the SLO
    first_outside: CurvePoint | None    # None unless the knee was found
    why_outside: str = ""

    @property
    def upper_bound_rps(self) -> float | None:
        """The rate at which the SLO is known to be broken; the true knee is in (rate_rps, upper_bound_rps]. None if never seen."""
        return self.first_outside.offered_rps if self.first_outside else None


def _violation(p: CurvePoint, slo: SLO) -> str:
    why = []
    if p.ttft_p99_s > slo.ttft_s:
        why.append(f"p99 TTFT {p.ttft_p99_s:.3g}s > {slo.ttft_s:g}s")
    if p.tpot_p99_s > slo.tpot_s:
        why.append(f"p99 TPOT {p.tpot_p99_s:.3g}s > {slo.tpot_s:g}s")
    if p.rejected_fraction > 0:
        why.append(f"{p.rejected_fraction:.1%} of arrivals were rejected")
    return "; ".join(why)


def sustainable_rate(curve: Curve, slo: SLO) -> Sustainable:
    """The last point of the unbroken run, from the lowest rate, that is inside the SLO. See the module docstring."""
    inside: CurvePoint | None = None
    for p in curve.points:
        why = _violation(p, slo)
        if why:
            if inside is None:
                return Sustainable("no_point_inside", 0.0, None, p, why)
            return Sustainable("knee_found", inside.offered_rps, inside, p, why)
        inside = p
    return Sustainable("never_left_slo", inside.offered_rps, inside, None)


def users_to_rps(users: float, think_time_s: float, response_time_s: float) -> float:
    """The interactive response-time law: N users, each cycling think (Z) then wait (R), issue N / (Z + R) requests per second.
    It is Little's law applied to the cycle. R is the response time at the operating point, so it is a *measured* input."""
    if users <= 0 or think_time_s < 0 or response_time_s <= 0:
        raise ValueError("users > 0, think_time_s >= 0, response_time_s > 0 are required")
    return users / (think_time_s + response_time_s)


@dataclass
class Plan:
    replicas: int
    label: str                          # "estimated" or "validated"
    target_rps: float
    per_replica_rps: float              # what one replica is planned to carry (utilization_cap * sustainable)
    sustainable: Sustainable
    in_flight_per_replica: float        # Little's law: planned rate * mean e2e at the operating point
    arithmetic: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def render(self) -> str:
        out = [f"PLAN ({self.label.upper()}): {self.replicas} replicas for {self.target_rps:.4g} requests/s", "", "arithmetic:"]
        out += [f"  {line}" for line in self.arithmetic]
        out += ["", "assumptions:"] + [f"  - {a}" for a in self.assumptions]
        if self.warnings:
            out += ["", "warnings:"] + [f"  ! {w}" for w in self.warnings]
        return "\n".join(out)


def plan(curve: Curve, slo: SLO, mix: RequestMix, *, target_rps: float | None = None, users: float | None = None,
         think_time_s: float = 0.0, utilization_cap: float = 0.7, spare_replicas: int = 1, allow_rescale: bool = False,
         validated_rps: float | None = None, mix_tolerance: float = 0.15) -> Plan:
    """How many replicas of the measured one carry `target_rps` (or `users` thinking `think_time_s`) inside `slo`?"""
    if (target_rps is None) == (users is None):
        raise ValueError("give exactly one of target_rps and users")
    if not 0 < utilization_cap <= 1:
        raise ValueError(f"utilization_cap must be in (0, 1], got {utilization_cap}")
    if spare_replicas < 0:
        raise ValueError("spare_replicas must be >= 0")

    arithmetic: list[str] = []
    assumptions: list[str] = [
        f"the curve is {curve.source}: one replica, measured on a mix of {curve.mix.mean_prompt_tokens:g} prompt and "
        f"{curve.mix.mean_output_tokens:g} output tokens per request",
        "replicas are identical and independent: they share no cache, and a request that meets one replica's SLO meets any replica's",
        "the router adds no latency and balances load evenly (a real router does neither; measure it)",
        "the request mix and the arrival process (Poisson) do not change as the fleet grows",
        "the p99 of a point is the latency the SLO is judged on; the knee between two measured points is not interpolated",
    ]
    warnings: list[str] = []

    s = sustainable_rate(curve, slo)
    if s.status == "no_point_inside":
        raise ExtrapolationError(
            f"even the lowest measured rate ({curve.points[0].offered_rps:.3g} req/s) is outside the SLO ({s.why_outside}); "
            "the curve gives no sustainable rate, and a lower one would be extrapolation. Measure lower rates or relax the SLO.")
    rate = s.rate_rps
    arithmetic.append(f"sustainable rate = last point inside the SLO = {rate:.4g} req/s per replica ({s.status})")
    if s.status == "never_left_slo":
        warnings.append(f"the curve never left the SLO, so {rate:.4g} req/s is a lower bound on what one replica can do; "
                        f"the knee was not reached (highest measured rate {curve.max_rate:.4g} req/s). Measure higher rates to find it.")
    else:
        arithmetic.append(f"  the SLO is broken at {s.upper_bound_rps:.4g} req/s ({s.why_outside}); the knee lies between "
                          f"{rate:.4g} and {s.upper_bound_rps:.4g} and is not interpolated")
    if not s.point.p99_resolved:
        warnings.append(f"the p99s at the operating point stand on {s.point.n_requests or 'an unknown number of'} requests, fewer than "
                        "the 100 a p99 needs: they are maxima, read them as such")

    if not curve.mix.matches(mix, mix_tolerance):
        if not allow_rescale:
            raise ExtrapolationError(
                f"the curve was measured on {curve.mix.mean_prompt_tokens:g}/{curve.mix.mean_output_tokens:g} prompt/output tokens "
                f"but the plan is for {mix.mean_prompt_tokens:g}/{mix.mean_output_tokens:g}. Re-measure on the new mix, or pass "
                "allow_rescale=True to convert by output tokens per request (an assumption, stated in the plan).")
        factor = curve.mix.mean_output_tokens / mix.mean_output_tokens
        arithmetic.append(f"mix rescale: x{curve.mix.mean_output_tokens:g}/{mix.mean_output_tokens:g} = {factor:.4g} -> {rate * factor:.4g} req/s")
        assumptions.append("RESCALED: cost per request is taken as proportional to its output tokens (prefill cost and the "
                           "changed TTFT are ignored); the latency bounds were NOT re-measured on the new mix")
        rate *= factor

    if target_rps is None:
        w = s.point.e2e_mean_s
        target_rps = users_to_rps(users, think_time_s, w)
        arithmetic.append(f"target = users / (think + response) = {users:g} / ({think_time_s:g} + {w:.4g}) = {target_rps:.4g} req/s")
        assumptions.append(f"response time R = {w:.4g}s is the mean end-to-end time at the operating point; users do not abandon, "
                           f"and think time Z = {think_time_s:g}s is a stated input, not a measurement")
    else:
        arithmetic.append(f"target = {target_rps:.4g} req/s (given)")

    per_replica = utilization_cap * rate
    arithmetic.append(f"planned rate per replica = utilization_cap x sustainable = {utilization_cap:g} x {rate:.4g} = {per_replica:.4g} req/s")
    base = math.ceil(target_rps / per_replica - 1e-12)
    arithmetic.append(f"replicas to carry the target = ceil({target_rps:.4g} / {per_replica:.4g}) = {base}")
    n = base + spare_replicas
    arithmetic.append(f"+ {spare_replicas} spare (so one replica can be lost or drained without breaking the SLO) = {n}")
    assumptions.append(f"utilization_cap {utilization_cap:g}: each replica is planned to run below its knee, because a queue grows fast "
                       "near it and the measured curve has no points between the ones listed")

    in_flight = per_replica * s.point.e2e_mean_s
    arithmetic.append(f"in flight per replica (Little's law, L = lambda W) = {per_replica:.4g} x {s.point.e2e_mean_s:.4g} = {in_flight:.3g} requests")
    if curve.max_num_seqs is not None and in_flight > curve.max_num_seqs:
        warnings.append(f"{in_flight:.3g} requests in flight per replica exceeds max_num_seqs={curve.max_num_seqs}: the replica "
                        "would queue, and the curve (measured below that) no longer describes it")

    if validated_rps is not None:
        label = "validated" if validated_rps >= target_rps else "estimated"
        if label == "estimated":
            warnings.append(f"the load test sustained {validated_rps:.4g} req/s, below the target {target_rps:.4g}: still an estimate")
    else:
        label = "estimated"
    return Plan(n, label, target_rps, per_replica, s, in_flight, arithmetic, assumptions, warnings)
