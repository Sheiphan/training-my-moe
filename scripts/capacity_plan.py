#!/usr/bin/env python
"""How many replicas for this load, from a measured curve? (inference spec task 23, Requirement 13.1; journal 064)

    # a sweep written by scripts/load_test.py sweep
    uv run python scripts/capacity_plan.py --curve runs/infer_bench/capacity/sweep.json --slo-ttft 2.0 --slo-tpot 0.12 \\
        --users 3000 --think-s 20 --utilization-cap 0.7 --spare 1

    # a curve from scripts/bench_engine.py (in-process engine, not HTTP): say which system's points to read
    uv run python scripts/capacity_plan.py --curve runs/infer_bench/engine/ours_task3.json --system engine --target-rps 30 ...

The arithmetic is `qwenmoe/infer/capacity.py` (read its docstring first); this is only the command line. The answer is always
labelled ESTIMATED unless `--validated-rps` says a load test of the whole fleet sustained at least the target. It exits 2, with
the reason, when the curve cannot support the question (the lowest measured rate already breaks the SLO, or the request mix
differs and `--allow-rescale` was not given) rather than printing a number.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qwenmoe.infer.bench import SLO
from qwenmoe.infer.capacity import Curve, ExtrapolationError, RequestMix, plan


def load_curve(path: Path, system: str | None, curve_mix: RequestMix | None) -> Curve:
    d = json.loads(path.read_text())
    if d.get("scenario") == "sweep":                                # written by load_test.py: rows carry the percentiles directly
        mix = curve_mix or RequestMix(d["mix"]["mean_prompt_tokens"], d["mix"]["mean_output_tokens"])
        rows = [{"offered_rps": p["offered_rps"], "ttft_p99_s": p["ttft_p99_s"], "tpot_p99_s": p["tpot_p99_s"], "e2e_mean_s": p["e2e_mean_s"],
                 "n": p["n"], "rejected_fraction": p["rejected_fraction"]}
                for p in d["points"] if "ttft_p99_s" in p and "tpot_p99_s" in p]
        return Curve.from_rows(rows, mix, f"{path} (HTTP sweep, {d['environment'].get('device')})", d["engine"]["max_num_seqs"])
    if system is None:
        raise SystemExit("this looks like a bench_engine.py file: give --system (baseline | static | engine) and --curve-mix PROMPT OUTPUT")
    if curve_mix is None:
        raise SystemExit("a bench_engine.py file does not record the mix as numbers: give --curve-mix PROMPT OUTPUT")
    return Curve.from_bench_json(d, system, curve_mix, f"{path} (in-process, system={system})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--curve", type=Path, required=True)
    p.add_argument("--system", default=None)
    p.add_argument("--curve-mix", type=float, nargs=2, metavar=("PROMPT", "OUTPUT"), default=None, help="mean tokens the curve was measured on")
    p.add_argument("--slo-ttft", type=float, required=True, help="p99 time-to-first-token bound, seconds")
    p.add_argument("--slo-tpot", type=float, required=True, help="p99 time-per-output-token bound, seconds")
    p.add_argument("--mix", type=float, nargs=2, metavar=("PROMPT", "OUTPUT"), default=None, help="mean tokens of the traffic to plan for (default: the curve's)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--target-rps", type=float)
    g.add_argument("--users", type=float)
    p.add_argument("--think-s", type=float, default=0.0, help="seconds a user waits between requests (with --users)")
    p.add_argument("--utilization-cap", type=float, default=0.7)
    p.add_argument("--spare", type=int, default=1)
    p.add_argument("--allow-rescale", action="store_true")
    p.add_argument("--validated-rps", type=float, default=None)
    args = p.parse_args(argv)
    curve = load_curve(args.curve, args.system, RequestMix(*args.curve_mix) if args.curve_mix else None)
    mix = RequestMix(*args.mix) if args.mix else curve.mix
    try:
        result = plan(curve, SLO(args.slo_ttft, args.slo_tpot), mix, target_rps=args.target_rps, users=args.users, think_time_s=args.think_s,
                      utilization_cap=args.utilization_cap, spare_replicas=args.spare, allow_rescale=args.allow_rescale,
                      validated_rps=args.validated_rps)
    except ExtrapolationError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(result.render())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
