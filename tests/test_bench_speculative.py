"""`scripts/bench_speculative.py` must keep running (a benchmark nobody runs rots): its two timed sections on a tiny model on the CPU,
with sizes small enough to finish in a few seconds. What they print is not asserted (timings), but the invariants they promise are:
greedy outputs identical with speculation on, the cost table well formed, and every number a number."""
import importlib.util
import math
import random
from pathlib import Path

from tests.test_infer_batch import TOK, model_for

_spec = importlib.util.spec_from_file_location("bench_speculative", Path(__file__).resolve().parents[1] / "scripts" / "bench_speculative.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def args(*extra):
    return bench.build_parser().parse_args(["--checkpoint", "x", "--batch-sizes", "1", "2", "--reps", "1", "--new-tokens", "8", "--prompt-len", "12",
                                            "--cost-reps", "2", "--max-k", "2", "--num-draft-tokens", "2", *extra])


def corpus():
    rng = random.Random(0)
    base = [rng.randrange(TOK.vocab_size) for _ in range(40)]
    return base * 6                                                    # repetitive, so the n-gram drafter finds matches


def test_workloads_are_reproducible_and_the_quote_workload_repeats_its_passage():
    a = bench.make_prompts(corpus(), "quote", 3, 12, random.Random(1))
    assert a == bench.make_prompts(corpus(), "quote", 3, 12, random.Random(1))
    for p in a:
        assert len(p) == 6 + (3 * 6) // 5 and p[:3] == p[6:9]          # a 6-token passage, then its first 3/5 (3 tokens) again
    assert all(len(p) == 12 for p in bench.make_prompts(corpus(), "fresh", 4, 12, random.Random(1)))


def test_verifycost_reports_a_ratio_for_every_batch_size_and_draft_length():
    out = bench.verifycost(model_for(), corpus(), args(), "cpu", 32)
    assert [r["B"] for r in out["rows"]] == [1, 2]
    for r in out["rows"]:
        assert r["decode_ms"] > 0 and set(r["ratio"]) == {1, 2}
        assert all(math.isfinite(v) and v > 0 for v in r["ratio"].values())


def test_endtoend_runs_every_cell_and_greedy_output_is_unchanged():
    out = bench.endtoend(model_for(), corpus(), args(), "cpu", 32, ["ngram"])
    assert len(out["points"]) == 1 * 2 * 2 * 2                          # drafters x workloads x modes x batch sizes
    for pt in out["points"]:
        assert pt["off_tok_per_s"] > 0 and pt["on_tok_per_s"] > 0 and math.isfinite(pt["speedup"])
        assert 0 <= pt["spec"]["draft_row_fraction"] <= 1
        if pt["mode"] == "greedy":
            assert pt["identical_runs"] == "1/1" and pt["requests_differing"] == 0
    assert any(pt["spec"]["drafted"] > 0 for pt in out["points"]), "the repetitive corpus should give the drafter something to propose"
