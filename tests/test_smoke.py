"""The GPU smoke check (`qwenmoe/infer/smoke.py`, journal 065).

A check that cannot fail is worse than none: it is run on rented hardware and believed. So most tests here plant a fault and
require the check to find it, in the row it belongs to. The last ones run it on whatever accelerator this machine has, which
on a rented box is the CUDA GPU.
"""
import json

import pytest
import torch

from qwenmoe.infer import smoke
from qwenmoe.infer.engine import PagedRunner
from qwenmoe.infer.precision import to_inference
from qwenmoe.model.positional import RotaryEmbedding

QUIET = dict(log=lambda *_: None, serve=False)


def model(dtype="float32", device="cpu"):
    m, tok = smoke.tiny_model_and_tokenizer()
    return to_inference(m, device, dtype), tok


def rows(report):
    return {r["name"]: r for r in report["results"]}


def run(dtype="float32", device="cpu", **kw):
    m, tok = model(dtype, device)
    truth = None if dtype == "float32" else model("float32", device)[0]
    return smoke.run_smoke(m, tok, device, truth_model=truth, **{**QUIET, **kw})


# ---- a correct engine passes, and every feature is seen to run -----------------------------------------------------------

def test_float32_is_exact_in_every_configuration_and_each_feature_ran():
    report = run()
    assert report["passed"], report
    for name, row in rows(report).items():
        assert row["status"] == ("ran" if name == "int8 KV cache" else "ok"), (name, row)
        if row["status"] == "ok":
            assert row["matching"] == row["requests"]
        for feature in smoke.REQUIRED.get(name, ()):
            assert row["features"][feature] > 0, (name, feature)
    assert {"mtp speculation", "moe gather path", "tight pool (preemption)"} <= set(rows(report))


def test_half_precision_passes_with_its_errors_reported():
    report = run("bfloat16")
    assert report["passed"] and report["reference_error_logits"] > 0
    exact = [r for r in report["results"] if r["status"] != "ran"]
    assert all(r["engine_error"] <= smoke.ERROR_FACTOR * r["yardstick"] and r["yardstick"] >= report["reference_error_logits"] for r in exact)


def test_half_precision_needs_the_float32_yardstick():
    m, tok = model("bfloat16")
    with pytest.raises(ValueError, match="truth_model"):
        smoke.run_smoke(m, tok, "cpu", **QUIET)


# ---- planted faults ------------------------------------------------------------------------------------------------------

def corrupt(monkeypatch, method, change):
    original = getattr(PagedRunner, method)

    def broken(self, *a):
        return change(original(self, *a))

    monkeypatch.setattr(PagedRunner, method, broken)


def test_wrong_decode_logits_are_a_mismatch(monkeypatch):
    corrupt(monkeypatch, "decode", lambda out: out.roll(1, dims=-1))
    report = run()
    assert not report["passed"] and rows(report)["baseline"]["status"] == "MISMATCH"


def test_a_fault_in_the_verify_pass_only_fails_only_the_speculative_rows(monkeypatch):
    corrupt(monkeypatch, "verify", lambda out: out.roll(1, dims=-1))
    report = run()
    bad = {n for n, r in rows(report).items() if r["status"] == "MISMATCH"}
    assert bad == {"n-gram speculation", "chunked + prefix + n-gram + tight", "mtp speculation"}, rows(report)
    assert not report["passed"]


def test_half_precision_catches_logits_that_are_far_off(monkeypatch):
    # an additive error leaves every argmax where it was: only the comparison with float32 can see it
    corrupt(monkeypatch, "decode", lambda out: out + 100.0)
    report = run("bfloat16")
    row = rows(report)["baseline"]
    assert row["status"] == "MISMATCH" and row["engine_error"] > 90 and not report["passed"]


def test_a_broken_configuration_is_an_error_row_and_the_others_still_run(monkeypatch):
    original = smoke.engine_configs
    monkeypatch.setattr(smoke, "engine_configs", lambda m: [("nonsense", {"block_size": 0}, True)] + original(m)[:1])
    report = run()
    assert rows(report)["nonsense"]["status"] == "error" and rows(report)["baseline"]["status"] == "ok" and not report["passed"]


def test_a_feature_that_never_runs_is_not_a_pass():
    report = run(prompts=["abc", "defg", "hij"])                 # nothing shared, nothing repeated, nothing to overflow the pool
    assert rows(report)["prefix caching"]["status"] == "not_exercised" and "prefix_hit_tokens" in rows(report)["prefix caching"]["detail"]
    assert rows(report)["tight pool (preemption)"]["status"] == "not_exercised"
    assert not report["passed"]


def test_rounded_position_buffers_fail_the_run():
    m, tok = model()
    for mod in m.modules():
        if isinstance(mod, RotaryEmbedding):
            mod.inv_freq = mod.inv_freq.to(torch.bfloat16)
    report = smoke.run_smoke(m, tok, "cpu", **QUIET)
    assert report["position_buffers_float32"] is False and not report["passed"]


def test_a_server_that_returns_other_text_is_a_mismatch(monkeypatch):
    original = smoke.run_server
    monkeypatch.setattr(smoke, "run_server", lambda *a: [t + "x" for t in original(*a)])
    m, tok = model()
    report = smoke.run_smoke(m, tok, "cpu", serve=True, log=lambda *_: None)
    assert rows(report)["HTTP server"]["status"] == "MISMATCH" and rows(report)["baseline"]["status"] == "ok" and not report["passed"]


# ---- the judgements -------------------------------------------------------------------------------------------------------

def test_the_float32_judge_excuses_only_a_tie_at_the_last_few_steps(monkeypatch):
    got, want = [[1, 2, 3]], [[1, 2, 4]]
    tiny = smoke.tie_threshold(torch.float32, 4.0)
    assert tiny == pytest.approx(smoke.TIE_STEPS * 2.0 ** -23 * 4.0)
    for margin, status in ((tiny, "near_tie"), (tiny * 1.01, "MISMATCH"), (0.5, "MISMATCH")):
        monkeypatch.setattr(smoke, "margin_at", lambda *a, _m=margin: (_m, 4.0))
        m, tok = model()
        assert smoke.judge_float32(m, tok, ["ab"], got, want, "cpu")[0] == status, margin
    assert smoke.judge_float32(None, None, ["ab"], [[1, 2]], [[1, 2, 3]], "cpu")[0] == "MISMATCH"        # shorter is never a tie
    assert smoke.judge_float32(None, None, ["ab"], want, want, "cpu") == ("ok", [])


def test_the_half_precision_judge_compares_errors_not_tokens():
    got, want = [[1, 2, 3]], [[1, 2, 4]]
    f = smoke.ERROR_FACTOR
    assert smoke.judge_half(f * 0.5, 0.5, got, want)[0] == "within_precision"
    assert smoke.judge_half(f * 0.5, 0.5, want, want)[0] == "ok"
    assert smoke.judge_half(f * 0.5 + 0.01, 0.5, want, want)[0] == "MISMATCH"          # right tokens do not excuse a large error
    assert smoke.judge_half(0.1, 0.5, [[1, 2]], [[1, 2, 3]])[0] == "MISMATCH"


# ---- the script -----------------------------------------------------------------------------------------------------------

def test_the_script_writes_a_report_and_exits_zero(tmp_path):
    from scripts.gpu_smoke import main

    out = tmp_path / "smoke.json"
    assert main(["--tiny", "--device", "cpu", "--output", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["passed"] and [r["dtype"] for r in report["runs"]] == ["torch.float32", "torch.bfloat16"]
    assert all("HTTP server" in rows(r) for r in report["runs"])


def test_the_script_refuses_to_check_the_cpu_when_a_gpu_was_demanded():
    from scripts.gpu_smoke import main

    if torch.cuda.is_available():
        pytest.skip("a CUDA device is here")
    assert main(["--tiny", "--device", "cuda", "--require-device"]) == 2


def test_the_script_exit_code_is_one_on_a_mismatch(monkeypatch):
    from scripts.gpu_smoke import main

    corrupt(monkeypatch, "decode", lambda out: out.roll(1, dims=-1))
    assert main(["--tiny", "--device", "cpu", "--dtype", "float32", "--no-server"]) == 1


# ---- whatever accelerator this machine has --------------------------------------------------------------------------------

ACCELERATORS = [d for d, ok in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())) if ok]


@pytest.mark.skipif(not ACCELERATORS, reason="no accelerator on this machine")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("device", ACCELERATORS or ["none"])
def test_the_engine_is_right_on_this_accelerator(device, dtype):
    report = run(dtype, device, n_new=18)       # fewer tokens (MPS compiles each new shape once); enough to cross a block and preempt
    assert report["passed"], [(r["name"], r["status"], r["engine_error"], r["detail"]) for r in report["results"]]
