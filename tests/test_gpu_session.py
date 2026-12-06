"""The rented-machine tooling (journal 065): the session runner, the file packer and the shell scripts.

Time on a rented GPU is paid for, so what is pinned here is what wastes it: a command with a misspelt flag, a session that
carries on after the correctness check failed or repeats what already succeeded, a server left running, a file that arrived
broken. Nothing here has run on a rented machine; the whole session was rehearsed on a laptop (journal 065).
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from scripts.gpu import pack
from scripts.gpu_session import Step, build_parser, engine_steps, main, ours_steps, run_session, run_step

ROOT = Path(__file__).resolve().parents[1]


def args_for(tmp_path, *extra, stage="ours", source=("--checkpoint", "ck.pt")):
    base = ["--name", "s", "--out-root", str(tmp_path)]
    if stage == "ours":
        return build_parser().parse_args(["ours", *base, *source, *extra])
    return build_parser().parse_args(["engine", *base, "--target", "vllm", "--url", "http://127.0.0.1:8000", "--model", "m",
                                      *(source if source[0] != "--checkpoint" else ("--tokenizer-json", "t.json")), *extra])


HF = ("--hf-dir", "models/q")
BOTH = ("--hf-dir", "models/q", "--checkpoint", "ck.pt")


# ---- the plan -------------------------------------------------------------------------------------------------------------

def test_the_correctness_checks_come_first_and_are_required(tmp_path):
    steps = ours_steps(args_for(tmp_path))
    assert [s.name for s in steps[:2]] == ["smoke_tiny", "smoke_checkpoint"] and all(s.required for s in steps[:2])
    assert not any(s.required for s in steps[2:])
    assert "--require-device" in steps[0].cmd and "--require-device" in steps[1].cmd          # a CPU fallback must not pass for the GPU
    names = [s.name for s in steps]
    for kind in ("hardware", "profile", "generate", "engine_inprocess", "http_ours"):
        assert f"{kind}_float32" in names and f"{kind}_bfloat16" in names
    for s in steps:
        if s.server:                                                  # the server and its replay agree on precision and port
            dtype = s.name.rsplit("_", 1)[1]
            assert s.server[s.server.index("--dtype") + 1] == dtype
            assert s.cmd[s.cmd.index("--url") + 1].endswith(":" + s.server[s.server.index("--port") + 1])


def test_every_server_is_replayed_with_the_same_workload_file(tmp_path):
    ours = [s for s in ours_steps(args_for(tmp_path)) if s.server]
    engine = engine_steps(args_for(tmp_path, stage="engine"))
    files = {s.cmd[s.cmd.index("--workload") + 1] for s in ours + engine}
    assert files == {str(tmp_path / "s" / "workload.json")}
    assert engine[0].name == "http_vllm_default" and engine[0].cmd[engine[0].cmd.index("--model") + 1] == "m"


def flag_values(cmd, flag):
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == flag]


def test_with_hf_dir_the_qwen3_folder_is_the_model_measured_and_the_checkpoint_is_only_checked(tmp_path):
    steps = ours_steps(args_for(tmp_path, source=BOTH))
    assert [s.name for s in steps[:3]] == ["smoke_tiny", "smoke_checkpoint", "smoke_hf"] and all(s.required for s in steps[:3])
    assert flag_values(steps[1].cmd, "--checkpoint") == ["ck.pt"] and "--hf-dir" not in steps[1].cmd       # the 300M model: correctness only
    for s in steps[2:]:
        cmds = [s.cmd] + ([s.server] if s.server else [])
        for cmd in cmds:
            assert "--checkpoint" not in cmd, s.name                    # nothing measured is the 300M model
        if not s.name.startswith("hardware") and not s.name.startswith("http_ours"):
            assert flag_values(s.cmd, "--hf-dir") == ["models/q"], s.name
        if s.server:
            assert flag_values(s.server, "--hf-dir") == ["models/q"], s.name
    assert not any(s.name.startswith("hardware") and "--hf-dir" in s.cmd for s in steps)                 # a bandwidth test has no model


def test_with_hf_dir_alone_there_is_no_checkpoint_step_and_replay_uses_the_folders_tokenizer(tmp_path):
    steps = ours_steps(args_for(tmp_path, source=HF))
    names = [s.name for s in steps]
    assert "smoke_checkpoint" not in names and names[:2] == ["smoke_tiny", "smoke_hf"]
    replays = [s.cmd for s in steps if s.server]
    assert replays and all(flag_values(c, "--tokenizer-json") == [str(Path("models/q") / "tokenizer.json")] and "--checkpoint" not in c for c in replays)
    ours_tok = flag_values(replays[0], "--tokenizer-json")
    engine = engine_steps(args_for(tmp_path, stage="engine", source=HF))[0].cmd
    assert flag_values(engine, "--tokenizer-json") == ours_tok          # the three engines are fed the same token ids


def test_the_context_cap_is_the_same_everywhere_and_fits_the_block_pool(tmp_path):
    from qwenmoe.infer.engine import EngineConfig

    a = args_for(tmp_path, "--max-seq-len", "512", source=HF)
    for s in ours_steps(a):
        for cmd in [s.cmd] + ([s.server] if s.server else []):
            if "--hf-dir" in cmd and Path(cmd[1]).name != "gpu_smoke.py":     # every command that loads the Qwen3 folder to serve or measure
                assert flag_values(cmd, "--max-seq-len") == ["512"], s.name
    d = args_for(tmp_path, source=HF)                                  # the defaults: one full sequence must fit in the pool
    assert d.num_blocks * EngineConfig().block_size >= d.max_seq_len


def test_the_correctness_check_keeps_its_own_small_context_cap(tmp_path):
    """Measured on the rehearsal: at a cap of 512 the check's tight pool never overflowed on Qwen3's short prompts, so two rows were `not_exercised`
    and the session stopped. The check must not inherit the (large) serving cap."""
    from scripts import gpu_smoke

    smoke = next(s for s in ours_steps(args_for(tmp_path, "--max-seq-len", "4096", source=HF)) if s.name == "smoke_hf")
    assert "--max-seq-len" not in smoke.cmd
    assert gpu_smoke.build_parser().parse_args(["--hf-dir", "x"]).max_seq_len == 128


def test_a_session_needs_a_model_and_a_hf_dir_for_the_engine_stage_is_accepted(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["ours", "--name", "s", "--out-root", str(tmp_path), "--dry-run"])
    assert "--hf-dir" in capsys.readouterr().err
    assert main(["ours", "--name", "s", "--out-root", str(tmp_path), "--hf-dir", "models/q", "--dry-run"]) == 0


def flags_of(script: str, module: bool = False) -> str:
    cmd = [sys.executable, "-m", script] if module else [sys.executable, str(ROOT / "scripts" / script)]
    return subprocess.run(cmd + ["--help"], capture_output=True, text=True, cwd=ROOT, check=True).stdout


def test_every_flag_the_session_passes_exists_in_the_script_it_is_passed_to(tmp_path):
    steps = (ours_steps(args_for(tmp_path)) + ours_steps(args_for(tmp_path, "--quick")) + engine_steps(args_for(tmp_path, stage="engine"))
             + ours_steps(args_for(tmp_path, source=BOTH)) + ours_steps(args_for(tmp_path, "--quick", source=HF)) + engine_steps(args_for(tmp_path, stage="engine", source=HF)))
    commands = [s.cmd for s in steps] + [s.server for s in steps if s.server]
    help_text: dict[str, str] = {}
    for cmd in commands:
        module = cmd[1] == "-m"
        target = cmd[2] if module else Path(cmd[1]).name
        if target not in help_text:
            help_text[target] = flags_of(target, module)
        for a in cmd[3 if module else 2:]:
            if a.startswith("--"):
                assert a in help_text[target], (target, a)
    assert {"gpu_smoke.py", "profile_decode.py", "bench_infer.py", "bench_engine.py", "serve.py", "replay.py", "qwenmoe.infer.hardware"} <= set(help_text)


def test_the_planned_commands_parse_with_the_scripts_own_parsers(tmp_path):
    from scripts import bench_engine, gpu_smoke, replay, serve

    parsers = {"gpu_smoke.py": gpu_smoke.build_parser, "bench_engine.py": bench_engine.build_parser, "serve.py": serve.build_parser, "replay.py": replay.build_parser}
    for quick, source in [((), ("--checkpoint", "ck.pt")), (("--quick",), ("--checkpoint", "ck.pt")), ((), BOTH), (("--quick",), HF)]:
        for s in ours_steps(args_for(tmp_path, *quick, source=source)):
            for cmd in [s.cmd] + ([s.server] if s.server else []):
                name = Path(cmd[1]).name
                if name in parsers:
                    parsers[name]().parse_args(cmd[2:])                # exits on an unknown flag or a bad value


# ---- running it ------------------------------------------------------------------------------------------------------------

def fake_runner(fail=(), ran=None):
    def run(step, logs):
        ran.append(step.name)
        if step.name in fail:
            return False, "planned failure"
        for p in step.outputs:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        return True, ""
    return run


def plan(tmp_path):
    d = tmp_path / "s"
    return [Step("check", ["c"], required=True, outputs=[d / "check"]), Step("a", ["a"], outputs=[d / "a"]), Step("b", ["b"], outputs=[d / "b"])]


def state(tmp_path):
    return json.loads((tmp_path / "s" / "session.json").read_text())


def test_a_failed_correctness_check_stops_the_session(tmp_path):
    ran = []
    assert run_session(args_for(tmp_path), plan(tmp_path), fake_runner(fail={"check"}, ran=ran)) == 1
    assert ran == ["check"] and state(tmp_path)["steps"]["check"]["ok"] is False


def test_a_failed_measurement_does_not_stop_the_others_and_is_retried_alone(tmp_path):
    ran = []
    assert run_session(args_for(tmp_path), plan(tmp_path), fake_runner(fail={"a"}, ran=ran)) == 1
    assert ran == ["check", "a", "b"] and state(tmp_path)["steps"]["a"]["why"] == "planned failure"
    ran.clear()
    assert run_session(args_for(tmp_path), plan(tmp_path), fake_runner(ran=ran)) == 0
    assert ran == ["a"]                                              # what succeeded is not repeated


def test_a_step_whose_output_vanished_and_force_are_rerun(tmp_path):
    ran = []
    run_session(args_for(tmp_path), plan(tmp_path), fake_runner(ran=ran))
    (tmp_path / "s" / "b").unlink()
    ran.clear()
    run_session(args_for(tmp_path), plan(tmp_path), fake_runner(ran=ran))
    assert ran == ["b"]
    ran.clear()
    run_session(args_for(tmp_path, "--force"), plan(tmp_path), fake_runner(ran=ran))
    assert ran == ["check", "a", "b"]


def test_the_session_records_commands_environment_and_one_unchanging_workload(tmp_path):
    run_session(args_for(tmp_path), plan(tmp_path), fake_runner(ran=[]))
    s = state(tmp_path)
    assert s["steps"]["a"]["command"] == [] or isinstance(s["steps"]["a"]["command"], list)
    assert {"torch", "git_commit", "cuda_available", "nvidia_smi"} <= set(s["environment"])
    path = tmp_path / "s" / "workload.json"
    first = path.read_text()
    w = json.loads(first)
    assert w["arrival"] == "poisson" and w["n_requests"] == 220 and w["warmup_requests"] == 20          # 200 measured: a p99 needs 100
    run_session(args_for(tmp_path, "--n-requests", "50", "--force"), plan(tmp_path), fake_runner(ran=[]))
    assert path.read_text() == first                                  # a later run must not change what earlier results were measured on


def test_a_dry_run_runs_nothing_and_writes_nothing(tmp_path, capsys):
    assert main(["ours", "--name", "s", "--out-root", str(tmp_path), "--checkpoint", "ck.pt", "--dry-run"]) == 0
    assert "smoke_tiny" in capsys.readouterr().out and not (tmp_path / "s").exists()


# ---- one real step -------------------------------------------------------------------------------------------------------

def code(body: str) -> list[str]:
    return [sys.executable, "-c", body]


def test_run_step_records_failure_missing_output_and_captured_stdout(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    ok, why = run_step(Step("p", code("print('{\"x\": 1}')"), stdout_to=tmp_path / "p.json", outputs=[tmp_path / "p.json"]), logs)
    assert ok and json.loads((tmp_path / "p.json").read_text()) == {"x": 1}
    ok, why = run_step(Step("f", code("import sys; print('boom'); sys.exit(3)")), logs)
    assert not ok and "exit 3" in why and "boom" in (logs / "f.log").read_text()
    ok, why = run_step(Step("m", code("pass"), outputs=[tmp_path / "never"]), logs)
    assert not ok and "never" in why


SERVER = "import time,os,sys; open(sys.argv[1],'w').write(str(os.getpid())); print('ready', flush=True); time.sleep(60)"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_a_server_is_started_before_its_step_and_stopped_after_even_if_the_step_fails(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    pid_file = tmp_path / "pid"
    for body in ("pass", "import sys; sys.exit(1)"):
        step = Step("s", code(body), server=[sys.executable, "-c", SERVER, str(pid_file)])
        run_step(step, logs)
        assert not alive(int(pid_file.read_text()))


def test_a_server_that_dies_before_ready_fails_the_step_without_running_it(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    ok, why = run_step(Step("s", code(f"open(r'{tmp_path / 'ran'}', 'w')"), server=code("import sys; sys.exit(1)")), logs)
    assert not ok and "did not become ready" in why and not (tmp_path / "ran").exists()


def test_collect_archives_the_session(tmp_path):
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "session.json").write_text("{}")
    assert main(["collect", "--name", "s", "--out-root", str(tmp_path)]) == 0
    with tarfile.open(tmp_path / "s.tar.gz") as t:
        assert "s/session.json" in t.getnames()
    assert main(["collect", "--name", "nothing", "--out-root", str(tmp_path)]) == 2


# ---- the files that git does not carry ---------------------------------------------------------------------------------

def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "runs").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "runs" / "step_9.pt").write_bytes(b"weights" * 100)
    (root / "runs" / "latest.pt").symlink_to("step_9.pt")
    (root / "data" / "tok.json").write_text("{}")
    (root / "data" / "corpus.txt").write_text("abcdefghij" * 100)
    return root


def do_pack(root, out):
    return pack.pack(root, out, Path("runs/latest.pt"), Path("data/corpus.txt"), 64, Path("data/tok.json"))


def test_packing_follows_symlinks_cuts_the_corpus_and_verifies(tmp_path):
    root, out = repo(tmp_path), tmp_path / "bundle"
    manifest = do_pack(root, out)
    copied = out / "runs" / "latest.pt"
    assert copied.is_file() and not copied.is_symlink() and copied.read_bytes() == b"weights" * 100
    assert (out / "data" / "corpus.txt").stat().st_size == 64 == manifest["files"]["data/corpus.txt"]["bytes"] and manifest["corpus_cut_to_bytes"] == 64
    assert pack.verify(out) == []


def test_a_damaged_or_missing_copy_is_reported(tmp_path):
    root, out = repo(tmp_path), tmp_path / "bundle"
    do_pack(root, out)
    (out / "data" / "tok.json").write_text("{ }")                      # same idea, different bytes
    (out / "data" / "corpus.txt").unlink()
    problems = pack.verify(out)
    assert len(problems) == 2 and any("tok.json: differs" in p for p in problems) and any("corpus.txt: missing" in p for p in problems)
    data = (out / "runs" / "latest.pt").read_bytes()
    (out / "runs" / "latest.pt").write_bytes(data[:-1] + b"X")          # the same size, one byte changed
    assert any("latest.pt: differs" in p for p in pack.verify(out))
    assert pack.verify(tmp_path)[0].startswith("no gpu_bundle_manifest.json")


def test_packing_refuses_missing_files_and_absolute_paths(tmp_path):
    root = repo(tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        pack.pack(root, tmp_path / "b", Path("runs/none.pt"), Path("data/corpus.txt"), 64, Path("data/tok.json"))
    with pytest.raises(SystemExit, match="relative"):
        pack.pack(root, tmp_path / "b", root / "runs" / "latest.pt", Path("data/corpus.txt"), 64, Path("data/tok.json"))


# ---- the shell scripts ----------------------------------------------------------------------------------------------------

def shell(script, *args, **env):
    return subprocess.run(["bash", str(ROOT / "scripts" / "gpu" / script), *args], capture_output=True, text=True, cwd=ROOT, env={**os.environ, **env})


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_the_engine_launch_commands(tmp_path):
    out = tmp_path / "o"
    r = shell("serve_engine.sh", "vllm", "org/model", str(out), "--tensor-parallel-size", "2", DRY_RUN="1")
    assert r.returncode == 0 and r.stdout.split() == [".venvs/vllm/bin/vllm", "serve", "org/model", "--port", "8000", "--trust-remote-code", "--tensor-parallel-size", "2"]
    r = shell("serve_engine.sh", "sglang", "org/model", str(out), DRY_RUN="1", PORT="1234")
    assert r.stdout.split() == [".venvs/sglang/bin/python", "-m", "sglang.launch_server", "--model-path", "org/model", "--port", "1234", "--trust-remote-code"]
    assert not out.exists()                                           # a dry run leaves nothing behind
    assert shell("serve_engine.sh", "tgi", "m", str(out), DRY_RUN="1").returncode == 2
    assert shell("serve_engine.sh", "vllm").returncode == 2


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("nvidia-smi") is not None, reason="needs a machine without a GPU")
def test_bootstrap_refuses_a_machine_without_a_gpu_before_installing_anything():
    r = shell("bootstrap.sh")
    assert r.returncode == 1 and "not a CUDA machine" in r.stderr and "ready" not in r.stdout
