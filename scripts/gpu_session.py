#!/usr/bin/env python
"""Everything to run on a rented GPU, in order, resumable, with the record each result needs (journal 065; runbook docs/runbook-gpu-session.md).

    # 1. this repository's engine: the correctness check, then the measurements (tasks 5 [GPU] and 19, our half).
    #    --hf-dir is the model measured and compared (dense Qwen3-1.7B, the same folder vLLM and SGLang serve);
    #    --checkpoint, if also given, is the 300M correctness model: checked, never measured.
    uv run --group realmodel python scripts/gpu_session.py ours --hf-dir models/qwen3-1.7b \\
        --checkpoint runs/fineweb_300m/checkpoints/step_1231.pt --name h100

    # 2. an open engine already serving the SAME folder (scripts/gpu/serve_engine.sh), same workload file
    uv run --group realmodel python scripts/gpu_session.py engine --name h100 --target vllm --url http://127.0.0.1:8000 \\
        --model <name from /v1/models> --hf-dir models/qwen3-1.7b --meta runs/gpu/h100/vllm_meta.json

    # 3. one archive to copy home
    uv run python scripts/gpu_session.py collect --name h100

    # rehearse the whole of step 1 on a laptop first (small sizes; proves the commands run, not what a GPU will measure)
    uv run --group realmodel python scripts/gpu_session.py ours --hf-dir <Qwen3-1.7B folder> --checkpoint <ckpt> --device mps --quick --max-seq-len 512 --name rehearsal

Order matters because the meter is running. The correctness check comes first and **stops the session if it fails**: a wrong
fast answer is not a result. Each step's output, log, command and duration are written as it finishes to
`runs/gpu/<name>/session.json`; running the same command again skips the steps that already succeeded (`--force` repeats them),
so a dropped connection or a crashed step costs only that step. `--dry-run` prints the commands and runs nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


@dataclass
class Step:
    name: str
    cmd: list[str]
    required: bool = False                      # a failure stops the session
    stdout_to: Path | None = None               # a step whose result is what it prints
    server: list[str] | None = None             # start this server first, wait for "ready", stop it afterwards
    outputs: list[Path] = field(default_factory=list)       # what must exist for the step to count as done


def py(script: str, *args) -> list[str]:
    return [sys.executable, str(SCRIPTS / script), *[str(a) for a in args]]


def session_dir(args) -> Path:
    return Path(args.out_root) / args.name


def workload_file(args) -> Path:
    return session_dir(args) / "workload.json"


def write_workload(args) -> None:
    """One workload file for every server compared: the same lengths and, at a given rate, the same send instants."""
    from qwenmoe.infer.workload import Distribution, Workload

    path = workload_file(args)
    if path.exists():
        return
    n, warm = (14, 2) if args.quick else (args.n_requests, args.warmup_requests)
    path.parent.mkdir(parents=True, exist_ok=True)
    Workload(arrival="poisson", rate_rps=1.0, concurrency=None, prompt_len=Distribution.constant(args.prompt_len),
             output_len=Distribution.constant(args.output_len), n_requests=n, warmup_requests=warm, seed=12, name="gpu_session").save(path)


def engine_flags(args) -> list[str]:
    return ["--max-num-seqs", str(args.max_num_seqs), "--num-blocks", str(args.num_blocks), "--max-num-batched-tokens", str(args.max_num_batched_tokens)]


def model_args(args) -> list[str]:
    """The model every measurement uses: the Qwen3 folder if given (the one compared with vLLM and SGLang), else the checkpoint."""
    if args.hf_dir is not None:
        return ["--hf-dir", str(args.hf_dir)]
    return ["--checkpoint", str(args.checkpoint)]


def tokenizer_args(args) -> list[str]:
    """Where replay.py gets the tokenizer that turns the workload's lengths into token ids."""
    if args.hf_dir is not None:
        return ["--tokenizer-json", str(Path(args.hf_dir) / "tokenizer.json")]
    return ["--checkpoint", str(args.checkpoint)]


def ours_steps(args) -> list[Step]:
    d = session_dir(args)
    dev = args.device
    model = model_args(args)
    ctx = ["--max-seq-len", str(args.max_seq_len)] if args.hf_dir is not None else []     # the serving cap; a checkpoint carries its own
    rates = args.rates or ([1, 3] if args.quick else [1, 2, 4, 8, 16, 32])
    steps = [
        Step("smoke_tiny", py("gpu_smoke.py", "--tiny", "--device", dev, "--require-device", "--output", d / "smoke_tiny.json"), required=True,
             outputs=[d / "smoke_tiny.json"]),
    ]
    if args.checkpoint is not None:                 # the 300M model: correctness only, and also when it is not the model measured
        steps.append(Step("smoke_checkpoint", py("gpu_smoke.py", "--checkpoint", args.checkpoint, "--device", dev, "--require-device", "--dtype", *args.dtypes,
                                                 "--output", d / "smoke_checkpoint.json"), required=True, outputs=[d / "smoke_checkpoint.json"]))
    if args.hf_dir is not None:
        steps.append(Step("smoke_hf", py("gpu_smoke.py", *model, "--device", dev, "--require-device", "--dtype", *args.dtypes,
                                         "--output", d / "smoke_hf.json"), required=True, outputs=[d / "smoke_hf.json"]))
    for dtype in args.dtypes:
        hw = [sys.executable, "-m", "qwenmoe.infer.hardware", "--device", dev, "--dtype", dtype]
        if args.quick:
            hw += ["--megabytes", "64", "--matmul-n", "1024", "--reps", "3"]
        steps.append(Step(f"hardware_{dtype}", hw, stdout_to=d / f"hardware_{dtype}.json", outputs=[d / f"hardware_{dtype}.json"]))
    for dtype in args.dtypes:
        out = d / f"profile_{dtype}.json"
        steps.append(Step(f"profile_{dtype}", py("profile_decode.py", *model, *ctx, "--device", dev, "--dtype", dtype,
                                                 *(["--steps", 8, "--repeats", 2] if args.quick else []), "--output", out), outputs=[out]))
    for dtype in args.dtypes:
        out = d / f"generate_{dtype}"
        steps.append(Step(f"generate_{dtype}", py("bench_infer.py", *model, *ctx, "--device", dev, "--dtype", dtype, "--use-kv-cache",
                                                 "--prompt-len", args.prompt_len, "--output-len", args.output_len,
                                                 "--n-requests", 6 if args.quick else 40, "--warmup-requests", 1 if args.quick else 4,
                                                 "--output-dir", out), outputs=[out / "results.jsonl"]))
    for dtype in args.dtypes:
        out = d / f"engine_inprocess_{dtype}.json"
        steps.append(Step(f"engine_inprocess_{dtype}", py("bench_engine.py", *model, *ctx, "--device", dev, "--dtype", dtype, "--workload", "task3",
                                                         "--rates", *rates, "--n-requests", 8 if args.quick else 120, "--warmup-requests", 2 if args.quick else 10,
                                                         *(["--systems", "engine"] if args.quick else []), *engine_flags(args), "--output", out), outputs=[out]))
    for dtype in args.dtypes:
        out, meta = d / f"http_ours_{dtype}.json", d / f"ours_{dtype}_meta.json"
        server = py("serve.py", *model, *ctx, "--device", dev, "--dtype", dtype, "--port", args.port, *engine_flags(args))
        steps.append(Step(f"http_ours_{dtype}", py("replay.py", "--url", f"http://127.0.0.1:{args.port}", "--target", "ours", *tokenizer_args(args),
                                                  "--workload", workload_file(args), "--rates", *rates, "--max-num-seqs", args.max_num_seqs, "--meta", meta,
                                                  *(["--cooldown-s", 0] if args.quick else []), "--output", out), server=server, outputs=[out]))
    return steps


def engine_steps(args) -> list[Step]:
    d = session_dir(args)
    rates = args.rates or ([1, 3] if args.quick else [1, 2, 4, 8, 16, 32, 64])
    out = d / f"http_{args.target}_{args.label}.json"
    cmd = py("replay.py", "--url", args.url, "--target", args.target, "--workload", workload_file(args), "--rates", *rates, "--output", out)
    if args.model:
        cmd += ["--model", args.model]
    if args.tokenizer_json:
        cmd += ["--tokenizer-json", str(args.tokenizer_json)]
    elif args.hf_dir:
        cmd += ["--tokenizer-json", str(Path(args.hf_dir) / "tokenizer.json")]
    else:
        cmd += ["--checkpoint", str(args.checkpoint)]
    if args.meta:
        cmd += ["--meta", str(args.meta)]
    return [Step(f"http_{args.target}_{args.label}", cmd, outputs=[out])]


def environment() -> dict:
    """Versions and hardware, as found. Anything unavailable is recorded as such, never guessed."""
    def run(*cmd) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=ROOT)
            return r.stdout.strip() if r.returncode == 0 else f"unavailable (exit {r.returncode})"
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"unavailable ({type(exc).__name__})"

    import torch

    info = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "cuda_built": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(), "git_commit": run("git", "rev-parse", "HEAD"), "git_dirty": bool(run("git", "status", "--porcelain")),
            "nvidia_smi": run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"), "nvidia_topology": run("nvidia-smi", "topo", "-m")}
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def load_state(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"steps": {}}


def start_server(cmd: list[str], log: Path, timeout: float = 900.0) -> subprocess.Popen:
    out = log.open("w")
    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            break
        if any(line.startswith("ready") for line in log.read_text(errors="replace").splitlines()):
            return proc
        time.sleep(0.5)
    stop_server(proc)
    raise RuntimeError(f"the server did not become ready; see {log}")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(90)
        except subprocess.TimeoutExpired:
            proc.kill()


def run_step(step: Step, logs: Path) -> tuple[bool, str]:
    log = logs / f"{step.name}.log"
    server = None
    try:
        if step.server:
            server = start_server(step.server, logs / f"{step.name}.server.log")
        if step.stdout_to is not None:
            with log.open("w") as err:
                r = subprocess.run(step.cmd, stdout=subprocess.PIPE, stderr=err, text=True, cwd=ROOT)
            if r.returncode == 0:
                step.stdout_to.write_text(r.stdout)
        else:
            with log.open("w") as out:
                r = subprocess.run(step.cmd, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
        if r.returncode != 0:
            return False, f"exit {r.returncode}; see {log}"
        missing = [str(p) for p in step.outputs if not p.exists()]
        return (False, f"finished but wrote no {missing}") if missing else (True, "")
    except (OSError, RuntimeError) as exc:
        return False, str(exc)
    finally:
        if server is not None:
            stop_server(server)


def run_session(args, steps: list[Step], runner=run_step) -> int:
    d = session_dir(args)
    if args.dry_run:
        for s in steps:
            if s.server:
                print(f"[{s.name}] server: {' '.join(s.server[1:])}")
            print(f"[{s.name}]{' (required)' if s.required else ''} {' '.join(s.cmd[1:])}")
        return 0
    logs = d / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    write_workload(args)
    state_path = d / "session.json"
    state = load_state(state_path)
    state["environment"] = environment()
    for s in steps:                                             # what each server was, for the record beside its numbers
        if s.server:
            meta = next(Path(s.cmd[i + 1]) for i, a in enumerate(s.cmd) if a == "--meta")
            meta.write_text(json.dumps({"engine": "qwenmoe (this repository)", "command": s.server[1:], "environment": state["environment"]}, indent=2) + "\n")
    failed = []
    for s in steps:
        done = state["steps"].get(s.name, {})
        if done.get("ok") and not args.force and all(p.exists() for p in s.outputs):
            print(f"skip  {s.name} (already done)", flush=True)
            continue
        print(f"run   {s.name} ...", flush=True)
        t = time.time()
        ok, why = runner(s, logs)
        state["steps"][s.name] = {"ok": ok, "why": why, "seconds": round(time.time() - t, 1), "command": s.cmd[1:], "server": s.server[1:] if s.server else None,
                                  "finished_unix": time.time()}
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        print(f"{'ok   ' if ok else 'FAIL '} {s.name}  {state['steps'][s.name]['seconds']}s  {why}", flush=True)
        if not ok:
            failed.append(s.name)
            if s.required:
                print(f"stopping: {s.name} is required. Fix it before measuring anything (see the log).", file=sys.stderr)
                return 1
    total = sum(v.get("seconds", 0) for v in state["steps"].values())
    print(f"{len(steps) - len(failed)}/{len(steps)} steps ok, {total / 60:.1f} minutes of step time in {state_path}" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


def collect(args) -> int:
    d = session_dir(args)
    if not d.is_dir():
        print(f"no session at {d}", file=sys.stderr)
        return 2
    archive = d.parent / f"{args.name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(d, arcname=args.name)
    print(f"wrote {archive} ({os.path.getsize(archive) / 1e6:.1f} MB)\ncopy it home with:  rsync -P <user>@<host>:{archive.resolve()} runs/gpu/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--name", required=True, help="the session's folder under --out-root")
    common.add_argument("--out-root", type=Path, default=ROOT / "runs" / "gpu")
    common.add_argument("--dry-run", action="store_true")
    common.add_argument("--force", action="store_true", help="repeat steps that already succeeded")
    common.add_argument("--quick", action="store_true", help="tiny sizes: a rehearsal that proves the commands run")
    common.add_argument("--rates", type=float, nargs="+", default=None, help="offered request rates to sweep")
    common.add_argument("--n-requests", type=int, default=220, help="requests per rate (the first --warmup-requests are not measured)")
    common.add_argument("--warmup-requests", type=int, default=20)
    common.add_argument("--prompt-len", type=int, default=64)
    common.add_argument("--output-len", type=int, default=48)

    ours = sub.add_parser("ours", parents=[common], help="the correctness check and this repository's measurements")
    ours.add_argument("--hf-dir", type=Path, default=None,
                      help="a downloaded dense Qwen3 folder (needs `--group realmodel`): the model measured, and the one vLLM and SGLang serve")
    ours.add_argument("--checkpoint", type=Path, default=None,
                      help="one of our checkpoints: with --hf-dir it is only checked for correctness; alone it is the model measured")
    ours.add_argument("--max-seq-len", type=int, default=4096, help="context cap for --hf-dir (the block pool must hold one full sequence)")
    ours.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    ours.add_argument("--dtypes", nargs="+", choices=["float32", "bfloat16"], default=["float32", "bfloat16"])
    ours.add_argument("--port", type=int, default=8765)
    ours.add_argument("--max-num-seqs", type=int, default=64)
    ours.add_argument("--num-blocks", type=int, default=1024)
    ours.add_argument("--max-num-batched-tokens", type=int, default=8192)

    eng = sub.add_parser("engine", parents=[common], help="replay the same workload against a running open engine (or any server)")
    eng.add_argument("--target", choices=["vllm", "sglang", "ours"], required=True)
    eng.add_argument("--label", default="default", help="distinguishes runs of one target (e.g. tp2, no_prefix_cache)")
    eng.add_argument("--url", required=True)
    eng.add_argument("--model", default=None)
    src = eng.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokenizer-json", type=Path)
    src.add_argument("--hf-dir", type=Path, help="the folder the engine serves: its tokenizer.json is used")
    src.add_argument("--checkpoint", type=Path)
    eng.add_argument("--meta", type=Path, default=None)

    col = sub.add_parser("collect", help="archive a session to copy home")
    col.add_argument("--name", required=True)
    col.add_argument("--out-root", type=Path, default=ROOT / "runs" / "gpu")
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if args.stage == "ours" and args.hf_dir is None and args.checkpoint is None:
        p.error("give --hf-dir (the model to measure), --checkpoint (our 300M model), or both")
    if args.stage == "collect":
        return collect(args)
    return run_session(args, ours_steps(args) if args.stage == "ours" else engine_steps(args))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
