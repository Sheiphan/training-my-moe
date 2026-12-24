#!/usr/bin/env python
"""Load-test the HTTP server: a capacity curve, an overload run, and injected faults (inference spec task 23; journal 064).

    # the curve capacity_plan.py reads: open-loop Poisson arrivals at each rate, one server process, p99 TTFT/TPOT per rate
    uv run python scripts/load_test.py sweep --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --rates 1.2 2.4 3.6 4.8 6.0 --n-requests 120 --output runs/infer_bench/capacity/sweep.json

    # one overload rate, the same load against a bounded queue and an effectively unbounded one
    uv run python scripts/load_test.py overload --checkpoint ... --rate 6.0 --queues 8 1000 --output runs/infer_bench/capacity/overload.json

    # the four faults, one at a time, each ending in a recorded state read from the engine's own block pool
    uv run python scripts/load_test.py faults --checkpoint ... --output runs/infer_bench/capacity/faults.json

`sweep` and `overload` start `scripts/serve.py` as a **separate process** and talk to it over real sockets, for the reason
`bench_server.py` gives: a load generator in the server's process would fight the engine thread for the interpreter lock and
the curve would measure that. The arrivals are **open loop** (Poisson, the instants do not depend on earlier answers), which is
the only kind that can offer more load than the server can carry. `faults` runs the server in this process, because the
injectors (`loadtest.py`) must reach into the engine; it tests behaviour, not speed.

Everything printed is MEASURED on this machine. Latencies are over *admitted* requests (HTTP 200 that finished); the share
turned away with 429/503 is reported beside them and, in a capacity curve, makes the point count as outside the SLO.
"""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.config import ServeConfig
from qwenmoe.infer.bench import SLO
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.loadtest import (NeverReads, burst, fail_after, http_completion, pool_state, run_open_loop, stall_after,
                                    summarize_http, wait_idle)
from qwenmoe.infer.metrics import parse_text, sample_value
from qwenmoe.infer.server import InferenceServer
from qwenmoe.infer.workload import Distribution, Workload, materialize_prompt
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

try:
    from scripts.bench_engine import CORPUS
except ImportError:
    from bench_engine import CORPUS

HERE = Path(__file__).resolve().parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerProc:
    """`scripts/serve.py` in a subprocess; waits for `ready`, and polls `/metrics` for the peak queue depth while it runs."""

    def __init__(self, args, max_queue: int, extra: list[str] | None = None):
        self.port = free_port()
        cmd = [sys.executable, str(HERE / "serve.py"), "--checkpoint", str(args.checkpoint), "--device", args.device, "--dtype", args.dtype, "--port", str(self.port),
               "--max-num-seqs", str(args.max_num_seqs), "--num-blocks", str(args.num_blocks), "--max-num-batched-tokens", str(args.max_num_batched_tokens),
               "--max-queue", str(max_queue), "--request-timeout-s", str(args.request_timeout_s), *args.serve_args, *(extra or [])]
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.peak = {"queue_depth": 0.0, "running": 0.0, "in_flight": 0.0, "blocks_used": 0.0}
        self._stop = threading.Event()
        self.lines: list[str] = []
        ready = threading.Event()

        def pump():
            for line in self.proc.stdout:
                self.lines.append(line.rstrip())
                if line.startswith("ready"):
                    ready.set()
        threading.Thread(target=pump, daemon=True).start()
        if not ready.wait(600):
            self.stop()
            raise RuntimeError("the server did not become ready:\n" + "\n".join(self.lines[-20:]))
        threading.Thread(target=self._poll, daemon=True).start()

    def metrics(self) -> dict:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("GET", "/metrics")
        out = parse_text(c.getresponse().read().decode())
        c.close()
        return out

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                m = self.metrics()
                for key, name in (("queue_depth", "queue_depth"), ("running", "running_requests"), ("in_flight", "http_in_flight_requests"),
                                  ("blocks_used", "kv_blocks_used")):
                    self.peak[key] = max(self.peak[key], sample_value(m, "qwenmoe_" + name) or 0.0)
            except Exception:                                    # noqa: BLE001 - the server may be shutting down
                pass
            time.sleep(0.05)

    def stop(self) -> None:
        self._stop.set()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def load_tokenizer_and_prompts(args, n: int, seed: int) -> tuple[list[dict], object, dict]:
    ck = load_checkpoint(args.checkpoint)
    tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
    max_seq_len = ck["model_config"].max_seq_len
    corpus = CORPUS.read_text(errors="ignore")[:300_000] if CORPUS.exists() else "the quick brown fox jumps over the lazy dog. " * 4000
    corpus_ids = tok.encode(corpus)
    w = Workload(arrival="poisson", rate_rps=1.0, concurrency=None, prompt_len=Distribution.constant(args.prompt_len),
                 output_len=Distribution.constant(args.output_len), n_requests=n, warmup_requests=0, seed=seed, name="load")
    bodies = [{"prompt": materialize_prompt(s, corpus_ids, 0), "max_tokens": s.output_len, "temperature": 0} for s in w.sample()]
    return bodies, tok, {"max_seq_len": max_seq_len}


def env_info(args) -> dict:
    return {"model": str(args.checkpoint), "environment": describe_environment(select_device(args.device)), "dtype": args.dtype,
            "engine": {"max_num_seqs": args.max_num_seqs, "num_blocks": args.num_blocks, "max_num_batched_tokens": args.max_num_batched_tokens,
                       "block_size": 16, "request_timeout_s": args.request_timeout_s},
            "serve_args": args.serve_args, "mix": {"mean_prompt_tokens": args.prompt_len, "mean_output_tokens": args.output_len},
            "arrival": "poisson, open loop, one connection per request, streamed (TTFT = first SSE event)",
            "slo": {"ttft_s": args.slo_ttft, "tpot_s": args.slo_tpot}}


def one_point(srv: ServerProc, bodies: list[dict], rate: float, warmup: int, seed: int) -> dict:
    for k in srv.peak:
        srv.peak[k] = 0.0
    t = time.time()
    results, realised = run_open_loop(srv.port, bodies, rate, seed=seed, timeout=300)
    row = summarize_http(results, realised, warmup)
    row.update(target_rps=rate, wall_s=time.time() - t, server_peak=dict(srv.peak))
    return row


def show(row: dict, slo: SLO) -> str:
    f = lambda k, n=3: "  -  " if row.get(k) is None else f"{row[k]:.{n}f}"  # noqa: E731
    inside = (row.get("ttft_p99_s", 1e9) <= slo.ttft_s and row.get("tpot_p99_s", 1e9) <= slo.tpot_s and row["rejected_fraction"] == 0)
    return (f"offered {row['offered_rps']:5.2f}/s  ok {row['n_ok']:3d}/{row['n']:3d} shed {row['n_shed']:3d} other {row['n_other']:2d}  "
            f"ttft p50 {f('ttft_p50_s')} p99 {f('ttft_p99_s')}  tpot p99 {f('tpot_p99_s', 4)}  e2e mean {f('e2e_mean_s')}  goodput {f('goodput_rps', 2)}/s  "
            f"peak queue {row['server_peak']['queue_depth']:.0f} running {row['server_peak']['running']:.0f}  {'inside SLO' if inside else 'OUTSIDE SLO'}")


# ---- scenarios -------------------------------------------------------------------------------------------------------

def sweep(args) -> dict:
    slo = SLO(args.slo_ttft, args.slo_tpot)
    bodies, _, _ = load_tokenizer_and_prompts(args, args.n_requests, args.seed)
    out = {**env_info(args), "scenario": "sweep", "max_queue": args.max_queue, "n_requests": args.n_requests, "warmup_requests": args.warmup_requests,
           "server_cmd": None, "points": []}
    srv = ServerProc(args, args.max_queue)
    out["server_cmd"] = srv.cmd[1:]
    try:
        for r in range(args.warmup_requests):                      # discard: first requests pay one-time costs the server's own warm-up cannot all remove
            http_completion(srv.port, bodies[r], timeout=300)
        for rate in args.rates:
            row = one_point(srv, bodies, rate, args.warmup_requests, args.seed)
            out["points"].append(row)
            print(show(row, slo), flush=True)
            time.sleep(args.cooldown_s)
    finally:
        srv.stop()
    return out


def overload(args) -> dict:
    slo = SLO(args.slo_ttft, args.slo_tpot)
    bodies, _, _ = load_tokenizer_and_prompts(args, args.n_requests, args.seed)
    out = {**env_info(args), "scenario": "overload", "rate_rps": args.rate, "n_requests": args.n_requests, "warmup_requests": args.warmup_requests, "runs": []}
    for q in args.queues:
        srv = ServerProc(args, q)
        try:
            for r in range(args.warmup_requests):
                http_completion(srv.port, bodies[r], timeout=300)
            row = one_point(srv, bodies, args.rate, args.warmup_requests, args.seed)
            m = srv.metrics()
            row.update(max_queue=q, server_counters={"rejected_queue_full": sample_value(m, "qwenmoe_rejected_requests_total", {"reason": "queue_full"}) or 0.0,
                                                     "completed": sample_value(m, "qwenmoe_requests_total", {"outcome": "completed"}) or 0.0,
                                                     "timeout": sample_value(m, "qwenmoe_requests_total", {"outcome": "timeout"}) or 0.0,
                                                     "preemptions": sample_value(m, "qwenmoe_preemptions_total") or 0.0})
            out["runs"].append(row)
            print(f"max_queue {q:<5}", show(row, slo), flush=True)
        finally:
            srv.stop()
        time.sleep(args.cooldown_s)
    return out


def faults(args) -> dict:
    """Each fault against a fresh in-process server with the real model. Records what the client saw and what the pool held."""
    ck = load_checkpoint(args.checkpoint)
    from qwenmoe.model.transformer import QwenMoEModel
    device = select_device(args.device)
    model = QwenMoEModel(ck["model_config"])
    model.load_state_dict(ck["model_state_dict"])
    model = to_inference(model, device, args.dtype)
    tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
    from qwenmoe.config import EngineConfig
    base = dict(block_size=16, num_blocks=args.num_blocks, max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens)
    prompt = "the quick brown fox jumps over the lazy dog and"

    def started(serve_kw=None, **eng_kw):
        cfg = EngineConfig(**{**base, **eng_kw})
        s = InferenceServer(lambda: Engine.from_model(model, cfg, tokenizer=tok), ServeConfig(port=0, **(serve_kw or {})), model_name="fault").start()
        assert s.wait_ready(600), s.fatal
        return s

    def req(n, p=prompt):
        return {"prompt": p, "max_tokens": n, "temperature": 0}

    def state(s) -> dict:
        ok = wait_idle(s, 60)
        return {"idle": ok, **pool_state(s)}

    out: dict = {**env_info(args), "scenario": "faults", "faults": {}}

    # 1. the engine thread dies mid-run
    s = started()
    try:
        fail_after(s.engine, 6)
        res = burst(s.port, [req(40) for _ in range(4)], timeout=60)
        t = time.monotonic()
        refused = http_completion(s.port, req(4))
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
        c.request("GET", "/healthz")
        h = c.getresponse()
        hz = (h.status, h.read().decode())
        c.request("GET", "/readyz")
        rz = c.getresponse().status
        out["faults"]["engine_thread_killed"] = {
            "in_flight_results": [{"status": r.status, "error": r.error, "e2e_s": round(r.e2e_s, 3), "events_before_failure": len(r.token_times_s)} for r in res],
            "new_request": {"status": refused.status, "retry_after": refused.retry_after, "answered_in_s": round(time.monotonic() - t, 3)},
            "healthz": hz, "readyz": rz, "handlers_in_flight": s._inflight,
            "state": "process must be restarted (serve.py exits 1 by itself; an embedded server shows liveness 500); the dead engine's pool is abandoned with the process"}
    finally:
        s.close()

    # 2. a stuck engine step, with and without the watchdog
    for label, kw in (("stuck_step_no_watchdog", {}), ("stuck_step_watchdog_2s", {"stall_timeout_s": 2.0})):
        s = started(kw)
        try:
            gate = stall_after(s.engine, 0)
            th = threading.Thread(target=lambda: http_completion(s.port, req(4), timeout=120), daemon=True)
            th.start()
            gate.entered.wait(60)
            time.sleep(4.0)

            def probe(path):
                c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
                c.request("GET", path)
                r = c.getresponse()
                return r.status, r.read().decode()[:120]
            during = {"healthz": probe("/healthz"), "readyz": probe("/readyz"), "heartbeat_age_s": round(s.heartbeat_age, 2)}
            new = http_completion(s.port, req(2), timeout=10)
            during["new_request_status"] = new.status
            gate.release()
            th.join(60)
            time.sleep(0.5)
            out["faults"][label] = {"while_stuck_4s": during, "after_release": {"healthz": probe("/healthz"), "readyz": probe("/readyz")}, **state(s)}
        finally:
            s.close()

    # 3. a request that outlives its deadline
    s = started({"request_timeout_s": 1.0})
    try:
        slow = []
        th = threading.Thread(target=lambda: slow.append(http_completion(s.port, req(200), timeout=60)), daemon=True)
        th.start()
        time.sleep(0.3)
        neighbour = http_completion(s.port, req(4), timeout=60)
        th.join(60)
        out["faults"]["stuck_request_deadline_1s"] = {"slow": {"status": slow[0].status, "finish_reason": slow[0].finish_reason, "events": len(slow[0].token_times_s),
                                                               "e2e_s": round(slow[0].e2e_s, 3)},
                                                      "neighbour_status": neighbour.status, "neighbour_finish": neighbour.finish_reason, **state(s)}
    finally:
        s.close()

    # 4. an out-of-blocks burst: the pool holds about two long requests, eight arrive at once
    max_len = ck["model_config"].max_seq_len
    blocks = -(-max_len // 16) + 4
    s = started(num_blocks=blocks, max_num_seqs=8, max_num_batched_tokens=max(max_len, 512))
    try:
        res = burst(s.port, [req(120) for _ in range(8)], timeout=300)
        m = parse_text(http_get(s.port, "/metrics"))
        out["faults"]["out_of_blocks_burst"] = {"pool_blocks": blocks, "requests": 8, "statuses": [r.status for r in res], "finish": [r.finish_reason for r in res],
                                                "preemptions": sample_value(m, "qwenmoe_preemptions_total") or 0.0, **state(s)}
    finally:
        s.close()

    # 5. a client that never reads (kernel buffers capped so the write blocks)
    s = started({"socket_timeout_s": 2.0, "send_buffer_bytes": 4096})
    try:
        nr = NeverReads(s.port, req(min(2000, max_len - 64)))
        t = time.monotonic()
        other = http_completion(s.port, req(8), timeout=60)
        deadline = time.monotonic() + 60
        m = {}
        while time.monotonic() < deadline:
            m = parse_text(http_get(s.port, "/metrics"))
            if sample_value(m, "qwenmoe_requests_total", {"outcome": "cancelled"}):
                break
            time.sleep(0.1)
        cancelled_after = time.monotonic() - t
        nr.close()
        out["faults"]["client_never_reads"] = {"neighbour_status": other.status, "cancelled": sample_value(m, "qwenmoe_requests_total", {"outcome": "cancelled"}) or 0.0,
                                               "cancelled_after_s": round(cancelled_after, 2), "tokens_generated": sample_value(m, "qwenmoe_generated_tokens_total") or 0.0,
                                               "asked_for": min(2000, max_len - 64), **state(s)}
    finally:
        s.close()
    for k, v in out["faults"].items():
        print(f"{k}: {json.dumps(v)[:600]}", flush=True)
    return out


def http_get(port: int, path: str) -> str:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path)
    body = c.getresponse().read().decode()
    c.close()
    return body


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenario", choices=["sweep", "overload", "faults"])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--output-len", type=int, default=48)
    p.add_argument("--rates", type=float, nargs="+", default=[1.2, 2.4, 3.6, 4.8, 6.0])
    p.add_argument("--rate", type=float, default=6.0, help="overload: the offered rate")
    p.add_argument("--queues", type=int, nargs="+", default=[8, 1000], help="overload: the max_queue values to compare")
    p.add_argument("--n-requests", type=int, default=120)
    p.add_argument("--warmup-requests", type=int, default=10)
    p.add_argument("--max-queue", type=int, default=128)
    p.add_argument("--max-num-seqs", type=int, default=16)
    p.add_argument("--num-blocks", type=int, default=256)
    p.add_argument("--max-num-batched-tokens", type=int, default=2048)
    p.add_argument("--request-timeout-s", type=float, default=120.0)
    p.add_argument("--slo-ttft", type=float, default=2.0)
    p.add_argument("--slo-tpot", type=float, default=0.12)
    p.add_argument("--cooldown-s", type=float, default=3.0)
    p.add_argument("--serve-args", default="", help='one quoted string of extra flags for scripts/serve.py, e.g. "--chunked-prefill --prefill-chunk-tokens 256"')
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)
    args.serve_args = shlex.split(args.serve_args)
    result = {"sweep": sweep, "overload": overload, "faults": faults}[args.scenario](args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
