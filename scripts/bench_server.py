#!/usr/bin/env python
"""What does putting HTTP in front of the engine cost? (inference spec task 18, experiment; journal 063)

    uv run python scripts/bench_server.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --concurrency 1 4 --n-requests 24 --output runs/infer_bench/server/ours.json
    uv run python scripts/bench_server.py --checkpoint <tiny ckpt> --device cpu --floor-only     # the per-request / per-token floor

The same closed-loop workload (same prompts, same output length, same engine config) is run four ways, and each pair of
neighbouring rows differs in one thing:

  inproc-ids    `Engine` with no tokenizer, driven in this process: token ids in, token ids out. The engine's own cost.
  inproc-text   the same, with a tokenizer on the engine: adds *incremental detokenization* (journal 058) and nothing else.
  http          `POST /v1/completions` (`stream: false`) from a **separate client process**: adds HTTP framing, JSON,
                tokenizing the prompt text, the engine thread's queues, and a socket per request.
  http-stream   `stream: true`: one SSE event per token, so a socket write and a client read per token.

The client is a separate process on purpose: a client thread in the server's process would take the interpreter lock from the
engine thread and the benchmark would measure Python threads fighting, not HTTP. It shares the machine's CPU cores with the
server, which is also true of a real client on the same host and is why timings here are *noisy* (a laptop; repeat before
believing a few percent).

`--floor-only` skips the real workload and measures what HTTP costs when the model costs ~nothing, which separates the
two overheads: a **per-request** one (a `GET /healthz` round trip, and a `max_tokens=1` completion against the same one done
in-process) and a **per-token** one (a long streamed completion against the in-process one; the difference divided by the tokens).
Everything printed is MEASURED on this machine; nothing is extrapolated to another one.
"""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.config import ServeConfig
from qwenmoe.infer.bench import MonotonicClock, RequestRecord, percentile, summarize
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.engine_bench import run_engine_workload
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.metrics import parse_text, sample_value
from qwenmoe.infer.request import SamplingParams
from qwenmoe.infer.server import InferenceServer
from qwenmoe.infer.workload import Distribution, Workload, materialize_prompt
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

try:
    from scripts.bench_engine import CORPUS, add_engine_flags, engine_config
except ImportError:                                          # run as `python scripts/bench_server.py`
    from bench_engine import CORPUS, add_engine_flags, engine_config


# ---- the client process -----------------------------------------------------------------------------------------------

def run_client(args) -> None:
    """Closed loop: `--concurrency` threads each take the next request, send it, wait for the whole answer, repeat.
    Prints the records as JSON on stdout. Times are this process's monotonic clock."""
    specs = json.loads(Path(args.specs).read_text())
    t0 = time.monotonic()
    records: list[dict] = []
    lock = threading.Lock()
    todo = list(range(len(specs)))

    def worker() -> None:
        c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)         # one keep-alive connection per client
        while True:
            with lock:
                if not todo:
                    return
                i = todo.pop(0)
            spec = specs[i]
            body = json.dumps({"prompt": spec["prompt"], "max_tokens": spec["max_tokens"], "stream": args.stream})
            arrival = time.monotonic() - t0
            times: list[float] = []
            err = None
            n_prompt = None
            try:
                c.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
                r = c.getresponse()
                if r.status != 200:
                    err = f"HTTP {r.status}"
                    r.read()
                elif args.stream:
                    for line in r:
                        if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                            times.append(time.monotonic() - t0)
                    c.close()                                # a stream ends with the connection (Connection: close); reconnect
                    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
                else:
                    n_prompt = json.loads(r.read())["usage"]["prompt_tokens"]
            except Exception as exc:                          # noqa: BLE001 - a failed request is a data point, not a crash
                err = repr(exc)
                c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
            finish = time.monotonic() - t0
            with lock:
                records.append({"request_id": spec["id"], "warmup": spec["warmup"], "arrival_s": arrival, "start_s": arrival,
                                "finish_s": finish, "token_times_s": times, "prompt_tokens": n_prompt or spec["prompt_tokens"],
                                "output_tokens": spec["max_tokens"], "error": err})

    threads = [threading.Thread(target=worker) for _ in range(args.concurrency[0])]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print(json.dumps(sorted(records, key=lambda r: r["request_id"])))


# ---- the server side --------------------------------------------------------------------------------------------------

def spawn_client(port: int, specs: list[dict], concurrency: int, stream: bool, tmp: Path) -> list[RequestRecord]:
    path = tmp / "specs.json"
    path.write_text(json.dumps(specs))
    out = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--client", "--port", str(port), "--specs", str(path),
                          "--concurrency", str(concurrency)] + (["--stream"] if stream else []),
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"the client process failed:\n{out.stderr[-2000:]}")
    return [RequestRecord(**r) for r in json.loads(out.stdout)]


def brief(records: list[RequestRecord], extra: dict | None = None) -> dict:
    s = summarize(records)
    pick = lambda d, k: (d or {}).get(k)  # noqa: E731
    return {"n": s["n_measured"], "failed": s["n_failed"], "window_s": s.get("window_s"), "tok_per_s": s.get("output_tokens_per_s"),
            "e2e_p50": pick(s.get("e2e_s"), "p50"), "e2e_p95": pick(s.get("e2e_s"), "p95"),
            "ttft_p50": pick(s.get("ttft_s"), "p50"), "ttft_p95": pick(s.get("ttft_s"), "p95"), **(extra or {})}


def counter(server: InferenceServer, name: str) -> float:
    return sample_value(parse_text(server.metrics.render()), "qwenmoe_" + name) or 0.0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--client", action="store_true", help="(internal) run as the load-generating client process")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--specs", default=None)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    p.add_argument("--n-requests", type=int, default=24)
    p.add_argument("--warmup-requests", type=int, default=4)
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--output-len", type=int, default=32)
    p.add_argument("--floor-only", action="store_true")
    p.add_argument("--floor-reps", type=int, default=200)
    p.add_argument("--floor-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--output", type=Path, default=None)
    add_engine_flags(p)
    args = p.parse_args(argv)
    if args.client:
        return run_client(args)
    if args.checkpoint is None:
        p.error("--checkpoint is required")

    import tempfile

    from qwenmoe.model.transformer import QwenMoEModel

    device = select_device(args.device)
    ck = load_checkpoint(args.checkpoint)
    model = QwenMoEModel(ck["model_config"])
    model.load_state_dict(ck["model_state_dict"])
    model = to_inference(model, device, args.dtype)
    tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
    config = engine_config(args)
    result: dict = {"model": str(args.checkpoint), "environment": describe_environment(device), "dtype": args.dtype, "engine_config": dataclasses.asdict(config),
                    "max_seq_len": model.config.max_seq_len, "prompt_len": args.prompt_len, "output_len": args.output_len,
                    "n_requests": args.n_requests, "warmup_requests": args.warmup_requests, "rows": []}
    tmp = Path(tempfile.mkdtemp(prefix="bench_server_"))

    corpus = CORPUS.read_text(errors="ignore")[:300_000] if CORPUS.exists() else "the quick brown fox jumps over the lazy dog. " * 4000
    corpus_ids = [] if args.floor_only else tok.encode(corpus)      # a character tokenizer cannot encode arbitrary text; the floor needs no corpus

    def make_specs(w: Workload) -> list[dict]:
        out = []
        for s in w.sample():
            ids = materialize_prompt(s, corpus_ids, 0)
            out.append({"id": s.request_id, "warmup": s.request_id < w.warmup_requests, "prompt": tok.decode(ids),
                        "prompt_tokens": len(ids), "max_tokens": s.output_len, "ids": ids})
        return out

    def batch_info(rows: list[dict]) -> dict:
        """What the engine's iterations looked like: if HTTP shrinks the batch (a slot idles between a response and the next request),
        mean_running drops below the number of clients."""
        rows = [r for r in rows if r["decode_tokens"] or r["prefill_tokens"]]
        return {"iterations": len(rows), "mean_running": sum(r["running"] for r in rows) / len(rows) if rows else None,
                "mean_decode_rows": sum(r["decode_tokens"] for r in rows) / len(rows) if rows else None}

    def in_process(w: Workload, with_tokenizer: bool) -> tuple[list[RequestRecord], dict]:
        eng = Engine.from_model(model, config, MonotonicClock(), tokenizer=tok if with_tokenizer else None)
        recs = run_engine_workload(w, eng, corpus_ids)[0]
        return recs, batch_info(eng.stats)

    def serving(factory, fn):
        server = InferenceServer(factory, ServeConfig(port=0), model_name="bench").start()
        try:
            assert server.wait_ready(600), server.fatal
            return fn(server)
        finally:
            server.close()

    if not args.floor_only:
        for conc in args.concurrency:
            w = Workload(arrival="closed", concurrency=conc, prompt_len=Distribution.constant(args.prompt_len),
                         output_len=Distribution.constant(args.output_len), n_requests=args.n_requests,
                         warmup_requests=args.warmup_requests, seed=args.seed, name=f"c{conc}")
            specs = make_specs(w)
            rows = {}
            for name, with_tok in (("inproc-ids", False), ("inproc-text", True)):
                recs, info = in_process(w, with_tok)
                rows[name] = brief(recs, info)

            def over_http(stream: bool):
                sink_rows: list[dict] = []

                def go(server):
                    before = counter(server, "generated_tokens_total")
                    recs = spawn_client(server.port, specs, conc, stream, tmp)
                    made = counter(server, "generated_tokens_total") - before
                    return brief(recs, {"server_tokens": made, "expected_tokens": sum(s["max_tokens"] for s in specs), **batch_info(sink_rows)})
                return serving(lambda: Engine.from_model(model, config, tokenizer=tok, stats_sink=sink_rows.append), go)

            rows["http"] = over_http(False)
            rows["http-stream"] = over_http(True)
            for name, row in rows.items():
                row["system"], row["concurrency"] = name, conc
                result["rows"].append(row)
                f = lambda x, n=3: "   -  " if x is None else f"{x:.{n}f}"  # noqa: E731
                print(f"c={conc:<2} {name:<12} {f(row['tok_per_s'], 1):>7} tok/s  e2e p50 {f(row['e2e_p50'])} p95 {f(row['e2e_p95'])}  "
                      f"ttft p50 {f(row['ttft_p50'])}  failed {row['failed']}  mean running {f(row.get('mean_running'), 2)} of {conc}  iterations {row.get('iterations')}", flush=True)

    # ---- the floor: per-request and per-token cost with the model as cheap as it gets ----------------------------------
    floor: dict = {}
    n_tok = args.floor_tokens

    def floor_go(server):
        def conn():
            return http.client.HTTPConnection("127.0.0.1", server.port, timeout=300)

        c = conn()
        lat = []
        for _ in range(args.floor_reps):
            t = time.perf_counter()
            c.request("GET", "/healthz")
            c.getresponse().read()
            lat.append(time.perf_counter() - t)
        floor["healthz_s"] = {"p50": percentile(lat, 50), "p95": percentile(lat, 95)}
        prompt = "the quick brown"

        def post(max_tokens, stream=False):
            cc = conn()
            t = time.perf_counter()
            cc.request("POST", "/v1/completions", body=json.dumps({"prompt": prompt, "max_tokens": max_tokens, "stream": stream}))
            r = cc.getresponse()
            first = None
            if stream:
                for line in r:
                    if first is None:
                        first = time.perf_counter() - t
            else:
                r.read()
            dt = time.perf_counter() - t
            cc.close()
            return dt, first
        for kind, mt, stream in (("complete_1_token_s", 1, False), (f"complete_{n_tok}_tokens_s", n_tok, False), (f"stream_{n_tok}_tokens_s", n_tok, True)):
            xs = [post(mt, stream)[0] for _ in range(max(10, args.floor_reps // 10))]
            floor[kind] = {"p50": percentile(xs, 50), "p95": percentile(xs, 95)}
        return None

    serving(lambda: Engine.from_model(model, config, tokenizer=tok), floor_go)
    # the same requests with no HTTP: add_request, step until idle, in this process
    eng = Engine.from_model(model, config, MonotonicClock(), tokenizer=tok)
    ids = tok.encode("the quick brown")

    def direct(mt):
        t = time.perf_counter()
        eng.add_request(ids, SamplingParams(max_new_tokens=mt))
        eng.run_until_idle()
        eng.requests.clear()
        return time.perf_counter() - t
    for kind, mt in (("direct_1_token_s", 1), (f"direct_{n_tok}_tokens_s", n_tok)):
        xs = [direct(mt) for _ in range(max(10, args.floor_reps // 10))]
        floor[kind] = {"p50": percentile(xs, 50), "p95": percentile(xs, 95)}
    floor["http_per_request_overhead_s"] = floor["complete_1_token_s"]["p50"] - floor["direct_1_token_s"]["p50"]
    floor["http_per_token_overhead_complete_s"] = ((floor[f"complete_{n_tok}_tokens_s"]["p50"] - floor["complete_1_token_s"]["p50"])
                                                   - (floor[f"direct_{n_tok}_tokens_s"]["p50"] - floor["direct_1_token_s"]["p50"])) / (n_tok - 1)
    floor["http_per_token_overhead_stream_s"] = ((floor[f"stream_{n_tok}_tokens_s"]["p50"] - floor["complete_1_token_s"]["p50"])
                                                 - (floor[f"direct_{n_tok}_tokens_s"]["p50"] - floor["direct_1_token_s"]["p50"])) / (n_tok - 1)
    result["floor"] = floor
    for k, v in floor.items():
        print(f"floor {k}: {v}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
