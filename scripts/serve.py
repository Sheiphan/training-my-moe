#!/usr/bin/env python
"""Serve a model over HTTP: `/v1/completions` (with SSE streaming), `/healthz`, `/readyz`, `/metrics` (inference spec task 18).

    uv run python scripts/serve.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps --port 8000
    curl -s localhost:8000/v1/completions -d '{"prompt": "The", "max_tokens": 20}'
    curl -sN localhost:8000/v1/completions -d '{"prompt": "The", "max_tokens": 20, "stream": true}'
    curl -s localhost:8000/readyz ; curl -s localhost:8000/metrics
    uv run --group realmodel python scripts/serve.py --hf-dir <Qwen3-1.7B folder> --max-seq-len 512 --device mps

The socket is bound *before* the model loads, so `/healthz` answers (200) while `/readyz` says 503 `loading`; `/readyz` turns
200 after the model is loaded, one warm-up request has run and the engine loop is running. SIGTERM or SIGINT starts a drain:
no new requests (503 + Retry-After), in-flight ones finish for up to `--drain-grace-s`, the rest are cancelled, and the process
exits 0. Every `EngineConfig` flag of `scripts/bench_engine.py` (`--max-queue`, `--prefix-caching`, ...) works here too. The
request/response subset is documented in `qwenmoe/infer/server.py` (`COMPLETIONS_SUBSET`).

`--port 0` picks a free port and prints it (`listening on http://HOST:PORT`), which is how the tests start it.
"""
from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.config import EngineConfig, ServeConfig
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.server import InferenceServer
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

try:
    from scripts.bench_engine import add_engine_flags, engine_config
except ImportError:                                          # run as `python scripts/serve.py`: the scripts directory is on the path
    from bench_engine import add_engine_flags, engine_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--max-seq-len", type=int, default=4096, help="context cap for --hf-dir (the pool must hold one full sequence)")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--model-name", default=None, help="the `model` field of responses (default: the checkpoint or folder name)")
    p.add_argument("--warmup-prompt", default="the quick brown fox")
    d = ServeConfig()
    p.add_argument("--host", default=d.host)
    p.add_argument("--port", type=int, default=d.port)
    p.add_argument("--request-timeout-s", type=float, default=d.request_timeout_s,
                   help="a request still unfinished this long after it arrived is aborted (504 / finish_reason timeout)")
    p.add_argument("--drain-grace-s", type=float, default=d.drain_grace_s, help="SIGTERM: in-flight requests get this long, then are cancelled")
    p.add_argument("--retry-after-s", type=int, default=d.retry_after_s, help="the Retry-After header of every 429 and 503")
    p.add_argument("--socket-timeout-s", type=float, default=d.socket_timeout_s,
                   help="a connection that cannot be written to (a client that never reads) or sits idle this long is dropped, which cancels its request")
    p.add_argument("--send-buffer-bytes", type=int, default=d.send_buffer_bytes,
                   help="SO_SNDBUF per connection (default: the OS's): bounds what the kernel holds for a client that never reads")
    p.add_argument("--stall-timeout-s", type=float, default=d.stall_timeout_s,
                   help="watchdog: /healthz fails and /readyz goes 503 if the engine loop finishes no iteration for this long (default: off)")
    add_engine_flags(p)
    return p


def serve_config(args: argparse.Namespace) -> ServeConfig:
    return ServeConfig(host=args.host, port=args.port, request_timeout_s=args.request_timeout_s,
                       drain_grace_s=args.drain_grace_s, retry_after_s=args.retry_after_s,
                       socket_timeout_s=args.socket_timeout_s, stall_timeout_s=args.stall_timeout_s,
                       send_buffer_bytes=args.send_buffer_bytes)


def engine_factory(args: argparse.Namespace, config: EngineConfig):
    """The function the engine thread calls: load, build, return an `Engine` that has a tokenizer."""
    def build() -> Engine:
        device = select_device(args.device)
        if args.hf_dir is not None:
            from qwenmoe.infer.hf_import import load_qwen3

            model, tok = load_qwen3(args.hf_dir, max_seq_len=args.max_seq_len)
        else:
            from qwenmoe.model.transformer import QwenMoEModel

            ck = load_checkpoint(args.checkpoint)
            model = QwenMoEModel(ck["model_config"])
            model.load_state_dict(ck["model_state_dict"])
            tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
        return Engine.from_model(to_inference(model, device, args.dtype), config, tokenizer=tok)
    return build


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    if (args.checkpoint is None) == (args.hf_dir is None):
        p.error("give exactly one of --checkpoint and --hf-dir")
    name = args.model_name or (args.checkpoint.stem if args.checkpoint is not None else args.hf_dir.name)
    server = InferenceServer(engine_factory(args, engine_config(args)), serve_config(args), model_name=name,
                             warmup_prompt=args.warmup_prompt).start()
    print(f"listening on http://{server.serve.host}:{server.port} (loading the model; /readyz is 503 until it is warm)", flush=True)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())                  # a handler must not block: it only wakes the main thread
    announced = False
    while not stop.is_set():
        if not announced and server.wait_ready(0.1):
            print("ready", flush=True)
            announced = True
        elif server.fatal is not None:
            print(f"engine failed: {server.fatal!r}", file=sys.stderr, flush=True)
            server.close()
            return 1
        else:
            stop.wait(0.1)
    print(f"draining (grace {server.serve.drain_grace_s}s)", flush=True)
    summary = server.shutdown()
    print(f"stopped: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
