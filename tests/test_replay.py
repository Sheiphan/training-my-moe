"""The workload replay client (`scripts/replay.py`, journal 065), against our server and against stand-ins.

vLLM and SGLang cannot run here, so a small stand-in speaks the part of their protocol that differs from ours and that would
silently corrupt a comparison: several tokens in one stream event, a final `usage` chunk with no choices, no usage at all, an
answer shorter than asked for, a rejected request. These tests say how the client *reads* such a server; they say nothing about
what the real engines send.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

from qwenmoe.config import ServeConfig, TrainConfig
from qwenmoe.infer.loadtest import HttpResult, summarize_http
from qwenmoe.infer.server import InferenceServer
from qwenmoe.infer.workload import Distribution, Workload
from qwenmoe.train.trainer import save_checkpoint
from scripts.capacity_plan import load_curve
from scripts.replay import TARGETS, main, request_bodies
from tests.test_infer_batch import TOK, model_for
from tests.test_server import build_engine


def workload(tmp_path, n=6, arrival="poisson"):
    w = Workload(arrival=arrival, rate_rps=50.0 if arrival == "poisson" else None, concurrency=None if arrival == "poisson" else 2,
                 prompt_len=Distribution("uniform", 8, 12), output_len=Distribution.constant(6), n_requests=n, warmup_requests=1, seed=3, name="t")
    path = tmp_path / f"workload_{arrival}.json"
    w.save(path)
    return path, w


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    d = tmp_path_factory.mktemp("ck")
    TOK.save(d / "tokenizer.json")
    m = model_for(max_seq_len=64)
    path = d / "step_1.pt"
    save_checkpoint(path, m, torch.optim.AdamW(m.parameters(), lr=1e-3), m.config, TrainConfig(batch_size=2, seq_len=8, total_tokens=100, device="cpu"),
                    step=1, tokenizer_meta={"tokenizer_type": "char", "tokenizer_path": str(d / "tokenizer.json")})
    corpus = d / "corpus.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog " * 50)
    return path, corpus, m


class StandIn:
    """An OpenAI-style streaming server with a chosen quirk. Keeps the bodies it received."""

    def __init__(self, per_event=2, usage=True, short_by=0, status=200):
        outer = self
        self.bodies = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                data = json.dumps({"data": [{"id": "stand-in"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                if status != 200:
                    self.send_response(status)
                    self.end_headers()
                    self.wfile.write(b'{"message": "unknown field stream_options"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                n = body["max_tokens"] - short_by
                sent = 0
                while sent < n:
                    k = min(per_event, n - sent)
                    sent += k
                    self.emit({"choices": [{"index": 0, "text": "x" * k, "finish_reason": "length" if sent == n else None}], "usage": None})
                if usage and body.get("stream_options", {}).get("include_usage"):
                    self.emit({"choices": [], "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": n}})
                self.wfile.write(b"data: [DONE]\n\n")

            def emit(self, obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def stand_in():
    made = []

    def make(**kw):
        s = StandIn(**kw)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def replay(tmp_path, checkpoint, url, *extra, target="vllm"):
    path, corpus, _ = checkpoint
    wl, _ = workload(tmp_path)
    out = tmp_path / "out.json"
    args = ["--url", url, "--target", target, "--checkpoint", str(path), "--corpus", str(corpus), "--workload", str(wl), "--cooldown-s", "0",
            "--output", str(out), *extra]
    if target != "ours":
        args += ["--model", "stand-in"]
    code = main(args)
    return code, json.loads(out.read_text()) if out.exists() else None


def test_every_target_gets_the_same_lengths_and_only_the_engines_get_ignore_eos(tmp_path):
    _, w = workload(tmp_path)
    ids = list(range(3, 27)) * 4
    ours, vllm, sglang = (request_bodies(w, ids, t, None if t == "ours" else "m") for t in ("ours", "vllm", "sglang"))
    assert [len(b["prompt"]) for b in ours] == [len(b["prompt"]) for b in vllm] == [s.prompt_len for s in w.sample()]
    assert [b["max_tokens"] for b in ours] == [b["max_tokens"] for b in sglang] == [6] * 6
    assert all(b["temperature"] == 0 and b["stream_options"] == {"include_usage": True} and isinstance(b["prompt"][0], int) for b in ours + vllm)
    assert all("ignore_eos" not in b and "model" not in b for b in ours)
    assert all(b["ignore_eos"] is True and b["model"] == "m" for b in vllm + sglang) and set(TARGETS) == {"ours", "vllm", "sglang"}
    assert request_bodies(w, ids, "vllm", "m", {"top_k": 1})[0]["top_k"] == 1


def test_tokens_are_counted_from_usage_not_from_events(tmp_path, checkpoint, stand_in):
    server = stand_in(per_event=3)                                    # 6 tokens arrive as 2 events
    code, out = replay(tmp_path, checkpoint, server.url, "--rates", "40")
    assert code == 0
    row = out["points"][0]
    assert (row["n_ok"], row["wrong_length"], row["usage_missing"], row["warnings"][:0]) == (5, 0, 0, [])
    assert not any("events" in w or "different number" in w for w in row["warnings"])
    assert server.bodies[0]["model"] == "stand-in" and server.bodies[0]["ignore_eos"] is True
    assert out["models_endpoint"] == {"data": [{"id": "stand-in"}]} and out["scenario"] == "sweep"
    window = row["window_s"]
    assert row["output_tokens_per_s"] == pytest.approx(5 * 6 / window)             # 30 tokens, not 10 events


def test_a_missing_usage_chunk_is_counted_and_warned_about(tmp_path, checkpoint, stand_in):
    code, out = replay(tmp_path, checkpoint, stand_in(per_event=3, usage=False).url)
    row = out["points"][0]
    assert code == 0 and row["usage_missing"] == 5 and any("no usage chunk" in w for w in row["warnings"])


def test_short_answers_are_warned_about(tmp_path, checkpoint, stand_in):
    code, out = replay(tmp_path, checkpoint, stand_in(short_by=2).url)            # as if ignore_eos had been ignored
    row = out["points"][0]
    assert code == 0 and row["wrong_length"] == 5 and any("different number" in w for w in row["warnings"])


def test_a_server_that_rejects_the_request_stops_the_run_with_its_message(tmp_path, checkpoint, stand_in, capsys):
    code, out = replay(tmp_path, checkpoint, stand_in(status=400).url)
    assert code == 2 and out is None and "unknown field stream_options" in capsys.readouterr().err


def test_against_our_server_and_the_file_feeds_the_capacity_plan(tmp_path, checkpoint):
    path, corpus, m = checkpoint
    srv = InferenceServer(lambda: build_engine(m, 0.002, blocks=64, seqs=4, tokens=64), ServeConfig(port=0)).start()
    try:
        assert srv.wait_ready(60)
        code, out = replay(tmp_path, checkpoint, f"http://127.0.0.1:{srv.port}", "--rates", "60", "20", "--max-num-seqs", "4", target="ours")
        assert code == 0 and [p["target_rps"] for p in out["points"]] == [20.0, 60.0]       # run and stored in ascending order
        assert all(p["n_ok"] == 5 and p["usage_missing"] == 0 and p["wrong_length"] == 0 and p["n_other"] == 0 for p in out["points"])
        curve = load_curve(tmp_path / "out.json", None, None)
        assert [pt.offered_rps for pt in curve.points] == sorted(p["offered_rps"] for p in out["points"]) and curve.max_num_seqs == 4
        assert out["knee"]["status"] in ("never_left_slo", "knee_found", "no_point_inside")
    finally:
        srv.close()


def test_closed_loop_workloads_and_a_missing_model_name_are_refused(tmp_path, checkpoint):
    path, corpus, _ = checkpoint
    closed, _ = workload(tmp_path, arrival="closed")
    base = ["--url", "http://127.0.0.1:1", "--checkpoint", str(path), "--corpus", str(corpus)]
    for args in (["--target", "ours", "--workload", str(closed)], ["--target", "vllm", "--workload", str(workload(tmp_path)[0])]):
        with pytest.raises(SystemExit):
            main(base + args)


def test_tpot_uses_the_token_count_when_there_is_one():
    r = HttpResult(0, 0.0, 2.0, 200, token_times_s=[1.0, 1.5], finish_reason="length", output_tokens=11, requested_tokens=11)
    assert r.tokens == 11 and r.tpot_s == pytest.approx((2.0 - 1.0) / 10)
    r.output_tokens = None
    assert r.tokens == 2 and r.tpot_s == pytest.approx(1.0)                      # events: the undercounting fallback
    row = summarize_http([r], 1.0)
    assert row["usage_missing"] == 1 and row["wrong_length"] == 0
