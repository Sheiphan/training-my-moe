#!/usr/bin/env python
"""What does the engine cost when there is nothing to batch?  (inference spec task 10)

    uv run python scripts/bench_engine_overhead.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps

One request (a 64-token prompt, 48 new tokens, greedy) alone, through three paths, alternated in one process so
machine load hits all alike: `generate()`, `generate_batch` at B=1 with the contiguous cache, and the engine with
nobody else in it. Time per output token is `(last token time - first token time) / (n - 1)`. With a single request
there is no batching to win, so any gap between the paths is overhead: the paged cache's gather, the scheduler,
building tensors every iteration, and the sampling copy. Wall-clock, medians of `--reps`.

Then a closed loop: `c` clients each keep one request outstanding (64-token prompt, 48 new tokens), for `c` in
`--concurrency`. That is the engine's per-token latency and throughput against how many requests it holds at once,
the engine's version of task 8's step-time table, with no arrival randomness in it.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.config import EngineConfig
from qwenmoe.infer.batch import generate_batch
from qwenmoe.infer.bench import MonotonicClock, summarize
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.engine_bench import _IdsTokenizer, run_engine_workload
from qwenmoe.infer.workload import Distribution, Workload
from qwenmoe.infer.hardware import _sync
from qwenmoe.infer.request import SamplingParams
from qwenmoe.model.generate import generate
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--new-tokens", type=int, default=48)
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--concurrency", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    args = p.parse_args()
    device = select_device(args.device)
    from qwenmoe.model.transformer import QwenMoEModel

    ck = load_checkpoint(args.checkpoint)
    model = QwenMoEModel(ck["model_config"])
    model.load_state_dict(ck["model_state_dict"])
    tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
    model = to_inference(model, device, args.dtype)
    corpus = tok.encode(CORPUS.read_text(errors="ignore")[:50_000])
    ids = corpus[1000:1000 + args.prompt_len]
    shim = _IdsTokenizer([ids])
    n = args.new_tokens

    def hooked(times):
        def on_forward(*_):                                             # must return None: a returned value would replace the output
            _sync(device)
            times.append(clock.now())
        return model.register_forward_hook(on_forward)

    def via_generate():
        times = []
        h = hooked(times)
        try:
            generate(model, shim, "0", max_new_tokens=n, temperature=0.0, device=device, use_kv_cache=True)
        finally:
            h.remove()
        return times

    def via_batch():
        times = []
        h = hooked(times)
        try:
            generate_batch(model, shim, ["0"], max_new_tokens=n, temperature=0.0, device=device)
        finally:
            h.remove()
        return times

    def via_engine():
        eng = Engine.from_model(model, EngineConfig(), clock)
        r = eng.add_request(ids, SamplingParams(max_new_tokens=n))
        eng.run_until_idle()
        return r.token_times

    clock = MonotonicClock()
    paths = {"generate()": via_generate, "generate_batch B=1": via_batch, "engine, alone": via_engine}
    res = {k: [] for k in paths}
    for rep in range(args.reps + 1):                                    # first repetition warms up
        for name, fn in paths.items():
            t = fn()
            assert len(t) == n
            if rep:
                res[name].append((t[-1] - t[0]) / (n - 1))
    for name, v in res.items():
        print(f"{name:<20} time per output token: median {statistics.median(v) * 1e3:7.2f} ms   all {[round(x * 1e3, 1) for x in v]}")


    print()
    for c in args.concurrency:
        w = Workload(arrival="closed", rate_rps=None, concurrency=c, prompt_len=Distribution.constant(args.prompt_len),
                     output_len=Distribution.constant(n), n_requests=4 * c + c, warmup_requests=c, seed=1, name=f"closed{c}")
        eng = Engine.from_model(model, EngineConfig(max_num_seqs=max(c, 1)), MonotonicClock())
        records, info = run_engine_workload(w, eng, corpus)
        s = summarize(records)
        print(f"closed loop, {c:>2} clients: TPOT p50 {s['tpot_s']['p50'] * 1e3:7.2f} ms   {s['output_tokens_per_s']:7.1f} tok/s   "
              f"mean running {info['mean_running']:5.2f}   ({s['n_measured']} measured requests)")


if __name__ == "__main__":
    main()
