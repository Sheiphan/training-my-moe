#!/usr/bin/env python
"""Tokens per second against batch size for static batched generation (inference spec task 8).

    uv run python scripts/bench_batch.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --output runs/infer_bench/batch/ours.json
    uv run --group realmodel python scripts/bench_batch.py --hf-dir <Qwen3-1.7B folder> --device mps \\
        --output runs/infer_bench/batch/qwen3.json

For each batch size B it times `generate_batch` twice per repetition, on the same prompts: once making 1 token
(prefill plus one step) and once making N tokens. The decode step time is then `(t_N - t_1) / (N - 1)` and the
throughput is `B * N / t_N`. Two prompt scenarios: `equal` (every prompt the same length, so no padding) and
`ragged` (lengths uniform in [lo, hi], so the batch pays for padding). Greedy decoding throughout.

Also checks, once, that a ragged batch gives each row exactly what `generate()` gives it alone.

Limits: wall-clock on a laptop GPU, `n` repetitions each (printed), nothing here is a percentile.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.infer.batch import generate_batch
from qwenmoe.infer.hardware import _sync, describe_environment
from qwenmoe.model.generate import generate
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")


class Prepared:
    """Tokenizer shim: a "prompt" is the string form of an index into a list of prepared id lists, so the
    benchmark controls prompt lengths exactly (the real text tokenizer would not)."""

    def __init__(self, inner, prompts):
        self._inner, self._prompts = inner, prompts
        self.vocab_size = getattr(inner, "vocab_size", None)

    def encode(self, text):
        return list(self._prompts[int(text)])

    def decode(self, ids):
        return self._inner.decode(ids)


def timed(fn, device):
    _sync(device)
    t0 = time.perf_counter()
    out = fn()
    _sync(device)
    return time.perf_counter() - t0, out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--equal-len", type=int, default=64)
    p.add_argument("--ragged", type=int, nargs=2, default=[32, 128], metavar=("LO", "HI"))
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    if (args.checkpoint is None) == (args.hf_dir is None):
        p.error("give exactly one of --checkpoint and --hf-dir")

    device = select_device(args.device)
    if args.hf_dir is not None:
        from qwenmoe.infer.hf_import import load_qwen3

        model, tok = load_qwen3(args.hf_dir)
        label = str(args.hf_dir)
    else:
        from qwenmoe.model.transformer import QwenMoEModel

        ck = load_checkpoint(args.checkpoint)
        model = QwenMoEModel(ck["model_config"])
        model.load_state_dict(ck["model_state_dict"])
        tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
        label = str(args.checkpoint)
    model = to_inference(model, device, args.dtype)
    max_len = max(args.equal_len, args.ragged[1])
    corpus = tok.encode(CORPUS.read_text(errors="ignore")[:300_000])
    rng = random.Random(args.seed)

    def prompt(n):
        start = rng.randrange(0, len(corpus) - n)
        return corpus[start:start + n]

    result = {"model": label, "environment": describe_environment(device), "dtype": str(next(model.parameters()).dtype),
              "new_tokens": args.new_tokens, "reps": args.reps, "scenarios": {}}

    # correctness first: a ragged batch equals each row alone (the oracle for every decode path)
    lengths = [rng.randint(*args.ragged) for _ in range(4)]
    prepared = [prompt(n) for n in lengths]
    shim = Prepared(tok, prepared)
    names = [str(i) for i in range(4)]
    got = generate_batch(model, shim, names, max_new_tokens=args.new_tokens, temperature=0, device=device)
    want = [generate(model, shim, n, max_new_tokens=args.new_tokens, temperature=0, device=device, use_kv_cache=True) for n in names]
    result["parity_with_generate"] = {"rows": 4, "lengths": lengths, "equal": got == want}
    print(f"parity: 4 ragged rows {lengths}: batch == generate() alone: {got == want}")

    for scenario in ("equal", "ragged"):
        rows = []
        for B in args.batch_sizes:
            reps = []
            for rep in range(args.reps + 1):                       # first repetition is warm-up
                lens = [args.equal_len] * B if scenario == "equal" else [rng.randint(*args.ragged) for _ in range(B)]
                prepared = [prompt(n) for n in lens]
                shim = Prepared(tok, prepared)
                names = [str(i) for i in range(B)]
                t1, _ = timed(lambda: generate_batch(model, shim, names, max_new_tokens=1, temperature=0, device=device), device)
                tN, (_, st) = timed(lambda: generate_batch(model, shim, names, max_new_tokens=args.new_tokens, temperature=0,
                                                           device=device, return_stats=True), device)
                if rep == 0:
                    continue
                reps.append({"t1": t1, "tN": tN, "step": (tN - t1) / (args.new_tokens - 1),
                             "tok_per_s": B * args.new_tokens / tN, "waste": st.waste_fraction,
                             "mean_len": statistics.mean(lens), "width": st.prefill_width})
            med = lambda k: statistics.median(r[k] for r in reps)
            row = {"B": B, "step_s": med("step"), "prefill_s": med("t1"), "total_s": med("tN"), "tok_per_s": med("tok_per_s"),
                   "waste_fraction": med("waste"), "mean_prompt_len": med("mean_len"), "prefill_width": med("width"), "n": len(reps)}
            rows.append(row)
            print(f"{scenario:<6} B={B:>2}  step {row['step_s'] * 1e3:7.2f} ms  prefill+1 {row['prefill_s'] * 1e3:8.1f} ms  "
                  f"{row['tok_per_s']:7.1f} tok/s  slot waste {row['waste_fraction'] * 100:4.1f}%  (median of {len(reps)})")
        result["scenarios"][scenario] = rows
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
