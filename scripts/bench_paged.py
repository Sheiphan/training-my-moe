#!/usr/bin/env python
"""Memory reserved vs live, and the price of the gather, for the paged KV cache (inference spec task 9).

    uv run python scripts/bench_paged.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --output runs/infer_bench/paged/ours.json
    uv run --group realmodel python scripts/bench_paged.py --hf-dir <Qwen3-1.7B folder> --device mps \\
        --output runs/infer_bench/paged/qwen3.json

Three measurements, each labelled in the output:

  memory   (no model run; real `BlockPool`/`BlockTable` objects) A snapshot of `--sequences` concurrent
           sequences, each part-way through its life: prompt uniform in `--prompt`, then a uniform share of an
           output uniform in `--out-len`. For each way of reserving KV memory it reports bytes reserved, bytes
           live, and their ratio:
             contiguous, max length   every sequence reserves `max_seq_len` tokens (the pre-paging norm)
             contiguous, growing      the static batch of `generate_batch`: one tensor padded to the longest
             paged, block size b      `ceil(length / b)` blocks per sequence
  step     (model run) The decode step of `generate_batch` with the contiguous cache and with a `BlockPool`,
           alternated in one process so machine load hits both alike.
  micro    (one layer's shapes) One `append` of one token onto a cache of length T, `torch.cat` against
           write-and-gather, so the cost of paging is separated from the cost of copying.

Limits: wall-clock on one laptop; medians of `--reps`; nothing here is a percentile.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from qwenmoe.infer.precision import BYTES_PER_ELEMENT, DTYPES, add_dtype_flag, to_inference
from qwenmoe.infer import budget
from qwenmoe.infer.batch import generate_batch
from qwenmoe.infer.hardware import _sync, describe_environment
from qwenmoe.infer.paged_cache import BlockPool, BlockTable, PagedBatch, PagedLayerKVCache
from qwenmoe.model.kv_cache import LayerKVCache
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")


def snapshot_lengths(n: int, prompt: tuple[int, int], output: tuple[int, int], seed: int) -> list[int]:
    """Each sequence's current length: its prompt plus a uniform share of its output."""
    rng = random.Random(seed)
    return [rng.randint(*prompt) + int(rng.random() * rng.randint(*output)) for _ in range(n)]


def memory_table(cfg, lengths: list[int], block_sizes: list[int], dtype_bytes: int) -> dict:
    per_token = budget.kv_bytes_per_token(cfg, dtype_bytes)
    live = sum(lengths) * per_token
    rows = {"contiguous_max_length": len(lengths) * cfg.max_seq_len * per_token,
            "contiguous_growing": len(lengths) * max(lengths) * per_token}
    for bs in block_sizes:
        pool = BlockPool(sum(-(-n // bs) for n in lengths), bs)        # exactly enough blocks
        for n in lengths:
            BlockTable(pool).extend(n)
        assert pool.n_free == 0
        rows[f"paged_{bs}"] = pool.n_used * bs * per_token
    return {"kv_bytes_per_token": per_token, "live_bytes": live, "sequences": len(lengths), "max_seq_len": cfg.max_seq_len,
            "schemes": {k: {"reserved_bytes": v, "reserved_over_live": v / live} for k, v in rows.items()}}


def timed(fn, device):
    _sync(device)
    t0 = time.perf_counter()
    out = fn()
    _sync(device)
    return time.perf_counter() - t0, out


class Prepared:
    def __init__(self, inner, prompts):
        self._inner, self._prompts = inner, prompts

    def encode(self, text):
        return list(self._prompts[int(text)])

    def decode(self, ids):
        return self._inner.decode(ids)


def step_table(model, tok, device, batch_sizes, block_size, prompt_len, new_tokens, reps, seed) -> list[dict]:
    corpus = tok.encode(CORPUS.read_text(errors="ignore")[:300_000])
    rng = random.Random(seed)
    rows = []
    for B in batch_sizes:
        prepared = []
        for _ in range(B):
            s = rng.randrange(0, len(corpus) - prompt_len)
            prepared.append(corpus[s:s + prompt_len])
        shim, names = Prepared(tok, prepared), [str(i) for i in range(B)]
        blocks = B * -(-(prompt_len + new_tokens) // block_size)

        def run(paged: bool, n: int):
            pool = BlockPool(blocks, block_size) if paged else None
            return generate_batch(model, shim, names, max_new_tokens=n, temperature=0, device=device, kv_pool=pool)

        assert run(False, 4) == run(True, 4)                              # same tokens before any timing
        res = {"contiguous": [], "paged": []}
        for rep in range(reps + 1):                                       # first repetition is a warm-up
            for name, flag in (("contiguous", False), ("paged", True)):
                t1, _ = timed(lambda: run(flag, 1), device)
                tN, _ = timed(lambda: run(flag, new_tokens), device)
                if rep:
                    res[name].append((tN - t1) / (new_tokens - 1))
        row = {"B": B, "block_size": block_size, "prompt_len": prompt_len, "new_tokens": new_tokens,
               "contiguous_step_s": statistics.median(res["contiguous"]), "paged_step_s": statistics.median(res["paged"]),
               "contiguous_all": res["contiguous"], "paged_all": res["paged"]}
        rows.append(row)
        print(f"step B={B:>2}: contiguous {row['contiguous_step_s'] * 1e3:7.2f} ms   paged(b={block_size}) {row['paged_step_s'] * 1e3:7.2f} ms   "
              f"{(row['paged_step_s'] / row['contiguous_step_s'] - 1) * 100:+.1f}%   (median of {reps})")
    return rows


def micro_table(n_kv_heads, head_dim, device, batch, lengths, block_size, iters, reps, dtype=torch.float32) -> list[dict]:
    """One layer, one decode token appended to a cache that already holds T tokens."""
    rows = []
    for T in lengths:
        g = torch.Generator().manual_seed(T)
        k0 = torch.randn(batch, n_kv_heads, T, head_dim, generator=g).to(device, dtype)
        v0 = torch.randn(batch, n_kv_heads, T, head_dim, generator=g).to(device, dtype)
        k1 = torch.randn(batch, n_kv_heads, 1, head_dim, generator=g).to(device, dtype)
        v1 = torch.randn(batch, n_kv_heads, 1, head_dim, generator=g).to(device, dtype)

        flat = LayerKVCache()
        flat.k, flat.v = k0, v0

        def cat_once():
            flat.k, flat.v = k0, v0                                       # reset to length T (a pointer assignment)
            return flat.append(k1, v1)

        pool = BlockPool(batch * (-(-(T + 1) // block_size)), block_size)
        pb = PagedBatch(pool, batch, 1, torch.device(device))
        paged = PagedLayerKVCache(pb, n_kv_heads, head_dim, dtype)
        pb.begin_step(T)
        paged.append(k0, v0)

        def begin_only():
            pb.begin_step(1)                                              # host: extend tables, build index tensors (once per STEP)
            pb._step, pb._layers_left = None, 0                           # discard the step without appending
            for t in pb.tables:
                t.truncate(T)

        def paged_once():
            pb.begin_step(1)
            out = paged.append(k1, v1)                                    # device: write 1 token, gather T+1 (once per LAYER)
            for t in pb.tables:
                t.truncate(T)                                             # back to T so every call sees the same length
            return out

        assert torch.equal(cat_once()[0], paged_once()[0])                # the two return the same keys before timing
        res = {}
        for name, fn in (("cat", cat_once), ("begin", begin_only), ("paged", paged_once)):
            ts = []
            for rep in range(reps + 1):
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                _sync(device)
                if rep:
                    ts.append((time.perf_counter() - t0) / iters)
            res[name] = statistics.median(ts)
        bytes_out = 2 * batch * n_kv_heads * (T + 1) * head_dim * 4
        row = {"T": T, "batch": batch, "cat_s": res["cat"], "begin_s": res["begin"], "paged_s": res["paged"],
               "append_s": max(res["paged"] - res["begin"], 0.0), "bytes_returned": bytes_out}
        rows.append(row)
        print(f"micro T={T:>5}: cat {res['cat'] * 1e6:8.1f} us   per step: begin {res['begin'] * 1e6:8.1f} us   per layer: append "
              f"{row['append_s'] * 1e6:8.1f} us (x{row['append_s'] / res['cat']:.2f} of cat)   ({bytes_out / 1e6:.1f} MB returned)")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--sequences", type=int, default=64)
    p.add_argument("--prompt", type=int, nargs=2, default=[32, 128])
    p.add_argument("--out-len", type=int, nargs=2, default=[16, 128], dest="out_range")
    p.add_argument("--block-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128])
    p.add_argument("--step-batches", type=int, nargs="+", default=[1, 8])
    p.add_argument("--step-block-size", type=int, default=16)
    p.add_argument("--micro-lengths", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip", nargs="*", default=[], choices=["memory", "step", "micro"])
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
    cfg = model.config
    result = {"model": label, "environment": describe_environment(device), "dtype": str(next(model.parameters()).dtype)}

    if "memory" not in args.skip:
        lengths = snapshot_lengths(args.sequences, tuple(args.prompt), tuple(args.out_range), args.seed)
        result["memory"] = memory_table(cfg, lengths, args.block_sizes, BYTES_PER_ELEMENT[args.dtype])
        result["memory"]["lengths"] = lengths
        m = result["memory"]
        print(f"memory: {len(lengths)} sequences, lengths {min(lengths)}..{max(lengths)} (mean {statistics.mean(lengths):.1f}), "
              f"live {m['live_bytes'] / 1e6:.1f} MB, {m['kv_bytes_per_token']:,} B/token")
        for name, v in m["schemes"].items():
            print(f"  {name:<24} reserved {v['reserved_bytes'] / 1e6:9.1f} MB   reserved/live {v['reserved_over_live']:6.3f}")
    if "step" not in args.skip:
        result["step"] = step_table(model, tok, device, args.step_batches, args.step_block_size, 64, 32, args.reps, args.seed)
    if "micro" not in args.skip:
        kvh = getattr(cfg, "n_kv_heads")
        result["micro"] = micro_table(kvh, cfg.d_model // cfg.n_heads, device, args.micro_batch, args.micro_lengths,
                                      args.step_block_size, 20, args.reps, DTYPES[args.dtype])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
