#!/usr/bin/env python
"""Per-request sampling and streaming, measured on both models.  (inference spec task 13)

    uv run python scripts/bench_streaming.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --output runs/infer_bench/streaming/ours.json
    uv run --group realmodel python scripts/bench_streaming.py --hf-dir <Qwen3-1.7B folder> --max-seq-len 512 \\
        --device mps --output runs/infer_bench/streaming/qwen3.json

Four measurements (`--only` picks some).

  boundary   How often a token ends in the middle of a UTF-8 character, for the model's own tokenizer, on a few short
             texts in several scripts (written for this test, so the counts describe *those strings*, not a corpus) and on
             300k characters of the English training corpus. Decoding each token alone against the incremental stream.
  parity     `--seeds` seeded sampled requests (temperature 1, top-k 40) run (a) alone in the engine, (b) in a batch with
             three other requests of different settings, (c) by `generate()` driven by the same seed. Equal token for
             token? This is exact by construction on CPU; on a GPU the batch changes the matmul shapes, so it is a
             measurement. Greedy requests run the same way for contrast.
  holdback   Real generated text through stop strings: how often text is withheld, how much, and whether the streamed
             text equals the full text cut at the first stop (`reference_truncate`).
  samplecost One sampled token per row costs how much host+device time, against the batched argmax a greedy batch takes.

Limits: one loaded laptop; `boundary`, `parity` and `holdback` count things and do not depend on timing, `samplecost` does.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

from qwenmoe.infer.precision import DTYPES, add_dtype_flag, to_inference
from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import MonotonicClock
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.request import SamplingParams
from qwenmoe.infer.streaming import TokenStream, reference_truncate
from qwenmoe.model.generate import _sample_next, filter_top_k, generate
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")
REPL = "�"

# Short texts written for this measurement (not a corpus): each exercises a different multi-byte case.
SAMPLES = {
    "english": "The price rose by five percent last year.",
    "accents": "Café crème, naïve façade, über and señor.",
    "currency": "It costs €5, £8 or ¥12 (about $9).",
    "cjk": "日本語の文章と中文的句子。",
    "cyrillic": "Привет, мир! Это тест.",
    "emoji": "Great job \U0001F44D\U0001F389 see you \U0001F60A",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--only", nargs="+", choices=["boundary", "parity", "holdback", "samplecost"], default=None)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--new-tokens", type=int, default=24)
    p.add_argument("--prompt-len", type=int, default=32)
    p.add_argument("--hold-requests", type=int, default=16)
    p.add_argument("--hold-tokens", type=int, default=64)
    p.add_argument("--cost-reps", type=int, default=100)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--output", type=Path, default=None)
    return p


def engine_for(model, tok, max_seq_len) -> Engine:
    cfg = EngineConfig(block_size=16, max_num_seqs=8, max_num_batched_tokens=max(2048, max_seq_len), prefill_chunk_tokens=256)
    return Engine.from_model(model, cfg, MonotonicClock(), tokenizer=tok)


# ---- boundary ------------------------------------------------------------------------------------------------------------

def stream_text(tok, ids) -> tuple[str, int]:
    s = TokenStream(tok)
    out, silent = "", 0
    for i in ids:
        piece, _ = s.push(i)
        out += piece
        silent += piece == ""
    return out + s.flush(), silent


def boundary(tok, corpus_text) -> dict:
    rows = {}
    for name, text in SAMPLES.items():
        ids = tok.encode(text)
        naive = "".join(tok.decode([i]) for i in ids)
        streamed, silent = stream_text(tok, ids)
        rows[name] = {"chars": len(text), "tokens": len(ids), "broken_tokens": sum(REPL in tok.decode([i]) for i in ids),
                      "naive_replacement_chars": naive.count(REPL), "streamed_replacement_chars": streamed.count(REPL),
                      "naive_equals_text": naive == text, "streamed_equals_text": streamed == text,
                      "streamed_equals_whole_decode": streamed == tok.decode(ids), "silent_tokens": silent}
        print(f"boundary {name:9s} {len(ids):3d} tokens, broken alone {rows[name]['broken_tokens']:3d}, "
              f"naive U+FFFD {rows[name]['naive_replacement_chars']:3d}, streamed U+FFFD {rows[name]['streamed_replacement_chars']}, "
              f"streamed==text {rows[name]['streamed_equals_text']}", flush=True)
    ids = tok.encode(corpus_text)
    broken = sum(REPL in tok.decode([i]) for i in ids)
    rows["corpus"] = {"chars": len(corpus_text), "tokens": len(ids), "broken_tokens": broken}
    print(f"boundary corpus    {len(ids)} tokens of {len(corpus_text)} chars, broken alone {broken}", flush=True)
    return rows


# ---- parity ---------------------------------------------------------------------------------------------------------------

class IdsTok:
    """Lets `generate()` (which takes a string) run on ids: the "text" is the ids joined by commas."""

    def encode(self, text):
        return [int(x) for x in text.split(",")]

    def decode(self, ids):
        return ",".join(str(i) for i in ids)


def generate_alone(model, prompt, n, seed, device, **kw):
    g = torch.Generator().manual_seed(seed)
    out = generate(model, IdsTok(), ",".join(map(str, prompt)), max_new_tokens=n, device=device, use_kv_cache=True, generator=g, **kw)
    return [int(x) for x in out.split(",")][len(prompt):]


def run_engine(model, tok, max_seq_len, specs):
    """specs: list of (prompt, SamplingParams, arrival_order_index). Returns output ids per spec, in order."""
    eng = engine_for(model, tok, max_seq_len)
    reqs = [eng.add_request(p, sp) for p, sp in specs]
    eng.run_until_idle()
    return [r.output_ids for r in reqs]


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def parity(model, tok, corpus, args, device, max_seq_len) -> dict:
    rng = random.Random(args.seed)

    def prompt(n):
        s = rng.randrange(0, len(corpus) - n)
        return corpus[s:s + n]

    out = {}
    for mode, kw in (("sampled", dict(temperature=1.0, top_k=40)), ("greedy", dict(temperature=0.0))):
        rows = []
        for k in range(args.seeds):
            seed = 1000 + k
            target = prompt(args.prompt_len)
            sp = SamplingParams(max_new_tokens=args.new_tokens, seed=seed, **kw)
            alone = run_engine(model, tok, max_seq_len, [(target, sp)])[0]
            mates = [(prompt(args.prompt_len + 7 * j), SamplingParams(max_new_tokens=args.new_tokens + 3 * j, temperature=t, top_p=tp, seed=seed + 7 + j))
                     for j, (t, tp) in enumerate([(0.0, None), (0.7, 0.9), (1.3, None)])]
            batched = run_engine(model, tok, max_seq_len, [mates[0], (target, sp), mates[1], mates[2]])[1]
            solo = generate_alone(model, target, args.new_tokens, seed, device, **kw)
            rows.append({"seed": seed, "alone_eq_batched": alone == batched, "alone_eq_generate": alone == solo,
                         "first_diff_batched": first_diff(alone, batched), "first_diff_generate": first_diff(alone, solo)})
        n = len(rows)
        summary = {"requests": n, "alone_eq_batched": sum(r["alone_eq_batched"] for r in rows),
                   "alone_eq_generate": sum(r["alone_eq_generate"] for r in rows), "rows": rows}
        out[mode] = summary
        print(f"parity {mode:7s}: {n} requests x {args.new_tokens} tokens: alone == batched {summary['alone_eq_batched']}/{n}, "
              f"alone == generate() {summary['alone_eq_generate']}/{n}   first differences: "
              f"{[(r['seed'], r['first_diff_batched'], r['first_diff_generate']) for r in rows if not (r['alone_eq_batched'] and r['alone_eq_generate'])]}", flush=True)
    return out


# ---- holdback -------------------------------------------------------------------------------------------------------------

def holdback(model, tok, corpus, args, max_seq_len) -> dict:
    rng = random.Random(args.seed + 1)
    out = {}
    for label, stops in (("newline", ("\n",)), ("blank line", ("\n\n",)), ("sentence start", (". The",)), ("two strings", ("\n\n", ". The"))):
        eng = engine_for(model, tok, max_seq_len)
        reqs = []
        for k in range(args.hold_requests):
            s = rng.randrange(0, len(corpus) - args.prompt_len)
            reqs.append(eng.add_request(corpus[s:s + args.prompt_len], SamplingParams(
                max_new_tokens=args.hold_tokens, temperature=0.8, top_k=40, seed=2000 + k, stop_strings=stops)))
        held_events = max_held = events_with_token = 0
        while eng.has_unfinished:
            evs = eng.step()
            for e in evs:
                r = eng.requests[e.request_id]
                if e.token_id is None or r.stream is None or r.stream.filter is None:
                    continue
                events_with_token += 1
                h = len(r.stream.filter.held)
                held_events += h > 0
                max_held = max(max_held, h)
        mismatches = 0
        for r in reqs:
            full = tok.decode([t for t in r.output_ids if t not in r.params.stop_token_ids])
            mismatches += r.stream.text != reference_truncate(full, stops)
        row = {"stops": list(stops), "requests": len(reqs), "ended_by_stop_string": sum(r.stream.stopped for r in reqs),
               "mean_tokens": statistics.mean(len(r.output_ids) for r in reqs), "events": events_with_token,
               "events_with_text_held": held_events, "max_held_chars": max_held, "mismatches_vs_reference": mismatches}
        out[label] = row
        print(f"holdback {label:15s} {row['ended_by_stop_string']}/{row['requests']} ended by the stop string, mean {row['mean_tokens']:.1f} tokens, "
              f"text held after {held_events}/{events_with_token} tokens (max {max_held} chars), mismatches vs reference {mismatches}", flush=True)
    return out


# ---- samplecost -----------------------------------------------------------------------------------------------------------

def samplecost(vocab, device, args) -> dict:
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(8, vocab, generator=g).to(device, DTYPES[args.dtype])       # sampling sees the model's logit precision
    history = torch.randint(0, vocab, (256,)).to(device)
    own = torch.Generator().manual_seed(1)                  # made once: the cost measured is the draw, not building a generator

    def timed(fn):
        for _ in range(20):
            fn()
        ts = []
        for _ in range(args.cost_reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return statistics.median(ts) * 1e3

    configs = {
        "greedy: one argmax for all 8 rows": lambda: logits.argmax(dim=-1).tolist(),
        "one row, argmax": lambda: int(logits[0:1].argmax(dim=-1)[0]),
        "one row, temperature": lambda: int(_sample_next(logits[0:1], 1.0, None, None)[0, 0]),
        "one row, top-k 40": lambda: int(_sample_next(logits[0:1], 1.0, 40, None)[0, 0]),
        "one row, top-p 0.9": lambda: int(_sample_next(logits[0:1], 1.0, None, 0.9)[0, 0]),
        "one row, top-k + top-p + min-p": lambda: int(_sample_next(logits[0:1], 1.0, 40, 0.9, 0.05)[0, 0]),
        "one row, + repetition penalty": lambda: int(_sample_next(logits[0:1], 1.0, 40, 0.9, 0.05, 1.2, history)[0, 0]),
        "one row, top-k 40, own generator": lambda: int(_sample_next(logits[0:1], 1.0, 40, None, generator=own)[0, 0]),
    }
    rows8 = logits                                          # the engine's case: 8 rows, each with its own settings and generator
    gens = [torch.Generator().manual_seed(i) for i in range(8)]

    def eight_sync_per_row():
        return [int(_sample_next(rows8[i:i + 1], 1.0, 40, 0.9, generator=gens[i])[0, 0]) for i in range(8)]

    def eight_one_sync():
        return torch.cat([_sample_next(rows8[i:i + 1], 1.0, 40, 0.9, generator=gens[i]) for i in range(8)], dim=0)[:, 0].tolist()

    def first_design():
        """What this task's first version did: a CPU generator, the probabilities copied to the CPU for `torch.multinomial`."""
        probs = torch.softmax(filter_top_k(logits[0:1], 40), dim=-1)
        return int(torch.multinomial(probs.cpu(), 1, generator=own)[0, 0])

    configs["one row, top-k 40, first design (CPU multinomial)"] = first_design
    configs["8 rows top-k+top-p, a host copy per row"] = eight_sync_per_row
    configs["8 rows top-k+top-p, one host copy"] = eight_one_sync
    out = {}
    names = list(configs)
    for name in names + [names[0]]:                        # the first again at the end: a drift control
        ms = timed(configs[name])
        key = name if name not in out else name + " (again)"
        out[key] = ms
        print(f"samplecost vocab {vocab:>7}  {key:40s} {ms:7.3f} ms", flush=True)
    return out


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    if (args.checkpoint is None) == (args.hf_dir is None):
        p.error("give exactly one of --checkpoint and --hf-dir")
    device = select_device(args.device)
    if args.hf_dir is not None:
        from qwenmoe.infer.hf_import import load_qwen3

        model, tok = load_qwen3(args.hf_dir, max_seq_len=args.max_seq_len)
        label = str(args.hf_dir)
    else:
        from qwenmoe.model.transformer import QwenMoEModel

        ck = load_checkpoint(args.checkpoint)
        model = QwenMoEModel(ck["model_config"])
        model.load_state_dict(ck["model_state_dict"])
        tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
        label = str(args.checkpoint)
    model = to_inference(model, device, args.dtype)
    max_seq_len = model.config.max_seq_len
    want = set(args.only or ["boundary", "parity", "holdback", "samplecost"])
    text = CORPUS.read_text(errors="ignore")[:300_000]
    corpus = tok.encode(text)
    result = {"model": label, "environment": describe_environment(device), "dtype": str(next(model.parameters()).dtype),
              "tokenizer": type(tok).__name__, "vocab_size": tok.vocab_size, "args": {k: str(v) for k, v in vars(args).items()}}
    if "boundary" in want:
        result["boundary"] = boundary(tok, text)
    if "parity" in want:
        result["parity"] = parity(model, tok, corpus, args, device, max_seq_len)
    if "holdback" in want:
        result["holdback"] = holdback(model, tok, corpus, args, max_seq_len)
    if "samplecost" in want:
        result["samplecost"] = samplecost(model.config.vocab_size, device, args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
