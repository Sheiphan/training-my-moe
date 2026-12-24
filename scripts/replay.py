#!/usr/bin/env python
"""Replay one workload against any OpenAI-compatible server: this repo's, vLLM or SGLang (inference spec task 19; journal 065).

    # ours (prompts tokenized with the checkpoint's own tokenizer)
    uv run python scripts/replay.py --url http://127.0.0.1:8000 --target ours --checkpoint <ckpt> \\
        --workload runs/gpu/workload.json --rates 1 2 4 8 --slo-ttft 2 --slo-tpot 0.12 --output runs/gpu/ours.json

    # vLLM or SGLang serving an open model (prompts tokenized with that model's tokenizer.json)
    uv run --group realmodel python scripts/replay.py --url http://127.0.0.1:8000 --target vllm --model <served name> \\
        --tokenizer-json <model folder>/tokenizer.json --workload runs/gpu/workload.json --rates 1 2 4 8 --meta runs/gpu/vllm_meta.json \\
        --output runs/gpu/vllm.json

**The same workload, not the same experiment.** The workload file fixes, for a seed, how long each prompt and answer is and
(at a given rate) the instant each request is sent: open loop, Poisson arrivals, so a slow server cannot slow the load down.
The token *contents* differ between servers whose models use different tokenizers, and the models, dtypes and kernels differ.
Any comparison made from these files must say so first (task 19).

**What makes the targets comparable.** Every request asks for exactly `output_len` tokens (`ignore_eos` for vLLM and SGLang;
ours never stops early, the server sets no stop token), greedy, streamed, with `stream_options.include_usage`, so tokens are
counted by the server and not by SSE events (one event can carry several tokens). The report counts requests that returned a
different number of tokens (`wrong_length`) or no usage (`usage_missing`, then counted by events): either makes the
throughput and TPOT of that run suspect, and the script says so.

Request fields were checked against vLLM's and SGLang's request schemas on 2026-11-27 (token-id prompts, `ignore_eos`,
`stream_options.include_usage`). Whether each actually sends the final usage chunk was **not** confirmed there, and neither
engine has been run by this script: that is what `usage_missing` is for.

The output is a "sweep" file, so `scripts/capacity_plan.py --curve` reads it.
"""
from __future__ import annotations

import argparse
import dataclasses
import http.client
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from qwenmoe.infer.bench import SLO
from qwenmoe.infer.capacity import Curve, RequestMix, sustainable_rate
from qwenmoe.infer.loadtest import http_completion, run_open_loop, summarize_http
from qwenmoe.infer.workload import Workload, materialize_prompt

# what each target needs in the body beyond the shared fields
TARGETS: dict[str, dict] = {"ours": {}, "vllm": {"ignore_eos": True}, "sglang": {"ignore_eos": True}}
CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")


def request_bodies(workload: Workload, corpus_ids: list[int], target: str, model: str | None, extra: dict | None = None) -> list[dict]:
    """One request body per request of the workload, in order."""
    bodies = []
    for spec in workload.sample():
        body = {"prompt": materialize_prompt(spec, corpus_ids, workload.shared_prefix_len), "max_tokens": spec.output_len, "temperature": 0,
                "stream_options": {"include_usage": True}, **TARGETS[target], **(extra or {})}
        if model:
            body["model"] = model
        bodies.append(body)
    return bodies


def tokenizer_for(args):
    if args.tokenizer_json is not None:
        from qwenmoe.infer.hf_import import HFTokenizer

        return HFTokenizer(args.tokenizer_json), str(args.tokenizer_json)
    from qwenmoe.tokenizer.base import build_tokenizer_from_meta
    from qwenmoe.train.trainer import load_checkpoint

    return build_tokenizer_from_meta(load_checkpoint(args.checkpoint)["tokenizer_meta"]), f"{args.checkpoint} (its own tokenizer)"


def get_json(host: str, port: int, path: str):
    """The JSON at `path`, or a note saying why there is none: what a server offers here differs between engines."""
    try:
        c = http.client.HTTPConnection(host, port, timeout=10)
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return json.loads(body) if r.status == 200 else {"unavailable": f"HTTP {r.status}"}
    except Exception as exc:                                        # noqa: BLE001 - recording the server is best effort
        return {"unavailable": repr(exc)}


def warn(row: dict) -> list[str]:
    out = []
    if row.get("n_other"):
        out.append(f"{row['n_other']} requests failed for a reason other than 429/503: {row.get('errors', ['no message'])[0][:200]}")
    if row.get("wrong_length"):
        out.append(f"{row['wrong_length']} answers had a different number of tokens than asked for: TPOT and tokens/s are not comparable")
    if row.get("usage_missing"):
        out.append(f"{row['usage_missing']} answers carried no usage chunk: their tokens were counted as SSE events, which undercounts")
    if row.get("n") and row.get("n_ok", 0) < 100:
        out.append(f"p99 over {row.get('n_ok', 0)} admitted requests is a maximum, not a p99 (100 are needed)")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="the server's base URL, http://host:port")
    p.add_argument("--target", choices=list(TARGETS), required=True)
    p.add_argument("--model", default=None, help="the served model's name (vLLM and SGLang require it)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--tokenizer-json", type=Path, help="the served model's tokenizer.json (needs `--group realmodel`)")
    src.add_argument("--checkpoint", type=Path, help="one of our checkpoints: use its tokenizer")
    p.add_argument("--workload", type=Path, required=True, help="a workload file (qwenmoe.infer.workload); open loop")
    p.add_argument("--rates", type=float, nargs="+", default=None, help="offered rates to sweep (default: the workload file's own rate)")
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--corpus-chars", type=int, default=300_000)
    p.add_argument("--extra-body", default=None, help="a JSON object merged into every request")
    p.add_argument("--meta", type=Path, default=None, help="a JSON file describing the server (command, versions, hardware); copied into the output")
    p.add_argument("--max-num-seqs", type=int, default=None, help="the server's batch limit, for the capacity plan's in-flight check")
    p.add_argument("--slo-ttft", type=float, default=2.0)
    p.add_argument("--slo-tpot", type=float, default=0.12)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--cooldown-s", type=float, default=3.0)
    p.add_argument("--output", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    url = urlparse(args.url)
    if url.scheme != "http" or url.hostname is None or url.port is None:
        p.error("--url must look like http://host:port")
    if args.target != "ours" and not args.model:
        p.error(f"--target {args.target} needs --model (the served name)")
    workload = Workload.load(args.workload)
    if workload.arrival != "poisson":
        p.error("the workload must be open loop (arrival: poisson): a closed loop cannot support a latency claim (Requirement 12.3)")
    tok, tok_source = tokenizer_for(args)
    corpus_ids = tok.encode(args.corpus.read_text(errors="ignore")[: args.corpus_chars])
    bodies = request_bodies(workload, corpus_ids, args.target, args.model, json.loads(args.extra_body) if args.extra_body else None)
    meta = json.loads(args.meta.read_text()) if args.meta else {}
    slo = SLO(args.slo_ttft, args.slo_tpot)
    rates = sorted(set(args.rates or [workload.rate_rps]))          # ascending: the curve a capacity plan reads must be ordered

    prompts = [len(b["prompt"]) for b in bodies]
    outputs = [b["max_tokens"] for b in bodies]
    out: dict = {"scenario": "sweep", "target": args.target, "url": args.url, "model": args.model, "tokenizer": tok_source,
                 "workload": workload.to_dict(), "n_requests": len(bodies), "warmup_requests": workload.warmup_requests,
                 "arrival": "poisson, open loop, one connection per request, streamed (TTFT = first SSE event with text)",
                 "mix": {"mean_prompt_tokens": sum(prompts) / len(prompts), "mean_output_tokens": sum(outputs) / len(outputs)},
                 "slo": {"ttft_s": slo.ttft_s, "tpot_s": slo.tpot_s}, "engine": {"max_num_seqs": args.max_num_seqs},
                 "environment": meta.get("environment", {}), "server": meta, "models_endpoint": get_json(url.hostname, url.port, "/v1/models"),
                 "request_fields": {k: v for k, v in bodies[0].items() if k != "prompt"}, "started_unix": time.time(), "points": []}

    first = http_completion(url.port, bodies[0], host=url.hostname, timeout=args.timeout)
    if first.status != 200 or first.error:
        print(f"the first request failed, so nothing was measured: status {first.status}, {first.error}", file=sys.stderr)
        return 2
    for r in range(max(workload.warmup_requests, 1)):                # compile and cache whatever the first requests compile and cache
        http_completion(url.port, bodies[r % len(bodies)], host=url.hostname, timeout=args.timeout)

    for rate in rates:
        results, realised = run_open_loop(url.port, bodies, rate, seed=workload.seed, timeout=args.timeout, host=url.hostname)
        row = summarize_http(results, realised, workload.warmup_requests)
        row.update(target_rps=rate, warnings=warn(row))
        out["points"].append(row)
        f = lambda k, n=3: "   -  " if row.get(k) is None else f"{row[k]:.{n}f}"  # noqa: E731
        print(f"{args.target:<7} offered {realised:6.2f}/s  ok {row['n_ok']:4d}/{row['n']:4d}  shed {row['n_shed']:3d}  ttft p50 {f('ttft_p50_s')} p99 {f('ttft_p99_s')}  "
              f"tpot p99 {f('tpot_p99_s', 4)}  {f('output_tokens_per_s', 1)} tok/s  goodput {f('goodput_rps', 2)}/s", flush=True)
        for w in row["warnings"]:
            print(f"   warning: {w}", flush=True)
        if args.output:                                              # written after every rate: a session cut short keeps what it measured
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(out, indent=2, default=str) + "\n")
        time.sleep(args.cooldown_s)

    usable = sorted((r for r in out["points"] if "ttft_p99_s" in r and "tpot_p99_s" in r), key=lambda r: r["offered_rps"])
    if len(usable) >= 2:
        curve = Curve.from_rows([{**r, "n": r["n_ok"]} for r in usable], RequestMix(**out["mix"]), str(args.output or args.url), args.max_num_seqs)
        s = sustainable_rate(curve, slo)
        out["knee"] = dataclasses.asdict(s)
        upper = f", broken at {s.upper_bound_rps:.2f}" if s.upper_bound_rps else ""
        print(f"knee: {s.status}, sustainable {s.rate_rps:.3g} req/s{upper}" + (f" ({s.why_outside})" if s.why_outside else ""))
        if args.output:
            args.output.write_text(json.dumps(out, indent=2, default=str) + "\n")
    if args.output:
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
