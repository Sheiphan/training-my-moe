#!/usr/bin/env python
"""What serving a Mixture-of-Experts model does differently, measured on a real checkpoint.  (inference spec task 17)

    uv run python scripts/bench_moe.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --output runs/infer_bench/moe/ours.json
    uv run --group realmodel python scripts/bench_moe.py --hf-dir <Granite-3.0-1B-A400M folder> --device mps \\
        --output runs/infer_bench/real_moe/bench_moe_granite.json                     # task 28, journal 069

Our 300M checkpoint was the only MoE model here until task 28 (journal 069), which adds `--hf-dir` for the real one (Granite-3.0-1B-A400M).
A dense model's role is the *comparator*: it reads all its weights every step. Sections (`--only` picks some):

  routing  Real text through the engine at each `--batch-sizes` (B requests decoding together, B tokens per MoE forward), with a
           `RoutingRecorder`: per layer, how many distinct experts a decode step touches, against the uniform-routing prediction
           `N (1 - (1 - k/N)^B)`; and the imbalance factor (busiest expert's load over the mean), against what a *uniform* router
           would show by chance at the same batch size (a Monte Carlo baseline: with few tokens even a perfect router is uneven).
  load     The long-run view: the held-out text teacher-forced through the model, per-expert token load and imbalance per layer.
  bytes    From the touched-experts curve: weight bytes one decode step really reads, against a dense model of equal active parameters.
  ep       The analytic expert-parallel model (`ep_model`) fed with the *measured* per-forward load vectors: all-to-all volume, the
           straggler slowdown, and how much of it a uniform router would also show. EVERY number in this section is ESTIMATED: the
           link bandwidth (`--link-gb-s`), the memory bandwidth and the peak are assumptions or this laptop's measured numbers, and no
           multi-device run exists.
  micro    One MoE layer, `dispatch_batched` against `dispatch_gather`, per token count, on real hidden states: where the gather path
           stops paying.
  gather   The engine with `moe_gather_threshold` off and on: whether the greedy tokens are the same, and decode tokens per second.
  stack    (task 28) How much of a real decode step the per-step expert-weight copy (`_stack_expert_weights`, a `torch.stack` of the touched
           experts, three per layer) takes: the engine run twice per batch size, once timed unsynchronised, once with `StackTimer`
           (every call synchronised, which slows the run, so the share is taken against the *same* run's step time), plus the bytes copied
           against the bytes the step reads and this machine's measured copy bandwidth.

Limits: one laptop (a few per cent of noise at best, ±20% between runs), a checkpoint at step 1,231 (5.0M tokens: its router is
barely trained, so its routing is not what a converged model's would be), and a single seed per batch of prompts.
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
from qwenmoe.infer import budget, ep_model, moe_stats
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.quant import first_divergence
from qwenmoe.infer.request import SamplingParams
from qwenmoe.model.moe import dispatch_batched, dispatch_gather, score_and_select
from qwenmoe.train.trainer import select_device

try:
    from scripts.quantize import Source, engine_for, eval_windows, sync
except ImportError:                                          # run as `python scripts/bench_moe.py`: the scripts directory is on the path
    from quantize import Source, engine_for, eval_windows, sync

BW, PEAK = 213_410_960_844.0297, 6_806_674_391_834.224       # MEASURED on this laptop: runs/hardware/mps_float32.json (copy probe; 4096^3 fp32 matmul)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None, help="our own checkpoint (give exactly one of this and --hf-dir)")
    p.add_argument("--device", default="auto")
    add_dtype_flag(p)
    p.add_argument("--only", nargs="*", choices=["routing", "load", "bytes", "ep", "micro", "gather", "stack"], default=None)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--prompt-len", type=int, default=32)
    p.add_argument("--new-tokens", type=int, default=48)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--eval-windows", type=int, default=32)
    p.add_argument("--eval-len", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--corpus", type=Path, default=None)
    p.add_argument("--group-size", type=int, default=64)             # (unused here; Source/eval_windows read it)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--devices", type=int, nargs="+", default=[2, 4, 8], help="expert-parallel group sizes for the `ep` section")
    p.add_argument("--link-gb-s", type=float, nargs="+", default=[50.0, 400.0], help="ASSUMED link bandwidths for `ep`, GB/s (no multi-device run exists)")
    p.add_argument("--link-latency-us", type=float, default=10.0)
    p.add_argument("--mem-bw", type=float, default=BW)
    p.add_argument("--peak", type=float, default=PEAK)
    p.add_argument("--gather-threshold", type=int, default=17, help="`gather` section: tokens per forward below which the gather path runs")
    p.add_argument("--micro-tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=None)
    return p


def prompts_for(windows, n: int, length: int, seed: int) -> list[list[int]]:
    flat = [t for w in windows for t in w]
    rng = random.Random(seed)
    return [flat[s:s + length] for s in (rng.randrange(0, len(flat) - length) for _ in range(n))]


@torch.no_grad()
def run_engine(model, prompts, B, args, max_seq_len, **cfg_kw):
    eng = engine_for(model, "none", B, args, max_seq_len, **cfg_kw)
    reqs = [eng.add_request(p, SamplingParams(max_new_tokens=args.new_tokens, temperature=0.0)) for p in prompts[:B]]
    eng.run_until_idle()
    return [r.output_ids for r in reqs]


# ---- routing / bytes / ep ------------------------------------------------------------------------------------------------

@torch.no_grad()
def routing_section(model, windows, args, max_seq_len) -> dict:
    cfg = model.config
    N, k = cfg.n_routed_experts, cfg.top_k
    out = {"batch_sizes": args.batch_sizes, "points": []}
    for B in args.batch_sizes:
        recs = []
        for rep in range(args.reps):
            with moe_stats.RoutingRecorder(model) as rec:
                run_engine(model, prompts_for(windows, B, args.prompt_len, args.seed + 100 * rep + B), B, args, max_seq_len)
            recs += [r for r in rec.records if r.tokens == B]                    # decode steps of B rows (prefills carry prompt_len * B tokens)
        s = moe_stats.summarize(recs, cfg)[B]
        uni = moe_stats.simulate_uniform_routing(N, k, B, trials=20_000, seed=args.seed)
        point = {"B": B, "forwards": s.forwards, "touched_mean": s.touched_mean, "touched_uniform_exact": s.touched_uniform,
                 "touched_uniform_sim": uni["touched"], "touched_sd_uniform": moe_stats.binomial_sd_of_touched(N, k, B),
                 "imbalance_mean": s.imbalance_mean, "imbalance_uniform_sim": uni["imbalance"],
                 "per_layer_touched": {str(l): v for l, v in s.per_layer_touched.items()},
                 "loads": [r.counts for r in recs]}
        out["points"].append(point)
        print(f"routing B={B:3d}: touched {s.touched_mean:5.2f} of {N} (uniform {s.touched_uniform:5.2f}, sd {point['touched_sd_uniform']:.2f}), "
              f"imbalance {s.imbalance_mean:5.2f} (uniform router by chance: {uni['imbalance']:5.2f})  [{s.forwards} layer-forwards]", flush=True)
    return out


@torch.no_grad()
def load_section(model, windows, args, device) -> dict:
    cfg = model.config
    with moe_stats.RoutingRecorder(model) as rec:
        for j in range(0, len(windows), args.eval_batch):
            model(torch.tensor(windows[j:j + args.eval_batch], device=device))
    layers = sorted({r.layer for r in rec.records})
    out = {"tokens_per_layer": sum(r.tokens for r in rec.records if r.layer == layers[0]), "layers": []}
    per_forward = []
    for l in layers:
        load = moe_stats.aggregate_load(rec.records, l)
        total = sum(load)
        per_forward.append(statistics.mean(moe_stats.imbalance_factor(r.counts) for r in rec.records if r.layer == l))
        out["layers"].append({"layer": l, "load": load, "imbalance": moe_stats.imbalance_factor(load), "top_share": max(load) / total,
                              "min_share": min(load) / total, "uniform_share": 1 / cfg.n_routed_experts})
    out["imbalance_mean"] = statistics.mean(x["imbalance"] for x in out["layers"])
    out["per_forward_imbalance_mean"] = statistics.mean(per_forward)
    print(f"load: {out['tokens_per_layer']} tokens per layer, long-run imbalance {out['imbalance_mean']:.3f} "
          f"(per forward of {args.eval_batch * args.eval_len} tokens {out['per_forward_imbalance_mean']:.3f}); busiest expert's share "
          f"{max(x['top_share'] for x in out['layers']):.3f} at most, least-used {min(x['min_share'] for x in out['layers']):.3f} (uniform {1 / cfg.n_routed_experts:.3f})")
    return out


def bytes_section(cfg, routing) -> dict:
    out = {"rows": []}
    for pt in routing["points"]:
        row = {"B": pt["B"]}
        for name, dt in (("fp32", 4), ("bf16", 2)):
            m = moe_stats.bytes_vs_dense(pt["touched_mean"], cfg, dt)
            u = moe_stats.bytes_vs_dense(pt["touched_uniform_exact"], cfg, dt)
            row[name] = {"moe_bytes": m["moe_bytes"], "dense_equal_active_bytes": m["dense_equal_active_bytes"], "ratio_measured": m["ratio"], "ratio_uniform": u["ratio"]}
        out["rows"].append(row)
        print(f"bytes B={pt['B']:3d}: a step reads {row['fp32']['moe_bytes'] / 1e6:7.1f} MB of fp32 weights = x{row['fp32']['ratio_measured']:.2f} a dense model with the same "
              f"active parameters ({row['fp32']['dense_equal_active_bytes'] / 1e6:.1f} MB); uniform routing would give x{row['fp32']['ratio_uniform']:.2f}")
    return out


def ep_section(cfg, routing, load, args) -> dict:
    N, k = cfg.n_routed_experts, cfg.top_k
    d_ff = cfg.d_ff
    flops_per_pair = 6 * cfg.d_model * d_ff
    per_expert_bytes = budget.params_per_routed_expert(cfg) * 4
    out = {"label": "ESTIMATED", "assumed_link_gb_s": args.link_gb_s, "flops_per_pair": flops_per_pair, "bytes_per_expert_fp32": per_expert_bytes, "rows": []}
    gen = torch.Generator().manual_seed(args.seed)
    for G in args.devices:
        if N % G:
            continue
        for pt in routing["points"]:
            B = pt["B"]
            uni_loads = []
            for _ in range(len(pt["loads"])):                                          # a uniform router's loads for the same number of forwards
                chosen = torch.rand(B, N, generator=gen).topk(k, -1).indices.reshape(-1)
                uni_loads.append(torch.bincount(chosen, minlength=N).tolist())
            for link in args.link_gb_s:
                kw = dict(n_devices=G, top_k=k, d_model=cfg.d_model, dtype_bytes=4, link_bandwidth=link * 1e9, flops_per_pair=flops_per_pair,
                          bytes_per_expert=per_expert_bytes, mem_bandwidth=args.mem_bw, peak_flops=args.peak, link_latency=args.link_latency_us * 1e-6)
                meas = [ep_model.estimate_layer(l, **kw) for l in pt["loads"]]
                uni = [ep_model.estimate_layer(l, **kw) for l in uni_loads]
                row = {"G": G, "B": B, "link_gb_s": link,
                       "straggler_measured": statistics.mean(e.straggler_slowdown for e in meas), "straggler_uniform_router": statistics.mean(e.straggler_slowdown for e in uni),
                       "device_imbalance_measured": statistics.mean(e.load_imbalance for e in meas),
                       "t_comm_us": 1e6 * statistics.mean(e.t_comm for e in meas), "t_expert_us": 1e6 * statistics.mean(e.t_expert for e in meas),
                       "t_expert_balanced_us": 1e6 * statistics.mean(e.t_expert_balanced for e in meas),
                       "comm_share": statistics.mean(e.t_comm / e.t_layer for e in meas)}
                out["rows"].append(row)
    for G in args.devices:
        rows = [r for r in out["rows"] if r["G"] == G and r["link_gb_s"] == args.link_gb_s[0]]
        if rows:
            print(f"ep (ESTIMATED) G={G}, link {args.link_gb_s[0]:.0f} GB/s: straggler slowdown of the expert part by batch: " +
                  ", ".join(f"B={r['B']}: x{r['straggler_measured']:.2f} (uniform x{r['straggler_uniform_router']:.2f})" for r in rows))
    # long-run loads (eval text): the same model on the big-batch loads
    out["long_run"] = []
    for G in args.devices:
        if N % G:
            continue
        for link in args.link_gb_s[:1]:
            kw = dict(n_devices=G, top_k=k, d_model=cfg.d_model, dtype_bytes=4, link_bandwidth=link * 1e9, flops_per_pair=flops_per_pair,
                      bytes_per_expert=per_expert_bytes, mem_bandwidth=args.mem_bw, peak_flops=args.peak, link_latency=args.link_latency_us * 1e-6)
            ests = [ep_model.estimate_layer(l["load"], **kw) for l in load["layers"]]
            out["long_run"].append({"G": G, "link_gb_s": link, "straggler": statistics.mean(e.straggler_slowdown for e in ests), "device_imbalance": statistics.mean(e.load_imbalance for e in ests),
                                    "comm_share": statistics.mean(e.t_comm / e.t_layer for e in ests)})
    return out


# ---- micro / gather ------------------------------------------------------------------------------------------------------

def time_fn(fn, device, iters: int = 50) -> float:
    for _ in range(5):
        fn()
    sync(device)
    ts = []
    for _ in range(iters):
        s = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - s)
    return statistics.median(ts)


@torch.no_grad()
def micro_section(model, windows, args, device) -> dict:
    layer = len(model.blocks) // 2
    moe = model.blocks[layer].moe
    grabbed = []
    h = moe.register_forward_hook(lambda m, inp, out: grabbed.append(inp[0].detach()))
    model(torch.tensor(windows[:1], device=device))
    h.remove()
    hidden = grabbed[0].reshape(-1, grabbed[0].shape[-1])                         # real hidden states at that layer
    out = {"layer": layer, "rows": []}
    for T in args.micro_tokens:
        if T > hidden.shape[0]:
            continue
        x = hidden[:T]
        idx, w, _ = score_and_select(moe.router(x), moe.balancer, moe.top_k, moe.router_scoring)
        tb = time_fn(lambda: dispatch_batched(x, idx, w, moe.routed_experts, moe.activation), device)
        tg = time_fn(lambda: dispatch_gather(x, idx, w, moe.routed_experts, moe.activation), device)
        diff = float((dispatch_batched(x, idx, w, moe.routed_experts, moe.activation) - dispatch_gather(x, idx, w, moe.routed_experts, moe.activation)).abs().max())
        out["rows"].append({"T": T, "batched_ms": 1e3 * tb, "gather_ms": 1e3 * tg, "ratio": tg / tb, "distinct_experts": int(idx.unique().numel()), "max_abs_diff": diff})
        print(f"micro T={T:4d}: batched {1e3 * tb:.3f} ms, gather {1e3 * tg:.3f} ms (x{tg / tb:.2f}), {idx.unique().numel()} distinct experts, max |diff| {diff:.2e}", flush=True)
    return out


@torch.no_grad()
def gather_section(model, windows, args, device, max_seq_len) -> dict:
    out = {"threshold": args.gather_threshold, "points": []}
    for B in [b for b in args.batch_sizes if b < args.gather_threshold]:
        prompts = prompts_for(windows, B, args.prompt_len, args.seed + B)
        run_engine(model, prompts, B, args, max_seq_len)                                          # warm-up
        run_engine(model, prompts, B, args, max_seq_len, moe_gather_threshold=args.gather_threshold)
        off, on, outs_off, outs_on = [], [], None, None
        for _ in range(args.reps):                                                                # alternate, so drift hits both
            for use, bucket in ((False, off), (True, on)):
                eng = engine_for(model, "none", B, args, max_seq_len, **({"moe_gather_threshold": args.gather_threshold} if use else {}))
                reqs = [eng.add_request(p, SamplingParams(max_new_tokens=args.new_tokens, temperature=0.0)) for p in prompts]
                sync(device)
                t_dec, n_dec = 0.0, 0
                while eng.has_unfinished:
                    before = sum(len(r.output_ids) for r in reqs)
                    s0 = time.perf_counter()
                    eng.step()
                    dt = time.perf_counter() - s0
                    if eng.stats and eng.stats[-1]["prefill_tokens"] == 0 and eng.stats[-1]["decode_tokens"] > 0:
                        t_dec += dt
                        n_dec += sum(len(r.output_ids) for r in reqs) - before
                sync(device)
                bucket.append(n_dec / t_dec)
                if use:
                    outs_on = [r.output_ids for r in reqs]
                else:
                    outs_off = [r.output_ids for r in reqs]
        div = [first_divergence(a, b) for a, b in zip(outs_off, outs_on)]
        pt = {"B": B, "off_tok_per_s": statistics.median(off), "on_tok_per_s": statistics.median(on), "speedup": statistics.median(on) / statistics.median(off),
              "off_runs": off, "on_runs": on, "first_divergence": div, "identical": sum(d is None for d in div)}
        out["points"].append(pt)
        print(f"gather B={B:3d}: {pt['off_tok_per_s']:7.1f} -> {pt['on_tok_per_s']:7.1f} tok/s (x{pt['speedup']:.2f}); greedy tokens identical for {pt['identical']}/{B} requests", flush=True)
    return out


def decode_step_times(eng, reqs, device, timer=None):
    """Run the engine to idle; for each step that is decode-only return (seconds, new tokens, stack seconds in that step)."""
    out = []
    sync(device)
    while eng.has_unfinished:
        before = sum(len(r.output_ids) for r in reqs)
        s_before = timer.seconds if timer else 0.0
        s0 = time.perf_counter()
        eng.step()
        sync(device)
        dt = time.perf_counter() - s0
        if eng.stats and eng.stats[-1]["prefill_tokens"] == 0 and eng.stats[-1]["decode_tokens"] > 0:
            out.append((dt, sum(len(r.output_ids) for r in reqs) - before, (timer.seconds - s_before) if timer else 0.0))
    return out


@torch.no_grad()
def stack_section(model, windows, routing, args, device, max_seq_len) -> dict:
    """Where the per-step expert-weight copy stands in a real decode step (task 28; MEASURED, with this machine's noise)."""
    cfg = model.config
    dtype_bytes = next(model.parameters()).element_size()
    out = {"dtype_bytes": dtype_bytes, "calls_per_forward_expected": 3 * cfg.n_layers, "points": []}
    touched = {pt["B"]: pt["touched_mean"] for pt in routing["points"]} if routing else {}
    for B in args.batch_sizes:
        prompts = prompts_for(windows, B, args.prompt_len, args.seed + B)
        run_engine(model, prompts, B, args, max_seq_len)                                              # warm-up
        plain, timed, stack_s = [], [], []
        for _ in range(args.reps):
            eng = engine_for(model, "none", B, args, max_seq_len)
            reqs = [eng.add_request(p, SamplingParams(max_new_tokens=args.new_tokens, temperature=0.0)) for p in prompts]
            plain += [dt for dt, _, _ in decode_step_times(eng, reqs, device)]
            with moe_stats.StackTimer(device) as st:
                eng = engine_for(model, "none", B, args, max_seq_len)
                reqs = [eng.add_request(p, SamplingParams(max_new_tokens=args.new_tokens, temperature=0.0)) for p in prompts]
                rows = decode_step_times(eng, reqs, device, st)
            timed += [dt for dt, _, _ in rows]
            stack_s += [x for _, _, x in rows]
        n_decode_steps = len(timed)
        pt = {"B": B, "decode_steps_timed": n_decode_steps, "step_ms_unsynced_median": 1e3 * statistics.median(plain),
              "step_ms_timed_median": 1e3 * statistics.median(timed), "stack_ms_per_step_median": 1e3 * statistics.median(stack_s),
              "stack_share_of_step": statistics.median(s / t for s, t in zip(stack_s, timed)),
              "touched_mean": touched.get(B)}
        # bytes the stacks write in one decode step: 3 matrices x the touched experts x layers (derived from the touched count the same engine run measured)
        if touched.get(B) is not None:
            pt["bytes_stacked_per_step_derived"] = 3 * cfg.n_layers * touched[B] * (cfg.d_model * cfg.d_ff) * dtype_bytes
            written_read = 2 * pt["bytes_stacked_per_step_derived"]
            pt["implied_copy_gb_s"] = written_read / (pt["stack_ms_per_step_median"] * 1e-3) / 1e9
        out["points"].append(pt)
        print(f"stack B={B:3d}: decode step {pt['step_ms_unsynced_median']:7.1f} ms ({pt['step_ms_timed_median']:7.1f} with every stack synchronised); "
              f"the copy {pt['stack_ms_per_step_median']:7.1f} ms = {100 * pt['stack_share_of_step']:4.1f}% of the step"
              + (f"; implied copy rate {pt['implied_copy_gb_s']:.0f} GB/s (read + write)" if 'implied_copy_gb_s' in pt else ""), flush=True)
    return out


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if (args.checkpoint is None) == (args.hf_dir is None):
        parser.error("give exactly one of --checkpoint and --hf-dir")
    device = select_device(args.device)
    src = Source(args)
    model = to_inference(src.fresh(), device, args.dtype)
    if not hasattr(model.blocks[0], "moe"):
        raise SystemExit("this model is dense: bench_moe needs a Mixture-of-Experts checkpoint")
    max_seq_len = model.config.max_seq_len
    want = set(args.only or ["routing", "load", "bytes", "ep", "micro", "gather", "stack"])
    windows, origin = eval_windows(src, args)
    result = {"model": src.label, "environment": describe_environment(device), "dtype": args.dtype, "args": {k: str(v) for k, v in vars(args).items()},
              "config": {"n_experts": model.config.n_routed_experts, "top_k": model.config.top_k, "n_layers": model.config.n_layers,
                         "n_shared": model.config.n_shared_experts, "d_model": model.config.d_model, "d_ff": model.config.d_ff},
              "eval": {"origin": origin, "windows": len(windows)}}
    routing = load = None
    if want & {"routing", "bytes", "ep", "stack"}:
        routing = routing_section(model, windows, args, max_seq_len)
        result["routing"] = routing
    if want & {"load", "ep"}:
        load = load_section(model, windows, args, device)
        result["load"] = load
    if "bytes" in want:
        result["bytes"] = bytes_section(model.config, routing)
    if "ep" in want:
        result["ep"] = ep_section(model.config, routing, load, args)
    if "micro" in want:
        result["micro"] = micro_section(model, windows, args, device)
    if "gather" in want:
        result["gather"] = gather_section(model, windows, args, device, max_seq_len)
    if "stack" in want:
        result["stack"] = stack_section(model, windows, routing, args, device, max_seq_len)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
