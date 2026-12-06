#!/usr/bin/env python
"""Where does one decode step's time go? (inference spec task 5: the laptop half, and on CUDA the `[GPU]` half's measurements.)

Profiles single-sequence cached decode, exactly the loop `generate(use_kv_cache=True)`
runs: prefill a prompt, then repeatedly feed one token. Three measurements, each
with a stated limit:

1. **Module times (synchronised).** A forward pre/post hook pair around each module
   of interest waits for the device before reading the clock, so each figure is the
   time that module's work *occupies the device plus the host*, not just the time to
   queue it. The waits remove overlap between modules, so the modules' sum is larger
   than an un-hooked step; the script prints both, and the cost of one empty wait.
   `dispatch_batched` and `_stack_expert_weights` are wrapped the same way (this
   script only; the library is not modified).
2. **Operator counts (torch.profiler, CPU activity).** How many operators the host
   issues per step, how many are host-device syncs (`aten::item`, `aten::_local_scalar_dense`),
   and the top operators by CPU time. On MPS the profiler sees the host side only:
   it does not report GPU kernel durations. **On CUDA** the same pass also records the
   device's events (`gpu_profile.py`): the GPU's busy time and its share of the step,
   kernels and memory copies per step, the top kernels, and peak GPU memory. That path
   has not yet run on a GPU (journal 065).
3. **Per-operator host cost.** The time to *enqueue* a trivial op without waiting, and
   to enqueue-and-wait. Multiplied by the step's operator count this estimates how long
   the host needs just to issue the step: an **estimate**, labelled so.

    uv run python scripts/profile_decode.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt \\
        --device mps --prompt-len 64 --steps 32 --output runs/infer_profile/mps_p64.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

import qwenmoe.model.moe as moe_mod
from qwenmoe.infer.gpu_profile import summarize_device_events
from qwenmoe.infer.hardware import _sync, describe_environment
from qwenmoe.infer.precision import add_dtype_flag, to_inference
from qwenmoe.model.kv_cache import build_kv_cache
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")


class Timers:
    """Accumulates synchronised wall time per named group, per step."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.total: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self._t0: dict[int, float] = {}

    def reset(self) -> None:
        self.total.clear()
        self.calls.clear()

    def wrap_module(self, module: torch.nn.Module, name: str) -> None:
        def pre(_m, _i):
            _sync(self.device)
            self._t0[id(_m)] = time.perf_counter()

        def post(_m, _i, _o):
            _sync(self.device)
            self.total[name] += time.perf_counter() - self._t0.pop(id(_m))
            self.calls[name] += 1

        module.register_forward_pre_hook(pre)
        module.register_forward_hook(post)

    def wrap_function(self, owner, attr: str, name: str):
        orig = getattr(owner, attr)

        def timed(*a, **k):
            _sync(self.device)
            t0 = time.perf_counter()
            out = orig(*a, **k)
            _sync(self.device)
            self.total[name] += time.perf_counter() - t0
            self.calls[name] += 1
            return out

        setattr(owner, attr, timed)
        return orig


def decode_steps(model, caches, first_token, start_pos, steps, device, sample=True):
    """The loop of `generate(use_kv_cache=True)` after prefill. Returns the list of
    per-step wall times, each ending with a device wait (so the step is finished)."""
    tok = first_token
    times = []
    for i in range(steps):
        t0 = time.perf_counter()
        logits, _ = model(tok, kv_caches=caches, position_offset=start_pos + i)
        if sample:
            tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        _sync(device)
        times.append(time.perf_counter() - t0)
    return times


def prefill(model, ids, device):
    caches = build_kv_cache(model)
    seq = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _ = model(seq, kv_caches=caches)
    first = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    _sync(device)
    return caches, first


def per_op_host_cost(device: str, n: int = 3000) -> dict:
    """Seconds to enqueue one trivial op (no wait), and to run it and wait."""
    x = torch.zeros(1024, device=device)
    for _ in range(50):
        x = x + 1.0
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n):
        x = x + 1.0
    t_enqueue = time.perf_counter() - t0
    _sync(device)
    t_total = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(300):
        x = x + 1.0
        _sync(device)
    t_wait = (time.perf_counter() - t0) / 300
    t0 = time.perf_counter()
    for _ in range(2000):
        _sync(device)
    t_empty = (time.perf_counter() - t0) / 2000
    return {"enqueue_s": t_enqueue / n, "enqueue_and_drain_s": t_total / n,
            "op_then_wait_s": t_wait, "empty_wait_s": t_empty, "n": n}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None, help="one of our own checkpoints")
    p.add_argument("--hf-dir", type=Path, default=None,
                   help="a downloaded dense Qwen3 folder instead (needs `--group realmodel`)")
    p.add_argument("--max-seq-len", type=int, default=4096, help="context cap for --hf-dir")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    add_dtype_flag(p)
    p.add_argument("--prompt-len", type=int, default=64)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--repeats", type=int, default=5, help="independent prefill+decode runs per measurement")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    torch.manual_seed(0)
    if (args.checkpoint is None) == (args.hf_dir is None):
        p.error("give exactly one of --checkpoint and --hf-dir")
    if args.hf_dir is not None:
        from qwenmoe.infer.hf_import import load_qwen3

        model, tok = load_qwen3(args.hf_dir, max_seq_len=args.max_seq_len)
        ck = {"model_config": model.config}
    else:
        ck = load_checkpoint(args.checkpoint)
        model = QwenMoEModel(ck["model_config"])
        model.load_state_dict(ck["model_state_dict"])
        tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
    device = select_device(args.device)
    model = to_inference(model, device, args.dtype)
    ids = tok.encode(CORPUS.read_text(errors="ignore")[:20000])[: args.prompt_len]
    assert len(ids) == args.prompt_len
    cfg = ck["model_config"]
    result: dict = {
        "environment": describe_environment(device), "checkpoint": str(args.checkpoint or args.hf_dir),
        "prompt_len": args.prompt_len, "steps_per_run": args.steps, "repeats": args.repeats,
        "dtype": str(next(model.parameters()).dtype),
        "model": {"n_layers": cfg.n_layers, "d_model": cfg.d_model, "n_routed_experts": cfg.n_routed_experts,
                  "top_k": cfg.top_k},
    }
    skip = 2  # drop the first steps of a run (allocator / first-use effects)

    cuda = device == "cuda"
    with torch.no_grad():
        # ---- 0. warm up everything once
        c, f = prefill(model, ids, device)
        decode_steps(model, c, f, args.prompt_len, 8, device)

        # ---- 1a. the un-hooked step: what a step really costs
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        plain = []
        for _ in range(args.repeats):
            c, f = prefill(model, ids, device)
            plain += decode_steps(model, c, f, args.prompt_len, args.steps, device)[skip:]
        result["step_unhooked_s"] = {"mean": statistics.mean(plain), "p50": statistics.median(plain),
                                     "min": min(plain), "n": len(plain)}
        if cuda:
            result["cuda_memory"] = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                                     "over": "model, one request's KV cache and the decode steps"}

        # ---- 1b. enqueue-only: host time to *issue* a step, then wait afterwards
        enq = []
        for _ in range(args.repeats):
            c, f = prefill(model, ids, device)
            tk = f
            for i in range(args.steps):
                t0 = time.perf_counter()
                logits, _ = model(tk, kv_caches=c, position_offset=args.prompt_len + i)
                tk = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                enq.append(time.perf_counter() - t0)       # no wait: until forward + argmax *returned*
            _sync(device)
        enq = enq[skip:]
        result["step_host_return_s"] = {"mean": statistics.mean(enq), "p50": statistics.median(enq), "n": len(enq)}

        # ---- 1c. module times, synchronised
        timers = Timers(device)
        timers.wrap_module(model.embedding, "embedding")
        timers.wrap_module(model.final_norm, "final_norm")
        timers.wrap_module(model.lm_head, "lm_head")
        for blk in model.blocks:
            timers.wrap_module(blk.attn_norm, "attn_norm")
            timers.wrap_module(blk.attn, "attention")
            timers.wrap_module(blk.moe_norm, "moe_norm")
            if blk.moe is None:            # ffn_type="dense" (a real pretrained dense model)
                timers.wrap_module(blk.dense_ffn, "dense_ffn")
                continue
            timers.wrap_module(blk.moe, "moe_total")
            timers.wrap_module(blk.moe.router, "router_linear")
            for se in blk.moe.shared_experts:
                timers.wrap_module(se, "shared_expert")
        orig_dispatch = timers.wrap_function(moe_mod, "dispatch_batched", "routed_dispatch")
        orig_stack = timers.wrap_function(moe_mod, "_stack_expert_weights", "stack_expert_weights")
        try:
            per_step = defaultdict(list)
            totals = []
            for _ in range(args.repeats):
                c, f = prefill(model, ids, device)
                tk = f
                for i in range(args.steps):
                    timers.reset()
                    t0 = time.perf_counter()
                    logits, _ = model(tk, kv_caches=c, position_offset=args.prompt_len + i)
                    _sync(device)
                    t_fwd = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    tk = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                    _sync(device)
                    t_samp = time.perf_counter() - t1
                    if i >= skip:
                        totals.append(t_fwd + t_samp)
                        per_step["sampling_argmax"].append(t_samp)
                        for k, v in timers.total.items():
                            per_step[k].append(v)
                        per_step["_calls"].append(dict(timers.calls))
            calls = per_step.pop("_calls")
            mods = {k: statistics.mean(v) for k, v in per_step.items()}
            mods["_step_total_hooked"] = statistics.mean(totals)
            result["module_s_per_step"] = mods
            result["module_calls_per_step"] = calls[0]
        finally:
            moe_mod.dispatch_batched = orig_dispatch
            moe_mod._stack_expert_weights = orig_stack

        # ---- 2. operator counts from the profiler (host side)
        c, f = prefill(model, ids, device)
        decode_steps(model, c, f, args.prompt_len, 3, device)
        nsteps = 10
        t_prof0 = time.perf_counter()
        activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        with profile(activities=activities) as prof:
            decode_steps(model, c, f, args.prompt_len + 3, nsteps, device)
        profiled_step_s = (time.perf_counter() - t_prof0) / nsteps
        events = [e for e in prof.events() if e.name.startswith("aten::")]
        leaf = [e for e in events if not e.cpu_children]
        sync_names = ("aten::_local_scalar_dense",)  # aten::item calls it; counting both would double-count
        agg = defaultdict(lambda: [0, 0.0])
        for e in events:
            agg[e.name][0] += 1
            agg[e.name][1] += e.self_cpu_time_total / 1e6
        top = sorted(agg.items(), key=lambda kv: -kv[1][1])[:14]
        result["profiler"] = {
            "steps": nsteps,
            "profiled_step_wall_s": profiled_step_s,
            "sum_self_cpu_all_aten_s_per_step": sum(e.self_cpu_time_total for e in events) / 1e6 / nsteps,
            "aten_events_per_step": len(events) / nsteps,
            "leaf_aten_events_per_step": len(leaf) / nsteps,
            "syncs_per_step": sum(1 for e in events if e.name in sync_names) / nsteps,
            "calls_per_step": {n: v[0] / nsteps for n, v in agg.items() if n in sync_names or n in
                               ("aten::bmm", "aten::mm", "aten::linear", "aten::stack", "aten::cat", "aten::copy_",
                                "aten::scaled_dot_product_attention", "aten::index_put_", "aten::index_add_",
                                "aten::argsort", "aten::bincount", "aten::nonzero", "aten::topk")},
            "top_by_self_cpu": [{"op": n, "calls_per_step": v[0] / nsteps, "self_cpu_s_per_step": v[1] / nsteps}
                                for n, v in top],
        }

        if cuda:
            gpu = summarize_device_events(prof.events(), nsteps, profiled_step_s)
            if gpu["available"]:                       # against the plain step too: the profiled one is slowed by the profiler (an estimate)
                gpu["gpu_busy_fraction_of_plain_step_estimate"] = gpu["gpu_busy_s_per_step"] / result["step_unhooked_s"]["p50"]
            result["gpu"] = gpu

        # ---- 3. host cost of one trivial operator
        result["per_op_host_cost"] = per_op_host_cost(device)

    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
