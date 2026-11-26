#!/usr/bin/env python
"""Weight-only and KV-cache quantization, measured on a real checkpoint.  (inference spec task 16)

    uv run python scripts/quantize.py --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps \\
        --output runs/infer_bench/quant/ours.json
    uv run --group realmodel python scripts/quantize.py --hf-dir <Qwen3-1.7B folder> --max-seq-len 512 --device mps \\
        --output runs/infer_bench/quant/qwen3.json

A *variant* is a name built from parts joined with `+`: `fp32` (the default), `bf16`, `w8` / `w4` (weight-only int8 / int4 with
`--group-size`), `w4-g32` (an explicit group size), `w4-pc` (one scale per output channel), and `kv8` (int8 KV cache). So
`w4+kv8` is int4 weights with an int8 KV cache. The first variant is the reference every other one is compared with.

Sections (`--only` picks some).

  quality   Per variant, on the same evaluation windows: perplexity, the share of positions where the variant's top-1 next token
            equals the reference's (teacher-forced, so one wrong token cannot snowball), and the first index at which the
            variant's *greedy continuation* of a few prompts departs from the reference's. Every forward runs through the
            engine's paged cache, so `kv8` means every attention read is of dequantized int8 keys and values.
  bytes     Per variant: bytes of every parameter and buffer, and bytes of KV cache per token (measured from real caches).
  speed     Per variant: decode tokens per second of the engine at each `--batch-sizes`, median of `--reps` alternating runs.
  router    (MoE models only, asked for by name) Why the router stays in full precision: for each MoE layer, the share of tokens
            whose top-k *expert set* changes when the router's weight is int8 / int4 instead of fp32, on the same hidden states.
  matmul    One weight matrix of the model, `F.linear` in fp32 / bf16 against `QuantLinear` int8 / int4, per batch size: what
            dequantize-then-matmul costs against the matmul it feeds, and the bytes per second it implies.

**The kernel is dequantize-then-matmul** (`QuantLinear.forward` rebuilds a full-precision weight and calls `F.linear`). It makes
the model smaller in memory; it does not make the matmul read fewer bytes, so it is not expected to be faster. The `speed` and
`matmul` sections measure by how much it is not.

Limits: one laptop under load (a few per cent of noise at best), `--reps` repetitions without confidence intervals, an evaluation
slice that is a few thousand tokens (its perplexity has sampling noise of a few per cent; *differences between variants on the same
windows* are much steadier than the level), and a checkpoint that may be far from converged (see the model's own training log).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from qwenmoe.config import EngineConfig
from qwenmoe.infer.bench import MonotonicClock
from qwenmoe.infer.engine import Engine, PagedRunner
from qwenmoe.infer.hardware import describe_environment
from qwenmoe.infer.paged_cache import BlockPool, BlockTable, build_paged_kv_cache
from qwenmoe.infer.quant import QuantLinear, first_divergence, model_bytes, quantize_model, quantize_weight
from qwenmoe.infer.request import Request, SamplingParams
from qwenmoe.tokenizer.base import build_tokenizer_from_meta
from qwenmoe.train.trainer import load_checkpoint, select_device

CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")
TOKEN_CACHE = Path(".cache/data/fineweb_edu_3500Mchars_bpe4096/tokens.pt")     # the corpus the 300M checkpoint was trained on
VARIANT = re.compile(r"^(fp32|bf16|w(?P<bits>[48])(?:-g(?P<g>\d+)|-(?P<pc>pc))?|kv8)$")


def parse_variant(name: str, default_group: int) -> dict:
    """`"w4-g32+kv8"` -> `{"dtype": "fp32", "bits": 4, "group": 32, "kv": "int8"}`."""
    out = {"name": name, "dtype": "fp32", "bits": None, "group": None, "kv": "none"}
    for part in name.split("+"):
        m = VARIANT.match(part)
        if not m:
            raise ValueError(f"unknown variant part {part!r} in {name!r}")
        if part == "bf16":
            out["dtype"] = "bf16"
        elif part == "kv8":
            out["kv"] = "int8"
        elif part.startswith("w"):
            out["bits"] = int(m["bits"])
            out["group"] = None if m["pc"] else int(m["g"] or default_group)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--hf-dir", type=Path, default=None)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--device", default="auto")
    p.add_argument("--variants", nargs="+", default=["fp32", "bf16", "w8", "w4", "kv8", "w8+kv8", "w4+kv8"])
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--only", nargs="*", choices=["quality", "bytes", "speed", "matmul", "router"], default=None,
                   help="default: quality bytes speed matmul (router is only run when asked for)")
    p.add_argument("--eval-windows", type=int, default=32)
    p.add_argument("--eval-len", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--corpus", type=Path, default=None, help="text file for the evaluation slice (default: the cached training tokens' held-out tail for --checkpoint, the web-text file for --hf-dir)")
    p.add_argument("--divergence-prompts", type=int, default=8)
    p.add_argument("--prompt-len", type=int, default=32)
    p.add_argument("--new-tokens", type=int, default=48)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--matmul-batches", type=int, nargs="+", default=[1, 8, 64, 512])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, default=None)
    return p


def sync(device) -> None:
    t = torch.device(device).type
    if t == "mps":
        torch.mps.synchronize()
    elif t == "cuda":
        torch.cuda.synchronize()


# ---- loading ----------------------------------------------------------------------------------------------------------

class Source:
    """Builds a fresh fp32 model on the CPU each time it is asked (a variant converts its own copy in place)."""

    def __init__(self, args):
        self.args = args
        if args.hf_dir is not None:
            from qwenmoe.infer.hf_import import load_qwen3

            _, self.tok = load_qwen3(args.hf_dir, max_seq_len=args.max_seq_len)         # tokenizer (and a check that the folder loads)
            self.label = str(args.hf_dir)
            self._load = lambda: load_qwen3(args.hf_dir, max_seq_len=args.max_seq_len)[0]
        else:
            from qwenmoe.model.transformer import QwenMoEModel

            ck = load_checkpoint(args.checkpoint)
            cfg, state = ck["model_config"], ck["model_state_dict"]
            self.tok = build_tokenizer_from_meta(ck["tokenizer_meta"])
            self.label = str(args.checkpoint)
            del ck

            def load():
                m = QwenMoEModel(cfg)
                m.load_state_dict(state)
                return m.eval()

            self._load = load

    def fresh(self):
        return self._load()


def build_variant(src: Source, v: dict, device):
    model = src.fresh()
    if v["bits"] is not None:
        model, _ = quantize_model(model, v["bits"], v["group"], inplace=True)
    if v["dtype"] == "bf16":
        model = model.to(torch.bfloat16)
    return model.to(device).eval()


# ---- the evaluation slice -----------------------------------------------------------------------------------------------

def eval_windows(src: Source, args) -> list[list[int]]:
    """`--eval-windows` windows of `--eval-len` tokens, spread evenly over a held-out slice."""
    if args.corpus is None and args.checkpoint is not None and TOKEN_CACHE.exists():
        tokens = torch.load(TOKEN_CACHE)
        tail = tokens[int(len(tokens) * 0.9):]                     # the last 10%: the split `train_val_split` holds out
        tail = tail[:50_000_000].tolist()
        origin = f"{TOKEN_CACHE} last 10%"
    else:
        path = args.corpus or CORPUS
        text = path.read_text(errors="ignore")
        text = text[len(text) // 2: len(text) // 2 + 400_000]
        tail = src.tok.encode(text)
        origin = f"{path} (middle 400k characters)"
    n, L = args.eval_windows, args.eval_len
    stride = (len(tail) - L) // n
    return [tail[i * stride:i * stride + L] for i in range(n)], origin


def make_requests(pool, rows):
    reqs = []
    for i, ids in enumerate(rows):
        r = Request(id=i, prompt_ids=list(ids), params=SamplingParams(), arrival_time=0.0)
        r.block_table = BlockTable(pool)
        r.block_table.extend(len(ids))
        reqs.append(r)
    return reqs


@torch.no_grad()
def evaluate(model, windows, kv_quant: str, batch: int, device) -> dict:
    """Teacher-forced next-token loss over the windows, through the paged cache. Returns the summed loss, the token count and
    the top-1 prediction at every position (for the agreement with the reference)."""
    L = len(windows[0])
    pool = BlockPool(batch * (-(-L // 16) + 1) + 4, 16)
    runner = PagedRunner(model, pool, kv_quant=kv_quant)
    total, count, tops = 0.0, 0, []
    for i in range(0, len(windows), batch):
        rows = windows[i:i + batch]
        reqs = make_requests(pool, rows)
        logits = runner._run(reqs, [list(r) for r in rows], [0] * len(rows)).float()
        tgt = torch.tensor([r[1:] for r in rows], device=logits.device)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")
        total += float(loss)
        count += tgt.numel()
        tops.append(logits[:, :-1].argmax(-1).cpu())
        for r in reqs:
            r.block_table.free()
    return {"loss_sum": total, "count": count, "ppl": math.exp(total / count), "top1": torch.cat(tops)}


def engine_for(model, kv_quant: str, B: int, args, max_seq_len: int, **config_kw) -> Engine:
    block = 16
    blocks = max(B * (-(-(args.prompt_len + args.new_tokens + 2) // block) + 1) + 8, -(-max_seq_len // block) + 1)
    cfg = EngineConfig(block_size=block, num_blocks=blocks, max_num_seqs=B, max_num_batched_tokens=max(2048, max_seq_len),
                       prefill_chunk_tokens=256, kv_quant=kv_quant, **config_kw)
    return Engine.from_model(model, cfg, MonotonicClock())


@torch.no_grad()
def greedy_continuations(model, kv_quant: str, prompts, args, max_seq_len) -> list[list[int]]:
    eng = engine_for(model, kv_quant, len(prompts), args, max_seq_len)
    reqs = [eng.add_request(p, SamplingParams(max_new_tokens=args.new_tokens, temperature=0.0)) for p in prompts]
    eng.run_until_idle()
    return [r.output_ids for r in reqs]


def decode_speed(model, kv_quant: str, prompts, B: int, args, max_seq_len, device) -> dict:
    def once():
        eng = engine_for(model, kv_quant, B, args, max_seq_len)
        reqs = [eng.add_request(p, SamplingParams(max_new_tokens=args.new_tokens, temperature=0.0)) for p in prompts[:B]]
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
        return n_dec / t_dec

    once()                                                          # warm-up
    runs = [once() for _ in range(args.reps)]
    return {"decode_tok_per_s": statistics.median(runs), "runs": runs}


def measured_kv_bytes_per_token(model, kv_quant: str) -> float:
    """Bytes of KV cache per token, summed over layers, read off real caches holding two blocks."""
    pool = BlockPool(4, 16)
    caches = build_paged_kv_cache(model, pool, 1, kv_quant)
    t = BlockTable(pool)
    t.extend(32)
    total = sum(c.nbytes for c in caches) / 32
    t.free()
    return total


# ---- the router probe ---------------------------------------------------------------------------------------------------

@torch.no_grad()
def router_probe(model, windows, args, device) -> dict:
    """For each MoE layer: capture the input of the router's linear over the evaluation windows (one fp32 forward), then compare the
    top-k expert set chosen with the fp32 router weight against the one chosen with the same weight quantized to int8 / int4.
    Same inputs, so the only difference is the weight."""
    k = model.config.top_k
    layers = [(i, b.moe.router.gate) for i, b in enumerate(model.blocks) if hasattr(b, "moe")]
    if not layers:
        raise RuntimeError("this model has no routers")
    seen: dict[int, list[torch.Tensor]] = {i: [] for i, _ in layers}
    hooks = [g.register_forward_hook(lambda m, inp, out, i=i: seen[i].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu()))
             for i, g in layers]
    for j in range(0, len(windows), args.eval_batch):
        model(torch.tensor(windows[j:j + args.eval_batch], device=device))
    for h in hooks:
        h.remove()
    out = {"top_k": k, "n_experts": layers[0][1].out_features, "tokens": sum(x.shape[0] for x in seen[layers[0][0]]), "layers": []}
    for i, gate in layers:
        x = torch.cat(seen[i])
        w = gate.weight.detach().float().cpu()
        ref = x @ w.T
        g = args.group_size if w.shape[1] % args.group_size == 0 else None
        row = {"layer": i}
        for bits in (8, 4):
            q = QuantLinear(*quantize_weight(w, bits, g), bits, g, w.shape[1])
            lq = q(x)
            same_set = (ref.topk(k, -1).indices.sort(-1).values == lq.topk(k, -1).indices.sort(-1).values).all(-1)
            same_top1 = ref.argmax(-1) == lq.argmax(-1)
            row[f"int{bits}_set_changed"] = float((~same_set).float().mean())
            row[f"int{bits}_top1_changed"] = float((~same_top1).float().mean())
        out["layers"].append(row)
    for bits in (8, 4):
        out[f"int{bits}_set_changed_mean"] = statistics.mean(r[f"int{bits}_set_changed"] for r in out["layers"])
        out[f"int{bits}_top1_changed_mean"] = statistics.mean(r[f"int{bits}_top1_changed"] for r in out["layers"])
    print(f"router: top-{k} of {out['n_experts']} experts, {out['tokens']} tokens per layer. Share of tokens whose expert set changes: "
          f"int8 {100 * out['int8_set_changed_mean']:.2f}%, int4 {100 * out['int4_set_changed_mean']:.2f}%  "
          f"(top-1 expert changes: int8 {100 * out['int8_top1_changed_mean']:.2f}%, int4 {100 * out['int4_top1_changed_mean']:.2f}%)")
    return out


# ---- the matmul probe ---------------------------------------------------------------------------------------------------

def find_weight(model) -> tuple[str, torch.Tensor]:
    for name, m in model.named_modules():
        if name.split(".")[-1] == "w_gate" and isinstance(m, torch.nn.Linear):
            return name, m.weight.detach()
    raise RuntimeError("no w_gate in this model")


def time_fn(fn, device, iters: int = 30) -> float:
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
def matmul_probe(src: Source, args, device) -> dict:
    name, w = find_weight(src.fresh())
    out_f, in_f = w.shape
    lin = torch.nn.Linear(in_f, out_f, bias=False)
    lin.weight.data = w.float().clone()
    g = args.group_size if in_f % args.group_size == 0 else in_f
    forms = {"fp32": copy.deepcopy(lin).to(device)}                 # `.to` moves a module in place, so each form gets its own copy
    forms["bf16"] = copy.deepcopy(lin).to(torch.bfloat16).to(device)
    forms["int8"] = QuantLinear.from_linear(lin, 8, g).to(device)
    forms["int4"] = QuantLinear.from_linear(lin, 4, g).to(device)
    stored = {"fp32": out_f * in_f * 4, "bf16": out_f * in_f * 2, "int8": forms["int8"].nbytes, "int4": forms["int4"].nbytes}
    out = {"weight": name, "shape": [out_f, in_f], "group": g, "stored_bytes": stored, "rows": []}
    for B in args.matmul_batches:
        row = {"B": B}
        for form, mod in forms.items():
            x = torch.randn(B, in_f, device=device, dtype=torch.bfloat16 if form == "bf16" else torch.float32)
            row[form + "_ms"] = 1e3 * time_fn(lambda: mod(x), device)
            row[form + "_gb_per_s_of_stored"] = stored[form] / (row[form + "_ms"] * 1e-3) / 1e9
        row["dequantize_only_int8_ms"] = 1e3 * time_fn(lambda: forms["int8"].weight, device)
        row["dequantize_only_int4_ms"] = 1e3 * time_fn(lambda: forms["int4"].weight, device)
        out["rows"].append(row)
        print(f"matmul B={B:4d}: fp32 {row['fp32_ms']:.3f} ms  bf16 {row['bf16_ms']:.3f}  int8 {row['int8_ms']:.3f}  int4 {row['int4_ms']:.3f}  "
              f"(dequantize alone: int8 {row['dequantize_only_int8_ms']:.3f}, int4 {row['dequantize_only_int4_ms']:.3f})")
    return out


# ---- main ---------------------------------------------------------------------------------------------------------------

def main() -> None:
    p = build_parser()
    args = p.parse_args()
    if (args.checkpoint is None) == (args.hf_dir is None):
        p.error("give exactly one of --checkpoint and --hf-dir")
    device = select_device(args.device)
    src = Source(args)
    want = set(args.only or ["quality", "bytes", "speed", "matmul"])
    variants = [parse_variant(v, args.group_size) for v in args.variants]
    result = {"model": src.label, "environment": describe_environment(device), "args": {k: str(v) for k, v in vars(args).items()},
              "variants": []}
    windows, origin = eval_windows(src, args)
    result["eval"] = {"origin": origin, "windows": len(windows), "window_len": len(windows[0]), "tokens_scored": len(windows) * (len(windows[0]) - 1)}
    rng = random.Random(args.seed)
    flat = [t for w in windows for t in w]
    prompts = [flat[s:s + args.prompt_len] for s in (rng.randrange(0, len(flat) - args.prompt_len) for _ in range(max(args.divergence_prompts, max(args.batch_sizes))))]
    ref_top1, ref_tokens, ref_ppl, ref_speed = None, None, None, {}
    if "matmul" in want:
        result["matmul"] = matmul_probe(src, args, device)
    if "router" in want:
        result["router"] = router_probe(src.fresh().to(device).eval(), windows, args, device)
    for v in variants:
        model = build_variant(src, v, device)
        max_seq_len = model.config.max_seq_len
        rec = {"variant": v["name"], **{k: v[k] for k in ("dtype", "bits", "group", "kv")}}
        if "bytes" in want:
            rec["weight_bytes"] = model_bytes(model)
            rec["kv_bytes_per_token"] = measured_kv_bytes_per_token(model, v["kv"])
        if "quality" in want:
            ev = evaluate(model, windows, v["kv"], args.eval_batch, device)
            rec["ppl"] = ev["ppl"]
            cont = greedy_continuations(model, v["kv"], prompts[:args.divergence_prompts], args, max_seq_len)
            if ref_top1 is None:
                ref_top1, ref_tokens, ref_ppl = ev["top1"], cont, ev["ppl"]
            rec["ppl_change_pct"] = 100 * (ev["ppl"] / ref_ppl - 1)
            rec["top1_agreement"] = float((ev["top1"] == ref_top1).float().mean())
            div = [first_divergence(a, b) for a, b in zip(ref_tokens, cont)]
            rec["first_divergence"] = div
            rec["identical_continuations"] = sum(d is None for d in div)
        if "speed" in want:
            rec["speed"] = {}
            for B in args.batch_sizes:
                rec["speed"][B] = decode_speed(model, v["kv"], prompts, B, args, max_seq_len, device)
                if v["name"] == args.variants[0]:
                    ref_speed[B] = rec["speed"][B]["decode_tok_per_s"]
                rec["speed"][B]["vs_reference"] = rec["speed"][B]["decode_tok_per_s"] / ref_speed[B] if B in ref_speed else None
        result["variants"].append(rec)
        line = f"{v['name']:10s}"
        if "bytes" in want:
            line += f" weights {rec['weight_bytes'] / 1e6:9.1f} MB  kv {rec['kv_bytes_per_token'] / 1024:7.2f} KiB/token"
        if "quality" in want:
            line += f"  ppl {rec['ppl']:9.3f} ({rec['ppl_change_pct']:+.2f}%)  top1 {rec['top1_agreement']:.3f}  same-greedy {rec['identical_continuations']}/{len(rec['first_divergence'])}"
        if "speed" in want:
            line += "  decode tok/s " + " ".join(f"B{B}: {rec['speed'][B]['decode_tok_per_s']:.1f} (x{rec['speed'][B]['vs_reference']:.2f})" for B in args.batch_sizes)
        print(line, flush=True)
        del model
        if args.output:                                             # keep what is measured if a later variant fails
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
