"""Does the engine give the right answers *on this device*? The first thing to run on a rented GPU (journal 065).

The reference is the one everything in `infer/` uses: `generate()` for one request at a time, greedy, contiguous cache, on the
same device. Every configuration of the engine (and one pass through the HTTP server) is held to it. This repeats
`tests/test_engine_matrix.py` on whatever hardware it is run on, with a real checkpoint if one is given, because passing on a
CPU says nothing about a CUDA kernel.

**What "right" means depends on the precision.**

*float32*: every request must get `generate()`'s tokens. At a departure the reference's margin (best logit minus second) is
computed; only a margin within `TIE_STEPS` representable steps (about 0.00001 near a logit of 4) is excused as a `near_tie`.

*Half precision*: token equality is **not** a valid test, and an earlier version of this file that used it was wrong. Different
kernel shapes (one token on a cache, several at once in a verify pass, a padded batch) round differently, and `generate()` does
not even agree with itself across them: measured on the 300M model in bfloat16 on MPS, one logit of `generate()` sat 0.45 from
its float32 value where the engine's verify pass was closer to float32 than the reference was. So the float32 model is taken as
the truth and both are measured against it. The **engine error** is the largest difference from float32 over every row the engine
computed. The **yardstick** is the larger of two errors of the *same half-precision model without the engine*: `generate()`'s along
its own tokens, and a plain uncached forward on exactly the prefixes the engine computed (a drafter reads prefixes `generate()`
never sees, and some are harder than others). A configuration passes if its error is at most `ERROR_FACTOR` times the yardstick
(`ok` when the tokens also match, `within_precision` when they do not), and is a `MISMATCH` otherwise. The factor is a chosen
allowance. A bookkeeping bug (a wrong block, a wrong position) shows as errors of
whole logits, and the float32 run, which is exact, is the sharper test of bookkeeping: run both.

**The HTTP pass** compares the server's text with the engine called directly, one request at a time (the same batches),
exactly: it tests the layer between the two, not the arithmetic.

Quantized configurations change the arithmetic on purpose: they must run, and their token agreement is reported.
Every configuration must also be seen to *use* its feature (`REQUIRED`), or its pass is reported as `not_exercised`.
"""
from __future__ import annotations

import dataclasses
import http.client
import json
import time
from dataclasses import dataclass, field

import torch

from qwenmoe.config import EngineConfig, ModelConfig, ServeConfig
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.precision import position_buffers_are_float32
from qwenmoe.infer.request import SamplingParams
from qwenmoe.infer.server import InferenceServer
from qwenmoe.model.kv_cache import build_kv_cache

TIE_STEPS = 4
ERROR_FACTOR = 2.0
PASSING = ("ok", "near_tie", "within_precision", "ran")
# Long enough, and similar enough, for every feature to have something to do whatever the tokenizer: a shared opening longer than a
# cache block (prefix hits), repeated text (an n-gram drafter), and eight requests (more than a tight pool can hold at once).
_SHARED = "the quick brown fox jumps over the lazy dog and then the quick brown fox sleeps under the old tree while "
PROMPTS = [_SHARED + "the dog", _SHARED + "a bird", "once upon a time there was a small village by the sea and in the village",
           "ab ab ab ab ab ab ab ab ab ab ab ab", _SHARED + "the dog", "the results of the study show that the method works and that the",
           "in the beginning there was nothing but the sound of", "ab ab ab ab ab ab ab ab ab ab ab ab ab ab"]
# what must have happened for a configuration's pass to mean anything
REQUIRED = {"chunked prefill": ("partial_prefills",), "prefix caching": ("prefix_hit_tokens",), "n-gram speculation": ("drafted",),
            "tight pool (preemption)": ("preemptions",), "chunked + prefix + n-gram + tight": ("partial_prefills", "prefix_hit_tokens", "drafted", "preemptions"),
            "mtp speculation": ("drafted",)}


@dataclass
class ConfigResult:
    name: str
    status: str                       # ok | near_tie | within_precision | ran | not_exercised | MISMATCH | error
    seconds: float = 0.0
    requests: int = 0
    matching: int = 0
    engine_error: float | None = None             # half precision only: largest |engine logit - float32 logit|
    yardstick: float | None = None                # half precision only: the error the same model makes without the engine
    divergences: list[dict] = field(default_factory=list)
    detail: str = ""
    features: dict = field(default_factory=dict)


def tiny_model_and_tokenizer(max_seq_len: int = 256):
    """A small random model with a context-sensitive init (journal 055: at the default init greedy tokens barely depend on the
    prompt, so a comparison would pass with attention broken) and an MTP head, for running the check without a checkpoint."""
    from configs.presets import SMOKE_TEST
    from qwenmoe.model.transformer import QwenMoEModel
    from qwenmoe.tokenizer.char import CharTokenizer

    tok = CharTokenizer()
    tok.train("abcdefghijklmnopqrstuvwxyz ")
    config: ModelConfig = dataclasses.replace(SMOKE_TEST, vocab_size=tok.vocab_size, max_seq_len=max_seq_len, init_std=0.6, mtp_depth=1)
    torch.manual_seed(0)
    return QwenMoEModel(config).eval(), tok


class Truth:
    """The float32 model's logits for a token prefix (a full, uncached forward), remembered: configurations share prefixes.
    With `half` (the model under test), also that model's own plain error on a prefix."""

    def __init__(self, model, device: str, half=None):
        self.model, self.device, self.half = model, device, half
        self._seen: dict[tuple[int, ...], torch.Tensor] = {}
        self._plain: dict[tuple[int, ...], float] = {}

    @torch.no_grad()
    def __call__(self, prefix: list[int]) -> torch.Tensor:
        key = tuple(prefix)
        if key not in self._seen:
            self._seen[key] = self.model(torch.tensor([prefix], device=self.device))[0][0, -1].float().cpu()
        return self._seen[key]

    def error(self, logits: torch.Tensor, prefix: list[int]) -> float:
        return float((logits.float().cpu() - self(prefix)).abs().max())

    @torch.no_grad()
    def plain_error(self, prefix: list[int]) -> float:
        key = tuple(prefix)
        if key not in self._plain:
            self._plain[key] = self.error(self.half(torch.tensor([prefix], device=self.device))[0][0, -1], prefix)
        return self._plain[key]


def one_at_a_time_config(model) -> dict:
    """The plain engine: blocks sized to the model, a pool holding four full-length sequences."""
    cap = model.config.max_seq_len
    bs = 4 if cap <= 128 else 16
    return dict(block_size=bs, num_blocks=-(-cap // bs) * 4, max_num_seqs=4, max_num_batched_tokens=cap, prefill_chunk_tokens=cap)


def engine_configs(model) -> list[tuple[str, dict, bool]]:
    """(name, EngineConfig overrides, exact?) for every configuration this model can run."""
    base = one_at_a_time_config(model)
    full = base["num_blocks"] // 4                            # blocks one full-length sequence needs
    chunk = dict(chunked_prefill=True, prefill_chunk_tokens=5)
    tight = dict(num_blocks=full, max_num_seqs=8)             # the smallest legal pool, and enough requests at once to overflow it
    out = [("baseline", base, True),
           ("chunked prefill", {**base, **chunk}, True),
           ("prefix caching", {**base, "prefix_caching": True}, True),
           ("n-gram speculation", {**base, "speculative": "ngram", "num_draft_tokens": 3}, True),
           ("tight pool (preemption)", {**base, **tight}, True),
           ("chunked + prefix + n-gram + tight", {**base, **chunk, **tight, "prefix_caching": True, "speculative": "ngram", "num_draft_tokens": 3}, True)]
    if model.config.ffn_type == "moe":
        out.append(("moe gather path", {**base, "moe_gather_threshold": 64}, True))
    if getattr(model.config, "mtp_depth", 0) >= 1:
        out.append(("mtp speculation", {**base, "speculative": "mtp", "num_draft_tokens": 1}, True))
    out.append(("int8 KV cache", {**base, "kv_quant": "int8"}, False))
    return out


@torch.no_grad()
def reference_run(model, tok, prompts: list[str], n_new: int, device: str, truth: Truth | None = None) -> tuple[list[list[int]], float | None]:
    """`generate()`'s loop (greedy, contiguous cache), one prompt at a time, keeping token ids so no text round trip can hide a
    token. With `truth`, also the reference error: the largest difference from float32 at any step."""
    out, worst = [], None if truth is None else 0.0
    for p in prompts:
        ids = tok.encode(p)
        caches = build_kv_cache(model)
        step, offset, got = torch.tensor([ids], device=device), 0, []
        for _ in range(n_new):
            logits = model(step, kv_caches=caches, position_offset=offset)[0][0, -1]
            if truth is not None:
                worst = max(worst, truth.error(logits, ids + got))
            offset += step.shape[1]
            nxt = int(logits.argmax(dim=-1))
            got.append(nxt)
            step = torch.tensor([[nxt]], device=device)
        out.append(got)
    return out, worst


@torch.no_grad()
def margin_at(model, prefix_ids: list[int], device: str) -> tuple[float, float]:
    """(best - second best, best) logit the reference gives after `prefix_ids`, from a full uncached forward."""
    logits = model(torch.tensor([prefix_ids], device=device))[0][0, -1].float()
    top = torch.topk(logits, 2).values
    return float(top[0] - top[1]), float(top[0])


def tie_threshold(dtype: torch.dtype, best_logit: float) -> float:
    return TIE_STEPS * torch.finfo(dtype).eps * max(1.0, abs(best_logit))


def divergences_of(got: list[list[int]], want: list[list[int]]) -> list[dict]:
    out = []
    for i, (g, w) in enumerate(zip(got, want)):
        if g != w:
            k = next((j for j, (a, b) in enumerate(zip(g, w)) if a != b), min(len(g), len(w)))
            out.append({"request": i, "at": k, "got_len": len(g), "want_len": len(w)})
    return out


def judge_float32(model, tok, prompts, got, want, device: str) -> tuple[str, list[dict]]:
    """Exact, with ties excused only within a few representable steps."""
    status, found = "ok", divergences_of(got, want)
    for d in found:
        i, k = d["request"], d["at"]
        if k >= min(d["got_len"], d["want_len"]):                        # one is a prefix of the other: a length bug, not a tie
            return "MISMATCH", found
        margin, best = margin_at(model, tok.encode(prompts[i]) + want[i][:k], device)
        d.update(margin=margin, threshold=tie_threshold(torch.float32, best))
        if margin > d["threshold"]:
            return "MISMATCH", found
        status = "near_tie"
    return status, found


def judge_half(engine_error: float, yardstick: float, got, want) -> tuple[str, list[dict]]:
    """Half precision: the engine may be off float32 by no more than a factor of what the model is off without the engine."""
    found = divergences_of(got, want)
    if any(d["got_len"] != d["want_len"] for d in found) or engine_error > ERROR_FACTOR * yardstick:
        return "MISMATCH", found
    return ("within_precision" if found else "ok"), found


def record_logits(engine: Engine, sink) -> None:
    """Call `sink(token_prefix, logits)` for every row the engine's runner computes, without changing what it returns."""
    runner = engine.runner
    prefill, decode, verify = runner.prefill, runner.decode, runner.verify

    def on_prefill(reqs):
        prefixes = [list(r.tokens[:r.num_computed_tokens + r.scheduled_tokens]) for r in reqs]      # a chunk ends mid-prompt
        out = prefill(reqs)
        for prefix, row in zip(prefixes, out):
            sink(prefix, row)
        return out

    def on_decode(reqs):
        prefixes = [list(r.tokens) for r in reqs]
        out = decode(reqs)
        for prefix, row in zip(prefixes, out):
            sink(prefix, row)
        return out

    def on_verify(reqs, drafts):
        bases = [list(r.tokens) for r in reqs]
        out = verify(reqs, drafts)
        width = out.shape[1]
        for base, draft, rows in zip(bases, drafts, out):
            for j in range(len(draft) + 1):                               # a row's real positions are its last 1 + k columns
                sink(base + draft[:j], rows[width - len(draft) - 1 + j])
        return out

    runner.prefill, runner.decode, runner.verify = on_prefill, on_decode, on_verify


def run_engine(model, tok, prompts, n_new, overrides: dict, truth: Truth | None = None) -> tuple[list[list[int]], dict, tuple[float, float] | None]:
    """(output ids per request, which features ran, (engine error, plain error on the same prefixes) against `truth`, or None)."""
    eng = Engine.from_model(model, EngineConfig(**overrides))
    errors = [0.0, 0.0]

    def sink(prefix, row):
        errors[0] = max(errors[0], truth.error(row, prefix))
        errors[1] = max(errors[1], truth.plain_error(prefix))

    if truth is not None:
        record_logits(eng, sink)
    reqs = [eng.add_request(tok.encode(p), SamplingParams(max_new_tokens=n_new)) for p in prompts]
    eng.run_until_idle()
    features = {"preemptions": sum(r.n_preemptions for r in reqs), "prefix_hit_tokens": sum(row["prefix_hit_tokens"] for row in eng.stats),
                "partial_prefills": sum(row["partial_prefills"] for row in eng.stats), **{k: v for k, v in eng.spec_stats().items() if k in ("drafted", "accepted")}}
    if eng.pool.n_used and not overrides.get("prefix_caching"):
        raise RuntimeError(f"{eng.pool.n_used} blocks still held after every request finished")
    return [r.output_ids for r in reqs], features, (errors[0], errors[1]) if truth is not None else None


def run_server(model, tok, prompts, n_new, overrides: dict) -> list[str]:
    server = InferenceServer(lambda: Engine.from_model(model, EngineConfig(**overrides), tokenizer=tok), ServeConfig(port=0), model_name="smoke").start()
    try:
        if not server.wait_ready(600):
            raise RuntimeError(f"the server never became ready: {server.fatal!r}")
        texts = []
        for p in prompts:                                           # one after another: every request is a batch of one
            c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=300)
            c.request("POST", "/v1/completions", body=json.dumps({"prompt": p, "max_tokens": n_new}))
            r = c.getresponse()
            body = json.loads(r.read())
            c.close()
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {body}")
            texts.append(body["choices"][0]["text"])
        return texts
    finally:
        server.close()


def run_smoke(model, tok, device: str, *, truth_model=None, n_new: int = 24, prompts: list[str] | None = None, serve: bool = True, log=print) -> dict:
    """Every configuration against the reference. `truth_model` (the float32 model) is required when `model` is half precision.
    Returns a report; `report["passed"]` is False on any MISMATCH, error or unexercised feature."""
    dtype = next(model.parameters()).dtype
    half = dtype != torch.float32
    if half and truth_model is None:
        raise ValueError("a half-precision run needs truth_model, the same weights in float32: see the module docstring")
    cap = model.config.max_seq_len
    prompts = prompts or PROMPTS
    ids = [tok.encode(p) for p in prompts]
    if max(len(x) for x in ids) + n_new >= cap:
        raise ValueError(f"prompts of up to {max(len(x) for x in ids)} tokens plus {n_new} new ones do not fit max_seq_len {cap}")
    position_ok = position_buffers_are_float32(model)
    truth = Truth(truth_model, device, half=model) if half else None
    want, ref_error = reference_run(model, tok, prompts, n_new, device, truth)
    if half:
        log(f"  reference error: generate() in {dtype} is up to {ref_error:.4f} logits from float32; the engine may be up to {ERROR_FACTOR:g}x "
            "its yardstick (that, or the plain model's error on the engine's own prefixes, whichever is larger)")
    results: list[ConfigResult] = []

    def show(res: ConfigResult) -> None:
        results.append(res)
        err = "" if res.engine_error is None else f"error {res.engine_error:.4f} (yardstick {res.yardstick:.4f})  "
        log(f"  {res.name:<36} {res.status:<16} {res.matching}/{res.requests}  {res.seconds:6.2f}s  {err}{res.detail}")
        for d in res.divergences:
            extra = f": margin {d['margin']} (tie threshold {d['threshold']})" if "margin" in d else ""
            log(f"      request {d['request']} departs at token {d['at']}{extra}")

    for name, overrides, exact in engine_configs(model):
        res = ConfigResult(name, "error", requests=len(prompts))
        t = time.perf_counter()
        try:
            got, res.features, errors = run_engine(model, tok, prompts, n_new, overrides, truth if exact else None)
            if errors is not None:
                res.engine_error, res.yardstick = errors[0], max(errors[1], ref_error)
            res.matching = sum(g == w for g, w in zip(got, want))
            if not exact:
                res.status = "ran"
            else:
                res.status, res.divergences = (judge_half(res.engine_error, res.yardstick, got, want) if half
                                               else judge_float32(model, tok, prompts, got, want, device))
                idle = [f for f in REQUIRED.get(name, ()) if not res.features.get(f)]
                if idle and res.status != "MISMATCH":
                    res.status, res.detail = "not_exercised", f"the pass proves nothing: {', '.join(idle)} stayed 0 with this model and these prompts"
        except Exception as exc:                                    # noqa: BLE001 - one broken configuration must not hide the others
            res.detail = f"{type(exc).__name__}: {exc}"[:300]
        res.seconds = round(time.perf_counter() - t, 3)
        show(res)
    if serve:
        res = ConfigResult("HTTP server", "error", requests=len(prompts))
        t = time.perf_counter()
        try:
            overrides = one_at_a_time_config(model)
            direct = [tok.decode(run_engine(model, tok, [p], n_new, overrides)[0][0]) for p in prompts]
            texts = run_server(model, tok, prompts, n_new, overrides)
            res.matching = sum(a == b for a, b in zip(texts, direct))
            res.status = "ok" if texts == direct else "MISMATCH"
            if texts != direct:
                res.detail = "the server's text differs from the same engine called directly"
        except Exception as exc:                                    # noqa: BLE001
            res.detail = f"{type(exc).__name__}: {exc}"[:300]
        res.seconds = round(time.perf_counter() - t, 3)
        show(res)
    passed = position_ok and all(r.status in PASSING for r in results)
    return {"passed": passed, "device": device, "dtype": str(dtype), "n_new": n_new, "prompts": len(prompts), "position_buffers_float32": position_ok,
            "reference_error_logits": ref_error, "error_factor": ERROR_FACTOR if half else None, "results": [dataclasses.asdict(r) for r in results]}
