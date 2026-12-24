"""`site/inference/js/course-logic.js` is the arithmetic behind the inference course's calculators. Every function in it is
replayed here against the real Python it ports (budget, bench, build_padding_mask, generate_batch, BlockPool, Engine with a stub
runner, PrefixCache) through Node, so a lesson page cannot teach something the code does not do. Skipped without Node."""
import dataclasses
import importlib.util
import json
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from qwenmoe.config import EngineConfig
from qwenmoe.infer import budget
from qwenmoe.infer.bench import FakeClock, percentile, percentile_is_resolved
from qwenmoe.infer.engine import Engine
from qwenmoe.infer.paged_cache import BlockPool, BlockTable
from qwenmoe.infer.request import SamplingParams
from qwenmoe.model.attention import build_padding_mask

ROOT = Path(__file__).resolve().parents[1]
LOGIC = ROOT / "site" / "inference" / "js" / "course-logic.js"
PRESETS = ROOT / "site" / "inference" / "js" / "presets.js"
UI = ROOT / "site" / "inference" / "js" / "course-ui.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")

DRIVER = r"""
const L = require(process.argv[1]);
const P = require(process.argv[2]);
const calls = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = calls.map((c) => {
  const args = c.args.map((a) => (a && a.$model ? P.models[a.$model] : a));
  return L[c.fn](...args);
});
process.stdout.write(JSON.stringify(out, (k, v) => (v === Infinity ? "Infinity" : v)));
"""


def node(calls):
    p = subprocess.run(["node", "-e", DRIVER, str(LOGIC), str(PRESETS)], input=json.dumps(calls), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def close(a, b, tol=1e-9):
    if b is None:
        return a is None
    return abs(a - b) <= tol * max(1.0, abs(b))


def builder():
    spec = importlib.util.spec_from_file_location("build_inference_course", ROOT / "scripts" / "build_inference_course.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_inference_course"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_course_ui_script_parses():
    """A parse error leaves every calculator as an empty widget."""
    p = subprocess.run(["node", "--check", str(UI)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr


@pytest.fixture(scope="module")
def configs():
    b = builder()
    from configs.presets import SCALE_300M
    out = {"ours": dataclasses.replace(SCALE_300M, vocab_size=4097)}
    q = b.qwen3_config()
    if q is not None:
        out["qwen3"] = q
    return out


# ---- 047: the budget ---------------------------------------------------------------------------------------------------

def test_the_presets_file_is_what_the_builder_computes_from_the_real_code():
    b = builder()
    fresh = b.compute_presets()
    stored = json.loads(PRESETS.read_text()[PRESETS.read_text().index("{"): PRESETS.read_text().rindex("};") + 1])
    assert stored["models"]["ours"] == fresh["models"]["ours"]
    if "qwen3" in fresh["models"]:
        assert stored["models"]["qwen3"] == fresh["models"]["qwen3"]
    assert stored["paged"] == fresh["paged"] and stored["configFields"] == fresh["configFields"]


def test_the_decode_step_matches_budget_py_for_both_models(configs):
    rng = random.Random(0)
    calls, wants = [], []
    for name, cfg in configs.items():
        for _ in range(40):
            batch, ctx = rng.choice([1, 2, 4, 8, 32, 64, 200]), rng.choice([1, 16, 64, 256, 1024, 4096])
            dtype, kvd = rng.choice([1, 2, 4]), rng.choice([None, 1, 2, 4])
            touched = None if name == "qwen3" or rng.random() < 0.3 else rng.choice([2, 3.5, 5, 8])
            bw, peak = rng.choice([213.4e9, 900e9, 3.35e12]), rng.choice([6.8e12, 60e12, 900e12])
            calls.append({"fn": "decodeStep", "args": [{"$model": name}, {"batch": batch, "context": ctx, "dtypeBytes": dtype, "kvDtypeBytes": kvd,
                                                          "touched": touched, "bw": bw, "peak": peak}]})
            s = budget.decode_step(cfg, batch, ctx, dtype, kv_dtype_bytes=kvd, experts_touched_per_layer=touched)
            wants.append({"weights": s.weight_bytes_read, "kvPerSeq": ctx * budget.kv_bytes_per_token(cfg, kvd or dtype), "bytes": s.bytes_moved,
                          "flops": s.flops, "tMem": s.memory_time_s(bw), "tCompute": s.compute_time_s(peak), "floor": s.lower_bound_s(bw, peak),
                          "intensity": s.intensity, "ridge": budget.ridge_point(bw, peak), "ceiling": budget.intensity_ceiling(cfg, ctx, dtype, kv_dtype_bytes=kvd),
                          "crossover": budget.crossover_batch(cfg, ctx, dtype, bw, peak, kv_dtype_bytes=kvd, experts_touched_per_layer=touched),
                          "bound": s.bound_by(bw, peak)})
    for got, want in zip(node(calls), wants):
        for k, v in want.items():
            assert (got[k] == v) if k == "bound" else close(got[k], v), (k, got[k], v)


def test_how_many_sequences_fit_matches_budget_py(configs):
    rng = random.Random(1)
    calls, wants = [], []
    for name, cfg in configs.items():
        for _ in range(30):
            ctx, dtype, reserve = rng.choice([64, 256, 4096]), rng.choice([2, 4]), rng.choice([0.0, 0.1, 0.3])
            mem = rng.choice([8, 24, 80]) * 2**30
            calls.append({"fn": "maxConcurrent", "args": [{"$model": name}, {"context": ctx, "dtypeBytes": dtype, "kvDtypeBytes": None, "memBytes": mem, "reserve": reserve}]})
            wants.append(budget.max_concurrent_sequences(cfg, dtype, mem, ctx, reserve))
    assert node(calls) == wants


# ---- 048: percentiles and the queue -----------------------------------------------------------------------------------------

def test_percentiles_match_bench_py_and_resolution_matches():
    rng = random.Random(2)
    calls, wants = [], []
    for _ in range(80):
        vals = [round(rng.uniform(0, 100), 3) for _ in range(rng.randrange(1, 60))]
        q = rng.choice([0, 25, 50, 90, 95, 99, 99.9, 100])
        calls.append({"fn": "percentile", "args": [vals, q]})
        wants.append(percentile(vals, q))
        calls.append({"fn": "percentileResolved", "args": [len(vals), q]})
        wants.append(percentile_is_resolved(len(vals), q))
    for got, want in zip(node(calls), wants):
        assert (got == want) if isinstance(want, bool) else close(got, want)


def test_lindleys_recursion_and_pollaczek_khinchine():
    arrivals = [0, 1, 2, 3, 10]                                          # math doc 048 Part 4, worked by hand
    got = node([{"fn": "lindley", "args": [arrivals, 2]}])[0]
    assert got["start"] == [0, 2, 4, 6, 10] and got["wait"] == [0, 1, 2, 3, 0] and got["finish"] == [2, 4, 6, 8, 12]
    rng = random.Random(3)
    calls, wants = [], []
    for _ in range(40):
        a = sorted(round(rng.uniform(0, 30), 2) for _ in range(rng.randrange(1, 25)))
        s = [round(rng.uniform(0.1, 4), 2) for _ in a]
        calls.append({"fn": "lindley", "args": [a, s]})
        prev, start, wait = 0.0, [], []
        for x, sv in zip(a, s):
            st = max(x, prev)
            start.append(st)
            wait.append(st - x)
            prev = st + sv
        wants.append((start, wait))
    for got, (start, wait) in zip(node(calls), wants):
        assert all(close(g, w) for g, w in zip(got["start"], start)) and all(close(g, w) for g, w in zip(got["wait"], wait))
    pk = node([{"fn": "pkWait", "args": [0.5, 1.0, 1.0]}, {"fn": "pkWait", "args": [1.0, 1.0, 1.0]}])
    assert close(pk[0], 0.5 * 1.0 / (2 * (1 - 0.5))) and pk[1] == "Infinity"      # M/D/1 at rho 0.5: 0.5 s


def test_the_decode_step_budget_arithmetic():
    got = node([{"fn": "stepBudget", "args": [{"stepMs": 29.7, "syncs": 60, "syncUs": 190.3, "ops": 2339, "issueUs": 2.5}]}])[0]
    assert close(got["syncMs"], 60 * 190.3 / 1000) and close(got["opMs"], 2339 * 2.5 / 1000)
    assert close(got["rest"], 29.7 - got["syncMs"] - got["opMs"]) and close(got["speedup"], 29.7 / (29.7 - got["syncMs"]))


# ---- 050: padding, positions, masks -----------------------------------------------------------------------------------------

def test_the_padding_layout_and_attention_rule_match_build_padding_mask():
    rng = random.Random(4)
    for _ in range(25):
        lengths = [rng.randrange(1, 9) for _ in range(rng.randrange(1, 6))]
        W = max(lengths)
        valid = torch.zeros(len(lengths), W, dtype=torch.bool)
        for b, n in enumerate(lengths):
            valid[b, W - n:] = True
        mask = build_padding_mask(valid, W)
        causal = torch.tril(torch.ones(W, W, dtype=torch.bool))
        calls = [{"fn": "paddingLayout", "args": [lengths]}] + [{"fn": "attentionAllowed", "args": [lengths, b]} for b in range(len(lengths))]
        res = node(calls)
        pos = torch.arange(W)[None, :] - torch.tensor([W - n for n in lengths])[:, None]
        for b in range(len(lengths)):
            assert res[0]["valid"][b] == valid[b].tolist()
            assert [p for p in res[0]["positions"][b] if p is not None] == pos[b][valid[b]].tolist()
            want = ((mask[b, 0] == 0) & causal).tolist()
            assert res[1 + b] == want


# ---- 051 and 053: experts touched and padding waste -------------------------------------------------------------------------

def test_expected_experts_touched_is_the_uniform_routing_formula_and_matches_a_simulation():
    calls = [{"fn": "expectedExperts", "args": [N, k, T]} for N in (8, 64) for k in (1, 2, 6) for T in (1, 2, 8, 21, 64)]
    got = node(calls)
    for c, g in zip(calls, got):
        N, k, T = c["args"]
        assert close(g, N * (1 - (1 - k / N) ** T))
    rng = random.Random(5)                                                # and it IS the mean of random routing
    N, k, T, trials = 8, 2, 7, 20000
    mean = sum(len({e for _ in range(T) for e in rng.sample(range(N), k)}) for _ in range(trials)) / trials
    assert abs(mean - node([{"fn": "expectedExperts", "args": [N, k, T]}])[0]) < 0.03


def test_slot_waste_matches_what_generate_batch_reports():
    from qwenmoe.infer.batch import generate_batch
    from tests.test_infer_batch import TOK, model_for

    model = model_for("gqa_rope")
    rng = random.Random(6)
    for _ in range(8):
        lengths = [rng.randrange(1, 12) for _ in range(rng.randrange(2, 6))]
        new = rng.randrange(2, 7)
        prompts = ["".join(rng.choice("abcdefghij ") for _ in range(n)) for n in lengths]
        _, stats = generate_batch(model, TOK, prompts, max_new_tokens=new, temperature=0, return_stats=True)
        js = node([{"fn": "slotWaste", "args": [lengths, new]}])[0]
        assert js["computed"] == stats.slots_computed and js["real"] == stats.slots_real and js["padded"] == stats.slots_wasted
        assert close(js["fraction"], js["formula"])                         # (W - mean) / (W + N - 1)


# ---- 054: the paged cache ----------------------------------------------------------------------------------------------------

def test_paged_usage_matches_real_block_tables():
    rng = random.Random(7)
    for _ in range(25):
        lengths = [rng.randrange(1, 90) for _ in range(rng.randrange(1, 20))]
        bs = rng.choice([1, 2, 4, 8, 16, 32])
        pool = BlockPool(sum(-(-n // bs) for n in lengths), bs)
        for n in lengths:
            BlockTable(pool).extend(n)
        js = node([{"fn": "pagedUsage", "args": [lengths, bs, 128]}])[0]
        assert js["blocks"] == pool.n_used and js["paged"] == pool.n_used * bs and js["live"] == sum(lengths)
        assert js["wasteSlots"] <= js["maxWasteSlots"]                       # at most b - 1 per sequence
        assert js["reserveMax"] == len(lengths) * 128 and js["padToLongest"] == len(lengths) * max(lengths)


# ---- 055: static against continuous batching -------------------------------------------------------------------------------------

class Stub:
    V = 16

    def _logits(self, reqs):
        out = torch.zeros(len(reqs), self.V)
        for i, r in enumerate(reqs):
            out[i, (r.tokens[-1] + 1) % self.V] = 1.0
        return out

    prefill = decode = _logits


def stub_engine(slots, *, chunk=None, budget_tokens=64, prefix=False, blocks=512, bs=4, max_seq=128):
    if chunk is None:
        max_seq = min(max_seq, budget_tokens)          # the scheduler requires max_num_batched_tokens >= max_seq_len without chunking
    cfg = EngineConfig(block_size=bs, num_blocks=blocks, max_num_seqs=slots, max_num_batched_tokens=budget_tokens, prefill_chunk_tokens=chunk or budget_tokens,
                       chunked_prefill=chunk is not None, prefix_caching=prefix, block_headroom=0)
    pool = BlockPool(cfg.num_blocks, cfg.block_size)
    clock = FakeClock()
    return Engine(Stub(), pool, cfg, max_seq, clock), clock


def run_continuous(reqs, slots):
    eng, clock = stub_engine(slots)
    pending = sorted(range(len(reqs)), key=lambda i: (reqs[i]["arrive"], i))
    ids, times = {}, {i: [] for i in range(len(reqs))}
    for _ in range(500):
        t = clock.now()
        while pending and reqs[pending[0]]["arrive"] <= t:
            i = pending.pop(0)
            ids[eng.add_request([1, 2, 3, 4], SamplingParams(max_new_tokens=reqs[i]["tokens"]), arrival_time=reqs[i]["arrive"]).id] = i
        for e in eng.step():
            if e.token_id is not None:
                times[ids[e.request_id]].append(t)
        clock.advance(1.0)
        if not pending and not eng.has_unfinished:
            break
    return times


def test_the_continuous_simulation_gives_the_real_engines_token_times():
    rng = random.Random(8)
    cases = [([{"arrive": 0, "tokens": 6}, {"arrive": 0, "tokens": 2}, {"arrive": 1, "tokens": 2}], 2)]     # math doc 055 Part 1
    for _ in range(40):
        n = rng.randrange(1, 8)
        cases.append(([{"arrive": rng.randrange(0, 12), "tokens": rng.randrange(1, 9)} for _ in range(n)], rng.randrange(1, 5)))
    got = node([{"fn": "simulateContinuous", "args": [r, s]} for r, s in cases])
    for (reqs, slots), g in zip(cases, got):
        want = run_continuous(reqs, slots)
        assert [r["times"] for r in g["requests"]] == [[float(x) for x in want[i]] for i in range(len(reqs))], (reqs, slots)
    first = got[0]["requests"]                                                # the hand numbers of the doc
    assert first[0]["times"] == [0, 1, 2, 3, 4, 5] and first[1]["times"] == [0, 1] and first[2]["times"] == [2, 3] and first[2]["ttft"] == 1


def test_the_static_simulation_is_the_docs_hand_timeline():
    got = node([{"fn": "simulateStatic", "args": [[{"arrive": 0, "tokens": 6}, {"arrive": 0, "tokens": 2}, {"arrive": 1, "tokens": 2}], 2]}])[0]
    r = got["requests"]
    assert [x["ttft"] for x in r] == [0, 0, 5] and [x["finish"] for x in r] == [6, 6, 8] and got["batches"][1]["start"] == 6   # math doc 055: C waits 5, B returns at 6


# ---- 056: chunked prefill -----------------------------------------------------------------------------------------------------------

def real_chunk_rows(P, chunk, D, budget_tokens):
    eng, clock = stub_engine(D + 1, chunk=chunk, budget_tokens=budget_tokens)
    for _ in range(D):
        eng.add_request([1], SamplingParams(max_new_tokens=400))
    eng.step()                                                              # the D short requests prefill and start decoding
    long = eng.add_request(list(range(1, P + 1)), SamplingParams(max_new_tokens=3))
    rows = []
    while long.num_computed_tokens < P and len(rows) < 100:
        eng.step()
        s = eng.stats[-1]
        rows.append({"prefill": s["prefill_tokens"], "decode": s["decode_tokens"]})
    return rows


def test_the_chunk_plan_matches_the_real_scheduler():
    rng = random.Random(9)
    for _ in range(25):
        D = rng.randrange(0, 6)
        budget_tokens = rng.randrange(D + 1, D + 40)               # D + 1: one spare token per iteration
        chunk = rng.randrange(1, budget_tokens + 1)               # EngineConfig requires chunk <= the token budget
        P = rng.randrange(2, 90)
        want = real_chunk_rows(P, chunk, D, budget_tokens)
        js = node([{"fn": "chunkPlan", "args": [P, chunk, D, budget_tokens]}])[0]
        assert js == want, (P, chunk, D, budget_tokens, js, want)
    assert node([{"fn": "chunkPlan", "args": [224, None, 6, 4096]}])[0] == [{"prefill": 224, "decode": 6}]     # no chunking: one iteration
    assert close(node([{"fn": "iterationCost", "args": [51.9, 0.307, 64]}])[0], 51.9 + 0.307 * 64)


# ---- 057: prefix caching ---------------------------------------------------------------------------------------------------------------

def test_prefix_hits_and_savings_match_the_real_cache():
    rng = random.Random(10)
    for _ in range(25):
        bs = rng.choice([2, 4, 8])
        L = rng.randrange(bs + 1, 60)
        S = rng.randrange(0, L)
        sharers = rng.randrange(1, 6)
        shared = [rng.randrange(1, 15) for _ in range(S)]
        eng, _ = stub_engine(4, prefix=True, bs=bs)
        prompts = []
        for _ in range(sharers):
            p = shared + [rng.randrange(1, 15) for _ in range(L - S)]
            prompts.append(p)
        cached = []
        for p in prompts:
            r = eng.add_request(p, SamplingParams(max_new_tokens=2))
            eng.run_until_idle()
            cached.append(r.n_cached_tokens)
        js = node([{"fn": "prefixSavings", "args": [sharers, S, L, bs]}])[0]
        # random suffixes can accidentally agree with an earlier prompt past S, so the real count is at least the model's;
        # with suffixes that cannot coincide (below) it is exactly the formula
        assert sum(cached) >= js["saved"], (cached, js)

    eng, _ = stub_engine(4, prefix=True, bs=4)
    L, S, sharers = 21, 10, 5
    cached = []
    for k in range(sharers):
        p = list(range(1, S + 1)) + [100 + k * 50 + j for j in range(L - S)]    # suffixes that never coincide
        r = eng.add_request(p, SamplingParams(max_new_tokens=2))
        eng.run_until_idle()
        cached.append(r.n_cached_tokens)
    js = node([{"fn": "prefixSavings", "args": [sharers, S, L, 4]}])[0]
    assert sum(cached) == js["saved"] == (sharers - 1) * 8                  # 10 // 4 = 2 whole blocks = 8 tokens for each later sharer
    a = list(range(1, 17))
    b = a[:8] + [99] * 8
    assert node([{"fn": "prefixHitBlocks", "args": [a, b, 4]}, {"fn": "prefixHitBlocks", "args": [a, a, 4]}]) == [2, 3]   # identical prompt: capped so one token is computed


# ---- 058: inverse-CDF sampling -------------------------------------------------------------------------------------------------------

def test_draw_from_cdf_matches_the_real_sampler():
    from qwenmoe.model.generate import draw_from_cdf
    rng = random.Random(11)
    calls, wants = [], []
    for _ in range(300):
        n = rng.randrange(1, 9)
        probs = [rng.choice([0.0, 0.0, rng.random()]) for _ in range(n)]
        if sum(probs) == 0:
            probs[rng.randrange(n)] = 1.0
        t = sum(probs)
        probs = [x / t for x in probs]
        u = rng.choice([0.0, 0.5, 0.999999, rng.random(), rng.random()])
        calls.append({"fn": "drawFromCdf", "args": [probs, u]})
        wants.append(int(draw_from_cdf(torch.tensor([probs], dtype=torch.float64), torch.tensor([[u]], dtype=torch.float64))[0, 0]))
    assert [r["id"] for r in node(calls)] == wants


# ---- 059: speculative decoding ---------------------------------------------------------------------------------------------------------

def test_expected_tokens_break_even_and_the_verify_cost_match_the_real_code(configs):
    from qwenmoe.infer.speculative import break_even_alpha, expected_tokens_per_forward
    rng = random.Random(14)
    calls, wants = [], []
    for _ in range(120):
        k, alpha = rng.randrange(1, 9), rng.choice([0.0, 0.2, 0.5, 0.8, 1.0, rng.random()])
        calls.append({"fn": "expectedTokensPerForward", "args": [alpha, k]})
        wants.append(expected_tokens_per_forward(alpha, k))
    for _ in range(120):
        k, c = rng.randrange(1, 9), rng.choice([0.9, 1.0, 1.01, 1.3, 2.0, 5.0, 9.0, rng.uniform(1, 4)])
        calls.append({"fn": "breakEvenAlpha", "args": [c, k]})
        wants.append(break_even_alpha(c, k))
    got = node(calls)
    assert all(close(g, w) for g, w in zip(got, wants))
    for name, cfg in configs.items():
        N, tk, dense = cfg.n_routed_experts, cfg.top_k, name == "qwen3"
        for _ in range(60):
            B, k = rng.choice([1, 2, 4, 8, 16, 64, 256]), rng.randrange(1, 9)
            ctx, dtb = rng.choice([32, 96, 512]), rng.choice([2, 4])
            bw, peak = rng.choice([213.4e9, 900e9]), rng.choice([6.8e12, 60e12])

            def step(T):
                touched = None if dense else min(max(N * (1 - (1 - tk / N) ** T), tk), N)
                t_mem = (budget.weight_bytes_read_per_step(cfg, dtb, touched) + B * budget.kv_bytes(cfg, ctx, dtb)) / bw
                return max(t_mem, T * budget.decode_flops_per_token(cfg, ctx) / peak)

            want = step(B * (k + 1)) / step(B)
            js = node([{"fn": "speculationCost", "args": [{"$model": name}, {"batch": B, "k": k, "context": ctx, "dtypeBytes": dtb, "bw": bw, "peak": peak}]}])[0]
            assert close(js["c"], want, 1e-9), (name, B, k, js["c"], want)
            assert js["c"] >= 1.0 - 1e-12                                  # a longer forward never costs less than a shorter one


def test_break_even_alpha_is_where_the_expected_tokens_equal_the_cost():
    from qwenmoe.infer.speculative import break_even_alpha, expected_tokens_per_forward
    for k in (1, 2, 4, 8):
        for c in (1.2, 1.5, 2.0):
            if expected_tokens_per_forward(1.0, k) > c:
                a = break_even_alpha(c, k)
                assert 0 < a < 1 and abs(expected_tokens_per_forward(a, k) - c) < 1e-9
    assert break_even_alpha(1.0, 4) == 0.0                                  # a free forward pays at any acceptance
    assert break_even_alpha(1.5, 1) == pytest.approx(0.5)                   # 1 + alpha = 1.5
    assert break_even_alpha(2.5, 1) == 1.0                                  # one guess commits at most 2 tokens: never pays


# ---- every script the course loads must at least parse (a syntax error blanks every widget on every page) ---------------------------------

def test_every_course_script_parses():
    for js in sorted((ROOT / "site" / "inference" / "js").glob("*.js")):
        p = subprocess.run(["node", "--check", str(js)], capture_output=True, text=True)
        assert p.returncode == 0, f"{js.name}: {p.stderr}"


def test_the_course_ui_script_references_no_widget_the_lessons_do_not_use_and_vice_versa():
    import re
    ui = (ROOT / "site" / "inference" / "js" / "course-ui.js").read_text()
    built = set(re.findall(r"mounts\.(\w+) = ", ui))
    used = set()
    for page in (ROOT / "site" / "inference").glob("[0-9]*.html"):
        used |= set(re.findall(r'data-widget="(\w+)"', page.read_text()))
    assert used <= built, f"lesson pages ask for widgets with no builder: {used - built}"
    assert built <= used, f"widgets built but never placed on a lesson: {built - used}"


# ---- 061: quantization -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [8, 4])
def test_quantize_group_matches_quantize_weight(bits):
    from qwenmoe.infer.quant import dequantize_weight, quantize_weight

    rng = random.Random(bits)
    cases = [[0.9, -1.0, 0.3, 0.55]] + [[rng.gauss(0, 0.2) for _ in range(rng.choice([4, 8, 16]))] for _ in range(20)] + [[0.0, 0.0, 0.0]]
    got = node([{"fn": "quantizeGroup", "args": [v, bits]} for v in cases])
    for v, g in zip(cases, got):
        w = torch.tensor([v], dtype=torch.float32)
        codes, scale = quantize_weight(w, bits, None, torch.float32)
        back = dequantize_weight(codes, scale)
        # a weight within 1e-6 of a tie could round the other way under float32 vs float64; none of these cases is
        steps = [abs(x / g["scale"] - round(x / g["scale"])) for x in v]
        assert all(abs(s - 0.5) > 1e-4 for s in steps)
        assert g["codes"] == codes[0].tolist()
        assert close(g["scale"], float(scale[0, 0]), 1e-6)
        assert all(abs(a - float(b)) < 1e-6 for a, b in zip(g["back"], back[0]))
        assert all(e <= g["bound"] * (1 + 1e-9) + 1e-12 for e in g["errors"])


def test_bytes_per_weight_and_dequantize_traffic_match_python():
    from qwenmoe.infer.quant import bytes_per_weight

    cases = [(8, 64, 768, 2), (4, 64, 768, 2), (4, None, 768, 2), (8, None, 1536, 2), (None, None, 768, 4), (None, None, 768, 2), (4, 32, 1536, 2)]
    got = node([{"fn": "bytesPerWeight", "args": [b, g, i, s]} for b, g, i, s in cases])
    for (b, g, i, s), x in zip(cases, got):
        assert close(x, bytes_per_weight(b, g, i, s))
    assert node([{"fn": "dequantizeThenMatmulBytes", "args": [1.03125]}])[0] == 1.03125 + 8


def test_round_half_even_matches_torch_round():
    xs = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.4999, 4.5001, -0.0, 7.0]
    got = node([{"fn": "roundHalfEven", "args": [x]} for x in xs])
    assert got == torch.round(torch.tensor(xs)).tolist()


# ---- 062: MoE at inference ---------------------------------------------------------------------------------------------

def test_moe_step_bytes_matches_moe_stats(configs):
    from qwenmoe.infer import moe_stats

    name, cfg = "ours", configs["ours"]
    for dtb in (4, 2):
        for T in (1, 2, 3, 8, 33, 128):
            got = node([{"fn": "moeStepBytes", "args": [{"$model": name}, T, dtb]}])[0]
            want = moe_stats.bytes_vs_dense(moe_stats.expected_touched_uniform(cfg.n_routed_experts, cfg.top_k, T), cfg, dtb)
            assert close(got["touched"], moe_stats.expected_touched_uniform(cfg.n_routed_experts, cfg.top_k, T), 1e-12)
            assert close(got["moe"], want["moe_bytes"], 1e-9) and close(got["denseEqual"], want["dense_equal_active_bytes"], 1e-9)
            assert close(got["ratio"], want["ratio"], 1e-9)


def test_moe_step_bytes_of_a_dense_model_does_not_move_with_the_batch():
    a, b = node([{"fn": "moeStepBytes", "args": [{"$model": "qwen3"}, T, 4]} for T in (1, 64)])
    assert a["touched"] is None and a["moe"] == b["moe"] == a["denseEqual"] and a["ratio"] == 1.0


@pytest.mark.parametrize("N,k,G", [(8, 2, 2), (8, 2, 4), (8, 2, 8), (8, 1, 4), (8, 4, 2), (4, 2, 2), (6, 3, 3)])
def test_token_straggler_matches_ep_model(N, k, G):
    import itertools

    from qwenmoe.infer import ep_model

    kw = dict(n_devices=G, top_k=k, d_model=64, dtype_bytes=4, link_bandwidth=1e9, flops_per_pair=1.0, bytes_per_expert=1e6, mem_bandwidth=1e9, peak_flops=1e18)
    slow = []
    for sub in itertools.combinations(range(N), k):
        loads = [0] * N
        for e in sub:
            loads[e] += 1
        slow.append(ep_model.estimate_layer(loads, **kw).straggler_slowdown)
    want = sum(slow) / len(slow)
    assert close(node([{"fn": "tokenStraggler", "args": [N, k, G]}])[0], want, 1e-9)


# ---- 063: the serving surface -----------------------------------------------------------------------------------------

def test_histogram_grids_are_the_python_constants():
    from qwenmoe.infer import metrics

    got = node([{"fn": "histogramGrid", "args": [k]} for k in ("ttft", "tpot", "e2e")])
    assert got == [list(metrics.TTFT_BUCKETS), list(metrics.TPOT_BUCKETS), list(metrics.E2E_BUCKETS)]


def test_histogram_counts_and_quantiles_match_the_registry_and_the_python_reader():
    from qwenmoe.infer.metrics import Registry, histogram_series, parse_text, quantile_from_buckets

    rng = random.Random(5)
    for grid_name, edges in (("ttft", None), ("tpot", None), ("e2e", None)):
        edges = node([{"fn": "histogramGrid", "args": [grid_name]}])[0]
        for n in (1, 2, 7, 40):
            values = [round(rng.lognormvariate(-2.0, 1.6), 4) for _ in range(n)] + ([edges[2], edges[-1]] if n > 2 else [])
            reg = Registry()
            h = reg.histogram("h", "h", edges)
            for v in values:
                h.observe(v)
            (series,) = histogram_series(parse_text(reg.render()), "h").values()
            want_counts = [int(c) for _, c in series["buckets"]]
            qs = (0.0, 0.5, 0.9, 0.95, 0.99, 1.0)
            got = node([{"fn": "histogramCounts", "args": [values, edges]}] + [{"fn": "histogramQuantile", "args": [want_counts, edges, q]} for q in qs])
            assert got[0] == want_counts, (grid_name, n)
            for q, g in zip(qs, got[1:]):
                want = quantile_from_buckets(series["buckets"], q)
                assert (g is None and math.isnan(want)) or close(g, want, 1e-12), (grid_name, n, q, g, want)


def test_histogram_quantile_of_nothing_is_nan_and_saturates_at_the_last_edge():
    got = node([{"fn": "histogramQuantile", "args": [[0, 0, 0], [1, 2], 0.5]}, {"fn": "histogramQuantile", "args": [[0, 0, 3], [1, 2], 0.5]}])
    assert got[0] is None and got[1] == 2                        # JSON has no NaN; an all-in-+Inf histogram can only say "at least the last edge"


def test_widest_ratio_is_the_python_arithmetic():
    from qwenmoe.infer import metrics

    for name, grid in (("ttft", metrics.TTFT_BUCKETS), ("tpot", metrics.TPOT_BUCKETS), ("e2e", metrics.E2E_BUCKETS)):
        edges = node([{"fn": "histogramGrid", "args": [name]}])[0]
        assert close(node([{"fn": "widestRatio", "args": [edges]}])[0], max(b / a for a, b in zip(grid, grid[1:])), 1e-12)


@pytest.mark.parametrize("n_a,j,d", [(10, 2, 1.0), (10, 1, 0.5), (6, 5, 2.0), (3, 1, 0.25)])
def test_queued_ttft_matches_the_engine_timeline(n_a, j, d):
    """A holds the only slot for n_a iterations; B arrives after j of them. The engine (stub runner, a clock that advances d inside every
    forward) stamps B's first token (n_a + 1 - j) iterations after B arrived."""
    from tests.test_engine import StubRunner, cfg

    clock = FakeClock()
    runner = StubRunner()
    for name in ("prefill", "decode"):
        inner = getattr(runner, name)
        setattr(runner, name, lambda reqs, _i=inner: (clock.advance(d), _i(reqs))[1])
    eng = Engine(runner, BlockPool(16, 4), cfg(seqs=1, headroom=0, tokens=16, blocks=16), 16, clock)
    eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=n_a))
    for _ in range(j):
        eng.step()
    b = eng.add_request([0, 1, 2, 3], SamplingParams(max_new_tokens=2), arrival_time=clock.now())
    while eng.has_unfinished:
        eng.step()
    assert close(b.token_times[0] - b.arrival_time, node([{"fn": "queuedTtft", "args": [n_a, j, d]}])[0], 1e-12)


# ---- 064: capacity planning ------------------------------------------------------------------------------------------

CURVE_ROWS = [(1, 0.2, 0.04, 2.0), (2, 0.3, 0.05, 2.2), (4, 0.9, 0.06, 2.8), (6, 4.0, 0.09, 9.0), (8, 20.0, 0.20, 30.0)]


@pytest.mark.parametrize("slo_ttft,slo_tpot", [(1.0, 0.08), (100.0, 1.0), (0.1, 0.08), (0.9, 0.06), (1.0, 0.055), (0.25, 1.0)])
def test_capacity_sustainable_matches_the_python(slo_ttft, slo_tpot):
    from qwenmoe.infer.bench import SLO
    from qwenmoe.infer.capacity import Curve, RequestMix, sustainable_rate

    rows = [dict(offered_rps=r, ttft_p99_s=a, tpot_p99_s=b, e2e_mean_s=c, n=200) for r, a, b, c in CURVE_ROWS]
    py = sustainable_rate(Curve.from_rows(rows, RequestMix(64, 48), "x"), SLO(slo_ttft, slo_tpot))
    pts = [{"rps": r, "ttft": a, "tpot": b, "rejected": 0} for r, a, b, _ in CURVE_ROWS]
    js = node([{"fn": "capacitySustainable", "args": [pts, {"ttft": slo_ttft, "tpot": slo_tpot}]}])[0]
    assert js["status"] == py.status and js["rate"] == py.rate_rps and js["upper"] == py.upper_bound_rps


def test_capacity_sustainable_treats_a_shedding_point_as_outside_like_the_python():
    from qwenmoe.infer.bench import SLO
    from qwenmoe.infer.capacity import Curve, RequestMix, sustainable_rate

    rows = [dict(offered_rps=1, ttft_p99_s=.2, tpot_p99_s=.04, e2e_mean_s=2.0, n=200),
            dict(offered_rps=2, ttft_p99_s=.2, tpot_p99_s=.04, e2e_mean_s=2.0, n=200, rejected_fraction=0.05)]
    py = sustainable_rate(Curve.from_rows(rows, RequestMix(64, 48), "x"), SLO(1.0, 0.08))
    js = node([{"fn": "capacitySustainable", "args": [[{"rps": 1, "ttft": .2, "tpot": .04, "rejected": 0}, {"rps": 2, "ttft": .2, "tpot": .04, "rejected": 0.05}],
                                                       {"ttft": 1.0, "tpot": 0.08}]}])[0]
    assert (js["rate"], js["upper"]) == (py.rate_rps, py.upper_bound_rps) == (1, 2)


@pytest.mark.parametrize("target,cap,spare", [(30, 0.7, 1), (2.8, 0.7, 0), (2.81, 0.7, 0), (100, 1.0, 2), (7.7, 0.5, 3)])
def test_capacity_replicas_match_the_python_plan(target, cap, spare):
    from qwenmoe.infer.bench import SLO
    from qwenmoe.infer.capacity import Curve, RequestMix, plan

    rows = [dict(offered_rps=r, ttft_p99_s=a, tpot_p99_s=b, e2e_mean_s=c, n=200) for r, a, b, c in CURVE_ROWS]
    py = plan(Curve.from_rows(rows, RequestMix(64, 48), "x"), SLO(1.0, 0.08), RequestMix(64, 48), target_rps=target, utilization_cap=cap, spare_replicas=spare)
    js = node([{"fn": "capacityReplicas", "args": [target, 4, cap, spare]}])[0]
    assert js["total"] == py.replicas and close(js["perReplica"], py.per_replica_rps, 1e-12)


def test_users_to_rps_matches_the_python():
    from qwenmoe.infer.capacity import users_to_rps

    assert close(node([{"fn": "usersToRps", "args": [3000, 20, 2.8]}])[0], users_to_rps(3000, 20.0, 2.8), 1e-12)
