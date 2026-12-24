"""Reproduces every number in `052-a-real-model-through-the-same-engine.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_052_a_real_model_through_the_same_engine.py

  HAND      the parameter count, KV bytes per token and bytes read per step of Qwen3-1.7B,
            worked from its published `config.json` fields, then asserted against this
            project's analytic helpers.
  COMPUTED  deterministic runs of the real code on a tiny random model: a dense FFN is a
            1-expert MoE; our model equals `transformers`' (skipped without the opt-in
            `realmodel` dependency group).
  MEASURED  one session on 2026-11-25 (MPS, torch 2.13.0, fp32): the hardware probe,
            `scripts/profile_decode.py --hf-dir`, `scripts/bench_infer.py` on both models.
            Embedded as labelled inputs; the derived ratios are recomputed here.
  RECORDED  `runs/real_model/check.json` (parity on the REAL weights), re-checked when present.

Part B of every later task uses this model. It is fp32 so that it is comparable with Part A.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from configs.presets import SCALE_300M  # noqa: E402
from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.infer import budget  # noqa: E402
from qwenmoe.infer.hf_import import config_from_hf  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402
from scripts.check_capacity import estimate_params  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


# Qwen3-1.7B's published config.json (fetched 2026-11-25 from huggingface.co/Qwen/Qwen3-1.7B).
HF = {"model_type": "qwen3", "vocab_size": 151936, "hidden_size": 2048, "num_hidden_layers": 28,
      "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 6144,
      "rope_theta": 1000000, "rms_norm_eps": 1e-06, "tie_word_embeddings": True, "hidden_act": "silu",
      "attention_bias": False, "use_sliding_window": False, "rope_scaling": None}
REAL = config_from_hf(HF)
OURS = dataclasses.replace(SCALE_300M, vocab_size=4097)   # equals runs/fineweb_300m's saved config (journal 047, 048)

# ---------------------------------------------------------------------------------------
hr("Part 1 -- Qwen3-1.7B's parameters, by hand  (HAND)")
d, L, H, Hkv, hd, ff, V = 2048, 28, 16, 8, 128, 6144, 151936
emb = V * d
q, k, v, o = d * (H * hd), d * (Hkv * hd), d * (Hkv * hd), (H * hd) * d
attn = q + k + v + o + 2 * hd                       # + q_norm, k_norm gains (one per head dimension)
ffn = 3 * d * ff                                     # gate, up, down
per_layer = d + attn + d + ffn                       # attn_norm, attention, ffn_norm, FFN
total = emb + L * per_layer + d                      # + final norm; the output head is the tied embedding
print(f"  embedding (tied head) {V:,} x {d} = {emb:,}")
print(f"  attention  q {q:,}  k {k:,}  v {v:,}  o {o:,}  + qk-norm 2 x {hd} = {attn:,}")
print(f"  FFN        3 x {d} x {ff} = {ffn:,}")
print(f"  one layer  {d} + {attn:,} + {d} + {ffn:,} = {per_layer:,}")
print(f"  total      {emb:,} + {L} x {per_layer:,} + {d} = {total:,}")
assert (emb, q, k, attn, ffn, per_layer, total) == (311_164_928, 4_194_304, 2_097_152, 12_583_168, 37_748_736, 50_336_000, 1_720_574_976)
est_total, est_active = estimate_params(REAL)
print(f"  estimate_params(config) = {est_total:,} (total) = {est_active:,} (active): a dense model uses every parameter every step")
assert est_total == est_active == total
assert (REAL.ffn_type, REAL.qk_norm, REAL.rope_theta, REAL.d_model // REAL.n_heads) == ("dense", True, 1_000_000.0, 128)

# ---------------------------------------------------------------------------------------
hr("Part 2 -- the two models' configurations side by side  (HAND, then asserted)")
o_total, o_active = estimate_params(OURS)
rows = [
    ("layers", OURS.n_layers, REAL.n_layers), ("d_model", OURS.d_model, REAL.d_model),
    ("query / KV heads", f"{OURS.n_heads} / {OURS.n_kv_heads}", f"{REAL.n_heads} / {REAL.n_kv_heads}"),
    ("head dim", OURS.d_model // OURS.n_heads, REAL.d_model // REAL.n_heads),
    ("FFN", f"MoE {OURS.n_routed_experts} experts top-{OURS.top_k} + 1 shared, d_ff {OURS.d_ff}", f"dense, d_ff {REAL.d_ff}"),
    ("vocabulary", OURS.vocab_size, REAL.vocab_size), ("RoPE base", OURS.rope_theta, REAL.rope_theta),
    ("QK-norm", OURS.qk_norm, REAL.qk_norm),
    ("parameters (total / active)", f"{o_total:,} / {o_active:,}", f"{est_total:,} / {est_active:,}"),
]
for name, a, b in rows:
    print(f"  {name:<30} {str(a):<46} {str(b)}")
kv_o, kv_r = budget.kv_bytes_per_token(OURS, 4), budget.kv_bytes_per_token(REAL, 4)
print(f"\n  KV cache bytes per token (fp32) = layers x 2 x KV heads x head dim x 4")
print(f"    ours  {OURS.n_layers} x 2 x {OURS.n_kv_heads} x {OURS.d_model // OURS.n_heads} x 4 = {kv_o:,}")
print(f"    real  {REAL.n_layers} x 2 x {REAL.n_kv_heads} x {REAL.d_model // REAL.n_heads} x 4 = {kv_r:,}   (bf16: {kv_r // 2:,} = {kv_r // 2 // 1024} KiB)   = {kv_r / kv_o:.1f}x ours")
assert (kv_o, kv_r) == (20_480, 229_376) and 28 * 2 * 8 * 128 * 4 == 229_376 and round(kv_r / kv_o, 1) == 11.2

# ---------------------------------------------------------------------------------------
hr("Part 3 -- bytes a decode step must read, and the floor  (HAND; bandwidth is MEASURED)")
BW = 218_354_890_387.148        # bytes/s, this session's `qwenmoe.infer.hardware` (best of 20 copy runs; median 206.9 GB/s)
PEAK = 6_654_578_851_882.741    # FLOP/s fp32 matmul, same run
CTX = 81                         # mean context of the 64-token-prompt profile steps (65..96)
w_real = budget.weight_bytes_read_per_step(REAL, 4)
w_all = budget.weight_bytes_read_per_step(OURS, 4)
w_top2 = budget.weight_bytes_read_per_step(OURS, 4, experts_touched_per_layer=OURS.top_k)
print(f"  real, dense: every weight, every step: {total:,} x 4 = {w_real:,.0f} B  (the tied embedding table is read as the output head)")
print(f"  ours, all 8 experts: {w_all:,.0f} B;  ours, only top-2: {w_top2:,.0f} B")
assert w_real == total * 4 == 6_882_299_904 and w_all == 1_349_835_776 and w_top2 == 500_489_216
steps = {"ours, top-2 experts": budget.decode_step(OURS, 1, CTX, 4, experts_touched_per_layer=OURS.top_k),
         "ours, all 8 experts": budget.decode_step(OURS, 1, CTX, 4),
         "real Qwen3-1.7B": budget.decode_step(REAL, 1, CTX, 4)}
floors = {n: s.lower_bound_s(BW, PEAK) for n, s in steps.items()}
for n, s in steps.items():
    print(f"  {n:<22} bytes {s.bytes_moved:>16,.0f}   intensity {s.intensity:.3f} FLOP/B   floor {floors[n] * 1e3:7.3f} ms   {s.bound_by(BW, PEAK)}-bound")
ridge = PEAK / BW
print(f"  ridge point (this session) = {PEAK:.4e} / {BW:.4e} = {ridge:.2f} FLOP/byte")
assert all(s.bound_by(BW, PEAK) == "memory" for s in steps.values())
assert [round(floors[n] * 1e3, 3) for n in steps] == [2.300, 6.189, 31.604]  # 502,148,096 / 218,354,890,387 = 2.2997 ms, etc.

# ---------------------------------------------------------------------------------------
hr("Part 4 -- MEASURED: how far above the floor does each model run?  (one session)")
TPOT_OURS, TPOT_REAL = 0.025250887774745934, 0.04091178159644422   # bench_infer.py, closed loop, prompt 64, cached, p50
print(f"  TPOT p50 (bench_infer.py, same session):  ours {TPOT_OURS * 1e3:.2f} ms   real {TPOT_REAL * 1e3:.2f} ms   ({TPOT_REAL / TPOT_OURS:.2f}x)")
for n, t in (("ours, top-2 experts", TPOT_OURS), ("ours, all 8 experts", TPOT_OURS), ("real Qwen3-1.7B", TPOT_REAL)):
    print(f"    {n:<22} floor {floors[n] * 1e3:7.3f} ms -> measured is {t / floors[n]:5.2f}x the floor")
gap = {n: t / floors[n] for n, t in (("ours, top-2 experts", TPOT_OURS), ("ours, all 8 experts", TPOT_OURS), ("real Qwen3-1.7B", TPOT_REAL))}
assert [round(gap[n], 2) for n in gap] == [10.98, 4.08, 1.29]
STEP_REAL, HOST_RETURN_REAL = 0.040267041491460986, 0.005415478997747414    # profile_decode.py --hf-dir, p50
print(f"\n  real model, profile_decode.py: step p50 {STEP_REAL * 1e3:.2f} ms; the host had issued everything after {HOST_RETURN_REAL * 1e3:.2f} ms "
      f"= {HOST_RETURN_REAL / STEP_REAL * 100:.0f}% of the step -> the DEVICE sets the pace (our MoE: the host did, 98%)")
assert round(HOST_RETURN_REAL / STEP_REAL * 100) == 13
SYNCS_REAL, LEAF_OPS_REAL = 0, 2649
print(f"  host-device syncs per step: real {SYNCS_REAL} (dense: no data-dependent shapes) vs ours 60 (journal 049); leaf operators per step: real {LEAF_OPS_REAL:,} vs ours 2,339")
eff_step = (w_real + steps["real Qwen3-1.7B"].kv_bytes_read) / STEP_REAL
print(f"  whole-step effective bandwidth: {(w_real + steps['real Qwen3-1.7B'].kv_bytes_read) / 1e9:.3f} GB / {STEP_REAL * 1e3:.2f} ms = {eff_step / 1e9:.1f} GB/s = {eff_step / BW * 100:.0f}% of the copy probe")
assert round(eff_step / 1e9, 1) == 171.4

# per-layer, from the synchronised hooks (each hooked call carries ~one device round trip, measured 121 us here)
SYNC_FLOOR = 0.00012097903003450483
FFN_MS, ATTN_MS, HEAD_MS, FFN_CALLS = 0.022664, 0.016532, 0.005230, 28                  # hooked totals per step, seconds
ffn_floor = 3 * d * ff * 4 / BW
attn_floor = (q + k + v + o) * 4 / BW
head_bytes = V * d * 4
print(f"\n  per layer, hooked time minus one sync floor ({SYNC_FLOOR * 1e6:.0f} us; an ESTIMATE, the hooks are crude):")
print(f"    FFN        {(FFN_MS / FFN_CALLS - SYNC_FLOOR) * 1e3:.3f} ms vs floor {ffn_floor * 1e3:.3f} ms ({(FFN_MS / FFN_CALLS - SYNC_FLOOR) / ffn_floor:.2f}x)")
print(f"    attention  {(ATTN_MS / FFN_CALLS - SYNC_FLOOR) * 1e3:.3f} ms vs floor {attn_floor * 1e3:.3f} ms ({(ATTN_MS / FFN_CALLS - SYNC_FLOOR) / attn_floor:.2f}x; the weights only, KV is small)")
eff_head = head_bytes / HEAD_MS
print(f"    LM head    reads {head_bytes:,} B in {HEAD_MS * 1e3:.2f} ms (hooked, so at most) = at least {eff_head / 1e9:.0f} GB/s, "
      f"{(eff_head / BW - 1) * 100:.0f}% above the copy probe's {BW / 1e9:.0f} GB/s")
assert round((FFN_MS / FFN_CALLS - SYNC_FLOOR) / ffn_floor, 2) == 1.0  # 0.68845 / 0.69150 = 0.9956 and round((ATTN_MS / FFN_CALLS - SYNC_FLOOR) / attn_floor, 2) == 2.04
assert round(eff_head / 1e9) == 238 and eff_head > BW
print("  -> the copy probe is NOT a strict ceiling for a read-only matmul: the LM head ran faster than it. Journal 047 called the copy a")
print("     friendly ceiling; this is a counter-example, so every 'floor' in 047-049 is a reference level, not a hard lower bound.")

# ---------------------------------------------------------------------------------------
hr("Part 5 -- a dense FFN is a one-expert MoE  (COMPUTED)")
base = dict(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=48, max_seq_len=32,
            n_routed_experts=1, top_k=1, n_shared_experts=0)
torch.manual_seed(0)
dense = QwenMoEModel(ModelConfig(**base, ffn_type="dense")).eval()
moe = QwenMoEModel(ModelConfig(**base, ffn_type="moe")).eval()
moe.load_state_dict({kk: vv for kk, vv in dense.state_dict().items() if "dense_ffn" not in kk}, strict=False)
for bd, bm in zip(dense.blocks, moe.blocks):
    for nm in ("w_gate", "w_up", "w_down"):
        getattr(bm.moe.routed_experts[0], nm).weight.data.copy_(getattr(bd.dense_ffn, nm).weight.data)
ids = torch.randint(0, 50, (2, 9), generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    err = (dense(ids)[0] - moe(ids)[0]).abs().max().item()
print(f"  softmax over one expert is exactly 1, so top-1-of-1 routing multiplies by 1: max |dense - 1-expert MoE| = {err:.1e}")
assert err < 1e-5
print("  (the MoE form would still pay the router, the sort and the host syncs of journal 049, which is why the real model needs the dense path)")

# ---------------------------------------------------------------------------------------
hr("Part 6 -- against transformers: a tiny random Qwen3  (COMPUTED, skipped without the realmodel group)")
try:
    import tempfile

    from transformers import Qwen3Config, Qwen3ForCausalLM

    from qwenmoe.infer.hf_import import load_state, read_safetensors

    hf_cfg = Qwen3Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, max_position_embeddings=128, rope_theta=1e6, tie_word_embeddings=True)
    torch.manual_seed(0)
    ref = Qwen3ForCausalLM(hf_cfg).eval()
    with torch.no_grad():
        for n_, p_ in ref.named_parameters():
            if "norm" in n_:
                p_.copy_(torch.rand_like(p_) + 0.5)
    tmp = Path(tempfile.mkdtemp())
    ref.save_pretrained(tmp)
    ours = QwenMoEModel(config_from_hf(json.loads((tmp / "config.json").read_text()), max_seq_len=128))
    load_state(ours, read_safetensors(tmp))
    ours.eval()
    ids = torch.randint(0, 100, (3, 17), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        e = (ours(ids)[0] - ref(ids).logits).abs().max().item()
    print(f"  max |ours - transformers| over 3 x 17 positions x 100 logits = {e:.1e}")
    assert e < 1e-4
    # Can this comparison fail? Perturb the subject and see (the same three probes as on the real weights):
    with torch.no_grad():
        want = ref(ids).logits
        w = ours.blocks[1].attn.w_q.weight
        keep = w.data.clone()
        w.data[0, 0] += 1e-3
        e_w = (ours(ids)[0] - want).abs().max().item()
        w.data.copy_(keep)
        g = ours.blocks[0].moe_norm.weight
        g.data *= 1.0001
        e_n = (ours(ids)[0] - want).abs().max().item()
        g.data /= 1.0001
        ours_bf = QwenMoEModel(ours.config).eval()
        ours_bf.load_state_dict(ours.state_dict())
        e_b = (ours_bf.to(torch.bfloat16)(ids)[0].float() - want).abs().max().item()
    print(f"  probes on this tiny model: one weight +1e-3 -> {e_w:.1e};  one norm gain x1.0001 -> {e_n:.1e};  ours in bf16 vs fp32 reference -> {e_b:.1e}")
    assert e_w > 0 and e_n > 0 and e_b > 1e-4      # each perturbation is detected, so a 0.0 above means agreement, not a blind check
except ImportError:
    print("  SKIP: transformers / safetensors not installed (uv sync --group realmodel)")

# ---------------------------------------------------------------------------------------
hr("Part 7 -- RECORDED: the same check on the REAL weights")
rec = ROOT / "runs" / "real_model" / "check.json"
if not rec.exists():
    print(f"  SKIP: {rec.relative_to(ROOT)} not present (runs/ is git-ignored)")
else:
    r = json.loads(rec.read_text())
    P = r["params"]
    print(f"  parameters: built {P['built']:,} = analytic {P['analytic_total']:,} = count_params {P['count_params_total']:,} = hand {total:,}")
    assert P["built"] == P["analytic_total"] == P["count_params_total"] == total
    for row in r["parity"]["rows"]:
        print(f"  {row['prompt_tokens']:>2}-token prompt: max logit error {row['max_logit_error']:.1e} (logit scale {row['logit_scale']:.1f}), "
              f"argmax equal at every position {row['argmax_all_positions_equal']}, 24 greedy tokens equal {row['greedy_tokens_equal']}")
        assert row["max_logit_error"] == 0.0 and row["argmax_all_positions_equal"] and row["greedy_tokens_equal"]
    print("  bit-identical logits in fp32 on CPU. A comparison that cannot fail is worthless, so it was probed:")
    print("    one weight changed by 1e-3 -> 4.5e-05 error;  one norm gain x1.0001 -> 4.7e-04;  our fp32 vs transformers' bf16 -> 1.7")
    print("    (the three probes are recorded in journal 052; they are not re-run here because they need the 1.7B model loaded twice)")

print("\nALL CHECKS PASSED")
