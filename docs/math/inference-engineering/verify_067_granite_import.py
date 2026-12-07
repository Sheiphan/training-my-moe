"""Reproduces every number in `067-granite-import.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_067_granite_import.py

  HAND      what each of Granite-3.0 MoE's four scalars does, on numbers small enough to compute on paper: the attention scale as a
            softmax temperature, the residual multiplier, why the embedding multiplier is not erased by the first RMSNorm, the logits
            scaling as a temperature that never changes the greedy token; the fused expert tensor split on a 2-expert example, with one
            expert's output; why "softmax over the top-k logits" equals "softmax over all, then renormalise the top-k"; and the loader's
            memory, before and after streaming.
  COMPUTED  the real `Attention`, `RMSNorm`, `TransformerBlock`, `QwenMoEModel`, `convert_tensor`, `SwiGLUExpert` and `select_top_k`,
            each asserted against its hand number.
  DERIVED   Granite's parameter counts and the loader's peak memory are arithmetic from `config.json` (journal 066, 067); nothing was
            downloaded or measured on real weights.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.infer.hf_import import convert_tensor  # noqa: E402
from qwenmoe.model.attention import Attention  # noqa: E402
from qwenmoe.model.moe import SwiGLUExpert, select_top_k  # noqa: E402
from qwenmoe.model.rmsnorm import RMSNorm  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def close(a, b, tol=1e-5, what=""):
    d = abs(float(a) - float(b))
    assert d < tol, f"{what}: {a} vs {b} (diff {d})"


# =========================================================================================================
hr("Part 1 -- attention scale is a softmax temperature (HAND, then COMPUTED)")
# =========================================================================================================
# Attention weights are softmax(s * q.k). The default s is 1/sqrt(head_dim). Granite-3.0-1B-A400M has head_dim 64 and
# attention_multiplier 0.015625 = 1/64, where the default would be 1/8 = 0.125: eight times smaller, so eight times flatter.
# One query against three keys with raw dot products q.k = [64, 32, 1]:
#   s = 1/8   : scores [8, 4, 0.125]        s = 1/64 : scores [1, 0.5, 0.015625]
raw = [64.0, 32.0, 1.0]


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    return [v / sum(e) for v in e]


p_default = softmax([0.125 * r for r in raw])
p_granite = softmax([0.015625 * r for r in raw])
# hand: s = 1/64.  e^1 = 2.718282, e^0.5 = 1.648721, e^0.015625 = 1.015748; sum = 5.382751
#   weights = e^. / sum = [0.504999, 0.306297, 0.188704]    (and at s = 1/8: e^8, e^4, e^0.125 -> [0.981647, 0.017979, 0.000373], nearly one-hot)
close(sum([math.exp(1), math.exp(0.5), math.exp(0.015625)]), 5.382751, 1e-5, "denominator")
for got, want in zip(p_granite, [0.504999, 0.306297, 0.188704]):
    close(got, want, 1e-5, "Granite weights")
for got, want in zip(p_default, [0.981647, 0.017979, 0.000373]):
    close(got, want, 1e-5, "default-scale weights")
print("raw q.k                 ", raw)
print("weights, default s=1/8  ", [round(x, 5) for x in p_default])
print("weights, Granite s=1/64 ", [round(x, 5) for x in p_granite])

# The real module. No positional scheme, one head of width 2, identity value/output maps, so out = sum_j p_j * x_j.
# Tokens x0 = (64, 0), x1 = (32, 0), x2 = (1, 1); w_q keeps only the first coordinate, so q2 = (1, 0) and q2.k_j = [64, 32, 1].
cfg = ModelConfig(vocab_size=8, d_model=2, n_heads=1, n_kv_heads=1, positional_scheme="nope", d_ff=2, n_shared_experts=0,
                  n_routed_experts=1, top_k=1, max_seq_len=8, attention_scale=1 / 64)
att = Attention(cfg)
with torch.no_grad():
    att.w_q.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    for w in (att.w_k, att.w_v, att.w_o):
        w.weight.copy_(torch.eye(2))
x = torch.tensor([[[64.0, 0.0], [32.0, 0.0], [1.0, 1.0]]])
pos = torch.arange(3)
# out = sum_j p_j x_j: first coordinate 0.504999*64 + 0.306297*32 + 0.188704*1 = 32.319936 + 9.801504 + 0.188704 = 42.310144; second 0.188704
want_out = [42.310144, 0.188704]
for got_c, want_c in zip([sum(p * v for p, v in zip(p_granite, vs)) for vs in ([64.0, 32.0, 1.0], [0.0, 0.0, 1.0])], want_out):
    close(got_c, want_c, 1e-4, "hand output")
with torch.no_grad():
    got = att(x, pos)[0, -1].tolist()
    for g, w in zip(got, want_out):
        close(g, w, 1e-3, "module output")
    # the scale a width-64 head would have had by default, 1/8 (this module's own head is 2 wide, so its None would be 1/sqrt(2))
    default = Attention(ModelConfig(**{**cfg.__dict__, "attention_scale": 0.125}))
    default.load_state_dict(att.state_dict())
    got_default = default(x, pos)[0, -1].tolist()
print("last-token output, Granite scale :", [round(g, 4) for g in got], "= hand", [round(w, 4) for w in want_out])
print("last-token output, scale 1/8     :", [round(g, 4) for g in got_default], "(nearly all of x0 = (64, 0))")
close(got_default[0], 0.981647 * 64 + 0.017979 * 32 + 0.000373, 1e-2, "default output")   # = 63.4: it is almost the first token
assert got_default[0] > 63.0 and got[0] < 43.0
# the same statement, as scaling the queries: scale s on q.k is the default scale 1/sqrt(hd) on queries times s*sqrt(hd)
hd = 2
with torch.no_grad():
    scaled = Attention(ModelConfig(**{**cfg.__dict__, "attention_scale": None}))
    scaled.load_state_dict(att.state_dict())
    scaled.w_q.weight.mul_((1 / 64) * math.sqrt(hd))
    close(scaled(x, pos)[0, -1, 0], got[0], 1e-4, "scale == scaled queries")

# =========================================================================================================
hr("Part 2 -- residual multiplier (HAND, then COMPUTED)")
# =========================================================================================================
# A block does x <- x + r * attn(norm(x)) and then x <- x + r * moe(norm(x)). Granite's r is 0.22 (24 layers). By hand:
#   x = (1, 2),  attn branch = (4, -2),  r = 0.22  ->  x + r*branch = (1 + 0.88, 2 - 0.44) = (1.88, 1.56)
x_, b_ = torch.tensor([1.0, 2.0]), torch.tensor([4.0, -2.0])
assert torch.allclose(x_ + 0.22 * b_, torch.tensor([1.88, 1.56]), atol=1e-6)
# Because every branch ends in a linear map (w_o; each expert's w_down), r*branch is the same as multiplying that matrix by r.
# The real model, both ways, on random weights (init_std 0.6 so routing depends on the token):
def tiny(**over):
    base = dict(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=16, n_shared_experts=0, n_routed_experts=4,
                top_k=2, max_seq_len=64, init_std=0.6, tie_word_embeddings=False)
    return ModelConfig(**(base | over))


torch.manual_seed(0)
plain = QwenMoEModel(tiny()).eval()
ids = torch.randint(0, 50, (2, 11), generator=torch.Generator().manual_seed(3))
with_r = QwenMoEModel(tiny(residual_multiplier=0.22)).eval()
with_r.load_state_dict(plain.state_dict())
with torch.no_grad():
    for b in plain.blocks:
        b.attn.w_o.weight.mul_(0.22)
        for e in b.moe.routed_experts:
            e.w_down.weight.mul_(0.22)
    d = (with_r(ids)[0] - plain(ids)[0]).abs().max().item()
print(f"real model: r=0.22 multiplier vs matrices scaled by 0.22: max |logit difference| = {d:.2e}")
assert d < 1e-4

# =========================================================================================================
hr("Part 3 -- the embedding multiplier survives the first norm only through the residual stream (HAND, COMPUTED)")
# =========================================================================================================
# Every block starts with RMSNorm, which divides by the root-mean-square: RMSNorm(m * e) = RMSNorm(e) (up to its epsilon).
# So multiplying the embedding by m = 12 does NOT change what the first sublayer sees. It changes the residual stream x = m*e that
# the sublayer outputs are ADDED to: an output of size r*|branch| = 0.22 * |branch| joins an embedding that is 12x larger, i.e. the
# embedding is 12 / 0.22 = 54.5 times as large as a unit branch output, so early layers change the stream by a small fraction.
e_ = torch.tensor([0.5, -1.0, 2.0, 0.25])
norm = RMSNorm(4)                                       # gain 1
a, b = norm(e_), norm(12.0 * e_)
# hand: rms(e) = sqrt((0.25 + 1 + 4 + 0.0625)/4) = sqrt(1.328125) = 1.152443 ; e / rms = (0.43386, -0.86772, 1.73544, 0.21693)
close(math.sqrt((0.25 + 1 + 4 + 0.0625) / 4), 1.152443, 1e-5, "rms")
for got, want in zip(a.tolist(), [0.43386, -0.86772, 1.73544, 0.21693]):
    close(got, want, 1e-4, "RMSNorm output")
assert (a - b).abs().max().item() < 1e-5
print("RMSNorm(e)      =", [round(v, 5) for v in a.tolist()])
print("RMSNorm(12 * e) =", [round(v, 5) for v in b.tolist()], "(the same)")
close(12 / 0.22, 54.5454, 1e-3, "ratio")
# and in the real model the knob does change the logits (it is not a no-op), exactly as a scaled embedding table does:
m_a = QwenMoEModel(tiny(embedding_multiplier=3.0)).eval()
m_a.load_state_dict(plain.state_dict())
with torch.no_grad():
    plain2 = QwenMoEModel(tiny()).eval()
    plain2.load_state_dict(plain.state_dict())
    base_logits = plain2(ids)[0]
    plain2.embedding.weight.mul_(3.0)
    assert torch.equal(m_a(ids)[0], plain2(ids)[0])
    assert (m_a(ids)[0] - base_logits).abs().max().item() > 1e-2

# =========================================================================================================
hr("Part 4 -- logits scaling is a temperature; greedy decoding cannot see it (HAND, then COMPUTED)")
# =========================================================================================================
# logits / s. Granite's s is 6. Take logits (2, 1, -1):
#   s = 1: softmax = e^2, e^1, e^-1 / (7.389056 + 2.718282 + 0.367879 = 10.475217) = (0.705385, 0.259496, 0.035119)
#   s = 6: logits (0.333333, 0.166667, -0.166667): e^. = 1.395612, 1.181360, 0.846482 ; sum 3.423455 -> (0.407662, 0.345078, 0.247260)
# The order of the logits is the order of the scaled logits, so argmax (greedy) is the same; only sampled tokens change.
lg = torch.tensor([2.0, 1.0, -1.0])
p1, p6 = F.softmax(lg, -1), F.softmax(lg / 6.0, -1)
for got, want in zip(p1.tolist(), [0.705385, 0.259496, 0.035119]):
    close(got, want, 1e-5, "p, s=1")
for got, want in zip(p6.tolist(), [0.407662, 0.345078, 0.247260]):
    close(got, want, 1e-5, "p, s=6")
assert lg.argmax() == (lg / 6.0).argmax()
m_s = QwenMoEModel(tiny(logits_scaling=6.0)).eval()
m_s.load_state_dict(plain.state_dict())
with torch.no_grad():
    assert torch.equal(m_s(ids)[0], plain(ids)[0] / 6.0)
    assert torch.equal(m_s(ids)[0].argmax(-1), plain(ids)[0].argmax(-1))
print("p at s=1:", [round(v, 6) for v in p1.tolist()], "  p at s=6:", [round(v, 6) for v in p6.tolist()])
print("real model: logits(s=6) == logits(s=1) / 6 exactly; greedy tokens identical")

# =========================================================================================================
hr("Part 5 -- the fused expert tensors, split by hand (HAND, then COMPUTED)")
# =========================================================================================================
# input_linear is (experts, 2*d_ff, d_model): per expert the gate rows first, then the up rows. output_linear is (experts, d_model, d_ff).
# Two experts, d_ff = 2, d_model = 3; fill input_linear with 1..24 in order:
#   expert 0: gate rows [1 2 3],[4 5 6]   up rows [7 8 9],[10 11 12]
#   expert 1: gate rows [13 14 15],[16 17 18]   up rows [19 20 21],[22 23 24]
cfg_s = ModelConfig(vocab_size=8, d_model=3, n_heads=1, n_kv_heads=1, d_ff=2, n_shared_experts=0, n_routed_experts=2, top_k=1, max_seq_len=8)
fused_in = torch.arange(1.0, 25.0).reshape(2, 4, 3)
fused_out = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]] * 2)          # (2, 3, 2)
pieces = dict(convert_tensor("granitemoe", "model.layers.0.block_sparse_moe.input_linear.weight", fused_in, cfg_s))
pieces |= dict(convert_tensor("granitemoe", "model.layers.0.block_sparse_moe.output_linear.weight", fused_out, cfg_s))
g0, u0 = pieces["blocks.0.moe.routed_experts.0.w_gate.weight"], pieces["blocks.0.moe.routed_experts.0.w_up.weight"]
assert g0.tolist() == [[1, 2, 3], [4, 5, 6]] and u0.tolist() == [[7, 8, 9], [10, 11, 12]]
assert pieces["blocks.0.moe.routed_experts.1.w_gate.weight"].tolist() == [[13, 14, 15], [16, 17, 18]]
assert pieces["blocks.0.moe.routed_experts.1.w_up.weight"].tolist() == [[19, 20, 21], [22, 23, 24]]
# One token x = (1, 0, -1) through expert 0:  gate = (1-3, 4-6) = (-2, -2);  up = (7-9, 10-12) = (-2, -2)
#   silu(-2) = -2 * sigmoid(-2) = -2 * 0.119203 = -0.238406 ;  h = silu(gate) * up = (0.476812, 0.476812)
#   out = w_down h = (h0, h1, h0 + h1) = (0.476812, 0.476812, 0.953623)
expert = SwiGLUExpert(3, 2)
with torch.no_grad():
    expert.w_gate.weight.copy_(g0)
    expert.w_up.weight.copy_(u0)
    expert.w_down.weight.copy_(pieces["blocks.0.moe.routed_experts.0.w_down.weight"])
    out = expert(torch.tensor([1.0, 0.0, -1.0]))
    # and the way Hugging Face's GraniteMoeExperts reads the fused tensor: one matmul with the whole (2*d_ff, d_model) matrix, then chunk(2)
    gate_hf, up_hf = F.linear(torch.tensor([1.0, 0.0, -1.0]), fused_in[0]).chunk(2, dim=-1)
    out_hf = F.linear(F.silu(gate_hf) * up_hf, fused_out[0])
close(-2 * torch.sigmoid(torch.tensor(-2.0)), -0.238406, 1e-5, "silu(-2)")
for got, want in zip(out.tolist(), [0.476812, 0.476812, 0.953623]):
    close(got, want, 1e-5, "expert output")
assert torch.allclose(out, out_hf, atol=1e-6)
print("expert 0 gate rows", g0.tolist(), " up rows", u0.tolist())
print("expert 0 output for x = (1, 0, -1):", [round(v, 6) for v in out.tolist()], " = Hugging Face's chunk(2) reading")
# A swapped split must be visible. x = (1, 0, 0) reads the first column: gate = (1, 4), up = (7, 10).
#   right: h = silu(gate) * up = (silu(1)*7, silu(4)*10) = (0.731059*7, 3.928055*10) = (5.117410, 39.280552); out = (h0, h1, h0 + h1) = (5.117410, 39.280552, 44.397962)
#   swapped (gate rows used as up and the reverse): h = (silu(7)*1, silu(10)*4) = (6.993623, 39.998184); out = (6.993623, 39.998184, 46.991807)
xs = torch.tensor([1.0, 0.0, 0.0])
right = F.linear(F.silu(F.linear(xs, g0)) * F.linear(xs, u0), fused_out[0])
wrong = F.linear(F.silu(F.linear(xs, u0)) * F.linear(xs, g0), fused_out[0])
for got, want in zip(right.tolist(), [5.117410, 39.280552, 44.397962]):
    close(got, want, 1e-4, "right split")
for got, want in zip(wrong.tolist(), [6.993623, 39.998184, 46.991807]):
    close(got, want, 1e-4, "swapped split")
with torch.no_grad():
    expert.w_gate.weight.copy_(g0)
    close(expert(xs)[0], 5.117410, 1e-4, "split loaded into the real expert")
print("x = (1, 0, 0): right split", [round(v, 6) for v in right.tolist()], " swapped split", [round(v, 6) for v in wrong.tolist()], "(they differ, so a swap is detectable)")

# =========================================================================================================
hr("Part 6 -- Granite's router: softmax over the top-k logits = renormalised top-k of the full softmax (HAND, COMPUTED)")
# =========================================================================================================
# Granite: top-k of the logits, then softmax over just those. Ours: softmax over all experts, take the top-k probabilities, divide by their
# sum. Logits (2, 1, 0, -1), k = 2. Granite: softmax(2, 1) = (e^2, e^1)/(e^2 + e^1) = (7.389056, 2.718282)/10.107338 = (0.731059, 0.268941).
# Ours: full softmax weights are proportional to (e^2, e^1, e^0, e^-1) = (7.389056, 2.718282, 1, 0.367879), sum 11.475217; the top two are
# 0.643914 and 0.236883; their sum is 0.880797; dividing: (0.731059, 0.268941). The common factor 1/11.475217 cancels exactly.
lg4 = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
granite_w = F.softmax(lg4.topk(2, dim=-1).values, dim=-1)[0]
idx, ours_w = select_top_k(lg4, F.softmax(lg4, dim=-1), 2)
for got, want in zip(granite_w.tolist(), [0.731059, 0.268941]):
    close(got, want, 1e-6, "Granite weights")
assert idx[0].tolist() == [0, 1]
for got, want in zip(ours_w[0].tolist(), [0.731059, 0.268941]):
    close(got, want, 1e-6, "our weights")
close(0.643914 + 0.236883, 0.880797, 1e-6, "top-2 mass")
print("Granite:", [round(v, 6) for v in granite_w.tolist()], " ours:", [round(v, 6) for v in ours_w[0].tolist()])

# =========================================================================================================
hr("Part 7 -- Granite's parameters and the loader's memory (DERIVED from config.json; MEASURED inputs from journal 068 pinned)")
# =========================================================================================================
V, d, L, E, k, f, H, KV = 49152, 1024, 24, 32, 8, 512, 16, 8
hd = d // H
attn = d * H * hd + 2 * d * KV * hd + H * hd * d
fixed = attn + 2 * d + d * E
total = V * d + d + L * (fixed + E * 3 * d * f)                  # tied: one embedding matrix
assert total == 1_334_625_280 and total + V * d == 1_384_956_928     # the Hub counts the stored lm_head copy too
GIB = 2**30
file_bytes = (total + V * d) * 4                                   # the file is fp32
model_fp32 = total * 4
largest_tensor = max(V * d, E * 2 * f * d) * 4                     # embedding / lm_head (50,331,648 values), input_linear (16,777,216)
print(f"file (fp32, incl. stored lm_head) {file_bytes / GIB:.2f} GiB   fp32 model {model_fp32 / GIB:.2f} GiB   largest single tensor {largest_tensor / 2**20:.0f} MiB")
new_peak = model_fp32 + 2 * V * d * 4                               # model + the held lm_head copy + the tensor being read
print(f"streaming loader, derived: model + 2 tensors = {new_peak / GIB:.2f} GiB (fp32); bf16 upper bound {(total * 2 + 2 * V * d * 4) / GIB:.2f} GiB")
assert round(new_peak / GIB, 2) == 5.35
# MEASURED 2026-12-07 on this laptop, Granite-3.0-1B-A400M, real weights, `/usr/bin/time -l .venv/bin/python` (peak memory footprint, bytes).
# Not re-run here (they need the 5.2 GiB download); pinned, and every ratio below is recomputed from them.
MEASURED = {"stream_fp32": 5_755_753_296, "old_fp32": 5_729_805_024, "stream_bf16": 2_973_666_184,
            "old_bf16": (6_315_775_160, 6_644_553_128)}
for k, v in MEASURED.items():
    vs = v if isinstance(v, tuple) else (v,)
    print(f"  measured {k:12s} " + "  ".join(f"{b / GIB:.2f} GiB" for b in vs))
assert abs(MEASURED["stream_fp32"] / GIB - new_peak / GIB) < 0.02          # the derivation holds for the streaming loader
assert abs(MEASURED["stream_fp32"] - MEASURED["old_fp32"]) / MEASURED["stream_fp32"] < 0.01     # no saving in fp32: the file is mapped, not copied
assert all(2.1 < b / MEASURED["stream_bf16"] < 2.3 for b in MEASURED["old_bf16"])               # the saving is for a narrower target
print("  the old loader's 10.13 GiB (file + fp32 model) was wrong: the file is mapped, so it is not in the footprint")

print("\nAll Part 1-7 assertions passed.")
