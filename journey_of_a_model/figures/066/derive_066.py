"""Journal 066 (task 25): derive each candidate MoE's parameter counts from its config.json and check
them against the count the Hugging Face Hub reports for the real safetensors files.

    python3 journey_of_a_model/figures/066/derive_066.py

Reads only the files next to it (config.json copies and hub_facts.json, fetched 2026-12-06). No weights, no
network, no repo code. Every `assert` compares a number derived from the config to a number measured by the
Hub, so a wrong reading of an architecture fails here. The expert-copy table at the end is an ESTIMATE
(arithmetic, uniform routing assumed), not a measurement.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
FACTS = json.loads((HERE / "hub_facts.json").read_text())


def cfg(name: str) -> dict:
    return json.loads((HERE / f"{name}.config.json").read_text())


def report(name, total, active, expert_params, kv_per_token, measured, **extra):
    gib = 2**30
    print(f"\n{name}")
    print(f"  total parameters      {total:>16,}   (Hub reports {measured:,})")
    print(f"  active per token      {active:>16,}   = {active / total:.1%} of total")
    print(f"  routed-expert params  {expert_params:>16,}   = {expert_params / total:.1%} of total")
    print(f"  bf16 weights          {total * 2 / gib:>16.2f} GiB   (fp32: {total * 4 / gib:.2f} GiB)")
    print(f"  KV cache / token      {kv_per_token:>16,} values = {kv_per_token * 2 / 1024:.1f} KiB in bf16")
    for k, v in extra.items():
        print(f"  {k}: {v}")


# ---- Qwen3-30B-A3B: GQA with head_dim decoupled from d_model, all layers MoE, no shared experts
c = cfg("qwen3_30b_a3b")
d, H, KV, hd, L, E, k, f, V = (c[x] for x in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                                              "num_hidden_layers", "num_experts", "num_experts_per_tok",
                                              "moe_intermediate_size", "vocab_size"))
assert c["mlp_only_layers"] == [] and c["decoder_sparse_step"] == 1      # every layer is MoE
attn = d * H * hd + 2 * d * KV * hd + H * hd * d + 2 * hd               # q, k, v, o, and the two per-head norms
expert = 3 * d * f
fixed = attn + 2 * d + d * E                                            # attention, two norms, router
total = 2 * V * d + d + L * (fixed + E * expert)                        # untied embedding and lm_head
active = 2 * V * d + d + L * (fixed + k * expert)
m = FACTS["qwen3_30b_a3b"]["safetensors_total_parameters"]
assert total == m, (total, m)
report("Qwen3-30B-A3B", total, active, L * E * expert, L * 2 * KV * hd, m,
       **{"H*head_dim vs d_model": f"{H * hd} vs {d}", "bytes per expert (bf16)": expert * 2})
qwen_expert_bytes, qwen_E, qwen_k, qwen_L = expert * 2, E, k, L

# ---- OLMoE-1B-7B: MHA, QK-norm over the full projection width, no top-k renormalisation
c = cfg("olmoe_1b_7b")
d, H, KV, L, E, k, f, V = (c[x] for x in ("hidden_size", "num_attention_heads", "num_key_value_heads",
                                          "num_hidden_layers", "num_experts", "num_experts_per_tok",
                                          "intermediate_size", "vocab_size"))
hd = d // H
attn = d * H * hd + 2 * d * KV * hd + H * hd * d + d + KV * hd           # q_norm: d wide, k_norm: KV*hd wide
expert = 3 * d * f
fixed = attn + 2 * d + d * E
total = 2 * V * d + d + L * (fixed + E * expert)
active = 2 * V * d + d + L * (fixed + k * expert)
m = FACTS["olmoe_1b_7b"]["safetensors_total_parameters"]
assert total == m, (total, m)
report("OLMoE-1B-7B", total, active, L * E * expert, L * 2 * KV * hd, m, **{"norm_topk_prob": c["norm_topk_prob"]})

# ---- Granite-3.0-1B-A400M: scaling multipliers, experts fused into two tensors, tied embeddings
c = cfg("granite_3_0_1b_a400m")
d, H, KV, L, E, k, f, V = (c[x] for x in ("hidden_size", "num_attention_heads", "num_key_value_heads",
                                          "num_hidden_layers", "num_local_experts", "num_experts_per_tok",
                                          "intermediate_size", "vocab_size"))
hd = d // H
attn = d * H * hd + 2 * d * KV * hd + H * hd * d
expert = 3 * d * f                                                       # input_linear holds gate and up (2f rows)
fixed = attn + 2 * d + d * E
total_tied = V * d + d + L * (fixed + E * expert)
active = V * d + d + L * (fixed + k * expert)
m = FACTS["granite_3_0_1b_a400m"]["safetensors_total_parameters"]
assert total_tied + V * d == m, (total_tied, m)          # the file ALSO stores lm_head.weight, a copy of the embedding
report("Granite-3.0-1B-A400M", total_tied, active, L * E * expert, L * 2 * KV * hd, m,
       **{"file also stores lm_head (extra)": f"{V * d:,}", "default attention scale 1/sqrt(hd)": hd ** -0.5,
          "attention_multiplier": c["attention_multiplier"], "file dtype": FACTS["granite_3_0_1b_a400m"]["dtype_counts"]})

# ---- DeepSeek-V2-Lite: MLA (no query compression), one dense layer, 2 shared experts, YaRN
c = cfg("deepseek_v2_lite")
d, H, L, E, S, k, f, fd, V = (c[x] for x in ("hidden_size", "num_attention_heads", "num_hidden_layers",
                                             "n_routed_experts", "n_shared_experts", "num_experts_per_tok",
                                             "moe_intermediate_size", "intermediate_size", "vocab_size"))
r, nope, rope, vh = c["kv_lora_rank"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
assert c["q_lora_rank"] is None
attn = d * H * (nope + rope) + d * (r + rope) + r + r * H * (nope + vh) + H * vh * d
nd = c["first_k_dense_replace"]
dense_layer = attn + 2 * d + 3 * d * fd
moe_fixed = attn + 2 * d + d * E + 3 * d * f * S
expert = 3 * d * f
nm = L - nd
total = 2 * V * d + d + nd * dense_layer + nm * (moe_fixed + E * expert)
active = 2 * V * d + d + nd * dense_layer + nm * (moe_fixed + k * expert)
m = FACTS["deepseek_v2_lite"]["safetensors_total_parameters"]
assert total == m, (total, m)
yarn = c["rope_scaling"]
mscale = 0.1 * yarn["mscale_all_dim"] * math.log(yarn["factor"]) + 1.0
report("DeepSeek-V2-Lite", total, active, nm * E * expert, L * (r + rope), m,
       **{"KV/token if heads were expanded (values)": L * H * (nope + rope + vh),
          "attention scale vs plain 1/sqrt(qk_dim)": f"x {mscale * mscale:.4f} (yarn mscale^2 = {mscale:.4f}^2)"})

# ---- the tokenizer of the GPU candidate is the one the dense model already uses (sha256 of tokenizer.json)
local_dense = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"   # Qwen3-1.7B snapshot 70d244c, measured
same = FACTS["qwen3_30b_a3b"]["tokenizer_json_sha256"] == local_dense
print(f"\nQwen3-30B-A3B tokenizer.json == Qwen3-1.7B tokenizer.json: {same}")
assert same

# ---- ESTIMATE: weight bytes torch.stack copies per forward in dispatch_batched/dispatch_gather (qwenmoe/model/moe.py),
# Qwen3-30B-A3B in bf16, routing assumed UNIFORM over the 128 experts (real routing is skewed, so the real K is smaller)
print("\nESTIMATE (uniform routing): expert weights stacked per forward step, Qwen3-30B-A3B bf16")
for T in (1, 4, 16, 64, 256):
    K = qwen_E * (1 - (1 - qwen_k / qwen_E) ** T)
    print(f"  T={T:4d} tokens/step: distinct experts {K:6.1f}  copied {K * qwen_expert_bytes * qwen_L / 2**30:6.2f} GiB per step")
print(f"  (all expert weights: {qwen_E * qwen_expert_bytes * qwen_L / 2**30:.2f} GiB)")
