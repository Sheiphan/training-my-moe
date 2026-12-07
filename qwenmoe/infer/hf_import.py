"""Load a pretrained model into this project's model: **dense Qwen3** (inference spec task 8a) and
**IBM Granite-3.0 MoE** (task 26, the first real mixture-of-experts; journal 067).

Why. Everything this project trains is small and weakly trained, so measurements on it say
little about what a real model does under an inference engine: its KV size, how well a
cheap draft predicts it, how it quantises. This module lets the same engine run an open model
of about a billion parameters. The point is to *compare configurations* (our MoE against a
real dense model), so the import is deliberately narrow: one architecture family, checked
field by field, refusing anything it does not understand.

Why Qwen3 fits with almost no new model code. A Qwen3 dense layer is pre-norm RMSNorm, grouped-
query attention with per-head RMSNorm on q and k (`qk_norm`), rotate-half RoPE, and a SwiGLU
FFN. This project's `Attention` already does all of the first three. The FFN is the one
difference: Qwen3's is dense, ours is an MoE layer, which `ModelConfig.ffn_type="dense"` now
replaces with one plain SwiGLU FFN.

Name map (Hugging Face -> ours):

    model.embed_tokens.weight                      embedding.weight   (and lm_head.weight when tied)
    model.layers.i.input_layernorm.weight          blocks.i.attn_norm.weight
    model.layers.i.self_attn.{q,k,v,o}_proj.weight blocks.i.attn.w_{q,k,v,o}.weight
    model.layers.i.self_attn.{q,k}_norm.weight     blocks.i.attn.{q,k}_norm.weight
    model.layers.i.post_attention_layernorm.weight blocks.i.moe_norm.weight  (the pre-FFN norm)
    model.layers.i.mlp.{gate,up,down}_proj.weight  blocks.i.dense_ffn.w_{gate,up,down}.weight
    model.norm.weight                              final_norm.weight

Granite MoE (`model_type` "granitemoe") adds four scalars to the same layer (attention scale, embedding,
residual and logits multipliers: `ModelConfig.attention_scale` and friends) and stores each layer's experts
fused: `block_sparse_moe.input_linear.weight` is `(experts, 2*d_ff, d_model)` with the gate rows first and
the up rows second, `output_linear.weight` is `(experts, d_model, d_ff)`. They are split into our per-expert
`w_gate`, `w_up`, `w_down`:

    model.layers.i.block_sparse_moe.router.layer.weight  blocks.i.moe.router.gate.weight
    model.layers.i.block_sparse_moe.input_linear.weight  blocks.i.moe.routed_experts.j.w_gate.weight  (rows [:d_ff] of expert j)
                                                         blocks.i.moe.routed_experts.j.w_up.weight    (rows [d_ff:] of expert j)
    model.layers.i.block_sparse_moe.output_linear.weight blocks.i.moe.routed_experts.j.w_down.weight
    lm_head.weight                                       checked equal to the embedding when embeddings are tied, not loaded

Loading streams: one tensor at a time is read from the safetensors files and copied into a model built
directly in the target dtype, so the memory it owns is the model in its final dtype plus the tensor being copied, not an fp32
model first (journal 068: measured, that matters when the target is narrower than fp32; the file is mapped, never copied).

`transformers`, `safetensors` and `tokenizers` are needed only here and are an opt-in
dependency group: `uv sync --group realmodel`.
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import torch

from qwenmoe.config import ModelConfig
import qwenmoe.model.transformer as _transformer
from qwenmoe.model.transformer import QwenMoEModel

_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_PER_LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "moe_norm.weight",
    "self_attn.q_proj.weight": "attn.w_q.weight",
    "self_attn.k_proj.weight": "attn.w_k.weight",
    "self_attn.v_proj.weight": "attn.w_v.weight",
    "self_attn.o_proj.weight": "attn.w_o.weight",
    "self_attn.q_norm.weight": "attn.q_norm.weight",
    "self_attn.k_norm.weight": "attn.k_norm.weight",
    "mlp.gate_proj.weight": "dense_ffn.w_gate.weight",
    "mlp.up_proj.weight": "dense_ffn.w_up.weight",
    "mlp.down_proj.weight": "dense_ffn.w_down.weight",
}
_GLOBAL = {
    "model.embed_tokens.weight": "embedding.weight",
    "model.norm.weight": "final_norm.weight",
    "lm_head.weight": "lm_head.weight",
}


def config_from_hf(hf: dict, max_seq_len: int = 4096) -> ModelConfig:
    """A `ModelConfig` for a supported Hugging Face `config.json` (`model_type` "qwen3" or
    "granitemoe"), or `ValueError` for anything this code would silently get wrong."""
    family = hf.get("model_type")
    if family == "granitemoe":
        return _granite_config(hf, max_seq_len)
    return _qwen3_config(hf, max_seq_len)


def _rope_theta(hf: dict) -> float:
    rope = hf.get("rope_parameters") or {}
    theta = hf.get("rope_theta", rope.get("rope_theta"))
    if theta is None:
        raise ValueError("config has no rope_theta (neither top-level nor in rope_parameters)")
    return float(theta)


def _granite_config(hf: dict, max_seq_len: int) -> ModelConfig:
    """Granite-3.0 MoE (`GraniteMoeForCausalLM`). Refuses every feature this model code does not have."""
    rope = hf.get("rope_parameters") or {}
    unsupported = {
        "attention_bias": bool(hf.get("attention_bias")),
        "mlp_bias": bool(hf.get("mlp_bias")),
        "rope_scaling": hf.get("rope_scaling") is not None,
        "rope_type != default": rope.get("rope_type", "default") != "default",
        "hidden_act != silu": hf.get("hidden_act") != "silu",
        "rms_norm_eps != 1e-6": abs(hf.get("rms_norm_eps", 1e-6) - 1e-6) > 1e-12,
    }
    bad = [k for k, v in unsupported.items() if v]
    if bad:
        raise ValueError(f"unsupported Granite MoE config features: {bad}")
    d, h = hf["hidden_size"], hf["num_attention_heads"]
    if d % h != 0:
        raise ValueError(f"hidden_size ({d}) is not divisible by num_attention_heads ({h})")
    if "head_dim" in hf and hf["head_dim"] != d // h:
        raise ValueError(f"head_dim ({hf['head_dim']}) != hidden_size / heads ({d // h}); not supported")
    return ModelConfig(
        vocab_size=hf["vocab_size"], d_model=d, n_layers=hf["num_hidden_layers"], n_heads=h,
        n_kv_heads=hf["num_key_value_heads"], d_ff=hf["intermediate_size"], max_seq_len=max_seq_len,
        n_routed_experts=hf["num_local_experts"], top_k=hf["num_experts_per_tok"], n_shared_experts=0,
        ffn_type="moe", qk_norm=False, tie_word_embeddings=bool(hf.get("tie_word_embeddings", False)),
        rope_theta=_rope_theta(hf),
        attention_scale=float(hf.get("attention_multiplier", 1.0)),
        embedding_multiplier=float(hf.get("embedding_multiplier", 1.0)),
        residual_multiplier=float(hf.get("residual_multiplier", 1.0)),
        logits_scaling=float(hf.get("logits_scaling", 1.0)),
    )


def _qwen3_config(hf: dict, max_seq_len: int) -> ModelConfig:
    """The dense Qwen3 branch of `config_from_hf`.

    `max_seq_len` caps generation length (and nothing else: RoPE has no table). Qwen3's own
    limit (40,960) would only matter for a cache this study will not fill."""
    if hf.get("model_type") != "qwen3":
        raise ValueError(f"only model_type 'qwen3' is supported, got {hf.get('model_type')!r}")
    # Two spellings of the RoPE settings exist: older configs have top-level `rope_theta` and
    # `rope_scaling`; transformers 5.x writes `rope_parameters = {rope_type, rope_theta, ...}`.
    rope = hf.get("rope_parameters") or {}
    rope_theta = hf.get("rope_theta", rope.get("rope_theta"))
    if rope_theta is None:
        raise ValueError("config has no rope_theta (neither top-level nor in rope_parameters)")
    unsupported = {
        "attention_bias": bool(hf.get("attention_bias")),
        "use_sliding_window": bool(hf.get("use_sliding_window")),
        "rope_scaling": hf.get("rope_scaling") is not None,
        "rope_type != default": rope.get("rope_type", "default") != "default",
        "layer_types other than full_attention": any(t != "full_attention" for t in hf.get("layer_types", [])),
        "hidden_act != silu": hf.get("hidden_act") != "silu",
    }
    bad = [k for k, v in unsupported.items() if v]
    if bad:
        raise ValueError(f"unsupported Qwen3 config features: {bad}")
    if "num_experts" in hf or "num_local_experts" in hf:
        raise ValueError("this is an MoE config; only dense Qwen3 is supported here")
    d, h = hf["hidden_size"], hf["num_attention_heads"]
    head_dim = hf.get("head_dim", d // h)
    if head_dim * h != d:
        raise ValueError(
            f"head_dim ({head_dim}) x heads ({h}) != hidden_size ({d}); this model's attention assumes "
            "they are equal (Qwen3-4B, for instance, is not)"
        )
    if abs(hf.get("rms_norm_eps", 1e-6) - 1e-6) > 1e-12:
        raise ValueError(f"RMSNorm eps is fixed at 1e-6 here, got {hf['rms_norm_eps']}")
    return ModelConfig(
        vocab_size=hf["vocab_size"], d_model=d, n_layers=hf["num_hidden_layers"], n_heads=h,
        n_kv_heads=hf["num_key_value_heads"], d_ff=hf["intermediate_size"], max_seq_len=max_seq_len,
        n_routed_experts=1, top_k=1, n_shared_experts=0, ffn_type="dense", qk_norm=True,
        tie_word_embeddings=bool(hf.get("tie_word_embeddings", False)), rope_theta=float(rope_theta),
    )


_GRANITE_PER_LAYER = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "moe_norm.weight",
    "self_attn.q_proj.weight": "attn.w_q.weight",
    "self_attn.k_proj.weight": "attn.w_k.weight",
    "self_attn.v_proj.weight": "attn.w_v.weight",
    "self_attn.o_proj.weight": "attn.w_o.weight",
    "block_sparse_moe.router.layer.weight": "moe.router.gate.weight",
}
_GRANITE_FUSED = ("block_sparse_moe.input_linear.weight", "block_sparse_moe.output_linear.weight")
FAMILIES = ("qwen3", "granitemoe")


def map_name(hf_name: str) -> str | None:
    """Our parameter name for a Hugging Face one; `None` for a buffer to ignore; error if unknown."""
    if hf_name in _GLOBAL:
        return _GLOBAL[hf_name]
    m = _LAYER.match(hf_name)
    if m:
        i, rest = m.groups()
        if rest in _PER_LAYER:
            return f"blocks.{i}.{_PER_LAYER[rest]}"
        if rest.endswith("rotary_emb.inv_freq"):
            return None
    raise KeyError(f"no mapping for Hugging Face parameter {hf_name!r}")


def convert_tensor(family: str, hf_name: str, tensor: torch.Tensor, config: ModelConfig) -> list[tuple[str, torch.Tensor]]:
    """One Hugging Face tensor -> the `(our name, tensor)` pairs it supplies. Usually one pair; a Granite layer's fused
    expert tensors give one pair per expert and matrix; an ignorable buffer gives none. Unknown names raise `KeyError`."""
    if family == "qwen3":
        target = map_name(hf_name)
        return [] if target is None else [(target, tensor)]
    if family != "granitemoe":
        raise ValueError(f"unknown family {family!r}; supported: {FAMILIES}")
    if hf_name in _GLOBAL:
        return [(_GLOBAL[hf_name], tensor)]
    m = _LAYER.match(hf_name)
    if m:
        i, rest = m.groups()
        if rest in _GRANITE_PER_LAYER:
            return [(f"blocks.{i}.{_GRANITE_PER_LAYER[rest]}", tensor)]
        if rest in _GRANITE_FUSED:
            n_exp, f, d = config.n_routed_experts, config.d_ff, config.d_model
            prefix = f"blocks.{i}.moe.routed_experts"
            if rest == _GRANITE_FUSED[0]:                       # (experts, 2*d_ff, d_model): gate rows, then up rows
                want = (n_exp, 2 * f, d)
                if tuple(tensor.shape) != want:
                    raise ValueError(f"{hf_name}: shape {tuple(tensor.shape)} != {want}")
                return [pair for j in range(n_exp)
                        for pair in ((f"{prefix}.{j}.w_gate.weight", tensor[j, :f]), (f"{prefix}.{j}.w_up.weight", tensor[j, f:]))]
            want = (n_exp, d, f)                                # (experts, d_model, d_ff)
            if tuple(tensor.shape) != want:
                raise ValueError(f"{hf_name}: shape {tuple(tensor.shape)} != {want}")
            return [(f"{prefix}.{j}.w_down.weight", tensor[j]) for j in range(n_exp)]
        if rest.endswith("rotary_emb.inv_freq"):
            return []
    raise KeyError(f"no mapping for Hugging Face parameter {hf_name!r}")


def load_state(model: QwenMoEModel, hf_state, family: str = "qwen3") -> None:
    """Copy Hugging Face tensors into `model`, requiring every parameter to be set exactly once
    and every shape to match. `hf_state` is a dict or any iterable of `(name, tensor)` pairs (so a
    streaming reader works). Tied embeddings fill `lm_head` too; a stored `lm_head.weight` must then
    equal the embedding (checked after loading, in the model's dtype), else `ValueError`."""
    ours = model.state_dict()
    seen: set[str] = set()
    stored_head: torch.Tensor | None = None
    tied = model.config.tie_word_embeddings
    for name, tensor in (hf_state.items() if hasattr(hf_state, "items") else hf_state):
        for target, piece in convert_tensor(family, name, tensor, model.config):
            if tied and target == "lm_head.weight":
                stored_head = piece
                continue
            if target not in ours:
                raise KeyError(f"{name!r} maps to {target!r}, which this model does not have")
            if tuple(piece.shape) != tuple(ours[target].shape):
                raise ValueError(f"{name}: shape {tuple(piece.shape)} != {tuple(ours[target].shape)} for {target}")
            if target in seen:
                raise ValueError(f"{target} is set twice (second time by {name!r})")
            with torch.no_grad():
                ours[target].copy_(piece)
            seen.add(target)
    if tied:
        seen.add("lm_head.weight")        # the same Parameter as embedding.weight
        if stored_head is not None:
            embedding = ours["embedding.weight"]
            if tuple(stored_head.shape) != tuple(embedding.shape) or not torch.equal(stored_head.to(embedding.dtype), embedding):
                raise ValueError("the checkpoint's lm_head.weight differs from its embedding, but this config ties them")
    missing = set(ours) - seen
    if missing:
        raise KeyError(f"parameters never loaded: {sorted(missing)[:5]}{' ...' if len(missing) > 5 else ''}")


def read_safetensors(directory: str | Path) -> dict[str, torch.Tensor]:
    """All tensors of a (possibly sharded) safetensors checkpoint directory."""
    from safetensors.torch import load_file

    directory = Path(directory)
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {directory}")
    state: dict[str, torch.Tensor] = {}
    for f in files:
        state.update(load_file(str(f)))
    return state


def iter_safetensors(directory: str | Path):
    """Yield `(name, tensor)` for every tensor of a (possibly sharded) safetensors directory, reading one
    tensor at a time. Nothing but the tensor being yielded is held in memory."""
    from safetensors import safe_open

    directory = Path(directory)
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {directory}")
    for f in files:
        with safe_open(str(f), framework="pt") as handle:
            for name in handle.keys():
                yield name, handle.get_tensor(name)


class HFTokenizer:
    """The `Tokenizer` protocol (`encode`, `decode`, `vocab_size`) over a Hugging Face
    `tokenizer.json`. Not trainable or savable here: it is somebody else's tokenizer."""

    def __init__(self, tokenizer_json: str | Path):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_json))

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=False)


def download(repo_id: str = "Qwen/Qwen3-1.7B") -> Path:
    """Fetch the config, tokenizer and weights into the Hugging Face cache and return the folder.
    The weights are about 3.4 GB for Qwen3-1.7B (bf16)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id, allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"]))


@contextmanager
def _skip_random_init():
    """Building a 1.7B-parameter model draws 1.7B truncated-normal numbers that `load_state` then
    overwrites. Skipping that step saves about a minute. Safe because `load_state` refuses to
    finish unless every parameter was set."""
    with mock.patch.object(_transformer, "_trunc_normal_", lambda *a, **k: None):
        yield


@contextmanager
def _default_dtype(dtype: torch.dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def load_qwen3(
    directory: str | Path, dtype: torch.dtype = torch.float32, max_seq_len: int = 4096
) -> tuple[QwenMoEModel, HFTokenizer]:
    """A checkpoint folder -> (model in eval mode, tokenizer). The name is historical: it loads **any supported family**
    (dense Qwen3 and Granite MoE, chosen by `config.json`'s `model_type`; see `FAMILIES`) and refuses the rest.

    `dtype` is the dtype the model runs in. The model is built directly in that dtype and the file is read one tensor at
    a time, so the memory the process owns is the model in `dtype` plus one tensor. (Until task 26 an fp32 model was built first
    and converted afterwards: 4 bytes per parameter even for a bf16 target. Measured on Granite, journal 068: the same footprint
    for fp32, 2.77 GiB against 5.9-6.2 GiB for bf16. The weights end up the same: a copy into a `dtype` parameter rounds once,
    exactly as converting afterwards did.)"""
    directory = Path(directory)
    hf = json.loads((directory / "config.json").read_text())
    config = config_from_hf(hf, max_seq_len=max_seq_len)
    with _default_dtype(dtype), _skip_random_init():
        model = QwenMoEModel(config)
    load_state(model, iter_safetensors(directory), family=hf["model_type"])
    model = model.to(dtype).eval()
    return model, HFTokenizer(directory / "tokenizer.json")
