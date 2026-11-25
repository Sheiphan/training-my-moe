"""Load a pretrained **dense Qwen3** model into this project's model (inference spec task 8a).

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
    """A `ModelConfig` for a Hugging Face dense Qwen3 `config.json`, or `ValueError` for
    anything this code would silently get wrong.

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


def load_state(model: QwenMoEModel, hf_state: dict[str, torch.Tensor]) -> None:
    """Copy Hugging Face tensors into `model`, requiring every parameter to be set exactly once
    and every shape to match. Tied embeddings fill `lm_head` too."""
    ours = model.state_dict()
    seen: set[str] = set()
    for name, tensor in hf_state.items():
        target = map_name(name)
        if target is None:
            continue
        if target not in ours:
            raise KeyError(f"{name!r} maps to {target!r}, which this model does not have")
        if tuple(tensor.shape) != tuple(ours[target].shape):
            raise ValueError(f"{name}: shape {tuple(tensor.shape)} != {tuple(ours[target].shape)} for {target}")
        with torch.no_grad():
            ours[target].copy_(tensor)
        seen.add(target)
    if model.config.tie_word_embeddings:
        seen.add("lm_head.weight")        # the same Parameter as embedding.weight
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


def load_qwen3(
    directory: str | Path, dtype: torch.dtype = torch.float32, max_seq_len: int = 4096
) -> tuple[QwenMoEModel, HFTokenizer]:
    """A dense Qwen3 checkpoint folder -> (model in eval mode, tokenizer). `dtype` is the dtype
    the model runs in; weights are converted tensor by tensor as they are copied."""
    directory = Path(directory)
    config = config_from_hf(json.loads((directory / "config.json").read_text()), max_seq_len=max_seq_len)
    with _skip_random_init():
        model = QwenMoEModel(config)
    load_state(model, read_safetensors(directory))
    model = model.to(dtype).eval()
    return model, HFTokenizer(directory / "tokenizer.json")
