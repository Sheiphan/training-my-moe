"""Importing a pretrained dense Qwen3 into this project's model (inference spec task 8a).

The oracle is Hugging Face's own `transformers` implementation. A tiny *random* Qwen3 (no
download) is built there, saved, loaded here, and the logits and greedy tokens compared. Needs the
opt-in `realmodel` dependency group; skipped without it."""
import json

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from qwenmoe.infer.batch import generate_batch  # noqa: E402
from qwenmoe.infer.hf_import import HFTokenizer, config_from_hf, load_state, map_name, read_safetensors  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402


def _hf_model(tie=True, theta=1_000_000.0):
    cfg = Qwen3Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
                      rope_theta=theta, tie_word_embeddings=tie)
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():                       # make every norm gain non-trivial, so a mis-mapped norm shows
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(torch.rand_like(p) + 0.5)
    return m


def _ours_from(hf_model, tmp_path):
    hf_model.save_pretrained(tmp_path)
    config = config_from_hf(json.loads((tmp_path / "config.json").read_text()), max_seq_len=128)
    ours = QwenMoEModel(config)
    load_state(ours, read_safetensors(tmp_path))
    return ours.eval()


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("theta", [10_000.0, 1_000_000.0])
def test_logits_match_transformers(tmp_path, tie, theta):
    hf = _hf_model(tie, theta)
    ours = _ours_from(hf, tmp_path)
    ids = torch.randint(0, 100, (3, 17), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = hf(ids).logits
        got = ours(ids)[0]
    assert (got - want).abs().max().item() < 1e-4        # fp32, two independent implementations


def test_greedy_tokens_match_transformers_batched_and_cached(tmp_path):
    hf = _hf_model()
    ours = _ours_from(hf, tmp_path)

    class Ids:                                           # text = space-separated token ids
        vocab_size = 100
        def encode(self, s): return [int(x) for x in s.split()]
        def decode(self, ids): return " ".join(str(i) for i in ids)

    prompts = [[5, 9, 11], [3], [7, 7, 20, 41, 2, 8, 60]]
    got = generate_batch(ours, Ids(), [" ".join(map(str, p)) for p in prompts], max_new_tokens=10, temperature=0)
    for p, text in zip(prompts, got):
        with torch.no_grad():
            want = hf.generate(torch.tensor([p]), max_new_tokens=10, do_sample=False)[0].tolist()
        assert [int(x) for x in text.split()] == want


def test_config_conversion_and_refusals():
    base = {"model_type": "qwen3", "vocab_size": 100, "hidden_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 128, "head_dim": 16,
            "rope_theta": 5.0e5, "tie_word_embeddings": True, "hidden_act": "silu", "rms_norm_eps": 1e-6}
    c = config_from_hf(base)
    assert (c.ffn_type, c.qk_norm, c.rope_theta, c.d_ff, c.n_kv_heads) == ("dense", True, 5.0e5, 128, 2)
    c2 = config_from_hf({k: v for k, v in base.items() if k != "rope_theta"} | {"rope_parameters": {"rope_theta": 7.0, "rope_type": "default"}})
    assert c2.rope_theta == 7.0
    for bad in [dict(model_type="llama"), dict(head_dim=32), dict(attention_bias=True), dict(rope_scaling={"type": "yarn"}),
                dict(rms_norm_eps=1e-5), dict(hidden_act="gelu"), dict(num_experts=8), dict(use_sliding_window=True)]:
        with pytest.raises(ValueError):
            config_from_hf({**base, **bad})


def test_name_map_and_strict_loading(tmp_path):
    assert map_name("model.layers.7.mlp.down_proj.weight") == "blocks.7.dense_ffn.w_down.weight"
    assert map_name("model.layers.0.post_attention_layernorm.weight") == "blocks.0.moe_norm.weight"
    assert map_name("model.layers.0.self_attn.rotary_emb.inv_freq") is None
    with pytest.raises(KeyError):
        map_name("model.layers.0.self_attn.q_proj.bias")
    hf = _hf_model()
    ours = _ours_from(hf, tmp_path)
    state = read_safetensors(tmp_path)
    del state["model.layers.1.mlp.up_proj.weight"]
    with pytest.raises(KeyError, match="never loaded"):
        load_state(ours, state)
    state = read_safetensors(tmp_path)
    state["model.norm.weight"] = torch.zeros(3)
    with pytest.raises(ValueError, match="shape"):
        load_state(ours, state)


def test_hf_tokenizer_adapter(tmp_path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["hello world hello there"] * 20, trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(tmp_path / "tokenizer.json"))
    t = HFTokenizer(tmp_path / "tokenizer.json")
    ids = t.encode("hello world")
    assert ids and t.decode(ids) == "hello world" and t.vocab_size == tok.get_vocab_size()
