"""`scripts/hf_parity.py` on a tiny random Granite MoE saved to disk (inference spec task 27, journal 068). No download.

The script is the instrument for the real-weights experiment, so it has to be shown to pass when the two implementations agree
and to fail when one weight is wrong. Needs the opt-in `realmodel` group."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
from transformers import GraniteMoeConfig, GraniteMoeForCausalLM  # noqa: E402

import qwenmoe.infer.hf_import as hf_import  # noqa: E402

_spec = importlib.util.spec_from_file_location("hf_parity", Path(__file__).resolve().parents[1] / "scripts" / "hf_parity.py")
hf_parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hf_parity)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    path = tmp_path_factory.mktemp("tiny_granite")
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([p for p in hf_parity.PROMPTS] * 4, trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(path / "tokenizer.json"))
    cfg = GraniteMoeConfig(vocab_size=tok.get_vocab_size(), hidden_size=64, intermediate_size=32, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, num_local_experts=8, num_experts_per_tok=3,
                           max_position_embeddings=256, attention_multiplier=0.3, embedding_multiplier=3.0,
                           residual_multiplier=0.5, logits_scaling=2.0, tie_word_embeddings=True)
    torch.manual_seed(0)
    m = GraniteMoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(torch.rand_like(p) + 0.5 if "norm" in n else torch.randn_like(p) * (0.5 if "router" in n else 0.25))
    m.save_pretrained(path)
    return path


def test_the_script_passes_when_both_implementations_load_the_same_file(folder, tmp_path, capsys):
    out = tmp_path / "parity.json"
    assert hf_parity.main(["--hf-dir", str(folder), "--max-seq-len", "256", "--new-tokens", "8", "--output", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["failures"] == [] and r["worst_max_abs"] < 1e-3 and r["worst_max_rel"] < 1e-4
    assert len(r["prompts"]) == len(hf_parity.PROMPTS) and all(row["argmax_equal"] for row in r["prompts"])
    assert all(row["routing"]["unexplained"] == 0 and row["routing"]["layer_token_pairs"] > 0 for row in r["prompts"])
    assert all(g["generate_vs_hf"] is None and g["engine_vs_hf"] is None for g in r["generation"])
    assert r["probe"]["ratio"] >= 10                         # the comparison can see a 0.01% change to one norm gain
    assert r["params"] > 0


@pytest.mark.parametrize("which", ["a router weight", "an expert down projection", "the embedding"])
def test_the_script_fails_when_one_imported_weight_is_wrong(folder, tmp_path, monkeypatch, which):
    real = hf_import.convert_tensor
    target = {"a router weight": "model.layers.1.block_sparse_moe.router.layer.weight",
              "an expert down projection": "model.layers.0.block_sparse_moe.output_linear.weight",
              "the embedding": "model.embed_tokens.weight"}[which]

    def corrupt(family, name, tensor, config):
        if name == target:
            tensor = tensor + 0.05 * torch.randn_like(tensor)
        return real(family, name, tensor, config)
    monkeypatch.setattr(hf_import, "convert_tensor", corrupt)
    out = tmp_path / "bad.json"
    assert hf_parity.main(["--hf-dir", str(folder), "--max-seq-len", "256", "--new-tokens", "8", "--output", str(out)]) == 1
    assert json.loads(out.read_text())["failures"], which
