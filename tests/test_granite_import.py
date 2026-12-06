"""Importing IBM Granite-3.0 MoE, the first real mixture-of-experts (inference spec task 26, journal 067).

The oracle is Hugging Face's own `transformers` implementation. A tiny *random* Granite MoE (no download) is built
there, saved with the real tensor names (`block_sparse_moe.input_linear` ... , checked in journal 066), loaded here, and
the logits, the routing and the greedy tokens compared. Needs the opt-in `realmodel` group; skipped without it."""
import json

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from transformers import GraniteMoeConfig, GraniteMoeForCausalLM  # noqa: E402

import qwenmoe.infer.hf_import as hf_import  # noqa: E402
from qwenmoe.infer.batch import generate_batch  # noqa: E402
from qwenmoe.infer.hf_import import (  # noqa: E402
    HFTokenizer, config_from_hf, convert_tensor, iter_safetensors, load_qwen3, load_state, read_safetensors,
)
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402

VOCAB, D, FF, EXPERTS, TOPK = 100, 64, 32, 8, 3


def _hf_model(tie=True):
    """Non-trivial everywhere: the four Granite scalars are not 1, norms are not 1, and weights are large enough that the
    router's choice depends on the token (default-init tiny models route every token alike and would hide a mapping bug)."""
    cfg = GraniteMoeConfig(
        vocab_size=VOCAB, hidden_size=D, intermediate_size=FF, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, num_local_experts=EXPERTS, num_experts_per_tok=TOPK, max_position_embeddings=128,
        attention_multiplier=0.3, embedding_multiplier=3.0, residual_multiplier=0.5, logits_scaling=2.0,
        tie_word_embeddings=tie, rope_theta=10_000.0,
    )
    torch.manual_seed(0)
    m = GraniteMoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(torch.rand_like(p) + 0.5 if "norm" in n else torch.randn_like(p) * (0.5 if "router" in n else 0.25))
    return m


def _ours_from(hf_model, tmp_path):
    hf_model.save_pretrained(tmp_path)
    return _build(tmp_path)


def _build(tmp_path):
    hf = json.loads((tmp_path / "config.json").read_text())
    ours = QwenMoEModel(config_from_hf(hf, max_seq_len=128))
    load_state(ours, read_safetensors(tmp_path), family=hf["model_type"])
    return ours.eval()


@pytest.mark.parametrize("tie", [True, False])
def test_logits_match_transformers(tmp_path, tie):
    hf = _hf_model(tie)
    ours = _ours_from(hf, tmp_path)
    ids = torch.randint(0, VOCAB, (3, 17), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = hf(ids).logits
        got = ours(ids)[0]
    assert want.abs().max() > 0.5                          # the comparison is not between two near-zero tensors
    assert (got - want).abs().max().item() < 1e-4          # fp32, two independent implementations


def test_every_token_is_routed_to_the_same_experts_as_transformers(tmp_path):
    """Granite takes the top-k of the router logits and softmaxes those; ours softmaxes all and renormalises the top-k. Equal
    in exact arithmetic; here the chosen experts and their weights are compared layer by layer."""
    hf = _hf_model()
    ours = _ours_from(hf, tmp_path)
    ids = torch.randint(0, VOCAB, (2, 13), generator=torch.Generator().manual_seed(2))
    ours_logits: list[torch.Tensor] = []
    hooks = [b.moe.router.register_forward_hook(lambda m, i, o: ours_logits.append(o.detach().reshape(-1, EXPERTS)))
             for b in ours.blocks]
    with torch.no_grad():
        out = hf(ids, output_router_logits=True)
        ours(ids)
    for h in hooks:
        h.remove()
    assert len(out.router_logits) == len(ours_logits) == 2
    for theirs, mine in zip(out.router_logits, ours_logits):
        theirs = theirs.reshape(-1, EXPERTS)
        assert (theirs - mine).abs().max().item() < 1e-4
        assert torch.equal(theirs.topk(TOPK, dim=-1).indices.sort(-1).values, mine.topk(TOPK, dim=-1).indices.sort(-1).values)
        want_w = torch.softmax(theirs.topk(TOPK, dim=-1).values, dim=-1)
        probs = torch.softmax(mine, dim=-1)
        got_w = probs.gather(-1, mine.topk(TOPK, dim=-1).indices)
        got_w = got_w / got_w.sum(-1, keepdim=True)
        assert (want_w - got_w).abs().max().item() < 1e-5


def test_greedy_tokens_match_transformers_batched_and_cached(tmp_path):
    hf = _hf_model()
    ours = _ours_from(hf, tmp_path)

    class Ids:                                              # text = space-separated token ids
        vocab_size = VOCAB
        def encode(self, s): return [int(x) for x in s.split()]
        def decode(self, ids): return " ".join(str(i) for i in ids)

    prompts = [[5, 9, 11], [3], [7, 7, 20, 41, 2, 8, 60]]
    got = generate_batch(ours, Ids(), [" ".join(map(str, p)) for p in prompts], max_new_tokens=10, temperature=0)
    for p, text in zip(prompts, got):
        with torch.no_grad():
            want = hf.generate(torch.tensor([p]), max_new_tokens=10, do_sample=False)[0].tolist()
        assert [int(x) for x in text.split()] == want


def test_the_four_scalars_are_loaded_from_the_config(tmp_path):
    hf = _hf_model()
    ours = _ours_from(hf, tmp_path)
    c = ours.config
    assert (c.attention_scale, c.embedding_multiplier, c.residual_multiplier, c.logits_scaling) == (0.3, 3.0, 0.5, 2.0)
    assert (c.n_routed_experts, c.top_k, c.n_shared_experts, c.d_ff, c.qk_norm, c.ffn_type) == (EXPERTS, TOPK, 0, FF, False, "moe")


def test_fused_expert_tensors_are_split_gate_first_and_nothing_is_lost():
    cfg = config_from_hf(_granite_json())
    fused_in = torch.randn(EXPERTS, 2 * FF, D)
    fused_out = torch.randn(EXPERTS, D, FF)
    pieces = dict(convert_tensor("granitemoe", "model.layers.1.block_sparse_moe.input_linear.weight", fused_in, cfg))
    pieces |= dict(convert_tensor("granitemoe", "model.layers.1.block_sparse_moe.output_linear.weight", fused_out, cfg))
    assert len(pieces) == 3 * EXPERTS
    for j in range(EXPERTS):
        base = f"blocks.1.moe.routed_experts.{j}"
        assert torch.equal(pieces[f"{base}.w_gate.weight"], fused_in[j, :FF])
        assert torch.equal(pieces[f"{base}.w_up.weight"], fused_in[j, FF:])
        assert torch.equal(pieces[f"{base}.w_down.weight"], fused_out[j])
        assert pieces[f"{base}.w_gate.weight"].shape == (FF, D) and pieces[f"{base}.w_down.weight"].shape == (D, FF)
    # every one of the 2*FF*D input values appears exactly once among gate and up
    rebuilt = torch.stack([torch.cat([pieces[f"blocks.1.moe.routed_experts.{j}.w_gate.weight"],
                                      pieces[f"blocks.1.moe.routed_experts.{j}.w_up.weight"]]) for j in range(EXPERTS)])
    assert torch.equal(rebuilt, fused_in)


def _granite_json(**over):
    base = {"model_type": "granitemoe", "vocab_size": VOCAB, "hidden_size": D, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": FF, "num_local_experts": EXPERTS,
            "num_experts_per_tok": TOPK, "rope_theta": 10000.0, "tie_word_embeddings": True, "hidden_act": "silu",
            "rms_norm_eps": 1e-6, "attention_multiplier": 0.015625, "embedding_multiplier": 12.0,
            "residual_multiplier": 0.22, "logits_scaling": 6.0}
    return base | over


def test_config_conversion_and_refusals():
    c = config_from_hf(_granite_json())
    assert (c.attention_scale, c.embedding_multiplier, c.residual_multiplier, c.logits_scaling) == (0.015625, 12.0, 0.22, 6.0)
    assert c.tie_word_embeddings and c.rope_theta == 10000.0
    c2 = config_from_hf({k: v for k, v in _granite_json().items() if k != "rope_theta"}
                        | {"rope_parameters": {"rope_theta": 7.0, "rope_type": "default"}})
    assert c2.rope_theta == 7.0
    for bad in [dict(model_type="llama"), dict(attention_bias=True), dict(mlp_bias=True), dict(rope_scaling={"type": "yarn"}),
                dict(rope_parameters={"rope_theta": 1.0, "rope_type": "yarn"}), dict(hidden_act="gelu"),
                dict(rms_norm_eps=1e-5), dict(head_dim=32), dict(hidden_size=63)]:
        with pytest.raises(ValueError):
            config_from_hf(_granite_json(**bad))


def test_name_map_and_strict_loading(tmp_path):
    cfg = config_from_hf(_granite_json())
    t = torch.zeros(D)
    assert convert_tensor("granitemoe", "model.layers.7.block_sparse_moe.router.layer.weight", t, cfg) == [("blocks.7.moe.router.gate.weight", t)]
    assert convert_tensor("granitemoe", "model.layers.0.post_attention_layernorm.weight", t, cfg) == [("blocks.0.moe_norm.weight", t)]
    assert convert_tensor("granitemoe", "model.layers.0.self_attn.rotary_emb.inv_freq", t, cfg) == []
    for name in ("model.layers.0.self_attn.q_proj.bias", "model.layers.0.block_sparse_moe.extra.weight", "model.mystery.weight"):
        with pytest.raises(KeyError):
            convert_tensor("granitemoe", name, t, cfg)
    with pytest.raises(ValueError, match="unknown family"):
        convert_tensor("mixtral", "x", t, cfg)
    with pytest.raises(ValueError, match="shape"):
        convert_tensor("granitemoe", "model.layers.0.block_sparse_moe.input_linear.weight", torch.zeros(EXPERTS, FF, D), cfg)
    with pytest.raises(ValueError, match="shape"):
        convert_tensor("granitemoe", "model.layers.0.block_sparse_moe.output_linear.weight", torch.zeros(EXPERTS + 1, D, FF), cfg)

    ours = _ours_from(_hf_model(), tmp_path)
    fresh = lambda: read_safetensors(tmp_path)  # noqa: E731
    state = fresh()
    del state["model.layers.1.block_sparse_moe.output_linear.weight"]
    with pytest.raises(KeyError, match="never loaded"):
        load_state(ours, state, family="granitemoe")
    state = fresh()
    state["model.norm.weight"] = torch.zeros(3)
    with pytest.raises(ValueError, match="shape"):
        load_state(ours, state, family="granitemoe")
    state = fresh()
    state["model.layers.0.block_sparse_moe.mystery.weight"] = torch.zeros(1)
    with pytest.raises(KeyError, match="no mapping"):
        load_state(ours, state, family="granitemoe")
    with pytest.raises(ValueError, match="twice"):         # the same tensor supplied twice must not be silently accepted
        load_state(ours, list(fresh().items()) + [("model.norm.weight", fresh()["model.norm.weight"])], family="granitemoe")


def test_a_stored_lm_head_must_equal_the_embedding_when_tied(tmp_path):
    """Granite's checkpoint stores `lm_head.weight` although the embeddings are tied. It is checked, not loaded."""
    ours = _ours_from(_hf_model(tie=True), tmp_path)
    state = read_safetensors(tmp_path)
    emb = state["model.embed_tokens.weight"]
    load_state(ours, state | {"lm_head.weight": emb.clone()}, family="granitemoe")          # equal: accepted
    with pytest.raises(ValueError, match="lm_head"):
        load_state(ours, state | {"lm_head.weight": emb + 1.0}, family="granitemoe")
    with pytest.raises(ValueError, match="lm_head"):
        load_state(ours, state | {"lm_head.weight": emb[:-1].clone()}, family="granitemoe")
    assert ours.lm_head.weight is ours.embedding.weight


def test_untied_model_loads_its_own_head(tmp_path):
    hf = _hf_model(tie=False)
    ours = _ours_from(hf, tmp_path)
    assert ours.lm_head.weight is not ours.embedding.weight
    assert torch.equal(ours.lm_head.weight, hf.lm_head.weight)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_streaming_loader_gives_the_same_weights_as_reading_the_whole_file(tmp_path, dtype, monkeypatch):
    hf = _hf_model()
    hf.save_pretrained(tmp_path)
    tok = _write_tokenizer(tmp_path)
    reference = _build(tmp_path).to(dtype)                  # whole file read, fp32 model, converted afterwards (the old order)
    monkeypatch.setattr(hf_import, "read_safetensors", lambda *a, **k: pytest.fail("the loader must not read the whole file"))
    streamed, tokenizer = load_qwen3(tmp_path, dtype=dtype, max_seq_len=128)
    assert isinstance(tokenizer, HFTokenizer) and tok.exists()
    a, b = reference.state_dict(), streamed.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].dtype == b[k].dtype == dtype and torch.equal(a[k], b[k]), k
    assert not streamed.training
    assert torch.get_default_dtype() == torch.float32       # the loader restores the process-wide default


def test_the_file_is_read_one_tensor_at_a_time(tmp_path):
    _hf_model().save_pretrained(tmp_path)
    stream = iter_safetensors(tmp_path)
    assert iter(stream) is stream                           # a generator, not a dict
    name, tensor = next(stream)
    assert isinstance(name, str) and isinstance(tensor, torch.Tensor)
    assert {n for n, _ in iter_safetensors(tmp_path)} == set(read_safetensors(tmp_path))
    with pytest.raises(FileNotFoundError):
        list(iter_safetensors(tmp_path / "nowhere"))


def _write_tokenizer(path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["hello world"] * 20, trainers.BpeTrainer(
        vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(path / "tokenizer.json"))
    return path / "tokenizer.json"


def test_load_qwen3_still_refuses_an_unsupported_family(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_granite_json(model_type="mixtral")))
    with pytest.raises(ValueError, match="model_type"):
        load_qwen3(tmp_path)
