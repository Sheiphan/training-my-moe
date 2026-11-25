"""The pieces of `scripts/bench_batch.py` the sweep's conclusions depend on (inference spec task 8)."""
import torch

from qwenmoe.config import ModelConfig
from qwenmoe.infer.batch import generate_batch
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.tokenizer.char import CharTokenizer
from scripts.bench_batch import Prepared, timed

TOK = CharTokenizer()
TOK.train("abcdefghijklmnopqrstuvwxyz ")


def tiny():
    torch.manual_seed(0)
    return QwenMoEModel(ModelConfig(vocab_size=TOK.vocab_size, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=32,
                                    max_seq_len=64, n_routed_experts=4, top_k=2, n_shared_experts=1)).eval()


def test_prepared_returns_exactly_the_requested_ids_and_decodes_through_the_inner_tokenizer():
    ids = [[1, 2, 3], [4, 5, 6, 7, 8]]
    shim = Prepared(TOK, ids)
    assert shim.encode("0") == [1, 2, 3] and shim.encode("1") == [4, 5, 6, 7, 8]
    assert shim.decode([1, 2, 3]) == TOK.decode([1, 2, 3])
    shim.encode("0").append(99)                          # a caller mutating the result must not corrupt the prepared prompt
    assert shim.encode("0") == [1, 2, 3]


def test_the_benchmark_controls_prompt_lengths_so_the_waste_it_reports_is_the_formula():
    ids = [[1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 7, 8, 9]]
    N = 4
    _, st = generate_batch(tiny(), Prepared(TOK, ids), ["0", "1", "2"], max_new_tokens=N, temperature=0, return_stats=True)
    W, mean = 9, sum(map(len, ids)) / 3
    assert st.prefill_width == W
    assert abs(st.waste_fraction - (W - mean) / (W + N - 1)) < 1e-12


def test_timed_returns_the_result_and_a_positive_duration():
    t, out = timed(lambda: 7, "cpu")
    assert out == 7 and t >= 0
