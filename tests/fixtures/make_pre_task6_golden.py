"""Records the forward outputs of `QwenMoEModel` as they were *before* inference task 6
(per-row positions / padding masks) touched `positional.py`, `attention.py`, `block.py`
and `transformer.py`. `tests/test_per_row_positions.py` compares the current code with
this file using `torch.equal`, which is what "a new optional argument, absent, changes
nothing" means.

Run once, on the code as it was before the change:
    uv run python tests/fixtures/make_pre_task6_golden.py

The file records the torch version and device. Bit-equality between different torch
builds or CPUs is not guaranteed, so the test is strict only when they match this record.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from qwenmoe.config import ModelConfig  # noqa: E402
from qwenmoe.model.attention import build_document_mask  # noqa: E402
from qwenmoe.model.kv_cache import build_kv_cache  # noqa: E402
from qwenmoe.model.transformer import QwenMoEModel  # noqa: E402

GOLDEN = Path(__file__).with_name("pre_task6_forward_golden.pt")

BASE = dict(vocab_size=40, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=48,
            n_routed_experts=4, n_shared_experts=1, top_k=2, max_seq_len=32)

# name -> config overrides. MLA runs its own decoupled RoPE, so its scheme is fixed.
VARIANTS = {
    "gqa_rope": dict(),
    "gqa_nope": dict(positional_scheme="nope"),
    "gqa_alibi": dict(positional_scheme="alibi"),
    "gqa_rope_qknorm_sigmoid": dict(qk_norm=True, router_scoring="sigmoid"),
    "mla": dict(attention_variant="mla", mla_latent_dim=12),
}


def build(name: str) -> QwenMoEModel:
    torch.manual_seed(0)
    model = QwenMoEModel(ModelConfig(**{**BASE, **VARIANTS[name]}))
    return model.eval()


def cases(name: str) -> dict[str, torch.Tensor]:
    """Every output the pre-change model gives for `name`, keyed by what was run."""
    model = build(name)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 40, (2, 9), generator=g)
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        out["full"] = model(ids)[0]
        seg = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 2], [0, 0, 1, 1, 1, 1, 1, 1, 1]])
        out["document_masked"] = model(ids, segment_ids=seg)[0]
        caches = build_kv_cache(model)
        pre = model(ids[:, :6], kv_caches=caches)[0]
        steps = [pre]
        for i in range(6, 9):
            steps.append(model(ids[:, i : i + 1], kv_caches=caches, position_offset=i)[0])
        out["cached_prefill"] = pre
        out["cached_steps"] = torch.cat(steps, dim=1)
        out["offset_forward"] = model(ids[:, :4], position_offset=3)[0]
    return out


if __name__ == "__main__":
    record = {
        "torch": torch.__version__,
        "device": "cpu",
        "cases": {n: cases(n) for n in VARIANTS},
    }
    torch.save(record, GOLDEN)
    print(f"wrote {GOLDEN} (torch {torch.__version__}); cases: {', '.join(VARIANTS)}")
