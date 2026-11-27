"""The precision a model runs in at inference (journal 065).

One flag, `--dtype`, shared by `serve.py` and the benchmarks. The default is `float32`, which is what every measurement
before journal 065 used. `bfloat16` stores the weights and runs the matmuls in half precision. Two things stay float32 in
both, on purpose: the position buffers (`positional._Float32Buffers`) and the sampling arithmetic
(`generate.filtered_probs`, `draw_from_cdf`).

`float16` is not offered: it overflows above 65,504, which an unnormalised attention or logit value can exceed, and the GPUs
this study rents have bfloat16.
"""
from __future__ import annotations

import argparse

import torch

DTYPES: dict[str, torch.dtype] = {"float32": torch.float32, "bfloat16": torch.bfloat16}
BYTES_PER_ELEMENT = {name: torch.finfo(dt).bits // 8 for name, dt in DTYPES.items()}


def add_dtype_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dtype", choices=list(DTYPES), default="float32",
                        help="precision of the weights and matmuls (positions and sampling stay float32)")


def to_inference(model: torch.nn.Module, device: str, dtype: str = "float32") -> torch.nn.Module:
    """`model` on `device` in `dtype`, in eval mode. Integer buffers (quantized weights) are not touched by a dtype move."""
    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {list(DTYPES)}, got {dtype!r}")
    return model.to(device=device, dtype=DTYPES[dtype]).eval()


def position_buffers_are_float32(model: torch.nn.Module) -> bool:
    """True if every RoPE / ALiBi position buffer of `model` is float32, whatever the weights are (journal 065)."""
    from qwenmoe.model.positional import AlibiBias, RotaryEmbedding

    buffers = [m.inv_freq for m in model.modules() if isinstance(m, RotaryEmbedding)]
    buffers += [m.slopes for m in model.modules() if isinstance(m, AlibiBias)]
    return all(b.dtype == torch.float32 for b in buffers)
