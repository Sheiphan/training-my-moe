"""Weight-only and KV-cache quantization, from scratch (inference spec task 16, Requirement 8; journal 061, math doc 061).

**What it does.** A weight matrix `W` of shape `(out, in)` is cut along `in` into groups of `g` values. Each group gets one
scale `s = max|w| / q_max` and each value is stored as the integer `round(w / s)` clamped to `[-q_max, q_max]`, with
`q_max = 127` (int8) or `7` (int4). Reading a weight back is `q * s`. Because the largest value of a group maps to `+-q_max`
exactly, nothing is clipped, and rounding to the nearest integer gives

    |w - q*s| <= s / 2      for every weight   (half a quantization step).

int4 packs two values into one byte, so a 4-bit weight costs half a byte plus its share of the group's scale.

**What it does not do (stated here because Requirement 8.5 asks for it).** `QuantLinear.forward` is *dequantize-then-matmul*:
it rebuilds the full-precision weight and calls the ordinary `F.linear`. That makes the model **smaller in memory** but
reads the full-precision weight at matmul time, so on a device where the dequantize is not fused into the matmul it does not
reduce the bytes the matmul moves, and can be slower. A fused low-precision kernel is a `[GPU]` stretch this repo does not
have. Every speed figure the experiment reports says so.

**Which layers.** Converted: the attention projections (GQA `w_q w_k w_v w_o`; MLA `w_dkv w_uk w_uv w_qr w_kr w_q w_o`), the
expert FFN weights of routed and shared experts and of dense FFN layers (`w_gate w_up w_down`, `w_1 w_2`), and the LM head.
Never converted: norms (they are not `nn.Linear`), the token embedding, the **router** (`router.gate`: its top-k choice flips
when a logit moves by a little, and a flipped choice sends a token to different experts), and the MTP heads (not asked for,
tiny, and they predict from the trunk's state). `quantize_model` returns a report naming every `nn.Linear` it left alone
and why.

**Why the weight is a property.** `MoELayer`'s batched dispatch stacks `expert.w_gate.weight` across the active experts. A
`QuantLinear` exposes `.weight` as the dequantized matrix, so that code path, `forward_with_trace` and anything else that
reads `.weight` work unchanged. Nothing in `model/` knows quantization exists, so with it off every path is the old one.

**KV cache (int8).** `quantize_rows_int8` stores one int8 per element and one fp16 scale per row (per token and head for
keys and values, per token for MLA's latent). The paged cache uses it behind `kv_quant="int8"`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

QMAX = {8: 127, 4: 7}                      # symmetric: the codes -q_max..q_max are used, -q_max-1 is not

# nn.Linear leaves converted, by attribute name. Anything not listed stays full precision.
QUANT_LEAVES = frozenset({
    "w_q", "w_k", "w_v", "w_o",                          # GQA attention
    "w_dkv", "w_uk", "w_uv", "w_qr", "w_kr",             # MLA (w_q and w_o as above)
    "w_gate", "w_up", "w_down", "w_1", "w_2",            # expert, shared-expert and dense FFN weights
    "lm_head",
})
KEPT_PREFIXES = ("mtp_heads",)                           # whole subtrees that are never converted


# ---- the arithmetic ---------------------------------------------------------------------------------------------

def quantize_weight(w: torch.Tensor, bits: int, group_size: int | None = None,
                    scale_dtype: torch.dtype = torch.float16) -> tuple[torch.Tensor, torch.Tensor]:
    """`w` `(out, in)` -> `(codes, scales)`. `codes` is int8 `(out, in)` holding values in `[-q_max, q_max]` (not yet packed);
    `scales` is `(out, in // group_size)` in `scale_dtype`. `group_size=None` means one group per row (per-channel).

    The codes are computed from the scale **as stored** (after rounding it to `scale_dtype`), so the half-step bound holds for the
    scale the dequantizer will actually use. A group whose values are all zero gets scale 1 (its codes are all 0)."""
    if bits not in QMAX:
        raise ValueError(f"bits must be 8 or 4, got {bits}")
    if w.ndim != 2:
        raise ValueError(f"expected a (out, in) matrix, got shape {tuple(w.shape)}")
    out, n_in = w.shape
    g = n_in if group_size is None else group_size
    if g < 1 or n_in % g != 0:
        raise ValueError(f"group_size {g} must divide in_features {n_in}")
    qmax = QMAX[bits]
    grouped = w.detach().float().reshape(out, n_in // g, g)
    amax = grouped.abs().amax(dim=-1)
    scale = (amax / qmax).to(scale_dtype)
    scale = torch.where(scale.float() > 0, scale, torch.ones_like(scale))        # all-zero group, or a scale that underflowed
    if not torch.isfinite(scale.float()).all():
        raise ValueError(f"a group's scale does not fit in {scale_dtype} (weights too large for that scale dtype)")
    codes = torch.round(grouped / scale.float()[..., None]).clamp(-qmax, qmax).to(torch.int8)
    return codes.reshape(out, n_in), scale


def dequantize_weight(codes: torch.Tensor, scale: torch.Tensor, group_size: int | None = None) -> torch.Tensor:
    """The inverse of `quantize_weight`, in float32: `codes * scale` per group."""
    out, n_in = codes.shape
    g = n_in if group_size is None else group_size
    return (codes.float().reshape(out, n_in // g, g) * scale.float()[..., None]).reshape(out, n_in)


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    """Two int4 values per byte: element `2j` in the low nibble, `2j + 1` in the high nibble, each stored as `code + 8`
    (so `-8..7` becomes `0..15`). The last dimension must be even."""
    if codes.shape[-1] % 2 != 0:
        raise ValueError("the last dimension must be even to pack int4 pairs")
    if codes.min() < -8 or codes.max() > 7:
        raise ValueError("int4 codes must lie in [-8, 7]")
    u = (codes.to(torch.int16) + 8).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = (packed >> 4).to(torch.int16) - 8
    return torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).to(torch.int8)


def quantize_rows_int8(x: torch.Tensor, scale_dtype: torch.dtype = torch.float16) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row int8 over the last dimension, for the KV cache: `x (..., d)` -> `(codes int8 (..., d), scale (...))`.
    Same rule as `quantize_weight` with `q_max = 127` and one group per row."""
    xf = x.detach().float()
    scale = (xf.abs().amax(dim=-1) / QMAX[8]).to(scale_dtype)
    scale = torch.where(scale.float() > 0, scale, torch.ones_like(scale))
    codes = torch.round(xf / scale.float()[..., None]).clamp(-QMAX[8], QMAX[8]).to(torch.int8)
    return codes, scale


def dequantize_rows_int8(codes: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return (codes.float() * scale.float()[..., None]).to(dtype)


# ---- the layer --------------------------------------------------------------------------------------------------

class QuantLinear(nn.Module):
    """A bias-free `nn.Linear` whose weight is stored as int8 codes (or packed int4) plus per-group scales.

    `weight` is the dequantized `(out, in)` float32 matrix, built on each access. `forward` is dequantize-then-matmul."""

    def __init__(self, codes: torch.Tensor, scale: torch.Tensor, bits: int, group_size: int | None, in_features: int):
        super().__init__()
        self.bits, self.in_features, self.out_features = bits, in_features, codes.shape[0]
        self.group_size = in_features if group_size is None else group_size
        self.register_buffer("qweight", pack_int4(codes) if bits == 4 else codes.to(torch.int8))
        self.register_buffer("scale", scale)

    @classmethod
    def from_linear(cls, linear: nn.Linear, bits: int, group_size: int | None = 64,
                    scale_dtype: torch.dtype = torch.float16) -> "QuantLinear":
        if linear.bias is not None:
            raise ValueError("QuantLinear has no bias; this model's linears have none")
        codes, scale = quantize_weight(linear.weight.data, bits, group_size, scale_dtype)
        return cls(codes, scale, bits, group_size, linear.in_features)

    @property
    def codes(self) -> torch.Tensor:
        return unpack_int4(self.qweight) if self.bits == 4 else self.qweight

    @property
    def weight(self) -> torch.Tensor:
        return dequantize_weight(self.codes, self.scale, self.group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype))

    @property
    def nbytes(self) -> int:
        return self.qweight.numel() * self.qweight.element_size() + self.scale.numel() * self.scale.element_size()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, int{self.bits}, group={self.group_size}"


# ---- the converter ----------------------------------------------------------------------------------------------

@dataclass
class QuantReport:
    bits: int
    group_size: int | None
    converted: list[str] = field(default_factory=list)
    kept: list[tuple[str, str]] = field(default_factory=list)       # (name of an nn.Linear left alone, why)
    bytes_before: int = 0
    bytes_after: int = 0

    @property
    def ratio(self) -> float:
        return self.bytes_before / self.bytes_after


def model_bytes(model: nn.Module) -> int:
    """Bytes of every parameter and buffer, counting a tensor shared by two names (tied weights) once."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        key = (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), t.dtype)
        if key not in seen:
            seen.add(key)
            total += t.numel() * t.element_size()
    return total


def _why_kept(name: str, leaf: str) -> str:
    if name.startswith(KEPT_PREFIXES):
        return "MTP head: not quantized"
    if leaf == "gate":
        return "router: its top-k choice is sensitive to small logit changes"
    return "not in the allow-list"


def quantize_model(model: nn.Module, bits: int, group_size: int | None = 64, *, scale_dtype: torch.dtype = torch.float16,
                   inplace: bool = False) -> tuple[nn.Module, QuantReport]:
    """Swap every allow-listed `nn.Linear` of `model` for a `QuantLinear`. Returns `(model, report)`.

    `inplace=False` converts a deep copy (the original is untouched). `inplace=True` replaces modules one at a time, so the
    peak memory is the model plus one layer rather than two models. A layer whose `in_features` is not a multiple of
    `group_size` is an error naming it (there is no silent fallback to a different group size)."""
    report = QuantReport(bits=bits, group_size=group_size, bytes_before=model_bytes(model))
    target = model if inplace else copy.deepcopy(model)
    for parent_name, parent in list(target.named_modules()):
        for leaf, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            name = f"{parent_name}.{leaf}" if parent_name else leaf
            if leaf not in QUANT_LEAVES or name.startswith(KEPT_PREFIXES):
                report.kept.append((name, _why_kept(name, leaf)))
                continue
            g = child.in_features if group_size is None else group_size
            if child.in_features % g != 0:
                raise ValueError(f"{name}: in_features {child.in_features} is not a multiple of group_size {g}")
            setattr(parent, leaf, QuantLinear.from_linear(child, bits, group_size, scale_dtype))
            report.converted.append(name)
    report.bytes_after = model_bytes(target)
    return target, report


def count_quantized(model: nn.Module) -> int:
    return sum(isinstance(m, QuantLinear) for m in model.modules())


# ---- what the formats cost, by arithmetic -------------------------------------------------------------------------

def bytes_per_weight(bits: int | None, group_size: int | None, in_features: int, scale_bytes: int = 2) -> float:
    """Stored bytes per weight: `bits / 8` for the codes plus one scale per group, shared by the group's values.
    `bits=None` is an unquantized weight and `scale_bytes` then is its element size (4 for fp32, 2 for bf16)."""
    if bits is None:
        return float(scale_bytes)
    g = in_features if group_size is None else group_size
    return bits / 8 + scale_bytes / g


def kv_bytes_per_token_per_layer(n_kv_heads: int, head_dim: int, kv_quant: str, dtype_bytes: int) -> float:
    """Keys plus values of one token in one GQA layer. int8 stores one byte per element and one fp16 scale per (token, head)."""
    if kv_quant == "none":
        return 2 * n_kv_heads * head_dim * dtype_bytes
    if kv_quant == "int8":
        return 2 * n_kv_heads * (head_dim * 1 + 2)
    raise ValueError(f"kv_quant must be 'none' or 'int8', got {kv_quant!r}")


def first_divergence(reference: list[int], other: list[int]) -> int | None:
    """Index of the first position at which two greedy continuations differ, or `None` if they agree on their common length.
    Once one token differs the two sequences condition on different text, so only this first index is meaningful."""
    for i, (a, b) in enumerate(zip(reference, other)):
        if a != b:
            return i
    return None
