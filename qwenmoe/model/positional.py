"""Positional-encoding strategies: RoPE (default), NoPE, and ALiBi.

Each strategy exposes the same two hooks so `Attention` (task 4) can treat
them uniformly:
  - `apply(q, k, positions) -> (q, k)`: a q/k rotation (RoPE) or a no-op
    (NoPE, ALiBi).
  - `attention_bias(seq_len) -> Tensor | None`: an additive bias for the
    raw attention scores (ALiBi only; `None` for RoPE/NoPE).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _Float32Buffers(nn.Module):
    """A module whose position buffers stay float32 when the model is converted to half precision.

    `model.to(torch.bfloat16)` casts every floating buffer, and a constant rounded to bf16 (8 significand bits) is off by up to
    0.4%. For RoPE that means attention uses frequencies slightly different from the ones the weights were trained with (the
    angle error between a query and a key grows with their distance); ALiBi's slopes are altered the same way. Measured on
    Qwen3-1.7B the effect on perplexity is small (journal 065), but it is not the model's arithmetic, and the weights are what half
    precision is meant to shrink. The value is recomputed from its formula: casting the rounded buffer back would keep the error."""

    def _fresh_buffers(self) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        for name, fresh in self._fresh_buffers().items():
            current = getattr(self, name)
            if current.dtype in (torch.bfloat16, torch.float16):
                setattr(self, name, fresh.to(current.device))
        return self


class RotaryEmbedding(_Float32Buffers):
    """RoPE (Su et al. 2021 / RoFormer) via the "rotate-half" formulation
    used by Llama/Qwen-style models (Requirement 1.3)."""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim, self.theta = head_dim, theta
        self.register_buffer("inv_freq", self._fresh_buffers()["inv_freq"], persistent=False)

    def _fresh_buffers(self) -> dict[str, torch.Tensor]:
        exponent = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device="cpu") / self.head_dim
        return {"inv_freq": 1.0 / (self.theta ** exponent)}

    def _angles(self, positions: torch.Tensor) -> torch.Tensor:
        """(seq_len, head_dim) rotation angles -- shared by `apply_to_qk`
        and `positional_trace` so there's one computation to keep in sync.

        `positions` may also be `(batch, seq_len)` -- one position per token
        *per row*, which a batch of different-length prompts needs (inference
        spec task 6) -- giving `(batch, seq_len, head_dim)`. The 1-D branch is
        the original code, untouched."""
        positions = positions.to(device=self.inv_freq.device, dtype=torch.float32)
        if positions.ndim == 1:
            freqs = torch.outer(positions, self.inv_freq)  # (seq_len, head_dim/2)
        else:
            freqs = positions[..., None] * self.inv_freq   # (batch, seq_len, head_dim/2)
        return torch.cat((freqs, freqs), dim=-1)

    def apply_to_qk(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q, k: (..., seq_len, head_dim); positions: (seq_len,) token indices,
        or (batch, seq_len) for per-row positions (then q, k are
        `(batch, heads, seq_len, head_dim)` and cos/sin gain a head axis)."""
        emb = self._angles(positions).to(q.device)
        cos = emb.cos().to(q.dtype)
        sin = emb.sin().to(q.dtype)
        if positions.ndim == 2:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)  # (batch, 1, seq_len, head_dim)
        q_rot = q * cos + _rotate_half(q) * sin
        k_rot = k * cos + _rotate_half(k) * sin
        return q_rot, k_rot

    def attention_bias(self, seq_len: int) -> torch.Tensor | None:
        return None

    def attention_bias_positions(
        self, q_positions: torch.Tensor, k_positions: torch.Tensor
    ) -> torch.Tensor | None:
        return None

    def positional_trace(self, positions: torch.Tensor) -> torch.Tensor:
        """The raw rotation angles `apply_to_qk` derives cos/sin from, for
        the embedding/positional-encoding scene to animate the RoPE
        rotation step (Requirement 7.2)."""
        return self._angles(positions)


class NoPositional(nn.Module):
    """No positional embedding: relies purely on causal masking (Requirement 12.1)."""

    def apply_to_qk(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return q, k

    def attention_bias(self, seq_len: int) -> torch.Tensor | None:
        return None

    def attention_bias_positions(
        self, q_positions: torch.Tensor, k_positions: torch.Tensor
    ) -> torch.Tensor | None:
        return None

    def positional_trace(self, positions: torch.Tensor) -> torch.Tensor | None:
        return None


class AlibiBias(_Float32Buffers):
    """ALiBi (Press et al. 2021): a fixed linear-slope bias added to raw
    attention scores instead of rotating q/k (Requirement 12.1)."""

    def __init__(self, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.register_buffer("slopes", self._fresh_buffers()["slopes"], persistent=False)

    def _fresh_buffers(self) -> dict[str, torch.Tensor]:
        return {"slopes": torch.tensor(_alibi_slopes(self.n_heads), dtype=torch.float32, device="cpu")}

    def apply_to_qk(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return q, k

    def attention_bias(self, seq_len: int) -> torch.Tensor:
        """(n_heads, seq_len, seq_len) bias to add to attention scores
        before the softmax: more negative the further back a key is."""
        positions = torch.arange(seq_len, device=self.slopes.device)
        return self.attention_bias_positions(positions, positions)

    def attention_bias_positions(
        self, q_positions: torch.Tensor, k_positions: torch.Tensor
    ) -> torch.Tensor:
        """`(n_heads, len(q_positions), len(k_positions))` ALiBi bias for
        queries and keys at *arbitrary* absolute positions -- the KV-cache
        path (moe-modernization Requirement 8) needs this because an
        incremental decode step has one query at position `N-1` and `N`
        cached keys, not a square `seq_len × seq_len` block. Entry
        `[h, i, j] = (k_positions[j] - q_positions[i]) · slope[h]` (more
        negative the further a key is *before* the query); with
        `q_positions == k_positions == arange(seq_len)` this reduces exactly
        to the old square `[h, i, j] = (j - i) · slope[h]`.

        With *2-D* positions (`q_positions` `(batch, Sq)`, `k_positions`
        `(batch, Sk)`; inference spec task 6) the result is
        `(batch, n_heads, Sq, Sk)`: each row's bias uses that row's own
        positions, so a left-padded row sees the same distances as it would
        unpadded."""
        q = q_positions.to(device=self.slopes.device, dtype=torch.float32)
        k = k_positions.to(device=self.slopes.device, dtype=torch.float32)
        if q.ndim == 2:
            distance = k[:, None, :] - q[:, :, None]  # (batch, Sq, Sk)
            return distance[:, None, :, :] * self.slopes[None, :, None, None]
        distance = k[None, :] - q[:, None]  # [i, j] = k_pos_j - q_pos_i
        return distance[None, :, :] * self.slopes[:, None, None]

    def positional_trace(self, positions: torch.Tensor) -> torch.Tensor:
        """Same bias `attention_bias` adds to scores -- captured here too
        so the embedding/positional-encoding scene has a uniform field to
        read regardless of `positional_scheme` (Requirement 7.2)."""
        return self.attention_bias(positions.shape[0])


def _alibi_slopes(n_heads: int) -> list[float]:
    """Standard ALiBi geometric-sequence slopes (Press et al. 2021)."""

    def _slopes_for_power_of_2(n: int) -> list[float]:
        start = 2.0 ** (-8.0 / n)
        return [start ** (i + 1) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return _slopes_for_power_of_2(n_heads)
    closest_pow2 = 2 ** math.floor(math.log2(n_heads))
    base = _slopes_for_power_of_2(closest_pow2)
    extra = _slopes_for_power_of_2(2 * closest_pow2)[0::2][: n_heads - closest_pow2]
    return base + extra

if __name__ == "__main__":
    # RoPE demo
    head_dim = 8
    rope = RotaryEmbedding(head_dim)
    positions = torch.arange(4)
    angles = rope.positional_trace(positions)
    print(f"RoPE angles shape: {angles.shape}")
    q = torch.randn(1, positions.shape[0], head_dim)
    k = torch.randn(1, positions.shape[0], head_dim)
    q_rot, k_rot = rope.apply_to_qk(q, k, positions)
    print(f"q_rot shape: {q_rot.shape}, k_rot shape: {k_rot.shape}")