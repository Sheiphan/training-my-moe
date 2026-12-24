"""One decoder layer: pre-norm attention + pre-norm MoE, each wrapped in a
residual connection (Requirement 1.4).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from qwenmoe.config import ModelConfig
from qwenmoe.model.attention import build_attention
from qwenmoe.model.moe import MoELayer, build_expert
from qwenmoe.model.rmsnorm import RMSNorm
from qwenmoe.model.trace import LayerTrace


class TransformerBlock(nn.Module):
    """`x = x + Attn(RMSNorm(x))`, then `x = x + MoE(RMSNorm(x))`. Norm is
    applied *before* each sublayer (pre-norm) rather than after, per
    Requirement 1.4 and the Llama/Qwen convention — see the journal entry
    for why this is more stable to train than the original post-norm
    Transformer.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = build_attention(config)
        self.moe_norm = RMSNorm(config.d_model)
        # inference task 26: each branch is multiplied by this before it joins the residual stream. 1.0 (the default) skips the
        # multiplication, so the default path is the same arithmetic as before.
        self.residual_multiplier = config.residual_multiplier
        if config.ffn_type == "dense":
            # Inference spec task 8a: a pretrained dense model's FFN. `moe` is None, so a dense
            # block has no `moe.*` entries in its state dict; the default path below is untouched.
            self.moe = None
            self.dense_ffn = build_expert(config)
        else:
            self.moe = MoELayer(config)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, kv_cache=None, document_mask=None,
        attn_mask=None, token_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out = self.attn(
            self.attn_norm(x), positions, kv_cache=kv_cache, document_mask=document_mask,
            attn_mask=attn_mask,
        )
        x = x + (attn_out if self.residual_multiplier == 1.0 else attn_out * self.residual_multiplier)
        if self.moe is None:                       # dense FFN: per-token, so padding needs no routing mask
            moe_out, aux_loss = self.dense_ffn(self.moe_norm(x)), None
        else:
            moe_out, aux_loss = self.moe(self.moe_norm(x), token_mask=token_mask)
        x = x + (moe_out if self.residual_multiplier == 1.0 else moe_out * self.residual_multiplier)
        return x, aux_loss

    def forward_with_trace(
        self, x: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, LayerTrace]:
        """Same computation as `forward`, additionally assembling a
        `LayerTrace` from its attention/MoE sub-layers (Requirement 7.1).
        Exempt for `ffn_type="dense"`: the trace records MoE routing, which a dense block lacks.
        """
        if self.moe is None:
            raise NotImplementedError("forward_with_trace records MoE routing; a dense FFN block has none")
        attn_out, attn_trace = self.attn.forward_with_trace(self.attn_norm(x), positions)
        x = x + (attn_out if self.residual_multiplier == 1.0 else attn_out * self.residual_multiplier)
        moe_out, aux_loss, moe_trace = self.moe.forward_with_trace(self.moe_norm(x))
        x = x + (moe_out if self.residual_multiplier == 1.0 else moe_out * self.residual_multiplier)

        layer_trace = LayerTrace(
            attn_output=attn_out.squeeze(0),
            moe_output=moe_out.squeeze(0),
            **attn_trace,
            **moe_trace,
        )
        return x, aux_loss, layer_trace
