"""Full decoder-only model: embedding lookup, stacked `TransformerBlock`s,
a final norm, and a (optionally tied) LM head (Requirement 1.1, 1.2, 1.7).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwenmoe.config import ModelConfig
from qwenmoe.model.attention import build_document_mask
from qwenmoe.model.block import TransformerBlock
from qwenmoe.model.mtp import MTPHead
from qwenmoe.model.rmsnorm import RMSNorm
from qwenmoe.model.trace import LayerTrace, TraceBundle

# Names of the residual-path *output* projections -- the linears that write
# a block's contribution back into the residual stream. Their init std is
# additionally divided by sqrt(2 * n_layers) (moe-modernization Requirement
# 9.2, the GPT-2/Llama residual-scaling rule -- see journal entry 023).
# `w_o`: Attention / MLAAttention output projection; `w_down`: SwiGLU/GEGLU
# expert down-projection; `w_2`: plain-GELU expert down-projection.
_RESIDUAL_PROJ_SUFFIXES = ("w_o.weight", "w_down.weight", "w_2.weight")


def _trunc_normal_(tensor: torch.Tensor, std: float) -> None:
    """Truncated-normal init at the given std, clipped at +/-2 std (the
    GPT-2/T5 convention). In place."""
    nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)


class QwenMoEModel(nn.Module):
    """`forward(input_ids, targets=None) -> (logits, extras)`.

    `extras["aux_loss"]` is the mean (not sum) of every block's MoE
    auxiliary loss, so its scale stays comparable across configs with a
    different `n_layers`; it's `None` only if every block's balancer
    produced no loss to report.

    `extras` additionally carries `"mtp_loss"` (mean cross-entropy across
    the Multi-Token-Prediction heads) and `"mtp_losses"` (the per-head
    list) -- but only when `ModelConfig.mtp_depth > 0` **and** the model is
    in training mode **and** `targets` was passed (the trainer passes it).
    Inference, eval, or `mtp_depth == 0` all return exactly the pre-spec
    `(logits, {"aux_loss": ...})`, so `generate()` and every other caller
    are untouched (Requirement 6.2, 6.4).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        # inference task 26: scalars a pretrained Granite MoE multiplies in; 1.0 (default) skips the operation entirely.
        self.embedding_multiplier = config.embedding_multiplier
        self.logits_scaling = config.logits_scaling
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embedding.weight  # Requirement 1.7
        # Requirement 6.1/6.2: an empty ModuleList when mtp_depth == 0 --
        # zero extra parameters, nothing in state_dict, forward unchanged.
        self.mtp_heads = nn.ModuleList(MTPHead(config) for _ in range(config.mtp_depth))

        # Principled init (moe-modernization Requirement 9): truncated
        # normal at `init_std` for every linear + the embedding (replacing
        # PyTorch's default Kaiming-uniform on the linears), then a second
        # pass scaling the residual-path output projections down by
        # 1/sqrt(2 * n_layers). RMSNorm gains keep their all-ones init.
        self.apply(self._init_weights)
        residual_std = config.init_std / math.sqrt(2 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(_RESIDUAL_PROJ_SUFFIXES):
                _trunc_normal_(param, residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        """Called on every submodule by `self.apply`. A tied LM head
        (`lm_head.weight is embedding.weight`) is skipped here so it keeps
        exactly the embedding's init, not a second linear-style
        re-init (Requirement 9.3) -- harmless in practice since both use
        the same `init_std`, but explicit so the intent is unambiguous.
        """
        if isinstance(module, nn.Linear):
            if module is self.lm_head and self.config.tie_word_embeddings:
                return
            _trunc_normal_(module.weight, self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            _trunc_normal_(module.weight, self.config.init_std)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list | None = None,
        position_offset: int = 0,
        segment_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        """`kv_caches` / `position_offset` (moe-modernization Requirement 8,
        both inert defaults): `generate(use_kv_cache=True)` passes one cache
        per block plus the absolute position of `input_ids[:, 0]`, so an
        incremental decode step feeds a single token and its true position.
        With the defaults this is exactly the pre-spec forward.

        `segment_ids` (moe-modernization Requirement 10.2, `None` unless the
        trainer runs with `TrainConfig.document_masking`): a `(batch,
        seq_len)` integer document id per position. It is turned into one
        shared `(batch, 1, seq_len, seq_len)` additive mask here and handed
        to every block, so a token never attends across a packed-document
        boundary. `segment_ids=None` -> `document_mask=None` everywhere ->
        byte-identical to the pre-spec forward (Requirement 10.3).

        `positions` and `attn_mask` (inference spec task 6, both `None` by
        default, in which case this is exactly the forward above): a batch of
        prompts of different lengths, left-padded to one width, needs a
        position per token *per row* and a mask that hides the padding.
        `positions` is `(batch, seq_len)`; with it given, `position_offset`
        must stay 0 (it would be a second, conflicting source of positions).
        `attn_mask` is an additive `(batch, 1, seq_len, kv_len)` mask, see
        `build_padding_mask`; it composes with `segment_ids`' document mask.
        Not supported together with MTP training (`targets` and `mtp_depth >
        0`), whose heads index positions along one shared axis.

        `token_mask` (inference spec task 7, `None` by default): a `(batch,
        seq_len)` bool tensor, `False` = padding. Padded positions are kept out
        of the MoE routing in every layer (see `MoELayer.forward`); attention
        still needs `attn_mask` to keep real tokens from reading them.

        `return_hidden` (inference spec task 14, `False` by default): put the trunk's pre-final-norm hidden state,
        `(batch, seq_len, d_model)`, in `extras["trunk_hidden"]`. That is what an MTP head consumes, so an MTP
        *drafter* needs it for every position the forward computed. Off, `extras` is exactly what it was.
        """
        seq_len = input_ids.shape[1]
        if positions is None:
            positions = torch.arange(
                position_offset, position_offset + seq_len, device=input_ids.device
            )
        else:
            if position_offset != 0:
                raise ValueError("pass either `positions` or a non-zero `position_offset`, not both")
            if positions.shape != input_ids.shape:
                raise ValueError(
                    f"positions must have shape {tuple(input_ids.shape)} (batch, seq_len), "
                    f"got {tuple(positions.shape)}"
                )
            if self.mtp_heads and self.training and targets is not None:
                raise ValueError("per-row `positions` are not supported together with MTP training")
        document_mask = build_document_mask(segment_ids) if segment_ids is not None else None

        x = self.embedding(input_ids)
        if self.embedding_multiplier != 1.0:        # inference task 26 (Granite); 1.0 leaves the default path untouched
            x = x * self.embedding_multiplier
        aux_losses = []
        for i, block in enumerate(self.blocks):
            x, aux_loss = block(
                x,
                positions,
                kv_cache=kv_caches[i] if kv_caches else None,
                document_mask=document_mask,
                attn_mask=attn_mask,
                token_mask=token_mask,
            )
            if aux_loss is not None:
                aux_losses.append(aux_loss)

        trunk_hidden = x  # pre-final-norm residual stream -- MTP depth 1's input
        normed = self.final_norm(x)
        logits = self.lm_head(normed)
        if self.logits_scaling != 1.0:
            logits = logits / self.logits_scaling
        combined_aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        extras: dict = {"aux_loss": combined_aux_loss}
        if return_hidden:
            extras["trunk_hidden"] = trunk_hidden

        if self.mtp_heads and self.training and targets is not None:
            mtp_losses = self._mtp_losses(trunk_hidden, input_ids, targets, positions)
            if mtp_losses:
                extras["mtp_losses"] = mtp_losses
                extras["mtp_loss"] = torch.stack(mtp_losses).mean()

        return logits, extras

    def _mtp_losses(
        self,
        trunk_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        positions: torch.Tensor,
    ) -> list[torch.Tensor]:
        """One cross-entropy term per MTP head (Requirement 6.1). Head `k`
        (1-indexed) at position `i` fuses depth-`(k-1)`'s hidden state with
        `embedding(input_ids[i + k])` and predicts `targets[i + k]` (the
        token at offset `k + 1` from `i`). The heads form a causal chain --
        head `k + 1` consumes head `k`'s output hidden -- so head `k`
        genuinely predicts one step further than head `k - 1`.

        `input_ids[:, k:]` and `targets[:, k:]` do the left-shift; positions
        with no valid `i + k` target are simply not included (the usable
        length shrinks by one per depth). Losses are averaged, not summed,
        so `mtp_lambda` means the same thing regardless of `mtp_depth`.
        """
        seq_len = input_ids.shape[1]
        losses: list[torch.Tensor] = []
        hidden = trunk_hidden
        for depth, head in enumerate(self.mtp_heads, start=1):
            usable = seq_len - depth
            if usable < 1:
                break  # sequence too short to give this depth an (input, target) pair
            new_hidden = head(
                hidden[:, :usable, :],
                self.embedding(input_ids[:, depth : depth + usable]),
                positions[:usable],
            )
            depth_logits = self.lm_head(new_hidden).float()
            depth_target = targets[:, depth : depth + usable]
            losses.append(
                F.cross_entropy(
                    depth_logits.reshape(-1, depth_logits.size(-1)),
                    depth_target.reshape(-1),
                )
            )
            hidden = new_hidden
        return losses

    def forward_with_trace(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, TraceBundle]:
        """Requirement 7.1: the exact same computation as `forward`,
        additionally capturing every intermediate tensor a trace consumer
        might need into a `TraceBundle`. Only supports a single sequence
        at a time (`batch == 1`) since `TraceBundle`'s tensors are
        documented without a batch dimension -- this traces one real
        example prompt, never a training batch.
        """
        if input_ids.shape[0] != 1:
            raise ValueError(
                f"forward_with_trace only supports batch size 1, got {input_ids.shape[0]}"
            )
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, device=input_ids.device)

        embeddings = self.embedding(input_ids)
        if self.embedding_multiplier != 1.0:        # the traced "embeddings" are what the first block consumes
            embeddings = embeddings * self.embedding_multiplier
        x = embeddings
        layer_traces: list[LayerTrace] = []
        for block in self.blocks:
            x, _aux_loss, layer_trace = block.forward_with_trace(x, positions)
            layer_traces.append(layer_trace)

        final_norm_output = self.final_norm(x)
        logits = self.lm_head(final_norm_output)
        if self.logits_scaling != 1.0:
            logits = logits / self.logits_scaling
        probs = F.softmax(logits[0, -1], dim=-1)

        bundle = TraceBundle(
            token_ids=input_ids[0].tolist(),
            embeddings=embeddings.squeeze(0),
            layers=layer_traces,
            final_norm_output=final_norm_output.squeeze(0),
            logits=logits.squeeze(0),
            probs=probs,
        )
        return logits, bundle
