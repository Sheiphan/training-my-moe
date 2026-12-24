"""Dataclass configs for model, training, and data.

Single source of truth for every tunable knob (Requirement 3.1, 12.1-12.5) —
no hard-coded literals scattered through the model/training code, and no
YAML/JSON schema layer: presets are plain Python (see configs/presets.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4                # GQA; == n_heads means plain MHA
    d_ff: int = 512                    # per-expert SwiGLU intermediate size
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    top_k: int = 2
    max_seq_len: int = 256
    positional_scheme: Literal["rope", "nope", "alibi"] = "rope"
    activation: Literal["swiglu", "geglu", "gelu"] = "swiglu"
    moe_balancing: Literal["aux_loss", "loss_free"] = "aux_loss"
    attention_variant: Literal["gqa", "mla"] = "gqa"
    mla_latent_dim: int | None = None  # required if attention_variant == "mla"
    lora_rank: int | None = None       # set only for LoRA fine-tuning runs
    tie_word_embeddings: bool = True
    rope_theta: float = 10000.0

    # -- moe-modernization spec: routing (Requirement 4) --
    # Every field below defaults to the pre-spec behavior, so a config
    # written before this spec is bit-comparable to today.
    router_scoring: Literal["softmax", "sigmoid"] = "softmax"
    router_z_loss_weight: float = 0.0      # ST-MoE router logit penalty; 0 == off
    aux_loss_weight: float = 0.01          # was hard-coded in AuxLossBalancer
    seq_balance_loss_weight: float = 0.0   # DeepSeek-V3 loss-free complementary loss; 0 == off

    # -- attention (Requirement 7) --
    qk_norm: bool = False                  # per-head RMSNorm on q/k before RoPE

    # -- multi-token prediction (Requirement 6) --
    mtp_depth: int = 0                     # extra prediction heads; 0 == off
    mtp_lambda: float = 0.3               # weight on the averaged MTP loss

    # -- initialization (Requirement 9) --
    init_std: float = 0.02                # truncated-normal std for linears/embedding

    # -- inference spec, task 8a: running a real dense model through this code --
    # "moe" (default) is every model this project trains. "dense" replaces each block's MoE layer
    # with one plain SwiGLU FFN of width `d_ff`, which is what a pretrained dense model such as
    # Qwen3 has; it exists so the inference engine can be exercised on a real trained model.
    # Inference only: the trainer's expert-load logging and `forward_with_trace` assume an MoE.
    ffn_type: Literal["moe", "dense"] = "moe"

    # -- inference spec task 26: a real pretrained MoE (IBM Granite-3.0 MoE) --
    # Four scalars its architecture multiplies in. Each default is "off", so every model built from an
    # older config is bit-identical. Inference-only: the trainer never sets them.
    attention_scale: float | None = None   # multiplies q.k^T before the softmax; None = 1/sqrt(head_dim). GQA attention only
    embedding_multiplier: float = 1.0      # the embedding lookup is multiplied by this before the first block
    residual_multiplier: float = 1.0       # each block adds `branch_output * this` (attention and MoE branches both)
    logits_scaling: float = 1.0            # the logits are divided by this (a temperature baked into the model)

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_kv_heads < 1 or self.n_kv_heads > self.n_heads:
            raise ValueError(
                f"n_kv_heads ({self.n_kv_heads}) must be between 1 and n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.n_routed_experts < 1:
            raise ValueError(f"n_routed_experts must be >= 1, got {self.n_routed_experts}")
        if self.n_shared_experts < 0:
            raise ValueError(f"n_shared_experts must be >= 0, got {self.n_shared_experts}")
        if self.top_k < 1 or self.top_k > self.n_routed_experts:
            raise ValueError(
                f"top_k ({self.top_k}) must be between 1 and n_routed_experts "
                f"({self.n_routed_experts})"
            )
        if self.attention_variant == "mla" and self.mla_latent_dim is None:
            raise ValueError("mla_latent_dim is required when attention_variant == 'mla'")
        if self.mla_latent_dim is not None and self.mla_latent_dim < 1:
            raise ValueError(f"mla_latent_dim must be >= 1, got {self.mla_latent_dim}")
        if self.lora_rank is not None and self.lora_rank < 1:
            raise ValueError(f"lora_rank must be >= 1, got {self.lora_rank}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        if self.router_z_loss_weight < 0:
            raise ValueError(
                f"router_z_loss_weight must be >= 0, got {self.router_z_loss_weight}"
            )
        if self.aux_loss_weight < 0:
            raise ValueError(f"aux_loss_weight must be >= 0, got {self.aux_loss_weight}")
        if self.seq_balance_loss_weight < 0:
            raise ValueError(
                f"seq_balance_loss_weight must be >= 0, got {self.seq_balance_loss_weight}"
            )
        if self.mtp_depth < 0:
            raise ValueError(f"mtp_depth must be >= 0, got {self.mtp_depth}")
        if self.mtp_lambda < 0:
            raise ValueError(f"mtp_lambda must be >= 0, got {self.mtp_lambda}")
        if self.init_std <= 0:
            raise ValueError(f"init_std must be > 0, got {self.init_std}")
        if self.attention_scale is not None:
            if self.attention_scale <= 0:
                raise ValueError(f"attention_scale must be > 0 (or None), got {self.attention_scale}")
            if self.attention_variant != "gqa":
                raise ValueError("attention_scale is implemented for GQA attention only; MLA keeps its own scale")
        for name in ("embedding_multiplier", "residual_multiplier", "logits_scaling"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if self.mtp_depth > 0 and (self.embedding_multiplier != 1.0 or self.logits_scaling != 1.0):
            raise ValueError("embedding_multiplier / logits_scaling are not mirrored in the MTP heads; use mtp_depth=0")
        if self.ffn_type == "dense" and (
            self.n_routed_experts != 1 or self.top_k != 1 or self.n_shared_experts != 0
        ):
            raise ValueError(
                "ffn_type='dense' has no experts: set n_routed_experts=1, top_k=1 and "
                f"n_shared_experts=0 (got {self.n_routed_experts}, {self.top_k}, {self.n_shared_experts})"
            )


@dataclass
class TrainConfig:
    batch_size: int
    seq_len: int
    total_tokens: int          # scaling-law-derived budget (Requirement 11.2)
    lr: float = 3e-4
    warmup_steps: int = 200
    checkpoint_interval_steps: int = 500
    eval_interval_steps: int = 100
    max_eval_batches: int = 50          # cap so validation stays fast on a large val split
    log_interval_steps: int = 10       # console/JSON-lines logging cadence (Requirement 5.2)
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    seed: int = 1337
    # journal 042: TF32 for the fp32 matmuls CUDA leaves outside bf16
    # autocast. Ignored on mps/cpu. Off would mean true fp32 on an H100 --
    # ~50 TFLOP/s instead of ~400 -- so it defaults on and exists mainly so
    # a numerical-reproducibility run can turn it off.
    tf32: bool = True

    # -- moe-modernization spec --
    # Optimizer (Requirement 1). betas/weight_decay defaults are a
    # deliberate pure-win change from PyTorch's (0.9, 0.999) / 0.01.
    optimizer: Literal["adamw", "muon"] = "adamw"
    betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip_norm: float = 1.0
    muon_lr: float | None = None        # falls back to `lr` when None
    muon_momentum: float = 0.95

    # LR schedule (Requirement 2). min_lr_ratio 0.1 is a pure-win change
    # from the previous decay-to-exactly-zero cosine.
    lr_schedule: Literal["cosine", "wsd"] = "cosine"
    min_lr_ratio: float = 0.1
    decay_fraction: float = 0.2         # wsd only: fraction of steps spent decaying

    # Mixed precision + stability (Requirement 3)
    precision: Literal["fp32", "bf16"] = "fp32"
    z_loss_weight: float = 0.0          # output-logit logsumexp penalty; 0 == off

    # Data (Requirement 10)
    document_masking: bool = False

    # Gradient accumulation (moe-modernization follow-up, journal 038):
    # `grad_accum_steps` micro-batches of `batch_size` each are forward/backward'd
    # before a single optimizer.step(), simulating an effective batch of
    # `batch_size * grad_accum_steps` at the peak memory cost of just `batch_size`
    # -- the fix for comparing model sizes fairly when a bigger model's memory
    # footprint forces a smaller `batch_size` than a smaller model's run used.
    grad_accum_steps: int = 1

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len}")
        if self.total_tokens < 1:
            raise ValueError(f"total_tokens must be >= 1, got {self.total_tokens}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.checkpoint_interval_steps < 1:
            raise ValueError(
                f"checkpoint_interval_steps must be >= 1, got {self.checkpoint_interval_steps}"
            )
        if self.eval_interval_steps < 1:
            raise ValueError(f"eval_interval_steps must be >= 1, got {self.eval_interval_steps}")
        if self.max_eval_batches < 1:
            raise ValueError(f"max_eval_batches must be >= 1, got {self.max_eval_batches}")
        if self.log_interval_steps < 1:
            raise ValueError(f"log_interval_steps must be >= 1, got {self.log_interval_steps}")
        if not (0.0 < self.betas[0] < 1.0) or not (0.0 < self.betas[1] < 1.0):
            raise ValueError(f"betas must both be in (0, 1), got {self.betas}")
        if self.adam_eps <= 0:
            raise ValueError(f"adam_eps must be > 0, got {self.adam_eps}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.grad_clip_norm <= 0:
            raise ValueError(f"grad_clip_norm must be > 0, got {self.grad_clip_norm}")
        if self.muon_lr is not None and self.muon_lr <= 0:
            raise ValueError(f"muon_lr must be > 0 if set, got {self.muon_lr}")
        if not (0.0 <= self.muon_momentum < 1.0):
            raise ValueError(f"muon_momentum must be in [0, 1), got {self.muon_momentum}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if not (0.0 < self.decay_fraction <= 1.0):
            raise ValueError(f"decay_fraction must be in (0, 1], got {self.decay_fraction}")
        if self.z_loss_weight < 0:
            raise ValueError(f"z_loss_weight must be >= 0, got {self.z_loss_weight}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")


@dataclass
class DataConfig:
    corpus: Literal["tiny_shakespeare", "tiny_stories", "fineweb_edu"]
    tokenizer_type: Literal["char", "bpe"]
    bpe_vocab_size: int = 4096
    cache_dir: Path = Path(".cache/data")
    # Raw-character cap for size-parameterized corpora (`fineweb_edu`);
    # None keeps that corpus's own default. Part of the prepared-data
    # directory name, so two sizes never overwrite each other.
    corpus_chars: int | None = None
    fixed_slice_tokens: int | None = None   # ablation mode: same slice for every variant
    fixed_slice_seed: int = 0
    # moe-modernization spec (Requirement 10.4): "tail" == last val_fraction of
    # the token stream (today's behavior); "documents" == hold out whole docs.
    val_split_mode: Literal["tail", "documents"] = "tail"

    def __post_init__(self) -> None:
        if self.bpe_vocab_size < 1:
            raise ValueError(f"bpe_vocab_size must be >= 1, got {self.bpe_vocab_size}")
        if self.fixed_slice_tokens is not None and self.fixed_slice_tokens < 1:
            raise ValueError(
                f"fixed_slice_tokens must be >= 1 if set, got {self.fixed_slice_tokens}"
            )
        if self.corpus_chars is not None and self.corpus_chars < 1:
            raise ValueError(f"corpus_chars must be >= 1 if set, got {self.corpus_chars}")
        if isinstance(self.cache_dir, str):
            self.cache_dir = Path(self.cache_dir)


@dataclass
class EngineConfig:
    """Knobs for the inference engine in `qwenmoe/infer/` (inference-engineering
    spec, `.kiro/specs/inference-engineering/`).

    Every field is inert until the task that owns it lands (the comment on
    each field names the task), and every default is the *off* or the most
    conservative value, so building an `EngineConfig()` changes nothing about
    how a model trains or how `generate()` behaves. `tests/test_infer_config.py`
    keeps a ledger of which task wires which field.
    """

    # -- paged KV cache (task 9) --
    block_size: int = 16                    # tokens per KV block
    num_blocks: int = 256                   # blocks in the pool

    # -- continuous-batching engine (task 10) --
    max_num_seqs: int = 16                  # concurrently running requests
    max_num_batched_tokens: int = 2048      # tokens in one iteration
    preemption: Literal["recompute"] = "recompute"
    block_headroom: int = 1                 # spare blocks required to admit a request
    max_queue: int = 128                    # bound on the waiting queue

    # -- chunked prefill (task 11) --
    chunked_prefill: bool = False
    prefill_chunk_tokens: int = 256

    # -- prefix caching (task 12) --
    prefix_caching: bool = False

    # -- speculative decoding (task 14) --
    speculative: Literal["off", "ngram", "mtp"] = "off"
    num_draft_tokens: int = 4

    # -- quantization (task 16) --
    weight_quant: Literal["none", "int8", "int4"] = "none"
    quant_group_size: int = 64
    kv_quant: Literal["none", "int8"] = "none"

    # -- MoE gather path (task 17) --
    moe_gather_threshold: int = 0           # tokens/step below which the gather path runs; 0 == off

    def __post_init__(self) -> None:
        if self.block_size < 1 or (self.block_size & (self.block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of two >= 1, got {self.block_size}")
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")
        if self.max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be >= 1, got {self.max_num_seqs}")
        if self.max_num_batched_tokens < 1:
            raise ValueError(
                f"max_num_batched_tokens must be >= 1, got {self.max_num_batched_tokens}"
            )
        if self.block_headroom < 0:
            raise ValueError(f"block_headroom must be >= 0, got {self.block_headroom}")
        if self.max_queue < 1:
            raise ValueError(f"max_queue must be >= 1, got {self.max_queue}")
        if self.prefill_chunk_tokens < 1:
            raise ValueError(
                f"prefill_chunk_tokens must be >= 1, got {self.prefill_chunk_tokens}"
            )
        if self.prefill_chunk_tokens > self.max_num_batched_tokens:
            raise ValueError(
                f"prefill_chunk_tokens ({self.prefill_chunk_tokens}) must not exceed "
                f"max_num_batched_tokens ({self.max_num_batched_tokens})"
            )
        if self.num_draft_tokens < 1:
            raise ValueError(f"num_draft_tokens must be >= 1, got {self.num_draft_tokens}")
        if self.quant_group_size < 2 or self.quant_group_size % 2 != 0:
            # even, so two int4 values always pack into whole bytes
            raise ValueError(
                f"quant_group_size must be an even number >= 2, got {self.quant_group_size}"
            )
        if self.moe_gather_threshold < 0:
            raise ValueError(
                f"moe_gather_threshold must be >= 0, got {self.moe_gather_threshold}"
            )

    def check_fits(self, model_config: ModelConfig) -> None:
        """Raise if the block pool cannot hold even one full-length sequence
        of `model_config` (a pool that small could never finish a request).
        Separate from `__post_init__` because the pool size and the model
        are only compared once both exist."""
        capacity_tokens = self.num_blocks * self.block_size
        if capacity_tokens < model_config.max_seq_len:
            raise ValueError(
                f"block pool holds {capacity_tokens} tokens "
                f"({self.num_blocks} blocks x {self.block_size}) but the model's "
                f"max_seq_len is {model_config.max_seq_len}: not even one full-length "
                f"sequence would fit"
            )


@dataclass
class ServeConfig:
    """Knobs for the HTTP serving surface (task 18). Inert until then."""

    host: str = "127.0.0.1"
    port: int = 8000
    request_timeout_s: float = 120.0
    drain_grace_s: float = 30.0             # SIGTERM -> abort remaining streams after this
    retry_after_s: int = 1                  # value of Retry-After on 429/503
    socket_timeout_s: float = 60.0          # task 23: a connection that cannot be written to (a client that never reads) or sits idle this long is dropped, which cancels its request
    send_buffer_bytes: int | None = None    # task 23: None = the OS default. Else SO_SNDBUF on each connection: bounds what the kernel buffers for a client that never reads, so the write blocks (and the socket timeout cancels the request) sooner
    stall_timeout_s: float | None = None    # task 23: None = no watchdog. Else /healthz fails and /readyz goes 503 when the engine loop has not completed an iteration for this long

    def __post_init__(self) -> None:
        if not (0 <= self.port <= 65535):
            raise ValueError(f"port must be in [0, 65535], got {self.port}")
        if self.request_timeout_s <= 0:
            raise ValueError(f"request_timeout_s must be > 0, got {self.request_timeout_s}")
        if self.drain_grace_s < 0:
            raise ValueError(f"drain_grace_s must be >= 0, got {self.drain_grace_s}")
        if self.retry_after_s < 0:
            raise ValueError(f"retry_after_s must be >= 0, got {self.retry_after_s}")
        if self.socket_timeout_s <= 0:
            raise ValueError(f"socket_timeout_s must be > 0, got {self.socket_timeout_s}")
        if self.send_buffer_bytes is not None and self.send_buffer_bytes < 1:
            raise ValueError(f"send_buffer_bytes must be >= 1 or None, got {self.send_buffer_bytes}")
        if self.stall_timeout_s is not None and self.stall_timeout_s <= 0:
            raise ValueError(f"stall_timeout_s must be > 0 or None, got {self.stall_timeout_s}")
