"""Backends for the benchmark harness.

`GenerateBackend` is a thin adapter over today's `generate()`: one request at a
time, no batching, no scheduler. It is the **baseline every later task is
measured against**, so it must not "help": the only thing it adds to the call
is a way to read the clock after each token.

How it times tokens without touching `generate()`. `generate()` runs exactly one
`model(...)` forward per output token (the loop in `qwenmoe/model/generate.py`
calls the model, samples from its last position, appends, repeats). A forward
*hook* on the model fires after each of those calls, so the *k*-th firing is
the moment the *k*-th token's logits exist. The hook first waits for the
device to finish (`sync_device`), because on MPS and CUDA a forward returns as
soon as the work is *queued*; without the wait the clock would time Python
enqueueing kernels, not the kernels.

Two limits, stated so they are not discovered later:

1. A token's timestamp is the end of the forward that produced it. Sampling
   (an argmax) and the append happen just after, and are not in it. They fall
   into the next token's gap, and into `finish` for the last token.
2. The hook's wait removes whatever overlap the device would otherwise have
   between one step and the next. That makes per-token times, and TPOT, a
   little *larger* than a free-running `generate()`. `per_token_timing=False`
   skips the hook; comparing the two total times measures that effect (the
   baseline experiment does).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from qwenmoe.infer.bench import BackendResult, Clock
from qwenmoe.infer.hardware import _sync as sync_device
from qwenmoe.infer.workload import RequestSpec, materialize_prompt
from qwenmoe.model.generate import generate
from qwenmoe.model.transformer import QwenMoEModel
from qwenmoe.tokenizer.base import Tokenizer


class _FixedPromptTokenizer:
    """Feeds exact token ids through `generate()`'s own tokenizer interface.

    `generate()` calls `tokenizer.encode(prompt)` and `tokenizer.decode(ids)`.
    Encoding text and trusting the length is unreliable for a BPE (decode then
    encode need not give the same number of ids), and a benchmark needs a
    prompt of *exactly* the length the workload asked for. So this wrapper
    returns the prepared ids from `encode` and delegates `decode`.
    """

    def __init__(self, inner: Tokenizer) -> None:
        self._inner = inner
        self.ids: list[int] = []

    def encode(self, text: str) -> list[int]:  # the text is ignored on purpose
        return list(self.ids)

    def decode(self, ids: Sequence[int]) -> str:
        return self._inner.decode(ids)


@dataclass
class GenerateBackend:
    model: QwenMoEModel
    tokenizer: Tokenizer
    corpus_ids: Sequence[int]
    device: str
    use_kv_cache: bool
    shared_prefix_len: int = 0
    per_token_timing: bool = True
    name: str = "generate"

    def __post_init__(self) -> None:
        self.model = self.model.to(self.device)
        self.model.eval()
        self._tok = _FixedPromptTokenizer(self.tokenizer)

    @property
    def flags(self) -> dict:
        return {
            "backend": self.name,
            "use_kv_cache": self.use_kv_cache,
            "per_token_timing": self.per_token_timing,
            "decoding": "greedy (temperature 0)",
            "dtype": str(next(self.model.parameters()).dtype),
        }

    def run(self, spec: RequestSpec, clock: Clock) -> BackendResult:
        ids = materialize_prompt(spec, self.corpus_ids, self.shared_prefix_len)
        self._tok.ids = ids
        times: list[float] = []

        def on_forward(_module, _inputs, _output) -> None:
            sync_device(self.device)
            times.append(clock.now())

        handle = self.model.register_forward_hook(on_forward) if self.per_token_timing else None
        try:
            generate(
                self.model, self._tok, "", max_new_tokens=spec.output_len, temperature=0.0,
                device=self.device, use_kv_cache=self.use_kv_cache,
            )
        finally:
            if handle is not None:
                handle.remove()
        if not self.per_token_timing:
            sync_device(self.device)
        # generate() stops early at max_seq_len, so the number of tokens made is
        # the number of forwards, not spec.output_len.
        produced = len(times) if self.per_token_timing else min(
            spec.output_len, self.model.config.max_seq_len - len(ids)
        )
        return BackendResult(token_times=times, prompt_tokens=len(ids), output_tokens=produced)
