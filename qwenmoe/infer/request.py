"""What a request is, and what it may ask for (inference spec task 10, Requirement 5).

A request moves through four states:

    waiting --admitted--> running --done--> finished
       ^                     |  \\--cancel / timeout--> aborted
       +---- preempted ------+

`finished` means the request produced all it may (its token limit, a stop token, or the model's context
limit). `aborted` means somebody stopped it (`cancelled`, `timeout`). Either way its blocks go back to
the pool at the start of the next iteration. A preempted request returns to `waiting` with its **original**
arrival time, so being evicted never sends it to the back of the queue (math doc 055).

Sampling here is what `generate()` offers per request (temperature, top-k/p, min-p, repetition penalty, a
token limit, stop token ids), plus, since task 13, a random `seed` and stop *strings*. A request with a seed owns
a `torch.Generator` seeded from it and draws exactly one number per sampled token from it, so its output does not
depend on which other requests share its iterations (math doc 058). Without a seed a sampled request draws from
the global generator, as before. Stop strings need a tokenizer (the engine is given one) and hold back any text
that might still turn into a stop string (`qwenmoe/infer/streaming.py`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch

from qwenmoe.infer.paged_cache import BlockTable

State = Literal["waiting", "running", "finished", "aborted"]


class QueueFull(RuntimeError):
    """The waiting queue is at `max_queue`. The server (task 18) turns this into HTTP 429."""


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 16
    temperature: float = 0.0              # <= 0 is greedy
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repetition_penalty: float = 1.0
    stop_token_ids: tuple[int, ...] = ()  # a generated token in this set ends the request (and is kept)
    seed: int | None = None               # task 13: a private random stream for this request (only matters when temperature > 0)
    stop_strings: tuple[str, ...] = ()    # task 13: text that ends the request; it and anything after it is never shown

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.min_p is not None and not 0.0 < self.min_p <= 1.0:
            raise ValueError(f"min_p must be in (0, 1], got {self.min_p}")
        if self.repetition_penalty <= 0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")
        if isinstance(self.stop_strings, str):
            raise ValueError("stop_strings must be a tuple of strings, not one string")
        if any(not isinstance(s, str) or s == "" for s in self.stop_strings):
            raise ValueError(f"every stop string must be a non-empty string, got {self.stop_strings!r}")

    @property
    def greedy_plain(self) -> bool:
        return self.temperature <= 0 and self.repetition_penalty == 1.0


@dataclass
class Request:
    id: int
    prompt_ids: list[int]
    params: SamplingParams
    arrival_time: float
    priority: int = 0                     # LOWER is more urgent; ties broken by arrival time, then id
    timeout_s: float | None = None        # abort with reason "timeout" this long after arrival_time
    state: State = "waiting"
    output_ids: list[int] = field(default_factory=list)
    block_table: BlockTable | None = None
    num_computed_tokens: int = 0          # tokens whose keys/values are in the cache
    scheduled_tokens: int = 0             # tokens the scheduler gave it THIS iteration (1 = a decode step; more = a prefill chunk)
    n_registered_blocks: int = 0          # leading full blocks already in the prefix cache (task 12)
    n_cached_tokens: int = 0              # tokens its last admission got from the prefix cache instead of computing
    finish_reason: str | None = None      # length | context | stop | cancelled | timeout
    # the timeline the benchmark reads
    first_scheduled_time: float | None = None
    token_times: list[float] = field(default_factory=list)
    finish_time: float | None = None
    n_preemptions: int = 0
    n_recomputed_tokens: int = 0          # tokens prefilled again after a preemption
    generator: torch.Generator | None = None   # task 13: this request's random stream (from `params.seed`), advanced once per sampled token
    stream: object | None = None          # task 13: its `TokenStream` (text deltas, stop strings), when the engine has a tokenizer
    n_drafted: int = 0                    # task 14: tokens a drafter proposed for it, over its whole life
    n_draft_accepted: int = 0             # task 14: how many of them the model agreed with

    @property
    def tokens(self) -> list[int]:
        """Prompt plus everything generated so far: what a prefill (or a recompute) must process."""
        return self.prompt_ids + self.output_ids

    @property
    def sort_key(self) -> tuple[int, float, int]:
        """Smaller = served earlier, evicted later. FCFS within a priority."""
        return (self.priority, self.arrival_time, self.id)

    @property
    def is_active(self) -> bool:
        return self.state in ("waiting", "running")
