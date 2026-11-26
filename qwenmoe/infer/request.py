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
token limit and stop token ids). A per-request random seed and stop *strings* are task 13's streaming API;
they are not here, so a sampled (temperature > 0) request draws from the global generator and is not
reproducible. Greedy requests are, and greedy is what the oracle tests use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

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
