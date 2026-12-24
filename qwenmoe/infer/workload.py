"""A workload is a *file*: the arrival process, the prompt- and output-length
distributions, the shared-prefix fraction and a seed (inference spec
Requirement 1.5). Two runs that name the same workload file see the same
requests at the same offsets, so their numbers are comparable; a number that
cannot name its workload is an anecdote.

Nothing here touches a model or a clock. It turns a `Workload` into a list of
`RequestSpec`s (when each request arrives, how long its prompt and output are)
and, given a stream of real token ids, into the actual prompt tokens. The
benchmark driver (`bench.py`) and every backend share these two steps, which
is what lets one workload file drive the baseline `generate()`, the engine
later, and (on a GPU) vLLM and SGLang.

Open versus closed loop (the one idea to carry):

* `arrival="poisson"` is **open loop**. Requests arrive at times drawn from a
  Poisson process whose rate is `rate_rps`, *whether or not earlier requests
  have finished*. If the server is slow, a queue builds, and the queueing
  delay shows up in the latency. This is how real users behave.
* `arrival="closed"` is **closed loop**. A fixed number of clients
  (`concurrency`) each wait for their reply before sending the next request.
  A slow server slows its own clients down, which makes the offered load fall
  exactly when the server is struggling: the queue never builds and the
  latency looks better than any real traffic would see.

The arrival times and the request lengths use separate random streams derived
from the seed, so changing the length distribution does not move the arrivals.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

_KINDS = ("constant", "uniform", "lognormal")


@dataclass(frozen=True)
class Distribution:
    """A distribution over positive integer lengths.

    * `constant`:  always `round(a)`.
    * `uniform`:   an integer drawn uniformly from `[a, b]` inclusive.
    * `lognormal`: `round(exp(N(a, b**2)))`, i.e. `a` is the mean and `b` the
      standard deviation of the *logarithm* of the length. Lengths of real
      prompts are right-skewed (many short, a few very long); a lognormal is a
      common, cheap stand-in. It is a modelling choice, not a measurement.

    Every draw is then clipped into `[lo, hi]`.
    """

    kind: Literal["constant", "uniform", "lognormal"]
    a: float
    b: float = 0.0
    lo: int = 1
    hi: int = 1 << 30

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {self.kind!r}")
        if self.lo < 1:
            raise ValueError(f"lo must be >= 1, got {self.lo}")
        if self.hi < self.lo:
            raise ValueError(f"hi ({self.hi}) must be >= lo ({self.lo})")
        if self.kind == "uniform" and self.b < self.a:
            raise ValueError(f"uniform needs b >= a, got a={self.a}, b={self.b}")
        if self.kind == "lognormal" and self.b < 0:
            raise ValueError(f"lognormal sigma must be >= 0, got {self.b}")

    def sample(self, rng: random.Random) -> int:
        if self.kind == "constant":
            x = round(self.a)
        elif self.kind == "uniform":
            x = rng.randint(math.ceil(self.a), math.floor(self.b))
        else:
            x = round(math.exp(rng.gauss(self.a, self.b)))
        return min(max(x, self.lo), self.hi)

    @classmethod
    def constant(cls, value: int) -> "Distribution":
        return cls("constant", float(value), lo=1)


@dataclass(frozen=True)
class RequestSpec:
    """One request, before any model has seen it.

    `arrival_s` is the offset from the start of the run at which the request
    arrives, or `None` in closed loop (the client sends it when its previous
    request finishes, so there is no schedule to state in advance).
    `prompt_seed` makes the choice of prompt *content* reproducible without
    storing the tokens in the workload file.
    """

    request_id: int
    arrival_s: float | None
    prompt_len: int
    output_len: int
    shares_prefix: bool
    prompt_seed: int


@dataclass(frozen=True)
class Workload:
    arrival: Literal["poisson", "closed"]
    prompt_len: Distribution
    output_len: Distribution
    n_requests: int
    rate_rps: float | None = None       # poisson: mean requests per second
    concurrency: int | None = None      # closed: number of clients
    shared_prefix_frac: float = 0.0     # fraction of requests that begin with the shared prefix
    shared_prefix_len: int = 0          # length, in tokens, of that prefix
    warmup_requests: int = 0            # the first requests are run but excluded from the summary
    seed: int = 0
    name: str = ""

    def __post_init__(self) -> None:
        if self.arrival == "poisson":
            if self.rate_rps is None or not self.rate_rps > 0:
                raise ValueError(f"poisson needs rate_rps > 0, got {self.rate_rps}")
            if self.concurrency is not None:
                raise ValueError("poisson is open loop and takes no concurrency")
        elif self.arrival == "closed":
            if self.concurrency is None or self.concurrency < 1:
                raise ValueError(f"closed needs concurrency >= 1, got {self.concurrency}")
            if self.rate_rps is not None:
                raise ValueError("closed loop is paced by its clients and takes no rate_rps")
        else:
            raise ValueError(f"arrival must be 'poisson' or 'closed', got {self.arrival!r}")
        if self.n_requests < 1:
            raise ValueError(f"n_requests must be >= 1, got {self.n_requests}")
        if not 0 <= self.warmup_requests < self.n_requests:
            raise ValueError(
                f"warmup_requests must be in [0, n_requests), got {self.warmup_requests} of {self.n_requests}"
            )
        if not 0.0 <= self.shared_prefix_frac <= 1.0:
            raise ValueError(f"shared_prefix_frac must be in [0, 1], got {self.shared_prefix_frac}")
        if self.shared_prefix_len < 0:
            raise ValueError(f"shared_prefix_len must be >= 0, got {self.shared_prefix_len}")
        if self.shared_prefix_frac > 0 and self.shared_prefix_len < 1:
            raise ValueError("shared_prefix_frac > 0 needs shared_prefix_len >= 1")

    # ---- sampling -------------------------------------------------------------

    def sample(self) -> list[RequestSpec]:
        """Deterministic given the workload: same file, same requests."""
        arrivals_rng = random.Random(f"{self.seed}:arrivals")
        lengths_rng = random.Random(f"{self.seed}:lengths")
        t = 0.0
        specs: list[RequestSpec] = []
        for i in range(self.n_requests):
            arrival: float | None = None
            if self.arrival == "poisson":
                # Inter-arrival gaps of a Poisson process are exponential with mean 1/rate.
                t += arrivals_rng.expovariate(self.rate_rps)
                arrival = t
            shares = self.shared_prefix_frac > 0 and lengths_rng.random() < self.shared_prefix_frac
            prompt_len = self.prompt_len.sample(lengths_rng)
            if shares:
                # A request that shares a prefix must be longer than it, or it has no private part.
                prompt_len = max(prompt_len, self.shared_prefix_len + 1)
            specs.append(
                RequestSpec(
                    request_id=i,
                    arrival_s=arrival,
                    prompt_len=prompt_len,
                    output_len=self.output_len.sample(lengths_rng),
                    shares_prefix=shares,
                    prompt_seed=lengths_rng.getrandbits(32),
                )
            )
        return specs

    # ---- the file -------------------------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> "Workload":
        d = dict(d)
        d["prompt_len"] = Distribution(**d["prompt_len"])
        d["output_len"] = Distribution(**d["output_len"])
        return cls(**d)

    @classmethod
    def from_json(cls, text: str) -> "Workload":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "Workload":
        return cls.from_json(Path(path).read_text())


def materialize_prompt(
    spec: RequestSpec, corpus_ids: Sequence[int], shared_prefix_len: int
) -> list[int]:
    """The actual prompt tokens for `spec`, cut from a stream of real token ids.

    A request's private part is a window of `corpus_ids` at an offset fixed by
    `spec.prompt_seed`. A request that shares a prefix instead starts with the
    first `shared_prefix_len` tokens of the corpus (the same for every such
    request) followed by its own window. Using real text, not random ids, keeps
    the prompts inside the distribution the model was trained on; that matters
    for a MoE, whose routing depends on the tokens.
    """
    private_len = spec.prompt_len - (shared_prefix_len if spec.shares_prefix else 0)
    if private_len < 1:
        raise ValueError(f"request {spec.request_id} has no private tokens (prompt_len={spec.prompt_len})")
    need = max(shared_prefix_len, private_len)
    if len(corpus_ids) < need + 1:
        raise ValueError(f"corpus has {len(corpus_ids)} tokens, need more than {need}")
    # Private windows start after the shared prefix region so the two never overlap.
    lo = shared_prefix_len
    hi = len(corpus_ids) - private_len
    if hi < lo:
        lo = 0
    offset = random.Random(spec.prompt_seed).randint(lo, hi)
    private = list(corpus_ids[offset : offset + private_len])
    if spec.shares_prefix:
        return list(corpus_ids[:shared_prefix_len]) + private
    return private
