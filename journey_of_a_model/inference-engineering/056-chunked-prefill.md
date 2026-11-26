# 056 — Chunked prefill: curing head-of-line blocking, and the model where it does not pay

**Type:** implementation + experiment (task 11 of `.kiro/specs/inference-engineering/`; follow-up to [055](055-continuous-batching-engine.md)) · **Date:** 2026-11-26

> **Full derivation:** [`docs/math/inference-engineering/056-chunked-prefill.md`](../../docs/math/inference-engineering/056-chunked-prefill.md) — the schedule by hand, chunk boundaries against block boundaries, a two-parameter cost
> model of one iteration (fitted on two points, tested on the rest), and why a p99 over all gaps can get worse while the worst gap gets better.
> Reproduced by [`verify_056_chunked_prefill.py`](../../docs/math/inference-engineering/verify_056_chunked_prefill.py).

## TL;DR

- **What was built.** `EngineConfig(chunked_prefill=True, prefill_chunk_tokens=c)` (off by default): the scheduler ([`_plan_chunked`](../../qwenmoe/infer/scheduler.py#L201)) computes at most `c` tokens of a
  prompt per iteration and mixes those chunks with everyone else's decode rows; the runner ([`PagedRunner.prefill`](../../qwenmoe/infer/engine.py#L64)) computes a chunk that attends to the chunks before it; the engine
  samples a token only when a chunk reaches the end of the request's tokens. The unchunked path is untouched: every task 10 test still passes, and a test pins that the chunk size is ignored when it is off.
- **The idea that keeps it small.** A request always has *uncomputed tokens*. A decode step is the case where one is left; a prefill chunk is the case where many are. Decode rows are never starved: a
  prefilling request may use only the budget the decode rows still queued behind it do not need.
- **Correct.** Under greedy decoding every request equals `generate()` alone for chunk sizes 1 to 8 (on and off the 4-token block boundary), for prompts shorter than, equal to and longer than the chunk, with ample and
  tight pools, including requests evicted in the middle of a prompt. 11 planted bugs were each caught by a test.
- **Part B, Qwen3-1.7B: chunking cures head-of-line blocking.** While a 480-token prompt prefills, a short request's gap is 417 ms against its normal 47 ms (8.9×). With chunk 128 it is 172 ms (−59%) and with chunk 64
  130 ms (−69%); the worst gap falls 419 → 136 ms. The price: the long prompt's first token takes 3.0× longer under load (0.37 → 1.11 s) and total throughput falls 3.4%.
- **Part A, our 300M MoE: chunking barely helps and costs a lot.** The stall is 3.5× (158 ms against 45 ms) but the best chunking shortens it only 17%, the worst gap does **not** fall, the long prompt's first
  token takes 4.5× longer at chunk 64 and 21× at chunk 16, and throughput falls 11% and 37%. The reason is measurable: a prefill iteration costs a fixed 52 ms plus 0.31 ms per token on ours (host-bound), against 33 ms plus 0.82 ms per
  token on Qwen3 (compute-bound). At a 64-token chunk, 73% of ours's iteration is the fixed cost and 39% of Qwen3's.
- **A p99 would have hidden the stall.** Qwen3 with chunking off stalls only 0.54% of its gaps, so its p99 (55 ms) never sees the 417 ms stall; turning chunking on makes the stall shorter and the p99 *worse* (55 → 132–171 ms)
  because the stalled gaps now exceed 1% of all gaps. The p99 of all gaps measures how often a stream stalls as much as how badly.
- **Tests:** 997 passed, 2 skipped (+45 over 952).

## The question

Task 10's engine admits a newcomer immediately, but a long prompt is still computed in one iteration: every request that is decoding waits for it. The questions: how big is that stall; does computing the prompt in
chunks beside the decode rows remove it without changing a single output token; and what does the chunk size trade?

## Terms

| Term | Meaning |
|---|---|
| **Prefill / decode** | computing a prompt's keys and values (and its first token) / producing one token per request per iteration |
| **Head-of-line blocking** | requests that could make progress wait behind one long operation |
| **Chunked prefill** | at most `prefill_chunk_tokens` of a prompt per iteration, mixed with decode rows |
| **Inter-token latency (ITL)** | the gap between one token of a request and its next |
| **Stall** | an ITL gap that overlaps a long prompt's prefill |
| **Iteration cost model** | $a + b\,m$: a fixed cost plus a per-token cost for an iteration that computes $m$ tokens |

```mermaid
flowchart LR
    subgraph OFF["chunking off"]
        A1["iteration: 224-token prefill<br/>+ decodes wait"] --> A2["decodes resume"]
    end
    subgraph ON["chunking on (c = 64)"]
        B1["chunk 64 + decodes"] --> B2["chunk 64 + decodes"] --> B3["chunk 64 + decodes"] --> B4["chunk 32 + decodes<br/>first token sampled"]
    end
```

## How it works

- **Scheduler.** For each running request, in order of priority: `n = min(uncomputed, chunk, budget left − decode rows still queued)`; blocks for those `n` tokens are reserved at planning time; a request with one
  uncomputed token is a decode row. Admission still requires the *whole* prompt's blocks (Requirement 5.2) but allocates only the first chunk, and subtracts blocks already promised to prompts in flight so two long
  prompts admitted together cannot both count the same free blocks.
- **Runner.** Row `b` computes `tokens[start_b : start_b + count_b]`, left-padded among rows; its earlier tokens are already in its blocks. Positions are `start_b + column − pad_b`; the key mask is built from
  `start_b + count_b`. With no chunking `start_b` is 0 and this is exactly task 10's prefill.
- **Engine.** A chunk that does not reach the end of the request's tokens updates the cache and emits nothing; one that does samples the next token. Statistics gain `partial_prefills`.
- **Config.** `max_num_batched_tokens ≥ max_seq_len` is no longer required with chunking (a preempted request is re-admitted a chunk at a time); `max_num_seqs ≤ max_num_batched_tokens` is.

## Part A — our 300M MoE

(224-token long prompts every 4 s, six short requests decoding, 40 s per setting; math doc Part 5.)

| chunk | stall p50 (ms) | worst gap (ms) | gaps in the stall | long TTFT under load | throughput |
|---|---|---|---|---|---|
| off | 157.7 | 189.4 | 48 | 0.10 s | 125.0 tok/s |
| 128 | 141.0 | 363.7 | 108 | 0.22 s | −3.8% |
| 64 | 131.0 | 229.0 | 180 | 0.46 s | −10.7% |
| 32 | 133.2 | 229.9 | 330 | 0.87 s | −17.7% |
| 16 | 129.9 | 518.3 | 744 | 2.19 s | −37.4% |

The normal gap is 45–50 ms in every row. The stall's median falls at most 17% and then **stops falling at about 130 ms**, while the number of slowed gaps grows 15× and the long prompt's first token gets 21× slower.
The three larger worst-gap values (364, 229, 518 ms) are single runs; I read them as machine noise but cannot prove it, and the point stands without them: the worst gap did not improve.

**The cost model explains why, and also shows where it fails.** Alone, a 224-token prompt takes 120.6 ms whole and 276.3 ms in chunks of 64 (4 iterations). Two points give a = 51.9 ms per iteration and
b = 0.307 ms per token; the model then predicts chunk 128 within 1.4% (172.5 against 174.9 ms) and chunk 16 within 6%, but chunk 32 only within 16%. It predicts the stall (normal gap + a + b·c) within 6% for the
whole prompt and chunk 128, and **under-predicts it by 8%, 17% and 18% at chunks 64, 32 and 16**: the measured gap stops falling at 130 ms while the model says ~107. Something per iteration is missing from the fit once
short requests share it. I did not find it.

## Part B — Qwen3-1.7B

(480-token long prompts every 10 s, four short requests decoding, 60 s per setting, 512-token context cap.)

| chunk | stall p50 (ms) | worst gap (ms) | gaps in the stall | long TTFT under load | throughput |
|---|---|---|---|---|---|
| off | 417.1 | 418.9 | 20 | 0.37 s | 79.7 tok/s |
| 128 | 171.5 | 175.7 | 64 | 0.92 s | −2.8% |
| 64 | 129.5 | 135.9 | 140 | 1.11 s | −3.4% |

The normal gap is 46.9 ms. The model fits: a = 33.3 ms and b = 0.818 ms per token, predicting chunk 128's alone first token within 6.6% and the stall within 15% at every chunk size. A 480-token prefill is mostly
per-token work here, so splitting it removes most of the stall and costs only the extra weight reads. The long prompt pays 3.0×; with only 5 long prompts per setting, that figure is rough.

### What carries over, and what does not

- **Carries over:** the scheduler and the correctness argument; the existence of the stall; the p99 trap.
- **Does not carry over:** whether chunking is worth it. It was on the compute-bound model and was not on the host-bound one; the fixed-cost fraction of a chunk iteration (73% against 39% at 64 tokens) predicts which.
- **Not applicable:** nothing here depends on experts.

## What went wrong along the way

1. **A scenario that could not happen.** My first test of a mid-prompt eviction admitted a second prompt that needed the whole pool; the scheduler correctly refused it (admission needs the whole prompt's blocks). A genuine
   mid-prefill eviction needs another request's decode growth to take blocks promised to a prompt in flight; the test is now that hand-derived case.
2. **A test guard fired on itself, again.** The random loop asserted it exercised preemption and did not, because the committed-blocks rule works. Smaller pools and longer outputs fixed it.
3. **Mutation checking found one real gap.** Ten of eleven planted bugs were caught at once; "blocks needed ignores the chunk length" survived, because no test made a multi-block chunk meet a pool with too few blocks (a crash
   with `OutOfBlocks` instead of an eviction). A hand-derived case was added.
4. **Two wrong expectations of mine, caught by the verify script.** I expected the long prompt's token count after iteration 4 to be 1 (it makes its second token), and wrote "11–21%" for the model's under-prediction of the stall
   where the script computes 8%, 17% and 18%.
5. **I predicted chunking would help ours a little.** After a smoke run showed the 224-token prompt costing nearly as much as a 64-token chunk, I expected a small gain; the full run showed none for the worst gap and a large
   throughput cost. The cost model made the reason measurable.
6. **Alone against under load differ by about ±15%** (Qwen3's whole prompt: 0.37 s under load, 0.43 s alone), single runs, one loaded machine.

## Tests

`uv run pytest -q`: **997 passed, 2 skipped** (+45 over 952). New: [`tests/test_chunked_prefill.py`](../../tests/test_chunked_prefill.py) (45): exact schedules (a long prompt beside two decoders, the same prompt unchunked in one
iteration, chunk boundaries on and off block boundaries, decode rows never starved, admission not spending promised blocks, a mid-prompt eviction, a chunk that needs two blocks when one is free, the budget bounds);
engine timelines with a stub runner (the first token arrives with the last chunk and others never pause; partial chunks emit nothing; chunking off is identical to task 10 whatever the chunk size says); the `generate()`
oracle for five variants × chunks 3, 4, 8 × ample and tight pools × prompt lengths around the chunk; chunks 1–7 alone; repetition penalty and a stop token; and a seeded random loop. One test in `tests/test_infer_config.py` now reads
`chunked_prefill` and `prefill_chunk_tokens` from `scripts/bench_engine.py`'s parser. Of 11 planted bugs, all 11 fail the tests.

## Limits

- **One machine, one loaded session**, one run per setting; the "during a long prefill" groups have 20 to 744 gaps and 5 to 9 long prompts, so p99 is not resolved there; I report medians, maxima and counts.
- **Two forwards per mixed iteration** (a prefill forward and a decode forward), as the design chose: the weights are read twice. A single variable-length call is a stretch goal and might change ours's fixed-cost picture.
- **The stall model under-predicts at small chunks on ours**, cause not found.
- Chunk size 16 on ours is shown to illustrate the cliff; I do not recommend it.
- Qwen3 was run with a 512-token cap and four short requests; larger prompts and more short requests were not tried.

## Questions that might come to mind

**Why not always chunk?** It costs the long prompt its first-token time (3× on Qwen3, 4.5–21× on ours) and some throughput, and on a host-bound model it buys almost nothing. It is a trade, not a free fix.

**How do I pick the chunk size?** From the cost model: the iteration time a short request sees during a stall is about normal + a + b·c. Pick c so that this meets your inter-token latency target, then check the fixed-cost fraction a/(a + b·c): if it is
above about a half, chunking will mostly add overhead.

**Why does the p99 mislead?** Because it measures how often a stream stalls as much as how badly; see math doc Part 6.

**Does chunking change outputs?** No: the tests compare every request with `generate()` alone.

## Sources

- Agrawal et al. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* OSDI 2024. [arXiv:2403.02310](https://arxiv.org/abs/2403.02310).
- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
