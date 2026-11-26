# 059 — Speculative decoding: one weight read, several tokens, and when it stops paying

**Type:** implementation + experiment (task 14 of `.kiro/specs/inference-engineering/`; follow-up to [058](058-sampling-and-streaming.md)) · **Date:** 2026-11-26

> **Full derivation:** [`docs/math/inference-engineering/059-speculative-decoding.md`](../../docs/math/inference-engineering/059-speculative-decoding.md) — the verify forward and the greedy rule, why the rolled-back cache is exact, expected tokens per forward,
> the proof that the rejection rule keeps the target distribution (and the coupling that makes a seeded request unchanged), what the MTP head is fed, the roofline cost of a longer forward, and the measurements.
> Reproduced by [`verify_059_speculative_decoding.py`](../../docs/math/inference-engineering/verify_059_speculative_decoding.py).
> **Try it:** step 14 of [the inference course](../../site/inference/14-speculative-decoding.html) has a calculator for tokens per forward, the cost of a longer forward and the break-even acceptance.

## TL;DR

- **What was built.** [`qwenmoe/infer/speculative.py`](../../qwenmoe/infer/speculative.py): two drafters (`NgramDrafter`, prompt lookup with no weights; `MTPDrafter`, the model's own multi-token-prediction head with a paged cache of its own), the acceptance
  rules, and the arithmetic the engine reports. `EngineConfig(speculative="ngram"|"mtp", num_draft_tokens=k)` turns it on; **off by default, and then nothing changes** (the old engine tests pass unchanged and a test pins that the per-iteration record is the old one).
  A decode iteration with drafts runs **one** forward over `[last token, d_1..d_k]` per request (`PagedRunner.verify`), commits the model's own tokens up to and including the first one that differs from the guess (1 to k+1, never 0), and
  rolls the cache back with `BlockTable.truncate`. The engine reports acceptance rate, tokens per row-forward and where the host time goes.
- **Correct, in the strong sense.** Greedy output is token-identical to plain decoding for both drafters, every positional variant, draft lengths 1–5, arrivals, chunked prefill, prefix caching, preemption, and a draft rejected at every possible offset.
  Under sampling a **seeded request gets the very same tokens** with speculation (six sampler settings, including a repetition penalty): the draw for each committed token is the one plain decoding would have used, and the generator is rewound for positions that were not used.
  Measured: **identical output in every repetition of all 60 points** (3 models, greedy and seeded-sampled, 3 repetitions each).
- **The acceptance rule, proved and tested.** The standard rejection rule keeps the target distribution for *any* draft distribution $q$ (math doc Part 4: $\min(p,q)+\max(0,p-q)=p$); `rejection_output_distribution` equals $p$ to $3\times10^{-16}$ over 1,000 random pairs, and a chi-square test on a 4-token vocabulary
  ($N=40{,}000$, bound 16.27) gives 1.09–2.94 against 218,728 for a sampler that skips verification. Both drafters propose one definite token, where the rule collapses to "draw the model's token with the uniform number plain decoding uses, commit it": that is what the engine does, and why seeds survive.
- **Speculation helped little on our 300M MoE, and lost under sampling.** n-gram drafter, greedy: **×0.95–×1.25** (the three repetitions of one point differ by up to 0.37, so no trend with batch size is resolved), acceptance 0.24–0.38 of guesses,
  1.5–1.8 tokens per row-forward. **Sampled: all ten points are slower, ×0.66–×0.94**, at 0.03–0.11 acceptance. The 24–40% of decode iterations that speculation removes are paid back by iterations that cost 3–59% more.
- **The MTP head works as a drafter and the model is too weak to show it.** On the only checkpoint with a head (2 layers, 600 steps on character-level Shakespeare) the head agrees with the trunk's own next token in 73.9% of positions teacher-forced, and greedy decoding accepts
  96–100% of its guesses (×1.1–×1.8) — **because greedy text from a model that size is a loop** and the n-gram drafter alone gets 63–76% acceptance on it. Sampled, the head's acceptance is 0.28–0.44 and speculation does not pay. Running the head costs 22–23% of the iteration.
- **Why it stops helping at high batch** (math doc Part 7): a longer verify costs time only when the device has no idle bandwidth left. By the roofline, a MoE at $B=1$ pays *more* (five tokens touch about 6 of 8 experts: cost 2.16× at $k=4$, break-even acceptance 0.56), is almost free from $B=8$, and
  pays for every draft token once $(k+1)B$ passes the compute ridge ($B=64$, $k=4$: 1.72×). **Our laptop does not follow the roofline** (host-bound: the measured verify costs 0.83–1.45×); Qwen3-1.7B, which sits near its floor, does follow the compute-bound side (Part B): its verify costs 1.67× at $B=16$, $k=4$.
- **Qwen3-1.7B: a large win for one repeating request (×3.2 greedy, ×3.5 sampled; one prompt, not a rate), gone at batch ≥ 4 on repeating text (×0.98–×1.15) and a loss on fresh text (×0.65–×0.84).** For greedy decoding on fresh text the iterations saved are exactly ×1.00: the batch is as slow as its worst row.
- **Tests:** see the Tests section; 23 planted bugs, all caught (3 survived the first test draft and led to better tests).

## The question

Decode produces one token per request per weight read, and the weights are the cost (journal 047). If a step could be handed several tokens per request, one read would serve all of them. Speculative decoding does that by guessing. The questions: how many tokens does a guess buy; what does the
engine have to get exactly right so the output does not change; and at what batch size, and for which text, does the guess cost more than it returns?

## Terms

| Term | Meaning |
|---|---|
| **Drafter** | something cheap that proposes the next $k$ tokens: here a lookup of the last few tokens earlier in the same text (n-gram, "prompt lookup"), or the model's own MTP head |
| **Verify forward** | one forward over `[last committed token, d_1..d_k]`: the model's distribution at all $k+1$ positions |
| **Accepted guess** | a draft token equal to the model's own token at that position (greedy), or accepted by the rejection rule (sampling) |
| **Committed tokens** | the model's own tokens up to and including the first mismatch: $m$ accepted guesses plus one of the model's, or $k+1$ if every guess matched |
| **Acceptance rate** | accepted guesses ÷ guesses made (a guess after the first rejection is never tested, so this is below the per-guess probability $\alpha$: math doc Part 3) |
| **Tokens per forward** | tokens committed ÷ row-steps; 1 for a plain step |
| **Rollback** | cutting the block table back to every committed token but the last, freeing the blocks past it |
| **MTP head** | the extra module of journal 028 that predicts the token two steps ahead from the trunk's hidden state and the embedding of the next token |

```mermaid
flowchart LR
    C["committed tokens<br/>…c"] --> D["drafter proposes<br/>d1 d2 d3"]
    D --> V["ONE forward over<br/>[c d1 d2 d3]<br/>(4 positions, one weight read)"]
    V --> T["the model's own token<br/>at each position<br/>t0 t1 t2 t3"]
    T --> A{"d1=t0 ? d2=t1 ? d3=t2 ?"}
    A --> K["commit t0 … tm<br/>(m accepted + 1 of the model's)"]
    K --> R["truncate the block table<br/>to len(tokens)-1"]
    R --> C
```

## How it works

- **The verify.** `PagedRunner.verify` is the chunked-prefill layout of task 11 with `1 + k` tokens per row (`chunk_inputs`: positions, left padding and the key mask for any chunk). A decode step is the case where every row has one token. The logits of **every** position come back
  `(B, W, vocab)`.
- **Greedy.** `commit_greedy`: the model's argmax at each position; commit them up to the first one that differs from the guess. Under greedy decoding this is plain decoding, up to floating point (a longer forward sums in a different order), which the benchmark counts: **0 tokens differ** in every measured point.
- **Sampling.** `commit_sampled`: position $i$ gets the filtered distribution (`filtered_probs`, split out of `_sample_next` so the two cannot drift: temperature, top-k, top-p, min-p, and the repetition penalty with the history plain decoding would have there) and the request's $i$-th uniform
  number; the token is the inverse-CDF draw. Commit until the first that differs from the guess, then **rewind the generator and advance it by exactly the number of tokens committed**. That is the rejection rule for a point-mass draft written as a coupling (math doc Part 4), and it makes
  a seeded request's output *equal* to its output without speculation. The general rule for a drafter that samples from $q$ (`rejection_step`) is implemented and tested but unused by the engine.
- **A draft is opportunistic.** It is chosen after the scheduler planned the iteration, takes only the token budget left over and only free blocks (`OutOfBlocks` shortens it; nobody is evicted for a draft), and never more than the request can still use. The scheduler is unchanged.
- **Rollback.** After a verify wrote $k+1$ positions and $c$ tokens were committed, the table is cut to $L+c-1$ slots. The invariant after every iteration, checked in a test, is that the cache holds every token but the last, in exactly $\lceil(\text{len}-1)/\text{block size}\rceil$ blocks. A second test compares the stored keys and values themselves with a plain
  forward over the committed tokens after rejected drafts.
- **n-gram drafter.** The longest suffix of up to 3 tokens that occurred earlier (most recent occurrence), and what followed it. No state, no weights; an empty proposal costs nothing.
- **MTP drafter.** `QwenMoEModel._mtp_losses` says what the head consumes: at position $i$, the trunk's hidden state of $i$ **and the embedding of token $i+1$**, to predict token $i+2$. So after the model commits $t_L$ the head's last pair is (hidden of $t_{L-1}$, embedding of $t_L$).
  The head's attention reads all earlier positions, so it has a paged cache of its own; after every forward the head runs over the newly *committed* positions and its output at the last one is the next step's draft. `forward(return_hidden=True)` exposes the trunk state;
  a hidden state computed from a rejected guess is never fed to the head. One head gives **one** draft token. The test compares the drafter's cached, batched proposal with the head run *the training way* over the whole sequence, at every step, with chunked prefill and through preemption.
  It refuses `prefix_caching` (a hit skips positions the trunk never computed).

## Part A — our 300M MoE and a tiny model that has an MTP head

`scripts/bench_speculative.py`; one **loaded** laptop (load average about 5), fp32 on MPS; 48-token prompts, 48 new tokens, $B$ requests added together, the same prompt pool for every $B$, off and on alternating 3 times per point, medians. Two workloads *built for this measurement*:
**fresh** (web text) and **quote** (a passage and then most of it again, so the continuation could copy).

**The cost of a longer forward** (`verify` ÷ `decode`, isolated, $k=1..4$): our 300M **1.10–1.45×** at every $B$ from 1 to 16; the tiny model 0.83–1.12× (noise on a 5–8 ms step). The roofline (math doc Part 7) predicted up to 2.16×; our step is host-bound (10.98× its floor, journal 052), so a longer forward hides under time spent waiting for the host.

**n-gram, greedy, our 300M** (output identical in every repetition):

| workload | $B$ | speedup (spread of 3) | accepted ÷ guesses | tokens per row-forward | iterations saved | cost per iteration |
|---|---|---|---|---|---|---|
| fresh | 1 | ×1.08 (1.03–1.11) | 0.239 | 1.57 | ×1.57 | 1.44 |
| fresh | 4 | ×1.00 (0.94–1.31) | 0.314 | 1.66 | ×1.47 | 1.50 |
| fresh | 8 | ×1.21 (1.16–1.22) | 0.348 | 1.69 | ×1.47 | 1.20 |
| fresh | 16 | ×1.18 (0.90–1.18) | 0.367 | 1.78 | ×1.34 | 1.22 |
| quote | 1 | ×1.17 (1.01–1.29) | 0.345 | 1.68 | ×1.68 | 1.40 |
| quote | 4 | ×0.99 (0.98–1.04) | 0.312 | 1.58 | ×1.38 | 1.42 |
| quote | 8 | ×1.25 (1.05–1.33) | 0.379 | 1.69 | ×1.31 | 1.03 |
| quote | 16 | ×1.00 (0.85–1.17) | 0.376 | 1.71 | ×1.31 | 1.30 |

(The full table, with $B=2$, is in the math doc.) **The pattern with batch size is not resolved**: the spread between repetitions of one point reaches 0.37. What is clear is the mechanism: speculation removes 24–40% of the decode iterations, each iteration costs 3–59% more, and the two nearly cancel.
Iterations saved is below tokens per row-forward for every $B>1$ because a closed batch lasts as long as its slowest row (at $B=16$ the rows need 422 row-steps between them and the run takes 35 iterations). **The quote workload did not help**: every one of its 200 prompts gives the drafter a match
(mean draft length 4.00, against 0.89 for fresh text), but the model does not continue a repeated passage by copying it.

**Sampled** (temperature 0.8, top-k 40, seeded; tokens still identical to plain decoding): **all ten points are slower, ×0.66–×0.94**, at acceptance 0.03–0.11 and 1.03–1.08 tokens per forward. The engine's own timers show part of the cost: `commit_sampled` takes 0.77, 1.86, 3.70, 6.02 and 9.72 ms per iteration at
$B=1,2,4,8,16$ (0.6–0.9 ms per row; 13% of a 76 ms iteration at $B=16$), plus a verify that costs 1.11–1.57× per iteration. **An engine that keeps drafting at 3% acceptance is making itself slower**: adaptive draft length is the first thing the next version needs.

**The MTP drafter on `MTP_D1`** (2 layers, $d_\text{model}$ 64, 4 experts, one head, 600 steps, 65-character vocabulary; as under-trained as a model gets): teacher-forced on the last tenth of the text, the head's accuracy at offset 2 is 0.379 (the trunk's at offset 1: 0.339) and its guess equals the trunk's own next argmax in **73.9%** of positions. In greedy decoding
acceptance is 0.96–1.00, tokens per forward 1.94–1.96, speedup ×1.1–×1.8 — **and that proves little**: the greedy text of a model this size is a loop, and the n-gram drafter, with no weights, accepts 63–76% on the same text (×1.6–×2.9). Sampled, the head's acceptance is 0.28–0.44 and the speedup ×0.77–×1.00. Running the head costs
1.69, 1.85, 2.10 ms of a 7–9 ms iteration (22–23%).

**The first repetition is different** on these two models: it has the lowest speedup in 30 of their 44 points (chance would give about 15), and in 3 of Qwen3's 16, so "a new shape costs a one-off setup" is a hypothesis, not a finding. The tables use medians of three.

## Part B — Qwen3-1.7B

Dense, no MTP head, 152k-token vocabulary, n-gram drafter only, same prompts and protocol, $B=1,4,8,16$. Journal 052: it decodes at 1.29× its memory floor, so unlike ours it is not host-bound, and the roofline of math doc Part 7 applies to it much better. **Output identical to plain decoding in every repetition of every point.**

**The cost of a longer forward, isolated:** at $k=4$ the verify takes 1.24, 1.45, 1.25 and **1.67×** a decode step at $B=1,4,8,16$ (80 tokens of arithmetic against 16, on a model whose prefill costs about 0.8 ms per token): the compute-bound side appearing in a measurement.

| workload | mode | $B$ | speedup (spread) | accepted ÷ guesses | tokens per row-forward | iterations saved | cost per iteration |
|---|---|---|---|---|---|---|---|
| fresh | greedy | 1 | ×1.16 (1.12–1.18) | 0.209 | 1.24 | ×1.24 | 1.05 |
| fresh | greedy | 4 | ×0.77 (0.70–0.78) | 0.254 | 1.39 | ×1.00 | 1.32 |
| fresh | greedy | 8 | ×0.84 (0.83–0.87) | 0.167 | 1.30 | ×1.00 | 1.16 |
| fresh | greedy | 16 | ×0.65 (0.65–0.68) | 0.125 | 1.23 | ×1.00 | 1.58 |
| quote | greedy | 1 | **×3.21** (3.00–3.32) | 1.000 | 4.70 | ×4.70 | 1.13 |
| quote | greedy | 4 | ×1.02 (0.96–1.54) | 0.598 | 2.24 | ×1.27 | 1.22 |
| quote | greedy | 8 | ×1.15 (0.94–1.29) | 0.616 | 2.51 | ×1.27 | 1.12 |
| quote | greedy | 16 | ×0.98 (0.98–1.03) | 0.683 | 2.51 | ×1.27 | 1.29 |
| quote | sampled | 1 | **×3.47** (3.43–3.52) | 1.000 | 4.70 | ×4.70 | 1.23 |
| quote | sampled | 16 | ×0.86 (0.84–0.88) | 0.454 | 1.92 | ×1.12 | 1.33 |

(Sampled fresh text, and the other sampled quote rows, are in the math doc: fresh sampled ×0.66–×1.05, losing at every $B\ge4$.)

- **Where the text repeats and there is one request, speculation is a large win: ×3.2 greedy and ×3.5 sampled**, every guess accepted, 47 tokens in 10 row-steps. **This is one prompt, not a rate**: the first of the pool, which this model copies exactly.
- **The same workload at $B=4,8,16$ gives ×1.02, ×1.15, ×0.98.** The other prompts copy less well (acceptance 0.60–0.68), the batch lasts as long as its slowest row (iterations saved ×1.27 against 2.2–2.5 tokens per forward), and each iteration costs 1.12–1.29×.
- **Fresh text at $B\ge4$ loses, greedy or sampled (×0.65–×0.84).** For greedy decoding iterations saved is exactly ×1.00: every batch holds a row whose guesses all fail, the batch runs as long as that row, and the speculative iterations only cost more (1.16–1.58×). **That is the exit check, measured: the gain is the iterations saved, the price is a dearer iteration, and a bigger batch has both a slower slowest row and a longer verify.**
- **Sampled rows are dear at this vocabulary.** forward + commit is 49.2, 73.6, 93.4 and 137.3 ms per iteration at $B=1,4,8,16$ sampled, against 48.0, 67.0, 77.2 and 107.5 greedy: **+1.1, +6.6, +16.0, +29.6 ms** (the runs draft differently, so this is roughly the size of the sampling work: a sort of 152k logits at $1+k$ positions per row).
- The n-gram search costs 0.01–0.12 ms per iteration: negligible.

## What went wrong along the way

1. **A draft of length 1 drafted nothing.** My first cap was `min(k, remaining, room) − 1`, so `num_draft_tokens=1` gave a cap of 0. The smoke run printed `drafted rows 0.00` for k=1; the formula is now `min(k, remaining − 1, room − 1)`.
2. **Three of my 23 planted bugs survived the first test draft, and none was equivalent.** "Draft may pass the context limit" (the output was the same, because the finish rule drops the surplus; the test now checks the cap itself), "ignore the token budget" (my budget never bound: the test now uses a budget of 10 for 4 rows), and "a finished request keeps
   committing" (my stop token was the first token the model produced, which the *prefill* makes, so no verify ever saw it). All 23 are caught now.
3. **Wrong numbers of mine, caught by running the script.** A hand-written fraction for the expected tokens at $\alpha=0.8$, $k=4$ (I wrote 10504/3125; the sum over denominator 625 is $625+500+400+320+256=2101$, so 2101/625 = 3.3616) — another recalled number that was wrong. The table length after committing 3 tokens (I wrote 8; it is $L+c-1=9$,
   three blocks, not two). An n-gram expectation of `[4, 4]` for the context `[4, 4, 4]` (what followed the occurrence at index 1 is only `[4]`).
4. **A vacuous assertion** (`... or True`) left in the first test draft, found re-reading it; and a wrong expectation in a break-even test (`E(1,1)=2`, so 1.5 *is* reachable).
5. **My first benchmark compared different prompts at different batch sizes**, so a trend with $B$ would have been a trend with the text. The prompt pool is now fixed and batch $B$ takes the first $B$.
6. **The benchmark crashed on Qwen3** because its pool (16 blocks) could not hold one 512-token sequence, which `check_fits` rightly refuses; the pool is now sized with room for one full-length sequence.
7. **Two `pgrep -f` loops matched themselves** (their own command line contained the pattern), so a "wait until the benchmark ends" never ended and the chained runs never started. Found by reading the process list.
8. **The engine's timers first reported the cold repetition** (the log lines used the first speculative run, which pays the device's one-off costs); the table uses medians of all three.
9. **The machine was loaded** (load average about 5); every time here is ±20% and the spread of repetitions is shown instead of a confidence interval.

## Tests

`uv run pytest -q`: **1,293 passed, 2 skipped.** This task adds 106: [`tests/test_speculative.py`](../../tests/test_speculative.py) (101), [`tests/test_bench_speculative.py`](../../tests/test_bench_speculative.py) (3: the benchmark's two timed sections run on a tiny model, so it cannot rot),
and 2 in [`tests/test_site_inference.py`](../../tests/test_site_inference.py) (the calculator's arithmetic replayed against `speculative.py` and `budget.py` through Node). (The count of 1,169 in journal 058 predates the 18 course tests.)
`test_speculative.py` covers: the n-gram drafter (longest suffix, most recent occurrence, no match, a continuation that runs into the suffix); `commit_greedy` on five hand cases and for every $k\le5$ and every position of the first wrong guess; **the oracle** (engine output equals plain decoding for every
positional variant × draft length 1, 2, 4; for a scripted drafter right or wrong at offsets none, 0, 1, 2, 3 × $k$ = 1, 3, 5; with arrivals; with chunked prefill and prefix caching, alone and together; with preemption); the caps (a draft never passes `max_new_tokens` or the context, a stop token inside a committed run ends the request there);
rollback (a table truncated across a block boundary; blocks and lengths consistent after every iteration; **the stored keys and values after a rollback equal a plain forward over the committed tokens**); the token budget binds and is respected; a draft is trimmed to free blocks and evicts nobody; the reported statistics; off by default;
sampling (a seeded request equals itself without speculation for six sampler settings × three corruptions, with the real n-gram drafter too; the generator is rewound to exactly one draw per committed token; `commit_sampled` equals plain sampling token by token); the rejection rule (exact output distribution equal to $p$ for 200 random pairs, a chi-square bound with its stated sample size
and a control that exceeds it); the closed form of the expected tokens per forward against the sum; `return_hidden`; and the MTP drafter (at every step its cached proposal equals the head run the training way over the whole sequence, with chunked prefill and through preemption; token-identical greedy for three attention variants; seeded sampling; one draft token only; refuses prefix caching; no head blocks leaked).

**23 planted bugs in the Python, all caught**: accept the first guess unconditionally; commit one fewer token; roll back one slot too few; no rollback; a draft may pass `max_new_tokens`; a draft may pass the context limit; ignore the token budget; do not rewind the generator; shift the uniform stream by one; the repetition penalty ignores the draft in its history;
feed the MTP head token $i$ instead of $i+1$; run the head on a position with no committed successor; verify positions off by one; accept with probability $p$ ignoring $q$; resample from $p$ instead of the residual; n-gram: first occurrence instead of most recent; n-gram: shortest suffix first; a finished request keeps committing; no drafter release on preemption; a wrong closed form;
count the bonus token as accepted; read the wrong columns of a left-padded row; the MTP drafter never observes decode steps. Three survived the first draft and each led to a stronger test (What went wrong, 2). The older tests pass unchanged except one config-ledger test, which now lists `speculative` and `num_draft_tokens` as wired by `bench_engine.py`; that is what pins the speculation-off default.

## Limits

- **One head, one draft token.** A chain of $D$ heads needs per-head caches with entries computed from the previous head's guess, which must be dropped on a rejection; not built, and no checkpoint here has depth > 1. There is no draft *model*, no Medusa/EAGLE heads and no tree verification.
- **The only MTP checkpoint is a 2-layer, 600-step character model** whose greedy text is a loop. This task shows the machinery is right (the head's cached, batched output equals the training-time computation) and cannot say how good MTP drafting is on a real model: that needs a trained head on a real model.
- **No adaptive draft length.** The data above says it is needed (sampled decoding loses at low acceptance).
- **Closed batches only.** A continuous workload (arrivals during decode) was not measured; the "slowest row" tail would not apply there.
- **The roofline numbers are estimates** under a uniform-routing assumption for experts (task 17 measures the real one), and our laptop does not reach its floors, so Part 7 of the math doc is a prediction for hardware that does, not a measurement.
- **Greedy equality is exact up to floating point**: a longer forward sums differently, so the logits differ in the last bits. In every measured run no token differed; there are no batch-invariant kernels, so there is no guarantee.
- One machine, one loaded session; no confidence intervals.

## Questions that might come to mind

**Does speculative decoding change what the model says?** Under greedy decoding the committed tokens are the model's own argmax given the committed prefix, so the answer is no, up to floating point. Under sampling the rule keeps the target distribution exactly (proof in the math doc), and here a seeded request even gets the same tokens.

**Why does the verify commit one token even if every guess is wrong?** The verify forward computes the model's own token at the first position anyway; committing it is free, so a verify never makes less progress than a plain step.

**Why is a sampled guess accepted so rarely?** A sampled token equals a given guess with probability $p(d)$. For a model whose next-token distribution is spread out that is small even when the guess is the likeliest token.

**Why did the batch not get the full speedup?** A closed batch runs until its slowest row finishes: rows with lower acceptance set the pace.

**Why not train an MTP head for the 300M model?** It is a training run on a GPU; the task is the engine, and the head is exercised end to end on the checkpoint that has one.

**What is a good drafter?** One whose guesses the model agrees with often (acceptance), that costs little (the n-gram search 0.01–0.13 ms; the MTP head about a quarter of an iteration on a tiny model), and that you can turn off when it stops paying.

## Sources

- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
- Chen, Borgeaud, Irving, Lespiau, Sifre, Jumper. *Accelerating Large Language Model Decoding with Speculative Sampling.* 2023. [arXiv:2302.01318](https://arxiv.org/abs/2302.01318).
- Saxena, A. *Prompt Lookup Decoding.* 2023. [github.com/apoorvumang/prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding).
- Gloeckle et al. *Better & Faster Large Language Models via Multi-token Prediction.* 2024. [arXiv:2404.19737](https://arxiv.org/abs/2404.19737); DeepSeek-AI. *DeepSeek-V3 Technical Report.* [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) (the MTP module of journal 028).
