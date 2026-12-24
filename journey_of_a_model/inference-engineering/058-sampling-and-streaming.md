# 058 — Per-request sampling and streaming: one random number per token, and what a stream must hold back

**Type:** implementation + experiment (task 13 of `.kiro/specs/inference-engineering/`; follow-up to [057](057-prefix-caching.md)) · **Date:** 2026-11-26

> **Full derivation:** [`docs/math/inference-engineering/058-sampling-and-streaming.md`](../../docs/math/inference-engineering/058-sampling-and-streaming.md) — inverse-CDF sampling by hand, why a request needs its own random stream,
> the UTF-8 arithmetic of a token that ends inside a character, what a stop string forces a stream to hold back, and the measurements.
> Reproduced by [`verify_058_sampling_and_streaming.py`](../../docs/math/inference-engineering/verify_058_sampling_and_streaming.py).
> **Try it:** step 13 of [the inference course](../../site/inference/13-sampling-and-streaming.html) has interactive versions of the two ideas below (inverse-CDF sampling, a character split across tokens, a stop string fed in pieces), computed live and checked against the Python by a test.

## TL;DR

- **What was built.** `SamplingParams` gained `seed` and `stop_strings`. A request with a seed owns a `torch.Generator` and draws exactly **one uniform number per sampled token** from it, so its output no longer depends on who shares its
  batch. [`qwenmoe/infer/streaming.py`](../../qwenmoe/infer/streaming.py) turns token ids into text a client can read as it is produced: `IncrementalDetokenizer` (never half a character), `StopStringFilter` (holds back what might still become
  a stop string), `TokenStream` (both, one per request) and `AsyncEngine` (an async iterator per request). `Engine(tokenizer=...)` puts the new text in each `Event`. Without a tokenizer, and without a seed, nothing changes.
- **Correct.** A seeded sampled request equals `generate()` driven by a generator with the same seed, for five sampler settings across every positional variant; a batch of eight requests with eight different settings gives each row what it gets
  alone; a seeded output is identical alone, with mates before and after it, under another global seed, and through a preemption. The streamed text equals decoding the ids, for every byte string of length 1 or 2 and for sampled random-byte models.
  Of 27 planted bugs, 27 are caught (one, found late, only after I added a test).
- **The boundary problem is invisible on English and fatal elsewhere.** On 300,000 characters of English, **no token on either model** decodes to a broken character. On five short non-English strings, **102 of our 148 tokens (68.9%)** do,
  against 4 of Qwen3's 58 (6.9%): ours was trained on ASCII-folded text and never merged a multi-byte character, so each CJK character costs three tokens, all broken alone. The incremental stream gives the original text in all 12 cases.
- **A seeded request is the same alone, batched and from `generate()`: 768 sampled tokens per condition, no divergence** (ours 20 requests, Qwen3 12; MPS fp32, where a batch changes the matmul shapes). By the rule of three that bounds a flip rate
  at about 0.4%, not zero.
- **Stop-string hold-back costs little.** A one-character stop string holds back nothing. For a 5-character one the stream withheld text after at most 10.6% of tokens, never more than 3 characters (the bound is 4), and in all eight runs the streamed
  text equals the full text cut at the first stop.
- **A design I replaced, and a trade I did not expect.** My first seeded sampler kept the generator on the CPU and copied the probabilities there for `torch.multinomial`. At Qwen3's 152k vocabulary that cost 1.9 ms per row against 1.3 for the
  inverse-CDF sampler that replaced it (3.1 against 1.2 in an earlier run). **On our 4k vocabulary the first design was cheaper** (0.22 against 0.38 ms). The replacement is a choice for large vocabularies, not a free win.
- **Sampled rows are not free.** Eight sampled rows cost 3.6 ms more than a greedy batch on ours (5.1% of its B=8 step) and **12.2 ms more on Qwen3 (11.6% of its step)**, mostly top-p sorting 152k logits per row.
- **Tests:** 1,169 passed, 2 skipped (+123 over 1,046).

## The question

Task 10's engine returns token ids, and its sampled requests draw from one global random generator. Two things a real API promises are missing. (1) A request that carries `seed=7` should produce the same tokens whatever else is in the
batch. (2) A client should receive *text*, incrementally, and be able to say "stop at this string". The questions: what does it take to make a seeded request independent of its batch-mates; what goes wrong when you turn tokens into
text one at a time; and what must a stream hold back so that it never shows something it would have to take back?

## Terms

| Term | Meaning |
|---|---|
| **Seed** | a number that fixes a request's random draws; with one, the same request gives the same tokens each time |
| **Inverse-CDF sampling** | draw one uniform number $u$ and return the first id whose cumulative probability exceeds it |
| **Detokenizing** | turning token ids back into text |
| **Replacement character (U+FFFD, `�`)** | what decoding gives for bytes that are not a complete character |
| **Hold-back** | text the stream has but does not show yet, because it might become part of a stop string |
| **Stop string** | text that ends the request; it and everything after are never shown |
| **Stream** | the text of one request, produced piece by piece |

```mermaid
flowchart LR
    LOG["logits for one row"] --> S["sample: one uniform number<br/>from the request's own generator"]
    S --> TOK["token id<br/>(kept in output_ids)"]
    TOK --> DET["incremental detokenizer<br/>keeps unfinished UTF-8 bytes"]
    DET --> FILT["stop-string filter<br/>holds back a possible prefix"]
    FILT -->|"text safe to show"| EV["Event.text → client"]
    FILT -->|"a stop string completed"| END["request ends: reason 'stop'<br/>held text and the stop string dropped"]
```

## How it works

- **Seeds.** `Engine.add_request` makes `torch.Generator().manual_seed(seed)` for a seeded request (on the CPU, so the numbers are the same on every device). `_sample_next(..., generator=g)` takes **one** `torch.rand(rows, 1)` from it and
  picks the id by `draw_from_cdf` (cumulative sum, then a search; math doc Part 1). No generator means `torch.multinomial` on the global generator, bit-identical to before.
- **Detokenizing.** A byte-level BPE token is a run of UTF-8 bytes; `ByteBPETokenizer.token_bytes` exposes them and an incremental UTF-8 decoder emits a character only when it is complete. A tokenizer that cannot give bytes (the Hugging
  Face one, the character tokenizer) takes the window path: decode the ids since the last clean boundary and hold back while the text ends in `�`.
- **Stop strings.** The filter holds the longest suffix of the text that is a proper prefix of some stop string; a piece that completes a match ends the request and drops the held text; the rule for several matches is "the one that ends first".
- **In the engine.** Each sampled token goes to its request's stream. A stop *token* id ends the request and is not shown (it is a control token); a stop string ends it with `finish_reason="stop"` after its last token was computed, so that token
  stays in `output_ids`. A request ended by its length, the context limit or a cancel releases whatever was held. All sampled rows are copied to the host in one transfer.
- **`AsyncEngine`** runs `Engine.step()` on the event loop's thread (the scheduler is not thread-safe, so a forward pass blocks other coroutines while it runs) and gives each request an async iterator; leaving the loop early cancels the request;
  an engine crash is raised in every waiting consumer instead of leaving them hanging.

## Part A — our 300M MoE

**What the boundary problem looks like.** Our vocabulary has 4,097 tokens and was trained on ASCII-folded text, so the only tokens that touch non-ASCII text are single bytes. Six strings written for this measurement (so the counts describe *those
strings*): 41 characters of English, accents, currency signs, Japanese and Chinese, Cyrillic and emoji. 102 of the 148 tokens for the five non-English strings decode to `�` alone. Each CJK character is three bytes and three tokens (13 characters, 39
tokens, all 39 broken alone, 26 of them silent in the stream: all but the byte that finishes each character). The streamed text equals the original in all six.

**Seeded requests.** 20 sampled requests (temperature 1, top-k 40, 24 tokens), each alone, in a batch of four with three other requests of different settings, and by `generate()` with the same seed: **20 of 20 identical**, and 20 of 20 for greedy.

**Hold-back in real text.** 16 sampled requests per stop set, up to 64 tokens:

| stop | ended by it | text held after | longest hold |
|---|---|---|---|
| `\n` | 15 / 16 | 0 of 483 tokens | 0 |
| `\n\n` | 0 / 16 | 15 of 1,024 (1.5%) | 1 |
| `. The` | 6 / 16 | 31 of 780 (4.0%) | 1 |
| `\n\n` and `. The` | 7 / 16 | 94 of 888 (10.6%) | 3 |

**Cost** (math doc Part 6d; ±20% drift on this loaded machine, so read ratios, not digits): our model's greedy batch takes one argmax for all rows, 0.18 ms; eight sampled rows with top-k and top-p cost 3.7 ms, which is 5.1% of the 70.06 ms decode step of
journal 053. The seeded generator adds about 0.11 ms per row over the global one.

## Part B — Qwen3-1.7B

**The boundary problem barely appears.** Qwen3's tokenizer was trained on multilingual text and merged most multi-byte characters: its 13 CJK characters are 9 tokens and none is broken alone. Across the five non-English strings 4 of 58 tokens (6.9%) are broken,
all in the emoji string (two of them silent). On 300,000 characters of English: 64,341 tokens, none broken. A server tested on English and on Qwen3 would never see the bug; one on our model with any non-ASCII text would see it at once.

**Seeded requests.** 12 sampled requests: **12 of 12 identical** across alone, batched and `generate()`, and 12 of 12 for greedy. Combined with Part A that is 768 sampled tokens per condition with no divergence.

**Hold-back.** The same four stop sets: 0% for one character, 1.2% (≤ 1 character held) for `\n\n`, 2.2% for `. The`, 5.4% for both, and 0 mismatches against the reference in all four.

**Cost.** One argmax for 8 rows is 1.17 ms; eight sampled rows (top-k and top-p, own generators) are **13.4 ms**, 11.6% of the 105.00 ms step of journal 053. A sort over 152k logits per row dominates; a seeded row costs 1.27 ms against 1.10 for a global-generator row.

### What carries over, and what does not

- **Carries over:** the seed-independence argument (it is about who draws which number, not about the model), the stop-string filter and its bound (they are text-only), the detokenizer's invariant.
- **Does not carry over:** how often the boundary problem bites (68.9% against 6.9% of tokens in non-English strings: it is a property of the *tokenizer*), the per-row sampling cost (vocabulary-dependent: 5.1% against 11.6% of a step), and which seeded sampler is cheaper (ours: the first design; Qwen3: the inverse-CDF one).
- **Not applicable:** nothing here depends on experts, so Part B runs the same code as Part A.

## What went wrong along the way

1. **My first seeded sampler cost more than it should have, at the vocabulary that matters.** I kept a CPU generator and copied the probabilities to the CPU for `torch.multinomial`: simple and device-independent. The benchmark's first Qwen3 run showed
   3.14 ms for a seeded top-k row against 1.13 for the same row with the global generator. A prototype that takes one uniform number from the CPU generator and finds the id on the device by a cumulative sum and a search took 0.97 ms (a throwaway microbenchmark, run twice:
   old 2.37 and 2.32 ms, new 0.99 and 0.97, global 0.82 and 0.80). I adopted it and, to make the comparison reproducible, put the first design into `bench_streaming.py`: it measures 1.87 ms against 1.27 on Qwen3. **And 0.22 against 0.38 ms on our model, where the
   first design was cheaper.** The change is a bet on large vocabularies, made on measurements from one loaded laptop.
2. **Two assertions in my first draft of the tests could not fail.** I wrote `... or True` on an engine-level check and on a multi-stop schedule while sketching, and only found them re-reading the file. Both now state exact expectations (the second
   is the one that proves the "ends first" rule on a one-character-at-a-time feed).
3. **"The first stop" has two meanings.** Defined as the earliest *start*, the result depends on how the text was cut: with stops `abcd` and `bc` and the text `abcd`, one chunk gives an empty result and one-character pieces give `a`. I found it writing the
   multi-stop test. The rule is now "the match that ends first, ties to the one that starts first", and the filter is checked against that rule on 1,679,620 (text, stop set, cutting) cases.
4. **One mutant survived, and it was not equivalent.** After the sampler change the mutation run caught 26 of 27: "do not scale `u` by the total of the cumulative sum" survived, because test probabilities sum to exactly 1. A float32 sum of 150,000 terms
   does not, so I added a test with weights that sum to 2.
5. **My first guess about silent tokens was backwards.** I asserted that a silent token is at least as common as a broken one. The data says the opposite: for `é` both bytes decode to `�` alone, but only the first is silent (the second finishes the
   character and speaks). The relation is *silent ≤ broken*, and it gave two checkable facts (CJK silent = tokens − characters; Cyrillic broken = 2 × silent).
6. **Browser testing found a real bug in the page.** The "chat turn marker" preset used newlines, and a single-line `<input>` silently strips them, so it ran on the wrong text; "one stop string per line" cannot hold a newline either. The fields now read `\n`,
   `\t` and `\\`. The same session found my own harness reusing stale element references, and that Orca's `select` fires no `input` event (the page now also listens for `change`).
7. **A wrong length in my own commentary.** I wrote "a 6-character stop" for `. The`, which is 5. The script's output says "bound 4".
8. **The machine was loaded** (load average 4–8, 11 GB of swap). Counts do not depend on it; the cost table does, so it carries a drift control that moved by up to 24%. The one-copy-instead-of-eight change shows −25% on ours with a control that moved −24%, and −12% against
   0% on Qwen3 in two runs: **unresolved**, kept because one transfer cannot cost more than eight.

## Tests

`uv run pytest -q`: **1,169 passed, 2 skipped** (+123 over 1,046). New: [`tests/test_streaming.py`](../../tests/test_streaming.py) (121): the detokenizer (the euro example, decoding each token alone corrupts it, a stream ending mid-character, the document separator,
a property over 12 seeds of random ids on both the bytes path and the window path, real text with merged multi-byte tokens); the filter (the exact held text, a held prefix released, the overlapping-prefix case, earliest *end*, the longer match when two end
together, a bound, and a property over 40 random stop sets and cuttings against `reference_truncate`); the engine with a stub runner (exact event texts for a limit, a stop string, a stop string that is the first text, a stop token with text held, two
requests, a cancel that releases held text, no tokenizer, validation); seeds (equal to `generate()` for five samplers × every variant, a mixed batch of eight, independence from batch-mates, preemption, different seeds differ, unseeded still global,
the global generator untouched, `draw_from_cdf` by hand, zero-probability tokens never drawn, `u` scaled by the total, one uniform per row, top-k and frequencies); streamed text of sampled byte models equals `decode(ids)`, also under preemption; and the
async iterator (concurrent requests, one chunk per iteration, an early exit cancels and frees blocks, a crash reaches the consumer, a tokenizer is required). [`tests/test_site_streaming.py`](../../tests/test_site_streaming.py) (2) runs the page's JavaScript
under Node against the real Python filter on 919 cases and the detokenizer on text at 1–4 bytes per token. **27 planted bugs in the Python are all caught, and 4 in the JavaScript.** The 1,046 older tests pass unchanged, which is what pins the no-seed, no-tokenizer default path.

## Limits

- **No HTTP server** (task 18). `AsyncEngine` runs the engine on the event loop's thread, so a forward pass blocks other coroutines.
- **Seeds are reproducible given the same logits.** A different device, dtype or batch shape can change the last bits; 768 tokens did not diverge here, but there are no batch-invariant kernels, so there is no guarantee.
- **Stop strings are matched on generated text only** (not the prompt), at token granularity: the token that completes a stop string is computed and counts as a generated token even though its text is hidden.
- **The sampler is a Python loop over rows**, each with a full sort for top-p: 12 ms per step at 8 rows on Qwen3. A batched sampler that groups rows with equal settings would cut it; not built.
- **The window method for tokenizers without bytes** is tested on random ids and on the real Qwen3 tokenizer's six strings, not on a corpus in several languages.
- **No `n > 1`, no log-probabilities, no logit bias, no JSON-mode constraint.**
- One machine, one loaded session; the cost table is the only timing here and it is ±20%.

## Questions that might come to mind

**Why not just seed the global generator for each request?** The global generator is shared by every row of every iteration; reseeding it per request would reset it in the middle of someone else's draws.

**Why does the request keep the token that completed the stop string?** The model had to compute it to learn that the text matched, and the ids are what the model produced. The stream hides the text, not the fact.

**Why hold back at all? Why not show the text and tell the client later?** A stream cannot be taken back: a client has already rendered or acted on what it was sent.

**Is the same character split across tokens a problem for stop strings?** Only if the filter worked on bytes. It works on text after the detokenizer, so a stop string that starts in the middle of a character waits for the character to finish (tested with `é!`).

**Why did you build a web page?** The two problems are easiest to understand by changing the input: type `€`, move the bytes-per-token slider, and the replacement characters appear and vanish. The page's logic is a port of the Python and a test replays the Python against it.

## Sources

- Devroye, L. *Non-Uniform Random Variate Generation.* Springer, 1986. [web edition](https://www.numerical.recipes/devroye/) (the inversion method, Chapter II).
- Yergeau, F. *UTF-8, a transformation format of ISO 10646.* RFC 3629, 2003. [rfc-editor.org/rfc/rfc3629](https://www.rfc-editor.org/rfc/rfc3629).
- Radford et al. *Language Models are Unsupervised Multitask Learners.* 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (byte-level BPE).
- Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022. [usenix.org](https://www.usenix.org/conference/osdi22/presentation/yu).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
