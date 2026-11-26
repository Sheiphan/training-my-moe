# 060 — Checkpoint: one oracle, every configuration

**Type:** checkpoint + test infrastructure (task 15 of `.kiro/specs/inference-engineering/`; follow-up to [059](059-speculative-decoding.md)) · **Date:** 2026-11-26

> **No new derived numbers, so no math doc.** Every count below is a count of tests or planted bugs, taken from a real run (the commands are in [Tests](#tests)). No timings, no model quality figures.

## TL;DR

- **What was built.** [`tests/test_engine_matrix.py`](../../tests/test_engine_matrix.py): the engine is run in every combination of *chunked prefill* (off/on) × *prefix caching* (off/on) × *speculation* (off / n-gram / MTP) × *pool size* (ample / tight enough to force preemption). In every combination each request must finish with exactly the tokens `generate()` produces for it alone. That is 20 valid combinations; MTP with prefix caching is the one the engine refuses, and the matrix tests the refusal.
- **A pass must mean the feature ran.** Each combination also asserts that its features did something (a prompt was split into chunks, the prefix cache hit, the drafter drafted, a request was preempted). A feature that sits idle would pass the token comparison and prove nothing.
- **What the test is worth, measured by breaking the code.** Nine bugs were planted one at a time in the scheduler, the prefix cache, chunking and the speculative rollback. The matrix caught 6. Two survivors are *equivalent* (they change nothing observable, see below). One needs a hash collision, which the prefix-cache test file already catches.
- **`CLAUDE.md`** now lists the `qwenmoe/infer/` layout as a list, has an inference commands block, and names this matrix as the oracle that a new engine feature must add an axis to.
- **Suite:** 1,322 passed, 2 skipped (was 1,293 + 2 before this task: the 29 new tests). `run_all_verify.py` 47/47.

## The question

Tasks 9-14 each added a feature and each tested it *alone* against `generate()`. Features interact: speculation writes keys and values that must be rolled back, and prefix caching registers blocks as they fill, so a block registered while it still holds a rejected guess would be poisoned. Preemption throws a request's cache away while a drafter holds state about it. Chunking changes which iteration a request's last prompt token is in. The checkpoint asks one question: **is there any combination where the engine and `generate()` disagree?**

## Terms

- **Oracle.** A trusted reference that says what the right answer is. Here it is `generate()` with the plain contiguous KV cache and greedy decoding (always take the highest-scoring token): no randomness, so "right" is a single token sequence. Why it is trusted: it is the code that existed before any engine work began, and the tests of tasks 6-8 compare the batched path against it.
- **Matrix test.** One test body run over the cross product of settings (pytest `parametrize`). Analogy: instead of checking each switch on a panel alone, you check the panel in every combination of switch positions.
- **Equivalent mutant.** A planted bug that does not change the program's behaviour (some other line already does the same job). A test cannot catch it and should not be blamed for it. See the table below.
- **Mutation check.** Deliberately breaking the code in one small way and confirming that a test fails. It is how this project shows a test *can* fail. It appeared as a lesson in an earlier journal (init_std 0.6, see [055](055-continuous-batching-engine.md)).
- **Preemption by recompute.** When the block pool runs out, a running request's blocks are freed and it goes back to the queue; it recomputes its cache later from its tokens ([055](055-continuous-batching-engine.md)).

## How it works

```mermaid
flowchart LR
    P[7 prompts, 4 slots] --> G["generate() alone, contiguous cache (oracle)"]
    P --> M{"engine configs<br/>chunked x prefix x spec x pool"}
    M --> E["engine output per request"]
    G --> C{{"equal?"}}
    E --> C
    M --> F["feature-ran asserts<br/>(chunks split, hits, drafts, preemptions)"]
    C --> R[pass or fail]
    F --> R
```

- **The prompts** ([test file](../../tests/test_engine_matrix.py)) are seven short strings over the character tokenizer. They are chosen so that every feature has something to do: three share a prefix of 12+ characters (prefix cache); one is exactly 16 characters (four full blocks of 4) and appears twice, so the second copy is admitted with its *whole prompt* already cached and the engine must still compute the last token; two are repetitive "ab ab ab…" so the n-gram drafter finds matches.
- **The pool.** "Ample" is 64 blocks. "Tight" is 11 blocks with 4 running requests, which makes the scheduler preempt; the test asserts that at least one preemption happened.
- **The model** has an MTP head (`mtp_depth=1`) so the MTP drafter can run on the same weights as every other combination; the trunk output, and so `generate()`, is unaffected by the head.
- **Outside the engine**, the same file checks that `generate_batch` with and without a paged pool agrees with `generate()` on three model variants, and that the four other attention/routing variants survive the heaviest combination (chunked + prefix + n-gram + tight pool).

## What went wrong along the way

1. **First draft: the prefix-cache half tested nothing under chunked prefill.** I added a "the prefix cache must hit" assertion, then lengthened the prompt list; it failed with 0 hits for `chunked + prefix`. The cache was fine (I traced registration iteration by iteration: 4 entries, lookup works). The cause was the schedule: only 4 requests run at once, and the first four prompts were the four that share a prefix, so they all started together with nothing cached; the unrelated prompts came after. Fix: order the prompts so unrelated ones fill the slots first and the sharing ones are admitted later. Lesson: an assertion that the feature ran is what found this; the token comparison alone passed.
2. **A gap the first mutation run found.** One planted bug (let a prefix hit cover the whole prompt, leaving nothing to compute) *survived* the first prompt set, because no prompt was block-aligned and fully cached. Adding the duplicated 16-character prompt closed it.

## The nine planted bugs

Each was applied alone to the source, the matrix run, and the file restored in a `finally`.

| Planted bug | Result |
|---|---|
| a prefix hit skips one token too many | caught |
| a prefix hit may cover the whole prompt (no token left to compute) | caught (after adding the aligned duplicate) |
| a chunk one short of the end counts as the end | caught |
| the MTP drafter is never fed the prompt's hidden states | caught |
| speculative rollback leaves one slot too many | caught |
| register a partially filled block in the prefix cache | caught |
| preemption does not reset `num_computed_tokens` | survived: **equivalent**, the scheduler's `_note_hit` sets it again on every admission |
| preemption does not reset `n_registered_blocks` | survived: **equivalent**, `_note_hit` sets it again too |
| prefix lookup stops comparing stored tokens (trusts the hash) | survived the matrix, caught by `test_forced_collisions_never_return_a_block_with_other_tokens` in [`test_prefix_cache.py`](../../tests/test_prefix_cache.py) (it forces collisions, which this matrix's real hash never produces) |

So 6 caught by the matrix, 2 equivalent, 1 caught by a different file. I did not verify that the two "equivalent" ones are equivalent by proof, only by reading that both admission paths in `scheduler.py` call `_note_hit`; a test that bypassed admission would distinguish them.

## Tests

- 29 new tests: 20 matrix combinations, 1 test that the n-gram drafter's guesses are sometimes right and sometimes wrong in this workload (otherwise acceptance and partial-accept rollback would be unexercised), 1 refusal test, 3 paged-versus-contiguous variants, 4 heaviest-combination variants.
- Full suite: `uv run pytest -q` gives **1,322 passed, 2 skipped** (before: 1,293 passed, 2 skipped). `uv run python docs/math/run_all_verify.py`: 47/47 PASS. `site/check_site.py`: 0 problems.
- The matrix runs in about 2 seconds on a laptop CPU (tiny model).

## Limits

- **Greedy only.** The matrix compares greedy tokens. Seeded sampling equivalence under speculation, streaming and preemption is tested in [`test_speculative.py`](../../tests/test_speculative.py) and [`test_streaming.py`](../../tests/test_streaming.py), not here.
- **A tiny character model on CPU.** It exercises the logic, not numerics at scale: on a 1.7B model in float32 on a GPU, equal greedy tokens depend on floating-point ties that a tiny model rarely hits (task 14 measured 0 differing tokens in 60 points, but that is a measurement, not a guarantee).
- **Seven prompts, one seed.** The random-arrival test in [`test_engine.py`](../../tests/test_engine.py) covers shapes this does not; this one covers feature *combinations*.
- **Quantization (task 16) is not an axis yet.** It will not be bit-equal to `generate()`, so it gets a different oracle (the converted model's own `generate()`), and the matrix will need a second row for it.

## Questions that might come to mind

**Why not test with random combinations instead of all 20?** The space is small enough to enumerate, and a failure names the exact combination (the test id is `chunked-prefix-spec-pool`).

**If each feature already had tests, what does this add?** Only interactions. The per-feature files cover each feature alone; the matrix's job is the cases where two features' invariants meet (rollback × block registration, preemption × drafter state, chunking × the last prompt token).

**Why does MTP refuse prefix caching instead of working?** A prefix-cache hit skips computing the prompt's first blocks, but the MTP head needs the trunk's hidden state at *every* position, and a hit has none for the skipped ones ([059](059-speculative-decoding.md)). The engine raises rather than silently drafting from missing state.

**Is a green matrix a proof?** No. It shows no counterexample in 20 combinations on seven prompts, and the mutation check shows it can fail on six kinds of bug.

## Sources

No paper: this entry is about this repository's own tests. The mutation-check idea is the standard practice of *mutation testing*; nothing here depends on a particular reference.
