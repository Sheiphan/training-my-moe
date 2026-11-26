# 058 — Per-request sampling and streaming: one random number per token, text a stream can show, and what a stop string must hold back

**Companion to** [journal 058](../../../journey_of_a_model/inference-engineering/058-sampling-and-streaming.md). Every number below is
reproduced by [`verify_058_sampling_and_streaming.py`](verify_058_sampling_and_streaming.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1–4) |
| **COMPUTED** | A deterministic run of the real `draw_from_cdf`, `Engine` (stub runner and tiny models), `IncrementalDetokenizer`, `StopStringFilter`, including two exhaustive checks (Parts 3 and 4) |
| **MEASURED** | 2026-11-26, one **loaded** laptop (load average 4–6, 11 GB of swap in use; MPS, torch 2.13.0, fp32). Counts do not depend on timing; the cost table (Part 6d) does, and says so |

## Part 1 — One random number per token: inverse-CDF sampling (HAND)

**Terms.** A *probability vector* $p_0,\dots,p_{V-1}$ is what softmax makes of the logits (after temperature, top-k, top-p and min-p have removed candidates, which sets their
probability to 0). *Sampling* picks id $i$ with probability $p_i$. The *cumulative distribution* is $c_i=p_0+\dots+p_i$.

**The method.** Draw one uniform number $u\in[0,1)$ and return the first id whose cumulative probability *exceeds* $u$:

$$\text{id}(u)=\min\{\,i : c_i>u\,\}.$$

**Why it is correct.** Id $i$ is returned exactly when $c_{i-1}\le u<c_i$, an interval of width $c_i-c_{i-1}=p_i$, and $u$ is uniform, so $\Pr[\text{id}=i]=p_i$. An id with $p_i=0$ owns the
empty interval $[c_{i-1},c_{i-1})$ and can never be returned. (This is the inversion method, in the textbook form of Devroye, 1986.)

**A worked example.** $p=(0.5,\;0,\;0.25,\;0.25)$, so $c=(0.5,\;0.5,\;0.75,\;1.0)$ and the intervals are $[0,0.5)$, $[0.5,0.5)=\varnothing$, $[0.5,0.75)$, $[0.75,1)$:

| $u$ | first $i$ with $c_i>u$ | id |
|---|---|---|
| 0.0 | $c_0=0.5>0$ | 0 |
| 0.49 | $c_0=0.5>0.49$ | 0 |
| 0.5 | $c_0=0.5\not>0.5$, $c_1=0.5\not>0.5$, $c_2=0.75>0.5$ | **2** (id 1 is skipped) |
| 0.74 | $c_2=0.75>0.74$ | 2 |
| 0.75 | $c_2=0.75\not>0.75$, $c_3=1>0.75$ | 3 |
| 0.999 | $c_3=1>0.999$ | 3 |

`draw_from_cdf` returns the same six ids. Over 40,000 uniforms from one seeded generator the counts are $[19922,\,0,\,10044,\,10034]$, frequencies $[0.4980,\,0,\,0.2511,\,0.2509]$, each within four standard
errors $\sqrt{p(1-p)/N}$ of its probability, and id 1 never appears.

**Two details a real implementation needs.** (1) The total is $c_{V-1}$, not exactly 1: a float32 cumulative sum of 150,000 terms ends a hair away from 1, so the target is $u\cdot c_{V-1}$. With weights
$(1,1)$ (total 2) the draws for $u=0.25,\,0.49,\,0.5,\,0.75$ are $0,0,1,1$, which a code that forgot the total would get wrong. (2) $u\cdot c_{V-1}$ can round up to $c_{V-1}$, and then no id exceeds it. The search returns the
position past the end; clamping to the last id would be wrong when the last ids have probability 0 (a top-k filter makes that the usual case), so the code sends that case to the most probable id.

**Why not `torch.multinomial`?** It would work, but a per-request generator then has to live on the device `multinomial` runs on, or the probabilities have to be copied to the generator's device every token. Here
the generator stays on the CPU, one float moves to the device, and the search runs where the logits are. Part 6d measures what the copy would cost.

## Part 2 — Why a request needs its own random stream (HAND, then the real engine)

With one global generator every sampled token takes the next number from the same stream. Request $X$'s $k$-th token then uses the $(k+m_k)$-th number, where $m_k$ is how many tokens $X$'s batch-mates sampled before
it, and $m_k$ depends on who else is in the batch and how the iterations interleave. A **private generator, advanced once per sampled token**, makes $X$'s $k$-th token a function of $X$'s own $k$-th number and
its own logits, and of nothing else.

The real engine, a tiny two-layer model (`init_std=0.6`, so its logits are not flat), temperature 1, nine new tokens, prompt `"the quick"`:

| run | tokens |
|---|---|
| no seed, alone (global seed 0) | `[13, 20, 4, 12, 20, 5, 5, 12, 26]` |
| no seed, three sampled mates (global seed 0) | `[12, 18, 4, 22, 14, 6, 4, 17, 6]` |
| seed 7, alone | `[13, 7, 21, 22, 5, 6, 22, 17, 1]` |
| seed 7, three sampled mates | `[13, 7, 21, 22, 5, 6, 22, 17, 1]` |

The unseeded request changes when it gets company; the seeded one does not, nor does it change under another global seed, and seed 8 gives a different output. After the nine tokens the request's generator
has advanced by exactly nine uniform numbers (its state equals a fresh generator's after nine draws): **one per sampled token, never more**, which is what makes the stream independent of everything else. The same holds
through preemption by recompute: in a pool so small that one request was evicted, request 0 (seed 7) produced the tokens it produces unpreempted. A recompute re-prefills and samples only the *next* token, so no number is drawn twice.

**What this does not promise.** The token is a function of the logits as well as the number. If the logits differ in the last bits because the batch had a different shape, a number that lands within that
difference of an interval edge could pick a different id. Part 6b counts how often that happened (never, in these runs).

## Part 3 — A token can end inside a character (HAND, then the real detokenizer)

**Terms.** UTF-8 writes a character as one to four *bytes*. The first byte (the *lead* byte) says how many: `0xxxxxxx` is one byte; `110xxxxx` starts two; `1110xxxx` three; `11110xxx` four. Every later byte
(a *continuation* byte) is `10xxxxxx`. A byte-level BPE (journals 007 and 039) works on these bytes, so a token is a run of bytes that need not end on a character boundary.

**One character.** The euro sign is U+20AC $=0010\,000010\,101100$ in 16 bits. Three-byte form:

$$\underbrace{1110}_{\text{lead}}\,0010\;\;\underbrace{10}_{\text{cont.}}\,000010\;\;\underbrace{10}_{\text{cont.}}\,101100\;=\;\texttt{E2 82 AC}.$$

A tokenizer with no merge for it makes three tokens, 226, 130, 172. Decoding each alone, Python's `errors="replace"` gives `U+FFFD` for each (a lead byte alone, or a continuation alone, is not a character). For `"5€!"`:

| token | 53 (`5`) | 226 | 130 | 172 | 33 (`!`) |
|---|---|---|---|---|---|
| decode alone | `5` | `�` | `�` | `�` | `!` |
| incremental detokenizer shows | `5` | (nothing) | (nothing) | `€` | `!` |

Sent as it is decoded, the stream would read `5���!` and nothing the client can do repairs it. The detokenizer keeps the unfinished bytes and shows a character only when its last byte arrives. At the end of
the stream any unfinished bytes are shown as `U+FFFD`, as decoding the whole sequence at once would.

**The invariant, and its check.** For any token ids, the concatenation of everything the detokenizer shows, plus `flush()`, equals `decode` of the whole sequence. This is checked exhaustively on **72,651 byte strings**: all
$256$ of length 1, all $256^2$ of length 2, and $19^3$ of length 3 drawn from 19 bytes that cover every class (ASCII, continuation, each lead-byte range, and the never-valid `0xF5` and `0xFF`). Invalid sequences
are in the set on purpose: a sampled byte model emits them.

**Tokenizers that expose no bytes.** The Hugging Face tokenizer and the character tokenizer have only `decode`. For them the detokenizer decodes the ids since the last clean boundary and holds back while the text ends in
`U+FFFD` (the *window* method). It is tested equal to the byte method on random ids.

## Part 4 — What a stop string must hold back (HAND, then the real filter)

**The problem.** The client chose a stop string, say `STOP`. The model produces text a piece at a time. When `ST` arrives, showing it would be wrong if `OP` follows, because a stream cannot be taken back. So the filter
withholds the longest suffix of the text so far that is a *proper prefix* of a stop string, and shows the rest. If the held text turns out to complete a match, it and the stop string are dropped; if not, it is released.

Stop `STOP`, three pieces:

| fed | buffer (held + fed) | shown | held | stopped |
|---|---|---|---|---|
| `ab ST` | `ab ST` | `ab ` | `ST` | no |
| `O` | `STO` | (nothing) | `STO` | no |
| `P and more` | `STOP and more` | (nothing: the text before the match is empty) | (nothing) | **yes** |

**Why the longest suffix, and why only a suffix.** A match that is not yet complete must start somewhere in the text, and everything from its start to the end is a proper prefix of the stop string, so it is a suffix
of the buffer. Holding the *longest* such suffix therefore covers every possible start, and characters before it can never begin a match (so showing them early is safe). With stop `aab` and text `aaab`: after `aaa`
the suffixes that begin `aab` are `aa` (and `a`); holding only the shortest, `a`, would show a second `a` that the match consumes. Held `aa`, the filter shows `a`, then `b` completes `aab`, and the total shown, `a`,
is the text cut at the match. **Bound:** what is held is a proper prefix of some stop string, so it is at most $\max_s|s|-1$ characters long. The delay costs a few characters, and only while the text really looks like the start of a stop string.

**Which match wins.** With several stop strings, or a piece that contains more than one match, the rule must not depend on how the text was cut into pieces. The rule is: stop at the match that **ends
first**, ties to the one that starts first (so the longer string when two end together), and show the text before its start. Stops `abcd` and `bc`, text `abcd`: `bc` ends at position 3 and `abcd` at 4, so the result is `a`,
whether `abcd` arrives in one piece or one character at a time. (Choosing the earliest *start* instead would give an empty result for one cutting and `a` for the other.) Stops `cd` and `bcd`, text `abcd`: both end at 4,
the longer starts first, the result is `a`.

**The check.** `reference_truncate` states the rule one character at a time. The filter is compared with it on **1,679,620 cases**: every text of length 0 to 7 over `{a, b, c}`, each of 10 stop sets (including overlapping
ones such as `aab`, `aa` with `bcb`, and three strings), and **every way of cutting the text into pieces** ($2^{n-1}$ cuts). In every case the output equals the reference, and the held text never exceeds $\max_s|s|-1$.

## Part 5 — The engine, event by event (COMPUTED)

The engine feeds each sampled token to its request's stream and puts the new text in the event. A stub runner that always continues $a,b,c,\dots$ (prompt token 0 gives tokens 1, 2, 3, 4, 5 = `b c d e f`) makes the schedule
checkable by hand:

| request | event texts | ends | text shown in total |
|---|---|---|---|
| stop string `defz`, limit 5 tokens | `b`, `c`, (held `d`), (held `de`), `def` | length | `bcdef` |
| stop string `def`, limit 9 | `b`, `c`, (held), (held), (nothing: the match) | stop | `bc` |
| stop string `bc` | (held `b`), (nothing: the match) | stop | (nothing) |
| stop token 4 (`e`) and stop string `dxyz` | `b`, `c`, (held `d`), `d` | stop | `bcd` |

Reading the rows: in the first, `d e f` could all begin `defz`, so they are held; the token limit ends the request and the last event releases them, because they were ordinary text. In the second `def` completes
the stop string: the request ends **after** its last token was computed (the token stays in `output_ids`; the model had to compute it to learn the text matched), and the held text and the stop string are dropped.
In the fourth the stop *token* is a control token: it ends the request, is kept in the ids, and is not shown; the text held at that moment is released.

A sampled byte-level model closes the loop: four requests of 24 sampled tokens from a model whose vocabulary has multi-byte merges give streamed text equal to `decode(ids)` for all four, including 44 replacement
characters that are really in the decoded text (random bytes are often invalid, and the stream shows exactly what `decode` shows).

## Part 6 — Measured on both models (MEASURED)

Part A is our 300M MoE (a 4,097-token vocabulary from a BPE trained on ASCII-folded text, so it never merged a multi-byte character). Part B is Qwen3-1.7B (151,669 tokens, a tokenizer trained on multilingual text).
All figures: `scripts/bench_streaming.py`, one loaded laptop (load average 4–6), fp32 on MPS.

### (a) How often a token ends inside a character

Six strings written for this test (so the counts describe *these strings*, not a corpus); "broken alone" is a token whose own decode contains U+FFFD, "silent" is a token the incremental stream shows nothing for.

| string | chars | ours: tokens | broken alone | silent | Qwen3: tokens | broken alone | silent |
|---|---|---|---|---|---|---|---|
| English | 41 | 10 | 0 | 0 | 9 | 0 | 0 |
| accents (`é è ï ç ü ñ`) | 41 | 29 | 12 | 6 | 15 | 0 | 0 |
| currency (`€ £ ¥`) | 34 | 23 | 7 | 4 | 16 | 0 | 0 |
| Japanese and Chinese | 13 | 39 | **39** | 26 | 9 | 0 | 0 |
| Cyrillic | 22 | 38 | 32 | 16 | 9 | 0 | 0 |
| emoji | 22 | 19 | 12 | 9 | 9 | 4 | 2 |

Over the five non-English strings, **102 of our 148 tokens (68.9%) decode to U+FFFD alone**, against 4 of Qwen3's 58 (6.9%). The structure shows in the counts: each CJK character is 3 bytes and our vocabulary has no
merge for any, so 13 characters are 39 tokens, all broken alone and 26 (= 39 − 13: all but the byte that finishes each character) silent. Cyrillic letters are 2 bytes: 32 broken alone and 16 silent, one silent byte per letter.
Decoding each token alone corrupts every one of these strings on our model, and the emoji string on Qwen3 (4 tokens); the incremental stream gives exactly the original text in all twelve cases, with no U+FFFD.
On 300,000 characters of English corpus **no token on either model is broken alone** (87,033 tokens for ours, 64,341 for Qwen3): the boundary problem is invisible on English and fatal on everything else, which is why it
is easy to ship a server that has it.

### (b) Is a seeded request the same whoever shares its batch?

Each request: temperature 1, top-k 40, 24 new tokens, seeded. Run (i) alone in the engine, (ii) in a batch of four with three other requests (different prompt lengths, greedy or sampled with other temperatures and top-p, other
seeds), and (iii) by `generate()` driven by a generator with the same seed.

| model | mode | requests | alone = batched | alone = `generate()` |
|---|---|---|---|---|
| ours | sampled | 20 | 20 | 20 |
| ours | greedy | 20 | 20 | 20 |
| Qwen3 | sampled | 12 | 12 | 12 |
| Qwen3 | greedy | 12 | 12 | 12 |

**768 sampled tokens per condition, no divergence.** On CPU this is exact by construction (the same logits, the same number). On MPS a batch changes the matmul shapes, so the logits may differ in the last bits and a number
landing within that difference of an interval edge could pick another id: in these 768 draws it did not happen. That bounds the rate, it does not make it zero: by the rule of three the 95% upper bound is about 3 in 768 (0.4%).

### (c) What a stop string holds back, in real text

16 sampled requests per row (temperature 0.8, top-k 40, up to 64 tokens), 32-token prompts from the corpus. "Held" counts tokens after which some text was withheld.

| stop string(s) | ours: ended by it | tokens streamed | held after | max held | Qwen3: ended by it | tokens streamed | held after | max held |
|---|---|---|---|---|---|---|---|---|
| `\n` | 15 / 16 | 483 | 0 (0%) | 0 | 8 / 16 | 784 | 0 (0%) | 0 |
| `\n\n` | 0 / 16 | 1,024 | 15 (1.5%) | 1 | 5 / 16 | 839 | 10 (1.2%) | 1 |
| `. The` | 6 / 16 | 780 | 31 (4.0%) | 1 | 5 / 16 | 787 | 17 (2.2%) | 1 |
| `\n\n` and `. The` | 7 / 16 | 888 | 94 (10.6%) | 3 | 9 / 16 | 776 | 42 (5.4%) | 1 |

A one-character stop string can never be the start of a longer match, so it holds nothing back: the cost of hold-back is zero until the stop string is longer than one character. Even for a 5-character string the hold was at most 3
characters (bound: 4) and happened after at most 10.6% of tokens. In all eight runs the streamed text equals the full text cut at the first stop (`reference_truncate`): **0 mismatches**.

### (d) What one sampled token costs

Median of 100 calls after 20 warm-ups, ms. A greedy batch takes one argmax for all rows; a sampled row has its own settings and its own generator, so the engine draws row by row. The last line of each column repeats the first as a
**drift control**: the machine moved by about ±20% during the run, so differences smaller than that are not claims.

| | ours (vocab 4,097) | Qwen3 (vocab 151,936) |
|---|---|---|
| greedy: one argmax for 8 rows | 0.176 | 1.165 |
| one row, top-k 40, global generator | 0.263 | 1.096 |
| one row, top-k 40, own generator (inverse CDF) | 0.376 | 1.272 |
| one row, top-k 40, first design (CPU generator, `multinomial`) | 0.216 | 1.873 |
| 8 rows, top-k + top-p, a host copy per row | 3.747 | 13.394 |
| 8 rows, top-k + top-p, one host copy for all | 2.807 | 11.792 |
| control: greedy again | 0.133 (−24%) | 1.188 (+2%) |

Reading it. (1) The own generator costs +0.11 ms per row on ours and +0.18 on Qwen3 over the global one. (2) The **first design**, which kept the generator on the CPU and copied the probabilities there for
`torch.multinomial`, was cheaper on our small vocabulary (−0.16 ms per row) and dearer on Qwen3's (+0.60 ms here; 3.1 against 1.2 ms in an earlier run, see the journal). The copy grows with the vocabulary, a device kernel
grows less, so the right choice depends on the model, and the inverse-CDF design was chosen for the large-vocabulary case. (The "first design" line here leaves its id on the CPU, so it slightly under-states what the engine's version paid.)
(3) Eight sampled rows cost **3.6 ms more than a greedy batch on ours (5.1% of the 70.06 ms B=8 step of journal 053) and 12.2 ms more on Qwen3 (11.6% of its 105.00 ms step)**. On Qwen3 most of that is top-p sorting 152k logits
per row. (4) Copying the tokens to the host once instead of once per row: −25% here on ours, but the control moved −24%; −12% on Qwen3 here against 0% in an earlier run. **Not resolved**; the change is kept because it cannot
cost more (one transfer, not eight).

## Questions that might come to mind

**Why a generator per request instead of seeding the global one before each request?** The global generator is shared by every row of every iteration. Seeding it per request would reset it in the middle of someone else's draws; a private
generator advanced once per token is the only way for two requests in the same iteration to be independent.

**Why does a stop string that completes still keep its last token in the ids?** The model had to compute the token to learn that the text matched. The stream hides the text; the ids are what the model produced (and what a
prefix cache or a log would want).

**Is the text before a stop string ever delayed more than `len(stop) - 1` characters?** No: what is held is a proper prefix of a stop string, so it is at most `max(len(s)) - 1` characters long. A byte-level token can add
a second kind of delay, an unfinished character, which the detokenizer holds for at most 3 more bytes (UTF-8 characters have at most 4).

**What if a client disconnects?** Leaving the `async for` early cancels the request, and its blocks go back to the pool at the start of the next iteration (a test).

**Why not decode the whole sequence every token and send the difference?** It also works, at a cost that grows with the length (each step decodes everything again), and it needs the same care at the end of the text: the difference
can be a `U+FFFD` that the next token rewrites.

## Symbols

| Symbol | Meaning |
|---|---|
| $p_i$, $c_i$ | probability of id $i$, and the cumulative probability $p_0+\dots+p_i$ |
| $u$ | a uniform number in $[0,1)$ |
| $V$ | vocabulary size |
| $s$ | a stop string; $\lvert s\rvert$ its length |
| held | the suffix of the text so far that is a proper prefix of some stop string |

## Sources

- Devroye, L. *Non-Uniform Random Variate Generation.* Springer, 1986. [web edition](https://www.numerical.recipes/devroye/) (the inversion method, Chapter II).
- Yergeau, F. *UTF-8, a transformation format of ISO 10646.* RFC 3629, 2003. [rfc-editor.org/rfc/rfc3629](https://www.rfc-editor.org/rfc/rfc3629).
- Radford et al. *Language Models are Unsupervised Multitask Learners.* 2019. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (byte-level BPE).
- Qwen Team. *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388); model [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [057 Prefix caching](057-prefix-caching.md) · next: [059 Speculative decoding](059-speculative-decoding.md) →

**This doc adds to the architecture:** inverse-CDF sampling from one uniform number per token, why a request needs its own random stream, the UTF-8 arithmetic of a token that ends inside a character, and what a stop string forces a stream to hold back. (Code: `qwenmoe/infer/streaming.py, qwenmoe/model/generate.py, qwenmoe/infer/engine.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Streaming: per-request seeds, stop strings, incremental detokenization | [058 · Part 3 — A token can end inside a character (HAND...](058-sampling-and-streaming.md#part-3--a-token-can-end-inside-a-character-hand-then-the-real-detokenizer) | [journal 058](../../../journey_of_a_model/inference-engineering/058-sampling-and-streaming.md) | [`qwenmoe/infer/streaming.py:133`](../../../qwenmoe/infer/streaming.py#L133) |

**Verified by:** [`verify_058_sampling_and_streaming.py`](verify_058_sampling_and_streaming.py) (`uv run python docs/math/inference-engineering/verify_058_sampling_and_streaming.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 055's engine and 007's byte-level BPE**; Part A is `SCALE_300M` (a 4,097-token vocabulary that merged no multi-byte character), Part B is Qwen3-1.7B (052; 152k tokens). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-059). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["058 · Sampling and streaming"]
    DESC["<b>What this doc adds:</b><br/>inverse-CDF sampling from one uniform number per token,<br/>why a request needs its own random stream, the UTF-8<br/>arithmetic of a token that ends inside a character, and<br/>what a stop string forces a stream to hold back"]
  end
  subgraph G_data["Data and tokens"]
    TOK["BPE tokenizer"]
    DATA["Data pipeline: pack, split, windows"]
    IDS["input_ids"]
  end
  subgraph G_model["Model"]
    EMB["Embedding"]
    FNORM["final RMSNorm"]
    HEAD["lm_head (tied to embedding)"]
    AUXC["combine aux losses (mean over layers)"]
    MTP["MTP heads: extra-token prediction"]
  end
  subgraph G_block["Decoder block x L"]
    N1["attn_norm (RMSNorm)"]
    POS["Positional: NoPE / RoPE / ALiBi"]
    ATTN["Attention: GQA, causal softmax"]
    MLA["MLA: latent-compressed KV (alt. to GQA)"]
    SDPA["Fused SDPA path"]
    QKN["QK-norm: RMSNorm on q, k"]
    DOCM["Document-boundary mask"]
    KVC["KV cache + position offset"]
    R1["residual add: x + attention"]
    N2["moe_norm (RMSNorm)"]
    ROUTER["Router: softmax, top-k"]
    EXPERTS["Routed SwiGLU experts"]
    SHARED["Shared expert (every token)"]
    AUXLOSS["Load-balancing aux loss"]
    SIG["Sigmoid scoring + router z-loss"]
    SEQBAL["Per-sequence balance loss"]
    BATCH["Batched expert dispatch"]
    R2["residual add: x + MoE"]
  end
  subgraph G_train["Training"]
    LOSS["Cross-entropy next-token loss"]
    OPT["AdamW + backward + step"]
    CLIP["param groups, tuned AdamW, grad clipping"]
    LR["LR schedule: warmup, stable, decay floor (WSD)"]
    MUON["Muon optimizer (hidden matrices)"]
    INIT["Principled init: trunc-normal, depth-scaled"]
    AUTOCAST["bf16 autocast"]
    ZLOSS["Output z-loss"]
    GACC["Gradient accumulation (fair re-match)"]
    SAMPLER["StepOffsetSampler + checkpoint retention"]
  end
  subgraph G_infer["Inference"]
    GEN["generate(): decode loop"]
    SAMP["min-p + repetition penalty"]
    STREAM["Streaming: per-request seeds, stop strings, incremental detokenization"]
    BUDGET["KV budget + decode roofline: bytes, FLOPs, floor"]
    BENCH["Benchmark harness: percentiles, open vs closed loop"]
    PROF["Decode profile: 60 host syncs per step"]
    PADMASK["Per-row positions + padding mask"]
    MOEPAD["MoE token_mask: pads never reach the router"]
    REAL["Real model: dense Qwen3-1.7B via hf_import"]
    BATCHGEN["Batched generation: slots, padding waste, roofline check"]
    PAGED["Paged KV cache: blocks, block tables, gather"]
    ENGINE["Continuous-batching engine: scheduler, preemption"]
    CHUNK["Chunked prefill: long prompts beside decode rows"]
    PREFIX["Prefix cache: chained block keys, verified hits, LRU"]
  end
  subgraph G_tool["Analysis and tooling"]
    SCALE["Scaling utils: count_params, Chinchilla budget"]
    ABL["Multi-seed bands, param-matched d_ff"]
    BUDG["MoE budget note"]
    PRES["BASELINE_V2 / FINEGRAINED presets"]
    BAL["Expert load, CV, routing entropy"]
    SPREAD["Attention-logit spread"]
    CAP["Capacity check: params, memory, KV"]
    ROOF["MFU + roofline: why the MoE dispatch is slow"]
  end
  POS --> ATTN
  TOK -->|encode| IDS
  DATA -->|windows| IDS
  IDS --> EMB
  EMB --> N1
  N1 --> ATTN
  ATTN --> R1
  EMB -.->|skip| R1
  N1 -.->|or| MLA
  MLA -.-> R1
  SDPA -.->|same result| ATTN
  QKN -.->|norm q,k| ATTN
  DOCM -.->|block cross-doc| ATTN
  IDS -.->|eos ids| DOCM
  KVC -.->|reuse K,V| ATTN
  R1 --> N2
  N2 --> ROUTER
  N2 --> SHARED
  ROUTER -->|top-k| EXPERTS
  EXPERTS --> R2
  SHARED --> R2
  R1 -.->|skip| R2
  SIG -.->|scoring| ROUTER
  BATCH -.->|same result| EXPERTS
  ROUTER --> AUXLOSS
  AUXLOSS --> AUXC
  ROUTER --> SEQBAL
  SEQBAL --> AUXC
  R2 --> FNORM
  FNORM --> HEAD
  R2 --> MTP
  MTP -->|extra losses| LOSS
  HEAD -->|logits| LOSS
  DATA -->|targets| LOSS
  HEAD --> ZLOSS
  ZLOSS --> LOSS
  AUXC --> LOSS
  LOSS -->|grads| CLIP
  CLIP --> OPT
  CLIP --> MUON
  LR -.->|lr| OPT
  LR -.->|lr| MUON
  GACC -.->|loss / G| LOSS
  INIT -.-> EMB
  INIT -.-> ATTN
  INIT -.-> EXPERTS
  AUTOCAST -.->|whole forward| EMB
  HEAD -->|logits| GEN
  GEN -.->|append token| IDS
  SAMP -.-> GEN
  GEN -.-> KVC
  ROUTER -.-> BAL
  ATTN -.-> SPREAD
  STREAM -.->|merges, faster| TOK
  STREAM -.->|int32 tokens| DATA
  SAMPLER -.->|window offsets| DATA
  ROOF -.->|explains its cost| BATCH
  BUDGET -.->|sizes its bytes| KVC
  GEN -.->|timed by| BENCH
  BUDGET -.->|floor to compare| BENCH
  BENCH -.->|gap to explain| PROF
  PROF -.->|its syncs + re-stacking| BATCH
  PADMASK -.->|hides padding| ATTN
  PADMASK -.->|per-row positions| POS
  MOEPAD -.->|drops pads first| ROUTER
  PADMASK -.->|same batch| MOEPAD
  REAL -.->|same arithmetic| BUDGET
  REAL -.->|contrast: device-bound| PROF
  PADMASK -.->|makes ragged batches exact| BATCHGEN
  MOEPAD -.->|pads out of routing| BATCHGEN
  BUDGET -.->|floor per batch size| BATCHGEN
  REAL -.->|Part B model| BATCHGEN
  BATCHGEN -.->|same batch, paged storage| PAGED
  KVC -.->|same protocol, same K/V| PAGED
  BUDGET -.->|bytes it reserves| PAGED
  PAGED -.->|one block table per request| ENGINE
  BATCHGEN -.->|static -> continuous| ENGINE
  PADMASK -.->|ragged decode rows| ENGINE
  ENGINE -.->|same scheduler, smaller steps| CHUNK
  PAGED -.->|chunks write into blocks| CHUNK
  PAGED -.->|shares full blocks| PREFIX
  CHUNK -.->|prefill starts at any token| PREFIX
  ENGINE -.->|admission looks up a prefix| PREFIX
  ENGINE -.->|each event carries text| STREAM
  TOK -.->|token_bytes| STREAM
  DESC ~~~ TOK
  classDef foundation fill:#bfdbfe,stroke:#1d4ed8,color:#1f2937
  classDef modern fill:#bbf7d0,stroke:#15803d,color:#1f2937
  classDef evaluation fill:#e9d5ff,stroke:#7e22ce,color:#1f2937
  classDef hardware fill:#fed7aa,stroke:#c2410c,color:#1f2937
  classDef inference fill:#fecdd3,stroke:#be123c,color:#1f2937
  classDef cur fill:#fde68a,stroke:#b45309,stroke-width:4px,color:#111827,font-weight:bold
  classDef desc fill:#FBF9F3,stroke:#9ca3af,color:#111827,text-align:left
  class TOK,DATA,IDS,EMB,FNORM,HEAD,AUXC,N1,POS,ATTN,R1,N2,ROUTER,EXPERTS,SHARED,AUXLOSS,R2,LOSS,OPT,GEN,SCALE foundation
  class MTP,MLA,SDPA,QKN,DOCM,KVC,SIG,SEQBAL,BATCH,CLIP,LR,MUON,INIT,AUTOCAST,ZLOSS,SAMP modern
  class GACC,ABL,BUDG,PRES,BAL,SPREAD,CAP evaluation
  class SAMPLER,ROOF hardware
  class BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX inference
  class STREAM cur
  class DESC desc
```

**How we got here (every doc up to and including this one):**

| | math doc | journal | what it added |
|---|---|---|---|
|  | [004 Attention (GQA)](../qwen-moe-from-scratch/004-attention-gqa.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/004-attention-gqa.md) | scaled dot-product attention with grouped K/V heads, the positional transform and the causal mask |
|  | [005 MoE layer](../qwen-moe-from-scratch/005-moe-layer.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/005-moe-layer.md) | the router, top-k selection, routed SwiGLU experts, the shared expert and the load-balancing aux loss |
|  | [006 Full model](../qwen-moe-from-scratch/006-full-model-assembly.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/006-full-model-assembly.md) | token embedding, pre-norm residual wiring, the final norm, the tied head and the cross-layer aux-loss combine; attention and MoE appear here as black boxes |
|  | [007 Tokenizers](../qwen-moe-from-scratch/007-tokenizers.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/007-tokenizers.md) | text to `input_ids`: byte-level BPE and the char tokenizer |
|  | [008 Data pipeline](../qwen-moe-from-scratch/008-data-pipeline.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/008-data-pipeline.md) | packing documents, train/val split, fixed slices and the shifted `(x, y)` windows |
|  | [009 Scaling utilities](../qwen-moe-from-scratch/009-scaling-law-utilities.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/009-scaling-law-utilities.md) | parameter counting (total vs active), the compute-optimal budget and throughput calibration |
|  | [010 Training loop](../qwen-moe-from-scratch/010-training-loop.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/010-training-loop.md) | the next-token cross-entropy loss, backward pass and AdamW step, carried through a real `Trainer.fit` |
|  | [011 Inference and generation](../qwen-moe-from-scratch/011-inference-generation.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/011-inference-generation.md) | the autoregressive decode loop (greedy, temperature, top-k, top-p) |
|  | [016 MLA attention](../qwen-moe-from-scratch/016-mla-attention.md) | [journal](../../../journey_of_a_model/qwen-moe-from-scratch/016-mla-attention.md) | Multi-Head Latent Attention: K/V compressed to a small latent, an alternative to GQA |
|  | [018 Optimizer hardening](../moe-modernization/018-optimizer-hardening.md) | [journal](../../../journey_of_a_model/moe-modernization/018-optimizer-hardening.md) | param groups (decay vs no-decay), tuned AdamW and gradient clipping |
|  | [019 LR schedule (WSD)](../moe-modernization/019-lr-schedule-wsd.md) | [journal](../../../journey_of_a_model/moe-modernization/019-lr-schedule-wsd.md) | warmup, stable and decay phases with a non-zero floor |
|  | [020 Muon optimizer](../moe-modernization/020-muon-optimizer.md) | [journal](../../../journey_of_a_model/moe-modernization/020-muon-optimizer.md) | orthogonalized momentum for the hidden weight matrices, AdamW for the rest |
|  | [021 Fused attention (SDPA)](../moe-modernization/021-fused-attention-sdpa.md) | [journal](../../../journey_of_a_model/moe-modernization/021-fused-attention-sdpa.md) | `F.scaled_dot_product_attention` as a drop-in for the explicit path |
|  | [022 QK-norm](../moe-modernization/022-qk-norm.md) | [journal](../../../journey_of_a_model/moe-modernization/022-qk-norm.md) | RMSNorm on each head's q and k before the scores, bounding the attention logits |
|  | [023 Principled init](../moe-modernization/023-principled-initialization.md) | [journal](../../../journey_of_a_model/moe-modernization/023-principled-initialization.md) | truncated-normal init and depth-aware scaling of the residual-writing projections |
|  | [024 Mixed precision and z-loss](../moe-modernization/024-mixed-precision-and-z-loss.md) | [journal](../../../journey_of_a_model/moe-modernization/024-mixed-precision-and-z-loss.md) | bf16 autocast for the forward pass and the output z-loss regularizer |
|  | [025 Sigmoid routing and router z-loss](../moe-modernization/025-moe-routing-sigmoid-and-router-z-loss.md) | [journal](../../../journey_of_a_model/moe-modernization/025-moe-routing-sigmoid-and-router-z-loss.md) | sigmoid expert scoring, the router z-loss and the config-driven aux weight |
|  | [026 Per-sequence balance loss](../moe-modernization/026-per-sequence-balance-loss.md) | [journal](../../../journey_of_a_model/moe-modernization/026-per-sequence-balance-loss.md) | DeepSeek-V3's complementary balance loss computed per sequence |
|  | [027 Batched expert dispatch](../moe-modernization/027-batched-expert-computation.md) | [journal](../../../journey_of_a_model/moe-modernization/027-batched-expert-computation.md) | run all experts in one batched op instead of a Python loop |
|  | [028 Multi-Token Prediction](../moe-modernization/028-multi-token-prediction.md) | [journal](../../../journey_of_a_model/moe-modernization/028-multi-token-prediction.md) | extra heads predicting tokens further ahead, chained causally |
|  | [029 KV cache](../moe-modernization/029-kv-cache.md) | [journal](../../../journey_of_a_model/moe-modernization/029-kv-cache.md) | append-and-reuse of K/V, the position offset and the mask that makes cached decoding exact |
|  | [030 Sampling controls](../moe-modernization/030-min-p-and-repetition-penalty.md) | [journal](../../../journey_of_a_model/moe-modernization/030-min-p-and-repetition-penalty.md) | min-p sampling and the repetition penalty |
|  | [031 Document-boundary masking](../moe-modernization/031-document-boundaries.md) | [journal](../../../journey_of_a_model/moe-modernization/031-document-boundaries.md) | stop attention crossing `<eos>` boundaries inside a packed sequence |
|  | [032 Multi-seed and param-matched ablations](../moe-modernization/032-multi-seed-and-param-matched-ablations.md) | [journal](../../../journey_of_a_model/moe-modernization/032-multi-seed-and-param-matched-ablations.md) | noise bands over seeds and bisecting `d_ff` to match parameter counts |
|  | [033 MoE budget note](../moe-modernization/033-ablation-menu-and-moe-budget-note.md) | [journal](../../../journey_of_a_model/moe-modernization/033-ablation-menu-and-moe-budget-note.md) | the sparse-MoE compute-budget bound between 20x active and 20x total |
|  | [034 Modernized presets](../moe-modernization/034-modernized-presets.md) | [journal](../../../journey_of_a_model/moe-modernization/034-modernized-presets.md) | the parameter-budget algebra behind `BASELINE_V2` and `FINEGRAINED` |
|  | [035 Balance metrics](../moe-modernization/035-modernized-presets-training-run.md) | [journal](../../../journey_of_a_model/moe-modernization/035-modernized-presets-training-run.md) | expert load, coefficient of variation and routing entropy |
|  | [036 Attention-logit spread](../moe-modernization/036-attention-logit-spread.md) | [journal](../../../journey_of_a_model/moe-modernization/036-visualizations-for-the-modernized-model.md) | the `spread` metric across depth and input scale |
|  | [037 Capacity check](../moe-modernization/037-scale-presets-and-capacity-check.md) | [journal](../../../journey_of_a_model/moe-modernization/037-scale-presets-and-capacity-check.md) | will it fit: parameter, optimizer-state, activation and KV-cache arithmetic |
|  | [038 Gradient accumulation](../moe-modernization/038-gradient-accumulation-fair-rematch.md) | [journal](../../../journey_of_a_model/moe-modernization/038-gradient-accumulation-fair-rematch.md) | why naively accumulating micro-batches changes the aux loss, and the fair re-match |
|  | [039 Incremental BPE and streaming prep](../moe-modernization/039-bpe-incremental-counts-and-streaming.md) | [journal](../../../journey_of_a_model/moe-modernization/039-real-pretraining-data-and-a-usable-bpe.md) | the pair table updated instead of recounted, and why block-wise encoding equals whole-corpus encoding (conditionally) |
|  | [041 Step-offset sampler, long-run arithmetic](../moe-modernization/041-step-offset-sampler-and-long-run-arithmetic.md) | [journal](../../../journey_of_a_model/moe-modernization/041-a-run-that-survives-the-night.md) | a seed mixer, with-replacement coverage and duplicates, validation coverage, checkpoint bytes and retention |
|  | [044 MFU and the roofline](../moe-modernization/044-mfu-and-the-roofline.md) | [journal](../../../journey_of_a_model/moe-modernization/044-forty-five-minutes-on-a-real-h100.md) | FLOPs per token, MFU from measured throughput, the profile shares, bytes-moved vs bandwidth, and the capacity-factor tail |
|  | [047 KV budget and the decode roofline](047-kv-budget-and-the-roofline.md) | [journal](../../../journey_of_a_model/inference-engineering/047-the-kv-budget-and-the-decode-roofline.md) | KV bytes per token (GQA and MLA), the weight bytes a decode step reads, FLOPs per token, arithmetic intensity, the batch ceiling and crossover |
|  | [048 Percentiles, queues and the baseline](048-percentiles-queues-and-the-baseline.md) | [journal](../../../journey_of_a_model/inference-engineering/048-the-benchmark-harness-and-the-baseline.md) | TTFT/TPOT/ITL, percentile interpolation and when p99 is resolved, Poisson arrivals, Lindley's queue recursion, Pollaczek-Khinchine, and the measured `generate()` baseline |
|  | [049 Where the decode step goes](049-where-the-decode-step-goes.md) | [journal](../../../journey_of_a_model/inference-engineering/049-where-the-decode-step-goes.md) | host-device syncs counted per operator, the cost of one sync, re-stacking traffic, what hooks and the profiler can and cannot resolve, and an estimated step budget |
|  | [050 Ragged batches: positions and masks](050-ragged-batches-positions-and-masks.md) | [journal](../../../journey_of_a_model/inference-engineering/050-per-row-positions-and-padding-masks.md) | left-padded layout of three prompts, why RoPE/ALiBi ignore a constant shift, the padding mask of one row, and where per-row positions are actually needed |
|  | [051 The MoE ignores padding](051-moe-ignores-padding.md) | [journal](../../../journey_of_a_model/inference-engineering/051-moe-routing-ignores-padding.md) | what a pad token does to a router's load counts, balancer, aux loss and expert reads, and the masked path that removes it |
|  | [052 A real model through the same engine](052-a-real-model-through-the-same-engine.md) | [journal](../../../journey_of_a_model/inference-engineering/052-a-real-model-through-the-same-engine.md) | Qwen3-1.7B's parameters by hand, its configuration next to ours, floors and how far each model runs above its own, and parity with transformers |
|  | [053 Batched generation](053-batched-generation.md) | [journal](../../../journey_of_a_model/inference-engineering/053-batched-generation.md) | slot accounting for a left-padded batch, the expected width of a ragged batch, experts touched, the floor per batch size against measured step times on both models, and what was excluded |
|  | [054 The paged KV cache](054-paged-kv-cache.md) | [journal](../../../journey_of_a_model/inference-engineering/054-paged-kv-cache.md) | internal fragmentation by hand (at most b-1 slots per sequence), reserved-vs-live memory for three schemes on a seeded mixed-length workload, block-table indexing, the gather layout of a ragged batch, and what the gather costs against torch.cat |
|  | [055 Continuous batching](055-continuous-batching.md) | [journal](../../../journey_of_a_model/inference-engineering/055-continuous-batching-engine.md) | a three-request timeline under static and continuous batching, admission and preemption arithmetic, the expected slot waste of a static batch, and what the engine bought against both baselines |
|  | [056 Chunked prefill](056-chunked-prefill.md) | [journal](../../../journey_of_a_model/inference-engineering/056-chunked-prefill.md) | a long prompt split into chunks beside decode rows (scheduler arithmetic), chunk and block boundaries, a two-parameter cost model of an iteration, and why a p99 over all gaps can get worse while the worst gap improves |
|  | [057 Prefix caching](057-prefix-caching.md) | [journal](../../../journey_of_a_model/inference-engineering/057-prefix-caching.md) | chained block keys and why a block's key includes its parent, verified hits and forced collisions, what a hit saves (the cap, idle blocks a hit revives), the exact maximum a shared-prefix workload can save, and how release order decides what eviction strands |
| **▶** | [058 Sampling and streaming](058-sampling-and-streaming.md) | [journal](../../../journey_of_a_model/inference-engineering/058-sampling-and-streaming.md) | inverse-CDF sampling from one uniform number per token, why a request needs its own random stream, the UTF-8 arithmetic of a token that ends inside a character, and what a stop string forces a stream to hold back |

<!-- arch-evolution:end -->
