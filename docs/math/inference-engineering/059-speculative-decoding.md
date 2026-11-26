# 059 — Speculative decoding: one weight read, several tokens, and why the output does not change

**Companion to** [journal 059](../../../journey_of_a_model/inference-engineering/059-speculative-decoding.md). Every number below is
reproduced by [`verify_059_speculative_decoding.py`](verify_059_speculative_decoding.py).

| Tag | Meaning |
|---|---|
| **HAND** | Worked on paper first, then asserted against the real code (Parts 1–4, 6b) |
| **COMPUTED** | A deterministic run of the real `commit_greedy`, `commit_sampled`, `rejection_step`, `BlockTable.truncate`, `Engine` (a stub model with a known answer, and a tiny real model with an MTP head) |
| **ESTIMATED** | Arithmetic from the roofline and a stated routing assumption, not a run (Part 7) |
| **MEASURED** | 2026-11-26, one **loaded** laptop (MPS, torch 2.13.0, fp32), `scripts/bench_speculative.py`. Counts of tokens do not depend on timing; every time does, and says so (Part 8) |

## Part 1 — One verify forward, committed by hand (HAND)

**The problem it attacks.** A decode step reads every weight to produce one token per request (math doc 052). The weights are read once however many tokens are fed, so if a step could be handed *more than one token per
request* the same read would be shared by all of them. The trouble is that the next token is not known until it has been computed. **Speculative decoding** guesses it: a cheap **drafter** proposes the next $k$ tokens
$d_1\dots d_k$, and the model then runs **one** forward over $[c,\,d_1,\dots,d_k]$ ($c$ the last committed token), $k+1$ positions that all sit at known places.

**What each position says.** The model's logits at position $i$ are its distribution for the token *after* the $i$-th input. Under greedy decoding call the argmax $t_i$ ("the model's own token"):

| position | input | the model's token | compared with |
|---|---|---|---|
| 0 | $c$ | $t_0$ | $d_1$ |
| 1 | $d_1$ | $t_1$ | $d_2$ (only meaningful if $d_1$ was right: it was fed as if it were) |
| 2 | $d_2$ | $t_2$ | $d_3$ |
| 3 | $d_3$ | $t_3$ | the bonus token, used only if all three guesses were right |

**The rule.** Let $m$ be the number of leading guesses that equal the model's token ($d_j=t_{j-1}$ for $j=1..m$). Commit $t_0,\dots,t_m$: that is $m$ accepted guesses plus **one token of the model's own**, the first place the
guess went wrong, or the bonus $t_k$ if none did. Between 1 and $k+1$ tokens are committed, **never 0**, so a verify never makes less progress than a plain step.

**A worked example.** Guesses $[4,2,5]$; the model's own tokens at the four positions $[4,2,3,1]$. Compare: $4=4$ yes, $2=2$ yes, $5\ne3$ no, so $m=2$ and the commit is $t_0,t_1,t_2=[4,2,3]$: two accepted guesses, then the
model's own token where the third guess was wrong. `commit_greedy([4,2,3,1],[4,2,5])` returns $[4,2,3]$, and for $k=0..5$ and every position of the first wrong guess the number committed is exactly (position + 1), or $k+1$ if
nothing was wrong.

**Why the output is the same as plain greedy.** Every committed token is *the model's own argmax given the tokens before it*, and those tokens were either committed earlier or were guesses that equal what the model said. The
only place a guess is trusted is as the *input* to a later position, and a position is used only when every guess before it matched, so its input is the real prefix. The rule therefore reproduces plain greedy decoding **exactly in
exact arithmetic**. In floating point the verify forward sums a different number of terms per matmul than a one-token step, so the logits differ in the last bits; if two candidates were within that difference the argmax could flip.
Part 8 counts how often it did.

**Through the engine.** A stub model whose answer is always (last token + 1) mod 16 makes one step checkable by hand. Prompt $[1..6]$, first token 7 from the prefill, then a verify with guesses $[8,9,11]$ (the model says
8, 9, 10, 11): the engine commits **[8, 9, 10] in one iteration**, drafted 3, accepted 2, acceptance rate $2/3$, 3.00 tokens for that row-forward, and the finished request equals the run without speculation,
$[7,8,\dots,14]$.

## Part 2 — Rolling back a verify that wrote past what was kept (HAND, then the real `BlockTable` and `Engine`)

The verify forward **wrote** keys and values for all $k+1$ fed positions. Only the committed ones are valid: a rejected guess was written, and its position is wrong.

**The invariant.** After every engine iteration a running request's cache holds every token but the last (the last one is fed next time), so its table length is $\text{len(tokens)}-1$. With $L$ committed tokens before a
step, the scheduler gives the fed token one slot ($L$ slots held), the draft takes $k$ more, and after committing $c$ tokens the table is cut back to $L+c-1$.

**Worked example** (block size 4, $L=7$, $k=3$):

| moment | slots | blocks ($\lceil\text{slots}/4\rceil$) |
|---|---|---|
| after the previous step: all but the last of 7 tokens | 6 | 2 |
| fed token's slot, then the draft: $6+1+3$ | 10 | **3** |
| commit $c=1$ (rejected at once): keep $L+c-1=7$ | 7 | **2**: one block returns to the pool |
| commit $c=2,3,4$: keep 8, 9, 10 | 8, 9, 10 | 2, 3, 3 |

`BlockTable.truncate` (written in task 9 for this) does it: extend to 10 → 3 blocks, `truncate(7)` → 2 blocks, pool in use 2. Through the engine, guesses $[9,10,11]$ against the model's 8 commit $[8]$ with 7 slots held and 2 blocks in use:
the third block was freed in the same iteration.

**What a draft is not allowed to do.** It is *opportunistic*: it takes only the token budget the iteration did not use (`max_num_batched_tokens` minus what the scheduler planned), only the free blocks (an
`OutOfBlocks` shortens the draft, never evicts a request), and at most what the request can still use: $k\le\min(\text{num\_draft\_tokens},\ \text{max\_new\_tokens}-\text{generated}-1,\ \text{max\_seq\_len}-L-1)$, so a verify
cannot commit past `max_new_tokens` or the model's context.

## Part 3 — Expected tokens per forward (HAND)

Suppose every guess is accepted independently with probability $\alpha$ (a model: Part 8 compares it with measured acceptance). The run of accepted guesses has length $m$ with

$$P(m=j)=\alpha^{j}(1-\alpha)\ \ (j<k),\qquad P(m=k)=\alpha^{k},$$

and the forward commits $m+1$ tokens, so

$$E(\alpha,k)=\sum_{j=0}^{k}P(m=j)(j+1)=1+\alpha+\alpha^{2}+\dots+\alpha^{k}=\frac{1-\alpha^{k+1}}{1-\alpha}\qquad(k+1\ \text{if}\ \alpha=1).$$

(The second form: the verify commits token number $j+1$ exactly when the first $j$ guesses were accepted, probability $\alpha^j$; the sum of these indicator probabilities is the expected count. The leading 1 is the model's own
token.)

**Worked by hand, $\alpha=0.8,\ k=4$:** $P(m)=(\tfrac15,\tfrac4{25},\tfrac{16}{125},\tfrac{64}{625},\tfrac{256}{625})$, sum 1. $E=1\cdot\tfrac15+2\cdot\tfrac4{25}+3\cdot\tfrac{16}{125}+4\cdot\tfrac{64}{625}+5\cdot\tfrac{256}{625}$.
Over the common denominator 625: $625+500+400+320+256=2101$, so $E=\tfrac{2101}{625}=3.3616$. The closed form $(1-0.8^5)/0.2=0.67232/0.2=3.3616$. A simulation of 200,000 forwards with independent acceptance 0.8 gives 3.3580.

| $\alpha$ | $k=1$ | $k=2$ | $k=4$ | $k=8$ |
|---|---|---|---|---|
| 0.2 | 1.200 | 1.240 | 1.250 | 1.250 |
| 0.5 | 1.500 | 1.750 | 1.938 | 1.996 |
| 0.8 | 1.800 | 2.440 | 3.362 | 4.329 |
| 0.95 | 1.950 | 2.853 | 4.524 | 7.395 |

**Two meanings of "acceptance".** $\alpha$ is the chance one guess is accepted *given the guesses before it were*. The engine reports `accepted / drafted`, and a guess after the first rejection is never tested, so it counts as not accepted: under the
independent model that ratio is $(E-1)/k$. For $\alpha=0.8,\ k=4$ it is $\tfrac{2101/625-1}{4}=\tfrac{369}{625}=0.5904$, not 0.8. A long draft that fails early reports a low rate even when its per-guess quality is high; the tables below report
`accepted / drafted` and say so.

The ceiling as $k$ grows is $1/(1-\alpha)$: 5 for $\alpha=0.8$, so a long draft stops paying (k=4 already gives 67% of it) and a *low* $\alpha$ is hopeless at any length ($\alpha=0.2$ never exceeds 1.25 tokens per forward).

## Part 4 — Why the rejection rule keeps the target distribution (HAND, then the real functions)

When decoding is **sampled**, "the model's own token" is a *draw*, and the draft must not bias it. The standard rule (Leviathan, Kalman and Matias, 2023; Chen et al., 2023): the drafter draws its guess $d\sim q$ from a distribution $q$.
The target's distribution at that position is $p$. **Accept** $d$ with probability $\min(1,\,p(d)/q(d))$. **Otherwise** draw the replacement from the *residual* $\max(0,\,p-q)$ renormalised.

**Proof that the committed token is $\sim p$, for any $q$.** For a token $x$:

$$P(\text{out}=x)=\underbrace{q(x)\min\!\Big(1,\tfrac{p(x)}{q(x)}\Big)}_{d=x\ \text{and accepted}\ =\ \min(p(x),q(x))}+\;P(\text{reject})\cdot\frac{\max(0,p(x)-q(x))}{Z}.$$

$P(\text{reject})=\sum_d q(d)\big(1-\min(1,p(d)/q(d))\big)=\sum_d\big(q(d)-\min(p(d),q(d))\big)=1-\sum\min(p,q)$, and $Z=\sum\max(0,p-q)=\sum\big(p-\min(p,q)\big)=1-\sum\min(p,q)$. They are equal, so their ratio is 1
and $P(\text{out}=x)=\min(p(x),q(x))+\max(0,p(x)-q(x))=p(x)$. ∎ ($\sum\min(p,q)$ is also the probability a guess is accepted: how well the drafter's distribution overlaps the model's.)

**Two worked pairs.** $p=(0.5,\,0.25,\,0.15,\,0.10)$.

| | $q$ | $\min(p,q)$ | accept prob. $\sum\min$ | residual $\max(0,p-q)$ | $Z$ | out $=\min+(1-\sum\min)\cdot\text{res}/Z$ |
|---|---|---|---|---|---|---|
| close | $(0.4,\,0.3,\,0.2,\,0.1)$ | $(0.4,\,0.25,\,0.15,\,0.1)$ | 0.9 | $(0.1,\,0,\,0,\,0)$ | 0.1 | $(0.4+0.1,\,0.25,\,0.15,\,0.1)=p$ |
| far | $(0.05,\,0.05,\,0.1,\,0.8)$ | $(0.05,\,0.05,\,0.1,\,0.1)$ | 0.3 | $(0.45,\,0.2,\,0.05,\,0)$ | 0.7 | $(0.05+0.45,\,0.05+0.2,\,0.1+0.05,\,0.1)=p$ |

The real `rejection_output_distribution` (a sum over every possible draft token: no sampling) equals $p$ for both, and over 1,000 random $(p,q)$ pairs on 7 tokens the largest $|\text{out}-p|$ is $3.3\times10^{-16}$.

**A draft that is one definite token.** Both drafters here propose a single token, a point mass $q=\delta_d$. The rule says: accept with probability $\min(1,p(d)/1)=p(d)$; otherwise draw from $p$ with $d$ removed and renormalised
(for $d=2$: $(\tfrac{10}{17},\tfrac5{17},0,\tfrac2{17})$). That is the same as: **draw $t\sim p$ with the uniform number $u$, commit $t$, and call the guess accepted when $t=d$.** $P(t=d)=p(d)$, and given $t\ne d$, $t$ has the distribution of
$p$ conditioned on $t\ne d$, which is the residual. So "sample, then compare" *is* the rule, and one uniform number does both jobs. The engine uses this form (`commit_sampled`), which is why Part 5 holds.

**The statistical test the spec asks for.** A vocabulary of 4, $N=40{,}000$ draws through the real `rejection_step` with the drafter's $d$ drawn from $q$, Pearson's $\chi^2=\sum(\text{count}-Np)^2/(Np)$ against the 99.9th percentile of
$\chi^2$ with 3 degrees of freedom (16.27, from the table: a correct sampler fails one run in a thousand; the seed is fixed so the test is deterministic):

| $q$ | counts | $\chi^2$ |
|---|---|---|
| close | 20109, 9911, 6045, 3935 | 2.78 |
| far | 19851, 10023, 6054, 4072 | 2.94 |
| point mass on id 2 | 19914, 10024, 6063, 3999 | 1.09 |
| **control: no verification** (the draft used as is) | | **218,728** |

The control matters: a bound is only a test if a wrong sampler exceeds it, and the unverified draft misses by four orders of magnitude.

## Part 5 — A seeded request gets the same tokens with speculation (COMPUTED)

Task 13 gave each seeded request its own generator and one uniform number per sampled token. `commit_sampled` takes position $i$'s probabilities (temperature, top-k, top-p, min-p, and the repetition penalty with the history
*as plain decoding would have it* at that position: the tokens so far plus the guesses before $i$), draws the token with the $i$-th uniform of the request's stream, commits tokens until the first that differs from the guess, and
**rewinds the generator and advances it by exactly the number of tokens committed**. Rejected positions' numbers are given back.

Six positions of 13 logits, temperature 0.9, top-k 6, seed 21: plain sampling draws $[6,12,0,2,7,3]$.

| guesses | committed | generator draws |
|---|---|---|
| perfect | $[6,12,0,2,7,3]$ | 6 |
| wrong at offset 2 | $[6,12,0]$ | 3 |
| wrong at once | $[6]$ | 1 |

Every committed run is a prefix of plain sampling's tokens, and the generator state afterwards equals the state after the same number of plain draws. So a *seeded* sampled request produces **the very tokens it would without
speculation** (the tests check this for six sampling configurations, two drafters and three corruptions), not merely tokens with the right distribution. An unseeded request uses the global generator and is reproducible neither way.

## Part 6 — The two drafters

**Prompt lookup (`NgramDrafter`, no weights).** Take the last $n$ committed tokens, find the same $n$-gram earlier in the context (longest $n\le3$ first; the most recent earlier occurrence wins ties) and propose what
followed it. Context $[5,6,7,8,9,5,6]$: the last two tokens $(5,6)$ occurred at index 0 and $7,8,9,5$ followed, so the proposal is $[7,8,9,5]$. Context $[1,2,3,4,3,9,1,2,3]$: the 3-gram $(1,2,3)$ occurred once, followed by 4;
the 1-gram $(3)$ later, followed by 9; the longer match wins, so $[4]$. Nothing repeats in $[10,11,12,13]$: **no draft**, and the row is an ordinary decode, which costs nothing. It guesses well where text repeats (quoting, code, boilerplate,
a model stuck in a loop) and not at all in fresh text.

### Part 6b — What the MTP head is fed (HAND indexing, COMPUTED)

`QwenMoEModel._mtp_losses` (journal 028): head 1 at position $i$ fuses the trunk's pre-final-norm hidden state of position $i$ with the **embedding of token $i+1$**, runs one attention + FFN block, and predicts token
$i+2$. So the head is not given the logits and not the token at its own position. For a drafter, after the model has committed $t_0\dots t_L$ the head's last input pair is **(hidden of $t_{L-1}$, embedding of $t_L$)**, and it proposes the
token after $t_L$. A drafter handed any other pair (say the embedding of $t_{L-1}$) still produces a token, and accepts almost nothing, which is the failure design.md warns about.

The head's attention also reads the fused states of every *earlier* position, so each position $i<L-1$ needs its pair cached. `MTPDrafter` keeps a paged cache of its own (its own pool, the same block size), appends after every forward the
positions whose hidden state **and** next token are both committed, and stores the head's output at the last one as the next step's draft. A hidden state computed from a *rejected* guess is never fed to the head.

Check on a tiny real model with a head: at each of six steps the drafter's stored proposal (incremental, cached, batched) equals the head run **the training way** over the whole committed sequence:

| step | committed tokens | drafter | whole-sequence head |
|---|---|---|---|
| 1 | $[3,8,1,14,9,2,1]$ | 24 | 24 |
| 2 | $[\dots,1,17]$ | 4 | 4 |
| 3 | $[\dots,4,15]$ | 17 | 17 |
| 4 | $[\dots,25]$ | 5 | 5 |
| 5 | $[\dots,13]$ | 10 | 10 |
| 6 | $[\dots,7]$ | 18 | 18 |

The head gives **one** draft token (one head). A chain of $D$ heads would give $D$, but head 2's cache holds entries computed from head 1's *guess*, which must be dropped on rejection: not built, and no checkpoint here has depth > 1.
A prefix-cache hit skips positions the trunk never computed, so the head would have a gap there; the engine refuses `prefix_caching` with the MTP drafter.

## Part 7 — What a longer forward costs, by the roofline (ESTIMATED; hardware numbers MEASURED)

Speedup is tokens per forward divided by what the forward costs: $S=E(\alpha,k)\,/\,c$, with $c=T_{\text{verify}}/T_{\text{decode}}$. A roofline time is $\max(\text{bytes}/\text{bandwidth},\ \text{FLOPs}/\text{peak})$. For $B$ requests a decode
step moves the weights once and does $B$ tokens of arithmetic; a verify of $k+1$ tokens each moves the weights once (but **more of the experts**) and does $(k+1)B$ tokens of arithmetic.

**This laptop, measured:** bandwidth 213.4 GB/s (best of 20 copy runs), fp32 matmul peak 6.81 TFLOP/s (ridge 31.9 FLOP/byte). **The model:** `SCALE_300M`, 8 routed experts per layer, top-2, 10 layers. One token reads
$(54{,}343{,}424+10\cdot2\cdot3{,}538{,}944)\cdot4=500{,}489{,}216$ bytes and costs 253,193,728 FLOPs at context 96; a sequence's KV cache is 1,966,080 bytes.

**Experts touched, under an assumption.** If each token picked its top-2 experts uniformly at random, an expert is missed by one token with probability $1-2/8=\tfrac34$ and by $n$ tokens with $(\tfrac34)^n$, so $n$ tokens touch
$8\,(1-(\tfrac34)^n)$ experts per layer: 2.00 for one token, 3.50 for two, $8(1-\tfrac{243}{1024})=\tfrac{781}{128}=6.1016$ for five, 7.92 for sixteen. (The real router is not uniform; task 17 measures it. This is an assumption, and it is the
reason Part 7 is labelled ESTIMATED.)

| $B$ | $k$ | memory ms | compute ms | step ms | $c$ |
|---|---|---|---|---|---|
| 1 | 0 | 2.354 | 0.037 | 2.354 | 1.000 |
| 1 | 2 | 4.096 | 0.112 | 4.096 | 1.740 |
| 1 | 4 | 5.075 | 0.186 | 5.075 | **2.156** |
| 4 | 4 | 6.345 | 0.744 | 6.345 | 1.355 |
| 8 | 4 | 6.399 | 1.488 | 6.399 | 1.091 |
| 16 | 4 | 6.472 | 2.976 | 6.472 | 1.008 |
| 32 | 4 | 6.620 | 5.952 | 6.620 | 1.000 |
| 64 | 2 | 6.915 | 7.142 | 7.142 | 1.033 (compute-bound) |
| 64 | 4 | 6.915 | 11.903 | 11.903 | **1.721** (compute-bound) |

**Two effects.** (1) For a MoE at small $B$ a longer verify reads *more weights*: one request decodes with 2 experts per layer, but five tokens touch about 6 of 8, so the step moves 2.2× the bytes ($c=2.16$ at $B=1,k=4$). From $B=8$ the experts are all touched
anyway and the extra tokens are nearly free. (2) At large $B$ the extra tokens are extra arithmetic. A step with all experts read and 64 contexts takes as long to compute as to stream at $n^*=186$ tokens, so $B=64,k=4$ (320 tokens) is compute-bound and pays for every
draft token, while $B=64,k=2$ (192) is just over the line. **This is why speculative decoding helps less (or hurts) at high batch sizes**: once the batch alone keeps the device busy, there is no idle bandwidth left for the drafts to
use, and a rejected token is pure waste.

**Break-even acceptance** $\alpha^*$, where $E(\alpha^*,k)=c$ (below it the draft costs more than it returns), by bisection:

| $B$ | $k=2$ | $k=4$ |
|---|---|---|
| 1 | $c=1.740$, $\alpha^*=0.495$ | $c=2.156$, $\alpha^*=0.562$ |
| 4 | $c=1.323$, $\alpha^*=0.257$ | $c=1.355$, $\alpha^*=0.263$ |
| 16 | $c=1.008$, $\alpha^*=0.008$ | $c=1.008$, $\alpha^*=0.008$ |
| 64 | $c=1.033$, $\alpha^*=0.032$ | $c=1.721$, $\alpha^*=0.427$ |

So on a device that reaches its memory floor, a MoE needs a *good* drafter at batch 1 ($\alpha>0.56$ for $k=4$), almost any drafter in the middle, and a good one again at very large batch. **A caveat that decides how to read Part 8:** these are *floors*; our model does not reach them on this laptop. Journal 052 measured our 300M's batch-1 decode step at **10.98× its 2.30 ms floor**: the step is bound by host overhead (about 60
synchronisations and hundreds of small operations), not by the weight stream, so the extra experts of a longer verify are hidden under time the device spends waiting for the host. Qwen3-1.7B on the same laptop runs at **1.29× its floor** (31 ms of
real weight traffic that the host queues in 5.4 ms), which makes it the cleaner test of this section's arithmetic.

## Part 8 — Measured (MEASURED)

All figures: `scripts/bench_speculative.py`, 2026-11-26, one **loaded** laptop (load average about 5), fp32 on MPS. 48-token prompts, 48 new tokens, $B$ requests added together, the same prompt pool for every $B$, speculation off and on alternating three
times per point; the speedup is the ratio of the medians of three, and the range in brackets is the spread of the three. Two workloads, built for this measurement: **fresh** (48 tokens of web text, so the continuation is new) and **quote** (a 24-token passage
and then its first 14 tokens again, so the continuation *could* copy). Draft length $k=4$ (the MTP head gives one).

### Part A — our 300M MoE and a tiny model that has an MTP head

#### (a) What a longer forward costs, measured

`PagedRunner.verify` over $1+k$ tokens per request against `.decode`, median of 15 timed calls after 2 warm-ups, the argmax and host copy included.

| model | $B$ | decode step | verify ÷ decode, $k=1$ / 2 / 3 / 4 |
|---|---|---|---|
| our 300M | 1 | 26.41 ms | 1.11 / 1.19 / 1.21 / 1.26 |
| our 300M | 2 | 28.97 ms | 1.21 / 1.27 / 1.30 / 1.34 |
| our 300M | 4 | 34.27 ms | 1.14 / 1.18 / 1.41 / 1.45 |
| our 300M | 8 | 37.32 ms | 1.15 / 1.18 / 1.23 / 1.22 |
| our 300M | 16 | 40.13 ms | 1.18 / 1.10 / 1.11 / 1.13 |
| tiny, with MTP head | 1 | 5.25 ms | 1.08 / 1.07 / 1.12 / 1.07 |
| tiny, with MTP head | 4 | 5.27 ms | 1.09 / 1.12 / 1.08 / 1.10 |
| tiny, with MTP head | 16 | 7.68 ms | 1.01 / 0.87 / 0.83 / 0.96 |

Over both models the verify takes **0.83–1.45× a decode step**. Part 7's roofline predicted up to 2.16× (the extra experts at $B=1$) and it is not there: this step is bound by the host (journal 052: 10.98× its floor), so a longer forward is hidden under
time the device spends waiting. Ratios below 1 are noise on a 5–8 ms step (±20% on this machine).

#### (b) Our 300M, n-gram drafter, greedy

Output **identical to plain decoding in every repetition of every point**. `acc.` = guesses accepted ÷ guesses made (see Part 3 for what that is); `tok/fwd` = tokens committed ÷ row-steps (a row-step with no draft is a plain step and counts 1);
"iters saved" = decode iterations without speculation ÷ with; "cost/iter" = the cost of a speculative decode iteration ÷ a plain one (both measured inside the engine). Their ratio is the decode-phase speedup, exactly.

| workload | $B$ | speedup (spread) | acc. | tok/fwd | rows with a draft | iters saved | cost/iter |
|---|---|---|---|---|---|---|---|
| fresh | 1 | ×1.08 (1.03–1.11) | 0.239 | 1.567 | 0.60 | ×1.57 | 1.44 |
| fresh | 2 | ×0.95 (0.72–1.06) | 0.254 | 1.516 | 0.53 | ×1.47 | 1.57 |
| fresh | 4 | ×1.00 (0.94–1.31) | 0.314 | 1.664 | 0.55 | ×1.47 | 1.50 |
| fresh | 8 | ×1.21 (1.16–1.22) | 0.348 | 1.694 | 0.52 | ×1.47 | 1.20 |
| fresh | 16 | ×1.18 (0.90–1.18) | 0.367 | 1.782 | 0.56 | ×1.34 | 1.22 |
| quote | 1 | ×1.17 (1.01–1.29) | 0.345 | 1.679 | 0.54 | ×1.68 | 1.40 |
| quote | 2 | ×1.10 (0.89–1.10) | 0.345 | 1.679 | 0.52 | ×1.68 | 1.59 |
| quote | 4 | ×0.99 (0.98–1.04) | 0.312 | 1.580 | 0.50 | ×1.38 | 1.42 |
| quote | 8 | ×1.25 (1.05–1.33) | 0.379 | 1.694 | 0.49 | ×1.31 | 1.03 |
| quote | 16 | ×1.00 (0.85–1.17) | 0.376 | 1.709 | 0.52 | ×1.31 | 1.30 |

**Reading it.** (1) Speculation here gives between nothing and a quarter more throughput (×0.95–1.25), and the three repetitions of one point differ by up to 0.37, so the pattern across $B$ is *not* resolved: no trend with batch size can be claimed
from this table. (2) The mechanism is clear even if the size is not: speculation removes 24–40% of the decode iterations (×1.31–1.68) but each iteration costs 3–59% more (cost/iter 1.03–1.59), and the two nearly cancel. (3) **Iterations saved is
below tokens per row-forward for every batch larger than one** (×1.34 against 1.78 at $B=16$, fresh), because a batch lasts as long as its *slowest* row: at $B=1$ they are equal (30 row-steps, 30 iterations); at $B=16$ the 16 rows need
between them 422 row-steps but the run takes 35 iterations. A closed batch loses part of the speculation gain to its tail; a continuous batch would not. (4) **The quote workload did not help**: all 200 of its prompts give the drafter a match
(mean draft length 4.00 against 0.89 for fresh text), but the 300M model does not continue a repeated passage by copying it, so acceptance is 0.31–0.38 against 0.24–0.37. The drafter's matches are a property of the *prompt*; whether the *model* follows them is a property of the model.

#### (c) Sampled decoding: speculation loses

Temperature 0.8, top-k 40, seeded; the tokens are **still identical to plain decoding** in every repetition. n-gram drafter.

| workload | $B$ | speedup (spread) | acc. | tok/fwd | rows with a draft | cost/iter |
|---|---|---|---|---|---|---|
| fresh | 1 | ×0.85 (0.85–0.86) | 0.030 | 1.044 | 0.38 | 1.22 |
| fresh | 2 | ×0.68 (0.65–0.68) | 0.031 | 1.056 | 0.48 | 1.57 |
| fresh | 4 | ×0.66 (0.66–0.68) | 0.033 | 1.050 | 0.41 | 1.56 |
| fresh | 8 | ×0.83 (0.77–0.84) | 0.030 | 1.039 | 0.35 | 1.21 |
| fresh | 16 | ×0.75 (0.69–0.83) | 0.043 | 1.056 | 0.36 | 1.35 |
| quote | 1 | ×0.94 (0.74–1.12) | 0.107 | 1.068 | 0.16 | 1.11 |
| quote | 2 | ×0.79 (0.79–0.80) | 0.090 | 1.080 | 0.24 | 1.37 |
| quote | 4 | ×0.76 (0.73–0.79) | 0.043 | 1.039 | 0.24 | 1.32 |
| quote | 8 | ×0.83 (0.81–0.86) | 0.042 | 1.033 | 0.21 | 1.22 |
| quote | 16 | ×0.77 (0.76–0.80) | 0.035 | 1.032 | 0.24 | 1.28 |

**All ten points are slower with speculation (×0.66–×0.94).** A sampled token equals the n-gram guess with probability $p(d)$, which for a model whose next-token distribution is spread out is small, so acceptance is 0.03–0.11 and the verify forwards
commit 1.03–1.08 tokens: nothing is saved and the iteration costs more. Two costs show in the engine's own counters: the verify (cost/iter 1.11–1.57) and **`commit_sampled`, which does the sampling work for $1+k$ positions per row**: its time is 0.77, 1.86, 3.70, 6.02 and 9.72 ms per iteration at $B=1,2,4,8,16$ (0.6–0.9 ms per row; 13% of a 76 ms iteration at $B=16$).
That is an upper bound on the sampling work: in sampled mode nothing copies the logits to the host before the commit, so any wait for the device lands there too (Part B shows it plainly). **The engine would need to stop drafting when acceptance is this low**: not built (adaptive draft length is the first
thing the next version should add); this table is the evidence for it.

#### (d) The MTP drafter, on a tiny model

The only checkpoint here with a head is the ablation study's `MTP_D1`: 2 layers, $d_\text{model}=64$, 4 routed experts (top-2), one MTP head, 600 steps on tiny Shakespeare at the character level (65-token vocabulary). It is as under-trained as a model gets,
and a character-level model's 600-step greedy text is mostly loops, so read this as a test that the machinery works and a demonstration of design.md's risk 5, not as a result about MTP.

**Teacher-forced** on the last tenth of the text (16,128 positions, the true prefix): the head's top-1 accuracy at offset 2 is **0.379**; the trunk's at offset 1 is 0.339; and the head's guess equals the trunk's *own* next argmax in **73.9%** of positions
(the ceiling on greedy acceptance for a one-token draft when the prefix is the true text).

**In decoding** (greedy, so the prefix is the model's own text):

| drafter | workload | $B$ | speedup (spread) | acc. | tok/fwd | iters saved | cost/iter |
|---|---|---|---|---|---|---|---|
| MTP | fresh | 1 | ×1.35 (1.35–1.40) | 1.000 | 1.958 | ×1.96 | 1.41 |
| MTP | fresh | 4 | ×1.78 (1.31–1.97) | 1.000 | 1.958 | ×1.96 | 1.25 |
| MTP | fresh | 16 | ×1.65 (1.46–1.65) | 0.992 | 1.958 | ×1.96 | 1.14 |
| MTP | quote | 1 | ×1.36 (1.35–1.44) | 0.958 | 1.958 | ×1.96 | 1.41 |
| MTP | quote | 4 | ×1.24 (1.21–1.74) | 0.989 | 1.958 | ×1.96 | 1.58 |
| MTP | quote | 16 | ×1.11 (1.08–1.33) | 0.968 | 1.938 | ×1.81 | 1.60 |
| n-gram | fresh | 1 | ×2.94 (2.85–3.24) | 0.660 | 3.357 | ×3.36 | 1.08 |
| n-gram | fresh | 4 | ×2.01 (0.91–2.04) | 0.708 | 3.615 | ×3.13 | 1.55 |
| n-gram | fresh | 16 | ×1.75 (0.61–1.76) | 0.760 | 3.760 | ×3.13 | 1.73 |
| n-gram | quote | 1 | ×2.41 (2.41–2.46) | 0.627 | 3.133 | ×3.13 | 1.28 |
| n-gram | quote | 4 | ×1.71 (1.37–2.11) | 0.688 | 3.357 | ×3.13 | 1.85 |
| n-gram | quote | 16 | ×1.62 (0.65–1.70) | 0.742 | 3.547 | ×2.94 | 1.78 |

**Acceptance of 1.000 says the text is a loop, not that the head is good.** The head's teacher-forced agreement is 0.739, but a model decoding greedily at this size falls into a repeating cycle, and *any* drafter that has noticed the cycle is right: the n-gram drafter alone,
with no weights, reaches 0.63–0.76 acceptance and 3.1–3.8 tokens per forward on the same text. The honest reading is that **greedy decoding of a tiny model is the easy case for every drafter**. The n-gram drafter's speedup falls with $B$ (×2.94 → ×2.01 → ×1.75 fresh, ×2.41 → ×1.71 → ×1.62 quote); the MTP drafter's does not follow one direction (fresh ×1.35, ×1.78, ×1.65; quote ×1.36, ×1.24, ×1.11) inside a spread of up to 0.66. The cost per iteration of a speculative step grows
with $B$ (1.08 → 1.55 → 1.73 for n-gram, fresh). In the engine's own counters that growth is in the forward (5.65, 8.48, 9.81 ms per iteration at $B=1,4,16$), not in the drafter (search 0.01–0.03 ms, commit 0.01–0.03 ms), and it is larger than the isolated verify measurement of (a)
(1.07–1.12× for this model): the engine's verify rows have different draft lengths and real contexts. **Unresolved.**
**The MTP drafter is not free**: running the head after every forward takes 1.69, 1.85 and 2.10 ms at $B=1,4,16$, 22–23% of the speculative iteration, in this host-bound regime.

In **sampled** decoding the MTP head's acceptance is 0.28–0.44 (the head predicts the most likely token and the sampled token often is not), tokens per forward 1.27–1.42, and the speedup ×0.77–×1.00: speculation does not pay.

#### (e) The first repetition is different

Speculation and plain decoding alternate three times per point, so any drift hits both. **The first repetition has the lowest speedup in 33 of the 60 points of this part and Part B together** (14 of 20 on ours, 16 of 24 on the tiny model, 3 of 16 on Qwen3); if the three were exchangeable it would be about 20. A new
tensor shape costs the device a one-off setup, and the speculative path meets more shapes (a longer row, a wider verify) — but Qwen3 does not show it, so this is a hypothesis for the first two models, not a finding. The reported speedups are medians of three, so they are the warm ones; a single cold run of a speculative server may pay more than these tables say.

### Part B — Qwen3-1.7B (dense, no MTP head, 152k-token vocabulary)

Same prompts and protocol, n-gram drafter only (this model has no head), batch sizes 1, 4, 8, 16. Journal 052: this model's decode runs at 1.29× its memory floor, so unlike ours it is *not* host-bound, and Part 7's arithmetic applies to it much better.

**The cost of a longer forward, isolated** (`verify` ÷ `decode`; decode step 44.49, 48.49, 64.60, 66.13 ms at $B=1,4,8,16$):

| $B$ | $k=1$ | $k=4$ |
|---|---|---|
| 1 | 1.04 | 1.24 |
| 4 | 1.35 | 1.45 |
| 8 | 1.05 | 1.25 |
| 16 | 1.16 | 1.67 |

At $B=16$, $k=4$ the verify takes 1.67× a decode step: 80 tokens of arithmetic against 16, on a model whose prefill costs about 0.8 ms per token (journal 056). That is the compute-bound side of Part 7 appearing in a measurement.

**Greedy and sampled, both workloads** (output identical to plain decoding in every repetition of every point):

| workload | mode | $B$ | speedup (spread) | acc. | tok/fwd | rows with a draft | iters saved | cost/iter |
|---|---|---|---|---|---|---|---|---|
| fresh | greedy | 1 | ×1.16 (1.12–1.18) | 0.209 | 1.24 | 0.32 | ×1.24 | 1.05 |
| fresh | greedy | 4 | ×0.77 (0.70–0.78) | 0.254 | 1.39 | 0.42 | ×1.00 | 1.32 |
| fresh | greedy | 8 | ×0.84 (0.83–0.87) | 0.167 | 1.30 | 0.47 | ×1.00 | 1.16 |
| fresh | greedy | 16 | ×0.65 (0.65–0.68) | 0.125 | 1.23 | 0.48 | ×1.00 | 1.58 |
| fresh | sampled | 1 | ×1.05 (1.03–1.09) | 0.120 | 1.15 | 0.32 | ×1.15 | 1.07 |
| fresh | sampled | 4 | ×0.80 (0.74–0.83) | 0.162 | 1.29 | 0.47 | ×1.07 | 1.35 |
| fresh | sampled | 8 | ×0.83 (0.82–0.85) | 0.116 | 1.19 | 0.44 | ×1.02 | 1.24 |
| fresh | sampled | 16 | ×0.66 (0.63–0.72) | 0.100 | 1.18 | 0.47 | ×1.02 | 1.61 |
| quote | greedy | 1 | **×3.21** (3.00–3.32) | 1.000 | 4.70 | 1.00 | ×4.70 | 1.13 |
| quote | greedy | 4 | ×1.02 (0.96–1.54) | 0.598 | 2.24 | 0.55 | ×1.27 | 1.22 |
| quote | greedy | 8 | ×1.15 (0.94–1.29) | 0.616 | 2.51 | 0.65 | ×1.27 | 1.12 |
| quote | greedy | 16 | ×0.98 (0.98–1.03) | 0.683 | 2.51 | 0.59 | ×1.27 | 1.29 |
| quote | sampled | 1 | **×3.47** (3.43–3.52) | 1.000 | 4.70 | 1.00 | ×4.70 | 1.23 |
| quote | sampled | 4 | ×1.09 (0.99–1.12) | 0.676 | 2.58 | 0.60 | ×1.12 | 1.06 |
| quote | sampled | 8 | ×1.00 (0.94–1.06) | 0.473 | 2.02 | 0.56 | ×1.12 | 1.07 |
| quote | sampled | 16 | ×0.86 (0.84–0.88) | 0.454 | 1.92 | 0.53 | ×1.12 | 1.33 |

**Reading it.** (1) **Where the text repeats and the batch is one request, speculation is a large win: ×3.2 greedy, ×3.5 sampled**, every guess accepted, 4.7 tokens per forward (47 tokens in 10 row-steps). This is **one prompt**, not a rate: the first of the pool, which this model copies exactly.
(2) **The same workload at $B=4,8,16$ gives ×1.02, ×1.15, ×0.98 (greedy)**: acceptance falls to 0.60–0.68 because the other prompts copy less well, and the batch lasts as long as its slowest row (iterations saved ×1.27 against 2.2–2.5 tokens per forward), while each iteration costs 1.12–1.29×.
(3) **On fresh text at $B\ge4$ every point loses, greedy or sampled (×0.65–×0.84).** For greedy decoding iterations saved is exactly ×1.00 at $B=4,8,16$ (47 decode iterations either way): every batch contains a row whose guesses all fail, the batch runs as long as it does, and the speculative iterations only cost more (1.16–1.58×).
That is the answer to the exit check, measured: **the gain is the saved iterations, the price is a dearer iteration, and a bigger batch has both a slower slowest row and a longer verify.**
(4) Sampled decoding is *not* uniformly worse here (the quote workload at $B=1$ is ×3.47): the model copies with probability near 1, so a sampled token equals the guess. Our model's sampled acceptance is 0.03 because it does not.

**What the engine spends.** Search 0.01–0.12 ms per iteration (negligible). Sampled rows at 152k vocabulary make the commit expensive: forward + commit is 49.2, 73.6, 93.4 and 137.3 ms per iteration at $B=1,4,8,16$ in sampled mode against 48.0, 67.0, 77.2 and 107.5 ms in greedy mode, **+1.1, +6.6, +16.0, +29.6 ms** (the runs draft differently, so this is the size of the sampling work, roughly): a sampled row at this vocabulary sorts 152k logits at $1+k$ positions. The engine's `commit` timer alone reads 14, 55, 78 and 122 ms, but includes the
wait for the device that the forward timer no longer absorbs in sampled mode.

### Summary of Part 8

| | what was measured | verdict |
|---|---|---|
| correctness | 60 points × 3 repetitions, greedy and seeded-sampled, 3 models | **identical to plain decoding in every run** |
| our 300M, n-gram, greedy | ×0.95–×1.25, unresolved trend | little, noisy |
| our 300M, sampled | ×0.66–×0.94 | a loss, because acceptance is 0.03–0.11 |
| MTP head (tiny model) | ×1.1–×1.8 greedy on looping text; ≤ ×1.0 sampled | the machinery works; no claim about MTP on a real model |
| Qwen3, repeating text, one request | ×3.2–×3.5 | the case speculation is for |
| Qwen3, batch ≥ 4 | ×0.65–×1.15 | gone, and a loss on fresh text |

<!-- arch-evolution:start (generated by build_architecture_footer.py; do not edit by hand) -->

---

## Where this fits in the architecture (the growing view)

← previous: [058 Sampling and streaming](058-sampling-and-streaming.md) · next: (none yet: journal entries 039+ have no math doc)

**This doc adds to the architecture:** the verify forward and the greedy rule, why a rolled-back cache is exact, expected tokens per forward as a series and a closed form, the proof that the rejection rule keeps the target distribution (and the coupling that makes a seeded request unchanged), what the MTP head is fed, and what a longer forward costs by the roofline. (Code: `qwenmoe/infer/speculative.py, qwenmoe/infer/engine.py, qwenmoe/model/mtp.py`.)

**Components introduced here (highlighted in the diagram), with where each one lives:**

| component | math doc (section) | journal | code |
|---|---|---|---|
| Speculative decoding: draft, verify in one forward, roll back | [059 · Part 1 — One verify forward, committed by hand (H...](059-speculative-decoding.md#part-1--one-verify-forward-committed-by-hand-hand) | [journal 059](../../../journey_of_a_model/inference-engineering/059-speculative-decoding.md) | [`qwenmoe/infer/speculative.py:43`](../../../qwenmoe/infer/speculative.py#L43) |

**Verified by:** [`verify_059_speculative_decoding.py`](verify_059_speculative_decoding.py) (`uv run python docs/math/inference-engineering/verify_059_speculative_decoding.py`); latest results in [verify-status.md](../verify-status.md).

**Example continuity:** **Reuses 055's engine, 054's `BlockTable.truncate`, 058's per-request generator and 028's MTP head**; Part A is `SCALE_300M` and a tiny char-level model that has a head, Part B is Qwen3-1.7B (052; no head, n-gram only). See the [example-family map](../README.md#which-example-does-each-doc-use).

The diagram is cumulative: every box derived by this doc or an earlier one is shown, and components from later docs are not drawn yet, so reading the docs in order replays how the architecture grew. The top box is this doc's title and what it adds. The [full final architecture](../architecture-evolution.md) has everything.

**Colour key:** 🟨 **introduced by this doc** · 🟦 Foundation (004-011) · 🟩 Modernization (016-031) · 🟪 Evaluation and scale (032-038) · 🟧 Real data and hardware (039-044) · 🟥 Inference engineering (046-059). Dotted lines are optional or alternative paths.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#F5F1E6", "clusterBkg": "#F5F1E6", "clusterBorder": "#a8a29e", "edgeLabelBackground": "#F5F1E6", "primaryTextColor": "#1f2937", "lineColor": "#57534e"}}}%%
flowchart TB
  subgraph G_doc["059 · Speculative decoding"]
    DESC["<b>What this doc adds:</b><br/>the verify forward and the greedy rule, why a rolled-back<br/>cache is exact, expected tokens per forward as a series<br/>and a closed form, the proof that the rejection rule keeps<br/>the target distribution (and the coupling that makes a<br/>seeded request unchanged), what the MTP head is fed, and<br/>what a longer forward costs by the roofline"]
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
    SPEC["Speculative decoding: draft, verify in one forward, roll back"]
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
  ENGINE -.->|verify forward per decode row| SPEC
  PAGED -.->|truncate rolls the cache back| SPEC
  MTP -.->|the head as a drafter| SPEC
  STREAM -.->|one draw per committed token| SPEC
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
  class STREAM,BUDGET,BENCH,PROF,PADMASK,MOEPAD,REAL,BATCHGEN,PAGED,ENGINE,CHUNK,PREFIX inference
  class SPEC cur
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
|  | [058 Sampling and streaming](058-sampling-and-streaming.md) | [journal](../../../journey_of_a_model/inference-engineering/058-sampling-and-streaming.md) | inverse-CDF sampling from one uniform number per token, why a request needs its own random stream, the UTF-8 arithmetic of a token that ends inside a character, and what a stop string forces a stream to hold back |
| **▶** | [059 Speculative decoding](059-speculative-decoding.md) | [journal](../../../journey_of_a_model/inference-engineering/059-speculative-decoding.md) | the verify forward and the greedy rule, why a rolled-back cache is exact, expected tokens per forward as a series and a closed form, the proof that the rejection rule keeps the target distribution (and the coupling that makes a seeded request unchanged), what the MTP head is fed, and what a longer forward costs by the roofline |

<!-- arch-evolution:end -->
