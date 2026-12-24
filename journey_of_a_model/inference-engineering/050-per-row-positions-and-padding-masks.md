# 050 — Per-row positions and padding masks: the first change to the model

**Type:** implementation + analysis (task 6 of `.kiro/specs/inference-engineering/`; follow-up to [049](049-where-the-decode-step-goes.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/050-ragged-batches-positions-and-masks.md`](../../docs/math/inference-engineering/050-ragged-batches-positions-and-masks.md) — the
> three-prompt layout worked by hand, why RoPE and ALiBi ignore a constant shift, the mask of one padded row, and the
> measured comparisons. Reproduced by
> [`verify_050_ragged_batches_positions_and_masks.py`](../../docs/math/inference-engineering/verify_050_ragged_batches_positions_and_masks.py).

## TL;DR

- `QwenMoEModel.forward` gains two optional arguments, **`positions`** `(batch, seq)` and **`attn_mask`** `(batch, 1, seq,
  keys)`, threaded through `TransformerBlock`, `Attention` and `MLAAttention`; `RotaryEmbedding` and `AlibiBias` accept
  2-D positions; `build_padding_mask` makes the mask from a validity tensor. **Both default to `None`, which is the old
  code path.** `forward_with_trace` is unchanged.
- **"Absent ⇒ unchanged" is pinned against the real past.** Before touching the model I recorded its outputs (5 variants
  × 5 runs: full, document-masked, cached prefill, cached decode steps, offset) into
  `tests/fixtures/pre_task6_forward_golden.pt`; the test asserts `torch.equal` on **25 of 25 tensors**.
- **A finding that corrects the design.** The spec said a batch of different-length prompts needs per-row positions *and*
  a mask. For a **left-padded** batch it needs **only the mask**: RoPE, ALiBi and NoPE depend only on position
  *differences*, and shifting a whole row changes none. Measured: per-row positions and a shared `arange` give the same
  answer to ~1e-7, and **dropping the mask gives errors of ~0.09** (GQA) and ~0.004 (MLA).
- **Per-row positions matter in the other layout:** rows of different true length decoding in one step (what the
  engine does). There, a shared position makes row 1's logits differ from the same row alone by **11** (GQA+RoPE) and
  **0.99** (MLA); its own position makes them agree to ~4e-6.
- **A claim I made and had to take back:** I believed a fully-masked attention row yields NaN that poisons later layers.
  On torch 2.13.0 the fused kernel returns finite zeros (CPU and MPS); only an explicit softmax gives NaN. The helper's
  "a padded query sees itself" rule stays, but as a defensive choice, and its docstring now says so.
- **243 doc line-anchors moved** because the edited files shifted. They were remapped mechanically, and all 218
  before/after pairs I could compare land on the same source line.
- **728 tests pass, 2 skipped** (+41).

## The question

Task 8 will decode several prompts at once. A batch has to be a rectangle, so short prompts are padded. How does the
model avoid treating padding as text, and does each row still get the answer it would get alone?

## Terms

- **Padding:** filler tokens that make rows the same length. **Left-padding** puts them first.
- **Positions:** the index the model uses for each token (RoPE angle, ALiBi distance). Today one 1-D `arange` shared by every row.
- **Per-row positions:** a `(batch, seq)` tensor, one position per token per row.
- **Additive mask:** a tensor added to the attention scores before softmax, `0` to allow and `-inf` to forbid.
- **Column order:** the order tokens sit in the cache. Causality (a token may not see a later one) is a fact about column order.
- **Relative position encoding:** one where a score depends only on the *difference* of two positions. RoPE and ALiBi are; NoPE has none.

```mermaid
graph LR
    A["prompts of length 3, 7, 5"] --> B["left-pad to 7"]
    B --> C["mask hides the 4 + 0 + 2 pad columns<br/>(this is what fixes the output)"]
    B --> D["positions = column - pad<br/>(same output; needed in other layouts)"]
    C --> E["each real row == the row alone"]
    D --> E
```

## What changed

| File | Change |
|---|---|
| `qwenmoe/model/positional.py` | `RotaryEmbedding._angles` / `apply_to_qk` and `AlibiBias.attention_bias_positions` accept 2-D positions. The 1-D branches are the original code. |
| `qwenmoe/model/attention.py` | `Attention.forward` and `MLAAttention.forward` take `attn_mask`; per-row positions give per-row key positions (ALiBi) and a causal mask by column order; new `build_padding_mask`. |
| `qwenmoe/model/block.py`, `transformer.py` | thread `attn_mask`; `forward` takes `positions` (validated: same shape as `input_ids`, not combined with `position_offset`, refused with MTP training). |

**One departure from the task text.** It lists `token_mask` among the new arguments. That one only does something inside
`MoELayer`, which task 7 changes; adding an argument that is accepted and ignored in this task would be a trap. It
arrives with task 7, in one change.

## The finding, and how it was found

I wrote the equivalence test first ("a left-padded row matches the same row unpadded") with per-row positions and the
mask, and it passed. Before trusting it I removed each input in turn to see which one the test depended on:

| Variant | per-row positions + mask | shared `arange` + mask | positions, **no mask** |
|---|---|---|---|
| GQA + RoPE / NoPE / ALiBi | 1.8e-07 | 1.8e-07 | 8.6e-02 |
| GQA + RoPE + QK-norm + sigmoid | 1.2e-07 | 1.2e-07 | 8.1e-02 |
| MLA | 1.8e-07 | 1.8e-07 | 3.9e-03 |

(largest absolute logit difference vs the row run alone; deterministic runs of the seeded tiny model, not hardware
measurements). The positions column contributed nothing. The reason is not a quirk of this model: in RoPE the score of
a query at $m$ and a key at $n$ is $q^\top R((n-m)\omega)k$, so a constant shift of both cancels (math doc Part 2).

The positions are not useless. The engine will decode rows of different length in one step, writing every new token to the
same cache column while each row's true position differs. I built that case (a right-padded cache, next positions 5 and
3) and found that a shared position gives errors of 11 and 0.99, while the row's own position gives ~4e-6. That
pins what the argument is *for*.

A test that cannot fail proves nothing, and the first version of that last test could not: at the model's default tiny
init attention is almost uniform, and the wrong position moved the logits by 2e-5 (below the assertion's threshold). The
test now builds the model with `init_std = 0.6`, and the margin is five orders of magnitude.

## Layout by hand (three prompts)

Lengths 3, 7, 5; width 7; pads 4, 0, 2; positions `-4..2`, `0..6`, `-2..4`. **6 of 21 slots (28.57%) are padding.** The
last real token of every row is in column 6.

## What went wrong along the way

1. **The design's premise was only half right** (above). The spec, written before I read the positional code, assumed
   positions were load-bearing for padded batches. I only found out because the first passing test made me ask what it
   depended on.
2. **I stated a NaN hazard I had not checked.** The first docstring of `build_padding_mask` said an all-masked row makes
   softmax NaN and that the NaN would poison real rows. I then measured: fused attention on torch 2.13.0 returns zeros
   (CPU and MPS) and nothing is poisoned; an explicit softmax does give NaN. The docstring and math doc now say the rule
   is defensive. (Same lesson as journal 047's "production MLA absorbs w_uk": a plausible mechanism is not a measurement.)
3. **A hand expectation was wrong.** My first hand-written expected mask treated causality as part of the helper. It is
   not (the attention layer adds it); the test now derives the combined mask too.
4. **The anchor remap was run twice.** After the edits the model files' line numbers shifted, which breaks the
   `file.py#L<line>` links in the docs that cite them (CLAUDE.md warns about this). I remapped them by aligning each file's old and new
   line lists. I then re-ran the script with `--apply`, and it applied the remap to already-remapped anchors (L210 → L270).
   I noticed from the displayed link text no longer matching, restored the doc files from the commit and ran it once. Final
   state: 243 anchors updated, 82 displayed line ranges renumbered, and **all 218 before/after pairs land on a source line
   with the same text** (two differ only by a trimmed comment). The generated footers and the site data were rebuilt.

## Tests

**728 passed, 2 skipped** (687 before, +41, all in `tests/test_per_row_positions.py`): golden `torch.equal` for 5 variants;
explicit `arange` positions equal the shared path (no cache and cached, `torch.equal`); 2-D RoPE and ALiBi equal their 1-D
calls row by row; the padding mask by hand; a left-padded row equals the row alone (prefill, and prefill plus 3 cached
decode steps) for rope/nope/alibi/QK-norm+sigmoid/MLA; a row's output does not depend on its batch-mates; the mask is
what matters (and padding really leaks without it); positions matter when rows of different length decode together;
`attn_mask` composes with the document mask; argument validation and the MTP refusal. The golden test is strict only on
the torch build and device it was recorded on; elsewhere it checks near-equality.

## Limits

- **MoE padding is not handled yet** (task 7). Padded tokens are routed and counted in load statistics and, in training
  mode, the balancer. Real tokens' outputs are unaffected today because routing is per token with no capacity limit (the
  equivalence tests run MoE layers), but that is a property to re-check if a capacity limit is ever added.
- **ALiBi + a layout where a row's positions are not consecutive across columns** (e.g. right-padded) would compute wrong
  key positions. RoPE is unaffected. The paged cache (task 9) may need an explicit `key_positions`.
- Computed on CPU. The MPS path was only probed for the all-masked-row behaviour.
- No speed was measured; this task adds correctness machinery.

## What this changes

- The model's `forward` signature (two optional arguments); line anchors in the docs that cite the four files; `build_padding_mask` is the helper
  `generate_batch` (task 8) will use.
- **Task 8's design is simpler than the spec implied for static batches:** the mask carries the correctness. The engine
  (task 10) is where per-row positions carry weight.

## Questions that might come to mind

**Why not right-pad and avoid negative positions?** The next-token logits would then sit in a different column per row
instead of one slice, and (for ALiBi) the key positions stop being derivable from the query positions.

**If positions are redundant here, is the argument a mistake?** It is a default-off generalisation that the engine
needs (finding above); its test pins both behaviours.

**Does padding change the answer in a MoE?** Not a real token's output today (no capacity limit). The statistics and
the balancer are another matter, and task 7 is that.

**Is `attn_mask` slower?** Passing one forces the explicit-mask attention path instead of `is_causal=True`. Not measured.

## Sources

- Su et al., *RoFormer* (2021), [arXiv:2104.09864](https://arxiv.org/abs/2104.09864): RoPE.
- Press, Smith, Lewis, *ALiBi* (2021), [arXiv:2108.12409](https://arxiv.org/abs/2108.12409).
- Links carried over from journal [003](../qwen-moe-from-scratch/003-norm-and-positional.md).
