# 051 — The MoE must ignore padding: what a pad token costs a router

**Type:** implementation + analysis (task 7 of `.kiro/specs/inference-engineering/`; follow-up to [050](050-per-row-positions-and-padding-masks.md)) · **Date:** 2026-11-25

> **Full derivation:** [`docs/math/inference-engineering/051-moe-ignores-padding.md`](../../docs/math/inference-engineering/051-moe-ignores-padding.md) — the load arithmetic,
> the failing case, the fix, and the expected number of experts a pad makes you read. Reproduced by
> [`verify_051_moe_ignores_padding.py`](../../docs/math/inference-engineering/verify_051_moe_ignores_padding.py).

## TL;DR

- `MoELayer.forward` gains `token_mask` `(batch, seq)` bool (`None` = every token real = the original code), threaded
  through `TransformerBlock` and `QwenMoEModel.forward`. Masked positions are dropped **before the router**, take no part
  in the load counts, the balancer update, the aux loss or the expert reads, and get **exact zeros** back.
- **The task text assumed a failure that does not exist here, and the real one is different.** It asked for "a MoE
  config with capacity pressure, so a leak shows". This repo has **no expert-capacity limit** (checked), so a pad token
  cannot evict a real one, and real tokens' *outputs* are the same with or without the mask (measured: 1.2e-07).
  What padding does leak into, reproduced on the unmodified code:
  - **load counts** 42 instead of 30 (28.6% of the routed load is padding), and the six identical pads pile onto two
    experts: imbalance factor **2.29** instead of 1.60;
  - the **loss-free bias** after one training step: 4 of 8 entries differ from the unpadded run;
  - the **aux loss**: 0.021571 vs 0.020259 (+6.5%);
  - **experts read**: one real token among 7 pads reads 3 experts instead of 2.
- **Padding is invisible in a dense model** because a dense model has none of those things: no load statistics, no
  balancer, no per-expert weights read only when chosen. A pad wastes arithmetic and nothing else.
- Under uniform routing, padding a single token to 8 or 21 slots makes you read about **7.2 or 8 of 8 experts**
  (3.6–4× the expert weight bytes) for the same real work. An estimate of the scale, not of any checkpoint: task 17 measures real routing.
- With the mask, the four quantities equal the unpadded run **exactly** (counts, bias) or to 1e-7 (aux loss).
- **"Absent ⇒ unchanged":** the model outputs recorded before task 6 are still `torch.equal` on **25 of 25** tensors
  after the MoE body moved into a helper.
- **744 tests pass, 2 skipped** (+16).

## The question

Task 6 let a batch carry padding without changing a real row's output. But a Mixture-of-Experts layer is not just a
function of its tokens: it keeps statistics and a balancer, and its cost depends on which experts get chosen. Does
padding stay harmless there?

## Terms

- **Router:** the small linear layer that scores every expert for a token; the top-`k` are chosen.
- **Load (per expert):** how many tokens chose it this batch. **Imbalance factor:** busiest expert's load over the mean.
- **Balancer:** the mechanism that keeps load even. Here either an auxiliary *loss* (gradient pressure) or the
  *loss-free* bias (a per-expert number nudged toward the mean after each training step).
- **Expert capacity:** a cap on tokens per expert, with overflow dropped. **This repo has none.**
- **Dropping before routing:** removing masked tokens from the tensor that goes to the router, rather than routing them
  and discarding the result.

```mermaid
graph LR
    A["x (B,S,d)<br/>token_mask (B,S)"] --> B["x[real]"]
    B --> C["router, balancer,<br/>aux loss, experts"]
    C --> D["scatter back<br/>pads = exact zeros"]
```

## The failing case, before the fix

Reproduced on the unmodified layer with the three-prompt batch of journal 050 (pad rows present as ordinary tokens), one
seeded 8-expert, top-2 layer:

| Quantity | With pads | Real tokens only |
|---|---|---|
| per-expert load | `[4,3,4,5,2,12,3,9]`, sum 42 | `[4,3,4,5,2,6,3,3]`, sum 30 |
| imbalance (busiest / mean) | 2.29 | 1.60 |
| loss-free bias after 1 step | 4 of 8 entries differ | |
| aux loss | 0.021571 | 0.020259 |
| experts read, 1 real token among 7 pads | 3 | 2 |
| real tokens' outputs vs alone | max error 1.2e-07 | |

(deterministic runs of the real layer; counting and float comparisons, not hardware measurements.) The last row is why
"padding is harmless to the output" was true in journal 050 and why it is not the whole story.

## What changed

| File | Change |
|---|---|
| `qwenmoe/model/moe.py` | `MoELayer.forward(x, token_mask=None)`. The existing body moved, unchanged, into `_route_and_combine`; `_forward_masked` selects the real tokens, runs it on them, and scatters back (all-padding: zeros, no aux loss, load reported as zero, balancer untouched). The per-sequence balance loss is **refused** with a mask (it assumes every row is a full sequence). |
| `qwenmoe/model/block.py`, `transformer.py` | thread `token_mask`. |

`forward_with_trace` is unchanged. The line anchors in the docs that cite `moe.py`, `block.py` and `transformer.py` were
remapped again (93 anchors, 36 displayed ranges; all 118 before/after pairs land on the same source line).

## What went wrong along the way

1. **The spec's failure scenario did not exist.** I wrote the task from the design, which said a leak shows under
   capacity pressure. Reading the layer first would have shown there is no capacity; the real leaks were found by
   reproducing before fixing, which the task asked for. A test that "pads cannot change a real token's output" is in the
   suite as a *pin*, not as the reason for the change.
2. **A wrong assertion of mine:** my test claimed the aux loss is `None` under the default balancer. It is a tensor; the
   test failed on first run and was fixed.
3. **One stale-statistics bug avoided:** an all-padding batch returns early; without resetting `last_expert_counts` it
   would have reported the previous call's load. A test covers it.

## Tests

**744 passed, 2 skipped** (728 before, +16, all in `tests/test_moe_token_mask.py`): the three failing cases without the
mask (counts, experts read, bias and aux loss); with the mask the counts and the experts read equal the unpadded run, the
loss-free bias equals it for softmax and sigmoid scoring, the aux loss equals it with and without router z-loss and under
the loss-free balancer; pads get exact zeros and real outputs are unchanged; an all-`True` mask matches no mask and
`None` is the original path (`torch.equal`); an all-padding batch; mask validation; and two model-level tests (every
layer's load is the real token count, and a masked, cached decode step matches each row alone).

## Limits

- Real routing is not uniform and real pads are not independent. The 3.6-4× figure is the uniform-routing scale; the
  toy's 7 identical pads added only one expert.
- The mask costs a gather, a scatter and a host sync (to find the real tokens). Not measured; task 17 reworks the dispatch.
- With the mask, **training** on padded batches is supported for the aux-loss and loss-free balancers, but this repo does
  not train that way and it is untested beyond the layer-level equalities above.
- Computed on CPU only.

## Questions that might come to mind

**Why drop the pads rather than route and ignore?** Routing them is the leak.

**Why zero rather than leave the pad's hidden state alone?** The residual connection already carries the pad's hidden
state; the MoE contributes nothing, i.e. zero.

**Does this change speed?** Fewer tokens are routed, so less dispatch work, but the gather and scatter are new. Not measured.

## Sources

- Wang et al., *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*, [arXiv:2408.15664](https://arxiv.org/abs/2408.15664).
- Fedus, Zoph, Shazeer, *Switch Transformers*, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961).
- Both carried over from earlier journals; see also [047](047-the-kv-budget-and-the-decode-roofline.md) for experts-touched vs bytes read.
