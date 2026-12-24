"""Mixture-of-Experts feed-forward layer (Requirement 2): expert activation
variants, a router, load-balancing auxiliary loss, and the `MoELayer` that
ties them together.

Every expert variant shares the same interface so `MoELayer` doesn't need
to know which one it holds: `forward(x) -> Tensor`, same shape in and out,
selected by `ModelConfig.activation` (Requirement 12.2).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwenmoe.config import ModelConfig


class SwiGLUExpert(nn.Module):
    """SwiGLU-gated feed-forward (Shazeer, 2020) — the default/baseline
    expert activation, as used by Qwen/Llama-style models."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GEGLUExpert(nn.Module):
    """Same gated structure as `SwiGLUExpert`, but the gate branch uses
    GELU instead of SiLU (Shazeer, 2020; Requirement 12.2)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.gelu(self.w_gate(x)) * self.w_up(x))


class GELUExpert(nn.Module):
    """Plain (non-gated) two-layer GELU feed-forward (Requirement 12.2) —
    unlike the two variants above, there's no separate gate/up split, so
    this has 2 weight matrices instead of 3."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff, bias=False)
        self.w_2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(F.gelu(self.w_1(x)))


def build_expert(config: ModelConfig) -> nn.Module:
    """Constructs the expert activation variant named by
    `config.activation` (Requirement 12.2)."""
    if config.activation == "swiglu":
        return SwiGLUExpert(config.d_model, config.d_ff)
    if config.activation == "geglu":
        return GEGLUExpert(config.d_model, config.d_ff)
    if config.activation == "gelu":
        return GELUExpert(config.d_model, config.d_ff)
    raise ValueError(f"Unknown activation: {config.activation!r}")


class Router(nn.Module):
    """Learned linear layer producing per-expert routing logits
    (Requirement 2.2). Softmax and top-k selection happen in `MoELayer`,
    not here, since the top-k selection scores can differ from the plain
    softmax probabilities depending on the balancing strategy
    (Requirement 12.3)."""

    def __init__(self, d_model: int, n_routed_experts: int):
        super().__init__()
        self.gate = nn.Linear(d_model, n_routed_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate(x)


def score_and_select(
    router_logits: torch.Tensor,
    balancer: nn.Module,
    top_k: int,
    scoring: str = "softmax",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turns raw router logits into `(topk_indices, topk_weights,
    routing_probs)` (moe-modernization Requirement 4.1, 4.2).

    - `scoring == "softmax"` (default): exactly the pre-spec path -- a
      softmax over experts is *both* the routing distribution and the source
      of the renormalized top-k combination weights.
    - `scoring == "sigmoid"` (DeepSeek-V3): score each expert independently
      with `sigmoid(logit)`, then normalize. Selected affinities (rescaled
      to sum to 1) become the combination weights; the whole affinity
      vector (also rescaled to sum to 1) is `routing_probs`, used by the
      aux loss and the trace.

    In both cases `topk_weights` sums to 1 per token (Requirement 4.6) and
    `routing_probs` is a per-token distribution over every routed expert, so
    `AuxLossBalancer.aux_loss` and the forward trace see the same shape and
    semantics regardless of `scoring`.
    """
    if scoring == "softmax":
        routing_probs = F.softmax(router_logits, dim=-1)
    elif scoring == "sigmoid":
        affinities = torch.sigmoid(router_logits)
        routing_probs = affinities / affinities.sum(dim=-1, keepdim=True)
    else:
        raise ValueError(
            f"Unknown router_scoring: {scoring!r} (expected 'softmax' or 'sigmoid')"
        )

    selection_scores = balancer.selection_scores(router_logits, scoring=scoring)
    topk_indices, topk_weights = select_top_k(selection_scores, routing_probs, top_k)
    return topk_indices, topk_weights, routing_probs


def select_top_k(
    selection_scores: torch.Tensor, router_probs: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Picks the top-`k` experts per token by `selection_scores`, and
    returns their combination weights renormalized to sum to 1 (Requirement
    2.2, 2.3).

    `selection_scores` and `router_probs` are separate arguments because a
    balancing strategy may bias scores for *selection only*
    (Requirement 12.3) while the combination weights always come from the
    unbiased softmax `router_probs`. For `AuxLossBalancer` the two are
    equivalent (ranking by raw logits or by softmax probability gives the
    same order, since softmax doesn't change relative order within a
    token), so `selection_scores` is just the raw router logits.
    """
    _, topk_indices = selection_scores.topk(top_k, dim=-1)
    topk_weights = router_probs.gather(-1, topk_indices)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_indices, topk_weights


class AuxLossBalancer(nn.Module):
    """Differentiable load-balancing auxiliary loss (Switch Transformer;
    Fedus, Zoph & Shazeer, 2021), Requirement 2.4.

    The paper's own formula is defined for top-1 routing; this generalizes
    `f_i` to "fraction of tokens for which expert i is among the top-k"
    (reducing to the paper's exact definition when `top_k == 1`) since this
    project's baseline uses `top_k=2`. See the journal entry for the full
    derivation and a worked numeric example.
    """

    def __init__(self, n_routed_experts: int, loss_weight: float = 0.01):
        super().__init__()
        self.n_routed_experts = n_routed_experts
        self.loss_weight = loss_weight

    def selection_scores(
        self, router_logits: torch.Tensor, scoring: str = "softmax"
    ) -> torch.Tensor:
        """Unbiased: the raw router logits rank the experts. Both `softmax`
        and `sigmoid` are monotonic in the logit (softmax shares one
        denominator per token; sigmoid is elementwise), so the top-k *set*
        is identical whichever `scoring` is used -- only the combination
        weights differ, and those come from `routing_probs` in
        `score_and_select`, not from here. The `scoring` argument is
        accepted for interface symmetry with `LossFreeBalancer` and ignored.
        """
        return router_logits

    def aux_loss(self, router_probs: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
        """`router_probs`: (n_tokens, n_routed_experts) softmax output.
        `topk_indices`: (n_tokens, top_k) selected expert ids. Returns a
        scalar, minimized when routing is perfectly uniform across
        experts."""
        n_experts = self.n_routed_experts

        dispatched = F.one_hot(topk_indices, num_classes=n_experts).sum(dim=1)
        fraction_dispatched = dispatched.float().mean(dim=0)  # f_i
        mean_router_prob = router_probs.mean(dim=0)  # P_i

        return self.loss_weight * n_experts * torch.sum(fraction_dispatched * mean_router_prob)

    def update(self, expert_counts: torch.Tensor) -> None:
        """No-op: aux-loss balancing's load signal is entirely gradient-based
        (via `aux_loss` above), so there's no post-step bookkeeping to do."""


class LossFreeBalancer(nn.Module):
    """Auxiliary-loss-free bias-adjusted balancing (DeepSeek-V3's "Loss-Free
    Balancing"; Wang, Gao, Zhao, Sun & Dai, 2024, arXiv:2408.15664),
    Requirement 12.3.

    Holds one non-trainable bias per routed expert (`register_buffer`, so
    `model.parameters()` -- and therefore the optimizer -- never sees it,
    matching design.md exactly). The bias is added to the *softmax* routing
    score for top-k **selection only**; the combination weight a selected
    expert's output gets multiplied by still comes from the plain,
    unbiased `router_probs` passed separately into `select_top_k` --
    mirrored here by `selection_scores` and `aux_loss` (which always
    returns `None`: there's no gradient-based loss term at all) being two
    separate methods, exactly like `AuxLossBalancer`.

    See the journal entry for the full derivation (including why the bias
    is added post-softmax, not to the raw logits) and a worked numeric
    example.
    """

    def __init__(self, n_routed_experts: int, update_rate: float = 0.01):
        super().__init__()
        self.n_routed_experts = n_routed_experts
        self.update_rate = update_rate
        self.register_buffer("bias", torch.zeros(n_routed_experts))

    def selection_scores(
        self, router_logits: torch.Tensor, scoring: str = "softmax"
    ) -> torch.Tensor:
        """Biased: top-k selection uses the routing score plus this expert's
        bias (Eq. 3 of Wang et al., 2024). With `scoring == "sigmoid"` the
        base score is the per-expert `sigmoid(logit)` affinity (DeepSeek-V3's
        actual choice); with `"softmax"` (default) it is the softmax
        probability, exactly as before this spec. The bias breaks softmax's
        monotonicity, so unlike `AuxLossBalancer` the base score genuinely
        matters here. Recomputing it (rather than accepting `router_probs`)
        keeps this signature identical to `AuxLossBalancer`'s."""
        if scoring == "sigmoid":
            base = torch.sigmoid(router_logits)
        else:
            base = F.softmax(router_logits, dim=-1)
        return base + self.bias

    def aux_loss(self, router_probs: torch.Tensor, topk_indices: torch.Tensor) -> None:
        """Always `None`: the whole point of this strategy is controlling
        load balance with no gradient-based loss term (Requirement 12.3)."""
        return None

    def sequence_balance_loss(
        self,
        routing_probs: torch.Tensor,
        topk_indices: torch.Tensor,
        seq_len: int,
        top_k: int,
        weight: float,
    ) -> torch.Tensor:
        """DeepSeek-V3's **complementary per-sequence** balance loss
        (arXiv:2412.19437 Eq. 17-19), moe-modernization Requirement 4.4.

        The bias update above balances load *in aggregate*; it can't stop a
        single sequence from routing all of its own tokens to one expert as
        long as the rest of the batch compensates. This term restores a
        tiny gradient-based pressure computed **within each sequence
        separately**, then averaged over the batch, so per-sequence routing
        collapse is still penalized.

        - `routing_probs`: `(batch * seq_len, n_experts)` normalized
          affinities `s'_{i,t}` (from `score_and_select`).
        - `topk_indices`: `(batch * seq_len, top_k)` selected expert ids.
        - tokens are laid out row-major, so `batch = n_tokens // seq_len`.

        Per sequence, with `T = seq_len`, `K_r = top_k`, `N_r = n_experts`:
        `f_i = (N_r / (K_r · T)) · Σ_t 1(token t picks expert i)` (sums to
        `N_r`), `P_i = (1/T) Σ_t s'_{i,t}` (sums to 1); the penalty is
        `weight · mean_seq( Σ_i f_i · P_i )`, whose minimum (`weight · 1`)
        is reached only when every sequence is internally balanced.
        """
        n_experts = self.n_routed_experts
        batch = routing_probs.shape[0] // seq_len

        dispatched = F.one_hot(topk_indices, num_classes=n_experts).sum(dim=1)
        dispatched = dispatched.reshape(batch, seq_len, n_experts).float()
        probs = routing_probs.reshape(batch, seq_len, n_experts)

        f_i = (n_experts / (top_k * seq_len)) * dispatched.sum(dim=1)  # (batch, n_experts)
        p_i = probs.mean(dim=1)  # (batch, n_experts)
        per_sequence = (f_i * p_i).sum(dim=-1)  # (batch,) -- == 1 at perfect balance
        return weight * per_sequence.mean()

    @torch.no_grad()
    def update(self, expert_counts: torch.Tensor) -> None:
        """Nudges each expert's bias by a fixed step `update_rate`, in the
        direction that discourages an overloaded expert and encourages an
        underloaded one (the paper's "sign" update rule, Algorithm 1) --
        no gradient involved, just a plain buffer mutation, so this is
        wrapped in `torch.no_grad()` defensively even though addition's
        backward formula doesn't actually need `bias`'s saved value.
        `expert_counts`: (n_routed_experts,) tokens dispatched to each
        expert this batch (`MoELayer.last_expert_counts`).
        """
        counts = expert_counts.float()
        violation = counts.mean() - counts  # e_i = mean_load - load_i
        self.bias += self.update_rate * torch.sign(violation)


def build_balancer(config: ModelConfig) -> nn.Module:
    """Constructs the MoE load-balancing strategy named by
    `config.moe_balancing` (Requirement 12.3)."""
    if config.moe_balancing == "aux_loss":
        # loss_weight is config-driven now (moe-modernization Requirement
        # 4.5); the 0.01 default matches the previously hard-coded value.
        return AuxLossBalancer(config.n_routed_experts, loss_weight=config.aux_loss_weight)
    if config.moe_balancing == "loss_free":
        return LossFreeBalancer(config.n_routed_experts)
    raise ValueError(f"Unknown moe_balancing: {config.moe_balancing!r}")


def _stack_expert_weights(
    routed_experts: nn.ModuleList, expert_ids: list[int], name: str
) -> torch.Tensor:
    """`(len(expert_ids), out_features, in_features)` -- the named
    `nn.Linear` weight of each listed expert, stacked along a new leading
    axis. Only the *listed* experts' weights enter the returned tensor's
    autograd graph, so an expert left out (because it got zero tokens this
    batch) receives no gradient -- matching the per-expert loop's `continue`
    (Requirement 5.3)."""
    return torch.stack([getattr(routed_experts[e], name).weight for e in expert_ids])


def dispatch_batched(
    x_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_experts: nn.ModuleList,
    activation: str,
) -> torch.Tensor:
    """Run every routed expert of one MoE layer as **three batched `bmm`s**
    instead of a Python loop of `len(routed_experts)` separate expert calls
    (moe-modernization Requirement 5.1).

    Each token contributes `top_k` `(token, expert)` dispatch pairs. Pairs
    are grouped by expert (`argsort`), each *active* expert's tokens are
    laid into row `k` of a padded `(K, G, d_model)` grid (`K` = number of
    experts that got at least one token, `G` = the largest group), the
    expert FFN runs batched over `K`, the gate weights are applied, and the
    results are scatter-added back to `(n_tokens, d_model)`.

    - Padded slots are masked to exactly `0` before the scatter, so the
      result matches the per-expert loop within `1e-5` (Requirement 5.2).
    - An expert that got zero tokens is never stacked, never multiplied,
      and receives no gradient (Requirement 5.3).
    - Cost is `~O(P · d_model · d_ff)` regardless of `len(routed_experts)`
      (with balanced routing `K·G ≈ P`), so a 32-expert layer runs in
      roughly the wall-clock of an 8-expert one rather than 4× it
      (Requirement 5.5).
    """
    n_tokens, d_model = x_flat.shape
    top_k = topk_indices.shape[1]
    n_experts = len(routed_experts)
    device = x_flat.device
    out = x_flat.new_zeros(n_tokens, d_model)

    pair_expert = topk_indices.reshape(-1)  # (P,)
    P = pair_expert.numel()
    if P == 0:
        return out
    pair_token = torch.arange(n_tokens, device=device).repeat_interleave(top_k)
    pair_weight = topk_weights.reshape(-1)

    counts = torch.bincount(pair_expert, minlength=n_experts)  # (E,)
    active = torch.nonzero(counts, as_tuple=True)[0]  # (K,) ascending expert ids
    active_counts = counts[active]  # (K,)
    num_active = active.numel()
    group_size = int(active_counts.max().item())

    gated = activation in ("swiglu", "geglu")
    expert_ids = active.tolist()
    w_first = _stack_expert_weights(routed_experts, expert_ids, "w_gate" if gated else "w_1")
    w_second = _stack_expert_weights(routed_experts, expert_ids, "w_up") if gated else None
    w_out = _stack_expert_weights(routed_experts, expert_ids, "w_down" if gated else "w_2")

    order = torch.argsort(pair_expert, stable=True)  # groups pairs by expert
    sorted_token = pair_token[order]
    sorted_weight = pair_weight[order]
    sorted_expert = pair_expert[order]

    # global expert id -> grid row; every dispatched expert is in `active`.
    expert_to_row = torch.full((n_experts,), -1, device=device, dtype=torch.long)
    expert_to_row[active] = torch.arange(num_active, device=device)
    row_of_pair = expert_to_row[sorted_expert]  # (P,) non-decreasing, in [0, K)
    row_start = active_counts.cumsum(0) - active_counts  # (K,)
    slot_of_pair = torch.arange(P, device=device) - row_start[row_of_pair]  # (P,) in [0, G)

    grid = torch.full((num_active, group_size), -1, device=device, dtype=torch.long)
    grid[row_of_pair, slot_of_pair] = torch.arange(P, device=device)
    valid = grid >= 0  # (K, G)
    gathered = grid.clamp(min=0)

    token_grid = sorted_token[gathered]  # (K, G)
    weight_grid = torch.where(valid, sorted_weight[gathered], sorted_weight.new_zeros(()))
    xg = x_flat[token_grid]  # (K, G, d_model)

    pre = torch.bmm(xg, w_first.transpose(1, 2))  # (K, G, d_ff)
    if activation == "swiglu":
        h = F.silu(pre) * torch.bmm(xg, w_second.transpose(1, 2))
    elif activation == "geglu":
        h = F.gelu(pre) * torch.bmm(xg, w_second.transpose(1, 2))
    else:  # plain gelu
        h = F.gelu(pre)
    yg = torch.bmm(h, w_out.transpose(1, 2)) * weight_grid.unsqueeze(-1)  # (K, G, d_model)
    yg = torch.where(valid.unsqueeze(-1), yg, yg.new_zeros(()))

    out.index_add_(0, token_grid.reshape(-1), yg.reshape(-1, d_model).to(out.dtype))
    return out


def dispatch_gather(
    x_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_experts: nn.ModuleList,
    activation: str,
) -> torch.Tensor:
    """The small-batch expert path (inference-engineering task 17, Requirement 9.1): the same result as `dispatch_batched`
    without its sort, its padded `(K, G)` grid or its validity masks.

    A decode step with `T` tokens has only `P = T * top_k` (token, expert) pairs. Each pair is its own row of a batched matmul:
    its token's activation `(1, d_model)` against its expert's weights. The weights of the *distinct* experts are stacked once
    (as `dispatch_batched` does) and indexed per pair, so an expert chosen by two tokens is read for both; when every pair has
    its own expert (always true for `T = 1`) there is nothing to index and the stack is used as it is. No padding, so no
    masking, and the answer matches `dispatch_batched` within floating point (the matmuls have different shapes).

    Cost: weight bytes of the distinct experts, plus a copy of `P - K` of them when pairs share experts. That copy is why
    this path is for *small* `T` (`MoELayer.gather_threshold`): at large `T` the grid wins."""
    n_tokens, d_model = x_flat.shape
    top_k = topk_indices.shape[1]
    out = x_flat.new_zeros(n_tokens, d_model)
    pair_expert = topk_indices.reshape(-1)
    P = pair_expert.numel()
    if P == 0:
        return out
    pair_token = torch.arange(n_tokens, device=x_flat.device).repeat_interleave(top_k)
    active, row_of_pair = torch.unique(pair_expert, return_inverse=True)            # K distinct expert ids (sorted), and each pair's row
    expert_ids = active.tolist()
    gated = activation in ("swiglu", "geglu")
    w_first = _stack_expert_weights(routed_experts, expert_ids, "w_gate" if gated else "w_1")
    w_second = _stack_expert_weights(routed_experts, expert_ids, "w_up") if gated else None
    w_out = _stack_expert_weights(routed_experts, expert_ids, "w_down" if gated else "w_2")
    pair_weight = topk_weights.reshape(-1)
    if len(expert_ids) != P:                                                         # some pair shares an expert: one weight row per pair
        w_first, w_out = w_first[row_of_pair], w_out[row_of_pair]
        w_second = w_second[row_of_pair] if gated else None
    else:                                                                            # all distinct: pair i uses stack row `row_of_pair[i]`, a permutation,
        order = torch.argsort(row_of_pair)                                           # so reorder the pairs to match the stack instead of copying weights
        pair_token, pair_weight = pair_token[order], pair_weight[order]
    xg = x_flat[pair_token].unsqueeze(1)                                             # (P, 1, d_model)
    pre = torch.bmm(xg, w_first.transpose(1, 2))
    if activation == "swiglu":
        h = F.silu(pre) * torch.bmm(xg, w_second.transpose(1, 2))
    elif activation == "geglu":
        h = F.gelu(pre) * torch.bmm(xg, w_second.transpose(1, 2))
    else:
        h = F.gelu(pre)
    y = torch.bmm(h, w_out.transpose(1, 2)) * pair_weight.view(P, 1, 1)             # (P, 1, d_model)
    out.index_add_(0, pair_token, y.reshape(P, d_model).to(out.dtype))
    return out


class MoELayer(nn.Module):
    """Top-k routed experts + always-on shared experts (Requirement
    2.1-2.3): routed-expert outputs are combined with renormalized gate
    weights, shared-expert outputs are added unweighted, and a routed
    expert that receives zero tokens this batch is simply skipped —
    no error, no gradient for it this step (Requirement 2.5).

    The routed experts stay an `nn.ModuleList` of `nn.Linear`-based expert
    modules (so a parent-spec checkpoint loads with **no** key migration,
    and `moe.routed_experts[i]` still works for the trace path and the
    param-counting helpers), but `forward` runs them through
    `dispatch_batched` -- a few batched `bmm`s -- rather than a Python loop
    (moe-modernization Requirement 5.1). `forward_with_trace` keeps the
    explicit per-expert loop (Requirement 5.4).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.top_k = config.top_k
        self.n_routed_experts = config.n_routed_experts
        self.activation = config.activation  # which expert FFN dispatch_batched runs
        # moe-modernization Requirement 4: both default to the pre-spec path
        # ("softmax", 0.0), so a config written before this spec routes
        # bit-identically to today.
        self.router_scoring = config.router_scoring
        self.router_z_loss_weight = config.router_z_loss_weight
        # Requirement 4.4: only consulted with the loss-free balancer; 0 == off.
        self.seq_balance_loss_weight = config.seq_balance_loss_weight

        # inference-engineering task 17: below this many tokens in one forward the layer uses `dispatch_gather` instead of
        # `dispatch_batched`. 0 (the default) never does, so every existing path is unchanged. Not a config field: it is a property of a
        # serving run, set by `PagedRunner` for the duration of a forward.
        self.gather_threshold = 0

        self.router = Router(config.d_model, config.n_routed_experts)
        self.routed_experts = nn.ModuleList(
            build_expert(config) for _ in range(config.n_routed_experts)
        )
        self.shared_experts = nn.ModuleList(
            build_expert(config) for _ in range(config.n_shared_experts)
        )
        self.balancer = build_balancer(config)

    def forward(
        self, x: torch.Tensor, token_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`token_mask` (inference spec task 7; `None` = every token is real,
        which is exactly the original code): a `(batch, seq_len)` **bool**
        tensor, `False` marking padding. Padding is a token like any other to a
        router, so without this it is routed, counted in the load statistics,
        folded into the balancer's update and the aux loss, and makes experts
        that no real token chose get read. With the mask, padded positions are
        dropped *before* the router, so none of that happens, and they receive
        zeros back (the residual connection then passes their hidden state
        through unchanged). Real tokens' outputs are the same either way: this
        repo's routing is per token and has no expert capacity limit, so a pad
        cannot evict a real token. What the mask fixes is the statistics, the
        balancer, the aux loss and the expert weights that get read."""
        batch, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)
        if token_mask is not None:
            return self._forward_masked(x, x_flat, token_mask)
        output, aux_loss = self._route_and_combine(x_flat, seq_len)
        return output.view(batch, seq_len, d_model), aux_loss

    def _forward_masked(
        self, x: torch.Tensor, x_flat: torch.Tensor, token_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, seq_len, d_model = x.shape
        if token_mask.dtype != torch.bool or token_mask.shape != (batch, seq_len):
            raise ValueError(
                f"token_mask must be a bool tensor of shape {(batch, seq_len)}, "
                f"got {token_mask.dtype} {tuple(token_mask.shape)}"
            )
        if self.seq_balance_loss_weight > 0 and hasattr(self.balancer, "sequence_balance_loss"):
            raise NotImplementedError(
                "the per-sequence balance loss needs every row to be a full sequence; "
                "it cannot be combined with a token_mask"
            )
        real = token_mask.reshape(-1).nonzero(as_tuple=True)[0]
        output = torch.zeros_like(x_flat)
        if real.numel() == 0:
            # Nothing was routed: report zero load rather than the previous call's counts.
            self.last_expert_counts = torch.zeros(
                self.n_routed_experts, dtype=torch.long, device=x.device
            )
            return output.view(batch, seq_len, d_model), None
        routed, aux_loss = self._route_and_combine(x_flat[real], seq_len)
        output = output.index_copy(0, real, routed.to(output.dtype))
        return output.view(batch, seq_len, d_model), aux_loss

    def _route_and_combine(
        self, x_flat: torch.Tensor, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The MoE computation on a flat `(n_tokens, d_model)` batch: route,
        record load, update the balancer, run routed and shared experts, return
        the flat output and the aux loss. Moved out of `forward` unchanged so
        the masked path can run it on the real tokens only."""
        d_model = x_flat.shape[-1]
        router_logits = self.router(x_flat)
        topk_indices, topk_weights, routing_probs = score_and_select(
            router_logits, self.balancer, self.top_k, self.router_scoring
        )
        # Cached for Trainer's expert-utilization logging (Requirement 8.2, task 10) --
        # not part of forward's return signature, so no existing caller is disturbed.
        self.last_expert_counts = torch.bincount(
            topk_indices.detach().flatten(), minlength=self.n_routed_experts
        )
        if self.training:
            # "After each training step" (design.md) -- gated on train/eval mode
            # exactly like BatchNorm's running-stats update, so an eval-only
            # forward pass (Trainer._evaluate) never perturbs the bias with
            # validation-set load stats. No-op for AuxLossBalancer.
            self.balancer.update(self.last_expert_counts)

        # Requirement 5.1: batched dispatch instead of a per-expert Python
        # loop. `dispatch_batched` handles the zero-token-expert skip
        # (Requirement 5.3) and the autocast dtype upcast on its final
        # scatter, so this is a drop-in replacement for the old loop and
        # matches it within 1e-5 (Requirement 5.2).
        dispatch = dispatch_gather if (self.gather_threshold and x_flat.shape[0] < self.gather_threshold) else dispatch_batched
        routed_output = dispatch(
            x_flat, topk_indices, topk_weights, self.routed_experts, self.activation
        )

        shared_output = torch.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_output = shared_output + expert(x_flat)

        output = routed_output + shared_output
        aux_loss = self.balancer.aux_loss(routing_probs, topk_indices)
        aux_loss = self._add_router_z_loss(aux_loss, router_logits)
        aux_loss = self._add_seq_balance_loss(aux_loss, routing_probs, topk_indices, seq_len)
        return output, aux_loss

    def _add_seq_balance_loss(
        self,
        aux_loss: torch.Tensor | None,
        routing_probs: torch.Tensor,
        topk_indices: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor | None:
        """Requirement 4.4: fold DeepSeek-V3's complementary per-sequence
        balance loss into the aux-loss total, at `seq_balance_loss_weight`.
        Only the loss-free balancer provides `sequence_balance_loss` (the
        aux-loss balancer already has a batch-wide term), so this is a no-op
        for `moe_balancing == "aux_loss"` and when the weight is `0` (the
        default) -- both keep the pre-spec aux loss bit-identical.
        """
        if self.seq_balance_loss_weight <= 0:
            return aux_loss
        seq_balance_loss = getattr(self.balancer, "sequence_balance_loss", None)
        if seq_balance_loss is None:
            return aux_loss
        sb = seq_balance_loss(
            routing_probs, topk_indices, seq_len, self.top_k, self.seq_balance_loss_weight
        )
        return sb if aux_loss is None else aux_loss + sb

    def _add_router_z_loss(
        self, aux_loss: torch.Tensor | None, router_logits: torch.Tensor
    ) -> torch.Tensor | None:
        """Requirement 4.3: add `router_z_loss_weight * mean(logsumexp(
        router_logits)^2)` -- the ST-MoE penalty on the router's pre-softmax
        logits -- into the MoE aux-loss total. Balancer-independent: it also
        applies with the loss-free balancer, where `aux_loss` is otherwise
        `None` (then the router z-loss becomes the whole term). Off (weight
        `0`, the default) returns `aux_loss` untouched, so the pre-spec path
        is bit-identical.
        """
        if self.router_z_loss_weight <= 0:
            return aux_loss
        z_loss = self.router_z_loss_weight * torch.logsumexp(
            router_logits.float(), dim=-1
        ).pow(2).mean()
        return z_loss if aux_loss is None else aux_loss + z_loss

    def forward_with_trace(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict]:
        """Same computation as `forward`, additionally capturing every
        intermediate tensor `LayerTrace` needs (Requirement 7.1). Only
        `TransformerBlock.forward_with_trace` calls this.
        """
        batch, seq_len, d_model = x.shape
        x_flat = x.reshape(-1, d_model)

        router_logits = self.router(x_flat)
        topk_indices, topk_weights, routing_probs = score_and_select(
            router_logits, self.balancer, self.top_k, self.router_scoring
        )
        self.last_expert_counts = torch.bincount(
            topk_indices.detach().flatten(), minlength=self.n_routed_experts
        )

        routed_output = torch.zeros_like(x_flat)
        expert_outputs: dict[int, torch.Tensor] = {}
        for expert_id, expert in enumerate(self.routed_experts):
            token_idx, slot_idx = (topk_indices == expert_id).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue  # Requirement 2.5, mirrored in the trace: no entry for a skipped expert
            expert_out = expert(x_flat[token_idx])
            expert_outputs[expert_id] = expert_out
            gate = topk_weights[token_idx, slot_idx].unsqueeze(-1)
            routed_output.index_add_(0, token_idx, gate * expert_out)

        shared_output = torch.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_output = shared_output + expert(x_flat)

        output = (routed_output + shared_output).view(batch, seq_len, d_model)
        aux_loss = self.balancer.aux_loss(routing_probs, topk_indices)
        aux_loss = self._add_router_z_loss(aux_loss, router_logits)
        aux_loss = self._add_seq_balance_loss(aux_loss, routing_probs, topk_indices, seq_len)

        trace = {
            "router_logits": router_logits,
            "router_probs": routing_probs,
            "topk_indices": topk_indices,
            "topk_weights": topk_weights,
            "expert_outputs": expert_outputs,
        }
        return output, aux_loss, trace

if __name__ == "__main__":
    from qwenmoe.config import ModelConfig

    config = ModelConfig(vocab_size=50, d_model=16, d_ff=32, n_routed_experts=4, n_shared_experts=1, top_k=1, max_seq_len=8)
    moe_layer = MoELayer(config)
    x = torch.randn(2, 4, config.d_model)
    output, aux_loss, trace = moe_layer.forward_with_trace(x)
    print("Output shape:", output.shape)
    print("Auxiliary loss:", aux_loss)
    print("Trace:", trace)  