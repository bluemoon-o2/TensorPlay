# mypy: allow-untyped-defs
"""Sparse Mixture-of-Experts (MoE) routing, token permutation, and expert layers.

Provides:
* :class:`TopKRouter` and :class:`NoisyTopKRouter` with top-k gating, optional
  expert capacity limits, top-k probability normalization, load-balancing
  auxiliary loss, and router z-loss.
* :func:`permute_tokens` and :func:`unpermute_tokens` for differentiable
  grouping of token activations by assigned expert with int32 cumulative group
  boundaries suitable for grouped GEMM kernels.
* :class:`MoELayer` with packed 3D expert weights ``[num_experts, out, in]``,
  zero-loop dispatch to :func:`tensorplay.nn.functional.grouped_mm` on
  supported devices/dtypes, differentiable fallback otherwise, and optional
  shared experts.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay import Tensor
from tensorplay.nn.parameter import Parameter

from .linear import Linear
from .modern_block import SwiGLUMLP
from .module import Module

__all__ = [
    "MoELayer",
    "NoisyTopKRouter",
    "RouterOutput",
    "TopKRouter",
    "permute_tokens",
    "unpermute_tokens",
]

_ACTIVATIONS = {
    "silu": F.silu,
    "gelu": F.gelu,
    "relu": F.relu,
}

_CUDA_GROUPED_MM_DTYPES = frozenset(
    (tp.float16, tp.bfloat16, tp.float32, tp.float64)
)
_MPS_GROUPED_MM_DTYPES = frozenset((tp.float16, tp.bfloat16, tp.float32))
_CPU_GROUPED_MM_DTYPES = frozenset((tp.float32, tp.float64))


class RouterOutput(NamedTuple):
    """Structured output returned by MoE routers.

    Attributes:
        weights: Routing weights of shape ``(*leading, top_k)``.
        indices: Selected expert indices of shape ``(*leading, top_k)`` with
            dtype ``int64``.
        aux_loss: Scalar load-balancing auxiliary loss.
        z_loss: Scalar router logit z-loss.
    """

    weights: Tensor
    indices: Tensor
    aux_loss: Tensor
    z_loss: Tensor


def _supports_native_grouped_mm(x: Tensor, weight: Tensor) -> bool:
    """Return whether native ``F.grouped_mm`` supports ``(x, weight)``."""
    if x.device != weight.device or x.dtype != weight.dtype:
        return False
    if x.device.type == "cuda":
        return x.dtype in _CUDA_GROUPED_MM_DTYPES
    if x.device.type == "mps":
        return x.dtype in _MPS_GROUPED_MM_DTYPES
    if x.device.type == "cpu":
        return x.dtype in _CPU_GROUPED_MM_DTYPES
    return False


def _grouped_linear_fallback(x: Tensor, weight: Tensor, offs: Tensor) -> Tensor:
    """Differentiable per-expert linear fallback when native grouped_mm is unavailable.

    Args:
        x: Packed activations of shape ``[total_rows, in_features]``.
        weight: Packed expert weights of shape ``[num_experts, out_features, in_features]``.
        offs: Cumulative exclusive group end indices of shape ``[num_experts]``.
    """
    total_rows = x.shape[0]
    out_features = weight.shape[1]
    if total_rows == 0:
        return x.new_empty((0, out_features))
    offs_list = offs.tolist()
    parts: list[Tensor] = []
    start = 0
    for expert_idx, end in enumerate(offs_list):
        if end > start:
            parts.append(F.linear(x[start:end], weight[expert_idx]))
        start = end
    if start < total_rows:
        parts.append(x.new_zeros((total_rows - start, out_features)))
    if not parts:
        return x.new_zeros((total_rows, out_features))
    return tp.cat(parts, dim=0)


def _grouped_linear(x: Tensor, weight: Tensor, offs: Tensor) -> Tensor:
    """Apply packed expert weights ``[E, out, in]`` to expert-grouped rows ``[M, in]``."""
    if (
        x.device.type == "mps"
        and weight.device.type == "mps"
        and x.dtype in _MPS_GROUPED_MM_DTYPES
        and weight.dtype in _MPS_GROUPED_MM_DTYPES
    ):
        from tensorplay.mps.mega_ops import mps_grouped_linear

        return mps_grouped_linear(x, weight, offs)
    if _supports_native_grouped_mm(x, weight):
        return F.grouped_mm(x, weight.transpose(1, 2), offs)
    return _grouped_linear_fallback(x, weight, offs)


def permute_tokens(
    tokens: Tensor,
    expert_indices: Tensor,
    num_experts: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Group token activations contiguously by assigned expert IDs.

    Args:
        tokens: Input activations of shape ``[..., hidden_size]``.
        expert_indices: Integer expert assignments of shape ``[..., top_k]``
            with values in ``[0, num_experts)``.
        num_experts: Total number of experts.

    Returns:
        A 3-tuple ``(permuted_tokens, row_id_map, offs)`` where:
        * ``permuted_tokens`` has shape ``[num_tokens * top_k, hidden_size]``
          ordered by ascending expert index (differentiable with respect to
          ``tokens``).
        * ``row_id_map`` has shape ``[num_tokens * top_k]`` (``int64``),
          recording the flattened source assignment index for each permuted row.
        * ``offs`` has shape ``[num_experts]`` (``int32``), holding the
          cumulative exclusive end row boundary for each expert.
    """
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    if tokens.ndim < 2:
        raise ValueError(f"tokens must be at least 2D, got shape {tuple(tokens.shape)}")
    if expert_indices.ndim < 2:
        raise ValueError(
            f"expert_indices must be at least 2D, got shape {tuple(expert_indices.shape)}"
        )

    hidden_size = tokens.shape[-1]
    top_k = expert_indices.shape[-1]
    tokens_2d = tokens.reshape(-1, hidden_size)
    indices_2d = expert_indices.reshape(-1, top_k)
    num_tokens = tokens_2d.shape[0]
    if indices_2d.shape[0] != num_tokens:
        raise ValueError(
            f"token count mismatch between tokens ({num_tokens}) and "
            f"expert_indices ({indices_2d.shape[0]})"
        )

    if num_tokens == 0 or top_k == 0:
        empty_tokens = tokens_2d.new_empty((0, hidden_size))
        empty_map = tp.empty((0,), dtype=tp.int64, device=tokens.device)
        offs = tp.zeros((num_experts,), dtype=tp.int32, device=tokens.device)
        return empty_tokens, empty_map, offs

    if (
        tokens.device.type == "mps"
        and expert_indices.device.type == "mps"
        and tokens.dtype in _MPS_GROUPED_MM_DTYPES
        and num_experts <= 256
    ):
        from tensorplay.mps.mega_ops import mps_moe_permute

        fused = mps_moe_permute(tokens, expert_indices, num_experts)
        if fused is not None:
            return fused

    flat_experts = indices_2d.reshape(-1).to(tp.int64)
    row_id_map = tp.argsort(flat_experts, stable=True)
    token_indices = row_id_map // top_k
    permuted_tokens = tokens_2d.index_select(0, token_indices)
    expert_counts = tp.bincount(flat_experts, minlength=num_experts)
    offs = expert_counts.cumsum(0).to(tp.int32)
    return permuted_tokens, row_id_map, offs


def unpermute_tokens(
    permuted_tokens: Tensor,
    row_id_map: Tensor,
    router_weights: Tensor | None = None,
    *,
    num_tokens: int | None = None,
) -> Tensor:
    """Invert :func:`permute_tokens` and optionally weight-combine top-k outputs.

    Args:
        permuted_tokens: Expert-grouped outputs of shape ``[M, hidden_size]``.
        row_id_map: Mapping tensor of shape ``[M]`` returned by
            :func:`permute_tokens`.
        router_weights: Optional routing weights of shape ``[..., top_k]``.
            When provided, permuted rows are scaled by their corresponding
            weights and summed back into ``[..., hidden_size]``.
        num_tokens: Original token count when ``router_weights`` is ``None``
            and multiple top-k rows should be reduced back to ``num_tokens``.

    Returns:
        Unpermuted activations (differentiable with respect to both
        ``permuted_tokens`` and ``router_weights``).
    """
    if permuted_tokens.ndim != 2:
        raise ValueError(
            f"permuted_tokens must be 2D, got shape {tuple(permuted_tokens.shape)}"
        )
    hidden_size = permuted_tokens.shape[1]

    if (
        permuted_tokens.device.type == "mps"
        and row_id_map.device.type == "mps"
        and permuted_tokens.dtype in _MPS_GROUPED_MM_DTYPES
        and (router_weights is None or router_weights.device.type == "mps")
    ):
        from tensorplay.mps.mega_ops import mps_moe_unpermute

        fused = mps_moe_unpermute(
            permuted_tokens,
            row_id_map,
            router_weights,
            num_tokens=num_tokens,
        )
        if fused is not None:
            return fused

    if router_weights is not None:
        top_k = router_weights.shape[-1]
        leading_shape = router_weights.shape[:-1]
        n_tokens = router_weights.numel() // top_k if top_k > 0 else 0
        if n_tokens == 0 or permuted_tokens.shape[0] == 0:
            return permuted_tokens.new_zeros((*leading_shape, hidden_size))
        permuted_weights = (
            router_weights.reshape(-1)
            .index_select(0, row_id_map)
            .to(permuted_tokens.dtype)
        )
        weighted = permuted_tokens * permuted_weights.unsqueeze(-1)
        token_indices = row_id_map // top_k
        out = permuted_tokens.new_zeros((n_tokens, hidden_size))
        out = out.index_add(0, token_indices, weighted)
        return out.reshape(*leading_shape, hidden_size)

    total_rows = permuted_tokens.shape[0]
    if total_rows == 0:
        out_rows = 0 if num_tokens is None else num_tokens
        return permuted_tokens.new_zeros((out_rows, hidden_size))

    if num_tokens is None or num_tokens == total_rows:
        out = permuted_tokens.new_zeros((total_rows, hidden_size))
        return out.index_add(0, row_id_map, permuted_tokens)

    if total_rows % num_tokens != 0:
        raise ValueError(
            f"permuted_tokens rows ({total_rows}) must be divisible by "
            f"num_tokens ({num_tokens})"
        )
    top_k = total_rows // num_tokens
    token_indices = row_id_map // top_k
    out = permuted_tokens.new_zeros((num_tokens, hidden_size))
    return out.index_add(0, token_indices, permuted_tokens)


class TopKRouter(Module):
    """Top-k token-to-expert router with load-balancing and z-loss regularization.

    Args:
        hidden_size: Input feature dimension.
        num_experts: Number of experts to route among.
        top_k: Number of experts selected per token.
        capacity_factor: Optional per-expert token capacity multiplier. When set,
            each expert accepts at most
            ``ceil(capacity_factor * num_tokens * top_k / num_experts)`` tokens
            (minimum 1); overflow assignments have their routing weights zeroed.
        norm_topk_prob: If ``True``, renormalize each token's top-k weights so
            they sum to 1 before applying any capacity mask.
        aux_loss_coef: Weight on the load-balancing auxiliary loss.
        z_loss_coef: Weight on the router logit z-loss.
        bias: Whether the gating linear projection includes a bias term.
        eps: Numerical floor for top-k weight renormalization.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int = 2,
        *,
        capacity_factor: float | None = None,
        norm_topk_prob: bool = True,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 1e-3,
        bias: bool = False,
        eps: float = 1e-6,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {num_experts}")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(
                f"top_k must satisfy 1 <= top_k <= num_experts ({num_experts}), got {top_k}"
            )
        if capacity_factor is not None and capacity_factor <= 0.0:
            raise ValueError(
                f"capacity_factor must be > 0 when specified, got {capacity_factor}"
            )
        if aux_loss_coef < 0.0:
            raise ValueError(f"aux_loss_coef must be >= 0, got {aux_loss_coef}")
        if z_loss_coef < 0.0:
            raise ValueError(f"z_loss_coef must be >= 0, got {z_loss_coef}")

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_coef = float(aux_loss_coef)
        self.z_loss_coef = float(z_loss_coef)
        self.eps = float(eps)

        self.gate = Linear(
            hidden_size, num_experts, bias=bias, device=device, dtype=dtype
        )

    def _compute_logits(self, hidden_states_2d: Tensor) -> Tensor:
        return self.gate(hidden_states_2d)

    def _apply_capacity_limit(
        self, topk_weights: Tensor, topk_indices: Tensor
    ) -> Tensor:
        """Zero out weights for assignments exceeding per-expert capacity."""
        num_tokens = topk_indices.shape[0]
        if self.capacity_factor is None or num_tokens == 0:
            return topk_weights

        capacity = max(
            1,
            int(
                math.ceil(
                    self.capacity_factor * num_tokens * self.top_k / self.num_experts
                )
            ),
        )
        flat_experts = topk_indices.reshape(-1).to(tp.int64)
        total_assignments = flat_experts.shape[0]
        sorted_order = tp.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts.index_select(0, sorted_order)
        counts = tp.bincount(flat_experts, minlength=self.num_experts)
        ends = counts.cumsum(0)
        starts = ends - counts
        positions = tp.arange(total_assignments, device=flat_experts.device, dtype=tp.int64)
        rank_in_sorted = positions - starts.index_select(0, sorted_experts)
        rank = tp.empty_like(rank_in_sorted)
        rank.scatter_(0, sorted_order, rank_in_sorted)
        keep_mask = (rank < capacity).reshape_as(topk_indices)
        return topk_weights * keep_mask.to(topk_weights.dtype)

    def forward(self, hidden_states: Tensor) -> RouterOutput:
        leading_shape = hidden_states.shape[:-1]
        x_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        num_tokens = x_2d.shape[0]

        logits = self._compute_logits(x_2d)

        if (
            num_tokens > 0
            and self.capacity_factor is None
            and self.num_experts <= 256
            and self.top_k <= 16
            and logits.device.type == "mps"
            and logits.dtype in _MPS_GROUPED_MM_DTYPES
        ):
            from tensorplay.mps.mega_ops import mps_moe_router_topk

            fused = mps_moe_router_topk(
                logits,
                self.top_k,
                self.num_experts,
                norm_topk_prob=self.norm_topk_prob,
                eps=self.eps,
                norm_mode=1,
                aux_loss_coef=self.aux_loss_coef,
                z_loss_coef=self.z_loss_coef,
                out_dtype=hidden_states.dtype,
                leading_shape=tuple(leading_shape),
                need_aux=True,
            )
            if fused is not None:
                weights, indices, aux_loss, z_loss = fused
                return RouterOutput(
                    weights=weights,
                    indices=indices,
                    aux_loss=aux_loss,
                    z_loss=z_loss,
                )

        logits_fp32 = logits.float()
        router_probs = F.softmax(logits_fp32, dim=-1)

        topk_weights, topk_indices = tp.topk(router_probs, k=self.top_k, dim=-1)
        if self.norm_topk_prob:
            denom = topk_weights.sum(dim=-1, keepdim=True).clamp(min=self.eps)
            topk_weights = topk_weights / denom

        if self.capacity_factor is not None:
            topk_weights = self._apply_capacity_limit(topk_weights, topk_indices)

        if num_tokens == 0:
            zero = logits_fp32.sum() * 0.0
            aux_loss = zero
            z_loss = zero
        else:
            # Load-balancing auxiliary loss: E * sum_e (f_e * P_e).
            # f_e is the fraction of assignments routed to expert e;
            # P_e is the mean routing probability assigned to expert e.
            flat_experts = topk_indices.reshape(-1).to(tp.int64)
            tokens_per_expert = tp.bincount(
                flat_experts, minlength=self.num_experts
            ).to(router_probs.dtype)
            f = tokens_per_expert / float(flat_experts.numel())
            p_mean = router_probs.mean(dim=0)
            aux_loss = (f * p_mean).sum() * (self.aux_loss_coef * self.num_experts)

            # Router z-loss: mean(logsumexp(logits)^2).
            log_z = tp.logsumexp(logits_fp32, dim=-1)
            z_loss = (log_z * log_z).mean() * self.z_loss_coef

        weights = topk_weights.to(hidden_states.dtype).reshape(
            *leading_shape, self.top_k
        )
        indices = topk_indices.to(tp.int64).reshape(*leading_shape, self.top_k)
        return RouterOutput(
            weights=weights,
            indices=indices,
            aux_loss=aux_loss,
            z_loss=z_loss,
        )

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, num_experts={self.num_experts}, "
            f"top_k={self.top_k}, capacity_factor={self.capacity_factor}, "
            f"norm_topk_prob={self.norm_topk_prob}"
        )


class NoisyTopKRouter(TopKRouter):
    """Top-k router that injects learned Gaussian exploration noise during training.

    Adds ``N(0, 1) * (softplus(noise_proj(x)) + noise_eps)`` to gating logits
    when ``self.training`` is ``True``; behaves identically to
    :class:`TopKRouter` during evaluation.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int = 2,
        *,
        noise_eps: float = 1e-2,
        capacity_factor: float | None = None,
        norm_topk_prob: bool = True,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 1e-3,
        bias: bool = False,
        eps: float = 1e-6,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            hidden_size,
            num_experts,
            top_k=top_k,
            capacity_factor=capacity_factor,
            norm_topk_prob=norm_topk_prob,
            aux_loss_coef=aux_loss_coef,
            z_loss_coef=z_loss_coef,
            bias=bias,
            eps=eps,
            device=device,
            dtype=dtype,
        )
        if noise_eps < 0.0:
            raise ValueError(f"noise_eps must be >= 0, got {noise_eps}")
        self.noise_eps = float(noise_eps)
        self.noise_proj = Linear(
            hidden_size, num_experts, bias=bias, device=device, dtype=dtype
        )

    def _compute_logits(self, hidden_states_2d: Tensor) -> Tensor:
        clean_logits = self.gate(hidden_states_2d)
        if not self.training:
            return clean_logits
        noise_std = F.softplus(self.noise_proj(hidden_states_2d)) + self.noise_eps
        return clean_logits + tp.randn_like(clean_logits) * noise_std

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, noise_eps={self.noise_eps}"


class _SimpleMLP(Module):
    """Two-layer MLP used when ``shared_experts`` is specified as an int with MLP mode."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        activation: str = "silu",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.up_proj = Linear(
            hidden_size, intermediate_size, bias=False, device=device, dtype=dtype
        )
        self.down_proj = Linear(
            intermediate_size, hidden_size, bias=False, device=device, dtype=dtype
        )
        self._act_fn = _ACTIVATIONS[activation]

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self._act_fn(self.up_proj(x)))


class MoELayer(Module):
    """Sparse Mixture-of-Experts feed-forward layer with packed 3D expert weights.

    Expert parameters are stored as 3D tensors ``[num_experts, out, in]`` so
    all active experts execute through grouped matrix multiplications
    (:func:`tensorplay.nn.functional.grouped_mm`) without per-expert Python
    loops on supported devices and dtypes.

    Args:
        hidden_size: Input and output feature dimension.
        intermediate_size: Per-expert hidden dimension. Defaults to
            ``4 * hidden_size * 2 // 3`` for SwiGLU experts and
            ``4 * hidden_size`` for plain MLP experts.
        num_experts: Number of routed experts.
        top_k: Number of routed experts activated per token.
        expert_type: Expert architecture, either ``"swiglu"`` or ``"mlp"``.
        activation: Activation name for ``expert_type="mlp"``
            (``"silu"``, ``"gelu"``, or ``"relu"``).
        capacity_factor: Optional expert capacity multiplier passed to the router.
        norm_topk_prob: Whether to renormalize top-k routing probabilities.
        aux_loss_coef: Coefficient on the router load-balancing loss.
        z_loss_coef: Coefficient on the router z-loss.
        noisy_gating: If ``True``, instantiate :class:`NoisyTopKRouter` instead
            of :class:`TopKRouter` (ignored when ``router`` is supplied).
        shared_experts: Optional always-active shared expert branch. Accepts an
            ``nn.Module`` directly, a positive ``int`` specifying how many
            shared-expert widths to allocate, or ``None``.
        router: Optional pre-built router instance.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int | None = None,
        num_experts: int = 8,
        top_k: int = 2,
        *,
        expert_type: Literal["swiglu", "mlp"] = "swiglu",
        activation: str = "silu",
        capacity_factor: float | None = None,
        norm_topk_prob: bool = True,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 1e-3,
        noisy_gating: bool = False,
        shared_experts: Module | int | None = None,
        router: TopKRouter | None = None,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if expert_type not in ("swiglu", "mlp"):
            raise ValueError(
                f"expert_type must be 'swiglu' or 'mlp', got {expert_type!r}"
            )
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {tuple(_ACTIVATIONS)}, got {activation!r}"
            )
        if intermediate_size is None:
            intermediate_size = (
                4 * hidden_size * 2 // 3
                if expert_type == "swiglu"
                else 4 * hidden_size
            )
        if intermediate_size <= 0:
            raise ValueError(
                f"intermediate_size must be positive, got {intermediate_size}"
            )

        factory_kwargs = {"device": device, "dtype": dtype}
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_type = expert_type
        self.activation = activation
        self._act_fn = _ACTIVATIONS[activation]

        if router is not None:
            self.router: TopKRouter = router
        else:
            router_cls = NoisyTopKRouter if noisy_gating else TopKRouter
            self.router = router_cls(
                hidden_size,
                num_experts,
                top_k=top_k,
                capacity_factor=capacity_factor,
                norm_topk_prob=norm_topk_prob,
                aux_loss_coef=aux_loss_coef,
                z_loss_coef=z_loss_coef,
                **factory_kwargs,
            )

        if expert_type == "swiglu":
            self.w_gate: Parameter | None = Parameter(
                tp.empty((num_experts, intermediate_size, hidden_size), **factory_kwargs)
            )
        else:
            self.register_parameter("w_gate", None)
        self.w_up = Parameter(
            tp.empty((num_experts, intermediate_size, hidden_size), **factory_kwargs)
        )
        self.w_down = Parameter(
            tp.empty((num_experts, hidden_size, intermediate_size), **factory_kwargs)
        )

        if isinstance(shared_experts, Module):
            self.shared_experts: Module | None = shared_experts
        elif isinstance(shared_experts, int) and not isinstance(shared_experts, bool):
            if shared_experts < 0:
                raise ValueError(
                    f"shared_experts count must be >= 0, got {shared_experts}"
                )
            if shared_experts == 0:
                self.shared_experts = None
            elif expert_type == "swiglu":
                self.shared_experts = SwiGLUMLP(
                    hidden_size,
                    intermediate_size=intermediate_size * shared_experts,
                    bias=False,
                    **factory_kwargs,
                )
            else:
                self.shared_experts = _SimpleMLP(
                    hidden_size,
                    intermediate_size=intermediate_size * shared_experts,
                    activation=activation,
                    **factory_kwargs,
                )
        elif shared_experts is None:
            self.shared_experts = None
        else:
            raise TypeError(
                "shared_experts must be a Module, int, or None, "
                f"got {type(shared_experts).__name__}"
            )

        self.last_aux_loss: Tensor | None = None
        self.last_z_loss: Tensor | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        in_bound = 1.0 / math.sqrt(self.hidden_size)
        down_bound = 1.0 / math.sqrt(self.intermediate_size)
        with tp.no_grad():
            if self.w_gate is not None:
                self.w_gate.uniform_(-in_bound, in_bound)
            self.w_up.uniform_(-in_bound, in_bound)
            self.w_down.uniform_(-down_bound, down_bound)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        router_out = self.router(hidden_states)
        self.last_aux_loss = router_out.aux_loss
        self.last_z_loss = router_out.z_loss

        permuted, row_id_map, offs = permute_tokens(
            hidden_states, router_out.indices, self.num_experts
        )

        if self.expert_type == "swiglu":
            assert self.w_gate is not None
            gate = _grouped_linear(permuted, self.w_gate, offs)
            up = _grouped_linear(permuted, self.w_up, offs)
            if (
                gate.device.type == "mps"
                and gate.dtype in _MPS_GROUPED_MM_DTYPES
                and gate.dtype == up.dtype
            ):
                expert_hidden = tp.fused_swiglu(gate, up)
            else:
                expert_hidden = F.silu(gate) * up
        else:
            expert_hidden = self._act_fn(_grouped_linear(permuted, self.w_up, offs))

        expert_out = _grouped_linear(expert_hidden, self.w_down, offs)
        output = unpermute_tokens(expert_out, row_id_map, router_out.weights)

        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states)

        if return_aux:
            return output, router_out.aux_loss, router_out.z_loss
        return output

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}, "
            f"num_experts={self.num_experts}, top_k={self.top_k}, "
            f"expert_type={self.expert_type!r}, "
            f"shared_experts={self.shared_experts is not None}"
        )
