# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Native physics-attention and geometric neighborhood primitives.

Backed by native C++/CUDA kernels in ``p10`` dispatched through the core
Dispatcher (supporting CPU, CUDA, and ``PrivateUse1`` device plugins):

* :func:`physics_slice_aggregate`: Soft-assigns ``N`` spatial points onto ``M``
  learned latent physics slices with FP32/FP64 accumulation and optional
  domain-parallel reduction across ranks, without materializing ``[B, H, N, M]``.
* :func:`physics_deslice`: Projects attended latent physics tokens back onto
  the ``N`` spatial points.
* :func:`physics_attention`: End-to-end linear-time ``O(N * M + M^2)``
  Physics-Attention operator combining slice aggregation, scaled dot-product
  attention over latent physics tokens, and deslicing.
* :func:`knn_search` and :func:`radius_search`: Memory-bounded exact k-nearest
  neighbors and fixed-radius neighborhood search over arbitrary 3D/ND point
  clouds without allocating ``O(N * M)`` full pairwise distance matrices.
"""

from __future__ import annotations

import math

import tensorplay as tp
from tensorplay.autograd.function import Function
from tensorplay.graph import capturing as _capturing

__all__ = [
    "knn_search",
    "physics_attention",
    "physics_deslice",
    "physics_slice_aggregate",
    "radius_search",
]

_NATIVE_FLOATS = (tp.float32, tp.float64, tp.bfloat16, tp.float16)


def _native_slice_eligible(features: tp.Tensor, slice_logits: tp.Tensor) -> bool:
    if _capturing():
        return False
    if not hasattr(tp._C, "_physics_slice_aggregate"):
        return False
    if features.dim() != 4 or slice_logits.dim() != 4:
        return False
    if features.dtype not in _NATIVE_FLOATS or slice_logits.dtype not in _NATIVE_FLOATS:
        return False
    return features.shape[:3] == slice_logits.shape[:3]


class _NativePhysicsSliceAggregate(Function):
    @staticmethod
    def forward(ctx, features, slice_logits, point_mask, inv_temp):
        num, den = tp._C._physics_slice_aggregate(
            features, slice_logits, point_mask, float(inv_temp)
        )
        ctx.save_for_backward(features, slice_logits)
        ctx.point_mask = point_mask
        ctx.inv_temp = float(inv_temp)
        return num, den

    @staticmethod
    def backward(ctx, grad_num, grad_den):
        features, slice_logits = ctx.saved_tensors
        point_mask = ctx.point_mask
        inv_temp = ctx.inv_temp

        # When higher-order derivatives are requested (create_graph=True),
        # evaluate the exact differentiable backward formula so second-order
        # PDE/PINN gradients stay connected.
        if tp.is_grad_enabled():
            work_dtype = tp.float64 if features.dtype == tp.float64 else tp.float32
            f = features.to(work_dtype)
            l = slice_logits.to(work_dtype)
            gn = grad_num.to(work_dtype)
            gd = grad_den.to(work_dtype)
            p = tp.softmax(l * inv_temp, dim=-1)
            if point_mask is not None:
                pm = point_mask.to(device=p.device, dtype=work_dtype).unsqueeze(1).unsqueeze(-1)
                w = p * pm
            else:
                pm = None
                w = p
            g_feat = tp.matmul(w, gn)
            g_w = tp.matmul(f, gn.transpose(-2, -1)) + gd.transpose(-2, -1)
            g_p = g_w * pm if pm is not None else g_w
            dot_gp = (g_p * p).sum(dim=-1, keepdim=True)
            g_logits = p * (g_p - dot_gp) * inv_temp
            return g_feat.to(features.dtype), g_logits.to(slice_logits.dtype), None, None

        g_feat, g_logits = tp._C._physics_slice_aggregate_backward(
            grad_num, grad_den, features, slice_logits, point_mask, inv_temp
        )
        return g_feat, g_logits, None, None


def physics_slice_aggregate(
    features: tp.Tensor,
    slice_logits: tp.Tensor,
    *,
    temperature: float = 1.0,
    eps: float = 1e-5,
    point_mask: tp.Tensor | None = None,
    fp32_reduce: bool = True,
    domain_group=None,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Project spatial point features onto learned latent physics slices.

    Args:
        features: ``[B, H, N, D]`` local point features per head.
        slice_logits: ``[B, H, N, M]`` unnormalized slice assignment logits.
        temperature: Positive softmax temperature applied to ``slice_logits``.
        eps: Denominator stability floor when normalizing slices.
        point_mask: Optional ``[B, N]`` mask (1 valid, 0 padded).
        fp32_reduce: Keep slice reduction in float32 (or float64 for fp64 inputs).
        domain_group: Optional domain-parallel process group for reducing slice
            numerators and denominators across sharded spatial subdomains.

    Returns:
        ``(slice_tokens, slice_norm)`` of shapes ``[B, H, M, D]`` and
        ``[B, H, M, 1]``.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    inv_temp = 1.0 / float(temperature)
    orig_dtype = features.dtype

    if fp32_reduce and _native_slice_eligible(features, slice_logits):
        slice_num, slice_den = _NativePhysicsSliceAggregate.apply(
            features, slice_logits, point_mask, inv_temp
        )
    else:
        promote = fp32_reduce and orig_dtype in (tp.float16, tp.bfloat16)
        logits_work = slice_logits.float() if promote else slice_logits
        feat_work = features.float() if promote else features
        weights = tp.softmax(logits_work * inv_temp, dim=-1)
        if point_mask is not None:
            pm = point_mask.to(device=weights.device, dtype=weights.dtype).unsqueeze(1).unsqueeze(-1)
            weights = weights * pm
        slice_num = tp.matmul(weights.transpose(-2, -1), feat_work)
        slice_den = weights.sum(dim=-2, keepdim=False).unsqueeze(-1)

    if domain_group is not None:
        from tensorplay.nn.parallel.domain_parallel import domain_parallel_reduce_slices

        slice_num, slice_den = domain_parallel_reduce_slices(
            slice_num, slice_den, group=domain_group, fp32_reduce=fp32_reduce
        )

    slice_tokens = slice_num / (slice_den + float(eps))
    return slice_tokens.to(orig_dtype), slice_den


def physics_deslice(
    slice_tokens: tp.Tensor,
    slice_logits: tp.Tensor,
    *,
    temperature: float = 1.0,
    point_mask: tp.Tensor | None = None,
    fp32_weights: bool = True,
) -> tp.Tensor:
    """Broadcast attended latent physics tokens ``[B, H, M, D]`` back to ``[B, H, N, D]``."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    orig_dtype = slice_tokens.dtype
    inv_temp = 1.0 / float(temperature)
    logits_work = (
        slice_logits.float()
        if (fp32_weights and slice_logits.dtype in (tp.float16, tp.bfloat16))
        else slice_logits
    )
    scaled_logits = logits_work if inv_temp == 1.0 else logits_work * inv_temp
    weights = tp.softmax(scaled_logits, dim=-1)
    if point_mask is not None:
        pm = point_mask
        if pm.device != weights.device or pm.dtype != weights.dtype:
            pm = pm.to(device=weights.device, dtype=weights.dtype)
        weights = weights * pm.unsqueeze(1).unsqueeze(-1)
    weights_out = weights if weights.dtype == orig_dtype else weights.to(orig_dtype)
    return tp.matmul(weights_out, slice_tokens)


def physics_attention(
    features: tp.Tensor,
    slice_logits: tp.Tensor,
    q_weight: tp.Tensor,
    k_weight: tp.Tensor,
    v_weight: tp.Tensor,
    *,
    q_bias: tp.Tensor | None = None,
    k_bias: tp.Tensor | None = None,
    v_bias: tp.Tensor | None = None,
    temperature: float = 1.0,
    eps: float = 1e-5,
    point_mask: tp.Tensor | None = None,
    domain_group=None,
    fp32_reduce: bool = True,
    dropout_p: float = 0.0,
) -> tp.Tensor:
    """Linear-complexity Physics-Attention over unstructured spatial domains.

    Reduces ``N`` spatial features ``[B, H, N, D]`` into ``M`` physical-state
    slice tokens, computes multi-head scaled dot-product attention among the
    ``M`` slices (``O(M^2)``), and projects the result back onto all ``N``
    points. Supports multi-GPU spatial domain sharding via ``domain_group``.
    """
    from tensorplay.nn import functional as F

    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    if fp32_reduce and _native_slice_eligible(features, slice_logits):
        slice_tokens, _ = physics_slice_aggregate(
            features,
            slice_logits,
            temperature=temperature,
            eps=eps,
            point_mask=point_mask,
            fp32_reduce=fp32_reduce,
            domain_group=domain_group,
        )
        q = F.linear(slice_tokens, q_weight, q_bias)
        k = F.linear(slice_tokens, k_weight, k_bias)
        v = F.linear(slice_tokens, v_weight, v_bias)
        attended = F.scaled_dot_product_attention(
            q, k, v, is_causal=False, dropout_p=dropout_p
        )
        return physics_deslice(
            attended,
            slice_logits,
            temperature=temperature,
            point_mask=point_mask,
            fp32_weights=fp32_reduce,
        )

    # When slice weights are materialized (e.g. graph capture or non-native path),
    # compute softmax(slice_logits / temperature) * point_mask once and reuse it
    # for both slice aggregation and deslicing.
    orig_dtype = features.dtype
    inv_temp = 1.0 / float(temperature)
    promote = fp32_reduce and orig_dtype in (tp.float16, tp.bfloat16)
    logits_work = slice_logits.float() if (promote and slice_logits.dtype != tp.float32) else slice_logits
    feat_work = features.float() if (promote and features.dtype != tp.float32) else features
    scaled_logits = logits_work if inv_temp == 1.0 else logits_work * inv_temp
    weights = tp.softmax(scaled_logits, dim=-1)
    if point_mask is not None:
        pm = point_mask
        if pm.device != weights.device or pm.dtype != weights.dtype:
            pm = pm.to(device=weights.device, dtype=weights.dtype)
        weights = weights * pm.unsqueeze(1).unsqueeze(-1)
    slice_num = tp.matmul(weights.transpose(-2, -1), feat_work)
    slice_den = weights.sum(dim=-2, keepdim=False).unsqueeze(-1)
    if domain_group is not None:
        from tensorplay.nn.parallel.domain_parallel import domain_parallel_reduce_slices

        slice_num, slice_den = domain_parallel_reduce_slices(
            slice_num, slice_den, group=domain_group, fp32_reduce=fp32_reduce
        )
    slice_tokens = slice_num / (slice_den + float(eps))
    if slice_tokens.dtype != orig_dtype:
        slice_tokens = slice_tokens.to(orig_dtype)
    q = F.linear(slice_tokens, q_weight, q_bias)
    k = F.linear(slice_tokens, k_weight, k_bias)
    v = F.linear(slice_tokens, v_weight, v_bias)
    attended = F.scaled_dot_product_attention(
        q, k, v, is_causal=False, dropout_p=dropout_p
    )
    weights_out = weights if weights.dtype == orig_dtype else weights.to(orig_dtype)
    return tp.matmul(weights_out, attended)


def _pairwise_sq_dist(q_chunk: tp.Tensor, support: tp.Tensor) -> tp.Tensor:
    work_dtype = tp.float64 if q_chunk.dtype == tp.float64 else tp.float32
    qf = q_chunk.to(work_dtype)
    sf = support.to(work_dtype)
    q_norm = (qf * qf).sum(dim=-1, keepdim=True)
    s_norm = (sf * sf).sum(dim=-1).unsqueeze(1)
    dist_sq = q_norm + s_norm - 2.0 * tp.matmul(qf, sf.transpose(-2, -1))
    return dist_sq.clamp(min=0.0)


def knn_search(
    query: tp.Tensor,
    support: tp.Tensor,
    k: int,
    *,
    chunk_size: int = 1024,
    return_squared: bool = False,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Memory-bounded exact k-Nearest Neighbors search for 3D/ND point clouds.

    Dispatches directly to native CPU/CUDA ``p10`` kernels when supported, with
    a chunked fallback for very large ``k > 32`` on CUDA or captured graphs.
    """
    squeeze_batch = False
    if query.dim() == 2 and support.dim() == 2:
        query = query.unsqueeze(0)
        support = support.unsqueeze(0)
        squeeze_batch = True
    if query.dim() != 3 or support.dim() != 3:
        raise ValueError("knn_search expects 2-D [N, D] or 3-D [B, N, D] coordinate tensors")
    if query.shape[0] != support.shape[0] or query.shape[2] != support.shape[2]:
        raise ValueError("query and support must agree on batch size and coordinate dimension")
    m = int(support.shape[1])
    if k < 1 or k > m:
        raise ValueError(f"k must be in [1, {m}], got {k}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    use_native = (
        not _capturing()
        and hasattr(tp._C, "_knn_search")
        and query.dtype in _NATIVE_FLOATS
        and (not getattr(query, "is_cuda", False) or int(k) <= 32)
    )
    if use_native:
        dists, indices = tp._C._knn_search(query, support, int(k), bool(return_squared))
    else:
        n = int(query.shape[1])
        dist_chunks: list[tp.Tensor] = []
        idx_chunks: list[tp.Tensor] = []
        for start in range(0, n, int(chunk_size)):
            end = min(n, start + int(chunk_size))
            d2 = _pairwise_sq_dist(query[:, start:end, :], support)
            vals, idx = tp.topk(d2, k=int(k), dim=-1, largest=False, sorted=True)
            dist_chunks.append(vals if return_squared else vals.sqrt())
            idx_chunks.append(idx)
        dists = tp.cat(dist_chunks, dim=1).to(query.dtype)
        indices = tp.cat(idx_chunks, dim=1)

    if squeeze_batch:
        return dists.squeeze(0), indices.squeeze(0)
    return dists, indices


def radius_search(
    query: tp.Tensor,
    support: tp.Tensor,
    radius: float,
    max_neighbors: int,
    *,
    chunk_size: int = 1024,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Memory-bounded fixed-radius neighborhood search for mesh/point operators."""
    if radius <= 0.0 or not math.isfinite(radius):
        raise ValueError(f"radius must be finite and positive, got {radius}")
    if max_neighbors < 1:
        raise ValueError(f"max_neighbors must be >= 1, got {max_neighbors}")

    squeeze_batch = False
    if query.dim() == 2 and support.dim() == 2:
        query = query.unsqueeze(0)
        support = support.unsqueeze(0)
        squeeze_batch = True

    m = int(support.shape[1])
    k_eff = min(int(max_neighbors), m)
    dists, indices = knn_search(query, support, k_eff, chunk_size=chunk_size, return_squared=False)
    valid = dists <= float(radius)

    neg_one = tp.full_like(indices, -1)
    inf_fill = tp.full_like(dists, float("inf"))
    indices = tp.where(valid, indices, neg_one)
    dists = tp.where(valid, dists, inf_fill)

    if k_eff < int(max_neighbors):
        pad_k = int(max_neighbors) - k_eff
        b, n, _ = dists.shape
        dists = tp.cat(
            (dists, tp.full((b, n, pad_k), float("inf"), dtype=dists.dtype, device=dists.device)),
            dim=-1,
        )
        indices = tp.cat(
            (indices, tp.full((b, n, pad_k), -1, dtype=indices.dtype, device=indices.device)),
            dim=-1,
        )
        valid = tp.cat(
            (valid, tp.zeros((b, n, pad_k), dtype=tp.bool, device=valid.device)),
            dim=-1,
        )

    if squeeze_batch:
        return dists.squeeze(0), indices.squeeze(0), valid.squeeze(0)
    return dists, indices, valid
