# mypy: allow-untyped-defs
"""Theoretical FLOP counting utilities and dispatch-mode counter.

``FlopCounterMode`` is a context manager built on ``TensorPlayDispatchMode``
that intercepts executed operators (both forward and backward) and accumulates
their shape-based theoretical FLOP counts hierarchically per ``nn.Module`` and
globally under ``"Global"``.

``flop_registry`` maps an operator packet or higher-order operator to its FLOP
formula and can be extended via :func:`register_flop_formula`.
"""

from __future__ import annotations

import logging
import warnings
import weakref
from collections import defaultdict
from collections.abc import Callable, Iterator
from functools import wraps
from math import prod
from types import NoneType
from typing import Any, TypeVar
from typing_extensions import ParamSpec

import tensorplay
from tensorplay import Tensor
from tensorplay._higher_order_ops._hop_base import HigherOrderOperator
from tensorplay.autograd.graph import register_multi_grad_hook
from tensorplay.nn.modules.module import (
    register_module_forward_hook,
    register_module_forward_pre_hook,
)
from tensorplay.utils._dispatch import TensorPlayDispatchMode
from tensorplay.utils._pytree import tree_flatten, tree_map, tree_map_

__all__ = [
    "FlopCounterMode",
    "flop_registry",
    "register_flop_formula",
    "mm_flop",
    "addmm_flop",
    "bmm_flop",
    "baddbmm_flop",
    "matmul_flop",
    "linear_flop",
    "_scaled_mm_flop",
    "grouped_mm_flop",
    "conv_flop_count",
    "conv_flop",
    "conv_backward_flop",
    "sdpa_flop_count",
    "sdpa_backward_flop_count",
    "sdpa_flop",
    "sdpa_backward_flop",
    "_varlen_attn_backward_flop",
    "_varlen_attn_forward_flop",
    "_varlen_attn_out_flop",
]

_T = TypeVar("_T")
_P = ParamSpec("_P")

log = logging.getLogger(__name__)

try:
    from triton.runtime.jit import JITFunction as _JITFunction
except ImportError:
    _JITFunction = NoneType  # type: ignore[assignment,misc]

flop_registry: dict[Any, Any] = {}


def get_shape(item: Any) -> Any:
    if isinstance(item, Tensor):
        return item.shape
    return item


def shape_wrapper(fn: Callable[..., int]) -> Callable[..., int]:
    @wraps(fn)
    def wrapped(*args: Any, out_val: Any = None, **kwargs: Any) -> int:
        args_s, kwargs_s, out_shape = tree_map(get_shape, (args, kwargs, out_val))
        return fn(*args_s, out_shape=out_shape, **kwargs_s)

    return wrapped


def _lookup_tp_op(name: str) -> Any | None:
    try:
        return getattr(tensorplay.ops.tp, name)
    except AttributeError:
        return None


def _lookup_tp_ops(*names: str) -> list[Any]:
    result = []
    for name in names:
        op = _lookup_tp_op(name)
        if op is not None:
            result.append(op)
    return result


def register_flop_formula(
    targets: Any,
    get_raw: bool = False,
) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    """Register a FLOP counting formula for one or more operator targets."""

    def register_fun(flop_formula: Callable[_P, _T]) -> Callable[_P, _T]:
        wrapped: Any = flop_formula if get_raw else shape_wrapper(flop_formula)
        if get_raw:
            wrapped._get_raw = True

        def _register_one(target: Any) -> None:
            if target is None:
                return
            if not isinstance(
                target,
                (tensorplay._ops.OpOverloadPacket, _JITFunction, HigherOrderOperator),
            ):
                raise ValueError(
                    "register_flop_formula(targets): expected each target to be "
                    "OpOverloadPacket, JITFunction, or HigherOrderOperator, "
                    f"got {target!r} of type {type(target)}"
                )
            if target in flop_registry:
                raise RuntimeError(f"duplicate FLOP formula registration for {target}")
            flop_registry[target] = wrapped

        tree_map_(_register_one, targets)
        return wrapped

    return register_fun


# ---------------------------------------------------------------------------
# Matrix multiplication FLOP formulas
# ---------------------------------------------------------------------------
@register_flop_formula(_lookup_tp_ops("mm"))
def mm_flop(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for 2D matrix multiplication ``(m, k) @ (k, n)``."""
    m, k = a_shape
    k2, n = b_shape
    if k != k2:
        raise AssertionError(
            f"mm: inner dimensions must match (k == k2), got {k} and {k2}"
        )
    return int(2 * m * n * k)


@register_flop_formula(_lookup_tp_ops("addmm"))
def addmm_flop(
    self_shape: tuple[int, ...],
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for ``addmm(self, mat1, mat2)``."""
    return mm_flop(a_shape, b_shape)


@register_flop_formula(_lookup_tp_ops("bmm"))
def bmm_flop(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for batched matrix multiplication ``(b, m, k) @ (b, k, n)``."""
    b, m, k = a_shape
    b2, k2, n = b_shape
    if b != b2:
        raise AssertionError(
            f"bmm: batch dimensions must match (b == b2), got {b} and {b2}"
        )
    if k != k2:
        raise AssertionError(
            f"bmm: inner dimensions must match (k == k2), got {k} and {k2}"
        )
    return int(2 * b * m * n * k)


@register_flop_formula(_lookup_tp_ops("baddbmm"))
def baddbmm_flop(
    self_shape: tuple[int, ...],
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for ``baddbmm(self, batch1, batch2)``."""
    return bmm_flop(a_shape, b_shape)


def _broadcast_batch_numel(
    batch_a: tuple[int, ...], batch_b: tuple[int, ...]
) -> int:
    na, nb = len(batch_a), len(batch_b)
    n = max(na, nb)
    total = 1
    for idx in range(1, n + 1):
        da = batch_a[-idx] if idx <= na else 1
        db = batch_b[-idx] if idx <= nb else 1
        if da != db and da != 1 and db != 1:
            raise AssertionError(
                f"matmul: batch dimensions {batch_a} and {batch_b} are not broadcastable"
            )
        total *= max(da, db)
    return total


@register_flop_formula(_lookup_tp_ops("matmul"))
def matmul_flop(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for general N-dimensional ``matmul`` with batch broadcasting."""
    da, db = len(a_shape), len(b_shape)
    if da == 1 and db == 1:
        if a_shape[0] != b_shape[0]:
            raise AssertionError(
                f"matmul: inner dimensions must match, got {a_shape[0]} and {b_shape[0]}"
            )
        return int(2 * a_shape[0])
    if da == 1:
        k = a_shape[0]
        k2, n = b_shape[-2], b_shape[-1]
        if k != k2:
            raise AssertionError(
                f"matmul: inner dimensions must match, got {k} and {k2}"
            )
        batch = prod(b_shape[:-2]) if db > 2 else 1
        return int(2 * batch * k * n)
    if db == 1:
        m, k = a_shape[-2], a_shape[-1]
        k2 = b_shape[0]
        if k != k2:
            raise AssertionError(
                f"matmul: inner dimensions must match, got {k} and {k2}"
            )
        batch = prod(a_shape[:-2]) if da > 2 else 1
        return int(2 * batch * m * k)
    m, k = a_shape[-2], a_shape[-1]
    k2, n = b_shape[-2], b_shape[-1]
    if k != k2:
        raise AssertionError(
            f"matmul: inner dimensions must match, got {k} and {k2}"
        )
    batch = _broadcast_batch_numel(a_shape[:-2], b_shape[:-2])
    return int(2 * batch * m * n * k)


@register_flop_formula(_lookup_tp_ops("linear"))
def linear_flop(
    input_shape: tuple[int, ...],
    weight_shape: tuple[int, ...],
    bias_shape: Any = None,
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for ``linear(input, weight, bias)``."""
    m = prod(input_shape[:-1]) if len(input_shape) > 1 else 1
    k = input_shape[-1]
    if len(weight_shape) == 1:
        n = 1
        k2 = weight_shape[0]
    else:
        n, k2 = weight_shape[0], weight_shape[1]
    if k != k2:
        raise AssertionError(
            f"linear: inner dimensions must match, got {k} and {k2}"
        )
    return int(2 * m * n * k)


@register_flop_formula(_lookup_tp_ops("_scaled_mm"))
def _scaled_mm_flop(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for ``_scaled_mm``."""
    return mm_flop(a_shape, b_shape)


@register_flop_formula(_lookup_tp_ops("grouped_mm", "_grouped_mm", "_scaled_grouped_mm"))
def grouped_mm_flop(
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for grouped matrix multiplication across 2D/3D layouts."""
    da, db = len(a_shape), len(b_shape)
    if da == 3 and db == 3:
        return bmm_flop(a_shape, b_shape)
    if da == 2 and db == 3:
        m, k = a_shape
        _g, k2, n = b_shape
        if k != k2:
            raise AssertionError(
                f"grouped_mm: inner dimensions must match, got {k} and {k2}"
            )
        return int(2 * m * n * k)
    if da == 3 and db == 2:
        g, m, k = a_shape
        k2, n = b_shape
        if k != k2:
            raise AssertionError(
                f"grouped_mm: inner dimensions must match, got {k} and {k2}"
            )
        if out_shape is not None and len(out_shape) == 3:
            return int(2 * g * m * n * k)
        return int(2 * m * n * k)
    if da == 2 and db == 2:
        return mm_flop(a_shape, b_shape)
    raise AssertionError(
        f"grouped_mm: unsupported operand ranks {da} and {db}"
    )


# ---------------------------------------------------------------------------
# Convolution FLOP formulas (forward & backward)
# ---------------------------------------------------------------------------
def conv_flop_count(
    x_shape: tuple[int, ...] | list[int],
    w_shape: tuple[int, ...] | list[int],
    out_shape: tuple[int, ...] | list[int],
    transposed: bool = False,
) -> int:
    """Count FLOPs for an N-dimensional convolution or transposed convolution.

    ``w_shape`` is ``[C_out, C_in // groups, *kernel]`` for regular convolutions
    and ``[C_in, C_out // groups, *kernel]`` for transposed convolutions, so
    ``w_shape[0] * w_shape[1]`` automatically accounts for grouped convolutions.
    """
    batch_size = x_shape[0]
    spatial_shape = (x_shape if transposed else out_shape)[2:]
    c0, c1, *filter_size = w_shape
    return int(2 * batch_size * c0 * c1 * prod(spatial_shape) * prod(filter_size))


@register_flop_formula(_lookup_tp_ops("conv1d", "conv2d", "conv3d"))
def _conv_nd_flop(
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for ``conv1d`` / ``conv2d`` / ``conv3d``."""
    return conv_flop_count(x_shape, w_shape, out_shape, transposed=False)


@register_flop_formula(
    _lookup_tp_ops("conv_transpose1d", "conv_transpose2d", "conv_transpose3d")
)
def _conv_transpose_nd_flop(
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for ``conv_transpose1d`` / ``2d`` / ``3d``."""
    return conv_flop_count(x_shape, w_shape, out_shape, transposed=True)


@register_flop_formula(
    _lookup_tp_ops(
        "conv1d_grad_input",
        "conv2d_grad_input",
        "conv3d_grad_input",
        "conv1d_grad_weight",
        "conv2d_grad_weight",
        "conv3d_grad_weight",
    )
)
def _conv_nd_grad_flop(
    grad_out_shape: tuple[int, ...],
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for conv backward input/weight gradient kernels."""
    return conv_flop_count(grad_out_shape, w_shape, x_shape, transposed=True)


@register_flop_formula(
    _lookup_tp_ops(
        "conv_transpose1d_grad_input",
        "conv_transpose2d_grad_input",
        "conv_transpose3d_grad_input",
        "conv_transpose1d_grad_weight",
        "conv_transpose2d_grad_weight",
        "conv_transpose3d_grad_weight",
    )
)
def _conv_transpose_nd_grad_flop(
    grad_out_shape: tuple[int, ...],
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for transposed-conv backward input/weight gradient kernels."""
    return conv_flop_count(x_shape, w_shape, grad_out_shape, transposed=True)


@register_flop_formula(
    _lookup_tp_ops(
        "convolution",
        "_convolution",
        "cudnn_convolution",
        "_slow_conv2d_forward",
        "convolution_overrideable",
    )
)
def conv_flop(
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    _bias: Any,
    _stride: Any,
    _padding: Any,
    _dilation: Any,
    transposed: bool,
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for generic ``convolution`` dispatch."""
    return conv_flop_count(x_shape, w_shape, out_shape, transposed=bool(transposed))


@register_flop_formula(_lookup_tp_ops("convolution_backward"))
def conv_backward_flop(
    grad_out_shape: tuple[int, ...],
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    _bias: Any,
    _stride: Any,
    _padding: Any,
    _dilation: Any,
    transposed: bool,
    _output_padding: Any,
    groups: int,
    output_mask: tuple[bool, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for ``convolution_backward``."""
    flop_count = 0
    if output_mask[0]:
        grad_input_shape = get_shape(out_shape[0])
        flop_count += conv_flop_count(
            grad_out_shape, w_shape, grad_input_shape, transposed=not transposed
        )
    if output_mask[1]:
        # Weight gradient has the exact same MAC count as the forward convolution.
        if transposed:
            flop_count += conv_flop_count(
                x_shape, w_shape, grad_out_shape, transposed=True
            )
        else:
            flop_count += conv_flop_count(
                x_shape, w_shape, grad_out_shape, transposed=False
            )
    return flop_count


# ---------------------------------------------------------------------------
# Scaled Dot-Product Attention FLOP formulas (forward & backward)
# ---------------------------------------------------------------------------
def _normalize_4d_attn_shape(shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    if len(shape) == 4:
        return int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3])
    if len(shape) == 3:
        return 1, int(shape[0]), int(shape[1]), int(shape[2])
    if len(shape) > 4:
        return int(prod(shape[:-3])), int(shape[-3]), int(shape[-2]), int(shape[-1])
    raise AssertionError(
        f"sdpa_flop_count: expected >= 3D attention tensor, got shape {shape}"
    )


def sdpa_flop_count(
    query_shape: tuple[int, ...],
    key_shape: tuple[int, ...],
    value_shape: tuple[int, ...],
) -> int:
    """Count FLOPs for scaled dot-product attention (including GQA)."""
    b, h_q, s_q, d_q = _normalize_4d_attn_shape(query_shape)
    _b2, h_kv, s_k, _d2 = _normalize_4d_attn_shape(key_shape)
    _b3, _h3, _s3, d_v = _normalize_4d_attn_shape(value_shape)
    if not (b == _b2 == _b3 and h_kv == _h3 and d_q == _d2 and s_k == _s3):
        raise AssertionError(
            "sdpa_flop_count: query/key/value shapes are incompatible: "
            f"q={query_shape}, k={key_shape}, v={value_shape}"
        )
    if h_q < h_kv or h_q % h_kv != 0:
        raise AssertionError(
            f"sdpa_flop_count: query heads ({h_q}) must be a multiple of "
            f"key/value heads ({h_kv})"
        )
    total_flops = 0
    # scores = q @ k^T : [b*h_q, s_q, d_q] @ [b*h_q, d_q, s_k]
    total_flops += bmm_flop((b * h_q, s_q, d_q), (b * h_q, d_q, s_k))
    # out = probs @ v  : [b*h_q, s_q, s_k] @ [b*h_q, s_k, d_v]
    total_flops += bmm_flop((b * h_q, s_q, s_k), (b * h_q, s_k, d_v))
    return total_flops


def sdpa_backward_flop_count(
    grad_out_shape: tuple[int, ...],
    query_shape: tuple[int, ...],
    key_shape: tuple[int, ...],
    value_shape: tuple[int, ...],
) -> int:
    """Count FLOPs for scaled dot-product attention backward (including GQA)."""
    b, h_q, s_q, d_q = _normalize_4d_attn_shape(query_shape)
    _b2, h_kv, s_k, _d2 = _normalize_4d_attn_shape(key_shape)
    _b3, _h3, _s3, d_v = _normalize_4d_attn_shape(value_shape)
    _b4, _h4, _s4, _d4 = _normalize_4d_attn_shape(grad_out_shape)
    if not (b == _b2 == _b3 == _b4 and h_kv == _h3 and h_q == _h4):
        raise AssertionError(
            "sdpa_backward_flop_count: batch/heads mismatch among tensors"
        )
    if h_q < h_kv or h_q % h_kv != 0:
        raise AssertionError(
            f"sdpa_backward_flop_count: query heads ({h_q}) must be a multiple of "
            f"key/value heads ({h_kv})"
        )
    if not (d_q == _d2 and d_v == _d4 and s_k == _s3 and s_q == _s4):
        raise AssertionError(
            "sdpa_backward_flop_count: grad_out/value/key/query shapes are incompatible"
        )
    total_flops = 0
    # 1. Recompute attention scores: q @ k^T
    total_flops += bmm_flop((b * h_q, s_q, d_q), (b * h_q, d_q, s_k))
    # 2. Backward through probs @ v: grad_out @ v^T and probs^T @ grad_out
    total_flops += bmm_flop((b * h_q, s_q, d_v), (b * h_q, d_v, s_k))
    total_flops += bmm_flop((b * h_q, s_k, s_q), (b * h_q, s_q, d_v))
    # 3. Backward through q @ k^T: grad_scores @ k and q^T @ grad_scores
    total_flops += bmm_flop((b * h_q, s_q, s_k), (b * h_q, s_k, d_q))
    total_flops += bmm_flop((b * h_q, d_q, s_q), (b * h_q, s_q, s_k))
    return total_flops


@register_flop_formula(
    _lookup_tp_ops(
        "scaled_dot_product_attention",
        "_scaled_dot_product_attention_with_lse",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_cudnn_attention",
    )
)
def sdpa_flop(
    query_shape: tuple[int, ...],
    key_shape: tuple[int, ...],
    value_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for scaled dot-product attention forward kernels."""
    return sdpa_flop_count(query_shape, key_shape, value_shape)


@register_flop_formula(
    _lookup_tp_ops(
        "scaled_dot_product_attention_backward",
        "_scaled_dot_product_attention_backward_with_lse",
        "_scaled_dot_product_efficient_attention_backward",
        "_scaled_dot_product_flash_attention_backward",
        "_scaled_dot_product_cudnn_attention_backward",
    )
)
def sdpa_backward_flop(
    grad_out_shape: tuple[int, ...],
    query_shape: tuple[int, ...],
    key_shape: tuple[int, ...],
    value_shape: tuple[int, ...],
    *args: Any,
    out_shape: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for scaled dot-product attention backward kernels."""
    return sdpa_backward_flop_count(
        grad_out_shape, query_shape, key_shape, value_shape
    )


def _offsets_to_lengths(offsets: Tensor, max_len: int) -> list[int]:
    """Convert cumulative sequence offsets into per-sequence lengths."""
    from tensorplay.graph.experimental.symbolic_shapes import (
        has_symbolic_sizes_strides,
    )

    if offsets.device.type != "meta" and not has_symbolic_sizes_strides(offsets):
        return offsets.diff().tolist()
    return [max_len] * (offsets.size(0) - 1)


def _unpack_flash_attention_nested_shapes(
    *,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    grad_out: Tensor | None = None,
    cum_seq_q: Tensor | None,
    cum_seq_k: Tensor | None,
    max_q: int,
    max_k: int,
) -> Iterator[
    tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...] | None]
]:
    """Unpack packed ragged attention inputs into per-sequence 4D shapes."""
    if cum_seq_q is not None:
        if len(key.shape) != 3:
            raise AssertionError(
                "sdpa_flop_count: expected key.shape to be 3-dimensional"
            )
        if len(value.shape) != 3:
            raise AssertionError(
                "sdpa_flop_count: expected value.shape to be 3-dimensional"
            )
        if grad_out is not None and grad_out.shape != query.shape:
            raise AssertionError(
                "sdpa_flop_count: grad_out.shape must match query.shape when provided"
            )
        _, h_q, d_q = query.shape
        _, h_k, d_k = key.shape
        _, h_v, d_v = value.shape
        if cum_seq_k is None:
            raise AssertionError("sdpa_flop_count: cum_seq_k must not be None")
        if cum_seq_q.shape != cum_seq_k.shape:
            raise AssertionError(
                "sdpa_flop_count: cum_seq_q and cum_seq_k must have the same shape"
            )
        seq_q_lengths = _offsets_to_lengths(cum_seq_q, max_q)
        seq_k_lengths = _offsets_to_lengths(cum_seq_k, max_k)
        for seq_q_len, seq_k_len in zip(seq_q_lengths, seq_k_lengths, strict=True):
            new_query_shape = (1, h_q, seq_q_len, d_q)
            new_key_shape = (1, h_k, seq_k_len, d_k)
            new_value_shape = (1, h_v, seq_k_len, d_v)
            new_grad_out_shape = new_query_shape if grad_out is not None else None
            yield new_query_shape, new_key_shape, new_value_shape, new_grad_out_shape
        return

    yield (
        query.shape,
        key.shape,
        value.shape,
        grad_out.shape if grad_out is not None else None,
    )


def _unpack_efficient_attention_nested_shapes(
    *,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    grad_out: Tensor | None = None,
    cu_seqlens_q: Tensor | None,
    cu_seqlens_k: Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> Iterator[
    tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...] | None]
]:
    if cu_seqlens_q is not None:
        if len(key.shape) != 4 or len(value.shape) != 4:
            raise AssertionError(
                "_unpack_efficient_attention_nested_shapes: expected 4D key/value"
            )
        _, _, h_q, d_q = query.shape
        _, _, h_k, d_k = key.shape
        _, _, h_v, d_v = value.shape
        if cu_seqlens_k is None or cu_seqlens_q.shape != cu_seqlens_k.shape:
            raise AssertionError(
                "_unpack_efficient_attention_nested_shapes: mismatched cu_seqlens"
            )
        seqlens_q = _offsets_to_lengths(cu_seqlens_q, max_seqlen_q)
        seqlens_k = _offsets_to_lengths(cu_seqlens_k, max_seqlen_k)
        for len_q, len_k in zip(seqlens_q, seqlens_k, strict=True):
            new_q = (1, h_q, len_q, d_q)
            new_k = (1, h_k, len_k, d_k)
            new_v = (1, h_v, len_k, d_v)
            yield new_q, new_k, new_v, (new_q if grad_out is not None else None)
        return

    yield (
        query.shape,
        key.shape,
        value.shape,
        grad_out.shape if grad_out is not None else None,
    )


@register_flop_formula(_lookup_tp_ops("_flash_attention_forward"), get_raw=True)
def _flash_attention_forward_flop(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cum_seq_q: Tensor | None,
    cum_seq_k: Tensor | None,
    max_q: int,
    max_k: int,
    *args: Any,
    out_val: Any = None,
    **kwargs: Any,
) -> int:
    if cum_seq_q is None and query.ndim == 4:
        query = query.transpose(-2, -3)
        key = key.transpose(-2, -3)
        value = value.transpose(-2, -3)
    sizes = _unpack_flash_attention_nested_shapes(
        query=query,
        key=key,
        value=value,
        cum_seq_q=cum_seq_q,
        cum_seq_k=cum_seq_k,
        max_q=max_q,
        max_k=max_k,
    )
    return sum(
        sdpa_flop_count(q_s, k_s, v_s) for q_s, k_s, v_s, _ in sizes
    )


@register_flop_formula(_lookup_tp_ops("_efficient_attention_forward"), get_raw=True)
def _efficient_attention_forward_flop(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    bias: Any,
    cu_seqlens_q: Tensor | None,
    cu_seqlens_k: Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *args: Any,
    out_val: Any = None,
    **kwargs: Any,
) -> int:
    sizes = _unpack_efficient_attention_nested_shapes(
        query=query,
        key=key,
        value=value,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )
    return sum(
        sdpa_flop_count(q_s, k_s, v_s) for q_s, k_s, v_s, _ in sizes
    )


@register_flop_formula(_lookup_tp_ops("_flash_attention_backward"), get_raw=True)
def _flash_attention_backward_flop(
    grad_out: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    out: Tensor,
    logsumexp: Tensor,
    cum_seq_q: Tensor | None,
    cum_seq_k: Tensor | None,
    max_q: int,
    max_k: int,
    *args: Any,
    out_val: Any = None,
    **kwargs: Any,
) -> int:
    if cum_seq_q is None and query.ndim == 4:
        grad_out = grad_out.transpose(-2, -3)
        query = query.transpose(-2, -3)
        key = key.transpose(-2, -3)
        value = value.transpose(-2, -3)
    shapes = _unpack_flash_attention_nested_shapes(
        query=query,
        key=key,
        value=value,
        grad_out=grad_out,
        cum_seq_q=cum_seq_q,
        cum_seq_k=cum_seq_k,
        max_q=max_q,
        max_k=max_k,
    )
    return sum(
        sdpa_backward_flop_count(go_s, q_s, k_s, v_s)
        for q_s, k_s, v_s, go_s in shapes
        if go_s is not None
    )


@register_flop_formula(_lookup_tp_ops("_efficient_attention_backward"), get_raw=True)
def _efficient_attention_backward_flop(
    grad_out: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    bias: Any,
    out: Tensor,
    cu_seqlens_q: Tensor | None,
    cu_seqlens_k: Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *args: Any,
    out_val: Any = None,
    **kwargs: Any,
) -> int:
    shapes = _unpack_efficient_attention_nested_shapes(
        query=query,
        key=key,
        value=value,
        grad_out=grad_out,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )
    return sum(
        sdpa_backward_flop_count(go_s, q_s, k_s, v_s)
        for q_s, k_s, v_s, go_s in shapes
        if go_s is not None
    )


def _register_omni_attention_flops() -> None:
    try:
        from tensorplay._higher_order_ops.omni_attention import (
            omni_attention,
            omni_attention_backward,
        )
    except Exception:
        return

    def _get_sparsity_hint(kwargs: dict[str, Any]) -> float:
        node_meta = kwargs.get("_node_meta")
        if not isinstance(node_meta, dict):
            return 0.0
        custom = node_meta.get("custom")
        if not isinstance(custom, dict):
            return 0.0
        return max(0.0, min(1.0, float(custom.get("sparsity_hint", 0.0))))

    @register_flop_formula(omni_attention, get_raw=True)
    def _omni_attention_forward_flop(
        query: Tensor, key: Tensor, value: Tensor, *args: Any, out_val: Any = None, **kwargs: Any
    ) -> int:
        flops = sdpa_flop_count(query.shape, key.shape, value.shape)
        sparsity = _get_sparsity_hint(kwargs)
        return int(flops * (1.0 - sparsity)) if sparsity > 0.0 else flops

    @register_flop_formula(omni_attention_backward, get_raw=True)
    def _omni_attention_backward_flop(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        out: Tensor,
        logsumexp: Tensor,
        grad_out: Tensor | None,
        *args: Any,
        out_val: Any = None,
        **kwargs: Any,
    ) -> int:
        grad_out_shape = grad_out.shape if grad_out is not None else out.shape
        flops = sdpa_backward_flop_count(
            grad_out_shape, query.shape, key.shape, value.shape
        )
        sparsity = _get_sparsity_hint(kwargs)
        return int(flops * (1.0 - sparsity)) if sparsity > 0.0 else flops


_register_omni_attention_flops()


def _varlen_attn_forward_flop(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cu_seq_q: Tensor | None,
    cu_seq_k: Tensor | None,
    max_q: int,
    max_k: int,
    *args: Any,
    out_val: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for varlen_attn forward."""
    sizes = _unpack_flash_attention_nested_shapes(
        query=query,
        key=key,
        value=value,
        cum_seq_q=cu_seq_q,
        cum_seq_k=cu_seq_k if cu_seq_k is not None else cu_seq_q,
        max_q=max_q,
        max_k=max_k,
    )
    return sum(
        sdpa_flop_count(query_shape, key_shape, value_shape)
        for query_shape, key_shape, value_shape, _ in sizes
    )


def _varlen_attn_out_flop(
    out: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cu_seq_q: Tensor | None,
    cu_seq_k: Tensor | None,
    max_q: int,
    max_k: int,
    *args: Any,
    out_val: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for varlen_attn_out forward."""
    return _varlen_attn_forward_flop(
        query,
        key,
        value,
        cu_seq_q,
        cu_seq_k,
        max_q,
        max_k,
    )


def _varlen_attn_backward_flop(
    grad_out: Tensor,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    out: Tensor,
    lse: Tensor,
    cu_seq_q: Tensor | None,
    cu_seq_k: Tensor | None,
    max_q: int,
    max_k: int,
    *args: Any,
    out_val: Any = None,
    **kwargs: Any,
) -> int:
    """Count FLOPs for varlen_attn backward."""
    sizes = _unpack_flash_attention_nested_shapes(
        query=query,
        key=key,
        value=value,
        grad_out=grad_out,
        cum_seq_q=cu_seq_q,
        cum_seq_k=cu_seq_k,
        max_q=max_q,
        max_k=max_k,
    )
    return sum(
        sdpa_backward_flop_count(grad_out_shape, query_shape, key_shape, value_shape)
        for query_shape, key_shape, value_shape, grad_out_shape in sizes
        if grad_out_shape is not None
    )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
_SUFFIXES = ["", "K", "M", "B", "T"]


def _get_suffix_str(number: int) -> str:
    index = max(0, min(len(_SUFFIXES) - 1, (len(str(int(number))) - 2) // 3))
    return _SUFFIXES[index]


def _convert_num_with_suffix(number: int, suffix: str) -> str:
    index = _SUFFIXES.index(suffix)
    value = f"{number / (1000 ** index):.3f}"
    return value + _SUFFIXES[index]


def _convert_to_percent_str(num: int, denom: int) -> str:
    if denom == 0:
        return "0%"
    return f"{num / denom:.2%}"


def _format_table_fallback(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))
    ]
    sep = "  "
    lines = [
        sep.join(
            headers[i].ljust(widths[i]) if i == 0 else headers[i].rjust(widths[i])
            for i in range(len(headers))
        ),
        sep.join("-" * w for w in widths),
    ]
    for row in rows:
        lines.append(
            sep.join(
                row[i].ljust(widths[i]) if i == 0 else row[i].rjust(widths[i])
                for i in range(len(headers))
            )
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module hierarchy tracker (forward + backward)
# ---------------------------------------------------------------------------
class _ModuleTracker:
    """Track active ``nn.Module`` FQNs across both forward and backward passes."""

    def __init__(self) -> None:
        self.parents: set[str] = {"Global"}
        self._known_modules: weakref.WeakKeyDictionary[Any, str] = (
            weakref.WeakKeyDictionary()
        )
        self._seen_modules: weakref.WeakSet[Any] = weakref.WeakSet()
        self._has_callback = False
        self._hooks: list[Any] = []
        self._fw_pre_handle: Any = None
        self._fw_post_handle: Any = None

    def _maybe_set_engine_callback(self) -> None:
        if self._has_callback:
            return

        def callback() -> None:
            self.parents = {"Global"}
            self._has_callback = False

        tensorplay.autograd.Variable._execution_engine.queue_callback(callback)
        self._has_callback = True

    def _get_mod_name(self, mod: Any) -> str:
        if mod not in self._known_modules:
            self._known_modules[mod] = type(mod).__name__
        mod_name = self._known_modules[mod]
        if mod not in self._seen_modules:
            for child_name, submod in mod.named_children():
                self._known_modules[submod] = f"{mod_name}.{child_name}"
                self._get_mod_name(submod)
            self._seen_modules.add(mod)
        return mod_name

    def _get_append_fn(self, name: str, is_bw: bool) -> Callable[..., None]:
        def fn(*args: Any) -> None:
            if is_bw:
                self._maybe_set_engine_callback()
            self.parents.add(name)

        return fn

    def _get_pop_fn(self, name: str, is_bw: bool) -> Callable[..., None]:
        def fn(*args: Any) -> None:
            self.parents.discard(name)

        return fn

    def _fw_pre_hook(self, mod: Any, inputs: Any) -> None:
        name = self._get_mod_name(mod)
        self._get_append_fn(name, False)()
        flat_inputs, _ = tree_flatten(inputs)
        tensors = [t for t in flat_inputs if isinstance(t, Tensor) and t.requires_grad]
        if tensors:
            self._hooks.append(
                register_multi_grad_hook(tensors, self._get_pop_fn(name, True))
            )

    def _fw_post_hook(self, mod: Any, inputs: Any, output: Any) -> None:
        name = self._get_mod_name(mod)
        self._get_pop_fn(name, False)()
        flat_outputs, _ = tree_flatten(output)
        tensors = [
            t for t in flat_outputs if isinstance(t, Tensor) and t.requires_grad
        ]
        if tensors:
            self._hooks.append(
                register_multi_grad_hook(tensors, self._get_append_fn(name, True))
            )

    def __enter__(self) -> _ModuleTracker:
        self.parents = {"Global"}
        self._has_callback = False
        self._fw_pre_handle = register_module_forward_pre_hook(self._fw_pre_hook)
        self._fw_post_handle = register_module_forward_hook(self._fw_post_hook)
        return self

    def __exit__(self, *args: Any) -> None:
        if self._fw_pre_handle is not None:
            self._fw_pre_handle.remove()
            self._fw_pre_handle = None
        if self._fw_post_handle is not None:
            self._fw_post_handle.remove()
            self._fw_post_handle = None
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self.parents = {"Global"}
        self._has_callback = False


# ---------------------------------------------------------------------------
# FlopCounterMode
# ---------------------------------------------------------------------------
_METADATA_SKIP_PACKETS = frozenset(
    _lookup_tp_ops(
        "sym_is_contiguous",
        "is_contiguous",
        "is_non_overlapping_and_dense",
        "size",
        "sym_size",
        "stride",
        "sym_stride",
        "storage_offset",
        "sym_storage_offset",
        "numel",
        "sym_numel",
        "dim",
    )
)


class FlopCounterMode:
    """Count theoretical FLOPs for operators executed inside a context block.

    Intercepts dispatched operators via ``TensorPlayDispatchMode`` and applies
    registered shape-based FLOP formulas, attributing totals globally under
    ``"Global"`` and hierarchically per active ``nn.Module`` across both
    forward and backward passes.

    Args:
        mods: Deprecated optional module argument kept for API compatibility.
        depth: Maximum module hierarchy depth displayed by :meth:`get_table`.
        display: When ``True`` (default), prints the formatted FLOP breakdown
            table upon exiting the context.
        custom_mapping: Optional dictionary mapping additional operator packets
            to custom FLOP formulas.
    """

    def __init__(
        self,
        mods: Any = None,
        depth: int = 2,
        display: bool = True,
        custom_mapping: dict[Any, Any] | None = None,
    ) -> None:
        self.flop_counts: dict[str, dict[Any, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.depth = depth
        self.display = display
        self.mode: _FlopCounterDispatchMode | None = None
        if custom_mapping is None:
            custom_mapping = {}
        if mods is not None:
            warnings.warn(
                "mods argument is no longer needed; module hierarchy is tracked automatically",
                stacklevel=2,
            )
        self.flop_registry: dict[Any, Any] = {
            **flop_registry,
            **{
                k: (v if getattr(v, "_get_raw", False) else shape_wrapper(v))
                for k, v in custom_mapping.items()
            },
        }
        self.mod_tracker = _ModuleTracker()

    def get_total_flops(self) -> int:
        """Return total FLOPs counted across the entire context."""
        return sum(self.flop_counts["Global"].values())

    def get_flop_counts(self) -> dict[str, dict[Any, int]]:
        """Return nested dict ``{module_name: {op_packet: flops}}``."""
        return {k: dict(v) for k, v in self.flop_counts.items()}

    def get_table(self, depth: int | None = None) -> str:
        """Render a formatted hierarchical FLOP summary table."""
        if depth is None:
            depth = self.depth
        if depth is None:
            depth = 999999

        header = ["Module", "FLOP", "% Total"]
        values: list[list[str]] = []
        global_flops = self.get_total_flops()
        global_suffix = _get_suffix_str(global_flops)
        is_global_subsumed = False

        def process_mod(mod_name: str, indent_depth: int) -> list[list[str]]:
            nonlocal is_global_subsumed
            total_flops = sum(self.flop_counts[mod_name].values())
            is_global_subsumed |= total_flops >= global_flops

            padding = " " * indent_depth
            rows = [
                [
                    padding + mod_name,
                    _convert_num_with_suffix(total_flops, global_suffix),
                    _convert_to_percent_str(total_flops, global_flops),
                ]
            ]
            for op_key, op_flops in self.flop_counts[mod_name].items():
                rows.append(
                    [
                        padding + " - " + str(op_key),
                        _convert_num_with_suffix(op_flops, global_suffix),
                        _convert_to_percent_str(op_flops, global_flops),
                    ]
                )
            return rows

        for mod in sorted(self.flop_counts.keys()):
            if mod == "Global":
                continue
            mod_depth = mod.count(".") + 1
            if mod_depth > depth:
                continue
            values.extend(process_mod(mod, mod_depth - 1))

        if "Global" in self.flop_counts and not is_global_subsumed:
            for row in values:
                row[0] = " " + row[0]
            values = process_mod("Global", 0) + values

        if not values:
            values = [["Global", "0", "0%"]]

        try:
            import tabulate

            tabulate.PRESERVE_WHITESPACE = True
            return tabulate.tabulate(
                values, headers=header, colalign=("left", "right", "right")
            )
        except ImportError:
            return _format_table_fallback(header, values)

    def __enter__(self) -> FlopCounterMode:
        self.flop_counts.clear()
        self.mod_tracker.__enter__()
        self.mode = _FlopCounterDispatchMode(self)
        self.mode.__enter__()
        return self

    def __exit__(self, *args: Any) -> Any:
        if self.mode is None:
            raise AssertionError(
                "Internal error: FlopCounterMode.__exit__ called when mode is None"
            )
        res = self.mode.__exit__(*args)
        self.mode = None
        self.mod_tracker.__exit__(*args)
        if self.display:
            print(self.get_table(self.depth))
        return res

    def _count_flops(
        self, func_packet: Any, out: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        formula = self.flop_registry.get(func_packet)
        if formula is not None:
            flop_count = int(formula(*args, **kwargs, out_val=out))
            if flop_count:
                for parent in set(self.mod_tracker.parents):
                    self.flop_counts[parent][func_packet] += flop_count
        return out


class _FlopCounterDispatchMode(TensorPlayDispatchMode):
    def __init__(self, counter: FlopCounterMode) -> None:
        super().__init__()
        self.counter = counter

    def __tensorplay_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs if kwargs is not None else {}
        packet = getattr(func, "overloadpacket", getattr(func, "_overloadpacket", func))
        if packet in _METADATA_SKIP_PACKETS:
            return func(*args, **kwargs)
        out = func(*args, **kwargs)
        return self.counter._count_flops(packet, out, args, kwargs)
