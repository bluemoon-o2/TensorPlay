"""Operators and dispatch hooks for jagged-layout NestedTensors.

Provides:
* Differentiable ``autograd.Function`` wrappers around
  ``_jagged_to_padded_dense_forward`` and ``_padded_dense_to_jagged_forward``.
* Zero-padding unary and binary pointwise ops, ``linear``, ``matmul``,
  ``layer_norm`` / ``native_layer_norm``, ``rms_norm`` / ``_fused_rms_norm``,
  ``softmax`` / ``_softmax`` / ``log_softmax`` (non-ragged and ragged dims),
  zero-copy ``transpose``, ``unbind``, ``to_padded_tensor``, ``reshape`` /
  ``view``, and reductions (``sum``, ``mean``).
* Unified dispatch handlers invoked by ``NestedTensor.__tensorplay_function__``
  and ``NestedTensor.__tensorplay_dispatch__``.
"""

from __future__ import annotations

import operator
from typing import Any, Callable, Optional, Sequence, Tuple

import tensorplay as tp
import tensorplay.nn.functional as F

from .nested_tensor import (
    NestedTensor,
    _canonicalize_dim,
    extract_jagged_kwargs,
)


# ----------------------------------------------------------------------
# Differentiable jagged <-> padded dense autograd wrappers
# ----------------------------------------------------------------------


def _raw_jagged_to_padded_dense(
    values: tp.Tensor,
    offsets: tp.Tensor,
    max_length: int,
    padding_value: float,
) -> tp.Tensor:
    try:
        return tp._C._jagged_to_padded_dense_forward(
            values, [offsets], [int(max_length)], float(padding_value)
        )
    except NotImplementedError:
        # Pure-tensor fallback for devices lacking a compiled jagged kernel.
        batch = int(offsets.size(0) - 1)
        padded_shape = (batch, int(max_length), *tuple(values.shape)[1:])
        out = tp.full(
            padded_shape,
            float(padding_value),
            dtype=values.dtype,
            device=values.device,
        )
        offs = offsets.cpu().tolist()
        for i in range(batch):
            start, end = int(offs[i]), int(offs[i + 1])
            length = min(end - start, int(max_length))
            if length > 0:
                out[i, :length].copy_(values[start : start + length])
        return out


def _raw_padded_dense_to_jagged(
    padded: tp.Tensor,
    offsets: tp.Tensor,
    total_L: Optional[int],
) -> tp.Tensor:
    try:
        return tp._C._padded_dense_to_jagged_forward(
            padded, [offsets], None if total_L is None else int(total_L)
        )
    except NotImplementedError:
        offs = offsets.cpu().tolist()
        batch = len(offs) - 1
        final_len = int(offs[batch]) if total_L is None else int(total_L)
        out_shape = (final_len, *tuple(padded.shape)[2:])
        out = tp.zeros(out_shape, dtype=padded.dtype, device=padded.device)
        max_len = int(padded.size(1))
        for i in range(batch):
            start, end = int(offs[i]), int(offs[i + 1])
            length = min(end - start, max_len)
            if length > 0:
                out[start : start + length].copy_(padded[i, :length])
        return out


class _JaggedToPaddedDenseFn(tp.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        values: tp.Tensor,
        offsets: tp.Tensor,
        max_length: int,
        padding_value: float,
    ) -> tp.Tensor:
        ctx.save_for_backward(offsets)
        ctx.total_L = int(values.size(0))
        return _raw_jagged_to_padded_dense(values, offsets, max_length, padding_value)

    @staticmethod
    def backward(ctx, grad_padded: tp.Tensor):
        (offsets,) = ctx.saved_tensors
        grad_values = _raw_padded_dense_to_jagged(
            grad_padded.contiguous(), offsets, ctx.total_L
        )
        return grad_values, None, None, None


class _PaddedDenseToJaggedFn(tp.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        padded: tp.Tensor,
        offsets: tp.Tensor,
        total_L: Optional[int],
    ) -> tp.Tensor:
        ctx.save_for_backward(offsets)
        ctx.max_length = int(padded.size(1))
        return _raw_padded_dense_to_jagged(padded, offsets, total_L)

    @staticmethod
    def backward(ctx, grad_values: tp.Tensor):
        (offsets,) = ctx.saved_tensors
        grad_padded = _raw_jagged_to_padded_dense(
            grad_values.contiguous(), offsets, ctx.max_length, 0.0
        )
        return grad_padded, None, None


def jagged_to_padded_dense(
    values: tp.Tensor,
    offsets: tp.Tensor,
    max_length: int,
    padding_value: float = 0.0,
) -> tp.Tensor:
    """Differentiable conversion from packed ``[total_L, ...]`` to ``[B, max_L, ...]``."""
    return _JaggedToPaddedDenseFn.apply(
        values, offsets, int(max_length), float(padding_value)
    )


def padded_dense_to_jagged(
    padded: tp.Tensor,
    offsets: tp.Tensor,
    total_L: Optional[int] = None,
) -> tp.Tensor:
    """Differentiable conversion from ``[B, max_L, ...]`` to packed ``[total_L, ...]``."""
    return _PaddedDenseToJaggedFn.apply(
        padded, offsets, None if total_L is None else int(total_L)
    )


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------


def _same_jagged_structure(a: NestedTensor, b: NestedTensor) -> bool:
    if a._ragged_idx != b._ragged_idx or a._B != b._B or a.dim() != b.dim():
        return False
    if a._offsets is not b._offsets:
        if a._offsets.shape != b._offsets.shape or a._offsets.device != b._offsets.device:
            return False
        if not bool(tp.equal(a._offsets, b._offsets)):
            return False
    if (a._lengths is None) != (b._lengths is None):
        return False
    if a._lengths is not None and a._lengths is not b._lengths:
        if not bool(tp.equal(a._lengths, b._lengths)):
            return False
    return True


def _squeeze_leading_ones(t: tp.Tensor) -> tp.Tensor:
    while t.dim() > 0 and t.size(0) == 1:
        t = t.squeeze(0)
    return t


def _op_name(func: Any) -> str:
    name = getattr(func, "__name__", None)
    if isinstance(name, str):
        return name
    name = getattr(func, "name", None)
    if callable(name):
        name = name()
    if isinstance(name, str):
        return name.split(".")[0]
    return str(func)


def _extract_unary_arg(args: Tuple[Any, ...], kwargs: dict[str, Any]):
    if args:
        return args[0], args[1:], kwargs
    kw = dict(kwargs)
    if "self" in kw:
        return kw.pop("self"), (), kw
    if "input" in kw:
        return kw.pop("input"), (), kw
    raise TypeError("missing required tensor argument")


def _extract_binary_args(args: Tuple[Any, ...], kwargs: dict[str, Any]):
    if len(args) >= 2:
        return args[0], args[1], args[2:], kwargs
    kw = dict(kwargs)
    if len(args) == 1:
        lhs = args[0]
        if "other" in kw:
            rhs = kw.pop("other")
        elif "exponent" in kw:
            rhs = kw.pop("exponent")
        elif "mat2" in kw:
            rhs = kw.pop("mat2")
        else:
            raise TypeError("missing second binary operand")
        return lhs, rhs, (), kw
    lhs = kw.pop("self") if "self" in kw else kw.pop("input")
    if "other" in kw:
        rhs = kw.pop("other")
    elif "exponent" in kw:
        rhs = kw.pop("exponent")
    elif "mat2" in kw:
        rhs = kw.pop("mat2")
    else:
        raise TypeError("missing second binary operand")
    return lhs, rhs, (), kw


# ----------------------------------------------------------------------
# Structural ops: unbind, to_padded_tensor, transpose, view/reshape
# ----------------------------------------------------------------------


def jagged_unbind(nt: NestedTensor, dim: int = 0) -> Tuple[tp.Tensor, ...]:
    d = _canonicalize_dim(nt.dim(), int(dim))
    if d != 0:
        raise RuntimeError("unbind(): only supported for NestedTensor on dim=0")
    r = nt._ragged_idx - 1
    if nt._lengths is None:
        lens = [int(x) for x in (nt._offsets[1:] - nt._offsets[:-1]).cpu().tolist()]
        if not lens:
            return ()
        return tuple(tp.split(nt._values, lens, dim=r))
    offs = [int(x) for x in nt._offsets[:-1].cpu().tolist()]
    lens = [int(x) for x in nt._lengths.cpu().tolist()]
    return tuple(nt._values.narrow(r, offs[i], lens[i]) for i in range(len(lens)))


def _non_ragged_inner_dim(nt: NestedTensor, dim: int, op_name: str) -> int:
    d = _canonicalize_dim(nt.dim(), int(dim))
    if d == 0:
        raise RuntimeError(
            f"{op_name}(): not supported for NestedTensor on dim=0"
        )
    if d == nt._ragged_idx:
        raise RuntimeError(
            f"{op_name}(): not supported for NestedTensor on ragged dim"
        )
    return d - 1


def jagged_chunk(
    nt: NestedTensor, chunks: int, dim: int = 0
) -> Tuple[NestedTensor, ...]:
    inner_dim = _non_ragged_inner_dim(nt, dim, "chunk")
    jagged_kw = extract_jagged_kwargs(nt)
    return tuple(
        NestedTensor(v, **jagged_kw)
        for v in nt._values.chunk(int(chunks), dim=inner_dim)
    )


def jagged_split(
    nt: NestedTensor, split_size_or_sections, dim: int = 0
) -> Tuple[NestedTensor, ...]:
    inner_dim = _non_ragged_inner_dim(nt, dim, "split")
    jagged_kw = extract_jagged_kwargs(nt)
    return tuple(
        NestedTensor(v, **jagged_kw)
        for v in nt._values.split(split_size_or_sections, dim=inner_dim)
    )


def jagged_split_with_sizes(
    nt: NestedTensor, split_sizes: Sequence[int], dim: int = 0
) -> Tuple[NestedTensor, ...]:
    inner_dim = _non_ragged_inner_dim(nt, dim, "split_with_sizes")
    jagged_kw = extract_jagged_kwargs(nt)
    return tuple(
        NestedTensor(v, **jagged_kw)
        for v in nt._values.split_with_sizes(split_sizes, dim=inner_dim)
    )


def jagged_to_padded_tensor(
    nt: NestedTensor,
    padding: float,
    output_size: Optional[Sequence[int]] = None,
) -> tp.Tensor:
    pad_val = float(padding)
    r_idx = nt._ragged_idx
    nd = nt.dim()

    if nt._lengths is not None:
        # Handle jagged views with gaps between rows via per-row placement.
        parts = jagged_unbind(nt, dim=0)
        batch = len(parts)
        max_len = max((int(p.size(r_idx - 1)) for p in parts), default=0)
        vshape = tuple(int(s) for s in nt._values.shape)
        inferred = (batch, *vshape[: r_idx - 1], max_len, *vshape[r_idx:])
        if output_size is not None:
            target = tuple(int(x) for x in output_size)
            if len(target) != nd:
                raise RuntimeError(
                    f"to_padded_tensor(): expected output_size of length {nd}, "
                    f"got {len(target)}"
                )
            for d_i, (t_s, inf_s) in enumerate(zip(target, inferred)):
                if t_s < inf_s:
                    raise RuntimeError(
                        f"to_padded_tensor(): output_size[{d_i}]={t_s} would "
                        f"truncate constituent extent {inf_s}"
                    )
        else:
            target = inferred

        rows = []
        for p in parts:
            cur_len = int(p.size(r_idx - 1))
            pad_needed = target[r_idx] - cur_len
            if pad_needed > 0:
                pad_dims = [0] * (2 * (nd - 1))
                # F.pad order is last-dim-first.
                pad_pos = 2 * ((nd - 1) - 1 - (r_idx - 1)) + 1
                pad_dims[pad_pos] = pad_needed
                p = F.pad(p, pad_dims, value=pad_val)
            rows.append(p)
        out = (
            tp.stack(rows, dim=0)
            if rows
            else tp.full(target, pad_val, dtype=nt.dtype, device=nt.device)
        )
        # Pad any extra non-ragged dimensions requested by output_size.
        if tuple(out.shape) != target:
            pad_spec = []
            for d_i in range(nd - 1, -1, -1):
                pad_spec.extend([0, target[d_i] - int(out.size(d_i))])
            out = F.pad(out, pad_spec, value=pad_val)
        return out

    if output_size is not None:
        target = tuple(int(x) for x in output_size)
        if len(target) != nd:
            raise RuntimeError(
                f"to_padded_tensor(): expected output_size of length {nd}, "
                f"got {len(target)}"
            )
        if target[0] < nt._B:
            raise RuntimeError(
                f"to_padded_tensor(): output_size[0]={target[0]} would truncate "
                f"batch size {nt._B}"
            )
        max_len = nt._get_max_seqlen()
        if target[r_idx] < max_len:
            raise RuntimeError(
                f"to_padded_tensor(): output_size[{r_idx}]={target[r_idx]} would "
                f"truncate max sequence length {max_len}"
            )
        for d_i in range(1, nd):
            if d_i != r_idx and target[d_i] < nt._values.size(d_i - 1):
                raise RuntimeError(
                    f"to_padded_tensor(): output_size[{d_i}]={target[d_i]} would "
                    f"truncate extent {nt._values.size(d_i - 1)}"
                )
        pad_seq_len = target[r_idx]
    else:
        target = None
        pad_seq_len = nt._get_max_seqlen()

    values = nt._values
    if r_idx > 1:
        values = values.transpose(r_idx - 1, 0).contiguous()

    padded = jagged_to_padded_dense(values, nt._offsets, pad_seq_len, pad_val)

    if r_idx > 1:
        padded = padded.transpose(r_idx, 1)

    if target is not None and tuple(padded.shape) != target:
        pad_spec = []
        for d_i in range(nd - 1, -1, -1):
            pad_spec.extend([0, target[d_i] - int(padded.size(d_i))])
        padded = F.pad(padded, pad_spec, value=pad_val)

    return padded


def jagged_transpose(nt: NestedTensor, dim0: int, dim1: int) -> NestedTensor:
    nd = nt.dim()
    d0 = _canonicalize_dim(nd, int(dim0))
    d1 = _canonicalize_dim(nd, int(dim1))
    if d0 == d1:
        return nt
    if d0 == 0 or d1 == 0:
        raise ValueError(
            "transpose(): batch dimension (dim=0) cannot be transposed on a "
            "jagged NestedTensor"
        )
    new_values = nt._values.transpose(d0 - 1, d1 - 1)
    if d0 == nt._ragged_idx:
        new_ragged_idx = d1
    elif d1 == nt._ragged_idx:
        new_ragged_idx = d0
    else:
        new_ragged_idx = nt._ragged_idx
    return NestedTensor(
        new_values,
        nt._offsets,
        lengths=nt._lengths,
        _ragged_idx=new_ragged_idx,
        _min_seqlen=nt._min_seqlen_cache,
        _max_seqlen=nt._max_seqlen_cache,
    )


def jagged_view(
    nt: NestedTensor, shape: Sequence[int], *, allow_copy: bool = False
) -> NestedTensor:
    target = tuple(int(s) for s in shape)
    if len(target) < 2:
        raise RuntimeError(
            f"view(): jagged NestedTensor requires at least 2 dimensions, "
            f"got {target}"
        )
    if target[0] != nt._B and target[0] != -1:
        raise RuntimeError(
            f"view(): cannot change batch dimension from {nt._B} to {target[0]}"
        )
    r_idx = nt._ragged_idx
    if r_idx >= len(target):
        raise RuntimeError(
            f"view(): target shape {target} has too few dimensions for "
            f"ragged_idx={r_idx}"
        )
    r_inner = r_idx - 1
    if r_idx > 1:
        # Ensure dims before ragged_idx stay compatible.
        for d_i in range(1, r_idx):
            expected = int(nt._values.size(d_i - 1))
            if target[d_i] != expected and target[d_i] != -1:
                raise RuntimeError(
                    f"view(): cannot reshape non-trailing dim {d_i} from "
                    f"{expected} to {target[d_i]} when ragged_idx={r_idx}"
                )
    if target[r_idx] != -1:
        max_len = nt._get_max_seqlen()
        if target[r_idx] != max_len:
            raise RuntimeError(
                f"view(): ragged dimension {r_idx} must be -1 or {max_len}, "
                f"got {target[r_idx]}"
            )

    inner_shape = [
        *[int(nt._values.size(d_i - 1)) for d_i in range(1, r_idx)],
        int(nt._values.size(r_inner)),
        *target[r_idx + 1 :],
    ]
    new_values = (
        nt._values.reshape(*inner_shape)
        if allow_copy
        else nt._values.view(*inner_shape)
    )
    return NestedTensor(new_values, **extract_jagged_kwargs(nt))


# ----------------------------------------------------------------------
# Pointwise ops (unary & binary)
# ----------------------------------------------------------------------


def _apply_unary(op_fn: Callable, nt: NestedTensor, *extra_args, **kwargs) -> NestedTensor:
    out_values = op_fn(nt._values, *extra_args, **kwargs)
    return NestedTensor(out_values, **extract_jagged_kwargs(nt))


def _apply_unary_inplace(op_fn: Callable, nt: NestedTensor, *extra_args, **kwargs) -> NestedTensor:
    op_fn(nt._values, *extra_args, **kwargs)
    return nt


def _apply_binary(
    op_fn: Callable,
    lhs: Any,
    rhs: Any,
    *extra_args,
    **kwargs,
) -> NestedTensor:
    lhs_is_nt = isinstance(lhs, NestedTensor)
    rhs_is_nt = isinstance(rhs, NestedTensor)
    if not (lhs_is_nt or rhs_is_nt):
        raise AssertionError("at least one operand must be a NestedTensor")

    # Case 1: NJT op NJT
    if lhs_is_nt and rhs_is_nt:
        if not _same_jagged_structure(lhs, rhs):
            raise RuntimeError(
                "binary op on two NestedTensors requires identical offsets, "
                "lengths, and ragged_idx"
            )
        return NestedTensor(
            op_fn(lhs._values, rhs._values, *extra_args, **kwargs),
            **extract_jagged_kwargs(lhs),
        )

    # Case 2: NJT op scalar or NJT op dense
    nt, other = (lhs, rhs) if lhs_is_nt else (rhs, lhs)
    if not isinstance(other, tp.Tensor):
        a_v, b_v = (nt._values, other) if lhs_is_nt else (other, nt._values)
        return NestedTensor(
            op_fn(a_v, b_v, *extra_args, **kwargs),
            **extract_jagged_kwargs(nt),
        )

    if other.dim() == 0:
        a_v, b_v = (nt._values, other) if lhs_is_nt else (other, nt._values)
        return NestedTensor(
            op_fn(a_v, b_v, *extra_args, **kwargs),
            **extract_jagged_kwargs(nt),
        )

    if other.dim() > nt.dim():
        raise NotImplementedError(
            "broadcasting a NestedTensor with a higher-rank dense tensor is not supported"
        )

    # Trailing broadcast (zero-padding): e.g. (B, j, D) + (D,) or (1, 1, D)
    other_sq = _squeeze_leading_ones(other)
    max_trailing = nt.dim() - nt._ragged_idx - 1
    if other_sq.dim() <= max_trailing or (
        nt._ragged_idx == 1 and nt.dim() >= other_sq.dim() + 2
    ):
        a_v, b_v = (nt._values, other_sq) if lhs_is_nt else (other_sq, nt._values)
        return NestedTensor(
            op_fn(a_v, b_v, *extra_args, **kwargs),
            **extract_jagged_kwargs(nt),
        )

    # Batch-aligned broadcast: e.g. (B, j, D) + (B, 1, D) or (B, H, j, D) + (B, H, 1, D)
    if other.dim() == nt.dim() and nt._lengths is None:
        if other.size(0) != nt._B and other.size(0) != 1:
            raise RuntimeError(
                f"cannot broadcast NestedTensor batch {nt._B} with dense batch "
                f"{other.size(0)}"
            )
        max_len = nt._get_max_seqlen()
        r_idx = nt._ragged_idx
        expand_shape = list(int(s) for s in other.shape)
        expand_shape[0] = nt._B
        if expand_shape[r_idx] == 1:
            expand_shape[r_idx] = max_len
        elif expand_shape[r_idx] < max_len:
            raise RuntimeError(
                f"cannot broadcast dense extent {expand_shape[r_idx]} to "
                f"ragged max length {max_len}"
            )
        expanded = other.expand(*expand_shape)
        if r_idx > 1:
            expanded = expanded.transpose(r_idx, 1)
        total_L = int(nt._values.size(r_idx - 1))
        other_jagged_vals = padded_dense_to_jagged(
            expanded.contiguous(), nt._offsets, total_L=total_L
        )
        if r_idx > 1:
            other_jagged_vals = other_jagged_vals.transpose(r_idx - 1, 0)
        a_v, b_v = (
            (nt._values, other_jagged_vals)
            if lhs_is_nt
            else (other_jagged_vals, nt._values)
        )
        return NestedTensor(
            op_fn(a_v, b_v, *extra_args, **kwargs),
            **extract_jagged_kwargs(nt),
        )

    raise RuntimeError(
        f"binary op broadcast not supported between NestedTensor (dim={nt.dim()}, "
        f"ragged_idx={nt._ragged_idx}) and dense tensor of shape {tuple(other.shape)}"
    )


# ----------------------------------------------------------------------
# Linear, Matmul, LayerNorm, RMSNorm, Softmax, Reductions
# ----------------------------------------------------------------------


def jagged_linear(
    input: NestedTensor, weight: tp.Tensor, bias: Optional[tp.Tensor] = None
) -> NestedTensor:
    if not isinstance(input, NestedTensor):
        raise RuntimeError("linear(): expected NestedTensor input")
    if input._ragged_idx >= input.dim() - 1:
        raise RuntimeError(
            "linear(): cannot apply linear projection along the ragged dimension"
        )
    out_values = tp._C.linear(input._values, weight, bias)
    return NestedTensor(out_values, **extract_jagged_kwargs(input))


def jagged_matmul(lhs: Any, rhs: Any) -> Any:
    lhs_is_nt = isinstance(lhs, NestedTensor)
    rhs_is_nt = isinstance(rhs, NestedTensor)

    # NJT @ dense
    if lhs_is_nt and not rhs_is_nt:
        if rhs.dim() == 2 and lhs.dim() > 2 and lhs._ragged_idx < lhs.dim() - 1:
            return NestedTensor(
                tp.matmul(lhs._values, rhs), **extract_jagged_kwargs(lhs)
            )
        if lhs.dim() >= 3 and lhs.dim() == rhs.dim() and lhs._ragged_idx < lhs.dim() - 1:
            r_idx = lhs._ragged_idx
            total_L = int(lhs._values.size(r_idx - 1))
            padded_lhs = jagged_to_padded_tensor(lhs, 0.0)
            padded_out = tp.matmul(padded_lhs, rhs)
            if r_idx > 1:
                padded_out = padded_out.transpose(r_idx, 1)
            out_vals = padded_dense_to_jagged(
                padded_out.contiguous(), lhs._offsets, total_L=total_L
            )
            if r_idx > 1:
                out_vals = out_vals.transpose(r_idx - 1, 0)
            return NestedTensor(out_vals, **extract_jagged_kwargs(lhs))

    # dense @ NJT
    if not lhs_is_nt and rhs_is_nt:
        if lhs.dim() == 2 and rhs.dim() > 2 and rhs._ragged_idx >= 2:
            return NestedTensor(
                tp.matmul(lhs, rhs._values), **extract_jagged_kwargs(rhs)
            )
        if rhs.dim() >= 3 and lhs.dim() == rhs.dim() and rhs._ragged_idx >= 2:
            r_idx = rhs._ragged_idx
            total_L = int(rhs._values.size(r_idx - 1))
            padded_rhs = jagged_to_padded_tensor(rhs, 0.0)
            padded_out = tp.matmul(lhs, padded_rhs)
            if r_idx > 1:
                padded_out = padded_out.transpose(r_idx, 1)
            out_vals = padded_dense_to_jagged(
                padded_out.contiguous(), rhs._offsets, total_L=total_L
            )
            if r_idx > 1:
                out_vals = out_vals.transpose(r_idx - 1, 0)
            return NestedTensor(out_vals, **extract_jagged_kwargs(rhs))

    # NJT @ NJT
    if lhs_is_nt and rhs_is_nt:
        # Shared ragged batch axis before the last two matrix dims:
        # e.g. (B, j, M, K) @ (B, j, K, N) -> (B, j, M, N)
        if (
            lhs.dim() > 3
            and rhs.dim() == lhs.dim()
            and lhs._ragged_idx < lhs.dim() - 2
            and _same_jagged_structure(lhs, rhs)
        ):
            return NestedTensor(
                tp.matmul(lhs._values, rhs._values), **extract_jagged_kwargs(lhs)
            )
        # Contraction over the shared ragged dimension -> dense output:
        # e.g. (B, M, j) @ (B, j, N) -> (B, M, N)
        # or   (B, H, M, j) @ (B, H, j, N) -> (B, H, M, N)
        if (
            lhs.dim() == rhs.dim()
            and lhs._ragged_idx == lhs.dim() - 1
            and rhs._ragged_idx == rhs.dim() - 2
            and lhs._B == rhs._B
        ):
            a_parts = jagged_unbind(lhs, 0)
            b_parts = jagged_unbind(rhs, 0)
            return tp.stack(
                [tp.matmul(ac, bc) for ac, bc in zip(a_parts, b_parts)], dim=0
            )
        # Matching ragged M dim with per-sequence rhs if compatible via unbind:
        # e.g. (B, j, K) @ (B, K, N) already handled above; reject unsupported cases.

    raise RuntimeError(
        f"matmul(): unsupported jagged operand ranks/layouts: "
        f"lhs(dim={lhs.dim()}), rhs(dim={rhs.dim()})"
    )


def jagged_native_layer_norm(
    input: NestedTensor,
    normalized_shape: Sequence[int],
    weight: Optional[tp.Tensor],
    bias: Optional[tp.Tensor],
    eps: float,
) -> Tuple[NestedTensor, tp.Tensor, tp.Tensor]:
    if input.dim() <= 2:
        raise RuntimeError(
            "layer_norm(): requires NestedTensor with dim() > 2"
        )
    norm_shape = (
        [int(x) for x in normalized_shape]
        if isinstance(normalized_shape, (list, tuple))
        else [int(normalized_shape)]
    )
    if len(norm_shape) >= input.dim():
        raise RuntimeError(
            "layer_norm(): normalizing over the batch dimension is not supported "
            "for NestedTensor"
        )
    max_trailing = input.dim() - input._ragged_idx - 1
    if len(norm_shape) <= max_trailing:
        out_vals, mean, rstd = tp._C.native_layer_norm(
            input._values, norm_shape, weight, bias, float(eps)
        )
        return NestedTensor(out_vals, **extract_jagged_kwargs(input)), mean, rstd

    # Normalizing over the ragged dimension (requires contiguous jagged layout).
    if input._lengths is not None:
        raise RuntimeError(
            "layer_norm(): normalizing over the ragged dimension is not "
            "supported when lengths is not None"
        )
    if input._ragged_idx != 1:
        raise RuntimeError(
            "layer_norm(): normalizing over the ragged dimension requires "
            "ragged_idx == 1"
        )
    max_len = input._get_max_seqlen()
    total_L = int(input._values.size(0))
    flat_vals = input._values.reshape(total_L, -1)
    padded_in = jagged_to_padded_dense(flat_vals, input._offsets, max_len, 0.0)
    ones = tp.ones((total_L, 1), dtype=input.dtype, device=input.device)
    padded_mask = jagged_to_padded_dense(ones, input._offsets, max_len, 0.0)
    lens = (input._offsets[1:] - input._offsets[:-1]).to(input.dtype)
    denom = (lens * float(flat_vals.size(1))).reshape(-1, 1, 1).clamp(min=1.0)
    mean = (padded_in * padded_mask).sum(dim=(1, 2), keepdim=True) / denom
    centered = (padded_in - mean) * padded_mask
    var = (centered * centered).sum(dim=(1, 2), keepdim=True) / denom
    rstd = tp.rsqrt(var + float(eps))
    normed = centered * rstd
    out_vals = padded_dense_to_jagged(
        normed, input._offsets, total_L=total_L
    ).reshape(*tuple(input._values.shape))
    return NestedTensor(out_vals, **extract_jagged_kwargs(input)), mean, rstd


def jagged_rms_norm(
    input: NestedTensor,
    normalized_shape: Sequence[int],
    weight: Optional[tp.Tensor] = None,
    eps: Optional[float] = None,
    *,
    fused: bool = False,
):
    norm_shape = (
        [int(x) for x in normalized_shape]
        if isinstance(normalized_shape, (list, tuple))
        else [int(normalized_shape)]
    )
    max_normalizable = input.dim() - input._ragged_idx - 1
    if len(norm_shape) > max_normalizable:
        raise ValueError(
            "rms_norm(): normalization over the ragged or batch dimension is "
            "not supported for NestedTensor"
        )
    eps_val = float(eps) if eps is not None else None
    if fused:
        out_vals, inv_rms = tp._C._fused_rms_norm(
            input._values, norm_shape, weight, eps_val
        )
        return NestedTensor(out_vals, **extract_jagged_kwargs(input)), inv_rms
    out_vals = tp._C.rms_norm(input._values, norm_shape, weight, eps_val)
    return NestedTensor(out_vals, **extract_jagged_kwargs(input))


def jagged_softmax(
    input: NestedTensor,
    dim: int,
    dtype=None,
    *,
    log: bool = False,
) -> NestedTensor:
    d = _canonicalize_dim(input.dim(), int(dim))
    if d == 0:
        raise RuntimeError(
            "softmax(): reducing across the batch dimension is not supported "
            "for NestedTensor"
        )
    dtype_arg = tp.undefined if dtype is None else dtype

    # Non-ragged dim: zero-padding native op directly on _values.
    if d != input._ragged_idx:
        inner_dim = d - 1
        if log:
            out_vals = tp._C.log_softmax(input._values, inner_dim, dtype_arg)
        else:
            out_vals = tp._C.softmax(input._values, inner_dim, dtype_arg)
        return NestedTensor(out_vals, **extract_jagged_kwargs(input))

    # Ragged dim: differentiable padded softmax with -inf fill.
    if input._lengths is not None:
        raise RuntimeError(
            "softmax(): reducing along the ragged dimension is not supported "
            "when lengths is not None"
        )
    r_idx = input._ragged_idx
    values = input._values
    if dtype_arg != tp.undefined and dtype_arg is not None and values.dtype != dtype_arg:
        values = values.to(dtype_arg)
    if r_idx > 1:
        values = values.transpose(r_idx - 1, 0).contiguous()
    orig_shape = tuple(values.shape)
    total_L = int(values.size(0))
    max_len = input._get_max_seqlen()
    values_2d = values.reshape(total_L, -1)

    padded = jagged_to_padded_dense(
        values_2d, input._offsets, max_len, float("-inf")
    )
    if log:
        padded_out = F.log_softmax(padded, dim=1)
    else:
        padded_out = F.softmax(padded, dim=1)
    out_vals = padded_dense_to_jagged(
        padded_out, input._offsets, total_L=total_L
    ).reshape(*orig_shape)
    if r_idx > 1:
        out_vals = out_vals.transpose(r_idx - 1, 0)
    return NestedTensor(out_vals, **extract_jagged_kwargs(input))


def jagged_sum(
    input: NestedTensor,
    dim=None,
    keepdim: bool = False,
    dtype=None,
):
    sum_kwargs: dict[str, Any] = {}
    if dtype is not None and dtype != tp.undefined:
        sum_kwargs["dtype"] = dtype

    if dim is None:
        if input._lengths is None:
            return input._values.sum(**sum_kwargs)
        parts = jagged_unbind(input, 0)
        if not parts:
            return tp.zeros((), dtype=dtype or input.dtype, device=input.device)
        acc = parts[0].sum(**sum_kwargs)
        for p in parts[1:]:
            acc = acc + p.sum(**sum_kwargs)
        return acc

    dims = (dim,) if isinstance(dim, int) else tuple(int(d) for d in dim)
    nd = input.dim()
    canon = tuple(dict.fromkeys(_canonicalize_dim(nd, d) for d in dims))
    has_batch = 0 in canon
    has_ragged = input._ragged_idx in canon

    if not has_batch and not has_ragged:
        inner_dims = tuple(d - 1 for d in canon)
        out_vals = input._values.sum(dim=inner_dims, keepdim=keepdim, **sum_kwargs)
        new_ragged = input._ragged_idx
        if not keepdim:
            new_ragged -= sum(1 for d in canon if d < input._ragged_idx)
        return NestedTensor(
            out_vals,
            input._offsets,
            lengths=input._lengths,
            _ragged_idx=new_ragged,
            _min_seqlen=input._min_seqlen_cache,
            _max_seqlen=input._max_seqlen_cache,
        )

    if has_batch and has_ragged and input._lengths is None:
        inner_dims = tuple(
            dict.fromkeys(
                (input._ragged_idx - 1) if d == 0 else (d - 1) for d in canon
            )
        )
        res = input._values.sum(dim=inner_dims, keepdim=keepdim, **sum_kwargs)
        if keepdim:
            res = res.unsqueeze(0)
        return res

    # Reduction involving ragged dim (without batch dim) or batch dim: pad with 0.
    padded = jagged_to_padded_tensor(input, 0.0)
    return padded.sum(dim=canon, keepdim=keepdim, **sum_kwargs)


def jagged_mean(
    input: NestedTensor,
    dim=None,
    keepdim: bool = False,
    dtype=None,
):
    mean_kwargs: dict[str, Any] = {}
    if dtype is not None and dtype != tp.undefined:
        mean_kwargs["dtype"] = dtype

    if dim is None:
        if input._lengths is None:
            return input._values.mean(**mean_kwargs)
        return jagged_sum(input, dim=None, dtype=dtype) / float(input.numel())

    dims = (dim,) if isinstance(dim, int) else tuple(int(d) for d in dim)
    nd = input.dim()
    canon = tuple(dict.fromkeys(_canonicalize_dim(nd, d) for d in dims))
    has_batch = 0 in canon
    has_ragged = input._ragged_idx in canon

    if not has_batch and not has_ragged:
        inner_dims = tuple(d - 1 for d in canon)
        out_vals = input._values.mean(dim=inner_dims, keepdim=keepdim, **mean_kwargs)
        new_ragged = input._ragged_idx
        if not keepdim:
            new_ragged -= sum(1 for d in canon if d < input._ragged_idx)
        return NestedTensor(
            out_vals,
            input._offsets,
            lengths=input._lengths,
            _ragged_idx=new_ragged,
            _min_seqlen=input._min_seqlen_cache,
            _max_seqlen=input._max_seqlen_cache,
        )

    if has_ragged and not has_batch:
        padded = jagged_to_padded_tensor(input, 0.0)
        total = padded.sum(dim=canon, keepdim=keepdim, **mean_kwargs)
        lens = input._effective_lengths().to(total.dtype)
        extra_factor = 1.0
        for d in canon:
            if d != input._ragged_idx:
                extra_factor *= float(input._values.size(d - 1))
        denom_shape = [input._B] + [1] * (total.dim() - 1)
        denom = (lens * extra_factor).reshape(*denom_shape)
        return total / denom

    if has_batch and has_ragged and input._lengths is None:
        inner_dims = tuple(
            dict.fromkeys(
                (input._ragged_idx - 1) if d == 0 else (d - 1) for d in canon
            )
        )
        res = input._values.mean(dim=inner_dims, keepdim=keepdim, **mean_kwargs)
        if keepdim:
            res = res.unsqueeze(0)
        return res

    raise RuntimeError(
        f"mean(): reducing across dims {canon} is not supported for NestedTensor"
    )


# ----------------------------------------------------------------------
# Dispatch tables
# ----------------------------------------------------------------------

_UNARY_OPS: dict[str, Callable] = {
    "relu": tp._C.relu,
    "gelu": tp._C.gelu,
    "silu": tp._C.silu,
    "sigmoid": tp._C.sigmoid,
    "tanh": tp._C.tanh,
    "exp": tp._C.exp,
    "log": tp._C.log,
    "neg": tp._C.neg,
    "__neg__": operator.neg,
    "abs": tp._C.abs,
    "__abs__": operator.abs,
    "sqrt": tp._C.sqrt,
    "rsqrt": tp._C.rsqrt,
    "sin": tp._C.sin,
    "cos": tp._C.cos,
    "tan": tp._C.tan,
    "erf": tp._C.erf,
    "floor": tp._C.floor,
    "ceil": tp._C.ceil,
    "round": tp._C.round,
    "reciprocal": tp._C.reciprocal,
    "square": tp.square,
    "clamp": tp.clamp,
    "sign": tp._C.sign,
    "log1p": tp._C.log1p,
    "expm1": tp._C.expm1,
    "isnan": tp._C.isnan,
    "isinf": tp._C.isinf,
    "isfinite": tp._C.isfinite,
    "logical_not": tp._C.logical_not,
    "dropout": tp._C.dropout,
    "leaky_relu": tp._C.leaky_relu,
    "elu": tp._C.elu,
    "softplus": tp._C.softplus,
    "hardswish": tp._C.hardswish,
    "hardsigmoid": tp._C.hardsigmoid,
    "mish": tp._C.mish,
    "zeros_like": tp.zeros_like,
    "ones_like": tp.ones_like,
    "empty_like": tp.empty_like,
    "full_like": tp.full_like,
    "randn_like": tp.randn_like,
}

_UNARY_INPLACE_OPS: dict[str, Callable] = {
    "relu_": tp._C.relu_,
    "silu_": tp._C.silu_,
    "dropout_": tp.dropout_,
    "zero_": lambda x: x.zero_(),
    "fill_": lambda x, val: x.fill_(val),
}

_BINARY_OPS: dict[str, Callable] = {
    "add": tp.add,
    "__add__": operator.add,
    "sub": tp.sub,
    "__sub__": operator.sub,
    "mul": tp.mul,
    "__mul__": operator.mul,
    "div": tp.div,
    "true_divide": tp.div,
    "__truediv__": operator.truediv,
    "floor_divide": tp.floor_divide,
    "__floordiv__": operator.floordiv,
    "pow": tp.pow,
    "__pow__": operator.pow,
    "maximum": tp.maximum,
    "minimum": tp.minimum,
    "eq": tp.eq,
    "ne": tp.ne,
    "lt": tp.lt,
    "le": tp.le,
    "gt": tp.gt,
    "ge": tp.ge,
}

_RBINARY_OPS: dict[str, Callable] = {
    "__radd__": operator.add,
    "__rsub__": operator.sub,
    "__rmul__": operator.mul,
    "__rtruediv__": operator.truediv,
    "__rfloordiv__": operator.floordiv,
    "__rpow__": operator.pow,
}

_BINARY_INPLACE_OPS: dict[str, Callable] = {
    "add_": lambda a, b, **kw: a.add_(b, **kw),
    "__iadd__": lambda a, b: a.add_(b),
    "sub_": lambda a, b, **kw: a.sub_(b, **kw),
    "__isub__": lambda a, b: a.sub_(b),
    "mul_": lambda a, b: a.mul_(b),
    "__imul__": lambda a, b: a.mul_(b),
    "div_": lambda a, b, **kw: a.div_(b, **kw),
    "__itruediv__": lambda a, b: a.div_(b),
}


def _dispatch_jagged(op_name: str, args: Tuple[Any, ...], kwargs: dict[str, Any]):
    # SDPA
    if op_name == "scaled_dot_product_attention":
        from .sdpa import jagged_scaled_dot_product_attention

        return jagged_scaled_dot_product_attention(*args, **kwargs)

    # Nested introspection & private accessors
    if op_name == "is_nested":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return isinstance(inp, NestedTensor)
    if op_name == "is_quantized":
        return False
    if op_name == "_nested_get_values":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return inp._values
    if op_name == "_nested_get_values_copy":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return inp._values.clone()
    if op_name == "_nested_get_offsets":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return inp._offsets[:-1]
    if op_name == "_nested_get_lengths":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return inp._effective_lengths()
    if op_name == "_nested_get_ragged_idx":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return inp._ragged_idx
    if op_name == "_nested_get_min_seqlen":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return tp.tensor([inp._get_min_seqlen()], dtype=tp.int64, device=inp.device)
    if op_name == "_nested_get_max_seqlen":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return tp.tensor([inp._get_max_seqlen()], dtype=tp.int64, device=inp.device)
    if op_name == "_nested_tensor_size":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return inp._nested_tensor_size()

    # Lifecycle & conversions
    if op_name == "clone":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        return inp.clone(*extra, **kw)
    if op_name == "detach":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return inp.detach()
    if op_name == "detach_":
        inp, _, _ = _extract_unary_arg(args, kwargs)
        return inp.detach_()
    if op_name in ("to", "_to_copy"):
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        return inp.to(*extra, **kw)
    if op_name == "contiguous":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        return inp.contiguous(*extra, **kw)
    if op_name == "is_contiguous":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        return inp.is_contiguous(*extra, **kw)

    # Structural ops
    if op_name in ("to_padded_tensor", "nested_to_padded_tensor"):
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        padding = extra[0] if len(extra) >= 1 else kw.pop("padding", 0.0)
        output_size = extra[1] if len(extra) >= 2 else kw.pop("output_size", None)
        out = kw.pop("out", None)
        res = jagged_to_padded_tensor(inp, padding, output_size=output_size)
        if out is not None:
            out.copy_(res)
            return out
        return res
    if op_name == "unbind":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        dim = extra[0] if extra else kw.get("dim", 0)
        return jagged_unbind(inp, dim=dim)
    if op_name == "chunk":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        chunks = extra[0] if len(extra) >= 1 else kw["chunks"]
        dim = extra[1] if len(extra) >= 2 else kw.get("dim", 0)
        return jagged_chunk(inp, chunks, dim=dim)
    if op_name == "split":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        if len(extra) >= 1:
            split_size = extra[0]
        elif "split_size_or_sections" in kw:
            split_size = kw["split_size_or_sections"]
        else:
            split_size = kw["split_size"]
        dim = extra[1] if len(extra) >= 2 else kw.get("dim", 0)
        return jagged_split(inp, split_size, dim=dim)
    if op_name == "split_with_sizes":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        split_sizes = extra[0] if len(extra) >= 1 else kw["split_sizes"]
        dim = extra[1] if len(extra) >= 2 else kw.get("dim", 0)
        return jagged_split_with_sizes(inp, split_sizes, dim=dim)
    if op_name == "transpose":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        dim0 = extra[0] if len(extra) >= 1 else kw["dim0"]
        dim1 = extra[1] if len(extra) >= 2 else kw["dim1"]
        return jagged_transpose(inp, dim0, dim1)
    if op_name in ("reshape", "view", "_unsafe_view"):
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        if extra:
            shape = extra[0] if len(extra) == 1 and isinstance(extra[0], (tuple, list)) else extra
        else:
            shape = kw.get("shape", kw.get("size"))
        return jagged_view(inp, shape, allow_copy=(op_name == "reshape"))

    # Linear & Matmul
    if op_name == "linear":
        if len(args) >= 2:
            inp, weight = args[0], args[1]
            bias = args[2] if len(args) >= 3 else kwargs.get("bias", None)
        else:
            inp = args[0] if args else kwargs["input"]
            weight = kwargs["weight"]
            bias = kwargs.get("bias", None)
        return jagged_linear(inp, weight, bias)
    if op_name in ("matmul", "__matmul__", "bmm"):
        lhs, rhs, _, _ = _extract_binary_args(args, kwargs)
        return jagged_matmul(lhs, rhs)
    if op_name == "__rmatmul__":
        rhs, lhs, _, _ = _extract_binary_args(args, kwargs)
        return jagged_matmul(lhs, rhs)

    # LayerNorm & RMSNorm
    if op_name == "native_layer_norm":
        inp = args[0] if len(args) >= 1 else kwargs["input"]
        norm_shape = args[1] if len(args) >= 2 else kwargs["normalized_shape"]
        weight = args[2] if len(args) >= 3 else kwargs.get("weight", None)
        bias = args[3] if len(args) >= 4 else kwargs.get("bias", None)
        eps = args[4] if len(args) >= 5 else kwargs.get("eps", 1e-5)
        return jagged_native_layer_norm(inp, norm_shape, weight, bias, eps)
    if op_name == "layer_norm":
        inp = args[0] if len(args) >= 1 else kwargs["input"]
        norm_shape = args[1] if len(args) >= 2 else kwargs["normalized_shape"]
        weight = args[2] if len(args) >= 3 else kwargs.get("weight", None)
        bias = args[3] if len(args) >= 4 else kwargs.get("bias", None)
        eps = args[4] if len(args) >= 5 else kwargs.get("eps", 1e-5)
        return jagged_native_layer_norm(inp, norm_shape, weight, bias, eps)[0]
    if op_name in ("rms_norm", "_fused_rms_norm"):
        inp = args[0] if len(args) >= 1 else kwargs["input"]
        norm_shape = args[1] if len(args) >= 2 else kwargs["normalized_shape"]
        weight = args[2] if len(args) >= 3 else kwargs.get("weight", None)
        eps = args[3] if len(args) >= 4 else kwargs.get("eps", None)
        return jagged_rms_norm(
            inp, norm_shape, weight, eps, fused=(op_name == "_fused_rms_norm")
        )

    # Softmax / LogSoftmax
    if op_name in ("softmax", "_softmax", "log_softmax", "_log_softmax"):
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        dim = extra[0] if len(extra) >= 1 else kw.get("dim", -1)
        dtype = extra[1] if len(extra) >= 2 else kw.get("dtype", None)
        if op_name in ("_softmax", "_log_softmax"):
            # Third positional arg of _softmax is half_to_float bool.
            half_to_float = bool(dtype) if isinstance(dtype, bool) else False
            dtype = tp.float32 if half_to_float else None
        return jagged_softmax(
            inp, dim, dtype=dtype, log=(op_name in ("log_softmax", "_log_softmax"))
        )

    # Reductions
    if op_name == "sum":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        dim = extra[0] if len(extra) >= 1 else kw.get("dim", None)
        keepdim = extra[1] if len(extra) >= 2 else kw.get("keepdim", False)
        dtype = kw.get("dtype", None)
        return jagged_sum(inp, dim=dim, keepdim=keepdim, dtype=dtype)
    if op_name == "mean":
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        dim = extra[0] if len(extra) >= 1 else kw.get("dim", None)
        keepdim = extra[1] if len(extra) >= 2 else kw.get("keepdim", False)
        dtype = kw.get("dtype", None)
        return jagged_mean(inp, dim=dim, keepdim=keepdim, dtype=dtype)

    # Equality / closeness helpers
    if op_name == "equal":
        lhs, rhs, _, _ = _extract_binary_args(args, kwargs)
        if isinstance(lhs, NestedTensor) and isinstance(rhs, NestedTensor):
            return _same_jagged_structure(lhs, rhs) and bool(
                tp.equal(lhs._values, rhs._values)
            )
        return False
    if op_name == "allclose":
        lhs, rhs, extra, kw = _extract_binary_args(args, kwargs)
        if isinstance(lhs, NestedTensor) and isinstance(rhs, NestedTensor):
            return _same_jagged_structure(lhs, rhs) and bool(
                tp.allclose(lhs._values, rhs._values, *extra, **kw)
            )
        return False

    # Unary pointwise
    if op_name in _UNARY_OPS:
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        if not isinstance(inp, NestedTensor):
            return NotImplemented
        return _apply_unary(_UNARY_OPS[op_name], inp, *extra, **kw)

    if op_name in _UNARY_INPLACE_OPS:
        inp, extra, kw = _extract_unary_arg(args, kwargs)
        if not isinstance(inp, NestedTensor):
            return NotImplemented
        return _apply_unary_inplace(_UNARY_INPLACE_OPS[op_name], inp, *extra, **kw)

    # Binary pointwise
    if op_name in _BINARY_OPS:
        lhs, rhs, extra, kw = _extract_binary_args(args, kwargs)
        return _apply_binary(_BINARY_OPS[op_name], lhs, rhs, *extra, **kw)

    if op_name in _RBINARY_OPS:
        rhs, lhs, extra, kw = _extract_binary_args(args, kwargs)
        return _apply_binary(_RBINARY_OPS[op_name], lhs, rhs, *extra, **kw)

    if op_name in _BINARY_INPLACE_OPS:
        lhs, rhs, extra, kw = _extract_binary_args(args, kwargs)
        if not isinstance(lhs, NestedTensor):
            return NotImplemented
        if isinstance(rhs, NestedTensor):
            if not _same_jagged_structure(lhs, rhs):
                raise RuntimeError(
                    f"{op_name}(): in-place binary op requires matching jagged structure"
                )
            _BINARY_INPLACE_OPS[op_name](lhs._values, rhs._values, *extra, **kw)
        else:
            _BINARY_INPLACE_OPS[op_name](lhs._values, rhs, *extra, **kw)
        return lhs

    # Ternary pointwise: where(condition, input, other)
    if op_name == "where":
        cond = args[0] if len(args) >= 1 else kwargs["condition"]
        x = args[1] if len(args) >= 2 else kwargs["input"]
        y = args[2] if len(args) >= 3 else kwargs["other"]
        nts = [t for t in (cond, x, y) if isinstance(t, NestedTensor)]
        ref = nts[0]
        for other_nt in nts[1:]:
            if not _same_jagged_structure(ref, other_nt):
                raise RuntimeError("where(): NestedTensor operands must share offsets")
        out_vals = tp.where(
            cond._values if isinstance(cond, NestedTensor) else cond,
            x._values if isinstance(x, NestedTensor) else x,
            y._values if isinstance(y, NestedTensor) else y,
        )
        return NestedTensor(out_vals, **extract_jagged_kwargs(ref))

    return NotImplemented


def handle_jagged_function(func, types, args: Tuple[Any, ...], kwargs: dict[str, Any]):
    del types
    return _dispatch_jagged(_op_name(func), args, kwargs)


def handle_jagged_dispatch(func, types, args: Tuple[Any, ...], kwargs: dict[str, Any]):
    del types
    return _dispatch_jagged(_op_name(func), args, kwargs)
