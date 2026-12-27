"""Row kernels reached from a graph as one operation each.

Each of these answers a whole call: it reads every row of a value, reduces the
row, and writes the result, which is more than a loop over positions can say.
What is left is to put the call in the shape the kernels take -- a contiguous
matrix whose last axis is the one being reduced -- and to say what the answer
looks like without computing it while a graph is only being read.
"""

from __future__ import annotations

import tensorplay as tp
from tensorplay._higher_order_ops._hop_base import is_fake_tensor as _is_fake_tensor

from .cross_entropy import ce_bwd, ce_fwd
from .rmsnorm import add_rmsnorm_bwd, add_rmsnorm_fwd, rmsnorm_bwd, rmsnorm_fwd
from .softmax import softmax_bwd, softmax_bwd_uniform, softmax_fwd


_TP_TENSOR = tp.Tensor


def standing_in(*values) -> bool:
    """Whether any of these values only describes the value it stands for."""

    for value in values:
        if type(value) is not _TP_TENSOR and _is_fake_tensor(value):
            return True
    return False


def _matrix(value):
    """The rows and the row extent of a contiguous value."""

    n = int(value.shape[-1])
    return int(value.numel()) // n, n


def _row_shape(rows: int, rank: int) -> tuple:
    """A per-row result laid out the way a reduction over the last axes is."""

    return (rows,) + (1,) * (rank - 1)


def softmax_forward(x):
    """Normalised exponentials over the last axis."""

    rows, n = _matrix(x)
    if standing_in(x):
        return tp.empty_like(x)
    return softmax_fwd(x.reshape(rows, n)).reshape(x.shape)


def softmax_backward(grad, output):
    """Gradient of :func:`softmax_forward`, given the forward's own result."""

    rows, n = _matrix(output)
    if standing_in(output, grad):
        return tp.empty_like(output)
    dx = softmax_bwd(output.reshape(rows, n), grad.reshape(rows, n))
    return dx.reshape(output.shape)


def softmax_backward_uniform(output, grad):
    """Gradient of :func:`softmax_forward` when every incoming gradient is equal.

    ``grad`` holds the one value that every position of the incoming gradient
    has, which is what a graph ending in a reduction hands back.
    """

    rows, n = _matrix(output)
    if standing_in(output, grad):
        return tp.empty_like(output)
    dx = softmax_bwd_uniform(output.reshape(rows, n), grad.reshape(1))
    return dx.reshape(output.shape)


def rms_norm(x, weight, eps, out_dtype=None):
    """The normalised value and the per-row scale it was normalised by."""

    rows, n = _matrix(x)
    rstd_shape = _row_shape(rows, len(x.shape))
    if standing_in(x):
        out = tp.empty_like(x, dtype=out_dtype) if out_dtype is not None else tp.empty_like(x)
        rstd = tp.empty(rstd_shape, dtype=tp.float32, device=x.device)
        return out, rstd
    if not x.is_contiguous():
        x = x.contiguous()
    out, rstd = rmsnorm_fwd(
        x.reshape(rows, n), weight.reshape(n), float(eps), out_dtype=out_dtype
    )
    return out.reshape(x.shape), rstd.reshape(rstd_shape)


def add_rms_norm(a, b, weight, eps, out_dtype=None):
    """Fused residual add + RMSNorm returning ``(a + b, norm(a + b), rstd)``."""

    rows, n = _matrix(a)
    rstd_shape = tuple(a.shape[:-1]) + (1,)
    if standing_in(a, b, weight):
        res = tp.empty_like(a)
        out = tp.empty_like(a, dtype=out_dtype) if out_dtype is not None else tp.empty_like(a)
        rstd = tp.empty(rstd_shape, dtype=tp.float32, device=a.device)
        return res, out, rstd
    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()
    res, out, rstd = add_rmsnorm_fwd(
        a.reshape(rows, n),
        b.reshape(rows, n),
        weight.reshape(n),
        float(eps),
        out_dtype=out_dtype,
    )
    return (
        res.reshape(a.shape),
        out.reshape(a.shape),
        rstd.reshape(rstd_shape),
    )


def rms_norm_backward(grad_out, x, weight, rstd):
    """Gradients ``(dx, dw)`` of :func:`rms_norm` via single-pass CuTeDSL."""

    rows, n = _matrix(x)
    if standing_in(grad_out, x, weight, rstd):
        return tp.empty_like(x), tp.empty_like(weight)
    if not x.is_contiguous():
        x = x.contiguous()
    if not grad_out.is_contiguous():
        grad_out = grad_out.contiguous()
    if rstd.dtype != tp.float32 or not rstd.is_contiguous():
        rstd = rstd.to(tp.float32).contiguous()
    dx, dw = rmsnorm_bwd(
        x.reshape(rows, n),
        weight.reshape(n),
        grad_out.reshape(rows, n),
        rstd.reshape(rows),
    )
    return dx.reshape(x.shape), dw.reshape(weight.shape)


def add_rms_norm_backward(grad_out, d_res, x, weight, rstd):
    """Fused ``(rmsnorm_bwd_dx + d_res, rmsnorm_bwd_dw)`` via single-pass CuTeDSL."""

    rows, n = _matrix(x)
    if standing_in(grad_out, d_res, x, weight, rstd):
        return tp.empty_like(x), tp.empty_like(weight)
    if not x.is_contiguous():
        x = x.contiguous()
    if not grad_out.is_contiguous():
        grad_out = grad_out.contiguous()
    if not d_res.is_contiguous():
        d_res = d_res.contiguous()
    if rstd.dtype != tp.float32 or not rstd.is_contiguous():
        rstd = rstd.to(tp.float32).contiguous()
    dx, dw = add_rmsnorm_bwd(
        x.reshape(rows, n),
        weight.reshape(n),
        grad_out.reshape(rows, n),
        d_res.reshape(rows, n),
        rstd.reshape(rows),
    )
    return dx.reshape(x.shape), dw.reshape(weight.shape)


def cross_entropy_forward(x, target, ignore_index=-100):
    """Per-row streaming cross entropy ``(loss, lse)`` over the last axis."""

    rows, n = _matrix(x)
    if standing_in(x, target):
        loss = tp.empty((rows,), dtype=tp.float32, device=x.device)
        lse = tp.empty((rows,), dtype=tp.float32, device=x.device)
        return loss, lse
    if not x.is_contiguous():
        x = x.contiguous()
    if not target.is_contiguous():
        target = target.contiguous()
    return ce_fwd(x.reshape(rows, n), target.reshape(rows), ignore_index=int(ignore_index))


def cross_entropy_backward(x, target, lse, dloss, ignore_index=-100, donate_x=False):
    """Streaming cross entropy gradient ``dx`` over the last axis."""

    rows, n = _matrix(x)
    if standing_in(x, target, lse, dloss):
        return tp.empty_like(x)
    x_was_contig = x.is_contiguous()
    if not x_was_contig:
        x = x.contiguous()
    if not target.is_contiguous():
        target = target.contiguous()
    if lse.dtype != tp.float32 or not lse.is_contiguous():
        lse = lse.to(tp.float32).contiguous()
    scalar_dloss = int(dloss.numel()) == 1 and rows > 1
    if dloss.dtype != tp.float32 or not dloss.is_contiguous():
        dloss = dloss.to(tp.float32).contiguous()
    x_2d = x.reshape(rows, n)
    out = None
    if (
        donate_x
        and x_was_contig
        and not tp.is_grad_enabled()
        and not tp._C._autograd._get_current_graph_task_keep_graph()
    ):
        out = x_2d
    dx = ce_bwd(
        x_2d,
        target.reshape(rows),
        lse.reshape(rows),
        dloss.reshape(1) if scalar_dloss else dloss.reshape(rows),
        ignore_index=int(ignore_index),
        scalar_dloss=scalar_dloss,
        out=out,
    )
    return x if out is not None else dx.reshape(x.shape)


def sdpa_backward_qkv(grad_out, q, k, v, out, lse, is_causal, impl):
    """Fused SDPA backward returning contiguous ``[B, S, 3*H*D]`` ``dQKV`` zero-copy."""

    b, h, s, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
    hd = h * d
    if standing_in(grad_out, q, k, v, out, lse):
        return tp.empty((b, s, 3 * hd), dtype=q.dtype, device=q.device)
    dq, dk, dv = tp.ops.tp._scaled_dot_product_attention_backward_with_lse.default(
        grad_out, q, k, v, out, lse, bool(is_causal), int(impl)
    )
    if (
        dq.storage_offset() == 0
        and dk.storage_offset() == hd
        and dv.storage_offset() == 2 * hd
        and dq.stride(1) == d
        and dq.stride(2) == 3 * hd
        and (b == 1 or dq.stride(0) == s * 3 * hd)
        and dq.untyped_storage().data_ptr()
        == dk.untyped_storage().data_ptr()
        == dv.untyped_storage().data_ptr()
    ):
        return dq.as_strided((b, s, 3 * hd), (s * 3 * hd, 3 * hd, 1), 0)
    return tp.cat(
        [
            dq.transpose(1, 2).reshape(b, s, hd),
            dk.transpose(1, 2).reshape(b, s, hd),
            dv.transpose(1, 2).reshape(b, s, hd),
        ],
        dim=-1,
    )
