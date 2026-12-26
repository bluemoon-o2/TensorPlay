# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Native fused cross entropy over a vocabulary-projection logits buffer.

Evaluates per-row cross entropy without allocating a second ``[rows, vocab]``
probability or ``log_softmax`` tensor:

* forward calls the native ``p10`` ``_fused_ce_fwd`` kernel (CPU / CUDA /
  ``PrivateUse1``) which computes the row max, row ``sum(exp(x - max))`` and
  token loss in a single pass with fp32 reduction arithmetic;
* backward calls ``_fused_ce_bwd_inplace`` which overwrites the logits buffer
  in place with ``(softmax(logits) - onehot) * grad_out``.

Because backward overwrites the logits buffer, the entry points here are
destructive and intended for buffers owned exclusively by the loss.
:func:`tensorplay.nn.functional.linear_cross_entropy` is the safe public face.
"""

from __future__ import annotations

from contextlib import nullcontext

import tensorplay as tp
from tensorplay.graph import capturing as _capturing


def _cuda_device_ctx(device):
    if getattr(device, "type", None) == "cuda":
        return tp.cuda.device(device)
    return nullcontext()

__all__ = [
    "fused_cross_entropy",
    "fused_linear_cross_entropy",
    "is_eligible",
]

_LOGIT_DTYPES = (tp.bfloat16, tp.float16, tp.float32, tp.float64)


def is_eligible(logits, target, ignore_index: int = -100) -> bool:
    """Whether :func:`fused_cross_entropy` can serve these arguments."""
    if not hasattr(tp._C, "_fused_ce_fwd"):
        return False
    if logits.dim() != 2 or target.dim() != 1:
        return False
    if logits.shape[0] != target.shape[0]:
        return False
    if logits.dtype not in _LOGIT_DTYPES:
        return False
    if target.dtype not in (tp.int64, tp.int32):
        return False
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        return False
    return True


class _FusedCrossEntropy(tp.autograd.Function):
    """Per-row CE whose native backward overwrites ``logits`` with ``dlogits``."""

    @staticmethod
    def forward(ctx, logits, target, ignore_index):
        with _cuda_device_ctx(logits.device):
            tok_loss, maxes, sums = tp._C._fused_ce_fwd(logits, target, int(ignore_index))
        ctx.logits = logits
        ctx.target = target
        ctx.maxes = maxes
        ctx.sums = sums
        ctx.ignore_index = int(ignore_index)
        ctx.mark_dirty(logits)
        return tok_loss

    @staticmethod
    def backward(ctx, grad_out):
        with _cuda_device_ctx(ctx.logits.device):
            grad = grad_out.contiguous()
            dlogits = tp._C._fused_ce_bwd_inplace(
                ctx.logits, ctx.target, ctx.maxes, ctx.sums, grad, ctx.ignore_index
            )
        ctx.logits = ctx.target = ctx.maxes = ctx.sums = None
        return dlogits, None, None


def fused_cross_entropy(
    logits,
    target,
    ignore_index: int = -100,
    reduction: str = "mean",
):
    """Cross entropy keeping ``logits`` as the only full-size buffer.

    Equivalent to ``cross_entropy(logits, target, ignore_index=...,
    reduction=...)`` with fp32 loss reduction, using native ``p10`` CPU/CUDA
    kernels with zero intermediate probability buffer.
    """
    if _capturing():
        from . import functional as F

        return F.cross_entropy(
            logits, target, ignore_index=ignore_index, reduction=reduction
        )
    if not is_eligible(logits, target, ignore_index):
        raise TypeError(
            "fused_cross_entropy requires 2-D floating logits and a matching "
            "1-D integer target"
        )
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unsupported reduction {reduction!r}")
    if not logits.is_contiguous():
        logits = logits.contiguous()
    target = target.contiguous()

    tok_loss = _FusedCrossEntropy.apply(logits, target, int(ignore_index))
    if reduction == "none":
        return tok_loss
    if reduction == "sum":
        return tok_loss.sum()
    count = (target != ignore_index).sum().clamp(min=1).to(tok_loss.dtype)
    return tok_loss.sum() / count


def fused_linear_cross_entropy(
    input,
    weight,
    target,
    bias=None,
    ignore_index: int = -100,
    reduction: str = "mean",
):
    """``cross_entropy(linear(input, weight, bias), target)`` via native fused CE."""
    from . import functional as F

    eligible = (
        hasattr(tp._C, "_fused_ce_fwd")
        and input.dim() == 2
        and weight.dim() == 2
        and target.dim() == 1
        and input.shape[0] == target.shape[0]
        and input.shape[1] == weight.shape[1]
        and input.shape[0] > 0
        and weight.shape[0] > 0
        and input.dtype in _LOGIT_DTYPES
        and target.dtype in (tp.int64, tp.int32)
    )
    logits = F.linear(input, weight, bias)
    if not eligible:
        return F.cross_entropy(
            logits, target, ignore_index=ignore_index, reduction=reduction
        )
    return fused_cross_entropy(
        logits, target, ignore_index=ignore_index, reduction=reduction
    )
