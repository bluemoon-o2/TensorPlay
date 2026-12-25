"""INT8 dynamic-activation / INT4 weight linear built on native ops.

The forward dynamically quantizes activations per token to int8 and the
weight per group to int4 (signed codes in [-8, 7]), then runs the product
through the native signed integer matmul path (int8 tensor cores on CUDA,
SIMD quantized linear on CPU) or group-rescaled GEMM.  A straight-through
estimator keeps the full-precision weight trainable.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.autograd import Function

from tensorplay.ao.quantization.bitnet import quantize_int8_rowwise
from tensorplay.ao.quantization.int8_mixed_precision import _int8_mm
from tensorplay.ao.quantization.quantize_api import register_quantize_module_handler

__all__ = [
    "Int8DynamicActivationInt4WeightConfig",
    "int8_dynamic_activation_int4_weight",
    "Int8DynActInt4WeightLinear",
]


@dataclass
class Int8DynamicActivationInt4WeightConfig:
    """Configuration for INT8 dynamic-activation / INT4 weight quantization.

    Attributes:
        groupsize: number of input columns sharing one weight scale. Must be a
            positive integer dividing ``in_features``.
    """

    groupsize: int = 128


int8_dynamic_activation_int4_weight = Int8DynamicActivationInt4WeightConfig


def _validate_groupsize(in_features: int, groupsize: int) -> int:
    if isinstance(groupsize, bool) or not isinstance(groupsize, int) or groupsize <= 0:
        raise ValueError(f"groupsize must be a positive integer, got {groupsize!r}")
    if in_features % groupsize != 0:
        raise ValueError(
            f"Int8DynActInt4WeightLinear requires in_features={in_features} "
            f"to be divisible by groupsize={groupsize}"
        )
    return groupsize


def _quantize_int4_weight_signed(weight: tp.Tensor) -> Tuple[tp.Tensor, tp.Tensor]:
    """Row-wise symmetric int4 quantization to signed codes in ``[-8, 7]``.

    Returns ``(codes, scale)`` with ``codes`` of shape ``(N, K)`` (int8) and
    per-row ``scale`` of shape ``(N,)`` (float32).
    """
    N, K = int(weight.shape[0]), int(weight.shape[1])
    if weight.is_cuda:
        codes, scale = tp._C._quantize_int4_rowwise(weight, 1e-8)
        return codes, scale

    scale = weight.abs().amax(dim=-1).to(tp.float32) / 7.0
    scale = scale.clamp(min=1e-8)
    if weight.numel() >= (1 << 21):
        codes = (
            tp._C.quantize_affine(
                weight, [1, K], scale.unsqueeze(-1), None, tp.qint8, -8, 7
            )
            .to(tp.int8)
            .reshape(N, K)
        )
    else:
        codes = (weight.to(tp.float32) / scale.unsqueeze(-1)).round().clamp(-8, 7)
        codes = codes.to(tp.int8).reshape(N, K)
    return codes, scale


def _quantize_int4_weight_groupwise(
    weight: tp.Tensor, groupsize: int
) -> Tuple[tp.Tensor, tp.Tensor]:
    """Group-wise symmetric int4 quantization to signed codes in ``[-8, 7]``.

    Returns ``(codes, scales)`` where ``codes`` has shape ``(N, K)`` (int8) and
    ``scales`` has shape ``(N, K // groupsize)`` (float32).
    """
    N, K = int(weight.shape[0]), int(weight.shape[1])
    _validate_groupsize(K, groupsize)
    if groupsize == K:
        codes, scale = _quantize_int4_weight_signed(weight)
        return codes, scale.to(tp.float32).unsqueeze(-1)
    num_groups = K // groupsize
    wg = weight.reshape(N, num_groups, groupsize).to(tp.float32)
    scales = (wg.abs().amax(dim=-1) / 7.0).clamp(min=1e-8)
    codes = (wg / scales.unsqueeze(-1)).round().clamp(-8, 7).to(tp.int8)
    return codes.reshape(N, K).contiguous(), scales.contiguous()


def _int8_act_int4_weight_mm(
    flat_x: tp.Tensor, weight: tp.Tensor, groupsize: int
) -> tp.Tensor:
    """Compute quantized ``flat_x @ weight.T`` with per-token INT8 acts and groupwise INT4 weights."""
    N, K = int(weight.shape[0]), int(weight.shape[1])
    _validate_groupsize(K, groupsize)
    x_i8, x_scale = quantize_int8_rowwise(flat_x)
    if groupsize == K:
        w_codes, w_scale = _quantize_int4_weight_signed(weight)
        out = _int8_mm(x_i8, w_codes, x_scale, w_scale)
        return out.to(flat_x.dtype) if out.dtype != flat_x.dtype else out

    num_groups = K // groupsize
    w_codes, w_scales = _quantize_int4_weight_groupwise(weight, groupsize)
    if groupsize % 16 == 0 and num_groups <= 8:
        try:
            acc = None
            for g in range(num_groups):
                start = g * groupsize
                end = start + groupsize
                xg = x_i8[:, start:end].contiguous()
                wg = w_codes[:, start:end].contiguous()
                sg = w_scales[:, g].contiguous()
                part = _int8_mm(xg, wg, x_scale, sg)
                acc = part if acc is None else (acc + part)
            return acc.to(flat_x.dtype) if acc.dtype != flat_x.dtype else acc
        except RuntimeError:
            pass

    x_dq = x_i8.to(tp.float32) * x_scale.to(tp.float32).reshape(-1, 1)
    w_dq = (
        w_codes.reshape(N, num_groups, groupsize).to(tp.float32)
        * w_scales.unsqueeze(-1)
    ).reshape(N, K)
    out = x_dq @ w_dq.t()
    return out.to(flat_x.dtype) if out.dtype != flat_x.dtype else out


class _Int8DynActInt4WeightLinear(Function):
    """Straight-through estimator for 8da4w."""

    @staticmethod
    def forward(ctx, input, weight, bias, groupsize):
        flat = input.reshape(-1, input.shape[-1])
        out = _int8_act_int4_weight_mm(flat, weight, groupsize)
        if bias is not None:
            out = out + bias.to(out.dtype)
        ctx.save_for_backward(input, weight)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out.reshape(*input.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad_output):
        input, weight = ctx.saved_tensors
        go_2d = grad_output.reshape(-1, weight.shape[0])
        in_2d = input.reshape(-1, weight.shape[1])
        grad_weight = (go_2d.t() @ in_2d.to(go_2d.dtype)).to(weight.dtype)
        grad_input = grad_output @ weight.to(grad_output.dtype)
        grad_bias = (
            go_2d.sum(0).to(ctx.bias_dtype)
            if (ctx.has_bias and ctx.needs_input_grad[2])
            else None
        )
        return grad_input, grad_weight, grad_bias, None


class Int8DynActInt4WeightLinear(nn.Linear):
    """Linear module with int8 dynamic activations and group-wise int4 weights."""

    def __init__(self, *args, groupsize: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        if groupsize is None:
            groupsize = (
                128
                if (self.in_features >= 128 and self.in_features % 128 == 0)
                else self.in_features
            )
        self.groupsize = _validate_groupsize(self.in_features, groupsize)

    @tp.no_grad()
    def quantize_weight(self) -> Tuple[tp.Tensor, tp.Tensor]:
        """Return ``(int4_codes_as_int8, per_group_scales)`` for ``self.weight``."""
        return _quantize_int4_weight_groupwise(self.weight.detach(), self.groupsize)

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        return _Int8DynActInt4WeightLinear.apply(
            input, self.weight, self.bias, self.groupsize
        )


@register_quantize_module_handler(Int8DynamicActivationInt4WeightConfig)
def _int8_dyn_act_int4_transform(module, config):
    """Replace an ``nn.Linear`` module with an 8da4w linear."""
    groupsize = _validate_groupsize(module.in_features, config.groupsize)
    module.__class__ = Int8DynActInt4WeightLinear
    module.groupsize = groupsize
    return module
