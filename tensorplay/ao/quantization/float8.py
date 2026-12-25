"""FP8 weight-only and mixed-precision training built on native FP8 ops.

The native ``quantize_affine_float8`` / ``dequantize_affine_float8`` /
``choose_scale_float8`` primitives provide per-block absmax FP8 quantization
on CPU and CUDA.  This module wraps them into trainable linear modules:

* :class:`Float8WeightOnlyQuantizedTrainingLinear` quantizes the weight to
  FP8 row-wise on every forward and runs the matmul in the input precision
  (straight-through estimator keeps the full-precision weight trainable).
* :class:`Float8MixedPrecisionTrainingLinear` additionally quantizes the
  activation per-token on every forward, giving FP8 mixed-precision training
  semantics while the optimizer keeps a full-precision parameter.

Both expose the same ``float8_weight_only()`` and
``float8_dynamic_activation_float8_weight()`` config entry points, built
entirely on native quantization ops.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.autograd import Function

from tensorplay.ao.quantization.quantize_api import register_quantize_module_handler

__all__ = [
    "Float8WeightOnlyConfig",
    "Float8WeightOnlyInferenceConfig",
    "Float8DynamicActivationFloat8WeightConfig",
    "Float8DynamicActivationFloat8WeightInferenceConfig",
    "float8_weight_only",
    "float8_weight_only_inference",
    "float8_dynamic_activation_float8_weight",
    "float8_dynamic_activation_float8_weight_inference",
    "Float8WeightOnlyQuantizedTrainingLinear",
    "Float8WeightOnlyInferenceLinear",
    "Float8DynamicActivationInferenceLinear",
    "Float8MixedPrecisionTrainingLinear",
]


@dataclass
class Float8WeightOnlyConfig:
    """Configuration for FP8 weight-only quantization.

    Attributes:
        dtype: one of ``tp.float8_e4m3fn`` / ``tp.float8_e4m3fnuz`` /
            ``tp.float8_e5m2`` / ``tp.float8_e5m2fnuz``.
    """

    dtype: str = "float8_e4m3fn"


@dataclass
class Float8WeightOnlyInferenceConfig:
    """Configuration for FP8 weight-only inference.

    The weight is quantized once at conversion time and stored as FP8 codes
    plus per-row scales, saving memory; the forward dequantizes and runs a
    float GEMM.

    Attributes:
        dtype: FP8 format used for the stored weight.
        tensor_subclass: keep ``nn.Linear`` in place and store the weight as a
            composable :class:`Float8Tensor` parameter.
    """

    dtype: str = "float8_e4m3fn"
    tensor_subclass: bool = False


@dataclass
class Float8DynamicActivationFloat8WeightConfig:
    """Configuration for FP8 dynamic-activation / FP8-weight training.

    Attributes:
        dtype: FP8 format used for both activations and weights.
    """

    dtype: str = "float8_e4m3fn"


@dataclass
class Float8DynamicActivationFloat8WeightInferenceConfig:
    """Configuration for FP8 dynamic-activation / FP8-weight inference.

    The weight is quantized once at conversion time and stored as FP8 codes
    plus per-row scales; activations are quantized per token on every forward
    and dequantized before the GEMM.

    Attributes:
        dtype: FP8 format used for both activations and the stored weight.
        tensor_subclass: keep ``nn.Linear`` in place and store the weight as a
            composable :class:`Float8Tensor` parameter with dynamic activation
            quantization.
    """

    dtype: str = "float8_e4m3fn"
    tensor_subclass: bool = False


# Backwards-compatible aliases matching the workflow config names.
float8_weight_only = Float8WeightOnlyConfig
float8_weight_only_inference = Float8WeightOnlyInferenceConfig
float8_dynamic_activation_float8_weight = Float8DynamicActivationFloat8WeightConfig
float8_dynamic_activation_float8_weight_inference = Float8DynamicActivationFloat8WeightInferenceConfig


def _fp8_dtype(config_or_str) -> "tp.DType":
    name = getattr(config_or_str, "dtype", config_or_str)
    return getattr(tp, name if isinstance(name, str) else name.name)


def _quantize_fp8_rowwise(
    tensor: tp.Tensor, fp8_dtype: "tp.DType", eps: float = 1e-12
) -> Tuple[tp.Tensor, tp.Tensor]:
    """Absmax FP8 quantization with per-row scales.

    Returns ``(fp8_codes, scale)`` with ``scale`` of shape ``(M, 1)`` chosen so
    that ``tensor / scale`` saturates exactly at the FP8 format maximum.
    """
    flat = tensor.reshape(-1, tensor.shape[-1]) if tensor.dim() > 2 else tensor
    if flat.dim() != 2:
        raise ValueError("_quantize_fp8_rowwise expects a 2-D tensor")
    if (
        flat.device.type == "cuda"
        and fp8_dtype in (tp.float8_e4m3fn, tp.float8_e5m2)
        and hasattr(tp._C, "_quantize_fp8_rowwise")
    ):
        fp8_code = 1 if fp8_dtype == tp.float8_e5m2 else 0
        codes, scale = tp._C._quantize_fp8_rowwise(flat, fp8_code, float(eps))
        return codes.reshape(tensor.shape), scale.reshape(list(tensor.shape[:-1]) + [1])
    K = flat.shape[1]
    scale = tp._C.choose_scale_float8(flat, [1, K], fp8_dtype)
    scale = scale.clamp(min=eps)
    codes = tp._C.quantize_affine_float8(flat, scale, fp8_dtype)
    return codes.reshape(tensor.shape), scale.reshape(list(tensor.shape[:-1]) + [1])


def _dequantize_fp8(
    codes: tp.Tensor, scale: tp.Tensor, output_dtype: "tp.DType"
) -> tp.Tensor:
    # Converting fp8 codes to float is an exact per-element expansion; the
    # broadcast multiply by the block scale is ~10x cheaper than the fused
    # native dequantize path and produces identical values.
    return codes.to(output_dtype) * scale


def _can_use_native_fp8_mm(a_2d: tp.Tensor, b_2d: tp.Tensor, out_dtype) -> bool:
    if a_2d.device.type != "cuda" or b_2d.device.type != "cuda":
        return False
    if out_dtype not in (tp.bfloat16, tp.float16, tp.float32):
        return False
    M, K = int(a_2d.shape[0]), int(a_2d.shape[1])
    N = int(b_2d.shape[1])
    return M >= 1 and K > 0 and N > 0 and (K % 16 == 0) and (N % 16 == 0)


def _fp8_scaled_mm_2d(
    a_2d: tp.Tensor,
    b_rowmajor_nk: tp.Tensor,
    bias: Optional[tp.Tensor],
    fp8_a_dtype,
    out_dtype,
    fp8_b_dtype=None,
) -> Tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Quantize a_2d [M, K] and b [N, K] to FP8 and execute native _scaled_mm when eligible."""
    if fp8_b_dtype is None:
        fp8_b_dtype = fp8_a_dtype
    q_a, s_a = _quantize_fp8_rowwise(a_2d.contiguous(), fp8_a_dtype)
    q_b, s_b = _quantize_fp8_rowwise(b_rowmajor_nk.contiguous(), fp8_b_dtype)
    if (
        _can_use_native_fp8_mm(q_a, q_b.t(), out_dtype)
        and hasattr(tp._C, "_scaled_mm")
        and fp8_a_dtype in (tp.float8_e4m3fn, tp.float8_e5m2)
        and fp8_b_dtype in (tp.float8_e4m3fn, tp.float8_e5m2)
        and not (fp8_a_dtype == tp.float8_e5m2 and fp8_b_dtype == tp.float8_e5m2)
    ):
        try:
            res = tp._C._scaled_mm(
                q_a,
                q_b.t(),
                s_a.reshape(-1, 1).to(tp.float32),
                s_b.reshape(1, -1).to(tp.float32),
                bias.to(out_dtype) if (bias is not None and out_dtype in (tp.bfloat16, tp.float16)) else None,
                None,
                out_dtype,
                False,
            )
            out = res[0] if isinstance(res, (tuple, list)) else res
            if bias is not None and out_dtype not in (tp.bfloat16, tp.float16):
                out = out + bias.to(out_dtype)
            return out, q_b, s_b
        except (RuntimeError, ValueError):
            pass
    dq_a = _dequantize_fp8(q_a, s_a, out_dtype)
    dq_b = _dequantize_fp8(q_b, s_b, out_dtype)
    out = dq_a @ dq_b.t().contiguous()
    if bias is not None:
        out = out + bias.to(out_dtype)
    return out, q_b, s_b


def _fp8_weight_only_linear(
    input: tp.Tensor, weight: tp.Tensor, bias: Optional[tp.Tensor], fp8_dtype
) -> tp.Tensor:
    """Weight-only FP8 matmul with straight-through estimator."""
    q, scale = _quantize_fp8_rowwise(weight.detach(), fp8_dtype)
    if (
        input.device.type == "cuda"
        and input.dtype in (tp.bfloat16, tp.float16)
        and fp8_dtype == tp.float8_e4m3fn
        and hasattr(tp._C, "_weight_fp8_mm")
    ):
        flat = input.reshape(-1, input.shape[-1]).contiguous()
        if int(flat.shape[0]) <= 16:
            out = tp._C._weight_fp8_mm(flat, q, scale.reshape(-1).to(tp.float32))
            if bias is not None:
                out = out + bias.to(out.dtype)
            return out.reshape(*input.shape[:-1], weight.shape[0])
    dq = _dequantize_fp8(q, scale, input.dtype)
    out = input @ dq.T.contiguous()
    if bias is not None:
        out = out + bias
    return out


class _Float8WeightOnlyLinear(Function):
    @staticmethod
    def forward(ctx, input, weight, bias, fp8_dtype):
        q, scale = _quantize_fp8_rowwise(weight, fp8_dtype)
        ctx.save_for_backward(input, weight, q, scale)
        ctx.bias = bias is not None
        if (
            input.device.type == "cuda"
            and input.dtype in (tp.bfloat16, tp.float16)
            and fp8_dtype == tp.float8_e4m3fn
            and hasattr(tp._C, "_weight_fp8_mm")
        ):
            flat = input.reshape(-1, input.shape[-1]).contiguous()
            if int(flat.shape[0]) <= 16:
                out = tp._C._weight_fp8_mm(flat, q, scale.reshape(-1).to(tp.float32))
                if bias is not None:
                    out = out + bias.to(out.dtype)
                return out.reshape(*input.shape[:-1], weight.shape[0])
        dq = _dequantize_fp8(q, scale, input.dtype)
        out = input @ dq.T.contiguous()
        if bias is not None:
            out = out + bias
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, q, scale = ctx.saved_tensors
        dq = _dequantize_fp8(q, scale, grad_output.dtype)
        grad_input = grad_output @ dq
        grad_weight = grad_output.reshape(-1, weight.shape[0]).T @ input.reshape(
            -1, weight.shape[1]
        )
        grad_bias = grad_output.reshape(-1, weight.shape[0]).sum(0) if ctx.bias else None
        return grad_input, grad_weight, grad_bias, None


class _Float8MixedPrecisionLinear(Function):
    @staticmethod
    def forward(ctx, input, weight, bias, fp8_dtype):
        lead = tuple(input.shape[:-1])
        flat = input.reshape(-1, input.shape[-1])
        out_2d, q_w, s_w = _fp8_scaled_mm_2d(flat, weight, bias, fp8_dtype, input.dtype)
        ctx.save_for_backward(input, weight, q_w, s_w)
        ctx.bias = bias is not None
        ctx.fp8_dtype = fp8_dtype
        return out_2d.reshape(*lead, weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, q_w, s_w = ctx.saved_tensors
        lead = tuple(grad_output.shape[:-1])
        N, K = int(weight.shape[0]), int(weight.shape[1])
        go_2d = grad_output.reshape(-1, N)
        in_2d = input.reshape(-1, K)
        bwd_fp8 = tp.float8_e5m2 if ctx.fp8_dtype == tp.float8_e4m3fn else ctx.fp8_dtype

        # dX = dY (e5m2) @ W (e4m3)
        w_col = _dequantize_fp8(q_w, s_w, grad_output.dtype)
        if (
            grad_output.device.type == "cuda"
            and grad_output.dtype in (tp.bfloat16, tp.float16)
            and N % 16 == 0
            and K % 16 == 0
            and int(go_2d.shape[0]) >= 16
            and hasattr(tp._C, "_scaled_mm")
        ):
            gi_2d, _, _ = _fp8_scaled_mm_2d(
                go_2d,
                w_col.t().contiguous(),
                None,
                bwd_fp8,
                grad_output.dtype,
                fp8_b_dtype=tp.float8_e4m3fn,
            )
            grad_input = gi_2d.reshape(*lead, K)
        else:
            grad_input = (go_2d @ w_col).reshape(*lead, K)

        # dW = dY^T (e5m2) @ X (e4m3)
        if (
            grad_output.device.type == "cuda"
            and grad_output.dtype in (tp.bfloat16, tp.float16)
            and int(go_2d.shape[0]) % 16 == 0
            and K % 16 == 0
            and N >= 16
            and hasattr(tp._C, "_scaled_mm")
        ):
            grad_weight, _, _ = _fp8_scaled_mm_2d(
                go_2d.t().contiguous(),
                in_2d.t().contiguous(),
                None,
                bwd_fp8,
                weight.dtype,
                fp8_b_dtype=tp.float8_e4m3fn,
            )
        else:
            grad_weight = (go_2d.t() @ in_2d).to(weight.dtype)

        grad_bias = go_2d.sum(0) if ctx.bias else None
        return grad_input, grad_weight, grad_bias, None


class Float8WeightOnlyQuantizedTrainingLinear(nn.Linear):
    """Linear module with FP8 weight-only quantization on every forward."""

    def __init__(self, *args, dtype: str = "float8_e4m3fn", **kwargs):
        super().__init__(*args, **kwargs)
        self.fp8_dtype = dtype

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        return _Float8WeightOnlyLinear.apply(
            input, self.weight, self.bias, _fp8_dtype(self.fp8_dtype)
        )


class Float8MixedPrecisionTrainingLinear(nn.Linear):
    """Linear module with FP8 dynamic-activation / FP8-weight training."""

    def __init__(self, *args, dtype: str = "float8_e4m3fn", **kwargs):
        super().__init__(*args, **kwargs)
        self.fp8_dtype = dtype

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        return _Float8MixedPrecisionLinear.apply(
            input, self.weight, self.bias, _fp8_dtype(self.fp8_dtype)
        )


@register_quantize_module_handler(Float8WeightOnlyConfig)
def _float8_weight_only_transform(module, config):
    """Replace matching ``nn.Linear`` modules with FP8 weight-only linear."""
    module.__class__ = Float8WeightOnlyQuantizedTrainingLinear
    module.fp8_dtype = config.dtype
    return module


@register_quantize_module_handler(Float8DynamicActivationFloat8WeightConfig)
def _float8_mixed_precision_transform(module, config):
    """Replace matching ``nn.Linear`` modules with FP8 mixed-precision linear."""
    module.__class__ = Float8MixedPrecisionTrainingLinear
    module.fp8_dtype = config.dtype
    return module


class Float8WeightOnlyInferenceLinear(nn.Module):
    """Inference linear with a stored FP8 weight and per-row scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: str = "float8_e4m3fn",
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fp8_dtype = dtype
        self.register_buffer(
            "weight", tp.zeros((out_features, in_features), dtype=_fp8_dtype(dtype))
        )
        self.register_buffer(
            "scale", tp.zeros((out_features, 1), dtype=tp.float32)
        )
        if bias:
            self.register_buffer("bias", tp.zeros(out_features, dtype=tp.float32))
        else:
            self.bias = None

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        dq = _dequantize_fp8(self.weight, self.scale, input.dtype)
        out = input @ dq.T.contiguous()
        if self.bias is not None:
            out = out + self.bias
        return out

    @classmethod
    def from_float(
        cls, linear: nn.Linear, dtype: str = "float8_e4m3fn"
    ) -> "Float8WeightOnlyInferenceLinear":
        """Build an FP8 weight-only inference linear from a float linear."""
        if linear.bias is not None and linear.bias.dim() != 1:
            raise ValueError("float8 weight-only requires a 1-D bias or no bias")
        codes, scale = _quantize_fp8_rowwise(linear.weight.detach(), _fp8_dtype(dtype))
        mod = cls(
            linear.in_features,
            linear.out_features,
            dtype=dtype,
            bias=linear.bias is not None,
        )
        mod.weight = codes
        mod.scale = scale
        if linear.bias is not None:
            mod.bias = linear.bias.detach()
        return mod


@register_quantize_module_handler(Float8WeightOnlyInferenceConfig)
def _float8_weight_only_inference_transform(module, config):
    """Replace matching ``nn.Linear`` modules with FP8 weight-only inference."""
    if getattr(config, "tensor_subclass", False):
        from tensorplay.ao.quantization.quantized_weight import Float8Tensor

        module.weight = Float8Tensor.from_float(
            module.weight.detach(), dtype=config.dtype, dynamic_activation=False
        )
        return module
    return Float8WeightOnlyInferenceLinear.from_float(module, config.dtype)


class Float8DynamicActivationInferenceLinear(nn.Module):
    """Inference linear with FP8 dynamic activations and stored FP8 weight."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: str = "float8_e4m3fn",
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fp8_dtype = dtype
        self.register_buffer(
            "weight", tp.zeros((out_features, in_features), dtype=_fp8_dtype(dtype))
        )
        self.register_buffer(
            "scale", tp.zeros((out_features, 1), dtype=tp.float32)
        )
        if bias:
            self.register_buffer("bias", tp.zeros(out_features, dtype=tp.float32))
        else:
            self.bias = None

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        batch_dims = input.shape[:-1]
        flat = input.reshape(-1, input.shape[-1])
        q_a, s_a = _quantize_fp8_rowwise(flat, _fp8_dtype(self.fp8_dtype))
        dq_a = _dequantize_fp8(q_a, s_a, input.dtype).reshape(input.shape)
        dq_w = _dequantize_fp8(self.weight, self.scale, input.dtype)
        out = dq_a @ dq_w.T.contiguous()
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*batch_dims, self.out_features)

    @classmethod
    def from_float(
        cls, linear: nn.Linear, dtype: str = "float8_e4m3fn"
    ) -> "Float8DynamicActivationInferenceLinear":
        """Build an FP8 dynamic-activation inference linear from a float linear."""
        if linear.bias is not None and linear.bias.dim() != 1:
            raise ValueError("float8 dynamic activation requires a 1-D bias or no bias")
        codes, scale = _quantize_fp8_rowwise(linear.weight.detach(), _fp8_dtype(dtype))
        mod = cls(
            linear.in_features,
            linear.out_features,
            dtype=dtype,
            bias=linear.bias is not None,
        )
        mod.weight = codes
        mod.scale = scale
        if linear.bias is not None:
            mod.bias = linear.bias.detach()
        return mod


@register_quantize_module_handler(Float8DynamicActivationFloat8WeightInferenceConfig)
def _float8_dynamic_inference_transform(module, config):
    """Replace matching ``nn.Linear`` modules with FP8 dynamic inference."""
    if getattr(config, "tensor_subclass", False):
        from tensorplay.ao.quantization.quantized_weight import Float8Tensor

        module.weight = Float8Tensor.from_float(
            module.weight.detach(), dtype=config.dtype, dynamic_activation=True
        )
        return module
    return Float8DynamicActivationInferenceLinear.from_float(module, config.dtype)

