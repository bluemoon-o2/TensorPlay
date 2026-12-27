"""FP8 training and inference linear modules built on native FP8 ops.

Provides:

* Production FP8 training via :class:`Float8LinearConfig`,
  :class:`Float8Linear`, :func:`convert_to_float8_training`, and
  :func:`sync_float8_amax_and_scale_history` supporting dynamic tensor-wise,
  dynamic row-wise, and delayed tensor-wise scaling over native
  ``F.scaled_mm`` / ``_scaled_mm`` kernels.
* Lightweight straight-through training modules
  :class:`Float8WeightOnlyQuantizedTrainingLinear` and
  :class:`Float8MixedPrecisionTrainingLinear`.
* Native-dispatched FP8 inference modules
  :class:`Float8WeightOnlyInferenceLinear` (``_weight_fp8_mm`` on CUDA) and
  :class:`Float8DynamicActivationInferenceLinear` (``_scaled_mm`` on CUDA).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.autograd import Function
from tensorplay.nn import functional as F

from tensorplay.ao.quantization.quantize_api import register_quantize_module_handler

__all__ = [
    "ScalingType",
    "ScalingGranularity",
    "Float8LinearConfig",
    "Float8Linear",
    "convert_to_float8_training",
    "sync_float8_amax_and_scale_history",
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

_FP8_EPS = 1e-12
_FP8_MAX_TABLE = {
    tp.float8_e4m3fn: 448.0,
    tp.float8_e5m2: 57344.0,
    tp.float8_e4m3fnuz: 240.0,
    tp.float8_e5m2fnuz: 57344.0,
}
_NATIVE_SCALED_MM_FP8_DTYPES = (tp.float8_e4m3fn, tp.float8_e5m2)


class ScalingType(str, Enum):
    """Scaling strategy for FP8 training operands."""

    DYNAMIC = "dynamic"
    DELAYED = "delayed"


class ScalingGranularity(str, Enum):
    """Granularity of FP8 scaling factors."""

    TENSORWISE = "tensorwise"
    ROWWISE = "rowwise"


@dataclass
class Float8LinearConfig:
    """Configuration for production Float8 linear training.

    Attributes:
        recipe_name: optional preset name (``"tensorwise"``, ``"rowwise"``,
            ``"delayed"``, or ``"rowwise_with_gw_hp"``).
        scaling_type: ``ScalingType.DYNAMIC`` (``"dynamic"``) or
            ``ScalingType.DELAYED`` (``"delayed"``).
        scaling_granularity: ``ScalingGranularity.TENSORWISE``
            (``"tensorwise"``) or ``ScalingGranularity.ROWWISE``
            (``"rowwise"``).
        use_fast_accum: enable fast FP8 tensor-core accumulation in the
            forward GEMM (default ``True``).
        use_fast_accum_bwd: enable fast FP8 tensor-core accumulation in the
            backward GEMMs (default ``False`` to preserve gradient precision).
        amax_history_len: ring-buffer length for delayed scaling history.
        amax_compute_algo: reduction over ``amax_history`` for delayed scaling
            (``"max"`` or ``"most_recent"``).
        margin: power-of-two scaling margin for delayed scaling.
        enable_fsdp_float8_all_gather: enable FP8 weight casting prior to FSDP
            parameter all-gather when supported.
        pad_inner_dim: zero-pad dimensions not divisible by 16 for FP8
            tensor-core alignment.
        fp8_dtype_fwd: FP8 dtype name for forward activations and weights.
        fp8_dtype_bwd: FP8 dtype name for backward output gradients.
        grad_weight_hp: compute ``dW`` in high precision instead of FP8.
    """

    recipe_name: Optional[str] = None
    scaling_type: Optional[Union[ScalingType, str]] = None
    scaling_granularity: Optional[Union[ScalingGranularity, str]] = None
    use_fast_accum: bool = True
    use_fast_accum_bwd: bool = False
    amax_history_len: int = 16
    amax_compute_algo: str = "max"
    margin: int = 0
    enable_fsdp_float8_all_gather: bool = False
    pad_inner_dim: bool = False
    fp8_dtype_fwd: str = "float8_e4m3fn"
    fp8_dtype_bwd: str = "float8_e5m2"
    grad_weight_hp: bool = False

    def __post_init__(self) -> None:
        default_st = ScalingType.DYNAMIC
        default_sg = ScalingGranularity.TENSORWISE
        if self.recipe_name is not None:
            recipe = str(self.recipe_name).lower()
            if recipe == "tensorwise":
                default_st = ScalingType.DYNAMIC
                default_sg = ScalingGranularity.TENSORWISE
            elif recipe == "rowwise":
                default_st = ScalingType.DYNAMIC
                default_sg = ScalingGranularity.ROWWISE
            elif recipe == "rowwise_with_gw_hp":
                default_st = ScalingType.DYNAMIC
                default_sg = ScalingGranularity.ROWWISE
                self.grad_weight_hp = True
            elif recipe == "delayed":
                default_st = ScalingType.DELAYED
                default_sg = ScalingGranularity.TENSORWISE
            else:
                raise ValueError(
                    f"Unknown Float8LinearConfig recipe_name={self.recipe_name!r}; "
                    "expected 'tensorwise', 'rowwise', 'delayed', or 'rowwise_with_gw_hp'"
                )
            self.recipe_name = recipe

        if self.scaling_type is None:
            self.scaling_type = default_st
        elif isinstance(self.scaling_type, str):
            self.scaling_type = ScalingType(self.scaling_type.lower())
        elif not isinstance(self.scaling_type, ScalingType):
            raise TypeError(
                f"scaling_type must be ScalingType or str, got {type(self.scaling_type).__name__}"
            )

        if self.scaling_granularity is None:
            self.scaling_granularity = default_sg
        elif isinstance(self.scaling_granularity, str):
            self.scaling_granularity = ScalingGranularity(self.scaling_granularity.lower())
        elif not isinstance(self.scaling_granularity, ScalingGranularity):
            raise TypeError(
                "scaling_granularity must be ScalingGranularity or str, got "
                f"{type(self.scaling_granularity).__name__}"
            )

        if (
            self.scaling_type is ScalingType.DELAYED
            and self.scaling_granularity is ScalingGranularity.ROWWISE
        ):
            raise ValueError(
                "Float8LinearConfig does not support delayed scaling with rowwise granularity"
            )
        if int(self.amax_history_len) < 1:
            raise ValueError(
                f"amax_history_len must be >= 1, got {self.amax_history_len}"
            )
        self.amax_history_len = int(self.amax_history_len)
        if self.amax_compute_algo not in ("max", "most_recent"):
            raise ValueError(
                f"amax_compute_algo must be 'max' or 'most_recent', got {self.amax_compute_algo!r}"
            )
        fwd_dt = _fp8_dtype(self.fp8_dtype_fwd)
        bwd_dt = _fp8_dtype(self.fp8_dtype_bwd)
        if fwd_dt not in _FP8_MAX_TABLE or bwd_dt not in _FP8_MAX_TABLE:
            raise ValueError("fp8_dtype_fwd and fp8_dtype_bwd must be valid FP8 dtypes")
        if fwd_dt == tp.float8_e5m2 and bwd_dt == tp.float8_e5m2:
            raise ValueError(
                "fp8_dtype_fwd and fp8_dtype_bwd cannot both be float8_e5m2"
            )

    @classmethod
    def from_recipe_name(cls, recipe_name: str, **kwargs) -> "Float8LinearConfig":
        """Construct a :class:`Float8LinearConfig` from a named recipe."""
        return cls(recipe_name=recipe_name, **kwargs)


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
    plus per-row scales, saving memory; on CUDA half/bfloat16 inputs dispatch
    directly to the native ``_weight_fp8_mm`` kernel.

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
        dtype: FP8 format used for activations and weights.
        use_fast_accum: enable fast accumulation in the forward FP8 GEMM.
    """

    dtype: str = "float8_e4m3fn"
    use_fast_accum: bool = False


@dataclass
class Float8DynamicActivationFloat8WeightInferenceConfig:
    """Configuration for FP8 dynamic-activation / FP8-weight inference.

    The weight is quantized once at conversion time and stored as FP8 codes
    plus per-row scales; activations are quantized per token on every forward
    and multiplied via native ``_scaled_mm`` on CUDA when eligible.

    Attributes:
        dtype: FP8 format used for both activations and the stored weight.
        tensor_subclass: keep ``nn.Linear`` in place and store the weight as a
            composable :class:`Float8Tensor` parameter with dynamic activation
            quantization.
    """

    dtype: str = "float8_e4m3fn"
    tensor_subclass: bool = False


float8_weight_only = Float8WeightOnlyConfig
float8_weight_only_inference = Float8WeightOnlyInferenceConfig
float8_dynamic_activation_float8_weight = Float8DynamicActivationFloat8WeightConfig
float8_dynamic_activation_float8_weight_inference = (
    Float8DynamicActivationFloat8WeightInferenceConfig
)


def _fp8_dtype(config_or_str) -> "tp.DType":
    name = getattr(config_or_str, "dtype", config_or_str)
    return getattr(tp, name if isinstance(name, str) else name.name)


def _fp8_max(fp8_dtype: "tp.DType") -> float:
    return float(_FP8_MAX_TABLE[fp8_dtype])


def _pad_2d(t: tp.Tensor, pad_rows: int = 0, pad_cols: int = 0) -> tp.Tensor:
    if pad_rows == 0 and pad_cols == 0:
        return t
    return F.pad(t, (0, pad_cols, 0, pad_rows))


def _align16_pad(size: int) -> int:
    return (16 - (int(size) % 16)) % 16


def _tensorwise_scale(
    tensor: tp.Tensor, fp8_dtype: "tp.DType", eps: float = _FP8_EPS
) -> tp.Tensor:
    """Compute a 1-element FP32 tensor-wise decoding scale ``amax / fp8_max``."""
    amax = tensor.detach().abs().amax().to(tp.float32)
    return (amax / _fp8_max(fp8_dtype)).clamp(min=eps).reshape(1)


def _cast_to_fp8_with_scale(
    tensor: tp.Tensor, scale: tp.Tensor, fp8_dtype: "tp.DType"
) -> tp.Tensor:
    """Quantize ``tensor`` to ``fp8_dtype`` using decoding scale ``scale``."""
    fp8_max = _fp8_max(fp8_dtype)
    inv_scale = (1.0 / scale.to(tp.float32)).reshape(())
    scaled = (tensor.to(tp.float32) * inv_scale).clamp(-fp8_max, fp8_max)
    return scaled.to(fp8_dtype)


def _quantize_fp8_rowwise(
    tensor: tp.Tensor, fp8_dtype: "tp.DType", eps: float = _FP8_EPS
) -> Tuple[tp.Tensor, tp.Tensor]:
    """Absmax FP8 quantization with per-row scales.

    Returns ``(fp8_codes, scale)`` with ``scale`` of shape ``(..., 1)`` chosen
    so that ``tensor / scale`` saturates at the FP8 format maximum.
    """
    flat = tensor.reshape(-1, tensor.shape[-1]) if tensor.dim() > 2 else tensor
    if flat.dim() != 2:
        raise ValueError("_quantize_fp8_rowwise expects a 2-D tensor")
    if (
        flat.device.type == "cuda"
        and fp8_dtype in _NATIVE_SCALED_MM_FP8_DTYPES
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
    return codes.to(output_dtype) * scale.to(output_dtype)


def _run_scaled_mm(
    q_a: tp.Tensor,
    q_b: tp.Tensor,
    scale_a: tp.Tensor,
    scale_b: tp.Tensor,
    bias: Optional[tp.Tensor],
    out_dtype: "tp.DType",
    use_fast_accum: bool,
    is_rowwise: bool,
) -> tp.Tensor:
    """Execute ``(q_a * scale_a) @ (q_b * scale_b) + bias`` via ``F.scaled_mm``.

    Dispatches to native CUDA ``_scaled_mm`` for E4M3/E5M2 operands (excluding
    E5M2 x E5M2) and falls back cleanly on CPU or non-standard FP8 variants.
    """
    M = int(q_a.shape[0])
    N = int(q_b.shape[1])
    sa = scale_a.to(tp.float32)
    sb = scale_b.to(tp.float32)
    if is_rowwise:
        sa = sa.reshape(M, 1).contiguous()
        sb = sb.reshape(1, N).contiguous()
        recipe = "rowwise"
    else:
        sa = sa.reshape(1).contiguous()
        sb = sb.reshape(1).contiguous()
        recipe = "tensorwise"

    can_scaled_mm = (
        q_a.dtype in _NATIVE_SCALED_MM_FP8_DTYPES
        and q_b.dtype in _NATIVE_SCALED_MM_FP8_DTYPES
        and not (q_a.dtype == tp.float8_e5m2 and q_b.dtype == tp.float8_e5m2)
        and out_dtype in (tp.bfloat16, tp.float16, tp.float32)
    )
    if can_scaled_mm:
        is_cuda = q_a.device.type == "cuda"
        # Native CUDA _scaled_mm fuses bias only for half/bfloat16 outputs;
        # for float32 outputs, add bias after the scaled matmul so the native
        # kernel is still taken.
        fused_bias = (
            bias.to(out_dtype)
            if (bias is not None and out_dtype in (tp.bfloat16, tp.float16))
            else None
        )
        out = F.scaled_mm(
            q_a,
            q_b,
            sa,
            recipe,
            sb,
            recipe,
            bias=fused_bias,
            output_dtype=out_dtype,
            use_fast_accum=bool(use_fast_accum) if is_cuda else False,
        )
        if bias is not None and fused_bias is None:
            out = out + bias.to(out_dtype)
        return out

    dq_a = q_a.to(tp.float32) * (sa if is_rowwise else sa.reshape(()))
    dq_b = q_b.to(tp.float32) * (sb if is_rowwise else sb.reshape(()))
    out = (dq_a @ dq_b).to(out_dtype)
    if bias is not None:
        out = out + bias.to(out_dtype)
    return out


class _Float8LinearFunction(Function):
    """Autograd function for :class:`Float8Linear` across all three GEMMs."""

    @staticmethod
    def forward(ctx, input, weight, bias, module):
        cfg: Float8LinearConfig = module.config
        lead = tuple(input.shape[:-1])
        N, K = int(weight.shape[0]), int(weight.shape[1])
        in_2d = input.reshape(-1, K)
        M = int(in_2d.shape[0])
        out_dtype = input.dtype
        fp8_fwd = _fp8_dtype(cfg.fp8_dtype_fwd)
        fp8_bwd = _fp8_dtype(cfg.fp8_dtype_bwd)
        if fp8_fwd == tp.float8_e5m2 and fp8_bwd == tp.float8_e5m2:
            fp8_bwd = tp.float8_e4m3fn

        ctx.module = module
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.weight_dtype = weight.dtype
        ctx.fp8_fwd = fp8_fwd
        ctx.fp8_bwd = fp8_bwd
        ctx.lead = lead
        ctx.shape_nk = (N, K)

        if M == 0:
            ctx.empty_batch = True
            ctx.save_for_backward(in_2d, weight)
            return tp.empty((*lead, N), dtype=out_dtype, device=input.device)
        ctx.empty_batch = False

        pad_k = _align16_pad(K) if cfg.pad_inner_dim else 0
        pad_n = _align16_pad(N) if cfg.pad_inner_dim else 0
        in_pad = _pad_2d(in_2d, 0, pad_k)
        w_pad = _pad_2d(weight, pad_n, pad_k)

        if cfg.scaling_granularity is ScalingGranularity.TENSORWISE:
            if cfg.scaling_type is ScalingType.DELAYED:
                fp8_max_fwd = _fp8_max(fp8_fwd)
                cur_amax_x = in_2d.detach().abs().amax().to(tp.float32)
                cur_amax_w = weight.detach().abs().amax().to(tp.float32)
                s_x = module._record_delayed_amax("x", cur_amax_x, fp8_max_fwd)
                s_w = module._record_delayed_amax("w", cur_amax_w, fp8_max_fwd)
            else:
                s_x = _tensorwise_scale(in_2d, fp8_fwd)
                s_w = _tensorwise_scale(weight, fp8_fwd)

            q_x = _cast_to_fp8_with_scale(in_pad, s_x, fp8_fwd).contiguous()
            q_w = _cast_to_fp8_with_scale(w_pad, s_w, fp8_fwd).contiguous()

            out_2d = _run_scaled_mm(
                q_x,
                q_w.t(),
                s_x,
                s_w,
                bias=bias if pad_n == 0 else None,
                out_dtype=out_dtype,
                use_fast_accum=cfg.use_fast_accum,
                is_rowwise=False,
            )
            if pad_n > 0:
                out_2d = out_2d[:, :N]
                if bias is not None:
                    out_2d = out_2d + bias.to(out_dtype)

            # Reuse quantized FP8 buffers directly in backward (zero dequant/requant).
            q_x_save = q_x[:, :K].contiguous() if pad_k > 0 else q_x
            q_w_save = q_w[:N, :K].contiguous() if (pad_n > 0 or pad_k > 0) else q_w
            s_x_save = s_x.detach().clone()
            s_w_save = s_w.detach().clone()
            if cfg.grad_weight_hp:
                ctx.save_for_backward(q_x_save, s_x_save, q_w_save, s_w_save, in_2d)
            else:
                ctx.save_for_backward(q_x_save, s_x_save, q_w_save, s_w_save)
            return out_2d.reshape(*lead, N)

        # Row-wise dynamic scaling
        q_x, s_x = _quantize_fp8_rowwise(in_pad.contiguous(), fp8_fwd)
        q_w, s_w = _quantize_fp8_rowwise(w_pad.contiguous(), fp8_fwd)
        out_2d = _run_scaled_mm(
            q_x,
            q_w.t(),
            s_x,
            s_w.reshape(1, -1),
            bias=bias if pad_n == 0 else None,
            out_dtype=out_dtype,
            use_fast_accum=cfg.use_fast_accum,
            is_rowwise=True,
        )
        if pad_n > 0:
            out_2d = out_2d[:, :N]
            if bias is not None:
                out_2d = out_2d + bias.to(out_dtype)
        # Save full-precision inputs/weights for row-wise backward quantization
        # along the transposed contraction axes (avoids double quantization).
        ctx.save_for_backward(in_2d, weight)
        return out_2d.reshape(*lead, N)

    @staticmethod
    def backward(ctx, grad_output):
        module = ctx.module
        cfg: Float8LinearConfig = module.config
        N, K = ctx.shape_nk
        lead = tuple(grad_output.shape[:-1])
        go_2d = grad_output.reshape(-1, N)
        M = int(go_2d.shape[0])

        if ctx.empty_batch or M == 0:
            grad_input = (
                tp.zeros((*lead, K), dtype=grad_output.dtype, device=grad_output.device)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_weight = (
                tp.zeros((N, K), dtype=ctx.weight_dtype, device=grad_output.device)
                if ctx.needs_input_grad[1]
                else None
            )
            grad_bias = (
                tp.zeros((N,), dtype=ctx.bias_dtype, device=grad_output.device)
                if (ctx.has_bias and ctx.needs_input_grad[2])
                else None
            )
            return grad_input, grad_weight, grad_bias, None

        fp8_fwd = ctx.fp8_fwd
        fp8_bwd = ctx.fp8_bwd
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(ctx.has_bias and ctx.needs_input_grad[2])
        grad_input = None
        grad_weight = None
        grad_bias = go_2d.sum(0).to(ctx.bias_dtype) if need_db else None

        if cfg.scaling_granularity is ScalingGranularity.TENSORWISE:
            if cfg.grad_weight_hp:
                q_x, s_x, q_w, s_w, in_2d = ctx.saved_tensors
            else:
                q_x, s_x, q_w, s_w = ctx.saved_tensors
                in_2d = None

            if need_dx or (need_dw and not cfg.grad_weight_hp):
                if cfg.scaling_type is ScalingType.DELAYED:
                    cur_amax_dy = go_2d.detach().abs().amax().to(tp.float32)
                    s_dy = module._record_delayed_amax(
                        "d_y", cur_amax_dy, _fp8_max(fp8_bwd)
                    )
                else:
                    s_dy = _tensorwise_scale(go_2d, fp8_bwd)
                q_dy = _cast_to_fp8_with_scale(go_2d, s_dy, fp8_bwd).contiguous()
            else:
                q_dy = None
                s_dy = None

            if need_dx:
                # dX = dY (E5M2) @ W (E4M3), reusing forward q_w and s_w directly.
                pad_n = _align16_pad(N) if cfg.pad_inner_dim else 0
                pad_k = _align16_pad(K) if cfg.pad_inner_dim else 0
                q_dy_dx = _pad_2d(q_dy, 0, pad_n)
                q_w_dx = _pad_2d(q_w, pad_n, pad_k)
                gi_2d = _run_scaled_mm(
                    q_dy_dx,
                    q_w_dx,
                    s_dy,
                    s_w,
                    bias=None,
                    out_dtype=grad_output.dtype,
                    use_fast_accum=cfg.use_fast_accum_bwd,
                    is_rowwise=False,
                )
                if pad_k > 0:
                    gi_2d = gi_2d[:, :K]
                grad_input = gi_2d.reshape(*lead, K)

            if need_dw:
                if cfg.grad_weight_hp:
                    grad_weight = (go_2d.t() @ in_2d.to(go_2d.dtype)).to(
                        ctx.weight_dtype
                    )
                else:
                    # dW = dY^T (E5M2) @ X (E4M3), reusing q_dy and forward q_x directly.
                    pad_m = _align16_pad(M) if cfg.pad_inner_dim else 0
                    pad_k = _align16_pad(K) if cfg.pad_inner_dim else 0
                    q_dy_dw = _pad_2d(q_dy, pad_m, 0).t().contiguous()
                    q_x_dw = _pad_2d(q_x, pad_m, pad_k)
                    gw_2d = _run_scaled_mm(
                        q_dy_dw,
                        q_x_dw,
                        s_dy,
                        s_x,
                        bias=None,
                        out_dtype=ctx.weight_dtype,
                        use_fast_accum=cfg.use_fast_accum_bwd,
                        is_rowwise=False,
                    )
                    if pad_k > 0:
                        gw_2d = gw_2d[:, :K]
                    grad_weight = gw_2d
            return grad_input, grad_weight, grad_bias, None

        # Row-wise dynamic backward
        in_2d, weight = ctx.saved_tensors
        if need_dx:
            pad_n = _align16_pad(N) if cfg.pad_inner_dim else 0
            pad_k = _align16_pad(K) if cfg.pad_inner_dim else 0
            go_pad = _pad_2d(go_2d, 0, pad_n)
            wt_pad = _pad_2d(weight.t().contiguous(), pad_k, pad_n)
            q_dy, s_dy = _quantize_fp8_rowwise(go_pad.contiguous(), fp8_bwd)
            q_wt, s_wt = _quantize_fp8_rowwise(wt_pad.contiguous(), fp8_fwd)
            gi_2d = _run_scaled_mm(
                q_dy,
                q_wt.t(),
                s_dy,
                s_wt.reshape(1, -1),
                bias=None,
                out_dtype=grad_output.dtype,
                use_fast_accum=cfg.use_fast_accum_bwd,
                is_rowwise=True,
            )
            if pad_k > 0:
                gi_2d = gi_2d[:, :K]
            grad_input = gi_2d.reshape(*lead, K)

        if need_dw:
            if cfg.grad_weight_hp:
                grad_weight = (go_2d.t() @ in_2d.to(go_2d.dtype)).to(ctx.weight_dtype)
            else:
                pad_m = _align16_pad(M) if cfg.pad_inner_dim else 0
                pad_k = _align16_pad(K) if cfg.pad_inner_dim else 0
                dyt_pad = _pad_2d(go_2d.t().contiguous(), 0, pad_m)
                xt_pad = _pad_2d(in_2d.t().contiguous(), pad_k, pad_m)
                q_dyt, s_dyt = _quantize_fp8_rowwise(dyt_pad.contiguous(), fp8_bwd)
                q_xt, s_xt = _quantize_fp8_rowwise(xt_pad.contiguous(), fp8_fwd)
                gw_2d = _run_scaled_mm(
                    q_dyt,
                    q_xt.t(),
                    s_dyt,
                    s_xt.reshape(1, -1),
                    bias=None,
                    out_dtype=ctx.weight_dtype,
                    use_fast_accum=cfg.use_fast_accum_bwd,
                    is_rowwise=True,
                )
                if pad_k > 0:
                    gw_2d = gw_2d[:, :K]
                grad_weight = gw_2d

        return grad_input, grad_weight, grad_bias, None


class Float8Linear(nn.Linear):
    """Production Float8 trainable linear layer.

    Supports dynamic tensor-wise, dynamic row-wise, and delayed tensor-wise
    FP8 scaling across forward (``X @ W^T``) and backward (``dY @ W``,
    ``dY^T @ X``) GEMMs using native ``F.scaled_mm`` / ``_scaled_mm`` kernels.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        config: Optional[Float8LinearConfig] = None,
    ):
        super().__init__(
            in_features, out_features, bias=bias, device=device, dtype=dtype
        )
        self.config: Float8LinearConfig = (
            config if config is not None else Float8LinearConfig()
        )
        self._amax_recorded_x: bool = False
        self._amax_recorded_w: bool = False
        self._amax_recorded_d_y: bool = False
        self._amax_dirty_x: bool = False
        self._amax_dirty_w: bool = False
        self._amax_dirty_d_y: bool = False

        if self.config.scaling_type is ScalingType.DELAYED:
            hist_len = self.config.amax_history_len
            dev = self.weight.device
            self.register_buffer(
                "fp8_amax_history_x", tp.zeros(hist_len, dtype=tp.float32, device=dev)
            )
            self.register_buffer(
                "fp8_scale_x", tp.ones(1, dtype=tp.float32, device=dev)
            )
            self.register_buffer(
                "fp8_amax_history_w", tp.zeros(hist_len, dtype=tp.float32, device=dev)
            )
            self.register_buffer(
                "fp8_scale_w", tp.ones(1, dtype=tp.float32, device=dev)
            )
            self.register_buffer(
                "fp8_amax_history_d_y",
                tp.zeros(hist_len, dtype=tp.float32, device=dev),
            )
            self.register_buffer(
                "fp8_scale_d_y", tp.ones(1, dtype=tp.float32, device=dev)
            )
        else:
            self.register_buffer("fp8_amax_history_x", None)
            self.register_buffer("fp8_scale_x", None)
            self.register_buffer("fp8_amax_history_w", None)
            self.register_buffer("fp8_scale_w", None)
            self.register_buffer("fp8_amax_history_d_y", None)
            self.register_buffer("fp8_scale_d_y", None)

    @tp.no_grad()
    def _record_delayed_amax(
        self, which: str, cur_amax: tp.Tensor, fp8_max: float
    ) -> tp.Tensor:
        """Record ``cur_amax`` into the on-device ring buffer and return scale."""
        hist: tp.Tensor = getattr(self, f"fp8_amax_history_{which}")
        scale: tp.Tensor = getattr(self, f"fp8_scale_{which}")
        recorded: bool = getattr(self, f"_amax_recorded_{which}")
        dirty: bool = getattr(self, f"_amax_dirty_{which}")
        margin_factor = float(2 ** int(self.config.margin))

        if not self.training:
            if recorded:
                return scale
            return (cur_amax * margin_factor / fp8_max).clamp(min=_FP8_EPS).reshape(1)

        if not recorded:
            hist[0].copy_(cur_amax)
            init_scale = (
                (cur_amax * margin_factor / fp8_max).clamp(min=_FP8_EPS).reshape(1)
            )
            scale.copy_(init_scale)
            setattr(self, f"_amax_recorded_{which}", True)
            setattr(self, f"_amax_dirty_{which}", True)
            return scale

        if not dirty:
            if int(hist.numel()) > 1:
                hist[1:].copy_(hist[:-1].clone())
            hist[0].copy_(cur_amax)
            setattr(self, f"_amax_dirty_{which}", True)
        else:
            hist[0].copy_(tp.maximum(hist[0], cur_amax))
        return scale

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if self.config.scaling_type is ScalingType.DELAYED:
            for which in ("x", "w", "d_y"):
                hist = getattr(self, f"fp8_amax_history_{which}", None)
                scale = getattr(self, f"fp8_scale_{which}", None)
                has_hist = (
                    hist is not None
                    and hist.numel() > 0
                    and not hist.is_meta
                    and bool((hist > 0).any().item())
                )
                has_scale = (
                    scale is not None
                    and scale.numel() > 0
                    and not scale.is_meta
                    and bool((scale != 1.0).any().item())
                )
                setattr(self, f"_amax_recorded_{which}", bool(has_hist or has_scale))
                setattr(self, f"_amax_dirty_{which}", False)

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        if not tp.is_grad_enabled():
            return _Float8LinearFunction.apply(
                input.detach(),
                self.weight.detach(),
                self.bias.detach() if self.bias is not None else None,
                self,
            )
        return _Float8LinearFunction.apply(input, self.weight, self.bias, self)

    @classmethod
    def from_float(
        cls,
        mod: nn.Linear,
        config: Optional[Float8LinearConfig] = None,
    ) -> "Float8Linear":
        """Create a :class:`Float8Linear` sharing parameters with ``mod``."""
        if not isinstance(mod, nn.Linear):
            raise TypeError(
                f"Float8Linear.from_float expects nn.Linear, got {type(mod).__name__}"
            )
        fp8_mod = cls(
            mod.in_features,
            mod.out_features,
            bias=(mod.bias is not None),
            device=mod.weight.device,
            dtype=mod.weight.dtype,
            config=config,
        )
        fp8_mod.weight = mod.weight
        fp8_mod.bias = mod.bias
        fp8_mod.train(mod.training)
        return fp8_mod

    def extra_repr(self) -> str:
        base = super().extra_repr()
        return (
            f"{base}, scaling_type={self.config.scaling_type.value}, "
            f"granularity={self.config.scaling_granularity.value}, "
            f"use_fast_accum={self.config.use_fast_accum}"
        )


@tp.no_grad()
def sync_float8_amax_and_scale_history(
    model: nn.Module,
    fp8_modules: Optional[Sequence[Float8Linear]] = None,
) -> None:
    """Synchronize delayed FP8 ``amax_history`` across ranks and update scales.

    When distributed training is initialized, latest amax entries across all
    delayed :class:`Float8Linear` layers on each device are stacked into one
    buffer and reduced with ``ReduceOp.MAX`` before recomputing FP8 scales in
    place without host synchronization.
    """
    if fp8_modules is None:
        modules = [
            m
            for m in model.modules()
            if isinstance(m, Float8Linear)
            and m.config.scaling_type is ScalingType.DELAYED
        ]
    else:
        modules = [
            m
            for m in fp8_modules
            if isinstance(m, Float8Linear)
            and m.config.scaling_type is ScalingType.DELAYED
        ]
    if not modules:
        return

    # Optional distributed MAX reduction across ranks (coalesced per device).
    dist_initialized = False
    dist_mod = None
    try:
        import tensorplay.distributed as dist_mod

        dist_initialized = bool(dist_mod.is_initialized())
    except Exception:
        dist_initialized = False

    if dist_initialized and dist_mod is not None:
        by_device: Dict[str, List[tp.Tensor]] = {}
        for m in modules:
            for which in ("x", "w", "d_y"):
                if getattr(m, f"_amax_recorded_{which}", False):
                    hist = getattr(m, f"fp8_amax_history_{which}")
                    dev_key = str(hist.device)
                    by_device.setdefault(dev_key, []).append(hist[0])
        for slots in by_device.values():
            if not slots:
                continue
            packed = tp.stack(slots)
            dist_mod.all_reduce(packed, op=dist_mod.ReduceOp.MAX)
            for idx, slot in enumerate(slots):
                slot.copy_(packed[idx])

    # Recompute delayed scales on-device from history and mark step synced.
    for m in modules:
        margin_factor = float(2 ** int(m.config.margin))
        algo = m.config.amax_compute_algo
        for which in ("x", "w", "d_y"):
            if not getattr(m, f"_amax_recorded_{which}", False):
                continue
            hist: tp.Tensor = getattr(m, f"fp8_amax_history_{which}")
            scale: tp.Tensor = getattr(m, f"fp8_scale_{which}")
            fp8_dt = _fp8_dtype(
                m.config.fp8_dtype_bwd if which == "d_y" else m.config.fp8_dtype_fwd
            )
            amax = hist[0] if algo == "most_recent" else hist.amax()
            new_scale = (
                (amax * margin_factor / _fp8_max(fp8_dt))
                .clamp(min=_FP8_EPS)
                .reshape(1)
            )
            scale.copy_(new_scale)
            setattr(m, f"_amax_dirty_{which}", False)


def convert_to_float8_training(
    module: nn.Module,
    *,
    config: Optional[Float8LinearConfig] = None,
    module_filter_fn: Optional[Callable[[nn.Module, str], bool]] = None,
) -> nn.Module:
    """Recursively replace matching ``nn.Linear`` layers with :class:`Float8Linear`.

    Args:
        module: root module to convert in-place.
        config: optional :class:`Float8LinearConfig` (defaults to dynamic
            tensor-wise scaling).
        module_filter_fn: optional predicate ``(mod, fqn) -> bool`` selecting
            which ``nn.Linear`` modules to convert.
    """
    cfg = config if config is not None else Float8LinearConfig()

    def _should_convert(mod: nn.Module, fqn: str) -> bool:
        if not isinstance(mod, nn.Linear) or isinstance(mod, Float8Linear):
            return False
        if module_filter_fn is not None:
            return bool(module_filter_fn(mod, fqn))
        return True

    if _should_convert(module, ""):
        return Float8Linear.from_float(module, config=cfg)

    def _convert_recursive(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            fqn = f"{prefix}.{child_name}" if prefix else child_name
            if _should_convert(child, fqn):
                setattr(parent, child_name, Float8Linear.from_float(child, config=cfg))
            else:
                _convert_recursive(child, fqn)

    _convert_recursive(module, "")
    return module


@register_quantize_module_handler(Float8LinearConfig)
def _float8_linear_config_transform(module, config: Float8LinearConfig):
    if isinstance(module, Float8Linear):
        return module
    return Float8Linear.from_float(module, config=config)


# ---------------------------------------------------------------------------
# Legacy / lightweight FP8 training & inference helpers
# ---------------------------------------------------------------------------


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
    use_fast_accum: bool = False,
) -> Tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Quantize a_2d [M, K] and b [N, K] to FP8 and execute native _scaled_mm when eligible."""
    if fp8_b_dtype is None:
        fp8_b_dtype = fp8_a_dtype
    q_a, s_a = _quantize_fp8_rowwise(a_2d.contiguous(), fp8_a_dtype)
    q_b, s_b = _quantize_fp8_rowwise(b_rowmajor_nk.contiguous(), fp8_b_dtype)
    if (
        _can_use_native_fp8_mm(q_a, q_b.t(), out_dtype)
        and hasattr(tp._C, "_scaled_mm")
        and fp8_a_dtype in _NATIVE_SCALED_MM_FP8_DTYPES
        and fp8_b_dtype in _NATIVE_SCALED_MM_FP8_DTYPES
        and not (fp8_a_dtype == tp.float8_e5m2 and fp8_b_dtype == tp.float8_e5m2)
    ):
        try:
            fused_bias = (
                bias.to(out_dtype)
                if (bias is not None and out_dtype in (tp.bfloat16, tp.float16))
                else None
            )
            res = tp._C._scaled_mm(
                q_a,
                q_b.t(),
                s_a.reshape(-1, 1).to(tp.float32),
                s_b.reshape(1, -1).to(tp.float32),
                fused_bias,
                None,
                out_dtype,
                bool(use_fast_accum),
            )
            out = res[0] if isinstance(res, (tuple, list)) else res
            if bias is not None and fused_bias is None:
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
        and fp8_dtype in _NATIVE_SCALED_MM_FP8_DTYPES
        and hasattr(tp._C, "_weight_fp8_mm")
    ):
        flat = input.reshape(-1, input.shape[-1]).contiguous()
        out = tp._C._weight_fp8_mm(
            flat, q.contiguous(), scale.reshape(-1).to(tp.float32).contiguous(), bias
        )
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
            and fp8_dtype in _NATIVE_SCALED_MM_FP8_DTYPES
            and hasattr(tp._C, "_weight_fp8_mm")
        ):
            flat = input.reshape(-1, input.shape[-1]).contiguous()
            out = tp._C._weight_fp8_mm(
                flat, q.contiguous(), scale.reshape(-1).to(tp.float32).contiguous(), bias
            )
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
    def forward(ctx, input, weight, bias, fp8_dtype, use_fast_accum):
        lead = tuple(input.shape[:-1])
        flat = input.reshape(-1, input.shape[-1])
        out_2d, q_w, s_w = _fp8_scaled_mm_2d(
            flat,
            weight,
            bias,
            fp8_dtype,
            input.dtype,
            use_fast_accum=use_fast_accum,
        )
        ctx.save_for_backward(input, weight)
        ctx.bias = bias is not None
        ctx.fp8_dtype = fp8_dtype
        return out_2d.reshape(*lead, weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        input, weight = ctx.saved_tensors
        lead = tuple(grad_output.shape[:-1])
        N, K = int(weight.shape[0]), int(weight.shape[1])
        go_2d = grad_output.reshape(-1, N)
        in_2d = input.reshape(-1, K)
        bwd_fp8 = tp.float8_e5m2 if ctx.fp8_dtype == tp.float8_e4m3fn else tp.float8_e4m3fn
        fwd_w_fp8 = tp.float8_e4m3fn if bwd_fp8 == tp.float8_e5m2 else ctx.fp8_dtype

        # dX = dY (e5m2) @ W (e4m3): quantize weight.t() directly instead of
        # dequantizing and re-quantizing q_w.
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
                weight.t().contiguous(),
                None,
                bwd_fp8,
                grad_output.dtype,
                fp8_b_dtype=fwd_w_fp8,
                use_fast_accum=False,
            )
            grad_input = gi_2d.reshape(*lead, K)
        else:
            grad_input = (go_2d @ weight.to(grad_output.dtype)).reshape(*lead, K)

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
                fp8_b_dtype=fwd_w_fp8,
                use_fast_accum=False,
            )
        else:
            grad_weight = (go_2d.t() @ in_2d.to(go_2d.dtype)).to(weight.dtype)

        grad_bias = go_2d.sum(0) if ctx.bias else None
        return grad_input, grad_weight, grad_bias, None, None


class Float8WeightOnlyQuantizedTrainingLinear(nn.Linear):
    """Linear module with FP8 weight-only quantization on every forward."""

    def __init__(self, *args, dtype: str = "float8_e4m3fn", **kwargs):
        super().__init__(*args, **kwargs)
        self.fp8_dtype = dtype

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        fp8_dt = _fp8_dtype(self.fp8_dtype)
        if not tp.is_grad_enabled() or not (
            input.requires_grad
            or self.weight.requires_grad
            or (self.bias is not None and self.bias.requires_grad)
        ):
            return _fp8_weight_only_linear(input, self.weight, self.bias, fp8_dt)
        return _Float8WeightOnlyLinear.apply(
            input, self.weight, self.bias, fp8_dt
        )


class Float8MixedPrecisionTrainingLinear(nn.Linear):
    """Linear module with FP8 dynamic-activation / FP8-weight training."""

    def __init__(
        self,
        *args,
        dtype: str = "float8_e4m3fn",
        use_fast_accum: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.fp8_dtype = dtype
        self.use_fast_accum = bool(use_fast_accum)

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        fp8_dt = _fp8_dtype(self.fp8_dtype)
        use_fast_accum = bool(getattr(self, "use_fast_accum", False))
        if not tp.is_grad_enabled() or not (
            input.requires_grad
            or self.weight.requires_grad
            or (self.bias is not None and self.bias.requires_grad)
        ):
            lead = tuple(input.shape[:-1])
            flat = input.reshape(-1, input.shape[-1])
            out_2d, _, _ = _fp8_scaled_mm_2d(
                flat,
                self.weight,
                self.bias,
                fp8_dt,
                input.dtype,
                use_fast_accum=use_fast_accum,
            )
            return out_2d.reshape(*lead, self.weight.shape[0])
        return _Float8MixedPrecisionLinear.apply(
            input,
            self.weight,
            self.bias,
            fp8_dt,
            use_fast_accum,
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
    module.use_fast_accum = bool(getattr(config, "use_fast_accum", False))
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
        if (
            input.device.type == "cuda"
            and self.weight.device.type == "cuda"
            and input.dtype in (tp.bfloat16, tp.float16)
            and self.weight.dtype in _NATIVE_SCALED_MM_FP8_DTYPES
            and hasattr(tp._C, "_weight_fp8_mm")
        ):
            batch_dims = tuple(input.shape[:-1])
            flat = input.reshape(-1, self.in_features)
            w_c = self.weight if self.weight.is_contiguous() else self.weight.contiguous()
            scale_1d = (
                self.scale.reshape(-1)
                if (self.scale.dtype == tp.float32 and self.scale.is_contiguous())
                else self.scale.reshape(-1).to(tp.float32).contiguous()
            )
            out = tp._C._weight_fp8_mm(flat, w_c, scale_1d, self.bias)
            return out.reshape(*batch_dims, self.out_features)
        dq = _dequantize_fp8(self.weight, self.scale, input.dtype)
        out = input @ dq.T.contiguous()
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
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
        batch_dims = tuple(input.shape[:-1])
        flat = input.reshape(-1, input.shape[-1])
        fp8_dt = _fp8_dtype(self.fp8_dtype)
        q_a, s_a = _quantize_fp8_rowwise(flat, fp8_dt)
        if (
            input.device.type == "cuda"
            and self.weight.device.type == "cuda"
            and input.dtype in (tp.bfloat16, tp.float16, tp.float32)
            and fp8_dt in _NATIVE_SCALED_MM_FP8_DTYPES
            and self.weight.dtype in _NATIVE_SCALED_MM_FP8_DTYPES
            and not (fp8_dt == tp.float8_e5m2 and self.weight.dtype == tp.float8_e5m2)
            and hasattr(tp._C, "_scaled_mm")
        ):
            w_c = self.weight if self.weight.is_contiguous() else self.weight.contiguous()
            w_t = w_c.t()
            s_a_col = s_a.reshape(-1, 1).to(tp.float32).contiguous()
            s_b_row = (
                self.scale.reshape(1, self.out_features)
                if (self.scale.dtype == tp.float32 and self.scale.is_contiguous())
                else self.scale.reshape(1, self.out_features).to(tp.float32).contiguous()
            )
            out_dtype = input.dtype
            fused_bias = (
                self.bias.to(out_dtype)
                if (self.bias is not None and out_dtype in (tp.bfloat16, tp.float16))
                else None
            )
            out = tp._C._scaled_mm(
                q_a, w_t, s_a_col, s_b_row, fused_bias, None, out_dtype, False
            )
            if isinstance(out, (tuple, list)):
                out = out[0]
            if self.bias is not None and fused_bias is None:
                out = out + self.bias.to(out_dtype)
            return out.reshape(*batch_dims, self.out_features)
        dq_a = _dequantize_fp8(q_a, s_a, input.dtype).reshape(input.shape)
        dq_w = _dequantize_fp8(self.weight, self.scale, input.dtype)
        out = dq_a @ dq_w.T.contiguous()
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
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
