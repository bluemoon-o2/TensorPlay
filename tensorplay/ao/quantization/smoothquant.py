"""SmoothQuant activation-weight outlier migration for composable subclasses.

Implements Xiao et al. (2023) SmoothQuant: collects per-input-channel
activation absmax ``max(|X_j|)`` during calibration, computes the migration
scale ``s_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha)``, folds ``s`` into
the weight (``W_smooth = W * s``), quantizes ``W_smooth`` with any composable
``base_config`` (such as ``Int8DynamicActivationInt8WeightConfig`` or
``Float8DynamicActivationFloat8WeightInferenceConfig(tensor_subclass=True)``),
and attaches ``act_pre_scale = 1 / s`` directly to the resulting
:class:`QuantizedWeightTensor` parameter.
"""

from __future__ import annotations

from dataclasses import dataclass

import tensorplay as tp
from tensorplay import nn
from tensorplay.nn import functional as F

from .quantize_api import _QUANTIZE_MODULE_HANDLERS, register_quantize_module_handler
from .quantized_weight import QuantizedWeightTensor

__all__ = [
    "SmoothQuantConfig",
    "smoothquant",
    "SmoothQuantObserver",
    "SmoothQuantObservedLinear",
]


class SmoothQuantObserver(nn.Module):
    """Streaming O(K) per-input-channel activation absmax collector."""

    def __init__(self, in_features: int, device=None):
        super().__init__()
        self.in_features = int(in_features)
        self.act_absmax = tp.zeros((in_features,), dtype=tp.float32, device=device)
        self.observed = False

    @tp.no_grad()
    def forward(self, inp: tp.Tensor) -> None:
        flat = inp.detach().reshape(-1, inp.shape[-1]).to(
            device=self.act_absmax.device, dtype=tp.float32
        )
        if flat.shape[0] == 0:
            return
        cur = flat.abs().amax(dim=0)
        if not self.observed:
            self.act_absmax = cur
            self.observed = True
        else:
            self.act_absmax = tp.maximum(self.act_absmax, cur)


class SmoothQuantObservedLinear(nn.Linear):
    """Linear that records per-channel activation absmax for SmoothQuant."""

    def __init__(self, in_features, out_features, obs: SmoothQuantObserver, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=False, device=device, dtype=dtype)
        self.smooth_obs = obs

    def forward(self, input: tp.Tensor) -> tp.Tensor:
        self.smooth_obs(input)
        return F.linear(input, self.weight, self.bias)

    @classmethod
    def from_float(cls, linear: nn.Linear) -> "SmoothQuantObservedLinear":
        obs = SmoothQuantObserver(linear.in_features, device=linear.weight.device)
        mod = cls(
            linear.in_features,
            linear.out_features,
            obs,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        mod.weight = linear.weight
        mod.bias = linear.bias
        return mod


@dataclass
class SmoothQuantConfig:
    """Configuration for SmoothQuant outlier migration + composable quantization."""

    base_config: object
    step: str = "prepare"
    alpha: float = 0.5
    eps: float = 1e-5


smoothquant = SmoothQuantConfig


@register_quantize_module_handler(SmoothQuantConfig)
def _smoothquant_transform(module, config: SmoothQuantConfig):
    step = config.step
    if step == "prepare":
        if not isinstance(module, nn.Linear):
            return module
        return SmoothQuantObservedLinear.from_float(module)
    if step == "convert":
        if not isinstance(module, SmoothQuantObservedLinear):
            return module
        w = module.weight.detach()
        if module.smooth_obs.observed:
            act_max = module.smooth_obs.act_absmax.to(device=w.device, dtype=tp.float32).clamp(min=config.eps)
            w_max = w.to(tp.float32).abs().amax(dim=0).clamp(min=config.eps)
            alpha = float(config.alpha)
            scales = (act_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=config.eps)
            w_smooth = (w.to(tp.float32) * scales.unsqueeze(0)).to(w.dtype)
            act_pre_scale = (1.0 / scales).to(w.dtype)
        else:
            w_smooth = w
            act_pre_scale = None

        linear = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device=w.device,
            dtype=w.dtype,
        )
        linear.weight = nn.Parameter(w_smooth, requires_grad=False)
        if module.bias is not None:
            linear.bias = module.bias

        handler = _QUANTIZE_MODULE_HANDLERS.get(type(config.base_config))
        if handler is None:
            raise TypeError(
                f"smoothquant: no registered handler for {type(config.base_config).__name__}"
            )
        converted = handler(linear, config.base_config)
        if act_pre_scale is not None:
            if isinstance(getattr(converted, "weight", None), QuantizedWeightTensor):
                converted.weight.act_pre_scale = act_pre_scale
            else:
                converted.register_buffer("act_pre_scale", act_pre_scale)
        return converted
    raise ValueError(f"smoothquant: unknown step {step!r} (expected 'prepare' or 'convert')")
