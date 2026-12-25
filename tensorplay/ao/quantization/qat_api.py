"""Modern two-step QAT (Quantization-Aware Training) for composable subclasses.

Workflow::

    # 1. Prepare: insert STE fake-quantization matching target subclass format
    quantize_(model, qat(int4_weight_only(groupsize=128, tensor_subclass=True), step="prepare"))
    # 2. Train normally with standard optimizers and autograd
    ...
    # 3. Convert: pack trained weights directly into composable QuantizedWeightTensor
    quantize_(model, qat(int4_weight_only(groupsize=128, tensor_subclass=True), step="convert"))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.nn import functional as F

from .quantize_api import _QUANTIZE_MODULE_HANDLERS, register_quantize_module_handler

__all__ = [
    "QATConfig",
    "qat",
    "FakeQuantizedLinear",
]


def _ste_round(x: Tensor) -> Tensor:
    return x + (tp.round(x) - x).detach()


def _fake_quant_weight(weight: Tensor, base_config) -> Tensor:
    cls_name = type(base_config).__name__.lower()
    N, K = int(weight.shape[0]), int(weight.shape[1])
    wf = weight.to(tp.float32)

    if "nvfp4" in cls_name or "mxfp4" in cls_name:
        bs = 16 if "nvfp4" in cls_name else int(getattr(base_config, "block_size", 32))
        if K % bs == 0:
            blocks = wf.reshape(N, K // bs, bs)
            scale = (blocks.abs().amax(dim=-1, keepdim=True) / 6.0).clamp(min=1e-8)
            norm = (blocks / scale).clamp(-6.0, 6.0)
            # Differentiable STE onto the 16-level E2M1 grid (exact nearest
            # E2M1 in forward, identity gradient in backward).
            from .nextgen_formats import (
                _E2M1_LEVELS,
                _cached_table_tensor,
                _encode_e2m1_tensor,
                _is_tracing_value,
            )

            with tp.no_grad():
                codes = _encode_e2m1_tensor(norm).to(tp.int64)
                lut = _cached_table_tensor(
                    _E2M1_LEVELS, wf.device, tracing=_is_tracing_value(wf)
                )
                q_norm = tp.index_select(lut, 0, codes.reshape(-1)).reshape(norm.shape)
            q = (norm + (q_norm - norm).detach()) * scale
            return q.reshape(N, K).to(weight.dtype)

    if "nf4" in cls_name:
        bs = int(getattr(base_config, "block_size", 64))
        if K % bs == 0:
            from .nextgen_formats import (
                _NF4_LEVELS,
                _cached_table_tensor,
                _encode_nf4_tensor,
                _is_tracing_value,
            )

            blocks = wf.reshape(N, K // bs, bs)
            scale = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            norm = (blocks / scale).clamp(-1.0, 1.0)
            with tp.no_grad():
                code = _encode_nf4_tensor(norm, dtype=tp.int64)
                lut = _cached_table_tensor(
                    _NF4_LEVELS, wf.device, tracing=_is_tracing_value(wf)
                )
                q_norm = tp.index_select(lut, 0, code.reshape(-1)).reshape(norm.shape)
            q = (norm + (q_norm - norm).detach()) * scale
            return q.reshape(N, K).to(weight.dtype)

    if "float8" in cls_name or "mxfp8" in cls_name:
        fp8_max = 448.0
        scale = (wf.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp(min=1e-12)
        with tp.no_grad():
            q_hard = (wf / scale).clamp(-fp8_max, fp8_max).to(tp.float8_e4m3fn).to(tp.float32) * scale
        return (wf + (q_hard - wf).detach()).to(weight.dtype)

    if "int8" in cls_name:
        scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = _ste_round((wf / scale).clamp(-127.0, 127.0)) * scale
        return q.to(weight.dtype)

    if "int2" in cls_name:
        gs = int(getattr(base_config, "groupsize", 128))
        if K % gs == 0:
            w_g = wf.reshape(N, K // gs, gs)
            scale = (w_g.abs().amax(dim=-1, keepdim=True) / 2.0).clamp(min=1e-8)
            q = _ste_round((w_g / scale).clamp(-2.0, 1.0)) * scale
            return q.reshape(N, K).to(weight.dtype)

    # Default: groupwise symmetric INT4 STE matching Int4Tensor.
    gs = int(getattr(base_config, "groupsize", 128))
    if gs <= 0 or K % gs != 0:
        gs = K
    w_g = wf.reshape(N, K // gs, gs)
    scale = (w_g.abs().amax(dim=-1, keepdim=True) / 8.0).clamp(min=1e-8)
    q = _ste_round((w_g / scale).clamp(-8.0, 7.0)) * scale
    return q.reshape(N, K).to(weight.dtype)


def _fake_quant_activation(x: Tensor, act_bits: int) -> Tensor:
    xf = x.to(tp.float32)
    qmax = float((1 << (act_bits - 1)) - 1)
    scale = (xf.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-8)
    q = _ste_round((xf / scale).clamp(-qmax, qmax)) * scale
    return q.to(x.dtype)


class FakeQuantizedLinear(nn.Linear):
    """QAT Linear module with STE weight (and optional activation) fake-quant."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        base_config,
        act_bits: Optional[int] = None,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.qat_base_config = base_config
        self.qat_act_bits = act_bits
        self.fake_quant_enabled = True

    def enable_fake_quant(self, enabled: bool = True) -> None:
        self.fake_quant_enabled = bool(enabled)

    def forward(self, input: Tensor) -> Tensor:
        if not self.fake_quant_enabled:
            return F.linear(input, self.weight, self.bias)
        x = (
            _fake_quant_activation(input, self.qat_act_bits)
            if self.qat_act_bits is not None
            else input
        )
        w = _fake_quant_weight(self.weight, self.qat_base_config)
        return F.linear(x, w, self.bias)

    @classmethod
    def from_float(
        cls,
        linear: nn.Linear,
        base_config,
        act_bits: Optional[int] = None,
    ) -> "FakeQuantizedLinear":
        mod = cls(
            linear.in_features,
            linear.out_features,
            base_config=base_config,
            act_bits=act_bits,
            bias=False,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        mod.weight = linear.weight
        mod.bias = linear.bias
        return mod


@dataclass
class QATConfig:
    """Two-step QAT configuration converting into composable quantized weights."""

    base_config: object
    step: str = "prepare"
    act_bits: Optional[int] = None


qat = QATConfig


@register_quantize_module_handler(QATConfig)
def _qat_transform(module, config: QATConfig):
    step = config.step
    if step == "prepare":
        if not isinstance(module, nn.Linear):
            return module
        act_bits = config.act_bits
        if act_bits is None and "dynamic" in type(config.base_config).__name__.lower():
            act_bits = 8
        return FakeQuantizedLinear.from_float(module, config.base_config, act_bits=act_bits)
    if step == "convert":
        if not isinstance(module, FakeQuantizedLinear):
            return module
        linear = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        linear.weight = nn.Parameter(module.weight.detach().clone(), requires_grad=False)
        if module.bias is not None:
            linear.bias = nn.Parameter(module.bias.detach().clone(), requires_grad=False)
        handler = _QUANTIZE_MODULE_HANDLERS.get(type(config.base_config))
        if handler is None:
            raise TypeError(
                f"qat: no registered handler for {type(config.base_config).__name__}"
            )
        return handler(linear, config.base_config)
    raise ValueError(f"qat: unknown step {step!r} (expected 'prepare' or 'convert')")
