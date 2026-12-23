"""Fast Walsh-Hadamard Transform (FWHT) & QuaRot-style Hadamard quantization.

Applies an orthogonal block-Hadamard rotation ``H`` (``H^T H = I``, self-inverse)
to both the input activations and weight rows before low-bit quantization:

    X @ W^T = (X H) @ (W H)^T

Spreading activation and weight outliers uniformly across channels dramatically
reduces 4-bit / NVFP4 / MXFP4 / NF4 quantization error without any calibration
data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.nn import functional as F

from .quantize_api import _QUANTIZE_MODULE_HANDLERS, register_quantize_module_handler

__all__ = [
    "fwht",
    "HadamardLinear",
    "HadamardQuantConfig",
    "hadamard_quantize",
]


def _largest_pow2_divisor(n: int, cap: int = 128) -> int:
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def fwht(x: Tensor, block_size: Optional[int] = None, normalize: bool = True) -> Tensor:
    """Fast Walsh-Hadamard Transform along the last dimension (orthogonal).

    When ``block_size`` is specified (power of two dividing ``x.shape[-1]``),
    applies block-diagonal orthogonal Hadamard transform of size ``block_size``;
    otherwise uses the full last dimension if it is a power of two, or the
    largest power-of-two divisor up to 128.
    """
    orig_shape = tuple(x.shape)
    K = int(orig_shape[-1])
    bs = int(block_size) if block_size is not None else (K if (K > 0 and (K & (K - 1)) == 0) else _largest_pow2_divisor(K))
    if bs <= 1:
        return x
    if (bs & (bs - 1)) != 0 or K % bs != 0:
        raise ValueError(f"fwht: block_size={bs} must be a power of 2 dividing K={K}")
    work_dtype = tp.float32 if x.dtype in (tp.float16, tp.bfloat16) else x.dtype
    y = x.to(work_dtype).reshape(-1, bs)
    h = 1
    while h < bs:
        y = y.reshape(-1, bs // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = tp.stack([a + b, a - b], dim=2).reshape(-1, bs)
        h *= 2
    if normalize:
        y = y * (1.0 / math.sqrt(float(bs)))
    return y.reshape(*orig_shape).to(x.dtype)


class HadamardLinear(nn.Module):
    """Linear layer applying online FWHT to activations over a rotated weight."""

    def __init__(self, inner: nn.Module, block_size: int):
        super().__init__()
        self.inner = inner
        self.block_size = int(block_size)

    @property
    def weight(self):
        return self.inner.weight

    @property
    def bias(self):
        return self.inner.bias

    def forward(self, input: Tensor) -> Tensor:
        rotated = fwht(input, block_size=self.block_size, normalize=True)
        return self.inner(rotated)


@dataclass
class HadamardQuantConfig:
    """QuaRot-style Hadamard rotation + quantization configuration."""

    base_config: object
    block_size: int = 64


hadamard_quantize = HadamardQuantConfig


@register_quantize_module_handler(HadamardQuantConfig)
def _hadamard_quant_transform(module, config: HadamardQuantConfig):
    if not isinstance(module, nn.Linear):
        return module
    K = int(module.in_features)
    bs = config.block_size
    if bs <= 0 or (bs & (bs - 1)) != 0 or K % bs != 0:
        bs = _largest_pow2_divisor(K, cap=max(config.block_size, 1))
    w_rot = fwht(module.weight.detach(), block_size=bs, normalize=True)
    linear = nn.Linear(
        module.in_features,
        module.out_features,
        bias=module.bias is not None,
        device=w_rot.device,
        dtype=w_rot.dtype,
    )
    linear.weight = nn.Parameter(w_rot, requires_grad=False)
    if module.bias is not None:
        linear.bias = module.bias
    handler = _QUANTIZE_MODULE_HANDLERS.get(type(config.base_config))
    if handler is None:
        raise TypeError(
            f"hadamard_quantize: no registered handler for {type(config.base_config).__name__}"
        )
    quantized_inner = handler(linear, config.base_config)
    return HadamardLinear(quantized_inner, block_size=bs)
