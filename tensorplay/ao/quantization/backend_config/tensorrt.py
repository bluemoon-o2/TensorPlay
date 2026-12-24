"""Backend configuration for the TensorRT backend (symmetric Q/DQ + FP16/FP8/INT8).

Aligns TensorPlay's AO quantization frontend with ``tensorplay-tensorrt``'s
strongly-typed TensorRT 10/11 lowering:
- Symmetric signed INT8 (``qint8``) and optional FP8 (``float8_e4m3fn``) Q/DQ
  for weighted ops (``linear``, ``conv``, ``matmul``) on an FP16/FP32 backbone.
- Normalization and embedding operators stay in floating point (FP16/FP32) to
  preserve numerical stability (matching ``rms_norm``/``layer_norm`` FP32
  variance accumulation inside ``tensorplay-tensorrt``).
"""

from __future__ import annotations

import tensorplay as tp

from ._common_operator_config_utils import (
    _get_bn_configs,
    _get_cat_config,
    _get_conv_configs,
    _get_default_op_configs,
    _get_embedding_op_configs,
    _get_linear_configs,
    _get_ln_configs,
    _get_share_qparams_op_configs,
)
from .backend_config import BackendConfig, DTypeConfig

__all__ = [
    "tensorrt_int8_symmetric_dtype_config",
    "tensorrt_fp16_dtype_config",
    "tensorrt_fp8_dtype_config",
    "get_tensorrt_backend_config",
    "get_tensorrt_backend_config_dict",
]

tensorrt_int8_symmetric_dtype_config = DTypeConfig(
    input_dtype=tp.qint8,
    output_dtype=tp.float16,
    weight_dtype=tp.qint8,
    bias_dtype=tp.float32,
)

tensorrt_fp16_dtype_config = DTypeConfig(
    input_dtype=tp.float16,
    output_dtype=tp.float16,
    weight_dtype=tp.float16,
    bias_dtype=tp.float16,
)

_FP8_DTYPE = getattr(tp, "float8_e4m3fn", tp.qint8)

tensorrt_fp8_dtype_config = DTypeConfig(
    input_dtype=_FP8_DTYPE,
    output_dtype=tp.float16,
    weight_dtype=_FP8_DTYPE,
    bias_dtype=tp.float32,
)


def get_tensorrt_backend_config() -> BackendConfig:
    """Return the symmetric Q/DQ ``BackendConfig`` for ``tensorplay-tensorrt``."""

    cfg = (
        BackendConfig("tensorrt")
        .set_backend_pattern_configs(_get_conv_configs(tensorrt_int8_symmetric_dtype_config))
        .set_backend_pattern_configs(_get_linear_configs(tensorrt_int8_symmetric_dtype_config))
        .set_backend_pattern_configs(_get_conv_configs(tensorrt_fp8_dtype_config))
        .set_backend_pattern_configs(_get_linear_configs(tensorrt_fp8_dtype_config))
        .set_backend_pattern_configs(_get_linear_configs(tensorrt_fp16_dtype_config))
        .set_backend_pattern_configs(_get_bn_configs(tensorrt_fp16_dtype_config))
        .set_backend_pattern_configs(_get_ln_configs(tensorrt_fp16_dtype_config))
        .set_backend_pattern_configs(_get_embedding_op_configs(tensorrt_fp16_dtype_config))
        .set_backend_pattern_configs(_get_default_op_configs(tensorrt_fp16_dtype_config))
        .set_backend_pattern_configs(_get_share_qparams_op_configs(tensorrt_fp16_dtype_config))
        .set_backend_pattern_configs(_get_cat_config(tensorrt_fp16_dtype_config))
    )
    return cfg


def get_tensorrt_backend_config_dict() -> dict:
    """Return the TensorRT backend config as a dictionary."""

    return get_tensorrt_backend_config().to_dict()
