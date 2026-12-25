"""Next-generation composable microscaling & low-bit weight subclasses.

Implements four production-grade ``QuantizedWeightTensor`` subclasses with real
compressed payloads, native CUDA acceleration, Stax compilation support, FSDP2
sharding, and ``weights_only=True`` serialization:

* :class:`NVFP4Tensor` — NVIDIA FP4 (E2M1 4-bit codes + E4M3 per-16 block
  scales + FP32 global scale, 4.50 bits/weight), wired directly to the native
  CUDA ``_nvfp4_pack`` / ``_nvfp4_gemv`` / ``_nvfp4_dequant`` kernels.
* :class:`MXFP4Tensor` — OCP Microscaling MXFP4 (E2M1 4-bit codes + shared
  E8M0 power-of-2 exponent per 32 elements, 4.25 bits/weight).
* :class:`MXFP8Tensor` — OCP Microscaling MXFP8 (E4M3 FP8 codes + shared
  E8M0 power-of-2 exponent per 32 elements, 8.25 bits/weight).
* :class:`NF4Tensor` — QLoRA NormalFloat4 information-theoretically optimal
  Gaussian quantile codebook with optional double quantization of scales
  (~4.125 bits/weight).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.nn import functional as F

from .quantize_api import register_quantize_module_handler
from .quantized_weight import (
    QuantizedWeightTensor,
    _KERNEL_DTYPES,
    _is_tracing_tensor,
    _logical_dtype_for,
    _out_dtype_code,
    _register_format,
)

__all__ = [
    "NVFP4Tensor",
    "NVFP4WeightOnlyConfig",
    "nvfp4_weight_only",
    "MXFP4Tensor",
    "MXFP4WeightOnlyConfig",
    "mxfp4_weight_only",
    "MXFP8Tensor",
    "MXFP8WeightOnlyConfig",
    "mxfp8_weight_only",
    "NF4Tensor",
    "NF4WeightOnlyConfig",
    "nf4_weight_only",
]


# ---------------------------------------------------------------------------
# Shared E2M1 / E8M0 / NF4 pure-tensor vectorized quantization primitives
# ---------------------------------------------------------------------------

_E2M1_LEVELS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

_NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
_NF4_MIDPOINTS = tuple(
    0.5 * (_NF4_LEVELS[i] + _NF4_LEVELS[i + 1]) for i in range(15)
)


_TABLE_CACHE: dict[tuple[Tuple[float, ...], str, object], Tensor] = {}


def _table_tensor(values: Tuple[float, ...], device, dtype=tp.float32) -> Tensor:
    return tp.tensor(list(values), dtype=dtype, device=device)


def _is_tracing_value(tensor) -> bool:
    """Proxy-safe check for symbolic tracing, compilation, or meta tensors."""
    if type(tensor).__name__ in (
        "FakeTensor",
        "Proxy",
        "_ProxyTensor",
        "FunctionalTensor",
    ):
        return True
    compiler = getattr(tp, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if callable(is_compiling) and is_compiling():
        return True
    try:
        from tensorplay import _graph_state

        if getattr(_graph_state, "_TRACE_DEPTH", 0) > 0:
            return True
    except Exception:
        pass
    return bool(getattr(tensor, "is_meta", False))


def _cached_table_tensor(
    values: Tuple[float, ...],
    device,
    dtype=tp.float32,
    *,
    tracing: bool = False,
) -> Tensor:
    if tracing:
        return _table_tensor(values, device, dtype=dtype)
    dev_str = str(device)
    if dev_str.startswith("meta"):
        return _table_tensor(values, device, dtype=dtype)
    key = (values, dev_str, dtype)
    cached = _TABLE_CACHE.get(key)
    if cached is None:
        cached = _table_tensor(values, device, dtype=dtype)
        _TABLE_CACHE[key] = cached
    return cached


def _encode_e2m1_tensor(x: Tensor) -> Tensor:
    """Vectorized pure-tensor nearest-E2M1 encoder returning uint8 codes 0..15."""
    xf = x.to(tp.float32)
    sign = (xf < 0).to(tp.uint8) << 3
    mag = xf.abs()
    boundaries = _cached_table_tensor(
        _E2M1_MIDPOINTS, xf.device, tracing=_is_tracing_value(xf)
    )
    code = tp.bucketize(mag, boundaries, out_int32=True, right=False)
    code = tp.where(tp.isnan(mag), 0, code).to(tp.uint8)
    return code | sign


def _encode_nf4_tensor(norm: Tensor, *, dtype=tp.uint8) -> Tensor:
    """Vectorized pure-tensor nearest-NF4 encoder returning codes 0..15."""
    nf = norm.to(tp.float32)
    boundaries = _cached_table_tensor(
        _NF4_MIDPOINTS, nf.device, tracing=_is_tracing_value(nf)
    )
    code = tp.bucketize(nf, boundaries, out_int32=(dtype != tp.int64), right=False)
    code = tp.where(tp.isnan(nf), 0, code)
    return code if code.dtype == dtype else code.to(dtype)


def _decode_e2m1_packed(packed: Tensor, out_dtype=tp.float32) -> Tensor:
    """Unpack ``[N, K//2]`` uint8 nibbles into ``[N, K]`` E2M1 float values.

    Uses closed-form bit-field arithmetic (no LUT gather), so Stax compiles
    MXFP4/NVFP4 dequantization into a single fused pointwise Triton kernel.
    """
    low = (packed & 0x0F).to(tp.int32)
    high = ((packed >> 4) & 0x0F).to(tp.int32)
    N, K = packed.shape[0], packed.shape[1] * 2
    codes = tp.stack([low, high], dim=-1).reshape(N, K)
    sign_bit = (codes >> 3) & 1
    mag_bits = codes & 7
    exp = (mag_bits >> 1).to(tp.float32)
    mant = (mag_bits & 1).to(tp.float32)
    subnormal = 0.5 * mant
    normal = (1.0 + 0.5 * mant) * tp.pow(2.0, (exp - 1.0).clamp(min=0.0))
    mag = tp.where(mag_bits < 2, subnormal, normal)
    vals = tp.where(sign_bit != 0, -mag, mag)
    return vals.to(out_dtype)


def _pack_nibbles(codes_u8: Tensor) -> Tensor:
    """Pack ``[N, K]`` uint8 4-bit codes (even->low, odd->high) into ``[N, K//2]``."""
    N, K = codes_u8.shape
    pairs = codes_u8.reshape(N, K // 2, 2)
    return ((pairs[:, :, 0] & 0x0F) | ((pairs[:, :, 1] & 0x0F) << 4)).contiguous()


def _e8m0_from_amax(amax: Tensor, max_normal: float) -> Tuple[Tensor, Tensor]:
    """Compute OCP MX E8M0 (uint8 exponent, bias 127) and float32 scale tensor."""
    ratio = (amax.to(tp.float32) / max_normal).clamp(min=2.0 ** -126)
    exp_f = tp.ceil(tp.log2(ratio))
    biased = (exp_f + 127.0).clamp(1.0, 254.0).to(tp.uint8)
    scale = tp.pow(2.0, biased.to(tp.float32) - 127.0)
    return biased, scale


def _scale_from_e8m0(e8m0: Tensor, out_dtype=tp.float32) -> Tensor:
    return tp.pow(2.0, e8m0.to(tp.float32) - 127.0).to(out_dtype)


# ---------------------------------------------------------------------------
# NVFP4Tensor (E2M1 + E4M3 block-16 scales + FP32 global scale, 4.5 bits/w)
# ---------------------------------------------------------------------------


class NVFP4Tensor(QuantizedWeightTensor):
    """NVIDIA FP4 weight parameter with per-16 E4M3 block scales & CUDA GEMV.

    Layout matches ``p10/src/backend/cuda/NvFp4Kernels.cu``:
    ``w[n, k] = e2m1(code[n, k]) * block_scale[n, k // 16] * global_scale``.
    """

    format = "nvfp4"
    bits = 4.5
    _payload_attrs = ("_qdata", "_scale", "_zero")

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        *,
        dtype=None,
    ) -> "NVFP4Tensor":
        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("NVFP4Tensor.from_float expects a 2-D Tensor")
        N, K = int(weight.shape[0]), int(weight.shape[1])
        if K % 32 != 0:
            raise ValueError(
                f"NVFP4Tensor requires K to be a multiple of 32, got K={K}"
            )
        w = weight.detach().contiguous()
        logical_dtype = _logical_dtype_for(w, dtype)
        if w.device.type == "cuda" and hasattr(tp._C, "_nvfp4_pack"):
            packed, block_scales, global_scale = tp._C._nvfp4_pack(w)
        else:
            blocks = w.to(tp.float32).reshape(N, K // 16, 16)
            bmax = blocks.abs().amax(dim=-1)
            raw_scale = (bmax / 6.0).clamp(min=1.17549435e-38)
            gval = raw_scale.amax().reshape(1).clamp(min=1.17549435e-38)
            block_scales = (raw_scale / gval).to(tp.float8_e4m3fn).contiguous()
            eff = (block_scales.to(tp.float32) * gval).clamp(min=1.17549435e-38)
            codes = _encode_e2m1_tensor(blocks / eff.unsqueeze(-1)).reshape(N, K)
            packed = _pack_nibbles(codes)
            global_scale = gval.to(tp.float32).contiguous()
        return cls._from_payload(
            {"_qdata": packed, "_scale": block_scales, "_zero": global_scale},
            (N, K),
            None,
            logical_dtype,
            {"block_size": 16},
            False,
        )

    @property
    def qdata(self) -> Tensor:
        return self._qdata

    @property
    def block_scales(self) -> Tensor:
        return self._scale

    @property
    def global_scale(self) -> Tensor:
        return self._zero

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        tracing = _is_tracing_tensor(self._qdata)
        if (
            not tracing
            and self._qdata.device.type == "cuda"
            and hasattr(tp._C, "_nvfp4_dequant")
        ):
            return tp._C._nvfp4_dequant(
                self._qdata, self._scale, self._zero, _out_dtype_code(out_dtype)
            )
        N, K = self._base_shape
        vals = _decode_e2m1_packed(self._qdata, tp.float32).reshape(N, K // 16, 16)
        eff = self._scale.to(tp.float32) * self._zero.to(tp.float32)
        return (vals * eff.unsqueeze(-1)).reshape(N, K).to(out_dtype)

    def _narrow_rows(self, start, length):
        payload = {
            "_qdata": self._qdata.narrow(0, start, length),
            "_scale": self._scale.narrow(0, start, length),
            "_zero": self._zero,
        }
        return self._derive(
            payload=payload,
            base_shape=(length, self._base_shape[1]),
            shape=(length, self._base_shape[1]),
        )

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        batch = tuple(input.shape[:-1])
        N, K = self._base_shape
        x = input.reshape(-1, K)
        M = int(x.shape[0])
        tracing = _is_tracing_tensor(input) or _is_tracing_tensor(self._qdata)
        if (
            not tracing
            and input.device.type == "cuda"
            and self._qdata.device.type == "cuda"
            and input.dtype in (tp.bfloat16, tp.float16)
            and 1 <= M <= 16
            and K % 64 == 0
            and hasattr(tp._C, "_nvfp4_gemv")
        ):
            out = tp._C._nvfp4_gemv(x.contiguous(), self._qdata, self._scale, self._zero)
            out = out.reshape(*batch, N)
            if bias is not None:
                out = out + bias
            return out
        dense = self._dequantize_canonical(input.dtype)
        out = F.linear(x, dense, bias)
        return out.reshape(*batch, N)

    @classmethod
    def _cat_tensors(cls, tensors, dim):
        if dim not in (0, -2):
            return None
        if any(tuple(t._base_shape[1:]) != tuple(tensors[0]._base_shape[1:]) for t in tensors):
            return None
        qdata = tp.cat([t._qdata for t in tensors], dim=0)
        base_shape = (
            sum(t._base_shape[0] for t in tensors),
            tensors[0]._base_shape[1],
        )
        g0 = tensors[0]._zero
        tracing = any(_is_tracing_value(t._zero) for t in tensors)
        same_storage = all(
            t._zero is g0
            or (
                not tracing
                and t._zero.device == g0.device
                and t._zero.device.type != "meta"
                and t._zero.data_ptr() == g0.data_ptr()
                and t._zero.storage_offset() == g0.storage_offset()
            )
            for t in tensors[1:]
        )
        if same_storage:
            scale = tp.cat([t._scale for t in tensors], dim=0)
            global_scale = g0.clone()
        else:
            # Combine per-tensor global scales on-device and rescale E4M3 block
            # scales against the joint maximum, avoiding any host synchronization.
            global_scale = (
                tp.cat(
                    [t._zero.to(tp.float32).reshape(1) for t in tensors], dim=0
                )
                .amax()
                .reshape(1)
                .clamp(min=1.17549435e-38)
                .contiguous()
            )
            rescaled = [
                (
                    t._scale.to(tp.float32)
                    * (t._zero.to(tp.float32) / global_scale)
                ).to(tp.float8_e4m3fn)
                for t in tensors
            ]
            scale = tp.cat(rescaled, dim=0).contiguous()
        return cls._from_payload(
            {"_qdata": qdata, "_scale": scale, "_zero": global_scale},
            base_shape,
            None,
            tensors[0]._logical_dtype,
            tensors[0]._config,
            False,
        )


# ---------------------------------------------------------------------------
# MXFP4Tensor (OCP Microscaling: E2M1 + E8M0 block-32, 4.25 bits/weight)
# ---------------------------------------------------------------------------


class MXFP4Tensor(QuantizedWeightTensor):
    """OCP Microscaling MXFP4 weight (E2M1 codes + shared E8M0 per-32 scale)."""

    format = "mxfp4"
    bits = 4.25
    _payload_attrs = ("_qdata", "_scale")

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        block_size: int = 32,
        *,
        dtype=None,
    ) -> "MXFP4Tensor":
        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("MXFP4Tensor.from_float expects a 2-D Tensor")
        N, K = int(weight.shape[0]), int(weight.shape[1])
        bs = int(block_size)
        if bs <= 0 or bs % 2 != 0 or K % bs != 0:
            raise ValueError(f"MXFP4Tensor requires K % block_size == 0, got K={K}, block_size={bs}")
        w = weight.detach().contiguous()
        logical_dtype = _logical_dtype_for(w, dtype)
        if w.device.type == "cuda" and hasattr(tp._C, "_mxfp4_pack"):
            packed, e8m0 = tp._C._mxfp4_pack(w, bs)
        else:
            blocks = w.to(tp.float32).reshape(N, K // bs, bs)
            amax = blocks.abs().amax(dim=-1)
            e8m0, scale = _e8m0_from_amax(amax, max_normal=6.0)
            codes = _encode_e2m1_tensor(blocks / scale.unsqueeze(-1)).reshape(N, K)
            packed = _pack_nibbles(codes)
            e8m0 = e8m0.contiguous()
        return cls._from_payload(
            {"_qdata": packed, "_scale": e8m0},
            (N, K),
            None,
            logical_dtype,
            {"block_size": bs},
            False,
        )

    @property
    def block_size(self) -> int:
        return int(self._config.get("block_size", 32))

    @property
    def qdata(self) -> Tensor:
        return self._qdata

    @property
    def scale_e8m0(self) -> Tensor:
        return self._scale

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        tracing = _is_tracing_tensor(self._qdata)
        bs = self.block_size
        if (
            not tracing
            and self._qdata.device.type == "cuda"
            and out_dtype in (tp.float32, tp.float16, tp.bfloat16)
            and hasattr(tp._C, "_mxfp4_dequant")
        ):
            return tp._C._mxfp4_dequant(
                self._qdata, self._scale, bs, _out_dtype_code(out_dtype)
            )
        N, K = self._base_shape
        vals = _decode_e2m1_packed(self._qdata, tp.float32).reshape(N, K // bs, bs)
        scale = _scale_from_e8m0(self._scale, tp.float32)
        return (vals * scale.unsqueeze(-1)).reshape(N, K).to(out_dtype)

    def _narrow_rows(self, start, length):
        return self._derive(
            payload={
                "_qdata": self._qdata.narrow(0, start, length),
                "_scale": self._scale.narrow(0, start, length),
            },
            base_shape=(length, self._base_shape[1]),
            shape=(length, self._base_shape[1]),
        )

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        batch = tuple(input.shape[:-1])
        N, K = self._base_shape
        x = input.reshape(-1, K)
        M = int(x.shape[0])
        bs = self.block_size
        tracing = _is_tracing_tensor(input) or _is_tracing_tensor(self._qdata)
        if (
            not tracing
            and input.device.type == "cuda"
            and self._qdata.device.type == "cuda"
            and input.dtype in (tp.bfloat16, tp.float16)
            and 1 <= M <= 16
            and K % 64 == 0
            and bs >= 16
            and bs % 16 == 0
            and hasattr(tp._C, "_mxfp4_gemv")
        ):
            out = tp._C._mxfp4_gemv(x.contiguous(), self._qdata, self._scale, bs)
            out = out.reshape(*batch, N)
            if bias is not None:
                out = out + bias
            return out
        dense = self._dequantize_canonical(input.dtype)
        out = F.linear(x, dense, bias)
        return out.reshape(*batch, N)

    @classmethod
    def _cat_tensors(cls, tensors, dim):
        if dim not in (0, -2):
            return None
        if any(tuple(t._base_shape[1:]) != tuple(tensors[0]._base_shape[1:]) for t in tensors):
            return None
        qdata = tp.cat([t._qdata for t in tensors], dim=0)
        scale = tp.cat([t._scale for t in tensors], dim=0)
        return cls._from_payload(
            {"_qdata": qdata, "_scale": scale},
            (sum(t._base_shape[0] for t in tensors), tensors[0]._base_shape[1]),
            None,
            tensors[0]._logical_dtype,
            tensors[0]._config,
            False,
        )


# ---------------------------------------------------------------------------
# MXFP8Tensor (OCP Microscaling: E4M3 + E8M0 block-32, 8.25 bits/weight)
# ---------------------------------------------------------------------------


class MXFP8Tensor(QuantizedWeightTensor):
    """OCP Microscaling MXFP8 weight (E4M3 codes + shared E8M0 per-32 scale)."""

    format = "mxfp8"
    bits = 8.25
    _payload_attrs = ("_qdata", "_scale")

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        block_size: int = 32,
        *,
        dtype=None,
    ) -> "MXFP8Tensor":
        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("MXFP8Tensor.from_float expects a 2-D Tensor")
        N, K = int(weight.shape[0]), int(weight.shape[1])
        bs = int(block_size)
        if bs <= 0 or K % bs != 0:
            raise ValueError(f"MXFP8Tensor requires K % block_size == 0, got K={K}, block_size={bs}")
        w = weight.detach().contiguous()
        logical_dtype = _logical_dtype_for(w, dtype)
        if w.device.type == "cuda" and hasattr(tp._C, "_mxfp8_pack"):
            qdata, e8m0 = tp._C._mxfp8_pack(w, bs)
        else:
            blocks = w.to(tp.float32).reshape(N, K // bs, bs)
            amax = blocks.abs().amax(dim=-1)
            e8m0, scale = _e8m0_from_amax(amax, max_normal=448.0)
            qdata = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(
                tp.float8_e4m3fn
            ).reshape(N, K).contiguous()
            e8m0 = e8m0.contiguous()
        return cls._from_payload(
            {"_qdata": qdata, "_scale": e8m0},
            (N, K),
            None,
            logical_dtype,
            {"block_size": bs},
            False,
        )

    @property
    def block_size(self) -> int:
        return int(self._config.get("block_size", 32))

    @property
    def qdata(self) -> Tensor:
        return self._qdata

    @property
    def scale_e8m0(self) -> Tensor:
        return self._scale

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        tracing = _is_tracing_tensor(self._qdata)
        bs = self.block_size
        if (
            not tracing
            and self._qdata.device.type == "cuda"
            and out_dtype in (tp.float32, tp.float16, tp.bfloat16)
            and hasattr(tp._C, "_mxfp8_dequant")
        ):
            return tp._C._mxfp8_dequant(
                self._qdata, self._scale, bs, _out_dtype_code(out_dtype)
            )
        N, K = self._base_shape
        vals = self._qdata.to(tp.float32).reshape(N, K // bs, bs)
        scale = _scale_from_e8m0(self._scale, tp.float32)
        return (vals * scale.unsqueeze(-1)).reshape(N, K).to(out_dtype)

    def _narrow_rows(self, start, length):
        return self._derive(
            payload={
                "_qdata": self._qdata.narrow(0, start, length),
                "_scale": self._scale.narrow(0, start, length),
            },
            base_shape=(length, self._base_shape[1]),
            shape=(length, self._base_shape[1]),
        )

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        batch = tuple(input.shape[:-1])
        N, K = self._base_shape
        x = input.reshape(-1, K)
        M = int(x.shape[0])
        bs = self.block_size
        tracing = _is_tracing_tensor(input) or _is_tracing_tensor(self._qdata)
        if (
            not tracing
            and input.device.type == "cuda"
            and self._qdata.device.type == "cuda"
            and input.dtype in (tp.bfloat16, tp.float16)
            and 1 <= M <= 16
            and K % 32 == 0
            and bs >= 16
            and bs % 16 == 0
            and hasattr(tp._C, "_mxfp8_gemv")
        ):
            out = tp._C._mxfp8_gemv(x.contiguous(), self._qdata, self._scale, bs)
            out = out.reshape(*batch, N)
            if bias is not None:
                out = out + bias
            return out
        dense = self._dequantize_canonical(input.dtype)
        out = F.linear(x, dense, bias)
        return out.reshape(*batch, N)

    @classmethod
    def _cat_tensors(cls, tensors, dim):
        if dim not in (0, -2):
            return None
        if any(tuple(t._base_shape[1:]) != tuple(tensors[0]._base_shape[1:]) for t in tensors):
            return None
        qdata = tp.cat([t._qdata for t in tensors], dim=0)
        scale = tp.cat([t._scale for t in tensors], dim=0)
        return cls._from_payload(
            {"_qdata": qdata, "_scale": scale},
            (sum(t._base_shape[0] for t in tensors), tensors[0]._base_shape[1]),
            None,
            tensors[0]._logical_dtype,
            tensors[0]._config,
            False,
        )


# ---------------------------------------------------------------------------
# NF4Tensor (QLoRA NormalFloat4 + optional double quantization, ~4.125 b/w)
# ---------------------------------------------------------------------------


class NF4Tensor(QuantizedWeightTensor):
    """QLoRA NormalFloat4 weight with optional double-quantized block scales."""

    format = "nf4"
    bits = 4.125
    _payload_attrs = ("_qdata", "_scale", "_zero")

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        block_size: int = 64,
        *,
        double_quant: bool = True,
        dtype=None,
    ) -> "NF4Tensor":
        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("NF4Tensor.from_float expects a 2-D Tensor")
        N, K = int(weight.shape[0]), int(weight.shape[1])
        bs = int(block_size)
        if bs <= 0 or bs % 2 != 0 or K % bs != 0:
            raise ValueError(f"NF4Tensor requires K % block_size == 0, got K={K}, block_size={bs}")
        w = weight.detach().contiguous()
        logical_dtype = _logical_dtype_for(w, dtype)
        if w.device.type == "cuda" and hasattr(tp._C, "_nf4_pack"):
            packed, scale_out, zero_out = tp._C._nf4_pack(w, bs, bool(double_quant))
            if double_quant:
                payload = {"_qdata": packed, "_scale": scale_out, "_zero": zero_out}
            else:
                payload = {
                    "_qdata": packed,
                    "_scale": scale_out.to(logical_dtype).contiguous(),
                    "_zero": None,
                }
        else:
            num_blocks_row = K // bs
            blocks = w.to(tp.float32).reshape(N, num_blocks_row, bs)
            absmax = blocks.abs().amax(dim=-1).clamp(min=1e-12)
            norm = (blocks / absmax.unsqueeze(-1)).clamp(-1.0, 1.0)
            # Quantize to 16-level NF4 codebook via vectorized bucketize.
            code = _encode_nf4_tensor(norm, dtype=tp.uint8)
            packed = _pack_nibbles(code.reshape(N, K))
            if double_quant:
                # Quantize per-row block scales [N, num_blocks_row] to uint8 with
                # a per-row FP32 second-level scale [N, 1].
                s2 = (absmax.amax(dim=-1, keepdim=True) / 255.0).clamp(min=1e-12)
                s1_u8 = tp.round(absmax / s2).clamp(1.0, 255.0).to(tp.uint8)
                payload = {"_qdata": packed, "_scale": s1_u8.contiguous(), "_zero": s2.to(tp.float32).contiguous()}
            else:
                payload = {"_qdata": packed, "_scale": absmax.to(logical_dtype).contiguous(), "_zero": None}
        return cls._from_payload(
            payload,
            (N, K),
            None,
            logical_dtype,
            {"block_size": bs, "double_quant": bool(double_quant)},
            False,
        )

    @property
    def block_size(self) -> int:
        return int(self._config.get("block_size", 64))

    @property
    def double_quant(self) -> bool:
        return bool(self._config.get("double_quant", True))

    def _effective_scales(self) -> Tensor:
        if self.double_quant and self._zero is not None:
            return self._scale.to(tp.float32) * self._zero.to(tp.float32)
        return self._scale.to(tp.float32)

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        tracing = _is_tracing_tensor(self._qdata)
        bs = self.block_size
        if (
            not tracing
            and self._qdata.device.type == "cuda"
            and out_dtype in (tp.float32, tp.float16, tp.bfloat16)
            and hasattr(tp._C, "_nf4_dequant")
        ):
            zero_arg = self._zero if self.double_quant else None
            return tp._C._nf4_dequant(
                self._qdata, self._scale, zero_arg, bs, _out_dtype_code(out_dtype)
            )
        N, K = self._base_shape
        low = (self._qdata & 0x0F).to(tp.int32)
        high = ((self._qdata >> 4) & 0x0F).to(tp.int32)
        codes = tp.stack([low, high], dim=-1).reshape(N, K)
        # 4-level balanced binary tree decode: zero LUT loads, 100% Stax-fusible.
        b0 = (codes & 1) != 0
        b1 = (codes & 2) != 0
        b2 = (codes & 4) != 0
        b3 = (codes & 8) != 0
        l = _NF4_LEVELS
        p0 = tp.where(b0, l[1], l[0])
        p1 = tp.where(b0, l[3], l[2])
        p2 = tp.where(b0, l[5], l[4])
        p3 = tp.where(b0, l[7], l[6])
        p4 = tp.where(b0, l[9], l[8])
        p5 = tp.where(b0, l[11], l[10])
        p6 = tp.where(b0, l[13], l[12])
        p7 = tp.where(b0, l[15], l[14])
        q0 = tp.where(b1, p1, p0)
        q1 = tp.where(b1, p3, p2)
        q2 = tp.where(b1, p5, p4)
        q3 = tp.where(b1, p7, p6)
        r0 = tp.where(b2, q1, q0)
        r1 = tp.where(b2, q3, q2)
        vals = tp.where(b3, r1, r0).to(tp.float32).reshape(N, K // bs, bs)
        scales = self._effective_scales()
        return (vals * scales.unsqueeze(-1)).reshape(N, K).to(out_dtype)

    def _narrow_rows(self, start, length):
        payload = {
            "_qdata": self._qdata.narrow(0, start, length),
            "_scale": self._scale.narrow(0, start, length),
            "_zero": self._zero.narrow(0, start, length) if self._zero is not None else None,
        }
        return self._derive(
            payload=payload,
            base_shape=(length, self._base_shape[1]),
            shape=(length, self._base_shape[1]),
        )

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        batch = tuple(input.shape[:-1])
        N, K = self._base_shape
        x = input.reshape(-1, K)
        M = int(x.shape[0])
        bs = self.block_size
        tracing = _is_tracing_tensor(input) or _is_tracing_tensor(self._qdata)
        if (
            not tracing
            and input.device.type == "cuda"
            and self._qdata.device.type == "cuda"
            and input.dtype in (tp.bfloat16, tp.float16)
            and 1 <= M <= 16
            and K % 64 == 0
            and bs >= 16
            and bs % 16 == 0
            and hasattr(tp._C, "_nf4_gemv")
        ):
            zero_arg = self._zero if self.double_quant else None
            out = tp._C._nf4_gemv(
                x.contiguous(), self._qdata, self._scale, zero_arg, bs
            )
            out = out.reshape(*batch, N)
            if bias is not None:
                out = out + bias
            return out
        dense = self._dequantize_canonical(input.dtype)
        out = F.linear(x, dense, bias)
        return out.reshape(*batch, N)

    @classmethod
    def _cat_tensors(cls, tensors, dim):
        if dim not in (0, -2):
            return None
        if any(tuple(t._base_shape[1:]) != tuple(tensors[0]._base_shape[1:]) for t in tensors):
            return None
        qdata = tp.cat([t._qdata for t in tensors], dim=0)
        scale = tp.cat([t._scale for t in tensors], dim=0)
        zero = (
            tp.cat([t._zero for t in tensors], dim=0)
            if tensors[0]._zero is not None
            else None
        )
        return cls._from_payload(
            {"_qdata": qdata, "_scale": scale, "_zero": zero},
            (sum(t._base_shape[0] for t in tensors), tensors[0]._base_shape[1]),
            None,
            tensors[0]._logical_dtype,
            tensors[0]._config,
            False,
        )


for _nextgen_cls in (NVFP4Tensor, MXFP4Tensor, MXFP8Tensor, NF4Tensor):
    _register_format(_nextgen_cls)


# ---------------------------------------------------------------------------
# Configs & quantize_() handlers
# ---------------------------------------------------------------------------


@dataclass
class NVFP4WeightOnlyConfig:
    """Configuration for NVFP4 (E2M1 + E4M3 block-16) weight-only quantization."""

    tensor_subclass: bool = True


@dataclass
class MXFP4WeightOnlyConfig:
    """Configuration for OCP Microscaling MXFP4 (E2M1 + E8M0 block-32) weights."""

    block_size: int = 32
    tensor_subclass: bool = True


@dataclass
class MXFP8WeightOnlyConfig:
    """Configuration for OCP Microscaling MXFP8 (E4M3 + E8M0 block-32) weights."""

    block_size: int = 32
    tensor_subclass: bool = True


@dataclass
class NF4WeightOnlyConfig:
    """Configuration for QLoRA NormalFloat4 weight-only quantization."""

    block_size: int = 64
    double_quant: bool = True
    tensor_subclass: bool = True


nvfp4_weight_only = NVFP4WeightOnlyConfig
mxfp4_weight_only = MXFP4WeightOnlyConfig
mxfp8_weight_only = MXFP8WeightOnlyConfig
nf4_weight_only = NF4WeightOnlyConfig


@register_quantize_module_handler(NVFP4WeightOnlyConfig)
def _nvfp4_transform(module, config):
    if not isinstance(module, nn.Linear):
        return module
    module.weight = NVFP4Tensor.from_float(module.weight.detach())
    return module


@register_quantize_module_handler(MXFP4WeightOnlyConfig)
def _mxfp4_transform(module, config):
    if not isinstance(module, nn.Linear):
        return module
    module.weight = MXFP4Tensor.from_float(
        module.weight.detach(), block_size=config.block_size
    )
    return module


@register_quantize_module_handler(MXFP8WeightOnlyConfig)
def _mxfp8_transform(module, config):
    if not isinstance(module, nn.Linear):
        return module
    module.weight = MXFP8Tensor.from_float(
        module.weight.detach(), block_size=config.block_size
    )
    return module


@register_quantize_module_handler(NF4WeightOnlyConfig)
def _nf4_transform(module, config):
    if not isinstance(module, nn.Linear):
        return module
    module.weight = NF4Tensor.from_float(
        module.weight.detach(),
        block_size=config.block_size,
        double_quant=config.double_quant,
    )
    return module
