"""Decode attention against an eight-bit key and value cache.

The cache holds E4M3 bytes and one float scale per cache head:

    k[b, h, t, d] = e4m3(byte[b, h, t, d]) * k_scale[b, h]

:func:`attention` answers one query row per head against the whole cached
sequence in a single fused pass, so nothing wide is ever materialized and the
scores never leave the device.  Query heads are grouped four to a cache head,
which is what lets one cache byte serve four queries.
"""

import numpy as np

import tensorplay as tp

__all__ = ["quantize", "dequantize", "attention"]

GROUP = 4
WIDTH = 128


def _upload(array, dtype, device):
    result = tp.tensor(np.ascontiguousarray(array), dtype=dtype)
    return result.cuda() if str(device).startswith("cuda") else result


def quantize(cache_fp8):
    """Per-head E4M3 re-quantization of a ``[..., 128]`` cache.

    Returns ``(packed, scale)`` where ``packed`` keeps the shape of the input
    and ``scale`` is ``[batch, heads]`` float32.  One scale per head is what the
    fused kernel reads, so the cache stays four bytes a key instead of eight.
    """
    if isinstance(cache_fp8, tp.Tensor):
        if cache_fp8.shape[-1] != WIDTH:
            raise ValueError("quantize expects a trailing width of 128")
        if cache_fp8.dim() < 2:
            raise ValueError("quantize expects at least one batch and one head axis")
        wide = cache_fp8.detach().to(tp.float32)
        lead = tuple(wide.shape[:-1])
        peak = wide.abs().amax(dim=(-1, -2), keepdim=True)
        min_scale = float(np.finfo(np.float32).tiny)
        scale = (peak / 448.0).clamp(min=min_scale)
        packed = (wide / scale).clamp(-448.0, 448.0).to(tp.float8_e4m3fn)
        return packed, scale.reshape(lead[:-1]).contiguous()

    wide = np.asarray(cache_fp8, dtype=np.float32)
    if wide.shape[-1] != WIDTH:
        raise ValueError("quantize expects a trailing width of 128")
    if wide.ndim < 2:
        raise ValueError("quantize expects at least one batch and one head axis")
    lead = wide.shape[:-1]
    peak = np.max(np.abs(wide), axis=(-1, -2), keepdims=True)
    scale = np.maximum(peak / 448.0, np.finfo(np.float32).tiny)
    narrow = (wide / scale).astype(np.float32)
    return (_upload(narrow, tp.float8_e4m3fn, "cpu"),
            _upload(scale.reshape(lead[:-1]), tp.float32, "cpu"))


def dequantize(packed, scale):
    """Wide reference decode, ``packed * scale[..., None]``."""
    wide = packed.detach().to(tp.float32)
    values = scale.detach().to(tp.float32)
    trailing = (1,) * (wide.dim() - values.dim())
    out = wide * values.reshape(tuple(values.shape) + trailing)
    return out.cpu().numpy().astype(np.float32)


def attention(query, key, value, k_scale, v_scale, scale=-1.0):
    """One query row per head against an E4M3 cache.

    ``query`` is ``[batch, heads, 1, 128]``; ``key`` and ``value`` are
    ``[batch, heads // 4, seq, 128]`` E4M3; the scales are ``[batch, heads // 4]``
    floats.  ``scale`` defaults to ``1 / sqrt(128)``.
    """
    return tp._C._fp8_kv_attention(query, key, value, k_scale, v_scale, float(scale))
