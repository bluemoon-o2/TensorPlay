"""Quantized KV Cache (FP8 / INT8 / INT4) with native CUDA FP8 decode attention.

Supports:
* ``quant_dtype="fp8"``: stores K and V in ``float8_e4m3fn`` with per-head
  FP32 scales (2x memory compression vs BF16/FP16) and dispatches decode
  attention directly to the native CUDA ``_fp8_kv_attention`` kernel.
* ``quant_dtype="int8"``: stores K and V in symmetric ``int8`` with per-token
  scales (2x memory compression).
* ``quant_dtype="int4"``: packs 2 signed 4-bit codes per ``uint8`` byte along
  head_dim with per-token scales (~3.8x-4.0x memory compression).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.nn import functional as F

__all__ = ["QuantizedKVCache"]


class QuantizedKVCache(nn.Module):
    """Multi-layer quantized KV cache for LLM inference serving."""

    def __init__(
        self,
        quant_dtype: str = "fp8",
        *,
        max_seq_len: Optional[int] = None,
        fp8_scale_headroom: float = 2.0,
    ):
        super().__init__()
        if quant_dtype not in ("fp8", "int8", "int4"):
            raise ValueError(
                f"QuantizedKVCache quant_dtype must be 'fp8', 'int8', or 'int4', got {quant_dtype!r}"
            )
        if float(fp8_scale_headroom) < 1.0:
            raise ValueError(
                f"fp8_scale_headroom must be >= 1.0, got {fp8_scale_headroom}"
            )
        self.quant_dtype = quant_dtype
        self.max_seq_len = max_seq_len
        self.fp8_scale_headroom = float(fp8_scale_headroom)
        self._layers: Dict[int, dict] = {}

    def reset(self) -> None:
        self._layers.clear()

    def seq_len(self, layer_idx: int = 0) -> int:
        entry = self._layers.get(layer_idx)
        return 0 if entry is None else int(entry["seq_len"])

    @staticmethod
    def _quant_fp8(t: Tensor, headroom: float = 2.0) -> Tuple[Tensor, Tensor]:
        # t: [B, H, S, D] -> per-(B, H) scale [B, H] matching _fp8_kv_attention.
        tf = t.to(tp.float32)
        peak = tf.abs().amax(dim=(-2, -1)).clamp(min=1e-12)
        scale = (peak * float(headroom)) / 448.0
        q = (tf / scale.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(
            tp.float8_e4m3fn
        ).contiguous()
        return q, scale.to(tp.float32).contiguous()

    @staticmethod
    def _quant_int8(t: Tensor) -> Tuple[Tensor, Tensor]:
        tf = t.to(tp.float32)
        scale = (tf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        q = tp.round(tf / scale).clamp(-127.0, 127.0).to(tp.int8).contiguous()
        return q, scale.to(t.dtype).contiguous()

    @staticmethod
    def _quant_int4(t: Tensor) -> Tuple[Tensor, Tensor]:
        B, H, S, D = t.shape
        if D % 2 != 0:
            raise ValueError(f"int4 KV cache requires even head_dim, got {D}")
        tf = t.to(tp.float32)
        scale = (tf.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
        codes = (tp.round(tf / scale).clamp(-8.0, 7.0) + 8.0).to(tp.uint8)
        pairs = codes.reshape(B, H, S, D // 2, 2)
        packed = ((pairs[..., 0] & 0x0F) | ((pairs[..., 1] & 0x0F) << 4)).contiguous()
        return packed, scale.to(t.dtype).contiguous()

    @staticmethod
    def _dequant_int4(packed: Tensor, scale: Tensor, out_dtype) -> Tensor:
        B, H, S, half_d = packed.shape
        low = (packed & 0x0F).to(tp.float32) - 8.0
        high = ((packed >> 4) & 0x0F).to(tp.float32) - 8.0
        vals = tp.stack([low, high], dim=-1).reshape(B, H, S, half_d * 2)
        return (vals * scale.to(tp.float32)).to(out_dtype)

    @tp.no_grad()
    def update(self, layer_idx: int, key: Tensor, value: Tensor) -> int:
        """Append ``key`` and ``value`` of shape ``[B, H_kv, S_new, D]`` to ``layer_idx``."""
        if key.dim() != 4 or value.dim() != 4:
            raise ValueError("QuantizedKVCache.update expects 4-D [B, H, S, D] tensors")
        B, H, S_new, D = [int(v) for v in key.shape]
        entry = self._layers.get(layer_idx)

        if self.quant_dtype == "fp8":
            if entry is None:
                kq, ks = self._quant_fp8(key, self.fp8_scale_headroom)
                vq, vs = self._quant_fp8(value, self.fp8_scale_headroom)
                if self.max_seq_len is not None and S_new <= self.max_seq_len:
                    k_buf = tp.empty((B, H, self.max_seq_len, D), dtype=tp.float8_e4m3fn, device=key.device)
                    v_buf = tp.empty((B, H, self.max_seq_len, D), dtype=tp.float8_e4m3fn, device=value.device)
                    k_buf[:, :, :S_new, :].copy_(kq)
                    v_buf[:, :, :S_new, :].copy_(vq)
                    kq, vq = k_buf, v_buf
                self._layers[layer_idx] = {
                    "k": kq, "v": vq, "ks": ks, "vs": vs,
                    "seq_len": S_new, "head_dim": D, "logical_dtype": key.dtype,
                    "preallocated": self.max_seq_len is not None and S_new <= self.max_seq_len,
                }
            else:
                # Fully on-device scale update with zero host synchronization.
                # Heads whose new chunk stays within the existing scale headroom
                # have ratio == 1.0 (lossless E4M3 round-trip); only overflowing
                # heads grow their scale and rescale cached entries in place.
                old_ks, old_vs = entry["ks"], entry["vs"]
                cur_len = int(entry["seq_len"])
                new_len = cur_len + S_new
                prealloc = bool(entry.get("preallocated", False)) and new_len <= int(entry["k"].shape[2])
                k_active = entry["k"][:, :, :cur_len, :] if entry.get("preallocated", False) else entry["k"]
                v_active = entry["v"][:, :, :cur_len, :] if entry.get("preallocated", False) else entry["v"]

                kf = key.to(tp.float32)
                vf = value.to(tp.float32)
                k_new_peak = kf.abs().amax(dim=(-2, -1))
                v_new_peak = vf.abs().amax(dim=(-2, -1))

                headroom = self.fp8_scale_headroom
                ks_grown = (k_new_peak * headroom / 448.0).clamp(min=1e-12)
                vs_grown = (v_new_peak * headroom / 448.0).clamp(min=1e-12)
                ks = tp.where(k_new_peak > (old_ks * 448.0), ks_grown, old_ks).contiguous()
                vs = tp.where(v_new_peak > (old_vs * 448.0), vs_grown, old_vs).contiguous()

                k_ratio = (old_ks / ks).unsqueeze(-1).unsqueeze(-1)
                v_ratio = (old_vs / vs).unsqueeze(-1).unsqueeze(-1)
                k_prev_scaled = (k_active.to(tp.float32) * k_ratio).clamp(-448.0, 448.0).to(tp.float8_e4m3fn)
                v_prev_scaled = (v_active.to(tp.float32) * v_ratio).clamp(-448.0, 448.0).to(tp.float8_e4m3fn)
                kq_new = (kf / ks.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(tp.float8_e4m3fn)
                vq_new = (vf / vs.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(tp.float8_e4m3fn)

                if prealloc:
                    entry["k"][:, :, :cur_len, :].copy_(k_prev_scaled)
                    entry["k"][:, :, cur_len:new_len, :].copy_(kq_new)
                    entry["v"][:, :, :cur_len, :].copy_(v_prev_scaled)
                    entry["v"][:, :, cur_len:new_len, :].copy_(vq_new)
                    kq, vq = entry["k"], entry["v"]
                else:
                    kq = tp.cat([k_prev_scaled, kq_new], dim=2).contiguous()
                    vq = tp.cat([v_prev_scaled, vq_new], dim=2).contiguous()
                entry["k"], entry["ks"] = kq, ks
                entry["v"], entry["vs"] = vq, vs
                entry["seq_len"] = new_len
                entry["preallocated"] = prealloc
        elif self.quant_dtype == "int8":
            kq, ks = self._quant_int8(key)
            vq, vs = self._quant_int8(value)
            if entry is None:
                prealloc = self.max_seq_len is not None and S_new <= self.max_seq_len
                if prealloc:
                    k_buf = tp.empty((B, H, self.max_seq_len, D), dtype=kq.dtype, device=key.device)
                    v_buf = tp.empty((B, H, self.max_seq_len, D), dtype=vq.dtype, device=value.device)
                    ks_buf = tp.empty((B, H, self.max_seq_len, 1), dtype=ks.dtype, device=key.device)
                    vs_buf = tp.empty((B, H, self.max_seq_len, 1), dtype=vs.dtype, device=value.device)
                    k_buf[:, :, :S_new, :].copy_(kq)
                    v_buf[:, :, :S_new, :].copy_(vq)
                    ks_buf[:, :, :S_new, :].copy_(ks)
                    vs_buf[:, :, :S_new, :].copy_(vs)
                    kq, vq, ks, vs = k_buf, v_buf, ks_buf, vs_buf
                self._layers[layer_idx] = {
                    "k": kq, "v": vq, "ks": ks, "vs": vs,
                    "seq_len": S_new, "head_dim": D, "logical_dtype": key.dtype,
                    "preallocated": prealloc,
                }
            else:
                cur_len = int(entry["seq_len"])
                new_len = cur_len + S_new
                if entry.get("preallocated", False) and new_len <= int(entry["k"].shape[2]):
                    entry["k"][:, :, cur_len:new_len, :].copy_(kq)
                    entry["v"][:, :, cur_len:new_len, :].copy_(vq)
                    entry["ks"][:, :, cur_len:new_len, :].copy_(ks)
                    entry["vs"][:, :, cur_len:new_len, :].copy_(vs)
                    entry["seq_len"] = new_len
                else:
                    k_prev, v_prev = self._active_kv(layer_idx)
                    ks_prev = entry["ks"][:, :, :cur_len, :] if entry.get("preallocated", False) else entry["ks"]
                    vs_prev = entry["vs"][:, :, :cur_len, :] if entry.get("preallocated", False) else entry["vs"]
                    entry["k"] = tp.cat([k_prev, kq], dim=2).contiguous()
                    entry["v"] = tp.cat([v_prev, vq], dim=2).contiguous()
                    entry["ks"] = tp.cat([ks_prev, ks], dim=2).contiguous()
                    entry["vs"] = tp.cat([vs_prev, vs], dim=2).contiguous()
                    entry["seq_len"] = int(entry["k"].shape[2])
                    entry["preallocated"] = False
        else:  # int4
            kq, ks = self._quant_int4(key)
            vq, vs = self._quant_int4(value)
            if entry is None:
                prealloc = self.max_seq_len is not None and S_new <= self.max_seq_len
                if prealloc:
                    k_buf = tp.empty((B, H, self.max_seq_len, int(kq.shape[3])), dtype=kq.dtype, device=key.device)
                    v_buf = tp.empty((B, H, self.max_seq_len, int(vq.shape[3])), dtype=vq.dtype, device=value.device)
                    ks_buf = tp.empty((B, H, self.max_seq_len, int(ks.shape[3])), dtype=ks.dtype, device=key.device)
                    vs_buf = tp.empty((B, H, self.max_seq_len, int(vs.shape[3])), dtype=vs.dtype, device=value.device)
                    k_buf[:, :, :S_new, :].copy_(kq)
                    v_buf[:, :, :S_new, :].copy_(vq)
                    ks_buf[:, :, :S_new, :].copy_(ks)
                    vs_buf[:, :, :S_new, :].copy_(vs)
                    kq, vq, ks, vs = k_buf, v_buf, ks_buf, vs_buf
                self._layers[layer_idx] = {
                    "k": kq, "v": vq, "ks": ks, "vs": vs,
                    "seq_len": S_new, "head_dim": D, "logical_dtype": key.dtype,
                    "preallocated": prealloc,
                }
            else:
                cur_len = int(entry["seq_len"])
                new_len = cur_len + S_new
                if entry.get("preallocated", False) and new_len <= int(entry["k"].shape[2]):
                    entry["k"][:, :, cur_len:new_len, :].copy_(kq)
                    entry["v"][:, :, cur_len:new_len, :].copy_(vq)
                    entry["ks"][:, :, cur_len:new_len, :].copy_(ks)
                    entry["vs"][:, :, cur_len:new_len, :].copy_(vs)
                    entry["seq_len"] = new_len
                else:
                    k_prev, v_prev = self._active_kv(layer_idx)
                    ks_prev = entry["ks"][:, :, :cur_len, :] if entry.get("preallocated", False) else entry["ks"]
                    vs_prev = entry["vs"][:, :, :cur_len, :] if entry.get("preallocated", False) else entry["vs"]
                    entry["k"] = tp.cat([k_prev, kq], dim=2).contiguous()
                    entry["v"] = tp.cat([v_prev, vq], dim=2).contiguous()
                    entry["ks"] = tp.cat([ks_prev, ks], dim=2).contiguous()
                    entry["vs"] = tp.cat([vs_prev, vs], dim=2).contiguous()
                    entry["seq_len"] = int(entry["k"].shape[2])
                    entry["preallocated"] = False
        return self._layers[layer_idx]["seq_len"]

    def _active_kv(self, layer_idx: int) -> Tuple[Tensor, Tensor]:
        entry = self._layers[layer_idx]
        if entry.get("preallocated", False):
            s = int(entry["seq_len"])
            return entry["k"][:, :, :s, :], entry["v"][:, :, :s, :]
        return entry["k"], entry["v"]

    def get_dequantized(self, layer_idx: int, dtype=None) -> Tuple[Tensor, Tensor]:
        entry = self._layers[layer_idx]
        dt = dtype if dtype is not None else entry["logical_dtype"]
        k_raw, v_raw = self._active_kv(layer_idx)
        s = int(entry["seq_len"])
        prealloc = bool(entry.get("preallocated", False))
        if self.quant_dtype == "fp8":
            k = (k_raw.to(tp.float32) * entry["ks"].unsqueeze(-1).unsqueeze(-1)).to(dt)
            v = (v_raw.to(tp.float32) * entry["vs"].unsqueeze(-1).unsqueeze(-1)).to(dt)
            return k, v
        ks = entry["ks"][:, :, :s, :] if prealloc else entry["ks"]
        vs = entry["vs"][:, :, :s, :] if prealloc else entry["vs"]
        if self.quant_dtype == "int8":
            k = (k_raw.to(tp.float32) * ks.to(tp.float32)).to(dt)
            v = (v_raw.to(tp.float32) * vs.to(tp.float32)).to(dt)
            return k, v
        return (
            self._dequant_int4(k_raw, ks, dt),
            self._dequant_int4(v_raw, vs, dt),
        )

    def attention(
        self,
        layer_idx: int,
        query: Tensor,
        *,
        scale: Optional[float] = None,
        is_causal: bool = False,
    ) -> Tensor:
        """Compute attention of ``query`` ``[B, H_q, S_q, D]`` over cached KV.

        When ``quant_dtype="fp8"`` on CUDA with decode query ``S_q == 1``,
        head width 128, and GQA group ratio 4 (``H_q == 4 * H_kv``), dispatches
        directly to the native CUDA ``_fp8_kv_attention`` kernel without
        dequantizing K/V to HBM.
        """
        if query.dim() != 4:
            raise ValueError(
                f"QuantizedKVCache.attention expects a 4-D [B, H_q, S_q, D] query, got {query.dim()}-D"
            )
        entry = self._layers[layer_idx]
        seq_len = int(entry["seq_len"])
        if seq_len <= 0:
            raise ValueError(f"QuantizedKVCache layer {layer_idx} is empty")
        B_q = int(query.shape[0])
        h_q = int(query.shape[1])
        s_q = int(query.shape[2])
        D = int(query.shape[-1])
        B_kv = int(entry["k"].shape[0])
        h_kv = int(entry["k"].shape[1])
        d_kv = int(entry["head_dim"])
        if B_q != B_kv:
            raise ValueError(
                f"QuantizedKVCache batch mismatch: query B={B_q} vs cache B={B_kv}"
            )
        if D != d_kv:
            raise ValueError(
                f"QuantizedKVCache head_dim mismatch: query D={D} vs cache D={d_kv}"
            )
        if h_q < h_kv or h_q % h_kv != 0:
            raise ValueError(
                f"QuantizedKVCache requires H_q ({h_q}) to be a positive multiple of H_kv ({h_kv})"
            )
        sm_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
        if (
            self.quant_dtype == "fp8"
            and not is_causal
            and query.device.type == "cuda"
            and entry["k"].device == query.device
            and entry["ks"].device == query.device
            and query.dtype in (tp.bfloat16, tp.float16)
            and entry["k"].dtype == tp.float8_e4m3fn
            and entry["v"].dtype == tp.float8_e4m3fn
            and s_q == 1
            and D == 128
            and h_q == h_kv * 4
            and int(entry["ks"].numel()) == B_kv * h_kv
            and int(entry["vs"].numel()) == B_kv * h_kv
            and hasattr(tp._C, "_fp8_kv_attention")
        ):
            k_raw, v_raw = self._active_kv(layer_idx)
            out = tp._C._fp8_kv_attention(
                query.contiguous(),
                k_raw.contiguous(),
                v_raw.contiguous(),
                entry["ks"].contiguous(),
                entry["vs"].contiguous(),
                sm_scale,
            )
            return out[0] if isinstance(out, (tuple, list)) else out
        k, v = self.get_dequantized(layer_idx, dtype=query.dtype)
        enable_gqa = h_q != h_kv
        return F.scaled_dot_product_attention(
            query, k, v, is_causal=is_causal, scale=sm_scale, enable_gqa=enable_gqa
        )

    def memory_bytes(self) -> int:
        total = 0
        for entry in self._layers.values():
            for key in ("k", "v", "ks", "vs"):
                t = entry[key]
                total += int(t.numel() * t.element_size())
        return total

    def dense_equivalent_bytes(self, elem_size: int = 2) -> int:
        total = 0
        for entry in self._layers.values():
            k = entry["k"]
            B, H, S = int(k.shape[0]), int(k.shape[1]), int(entry["seq_len"])
            D = int(entry["head_dim"])
            total += 2 * B * H * S * D * elem_size
        return total

    def compression_ratio(self, elem_size: int = 2) -> float:
        used = self.memory_bytes()
        if used == 0:
            return 1.0
        return float(self.dense_equivalent_bytes(elem_size)) / float(used)
