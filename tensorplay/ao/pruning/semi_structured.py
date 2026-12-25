"""2:4 Semi-Structured Sparsity, Sparse-Quantized weights & Wanda pruning.

Provides:

* :class:`SemiStructured24Tensor` — composable :class:`QuantizedWeightTensor`
  storing real 2:4 compressed weights (50% non-zero values + packed 2-bit
  position indices = 1.78x compression vs BF16, or 3.20x compression when
  combined with INT8 value quantization ``quantize_values="int8"``).
* :class:`Sparse24Config` / :func:`sparse_24` — one-call 2:4 pruning via
  ``quantize_`` or ``sparsify_`` supporting both magnitude pruning and
  **Wanda** (activation-weighted ``|W_ij| * ||X_j||_2``, Sun et al. 2023).
* :func:`sparsify_` — unified config-driven sparsity entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.nn import functional as F

from tensorplay.ao.quantization.quantize_api import (
    quantize_,
    register_quantize_module_handler,
)
from tensorplay.ao.quantization.quantized_weight import (
    QuantizedWeightTensor,
    _is_tracing_tensor,
    _logical_dtype_for,
    _register_format,
)

__all__ = [
    "SemiStructured24Tensor",
    "Sparse24Config",
    "sparse_24",
    "WandaObserver",
    "WandaObservedLinear",
    "sparsify_",
]


def _select_24_indices(score: Tensor) -> Tensor:
    """For each group of 4 along the last dim, return sorted top-2 indices ``[N, K//4, 2]``."""
    N, K = int(score.shape[0]), int(score.shape[1])
    if K % 4 != 0:
        raise ValueError(f"2:4 semi-structured sparsity requires K % 4 == 0, got K={K}")
    groups = score.reshape(N, K // 4, 4)
    _, top2 = tp.topk(groups, k=2, dim=-1, largest=True, sorted=False)
    # Sort the 2 indices so idx0 < idx1 within each 4-element group.
    lo = tp.minimum(top2[:, :, 0], top2[:, :, 1])
    hi = tp.maximum(top2[:, :, 0], top2[:, :, 1])
    return tp.stack([lo, hi], dim=-1)  # [N, K//4, 2] int64 in 0..3


def _pack_24_metadata(indices: Tensor) -> Tensor:
    """Pack ``[N, K//4, 2]`` indices (0..3) into ``[N, K//8]`` uint8 (4 bits/group)."""
    N, num_groups, _ = indices.shape
    # 4-bit code per group: (lo & 3) | ((hi & 3) << 2)
    nibbles = ((indices[:, :, 0] & 3) | ((indices[:, :, 1] & 3) << 2)).to(tp.uint8)
    if num_groups % 2 != 0:
        nibbles = tp.cat(
            [nibbles, tp.zeros((N, 1), dtype=tp.uint8, device=nibbles.device)], dim=1
        )
    pairs = nibbles.reshape(N, -1, 2)
    return (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).contiguous()


def _unpack_24_metadata(meta: Tensor, num_groups: int) -> Tensor:
    """Unpack ``[N, ceil(num_groups/2)]`` uint8 back to ``[N, num_groups, 2]`` int64."""
    N = int(meta.shape[0])
    low = meta & 0x0F
    high = (meta >> 4) & 0x0F
    nibbles = tp.stack([low, high], dim=-1).reshape(N, -1)[:, :num_groups]
    idx0 = (nibbles & 3).to(tp.int64)
    idx1 = ((nibbles >> 2) & 3).to(tp.int64)
    return tp.stack([idx0, idx1], dim=-1)


def _build_native_24_meta(scale_u8: Tensor, rows: int, cols: int) -> Tensor:
    """Convert ``[N, K//8]`` uint8 2:4 metadata to native ``[N, K//16]`` int16 layout."""
    meta_cols = cols // 16
    meta_linear = scale_u8.contiguous().view(tp.int16).reshape(rows, meta_cols)
    use_interleaved = (
        rows >= 32 and rows % 32 == 0 and meta_cols >= 2 and meta_cols % 2 == 0
    )
    if not use_interleaved:
        return meta_linear.contiguous()
    dev = scale_u8.device
    row_idx = tp.arange(rows, dtype=tp.int64, device=dev).unsqueeze(1).expand(rows, meta_cols)
    col_idx = tp.arange(meta_cols, dtype=tp.int64, device=dev).unsqueeze(0).expand(rows, meta_cols)
    dst_row = (row_idx // 32) * 32 + (row_idx % 8) * 4 + (row_idx % 32) // 8
    dst_col = col_idx
    swap_a = (dst_row % 2 == 0) & (dst_col % 2 == 1)
    swap_b = (dst_row % 2 == 1) & (dst_col % 2 == 0)
    final_row = tp.where(swap_a, dst_row + 1, tp.where(swap_b, dst_row - 1, dst_row))
    final_col = tp.where(swap_a, dst_col - 1, tp.where(swap_b, dst_col + 1, dst_col))
    dst_flat = ((final_col // 2) * rows * 2 + final_row * 2 + (final_col % 2)).reshape(-1)
    out_flat = tp.empty(rows * meta_cols, dtype=tp.int16, device=dev)
    out_flat.scatter_(0, dst_flat, meta_linear.reshape(-1))
    return out_flat.reshape(rows, meta_cols).contiguous()


class SemiStructured24Tensor(QuantizedWeightTensor):
    """Composable 2:4 semi-structured sparse (and optionally INT8-quantized) weight.

    Stores:
    * ``_qdata``: ``[N, K // 2]`` surviving non-zero values (float/bf16/fp16, or
      ``int8`` when ``quantize_values="int8"`` for combined 2:4 + INT8).
    * ``_scale``: ``[N, ceil(K / 8)]`` ``uint8`` packed 2:4 index metadata.
    * ``_zero``: optional ``[N, 1]`` float32 per-row scale when ``quantize_values="int8"``.
    """

    format = "sparse24"
    bits = 9.0
    _payload_attrs = ("_qdata", "_scale", "_zero")

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        *,
        importance: Optional[Tensor] = None,
        quantize_values: Optional[str] = None,
        dtype=None,
    ) -> "SemiStructured24Tensor":
        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("SemiStructured24Tensor.from_float expects a 2-D Tensor")
        N, K = int(weight.shape[0]), int(weight.shape[1])
        if K % 4 != 0:
            raise ValueError(f"SemiStructured24Tensor requires K % 4 == 0, got K={K}")
        w = weight.detach().contiguous()
        logical_dtype = _logical_dtype_for(w, dtype)
        score = importance.to(device=w.device, dtype=tp.float32) if importance is not None else w.abs().to(tp.float32)
        idx = _select_24_indices(score)  # [N, K//4, 2]
        grouped = w.reshape(N, K // 4, 4)
        vals = tp.gather(grouped, dim=-1, index=idx).reshape(N, K // 2).contiguous()
        meta = _pack_24_metadata(idx)

        if quantize_values == "int8":
            vf = vals.to(tp.float32)
            row_scale = (vf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
            qvals = tp.round(vf / row_scale).clamp(-127.0, 127.0).to(tp.int8).contiguous()
            payload = {"_qdata": qvals, "_scale": meta, "_zero": row_scale.contiguous()}
            cfg = {"quantize_values": "int8"}
        elif quantize_values is None:
            payload = {"_qdata": vals.to(logical_dtype).contiguous(), "_scale": meta, "_zero": None}
            cfg = {"quantize_values": None}
        else:
            raise ValueError(f"unsupported quantize_values={quantize_values!r} (expected None or 'int8')")
        return cls._from_payload(payload, (N, K), None, logical_dtype, cfg, False)

    @property
    def quantize_values(self) -> Optional[str]:
        return self._config.get("quantize_values", None)

    @property
    def compressed_values(self) -> Tensor:
        return self._qdata

    @property
    def metadata(self) -> Tensor:
        return self._scale

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        N, K = self._base_shape
        num_groups = K // 4
        idx = _unpack_24_metadata(self._scale, num_groups)  # [N, K//4, 2]
        if self.quantize_values == "int8" and self._zero is not None:
            vals = (self._qdata.to(tp.float32) * self._zero.to(tp.float32)).to(out_dtype)
        else:
            vals = self._qdata.to(out_dtype)
        vals_g = vals.reshape(N, num_groups, 2)
        # Differentiable & Stax-friendly 4-way positional reconstruction (zero scatter_ issues).
        i0 = idx[:, :, 0]
        i1 = idx[:, :, 1]
        v0 = vals_g[:, :, 0]
        v1 = vals_g[:, :, 1]
        z = tp.zeros((N, num_groups), dtype=out_dtype, device=self._qdata.device)
        slots = []
        for pos in range(4):
            s = tp.where(i0 == pos, v0, z)
            s = tp.where(i1 == pos, v1, s)
            slots.append(s)
        return tp.stack(slots, dim=-1).reshape(N, K)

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

    def _get_native_meta(self) -> Tensor:
        N, K = self._base_shape
        key = (int(self._scale.data_ptr()), str(self._scale.device), N, K)
        cache = self._fast_cache
        if cache.get("native_meta_key") != key:
            cache["native_meta"] = _build_native_24_meta(self._scale, N, K)
            cache["native_meta_key"] = key
        return cache["native_meta"]

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        batch = tuple(input.shape[:-1])
        N, K = self._base_shape
        x = input.reshape(-1, K)
        tracing = _is_tracing_tensor(input) or _is_tracing_tensor(self._qdata)
        if (
            not tracing
            and input.device.type == "cuda"
            and self._qdata.device.type == "cuda"
            and input.dtype in (tp.float16, tp.bfloat16)
            and K >= 16
            and K % 16 == 0
            and hasattr(tp._C, "_sparse_semi_structured_mm")
        ):
            if self.quantize_values == "int8" and self._zero is not None:
                packed = (
                    self._qdata.to(tp.float32) * self._zero.to(tp.float32)
                ).to(input.dtype).contiguous()
            else:
                packed = (
                    self._qdata
                    if (
                        self._qdata.dtype == input.dtype
                        and self._qdata.is_contiguous()
                    )
                    else self._qdata.to(input.dtype).contiguous()
                )
            native_meta = self._get_native_meta()
            xt = x.t().contiguous()
            if (
                bias is not None
                and bias.device == input.device
                and bias.dtype == input.dtype
                and bias.dim() == 1
                and int(bias.numel()) == N
                and hasattr(tp._C, "_sparse_semi_structured_addmm")
            ):
                out_t = tp._C._sparse_semi_structured_addmm(
                    bias.contiguous(), packed, native_meta, xt
                )
                out = out_t.t().contiguous()
            else:
                out_t = tp._C._sparse_semi_structured_mm(packed, native_meta, xt)
                out = out_t.t().contiguous()
                if bias is not None:
                    out = out + bias.to(out.dtype)
            return out.reshape(*batch, N)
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


_register_format(SemiStructured24Tensor)


class WandaObserver(nn.Module):
    """Streaming O(K) activation L2-norm accumulator for Wanda pruning."""

    def __init__(self, in_features: int, device=None):
        super().__init__()
        self.sum_sq = tp.zeros((in_features,), dtype=tp.float32, device=device)
        self.nsamples = 0

    @tp.no_grad()
    def forward(self, inp: Tensor) -> None:
        flat = inp.detach().reshape(-1, inp.shape[-1]).to(
            device=self.sum_sq.device, dtype=tp.float32
        )
        n = int(flat.shape[0])
        if n == 0:
            return
        self.sum_sq = self.sum_sq + (flat * flat).sum(dim=0)
        self.nsamples += n

    def act_norm(self) -> Tensor:
        if self.nsamples == 0:
            return tp.ones_like(self.sum_sq)
        return tp.sqrt((self.sum_sq / float(self.nsamples)).clamp(min=1e-12))


class WandaObservedLinear(nn.Linear):
    """Linear layer collecting activation L2 norms for Wanda 2:4 pruning."""

    def __init__(self, in_features, out_features, obs: WandaObserver, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=False, device=device, dtype=dtype)
        self.wanda_obs = obs

    def forward(self, input: Tensor) -> Tensor:
        self.wanda_obs(input)
        return F.linear(input, self.weight, self.bias)

    @classmethod
    def from_float(cls, linear: nn.Linear) -> "WandaObservedLinear":
        obs = WandaObserver(linear.in_features, device=linear.weight.device)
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
class Sparse24Config:
    """Configuration for 2:4 semi-structured pruning (magnitude or Wanda).

    Attributes:
        method: ``"magnitude"`` (single-step) or ``"wanda"`` (two-step with
            ``step="prepare"`` -> calibrate -> ``step="convert"``).
        step: ``"apply"`` (for magnitude) or ``"prepare"`` / ``"convert"`` (for wanda).
        quantize_values: optional ``"int8"`` for combined 2:4 + INT8 sparse-quantized
            weights (3.2x compression vs BF16).
    """

    method: str = "magnitude"
    step: str = "apply"
    quantize_values: Optional[str] = None


sparse_24 = Sparse24Config


@register_quantize_module_handler(Sparse24Config)
def _sparse_24_transform(module, config: Sparse24Config):
    if config.method == "wanda":
        if config.step == "prepare":
            if not isinstance(module, nn.Linear):
                return module
            return WandaObservedLinear.from_float(module)
        if config.step == "convert":
            if not isinstance(module, WandaObservedLinear):
                return module
            w = module.weight.detach()
            act_norm = module.wanda_obs.act_norm().to(device=w.device, dtype=tp.float32)
            importance = w.abs().to(tp.float32) * act_norm.unsqueeze(0)
            linear = nn.Linear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                device=w.device,
                dtype=w.dtype,
            )
            linear.weight = SemiStructured24Tensor.from_float(
                w, importance=importance, quantize_values=config.quantize_values
            )
            if module.bias is not None:
                linear.bias = module.bias
            return linear
        raise ValueError(f"sparse_24(method='wanda'): unknown step {config.step!r}")
    if config.method == "magnitude":
        if not isinstance(module, nn.Linear):
            return module
        module.weight = SemiStructured24Tensor.from_float(
            module.weight.detach(), quantize_values=config.quantize_values
        )
        return module
    raise ValueError(f"sparse_24: unknown method {config.method!r} (expected 'magnitude' or 'wanda')")


def sparsify_(
    model: nn.Module,
    config,
    filter_fn: Optional[Callable] = None,
    device=None,
) -> nn.Module:
    """Apply a sparsity configuration (such as ``sparse_24()``) to ``model`` in-place."""
    return quantize_(model, config, filter_fn=filter_fn, device=device)
