"""Scaled dot-product attention for jagged NestedTensor inputs.

For 4-D jagged tensors in head-major layout ``[B, H, j, D]`` on CUDA with
``float16`` or ``bfloat16`` and no explicit attention mask, this routes
directly to the fused varlen FlashAttention-2 kernel
(``_C._flash_attention_forward`` / ``_flash_attention_backward``) with zero
padding and full grouped-query attention (GQA) support.  CPU, ``float32`` /
``float64``, masked, and general cases use a differentiable per-sequence
reference path.
"""

from __future__ import annotations

import math
from typing import Optional

import tensorplay as tp
import tensorplay.nn.functional as F

from .nested_tensor import NestedTensor, _lengths_to_offsets, extract_jagged_kwargs


def _offsets_equal(a: tp.Tensor, b: tp.Tensor) -> bool:
    if a is b:
        return True
    if a.shape != b.shape or a.device != b.device:
        return False
    return bool(tp.equal(a, b))


def _validate_sdpa_inputs(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    attn_mask: Optional[tp.Tensor],
    dropout_p: float,
    is_causal: bool,
) -> None:
    if not (
        isinstance(query, NestedTensor)
        and isinstance(key, NestedTensor)
        and isinstance(value, NestedTensor)
    ):
        raise ValueError(
            "scaled_dot_product_attention(): expected query, key, and value "
            "to all be jagged NestedTensors"
        )
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError(
            f"scaled_dot_product_attention(): expected matching dtypes for "
            f"query, key, value, got {query.dtype}, {key.dtype}, {value.dtype}"
        )
    if query.device != key.device or query.device != value.device:
        raise ValueError(
            f"scaled_dot_product_attention(): expected matching devices for "
            f"query, key, value, got {query.device}, {key.device}, {value.device}"
        )
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise ValueError(
            f"scaled_dot_product_attention(): expected 4-D jagged tensors, "
            f"got dims {query.dim()}, {key.dim()}, {value.dim()}"
        )
    if query._ragged_idx != key._ragged_idx or query._ragged_idx != value._ragged_idx:
        raise ValueError(
            f"scaled_dot_product_attention(): expected matching ragged_idx, "
            f"got {query._ragged_idx}, {key._ragged_idx}, {value._ragged_idx}"
        )
    if query._ragged_idx not in (1, 2):
        raise ValueError(
            f"scaled_dot_product_attention(): unsupported ragged_idx "
            f"{query._ragged_idx}; expected 1 or 2"
        )
    if attn_mask is not None and is_causal:
        raise AssertionError(
            "Explicit attn_mask should not be set when is_causal=True"
        )
    if dropout_p < 0.0 or dropout_p > 1.0:
        raise ValueError(
            f"scaled_dot_product_attention(): dropout_p must be in [0, 1], "
            f"got {dropout_p}"
        )


def _can_use_varlen_flash(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    attn_mask: Optional[tp.Tensor],
    is_causal: bool,
    enable_gqa: bool,
    backend: Optional[str],
) -> bool:
    if backend is not None and backend != "flash":
        return False
    if query.device.type != "cuda":
        return False
    if query.dtype not in (tp.float16, tp.bfloat16):
        return False
    if attn_mask is not None:
        return False
    if query._lengths is not None or key._lengths is not None or value._lengths is not None:
        return False
    if query._B != key._B or query._B != value._B or query._B <= 0:
        return False
    hq = int(query.size(1))
    hk = int(key.size(1))
    hv = int(value.size(1))
    if hk != hv or hk <= 0 or hq <= 0:
        return False
    if hq != hk and not (enable_gqa and hq % hk == 0):
        return False
    dq = int(query.size(3))
    dk = int(key.size(3))
    dv = int(value.size(3))
    if dq != dk or dq != dv or dq <= 0:
        return False
    if not _offsets_equal(key._offsets, value._offsets):
        return False
    # Fused varlen flash attention aligns the causal diagonal to bottom-right,
    # whereas standard SDPA aligns to top-left; the two coincide iff S_q == S_k
    # for every sequence in the batch.
    if is_causal and not _offsets_equal(query._offsets, key._offsets):
        return False
    if query._values.numel() == 0 or key._values.numel() == 0:
        return False
    return True


def _slice_attn_mask(
    attn_mask: Optional[tp.Tensor],
    batch_idx: int,
    batch_size: int,
    seq_q: int,
    seq_k: int,
) -> Optional[tp.Tensor]:
    if attn_mask is None:
        return None
    if attn_mask.dim() == 4:
        b = 0 if attn_mask.size(0) == 1 else batch_idx
        return attn_mask[b : b + 1, :, :seq_q, :seq_k]
    if attn_mask.dim() == 3:
        if attn_mask.size(0) == batch_size:
            return attn_mask[batch_idx : batch_idx + 1, :seq_q, :seq_k]
        return attn_mask[:, :seq_q, :seq_k].unsqueeze(0)
    if attn_mask.dim() == 2:
        return attn_mask[:seq_q, :seq_k]
    return attn_mask


def _per_sequence_sdpa_fallback(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    attn_mask: Optional[tp.Tensor],
    dropout_p: float,
    is_causal: bool,
    scale: Optional[float],
    enable_gqa: bool,
    softcap: Optional[float],
) -> NestedTensor:
    q_parts = query.unbind(0)
    k_parts = key.unbind(0)
    v_parts = value.unbind(0)
    if len(q_parts) != len(k_parts) or len(q_parts) != len(v_parts):
        raise RuntimeError(
            "scaled_dot_product_attention(): batch sizes of query, key, and "
            "value must match"
        )

    mask_parts = attn_mask.unbind(0) if isinstance(attn_mask, NestedTensor) else None
    batch_size = len(q_parts)
    out_seq_major = []
    out_lens = []

    sdpa_kwargs: dict = {
        "dropout_p": dropout_p,
        "is_causal": is_causal,
        "scale": scale,
        "enable_gqa": enable_gqa,
    }
    if softcap is not None:
        sdpa_kwargs["softcap"] = softcap

    for i, (qp, kp, vp) in enumerate(zip(q_parts, k_parts, v_parts)):
        # Each unbound constituent has shape [H, S_i, D].
        seq_q = int(qp.size(1))
        seq_k = int(kp.size(1))
        out_lens.append(seq_q)
        if seq_q == 0:
            out_seq_major.append(
                tp.empty(
                    (0, int(qp.size(0)), int(vp.size(2))),
                    dtype=qp.dtype,
                    device=qp.device,
                )
            )
            continue
        mp = (
            mask_parts[i].unsqueeze(0)
            if mask_parts is not None
            else _slice_attn_mask(attn_mask, i, batch_size, seq_q, seq_k)
        )
        o = F.scaled_dot_product_attention(
            qp.unsqueeze(0),
            kp.unsqueeze(0),
            vp.unsqueeze(0),
            attn_mask=mp,
            **sdpa_kwargs,
        ).squeeze(0)
        # Convert [H, S_i, D_v] -> [S_i, H, D_v] so packed values stay sequence-major.
        out_seq_major.append(o.transpose(0, 1))

    if out_seq_major:
        packed = tp.cat(out_seq_major, dim=0)
    else:
        packed = tp.empty(
            (0, int(query.size(1)), int(value.size(3))),
            dtype=query.dtype,
            device=query.device,
        )

    if query._lengths is None:
        out_offsets = query._offsets
    else:
        out_offsets = _lengths_to_offsets(
            tp.tensor(out_lens, dtype=tp.int64, device=query.device)
        )

    return NestedTensor(
        packed,
        out_offsets,
        lengths=None,
        _ragged_idx=1,
        _min_seqlen=query._maybe_min_seqlen,
        _max_seqlen=query._maybe_max_seqlen,
    ).transpose(1, 2)


def jagged_scaled_dot_product_attention(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    attn_mask: Optional[tp.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
    backend: Optional[str] = None,
    softcap: Optional[float] = None,
) -> NestedTensor:
    """Computes scaled dot-product attention on 4-D jagged NestedTensors."""
    _validate_sdpa_inputs(query, key, value, attn_mask, dropout_p, is_causal)

    # Case 1: ragged dim 1 -> [B, j, S, D], fixed sequence length S along dim 2.
    if query._ragged_idx == 1:
        if (
            query._lengths is None
            and key._lengths is None
            and value._lengths is None
            and _offsets_equal(query._offsets, key._offsets)
            and _offsets_equal(query._offsets, value._offsets)
        ):
            mask_dense = (
                attn_mask._values.unsqueeze(0)
                if isinstance(attn_mask, NestedTensor)
                else attn_mask
            )
            kwargs: dict = {
                "attn_mask": mask_dense,
                "dropout_p": dropout_p,
                "is_causal": is_causal,
                "scale": scale,
                "enable_gqa": enable_gqa,
            }
            if backend is not None:
                kwargs["backend"] = backend
            if softcap is not None:
                kwargs["softcap"] = softcap
            out_vals = F.scaled_dot_product_attention(
                query._values.unsqueeze(0),
                key._values.unsqueeze(0),
                value._values.unsqueeze(0),
                **kwargs,
            ).squeeze(0)
            return NestedTensor(out_vals, **extract_jagged_kwargs(query))

        # Holes present or non-identical offsets: run per-sequence dense SDPA.
        q_parts = query.unbind(0)
        k_parts = key.unbind(0)
        v_parts = value.unbind(0)
        mask_parts = (
            attn_mask.unbind(0) if isinstance(attn_mask, NestedTensor) else None
        )
        outs = []
        lens = []
        kwargs_ps: dict = {
            "dropout_p": dropout_p,
            "is_causal": is_causal,
            "scale": scale,
            "enable_gqa": enable_gqa,
        }
        if softcap is not None:
            kwargs_ps["softcap"] = softcap
        for i, (qp, kp, vp) in enumerate(zip(q_parts, k_parts, v_parts)):
            lens.append(int(qp.size(0)))
            if qp.size(0) == 0:
                outs.append(
                    tp.empty(
                        (0, int(qp.size(1)), int(vp.size(2))),
                        dtype=qp.dtype,
                        device=qp.device,
                    )
                )
                continue
            mp = mask_parts[i].unsqueeze(0) if mask_parts is not None else attn_mask
            o = F.scaled_dot_product_attention(
                qp.unsqueeze(0),
                kp.unsqueeze(0),
                vp.unsqueeze(0),
                attn_mask=mp,
                **kwargs_ps,
            ).squeeze(0)
            outs.append(o)
        packed = tp.cat(outs, dim=0)
        offsets = _lengths_to_offsets(
            tp.tensor(lens, dtype=tp.int64, device=query.device)
        )
        return NestedTensor(
            packed,
            offsets,
            lengths=None,
            _ragged_idx=1,
            _min_seqlen=query._maybe_min_seqlen,
            _max_seqlen=query._maybe_max_seqlen,
        )

    # Case 2: ragged dim 2 -> [B, H, j, D], ragged sequence length.
    if _can_use_varlen_flash(
        query, key, value, attn_mask, is_causal, enable_gqa, backend
    ):
        max_q = query._get_max_seqlen()
        max_k = key._get_max_seqlen()
        if max_q > 0 and max_k > 0:
            # Zero-copy transpose back to [B, j, H, D] whose packed values are
            # [total, H, D] in sequence-major order.
            q_packed = query.transpose(1, 2)._values.contiguous()
            k_packed = key.transpose(1, 2)._values.contiguous()
            v_packed = value.transpose(1, 2)._values.contiguous()

            cu_q = query._offsets.to(dtype=tp.int32).contiguous()
            cu_k = (
                cu_q
                if key._offsets is query._offsets
                else key._offsets.to(dtype=tp.int32).contiguous()
            )
            eff_scale = (
                float(scale)
                if scale is not None
                else (1.0 / math.sqrt(int(q_packed.size(-1))))
            )

            fa_kwargs: dict = {"scale": eff_scale}
            if softcap is not None:
                fa_kwargs["softcap"] = float(softcap)

            out_packed, _lse, _rng, _unused, _dbg = tp._C._flash_attention_forward(
                q_packed,
                k_packed,
                v_packed,
                cu_q,
                cu_k,
                max_q,
                max_k,
                float(dropout_p),
                bool(is_causal),
                False,
                **fa_kwargs,
            )
            return NestedTensor(
                out_packed,
                query._offsets,
                lengths=None,
                _ragged_idx=1,
                _min_seqlen=query._maybe_min_seqlen,
                _max_seqlen=query._maybe_max_seqlen,
            ).transpose(1, 2)

    return _per_sequence_sdpa_fallback(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
        softcap,
    )
