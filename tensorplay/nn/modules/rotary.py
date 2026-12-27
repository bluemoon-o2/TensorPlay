# mypy: allow-untyped-defs
"""Rotary position embedding (RoPE).

The rotation applied to query/key vectors depends only on the *relative*
distance between positions, so scores become translation invariant. Two
dimension layouts are supported:

* ``interleaved=False`` — the first half of the head rotates against the second
  half (the "NeoX" layout).
* ``interleaved=True`` — even dimensions rotate against their odd successors
  (the "GPT-J" layout).

The cos/sin tables are always built in float32 (building them in a reduced
precision loses too much accuracy at long distances) and indexed by caller
supplied ``position_ids``, which keeps the module usable with a KV cache where
each decode step sits at an arbitrary offset.
"""

from __future__ import annotations

import math
from typing import Any

import tensorplay
from tensorplay import Tensor

from .module import Module

__all__ = ["RotaryEmbedding", "apply_rotary_emb"]

_SUPPORTED_ROPE_SCALING_TYPES = frozenset(
    ("default", "linear", "ntk", "dynamic", "yarn", "llama3")
)


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    """Inverse wavelength formula mapping a rotation count to a rotary pair index."""
    return (
        dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))
    ) / (2.0 * math.log(base))


def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _normalize_rope_scaling(
    rope_scaling: str | dict[str, Any] | None,
    max_position_embeddings: int,
) -> tuple[str, dict[str, Any]]:
    if rope_scaling is None:
        return "default", {}

    if isinstance(rope_scaling, str):
        rope_scaling = {"type": rope_scaling}

    if not isinstance(rope_scaling, dict):
        raise TypeError(
            "rope_scaling must be None, a scaling mode string, or a config dict, "
            f"got {type(rope_scaling).__name__}"
        )

    cfg = dict(rope_scaling)
    raw_type = cfg.get("rope_type", cfg.get("type"))
    if not isinstance(raw_type, str):
        raise ValueError("rope_scaling dict must include a string 'type' or 'rope_type' key")
    rope_type = raw_type.lower()
    if rope_type not in _SUPPORTED_ROPE_SCALING_TYPES:
        raise ValueError(
            f"Unknown rope_scaling type {raw_type!r}; expected one of "
            f"{sorted(_SUPPORTED_ROPE_SCALING_TYPES)}"
        )
    if rope_type == "default":
        return "default", {}

    if rope_type == "dynamic":
        rope_type = "ntk"
        cfg.setdefault("dynamic", True)

    default_factor = 8.0 if rope_type == "llama3" else 2.0
    factor = float(cfg.get("factor", default_factor))
    if factor < 1.0:
        raise ValueError(f"rope_scaling 'factor' must be >= 1.0, got {factor}")
    cfg["factor"] = factor

    orig_max = int(
        cfg.get("original_max_position_embeddings", max_position_embeddings)
    )
    if orig_max <= 0:
        raise ValueError(
            f"original_max_position_embeddings must be > 0, got {orig_max}"
        )
    cfg["original_max_position_embeddings"] = orig_max

    if rope_type == "yarn":
        beta_fast = float(cfg.get("beta_fast", 32.0))
        beta_slow = float(cfg.get("beta_slow", 1.0))
        if beta_slow <= 0.0 or beta_fast <= beta_slow:
            raise ValueError(
                f"yarn requires beta_fast > beta_slow > 0, got beta_fast={beta_fast}, beta_slow={beta_slow}"
            )
        cfg["beta_fast"] = beta_fast
        cfg["beta_slow"] = beta_slow
    elif rope_type == "llama3":
        low_freq_factor = float(cfg.get("low_freq_factor", 1.0))
        high_freq_factor = float(cfg.get("high_freq_factor", 4.0))
        if low_freq_factor <= 0.0 or high_freq_factor <= low_freq_factor:
            raise ValueError(
                "llama3 rope_scaling requires high_freq_factor > low_freq_factor > 0, "
                f"got low_freq_factor={low_freq_factor}, high_freq_factor={high_freq_factor}"
            )
        cfg["low_freq_factor"] = low_freq_factor
        cfg["high_freq_factor"] = high_freq_factor

    cfg["type"] = rope_type
    return rope_type, cfg


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return tensorplay.cat((-x2, x1), dim=-1)


def _rotate_pairs(x: Tensor) -> Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return tensorplay.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


# The element types the fused rotation computes in, and the table types it
# accepts beside the input's own.
_FUSED_ROPE_DTYPES = frozenset(
    (tensorplay.float32, tensorplay.float64, tensorplay.float16, tensorplay.bfloat16)
)


def _fused_rope_neox_applies(tensor: Tensor, cos: Tensor, sin: Tensor) -> bool:
    """Whether the fused half-split rotation can serve this operand.

    It wants a four-dimensional operand whose head width is contiguous and
    even, a table gathered per position with one entry per pair, and the
    table in the operand's own type or in single precision beside a
    reduced-precision operand.
    """
    compiler = getattr(tensorplay, "compiler", None)
    if compiler is not None and compiler.is_exporting():
        return False
    from tensorplay.graph.proxy import Proxy

    if any(isinstance(v, Proxy) for v in (tensor, cos, sin)):
        samples = tuple(v._sample() if isinstance(v, Proxy) else v for v in (tensor, cos, sin))
        if any(s is None for s in samples):
            return False
        tensor, cos, sin = samples
    if tensor.device.type != "cuda" or tensor.dim() != 4:
        return False
    if tensor.dtype not in _FUSED_ROPE_DTYPES:
        return False
    if tensor.stride(-1) != 1:
        return False
    width = tensor.size(-1)
    if width == 0 or width % 2 != 0:
        return False
    batch, _heads, tokens, _width = tensor.shape
    if cos.shape != (batch, tokens, width // 2) or sin.shape != cos.shape:
        return False
    if cos.dtype != sin.dtype or cos.dtype not in _FUSED_ROPE_DTYPES:
        return False
    if cos.dtype != tensor.dtype:
        if tensor.dtype not in (tensorplay.float16, tensorplay.bfloat16):
            return False
        if cos.dtype != tensorplay.float32:
            return False
    return True


def _distributed_apply_rotary_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool,
    dtensor_type: type,
) -> tuple[Tensor, Tensor]:
    from tensorplay.distributed.tensor import DTensor, Replicate, Shard

    q_dt = q if isinstance(q, dtensor_type) else None
    k_dt = k if isinstance(k, dtensor_type) else None
    template = q_dt or k_dt
    assert template is not None
    mesh = template.device_mesh

    def _ensure_unsharded_head(t_dt):
        if t_dt is None:
            return None
        last_dim = int(t_dt.ndim) - 1
        target = tuple(
            Replicate() if isinstance(p, Shard) and p.dim == last_dim else p
            for p in t_dt.placements
        )
        if target != tuple(t_dt.placements):
            return t_dt.redistribute(placements=target)
        return t_dt

    q_dt = _ensure_unsharded_head(q_dt)
    k_dt = _ensure_unsharded_head(k_dt)

    q_local = q_dt.to_local() if q_dt is not None else q
    k_local = k_dt.to_local() if k_dt is not None else k

    def _slice_table(table, ref_dt):
        if isinstance(table, dtensor_type):
            return table.to_local()
        if ref_dt is None:
            return table
        out = table
        seq_axis_ref = int(ref_dt.ndim) - 2
        for mesh_dim, placement in enumerate(ref_dt.placements):
            if not isinstance(placement, Shard):
                continue
            if placement.dim == 0 and out.ndim >= 3 and int(out.shape[0]) == int(ref_dt.shape[0]):
                size, offset = Shard.local_shard_size_and_offset(
                    int(out.shape[0]),
                    int(mesh.size(mesh_dim)),
                    int(mesh.get_local_rank(mesh_dim)),
                )
                out = out.narrow(0, offset, size)
            elif placement.dim == seq_axis_ref and out.ndim >= 2:
                table_seq_dim = out.ndim - 2
                if int(out.shape[table_seq_dim]) == int(ref_dt.shape[seq_axis_ref]):
                    size, offset = Shard.local_shard_size_and_offset(
                        int(out.shape[table_seq_dim]),
                        int(mesh.size(mesh_dim)),
                        int(mesh.get_local_rank(mesh_dim)),
                    )
                    out = out.narrow(table_seq_dim, offset, size)
        return out

    ref_dt = q_dt or k_dt
    cos_local = _slice_table(cos, ref_dt)
    sin_local = _slice_table(sin, ref_dt)
    q_out_local, k_out_local = apply_rotary_emb(
        q_local, k_local, cos_local, sin_local, interleaved=interleaved
    )

    def _rewrap(local_t, orig_dt):
        if orig_dt is None:
            return local_t
        return DTensor.from_local(
            local_t,
            orig_dt.device_mesh,
            orig_dt.placements,
            shape=orig_dt.shape,
            stride=orig_dt.stride(),
            run_check=False,
        )

    return _rewrap(q_out_local, q_dt), _rewrap(k_out_local, k_dt)


def apply_rotary_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool = False,
) -> tuple[Tensor, Tensor]:
    """Rotate the trailing ``2 * cos.shape[-1]`` dimensions of ``q`` and ``k``.

    Args:
        q: ``[batch, heads, seq, head_dim]`` (any leading dims are fine as long
            as the last dimension is the head).
        k: same layout as ``q`` (heads may differ, e.g. a single shared key).
        cos, sin: ``[batch, seq, rotary_dim / 2]`` float tables.
        interleaved: pair layout, matching the tables' source module.

    Returns:
        Rotated ``(q, k)`` with the original dtypes preserved.
    """
    from tensorplay.nn.functional import _distributed_tensor_types

    distributed = _distributed_tensor_types()
    if distributed is not None and any(
        isinstance(v, distributed[0]) for v in (q, k, cos, sin)
    ):
        return _distributed_apply_rotary_emb(q, k, cos, sin, interleaved, distributed[0])
    # The half-split layout over a gathered table has a kernel of its own:
    # it rotates both operands in one launch each, where the composed form
    # needs a handful of operations per operand.
    if (
        not interleaved
        and _fused_rope_neox_applies(q, cos, sin)
        and _fused_rope_neox_applies(k, cos, sin)
    ):
        return (
            tensorplay._C._fused_rope_neox(q, cos, sin),
            tensorplay._C._fused_rope_neox(k, cos, sin),
        )
    rotate = _rotate_pairs if interleaved else _rotate_half
    # Broadcast the [batch, seq, d] tables across the head dimension and to the
    # full rotary width: tiled halves for the NeoX layout, interleaved pairs
    # for the GPT-J layout.
    if interleaved:
        cos = cos.repeat_interleave(2, dim=-1).unsqueeze(1)
        sin = sin.repeat_interleave(2, dim=-1).unsqueeze(1)
    else:
        cos = tensorplay.cat([cos, cos], dim=-1).unsqueeze(1)
        sin = tensorplay.cat([sin, sin], dim=-1).unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_tail = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_tail = k[..., :rotary_dim], k[..., rotary_dim:]
    q_rot = q_rot * cos + rotate(q_rot) * sin
    k_rot = k_rot * cos + rotate(k_rot) * sin
    return (
        tensorplay.cat([q_rot, q_tail], dim=-1) if rotary_dim < q.shape[-1] else q_rot,
        tensorplay.cat([k_rot, k_tail], dim=-1) if rotary_dim < k.shape[-1] else k_rot,
    )


class RotaryEmbedding(Module):
    """Builds cos/sin tables for rotary position embeddings.

    Supports context-extension frequency scaling via ``rope_scaling``:
    ``"default"``, ``"linear"`` (position interpolation), ``"ntk"`` (static or
    dynamic NTK-aware base rescaling), ``"yarn"`` (ramp-blended frequencies
    with attention temperature scaling), and ``"llama3"`` (smooth wavelength
    interpolation).

    Args:
        dim: rotation span in dimensions; must be even and positive, usually
            ``head_dim`` (or the rope slice of it).
        base: geometric progression base of the inverse frequencies.
        interleaved: pair layout for :func:`apply_rotary_emb`.
        device: optional target device for the ``inv_freq`` buffer.
        max_position_embeddings: nominal training context length used by
            context-extension scaling modes.
        rope_scaling: ``None``, a mode name string (``"default"``, ``"linear"``,
            ``"ntk"``, ``"dynamic"``, ``"yarn"``, ``"llama3"``), or a config
            dictionary containing ``"type"`` / ``"rope_type"`` and mode-specific
            parameters such as ``"factor"``.
    """

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        interleaved: bool = False,
        device=None,
        max_position_embeddings: int = 2048,
        rope_scaling: str | dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError(f"rotary dim must be positive and even, got {dim}")
        if base <= 0.0:
            raise ValueError(f"rotary base must be positive, got {base}")
        if max_position_embeddings <= 0:
            raise ValueError(
                f"max_position_embeddings must be positive, got {max_position_embeddings}"
            )
        self.dim = dim
        self.base = float(base)
        self.interleaved = interleaved
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_type, self._rope_scaling_cfg = _normalize_rope_scaling(
            rope_scaling, self.max_position_embeddings
        )
        self.rope_scaling: dict[str, Any] | None = (
            dict(self._rope_scaling_cfg) if self._rope_scaling_cfg else None
        )
        self._dynamic_ntk = bool(
            self.rope_type == "ntk" and self._rope_scaling_cfg.get("dynamic", False)
        )
        self._orig_max_pos = int(
            self._rope_scaling_cfg.get(
                "original_max_position_embeddings", self.max_position_embeddings
            )
        )
        inv_freq, attention_scaling = self._compute_inv_freq(device=device)
        self.attention_scaling: float = attention_scaling
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached: Tensor | None = None
        self._sin_cached: Tensor | None = None
        self._cached_dynamic_seq_len: int | None = None

    def _base_inv_freq(self, base: float, device) -> Tensor:
        exponents = (
            tensorplay.arange(0, self.dim, 2, device=device, dtype=tensorplay.float32)
            / self.dim
        )
        return 1.0 / (base ** exponents)

    def _compute_inv_freq(
        self,
        device=None,
        seq_len: int | None = None,
    ) -> tuple[Tensor, float]:
        rope_type = self.rope_type
        cfg = self._rope_scaling_cfg

        if rope_type == "default":
            return self._base_inv_freq(self.base, device), 1.0

        factor = float(cfg["factor"])

        if rope_type == "linear":
            return self._base_inv_freq(self.base, device) / factor, 1.0

        if rope_type == "ntk":
            if self._dynamic_ntk:
                orig_max = self._orig_max_pos
                if seq_len is None or seq_len <= orig_max:
                    return self._base_inv_freq(self.base, device), 1.0
                eff_factor = (factor * seq_len / orig_max) - (factor - 1.0)
            else:
                eff_factor = factor
            if self.dim > 2:
                scaled_base = self.base * (eff_factor ** (self.dim / (self.dim - 2)))
            else:
                scaled_base = self.base * eff_factor
            return self._base_inv_freq(scaled_base, device), 1.0

        if rope_type == "yarn":
            if self.base <= 1.0:
                raise ValueError(
                    f"yarn rope_scaling requires base > 1.0, got {self.base}"
                )
            orig_max = int(cfg["original_max_position_embeddings"])
            beta_fast = float(cfg["beta_fast"])
            beta_slow = float(cfg["beta_slow"])
            mscale = cfg.get("mscale")
            mscale_all_dim = cfg.get("mscale_all_dim")
            if mscale is not None and mscale_all_dim is not None:
                attn_scale = _yarn_mscale(factor, float(mscale)) / _yarn_mscale(
                    factor, float(mscale_all_dim)
                )
            else:
                attn_scale = _yarn_mscale(
                    factor, 1.0 if mscale is None else float(mscale)
                )

            inv_freq_extrap = self._base_inv_freq(self.base, device)
            inv_freq_interp = inv_freq_extrap / factor

            half_dim = self.dim // 2
            # Keep correction bounds unclamped before forming the ramp so
            # out-of-range wavelengths never invert (low > high).
            low_raw = math.floor(
                _yarn_find_correction_dim(beta_fast, self.dim, self.base, orig_max)
            )
            high_raw = math.ceil(
                _yarn_find_correction_dim(beta_slow, self.dim, self.base, orig_max)
            )
            span = max(float(high_raw - low_raw), 0.001)
            idx = tensorplay.arange(half_dim, device=device, dtype=tensorplay.float32)
            ramp = ((idx - float(low_raw)) / span).clamp(0.0, 1.0)
            extrap_factor = 1.0 - ramp
            inv_freq = (
                inv_freq_interp * (1.0 - extrap_factor)
                + inv_freq_extrap * extrap_factor
            )
            return inv_freq, attn_scale

        if rope_type == "llama3":
            orig_max = int(cfg["original_max_position_embeddings"])
            low_freq_factor = float(cfg["low_freq_factor"])
            high_freq_factor = float(cfg["high_freq_factor"])

            base_inv_freq = self._base_inv_freq(self.base, device)
            wavelen = (2.0 * math.pi) / base_inv_freq
            low_freq_wavelen = orig_max / low_freq_factor
            high_freq_wavelen = orig_max / high_freq_factor

            scaled_inv_freq = base_inv_freq / factor
            smooth = (orig_max / wavelen - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            smooth_inv_freq = (1.0 - smooth) * scaled_inv_freq + smooth * base_inv_freq

            inv_freq = tensorplay.where(
                wavelen > low_freq_wavelen,
                scaled_inv_freq,
                tensorplay.where(
                    wavelen < high_freq_wavelen,
                    base_inv_freq,
                    smooth_inv_freq,
                ),
            )
            return inv_freq, 1.0

        raise ValueError(f"Unsupported rope_scaling type {rope_type!r}")

    def _update_cache(self, max_position: int, device, dtype) -> None:
        dynamic_key = (
            max_position
            if (self._dynamic_ntk and max_position > self._orig_max_pos)
            else None
        )
        if (
            max_position <= self._seq_len_cached
            and self._cos_cached is not None
            and self._cos_cached.device == device
            and self._cos_cached.dtype == tensorplay.float32
            and self._cached_dynamic_seq_len == dynamic_key
        ):
            return
        if dynamic_key is not None:
            inv_freq, attn_scale = self._compute_inv_freq(
                device=device, seq_len=max_position
            )
        else:
            inv_freq = self.inv_freq
            if inv_freq.device != device or inv_freq.dtype != tensorplay.float32:
                inv_freq = inv_freq.to(device=device, dtype=tensorplay.float32)
            attn_scale = self.attention_scaling
        positions = tensorplay.arange(max_position, device=device, dtype=tensorplay.float32)
        freqs = tensorplay.outer(positions, inv_freq)
        cos = tensorplay.cos(freqs)
        sin = tensorplay.sin(freqs)
        if attn_scale != 1.0:
            cos = cos * attn_scale
            sin = sin * attn_scale
        self._cos_cached = cos
        self._sin_cached = sin
        self._seq_len_cached = max_position
        self._cached_dynamic_seq_len = dynamic_key

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor,
        max_position: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute cos/sin tables for the given positions.

        Args:
            x: any tensor on the target device; only its dtype and device are
                consulted.
            position_ids: ``[batch, seq]`` (or arbitrary leading dims) integer
                positions.
            max_position: optional upper bound on position indices. When
                provided, tables are cached up to ``max_position`` and indexed;
                when omitted, angles are computed directly on-device from
                ``position_ids`` and ``inv_freq`` without any device-to-host
                synchronization.

        Returns:
            ``(cos, sin)`` of shape ``[*position_ids.shape, dim / 2]`` cast to
            ``x``'s dtype.
        """
        from tensorplay.graph.proxy import Proxy

        compiler = getattr(tensorplay, "compiler", None)
        is_tracing = (
            (compiler is not None and (compiler.is_exporting() or compiler.is_compiling()))
            or isinstance(x, Proxy)
            or isinstance(position_ids, Proxy)
            or isinstance(self.inv_freq, Proxy)
        )
        if max_position is not None and not is_tracing:
            self._update_cache(int(max_position), x.device, x.dtype)
            cos = self._cos_cached[position_ids]
            sin = self._sin_cached[position_ids]
            return cos.to(x.dtype), sin.to(x.dtype)

        # Compute frequencies directly on-device from position_ids without any
        # host synchronization (.item()).
        if (
            self._dynamic_ntk
            and position_ids.ndim >= 1
            and position_ids.shape[-1] > self._orig_max_pos
        ):
            inv_freq, attn_scale = self._compute_inv_freq(
                device=x.device, seq_len=int(position_ids.shape[-1])
            )
        else:
            inv_freq = self.inv_freq
            if inv_freq.device != x.device or inv_freq.dtype != tensorplay.float32:
                inv_freq = inv_freq.to(device=x.device, dtype=tensorplay.float32)
            attn_scale = self.attention_scaling

        freqs = (
            position_ids.to(device=x.device, dtype=tensorplay.float32).unsqueeze(-1)
            * inv_freq
        )
        cos = tensorplay.cos(freqs)
        sin = tensorplay.sin(freqs)
        if attn_scale != 1.0:
            cos = cos * attn_scale
            sin = sin * attn_scale
        return cos.to(x.dtype), sin.to(x.dtype)

    def extra_repr(self) -> str:
        base = f"dim={self.dim}, base={self.base}, interleaved={self.interleaved}"
        if self.rope_type != "default":
            base += f", rope_scaling={self.rope_scaling}"
        return base
