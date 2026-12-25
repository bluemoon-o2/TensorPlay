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

import tensorplay
from tensorplay import Tensor

from .module import Module

__all__ = ["RotaryEmbedding", "apply_rotary_emb"]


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

    Args:
        dim: rotation span in dimensions; must be even and is usually
            ``head_dim`` (or the rope slice of it).
        base: geometric progression base of the inverse frequencies.
        interleaved: pair layout for :func:`apply_rotary_emb`.
    """

    def __init__(self, dim: int, base: float = 10000.0, interleaved: bool = False, device=None) -> None:
        super().__init__()
        if dim % 2:
            raise ValueError(f"rotary dim must be even, got {dim}")
        self.dim = dim
        self.base = float(base)
        self.interleaved = interleaved
        inv_freq = 1.0 / (
            self.base ** (tensorplay.arange(0, dim, 2, device=device, dtype=tensorplay.float32) / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached: Tensor | None = None
        self._sin_cached: Tensor | None = None

    def _update_cache(self, max_position: int, device, dtype) -> None:
        if (
            max_position <= self._seq_len_cached
            and self._cos_cached is not None
            and self._cos_cached.device == device
            and self._cos_cached.dtype == tensorplay.float32
        ):
            return
        positions = tensorplay.arange(max_position, device=device, dtype=tensorplay.float32)
        freqs = tensorplay.outer(positions, self.inv_freq.to(device))
        self._cos_cached = tensorplay.cos(freqs)
        self._sin_cached = tensorplay.sin(freqs)
        self._seq_len_cached = max_position

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor,
        max_position: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Tables for the given positions.

        Args:
            x: any tensor on the target device; only its dtype and device are
                consulted.
            position_ids: ``[batch, seq]`` integer positions.
            max_position: how many positions the tables must cover, when the
                caller knows it.  Without it the largest position is read
                back from the device, which waits for the queued work to
                finish before the caller may go on.

        Returns:
            ``(cos, sin)`` of shape ``[batch, seq, dim / 2]`` cast to ``x``'s
            dtype.
        """
        if max_position is None:
            max_position = int(position_ids.max().item()) + 1
        else:
            max_position = int(max_position)
        self._update_cache(max_position, x.device, x.dtype)
        cos = self._cos_cached[position_ids]
        sin = self._sin_cached[position_ids]
        return cos.to(x.dtype), sin.to(x.dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, base={self.base}, interleaved={self.interleaved}"
