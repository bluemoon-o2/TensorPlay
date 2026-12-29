# mypy: allow-untyped-defs
"""Caches for autoregressive decoding.

All caches share one protocol — ``update(key, value, layer_idx)`` returning the
full per-layer state, ``get_seq_length(layer_idx)``, and ``reset()`` — so the
generation loop and the attention modules are agnostic to which concrete cache
a model runs with.

Available families:

* :class:`DynamicCache` — append-only lists; unlimited length, grows every step.
* :class:`StaticCache` — one preallocated buffer per layer with a write cursor;
  memory is fixed at creation and exceeding it raises.
* :class:`SlidingWindowCache` — ring buffer keeping the most recent
  ``window_size`` positions; older entries are overwritten in place.
* :class:`PagedCache` — fixed-size blocks with a per-row block table, the
  layout paged-attention kernels consume; the Python path gathers a contiguous
  view on read.
* :class:`VMMPagedCache` — a paged cache backed by CUDA virtual memory: the
  pool has one fixed virtual address, physical chunks are mapped only for
  allocated pages, and ``suspend()`` snapshots live pages to host memory and
  releases the physical chunks until ``resume()``. ``fork_row``/``share_prefix``
  share cached prefixes across rows, copying a shared partial page on write.
* :class:`VMMPrefixCache` — radix-structured automatic block prefix sharing
  and LRU eviction over a :class:`VMMPagedCache`.
* :class:`QuantizedCache` — wraps another cache and stores the key/value
  tensors as int8 with per-position scales, dequantizing on read.

Recurrent token mixers (the linear attention family) keep a different kind of
state: a rolling convolution window and a fixed-shape recurrent matrix. That
lives in :class:`LinearStateCache`, which follows the same protocol surface
where it applies.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, NamedTuple

import tensorplay
from tensorplay import Tensor

from ._cache_protocol import Cache
from .vmm_cache import VMMPagedCache
from .vmm_prefix_cache import VMMPrefixCache

__all__ = [
    "Cache",
    "DynamicCache",
    "StaticCache",
    "SlidingWindowCache",
    "PagedCache",
    "SlabPagedCache",
    "VMMPagedCache",
    "VMMPrefixCache",
    "QuantizedCache",
    "LinearStateCache",
    "is_vmm_available",
    "register_vmm_backend",
    "unregister_vmm_backend",
    "create_paged_cache",
]


class _KVPair(NamedTuple):
    key: Tensor
    value: Tensor


def tensor_cat(a: Tensor, b: Tensor) -> Tensor:
    return tensorplay.cat([a, b], dim=2)


class DynamicCache(Cache):
    """Append-only per-layer store of (key, value) tensor pairs.

    Tensors follow the attention convention ``[batch, heads, seq, head_dim]``;
    a variant may store whatever pair it consumes on the next call as long as
    both tensors share their leading dimensions. The cached sequence length is
    read from the first populated layer.
    """

    def __init__(self) -> None:
        self.key_cache: list[Tensor] = []
        self.value_cache: list[Tensor] = []

    def __len__(self) -> int:
        return len(self.key_cache)

    def __iter__(self):
        return iter(
            _KVPair(k, v) for k, v in zip(self.key_cache, self.value_cache, strict=True)
        )

    def update(self, key: Tensor, value: Tensor, layer_idx: int = 0) -> tuple[Tensor, Tensor]:
        """Append ``key``/``value`` for ``layer_idx`` and return the full state.

        The first call for a layer stores the tensors directly; later calls
        concatenate along the sequence dimension (dim 2).
        """
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key
            self.value_cache[layer_idx] = value
        else:
            self.key_cache[layer_idx] = tensor_cat(self.key_cache[layer_idx], key)
            self.value_cache[layer_idx] = tensor_cat(self.value_cache[layer_idx], value)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Cached sequence length, 0 when the layer has not been written."""
        if layer_idx >= len(self.key_cache) or self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[2]

    def reset(self) -> None:
        self.key_cache.clear()
        self.value_cache.clear()


class StaticCache(Cache):
    """Preallocated per-layer buffers with a write cursor.

    Buffers are allocated lazily on the first ``update`` from the incoming
    tensor's shape, so callers only need to know ``max_seq_len``. Writes go to
    ``buffer[:, :, cursor:cursor + seq]``; reads return the populated prefix.
    Exceeding ``max_seq_len`` raises instead of growing.
    """

    def __init__(self, max_seq_len: int) -> None:
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        self.max_seq_len = max_seq_len
        self.key_cache: list[Tensor | None] = []
        self.value_cache: list[Tensor | None] = []
        self._cursor: list[int] = []

    def __len__(self) -> int:
        return len(self.key_cache)

    def update(self, key: Tensor, value: Tensor, layer_idx: int = 0) -> tuple[Tensor, Tensor]:
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
            self._cursor.append(0)
        batch, heads = key.shape[0], key.shape[1]
        if self.key_cache[layer_idx] is None:
            head_dim = key.shape[3]
            v_head_dim = value.shape[3]
            self.key_cache[layer_idx] = tensorplay.zeros(
                batch, heads, self.max_seq_len, head_dim, dtype=key.dtype, device=key.device
            )
            self.value_cache[layer_idx] = tensorplay.zeros(
                batch, heads, self.max_seq_len, v_head_dim, dtype=value.dtype, device=value.device
            )
        seq = key.shape[2]
        start = self._cursor[layer_idx]
        if start + seq > self.max_seq_len:
            raise RuntimeError(
                f"StaticCache overflow: cursor {start} + {seq} exceeds max_seq_len {self.max_seq_len}"
            )
        # On vulkan a materializing slice cannot feed copy_: the write lands
        # in an orphaned copy and the buffer stays untouched.  Route the row
        # append through the in-place scatter instead, with a host-side index
        # upload (no device readback).
        if key.device.type == "vulkan" and key.dim() == 4:
            positions = tensorplay.arange(start, start + seq, dtype=tensorplay.int64)
            tensorplay.index_copy_(self.key_cache[layer_idx], 2, positions, key)
            tensorplay.index_copy_(self.value_cache[layer_idx], 2, positions, value)
        else:
            self.key_cache[layer_idx][:, :, start : start + seq].copy_(key)
            self.value_cache[layer_idx][:, :, start : start + seq].copy_(value)
        self._cursor[layer_idx] = start + seq
        return (
            self.key_cache[layer_idx][:, :, : start + seq],
            self.value_cache[layer_idx][:, :, : start + seq],
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._cursor):
            return 0
        return self._cursor[layer_idx]

    def reset(self) -> None:
        self.key_cache.clear()
        self.value_cache.clear()
        self._cursor.clear()


class SlidingWindowCache(Cache):
    """Ring buffer retaining only the most recent ``window_size`` positions.

    Reads return the retained entries oldest-first; :attr:`positions` (per
    layer) gives their absolute positions so an attention module can build the
    exact within-window mask. A decode step (single query against a full
    window) needs no extra masking because every retained key is within the
    window of the newest query.
    """

    def __init__(self, window_size: int) -> None:
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        self.window_size = window_size
        self.key_cache: list[Tensor | None] = []
        self.value_cache: list[Tensor | None] = []
        self.positions: list[Tensor | None] = []
        self._seen: list[int] = []

    def __len__(self) -> int:
        return len(self.key_cache)

    def update(self, key: Tensor, value: Tensor, layer_idx: int = 0) -> tuple[Tensor, Tensor]:
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(None)
            self.value_cache.append(None)
            self.positions.append(None)
            self._seen.append(0)
        seq = key.shape[2]
        first_new = self._seen[layer_idx]
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key
            self.value_cache[layer_idx] = value
            self.positions[layer_idx] = tensorplay.arange(
                first_new, first_new + seq, device=key.device
            ).expand(key.shape[0], -1)
        else:
            self.key_cache[layer_idx] = tensor_cat(self.key_cache[layer_idx], key)[
                :, :, -self.window_size :
            ]
            self.value_cache[layer_idx] = tensor_cat(self.value_cache[layer_idx], value)[
                :, :, -self.window_size :
            ]
            new_positions = tensorplay.arange(
                first_new, first_new + seq, device=key.device
            ).expand(key.shape[0], -1)
            self.positions[layer_idx] = tensorplay.cat(
                [self.positions[layer_idx], new_positions], dim=1
            )[:, -self.window_size :]
        self._seen[layer_idx] = first_new + seq
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Number of tokens ever seen; the buffer itself is capped at
        ``window_size`` — use ``positions`` to locate the stored ones."""
        if layer_idx >= len(self._seen):
            return 0
        return self._seen[layer_idx]

    def get_window_length(self, layer_idx: int = 0) -> int:
        """Positions currently retained for ``layer_idx``, 0 before the first write."""
        if layer_idx >= len(self.positions) or self.positions[layer_idx] is None:
            return 0
        return int(self.positions[layer_idx].shape[1])

    def reset(self) -> None:
        self.key_cache.clear()
        self.value_cache.clear()
        self.positions.clear()
        self._seen.clear()


class PagedCache(Cache):
    """Block-paged storage with per-row block tables.

    Keys/values live in preallocated ``[rows * blocks_per_row, block_size,
    heads, head_dim]`` pools; each row's logical sequence is described by its
    block table. Rows never share blocks — row ``b`` owns the contiguous
    ``blocks_per_row`` range starting at ``b * blocks_per_row``. ``update``
    returns a gathered contiguous view so plain attention can consume it; the
    pools and :attr:`block_tables` are also exposed for paged-attention
    kernels, which can read them without the gather. The batch size is fixed
    by the first ``update`` per layer; capacity (blocks per row) grows on
    demand up to ``num_blocks``.
    """

    def __init__(self, block_size: int = 16, num_blocks: int | None = None) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.key_pools: list[Tensor | None] = []
        self.value_pools: list[Tensor | None] = []
        self.block_tables: list[Tensor | None] = []
        self._seq_len: list[int] = []
        self._blocks_per_row: list[int] = []

    def __len__(self) -> int:
        return len(self.key_pools)

    def _ensure_capacity(self, layer_idx: int, batch: int, needed: int, key: Tensor, value: Tensor) -> None:
        have = self._blocks_per_row[layer_idx] if layer_idx < len(self._blocks_per_row) else 0
        if self.num_blocks is not None and needed > self.num_blocks:
            raise RuntimeError(
                f"PagedCache overflow: {needed} blocks per row needed, pool holds {self.num_blocks}"
            )
        if needed <= have:
            return
        head_dim, v_head_dim = key.shape[3], value.shape[3]
        heads = key.shape[1]
        dtype, device = key.dtype, key.device
        new_k = tensorplay.zeros(
            batch * needed, self.block_size, heads, head_dim, dtype=dtype, device=device
        )
        new_v = tensorplay.zeros(
            batch * needed, self.block_size, heads, v_head_dim, dtype=dtype, device=device
        )
        if have > 0:
            # Migrate each row's blocks into its new, wider range.
            old_k, old_v = self.key_pools[layer_idx], self.value_pools[layer_idx]
            for b in range(batch):
                new_k[b * needed : b * needed + have].copy_(old_k[b * have : b * have + have])
                new_v[b * needed : b * needed + have].copy_(old_v[b * have : b * have + have])
        self.key_pools[layer_idx] = new_k
        self.value_pools[layer_idx] = new_v
        self._blocks_per_row[layer_idx] = needed
        table = tensorplay.arange(needed, device=device, dtype=tensorplay.int64)
        self.block_tables[layer_idx] = (
            table.unsqueeze(0) + tensorplay.arange(batch, device=device, dtype=tensorplay.int64).unsqueeze(1) * needed
        )

    def update(self, key: Tensor, value: Tensor, layer_idx: int = 0) -> tuple[Tensor, Tensor]:
        while len(self.key_pools) <= layer_idx:
            self.key_pools.append(None)
            self.value_pools.append(None)
            self.block_tables.append(None)
            self._seq_len.append(0)
            self._blocks_per_row.append(0)
        batch, heads = key.shape[0], key.shape[1]
        seq = key.shape[2]
        start = self._seq_len[layer_idx]
        needed = (start + seq + self.block_size - 1) // self.block_size
        self._ensure_capacity(layer_idx, batch, needed, key, value)
        pool_k, pool_v = self.key_pools[layer_idx], self.value_pools[layer_idx]
        flat_k = pool_k.view(-1, *pool_k.shape[2:])
        flat_v = pool_v.view(-1, *pool_v.shape[2:])
        table = self.block_tables[layer_idx]

        # Scatter the new tokens into their paged slots: logical token t of row
        # b lands in block table[b, t // block_size] at offset t % block_size.
        token_index = tensorplay.arange(start, start + seq, device=key.device)
        slots = table[:, token_index // self.block_size] * self.block_size + token_index % self.block_size
        flat_k[slots.reshape(-1)] = key.transpose(1, 2).reshape(-1, heads, key.shape[3])
        flat_v[slots.reshape(-1)] = value.transpose(1, 2).reshape(-1, heads, value.shape[3])
        self._seq_len[layer_idx] = start + seq

        # Gather a contiguous view: expand each table entry into its
        # block_size consecutive pool slots, then read them in order.
        slot_ids = (
            table.unsqueeze(-1) * self.block_size
            + tensorplay.arange(self.block_size, device=table.device).view(1, 1, -1)
        ).reshape(-1)
        gathered_k = flat_k[slot_ids].reshape(batch, -1, heads, key.shape[3])
        gathered_v = flat_v[slot_ids].reshape(batch, -1, heads, value.shape[3])
        return (
            gathered_k[:, : start + seq].transpose(1, 2),
            gathered_v[:, : start + seq].transpose(1, 2),
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._seq_len):
            return 0
        return self._seq_len[layer_idx]

    def reset(self) -> None:
        self.key_pools.clear()
        self.value_pools.clear()
        self.block_tables.clear()
        self._seq_len.clear()
        self._blocks_per_row.clear()


class QuantizedCache(Cache):
    """Stores key/value tensors as int8 codes with per-position float scales.

    Each ``(batch, head, position)`` vector is symmetrically quantized over its
    ``head_dim`` axis; reads dequantize back to float32 so the returned tensors
    stay attention-ready. Storage shrinks roughly 4x for float32 states. Lossy
    by construction — only use it where the accuracy trade-off is acceptable.
    """

    def __init__(self) -> None:
        self._key_codes: list[list[tuple[Tensor, Tensor]]] = []
        self._value_codes: list[list[tuple[Tensor, Tensor]]] = []

    def __len__(self) -> int:
        return len(self._key_codes)

    def _quantize(self, x: Tensor) -> tuple[Tensor, Tensor]:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        codes = (x / scale).round().clamp(-127, 127).to(tensorplay.int8)
        return codes, scale

    @staticmethod
    def _cat_stored(stored: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
        codes = tensorplay.cat([c for c, _ in stored], dim=2)
        scales = tensorplay.cat([s for _, s in stored], dim=2)
        return codes, scales

    def update(self, key: Tensor, value: Tensor, layer_idx: int = 0) -> tuple[Tensor, Tensor]:
        while len(self._key_codes) <= layer_idx:
            self._key_codes.append([])
            self._value_codes.append([])
        self._key_codes[layer_idx].append(self._quantize(key))
        self._value_codes[layer_idx].append(self._quantize(value))
        k_codes, k_scales = self._cat_stored(self._key_codes[layer_idx])
        v_codes, v_scales = self._cat_stored(self._value_codes[layer_idx])
        return (
            k_codes.to(tensorplay.float32) * k_scales,
            v_codes.to(tensorplay.float32) * v_scales,
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._key_codes) or not self._key_codes[layer_idx]:
            return 0
        return sum(codes.shape[2] for codes, _ in self._key_codes[layer_idx])

    def reset(self) -> None:
        self._key_codes.clear()
        self._value_codes.clear()


class LinearStateCache:
    """Bounded per-layer state for recurrent token mixers.

    ``conv_states[i]`` keeps the last ``kernel_size - 1`` inputs of layer ``i``'s
    causal convolution, shape ``[batch, conv_dim, kernel_size - 1]``.
    ``recurrent_states[i]`` keeps the mixer's recurrent matrix, shape
    ``[batch, heads, key_dim, value_dim]``. Layers opt in by writing with
    :meth:`update_conv_state` / :meth:`update_recurrent_state`; a layer absent
    from both maps has no previous state.
    """

    def __init__(self) -> None:
        self.conv_states: dict[int, Tensor] = {}
        self.recurrent_states: dict[int, Tensor] = {}

    def has_previous_state(self, layer_idx: int = 0) -> bool:
        return layer_idx in self.conv_states or layer_idx in self.recurrent_states

    def update_conv_state(self, layer_idx: int, conv_state: Tensor, kernel_size: int) -> Tensor:
        """Roll the convolution window forward and return the padded inputs.

        ``conv_state`` holds the new inputs ``[batch, conv_dim, seq]``; the
        stored window keeps the trailing ``kernel_size - 1`` columns so a
        single-token decode step can reconstruct its full receptive field.
        """
        previous = self.conv_states.get(layer_idx)
        if previous is not None and previous.shape[-1] == kernel_size - 1:
            conv_state = tensorplay.cat([previous, conv_state], dim=-1)
        self.conv_states[layer_idx] = conv_state[..., -(kernel_size - 1):]
        return conv_state

    def update_recurrent_state(self, layer_idx: int, state: Tensor) -> Tensor:
        self.recurrent_states[layer_idx] = state
        return state

    def reset(self) -> None:
        self.conv_states.clear()
        self.recurrent_states.clear()


# ---------------------------------------------------------------------------
# Optional VMM capability probe & portable non-CUDA slab paged cache fallback
# ---------------------------------------------------------------------------

_VMM_BACKENDS: dict[str, tuple[Callable[[Any], bool], Callable[..., Any] | None]] = {}
_VMM_LOCK = threading.RLock()


def _normalize_cache_device(device: Any) -> tuple[str, tensorplay.device]:
    if device is None:
        acc = tensorplay.accelerator.current_accelerator(check_available=True)
        if acc is not None:
            dev = tensorplay.device(acc.type, tensorplay.accelerator.current_device_index())
            return dev.type, dev
        if tensorplay.cuda.is_available():
            dev = tensorplay.device("cuda", tensorplay.cuda.current_device())
            return "cuda", dev
        dev = tensorplay.device("cpu")
        return "cpu", dev
    if isinstance(device, int):
        if tensorplay.cuda.is_available():
            dev = tensorplay.device("cuda", device)
            return "cuda", dev
        dev = tensorplay.device("cpu")
        return "cpu", dev
    dev = device if isinstance(device, tensorplay.device) else tensorplay.device(str(device))
    return dev.type.lower(), dev


def register_vmm_backend(
    backend: str,
    probe_fn: Callable[[Any], bool],
    cache_factory: Callable[..., Cache] | None = None,
) -> None:
    """Register an optional VMM capability probe (and optional cache factory)
    for a non-CUDA accelerator backend."""
    key = str(backend).strip().lower()
    if not key:
        raise ValueError("backend must be a non-empty string")
    if not callable(probe_fn):
        raise TypeError("probe_fn must be callable")
    with _VMM_LOCK:
        _VMM_BACKENDS[key] = (probe_fn, cache_factory)


def unregister_vmm_backend(backend: str) -> bool:
    """Remove a previously registered VMM backend hook."""
    key = str(backend).strip().lower()
    with _VMM_LOCK:
        return _VMM_BACKENDS.pop(key, None) is not None


def is_vmm_available(device: Any = None) -> bool:
    """Return ``True`` if virtual-memory paged caching is available on ``device``.

    Never throws on CPU, MPS, Vulkan, or out-of-tree PrivateUse1 backends.
    """
    if isinstance(device, str):
        raw_key = device.strip().lower().split(":", 1)[0]
        with _VMM_LOCK:
            direct = _VMM_BACKENDS.get(raw_key)
        if direct is not None:
            try:
                return bool(direct[0](device))
            except Exception:
                return False
    try:
        backend_type, dev = _normalize_cache_device(device)
    except Exception:
        return False
    if backend_type == "cpu":
        return False
    with _VMM_LOCK:
        entry = _VMM_BACKENDS.get(backend_type)
    if entry is not None:
        try:
            return bool(entry[0](dev))
        except Exception:
            return False
    if backend_type == "cuda":
        if not tensorplay.cuda.is_available():
            return False
        try:
            idx = dev.index if dev.index is not None and dev.index >= 0 else tensorplay.cuda.current_device()
            probe = tensorplay.cuda.VMMArena(idx, 4)
            chunk = probe.chunk_size
            del probe
            return int(chunk) > 0
        except Exception:
            return False
    return False


class _SlabLayerState:
    __slots__ = (
        "k_pool",
        "v_pool",
        "table",
        "seqused",
        "free_pages",
        "pages_per_row",
        "seq_lens",
        "page_refs",
        "allocated",
        "host_snapshot",
    )

    def __init__(
        self,
        k_pool: Tensor | None,
        v_pool: Tensor | None,
        table: Tensor,
        seqused: Tensor,
        batch: int,
        num_pages: int,
    ) -> None:
        self.k_pool = k_pool
        self.v_pool = v_pool
        self.table = table
        self.seqused = seqused
        self.free_pages = list(range(num_pages - 1, -1, -1))
        self.pages_per_row: list[list[int]] = [[] for _ in range(batch)]
        self.seq_lens = [0] * batch
        self.page_refs: dict[int, int] = {}
        self.allocated: set[int] = set()
        self.host_snapshot: tuple[list[int], Tensor, Tensor] | None = None


class SlabPagedCache(Cache):
    """Portable slab-backed paged KV cache for CPU and non-CUDA accelerators.

    Provides the same lifecycle contract as :class:`VMMPagedCache` — block
    tables, page reference counting with copy-on-write ``fork_row`` /
    ``share_prefix``, and ``suspend()`` / ``resume()`` host offloading —
    without requiring CUDA virtual memory mapping.
    """

    def __init__(
        self,
        block_size: int = 128,
        num_pages: int = 128,
        *,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: Any = tensorplay.float16,
        num_layers: int = 1,
        device: Any = None,
        max_blocks_per_row: int | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if num_pages <= 0:
            raise ValueError(f"num_pages must be positive, got {num_pages}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if not isinstance(dtype, tensorplay.dtype):
            dtype = getattr(tensorplay, str(dtype))
        self.block_size = int(block_size)
        self.num_pages = int(num_pages)
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.num_layers = int(num_layers)
        self.max_blocks_per_row = int(num_pages if max_blocks_per_row is None else max_blocks_per_row)
        _, dev = _normalize_cache_device(device)
        self._device_obj = dev
        self._device = str(dev)
        self._itemsize = int(tensorplay.empty((), dtype=dtype).element_size())
        self._page_bytes = self.block_size * self.num_kv_heads * self.head_dim * self._itemsize
        self._layers: dict[int, _SlabLayerState] = {}
        self._suspended = False

    @property
    def page_bytes(self) -> int:
        return self._page_bytes

    @property
    def device(self) -> tensorplay.device:
        return self._device_obj

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    @property
    def mapped_bytes(self) -> int:
        if self._suspended:
            return 0
        return sum(
            2 * len(state.allocated) * self._page_bytes
            for state in self._layers.values()
        )

    def _ensure_layer(self, layer_idx: int) -> _SlabLayerState:
        if self._suspended:
            raise RuntimeError("SlabPagedCache is suspended; call resume() before accessing pages")
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")
        state = self._layers.get(layer_idx)
        if state is not None:
            return state
        k_pool = tensorplay.zeros(
            self.num_pages,
            self.block_size,
            self.num_kv_heads,
            self.head_dim,
            dtype=self.dtype,
            device=self._device_obj,
        )
        v_pool = tensorplay.zeros(
            self.num_pages,
            self.block_size,
            self.num_kv_heads,
            self.head_dim,
            dtype=self.dtype,
            device=self._device_obj,
        )
        table = tensorplay.zeros(
            self.batch_size, self.max_blocks_per_row, dtype=tensorplay.int32, device=self._device_obj
        )
        seqused = tensorplay.zeros(self.batch_size, dtype=tensorplay.int32, device=self._device_obj)
        state = _SlabLayerState(k_pool, v_pool, table, seqused, self.batch_size, self.num_pages)
        self._layers[layer_idx] = state
        return state

    def _alloc_page(self, state: _SlabLayerState) -> int:
        if not state.free_pages:
            raise RuntimeError(f"SlabPagedCache out of pages (capacity={self.num_pages})")
        pid = state.free_pages.pop()
        state.allocated.add(pid)
        state.page_refs[pid] = 1
        return pid

    def _decref_page(self, state: _SlabLayerState, pid: int) -> None:
        refs = state.page_refs.get(pid, 0) - 1
        if refs <= 0:
            state.page_refs.pop(pid, None)
            state.allocated.discard(pid)
            state.free_pages.append(pid)
        else:
            state.page_refs[pid] = refs

    def _sync_row_meta(self, state: _SlabLayerState, row: int) -> None:
        pages = state.pages_per_row[row]
        if pages:
            state.table[row, : len(pages)] = tensorplay.tensor(
                pages, dtype=tensorplay.int32, device=self._device_obj
            )
        state.seqused[row] = state.seq_lens[row]

    def key_pool(self, layer_idx: int = 0) -> Tensor:
        state = self._ensure_layer(layer_idx)
        assert state.k_pool is not None
        return state.k_pool

    def value_pool(self, layer_idx: int = 0) -> Tensor:
        state = self._ensure_layer(layer_idx)
        assert state.v_pool is not None
        return state.v_pool

    def block_table(self, layer_idx: int = 0) -> Tensor:
        return self._ensure_layer(layer_idx).table

    def seqused_k(self, layer_idx: int = 0) -> Tensor:
        return self._ensure_layer(layer_idx).seqused

    def append(
        self,
        key: Tensor,
        value: Tensor,
        layer_idx: int = 0,
        *,
        rows: list[int] | None = None,
    ) -> None:
        """Append ``key``/``value`` ``[B_sub, H_kv, S, D]`` into paged slabs."""
        state = self._ensure_layer(layer_idx)
        assert state.k_pool is not None and state.v_pool is not None
        b_sub, _, seq, _ = key.shape
        target_rows = list(range(b_sub)) if rows is None else list(rows)
        if len(target_rows) != b_sub:
            raise ValueError(f"rows length {len(target_rows)} != batch {b_sub}")

        k_bshd = key.transpose(1, 2).to(dtype=self.dtype, device=self._device_obj)
        v_bshd = value.transpose(1, 2).to(dtype=self.dtype, device=self._device_obj)
        for i, row in enumerate(target_rows):
            cur = state.seq_lens[row]
            written = 0
            while written < seq:
                pos = cur + written
                block_idx = pos // self.block_size
                offset = pos % self.block_size
                chunk = min(self.block_size - offset, seq - written)
                if block_idx == len(state.pages_per_row[row]):
                    if len(state.pages_per_row[row]) >= self.max_blocks_per_row:
                        raise RuntimeError(
                            f"SlabPagedCache row {row} exceeded max_blocks_per_row {self.max_blocks_per_row}"
                        )
                    pid = self._alloc_page(state)
                    state.pages_per_row[row].append(pid)
                else:
                    pid = state.pages_per_row[row][block_idx]
                    # Copy-on-write when mutating a shared partial page.
                    if state.page_refs.get(pid, 1) > 1:
                        new_pid = self._alloc_page(state)
                        state.k_pool[new_pid].copy_(state.k_pool[pid])
                        state.v_pool[new_pid].copy_(state.v_pool[pid])
                        self._decref_page(state, pid)
                        state.pages_per_row[row][block_idx] = new_pid
                        pid = new_pid
                state.k_pool[pid, offset : offset + chunk].copy_(k_bshd[i, written : written + chunk])
                state.v_pool[pid, offset : offset + chunk].copy_(v_bshd[i, written : written + chunk])
                written += chunk
            state.seq_lens[row] = cur + seq
            self._sync_row_meta(state, row)

    def update(self, key: Tensor, value: Tensor, layer_idx: int = 0) -> tuple[Tensor, Tensor]:
        """Append ``key``/``value`` and return contiguous ``[B, H_kv, S_total, D]`` views."""
        self.append(key, value, layer_idx=layer_idx)
        state = self._ensure_layer(layer_idx)
        assert state.k_pool is not None and state.v_pool is not None
        b_sub = int(key.shape[0])
        max_len = max(state.seq_lens[:b_sub]) if b_sub > 0 else 0
        k_rows: list[Tensor] = []
        v_rows: list[Tensor] = []
        for row in range(b_sub):
            n_tok = state.seq_lens[row]
            pages = state.pages_per_row[row]
            if not pages or n_tok == 0:
                k_rows.append(
                    tensorplay.zeros(1, self.num_kv_heads, max_len, self.head_dim, dtype=self.dtype, device=self._device_obj)
                )
                v_rows.append(
                    tensorplay.zeros(1, self.num_kv_heads, max_len, self.head_dim, dtype=self.dtype, device=self._device_obj)
                )
                continue
            p_idx = tensorplay.tensor(pages, dtype=tensorplay.int64, device=self._device_obj)
            k_flat = state.k_pool[p_idx].reshape(-1, self.num_kv_heads, self.head_dim)[:n_tok]
            v_flat = state.v_pool[p_idx].reshape(-1, self.num_kv_heads, self.head_dim)[:n_tok]
            k_rows.append(k_flat.transpose(0, 1).unsqueeze(0))
            v_rows.append(v_flat.transpose(0, 1).unsqueeze(0))
        return tensorplay.cat(k_rows, dim=0), tensorplay.cat(v_rows, dim=0)

    def fork_row(self, src_row: int, dst_row: int, layer_idx: int | None = None) -> None:
        """Share all pages of ``src_row`` into ``dst_row`` with copy-on-write."""
        target_layers = list(self._layers.keys()) if layer_idx is None else [layer_idx]
        for lidx in target_layers:
            state = self._ensure_layer(lidx)
            for pid in state.pages_per_row[dst_row]:
                self._decref_page(state, pid)
            src_pages = list(state.pages_per_row[src_row])
            for pid in src_pages:
                state.page_refs[pid] = state.page_refs.get(pid, 0) + 1
            state.pages_per_row[dst_row] = src_pages
            state.seq_lens[dst_row] = state.seq_lens[src_row]
            self._sync_row_meta(state, dst_row)

    def share_prefix(
        self, src_row: int, dst_row: int, prefix_tokens: int, layer_idx: int | None = None
    ) -> None:
        """Share ``prefix_tokens`` leading tokens from ``src_row`` to ``dst_row``."""
        n_blocks = (prefix_tokens + self.block_size - 1) // self.block_size
        target_layers = list(self._layers.keys()) if layer_idx is None else [layer_idx]
        for lidx in target_layers:
            state = self._ensure_layer(lidx)
            if prefix_tokens > state.seq_lens[src_row]:
                raise ValueError(
                    f"prefix_tokens {prefix_tokens} exceeds source row length {state.seq_lens[src_row]}"
                )
            for pid in state.pages_per_row[dst_row]:
                self._decref_page(state, pid)
            shared = list(state.pages_per_row[src_row][:n_blocks])
            for pid in shared:
                state.page_refs[pid] = state.page_refs.get(pid, 0) + 1
            state.pages_per_row[dst_row] = shared
            state.seq_lens[dst_row] = prefix_tokens
            self._sync_row_meta(state, dst_row)

    def free_row(self, row: int, layer_idx: int | None = None) -> None:
        """Release all pages owned by ``row``."""
        target_layers = list(self._layers.keys()) if layer_idx is None else [layer_idx]
        for lidx in target_layers:
            state = self._layers.get(lidx)
            if state is None:
                continue
            for pid in state.pages_per_row[row]:
                self._decref_page(state, pid)
            state.pages_per_row[row] = []
            state.seq_lens[row] = 0
            state.seqused[row] = 0

    def suspend(self) -> int:
        """Snapshot live pages to host memory and free device slab pools.

        Returns the number of device bytes released.
        """
        if self._suspended:
            return 0
        freed = 0
        for state in self._layers.values():
            live_pages = sorted(state.allocated)
            if live_pages and state.k_pool is not None and state.v_pool is not None:
                idx = tensorplay.tensor(live_pages, dtype=tensorplay.int64, device=self._device_obj)
                k_snap = state.k_pool[idx].to("cpu").clone()
                v_snap = state.v_pool[idx].to("cpu").clone()
                state.host_snapshot = (live_pages, k_snap, v_snap)
            else:
                state.host_snapshot = ([], tensorplay.empty(0, dtype=self.dtype), tensorplay.empty(0, dtype=self.dtype))
            if state.k_pool is not None:
                freed += state.k_pool.numel() * state.k_pool.element_size()
            if state.v_pool is not None:
                freed += state.v_pool.numel() * state.v_pool.element_size()
            state.k_pool = None
            state.v_pool = None
        self._suspended = True
        if self._device_obj.type != "cpu":
            try:
                tensorplay.accelerator.empty_cache()
            except Exception:
                pass
        return freed

    def resume(self) -> None:
        """Reallocate device slab pools and restore live pages from host."""
        if not self._suspended:
            return
        for state in self._layers.values():
            k_pool = tensorplay.zeros(
                self.num_pages,
                self.block_size,
                self.num_kv_heads,
                self.head_dim,
                dtype=self.dtype,
                device=self._device_obj,
            )
            v_pool = tensorplay.zeros(
                self.num_pages,
                self.block_size,
                self.num_kv_heads,
                self.head_dim,
                dtype=self.dtype,
                device=self._device_obj,
            )
            if state.host_snapshot is not None:
                live_pages, k_snap, v_snap = state.host_snapshot
                if live_pages:
                    idx = tensorplay.tensor(live_pages, dtype=tensorplay.int64, device=self._device_obj)
                    k_pool[idx] = k_snap.to(device=self._device_obj)
                    v_pool[idx] = v_snap.to(device=self._device_obj)
                state.host_snapshot = None
            state.k_pool = k_pool
            state.v_pool = v_pool
        self._suspended = False

    def get_seq_length(self, layer_idx: int = 0, row: int = 0) -> int:
        state = self._layers.get(layer_idx)
        if state is None:
            return 0
        return state.seq_lens[row]

    def reset(self) -> None:
        self._layers.clear()
        self._suspended = False


def create_paged_cache(
    block_size: int = 128,
    num_pages: int = 128,
    *,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: Any = tensorplay.float16,
    num_layers: int = 1,
    device: Any = None,
    max_blocks_per_row: int | None = None,
    reserve_bytes: int = 0,
    prefer_vmm: bool = True,
) -> Cache:
    """Create the optimal paged KV cache for ``device``.

    Uses :class:`VMMPagedCache` (or a registered backend VMM cache factory)
    when ``prefer_vmm=True`` and :func:`is_vmm_available` succeeds, falling
    back cleanly to :class:`SlabPagedCache` on CPU and non-VMM accelerators.
    """
    backend_type, dev = _normalize_cache_device(device)
    if prefer_vmm and is_vmm_available(dev):
        with _VMM_LOCK:
            entry = _VMM_BACKENDS.get(backend_type)
        if entry is not None and entry[1] is not None:
            return entry[1](
                block_size=block_size,
                num_pages=num_pages,
                batch_size=batch_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                num_layers=num_layers,
                device=dev,
                max_blocks_per_row=max_blocks_per_row,
                reserve_bytes=reserve_bytes,
            )
        if backend_type == "cuda":
            return VMMPagedCache(
                block_size=block_size,
                num_pages=num_pages,
                batch_size=batch_size,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                num_layers=num_layers,
                device=dev,
                max_blocks_per_row=max_blocks_per_row,
                reserve_bytes=reserve_bytes,
            )
    return SlabPagedCache(
        block_size=block_size,
        num_pages=num_pages,
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        num_layers=num_layers,
        device=dev,
        max_blocks_per_row=max_blocks_per_row,
    )
