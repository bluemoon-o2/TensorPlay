# mypy: allow-untyped-defs
"""Virtual-memory-backed paged key/value cache.

``VMMPagedCache`` combines three pieces that otherwise live apart:

* a page table and pool layout consumed directly by the fused paged-attention
  schedule (``block_size`` should be a multiple of 128 for the native CUDA
  route; other sizes fall back to the composite page gather);
* CUDA virtual-memory regions whose addresses stay fixed for the lifetime of
  the cache while physical chunks are mapped only for pages that are allocated
  and unmapped again when those pages are released;
* suspend/resume, which snapshots live pages to host memory, releases every
  physical chunk, and later restores the same virtual addresses so tensors and
  captured CUDA graphs keep working without rebinding pointers;
* page-level sharing and copy-on-write: several rows can fork a shared prefix
  without copying its pages, and a row that writes into a shared partial page
  copies only that page before mutation.

The cache is an inference paged KV store: its ``update`` method follows the
common cache protocol by gathering a contiguous view, while ``append`` plus
``attention``/``key_pool``/``value_pool``/``block_table``/``seqused_k`` feed
the paged attention kernel without a gather.
"""

from __future__ import annotations

from typing import Any, Iterable

import tensorplay
from tensorplay import Tensor
from tensorplay.cuda import _get_device_index

from ._cache_protocol import Cache

__all__ = ["VMMPagedCache"]

_FP8_KV_DTYPES: tuple[Any, ...] = tuple(
    dt
    for name in ("float8_e4m3fn", "float8_e5m2")
    if (dt := getattr(tensorplay, name, None)) is not None
)
_SUPPORTED_CACHE_DTYPES: tuple[Any, ...] = (
    tensorplay.float16,
    tensorplay.bfloat16,
    tensorplay.float32,
    *_FP8_KV_DTYPES,
)


class _LayerState:
    __slots__ = (
        "region",
        "k_pool",
        "v_pool",
        "table",
        "seqused",
        "free_pages",
        "pages_per_row",
        "seq_lens",
        "chunk_refs",
        "page_refs",
        "allocated",
        "host_snapshot",
        "prefix_plans",
        "slot_table",
    )

    def __init__(
        self,
        region: Any,
        k_pool: Tensor,
        v_pool: Tensor,
        table: Tensor,
        seqused: Tensor,
        batch: int,
        num_pages: int,
    ) -> None:
        self.region = region
        self.k_pool = k_pool
        self.v_pool = v_pool
        self.table = table
        self.seqused = seqused
        self.free_pages = list(range(num_pages - 1, -1, -1))
        self.pages_per_row: list[list[int]] = [[] for _ in range(batch)]
        self.seq_lens = [0] * batch
        self.chunk_refs: dict[int, int] = {}
        self.page_refs: dict[int, int] = {}
        self.allocated: set[int] = set()
        self.host_snapshot: tuple[list[int], Tensor, Tensor] | None = None
        # Cached decode plans for rows sharing leading prefix pages; cleared
        # whenever the page tables or row lengths change.
        self.prefix_plans: dict[
            tuple[int, int, bool], dict[str, Any] | None
        ] = {}
        # Cached per-block slot table for single-token append: shape
        # [block_size, batch] int64 with the flat pool row for each offset.
        self.slot_table: tuple[
            tuple[int, tuple[int, ...]], Tensor
        ] | None = None


def _chunk_runs(chunks: Iterable[int]) -> list[tuple[int, int]]:
    ordered = sorted(set(int(chunk) for chunk in chunks))
    if not ordered:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for chunk in ordered[1:]:
        if chunk == previous + 1:
            previous = chunk
            continue
        runs.append((start, previous - start + 1))
        start = previous = chunk
    runs.append((start, previous - start + 1))
    return runs


class VMMPagedCache(Cache):
    """CUDA virtual-memory paged cache with on-demand residency.

    Args:
        block_size: tokens per page.  Use a multiple of 128 for the native
            fused paged-attention schedule; smaller or other sizes still work
            through the composite page-gather path.
        num_pages: total pages available per layer (shared by all rows).
        batch_size: number of rows managed by the cache.
        num_kv_heads: key/value head count (grouped-query heads share these).
        head_dim: per-head feature width.
        dtype: key/value dtype (float16 or bfloat16 for the fused kernel).
        num_layers: maximum number of layers the cache may hold.
        device: CUDA device index, device object or device string.
        max_blocks_per_row: optional block-table width; defaults to
            ``num_pages`` so one row may use the whole pool.
        reserve_bytes: virtual bytes reserved by the backing arena; ``0``
            reserves the aligned virtual range needed by all configured layers.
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
        reserve_bytes: int = 0,
    ) -> None:
        if not tensorplay.cuda.is_available():
            raise RuntimeError("VMMPagedCache requires CUDA")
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
        if dtype not in _SUPPORTED_CACHE_DTYPES:
            raise TypeError(
                f"VMMPagedCache does not support dtype {dtype}; "
                f"supported dtypes are {_SUPPORTED_CACHE_DTYPES}"
            )
        if max_blocks_per_row is None:
            max_blocks_per_row = num_pages
        max_blocks_per_row = int(max_blocks_per_row)
        if max_blocks_per_row <= 0:
            raise ValueError(
                f"max_blocks_per_row must be positive, got {max_blocks_per_row}"
            )

        self.block_size = int(block_size)
        self.num_pages = int(num_pages)
        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.num_layers = int(num_layers)
        self.max_blocks_per_row = max_blocks_per_row
        self.device_index = _get_device_index(device, optional=True)
        self._device = f"cuda:{self.device_index}"
        self._device_obj = tensorplay.device(self._device)

        self._itemsize = int(tensorplay.empty((), dtype=dtype).element_size())
        self._page_bytes = (
            self.block_size * self.num_kv_heads * self.head_dim * self._itemsize
        )
        # Chunk granularity is device-defined and the pool layout depends on
        # it, so probe it before reserving the arena.
        probe = tensorplay.cuda.VMMArena(self.device_index, 4)
        self._chunk = probe.chunk_size
        del probe
        # Keep K and V in separate, chunk-aligned halves of one named region so
        # freeing all pages of one kind releases its chunks independently while
        # both pool views stay in one fixed virtual-address range.
        self._chunks_per_half = (
            self._page_bytes * self.num_pages + self._chunk - 1
        ) // self._chunk
        self._v_offset = self._chunks_per_half * self._chunk
        self._region_bytes = 2 * self._v_offset
        required = self._region_bytes * self.num_layers
        requested = required if int(reserve_bytes) == 0 else int(reserve_bytes)
        if requested < required:
            raise ValueError(
                f"reserve_bytes {requested} is smaller than the {required} bytes "
                "required by the configured layers"
            )
        reserve = ((requested + self._chunk - 1) // self._chunk) * self._chunk
        self._arena = tensorplay.cuda.VMMArena(self.device_index, reserve)
        self._regions: dict[int, Any] = {}
        self._layers: dict[int, _LayerState] = {}
        self._suspended = False
        # Grouped decode reuses a per-group cumulative query table so the
        # decode step pays no table construction on its critical path.
        self._grouped_cu: dict[int, Any] = {}
        # Optional callback invoked when an append needs more free pages than
        # the pool currently owns; upper layers can evict cached pages here.
        self._page_evictor: Any = None

    # -- introspection -----------------------------------------------------

    @property
    def page_bytes(self) -> int:
        return self._page_bytes

    @property
    def chunk_size(self) -> int:
        return self._chunk

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    @property
    def arena(self) -> Any:
        return self._arena

    @property
    def mapped_bytes(self) -> int:
        return sum(
            region.info.mapped_bytes for region in self._regions.values()
        )

    @property
    def virtual_bytes(self) -> int:
        return self._region_bytes * max(1, len(self._regions))

    def allocated_pages(self, layer_idx: int = 0) -> int:
        state = self._layers.get(layer_idx)
        return 0 if state is None else len(state.allocated)

    def mapped_chunks(self, layer_idx: int = 0) -> int:
        state = self._layers.get(layer_idx)
        return 0 if state is None else state.region.info.mapped_chunks

    def total_chunks(self, layer_idx: int = 0) -> int:
        state = self._layers.get(layer_idx)
        return 0 if state is None else state.region.info.total_chunks

    def region_name(self, layer_idx: int = 0) -> str:
        return f"vmm_kv_layer{layer_idx}"

    # -- layer construction / chunk residency ------------------------------

    def _check_layer_index(self, layer_idx: int) -> None:
        if not isinstance(layer_idx, int) or layer_idx < 0:
            raise ValueError(
                f"layer_idx must be a non-negative integer, got {layer_idx!r}"
            )
        if layer_idx >= self.num_layers:
            raise IndexError(
                f"layer_idx {layer_idx} is outside the cache's {self.num_layers} layers"
            )

    def _ensure_layer(self, layer_idx: int) -> _LayerState:
        self._check_layer_index(layer_idx)
        state = self._layers.get(layer_idx)
        if state is not None:
            return state
        region = self._regions.get(layer_idx)
        if region is None:
            region = self._arena.add_region(
                self.region_name(layer_idx), self._region_bytes
            )
            self._regions[layer_idx] = region
        shape = (
            self.num_pages,
            self.block_size,
            self.num_kv_heads,
            self.head_dim,
        )
        k_pool = region.tensor(
            shape,
            self.dtype,
            offset=0,
            require_mapped=False,
        )
        v_pool = region.tensor(
            shape,
            self.dtype,
            offset=self._v_offset,
            require_mapped=False,
        )
        table = tensorplay.full(
            (self.batch_size, self.max_blocks_per_row),
            -1,
            dtype=tensorplay.int32,
            device=self._device,
        )
        seqused = tensorplay.zeros(
            self.batch_size, dtype=tensorplay.int32, device=self._device
        )
        state = _LayerState(
            region,
            k_pool,
            v_pool,
            table,
            seqused,
            self.batch_size,
            self.num_pages,
        )
        self._layers[layer_idx] = state
        return state

    def _require_layer(self, layer_idx: int) -> _LayerState:
        state = self._layers.get(layer_idx)
        if state is None:
            raise RuntimeError(f"layer {layer_idx} has not been populated")
        return state

    def _require_active(self, operation: str) -> None:
        if self._suspended:
            raise RuntimeError(
                f"VMMPagedCache is suspended; call resume() before {operation}"
            )

    def _chunks_for_page(self, page: int) -> tuple[int, ...]:
        start = page * self._page_bytes
        end = start + self._page_bytes - 1
        chunks: list[int] = []
        for base in (0, self._v_offset):
            first = (base + start) // self._chunk
            last = (base + end) // self._chunk
            chunks.extend(range(first, last + 1))
        return tuple(chunks)

    def _map_chunks(self, state: _LayerState, chunks: Iterable[int]) -> None:
        for start, count in _chunk_runs(chunks):
            state.region.map(start * self._chunk, count * self._chunk)

    def _unmap_chunks(self, state: _LayerState, chunks: Iterable[int]) -> None:
        for start, count in _chunk_runs(chunks):
            state.region.unmap(start * self._chunk, count * self._chunk)

    def _retain_pages(self, state: _LayerState, pages: Iterable[int]) -> None:
        new_chunks: set[int] = set()
        for page in pages:
            refs = state.page_refs.get(page, 0)
            if refs == 0:
                state.allocated.add(page)
            state.page_refs[page] = refs + 1
            for chunk in self._chunks_for_page(page):
                previous = state.chunk_refs.get(chunk, 0)
                if previous == 0:
                    new_chunks.add(chunk)
                state.chunk_refs[chunk] = previous + 1
        if not self._suspended and new_chunks:
            self._map_chunks(state, new_chunks)

    def _release_pages(self, state: _LayerState, pages: Iterable[int]) -> None:
        emptied: set[int] = set()
        for page in pages:
            refs = state.page_refs.get(page, 0)
            if refs <= 0:
                continue
            refs -= 1
            if refs == 0:
                state.page_refs.pop(page, None)
                state.allocated.discard(page)
                state.free_pages.append(page)
            else:
                state.page_refs[page] = refs
            for chunk in self._chunks_for_page(page):
                remaining = state.chunk_refs.get(chunk, 0) - 1
                if remaining <= 0:
                    state.chunk_refs.pop(chunk, None)
                    emptied.add(chunk)
                else:
                    state.chunk_refs[chunk] = remaining
        if not self._suspended and emptied:
            self._unmap_chunks(state, emptied)

    # -- public pool accessors ---------------------------------------------

    def key_pool(self, layer_idx: int = 0) -> Tensor:
        return self._ensure_layer(layer_idx).k_pool

    def value_pool(self, layer_idx: int = 0) -> Tensor:
        return self._ensure_layer(layer_idx).v_pool

    def block_table(self, layer_idx: int = 0) -> Tensor:
        return self._ensure_layer(layer_idx).table

    def seqused_k(self, layer_idx: int = 0) -> Tensor:
        return self._ensure_layer(layer_idx).seqused

    def row_seq_lengths(self, layer_idx: int = 0) -> tuple[int, ...]:
        state = self._layers.get(layer_idx)
        return () if state is None else tuple(state.seq_lens)

    def populated_layers(self) -> tuple[int, ...]:
        return tuple(sorted(self._layers))

    def set_page_evictor(self, evictor: Any) -> None:
        """Install a callback receiving the number of extra pages needed.

        The callback runs before an append fails for capacity and may release
        unreferenced pages back into the per-layer free lists.
        """
        self._page_evictor = evictor

    def row_pages(self, row: int, layer_idx: int = 0) -> tuple[int, ...]:
        state = self._ensure_layer(layer_idx)
        if row < 0 or row >= self.batch_size:
            raise IndexError(f"batch index {row} out of range")
        return tuple(state.pages_per_row[row])

    def row_block_page(
        self, row: int, block_idx: int, layer_idx: int = 0
    ) -> int:
        state = self._require_layer(layer_idx)
        if row < 0 or row >= self.batch_size:
            raise IndexError(f"batch index {row} out of range")
        pages = state.pages_per_row[row]
        if block_idx < 0 or block_idx >= len(pages):
            raise IndexError(
                f"block_idx {block_idx} out of range for row {row} "
                f"({len(pages)} blocks)"
            )
        return int(pages[block_idx])

    def page_refcount(self, page: int, layer_idx: int = 0) -> int:
        state = self._require_layer(layer_idx)
        page_i = int(page)
        if page_i < 0 or page_i >= self.num_pages:
            raise IndexError(f"page index {page_i} out of range")
        return int(state.page_refs.get(page_i, 0))

    def retain_page(self, page: int, layer_idx: int = 0) -> None:
        self._require_active("retain_page")
        page_i = int(page)
        if page_i < 0 or page_i >= self.num_pages:
            raise IndexError(f"page index {page_i} out of range")
        state = self._ensure_layer(layer_idx)
        if page_i not in state.allocated:
            raise RuntimeError(
                f"cannot retain unallocated page {page_i} in layer {layer_idx}"
            )
        self._retain_pages(state, [page_i])

    def release_page(self, page: int, layer_idx: int = 0) -> None:
        self._require_active("release_page")
        page_i = int(page)
        if page_i < 0 or page_i >= self.num_pages:
            raise IndexError(f"page index {page_i} out of range")
        state = self._ensure_layer(layer_idx)
        self._release_pages(state, [page_i])

    def adopt_row_pages(
        self,
        row: int,
        pages: Iterable[int],
        seq_len: int,
        layer_idx: int = 0,
    ) -> None:
        """Replace one row with shared pages and a logical sequence length.

        The pages are retained by reference; existing row pages are released.
        This is the low-level primitive used by prefix caches to attach a
        previously materialized block chain without copying KV data.
        """
        self._require_active("adopt_row_pages")
        if row < 0 or row >= self.batch_size:
            raise IndexError(f"batch index {row} out of range")
        state = self._ensure_layer(layer_idx)
        page_list = [int(page) for page in pages]
        seq_len = int(seq_len)
        if seq_len < 0:
            raise ValueError(f"seq_len must be non-negative, got {seq_len}")
        needed = (seq_len + self.block_size - 1) // self.block_size
        if len(page_list) != needed:
            raise ValueError(
                f"seq_len {seq_len} needs {needed} pages, got {len(page_list)}"
            )
        if needed > self.max_blocks_per_row:
            raise ValueError(
                f"row {row} needs {needed} blocks, "
                f"block table holds {self.max_blocks_per_row}"
            )
        for page_i in page_list:
            if page_i < 0 or page_i >= self.num_pages:
                raise IndexError(f"page index {page_i} out of range")
            if page_i not in state.allocated:
                raise RuntimeError(
                    f"cannot adopt unallocated page {page_i} in layer {layer_idx}"
                )
        # Retain new pages BEFORE releasing old pages so overlapping adoption
        # (including self-adoption) never drops a live page's refcount to zero
        # or unmaps its physical VMM chunk.
        old_pages = list(state.pages_per_row[row])
        if page_list:
            self._retain_pages(state, page_list)
        if old_pages:
            self._release_pages(state, old_pages)
        state.pages_per_row[row] = list(page_list)
        state.table[row].fill_(-1)
        if page_list:
            state.table[row, :needed] = tensorplay.tensor(
                page_list, dtype=tensorplay.int32, device=self._device
            )
        state.seq_lens[row] = seq_len
        state.prefix_plans.clear()
        state.slot_table = None
        self._update_seqused(state)

    # -- cache writes ------------------------------------------------------

    def _check_kv(
        self,
        tensor: Tensor,
        name: str,
        expected_batch: int | None = None,
    ) -> None:
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")
        if tensor.dtype != self.dtype:
            raise TypeError(
                f"{name} dtype {tensor.dtype} does not match cache dtype {self.dtype}"
            )
        if tensor.device != self._device_obj:
            raise ValueError(
                f"{name} is on {tensor.device}, expected {self._device}"
            )
        if tensor.dim() != 4:
            raise ValueError(
                f"{name} must have shape [batch, heads, seq, head_dim], "
                f"got rank {tensor.dim()}"
            )
        batch, heads, _seq, dim = (int(tensor.shape[i]) for i in range(4))
        batch_target = self.batch_size if expected_batch is None else expected_batch
        if batch != batch_target:
            expected_label = (
                "cache batch_size" if expected_batch is None else "expected batch"
            )
            raise ValueError(
                f"{name} batch {batch} does not match {expected_label} {batch_target}"
            )
        if heads != self.num_kv_heads:
            raise ValueError(
                f"{name} has {heads} heads, cache holds {self.num_kv_heads} KV heads"
            )
        if dim != self.head_dim:
            raise ValueError(
                f"{name} head_dim {dim} does not match cache head_dim {self.head_dim}"
            )
        if int(tensor.shape[2]) <= 0:
            raise ValueError(f"{name} sequence length must be positive")

    def _update_seqused(self, state: _LayerState) -> None:
        state.seqused.copy_(
            tensorplay.tensor(
                state.seq_lens, dtype=tensorplay.int32, device=self._device
            )
        )

    def append(
        self,
        key: Tensor,
        value: Tensor,
        layer_idx: int = 0,
    ) -> None:
        """Store ``[batch, heads, seq, head_dim]`` key/value pages without
        gathering the full sequence."""
        self._require_active("append")
        self._check_kv(key, "key")
        self._check_kv(value, "value")
        if int(key.shape[2]) != int(value.shape[2]):
            raise ValueError("key and value sequence lengths must match")
        self._append_rows(key, value, list(range(self.batch_size)), layer_idx)

    def append_row(
        self,
        key: Tensor,
        value: Tensor,
        row: int,
        layer_idx: int = 0,
    ) -> None:
        """Append one row's keys/values, accepting ``[heads, seq, head_dim]``
        or a single-row ``[1, heads, seq, head_dim]`` tensor."""
        self._require_active("append_row")
        if row < 0 or row >= self.batch_size:
            raise IndexError(f"batch index {row} out of range")
        if key.dim() == 3 and value.dim() == 3:
            key4 = key.unsqueeze(0)
            value4 = value.unsqueeze(0)
        elif (
            key.dim() == 4
            and value.dim() == 4
            and int(key.shape[0]) == 1
            and int(value.shape[0]) == 1
        ):
            key4 = key
            value4 = value
        else:
            raise ValueError(
                "append_row expects [heads, seq, head_dim] or "
                "[1, heads, seq, head_dim] key/value tensors"
            )
        self._check_kv(key4, "key", expected_batch=1)
        self._check_kv(value4, "value", expected_batch=1)
        if int(key4.shape[2]) != int(value4.shape[2]):
            raise ValueError("key and value sequence lengths must match")
        self._append_rows(key4, value4, [int(row)], layer_idx)

    def _append_rows(
        self,
        key: Tensor,
        value: Tensor,
        rows: list[int],
        layer_idx: int,
    ) -> None:
        state = self._ensure_layer(layer_idx)
        seq = int(key.shape[2])
        starts = [state.seq_lens[row] for row in rows]
        all_rows_append = (
            len(rows) == self.batch_size
            and rows == list(range(self.batch_size))
        )
        same_starts = len(set(starts)) == 1
        have_before = [len(state.pages_per_row[row]) for row in rows]
        needed_per_row: list[int] = []
        cow_plan: list[tuple[int, int, int]] = []
        total_new = 0
        for index, row in enumerate(rows):
            start = starts[index]
            have = have_before[index]
            total = start + seq
            needed = (total + self.block_size - 1) // self.block_size
            if needed > self.max_blocks_per_row:
                raise RuntimeError(
                    f"VMMPagedCache overflow: row {row} needs {needed} blocks, "
                    f"block table holds {self.max_blocks_per_row}"
                )
            needed_per_row.append(needed)
            total_new += max(0, needed - have)
            if start % self.block_size != 0 and have > 0:
                page_slot = start // self.block_size
                old_page = state.pages_per_row[row][page_slot]
                if state.page_refs.get(old_page, 0) > 1:
                    cow_plan.append((index, page_slot, old_page))
                    total_new += 1
        if total_new > len(state.free_pages) and self._page_evictor is not None:
            self._page_evictor(total_new - len(state.free_pages))
        if total_new > len(state.free_pages):
            raise RuntimeError(
                f"VMMPagedCache overflow: {total_new} pages needed, "
                f"{len(state.free_pages)} free"
            )

        new_pages: list[int] = []
        equal_growth = (
            len(rows) == self.batch_size
            and rows == list(range(self.batch_size))
            and len(set(have_before)) == 1
            and len(set(needed_per_row)) == 1
            and needed_per_row[0] > have_before[0]
        )
        if equal_growth:
            have = have_before[0]
            needed = needed_per_row[0]
            growth = needed - have
            table_values: list[list[int]] = []
            for row in rows:
                allocated = [state.free_pages.pop() for _ in range(growth)]
                state.pages_per_row[row].extend(allocated)
                new_pages.extend(allocated)
                table_values.append(allocated)
            state.table[:, have:needed] = tensorplay.tensor(
                table_values, dtype=tensorplay.int32, device=self._device
            )
        else:
            for index, row in enumerate(rows):
                have = have_before[index]
                needed = needed_per_row[index]
                if needed > have:
                    allocated = [
                        state.free_pages.pop() for _ in range(needed - have)
                    ]
                    state.pages_per_row[row].extend(allocated)
                    new_pages.extend(allocated)
                    table_chunk = tensorplay.tensor(
                        allocated, dtype=tensorplay.int32, device=self._device
                    )
                    state.table[row, have:needed] = table_chunk

        cow_alloc: list[tuple[int, int, int, int]] = []
        for index, page_slot, old_page in cow_plan:
            new_page = state.free_pages.pop()
            new_pages.append(new_page)
            cow_alloc.append((index, page_slot, old_page, new_page))

        # Map only the physical chunks touched by newly allocated pages before
        # any kernel copies or writes into them.
        self._retain_pages(state, new_pages)

        # A partial tail page shared by several rows is copied once for each
        # row that is about to write it, so other rows keep the old contents.
        for index, page_slot, old_page, new_page in cow_alloc:
            row = rows[index]
            state.k_pool[new_page].copy_(state.k_pool[old_page])
            state.v_pool[new_page].copy_(state.v_pool[old_page])
            state.pages_per_row[row][page_slot] = new_page
            state.table[row, page_slot : page_slot + 1] = tensorplay.tensor(
                [new_page], dtype=tensorplay.int32, device=self._device
            )
            self._release_pages(state, [old_page])

        for index, row in enumerate(rows):
            state.seq_lens[row] = starts[index] + seq

        if cow_alloc or new_pages:
            state.slot_table = None
        pages_preserved = (
            all_rows_append
            and not cow_alloc
            and not new_pages
            and self.batch_size >= 2
        )
        if pages_preserved:
            for plan_key in list(state.prefix_plans):
                plan = state.prefix_plans[plan_key]
                if plan is None:
                    continue
                if plan["suffix_table"] is None:
                    del state.prefix_plans[plan_key]
                    continue
                plan["suffix_len"] += seq
                used = plan["suffix_seqused"]
                if used is not None:
                    used.add_(seq)
        else:
            state.prefix_plans.clear()
        flat_k = state.k_pool.view(
            self.num_pages * self.block_size, self.num_kv_heads, self.head_dim
        )
        flat_v = state.v_pool.view(
            self.num_pages * self.block_size, self.num_kv_heads, self.head_dim
        )
        fast_contiguous = (
            all_rows_append
            and same_starts
            and seq <= self.block_size
            and starts[0] % self.block_size + seq <= self.block_size
        )
        if fast_contiguous:
            start = starts[0]
            logical_block = start // self.block_size
            offset = start % self.block_size
            pages_col = tuple(
                state.pages_per_row[row][logical_block]
                for row in range(self.batch_size)
            )
            meta = (logical_block, pages_col)
            cached = state.slot_table
            if cached is None or cached[0] != meta:
                block = self.block_size
                slot_rows = [
                    [
                        pages_col[row] * block + pos
                        for row in range(self.batch_size)
                    ]
                    for pos in range(block)
                ]
                slot_table = tensorplay.tensor(
                    slot_rows, dtype=tensorplay.int64, device=self._device
                )
                state.slot_table = (meta, slot_table)
            else:
                slot_table = cached[1]
            if seq == 1:
                slots = slot_table[offset]
                source_k = key.reshape(
                    self.batch_size, self.num_kv_heads, self.head_dim
                )
                source_v = value.reshape(
                    self.batch_size, self.num_kv_heads, self.head_dim
                )
            else:
                slots = (
                    slot_table[offset : offset + seq]
                    .permute(1, 0)
                    .contiguous()
                    .reshape(-1)
                )
                shape = (
                    self.batch_size * seq,
                    self.num_kv_heads,
                    self.head_dim,
                )
                source_k = key.permute(0, 2, 1, 3).contiguous().reshape(shape)
                source_v = value.permute(0, 2, 1, 3).contiguous().reshape(shape)
            flat_k.index_copy_(0, slots, source_k)
            flat_v.index_copy_(0, slots, source_v)
            state.seqused.fill_(state.seq_lens[0])
            return
        if seq == 1:
            # Ragged single-token append: rows sit at different positions and
            # pages, so build one slot vector and write every row in a single
            # index copy instead of launching per-row index construction.
            block = self.block_size
            slot_list = [
                state.pages_per_row[row][starts[index] // block] * block
                + starts[index] % block
                for index, row in enumerate(rows)
            ]
            slots = tensorplay.tensor(
                slot_list, dtype=tensorplay.int64, device=self._device
            )
            flat_k.index_copy_(
                0, slots, key.reshape(len(rows), self.num_kv_heads, self.head_dim)
            )
            flat_v.index_copy_(
                0,
                slots,
                value.reshape(len(rows), self.num_kv_heads, self.head_dim),
            )
            if len(rows) == self.batch_size and same_starts:
                state.seqused.fill_(state.seq_lens[0])
            else:
                state.seqused.copy_(
                    tensorplay.tensor(
                        state.seq_lens,
                        dtype=tensorplay.int32,
                        device=self._device,
                    )
                )
            return

        for index, row in enumerate(rows):
            start = starts[index]
            token_index = tensorplay.arange(
                start,
                start + seq,
                dtype=tensorplay.int64,
                device=self._device,
            )
            logical = token_index // self.block_size
            table_entries = state.table[row, logical].to(tensorplay.int64)
            slots = (
                table_entries * self.block_size + token_index % self.block_size
            )
            row_k = key[index].transpose(0, 1).contiguous()
            row_v = value[index].transpose(0, 1).contiguous()
            flat_k[slots] = row_k
            flat_v[slots] = row_v

        self._update_seqused(state)

    def _share_prefix_layer(
        self,
        state: _LayerState,
        target_row: int,
        source_row: int,
        length: int,
    ) -> None:
        pages_needed = (length + self.block_size - 1) // self.block_size
        pages = list(state.pages_per_row[source_row][:pages_needed])
        if len(pages) != pages_needed:
            raise RuntimeError(
                f"source row {source_row} does not have {pages_needed} pages"
            )
        state.pages_per_row[target_row] = pages
        state.seq_lens[target_row] = length
        state.table[target_row].fill_(-1)
        if pages:
            shared = tensorplay.tensor(
                pages, dtype=tensorplay.int32, device=self._device
            )
            state.table[target_row, :pages_needed] = shared
            self._retain_pages(state, pages)
        state.prefix_plans.clear()
        state.slot_table = None
        self._update_seqused(state)

    def share_prefix(
        self,
        target_row: int,
        source_row: int,
        length: int | None = None,
        layer_idx: int = 0,
    ) -> None:
        """Make an empty ``target_row`` share the first ``length`` tokens of
        ``source_row`` in one layer without copying their pages."""
        self._require_active("share_prefix")
        if target_row < 0 or target_row >= self.batch_size:
            raise IndexError(f"batch index {target_row} out of range")
        if source_row < 0 or source_row >= self.batch_size:
            raise IndexError(f"batch index {source_row} out of range")
        if target_row == source_row:
            raise ValueError("target_row and source_row must differ")
        state = self._require_layer(layer_idx)
        if state.seq_lens[target_row] != 0:
            raise RuntimeError(
                f"target row {target_row} must be empty before sharing a prefix"
            )
        source_len = state.seq_lens[source_row]
        if source_len <= 0:
            raise RuntimeError(f"source row {source_row} has no cached tokens")
        prefix_len = source_len if length is None else int(length)
        if prefix_len <= 0:
            raise ValueError("prefix length must be positive")
        if prefix_len > source_len:
            raise ValueError(
                f"prefix length {prefix_len} exceeds source row length {source_len}"
            )
        self._share_prefix_layer(state, target_row, source_row, prefix_len)

    def fork_row(
        self,
        target_row: int,
        source_row: int,
        length: int | None = None,
    ) -> None:
        """Share a source row's cached prefix with an empty target row across
        every populated layer.  The default length is the full source length."""
        self._require_active("fork_row")
        if target_row < 0 or target_row >= self.batch_size:
            raise IndexError(f"batch index {target_row} out of range")
        if source_row < 0 or source_row >= self.batch_size:
            raise IndexError(f"batch index {source_row} out of range")
        if target_row == source_row:
            raise ValueError("target_row and source_row must differ")
        if not self._layers:
            raise RuntimeError("VMMPagedCache has no populated layers to fork")
        for layer_idx, state in sorted(self._layers.items()):
            if state.seq_lens[target_row] != 0:
                raise RuntimeError(
                    f"target row {target_row} must be empty before sharing a prefix"
                )
            if state.seq_lens[source_row] <= 0:
                raise RuntimeError(
                    f"source row {source_row} has no cached tokens in layer {layer_idx}"
                )
        if length is None:
            lengths = {
                state.seq_lens[source_row] for state in self._layers.values()
            }
            if len(lengths) != 1:
                raise ValueError(
                    "populated layers have different source lengths; "
                    "pass an explicit prefix length"
                )
            prefix_len = lengths.pop()
        else:
            prefix_len = int(length)
        if prefix_len <= 0:
            raise ValueError("prefix length must be positive")
        for layer_idx, state in sorted(self._layers.items()):
            source_len = state.seq_lens[source_row]
            if prefix_len > source_len:
                raise ValueError(
                    f"prefix length {prefix_len} exceeds layer {layer_idx} "
                    f"source length {source_len}"
                )
        for _layer_idx, state in sorted(self._layers.items()):
            self._share_prefix_layer(state, target_row, source_row, prefix_len)

    def update(
        self, key: Tensor, value: Tensor, layer_idx: int = 0
    ) -> tuple[Tensor, Tensor]:
        """Append the step and return the gathered contiguous state (cache
        protocol compatibility; the paged route uses :meth:`append` directly)."""
        self.append(key, value, layer_idx)
        return self.gather(layer_idx)

    # -- reads -------------------------------------------------------------

    def gather(
        self,
        layer_idx: int = 0,
        batch_indices: Iterable[int] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Gather the live sequence for each row into contiguous layout
        ``[rows, heads, max_len, head_dim]`` (rows with shorter sequences are
        zero-padded past their ``seqused_k`` length)."""
        self._require_active("gather")
        state = self._require_layer(layer_idx)
        if batch_indices is None:
            rows = list(range(self.batch_size))
        else:
            rows = [int(index) for index in batch_indices]
        if not rows:
            empty = tensorplay.zeros(
                (0, self.num_kv_heads, 0, self.head_dim),
                dtype=self.dtype,
                device=self._device,
            )
            return empty, empty.clone()
        for row in rows:
            if row < 0 or row >= self.batch_size:
                raise IndexError(f"batch index {row} out of range")
        lengths = [state.seq_lens[row] for row in rows]
        max_len = max(lengths) if lengths else 0
        out_k = tensorplay.zeros(
            (len(rows), self.num_kv_heads, max_len, self.head_dim),
            dtype=self.dtype,
            device=self._device,
        )
        out_v = tensorplay.zeros_like(out_k)
        if max_len == 0:
            return out_k, out_v
        flat_k = state.k_pool.view(
            self.num_pages * self.block_size, self.num_kv_heads, self.head_dim
        )
        flat_v = state.v_pool.view(
            self.num_pages * self.block_size, self.num_kv_heads, self.head_dim
        )
        for out_row, row in enumerate(rows):
            length = state.seq_lens[row]
            if length == 0:
                continue
            positions = tensorplay.arange(
                length, dtype=tensorplay.int64, device=self._device
            )
            logical = positions // self.block_size
            table_entries = state.table[row, logical].to(tensorplay.int64)
            slots = table_entries * self.block_size + positions % self.block_size
            gathered_k = flat_k.index_select(0, slots)
            gathered_v = flat_v.index_select(0, slots)
            out_k[out_row, :, :length, :].copy_(gathered_k.transpose(0, 1))
            out_v[out_row, :, :length, :].copy_(gathered_v.transpose(0, 1))
        return out_k, out_v

    def gather_row(
        self, row: int, layer_idx: int = 0
    ) -> tuple[Tensor, Tensor]:
        """Gather one row as ``[heads, length, head_dim]`` tensors."""
        self._require_active("gather_row")
        state = self._require_layer(layer_idx)
        if row < 0 or row >= self.batch_size:
            raise IndexError(f"batch index {row} out of range")
        length = state.seq_lens[row]
        out_k = tensorplay.empty(
            (self.num_kv_heads, length, self.head_dim),
            dtype=self.dtype,
            device=self._device,
        )
        out_v = tensorplay.empty_like(out_k)
        if length == 0:
            return out_k, out_v
        flat_k = state.k_pool.view(
            self.num_pages * self.block_size, self.num_kv_heads, self.head_dim
        )
        flat_v = state.v_pool.view(
            self.num_pages * self.block_size, self.num_kv_heads, self.head_dim
        )
        positions = tensorplay.arange(
            length, dtype=tensorplay.int64, device=self._device
        )
        logical = positions // self.block_size
        table_entries = state.table[row, logical].to(tensorplay.int64)
        slots = table_entries * self.block_size + positions % self.block_size
        out_k.copy_(flat_k.index_select(0, slots).transpose(0, 1))
        out_v.copy_(flat_v.index_select(0, slots).transpose(0, 1))
        return out_k, out_v

    # -- shared-prefix decode attention ------------------------------------

    def _grouped_query_table(self, group: int) -> Tensor:
        table = self._grouped_cu.get(group)
        if table is None:
            table = (
                tensorplay.arange(
                    self.batch_size + 1,
                    dtype=tensorplay.int32,
                    device=self._device,
                )
                * group
            )
            self._grouped_cu[group] = table
        return table

    def _shared_prefix_plan(
        self, state: _LayerState, group: int, seq_q: int, is_causal: bool
    ) -> dict[str, Any] | None:
        """Build (or fetch) the split plan for a set of rows whose leading
        pages are identical.  The shared prefix is partitioned into balanced
        page chunks attended in one launch; each row's private suffix is
        attended by a second launch and the two results are combined through
        their log-sum-exp constants.  Rows may have different suffix lengths
        while sharing the same aligned prefix; ``seq_q`` query tokens per row
        are folded into per-token sequences so each row's bottom-right causal
        cutoff is encoded by its own sequence length."""
        key = (group, seq_q, is_causal)
        if key in state.prefix_plans:
            return state.prefix_plans[key]
        state.prefix_plans[key] = None
        if self.batch_size < 2:
            return None
        if self.block_size <= 0:
            return None
        if self.dtype not in (tensorplay.float16, tensorplay.bfloat16):
            return None
        if self.head_dim not in (32, 64, 96, 128, 192, 256):
            return None
        lengths = state.seq_lens[: self.batch_size]
        if not lengths or any(length <= 0 for length in lengths):
            return None
        rows_pages = state.pages_per_row[: self.batch_size]
        min_pages = min(len(pages) for pages in rows_pages)
        if min_pages <= 0:
            return None
        first_pages = rows_pages[0]
        common_pages = 0
        for page_idx in range(min_pages):
            page = first_pages[page_idx]
            if all(
                rows_pages[row][page_idx] == page
                for row in range(1, self.batch_size)
            ):
                common_pages += 1
            else:
                break
        # Short shared prefixes are already served well by the grouped path;
        # only split when there are enough shared tokens to fill the device
        # and repay the partial-result reduction.
        prefix_len = common_pages * self.block_size
        if prefix_len < 1024 or common_pages < 2:
            return None
        if any(length < prefix_len for length in lengths):
            return None
        row_suffix_lens = [length - prefix_len for length in lengths]
        if is_causal:
            for suffix in row_suffix_lens:
                if suffix == 0:
                    if seq_q > 1:
                        return None
                elif suffix < seq_q:
                    # The earliest query row would not see the whole prefix;
                    # keep the general causal path for that overlap.
                    return None
        trows = self.batch_size * seq_q * group
        base_chunks = max(
            1, (64 + self.num_kv_heads - 1) // self.num_kv_heads
        )
        # Larger speculative query blocks already provide plenty of folded
        # rows per launch, so fewer prefix chunks reduce the number of
        # partial-result segments to combine without starving the grid.
        row_cap = max(2, 512 // max(trows, 1))
        chunks = min(base_chunks, row_cap)
        chunks = min(chunks, common_pages, 16)
        if chunks < 2:
            return None

        base, rem = divmod(common_pages, chunks)
        chunk_rows: list[list[int]] = []
        chunk_used: list[int] = []
        start_page = 0
        for chunk_idx in range(chunks):
            size = base + (1 if chunk_idx < rem else 0)
            pages = first_pages[start_page : start_page + size]
            tokens = min(
                len(pages) * self.block_size,
                prefix_len - start_page * self.block_size,
            )
            if tokens <= 0:
                return None
            chunk_rows.append(pages)
            chunk_used.append(tokens)
            start_page += size
        max_chunk_pages = max(len(pages) for pages in chunk_rows)
        padded = [
            pages + [pages[0]] * (max_chunk_pages - len(pages))
            for pages in chunk_rows
        ]
        chunk_table = tensorplay.tensor(
            padded, dtype=tensorplay.int32, device=self._device
        )
        chunk_seqused = tensorplay.tensor(
            chunk_used, dtype=tensorplay.int32, device=self._device
        )
        chunk_cu = (
            tensorplay.arange(
                chunks + 1, dtype=tensorplay.int32, device=self._device
            )
            * trows
        )
        max_suffix_len = max(row_suffix_lens)
        max_suffix_pages = max(
            len(pages) - common_pages for pages in rows_pages
        )
        suffix_table = None
        suffix_seqused = None
        suffix_cu = None
        suffix_valid_out = None
        suffix_valid_lse = None
        if max_suffix_len > 0:
            pad_page = first_pages[0]
            suffix_rows: list[list[int]] = []
            suffix_used: list[int] = []
            for row in range(self.batch_size):
                page_row = rows_pages[row][common_pages:]
                if not page_row:
                    page_row = [pad_page]
                if len(page_row) < max_suffix_pages:
                    page_row = page_row + [page_row[0]] * (
                        max_suffix_pages - len(page_row)
                    )
                suffix_len_row = row_suffix_lens[row]
                for token in range(seq_q):
                    suffix_rows.append(page_row)
                    suffix_used.append(
                        max(0, suffix_len_row - seq_q + token + 1)
                        if is_causal
                        else suffix_len_row
                    )
            suffix_table = tensorplay.tensor(
                suffix_rows, dtype=tensorplay.int32, device=self._device
            )
            suffix_seqused = tensorplay.tensor(
                suffix_used, dtype=tensorplay.int32, device=self._device
            )
            suffix_cu = (
                tensorplay.arange(
                    self.batch_size * seq_q + 1,
                    dtype=tensorplay.int32,
                    device=self._device,
                )
                * group
            )
            if any(suffix == 0 for suffix in row_suffix_lens):
                valid_rows = [
                    1 if row_suffix_lens[row] > 0 else 0
                    for row in range(self.batch_size)
                    for _token in range(seq_q)
                    for _group in range(group)
                ]
                mask = tensorplay.tensor(
                    valid_rows, dtype=tensorplay.bool, device=self._device
                ).reshape(trows, 1)
                suffix_valid_lse = mask
                suffix_valid_out = mask.reshape(trows, 1, 1)
        plan = {
            "chunks": chunks,
            "trows": trows,
            "prefix_len": prefix_len,
            "suffix_len": max_suffix_len,
            "chunk_table": chunk_table,
            "chunk_seqused": chunk_seqused,
            "chunk_cu": chunk_cu,
            "max_chunk_tokens": max(chunk_used),
            "suffix_table": suffix_table,
            "suffix_seqused": suffix_seqused,
            "suffix_cu": suffix_cu,
            "suffix_valid_out": suffix_valid_out,
            "suffix_valid_lse": suffix_valid_lse,
            "seq_q": seq_q,
            "is_causal": is_causal,
        }
        state.prefix_plans[key] = plan
        return plan

    def _paged_flash_call(
        self,
        query: Tensor,
        state: _LayerState,
        cu_q: Tensor,
        max_q: int,
        max_k: int,
        seqused: Tensor,
        block_table: Tensor,
        *,
        scale: float | None,
        softcap: float | None,
    ) -> tuple[Tensor, Tensor]:
        out, lse, *_ = tensorplay.ops.tp._flash_attention_forward(
            query,
            state.k_pool,
            state.v_pool,
            cu_q,
            None,
            max_q,
            max_k,
            0.0,
            False,
            False,
            scale=scale,
            window_size_left=-1,
            window_size_right=-1,
            seqused_k=seqused,
            block_table=block_table,
            num_splits=None,
            softcap=softcap,
        )
        return out, lse

    def _shared_prefix_attention(
        self,
        state: _LayerState,
        query: Tensor,
        *,
        batch: int,
        heads: int,
        group: int,
        seq_q: int,
        is_causal: bool,
        scale: float | None,
        softcap: float | None,
        return_lse: bool,
    ) -> Tensor | tuple[Tensor, Tensor] | None:
        if tensorplay.cuda.is_current_stream_capturing():
            return None
        plan = self._shared_prefix_plan(state, group, seq_q, is_causal)
        if plan is None:
            return None
        chunks = int(plan["chunks"])
        trows = int(plan["trows"])
        kv_heads = self.num_kv_heads
        head_dim = self.head_dim
        # Fold the grouped query heads into rows and the query tokens into
        # separate packed rows; the flattened order is (batch, token, group).
        q_flat = (
            query.contiguous()
            .reshape(batch, kv_heads, group, seq_q, head_dim)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .reshape(trows, kv_heads, head_dim)
        )
        repeated_q = q_flat.repeat(chunks, 1, 1)
        prefix_out, prefix_lse = self._paged_flash_call(
            repeated_q,
            state,
            plan["chunk_cu"],
            trows,
            int(plan["max_chunk_tokens"]),
            plan["chunk_seqused"],
            plan["chunk_table"],
            scale=scale,
            softcap=softcap,
        )
        out_segments = prefix_out.reshape(chunks, trows, kv_heads, head_dim)
        lse_segments = prefix_lse.reshape(kv_heads, chunks, trows).permute(
            1, 2, 0
        )
        suffix_len = int(plan["suffix_len"])
        if suffix_len > 0:
            suffix_out, suffix_lse = self._paged_flash_call(
                q_flat,
                state,
                plan["suffix_cu"],
                group,
                suffix_len,
                plan["suffix_seqused"],
                plan["suffix_table"],
                scale=scale,
                softcap=softcap,
            )
            suffix_lse = suffix_lse.transpose(0, 1)
            if plan["suffix_valid_out"] is not None:
                # Rows whose query sees only the shared prefix still occupy a
                # suffix sequence slot; the kernel produces non-finite values
                # for zero-length sequences, so mask them out before LSE merge.
                suffix_out = tensorplay.where(
                    plan["suffix_valid_out"],
                    suffix_out,
                    tensorplay.zeros_like(suffix_out),
                )
                suffix_lse = tensorplay.where(
                    plan["suffix_valid_lse"],
                    suffix_lse,
                    tensorplay.full_like(suffix_lse, float("-inf")),
                )
            out_segments = tensorplay.cat(
                [out_segments, suffix_out.unsqueeze(0)], dim=0
            )
            lse_segments = tensorplay.cat(
                [lse_segments, suffix_lse.unsqueeze(0)], dim=0
            )
        weights = tensorplay.softmax(lse_segments, dim=0)
        combined = (out_segments * weights.unsqueeze(-1)).sum(dim=0)
        out = (
            combined.to(self.dtype)
            .reshape(batch, seq_q, group, kv_heads, head_dim)
            .permute(0, 3, 2, 1, 4)
            .reshape(batch, heads, seq_q, head_dim)
        )
        if not return_lse:
            return out
        lse = tensorplay.logsumexp(lse_segments, dim=0)
        lse = (
            lse.reshape(batch, seq_q, group, kv_heads)
            .permute(3, 2, 0, 1)
            .reshape(heads, batch * seq_q)
        )
        return out, lse

    def _normalize_fp8_scale(
        self,
        scale: float | Tensor | None,
        target_dtype: Any,
        name: str,
    ) -> float | Tensor | None:
        if scale is None:
            return None
        if not isinstance(scale, Tensor):
            return float(scale)
        s = scale.to(device=self._device, dtype=target_dtype)
        if s.dim() == 0:
            return s
        if s.dim() == 1:
            n = int(s.shape[0])
            if n == 1:
                return s.view(1, 1, 1, 1)
            if n == self.num_kv_heads:
                return s.view(1, 1, self.num_kv_heads, 1)
            raise ValueError(
                f"{name} 1-D scale must have length 1 or num_kv_heads "
                f"({self.num_kv_heads}), got {tuple(s.shape)}"
            )
        if s.dim() == 4:
            return s
        if s.numel() == 1:
            return s.reshape(1, 1, 1, 1)
        raise ValueError(
            f"unsupported {name} shape {tuple(s.shape)} for FP8 KV cache "
            f"(expected scalar, 0-D, (1,), ({self.num_kv_heads},), or broadcastable 4-D)"
        )

    def _dequantize_fp8_pools(
        self,
        state: _LayerState,
        target_dtype: Any,
        k_scale: float | Tensor | None,
        v_scale: float | Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Cast live allocated FP8 pages into ``target_dtype`` for flash attention."""
        ks = self._normalize_fp8_scale(k_scale, target_dtype, "k_scale")
        vs = self._normalize_fp8_scale(v_scale, target_dtype, "v_scale")
        k_cast = tensorplay.zeros(
            state.k_pool.shape, dtype=target_dtype, device=self._device
        )
        v_cast = tensorplay.zeros(
            state.v_pool.shape, dtype=target_dtype, device=self._device
        )
        ids = sorted(state.allocated)
        if ids:
            ids_dev = tensorplay.tensor(
                ids, dtype=tensorplay.int64, device=self._device
            )
            k_live = state.k_pool.index_select(0, ids_dev).to(target_dtype)
            v_live = state.v_pool.index_select(0, ids_dev).to(target_dtype)
            if ks is not None:
                k_live = k_live * ks
            if vs is not None:
                v_live = v_live * vs
            k_cast.index_copy_(0, ids_dev, k_live)
            v_cast.index_copy_(0, ids_dev, v_live)
        return k_cast, v_cast

    def attention(
        self,
        query: Tensor,
        layer_idx: int = 0,
        *,
        scale: float | None = None,
        window_size: tuple[int, int] = (-1, -1),
        softcap: float | None = None,
        num_splits: int | None = None,
        return_lse: bool = False,
        cu_seq_q: Tensor | None = None,
        max_q: int | None = None,
        max_k: int | None = None,
        k_scale: float | Tensor | None = None,
        v_scale: float | Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Run paged attention for ``query`` against this cache layer.

        The query may be batched head-major ``[B, Hq, Tq, D]`` or packed
        ``[total_q, Hq, D]`` with ``cu_seq_q``.  Causal and window bounds use
        the flash/varlen bottom-right convention: causal ``(-1, 0)`` lets a
        decode row see the whole cached prefix.  When capturing this call in
        a CUDA Graph that will replay after the cache grows, pass a fixed
        ``max_k`` covering the final sequence length.  For FP8 KV caches
        (``float8_e4m3fn`` / ``float8_e5m2``), ``query`` may be ``float16``,
        ``bfloat16``, ``float32``, or match the cache dtype, with optional
        dequantization scales ``k_scale`` and ``v_scale``.
        """
        self._require_active("attention")
        state = self._require_layer(layer_idx)
        if not query.is_cuda:
            raise ValueError("query must be a CUDA tensor")
        is_fp8_cache = self.dtype in _FP8_KV_DTYPES
        if is_fp8_cache:
            if query.dtype not in (
                tensorplay.float16,
                tensorplay.bfloat16,
                tensorplay.float32,
                self.dtype,
            ):
                raise TypeError(
                    f"FP8 VMMPagedCache expects float16, bfloat16, float32, or "
                    f"{self.dtype} query, got {query.dtype}"
                )
            compute_dtype = (
                tensorplay.float16
                if query.dtype in _FP8_KV_DTYPES
                else query.dtype
            )
            if query.dtype != compute_dtype:
                query = query.to(compute_dtype)
        else:
            if query.dtype != self.dtype:
                raise TypeError(
                    f"query dtype {query.dtype} does not match cache dtype {self.dtype}"
                )
            compute_dtype = self.dtype
        if query.device != self._device_obj:
            raise ValueError(
                f"query is on {query.device}, expected {self._device}"
            )
        if len(window_size) != 2:
            raise ValueError(
                f"window_size must have length 2, got {len(window_size)}"
            )
        window_left, window_right = int(window_size[0]), int(window_size[1])
        live_max = max(state.seq_lens) if state.seq_lens else 0
        if live_max <= 0:
            raise RuntimeError("VMMPagedCache layer has no cached tokens")
        grouped_decode = False
        folded_multi = False
        group = 1
        packed_q = None
        cu_q = None
        resolved_max_q = 0
        if query.dim() == 4:
            batch, heads, seq_q, dim = (int(query.shape[i]) for i in range(4))
            if batch != self.batch_size:
                raise ValueError(
                    f"query batch {batch} does not match cache batch_size "
                    f"{self.batch_size}"
                )
            if dim != self.head_dim:
                raise ValueError(
                    f"query head_dim {dim} does not match cache head_dim "
                    f"{self.head_dim}"
                )
            if seq_q <= 0:
                raise ValueError("query sequence length must be positive")
            if heads <= 0 or heads % self.num_kv_heads != 0:
                raise ValueError(
                    f"query heads {heads} must be a positive multiple of "
                    f"{self.num_kv_heads} KV heads"
                )
            # A grouped query folds the query heads of one KV-head group into
            # the query-row axis so each key/value tile is loaded once for the
            # whole group.  For a single decode token that is a row-only fold;
            # for several speculative tokens the fast shared-prefix path below
            # folds them into per-token sequences and preserves the bottom-right
            # causal cutoff with each sequence's own length.
            folded_window = (
                heads > self.num_kv_heads
                and window_left < 0
                and window_right in (-1, 0)
            )
            grouped_decode = folded_window and seq_q == 1
            folded_multi = folded_window and seq_q > 1
            if folded_window:
                group = heads // self.num_kv_heads
            resolved_max_q = group if grouped_decode else seq_q
        elif query.dim() == 3:
            total_q, heads, dim = (int(query.shape[i]) for i in range(3))
            if dim != self.head_dim:
                raise ValueError(
                    f"query head_dim {dim} does not match cache head_dim "
                    f"{self.head_dim}"
                )
            if heads <= 0 or heads % self.num_kv_heads != 0:
                raise ValueError(
                    f"query heads {heads} must be a positive multiple of "
                    f"{self.num_kv_heads} KV heads"
                )
            if cu_seq_q is None:
                raise ValueError("packed query requires cu_seq_q")
            if (
                not cu_seq_q.is_cuda
                or cu_seq_q.dtype != tensorplay.int32
                or cu_seq_q.dim() != 1
                or int(cu_seq_q.shape[0]) != self.batch_size + 1
            ):
                raise ValueError(
                    "cu_seq_q must be a CUDA int32 tensor of length batch_size + 1"
                )
            cu_vals = cu_seq_q.cpu().tolist()
            if cu_vals[0] != 0 or cu_vals[-1] != total_q:
                raise ValueError(
                    f"cu_seq_q endpoints must be [0, {total_q}], "
                    f"got [{cu_vals[0]}, {cu_vals[-1]}]"
                )
            lengths = [cu_vals[i + 1] - cu_vals[i] for i in range(self.batch_size)]
            if any(length < 0 for length in lengths):
                raise ValueError("cu_seq_q must be monotonically non-decreasing")
            packed_q = query.contiguous()
            cu_q = cu_seq_q
            resolved_max_q = (
                max(lengths) if max_q is None else int(max_q)
            )
            if resolved_max_q <= 0:
                raise ValueError("query must contain at least one token")
        else:
            raise ValueError(
                f"query must have rank 3 (packed) or 4 (batched), got {query.dim()}"
            )
        resolved_max_k = live_max if max_k is None else max(int(max_k), live_max)
        if not is_fp8_cache and (grouped_decode or folded_multi):
            shared = self._shared_prefix_attention(
                state,
                query,
                batch=batch,
                heads=heads,
                group=group,
                seq_q=seq_q,
                is_causal=tuple(window_size) == (-1, 0),
                scale=scale,
                softcap=softcap,
                return_lse=return_lse,
            )
            if shared is not None:
                return shared
        if query.dim() == 4:
            if grouped_decode:
                packed_q = (
                    query.contiguous()
                    .reshape(batch, self.num_kv_heads, group, dim)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(batch * group, self.num_kv_heads, dim)
                )
                cu_q = self._grouped_query_table(group)
            else:
                packed_q = (
                    query.transpose(1, 2)
                    .contiguous()
                    .reshape(batch * seq_q, heads, dim)
                )
                cu_q = (
                    tensorplay.arange(
                        batch + 1, dtype=tensorplay.int32, device=self._device
                    )
                    * seq_q
                )
        # The grouped decode query treats query heads as query rows, so its
        # causal diagonal is no longer aligned with token positions: run it
        # without a mask, which is identical to a one-token decode seeing the
        # full cached length.
        is_causal = tuple(window_size) == (-1, 0) and not grouped_decode
        call_window_left = window_left
        call_window_right = window_right
        if grouped_decode:
            call_window_left = -1
            call_window_right = -1
        if is_fp8_cache:
            k_pool_attn, v_pool_attn = self._dequantize_fp8_pools(
                state, compute_dtype, k_scale, v_scale
            )
        else:
            k_pool_attn, v_pool_attn = state.k_pool, state.v_pool
        out, lse, *_ = tensorplay.ops.tp._flash_attention_forward(
            packed_q,
            k_pool_attn,
            v_pool_attn,
            cu_q,
            None,
            resolved_max_q,
            resolved_max_k,
            0.0,
            is_causal,
            False,
            scale=scale,
            window_size_left=call_window_left,
            window_size_right=call_window_right,
            seqused_k=state.seqused,
            block_table=state.table,
            num_splits=num_splits,
            softcap=softcap,
        )
        if grouped_decode:
            out = (
                out.reshape(batch, group, self.num_kv_heads, dim)
                .transpose(1, 2)
                .reshape(batch, heads, 1, dim)
            )
            if return_lse:
                lse = (
                    lse.reshape(self.num_kv_heads, batch, group)
                    .transpose(1, 2)
                    .reshape(heads, batch)
                )
            return (out, lse) if return_lse else out
        if query.dim() == 4:
            out = out.reshape(batch, seq_q, heads, dim).transpose(1, 2)
        if return_lse:
            return out, lse
        return out

    def attention_row(
        self,
        row: int,
        query: Tensor,
        layer_idx: int = 0,
        *,
        scale: float | None = None,
        window_size: tuple[int, int] = (-1, 0),
        softcap: float | None = None,
        max_k: int | None = None,
        return_lse: bool = False,
        k_scale: float | Tensor | None = None,
        v_scale: float | Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Run paged attention for one row independently of the cache batch.

        ``query`` has shape ``[heads, seq_q, head_dim]`` and attends to the
        row's cached pages with bottom-right alignment: causal
        ``(-1, 0)`` lets each query token see every cached token up to its
        own logical position, which is the prefill form after attaching a
        shared prefix.
        """
        self._require_active("attention_row")
        state = self._require_layer(layer_idx)
        if row < 0 or row >= self.batch_size:
            raise IndexError(f"batch index {row} out of range")
        if not query.is_cuda:
            raise ValueError("query must be a CUDA tensor")
        is_fp8_cache = self.dtype in _FP8_KV_DTYPES
        if is_fp8_cache:
            if query.dtype not in (
                tensorplay.float16,
                tensorplay.bfloat16,
                tensorplay.float32,
                self.dtype,
            ):
                raise TypeError(
                    f"FP8 VMMPagedCache expects float16, bfloat16, float32, or "
                    f"{self.dtype} query, got {query.dtype}"
                )
            compute_dtype = (
                tensorplay.float16
                if query.dtype in _FP8_KV_DTYPES
                else query.dtype
            )
            if query.dtype != compute_dtype:
                query = query.to(compute_dtype)
        else:
            if query.dtype != self.dtype:
                raise TypeError(
                    f"query dtype {query.dtype} does not match cache dtype {self.dtype}"
                )
            compute_dtype = self.dtype
        if query.device != self._device_obj:
            raise ValueError(
                f"query is on {query.device}, expected {self._device}"
            )
        if query.dim() != 3:
            raise ValueError(
                f"query must have shape [heads, seq, head_dim], got rank {query.dim()}"
            )
        heads, seq_q, dim = (int(query.shape[i]) for i in range(3))
        if heads <= 0 or heads % self.num_kv_heads != 0:
            raise ValueError(
                f"query heads {heads} must be a positive multiple of "
                f"{self.num_kv_heads} KV heads"
            )
        if dim != self.head_dim:
            raise ValueError(
                f"query head_dim {dim} does not match cache head_dim {self.head_dim}"
            )
        if seq_q <= 0:
            raise ValueError("query sequence length must be positive")
        if len(window_size) != 2:
            raise ValueError(
                f"window_size must have length 2, got {window_size}"
            )
        length = state.seq_lens[row]
        if length <= 0:
            raise RuntimeError(f"row {row} has no cached tokens")
        window_left, window_right = int(window_size[0]), int(window_size[1])
        resolved_max_k = length if max_k is None else max(int(max_k), length)
        packed_q = query.transpose(0, 1).contiguous()
        cu_q = tensorplay.tensor(
            [0, seq_q], dtype=tensorplay.int32, device=self._device
        )
        seqused = tensorplay.tensor(
            [length], dtype=tensorplay.int32, device=self._device
        )
        table_rows = state.table[row : row + 1].contiguous()
        is_causal = tuple(window_size) == (-1, 0)
        if is_fp8_cache:
            k_pool_attn, v_pool_attn = self._dequantize_fp8_pools(
                state, compute_dtype, k_scale, v_scale
            )
        else:
            k_pool_attn, v_pool_attn = state.k_pool, state.v_pool
        out, lse, *_ = tensorplay.ops.tp._flash_attention_forward(
            packed_q,
            k_pool_attn,
            v_pool_attn,
            cu_q,
            None,
            seq_q,
            resolved_max_k,
            0.0,
            is_causal,
            False,
            scale=scale,
            window_size_left=window_left,
            window_size_right=window_right,
            seqused_k=seqused,
            block_table=table_rows,
            num_splits=None,
            softcap=softcap,
        )
        out = out.transpose(0, 1)
        if return_lse:
            return out, lse
        return out

    # -- lifecycle ---------------------------------------------------------

    def get_seq_length(self, layer_idx: int = 0) -> int:
        state = self._layers.get(layer_idx)
        if state is None:
            return 0
        return max(state.seq_lens) if state.seq_lens else 0

    def __len__(self) -> int:
        return len(self._layers)

    def drop_rows(self, batch_indices: int | Iterable[int]) -> None:
        """Release all pages owned by the named batch rows."""
        self._require_active("drop_rows")
        if isinstance(batch_indices, bool):
            raise TypeError("batch_indices must be an int or iterable of ints, not bool")
        if isinstance(batch_indices, int):
            rows = [batch_indices]
        else:
            rows = []
            for index in batch_indices:
                if isinstance(index, bool):
                    raise TypeError("batch index must be an int, not bool")
                rows.append(int(index))
        for row in rows:
            if row < 0 or row >= self.batch_size:
                raise IndexError(f"batch index {row} out of range")
        if not rows:
            return
        for state in self._layers.values():
            released: list[int] = []
            for row in rows:
                pages = state.pages_per_row[row]
                if pages:
                    released.extend(pages)
                    state.pages_per_row[row] = []
                    state.table[row].fill_(-1)
                state.seq_lens[row] = 0
            if released:
                self._release_pages(state, released)
            state.prefix_plans.clear()
            state.slot_table = None
            state.seqused.copy_(
                tensorplay.tensor(
                    state.seq_lens, dtype=tensorplay.int32, device=self._device
                )
            )

    def suspend(self) -> None:
        """Snapshot live pages to host memory and release every physical chunk.

        Virtual addresses (and any captured CUDA graph that reads them) stay
        unchanged; call :meth:`resume` before touching the cache again.
        """
        if self._suspended:
            return
        for state in self._layers.values():
            ids = sorted(state.allocated)
            if ids:
                ids_dev = tensorplay.tensor(
                    ids, dtype=tensorplay.int64, device=self._device
                )
                k_host = state.k_pool.index_select(0, ids_dev).cpu()
                v_host = state.v_pool.index_select(0, ids_dev).cpu()
                state.host_snapshot = (ids, k_host, v_host)
            else:
                state.host_snapshot = None
            if state.region.info.mapped_chunks > 0:
                state.region.unmap()
        self._suspended = True

    def resume(self) -> None:
        """Re-map chunks for live pages and restore snapshots taken by
        :meth:`suspend`."""
        if not self._suspended:
            return
        for state in self._layers.values():
            active_chunks = [
                chunk
                for chunk, refs in state.chunk_refs.items()
                if refs > 0
            ]
            if active_chunks:
                self._map_chunks(state, active_chunks)
            snapshot = state.host_snapshot
            if snapshot is not None:
                ids, k_host, v_host = snapshot
                ids_dev = tensorplay.tensor(
                    ids, dtype=tensorplay.int64, device=self._device
                )
                state.k_pool.index_copy_(0, ids_dev, k_host.to(self._device))
                state.v_pool.index_copy_(0, ids_dev, v_host.to(self._device))
            state.host_snapshot = None
        self._suspended = False

    def register_reset_callback(self, callback: Any) -> None:
        """Register a listener invoked whenever :meth:`reset` clears the cache."""
        callbacks = getattr(self, "_reset_callbacks", None)
        if callbacks is None:
            callbacks = []
            self._reset_callbacks = callbacks
        if callback not in callbacks:
            callbacks.append(callback)

    def reset(self) -> None:
        """Release all pages and clear all layers' tables; the cache can be
        reused from empty afterwards."""
        for region in self._regions.values():
            if region.info.mapped_chunks > 0:
                region.unmap()
        self._layers.clear()
        self._suspended = False
        for callback in getattr(self, "_reset_callbacks", ()):
            callback()

    def __del__(self) -> None:
        # Regions are owned by the arena; the arena releases mapped chunks when
        # it is collected.  Release them eagerly here so dropping the cache
        # returns physical memory even while the arena wrapper is still alive.
        if hasattr(self, "_regions"):
            for region in self._regions.values():
                try:
                    if region.info.mapped_chunks > 0:
                        region.unmap()
                except Exception:
                    pass
