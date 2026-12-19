# mypy: allow-untyped-defs
"""Virtual-memory-backed named regions on CUDA.

``VMMArena`` reserves one contiguous virtual address range on a device and
carves named regions with fixed base addresses out of it.  Physical chunks are
allocated only when a region is mapped; ``unmap`` returns them to the driver
while tensors and captured graphs keep pointing at the same virtual address.
"""

from __future__ import annotations

from typing import Any, Iterable

import tensorplay

from . import _get_device_index
from . import _lcuda

__all__ = ["VMMArena", "VMMRegion", "VMMRegionInfo"]


def _cuda_available() -> bool:
    try:
        return bool(_lcuda.is_available())
    except Exception:
        return False


class VMMRegionInfo:
    """Immutable snapshot of one region's layout and mapping state."""

    __slots__ = (
        "name",
        "device",
        "base",
        "size",
        "chunk_size",
        "mapped_bytes",
        "total_chunks",
        "mapped_chunks",
    )

    def __init__(self, native: Any) -> None:
        self.name = str(native.name)
        self.device = int(native.device)
        self.base = int(native.base)
        self.size = int(native.size)
        self.chunk_size = int(native.chunk_size)
        self.mapped_bytes = int(native.mapped_bytes)
        self.total_chunks = int(native.total_chunks)
        self.mapped_chunks = int(native.mapped_chunks)

    @property
    def unmapped_bytes(self) -> int:
        return self.size - self.mapped_bytes

    @property
    def fully_mapped(self) -> bool:
        return self.mapped_chunks == self.total_chunks

    def as_dict(self) -> dict[str, int | str]:
        return {
            "name": self.name,
            "device": self.device,
            "base": self.base,
            "size": self.size,
            "chunk_size": self.chunk_size,
            "mapped_bytes": self.mapped_bytes,
            "total_chunks": self.total_chunks,
            "mapped_chunks": self.mapped_chunks,
        }

    def __repr__(self) -> str:
        return (
            "VMMRegionInfo("
            f"name={self.name!r}, device={self.device}, base=0x{self.base:x}, "
            f"size={self.size}, chunk_size={self.chunk_size}, "
            f"mapped_bytes={self.mapped_bytes}"
            ")"
        )


class VMMRegion:
    """Handle for one named region inside a :class:`VMMArena`."""

    __slots__ = ("_arena", "_name")

    def __init__(self, arena: "VMMArena", name: str) -> None:
        self._arena = arena
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def arena(self) -> "VMMArena":
        return self._arena

    @property
    def info(self) -> VMMRegionInfo:
        return VMMRegionInfo(self._arena._native.region(self._name))

    @property
    def device(self) -> int:
        return self.info.device

    @property
    def base(self) -> int:
        return self.info.base

    @property
    def size(self) -> int:
        return self.info.size

    @property
    def chunk_size(self) -> int:
        return self.info.chunk_size

    @property
    def mapped_bytes(self) -> int:
        return self.info.mapped_bytes

    def map(self, offset: int = 0, size: int | None = None) -> VMMRegionInfo:
        bytes_ = 0 if size is None else int(size)
        return VMMRegionInfo(
            self._arena._native.map_region(self._name, int(offset), bytes_)
        )

    def unmap(self, offset: int = 0, size: int | None = None) -> VMMRegionInfo:
        bytes_ = 0 if size is None else int(size)
        return VMMRegionInfo(
            self._arena._native.unmap_region(self._name, int(offset), bytes_)
        )

    def is_mapped(self, offset: int = 0, size: int | None = None) -> bool:
        bytes_ = 0 if size is None else int(size)
        return bool(self._arena._native.is_mapped(self._name, int(offset), bytes_))

    def storage(
        self,
        offset: int = 0,
        nbytes: int | None = None,
        *,
        require_mapped: bool = True,
    ):
        """Return an ``UntypedStorage`` view over bytes of this region.

        By default every covering chunk must be mapped.  With
        ``require_mapped=False`` the view spans the reserved virtual range, so
        callers can map pages on demand and only touch resident addresses.
        """

        offset = int(offset)
        nbytes = self.size - offset if nbytes is None else int(nbytes)
        if require_mapped and nbytes > 0 and not self.is_mapped(offset, nbytes):
            raise RuntimeError(
                f"VMM storage view requires mapped chunks (region '{self._name}')"
            )
        return self._arena._native.storage(self._name, offset, nbytes)

    def tensor(
        self,
        shape: Iterable[int],
        dtype: Any,
        *,
        offset: int = 0,
        strides: Iterable[int] | None = None,
        require_mapped: bool = True,
    ):
        """Create a tensor view over region bytes (zero copy).

        The default requires the viewed range to be backed by physical
        chunks.  ``require_mapped=False`` is for paged pools whose live pages
        are mapped separately while the view keeps one stable address.
        """

        shape = tuple(int(dim) for dim in shape)
        if not isinstance(dtype, tensorplay.dtype):
            dtype = getattr(tensorplay, str(dtype))
        itemsize = int(tensorplay.empty((), dtype=dtype).element_size())
        if offset % itemsize:
            raise ValueError(
                f"region byte offset {offset} is not aligned to {itemsize}-byte {dtype}"
            )
        if strides is None:
            contiguous = []
            running = 1
            for dim in reversed(shape):
                contiguous.append(running)
                running *= dim
            strides = tuple(reversed(contiguous))
        else:
            strides = tuple(int(stride) for stride in strides)
            if len(strides) != len(shape):
                raise ValueError("strides must match the tensor rank")
        numel = 1
        for dim in shape:
            numel *= dim
        span = (
            0
            if numel == 0
            else (
                sum((dim - 1) * stride for dim, stride in zip(shape, strides)) + 1
            )
        )
        if span == 0:
            raise ValueError("VMM region tensors must contain at least one element")
        storage = self.storage(
            offset, span * itemsize, require_mapped=require_mapped
        )
        base = tensorplay.empty(0, dtype=dtype, device=f"cuda:{self.device}")
        return base.set_(storage, 0, list(shape), list(strides))

    def copy_from_host(self, offset: int, data: bytes | bytearray | memoryview) -> None:
        raw = bytes(data)
        self._arena._native.copy_from_host(self._name, int(offset), raw)

    def copy_to_host(self, offset: int, nbytes: int) -> bytes:
        return bytes(
            self._arena._native.copy_to_host(self._name, int(offset), int(nbytes))
        )

    def __repr__(self) -> str:
        info = self.info
        return (
            f"VMMRegion(name={self._name!r}, device={info.device}, "
            f"base=0x{info.base:x}, size={info.size}, "
            f"mapped_bytes={info.mapped_bytes})"
        )


class VMMArena:
    """CUDA virtual-memory arena with named, fixed-address regions."""

    __slots__ = ("_native",)

    def __init__(self, device: Any = None, reserve_bytes: int = 0) -> None:
        if not _cuda_available():
            raise RuntimeError("VMMArena requires CUDA")
        index = _get_device_index(device, optional=True)
        self._native = _lcuda._VMMArena(int(index), int(reserve_bytes))

    @property
    def device(self) -> int:
        return int(self._native.device)

    @property
    def base(self) -> int:
        return int(self._native.base)

    @property
    def reserved_bytes(self) -> int:
        return int(self._native.reserved_bytes)

    @property
    def used_bytes(self) -> int:
        return int(self._native.used_bytes)

    @property
    def free_bytes(self) -> int:
        return self.reserved_bytes - self.used_bytes

    @property
    def chunk_size(self) -> int:
        return int(self._native.chunk_size)

    def add_region(
        self,
        name: str,
        bytes: int,
        *,
        alignment: int = 0,
    ) -> VMMRegion:
        self._native.add_region(str(name), int(bytes), int(alignment))
        return VMMRegion(self, str(name))

    def region(self, name: str) -> VMMRegion:
        key = str(name)
        self._native.region(key)
        return VMMRegion(self, key)

    def regions(self) -> list[VMMRegionInfo]:
        return [VMMRegionInfo(item) for item in self._native.regions()]

    def map_region(
        self, name: str, offset: int = 0, size: int | None = None
    ) -> VMMRegionInfo:
        return self.region(name).map(offset, size)

    def unmap_region(
        self, name: str, offset: int = 0, size: int | None = None
    ) -> VMMRegionInfo:
        return self.region(name).unmap(offset, size)

    def is_mapped(
        self, name: str, offset: int = 0, size: int | None = None
    ) -> bool:
        return self.region(name).is_mapped(offset, size)

    def unmap_all(self) -> None:
        self._native.unmap_all()

    def stats(self) -> list[dict[str, int | str]]:
        return [info.as_dict() for info in self.regions()]

    def __enter__(self) -> "VMMArena":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.unmap_all()

    def __repr__(self) -> str:
        return (
            f"VMMArena(device={self.device}, base=0x{self.base:x}, "
            f"reserved_bytes={self.reserved_bytes}, used_bytes={self.used_bytes}, "
            f"chunk_size={self.chunk_size})"
        )
