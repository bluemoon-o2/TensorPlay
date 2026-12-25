"""Low-level page-aligned binary container for ``.play`` model executables.

Binary layout (little-endian):

    Offset 0 (64 bytes):
        Fixed header containing magic, flags, manifest offset/size/CRC32,
        page alignment, and total file size.
    Offset page_alignment .. manifest_offset:
        Content-addressed payload arena.  Every blob is addressed by its
        SHA-256 digest and stored once, padded to its requested alignment
        (4096 bytes for tensors/weights/shared objects, 64 bytes for JSON).
    Offset manifest_offset (page-aligned):
        Canonical UTF-8 JSON manifest indexing all blobs, external weight
        shards, model signatures, portable IR blobs, and native fat-binary
        targets.

Reading a ``.play`` file touches only the 64-byte header and manifest JSON
for inspection; tensor/weight payloads are served via direct OS ``mmap``
slices with zero decompression.
"""

from __future__ import annotations

import hashlib
import io
import json
import mmap
import os
import struct
import zlib
from dataclasses import dataclass
from typing import Any

from .constants import (
    DEFAULT_PAGE_ALIGNMENT,
    FLAG_SHA256_INDEXED,
    FLAG_ZERO_PICKLE,
    PLAY_FORMAT_NAME,
    PLAY_FORMAT_VERSION,
    PLAY_HEADER_SIZE,
    PLAY_HEADER_STRUCT,
    PLAY_MAGIC,
)


class PlayFormatError(RuntimeError):
    """Raised when a ``.play`` binary container is malformed or unsupported."""


@dataclass(frozen=True)
class PlayHeader:
    magic: bytes
    header_size: int
    flags: int
    manifest_offset: int
    manifest_size: int
    manifest_crc32: int
    page_alignment: int
    total_file_size: int


def _open_binary(source: Any, mode: str) -> tuple[Any, bool]:
    if isinstance(source, (str, os.PathLike)):
        return open(source, mode), True
    return source, False


def _align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def is_play_file(source: Any) -> bool:
    """Return True if ``source`` (path, bytes, or binary stream) starts with ``PLAY_MAGIC``."""

    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source[: len(PLAY_MAGIC)]) == PLAY_MAGIC
    if isinstance(source, (str, os.PathLike)):
        try:
            with open(source, "rb") as fp:
                return fp.read(len(PLAY_MAGIC)) == PLAY_MAGIC
        except OSError:
            return False
    if hasattr(source, "read") and hasattr(source, "tell") and hasattr(source, "seek"):
        try:
            pos = source.tell()
            head = source.read(len(PLAY_MAGIC))
            source.seek(pos)
            return head == PLAY_MAGIC
        except OSError:
            return False
    return False


class PlayWriter:
    """Streaming writer for a page-aligned, content-addressed ``.play`` container."""

    def __init__(
        self,
        dest: Any,
        *,
        page_alignment: int = DEFAULT_PAGE_ALIGNMENT,
    ) -> None:
        if page_alignment <= 0 or (page_alignment & (page_alignment - 1)) != 0:
            raise ValueError(
                f"page_alignment must be a positive power of two, got {page_alignment}"
            )
        self._page_alignment = int(page_alignment)
        self._fp, self._owned = _open_binary(dest, "w+b")
        self._blobs: dict[str, dict[str, Any]] = {}
        self._dedup_saved_bytes = 0
        self._finalized = False
        # Reserve the 64-byte header at offset 0.
        self._fp.seek(0)
        self._fp.write(b"\x00" * PLAY_HEADER_SIZE)

    def __enter__(self) -> "PlayWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def dedup_saved_bytes(self) -> int:
        return self._dedup_saved_bytes

    def _pad_to(self, alignment: int) -> int:
        pos = self._fp.tell()
        aligned = _align_up(pos, alignment)
        if aligned > pos:
            self._fp.write(b"\x00" * (aligned - pos))
        return aligned

    def add_blob(
        self,
        data: bytes | bytearray | memoryview,
        *,
        media_type: str = "application/octet-stream",
        alignment: int | None = None,
    ) -> str:
        """Append ``data`` into the aligned payload arena and return its SHA-256 digest.

        Identical blobs are automatically deduplicated by SHA-256 while
        guaranteeing at least the requested byte alignment.
        """

        if self._finalized:
            raise PlayFormatError("cannot add blobs after PlayWriter.finalize()")
        req_align = (
            self._page_alignment if alignment is None else int(alignment)
        )
        if req_align <= 0 or (req_align & (req_align - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {req_align}")

        raw = memoryview(data)
        digest = hashlib.sha256(raw).hexdigest()
        existing = self._blobs.get(digest)
        if existing is not None and (existing["offset"] % req_align) == 0:
            self._dedup_saved_bytes += len(raw)
            return digest

        offset = self._pad_to(req_align)
        self._fp.write(raw)
        self._blobs[digest] = {
            "offset": offset,
            "size": len(raw),
            "alignment": req_align,
            "media_type": media_type,
        }
        return digest

    def add_file(
        self,
        file_path: str | os.PathLike[str],
        *,
        media_type: str = "application/octet-stream",
        alignment: int | None = None,
    ) -> str:
        with open(file_path, "rb") as fp:
            return self.add_blob(fp.read(), media_type=media_type, alignment=alignment)

    def finalize(self, manifest: dict[str, Any], *, flags: int = 0) -> PlayHeader:
        """Write the canonical JSON manifest and patch the 64-byte header."""

        if self._finalized:
            raise PlayFormatError("PlayWriter.finalize() called twice")

        full_manifest = dict(manifest)
        full_manifest["format"] = PLAY_FORMAT_NAME
        full_manifest["version"] = PLAY_FORMAT_VERSION
        full_manifest["blobs"] = dict(self._blobs)
        full_manifest.setdefault("stats", {})
        full_manifest["stats"]["blob_count"] = len(self._blobs)
        full_manifest["stats"]["dedup_saved_bytes"] = self._dedup_saved_bytes

        manifest_bytes = json.dumps(
            full_manifest,
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        manifest_crc32 = zlib.crc32(manifest_bytes) & 0xFFFFFFFF

        manifest_offset = self._pad_to(self._page_alignment)
        self._fp.write(manifest_bytes)
        total_file_size = self._fp.tell()

        final_flags = int(flags) | FLAG_SHA256_INDEXED | FLAG_ZERO_PICKLE
        header_bytes = struct.pack(
            PLAY_HEADER_STRUCT,
            PLAY_MAGIC,
            PLAY_HEADER_SIZE,
            final_flags,
            manifest_offset,
            len(manifest_bytes),
            manifest_crc32,
            self._page_alignment,
            total_file_size,
            b"\x00" * 16,
        )
        self._fp.seek(0)
        self._fp.write(header_bytes)
        self._fp.flush()
        self._finalized = True
        return PlayHeader(
            magic=PLAY_MAGIC,
            header_size=PLAY_HEADER_SIZE,
            flags=final_flags,
            manifest_offset=manifest_offset,
            manifest_size=len(manifest_bytes),
            manifest_crc32=manifest_crc32,
            page_alignment=self._page_alignment,
            total_file_size=total_file_size,
        )

    def close(self) -> None:
        if self._fp is None:
            return
        try:
            if hasattr(self._fp, "flush") and not self._fp.closed:
                self._fp.flush()
        finally:
            if self._owned:
                self._fp.close()
            self._fp = None


class PlayReader:
    """Zero-copy ``mmap``-capable reader for ``.play`` containers."""

    def __init__(self, source: Any) -> None:
        self._path: str | None = None
        if isinstance(source, (bytes, bytearray, memoryview)):
            self._fp: Any = io.BytesIO(bytes(source))
            self._owned = True
            self._raw_bytes: bytes | None = bytes(source)
        elif isinstance(source, (str, os.PathLike)):
            self._path = os.fspath(source)
            self._fp = open(self._path, "rb")
            self._owned = True
            self._raw_bytes = None
        else:
            self._fp = source
            self._owned = False
            self._raw_bytes = None

        self._mmap: mmap.mmap | None = None
        self.header = self._read_header()
        self.manifest = self._read_manifest()
        self._blobs: dict[str, dict[str, Any]] = dict(self.manifest.get("blobs", {}))

    def __enter__(self) -> "PlayReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def path(self) -> str | None:
        return self._path

    def _file_size(self) -> int:
        if self._raw_bytes is not None:
            return len(self._raw_bytes)
        pos = self._fp.tell()
        self._fp.seek(0, os.SEEK_END)
        size = self._fp.tell()
        self._fp.seek(pos)
        return size

    def _read_header(self) -> PlayHeader:
        self._fp.seek(0)
        raw = self._fp.read(PLAY_HEADER_SIZE)
        if len(raw) < PLAY_HEADER_SIZE:
            raise PlayFormatError("truncated .play header")
        (
            magic,
            header_size,
            flags,
            manifest_offset,
            manifest_size,
            manifest_crc32,
            page_alignment,
            total_file_size,
            _reserved,
        ) = struct.unpack(PLAY_HEADER_STRUCT, raw)
        if magic != PLAY_MAGIC:
            raise PlayFormatError(f"invalid .play magic header: {magic!r}")
        if header_size != PLAY_HEADER_SIZE:
            raise PlayFormatError(f"unsupported .play header_size: {header_size}")
        actual_size = self._file_size()
        if total_file_size != actual_size:
            raise PlayFormatError(
                f".play file size mismatch: header declares {total_file_size} bytes, "
                f"actual file is {actual_size} bytes"
            )
        if manifest_offset + manifest_size > actual_size:
            raise PlayFormatError(".play manifest extends past end of file")
        return PlayHeader(
            magic=magic,
            header_size=header_size,
            flags=flags,
            manifest_offset=manifest_offset,
            manifest_size=manifest_size,
            manifest_crc32=manifest_crc32,
            page_alignment=page_alignment,
            total_file_size=total_file_size,
        )

    def _read_manifest(self) -> dict[str, Any]:
        self._fp.seek(self.header.manifest_offset)
        raw = self._fp.read(self.header.manifest_size)
        if len(raw) != self.header.manifest_size:
            raise PlayFormatError("truncated .play manifest payload")
        actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
        if actual_crc != self.header.manifest_crc32:
            raise PlayFormatError(
                f".play manifest CRC32 mismatch: expected {self.header.manifest_crc32:#x}, "
                f"got {actual_crc:#x}"
            )
        payload = json.loads(raw.decode("utf-8"))
        if payload.get("format") != PLAY_FORMAT_NAME:
            raise PlayFormatError(
                f"unexpected manifest format {payload.get('format')!r}, "
                f"expected {PLAY_FORMAT_NAME!r}"
            )
        if int(payload.get("version", -1)) != PLAY_FORMAT_VERSION:
            raise PlayFormatError(
                f"unsupported .play manifest version {payload.get('version')!r}"
            )
        return payload

    def _ensure_mmap(self) -> mmap.mmap | memoryview:
        if self._raw_bytes is not None:
            return memoryview(self._raw_bytes)
        if self._mmap is None:
            try:
                fd = self._fp.fileno()
                self._mmap = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
            except (OSError, AttributeError, io.UnsupportedOperation):
                self._fp.seek(0)
                self._raw_bytes = self._fp.read()
                return memoryview(self._raw_bytes)
        return self._mmap

    def blob_info(self, digest: str) -> dict[str, Any]:
        info = self._blobs.get(digest)
        if info is None:
            raise PlayFormatError(f"blob digest {digest!r} not found in .play manifest")
        return info

    def blob_view(self, digest: str, *, verify: bool = False) -> memoryview:
        """Return a zero-copy ``memoryview`` of the blob directly from ``mmap``."""

        info = self.blob_info(digest)
        offset = int(info["offset"])
        size = int(info["size"])
        backing = self._ensure_mmap()
        view = memoryview(backing)[offset : offset + size]
        if verify:
            actual = hashlib.sha256(view).hexdigest()
            if actual != digest:
                raise PlayFormatError(
                    f"SHA-256 mismatch for blob {digest[:12]}...: got {actual[:12]}..."
                )
        return view

    def blob_bytes(self, digest: str, *, verify: bool = False) -> bytes:
        return bytes(self.blob_view(digest, verify=verify))

    def open_mmap_buffer(self) -> tuple[Any, bool]:
        """Return ``(buffer, is_os_mmap)`` suitable for direct ``ctypes`` address taking."""

        backing = self._ensure_mmap()
        if isinstance(backing, mmap.mmap):
            return backing, True
        return bytearray(self._raw_bytes or b""), False

    def verify_all_blobs(self) -> int:
        """Verify SHA-256 integrity of every blob in the container; returns blob count."""

        for digest in self._blobs:
            self.blob_view(digest, verify=True)
        return len(self._blobs)

    def close(self) -> None:
        if self._mmap is not None:
            try:
                self._mmap.close()
            except BufferError:
                pass
            self._mmap = None
        if self._owned and self._fp is not None:
            self._fp.close()
        self._fp = None


__all__ = [
    "PlayFormatError",
    "PlayHeader",
    "PlayReader",
    "PlayWriter",
    "is_play_file",
]
