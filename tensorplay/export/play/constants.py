"""Binary constants for the TensorPlay Executable Model Format (``.play``)."""

from __future__ import annotations

from enum import IntEnum

#: 8-byte binary signature: 6-byte ASCII brand + 2-byte big-endian format tag (v0.1 -> v1).
PLAY_MAGIC = b"TPPLAY\x00\x01"
PLAY_EXTENSION = ".play"

#: Canonical format identifier and schema version inside the JSON manifest.
PLAY_FORMAT_NAME = "tensorplay-play"
PLAY_FORMAT_VERSION = 1

#: Fixed 64-byte little-endian file header layout:
#:   magic[8]         : 8s
#:   header_size      : I  (64)
#:   flags            : I  (bitmask of FLAG_*)
#:   manifest_offset  : Q  (page-aligned byte offset of UTF-8 manifest JSON)
#:   manifest_size    : Q  (exact byte length of UTF-8 manifest JSON)
#:   manifest_crc32   : I  (IEEE CRC32 of manifest bytes)
#:   page_alignment   : I  (payload page alignment, default 4096)
#:   total_file_size  : Q  (expected total file size for truncation detection)
#:   reserved[16]     : 16s (zero-filled for forward-compatible extensions)
PLAY_HEADER_STRUCT = "<8sIIQQIIQ16s"
PLAY_HEADER_SIZE = 64

#: Default byte alignments inside the payload arena.
DEFAULT_PAGE_ALIGNMENT = 4096
DEFAULT_BLOB_ALIGNMENT = 64

#: Header flag bits.
FLAG_SHA256_INDEXED = 1 << 0
FLAG_HAS_EXTERNAL_SHARDS = 1 << 1
FLAG_ZERO_PICKLE = 1 << 2
FLAG_FAT_BINARY = 1 << 3

#: Default model slot name when packaging a single model.
DEFAULT_MODEL_NAME = "model"


class WeightType(IntEnum):
    """Role a packaged weight plays in the exported program."""

    PARAMETER = 0
    BUFFER = 1
    OPTIONAL_STATE = 2
    USER_INPUT = 3
    USER_OUTPUT = 4
    PARAMETER_MUTATION = 5
    BUFFER_MUTATION = 6
    USER_INPUT_MUTATION = 7
    GRADIENT_TO_PARAMETER = 8
    GRADIENT_TO_USER_INPUT = 9


__all__ = [
    "DEFAULT_BLOB_ALIGNMENT",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_PAGE_ALIGNMENT",
    "FLAG_FAT_BINARY",
    "FLAG_HAS_EXTERNAL_SHARDS",
    "FLAG_SHA256_INDEXED",
    "FLAG_ZERO_PICKLE",
    "PLAY_EXTENSION",
    "PLAY_FORMAT_NAME",
    "PLAY_FORMAT_VERSION",
    "PLAY_HEADER_SIZE",
    "PLAY_HEADER_STRUCT",
    "PLAY_MAGIC",
    "WeightType",
]
