"""TensorPlay Executable Model Format (``.play``).

Page-aligned, zero-pickle, content-addressed universal fat-binary container
supporting direct zero-copy ``mmap`` on CPU, native CUDA + Triton ``.cubin``
execution, external ``.mega`` weight mounting, and portable Graph IR fallback.
"""

from ._archive import (
    PlayManifest,
    PlayRunner,
    compile_play,
    inspect_play,
    load_play,
    load_play_programs,
    save_play,
)
from ._container import (
    PlayFormatError,
    PlayHeader,
    PlayReader,
    PlayWriter,
    is_play_file,
)
from ._npu_delegate import (
    CPlayDelegateRunner,
    compile_intel_npu_delegate,
    probe_intel_npu,
    probe_play_delegate,
)
from ._verify import (
    MULTI_BUCKET_SCHEMA,
    VERIFY_SCHEMA,
    save_multi_bucket_play,
    verify_play_archive,
)
from .constants import (
    DEFAULT_MODEL_NAME,
    PLAY_EXTENSION,
    PLAY_FORMAT_NAME,
    PLAY_FORMAT_VERSION,
    PLAY_HEADER_SIZE,
    PLAY_MAGIC,
    WeightType,
)

__all__ = [
    "CPlayDelegateRunner",
    "DEFAULT_MODEL_NAME",
    "MULTI_BUCKET_SCHEMA",
    "PLAY_EXTENSION",
    "PLAY_FORMAT_NAME",
    "PLAY_FORMAT_VERSION",
    "PLAY_HEADER_SIZE",
    "PLAY_MAGIC",
    "PlayFormatError",
    "PlayHeader",
    "PlayManifest",
    "PlayReader",
    "PlayRunner",
    "PlayWriter",
    "VERIFY_SCHEMA",
    "WeightType",
    "compile_intel_npu_delegate",
    "compile_play",
    "inspect_play",
    "is_play_file",
    "load_play",
    "load_play_programs",
    "probe_intel_npu",
    "probe_play_delegate",
    "save_multi_bucket_play",
    "save_play",
    "verify_play_archive",
]
