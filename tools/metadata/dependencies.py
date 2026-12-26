"""Dynamic-metadata provider for the project dependencies field.

Keeps CPU, macOS, ROCm, Windows, sdist and local developer editable installs on
the slim base dependency set, while Linux CUDA binary wheels declare the exact
minimal NVIDIA runtime wheel dependencies that libp10.so and _C link against so
a bare driver-only Linux machine works out of the box with `pip install`.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["dynamic_metadata"]

_LINUX_X86_64_MARKER = "platform_system == 'Linux' and platform_machine == 'x86_64'"

# Minimal set of NVIDIA wheels matching the actual DT_NEEDED entries of
# libp10.so and _C on Linux x86_64 CUDA 13.0 builds.  Intentionally omits
# libraries TensorPlay does not link (curand, cupti, cusparselt, nvshmem,
# cufile, nvtx) to stay lighter than PyTorch.  The runtime, NVRTC and nvJitLink
# packages stay on the 13.0.x line so R580+ drivers work without forcing a
# newer toolkit minor version, and ranges remain compatible with torch+cu130.
_LINUX_CU130_DEPS: tuple[str, ...] = (
    f"nvidia-cuda-runtime>=13.0.48,<13.1; {_LINUX_X86_64_MARKER}",
    f"nvidia-cuda-nvrtc>=13.0.48,<13.1; {_LINUX_X86_64_MARKER}",
    f"nvidia-nvjitlink>=13.0.39,<13.1; {_LINUX_X86_64_MARKER}",
    f"nvidia-cublas>=13.0.0.19,<13.2; {_LINUX_X86_64_MARKER}",
    f"nvidia-cufft>=12.0.0.15,<12.1; {_LINUX_X86_64_MARKER}",
    f"nvidia-cusolver>=12.0.3.29,<12.1; {_LINUX_X86_64_MARKER}",
    f"nvidia-cusparse>=12.6.2.49,<12.7; {_LINUX_X86_64_MARKER}",
    f"nvidia-nvjpeg>=13.0.0.40,<13.1; {_LINUX_X86_64_MARKER}",
    f"nvidia-cudnn-cu13>=9.20.0,<10; {_LINUX_X86_64_MARKER}",
    f"nvidia-nccl-cu13>=2.29.0,<3; {_LINUX_X86_64_MARKER}",
)

_LINUX_CU132_DEPS: tuple[str, ...] = (
    f"nvidia-cuda-runtime>=13.2.51,<13.3; {_LINUX_X86_64_MARKER}",
    f"nvidia-cuda-nvrtc>=13.2.51,<13.3; {_LINUX_X86_64_MARKER}",
    f"nvidia-nvjitlink>=13.2.51,<13.3; {_LINUX_X86_64_MARKER}",
    f"nvidia-cublas>=13.2.0.9,<13.5; {_LINUX_X86_64_MARKER}",
    f"nvidia-cufft>=12.1.0.31,<12.3; {_LINUX_X86_64_MARKER}",
    f"nvidia-cusolver>=12.1.0.51,<12.3; {_LINUX_X86_64_MARKER}",
    f"nvidia-cusparse>=12.7.2.19,<12.9; {_LINUX_X86_64_MARKER}",
    f"nvidia-nvjpeg>=13.2.2.35,<13.3; {_LINUX_X86_64_MARKER}",
    f"nvidia-cudnn-cu13>=9.20.0,<10; {_LINUX_X86_64_MARKER}",
    f"nvidia-nccl-cu13>=2.29.0,<3; {_LINUX_X86_64_MARKER}",
)

_LINUX_CU12_DEPS: tuple[str, ...] = (
    f"nvidia-cuda-runtime-cu12>=12.4,<13; {_LINUX_X86_64_MARKER}",
    f"nvidia-cuda-nvrtc-cu12>=12.4,<13; {_LINUX_X86_64_MARKER}",
    f"nvidia-nvjitlink-cu12>=12.4,<13; {_LINUX_X86_64_MARKER}",
    f"nvidia-cublas-cu12>=12.4,<13; {_LINUX_X86_64_MARKER}",
    f"nvidia-cufft-cu12>=11.2,<12; {_LINUX_X86_64_MARKER}",
    f"nvidia-cusolver-cu12>=11.6,<12; {_LINUX_X86_64_MARKER}",
    f"nvidia-cusparse-cu12>=12.3,<13; {_LINUX_X86_64_MARKER}",
    f"nvidia-nvjpeg-cu12>=12.3,<13; {_LINUX_X86_64_MARKER}",
    f"nvidia-cudnn-cu12>=9.0,<10; {_LINUX_X86_64_MARKER}",
    f"nvidia-nccl-cu12>=2.20,<3; {_LINUX_X86_64_MARKER}",
)


def _detect_linux_cuda_series(project: Mapping[str, Any]) -> str | None:
    if not sys.platform.startswith("linux"):
        return None
    if (
        os.environ.get("USE_ROCM") == "1"
        or os.environ.get("USE_METAX") == "1"
        or os.environ.get("USE_COREX") == "1"
        or os.environ.get("GPU_ARCH_TYPE") in ("rocm", "metax", "corex")
    ):
        return None

    version = str(
        os.environ.get("TENSORPLAY_BUILD_VERSION")
        or project.get("version")
        or ""
    )
    match = re.search(r"\+cu(\d{3})", version)
    if match:
        tag = match.group(1)
        if tag == "132":
            return "13.2"
        if tag.startswith("13"):
            return "13.0"
        if tag.startswith("12"):
            return "12"

    # Untagged binary CI builds (workflow_dispatch without a release tag) set
    # TENSORPLAY_BINARY_BUILD=1 alongside USE_CUDA=1 / GPU_ARCH_TYPE=cuda.
    if os.environ.get("TENSORPLAY_BINARY_BUILD") == "1" and (
        os.environ.get("GPU_ARCH_TYPE") == "cuda" or os.environ.get("USE_CUDA") == "1"
    ):
        cuda_path = os.environ.get("CUDA_PATH", "")
        path_match = re.search(r"cuda-(\d+)\.(\d+)", cuda_path)
        if path_match:
            major, minor = path_match.group(1), path_match.group(2)
            if major == "13" and int(minor) >= 2:
                return "13.2"
            if major == "13":
                return "13.0"
            if major == "12":
                return "12"
        if os.environ.get("CUDA_PATH_V13_2"):
            return "13.2"
        if os.environ.get("CUDA_PATH_V13_0"):
            return "13.0"
    return None


def dynamic_metadata(
    settings: Mapping[str, Any],
    project: Mapping[str, Any],
) -> dict[str, Any]:
    unknown = set(settings) - {"base"}
    if unknown:
        msg = f"Unexpected settings for dependencies provider: {sorted(unknown)}"
        raise RuntimeError(msg)

    base = settings.get("base", [])
    if not isinstance(base, list) or not all(isinstance(item, str) for item in base):
        raise RuntimeError("'base' setting must be a list of dependency strings")

    deps = list(base)
    cuda_series = _detect_linux_cuda_series(project)
    if cuda_series == "13.2":
        deps.extend(_LINUX_CU132_DEPS)
    elif cuda_series == "13.0":
        deps.extend(_LINUX_CU130_DEPS)
    elif cuda_series == "12":
        deps.extend(_LINUX_CU12_DEPS)

    return {"dependencies": deps}
