#!/usr/bin/env python3
"""macOS arm64 build environment setup.

macOS needs far less toolchain wiring than the other platforms: there is
no CUDA lane and the heavy deps come from the runner image or Homebrew.
This script emits the macOS build flags to the --env-out file so the
caller (build.sh) can source them into the wheel build subprocess.
Without that handoff the exports made here die with this process.

Environment variables written (to --env-out):
    OMP_PREFIX - if ~/.local/llvm-openmp or /opt/llvm-openmp exists it is
                 exported so the build links the conda-forge libomp (supports
                 older macOS than the Homebrew build). See install_libomp.sh.
    TP_CODEC_PREFIX - if ~/.local/tp-codecs (or TP_CODEC_PREFIX) exists it is
                 exported so CMake links and bundles macOS 11+ conda-forge
                 libjpeg-turbo, libpng, and libzlib instead of Homebrew's
                 macOS 26 dylibs. See install_codecs.sh.
    MACOSX_DEPLOYMENT_TARGET - defaults to 15.0 unless the environment already
                 pins one, so a single macosx_15_0_arm64 wheel built on
                 macos-26 installs and runs across macOS 15, 26, and 27 on
                 M1-M6 Macs while activating Metal 4 / MPP / TB5 RDMA at
                 runtime on macOS 26+.
    (plus the static macOS build flags in MACOS_BUILD_ENV, including
     USE_TP_DISTRIBUTED=1 for the native ProcessGroupTB backend)
"""

import argparse
import os
import shutil
from pathlib import Path


DEFAULT_DEPLOYMENT_TARGET = "15.0"

# macOS Apple Silicon (arm64) build flags. Accelerate provides native AMX BLAS;
# oneDNN and NNPACK stay off on Apple Silicon. USE_TP_DISTRIBUTED=1 compiles
# the native ProcessGroupTB (Thunderbolt 5 RDMA via runtime dlopen + POSIX TCP)
# backend with zero Gloo/MPI/TensorPipe dependencies.
MACOS_BUILD_ENV: dict[str, str] = {
    "TENSORPLAY_BINARY_BUILD": "1",
    "CMAKE_OSX_ARCHITECTURES": "arm64",
    "USE_CUDA": "0",
    "USE_MPS": "1",
    "USE_TP_DISTRIBUTED": "1",
    "USE_MKLDNN": "OFF",
    "USE_NNPACK": "OFF",
    "BLAS_PROVIDER": "Accelerate",
    "TP_USE_PCH": "ON",
}


def deployment_target() -> str:
    """Lowest macOS release the wheel may run on (default: 15.0).

    An explicit ``MACOSX_DEPLOYMENT_TARGET`` in the environment wins; the
    default emits ``macosx_15_0_arm64`` wheels that run across macOS 15-27 on
    all Apple Silicon generations (M1-M6).
    """
    override = os.environ.get("MACOSX_DEPLOYMENT_TARGET", "").strip()
    if override:
        return override
    return DEFAULT_DEPLOYMENT_TARGET


def find_omp_prefix() -> Path | None:
    candidates: list[Path] = []
    if env_prefix := os.environ.get("OMP_PREFIX"):
        candidates.append(Path(env_prefix))
    candidates.extend([
        Path.home() / ".local" / "llvm-openmp",
        Path("/opt/llvm-openmp"),
    ])
    for candidate in candidates:
        if (candidate / "include" / "omp.h").is_file() and (
            candidate / "lib" / "libomp.dylib"
        ).is_file():
            return candidate
    return None


def find_codec_prefix() -> Path | None:
    candidates: list[Path] = []
    if env_prefix := os.environ.get("TP_CODEC_PREFIX"):
        candidates.append(Path(env_prefix))
    candidates.append(Path.home() / ".local" / "tp-codecs")
    for candidate in candidates:
        if (candidate / "include" / "jpeglib.h").is_file() and (
            candidate / "include" / "png.h"
        ).is_file():
            return candidate
    return None


def shell_export_lines(env: dict[str, str]) -> list[str]:
    lines = []
    for k, v in env.items():
        if v and not all(c.isalnum() or c in "_-./:=," for c in v):
            v = "'" + v.replace("'", "'\\''") + "'"
        lines.append(f"export {k}={v}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-out",
        type=Path,
        help="Write `export KEY=VALUE` lines here for build.sh to source.",
    )
    args = parser.parse_args()

    env_out = dict(MACOS_BUILD_ENV)
    env_out["MACOSX_DEPLOYMENT_TARGET"] = deployment_target()
    if distributed_override := os.environ.get("USE_TP_DISTRIBUTED", "").strip():
        env_out["USE_TP_DISTRIBUTED"] = distributed_override
    # Prefer user-space or staged libomp; when absent the native std::thread
    # pool in p10/src/Parallel.cpp handles CPU parallelism without OpenMP.
    if omp_prefix := find_omp_prefix():
        env_out["OMP_PREFIX"] = str(omp_prefix)
    if codec_prefix := find_codec_prefix():
        env_out["TP_CODEC_PREFIX"] = str(codec_prefix)

    # Prefer ccache for local/snapshot builds (preserves depfiles and caches
    # ObjC++ .mm TUs); keep sccache only when an S3 cache bucket is configured.
    use_s3 = os.environ.get("TP_S3_CACHE") == "1" or bool(
        os.environ.get("SCCACHE_BUCKET")
    )
    if not use_s3 and (
        shutil.which("ccache")
        or (Path.home() / ".local" / "bin" / "ccache").is_file()
    ):
        env_out["USE_CCACHE"] = "ON"
        env_out["USE_SCCACHE"] = "OFF"

    if args.env_out is not None:
        args.env_out.write_text("\n".join(shell_export_lines(env_out)) + "\n")
    print("macOS build environment configured")


if __name__ == "__main__":
    main()
