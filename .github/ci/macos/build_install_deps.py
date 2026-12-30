#!/usr/bin/env python3
"""Install build-time dependencies for the macOS arm64 wheel build.

Usage: build_install_deps.py <package_dir>

Installs the build backend requirements for Apple Silicon (arm64).
OpenMP is optional: when libomp is staged under OMP_PREFIX,
~/.local/llvm-openmp, or /opt/llvm-openmp it is picked up automatically;
otherwise the native thread pool handles CPU parallelism with zero
Homebrew dependency.
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path


BUILD_PACKAGES: list[str] = [
    "cmake<4.0",
    "ninja",
    "numpy",
    "pybind11",
    "pyyaml",
    "wheel",
    "build",
    "scikit-build-core>=1.0",
]

OMP_PREFIX = Path("/opt/llvm-openmp")


def retry(cmd: list[str], delays: tuple[int, ...] = (1, 2, 4, 8)) -> None:
    """Run cmd, retrying with backoff on failure."""
    last_rc = 0
    for delay in (0, *delays):
        if delay:
            time.sleep(delay)
        result = subprocess.run(cmd)
        if result.returncode == 0:
            return
        last_rc = result.returncode
    sys.exit(last_rc)


def pip_install(*args: str) -> None:
    uv = shutil.which("uv")
    if uv:
        retry([uv, "pip", "install", "--python", sys.executable, *args])
        return
    retry([sys.executable, "-m", "pip", "install", *args])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path)
    args = parser.parse_args()

    os.chdir(args.package_dir)
    pip_install("-q", *BUILD_PACKAGES)

    # Only stage sccache when a remote S3 cache bucket is configured; local and
    # snapshot builds use ccache instead (preserves depfiles and caches ObjC++).
    use_s3_cache = os.environ.get("TP_S3_CACHE") == "1" or bool(
        os.environ.get("SCCACHE_BUCKET")
    )
    if use_s3_cache:
        machine = platform.machine()
        if machine != "arm64":
            sys.exit(f"macOS build supports Apple Silicon (arm64) only, got {machine}")
        sccache_arch = "aarch64-apple-darwin"
        version = "0.18.0"
        install_dir = (
            Path(args.package_dir) / ".github" / "ci" / "macos" / "sccache-bin"
        )
        install_dir.mkdir(parents=True, exist_ok=True)
        sccache_bin = install_dir / "sccache"
        if not sccache_bin.exists():
            workdir = Path("sccache-extract")
            workdir.mkdir(exist_ok=True)
            tarball = workdir / "sccache.tar.gz"
            url = (
                "https://github.com/mozilla/sccache/releases/download/"
                f"v{version}/sccache-v{version}-{sccache_arch}.tar.gz"
            )
            urllib.request.urlretrieve(url, tarball)
            with tarfile.open(tarball) as archive:
                archive.extractall(workdir)
            payload = workdir / f"sccache-v{version}-{sccache_arch}" / "sccache"
            if not payload.is_file():
                sys.exit(f"sccache extraction did not produce {payload}")
            sccache_bin.write_bytes(payload.read_bytes())
            sccache_bin.chmod(0o755)
            shutil.rmtree(workdir, ignore_errors=True)
        print(f"sccache pinned to v{version} at {sccache_bin}")

    # OpenMP is optional on Apple Silicon: prefer OMP_PREFIX / ~/.local/llvm-openmp
    # / /opt/llvm-openmp when staged, and otherwise build cleanly with p10's
    # native std::thread pool (zero Homebrew requirement).
    omp_candidates = [
        Path(os.environ["OMP_PREFIX"]) if os.environ.get("OMP_PREFIX") else None,
        Path.home() / ".local" / "llvm-openmp",
        OMP_PREFIX,
    ]
    if not any(p is not None and p.is_dir() for p in omp_candidates):
        print(
            "libomp not staged; proceeding without OpenMP (native thread pool active)"
        )

    print("build_install_deps complete")


if __name__ == "__main__":
    main()
