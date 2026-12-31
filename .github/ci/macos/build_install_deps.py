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

    # Stage ccache 4.14+ and ccache-storage-s3 side-by-side when a remote S3
    # cache bucket is configured so macOS arm64 shares the same object-store
    # compiler cache as Linux and Windows (and caches ObjC++ .mm TUs too).
    if os.environ.get("TP_S3_CACHE") == "1":
        machine = platform.machine()
        if machine != "arm64":
            sys.exit(f"macOS build supports Apple Silicon (arm64) only, got {machine}")
        ccache_version = "4.14.4"
        helper_version = "0.1.0"
        install_dir = (
            Path(args.package_dir) / ".github" / "ci" / "macos" / "ccache-bin"
        )
        install_dir.mkdir(parents=True, exist_ok=True)
        for url, bin_name in (
            (
                "https://github.com/ccache/ccache/releases/download/"
                f"v{ccache_version}/ccache-{ccache_version}-darwin.tar.gz",
                "ccache",
            ),
            (
                "https://github.com/bluemoon-o2/ccache-storage-s3/releases/download/"
                f"v{helper_version}/ccache-storage-s3-{helper_version}-darwin-arm64.tar.gz",
                "ccache-storage-s3",
            ),
        ):
            target = install_dir / bin_name
            if not target.is_file():
                workdir = Path(f"{bin_name}-extract")
                shutil.rmtree(workdir, ignore_errors=True)
                workdir.mkdir(exist_ok=True)
                tarball = workdir / f"{bin_name}.tar.gz"
                urllib.request.urlretrieve(url, tarball)
                with tarfile.open(tarball) as archive:
                    archive.extractall(workdir)
                payload = next((p for p in workdir.rglob(bin_name) if p.is_file()), None)
                if payload is None:
                    sys.exit(f"{bin_name} extraction did not produce binary")
                target.write_bytes(payload.read_bytes())
                target.chmod(0o755)
                shutil.rmtree(workdir, ignore_errors=True)
        print(f"ccache v{ccache_version} + ccache-storage-s3 v{helper_version} pinned at {install_dir}")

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
