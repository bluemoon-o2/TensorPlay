#!/bin/bash
# Stage the conda-forge arm64 libomp into OMP_PREFIX (defaults to
# ~/.local/llvm-openmp so zero sudo and zero Homebrew are needed).
# libiomp5.dylib is dropped so the loader cannot pick a duplicate runtime, and
# the remaining libomp.dylib gets an @rpath install name so CMake bundles it
# into tensorplay/lib/ with no hard-coded build-machine path.
retry () {
    $* || (sleep 1 && $*) || (sleep 2 && $*) || (sleep 4 && $*) || (sleep 8 && $*)
}

set -euo pipefail

OMP_PREFIX="${OMP_PREFIX:-${HOME}/.local/llvm-openmp}"
if mkdir -p "${OMP_PREFIX}" 2>/dev/null; then
    :
elif command -v sudo >/dev/null 2>&1; then
    sudo mkdir -p "${OMP_PREFIX}"
    sudo chown -R "$USER:" "${OMP_PREFIX}"
else
    echo "Cannot create ${OMP_PREFIX} without write permissions or sudo" >&2
    exit 1
fi

pushd "${OMP_PREFIX}" >/dev/null
  llvm_openmp_version="21.1.8-h4a912ad_0"
  conda_pkg="llvm-openmp-${llvm_openmp_version}.conda"
  retry curl -fOLs "https://conda.anaconda.org/conda-forge/osx-arm64/${conda_pkg}"
  tar -xf "${conda_pkg}"
  rm -f "${conda_pkg}"
  # Modern macOS bsdtar extracts .tar.zst natively; fall back to zstd if needed.
  if ! tar -xf "pkg-llvm-openmp-${llvm_openmp_version}.tar.zst" 2>/dev/null; then
      if command -v zstd >/dev/null 2>&1; then
          zstd -dc "pkg-llvm-openmp-${llvm_openmp_version}.tar.zst" | tar -xf -
      else
          echo "Neither tar nor zstd could extract .tar.zst" >&2
          exit 1
      fi
  fi
  rm -f "pkg-llvm-openmp-${llvm_openmp_version}.tar.zst" "info-llvm-openmp-${llvm_openmp_version}.tar.zst"
  rm -f lib/libiomp5.dylib
  install_name_tool -id "@rpath/libomp.dylib" lib/libomp.dylib
  codesign -f -s - lib/libomp.dylib
popd >/dev/null
