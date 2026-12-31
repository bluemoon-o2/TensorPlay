#!/bin/bash
# Stage macOS 11+ compatible conda-forge arm64 image codec runtimes
# (libjpeg-turbo, libpng, libzlib) into TP_CODEC_PREFIX (defaults to
# ~/.local/tp-codecs) so macOS 15+ release wheels never link against
# Homebrew's macOS 26 dylibs. All three packages declare __osx >= 11.0,
# carry @rpath install names, and use @loader_path/ rpaths.
retry () {
    $* || (sleep 1 && $*) || (sleep 2 && $*) || (sleep 4 && $*) || (sleep 8 && $*)
}

set -euo pipefail

TP_CODEC_PREFIX="${TP_CODEC_PREFIX:-${HOME}/.local/tp-codecs}"
mkdir -p "${TP_CODEC_PREFIX}"

extract_conda() {
    local pkg_name="$1"
    local pkg_ver="$2"
    local conda_pkg="${pkg_name}-${pkg_ver}.conda"
    local tar_zst="pkg-${pkg_name}-${pkg_ver}.tar.zst"
    local info_zst="info-${pkg_name}-${pkg_ver}.tar.zst"
    retry curl -fOLs "https://conda.anaconda.org/conda-forge/osx-arm64/${conda_pkg}"
    tar -xf "${conda_pkg}"
    rm -f "${conda_pkg}"
    # Modern macOS bsdtar extracts .tar.zst natively; fall back to zstd if needed.
    if ! tar -xf "${tar_zst}" 2>/dev/null; then
        if command -v zstd >/dev/null 2>&1; then
            zstd -dc "${tar_zst}" | tar -xf -
        else
            echo "Neither tar nor zstd could extract ${tar_zst}" >&2
            exit 1
        fi
    fi
    rm -f "${tar_zst}" "${info_zst}"
}

pushd "${TP_CODEC_PREFIX}" >/dev/null
    extract_conda "libzlib" "1.3.2-hd9a3630_4"
    extract_conda "libpng" "1.6.59-hf5e6511_0"
    extract_conda "libjpeg-turbo" "3.2.2-h4c53d1a_2"
    # Keep only the staged headers and runtime dylibs linked by the wheel.
    rm -rf bin share lib/cmake lib/pkgconfig lib/libturbojpeg* lib/*.a
    for required in \
        include/jpeglib.h \
        include/png.h \
        lib/libjpeg.8.dylib \
        lib/libpng16.16.dylib \
        lib/libz.1.dylib; do
        if [[ ! -e "${required}" ]]; then
            echo "Missing expected staged codec file: ${TP_CODEC_PREFIX}/${required}" >&2
            exit 1
        fi
    done
popd >/dev/null
