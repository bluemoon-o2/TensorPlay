#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ABI="${ANDROID_ABI:-arm64-v8a}"
PLATFORM="${ANDROID_PLATFORM:-android-26}"
BUILD_DIR="${1:-${SCRIPT_DIR}/build-${ABI}}"

resolve_ndk() {
    if [[ -n "${ANDROID_NDK_HOME:-}" && -d "${ANDROID_NDK_HOME}" ]]; then
        echo "${ANDROID_NDK_HOME}"
        return 0
    fi
    if [[ -n "${ANDROID_NDK_ROOT:-}" && -d "${ANDROID_NDK_ROOT}" ]]; then
        echo "${ANDROID_NDK_ROOT}"
        return 0
    fi
    local sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
    if [[ -d "${sdk}/ndk" ]]; then
        local latest
        latest="$(ls -1 "${sdk}/ndk" | sort -V | tail -n 1)"
        if [[ -n "${latest}" && -d "${sdk}/ndk/${latest}" ]]; then
            echo "${sdk}/ndk/${latest}"
            return 0
        fi
    fi
    echo "Error: Android NDK not found. Set ANDROID_NDK_HOME or install under \$ANDROID_HOME/ndk." >&2
    return 1
}

NDK_DIR="$(resolve_ndk)"
TOOLCHAIN="${NDK_DIR}/build/cmake/android.toolchain.cmake"

echo "Building TensorPlay Mobile Runtime for Android (${ABI}, ${PLATFORM})"
echo "  NDK:   ${NDK_DIR}"
echo "  Build: ${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN}" \
    -DANDROID_ABI="${ABI}" \
    -DANDROID_PLATFORM="${PLATFORM}" \
    -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}" --parallel

echo "Artifacts built:"
ls -lh "${BUILD_DIR}/libtp_play_mobile.a" \
       "${BUILD_DIR}/libtp_play_mobile.so" \
       "${BUILD_DIR}/libtp_play_jni.so" \
       "${BUILD_DIR}/tp_play_cli"
