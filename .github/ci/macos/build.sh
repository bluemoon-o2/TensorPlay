#!/usr/bin/env bash
# macOS arm64 wheel build orchestrator. Owns the stage contract: the
# Python modules (build_env_setup.py / build_install_deps.py /
# build_wheel.py) are non-orchestrating stages and hand env back through
# export files.
#
# Expects the desired interpreter already on PATH (the workflow's
# setup-python step provides it).

set -eux -o pipefail

SCRIPTPATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
# .github/ci/<platform> -> repository root
REPO_ROOT="$(cd "${SCRIPTPATH}/../../.." && pwd)"

# Stage the conda-forge arm64 libomp in user-space unless already present
# (no sudo or Homebrew required).
OMP_PREFIX="${OMP_PREFIX:-${HOME}/.local/llvm-openmp}"
if [[ ! -d "${OMP_PREFIX}" && ! -d /opt/llvm-openmp ]]; then
    OMP_PREFIX="${OMP_PREFIX}" bash "${SCRIPTPATH}/install_libomp.sh" || true
fi
export OMP_PREFIX

# Stage macOS 11+ conda-forge image codecs (libjpeg-turbo, libpng, libzlib)
# so release wheels never link Homebrew's macOS 26 dylibs.
TP_CODEC_PREFIX="${TP_CODEC_PREFIX:-${HOME}/.local/tp-codecs}"
if [[ ! -f "${TP_CODEC_PREFIX}/include/jpeglib.h" || ! -f "${TP_CODEC_PREFIX}/include/png.h" ]]; then
    TP_CODEC_PREFIX="${TP_CODEC_PREFIX}" bash "${SCRIPTPATH}/install_codecs.sh"
fi
export TP_CODEC_PREFIX

ENV_FILE=$(mktemp)
trap 'rm -f "$ENV_FILE"' EXIT

python3 "${SCRIPTPATH}/build_env_setup.py" --env-out "$ENV_FILE"
# shellcheck source=/dev/null
source "$ENV_FILE"

python3 "${SCRIPTPATH}/build_install_deps.py" "${REPO_ROOT}"

# Only warm sccache when a remote S3 cache bucket is active; local/snapshot
# builds use ccache instead.
if [[ "${TP_S3_CACHE:-0}" == "1" || -n "${SCCACHE_BUCKET:-}" ]]; then
    export PATH="${REPO_ROOT}/.github/ci/macos/sccache-bin:${PATH}"
    bash "${SCRIPTPATH}/../../scripts/warm_sccache.sh"
fi

cd "${REPO_ROOT}"
python3 "${SCRIPTPATH}/build_wheel.py" dist

# Enforce strict deployment target compatibility: every Mach-O inside the built
# wheel must declare minos <= MACOSX_DEPLOYMENT_TARGET (15.0) and load only
# Apple system libraries or bundled @rpath/@loader_path dylibs.
MACOS_WHEEL="$(ls -t "${REPO_ROOT}"/dist/*macosx*.whl | head -n 1)"
python3 "${REPO_ROOT}/.github/scripts/verify_macos_wheel.py" \
    "${MACOS_WHEEL}" \
    --max-macos "${MACOSX_DEPLOYMENT_TARGET:-15.0}"
