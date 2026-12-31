#!/usr/bin/env bash
# Verify ccache and ccache-storage-s3 are available on PATH and zero per-job
# cache statistics before the build starts.

set -euo pipefail

if ! command -v ccache >/dev/null 2>&1; then
    echo "ccache not on PATH" >&2
    exit 1
fi
if ! command -v ccache-storage-s3 >/dev/null 2>&1; then
    echo "ccache-storage-s3 not on PATH" >&2
    exit 1
fi

ccache --version | head -n 1
ccache-storage-s3 --version
ccache --zero-stats
