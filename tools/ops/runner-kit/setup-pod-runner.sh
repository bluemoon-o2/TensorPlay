#!/usr/bin/env bash
# Provision and register a GitHub Actions self-hosted runner on a Linux pod.
#
# This is the reusable setup path for the 48c/90GB virtual-pod profile used by
# publish/nightly CUDA lanes.  It installs the upstream actions/runner binary
# into RUNNER_DIR, configures a runner whose name/label contains
# "tensorplay-runner-48c" (which activates the MAX_JOBS=21,
# FLASH_ATTENTION_MAX_JOBS=15, TP_CUDA_COMPILE_JOBS=6 profile in the workflow),
# and runs the listener in the foreground.
#
# Authentication: either pass --token / RUNNER_TOKEN (a runner registration
# token) or set GITHUB_TOKEN (a repo-admin PAT; the script requests a fresh
# registration token from the API).  Tokens are never written to disk or echoed.
#
# Usage:
#   GITHUB_TOKEN=... tools/ops/runner-kit/setup-pod-runner.sh \
#       [--name tensorplay-runner-48c-1] [--labels tensorplay-runner-48c] \
#       [--ephemeral] [--dir "$HOME/actions-runner"] [--version 2.337.0] \
#       [--tarball /path/to/actions-runner-linux-x64-2.337.0.tar.gz]
#
# --tarball (or RUNNER_TARBALL) stages a pre-downloaded runner archive, which
# avoids a slow GitHub release download on networks where release-assets are
# throttled.  An existing "$RUNNER_DIR/runner.tar.gz" is reused automatically.
#
# --ephemeral configures a one-job runner (recommended for rented pods:
# the runner exits and deregisters after a single job).  Omit it for a
# persistent custom-CI machine.  Only route trusted workflows (main/tags/
# publish/nightly) to self-hosted runners; never route fork PR workflows.
set -euo pipefail

REPO="${GITHUB_REPOSITORY:-bluemoon-o2/TensorPlay}"
RUNNER_NAME="${RUNNER_NAME:-tensorplay-runner-48c-$(hostname -s 2>/dev/null || hostname)}"
RUNNER_LABELS="${RUNNER_LABELS:-tensorplay-runner-48c}"
RUNNER_DIR="${RUNNER_DIR:-$HOME/actions-runner}"
RUNNER_VERSION="${RUNNER_VERSION:-2.337.0}"
RUNNER_URL="${RUNNER_URL:-https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz}"
RUNNER_SHA256="${RUNNER_SHA256:-}"
RUNNER_TOKEN="${RUNNER_TOKEN:-}"
EPHEMERAL=0

usage() {
    sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --repo) REPO="$2"; shift 2 ;;
        --name) RUNNER_NAME="$2"; shift 2 ;;
        --labels) RUNNER_LABELS="$2"; shift 2 ;;
        --dir) RUNNER_DIR="$2"; shift 2 ;;
        --version) RUNNER_VERSION="$2"; shift 2; RUNNER_URL="https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz" ;;
        --url) RUNNER_URL="$2"; shift 2 ;;
        --token) RUNNER_TOKEN="$2"; shift 2 ;;
        --sha256) RUNNER_SHA256="$2"; shift 2 ;;
        --tarball) RUNNER_TARBALL="$2"; shift 2 ;;
        --ephemeral) EPHEMERAL=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

for tool in curl tar; do
    command -v "$tool" >/dev/null 2>&1 || { echo "missing required tool: $tool" >&2; exit 1; }
done

if [ -z "$RUNNER_TOKEN" ]; then
    if [ -z "${GITHUB_TOKEN:-}" ]; then
        echo "set GITHUB_TOKEN (repo admin PAT) or pass --token / RUNNER_TOKEN" >&2
        exit 1
    fi
    api="https://api.github.com/repos/${REPO}/actions/runners/registration-token"
    response="$(curl -fsSL --retry 3 --retry-delay 2 \
        -X POST \
        -H "Authorization: Bearer ${GITHUB_TOKEN}" \
        -H "Accept: application/vnd.github+json" \
        -H "X-GitHub-Api-Version: 2022-11-28" \
        "$api")"
    if command -v jq >/dev/null 2>&1; then
        RUNNER_TOKEN="$(printf '%s' "$response" | jq -r '.token // empty')"
    else
        RUNNER_TOKEN="$(printf '%s' "$response" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("token",""))')"
    fi
    if [ -z "$RUNNER_TOKEN" ]; then
        echo "failed to obtain a runner registration token for ${REPO}" >&2
        exit 1
    fi
fi

mkdir -p "$RUNNER_DIR"
if [ ! -f "$RUNNER_DIR/config.sh" ]; then
    tarball="$RUNNER_DIR/runner.tar.gz"
    stage_tarball="$tarball"
    cleanup_tarball=1
    if [ -n "$RUNNER_TARBALL" ]; then
        echo "[setup] using pre-downloaded actions-runner archive ${RUNNER_TARBALL}"
        tarball="$RUNNER_TARBALL"
        cleanup_tarball=0
    elif [ -f "$tarball" ]; then
        echo "[setup] reusing existing actions-runner archive ${tarball}"
    else
        echo "[setup] downloading actions-runner ${RUNNER_VERSION}"
        curl -fsSL --retry 3 --retry-delay 2 "$RUNNER_URL" -o "$tarball"
    fi
    if [ -n "$RUNNER_SHA256" ]; then
        actual="$(sha256sum "$tarball" | awk '{print $1}')"
        if [ "$actual" != "$RUNNER_SHA256" ]; then
            echo "runner tarball sha256 mismatch: expected ${RUNNER_SHA256}, got ${actual}" >&2
            exit 1
        fi
    fi
    tar -C "$RUNNER_DIR" -xzf "$tarball"
    if [ "$cleanup_tarball" = "1" ]; then
        rm -f "$stage_tarball"
    fi
fi

# The GitHub runner refuses to run as root unless this is set.
if [ "$(id -u)" = "0" ]; then
    export RUNNER_ALLOW_RUNASROOT=1
fi

config_args=(
    --url "https://github.com/${REPO}"
    --token "$RUNNER_TOKEN"
    --name "$RUNNER_NAME"
    --labels "$RUNNER_LABELS"
    --work "$RUNNER_DIR/_work"
    --unattended
    --replace
    --disableupdate
)
if [ "$EPHEMERAL" = "1" ]; then
    config_args+=(--ephemeral)
fi

cd "$RUNNER_DIR"
echo "[setup] registering runner '${RUNNER_NAME}' with labels '${RUNNER_LABELS}' (ephemeral=${EPHEMERAL})"
./config.sh "${config_args[@]}"

# Run in the foreground so the pod/container supervisor owns the lifecycle.
# For an ephemeral runner this exits after one job and self-deregisters.
echo "[setup] starting runner listener"
exec ./run.sh
