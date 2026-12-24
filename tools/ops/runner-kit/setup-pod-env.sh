#!/usr/bin/env bash
# Restore the ephemeral parts of a rented Linux runner pod from persistent /data.
#
# Rented runner pods keep /data on a persistent volume but recreate the container
# rootfs on restart.  That wipes /etc/pip.conf, /root/.gitconfig,
# /opt/hostedtoolcache and /usr/local/bin/sccache while the runner registration,
# tool cache, mirrors, CUDA toolkit and build tree stay under /data.  Run this
# script after a fresh pod start or a container restart; it is idempotent, and
# every piece it restores is derived from the committed repository configuration
# or from files already staged under the state directory.
#
# Usage:
#   tools/ops/runner-kit/setup-pod-env.sh [--state-dir /data] \
#       [--runner-dir /data/runner] [--mirror-dir /data/mirrors] \
#       [--pip-index-url https://pypi.tuna.tsinghua.edu.cn/simple] \
#       [--start-runner]
#
# The persistent layout expected under --state-dir:
#   runner/                 actions-runner installation and _work (incl. _tool)
#   mirrors/                bare git mirror clones
#   toolkits/cuda-13.0      CUDA toolkit used by CUDA lanes
#   .rootcache/pip          pip cache
#   bin/sccache             static sccache binary (optional)
set -euo pipefail

STATE_DIR="${TP_POD_STATE_DIR:-/data}"
RUNNER_DIR="${RUNNER_DIR:-/data/runner}"
MIRROR_DIR="${TP_GIT_MIRROR_DIR:-/data/mirrors}"
PIP_INDEX_URL="${TP_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
SCCACHE_SRC="${TP_SCCACHE_SRC:-/data/bin/sccache}"
START_RUNNER=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --state-dir) STATE_DIR="$2"; shift 2 ;;
        --runner-dir) RUNNER_DIR="$2"; shift 2 ;;
        --mirror-dir) MIRROR_DIR="$2"; shift 2 ;;
        --pip-index-url) PIP_INDEX_URL="$2"; shift 2 ;;
        --sccache) SCCACHE_SRC="$2"; shift 2 ;;
        --start-runner) START_RUNNER=1; shift ;;
        -h|--help) sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

# 1. Pip index: container images point at the public PyPI by default, which
#    lacks / is very slow for the exact NVIDIA cu13 runtime pins used by the
#    CUDA lanes (e.g. nvidia-cudnn-cu13==9.20.0.48).
cat > /etc/pip.conf <<EOF
[global]
index-url = ${PIP_INDEX_URL}
trusted-host = $(printf '%s' "${PIP_INDEX_URL}" | sed -E 's#^[a-z]+://([^/]+).*#\1#')
timeout = 120
EOF

# 2. Tool-cache symlink: setup-python's pip launchers embed
#    /opt/hostedtoolcache/... in their shebangs even when the runner tool cache
#    lives under /data.
mkdir -p /opt "$RUNNER_DIR/_work/_tool"
if [ -d "$RUNNER_DIR/_work/_tool" ]; then
    ln -sfn "$RUNNER_DIR/_work/_tool" /opt/hostedtoolcache
fi

# 3. Pip cache lives on the persistent volume so package downloads survive
#    container restarts.
mkdir -p "$STATE_DIR/.rootcache/pip" "$HOME/.cache"
rm -rf "$HOME/.cache/pip"
ln -sfn "$STATE_DIR/.rootcache/pip" "$HOME/.cache/pip"

# 4. Git mirror rules and safe.directory.  The mirror repositories are owned
#    by the image's ubuntu user while the runner runs as root, so both the
#    checkout and the mirror refresh need an explicit trust exception.
git config --global --add safe.directory '*'
declare -A mirror_map=(
    [TensorPlay]="bluemoon-o2/TensorPlay"
    [sleef]="shibatch/sleef"
    [tlfloat]="shibatch/tlfloat"
    [NNPACK]="Maratyszcza/NNPACK"
    [cpuinfo]="pytorch/cpuinfo"
    [FP16]="Maratyszcza/FP16"
    [FXdiv]="Maratyszcza/FXdiv"
    [psimd]="Maratyszcza/psimd"
    [pthreadpool]="google/pthreadpool"
    [python-six]="benjaminp/six"
    [python-opcodes]="Maratyszcza/opcodes"
    [python-peachpy]="malfet/PeachPy"
    [gloo]="pytorch/gloo"
    [tensorpipe]="pytorch/tensorpipe"
    [cutlass]="NVIDIA/cutlass"
    [flash-attention]="Dao-AILab/flash-attention"
    [cudnn_frontend]="NVIDIA/cudnn-frontend"
    [vulkan-headers]="KhronosGroup/Vulkan-Headers"
    [vulkan-memory-allocator]="GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator"
    [libuv]="libuv/libuv"
    [pybind11]="pybind/pybind11"
    [libnop]="google/libnop"
    [googletest]="google/googletest"
)
for mirror in "${!mirror_map[@]}"; do
    slug="${mirror_map[$mirror]}"
    git config --global --unset-all "url.file://${MIRROR_DIR}/${mirror}.git.insteadOf" 2>/dev/null || true
    git config --global --add "url.file://${MIRROR_DIR}/${mirror}.git.insteadOf" "https://github.com/${slug}.git"
    git config --global --add "url.file://${MIRROR_DIR}/${mirror}.git.insteadOf" "https://github.com/${slug}"
done
if [ -d "$MIRROR_DIR/TensorPlay.git" ]; then
    # Keep a real upstream URL on the mirror.  The workflow refreshes it with
    # GIT_CONFIG_GLOBAL=/dev/null so the insteadOf rewrite cannot loop it back
    # to the local path.
    GIT_CONFIG_GLOBAL=/dev/null git -c safe.directory='*' -C "$MIRROR_DIR/TensorPlay.git" \
        remote set-url origin "https://github.com/bluemoon-o2/TensorPlay.git"
fi
mkdir -p "$HOME/actions-runner/mirrors"
if [ -d "$MIRROR_DIR" ]; then
    ln -sfn "$MIRROR_DIR/TensorPlay.git" "$HOME/actions-runner/mirrors/TensorPlay.git"
fi

# 5. sccache binary: /usr/local/bin is ephemeral, so keep the static binary in
#    the state directory and symlink it onto PATH.
if [ -x "$SCCACHE_SRC" ]; then
    mkdir -p /usr/local/bin
    ln -sfn "$SCCACHE_SRC" /usr/local/bin/sccache
elif command -v sccache >/dev/null 2>&1; then
    mkdir -p "$(dirname "$SCCACHE_SRC")"
    if [ "$(readlink -f "$(command -v sccache)")" != "$(readlink -f "$SCCACHE_SRC")" ]; then
        install -m 0755 "$(command -v sccache)" "$SCCACHE_SRC"
    fi
    ln -sfn "$SCCACHE_SRC" /usr/local/bin/sccache
else
    echo "[setup-pod-env] warning: sccache not staged at $SCCACHE_SRC; the build step will download it" >&2
fi

# 6. Stable runner entrypoint with the pod's tool-cache/toolkit paths.  The
#    environment variables are re-created on every start so the runner can be
#    restarted after a container restart without re-registering.
cat > "$RUNNER_DIR/start-runner.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export RUNNER_TOOL_CACHE="$RUNNER_DIR/_work/_tool"
export AGENT_TOOLSDIRECTORY="$RUNNER_DIR/_work/_tool"
export TP_TOOLKIT_ROOT="$STATE_DIR/toolkits"
export ACTION_ARCHIVE_CACHE_DIRECTORY="$STATE_DIR/action-cache"
export RUNNER_ALLOW_RUNASROOT=1
cd "$RUNNER_DIR"
exec ./run.sh
EOF
chmod +x "$RUNNER_DIR/start-runner.sh"

if [ "$START_RUNNER" = "1" ] && [ -f "$RUNNER_DIR/run.sh" ] && [ -f "$RUNNER_DIR/.runner" ]; then
    if ! pgrep -f "$RUNNER_DIR/bin/Runner.Listener" >/dev/null 2>&1; then
        nohup setsid "$RUNNER_DIR/start-runner.sh" > "$RUNNER_DIR/runner.log" 2>&1 < /dev/null &
        sleep 4
    fi
fi

echo "[setup-pod-env] pip index: ${PIP_INDEX_URL}"
echo "[setup-pod-env] git mirror: ${MIRROR_DIR}"
echo "[setup-pod-env] runner: ${RUNNER_DIR}/start-runner.sh"
