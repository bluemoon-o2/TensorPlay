#!/usr/bin/env python3
"""Build environment setup for Linux wheel builds.

Emits the build-flag exports to the file given by --env-out for the
parent bash wrapper to source. Without that handoff the exports made here
die with this process.

BLAS wiring follows what the CMake detector consumes:
  * x86_64: MKL static libs + headers staged under /opt/intel (MKLROOT);
    the module-mode find_package(MKL) assembles the link line from that
    layout.
  * aarch64: system OpenBLAS installed by build_install_deps.py; the
    OpenBLAS root is exported so the detector prefers it over a vendored
    fallback.

The CUDA lane relies on the toolkit the workflow installs (PATH); no
GPU-dependent extras are configured here -- free hosted runners have no
GPU, so kernels are never executed.

The ROCm lane runs inside the ROCm build container the workflow starts;
this script only translates GPU_ARCH_TYPE=rocm into the USE_ROCM /
TP_ROCM_ARCH flags the CMake detector consumes and points the BLAS
probe at the system OpenBLAS the container carries.

Environment variables expected:
    GPU_ARCH_TYPE - cpu, cuda or rocm
    CUDA_PATH     - CUDA toolkit root (CUDA lanes only)
    TP_ROCM_ARCH  - semicolon-separated HIP architecture list (ROCm lanes only)
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


MKL_VERSION = "2024.2.0"
MKL_ROOT = Path(os.environ.get("TP_MKL_ROOT", "/opt/intel"))


CPU_BUILD_ENV: dict[str, str] = {
    "USE_CUDA": "0",
}


# Compute capabilities each CUDA wheel is built for, keyed by toolkit
# release line. CUDA 13.x dropped the pre-sm_75 targets, so each line
# needs its own list; leaving the variable unset on the GPU-less runners
# would fall back to the common-architecture catalog, whose low entries
# newer nvcc rejects and which predate the double-precision atomics in
# the kernels.
TP_CUDA_ARCH_LIST_TABLE: dict[str, str] = {
    "12.4": "5.0;6.0;7.0;7.5;8.0;8.6;9.0",
    "12.6": "5.0;6.0;7.0;7.5;8.0;8.6;9.0",
    # CUDA 13.x wheels match PyTorch's x86_64 cu130/cu132 release catalog:
    # Turing 7.5, Ampere/Ada 8.0/8.6, Hopper 9.0, Blackwell 10.0/12.0.
    # Fatbin compression, the per-dtype reduction split and single-threaded
    # nvcc architecture compiles on low-memory hosts keep the wide build
    # inside a 16 GB hosted runner.
    "13.0": "7.5;8.0;8.6;9.0;10.0;12.0",
    "13.2": "7.5;8.0;8.6;9.0;10.0;12.0",
}

# Nightly builds carry PTX for the newest target so newer compute
# capabilities (e.g. 12.1) can JIT from a wheel that already ships 12.0
# SASS.  Release/RC wheels keep SASS only, matching PyTorch's policy.
NIGHTLY_PTX_ARCH = "12.0"


def resolve_cuda_arch_list(toolkit: str, build_version: str | None = None) -> str | None:
    """Return the CUDA architecture list for *toolkit*.

    TP_CUDA_ARCH_LIST in the environment overrides the table so a
    self-hosted build can request the full desktop/workstation catalog
    (for example ``7.5;8.0;8.6;9.0;10.0;12.0``) without editing CI code.
    """
    override = os.environ.get("TP_CUDA_ARCH_LIST", "").strip()
    if override:
        return override.replace(" ", "")
    arch_list = TP_CUDA_ARCH_LIST_TABLE.get(toolkit)
    if arch_list is None:
        return None
    version = (
        build_version
        if build_version is not None
        else os.environ.get("TENSORPLAY_BUILD_VERSION", "")
    )
    if "dev" in version:
        entries = arch_list.split(";")
        if entries and NIGHTLY_PTX_ARCH in entries and "+PTX" not in arch_list:
            entries[entries.index(NIGHTLY_PTX_ARCH)] = NIGHTLY_PTX_ARCH + "+PTX"
            arch_list = ";".join(entries)
    return arch_list


def toolkit_line(cuda_path: str) -> str:
    """Reduce the toolkit root (Linux 'cuda-12.6' / Windows 'v12.6') to its
    release line ('12.6')."""
    leaf = Path(cuda_path).name
    for prefix in ("cuda-", "v"):
        if leaf.startswith(prefix):
            leaf = leaf[len(prefix):]
            break
    return leaf


def _hardlink_or_copy(src: str, dst: str) -> str:
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


def _stage_cuda_dep(src: Path, name: str) -> Path:
    """Expose a Python-package CUDA dependency under a version-neutral path.

    Linux venvs place wheels under lib/python3.X/site-packages, which bakes
    the Python minor version into every nvcc/g++ -I/-isystem flag even after
    SCCACHE_BASEDIRS strips RUNNER_TEMP. Staging into $RUNNER_TEMP/cuda-deps/
    via hardlinked real directories keeps realpath() version-free so 3.11,
    3.12 and 3.13 share 100% of CUDA and C++ sccache entries.
    """
    runner_temp = os.environ.get("RUNNER_TEMP", "").strip()
    if not runner_temp or not src.is_dir():
        return src
    dest = Path(runner_temp) / "cuda-deps" / name
    if dest.exists() or dest.is_symlink():
        shutil.rmtree(dest) if dest.is_dir() and not dest.is_symlink() else dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest, symlinks=True, copy_function=_hardlink_or_copy)
    return dest


def setup_cuda() -> dict[str, str]:
    """Wire the CUDA toolkit installed by the workflow's toolkit step."""
    cuda_path = os.environ.get("CUDA_PATH", "")
    if not cuda_path or not (Path(cuda_path) / "bin" / "nvcc").is_file():
        sys.exit(
            f"CUDA toolkit not found under CUDA_PATH={cuda_path!r}; "
            "install the toolkit before the build phase"
        )
    arch_list = resolve_cuda_arch_list(toolkit_line(cuda_path))
    if arch_list is None:
        sys.exit(f"no TP_CUDA_ARCH_LIST entry for toolkit root {cuda_path!r}")
    site_packages = Path(sysconfig.get_path("purelib"))
    cudnn_root = _stage_cuda_dep(site_packages / "nvidia" / "cudnn", "cudnn")
    nccl_root = _stage_cuda_dep(site_packages / "nvidia" / "nccl", "nccl")
    runtime_libs = f"{cudnn_root}/lib:{nccl_root}/lib"
    if os.environ.get("LD_LIBRARY_PATH"):
        runtime_libs = f"{runtime_libs}:{os.environ['LD_LIBRARY_PATH']}"
    return {
        "USE_CUDA": "1",
        "CUDA_PATH": cuda_path,
        "TP_CUDA_ARCH_LIST": arch_list,
        "PATH": f"{cuda_path}/bin:{os.environ.get('PATH', '')}",
        "CUDNN_ROOT": str(cudnn_root),
        "NCCL_ROOT": str(nccl_root),
        "LD_LIBRARY_PATH": runtime_libs,
    }


def setup_rocm() -> dict[str, str]:
    """Wire the ROCm/HIP toolchain staged in the build container.

    The container image carries the HIP compiler and runtime under the
    default ROCm path; the CMake detector (cmake/LoadHIP.cmake) reads
    TP_ROCM_ARCH to select target architectures, and the BLAS probe is
    pointed at the system OpenBLAS the container provides.
    """
    rocm_arch = os.environ.get("TP_ROCM_ARCH", "")
    if not rocm_arch:
        sys.exit("TP_ROCM_ARCH is not set for the ROCm build")
    return {
        "USE_CUDA": "0",
        "USE_ROCM": "1",
        "TP_ROCM_ARCH": rocm_arch,
        "OPENBLAS_ROOT_DIR": "/usr",
    }


def setup_mkl() -> None:
    """Stage the pinned MKL static libs + headers under MKL_ROOT.

    The mkl wheels unpack into a wheel-layout data tree; the lib/ and
    include/ subtrees are re-hosted under the MKLROOT prefix so the
    module-mode find_package(MKL) can assemble the link line from them.
    Idempotent: an existing staged tree is left untouched. Writing under
    /opt needs root, so the copy runs through sudo (passwordless on CI).
    """
    if (MKL_ROOT / "lib").is_dir():
        return
    if MKL_ROOT.exists() and not MKL_ROOT.is_dir():
        # A stale non-directory (e.g. a dangling symlink left behind by
        # earlier provisioning) would defeat the staging below.
        MKL_ROOT.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "wheel"], check=True
        )
        for pkg in (f"mkl-static=={MKL_VERSION}", f"mkl-include=={MKL_VERSION}"):
            subprocess.run(
                [sys.executable, "-m", "pip", "download", "--quiet",
                 "-d", str(workdir), pkg],
                check=True,
            )
        wheels = list(workdir.glob("*.whl"))
        if not wheels:
            sys.exit(f"No MKL wheels downloaded to {workdir}")
        for wheel in wheels:
            subprocess.run(
                [sys.executable, "-m", "wheel", "unpack", str(wheel)],
                cwd=workdir,
                check=True,
            )
        pairs = []
        static_dir = workdir / f"mkl_static-{MKL_VERSION}"
        include_dir = workdir / f"mkl_include-{MKL_VERSION}"
        for src_root, sub in ((static_dir, "lib"), (include_dir, "include")):
            src = src_root / f"{src_root.name}.data" / "data" / sub
            if not src.is_dir():
                sys.exit(f"Unexpected MKL wheel layout: {src} missing")
            pairs.append((src, MKL_ROOT / sub))
        try:
            MKL_ROOT.mkdir(parents=True, exist_ok=True)
            prefix = []
        except PermissionError:
            # hosted images stage /opt as root; passwordless sudo there
            prefix = ["sudo"]
            subprocess.run([*prefix, "mkdir", "-p", str(MKL_ROOT)], check=True)
        for src, dest in pairs:
            subprocess.run([*prefix, "cp", "-a", str(src) + "/.", str(dest)], check=True)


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

    arch = platform.machine()
    gpu_arch_type = os.environ.get("GPU_ARCH_TYPE", "cpu")
    print(f"build_env_setup.py: arch={arch} GPU_ARCH_TYPE={gpu_arch_type}")

    env_out: dict[str, str] = {"TENSORPLAY_BINARY_BUILD": "1"}

    if gpu_arch_type == "cuda":
        env_out.update(setup_cuda())
    elif gpu_arch_type == "rocm":
        env_out.update(setup_rocm())
    else:
        env_out.update(CPU_BUILD_ENV)

    if arch == "x86_64":
        if gpu_arch_type != "rocm":
            setup_mkl()
            env_out["MKLROOT"] = str(MKL_ROOT)
        print(f"MKLROOT={MKL_ROOT}")
    elif arch == "aarch64":
        # build_install_deps.py installs the system OpenBLAS; export the
        # prefix so the BLAS detector pins it ahead of any vendored copy.
        env_out["OPENBLAS_ROOT_DIR"] = "/usr"
        print("aarch64: OpenBLAS from the system package")
    else:
        sys.exit(f"Unsupported Linux architecture: {arch}")

    if args.env_out is not None:
        args.env_out.write_text("\n".join(shell_export_lines(env_out)) + "\n")
    print("build env setup complete")


if __name__ == "__main__":
    main()
