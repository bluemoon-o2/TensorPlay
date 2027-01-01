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

The DCU lane runs on a GPU-less hosted runner with the Hygon DTK tree
extracted by the workflow's setup-dcu action; GPU_ARCH_TYPE=dcu translates
into USE_DCU / TP_DCU_ARCH / DTK_ROOT for the CMake LoadDCU detector.

The MetaX MACA lane runs on a GPU-less hosted runner with the MXMACA SDK
installed by the workflow's setup-maca action; GPU_ARCH_TYPE=metax translates
into USE_METAX / TP_MACA_DEVICE_ARCH / MACA_PATH for the CMake LoadMACA
detector.

Environment variables expected:
    GPU_ARCH_TYPE       - cpu, cuda, rocm, dcu or metax
    CUDA_PATH           - CUDA toolkit root (CUDA lanes only)
    TP_ROCM_ARCH        - semicolon-separated HIP architecture list (ROCm lanes only)
    DTK_ROOT            - extracted Hygon DTK root (DCU lanes only)
    TP_DCU_ARCH         - semicolon-separated DCU architecture list (DCU lanes only)
    MACA_PATH           - installed MetaX MACA SDK root (MACA lanes only)
    TP_MACA_DEVICE_ARCH - MetaX offload architecture (MACA lanes only)
"""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import zipfile
import zlib
from pathlib import Path


MKL_VERSION = "2024.2.0"
MKL_ROOT = Path(os.environ.get("TP_MKL_ROOT", "/opt/intel"))
MKL_WHEEL_DIR_ENV = "TP_MKL_WHEEL_DIR"
MKL_DOWNLOAD_TIMEOUT = "120"
MKL_PIP_RETRIES = "5"
MKL_RETRY_DELAYS: tuple[int, ...] = (5, 10, 20, 40)

# Expected SHA-256 digests for the pinned Linux x86_64 MKL wheels. Checked
# when the downloaded or cached filename matches so truncated cache entries
# are rejected and re-fetched automatically.
MKL_WHEEL_SHA256: dict[str, str] = {
    "mkl_static-2024.2.0-py2.py3-none-manylinux1_x86_64.whl": (
        "8c2a6c6a144c5619f1df75fd550b32730f3e0632b55a15a42a95516e142ccf47"
    ),
    "mkl_include-2024.2.0-py2.py3-none-manylinux1_x86_64.whl": (
        "63ed16ece64d9420e9fe1d5e1b55e0680632b61ad1c0e5f207b17f85233fcc09"
    ),
}


CPU_BUILD_ENV: dict[str, str] = {
    "USE_CUDA": "0",
}


def _split_env_path(name: str) -> list[str]:
    value = os.environ.get(name, "")
    return [entry for entry in value.split(":") if entry]


# Compute capabilities each CUDA wheel is built for, keyed by toolkit
# release line. CUDA 13.x dropped the pre-sm_75 targets, so each line
# needs its own list; leaving the variable unset on the GPU-less runners
# would fall back to the common-architecture catalog, whose low entries
# newer nvcc rejects and which predate the double-precision atomics in
# the kernels.
TP_CUDA_ARCH_LIST_TABLE: dict[str, str] = {
    # CUDA 13.2 wheels match PyTorch's x86_64 cu132 release catalog:
    # Turing 7.5, Ampere/Ada 8.0/8.6, Hopper 9.0, Blackwell 10.0/12.0.
    # Fatbin compression, the per-dtype reduction split and single-threaded
    # nvcc architecture compiles on low-memory hosts keep the wide build
    # inside a 16 GB hosted runner.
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


def setup_dcu() -> dict[str, str]:
    """Wire the Hygon DTK toolchain extracted by setup-dcu."""
    dcu_root = os.environ.get("DTK_ROOT", "")
    if not dcu_root or not (Path(dcu_root) / "include" / "hip" / "hip_runtime.h").is_file():
        sys.exit(
            f"Hygon DTK toolchain not found under DTK_ROOT={dcu_root!r}; "
            "provision DTK before the build phase"
        )
    dcu_arch = os.environ.get("TP_DCU_ARCH", "").strip()
    if not dcu_arch:
        sys.exit("TP_DCU_ARCH is not set for the DCU build")
    root = Path(dcu_root)
    path_entries = [
        str(root / sub)
        for sub in (
            "bin",
            "llvm/bin",
            "dcc/bin",
            "hip/bin",
            "hip/bin/hipify",
            "opencl/bin",
            ".hyhal/bin",
            ".hyhal/rocm_smi/bin",
        )
        if (root / sub).is_dir()
    ]
    if Path("/opt/hyhal/bin").is_dir():
        path_entries.append("/opt/hyhal/bin")
    path_entries.append(os.environ.get("PATH", ""))
    lib_entries = [
        str(root / sub)
        for sub in (
            "lib",
            "lib64",
            "dushmem/lib",
            "opencl/lib",
            "dcc/gcvm/lib",
            "hip/lib",
            "llvm/lib",
            "dcc/lib",
            ".hyhal/lib",
            ".hyhal/lib64",
            ".hyhal/rocm_smi/lib",
        )
        if (root / sub).is_dir()
    ]
    for hyhal_sub in ("lib", "lib64"):
        if Path(f"/opt/hyhal/{hyhal_sub}").is_dir():
            lib_entries.append(f"/opt/hyhal/{hyhal_sub}")
    library_entries = [
        entry
        for entry in (
            "/opt/hyhal/lib",
            str(root / "opencl/lib"),
            str(root / "dushmem/lib"),
            str(root / ".hyhal/lib"),
            str(root / ".hyhal/lib64"),
            str(root / ".hyhal/rocm_smi/lib"),
        )
        if Path(entry).is_dir()
    ]
    include_entries = [
        entry
        for entry in (
            str(root / "include"),
            "/opt/hyhal/include",
            str(root / "llvm/include"),
            str(root / "opencl/include"),
            str(root / "dcc/gcvm/include"),
            str(root / "dushmem/include"),
            str(root / ".hyhal/include"),
            str(root / ".hyhal/rocm_smi/include"),
        )
        if Path(entry).is_dir()
    ]
    prefix_entries = [dcu_root]
    for sub in ("lib/cmake", "dcc/comgr/lib64/cmake", ".hyhal/lib/cmake", ".hyhal/rocm_smi"):
        if (root / sub).is_dir():
            prefix_entries.append(str(root / sub))
    if Path("/opt/hyhal").is_dir():
        prefix_entries.append("/opt/hyhal")
    env = {
        "USE_CUDA": "0",
        "USE_DCU": "1",
        "DTK_ROOT": dcu_root,
        "DTKROOT": dcu_root,
        "ROCM_PATH": dcu_root,
        "HIP_PATH": str(root / "hip"),
        "MIOPEN_FIND_MODE": "3",
        "TP_DCU_ARCH": dcu_arch,
        "PATH": ":".join(entry for entry in path_entries if entry),
        "CMAKE_PREFIX_PATH": ":".join(
            prefix_entries + _split_env_path("CMAKE_PREFIX_PATH")
        ),
    }
    if lib_entries:
        env["LD_LIBRARY_PATH"] = ":".join(
            lib_entries + _split_env_path("LD_LIBRARY_PATH")
        )
    if library_entries:
        env["LIBRARY_PATH"] = ":".join(
            library_entries + _split_env_path("LIBRARY_PATH")
        )
    if include_entries:
        env["C_INCLUDE_PATH"] = ":".join(
            include_entries + _split_env_path("C_INCLUDE_PATH")
        )
        env["CPLUS_INCLUDE_PATH"] = ":".join(
            include_entries + _split_env_path("CPLUS_INCLUDE_PATH")
        )
    return env


def setup_maca() -> dict[str, str]:
    """Wire the MetaX MXMACA SDK installed by setup-maca."""
    maca_path = os.environ.get("MACA_PATH", "")
    if not maca_path or not (Path(maca_path) / "mxgpu_llvm" / "bin" / "mxcc").is_file():
        sys.exit(
            f"MetaX MACA SDK not found under MACA_PATH={maca_path!r}; "
            "provision MACA before the build phase"
        )
    maca_arch = os.environ.get("TP_MACA_DEVICE_ARCH", "").strip()
    if not maca_arch:
        sys.exit("TP_MACA_DEVICE_ARCH is not set for the MACA build")
    root = Path(maca_path)
    path_entries = [
        str(root / sub)
        for sub in ("bin", "mxgpu_llvm/bin", "tools/cu-bridge/bin")
        if (root / sub).is_dir()
    ]
    path_entries.append(os.environ.get("PATH", ""))
    lib_entries = [
        str(root / sub)
        for sub in ("lib", "lib64", "mxgpu_llvm/lib")
        if (root / sub).is_dir()
    ]
    env = {
        "USE_CUDA": "0",
        "USE_METAX": "1",
        "MACA_PATH": maca_path,
        "MACA_CLANG_PATH": str(root / "mxgpu_llvm" / "bin"),
        "TP_MACA_DEVICE_ARCH": maca_arch,
        "PATH": ":".join(entry for entry in path_entries if entry),
        "CMAKE_PREFIX_PATH": ":".join(
            [maca_path] + _split_env_path("CMAKE_PREFIX_PATH")
        ),
    }
    if lib_entries:
        env["LD_LIBRARY_PATH"] = ":".join(
            lib_entries + _split_env_path("LD_LIBRARY_PATH")
        )
    return env


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_mkl_wheel(wheel_path: Path, expected_prefix: str) -> bool:
    """Return True if *wheel_path* is intact and contains *expected_prefix*."""
    if not wheel_path.is_file():
        return False
    expected_sha256 = MKL_WHEEL_SHA256.get(wheel_path.name)
    if expected_sha256 is not None:
        actual_sha256 = _sha256_file(wheel_path)
        if actual_sha256 != expected_sha256:
            print(
                f"MKL wheel checksum mismatch for {wheel_path.name}: "
                f"got {actual_sha256}, expected {expected_sha256}",
                file=sys.stderr,
            )
            return False
    try:
        with zipfile.ZipFile(wheel_path) as zf:
            return any(
                name.startswith(expected_prefix) and not name.endswith("/")
                for name in zf.namelist()
            )
    except (zipfile.BadZipFile, OSError, EOFError, zlib.error) as exc:
        print(f"MKL wheel {wheel_path.name} is unreadable: {exc}", file=sys.stderr)
        return False


def _download_mkl_wheel(
    pkg_name: str, dist_prefix: str, expected_data_prefix: str, dest_dir: Path
) -> Path:
    """Download a single MKL wheel with retries and atomic placement."""
    pkg_spec = f"{pkg_name}=={MKL_VERSION}"
    wheel_glob = f"{dist_prefix}-{MKL_VERSION}-*.whl"
    last_err = ""
    for attempt, delay in enumerate((0, *MKL_RETRY_DELAYS), start=1):
        if delay:
            print(
                f"Retrying download of {pkg_spec} "
                f"(attempt {attempt}/{len(MKL_RETRY_DELAYS) + 1}) in {delay}s...",
                file=sys.stderr,
            )
            time.sleep(delay)
        with tempfile.TemporaryDirectory(dir=dest_dir) as tmp:
            tmp_dir = Path(tmp)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--quiet",
                    "--no-deps",
                    "--only-binary",
                    ":all:",
                    "--timeout",
                    MKL_DOWNLOAD_TIMEOUT,
                    "--retries",
                    MKL_PIP_RETRIES,
                    "-d",
                    str(tmp_dir),
                    pkg_spec,
                ]
            )
            if result.returncode != 0:
                last_err = f"pip download exited with status {result.returncode}"
                continue
            matches = sorted(tmp_dir.glob(wheel_glob))
            if not matches:
                last_err = f"no wheel matching {wheel_glob} downloaded"
                continue
            candidate = matches[0]
            if not _verify_mkl_wheel(candidate, expected_data_prefix):
                last_err = f"downloaded wheel {candidate.name} failed verification"
                continue
            target = dest_dir / candidate.name
            tmp_target = dest_dir / f".{candidate.name}.{os.getpid()}.tmp"
            shutil.move(str(candidate), str(tmp_target))
            os.replace(tmp_target, target)
            return target
    sys.exit(f"Failed to download {pkg_spec} after {len(MKL_RETRY_DELAYS) + 1} attempts: {last_err}")


def _extract_wheel_data_subtree(wheel_path: Path, data_prefix: str, dest_dir: Path) -> None:
    """Extract files under *data_prefix* from *wheel_path* into *dest_dir*."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(wheel_path) as zf:
        for info in zf.infolist():
            if not info.filename.startswith(data_prefix) or info.is_dir():
                continue
            rel_path = info.filename[len(data_prefix):]
            if not rel_path or rel_path.startswith("/") or ".." in Path(rel_path).parts:
                sys.exit(f"Unsafe path in MKL wheel {wheel_path.name}: {info.filename!r}")
            out_path = (dest_dir / rel_path).resolve()
            if not out_path.is_relative_to(dest_root):
                sys.exit(f"Path escapes destination in MKL wheel {wheel_path.name}: {info.filename!r}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            unix_mode = (info.external_attr >> 16) & 0o777
            if unix_mode:
                os.chmod(out_path, unix_mode)
            extracted += 1
    if extracted == 0:
        sys.exit(f"Unexpected MKL wheel layout: {data_prefix} missing in {wheel_path.name}")


def setup_mkl() -> None:
    """Stage the pinned MKL static libs + headers under MKL_ROOT.

    The mkl wheels unpack into a wheel-layout data tree; the lib/ and
    include/ subtrees are re-hosted under the MKLROOT prefix so the
    module-mode find_package(MKL) can assemble the link line from them.
    Idempotent: an existing staged tree is left untouched. When
    TP_MKL_WHEEL_DIR is set, downloaded wheels are reused from and persisted
    to that directory so CI can cache them once across Python versions and
    lanes. Writing under /opt needs root, so the copy runs through sudo
    (passwordless on CI).
    """
    if (MKL_ROOT / "lib").is_dir() and (MKL_ROOT / "include").is_dir():
        return
    if MKL_ROOT.exists() and not MKL_ROOT.is_dir():
        # A stale non-directory (e.g. a dangling symlink left behind by
        # earlier provisioning) would defeat the staging below.
        MKL_ROOT.unlink()

    cache_dir_env = os.environ.get(MKL_WHEEL_DIR_ENV, "").strip()
    specs = (
        ("mkl-static", "mkl_static", "lib"),
        ("mkl-include", "mkl_include", "include"),
    )

    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp)
        wheel_dir = Path(cache_dir_env) if cache_dir_env else stage_dir / "wheels"
        wheel_dir.mkdir(parents=True, exist_ok=True)

        pairs: list[tuple[Path, Path]] = []
        for pkg_name, dist_prefix, sub in specs:
            data_prefix = f"{dist_prefix}-{MKL_VERSION}.data/data/{sub}/"
            wheel_glob = f"{dist_prefix}-{MKL_VERSION}-*.whl"
            wheel_path: Path | None = None
            for candidate in sorted(wheel_dir.glob(wheel_glob)):
                if _verify_mkl_wheel(candidate, data_prefix):
                    wheel_path = candidate
                    print(f"Using cached MKL wheel: {wheel_path}")
                    break
                candidate.unlink(missing_ok=True)
            if wheel_path is None:
                wheel_path = _download_mkl_wheel(
                    pkg_name, dist_prefix, data_prefix, wheel_dir
                )
            sub_stage = stage_dir / sub
            try:
                _extract_wheel_data_subtree(wheel_path, data_prefix, sub_stage)
            except (zipfile.BadZipFile, OSError, EOFError, zlib.error):
                wheel_path.unlink(missing_ok=True)
                shutil.rmtree(sub_stage, ignore_errors=True)
                wheel_path = _download_mkl_wheel(
                    pkg_name, dist_prefix, data_prefix, wheel_dir
                )
                _extract_wheel_data_subtree(wheel_path, data_prefix, sub_stage)
            pairs.append((sub_stage, MKL_ROOT / sub))

        try:
            MKL_ROOT.mkdir(parents=True, exist_ok=True)
            prefix: list[str] = []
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
    elif gpu_arch_type == "dcu":
        env_out.update(setup_dcu())
    elif gpu_arch_type == "metax":
        env_out.update(setup_maca())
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
