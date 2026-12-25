"""Build and load C++ and GPU extensions that link against the TensorPlay runtime.

Unlike :mod:`tensorplay.utils.cpp_jit`, whose kernels see opaque DLPack
views, an extension built here compiles against the ``p10`` headers and
links the ``p10`` runtime library.  It sees the real object model (``Tensor``,
``Device``, ``Allocator``, the dispatcher), so it can register operator
kernels, an allocator and device hooks at load time.  That is how an
out-of-tree device backend is written (see
:mod:`tensorplay.utils.backend_registration`).

An extension is a shared library whose static initializers perform
registration (``TENSORPLAY_LIBRARY_IMPL``, ``REGISTER_ALLOCATOR``,
``REGISTER_PRIVATEUSE1_HOOKS``).  :func:`load` compiles it once per distinct
source text and flag set, caches the result, and loads it into the process
with its symbols visible to later extensions.

Supports Linux (GCC/Clang), macOS (Clang/``-dynamiclib``), and Windows
(MSVC ``cl.exe``/``/LD``), along with NVIDIA ``nvcc``, ROCm ``hipcc``, and
CoreX device compilation.

Example::

    from tensorplay.utils import cpp_extension

    lib = cpp_extension.load("my_backend", ["my_backend.cpp"])
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from collections.abc import Sequence
from typing import Optional

__all__ = [
    "CUDA_HOME",
    "ROCM_HOME",
    "include_paths",
    "library_paths",
    "load",
    "load_inline",
]

_LOADED: dict[str, ctypes.CDLL] = {}
_DLL_DIR_HANDLES: list[object] = []
_LOCK = threading.Lock()


def _is_windows() -> bool:
    return sys.platform == "win32"


def _is_macos() -> bool:
    return sys.platform.startswith("darwin")


def _is_linux() -> bool:
    return sys.platform.startswith("linux")


def _shared_lib_ext() -> str:
    if _is_windows():
        return ".pyd"
    if _is_macos():
        return ".dylib"
    return ".so"


def _shared_lib_prefix() -> str:
    return "" if _is_windows() else "lib"


def _object_ext() -> str:
    return ".obj" if _is_windows() else ".o"


def _runtime_lib_filename() -> str:
    if _is_windows():
        return "p10.lib"
    if _is_macos():
        return "libp10.dylib"
    return "libp10.so"


def _is_msvc(compiler: str) -> bool:
    if not _is_windows():
        return False
    base = compiler.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base in ("cl", "clang-cl")


def _is_device_source(path: str) -> bool:
    return path.endswith((".cu", ".hip"))


def _has_std_flag(cflags: Sequence[str]) -> bool:
    return any(flag.startswith(("-std=", "/std:")) for flag in cflags)


def _package_dir() -> str:
    import tensorplay

    return os.path.dirname(os.path.abspath(tensorplay.__file__))


def include_paths() -> list[str]:
    """Header directories an extension compiles against.

    A development checkout serves ``p10/include`` and the generated headers
    under ``build/``; an installed wheel serves the copies under
    ``tensorplay/include``.
    """
    pkg = _package_dir()
    root = os.path.dirname(pkg)
    tree = [
        os.path.join(root, "p10", "include"),
        os.path.join(root, "build", "include"),
        os.path.join(root, "build", "generated"),
    ]
    if os.path.isdir(tree[0]) and os.path.isdir(tree[2]):
        return [path for path in tree if os.path.isdir(path)]
    installed = [
        os.path.join(pkg, "include", "p10"),
        os.path.join(pkg, "include", "generated"),
        os.path.join(pkg, "include", "generated_ops"),
    ]
    found = [path for path in installed if os.path.isdir(path)]
    if not found:
        raise RuntimeError(
            "the TensorPlay runtime headers were not found in a source tree "
            f"next to {pkg} nor under {os.path.join(pkg, 'include')}"
        )
    return found


def library_paths() -> list[str]:
    """Directories holding the runtime libraries (``p10``)."""
    return [os.path.join(_package_dir(), "lib")]


def _compiler() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        return env_cxx
    if _is_windows():
        for candidate in ("cl.exe", "cl"):
            found = shutil.which(candidate)
            if found:
                return found
        raise RuntimeError(
            "no C++ compiler found (set CXX or run in an MSVC developer shell with cl.exe)"
        )
    if _is_macos():
        for candidate in ("clang++", "c++"):
            found = shutil.which(candidate)
            if found:
                return found
        raise RuntimeError(
            "no C++ compiler found (set CXX or install Xcode Command Line Tools)"
        )
    from tensorplay.compiler.backends.stax.cpp_builder import get_cpp_compiler

    compiler = get_cpp_compiler()
    if not compiler:
        for candidate in ("g++", "c++", "clang++"):
            found = shutil.which(candidate)
            if found:
                return found
    if not compiler:
        raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")
    return compiler


def _default_build_root() -> str:
    base = os.environ.get("TENSORPLAY_EXTENSIONS_DIR")
    if base:
        return base
    if _is_windows():
        local_app_data = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(local_app_data, "tensorplay_extensions")
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "tensorplay_extensions")


def _is_corex_build() -> bool:
    import tensorplay.version

    return bool(
        getattr(tensorplay.version, "corex", None)
        or getattr(tensorplay.version, "corex_arch", None)
    )


def _find_corex_home() -> Optional[str]:
    for env_name in ("COREX_PATH", "COREX_HOME", "COREX_ROOT"):
        candidate = os.environ.get(env_name)
        if candidate and os.path.isdir(candidate):
            return candidate
    if os.path.exists("/usr/local/corex/include/cuda_runtime.h"):
        return "/usr/local/corex"
    return None


def _corex_arch() -> str:
    import tensorplay.version

    return (
        os.environ.get("TP_COREX_DEVICE_ARCH")
        or getattr(tensorplay.version, "corex_arch", None)
        or "ivcore11"
    )


def _corex_lib_dir(corex_home: str) -> str:
    for sub in ("lib64", "lib"):
        candidate = os.path.join(corex_home, sub)
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(corex_home, "lib64")


def _is_rocm_build() -> bool:
    """Return True when building against ROCm/HIP.

    Triggered when the TensorPlay runtime was compiled with HIP support
    (``tensorplay.version.hip`` is set) or when ``ROCM_HOME`` / ``ROCM_PATH``
    is explicitly configured in the environment.
    """
    if _is_corex_build():
        return False
    import tensorplay.version

    if getattr(tensorplay.version, "hip", None):
        return True
    return bool(os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH"))


def _find_rocm_home() -> Optional[str]:
    for env_name in ("ROCM_HOME", "ROCM_PATH", "ROCM_ROOT"):
        candidate = os.environ.get(env_name)
        if candidate:
            return candidate
    hipcc = shutil.which("hipcc")
    if hipcc:
        root = os.path.dirname(os.path.dirname(os.path.realpath(hipcc)))
        if os.path.basename(root) == "hip":
            root = os.path.dirname(root)
        return root
    if os.path.isdir("/opt/rocm"):
        return "/opt/rocm"
    return None


def _hipcc_path(rocm_home: str) -> str:
    if _is_windows():
        exe = os.path.join(rocm_home, "bin", "hipcc.exe")
        bat = os.path.join(rocm_home, "bin", "hipcc.bat")
        if os.path.exists(bat) and not os.path.exists(exe):
            return bat
        return exe
    direct = os.path.join(rocm_home, "bin", "hipcc")
    nested = os.path.join(rocm_home, "hip", "bin", "hipcc")
    if os.path.exists(nested) and not os.path.exists(direct):
        return nested
    return direct


def _rocm_lib_dir(rocm_home: str) -> str:
    for sub in ("lib", "lib64"):
        candidate = os.path.join(rocm_home, sub)
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(rocm_home, "lib")


def _hipcc_arch_flags(cflags: Sequence[str] = ()) -> list[str]:
    if any(
        "offload-arch" in flag or "amdgpu-target" in flag
        for flag in cflags
    ):
        return []
    for env_name in ("TP_ROCM_ARCH", "ROCM_ARCH", "GPU_TARGETS"):
        arch_env = os.environ.get(env_name)
        if arch_env:
            flags: list[str] = []
            for token in arch_env.replace(",", ";").replace(" ", ";").split(";"):
                token = token.strip()
                if token:
                    flags.append(f"--offload-arch={token}")
            if flags:
                return flags
    try:
        import tensorplay as tp

        if tp.cuda.is_available():
            props = tp.cuda.get_device_properties(0)
            gcn_arch = getattr(props, "gcnArchName", None)
            if gcn_arch:
                arch = str(gcn_arch).split(":", 1)[0]
                if arch:
                    return [f"--offload-arch={arch}"]
    except Exception:
        pass
    return []


def _find_cuda_home() -> Optional[str]:
    for env_name in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
        candidate = os.environ.get(env_name)
        if candidate:
            return candidate
    nvcc = shutil.which("nvcc")
    if nvcc:
        return os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    if _is_windows():
        matches = sorted(
            glob.glob("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*.*"),
            reverse=True,
        )
        if matches:
            return matches[0]
    else:
        for candidate in ("/usr/local/cuda", "/opt/cuda"):
            if os.path.isdir(candidate):
                return candidate
    return None


def _nvcc_path(cuda_home: str) -> str:
    exe = "nvcc.exe" if _is_windows() else "nvcc"
    return os.path.join(cuda_home, "bin", exe)


def _cuda_lib_dir(cuda_home: str) -> str:
    if _is_windows():
        arch_sub = "arm64" if sysconfig.get_platform().lower() == "win-arm64" else "x64"
        candidate = os.path.join(cuda_home, "lib", arch_sub)
        return candidate
    for sub in ("lib64", "lib"):
        candidate = os.path.join(cuda_home, sub)
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(cuda_home, "lib64")


def _nvcc_arch_flags(cflags: Sequence[str] = ()) -> list[str]:
    if any(
        flag.startswith(("-gencode", "-arch", "--gpu-architecture"))
        for flag in cflags
    ):
        return []
    arch_env = os.environ.get("TP_CUDA_ARCH_LIST")
    if arch_env:
        flags: list[str] = []
        for token in arch_env.replace(",", ";").replace(" ", ";").split(";"):
            token = token.strip()
            if not token:
                continue
            ptx = token.endswith("+PTX")
            if ptx:
                token = token[:-4]
            code = token.replace(".", "")
            if re.fullmatch(r"\d+[a-z]?", code):
                flags.extend(["-gencode", f"arch=compute_{code},code=sm_{code}"])
                if ptx:
                    flags.extend(["-gencode", f"arch=compute_{code},code=compute_{code}"])
        if flags:
            return flags
    try:
        import tensorplay as tp

        if tp.cuda.is_available():
            major, minor = tp.cuda.get_device_capability()
            code = f"{major}{minor}"
            return ["-gencode", f"arch=compute_{code},code=sm_{code}"]
    except Exception:
        pass
    return []


CUDA_HOME: Optional[str] = _find_cuda_home()
ROCM_HOME: Optional[str] = _find_rocm_home()


def _compile_command(
    compiler: str,
    source: str,
    output: str,
    cflags: Sequence[str],
    includes: Sequence[str],
    *,
    cuda_cflags: Sequence[str] = (),
) -> list[str]:
    # Host C++ flags (cflags) never pass raw into device compilers (nvcc/hipcc);
    # device-specific flags travel solely through cuda_cflags.
    device_flags = list(cuda_cflags)

    if _is_device_source(source) and _is_corex_build():
        corex_home = _find_corex_home()
        if not corex_home:
            raise RuntimeError(
                "CoreX SDK not found (set COREX_PATH) while compiling "
                f"device source {source}"
            )
        corex_cc = os.path.join(corex_home, "bin", "clang++")
        corex_inc = os.path.join(corex_home, "include")
        all_includes = list(includes)
        if corex_inc not in all_includes:
            all_includes.append(corex_inc)
        std_flags = [] if _has_std_flag(device_flags) else ["-std=c++20"]
        return [
            corex_cc,
            "-x", "ivcore",
            f"--cuda-path={corex_home}",
            f"--cuda-gpu-arch={_corex_arch()}",
            *std_flags, "-O3", "-fPIC", "-ffp-contract=off",
            "-DUSE_CUDA", "-DUSE_COREX", "-D__ILUVATAR_WORKAROUND__",
            "-DTP_WARP_SIZE=64",
            *[f"-I{path}" for path in all_includes],
            *device_flags,
            "-c", source, "-o", output,
        ]

    if _is_device_source(source) and _is_rocm_build():
        rocm_home = _find_rocm_home()
        if not rocm_home:
            raise RuntimeError(
                "ROCm toolkit not found (set ROCM_HOME or add hipcc to PATH) "
                f"while compiling device source {source}"
            )
        hipcc = _hipcc_path(rocm_home)
        rocm_inc = os.path.join(rocm_home, "include")
        all_includes = list(includes)
        if rocm_inc != "/usr/include" and rocm_inc not in all_includes:
            all_includes.append(rocm_inc)
        std_flags = [] if _has_std_flag(device_flags) else ["-std=c++20"]
        pic_flags = [] if _is_windows() else ["-fPIC"]
        return [
            hipcc,
            *std_flags, "-O3",
            *pic_flags,
            "-D__HIP_PLATFORM_AMD__=1",
            "-DUSE_ROCM=1",
            "-DUSE_CUDA",
            "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
            *_hipcc_arch_flags(device_flags),
            *[f"-I{path}" for path in all_includes],
            *device_flags,
            "-c", source, "-o", output,
        ]

    if _is_device_source(source):
        cuda_home = _find_cuda_home()
        if not cuda_home:
            raise RuntimeError(
                "CUDA toolkit not found (set CUDA_HOME or add nvcc to PATH) "
                f"while compiling device source {source}"
            )
        nvcc = _nvcc_path(cuda_home)
        cuda_inc = os.path.join(cuda_home, "include")
        all_includes = list(includes)
        if cuda_inc != "/usr/include" and cuda_inc not in all_includes:
            all_includes.append(cuda_inc)
        std_flags = [] if _has_std_flag(device_flags) else ["-std=c++20"]
        if _is_windows():
            host_flags = ["--use-local-env", "-Xcompiler", "/MD", "-Xcompiler", "/EHsc"]
        else:
            host_flags = ["-Xcompiler", "-fPIC"]
        return [
            nvcc,
            *std_flags, "-O3",
            *host_flags,
            "-DUSE_CUDA",
            *_nvcc_arch_flags(device_flags),
            *[f"-I{path}" for path in all_includes],
            *device_flags,
            "-c", source, "-o", output,
        ]

    if _is_msvc(compiler):
        extra_inc: list[str] = []
        extra_defs: list[str] = []
        if _is_rocm_build():
            rocm_home = _find_rocm_home()
            if rocm_home:
                rocm_inc = os.path.join(rocm_home, "include")
                if rocm_inc not in includes:
                    extra_inc.append(f"/I{rocm_inc}")
            extra_defs = ["/D__HIP_PLATFORM_AMD__=1", "/DUSE_ROCM=1"]
        std_flags = [] if _has_std_flag(cflags) else ["/std:c++20"]
        return [
            compiler,
            "/nologo",
            *std_flags,
            "/O2",
            "/MD",
            "/EHsc",
            *extra_defs,
            *[f"/I{path}" for path in includes],
            *extra_inc,
            *cflags,
            "/c", source,
            f"/Fo{output}",
        ]

    extra_inc = []
    extra_defs = []
    if _is_corex_build():
        corex_home = _find_corex_home()
        if corex_home:
            corex_inc = os.path.join(corex_home, "include")
            if corex_inc not in includes:
                extra_inc.append(f"-I{corex_inc}")
        extra_defs = ["-DUSE_CUDA", "-DUSE_COREX", "-DTP_WARP_SIZE=64"]
    elif _is_rocm_build():
        rocm_home = _find_rocm_home()
        if rocm_home:
            rocm_inc = os.path.join(rocm_home, "include")
            if rocm_inc != "/usr/include" and rocm_inc not in includes:
                extra_inc.append(f"-I{rocm_inc}")
        extra_defs = ["-D__HIP_PLATFORM_AMD__=1", "-DUSE_ROCM=1"]

    std_flags = [] if _has_std_flag(cflags) else ["-std=c++20"]
    return [
        compiler, *std_flags, "-O2", "-fPIC", "-pthread",
        *extra_defs,
        *[f"-I{path}" for path in includes],
        *extra_inc,
        *cflags,
        "-c", source, "-o", output,
    ]


def _link_command(
    compiler: str,
    objects: Sequence[str],
    output: str,
    ldflags: Sequence[str],
    *,
    with_cuda: bool = False,
) -> list[str]:
    libs = list(library_paths())
    msvc = _is_msvc(compiler)
    extra_libs: list[str] = []

    if _is_corex_build():
        corex_home = _find_corex_home()
        if corex_home:
            lib_dir = _corex_lib_dir(corex_home)
            if lib_dir not in libs:
                libs.append(lib_dir)
            extra_libs.append("cudart.lib" if msvc else "-lcudart")
    elif with_cuda and _is_rocm_build():
        rocm_home = _find_rocm_home()
        if rocm_home:
            lib_dir = _rocm_lib_dir(rocm_home)
            if lib_dir not in libs:
                libs.append(lib_dir)
            extra_libs.append("amdhip64.lib" if msvc else "-lamdhip64")
    elif with_cuda:
        cuda_home = _find_cuda_home()
        if cuda_home:
            lib_dir = _cuda_lib_dir(cuda_home)
            if lib_dir not in libs:
                libs.append(lib_dir)
            extra_libs.append("cudart.lib" if msvc else "-lcudart")

    if msvc:
        return [
            compiler,
            "/nologo",
            "/LD",
            *objects,
            f"/Fe{output}",
            "/link",
            *[f"/LIBPATH:{path}" for path in libs],
            "p10.lib",
            *extra_libs,
            *ldflags,
        ]

    if _is_macos():
        return [
            compiler, "-dynamiclib", "-pthread", *objects, "-o", output,
            *[f"-L{path}" for path in libs],
            "-lp10",
            *extra_libs,
            *[f"-Wl,-rpath,{path}" for path in libs],
            "-Wl,-undefined,dynamic_lookup",
            *ldflags,
        ]

    return [
        compiler, "-shared", "-pthread", *objects, "-o", output,
        *[f"-L{path}" for path in libs],
        "-lp10",
        *extra_libs,
        *[f"-Wl,-rpath,{path}" for path in libs],
        *ldflags,
    ]


def _run(command: list[str], name: str, verbose: bool) -> None:
    if verbose:
        print(" ".join(command), file=sys.stderr)
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"building extension '{name}' failed:\n{' '.join(command)}\n"
            f"{proc.stdout}{proc.stderr}"
        )


def _local_headers(sources: Sequence[str]) -> list[str]:
    """Headers next to the sources: an edit to one of them must rebuild."""
    found = set()
    for directory in {os.path.dirname(path) for path in sources}:
        if not os.path.isdir(directory):
            continue
        for entry in os.listdir(directory):
            if entry.endswith((".h", ".hpp", ".cuh", ".inc")):
                found.add(os.path.join(directory, entry))
    return sorted(found)


def _jobs() -> int:
    value = os.environ.get("MAX_JOBS")
    if value and value.isdigit() and int(value) > 0:
        return int(value)
    return max(1, min(os.cpu_count() or 1, 16))


def _load_shared_library(output: str) -> ctypes.CDLL:
    if _is_windows():
        if hasattr(os, "add_dll_directory"):
            for path in library_paths():
                if os.path.isdir(path):
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(path))
        return ctypes.CDLL(output)
    return ctypes.CDLL(output, mode=ctypes.RTLD_GLOBAL)


def load(
    name: str,
    sources: Sequence[str],
    extra_cflags: Optional[Sequence[str]] = None,
    extra_ldflags: Optional[Sequence[str]] = None,
    extra_include_paths: Optional[Sequence[str]] = None,
    build_directory: Optional[str] = None,
    verbose: bool = False,
    *,
    extra_cuda_cflags: Optional[Sequence[str]] = None,
    with_cuda: Optional[bool] = None,
) -> ctypes.CDLL:
    """Compile ``sources`` into a shared library and load it.

    Each source compiles to its own cached object, in parallel (up to
    ``$MAX_JOBS`` at a time); an object is rebuilt only when its source, a
    header next to the sources, the flags or the compiler change.  Loading
    runs its static initializers, so kernels, allocators and hooks it
    registers are live when this returns.  Loading the same build twice
    returns the already-loaded library.

    Args:
        name: Base name of the library file.
        sources: C++ / CUDA / HIP source paths.
        extra_cflags / extra_ldflags: Additional compiler and linker flags.
        extra_include_paths: Header directories searched before the runtime's.
        build_directory: Where the library is written; defaults to
            ``$TENSORPLAY_EXTENSIONS_DIR`` or a user cache directory.
        verbose: Echo the compile and link commands.
        extra_cuda_cflags: Optional flags applied specifically to ``.cu`` /
            ``.hip`` device sources.
        with_cuda: Force linking the GPU runtime library; defaults to
            auto-detection based on source extensions.
    """
    if not name.isidentifier():
        raise ValueError(f"extension name must be an identifier, got {name!r}")
    if not sources:
        raise ValueError("load() needs at least one source file")
    sources = [os.path.abspath(path) for path in sources]
    cflags = list(extra_cflags or ())
    cuda_cflags = list(extra_cuda_cflags or ())
    ldflags = list(extra_ldflags or ())
    includes = [os.path.abspath(p) for p in (extra_include_paths or ())] + include_paths()
    compiler = _compiler()

    # A rebuilt runtime may change the layouts the extension was compiled
    # against, so the runtime library's identity is part of every key.
    runtime = []
    runtime_lib = _runtime_lib_filename()
    for path in library_paths():
        candidates = [os.path.join(path, runtime_lib)]
        if _is_windows():
            candidates.append(os.path.join(path, "p10.dll"))
        for candidate in candidates:
            if os.path.exists(candidate):
                stat = os.stat(candidate)
                runtime.append((candidate, stat.st_size, stat.st_mtime_ns))

    has_cuda_sources = (
        bool(with_cuda)
        if with_cuda is not None
        else any(_is_device_source(path) for path in sources)
    )
    is_corex = _is_corex_build()
    is_rocm = _is_rocm_build()
    cuda_home = _find_cuda_home() if (has_cuda_sources and not is_corex and not is_rocm) else None
    rocm_home = _find_rocm_home() if is_rocm else None
    corex_home = _find_corex_home() if is_corex else None
    device_arch_env = (
        os.environ.get("TP_CUDA_ARCH_LIST"),
        os.environ.get("TP_ROCM_ARCH"),
        os.environ.get("ROCM_ARCH"),
        os.environ.get("GPU_TARGETS"),
        os.environ.get("TP_COREX_DEVICE_ARCH"),
    )
    if any(_is_device_source(path) for path in sources):
        if is_corex:
            resolved_arch_flags: list[str] = [_corex_arch()]
        elif is_rocm:
            resolved_arch_flags = _hipcc_arch_flags(cuda_cflags)
        else:
            resolved_arch_flags = _nvcc_arch_flags(cuda_cflags)
    else:
        resolved_arch_flags = []

    common = hashlib.sha256()
    common.update(
        repr((
            sys.platform,
            compiler,
            cflags,
            cuda_cflags,
            includes,
            sys.version,
            runtime,
            is_corex,
            is_rocm,
            cuda_home,
            rocm_home,
            corex_home,
            device_arch_env,
            resolved_arch_flags,
        )).encode()
    )
    for header in _local_headers(sources):
        with open(header, "rb") as handle:
            common.update(header.encode())
            common.update(handle.read())

    def object_key(path: str) -> str:
        digest = common.copy()
        with open(path, "rb") as handle:
            digest.update(path.encode())
            digest.update(handle.read())
        return digest.hexdigest()[:16]

    object_keys = [object_key(path) for path in sources]
    final = hashlib.sha256()
    final.update(
        repr((
            object_keys,
            ldflags,
            has_cuda_sources,
            cuda_home,
            rocm_home,
            corex_home,
        )).encode()
    )
    key = final.hexdigest()[:16]

    directory = build_directory or os.path.join(_default_build_root(), name)
    os.makedirs(directory, exist_ok=True)
    lib_prefix = _shared_lib_prefix()
    lib_ext = _shared_lib_ext()
    obj_ext = _object_ext()
    output = os.path.join(directory, f"{lib_prefix}{name}_{key}{lib_ext}")

    with _LOCK:
        if output in _LOADED:
            return _LOADED[output]
        if not os.path.exists(output):
            objects = []
            pending = []
            for path, okey in zip(sources, object_keys):
                stem = os.path.splitext(os.path.basename(path))[0]
                obj = os.path.join(directory, f"{stem}_{okey}{obj_ext}")
                objects.append(obj)
                if not os.path.exists(obj):
                    pending.append((path, obj))

            # Each object is written under a temporary name and renamed, so
            # a concurrent loader never sees a half-written file.
            def compile_one(item):
                path, obj = item
                fd, partial = tempfile.mkstemp(prefix=".obj_", suffix=obj_ext, dir=directory)
                os.close(fd)
                try:
                    _run(
                        _compile_command(
                            compiler,
                            path,
                            partial,
                            cflags,
                            includes,
                            cuda_cflags=cuda_cflags,
                        ),
                        name,
                        verbose,
                    )
                    os.replace(partial, obj)
                finally:
                    if os.path.exists(partial):
                        os.unlink(partial)

            if pending:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(_jobs(), len(pending))) as pool:
                    for future in [pool.submit(compile_one, item) for item in pending]:
                        future.result()

            fd, partial = tempfile.mkstemp(prefix=f".{name}_", suffix=lib_ext, dir=directory)
            os.close(fd)
            try:
                _run(
                    _link_command(
                        compiler, objects, partial, ldflags, with_cuda=has_cuda_sources
                    ),
                    name,
                    verbose,
                )
                os.replace(partial, output)
            finally:
                if os.path.exists(partial):
                    os.unlink(partial)
        library = _load_shared_library(output)
        _LOADED[output] = library
        return library


def load_inline(
    name: str,
    cpp_sources: Sequence[str] | str,
    cuda_sources: Optional[Sequence[str] | str] = None,
    **kwargs,
) -> ctypes.CDLL:
    """:func:`load` for sources given as strings.

    The text is written into the build directory under a name derived from
    its content, so unchanged text reuses the cached build.
    """
    if isinstance(cpp_sources, str):
        texts = [cpp_sources] if cpp_sources else []
    else:
        texts = [t for t in cpp_sources if t]
    directory = kwargs.get("build_directory") or os.path.join(_default_build_root(), name)
    os.makedirs(directory, exist_ok=True)
    paths = []
    for index, text in enumerate(texts):
        stem = hashlib.sha256(text.encode()).hexdigest()[:16]
        path = os.path.join(directory, f"{name}_{index}_{stem}.cpp")
        if not os.path.exists(path):
            with open(path, "w") as handle:
                handle.write(text)
        paths.append(path)
    if cuda_sources:
        dev_texts = [cuda_sources] if isinstance(cuda_sources, str) else list(cuda_sources)
        for index, text in enumerate(dev_texts):
            stem = hashlib.sha256(text.encode()).hexdigest()[:16]
            path = os.path.join(directory, f"{name}_dev_{index}_{stem}.cu")
            if not os.path.exists(path):
                with open(path, "w") as handle:
                    handle.write(text)
            paths.append(path)
    kwargs.setdefault("build_directory", directory)
    return load(name, paths, **kwargs)
