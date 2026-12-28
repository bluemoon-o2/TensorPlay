#!/usr/bin/env python3
# Build-time source translation for the AMD GPU backend.
#
# Stages the requested source subtrees into the build tree, rewrites CUDA
# runtime/library calls to their HIP equivalents (textual API-name and
# include-path substitution; semantics are unchanged), and records the
# result under renamed paths (cuda/CUDA -> hip/HIP, .cu -> .hip) so both
# toolchains can compile the same kernel sources side by side.

import argparse
import fnmatch
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# The source-translation module ships as a standalone vendored package
# directly under third_party/ (see .gitignore for the tracking carve-out).
sys.path.insert(0, str(REPO_ROOT / "third_party"))

STAGE_GLOBS = ["*.h", "*.hpp", "*.cuh", "*.cpp", "*.cc", "*.cu", "*.in"]

# Post-translation include fixes for headers the mapping table leaves in
# CUDA spelling even though the compatibility packages live elsewhere.
# The tensorpipe entry reverts a mapping-table invention: the vendored
# tensorpipe ships no HIP-spelled header, and the include is macro-guarded
# anyway, so the original spelling must survive the translation.
INCLUDE_FIXES = {
    "#include <cudnn.h>": '#include "tp_amd_compat/cudnn_stub.h"',
    "#include <cudnn_frontend.h>": '#include "tp_amd_compat/cudnn_frontend_disabled.h"',
    "#include <cuda_fp8.h>": '#include "tp_amd_compat/cuda_fp8_stub.h"',
    "#include <cusolverDn.h>": "#include <hipsolver/hipsolver.h>",
    # The sparse solver API ships in the same compatibility package and is
    # declared by the same umbrella header.
    "#include <cusolverSp.h>": "#include <hipsolver/hipsolver.h>",
    # The math-constants header has a HIP counterpart; the one constant taken
    # from it here is spelled out in SYMBOL_FIXES below.
    "#include <math_constants.h>": "#include <hip/hip_math_constants.h>",
    "#include <tensorpipe/tensorpipe_hip.h>": "#include <tensorpipe/tensorpipe_cuda.h>",
    # The device-standard functors (equal_to, less, ...) resolve through the
    # thrust compatibility layer on the AMD side; the CUDA device-standard
    # headers have no HIP-spelled equivalent to map onto.
    "#include <cuda/std/functional>": "#include <thrust/functional.h>",
    # The collectives wrapper re-exports the cub namespace over hipCUB on the
    # AMD side, so per-feature cub headers map onto the hipCUB umbrella;
    # the AMD toolchain ships no cub/ header directory of its own.
    "#include <cub/device/device_scan.cuh>": "#include <hipcub/hipcub.hpp>",
    # The HIP staging copies the loops header to hip/HIPLoops.cuh; the
    # hipifier drops this include when file ordering puts the target
    # after the includer, so the mapping is pinned here.
    '#include "CUDALoops.cuh"': '#include "HIPLoops.cuh"',
}

# Symbols the mapping table lacks for the solver compatibility layer.
SYMBOL_FIXES = {
    "cusolverStatus_t": "hipsolverStatus_t",
    "CUSOLVER_STATUS_SUCCESS": "HIPSOLVER_STATUS_SUCCESS",
    "cuFloatComplex": "hipFloatComplex",
    "cuDoubleComplex": "hipDoubleComplex",
    "cuConj": "hipConj",
    # The sparse solver handle and the sparse QR solve: the mapping table
    # carries no cusolverSp entries, but hipSOLVER declares each of these
    # with the same arguments in hipsolver-sparse.h.
    "cusolverSpHandle_t": "hipsolverSpHandle_t",
    "cusolverSpCreate": "hipsolverSpCreate",
    "cusolverSpDestroy": "hipsolverSpDestroy",
    "cusolverSpSetStream": "hipsolverSpSetStream",
    "cusolverSpScsrlsvqr": "hipsolverSpScsrlsvqr",
    "cusolverSpDcsrlsvqr": "hipsolverSpDcsrlsvqr",
    "cusolverSpCcsrlsvqr": "hipsolverSpCcsrlsvqr",
    "cusolverSpZcsrlsvqr": "hipsolverSpZcsrlsvqr",
    # The layout-order attribute of the int8 matmul: the mapping table carries
    # the rest of the cuBLASLt matrix-layout API but not these.
    "cublasLtOrder_t": "hipblasLtOrder_t",
    "CUBLASLT_ORDER_ROW": "HIPBLASLT_ORDER_ROW",
    "CUBLASLT_MATRIX_LAYOUT_ORDER": "HIPBLASLT_MATRIX_LAYOUT_ORDER",
    # hip_math_constants.h has no infinity; this is how math_constants.h
    # itself defines it.
    "CUDART_INF_F": "__int_as_float(0x7f800000U)",
    # Device-standard functors live in the thrust namespace on the AMD side
    # (paired with the include fix above); HIP has no cuda/std namespace.
    "cuda::std::": "thrust::",
}

# The primitives wrapper (backend/cuda/GPUPrimitives.cuh) owns the backend
# switch and re-exports the collectives under one namespace, so every
# mapping-table entry carrying the `cub` spelling must survive translation
# unchanged; the wrapper resolves it on the HIP side via a namespace alias.
# The list is derived from the table itself so new entries are picked up.
def _passthrough_keys(hipify_python) -> tuple:
    return tuple(
        key for key in hipify_python.PYTORCH_MAP
        if key == "cub::" or key.startswith("cub/") or key.startswith("cub::")
    )

TEXT_SUFFIXES = {".h", ".hpp", ".cuh", ".cpp", ".cc", ".hip", ".cu"}


def write_compat_shim(staging: Path) -> None:
    # The DNN compatibility header maps the descriptor-style calls in the
    # staged sources onto the AMD DNN library; it carries the whole mapping so
    # the kernel files themselves need no edits.  The frontend-disable stub
    # keeps the __has_include guard in ConvKernels on the legacy path (the
    # backend graph API is C-only here; the C++ builder layer is not shipped).
    shim_dir = staging / "p10" / "include" / "tp_amd_compat"
    shim_dir.mkdir(parents=True, exist_ok=True)
    compat = (Path(__file__).resolve().parent / "cudnn_compat.h").read_text()
    (shim_dir / "cudnn_stub.h").write_text(compat)
    fp8_compat = (Path(__file__).resolve().parent / "cuda_fp8_compat.h").read_text()
    (shim_dir / "cuda_fp8_stub.h").write_text(fp8_compat)
    (shim_dir / "cudnn_frontend_disabled.h").write_text(
        "// Marker header staged in place of the C++ DNN frontend builder\n"
        "// layer; its presence tells the guarded code to stay on the\n"
        "// descriptor-based path.\n"
        "#pragma once\n"
    )


def _is_compat(path: Path) -> bool:
    # The compatibility headers ship CUDA-spelled names on purpose; none of
    # the textual passes may touch them (the main translation pass already
    # ignores this directory).
    return "tp_amd_compat" in path.parts


def fix_includes(staging: Path) -> None:
    for path in staging.rglob("*"):
        if path.suffix not in TEXT_SUFFIXES or not path.is_file() or _is_compat(path):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        fixed = text
        for old, new in INCLUDE_FIXES.items():
            fixed = fixed.replace(old, new)
        for old, new in SYMBOL_FIXES.items():
            fixed = fixed.replace(old, new)
        if fixed != text:
            path.write_text(fixed)


def rewrite_leftovers(staging: Path) -> None:
    # The translation writes renamed copies (hip/HIP*, .hip) next to the
    # originals.  TUs that keep compiling from the original tree still
    # resolve the original header names, so every staged file that did not
    # get a renamed copy gets the same textual rewrite in place.  This keeps
    # both lookup orders (original name and renamed name) on HIP semantics.
    # Prepend the vendored translation module search path so the in-place
    # pass can reuse the same mapping tables.
    sys.path.insert(0, str(REPO_ROOT / "third_party"))
    from hipify import hipify_python as hp

    for path in staging.rglob("*"):
        if path.suffix not in TEXT_SUFFIXES or not path.is_file() or _is_compat(path):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        if text.startswith(hp.HIPIFY_C_BREADCRUMB):
            continue  # already a renamed translation product
        fixed = hp.RE_PYTORCH_PREPROCESSOR.sub(
            lambda m: hp.PYTORCH_MAP[m.group(0)], text)
        for old, new in INCLUDE_FIXES.items():
            fixed = fixed.replace(old, new)
        for old, new in SYMBOL_FIXES.items():
            fixed = fixed.replace(old, new)
        if fixed != text:
            path.write_text(fixed)


_INCLUDE_RE = re.compile(r'(#\s*include\s*)(["<])([^">]+)([">])')


def _staged_index(staging: Path) -> set:
    # All file paths inside the staging tree (staging-root relative).  The
    # include rewrite check below matches candidates by path suffix so a
    # bare "Half.h" resolves against staged "p10/include/Half.h".
    return {
        p.relative_to(staging).as_posix()
        for p in staging.rglob("*")
        if p.is_file()
    }


def _unrenamed_candidates(target: str):
    # Reverse of the translation rename rules.  Candidates are tagged with
    # the check each needs:
    #   "strip"  – "_hip"/"_HIP" removed from an otherwise-unchanged stem;
    #              resolves next to the includer or via any -I root.
    #   "stem"   – cuda/CUDA spelling restored inside the stem; the original
    #              must be staged under the public include root so the
    #              reverted name is guaranteed to resolve.
    # System includes (<hip/hip_fp16.h> etc.) have no staged original and
    # keep their translated spelling either way.
    fname = target.rsplit("/", 1)[-1]
    stem, dot, ext = fname.rpartition(".")
    if not stem:
        return
    head = target[: len(target) - len(fname)]
    for suffix in ("_hip", "_HIP"):
        if stem.endswith(suffix):
            yield (head + stem[: -len(suffix)] + dot + ext, "strip")
    for old, new in (("HIP", "CUDA"), ("hip", "cuda")):
        if old in stem:
            yield (head + stem.replace(old, new) + dot + ext, "stem")


def canonicalize_includes(staging: Path) -> None:
    # The translation writes renamed copies next to the originals and
    # rewrites every include that referenced them.  Both spellings resolve
    # inside the staging tree, so one TU can pull the same header twice
    # (once under each name) and hit a duplicate-definition error.  Point
    # every include back at the original-name copy whenever that copy is
    # staged; includes with no staged original keep their translated
    # spelling (ROCm system headers).
    index = _staged_index(staging)
    for path in staging.rglob("*"):
        if path.suffix not in TEXT_SUFFIXES or not path.is_file() or _is_compat(path):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        changed = False

        def _repl(m: "re.Match") -> str:
            nonlocal changed
            prefix, lead, target, trail = m.groups()
            for cand, kind in _unrenamed_candidates(target):
                if kind == "stem":
                    # The reverted name must resolve to the staged copy of
                    # the public header, not to an untranslatable original
                    # somewhere else on the include path.
                    base = cand.rsplit("/", 1)[-1]
                    hit = ("p10/include/" + base) in index
                else:
                    probe = cand
                    while probe.startswith("../"):
                        probe = probe[3:]
                    hit = any(
                        entry == probe or entry.endswith("/" + probe)
                        for entry in index
                    )
                if hit:
                    changed = True
                    return f"{prefix}{lead}{cand}{trail}"
            return m.group(0)

        fixed = _INCLUDE_RE.sub(_repl, text)
        if changed:
            path.write_text(fixed)


_STAMP_FILENAME = ".tp_staging_stamp.json"


def _compute_source_fingerprint(
    subdirs: list[str], ignore_patterns: list[str]
) -> str:
    """Compute a fast stat fingerprint over staged source inputs and shim files."""
    h = hashlib.sha256()
    script_dir = Path(__file__).resolve().parent
    for tool_file in (
        Path(__file__).resolve(),
        script_dir / "cudnn_compat.h",
        script_dir / "cuda_fp8_compat.h",
    ):
        if tool_file.is_file():
            st = tool_file.stat()
            h.update(f"T:{tool_file.name}:{st.st_mtime_ns}:{st.st_size}\n".encode())
    h.update(f"SUBS:{','.join(subdirs)}|IGN:{','.join(ignore_patterns)}\n".encode())

    def _ignored(name: str) -> bool:
        return any(fnmatch.fnmatch(name, pat) for pat in ignore_patterns)

    entries: list[str] = []
    for sub in subdirs:
        root = REPO_ROOT / sub
        if not root.exists():
            continue
        stack = [root]
        while stack:
            cur = stack.pop()
            for child in cur.iterdir():
                if _ignored(child.name):
                    continue
                if child.is_dir():
                    stack.append(child)
                elif child.is_file():
                    st = child.stat()
                    rel = child.relative_to(REPO_ROOT).as_posix()
                    entries.append(f"{rel}:{st.st_mtime_ns}:{st.st_size}")
    entries.sort()
    h.update("\n".join(entries).encode())
    return h.hexdigest()


def _sync_incremental(src_root: Path, dst_root: Path) -> tuple[int, int, int]:
    """Synchronize staged files from src_root into dst_root by byte diff.

    Preserves mtimes on unchanged files so Ninja skips recompiling translation
    units whose hipified content did not change across CMake reconfigures,
    while removing stale files that no longer exist in the current source tree.
    """
    dst_root.mkdir(parents=True, exist_ok=True)
    produced: set[str] = set()
    written = 0
    unchanged = 0
    removed = 0

    for src_path in src_root.rglob("*"):
        if not src_path.is_file():
            continue
        rel = src_path.relative_to(src_root)
        produced.add(rel.as_posix())
        dst_path = dst_root / rel
        new_bytes = src_path.read_bytes()
        if dst_path.is_file():
            try:
                if dst_path.read_bytes() == new_bytes:
                    unchanged += 1
                    continue
            except OSError:
                pass
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(new_bytes)
        written += 1

    # Remove stale files no longer present in the new staged tree.
    for dst_path in list(dst_root.rglob("*")):
        if not dst_path.is_file():
            continue
        if dst_path.name == _STAMP_FILENAME and dst_path.parent == dst_root:
            continue
        rel_posix = dst_path.relative_to(dst_root).as_posix()
        if rel_posix not in produced:
            dst_path.unlink()
            removed += 1

    # Prune empty directories bottom-up.
    for dst_dir in sorted(
        (p for p in dst_root.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        try:
            dst_dir.rmdir()
        except OSError:
            pass

    return written, unchanged, removed


def _stage_and_translate(
    work_dir: Path, subdirs: list[str], ignore_patterns: list[str]
) -> None:
    ignore = shutil.ignore_patterns(*ignore_patterns) if ignore_patterns else None
    for sub in subdirs:
        src = REPO_ROOT / sub
        dst = work_dir / sub
        shutil.copytree(src, dst, ignore=ignore)

    write_compat_shim(work_dir)

    from hipify import hipify_python

    for key in _passthrough_keys(hipify_python):
        hipify_python.PYTORCH_MAP[key] = key

    hipify_python.hipify(
        project_directory=str(work_dir),
        output_directory=str(work_dir),
        includes=STAGE_GLOBS,
        ignores=["*/tp_amd_compat/*"],
        show_progress=False,
        hip_clang_launch=True,
        is_pytorch_extension=True,
        header_include_dirs=["p10/include"],
    )

    fix_includes(work_dir)
    rewrite_leftovers(work_dir)
    canonicalize_includes(work_dir)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage and translate GPU kernel sources for HIP/DCU backends"
    )
    ap.add_argument("--output-dir", required=True, help="staging root in the build tree")
    ap.add_argument(
        "--subdir",
        action="append",
        required=True,
        help="repo-relative source directory to stage (repeatable)",
    )
    ap.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="directory name to exclude from staging (repeatable)",
    )
    ap.add_argument(
        "--incremental",
        action="store_true",
        help="write staged files only when content bytes differ, preserving mtimes",
    )
    args = ap.parse_args()

    staging = Path(args.output_dir).resolve()
    if args.incremental:
        stamp_path = staging / _STAMP_FILENAME
        fingerprint = _compute_source_fingerprint(args.subdir, args.ignore)
        if stamp_path.is_file():
            try:
                old = json.loads(stamp_path.read_text(encoding="utf-8"))
                if old.get("fingerprint") == fingerprint:
                    print("Incremental HIP staging: 0 updated (inputs unchanged, fast skip)")
                    return
            except (OSError, ValueError, TypeError):
                pass
        staging.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(
            tempfile.mkdtemp(prefix=f".{staging.name}.tmp.", dir=str(staging.parent))
        )
        try:
            _stage_and_translate(tmp_dir, args.subdir, args.ignore)
            written, unchanged, removed = _sync_incremental(tmp_dir, staging)
            stamp_path.write_text(
                json.dumps({"fingerprint": fingerprint}), encoding="utf-8"
            )
            print(
                f"Incremental HIP staging: {written} updated, "
                f"{unchanged} unchanged, {removed} removed"
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        # Rebuild the staging root from scratch: a narrowed subdir set must not
        # leave previous-run copies behind, or the build can silently pick up a
        # stale translation that no longer matches the current sources.
        if staging.exists():
            shutil.rmtree(staging)
        _stage_and_translate(staging, args.subdir, args.ignore)


if __name__ == "__main__":
    main()
