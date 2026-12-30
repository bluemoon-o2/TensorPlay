#!/usr/bin/env python3
"""Overlay checked-out pure-Python `tensorplay/` sources onto an installed wheel.

In CI, docs builds install a prebuilt nightly CPU wheel to obtain compiled C++
extensions (`_C/*.so`, `lib/*.so`) and generated build metadata (`version.py`).
Without overlaying the checked-out pure-Python files, PRs that add or update
Python APIs or docstrings would lag behind until the next nightly wheel.

This script:
1. Preserves all compiled binaries, headers, `_C/`, `lib/`, `include/`, and
   `version.py` from the installed wheel.
2. Copies all checked-out pure-Python `.py` files from `<repo>/tensorplay/` onto
   the installed `tensorplay` package directory (and removes stale `.py` files
   that were deleted in the checkout, plus stale `__pycache__` bytecode).
3. Verifies `import tensorplay`, `import tensorplay._C`, `import tensorplay._docs`,
   and core submodules in a fresh Python subprocess. If a specific overlaid file
   hits `_C` binary ABI skew (importing a C++ symbol added after the nightly
   wheel was built), ONLY that file is reverted to the wheel's compatible copy
   with a warning; genuine Python syntax or non-ABI errors fail loudly.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

PRESERVE_TOP_DIRS = frozenset({"_C", "lib", "include"})
PRESERVE_REL_FILES = frozenset({"version.py", "functional.pyi"})
BINARY_SUFFIXES = (".so", ".pyd", ".dylib", ".dll", ".a")
OVERLAY_SUFFIXES = frozenset(
    {".py", ".toml", ".jinja", ".hpp", ".h", ".json", ".yaml", ".yml", ".txt", ".typed"}
)

SMOKE_IMPORTS = (
    "tensorplay",
    "tensorplay._C",
    "tensorplay._docs",
    "tensorplay.accelerator",
    "tensorplay.accelerator.memory",
    "tensorplay.accelerator.random",
    "tensorplay.accelerator.graphs",
    "tensorplay.nn",
    "tensorplay.optim",
    "tensorplay.autograd",
    "tensorplay.compiler",
    "tensorplay.export",
    "tensorplay.graph",
    "tensorplay.serve",
    "tensorplay.linalg",
    "tensorplay.fft",
    "tensorplay.special",
    "tensorplay.sparse",
    "tensorplay.distributions",
    "tensorplay.distributed",
)


def _is_preserved(rel: Path) -> bool:
    if not rel.parts:
        return True
    if rel.parts[0] in PRESERVE_TOP_DIRS:
        return True
    if rel.as_posix() in PRESERVE_REL_FILES:
        return True
    name = rel.name
    if any(name.endswith(sfx) or f"{sfx}." in name for sfx in BINARY_SUFFIXES):
        return True
    return False


def _is_same_dir(entry: str, target_dir: Path) -> bool:
    try:
        path = Path.cwd() if entry == "" else Path(entry)
        return path.resolve() == target_dir
    except OSError:
        return False


def _find_installed_pkg(src_pkg: Path | None = None) -> Path:
    exclude_dir = src_pkg.resolve().parent if src_pkg is not None else None
    orig_sys_path = list(sys.path)
    try:
        if exclude_dir is not None:
            sys.path[:] = [p for p in orig_sys_path if not _is_same_dir(p, exclude_dir)]
        spec = importlib.util.find_spec("tensorplay")
        if spec is None and exclude_dir is not None:
            sys.path[:] = orig_sys_path
            spec = importlib.util.find_spec("tensorplay")
    finally:
        sys.path[:] = orig_sys_path
    if spec is None or not spec.origin:
        raise RuntimeError(
            "Could not locate an installed 'tensorplay' package. "
            "Install the wheel before running overlay_python_sources.py."
        )
    return Path(spec.origin).resolve().parent


def _clear_pycache(root: Path) -> None:
    for cache_dir in list(root.rglob("__pycache__")):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)


def _is_c_abi_skew(stderr: str) -> bool:
    """Return True only when the traceback indicates a missing C++ _C symbol."""
    lines = [ln.strip() for ln in stderr.strip().splitlines() if ln.strip()]
    if not lines:
        return False
    last = lines[-1]
    if not (last.startswith("ImportError:") or last.startswith("AttributeError:")):
        return False
    return (
        "tensorplay._C" in last
        or "._C" in last
        or "_C/" in last
        or ".so" in last
        or "tensorplay._C" in stderr
    )


def _run_smoke_imports(
    target_pkg: Path,
    python_exe: str,
    *,
    src_pkg: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    target_pkg = target_pkg.resolve()
    parent_dir = str(target_pkg.parent)
    exclude_dirs: set[str] = set()
    repo_root = Path(__file__).resolve().parents[2]
    for candidate in (repo_root, src_pkg.resolve().parent if src_pkg is not None else None):
        if candidate is not None and candidate != target_pkg.parent:
            exclude_dirs.add(str(candidate))

    # Avoid repo-root shadowing: `python -c` prepends `""` (cwd) ahead of
    # PYTHONPATH, which would otherwise import the unbuilt checkout's
    # `<repo>/tensorplay/` instead of the overlaid wheel in site-packages.
    code = (
        "import importlib, os, sys\n"
        "from pathlib import Path\n"
        f"target_pkg = Path({str(target_pkg)!r})\n"
        "target_parent = str(target_pkg.parent)\n"
        f"exclude_dirs = {sorted(exclude_dirs)!r}\n"
        "def _is_excluded(entry: str) -> bool:\n"
        "    if entry == '':\n"
        "        return True\n"
        "    try:\n"
        "        return str(Path(entry).resolve()) in exclude_dirs\n"
        "    except OSError:\n"
        "        return False\n"
        "sys.path[:] = [target_parent] + [\n"
        "    p for p in sys.path if p != target_parent and not _is_excluded(p)\n"
        "]\n"
        "os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')\n"
        f"mods = {SMOKE_IMPORTS!r}\n"
        "for m in mods:\n"
        "    importlib.import_module(m)\n"
        "import tensorplay as tp\n"
        "loaded_dir = Path(tp.__file__).resolve().parent\n"
        "if loaded_dir != target_pkg:\n"
        "    raise RuntimeError(\n"
        "        f'Imported tensorplay from unexpected location {loaded_dir} '\n"
        "        f'(expected {target_pkg}).'\n"
        "    )\n"
        "# Exercise basic CPU tensor + autograd + nn.Module construction so\n"
        "# runtime _C ABI skew (e.g. new C++ hooks called inside __init__) is\n"
        "# caught immediately rather than later during doctests.\n"
        "x = tp.randn(2, 3, requires_grad=True)\n"
        "y = tp.nn.Linear(3, 2)(x).sum()\n"
        "y.backward()\n"
        "assert x.grad is not None\n"
        "print('Verified import & CPU smoke:', tp.__file__, getattr(tp, '__version__', 'unknown'))\n"
    )
    env = os.environ.copy()
    existing_entries = [
        p
        for p in env.get("PYTHONPATH", "").split(os.pathsep)
        if p and not any(_is_same_dir(p, Path(ex)) for ex in exclude_dirs)
    ]
    env["PYTHONPATH"] = os.pathsep.join([parent_dir, *[p for p in existing_entries if p != parent_dir]])
    return subprocess.run(
        [python_exe, "-c", code],
        cwd=tempfile.gettempdir(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def overlay_sources(
    src_pkg: Path,
    target_pkg: Path,
    *,
    dry_run: bool = False,
    skip_verify: bool = False,
    max_reverts: int = 20,
    python_exe: str = sys.executable,
) -> dict[str, object]:
    src_pkg = src_pkg.resolve()
    target_pkg = target_pkg.resolve()

    if not (src_pkg / "__init__.py").is_file():
        raise RuntimeError(f"Source directory is not a Python package: {src_pkg}")
    if not (target_pkg / "__init__.py").is_file():
        raise RuntimeError(f"Target directory is not an installed tensorplay package: {target_pkg}")

    if src_pkg == target_pkg:
        print(f"Editable/in-tree install detected ({target_pkg}); no overlay needed.")
        return {"copied": 0, "removed": 0, "reverted": []}

    # Collect overlay plan (pure-Python .py sources plus package data assets
    # such as .toml manifests, .jinja templates, and .hpp codegen headers).
    to_copy: list[Path] = []
    for p in sorted(src_pkg.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix not in OVERLAY_SUFFIXES:
            continue
        rel = p.relative_to(src_pkg)
        if _is_preserved(rel):
            continue
        to_copy.append(rel)

    src_set = set(to_copy)
    to_remove: list[Path] = []
    for p in sorted(target_pkg.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(target_pkg)
        if _is_preserved(rel):
            continue
        if rel not in src_set:
            to_remove.append(rel)

    if dry_run:
        print(
            f"[dry-run] Would overlay {len(to_copy)} source/data files from {src_pkg} -> {target_pkg} "
            f"and remove {len(to_remove)} stale .py files."
        )
        return {"copied": len(to_copy), "removed": len(to_remove), "reverted": []}

    with tempfile.TemporaryDirectory(prefix="tp-overlay-backup-") as backup_tmp:
        backup_dir = Path(backup_tmp)
        # Back up original wheel .py files so we can selectively revert any file
        # that imports a brand-new _C symbol not yet in the nightly wheel.
        for p in target_pkg.rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(target_pkg)
            if _is_preserved(rel):
                continue
            dst = backup_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

        for rel in to_remove:
            (target_pkg / rel).unlink(missing_ok=True)

        for rel in to_copy:
            dst = target_pkg / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_pkg / rel, dst)

        _clear_pycache(target_pkg)
        py_count = sum(1 for rel in to_copy if rel.suffix == ".py")
        data_count = len(to_copy) - py_count
        print(
            f"Overlaid {py_count} pure-Python files and {data_count} package data files "
            f"from {src_pkg} -> {target_pkg} "
            f"(removed {len(to_remove)} stale .py files; preserved _C/, lib/, include/, version.py)."
        )

        reverted: list[str] = []
        if not skip_verify:
            file_re = re.compile(r'File "(' + re.escape(str(target_pkg)) + r'/[^"]+\.py)"')
            for attempt in range(1, max_reverts + 1):
                res = _run_smoke_imports(target_pkg, python_exe, src_pkg=src_pkg)
                if res.returncode == 0:
                    print(res.stdout.strip())
                    if reverted:
                        print(
                            f"::warning::Kept wheel-compatible copy for {len(reverted)} file(s) "
                            f"due to nightly _C ABI skew: {', '.join(reverted)}"
                        )
                    break

                tb = res.stderr
                if not _is_c_abi_skew(tb):
                    print(tb, file=sys.stderr)
                    raise RuntimeError(
                        "Smoke import failed after pure-Python overlay (not _C ABI skew)."
                    )

                matches = file_re.findall(tb)
                if not matches:
                    print(tb, file=sys.stderr)
                    raise RuntimeError("Could not identify offending module in _C ABI skew traceback.")

                offending = Path(matches[-1]).relative_to(target_pkg)
                offending_posix = offending.as_posix()
                backup_file = backup_dir / offending
                if offending_posix in reverted or not backup_file.is_file():
                    print(tb, file=sys.stderr)
                    raise RuntimeError(
                        f"Cannot recover from _C ABI skew in {offending_posix} "
                        f"(already reverted or no wheel backup)."
                    )

                shutil.copy2(backup_file, target_pkg / offending)
                _clear_pycache((target_pkg / offending).parent)
                reverted.append(offending_posix)
                last_line = tb.strip().splitlines()[-1]
                print(
                    f"[attempt {attempt}] Detected _C ABI skew in {offending_posix}; "
                    f"reverted to wheel copy ({last_line})"
                )
            else:
                raise RuntimeError(
                    f"Exceeded max_reverts ({max_reverts}) while resolving _C ABI skew: {reverted}"
                )

    return {"copied": len(to_copy), "removed": len(to_remove), "reverted": reverted}


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=repo_root / "tensorplay",
        help="Checked-out tensorplay/ Python source directory.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Installed tensorplay package directory (auto-detected if omitted).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print actions without modifying files.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip post-overlay smoke imports.")
    args = parser.parse_args()

    target = args.target if args.target is not None else _find_installed_pkg(args.src)
    overlay_sources(args.src, target, dry_run=args.dry_run, skip_verify=args.skip_verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
