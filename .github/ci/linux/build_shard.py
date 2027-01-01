#!/usr/bin/env python3
"""Compile one shard of the Linux CUDA wheel objects into the shared sccache.

A full six-architecture cu132 Linux build compiles ~950 translation units
including the fused-attention leaves.  On a cold cache, a single 4-core
GitHub-hosted ubuntu-24.04 job can approach the six-hour limit, so the release
pipeline splits the project's compiler object targets round-robin across six
parallel prewarm jobs when running on GitHub-hosted runners.  Every shard
configures the exact same wheel build (including BLAS paths so sccache keys
match 1:1), compiles its slice into sccache, and exits; the subsequent wheel
build lanes reuse the cached objects and only link and package.

Usage: build_shard.py <index>/<count>
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

TARGETS_PER_INVOCATION = 40


def configure_blas_env() -> None:
    """Match build_wheel.py's BLAS env so CMake flags and sccache keys align."""
    if os.environ.get("GPU_ARCH_TYPE", "") == "rocm":
        return
    if platform.machine() == "x86_64":
        mkl_root = Path(os.environ.get("TP_MKL_ROOT", "/opt/intel"))
        if (mkl_root / "include").is_dir():
            os.environ["CMAKE_INCLUDE_PATH"] = f"{mkl_root}/include"
            os.environ["CMAKE_LIBRARY_PATH"] = f"{mkl_root}/lib:/lib"


def _find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    candidate = Path(sys.executable).parent / name
    if candidate.is_file():
        return str(candidate)
    return name


def configure_only() -> None:
    """Run scikit-build-core's configure phase and stop before compiling."""
    from scikit_build_core.build.wheel import _build_wheel_impl

    _build_wheel_impl(
        None,
        {},
        None,
        exit_after_config=True,
        editable=False,
    )


def compiler_object_targets(ninja: str, build_dir: Path) -> list[str]:
    result = subprocess.run(
        [ninja, "-C", str(build_dir), "-t", "targets", "all"],
        check=True,
        capture_output=True,
        text=True,
    )
    targets: list[str] = []
    for line in result.stdout.splitlines():
        target, sep, rule = line.partition(":")
        if not sep:
            continue
        target = target.strip()
        rule = rule.strip()
        if not target.endswith((".obj", ".o")):
            continue
        is_metax_obj = (
            rule == "CUSTOM_COMMAND"
            and "/metax_objects/" in f"/{target.replace(chr(92), '/')}"
        )
        if "_COMPILER__" not in rule and not is_metax_obj:
            continue
        if target.replace("\\", "/").startswith("third_party/"):
            continue
        targets.append(target)
    targets = sorted(dict.fromkeys(targets))
    if not targets:
        sample = "\n".join(result.stdout.splitlines()[:40])
        sys.exit(
            "no compiler object targets found in build.ninja; "
            f"sample targets:\n{sample}"
        )
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shard", help="shard selector '<index>/<count>'")
    args = parser.parse_args()

    try:
        index_text, count_text = args.shard.split("/", 1)
        index, count = int(index_text), int(count_text)
    except ValueError:
        sys.exit(f"invalid shard selector {args.shard!r}; expected '<index>/<count>'")
    if count < 1 or index < 0 or index >= count:
        sys.exit(f"invalid shard selector {args.shard!r}")

    configure_blas_env()
    configure_only()

    build_dir = Path("build")
    build_ninja = build_dir / "build.ninja"
    if not build_ninja.is_file():
        sys.exit(f"configure did not produce {build_ninja.resolve()}")

    ninja = _find_tool("ninja")
    max_jobs = os.environ.get("MAX_JOBS", "").strip()
    if not max_jobs.isdigit() or int(max_jobs) < 1:
        max_jobs = "2"

    subprocess.run(
        [ninja, "-C", str(build_dir), "generate_code"],
        check=True,
    )

    targets = compiler_object_targets(ninja, build_dir)
    mine = [target for pos, target in enumerate(targets) if pos % count == index]
    print(
        f"object shard {index + 1}/{count}: compiling {len(mine)} of "
        f"{len(targets)} compiler objects with -j {max_jobs}",
        flush=True,
    )
    for start in range(0, len(mine), TARGETS_PER_INVOCATION):
        batch = mine[start:start + TARGETS_PER_INVOCATION]
        subprocess.run(
            [ninja, "-C", str(build_dir), "-j", max_jobs, "-k", "0", *batch],
            check=True,
        )
    print(
        f"object shard {index + 1}/{count}: all {len(mine)} objects built",
        flush=True,
    )


if __name__ == "__main__":
    main()
