#!/usr/bin/env python3
"""Compile one shard of the Windows wheel objects into the shared sccache.

A full cu130 Windows build has to compile every CUDA translation unit for the
six-architecture catalog, including the 124 fused-attention leaves.  On the
four-core GitHub-hosted Windows runner that is well past the six-hour job
limit, so the release/nightly pipelines split the compile object targets
round-robin across several parallel prewarm jobs.  Every shard configures the
same wheel build, compiles only its slice of the project's compiler targets,
and writes the objects to sccache.  The normal wheel build job then runs with
warm cache and only pays for linking and packaging.

Usage: build_shard.py <index>/<count>
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


# Keep each Ninja invocation comfortably below cmd.exe's 32 KiB command-line
# limit even with long Windows object paths.
TARGETS_PER_INVOCATION = 40


def _find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    scripts = Path(sys.executable).parent / "Scripts"
    candidate = scripts / (name + ".exe")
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
        if "_COMPILER__" not in rule:
            continue
        # The vendored oneDNN/SLEEF/gloo trees are comparatively cheap and
        # SLEEF drives an ExternalProject at build time; leave them to the
        # final build job and shard only the project's own translation units.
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

    configure_only()

    build_dir = Path("build")
    build_ninja = build_dir / "build.ninja"
    if not build_ninja.is_file():
        sys.exit(f"configure did not produce {build_ninja.resolve()}")

    ninja = _find_tool("ninja")
    max_jobs = os.environ.get("MAX_JOBS", "").strip()
    if not max_jobs.isdigit() or int(max_jobs) < 1:
        max_jobs = "2"

    # Code generation feeds headers included by the project sources; every
    # shard needs it present before Ninja starts compiling its object slice.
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
