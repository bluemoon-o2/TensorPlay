#!/usr/bin/env python3
"""Prepare and install shared test-time Python dependencies for CI test shards.

Multi-shard test matrices (13-19 parallel jobs per lane) otherwise repeat the
same PyPI downloads (including ~150 MB triton on Linux x86_64) in every shard.
The build job invokes ``download`` once to populate a short-lived Actions
artifact wheelhouse when a lane has more than one test shard, and each test
shard invokes ``install`` to install offline from that wheelhouse with uv/pip
fallback and retry backoff.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TEST_PACKAGES: tuple[str, ...] = (
    "numpy",
    "PyYAML",
    "typing-extensions",
    "pytest",
)
PIP_TIMEOUT = "120"
PIP_RETRIES = "5"
RETRY_DELAYS: tuple[int, ...] = (5, 10, 20, 40)


def _find_built_wheels(wheel_dir: Path) -> list[str]:
    wheels = sorted(str(p) for p in wheel_dir.glob("*.whl"))
    if not wheels:
        sys.exit(f"No built wheel found under {wheel_dir}")
    return wheels


def _write_github_output(output_path: Path | None, key: str, value: str) -> None:
    if output_path is None:
        return
    with output_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{key}={value}\n")


def _run_with_retries(
    cmd: list[str], delays: tuple[int, ...] = RETRY_DELAYS, label: str = ""
) -> int:
    last_rc = 0
    total = len(delays) + 1
    for attempt, delay in enumerate((0, *delays), start=1):
        if delay:
            print(
                f"Retrying {label or cmd[0]} (attempt {attempt}/{total}) in {delay}s...",
                file=sys.stderr,
            )
            time.sleep(delay)
        result = subprocess.run(cmd)
        if result.returncode == 0:
            return 0
        last_rc = result.returncode
    return last_rc


def _download_wheelhouse(wheel_dir: Path, out_dir: Path) -> bool:
    built_wheels = _find_built_wheels(wheel_dir)
    built_names = {Path(w).name for w in built_wheels}

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # Try binary-only wheels first so offline shards never need a build backend;
    # fall back to allowing sdists if any transitive dependency lacks a wheel.
    for extra_flags in (["--only-binary", ":all:"], []):
        for attempt, delay in enumerate((0, *RETRY_DELAYS), start=1):
            if delay:
                print(
                    f"Retrying test wheelhouse download "
                    f"(attempt {attempt}/{len(RETRY_DELAYS) + 1}) in {delay}s...",
                    file=sys.stderr,
                )
                time.sleep(delay)
            with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp:
                tmp_dir = Path(tmp)
                cmd = [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--quiet",
                    "--timeout",
                    PIP_TIMEOUT,
                    "--retries",
                    PIP_RETRIES,
                    *extra_flags,
                    "-d",
                    str(tmp_dir),
                    *built_wheels,
                    *TEST_PACKAGES,
                ]
                result = subprocess.run(cmd)
                if result.returncode != 0:
                    continue
                # Drop copies of the built TensorPlay wheel itself; the test
                # job already receives it via the primary wheel artifact.
                for name in built_names:
                    (tmp_dir / name).unlink(missing_ok=True)
                for p in tmp_dir.glob("tensorplay-*.whl"):
                    p.unlink(missing_ok=True)
                files = [p for p in tmp_dir.iterdir() if p.is_file()]
                if not files:
                    continue
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                for src in files:
                    shutil.move(str(src), str(out_dir / src.name))
                total_mb = sum(p.stat().st_size for p in out_dir.iterdir()) / (1024 * 1024)
                print(
                    f"Prepared test wheelhouse in {out_dir}: "
                    f"{len(files)} archives ({total_mb:.1f} MiB)"
                )
                return True
    return False


def cmd_download(args: argparse.Namespace) -> None:
    shards = json.loads(args.test_matrix)
    if not isinstance(shards, list) or len(shards) <= 1:
        print(
            f"Skipping test wheelhouse for single-shard lane "
            f"({len(shards) if isinstance(shards, list) else 0} shard)"
        )
        _write_github_output(args.github_output, "ready", "false")
        return

    ok = _download_wheelhouse(args.wheel_dir, args.out_dir)
    if not ok:
        print(
            "::warning::Failed to populate shared test wheelhouse; "
            "test shards will install dependencies directly from PyPI.",
            file=sys.stderr,
        )
    _write_github_output(args.github_output, "ready", "true" if ok else "false")


def _install_cmd(use_uv: bool, extra_args: list[str], targets: list[str]) -> list[str]:
    if use_uv:
        return ["uv", "pip", "install", "--python", sys.executable, *extra_args, *targets]
    return [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--timeout",
        PIP_TIMEOUT,
        "--retries",
        PIP_RETRIES,
        *extra_args,
        *targets,
    ]


def cmd_install(args: argparse.Namespace) -> None:
    targets = [*_find_built_wheels(args.wheel_dir), *TEST_PACKAGES]
    has_uv = shutil.which("uv") is not None
    wheelhouse: Path | None = args.wheelhouse
    has_wheelhouse = (
        wheelhouse is not None
        and wheelhouse.is_dir()
        and any(wheelhouse.iterdir())
    )

    if has_wheelhouse and wheelhouse is not None:
        offline_flags = ["--no-index", "--find-links", str(wheelhouse)]
        if has_uv:
            if subprocess.run(_install_cmd(True, offline_flags, targets)).returncode == 0:
                return
            print(
                "Offline uv install from wheelhouse failed; retrying offline with pip...",
                file=sys.stderr,
            )
        if subprocess.run(_install_cmd(False, offline_flags, targets)).returncode == 0:
            return
        print(
            "Offline wheelhouse install incomplete; falling back to online install "
            "with local wheelhouse lookup...",
            file=sys.stderr,
        )
        online_flags = ["--find-links", str(wheelhouse)]
    else:
        online_flags = []

    if has_uv:
        rc = _run_with_retries(
            _install_cmd(True, online_flags, targets), label="uv pip install"
        )
        if rc == 0:
            return
        print("uv pip install failed; falling back to pip...", file=sys.stderr)

    rc = _run_with_retries(
        _install_cmd(False, online_flags, targets), label="pip install"
    )
    if rc != 0:
        sys.exit(rc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Populate a shared test wheelhouse.")
    p_dl.add_argument("--wheel-dir", type=Path, required=True)
    p_dl.add_argument("--out-dir", type=Path, required=True)
    p_dl.add_argument("--test-matrix", default=os.environ.get("TEST_MATRIX", "[]"))
    p_dl.add_argument(
        "--github-output",
        type=Path,
        default=Path(os.environ["GITHUB_OUTPUT"]) if os.environ.get("GITHUB_OUTPUT") else None,
    )
    p_dl.set_defaults(func=cmd_download)

    p_in = sub.add_parser("install", help="Install the built wheel and test dependencies.")
    p_in.add_argument("--wheel-dir", type=Path, required=True)
    p_in.add_argument("--wheelhouse", type=Path, default=None)
    p_in.set_defaults(func=cmd_install)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
