#!/usr/bin/env python3
"""Resolve, download, install, and smoke-test the latest TensorPlay nightly wheel.

Queries the rolling ``nightly`` GitHub Release, selects the newest matching wheel
for the requested variant / architecture / Python ABI tag (sorting by nightly
dev date, release asset ``updated_at``, and post-build number so a newer
``1.5.0.devYYYYMMDD`` build always wins over an older ``1.5.0.postN.dev...``
build), installs it with benchmark dependencies into the active Python
environment, and verifies the import from outside the repository checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

BENCH_DEPS: tuple[str, ...] = (
    "numpy",
    "PyYAML",
    "typing-extensions",
)
RETRY_DELAYS: tuple[int, ...] = (5, 10, 20, 40)
PIP_TIMEOUT = "120"
PIP_RETRIES = "5"

_WHEEL_RE = re.compile(
    r"^tensorplay-(?P<version>[^-]+)-(?P<py>cp\d+)-(?P<abi>[^-]+)-(?P<plat>.+)\.whl$"
)
_DEV_DATE_RE = re.compile(r"\.dev(\d{8})\b")
_POST_NUM_RE = re.compile(r"\.post(\d+)\b")
_MACOS_PLAT_RE = re.compile(r"^macosx_(\d+)_(\d+)_arm64$")


def _normalize_arch(raw: str | None) -> str:
    arch = (raw or platform.machine()).strip().lower()
    if arch in ("x86_64", "amd64"):
        return "x86_64"
    if arch in ("aarch64", "arm64"):
        return "aarch64"
    return arch


def _default_python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def _host_macos_major() -> int | None:
    if sys.platform != "darwin":
        return None
    ver = platform.mac_ver()[0]
    if not ver:
        return None
    try:
        return int(ver.split(".", 1)[0])
    except ValueError:
        return None


def _matches_asset(
    name: str,
    *,
    variant: str,
    arch: str,
    python_tag: str,
    host_macos_major: int | None = None,
) -> bool:
    m = _WHEEL_RE.match(name)
    if not m:
        return False
    if m.group("py") != python_tag or m.group("abi") != python_tag:
        return False

    version = m.group("version")
    plat = m.group("plat")

    if variant == "mps":
        # macOS universal/arm64 wheels carry no +local variant tag.
        if "+" in version:
            return False
        mac_m = _MACOS_PLAT_RE.match(plat)
        if not mac_m:
            return False
        if host_macos_major is not None and int(mac_m.group(1)) > host_macos_major:
            return False
        return True

    if not version.endswith(f"+{variant}"):
        return False

    if arch == "x86_64":
        return plat.endswith("_x86_64") and ("linux" in plat or "manylinux" in plat)
    if arch == "aarch64":
        return plat.endswith("_aarch64") and ("linux" in plat or "manylinux" in plat)
    return plat.endswith(f"_{arch}")


def _sort_key(asset: dict[str, Any]) -> tuple[int, str, int, str]:
    name = str(asset.get("name", ""))
    updated_at = str(asset.get("updated_at") or asset.get("updatedAt") or "")
    dev_m = _DEV_DATE_RE.search(name)
    dev_date = int(dev_m.group(1)) if dev_m else 0
    post_m = _POST_NUM_RE.search(name)
    post_num = int(post_m.group(1)) if post_m else 0
    return (dev_date, updated_at, post_num, name)


def select_latest_nightly_asset(
    assets: list[dict[str, Any]],
    *,
    variant: str,
    arch: str,
    python_tag: str,
    host_macos_major: int | None = None,
) -> dict[str, Any]:
    matches = [
        asset
        for asset in assets
        if _matches_asset(
            str(asset.get("name", "")),
            variant=variant,
            arch=arch,
            python_tag=python_tag,
            host_macos_major=host_macos_major,
        )
    ]
    if not matches:
        sample = [str(a.get("name", "")) for a in assets if str(a.get("name", "")).endswith(".whl")][:15]
        raise SystemExit(
            f"No nightly wheel found for variant={variant!r} arch={arch!r} "
            f"python_tag={python_tag!r}. Sample release wheels: {sample}"
        )
    matches.sort(key=_sort_key, reverse=True)
    return matches[0]


def _fetch_nightly_release(repo: str, release_tag: str, token: str | None) -> dict[str, Any]:
    url = f"https://api.github.com/repos/{repo}/releases/tags/{release_tag}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "tensorplay-bench-ci",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_err: Exception | None = None
    for attempt, delay in enumerate((0, *RETRY_DELAYS), start=1):
        if delay:
            print(
                f"Retrying GitHub release query (attempt {attempt}/{len(RETRY_DELAYS) + 1}) in {delay}s...",
                file=sys.stderr,
            )
            time.sleep(delay)
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
    raise SystemExit(f"Failed to query GitHub release {repo}@{release_tag}: {last_err}")


def _run_with_retries(cmd: list[str], label: str) -> None:
    last_rc = 0
    total = len(RETRY_DELAYS) + 1
    for attempt, delay in enumerate((0, *RETRY_DELAYS), start=1):
        if delay:
            print(f"Retrying {label} (attempt {attempt}/{total}) in {delay}s...", file=sys.stderr)
            time.sleep(delay)
        rc = subprocess.run(cmd).returncode
        if rc == 0:
            return
        last_rc = rc
    raise SystemExit(f"{label} failed after {total} attempts (exit {last_rc})")


def _download_asset(asset: dict[str, Any], dest_dir: Path, repo: str, release_tag: str) -> Path:
    name = str(asset["name"])
    dest = dest_dir / name
    dest_dir.mkdir(parents=True, exist_ok=True)

    url = str(asset.get("browser_download_url", ""))
    curl = shutil.which("curl")
    if curl and url:
        cmd = [
            curl,
            "-fSL",
            "--retry",
            "5",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "-o",
            str(dest),
            url,
        ]
        print(f"Downloading {name} ({asset.get('size', '?')} bytes) via curl...", flush=True)
        _run_with_retries(cmd, f"download {name}")
        return dest

    gh = shutil.which("gh")
    if gh:
        cmd = [
            gh,
            "release",
            "download",
            release_tag,
            "--repo",
            repo,
            "--pattern",
            name,
            "--dir",
            str(dest_dir),
            "--clobber",
        ]
        print(f"Downloading {name} via gh release download...", flush=True)
        _run_with_retries(cmd, f"gh download {name}")
        return dest

    if not url:
        raise SystemExit(f"Release asset {name} has no browser_download_url")
    print(f"Downloading {name} via urllib...", flush=True)
    for attempt, delay in enumerate((0, *RETRY_DELAYS), start=1):
        if delay:
            time.sleep(delay)
        try:
            with urllib.request.urlopen(url, timeout=300) as resp, dest.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            return dest
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt > len(RETRY_DELAYS):
                raise SystemExit(f"Failed to download {name}: {exc}") from exc
    return dest


def _find_uv() -> str | None:
    uv = shutil.which("uv")
    if uv:
        return uv
    local_uv = Path.home() / ".local" / "bin" / "uv"
    if local_uv.is_file() and os.access(local_uv, os.X_OK):
        return str(local_uv)
    return None


def _install_wheel(wheel_path: Path) -> None:
    targets = [str(wheel_path), *BENCH_DEPS]
    uv = _find_uv()
    if uv:
        cmd = [uv, "pip", "install", "--python", sys.executable, *targets]
        env = {**os.environ, "UV_HTTP_TIMEOUT": os.environ.get("UV_HTTP_TIMEOUT", PIP_TIMEOUT)}
        print(f"Installing {wheel_path.name} + bench deps via uv ({uv})...", flush=True)
        for attempt, delay in enumerate((0, *RETRY_DELAYS[:2]), start=1):
            if delay:
                time.sleep(delay)
            if subprocess.run(cmd, env=env).returncode == 0:
                return
            print(f"uv pip install attempt {attempt} failed...", file=sys.stderr)
        print("Falling back to python -m pip install...", file=sys.stderr)

    pip_cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--timeout",
        PIP_TIMEOUT,
        "--retries",
        PIP_RETRIES,
        *targets,
    ]
    print(f"Installing {wheel_path.name} + bench deps via pip...", flush=True)
    _run_with_retries(pip_cmd, "pip install nightly wheel")


def _smoke_test(variant: str) -> dict[str, Any]:
    snippet = r"""
import json, sys
import tensorplay as tp

info = {
    "version": getattr(tp, "__version__", None),
    "file": getattr(tp, "__file__", None),
    "git_version": getattr(getattr(tp, "version", None), "git_version", None),
    "cuda_version": getattr(getattr(tp, "version", None), "cuda", None),
    "variant": sys.argv[1],
}

variant = sys.argv[1]
if variant.startswith("cu"):
    if not tp.version.cuda or not tp.cuda.is_available():
        raise SystemExit(
            f"CUDA smoke test failed: tp.version.cuda={tp.version.cuda!r}, "
            f"cuda.is_available()={tp.cuda.is_available()!r}"
        )
    info["device_name"] = tp.cuda.get_device_name(0)
    info["device_count"] = tp.cuda.device_count()
    val = tp.ones(4, device="cuda").sum().item()
    if val != 4.0:
        raise SystemExit(f"Unexpected CUDA smoke result: {val}")
elif variant == "mps":
    if not tp.backends.mps.is_available():
        raise SystemExit("MPS smoke test failed: tp.backends.mps.is_available() is False")
    val = tp.ones(4, device="mps").sum().item()
    if val != 4.0:
        raise SystemExit(f"Unexpected MPS smoke result: {val}")
else:
    x = tp.rand(4, 4)
    y = x @ x
    if tuple(y.shape) != (4, 4):
        raise SystemExit(f"Unexpected CPU smoke shape: {y.shape}")

print(json.dumps(info))
"""
    # Run from an empty temp dir so a repo checkout's tensorplay/ tree cannot shadow the wheel.
    with tempfile.TemporaryDirectory() as tmpdir:
        proc = subprocess.run(
            [sys.executable, "-c", snippet, variant],
            cwd=tmpdir,
            capture_output=True,
            text=True,
        )
    if proc.returncode != 0:
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"Nightly wheel smoke test failed (exit {proc.returncode})")

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def _write_outputs(
    asset: dict[str, Any],
    smoke: dict[str, Any],
    *,
    github_output: Path | None,
    github_step_summary: Path | None,
) -> None:
    wheel_name = str(asset["name"])
    updated_at = str(asset.get("updated_at") or asset.get("updatedAt") or "")
    version = str(smoke.get("version") or "")
    git_version = str(smoke.get("git_version") or "unknown")
    device_name = str(smoke.get("device_name") or "")

    print(
        f"Installed nightly wheel: {wheel_name}\n"
        f"  published_at: {updated_at}\n"
        f"  tensorplay.__version__: {version}\n"
        f"  tensorplay.version.git_version: {git_version}\n"
        f"  tensorplay.__file__: {smoke.get('file')}",
        flush=True,
    )
    if device_name:
        print(f"  cuda device[0]: {device_name} (CUDA {smoke.get('cuda_version')})", flush=True)

    if github_output:
        with github_output.open("a", encoding="utf-8") as fh:
            fh.write(f"wheel_name={wheel_name}\n")
            fh.write(f"wheel_updated_at={updated_at}\n")
            fh.write(f"tensorplay_version={version}\n")
            fh.write(f"git_version={git_version}\n")

    if github_step_summary:
        lines = [
            "### Prebuilt Nightly Wheel",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Wheel | `{wheel_name}` |",
            f"| Published | `{updated_at}` |",
            f"| `tensorplay.__version__` | `{version}` |",
            f"| `git_version` | `{git_version}` |",
        ]
        if device_name:
            lines.append(f"| CUDA Device | `{device_name}` (CUDA `{smoke.get('cuda_version')}`) |")
        lines.append("")
        with github_step_summary.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, help="Wheel variant: cu132, cpu, or mps")
    parser.add_argument("--arch", default="", help="Target CPU arch (x86_64 or aarch64; defaults to host)")
    parser.add_argument("--python-tag", default="", help="CPython ABI tag (e.g. cp312; defaults to active interpreter)")
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", "bluemoon-o2/TensorPlay"),
        help="GitHub repository hosting the nightly release",
    )
    parser.add_argument("--release-tag", default="nightly", help="GitHub release tag to pull from")
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "nightly-wheels",
        help="Directory where the selected wheel is downloaded",
    )
    parser.add_argument(
        "--resolve-only",
        action="store_true",
        help="Only print the resolved nightly wheel JSON without downloading or installing",
    )
    args = parser.parse_args(argv)

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or None
    arch = _normalize_arch(args.arch)
    python_tag = args.python_tag.strip() or _default_python_tag()
    release = _fetch_nightly_release(args.repo, args.release_tag, token)
    assets = release.get("assets") or []
    asset = select_latest_nightly_asset(
        assets,
        variant=args.variant,
        arch=arch,
        python_tag=python_tag,
        host_macos_major=_host_macos_major() if args.variant == "mps" else None,
    )

    if args.resolve_only:
        print(
            json.dumps(
                {
                    "name": asset["name"],
                    "updated_at": asset.get("updated_at") or asset.get("updatedAt"),
                    "size": asset.get("size"),
                    "browser_download_url": asset.get("browser_download_url"),
                },
                indent=2,
            )
        )
        return 0

    wheel_path = _download_asset(asset, args.download_dir, args.repo, args.release_tag)
    _install_wheel(wheel_path)
    smoke = _smoke_test(args.variant)

    gh_out = Path(os.environ["GITHUB_OUTPUT"]) if os.environ.get("GITHUB_OUTPUT") else None
    gh_sum = Path(os.environ["GITHUB_STEP_SUMMARY"]) if os.environ.get("GITHUB_STEP_SUMMARY") else None
    _write_outputs(asset, smoke, github_output=gh_out, github_step_summary=gh_sum)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
