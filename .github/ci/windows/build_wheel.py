#!/usr/bin/env python3
"""Build a wheel on Windows.

Expects the MSVC env (PATH/LIB/INCLUDE from vcvarsall), the MKL prefix
(CMAKE_PREFIX_PATH), and libuv_ROOT to already be configured by the
sibling vc_env_setup.py + build_install_deps.py, all sourced by the
parent bash wrapper. This script is the wheel-build step proper.

Usage: build_wheel.py <output_dir>
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def _find_7z() -> str | None:
    for candidate in (
        shutil.which("7z"),
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def _pick_scratch_root(whl_dir: Path) -> Path:
    candidates = [whl_dir, Path(tempfile.gettempdir())]
    best = whl_dir
    best_free = -1
    for c in candidates:
        try:
            free = shutil.disk_usage(c).free
            if free > best_free:
                best_free = free
                best = c
        except OSError:
            pass
    return best


def _recompress_wheel(whl: Path) -> None:
    """Re-pack a wheel with optimal standard Deflate (method 8) compression.

    Keeps identical uncompressed member bytes (so PEP 427 RECORD SHA-256
    hashes remain valid) and verifies the repacked archive with Python's
    stdlib zipfile so every pip/uv installer can read it natively.
    """
    orig_size = whl.stat().st_size
    with zipfile.ZipFile(whl, "r") as zin:
        orig_files = [n for n in zin.namelist() if not n.endswith("/")]
        if not orig_files:
            return
    # Keep *.dist-info/RECORD last per PEP 427 convention.
    non_record = [n for n in orig_files if not n.endswith(".dist-info/RECORD")]
    record_entries = [n for n in orig_files if n.endswith(".dist-info/RECORD")]
    ordered_files = non_record + record_entries
    expected_set = sorted(ordered_files)

    scratch_root = _pick_scratch_root(whl.parent)
    with tempfile.TemporaryDirectory(prefix="tp-rezip-", dir=scratch_root) as tmp:
        tmp_dir = Path(tmp)
        out_whl = tmp_dir / whl.name
        seven_zip = _find_7z()
        used_tool = "zlib-9"
        if seven_zip:
            extract_dir = tmp_dir / "unpacked"
            extract_dir.mkdir()
            try:
                with zipfile.ZipFile(whl, "r") as zin:
                    zin.extractall(extract_dir)
                filelist = tmp_dir / "filelist.txt"
                filelist.write_text("\n".join(ordered_files) + "\n", encoding="utf-8")
                # Standard ZIP Deflate (-mm=Deflate, NOT Deflate64) with max
                # match length (-mfb=258) and multi-threading (-mmt=on).
                subprocess.run(
                    [
                        seven_zip,
                        "a",
                        "-tzip",
                        "-mm=Deflate",
                        "-mx=9",
                        "-mfb=258",
                        "-mpass=1",
                        "-mmt=on",
                        "-scsUTF-8",
                        str(out_whl),
                        f"@{filelist}",
                    ],
                    cwd=extract_dir,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                used_tool = "7z Deflate-mx9"
            except Exception as exc:
                print(
                    f"7z recompression failed ({exc}); falling back to zlib-9",
                    flush=True,
                )
                if out_whl.exists():
                    out_whl.unlink()
                seven_zip = None
        if not seven_zip:
            with zipfile.ZipFile(whl, "r") as zin, zipfile.ZipFile(
                out_whl,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=9,
                allowZip64=True,
            ) as zout:
                for name in ordered_files:
                    info = zin.getinfo(name)
                    zout.writestr(info, zin.read(name))

        # Strictly verify Python stdlib zipfile compatibility & member set.
        with zipfile.ZipFile(out_whl, "r") as zchk:
            bad = zchk.testzip()
            if bad is not None:
                raise RuntimeError(f"Recompressed wheel failed CRC check: {bad}")
            new_files = sorted(n for n in zchk.namelist() if not n.endswith("/"))
            if new_files != expected_set:
                raise RuntimeError(
                    f"Recompressed wheel member mismatch: {len(new_files)} != {len(expected_set)}"
                )

        new_size = out_whl.stat().st_size
        if new_size < orig_size:
            shutil.move(str(out_whl), str(whl))
            saved_mb = (orig_size - new_size) / (1024 * 1024)
            print(
                f"Recompressed {whl.name}: {orig_size / 1048576:.1f} MB -> "
                f"{new_size / 1048576:.1f} MB (saved {saved_mb:.1f} MB via "
                f"{used_tool})",
                flush=True,
            )
        else:
            print(
                f"Kept original {whl.name} ({orig_size / 1048576:.1f} MB; "
                f"repacked was {new_size / 1048576:.1f} MB)",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(args.output_dir),
        ],
        check=True,
    )
    for whl in sorted(args.output_dir.glob("*.whl")):
        _recompress_wheel(whl)


if __name__ == "__main__":
    main()
