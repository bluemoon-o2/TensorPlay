#!/usr/bin/env python3
"""Verify that a macOS arm64 wheel strictly satisfies its deployment target.

Inspects every 64-bit Mach-O binary (.dylib / .so) inside the wheel directly
using Python's stdlib ``struct`` module (runs on both macOS and Linux) and
fails if:
  - any binary declares a minimum macOS version (LC_BUILD_VERSION /
    LC_VERSION_MIN_MACOSX) higher than ``--max-macos`` (default: 15.0);
  - any LC_LOAD_DYLIB / LC_REEXPORT_DYLIB / LC_LOAD_WEAK_DYLIB points outside
    ``/usr/lib/``, ``/System/Library/``, ``@rpath/``, or ``@loader_path/``
    (catching leaked Homebrew or build-host paths);
  - any ``@rpath/<name>`` or ``@loader_path/...`` dependency cannot be resolved
    inside the wheel;
  - any LC_RPATH entry points to a host-specific absolute path (e.g.
    ``/opt/homebrew/`` or ``/Users/``).
"""

from __future__ import annotations

import argparse
import posixpath
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

MH_MAGIC_64 = 0xFEEDFACF
LC_LOAD_DYLIB = 0xC
LC_ID_DYLIB = 0xD
LC_LOAD_WEAK_DYLIB = 0x80000018
LC_RPATH = 0x8000001C
LC_REEXPORT_DYLIB = 0x8000001F
LC_VERSION_MIN_MACOSX = 0x24
LC_BUILD_VERSION = 0x32

SYSTEM_PREFIXES = ("/usr/lib/", "/System/Library/")
RELATIVE_PREFIXES = ("@rpath/", "@loader_path/")


@dataclass
class MachOInfo:
    minos: tuple[int, int, int] | None
    loads: list[str]
    rpaths: list[str]
    install_id: str | None


def _decode_version(packed: int) -> tuple[int, int, int]:
    return ((packed >> 16) & 0xFFFF, (packed >> 8) & 0xFF, packed & 0xFF)


def _fmt_version(ver: tuple[int, int, int]) -> str:
    return f"{ver[0]}.{ver[1]}.{ver[2]}"


def _parse_max_macos(raw: str) -> tuple[int, int, int]:
    parts = [int(p) for p in raw.strip().split(".")]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def parse_macho_64(data: bytes) -> MachOInfo:
    if len(data) < 32:
        raise ValueError("file too short for Mach-O 64-bit header")
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from("<IIIIIIII", data, 0)
    if magic != MH_MAGIC_64:
        raise ValueError(f"unsupported Mach-O magic {hex(magic)}")

    minos: tuple[int, int, int] | None = None
    loads: list[str] = []
    rpaths: list[str] = []
    install_id: str | None = None
    off = 32
    for _ in range(ncmds):
        if off + 8 > len(data):
            raise ValueError("truncated Mach-O load command")
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        if cmdsize < 8 or off + cmdsize > len(data):
            raise ValueError(f"invalid Mach-O load command size {cmdsize}")
        if cmd in (LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_ID_DYLIB):
            str_off = struct.unpack_from("<I", data, off + 8)[0]
            raw = data[off + str_off : off + cmdsize].split(b"\x00", 1)[0]
            path = raw.decode("utf-8", errors="replace")
            if cmd == LC_ID_DYLIB:
                install_id = path
            else:
                loads.append(path)
        elif cmd == LC_RPATH:
            str_off = struct.unpack_from("<I", data, off + 8)[0]
            raw = data[off + str_off : off + cmdsize].split(b"\x00", 1)[0]
            rpaths.append(raw.decode("utf-8", errors="replace"))
        elif cmd == LC_BUILD_VERSION:
            _, minos_packed, _, _ = struct.unpack_from("<IIII", data, off + 8)
            minos = _decode_version(minos_packed)
        elif cmd == LC_VERSION_MIN_MACOSX:
            ver_packed, _ = struct.unpack_from("<II", data, off + 8)
            minos = _decode_version(ver_packed)
        off += cmdsize
    return MachOInfo(minos=minos, loads=loads, rpaths=rpaths, install_id=install_id)


def _resolve_loader_path(entry_dir: str, rel: str) -> str:
    return posixpath.normpath(posixpath.join(entry_dir, rel))


def verify_wheel(wheel_path: Path, max_macos: str = "15.0") -> list[str]:
    limit = _parse_max_macos(max_macos)
    errors: list[str] = []

    with zipfile.ZipFile(wheel_path) as zf:
        all_names = set(zf.namelist())
        macho_names = sorted(
            n for n in all_names if n.endswith((".dylib", ".so"))
        )
        if not macho_names:
            return [f"No Mach-O binaries (.dylib/.so) found in {wheel_path.name}"]

        for name in macho_names:
            data = zf.read(name)
            try:
                info = parse_macho_64(data)
            except ValueError as exc:
                errors.append(f"{name}: {exc}")
                continue

            if info.minos is None:
                errors.append(f"{name}: missing LC_BUILD_VERSION / LC_VERSION_MIN_MACOSX")
            elif info.minos > limit:
                errors.append(
                    f"{name}: minos {_fmt_version(info.minos)} exceeds target "
                    f"{_fmt_version(limit)}"
                )

            entry_dir = posixpath.dirname(name)
            resolved_rpaths: list[str] = []
            for rp in info.rpaths:
                if rp.startswith("@loader_path"):
                    suffix = rp[len("@loader_path") :].lstrip("/")
                    resolved_rpaths.append(_resolve_loader_path(entry_dir, suffix))
                elif rp.startswith("@executable_path"):
                    errors.append(f"{name}: disallowed @executable_path rpath {rp!r}")
                else:
                    errors.append(f"{name}: host-specific rpath {rp!r}")

            for dep in info.loads:
                if dep.startswith(SYSTEM_PREFIXES):
                    continue
                if dep.startswith("@loader_path/"):
                    target = _resolve_loader_path(
                        entry_dir, dep[len("@loader_path/") :]
                    )
                    if target not in all_names:
                        errors.append(f"{name}: unresolved {dep} (-> {target})")
                    continue
                if dep.startswith("@rpath/"):
                    rel = dep[len("@rpath/") :]
                    candidates = [
                        posixpath.normpath(posixpath.join(rp, rel))
                        for rp in resolved_rpaths
                    ]
                    if not any(c in all_names for c in candidates):
                        errors.append(
                            f"{name}: unresolved {dep} (searched {candidates})"
                        )
                    continue
                errors.append(f"{name}: disallowed non-system dependency {dep!r}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="Path to the built .whl file")
    parser.add_argument(
        "--max-macos",
        default="15.0",
        help="Maximum allowed LC_BUILD_VERSION minos (default: 15.0)",
    )
    args = parser.parse_args()

    errors = verify_wheel(args.wheel, max_macos=args.max_macos)
    if errors:
        print(
            f"macOS wheel verification FAILED for {args.wheel.name} "
            f"(max macOS {args.max_macos}):",
            file=sys.stderr,
        )
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"macOS wheel verification OK: {args.wheel.name} "
        f"(all Mach-O binaries <= macOS {args.max_macos}, zero non-system host deps)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
