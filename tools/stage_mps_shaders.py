#!/usr/bin/env python3
"""Stage flattened Metal shader sources and manifest for runtime compilation.

Used on macOS hosts without Xcode's offline `xcrun metal` / `xcrun metallib`
toolchain so `MetalShaderLibrary` can compile every `.metal` unit via
`MTLDevice::newLibraryWithSource:` (with macOS `MTLCompilerService` AIR caching
and persistent `MTL4Archive` / `MTLBinaryArchive` PSO caching).
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import sys

INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"\s*$')
PRAGMA_ONCE_RE = re.compile(r'^\s*#\s*pragma\s+once\b.*$')

COOP_METAL4_STEMS = frozenset(
    {"CooperativeOps", "FusedOptimizer", "PrefillAttention", "Quantized"}
)


def flatten_shader(path: Path, seen: set[Path] | None = None, is_header: bool = False) -> str:
    if seen is None:
        seen = set()
    real = path.resolve()
    if real in seen:
        return ""
    seen.add(real)

    out: list[str] = []
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines(keepends=True):
        if is_header and PRAGMA_ONCE_RE.match(line):
            continue
        m = INCLUDE_RE.match(line)
        if m:
            inc_path = path.parent / m.group(1)
            if inc_path.is_file():
                inlined = flatten_shader(inc_path, seen, is_header=True)
                out.append(inlined)
                if inlined and not inlined.endswith("\n"):
                    out.append("\n")
                continue
        out.append(line)

    res = "".join(out)
    if res and not res.endswith("\n"):
        res += "\n"
    return res


def normalize_std(raw: str) -> str:
    s = raw.strip().lower()
    if s.startswith("metal"):
        s = s[5:]
    return s


def write_if_changed(path: Path, content: str) -> bool:
    data = content.encode("utf-8")
    if path.is_file() and path.read_bytes() == data:
        return False
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage Metal shader sources for runtime compilation")
    parser.add_argument("--src-dir", required=True, help="Directory containing .metal shaders and local headers")
    parser.add_argument("--out-dir", required=True, help="Output directory for flattened shaders and manifest.txt")
    parser.add_argument("--base-std", default="3.2", help="Base Metal language standard (e.g. metal3.2 or 3.2)")
    parser.add_argument("--coop-std", default="4.0", help="Cooperative/Metal 4 shader language standard (e.g. metal4.0 or 4.0)")
    args = parser.parse_args(argv)

    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_std = normalize_std(args.base_std)
    coop_std = normalize_std(args.coop_std)

    metal_files = sorted(src_dir.glob("*.metal"))
    if not metal_files:
        print(f"stage_mps_shaders.py: no .metal files found in {src_dir}", file=sys.stderr)
        return 1

    expected_names: set[str] = set()
    manifest_lines = ["# TensorPlay MPS runtime shader bundle manifest v1"]
    updated = 0

    for metal_path in metal_files:
        stem = metal_path.stem
        out_name = metal_path.name
        expected_names.add(out_name)
        std = coop_std if stem in COOP_METAL4_STEMS else base_std
        flattened = flatten_shader(metal_path)
        sha = hashlib.sha256(flattened.encode("utf-8")).hexdigest()
        if write_if_changed(out_dir / out_name, flattened):
            updated += 1
        manifest_lines.append(f"{out_name}|{std}|{sha}")

    # Remove stale staged shader files if a .metal source file was deleted.
    for existing in out_dir.glob("*.metal"):
        if existing.name not in expected_names:
            existing.unlink()

    manifest_content = "\n".join(manifest_lines) + "\n"
    manifest_path = out_dir / "manifest.txt"
    write_if_changed(manifest_path, manifest_content)
    print(
        f"Staged {len(metal_files)} Metal shaders ({updated} updated) into {out_dir} "
        f"[base=metal{base_std}, coop=metal{coop_std}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
