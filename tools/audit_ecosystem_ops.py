#!/usr/bin/env python3
"""Cross-backend operator, Layer 0 primitive, and Stax target coverage audit.

Scans ``config/native_functions.yaml``, ``p10/src``, ``tpx/src``,
``tensorplay.ops.mega``, ``tensorplay.compiler.backends.stax.target_registry``,
and sibling out-of-tree plugin repositories (when present next to this repo)
to emit machine-verified JSON and Markdown coverage tables.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT))

from audit_macro_expander import preprocess  # noqa: E402

_IMPL_RE = re.compile(r'm\.impl\(\s*"([^"]+)"')
_REG_RE = re.compile(r"TENSORPLAY_LIBRARY_IMPL\(\s*([A-Za-z0-9_]+)\s*,")
_YAML_FUNC_RE = re.compile(r"^\s*-\s*func:\s*([A-Za-z0-9_.]+)\s*\(")
_MEGA_REG_RE = re.compile(r'register_mega_op\(\s*"([^"]+)"\s*,\s*"([^"]+)"')


def _scan_cpp_registrations(roots: list[Path]) -> dict[str, set[str]]:
    registered: dict[str, set[str]] = defaultdict(set)
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [
                d for d in dirs
                if d not in (".git", "build", "third_party", "__pycache__")
            ]
            for fn in files:
                if not fn.endswith((".cpp", ".cu", ".cc", ".mm", ".mu")):
                    continue
                path = Path(dirpath) / fn
                try:
                    raw = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if "TENSORPLAY_LIBRARY_IMPL" not in raw:
                    continue
                text = preprocess(raw)
                for m in _REG_RE.finditer(text):
                    key = m.group(1)
                    i = text.find("{", m.end())
                    if i < 0:
                        continue
                    depth = 0
                    j = i
                    while j < len(text):
                        ch = text[j]
                        if ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                break
                        j += 1
                    body = text[i:j]
                    for im in _IMPL_RE.finditer(body):
                        registered[key].add(im.group(1))
    return registered


def _scan_yaml_schemas(yaml_path: Path) -> set[str]:
    ops: set[str] = set()
    if not yaml_path.is_file():
        return ops
    for line in yaml_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _YAML_FUNC_RE.match(line)
        if m:
            ops.add(m.group(1))
    return ops


def _scan_plugin_repo(plugin_dir: Path, backend: str) -> dict[str, Any]:
    if not plugin_dir.is_dir():
        return {"present": False}
    regs = _scan_cpp_registrations([plugin_dir])
    privateuse_ops = regs.get("PrivateUse1", set())
    all_cpp_ops: set[str] = set()
    for ops in regs.values():
        all_cpp_ops |= ops

    mega_ops: set[str] = set()
    for py_file in plugin_dir.rglob("mega_ops.py"):
        try:
            text = py_file.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for op_name, be in _MEGA_REG_RE.findall(text):
            if be.lower() == backend.lower():
                mega_ops.add(op_name)
        if not mega_ops:
            # Some plugins register via loop over canonical table or helper.
            for match in re.findall(r'"([a-z0-9_]+)"', text):
                if match in {
                    "paged_attention",
                    "varlen_flash_attn",
                    "rms_norm",
                    "fused_rope",
                    "swiglu",
                    "grouped_mm",
                    "w4a16_mm",
                    "fp8_mm",
                    "fused_ce",
                    "fused_adamw",
                    "deform_conv2d",
                    "pinned_host_alloc",
                    "dequantize_nf4",
                }:
                    mega_ops.add(match)

    return {
        "present": True,
        "path": str(plugin_dir),
        "privateuse1_native_ops": len(privateuse_ops),
        "total_registered_ops": len(all_cpp_ops),
        "mega_ops_found": sorted(mega_ops),
        "mega_ops_count": len(mega_ops),
    }


def collect_audit() -> dict[str, Any]:
    yaml_ops = _scan_yaml_schemas(REPO_ROOT / "config" / "native_functions.yaml")
    regs = _scan_cpp_registrations([REPO_ROOT / "p10" / "src", REPO_ROOT / "tpx" / "src"])
    composite = regs.get("Composite", set())

    in_tree: dict[str, dict[str, int]] = {}
    for key in ("CPU", "CUDA", "MPS", "Vulkan", "Meta", "Composite"):
        native = regs.get(key, set())
        effective = native | composite if key != "Composite" else composite
        in_tree[key] = {
            "native_registered": len(native),
            "effective_with_composite": len(effective),
            "schema_covered": len(yaml_ops & effective),
        }

    # Layer 0 ops.mega and Stax target registry.
    canonical_backends: list[str] = []
    canonical_mega_ops: list[str] = []
    stax_targets: list[str] = []
    stax_vendors: dict[str, int] = defaultdict(int)
    try:
        from tensorplay.ops import mega as _mega

        canonical_backends = list(_mega.CANONICAL_BACKENDS)
        canonical_mega_ops = list(_mega.CANONICAL_MEGA_OPS)
    except Exception:
        pass

    try:
        from tensorplay.compiler.backends.stax import target_registry as _tr

        stax_targets = sorted(_tr.list_target_specs())
        for name in stax_targets:
            spec = _tr.get_target_spec(name)
            stax_vendors[spec.topology.vendor] += 1
    except Exception:
        pass

    workspace_root = REPO_ROOT.parent
    plugins = {}
    for repo_name, backend in (
        ("tensorplay-npu", "npu"),
        ("tensorplay-musa", "musa"),
        ("tensorplay-mlu", "mlu"),
        ("tensorplay-gcu", "gcu"),
    ):
        plugins[backend] = _scan_plugin_repo(workspace_root / repo_name, backend)

    return {
        "schema_ops_total": len(yaml_ops),
        "in_tree_backends": in_tree,
        "canonical_backends": canonical_backends,
        "canonical_backends_count": len(canonical_backends),
        "canonical_mega_ops": canonical_mega_ops,
        "canonical_mega_ops_count": len(canonical_mega_ops),
        "stax_targets_count": len(stax_targets),
        "stax_vendors": dict(sorted(stax_vendors.items())),
        "out_of_tree_plugins": plugins,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# TensorPlay Cross-Backend Operator & Target Audit",
        "",
        f"- **Core Schema Operators (`config/native_functions.yaml`)**: **{report['schema_ops_total']}**",
        f"- **Canonical Layer 0 Backends**: **{report['canonical_backends_count']}** (`{', '.join(report['canonical_backends'])}`)",
        f"- **Canonical `tensorplay.ops.mega` Primitives**: **{report['canonical_mega_ops_count']}**",
        f"- **Stax Gen-3 Hardware Targets**: **{report['stax_targets_count']}** across **{len(report['stax_vendors'])}** vendors",
        "",
        "## In-Tree Core Operator Coverage",
        "",
        "| Dispatch Key | Native Registered | Effective (+Composite) | Schema Covered |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, stats in report["in_tree_backends"].items():
        lines.append(
            f"| `{key}` | {stats['native_registered']} | "
            f"{stats['effective_with_composite']} | {stats['schema_covered']} |"
        )

    lines.extend([
        "",
        "## Out-of-Tree `PrivateUse1` Plugins",
        "",
        "| Backend | Present | Native `PrivateUse1` Ops | Layer 0 `ops.mega` |",
        "| --- | :---: | ---: | ---: |",
    ])
    for backend, info in report["out_of_tree_plugins"].items():
        if not info.get("present"):
            lines.append(f"| `{backend}` | No | — | — |")
        else:
            lines.append(
                f"| `{backend}` | Yes | {info['privateuse1_native_ops']} | "
                f"{info['mega_ops_count']} / {report['canonical_mega_ops_count']} |"
            )

    lines.extend([
        "",
        "## Stax Gen-3 Vendor Breakdown",
        "",
        "| Vendor | Targets |",
        "| --- | ---: |",
    ])
    for vendor, count in report["stax_vendors"].items():
        lines.append(f"| `{vendor}` | {count} |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON report path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Write Markdown report path.")
    parser.add_argument("--json", action="store_true", help="Print JSON to stdout.")
    args = parser.parse_args(argv)

    report = collect_audit()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
