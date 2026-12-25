"""Machine-readable CLI for Stax 3-tier static bottleneck analysis.

Exit codes:
    0  - analysis succeeded
    10 - invalid input path or checkpoint schema
    40 - analysis execution failure
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from ..checkpoint import StageCheckpoint
from ..target_registry import detect_active_target, get_target_spec
from .engine import (
    analyze_cache_directory,
    analyze_cubin_file,
    analyze_schedule,
    analyze_ttgir_file,
)


CLI_SCHEMA = "tensorplay.cli/v1"


def _emit(ok: bool, command: str, payload: dict[str, Any], code: int) -> int:
    envelope = {
        "schema": CLI_SCHEMA,
        "command": command,
        "ok": ok,
        "exit_code": code,
        "result": payload,
    }
    print(json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False))
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tensorplay.compiler.backends.stax.analyze")
    parser.add_argument("kind", choices=("checkpoint", "wrapper", "ttgir", "cubin", "cache"))
    parser.add_argument("path", help="Path to checkpoint JSON, wrapper .py, .ttgir, .cubin, or cache dir")
    parser.add_argument("--target", default=None, help="Optional TargetSpec name (default: auto-detect)")
    args = parser.parse_args(argv)

    p = Path(args.path)
    if not p.exists():
        return _emit(False, f"analyze.{args.kind}", {"error": f"path not found: {p}"}, 10)

    target = get_target_spec(args.target) if args.target else detect_active_target()
    try:
        if args.kind == "checkpoint":
            ckpt = StageCheckpoint.load(p)
            doc = analyze_schedule(checkpoint=ckpt)
            return _emit(True, "analyze.checkpoint", doc.to_dict(), 0)
        if args.kind == "wrapper":
            doc = analyze_schedule(
                region_name=p.stem, wrapper_source=p.read_text(encoding="utf-8")
            )
            return _emit(True, "analyze.wrapper", doc.to_dict(), 0)
        if args.kind == "ttgir":
            doc = analyze_ttgir_file(p, target=target)
            return _emit(True, "analyze.ttgir", doc.to_dict(), 0)
        if args.kind == "cubin":
            doc = analyze_cubin_file(p, target=target)
            return _emit(True, "analyze.cubin", doc.to_dict(), 0)
        docs = analyze_cache_directory(p, target=target)
        return _emit(
            True,
            "analyze.cache",
            {
                "ttgir": [d.to_dict() for d in docs["ttgir"]],
                "cubin": [d.to_dict() for d in docs["cubin"]],
            },
            0,
        )
    except Exception as exc:
        return _emit(False, f"analyze.{args.kind}", {"error": str(exc)}, 40)


if __name__ == "__main__":
    sys.exit(main())
