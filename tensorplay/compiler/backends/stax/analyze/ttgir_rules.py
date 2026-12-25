"""Triton TTGIR static bottleneck analysis (`triton-ttgir-v1`).

Uses balanced-bracket scanning (rather than brittle regexes) to accurately
parse nested multi-line MLIR tensor layout attributes on ``ttg.convert_layout``
and inspects shared-memory and barrier pressure.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import Any

from ..target_registry import TargetSpec, detect_active_target
from .model import (
    AnalysisDocument,
    AnalysisFinding,
    RulePackSpec,
    RuleSpec,
    deduplicate_findings,
)


TTGIR_PACK = RulePackSpec(
    name="triton-ttgir-v1",
    version="1.0",
    subject="ttgir",
    description="Detects layout conversion overhead, shared memory pressure, and barrier density in TTGIR.",
    rules=(
        RuleSpec(
            name="ttgir/convert-layout",
            severity="warning",
            description="Kernel contains ttg.convert_layout instructions that incur shared-memory round-trips or warp shuffles.",
            remedy="Align producer/consumer tile shapes or pin explicit register/shared layouts.",
        ),
        RuleSpec(
            name="ttgir/high-smem-pressure",
            severity="warning",
            description="Shared memory allocation exceeds 50% of SM capacity, capping active waves per SM to 1.",
            remedy="Reduce num_stages, shrink block tiles, or alias disjoint shared-memory lifetimes.",
        ),
        RuleSpec(
            name="ttgir/excessive-barriers",
            severity="info",
            description="High gpu.barrier / async_wait synchronization count may stall warp scheduling.",
            remedy="Overlap async copies across pipeline stages or fuse barrier-separated phases.",
        ),
    ),
)

_TARGET_RE = re.compile(r'"?ttg\.target"?\s*=\s*"([^"]+)"')
_WARPS_RE = re.compile(r'"ttg\.num-warps"\s*=\s*(\d+)')
_CTAS_RE = re.compile(r'"ttg\.num-ctas"\s*=\s*(\d+)')
_SHARED_RE = re.compile(r'"ttg\.shared"\s*=\s*(\d+)')
_FUNC_RE = re.compile(r"tt\.func\s+(?:public\s+)?@([\w.$]+)")


def _scan_balanced(text: str, start: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Scan a balanced bracketed substring starting at ``open_ch``."""
    if start >= len(text) or text[start] != open_ch:
        return "", start
    depth = 0
    idx = start
    while idx < len(text):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1], idx + 1
        idx += 1
    return text[start:], len(text)


def _extract_tensor_layout(tensor_type: str) -> str:
    """Return the trailing encoding attribute inside ``tensor<..., #layout>``."""
    inner = tensor_type.strip()
    if inner.startswith("tensor<") and inner.endswith(">"):
        inner = inner[len("tensor<") : -1]
    depth = 0
    last_comma = -1
    for idx, ch in enumerate(inner):
        if ch in "<{([":
            depth += 1
        elif ch in ">})]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            last_comma = idx
    if last_comma < 0:
        return "default"
    return " ".join(inner[last_comma + 1 :].split())


def parse_convert_layouts(text: str) -> list[tuple[str, str]]:
    """Extract ``(from_layout, to_layout)`` pairs from all ``ttg.convert_layout`` ops."""
    results: list[tuple[str, str]] = []
    pos = 0
    needle = "ttg.convert_layout"
    while True:
        idx = text.find(needle, pos)
        if idx < 0:
            break
        cursor = idx + len(needle)
        # Skip operand and optional attribute dict until ':'
        colon = -1
        while cursor < len(text):
            ch = text[cursor]
            if ch == "{":
                _, cursor = _scan_balanced(text, cursor, "{", "}")
                continue
            if ch == ":":
                colon = cursor
                break
            if ch == "\n":
                break
            cursor += 1
        if colon < 0:
            pos = idx + len(needle)
            continue
        t_start = text.find("tensor<", colon)
        if t_start < 0:
            pos = colon + 1
            continue
        src_type, after_src = _scan_balanced(text, t_start + len("tensor"), "<", ">")
        src_full = "tensor" + src_type
        arrow = text.find("->", after_src)
        if arrow < 0:
            pos = after_src
            continue
        dst_start = text.find("tensor<", arrow)
        if dst_start < 0:
            pos = arrow + 2
            continue
        dst_type, after_dst = _scan_balanced(text, dst_start + len("tensor"), "<", ">")
        dst_full = "tensor" + dst_type
        results.append((_extract_tensor_layout(src_full), _extract_tensor_layout(dst_full)))
        pos = after_dst
    return results


def parse_ttgir_facts(text: str, *, symbol: str | None = None) -> dict[str, Any]:
    """Parse structural facts from a TTGIR textual module."""
    target_m = _TARGET_RE.search(text)
    warps_m = _WARPS_RE.search(text)
    ctas_m = _CTAS_RE.search(text)
    shared_m = _SHARED_RE.search(text)
    func_m = _FUNC_RE.search(text)

    entry_symbol = symbol or (func_m.group(1) if func_m else "unknown_kernel")
    conversions = parse_convert_layouts(text)
    transition_counts = Counter(conversions)
    transitions = [
        {"from": src, "to": dst, "count": count}
        for (src, dst), count in sorted(transition_counts.items())
    ]

    barrier_count = text.count("gpu.barrier") + text.count("ttg.async_wait")
    local_alloc_count = text.count("ttg.local_alloc")
    return {
        "symbol": entry_symbol,
        "ttg_target": target_m.group(1) if target_m else "",
        "num_warps": int(warps_m.group(1)) if warps_m else 4,
        "num_ctas": int(ctas_m.group(1)) if ctas_m else 1,
        "shared_memory_bytes": int(shared_m.group(1)) if shared_m else 0,
        "convert_layout_count": len(conversions),
        "transitions": transitions,
        "local_alloc_count": local_alloc_count,
        "barrier_count": barrier_count,
    }


def analyze_ttgir_text(
    text: str,
    *,
    symbol: str | None = None,
    target: TargetSpec | None = None,
    barrier_threshold: int = 8,
) -> AnalysisDocument:
    """Run `triton-ttgir-v1` rules on one TTGIR module string."""
    resolved_target = target or detect_active_target()
    facts = parse_ttgir_facts(text, symbol=symbol)
    findings: list[AnalysisFinding] = []
    loc = {"symbol": facts["symbol"]}

    if facts["convert_layout_count"] > 0:
        findings.append(
            AnalysisFinding(
                rule="ttgir/convert-layout",
                severity="warning",
                location=loc,
                evidence={
                    "entry_symbol": facts["symbol"],
                    "convert_layouts": facts["convert_layout_count"],
                    "transitions": facts["transitions"],
                },
                remedy=TTGIR_PACK.rules[0].remedy,
            )
        )

    smem_cap = resolved_target.topology.shared_memory_per_sm_bytes
    if smem_cap > 0 and facts["shared_memory_bytes"] * 2 > smem_cap:
        findings.append(
            AnalysisFinding(
                rule="ttgir/high-smem-pressure",
                severity="warning",
                location=loc,
                evidence={
                    "shared_memory_bytes": facts["shared_memory_bytes"],
                    "sm_shared_capacity_bytes": smem_cap,
                },
                remedy=TTGIR_PACK.rules[1].remedy,
            )
        )

    if facts["barrier_count"] >= barrier_threshold:
        findings.append(
            AnalysisFinding(
                rule="ttgir/excessive-barriers",
                severity="info",
                location=loc,
                evidence={
                    "barrier_count": facts["barrier_count"],
                    "threshold": barrier_threshold,
                },
                remedy=TTGIR_PACK.rules[2].remedy,
            )
        )

    return AnalysisDocument(
        subject={"kind": "ttgir", "symbol": facts["symbol"], "target": resolved_target.name},
        packs=(TTGIR_PACK,),
        facts={"programs": [facts]},
        findings=deduplicate_findings(findings),
    )


def analyze_ttgir_file(
    path: str | Path,
    *,
    target: TargetSpec | None = None,
) -> AnalysisDocument:
    p = Path(path)
    return analyze_ttgir_text(
        p.read_text(encoding="utf-8"),
        symbol=p.stem,
        target=target,
    )


__all__ = [
    "TTGIR_PACK",
    "analyze_ttgir_file",
    "analyze_ttgir_text",
    "parse_convert_layouts",
    "parse_ttgir_facts",
]
