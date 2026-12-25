"""Schedule & launch-graph static bottleneck rules (`schedule-v1`)."""

from __future__ import annotations

import ast
from typing import Any, Mapping, Sequence

from ..checkpoint import StageCheckpoint
from .model import (
    AnalysisDocument,
    AnalysisFinding,
    RulePackSpec,
    RuleSpec,
    deduplicate_findings,
)


SCHEDULE_PACK = RulePackSpec(
    name="schedule-v1",
    version="1.0",
    subject="schedule",
    description="Detects missed fusion, launch fragmentation, and workspace bloat in Stax schedules.",
    rules=(
        RuleSpec(
            name="schedule/unfused-concat",
            severity="warning",
            description="Standalone concat/cat kernel materializes an intermediate buffer.",
            remedy="Fold concat inputs directly into consumer indexing or allocate a shared output view.",
        ),
        RuleSpec(
            name="schedule/unfused-slice",
            severity="warning",
            description="Standalone slice/narrow copy launches a separate memory-bound kernel.",
            remedy="Use zero-copy strided/subspan views instead of copying slices.",
        ),
        RuleSpec(
            name="schedule/standalone-elementwise",
            severity="warning",
            description="Kernel launch performs only pointwise elementwise arithmetic.",
            remedy="Fuse into an adjacent GEMM epilogue, reduction, or persistent megakernel wave.",
        ),
        RuleSpec(
            name="schedule/standalone-reduce",
            severity="warning",
            description="Standalone reduction or normalization kernel runs outside neighboring compute.",
            remedy="Fuse normalization stats/apply with preceding residual add or following projection.",
        ),
        RuleSpec(
            name="schedule/workspace-bloat",
            severity="warning",
            description="Region workspace exceeds target threshold without cross-bucket static reuse.",
            remedy="Enable Stax multi-bucket shared static scratch pool and exact lifetime buffer reuse.",
        ),
        RuleSpec(
            name="schedule/launch-fragmentation",
            severity="info",
            description="High kernel launch count dominated by small standalone memory-bound kernels.",
            remedy="Elevate region to ProgramGraph PDL wave or persistent cooperative megakernel.",
        ),
    ),
)

_ELEMENTWISE_TOKENS = (
    "pointwise",
    "elementwise",
    "add",
    "sub",
    "mul",
    "div",
    "silu",
    "gelu",
    "relu",
    "sigmoid",
    "tanh",
    "exp",
    "cast",
    "triton_poi_",
)
_REDUCE_TOKENS = (
    "reduction",
    "reduce",
    "norm",
    "rmsnorm",
    "layernorm",
    "softmax",
    "triton_red_",
    "triton_per_",
)


def _extract_launches_from_wrapper_source(source: str) -> list[dict[str, Any]]:
    """Statically parse a generated Stax wrapper module for kernel launches and allocations."""
    tree = ast.parse(source)
    launches: list[dict[str, Any]] = []
    allocs: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "run":
                if isinstance(func.value, ast.Name):
                    launches.append(
                        {
                            "name": func.value.id,
                            "op": func.value.id,
                            "kind": _classify_kernel_name(func.value.id),
                            "lineno": getattr(node, "lineno", 0),
                        }
                    )
            elif isinstance(func, ast.Name) and func.id.startswith(("empty_strided", "empty")):
                allocs.append({"call": func.id, "lineno": getattr(node, "lineno", 0)})
    return launches


def _classify_kernel_name(name: str) -> str:
    low = name.lower()
    if "concat" in low or low.endswith("_cat") or ".cat" in low:
        return "concat"
    if "slice" in low or "narrow" in low:
        return "slice"
    if any(tok in low for tok in ("mm", "gemm", "matmul", "bmm", "conv", "sdpa", "attention")):
        return "compute"
    if any(tok in low for tok in _REDUCE_TOKENS):
        return "reduce"
    if any(tok in low for tok in _ELEMENTWISE_TOKENS):
        return "elementwise"
    return "other"


def analyze_schedule(
    *,
    region_name: str = "region",
    nodes: Sequence[Mapping[str, Any]] | None = None,
    checkpoint: StageCheckpoint | None = None,
    wrapper_source: str | None = None,
    workspace_bytes: int = 0,
    workspace_threshold_bytes: int = 64 * 1024 * 1024,
) -> AnalysisDocument:
    """Run `schedule-v1` static rules over scheduler nodes, checkpoint, or wrapper code."""
    entries: list[dict[str, Any]] = []
    if checkpoint is not None:
        region_name = checkpoint.region_name
        if checkpoint.generated_source and wrapper_source is None:
            wrapper_source = checkpoint.generated_source
        for item in checkpoint.nodes:
            op = str(item.get("op", item.get("target", item.get("name", ""))))
            kind = str(item.get("kind") or _classify_kernel_name(op))
            entries.append(
                {
                    "name": str(item.get("name", op)),
                    "op": op,
                    "kind": kind,
                }
            )
    if nodes is not None:
        for item in nodes:
            op = str(item.get("op", item.get("target", item.get("name", ""))))
            kind = str(item.get("kind") or _classify_kernel_name(op))
            entries.append(
                {
                    "name": str(item.get("name", op)),
                    "op": op,
                    "kind": kind,
                }
            )
    if wrapper_source is not None and not entries:
        entries.extend(_extract_launches_from_wrapper_source(wrapper_source))

    findings: list[AnalysisFinding] = []
    elem_count = 0
    red_count = 0

    for idx, entry in enumerate(entries):
        kind = entry["kind"]
        loc = {"region": region_name, "index": idx, "kernel": entry["name"]}
        if kind == "concat":
            findings.append(
                AnalysisFinding(
                    rule="schedule/unfused-concat",
                    severity="warning",
                    location=loc,
                    evidence={"op": entry["op"]},
                    remedy=SCHEDULE_PACK.rules[0].remedy,
                )
            )
        elif kind == "slice":
            findings.append(
                AnalysisFinding(
                    rule="schedule/unfused-slice",
                    severity="warning",
                    location=loc,
                    evidence={"op": entry["op"]},
                    remedy=SCHEDULE_PACK.rules[1].remedy,
                )
            )
        elif kind == "elementwise":
            elem_count += 1
            findings.append(
                AnalysisFinding(
                    rule="schedule/standalone-elementwise",
                    severity="warning",
                    location=loc,
                    evidence={"op": entry["op"]},
                    remedy=SCHEDULE_PACK.rules[2].remedy,
                )
            )
        elif kind == "reduce":
            red_count += 1
            findings.append(
                AnalysisFinding(
                    rule="schedule/standalone-reduce",
                    severity="warning",
                    location=loc,
                    evidence={"op": entry["op"]},
                    remedy=SCHEDULE_PACK.rules[3].remedy,
                )
            )

    if workspace_bytes > workspace_threshold_bytes:
        findings.append(
            AnalysisFinding(
                rule="schedule/workspace-bloat",
                severity="warning",
                location={"region": region_name},
                evidence={
                    "workspace_bytes": int(workspace_bytes),
                    "threshold_bytes": int(workspace_threshold_bytes),
                },
                remedy=SCHEDULE_PACK.rules[4].remedy,
            )
        )

    total = len(entries)
    small_count = elem_count + red_count
    if total >= 8 and small_count * 2 >= total:
        findings.append(
            AnalysisFinding(
                rule="schedule/launch-fragmentation",
                severity="info",
                location={"region": region_name},
                evidence={
                    "launch_count": total,
                    "standalone_elementwise_count": elem_count,
                    "standalone_reduce_count": red_count,
                },
                remedy=SCHEDULE_PACK.rules[5].remedy,
            )
        )

    facts = {
        "region": region_name,
        "launch_count": total,
        "standalone_elementwise_count": elem_count,
        "standalone_reduce_count": red_count,
        "workspace_bytes": int(workspace_bytes),
        "programs": [
            {
                "symbol": region_name,
                "launch_count": total,
                "standalone_elementwise_count": elem_count,
                "workspace_bytes": int(workspace_bytes),
            }
        ],
    }
    return AnalysisDocument(
        subject={"kind": "schedule", "region": region_name},
        packs=(SCHEDULE_PACK,),
        facts=facts,
        findings=deduplicate_findings(findings),
    )


__all__ = ["SCHEDULE_PACK", "analyze_schedule"]
