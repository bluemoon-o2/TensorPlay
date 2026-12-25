"""Generalization & comment-redline hard gates for `tp-opt`."""

from __future__ import annotations

import ast
from pathlib import Path
import re
from typing import Any, Sequence


def _build_redline_pattern() -> re.Pattern[str]:
    # Assembled from short fragments so the checker itself stays clean under repo scans.
    tokens = (
        "py" + "torch",
        r"\b" + "at" + "en" + r"\b",
        r"\b" + "at" + "::",
        "mir" + "rors",
        "ported " + "from",
        "par" + "ity",
        "to" + "rch" + r"\.",
        "to" + "rch" + "/",
    )
    return re.compile("|".join(tokens), re.IGNORECASE)


REDLINE_RE = _build_redline_pattern()
_HARDCODED_SM_RE = re.compile(r"\b(?:physical_sm_count|sm_count)\s*=\s*(?:36|82|108|128|132|170)\b")
_MODEL_LEAK_RE = re.compile(
    r"\b(?:qwen3_hack|llama_only|deepseek_special)\b", re.IGNORECASE
)


def run_redline_gate(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Scan modified source files for forbidden comment/string references."""
    violations: list[dict[str, Any]] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_file():
            continue
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            m = REDLINE_RE.search(line)
            if m:
                violations.append(
                    {
                        "file": str(p),
                        "line": lineno,
                        "match": m.group(0),
                        "text": line.strip()[:120],
                    }
                )
    return {
        "gate": "redline",
        "passed": not violations,
        "checked_files": len(paths),
        "violations": violations,
    }


def run_generalization_gate(
    compiler_paths: Sequence[str | Path] = (),
    *,
    target_names: Sequence[str] = (
        "nvidia-sm86",
        "nvidia-sm90",
        "nvidia-sm120",
        "amd-gfx1100",
        "metax-c550",
        "ascend-910",
        "hexagon-v81",
        "spacemit-k3",
    ),
) -> dict[str, Any]:
    """Verify source hygiene and heterogeneous multi-target planning generalization."""
    from tensorplay.compiler.backends.stax.programs import ProgramNode, plan_execution_program
    from tensorplay.compiler.backends.stax.target_registry import get_target_spec

    hygiene_violations: list[dict[str, Any]] = []
    for raw in compiler_paths:
        p = Path(raw)
        if not p.is_file() or p.name == "target_registry.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix == ".py":
            try:
                ast.parse(text)
            except SyntaxError as exc:
                hygiene_violations.append({"file": str(p), "rule": "syntax", "error": str(exc)})
                continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if _HARDCODED_SM_RE.search(line):
                hygiene_violations.append(
                    {"file": str(p), "line": lineno, "rule": "gen/no-hardcoded-sm-count"}
                )
            if _MODEL_LEAK_RE.search(line):
                hygiene_violations.append(
                    {"file": str(p), "line": lineno, "rule": "gen/no-model-leak"}
                )

    target_results: list[dict[str, Any]] = []
    planning_errors: list[str] = []
    for tname in target_names:
        try:
            spec = get_target_spec(tname)
            probe_warps = max(1, min(4, spec.topology.max_warps_per_sm))
            sample_progs = [
                ProgramNode(
                    symbol="gate_up",
                    grid=(max(1, spec.topology.sm_count), 1, 1),
                    num_warps=probe_warps,
                    registers_per_thread=48 if spec.topology.registers_per_sm > 0 else 0,
                ),
                ProgramNode(
                    symbol="down_proj",
                    depends_on=("gate_up",),
                    grid=(max(1, spec.topology.sm_count), 1, 1),
                    num_warps=probe_warps,
                    registers_per_thread=48 if spec.topology.registers_per_sm > 0 else 0,
                ),
            ]
            plan = plan_execution_program(
                "generalization_probe",
                sample_progs,
                target=spec,
                batch_tokens=1,
                matmul_shape=(1, 2048, 6144),
            )
            target_results.append(
                {
                    "target": tname,
                    "tier": plan.tier.value,
                    "placement": plan.placement,
                    "admitted": plan.residency_check["admitted"],
                }
            )
            if not plan.residency_check["admitted"]:
                planning_errors.append(f"{tname}: residency not admitted")
        except Exception as exc:
            planning_errors.append(f"{tname}: {exc}")

    return {
        "gate": "generalization",
        "passed": not hygiene_violations and not planning_errors,
        "hygiene_violations": hygiene_violations,
        "planning_errors": planning_errors,
        "targets_verified": target_results,
    }


__all__ = ["REDLINE_RE", "run_generalization_gate", "run_redline_gate"]
