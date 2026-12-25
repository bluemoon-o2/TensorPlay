"""Core data model, canonical fingerprinting, and diffing for Stax static analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..checkpoint import canonical_json, sha256_canonical


ANALYSIS_SCHEMA = "tensorplay.stax.analysis/v1"
ANALYSIS_DIFF_SCHEMA = "tensorplay.stax.analysis-diff/v1"
RULESET_SCHEMA = "tensorplay.stax.analysis-ruleset/v1"

SEVERITIES: tuple[str, ...] = ("info", "warning", "error")
_SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2}


def finding_fingerprint(
    rule: str,
    location: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> str:
    """Compute a purely structural SHA-256 fingerprint for a finding."""
    return sha256_canonical(
        {
            "rule": rule,
            "location": dict(location),
            "evidence": dict(evidence),
        }
    )


@dataclass(frozen=True)
class RuleSpec:
    """Metadata describing a static analysis rule."""

    name: str
    severity: str
    description: str
    remedy: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "severity": self.severity,
            "description": self.description,
            "remedy": self.remedy,
        }


@dataclass(frozen=True)
class RulePackSpec:
    """Metadata describing a versioned group of analysis rules."""

    name: str
    version: str
    subject: str
    description: str
    rules: tuple[RuleSpec, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "subject": self.subject,
            "description": self.description,
            "rules": [r.to_dict() for r in self.rules],
        }


@dataclass(frozen=True)
class AnalysisFinding:
    """A single deduplicated static bottleneck finding."""

    rule: str
    severity: str
    location: dict[str, Any]
    evidence: dict[str, Any]
    remedy: str
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.severity not in _SEVERITY_RANK:
            raise ValueError(f"invalid severity {self.severity!r}")
        if not self.fingerprint:
            object.__setattr__(
                self,
                "fingerprint",
                finding_fingerprint(self.rule, self.location, self.evidence),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity,
            "location": dict(self.location),
            "evidence": dict(self.evidence),
            "remedy": self.remedy,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class AnalysisDocument:
    """Canonical static analysis report across schedule, TTGIR, or CUBIN subjects."""

    subject: dict[str, Any]
    packs: tuple[RulePackSpec, ...]
    facts: dict[str, Any]
    findings: tuple[AnalysisFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        by_severity = {sev: 0 for sev in SEVERITIES}
        by_rule: dict[str, int] = {}
        for f in self.findings:
            by_severity[f.severity] += 1
            by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
        return {
            "schema": ANALYSIS_SCHEMA,
            "subject": dict(self.subject),
            "ruleset": {
                "schema": RULESET_SCHEMA,
                "packs": [p.to_dict() for p in self.packs],
            },
            "facts": dict(self.facts),
            "findings": [f.to_dict() for f in self.findings],
            "summary": {
                "total": len(self.findings),
                "by_severity": by_severity,
                "by_rule": dict(sorted(by_rule.items())),
            },
        }


def deduplicate_findings(
    findings: Sequence[AnalysisFinding],
) -> tuple[AnalysisFinding, ...]:
    """Deduplicate by structural fingerprint and sort deterministically."""
    unique: dict[str, AnalysisFinding] = {}
    for item in findings:
        unique.setdefault(item.fingerprint, item)
    ordered = sorted(
        unique.values(),
        key=lambda f: (
            _SEVERITY_RANK[f.severity],
            f.rule,
            canonical_json(f.location),
            f.fingerprint,
        ),
    )
    return tuple(ordered)


def diff_analyses(
    before: AnalysisDocument,
    after: AnalysisDocument,
) -> dict[str, Any]:
    """Diff two analysis reports of the same subject kind by finding fingerprint."""
    b_kind = before.subject.get("kind")
    a_kind = after.subject.get("kind")
    if b_kind != a_kind:
        raise ValueError(f"cannot diff mismatched analysis kinds: {b_kind!r} vs {a_kind!r}")

    b_map = {f.fingerprint: f for f in before.findings}
    a_map = {f.fingerprint: f for f in after.findings}
    added = [a_map[fp].to_dict() for fp in sorted(set(a_map) - set(b_map))]
    removed = [b_map[fp].to_dict() for fp in sorted(set(b_map) - set(a_map))]
    unchanged = len(set(a_map) & set(b_map))

    metric_deltas = _compute_metric_deltas(b_kind, before.facts, after.facts)
    return {
        "schema": ANALYSIS_DIFF_SCHEMA,
        "kind": b_kind,
        "added": added,
        "removed": removed,
        "unchanged_count": unchanged,
        "metric_deltas": metric_deltas,
    }


def _compute_metric_deltas(
    kind: str,
    before_facts: Mapping[str, Any],
    after_facts: Mapping[str, Any],
) -> dict[str, Any]:
    tracked: dict[str, tuple[str, ...]] = {
        "schedule": ("launch_count", "standalone_elementwise_count", "workspace_bytes"),
        "ttgir": ("convert_layout_count", "num_warps", "shared_memory_bytes", "barrier_count"),
        "cubin": (
            "registers",
            "stack_frame_bytes",
            "local_loads",
            "local_stores",
            "shared_memory_bytes",
            "waves_per_sm",
            "ld_global_128",
            "ld_global_64",
            "ld_global_32_or_less",
            "tma_bulk_loads",
            "pdl_wait_count",
            "pdl_launch_dependents_count",
            "bar_sync_count",
            "instruction_count",
        ),
    }
    keys = tracked.get(kind, ())
    deltas: dict[str, Any] = {}
    b_items = _index_programs(before_facts)
    a_items = _index_programs(after_facts)
    for sym in sorted(set(b_items) | set(a_items)):
        bi = b_items.get(sym, {})
        ai = a_items.get(sym, {})
        sym_delta: dict[str, Any] = {}
        for key in keys:
            bv = bi.get(key)
            av = ai.get(key)
            if isinstance(bv, (int, float)) and isinstance(av, (int, float)) and bv != av:
                sym_delta[key] = {"before": bv, "after": av, "delta": av - bv}
        if sym_delta:
            deltas[sym] = sym_delta
    return deltas


def _index_programs(facts: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    programs = facts.get("programs")
    if isinstance(programs, list):
        out: dict[str, Mapping[str, Any]] = {}
        for idx, item in enumerate(programs):
            if isinstance(item, Mapping):
                sym = str(item.get("symbol", item.get("name", f"program_{idx}")))
                out[sym] = item
        return out
    return {"summary": facts}


__all__ = [
    "ANALYSIS_DIFF_SCHEMA",
    "ANALYSIS_SCHEMA",
    "RULESET_SCHEMA",
    "SEVERITIES",
    "AnalysisDocument",
    "AnalysisFinding",
    "RulePackSpec",
    "RuleSpec",
    "deduplicate_findings",
    "diff_analyses",
    "finding_fingerprint",
]
