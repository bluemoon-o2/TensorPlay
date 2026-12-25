"""Crash-safe append-only state machine for TensorPlay agent optimization (`tp-opt`).

Persists every transition as an fsynced JSONL event before rewriting the
snapshot ``run.json``, supporting full crash replay, noise-band promotion
decisions, and unwaivable hard gates across Stax, MegaInfer, and backend kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


EVENT_SCHEMA = "tensorplay.opt.event/v1"
RUN_SCHEMA = "tensorplay.opt.run/v1"

PHASES: tuple[str, ...] = ("BASELINE", "S1", "S2", "BLOCKED_USER", "DONE")
LOOP_STAGES: tuple[str, ...] = (
    "PROFILE",
    "PLAN",
    "KERNEL_LOOPS",
    "INTEGRATE",
    "VERIFY_MEASURE",
    "DECIDE",
)
_NEXT_STAGE = {LOOP_STAGES[i]: LOOP_STAGES[i + 1] for i in range(len(LOOP_STAGES) - 1)}

UNWAIVABLE_CHECKS: frozenset[str] = frozenset(
    {"best", "artifact", "hardware", "generalization", "redline", "completion"}
)
MIN_RUNS = 2


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


def summarize_runs(runs: Sequence[float], statistic: str = "median") -> float:
    vals = [float(x) for x in runs]
    if len(vals) < MIN_RUNS:
        raise ValueError(f"measurement requires at least {MIN_RUNS} runs, got {len(vals)}")
    if statistic == "mean":
        return sum(vals) / len(vals)
    if statistic == "median":
        s = sorted(vals)
        mid = len(s) // 2
        return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])
    raise ValueError(f"unsupported statistic {statistic!r}; expected 'median' or 'mean'")


def gain_exceeds_noise(
    new_value: float,
    old_value: float,
    *,
    direction: str,
    noise_pct: float = 2.0,
) -> bool:
    """Return True iff ``new_value`` strictly improves on ``old_value`` outside noise band."""
    margin = max(float(noise_pct), 0.0) / 100.0
    if direction == "higher":
        return float(new_value) > float(old_value) * (1.0 + margin)
    if direction == "lower":
        return float(new_value) < float(old_value) * (1.0 - margin)
    raise ValueError(f"invalid direction {direction!r}; expected 'higher' or 'lower'")


@dataclass(frozen=True)
class MeasurementRecord:
    """Verified benchmark measurement with multi-run self-consistency check."""

    measurement_id: str
    kind: str  # "baseline" | "sota" | "candidate"
    metric: str
    unit: str
    direction: str  # "higher" | "lower"
    runs: tuple[float, ...]
    statistic: str
    value: float
    hardware: str
    numerics: str  # "pass" | "fail"
    boundary: str = "e2e"
    precision: str = "bf16"
    workload: str = "default"
    loop_id: str | None = None
    verified: bool = True

    def __post_init__(self) -> None:
        derived = summarize_runs(self.runs, self.statistic)
        tol = 1e-9 * max(1.0, abs(derived))
        if abs(self.value - derived) > tol:
            raise ValueError(
                f"measurement value={self.value} disagrees with {self.statistic}({self.runs})={derived}"
            )
        if self.numerics not in ("pass", "fail"):
            raise ValueError(f"invalid numerics verdict {self.numerics!r}")
        if self.direction not in ("higher", "lower"):
            raise ValueError(f"invalid direction {self.direction!r}")

    @property
    def promotable(self) -> bool:
        return self.verified and self.numerics == "pass"

    def to_dict(self) -> dict[str, Any]:
        return {
            "measurement_id": self.measurement_id,
            "kind": self.kind,
            "metric": self.metric,
            "unit": self.unit,
            "direction": self.direction,
            "runs": list(self.runs),
            "statistic": self.statistic,
            "value": self.value,
            "hardware": self.hardware,
            "numerics": self.numerics,
            "boundary": self.boundary,
            "precision": self.precision,
            "workload": self.workload,
            "loop_id": self.loop_id,
            "verified": self.verified,
        }


class OptStateMachine:
    """Append-only event-sourced optimization state machine."""

    def __init__(self, workdir: str | Path) -> None:
        self.workdir = Path(workdir)
        self.state_dir = self.workdir / "state"
        self.events_path = self.state_dir / "events.jsonl"
        self.run_path = self.state_dir / "run.json"
        self.lock_path = self.state_dir / ".lock"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state = self._load_or_default()

    def _default_state(self) -> dict[str, Any]:
        return {
            "schema": RUN_SCHEMA,
            "revision": 0,
            "phase": "BASELINE",
            "stage": None,
            "blocked_from": None,
            "task": None,
            "task_sha256": None,
            "policy": {
                "noise_pct": 2.0,
                "no_gain_rounds": 3,
                "max_big_loops": 12,
                "sota_ratio": 0.95,
                "device_model": "",
            },
            "loop": None,
            "loop_counter": 0,
            "no_gain_rounds": 0,
            "measurements": {
                "baseline": None,
                "sota": None,
                "best": None,
                "candidates": [],
            },
            "analysis": {"open_findings": [], "history": []},
            "gates": {},
            "history": [],
            "stop_reason": None,
        }

    def _load_or_default(self) -> dict[str, Any]:
        state = self._default_state()
        if self.run_path.is_file():
            state = json.loads(self.run_path.read_text(encoding="utf-8"))
        if self.events_path.is_file():
            for raw_line in self.events_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                rec = json.loads(raw_line)
                rev = int(rec["revision"])
                if rev <= int(state["revision"]):
                    continue
                if rev != int(state["revision"]) + 1:
                    raise RuntimeError(
                        f"non-contiguous event revision {rev} after {state['revision']}"
                    )
                self._apply_event(state, rec["event"])
                state["revision"] = rev
        return state

    def _append_and_commit(self, event: dict[str, Any]) -> dict[str, Any]:
        with open(self.lock_path, "w", encoding="utf-8") as lock_fp:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
            try:
                self.state = self._load_or_default()
                next_rev = int(self.state["revision"]) + 1
                self._apply_event(self.state, event)
                self.state["revision"] = next_rev

                record = {
                    "schema": EVENT_SCHEMA,
                    "revision": next_rev,
                    "at": _utc_now(),
                    "event": event,
                }
                with open(self.events_path, "a", encoding="utf-8") as ev_fp:
                    ev_fp.write(_canonical(record) + "\n")
                    ev_fp.flush()
                    os.fsync(ev_fp.fileno())

                tmp = self.run_path.with_suffix(".json.tmp")
                tmp.write_text(
                    json.dumps(self.state, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                os.replace(tmp, self.run_path)
                return dict(self.state)
            finally:
                fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)

    def _apply_event(self, state: dict[str, Any], event: Mapping[str, Any]) -> None:
        etype = str(event["type"])
        phase = state["phase"]
        if phase == "DONE" and etype not in ("record_gate", "record_analysis"):
            raise RuntimeError(f"event {etype!r} rejected in terminal DONE phase")

        if etype == "freeze_task":
            if state["task"] is not None:
                raise RuntimeError("task contract is already frozen")
            task = dict(event["task"])
            state["task"] = task
            state["task_sha256"] = _sha256_obj(task)
            if "policy" in event:
                state["policy"].update(event["policy"])
        elif etype == "record_measurement":
            rec = dict(event["measurement"])
            kind = rec["kind"]
            base = state["measurements"]["baseline"]
            if base is not None and kind != "baseline":
                for field_name in ("metric", "unit", "direction", "boundary", "precision", "workload"):
                    if rec[field_name] != base[field_name]:
                        raise RuntimeError(
                            f"measurement mismatch on {field_name}: {rec[field_name]!r} vs baseline {base[field_name]!r}"
                        )
            dev_model = state["policy"].get("device_model", "")
            if dev_model and dev_model.lower() not in rec["hardware"].lower():
                raise RuntimeError(
                    f"hardware mismatch: expected {dev_model!r}, got {rec['hardware']!r}"
                )
            if kind == "baseline":
                state["measurements"]["baseline"] = rec
                if state["measurements"]["best"] is None and rec["verified"] and rec["numerics"] == "pass":
                    state["measurements"]["best"] = rec
            elif kind == "sota":
                state["measurements"]["sota"] = rec
            else:
                state["measurements"]["candidates"].append(rec)
                cur_best = state["measurements"]["best"]
                if rec["verified"] and rec["numerics"] == "pass":
                    if cur_best is None or gain_exceeds_noise(
                        rec["value"],
                        cur_best["value"],
                        direction=rec["direction"],
                        noise_pct=state["policy"]["noise_pct"],
                    ):
                        state["measurements"]["best"] = rec
        elif etype == "start_s1":
            if state["measurements"]["baseline"] is None:
                raise RuntimeError("cannot start S1 without a verified baseline measurement")
            state["phase"] = "S1"
        elif etype == "start_loop":
            if state["phase"] not in ("S1", "S2"):
                raise RuntimeError(f"cannot start loop in phase {state['phase']!r}")
            state["loop_counter"] = int(state["loop_counter"]) + 1
            lid = f"g{state['loop_counter']:03d}"
            state["loop"] = {
                "id": lid,
                "baseline_best": state["measurements"]["best"],
                "candidates": [],
                "status": "open",
            }
            state["stage"] = "PROFILE"
        elif etype == "advance_stage":
            cur = state["stage"]
            if cur not in _NEXT_STAGE:
                raise RuntimeError(f"cannot advance from stage {cur!r}")
            state["stage"] = _NEXT_STAGE[cur]
        elif etype == "record_analysis":
            summary = dict(event["analysis"])
            state["analysis"]["open_findings"] = list(summary.get("open_findings", []))
            state["analysis"]["history"].append(summary)
        elif etype == "record_gate":
            gate_name = str(event["gate"])
            state["gates"][gate_name] = {
                "passed": bool(event["passed"]),
                "details": dict(event.get("details", {})),
            }
        elif etype == "close_loop":
            loop = state["loop"]
            if loop is None:
                raise RuntimeError("no active loop to close")
            prev_best = loop.get("baseline_best")
            cur_best = state["measurements"]["best"]
            gained = False
            if prev_best is not None and cur_best is not None:
                gained = gain_exceeds_noise(
                    cur_best["value"],
                    prev_best["value"],
                    direction=cur_best["direction"],
                    noise_pct=state["policy"]["noise_pct"],
                )
            if gained:
                state["no_gain_rounds"] = 0
            else:
                state["no_gain_rounds"] = int(state["no_gain_rounds"]) + 1

            loop["status"] = "closed"
            loop["gained"] = gained
            state["history"].append(loop)
            state["loop"] = None
            state["stage"] = None

            # Evaluate phase progression & stop rules.
            if state["phase"] == "S1":
                sota = state["measurements"]["sota"]
                ratio = float(state["policy"]["sota_ratio"])
                if sota is None or (
                    cur_best is not None
                    and (
                        (cur_best["direction"] == "higher" and cur_best["value"] >= sota["value"] * ratio)
                        or (cur_best["direction"] == "lower" and cur_best["value"] <= sota["value"] / max(ratio, 1e-9))
                    )
                ):
                    state["phase"] = "S2"
            elif state["phase"] == "S2":
                if state["no_gain_rounds"] >= int(state["policy"]["no_gain_rounds"]):
                    state["phase"] = "DONE"
                    state["stop_reason"] = "no_gain"
                elif state["loop_counter"] >= int(state["policy"]["max_big_loops"]):
                    state["phase"] = "DONE"
                    state["stop_reason"] = "max_loops"
        elif etype == "finish":
            for req in ("generalization", "redline"):
                gate = state["gates"].get(req)
                if gate is not None and not gate["passed"]:
                    raise RuntimeError(f"cannot finish: unwaivable gate {req!r} failed")
            state["phase"] = "DONE"
            state["stop_reason"] = str(event.get("reason", "completed"))
        else:
            raise ValueError(f"unknown event type {etype!r}")

    # Public command helpers
    def freeze_task(self, task: Mapping[str, Any], *, policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
        ev: dict[str, Any] = {"type": "freeze_task", "task": dict(task)}
        if policy:
            ev["policy"] = dict(policy)
        return self._append_and_commit(ev)

    def record_measurement(self, record: MeasurementRecord) -> dict[str, Any]:
        return self._append_and_commit({"type": "record_measurement", "measurement": record.to_dict()})

    def start_s1(self) -> dict[str, Any]:
        return self._append_and_commit({"type": "start_s1"})

    def start_loop(self) -> dict[str, Any]:
        return self._append_and_commit({"type": "start_loop"})

    def advance_stage(self) -> dict[str, Any]:
        return self._append_and_commit({"type": "advance_stage"})

    def record_analysis(self, analysis: Mapping[str, Any]) -> dict[str, Any]:
        return self._append_and_commit({"type": "record_analysis", "analysis": dict(analysis)})

    def record_gate(self, gate: str, passed: bool, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._append_and_commit(
            {"type": "record_gate", "gate": gate, "passed": bool(passed), "details": dict(details or {})}
        )

    def close_loop(self) -> dict[str, Any]:
        return self._append_and_commit({"type": "close_loop"})

    def finish(self, reason: str = "target_met") -> dict[str, Any]:
        return self._append_and_commit({"type": "finish", "reason": reason})


__all__ = [
    "EVENT_SCHEMA",
    "LOOP_STAGES",
    "MIN_RUNS",
    "PHASES",
    "RUN_SCHEMA",
    "UNWAIVABLE_CHECKS",
    "MeasurementRecord",
    "OptStateMachine",
    "gain_exceeds_noise",
    "summarize_runs",
]
