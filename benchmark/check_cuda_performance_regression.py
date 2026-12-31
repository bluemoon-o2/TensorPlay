#!/usr/bin/env python3
"""Compare CUDA operator benchmark results with same-GPU historical results.

Mirrors the MPS/CPU performance gates:
  - Keys history by GPU device name (`host_probe.device_name` / `device_name`)
    so runs on e.g. RTX 3090 vs RTX 5090 are only compared against identical GPUs.
  - Supports same-run reference calibration (`expected = ours_then * ref_now / ref_then`)
    when `--operator-reference-json` is provided.
  - Clamps overall shift normalization at `max(1.0, median(ratios))` so overall
    speedups never flag unchanged kernels as regressions.
  - Supports two-run confirmation via `--violations-out` + `last_violations`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

SCHEMA_VERSION = 1


def load(path: Path | str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{path} has unsupported schema_version {payload.get('schema_version')!r}"
        )
    if payload.get("benchmark") != "cuda-operator":
        raise ValueError(f"{path} is not a cuda-operator benchmark")
    measurements = payload.get("measurements")
    if not isinstance(measurements, list) or not measurements:
        raise ValueError(f"{path} has no measurements")
    names = []
    for item in measurements:
        if not isinstance(item, dict) or not item.get("name"):
            raise ValueError(f"{path} has an invalid measurement")
        if not item.get("category"):
            raise ValueError(f"{path}/{item['name']} has no category")
        names.append(item["name"])
    if len(names) != len(set(names)):
        raise ValueError(f"{path} has duplicate measurement names")
    return payload


def load_history(path: Path | None) -> dict:
    if path is None or not Path(path).exists():
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def load_reference(path: Path | None) -> dict[str, float]:
    if path is None or not Path(path).exists():
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    benchmark = payload.get("benchmark")
    is_ref = (
        benchmark == "cuda-operator-reference"
        or (benchmark == "cuda-operator" and payload.get("side") == "reference")
    )
    if not is_ref:
        return {}
    reference: dict[str, float] = {}
    for item in payload.get("measurements", []):
        if not isinstance(item, dict) or not item.get("name"):
            continue
        value = item.get("seconds")
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
        ):
            reference[item["name"]] = float(value)
    return reference


def _measurement_seconds(payload: dict | None, name: str) -> float | None:
    if not isinstance(payload, dict):
        return None
    for item in payload.get("measurements", []):
        if item.get("name") != name:
            continue
        value = item.get("seconds")
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
        ):
            return float(value)
        return None
    return None


def median_baseline(current: dict, runs: list[dict], reference: dict[str, float] | None = None):
    matching = []
    for run in runs:
        payload = run.get("suites", {}).get("cuda-operator")
        if not isinstance(payload, dict):
            continue
        if payload.get("benchmark") != current.get("benchmark"):
            continue
        if payload.get("suite") != current.get("suite"):
            continue
        if payload.get("dtype") != current.get("dtype"):
            continue
        if payload.get("device") != current.get("device"):
            continue
        prior_ref = run.get("suites", {}).get("cuda-operator-reference")
        matching.append((payload, prior_ref))
    if not matching:
        return None
    base = dict(current)
    base["measurements"] = []
    for current_item in current["measurements"]:
        name = current_item["name"]
        baseline_item = dict(current_item)
        values = []
        now = reference.get(name) if reference else None
        if now:
            for payload, prior_ref in matching:
                before = _measurement_seconds(payload, name)
                prior = _measurement_seconds(prior_ref, name)
                if before is not None and prior is not None:
                    values.append(before * now / prior)
        if not values:
            for payload, _ in matching:
                before = _measurement_seconds(payload, name)
                if before is not None:
                    values.append(before)
        if values:
            baseline_item["seconds"] = statistics.median(values)
        base["measurements"].append(baseline_item)
    return base


def compare_detailed(current: dict, baseline: dict, max_slowdown: float):
    if current["benchmark"] != baseline["benchmark"]:
        raise ValueError("benchmark names do not match")
    if current.get("suite") != baseline.get("suite"):
        raise ValueError("benchmark suites do not match")
    for field in ("dtype", "device"):
        if current.get(field) != baseline.get(field):
            raise ValueError(f"{field} metadata does not match")

    current_by_name = {item["name"]: item for item in current["measurements"]}
    baseline_by_name = {item["name"]: item for item in baseline["measurements"]}
    compared_names = [name for name in current_by_name if name in baseline_by_name]

    ratios = []
    for name in compared_names:
        actual = current_by_name[name].get("seconds")
        previous = baseline_by_name[name].get("seconds")
        if (
            isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and isinstance(previous, (int, float)) and not isinstance(previous, bool)
            and math.isfinite(actual) and math.isfinite(previous)
            and actual > 0 and previous > 0
        ):
            ratios.append(actual / previous)
    med_ratio = statistics.median(ratios) if ratios else 1.0
    scale = max(1.0, med_ratio)

    violations = []
    speedups = []
    for name in compared_names:
        current_item = current_by_name[name]
        baseline_item = baseline_by_name[name]
        if current_item.get("category") != baseline_item.get("category"):
            raise ValueError(f"{name}: categories do not match")
        if current_item.get("input_shapes") != baseline_item.get("input_shapes"):
            raise ValueError(f"{name}: input_shapes metadata does not match")
        actual = current_item.get("seconds")
        previous = baseline_item.get("seconds")
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            raise ValueError(f"{name}/seconds: timing is not numeric")
        if not isinstance(previous, (int, float)) or isinstance(previous, bool):
            raise ValueError(f"{name}/seconds: baseline is not numeric")
        if not math.isfinite(actual) or not math.isfinite(previous):
            raise ValueError(f"{name}/seconds: timings must be finite")
        if actual <= 0 or previous <= 0:
            raise ValueError(f"{name}/seconds: timings must be positive")
        ratio = actual / previous
        if previous < 1e-5:
            continue
        limit = scale * (1.0 + max_slowdown)
        if ratio > limit:
            violations.append(
                f"cuda-operator/{name}/seconds: {ratio:.2f}x of baseline "
                f"(limit {limit:.2f}x)"
            )
        elif ratio <= 0.85:
            speedups.append((previous / actual, name, previous, actual))
    speedups.sort(key=lambda item: -item[0])
    return violations, med_ratio, speedups


def compare(current: dict, baseline: dict, max_slowdown: float) -> list[str]:
    violations, _, _ = compare_detailed(current, baseline, max_slowdown)
    return violations


def violation_key(message: str) -> str:
    return message.split(":", 1)[0]


def write_summary(
    path: Path,
    count: int,
    first_seen: list[str],
    confirmed: list[str],
    *,
    max_slowdown: float = 0.25,
    note: str | None = None,
    host_line: str | None = None,
    med_ratio: float | None = None,
    top_speedups: list | None = None,
    calibrated: bool = False,
) -> None:
    lines = ["# CUDA performance gate", ""]
    if host_line:
        lines.append(host_line)
        lines.append("")
    if note:
        lines.append(note)
        lines.append("")
    cal_note = " (reference-calibrated)" if calibrated else ""
    med_note = f"; median {med_ratio:.2f}x vs baseline" if med_ratio is not None else ""
    lines.append(
        f"- cuda-operator: max {max_slowdown:.0%} slower; {count} measurements{med_note}{cal_note}"
    )
    lines.append("")
    if top_speedups:
        lines.extend([
            "## Top speedups vs baseline",
            "",
            "| Case | Baseline (ms) | Current (ms) | Speedup |",
            "| --- | ---: | ---: | ---: |",
        ])
        for factor, name, prev_s, curr_s in top_speedups[:8]:
            lines.append(
                f"| `{name}` | {prev_s * 1e3:.3f} | {curr_s * 1e3:.3f} | **{factor:.2f}x** |"
            )
        lines.append("")
    if confirmed or first_seen:
        if confirmed:
            lines.extend(["## Confirmed regressions", ""])
            lines.extend(f"- {item}" for item in confirmed)
            lines.append("")
        if first_seen:
            lines.extend([
                "## First seen (recorded, not failing this run)",
                "",
                "A violation fails the gate once the same measurement is also",
                "over the limit in the next run.",
                "",
            ])
            lines.extend(f"- {item}" for item in first_seen)
    else:
        lines.append("No performance-floor violations detected.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-json", type=Path, required=True)
    parser.add_argument("--operator-reference-json", type=Path, default=None)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--host-probe", type=Path, required=True)
    parser.add_argument("--operator-max-slowdown", type=float, default=0.25)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--violations-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if not math.isfinite(args.operator_max_slowdown) or args.operator_max_slowdown < 0:
        parser.error("slowdown limit must be finite and non-negative")

    current = load(args.operator_json)
    probe = {}
    try:
        probe = json.loads(Path(args.host_probe).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    hardware_key = str(
        probe.get("device_name")
        or current.get("device_name")
        or probe.get("cpu_model")
        or "unknown"
    )
    history = load_history(args.history)
    arch = history.get("arches", {}).get("cuda", {})
    runs = arch.get("history", {}).get(hardware_key, []) if isinstance(arch, dict) else []
    if not isinstance(runs, list):
        runs = []

    host_line = None
    if probe:
        parts = [f"**GPU**: `{hardware_key}`"]
        if probe.get("cuda_version"):
            parts.append(f"CUDA `{probe['cuda_version']}`")
        if probe.get("measured_mm_gflops"):
            parts.append(f"FP16 peak `{probe['measured_mm_gflops']}` GFLOP/s")
        if probe.get("measured_mem_bw_gbps"):
            parts.append(f"HBM `{probe['measured_mem_bw_gbps']}` GB/s")
        host_line = " | ".join(parts)

    reference = load_reference(args.operator_reference_json)
    baseline = median_baseline(current, runs, reference)
    violations: list[str] = []
    med_ratio = None
    speedups: list = []
    note = None
    if baseline is None:
        note = f"No prior CUDA baseline for {hardware_key!r}; recording only."
    else:
        violations, med_ratio, speedups = compare_detailed(
            current, baseline, args.operator_max_slowdown
        )

    previous = arch.get("last_violations", []) if isinstance(arch, dict) else []
    if not isinstance(previous, list):
        previous = []
    previous_keys = {str(item) for item in previous}
    confirmed = [item for item in violations if violation_key(item) in previous_keys]
    first_seen = [item for item in violations if violation_key(item) not in previous_keys]

    write_summary(
        args.summary_out,
        len(current["measurements"]),
        first_seen,
        confirmed,
        max_slowdown=args.operator_max_slowdown,
        note=note,
        host_line=host_line,
        med_ratio=med_ratio,
        top_speedups=speedups,
        calibrated=bool(reference),
    )

    if args.violations_out is not None:
        args.violations_out.parent.mkdir(parents=True, exist_ok=True)
        args.violations_out.write_text(
            json.dumps({
                "hardware_key": hardware_key,
                "keys": [violation_key(item) for item in violations],
                "confirmed": [violation_key(item) for item in confirmed],
                "first_seen": [violation_key(item) for item in first_seen],
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if confirmed:
            print("CUDA performance baseline check failed:")
            for item in confirmed:
                print(f"  {item}")
            return 1
        if first_seen:
            print("CUDA performance gate passed; first-seen violations recorded for confirmation:")
            for item in first_seen:
                print(f"  {item}")
            return 0
        print("CUDA performance gate: OK")
        return 0

    if violations:
        print("\n".join(violations))
        return 1
    print("CUDA performance gate: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
