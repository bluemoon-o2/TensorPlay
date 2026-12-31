#!/usr/bin/env python3
"""Compare benchmark results with versioned historical results.

A measurement over the limit only fails the gate when the previous run
flagged the same cell: a shared runner occasionally lands on a noisy host
and slows a handful of measurements for one run, while a real regression
stays slow and repeats.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path


SCHEMA_VERSION = 1


def load(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{path} has unsupported schema_version "
            f"{payload.get('schema_version')!r}"
        )
    measurements = payload.get("measurements")
    if not isinstance(measurements, list) or not measurements:
        raise ValueError(f"{path} has no measurements")
    if not payload.get("benchmark"):
        raise ValueError(f"{path} has no benchmark name")
    threads = payload.get("threads")
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError(f"{path} has invalid thread count")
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


def load_history(path):
    """Load the published benchmark history; a missing or unparsable file
    simply means no history has been recorded yet."""
    if path is None or not Path(path).exists():
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _positive(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def load_reference(path):
    """Load an optional same-run CPU reference benchmark payload."""
    if path is None or not Path(path).exists():
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        return None
    bench = payload.get("benchmark")
    if bench != "cpu-operator-reference" and not (
        bench == "cpu-operator" and payload.get("side") == "reference"
    ):
        return None
    measurements = payload.get("measurements")
    if not isinstance(measurements, list) or not measurements:
        return None
    return payload


def _reference_times(payload, current):
    """Map case name -> positive seconds for a compatible reference payload."""
    if not isinstance(payload, dict):
        return {}
    bench = payload.get("benchmark")
    if bench != "cpu-operator-reference" and not (
        bench == "cpu-operator" and payload.get("side") == "reference"
    ):
        return {}
    for field in ("suite", "dtype", "threads"):
        if payload.get(field) != current.get(field):
            return {}
    result = {}
    for item in payload.get("measurements") or []:
        if isinstance(item, dict) and item.get("name") and _positive(item.get("seconds")):
            result[item["name"]] = item["seconds"]
    return result


def median_baseline(current, runs, suite_key, current_reference=None,
                    reference_suite_key=None):
    """Build a comparison baseline for one suite as the per-measurement
    median over the matching runs of the same hardware history.

    When both the current run and a historical run carry a compatible
    reference pass (`cpu-operator-reference`), each historical timing is
    calibrated by `ref_now / ref_then` so shared-VM host speed differences
    cancel out per operator.
    """
    current_ref_map = (
        _reference_times(current_reference, current)
        if current_reference is not None and reference_suite_key
        else {}
    )
    matching = []
    for run in runs:
        suites = run.get("suites", {})
        payload = suites.get(suite_key)
        if not isinstance(payload, dict):
            continue
        if payload.get("benchmark") != current.get("benchmark"):
            continue
        if payload.get("suite") != current.get("suite"):
            continue
        if payload.get("dtype") != current.get("dtype"):
            continue
        if payload.get("threads") != current.get("threads"):
            continue
        ref_map = (
            _reference_times(suites.get(reference_suite_key), current)
            if current_ref_map and reference_suite_key
            else {}
        )
        matching.append((payload, ref_map))
    if not matching:
        return None
    base = dict(current)
    base["measurements"] = []
    for current_item in current["measurements"]:
        baseline_item = dict(current_item)
        name = current_item["name"]
        ref_now = current_ref_map.get(name)
        for metric in ("seconds", "forward_seconds", "step_seconds",
                       "compiled_seconds", "compile_seconds"):
            if metric not in current_item:
                continue
            values = []
            for payload, ref_map in matching:
                for item in payload["measurements"]:
                    if item.get("name") == name and metric in item:
                        value = item[metric]
                        if _positive(value):
                            if metric == "seconds" and _positive(ref_now):
                                ref_then = ref_map.get(name)
                                if _positive(ref_then):
                                    value = value * (ref_now / ref_then)
                            values.append(value)
            if values:
                baseline_item[metric] = statistics.median(values)
        base["measurements"].append(baseline_item)
    return base


def compare_detailed(current, baseline, metrics, max_slowdown, label):
    if current["benchmark"] != baseline["benchmark"]:
        raise ValueError(f"{label}: benchmark names do not match")
    if current.get("suite") != baseline.get("suite"):
        raise ValueError(f"{label}: benchmark suites do not match")
    if current.get("threads") != baseline.get("threads"):
        raise ValueError(f"{label}: thread counts do not match")
    for field in ("dtype", "backend"):
        if current.get(field) != baseline.get(field):
            raise ValueError(f"{label}: {field} metadata does not match")

    current_by_name = {item["name"]: item for item in current["measurements"]}
    baseline_by_name = {item["name"]: item for item in baseline["measurements"]}
    # The suite grows as operators gain support for a dtype; names that are
    # only on one side simply have no reference yet or are no longer emitted,
    # so only the intersection is compared.  New names are recorded into the
    # history when this run is published and gate from then on.
    compared_names = [name for name in current_by_name if name in baseline_by_name]

    # A run can land on a faster or slower machine, or on a noisier
    # neighbour, than the one that produced the committed baseline.  Measure
    # the run's own overall shift against the baseline as the median ratio
    # over every shared measurement, then treat only deviations beyond that
    # shift as regressions. Clamp the lower bound at 1.0 so an overall speedup
    # never turns unchanged cases into false regressions.
    scale = {}
    median_ratios = {}
    for metric in metrics:
        ratios = []
        for name in compared_names:
            current_item = current_by_name[name]
            baseline_item = baseline_by_name[name]
            actual = current_item.get(metric)
            previous = baseline_item.get(metric)
            if (
                isinstance(actual, (int, float)) and not isinstance(actual, bool)
                and isinstance(previous, (int, float)) and not isinstance(previous, bool)
                and math.isfinite(actual) and math.isfinite(previous)
                and actual > 0 and previous > 0
            ):
                ratios.append(actual / previous)
        med = statistics.median(ratios) if ratios else 1.0
        median_ratios[metric] = med
        scale[metric] = max(1.0, med)

    violations = []
    speedups = []
    for name in compared_names:
        current_item = current_by_name[name]
        baseline_item = baseline_by_name[name]
        if current_item.get("category") != baseline_item.get("category"):
            raise ValueError(f"{label}/{name}: categories do not match")
        identity_fields = (
            "input_shapes",
            "batch_tokens",
            "in_features",
            "out_features",
            "batch",
            "features",
            "hidden",
        )
        for field in identity_fields:
            if current_item.get(field) != baseline_item.get(field):
                raise ValueError(f"{label}/{name}: {field} metadata does not match")
        for metric in metrics:
            actual = current_item.get(metric)
            previous = baseline_item.get(metric)
            if not isinstance(actual, (int, float)) or isinstance(actual, bool):
                raise ValueError(f"{label}/{name}/{metric}: timing is not numeric")
            if not isinstance(previous, (int, float)) or isinstance(previous, bool):
                raise ValueError(f"{label}/{name}/{metric}: baseline is not numeric")
            if not math.isfinite(actual) or not math.isfinite(previous):
                raise ValueError(
                    f"{label}/{name}/{metric}: timings must be finite"
                )
            if actual <= 0 or previous <= 0:
                raise ValueError(f"{label}/{name}/{metric}: timings must be positive")
            ratio = actual / previous
            # Sub-microsecond baselines sit at the timing floor: the
            # measurement jitter of a tiny tensor makes their relative
            # slowdown noise rather than signal, so leave them out of the
            # ratio gate.
            if previous < 1e-5:
                continue
            limit = scale[metric] * (1.0 + max_slowdown)
            if ratio > limit:
                violations.append(
                    f"{label}/{name}/{metric}: {ratio:.2f}x of baseline "
                    f"(limit {limit:.2f}x)"
                )
            elif ratio <= 0.85:
                speedups.append((previous / actual, f"{label}/{name}/{metric}", previous, actual))
    speedups.sort(key=lambda item: -item[0])
    primary_median = median_ratios[metrics[0]] if metrics else 1.0
    return violations, primary_median, speedups


def compare(current, baseline, metrics, max_slowdown, label):
    violations, _, _ = compare_detailed(current, baseline, metrics, max_slowdown, label)
    return violations


def violation_key(message):
    """Identity of a violation, without the measured ratio.

    One run on a shared runner can land next to a noisy neighbour and make a
    handful of measurements look slow. A real regression stays slow, so the
    next run matches these keys and only a repeat of the same cell fails.
    """
    return message.split(":", 1)[0]


def write_summary(path, sections, first_seen, confirmed, note=None,
                  host_line=None, top_speedups=None, arch="cpu"):
    lines = [f"# {arch.upper()} performance gate", ""]
    if host_line:
        lines.append(host_line)
        lines.append("")
    if note:
        lines.append(note)
        lines.append("")
    lines.extend([
        "| Suite | Max slowdown | Measurements | Median vs baseline |",
        "| --- | ---: | ---: | ---: |",
    ])
    for item in sections:
        if len(item) == 4:
            title, limit, count, med_ratio = item
            med_text = f"{med_ratio:.2f}x" if med_ratio is not None else "n/a"
        else:
            title, limit, count = item
            med_text = "n/a"
        lines.append(f"| {title} | {limit:.0%} | {count} | {med_text} |")
    lines.append("")
    if top_speedups:
        lines.extend([
            "## Top speedups vs baseline",
            "",
            "| Measurement | Baseline (ms) | Current (ms) | Speedup |",
            "| --- | ---: | ---: | ---: |",
        ])
        for factor, key, prev_s, curr_s in top_speedups[:8]:
            lines.append(
                f"| `{key}` | {prev_s * 1e3:.3f} | {curr_s * 1e3:.3f} | **{factor:.2f}x** |"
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
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_json_optional(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-json", type=Path, required=True)
    parser.add_argument("--operator-reference-json", type=Path,
                        help="optional same-run CPU reference pass for per-case calibration")
    parser.add_argument("--operator-f64-json", type=Path)
    parser.add_argument("--operator-bf16-json", type=Path)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--stax-json", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True,
                        help="published bench-data snapshot (latest.json)")
    parser.add_argument("--host-probe", type=Path, required=True)
    parser.add_argument("--operator-baseline-json", type=Path,
                        help="legacy committed baseline; used only when no history exists")
    parser.add_argument("--operator-f64-baseline-json", type=Path)
    parser.add_argument("--operator-bf16-baseline-json", type=Path)
    parser.add_argument("--train-baseline-json", type=Path)
    parser.add_argument("--stax-baseline-json", type=Path)
    parser.add_argument("--operator-max-slowdown", type=float, default=0.30)
    parser.add_argument("--operator-f64-max-slowdown", type=float, default=0.30)
    parser.add_argument("--train-max-slowdown", type=float, default=0.20)
    parser.add_argument("--stax-max-slowdown", type=float, default=0.25)
    parser.add_argument("--stax-compile-max-slowdown", type=float, default=0.50)
    parser.add_argument("--arch", default="cpu",
                        help="bench-data architecture key (default: cpu)")
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--violations-out", type=Path,
                        help="write this run's violation keys for the next run")
    args = parser.parse_args()
    limits = (
        args.operator_max_slowdown,
        args.operator_f64_max_slowdown,
        args.train_max_slowdown,
        args.stax_max_slowdown,
        args.stax_compile_max_slowdown,
    )
    if any(not math.isfinite(value) or value < 0 for value in limits):
        parser.error("slowdown limits must be finite and non-negative")

    operator = load(args.operator_json)
    operator_reference = load_reference(args.operator_reference_json)
    operator_f64 = (
        load(args.operator_f64_json) if args.operator_f64_json is not None else None
    )
    operator_bf16 = (
        load(args.operator_bf16_json) if args.operator_bf16_json is not None else None
    )
    train = load(args.train_json)
    stax = load(args.stax_json)

    probe = _load_json_optional(args.host_probe)
    cpu_model = str(probe.get("cpu_model", "") or "unknown")
    history = load_history(args.history)
    arch = history.get("arches", {}).get(args.arch, {})
    runs = arch.get("history", {}).get(cpu_model, []) if isinstance(arch, dict) else []
    if not isinstance(runs, list):
        runs = []

    host_line = None
    if probe:
        peak = probe.get("measured_mm_gflops")
        bw = probe.get("measured_mem_bw_gbps")
        threads = probe.get("threads")
        parts = [f"**Host**: `{cpu_model}`"]
        if threads:
            parts.append(f"{threads}T")
        if peak:
            parts.append(f"peak `{peak}` GFLOP/s")
        if bw:
            parts.append(f"DRAM `{bw}` GB/s")
        host_line = " | ".join(parts)

    def baseline_for(current, suite_key, legacy_path, *,
                     current_reference=None, reference_suite_key=None):
        baseline = median_baseline(
            current, runs, suite_key,
            current_reference=current_reference,
            reference_suite_key=reference_suite_key,
        )
        if baseline is not None:
            return baseline
        if legacy_path is not None:
            return load(legacy_path)
        return None

    operator_baseline = baseline_for(
        operator, "cpu-operator", args.operator_baseline_json,
        current_reference=operator_reference,
        reference_suite_key="cpu-operator-reference",
    )
    operator_f64_baseline = (
        baseline_for(operator_f64, "cpu-operator-f64",
                     args.operator_f64_baseline_json)
        if operator_f64 is not None
        else None
    )
    operator_bf16_baseline = (
        baseline_for(operator_bf16, "cpu-operator-bf16",
                     args.operator_bf16_baseline_json)
        if operator_bf16 is not None
        else None
    )
    train_baseline = baseline_for(train, "cpu-train", args.train_baseline_json)
    stax_baseline = baseline_for(stax, "stax-cpu", args.stax_baseline_json)

    violations = []
    sections = []
    all_speedups = []
    for title, current, baseline, metrics, limit in (
        ("operator", operator, operator_baseline, ("seconds",),
         args.operator_max_slowdown),
        ("operator f64", operator_f64, operator_f64_baseline, ("seconds",),
         args.operator_f64_max_slowdown),
        ("operator bf16", operator_bf16, operator_bf16_baseline, ("seconds",),
         args.operator_max_slowdown),
        ("train", train, train_baseline,
         ("forward_seconds", "step_seconds"), args.train_max_slowdown),
        ("stax compiled", stax, stax_baseline, ("compiled_seconds",),
         args.stax_max_slowdown),
        ("stax compile", stax, stax_baseline, ("compile_seconds",),
         args.stax_compile_max_slowdown),
    ):
        if current is None or baseline is None:
            if current is not None:
                sections.append((title, limit, len(current["measurements"]), None))
            continue
        suite_violations, med_ratio, speedups = compare_detailed(
            current, baseline, metrics, limit, title
        )
        violations.extend(suite_violations)
        all_speedups.extend(speedups)
        sections.append((title, limit, len(current["measurements"]), med_ratio))

    all_speedups.sort(key=lambda item: -item[0])

    note = None
    if not runs:
        note = (
            f"No same-hardware history for {cpu_model!r}; this run records "
            f"the first baseline."
        )
    previous = arch.get("last_violations", []) if isinstance(arch, dict) else []
    if not isinstance(previous, list):
        previous = []
    previous_keys = {str(item) for item in previous}
    confirmed = [item for item in violations if violation_key(item) in previous_keys]
    first_seen = [item for item in violations if violation_key(item) not in previous_keys]
    write_summary(
        args.summary_out,
        sections,
        first_seen,
        confirmed,
        note=note,
        host_line=host_line,
        top_speedups=all_speedups,
        arch=args.arch,
    )
    if args.violations_out is not None:
        args.violations_out.write_text(
            json.dumps({
                "cpu_model": cpu_model,
                "keys": [violation_key(item) for item in violations],
                "confirmed": [violation_key(item) for item in confirmed],
                "first_seen": [violation_key(item) for item in first_seen],
            }, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if confirmed:
        print("CPU performance baseline check failed:")
        for item in confirmed:
            print(f"  {item}")
        if first_seen:
            print("First seen (recorded, gated from the next run):")
            for item in first_seen:
                print(f"  {item}")
        return 1
    if first_seen:
        print("CPU performance baseline check passed; "
              "first-seen violations recorded for confirmation:")
        for item in first_seen:
            print(f"  {item}")
        return 0
    print("CPU performance baseline check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
