#!/usr/bin/env python3
"""Merge benchmark result JSONs into a multi-arch site snapshot.

Usage: publish_bench_data.py <results-dir> <output-file> [--arch NAME] [--merge FILE]

The results directory holds the JSON files produced by the CI benchmark
suites. Each run updates one architecture section inside the output file:
``--merge`` carries sections from previous runs forward so that arches
published by different workflows coexist in a single snapshot. The output
keeps a stable structure (schema_version 3 with an ``arches`` map) and, per
architecture, a per-runner history of the most recent runs so the
performance gate can compare a run only against the same hardware model.
"""

import argparse
import datetime
import json
import os
import platform
import sys
from pathlib import Path

HISTORY_LIMIT = 5
_NON_SUITE_STEMS = {"host-probe"}


def load_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"skip {path}: {exc}", file=sys.stderr)
        return None


def _is_non_suite_file(name: str, excluded_names: set[str]) -> bool:
    if name in excluded_names:
        return True
    stem = name[: -len(".json")] if name.endswith(".json") else name
    if stem in _NON_SUITE_STEMS:
        return True
    if stem.endswith("-regression-violations"):
        return True
    return False


def _resolve_hardware_key(arch: str, probe: dict, explicit: str | None) -> str:
    if explicit:
        return explicit
    # Keep CPU & MPS keyed by cpu_model so existing bench-data histories remain
    # continuous; GPU arches (e.g. cuda) key on device_name so distinct GPUs
    # never mix baselines.
    if arch not in ("cpu", "cpu-arm64", "mps"):
        device_name = str(probe.get("device_name", "") or "").strip()
        if device_name:
            return device_name
    return str(probe.get("cpu_model", "") or "unknown")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir")
    parser.add_argument("output_file")
    parser.add_argument("--arch", default=os.environ.get("TP_BENCH_ARCH", "cpu"))
    parser.add_argument("--merge", default=None, help="previous snapshot to update in place")
    parser.add_argument("--baselines-dir", default=None,
                        help="versioned baseline JSONs to embed for on-site comparison")
    parser.add_argument("--host-probe", default=None,
                        help="host_probe.py JSON with hardware facts and measured peak")
    parser.add_argument("--violations-file", default=None,
                        help="performance-gate JSON whose violation keys the next run compares against")
    parser.add_argument("--runner-image", default=None,
                        help="override runner image name recorded in source metadata")
    parser.add_argument("--hardware-key", default=None,
                        help="override per-hardware history bucket key")
    parser.add_argument("--summary-out", default=None,
                        help="optional Markdown summary file describing the published snapshot")
    args = parser.parse_args(argv)

    repository = os.environ.get("GITHUB_REPOSITORY", "bluemoon-o2/TensorPlay")
    run_id = os.environ.get("GITHUB_RUN_ID", "")

    excluded_names: set[str] = set()
    for extra in (args.host_probe, args.violations_file):
        if extra:
            excluded_names.add(os.path.basename(extra))

    suites = {}
    for name in sorted(os.listdir(args.results_dir)):
        if not name.endswith(".json"):
            continue
        if _is_non_suite_file(name, excluded_names):
            continue
        payload = load_json(os.path.join(args.results_dir, name))
        if payload is not None:
            suites[name[: -len(".json")]] = payload

    if not suites:
        print("no benchmark JSON files found", file=sys.stderr)
        return 1

    probe = {}
    if args.host_probe:
        probe = load_json(args.host_probe) or {}
    hardware_key = _resolve_hardware_key(args.arch, probe, args.hardware_key)

    # Prefer the benchmark runner's own architecture and image captured by
    # host_probe.py rather than the publish job's Ubuntu runner environment.
    host_arch = str(probe.get("host_arch") or platform.machine())
    runner_image = str(
        args.runner_image
        or probe.get("runner_image")
        or os.environ.get("ImageOS", "")
    )

    generated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    commit_sha = os.environ.get("GITHUB_SHA", "")
    source = {
        "repository": repository,
        "run_id": run_id,
        "run_url": f"https://github.com/{repository}/actions/runs/{run_id}"
        if run_id
        else "",
        "commit": commit_sha,
        "commit_url": f"https://github.com/{repository}/commit/{commit_sha}"
        if commit_sha
        else "",
        "ref": os.environ.get("GITHUB_REF", ""),
        "event": os.environ.get("GITHUB_EVENT_NAME", ""),
        "runner_image": runner_image,
        "arch": args.arch,
        "host_arch": host_arch,
    }
    run_snapshot = {
        "generated_at": generated_at,
        "source": source,
        "suites": suites,
    }

    snapshot = {"schema_version": 3, "arches": {}}
    previous_arch = {}
    if args.merge:
        previous = load_json(args.merge)
        if isinstance(previous, dict):
            if isinstance(previous.get("arches"), dict):
                snapshot["arches"] = previous["arches"]
                previous_arch = previous["arches"].get(args.arch) or {}
            elif isinstance(previous.get("suites"), dict):
                # Schema v1 snapshot: treat its data as a single-arch entry.
                arch = previous.get("source", {}).get("arch") or "cpu"
                previous_arch = {
                    "generated_at": previous.get("generated_at", ""),
                    "source": previous.get("source", {}),
                    "suites": previous["suites"],
                }
                snapshot["arches"][arch] = previous_arch
    if not isinstance(previous_arch, dict):
        previous_arch = {}

    history = previous_arch.get("history", {})
    if not isinstance(history, dict):
        history = {}
    hw_history = history.get(hardware_key, [])
    if not isinstance(hw_history, list):
        hw_history = []
    hw_history.append(run_snapshot)
    hw_history = hw_history[-HISTORY_LIMIT:]
    history[hardware_key] = hw_history

    arch_snapshot = {
        "generated_at": generated_at,
        "source": source,
        "suites": suites,
        "baselines": previous_arch.get("baselines", {}) if args.arch == "cpu" else {},
        "host": probe,
        "history": history,
    }

    # The performance gate records the cells it flagged so the next run only
    # fails on a repeat of the same measurement; keep the previous list when
    # this publish step has no gate output of its own.
    last_violations = previous_arch.get("last_violations", [])
    if not isinstance(last_violations, list):
        last_violations = []
    if args.violations_file:
        payload = load_json(args.violations_file) or {}
        keys = payload.get("keys") if isinstance(payload, dict) else None
        if isinstance(keys, list):
            last_violations = [str(item) for item in keys]
    arch_snapshot["last_violations"] = last_violations

    if args.baselines_dir and os.path.isdir(args.baselines_dir):
        embedded = {}
        for name in sorted(os.listdir(args.baselines_dir)):
            if not name.endswith(".json"):
                continue
            payload = load_json(os.path.join(args.baselines_dir, name))
            if payload is not None:
                embedded[name[: -len(".json")]] = payload
        arch_snapshot["baselines"] = embedded

    snapshot["arches"][args.arch] = arch_snapshot

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, ensure_ascii=False, separators=(",", ":"))

    if args.summary_out:
        summary_lines = [
            "## Published `bench-data` snapshot",
            "",
            f"- **Arch**: `{args.arch}` (all arches: {', '.join(f'`{a}`' for a in sorted(snapshot['arches']))})",
            f"- **Hardware key**: `{hardware_key}` (history depth: `{len(hw_history)}/{HISTORY_LIMIT}`)",
            f"- **Runner**: `{runner_image or 'unknown'}` (`{host_arch}`)",
            f"- **Suites**: {', '.join(f'`{s}`' for s in sorted(suites))}",
            f"- **Recorded violations**: `{len(last_violations)}`",
        ]
        if commit_sha:
            summary_lines.append(f"- **Commit**: `{commit_sha[:12]}`")
        summary_path = Path(args.summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(
        f"wrote {args.output_file} arches={list(snapshot['arches'])} "
        f"arch={args.arch} hardware={hardware_key!r} suites={list(suites)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
