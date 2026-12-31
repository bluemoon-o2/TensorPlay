"""Regression checks for MPS latency comparisons."""

import json
import tempfile
import unittest
from pathlib import Path

from check_mps_performance_regression import (
    compare,
    load_reference,
    median_baseline,
    write_summary,
)


def results(seconds):
    return {
        "benchmark": "mps-operator",
        "suite": "short",
        "dtype": "f32",
        "device": "mps",
        "measurements": [
            {"name": f"case-{i}", "category": "binary",
             "input_shapes": [[1024]], "seconds": value}
            for i, value in enumerate(seconds)
        ],
    }


def reference(seconds):
    payload = results(seconds)
    payload["benchmark"] = "mps-operator-reference"
    payload["side"] = "reference"
    return payload


def history_run(ours, theirs):
    return {"suites": {"mps-operator": results(ours),
                       "mps-operator-reference": reference(theirs)}}


class TestMPSPerformanceRegression(unittest.TestCase):
    def test_overall_speedup_allows_unchanged_cases(self):
        baseline = results([1.0] * 5)
        current = results([0.5, 0.5, 0.5, 0.9, 1.0])
        self.assertEqual(compare(current, baseline, 0.30), [])

    def test_overall_speedup_still_detects_actual_regression(self):
        baseline = results([1.0] * 5)
        current = results([0.5, 0.5, 0.5, 1.0, 1.4])
        violations = compare(current, baseline, 0.30)
        self.assertEqual(len(violations), 1)
        self.assertIn("case-4", violations[0])

    def test_slower_runner_still_detects_relative_regression(self):
        baseline = results([1.0] * 5)
        current = results([2.0, 2.0, 2.0, 2.0, 2.7])
        violations = compare(current, baseline, 0.30)
        self.assertEqual(len(violations), 1)
        self.assertIn("case-4", violations[0])

    def test_uniform_runner_shift_is_normalized(self):
        self.assertEqual(compare(results([2.0] * 5), results([1.0] * 5), 0.30), [])

    def test_history_baseline_is_scaled_by_same_run_reference(self):
        current = results([0.15] * 5)
        baseline = median_baseline(
            current, [history_run([0.05] * 5, [0.1] * 5)], {f"case-{i}": 0.3
                                                           for i in range(5)})
        self.assertAlmostEqual(baseline["measurements"][0]["seconds"], 0.15)
        self.assertEqual(compare(current, baseline, 0.30), [])

    def test_calibrated_baseline_still_detects_regression(self):
        current = results([0.15, 0.15, 0.15, 0.15, 0.2])
        baseline = median_baseline(
            current, [history_run([0.05] * 5, [0.1] * 5)], {f"case-{i}": 0.3
                                                           for i in range(5)})
        violations = compare(current, baseline, 0.30)
        self.assertEqual(len(violations), 1)
        self.assertIn("case-4", violations[0])

    def test_baseline_without_reference_stays_raw(self):
        current = results([0.15] * 5)
        baseline = median_baseline(current, [history_run([0.05] * 5,
                                                         [0.1] * 5)], {})
        self.assertAlmostEqual(baseline["measurements"][0]["seconds"], 0.05)

    def test_load_reference_accepts_paired_operator_format(self):
        paired_ref = results([0.1, 0.2])
        paired_ref["schema_version"] = 1
        paired_ref["side"] = "reference"
        paired_ref["paired"] = True
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mps-operator-reference.json"
            path.write_text(json.dumps(paired_ref), encoding="utf-8")
            loaded = load_reference(path)
            self.assertEqual(loaded, {"case-0": 0.1, "case-1": 0.2})

    def test_load_reference_ignores_ours_side(self):
        ours = results([0.1, 0.2])
        ours["schema_version"] = 1
        ours["side"] = "ours"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mps-operator.json"
            path.write_text(json.dumps(ours), encoding="utf-8")
            self.assertEqual(load_reference(path), {})

    def test_write_summary_formats_max_slowdown_and_two_run_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary.md"
            write_summary(
                out,
                10,
                ["mps-operator/a/seconds: 1.50x", "mps-operator/b/seconds: 1.60x"],
                max_slowdown=0.25,
                first_seen=["mps-operator/a/seconds: 1.50x"],
                confirmed=["mps-operator/b/seconds: 1.60x"],
                calibrated=True,
            )
            text = out.read_text(encoding="utf-8")
            self.assertIn("max 25% slower", text)
            self.assertIn("reference-calibrated", text)
            self.assertIn("## Confirmed regressions", text)
            self.assertIn("## First seen", text)


if __name__ == "__main__":
    unittest.main()
