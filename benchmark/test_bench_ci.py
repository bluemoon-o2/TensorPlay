#!/usr/bin/env python3
"""Unit tests for the Next-Gen Bench CI pipeline.

Covers:
  - CPU regression gate (`check_performance_regression.py`), including
    scale clamping on overall speedups and two-run confirmation.
  - CUDA regression gate (`check_cuda_performance_regression.py`), including
    GPU-keyed history, paired reference calibration, and two-run confirmation.
  - Paired speedup gate (`check_mps_reference_speedup.py`) for CUDA payloads.
  - Multi-arch snapshot publisher (`tools/publish_bench_data.py`), including
    metadata exclusion, runner_image/host_arch provenance from host-probe,
    hardware keying, baselines scoping, and multi-arch merge preservation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCH_DIR = _REPO_ROOT / "benchmark"
_TOOLS_DIR = _REPO_ROOT / "tools"
for _p in (str(_BENCH_DIR), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_cuda_performance_regression as cuda_gate  # noqa: E402
import check_mps_reference_speedup as speedup_gate  # noqa: E402
import check_performance_regression as cpu_gate  # noqa: E402
import publish_bench_data  # noqa: E402


def _cpu_suite(
    seconds: list[float],
    *,
    dtype: str = "f32",
    threads: int = 2,
    side: str = "ours",
) -> dict:
    return {
        "schema_version": 1,
        "benchmark": "cpu-operator",
        "suite": "short",
        "dtype": dtype,
        "device": "cpu",
        "side": side,
        "paired": False,
        "threads": threads,
        "runtime": {
            "runtime": "tensorplay" if side == "ours" else "reference",
            "version": "1.5.0" if side == "ours" else "2.10.0",
            "device": "cpu",
        },
        "measurements": [
            {
                "name": f"op-{i}",
                "category": "binary",
                "input_shapes": [[1024]],
                "seconds": value,
            }
            for i, value in enumerate(seconds)
        ],
    }


def _cuda_suite(
    seconds: list[float],
    *,
    side: str = "ours",
    paired: bool = False,
    dtype: str = "f16",
    device_name: str = "NVIDIA GeForce RTX 3090",
) -> dict:
    return {
        "schema_version": 1,
        "benchmark": "cuda-operator",
        "suite": "short",
        "dtype": dtype,
        "device": "cuda",
        "device_name": device_name,
        "side": side,
        "paired": paired,
        "runtime": {"name": "tensorplay" if side == "ours" else "reference", "version": "1.5.0", "device": "cuda"},
        "measurements": [
            {
                "name": f"kern-{i}",
                "category": "matmul",
                "input_shapes": [[1024, 1024]],
                "seconds": value,
            }
            for i, value in enumerate(seconds)
        ],
    }


class TestCpuRegressionGate(unittest.TestCase):
    def test_overall_speedup_does_not_flag_unchanged_ops(self):
        # 4 ops sped up 2x (ratio 0.5), 1 op unchanged (ratio 1.0).
        # Clamping scale at max(1.0, median) ensures the unchanged op passes.
        baseline = _cpu_suite([0.01] * 5)
        current = _cpu_suite([0.005, 0.005, 0.005, 0.005, 0.01])
        violations, med_ratio, speedups = cpu_gate.compare_detailed(
            current, baseline, ("seconds",), 0.30, "operator"
        )
        self.assertEqual(violations, [])
        self.assertAlmostEqual(med_ratio, 0.5)
        self.assertEqual(len(speedups), 4)

    def test_real_regression_still_detected_during_overall_speedup(self):
        baseline = _cpu_suite([0.01] * 5)
        current = _cpu_suite([0.005, 0.005, 0.005, 0.01, 0.014])
        violations = cpu_gate.compare(current, baseline, ("seconds",), 0.30, "operator")
        self.assertEqual(len(violations), 1)
        self.assertIn("op-4", violations[0])

    def test_cpu_reference_calibration_normalizes_host_shift(self):
        hist_run = {
            "suites": {
                "cpu-operator": _cpu_suite([0.01, 0.02, 0.03, 0.04], side="ours"),
                "cpu-operator-reference": _cpu_suite([0.01, 0.02, 0.03, 0.04], side="reference"),
            }
        }
        # Host is 2x slower today, affecting both TensorPlay and the reference equally.
        current = _cpu_suite([0.02, 0.04, 0.06, 0.08], side="ours")
        current_ref = _cpu_suite([0.02, 0.04, 0.06, 0.08], side="reference")
        baseline = cpu_gate.median_baseline(
            current,
            [hist_run],
            "cpu-operator",
            current_reference=current_ref,
            reference_suite_key="cpu-operator-reference",
        )
        self.assertAlmostEqual(baseline["measurements"][0]["seconds"], 0.02)
        self.assertEqual(cpu_gate.compare(current, baseline, ("seconds",), 0.30, "operator"), [])

        # A real regression on op-3 (2.8x slower while ref is only 2x slower -> 1.4x) is caught.
        regressed = _cpu_suite([0.02, 0.04, 0.06, 0.112], side="ours")
        violations = cpu_gate.compare(regressed, baseline, ("seconds",), 0.30, "operator")
        self.assertEqual(len(violations), 1)
        self.assertIn("op-3", violations[0])

    def test_speedup_gate_supports_cpu_operator_payloads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ours_p = tmp / "cpu-operator.json"
            ref_p = tmp / "cpu-operator-reference.json"
            ours_p.write_text(json.dumps(_cpu_suite([0.001, 0.002], side="ours")), encoding="utf-8")
            ref_p.write_text(json.dumps(_cpu_suite([0.002, 0.004], side="reference")), encoding="utf-8")
            joined = speedup_gate.join(speedup_gate.load(ours_p), speedup_gate.load(ref_p))
            summary = speedup_gate.summarize(joined)
            self.assertAlmostEqual(summary["geomean"], 2.0)
            self.assertEqual(speedup_gate.evaluate(summary, 1.0, 0.5, None), [])
            out_md = tmp / "cpu-speedup.md"
            speedup_gate.write_summary(out_md, summary, [], 1.0, 0.5)
            text = out_md.read_text(encoding="utf-8")
            self.assertIn("# CPU speedup against the reference runtime", text)
            self.assertIn("reference 2.10.0", text)

            # Mismatched thread counts must be rejected.
            bad_ref_p = tmp / "cpu-operator-reference-bad.json"
            bad_ref_p.write_text(
                json.dumps(_cpu_suite([0.002, 0.004], side="reference", threads=4)),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                speedup_gate.join(speedup_gate.load(ours_p), speedup_gate.load(bad_ref_p))


class TestCudaRegressionAndSpeedupGates(unittest.TestCase):
    def test_cuda_reference_calibration_normalizes_host_shift(self):
        hist_run = {
            "suites": {
                "cuda-operator": _cuda_suite([0.001] * 4, side="ours", paired=True),
                "cuda-operator-reference": _cuda_suite([0.002] * 4, side="reference", paired=True),
            }
        }
        current = _cuda_suite([0.002] * 4, side="ours", paired=True)
        now_ref = {f"kern-{i}": 0.004 for i in range(4)}
        baseline = cuda_gate.median_baseline(current, [hist_run], now_ref)
        self.assertAlmostEqual(baseline["measurements"][0]["seconds"], 0.002)
        self.assertEqual(cuda_gate.compare(current, baseline, 0.25), [])

    def test_cuda_two_run_confirmation_cli(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            probe_path = tmp / "host-probe.json"
            probe_path.write_text(
                json.dumps({"cpu_model": "AMD", "device_name": "NVIDIA RTX 5090", "cuda_version": "13.2"}),
                encoding="utf-8",
            )
            op_path = tmp / "cuda-operator.json"
            # kern-3 regressed 1.5x over baseline 0.001s -> 0.0015s
            op_path.write_text(
                json.dumps(_cuda_suite([0.001, 0.001, 0.001, 0.0015], device_name="NVIDIA RTX 5090")),
                encoding="utf-8",
            )
            hist_path = tmp / "latest.json"
            hist_payload = {
                "schema_version": 3,
                "arches": {
                    "cuda": {
                        "history": {
                            "NVIDIA RTX 5090": [
                                {"suites": {"cuda-operator": _cuda_suite([0.001] * 4, device_name="NVIDIA RTX 5090")}}
                            ]
                        },
                        "last_violations": [],
                    }
                },
            }
            hist_path.write_text(json.dumps(hist_payload), encoding="utf-8")

            summary1 = tmp / "summary1.md"
            viol1 = tmp / "viol1.json"
            rc1 = cuda_gate.main([
                "--operator-json", str(op_path),
                "--history", str(hist_path),
                "--host-probe", str(probe_path),
                "--operator-max-slowdown", "0.25",
                "--summary-out", str(summary1),
                "--violations-out", str(viol1),
            ])
            # First-seen violation passes and records key
            self.assertEqual(rc1, 0)
            vdata1 = json.loads(viol1.read_text(encoding="utf-8"))
            self.assertEqual(vdata1["first_seen"], ["cuda-operator/kern-3/seconds"])
            self.assertEqual(vdata1["confirmed"], [])

            # Second run with same violation recorded in history fails
            hist_payload["arches"]["cuda"]["last_violations"] = vdata1["keys"]
            hist_path.write_text(json.dumps(hist_payload), encoding="utf-8")
            rc2 = cuda_gate.main([
                "--operator-json", str(op_path),
                "--history", str(hist_path),
                "--host-probe", str(probe_path),
                "--operator-max-slowdown", "0.25",
                "--summary-out", str(tmp / "summary2.md"),
                "--violations-out", str(tmp / "viol2.json"),
            ])
            self.assertEqual(rc2, 1)

    def test_speedup_gate_supports_cuda_operator_payloads(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ours_p = tmp / "cuda-operator.json"
            ref_p = tmp / "cuda-operator-reference.json"
            ours_p.write_text(json.dumps(_cuda_suite([0.001, 0.002], side="ours", paired=True)), encoding="utf-8")
            ref_p.write_text(json.dumps(_cuda_suite([0.002, 0.004], side="reference", paired=True)), encoding="utf-8")
            joined = speedup_gate.join(speedup_gate.load(ours_p), speedup_gate.load(ref_p))
            summary = speedup_gate.summarize(joined)
            self.assertAlmostEqual(summary["geomean"], 2.0)
            self.assertEqual(speedup_gate.evaluate(summary, 1.0, 0.5, None), [])
            out_md = tmp / "speedup.md"
            speedup_gate.write_summary(out_md, summary, [], 1.0, 0.5)
            self.assertIn("# CUDA speedup against the reference runtime", out_md.read_text(encoding="utf-8"))


class TestPublishBenchData(unittest.TestCase):
    def test_filters_metadata_preserves_runner_provenance_and_merges_arches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res_mps = tmp / "mps-results"
            res_mps.mkdir()
            (res_mps / "host-probe.json").write_text(
                json.dumps({
                    "cpu_model": "Apple M5 Max",
                    "host_arch": "arm64",
                    "runner_image": "macos26",
                    "device_name": "Apple M5 Max",
                }),
                encoding="utf-8",
            )
            (res_mps / "mps-operator.json").write_text(
                json.dumps({"schema_version": 1, "benchmark": "mps-operator", "measurements": []}),
                encoding="utf-8",
            )
            (res_mps / "mps-regression-violations.json").write_text(
                json.dumps({"keys": ["mps-operator/add/seconds"]}),
                encoding="utf-8",
            )

            out1 = tmp / "latest.json"
            summary1 = tmp / "summary.md"
            rc = publish_bench_data.main([
                str(res_mps), str(out1),
                "--arch", "mps",
                "--host-probe", str(res_mps / "host-probe.json"),
                "--violations-file", str(res_mps / "mps-regression-violations.json"),
                "--summary-out", str(summary1),
            ])
            self.assertEqual(rc, 0)
            snap1 = json.loads(out1.read_text(encoding="utf-8"))
            mps = snap1["arches"]["mps"]
            self.assertEqual(mps["source"]["host_arch"], "arm64")
            self.assertEqual(mps["source"]["runner_image"], "macos26")
            self.assertEqual(list(mps["suites"].keys()), ["mps-operator"])
            self.assertEqual(mps["last_violations"], ["mps-operator/add/seconds"])
            self.assertEqual(mps["baselines"], {})
            self.assertIn("Apple M5 Max", mps["history"])
            self.assertIn("mps", summary1.read_text(encoding="utf-8"))

            # Merge CUDA arch without losing MPS arch, keyed by GPU device_name
            res_cuda = tmp / "cuda-results"
            res_cuda.mkdir()
            (res_cuda / "host-probe.json").write_text(
                json.dumps({
                    "cpu_model": "AMD EPYC 9654",
                    "host_arch": "x86_64",
                    "runner_image": "self-hosted-cuda",
                    "device_name": "NVIDIA GeForce RTX 3090",
                }),
                encoding="utf-8",
            )
            (res_cuda / "cuda-operator.json").write_text(
                json.dumps(_cuda_suite([0.001])),
                encoding="utf-8",
            )
            out2 = tmp / "latest2.json"
            rc2 = publish_bench_data.main([
                str(res_cuda), str(out2),
                "--arch", "cuda",
                "--merge", str(out1),
                "--host-probe", str(res_cuda / "host-probe.json"),
            ])
            self.assertEqual(rc2, 0)
            snap2 = json.loads(out2.read_text(encoding="utf-8"))
            self.assertEqual(sorted(snap2["arches"].keys()), ["cuda", "mps"])
            self.assertIn("NVIDIA GeForce RTX 3090", snap2["arches"]["cuda"]["history"])
            self.assertEqual(snap2["arches"]["cuda"]["source"]["runner_image"], "self-hosted-cuda")

    def test_atomic_force_with_lease_orphan_push(self):
        # Verify the exact git orphan --force-with-lease command used in
        # .github/actions/publish-bench-data/action.yml works and rejects races.
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bare = tmp / "origin.git"
            subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }

            def push_orphan(name: str, payload: str, expected_sha: str | None) -> subprocess.CompletedProcess:
                wt = tmp / name
                subprocess.run(["git", "init", "-q", str(wt)], check=True, env=env)
                subprocess.run(["git", "-C", str(wt), "checkout", "-q", "--orphan", "bench-data"], check=True, env=env)
                (wt / "latest.json").write_text(payload, encoding="utf-8")
                subprocess.run(["git", "-C", str(wt), "add", "latest.json"], check=True, env=env)
                subprocess.run(["git", "-C", str(wt), "commit", "-q", "-m", name], check=True, env=env)
                subprocess.run(["git", "-C", str(wt), "remote", "add", "origin", str(bare)], check=True, env=env)
                cmd = ["git", "-C", str(wt), "push"]
                if expected_sha:
                    cmd.append(f"--force-with-lease=refs/heads/bench-data:{expected_sha}")
                cmd.extend(["origin", "bench-data"])
                return subprocess.run(cmd, capture_output=True, text=True, env=env)

            # Initial push creates bench-data
            r1 = push_orphan("wt1", '{"v":1}', None)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            sha1 = subprocess.check_output(
                ["git", "-C", str(bare), "rev-parse", "refs/heads/bench-data"], text=True
            ).strip()

            # CAS push with matching old SHA succeeds
            r2 = push_orphan("wt2", '{"v":2}', sha1)
            self.assertEqual(r2.returncode, 0, r2.stderr)

            # Stale CAS push with outdated sha1 fails instead of clobbering wt2
            r3 = push_orphan("wt3", '{"v":3}', sha1)
            self.assertNotEqual(r3.returncode, 0)


if __name__ == "__main__":
    unittest.main()
