"""Closed-loop hardware-in-the-loop autonomous optimization runner for ``tp-opt``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Sequence

import tensorplay as tp

from .gates import run_generalization_gate
from .state import MeasurementRecord, OptStateMachine, gain_exceeds_noise
from .worktree import FileGpuLease


@dataclass(frozen=True)
class CandidateVariant:
    """One concrete optimization hypothesis to evaluate inside the S2 loop."""

    name: str
    hypothesis: str
    run_fn: Callable[[], tp.Tensor]
    compiled_kernel_getter: Callable[[], Any] | None = None


def _measure_runs_us(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iters_per_run: int = 30,
    num_runs: int = 5,
    is_cuda: bool = True,
) -> tuple[float, ...]:
    with tp.inference_mode():
        for _ in range(warmup):
            fn()
        if is_cuda and tp.cuda.is_available():
            tp.cuda.synchronize()
        samples: list[float] = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            for _ in range(iters_per_run):
                fn()
            if is_cuda and tp.cuda.is_available():
                tp.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e6 / iters_per_run)
    return tuple(round(s, 3) for s in samples)


def run_autonomous_opt_loop(
    *,
    workdir: str | Path,
    workload_name: str,
    baseline_fn: Callable[[], tp.Tensor],
    candidates: Sequence[CandidateVariant],
    reference_fn: Callable[[], tp.Tensor] | None = None,
    device_index: int = 0,
    noise_pct: float = 2.0,
    max_rel_err: float = 2e-2,
    warmup: int = 10,
    iters_per_run: int = 30,
    num_runs: int = 5,
    use_gpu_lease: bool = True,
) -> dict[str, Any]:
    """Execute the full ``S0 -> S1 -> S2 -> S3`` state-machine optimization loop.

    Enforces:
      1. Exclusive physical GPU lease (when CUDA is active and ``use_gpu_lease`` is True).
      2. Numerical accuracy verification against ``reference_fn`` (or ``baseline_fn``).
      3. Multi-run median timing with statistical noise-band admission.
      4. Static CUBIN SASS bottleneck audit when a compiled Triton kernel is exposed.
      5. Cross-target generalization gate before closing ``S3``.
    """
    from tensorplay.compiler.backends.stax.analyze import analyze_compiled_triton_kernel

    is_cuda = tp.cuda.is_available()
    hw_name = (
        tp.cuda.get_device_name(device_index) if is_cuda else "cpu"
    )
    sm = OptStateMachine(workdir)

    def _body() -> dict[str, Any]:
        sm.freeze_task(
            {"workload": workload_name, "metric": "latency_us", "direction": "lower"},
            policy={
                "noise_pct": noise_pct,
                "max_rel_err": max_rel_err,
                "device_model": hw_name,
                "no_gain_rounds": max(2, len(candidates)),
            },
        )
        with tp.inference_mode():
            ref_out = (reference_fn or baseline_fn)()
            if is_cuda:
                tp.cuda.synchronize()
            ref_f = ref_out.float()
            ref_scale = max(float(ref_f.abs().max().item()), 1.0)

        base_runs = _measure_runs_us(
            baseline_fn,
            warmup=warmup,
            iters_per_run=iters_per_run,
            num_runs=num_runs,
            is_cuda=is_cuda,
        )
        base_med = float(statistics.median(base_runs))
        sm.record_measurement(
            MeasurementRecord(
                measurement_id="baseline",
                kind="baseline",
                metric="latency_us",
                unit="us",
                direction="lower",
                runs=base_runs,
                statistic="median",
                value=base_med,
                hardware=hw_name,
                numerics="pass",
            )
        )
        sm.start_s1()

        best_val = base_med
        best_name = "baseline"
        trial_reports: list[dict[str, Any]] = []

        for idx, cand in enumerate(candidates, start=1):
            loop_state = sm.start_loop()
            loop_id = str(loop_state["loop"]["id"])
            sm.advance_stage()  # implement
            sm.advance_stage()  # verify
            with tp.inference_mode():
                cand_out = cand.run_fn()
                if is_cuda:
                    tp.cuda.synchronize()
                rel_err = float((cand_out.float() - ref_f).abs().max().item()) / ref_scale
            numerics_ok = rel_err <= max_rel_err

            sm.advance_stage()  # benchmark
            cand_runs = _measure_runs_us(
                cand.run_fn,
                warmup=warmup,
                iters_per_run=iters_per_run,
                num_runs=num_runs,
                is_cuda=is_cuda,
            )
            cand_med = float(statistics.median(cand_runs))

            sm.advance_stage()  # analyze
            sass_summary: dict[str, Any] = {}
            if cand.compiled_kernel_getter is not None:
                ck = cand.compiled_kernel_getter()
                if ck is not None:
                    docs = analyze_compiled_triton_kernel(ck)
                    cubin_doc = docs.get("cubin")
                    if cubin_doc is not None:
                        progs = cubin_doc.to_dict().get("facts", {}).get("programs", [])
                        if progs:
                            p0 = progs[0]
                            sass_summary = {
                                "registers": p0.get("registers"),
                                "stack_frame_bytes": p0.get("stack_frame_bytes"),
                                "ld_global_128": p0.get("ld_global_128"),
                                "findings": [f.rule for f in cubin_doc.findings],
                            }

            sm.advance_stage()  # decide
            admitted = numerics_ok and gain_exceeds_noise(
                cand_med, best_val, direction="lower", noise_pct=noise_pct
            )
            sm.record_measurement(
                MeasurementRecord(
                    measurement_id=f"cand_{idx}_{cand.name}",
                    kind="candidate",
                    metric="latency_us",
                    unit="us",
                    direction="lower",
                    runs=cand_runs,
                    statistic="median",
                    value=cand_med,
                    hardware=hw_name,
                    numerics="pass" if numerics_ok else f"fail:{rel_err:.4e}",
                    loop_id=loop_id,
                )
            )
            if admitted:
                best_val = cand_med
                best_name = cand.name
            trial_reports.append(
                {
                    "loop_id": loop_id,
                    "candidate": cand.name,
                    "hypothesis": cand.hypothesis,
                    "median_us": cand_med,
                    "speedup_vs_baseline": round(base_med / max(cand_med, 1e-6), 3),
                    "rel_err": round(rel_err, 6),
                    "numerics_ok": numerics_ok,
                    "admitted": admitted,
                    "sass": sass_summary,
                }
            )
            sm.close_loop()

        gen_gate = run_generalization_gate()
        return {
            "workload": workload_name,
            "hardware": hw_name,
            "baseline_us": base_med,
            "best_candidate": best_name,
            "best_us": best_val,
            "speedup_vs_baseline": round(base_med / max(best_val, 1e-6), 3),
            "trials": trial_reports,
            "generalization_gate_passed": bool(gen_gate["passed"]),
            "state_revision": sm.state["revision"],
            "workdir": str(Path(workdir)),
        }

    if is_cuda and use_gpu_lease:
        with FileGpuLease(device_index=device_index, owner=f"tp-opt:{workload_name}"):
            return _body()
    return _body()


__all__ = [
    "CandidateVariant",
    "run_autonomous_opt_loop",
]
