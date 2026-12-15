"""Reproducible acceptance evidence for the next-generation compiler path.

The script collects three kinds of evidence on one machine:

* numerical agreement between Stax-compiled code, the framework's eager
  execution, and the reference framework (forward values, first-order
  gradients, second-order derivatives, attention, dynamic shapes and
  data-dependent control flow);
* model-level inference/training agreement and speed on vision models,
  reusing :mod:`bench_stax_vision` for the shared-weighted comparison;
* compiler startup cost and whether compiled execution beats eager on the
  generic workload.

Numerical cases run with strict FP32 (TF32 disabled) so a value difference is
attributable to the implementation rather than a reduced-precision tensor core
mode.  Gradients of deep ReLU networks are compared with both relative L2
norm/cosine and an eager-with-1e-7-input-perturbation baseline: a rounding
change at a ReLU boundary can legitimately move a gradient by a few tenths of
a percent even though every kernel is mathematically the same.

Usage:
  python benchmark/bench_nextgen_proof.py --models resnet18 efficientnet_b0 \\
      --json-out /tmp/nextgen-proof.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tensorplay as tp  # noqa: E402
import tensorplay.nn.functional as tp_F  # noqa: E402
import torch.nn.functional as torch_F  # noqa: E402


def to_tp(tensor: torch.Tensor) -> Any:
    return tp.from_dlpack(torch.utils.dlpack.to_dlpack(tensor))


def as_array(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def compare(actual: Any, expected: Any) -> dict[str, float]:
    """Elementwise and norm-relative error metrics for one tensor."""
    a = as_array(actual)
    b = as_array(expected)
    if a.shape != b.shape:
        raise AssertionError(f"shape mismatch {a.shape} != {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise AssertionError("non-finite value in numerical comparison")
    diff = a - b
    scale = float(np.max(np.abs(b), initial=0.0))
    a_norm = float(np.linalg.norm(a.ravel()))
    b_norm = float(np.linalg.norm(b.ravel()))
    return {
        "shape": list(a.shape),
        "max_abs": float(np.max(np.abs(diff), initial=0.0)),
        "relative_scale": float(np.max(np.abs(diff), initial=0.0))
        / max(scale, 1e-12),
        "relative_l2": float(np.linalg.norm(diff.ravel()))
        / max(b_norm, 1e-12),
        "cosine": float(np.dot(a.ravel(), b.ravel()))
        / max(a_norm * b_norm, 1e-12),
        "reference_scale": scale,
    }


def strict_fp32() -> None:
    tp.set_float32_matmul_precision("highest")
    torch.set_float32_matmul_precision("highest")
    tp.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _case(name: str, **result: Any) -> dict[str, Any]:
    return {"name": name, **result}


def numerical_cases(device: str) -> list[dict[str, Any]]:
    """Run the deterministic op/property checks and return their measurements."""
    results: list[dict[str, Any]] = []

    # Smooth path: every gradient is expressible without a non-smooth boundary.
    torch.manual_seed(0)
    xt = torch.randn(32, 64, device=device, requires_grad=True)
    wt = torch.randn(64, 64, device=device, requires_grad=True)
    xp = to_tp(xt.detach().clone()).requires_grad_(True)
    wp = to_tp(wt.detach().clone()).requires_grad_(True)

    def smooth_torch(x, w):
        z = x @ w
        return (torch.sin(z) + torch.exp(z * 0.1)).sum()

    def smooth_tp(x, w):
        z = x @ w
        return (tp.sin(z) + tp.exp(z * 0.1)).sum()

    yc = tp.compile(smooth_tp, strict_native=True)(xp, wp)
    yc.backward()
    ye = smooth_torch(xt, wt)
    ye.backward()
    fwd = compare(yc, ye)
    gx = compare(xp.grad, xt.grad)
    gw = compare(wp.grad, wt.grad)
    results.append(
        _case(
            "smooth_second_order_ops",
            passed=(
                fwd["relative_scale"] <= 1e-5
                and gx["relative_l2"] <= 1e-5
                and gw["relative_l2"] <= 1e-5
            ),
            thresholds={"relative_scale": 1e-5, "gradient_relative_l2": 1e-5},
            forward=fwd,
            grad_x=gx,
            grad_w=gw,
        )
    )

    # ReLU MLP training step.
    torch.manual_seed(1)
    x_data = torch.randn(256, 512, device=device)
    w1 = torch.randn(512, 64, device=device) * 0.02
    w2 = torch.randn(64, 512, device=device) * 0.02

    def mlp_torch(x, a, b):
        return ((x @ a).relu() @ b).pow(2).mean()

    def mlp_tp(x, a, b):
        return ((x @ a).relu() @ b).pow(2).mean()

    xt = x_data.clone().requires_grad_(True)
    at = w1.clone().requires_grad_(True)
    bt = w2.clone().requires_grad_(True)
    xp = to_tp(x_data.clone()).requires_grad_(True)
    ap = to_tp(w1.clone()).requires_grad_(True)
    bp = to_tp(w2.clone()).requires_grad_(True)
    yt = mlp_torch(xt, at, bt)
    yt.backward()
    yc = tp.compile(mlp_tp, strict_native=True)(xp, ap, bp)
    yc.backward()
    fwd = compare(yc, yt)
    grads = {
        "x": compare(xp.grad, xt.grad),
        "w1": compare(ap.grad, at.grad),
        "w2": compare(bp.grad, bt.grad),
    }
    worst = max(item["relative_l2"] for item in grads.values())
    results.append(
        _case(
            "mlp_relu_train",
            passed=fwd["relative_scale"] <= 1e-5 and worst <= 1e-4,
            thresholds={"forward_relative_scale": 1e-5, "gradient_relative_l2": 1e-4},
            forward=fwd,
            gradients=grads,
        )
    )

    # Conv + ReLU + pool + layer norm + linear training.
    torch.manual_seed(2)
    n, c, h, w = 8, 16, 32, 32
    features = 32 * 16 * 16
    x_data = torch.randn(n, c, h, w, device=device)
    weights = [
        torch.randn(32, c, 3, 3, device=device),
        torch.randn(32, device=device),
        torch.randn(features, device=device),
        torch.randn(features, device=device),
        torch.randn(64, features, device=device),
        torch.randn(64, device=device),
    ]

    def conv_torch(x, ws):
        conv_w, conv_b, ln_w, ln_b, fc_w, fc_b = ws
        y = torch_F.conv2d(x, conv_w, conv_b, padding=1)
        y = torch_F.relu(y)
        y = torch_F.max_pool2d(y, 2).flatten(1)
        y = torch_F.layer_norm(y, (features,), ln_w, ln_b)
        return torch_F.linear(y, fc_w, fc_b)

    def conv_tp(x, ws):
        conv_w, conv_b, ln_w, ln_b, fc_w, fc_b = ws
        y = tp_F.conv2d(x, conv_w, conv_b, padding=1)
        y = tp_F.relu(y)
        y = tp_F.max_pool2d(y, 2).flatten(1)
        y = tp_F.layer_norm(y, (features,), ln_w, ln_b)
        return tp_F.linear(y, fc_w, fc_b)

    xt = x_data.clone().requires_grad_(True)
    tws = [t.clone().requires_grad_(True) for t in weights]
    yt = conv_torch(xt, tws)
    yt.sum().backward()
    xp = to_tp(x_data.clone()).requires_grad_(True)
    pws = [to_tp(t.clone()).requires_grad_(True) for t in weights]
    yc = tp.compile(conv_tp, strict_native=True)(xp, pws)
    yc.sum().backward()
    compiled_grads = [xp.grad, pws[0].grad, pws[4].grad]
    eager_grads = [xt.grad, tws[0].grad, tws[4].grad]
    grads = {
        name: compare(actual, expected)
        for name, actual, expected in zip(
            ("x", "conv_weight", "fc_weight"), compiled_grads, eager_grads
        )
    }
    fwd = compare(yc, yt)
    worst = max(item["relative_l2"] for item in grads.values())
    results.append(
        _case(
            "conv_pool_layernorm_train",
            passed=fwd["relative_scale"] <= 1e-4 and worst <= 1e-4,
            thresholds={"forward_relative_scale": 1e-4, "gradient_relative_l2": 1e-4},
            forward=fwd,
            gradients=grads,
        )
    )

    # Flash attention forward and backward in half precision.
    torch.manual_seed(3)
    q = torch.randn(2, 8, 128, 64, device=device, dtype=torch.float16).requires_grad_(True)
    k = torch.randn(2, 8, 128, 64, device=device, dtype=torch.float16).requires_grad_(True)
    v = torch.randn(2, 8, 128, 64, device=device, dtype=torch.float16).requires_grad_(True)
    qt = q.detach().clone().requires_grad_(True)
    kt = k.detach().clone().requires_grad_(True)
    vt = v.detach().clone().requires_grad_(True)

    def attn_torch(q, k, v):
        return torch_F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def attn_tp(q, k, v):
        return tp_F.scaled_dot_product_attention(q, k, v, is_causal=True)

    yt = attn_torch(qt, kt, vt)
    yt.sum().backward()
    qp = to_tp(q.detach().clone()).requires_grad_(True)
    kp = to_tp(k.detach().clone()).requires_grad_(True)
    vp = to_tp(v.detach().clone()).requires_grad_(True)
    yc = tp.compile(attn_tp, strict_native=True)(qp, kp, vp)
    yc.sum().backward()
    fwd = compare(yc, yt)
    grads = {
        "q": compare(qp.grad, qt.grad),
        "k": compare(kp.grad, kt.grad),
        "v": compare(vp.grad, vt.grad),
    }
    worst = max(item["relative_l2"] for item in grads.values())
    results.append(
        _case(
            "sdpa_fp16_train",
            passed=fwd["relative_l2"] <= 2e-2 and worst <= 2e-2,
            thresholds={"forward_relative_l2": 2e-2, "gradient_relative_l2": 2e-2},
            forward=fwd,
            gradients=grads,
        )
    )

    # Second derivative through a compiled region.
    value = tp.tensor([0.3, 0.7], device=device, requires_grad=True)
    compiled_sin = tp.compile(lambda x: x.sin(), strict_native=True)
    first, = tp.autograd.grad(
        compiled_sin(value), value, tp.tensor([0.5, 1.5], device=device), create_graph=True
    )
    second, = tp.autograd.grad(
        first.sum(), value, retain_graph=True, create_graph=True
    )
    value_t = torch.tensor([0.3, 0.7], device=device, requires_grad=True)
    first_t, = torch.autograd.grad(
        value_t.sin(), value_t, torch.tensor([0.5, 1.5], device=device), create_graph=True
    )
    second_t, = torch.autograd.grad(
        first_t.sum(), value_t, retain_graph=True, create_graph=True
    )
    fwd = compare(first, first_t)
    second_metric = compare(second, second_t)
    results.append(
        _case(
            "compiled_second_derivative",
            passed=fwd["relative_l2"] <= 1e-5 and second_metric["relative_l2"] <= 1e-5,
            thresholds={"relative_l2": 1e-5},
            first_derivative=fwd,
            second_derivative=second_metric,
        )
    )

    # Dynamic shapes: one artifact must serve several input extents.
    def dynamic_tp(x):
        y = (x * 2.0 + 1.0).sin()
        return (y * y).sum(dim=-1)

    dynamic_compiled = tp.compile(
        dynamic_tp, backend="stax", dynamic=True, strict_native=True
    )
    dynamic_rows = []
    all_dynamic_pass = True
    for shape in ((4, 8), (6, 8), (7, 13)):
        raw = torch.randn(*shape, device=device)
        actual = dynamic_compiled(to_tp(raw))
        expected = dynamic_tp(to_tp(raw))
        metric = compare(actual, expected)
        dynamic_rows.append({"shape": list(shape), **metric})
        all_dynamic_pass = all_dynamic_pass and metric["relative_l2"] <= 1e-5
    artifacts = len(getattr(dynamic_compiled, "_tensorplay_cache", {}))
    results.append(
        _case(
            "dynamic_shape_artifact_reuse",
            passed=all_dynamic_pass and artifacts == 1,
            thresholds={"artifact_count": 1, "relative_l2": 1e-5},
            artifact_count=artifacts,
            rows=dynamic_rows,
        )
    )

    # Data-dependent Python control flow with branch guards.
    def data_dependent(x):
        selected = x[x > 0]
        if selected.numel() > 2:
            return (x * 2.0).sum()
        return (x * 3.0).sum()

    branch_compiled = tp.compile(data_dependent, strict_native=True)
    branch_rows = []
    all_branch_pass = True
    for values in ([1.0, -2.0, 3.0, 0.5], [-1.0, -2.0, 0.0, 0.1], [4.0, 5.0, -6.0, 7.0]):
        x = tp.tensor(values, device=device)
        actual = branch_compiled(x)
        expected = data_dependent(x)
        metric = compare(actual, expected)
        branch_rows.append({"values": values, **metric})
        all_branch_pass = all_branch_pass and metric["relative_l2"] <= 1e-5
    cache_entries = len(getattr(branch_compiled, "_tensorplay_cache", {}))
    results.append(
        _case(
            "data_dependent_control_flow",
            passed=all_branch_pass and cache_entries <= 2,
            thresholds={"max_cache_entries": 2, "relative_l2": 1e-5},
            cache_entries=cache_entries,
            rows=branch_rows,
        )
    )

    return results


def vision_training_numerics(device: str, mode: str | None) -> dict[str, Any]:
    """Compare one ResNet-18 training step against eager and an eager baseline.

    The eager baseline perturbs the input by 1e-7 in float32.  Deep ReLU
    networks amplify such a rounding-level perturbation at ReLU boundaries, so
    the baseline records how large a gradient difference a different but
    mathematically equivalent kernel order can produce.
    """
    from benchmark.bench_stax_vision import (
        CASES,
        build_pair,
        case_data,
        compile_reference,
        compile_tensorplay,
        disable_stochastic_layers,
        host_checkpoint,
        to_tensorplay_state,
        training_snapshot,
    )

    case = next(item for item in CASES if item.name == "resnet18")
    tp_model, ref_model = build_pair(case, device, torch.float32)
    for model in (tp_model, ref_model):
        disable_stochastic_layers(model)
    tp_model.train()
    ref_model.train()
    arrays, target = case_data(case, 8)
    tp_inputs = tuple(tp.from_numpy(value.copy()).to(device) for value in arrays)
    ref_inputs = tuple(torch.from_numpy(value.copy()).to(device) for value in arrays)
    tp_target = tp.from_numpy(target.copy()).to(device)
    ref_target = torch.from_numpy(target.copy()).to(device)
    checkpoint = host_checkpoint(ref_model)
    tp_state = to_tensorplay_state(checkpoint)

    def torch_snapshot(inputs):
        ref_model.load_state_dict(checkpoint)
        return training_snapshot(case, ref_model, ref_model, inputs, ref_target, torch)

    expected = torch_snapshot(ref_inputs)

    tp_model.load_state_dict(tp_state)
    tp_eager = training_snapshot(case, tp_model, tp_model, tp_inputs, tp_target, tp)
    tp_model.load_state_dict(tp_state)
    stax, _ = compile_tensorplay(tp_model, mode)
    tp_compiled = training_snapshot(case, tp_model, stax, tp_inputs, tp_target, tp)
    del stax
    ref_model.load_state_dict(checkpoint)
    ref_compiled_model, _ = compile_reference(ref_model, mode)
    ref_compiled = training_snapshot(
        case, ref_model, ref_compiled_model, ref_inputs, ref_target, torch
    )
    del ref_compiled_model

    rng = np.random.default_rng(1)
    noise = torch.from_numpy(
        rng.standard_normal(tuple(arrays[0].shape)).astype(np.float32) * 1e-7
    ).to(device)
    perturbed_inputs = (ref_inputs[0] + noise,)
    perturbed = torch_snapshot(perturbed_inputs)

    def snapshot_metrics(actual: dict[str, Any], reference: dict[str, Any]):
        gradient_errors = {
            name: compare(actual["gradients"][name], reference["gradients"][name])
            for name in reference["gradients"]
        }
        worst_gradient = max(item["relative_l2"] for item in gradient_errors.values())
        worst_cosine = min(item["cosine"] for item in gradient_errors.values())
        return {
            "forward": compare(actual["output"], reference["output"]),
            "loss": compare(actual["loss"], reference["loss"]),
            "gradient_max_relative_l2": worst_gradient,
            "gradient_min_cosine": worst_cosine,
            "gradient_worst_parameter": max(
                gradient_errors,
                key=lambda name: gradient_errors[name]["relative_l2"],
            ),
            "conv1_weight_gradient": gradient_errors["conv1.weight"],
            "parameter_max_abs": max(
                compare(actual["parameters"][name], reference["parameters"][name])["max_abs"]
                for name in reference["parameters"]
            ),
        }

    baseline = snapshot_metrics(perturbed, expected)
    eager_metrics = snapshot_metrics(tp_eager, expected)
    compiled_metrics = snapshot_metrics(tp_compiled, expected)
    reference_compiled_metrics = snapshot_metrics(ref_compiled, expected)
    threshold = max(2e-2, 3.0 * baseline["gradient_max_relative_l2"])
    passed = (
        compiled_metrics["forward"]["relative_scale"] <= 5e-3
        and compiled_metrics["gradient_max_relative_l2"] <= threshold
        and compiled_metrics["gradient_min_cosine"] >= 0.999
        and compiled_metrics["parameter_max_abs"]
        <= 5e-3 * max(1.0, compiled_metrics["conv1_weight_gradient"]["reference_scale"])
    )
    return {
        "name": "resnet18_training_step",
        "passed": passed,
        "thresholds": {
            "forward_relative_scale": 5e-3,
            "gradient_max_relative_l2": threshold,
            "gradient_min_cosine": 0.999,
        },
        "eager_perturbation_baseline": baseline,
        "tp_eager": eager_metrics,
        "tp_compiled": compiled_metrics,
        "reference_compiled": reference_compiled_metrics,
    }


def vision_measurements(
    models: list[str],
    device: str,
    mode: str | None,
    batch: int,
    warmup: int,
    repeats: int,
    train_warmup: int,
    train_repeats: int,
    cold_compile: bool = False,
) -> list[dict[str, Any]]:
    from benchmark.bench_stax_vision import CASES, run_case

    by_name = {item.name: item for item in CASES}
    records = []
    for name in models:
        if name not in by_name:
            raise SystemExit(f"unknown vision model {name!r}")
        record = run_case(
            by_name[name],
            device,
            torch.float32,
            batch,
            warmup,
            repeats,
            train_warmup,
            train_repeats,
            mode,
            {"infer", "train"},
            True,
            cold_compile=cold_compile,
            check_training=False,
        )
        records.append(record)
    return records


def vision_gates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gates = []
    for record in records:
        name = record["name"]
        gates.append(
            {
                "name": f"{name}:inference_numerical",
                "passed": bool(record.get("inference_correct", False)),
                "detail": {
                    "max_abs_error_compiled": record.get("max_abs_error_compiled"),
                    "relative_error_compiled": record.get("relative_error_compiled"),
                    "max_abs_error_eager": record.get("max_abs_error_eager"),
                },
            }
        )
        if "stax_infer_ms" in record:
            ratio = record.get("stax_vs_eager", 0.0)
            gates.append(
                {
                    "name": f"{name}:inference_faster_than_eager",
                    "passed": ratio > 1.0,
                    "detail": {
                        "stax_ms": record["stax_infer_ms"],
                        "eager_ms": record["tp_eager_infer_ms"],
                        "speedup": ratio,
                        "vs_reference_compiled": record.get(
                            "stax_vs_reference_compiled"
                        ),
                    },
                }
            )
            gates.append(
                {
                    "name": f"{name}:compile_ready_faster_than_reference",
                    "passed": record.get("compile_time_ratio", 0.0) > 1.0,
                    "detail": {
                        "stax_ready_s": record.get("stax_infer_ready_seconds"),
                        "reference_ready_s": record.get("reference_infer_ready_seconds"),
                        "speedup": record.get("compile_time_ratio"),
                    },
                }
            )
        if "stax_train_ms" in record:
            ratio = record.get("stax_train_vs_eager", 0.0)
            gates.append(
                {
                    "name": f"{name}:training_faster_than_eager",
                    "passed": ratio > 1.0,
                    "detail": {
                        "stax_ms": record["stax_train_ms"],
                        "eager_ms": record["tp_eager_train_ms"],
                        "speedup": ratio,
                        "vs_reference_compiled": record.get(
                            "stax_train_vs_reference_compiled"
                        ),
                    },
                }
            )
            if record.get("reference_compiled_train_ms") is not None:
                ratio_compiled = record.get("stax_train_vs_reference_compiled", 0.0)
                gates.append(
                    {
                        "name": f"{name}:training_faster_than_reference_compiled",
                        "passed": ratio_compiled > 1.0,
                        "detail": {
                            "stax_ms": record["stax_train_ms"],
                            "reference_compiled_ms": record["reference_compiled_train_ms"],
                            "speedup": ratio_compiled,
                        },
                    }
                )
    return gates


def print_summary(report: dict[str, Any]) -> None:
    print("\nNumerical cases")
    for case in report["numerical"]:
        print(f"  {case['name']:34s} {'PASS' if case['passed'] else 'FAIL'}")
    model_numeric = report.get("vision_training_numerics")
    if model_numeric:
        compiled = model_numeric["tp_compiled"]
        baseline = model_numeric["eager_perturbation_baseline"]
        print(
            "  resnet18 training gradient rel_l2: "
            f"{compiled['gradient_max_relative_l2']:.3e} "
            f"(1e-7 perturbation baseline {baseline['gradient_max_relative_l2']:.3e}) "
            f"{'PASS' if model_numeric['passed'] else 'FAIL'}"
        )
    print("\nVision measurements")
    for record in report.get("vision", []):
        name = record.get("name", "?")
        if "error" in record:
            print(f"  {name:14s} ERROR {record['error']}")
            continue
        print(
            f"  {name:14s} "
            f"infer {record['stax_infer_ms']:7.3f}ms "
            f"(eager {record['tp_eager_infer_ms']:7.3f}, "
            f"inductor {record.get('reference_compiled_infer_ms', float('nan')):7.3f}) "
            f"x{record.get('stax_vs_eager', float('nan')):.2f}/"
            f"x{record.get('stax_vs_reference_compiled', float('nan')):.2f} | "
            f"train {record['stax_train_ms']:7.3f}ms "
            f"(eager {record['tp_eager_train_ms']:7.3f}, "
            f"inductor {record.get('reference_compiled_train_ms', float('nan')):7.3f}) "
            f"x{record.get('stax_train_vs_eager', float('nan')):.2f}/"
            f"x{record.get('stax_train_vs_reference_compiled', float('nan')):.2f} | "
            f"ready {record['stax_infer_ready_seconds']:.2f}s vs "
            f"{record.get('reference_infer_ready_seconds', float('nan')):.2f}s"
        )
        print(
            f"  {'':14s} "
            f"numerics rel_scale eager={record.get('relative_error_eager', float('nan')):.2e} "
            f"compiled={record.get('relative_error_compiled', float('nan')):.2e} "
            f"max_abs compiled={record.get('max_abs_error_compiled', float('nan')):.2e} "
            f"stax-vs-inductor={record.get('compiled_vs_reference_compiled_max_abs_error', float('nan')):.2e}"
        )
    print("\nGates")
    for gate in report["gates"]:
        print(f"  {gate['name']:52s} {'PASS' if gate['passed'] else 'FAIL'}")
    failed = [gate["name"] for gate in report["gates"] if not gate["passed"]]
    print(f"\nOverall: {'PASS' if not failed else 'GAPS: ' + ', '.join(failed)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--models",
        nargs="*",
        default=["resnet18", "efficientnet_b0"],
        help="vision models to measure; pass no names to skip model benchmarks",
    )
    parser.add_argument("--mode", default="reduce-overhead")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--train-warmup", type=int, default=2)
    parser.add_argument("--train-repeats", type=int, default=5)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--cold-compile",
        action="store_true",
        help="disable compiler caches so startup timings include a fresh compile",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="return a non-zero status when any gate fails",
    )
    args = parser.parse_args()

    if args.device == "cuda":
        if not torch.cuda.is_available() or not tp.cuda.is_available():
            raise SystemExit("CUDA was requested but is not available")
    strict_fp32()
    if args.cold_compile:
        from tensorplay.compiler.backends.stax import config as stax_config

        stax_config.force_disable_caches = True
        torch._inductor.config.force_disable_caches = True

    started = time.perf_counter()
    numerical = numerical_cases(args.device)
    model_numeric = None
    if "resnet18" in args.models:
        model_numeric = vision_training_numerics(args.device, args.mode)
    vision = (
        vision_measurements(
            list(args.models),
            args.device,
            args.mode,
            args.batch,
            args.warmup,
            args.repeats,
            args.train_warmup,
            args.train_repeats,
            cold_compile=args.cold_compile,
        )
        if args.models
        else []
    )

    gates = [
        {
            "name": f"numerical:{case['name']}",
            "passed": bool(case["passed"]),
            "detail": {key: value for key, value in case.items() if key != "passed"},
        }
        for case in numerical
    ]
    if model_numeric is not None:
        gates.append(
            {
                "name": "numerical:resnet18_training_step",
                "passed": bool(model_numeric["passed"]),
                "detail": model_numeric,
            }
        )
    gates.extend(vision_gates([record for record in vision if "error" not in record]))

    report = {
        "schema_version": 1,
        "benchmark": "nextgen-proof",
        "hardware": {
            "platform": platform.platform(),
            "cuda_device": (
                torch.cuda.get_device_name(0)
                if args.device == "cuda" and torch.cuda.is_available()
                else None
            ),
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "tensorplay": str(tp.__version__),
            "extension": str(getattr(tp, "_C", None).__file__)
            if getattr(tp, "_C", None) is not None
            else None,
            "strict_fp32": True,
            "cold_compile": args.cold_compile,
            "mode": args.mode,
            "batch": args.batch,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "numerical": numerical,
        "vision_training_numerics": model_numeric,
        "vision": vision,
        "gates": gates,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")
    print_summary(report)
    if args.strict and any(not gate["passed"] for gate in gates):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
