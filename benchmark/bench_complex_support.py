#!/usr/bin/env python3
"""Complex dtype dispatcher coverage and timing benchmark.

Compares TensorPlay with the reference framework on the same device and
inputs.  The report contains three sections:

* coverage: which complex operations succeed on each framework, with value
  agreement and maximum absolute error;
* metadata: dispatch-key and operator counts plus lazy-conjugation view
  properties;
* timing: hot-path dispatch, newly enabled complex kernels and complex
  linear algebra, measured with the same synchronization policy for both
  runtimes.

Usage:
  python3 benchmark/bench_complex_support.py \
      --output benchmark/results/complex-support-rtx3090.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import warnings
from typing import Any, Callable

import numpy as np
import torch

warnings.filterwarnings("ignore")

import tensorplay as tp  # noqa: E402

SEED = 2026


def _to_tp(x: np.ndarray, device: str) -> tp.Tensor:
    x = np.ascontiguousarray(x)
    t = tp.tensor(np.stack([x.real.copy(), x.imag.copy()], -1)).view_as_complex()
    return t.cpu() if device == "cpu" else t.to(device)


def _to_th(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.array(x, copy=True)).to(device)


def _to_numpy(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_to_numpy(v) for v in value]
    if isinstance(value, (bool, int, float, complex, np.generic)):
        return value
    if hasattr(value, "resolve_conj"):
        value = value.resolve_conj()
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return value


def _compare(got: Any, want: Any) -> tuple[bool, float | None, str]:
    if isinstance(got, list):
        if not isinstance(want, list) or len(got) != len(want):
            return False, None, "tuple length differs"
        worst = 0.0
        for i, (g, w) in enumerate(zip(got, want)):
            ok, err, msg = _compare(g, w)
            if not ok:
                return False, err, f"item {i}: {msg}"
            if err is not None:
                worst = max(worst, err)
        return True, worst, ""
    if isinstance(got, np.ndarray):
        if not isinstance(want, np.ndarray):
            return False, None, "array versus scalar"
        if got.shape != want.shape:
            return False, None, f"shape {got.shape} vs {want.shape}"
        if np.issubdtype(got.dtype, np.inexact) or np.issubdtype(want.dtype, np.inexact):
            if not np.allclose(got, want, rtol=2e-4, atol=2e-4, equal_nan=True):
                diff = np.abs(got - want)
                diff = diff[np.isfinite(diff)]
                return False, float(diff.max()) if diff.size else 0.0, "values differ"
            diff = np.abs(got - want)
            diff = diff[np.isfinite(diff)]
            return True, float(diff.max()) if diff.size else 0.0, ""
        if np.array_equal(got, want):
            return True, None, ""
        return False, None, "values differ"
    if got == want:
        return True, None, ""
    return False, None, f"scalar {got!r} vs {want!r}"


def _eigh_invariant(result: Any) -> list[Any]:
    # Eigenvector phases are arbitrary; compare eigenvalues and the
    # reconstructed Hermitian matrix instead of raw vector columns.
    values, vectors = result
    return [values, (vectors * values) @ vectors.mH]


def _cases(dtype: np.dtype) -> list[tuple[str, dict[str, np.ndarray], Callable]]:
    rng = np.random.RandomState(SEED)
    n = 24
    re = rng.randn(n) * 0.5 + 0.7
    im = rng.randn(n) * 0.5 + 0.2
    x = (re + 1j * im).astype(dtype)
    y = (rng.randn(n) * 0.4 + 1 + 1j * (rng.randn(n) * 0.3 - 0.4)).astype(dtype)
    special = np.array(
        [1 + 2j, np.nan + 1j, 1 + np.nan * 1j, np.inf + 2j,
         1 - np.inf * 1j, np.inf * 1j, 0 + 0j, -2j],
        dtype=dtype,
    )
    logic = np.array(
        [[0 + 0j, 0 + 1j, 0 + 0j], [1 + 0j, 0 + 0j, -2j]], dtype=dtype
    )
    tri = np.array(
        [[1 + 2j, 3 - 1j, 0 + 0j], [0.5 + 0j, -2j, 4 + 1j], [2j, 1 + 0j, -1j]],
        dtype=dtype,
    )
    mat = np.array([[2 + 1j, 0.5 - 0.2j], [0.3 + 0.4j, 1.5 - 0.5j]], dtype=dtype)
    herm = mat @ mat.conj().T

    return [
        ("add", {"x": x, "y": y}, lambda lib, ts: ts["x"] + ts["y"]),
        ("mul", {"x": x, "y": y}, lambda lib, ts: ts["x"] * ts["y"]),
        ("div", {"x": x, "y": y}, lambda lib, ts: ts["x"] / ts["y"]),
        ("pow", {"x": x}, lambda lib, ts: lib.pow(ts["x"], 1.5)),
        ("matmul", {"m": mat}, lambda lib, ts: ts["m"] @ ts["m"]),
        ("sum", {"x": x}, lambda lib, ts: lib.sum(ts["x"])),
        ("mean", {"x": x}, lambda lib, ts: lib.mean(ts["x"])),
        ("prod", {"x": x}, lambda lib, ts: lib.prod(ts["x"])),
        ("exp", {"x": x}, lambda lib, ts: lib.exp(ts["x"])),
        ("log", {"x": x}, lambda lib, ts: lib.log(ts["x"])),
        ("sqrt", {"x": x}, lambda lib, ts: lib.sqrt(ts["x"])),
        ("sin", {"x": x}, lambda lib, ts: lib.sin(ts["x"])),
        ("cos", {"x": x}, lambda lib, ts: lib.cos(ts["x"])),
        ("tanh", {"x": x}, lambda lib, ts: lib.tanh(ts["x"])),
        ("sigmoid", {"x": x}, lambda lib, ts: lib.sigmoid(ts["x"])),
        ("abs", {"x": x}, lambda lib, ts: lib.abs(ts["x"])),
        ("angle", {"x": x}, lambda lib, ts: lib.angle(ts["x"])),
        ("real", {"x": x}, lambda lib, ts: lib.real(ts["x"])),
        ("imag", {"x": x}, lambda lib, ts: lib.imag(ts["x"])),
        ("isfinite", {"sp": special}, lambda lib, ts: lib.isfinite(ts["sp"])),
        ("isnan", {"sp": special}, lambda lib, ts: lib.isnan(ts["sp"])),
        ("isinf", {"sp": special}, lambda lib, ts: lib.isinf(ts["sp"])),
        ("to_bool", {"sp": special}, lambda lib, ts: ts["sp"].to(
            lib.bool if lib is tp else torch.bool)),
        ("any", {"logic": logic}, lambda lib, ts: lib.any(ts["logic"])),
        ("all", {"logic": logic}, lambda lib, ts: lib.all(ts["logic"])),
        ("any_dim", {"logic": logic},
         lambda lib, ts: lib.any(ts["logic"], dim=1, keepdim=True)),
        ("all_dim", {"logic": logic},
         lambda lib, ts: lib.all(ts["logic"], dim=0, keepdim=True)),
        ("logsumexp", {"logic": logic},
         lambda lib, ts: lib.logsumexp(ts["logic"], dim=1)),
        ("logsumexp_all", {"logic": logic},
         lambda lib, ts: lib.logsumexp(ts["logic"], dim=(0, 1), keepdim=True)),
        ("tril", {"tri": tri}, lambda lib, ts: lib.tril(ts["tri"], 1)),
        ("triu", {"tri": tri}, lambda lib, ts: lib.triu(ts["tri"], -1)),
        ("det", {"m": mat}, lambda lib, ts: lib.det(ts["m"])),
        ("slogdet", {"m": mat}, lambda lib, ts: lib.linalg.slogdet(ts["m"])),
        ("inv", {"m": mat}, lambda lib, ts: lib.linalg.inv(ts["m"])),
        ("solve", {"m": mat}, lambda lib, ts: lib.linalg.solve(ts["m"], ts["m"])),
        ("cholesky", {"h": herm}, lambda lib, ts: lib.linalg.cholesky(ts["h"])),
        ("cholesky_solve", {"m": mat, "h": herm},
         lambda lib, ts: lib.cholesky_solve(ts["m"], ts["h"])),
        ("eigh", {"h": herm},
         lambda lib, ts: _eigh_invariant(lib.linalg.eigh(ts["h"]))),
        ("eigvalsh", {"h": herm}, lambda lib, ts: lib.linalg.eigvalsh(ts["h"])),
        ("qr", {"m": mat}, lambda lib, ts: lib.linalg.qr(ts["m"])),
        ("lu", {"m": mat}, lambda lib, ts: lib.linalg.lu(ts["m"])),
        ("lu_factor", {"m": mat}, lambda lib, ts: lib.linalg.lu_factor(ts["m"])),
        ("eig", {"m": mat}, lambda lib, ts: lib.linalg.eig(ts["m"])),
        ("eigvals", {"m": mat}, lambda lib, ts: lib.linalg.eigvals(ts["m"])),
        ("lstsq", {"m": mat}, lambda lib, ts: lib.linalg.lstsq(ts["m"], ts["m"]).solution),
        ("matrix_exp", {"m": mat}, lambda lib, ts: lib.linalg.matrix_exp(ts["m"])),
        ("solve_triangular", {"m": mat},
         lambda lib, ts: lib.linalg.solve_triangular(ts["m"], ts["m"], upper=True)),
    ]


def _coverage(devices: list[str], dtypes: list[np.dtype]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for device in devices:
        for dtype in dtypes:
            key = f"{device}:{np.dtype(dtype).name}"
            rows = []
            for name, arrays, fn in _cases(dtype):
                ref_tensors = {k: _to_th(v, device) for k, v in arrays.items()}
                tp_tensors = {k: _to_tp(v, device) for k, v in arrays.items()}
                ref_status = "ok"
                tp_status = "ok"
                ref_value = tp_value = None
                try:
                    ref_value = _to_numpy(fn(torch, ref_tensors))
                except Exception as exc:
                    ref_status = f"{type(exc).__name__}: {str(exc)[:120]}"
                try:
                    tp_value = _to_numpy(fn(tp, tp_tensors))
                except Exception as exc:
                    tp_status = f"{type(exc).__name__}: {str(exc)[:120]}"
                entry: dict[str, Any] = {
                    "ref_status": ref_status,
                    "tp_status": tp_status,
                }
                if ref_status == "ok" and tp_status == "ok":
                    ok, err, msg = _compare(tp_value, ref_value)
                    entry["agreement"] = "value_match" if ok else "value_mismatch"
                    if err is not None:
                        entry["max_abs_error"] = err
                    if msg:
                        entry["message"] = msg
                elif ref_status != "ok" and tp_status != "ok":
                    entry["agreement"] = "both_fail"
                elif ref_status == "ok":
                    entry["agreement"] = "tp_fails_reference_succeeds"
                else:
                    entry["agreement"] = "tp_succeeds_reference_fails"
                rows.append({"op": name, **entry})
            summary: dict[str, int] = {}
            for row in rows:
                agreement = row["agreement"]
                summary[agreement] = summary.get(agreement, 0) + 1
            out[key] = {"summary": summary, "ops": rows}
    return out


def _metadata() -> dict[str, Any]:
    tp_keys = sorted(n for n in dir(tp._C.DispatchKey) if not n.startswith("_"))
    ref_keys = sorted(n for n in dir(torch._C.DispatchKey) if not n.startswith("_"))
    tp_ops = tp._C._dispatch_ops()
    try:
        ref_ops = torch._C._dispatch_get_all_op_names()
    except Exception:
        ref_ops = []
    x = np.array([1 + 2j, 3 - 4j], dtype=np.complex64)
    info: dict[str, Any] = {
        "tp_dispatch_key_count": len(tp_keys),
        "ref_dispatch_key_count": len(ref_keys),
        "missing_dispatch_keys": sorted(set(ref_keys) - set(tp_keys)),
        "tp_operator_count": len(tp_ops),
        "ref_operator_count": len(ref_ops),
    }
    for label, lib, tensor in (
        ("tp", tp, _to_tp(x, "cpu")),
        ("ref", torch, _to_th(x, "cpu")),
    ):
        try:
            conj = tensor.conj()
            item = {
                "is_conj": bool(conj.is_conj()),
                "shares_storage": bool(conj.data_ptr() == tensor.data_ptr()),
            }
        except Exception as exc:
            item = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        info[f"{label}_conj_view"] = item
    return info


def _sync(device: str) -> None:
    if device == "cuda":
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if hasattr(tp, "cuda") and tp.cuda.is_available():
            tp.cuda.synchronize()


def _time_ms(fn: Callable, device: str, warmup: int, reps: int,
             iters: int = 1) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(reps):
        _sync(device)
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1e3 / iters)
    return float(statistics.median(samples))


def _timing_cases(device: str) -> list[tuple[str, Callable, Callable]]:
    rng = np.random.RandomState(SEED + 1)
    x = (rng.randn(4096) * 0.4 + 1j * rng.randn(4096) * 0.4).astype(np.complex64)
    hot = np.linspace(0.2 + 0.3j, 1.2 - 0.4j, 4, dtype=np.complex64)
    logic = np.zeros((64, 256), dtype=np.complex64)
    logic[:, 1::7] = 1j
    tri = (rng.randn(256, 256) + 1j * rng.randn(256, 256)).astype(np.complex64)
    mat = (rng.randn(16, 16) + 1j * rng.randn(16, 16)).astype(np.complex64)
    mat = (mat @ mat.conj().T + np.eye(16) * 2).astype(np.complex64)
    mat8 = (rng.randn(8, 8) + 1j * rng.randn(8, 8)).astype(np.complex64)

    tensors = {}
    for name, arr in (("x", x), ("hot", hot), ("logic", logic),
                      ("tri", tri), ("mat", mat), ("mat8", mat8)):
        tensors[name] = (_to_tp(arr, device), _to_th(arr, device))

    def pair(name: str) -> tuple[Any, Any]:
        return tensors[name]

    cases: list[tuple[str, Callable, Callable]] = []

    def add_hot_case(name: str, fn: Callable[[Any], Any]) -> None:
        cases.append((name, lambda: fn(pair("hot")[0]), lambda: fn(pair("hot")[1])))

    add_hot_case("dispatch_add_4", lambda t: t + t)
    add_hot_case("dispatch_mul_4", lambda t: t * t)
    add_hot_case(
        "dispatch_sin_4",
        lambda t: tp.sin(t) if isinstance(t, tp.Tensor) else torch.sin(t),
    )
    add_hot_case("dispatch_sum_4", lambda t: t.sum())

    def add_input_case(label: str, key: str, fn: Callable[[Any], Any]) -> None:
        cases.append((
            label,
            lambda f=fn, k=key: f(pair(k)[0]),
            lambda f=fn, k=key: f(pair(k)[1]),
        ))

    add_input_case(
        "isfinite_4k", "x",
        lambda t: tp.isfinite(t) if isinstance(t, tp.Tensor) else torch.isfinite(t),
    )
    add_input_case(
        "isnan_4k", "x",
        lambda t: tp.isnan(t) if isinstance(t, tp.Tensor) else torch.isnan(t),
    )
    add_input_case(
        "to_bool_4k", "x",
        lambda t: t.to(tp.bool if isinstance(t, tp.Tensor) else torch.bool),
    )
    add_input_case(
        "any_dim_64x256", "logic",
        lambda t: tp.any(t, dim=1) if isinstance(t, tp.Tensor) else torch.any(t, dim=1),
    )
    add_input_case(
        "all_dim_64x256", "logic",
        lambda t: tp.all(t, dim=1) if isinstance(t, tp.Tensor) else torch.all(t, dim=1),
    )
    add_input_case(
        "logsumexp_64x256", "logic",
        lambda t: tp.logsumexp(t, dim=1) if isinstance(t, tp.Tensor) else torch.logsumexp(t, dim=1),
    )

    cases.append(("tril_256x256",
                  lambda: tp.tril(pair("tri")[0], 1),
                  lambda: torch.tril(pair("tri")[1], 1)))
    cases.append(("triu_256x256",
                  lambda: tp.triu(pair("tri")[0], -1),
                  lambda: torch.triu(pair("tri")[1], -1)))

    linalg_cases = [
        ("det_16x16", lambda l, t: l.det(t)),
        ("slogdet_16x16", lambda l, t: l.linalg.slogdet(t)),
        ("inv_16x16", lambda l, t: l.linalg.inv(t)),
        ("solve_16x16", lambda l, t: l.linalg.solve(t, t)),
        ("cholesky_16x16", lambda l, t: l.linalg.cholesky(t)),
        ("eigh_16x16", lambda l, t: l.linalg.eigh(t)),
        ("eigvalsh_16x16", lambda l, t: l.linalg.eigvalsh(t)),
        ("qr_16x16", lambda l, t: l.linalg.qr(t)),
        ("lu_16x16", lambda l, t: l.linalg.lu(t)),
        ("eig_16x16", lambda l, t: l.linalg.eig(t)),
        ("lstsq_16x16", lambda l, t: l.linalg.lstsq(t, t)),
    ]
    for name, fn in linalg_cases:
        cases.append((name,
                      (lambda f=fn: f(tp, pair("mat")[0])),
                      (lambda f=fn: f(torch, pair("mat")[1]))))
    cases.append(("matrix_exp_8x8",
                  lambda: tp.linalg.matrix_exp(pair("mat8")[0]),
                  lambda: torch.linalg.matrix_exp(pair("mat8")[1])))
    cases.append(("matmul_hot_4x4",
                  lambda: pair("hot")[0].reshape(2, 2) @ pair("hot")[0].reshape(2, 2),
                  lambda: pair("hot")[1].reshape(2, 2) @ pair("hot")[1].reshape(2, 2)))
    return cases


def _timing(devices: list[str], reps_cpu: int, reps_cuda: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for device in devices:
        rows = []
        reps = reps_cpu if device == "cpu" else reps_cuda
        for name, tp_fn, ref_fn in _timing_cases(device):
            if device == "cpu":
                if name.startswith("dispatch_") or name.startswith("matmul_hot"):
                    iters = 200
                elif name.startswith(("isfinite", "isnan", "to_bool", "any_", "all_",
                                      "tril_", "triu_")):
                    iters = 50
                elif name.startswith("logsumexp"):
                    iters = 20
                else:
                    iters = 10
            else:
                if name.startswith("dispatch_") or name.startswith("matmul_hot"):
                    iters = 20
                elif name.startswith(("isfinite", "isnan", "to_bool", "any_", "all_",
                                      "tril_", "triu_")):
                    iters = 10
                elif name.startswith("logsumexp"):
                    iters = 5
                else:
                    iters = 3
            tp_ms = _time_ms(tp_fn, device, warmup=3, reps=reps, iters=iters)
            ref_ms = _time_ms(ref_fn, device, warmup=3, reps=reps, iters=iters)
            rows.append({
                "case": name,
                "iters": iters,
                "tp_ms": tp_ms,
                "ref_ms": ref_ms,
                "ratio": tp_ms / ref_ms if ref_ms > 0 else None,
            })
        out[device] = rows
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="benchmark/results/complex-support-rtx3090.json",
    )
    parser.add_argument("--devices", default="cpu,cuda")
    parser.add_argument("--reps-cpu", type=int, default=25)
    parser.add_argument("--reps-cuda", type=int, default=15)
    args = parser.parse_args()

    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if "cuda" in devices and not (
        torch.cuda.is_available() and hasattr(tp, "cuda") and tp.cuda.is_available()
    ):
        devices = [d for d in devices if d != "cuda"]
    dtypes = [np.dtype(np.complex64), np.dtype(np.complex128)]

    report: dict[str, Any] = {
        "reference_version": getattr(torch, "__version__", "unknown"),
        "tensorplay_version": getattr(tp, "__version__", "unknown"),
        "numpy_version": np.__version__,
        "seed": SEED,
    }
    if torch.cuda.is_available():
        report["device"] = torch.cuda.get_device_name(torch.cuda.current_device())
        report["capability"] = list(torch.cuda.get_device_capability())
    else:
        report["device"] = "cpu"

    report["metadata"] = _metadata()
    report["coverage"] = _coverage(devices, dtypes)
    report["timing"] = _timing(devices, args.reps_cpu, args.reps_cuda)

    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=2)

    print(f"wrote {args.output}")
    for key, section in report["coverage"].items():
        print(f"coverage {key}: {section['summary']}")
    meta = report["metadata"]
    print(
        "dispatch keys: tp={} ref={} | ops: tp={} ref={}".format(
            meta["tp_dispatch_key_count"], meta["ref_dispatch_key_count"],
            meta["tp_operator_count"], meta["ref_operator_count"],
        )
    )
    for device, rows in report["timing"].items():
        for row in rows:
            ratio = row["ratio"]
            print(
                f"timing {device:4s} {row['case']:20s} "
                f"tp={row['tp_ms']:8.4f}ms ref={row['ref_ms']:8.4f}ms "
                f"ratio={ratio:6.2f}x" if ratio is not None else ""
            )


if __name__ == "__main__":
    main()
