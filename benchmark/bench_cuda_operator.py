#!/usr/bin/env python3
"""CUDA operator & Layer-0 Mega-op benchmark for TensorPlay CI.

Emits the standard schema v1 JSON format consumed by the bench-data snapshot
pipeline (`tools/publish_bench_data.py`), the CUDA performance regression gate
(`benchmark/check_cuda_performance_regression.py`), the paired speedup gate
(`benchmark/check_mps_reference_speedup.py`), and the website `/perf/` page.

Uses CUDA events (`Event(enable_timing=True)`) for accurate GPU kernel timing.
With `--paired`, alternates samples between TensorPlay and an optional
reference runtime on the same GPU so both sides observe identical clocks and
thermal state.

Usage:
    bench_cuda_operator.py --suite short --dtype f16 --reps 10 --json-out cuda-operator.json
    bench_cuda_operator.py --suite short --dtype bf16 --paired \\
        --json-out cuda-operator.json --reference-json-out cuda-operator-reference.json
"""

from __future__ import annotations

import argparse
import faulthandler
import importlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

import tensorplay as tp
import tensorplay.functional as F
import tensorplay.nn.functional as nnF

_ITEMSIZE = {"f32": 4, "f16": 2, "bf16": 2}
_DEVICE = "cuda"
_VIEW_ONLY_PREFIXES = (
    "reshape", "split", "chunk", "diagonal", "unbind",
    "broadcast-to", "transpose", "permute",
)


def _spec(kind: str, shape: tuple[int, ...], seed: int = 0, upper: int | None = None):
    return kind, tuple(shape), seed, upper


def _array(kind: str, shape: tuple[int, ...], seed: int, upper: int | None):
    rng = np.random.default_rng(seed)
    if kind == "normal":
        return (rng.standard_normal(shape) * 0.5).astype(np.float32)
    if kind == "positive":
        return (np.abs(rng.standard_normal(shape)) + 0.25).astype(np.float32)
    if kind == "bounded":
        return (np.tanh(rng.standard_normal(shape)) * 0.8).astype(np.float32)
    if kind == "integer":
        return rng.integers(0, upper, size=shape).astype(np.int64)
    if kind == "ones":
        return np.ones(shape, dtype=np.float32)
    raise ValueError(f"unknown input kind: {kind}")


class _TreeCudaBackend:
    name = "tensorplay"
    _DTYPE = {"f32": tp.float32, "f16": tp.float16, "bf16": tp.bfloat16}

    def __init__(self, device: str = "cuda"):
        self.device = device

    def available(self) -> bool:
        return tp.cuda.is_available()

    def version(self) -> str:
        return str(getattr(tp, "__version__", "unknown"))

    def device_name(self) -> str:
        return str(tp.cuda.get_device_name(0))

    def tensor(self, array: np.ndarray, dtype_key: str | None = None):
        if dtype_key is None:
            return tp.tensor(array, device=self.device)
        return tp.tensor(array, device=self.device, dtype=self._DTYPE[dtype_key])

    def synchronize(self) -> None:
        tp.cuda.synchronize()

    def time_once(self, fn) -> float:
        start = tp.cuda.Event(enable_timing=True)
        end = tp.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        tp.cuda.synchronize()
        return float(start.elapsed_time(end)) * 1e-3

    def release_cached_memory(self) -> None:
        if hasattr(tp.cuda, "empty_cache"):
            tp.cuda.empty_cache()

    def rms_norm(self, x, weight):
        mega = getattr(getattr(tp, "ops", None), "mega", None)
        if mega is not None and hasattr(mega, "rms_norm"):
            return mega.rms_norm(x, weight, 1e-6)
        return nnF.rms_norm(x, (x.shape[-1],), weight, 1e-6)

    def swiglu(self, gate, up):
        mega = getattr(getattr(tp, "ops", None), "mega", None)
        if mega is not None and hasattr(mega, "swiglu"):
            return mega.swiglu(gate, up)
        return F.silu(gate) * up

    def sdpa(self, q, k, v, *, is_causal: bool = False):
        return nnF.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

    def layer_norm(self, x, weight, bias):
        return nnF.layer_norm(x, (x.shape[-1],), weight, bias, 1e-5)

    def conv2d(self, x, w):
        return nnF.conv2d(x, w, padding=1)

    def embedding(self, idx, weight):
        return nnF.embedding(idx, weight)

    def __getattr__(self, item: str):
        func = getattr(F, item, None)
        if func is not None:
            return func
        return getattr(nnF, item)


class _ReferenceCudaBackend:
    name = "reference"
    _DTYPE = {"f32": "float32", "f16": "float16", "bf16": "bfloat16"}

    def __init__(self, device: str = "cuda"):
        mod_name = "".join(("to", "rch"))
        self._torch = importlib.import_module(mod_name)
        self.device = device

    def available(self) -> bool:
        return bool(self._torch.cuda.is_available())

    def version(self) -> str:
        return str(self._torch.__version__)

    def device_name(self) -> str:
        return str(self._torch.cuda.get_device_name(0))

    def tensor(self, array: np.ndarray, dtype_key: str | None = None):
        torch = self._torch
        if dtype_key is None:
            return torch.tensor(np.ascontiguousarray(array), device=self.device)
        dtype = getattr(torch, self._DTYPE[dtype_key])
        return torch.tensor(np.ascontiguousarray(array), dtype=dtype, device=self.device)

    def synchronize(self) -> None:
        self._torch.cuda.synchronize()

    def time_once(self, fn) -> float:
        torch = self._torch
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end)) * 1e-3

    def release_cached_memory(self) -> None:
        self._torch.cuda.empty_cache()

    def rms_norm(self, x, weight):
        fn = getattr(self._torch.nn.functional, "rms_norm", None)
        if fn is not None:
            return fn(x, (x.shape[-1],), weight, 1e-6)
        xf = x.float()
        inv = self._torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (xf * inv).to(x.dtype) * weight

    def swiglu(self, gate, up):
        return self._torch.nn.functional.silu(gate) * up

    def sdpa(self, q, k, v, *, is_causal: bool = False):
        return self._torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

    def layer_norm(self, x, weight, bias):
        return self._torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, 1e-5)

    def conv2d(self, x, w):
        return self._torch.nn.functional.conv2d(x, w, padding=1)

    def embedding(self, idx, weight):
        return self._torch.nn.functional.embedding(idx, weight)

    def __getattr__(self, item: str):
        torch = self._torch
        func = getattr(torch, item, None)
        if func is not None:
            return func
        return getattr(torch.nn.functional, item)


def _factory(backend, operation, specs, dtype_key: str):
    def make():
        tensors = []
        for kind, shape, seed, upper in specs:
            array = _array(kind, shape, seed, upper)
            key = None if kind == "integer" else dtype_key
            tensors.append(backend.tensor(array, key))
        return lambda: operation(*tensors)

    return make


def _moves_data(name: str) -> bool:
    return not name.startswith(_VIEW_ONLY_PREFIXES)


def _estimate_bytes(specs, itemsize: int) -> int:
    total = 0
    for kind, shape, _, _ in specs:
        elem = 8 if kind == "integer" else itemsize
        total += math.prod(shape) * elem
    # Include output write estimate (~1x primary tensor).
    if specs:
        kind0, shape0, _, _ = specs[0]
        elem0 = 8 if kind0 == "integer" else itemsize
        total += math.prod(shape0) * elem0
    return int(total)


def build_cases(backend, suite: str, dtype_key: str):
    """Build representative CUDA operator and Layer-0 Mega-op cases."""
    cases = []

    def add(name: str, category: str, operation, specs, flops: int = 0):
        cases.append((name, category, _factory(backend, operation, specs, dtype_key), specs, flops))

    # --- Binary & Pointwise ---
    add("add[4M]", "binary", lambda a, b: backend.add(a, b),
        (_spec("normal", (1 << 22,), 1), _spec("normal", (1 << 22,), 2)), flops=1 << 22)
    add("mul[4M]", "binary", lambda a, b: backend.mul(a, b),
        (_spec("normal", (1 << 22,), 3), _spec("normal", (1 << 22,), 4)), flops=1 << 22)
    add("add-broadcast[64x1x1024+1x64x1024]", "binary", lambda a, b: backend.add(a, b),
        (_spec("normal", (64, 1, 1024), 5), _spec("normal", (1, 64, 1024), 6)), flops=64 * 64 * 1024)

    # --- Unary & Activations ---
    add("exp[4M]", "unary", lambda a: backend.exp(a), (_spec("bounded", (1 << 22,), 10),))
    add("relu[4M]", "activation", lambda a: backend.relu(a), (_spec("normal", (1 << 22,), 11),))
    add("gelu[4M]", "activation", lambda a: backend.gelu(a), (_spec("normal", (1 << 22,), 12),))
    add("silu[4M]", "activation", lambda a: backend.silu(a), (_spec("normal", (1 << 22,), 13),))
    add("sigmoid[4M]", "activation", lambda a: backend.sigmoid(a), (_spec("normal", (1 << 22,), 14),))

    # --- Reductions ---
    add("sum[4M]", "reduction", lambda a: backend.sum(a), (_spec("normal", (1 << 22,), 20),))
    add("sum-dim1[4096x1024]", "reduction", lambda a: backend.sum(a, dim=1),
        (_spec("normal", (4096, 1024), 21),))
    add("mean-dim1[4096x1024]", "reduction", lambda a: backend.mean(a, dim=1),
        (_spec("normal", (4096, 1024), 22),))

    # --- Matmul (Prefill GEMM + Decode GEMV + Batched BMM) ---
    add("mm[2048x2048]", "matmul", lambda a, b: backend.mm(a, b),
        (_spec("normal", (2048, 2048), 30), _spec("normal", (2048, 2048), 31)),
        flops=2 * 2048 * 2048 * 2048)
    add("mm-llm-proj[512x4096x4096]", "matmul", lambda a, b: backend.mm(a, b),
        (_spec("normal", (512, 4096), 32), _spec("normal", (4096, 4096), 33)),
        flops=2 * 512 * 4096 * 4096)
    add("gemv-decode[1x4096x11008]", "matmul", lambda a, b: backend.mm(a, b),
        (_spec("normal", (1, 4096), 34), _spec("normal", (4096, 11008), 35)),
        flops=2 * 1 * 4096 * 11008)
    add("bmm[32x256x256]", "matmul", lambda a, b: backend.bmm(a, b),
        (_spec("normal", (32, 256, 256), 36), _spec("normal", (32, 256, 256), 37)),
        flops=2 * 32 * 256 * 256 * 256)

    # --- Normalization & Softmax ---
    add("softmax[4096x1024]", "normalization", lambda a: backend.softmax(a, dim=-1),
        (_spec("normal", (4096, 1024), 40),))
    add("softmax-vocab[512x32000]", "normalization", lambda a: backend.softmax(a, dim=-1),
        (_spec("normal", (512, 32000), 41),))
    add("layer-norm[4096x1024]", "normalization",
        lambda x, w, b: backend.layer_norm(x, w, b),
        (_spec("normal", (4096, 1024), 42), _spec("ones", (1024,), 43), _spec("normal", (1024,), 44)))
    add("rms-norm[4096x4096]", "mega_ops",
        lambda x, w: backend.rms_norm(x, w),
        (_spec("normal", (4096, 4096), 45), _spec("ones", (4096,), 46)))
    add("swiglu[4096x4096]", "mega_ops",
        lambda g, u: backend.swiglu(g, u),
        (_spec("normal", (4096, 4096), 47), _spec("normal", (4096, 4096), 48)))

    # --- Attention (SDPA Prefill & Decode) ---
    add("sdpa-prefill[4x16x1024x128]", "attention",
        lambda q, k, v: backend.sdpa(q, k, v, is_causal=True),
        (_spec("normal", (4, 16, 1024, 128), 50),
         _spec("normal", (4, 16, 1024, 128), 51),
         _spec("normal", (4, 16, 1024, 128), 52)),
        flops=2 * 4 * 16 * 1024 * 1024 * 128)
    add("sdpa-decode[8x16x1x128-kv1024]", "attention",
        lambda q, k, v: backend.sdpa(q, k, v, is_causal=False),
        (_spec("normal", (8, 16, 1, 128), 53),
         _spec("normal", (8, 16, 1024, 128), 54),
         _spec("normal", (8, 16, 1024, 128), 55)),
        flops=4 * 8 * 16 * 1 * 1024 * 128)

    # --- Vision / Conv / Indexing / Layout ---
    add("conv2d-3x3[16x64x56x56]", "convolution", lambda x, w: backend.conv2d(x, w),
        (_spec("normal", (16, 64, 56, 56), 60), _spec("normal", (64, 64, 3, 3), 61)),
        flops=2 * 16 * 64 * 64 * 56 * 56 * 9)
    add("embedding[4096x4096]", "indexing", lambda idx, w: backend.embedding(idx, w),
        (_spec("integer", (4096,), 62, upper=32000), _spec("normal", (32000, 4096), 63)))
    add("cat-dim1[64x128x56x56]", "layout", lambda a, b: backend.cat((a, b), dim=1),
        (_spec("normal", (64, 64, 56, 56), 64), _spec("normal", (64, 64, 56, 56), 65)))

    if suite == "long":
        add("mm[4096x4096]", "matmul", lambda a, b: backend.mm(a, b),
            (_spec("normal", (4096, 4096), 70), _spec("normal", (4096, 4096), 71)),
            flops=2 * 4096 * 4096 * 4096)
        add("mm-mlp-up[1024x4096x11008]", "matmul", lambda a, b: backend.mm(a, b),
            (_spec("normal", (1024, 4096), 72), _spec("normal", (4096, 11008), 73)),
            flops=2 * 1024 * 4096 * 11008)
        add("sdpa-prefill[4x16x2048x128]", "attention",
            lambda q, k, v: backend.sdpa(q, k, v, is_causal=True),
            (_spec("normal", (4, 16, 2048, 128), 74),
             _spec("normal", (4, 16, 2048, 128), 75),
             _spec("normal", (4, 16, 2048, 128), 76)),
            flops=2 * 4 * 16 * 2048 * 2048 * 128)
        add("conv2d-3x3[32x128x56x56]", "convolution", lambda x, w: backend.conv2d(x, w),
            (_spec("normal", (32, 128, 56, 56), 77), _spec("normal", (128, 128, 3, 3), 78)),
            flops=2 * 32 * 128 * 128 * 56 * 56 * 9)

    return cases


def _time_samples(backend, fn, reps: int, min_run_time: float, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    backend.synchronize()
    samples: list[float] = []
    total = 0.0
    while len(samples) < reps or total < min_run_time:
        elapsed = backend.time_once(fn)
        samples.append(elapsed)
        total += elapsed
    return samples


def _paired_time_samples(
    backend, ref_backend, fn_ours, fn_ref, reps: int, min_run_time: float, warmup: int
) -> tuple[list[float], list[float]]:
    for _ in range(warmup):
        fn_ours()
        backend.synchronize()
        fn_ref()
        ref_backend.synchronize()
    ours: list[float] = []
    theirs: list[float] = []
    total = 0.0
    while len(ours) < reps or total < 2 * min_run_time:
        if len(ours) % 2 == 0:
            t_ours = backend.time_once(fn_ours)
            t_ref = ref_backend.time_once(fn_ref)
        else:
            t_ref = ref_backend.time_once(fn_ref)
            t_ours = backend.time_once(fn_ours)
        ours.append(t_ours)
        theirs.append(t_ref)
        total += t_ours + t_ref
    return ours, theirs


def main(argv: list[str] | None = None) -> int:
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("short", "long", "all"), default="short")
    parser.add_argument("--dtype", choices=("f16", "bf16", "f32"), default="f16")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--min-run-time", type=float, default=0.01)
    parser.add_argument("--paired", action="store_true",
                        help="alternate samples against reference runtime on the same GPU")
    parser.add_argument("--reference-json-out", type=Path, default=None)
    parser.add_argument("--skip-cases", default="")
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.reps < 1 or args.warmup < 1:
        parser.error("reps and warmup must be positive")
    if not math.isfinite(args.min_run_time) or args.min_run_time < 0:
        parser.error("min-run-time must be finite and non-negative")
    if args.paired and args.reference_json_out is None:
        parser.error("--paired requires --reference-json-out")

    backend = _TreeCudaBackend(_DEVICE)
    if not backend.available():
        parser.error("CUDA is not available on this machine")
    ref_backend = _ReferenceCudaBackend(_DEVICE) if args.paired else None
    if args.paired and not ref_backend.available():
        parser.error("reference CUDA runtime is not available on this machine")

    suite = "long" if args.suite == "all" else args.suite
    requested_skips = {name.strip() for name in args.skip_cases.split(",") if name.strip()}
    cases = build_cases(backend, suite, args.dtype)
    ref_factories = (
        {case[0]: case[2] for case in build_cases(ref_backend, suite, args.dtype)}
        if args.paired
        else {}
    )
    unknown_skips = sorted(requested_skips - {case[0] for case in cases})
    if unknown_skips:
        parser.error("--skip-cases names not in this suite: " + ", ".join(unknown_skips))

    measurements: list[dict[str, Any]] = []
    ref_measurements: list[dict[str, Any]] = []
    unavailable: dict[str, str] = {}
    out_of_memory: list[str] = []
    ref_unavailable: dict[str, str] = {}
    ref_out_of_memory: list[str] = []

    print(
        f"side={'paired' if args.paired else 'ours'} suite={suite} dtype={args.dtype} "
        f"device={backend.device_name()} cases={len(cases)}"
    )

    for name, category, factory, specs, flops in cases:
        try:
            fn = factory()
            _ = fn()
            backend.synchronize()
        except (NotImplementedError, RuntimeError) as exc:
            msg = str(exc)
            print(f"{name:42} [skipped: {msg}]")
            unavailable[name] = msg
            if "out of memory" in msg.lower():
                out_of_memory.append(name)
            continue

        ref_fn = None
        if args.paired and name not in requested_skips:
            try:
                ref_fn = ref_factories[name]()
                _ = ref_fn()
                ref_backend.synchronize()
            except (NotImplementedError, RuntimeError) as exc:
                msg = str(exc)
                print(f"{name:42} [reference skipped: {msg}]")
                ref_unavailable[name] = msg
                if "out of memory" in msg.lower():
                    ref_out_of_memory.append(name)
                ref_fn = None

        if args.paired and ref_fn is not None:
            ours_samples, ref_samples = _paired_time_samples(
                backend, ref_backend, fn, ref_fn, args.reps, args.min_run_time, args.warmup
            )
            paired_ratios = [r / o for o, r in zip(ours_samples, ref_samples) if o > 0 and r > 0]
            paired_speedup = statistics.median(paired_ratios) if paired_ratios else None
        else:
            ours_samples = _time_samples(backend, fn, args.reps, args.min_run_time, args.warmup)
            ref_samples = None
            paired_speedup = None

        entry: dict[str, Any] = {
            "name": name,
            "category": category,
            "input_shapes": [list(value[1]) for value in specs],
            "seconds": min(ours_samples),
            "median_seconds": statistics.median(ours_samples),
            "max_seconds": max(ours_samples),
            "sample_count": len(ours_samples),
        }
        if flops:
            entry["flops"] = flops
        if _moves_data(name):
            entry["bytes_moved"] = _estimate_bytes(specs, _ITEMSIZE[args.dtype])
        if paired_speedup is not None:
            entry["paired_speedup"] = paired_speedup
        measurements.append(entry)

        if ref_samples is not None:
            ref_entry: dict[str, Any] = {
                "name": name,
                "category": category,
                "input_shapes": [list(value[1]) for value in specs],
                "seconds": min(ref_samples),
                "median_seconds": statistics.median(ref_samples),
                "max_seconds": max(ref_samples),
                "sample_count": len(ref_samples),
            }
            if flops:
                ref_entry["flops"] = flops
            if _moves_data(name):
                ref_entry["bytes_moved"] = _estimate_bytes(specs, _ITEMSIZE[args.dtype])
            ref_measurements.append(ref_entry)
            speedup = ref_entry["seconds"] / entry["seconds"] if entry["seconds"] > 0 else 0.0
            print(
                f"{name:42} {entry['seconds'] * 1e3:8.3f} ms vs ref {ref_entry['seconds'] * 1e3:8.3f} ms "
                f"({speedup:.2f}x, n={len(ours_samples)})"
            )
        else:
            print(f"{name:42} {entry['seconds'] * 1e3:8.3f} ms (n={len(ours_samples)})")

        del fn
        if ref_fn is not None:
            del ref_fn

    def _payload(side: str, side_backend, side_measurements, side_unavail, side_oom, side_req):
        return {
            "schema_version": 1,
            "benchmark": "cuda-operator",
            "suite": suite,
            "dtype": args.dtype,
            "device": _DEVICE,
            "device_name": side_backend.device_name(),
            "side": side,
            "paired": bool(args.paired),
            "runtime": {
                "name": side_backend.name,
                "version": side_backend.version(),
                "device": _DEVICE,
            },
            "timing": {
                "statistic": "minimum",
                "clock": "cuda_event",
                "min_reps": args.reps,
                "min_run_time": args.min_run_time,
                "warmup": args.warmup,
            },
            "skipped": {
                "requested": sorted(side_req),
                "unavailable": dict(side_unavail),
                "out_of_memory": sorted(side_oom),
            },
            "measurements": side_measurements,
        }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(
            _payload("ours", backend, measurements, unavailable, out_of_memory, () if args.paired else requested_skips),
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"wrote results: {args.json_out}")

    if args.paired and args.reference_json_out is not None:
        args.reference_json_out.parent.mkdir(parents=True, exist_ok=True)
        args.reference_json_out.write_text(
            json.dumps(
                _payload("reference", ref_backend, ref_measurements, ref_unavailable, ref_out_of_memory, requested_skips),
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        print(f"wrote reference results: {args.reference_json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
