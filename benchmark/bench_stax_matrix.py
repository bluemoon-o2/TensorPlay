"""Compare time to first result and steady-state execution across graphs."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import tensorplay as tp


CASES = {
    "pointwise": (((1024, 1024),), lambda m, x: (x.sin() + x.cos()) * 0.5 + x.relu()),
    "reduce_rows": (((1024, 1024),), lambda m, x: x.sum(dim=1)),
    "reduce_columns": (((1024, 1024),), lambda m, x: x.sum(dim=0)),
    "softmax": (((512, 1024),), lambda m, x: m.softmax(x, dim=-1)),
    "softmax_small": (((32, 128),), lambda m, x: m.softmax(x, dim=-1)),
    "softmax_wide": (((128, 4096),), lambda m, x: m.softmax(x, dim=-1)),
    "softmax_axis": (((256, 512),), lambda m, x: m.softmax(x, dim=0)),
    "layer_norm": (((512, 1024),), lambda m, x: m.nn.functional.layer_norm(x, (1024,))),
    "layer_norm_small": (((32, 128),), lambda m, x: m.nn.functional.layer_norm(x, (128,))),
    "layer_norm_wide": (((128, 4096),), lambda m, x: m.nn.functional.layer_norm(x, (4096,))),
    "matmul": (((256, 512), (512, 512)), lambda m, x, y: x @ y),
    "linear_relu": (((256, 512), (512, 512), (512,)), lambda m, x, w, b: (x @ w + b).relu()),
    "conv_relu": (((8, 32, 32, 32), (64, 32, 3, 3)), lambda m, x, w: m.nn.functional.conv2d(x, w, padding=1).relu()),
}


def measure(device, warmup, iterations, rounds, selected):
    tp.set_num_threads(1)
    torch.set_num_threads(1)
    if device == "cuda":
        tp.set_float32_matmul_precision("highest")
        torch.set_float32_matmul_precision("highest")
        tp.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    results = []

    def sync():
        if device == "cuda":
            tp.cuda.synchronize()
            torch.cuda.synchronize()

    def first_result(factory, inputs):
        sync()
        start = time.perf_counter()
        fn = factory()
        output = fn(*inputs)
        sync()
        return fn, output, (time.perf_counter() - start) * 1000

    def check(actual, expected):
        a = actual.cpu().numpy()
        b = expected.cpu().numpy()
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"output metadata mismatch {(a.shape, a.dtype)} vs {(b.shape, b.dtype)}")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError("nonfinite result on finite input")
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=1e-4, equal_nan=False)
        return float(np.max(np.abs(a - b), initial=0))

    for index, (name, (shapes, operation)) in enumerate(CASES.items()):
        if selected and name not in selected:
            continue
        # A filtered case uses the same inputs as its full-matrix row.
        rng = np.random.default_rng([20261116, index])
        arrays = [rng.standard_normal(shape, dtype=np.float32) for shape in shapes]
        tp_args = [tp.from_numpy(a.copy()).to(device) for a in arrays]
        reference_args = [torch.from_numpy(a.copy()).to(device) for a in arrays]

        if len(shapes) == 1:
            def tp_region(x):
                return operation(tp, x)

            def reference_region(x):
                return operation(torch, x)
        elif len(shapes) == 2:
            def tp_region(x, y):
                return operation(tp, x, y)

            def reference_region(x, y):
                return operation(torch, x, y)
        else:
            def tp_region(x, y, z):
                return operation(tp, x, y, z)

            def reference_region(x, y, z):
                return operation(torch, x, y, z)

        try:
            # Reset between graphs that reuse a code object. A fresh worker
            # includes lazy compiler imports in the first-result interval.
            if results:
                torch._dynamo.reset()
            first = [
                (lambda: tp.compile(tp_region, strict_native=True, fullgraph=True), tp_args),
                (lambda: torch.compile(reference_region, fullgraph=True), reference_args),
            ]
            ready = [None, None]
            for side in (index % 2, 1 - index % 2):
                ready[side] = first_result(*first[side])
            compiled, result, stax_ready = ready[0]
            reference, expected, ref_ready = ready[1]
            first_error = check(result, expected)
            check(tp_region(*tp_args), expected)
            # A second batch checks that the cached entry observes new data.
            fresh = [rng.standard_normal(s, dtype=np.float32) for s in shapes]
            fresh_error = check(
                compiled(*(tp.from_numpy(a.copy()).to(device) for a in fresh)),
                reference(*(torch.from_numpy(a.copy()).to(device) for a in fresh)),
            )
            calls = [
                lambda: compiled(*tp_args),
                lambda: reference(*reference_args),
                lambda: tp_region(*tp_args),
            ]
            for _ in range(warmup):
                for call in calls:
                    call()
            sync()
            samples = [[] for _ in calls]
            for turn in range(rounds):
                for offset in range(len(calls)):
                    side = (turn + offset) % len(calls)
                    call = calls[side]
                    sync()
                    start = time.perf_counter()
                    for _ in range(iterations):
                        call()
                    sync()
                    samples[side].append((time.perf_counter() - start) * 1000 / iterations)
            stax, reference_ms, eager = (statistics.median(values) for values in samples)
            artifacts = list(compiled._tensorplay_cache.values())
            if len(artifacts) != 1:
                raise AssertionError(f"expected one static specialization, found {len(artifacts)}")
            codegen = getattr(artifacts[0], "_tensorplay_codegen", None)
            if not codegen:
                raise AssertionError("no native lowering reported by the compiled region")
            item = {
                "name": name, "device": device, "stax_ms": stax,
                "codegen": codegen, "cold": False,
                "runtime": str(tp.__version__), "extension": str(tp._C.__file__),
                "reference_runtime": str(torch.__version__),
                "max_abs_error": max(first_error, fresh_error),
                "reference_ms": reference_ms, "speedup": reference_ms / stax,
                "eager_ms": eager, "vs_eager": eager / stax,
                "stax_ready_ms": stax_ready, "reference_ready_ms": ref_ready,
                "ready_speedup": ref_ready / stax_ready,
                "warmup": warmup, "iterations": iterations, "rounds": rounds,
                "samples_ms": dict(zip(("stax", "reference", "eager"), samples)),
            }
            print(f"{device:4} {name:16} stax={stax:9.4f} ms reference={reference_ms:9.4f} ms "
                  f"speedup={reference_ms / stax:6.3f}x vs_eager={eager / stax:6.3f}x "
                  f"ready={stax_ready:.1f}/{ref_ready:.1f} ms {codegen}", flush=True)
        except Exception as exc:
            item = {"name": name, "device": device, "error": f"{type(exc).__name__}: {exc}"}
            print(f"{device:4} {name:16} ERROR {item['error']}", flush=True)
        results.append(item)
    return results


def cold_measure(args):
    """Run each row in a fresh process with empty compiler cache directories."""
    results = []
    for name in CASES:
        if args.case and name not in args.case:
            continue
        with tempfile.TemporaryDirectory(prefix="stax-matrix-") as root:
            path = Path(root) / "result.json"
            env = os.environ.copy()
            env.pop("TRITON_CACHE_DIR", None)
            env.update(
                TP_CACHE_DIR=f"{root}/stax",
                TP_STAX_CACHE_DIR=f"{root}/kernels",
                TP_TRITON_CACHE_DIR=f"{root}/triton",
                TORCHINDUCTOR_CACHE_DIR=f"{root}/reference",
                CUDA_CACHE_PATH=f"{root}/driver",
            )
            child = subprocess.run([
                sys.executable, __file__, "--case", name, "--device", args.device,
                "--warmup", str(args.warmup), "--iterations", str(args.iterations),
                "--rounds", str(args.rounds), "--json-out", str(path),
            ], env=env)
            if path.exists():
                item, = json.loads(path.read_text())
            else:
                item = {"name": name, "device": args.device}
            if child.returncode:
                item.setdefault("error", f"worker exited with {child.returncode}")
            item["cold"] = True
            results.append(item)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--cold", action="store_true", help="Isolate each graph and its compiler caches")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or min(args.iterations, args.rounds) < 1:
        parser.error("warmup must be nonnegative and iteration counts must be positive")
    results = cold_measure(args) if args.cold else measure(
        args.device, args.warmup, args.iterations, args.rounds, args.case
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")
    if any("error" in item for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
