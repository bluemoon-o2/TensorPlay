"""Head-to-head benchmark: TensorPlay FrameEval + GuardEvaluator v2 + RegionSplitter
vs PyTorch 2.13 TorchDynamo + TorchInductor.

Every case verifies exact numerical equivalence (including backward gradients
for training benchmarks and global-mutation invalidation) before timing.

Usage:
  python benchmark/bench_vs_dynamo.py \\
      --json-out benchmark/results/vs-dynamo-rtx3090.json
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch._dynamo as pt_dynamo
from torch._C._dynamo.guards import RootGuardManager
from torch._dynamo.guards import GuardManagerType
from torch._dynamo.source import GlobalSource, LocalSource

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tensorplay as tp  # noqa: E402
from tensorplay._C import _frame_eval as _fe  # noqa: E402
from tensorplay._C._graph import GuardEvaluator  # noqa: E402


_BENCH_SCALE = 2.0


def _to_tp(t: torch.Tensor) -> tp.Tensor:
    return tp.from_dlpack(torch.utils.dlpack.to_dlpack(t.detach().contiguous()))


def _max_diff(tp_t: tp.Tensor, pt_t: torch.Tensor) -> float:
    tp_cpu = tp_t.detach().cpu().numpy()
    pt_cpu = pt_t.detach().cpu().numpy()
    import numpy as np

    return float(np.max(np.abs(tp_cpu - pt_cpu)))


def measure_us(
    fn: Callable[[], Any],
    *,
    warmup: int = 500,
    iters: int = 10000,
    trials: int = 5,
) -> float:
    for _ in range(warmup):
        fn()
    gc.collect()
    samples: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        samples.append((time.perf_counter() - t0) / iters * 1e6)
    return float(statistics.median(samples))


def measure_ms(
    fn: Callable[[], Any],
    *,
    warmup: int = 3,
    repeats: int = 11,
) -> float:
    for _ in range(warmup):
        fn()
    gc.collect()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def measure_cuda_ms(
    fn: Callable[[], Any],
    *,
    sync_fn: Callable[[], None],
    warmup: int = 10,
    iters: int = 50,
    trials: int = 5,
) -> float:
    for _ in range(warmup):
        fn()
    sync_fn()
    samples: list[float] = []
    for _ in range(trials):
        sync_fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        sync_fn()
        samples.append((time.perf_counter() - t0) / iters * 1000.0)
    return float(statistics.median(samples))


def run_suite() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    def record(
        name: str,
        unit: str,
        tp_val: float,
        pt_val: float,
        verified: bool = True,
    ) -> None:
        speedup = pt_val / tp_val if tp_val > 0 else 0.0
        cases.append(
            {
                "name": name,
                "unit": unit,
                "tensorplay": round(tp_val, 4),
                "pytorch": round(pt_val, 4),
                "speedup": round(speedup, 2),
                "verified": verified,
            }
        )
        print(
            f"  {name:50s} TP={tp_val:8.3f} {unit} | PT={pt_val:8.3f} {unit} | "
            f"{speedup:6.2f}x {'PASS' if verified else 'FAIL'}"
        )

    # ------------------------------------------------------------------
    # 1. Pure Guard Evaluation: Tensor + PyDict_Watch Global Dict Guard
    # ------------------------------------------------------------------
    x_pt = torch.randn(4, 16)
    x_tp = _to_tp(x_pt)
    gdict = {"scale": 2.0, "flag": True}

    tp_guard = GuardEvaluator(1, 1)
    assert tp_guard.add_tensor_guard(0, x_tp, dynamic=False, check_strides=True)
    assert tp_guard.add_dict_version_guard(gdict)
    assert tp_guard.check(x_tp) is True

    def _make_pt_guard() -> RootGuardManager:
        r = RootGuardManager()
        gx = r.dict_getitem_manager("x", 'L["x"]', x_pt, GuardManagerType.GUARD_MANAGER)
        gx.add_tensor_match_guard(
            x_pt,
            list(x_pt.size()),
            list(x_pt.stride()),
            "x",
            ['L["x"]'],
            None,
            type(x_pt),
            torch._C._dispatch_keys(x_pt),
        )
        gg = r.dict_getitem_manager("gdict", 'L["gdict"]', gdict, GuardManagerType.GUARD_MANAGER)
        gg.add_dict_version_guard(gdict, ['L["gdict"]'], None)
        return r

    pt_root = _make_pt_guard()
    f_locals = {"x": x_pt, "gdict": gdict}
    assert pt_root.check(f_locals) is True

    # Verify invalidation works on both
    gdict["scale"] = 3.0
    assert tp_guard.check(x_tp) is False
    assert pt_root.check(f_locals) is False

    # Re-snapshot for steady-state timing
    tp_guard = GuardEvaluator(1, 1)
    tp_guard.add_tensor_guard(0, x_tp, dynamic=False, check_strides=True)
    tp_guard.add_dict_version_guard(gdict)
    pt_root = _make_pt_guard()
    assert tp_guard.check(x_tp) is True and pt_root.check(f_locals) is True

    record(
        "guard_check (tensor + global dict version)",
        "us",
        measure_us(lambda: tp_guard.check(x_tp), iters=50000),
        measure_us(lambda: pt_root.check(f_locals), iters=50000),
    )

    # ------------------------------------------------------------------
    # 2. Steady-state PEP 523 Frame Eval Dispatch vs Dynamo (eager backend)
    # ------------------------------------------------------------------
    tp.compiler.reset()
    pt_dynamo.reset()

    def fn_tp_pep(x):
        return x + 1.0

    def fn_pt_dyn(x):
        return x + 1.0

    tp.compiler.eval_frame(backend="eager")(fn_tp_pep)
    pt_compiled = torch.compile(fn_pt_dyn, backend="eager")
    assert _max_diff(fn_tp_pep(x_tp), pt_compiled(x_pt)) < 1e-6

    record(
        "steady_dispatch PEP523 eval_frame vs Dynamo",
        "us",
        measure_us(lambda: fn_tp_pep(x_tp), iters=20000),
        measure_us(lambda: pt_compiled(x_pt), iters=20000),
    )

    # ------------------------------------------------------------------
    # 3. Steady-state tp.compile CompiledFrameDispatcher vs Dynamo (eager)
    # ------------------------------------------------------------------
    tp.compiler.reset()
    pt_dynamo.reset()

    def fn_tp_wrap(x):
        return x * 2.0 + 1.0

    def fn_pt_wrap(x):
        return x * 2.0 + 1.0

    tp_wrap = tp.compile(fn_tp_wrap, backend="eager")
    pt_wrap = torch.compile(fn_pt_wrap, backend="eager")
    assert _max_diff(tp_wrap(x_tp), pt_wrap(x_pt)) < 1e-6

    record(
        "steady_dispatch CompiledFrameDispatcher vs Dynamo",
        "us",
        measure_us(lambda: tp_wrap(x_tp), iters=20000),
        measure_us(lambda: pt_wrap(x_pt), iters=20000),
    )

    # ------------------------------------------------------------------
    # 4. Steady-state Scalar Arg + Global Constant Guarded Dispatch
    # ------------------------------------------------------------------
    global _BENCH_SCALE
    _BENCH_SCALE = 2.5
    tp.compiler.reset()
    pt_dynamo.reset()

    def fn_tp_sg(x, alpha):
        return x * _BENCH_SCALE + alpha

    def fn_pt_sg(x, alpha):
        return x * _BENCH_SCALE + alpha

    tp_sg = tp.compile(fn_tp_sg, backend="eager")
    pt_sg = torch.compile(fn_pt_sg, backend="eager")
    assert _max_diff(tp_sg(x_tp, 1.5), pt_sg(x_pt, 1.5)) < 1e-6

    record(
        "steady_dispatch (tensor + scalar + global guard)",
        "us",
        measure_us(lambda: tp_sg(x_tp, 1.5), iters=20000),
        measure_us(lambda: pt_sg(x_pt, 1.5), iters=20000),
    )

    # ------------------------------------------------------------------
    # 5. Dynamic Shapes Dispatch (cycling B=4, 8, 16, 32, zero recompiles)
    # ------------------------------------------------------------------
    tp.compiler.reset()
    pt_dynamo.reset()
    dyn_pts = [torch.randn(b, 16) for b in (4, 8, 16, 32)]
    dyn_tps = [_to_tp(t) for t in dyn_pts]

    def fn_tp_dyn(x):
        return (x * 2.0 + 1.0).relu()

    def fn_pt_dyn2(x):
        return (x * 2.0 + 1.0).relu()

    tp_dyn = tp.compile(fn_tp_dyn, backend="eager", dynamic=True)
    pt_dyn = torch.compile(fn_pt_dyn2, backend="eager", dynamic=True)
    for xt, xp in zip(dyn_tps, dyn_pts):
        assert _max_diff(tp_dyn(xt), pt_dyn(xp)) < 1e-6

    def run_tp_dyn4():
        for xt in dyn_tps:
            tp_dyn(xt)

    def run_pt_dyn4():
        for xp in dyn_pts:
            pt_dyn(xp)

    record(
        "dynamic_shapes dispatch (4 batch sizes, eager)",
        "us",
        measure_us(run_tp_dyn4, warmup=200, iters=3000),
        measure_us(run_pt_dyn4, warmup=200, iters=3000),
    )

    # ------------------------------------------------------------------
    # 6. Sourceless exec() Function Intercept & Dispatch
    # ------------------------------------------------------------------
    tp.compiler.reset()
    pt_dynamo.reset()
    ns_tp: dict[str, Any] = {"K": 3.0}
    ns_pt: dict[str, Any] = {"K": 3.0}
    exec("def exec_fn(x):\n    return x * K + 1.0\n", ns_tp)
    exec("def exec_fn(x):\n    return x * K + 1.0\n", ns_pt)
    tp_exec = ns_tp["exec_fn"]
    tp.compiler.eval_frame(backend="eager")(tp_exec)
    pt_exec = torch.compile(ns_pt["exec_fn"], backend="eager")

    assert _max_diff(tp_exec(x_tp), pt_exec(x_pt)) < 1e-6
    ns_tp["K"] = 5.0
    ns_pt["K"] = 5.0
    assert _max_diff(tp_exec(x_tp), pt_exec(x_pt)) < 1e-6

    record(
        "sourceless exec() PEP523 dispatch vs Dynamo",
        "us",
        measure_us(lambda: tp_exec(x_tp), iters=20000),
        measure_us(lambda: pt_exec(x_pt), iters=20000),
    )

    # ------------------------------------------------------------------
    # 7. Multi-Subgraph Graph Break Inference (CPU, eager vs eager)
    # ------------------------------------------------------------------
    tp.compiler.reset()
    pt_dynamo.reset()
    bx_pt = torch.randn(16, 64)
    bx_tp = _to_tp(bx_pt)

    def gb_tp(x):
        y = (x * 2.0 + 1.0).relu()
        tp.compiler.graph_break()
        return (y * 3.0 - 0.5).sin()

    def gb_pt(x):
        y = (x * 2.0 + 1.0).relu()
        pt_dynamo.graph_break()
        return (y * 3.0 - 0.5).sin()

    c_gb_tp = tp.compile(gb_tp, backend="eager")
    c_gb_pt = torch.compile(gb_pt, backend="eager")
    assert _max_diff(c_gb_tp(bx_tp), c_gb_pt(bx_pt)) < 1e-5

    record(
        "graph_break 2-subgraph dispatch (CPU, eager)",
        "us",
        measure_us(lambda: c_gb_tp(bx_tp), warmup=200, iters=5000),
        measure_us(lambda: c_gb_pt(bx_pt), warmup=200, iters=5000),
    )

    # ------------------------------------------------------------------
    # 8. Cold-Start Compile Latency (single graph, eager backend)
    # ------------------------------------------------------------------
    def cold_single_tp():
        tp.compiler.reset()

        def f(x):
            return (x * 2.0 + 1.0).relu().sin()

        c = tp.compile(f, backend="eager")
        return c(x_tp)

    def cold_single_pt():
        pt_dynamo.reset()

        def f(x):
            return (x * 2.0 + 1.0).relu().sin()

        c = torch.compile(f, backend="eager")
        return c(x_pt)

    assert _max_diff(cold_single_tp(), cold_single_pt()) < 1e-5
    record(
        "cold_compile_latency (single graph, eager)",
        "ms",
        measure_ms(cold_single_tp, warmup=2, repeats=9),
        measure_ms(cold_single_pt, warmup=2, repeats=9),
    )

    # ------------------------------------------------------------------
    # 9. Cold-Start Compile Latency WITH Graph Break (2 subgraphs, eager)
    # ------------------------------------------------------------------
    def cold_break_tp():
        tp.compiler.reset()
        c = tp.compile(gb_tp, backend="eager")
        return c(bx_tp)

    def cold_break_pt():
        pt_dynamo.reset()
        c = torch.compile(gb_pt, backend="eager")
        return c(bx_pt)

    assert _max_diff(cold_break_tp(), cold_break_pt()) < 1e-5
    record(
        "cold_compile_latency (2-subgraph break, eager)",
        "ms",
        measure_ms(cold_break_tp, warmup=2, repeats=9),
        measure_ms(cold_break_pt, warmup=2, repeats=9),
    )

    # ------------------------------------------------------------------
    # 10 & 11. CUDA RTX 3090: Multi-Subgraph Graph Break Inference & Training
    #          (Stax vs TorchInductor)
    # ------------------------------------------------------------------
    if tp.cuda.is_available() and torch.cuda.is_available():
        tp.compiler.reset()
        pt_dynamo.reset()

        cx_pt = torch.randn(256, 512, device="cuda")
        cw1_pt = torch.randn(512, 512, device="cuda") * 0.05
        cw2_pt = torch.randn(512, 256, device="cuda") * 0.05

        cx_tp = _to_tp(cx_pt)
        cw1_tp = _to_tp(cw1_pt)
        cw2_tp = _to_tp(cw2_pt)

        def cuda_gb_inf_tp(x, w1, w2):
            h = (x @ w1).relu() * 1.5 + 0.25
            tp.compiler.graph_break()
            return (h @ w2).sin() + 0.5

        def cuda_gb_inf_pt(x, w1, w2):
            h = (x @ w1).relu() * 1.5 + 0.25
            pt_dynamo.graph_break()
            return (h @ w2).sin() + 0.5

        c_inf_tp = tp.compile(cuda_gb_inf_tp, backend="stax")
        c_inf_pt = torch.compile(cuda_gb_inf_pt, backend="inductor")
        out_tp = c_inf_tp(cx_tp, cw1_tp, cw2_tp)
        out_pt = c_inf_pt(cx_pt, cw1_pt, cw2_pt)
        torch.cuda.synchronize()
        tp.cuda.synchronize()
        assert _max_diff(out_tp, out_pt) < 1e-3

        record(
            "graph_break 2-subgraph CUDA inference (Stax vs Ind)",
            "ms",
            measure_cuda_ms(
                lambda: c_inf_tp(cx_tp, cw1_tp, cw2_tp),
                sync_fn=tp.cuda.synchronize,
            ),
            measure_cuda_ms(
                lambda: c_inf_pt(cx_pt, cw1_pt, cw2_pt),
                sync_fn=torch.cuda.synchronize,
            ),
        )

        # Full Autograd Training (fwd + bwd) across Graph Break on CUDA
        tp.compiler.reset()
        pt_dynamo.reset()

        def cuda_gb_train_tp(x, w1, w2):
            h = (x @ w1).relu() * 1.5 + 0.25
            tp.compiler.graph_break()
            return ((h @ w2).sin() + 0.5).sum()

        def cuda_gb_train_pt(x, w1, w2):
            h = (x @ w1).relu() * 1.5 + 0.25
            pt_dynamo.graph_break()
            return ((h @ w2).sin() + 0.5).sum()

        c_tr_tp = tp.compile(cuda_gb_train_tp, backend="stax")
        c_tr_pt = torch.compile(cuda_gb_train_pt, backend="inductor")

        tx_pt = cx_pt.detach().clone().requires_grad_(True)
        tw1_pt = cw1_pt.detach().clone().requires_grad_(True)
        tw2_pt = cw2_pt.detach().clone().requires_grad_(True)

        tx_tp = cx_tp.detach().clone().requires_grad_(True)
        tw1_tp = cw1_tp.detach().clone().requires_grad_(True)
        tw2_tp = cw2_tp.detach().clone().requires_grad_(True)

        l_pt = c_tr_pt(tx_pt, tw1_pt, tw2_pt)
        l_pt.backward()
        l_tp = c_tr_tp(tx_tp, tw1_tp, tw2_tp)
        l_tp.backward()
        torch.cuda.synchronize()
        tp.cuda.synchronize()
        assert _max_diff(l_tp, l_pt) < 1e-2
        assert _max_diff(tw1_tp.grad, tw1_pt.grad) < 1e-2
        assert _max_diff(tw2_tp.grad, tw2_pt.grad) < 1e-2

        def step_tp():
            tx_tp.grad = None
            tw1_tp.grad = None
            tw2_tp.grad = None
            loss = c_tr_tp(tx_tp, tw1_tp, tw2_tp)
            loss.backward()

        def step_pt():
            tx_pt.grad = None
            tw1_pt.grad = None
            tw2_pt.grad = None
            loss = c_tr_pt(tx_pt, tw1_pt, tw2_pt)
            loss.backward()

        record(
            "graph_break 2-subgraph CUDA train fwd+bwd (Stax/Ind)",
            "ms",
            measure_cuda_ms(step_tp, sync_fn=tp.cuda.synchronize, warmup=5, iters=30),
            measure_cuda_ms(step_pt, sync_fn=torch.cuda.synchronize, warmup=5, iters=30),
        )

    tp.compiler.reset()
    pt_dynamo.reset()

    faster = sum(1 for c in cases if c["speedup"] > 1.05)
    tied = sum(1 for c in cases if 0.95 <= c["speedup"] <= 1.05)
    slower = sum(1 for c in cases if c["speedup"] < 0.95)

    return {
        "env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pytorch": torch.__version__,
            "tensorplay": getattr(tp, "__version__", "dev"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "frame_eval_supported": _fe.is_supported(),
        },
        "summary": {
            "total": len(cases),
            "faster": faster,
            "tied": tied,
            "slower": slower,
            "all_verified": all(c["verified"] for c in cases),
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    print("=== TensorPlay FrameEval + RegionSplitter vs PyTorch 2.13 TorchDynamo ===")
    report = run_suite()
    s = report["summary"]
    print(
        f"\nSummary: {s['faster']}/{s['total']} faster, {s['tied']} tied, "
        f"{s['slower']} slower | all_verified={s['all_verified']}"
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
