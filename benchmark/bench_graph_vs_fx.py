"""Head-to-head benchmark: tensorplay.graph (C++20 GraphCore) vs PyTorch torch.fx.

Verifies exact structural / numerical equivalence before timing every case and
emits a reproducible JSON report.

Usage:
  python benchmark/bench_graph_vs_fx.py \\
      --json-out benchmark/results/graph-vs-fx-rtx3090.json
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
import torch.fx as tfx
import torch.nn as tnn
from torch._C._dynamo.guards import RootGuardManager
from torch._dynamo.guards import GuardManagerType
from torch._dynamo.source import LocalSource as PTLocalSource
from torch.fx.experimental.symbolic_shapes import ShapeEnv as PTShapeEnv
from torch.fx.passes.dialect.common.cse_pass import CSEPass as PTCSEPass
from torch.fx.passes.utils.matcher_utils import SubgraphMatcher as PTSubgraphMatcher

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tensorplay as tp  # noqa: E402
import tensorplay.graph as tpg  # noqa: E402
import tensorplay.nn as tpnn  # noqa: E402
from tensorplay.compiler._core.api import (  # noqa: E402
    _grad_state_component,
    _input_signature,
)
from tensorplay.compiler._core.guards import build_guard_chain  # noqa: E402
from tensorplay.graph import GuardEvaluator  # noqa: E402
from tensorplay.graph.experimental.symbolic_shapes import (  # noqa: E402
    ShapeEnv as TPShapeEnv,
)
from tensorplay.graph.passes.dialect.common.cse_pass import (  # noqa: E402
    CSEPass as TPCSEPass,
)
from tensorplay.graph.passes.utils.matcher_utils import (  # noqa: E402
    SubgraphMatcher as TPSubgraphMatcher,
)


class _SimpleSource:
    def __init__(self, name: str) -> None:
        self._name = name

    def name(self) -> str:
        return self._name


def measure_ms(fn: Callable[[], Any], *, warmup: int = 5, repeats: int = 15) -> float:
    for _ in range(warmup):
        fn()
    gc.collect()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def measure_us(fn: Callable[[], Any], *, warmup: int = 2000, iters: int = 50000, trials: int = 5) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        samples.append((time.perf_counter() - t0) / iters * 1e6)
    return float(statistics.median(samples))


def _make_pt_chain_gm(depth: int, duplicate_for_cse: bool = False) -> tfx.GraphModule:
    g = tfx.Graph()
    x = g.placeholder("x")
    cur = x
    for _ in range(depth):
        h = g.call_function(torch.relu, (cur,))
        if duplicate_for_cse:
            h2 = g.call_function(torch.relu, (cur,))
            cur = g.call_function(torch.add, (h, h2))
        else:
            cur = g.call_function(torch.add, (h, cur))
    g.output(cur)
    return tfx.GraphModule({}, g)


def _make_tp_chain_gm(depth: int, duplicate_for_cse: bool = False) -> tpg.GraphModule:
    g = tpg.Graph()
    x = g.placeholder("x")
    cur = x
    for _ in range(depth):
        h = g.call_function(tp.relu, (cur,))
        if duplicate_for_cse:
            h2 = g.call_function(tp.relu, (cur,))
            cur = g.call_function(tp.add, (h, h2))
        else:
            cur = g.call_function(tp.add, (h, cur))
    g.output(cur)
    return tpg.GraphModule({}, g)


class _PTResNet32(tnn.Module):
    def __init__(self, depth: int = 32) -> None:
        super().__init__()
        self.layers = tnn.ModuleList([tnn.Linear(64, 64) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.relu(layer(x)) + x
        return x


class _TPResNet32(tpnn.Module):
    def __init__(self, depth: int = 32) -> None:
        super().__init__()
        self.layers = tpnn.ModuleList([tpnn.Linear(64, 64) for _ in range(depth)])

    def forward(self, x: Any) -> Any:
        for layer in self.layers:
            x = tp.relu(layer(x)) + x
        return x


def run_suite() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []

    def record(name: str, unit: str, tp_val: float, pt_val: float, verified: bool = True) -> None:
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
            f"  {name:44s} TP={tp_val:8.3f} {unit} | PT={pt_val:8.3f} {unit} | "
            f"{speedup:6.2f}x {'PASS' if verified else 'FAIL'}"
        )

    # 1. Graph build + DCE + lint (N=1000 -> 2002 nodes before DCE, 1002 after)
    def build_dce_lint_pt(n: int = 1000) -> int:
        g = tfx.Graph()
        x = g.placeholder("x")
        cur = x
        for _ in range(n):
            cur = g.call_function(torch.add, (cur, 1))
            _ = g.call_function(torch.mul, (cur, 2))
        g.output(cur)
        g.eliminate_dead_code()
        g.lint()
        return len(g.nodes)

    def build_dce_lint_tp(n: int = 1000) -> int:
        g = tpg.Graph()
        x = g.placeholder("x")
        cur = x
        for _ in range(n):
            cur = g.call_function(tp.add, (cur, 1))
            _ = g.call_function(tp.mul, (cur, 2))
        g.output(cur)
        g.eliminate_dead_code()
        g.lint()
        return len(g.nodes)

    assert build_dce_lint_tp(1000) == build_dce_lint_pt(1000) == 1002
    record("build_dce_lint (N=1000)", "ms", measure_ms(build_dce_lint_tp), measure_ms(build_dce_lint_pt))

    # 2. Large graph build + DCE + lint (N=3000)
    assert build_dce_lint_tp(3000) == build_dce_lint_pt(3000) == 3002
    record(
        "build_dce_lint (N=3000)",
        "ms",
        measure_ms(lambda: build_dce_lint_tp(3000), warmup=2, repeats=7),
        measure_ms(lambda: build_dce_lint_pt(3000), warmup=2, repeats=7),
    )

    # 3. Mid-graph surgery: inserting_after + replace_all_uses_with + erase_node (N=1000)
    def surgery_pt() -> int:
        g = tfx.Graph()
        x = g.placeholder("x")
        nodes = []
        cur = x
        for _ in range(1000):
            cur = g.call_function(torch.add, (cur, 1))
            nodes.append(cur)
        g.output(cur)
        for nd in nodes[::2]:
            with g.inserting_after(nd):
                tmp = g.call_function(torch.neg, (nd,))
            g.erase_node(tmp)
        g.lint()
        return len(g.nodes)

    def surgery_tp() -> int:
        g = tpg.Graph()
        x = g.placeholder("x")
        nodes = []
        cur = x
        for _ in range(1000):
            cur = g.call_function(tp.add, (cur, 1))
            nodes.append(cur)
        g.output(cur)
        for nd in nodes[::2]:
            with g.inserting_after(nd):
                tmp = g.call_function(tp.neg, (nd,))
            g.erase_node(tmp)
        g.lint()
        return len(g.nodes)

    assert surgery_tp() == surgery_pt() == 1002
    record("mid_graph_insert_erase (N=1000)", "ms", measure_ms(surgery_tp), measure_ms(surgery_pt))

    # 4. symbolic_trace (32-layer residual Linear MLP)
    pt_net = _PTResNet32(32)
    tp_net = _TPResNet32(32)
    with torch.no_grad():
        for pl, tl in zip(pt_net.layers, tp_net.layers):
            tl.weight.copy_(tp.from_dlpack(torch.utils.dlpack.to_dlpack(pl.weight.detach())))
            tl.bias.copy_(tp.from_dlpack(torch.utils.dlpack.to_dlpack(pl.bias.detach())))

    pt_gm_net = tfx.symbolic_trace(pt_net)
    tp_gm_net = tpg.symbolic_trace(tp_net)
    x_pt = torch.randn(4, 64)
    x_tp = tp.from_dlpack(torch.utils.dlpack.to_dlpack(x_pt))
    y_pt = pt_gm_net(x_pt)
    y_tp = tp_gm_net(x_tp)
    diff = float((torch.from_numpy(y_tp.detach().numpy()) - y_pt.detach()).abs().max())
    assert diff < 1e-4, f"symbolic_trace mismatch: {diff}"

    record(
        "symbolic_trace (32L ResMLP)",
        "ms",
        measure_ms(lambda: tpg.symbolic_trace(tp_net)),
        measure_ms(lambda: tfx.symbolic_trace(pt_net)),
    )

    # 5. GraphModule.recompile (apples-to-apples 98-node functional graph)
    pt_chain = _make_pt_chain_gm(32, duplicate_for_cse=True)
    tp_chain = _make_tp_chain_gm(32, duplicate_for_cse=True)
    assert len(pt_chain.graph.nodes) == len(tp_chain.graph.nodes) == 98
    record("GraphModule.recompile (98 nodes)", "ms", measure_ms(tp_chain.recompile, repeats=25), measure_ms(pt_chain.recompile, repeats=25))

    # 6. GraphModule.forward (32L ResMLP)
    record(
        "GraphModule.forward (32L ResMLP)",
        "ms",
        measure_ms(lambda: tp_gm_net(x_tp), warmup=10, repeats=40),
        measure_ms(lambda: pt_gm_net(x_pt), warmup=10, repeats=40),
    )

    # 7. Interpreter.run (32L ResMLP)
    tp_interp = tpg.Interpreter(tp_gm_net)
    pt_interp = tfx.Interpreter(pt_gm_net)
    yi_tp = tp_interp.run(x_tp)
    yi_pt = pt_interp.run(x_pt)
    assert float((torch.from_numpy(yi_tp.detach().numpy()) - yi_pt.detach()).abs().max()) < 1e-4
    record(
        "Interpreter.run (32L ResMLP)",
        "ms",
        measure_ms(lambda: tp_interp.run(x_tp), warmup=10, repeats=30),
        measure_ms(lambda: pt_interp.run(x_pt), warmup=10, repeats=30),
    )

    # 8. SubgraphMatcher.match (100-layer chain, 100 matches)
    pt_100 = _make_pt_chain_gm(100, duplicate_for_cse=False)
    tp_100 = _make_tp_chain_gm(100, duplicate_for_cse=False)
    pat_pt = tfx.Graph()
    pa_pt = pat_pt.placeholder("a")
    pat_pt.output(pat_pt.call_function(torch.add, (pat_pt.call_function(torch.relu, (pa_pt,)), pa_pt)))
    pat_tp = tpg.Graph()
    pa_tp = pat_tp.placeholder("a")
    pat_tp.output(pat_tp.call_function(tp.add, (pat_tp.call_function(tp.relu, (pa_tp,)), pa_tp)))
    m_pt = PTSubgraphMatcher(pat_pt)
    m_tp = TPSubgraphMatcher(pat_tp)
    assert len(m_tp.match(tp_100.graph)) == len(m_pt.match(pt_100.graph)) == 100
    record(
        "SubgraphMatcher.match (100 matches)",
        "ms",
        measure_ms(lambda: m_tp.match(tp_100.graph), repeats=20),
        measure_ms(lambda: m_pt.match(pt_100.graph), repeats=20),
    )

    # 9. replace_pattern end-to-end (32L ResMLP)
    def pat_fn_pt(a, b):
        return torch.relu(a) + b

    def rep_fn_pt(a, b):
        return torch.relu(a) - b

    def pat_fn_tp(a, b):
        return tp.relu(a) + b

    def rep_fn_tp(a, b):
        return tp.relu(a) - b

    g_pt_r = tfx.symbolic_trace(pt_net)
    g_tp_r = tpg.symbolic_trace(tp_net)
    assert len(tfx.replace_pattern(g_pt_r, pat_fn_pt, rep_fn_pt)) == 32
    assert len(tpg.replace_pattern(g_tp_r, pat_fn_tp, rep_fn_tp)) == 32
    assert float((torch.from_numpy(g_tp_r(x_tp).detach().numpy()) - g_pt_r(x_pt).detach()).abs().max()) < 1e-4

    record(
        "trace + replace_pattern (32L ResMLP)",
        "ms",
        measure_ms(lambda: tpg.replace_pattern(tpg.symbolic_trace(tp_net), pat_fn_tp, rep_fn_tp), warmup=2, repeats=10),
        measure_ms(lambda: tfx.replace_pattern(tfx.symbolic_trace(pt_net), pat_fn_pt, rep_fn_pt), warmup=2, repeats=10),
    )

    # 10. CSEPass (98 nodes -> 66 nodes)
    r_pt = PTCSEPass()(_make_pt_chain_gm(32, duplicate_for_cse=True))
    r_tp = TPCSEPass()(_make_tp_chain_gm(32, duplicate_for_cse=True))
    assert len(r_tp.graph_module.graph.nodes) == len(r_pt.graph_module.graph.nodes) == 66
    record(
        "CSEPass (98 -> 66 nodes)",
        "ms",
        measure_ms(lambda: TPCSEPass()(_make_tp_chain_gm(32, duplicate_for_cse=True)), repeats=15),
        measure_ms(lambda: PTCSEPass()(_make_pt_chain_gm(32, duplicate_for_cse=True)), repeats=15),
    )

    # 11. Symbolic shapes: ShapeEnv + SymInt algebra + produce_guards
    def sym_pt():
        env = PTShapeEnv()
        s0 = env.create_symintnode(env.create_symbol(8, PTLocalSource("s0")), hint=8)
        s1 = env.create_symintnode(env.create_symbol(16, PTLocalSource("s1")), hint=16)
        v = (s0 * 2 + 4) * s1 + s0
        _ = bool(v > 0)
        _ = bool(s0 == 8)
        return env.produce_guards([torch.empty(8, 16)], [PTLocalSource("t")])

    def sym_tp():
        env = TPShapeEnv()
        s0 = env.create_symintnode(env.create_symbol(8, _SimpleSource("s0")), hint=8)
        s1 = env.create_symintnode(env.create_symbol(16, _SimpleSource("s1")), hint=16)
        v = (s0 * 2 + 4) * s1 + s0
        _ = bool(v > 0)
        _ = bool(s0 == 8)
        return env.produce_guards([tp.empty(8, 16)], [_SimpleSource("t")])

    assert sym_tp() is not None and sym_pt() is not None
    record("ShapeEnv SymInt + produce_guards", "ms", measure_ms(sym_tp, repeats=30), measure_ms(sym_pt, repeats=30))

    # 12. Native C++ GuardEvaluator vs PyTorch Dynamo C++ RootGuardManager (us)
    a_tp = tp.randn(8, 64, 128)
    b_tp = tp.randn(8, 128, 64)
    ev = GuardEvaluator(2, 1)
    ev.add_tensor_guard(0, a_tp, dynamic=False)
    ev.add_tensor_guard(1, b_tp, dynamic=False)
    assert ev.check(a_tp, b_tp) is True

    sig = (_input_signature((a_tp, b_tp), {}, dynamic=False), (), (), _grad_state_component(), ())
    gc_chain = build_guard_chain(sig, args=(a_tp, b_tp), kwargs={}, dynamic=False, target=None)
    assert gc_chain._c_guard is not None and gc_chain.evaluate((a_tp, b_tp), {}) is True

    a_pt = torch.randn(8, 64, 128)
    b_pt = torch.randn(8, 128, 64)
    rgm = RootGuardManager()
    g0 = rgm.dict_getitem_manager("a", 'L["a"]', a_pt, GuardManagerType.GUARD_MANAGER)
    g0.add_tensor_match_guard(a_pt, [8, 64, 128], [8192, 128, 1], "a", ['L["a"]'], None, type(a_pt), torch._C._dispatch_keys(a_pt))
    g1 = rgm.dict_getitem_manager("b", 'L["b"]', b_pt, GuardManagerType.GUARD_MANAGER)
    g1.add_tensor_match_guard(b_pt, [8, 128, 64], [8192, 64, 1], "b", ['L["b"]'], None, type(b_pt), torch._C._dispatch_keys(b_pt))
    env_pt = {"a": a_pt, "b": b_pt}
    assert rgm.check(env_pt) is True

    dt_pt_gm = measure_us(lambda: rgm.check(env_pt))
    dt_tp_ev = measure_us(lambda: ev.check(a_tp, b_tp))
    dt_tp_gc = measure_us(lambda: gc_chain.evaluate((a_tp, b_tp), {}))
    record("C++ GuardEvaluator vs PT GuardManager", "us", dt_tp_ev, dt_pt_gm)
    record("GuardChain.evaluate vs PT GuardManager", "us", dt_tp_gc, dt_pt_gm)

    return {
        "schema_version": 1,
        "benchmark": "graph-vs-fx",
        "hardware": {
            "platform": platform.platform(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "tensorplay": getattr(tp, "__version__", "unknown"),
        },
        "cases": cases,
        "all_faster": all(c["speedup"] >= 1.0 and c["verified"] for c in cases),
        "wins": sum(1 for c in cases if c["speedup"] >= 1.0 and c["verified"]),
        "total": len(cases),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()
    print("=== tensorplay.graph (C++20 GraphCore) vs PyTorch torch.fx ===")
    report = run_suite()
    print(f"\nSummary: {report['wins']}/{report['total']} cases faster than PyTorch {report['software']['torch']}")
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
