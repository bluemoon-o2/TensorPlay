"""End-to-end ONNX control flow tests (If, Loop, Scan) verified with onnxruntime."""

from __future__ import annotations

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

import tensorplay as tp
from tensorplay._higher_order_ops.scan import scan
from tensorplay.graph.control_flow import while_loop as cf_while_loop


def _run_ort(model: onnx.ModelProto, *inputs: tp.Tensor) -> list[np.ndarray]:
    sess = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feed = {
        inp.name: t.detach().cpu().numpy()
        for inp, t in zip(model.graph.input, inputs)
    }
    return sess.run(None, feed)


def _op_types(model: onnx.ModelProto) -> set[str]:
    types: set[str] = set()

    def walk(graph: onnx.GraphProto) -> None:
        for node in graph.node:
            types.add(node.op_type)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH and attr.HasField("g"):
                    walk(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        walk(sub)

    walk(model.graph)
    return types


# ---------------------------------------------------------------------------
# ONNX If (tp.cond)
# ---------------------------------------------------------------------------


def test_onnx_if_both_branches_and_closed_over_weights():
    class BranchNet(tp.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = tp.nn.Linear(4, 4)
            self.w2 = tp.nn.Linear(4, 4)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            return tp.cond(
                x.sum() > 0,
                lambda a: tp.relu(self.w1(a)),
                lambda a: self.w2(a) * -0.5,
                (x,),
            )

    net = BranchNet().eval()
    x_pos = tp.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5]])
    x_neg = -x_pos

    model = tp.onnx.export((net, x_pos), verify=True)
    assert "If" in _op_types(model)
    onnx.checker.check_model(model)

    with tp.no_grad():
        for sample in (x_pos, x_neg):
            (got,) = _run_ort(model, sample)
            np.testing.assert_allclose(got, net(sample).numpy(), rtol=1e-4, atol=1e-5)


def test_onnx_if_multi_output_and_dynamic_batch():
    def fn(x: tp.Tensor, scale: tp.Tensor):
        return tp.cond(
            x.sum() > 0,
            lambda a: (a * scale, a + 1.0),
            lambda a: (a - scale, a * 2.0),
            (x,),
        )

    x0 = tp.randn(3, 5)
    s0 = tp.tensor(2.5)
    model = tp.onnx.export(
        (fn, x0, s0),
        input_names=["x", "scale"],
        dynamic_axes={"x": {0: "batch"}},
        verify=True,
    )
    assert "If" in _op_types(model)
    onnx.checker.check_model(model)

    for sample in (tp.ones(7, 5), -tp.ones(2, 5)):
        got = _run_ort(model, sample, s0)
        exp = fn(sample, s0)
        assert len(got) == 2
        for g, e in zip(got, exp):
            np.testing.assert_allclose(g, e.numpy(), rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# ONNX Loop (tp.while_loop and graph.control_flow.while_loop)
# ---------------------------------------------------------------------------


def test_onnx_loop_variable_trip_counts_including_zero():
    def fn(x: tp.Tensor, limit: tp.Tensor):
        i0 = tp.tensor(0, dtype=tp.int64)

        def cond_fn(i, val):
            return i < limit

        def body_fn(i, val):
            return (i + 1, val * 1.5 + 0.25)

        final_i, final_x = tp.while_loop(cond_fn, body_fn, (i0, x))
        return final_i, final_x

    x0 = tp.tensor([1.0, -2.0, 3.0])
    model = tp.onnx.export((fn, x0, tp.tensor(3, dtype=tp.int64)), verify=True)
    assert "Loop" in _op_types(model)
    onnx.checker.check_model(model)

    # Test 0, 1, and 6 iterations with the exact same exported ONNX model!
    for trips in (0, 1, 6):
        lim = tp.tensor(trips, dtype=tp.int64)
        got_i, got_x = _run_ort(model, x0, lim)
        exp_i, exp_x = fn(x0, lim)
        np.testing.assert_array_equal(got_i, exp_i.numpy())
        np.testing.assert_allclose(got_x, exp_x.numpy(), rtol=1e-4, atol=1e-5)


def test_onnx_loop_control_flow_module_api():
    def fn(x: tp.Tensor):
        i0 = tp.tensor(0, dtype=tp.int64)

        def cond_fn(carry):
            i, _ = carry
            return i < 4

        def body_fn(carry):
            i, v = carry
            return (i + 1, v + 2.0)

        _, out = cf_while_loop(cond_fn, body_fn, (i0, x))
        return out

    x0 = tp.tensor([0.5, -1.5, 2.0])
    model = tp.onnx.export((fn, x0), verify=True)
    assert "Loop" in _op_types(model)
    onnx.checker.check_model(model)
    (got,) = _run_ort(model, tp.tensor([10.0, 20.0, 30.0]))
    np.testing.assert_allclose(got, np.array([18.0, 28.0, 38.0], dtype=np.float32))


# ---------------------------------------------------------------------------
# ONNX Scan (tensorplay._higher_order_ops.scan)
# ---------------------------------------------------------------------------


def test_onnx_scan_dynamic_seq_length_and_reverse():
    def fn_fwd(init: tp.Tensor, xs: tp.Tensor):
        def combine(carry, x):
            nxt = carry * 0.5 + x
            return nxt, nxt + 1.0

        return scan(combine, init, xs)

    init0 = tp.zeros(3)
    xs0 = tp.arange(12.0).reshape(4, 3)
    model = tp.onnx.export(
        (fn_fwd, init0, xs0),
        input_names=["init", "xs"],
        dynamic_axes={"xs": {0: "seq_len"}},
        verify=True,
    )
    assert "Scan" in _op_types(model)
    onnx.checker.check_model(model)

    # Execute with a different sequence length (7 instead of 4)!
    xs_long = tp.arange(21.0).reshape(7, 3)
    got_carry, got_ys = _run_ort(model, init0, xs_long)
    exp_carry, exp_ys = fn_fwd(init0, xs_long)
    np.testing.assert_allclose(got_carry, exp_carry.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(got_ys, exp_ys.numpy(), rtol=1e-4, atol=1e-5)

    # Reverse scan
    def fn_rev(init: tp.Tensor, xs: tp.Tensor):
        return scan(lambda c, x: (c + x, c + x), init, xs, reverse=True)

    rev_model = tp.onnx.export((fn_rev, init0, xs0), verify=True)
    assert "Scan" in _op_types(rev_model)
    onnx.checker.check_model(rev_model)


# ---------------------------------------------------------------------------
# Nested Control Flow (If inside Loop, and If inside If)
# ---------------------------------------------------------------------------


def test_onnx_nested_cond_inside_while_loop():
    def fn(x: tp.Tensor, limit: tp.Tensor):
        i0 = tp.tensor(0, dtype=tp.int64)

        def cond_fn(i, val):
            return i < limit

        def body_fn(i, val):
            updated = tp.cond(
                val.sum() > 0,
                lambda v: v * 0.5 - 1.0,
                lambda v: v + 3.0,
                (val,),
            )
            return (i + 1, updated)

        _, out = tp.while_loop(cond_fn, body_fn, (i0, x))
        return out

    x0 = tp.tensor([2.0, 2.0])
    model = tp.onnx.export((fn, x0, tp.tensor(5, dtype=tp.int64)), verify=True)
    ops = _op_types(model)
    assert {"Loop", "If"} <= ops
    onnx.checker.check_model(model)

    for trips in (0, 3, 7):
        lim = tp.tensor(trips, dtype=tp.int64)
        (got,) = _run_ort(model, x0, lim)
        np.testing.assert_allclose(got, fn(x0, lim).numpy(), rtol=1e-4, atol=1e-5)


def test_onnx_is_supported_reports_control_flow_ops():
    assert tp.onnx.is_supported(tp.cond) is True
    assert tp.onnx.is_supported(tp.while_loop) is True
    assert tp.onnx.is_supported(scan) is True
