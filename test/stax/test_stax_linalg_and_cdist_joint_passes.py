"""Unit tests for joint-graph slogdet LU reuse and Euclidean cdist backward passes."""

from __future__ import annotations

import pytest

import tensorplay as tp
from tensorplay.compiler.backends.stax.graph_passes import joint_graph as jg


def _devices() -> list[str]:
    return ["cpu", "cuda"] if tp.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("shape", [(16, 16), (3, 12, 12)])
def test_compiled_slogdet_reuses_lu_in_backward(device: str, shape: tuple[int, ...], monkeypatch) -> None:
    """Compiled slogdet backward should reuse LU factors and match eager gradients."""
    tp.manual_seed(7)
    n = shape[-1]
    base = tp.randn(*shape, device=device, dtype=tp.float32)
    eye = tp.eye(n, device=device, dtype=tp.float32)
    mat_data = base @ base.mT + 4.0 * eye

    observed_ops: list[str] = []
    orig_passes = jg.joint_graph_passes

    def _spy(gm, input_device=None):
        out_gm = orig_passes(gm, input_device)
        observed_ops.extend(
            str(node.target) for node in out_gm.graph.nodes if node.op == "call_function"
        )
        return out_gm

    monkeypatch.setattr(jg, "joint_graph_passes", _spy)

    def fn(a):
        sign, logabsdet = tp.linalg.slogdet(a)
        return logabsdet.sum(), sign

    a_eager = mat_data.clone().requires_grad_(True)
    loss_e, sign_e = fn(a_eager)
    loss_e.backward()

    a_comp = mat_data.clone().requires_grad_(True)
    compiled = tp.compile(fn)
    loss_c, sign_c = compiled(a_comp)
    loss_c.backward()

    assert any("linalg_lu_solve" in op for op in observed_ops)
    assert not any("linalg_solve.default" in op for op in observed_ops)
    assert tp.allclose(loss_c, loss_e, atol=1e-5, rtol=1e-5)
    assert tp.allclose(sign_c, sign_e, atol=1e-5, rtol=1e-5)
    assert tp.allclose(a_comp.grad, a_eager.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("shape", [(24, 4), (2, 16, 6)])
def test_compiled_euclidean_cdist_backward_decomposed(device: str, shape: tuple[int, ...], monkeypatch) -> None:
    """Euclidean cdist (p=2) backward should decompose cleanly including zero diagonals."""
    tp.manual_seed(11)
    x_data = tp.randn(*shape, device=device, dtype=tp.float32)

    observed_ops: list[str] = []
    orig_passes = jg.joint_graph_passes

    def _spy(gm, input_device=None):
        out_gm = orig_passes(gm, input_device)
        observed_ops.extend(
            str(node.target) for node in out_gm.graph.nodes if node.op == "call_function"
        )
        return out_gm

    monkeypatch.setattr(jg, "joint_graph_passes", _spy)

    def fn(z):
        dist = tp.cdist(z, z, p=2.0)
        return tp.exp(-0.5 * dist * dist).sum()

    x_eager = x_data.clone().requires_grad_(True)
    loss_e = fn(x_eager)
    loss_e.backward()

    x_comp = x_data.clone().requires_grad_(True)
    compiled = tp.compile(fn)
    loss_c = compiled(x_comp)
    loss_c.backward()

    assert not any("_cdist_backward" in op for op in observed_ops)
    assert tp.allclose(loss_c, loss_e, atol=1e-5, rtol=1e-5)
    assert tp.allclose(x_comp.grad, x_eager.grad, atol=1e-4, rtol=1e-4)
    assert not bool(tp.isnan(x_comp.grad).any().item())


def test_compiled_non_euclidean_cdist_keeps_native_backward() -> None:
    """Non-Euclidean cdist (p != 2) must keep native backward semantics."""
    tp.manual_seed(13)
    x_data = tp.randn(12, 4, dtype=tp.float32)

    def fn(z):
        return tp.cdist(z, z, p=1.0).sum()

    x_e = x_data.clone().requires_grad_(True)
    fn(x_e).backward()

    x_c = x_data.clone().requires_grad_(True)
    tp.compile(fn)(x_c).backward()

    assert tp.allclose(x_c.grad, x_e.grad, atol=1e-4, rtol=1e-4)
