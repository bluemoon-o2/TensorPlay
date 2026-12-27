"""Regression tests for CUDA lazy-init deadlock and outer-graph preservation in func transforms."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

import tensorplay as tp


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_manual_seed_all_no_deadlock_after_cpp_init():
    """Calling manual_seed_all after CPU backward or C++ CUDA init must not deadlock."""
    # Case 1: Pure-CPU backward leaves CUDA uninitialized; lazy manual_seed_all
    # completes cleanly and takes effect once CUDA initializes.
    code_cpu = (
        "import tensorplay as tp; "
        "tp.nn.Conv2d(3, 8, 3)(tp.randn(2, 3, 16, 16)).sum().backward(); "
        "assert not tp.cuda._is_cpp_initialized(); "
        "tp.cuda.manual_seed_all(42); "
        "assert not tp.cuda.is_initialized(); "
        "assert tp.cuda.initial_seed() == 42; "
        "assert tp.cuda.is_initialized()"
    )
    proc_cpu = subprocess.run(
        [sys.executable, "-c", code_cpu],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc_cpu.returncode == 0, f"stderr: {proc_cpu.stderr}"

    # Case 2: C++ CUDA runtime initializes before Python _lazy_init; calling
    # manual_seed_all must drain without deadlocking on _initialization_lock.
    code_cpp = (
        "import tensorplay as tp; "
        "_ = tp.empty(1, device='cuda'); "
        "assert tp.cuda._is_cpp_initialized(); "
        "assert not tp.cuda._initialized; "
        "tp.cuda.manual_seed_all(42); "
        "assert tp.cuda.is_initialized(); "
        "assert tp.cuda._initialized; "
        "assert tp.cuda.initial_seed() == 42"
    )
    proc_cpp = subprocess.run(
        [sys.executable, "-c", code_cpp],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc_cpp.returncode == 0, f"stderr: {proc_cpp.stderr}"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_queued_seed_drains_when_cpp_initialized():
    """Queued lazy seeds must still drain cleanly if C++ CUDA initializes first."""
    code = (
        "import tensorplay as tp; "
        "tp.cuda.manual_seed(7); "
        "assert not tp.cuda.is_initialized(); "
        "_ = tp.randn(4, device='cuda'); "
        "assert not tp.cuda.is_initialized(); "
        "tp.cuda.manual_seed_all(123); "
        "assert tp.cuda.is_initialized(); "
        "assert tp.cuda.initial_seed() == 123"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if tp.cuda.is_available() else []))
def test_func_grad_nested_preserves_outer_param_graph(device):
    """Nested tp.func.grad wrt non-argnums parameter must preserve outer autograd graph."""
    p = tp.tensor([2.0, 3.0], device=device, requires_grad=True)
    z = tp.tensor([0.5, -0.5], device=device)
    f = lambda q, w: tp.tanh(q * w).sum()

    outer_grad = tp.func.grad(lambda w: (tp.func.grad(f, argnums=0)(z, w) ** 2).sum())(p)
    assert outer_grad.requires_grad

    p_ref = p.detach().clone().requires_grad_(True)
    z_ref = z.detach().clone().requires_grad_(True)
    inner = tp.autograd.grad(f(z_ref, p_ref), z_ref, create_graph=True)[0]
    expected = tp.autograd.grad((inner ** 2).sum(), p_ref)[0]
    assert float((outer_grad - expected).abs().max().item()) < 1e-6


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if tp.cuda.is_available() else []))
def test_func_grad_and_jacrev_closed_over_params_backward(device):
    """Closed-over differentiable parameters must receive exact gradients through vmap(grad/jacrev)."""
    pts = tp.tensor([[0.25, -0.5], [-0.4, 0.3], [0.7, 0.1]], device=device)
    w = tp.tensor([[1.2, -0.8], [0.5, 0.9]], device=device, requires_grad=True)
    b = tp.tensor([0.1, -0.2], device=device, requires_grad=True)

    def scalar_fn(z):
        return tp.tanh(z @ w.transpose(-2, -1) + b).sum()

    g1 = tp.func.vmap(tp.func.grad(scalar_fn))(pts)
    hess = tp.func.vmap(tp.func.jacrev(tp.func.grad(scalar_fn)))(pts)
    assert g1.requires_grad
    assert hess.requires_grad
    loss = (g1[:, 0] ** 2 + hess[:, 0, 0] ** 2).mean()
    loss.backward()

    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    x_ref = pts[:, 0:1].detach().requires_grad_(True)
    y_ref = pts[:, 1:2].detach()
    coords = tp.cat([x_ref, y_ref], dim=1)
    u_ref = tp.tanh(coords @ w_ref.transpose(-2, -1) + b_ref).sum(dim=-1)
    ux_ref = tp.autograd.grad(u_ref.sum(), x_ref, create_graph=True)[0]
    uxx_ref = tp.autograd.grad(ux_ref.sum(), x_ref, create_graph=True)[0]
    ((ux_ref.squeeze(-1) ** 2 + uxx_ref.squeeze(-1) ** 2).mean()).backward()

    assert w.grad is not None and b.grad is not None
    assert float((w.grad - w_ref.grad).abs().max().item()) < 1e-5
    assert float((b.grad - b_ref.grad).abs().max().item()) < 1e-5


def test_func_grad_detaches_when_no_outer_graph_or_under_no_grad():
    """Plain inputs with no outer differentiable dependencies and no_grad calls return detached tensors."""
    x = tp.tensor([1.0, 2.0])
    p = tp.tensor([2.0, 3.0], requires_grad=True)
    p_plain = tp.tensor([2.0, 3.0])

    assert not tp.func.grad(lambda t: (t ** 3).sum())(x).requires_grad
    assert not tp.func.jacrev(lambda t: tp.tanh(t * p_plain))(x).requires_grad
    out_plain, vjp_plain = tp.func.vjp(lambda t: t ** 3, x)
    (vg_plain,) = vjp_plain(tp.ones_like(x))
    assert not out_plain.requires_grad and not vg_plain.requires_grad

    with tp.no_grad():
        assert not tp.func.grad(lambda t: tp.tanh(t * p).sum())(x).requires_grad
        assert not tp.func.jacrev(lambda t: tp.tanh(t * p))(x).requires_grad
        out_ng, vjp_ng = tp.func.vjp(lambda t: tp.tanh(t * p), x)
        (vg_ng,) = vjp_ng(tp.ones_like(x))
        assert not out_ng.requires_grad and not vg_ng.requires_grad
        nested = tp.func.grad(
            lambda w: (tp.func.grad(lambda q, ww: tp.tanh(q * ww).sum(), argnums=0)(x, w) ** 2).sum()
        )(p_plain)
        assert not nested.requires_grad
        assert float(nested.abs().max().item()) > 1e-3
