"""Regression tests for Stax compiler & AOT autograd Wave 1 fixes."""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F


CUDA_AVAILABLE = tp.cuda.is_available()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_upsample_nearest_compile_exact_and_conv():
    """Nearest upsampling view must not collapse to flat contiguous indexing."""
    x = tp.arange(16, dtype=tp.float32, device="cuda").reshape(1, 1, 4, 4)
    compiled = tp.compile(lambda z: F.interpolate(z, scale_factor=2.0, mode="nearest"))
    ref = F.interpolate(x, scale_factor=2.0, mode="nearest")
    out = compiled(x)
    assert float((ref - out).abs().max().item()) == 0.0

    # Upsample directly feeding conv2d (realizes GenericView via Triton kernel).
    conv = tp.nn.Conv2d(4, 4, 3, padding=1).cuda()
    x2 = tp.randn(2, 4, 8, 8, device="cuda", requires_grad=True)

    def up_conv(z):
        return conv(F.interpolate(z, scale_factor=2.0, mode="nearest"))

    c_up_conv = tp.compile(up_conv)
    y_ref = up_conv(x2)
    y_c = c_up_conv(x2)
    assert float((y_ref - y_c).abs().max().item()) < 1e-4
    y_c.sum().backward()
    assert x2.grad is not None and not tp.isnan(x2.grad).any().item()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_compile_no_spurious_version_bump_and_bn_restore():
    """Compile capture must not bump _version on untouched inputs/params, while restoring mutated buffers."""
    model = tp.nn.Sequential(tp.nn.Linear(4, 8), tp.nn.Tanh(), tp.nn.Linear(8, 2)).cuda()
    x = tp.randn(6, 4, device="cuda", requires_grad=True)
    v_x = x._version
    v_w = model[0].weight._version

    # Keep a live autograd graph referencing x and model weights before compiling.
    eager_loss = model(x).sum()
    compiled = tp.compile(model)
    out = compiled(x)
    assert x._version == v_x
    assert model[0].weight._version == v_w
    eager_loss.backward()
    assert x.grad is not None

    # Mutated buffers (BatchNorm running stats) must still be restored after capture.
    bn = tp.nn.BatchNorm2d(4).cuda()
    bn_ref = tp.nn.BatchNorm2d(4).cuda()
    bn_ref.load_state_dict(bn.state_dict())
    xb = tp.randn(2, 4, 4, 4, device="cuda")
    c_bn = tp.compile(bn)
    _ = c_bn(xb)
    _ = bn_ref(xb)
    assert float((bn.running_mean - bn_ref.running_mean).abs().max().item()) < 1e-6
    assert float((bn.running_var - bn_ref.running_var).abs().max().item()) < 1e-6
    assert int(bn.num_batches_tracked.item()) == int(bn_ref.num_batches_tracked.item())


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_compile_higher_order_autograd_create_graph():
    """Higher-order create_graph=True must not bake broadcast tangent strides or bump param versions."""
    mlp = tp.nn.Sequential(
        tp.nn.Linear(2, 16),
        tp.nn.Tanh(),
        tp.nn.Linear(16, 1),
    ).cuda()
    compiled = tp.compile(mlp)

    x_f = tp.randn(16, 2, device="cuda", requires_grad=True)
    x_ic = tp.randn(10, 2, device="cuda")
    u_f = compiled(x_f)
    du = tp.autograd.grad(u_f.sum(), x_f, create_graph=True)[0]
    d2u = tp.autograd.grad(du.sum(), x_f, create_graph=True)[0]
    pred_ic = compiled(x_ic)
    loss = (d2u ** 2).mean() + (pred_ic ** 2).mean()
    loss.backward()
    assert mlp[0].weight.grad is not None
    assert not tp.isnan(mlp[0].weight.grad).any().item()


def test_preserve_input_values_skips_sparse():
    """_preserve_input_values must skip sparse tensors without crashing on copy_."""
    from tensorplay.compiler._core.api import _preserve_input_values

    coo = tp.sparse_coo_tensor(tp.tensor([[0, 1], [1, 0]]), tp.ones(2), (2, 2)).coalesce()
    csr = coo.to_sparse_csr()
    with _preserve_input_values(coo, csr):
        pass


def test_default_compile_threads_capped_and_env_override():
    """Default stax compile_threads must be capped safely while honoring TP_COMPILE_THREADS."""
    base_env = {k: v for k, v in os.environ.items() if k != "TP_COMPILE_THREADS"}
    out = subprocess.check_output(
        [sys.executable, "-c", "from tensorplay.compiler.backends.stax import config; print(config.compile_threads)"],
        env=base_env,
    ).decode().strip()
    val = int(out)
    assert 1 <= val <= 8

    override_env = {**base_env, "TP_COMPILE_THREADS": "3"}
    out_ov = subprocess.check_output(
        [sys.executable, "-c", "from tensorplay.compiler.backends.stax import config; print(config.compile_threads)"],
        env=override_env,
    ).decode().strip()
    assert int(out_ov) == 3


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_pad_mm_unaligned_bmm_and_mm():
    """pad_mm pass must materialize real/fake tensors and trace constant_pad_nd cleanly."""
    from tensorplay.compiler.backends.stax import config as stax_config

    prev = stax_config.force_shape_pad
    stax_config.force_shape_pad = True
    try:
        a = tp.randn(8, 1, 10, device="cuda", requires_grad=True)
        b = tp.randn(8, 10, 256, device="cuda", requires_grad=True)
        c_bmm = tp.compile(lambda m1, m2: tp.bmm(m1, m2))
        out = c_bmm(a, b)
        ref = tp.bmm(a, b)
        assert float((out - ref).abs().max().item()) < 1e-4
        out.sum().backward()
        assert a.grad is not None and b.grad is not None

        m1 = tp.randn(10, 10, device="cuda", requires_grad=True)
        m2 = tp.randn(10, 10, device="cuda", requires_grad=True)
        c_mm = tp.compile(lambda x1, x2: tp.mm(x1, x2))
        out_mm = c_mm(m1, m2)
        assert float((out_mm - tp.mm(m1, m2)).abs().max().item()) < 1e-4
        out_mm.sum().backward()
        assert m1.grad is not None and m2.grad is not None
    finally:
        stax_config.force_shape_pad = prev


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_4d_batched_matmul_lowers_without_fallback():
    """4D batched matmul must keep batch dimensions in forward order without lowering fallback."""
    q = tp.randn(2, 6, 17, 64, device="cuda", requires_grad=True)
    k = tp.randn(2, 6, 17, 64, device="cuda", requires_grad=True)
    v = tp.randn(2, 6, 17, 64, device="cuda", requires_grad=True)

    def fn(q_, k_, v_):
        return tp.matmul(tp.matmul(q_, k_.transpose(-2, -1)), v_)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = tp.compile(fn)
        y = compiled(q, k, v)
        ref = fn(q, k, v)
        assert float((y - ref).abs().max().item()) < 1e-4
        y.sum().backward()

    fallbacks = [str(w.message) for w in caught if "Stax lowering failed" in str(w.message)]
    assert not fallbacks, f"Unexpected Stax fallback warnings: {fallbacks}"
