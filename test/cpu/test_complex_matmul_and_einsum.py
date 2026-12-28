"""Unit tests for CPU complex64/complex128 mm, bmm, matmul, and einsum."""

import numpy as np
import pytest

import tensorplay as tp


@pytest.mark.parametrize("np_dt,tp_dt,tol", [
    (np.complex64, tp.complex64, 1e-4),
    (np.complex128, tp.complex128, 1e-11),
])
@pytest.mark.parametrize("trans_a,trans_b", [(False, False), (True, False), (False, True), (True, True)])
def test_cpu_complex_mm_and_bmm_layouts(np_dt, tp_dt, tol, trans_a, trans_b):
    rng = np.random.default_rng(101)
    real_dt = np.float32 if np_dt is np.complex64 else np.float64

    a_np = (rng.standard_normal((13, 19)).astype(real_dt) +
            1j * rng.standard_normal((13, 19)).astype(real_dt)).astype(np_dt)
    b_np = (rng.standard_normal((19, 11)).astype(real_dt) +
            1j * rng.standard_normal((19, 11)).astype(real_dt)).astype(np_dt)

    a = tp.from_numpy(a_np.T.copy()).transpose(0, 1) if trans_a else tp.from_numpy(a_np.copy())
    b = tp.from_numpy(b_np.T.copy()).transpose(0, 1) if trans_b else tp.from_numpy(b_np.copy())
    out = tp.mm(a, b)
    ref = a_np @ b_np
    assert out.dtype == tp_dt
    assert np.max(np.abs(out.numpy() - ref)) < tol

    ba_np = (rng.standard_normal((16, 4, 32)).astype(real_dt) +
             1j * rng.standard_normal((16, 4, 32)).astype(real_dt)).astype(np_dt)
    bb_np = (rng.standard_normal((16, 32, 24)).astype(real_dt) +
             1j * rng.standard_normal((16, 32, 24)).astype(real_dt)).astype(np_dt)
    ba = tp.from_numpy(np.transpose(ba_np, (0, 2, 1)).copy()).transpose(1, 2) if trans_a else tp.from_numpy(ba_np.copy())
    bb = tp.from_numpy(np.transpose(bb_np, (0, 2, 1)).copy()).transpose(1, 2) if trans_b else tp.from_numpy(bb_np.copy())
    bout = tp.bmm(ba, bb)
    bref = np.matmul(ba_np, bb_np)
    assert bout.dtype == tp_dt
    assert np.max(np.abs(bout.numpy() - bref)) < tol


@pytest.mark.parametrize("np_dt,tol", [(np.complex64, 1e-4), (np.complex128, 1e-11)])
def test_cpu_complex_einsum_spectral_contraction_fwd_bwd(np_dt, tol):
    rng = np.random.default_rng(202)
    real_dt = np.float32 if np_dt is np.complex64 else np.float64
    x_np = (rng.standard_normal((4, 32, 8, 8)).astype(real_dt) +
            1j * rng.standard_normal((4, 32, 8, 8)).astype(real_dt)).astype(np_dt)
    w_np = (rng.standard_normal((32, 32, 8, 8)).astype(real_dt) +
            1j * rng.standard_normal((32, 32, 8, 8)).astype(real_dt)).astype(np_dt)

    x = tp.from_numpy(x_np.copy()).requires_grad_(True)
    w = tp.from_numpy(w_np.copy()).requires_grad_(True)
    y = tp.einsum("bixy,ioxy->boxy", x, w)
    y_ref = np.einsum("bixy,ioxy->boxy", x_np, w_np)
    assert np.max(np.abs(y.detach().numpy() - y_ref)) < tol

    # Differentiate real scalar loss 0.5 * sum(|y|^2) -> dL/dy = y,
    # dL/dx = einsum("boxy,ioxy->bixy", y, conj(w)), dL/dw = einsum("bixy,boxy->ioxy", conj(x), y).
    loss = 0.5 * (y.real * y.real + y.imag * y.imag).sum()
    loss.backward()
    gx_ref = np.einsum("boxy,ioxy->bixy", y_ref, np.conj(w_np))
    gw_ref = np.einsum("bixy,boxy->ioxy", np.conj(x_np), y_ref)
    assert np.max(np.abs(x.grad.numpy() - gx_ref)) < tol * 20
    assert np.max(np.abs(w.grad.numpy() - gw_ref)) < tol * 20


@pytest.mark.parametrize("np_dt,tol", [(np.complex64, 1e-4), (np.complex128, 1e-11)])
def test_cpu_complex_adjoint_and_conjugated_matmul(np_dt, tol):
    rng = np.random.default_rng(303)
    real_dt = np.float32 if np_dt is np.complex64 else np.float64
    a_np = (rng.standard_normal((16, 6, 12)).astype(real_dt) +
            1j * rng.standard_normal((16, 6, 12)).astype(real_dt)).astype(np_dt)
    b_np = (rng.standard_normal((16, 10, 12)).astype(real_dt) +
            1j * rng.standard_normal((16, 10, 12)).astype(real_dt)).astype(np_dt)

    a = tp.from_numpy(a_np.copy())
    b = tp.from_numpy(b_np.copy())

    # Contiguous @ adjoint (hits CblasConjTrans zero-copy path)
    out_adj = tp.matmul(a, b.adjoint())
    ref_adj = np.matmul(a_np, np.conj(np.swapaxes(b_np, -2, -1)))
    assert np.max(np.abs(out_adj.numpy() - ref_adj)) < tol

    # Non-transposed conj() view @ contiguous (hits single-pass conj pack path)
    out_conj = tp.matmul(a.conj(), b.transpose(-2, -1))
    ref_conj = np.matmul(np.conj(a_np), np.swapaxes(b_np, -2, -1))
    assert np.max(np.abs(out_conj.numpy() - ref_conj)) < tol

    # 2D mm with adjoint and conj views
    a2 = a[0]
    b2 = b[0]
    out2 = tp.mm(a2, b2.adjoint())
    ref2 = a_np[0] @ np.conj(b_np[0].T)
    assert np.max(np.abs(out2.numpy() - ref2)) < tol
    out2_c = tp.mm(a2.conj(), b2.transpose(0, 1))
    ref2_c = np.conj(a_np[0]) @ b_np[0].T
    assert np.max(np.abs(out2_c.numpy() - ref2_c)) < tol


@pytest.mark.parametrize("H,W", [(32, 32), (16, 15), (7, 9)])
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize("np_dt,tol", [(np.float32, 1e-4), (np.float64, 1e-11)])
def test_cpu_rfft2_irfft2_backward_exact_adjoints(H, W, norm, np_dt, tol):
    rng = np.random.default_rng(404)
    cplx_dt = np.complex64 if np_dt is np.float32 else np.complex128
    x_np = rng.standard_normal((2, 4, H, W)).astype(np_dt)
    g_spec_np = (rng.standard_normal((2, 4, H, W // 2 + 1)).astype(np_dt) +
                 1j * rng.standard_normal((2, 4, H, W // 2 + 1)).astype(np_dt)).astype(cplx_dt)

    # Verify rfft2 backward satisfies <rfft2(x), g_spec>_R == <x, grad_x>_R
    x = tp.from_numpy(x_np.copy()).requires_grad_(True)
    y = tp.fft.rfft2(x, norm=norm)
    g_spec = tp.from_numpy(g_spec_np.copy())
    loss = (y.real * g_spec.real + y.imag * g_spec.imag).sum()
    loss.backward()
    grad_x = x.grad.numpy()
    lhs = float(np.sum(y.detach().numpy().real * g_spec_np.real +
                       y.detach().numpy().imag * g_spec_np.imag))
    rhs = float(np.sum(x_np * grad_x))
    assert abs(lhs - rhs) <= tol * max(1.0, abs(lhs))

    # Verify irfft2 backward satisfies <irfft2(z), g_real>_R == <z, grad_z>_R
    g_real_np = rng.standard_normal((2, 4, H, W)).astype(np_dt)
    z = tp.from_numpy(g_spec_np.copy()).requires_grad_(True)
    w = tp.fft.irfft2(z, s=(H, W), norm=norm)
    g_real = tp.from_numpy(g_real_np.copy())
    (w * g_real).sum().backward()
    grad_z = z.grad.numpy()
    lhs_i = float(np.sum(w.detach().numpy() * g_real_np))
    rhs_i = float(np.sum(g_spec_np.real * grad_z.real + g_spec_np.imag * grad_z.imag))
    assert abs(lhs_i - rhs_i) <= tol * max(1.0, abs(lhs_i))


@pytest.mark.parametrize("np_dt,tol", [(np.complex64, 1e-5), (np.complex128, 1e-12)])
def test_cpu_complex_vectorized_arithmetic(np_dt, tol):
    rng = np.random.default_rng(505)
    real_dt = np.float32 if np_dt is np.complex64 else np.float64
    a_np = (rng.standard_normal((32, 32, 8, 8)).astype(real_dt) +
            1j * rng.standard_normal((32, 32, 8, 8)).astype(real_dt)).astype(np_dt)
    b_np = (rng.standard_normal((32, 32, 8, 8)).astype(real_dt) +
            1j * rng.standard_normal((32, 32, 8, 8)).astype(real_dt)).astype(np_dt)

    a = tp.from_numpy(a_np.copy())
    b = tp.from_numpy(b_np.copy())
    assert np.max(np.abs((a * 0.75).numpy() - (a_np * 0.75))) < tol
    assert np.max(np.abs((a / 2.5).numpy() - (a_np / 2.5))) < tol
    assert np.max(np.abs(tp.add(a, b, alpha=0.25).numpy() - (a_np + 0.25 * b_np))) < tol

    a.mul_(0.9)
    a.add_(b, alpha=0.1)
    a.div_(1.25)
    ref = (a_np * 0.9 + 0.1 * b_np) / 1.25
    assert np.max(np.abs(a.numpy() - ref)) < tol
