"""CPU regression tests for BLAS/matmul, FFT backward, complex reductions,
broadcast arithmetic, CSR SpMM backward, and CPU SDPA kernels.
"""

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


def test_batched_tiny_and_broadcast_matmul():
    rng = np.random.default_rng(0)
    # Tiny 2x3 @ 3x3 with batch broadcast (B, N, 2, 3) @ (1, N, 3, 3)
    a_np = rng.standard_normal((2, 32, 2, 3)).astype(np.float32)
    b_np = rng.standard_normal((1, 32, 3, 3)).astype(np.float32)
    a = tp.from_numpy(a_np.copy())
    b = tp.from_numpy(b_np.copy())
    out = tp.matmul(a, b).numpy()
    np.testing.assert_allclose(out, np.matmul(a_np, b_np), rtol=1e-5, atol=1e-5)

    # Same-batch tiny 2x3 @ 3x2 transposed
    c_np = rng.standard_normal((2, 32, 2, 3)).astype(np.float32)
    c = tp.from_numpy(c_np.copy())
    out2 = tp.matmul(a, c.transpose(-1, -2)).numpy()
    np.testing.assert_allclose(
        out2, np.matmul(a_np, np.swapaxes(c_np, -1, -2)), rtol=1e-5, atol=1e-5
    )

    # Larger batched matmul with broadcast (4, 1, 16, 24) @ (1, 3, 24, 12)
    x_np = rng.standard_normal((4, 1, 16, 24)).astype(np.float32)
    y_np = rng.standard_normal((1, 3, 24, 12)).astype(np.float32)
    out3 = tp.matmul(tp.from_numpy(x_np.copy()), tp.from_numpy(y_np.copy())).numpy()
    np.testing.assert_allclose(out3, np.matmul(x_np, y_np), rtol=1e-4, atol=1e-4)

    # ND @ 2D fold path: (4, 17, 64) @ (64, 32)
    nd_np = rng.standard_normal((4, 17, 64)).astype(np.float32)
    w_np = rng.standard_normal((64, 32)).astype(np.float32)
    out4 = tp.matmul(tp.from_numpy(nd_np.copy()), tp.from_numpy(w_np.copy())).numpy()
    np.testing.assert_allclose(out4, np.matmul(nd_np, w_np), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
def test_rfft_irfft_backward_accuracy(norm, dtype):
    rng = np.random.default_rng(7)
    np_dt = np.float32 if dtype == tp.float32 else np.float64
    u_np = rng.standard_normal((2, 16, 32)).astype(np_dt)
    k_np = rng.standard_normal((16, 32)).astype(np_dt)
    u = tp.from_numpy(u_np.copy()).requires_grad_(True)
    k = tp.from_numpy(k_np.copy()).requires_grad_(True)

    n_fft = 64
    uf = tp.fft.rfft(u, n=n_fft, dim=-1, norm=norm)
    kf = tp.fft.rfft(k, n=n_fft, dim=-1, norm=norm)
    y = tp.fft.irfft(uf * kf.unsqueeze(0), n=n_fft, dim=-1, norm=norm)[..., :32]
    loss = (y * y).sum()
    loss.backward()

    assert u.grad is not None and tp.isfinite(u.grad).all().item()
    assert k.grad is not None and tp.isfinite(k.grad).all().item()

    # Finite-difference spot check evaluated in float64 to avoid FP32 cancellation
    eps = 1e-6
    u_plus = u_np.astype(np.float64)
    u_minus = u_np.astype(np.float64)
    u_plus[0, 0, 3] += eps
    u_minus[0, 0, 3] -= eps
    k64 = k_np.astype(np.float64)

    def _eval(arr):
        tu = tp.from_numpy(arr.copy())
        tk = tp.from_numpy(k64.copy())
        z = tp.fft.irfft(
            tp.fft.rfft(tu, n=n_fft, dim=-1, norm=norm)
            * tp.fft.rfft(tk, n=n_fft, dim=-1, norm=norm).unsqueeze(0),
            n=n_fft,
            dim=-1,
            norm=norm,
        )[..., :32]
        return float((z * z).sum().item())

    fd = (_eval(u_plus) - _eval(u_minus)) / (2.0 * eps)
    tol = 1e-4 if dtype == tp.float32 else 1e-6
    np.testing.assert_allclose(float(u.grad[0, 0, 3].item()), fd, rtol=tol, atol=tol)


@pytest.mark.parametrize("dims", [(0,), (1,), (2,), (-1,), (0, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_complex_sum_dim_matches_numpy(dims, keepdim):
    rng = np.random.default_rng(13)
    re = rng.standard_normal((3, 12, 19)).astype(np.float32)
    im = rng.standard_normal((3, 12, 19)).astype(np.float32)
    z_np = re + 1j * im
    z = tp.complex(tp.from_numpy(re.copy()), tp.from_numpy(im.copy()))

    out = z.sum(dim=dims, keepdim=keepdim)
    ref = z_np.sum(axis=dims, keepdims=keepdim)
    np.testing.assert_allclose(out.real.numpy(), ref.real, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out.imag.numpy(), ref.imag, rtol=1e-5, atol=1e-5)


def test_broadcast_arithmetic_real_and_complex():
    rng = np.random.default_rng(19)
    a_np = rng.standard_normal((256, 4, 8)).astype(np.float32)
    b_np = rng.standard_normal((256, 4, 1)).astype(np.float32)
    a = tp.from_numpy(a_np.copy())
    b = tp.from_numpy(b_np.copy())
    np.testing.assert_allclose((a * b).numpy(), a_np * b_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((b * a).numpy(), b_np * a_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a + b).numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a - b).numpy(), a_np - b_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose((a / (b * b + 0.5)).numpy(), a_np / (b_np * b_np + 0.5), rtol=1e-5, atol=1e-5)

    # Complex inner & outer broadcast mul
    ca_np = rng.standard_normal((16, 8, 32)).astype(np.float32) + 1j * rng.standard_normal((16, 8, 32)).astype(np.float32)
    cb_in = rng.standard_normal((16, 8, 1)).astype(np.float32) + 1j * rng.standard_normal((16, 8, 1)).astype(np.float32)
    cb_out = rng.standard_normal((1, 8, 32)).astype(np.float32) + 1j * rng.standard_normal((1, 8, 32)).astype(np.float32)
    ca = tp.complex(tp.from_numpy(ca_np.real.copy()), tp.from_numpy(ca_np.imag.copy()))
    ci = tp.complex(tp.from_numpy(cb_in.real.copy()), tp.from_numpy(cb_in.imag.copy()))
    co = tp.complex(tp.from_numpy(cb_out.real.copy()), tp.from_numpy(cb_out.imag.copy()))

    r_in = ca * ci
    np.testing.assert_allclose(r_in.real.numpy(), (ca_np * cb_in).real, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r_in.imag.numpy(), (ca_np * cb_in).imag, rtol=1e-5, atol=1e-5)
    r_out = ca * co
    np.testing.assert_allclose(r_out.real.numpy(), (ca_np * cb_out).real, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r_out.imag.numpy(), (ca_np * cb_out).imag, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("idx_dtype", [tp.int32, tp.int64])
def test_csr_spmm_backward_matches_dense(idx_dtype):
    rng = np.random.default_rng(23)
    m, n, k = 32, 24, 16
    dense_a = (rng.random((m, n)) < 0.25).astype(np.float32) * rng.standard_normal((m, n)).astype(np.float32)
    crow = [0]
    cols = []
    vals = []
    for r in range(m):
        for c in range(n):
            if dense_a[r, c] != 0.0:
                cols.append(c)
                vals.append(dense_a[r, c])
        crow.append(len(cols))

    np_idx = np.int32 if idx_dtype == tp.int32 else np.int64
    adj = tp.sparse_csr_tensor(
        tp.from_numpy(np.array(crow, dtype=np_idx)),
        tp.from_numpy(np.array(cols, dtype=np_idx)),
        tp.from_numpy(np.array(vals, dtype=np.float32)),
        size=(m, n),
    )
    x_np = rng.standard_normal((n, k)).astype(np.float32)
    g_np = rng.standard_normal((m, k)).astype(np.float32)
    x_sp = tp.from_numpy(x_np.copy()).requires_grad_(True)
    x_dn = tp.from_numpy(x_np.copy()).requires_grad_(True)
    g = tp.from_numpy(g_np.copy())

    y_sp = tp.sparse.mm(adj, x_sp)
    y_dn = tp.from_numpy(dense_a.copy()) @ x_dn
    np.testing.assert_allclose(y_sp.detach().numpy(), y_dn.detach().numpy(), rtol=1e-5, atol=1e-5)

    (y_sp * g).sum().backward()
    (y_dn * g).sum().backward()
    np.testing.assert_allclose(x_sp.grad.numpy(), x_dn.grad.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("hq,hkv", [(4, 4), (6, 2)])
def test_cpu_sdpa_forward_backward_matches_math(is_causal, hq, hkv):
    rng = np.random.default_rng(31)
    B, S, D = 2, 19, 32
    q_np = rng.standard_normal((B, hq, S, D)).astype(np.float32)
    k_np = rng.standard_normal((B, hkv, S, D)).astype(np.float32)
    v_np = rng.standard_normal((B, hkv, S, D)).astype(np.float32)
    g_np = rng.standard_normal((B, hq, S, D)).astype(np.float32)

    q1 = tp.from_numpy(q_np.copy()).requires_grad_(True)
    k1 = tp.from_numpy(k_np.copy()).requires_grad_(True)
    v1 = tp.from_numpy(v_np.copy()).requires_grad_(True)
    out1 = F.scaled_dot_product_attention(
        q1, k1, v1, is_causal=is_causal, enable_gqa=(hq != hkv)
    )
    out1.backward(tp.from_numpy(g_np.copy()))

    q2 = tp.from_numpy(q_np.copy()).requires_grad_(True)
    k2 = tp.from_numpy(k_np.copy()).requires_grad_(True)
    v2 = tp.from_numpy(v_np.copy()).requires_grad_(True)
    out2 = F.scaled_dot_product_attention(
        q2, k2, v2, is_causal=is_causal, enable_gqa=(hq != hkv), backend="math"
    )
    out2.backward(tp.from_numpy(g_np.copy()))

    np.testing.assert_allclose(out1.detach().numpy(), out2.detach().numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(q1.grad.numpy(), q2.grad.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(k1.grad.numpy(), k2.grad.numpy(), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(v1.grad.numpy(), v2.grad.numpy(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
def test_middle_dim_broadcast_binary_ops_cpu(dtype):
    rng = np.random.default_rng(41)
    np_dt = np.float32 if dtype == tp.float32 else np.float64
    a_np = rng.standard_normal((2, 4, 16, 8)).astype(np_dt)
    b_np = rng.standard_normal((2, 1, 16, 8)).astype(np_dt)
    a = tp.from_numpy(a_np.copy())
    b = tp.from_numpy(b_np.copy())
    tol = 1e-6 if dtype == tp.float32 else 1e-12
    np.testing.assert_allclose((a * b).numpy(), a_np * b_np, rtol=tol, atol=tol)
    np.testing.assert_allclose((b * a).numpy(), b_np * a_np, rtol=tol, atol=tol)
    np.testing.assert_allclose((a + b).numpy(), a_np + b_np, rtol=tol, atol=tol)
    np.testing.assert_allclose((b + a).numpy(), b_np + a_np, rtol=tol, atol=tol)
    np.testing.assert_allclose((a - b).numpy(), a_np - b_np, rtol=tol, atol=tol)
    np.testing.assert_allclose((a / (b.abs() + 0.5)).numpy(), a_np / (np.abs(b_np) + 0.5), rtol=tol, atol=tol)


@pytest.mark.parametrize("np_dt", [np.complex64, np.complex128])
def test_middle_dim_broadcast_complex_mul_cpu(np_dt):
    rng = np.random.default_rng(42)
    real_dt = np.float32 if np_dt == np.complex64 else np.float64
    a_np = (rng.standard_normal((2, 4, 16, 8)).astype(real_dt)
            + 1j * rng.standard_normal((2, 4, 16, 8)).astype(real_dt)).astype(np_dt)
    b_np = (rng.standard_normal((2, 1, 16, 8)).astype(real_dt)
            + 1j * rng.standard_normal((2, 1, 16, 8)).astype(real_dt)).astype(np_dt)
    a = tp.from_numpy(a_np.copy())
    b = tp.from_numpy(b_np.copy())
    tol = 1e-5 if np_dt == np.complex64 else 1e-12
    np.testing.assert_allclose((a * b).numpy(), a_np * b_np, rtol=tol, atol=tol)
    np.testing.assert_allclose((b * a).numpy(), b_np * a_np, rtol=tol, atol=tol)
