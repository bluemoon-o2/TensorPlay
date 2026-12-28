import numpy as np
import pytest
import tensorplay as tp


@pytest.mark.parametrize("dtype,np_dtype,rtol,atol", [
    (tp.float32, np.float32, 1e-5, 1e-6),
    (tp.float64, np.float64, 1e-12, 1e-12),
])
def test_strided_and_broadcast_inplace_arithmetic(dtype, np_dtype, rtol, atol):
    rng = np.random.default_rng(7)
    base_np = rng.standard_normal((4, 12, 12, 96)).astype(np_dtype)
    cat_np = rng.standard_normal((4, 12, 12, 192)).astype(np_dtype)
    bcast_np = rng.standard_normal((1, 12, 12, 1)).astype(np_dtype)
    # Keep divisors well away from zero
    div_cat_np = (np.abs(cat_np) + 0.5).astype(np_dtype)
    div_bcast_np = (np.abs(bcast_np) + 0.5).astype(np_dtype)

    # Strided slice add_ / sub_ (with alpha) / mul_ / div_
    for alpha in (1.0, -1.0, 2.5):
        dst = tp.from_numpy(base_np.copy())
        src = tp.from_numpy(cat_np.copy())[..., :96]
        dst.add_(src, alpha=alpha)
        np.testing.assert_allclose(
            dst.numpy(), base_np + np_dtype(alpha) * cat_np[..., :96],
            rtol=rtol, atol=atol,
        )

        dst = tp.from_numpy(base_np.copy())
        dst.sub_(src, alpha=alpha)
        np.testing.assert_allclose(
            dst.numpy(), base_np - np_dtype(alpha) * cat_np[..., :96],
            rtol=rtol, atol=atol,
        )

    dst = tp.from_numpy(base_np.copy())
    dst.mul_(tp.from_numpy(cat_np.copy())[..., :96])
    np.testing.assert_allclose(dst.numpy(), base_np * cat_np[..., :96], rtol=rtol, atol=atol)

    dst = tp.from_numpy(base_np.copy())
    dst.div_(tp.from_numpy(div_cat_np.copy())[..., :96])
    np.testing.assert_allclose(dst.numpy(), base_np / div_cat_np[..., :96], rtol=rtol, atol=atol)

    # Broadcast add_ / mul_ / div_
    dst = tp.from_numpy(base_np.copy())
    dst.add_(tp.from_numpy(bcast_np.copy()), alpha=1.75)
    np.testing.assert_allclose(
        dst.numpy(), base_np + np_dtype(1.75) * bcast_np, rtol=rtol, atol=atol,
    )

    dst = tp.from_numpy(base_np.copy())
    dst.mul_(tp.from_numpy(bcast_np.copy()))
    np.testing.assert_allclose(dst.numpy(), base_np * bcast_np, rtol=rtol, atol=atol)

    dst = tp.from_numpy(base_np.copy())
    dst.div_(tp.from_numpy(div_bcast_np.copy()))
    np.testing.assert_allclose(dst.numpy(), base_np / div_bcast_np, rtol=rtol, atol=atol)

    # Contiguous same-shape mul_ and div_
    other_np = (np.abs(rng.standard_normal((4, 12, 12, 96))) + 0.5).astype(np_dtype)
    dst = tp.from_numpy(base_np.copy())
    dst.mul_(tp.from_numpy(other_np.copy()))
    np.testing.assert_allclose(dst.numpy(), base_np * other_np, rtol=rtol, atol=atol)

    dst = tp.from_numpy(base_np.copy())
    dst.div_(tp.from_numpy(other_np.copy()))
    np.testing.assert_allclose(dst.numpy(), base_np / other_np, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype,np_dtype,rtol,atol", [
    (tp.float32, np.float32, 1e-5, 1e-6),
    (tp.float64, np.float64, 1e-12, 1e-12),
])
@pytest.mark.parametrize("width", [1, 7, 15, 16, 33, 96])
def test_strided_scalar_and_rsub_ops(dtype, np_dtype, rtol, atol, width):
    rng = np.random.default_rng(100 + width)
    full_np = rng.standard_normal((4, 8, 8, width * 2)).astype(np_dtype)
    sl_np = full_np[..., :width]
    sl_tp = tp.from_numpy(full_np.copy())[..., :width]

    np.testing.assert_allclose((sl_tp + 1.25).numpy(), sl_np + np_dtype(1.25), rtol=rtol, atol=atol)
    np.testing.assert_allclose((sl_tp - 1.25).numpy(), sl_np - np_dtype(1.25), rtol=rtol, atol=atol)
    np.testing.assert_allclose((sl_tp * 2.5).numpy(), sl_np * np_dtype(2.5), rtol=rtol, atol=atol)
    np.testing.assert_allclose((sl_tp / 2.5).numpy(), sl_np / np_dtype(2.5), rtol=rtol, atol=atol)
    np.testing.assert_allclose((1.0 - sl_tp).numpy(), np_dtype(1.0) - sl_np, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        tp.rsub(sl_tp, 3.0, alpha=1.5).numpy(),
        np_dtype(3.0) - np_dtype(1.5) * sl_np,
        rtol=rtol, atol=atol,
    )

    # In-place scalar ops on a non-contiguous slice
    buf = tp.from_numpy(full_np.copy())
    buf_sl = buf[..., :width]
    buf_sl.add_(1.5)
    buf_sl.sub_(0.5)
    buf_sl.mul_(2.0)
    buf_sl.div_(4.0)
    expected = ((sl_np + np_dtype(1.5) - np_dtype(0.5)) * np_dtype(2.0)) / np_dtype(4.0)
    np.testing.assert_allclose(buf_sl.numpy(), expected, rtol=rtol, atol=atol)
    # Untouched half of backing storage must remain unchanged
    np.testing.assert_array_equal(buf[..., width:].numpy(), full_np[..., width:])


@pytest.mark.parametrize("dtype,np_dtype,rtol,atol", [
    (tp.float32, np.float32, 1e-5, 1e-6),
    (tp.float64, np.float64, 1e-12, 1e-12),
])
def test_strided_and_broadcast_binary_ops(dtype, np_dtype, rtol, atol):
    rng = np.random.default_rng(21)
    a_np = rng.standard_normal((4, 12, 12, 96)).astype(np_dtype)
    b_np = (np.abs(rng.standard_normal((1, 12, 12, 1))) + 0.5).astype(np_dtype)
    c_np = (np.abs(rng.standard_normal((4, 12, 12, 1))) + 0.5).astype(np_dtype)
    sl_src_np = (np.abs(rng.standard_normal((4, 12, 12, 192))) + 0.5).astype(np_dtype)

    a = tp.from_numpy(a_np)
    b = tp.from_numpy(b_np)
    c = tp.from_numpy(c_np)
    sl = tp.from_numpy(sl_src_np)[..., 96:]

    np.testing.assert_allclose((a * b).numpy(), a_np * b_np, rtol=rtol, atol=atol)
    np.testing.assert_allclose((b * a).numpy(), b_np * a_np, rtol=rtol, atol=atol)
    np.testing.assert_allclose((a / b).numpy(), a_np / b_np, rtol=rtol, atol=atol)
    np.testing.assert_allclose((b / (a.abs() + 0.5)).numpy(), b_np / (np.abs(a_np) + np_dtype(0.5)), rtol=rtol, atol=atol)
    np.testing.assert_allclose((a * c).numpy(), a_np * c_np, rtol=rtol, atol=atol)
    np.testing.assert_allclose((c * a).numpy(), c_np * a_np, rtol=rtol, atol=atol)
    np.testing.assert_allclose((a * sl).numpy(), a_np * sl_src_np[..., 96:], rtol=rtol, atol=atol)
    np.testing.assert_allclose((a + b).numpy(), a_np + b_np, rtol=rtol, atol=atol)
    np.testing.assert_allclose((a - sl).numpy(), a_np - sl_src_np[..., 96:], rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype,np_dtype", [
    (tp.float32, np.float32),
    (tp.float64, np.float64),
])
def test_copy_broadcast_and_strided_slices(dtype, np_dtype):
    rng = np.random.default_rng(33)

    # Inner-dim expand -> contiguous copy
    src_np = rng.standard_normal((4, 24, 24, 1)).astype(np_dtype)
    expanded = tp.from_numpy(src_np).expand(4, 24, 24, 16)
    dst = tp.empty((4, 24, 24, 16), dtype=dtype)
    dst.copy_(expanded)
    np.testing.assert_array_equal(dst.numpy(), np.broadcast_to(src_np, (4, 24, 24, 16)))

    # Outer + inner expand -> contiguous copy
    src2_np = rng.standard_normal((1, 24, 1, 1)).astype(np_dtype)
    expanded2 = tp.from_numpy(src2_np).expand(4, 24, 24, 16)
    dst2 = tp.empty((4, 24, 24, 16), dtype=dtype)
    dst2.copy_(expanded2)
    np.testing.assert_array_equal(dst2.numpy(), np.broadcast_to(src2_np, (4, 24, 24, 16)))

    # 4D slice -> contiguous copy
    big_np = rng.standard_normal((4, 24, 24, 96)).astype(np_dtype)
    dst3 = tp.empty((4, 24, 24, 16), dtype=dtype)
    dst3.copy_(tp.from_numpy(big_np)[..., 32:48])
    np.testing.assert_array_equal(dst3.numpy(), big_np[..., 32:48])

    # Cross-dtype broadcast copy
    dst_cast_dtype = tp.float64 if dtype == tp.float32 else tp.float32
    dst_cast_np = np.float64 if dtype == tp.float32 else np.float32
    dst4 = tp.empty((4, 24, 24, 16), dtype=dst_cast_dtype)
    dst4.copy_(expanded)
    np.testing.assert_array_equal(
        dst4.numpy(),
        np.broadcast_to(src_np, (4, 24, 24, 16)).astype(dst_cast_np),
    )


@pytest.mark.parametrize("dtype,np_dtype,rtol,atol", [
    (tp.float32, np.float32, 1e-5, 1e-6),
    (tp.float64, np.float64, 1e-12, 1e-12),
])
def test_sigmoid_and_tanh_backward_first_and_second_order(dtype, np_dtype, rtol, atol):
    rng = np.random.default_rng(44)
    x_np = rng.standard_normal((4, 12, 12, 37)).astype(np_dtype)
    g_np = rng.standard_normal((4, 12, 12, 37)).astype(np_dtype)

    # Sigmoid 1st and 2nd order gradients
    x = tp.from_numpy(x_np).requires_grad_(True)
    y = tp.sigmoid(x)
    g1 = tp.autograd.grad((y * tp.from_numpy(g_np)).sum(), x, create_graph=True)[0]
    sig = 1.0 / (1.0 + np.exp(-x_np.astype(np.float64)))
    exp_g1 = (g_np.astype(np.float64) * sig * (1.0 - sig)).astype(np_dtype)
    np.testing.assert_allclose(g1.detach().numpy(), exp_g1, rtol=rtol, atol=atol)

    g2 = tp.autograd.grad(g1.sum(), x)[0]
    exp_g2 = (g_np.astype(np.float64) * sig * (1.0 - sig) * (1.0 - 2.0 * sig)).astype(np_dtype)
    np.testing.assert_allclose(g2.detach().numpy(), exp_g2, rtol=rtol, atol=atol)

    # Tanh 1st order gradient
    xt = tp.from_numpy(x_np).requires_grad_(True)
    yt = tp.tanh(xt)
    gt = tp.autograd.grad((yt * tp.from_numpy(g_np)).sum(), xt)[0]
    th = np.tanh(x_np.astype(np.float64))
    exp_gt = (g_np.astype(np.float64) * (1.0 - th * th)).astype(np_dtype)
    np.testing.assert_allclose(gt.detach().numpy(), exp_gt, rtol=rtol, atol=atol)
