"""Regression tests for Conv, Trilinear3D, Bool ArgMax/ArgMin, and CUDA Graph kernels.

Covers:
1. CPU float64 & float32 Conv2d/Conv3d/ConvTranspose2d/ConvTranspose3d with
   non-contiguous / expanded grad_output, input, weight, and bias.
2. CUDA upsample_trilinear3d backward across all (batch, channel) slices.
3. CUDA argmax/argmin for Bool tensors and cumprod backward with zeros.
4. CUDA Graph capture/replay & non-default-stream safety for affine quant,
   FP8 affine quant, antialiased bilinear/bicubic upsampling, repeat, and flip.
"""

from __future__ import annotations

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F

HAS_CUDA = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")


def _central_fd_grad(fn, tensor: tp.Tensor, eps: float = 1e-6) -> tp.Tensor:
    """Compute central finite-difference gradient for a float64 tensor."""
    base = tensor.detach().clone()
    flat = base.reshape(-1)
    grad = tp.zeros_like(flat)
    for i in range(flat.numel()):
        orig = float(flat[i].item())
        flat[i] = orig + eps
        pos = float(fn(base).item())
        flat[i] = orig - eps
        neg = float(fn(base).item())
        flat[i] = orig
        grad[i] = (pos - neg) / (2.0 * eps)
    return grad.reshape(tensor.shape)


# ---------------------------------------------------------------------------
# 1. CPU float64 & float32 Conv2d/Conv3d/ConvTranspose non-contiguous safety
# ---------------------------------------------------------------------------


class TestCpuConvNonContiguous:
    @pytest.mark.parametrize("groups", [1, 2])
    def test_conv2d_float64_expanded_grad_and_noncontig_operands(self, groups):
        tp.manual_seed(11 + groups)
        # Non-contiguous input, weight, and strided bias
        x_base = tp.randn(2, 4, 6, 5, dtype=tp.float64).transpose(2, 3)
        w_base = tp.randn(4, 4 // groups, 3, 2, dtype=tp.float64).transpose(2, 3)
        b_full = tp.randn(8, dtype=tp.float64)
        b_base = b_full[::2]
        assert not x_base.is_contiguous()
        assert not w_base.is_contiguous()
        assert not b_base.is_contiguous()

        x = x_base.detach().requires_grad_(True)
        w = w_base.detach().requires_grad_(True)
        b = b_base.detach().requires_grad_(True)
        out = F.conv2d(x, w, b, stride=1, padding=1, groups=groups)
        # .sum().backward() produces an expanded stride-0 grad_output.
        out.sum().backward()

        # Compare against explicit contiguous ones_like backward on contiguous copies
        xc = x_base.contiguous().detach().requires_grad_(True)
        wc = w_base.contiguous().detach().requires_grad_(True)
        bc = b_base.contiguous().detach().requires_grad_(True)
        out_c = F.conv2d(xc, wc, bc, stride=1, padding=1, groups=groups)
        out_c.backward(tp.ones_like(out_c))

        assert tp.allclose(out, out_c, atol=1e-12, rtol=1e-12)
        assert tp.allclose(x.grad, xc.grad, atol=1e-12, rtol=1e-12)
        assert tp.allclose(w.grad, wc.grad, atol=1e-12, rtol=1e-12)
        assert tp.allclose(b.grad, bc.grad, atol=1e-12, rtol=1e-12)

        # Verify against finite differences on the contiguous version
        fd_x = _central_fd_grad(
            lambda t: F.conv2d(t, wc.detach(), bc.detach(), stride=1, padding=1, groups=groups).sum(),
            xc.detach(),
        )
        fd_w = _central_fd_grad(
            lambda t: F.conv2d(xc.detach(), t, bc.detach(), stride=1, padding=1, groups=groups).sum(),
            wc.detach(),
        )
        assert tp.allclose(x.grad, fd_x, atol=1e-6, rtol=1e-5)
        assert tp.allclose(w.grad, fd_w, atol=1e-6, rtol=1e-5)

    @pytest.mark.parametrize("groups", [1, 2])
    def test_conv3d_float64_expanded_grad_and_noncontig_operands(self, groups):
        tp.manual_seed(23 + groups)
        x_base = tp.randn(2, 4, 4, 3, 5, dtype=tp.float64).transpose(3, 4)
        w_base = tp.randn(4, 4 // groups, 2, 2, 3, dtype=tp.float64).transpose(3, 4)
        b_base = tp.randn(8, dtype=tp.float64)[::2]
        assert not x_base.is_contiguous()
        assert not w_base.is_contiguous()
        assert not b_base.is_contiguous()

        x = x_base.detach().requires_grad_(True)
        w = w_base.detach().requires_grad_(True)
        b = b_base.detach().requires_grad_(True)
        out = F.conv3d(x, w, b, stride=1, padding=1, groups=groups)
        out.sum().backward()

        xc = x_base.contiguous().detach().requires_grad_(True)
        wc = w_base.contiguous().detach().requires_grad_(True)
        bc = b_base.contiguous().detach().requires_grad_(True)
        out_c = F.conv3d(xc, wc, bc, stride=1, padding=1, groups=groups)
        out_c.backward(tp.ones_like(out_c))

        assert tp.allclose(out, out_c, atol=1e-12, rtol=1e-12)
        assert tp.allclose(x.grad, xc.grad, atol=1e-12, rtol=1e-12)
        assert tp.allclose(w.grad, wc.grad, atol=1e-12, rtol=1e-12)
        assert tp.allclose(b.grad, bc.grad, atol=1e-12, rtol=1e-12)

        fd_w = _central_fd_grad(
            lambda t: F.conv3d(xc.detach(), t, bc.detach(), stride=1, padding=1, groups=groups).sum(),
            wc.detach(),
        )
        assert tp.allclose(w.grad, fd_w, atol=1e-6, rtol=1e-5)

    def test_conv_transpose2d_float64_expanded_grad_and_noncontig_bias(self):
        tp.manual_seed(31)
        x_base = tp.randn(2, 3, 4, 3, dtype=tp.float64).transpose(2, 3)
        w_base = tp.randn(3, 2, 3, 2, dtype=tp.float64).transpose(2, 3)
        b_base = tp.randn(4, dtype=tp.float64)[::2]

        x = x_base.detach().requires_grad_(True)
        w = w_base.detach().requires_grad_(True)
        b = b_base.detach().requires_grad_(True)
        out = F.conv_transpose2d(x, w, b, stride=1, padding=0)
        out.sum().backward()

        assert not tp.isnan(x.grad).any().item()
        assert not tp.isnan(w.grad).any().item()
        assert not tp.isnan(b.grad).any().item()

        xc = x_base.contiguous().detach().requires_grad_(True)
        wc = w_base.contiguous().detach().requires_grad_(True)
        bc = b_base.contiguous().detach().requires_grad_(True)
        out_c = F.conv_transpose2d(xc, wc, bc, stride=1, padding=0)
        out_c.backward(tp.ones_like(out_c))

        assert tp.allclose(out, out_c, atol=1e-12, rtol=1e-12)
        assert tp.allclose(x.grad, xc.grad, atol=1e-12, rtol=1e-12)
        assert tp.allclose(w.grad, wc.grad, atol=1e-12, rtol=1e-12)
        assert tp.allclose(b.grad, bc.grad, atol=1e-12, rtol=1e-12)

        fd_x = _central_fd_grad(
            lambda t: F.conv_transpose2d(t, wc.detach(), bc.detach(), stride=1, padding=0).sum(),
            xc.detach(),
        )
        fd_w = _central_fd_grad(
            lambda t: F.conv_transpose2d(xc.detach(), t, bc.detach(), stride=1, padding=0).sum(),
            wc.detach(),
        )
        assert tp.allclose(x.grad, fd_x, atol=1e-6, rtol=1e-5)
        assert tp.allclose(w.grad, fd_w, atol=1e-6, rtol=1e-5)

    def test_conv_transpose3d_float64_expanded_grad_and_noncontig_bias(self):
        tp.manual_seed(37)
        x_base = tp.randn(2, 2, 3, 2, 3, dtype=tp.float64).transpose(3, 4)
        w_base = tp.randn(2, 2, 2, 2, 2, dtype=tp.float64).transpose(3, 4)
        b_base = tp.randn(4, dtype=tp.float64)[::2]

        x = x_base.detach().requires_grad_(True)
        w = w_base.detach().requires_grad_(True)
        b = b_base.detach().requires_grad_(True)
        out = F.conv_transpose3d(x, w, b, stride=1, padding=0)
        out.sum().backward()

        assert not tp.isnan(x.grad).any().item()
        assert not tp.isnan(w.grad).any().item()

        xc = x_base.contiguous().detach().requires_grad_(True)
        wc = w_base.contiguous().detach().requires_grad_(True)
        bc = b_base.contiguous().detach().requires_grad_(True)
        out_c = F.conv_transpose3d(xc, wc, bc, stride=1, padding=0)
        out_c.backward(tp.ones_like(out_c))

        assert tp.allclose(out, out_c, atol=1e-12, rtol=1e-12)
        assert tp.allclose(x.grad, xc.grad, atol=1e-12, rtol=1e-12)
        assert tp.allclose(w.grad, wc.grad, atol=1e-12, rtol=1e-12)
        assert tp.allclose(b.grad, bc.grad, atol=1e-12, rtol=1e-12)

    def test_conv_float32_noncontig_bias_and_transpose3d_noncontig_operands(self):
        tp.manual_seed(41)
        x2 = tp.randn(2, 3, 5, 4, dtype=tp.float32).transpose(2, 3)
        w2 = tp.randn(4, 3, 3, 3, dtype=tp.float32).transpose(2, 3)
        b2 = tp.randn(8, dtype=tp.float32)[::2]
        assert tp.allclose(
            F.conv2d(x2, w2, b2, padding=1),
            F.conv2d(x2.contiguous(), w2.contiguous(), b2.contiguous(), padding=1),
            atol=1e-5,
            rtol=1e-5,
        )

        x3 = tp.randn(2, 2, 3, 4, 3, dtype=tp.float32).transpose(3, 4)
        w3 = tp.randn(2, 3, 2, 2, 2, dtype=tp.float32).transpose(3, 4)
        b3 = tp.randn(6, dtype=tp.float32)[::2]
        assert tp.allclose(
            F.conv_transpose3d(x3, w3, b3, stride=1, padding=0),
            F.conv_transpose3d(
                x3.contiguous(), w3.contiguous(), b3.contiguous(), stride=1, padding=0
            ),
            atol=1e-5,
            rtol=1e-5,
        )


# ---------------------------------------------------------------------------
# 2. CUDA upsample_trilinear3d backward across all (batch, channel) slices
# ---------------------------------------------------------------------------


def _trilinear3d_ref_f64(
    x_cpu: tp.Tensor, go_cpu: tp.Tensor, out_size: tuple[int, int, int], align_corners: bool
) -> tuple[tp.Tensor, tp.Tensor]:
    """Exact double-precision reference for 3D trilinear forward and backward."""
    n_batch, channels, d1, h1, w1 = x_cpu.shape
    d2, h2, w2 = out_size

    def _scale(in_sz: int, out_sz: int) -> float:
        if align_corners:
            return float(in_sz - 1) / float(out_sz - 1) if out_sz > 1 else 0.0
        return float(in_sz) / float(out_sz)

    def _src(scale: float, dst: int) -> float:
        if align_corners:
            return scale * dst
        val = scale * (dst + 0.5) - 0.5
        return 0.0 if val < 0.0 else val

    rd, rh, rw = _scale(d1, d2), _scale(h1, h2), _scale(w1, w2)
    x_np = x_cpu.detach().numpy()
    go_np = go_cpu.detach().numpy()
    import numpy as np

    y_ref = np.zeros((n_batch, channels, d2, h2, w2), dtype=np.float64)
    gx_ref = np.zeros_like(x_np, dtype=np.float64)
    for t2 in range(d2):
        t1r = _src(rd, t2)
        t1 = int(t1r)
        t1p = 1 if t1 < d1 - 1 else 0
        t1l = t1r - t1
        t0l = 1.0 - t1l
        for y2 in range(h2):
            h1r = _src(rh, y2)
            h1i = int(h1r)
            h1p = 1 if h1i < h1 - 1 else 0
            h1l = h1r - h1i
            h0l = 1.0 - h1l
            for x2 in range(w2):
                w1r = _src(rw, x2)
                w1i = int(w1r)
                w1p = 1 if w1i < w1 - 1 else 0
                w1l = w1r - w1i
                w0l = 1.0 - w1l
                for dk, dt in ((0, t0l), (1, t1l)):
                    tt = t1 + dk * t1p
                    for hk, dh in ((0, h0l), (1, h1l)):
                        hh = h1i + hk * h1p
                        for wk, dw in ((0, w0l), (1, w1l)):
                            ww = w1i + wk * w1p
                            wt = dt * dh * dw
                            y_ref[:, :, t2, y2, x2] += wt * x_np[:, :, tt, hh, ww]
                            gx_ref[:, :, tt, hh, ww] += wt * go_np[:, :, t2, y2, x2]
    return tp.tensor(y_ref, dtype=tp.float64), tp.tensor(gx_ref, dtype=tp.float64)


class TestCudaUpsampleTrilinear3dBackward:
    @requires_cuda
    @pytest.mark.parametrize("align_corners", [False, True])
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
    @pytest.mark.parametrize("out_size", [(4, 5, 6), (2, 3, 3)])
    def test_trilinear3d_backward_matches_cpu_all_batch_channel_slices(
        self, align_corners, dtype, out_size
    ):
        tp.manual_seed(53)
        x_cpu = tp.randn(2, 3, 3, 4, 5, dtype=dtype, requires_grad=True)
        go_cpu = tp.randn(2, 3, *out_size, dtype=dtype)
        y_cpu = F.interpolate(
            x_cpu, size=out_size, mode="trilinear", align_corners=align_corners
        )
        y_cpu.backward(go_cpu)

        x_cuda = x_cpu.detach().to("cuda").requires_grad_(True)
        go_cuda = go_cpu.to("cuda")
        y_cuda = F.interpolate(
            x_cuda, size=out_size, mode="trilinear", align_corners=align_corners
        )
        y_cuda.backward(go_cuda)

        tol = 1e-10 if dtype == tp.float64 else 1e-5
        assert tp.allclose(y_cuda.cpu(), y_cpu, atol=tol, rtol=tol)
        assert tp.allclose(x_cuda.grad.cpu(), x_cpu.grad, atol=tol, rtol=tol)
        if dtype == tp.float64:
            y_ref, gx_ref = _trilinear3d_ref_f64(x_cpu, go_cpu, out_size, align_corners)
            assert tp.allclose(y_cuda.cpu(), y_ref, atol=1e-12, rtol=1e-12)
            assert tp.allclose(x_cuda.grad.cpu(), gx_ref, atol=1e-12, rtol=1e-12)
        # Ensure every (n, c) slice receives non-zero gradient
        for n in range(2):
            for c in range(3):
                assert float(x_cuda.grad[n, c].abs().sum().item()) > 0.0

    @requires_cuda
    def test_trilinear3d_backward_matches_finite_difference(self):
        tp.manual_seed(59)
        x_cuda = tp.randn(2, 2, 2, 3, 3, dtype=tp.float64, device="cuda", requires_grad=True)
        y = F.interpolate(x_cuda, size=(4, 5, 6), mode="trilinear", align_corners=False)
        y.sum().backward()

        fd = _central_fd_grad(
            lambda t: F.interpolate(t, size=(4, 5, 6), mode="trilinear", align_corners=False).sum(),
            x_cuda.detach(),
        )
        assert tp.allclose(x_cuda.grad, fd, atol=1e-6, rtol=1e-5)

    @requires_cuda
    def test_trilinear3d_backward_noncontig_grad_output(self):
        tp.manual_seed(61)
        x_cpu = tp.randn(2, 3, 2, 3, 3, dtype=tp.float32, requires_grad=True)
        go_cpu = tp.randn(2, 3, 3, 5, 4, dtype=tp.float32).transpose(3, 4)
        assert not go_cpu.is_contiguous()
        F.interpolate(x_cpu, size=(3, 4, 5), mode="trilinear", align_corners=False).backward(go_cpu)

        x_cuda = x_cpu.detach().to("cuda").requires_grad_(True)
        go_cuda = go_cpu.to("cuda")
        F.interpolate(x_cuda, size=(3, 4, 5), mode="trilinear", align_corners=False).backward(go_cuda)
        assert tp.allclose(x_cuda.grad.cpu(), x_cpu.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. CUDA Bool argmax/argmin & cumprod backward with zeros
# ---------------------------------------------------------------------------


class TestCudaBoolArgmaxArgminAndCumprod:
    @requires_cuda
    @pytest.mark.parametrize("dim", [None, 0, 1, -1])
    @pytest.mark.parametrize("keepdim", [False, True])
    def test_bool_argmax_argmin_matches_cpu(self, dim, keepdim):
        cases = [
            tp.tensor([[False, False, False], [False, True, True], [True, False, True]], dtype=tp.bool),
            tp.tensor([[False, False], [False, False]], dtype=tp.bool),
            tp.tensor([[True, True], [True, True]], dtype=tp.bool),
        ]
        for x_cpu in cases:
            x_cuda = x_cpu.to("cuda")
            if dim is None:
                assert tp.equal(tp.argmax(x_cuda).cpu(), tp.argmax(x_cpu))
                assert tp.equal(tp.argmin(x_cuda).cpu(), tp.argmin(x_cpu))
            else:
                assert tp.equal(
                    tp.argmax(x_cuda, dim=dim, keepdim=keepdim).cpu(),
                    tp.argmax(x_cpu, dim=dim, keepdim=keepdim),
                )
                assert tp.equal(
                    tp.argmin(x_cuda, dim=dim, keepdim=keepdim).cpu(),
                    tp.argmin(x_cpu, dim=dim, keepdim=keepdim),
                )

    @requires_cuda
    def test_bool_argmax_argmin_noncontig_large_and_edge_cases(self):
        # Non-contiguous transposed bool tensor
        x_cpu = tp.tensor(
            [[False, True, False, True], [True, True, False, False], [False, False, True, True]],
            dtype=tp.bool,
        ).t()
        assert not x_cpu.is_contiguous()
        x_cuda = x_cpu.to("cuda")
        for dim in (None, 0, 1):
            assert tp.equal(tp.argmax(x_cuda, dim=dim).cpu(), tp.argmax(x_cpu, dim=dim))
            assert tp.equal(tp.argmin(x_cuda, dim=dim).cpu(), tp.argmin(x_cpu, dim=dim))

        # Large multi-CTA bool tensor (>10k elements)
        large_cpu = tp.zeros((16384,), dtype=tp.bool)
        large_cpu[12345] = True
        large_cpu[15000] = True
        large_cuda = large_cpu.to("cuda")
        assert int(tp.argmax(large_cuda).item()) == 12345
        assert int(tp.argmin(large_cuda).item()) == 0

        all_true_except_one = tp.ones((16384,), dtype=tp.bool)
        all_true_except_one[9876] = False
        all_true_except_one[14000] = False
        assert int(tp.argmin(all_true_except_one.to("cuda")).item()) == 9876

        # 0-D scalar bool
        for val in (False, True):
            s_cpu = tp.tensor(val, dtype=tp.bool)
            s_cuda = s_cpu.to("cuda")
            assert tp.equal(tp.argmax(s_cuda).cpu(), tp.argmax(s_cpu))
            assert tp.equal(tp.argmin(s_cuda).cpu(), tp.argmin(s_cpu))

        # Empty non-reduced dimension (0, 3) with dim=1
        empty_cpu = tp.empty((0, 3), dtype=tp.bool)
        empty_cuda = empty_cpu.to("cuda")
        assert tp.argmax(empty_cuda, dim=1).shape == (0,)
        assert tp.argmin(empty_cuda, dim=1).shape == (0,)

        # Empty reduction raises IndexError
        with pytest.raises(IndexError):
            tp.argmax(tp.empty((0,), dtype=tp.bool, device="cuda"))
        with pytest.raises(IndexError):
            tp.argmin(tp.empty((2, 0), dtype=tp.bool, device="cuda"), dim=1)

    @requires_cuda
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
    @pytest.mark.parametrize("dim", [-1, 0, 1])
    def test_cumprod_backward_with_zeros_matches_cpu(self, dtype, dim):
        # Mix of: no zero, zero at index 0, single zero in middle, multiple zeros, zero at end
        data = [
            [1.5, -2.0, 3.0, 0.5, 4.0],
            [0.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 0.0, 3.0, 0.0, 5.0],
            [1.0, 2.0, 3.0, 4.0, 0.0],
        ]
        x_cpu = tp.tensor(data, dtype=dtype, requires_grad=True)
        g_cpu = tp.tensor(
            [[0.5, -1.0, 2.0, 0.25, -0.5],
             [1.0, 0.5, -0.5, 2.0, 1.5],
             [-1.0, 3.0, 0.5, -2.0, 1.0],
             [2.0, -0.5, 1.0, 0.75, -1.5]],
            dtype=dtype,
        )
        y_cpu = tp.cumprod(x_cpu, dim=dim)
        (y_cpu * g_cpu).sum().backward()

        x_cuda = x_cpu.detach().to("cuda").requires_grad_(True)
        g_cuda = g_cpu.to("cuda")
        y_cuda = tp.cumprod(x_cuda, dim=dim)
        (y_cuda * g_cuda).sum().backward()

        tol = 1e-10 if dtype == tp.float64 else 1e-5
        assert tp.allclose(y_cuda.cpu(), y_cpu, atol=tol, rtol=tol)
        assert tp.allclose(x_cuda.grad.cpu(), x_cpu.grad, atol=tol, rtol=tol)

        if dtype == tp.float64 and dim == -1:
            fd = _central_fd_grad(
                lambda t: (tp.cumprod(t, dim=-1) * g_cuda).sum(), x_cuda.detach()
            )
            assert tp.allclose(x_cuda.grad, fd, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. CUDA Graph capture/replay & stream-safe ops
# ---------------------------------------------------------------------------


class TestCudaGraphSafeKernels:
    @requires_cuda
    @pytest.mark.parametrize(
        "qdtype,qmin,qmax",
        [
            (tp.qint8, -128, 127),
            (tp.quint8, 0, 255),
            (tp.qint32, -1000, 1000),
            (tp.quint4x2, 0, 15),
            (tp.quint2x4, 0, 3),
            (tp.quint1x8, 0, 1),
        ],
    )
    def test_quantize_dequantize_affine_cuda_graph_capture_and_replay(
        self, qdtype, qmin, qmax
    ):
        tp.manual_seed(71)
        x_cpu = tp.randn(4, 16, dtype=tp.float32)
        block_size = [1, 8]
        scales_cpu = tp.tensor([[0.1, 0.2], [0.15, 0.25], [0.05, 0.3], [0.2, 0.1]], dtype=tp.float32)
        zeros_cpu = tp.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]], dtype=tp.float32)

        ref_q = tp.quantize_affine(x_cpu, block_size, scales_cpu, zeros_cpu, qdtype, qmin, qmax)
        ref_dq = tp.dequantize_affine(ref_q, block_size, scales_cpu, zeros_cpu)

        x_static = x_cpu.to("cuda")
        s_static = scales_cpu.to("cuda")
        z_static = zeros_cpu.to("cuda")

        # Warmup on side stream before capture
        ws = tp.cuda.Stream()
        with tp.cuda.stream(ws):
            _ = tp.dequantize_affine(
                tp.quantize_affine(x_static, block_size, s_static, z_static, qdtype, qmin, qmax),
                block_size,
                s_static,
                z_static,
            )
        ws.synchronize()

        g = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g):
            q_out = tp.quantize_affine(x_static, block_size, s_static, z_static, qdtype, qmin, qmax)
            dq_out = tp.dequantize_affine(q_out, block_size, s_static, z_static)

        g.replay()
        tp.cuda.synchronize()
        assert tp.allclose(dq_out.cpu(), ref_dq, atol=1e-5, rtol=1e-5)

        # Mutate input & scales in-place and replay: proves no stale CPU-copied buffers
        x_new = tp.randn(4, 16, dtype=tp.float32) * 2.0
        s_new = scales_cpu * 1.5
        x_static.copy_(x_new.to("cuda"))
        s_static.copy_(s_new.to("cuda"))
        g.replay()
        tp.cuda.synchronize()

        ref_q2 = tp.quantize_affine(x_new, block_size, s_new, zeros_cpu, qdtype, qmin, qmax)
        ref_dq2 = tp.dequantize_affine(ref_q2, block_size, s_new, zeros_cpu)
        assert tp.allclose(dq_out.cpu(), ref_dq2, atol=1e-5, rtol=1e-5)

    @requires_cuda
    def test_quantize_affine_scalar_scale_and_no_zero_point_cuda_graph(self):
        tp.manual_seed(73)
        x_cpu = tp.randn(3, 8, dtype=tp.float32)
        scale_cpu = tp.tensor(0.05, dtype=tp.float32)
        ref_q = tp.quantize_affine(x_cpu, [1, 4], scale_cpu, None, tp.qint8, -128, 127)
        ref_dq = tp.dequantize_affine(ref_q, [1, 4], scale_cpu, None)

        x_static = x_cpu.to("cuda")
        s_static = scale_cpu.to("cuda")
        ws = tp.cuda.Stream()
        with tp.cuda.stream(ws):
            _ = tp.quantize_affine(x_static, [1, 4], s_static, None, tp.qint8, -128, 127)
        ws.synchronize()

        g = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g):
            q_out = tp.quantize_affine(x_static, [1, 4], s_static, None, tp.qint8, -128, 127)
            dq_out = tp.dequantize_affine(q_out, [1, 4], s_static, None)
        g.replay()
        tp.cuda.synchronize()
        assert tp.allclose(dq_out.cpu(), ref_dq, atol=1e-5, rtol=1e-5)

    @requires_cuda
    @pytest.mark.parametrize("fp8_dtype", [tp.float8_e4m3fn, tp.float8_e5m2])
    def test_float8_affine_choose_quant_dequant_cuda_graph(self, fp8_dtype):
        tp.manual_seed(79)
        x_cpu = tp.randn(4, 16, dtype=tp.float32)
        block_size = [1, 8]
        ref_scale = tp._C.choose_scale_float8(x_cpu, block_size, fp8_dtype).clamp(min=1e-12)
        ref_q = tp._C.quantize_affine_float8(x_cpu, ref_scale, fp8_dtype)
        ref_dq = tp._C.dequantize_affine_float8(ref_q, ref_scale, tp.float32)

        x_static = x_cpu.to("cuda")
        ws = tp.cuda.Stream()
        with tp.cuda.stream(ws):
            sc = tp._C.choose_scale_float8(x_static, block_size, fp8_dtype).clamp(min=1e-12)
            _ = tp._C.dequantize_affine_float8(
                tp._C.quantize_affine_float8(x_static, sc, fp8_dtype), sc, tp.float32
            )
        ws.synchronize()

        g = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g):
            scale_out = tp._C.choose_scale_float8(x_static, block_size, fp8_dtype).clamp(min=1e-12)
            q_out = tp._C.quantize_affine_float8(x_static, scale_out, fp8_dtype)
            dq_out = tp._C.dequantize_affine_float8(q_out, scale_out, tp.float32)
        g.replay()
        tp.cuda.synchronize()

        assert tp.allclose(scale_out.cpu(), ref_scale, atol=1e-6, rtol=1e-5)
        assert tp.allclose(dq_out.cpu(), ref_dq, atol=1e-5, rtol=1e-5)

        # Replay after mutating input in-place
        x_new = tp.randn(4, 16, dtype=tp.float32) * 3.0
        x_static.copy_(x_new.to("cuda"))
        g.replay()
        tp.cuda.synchronize()
        ref_scale2 = tp._C.choose_scale_float8(x_new, block_size, fp8_dtype).clamp(min=1e-12)
        ref_dq2 = tp._C.dequantize_affine_float8(
            tp._C.quantize_affine_float8(x_new, ref_scale2, fp8_dtype), ref_scale2, tp.float32
        )
        assert tp.allclose(dq_out.cpu(), ref_dq2, atol=1e-5, rtol=1e-5)

    @requires_cuda
    @pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
    def test_upsample_2d_antialias_fwd_bwd_cuda_graph(self, mode):
        tp.manual_seed(83)
        x_cpu = tp.randn(2, 3, 12, 14, dtype=tp.float32, requires_grad=True)
        go_cpu = tp.randn(2, 3, 5, 6, dtype=tp.float32)
        y_cpu = F.interpolate(x_cpu, size=(5, 6), mode=mode, align_corners=False, antialias=True)
        y_cpu.backward(go_cpu)

        x_static = x_cpu.detach().to("cuda")
        go_static = go_cpu.to("cuda")

        ws = tp.cuda.Stream()
        with tp.cuda.stream(ws):
            xt = x_static.detach().requires_grad_(True)
            yt = F.interpolate(xt, size=(5, 6), mode=mode, align_corners=False, antialias=True)
            yt.backward(go_static)
        ws.synchronize()

        g = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g):
            x_g = x_static.detach().requires_grad_(True)
            y_out = F.interpolate(x_g, size=(5, 6), mode=mode, align_corners=False, antialias=True)
            y_out.backward(go_static)
            gx_out = x_g.grad
        g.replay()
        tp.cuda.synchronize()

        assert tp.allclose(y_out.cpu(), y_cpu, atol=1e-5, rtol=1e-5)
        assert tp.allclose(gx_out.cpu(), x_cpu.grad, atol=1e-5, rtol=1e-5)

    @requires_cuda
    def test_repeat_and_high_rank_flip_stream_safe(self):
        tp.manual_seed(89)
        # Quantized repeat hits the per-element kernel path in ShapeAlignKernels.cu
        x_cpu = tp.randn(2, 3, dtype=tp.float32)
        qx_cuda = tp.quantize_per_tensor(x_cpu.to("cuda"), 0.1, 0, tp.qint8)
        ws = tp.cuda.Stream()
        with tp.cuda.stream(ws):
            _ = qx_cuda.repeat(2, 3)
        ws.synchronize()

        g = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g):
            rep_out = qx_cuda.repeat(2, 3)
        g.replay()
        tp.cuda.synchronize()
        expected = tp.quantize_per_tensor(x_cpu, 0.1, 0, tp.qint8).repeat(2, 3).dequantize()
        assert tp.allclose(rep_out.dequantize().cpu(), expected, atol=1e-6)

        # High-rank (9D) flip travels inline in kernel params (<= 32D) and must
        # survive CUDA Graph capture + host heap churn + replay with exact output.
        hr_cpu = tp.randn(2, 2, 2, 2, 2, 2, 2, 2, 2, dtype=tp.float32)
        hr_static = hr_cpu.to("cuda")
        flip_dims = [0, 2, 4, 6, 8]
        with tp.cuda.stream(ws):
            _ = tp.flip(hr_static, dims=flip_dims)
        ws.synchronize()

        g_flip = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g_flip):
            flipped_out = tp.flip(hr_static, dims=flip_dims)
        # Churn host allocations before replay to expose any dangling host ptrs
        _churn = [list(range(64)) for _ in range(128)]
        del _churn
        g_flip.replay()
        tp.cuda.synchronize()
        assert tp.allclose(flipped_out.cpu(), tp.flip(hr_cpu, dims=flip_dims), atol=0.0, rtol=0.0)

        hr_new = tp.randn(2, 2, 2, 2, 2, 2, 2, 2, 2, dtype=tp.float32)
        hr_static.copy_(hr_new.to("cuda"))
        g_flip.replay()
        tp.cuda.synchronize()
        assert tp.allclose(flipped_out.cpu(), tp.flip(hr_new, dims=flip_dims), atol=0.0, rtol=0.0)

    @requires_cuda
    def test_quantized_binary_add_mul_cuda_graph_capture_and_replay(self):
        tp.manual_seed(97)
        a_cpu = tp.randn(4, 8, dtype=tp.float32)
        b_cpu = tp.randn(1, 8, dtype=tp.float32)
        qa_cpu = tp.quantize_per_tensor(a_cpu, 0.1, 0, tp.qint8)
        qb_cpu = tp.quantize_per_tensor(b_cpu, 0.1, 0, tp.qint8)
        ref_add = tp.quantized_add(qa_cpu, qb_cpu, 0.1, 0, 0.1, 0, 0.1, 0).dequantize()
        ref_mul = tp.quantized_mul(qa_cpu, qb_cpu, 0.1, 0, 0.1, 0, 0.1, 0).dequantize()

        qa_static = tp.quantize_per_tensor(a_cpu.to("cuda"), 0.1, 0, tp.qint8)
        qb_static = tp.quantize_per_tensor(b_cpu.to("cuda"), 0.1, 0, tp.qint8)

        ws = tp.cuda.Stream()
        with tp.cuda.stream(ws):
            _ = tp.quantized_add(qa_static, qb_static, 0.1, 0, 0.1, 0, 0.1, 0)
            _ = tp.quantized_mul(qa_static, qb_static, 0.1, 0, 0.1, 0, 0.1, 0)
        ws.synchronize()

        g = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g):
            out_add = tp.quantized_add(qa_static, qb_static, 0.1, 0, 0.1, 0, 0.1, 0)
            out_mul = tp.quantized_mul(qa_static, qb_static, 0.1, 0, 0.1, 0, 0.1, 0)
        g.replay()
        tp.cuda.synchronize()
        assert tp.allclose(out_add.dequantize().cpu(), ref_add, atol=1e-5, rtol=1e-5)
        assert tp.allclose(out_mul.dequantize().cpu(), ref_mul, atol=1e-5, rtol=1e-5)

        # Update quantized inputs in-place and replay
        a_new = tp.randn(4, 8, dtype=tp.float32) * 0.5
        qa_new = tp.quantize_per_tensor(a_new, 0.1, 0, tp.qint8)
        qa_static.copy_(tp.quantize_per_tensor(a_new.to("cuda"), 0.1, 0, tp.qint8))
        g.replay()
        tp.cuda.synchronize()
        ref_add2 = tp.quantized_add(qa_new, qb_cpu, 0.1, 0, 0.1, 0, 0.1, 0).dequantize()
        ref_mul2 = tp.quantized_mul(qa_new, qb_cpu, 0.1, 0, 0.1, 0, 0.1, 0).dequantize()
        assert tp.allclose(out_add.dequantize().cpu(), ref_add2, atol=1e-5, rtol=1e-5)
        assert tp.allclose(out_mul.dequantize().cpu(), ref_mul2, atol=1e-5, rtol=1e-5)

    @requires_cuda
    def test_high_rank_fallback_rejects_cuda_graph_capture_cleanly(self):
        # >16D repeat hits host-staged fallback and must refuse graph capture
        # rather than recording a dangling stack vector pointer.
        x17 = tp.ones((1,) * 16 + (2,), dtype=tp.float32, device="cuda")
        g = tp.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            with tp.cuda.graph(g):
                _ = x17.repeat(*([1] * 16 + [2]))


# ---------------------------------------------------------------------------
# 5. Classes namespace naming check
# ---------------------------------------------------------------------------


def test_classes_namespace_name():
    from tensorplay._classes import classes

    assert classes.__name__ == "tensorplay.classes"
    assert classes._test_probe.__name__ == "tensorplay.classes._test_probe"
