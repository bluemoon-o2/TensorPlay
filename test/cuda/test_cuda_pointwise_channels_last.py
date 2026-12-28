"""Unit tests for preserving channels_last memory formats across CUDA unary ops."""

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
@pytest.mark.parametrize(
    "op",
    [
        lambda x: F.relu(x),
        lambda x: F.silu(x),
        lambda x: F.sigmoid(x),
        lambda x: F.tanh(x),
        lambda x: F.gelu(x),
        lambda x: F.leaky_relu(x, 0.1),
        lambda x: F.hardtanh(x, -1.0, 1.0),
        lambda x: x.abs(),
        lambda x: -x,
        lambda x: x.exp(),
    ],
)
def test_cuda_unary_preserves_channels_last_2d(dtype, op):
    x_nchw = tp.randn(2, 16, 12, 12, device="cuda", dtype=dtype)
    x_cl = x_nchw.to(memory_format=tp.channels_last)
    assert x_cl.is_contiguous(memory_format=tp.channels_last)

    y_cl = op(x_cl)
    y_nchw = op(x_nchw)

    assert y_cl.is_contiguous(memory_format=tp.channels_last)
    assert y_cl.stride() == x_cl.stride()
    tol = 1e-5 if dtype == tp.float32 else 2e-2
    assert float((y_cl.float() - y_nchw.float()).abs().max().item()) <= tol


def test_cuda_relu_preserves_channels_last_3d_and_backward():
    x_ncdhw = tp.randn(2, 8, 4, 6, 6, device="cuda", dtype=tp.float32)
    x_cl3d = x_ncdhw.to(memory_format=tp.channels_last_3d).detach().requires_grad_(True)
    x_ref = x_ncdhw.clone().detach().requires_grad_(True)

    y_cl3d = F.relu(x_cl3d)
    y_ref = F.relu(x_ref)
    assert y_cl3d.is_contiguous(memory_format=tp.channels_last_3d)
    assert y_cl3d.stride() == x_cl3d.stride()

    gy = tp.randn_like(x_ncdhw)
    y_cl3d.backward(gy.to(memory_format=tp.channels_last_3d))
    y_ref.backward(gy)
    assert float((y_cl3d - y_ref).abs().max().item()) == 0.0
    assert float((x_cl3d.grad - x_ref.grad).abs().max().item()) == 0.0
