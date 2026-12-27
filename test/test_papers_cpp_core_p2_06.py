"""Regression tests for P2-06: BatchNormKernels StatisticsSlots VRAM leak."""

import gc
import pytest
import tensorplay as tp
import tensorplay.nn.functional as F


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_p2_06_batch_norm_no_grad_and_discarded_forward_no_vram_leak(dtype):
    # Warm up allocator and cuDNN handles.
    bn = tp.nn.BatchNorm2d(64).cuda().to(dtype)
    bn.train()
    warm = tp.randn(8, 64, 32, 32, device="cuda", dtype=dtype)
    with tp.no_grad():
        _ = bn(warm)
    del warm
    gc.collect()
    tp.cuda.synchronize()
    baseline = tp.cuda.memory_allocated()

    # 1) Repeated training=True forwards under no_grad() must pin 0 bytes.
    for _ in range(40):
        x = tp.randn(16, 64, 56, 56, device="cuda", dtype=dtype)
        with tp.no_grad():
            y = bn(x)
        del x, y
    gc.collect()
    tp.cuda.synchronize()
    after_nograd = tp.cuda.memory_allocated()
    assert after_nograd - baseline < 4 * 1024 * 1024, (
        f"no_grad BN leaked {(after_nograd - baseline) / (1024**2):.2f} MiB"
    )

    # 2) Forward with requires_grad=True discarded without backward (e.g.,
    #    compiler tracing) must immediately release activation storage via
    #    weak reference rather than pinning 32 slots of ~12-25 MiB each.
    for _ in range(40):
        x = tp.randn(16, 64, 56, 56, device="cuda", dtype=dtype, requires_grad=True)
        y = bn(x)
        del x, y
    gc.collect()
    tp.cuda.synchronize()
    after_discard = tp.cuda.memory_allocated()
    assert after_discard - baseline < 4 * 1024 * 1024, (
        f"discarded grad BN leaked {(after_discard - baseline) / (1024**2):.2f} MiB"
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(tp.float32, 1e-4, 1e-4), (tp.bfloat16, 2e-2, 0.25)],
)
def test_p2_06_batch_norm_backward_correctness_and_retain_graph(dtype, rtol, atol):
    tp.manual_seed(0)
    tp.cuda.manual_seed_all(0)
    x = tp.randn(8, 16, 14, 14, device="cuda", dtype=dtype, requires_grad=True)
    w = tp.randn(16, device="cuda", dtype=dtype, requires_grad=True)
    b = tp.randn(16, device="cuda", dtype=dtype, requires_grad=True)
    rm = tp.zeros(16, device="cuda", dtype=dtype)
    rv = tp.ones(16, device="cuda", dtype=dtype)
    go = tp.randn(8, 16, 14, 14, device="cuda", dtype=dtype)

    # Analytical reference in float32.
    xf = x.detach().float().requires_grad_(True)
    wf = w.detach().float().requires_grad_(True)
    bf = b.detach().float().requires_grad_(True)
    mean_ref = xf.mean(dim=(0, 2, 3), keepdim=True)
    var_ref = ((xf - mean_ref) ** 2).mean(dim=(0, 2, 3), keepdim=True)
    yf = (xf - mean_ref) / tp.sqrt(var_ref + 1e-5) * wf.view(1, -1, 1, 1) + bf.view(1, -1, 1, 1)
    (yf * go.float()).sum().backward()

    # First backward (cache hit) + second backward with retain_graph=True (fallback).
    y = F.batch_norm(x, rm, rv, w, b, training=True, momentum=0.1, eps=1e-5)
    loss = (y * go).sum()
    loss.backward(retain_graph=True)
    gx1, gw1, gb1 = x.grad.clone(), w.grad.clone(), b.grad.clone()
    assert tp.allclose(gx1.float(), xf.grad, rtol=rtol, atol=atol)
    assert tp.allclose(gw1.float(), wf.grad, rtol=rtol, atol=atol)
    assert tp.allclose(gb1.float(), bf.grad, rtol=rtol, atol=atol)

    x.grad = None
    w.grad = None
    b.grad = None
    loss.backward()
    assert tp.allclose(x.grad.float(), gx1.float(), rtol=1e-3, atol=1e-3)
    assert tp.allclose(w.grad.float(), gw1.float(), rtol=1e-3, atol=1e-3)
    assert tp.allclose(b.grad.float(), gb1.float(), rtol=1e-3, atol=1e-3)
