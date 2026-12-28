"""Tests for tall-K CUDA GEMM accuracy and CUDA graph capture/replay."""

import pytest
import tensorplay as tp


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16, tp.float16])
def test_tall_k_gemm_and_addmm_cudagraph_capture(dtype):
    tp.manual_seed(0)
    a = tp.randn(2528, 96, device="cuda", dtype=dtype).t()
    b = tp.randn(2528, 96, device="cuda", dtype=dtype)
    c = tp.randn(96, 96, device="cuda", dtype=dtype)

    ref_mm = tp.mm(a.float(), b.float())
    ref_addmm = tp.addmm(c.float(), a.float(), b.float())

    out_mm = tp.mm(a, b)
    out_addmm = tp.addmm(c, a, b)

    tol = 1e-3 if dtype == tp.float32 else (1.5 if dtype == tp.bfloat16 else 0.5)
    assert (out_mm.float() - ref_mm).abs().max().item() < tol
    assert (out_addmm.float() - ref_addmm).abs().max().item() < tol

    stream = tp.cuda.Stream()
    with tp.cuda.stream(stream):
        for _ in range(3):
            _ = tp.mm(a, b)
            _ = tp.addmm(c, a, b)
    graph = tp.cuda.CUDAGraph()
    with tp.cuda.graph(graph, stream=stream):
        g_mm = tp.mm(a, b)
        g_addmm = tp.addmm(c, a, b)
    graph.replay()
    tp.cuda.synchronize()

    assert (g_mm - out_mm).abs().max().item() == 0.0
    assert (g_addmm - out_addmm).abs().max().item() == 0.0
