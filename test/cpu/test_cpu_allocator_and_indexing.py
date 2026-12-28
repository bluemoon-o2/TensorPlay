"""Tests for CPU allocator RSS/latency behavior and broadcast-inner scatter/gather/index_add kernels."""

from __future__ import annotations

import gc
import os
import sys
import time

import pytest
import tensorplay as tp


# ---------------------------------------------------------------------------
# CPU broadcast-inner scatter_add / scatter / gather / scatter_reduce / index_add
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_cfg", [(64, 512, 4, 16), (256, 3000, 4, 24)])
def test_cpu_broadcast_inner_gather_and_scatter_add_match_contiguous(shape_cfg):
    N, E, H, D = shape_cfg
    tp.manual_seed(101)
    edge_dst = tp.randint(0, N, (E,), dtype=tp.int64)
    idx_expand = edge_dst.view(E, 1, 1).expand(E, H, D)
    idx_contig = idx_expand.contiguous()

    # Gather forward
    table = tp.randn(N, H, D)
    g_fast = table.gather(0, idx_expand)
    g_ref = table.gather(0, idx_contig)
    assert tp.equal(g_fast, g_ref)

    # scatter_add forward + backward (both serial and cache-line-parallel sizes)
    src_a = tp.randn(E, H, D, requires_grad=True)
    src_b = src_a.detach().clone().requires_grad_(True)
    base_a = tp.randn(N, H, D, requires_grad=True)
    base_b = base_a.detach().clone().requires_grad_(True)

    y_fast = base_a.scatter_add(0, idx_expand, src_a)
    y_ref = base_b.scatter_add(0, idx_contig, src_b)
    assert tp.allclose(y_fast, y_ref, rtol=1e-5, atol=1e-5)

    w = tp.randn(N, H, D)
    (y_fast * w).sum().backward()
    (y_ref * w).sum().backward()
    assert tp.allclose(base_a.grad, base_b.grad, rtol=1e-5, atol=1e-5)
    assert tp.allclose(src_a.grad, src_b.grad, rtol=1e-5, atol=1e-5)

    # In-place scatter_add_ and scatter_
    buf_fast = base_a.detach().clone()
    buf_ref = base_a.detach().clone()
    buf_fast.scatter_add_(0, idx_expand, src_a.detach())
    buf_ref.scatter_add_(0, idx_contig, src_a.detach())
    assert tp.allclose(buf_fast, buf_ref, rtol=1e-5, atol=1e-5)

    buf_fast2 = base_a.detach().clone()
    buf_ref2 = base_a.detach().clone()
    buf_fast2.scatter_(0, idx_expand, src_a.detach())
    buf_ref2.scatter_(0, idx_contig, src_a.detach())
    assert tp.equal(buf_fast2, buf_ref2)


@pytest.mark.parametrize("reduce", ["amax", "amin", "sum", "mean", "prod"])
@pytest.mark.parametrize("include_self", [True, False])
def test_cpu_broadcast_inner_scatter_reduce_forward_backward_ties(reduce, include_self):
    tp.manual_seed(202)
    N, E, H = 32, 400, 8
    edge_dst = tp.randint(0, N, (E,), dtype=tp.int64)
    idx_expand = edge_dst.unsqueeze(1).expand(E, H)
    idx_contig = idx_expand.contiguous()

    # Quantize to introduce deliberate ties in amax/amin backward (avoid zeros for prod).
    if reduce == "prod":
        raw_src = tp.randint(1, 4, (E, H)).to(tp.float32) * 0.5
        raw_base = tp.randint(1, 4, (N, H)).to(tp.float32) * 0.5
    else:
        raw_src = tp.randint(-3, 4, (E, H)).to(tp.float32) * 0.5
        raw_base = tp.randint(-3, 4, (N, H)).to(tp.float32) * 0.5

    src_a = raw_src.clone().requires_grad_(True)
    src_b = raw_src.clone().requires_grad_(True)
    base_a = raw_base.clone().requires_grad_(True)
    base_b = raw_base.clone().requires_grad_(True)

    y_fast = base_a.scatter_reduce(0, idx_expand, src_a, reduce=reduce, include_self=include_self)
    y_ref = base_b.scatter_reduce(0, idx_contig, src_b, reduce=reduce, include_self=include_self)
    assert tp.allclose(y_fast, y_ref, rtol=1e-5, atol=1e-5)

    w = tp.randn(N, H)
    (y_fast * w).sum().backward()
    (y_ref * w).sum().backward()
    assert tp.allclose(base_a.grad, base_b.grad, rtol=1e-5, atol=1e-5)
    assert tp.allclose(src_a.grad, src_b.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cfg", [(512, 7086, 4), (128, 3000, 64)])
def test_cpu_index_add_small_and_wide_inner(cfg):
    N, E, inner = cfg
    tp.manual_seed(303)
    idx = tp.randint(0, N, (E,), dtype=tp.int64)
    src = tp.randn(E, inner)
    base = tp.randn(N, inner)

    out = base.index_add(0, idx, src)
    # Reference via scatter_add on contiguous index
    ref = base.scatter_add(0, idx.unsqueeze(1).expand(E, inner).contiguous(), src)
    assert tp.allclose(out, ref, rtol=1e-5, atol=1e-5)

    # In-place index_add_
    inplace = base.clone()
    inplace.index_add_(0, idx, src)
    assert tp.allclose(inplace, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# DefaultCPUAllocator threshold tuning keeps RSS bounded & fast
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not os.path.exists("/proc/self/status"),
    reason="Linux-only allocator check",
)
def test_cpu_allocator_fast_medium_allocs_and_bounded_rss() -> None:
    def _rss_mib() -> float:
        with open("/proc/self/status", "r", encoding="utf-8") as fp:
            for line in fp:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
        return 0.0

    # Warmup and verify 1 MiB repeated allocations do not hit mmap/munmap storms.
    for _ in range(10):
        _ = tp.zeros((512, 512), dtype=tp.float32)
    t0 = time.perf_counter()
    for _ in range(200):
        _ = tp.zeros((512, 512), dtype=tp.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0, f"200x 1 MiB zeros took {elapsed_ms:.1f} ms"

    # Dynamic sizes still keep RSS bounded.
    gc.collect()
    before = _rss_mib()
    for i in range(400):
        buf = tp.ones((262144 + i * 256,), dtype=tp.float32)
        del buf
    gc.collect()
    after = _rss_mib()
    assert after - before < 80.0, f"RSS grew by {after - before:.1f} MiB"
