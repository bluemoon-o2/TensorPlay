"""Regression tests for TensorIterator, CUDA allocator hardening, and FP16/BF16 CUDA kernels."""

import gc
import os
import subprocess
import sys
import textwrap

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
import tensorplay.cuda.memory as cuda_mem


# ---------------------------------------------------------------------------
# TensorIterator & TensorIteratorReduce (CPU + CUDA)
# ---------------------------------------------------------------------------


def test_tensoriterator_safe_cast_rejections():
    for src_val, src_dt, dst_dt in [
        ([1.5, 2.5], tp.float32, tp.int64),
        ([1, 2], tp.int64, tp.bool),
        ([1.0, 2.0], tp.float32, tp.bool),
        ([1 + 2j, 3 + 4j], tp.complex64, tp.float32),
    ]:
        a = tp.tensor(src_val, dtype=src_dt)
        b = tp.tensor(src_val, dtype=src_dt)
        out = tp.empty((2,), dtype=dst_dt)
        with pytest.raises(RuntimeError):
            tp.add(a, b, out=out)


def test_tensoriterator_empty_strided_and_negative_stride_views():
    # Zero-element tensor with large stride must not trigger overflow or infinite splits.
    base = tp.zeros((16,), dtype=tp.float32)
    empty_strided = base.as_strided((0, 4), (10**9, 1))
    res = empty_strided + 1.0
    assert tuple(res.shape) == (0, 4)

    # Reversed view (negative stride) across 1D/2D shapes.
    x = tp.arange(24, dtype=tp.float32).reshape(4, 6)
    rev = tp.flip(x, [1])
    y = rev * 2.0 + 1.0
    assert tp.allclose(y, tp.flip(x * 2.0 + 1.0, [1]))


@pytest.mark.parametrize(
    "dtype",
    [tp.float16, tp.bfloat16, tp.float32, tp.float64, tp.complex64, tp.complex128],
)
def test_tensoriterator_reduce_0d_1d_2d_and_large_twopass_cpu(dtype):
    # 0D scalar reduction (exercises DimCounter::max_2d_step empty-shape guard)
    s0 = tp.tensor(3.0, dtype=dtype)
    assert s0.sum().dtype == dtype
    assert complex(s0.sum().item()) == pytest.approx(3.0)

    # 1D and 2D reductions
    x2 = tp.ones((8, 16), dtype=dtype)
    assert complex(x2.sum().item()) == pytest.approx(128.0)
    assert tuple(x2.sum(dim=1).shape) == (8,)
    assert tuple(x2.sum(dim=0).shape) == (16,)

    # Large non-contiguous 2D reduction (> GRAIN_SIZE) to exercise multi-threaded
    # TensorIterator reduction paths across all dtypes without bypassing via
    # contiguous-only fast paths.
    big = tp.ones((200, 200), dtype=dtype).T
    total = big.sum()
    assert total.dtype == dtype
    expected = 40000.0
    tol = 1e-1 if dtype in (tp.float16, tp.bfloat16) else 1e-3
    if dtype == tp.float16:
        # 40000 fits in fp16 (< 65504), check finite or large magnitude
        assert abs(float(total.item()) - expected) <= expected * tol
    elif dtype == tp.bfloat16:
        assert abs(float(total.item()) - expected) <= expected * tol
    else:
        assert abs(complex(total.item()) - expected) <= 1e-2


# ---------------------------------------------------------------------------
# CUDA Allocator hardening & cudaMallocAsync
# ---------------------------------------------------------------------------


def _reset_cuda_allocator():
    gc.collect()
    tp.cuda.synchronize()
    cuda_mem._set_allocator_settings(
        "expandable_segments:False,max_split_size_mb:0,garbage_collection_threshold:0.0"
    )
    tp.cuda.set_per_process_memory_fraction(1.0, 0)
    tp.cuda.empty_cache()
    tp.cuda.reset_peak_memory_stats(0)
    tp.cuda.reset_accumulated_memory_stats(0)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
def test_cuda_allocator_same_stream_record_fastpath_and_cross_stream_fence():
    _reset_cuda_allocator()
    allocated_before = tp.cuda.memory_allocated(0)
    s1 = tp.cuda.Stream(device=0)
    s2 = tp.cuda.Stream(device=0)

    # Same-stream record_stream must not create pending cross-stream fences or prevent immediate reuse.
    with tp.cuda.stream(s1):
        a = tp.empty((64 * 1024,), dtype=tp.float32, device="cuda:0")
        ptr_a = a.data_ptr()
        for _ in range(32):
            a.record_stream(s1)
        del a
        b = tp.empty((64 * 1024,), dtype=tp.float32, device="cuda:0")
        assert b.data_ptr() == ptr_a
        del b

    # Cross-stream record_stream must still fence until the other stream finishes.
    with tp.cuda.stream(s1):
        x = tp.empty((8192,), dtype=tp.float32, device="cuda:0")
        ptr_x = x.data_ptr()
    with tp.cuda.stream(s2):
        tp.cuda._sleep(300_000_000)
        x.fill_(7.0)
        done = s2.record_event()
    x.record_stream(s2)
    del x
    with tp.cuda.stream(s1):
        y = tp.empty((8192,), dtype=tp.float32, device="cuda:0")
        if not done.query():
            assert y.data_ptr() != ptr_x
        del y

    tp.cuda.synchronize(0)
    tp.cuda.empty_cache()
    assert tp.cuda.memory_allocated(0) == allocated_before


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
def test_cuda_allocator_use_on_oom_reclaimed_under_memory_fraction():
    _reset_cuda_allocator()
    try:
        _, total_bytes = tp.cuda.mem_get_info(0)
        # Choose a 32 MiB chunk and a fraction cap that accommodates ~1.5x the chunk
        # plus any pre-existing live baseline, but NOT 2x the chunk.
        chunk_bytes = 32 * 1024 * 1024
        chunk_elems = chunk_bytes // 4
        baseline_reserved = tp.cuda.memory_reserved(0)
        cap_bytes = baseline_reserved + int(chunk_bytes * 1.6)
        cap_frac = min(0.95, cap_bytes / float(total_bytes))
        if cap_frac <= 0.0 or cap_frac >= 0.95:
            pytest.skip("Device VRAM size unsuitable for fraction-cap use_on_oom probe")

        # Park an idle 32 MiB segment in a MemPool with use_on_oom=True.
        pool_reclaimable = tp.cuda.MemPool(use_on_oom=True)
        with tp.cuda.use_mem_pool(pool_reclaimable):
            t_pool = tp.empty((chunk_elems,), dtype=tp.float32, device="cuda:0")
            del t_pool
        gc.collect()
        assert tp.cuda.memory_reserved(0) >= baseline_reserved + chunk_bytes

        tp.cuda.set_per_process_memory_fraction(cap_frac, 0)

        # Allocating 32 MiB on the default pool exceeds cap_bytes unless the
        # idle use_on_oom pool segment is reclaimed first.
        t_default = tp.empty((chunk_elems,), dtype=tp.float32, device="cuda:0")
        t_default.fill_(2.0)
        assert float(t_default[:4].sum().item()) == pytest.approx(8.0)
        del t_default
        del pool_reclaimable
        gc.collect()
        tp.cuda.empty_cache()

        # Contrast: a MemPool with use_on_oom=False must NOT be reclaimed under cap.
        tp.cuda.set_per_process_memory_fraction(1.0, 0)
        pool_pinned = tp.cuda.MemPool(use_on_oom=False)
        with tp.cuda.use_mem_pool(pool_pinned):
            t_pinned = tp.empty((chunk_elems,), dtype=tp.float32, device="cuda:0")
            del t_pinned
        gc.collect()

        tp.cuda.set_per_process_memory_fraction(cap_frac, 0)
        with pytest.raises(RuntimeError, match="per-process memory fraction cap"):
            _ = tp.empty((chunk_elems,), dtype=tp.float32, device="cuda:0")
        del pool_pinned
    finally:
        _reset_cuda_allocator()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
def test_cuda_malloc_async_snapshot_history_annotate_and_gc_threshold():
    script = textwrap.dedent(
        """
        import gc
        import tensorplay as tp
        from tensorplay.cuda import memory as cuda_memory

        tp.cuda.init()
        cuda_memory._record_memory_history(
            "all", context="all", max_entries=100000, clear_history=True
        )
        try:
            x = tp.randn((64, 64), device="cuda:0")
            y = tp.matmul(x, x)
            ptr = int(y.untyped_storage().data_ptr())
            cuda_memory._annotate_tensor(y, "async-backend-tag")

            snap = cuda_memory._snapshot()
            live = [
                blk
                for seg in snap["segments"]
                for blk in seg["blocks"]
                if blk["state"] == "active_allocated" and blk["address"] == ptr
            ]
            assert live, f"expected live block for ptr {ptr} in async snapshot"
            assert live[0]["frames"], "expected call-site frames in async snapshot"
            assert live[0]["frames"][0]["filename"]

            tb = cuda_memory._allocation_traceback(ptr)
            assert tb, "expected allocation traceback under cudaMallocAsync"

            annotations = [
                entry
                for trace in snap["device_traces"]
                for entry in trace
                if entry["action"] == "annotate"
            ]
            assert annotations, "expected annotate event under cudaMallocAsync"
            assert annotations[-1]["addr"] == ptr
            assert annotations[-1]["user_metadata"] == "async-backend-tag"
            assert annotations[-1]["size"] == y.numel() * y.itemsize()

            actions = [
                entry["action"]
                for trace in snap["device_traces"]
                for entry in trace
            ]
            assert "alloc" in actions

            # Exercise cross-stream record_stream and garbage_collection_threshold trim path.
            s1 = tp.cuda.Stream(device=0)
            s2 = tp.cuda.Stream(device=0)
            with tp.cuda.stream(s1):
                z = tp.ones((1024 * 1024,), dtype=tp.float32, device="cuda:0")
                z.record_stream(s2)
            with tp.cuda.stream(s2):
                w = z + 1.0
            del z
            tp.cuda.synchronize(0)
            assert float(w[:4].sum().item()) == 8.0
            del w, x, y
            gc.collect()
            tp.cuda.synchronize(0)
            tp.cuda.empty_cache()

            snap_after = cuda_memory._snapshot()
            actions_after = [
                entry["action"]
                for trace in snap_after["device_traces"]
                for entry in trace
            ]
            assert "free_requested" in actions_after
            assert "free_completed" in actions_after
        finally:
            cuda_memory._record_memory_history(None)
        """
    )
    env = os.environ.copy()
    env["TP_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync,garbage_collection_threshold:0.01"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"cudaMallocAsync subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# CUDA CTC Loss: Float16 & BFloat16 with float32 accumulation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("target_dtype", [tp.int64, tp.int32])
@pytest.mark.parametrize("targets_1d", [False, True])
def test_cuda_ctc_loss_fp16_bf16_fwd_bwd_matches_fp32(dtype, target_dtype, targets_1d):
    tp.manual_seed(42)
    T, N, C = 40, 4, 20
    logits_f32 = tp.randn((T, N, C), device="cuda:0", dtype=tp.float32)
    # Use log_softmax so inputs are valid log probabilities
    lp_base = F.log_softmax(logits_f32, dim=2).detach()

    input_lengths = tp.tensor([40, 35, 30, 28], dtype=tp.int64, device="cuda:0")
    target_lengths = tp.tensor([8, 6, 7, 5], dtype=tp.int64, device="cuda:0")
    if targets_1d:
        targets = tp.randint(1, C, (int(target_lengths.sum().item()),), dtype=target_dtype, device="cuda:0")
    else:
        targets = tp.randint(1, C, (N, 8), dtype=target_dtype, device="cuda:0")

    # FP32 reference (using exact same quantized input values so comparison isolates kernel error)
    lp_low = lp_base.to(dtype).detach().requires_grad_(True)
    lp_ref = lp_low.detach().to(tp.float32).requires_grad_(True)

    loss_ref = F.ctc_loss(lp_ref, targets, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=True)
    loss_ref.backward()

    loss_low = F.ctc_loss(lp_low, targets, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=True)
    assert loss_low.dtype == dtype
    loss_low.backward()

    assert lp_low.grad is not None
    assert lp_low.grad.dtype == dtype
    assert bool(tp.isfinite(loss_low).all().item())
    assert bool(tp.isfinite(lp_low.grad).all().item())

    rtol = 1e-2 if dtype == tp.float16 else 3e-2
    atol = 2e-2 if dtype == tp.float16 else 5e-2
    assert tp.allclose(loss_low.to(tp.float32), loss_ref, rtol=rtol, atol=atol)
    assert tp.allclose(lp_low.grad.to(tp.float32), lp_ref.grad, rtol=rtol, atol=atol)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_cuda_ctc_loss_fp16_bf16_long_sequence_and_zero_infinity_and_scalar_grad(dtype):
    tp.manual_seed(7)
    # Longer sequence where naive bf16/fp16 DP or collect accumulation would explode.
    T, N, C = 80, 3, 32
    lp_f32 = F.log_softmax(tp.randn((T, N, C), device="cuda:0"), dim=2)
    lp_low = lp_f32.to(dtype).detach().requires_grad_(True)
    lp_ref = lp_low.detach().to(tp.float32).requires_grad_(True)

    # Batch item 2 has target_length > input_length -> impossible alignment (nll = +inf)
    input_lengths = tp.tensor([80, 60, 4], dtype=tp.int64, device="cuda:0")
    target_lengths = tp.tensor([12, 10, 8], dtype=tp.int64, device="cuda:0")
    targets = tp.randint(1, C, (N, 12), dtype=tp.int64, device="cuda:0")

    loss_ref = F.ctc_loss(lp_ref, targets, input_lengths, target_lengths, blank=0, reduction="sum", zero_infinity=True)
    loss_ref.backward()

    loss_low = F.ctc_loss(lp_low, targets, input_lengths, target_lengths, blank=0, reduction="sum", zero_infinity=True)
    loss_low.backward()

    assert loss_low.dtype == dtype
    assert bool(tp.isfinite(loss_low).all().item())
    assert bool(tp.isfinite(lp_low.grad).all().item())
    # Impossible sequence (b=2) must receive exact zero gradient under zero_infinity=True.
    assert float(lp_low.grad[:, 2, :].abs().max().item()) == 0.0
    # Valid sequences (b=0, 1) must closely track FP32 reference.
    rtol = 1e-2 if dtype == tp.float16 else 4e-2
    atol = 2e-2 if dtype == tp.float16 else 6e-2
    assert tp.allclose(loss_low.to(tp.float32), loss_ref, rtol=rtol, atol=atol)
    assert tp.allclose(lp_low.grad[:, :2, :].to(tp.float32), lp_ref.grad[:, :2, :], rtol=rtol, atol=atol)

    # Direct _ctc_loss_backward with 0D scalar grad_output vs per-batch grad_output
    nll, log_alpha = tp.ops.tp._ctc_loss(
        lp_low.detach(), targets, input_lengths, target_lengths, 0, True
    )
    assert nll.dtype == dtype
    assert log_alpha.dtype == dtype
    g_scalar = tp.ops.tp._ctc_loss_backward(
        tp.tensor(1.0, dtype=dtype, device="cuda:0"),
        lp_low.detach(), targets, input_lengths, target_lengths, nll, log_alpha, 0, True,
    )
    g_vec = tp.ops.tp._ctc_loss_backward(
        tp.ones((N,), dtype=dtype, device="cuda:0"),
        lp_low.detach(), targets, input_lengths, target_lengths, nll, log_alpha, 0, True,
    )
    assert g_scalar.dtype == dtype
    assert tp.allclose(g_scalar, g_vec, rtol=1e-4, atol=1e-4)

    with pytest.raises(RuntimeError, match="grad_output"):
        tp.ops.tp._ctc_loss_backward(
            tp.ones((2,), dtype=dtype, device="cuda:0"),
            lp_low.detach(), targets, input_lengths, target_lengths, nll, log_alpha, 0, True,
        )


# ---------------------------------------------------------------------------
# CUDA InstanceNorm: Float16 & BFloat16 with float32 accumulation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("param_dtype", ["same", tp.float32])
@pytest.mark.parametrize("shape", [(2, 4, 17), (3, 6, 8, 8), (2, 3, 4, 5, 6)])
def test_cuda_instance_norm_fp16_bf16_train_running_stats_and_backward(dtype, param_dtype, shape):
    tp.manual_seed(123)
    C = shape[1]
    p_dt = dtype if param_dtype == "same" else param_dtype

    # Include a large DC offset (+50.0) to ensure centered float32 moments stay accurate.
    x_raw = tp.randn(shape, device="cuda:0", dtype=tp.float32) * 2.0 + 50.0
    x_low = x_raw.to(dtype).detach().requires_grad_(True)
    x_ref = x_low.detach().to(tp.float32).requires_grad_(True)

    w_low = (tp.randn((C,), device="cuda:0", dtype=tp.float32) * 0.5 + 1.0).to(p_dt).detach().requires_grad_(True)
    b_low = (tp.randn((C,), device="cuda:0", dtype=tp.float32) * 0.25).to(p_dt).detach().requires_grad_(True)
    w_ref = w_low.detach().to(tp.float32).requires_grad_(True)
    b_ref = b_low.detach().to(tp.float32).requires_grad_(True)

    rm_low = tp.zeros((C,), device="cuda:0", dtype=p_dt)
    rv_low = tp.ones((C,), device="cuda:0", dtype=p_dt)
    rm_ref = tp.zeros((C,), device="cuda:0", dtype=tp.float32)
    rv_ref = tp.ones((C,), device="cuda:0", dtype=tp.float32)

    dy_raw = tp.randn(shape, device="cuda:0", dtype=tp.float32)
    dy_low = dy_raw.to(dtype)
    dy_ref = dy_low.to(tp.float32)

    out_ref = F.instance_norm(x_ref, rm_ref, rv_ref, w_ref, b_ref, use_input_stats=True, momentum=0.2, eps=1e-5)
    out_ref.backward(dy_ref)

    out_low = F.instance_norm(x_low, rm_low, rv_low, w_low, b_low, use_input_stats=True, momentum=0.2, eps=1e-5)
    out_low.backward(dy_low)

    assert out_low.dtype == dtype
    assert x_low.grad is not None and x_low.grad.dtype == dtype
    assert w_low.grad is not None and w_low.grad.dtype == p_dt
    assert b_low.grad is not None and b_low.grad.dtype == p_dt

    # Running stats MUST actually update (not remain at initial 0/1).
    assert float(rm_low.abs().max().item()) > 1.0
    assert float((rv_low.to(tp.float32) - 1.0).abs().max().item()) > 0.1

    rtol = 1e-2 if dtype == tp.float16 else 4e-2
    atol = 2e-2 if dtype == tp.float16 else 8e-2
    assert tp.allclose(out_low.to(tp.float32), out_ref, rtol=rtol, atol=atol)
    assert tp.allclose(rm_low.to(tp.float32), rm_ref, rtol=rtol, atol=atol)
    assert tp.allclose(rv_low.to(tp.float32), rv_ref, rtol=rtol, atol=atol)
    assert tp.allclose(x_low.grad.to(tp.float32), x_ref.grad, rtol=rtol, atol=atol)
    assert tp.allclose(w_low.grad.to(tp.float32), w_ref.grad, rtol=rtol, atol=atol)
    assert tp.allclose(b_low.grad.to(tp.float32), b_ref.grad, rtol=rtol, atol=atol)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("param_dtype", ["same", tp.float32])
def test_cuda_instance_norm_fp16_bf16_eval_mode_and_module_api(dtype, param_dtype):
    tp.manual_seed(99)
    shape = (2, 5, 6, 7)
    C = shape[1]
    p_dt = dtype if param_dtype == "same" else param_dtype

    x_low = tp.randn(shape, device="cuda:0", dtype=tp.float32).to(dtype).detach().requires_grad_(True)
    x_ref = x_low.detach().to(tp.float32).requires_grad_(True)

    w_low = (tp.randn((C,), device="cuda:0") * 0.5 + 1.0).to(p_dt).detach().requires_grad_(True)
    b_low = (tp.randn((C,), device="cuda:0") * 0.25).to(p_dt).detach().requires_grad_(True)
    w_ref = w_low.detach().to(tp.float32).requires_grad_(True)
    b_ref = b_low.detach().to(tp.float32).requires_grad_(True)

    rm_low = tp.randn((C,), device="cuda:0").to(p_dt)
    rv_low = (tp.rand((C,), device="cuda:0") + 0.5).to(p_dt)
    rm_ref = rm_low.to(tp.float32)
    rv_ref = rv_low.to(tp.float32)

    dy_low = tp.randn(shape, device="cuda:0").to(dtype)
    dy_ref = dy_low.to(tp.float32)

    out_ref = F.instance_norm(x_ref, rm_ref, rv_ref, w_ref, b_ref, use_input_stats=False, momentum=0.1, eps=1e-5)
    out_ref.backward(dy_ref)

    out_low = F.instance_norm(x_low, rm_low, rv_low, w_low, b_low, use_input_stats=False, momentum=0.1, eps=1e-5)
    out_low.backward(dy_low)

    rtol = 1e-2 if dtype == tp.float16 else 4e-2
    atol = 2e-2 if dtype == tp.float16 else 8e-2
    assert out_low.dtype == dtype
    assert x_low.grad.dtype == dtype
    assert w_low.grad.dtype == p_dt
    assert b_low.grad.dtype == p_dt
    assert tp.allclose(out_low.to(tp.float32), out_ref, rtol=rtol, atol=atol)
    assert tp.allclose(x_low.grad.to(tp.float32), x_ref.grad, rtol=rtol, atol=atol)
    assert tp.allclose(w_low.grad.to(tp.float32), w_ref.grad, rtol=rtol, atol=atol)
    assert tp.allclose(b_low.grad.to(tp.float32), b_ref.grad, rtol=rtol, atol=atol)

    # Module API + non-contiguous running stats + empty batch edge case
    mod = nn.InstanceNorm2d(C, affine=True, track_running_stats=True, device="cuda:0", dtype=dtype)
    mod.train()
    y_mod = mod(x_low.detach())
    assert y_mod.dtype == dtype
    assert bool(tp.isfinite(y_mod).all().item())
    mod.eval()
    y_eval = mod(x_low.detach())
    assert y_eval.dtype == dtype
    assert bool(tp.isfinite(y_eval).all().item())

    # Non-contiguous running stats buffers
    rm_buf = tp.zeros((C * 2,), device="cuda:0", dtype=p_dt)
    rv_buf = tp.ones((C * 2,), device="cuda:0", dtype=p_dt)
    rm_nc = rm_buf[::2]
    rv_nc = rv_buf[::2]
    _ = F.instance_norm(x_low.detach() + 10.0, rm_nc, rv_nc, None, None, use_input_stats=True, momentum=0.5, eps=1e-5)
    assert float(rm_nc.abs().max().item()) > 1.0
    assert float(rm_buf[1::2].abs().max().item()) == 0.0

    # Empty batch (N=0) with running stats defined must not divide by zero.
    x_empty = tp.empty((0, C, 4, 4), device="cuda:0", dtype=dtype)
    y_empty = F.instance_norm(x_empty, rm_low.clone(), rv_low.clone(), None, None, use_input_stats=True, momentum=0.1, eps=1e-5)
    assert tuple(y_empty.shape) == (0, C, 4, 4)
    assert y_empty.dtype == dtype
