"""Regression suite covering next-generation hardening across all subsystems."""

from __future__ import annotations

import datetime
import gc
import os
import socket
import tempfile
import weakref

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Frontend, IO, Audio, AO/FP8, and CUDA RNN
# ---------------------------------------------------------------------------


def test_audio_forced_align_viterbi():
    import tensorplay.audio.functional as AF

    # 1 batch, 5 frames, 4 classes (0 = blank, 1 = a, 2 = b, 3 = c)
    probs = tp.tensor(
        [
            [
                [0.05, 0.85, 0.05, 0.05],
                [0.05, 0.85, 0.05, 0.05],
                [0.85, 0.05, 0.05, 0.05],
                [0.05, 0.05, 0.85, 0.05],
                [0.05, 0.05, 0.05, 0.85],
            ]
        ],
        dtype=tp.float32,
    )
    log_probs = probs.log()
    targets = tp.tensor([[1, 2, 3]], dtype=tp.int32)
    path, scores = AF.forced_align(log_probs, targets, blank=0)
    assert tuple(path.shape) == (1, 5)
    assert tuple(scores.shape) == (1, 5)
    assert path[0].tolist() == [1, 1, 0, 2, 3]


def test_serialization_extensionless_and_fp8_weights_only():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "weights_no_ext")
        t = tp.randn(8, 8).to(tp.float8_e4m3fn)
        tp.save({"w": t}, path)
        loaded = tp.load(path, weights_only=True)
        assert loaded["w"].dtype == tp.float8_e4m3fn
        assert tp.equal(loaded["w"].to(tp.float32), t.to(tp.float32))


def test_multi_grad_hook_fires_once():
    a = tp.tensor([1.0, 2.0], requires_grad=True)
    b = tp.tensor([3.0, 4.0], requires_grad=True)
    seen = []
    handle = tp.autograd.graph.register_multi_grad_hook(
        [a, b], lambda grads: seen.append([g.clone() for g in grads])
    )
    loss = (a * b).sum()
    loss.backward()
    handle.remove()
    assert len(seen) == 1
    assert tp.allclose(seen[0][0], tp.tensor([3.0, 4.0]))
    assert tp.allclose(seen[0][1], tp.tensor([1.0, 2.0]))


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_rnn_batched_preprojection_matches_cpu():
    tp.manual_seed(0)
    for cls in (nn.RNN, nn.GRU, nn.LSTM):
        m_cpu = cls(16, 24, num_layers=2, batch_first=True)
        m_gpu = cls(16, 24, num_layers=2, batch_first=True).to("cuda")
        m_gpu.load_state_dict(m_cpu.state_dict())
        x_cpu = tp.randn(4, 7, 16, requires_grad=True)
        x_gpu = x_cpu.detach().to("cuda").requires_grad_(True)
        y_cpu, _ = m_cpu(x_cpu)
        y_gpu, _ = m_gpu(x_gpu)
        assert tp.allclose(y_cpu, y_gpu.cpu(), atol=1e-4, rtol=1e-4)
        y_cpu.sum().backward()
        y_gpu.sum().backward()
        assert tp.allclose(x_cpu.grad, x_gpu.grad.cpu(), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_fp8kv_gpu_native_roundtrip():
    from tensorplay import fp8kv

    x = tp.randn(2, 4, 16, 128, device="cuda", dtype=tp.float16)
    q, scale = fp8kv.quantize(x)
    assert q.device.type == "cuda"
    assert q.dtype == tp.float8_e4m3fn
    assert scale.device.type == "cuda"
    dq = tp.from_numpy(fp8kv.dequantize(q, scale))
    assert tp.allclose(x.float().cpu(), dq, atol=0.35, rtol=0.15)


# ---------------------------------------------------------------------------
# 2. Compiler, FrameEval, and Guards
# ---------------------------------------------------------------------------


def test_compile_shared_code_object_closures_do_not_collide():
    def make_adder(bias: float):
        def fn(x):
            return x + bias

        return fn

    f1 = tp.compile(make_adder(1.0))
    f2 = tp.compile(make_adder(100.0))
    x = tp.tensor([2.0, 3.0])
    assert tp.allclose(f1(x), tp.tensor([3.0, 4.0]))
    assert tp.allclose(f2(x), tp.tensor([102.0, 103.0]))


def test_compile_mutable_attr_and_aliasing_guards():
    class Box:
        def __init__(self, v: float):
            self.v = v

    box = Box(2.0)

    @tp.compile
    def scale_by_box(x):
        return x * box.v

    x = tp.tensor([3.0, 4.0])
    assert tp.allclose(scale_by_box(x), tp.tensor([6.0, 8.0]))
    box.v = 5.0
    assert tp.allclose(scale_by_box(x), tp.tensor([15.0, 20.0]))

    @tp.compile
    def alias_fn(a, b):
        return a + b

    u = tp.tensor([1.0, 2.0])
    v = tp.tensor([10.0, 20.0])
    assert tp.allclose(alias_fn(u, u), tp.tensor([2.0, 4.0]))
    assert tp.allclose(alias_fn(u, v), tp.tensor([11.0, 22.0]))


def test_compile_module_hook_invalidation():
    mod = nn.Linear(4, 4)
    compiled = tp.compile(mod)
    x = tp.randn(2, 4)
    y0 = compiled(x)

    h = mod.register_forward_hook(lambda m, inp, out: out * 2.0)
    try:
        y1 = compiled(x)
        assert tp.allclose(y1, y0 * 2.0, atol=1e-5, rtol=1e-5)
    finally:
        h.remove()

    y2 = compiled(x)
    assert tp.allclose(y2, y0, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Core Engine (p10/tpx) and Python Bindings
# ---------------------------------------------------------------------------


def test_neg_view_does_not_corrupt_sibling_slice():
    base = tp.tensor([1.0, 2.0, 3.0, 4.0])
    left = base[:2]
    right = base[2:]
    neg_left = left.neg()
    assert tp.equal(neg_left, tp.tensor([-1.0, -2.0]))
    assert tp.equal(right, tp.tensor([3.0, 4.0]))


def test_copy_slices_no_reference_cycle():
    def run():
        x = tp.randn(4, 4, requires_grad=True)
        y = x.clone()
        y[0] = tp.ones(4)
        loss = y.sum()
        loss.backward()
        return weakref.ref(y)

    ref = run()
    gc.collect()
    assert ref() is None


def test_saved_tensors_hooks_enforces_version_check():
    x = tp.tensor([1.0, 2.0, 3.0], requires_grad=True)
    with tp.autograd.graph.save_on_cpu():
        y = x.sigmoid()
        y_view = y.detach()
        y_view.add_(1.0)
        with pytest.raises(RuntimeError):
            y.sum().backward()


def test_tensor_subclass_binary_ops_dispatch_function_hook():
    seen = []

    class SubTensor(tp.Tensor):
        @classmethod
        def __tensorplay_function__(cls, func, types, args=(), kwargs=None):
            seen.append(func.__name__)
            kwargs = kwargs or {}
            unwrapped = [a.as_subclass(tp.Tensor) if isinstance(a, cls) else a for a in args]
            res = func(*unwrapped, **kwargs)
            return res.as_subclass(cls) if isinstance(res, tp.Tensor) else res

    a = tp.tensor([1.0, 2.0]).as_subclass(SubTensor)
    b = tp.tensor([3.0, 4.0]).as_subclass(SubTensor)
    c = a + b
    assert isinstance(c, SubTensor)
    assert tp.allclose(c.as_subclass(tp.Tensor), tp.tensor([4.0, 6.0]))
    assert len(seen) >= 1


def test_autograd_grad_captures_post_hook():
    x = tp.tensor([2.0, 3.0], requires_grad=True)
    x.register_hook(lambda g: g * 10.0)
    y = (x * x).sum()
    (gx,) = tp.autograd.grad(y, (x,))
    assert tp.allclose(gx, tp.tensor([40.0, 60.0]))


def test_complex_conj_view_guards():
    z = tp.complex(tp.tensor([1.0, 2.0]), tp.tensor([3.0, 4.0]))
    zc = z.conj()
    with pytest.raises(RuntimeError):
        tp.view_as_real(zc)


# ---------------------------------------------------------------------------
# 4. CUDA/CPU Allocators, Deterministic Flash Backward, IntMM, and Meta Ops
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_allocator_stats_and_host_cache():
    x = tp.randn(1024, 1024, device="cuda")
    assert tp.cuda.is_initialized()
    stats = tp.cuda.memory_stats()
    assert stats["requested_bytes.all.current"] >= 4 * 1024 * 1024
    for key in (
        "inactive_split_bytes.all.current",
        "inactive_split.all.current",
        "oversize_allocations.current",
        "oversize_segments.current",
    ):
        assert key in stats
    del x

    p = tp.empty((1024, 1024), dtype=tp.float32, pin_memory=True)
    h1 = tp.cuda.host_memory_stats()
    assert h1["allocated_bytes.current"] >= 4 * 1024 * 1024
    del p
    tp.cuda.empty_host_cache()
    h2 = tp.cuda.host_memory_stats()
    assert h2["reserved_bytes.current"] == 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_flash_attention_deterministic_backward():
    tp.use_deterministic_algorithms(True)
    try:
        q0 = tp.randn(2, 4, 128, 64, device="cuda", dtype=tp.float16)
        k0 = tp.randn(2, 4, 128, 64, device="cuda", dtype=tp.float16)
        v0 = tp.randn(2, 4, 128, 64, device="cuda", dtype=tp.float16)
        go = tp.randn(2, 4, 128, 64, device="cuda", dtype=tp.float16)
        ref = None
        for _ in range(3):
            q = q0.clone().requires_grad_(True)
            k = k0.clone().requires_grad_(True)
            v = v0.clone().requires_grad_(True)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out.backward(go)
            tp.cuda.synchronize()
            cur = (q.grad.clone(), k.grad.clone(), v.grad.clone())
            if ref is None:
                ref = cur
            else:
                assert tp.equal(ref[0], cur[0])
                assert tp.equal(ref[1], cur[1])
                assert tp.equal(ref[2], cur[2])
    finally:
        tp.use_deterministic_algorithms(False)


def test_cpu_int_mm_correctness():
    for dt in (tp.int8, tp.uint8):
        lo, hi = (-40, 40) if dt == tp.int8 else (0, 80)
        a = tp.randint(lo, hi, (33, 65), dtype=dt)
        b = tp.randint(-40, 40, (65, 29), dtype=tp.int8)
        got = tp._C._int_mm(a, b)
        exp = tp.matmul(a.to(tp.int32), b.to(tp.int32))
        assert got.dtype == tp.int32
        assert tp.equal(got, exp)


def test_meta_backend_extended_ops():
    C = tp._C
    g = tp.empty((2, 8), device="meta", dtype=tp.float16)
    u = tp.empty((2, 8), device="meta", dtype=tp.float16)
    assert tuple(C.fused_swiglu(g, u).shape) == (2, 8)
    assert tuple(C.silu_and_mul(tp.empty((2, 16), device="meta", dtype=tp.float16)).shape) == (2, 8)
    q = tp.empty((2, 4, 16, 32), device="meta", dtype=tp.float16)
    k = tp.empty((2, 4, 16, 32), device="meta", dtype=tp.float16)
    rq, rk = C.fused_rope(
        q, k, tp.empty((16, 16), device="meta", dtype=tp.float16), tp.empty((16, 16), device="meta", dtype=tp.float16), 0
    )
    assert tuple(rq.shape) == (2, 4, 16, 32) and tuple(rk.shape) == (2, 4, 16, 32)
    assert tuple(C.grouped_mm(tp.empty((12, 8), device="meta"), tp.empty((3, 8, 16), device="meta"), tp.empty((3,), device="meta", dtype=tp.int32)).shape) == (12, 16)
    im = C._int_mm(tp.empty((8, 16), device="meta", dtype=tp.int8), tp.empty((16, 4), device="meta", dtype=tp.int8))
    assert tuple(im.shape) == (8, 4) and im.dtype == tp.int32
    eb = F.embedding_bag(tp.empty((6,), device="meta", dtype=tp.int64), tp.empty((10, 4), device="meta"), tp.empty((2,), device="meta", dtype=tp.int64))
    assert tuple(eb.shape) == (2, 4)
    bm, bi = C.batch_norm_stats(tp.empty((4, 8, 6, 6), device="meta", dtype=tp.float16), 1e-5)
    assert tuple(bm.shape) == (8,) and bm.dtype == tp.float32
    assert tuple(C.roi_align(tp.empty((2, 16, 32, 32), device="meta"), tp.empty((5, 5), device="meta"), 1.0, 7, 7, 2, True).shape) == (5, 16, 7, 7)
    spec = tp.stft(tp.empty((2, 1024), device="meta"), n_fft=256, return_complex=True)
    assert tuple(spec.shape) == (2, 129, 17) and spec.dtype == tp.complex64
    rec = tp.istft(spec, n_fft=256, length=1024)
    assert tuple(rec.shape) == (2, 1024) and rec.dtype == tp.float32
    ms = [tp.empty((4, 4), device="meta"), tp.empty((8,), device="meta")]
    ms2 = [tp.empty((4, 4), device="meta"), tp.empty((8,), device="meta")]
    assert len(tp._foreach_add(ms, 1.0)) == 2
    tp._foreach_add_(ms, ms2, alpha=0.5)
    tp._foreach_zero_(ms)
    assert len(tp._foreach_norm(ms, 2.0)) == 2
    steps = [tp.empty((), device="meta"), tp.empty((), device="meta")]
    C._fused_adamw_(ms, ms2, ms, ms2, [], steps, lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0.01, eps=1e-8, amsgrad=False, maximize=False)


# ---------------------------------------------------------------------------
# 5. Distributed Engine (TCPStore, Gloo, DistEngine)
# ---------------------------------------------------------------------------


def test_tcpstore_thread_reaping_and_ipv6():
    import tensorplay.distributed as dist

    def _threads() -> int:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
        return -1

    base = _threads()
    store = dist.TCPStore("127.0.0.1", 0, 1, True, datetime.timedelta(seconds=5))
    try:
        for i in range(200):
            store.set(f"k{i}", f"v{i}")
            assert store.get(f"k{i}") == f"v{i}".encode()
        assert _threads() - base < 20
    finally:
        store.stop()

    store6 = dist.TCPStore("::1", 0, 1, True, datetime.timedelta(seconds=5))
    try:
        store6.set("ipv6", "ok")
        assert store6.get("ipv6") == b"ok"
    finally:
        store6.stop()


def test_gloo_store_wait_raises_on_timeout():
    import tensorplay.distributed as dist

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    store = dist.TCPStore("127.0.0.1", port, 2, True, datetime.timedelta(milliseconds=200))
    try:
        with pytest.raises(RuntimeError):
            dist.init_process_group(
                backend="gloo",
                store=store,
                rank=0,
                world_size=2,
                timeout=datetime.timedelta(milliseconds=200),
            )
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        store.stop()


def test_dist_engine_isolates_local_param_grads():
    from tensorplay.distributed import autograd as dist_autograd

    tp._C._distributed_autograd._init(0)
    w1 = tp.tensor([2.0, 3.0], requires_grad=True)
    w2 = tp.tensor([4.0, 5.0], requires_grad=True)
    (w2 * 7.0).sum().backward()
    orig_w2_grad = w2.grad.clone()

    with dist_autograd.context() as ctx_id:
        loss = (w1 * w1).sum() + (w2 * 3.0).sum()
        dist_autograd.backward(ctx_id, [loss])
        grads = dist_autograd.get_gradients(ctx_id)
        assert tp.allclose(grads[w1], tp.tensor([4.0, 6.0]))
        assert tp.allclose(grads[w2], tp.tensor([3.0, 3.0]))

    assert w1.grad is None
    assert tp.equal(w2.grad, orig_w2_grad)


# ---------------------------------------------------------------------------
# 6. Foundation Upgrades (cudaMallocAsync, Multi-level Forward AD, SymInt)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_malloc_async_backend_subprocess():
    import os
    import subprocess
    import sys

    script = (
        "import tensorplay as tp; "
        "assert tp.cuda.get_allocator_backend() == 'cudaMallocAsync'; "
        "a = tp.randn(512, 512, device='cuda'); "
        "b = tp.randn(512, 512, device='cuda'); "
        "c = a @ b; "
        "tp.cuda.synchronize(); "
        "assert tp.cuda.memory_allocated() > 0; "
        "del a, b, c; "
        "tp.cuda.empty_cache(); "
        "s = tp.cuda.memory_stats(); "
        "assert 'allocated_bytes.all.current' in s; "
        "print('OK')"
    )
    env = os.environ.copy()
    env["TP_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "OK" in res.stdout


def test_multilevel_and_thread_safe_forward_ad():
    import concurrent.futures
    import threading
    from tensorplay.autograd import forward_ad as fw

    x = tp.tensor([2.0, -1.5], dtype=tp.float64)
    v0 = tp.tensor([1.0, 2.0], dtype=tp.float64)
    v1 = tp.tensor([0.5, -1.0], dtype=tp.float64)
    with fw.dual_level() as l0:
        x0 = fw.make_dual(x, v0, level=l0)
        with fw.dual_level() as l1:
            x01 = fw.make_dual(x0, v1, level=l1)
            y = (x01 * x01 * x01).sin()
            _, dy_l1 = fw.unpack_dual(y, level=l1)
        _, d2y = fw.unpack_dual(dy_l1, level=l0)
    x3 = x ** 3
    want = (6.0 * x * x3.cos() - 9.0 * (x ** 4) * x3.sin()) * v0 * v1
    assert tp.allclose(d2y, want, atol=1e-5, rtol=1e-5)

    barrier = threading.Barrier(4)

    def _worker(i: int):
        barrier.wait()
        t = tp.tensor([float(i + 1)], dtype=tp.float64)
        v = tp.tensor([2.0], dtype=tp.float64)
        with fw.dual_level() as lvl:
            d = fw.make_dual(t, v, level=lvl)
            _, g = fw.unpack_dual((d * d).exp(), level=lvl)
        return g, 2.0 * t * (t * t).exp() * v

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for got, exp in pool.map(_worker, range(4)):
            assert tp.allclose(got, exp, atol=1e-5, rtol=1e-5)


def test_native_tensorimpl_symbolic_shapes():
    b = tp.SymInt.symbolic("b", 3)
    s = tp.SymInt.symbolic("s", 5)
    t = tp._C._empty_symint([b, s, 4], tp.float32, tp.device("meta"))
    assert t._has_symbolic_sizes_strides is True
    assert tp.sym_size(t, 0).guard_int("hardening", 1) == 3
    assert tp.sym_stride(t, 0).guard_int("hardening", 2) == 20
    assert tp.sym_numel(t).guard_int("hardening", 3) == 60
    assert bool(tp.sym_is_contiguous(t)) is True
