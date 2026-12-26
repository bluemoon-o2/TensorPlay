"""Regression tests for complex CPU sum, FP8 KV attention, CUDA SDPA guards, and TCPStore."""

import math
import socket
import struct
import threading
import time

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


# ---------------------------------------------------------------------------
# 1. CPU Complex Sum (ComplexKernels.cpp parallel partial reduction)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [tp.complex64, tp.complex128])
@pytest.mark.parametrize(
    "n",
    [0, 1, 7, 1024, 4095, 4096, 4097, 32767, 32768, 32769, 40000, 65535, 65536, 100000],
)
def test_cpu_complex_sum_exact_across_sizes(dtype, n):
    x = tp.ones((n,), dtype=dtype)
    total = x.sum()
    assert total.dtype == dtype
    got = complex(total.item())
    assert got.real == pytest.approx(float(n), rel=1e-6, abs=1e-3)
    assert got.imag == pytest.approx(0.0, abs=1e-6)

    if n > 0:
        # Also verify non-zero imaginary part and non-uniform real part.
        real = tp.full((n,), 1.5, dtype=tp.float32 if dtype == tp.complex64 else tp.float64)
        imag = tp.full((n,), -2.25, dtype=tp.float32 if dtype == tp.complex64 else tp.float64)
        z = tp.complex(real, imag)
        zt = complex(z.sum().item())
        assert zt.real == pytest.approx(1.5 * n, rel=1e-5, abs=1e-2)
        assert zt.imag == pytest.approx(-2.25 * n, rel=1e-5, abs=1e-2)


@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
@pytest.mark.parametrize("n", [32767, 32768, 32769, 40000, 50000, 65535, 65536])
def test_cpu_real_prod_max_min_sum_no_parallel_slot_collision(dtype, n):
    # Product over a size in (32768, 65536) where chunk < kGrain used to collide
    # on partials[b / kGrain] == partials[0] and silently drop ~half the product.
    base = 1.0001
    xp = tp.full((n,), base, dtype=dtype)
    expected_prod = base ** n
    tol = 2e-2 if dtype == tp.float32 else 1e-8
    assert float(xp.prod().item()) == pytest.approx(expected_prod, rel=tol)

    # Sum and min across the same boundary sizes
    xs = tp.ones((n,), dtype=dtype)
    assert float(xs.sum().item()) == pytest.approx(float(n), rel=1e-5)

    # Max: place the peak in chunk 0 AND in chunk 1 across repeated probes so a
    # slot-0 overwrite race cannot hide behind thread scheduling order.
    for peak_idx in (0, 5, 1024, n // 2 - 1, n // 2, n - 1):
        xm = tp.zeros((n,), dtype=dtype)
        xm[peak_idx] = 12345.0
        assert float(xm.max().item()) == pytest.approx(12345.0)

        xmin = tp.zeros((n,), dtype=dtype)
        xmin[peak_idx] = -12345.0
        assert float(xmin.min().item()) == pytest.approx(-12345.0)

    # NaN propagation in max across both chunks
    for nan_idx in (1024, n // 2 + 16):
        xnan = tp.zeros((n,), dtype=dtype)
        xnan[nan_idx] = float("nan")
        assert math.isnan(float(xnan.max().item()))


@pytest.mark.parametrize("n", [0, 1, 32767, 32768, 32769, 40000, 50000, 65535, 65536])
def test_cpu_nonzero_1d_and_2d_exact_across_grain_boundaries(n):
    # 1D all-ones: must return every index [0..n-1] without dropping chunks.
    x1 = tp.ones((n,), dtype=tp.int64)
    nz1 = x1.nonzero()
    assert tuple(nz1.shape) == (n, 1)
    if n > 0:
        expected_1d = tp.arange(n, dtype=tp.int64).unsqueeze(1)
        assert bool((nz1 == expected_1d).all().item())

    # 1D sparse alternating pattern
    if n >= 2:
        mask = (tp.arange(n, dtype=tp.int64) % 3) != 0
        nz_sparse = mask.nonzero()
        expected_count = n - ((n - 1) // 3 + 1)
        assert tuple(nz_sparse.shape) == (expected_count, 1)
        assert int(nz_sparse[0, 0].item()) == 1
        assert int(nz_sparse[-1, 0].item()) == (n - 1 if (n - 1) % 3 != 0 else n - 2)

    # 2D dense and sparse across grain boundaries
    if n >= 32768:
        cols = 16
        rows = n // cols
        x2 = tp.ones((rows, cols), dtype=tp.float32)
        nz2 = x2.nonzero()
        assert tuple(nz2.shape) == (rows * cols, 2)
        # Verify row-major ordering via linear index r * cols + c
        lin = nz2[:, 0] * cols + nz2[:, 1]
        assert bool((lin == tp.arange(rows * cols, dtype=tp.int64)).all().item())


# ---------------------------------------------------------------------------
# 2. CUDA FP8 KV Attention (empty splits, scale checks, device guard)
# ---------------------------------------------------------------------------


def _fp8_kv_reference(q, k_fp8, v_fp8, k_scale, v_scale, scale):
    qf = q.to(tp.float32)
    kf = k_fp8.to(tp.float32) * k_scale.unsqueeze(-1).unsqueeze(-1)
    vf = v_fp8.to(tp.float32) * v_scale.unsqueeze(-1).unsqueeze(-1)
    # Expand KV heads by group factor (4 query heads per KV head)
    B, Hq, Q, D = qf.shape
    Hkv = kf.shape[1]
    group = Hq // Hkv
    kf_exp = kf.unsqueeze(2).expand(B, Hkv, group, kf.shape[2], D).reshape(B, Hq, kf.shape[2], D)
    vf_exp = vf.unsqueeze(2).expand(B, Hkv, group, vf.shape[2], D).reshape(B, Hq, vf.shape[2], D)
    scores = tp.matmul(qf, kf_exp.transpose(-2, -1)) * scale
    probs = F.softmax(scores, dim=-1)
    return tp.matmul(probs, vf_exp)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("seq", [1, 63, 64, 65, 129, 8192, 8193, 8194])
def test_cuda_fp8_kv_attention_empty_splits_no_nan_and_matches_reference(dtype, seq):
    tp.manual_seed(17)
    B, Hkv, Hq, D = 1, 4, 16, 128
    q = (tp.randn((B, Hq, 1, D), device="cuda:0") * 0.5).to(dtype).contiguous()
    k_f = tp.randn((B, Hkv, seq, D), device="cuda:0") * 0.5
    v_f = tp.randn((B, Hkv, seq, D), device="cuda:0") * 0.5
    k_fp8 = k_f.to(tp.float8_e4m3fn).contiguous()
    v_fp8 = v_f.to(tp.float8_e4m3fn).contiguous()
    k_scale = (tp.rand((B, Hkv), device="cuda:0", dtype=tp.float32) * 0.5 + 0.5).contiguous()
    v_scale = (tp.rand((B, Hkv), device="cuda:0", dtype=tp.float32) * 0.5 + 0.5).contiguous()
    scale = 1.0 / math.sqrt(D)

    out = tp._C._fp8_kv_attention(q, k_fp8, v_fp8, k_scale, v_scale, scale)
    assert tuple(out.shape) == (B, Hq, 1, D)
    assert out.dtype == dtype
    assert bool(tp.isfinite(out).all().item()), f"Non-finite output for seq={seq}, dtype={dtype}"

    ref = _fp8_kv_reference(q, k_fp8, v_fp8, k_scale, v_scale, scale)
    rtol = 3e-2 if dtype == tp.bfloat16 else 1e-2
    atol = 3e-2 if dtype == tp.bfloat16 else 1e-2
    assert tp.allclose(out.to(tp.float32), ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
def test_cuda_fp8_kv_attention_validates_scale_dtype_and_contiguity():
    B, Hkv, Hq, seq, D = 1, 2, 8, 64, 128
    q = tp.randn((B, Hq, 1, D), device="cuda:0", dtype=tp.bfloat16)
    k = tp.randn((B, Hkv, seq, D), device="cuda:0").to(tp.float8_e4m3fn)
    v = tp.randn((B, Hkv, seq, D), device="cuda:0").to(tp.float8_e4m3fn)
    ks_f32 = tp.ones((B, Hkv), device="cuda:0", dtype=tp.float32)
    vs_f32 = tp.ones((B, Hkv), device="cuda:0", dtype=tp.float32)

    # Non-float32 scale must be rejected instead of reinterpreted as float*.
    with pytest.raises(RuntimeError, match="Float32"):
        tp._C._fp8_kv_attention(q, k, v, ks_f32.to(tp.bfloat16), vs_f32, -1.0)
    with pytest.raises(RuntimeError, match="Float32"):
        tp._C._fp8_kv_attention(q, k, v, ks_f32, vs_f32.to(tp.float16), -1.0)

    # Non-contiguous scale must be rejected.
    ks_nc = tp.ones((B, Hkv * 2), device="cuda:0", dtype=tp.float32)[:, ::2]
    vs_nc = tp.ones((B, Hkv * 2), device="cuda:0", dtype=tp.float32)[:, ::2]
    with pytest.raises(RuntimeError, match="contiguous"):
        tp._C._fp8_kv_attention(q, k, v, ks_nc, vs_f32, -1.0)
    with pytest.raises(RuntimeError, match="contiguous"):
        tp._C._fp8_kv_attention(q, k, v, ks_f32, vs_nc, -1.0)


# ---------------------------------------------------------------------------
# 3. CUDA AttentionKernels.cu (rectangular causal backward + softcap V-heads)
# ---------------------------------------------------------------------------


def _sdpa_causal_math_ref(q, k, v):
    # Top-left causal mask: attend when key_pos <= query_pos.
    B, H, Tq, D = q.shape
    Tk = k.shape[2]
    qf, kf, vf = q.to(tp.float32), k.to(tp.float32), v.to(tp.float32)
    scores = tp.matmul(qf, kf.transpose(-2, -1)) / math.sqrt(D)
    q_idx = tp.arange(Tq, device=q.device).unsqueeze(1)
    k_idx = tp.arange(Tk, device=q.device).unsqueeze(0)
    mask = k_idx <= q_idx
    scores = tp.where(mask, scores, tp.full_like(scores, float("-inf")))
    probs = F.softmax(scores, dim=-1)
    return tp.matmul(probs, vf)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("tq,tk,d", [(4, 16, 64), (8, 16, 128), (16, 8, 64)])
def test_cuda_sdpa_with_lse_rectangular_causal_backward(dtype, tq, tk, d):
    tp.manual_seed(21)
    B, H = 2, 4
    q_low = (tp.randn((B, H, tq, d), device="cuda:0") * 0.5).to(dtype).detach().requires_grad_(True)
    k_low = (tp.randn((B, H, tk, d), device="cuda:0") * 0.5).to(dtype).detach().requires_grad_(True)
    v_low = (tp.randn((B, H, tk, d), device="cuda:0") * 0.5).to(dtype).detach().requires_grad_(True)

    q_ref = q_low.detach().to(tp.float32).requires_grad_(True)
    k_ref = k_low.detach().to(tp.float32).requires_grad_(True)
    v_ref = v_low.detach().to(tp.float32).requires_grad_(True)

    dy_low = (tp.randn((B, H, tq, d), device="cuda:0") * 0.5).to(dtype)
    dy_ref = dy_low.to(tp.float32)

    out_ref = _sdpa_causal_math_ref(q_ref, k_ref, v_ref)
    out_ref.backward(dy_ref)

    out_low, _lse = tp._C._scaled_dot_product_attention_with_lse(
        q_low, k_low, v_low, True, 0
    )
    out_low.backward(dy_low)

    rtol = 2e-2 if dtype == tp.float16 else 5e-2
    atol = 2e-2 if dtype == tp.float16 else 6e-2
    assert tp.allclose(out_low.to(tp.float32), out_ref, rtol=rtol, atol=atol)
    assert tp.allclose(q_low.grad.to(tp.float32), q_ref.grad, rtol=rtol, atol=atol)
    assert tp.allclose(k_low.grad.to(tp.float32), k_ref.grad, rtol=rtol, atol=atol)
    assert tp.allclose(v_low.grad.to(tp.float32), v_ref.grad, rtol=rtol, atol=atol)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA device required")
def test_cuda_sdpa_softcap_rejects_mismatched_v_heads():
    q = tp.randn((1, 4, 8, 64), device="cuda:0", dtype=tp.float16)
    k = tp.randn((1, 2, 8, 64), device="cuda:0", dtype=tp.float16)
    v_bad = tp.randn((1, 1, 8, 64), device="cuda:0", dtype=tp.float16)
    with pytest.raises((RuntimeError, ValueError)):
        F.scaled_dot_product_attention(q, k, v_bad, enable_gqa=True, softcap=50.0)

    q2 = tp.randn((1, 2, 8, 64), device="cuda:0", dtype=tp.float16)
    with pytest.raises((RuntimeError, ValueError)):
        F.scaled_dot_product_attention(q2, k, v_bad, enable_gqa=False, softcap=50.0)

    # Valid matching K/V heads with GQA softcap succeeds cleanly.
    v_ok = tp.randn((1, 2, 8, 64), device="cuda:0", dtype=tp.float16)
    out = F.scaled_dot_product_attention(q, k, v_ok, enable_gqa=True, softcap=50.0)
    assert tuple(out.shape) == (1, 4, 8, 64)
    assert bool(tp.isfinite(out).all().item())


# ---------------------------------------------------------------------------
# 4. TCPStore timeout, server mutex non-blocking send, and GIL release
# ---------------------------------------------------------------------------


def test_tcpstore_zero_and_short_timeout_do_not_block_infinitely():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    stop_event = threading.Event()
    accepted = []

    def silent_peer():
        srv.settimeout(0.2)
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
                accepted.append(conn)
            except socket.timeout:
                continue
            except OSError:
                break

    t = threading.Thread(target=silent_peer, daemon=True)
    t.start()
    try:
        # 0ms timeout must fail immediately rather than setting POSIX {0, 0} infinite timeout.
        store_zero = tp._C._distributed.TCPStore("127.0.0.1", port, False, 0)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):
            store_zero.set("k", b"v")
        elapsed_zero = time.monotonic() - t0
        assert elapsed_zero < 0.5, f"0ms timeout blocked for {elapsed_zero:.3f}s"

        # Short positive timeout must also fail promptly against a silent peer.
        store_short = tp._C._distributed.TCPStore("127.0.0.1", port, False, 60)
        t1 = time.monotonic()
        with pytest.raises(RuntimeError):
            store_short.set("k2", b"v2")
        elapsed_short = time.monotonic() - t1
        assert elapsed_short < 0.8, f"60ms timeout blocked for {elapsed_short:.3f}s"
    finally:
        stop_event.set()
        for c in accepted:
            try:
                c.close()
            except OSError:
                pass
        srv.close()
        t.join(timeout=2.0)


def test_tcpstore_stalled_peer_does_not_wedge_server_mutex():
    master = tp._C._distributed.TCPStore("127.0.0.1", 0, True, 2000)
    port = master.port()
    try:
        big_payload = b"X" * (16 * 1024 * 1024)
        master.set("big", big_payload)

        # Open a raw socket with a tiny receive buffer, send Op::CAS (opcode=4)
        # for key "big" (which makes the server send back the 16 MiB current value),
        # and deliberately do NOT read the reply so sendFrame blocks on the socket.
        stalled = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        stalled.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        stalled.connect(("127.0.0.1", port))
        key_bytes = b"big"
        exp_bytes = b"mismatch"
        val_bytes = b"new"
        wire = (
            struct.pack("B", 4)
            + struct.pack("=I", len(key_bytes))
            + key_bytes
            + struct.pack("=I", len(exp_bytes))
            + exp_bytes
            + struct.pack("=I", len(val_bytes))
            + val_bytes
        )
        stalled.sendall(wire)
        time.sleep(0.15)

        # A healthy client must still complete all store ops promptly without timing out.
        healthy = tp._C._distributed.TCPStore("127.0.0.1", port, False, 500)
        t0 = time.monotonic()
        healthy.set("small", b"ok")
        assert healthy.get("small", 500) == b"ok"
        assert healthy.add("counter", 3) == 3
        assert healthy.has("small") is True
        assert healthy.compare_set("small", b"ok", b"ok2") == b"ok2"
        assert healthy.num_keys() >= 3
        assert healthy.delete_key("small") is True
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5, f"Healthy client stalled for {elapsed:.3f}s behind slow peer"
        stalled.close()
    finally:
        master.stop()


def test_tcpstore_bindings_release_gil_during_blocking_ops():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    stop_event = threading.Event()
    conns = []

    def silent_accept():
        srv.settimeout(0.1)
        while not stop_event.is_set():
            try:
                c, _ = srv.accept()
                conns.append(c)
            except socket.timeout:
                continue
            except OSError:
                break

    acc_thread = threading.Thread(target=silent_accept, daemon=True)
    acc_thread.start()
    try:
        store = tp._C._distributed.TCPStore("127.0.0.1", port, False, 250)
        ticks = [0]
        done = threading.Event()

        def blocker():
            try:
                store.set("gil_probe", b"1")
            except RuntimeError:
                pass
            finally:
                done.set()

        bt = threading.Thread(target=blocker)
        bt.start()
        while not done.is_set():
            ticks[0] += 1
            time.sleep(0.005)
        bt.join(timeout=2.0)
        # If the GIL were held during store.set's 250ms socket wait, this loop
        # could not run ~15-40 times concurrently.
        assert ticks[0] >= 5, f"GIL appeared held during blocking store.set (ticks={ticks[0]})"
    finally:
        stop_event.set()
        for c in conns:
            try:
                c.close()
            except OSError:
                pass
        srv.close()
        acc_thread.join(timeout=2.0)
