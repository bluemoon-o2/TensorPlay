"""End-to-end pytest acceptance suite for the Hygon DCU (DTK/HIP) backend.

Skipped automatically on non-DCU builds or hosts without a live DCU device.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F

pytestmark = pytest.mark.skipif(
    not (hasattr(tp, "dcu") and tp.dcu.is_available()),
    reason="requires a TensorPlay build with USE_DCU=ON and a live Hygon DCU device",
)


def _max_rel_err(got: np.ndarray, want: np.ndarray) -> float:
    got64 = np.asarray(got, dtype=np.float64)
    want64 = np.asarray(want, dtype=np.float64)
    scale = max(float(np.max(np.abs(want64))), 1e-6)
    return float(np.max(np.abs(got64 - want64)) / scale)


def test_dcu_version_and_device_properties():
    assert tp.version.dcu is not None
    assert tp.version.hip is not None
    assert tp.dcu.device_count() >= 1
    assert tp.dcu.dtk_version() == tp.version.dcu

    props = tp.dcu.get_device_properties(0)
    assert props.name
    assert hasattr(props, "gcnArchName")
    assert props.gcnArchName.startswith("gfx")
    assert tp.dcu.gcn_arch(0) == props.gcnArchName


def test_dcu_alias_and_cuda_interoperability():
    dev_dcu = tp.device("dcu:0")
    dev_cuda = tp.device("cuda:0")
    assert dev_dcu == dev_cuda

    x = tp.arange(32, dtype=tp.float32, device="dcu")
    y = tp.ones(32, dtype=tp.float32, device="cuda")
    assert x.is_cuda
    assert y.is_cuda
    z = x * 2.0 + y
    assert np.allclose(z.cpu().numpy(), np.arange(32, dtype=np.float32) * 2.0 + 1.0)


def test_dcu_wave64_reductions_and_selection():
    rng = np.random.RandomState(11)
    x_np = rng.randn(32, 300).astype(np.float32)
    x = tp.tensor(x_np, device="dcu")

    sm = tp.softmax(x, dim=-1).cpu().numpy()
    shifted = x_np.astype(np.float64) - x_np.astype(np.float64).max(axis=-1, keepdims=True)
    want_sm = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    assert _max_rel_err(sm, want_sm) < 1e-6

    vals, _ = tp.topk(x, k=19, dim=-1)
    want_tk = np.sort(x_np, axis=-1)[:, -19:][:, ::-1]
    assert np.allclose(vals.cpu().numpy(), want_tk, atol=0.0)

    mask = (rng.rand(8192) > 0.4).astype(np.int32)
    assert int(tp.count_nonzero(tp.tensor(mask, device="dcu")).item()) == int(np.count_nonzero(mask))


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("hq,hkv,d", [(8, 8, 64), (16, 4, 64), (4, 4, 128)])
def test_dcu_flash_sdpa_mha_and_gqa_fwd_bwd(dtype, causal, hq, hkv, d):
    rng = np.random.RandomState(23)
    b, seq = 2, 96
    q_np = (rng.randn(b, hq, seq, d) * 0.2).astype(np.float32)
    k_np = (rng.randn(b, hkv, seq, d) * 0.2).astype(np.float32)
    v_np = (rng.randn(b, hkv, seq, d) * 0.2).astype(np.float32)

    q = tp.tensor(q_np, device="dcu", dtype=dtype, requires_grad=True)
    k = tp.tensor(k_np, device="dcu", dtype=dtype, requires_grad=True)
    v = tp.tensor(v_np, device="dcu", dtype=dtype, requires_grad=True)
    out = F.scaled_dot_product_attention(
        q, k, v, is_causal=causal, enable_gqa=(hq != hkv)
    )
    dq, dk, dv = tp.autograd.grad(out.sum(), [q, k, v])

    qr = tp.tensor(q_np.astype(np.float64), device="cpu", dtype=tp.float64, requires_grad=True)
    kr = tp.tensor(k_np.astype(np.float64), device="cpu", dtype=tp.float64, requires_grad=True)
    vr = tp.tensor(v_np.astype(np.float64), device="cpu", dtype=tp.float64, requires_grad=True)
    out_r = F.scaled_dot_product_attention(
        qr, kr, vr, is_causal=causal, enable_gqa=(hq != hkv), backend="math"
    )
    dqr, dkr, dvr = tp.autograd.grad(out_r.sum(), [qr, kr, vr])

    fwd_tol = 2.5e-3 if dtype == tp.float16 else 1.5e-2
    bwd_tol = 1.5e-2 if dtype == tp.float16 else 3.5e-2
    assert _max_rel_err(out.detach().cpu().float().numpy(), out_r.detach().numpy()) < fwd_tol
    assert _max_rel_err(dq.cpu().float().numpy(), dqr.numpy()) < bwd_tol
    assert _max_rel_err(dk.cpu().float().numpy(), dkr.numpy()) < bwd_tol
    assert _max_rel_err(dv.cpu().float().numpy(), dvr.numpy()) < bwd_tol


@pytest.mark.parametrize("out_dtype", [tp.float32, tp.bfloat16, tp.float16])
def test_dcu_fp8_scaled_mm_modes(out_dtype):
    rng = np.random.RandomState(31)
    M, K, N = 128, 256, 128
    a_np = (rng.randn(M, K) * 0.5).astype(np.float32)
    b_np = (rng.randn(K, N) * 0.5).astype(np.float32)
    a = tp.tensor(a_np, device="dcu").to(tp.float8_e4m3fn)
    b = tp.tensor(b_np, device="dcu").to(tp.float8_e4m3fn).t().contiguous().t()

    # TensorWise
    sa = tp.tensor([1.2], device="dcu", dtype=tp.float32)
    sb = tp.tensor([0.8], device="dcu", dtype=tp.float32)
    got = tp._scaled_mm(a, b, sa, sb, out_dtype=out_dtype)
    want = (a.cpu().float().numpy() * 1.2) @ (b.cpu().float().numpy() * 0.8)
    assert got.dtype == out_dtype
    assert _max_rel_err(got.cpu().float().numpy(), want) < 2.5e-2

    # RowWise
    sa_r = tp.tensor((rng.rand(M, 1) + 0.5).astype(np.float32), device="dcu")
    sb_r = tp.tensor((rng.rand(1, N) + 0.5).astype(np.float32), device="dcu")
    got_r = tp._scaled_mm(a, b, sa_r, sb_r, out_dtype=out_dtype)
    want_r = (a.cpu().float().numpy() * sa_r.cpu().numpy()) @ (b.cpu().float().numpy() * sb_r.cpu().numpy())
    assert _max_rel_err(got_r.cpu().float().numpy(), want_r) < 2.5e-2

    # BlockWise 1x128 x 128x128
    sa_b = tp.tensor((rng.rand(M, K // 128) + 0.5).astype(np.float32), device="dcu")
    sb_b = tp.tensor((rng.rand(K // 128, N // 128) + 0.5).astype(np.float32), device="dcu")
    got_b = tp._scaled_mm(a, b, sa_b, sb_b, out_dtype=out_dtype)
    saf = np.repeat(sa_b.cpu().numpy(), 128, axis=1)
    sbf = np.repeat(np.repeat(sb_b.cpu().numpy(), 128, axis=0), 128, axis=1)
    want_b = (a.cpu().float().numpy() * saf) @ (b.cpu().float().numpy() * sbf)
    assert _max_rel_err(got_b.cpu().float().numpy(), want_b) < 2.5e-2


def test_dcu_vmm_arena_and_memory_stats():
    probe = tp.dcu.VMMArena(0, 4)
    chunk = probe.chunk_size
    del probe
    assert chunk >= 4096

    arena = tp.dcu.VMMArena(0, 6 * chunk)
    try:
        reg = arena.add_region("weights", 4 * chunk)
        reg.map()
        assert reg.info.fully_mapped
        src = tp.arange(16, dtype=tp.float32).reshape(4, 4)
        view = reg.tensor((4, 4), tp.float32)
        view.copy_(src)
        assert tp.equal(view.cpu(), src)

        reg.unmap(chunk, chunk)
        assert not reg.is_mapped(chunk, chunk)
        assert reg.is_mapped(0, chunk)
    finally:
        arena.unmap_all()

    buf = tp.empty((1024, 1024), dtype=tp.float32, device="dcu")
    assert tp.dcu.memory_allocated(0) >= buf.numel() * 4
    del buf
    tp.dcu.empty_cache()


def test_dcu_graph_capture_replay_and_rng():
    w = tp.randn(64, 64, device="dcu")
    static_x = tp.randn(64, 64, device="dcu")
    graph = tp.dcu.DCUGraph()
    with tp.dcu.graph(graph):
        static_y = (static_x @ w).relu()

    for _ in range(3):
        a = tp.randn(64, 64, device="dcu")
        static_x.copy_(a)
        graph.replay()
        tp.dcu.synchronize()
        assert tp.allclose(static_y, (a @ w).relu(), atol=1e-4, rtol=1e-4)

    g_rng = tp.dcu.DCUGraph()
    with tp.dcu.graph(g_rng):
        out = tp.randn(128, device="dcu")
    g_rng.replay()
    tp.dcu.synchronize()
    first = out.cpu().numpy().copy()
    g_rng.replay()
    tp.dcu.synchronize()
    second = out.cpu().numpy().copy()
    assert not np.allclose(first, second)


def test_dcu_amp_and_fused_adamw_training_step():
    tp.manual_seed(17)
    w1 = (tp.randn(64, 128, device="dcu") * 0.05).requires_grad_(True)
    w2 = (tp.randn(128, 64, device="dcu") * 0.05).requires_grad_(True)
    x = tp.randn(16, 64, device="dcu")
    y = tp.randn(16, 64, device="dcu")
    opt = tp.optim.AdamW([w1, w2], lr=5e-2, fused=True)
    losses = []
    for _ in range(5):
        opt.zero_grad()
        with tp.amp.autocast(device_type="cuda", dtype=tp.bfloat16):
            loss = ((F.silu(x @ w1) @ w2 - y) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert all(math.isfinite(v) for v in losses)
    assert losses[-1] < losses[0] * 0.65


def test_dcu_profiler_device_trace(tmp_path: Path):
    from tensorplay.profiler import ProfilerActivity, profile

    x = tp.randn(128, 128, device="dcu")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with tp.profiler.record_function("dcu_unit_trace"):
            y = (x @ x).relu().sum()
            tp.dcu.synchronize()
    _ = float(y.item())
    assert len(prof.key_averages()) > 0
    trace_file = tmp_path / "trace.json"
    prof.export_chrome_trace(str(trace_file))
    payload = json.loads(trace_file.read_text(encoding="utf-8"))
    assert len(payload.get("traceEvents", [])) > 0


def test_dcu_stax_target_detection_and_compile():
    from tensorplay.compiler.backends.stax.target_registry import detect_active_target

    active = detect_active_target()
    assert active.name.startswith("hcu-")
    assert active.topology.warp_size == 64

    def fn(x, bias):
        return (x * 1.25 + bias).silu().sum(dim=-1)

    compiled = tp.compile(fn, backend="stax", dynamic=True)
    for rows, cols in ((16, 128), (29, 192)):
        x = tp.randn(rows, cols, device="dcu", dtype=tp.float32)
        bias = tp.randn(1, cols, device="dcu", dtype=tp.float32)
        assert tp.allclose(compiled(x, bias), fn(x, bias), atol=1e-4, rtol=1e-4)

    # HIP Graph Trees via mode="reduce-overhead"
    def pw(a, b):
        return (a + b).relu() * 2.0

    c_ro = tp.compile(pw, backend="stax", mode="reduce-overhead")
    a1 = tp.randn(256, 128, device="dcu", dtype=tp.float32)
    b1 = tp.randn(256, 128, device="dcu", dtype=tp.float32)
    _ = c_ro(a1, b1)
    a2 = tp.randn(256, 128, device="dcu", dtype=tp.float32)
    assert tp.allclose(c_ro(a2, b1), pw(a2, b1), atol=1e-5, rtol=1e-5)


def test_dcu_stax_fullgraph_decoder_and_megakernel():
    H, I = 1024, 3072
    x1 = tp.randn(1, H, device="dcu", dtype=tp.bfloat16)
    rw = tp.randn(H, device="dcu", dtype=tp.bfloat16) * 0.1 + 1.0
    w_gu = tp.randn(2 * I, H, device="dcu", dtype=tp.bfloat16) * 0.02
    w_dn = tp.randn(H, I, device="dcu", dtype=tp.bfloat16) * 0.02

    def decode_swiglu(x, r, gu, dn):
        xf = x.float()
        xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(tp.bfloat16) * r
        h = F.linear(xn, gu)
        g, u = h.chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, dn)

    c_mega = tp.compile(
        decode_swiglu,
        backend="stax",
        options={"stax.megakernel": True, "stax.cudagraphs": True},
        strict_native=True,
    )
    with tp.inference_mode():
        ref = decode_swiglu(x1, rw, w_gu, w_dn)
        out1 = c_mega(x1, rw, w_gu, w_dn)
        out2 = c_mega(x1, rw, w_gu, w_dn)
        tp.dcu.synchronize()
    assert _max_rel_err(out1.cpu().float().numpy(), ref.cpu().float().numpy()) < 2e-2
    assert tp.allclose(out1, out2)

    # Fullgraph BF16 LLM decoder layer (GQA + RMSNorm + RoPE + SwiGLU, 0 graph breaks)
    B, S, Hd, Hq, Hkv, D, Id = 2, 64, 512, 8, 2, 64, 1024
    xd = tp.randn(B, S, Hd, device="dcu", dtype=tp.bfloat16)
    n1 = tp.ones(Hd, device="dcu", dtype=tp.bfloat16)
    n2 = tp.ones(Hd, device="dcu", dtype=tp.bfloat16)
    wq = tp.randn(Hq * D, Hd, device="dcu", dtype=tp.bfloat16) * 0.02
    wk = tp.randn(Hkv * D, Hd, device="dcu", dtype=tp.bfloat16) * 0.02
    wv = tp.randn(Hkv * D, Hd, device="dcu", dtype=tp.bfloat16) * 0.02
    wo = tp.randn(Hd, Hq * D, device="dcu", dtype=tp.bfloat16) * 0.02
    wgu = tp.randn(2 * Id, Hd, device="dcu", dtype=tp.bfloat16) * 0.02
    wdn = tp.randn(Hd, Id, device="dcu", dtype=tp.bfloat16) * 0.02
    th = tp.randn(1, 1, S, D // 2, device="dcu", dtype=tp.bfloat16)
    cos, sin = tp.cos(th), tp.sin(th)

    def decoder_layer(x):
        h = F.rms_norm(x, (Hd,), n1, 1e-6)
        q = F.linear(h, wq).view(B, S, Hq, D).transpose(1, 2)
        k = F.linear(h, wk).view(B, S, Hkv, D).transpose(1, 2)
        v = F.linear(h, wv).view(B, S, Hkv, D).transpose(1, 2)
        half = D // 2
        q = tp.cat([q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin], dim=-1)
        k = tp.cat([k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin], dim=-1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + F.linear(attn.transpose(1, 2).contiguous().view(B, S, Hq * D), wo)
        h2 = F.rms_norm(x, (Hd,), n2, 1e-6)
        gu = F.linear(h2, wgu)
        g, u = gu.chunk(2, dim=-1)
        return x + F.linear(F.silu(g) * u, wdn)

    with tp.inference_mode():
        ref_d = decoder_layer(xd)
        c_dec = tp.compile(decoder_layer, backend="stax", fullgraph=True)
        got_d = c_dec(xd)
        tp.dcu.synchronize()
    assert _max_rel_err(got_d.cpu().float().numpy(), ref_d.cpu().float().numpy()) < 2.5e-2
