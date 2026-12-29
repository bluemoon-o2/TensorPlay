# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Layer 0 canonical mega ops, accelerator graphs, and VMM slab fallback."""

from __future__ import annotations

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.accelerator import (
    Graph,
    graph,
    graph_pool_handle,
    is_current_stream_capturing,
    is_graph_supported,
    register_graph_backend,
    unregister_graph_backend,
)
from tensorplay.nn.cache import (
    SlabPagedCache,
    create_paged_cache,
    is_vmm_available,
    register_vmm_backend,
    unregister_vmm_backend,
)
from tensorplay.ops.mega import (
    CANONICAL_BACKENDS,
    CANONICAL_MEGA_OPS,
    deform_conv2d,
    dequantize_nf4,
    detect_backend,
    fp8_mm,
    fused_adamw,
    fused_ce,
    fused_rope,
    grouped_mm,
    has_mega_op,
    is_pinned_host_supported,
    list_mega_ops,
    paged_attention,
    pinned_host_alloc,
    quantize_nf4,
    register_mega_op,
    registered_backends,
    resolve_mega_op,
    rms_norm,
    swiglu,
    unregister_mega_op,
    varlen_flash_attn,
    w4a16_mm,
)


def test_ops_namespace_dual_access():
    # Accessing tp.ops.mega and tp.ops.tp must both work cleanly.
    assert tp.ops.mega.rms_norm is rms_norm
    assert hasattr(tp.ops, "load_library")
    out = tp.ops.tp.add(tp.tensor([1.0, 2.0]), tp.tensor([3.0, 4.0]))
    assert tp.allclose(out, tp.tensor([4.0, 6.0]))


def test_canonical_ops_registered():
    ops_map = list_mega_ops()
    for name in CANONICAL_MEGA_OPS:
        assert has_mega_op(name, "default"), f"missing default for {name}"
        assert name in ops_map
        assert "default" in registered_backends(name)


def test_backend_registration_override_and_priority():
    calls = []

    def fake_npu_rms(x, weight=None, eps=1e-6, *, normalized_shape=None):
        calls.append("npu")
        return x * 2.0

    register_mega_op("rms_norm", "npu", fake_npu_rms, priority=10)
    try:
        assert has_mega_op("rms_norm", "npu")
        assert resolve_mega_op("rms_norm", backend="npu") is fake_npu_rms
        x = tp.ones(2, 4)
        out = rms_norm(x, backend="npu")
        assert calls == ["npu"]
        assert tp.allclose(out, tp.full((2, 4), 2.0))
    finally:
        assert unregister_mega_op("rms_norm", "npu") is True
        assert has_mega_op("rms_norm", "npu") is False


def test_rms_norm_swiglu_rope_cpu():
    x = tp.randn(2, 8)
    w = tp.ones(8)
    y = rms_norm(x, weight=w, eps=1e-6)
    ref = tp.rms_norm(x, (8,), weight=w, eps=1e-6)
    assert tp.allclose(y, ref, atol=1e-5)

    g = tp.randn(2, 8)
    u = tp.randn(2, 8)
    assert tp.allclose(swiglu(g, u), F.silu(g) * u, atol=1e-5)
    assert tp.allclose(swiglu(tp.cat([g, u], dim=-1)), F.silu(g) * u, atol=1e-5)

    q = tp.randn(2, 4, 6, 16)
    k = tp.randn(2, 4, 6, 16)
    cos = tp.ones(6, 8)
    sin = tp.zeros(6, 8)
    qr, kr = fused_rope(q, k, cos, sin)
    assert qr.shape == q.shape and kr.shape == k.shape
    assert tp.allclose(qr, q, atol=1e-5)


def test_paged_and_varlen_attention_cpu():
    # Build a 2-row slab cache and verify paged_attention matches dense SDPA.
    B, H, H_kv, S, D = 2, 4, 2, 6, 8
    block_size = 4
    cache = SlabPagedCache(
        block_size=block_size,
        num_pages=8,
        batch_size=B,
        num_kv_heads=H_kv,
        head_dim=D,
        dtype=tp.float32,
        num_layers=1,
        device="cpu",
    )
    k = tp.randn(B, H_kv, S, D)
    v = tp.randn(B, H_kv, S, D)
    k_full, v_full = cache.update(k, v, layer_idx=0)
    q = tp.randn(B, H, 1, D)
    out_paged = paged_attention(
        q,
        cache.key_pool(0),
        cache.value_pool(0),
        cache.block_table(0),
        cache.seqused_k(0),
    )
    ref = F.scaled_dot_product_attention(
        q,
        k_full.repeat_interleave(H // H_kv, dim=1),
        v_full.repeat_interleave(H // H_kv, dim=1),
        is_causal=False,
    )
    assert tp.allclose(out_paged, ref, atol=1e-5)

    # 3-D decode query shape [B, H, D]
    out_3d = paged_attention(
        q.squeeze(2),
        cache.key_pool(0),
        cache.value_pool(0),
        cache.block_table(0),
        cache.seqused_k(0),
    )
    assert out_3d.shape == (B, H, D)
    assert tp.allclose(out_3d, ref.squeeze(2), atol=1e-5)

    # varlen_flash_attn on packed sequences
    q_pack = tp.randn(5, 2, 8)
    k_pack = tp.randn(5, 2, 8)
    v_pack = tp.randn(5, 2, 8)
    cu = tp.tensor([0, 2, 5], dtype=tp.int32)
    out_varlen = varlen_flash_attn(q_pack, k_pack, v_pack, cu, cu, 3, 3, causal=True)
    assert out_varlen.shape == (5, 2, 8)


def test_grouped_w4a16_fp8_nf4_ce_adamw_deform_cpu():
    # grouped_mm
    inp = tp.randn(5, 4)
    w = tp.randn(2, 4, 6)
    offs = tp.tensor([2, 5], dtype=tp.int32)
    gm = grouped_mm(inp, w, offs)
    expected = tp.cat([inp[:2] @ w[0], inp[2:5] @ w[1]], dim=0)
    assert tp.allclose(gm, expected, atol=1e-5)

    # w4a16_mm with packed uint8 (2 nibbles/byte)
    x = tp.randn(3, 16)
    raw = tp.randint(0, 16, (8, 16), dtype=tp.uint8)
    packed = raw[:, 0::2] | (raw[:, 1::2] << 4)
    scales = tp.full((8, 2), 0.25, dtype=tp.float32)
    out_w4 = w4a16_mm(x, packed, scales, group_size=8)
    w_ref = (raw.float() - 8.0) * 0.25
    assert tp.allclose(out_w4, F.linear(x, w_ref), atol=1e-4)

    # fp8_mm portable path
    a = tp.randn(4, 8)
    b = tp.randn(8, 6)
    sa = tp.tensor(0.5)
    sb = tp.tensor(0.25)
    out_fp8 = fp8_mm(a, b, sa, sb, out_dtype=tp.float32)
    assert tp.allclose(out_fp8, (a * 0.5) @ (b * 0.25), atol=1e-4)

    # NF4 quantize + dequantize roundtrip
    w_dense = tp.randn(16, 128)
    state = quantize_nf4(w_dense, block_size=64, scaler_block_size=2, double_quant=True)
    w_rec = dequantize_nf4(state, dtype=tp.float32)
    assert w_rec.shape == w_dense.shape
    assert float((w_dense - w_rec).abs().mean().item()) < 0.25

    # fused_ce (both logits and linear_weight paths)
    hidden = tp.randn(4, 8)
    lm_w = tp.randn(12, 8)
    targets = tp.tensor([0, 3, 7, 11], dtype=tp.int64)
    loss1 = fused_ce(hidden, targets, linear_weight=lm_w)
    loss2 = fused_ce(F.linear(hidden, lm_w), targets)
    assert tp.allclose(loss1, loss2, atol=1e-5)

    # fused_adamw
    p = tp.ones(4, 4)
    g = tp.full((4, 4), 0.5)
    m = tp.zeros(4, 4)
    v = tp.zeros(4, 4)
    step = tp.zeros((), dtype=tp.float32)
    fused_adamw([p], [g], [m], [v], [step], lr=0.1)
    assert float(step.item()) == 1.0
    assert float(p.mean().item()) < 1.0

    # deform_conv2d
    img = tp.randn(1, 3, 6, 6)
    offset = tp.zeros(1, 2 * 3 * 3, 4, 4)
    kern = tp.randn(4, 3, 3, 3)
    d_out = deform_conv2d(img, offset, kern)
    assert d_out.shape == (1, 4, 4, 4)


def test_pinned_host_alloc_zero_torch():
    buf = pinned_host_alloc((4, 8), dtype=tp.float32)
    assert buf.device.type == "cpu"
    assert tuple(buf.shape) == (4, 8)
    assert buf.dtype == tp.float32
    flat = pinned_host_alloc(64, dtype=tp.uint8)
    assert tuple(flat.shape) == (64,)
    assert isinstance(is_pinned_host_supported(), bool)
    assert detect_backend("cpu") == "cpu"


def test_accelerator_graph_backend_registration():
    events = []

    class FakeBackendGraph:
        def __init__(self):
            self.pool_id = 42

        def capture_begin(self, pool=None, capture_error_mode="global", stream=None):
            events.append(("begin", pool, capture_error_mode))

        def capture_end(self):
            events.append(("end",))

        def replay(self):
            events.append(("replay",))

    register_graph_backend(
        "fakeacc",
        FakeBackendGraph,
        pool_handle_fn=lambda: 99,
        is_capturing_fn=lambda: False,
    )
    try:
        assert is_graph_supported("fakeacc") is True
        assert is_graph_supported("cpu") is False
        assert graph_pool_handle("fakeacc") == 99
        assert is_current_stream_capturing("fakeacc") is False

        g = Graph(device="fakeacc")
        with graph(g, pool=99):
            pass
        g.replay()
        assert events == [("begin", 99, "global"), ("end",), ("replay",)]
    finally:
        assert unregister_graph_backend("fakeacc") is True


def test_slab_paged_cache_cow_suspend_resume_and_factory():
    assert is_vmm_available("cpu") is False
    cache = create_paged_cache(
        block_size=4,
        num_pages=16,
        batch_size=2,
        num_kv_heads=2,
        head_dim=4,
        dtype=tp.float32,
        num_layers=1,
        device="cpu",
        prefer_vmm=True,
    )
    assert isinstance(cache, SlabPagedCache)

    k0 = tp.arange(1 * 2 * 3 * 4, dtype=tp.float32).reshape(1, 2, 3, 4)
    v0 = k0 + 100.0
    cache.append(k0, v0, layer_idx=0, rows=[0])
    assert cache.get_seq_length(0, row=0) == 3

    # Fork row 0 -> row 1 and verify CoW preserves row 0 when row 1 writes.
    cache.fork_row(0, 1, layer_idx=0)
    assert cache.get_seq_length(0, row=1) == 3
    k_extra = tp.full((1, 2, 2, 4), 999.0, dtype=tp.float32)
    cache.append(k_extra, k_extra, layer_idx=0, rows=[1])
    assert cache.get_seq_length(0, row=0) == 3
    assert cache.get_seq_length(0, row=1) == 5

    # Suspend & resume roundtrip preserves stored values.
    before_k = cache.key_pool(0).clone()
    freed = cache.suspend()
    assert freed > 0
    assert cache.is_suspended is True
    assert cache.mapped_bytes == 0
    cache.resume()
    assert cache.is_suspended is False
    assert tp.allclose(cache.key_pool(0)[cache.block_table(0)[0, 0]], before_k[cache.block_table(0)[0, 0]])

    # Optional VMM backend hook registration
    register_vmm_backend("fakevmm", lambda dev: True)
    try:
        assert is_vmm_available("fakevmm") is True
    finally:
        assert unregister_vmm_backend("fakevmm") is True


def test_all_twelve_backends_mega_ops_and_serve_auto():
    from tensorplay.serve import resolve_serve_backend

    expected_12 = {
        "cpu",
        "cuda",
        "rocm",
        "metax",
        "corex",
        "dcu",
        "vulkan",
        "mps",
        "mlu",
        "npu",
        "musa",
        "gcu",
    }
    assert len(CANONICAL_BACKENDS) == 12
    assert set(CANONICAL_BACKENDS) == expected_12

    # Verify alias normalization for CoreX and other accelerator names.
    assert detect_backend("corex") == "corex"
    assert detect_backend("corex:0") == "corex"
    assert detect_backend("iluvatar") == "corex"
    assert detect_backend("ix") == "corex"
    assert detect_backend("maca") == "metax"
    assert detect_backend("ascend") == "npu"
    assert detect_backend("cambricon") == "mlu"
    assert detect_backend("enflame") == "gcu"

    # Every one of the 12 backends supports mega op registration, dispatch, and
    # GraphRuntime backend="auto" resolution cleanly.
    x = tp.ones(2, 4)
    for idx, backend in enumerate(CANONICAL_BACKENDS):
        scale = float(idx + 2)
        seen: list[str] = []

        def _impl(inp, weight=None, eps=1e-6, *, normalized_shape=None, _b=backend, _s=scale):
            del weight, eps, normalized_shape
            seen.append(_b)
            return inp * _s

        register_mega_op("rms_norm", backend, _impl, priority=100)
        try:
            assert has_mega_op("rms_norm", backend)
            assert resolve_mega_op("rms_norm", backend=backend) is _impl
            out = rms_norm(x, backend=backend)
            assert seen == [backend]
            assert tp.allclose(out, tp.full((2, 4), scale))
        finally:
            assert unregister_mega_op("rms_norm", backend) is True

        reg = resolve_serve_backend("auto", device=backend)
        assert reg.name in ("tensorrt", "npu", "musa", "magicmind", "mlu", "gcu", "stax", "eager")
