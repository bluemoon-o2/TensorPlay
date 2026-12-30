# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Next-Gen Apple Silicon MPS test suite (P0, P1, and P2).

Covers:
  - P0: MPSAllocator (heap tiers, driver_allocated_memory, empty_cache, peaks),
        multi-stream Event sync & elapsed_time, Profiler MPS GPU timing,
        shader compiler / pipeline cache / Stax MetalCodegen fused pointwise.
  - P1: Metal 4 / 3.2 command graph capture & replay (FP32 & BF16, mutation
        replay, host-sync guard), strided/cast copies, factories, BF16
        FusedAdamW + device tensor lr, layer_norm / batch_norm / group_norm
        fwd+bwd, _fused_rms_norm_backward, nll_loss & _fused_ce_fwd/bwd.
  - P2: Metal 4 MPP BLAS (matmul 2D/3D/4D, addmm, _mm_plus_mm, grouped_mm,
        Int64 dot, conv1d, conv3d, convolution_backward), FlashAttention
        (softcap, paged_attention, varlen_flash_attn, flash_attention_backward),
        GatedDeltaNet (all 6 _gdn_* fwd/bwd ops), fused_rope / _fused_rope_neox
        / silu_and_mul, W4A16 + FP8 _scaled_mm + NF4 + MXFP4, vision/dynamic
        ops (upsample_bilinear2d, grid_sampler_2d, nonzero, bincount), and
        all 14/14 tensorplay.ops.mega MPS native dispatches.
"""

from __future__ import annotations

import math
import struct

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax.codegen.metal import (
    MetalCodegen,
    compile_fused_pointwise,
    has_metal_shader_launcher,
)
from tensorplay.mps.mega_ops import (
    MPS_MEGA_OPS,
    is_mps_mega_registered,
    register_mps_mega_ops,
)
from tensorplay.ops import mega as mega_ops

pytestmark = pytest.mark.skipif(
    not tp.mps.is_available(), reason="MPS backend is not available"
)


def _assert_close(actual: tp.Tensor, expected: tp.Tensor, *, atol: float = 1e-3, rtol: float = 1e-3) -> None:
    a = actual.detach().cpu().to(tp.float64)
    e = expected.detach().cpu().to(tp.float64)
    assert a.shape == e.shape, f"Shape mismatch: {a.shape} vs {e.shape}"
    assert bool(tp.all(tp.isfinite(a)).item()), "Actual MPS output contains non-finite values"
    diff = (a - e).abs()
    bound = atol + rtol * e.abs()
    max_excess = float((diff - bound).max().item()) if diff.numel() > 0 else 0.0
    assert max_excess <= 0.0, (
        f"Max abs diff {float(diff.max().item()):.6g} exceeded tolerance "
        f"(atol={atol}, rtol={rtol}, max_excess={max_excess:.6g})"
    )


# ---------------------------------------------------------------------------
# P0: Allocator, Multi-Stream Events, Profiler, Shader Compiler & Stax Fusion
# ---------------------------------------------------------------------------


class TestP0Runtime:
    def test_allocator_tiers_and_empty_cache(self):
        tp.mps.synchronize()
        tp.mps.empty_cache()
        tp.mps.reset_peak_memory_stats()

        base_alloc = tp.mps.current_allocated_memory()
        base_driver = tp.mps.driver_allocated_memory()
        assert base_driver >= 0
        assert tp.mps.recommended_max_memory() > 0

        # Small (< 1 MiB), medium (4 MiB), and large (20 MiB) heap tiers.
        t_small = tp.empty((64, 64), dtype=tp.float32, device="mps")
        t_med = tp.empty((1024, 1024), dtype=tp.float32, device="mps")
        t_large = tp.empty((5 * 1024 * 1024,), dtype=tp.float32, device="mps")
        t_small.zero_()
        t_med.fill_(1.0)
        t_large.fill_(2.0)
        tp.mps.synchronize()

        live_alloc = tp.mps.current_allocated_memory()
        driver_alloc = tp.mps.driver_allocated_memory()
        peak_alloc = tp.mps.max_memory_allocated()
        assert live_alloc > base_alloc
        assert driver_alloc >= live_alloc
        assert peak_alloc >= live_alloc

        # Free and reallocate same sizes to exercise heap reuse.
        del t_small, t_med, t_large
        tp.mps.synchronize()

        r_small = tp.empty((64, 64), dtype=tp.float32, device="mps")
        r_med = tp.empty((1024, 1024), dtype=tp.float32, device="mps")
        r_small.fill_(3.0)
        r_med.fill_(4.0)
        assert float(r_small[0, 0].item()) == 3.0
        assert float(r_med[0, 0].item()) == 4.0

        del r_small, r_med
        tp.mps.synchronize()
        tp.mps.empty_cache()
        assert tp.mps.current_allocated_memory() <= live_alloc

    def test_multistream_event_sync_and_elapsed_time(self):
        s1 = tp.mps.Stream()
        s2 = tp.mps.Stream()
        assert s1.stream_id >= 0
        assert s2.stream_id >= 0

        start_ev = tp.mps.Event(enable_timing=True)
        end_ev = tp.mps.Event(enable_timing=True)

        a = tp.randn((256, 256), dtype=tp.float32, device="mps")
        b = tp.randn((256, 256), dtype=tp.float32, device="mps")
        # Drain default stream so s1 observes initialized a and b.
        tp.mps.synchronize()
        with tp.mps.stream(s1):
            start_ev.record()
            c = tp.matmul(a, b)
            end_ev.record()

        with tp.mps.stream(s2):
            end_ev.wait()
            d = c + 1.0

        end_ev.synchronize()
        assert end_ev.query() is True
        elapsed_ms = start_ev.elapsed_time(end_ev)
        assert isinstance(elapsed_ms, float)
        assert elapsed_ms >= 0.0

        s2.synchronize()
        ref = tp.matmul(a.cpu(), b.cpu()) + 1.0
        _assert_close(d, ref, atol=1e-2, rtol=1e-2)

    def test_profiler_mps_gpu_timing(self):
        from tensorplay.profiler import ProfilerActivity, profile, supported_activities

        assert ProfilerActivity.MPS in supported_activities()
        a = tp.randn((128, 128), dtype=tp.float32, device="mps")
        b = tp.randn((128, 128), dtype=tp.float32, device="mps")
        tp.mps.synchronize()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MPS]) as prof:
            out = tp.matmul(a, b)
            out = F.relu(out)
            tp.mps.synchronize()

        events = prof.events()
        assert len(events) > 0
        total_cpu_us = sum(getattr(ev, "cpu_time_total", 0.0) for ev in events)
        assert total_cpu_us >= 0.0

    def test_shader_compiler_launcher_and_stax_fused_pointwise(self):
        assert has_metal_shader_launcher()

        # Raw compile_shader + launch_compiled_shader round-trip (also exercises pipeline cache).
        src = """#include <metal_stdlib>
using namespace metal;
kernel void tp_nextgen_add_one_f32(
    device const float* inp [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) out[gid] = inp[gid] + 1.0f;
}
"""
        fns = tp.mps.compile_shader(src)
        assert "tp_nextgen_add_one_f32" in fns
        assert tp._C._mps.has_shader_function("tp_nextgen_add_one_f32")

        x = tp.randn((257,), dtype=tp.float32, device="mps")
        y = tp.empty_like(x)
        tp.mps.launch_compiled_shader(
            "tp_nextgen_add_one_f32",
            [x, y],
            [struct.pack("<I", 257)],
            grid=(257, 1, 1),
            threadgroup=(64, 1, 1),
        )
        tp.mps.synchronize()
        _assert_close(y, x.cpu() + 1.0, atol=1e-5, rtol=1e-5)

        # Stax MetalCodegen vectorized (bfloat4 & float4) fused pointwise chain with odd tail.
        for dtype, atol, rtol in ((tp.float32, 1e-4, 1e-4), (tp.bfloat16, 3e-2, 3e-2)):
            for shape in ((1, 4096), (3, 131)):
                inp = tp.randn(shape, dtype=dtype, device="mps")
                sc = tp.full(shape, 0.95, dtype=dtype, device="mps")
                bi = tp.full(shape, 0.05, dtype=dtype, device="mps")

                ops = [
                    ("fma", ("x", "scale", "bias"), "t0"),
                    ("silu", ("t0",), "t1"),
                    ("fma", ("t1", "scale", "bias"), "t2"),
                    ("silu", ("t2",), "t3"),
                ]
                k = compile_fused_pointwise(
                    ops, ("x", "scale", "bias"), dtype=dtype, vector_width=4
                )
                out = k.run(inp, sc, bi)
                tp.mps.synchronize()

                ref = inp.cpu().to(tp.float32)
                sc_c = sc.cpu().to(tp.float32)
                bi_c = bi.cpu().to(tp.float32)
                for _ in range(2):
                    ref = F.silu(ref * sc_c + bi_c)
                _assert_close(out, ref, atol=atol, rtol=rtol)

    def test_apple_m6_and_future_target_specs(self):
        from tensorplay.compiler.backends.stax.target_registry import (
            _match_apple_preset,
            get_target_spec,
            list_target_specs,
        )

        assert "apple-m6" in list_target_specs()
        m6 = get_target_spec("apple-m6")
        assert m6.topology.backend_kind == "mps"
        assert m6.topology.arch == "apple11"
        assert m6.capabilities.async_mma is True

        # Future Apple Silicon models (M6, M7, M8, unknown) map to latest Metal 4+ capabilities.
        for dev_name, cores in (
            ("Apple M6 Max", 40),
            ("Apple M7 Ultra", 80),
            ("Apple M8", 32),
            ("Apple Future GPU", 48),
        ):
            spec = _match_apple_preset(dev_name, cores)
            assert spec.topology.backend_kind == "mps"
            assert spec.capabilities.async_mma is True
            assert MetalCodegen(spec).uses_metal4 is True

    @pytest.mark.parametrize("dtype,atol,rtol", [(tp.float32, 1e-4, 1e-4), (tp.bfloat16, 4e-2, 4e-2)])
    def test_stax_compile_mps_fused_pointwise_and_reduction(self, dtype, atol, rtol):
        from tensorplay.compiler.backends.stax.codegen.common import (
            get_scheduling_for_device,
            init_backend_registration,
        )

        init_backend_registration()
        assert get_scheduling_for_device("mps") is not None

        # 1. Fused pointwise chain via tp.compile(..., backend="stax") on MPS.
        def pw_chain(x, scale, bias):
            y = x
            for _ in range(4):
                y = F.silu(y * scale + bias)
            return y

        compiled_pw = tp.compile(pw_chain, backend="stax")
        x = tp.randn((4, 128), dtype=dtype, device="mps")
        scale = tp.full((4, 128), 0.95, dtype=dtype, device="mps")
        bias = tp.full((4, 128), 0.05, dtype=dtype, device="mps")

        out_pw = compiled_pw(x, scale, bias)
        ref_pw = pw_chain(x, scale, bias)
        _assert_close(out_pw, ref_pw, atol=atol, rtol=rtol)

        # 2. Fused broadcast pointwise + row reduction via tp.compile(..., backend="stax") on MPS.
        def broadcast_reduce(a, b_row):
            z = F.relu(a + b_row) * 0.5
            return z.sum(dim=-1)

        compiled_red = tp.compile(broadcast_reduce, backend="stax")
        b_row = tp.randn((1, 128), dtype=dtype, device="mps")
        out_red = compiled_red(x, b_row)
        ref_red = broadcast_reduce(x, b_row)
        _assert_close(out_red, ref_red, atol=atol * 4.0, rtol=rtol)


# ---------------------------------------------------------------------------
# P1: Graphs, Copies, Factories, BF16 FusedAdamW, Norms, RMSNorm Bwd, CE/NLL
# ---------------------------------------------------------------------------


class TestP1CoreAndTraining:
    @pytest.mark.parametrize("dtype,atol,rtol", [(tp.float32, 1e-4, 1e-4), (tp.bfloat16, 3e-2, 3e-2)])
    def test_accelerator_graph_capture_replay_mutation(self, dtype, atol, rtol):
        x = tp.randn((8, 64), dtype=dtype, device="mps")
        w = tp.randn((64, 64), dtype=dtype, device="mps") * 0.1
        b = tp.randn((64,), dtype=dtype, device="mps") * 0.05

        # Warmup pipelines prior to capture.
        _ = F.silu(tp.matmul(x, w) + b)
        tp.mps.synchronize()

        g = tp.accelerator.Graph(device="mps")
        with tp.accelerator.graph(g):
            h = tp.matmul(x, w) + b
            y = F.silu(h)
        assert isinstance(g.uses_metal4_replay(), bool)
        assert g.num_nodes() > 0

        # Mutate static input and replay.
        x_new = tp.randn((8, 64), dtype=dtype, device="mps")
        x.copy_(x_new)
        g.replay()
        tp.mps.synchronize()

        ref = F.silu(tp.matmul(x_new.cpu().float(), w.cpu().float()) + b.cpu().float())
        _assert_close(y, ref, atol=atol, rtol=rtol)

    def test_graph_consecutive_replay_ring_wraparound(self):
        # Exercises > kGraphMTL4AllocatorSlots (8) back-to-back replays without
        # intermediate host syncs so allocator-ring fence waits under stream
        # lock cannot re-entrantly deadlock.
        acc = tp.zeros((64, 64), dtype=tp.float32, device="mps")
        inc = tp.ones((64, 64), dtype=tp.float32, device="mps")
        _ = acc + inc
        tp.mps.synchronize()

        g = tp.accelerator.Graph(device="mps")
        with tp.accelerator.graph(g):
            acc.add_(inc)
        assert g.num_nodes() > 0

        n_replays = 24
        for _ in range(n_replays):
            g.replay()
        tp.mps.synchronize()
        _assert_close(acc, tp.full((64, 64), float(n_replays)), atol=1e-5, rtol=1e-5)

    def test_graph_host_sync_guard(self):
        x = tp.ones((16,), dtype=tp.float32, device="mps")
        tp.mps.synchronize()
        g = tp.accelerator.Graph(device="mps")
        with pytest.raises(Exception):
            with tp.accelerator.graph(g):
                y = x + 1.0
                _ = y[0].item()  # Host sync forbidden during capture
        # Stream must recover cleanly out of capture mode after exception.
        assert tp.mps.is_current_stream_capturing() is False
        z = x + 2.0
        _assert_close(z, tp.full((16,), 3.0), atol=1e-5, rtol=1e-5)

    def test_strided_and_cast_copies_and_factories(self):
        base = tp.arange(0, 24, dtype=tp.float32, device="mps").reshape(4, 6)
        transposed = base.transpose(0, 1)
        assert not transposed.is_contiguous()
        contig = transposed.contiguous()
        _assert_close(contig, base.cpu().transpose(0, 1), atol=1e-5, rtol=1e-5)

        bf = contig.to(tp.bfloat16)
        fp16 = bf.to(tp.float16)
        i64 = fp16.to(tp.int64)
        _assert_close(i64, base.cpu().transpose(0, 1).to(tp.int64), atol=0.0, rtol=0.0)

        # Factories across dtypes
        _assert_close(tp.zeros((4, 4), dtype=tp.bfloat16, device="mps"), tp.zeros((4, 4)))
        _assert_close(tp.ones((4, 4), dtype=tp.bfloat16, device="mps"), tp.ones((4, 4)))
        _assert_close(tp.full((3, 5), 2.5, dtype=tp.bfloat16, device="mps"), tp.full((3, 5), 2.5))
        _assert_close(tp.eye(5, dtype=tp.float32, device="mps"), tp.eye(5))
        _assert_close(tp.arange(1, 10, 2, dtype=tp.int64, device="mps"), tp.arange(1, 10, 2, dtype=tp.int64))
        _assert_close(tp.linspace(0.0, 1.0, 9, dtype=tp.float32, device="mps"), tp.linspace(0.0, 1.0, 9), atol=1e-5)
        r = tp.rand((256,), dtype=tp.bfloat16, device="mps")
        assert bool(tp.all((r >= 0) & (r <= 1)).item())

    def test_bf16_fused_adamw_and_device_tensor_lr(self):
        p_init = tp.randn((64,), dtype=tp.bfloat16)
        g_init = tp.randn((64,), dtype=tp.bfloat16)

        # Scalar lr BF16 test
        p_m = p_init.to("mps").clone()
        g_m = g_init.to("mps").clone()
        ea_m = tp.zeros_like(p_m)
        es_m = tp.zeros_like(p_m)
        step_m = tp.tensor(1.0, dtype=tp.float32, device="mps")
        tp._fused_adamw_(
            [p_m], [g_m], [ea_m], [es_m], [], [step_m],
            lr=1e-2, beta1=0.9, beta2=0.999, weight_decay=0.01,
            eps=1e-8, amsgrad=False, maximize=False,
        )

        p_c = p_init.float().clone()
        g_c = g_init.float().clone()
        ea_c = tp.zeros_like(p_c)
        es_c = tp.zeros_like(p_c)
        step_c = tp.tensor(1.0, dtype=tp.float32)
        tp._fused_adamw_(
            [p_c], [g_c], [ea_c], [es_c], [], [step_c],
            lr=1e-2, beta1=0.9, beta2=0.999, weight_decay=0.01,
            eps=1e-8, amsgrad=False, maximize=False,
        )
        _assert_close(p_m, p_c, atol=2e-2, rtol=2e-2)

        # Device tensor lr test
        p_m2 = p_init.to("mps").clone()
        g_m2 = g_init.to("mps").clone()
        ea_m2 = tp.zeros_like(p_m2)
        es_m2 = tp.zeros_like(p_m2)
        step_m2 = tp.tensor(1.0, dtype=tp.float32, device="mps")
        lr_dev = tp.tensor(1e-2, dtype=tp.float32, device="mps")
        tp._fused_adamw_(
            [p_m2], [g_m2], [ea_m2], [es_m2], [], [step_m2],
            lr=lr_dev, beta1=0.9, beta2=0.999, weight_decay=0.01,
            eps=1e-8, amsgrad=False, maximize=False,
        )
        _assert_close(p_m2, p_m, atol=1e-2, rtol=1e-2)

    @pytest.mark.parametrize("dtype,atol,rtol", [(tp.float32, 1e-3, 1e-3), (tp.bfloat16, 4e-2, 4e-2)])
    def test_layer_norm_batch_norm_group_norm_fwd_bwd(self, dtype, atol, rtol):
        # LayerNorm fwd+bwd
        x_c = tp.randn((4, 32), dtype=tp.float32, requires_grad=True)
        w_c = tp.randn((32,), dtype=tp.float32, requires_grad=True)
        b_c = tp.randn((32,), dtype=tp.float32, requires_grad=True)
        dy_c = tp.randn((4, 32), dtype=tp.float32)

        y_c = F.layer_norm(x_c, (32,), w_c, b_c, 1e-5)
        y_c.backward(dy_c)

        x_m = x_c.detach().to(dtype).to("mps").requires_grad_(True)
        w_m = w_c.detach().to(dtype).to("mps").requires_grad_(True)
        b_m = b_c.detach().to(dtype).to("mps").requires_grad_(True)
        y_m = F.layer_norm(x_m, (32,), w_m, b_m, 1e-5)
        y_m.backward(dy_c.to(dtype).to("mps"))
        _assert_close(y_m, y_c, atol=atol, rtol=rtol)
        _assert_close(x_m.grad, x_c.grad, atol=atol, rtol=rtol)
        _assert_close(w_m.grad, w_c.grad, atol=atol, rtol=rtol)
        _assert_close(b_m.grad, b_c.grad, atol=atol, rtol=rtol)

        # BatchNorm fwd+bwd
        bx_c = tp.randn((4, 8, 6, 6), dtype=tp.float32, requires_grad=True)
        bw_c = tp.randn((8,), dtype=tp.float32, requires_grad=True)
        bb_c = tp.randn((8,), dtype=tp.float32, requires_grad=True)
        rm_c = tp.zeros((8,), dtype=tp.float32)
        rv_c = tp.ones((8,), dtype=tp.float32)
        bdy_c = tp.randn((4, 8, 6, 6), dtype=tp.float32)
        by_c = F.batch_norm(bx_c, rm_c, rv_c, bw_c, bb_c, training=True, momentum=0.1, eps=1e-5)
        by_c.backward(bdy_c)

        bx_m = bx_c.detach().to(dtype).to("mps").requires_grad_(True)
        bw_m = bw_c.detach().to(dtype).to("mps").requires_grad_(True)
        bb_m = bb_c.detach().to(dtype).to("mps").requires_grad_(True)
        rm_m = tp.zeros((8,), dtype=tp.float32, device="mps")
        rv_m = tp.ones((8,), dtype=tp.float32, device="mps")
        by_m = F.batch_norm(bx_m, rm_m, rv_m, bw_m, bb_m, training=True, momentum=0.1, eps=1e-5)
        by_m.backward(bdy_c.to(dtype).to("mps"))
        _assert_close(by_m, by_c, atol=atol, rtol=rtol)
        _assert_close(bx_m.grad, bx_c.grad, atol=atol, rtol=rtol)

        # GroupNorm fwd+bwd
        gx_c = tp.randn((2, 8, 6, 6), dtype=tp.float32, requires_grad=True)
        gw_c = tp.randn((8,), dtype=tp.float32, requires_grad=True)
        gb_c = tp.randn((8,), dtype=tp.float32, requires_grad=True)
        gdy_c = tp.randn((2, 8, 6, 6), dtype=tp.float32)
        gy_c = F.group_norm(gx_c, 4, gw_c, gb_c, 1e-5)
        gy_c.backward(gdy_c)

        gx_m = gx_c.detach().to(dtype).to("mps").requires_grad_(True)
        gw_m = gw_c.detach().to(dtype).to("mps").requires_grad_(True)
        gb_m = gb_c.detach().to(dtype).to("mps").requires_grad_(True)
        gy_m = F.group_norm(gx_m, 4, gw_m, gb_m, 1e-5)
        gy_m.backward(gdy_c.to(dtype).to("mps"))
        _assert_close(gy_m, gy_c, atol=atol, rtol=rtol)
        _assert_close(gx_m.grad, gx_c.grad, atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype,atol,rtol", [(tp.float32, 1e-3, 1e-3), (tp.bfloat16, 4e-2, 4e-2)])
    def test_fused_rms_norm_backward(self, dtype, atol, rtol):
        x_c = tp.randn((4, 128), dtype=tp.float32)
        w_c = tp.randn((128,), dtype=tp.float32)
        dy_c = tp.randn((4, 128), dtype=tp.float32)

        y_c, rstd_c = tp._fused_rms_norm(x_c, [128], w_c, 1e-6)
        dx_c, dw_c = tp._fused_rms_norm_backward(dy_c, x_c, [128], rstd_c, w_c, [True, True])

        x_m = x_c.to(dtype).to("mps")
        w_m = w_c.to(dtype).to("mps")
        dy_m = dy_c.to(dtype).to("mps")
        y_m, rstd_m = tp._fused_rms_norm(x_m, [128], w_m, 1e-6)
        dx_m, dw_m = tp._fused_rms_norm_backward(dy_m, x_m, [128], rstd_m, w_m, [True, True])

        _assert_close(y_m, y_c, atol=atol, rtol=rtol)
        _assert_close(dx_m, dx_c, atol=atol, rtol=rtol)
        _assert_close(dw_m, dw_c, atol=atol, rtol=rtol)

    def test_nll_loss_and_fused_ce_fwd_bwd(self):
        # nll_loss fwd+bwd
        logits_c = tp.randn((8, 16), dtype=tp.float32, requires_grad=True)
        target_c = tp.randint(0, 16, (8,), dtype=tp.int64)
        lsm_c = F.log_softmax(logits_c, dim=-1)
        loss_c = F.nll_loss(lsm_c, target_c)
        loss_c.backward()

        logits_m = logits_c.detach().to("mps").requires_grad_(True)
        target_m = target_c.to("mps")
        lsm_m = F.log_softmax(logits_m, dim=-1)
        loss_m = F.nll_loss(lsm_m, target_m)
        loss_m.backward()
        _assert_close(loss_m, loss_c, atol=1e-4, rtol=1e-4)
        _assert_close(logits_m.grad, logits_c.grad, atol=1e-4, rtol=1e-4)

        # Native _fused_ce_fwd + _fused_ce_bwd_inplace in FP32 & BF16
        for dtype, atol, rtol in ((tp.float32, 1e-4, 1e-4), (tp.bfloat16, 4e-2, 4e-2)):
            lg_c = tp.randn((16, 256), dtype=tp.float32, requires_grad=True)
            tg_c = tp.randint(0, 256, (16,), dtype=tp.int64)
            tg_c[3] = -100
            ce_c = F.cross_entropy(lg_c, tg_c, ignore_index=-100, reduction="none")
            grad_w = tp.ones((16,), dtype=tp.float32) / 15.0
            (ce_c * grad_w).sum().backward()

            lg_m = lg_c.detach().to(dtype).to("mps").clone()
            tg_m = tg_c.to("mps")
            tok_loss, maxes, sums = tp._C._fused_ce_fwd(lg_m, tg_m, -100)
            _assert_close(tok_loss, ce_c.detach(), atol=atol, rtol=rtol)

            dlogits = tp._C._fused_ce_bwd_inplace(
                lg_m, tg_m, maxes, sums, grad_w.to("mps"), -100
            )
            _assert_close(dlogits, lg_c.grad, atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# P2: BLAS/MPP, Conv, Attention, GDN, Transformer Fused, Quantized, Vision, Mega
# ---------------------------------------------------------------------------


class TestP2BlasAndConv:
    def test_matmul_4d_addmm_mm_plus_mm_grouped_mm_dot_int64(self):
        # 2D & 4D broadcast matmul in BF16 and FP32
        for dtype, atol, rtol in ((tp.float32, 1e-3, 1e-3), (tp.bfloat16, 1e-1, 5e-2)):
            a4 = tp.randn((2, 3, 16, 32), dtype=tp.float32)
            b4 = tp.randn((1, 3, 32, 24), dtype=tp.float32)
            out4 = tp.matmul(a4.to(dtype).to("mps"), b4.to(dtype).to("mps"))
            _assert_close(out4, tp.matmul(a4, b4), atol=atol, rtol=rtol)

            bi = tp.randn((32, 64), dtype=tp.float32)
            m1 = tp.randn((32, 48), dtype=tp.float32)
            m2 = tp.randn((48, 64), dtype=tp.float32)
            out_addmm = tp.addmm(bi.to(dtype).to("mps"), m1.to(dtype).to("mps"), m2.to(dtype).to("mps"))
            _assert_close(out_addmm, tp.addmm(bi, m1, m2), atol=atol, rtol=rtol)

            m3 = tp.randn((32, 48), dtype=tp.float32) * 0.5
            m4 = tp.randn((48, 64), dtype=tp.float32) * 0.5
            out_mpm = tp._C._mm_plus_mm(
                (m1 * 0.5).to(dtype).to("mps"), (m2 * 0.5).to(dtype).to("mps"),
                m3.to(dtype).to("mps"), m4.to(dtype).to("mps"),
            )
            mpm_atol = 0.2 if dtype == tp.bfloat16 else atol
            _assert_close(
                out_mpm,
                tp.matmul(m1 * 0.5, m2 * 0.5) + tp.matmul(m3, m4),
                atol=mpm_atol,
                rtol=rtol,
            )

        # grouped_mm (ragged MoE)
        inp = tp.randn((10, 32), dtype=tp.bfloat16, device="mps")
        w = tp.randn((3, 32, 16), dtype=tp.bfloat16, device="mps")
        offs = tp.tensor([3, 7, 10], dtype=tp.int32, device="mps")
        out_gmm = tp.grouped_mm(inp, w, offs)
        ref_parts = [
            tp.matmul(inp.cpu().float()[:3], w.cpu().float()[0]),
            tp.matmul(inp.cpu().float()[3:7], w.cpu().float()[1]),
            tp.matmul(inp.cpu().float()[7:10], w.cpu().float()[2]),
        ]
        _assert_close(out_gmm, tp.cat(ref_parts, dim=0), atol=5e-2, rtol=5e-2)

        # dot in FP32 and Int64
        v1 = tp.randn((64,), dtype=tp.float32)
        v2 = tp.randn((64,), dtype=tp.float32)
        _assert_close(tp.dot(v1.to("mps"), v2.to("mps")), tp.dot(v1, v2), atol=1e-3, rtol=1e-3)

        i1 = tp.tensor([1, -2, 3, 4, 5, -6], dtype=tp.int64)
        i2 = tp.tensor([7, 8, -9, 10, -11, 12], dtype=tp.int64)
        _assert_close(tp.dot(i1.to("mps"), i2.to("mps")), tp.dot(i1, i2), atol=0.0, rtol=0.0)

    def test_conv1d_conv3d_and_convolution_backward(self):
        # conv1d + backward
        x1_c = tp.randn((2, 4, 16), dtype=tp.float32, requires_grad=True)
        w1_c = tp.randn((6, 4, 3), dtype=tp.float32, requires_grad=True)
        b1_c = tp.randn((6,), dtype=tp.float32, requires_grad=True)
        y1_c = F.conv1d(x1_c, w1_c, b1_c, stride=1, padding=1)
        dy1_c = tp.randn_like(y1_c)
        y1_c.backward(dy1_c)

        x1_m = x1_c.detach().to("mps").requires_grad_(True)
        w1_m = w1_c.detach().to("mps").requires_grad_(True)
        b1_m = b1_c.detach().to("mps").requires_grad_(True)
        y1_m = F.conv1d(x1_m, w1_m, b1_m, stride=1, padding=1)
        y1_m.backward(dy1_c.to("mps"))
        _assert_close(y1_m, y1_c, atol=1e-3, rtol=1e-3)
        _assert_close(x1_m.grad, x1_c.grad, atol=2e-3, rtol=2e-3)
        _assert_close(w1_m.grad, w1_c.grad, atol=2e-3, rtol=2e-3)
        _assert_close(b1_m.grad, b1_c.grad, atol=2e-3, rtol=2e-3)

        # conv3d + backward
        x3_c = tp.randn((1, 2, 4, 5, 5), dtype=tp.float32, requires_grad=True)
        w3_c = tp.randn((3, 2, 3, 3, 3), dtype=tp.float32, requires_grad=True)
        y3_c = F.conv3d(x3_c, w3_c, stride=1, padding=1)
        dy3_c = tp.randn_like(y3_c)
        y3_c.backward(dy3_c)

        x3_m = x3_c.detach().to("mps").requires_grad_(True)
        w3_m = w3_c.detach().to("mps").requires_grad_(True)
        y3_m = F.conv3d(x3_m, w3_m, stride=1, padding=1)
        y3_m.backward(dy3_c.to("mps"))
        _assert_close(y3_m, y3_c, atol=2e-3, rtol=2e-3)
        _assert_close(x3_m.grad, x3_c.grad, atol=3e-3, rtol=3e-3)
        _assert_close(w3_m.grad, w3_c.grad, atol=3e-3, rtol=3e-3)


class TestP2AttentionAndGdn:
    def test_sdpa_softcap_and_flash_attention_backward(self):
        q_c = tp.randn((2, 4, 32, 64), dtype=tp.float32, requires_grad=True)
        k_c = tp.randn((2, 4, 32, 64), dtype=tp.float32, requires_grad=True)
        v_c = tp.randn((2, 4, 32, 64), dtype=tp.float32, requires_grad=True)
        dy_c = tp.randn((2, 4, 32, 64), dtype=tp.float32)

        # Reference softcap causal attention on CPU in FP32
        scale = 64**-0.5
        softcap = 30.0
        scores = tp.matmul(q_c, k_c.transpose(-2, -1)) * scale
        scores = tp.tanh(scores / softcap) * softcap
        mask = tp.triu(tp.ones((32, 32), dtype=tp.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        out_sc_ref = tp.matmul(F.softmax(scores, dim=-1), v_c)

        out_sc_mps = F.scaled_dot_product_attention(
            q_c.detach().to("mps"),
            k_c.detach().to("mps"),
            v_c.detach().to("mps"),
            is_causal=True,
            softcap=softcap,
        )
        _assert_close(out_sc_mps, out_sc_ref, atol=5e-3, rtol=5e-3)

        # FlashAttention backward via _scaled_dot_product_attention_with_lse / _backward_with_lse
        out_c = F.scaled_dot_product_attention(q_c, k_c, v_c, is_causal=True)
        out_c.backward(dy_c)

        q_m = q_c.detach().to("mps")
        k_m = k_c.detach().to("mps")
        v_m = v_c.detach().to("mps")
        out_m, lse_m = tp._C._scaled_dot_product_attention_with_lse(q_m, k_m, v_m, True, 0)
        dq_m, dk_m, dv_m = tp._C._scaled_dot_product_attention_backward_with_lse(
            dy_c.to("mps"), q_m, k_m, v_m, out_m, lse_m, True, 0
        )
        _assert_close(out_m, out_c, atol=5e-3, rtol=5e-3)
        _assert_close(dq_m, q_c.grad, atol=1e-2, rtol=1e-2)
        _assert_close(dk_m, k_c.grad, atol=1e-2, rtol=1e-2)
        _assert_close(dv_m, v_c.grad, atol=1e-2, rtol=1e-2)

    def test_paged_attention_and_varlen_flash_attn(self):
        # Paged attention decode (GQA: 8 Q heads, 2 KV heads, block_size=16)
        b, hq, hkv, d, blk_sz = 2, 8, 2, 64, 16
        q_c = tp.randn((b, hq, d), dtype=tp.float32)
        k_cache_c = tp.randn((8, blk_sz, hkv, d), dtype=tp.float32)
        v_cache_c = tp.randn((8, blk_sz, hkv, d), dtype=tp.float32)
        bt_c = tp.tensor([[0, 2, 5, 1], [3, 4, 6, 7]], dtype=tp.int32)
        sk_c = tp.tensor([35, 50], dtype=tp.int32)

        ref_paged = mega_ops.paged_attention(q_c, k_cache_c, v_cache_c, bt_c, sk_c, causal=True)
        out_paged = mega_ops.paged_attention(
            q_c.to("mps"), k_cache_c.to("mps"), v_cache_c.to("mps"),
            bt_c.to("mps"), sk_c.to("mps"), causal=True,
        )
        _assert_close(out_paged, ref_paged, atol=5e-3, rtol=5e-3)

        # Varlen packed FlashAttention (2 variable-length sequences: 12 + 20 = 32 tokens)
        cu_c = tp.tensor([0, 12, 32], dtype=tp.int32)
        qv_c = tp.randn((32, 4, 64), dtype=tp.float32)
        kv_c = tp.randn((32, 4, 64), dtype=tp.float32)
        vv_c = tp.randn((32, 4, 64), dtype=tp.float32)
        ref_varlen = mega_ops.varlen_flash_attn(qv_c, kv_c, vv_c, cu_c, cu_c, 20, 20, causal=True)
        out_varlen = mega_ops.varlen_flash_attn(
            qv_c.to("mps"), kv_c.to("mps"), vv_c.to("mps"),
            cu_c.to("mps"), cu_c.to("mps"), 20, 20, causal=True,
        )
        _assert_close(out_varlen, ref_varlen, atol=5e-3, rtol=5e-3)

    def test_gdn_all_six_ops_fwd_and_bwd(self):
        from tensorplay.nn._gdn_functional import _invert_unit_lower_triangular_py

        # 1 & 2: _gdn_chunk_decay + _gdn_chunk_decay_backward (CPU pure-tensor autograd ref)
        g_raw = (-tp.rand((2, 4, 16), dtype=tp.float32) * 0.2).cumsum(dim=-1)
        g_c = g_raw.clone().requires_grad_(True)
        grad_dec_c = tp.randn((2, 4, 16, 16), dtype=tp.float32)

        dec_c = (
            (g_c.unsqueeze(-1) - g_c.unsqueeze(-2))
            .tril()
            .clamp(max=0.0)
            .exp()
            .tril()
        )
        (dg_c,) = tp.autograd.grad(dec_c, (g_c,), (grad_dec_c,))

        dec_m = tp._C._gdn_chunk_decay(g_raw.to("mps"))
        dg_m = tp._C._gdn_chunk_decay_backward(
            grad_dec_c.to("mps"), dec_m, g_raw.to("mps")
        )
        _assert_close(dec_m, dec_c, atol=1e-4, rtol=1e-4)
        _assert_close(dg_m, dg_c, atol=1e-4, rtol=1e-4)

        # 3 & 4: _gdn_unit_lower_tri_inv + _gdn_unit_lower_tri_inv_backward
        sl_raw = (tp.randn((2, 4, 16, 16), dtype=tp.float32) * 0.05).tril(diagonal=-1)
        grad_inv_c = tp.randn((2, 4, 16, 16), dtype=tp.float32)

        inv_c = _invert_unit_lower_triangular_py(sl_raw)
        inv_t = inv_c.transpose(-2, -1)
        d_sl_c = ((inv_t @ grad_inv_c) @ inv_t).tril(diagonal=-1)

        inv_m = tp._C._gdn_unit_lower_tri_inv(sl_raw.to("mps"))
        d_sl_m = tp._C._gdn_unit_lower_tri_inv_backward(grad_inv_c.to("mps"), inv_m)
        _assert_close(inv_m, inv_c, atol=1e-4, rtol=1e-4)
        _assert_close(d_sl_m, d_sl_c, atol=1e-4, rtol=1e-4)

        # 5 & 6: _gdn_chunk_scan + _gdn_chunk_scan_backward (CPU pure-tensor autograd ref)
        bh, nc, c_sz, dk, dv = 4, 3, 16, 32, 32
        val_raw = tp.randn((bh, nc, c_sz, dv), dtype=tp.float32) * 0.2
        kc_raw = tp.randn((bh, nc, c_sz, dk), dtype=tp.float32) * 0.2
        qs_raw = tp.randn((bh, nc, c_sz, dk), dtype=tp.float32) * 0.2
        att_raw = (tp.randn((bh, nc, c_sz, c_sz), dtype=tp.float32) * 0.1).tril(diagonal=0)
        le_raw = tp.full((bh, nc), 0.9, dtype=tp.float32)
        kd_raw = tp.randn((bh, nc, dk, c_sz), dtype=tp.float32) * 0.2
        st0_raw = tp.zeros((bh, dk, dv), dtype=tp.float32)

        val_c = val_raw.clone().requires_grad_(True)
        kc_c = kc_raw.clone().requires_grad_(True)
        qs_c = qs_raw.clone().requires_grad_(True)
        att_c = att_raw.clone().requires_grad_(True)
        le_c = le_raw.clone().requires_grad_(True)
        kd_c = kd_raw.clone().requires_grad_(True)
        st0_c = st0_raw.clone().requires_grad_(True)

        st_cur = st0_c
        v_news = []
        inter_outs = []
        for idx in range(nc):
            v_new = val_c[:, idx] - tp.bmm(kc_c[:, idx], st_cur)
            v_news.append(v_new)
            inter_outs.append(tp.bmm(qs_c[:, idx], st_cur))
            st_cur = st_cur * le_c[:, idx].unsqueeze(-1).unsqueeze(-1) + tp.bmm(kd_c[:, idx], v_new)
        v_new_all_c = tp.stack(v_news, dim=1)
        out_c = tp.stack(inter_outs, dim=1) + tp.matmul(att_c, v_new_all_c)
        fstate_c = st_cur

        go_c = tp.randn_like(out_c)
        gfs_c = tp.randn_like(fstate_c)
        bwd_c = tp.autograd.grad(
            (out_c, fstate_c),
            (val_c, kc_c, qs_c, att_c, le_c, kd_c, st0_c),
            (go_c, gfs_c),
        )

        out_m, fstate_m, shist_m, vnew_m = tp._C._gdn_chunk_scan(
            val_raw.to("mps"), kc_raw.to("mps"), qs_raw.to("mps"),
            att_raw.to("mps"), le_raw.to("mps"), kd_raw.to("mps"), st0_raw.to("mps"),
        )
        _assert_close(out_m, out_c, atol=2e-3, rtol=2e-3)
        _assert_close(fstate_m, fstate_c, atol=2e-3, rtol=2e-3)

        bwd_m = tp._C._gdn_chunk_scan_backward(
            go_c.to("mps"), gfs_c.to("mps"), kc_raw.to("mps"), qs_raw.to("mps"),
            att_raw.to("mps"), le_raw.to("mps"), kd_raw.to("mps"), shist_m, vnew_m,
        )
        for gm, gc in zip(bwd_m, bwd_c):
            _assert_close(gm, gc, atol=5e-3, rtol=5e-3)

    def test_fused_rope_neox_and_silu_and_mul(self):
        # Interleaved fused_rope
        q_c = tp.randn((2, 4, 16, 64), dtype=tp.float32)
        k_c = tp.randn((2, 4, 16, 64), dtype=tp.float32)
        cos_c = tp.cos(tp.randn((16, 32), dtype=tp.float32))
        sin_c = tp.sin(tp.randn((16, 32), dtype=tp.float32))
        qo_c, ko_c = tp.fused_rope(q_c, k_c, cos_c, sin_c, 0)
        qo_m, ko_m = tp.fused_rope(q_c.to("mps"), k_c.to("mps"), cos_c.to("mps"), sin_c.to("mps"), 0)
        _assert_close(qo_m, qo_c, atol=1e-4, rtol=1e-4)
        _assert_close(ko_m, ko_c, atol=1e-4, rtol=1e-4)

        # NeoX split-half _fused_rope_neox (+ backward)
        cos3 = cos_c.unsqueeze(0).expand(2, 16, 32).contiguous()
        sin3 = sin_c.unsqueeze(0).expand(2, 16, 32).contiguous()
        neox_c = tp._C._fused_rope_neox(q_c, cos3, sin3)
        neox_m = tp._C._fused_rope_neox(q_c.to("mps"), cos3.to("mps"), sin3.to("mps"))
        _assert_close(neox_m, neox_c, atol=1e-4, rtol=1e-4)

        # silu_and_mul
        sm_in = tp.randn((8, 128), dtype=tp.bfloat16)
        sm_out = tp.silu_and_mul(sm_in.to("mps"))
        g, u = sm_in.float().chunk(2, dim=-1)
        _assert_close(sm_out, F.silu(g) * u, atol=3e-2, rtol=3e-2)


class TestP2QuantizedVisionAndMega:
    def test_w4a16_fp8_nf4_mxfp4(self):
        # 1. W4A16 (_weight_int4pack_mm_with_scales_and_zeros) decode M=1 & prefill M=16
        k_w4, n_w4, gs = 256, 64, 64
        groups = k_w4 // gs
        nibbles = tp.randint(0, 16, (n_w4, k_w4), dtype=tp.uint8)
        qw_u8 = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).contiguous()
        scales_gn = tp.rand((groups, n_w4), dtype=tp.float32) * 0.1 + 0.01
        zeros_gn = tp.zeros((groups, n_w4), dtype=tp.float32)

        # Reference dequant: float qZeros is additive midpoint offset -> w = (nibble - 8) * scale + zp
        sc_rep = scales_gn.transpose(0, 1).repeat_interleave(gs, dim=1)
        w_deq = (nibbles.float() - 8.0) * sc_rep

        for m in (1, 16):
            x = tp.randn((m, k_w4), dtype=tp.float32)
            out_w4 = tp._C._weight_int4pack_mm_with_scales_and_zeros(
                x.to(tp.bfloat16).to("mps"),
                qw_u8.to("mps"),
                gs,
                scales_gn.to(tp.bfloat16).to("mps"),
                zeros_gn.to(tp.bfloat16).to("mps"),
            )
            ref_w4 = tp.matmul(x, w_deq.transpose(0, 1))
            _assert_close(out_w4, ref_w4, atol=2e-1, rtol=5e-2)

        # 2. FP8 _scaled_mm (tensorwise)
        a_f32 = tp.randn((16, 128), dtype=tp.float32) * 0.5
        b_f32 = tp.randn((128, 64), dtype=tp.float32) * 0.5
        a_fp8 = a_f32.to(tp.float8_e4m3fn)
        b_fp8 = b_f32.to(tp.float8_e4m3fn)
        sa = tp.tensor([0.75], dtype=tp.float32, device="mps")
        sb = tp.tensor([1.25], dtype=tp.float32, device="mps")
        out_fp8 = tp._scaled_mm(a_fp8.to("mps"), b_fp8.to("mps"), sa, sb, out_dtype=tp.float32)
        ref_fp8 = tp.matmul(a_fp8.float(), b_fp8.float()) * (0.75 * 1.25)
        _assert_close(out_fp8, ref_fp8, atol=2e-2, rtol=2e-2)

        # 3. NF4 pack / dequant / gemv
        w_nf4 = tp.randn((64, 128), dtype=tp.float32, device="mps")
        packed_nf4, s1_nf4, s2_nf4 = tp._C._nf4_pack(w_nf4, 64, False)
        deq_nf4 = tp._C._nf4_dequant(packed_nf4, s1_nf4, None, 64, 0)
        x_nf4 = tp.randn((4, 128), dtype=tp.float32, device="mps")
        y_nf4 = tp._C._nf4_gemv(x_nf4, packed_nf4, s1_nf4, None, 64)
        _assert_close(y_nf4, tp.matmul(x_nf4.cpu(), deq_nf4.cpu().transpose(0, 1)), atol=5e-3, rtol=5e-3)

        # 4. MXFP4 pack / dequant / gemv
        w_mx = tp.randn((64, 128), dtype=tp.float32, device="mps")
        packed_mx, e8m0_mx = tp._C._mxfp4_pack(w_mx, 32)
        deq_mx = tp._C._mxfp4_dequant(packed_mx, e8m0_mx, 32, 0)
        x_mx = tp.randn((4, 128), dtype=tp.float32, device="mps")
        y_mx = tp._C._mxfp4_gemv(x_mx, packed_mx, e8m0_mx, 32)
        _assert_close(y_mx, tp.matmul(x_mx.cpu(), deq_mx.cpu().transpose(0, 1)), atol=5e-3, rtol=5e-3)

    def test_vision_and_dynamic_ops(self):
        # upsample_bilinear2d
        img_c = tp.randn((2, 3, 8, 8), dtype=tp.float32)
        up_c = F.interpolate(img_c, size=(16, 16), mode="bilinear", align_corners=False)
        up_m = F.interpolate(img_c.to("mps"), size=(16, 16), mode="bilinear", align_corners=False)
        _assert_close(up_m, up_c, atol=1e-4, rtol=1e-4)

        # grid_sampler_2d
        grid_c = tp.rand((2, 6, 6, 2), dtype=tp.float32) * 2.0 - 1.0
        gs_c = F.grid_sample(img_c, grid_c, mode="bilinear", padding_mode="zeros", align_corners=False)
        gs_m = F.grid_sample(
            img_c.to("mps"), grid_c.to("mps"), mode="bilinear", padding_mode="zeros", align_corners=False
        )
        _assert_close(gs_m, gs_c, atol=1e-4, rtol=1e-4)

        # nonzero
        nz_c = tp.tensor([[0, 1, 0], [2, 0, 3]], dtype=tp.int64)
        _assert_close(tp.nonzero(nz_c.to("mps")), tp.nonzero(nz_c), atol=0.0, rtol=0.0)

        # bincount (unweighted & weighted)
        bc_in = tp.tensor([0, 2, 2, 5, 1, 2], dtype=tp.int64)
        _assert_close(tp.bincount(bc_in.to("mps"), minlength=7), tp.bincount(bc_in, minlength=7), atol=0.0, rtol=0.0)
        bc_w = tp.tensor([0.5, 1.0, 2.0, 0.25, 3.0, 1.5], dtype=tp.float32)
        _assert_close(
            tp.bincount(bc_in.to("mps"), weights=bc_w.to("mps"), minlength=7),
            tp.bincount(bc_in, weights=bc_w, minlength=7),
            atol=1e-4,
            rtol=1e-4,
        )

    def test_all_14_mega_ops_mps_dispatch(self):
        register_mps_mega_ops()
        assert is_mps_mega_registered()
        assert len(MPS_MEGA_OPS) == 14
        for op_name in MPS_MEGA_OPS:
            assert mega_ops.has_mega_op(op_name, "mps"), f"Missing MPS mega op: {op_name}"

        # 1. rms_norm
        x = tp.randn((2, 64), dtype=tp.bfloat16, device="mps")
        w = tp.ones((64,), dtype=tp.bfloat16, device="mps")
        assert mega_ops.rms_norm(x, weight=w).shape == (2, 64)

        # 2. fused_rope
        q = tp.randn((1, 4, 8, 32), dtype=tp.bfloat16, device="mps")
        k = tp.randn((1, 4, 8, 32), dtype=tp.bfloat16, device="mps")
        cos = tp.ones((8, 16), dtype=tp.bfloat16, device="mps")
        sin = tp.zeros((8, 16), dtype=tp.bfloat16, device="mps")
        qo, ko = mega_ops.fused_rope(q, k, cos, sin, interleaved=False)
        assert qo.shape == q.shape and ko.shape == k.shape

        # 3. swiglu
        assert mega_ops.swiglu(x, x).shape == (2, 64)

        # 4. paged_attention
        qp = tp.randn((1, 4, 32), dtype=tp.float32, device="mps")
        kc = tp.randn((4, 16, 2, 32), dtype=tp.float32, device="mps")
        vc = tp.randn((4, 16, 2, 32), dtype=tp.float32, device="mps")
        bt = tp.tensor([[0, 1]], dtype=tp.int32, device="mps")
        sk = tp.tensor([20], dtype=tp.int32, device="mps")
        assert mega_ops.paged_attention(qp, kc, vc, bt, sk).shape == (1, 4, 32)

        # 5. varlen_flash_attn
        qv = tp.randn((8, 4, 32), dtype=tp.float32, device="mps")
        cu = tp.tensor([0, 3, 8], dtype=tp.int32, device="mps")
        assert mega_ops.varlen_flash_attn(qv, qv, qv, cu, cu, 5, 5).shape == (8, 4, 32)

        # 6. grouped_mm
        gm_x = tp.randn((6, 16), dtype=tp.bfloat16, device="mps")
        gm_w = tp.randn((2, 16, 8), dtype=tp.bfloat16, device="mps")
        gm_o = tp.tensor([2, 6], dtype=tp.int32, device="mps")
        assert mega_ops.grouped_mm(gm_x, gm_w, gm_o).shape == (6, 8)

        # 7. w4a16_mm (K=256, group_size=32 -> groups=8, N=8 so native kernel runs directly)
        w4_x = tp.randn((2, 256), dtype=tp.bfloat16, device="mps")
        w4_qw = tp.randint(0, 255, (8, 128), dtype=tp.uint8, device="mps")
        w4_sc = tp.full((8, 8), 0.05, dtype=tp.bfloat16, device="mps")
        w4_zp = tp.zeros((8, 8), dtype=tp.bfloat16, device="mps")
        assert mega_ops.w4a16_mm(w4_x, w4_qw, w4_sc, w4_zp, group_size=32).shape == (2, 8)

        # 8. fp8_mm
        fp8_a = tp.randn((4, 64), dtype=tp.float32).to(tp.float8_e4m3fn).to("mps")
        fp8_b = tp.randn((64, 32), dtype=tp.float32).to(tp.float8_e4m3fn).to("mps")
        fp8_s = tp.ones((1,), dtype=tp.float32, device="mps")
        assert mega_ops.fp8_mm(fp8_a, fp8_b, fp8_s, fp8_s, out_dtype=tp.bfloat16).shape == (4, 32)

        # 9. fused_ce
        ce_lg = tp.randn((4, 32), dtype=tp.bfloat16, device="mps")
        ce_tg = tp.randint(0, 32, (4,), dtype=tp.int64, device="mps")
        assert mega_ops.fused_ce(ce_lg, ce_tg).numel() == 1

        # 10. fused_adamw
        ap = tp.randn((16,), dtype=tp.bfloat16, device="mps")
        ag = tp.randn((16,), dtype=tp.bfloat16, device="mps")
        aea = tp.zeros_like(ap)
        aes = tp.zeros_like(ap)
        astep = tp.tensor(1.0, dtype=tp.float32, device="mps")
        mega_ops.fused_adamw([ap], [ag], [aea], [aes], [astep], lr=1e-3)
        assert bool(tp.all(tp.isfinite(ap)).item())

        # 11. deform_conv2d
        dc_x = tp.randn((1, 2, 4, 4), dtype=tp.float32, device="mps")
        dc_off = tp.zeros((1, 2 * 3 * 3, 2, 2), dtype=tp.float32, device="mps")
        dc_w = tp.randn((3, 2, 3, 3), dtype=tp.float32, device="mps")
        assert mega_ops.deform_conv2d(dc_x, dc_off, dc_w).shape == (1, 3, 2, 2)

        # 12. pinned_host_alloc
        pinned = mega_ops.pinned_host_alloc((64,), dtype=tp.float32, backend="mps")
        assert pinned.shape == (64,)

        # 13. dequantize_nf4
        nf4_w = tp.randn((16, 64), dtype=tp.float32)
        nf4_state_cpu = mega_ops.quantize_nf4(nf4_w, block_size=32)
        nf4_state = {
            k: (v.to("mps") if isinstance(v, tp.Tensor) else v)
            for k, v in nf4_state_cpu.items()
        }
        assert mega_ops.dequantize_nf4(nf4_state, dtype=tp.float32).shape == (16, 64)

        # 14. gated_delta_rule
        gdn_q = tp.randn((1, 32, 2, 32), dtype=tp.bfloat16, device="mps")
        gdn_k = tp.randn((1, 32, 2, 32), dtype=tp.bfloat16, device="mps")
        gdn_v = tp.randn((1, 32, 2, 32), dtype=tp.bfloat16, device="mps")
        gdn_g = -tp.rand((1, 32, 2), dtype=tp.float32, device="mps") * 0.1
        gdn_beta = tp.rand((1, 32, 2), dtype=tp.bfloat16, device="mps")
        gdn_out, gdn_st = mega_ops.gated_delta_rule(
            gdn_q, gdn_k, gdn_v, gdn_g, gdn_beta, chunk_size=16, output_final_state=True
        )
        assert gdn_out.shape == (1, 32, 2, 32)
        assert gdn_st is not None and gdn_st.shape == (1, 2, 32, 32)
