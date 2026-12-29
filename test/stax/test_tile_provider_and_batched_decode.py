"""Tests for Stax Tile-First Pluggable Provider Interface, Analytical Tile Selector, and Batched B>=1 Decode Accelerator Graph Lowering."""

from __future__ import annotations

import gc
import time

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F

from tensorplay.compiler.backends.stax.kernel_providers import (
    CuTeDSLTileProvider,
    MegaOpTileProvider,
    TileConfig,
    TileKernelSpec,
    TileLangTileProvider,
    TileProvider,
    TritonTileProvider,
    dispatch_tile_kernel,
    list_tile_providers,
    register_tile_provider,
    resolve_tile_provider,
    select_analytical_tile_config,
    unregister_tile_provider,
)
from tensorplay.compiler.backends.stax.programs.megakernel_codegen import (
    fused_swiglu_gemm,
)
from tensorplay.compiler.backends.stax.target_registry import get_target_spec


def _rel_err(actual: tp.Tensor, expected: tp.Tensor) -> float:
    diff = float((actual.float() - expected.float()).abs().max())
    scale = max(float(expected.float().abs().max()), 1.0)
    return diff / scale


def test_analytical_tile_config_selector_respects_target_geometry() -> None:
    sm86 = get_target_spec("nvidia-sm86")
    sm90 = get_target_spec("nvidia-sm90")

    cfg_small = select_analytical_tile_config(
        TileKernelSpec("swiglu_gemm", m=32, n=2816, k=1024, target=sm86)
    )
    assert cfg_small.block_m == 32
    assert cfg_small.source == "analytical"

    cfg_med = select_analytical_tile_config(
        TileKernelSpec("swiglu_gemm", m=512, n=5632, k=2048, target=sm86)
    )
    assert (cfg_med.block_m, cfg_med.block_n, cfg_med.block_k, cfg_med.num_stages) == (64, 64, 32, 4)

    cfg_vis = select_analytical_tile_config(
        TileKernelSpec("swiglu_gemm", m=1024, n=4608, k=3584, has_bias=True, target=sm86)
    )
    assert (cfg_vis.block_m, cfg_vis.block_n, cfg_vis.block_k) == (64, 64, 64)

    cfg_hopper = select_analytical_tile_config(
        TileKernelSpec("swiglu_gemm", m=1024, n=5632, k=2048, target=sm90)
    )
    assert (cfg_hopper.block_m, cfg_hopper.block_n, cfg_hopper.block_k, cfg_hopper.num_warps) == (
        64,
        128,
        64,
        8,
    )


def test_pluggable_tile_provider_registry_and_cpu_dispatch() -> None:
    providers = list_tile_providers()
    names = [p.name for p in providers]
    assert "triton" in names and "mega_op" in names and "cutedsl" in names and "tilelang" in names

    # CPU resolves to MegaOpTileProvider cleanly.
    cpu_spec = TileKernelSpec("swiglu_gemm", m=8, n=64, k=32, dtype="float32", device_type="cpu")
    prov = resolve_tile_provider(cpu_spec)
    assert isinstance(prov, MegaOpTileProvider)

    x = tp.randn(8, 32)
    w_gu = tp.randn(128, 32) * 0.05
    b_gu = tp.randn(128) * 0.05
    out = dispatch_tile_kernel(cpu_spec, x, w_gu, bias=b_gu)
    gu = F.linear(x, w_gu, b_gu)
    ref = (gu[:, :64] * gu[:, :64].sigmoid()) * gu[:, 64:]
    assert _rel_err(out, ref) < 1e-5

    # Custom high-priority pluggable provider overrides default selection.
    calls = {"count": 0}

    class _CustomTileProvider(TileProvider):
        name = "test_custom_tile"
        priority = 999
        supported_ops = ("swiglu_gemm",)

        def is_available(self, spec: TileKernelSpec) -> bool:
            return spec.op_name == "swiglu_gemm" and spec.device_type == "cpu"

        def execute(self, spec: TileKernelSpec, *args, **kwargs) -> tp.Tensor:
            calls["count"] += 1
            return MegaOpTileProvider().execute(spec, *args, **kwargs)

    register_tile_provider(_CustomTileProvider())
    try:
        assert resolve_tile_provider(cpu_spec).name == "test_custom_tile"
        out2 = dispatch_tile_kernel(cpu_spec, x, w_gu, bias=b_gu)
        assert calls["count"] == 1
        assert _rel_err(out2, ref) < 1e-5
    finally:
        assert unregister_tile_provider("test_custom_tile") is True


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_cuda_triton_tile_provider_and_analytical_cold_start() -> None:
    dev = tp.device("cuda")
    h, inter, m = 512, 1024, 256
    spec = TileKernelSpec("swiglu_gemm", m=m, n=inter, k=h, dtype="bfloat16", has_bias=True, device_type="cuda")
    prov = resolve_tile_provider(spec)
    assert isinstance(prov, TritonTileProvider)

    x = tp.randn(m, h, device=dev, dtype=tp.bfloat16)
    w_gu = tp.randn(2 * inter, h, device=dev, dtype=tp.bfloat16) * 0.05
    b_gu = tp.randn(2 * inter, device=dev, dtype=tp.bfloat16) * 0.05

    with tp.inference_mode():
        out = dispatch_tile_kernel(spec, x, w_gu, bias=b_gu)
        gu = F.linear(x, w_gu, b_gu)
        ref = (gu[:, :inter] * gu[:, :inter].sigmoid()) * gu[:, inter:]
    tp.cuda.synchronize()
    assert tuple(out.shape) == (m, inter)
    assert _rel_err(out, ref) <= 2e-2


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_batched_decode_rmsnorm_swiglu_inside_accelerator_graph() -> None:
    dev = tp.device("cuda")
    h, inter = 512, 1024
    rms_w = tp.nn.Parameter(tp.ones(h, device=dev, dtype=tp.bfloat16))
    w1 = tp.nn.Parameter(tp.randn(2 * inter, h, device=dev, dtype=tp.bfloat16) * 0.05)
    w2 = tp.nn.Parameter(tp.randn(h, inter, device=dev, dtype=tp.bfloat16) * 0.05)

    def rms_swiglu_res(x, rms_w, w1, w2):
        xf = x.float()
        xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(tp.bfloat16) * rms_w
        gu = F.linear(xn, w1)
        g = gu[:, :inter]
        u = gu[:, inter:]
        return x + F.linear((g * g.sigmoid()) * u, w2)

    compiled = tp.compile(
        rms_swiglu_res,
        backend="stax",
        dynamic=True,
        strict_native=True,
        options={"stax.megakernel": True},
    )

    # Verify B=1, 4, 8, 16 continuous-batching decode buckets inside tp.accelerator.Graph().
    for batch_size in (1, 4, 8, 16):
        x = tp.randn(batch_size, h, device=dev, dtype=tp.bfloat16)
        with tp.inference_mode():
            ref = rms_swiglu_res(x, rms_w, w1, w2)
        pool = tp.accelerator.graph_pool_handle(dev)
        stream = tp.cuda.Stream()
        cur = tp.cuda.current_stream()
        stream.wait_stream(cur)
        with tp.cuda.stream(stream), tp.inference_mode():
            for _ in range(2):
                _ = compiled(x, rms_w, w1, w2)
        stream.synchronize()
        cur.wait_stream(stream)
        g_obj = tp.accelerator.Graph(device=dev)
        with tp.accelerator.graph(g_obj, pool=pool, stream=stream), tp.inference_mode():
            g_out = compiled(x, rms_w, w1, w2)
        with tp.cuda.stream(stream):
            g_obj.replay()
        stream.synchronize()
        assert tuple(g_out.shape) == (batch_size, h)
        assert _rel_err(g_out, ref) <= 2e-2
        del g_out
        g_obj.reset()
        cur.wait_stream(stream)
    gc.collect()
    tp.cuda.empty_cache()
