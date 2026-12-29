"""Phase C convergence tests: dynamic shapes, vision/MLP elevation, batched B>=1 & multi-backend TargetSpec."""

from __future__ import annotations

import gc
import math

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F

from tensorplay.compiler.backends.stax.graph_artifact_cache import region_key
from tensorplay.compiler.backends.stax.programs.megakernel_codegen import (
    fused_swiglu_gemm,
)
from tensorplay.compiler.backends.stax.programs.pattern_elevation import (
    resolve_megakernel_backend,
    try_elevate_megakernel,
)
from tensorplay.compiler.backends.stax.target_registry import get_target_spec


def _rel_err(actual: tp.Tensor, expected: tp.Tensor) -> float:
    diff = float((actual.float() - expected.float()).abs().max())
    scale = max(float(expected.float().abs().max()), 1.0)
    return diff / scale


def _cuda_available() -> bool:
    return bool(tp.cuda.is_available())


# ---------------------------------------------------------------------------
# 1. Dynamic Shapes (Vision 4D spatial, 3D ViT LayerNorm, Swin roll, SDPA)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _cuda_available(), reason="requires CUDA")
def test_dynamic_conv2d_square_to_nonsquare_no_recompile() -> None:
    dev = tp.device("cuda")
    w = tp.nn.Parameter(tp.randn(32, 16, 3, 3, device=dev, dtype=tp.bfloat16) * 0.05)
    b = tp.nn.Parameter(tp.zeros(32, device=dev, dtype=tp.bfloat16))

    def conv_gelu(x, w, b):
        return F.gelu(F.conv2d(x, w, b, padding=1))

    compiled = tp.compile(conv_gelu, backend="stax", dynamic=True, strict_native=True)

    # First call has H == W == out_channels == 32; subsequent calls vary B, H, W independently.
    shapes = [(2, 16, 32, 32), (2, 16, 64, 48), (4, 16, 28, 28), (3, 16, 17, 29)]
    cache_sizes: list[int] = []
    for shape in shapes:
        x = tp.randn(*shape, device=dev, dtype=tp.bfloat16)
        with tp.inference_mode():
            ref = conv_gelu(x, w, b)
            out = compiled(x, w, b)
        tp.cuda.synchronize()
        assert tuple(out.shape) == tuple(ref.shape)
        assert _rel_err(out, ref) <= 2e-2
        cache_sizes.append(len(getattr(compiled, "_tensorplay_cache", {})))

    assert cache_sizes[0] == 1
    assert all(sz == 1 for sz in cache_sizes)


@pytest.mark.skipif(not _cuda_available(), reason="requires CUDA")
def test_dynamic_vit_layernorm_mlp_block_no_recompile() -> None:
    dev = tp.device("cuda")
    ln_w = tp.nn.Parameter(tp.ones(256, device=dev, dtype=tp.bfloat16))
    ln_b = tp.nn.Parameter(tp.zeros(256, device=dev, dtype=tp.bfloat16))
    fc1_w = tp.nn.Parameter(tp.randn(512, 256, device=dev, dtype=tp.bfloat16) * 0.05)
    fc1_b = tp.nn.Parameter(tp.zeros(512, device=dev, dtype=tp.bfloat16))
    fc2_w = tp.nn.Parameter(tp.randn(256, 512, device=dev, dtype=tp.bfloat16) * 0.05)
    fc2_b = tp.nn.Parameter(tp.zeros(256, device=dev, dtype=tp.bfloat16))

    def vit_block(x, ln_w, ln_b, fc1_w, fc1_b, fc2_w, fc2_b):
        h = F.layer_norm(x, (256,), ln_w, ln_b)
        h = F.linear(F.gelu(F.linear(h, fc1_w, fc1_b)), fc2_w, fc2_b)
        return x + h

    compiled = tp.compile(vit_block, backend="stax", dynamic=True, strict_native=True)

    # Guard must not pin B or N (s0 == 2 / s1 == 196) or alias N == C == 256.
    for shape in [(2, 196, 256), (2, 576, 256), (4, 256, 256), (3, 77, 256)]:
        x = tp.randn(*shape, device=dev, dtype=tp.bfloat16)
        with tp.inference_mode():
            ref = vit_block(x, ln_w, ln_b, fc1_w, fc1_b, fc2_w, fc2_b)
            out = compiled(x, ln_w, ln_b, fc1_w, fc1_b, fc2_w, fc2_b)
        tp.cuda.synchronize()
        assert tuple(out.shape) == tuple(ref.shape)
        assert _rel_err(out, ref) <= 2e-2

    # Inspect the cached input guard and confirm batch/seq dims are not pinned.
    for cached in getattr(compiled, "_tensorplay_cache", {}).values():
        for cell in getattr(cached, "__closure__", None) or ():
            ig = getattr(cell.cell_contents, "_tensorplay_input_guard", None)
            if ig is not None and getattr(ig, "source", None):
                assert "s0 == 2" not in ig.source
                assert "s1 == 196" not in ig.source


@pytest.mark.skipif(not _cuda_available(), reason="requires CUDA")
def test_dynamic_swin_roll_and_sdpa_symbolic_shapes() -> None:
    dev = tp.device("cuda")

    def roll_res(x):
        return tp.roll(x, shifts=(-3, -3), dims=(2, 3)) + x

    c_roll = tp.compile(roll_res, backend="stax", dynamic=True, strict_native=True)
    for shape in [(2, 16, 32, 32), (2, 16, 64, 48), (4, 16, 20, 24)]:
        x = tp.randn(*shape, device=dev, dtype=tp.bfloat16)
        with tp.inference_mode():
            ref = roll_res(x)
            out = c_roll(x)
        tp.cuda.synchronize()
        assert tuple(out.shape) == tuple(ref.shape)
        assert _rel_err(out, ref) <= 1e-3

    def sdpa_fn(q, k, v):
        return F.scaled_dot_product_attention(q, k, v)

    c_sdpa = tp.compile(sdpa_fn, backend="stax", dynamic=True, strict_native=True)
    for shape in [(2, 4, 64, 32), (2, 4, 128, 32), (3, 4, 48, 32)]:
        q = tp.randn(*shape, device=dev, dtype=tp.bfloat16)
        k = tp.randn(*shape, device=dev, dtype=tp.bfloat16)
        v = tp.randn(*shape, device=dev, dtype=tp.bfloat16)
        with tp.inference_mode():
            ref = sdpa_fn(q, k, v)
            out = c_sdpa(q, k, v)
        tp.cuda.synchronize()
        assert tuple(out.shape) == tuple(ref.shape)
        assert _rel_err(out, ref) <= 2e-2


def test_dynamic_graph_artifact_cache_key_reuses_across_activation_shapes() -> None:
    from tensorplay.graph import Graph, GraphModule

    g = Graph()
    x_node = g.placeholder("x")
    w_node = g.placeholder("w")
    out_node = g.call_function(F.linear, (x_node, w_node))
    g.output(out_node)
    gm = GraphModule(tp.nn.Module(), g)

    w = tp.nn.Parameter(tp.randn(64, 32))
    x1 = tp.randn(16, 32)
    x2 = tp.randn(64, 32)

    k_dyn_1 = region_key(
        gm,
        [x1, w],
        is_inference=True,
        is_backward=False,
        aot_mode=False,
        use_cuda_codegen=False,
        dynamic=True,
    )
    k_dyn_2 = region_key(
        gm,
        [x2, w],
        is_inference=True,
        is_backward=False,
        aot_mode=False,
        use_cuda_codegen=False,
        dynamic=True,
    )
    k_stat_1 = region_key(
        gm,
        [x1, w],
        is_inference=True,
        is_backward=False,
        aot_mode=False,
        use_cuda_codegen=False,
        dynamic=False,
    )
    k_stat_2 = region_key(
        gm,
        [x2, w],
        is_inference=True,
        is_backward=False,
        aot_mode=False,
        use_cuda_codegen=False,
        dynamic=False,
    )
    assert k_dyn_1 is not None
    assert k_dyn_1 == k_dyn_2
    assert k_stat_1 != k_stat_2


# ---------------------------------------------------------------------------
# 2. Fused SwiGLU GEMM & Pattern Elevation (B>=1, Bias, FP16/BF16, 3D, Multi-Backend)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.skipif(not _cuda_available(), reason="requires CUDA")
def test_fused_swiglu_gemm_bias_dtypes_and_3d(dtype: tp.dtype, has_bias: bool) -> None:
    dev = tp.device("cuda")
    h, inter = 256, 512
    w_gu = tp.randn(2 * inter, h, device=dev, dtype=dtype) * 0.05
    b_gu = tp.randn(2 * inter, device=dev, dtype=dtype) * 0.05 if has_bias else None

    for shape in [(64, h), (137, h), (2, 48, h)]:
        x = tp.randn(*shape, device=dev, dtype=dtype)
        with tp.inference_mode():
            out = fused_swiglu_gemm(x, w_gu, bias=b_gu)
            gu = F.linear(x, w_gu, b_gu)
            g, u = gu[..., :inter], gu[..., inter:]
            ref = (g * g.sigmoid()) * u
        tp.cuda.synchronize()
        assert tuple(out.shape) == tuple(ref.shape)
        assert out.dtype == dtype
        tol = 2e-2 if dtype == tp.bfloat16 else 5e-3
        assert _rel_err(out, ref) <= tol


def test_fused_swiglu_gemm_portable_cpu_fallback() -> None:
    h, inter = 64, 128
    x = tp.randn(2, 12, h, dtype=tp.float32)
    w_gu = tp.randn(2 * inter, h, dtype=tp.float32) * 0.05
    b_gu = tp.randn(2 * inter, dtype=tp.float32) * 0.05
    out = fused_swiglu_gemm(x, w_gu, bias=b_gu)
    gu = F.linear(x, w_gu, b_gu)
    ref = (gu[..., :inter] * gu[..., :inter].sigmoid()) * gu[..., inter:]
    assert tuple(out.shape) == (2, 12, inter)
    assert _rel_err(out, ref) < 1e-5


@pytest.mark.skipif(not _cuda_available(), reason="requires CUDA")
def test_dynamic_megakernel_swiglu_continuum_b1_to_prefill_and_bias_3d() -> None:
    dev = tp.device("cuda")
    h, inter = 256, 512
    w1 = tp.nn.Parameter(tp.randn(2 * inter, h, device=dev, dtype=tp.bfloat16) * 0.05)
    w2 = tp.nn.Parameter(tp.randn(h, inter, device=dev, dtype=tp.bfloat16) * 0.05)

    def mlp(x, w1, w2):
        gu = F.linear(x, w1)
        g, u = gu.chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, w2)

    compiled = tp.compile(
        mlp,
        backend="stax",
        dynamic=True,
        strict_native=True,
        options={"stax.megakernel": True},
    )
    # Every batch tier (B=1 cooperative, B=8/16 Tensor Core batched, B=64/257 prefill)
    # executes through ONE compiled artifact without recompilation.
    for tokens in (64, 1, 8, 16, 257, 33):
        x = tp.randn(tokens, h, device=dev, dtype=tp.bfloat16)
        with tp.inference_mode():
            ref = mlp(x, w1, w2)
            out = compiled(x, w1, w2)
        tp.cuda.synchronize()
        assert tuple(out.shape) == (tokens, h)
        assert _rel_err(out, ref) <= 2e-2
    assert len(getattr(compiled, "_tensorplay_cache", {})) == 1

    # 3D Vision MLP with biases
    b1 = tp.nn.Parameter(tp.randn(2 * inter, device=dev, dtype=tp.bfloat16) * 0.05)
    b2 = tp.nn.Parameter(tp.randn(h, device=dev, dtype=tp.bfloat16) * 0.05)

    def vision_mlp(x, w1, b1, w2, b2):
        gu = F.linear(x, w1, b1)
        g = gu[..., :inter]
        u = gu[..., inter:]
        return F.linear((g * g.sigmoid()) * u, w2, b2)

    c_vis = tp.compile(
        vision_mlp,
        backend="stax",
        dynamic=True,
        strict_native=True,
        options={"stax.megakernel": True},
    )
    for shape in [(2, 64, h), (4, 196, h), (1, 32, h)]:
        x = tp.randn(*shape, device=dev, dtype=tp.bfloat16)
        with tp.inference_mode():
            ref = vision_mlp(x, w1, b1, w2, b2)
            out = c_vis(x, w1, b1, w2, b2)
        tp.cuda.synchronize()
        assert tuple(out.shape) == shape
        assert _rel_err(out, ref) <= 2e-2


def test_batched_moe_and_transformer_elevation_cpu_and_target_spec() -> None:
    # 1. Verify TargetSpec dispatch across all hardware families.
    for target_name, dev_str, expect_coop in [
        ("ascend-910b", "npu", False),
        ("moore-s4000", "musa", False),
        ("cambricon-mlu590", "mlu", False),
        ("enflame-s60", "gcu", False),
        ("cpu-x86", "cpu", False),
    ]:
        try:
            spec = get_target_spec(target_name)
        except Exception:
            spec = None
        plan = resolve_megakernel_backend(dev_str, target=spec)
        assert plan.use_triton_cooperative is expect_coop
        assert plan.mega_backend == dev_str

    if _cuda_available():
        cuda_plan = resolve_megakernel_backend(tp.device("cuda"))
        assert cuda_plan.use_triton_fused_gemm is True
        assert cuda_plan.mega_backend == "cuda"

    # 2. Verify B > 1 batched SwiGLU elevation on CPU routes through tensorplay.ops.mega.
    h, inter = 64, 128
    w1 = tp.nn.Parameter(tp.randn(2 * inter, h) * 0.05)
    b1 = tp.nn.Parameter(tp.randn(2 * inter) * 0.05)
    w2 = tp.nn.Parameter(tp.randn(h, inter) * 0.05)
    b2 = tp.nn.Parameter(tp.randn(h) * 0.05)

    def cpu_mlp(x, w1, b1, w2, b2):
        gu = F.linear(x, w1, b1)
        g, u = gu.chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, w2, b2)

    c_cpu = tp.compile(
        cpu_mlp,
        backend="stax",
        dynamic=True,
        strict_native=True,
        options={"stax.megakernel": True},
    )
    for shape in [(4, h), (1, h), (9, h)]:
        x = tp.randn(*shape)
        with tp.inference_mode():
            ref = cpu_mlp(x, w1, b1, w2, b2)
            out = c_cpu(x, w1, b1, w2, b2)
        assert tuple(out.shape) == shape
        assert _rel_err(out, ref) < 1e-4

    # 3. Verify B > 1 Sparse MoE elevation directly via GraphModule + try_elevate_megakernel.
    from tensorplay.graph import Graph, GraphModule

    e_cnt, top_k, i_moe = 4, 2, 32
    x_moe = tp.randn(3, h)
    w_router = tp.randn(e_cnt, h) * 0.05
    w_gu_e = tp.randn(e_cnt, 2 * i_moe, h) * 0.05
    w_dn_e = tp.randn(e_cnt, h, i_moe) * 0.05

    g_moe = Graph()
    nx = g_moe.placeholder("x")
    nwr = g_moe.placeholder("w_router")
    nwgu = g_moe.placeholder("w_gu")
    nwdn = g_moe.placeholder("w_dn")
    nlog = g_moe.call_function(F.linear, (nx, nwr))
    nprob = g_moe.call_function(tp.softmax, (nlog, -1))
    ntopk = g_moe.call_function(tp.topk, (nprob, top_k))
    g_moe.output(ntopk)
    gm_moe = GraphModule(tp.nn.Module(), g_moe)

    elevated_moe = try_elevate_megakernel(
        gm_moe, [x_moe, w_router, w_gu_e, w_dn_e], training=False
    )
    assert elevated_moe is not None
    assert "batched_sparse_moe" in getattr(elevated_moe, "_stax_megakernel_tier", "")
    moe_out = elevated_moe(x_moe, w_router, w_gu_e, w_dn_e)
    assert tuple(moe_out.shape) == (3, h)

    # 4. Verify B > 1 GQA Transformer Decoder Layer elevation on CPU.
    hq, hkv, d = 4, 2, 16
    assert h == hq * d
    max_seq = 16
    x_tf = tp.randn(3, h)
    n1_w = tp.ones(h)
    w_qkv = tp.randn((hq + 2 * hkv) * d, h) * 0.05
    cos = tp.ones(d // 2)
    sin = tp.zeros(d // 2)
    k_cache = tp.zeros(max_seq, hkv, d)
    v_cache = tp.zeros(max_seq, hkv, d)
    w_o = tp.randn(h, hq * d) * 0.05
    n2_w = tp.ones(h)
    w_gu_t = tp.randn(2 * inter, h) * 0.05
    w_dn_t = tp.randn(h, inter) * 0.05

    g_tf = Graph()
    p_x = g_tf.placeholder("x")
    p_n1 = g_tf.placeholder("n1")
    p_qkv = g_tf.placeholder("wqkv")
    p_cos = g_tf.placeholder("cos")
    p_sin = g_tf.placeholder("sin")
    p_kc = g_tf.placeholder("kc")
    p_vc = g_tf.placeholder("vc")
    p_wo = g_tf.placeholder("wo")
    p_n2 = g_tf.placeholder("n2")
    p_wgu = g_tf.placeholder("wgu")
    p_wdn = g_tf.placeholder("wdn")
    p_pos = g_tf.placeholder("pos")
    # Minimal canonical op markers recognized by match_transformer_layer_graph_module
    r1 = g_tf.call_function(tp.rsqrt, (p_x,))
    l1 = g_tf.call_function(F.linear, (r1, p_qkv))
    sm = g_tf.call_function(tp.softmax, (l1, -1))
    l2 = g_tf.call_function(F.linear, (sm, p_wo))
    r2 = g_tf.call_function(tp.rsqrt, (l2,))
    l3 = g_tf.call_function(F.linear, (r2, p_wgu))
    l4 = g_tf.call_function(F.linear, (l3, p_wdn))
    g_tf.output(l4)
    gm_tf = GraphModule(tp.nn.Module(), g_tf)

    tf_inputs = [
        x_tf, n1_w, w_qkv, cos, sin, k_cache, v_cache, w_o, n2_w, w_gu_t, w_dn_t, 2
    ]
    elevated_tf = try_elevate_megakernel(gm_tf, tf_inputs, training=False)
    assert elevated_tf is not None
    assert "batched_transformer" in getattr(elevated_tf, "_stax_megakernel_tier", "")
    tf_out = elevated_tf(*tf_inputs)
    assert tuple(tf_out.shape) == (3, h)
    # Verify KV cache rows [2..4] were populated for B=3 tokens.
    assert float(k_cache[2:5].abs().sum()) > 0.0
    assert float(v_cache[2:5].abs().sum()) > 0.0


@pytest.mark.skipif(not _cuda_available(), reason="requires CUDA")
def test_stax_megakernel_shared_arena_bounds_multilayer_vram() -> None:
    dev = tp.device("cuda")
    h, inter, tok = 1024, 2816, 1024
    layers = [
        (
            tp.nn.Parameter(tp.randn(2 * inter, h, device=dev, dtype=tp.bfloat16) * 0.05),
            tp.nn.Parameter(tp.randn(h, inter, device=dev, dtype=tp.bfloat16) * 0.05),
        )
        for _ in range(4)
    ]

    def mlp(x, w1, w2):
        gu = F.linear(x, w1)
        g, u = gu.chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, w2)

    gc.collect()
    tp.cuda.empty_cache()
    tp.cuda.synchronize()
    mem_before = tp.cuda.memory_allocated()

    compiled = tp.compile(
        mlp,
        backend="stax",
        dynamic=True,
        strict_native=True,
        options={"stax.megakernel": True},
    )
    x = tp.randn(tok, h, device=dev, dtype=tp.bfloat16)
    with tp.inference_mode():
        cur = x
        for w1, w2 in layers:
            cur = compiled(cur, w1, w2)
    del cur, x
    gc.collect()
    tp.cuda.synchronize()
    mem_growth = tp.cuda.memory_allocated() - mem_before
    # Shared scratch arena is ~5.8 MB (well below the legacy 400-900 MB per-artifact blowup).
    assert mem_growth < 64 * 1024 * 1024
