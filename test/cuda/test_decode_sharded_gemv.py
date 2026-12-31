"""Tests for native CUDA wave-aligned sharded-norm decode GEMV kernels & Stax elevation."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F


requires_cuda = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")


@requires_cuda
@pytest.mark.parametrize("dtype,tol", [(tp.bfloat16, 2.5e-2), (tp.float16, 1.5e-2)])
@pytest.mark.parametrize("batch,H,I", [(1, 1024, 3072), (4, 512, 1536), (1, 2048, 8192)])
def test_sharded_decode_gemv_chain_and_proj_accuracy(dtype, tol, batch, H, I):
    tp.manual_seed(7)
    x = tp.randn(batch, H, device="cuda", dtype=dtype)
    rw = tp.randn(H, device="cuda", dtype=dtype) * 0.1 + 1.0
    w_gu = tp.randn(2 * I, H, device="cuda", dtype=dtype) * 0.02
    w_dn = tp.randn(H, I, device="cuda", dtype=dtype) * 0.02
    w_qkv = tp.randn(3 * H, H, device="cuda", dtype=dtype) * 0.02

    def ref_layer(inp):
        xn = F.rms_norm(inp, (H,), weight=rw, eps=1e-6)
        h = tp.silu_and_mul(F.linear(xn, w_gu))
        return F.linear(h, w_dn) + inp

    with tp.inference_mode():
        y0_ref = ref_layer(x)
        y1_ref = ref_layer(y0_ref)
        qkv_ref = F.linear(F.rms_norm(y0_ref, (H,), weight=rw, eps=1e-6), w_qkv)

        h0 = tp._C._cuda_rms_gate_up_swiglu_gemv(x, rw, w_gu, None, None, 1e-6, True)
        y0, sq0 = tp._C._cuda_gemv_residual_norm_stats(h0, w_dn, x, None, None, True)
        h1 = tp._C._cuda_rms_gate_up_swiglu_gemv(y0, rw, w_gu, sq0, None, 1e-6, True)
        y1, _ = tp._C._cuda_gemv_residual_norm_stats(h1, w_dn, y0, None, None, False)
        qkv = tp._C._cuda_rms_proj_gemv(y0, rw, w_qkv, sq0, None, 1e-6, True)

    for got, ref in ((y0, y0_ref), (y1, y1_ref), (qkv, qkv_ref)):
        rel = (got.float() - ref.float()).abs().max().item() / max(
            ref.float().abs().max().item(), 1.0
        )
        assert rel < tol


@requires_cuda
def test_sharded_decode_mlp_and_multilayer_cudagraph_safe():
    from tensorplay.compiler.backends.stax.programs import (
        ShardedDecodeMLP,
        ShardedMultiLayerMLP,
    )

    tp.manual_seed(11)
    L, H, I = 4, 1024, 3072
    x = tp.randn(1, H, device="cuda", dtype=tp.bfloat16)
    rms_s = tp.randn(L, H, device="cuda", dtype=tp.bfloat16) * 0.1 + 1.0
    gu_s = tp.randn(L, 2 * I, H, device="cuda", dtype=tp.bfloat16) * 0.02
    dn_s = tp.randn(L, H, I, device="cuda", dtype=tp.bfloat16) * 0.02

    single = ShardedDecodeMLP(H, I, eps=1e-6)
    multi = ShardedMultiLayerMLP(L, H, I, eps=1e-6)
    out_buf = tp.empty_like(x)

    with tp.inference_mode():
        # Reference 4-layer stack
        ref = x
        for l in range(L):
            xn = F.rms_norm(ref, (H,), weight=rms_s[l], eps=1e-6)
            ref = F.linear(tp.silu_and_mul(F.linear(xn, gu_s[l])), dn_s[l]) + ref

        # Single-layer sharded check
        y0 = single(x, gu_s[0], dn_s[0], rms_s[0])
        ref0 = F.linear(
            tp.silu_and_mul(F.linear(F.rms_norm(x, (H,), weight=rms_s[0], eps=1e-6), gu_s[0])),
            dn_s[0],
        ) + x
        assert (y0.float() - ref0.float()).abs().max().item() / max(
            ref0.float().abs().max().item(), 1.0
        ) < 2e-2

        # Multi-layer inside CUDA Graph
        multi(x, rms_s, gu_s, dn_s, out=out_buf)
        tp.cuda.synchronize()
        g = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g):
            multi(x, rms_s, gu_s, dn_s, out=out_buf)
        g.replay()
        tp.cuda.synchronize()
        rel = (out_buf.float() - ref.float()).abs().max().item() / max(
            ref.float().abs().max().item(), 1.0
        )
        assert rel < 2.5e-2


@requires_cuda
@pytest.mark.parametrize(
    "H,HQ,HKV,D,I",
    [(2048, 32, 8, 64, 8192), (1024, 8, 2, 128, 3072)],
)
def test_sharded_decode_transformer_layer_multistep_single_cudagraph(H, HQ, HKV, D, I):
    """One captured CUDA Graph decodes multiple steps by updating GPU pos_tensor."""
    import math
    from tensorplay.compiler.backends.stax.programs import (
        ShardedDecodeTransformerLayer,
        TransformerLayerConfig,
    )

    tp.manual_seed(19)
    max_seq = 64
    cfg = TransformerLayerConfig(
        hidden_size=H, num_q_heads=HQ, num_kv_heads=HKV, head_dim=D, intermediate_size=I
    )
    runner = ShardedDecodeTransformerLayer(cfg, dtype=tp.bfloat16)

    norm1_w = tp.randn(H, device="cuda", dtype=tp.bfloat16) * 0.1 + 1.0
    norm2_w = tp.randn(H, device="cuda", dtype=tp.bfloat16) * 0.1 + 1.0
    w_qkv = tp.randn((HQ + 2 * HKV) * D, H, device="cuda", dtype=tp.bfloat16) * 0.02
    w_o = tp.randn(H, HQ * D, device="cuda", dtype=tp.bfloat16) * 0.02
    w_gu = tp.randn(2 * I, H, device="cuda", dtype=tp.bfloat16) * 0.02
    w_dn = tp.randn(H, I, device="cuda", dtype=tp.bfloat16) * 0.02

    half_d = D // 2
    angles = tp.randn(max_seq, half_d, device="cuda", dtype=tp.float32)
    cos_tbl = tp.cos(angles).to(tp.bfloat16)
    sin_tbl = tp.sin(angles).to(tp.bfloat16)

    k_cache_ref = tp.zeros(max_seq, HKV, D, device="cuda", dtype=tp.bfloat16)
    v_cache_ref = tp.zeros(max_seq, HKV, D, device="cuda", dtype=tp.bfloat16)
    k_cache_nat = tp.zeros(max_seq, HKV, D, device="cuda", dtype=tp.bfloat16)
    v_cache_nat = tp.zeros(max_seq, HKV, D, device="cuda", dtype=tp.bfloat16)

    def ref_step(x_in, pos_i):
        xn = F.rms_norm(x_in, (H,), weight=norm1_w, eps=1e-6)
        qkv = F.linear(xn, w_qkv).view(-1)
        q = qkv[: HQ * D].view(HQ, D).float()
        k = qkv[HQ * D : (HQ + HKV) * D].view(HKV, D).float()
        v = qkv[(HQ + HKV) * D :].view(HKV, D)
        c = cos_tbl[pos_i].float()[None, :]
        s = sin_tbl[pos_i].float()[None, :]
        q_rot = tp.cat([q[:, :half_d] * c - q[:, half_d:] * s, q[:, half_d:] * c + q[:, :half_d] * s], dim=-1).to(tp.bfloat16)
        k_rot = tp.cat([k[:, :half_d] * c - k[:, half_d:] * s, k[:, half_d:] * c + k[:, :half_d] * s], dim=-1).to(tp.bfloat16)
        k_cache_ref[pos_i] = k_rot
        v_cache_ref[pos_i] = v
        # GQA attention
        q4 = q_rot.view(1, HQ, 1, D)
        k4 = k_cache_ref[: pos_i + 1].transpose(0, 1).unsqueeze(0)
        v4 = v_cache_ref[: pos_i + 1].transpose(0, 1).unsqueeze(0)
        attn = F.scaled_dot_product_attention(q4, k4, v4, is_causal=False, enable_gqa=True)
        x_mid = F.linear(attn.reshape(1, HQ * D), w_o) + x_in
        xn2 = F.rms_norm(x_mid, (H,), weight=norm2_w, eps=1e-6)
        h = tp.silu_and_mul(F.linear(xn2, w_gu))
        return F.linear(h, w_dn) + x_mid

    x_buf = tp.randn(1, H, device="cuda", dtype=tp.bfloat16)
    out_buf = tp.empty_like(x_buf)
    pos_buf = tp.zeros(1, device="cuda", dtype=tp.int32)

    with tp.inference_mode():
        # Warmup at pos=0, then capture ONE graph parameterized by pos_buf
        runner(
            x_buf, norm1_w, w_qkv, cos_tbl, sin_tbl, k_cache_nat, v_cache_nat,
            w_o, norm2_w, w_gu, w_dn, pos_buf, out=out_buf, emit_sharded_sq=True,
        )
        tp.cuda.synchronize()
        g = tp.cuda.CUDAGraph()
        with tp.cuda.graph(g):
            runner(
                x_buf, norm1_w, w_qkv, cos_tbl, sin_tbl, k_cache_nat, v_cache_nat,
                w_o, norm2_w, w_gu, w_dn, pos_buf, out=out_buf, emit_sharded_sq=True,
            )
        tp.cuda.synchronize()

        # Replay the exact same CUDA Graph across 10 incrementing positions (0..9)!
        for step in range(10):
            x_step = tp.randn(1, H, device="cuda", dtype=tp.bfloat16)
            x_buf.copy_(x_step)
            pos_buf.fill_(step)
            g.replay()
            y_ref = ref_step(x_step, step)
            tp.cuda.synchronize()
            rel = (out_buf.float() - y_ref.float()).abs().max().item() / max(
                y_ref.float().abs().max().item(), 1.0
            )
            assert rel < 2.5e-2, f"step {step} rel={rel}"

