#!/usr/bin/env python3
"""Operator and compiler benchmark suite for the Hygon DCU (DTK/HIP) backend.

Measures steady-state device latency and throughput using HIP events across
GEMM, memory-bound elementwise/reduction/normalization ops, Conv2d, native
wave64 FlashAttention-2 (MHA & GQA), FP8 ``_scaled_mm``, HIP Graph replay,
and Stax Gen-3 compiled SwiGLU MLP execution:

    python3 benchmark/bench_dcu_ops.py
    python3 benchmark/bench_dcu_ops.py --device dcu --iters 50 --warmup 10
    python3 benchmark/bench_dcu_ops.py --json /tmp/dcu_bench.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F


def time_device_ms(fn, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    tp.cuda.synchronize()
    start = tp.cuda.Event(enable_timing=True)
    end = tp.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    tp.cuda.synchronize()
    return float(start.elapsed_time(end)) / iters


def time_host_us(fn, *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    tp.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    tp.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, dcu, or cuda")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--skip-fp8", action="store_true")
    parser.add_argument("--skip-stax", action="store_true")
    parser.add_argument("--json", default="", help="optional path to write JSON metrics")
    args = parser.parse_args()

    dev = (
        ("dcu" if (hasattr(tp, "dcu") and tp.dcu.is_available()) else "cuda")
        if args.device == "auto"
        else args.device
    )
    props = tp.cuda.get_device_properties(0)
    print(
        f"DCU benchmark | device={dev} | hw={props.name} | "
        f"gcnArchName={getattr(props, 'gcnArchName', '')} | "
        f"dtk={getattr(tp.version, 'dcu', None)} | warmup={args.warmup} iters={args.iters}",
        flush=True,
    )

    results: list[dict[str, Any]] = []

    def run_case(
        name: str,
        family: str,
        fn,
        *,
        nbytes: int = 0,
        flops: int = 0,
    ) -> None:
        try:
            ms = time_device_ms(fn, warmup=args.warmup, iters=args.iters)
            if flops:
                rate = flops / (ms * 1e-3) / 1e12
                unit = "TFLOPS"
            else:
                rate = nbytes / (ms * 1e-3) / 1e9
                unit = "GB/s"
            print(f"{name:<42} {ms:>9.4f} ms  {rate:>9.2f} {unit:<7} [{family}]", flush=True)
            results.append(
                {
                    "name": name,
                    "family": family,
                    "ms": round(ms, 5),
                    "rate": round(rate, 3),
                    "unit": unit,
                }
            )
        except Exception as exc:
            print(f"{name:<42} {'ERROR':>9}     {type(exc).__name__}: {exc}", flush=True)
            results.append({"name": name, "family": family, "error": f"{type(exc).__name__}: {exc}"})

    # -- 1. GEMM (4096x4096) & BMM ----------------------------------------
    m_f32 = tp.randn(4096, 4096, device=dev, dtype=tp.float32)
    m_f16 = m_f32.to(tp.float16)
    m_bf16 = m_f32.to(tp.bfloat16)
    gemm_flops = 2 * (4096 ** 3)
    run_case("gemm 4096x4096 fp32", "blas", lambda: tp.mm(m_f32, m_f32), flops=gemm_flops)
    run_case("gemm 4096x4096 fp16", "blas", lambda: tp.mm(m_f16, m_f16), flops=gemm_flops)
    run_case("gemm 4096x4096 bf16", "blas", lambda: tp.mm(m_bf16, m_bf16), flops=gemm_flops)

    bm1 = tp.randn(8, 1024, 1024, device=dev, dtype=tp.bfloat16)
    bm2 = tp.randn(8, 1024, 1024, device=dev, dtype=tp.bfloat16)
    run_case("bmm 8x1024x1024 bf16", "blas", lambda: tp.bmm(bm1, bm2), flops=2 * 8 * (1024 ** 3))

    # -- 2. Memory-bound elementwise (16M FP32) ---------------------------
    n = 16 * 1024 * 1024
    a = tp.randn(n, device=dev, dtype=tp.float32)
    b = tp.randn(n, device=dev, dtype=tp.float32)
    out = tp.empty(n, device=dev, dtype=tp.float32)
    run_case("elemwise add 16M fp32", "memory", lambda: tp.add(a, b, out=out), nbytes=3 * 4 * n)
    run_case("elemwise copy 16M fp32", "memory", lambda: out.copy_(a), nbytes=2 * 4 * n)
    run_case("elemwise silu 16M fp32", "memory", lambda: F.silu(a), nbytes=2 * 4 * n)

    # -- 3. Softmax & RMSNorm (4096x4096) ---------------------------------
    sm = tp.randn(4096, 4096, device=dev, dtype=tp.float32)
    sm_bf16 = sm.to(tp.bfloat16)
    sm_fp16 = sm.to(tp.float16)
    w_f32 = tp.ones(4096, device=dev, dtype=tp.float32)
    w_bf16 = tp.ones(4096, device=dev, dtype=tp.bfloat16)
    w_fp16 = tp.ones(4096, device=dev, dtype=tp.float16)
    run_case("softmax 4096x4096 fp32", "norm", lambda: tp.softmax(sm, dim=-1), nbytes=2 * 4 * 4096 * 4096)
    run_case("rms_norm 4096x4096 fp32", "norm", lambda: F.rms_norm(sm, (4096,), w_f32, 1e-6), nbytes=2 * 4 * 4096 * 4096)
    run_case("rms_norm 4096x4096 bf16", "norm", lambda: F.rms_norm(sm_bf16, (4096,), w_bf16, 1e-6), nbytes=2 * 2 * 4096 * 4096)
    run_case("rms_norm 4096x4096 fp16", "norm", lambda: F.rms_norm(sm_fp16, (4096,), w_fp16, 1e-6), nbytes=2 * 2 * 4096 * 4096)

    # -- 4. SDPA MHA & GQA (matching reference shapes exactly) ------------
    for dt_name, dt in (("fp16", tp.float16), ("bf16", tp.bfloat16)):
        q = tp.randn(2, 8, 1024, 64, device=dev, dtype=dt)
        k = tp.randn(2, 8, 1024, 64, device=dev, dtype=dt)
        v = tp.randn(2, 8, 1024, 64, device=dev, dtype=dt)
        mha_flops = 4 * 2 * 8 * 1024 * 1024 * 64
        run_case(
            f"sdpa mha (2,8,1024,64) {dt_name} non-causal",
            "attention",
            lambda q=q, k=k, v=v: F.scaled_dot_product_attention(q, k, v, is_causal=False),
            flops=mha_flops,
        )
        run_case(
            f"sdpa mha (2,8,1024,64) {dt_name} causal",
            "attention",
            lambda q=q, k=k, v=v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
            flops=mha_flops // 2,
        )

        qg = tp.randn(2, 32, 1024, 64, device=dev, dtype=dt)
        kg = tp.randn(2, 8, 1024, 64, device=dev, dtype=dt)
        vg = tp.randn(2, 8, 1024, 64, device=dev, dtype=dt)
        gqa_flops = 4 * 2 * 32 * 1024 * 1024 * 64
        run_case(
            f"sdpa gqa (2,32/8,1024,64) {dt_name} causal",
            "attention",
            lambda qg=qg, kg=kg, vg=vg: F.scaled_dot_product_attention(
                qg, kg, vg, is_causal=True, enable_gqa=True
            ),
            flops=gqa_flops // 2,
        )

        q128 = tp.randn(2, 8, 1024, 128, device=dev, dtype=dt)
        k128 = tp.randn(2, 8, 1024, 128, device=dev, dtype=dt)
        v128 = tp.randn(2, 8, 1024, 128, device=dev, dtype=dt)
        run_case(
            f"sdpa mha (2,8,1024,128) {dt_name} causal",
            "attention",
            lambda q128=q128, k128=k128, v128=v128: F.scaled_dot_product_attention(
                q128, k128, v128, is_causal=True
            ),
            flops=2 * 2 * 8 * 1024 * 1024 * 128,
        )

    # -- 5. Native FP8 _scaled_mm -----------------------------------------
    if not args.skip_fp8:
        a8 = tp.randn(4096, 4096, device=dev).to(tp.float8_e4m3fn)
        b8 = tp.randn(4096, 4096, device=dev).to(tp.float8_e4m3fn).t().contiguous().t()
        sa_t = tp.tensor([1.0], device=dev, dtype=tp.float32)
        sb_t = tp.tensor([1.0], device=dev, dtype=tp.float32)
        run_case(
            "fp8 _scaled_mm 4096^3 tensorwise->bf16",
            "fp8",
            lambda: tp._scaled_mm(a8, b8, sa_t, sb_t, out_dtype=tp.bfloat16),
            flops=gemm_flops,
        )
        sa_r = tp.ones(4096, 1, device=dev, dtype=tp.float32)
        sb_r = tp.ones(1, 4096, device=dev, dtype=tp.float32)
        run_case(
            "fp8 _scaled_mm 4096^3 rowwise->bf16",
            "fp8",
            lambda: tp._scaled_mm(a8, b8, sa_r, sb_r, out_dtype=tp.bfloat16),
            flops=gemm_flops,
        )
        sa_b = tp.ones(4096, 4096 // 128, device=dev, dtype=tp.float32)
        sb_b = tp.ones(4096 // 128, 4096 // 128, device=dev, dtype=tp.float32)
        run_case(
            "fp8 _scaled_mm 4096^3 blockwise 1x128",
            "fp8",
            lambda: tp._scaled_mm(a8, b8, sa_b, sb_b, out_dtype=tp.bfloat16),
            flops=gemm_flops,
        )
        a8_1 = tp.randn(1, 4096, device=dev).to(tp.float8_e4m3fn)
        run_case(
            "fp8 _scaled_mm M=1x4096x4096 gemv",
            "fp8",
            lambda: tp._scaled_mm(a8_1, b8, sa_t, sb_t, out_dtype=tp.bfloat16),
            nbytes=4096 * 4096 + 4096 * 3,
        )

    # -- 6. Conv2d --------------------------------------------------------
    cx = tp.randn(8, 64, 56, 56, device=dev, dtype=tp.float32)
    cw = tp.randn(64, 64, 3, 3, device=dev, dtype=tp.float32)
    conv_flops = 2 * 8 * 64 * 64 * 56 * 56 * 9
    run_case("conv2d 8x64x56x56 k3 fp32", "conv", lambda: F.conv2d(cx, cw, padding=1), flops=conv_flops)
    cx16 = cx.to(tp.bfloat16)
    cw16 = cw.to(tp.bfloat16)
    run_case("conv2d 8x64x56x56 k3 bf16", "conv", lambda: F.conv2d(cx16, cw16, padding=1), flops=conv_flops)

    # -- 7. HIP Graph launch overhead (100-op chain) ----------------------
    try:
        gx = tp.randn(1024, device=dev, dtype=tp.float32)

        def chain():
            t = gx
            for _ in range(100):
                t = (t + 0.01).relu()
            return t

        eager_us = time_host_us(chain, warmup=5, iters=30)
        graph = tp.cuda.CUDAGraph()
        with tp.cuda.graph(graph):
            _ = chain()
        graph_us = time_host_us(graph.replay, warmup=5, iters=50)
        speedup = eager_us / max(graph_us, 1e-6)
        print(
            f"{'hip graph 100-op chain (eager/graph)':<42} "
            f"{eager_us:>7.1f}us -> {graph_us:>6.1f}us  ({speedup:>5.2f}x) [graph]",
            flush=True,
        )
        results.append(
            {
                "name": "hip graph 100-op chain",
                "family": "graph",
                "eager_us": round(eager_us, 2),
                "graph_us": round(graph_us, 2),
                "speedup": round(speedup, 2),
            }
        )
    except Exception as exc:
        print(f"{'hip graph 100-op chain':<42} ERROR {type(exc).__name__}: {exc}", flush=True)

    # -- 8. Stax Gen-3 compiler sweet spots (fusion, HIP Graph Trees, megakernels)
    if not args.skip_stax:
        print("\n-- Stax Gen-3 Compiler Acceleration Sweet Spots --", flush=True)

        def record_compile_pair(
            name: str,
            eager_fn,
            compiled_fn,
            *,
            nbytes: int = 0,
            warmup_c: int = 5,
            iters_c: int = 30,
        ) -> None:
            try:
                eager_ms = time_device_ms(eager_fn, warmup=warmup_c, iters=iters_c)
                comp_ms = time_device_ms(compiled_fn, warmup=warmup_c, iters=iters_c)
                speedup = eager_ms / max(comp_ms, 1e-6)
                extra = ""
                bw_gbps = None
                if nbytes:
                    bw_gbps = nbytes / (comp_ms * 1e-3) / 1e9
                    extra = f"  {bw_gbps:>7.1f} GB/s"
                print(
                    f"{name:<42} {eager_ms:>7.4f}ms -> {comp_ms:>7.4f}ms  "
                    f"({speedup:>5.2f}x){extra} [stax]",
                    flush=True,
                )
                entry: dict[str, Any] = {
                    "name": name,
                    "family": "stax",
                    "eager_ms": round(eager_ms, 5),
                    "stax_ms": round(comp_ms, 5),
                    "speedup": round(speedup, 2),
                }
                if bw_gbps is not None:
                    entry["gbps"] = round(bw_gbps, 2)
                results.append(entry)
            except Exception as exc:
                print(f"{name:<42} ERROR {type(exc).__name__}: {exc}", flush=True)
                results.append({"name": name, "family": "stax", "error": f"{type(exc).__name__}: {exc}"})

        # 8a. Fused pointwise (a + b).relu() * 2 on 16M FP32
        def fused_pw(x, y):
            return (x + y).relu() * 2.0

        c_pw = tp.compile(fused_pw, backend="stax", fullgraph=True)
        record_compile_pair(
            "stax (a+b).relu()*2 16M fp32",
            lambda: fused_pw(a, b),
            lambda: c_pw(a, b),
            nbytes=3 * 4 * n,
        )

        # 8b. Compiled RMSNorm 4096x4096 FP32 & BF16
        def rms_norm_comp(x, w):
            xf = x.float()
            return (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype) * w

        c_rms_f32 = tp.compile(rms_norm_comp, backend="stax", fullgraph=True)
        record_compile_pair(
            "stax RMSNorm 4096x4096 fp32",
            lambda: rms_norm_comp(sm, w_f32),
            lambda: c_rms_f32(sm, w_f32),
            nbytes=2 * 4 * 4096 * 4096,
        )
        c_rms_bf16 = tp.compile(rms_norm_comp, backend="stax", fullgraph=True)
        record_compile_pair(
            "stax RMSNorm 4096x4096 bf16",
            lambda: rms_norm_comp(sm_bf16, w_bf16),
            lambda: c_rms_bf16(sm_bf16, w_bf16),
            nbytes=2 * 2 * 4096 * 4096,
        )

        # 8c. Compiled Softmax 4096x4096 FP32
        def sm_fn(x):
            return tp.softmax(x, dim=-1)

        c_sm = tp.compile(sm_fn, backend="stax", fullgraph=True)
        record_compile_pair(
            "stax Softmax 4096x4096 fp32",
            lambda: sm_fn(sm),
            lambda: c_sm(sm),
            nbytes=2 * 4 * 4096 * 4096,
        )

        # 8d. Compiled SwiGLU MLP (512x2048 -> 4096, BF16): stax & reduce-overhead
        x_mlp = tp.randn(512, 2048, device=dev, dtype=tp.bfloat16)
        w_gate = tp.randn(4096, 2048, device=dev, dtype=tp.bfloat16) * 0.02
        w_up = tp.randn(4096, 2048, device=dev, dtype=tp.bfloat16) * 0.02
        w_down = tp.randn(2048, 4096, device=dev, dtype=tp.bfloat16) * 0.02
        rms_w = tp.ones(2048, device=dev, dtype=tp.bfloat16)

        def swiglu_block(x):
            h = F.rms_norm(x, (2048,), rms_w, 1e-6)
            g = F.linear(h, w_gate)
            u = F.linear(h, w_up)
            return x + F.linear(F.silu(g) * u, w_down)

        c_sw = tp.compile(swiglu_block, backend="stax", fullgraph=True)
        record_compile_pair(
            "stax SwiGLU MLP (512x2048) bf16",
            lambda: swiglu_block(x_mlp),
            lambda: c_sw(x_mlp),
        )
        c_sw_ro = tp.compile(swiglu_block, backend="stax", mode="reduce-overhead")
        record_compile_pair(
            "stax SwiGLU MLP reduce-overhead bf16",
            lambda: swiglu_block(x_mlp),
            lambda: c_sw_ro(x_mlp),
        )

        # 8e. Full BF16 LLM Decoder Layer (B=2, S=1024, GQA 32/8, D=64, H=2048, I=5632)
        try:
            B_d, S_d, H_d, Hq_d, Hkv_d, D_d, I_d = 2, 1024, 2048, 32, 8, 64, 5632
            xd = tp.randn(B_d, S_d, H_d, device=dev, dtype=tp.bfloat16)
            dn1 = tp.ones(H_d, device=dev, dtype=tp.bfloat16)
            dn2 = tp.ones(H_d, device=dev, dtype=tp.bfloat16)
            dwq = tp.randn(Hq_d * D_d, H_d, device=dev, dtype=tp.bfloat16) * 0.02
            dwk = tp.randn(Hkv_d * D_d, H_d, device=dev, dtype=tp.bfloat16) * 0.02
            dwv = tp.randn(Hkv_d * D_d, H_d, device=dev, dtype=tp.bfloat16) * 0.02
            dwo = tp.randn(H_d, Hq_d * D_d, device=dev, dtype=tp.bfloat16) * 0.02
            dwgu = tp.randn(2 * I_d, H_d, device=dev, dtype=tp.bfloat16) * 0.02
            dwdn = tp.randn(H_d, I_d, device=dev, dtype=tp.bfloat16) * 0.02
            th = tp.randn(1, 1, S_d, D_d // 2, device=dev, dtype=tp.bfloat16)
            dcos, dsin = tp.cos(th), tp.sin(th)

            def apply_rope(t, c, s):
                half = t.shape[-1] // 2
                return tp.cat([t[..., :half] * c - t[..., half:] * s, t[..., half:] * c + t[..., :half] * s], dim=-1)

            def llm_decoder_layer(x):
                h = F.rms_norm(x, (H_d,), dn1, 1e-6)
                q = F.linear(h, dwq).view(B_d, S_d, Hq_d, D_d).transpose(1, 2)
                k = F.linear(h, dwk).view(B_d, S_d, Hkv_d, D_d).transpose(1, 2)
                v = F.linear(h, dwv).view(B_d, S_d, Hkv_d, D_d).transpose(1, 2)
                q = apply_rope(q, dcos, dsin)
                k = apply_rope(k, dcos, dsin)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                x = x + F.linear(attn.transpose(1, 2).contiguous().view(B_d, S_d, Hq_d * D_d), dwo)
                h2 = F.rms_norm(x, (H_d,), dn2, 1e-6)
                gu = F.linear(h2, dwgu)
                g, u = gu.chunk(2, dim=-1)
                return x + F.linear(F.silu(g) * u, dwdn)

            with tp.inference_mode():
                c_dec = tp.compile(llm_decoder_layer, backend="stax", fullgraph=True)
                record_compile_pair(
                    "stax BF16 LLM decoder (2x1024 GQA32/8)",
                    lambda: llm_decoder_layer(xd),
                    lambda: c_dec(xd),
                    warmup_c=3,
                    iters_c=20,
                )
                c_dec_ro = tp.compile(llm_decoder_layer, backend="stax", mode="reduce-overhead")
                record_compile_pair(
                    "stax BF16 LLM decoder reduce-overhead",
                    lambda: llm_decoder_layer(xd),
                    lambda: c_dec_ro(xd),
                    warmup_c=3,
                    iters_c=20,
                )
        except Exception as exc:
            print(f"{'stax BF16 LLM decoder layer':<42} ERROR {type(exc).__name__}: {exc}", flush=True)

        # 8f. Decode B=1 auto-elevated SwiGLU megakernel (+ HIP Graph)
        try:
            H_m, I_m = 1024, 3072
            x1 = tp.randn(1, H_m, device=dev, dtype=tp.bfloat16)
            rw1 = tp.ones(H_m, device=dev, dtype=tp.bfloat16)
            wgu1 = tp.randn(2 * I_m, H_m, device=dev, dtype=tp.bfloat16) * 0.02
            wdn1 = tp.randn(H_m, I_m, device=dev, dtype=tp.bfloat16) * 0.02

            def decode_swiglu(x, r, gu, dn):
                xf = x.float()
                xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(tp.bfloat16) * r
                h = F.linear(xn, gu)
                g, u = h.chunk(2, dim=-1)
                return x + F.linear(F.silu(g) * u, dn)

            with tp.inference_mode():
                c_mega = tp.compile(
                    decode_swiglu,
                    backend="stax",
                    options={"stax.megakernel": True},
                    strict_native=True,
                )
                record_compile_pair(
                    "stax megakernel B=1 decode SwiGLU bf16",
                    lambda: decode_swiglu(x1, rw1, wgu1, wdn1),
                    lambda: c_mega(x1, rw1, wgu1, wdn1),
                    nbytes=2 * (3 * H_m * I_m),
                    warmup_c=5,
                    iters_c=50,
                )
                c_mega_g = tp.compile(
                    decode_swiglu,
                    backend="stax",
                    options={"stax.megakernel": True, "stax.cudagraphs": True},
                    strict_native=True,
                )
                record_compile_pair(
                    "stax megakernel+graph B=1 SwiGLU bf16",
                    lambda: decode_swiglu(x1, rw1, wgu1, wdn1),
                    lambda: c_mega_g(x1, rw1, wgu1, wdn1),
                    nbytes=2 * (3 * H_m * I_m),
                    warmup_c=5,
                    iters_c=50,
                )
        except Exception as exc:
            print(f"{'stax megakernel B=1 SwiGLU':<42} ERROR {type(exc).__name__}: {exc}", flush=True)

        # 8g. Single-launch PersistentDecodeTransformerLayer (14-op decode megakernel)
        try:
            from tensorplay.compiler.backends.stax.programs import (
                PersistentDecodeTransformerLayer,
                TransformerLayerConfig,
            )

            cfg = TransformerLayerConfig(
                hidden_size=1024,
                num_q_heads=16,
                num_kv_heads=8,
                head_dim=64,
                intermediate_size=3072,
            )
            H_p, Hq_p, Hkv_p, D_p, I_p = (
                cfg.hidden_size,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.intermediate_size,
            )
            pos = 255
            xp = tp.randn(1, H_p, dtype=tp.bfloat16, device=dev)
            pn1 = tp.ones(H_p, dtype=tp.bfloat16, device=dev)
            pn2 = tp.ones(H_p, dtype=tp.bfloat16, device=dev)
            pw_qkv = tp.randn((Hq_p + 2 * Hkv_p) * D_p, H_p, dtype=tp.bfloat16, device=dev) * 0.02
            pw_o = tp.randn(H_p, Hq_p * D_p, dtype=tp.bfloat16, device=dev) * 0.02
            pw_gu = tp.randn(2 * I_p, H_p, dtype=tp.bfloat16, device=dev) * 0.02
            pw_dn = tp.randn(H_p, I_p, dtype=tp.bfloat16, device=dev) * 0.02
            pth = tp.randn(D_p // 2, dtype=tp.float32, device=dev)
            pcos, psin = tp.cos(pth), tp.sin(pth)
            pkc = tp.randn(512, Hkv_p, D_p, dtype=tp.bfloat16, device=dev) * 0.1
            pvc = tp.randn(512, Hkv_p, D_p, dtype=tp.bfloat16, device=dev) * 0.1
            runner = PersistentDecodeTransformerLayer(
                cfg, kv_splits=8, block_n_o=2, block_n_gu=4, block_n_dn=2, waves_per_sm=4
            )

            def eager_decode_layer():
                xf = xp.float()
                xn1 = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * pn1
                qkv = F.linear(xn1, pw_qkv).view(-1)
                q = qkv[: Hq_p * D_p].view(Hq_p, D_p).float()
                k = qkv[Hq_p * D_p : (Hq_p + Hkv_p) * D_p].view(Hkv_p, D_p).float()
                v = qkv[(Hq_p + Hkv_p) * D_p :].view(Hkv_p, D_p)
                half = D_p // 2
                q_rot = tp.cat([q[:, :half] * pcos - q[:, half:] * psin, q[:, half:] * pcos + q[:, :half] * psin], dim=-1).to(tp.bfloat16)
                k_rot = tp.cat([k[:, :half] * pcos - k[:, half:] * psin, k[:, half:] * pcos + k[:, :half] * psin], dim=-1).to(tp.bfloat16)
                pkc[pos] = k_rot
                pvc[pos] = v
                k_seq = pkc[: pos + 1].permute(1, 0, 2).repeat_interleave(Hq_p // Hkv_p, dim=0).float()
                v_seq = pvc[: pos + 1].permute(1, 0, 2).repeat_interleave(Hq_p // Hkv_p, dim=0).float()
                probs = F.softmax(tp.bmm(q_rot.float().unsqueeze(1), k_seq.transpose(1, 2)) / (D_p ** 0.5), dim=-1)
                attn = tp.bmm(probs, v_seq).squeeze(1).reshape(1, Hq_p * D_p).to(tp.bfloat16)
                x_mid = xp + F.linear(attn, pw_o)
                xmf = x_mid.float()
                xn2 = (xmf * tp.rsqrt((xmf * xmf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * pn2
                h = F.linear(xn2, pw_gu)
                return x_mid + F.linear(F.silu(h[:, :I_p]) * h[:, I_p:], pw_dn)

            weight_bytes = 2 * (pw_qkv.numel() + pw_o.numel() + pw_gu.numel() + pw_dn.numel() + 2 * (pos + 1) * Hkv_p * D_p)
            with tp.inference_mode():
                record_compile_pair(
                    "stax persistent 14-op decode (pos=255)",
                    eager_decode_layer,
                    lambda: runner(xp, pn1, pw_qkv, pcos, psin, pkc, pvc, pw_o, pn2, pw_gu, pw_dn, pos),
                    nbytes=weight_bytes,
                    warmup_c=5,
                    iters_c=50,
                )
        except Exception as exc:
            print(f"{'stax persistent 14-op decode':<42} ERROR {type(exc).__name__}: {exc}", flush=True)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "device": dev,
                    "hardware": props.name,
                    "gcnArchName": getattr(props, "gcnArchName", ""),
                    "dtk_version": getattr(tp.version, "dcu", None),
                    "results": results,
                },
                fh,
                indent=2,
            )
        print(f"wrote JSON metrics to {args.json}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
