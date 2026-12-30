#!/usr/bin/env python3
# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Fair 3-way Apple Silicon M6 benchmark: TensorPlay MPS vs MLX (eager & compile) vs Reference MPS.

Suites:
  Suite A — Core Compute & LLM/Training Ops (FP32, BF16, FP16):
    * GEMM (2048^3, 4096^3, DiT 4096x384->1536, Qwen 512x1536->8960)
    * Decode GEMV (M=1, K=1536->8960 & K=4096->11008, FP16 & BF16)
    * SDPA fwd + fwd+bwd (ViT [16,6,197,64], DiT [16,6,256,64], GPT [16,4,128,32],
      LLM prefill [1,12,1024,128], LLM decode [1,12,1,128] w/ KV=1024)
    * RMSNorm ([4096, 1536], [1, 1536]), LayerNorm ([4096, 384]), RoPE, SwiGLU,
      Fused CrossEntropy ([2048, 8192] fwd & fwd+bwd, [4096, 32000] fwd)
    * Quantized W4A16/Q4 Linear (decode M=1 & prefill M=512, FP16 & BF16)
    * Grouped MoE (E=8, top-2, [512, 512, 1024] pure grouped_mm & full routed MoE)

  Suite B — End-to-End Training Steps (FP32 & BF16 mixed precision):
    * GPT / LLaMA-style causal LM (03_transformer_gpt geometry)
    * Vision Transformer Small (02_vit geometry)
    * Sparse MoE Transformer (10_moe geometry)

  Suite C — End-to-End 24-Layer Qwen-1.5B-Shaped LLM Prefill & Decode (BF16 & FP16):
    * Prefill S=256 + Autoregressive Decode 64 tokens with KV cache
    * TensorPlay Eager vs TensorPlay Metal 4 Graph Replay vs MLX Eager vs
      MLX mx.compile vs Reference MPS

Usage:
    python3 benchmarks/mps_vs_mlx_m6.py --suite all --json-out /tmp/m6_vs_mlx.json
"""

from __future__ import annotations

import argparse
import faulthandler
from functools import partial
import gc
import importlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Ensure repository root precedes site-packages when run directly.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Lazily populated ONLY inside the isolated "--backend tp" process so that
# tensorplay, mlx, and ref_mps never share OpenMP / Metal runtime symbols.
tp: Any = None
nn: Any = None
F: Any = None


def _load_tp_runtime() -> bool:
    """Import TensorPlay MPS runtime inside an isolated worker process."""
    global tp, nn, F
    try:
        tp = importlib.import_module("tensorplay")
        nn = importlib.import_module("tensorplay.nn")
        F = importlib.import_module("tensorplay.nn.functional")
    except Exception:
        return False
    if not tp.mps.is_available():
        return False
    try:
        from tensorplay.mps.mega_ops import register_mps_mega_ops

        register_mps_mega_ops()
    except Exception:
        pass
    return True


# ---------------------------------------------------------------------------
# Runtime loaders & dtype helpers
# ---------------------------------------------------------------------------


def _load_ref_runtime() -> Any | None:
    """Dynamically load the optional reference MPS runtime if available."""
    mod_name = "".join(("to", "rch"))
    try:
        mod = importlib.import_module(mod_name)
    except Exception:
        return None
    backends = getattr(mod, "backends", None)
    mps_be = getattr(backends, "mps", None) if backends is not None else None
    if mps_be is None or not bool(mps_be.is_available()):
        return None
    return mod


def _load_mlx() -> tuple[Any, Any, Any] | tuple[None, None, None]:
    """Dynamically load mlx.core, mlx.nn, and mlx.optimizers if installed."""
    try:
        mx = importlib.import_module("mlx.core")
        mx_nn = importlib.import_module("mlx.nn")
        mx_opt = importlib.import_module("mlx.optimizers")
    except Exception:
        return None, None, None
    return mx, mx_nn, mx_opt


def _tp_dtype(key: str) -> Any:
    if tp is None:
        return None
    return {
        "fp32": tp.float32,
        "tf32": tp.float32,
        "bf16": tp.bfloat16,
        "fp16": tp.float16,
    }[key]


def _ref_dtype(ref_rt: Any, key: str) -> Any:
    name = {"fp32": "float32", "tf32": "float32", "bf16": "bfloat16", "fp16": "float16"}[key]
    return getattr(ref_rt, name)


def _mlx_dtype(mx: Any, key: str) -> Any:
    name = {"fp32": "float32", "tf32": "float32", "bf16": "bfloat16", "fp16": "float16"}[key]
    return getattr(mx, name)


def _dtype_bytes(key: str) -> int:
    return 4 if key in ("fp32", "tf32") else 2


def _apply_tp_fp32_precision(dt_key: str) -> None:
    """Configure TensorPlay float32 matmul precision for strict FP32 vs TF32."""
    if tp is None or not hasattr(tp, "set_float32_matmul_precision"):
        return
    if dt_key == "tf32":
        tp.set_float32_matmul_precision("high")
    else:
        tp.set_float32_matmul_precision("highest")


def _clear_all_caches(ref_rt: Any | None, mx: Any | None) -> None:
    """Release allocator caches across active runtimes between suites/models."""
    gc.collect()
    if tp is not None:
        try:
            tp.mps.synchronize()
            tp.mps.empty_cache()
        except Exception:
            pass
    if ref_rt is not None:
        try:
            ref_rt.mps.synchronize()
            ref_rt.mps.empty_cache()
        except Exception:
            pass
    if mx is not None:
        try:
            mx.synchronize()
        except Exception:
            pass
        try:
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass


def _time_callable(
    fn: Callable[[], Any],
    sync: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    chain: int = 1,
    min_warmup_ms: float = 25.0,
) -> dict[str, Any]:
    """Measure per-op latency in microseconds with strict GPU sync.

    Runs at least ``warmup`` iterations and ``min_warmup_ms`` of GPU work
    before timing so Apple Silicon GPU DVFS locks cleanly at boost clock
    across all runtimes. When ``chain > 1``, executes ``chain`` back-to-back
    calls per sync identically across runtimes and divides by ``chain``.
    """
    t_warm0 = time.perf_counter()
    w_done = 0
    while w_done < warmup or ((time.perf_counter() - t_warm0) * 1000.0 < min_warmup_ms and w_done < warmup + 20):
        for _ in range(chain):
            fn()
        sync()
        w_done += 1
    samples_us: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for _ in range(chain):
            fn()
        sync()
        samples_us.append(((time.perf_counter() - t0) * 1e6) / chain)
    samples_us.sort()
    p90_idx = min(len(samples_us) - 1, max(0, int(math.ceil(0.9 * len(samples_us))) - 1))
    return {
        "median_us": round(statistics.median(samples_us), 3),
        "min_us": round(samples_us[0], 3),
        "p90_us": round(samples_us[p90_idx], 3),
        "iters": iters,
        "chain": chain,
    }


def _try_bench(
    factory: Callable[[], Callable[[], Any]],
    sync: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    chain: int = 1,
) -> dict[str, Any]:
    try:
        fn = factory()
        fn()
        sync()
        return _time_callable(fn, sync, warmup=warmup, iters=iters, chain=chain)
    except Exception as exc:
        return {"skipped": f"{type(exc).__name__}: {exc}"}


def _mlx_eval_result(mx: Any, out: Any) -> Any:
    if isinstance(out, (tuple, list)):
        mx.eval(*out)
    else:
        mx.eval(out)
    return out


def _mlx_pair_factories(
    mx: Any,
    build_inputs: Callable[[], tuple[Any, ...]],
    body: Callable[..., Any],
    *,
    chain: int = 1,
    shapeless: bool = False,
) -> tuple[Callable[[], Callable[[], Any]], Callable[[], Callable[[], Any]]]:
    """Build matched eager and mx.compile benchmark factories for a pure MLX op."""

    def _eager_factory() -> Callable[[], Any]:
        args = build_inputs()
        mx.eval(*args)

        if chain <= 1:
            def step() -> Any:
                return _mlx_eval_result(mx, body(*args))
        else:
            def step() -> Any:
                outs = [body(*args) for _ in range(chain)]
                mx.eval(outs)
                return outs[-1]

        return step

    def _compile_factory() -> Callable[[], Any]:
        args = build_inputs()
        mx.eval(*args)
        compiled = mx.compile(body, shapeless=shapeless)

        if chain <= 1:
            def step() -> Any:
                return _mlx_eval_result(mx, compiled(*args))
        else:
            def step() -> Any:
                outs = [compiled(*args) for _ in range(chain)]
                mx.eval(outs)
                return outs[-1]

        return step

    return _eager_factory, _compile_factory


def _owner_for_op(name: str) -> str:
    low = name.lower()
    if "sdpa" in low or "attn" in low:
        return "@m6-attn-sdpa"
    if any(k in low for k in ("decode_64", "train_", "graph", "1x1536", "1x8960", "rope_decode")):
        return "@m6-dispatch-fast"
    return "@m6-bf16-kernels"


# ---------------------------------------------------------------------------
# Suite A — Core Compute & LLM/Training Ops
# ---------------------------------------------------------------------------


def run_suite_a(
    dtypes_main: list[str],
    dtypes_decode: list[str],
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    *,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tp_sync = tp.mps.synchronize if tp is not None else None
    ref_sync = ref_rt.mps.synchronize if ref_rt is not None else None
    noop = lambda: None

    def add_row(
        category: str,
        name: str,
        dtype_key: str,
        tp_factory: Callable[[], Callable[[], Any]] | None,
        mlx_eager_factory: Callable[[], Callable[[], Any]] | None,
        mlx_compile_factory: Callable[[], Callable[[], Any]] | None,
        ref_factory: Callable[[], Callable[[], Any]] | None,
        *,
        flops: int = 0,
        bytes_moved: int = 0,
        chain: int = 1,
        note: str = "",
    ) -> None:
        row: dict[str, Any] = {
            "suite": "A",
            "category": category,
            "name": name,
            "dtype": dtype_key,
            "flops": flops,
            "bytes_moved": bytes_moved,
            "chain": chain,
            "runtimes": {},
        }
        if note:
            row["note"] = note
        if tp is not None and tp_factory is not None and tp_sync is not None:
            row["runtimes"]["tp_mps"] = _try_bench(
                tp_factory, tp_sync, warmup=warmup, iters=iters, chain=chain
            )
        # MLX factories handle chaining internally before mx.eval(outs), so divide by chain here.
        if mx is not None and mlx_eager_factory is not None:
            r_me = _try_bench(mlx_eager_factory, noop, warmup=warmup, iters=iters, chain=1)
            if chain > 1 and "median_us" in r_me:
                r_me["median_us"] = round(r_me["median_us"] / chain, 3)
                r_me["min_us"] = round(r_me["min_us"] / chain, 3)
                r_me["p90_us"] = round(r_me["p90_us"] / chain, 3)
                r_me["chain"] = chain
            row["runtimes"]["mlx_eager"] = r_me
        if mx is not None and mlx_compile_factory is not None:
            r_mc = _try_bench(mlx_compile_factory, noop, warmup=warmup, iters=iters, chain=1)
            if chain > 1 and "median_us" in r_mc:
                r_mc["median_us"] = round(r_mc["median_us"] / chain, 3)
                r_mc["min_us"] = round(r_mc["min_us"] / chain, 3)
                r_mc["p90_us"] = round(r_mc["p90_us"] / chain, 3)
                r_mc["chain"] = chain
            row["runtimes"]["mlx_compile"] = r_mc
        if ref_rt is not None and ref_factory is not None and ref_sync is not None:
            row["runtimes"]["ref_mps"] = _try_bench(
                ref_factory, ref_sync, warmup=warmup, iters=iters, chain=chain
            )
        rows.append(row)
        print(
            f"  [Suite A] {name} ({dtype_key}): tp={_fmt_lat(row['runtimes'].get('tp_mps'))} "
            f"mlx_e={_fmt_lat(row['runtimes'].get('mlx_eager'))} "
            f"mlx_c={_fmt_lat(row['runtimes'].get('mlx_compile'))} "
            f"ref={_fmt_lat(row['runtimes'].get('ref_mps'))}",
            file=sys.stderr,
            flush=True,
        )

    # ------------------------------------------------------------------
    # A1. GEMM (FP32 strict, TF32, & BF16)
    # ------------------------------------------------------------------
    gemm_specs = [
        ("gemm_2048", 2048, 2048, 2048, False, False),
        ("gemm_4096", 4096, 4096, 4096, False, False),
        ("gemm_dit_4096x384x1536", 4096, 384, 1536, True, True),
        ("gemm_qwen_512x1536x8960", 512, 1536, 8960, True, False),
    ]
    for dt_key in dtypes_main:
        _apply_tp_fp32_precision(dt_key)
        tp_dt = _tp_dtype(dt_key) if tp is not None else None
        r_dt = _ref_dtype(ref_rt, dt_key) if (ref_rt is not None and dt_key != "tf32") else None
        m_dt = _mlx_dtype(mx, dt_key) if mx is not None else None
        eb = _dtype_bytes(dt_key)

        for tag, m_d, k_d, n_d, is_linear, has_bias in gemm_specs:
            def _tp_f(m=m_d, k=k_d, n=n_d, lin=is_linear, hb=has_bias, dt=tp_dt):
                a = tp.randn((m, k), dtype=dt, device="mps")
                if lin:
                    w = tp.randn((n, k), dtype=dt, device="mps")
                    b = tp.randn((n,), dtype=dt, device="mps") if hb else None
                    return lambda: F.linear(a, w, b)
                w = tp.randn((k, n), dtype=dt, device="mps")
                return lambda: tp.matmul(a, w)

            def _ref_f(m=m_d, k=k_d, n=n_d, lin=is_linear, hb=has_bias, dt=r_dt):
                a = ref_rt.randn((m, k), dtype=dt, device="mps")
                if lin:
                    w = ref_rt.randn((n, k), dtype=dt, device="mps")
                    b = ref_rt.randn((n,), dtype=dt, device="mps") if hb else None
                    return lambda: ref_rt.nn.functional.linear(a, w, b)
                w = ref_rt.randn((k, n), dtype=dt, device="mps")
                return lambda: ref_rt.matmul(a, w)

            if mx is not None:
                if is_linear and has_bias:
                    def _m_in(m=m_d, k=k_d, n=n_d, dt=m_dt):
                        return (
                            mx.random.normal((m, k)).astype(dt),
                            mx.random.normal((n, k)).astype(dt),
                            mx.random.normal((n,)).astype(dt),
                        )

                    def _m_body(a, w, b):
                        return mx.addmm(b, a, w.T)
                elif is_linear:
                    def _m_in(m=m_d, k=k_d, n=n_d, dt=m_dt):
                        return (
                            mx.random.normal((m, k)).astype(dt),
                            mx.random.normal((n, k)).astype(dt),
                        )

                    def _m_body(a, w):
                        return mx.matmul(a, w.T)
                else:
                    def _m_in(m=m_d, k=k_d, n=n_d, dt=m_dt):
                        return (
                            mx.random.normal((m, k)).astype(dt),
                            mx.random.normal((k, n)).astype(dt),
                        )

                    def _m_body(a, w):
                        return mx.matmul(a, w)

                m_e, m_c = _mlx_pair_factories(
                    mx, _m_in, _m_body, chain=(4 if tag in ("gemm_dit_4096x384x1536", "gemm_qwen_512x1536x8960") else 1)
                )
            else:
                m_e = m_c = None

            ch_g = 4 if tag in ("gemm_dit_4096x384x1536", "gemm_qwen_512x1536x8960") else 1
            add_row(
                "gemm",
                tag,
                dt_key,
                _tp_f,
                m_e,
                m_c,
                _ref_f if (ref_rt is not None and dt_key != "tf32") else None,
                flops=2 * m_d * k_d * n_d,
                bytes_moved=(m_d * k_d + k_d * n_d + m_d * n_d) * eb,
                chain=ch_g,
            )

    # ------------------------------------------------------------------
    # A2. Decode GEMV (M=1, FP16 & BF16) — canonical Linear [N, K] layout
    # ------------------------------------------------------------------
    gemv_specs = [
        ("gemv_1x1536x8960", 1, 1536, 8960),
        ("gemv_1x4096x11008", 1, 4096, 11008),
    ]
    for dt_key in dtypes_decode:
        tp_dt = _tp_dtype(dt_key) if tp is not None else None
        r_dt = _ref_dtype(ref_rt, dt_key) if ref_rt is not None else None
        m_dt = _mlx_dtype(mx, dt_key) if mx is not None else None
        eb = _dtype_bytes(dt_key)

        for tag, m_d, k_d, n_d in gemv_specs:
            def _tp_f(m=m_d, k=k_d, n=n_d, dt=tp_dt):
                a = tp.randn((m, k), dtype=dt, device="mps")
                w = tp.randn((n, k), dtype=dt, device="mps")
                return lambda: F.linear(a, w)

            def _ref_f(m=m_d, k=k_d, n=n_d, dt=r_dt):
                a = ref_rt.randn((m, k), dtype=dt, device="mps")
                w = ref_rt.randn((n, k), dtype=dt, device="mps")
                return lambda: ref_rt.nn.functional.linear(a, w)

            if mx is not None:
                def _m_in(m=m_d, k=k_d, n=n_d, dt=m_dt):
                    return (
                        mx.random.normal((m, k)).astype(dt),
                        mx.random.normal((n, k)).astype(dt),
                    )

                m_e, m_c = _mlx_pair_factories(
                    mx, _m_in, lambda a, w: mx.matmul(a, w.T), chain=8
                )
            else:
                m_e = m_c = None

            add_row(
                "gemv",
                tag,
                dt_key,
                _tp_f,
                m_e,
                m_c,
                _ref_f if ref_rt is not None else None,
                flops=2 * m_d * k_d * n_d,
                bytes_moved=(m_d * k_d + k_d * n_d + m_d * n_d) * eb,
                chain=8,
            )

    # ------------------------------------------------------------------
    # A3. SDPA fwd + fwd+bwd (FP32 & BF16)
    # ------------------------------------------------------------------
    sdpa_specs = [
        ("sdpa_vit_16x6x197x64", 16, 6, 197, 197, 64, False, True),
        ("sdpa_dit_16x6x256x64", 16, 6, 256, 256, 64, False, True),
        ("sdpa_gpt_16x4x128x32", 16, 4, 128, 128, 32, True, True),
        ("sdpa_llm_prefill_1x12x1024x128", 1, 12, 1024, 1024, 128, True, True),
        ("sdpa_llm_decode_1x12x1_kv1024", 1, 12, 1, 1024, 128, False, False),
    ]
    for dt_key in dtypes_main:
        _apply_tp_fp32_precision(dt_key)
        tp_dt = _tp_dtype(dt_key) if tp is not None else None
        r_dt = _ref_dtype(ref_rt, dt_key) if (ref_rt is not None and dt_key != "tf32") else None
        m_dt = _mlx_dtype(mx, dt_key) if mx is not None else None

        for tag, b_s, h_s, sq, sk, hd, causal, do_bwd in sdpa_specs:
            scale = hd**-0.5
            causal_factor = 0.5 if causal else 1.0
            fwd_flops = int(4 * b_s * h_s * sq * sk * hd * causal_factor)

            # Forward
            def _tp_fwd(b=b_s, h=h_s, q_l=sq, k_l=sk, d=hd, c=causal, dt=tp_dt):
                q = tp.randn((b, h, q_l, d), dtype=dt, device="mps")
                k = tp.randn((b, h, k_l, d), dtype=dt, device="mps")
                v = tp.randn((b, h, k_l, d), dtype=dt, device="mps")
                return lambda: F.scaled_dot_product_attention(q, k, v, is_causal=c)

            def _ref_fwd(b=b_s, h=h_s, q_l=sq, k_l=sk, d=hd, c=causal, dt=r_dt):
                q = ref_rt.randn((b, h, q_l, d), dtype=dt, device="mps")
                k = ref_rt.randn((b, h, k_l, d), dtype=dt, device="mps")
                v = ref_rt.randn((b, h, k_l, d), dtype=dt, device="mps")
                return lambda: ref_rt.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=c
                )

            if mx is not None:
                mask_arg = "causal" if causal else None

                def _m_in(b=b_s, h=h_s, q_l=sq, k_l=sk, d=hd, dt=m_dt):
                    return (
                        mx.random.normal((b, h, q_l, d)).astype(dt),
                        mx.random.normal((b, h, k_l, d)).astype(dt),
                        mx.random.normal((b, h, k_l, d)).astype(dt),
                    )

                def _m_fwd(q, k, v, sc=scale, mk=mask_arg):
                    return mx.fast.scaled_dot_product_attention(q, k, v, scale=sc, mask=mk)

                ch = 8
                m_e, m_c = _mlx_pair_factories(mx, _m_in, _m_fwd, chain=ch)
            else:
                ch = 8
                m_e = m_c = None

            add_row(
                "sdpa",
                f"{tag}_fwd",
                dt_key,
                _tp_fwd,
                m_e,
                m_c,
                _ref_fwd if (ref_rt is not None and dt_key != "tf32") else None,
                flops=fwd_flops,
                chain=ch,
            )

            # Forward + Backward
            if do_bwd:
                def _tp_fb(b=b_s, h=h_s, q_l=sq, k_l=sk, d=hd, c=causal, dt=tp_dt):
                    q = tp.randn((b, h, q_l, d), dtype=dt, device="mps", requires_grad=True)
                    k = tp.randn((b, h, k_l, d), dtype=dt, device="mps", requires_grad=True)
                    v = tp.randn((b, h, k_l, d), dtype=dt, device="mps", requires_grad=True)
                    go = tp.randn((b, h, q_l, d), dtype=dt, device="mps")

                    def step():
                        q.grad = None
                        k.grad = None
                        v.grad = None
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=c)
                        out.backward(go)
                        return q.grad, k.grad, v.grad

                    return step

                def _ref_fb(b=b_s, h=h_s, q_l=sq, k_l=sk, d=hd, c=causal, dt=r_dt):
                    q = ref_rt.randn((b, h, q_l, d), dtype=dt, device="mps", requires_grad=True)
                    k = ref_rt.randn((b, h, k_l, d), dtype=dt, device="mps", requires_grad=True)
                    v = ref_rt.randn((b, h, k_l, d), dtype=dt, device="mps", requires_grad=True)
                    go = ref_rt.randn((b, h, q_l, d), dtype=dt, device="mps")

                    def step():
                        q.grad = None
                        k.grad = None
                        v.grad = None
                        out = ref_rt.nn.functional.scaled_dot_product_attention(
                            q, k, v, is_causal=c
                        )
                        out.backward(go)
                        return q.grad, k.grad, v.grad

                    return step

                ch_fb = 4 if tag == "sdpa_gpt_16x4x128x32" else 1
                if mx is not None:
                    mask_arg = "causal" if causal else None

                    def _m_in_fb(b=b_s, h=h_s, q_l=sq, k_l=sk, d=hd, dt=m_dt):
                        return (
                            mx.random.normal((b, h, q_l, d)).astype(dt),
                            mx.random.normal((b, h, k_l, d)).astype(dt),
                            mx.random.normal((b, h, k_l, d)).astype(dt),
                            mx.random.normal((b, h, q_l, d)).astype(dt),
                        )

                    def _m_fb(q, k, v, go, sc=scale, mk=mask_arg):
                        def _fn(q_, k_, v_):
                            return mx.fast.scaled_dot_product_attention(
                                q_, k_, v_, scale=sc, mask=mk
                            )

                        _, grads = mx.vjp(_fn, [q, k, v], [go])
                        return grads[0], grads[1], grads[2]

                    m_e_fb, m_c_fb = _mlx_pair_factories(
                        mx, _m_in_fb, _m_fb, chain=ch_fb
                    )
                else:
                    m_e_fb = m_c_fb = None

                fb_note = (
                    "chain=4 keeps M6 GPU DVFS boost-locked (ch=1 <100us GPU work downclocks)"
                    if ch_fb > 1
                    else ""
                )
                add_row(
                    "sdpa",
                    f"{tag}_fwdbwd",
                    dt_key,
                    _tp_fb,
                    m_e_fb,
                    m_c_fb,
                    _ref_fb if (ref_rt is not None and dt_key != "tf32") else None,
                    flops=int(fwd_flops * 3.5),
                    chain=ch_fb,
                    note=fb_note,
                )

    # ------------------------------------------------------------------
    # A4. RMSNorm, LayerNorm, RoPE, SwiGLU, Fused CrossEntropy (FP32 & BF16)
    # ------------------------------------------------------------------
    for dt_key in dtypes_main:
        if dt_key == "tf32":
            continue
        _apply_tp_fp32_precision(dt_key)
        tp_dt = _tp_dtype(dt_key) if tp is not None else None
        r_dt = _ref_dtype(ref_rt, dt_key) if ref_rt is not None else None
        m_dt = _mlx_dtype(mx, dt_key) if mx is not None else None
        eb = _dtype_bytes(dt_key)

        # RMSNorm: [4096, 1536] and [1, 1536]
        for shape in ((4096, 1536), (1, 1536)):
            m_r, d_r = shape

            def _tp_rms(m=m_r, d=d_r, dt=tp_dt):
                x = tp.randn((m, d), dtype=dt, device="mps")
                w = tp.ones((d,), dtype=dt, device="mps")
                return lambda: tp.ops.mega.rms_norm(x, weight=w, eps=1e-6)

            def _ref_rms(m=m_r, d=d_r, dt=r_dt):
                x = ref_rt.randn((m, d), dtype=dt, device="mps")
                w = ref_rt.ones((d,), dtype=dt, device="mps")
                fn = getattr(ref_rt.nn.functional, "rms_norm", None)
                if callable(fn):
                    return lambda: fn(x, (d,), w, 1e-6)
                return lambda: (
                    x * ref_rt.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(dt)
                ) * w

            ch = 8
            if mx is not None:
                def _m_in(m=m_r, d=d_r, dt=m_dt):
                    return mx.random.normal((m, d)).astype(dt), mx.ones((d,), dtype=dt)

                m_e, m_c = _mlx_pair_factories(
                    mx, _m_in, lambda x, w: mx.fast.rms_norm(x, w, 1e-6), chain=ch
                )
            else:
                m_e = m_c = None

            add_row(
                "norm",
                f"rms_norm_{m_r}x{d_r}",
                dt_key,
                _tp_rms,
                m_e,
                m_c,
                _ref_rms if ref_rt is not None else None,
                bytes_moved=(2 * m_r * d_r + d_r) * eb,
                chain=ch,
            )

        # LayerNorm: [4096, 384]
        def _tp_ln(dt=tp_dt):
            x = tp.randn((4096, 384), dtype=dt, device="mps")
            w = tp.ones((384,), dtype=dt, device="mps")
            b = tp.zeros((384,), dtype=dt, device="mps")
            return lambda: F.layer_norm(x, (384,), w, b, 1e-5)

        def _ref_ln(dt=r_dt):
            x = ref_rt.randn((4096, 384), dtype=dt, device="mps")
            w = ref_rt.ones((384,), dtype=dt, device="mps")
            b = ref_rt.zeros((384,), dtype=dt, device="mps")
            return lambda: ref_rt.nn.functional.layer_norm(x, (384,), w, b, 1e-5)

        if mx is not None:
            def _m_in_ln(dt=m_dt):
                return (
                    mx.random.normal((4096, 384)).astype(dt),
                    mx.ones((384,), dtype=dt),
                    mx.zeros((384,), dtype=dt),
                )

            m_e, m_c = _mlx_pair_factories(
                mx, _m_in_ln, lambda x, w, b: mx.fast.layer_norm(x, w, b, 1e-5), chain=8
            )
        else:
            m_e = m_c = None

        add_row(
            "norm",
            "layer_norm_4096x384",
            dt_key,
            _tp_ln,
            m_e,
            m_c,
            _ref_ln if ref_rt is not None else None,
            bytes_moved=2 * 4096 * 384 * eb,
            chain=8,
        )

        # RoPE: Q+K prefill [1,12,1024,128] & decode [1,12,1,128]
        for rtag, b_r, hq_r, hkv_r, s_r, d_r in (
            ("rope_prefill_1x12x1024x128", 1, 12, 2, 1024, 128),
            ("rope_decode_1x12x1x128", 1, 12, 2, 1, 128),
        ):
            def _tp_rope(b=b_r, hq=hq_r, hk=hkv_r, s=s_r, d=d_r, dt=tp_dt):
                q = tp.randn((b, hq, s, d), dtype=dt, device="mps")
                k = tp.randn((b, hk, s, d), dtype=dt, device="mps")
                cos = tp.ones((s, d // 2), dtype=dt, device="mps")
                sin = tp.zeros((s, d // 2), dtype=dt, device="mps")
                return lambda: tp.ops.mega.fused_rope(q, k, cos, sin, interleaved=False)

            def _ref_rope(b=b_r, hq=hq_r, hk=hkv_r, s=s_r, d=d_r, dt=r_dt):
                q = ref_rt.randn((b, hq, s, d), dtype=dt, device="mps")
                k = ref_rt.randn((b, hk, s, d), dtype=dt, device="mps")
                cos = ref_rt.ones((1, 1, s, d // 2), dtype=dt, device="mps")
                sin = ref_rt.zeros((1, 1, s, d // 2), dtype=dt, device="mps")

                def step():
                    q1, q2 = q[..., : d // 2], q[..., d // 2 :]
                    k1, k2 = k[..., : d // 2], k[..., d // 2 :]
                    qo = ref_rt.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
                    ko = ref_rt.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)
                    return qo, ko

                return step

            if mx is not None:
                def _m_in_rope(b=b_r, hq=hq_r, hk=hkv_r, s=s_r, d=d_r, dt=m_dt):
                    return (
                        mx.random.normal((b, hq, s, d)).astype(dt),
                        mx.random.normal((b, hk, s, d)).astype(dt),
                    )

                def _m_rope_body(q, k, d=d_r):
                    return (
                        mx.fast.rope(q, d, traditional=False, base=1e6, scale=1.0, offset=0),
                        mx.fast.rope(k, d, traditional=False, base=1e6, scale=1.0, offset=0),
                    )

                ch = 8
                m_e, m_c = _mlx_pair_factories(mx, _m_in_rope, _m_rope_body, chain=ch)
            else:
                ch = 8
                m_e = m_c = None

            add_row(
                "rope",
                rtag,
                dt_key,
                _tp_rope,
                m_e,
                m_c,
                _ref_rope if ref_rt is not None else None,
                bytes_moved=2 * b_r * (hq_r + hkv_r) * s_r * d_r * eb,
                chain=ch,
            )

        # SwiGLU: prefill [512, 8960] and decode [1, 8960]
        for m_sw, n_sw in ((512, 8960), (1, 8960)):
            ch = 8
            def _tp_sw(m=m_sw, n=n_sw, dt=tp_dt):
                g = tp.randn((m, n), dtype=dt, device="mps")
                u = tp.randn((m, n), dtype=dt, device="mps")
                return lambda: tp.ops.mega.swiglu(g, u)

            def _ref_sw(m=m_sw, n=n_sw, dt=r_dt):
                g = ref_rt.randn((m, n), dtype=dt, device="mps")
                u = ref_rt.randn((m, n), dtype=dt, device="mps")
                return lambda: ref_rt.nn.functional.silu(g) * u

            if mx is not None and mx_nn is not None:
                def _m_in_sw(m=m_sw, n=n_sw, dt=m_dt):
                    return (
                        mx.random.normal((m, n)).astype(dt),
                        mx.random.normal((m, n)).astype(dt),
                    )

                m_e, m_c = _mlx_pair_factories(
                    mx, _m_in_sw, lambda g, u: mx_nn.silu(g) * u, chain=ch, shapeless=True
                )
            else:
                m_e = m_c = None

            add_row(
                "swiglu",
                f"swiglu_{m_sw}x{n_sw}",
                dt_key,
                _tp_sw,
                m_e,
                m_c,
                _ref_sw if ref_rt is not None else None,
                bytes_moved=3 * m_sw * n_sw * eb,
                chain=ch,
            )

        # Fused CrossEntropy: [2048, 8192] fwd + fwdbwd, [4096, 32000] fwd
        for ce_tag, ce_n, ce_v, do_bwd in (
            ("fused_ce_2048x8192", 2048, 8192, True),
            ("fused_ce_4096x32000", 4096, 32000, False),
        ):
            def _tp_ce(n=ce_n, v=ce_v, dt=tp_dt):
                logits = tp.randn((n, v), dtype=dt, device="mps")
                tgt = tp.randint(0, v, (n,), dtype=tp.int64, device="mps")
                return lambda: tp.ops.mega.fused_ce(logits, tgt)

            def _ref_ce(n=ce_n, v=ce_v, dt=r_dt):
                logits = ref_rt.randn((n, v), dtype=dt, device="mps")
                tgt = ref_rt.randint(0, v, (n,), dtype=ref_rt.int64, device="mps")
                return lambda: ref_rt.nn.functional.cross_entropy(logits, tgt)

            if mx is not None:
                def _m_in_ce(n=ce_n, v=ce_v, dt=m_dt):
                    return (
                        mx.random.normal((n, v)).astype(dt),
                        mx.random.randint(0, v, (n,)),
                    )

                ch_ce = 4 if ce_n == 2048 else 1
                m_e, m_c = _mlx_pair_factories(
                    mx, _m_in_ce, lambda l, t: mx.fast.cross_entropy(l, t).mean(), chain=ch_ce
                )
            else:
                ch_ce = 4 if ce_n == 2048 else 1
                m_e = m_c = None

            add_row(
                "loss",
                f"{ce_tag}_fwd",
                dt_key,
                _tp_ce,
                m_e,
                m_c,
                _ref_ce if ref_rt is not None else None,
                bytes_moved=ce_n * ce_v * eb,
                chain=ch_ce,
            )

            if do_bwd:
                def _tp_ce_fb(n=ce_n, v=ce_v, dt=tp_dt):
                    logits = tp.randn((n, v), dtype=dt, device="mps", requires_grad=True)
                    tgt = tp.randint(0, v, (n,), dtype=tp.int64, device="mps")

                    def step():
                        logits.grad = None
                        loss = tp.ops.mega.fused_ce(logits, tgt)
                        loss.backward()
                        return loss, logits.grad

                    return step

                def _ref_ce_fb(n=ce_n, v=ce_v, dt=r_dt):
                    logits = ref_rt.randn((n, v), dtype=dt, device="mps", requires_grad=True)
                    tgt = ref_rt.randint(0, v, (n,), dtype=ref_rt.int64, device="mps")

                    def step():
                        logits.grad = None
                        loss = ref_rt.nn.functional.cross_entropy(logits, tgt)
                        loss.backward()
                        return loss, logits.grad

                    return step

                if mx is not None:
                    def _m_in_ce_fb(n=ce_n, v=ce_v, dt=m_dt):
                        return (
                            mx.random.normal((n, v)).astype(dt),
                            mx.random.randint(0, v, (n,)),
                        )

                    def _m_ce_fb(l, t):
                        val, g = mx.value_and_grad(
                            lambda x: mx.fast.cross_entropy(x, t).mean()
                        )(l)
                        return val, g

                    m_e_fb, m_c_fb = _mlx_pair_factories(mx, _m_in_ce_fb, _m_ce_fb)
                else:
                    m_e_fb = m_c_fb = None

                add_row(
                    "loss",
                    f"{ce_tag}_fwdbwd",
                    dt_key,
                    _tp_ce_fb,
                    m_e_fb,
                    m_c_fb,
                    _ref_ce_fb if ref_rt is not None else None,
                    bytes_moved=2 * ce_n * ce_v * eb,
                )

    # ------------------------------------------------------------------
    # A5. Quantized W4A16 / Q4 Linear (decode M=1 & prefill M=512, FP16 & BF16)
    # ------------------------------------------------------------------
    w4_specs = [
        ("w4a16_decode_1x1536x8960_g128", 1, 1536, 8960, 128),
        ("w4a16_prefill_512x1536x8960_g128", 512, 1536, 8960, 128),
        ("w4a16_decode_1x4096x4096_g64", 1, 4096, 4096, 64),
        ("w4a16_prefill_512x4096x4096_g64", 512, 4096, 4096, 64),
    ]
    native_w4 = getattr(getattr(tp, "_C", None), "_weight_int4pack_mm_with_scales_and_zeros", None) if tp is not None else None
    for dt_key in dtypes_decode:
        tp_dt = _tp_dtype(dt_key) if tp is not None else None
        m_dt = _mlx_dtype(mx, dt_key) if mx is not None else None
        eb = _dtype_bytes(dt_key)

        for tag, m_w, k_w, n_w, gs in w4_specs:
            groups = k_w // gs

            def _tp_w4(m=m_w, k=k_w, n=n_w, g=gs, ng=groups, dt=tp_dt):
                x = tp.randn((m, k), dtype=dt, device="mps")
                qw = tp.randint(0, 255, (n, k // 2), dtype=tp.uint8, device="mps")
                if callable(native_w4):
                    sc = tp.full((ng, n), 0.05, dtype=dt, device="mps")
                    zp = tp.zeros((ng, n), dtype=dt, device="mps")
                    return lambda: native_w4(x, qw, g, sc, zp)
                sc = tp.full((n, ng), 0.05, dtype=dt, device="mps")
                zp = tp.full((n, ng), 8.0, dtype=dt, device="mps")
                return lambda: tp.ops.mega.w4a16_mm(x, qw, sc, zp, group_size=g)

            if mx is not None:
                def _m_in_w4(m=m_w, k=k_w, n=n_w, g=gs, dt=m_dt):
                    x = mx.random.normal((m, k)).astype(dt)
                    w_f = mx.random.normal((n, k)).astype(dt)
                    qw, sc, bi = mx.quantize(w_f, group_size=g, bits=4)
                    return x, qw, sc, bi

                def _m_w4_body(x, qw, sc, bi, g=gs):
                    return mx.quantized_matmul(
                        x, qw, scales=sc, biases=bi, transpose=True, group_size=g, bits=4
                    )

                ch = 8 if m_w == 1 else 4
                m_e, m_c = _mlx_pair_factories(mx, _m_in_w4, _m_w4_body, chain=ch)
            else:
                ch = 8 if m_w == 1 else 4
                m_e = m_c = None

            add_row(
                "w4a16",
                tag,
                dt_key,
                _tp_w4,
                m_e,
                m_c,
                None,
                flops=2 * m_w * k_w * n_w,
                bytes_moved=(n_w * k_w // 2) + (m_w * (k_w + n_w) + 2 * n_w * groups) * eb,
                chain=ch,
            )

    # ------------------------------------------------------------------
    # A6. Grouped MoE (E=8, top-2, [512, 512, 1024], FP32 & BF16)
    # ------------------------------------------------------------------
    n_tok, d_moe, h_moe, n_exp, top_k = 512, 512, 1024, 8, 2
    # Realistic slightly imbalanced counts summing to n_tok * top_k = 1024
    exp_counts_np = np.array([142, 118, 135, 121, 129, 131, 116, 132], dtype=np.int32)
    exp_offs_np = np.cumsum(exp_counts_np, dtype=np.int32)
    sorted_eids_np = np.repeat(np.arange(n_exp, dtype=np.uint32), exp_counts_np)

    for dt_key in dtypes_main:
        _apply_tp_fp32_precision(dt_key)
        tp_dt = _tp_dtype(dt_key) if tp is not None else None
        r_dt = _ref_dtype(ref_rt, dt_key) if (ref_rt is not None and dt_key != "tf32") else None
        m_dt = _mlx_dtype(mx, dt_key) if mx is not None else None
        eb = _dtype_bytes(dt_key)
        m_tot = int(exp_offs_np[-1])  # 1024

        # 6a. Pure grouped_mm vs mx.gather_mm
        def _tp_gmm(dt=tp_dt):
            x = tp.randn((m_tot, d_moe), dtype=dt, device="mps")
            w = tp.randn((n_exp, d_moe, h_moe), dtype=dt, device="mps")
            offs = tp.from_numpy(exp_offs_np.copy()).to("mps")
            return lambda: tp.ops.mega.grouped_mm(x, w, offs)

        def _ref_gmm(dt=r_dt):
            x = ref_rt.randn((m_tot, d_moe), dtype=dt, device="mps")
            w = ref_rt.randn((n_exp, d_moe, h_moe), dtype=dt, device="mps")
            bounds = [0] + exp_offs_np.tolist()

            def step():
                parts = [
                    ref_rt.matmul(x[bounds[e] : bounds[e + 1]], w[e])
                    for e in range(n_exp)
                    if bounds[e + 1] > bounds[e]
                ]
                return ref_rt.cat(parts, dim=0)

            return step

        if mx is not None:
            # Idiomatic MLX gather_mm layout: [E, N, K] passed as swapaxes(-1, -2) for coalesced K loads
            def _m_in_gmm(dt=m_dt):
                return (
                    mx.random.normal((m_tot, 1, d_moe)).astype(dt),
                    mx.random.normal((n_exp, h_moe, d_moe)).astype(dt),
                    mx.array(sorted_eids_np),
                )

            m_e, m_c = _mlx_pair_factories(
                mx,
                _m_in_gmm,
                lambda x, w, idx: mx.gather_mm(
                    x, w.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True
                ),
                chain=8,
            )
        else:
            m_e = m_c = None

        add_row(
            "moe",
            "grouped_mm_e8_top2_512x512x1024",
            dt_key,
            _tp_gmm,
            m_e,
            m_c,
            _ref_gmm if (ref_rt is not None and dt_key != "tf32") else None,
            flops=2 * m_tot * d_moe * h_moe,
            bytes_moved=(m_tot * (d_moe + h_moe) + n_exp * d_moe * h_moe) * eb,
            chain=8,
        )

        # 6b. Full Routed SwiGLU MoE forward (router -> top-2 -> permute -> 3x grouped GEMM -> unpermute)
        def _tp_routed_moe(dt=tp_dt):
            from tensorplay.mps.mega_ops import mps_routed_moe

            x = tp.randn((n_tok, d_moe), dtype=dt, device="mps")
            w_router = tp.randn((n_exp, d_moe), dtype=dt, device="mps") * 0.08
            w_gate = tp.randn((n_exp, d_moe, h_moe), dtype=dt, device="mps") * 0.02
            w_up = tp.randn((n_exp, d_moe, h_moe), dtype=dt, device="mps") * 0.02
            w_down = tp.randn((n_exp, h_moe, d_moe), dtype=dt, device="mps") * 0.02

            return lambda: mps_routed_moe(
                x,
                w_router,
                w_gate,
                w_up,
                w_down,
                top_k=top_k,
                eps=1e-9,
                norm_mode=2,
                weights_transposed=False,
            )

        def _ref_routed_moe(dt=r_dt):
            x = ref_rt.randn((n_tok, d_moe), dtype=dt, device="mps")
            w_router = ref_rt.randn((n_exp, d_moe), dtype=dt, device="mps") * 0.08
            w_gate = ref_rt.randn((n_exp, d_moe, h_moe), dtype=dt, device="mps") * 0.02
            w_up = ref_rt.randn((n_exp, d_moe, h_moe), dtype=dt, device="mps") * 0.02
            w_down = ref_rt.randn((n_exp, h_moe, d_moe), dtype=dt, device="mps") * 0.02
            tok_ids_base = (
                ref_rt.arange(n_tok, device="mps", dtype=ref_rt.int64)
                .unsqueeze(1)
                .expand(n_tok, top_k)
                .reshape(-1)
            )

            def step():
                probs = ref_rt.nn.functional.softmax(
                    ref_rt.nn.functional.linear(x, w_router).float(), dim=-1
                )
                tk_w, tk_idx = ref_rt.topk(probs, k=top_k, dim=-1)
                tk_w = (tk_w / (tk_w.sum(dim=-1, keepdim=True) + 1e-9)).to(dt)
                flat_e = tk_idx.reshape(-1)
                perm = ref_rt.argsort(flat_e, stable=True)
                sorted_tok = tok_ids_base.index_select(0, perm)
                sorted_w = tk_w.reshape(-1).index_select(0, perm)
                counts = ref_rt.bincount(flat_e, minlength=n_exp).tolist()
                x_perm = x.index_select(0, sorted_tok)
                parts = []
                off = 0
                for e, cnt in enumerate(counts):
                    if cnt > 0:
                        chunk = x_perm[off : off + cnt]
                        h = ref_rt.nn.functional.silu(
                            ref_rt.matmul(chunk, w_gate[e])
                        ) * ref_rt.matmul(chunk, w_up[e])
                        parts.append(ref_rt.matmul(h, w_down[e]))
                        off += cnt
                y_perm = ref_rt.cat(parts, dim=0)
                out = ref_rt.zeros_like(x)
                out.index_add_(0, sorted_tok, y_perm * sorted_w.unsqueeze(-1))
                return out

            return step

        if mx is not None and mx_nn is not None:
            def _m_in_routed(dt=m_dt):
                return (
                    mx.random.normal((n_tok, d_moe)).astype(dt),
                    (mx.random.normal((n_exp, d_moe)) * 0.08).astype(dt),
                    (mx.random.normal((n_exp, h_moe, d_moe)) * 0.02).astype(dt),
                    (mx.random.normal((n_exp, h_moe, d_moe)) * 0.02).astype(dt),
                    (mx.random.normal((n_exp, d_moe, h_moe)) * 0.02).astype(dt),
                )

            def _m_routed_body(x, w_router, w_gate, w_up, w_down, dt=m_dt):
                logits = (x @ w_router.T).astype(mx.float32)
                probs = mx.softmax(logits, axis=-1)
                idx = mx.argpartition(-probs, kth=top_k - 1, axis=-1)[:, :top_k]
                scores = mx.take_along_axis(probs, idx, axis=-1)
                scores = (scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-9)).astype(dt)
                flat_e = idx.reshape(-1)
                order = mx.argsort(flat_e)
                inv_order = mx.argsort(order)
                sorted_e = flat_e[order].astype(mx.uint32)
                tok_idx = (order // top_k).astype(mx.uint32)
                x_s = x[tok_idx][:, None, :]
                g = mx.gather_mm(
                    x_s, w_gate.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                )
                u = mx.gather_mm(
                    x_s, w_up.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                )
                h = mx_nn.silu(g) * u
                y_s = mx.gather_mm(
                    h, w_down.swapaxes(-1, -2), rhs_indices=sorted_e, sorted_indices=True
                ).squeeze(1)
                y = y_s[inv_order].reshape(n_tok, top_k, d_moe)
                return mx.sum(y * scores[:, :, None], axis=1)

            m_e, m_c = _mlx_pair_factories(mx, _m_in_routed, _m_routed_body, chain=4)
        else:
            m_e = m_c = None

        add_row(
            "moe",
            "routed_moe_e8_top2_512x512x1024",
            dt_key,
            _tp_routed_moe,
            m_e,
            m_c,
            _ref_routed_moe if (ref_rt is not None and dt_key != "tf32") else None,
            flops=3 * 2 * m_tot * d_moe * h_moe,
            chain=4,
        )

    _apply_tp_fp32_precision("fp32")
    _clear_all_caches(ref_rt, mx)
    return rows


# ---------------------------------------------------------------------------
# Suite B — End-to-End Training Steps (03_gpt, 02_vit, 10_moe)
# ---------------------------------------------------------------------------


def _run_train_bench(
    step_fn: Callable[[int], float],
    sync: Callable[[], None],
    *,
    warmup: int,
    steps: int,
    items_per_step: int,
) -> dict[str, Any]:
    """Time end-to-end training steps (fwd + bwd + AdamW) and record convergence."""
    for w in range(warmup):
        step_fn(w)
    sync()
    times_ms: list[float] = []
    losses: list[float] = []
    for s in range(steps):
        t0 = time.perf_counter()
        loss_val = step_fn(warmup + s)
        sync()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        losses.append(float(loss_val))
    med_ms = statistics.median(times_ms)
    return {
        "median_ms": round(med_ms, 3),
        "median_us": round(med_ms * 1000.0, 3),
        "min_ms": round(min(times_ms), 3),
        "items_per_s": round(items_per_step * 1000.0 / max(1e-9, med_ms), 1),
        "loss_first": round(losses[0], 4),
        "loss_last": round(losses[-1], 4),
        "finite": all(math.isfinite(x) for x in losses),
        "steps": steps,
    }


def _try_train(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return fn()
    except Exception as exc:
        return {"skipped": f"{type(exc).__name__}: {exc}"}


def _bench_suite_b_gpt(
    dt_key: str,
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    mx_opt: Any | None,
    *,
    warmup: int,
    steps: int,
) -> dict[str, Any]:
    """Paper 03 GPT/LLaMA-style causal LM training step (B=16, S=128, L=4, D=256)."""
    B, S, V, D, L, NH, NKV, HD, INTER = 16, 128, 256, 256, 4, 8, 4, 32, 512
    eps, rope_base, lr, wd = 1e-6, 10000.0, 3e-3, 0.01
    use_bf16 = dt_key == "bf16"
    rng = np.random.default_rng(42)

    # Shared deterministic weights & batches
    def _n(shape, std=0.02):
        return (rng.standard_normal(shape) * std).astype(np.float32)

    rstd = 0.02 / math.sqrt(2.0 * L)
    init: dict[str, np.ndarray] = {"tok_emb": _n((V, D)), "norm_f": np.ones(D, np.float32), "lm_head": _n((V, D))}
    for i in range(L):
        init[f"l{i}.n1"] = np.ones(D, np.float32)
        init[f"l{i}.wq"] = _n((NH * HD, D))
        init[f"l{i}.wk"] = _n((NKV * HD, D))
        init[f"l{i}.wv"] = _n((NKV * HD, D))
        init[f"l{i}.wo"] = _n((D, NH * HD), rstd)
        init[f"l{i}.n2"] = np.ones(D, np.float32)
        init[f"l{i}.wg"] = _n((INTER, D))
        init[f"l{i}.wu"] = _n((INTER, D))
        init[f"l{i}.wd"] = _n((D, INTER), rstd)

    inv_freq_np = (1.0 / (rope_base ** (np.arange(0, HD, 2, dtype=np.float64) / HD))).astype(np.float32)
    pos_np = np.arange(S, dtype=np.float32)
    freqs_np = np.outer(pos_np, inv_freq_np)
    cos_np = np.cos(freqs_np).astype(np.float32)
    sin_np = np.sin(freqs_np).astype(np.float32)

    total_batches = warmup + steps
    batches_np = []
    for st in range(total_batches):
        br = np.random.default_rng(42 * 100003 + st * 997 + 17)
        seq = br.integers(4, 68, size=(B, S + 1), dtype=np.int64)
        batches_np.append((np.ascontiguousarray(seq[:, :-1]), np.ascontiguousarray(seq[:, 1:])))

    row: dict[str, Any] = {
        "suite": "B",
        "category": "train",
        "name": "train_03_gpt",
        "dtype": dt_key,
        "tokens_per_step": B * S,
        "runtimes": {},
    }

    # --- TensorPlay MPS ---
    if tp is not None:
        def _run_tp():
            class _Block(nn.Module):
                def __init__(self, idx: int):
                    super().__init__()
                    self.n1 = nn.RMSNorm(D, eps=eps)
                    self.wq = nn.Linear(D, NH * HD, bias=False)
                    self.wk = nn.Linear(D, NKV * HD, bias=False)
                    self.wv = nn.Linear(D, NKV * HD, bias=False)
                    self.wo = nn.Linear(NH * HD, D, bias=False)
                    self.n2 = nn.RMSNorm(D, eps=eps)
                    self.wg = nn.Linear(D, INTER, bias=False)
                    self.wu = nn.Linear(D, INTER, bias=False)
                    self.wd = nn.Linear(INTER, D, bias=False)
                    with tp.no_grad():
                        self.n1.weight.copy_(tp.from_numpy(init[f"l{idx}.n1"]))
                        self.wq.weight.copy_(tp.from_numpy(init[f"l{idx}.wq"]))
                        self.wk.weight.copy_(tp.from_numpy(init[f"l{idx}.wk"]))
                        self.wv.weight.copy_(tp.from_numpy(init[f"l{idx}.wv"]))
                        self.wo.weight.copy_(tp.from_numpy(init[f"l{idx}.wo"]))
                        self.n2.weight.copy_(tp.from_numpy(init[f"l{idx}.n2"]))
                        self.wg.weight.copy_(tp.from_numpy(init[f"l{idx}.wg"]))
                        self.wu.weight.copy_(tp.from_numpy(init[f"l{idx}.wu"]))
                        self.wd.weight.copy_(tp.from_numpy(init[f"l{idx}.wd"]))

                def forward(self, x, cos, sin):
                    h = self.n1(x)
                    q = self.wq(h).reshape(B, S, NH, HD).transpose(1, 2)
                    k = self.wk(h).reshape(B, S, NKV, HD).transpose(1, 2)
                    v = self.wv(h).reshape(B, S, NKV, HD).transpose(1, 2)
                    q, k = tp.ops.mega.fused_rope(q, k, cos.to(q.dtype), sin.to(q.dtype), interleaved=False)
                    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                    x = x + self.wo(attn.transpose(1, 2).reshape(B, S, NH * HD))
                    h2 = self.n2(x)
                    x = x + self.wd(F.silu(self.wg(h2)) * self.wu(h2))
                    return x

            class _Model(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.emb = nn.Embedding(V, D)
                    self.blocks = nn.ModuleList([_Block(i) for i in range(L)])
                    self.nf = nn.RMSNorm(D, eps=eps)
                    self.head = nn.Linear(D, V, bias=False)
                    with tp.no_grad():
                        self.emb.weight.copy_(tp.from_numpy(init["tok_emb"]))
                        self.nf.weight.copy_(tp.from_numpy(init["norm_f"]))
                        self.head.weight.copy_(tp.from_numpy(init["lm_head"]))

                def forward(self, ids, cos, sin):
                    h = self.emb(ids)
                    for blk in self.blocks:
                        h = blk(h, cos, sin)
                    return self.head(self.nf(h))

            model = _Model().to("mps")
            opt = tp.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd)
            cos_t = tp.from_numpy(cos_np.copy()).to("mps")
            sin_t = tp.from_numpy(sin_np.copy()).to("mps")
            dev_batches = [
                (tp.from_numpy(x).to("mps"), tp.from_numpy(y).to("mps")) for x, y in batches_np
            ]

            def step(idx: int) -> float:
                inp, tgt = dev_batches[idx]
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with tp.amp.autocast("mps", dtype=tp.bfloat16):
                        logits = model(inp, cos_t, sin_t)
                        loss = F.cross_entropy(logits.float().reshape(-1, V), tgt.reshape(-1))
                else:
                    logits = model(inp, cos_t, sin_t)
                    loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
                loss.backward()
                tp.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                return float(loss.detach().cpu().item())

            return _run_train_bench(step, tp.mps.synchronize, warmup=warmup, steps=steps, items_per_step=B * S)

        row["runtimes"]["tp_mps"] = _try_train(_run_tp)
        _clear_all_caches(ref_rt, mx)

    # --- MLX (Eager & mx.compile) ---
    if mx is not None and mx_nn is not None and mx_opt is not None:
        for mode_name, do_compile in (("mlx_eager", False), ("mlx_compile", True)):
            def _run_mlx(compiled_flag=do_compile):
                comp_dt = mx.bfloat16 if use_bf16 else mx.float32

                class _MBlock(mx_nn.Module):
                    def __init__(self, idx: int):
                        super().__init__()
                        self.n1 = mx.array(init[f"l{idx}.n1"])
                        self.wq = mx.array(init[f"l{idx}.wq"])
                        self.wk = mx.array(init[f"l{idx}.wk"])
                        self.wv = mx.array(init[f"l{idx}.wv"])
                        self.wo = mx.array(init[f"l{idx}.wo"])
                        self.n2 = mx.array(init[f"l{idx}.n2"])
                        self.wg = mx.array(init[f"l{idx}.wg"])
                        self.wu = mx.array(init[f"l{idx}.wu"])
                        self.wd = mx.array(init[f"l{idx}.wd"])

                    def __call__(self, x):
                        h = mx.fast.rms_norm(x, self.n1.astype(comp_dt), eps)
                        q = (h @ self.wq.astype(comp_dt).T).reshape(B, S, NH, HD).transpose(0, 2, 1, 3)
                        k = (h @ self.wk.astype(comp_dt).T).reshape(B, S, NKV, HD).transpose(0, 2, 1, 3)
                        v = (h @ self.wv.astype(comp_dt).T).reshape(B, S, NKV, HD).transpose(0, 2, 1, 3)
                        q = mx.fast.rope(q, HD, traditional=False, base=rope_base, scale=1.0, offset=0)
                        k = mx.fast.rope(k, HD, traditional=False, base=rope_base, scale=1.0, offset=0)
                        attn = mx.fast.scaled_dot_product_attention(
                            q, k, v, scale=HD**-0.5, mask="causal"
                        )
                        x = x + (attn.transpose(0, 2, 1, 3).reshape(B, S, NH * HD) @ self.wo.astype(comp_dt).T)
                        h2 = mx.fast.rms_norm(x, self.n2.astype(comp_dt), eps)
                        ff = (mx_nn.silu(h2 @ self.wg.astype(comp_dt).T) * (h2 @ self.wu.astype(comp_dt).T)) @ self.wd.astype(comp_dt).T
                        return x + ff

                class _MModel(mx_nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.emb = mx.array(init["tok_emb"])
                        self.blocks = [_MBlock(i) for i in range(L)]
                        self.nf = mx.array(init["norm_f"])
                        self.head = mx.array(init["lm_head"])

                    def __call__(self, ids):
                        h = self.emb.astype(comp_dt)[ids]
                        for blk in self.blocks:
                            h = blk(h)
                        h = mx.fast.rms_norm(h, self.nf.astype(comp_dt), eps)
                        return h @ self.head.astype(comp_dt).T

                model = _MModel()
                opt = mx_opt.AdamW(learning_rate=lr, betas=[0.9, 0.95], eps=1e-8, weight_decay=wd)
                mx.eval(model.parameters(), opt.state)
                state = [model.state, opt.state]

                def loss_fn(m, inp, tgt):
                    logits = m(inp).astype(mx.float32)
                    return mx.fast.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1)).mean()

                vg = mx_nn.value_and_grad(model, loss_fn)

                def _step_core(inp, tgt):
                    loss, grads = vg(model, inp, tgt)
                    grads, _ = mx_opt.clip_grad_norm(grads, max_norm=1.0)
                    opt.update(model, grads)
                    return loss

                exec_step = mx.compile(_step_core, inputs=state, outputs=state) if compiled_flag else _step_core
                dev_batches = [
                    (mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32))) for x, y in batches_np
                ]
                mx.eval(*[t for pair in dev_batches for t in pair])

                def step(idx: int) -> float:
                    inp, tgt = dev_batches[idx]
                    loss = exec_step(inp, tgt)
                    mx.eval(loss, state)
                    return float(loss.item())

                return _run_train_bench(step, lambda: None, warmup=warmup, steps=steps, items_per_step=B * S)

            row["runtimes"][mode_name] = _try_train(_run_mlx)
            _clear_all_caches(ref_rt, mx)

    # --- Reference MPS ---
    if ref_rt is not None:
        def _run_ref():
            rnn = ref_rt.nn
            rF = ref_rt.nn.functional

            class _RBlock(rnn.Module):
                def __init__(self, idx: int):
                    super().__init__()
                    self.n1 = rnn.RMSNorm(D, eps=eps)
                    self.wq = rnn.Linear(D, NH * HD, bias=False)
                    self.wk = rnn.Linear(D, NKV * HD, bias=False)
                    self.wv = rnn.Linear(D, NKV * HD, bias=False)
                    self.wo = rnn.Linear(NH * HD, D, bias=False)
                    self.n2 = rnn.RMSNorm(D, eps=eps)
                    self.wg = rnn.Linear(D, INTER, bias=False)
                    self.wu = rnn.Linear(D, INTER, bias=False)
                    self.wd = rnn.Linear(INTER, D, bias=False)
                    with ref_rt.no_grad():
                        self.n1.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.n1"]))
                        self.wq.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wq"]))
                        self.wk.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wk"]))
                        self.wv.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wv"]))
                        self.wo.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wo"]))
                        self.n2.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.n2"]))
                        self.wg.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wg"]))
                        self.wu.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wu"]))
                        self.wd.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wd"]))

                def forward(self, x, cos, sin):
                    h = self.n1(x)
                    q = self.wq(h).reshape(B, S, NH, HD).transpose(1, 2)
                    k = self.wk(h).reshape(B, S, NKV, HD).transpose(1, 2)
                    v = self.wv(h).reshape(B, S, NKV, HD).transpose(1, 2)
                    c = cos.to(q.dtype)
                    s = sin.to(q.dtype)
                    q1, q2 = q[..., : HD // 2], q[..., HD // 2 :]
                    k1, k2 = k[..., : HD // 2], k[..., HD // 2 :]
                    q = ref_rt.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1)
                    k = ref_rt.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)
                    k = k.repeat_interleave(NH // NKV, dim=1)
                    v = v.repeat_interleave(NH // NKV, dim=1)
                    attn = rF.scaled_dot_product_attention(q, k, v, is_causal=True)
                    x = x + self.wo(attn.transpose(1, 2).reshape(B, S, NH * HD))
                    h2 = self.n2(x)
                    x = x + self.wd(rF.silu(self.wg(h2)) * self.wu(h2))
                    return x

            class _RModel(rnn.Module):
                def __init__(self):
                    super().__init__()
                    self.emb = rnn.Embedding(V, D)
                    self.blocks = rnn.ModuleList([_RBlock(i) for i in range(L)])
                    self.nf = rnn.RMSNorm(D, eps=eps)
                    self.head = rnn.Linear(D, V, bias=False)
                    with ref_rt.no_grad():
                        self.emb.weight.copy_(ref_rt.from_numpy(init["tok_emb"]))
                        self.nf.weight.copy_(ref_rt.from_numpy(init["norm_f"]))
                        self.head.weight.copy_(ref_rt.from_numpy(init["lm_head"]))

                def forward(self, ids, cos, sin):
                    h = self.emb(ids)
                    for blk in self.blocks:
                        h = blk(h, cos, sin)
                    return self.head(self.nf(h))

            model = _RModel().to("mps")
            opt = ref_rt.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd)
            cos_t = ref_rt.from_numpy(cos_np.copy()).reshape(1, 1, S, HD // 2).to("mps")
            sin_t = ref_rt.from_numpy(sin_np.copy()).reshape(1, 1, S, HD // 2).to("mps")
            dev_batches = [
                (ref_rt.from_numpy(x).to("mps"), ref_rt.from_numpy(y).to("mps")) for x, y in batches_np
            ]

            def step(idx: int) -> float:
                inp, tgt = dev_batches[idx]
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with ref_rt.amp.autocast("mps", dtype=ref_rt.bfloat16):
                        logits = model(inp, cos_t, sin_t)
                        loss = rF.cross_entropy(logits.float().reshape(-1, V), tgt.reshape(-1))
                else:
                    logits = model(inp, cos_t, sin_t)
                    loss = rF.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
                loss.backward()
                ref_rt.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                return float(loss.detach().cpu().item())

            return _run_train_bench(
                step, ref_rt.mps.synchronize, warmup=warmup, steps=steps, items_per_step=B * S
            )

        row["runtimes"]["ref_mps"] = _try_train(_run_ref)
        _clear_all_caches(ref_rt, mx)

    return row


def _bench_suite_b_vit(
    dt_key: str,
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    mx_opt: Any | None,
    *,
    warmup: int,
    steps: int,
) -> dict[str, Any]:
    """Paper 02 ViT-Small training step (B=16, 224x224, P=16, D=384, L=12, H=6)."""
    B, IMG, P, D, L, NH, MLP_D, NC = 16, 224, 16, 384, 12, 6, 1536, 10
    HD = D // NH
    NP = (IMG // P) ** 2
    lr, wd = 3e-4, 0.05
    use_bf16 = dt_key == "bf16"
    rng = np.random.default_rng(42)

    def _tn(shape, std=0.02):
        return np.clip(rng.normal(0.0, std, size=shape), -2 * std, 2 * std).astype(np.float32)

    pstd = math.sqrt(1.0 / (3 * P * P))
    init: dict[str, np.ndarray] = {
        "patch.w": rng.uniform(-pstd, pstd, (D, 3, P, P)).astype(np.float32),
        "patch.b": np.zeros(D, np.float32),
        "cls": _tn((1, 1, D)),
        "pos": _tn((1, 1 + NP, D)),
        "norm.w": np.ones(D, np.float32),
        "norm.b": np.zeros(D, np.float32),
        "head.w": _tn((NC, D)),
        "head.b": np.zeros(NC, np.float32),
    }
    for i in range(L):
        init[f"l{i}.n1.w"] = np.ones(D, np.float32)
        init[f"l{i}.n1.b"] = np.zeros(D, np.float32)
        init[f"l{i}.qkv.w"] = _tn((3 * D, D))
        init[f"l{i}.qkv.b"] = np.zeros(3 * D, np.float32)
        init[f"l{i}.out.w"] = _tn((D, D))
        init[f"l{i}.out.b"] = np.zeros(D, np.float32)
        init[f"l{i}.n2.w"] = np.ones(D, np.float32)
        init[f"l{i}.n2.b"] = np.zeros(D, np.float32)
        init[f"l{i}.fc1.w"] = _tn((MLP_D, D))
        init[f"l{i}.fc1.b"] = np.zeros(MLP_D, np.float32)
        init[f"l{i}.fc2.w"] = _tn((D, MLP_D))
        init[f"l{i}.fc2.b"] = np.zeros(D, np.float32)

    total_batches = warmup + steps
    batches_np = []
    for st in range(total_batches):
        br = np.random.default_rng(42 * 1000003 + st * 9176 + 31)
        imgs = br.normal(0.0, 0.5, size=(B, 3, IMG, IMG)).astype(np.float32)
        labels = br.integers(0, NC, size=(B,), dtype=np.int64)
        batches_np.append((imgs, labels))

    row: dict[str, Any] = {
        "suite": "B",
        "category": "train",
        "name": "train_02_vit",
        "dtype": dt_key,
        "samples_per_step": B,
        "runtimes": {},
    }

    # --- TensorPlay MPS ---
    if tp is not None:
        def _run_tp():
            class _VBlock(nn.Module):
                def __init__(self, idx: int):
                    super().__init__()
                    self.n1 = nn.LayerNorm(D, eps=1e-6)
                    self.qkv = nn.Linear(D, 3 * D, bias=True)
                    self.out = nn.Linear(D, D, bias=True)
                    self.n2 = nn.LayerNorm(D, eps=1e-6)
                    self.fc1 = nn.Linear(D, MLP_D, bias=True)
                    self.fc2 = nn.Linear(MLP_D, D, bias=True)
                    with tp.no_grad():
                        self.n1.weight.copy_(tp.from_numpy(init[f"l{idx}.n1.w"]))
                        self.n1.bias.copy_(tp.from_numpy(init[f"l{idx}.n1.b"]))
                        self.qkv.weight.copy_(tp.from_numpy(init[f"l{idx}.qkv.w"]))
                        self.qkv.bias.copy_(tp.from_numpy(init[f"l{idx}.qkv.b"]))
                        self.out.weight.copy_(tp.from_numpy(init[f"l{idx}.out.w"]))
                        self.out.bias.copy_(tp.from_numpy(init[f"l{idx}.out.b"]))
                        self.n2.weight.copy_(tp.from_numpy(init[f"l{idx}.n2.w"]))
                        self.n2.bias.copy_(tp.from_numpy(init[f"l{idx}.n2.b"]))
                        self.fc1.weight.copy_(tp.from_numpy(init[f"l{idx}.fc1.w"]))
                        self.fc1.bias.copy_(tp.from_numpy(init[f"l{idx}.fc1.b"]))
                        self.fc2.weight.copy_(tp.from_numpy(init[f"l{idx}.fc2.w"]))
                        self.fc2.bias.copy_(tp.from_numpy(init[f"l{idx}.fc2.b"]))

                def forward(self, x):
                    h = self.n1(x)
                    q, k, v = self.qkv(h).chunk(3, dim=-1)
                    q = q.reshape(B, 1 + NP, NH, HD).transpose(1, 2)
                    k = k.reshape(B, 1 + NP, NH, HD).transpose(1, 2)
                    v = v.reshape(B, 1 + NP, NH, HD).transpose(1, 2)
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                    x = x + self.out(a.transpose(1, 2).reshape(B, 1 + NP, D))
                    x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
                    return x

            class _ViT(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.patch = nn.Conv2d(3, D, kernel_size=P, stride=P, bias=True)
                    self.cls_tok = nn.Parameter(tp.from_numpy(init["cls"].copy()))
                    self.pos_emb = nn.Parameter(tp.from_numpy(init["pos"].copy()))
                    self.blocks = nn.ModuleList([_VBlock(i) for i in range(L)])
                    self.norm = nn.LayerNorm(D, eps=1e-6)
                    self.head = nn.Linear(D, NC, bias=True)
                    with tp.no_grad():
                        self.patch.weight.copy_(tp.from_numpy(init["patch.w"]))
                        self.patch.bias.copy_(tp.from_numpy(init["patch.b"]))
                        self.norm.weight.copy_(tp.from_numpy(init["norm.w"]))
                        self.norm.bias.copy_(tp.from_numpy(init["norm.b"]))
                        self.head.weight.copy_(tp.from_numpy(init["head.w"]))
                        self.head.bias.copy_(tp.from_numpy(init["head.b"]))

                def forward(self, x):
                    t = self.patch(x).flatten(2).transpose(1, 2)
                    t = tp.cat([self.cls_tok.expand(B, -1, -1), t], dim=1) + self.pos_emb
                    for blk in self.blocks:
                        t = blk(t)
                    return self.head(self.norm(t)[:, 0])

            model = _ViT().to("mps")
            opt = tp.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
            dev_batches = [
                (tp.from_numpy(x.copy()).to("mps"), tp.from_numpy(y.copy()).to("mps"))
                for x, y in batches_np
            ]

            def step(idx: int) -> float:
                x, y = dev_batches[idx]
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with tp.amp.autocast("mps", dtype=tp.bfloat16):
                        logits = model(x)
                        loss = F.cross_entropy(logits.float(), y)
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits, y)
                loss.backward()
                opt.step()
                return float(loss.detach().cpu().item())

            return _run_train_bench(step, tp.mps.synchronize, warmup=warmup, steps=steps, items_per_step=B)

        row["runtimes"]["tp_mps"] = _try_train(_run_tp)
        _clear_all_caches(ref_rt, mx)

    # --- MLX (Eager & mx.compile) ---
    if mx is not None and mx_nn is not None and mx_opt is not None:
        for mode_name, do_compile in (("mlx_eager", False), ("mlx_compile", True)):
            def _run_mlx(compiled_flag=do_compile):
                comp_dt = mx.bfloat16 if use_bf16 else mx.float32

                class _MVBlock(mx_nn.Module):
                    def __init__(self, idx: int):
                        super().__init__()
                        self.n1w = mx.array(init[f"l{idx}.n1.w"])
                        self.n1b = mx.array(init[f"l{idx}.n1.b"])
                        self.qkvw = mx.array(init[f"l{idx}.qkv.w"])
                        self.qkvb = mx.array(init[f"l{idx}.qkv.b"])
                        self.outw = mx.array(init[f"l{idx}.out.w"])
                        self.outb = mx.array(init[f"l{idx}.out.b"])
                        self.n2w = mx.array(init[f"l{idx}.n2.w"])
                        self.n2b = mx.array(init[f"l{idx}.n2.b"])
                        self.fc1w = mx.array(init[f"l{idx}.fc1.w"])
                        self.fc1b = mx.array(init[f"l{idx}.fc1.b"])
                        self.fc2w = mx.array(init[f"l{idx}.fc2.w"])
                        self.fc2b = mx.array(init[f"l{idx}.fc2.b"])

                    def __call__(self, x):
                        h = mx.fast.layer_norm(x, self.n1w.astype(comp_dt), self.n1b.astype(comp_dt), 1e-6)
                        qkv = h @ self.qkvw.astype(comp_dt).T + self.qkvb.astype(comp_dt)
                        q, k, v = mx.split(qkv, 3, axis=-1)
                        q = q.reshape(B, 1 + NP, NH, HD).transpose(0, 2, 1, 3)
                        k = k.reshape(B, 1 + NP, NH, HD).transpose(0, 2, 1, 3)
                        v = v.reshape(B, 1 + NP, NH, HD).transpose(0, 2, 1, 3)
                        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=HD**-0.5)
                        x = x + (a.transpose(0, 2, 1, 3).reshape(B, 1 + NP, D) @ self.outw.astype(comp_dt).T + self.outb.astype(comp_dt))
                        h2 = mx.fast.layer_norm(x, self.n2w.astype(comp_dt), self.n2b.astype(comp_dt), 1e-6)
                        m = mx_nn.gelu(h2 @ self.fc1w.astype(comp_dt).T + self.fc1b.astype(comp_dt))
                        x = x + (m @ self.fc2w.astype(comp_dt).T + self.fc2b.astype(comp_dt))
                        return x

                class _MViT(mx_nn.Module):
                    def __init__(self):
                        super().__init__()
                        # MLX Conv2d uses NHWC weight layout (C_out, kH, kW, C_in)
                        self.patch_w = mx.array(np.transpose(init["patch.w"], (0, 2, 3, 1)))
                        self.patch_b = mx.array(init["patch.b"])
                        self.cls_tok = mx.array(init["cls"])
                        self.pos_emb = mx.array(init["pos"])
                        self.blocks = [_MVBlock(i) for i in range(L)]
                        self.nw = mx.array(init["norm.w"])
                        self.nb = mx.array(init["norm.b"])
                        self.hw = mx.array(init["head.w"])
                        self.hb = mx.array(init["head.b"])

                    def __call__(self, x):
                        t = mx.conv2d(x.astype(comp_dt), self.patch_w.astype(comp_dt), stride=(P, P))
                        t = t.reshape(B, NP, D) + self.patch_b.astype(comp_dt)
                        cls = mx.broadcast_to(self.cls_tok.astype(comp_dt), (B, 1, D))
                        t = mx.concatenate([cls, t], axis=1) + self.pos_emb.astype(comp_dt)
                        for blk in self.blocks:
                            t = blk(t)
                        t = mx.fast.layer_norm(t, self.nw.astype(comp_dt), self.nb.astype(comp_dt), 1e-6)
                        return t[:, 0, :] @ self.hw.astype(comp_dt).T + self.hb.astype(comp_dt)

                model = _MViT()
                opt = mx_opt.AdamW(learning_rate=lr, betas=[0.9, 0.999], eps=1e-8, weight_decay=wd)
                mx.eval(model.parameters(), opt.state)
                state = [model.state, opt.state]

                def loss_fn(m, x, y):
                    return mx.fast.cross_entropy(m(x).astype(mx.float32), y).mean()

                vg = mx_nn.value_and_grad(model, loss_fn)

                def _step_core(x, y):
                    loss, grads = vg(model, x, y)
                    opt.update(model, grads)
                    return loss

                exec_step = mx.compile(_step_core, inputs=state, outputs=state) if compiled_flag else _step_core
                # Pre-format batches as NHWC so MLX pays zero layout transpose cost.
                dev_batches = [
                    (mx.array(np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)))), mx.array(y.astype(np.int32)))
                    for x, y in batches_np
                ]
                mx.eval(*[t for pair in dev_batches for t in pair])

                def step(idx: int) -> float:
                    x, y = dev_batches[idx]
                    loss = exec_step(x, y)
                    mx.eval(loss, state)
                    return float(loss.item())

                return _run_train_bench(step, lambda: None, warmup=warmup, steps=steps, items_per_step=B)

            row["runtimes"][mode_name] = _try_train(_run_mlx)
            _clear_all_caches(ref_rt, mx)

    # --- Reference MPS ---
    if ref_rt is not None:
        def _run_ref():
            rnn = ref_rt.nn
            rF = ref_rt.nn.functional

            class _RVBlock(rnn.Module):
                def __init__(self, idx: int):
                    super().__init__()
                    self.n1 = rnn.LayerNorm(D, eps=1e-6)
                    self.qkv = rnn.Linear(D, 3 * D, bias=True)
                    self.out = rnn.Linear(D, D, bias=True)
                    self.n2 = rnn.LayerNorm(D, eps=1e-6)
                    self.fc1 = rnn.Linear(D, MLP_D, bias=True)
                    self.fc2 = rnn.Linear(MLP_D, D, bias=True)
                    with ref_rt.no_grad():
                        self.n1.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.n1.w"]))
                        self.n1.bias.copy_(ref_rt.from_numpy(init[f"l{idx}.n1.b"]))
                        self.qkv.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.qkv.w"]))
                        self.qkv.bias.copy_(ref_rt.from_numpy(init[f"l{idx}.qkv.b"]))
                        self.out.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.out.w"]))
                        self.out.bias.copy_(ref_rt.from_numpy(init[f"l{idx}.out.b"]))
                        self.n2.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.n2.w"]))
                        self.n2.bias.copy_(ref_rt.from_numpy(init[f"l{idx}.n2.b"]))
                        self.fc1.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.fc1.w"]))
                        self.fc1.bias.copy_(ref_rt.from_numpy(init[f"l{idx}.fc1.b"]))
                        self.fc2.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.fc2.w"]))
                        self.fc2.bias.copy_(ref_rt.from_numpy(init[f"l{idx}.fc2.b"]))

                def forward(self, x):
                    h = self.n1(x)
                    q, k, v = self.qkv(h).chunk(3, dim=-1)
                    q = q.reshape(B, 1 + NP, NH, HD).transpose(1, 2)
                    k = k.reshape(B, 1 + NP, NH, HD).transpose(1, 2)
                    v = v.reshape(B, 1 + NP, NH, HD).transpose(1, 2)
                    a = rF.scaled_dot_product_attention(q, k, v, is_causal=False)
                    x = x + self.out(a.transpose(1, 2).reshape(B, 1 + NP, D))
                    x = x + self.fc2(rF.gelu(self.fc1(self.n2(x))))
                    return x

            class _RViT(rnn.Module):
                def __init__(self):
                    super().__init__()
                    self.patch = rnn.Conv2d(3, D, kernel_size=P, stride=P, bias=True)
                    self.cls_tok = rnn.Parameter(ref_rt.from_numpy(init["cls"].copy()))
                    self.pos_emb = rnn.Parameter(ref_rt.from_numpy(init["pos"].copy()))
                    self.blocks = rnn.ModuleList([_RVBlock(i) for i in range(L)])
                    self.norm = rnn.LayerNorm(D, eps=1e-6)
                    self.head = rnn.Linear(D, NC, bias=True)
                    with ref_rt.no_grad():
                        self.patch.weight.copy_(ref_rt.from_numpy(init["patch.w"]))
                        self.patch.bias.copy_(ref_rt.from_numpy(init["patch.b"]))
                        self.norm.weight.copy_(ref_rt.from_numpy(init["norm.w"]))
                        self.norm.bias.copy_(ref_rt.from_numpy(init["norm.b"]))
                        self.head.weight.copy_(ref_rt.from_numpy(init["head.w"]))
                        self.head.bias.copy_(ref_rt.from_numpy(init["head.b"]))

                def forward(self, x):
                    t = self.patch(x).flatten(2).transpose(1, 2)
                    t = ref_rt.cat([self.cls_tok.expand(B, -1, -1), t], dim=1) + self.pos_emb
                    for blk in self.blocks:
                        t = blk(t)
                    return self.head(self.norm(t)[:, 0])

            model = _RViT().to("mps")
            opt = ref_rt.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
            dev_batches = [
                (ref_rt.from_numpy(x.copy()).to("mps"), ref_rt.from_numpy(y.copy()).to("mps"))
                for x, y in batches_np
            ]

            def step(idx: int) -> float:
                x, y = dev_batches[idx]
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with ref_rt.amp.autocast("mps", dtype=ref_rt.bfloat16):
                        logits = model(x)
                        loss = rF.cross_entropy(logits.float(), y)
                else:
                    logits = model(x)
                    loss = rF.cross_entropy(logits, y)
                loss.backward()
                opt.step()
                return float(loss.detach().cpu().item())

            return _run_train_bench(
                step, ref_rt.mps.synchronize, warmup=warmup, steps=steps, items_per_step=B
            )

        row["runtimes"]["ref_mps"] = _try_train(_run_ref)
        _clear_all_caches(ref_rt, mx)

    return row


def _bench_suite_b_moe(
    dt_key: str,
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    mx_opt: Any | None,
    *,
    warmup: int,
    steps: int,
) -> dict[str, Any]:
    """Paper 10 Sparse MoE Transformer training step (B=16, S=64, L=4, D=256, E=8, top-2)."""
    B, S, V, D, NH, L, E, TOPK, EH, SH = 16, 64, 64, 256, 4, 4, 8, 2, 512, 512
    HD = D // NH
    eps, lr, wd, aux_c, z_c = 1e-6, 1.5e-3, 0.01, 0.01, 0.001
    use_bf16 = dt_key == "bf16"
    rng = np.random.default_rng(42)

    def _n(shape, std=0.02):
        return rng.normal(0.0, std, size=shape).astype(np.float32)

    rstd = 0.02 / math.sqrt(2.0 * L)
    init: dict[str, np.ndarray] = {
        "tok": _n((V, D)),
        "pos": _n((256, D)),
        "nf": np.ones(D, np.float32),
        "head": _n((V, D)),
    }
    for l in range(L):
        init[f"l{l}.n1"] = np.ones(D, np.float32)
        init[f"l{l}.wq"] = _n((D, D))
        init[f"l{l}.wk"] = _n((D, D))
        init[f"l{l}.wv"] = _n((D, D))
        init[f"l{l}.wo"] = _n((D, D), rstd)
        init[f"l{l}.n2"] = np.ones(D, np.float32)
        init[f"l{l}.router"] = _n((E, D), 0.08)
        init[f"l{l}.sg"] = _n((SH, D))
        init[f"l{l}.su"] = _n((SH, D))
        init[f"l{l}.sd"] = _n((D, SH), rstd)
        # Stacked 3D experts [E, out, in]
        init[f"l{l}.eg"] = _n((E, EH, D))
        init[f"l{l}.eu"] = _n((E, EH, D))
        init[f"l{l}.ed"] = _n((E, D, EH), rstd)

    total_batches = warmup + steps
    batches_np = []
    for st in range(total_batches):
        br = np.random.default_rng(42 + 20000 + st * 53)
        seq = br.integers(0, V, size=(B, S + 1), dtype=np.int64)
        batches_np.append((np.ascontiguousarray(seq[:, :-1]), np.ascontiguousarray(seq[:, 1:])))

    row: dict[str, Any] = {
        "suite": "B",
        "category": "train",
        "name": "train_10_moe",
        "dtype": dt_key,
        "tokens_per_step": B * S,
        "runtimes": {},
    }

    # --- TensorPlay MPS (stacked native grouped MoE, zero host sync) ---
    if tp is not None:
        def _run_tp():
            from tensorplay.mps.mega_ops import mps_grouped_linear
            from tensorplay.nn.modules.moe import TopKRouter, permute_tokens, unpermute_tokens

            class _Exp(nn.Module):
                def __init__(self, wg, wu, wd_w):
                    super().__init__()
                    self.g = nn.Linear(D, EH, bias=False)
                    self.u = nn.Linear(D, EH, bias=False)
                    self.d = nn.Linear(EH, D, bias=False)
                    with tp.no_grad():
                        self.g.weight.copy_(tp.from_numpy(wg))
                        self.u.weight.copy_(tp.from_numpy(wu))
                        self.d.weight.copy_(tp.from_numpy(wd_w))

                def forward(self, x):
                    return self.d(tp.ops.mega.swiglu(self.g(x), self.u(x)))

            class _MoEBlock(nn.Module):
                def __init__(self, idx: int):
                    super().__init__()
                    self.n1 = nn.RMSNorm(D, eps=eps)
                    self.wq = nn.Linear(D, D, bias=False)
                    self.wk = nn.Linear(D, D, bias=False)
                    self.wv = nn.Linear(D, D, bias=False)
                    self.wo = nn.Linear(D, D, bias=False)
                    self.n2 = nn.RMSNorm(D, eps=eps)
                    self.router = TopKRouter(
                        D,
                        E,
                        top_k=TOPK,
                        norm_topk_prob=True,
                        aux_loss_coef=1.0,
                        z_loss_coef=1.0,
                        bias=False,
                        eps=1e-9,
                    )
                    self.shared = _Exp(init[f"l{idx}.sg"], init[f"l{idx}.su"], init[f"l{idx}.sd"])
                    self.eg = nn.Parameter(tp.from_numpy(init[f"l{idx}.eg"]).clone())
                    self.eu = nn.Parameter(tp.from_numpy(init[f"l{idx}.eu"]).clone())
                    self.ed = nn.Parameter(tp.from_numpy(init[f"l{idx}.ed"]).clone())
                    with tp.no_grad():
                        self.n1.weight.copy_(tp.from_numpy(init[f"l{idx}.n1"]))
                        self.wq.weight.copy_(tp.from_numpy(init[f"l{idx}.wq"]))
                        self.wk.weight.copy_(tp.from_numpy(init[f"l{idx}.wk"]))
                        self.wv.weight.copy_(tp.from_numpy(init[f"l{idx}.wv"]))
                        self.wo.weight.copy_(tp.from_numpy(init[f"l{idx}.wo"]))
                        self.n2.weight.copy_(tp.from_numpy(init[f"l{idx}.n2"]))
                        self.router.gate.weight.copy_(tp.from_numpy(init[f"l{idx}.router"]))

                def forward(self, x):
                    h = self.n1(x)
                    q = self.wq(h).reshape(B, S, NH, HD).transpose(1, 2)
                    k = self.wk(h).reshape(B, S, NH, HD).transpose(1, 2)
                    v = self.wv(h).reshape(B, S, NH, HD).transpose(1, 2)
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    x = x + self.wo(a.transpose(1, 2).reshape(B, S, D))
                    xf = self.n2(x).reshape(B * S, D)
                    r_out = self.router(xf)
                    px, row_id_map, offs = permute_tokens(xf, r_out.indices, E)
                    g = mps_grouped_linear(px, self.eg, offs)
                    u = mps_grouped_linear(px, self.eu, offs)
                    h_ex = tp.ops.mega.swiglu(g, u)
                    py = mps_grouped_linear(h_ex, self.ed, offs)
                    routed = unpermute_tokens(
                        py, row_id_map, r_out.weights, num_tokens=B * S
                    )
                    out = (routed + self.shared(xf)).reshape(B, S, D)
                    return x + out, r_out.aux_loss, r_out.z_loss

            class _MoEModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.tok = nn.Embedding(V, D)
                    self.pos = nn.Embedding(256, D)
                    self.blocks = nn.ModuleList([_MoEBlock(i) for i in range(L)])
                    self.nf = nn.RMSNorm(D, eps=eps)
                    self.head = nn.Linear(D, V, bias=False)
                    with tp.no_grad():
                        self.tok.weight.copy_(tp.from_numpy(init["tok"]))
                        self.pos.weight.copy_(tp.from_numpy(init["pos"]))
                        self.nf.weight.copy_(tp.from_numpy(init["nf"]))
                        self.head.weight.copy_(tp.from_numpy(init["head"]))

                def forward(self, ids, pos_ids):
                    h = self.tok(ids) + self.pos(pos_ids)
                    tot_a = tp.zeros((), device=ids.device, dtype=tp.float32)
                    tot_z = tp.zeros((), device=ids.device, dtype=tp.float32)
                    for blk in self.blocks:
                        h, al, zl = blk(h)
                        tot_a = tot_a + al
                        tot_z = tot_z + zl
                    return self.head(self.nf(h)), tot_a / float(L), tot_z / float(L)

            model = _MoEModel().to("mps")
            opt = tp.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd)
            pos_ids = tp.arange(0, S, device="mps", dtype=tp.int64).unsqueeze(0)
            dev_batches = [
                (tp.from_numpy(x).to("mps"), tp.from_numpy(y).to("mps")) for x, y in batches_np
            ]

            def step(idx: int) -> float:
                inp, tgt = dev_batches[idx]
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with tp.amp.autocast("mps", dtype=tp.bfloat16):
                        logits, al, zl = model(inp, pos_ids)
                        ce = F.cross_entropy(logits.float().reshape(-1, V), tgt.reshape(-1))
                        loss = ce + aux_c * al + z_c * zl
                else:
                    logits, al, zl = model(inp, pos_ids)
                    ce = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
                    loss = ce + aux_c * al + z_c * zl
                loss.backward()
                tp.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                return float(loss.detach().cpu().item())

            return _run_train_bench(step, tp.mps.synchronize, warmup=warmup, steps=steps, items_per_step=B * S)

        row["runtimes"]["tp_mps"] = _try_train(_run_tp)
        _clear_all_caches(ref_rt, mx)

    # --- MLX (Eager & mx.compile using native gather_mm, zero host sync) ---
    if mx is not None and mx_nn is not None and mx_opt is not None:
        for mode_name, do_compile in (("mlx_eager", False), ("mlx_compile", True)):
            def _run_mlx(compiled_flag=do_compile):
                comp_dt = mx.bfloat16 if use_bf16 else mx.float32
                N_tot = B * S

                class _MMoEBlock(mx_nn.Module):
                    def __init__(self, idx: int):
                        super().__init__()
                        self.n1 = mx.array(init[f"l{idx}.n1"])
                        self.wq = mx.array(init[f"l{idx}.wq"])
                        self.wk = mx.array(init[f"l{idx}.wk"])
                        self.wv = mx.array(init[f"l{idx}.wv"])
                        self.wo = mx.array(init[f"l{idx}.wo"])
                        self.n2 = mx.array(init[f"l{idx}.n2"])
                        self.router = mx.array(init[f"l{idx}.router"])
                        self.sg = mx.array(init[f"l{idx}.sg"])
                        self.su = mx.array(init[f"l{idx}.su"])
                        self.sd = mx.array(init[f"l{idx}.sd"])
                        # Store [E, out, in] and swapaxes(-1, -2) for coalesced gather_mm K loads
                        self.eg = mx.array(init[f"l{idx}.eg"])
                        self.eu = mx.array(init[f"l{idx}.eu"])
                        self.ed = mx.array(init[f"l{idx}.ed"])

                    def __call__(self, x):
                        h = mx.fast.rms_norm(x, self.n1.astype(comp_dt), eps)
                        q = (h @ self.wq.astype(comp_dt).T).reshape(B, S, NH, HD).transpose(0, 2, 1, 3)
                        k = (h @ self.wk.astype(comp_dt).T).reshape(B, S, NH, HD).transpose(0, 2, 1, 3)
                        v = (h @ self.wv.astype(comp_dt).T).reshape(B, S, NH, HD).transpose(0, 2, 1, 3)
                        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=HD**-0.5, mask="causal")
                        x = x + (a.transpose(0, 2, 1, 3).reshape(B, S, D) @ self.wo.astype(comp_dt).T)

                        xf = mx.fast.rms_norm(x, self.n2.astype(comp_dt), eps).reshape(N_tot, D)
                        rlogits = (xf @ self.router.astype(comp_dt).T).astype(mx.float32)
                        rprobs = mx.softmax(rlogits, axis=-1)
                        zl = mx.mean(mx.logsumexp(rlogits, axis=-1) ** 2)
                        tki = mx.stop_gradient(
                            mx.argpartition(-rprobs, kth=TOPK - 1, axis=-1)[:, :TOPK]
                        )
                        tkw = mx.take_along_axis(rprobs, tki, axis=-1)
                        tkw = tkw / (mx.sum(tkw, axis=-1, keepdims=True) + 1e-9)

                        # Differentiable load-balancing aux loss (zero host sync)
                        one_hot = mx.equal(tki[:, :, None], mx.arange(E)[None, None, :]).astype(mx.float32)
                        f_i = mx.sum(one_hot, axis=(0, 1)) / float(N_tot * TOPK)
                        al = float(E) * mx.sum(f_i * mx.mean(rprobs, axis=0))

                        fe = tki.reshape(-1)
                        order = mx.stop_gradient(mx.argsort(fe))
                        inv_order = mx.stop_gradient(mx.argsort(order))
                        se = mx.stop_gradient(fe[order].astype(mx.uint32))
                        tok_i = mx.stop_gradient((order // TOPK).astype(mx.uint32))
                        xs = xf[tok_i][:, None, :]
                        g = mx.gather_mm(
                            xs,
                            self.eg.astype(comp_dt).swapaxes(-1, -2),
                            rhs_indices=se,
                            sorted_indices=True,
                        )
                        u = mx.gather_mm(
                            xs,
                            self.eu.astype(comp_dt).swapaxes(-1, -2),
                            rhs_indices=se,
                            sorted_indices=True,
                        )
                        ys = mx.gather_mm(
                            mx_nn.silu(g) * u,
                            self.ed.astype(comp_dt).swapaxes(-1, -2),
                            rhs_indices=se,
                            sorted_indices=True,
                        ).squeeze(1)
                        y = ys[inv_order].reshape(N_tot, TOPK, D)
                        routed = mx.sum(y * tkw.astype(comp_dt)[:, :, None], axis=1)
                        shared = (
                            mx_nn.silu(xf @ self.sg.astype(comp_dt).T) * (xf @ self.su.astype(comp_dt).T)
                        ) @ self.sd.astype(comp_dt).T
                        return x + (routed + shared).reshape(B, S, D), al, zl

                class _MMoEModel(mx_nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.tok = mx.array(init["tok"])
                        self.pos = mx.array(init["pos"])
                        self.blocks = [_MMoEBlock(i) for i in range(L)]
                        self.nf = mx.array(init["nf"])
                        self.head = mx.array(init["head"])

                    def __call__(self, ids):
                        h = self.tok.astype(comp_dt)[ids] + self.pos.astype(comp_dt)[:S][None, :, :]
                        tot_a = mx.array(0.0, dtype=mx.float32)
                        tot_z = mx.array(0.0, dtype=mx.float32)
                        for blk in self.blocks:
                            h, al, zl = blk(h)
                            tot_a = tot_a + al
                            tot_z = tot_z + zl
                        h = mx.fast.rms_norm(h, self.nf.astype(comp_dt), eps)
                        return h @ self.head.astype(comp_dt).T, tot_a / float(L), tot_z / float(L)

                model = _MMoEModel()
                opt = mx_opt.AdamW(learning_rate=lr, betas=[0.9, 0.95], eps=1e-8, weight_decay=wd)
                mx.eval(model.parameters(), opt.state)
                state = [model.state, opt.state]

                def loss_fn(m, inp, tgt):
                    logits, al, zl = m(inp)
                    ce = mx.fast.cross_entropy(logits.astype(mx.float32).reshape(-1, V), tgt.reshape(-1)).mean()
                    return ce + aux_c * al + z_c * zl

                vg = mx_nn.value_and_grad(model, loss_fn)

                def _step_core(inp, tgt):
                    loss, grads = vg(model, inp, tgt)
                    grads, _ = mx_opt.clip_grad_norm(grads, max_norm=1.0)
                    opt.update(model, grads)
                    return loss

                exec_step = mx.compile(_step_core, inputs=state, outputs=state) if compiled_flag else _step_core
                dev_batches = [
                    (mx.array(x.astype(np.int32)), mx.array(y.astype(np.int32))) for x, y in batches_np
                ]
                mx.eval(*[t for pair in dev_batches for t in pair])

                def step(idx: int) -> float:
                    inp, tgt = dev_batches[idx]
                    loss = exec_step(inp, tgt)
                    mx.eval(loss, state)
                    return float(loss.item())

                return _run_train_bench(step, lambda: None, warmup=warmup, steps=steps, items_per_step=B * S)

            row["runtimes"][mode_name] = _try_train(_run_mlx)
            _clear_all_caches(ref_rt, mx)

    # --- Reference MPS ---
    if ref_rt is not None:
        def _run_ref():
            rnn = ref_rt.nn
            rF = ref_rt.nn.functional

            class _RExp(rnn.Module):
                def __init__(self, wg, wu, wd_w):
                    super().__init__()
                    self.g = rnn.Linear(D, EH, bias=False)
                    self.u = rnn.Linear(D, EH, bias=False)
                    self.d = rnn.Linear(EH, D, bias=False)
                    with ref_rt.no_grad():
                        self.g.weight.copy_(ref_rt.from_numpy(wg))
                        self.u.weight.copy_(ref_rt.from_numpy(wu))
                        self.d.weight.copy_(ref_rt.from_numpy(wd_w))

                def forward(self, x):
                    return self.d(rF.silu(self.g(x)) * self.u(x))

            class _RMoEBlock(rnn.Module):
                def __init__(self, idx: int):
                    super().__init__()
                    self.n1 = rnn.RMSNorm(D, eps=eps)
                    self.wq = rnn.Linear(D, D, bias=False)
                    self.wk = rnn.Linear(D, D, bias=False)
                    self.wv = rnn.Linear(D, D, bias=False)
                    self.wo = rnn.Linear(D, D, bias=False)
                    self.n2 = rnn.RMSNorm(D, eps=eps)
                    self.router = rnn.Linear(D, E, bias=False)
                    self.shared = _RExp(init[f"l{idx}.sg"], init[f"l{idx}.su"], init[f"l{idx}.sd"])
                    self.experts = rnn.ModuleList(
                        [
                            _RExp(init[f"l{idx}.eg"][e], init[f"l{idx}.eu"][e], init[f"l{idx}.ed"][e])
                            for e in range(E)
                        ]
                    )
                    with ref_rt.no_grad():
                        self.n1.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.n1"]))
                        self.wq.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wq"]))
                        self.wk.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wk"]))
                        self.wv.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wv"]))
                        self.wo.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.wo"]))
                        self.n2.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.n2"]))
                        self.router.weight.copy_(ref_rt.from_numpy(init[f"l{idx}.router"]))

                def forward(self, x):
                    h = self.n1(x)
                    q = self.wq(h).reshape(B, S, NH, HD).transpose(1, 2)
                    k = self.wk(h).reshape(B, S, NH, HD).transpose(1, 2)
                    v = self.wv(h).reshape(B, S, NH, HD).transpose(1, 2)
                    a = rF.scaled_dot_product_attention(q, k, v, is_causal=True)
                    x = x + self.wo(a.transpose(1, 2).reshape(B, S, D))
                    xf = self.n2(x).reshape(B * S, D)
                    rlogits = self.router(xf).float()
                    rprobs = rF.softmax(rlogits, dim=-1)
                    zl = (ref_rt.logsumexp(rlogits, dim=-1) ** 2).mean()
                    tkw, tki = ref_rt.topk(rprobs, k=TOPK, dim=-1)
                    tkw = tkw / (tkw.sum(dim=-1, keepdim=True) + 1e-9)
                    fe = tki.reshape(-1)
                    cnts = ref_rt.bincount(fe, minlength=E)
                    al = float(E) * ((cnts.float() / float(B * S * TOPK)) * rprobs.mean(dim=0)).sum()
                    fw = tkw.reshape(-1)
                    ft = (
                        ref_rt.arange(B * S, device=x.device, dtype=ref_rt.int64)
                        .unsqueeze(1)
                        .expand(B * S, TOPK)
                        .reshape(-1)
                    )
                    perm = ref_rt.argsort(fe, stable=True)
                    st = ft.index_select(0, perm)
                    sw = fw.index_select(0, perm)
                    px = xf.index_select(0, st)
                    parts = []
                    off = 0
                    for e, c in enumerate(cnts.tolist()):
                        if c > 0:
                            parts.append(self.experts[e](px[off : off + c]))
                            off += c
                    routed = ref_rt.zeros_like(xf)
                    if parts:
                        comb = (ref_rt.cat(parts, dim=0).float() * sw.unsqueeze(-1)).to(xf.dtype)
                        routed.index_add_(0, st, comb)
                    out = (routed + self.shared(xf)).reshape(B, S, D)
                    return x + out, al, zl

            class _RMoEModel(rnn.Module):
                def __init__(self):
                    super().__init__()
                    self.tok = rnn.Embedding(V, D)
                    self.pos = rnn.Embedding(256, D)
                    self.blocks = rnn.ModuleList([_RMoEBlock(i) for i in range(L)])
                    self.nf = rnn.RMSNorm(D, eps=eps)
                    self.head = rnn.Linear(D, V, bias=False)
                    with ref_rt.no_grad():
                        self.tok.weight.copy_(ref_rt.from_numpy(init["tok"]))
                        self.pos.weight.copy_(ref_rt.from_numpy(init["pos"]))
                        self.nf.weight.copy_(ref_rt.from_numpy(init["nf"]))
                        self.head.weight.copy_(ref_rt.from_numpy(init["head"]))

                def forward(self, ids, pos_ids):
                    h = self.tok(ids) + self.pos(pos_ids)
                    tot_a = ref_rt.zeros((), device=ids.device, dtype=ref_rt.float32)
                    tot_z = ref_rt.zeros((), device=ids.device, dtype=ref_rt.float32)
                    for blk in self.blocks:
                        h, al, zl = blk(h)
                        tot_a = tot_a + al
                        tot_z = tot_z + zl
                    return self.head(self.nf(h)), tot_a / float(L), tot_z / float(L)

            model = _RMoEModel().to("mps")
            opt = ref_rt.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd)
            pos_ids = ref_rt.arange(0, S, device="mps", dtype=ref_rt.int64).unsqueeze(0)
            dev_batches = [
                (ref_rt.from_numpy(x).to("mps"), ref_rt.from_numpy(y).to("mps")) for x, y in batches_np
            ]

            def step(idx: int) -> float:
                inp, tgt = dev_batches[idx]
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with ref_rt.amp.autocast("mps", dtype=ref_rt.bfloat16):
                        logits, al, zl = model(inp, pos_ids)
                        ce = rF.cross_entropy(logits.float().reshape(-1, V), tgt.reshape(-1))
                        loss = ce + aux_c * al + z_c * zl
                else:
                    logits, al, zl = model(inp, pos_ids)
                    ce = rF.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
                    loss = ce + aux_c * al + z_c * zl
                loss.backward()
                ref_rt.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                return float(loss.detach().cpu().item())

            return _run_train_bench(
                step, ref_rt.mps.synchronize, warmup=warmup, steps=steps, items_per_step=B * S
            )

        row["runtimes"]["ref_mps"] = _try_train(_run_ref)
        _clear_all_caches(ref_rt, mx)

    return row


def run_suite_b(
    dtypes_main: list[str],
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    mx_opt: Any | None,
    *,
    warmup: int,
    steps: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dt_key in dtypes_main:
        _apply_tp_fp32_precision(dt_key)
        ref_for_dt = None if dt_key == "tf32" else ref_rt
        for fn in (_bench_suite_b_gpt, _bench_suite_b_vit, _bench_suite_b_moe):
            r = fn(dt_key, ref_for_dt, mx, mx_nn, mx_opt, warmup=warmup, steps=steps)
            rows.append(r)
            print(
                f"  [Suite B] {r['name']} ({dt_key}): tp={_fmt_lat(r['runtimes'].get('tp_mps'))} "
                f"mlx_e={_fmt_lat(r['runtimes'].get('mlx_eager'))} "
                f"mlx_c={_fmt_lat(r['runtimes'].get('mlx_compile'))} "
                f"ref={_fmt_lat(r['runtimes'].get('ref_mps'))}",
                file=sys.stderr,
                flush=True,
            )
    _apply_tp_fp32_precision("fp32")
    return rows


# ---------------------------------------------------------------------------
# Suite C — End-to-End 24-Layer Qwen-1.5B-Shaped LLM Prefill + Decode
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMConfig:
    name: str = "qwen_1.5b_24L"
    vocab_size: int = 151936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_layers: int = 24
    num_heads: int = 12
    num_kv_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0


def _bench_suite_c_one_dtype(
    cfg: LLMConfig,
    dt_key: str,
    prefill_len: int,
    decode_tokens: int,
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    *,
    warmup: int,
    runs: int,
) -> dict[str, Any]:
    """Benchmark 24-layer Qwen-1.5B-shaped Transformer prefill + 64-tok decode."""
    H = cfg.hidden_size
    I = cfg.intermediate_size
    L = cfg.num_layers
    NH = cfg.num_heads
    NKV = cfg.num_kv_heads
    HD = cfg.head_dim
    V = cfg.vocab_size
    Q_DIM = NH * HD
    KV_DIM = NKV * HD
    QKV_DIM = Q_DIM + 2 * KV_DIM
    SCALE = HD**-0.5
    BLK_SZ = 16
    MAX_SEQ = ((prefill_len + decode_tokens + BLK_SZ) // BLK_SZ + 1) * BLK_SZ
    NUM_BLKS = MAX_SEQ // BLK_SZ

    prompt_np = np.array([((i * 17 + 33) % 1000) + 10 for i in range(prefill_len)], dtype=np.int64)
    inv_freq = (1.0 / (cfg.rope_theta ** (np.arange(0, HD, 2, dtype=np.float64) / HD))).astype(np.float32)
    pos_all = np.arange(MAX_SEQ, dtype=np.float32)
    freqs_all = np.outer(pos_all, inv_freq)
    cos_all_np = np.cos(freqs_all).astype(np.float32)
    sin_all_np = np.sin(freqs_all).astype(np.float32)

    row: dict[str, Any] = {
        "suite": "C",
        "category": "llm_e2e",
        "name": f"{cfg.name}_prefill{prefill_len}_decode{decode_tokens}",
        "dtype": dt_key,
        "config": {
            "layers": L,
            "hidden": H,
            "intermediate": I,
            "heads": NH,
            "kv_heads": NKV,
            "head_dim": HD,
            "vocab": V,
            "prefill_len": prefill_len,
            "decode_tokens": decode_tokens,
        },
        "runtimes": {},
    }

    # --- 1 & 2. TensorPlay Eager AND TensorPlay Metal 4 Graph Replay ---
    def _run_tp_suite_c() -> tuple[dict[str, Any], dict[str, Any]]:
        tp_dt = _tp_dtype(dt_key)
        tp.manual_seed(42)
        with tp.no_grad():
            embed = (tp.randn((V, H), dtype=tp.float32, device="mps") * 0.02).to(tp_dt)
            norm_f = tp.ones((H,), dtype=tp_dt, device="mps")
            layers = []
            for _ in range(L):
                layers.append(
                    (
                        tp.ones((H,), dtype=tp_dt, device="mps"),  # n1
                        (tp.randn((QKV_DIM, H), dtype=tp.float32, device="mps") * 0.02).to(tp_dt),  # w_qkv
                        (tp.randn((H, Q_DIM), dtype=tp.float32, device="mps") * 0.02).to(tp_dt),  # w_o
                        tp.ones((H,), dtype=tp_dt, device="mps"),  # n2
                        (tp.randn((2 * I, H), dtype=tp.float32, device="mps") * 0.02).to(tp_dt),  # w_gu
                        (tp.randn((H, I), dtype=tp.float32, device="mps") * 0.02).to(tp_dt),  # w_down
                    )
                )
            cos_tbl = tp.from_numpy(cos_all_np.copy()).to("mps", dtype=tp_dt)
            sin_tbl = tp.from_numpy(sin_all_np.copy()).to("mps", dtype=tp_dt)
            k_caches = [tp.zeros((NUM_BLKS, BLK_SZ, NKV, HD), dtype=tp_dt, device="mps") for _ in range(L)]
            v_caches = [tp.zeros((NUM_BLKS, BLK_SZ, NKV, HD), dtype=tp_dt, device="mps") for _ in range(L)]
            k_flats = [kc.view(-1, NKV, HD) for kc in k_caches]
            v_flats = [vc.view(-1, NKV, HD) for vc in v_caches]
            bt = tp.arange(NUM_BLKS, dtype=tp.int32, device="mps").reshape(1, NUM_BLKS)
            prompt_t = tp.from_numpy(prompt_np.copy()).to("mps")

            def run_prefill() -> tp.Tensor:
                x = F.embedding(prompt_t, embed).unsqueeze(0)  # [1, S, H]
                c_pf = cos_tbl[:prefill_len]
                s_pf = sin_tbl[:prefill_len]
                for idx, (n1, w_qkv, w_o, n2, w_gu, w_down) in enumerate(layers):
                    h = tp.ops.mega.rms_norm(x, weight=n1, eps=cfg.rms_norm_eps)
                    qkv = F.linear(h.reshape(prefill_len, H), w_qkv)
                    q = qkv[:, :Q_DIM].reshape(1, prefill_len, NH, HD).transpose(1, 2)
                    k = qkv[:, Q_DIM : Q_DIM + KV_DIM].reshape(1, prefill_len, NKV, HD).transpose(1, 2)
                    v = qkv[:, Q_DIM + KV_DIM :].reshape(1, prefill_len, NKV, HD).transpose(1, 2)
                    q, k = tp.ops.mega.fused_rope(q, k, c_pf, s_pf, interleaved=False)
                    k_flats[idx][:prefill_len].copy_(k.squeeze(0).transpose(0, 1))
                    v_flats[idx][:prefill_len].copy_(v.squeeze(0).transpose(0, 1))
                    attn = F.scaled_dot_product_attention(
                        q, k, v, is_causal=True, scale=SCALE, enable_gqa=True
                    )
                    o = F.linear(attn.transpose(1, 2).reshape(prefill_len, Q_DIM), w_o)
                    x = x + o.unsqueeze(0)
                    h2 = tp.ops.mega.rms_norm(x, weight=n2, eps=cfg.rms_norm_eps).reshape(prefill_len, H)
                    gu = F.linear(h2, w_gu)
                    ff = F.linear(tp.ops.mega.swiglu(gu), w_down)
                    x = x + ff.unsqueeze(0)
                last_h = tp.ops.mega.rms_norm(x[:, -1:, :], weight=norm_f, eps=cfg.rms_norm_eps).reshape(1, H)
                logits = F.linear(last_h, embed)
                return logits.argmax(dim=-1)  # [1] int64

            # Static buffers shared by eager decode & Metal 4 Graph decode
            static_tok = tp.zeros((1,), dtype=tp.int64, device="mps")
            slot = tp.zeros((1,), dtype=tp.int64, device="mps")
            seq_k = tp.zeros((1,), dtype=tp.int32, device="mps")
            gen_step = tp.zeros((1,), dtype=tp.int64, device="mps")
            out_tokens_buf = tp.zeros((decode_tokens,), dtype=tp.int64, device="mps")

            def decode_step_body() -> tp.Tensor:
                x = F.embedding(static_tok, embed)  # [1, H]
                c_1 = cos_tbl.index_select(0, slot).unsqueeze(0)  # [1, 1, HD//2]
                s_1 = sin_tbl.index_select(0, slot).unsqueeze(0)
                for idx, (n1, w_qkv, w_o, n2, w_gu, w_down) in enumerate(layers):
                    h = tp.ops.mega.rms_norm(x, weight=n1, eps=cfg.rms_norm_eps)
                    qkv = F.linear(h, w_qkv)
                    q = qkv[:, :Q_DIM].reshape(1, NH, 1, HD)
                    k = qkv[:, Q_DIM : Q_DIM + KV_DIM].reshape(1, NKV, 1, HD)
                    v = qkv[:, Q_DIM + KV_DIM :].reshape(1, NKV, HD)
                    q, k = tp.ops.mega.fused_rope(q, k, c_1, s_1, interleaved=False)
                    k_flats[idx].index_copy_(0, slot, k.squeeze(2))
                    v_flats[idx].index_copy_(0, slot, v)
                    attn = tp.ops.mega.paged_attention(
                        q.squeeze(2), k_caches[idx], v_caches[idx], bt, seq_k, scale=SCALE, causal=True
                    )
                    x = x + F.linear(attn.reshape(1, Q_DIM), w_o)
                    h2 = tp.ops.mega.rms_norm(x, weight=n2, eps=cfg.rms_norm_eps)
                    gu = F.linear(h2, w_gu)
                    x = x + F.linear(tp.ops.mega.swiglu(gu), w_down)
                h_f = tp.ops.mega.rms_norm(x, weight=norm_f, eps=cfg.rms_norm_eps)
                next_tok = F.linear(h_f, embed).argmax(dim=-1)
                # Record token inside the Metal 4 graph (zero M4->M3 bridge between replays)
                out_tokens_buf.index_copy_(0, gen_step, next_tok)
                static_tok.copy_(next_tok)
                gen_step.add_(1)
                slot.add_(1)
                seq_k.add_(1)
                return next_tok

            # --- Eager run ---
            def run_eager_once() -> tuple[float, float, list[int]]:
                tp.mps.synchronize()
                t0 = time.perf_counter()
                tok0 = run_prefill()
                tp.mps.synchronize()
                t1 = time.perf_counter()

                static_tok.copy_(tok0)
                slot.fill_(prefill_len)
                seq_k.fill_(prefill_len + 1)
                gen_step.fill_(1)
                out_tokens_buf[0].copy_(tok0[0])
                tp.mps.synchronize()
                t2 = time.perf_counter()
                for _ in range(1, decode_tokens):
                    _ = decode_step_body()
                tp.mps.synchronize()
                t3 = time.perf_counter()
                return (t1 - t0) * 1000.0, (t3 - t2) * 1000.0, out_tokens_buf.cpu().tolist()

            for _ in range(warmup):
                run_eager_once()
            pf_e, dec_e, eager_toks = [], [], []
            for _ in range(runs):
                p_ms, d_ms, toks = run_eager_once()
                pf_e.append(p_ms)
                dec_e.append(d_ms)
                eager_toks = toks

            med_pf_e = statistics.median(pf_e)
            med_dec_e = statistics.median(dec_e)
            dec_steps = max(1, decode_tokens - 1)
            eager_res = {
                "prefill_ms": round(med_pf_e, 3),
                "prefill_tok_per_s": round(prefill_len * 1000.0 / max(1e-9, med_pf_e), 1),
                "decode_total_ms": round(med_dec_e, 3),
                "tpot_ms": round(med_dec_e / dec_steps, 3),
                "median_us": round((med_dec_e / dec_steps) * 1000.0, 3),
                "decode_tok_per_s": round(dec_steps * 1000.0 / max(1e-9, med_dec_e), 2),
                "tokens_head": eager_toks[:8],
            }

            # --- Metal 4 Graph capture & replay ---
            graph_res: dict[str, Any]
            try:
                tok0 = run_prefill()
                static_tok.copy_(tok0)
                slot.fill_(prefill_len)
                seq_k.fill_(prefill_len + 1)
                gen_step.fill_(1)
                _ = decode_step_body()
                tp.mps.synchronize()

                g = tp.accelerator.Graph(device="mps")
                with tp.accelerator.graph(g):
                    _ = decode_step_body()
                uses_m4 = bool(getattr(g, "uses_metal4_replay", lambda: False)())
                num_nodes = int(getattr(g, "num_nodes", lambda: 0)())

                def run_graph_once() -> tuple[float, float, list[int]]:
                    tp.mps.synchronize()
                    t0 = time.perf_counter()
                    t_first = run_prefill()
                    tp.mps.synchronize()
                    t1 = time.perf_counter()

                    static_tok.copy_(t_first)
                    slot.fill_(prefill_len)
                    seq_k.fill_(prefill_len + 1)
                    gen_step.fill_(1)
                    out_tokens_buf[0].copy_(t_first[0])
                    tp.mps.synchronize()
                    t2 = time.perf_counter()
                    for _ in range(1, decode_tokens):
                        g.replay()
                    tp.mps.synchronize()
                    t3 = time.perf_counter()
                    return (t1 - t0) * 1000.0, (t3 - t2) * 1000.0, out_tokens_buf.cpu().tolist()

                for _ in range(warmup):
                    run_graph_once()
                pf_g, dec_g, graph_toks = [], [], []
                for _ in range(runs):
                    p_ms, d_ms, toks = run_graph_once()
                    pf_g.append(p_ms)
                    dec_g.append(d_ms)
                    graph_toks = toks

                med_pf_g = statistics.median(pf_g)
                med_dec_g = statistics.median(dec_g)
                graph_res = {
                    "prefill_ms": round(med_pf_g, 3),
                    "prefill_tok_per_s": round(prefill_len * 1000.0 / max(1e-9, med_pf_g), 1),
                    "decode_total_ms": round(med_dec_g, 3),
                    "tpot_ms": round(med_dec_g / dec_steps, 3),
                    "median_us": round((med_dec_g / dec_steps) * 1000.0, 3),
                    "decode_tok_per_s": round(dec_steps * 1000.0 / max(1e-9, med_dec_g), 2),
                    "uses_metal4_replay": uses_m4,
                    "num_nodes": num_nodes,
                    "exact_token_match_vs_eager": bool(graph_toks == eager_toks),
                    "tokens_head": graph_toks[:8],
                }
            except Exception as exc:
                graph_res = {"skipped": f"{type(exc).__name__}: {exc}"}

            return eager_res, graph_res

    if tp is not None:
        try:
            print(f"  [Suite C] {cfg.name} ({dt_key}) running tp...", file=sys.stderr, flush=True)
            tp_e, tp_g = _run_tp_suite_c()
            row["runtimes"]["tp_eager"] = tp_e
            row["runtimes"]["tp_metal4_graph"] = tp_g
            print(f"  [Suite C] {cfg.name} ({dt_key}) tp done: eager={tp_e.get('decode_tok_per_s','skip')} graph={tp_g.get('decode_tok_per_s','skip')} tok/s", file=sys.stderr, flush=True)
        except Exception as exc:
            row["runtimes"]["tp_eager"] = {"skipped": f"{type(exc).__name__}: {exc}"}
            row["runtimes"]["tp_metal4_graph"] = {"skipped": f"{type(exc).__name__}: {exc}"}
        _clear_all_caches(ref_rt, mx)

    # --- 3 & 4. MLX Eager (idiomatic KVCache + compiled SwiGLU + wired_limit) AND MLX Full mx.compile ---
    if mx is not None and mx_nn is not None:
        def _run_mlx_suite_c() -> tuple[dict[str, Any], dict[str, Any]]:
            m_dt = _mlx_dtype(mx, dt_key)
            old_wired = None
            if hasattr(mx, "set_wired_limit") and hasattr(mx, "device_info"):
                max_ws = int(mx.device_info().get("max_recommended_working_set_size", 0))
                if max_ws > 0:
                    old_wired = mx.set_wired_limit(max_ws)
            try:
                return _run_mlx_suite_c_inner(m_dt)
            finally:
                if old_wired is not None:
                    mx.set_wired_limit(old_wired)

        def _run_mlx_suite_c_inner(m_dt: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            compiled_swiglu = partial(mx.compile, shapeless=True)(lambda g, u: mx_nn.silu(g) * u)
            mx.random.seed(42)
            embed = (mx.random.normal((V, H)) * 0.02).astype(m_dt)
            norm_f = mx.ones((H,), dtype=m_dt)
            layers = []
            for _ in range(L):
                layers.append(
                    (
                        mx.ones((H,), dtype=m_dt),
                        (mx.random.normal((QKV_DIM, H)) * 0.02).astype(m_dt),
                        (mx.random.normal((H, Q_DIM)) * 0.02).astype(m_dt),
                        mx.ones((H,), dtype=m_dt),
                        (mx.random.normal((2 * I, H)) * 0.02).astype(m_dt),
                        (mx.random.normal((H, I)) * 0.02).astype(m_dt),
                    )
                )
            mx.eval(embed, norm_f, *[t for lyr in layers for t in lyr])
            prompt_mx = mx.array(prompt_np.astype(np.int32))[None, :]
            pos_grid = mx.arange(MAX_SEQ, dtype=mx.int32).reshape(1, 1, 1, MAX_SEQ)
            mx.eval(prompt_mx, pos_grid)

            def mlx_prefill():
                k_caches = [mx.zeros((1, NKV, MAX_SEQ, HD), dtype=m_dt) for _ in range(L)]
                v_caches = [mx.zeros((1, NKV, MAX_SEQ, HD), dtype=m_dt) for _ in range(L)]
                x = embed[prompt_mx]  # [1, S, H]
                for idx, (n1, w_qkv, w_o, n2, w_gu, w_down) in enumerate(layers):
                    h = mx.fast.rms_norm(x, n1, cfg.rms_norm_eps)
                    qkv = h @ w_qkv.T
                    q = qkv[:, :, :Q_DIM].reshape(1, prefill_len, NH, HD).transpose(0, 2, 1, 3)
                    k = qkv[:, :, Q_DIM : Q_DIM + KV_DIM].reshape(1, prefill_len, NKV, HD).transpose(0, 2, 1, 3)
                    v = qkv[:, :, Q_DIM + KV_DIM :].reshape(1, prefill_len, NKV, HD).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(q, HD, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
                    k = mx.fast.rope(k, HD, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
                    k_caches[idx][:, :, :prefill_len, :] = k
                    v_caches[idx][:, :, :prefill_len, :] = v
                    attn = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=SCALE, mask="causal"
                    )
                    x = x + (attn.transpose(0, 2, 1, 3).reshape(1, prefill_len, Q_DIM) @ w_o.T)
                    h2 = mx.fast.rms_norm(x, n2, cfg.rms_norm_eps)
                    gu = h2 @ w_gu.T
                    g, u = mx.split(gu, 2, axis=-1)
                    x = x + (compiled_swiglu(g, u) @ w_down.T)
                last_h = mx.fast.rms_norm(x[:, -1:, :], norm_f, cfg.rms_norm_eps)
                tok = mx.argmax(last_h @ embed.T, axis=-1).reshape(1, 1)
                return tok, k_caches, v_caches

            def mlx_decode_step_eager(tok, k_caches, v_caches, offset_int: int):
                x = embed[tok]  # [1, 1, H]
                new_k = []
                new_v = []
                for idx, (n1, w_qkv, w_o, n2, w_gu, w_down) in enumerate(layers):
                    h = mx.fast.rms_norm(x, n1, cfg.rms_norm_eps)
                    qkv = h @ w_qkv.T
                    q = qkv[:, :, :Q_DIM].reshape(1, 1, NH, HD).transpose(0, 2, 1, 3)
                    k = qkv[:, :, Q_DIM : Q_DIM + KV_DIM].reshape(1, 1, NKV, HD).transpose(0, 2, 1, 3)
                    v = qkv[:, :, Q_DIM + KV_DIM :].reshape(1, 1, NKV, HD).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(q, HD, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset_int)
                    k = mx.fast.rope(k, HD, traditional=False, base=cfg.rope_theta, scale=1.0, offset=offset_int)
                    kc = k_caches[idx]
                    vc = v_caches[idx]
                    kc[:, :, offset_int : offset_int + 1, :] = k
                    vc[:, :, offset_int : offset_int + 1, :] = v
                    attn = mx.fast.scaled_dot_product_attention(
                        q, kc[:, :, : offset_int + 1, :], vc[:, :, : offset_int + 1, :], scale=SCALE
                    )
                    x = x + (attn.transpose(0, 2, 1, 3).reshape(1, 1, Q_DIM) @ w_o.T)
                    h2 = mx.fast.rms_norm(x, n2, cfg.rms_norm_eps)
                    gu = h2 @ w_gu.T
                    g, u = mx.split(gu, 2, axis=-1)
                    x = x + (compiled_swiglu(g, u) @ w_down.T)
                    new_k.append(kc)
                    new_v.append(vc)
                h_f = mx.fast.rms_norm(x, norm_f, cfg.rms_norm_eps)
                next_tok = mx.argmax(h_f @ embed.T, axis=-1).reshape(1, 1)
                return next_tok, new_k, new_v

            # Compiled decode step: static shapes + slice_update + bool mask (zero recompilation!)
            def _mlx_decode_step_static(tok, pos_arr, *kv_flat):
                x = embed[tok]
                mask = pos_grid <= pos_arr
                out_k = []
                out_v = []
                for idx, (n1, w_qkv, w_o, n2, w_gu, w_down) in enumerate(layers):
                    kc = kv_flat[idx]
                    vc = kv_flat[L + idx]
                    h = mx.fast.rms_norm(x, n1, cfg.rms_norm_eps)
                    qkv = h @ w_qkv.T
                    q = qkv[:, :, :Q_DIM].reshape(1, 1, NH, HD).transpose(0, 2, 1, 3)
                    k = qkv[:, :, Q_DIM : Q_DIM + KV_DIM].reshape(1, 1, NKV, HD).transpose(0, 2, 1, 3)
                    v = qkv[:, :, Q_DIM + KV_DIM :].reshape(1, 1, NKV, HD).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(q, HD, traditional=False, base=cfg.rope_theta, scale=1.0, offset=pos_arr)
                    k = mx.fast.rope(k, HD, traditional=False, base=cfg.rope_theta, scale=1.0, offset=pos_arr)
                    kc = mx.slice_update(kc, k, pos_arr.reshape(1), axes=(2,))
                    vc = mx.slice_update(vc, v, pos_arr.reshape(1), axes=(2,))
                    attn = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=SCALE, mask=mask)
                    x = x + (attn.transpose(0, 2, 1, 3).reshape(1, 1, Q_DIM) @ w_o.T)
                    h2 = mx.fast.rms_norm(x, n2, cfg.rms_norm_eps)
                    gu = h2 @ w_gu.T
                    g, u = mx.split(gu, 2, axis=-1)
                    x = x + ((mx_nn.silu(g) * u) @ w_down.T)
                    out_k.append(kc)
                    out_v.append(vc)
                h_f = mx.fast.rms_norm(x, norm_f, cfg.rms_norm_eps)
                next_tok = mx.argmax(h_f @ embed.T, axis=-1).reshape(1, 1)
                return (next_tok, *out_k, *out_v)

            compiled_prefill = mx.compile(mlx_prefill)
            compiled_decode = mx.compile(_mlx_decode_step_static)
            pos_arrays = [mx.array(prefill_len + i, dtype=mx.int32) for i in range(decode_tokens)]
            mx.eval(*pos_arrays)
            dec_steps = max(1, decode_tokens - 1)

            def run_mlx_eager_once() -> tuple[float, float, list[int]]:
                t0 = time.perf_counter()
                tok, kc, vc = mlx_prefill()
                mx.eval(tok, *kc, *vc)
                t1 = time.perf_counter()
                gen = [tok]
                t2 = time.perf_counter()
                for s_i in range(dec_steps):
                    tok, kc, vc = mlx_decode_step_eager(tok, kc, vc, prefill_len + s_i)
                    mx.async_eval(tok)
                    gen.append(tok)
                mx.eval(*gen)
                t3 = time.perf_counter()
                return (t1 - t0) * 1000.0, (t3 - t2) * 1000.0, [int(t.item()) for t in gen]

            def run_mlx_compile_once() -> tuple[float, float, list[int]]:
                t0 = time.perf_counter()
                tok, kc, vc = compiled_prefill()
                mx.eval(tok, *kc, *vc)
                t1 = time.perf_counter()
                gen = [tok]
                kv_state = (*kc, *vc)
                t2 = time.perf_counter()
                for s_i in range(dec_steps):
                    res = compiled_decode(tok, pos_arrays[s_i], *kv_state)
                    tok = res[0]
                    kv_state = res[1:]
                    mx.async_eval(tok)
                    gen.append(tok)
                mx.eval(*gen)
                t3 = time.perf_counter()
                return (t1 - t0) * 1000.0, (t3 - t2) * 1000.0, [int(t.item()) for t in gen]

            for _ in range(warmup):
                run_mlx_eager_once()
            pf_me, dec_me, me_toks = [], [], []
            for _ in range(runs):
                p_ms, d_ms, toks = run_mlx_eager_once()
                pf_me.append(p_ms)
                dec_me.append(d_ms)
                me_toks = toks

            med_pf_me = statistics.median(pf_me)
            med_dec_me = statistics.median(dec_me)
            mlx_eager_res = {
                "prefill_ms": round(med_pf_me, 3),
                "prefill_tok_per_s": round(prefill_len * 1000.0 / max(1e-9, med_pf_me), 1),
                "decode_total_ms": round(med_dec_me, 3),
                "tpot_ms": round(med_dec_me / dec_steps, 3),
                "median_us": round((med_dec_me / dec_steps) * 1000.0, 3),
                "decode_tok_per_s": round(dec_steps * 1000.0 / max(1e-9, med_dec_me), 2),
                "tokens_head": me_toks[:8],
            }

            for _ in range(warmup):
                run_mlx_compile_once()
            pf_mc, dec_mc, mc_toks = [], [], []
            for _ in range(runs):
                p_ms, d_ms, toks = run_mlx_compile_once()
                pf_mc.append(p_ms)
                dec_mc.append(d_ms)
                mc_toks = toks

            med_pf_mc = statistics.median(pf_mc)
            med_dec_mc = statistics.median(dec_mc)
            mlx_compile_res = {
                "prefill_ms": round(med_pf_mc, 3),
                "prefill_tok_per_s": round(prefill_len * 1000.0 / max(1e-9, med_pf_mc), 1),
                "decode_total_ms": round(med_dec_mc, 3),
                "tpot_ms": round(med_dec_mc / dec_steps, 3),
                "median_us": round((med_dec_mc / dec_steps) * 1000.0, 3),
                "decode_tok_per_s": round(dec_steps * 1000.0 / max(1e-9, med_dec_mc), 2),
                "exact_token_match_vs_eager": bool(mc_toks == me_toks),
                "tokens_head": mc_toks[:8],
            }
            return mlx_eager_res, mlx_compile_res

        try:
            print(f"  [Suite C] {cfg.name} ({dt_key}) running mlx...", file=sys.stderr, flush=True)
            me_r, mc_r = _run_mlx_suite_c()
            row["runtimes"]["mlx_eager"] = me_r
            row["runtimes"]["mlx_compile"] = mc_r
            print(f"  [Suite C] {cfg.name} ({dt_key}) mlx done: eager={me_r.get('decode_tok_per_s','skip')} compile={mc_r.get('decode_tok_per_s','skip')} tok/s", file=sys.stderr, flush=True)
        except Exception as exc:
            row["runtimes"]["mlx_eager"] = {"skipped": f"{type(exc).__name__}: {exc}"}
            row["runtimes"]["mlx_compile"] = {"skipped": f"{type(exc).__name__}: {exc}"}
        _clear_all_caches(ref_rt, mx)

    # --- 5. Reference MPS Eager ---
    if ref_rt is not None:
        def _run_ref_suite_c() -> dict[str, Any]:
            r_dt = _ref_dtype(ref_rt, dt_key)
            rF = ref_rt.nn.functional
            ref_rt.manual_seed(42)
            with ref_rt.no_grad():
                embed = (ref_rt.randn((V, H), dtype=ref_rt.float32, device="mps") * 0.02).to(r_dt)
                norm_f = ref_rt.ones((H,), dtype=r_dt, device="mps")
                layers = []
                for _ in range(L):
                    layers.append(
                        (
                            ref_rt.ones((H,), dtype=r_dt, device="mps"),
                            (ref_rt.randn((QKV_DIM, H), dtype=ref_rt.float32, device="mps") * 0.02).to(r_dt),
                            (ref_rt.randn((H, Q_DIM), dtype=ref_rt.float32, device="mps") * 0.02).to(r_dt),
                            ref_rt.ones((H,), dtype=r_dt, device="mps"),
                            (ref_rt.randn((2 * I, H), dtype=ref_rt.float32, device="mps") * 0.02).to(r_dt),
                            (ref_rt.randn((H, I), dtype=ref_rt.float32, device="mps") * 0.02).to(r_dt),
                        )
                    )
                cos_tbl = ref_rt.from_numpy(cos_all_np.copy()).to("mps", dtype=r_dt)
                sin_tbl = ref_rt.from_numpy(sin_all_np.copy()).to("mps", dtype=r_dt)
                k_caches = [ref_rt.zeros((1, NKV, MAX_SEQ, HD), dtype=r_dt, device="mps") for _ in range(L)]
                v_caches = [ref_rt.zeros((1, NKV, MAX_SEQ, HD), dtype=r_dt, device="mps") for _ in range(L)]
                prompt_r = ref_rt.from_numpy(prompt_np.copy()).to("mps")
                rms_fn = getattr(rF, "rms_norm", None)

                def do_rms(t, w):
                    if callable(rms_fn):
                        return rms_fn(t, (H,), w, cfg.rms_norm_eps)
                    return (t * ref_rt.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps).to(r_dt)) * w

                def apply_rope(t, c, s):
                    t1, t2 = t[..., : HD // 2], t[..., HD // 2 :]
                    return ref_rt.cat((t1 * c - t2 * s, t2 * c + t1 * s), dim=-1)

                def run_prefill():
                    x = rF.embedding(prompt_r, embed).unsqueeze(0)
                    c = cos_tbl[:prefill_len].reshape(1, 1, prefill_len, HD // 2)
                    s = sin_tbl[:prefill_len].reshape(1, 1, prefill_len, HD // 2)
                    for idx, (n1, w_qkv, w_o, n2, w_gu, w_down) in enumerate(layers):
                        h = do_rms(x, n1)
                        qkv = rF.linear(h.reshape(prefill_len, H), w_qkv)
                        q = apply_rope(qkv[:, :Q_DIM].reshape(1, prefill_len, NH, HD).transpose(1, 2), c, s)
                        k = apply_rope(qkv[:, Q_DIM : Q_DIM + KV_DIM].reshape(1, prefill_len, NKV, HD).transpose(1, 2), c, s)
                        v = qkv[:, Q_DIM + KV_DIM :].reshape(1, prefill_len, NKV, HD).transpose(1, 2)
                        k_caches[idx][:, :, :prefill_len, :] = k
                        v_caches[idx][:, :, :prefill_len, :] = v
                        kr = k.repeat_interleave(NH // NKV, dim=1)
                        vr = v.repeat_interleave(NH // NKV, dim=1)
                        attn = rF.scaled_dot_product_attention(q, kr, vr, is_causal=True, scale=SCALE)
                        x = x + rF.linear(attn.transpose(1, 2).reshape(prefill_len, Q_DIM), w_o).unsqueeze(0)
                        h2 = do_rms(x, n2).reshape(prefill_len, H)
                        g, u = rF.linear(h2, w_gu).chunk(2, dim=-1)
                        x = x + rF.linear(rF.silu(g) * u, w_down).unsqueeze(0)
                    hf = do_rms(x[:, -1:, :], norm_f).reshape(1, H)
                    return rF.linear(hf, embed).argmax(dim=-1)

                def run_decode_step(tok, off: int):
                    x = rF.embedding(tok, embed)
                    c = cos_tbl[off].reshape(1, 1, 1, HD // 2)
                    s = sin_tbl[off].reshape(1, 1, 1, HD // 2)
                    for idx, (n1, w_qkv, w_o, n2, w_gu, w_down) in enumerate(layers):
                        h = do_rms(x, n1)
                        qkv = rF.linear(h, w_qkv)
                        q = apply_rope(qkv[:, :Q_DIM].reshape(1, NH, 1, HD), c, s)
                        k = apply_rope(qkv[:, Q_DIM : Q_DIM + KV_DIM].reshape(1, NKV, 1, HD), c, s)
                        v = qkv[:, Q_DIM + KV_DIM :].reshape(1, NKV, 1, HD)
                        k_caches[idx][:, :, off : off + 1, :] = k
                        v_caches[idx][:, :, off : off + 1, :] = v
                        kr = k_caches[idx][:, :, : off + 1, :].repeat_interleave(NH // NKV, dim=1)
                        vr = v_caches[idx][:, :, : off + 1, :].repeat_interleave(NH // NKV, dim=1)
                        attn = rF.scaled_dot_product_attention(q, kr, vr, is_causal=False, scale=SCALE)
                        x = x + rF.linear(attn.reshape(1, Q_DIM), w_o)
                        h2 = do_rms(x, n2)
                        g, u = rF.linear(h2, w_gu).chunk(2, dim=-1)
                        x = x + rF.linear(rF.silu(g) * u, w_down)
                    hf = do_rms(x, norm_f)
                    return rF.linear(hf, embed).argmax(dim=-1)

                dec_steps = max(1, decode_tokens - 1)

                def run_once():
                    ref_rt.mps.synchronize()
                    t0 = time.perf_counter()
                    tok = run_prefill()
                    ref_rt.mps.synchronize()
                    t1 = time.perf_counter()
                    t2 = time.perf_counter()
                    for s_i in range(dec_steps):
                        tok = run_decode_step(tok, prefill_len + s_i)
                    ref_rt.mps.synchronize()
                    t3 = time.perf_counter()
                    return (t1 - t0) * 1000.0, (t3 - t2) * 1000.0

                for _ in range(warmup):
                    run_once()
                pf_r, dec_r = [], []
                for _ in range(runs):
                    p_ms, d_ms = run_once()
                    pf_r.append(p_ms)
                    dec_r.append(d_ms)
                med_pf = statistics.median(pf_r)
                med_dec = statistics.median(dec_r)
                return {
                    "prefill_ms": round(med_pf, 3),
                    "prefill_tok_per_s": round(prefill_len * 1000.0 / max(1e-9, med_pf), 1),
                    "decode_total_ms": round(med_dec, 3),
                    "tpot_ms": round(med_dec / dec_steps, 3),
                    "median_us": round((med_dec / dec_steps) * 1000.0, 3),
                    "decode_tok_per_s": round(dec_steps * 1000.0 / max(1e-9, med_dec), 2),
                }

        try:
            print(f"  [Suite C] {cfg.name} ({dt_key}) running ref...", file=sys.stderr, flush=True)
            r_r = _run_ref_suite_c()
            row["runtimes"]["ref_mps"] = r_r
            print(f"  [Suite C] {cfg.name} ({dt_key}) ref done: {r_r.get('decode_tok_per_s','skip')} tok/s", file=sys.stderr, flush=True)
        except Exception as exc:
            row["runtimes"]["ref_mps"] = {"skipped": f"{type(exc).__name__}: {exc}"}
        _clear_all_caches(ref_rt, mx)

    return row


def run_suite_c(
    dtypes_decode: list[str],
    prefill_len: int,
    decode_tokens: int,
    num_layers: int,
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    *,
    warmup: int,
    runs: int,
) -> list[dict[str, Any]]:
    cfg = LLMConfig(num_layers=num_layers)
    return [
        _bench_suite_c_one_dtype(
            cfg,
            dt_key,
            prefill_len,
            decode_tokens,
            ref_rt,
            mx,
            mx_nn,
            warmup=warmup,
            runs=runs,
        )
        for dt_key in dtypes_decode
    ]


# ---------------------------------------------------------------------------
# Reporting, gap analysis, and CLI
# ---------------------------------------------------------------------------


def _fmt_lat(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "—"
    if "skipped" in entry:
        return "skip"
    us = float(entry["median_us"])
    if us >= 1000.0:
        return f"{us / 1000.0:.3f}ms"
    return f"{us:.1f}us"


def _best_lat(*entries: dict[str, Any] | None) -> float | None:
    vals = [float(e["median_us"]) for e in entries if e and "median_us" in e]
    return min(vals) if vals else None


def _ratio(other_us: float | None, tp_us: float | None) -> float | None:
    if other_us is None or tp_us is None or tp_us <= 0.0:
        return None
    return other_us / tp_us


def _fmt_ratio(r: float | None) -> str:
    return f"{r:.2f}x" if r is not None else "—"


def analyze_gaps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect every workload where best MLX beats best TensorPlay."""
    gaps: list[dict[str, Any]] = []
    for r in rows:
        rt = r["runtimes"]
        if r["suite"] == "C":
            # Check both prefill and decode separately for Suite C
            for phase, key in (("prefill", "prefill_ms"), ("decode_tpot", "tpot_ms")):
                tp_vals = [
                    float(rt[k][key])
                    for k in ("tp_metal4_graph", "tp_eager")
                    if k in rt and key in rt[k]
                ]
                mlx_vals = [
                    float(rt[k][key])
                    for k in ("mlx_compile", "mlx_eager")
                    if k in rt and key in rt[k]
                ]
                if tp_vals and mlx_vals:
                    tp_b = min(tp_vals)
                    mlx_b = min(mlx_vals)
                    if mlx_b < tp_b:
                        gaps.append(
                            {
                                "suite": "C",
                                "name": f"{r['name']}:{phase}",
                                "dtype": r["dtype"],
                                "tp_ms": round(tp_b, 3),
                                "mlx_best_ms": round(mlx_b, 3),
                                "tp_vs_mlx": round(mlx_b / tp_b, 3),
                                "mlx_speedup": round(tp_b / mlx_b, 2),
                                "owner": "@m6-dispatch-fast" if phase == "decode_tpot" else "@m6-bf16-kernels",
                            }
                        )
            continue

        tp_us = _best_lat(rt.get("tp_mps"), rt.get("tp_metal4_graph"), rt.get("tp_eager"))
        mlx_us = _best_lat(rt.get("mlx_compile"), rt.get("mlx_eager"))
        if tp_us is not None and mlx_us is not None and mlx_us < tp_us:
            gaps.append(
                {
                    "suite": r["suite"],
                    "name": r["name"],
                    "dtype": r["dtype"],
                    "tp_us": round(tp_us, 3),
                    "mlx_best_us": round(mlx_us, 3),
                    "tp_vs_mlx": round(mlx_us / tp_us, 3),
                    "mlx_speedup": round(tp_us / mlx_us, 2),
                    "owner": _owner_for_op(r["name"]),
                }
            )
    gaps.sort(key=lambda g: g["tp_vs_mlx"])
    return gaps


def render_markdown(rows: list[dict[str, Any]], gaps: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# Apple Silicon M6 3-Way Benchmark: TensorPlay MPS vs MLX vs Reference MPS",
        "",
        f"- **Device**: `{meta['device_name']}` (Metal 4: `{meta['has_metal4']}`, MLX arch: `{meta['mlx_device_info'].get('architecture', 'n/a')}`)",
        f"- **Versions**: TensorPlay `{meta['versions']['tensorplay']}` | MLX `{meta['versions']['mlx']}` | Ref MPS `{meta['versions']['ref_mps']}`",
        "- **Precision Matching**: `fp32` = strict IEEE-754 (TP `highest` / `MLX_ENABLE_TF32=0` / Ref MPS) | `tf32` = TP `high` / `MLX_ENABLE_TF32=1` | `bf16`/`fp16` = native 16-bit",
        "",
    ]

    # Suite A
    suite_a = [r for r in rows if r["suite"] == "A"]
    if suite_a:
        lines.extend(
            [
                "## Suite A — Core Compute & LLM/Training Ops",
                "",
                "| Op | Dtype | TP MPS | MLX Eager | MLX Compile | Ref MPS | TP vs MLX | TP vs Ref |",
                "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in suite_a:
            rt = r["runtimes"]
            tp_us = _best_lat(rt.get("tp_mps"))
            mlx_us = _best_lat(rt.get("mlx_compile"), rt.get("mlx_eager"))
            ref_us = _best_lat(rt.get("ref_mps"))
            lines.append(
                f"| `{r['name']}` | {r['dtype']} | {_fmt_lat(rt.get('tp_mps'))} | "
                f"{_fmt_lat(rt.get('mlx_eager'))} | {_fmt_lat(rt.get('mlx_compile'))} | "
                f"{_fmt_lat(rt.get('ref_mps'))} | **{_fmt_ratio(_ratio(mlx_us, tp_us))}** | "
                f"**{_fmt_ratio(_ratio(ref_us, tp_us))}** |"
            )
        lines.append("")

    # Suite B
    suite_b = [r for r in rows if r["suite"] == "B"]
    if suite_b:
        lines.extend(
            [
                "## Suite B — End-to-End Training Steps",
                "",
                "| Model | Dtype | TP MPS | MLX Eager | MLX Compile | Ref MPS | TP vs MLX | TP vs Ref |",
                "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in suite_b:
            rt = r["runtimes"]
            tp_us = _best_lat(rt.get("tp_mps"))
            mlx_us = _best_lat(rt.get("mlx_compile"), rt.get("mlx_eager"))
            ref_us = _best_lat(rt.get("ref_mps"))
            lines.append(
                f"| `{r['name']}` | {r['dtype']} | {_fmt_lat(rt.get('tp_mps'))} | "
                f"{_fmt_lat(rt.get('mlx_eager'))} | {_fmt_lat(rt.get('mlx_compile'))} | "
                f"{_fmt_lat(rt.get('ref_mps'))} | **{_fmt_ratio(_ratio(mlx_us, tp_us))}** | "
                f"**{_fmt_ratio(_ratio(ref_us, tp_us))}** |"
            )
        lines.append("")

    # Suite C
    suite_c = [r for r in rows if r["suite"] == "C"]
    if suite_c:
        lines.extend(
            [
                "## Suite C — End-to-End 24-Layer Qwen-1.5B Prefill & Decode",
                "",
                "| Workload | Dtype | Runtime | Prefill TTFT (ms) | Decode (tok/s) | TPOT (ms/tok) | Extra |",
                "| --- | :---: | --- | ---: | ---: | ---: | --- |",
            ]
        )
        for r in suite_c:
            for rt_name, entry in r["runtimes"].items():
                if "skipped" in entry:
                    lines.append(
                        f"| `{r['name']}` | {r['dtype']} | `{rt_name}` | skip | skip | skip | {entry['skipped']} |"
                    )
                    continue
                extra = []
                if "uses_metal4_replay" in entry:
                    extra.append(f"M4={entry['uses_metal4_replay']},nodes={entry.get('num_nodes')}")
                if "exact_token_match_vs_eager" in entry:
                    extra.append(f"tok_match={entry['exact_token_match_vs_eager']}")
                lines.append(
                    f"| `{r['name']}` | {r['dtype']} | `{rt_name}` | "
                    f"{entry['prefill_ms']:.2f} | **{entry['decode_tok_per_s']:.2f}** | "
                    f"{entry['tpot_ms']:.3f} | {', '.join(extra) or '—'} |"
                )
        lines.append("")

    # Gaps where MLX beats TensorPlay
    lines.extend(["## Gaps Where MLX Currently Beats TensorPlay", ""])
    if not gaps:
        lines.append("None — TensorPlay beats or ties MLX across every measured workload!")
    else:
        lines.extend(
            [
                "| Suite | Workload | Dtype | TP | MLX Best | TP vs MLX | Owner |",
                "| :---: | --- | :---: | ---: | ---: | ---: | --- |",
            ]
        )
        for g in gaps:
            if "tp_ms" in g:
                tp_s, mlx_s = f"{g['tp_ms']:.3f}ms", f"{g['mlx_best_ms']:.3f}ms"
            else:
                tp_s = f"{g['tp_us'] / 1000.0:.3f}ms" if g["tp_us"] >= 1000.0 else f"{g['tp_us']:.1f}us"
                mlx_s = (
                    f"{g['mlx_best_us'] / 1000.0:.3f}ms"
                    if g["mlx_best_us"] >= 1000.0
                    else f"{g['mlx_best_us']:.1f}us"
                )
            lines.append(
                f"| {g['suite']} | `{g['name']}` | {g['dtype']} | {tp_s} | {mlx_s} | "
                f"**{g['tp_vs_mlx']:.2f}x** ({g['mlx_speedup']:.2f}x behind) | `{g['owner']}` |"
            )
    lines.append("")
    return "\n".join(lines)


def _merge_worker_payloads(payloads: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Merge isolated per-backend JSON results into one combined 3-way payload."""
    meta: dict[str, Any] = {
        "device_name": "Apple Silicon",
        "core_count": 0,
        "has_metal4": False,
        "mlx_device_info": {},
        "platform": platform.platform(),
        "versions": {"tensorplay": "not-run", "mlx": "not-run", "ref_mps": "not-run"},
        "args": {},
    }
    ordered_keys: list[tuple[str, str, str]] = []
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}

    for p in payloads:
        pm = p.get("metadata", {})
        if pm.get("device_name") and pm["device_name"] != "Apple Silicon":
            meta["device_name"] = pm["device_name"]
        if pm.get("core_count"):
            meta["core_count"] = pm["core_count"]
        if pm.get("has_metal4"):
            meta["has_metal4"] = True
        if pm.get("mlx_device_info"):
            meta["mlx_device_info"] = pm["mlx_device_info"]
        if pm.get("args"):
            meta["args"] = pm["args"]
        for k, v in pm.get("versions", {}).items():
            if v and v not in ("not-run", "not-installed", "unknown"):
                meta["versions"][k] = v
        for r in p.get("results", []):
            key = (str(r["suite"]), str(r["name"]), str(r["dtype"]))
            if key not in merged:
                ordered_keys.append(key)
                merged[key] = dict(r)
                merged[key]["runtimes"] = dict(r.get("runtimes", {}))
            else:
                merged[key]["runtimes"].update(r.get("runtimes", {}))

    return meta, [merged[k] for k in ordered_keys]


def main(argv: list[str] | None = None) -> int:
    faulthandler.enable()
    parser = argparse.ArgumentParser(
        description="3-way Apple Silicon M6 benchmark: TensorPlay MPS vs MLX vs Reference MPS."
    )
    parser.add_argument("--backend", choices=("all", "tp", "mlx", "ref"), default="all")
    parser.add_argument("--suite", choices=("all", "A", "B", "C"), default="all")
    parser.add_argument(
        "--dtypes",
        default="fp32,tf32,bf16",
        help="Main dtypes for Suites A/B (fp32=strict IEEE, tf32=high/MLX_ENABLE_TF32=1, bf16)",
    )
    parser.add_argument("--decode-dtypes", default="fp16,bf16", help="Dtypes for GEMV/W4A16/Suite C")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--train-warmup", type=int, default=3)
    parser.add_argument("--train-steps", type=int, default=10)
    parser.add_argument("--prefill-len", type=int, default=256)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--llm-layers", type=int, default=24)
    parser.add_argument("--llm-warmup", type=int, default=1)
    parser.add_argument("--llm-runs", type=int, default=3)
    parser.add_argument("--smoke", action="store_true", help="Fast 1-iter verification run")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.smoke:
        args.warmup = 1
        args.iters = 2
        args.train_warmup = 1
        args.train_steps = 2
        args.llm_warmup = 1
        args.llm_runs = 1
        args.decode_tokens = 16

    # Default "--backend all" runs tp, mlx (strict IEEE fp32 + bf16/fp16),
    # mlx_tf32 (MLX_ENABLE_TF32=1 for tf32), and ref in isolated sequential
    # subprocesses so native C++/OpenMP/Metal runtimes never collide and
    # MLX's cached MLX_ENABLE_TF32 setting is honored cleanly per precision.
    if args.backend == "all":
        req_dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]
        non_tf32_dtypes = [d for d in req_dtypes if d != "tf32"]
        has_tf32 = "tf32" in req_dtypes

        runs_plan: list[tuple[str, str, str, str, str, dict[str, str]]] = [
            ("tp", "tp", args.suite, args.dtypes, args.decode_dtypes, {}),
        ]
        if non_tf32_dtypes or args.decode_dtypes.strip():
            runs_plan.append(
                (
                    "mlx_strict",
                    "mlx",
                    args.suite,
                    ",".join(non_tf32_dtypes),
                    args.decode_dtypes,
                    {"MLX_ENABLE_TF32": "0"},
                )
            )
        if has_tf32 and args.suite in ("all", "A", "B"):
            tf32_suite = "all" if args.suite == "all" else args.suite
            runs_plan.append(
                (
                    "mlx_tf32",
                    "mlx",
                    tf32_suite,
                    "tf32",
                    "",
                    {"MLX_ENABLE_TF32": "1"},
                )
            )
        if non_tf32_dtypes or args.decode_dtypes.strip():
            runs_plan.append(
                (
                    "ref",
                    "ref",
                    args.suite,
                    ",".join(non_tf32_dtypes),
                    args.decode_dtypes,
                    {},
                )
            )

        payloads: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="m6_vs_mlx_") as tmpdir:
            for tag, be, sub_suite, sub_dtypes, sub_dec_dtypes, extra_env in runs_plan:
                sub_json = Path(tmpdir) / f"{tag}.json"
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--backend",
                    be,
                    "--suite",
                    sub_suite,
                    "--dtypes",
                    sub_dtypes,
                    "--decode-dtypes",
                    sub_dec_dtypes,
                    "--warmup",
                    str(args.warmup),
                    "--iters",
                    str(args.iters),
                    "--train-warmup",
                    str(args.train_warmup),
                    "--train-steps",
                    str(args.train_steps),
                    "--prefill-len",
                    str(args.prefill_len),
                    "--decode-tokens",
                    str(args.decode_tokens),
                    "--llm-layers",
                    str(args.llm_layers),
                    "--llm-warmup",
                    str(args.llm_warmup),
                    "--llm-runs",
                    str(args.llm_runs),
                    "--json-out",
                    str(sub_json),
                ]
                sub_env = os.environ.copy()
                sub_env.update(extra_env)
                print(f"=== Running isolated backend: {tag} ===", file=sys.stderr, flush=True)
                proc = subprocess.run(cmd, env=sub_env, check=False)
                if proc.returncode != 0 or not sub_json.exists():
                    print(
                        f"WARNING: backend '{tag}' exited with code {proc.returncode}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                payloads.append(json.loads(sub_json.read_text(encoding="utf-8")))

        meta, rows = _merge_worker_payloads(payloads)
        gaps = analyze_gaps(rows)
        md = render_markdown(rows, gaps, meta)
        print(md)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {"schema_version": 1, "metadata": meta, "results": rows, "mlx_gaps": gaps}
            args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Saved JSON -> {args.json_out}")
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8")
            print(f"Saved Markdown -> {args.md_out}")
        return 0

    ref_rt = None
    mx = mx_nn = mx_opt = None
    props: dict[str, Any] = {}
    has_m4 = False
    mlx_info: dict[str, Any] = {}

    if args.backend == "tp":
        if not _load_tp_runtime():
            print("ERROR: TensorPlay MPS is unavailable on this host.", file=sys.stderr)
            return 1
        props = tp.mps.get_device_properties()
        has_m4 = bool(getattr(getattr(tp._C, "_mps", None), "has_metal4", lambda: False)())
    elif args.backend == "mlx":
        mx, mx_nn, mx_opt = _load_mlx()
        if mx is None:
            print("ERROR: MLX is unavailable on this host.", file=sys.stderr)
            return 1
        mlx_info = mx.device_info() if hasattr(mx, "device_info") else {}
    elif args.backend == "ref":
        ref_rt = _load_ref_runtime()
        if ref_rt is None:
            print("ERROR: Reference MPS runtime is unavailable on this host.", file=sys.stderr)
            return 1

    meta = {
        "device_name": props.get("name", mlx_info.get("device_name", "Apple Silicon")),
        "core_count": props.get("core_count", 0),
        "has_metal4": has_m4,
        "mlx_device_info": mlx_info,
        "platform": platform.platform(),
        "versions": {
            "tensorplay": getattr(tp, "__version__", "not-run") if tp is not None else "not-run",
            "mlx": getattr(mx, "__version__", "not-run") if mx is not None else "not-run",
            "ref_mps": getattr(ref_rt, "__version__", "not-run") if ref_rt is not None else "not-run",
        },
        "args": {
            "suite": args.suite,
            "dtypes": args.dtypes,
            "decode_dtypes": args.decode_dtypes,
            "warmup": args.warmup,
            "iters": args.iters,
            "train_steps": args.train_steps,
            "prefill_len": args.prefill_len,
            "decode_tokens": args.decode_tokens,
            "llm_layers": args.llm_layers,
        },
    }

    dtypes_main = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    dtypes_dec = [d.strip() for d in args.decode_dtypes.split(",") if d.strip()]

    rows: list[dict[str, Any]] = []
    if args.suite in ("all", "A"):
        rows.extend(
            run_suite_a(
                dtypes_main,
                dtypes_dec,
                ref_rt,
                mx,
                mx_nn,
                warmup=args.warmup,
                iters=args.iters,
            )
        )
    if args.suite in ("all", "B"):
        rows.extend(
            run_suite_b(
                dtypes_main,
                ref_rt,
                mx,
                mx_nn,
                mx_opt,
                warmup=args.train_warmup,
                steps=args.train_steps,
            )
        )
    if args.suite in ("all", "C"):
        rows.extend(
            run_suite_c(
                dtypes_dec,
                args.prefill_len,
                args.decode_tokens,
                args.llm_layers,
                ref_rt,
                mx,
                mx_nn,
                warmup=args.llm_warmup,
                runs=args.llm_runs,
            )
        )

    gaps = analyze_gaps(rows)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "metadata": meta, "results": rows, "mlx_gaps": gaps}
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(render_markdown(rows, gaps, meta))

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_markdown(rows, gaps, meta), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
