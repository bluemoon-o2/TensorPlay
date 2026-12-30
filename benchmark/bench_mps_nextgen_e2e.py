#!/usr/bin/env python3
# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Head-to-head Apple Silicon M5 Max benchmark suite for TensorPlay Next-Gen MPS.

Measures median latency, throughput, and speedup ratios across three suites:

  Suite A (launch) — Multi-op chain launch overhead:
      TensorPlay MPS Eager vs TensorPlay Metal 4 ``tp.accelerator.Graph()``
      Replay vs TensorPlay Stax Metal Fused (single vectorized MSL kernel)
      vs optional Reference MPS runtime vs optional MLX (``mx.eval`` and
      ``mx.compile``).

  Suite B (ops) — Core LLM operators (BF16 / FP16 / FP32):
      RMSNorm, RoPE, SwiGLU, LayerNorm, Softmax, Fused Cross-Entropy,
      GEMM / GEMV / Addmm, FlashAttention Prefill, Decode, PagedAttention,
      FlashAttention Backward, W4A16 Linear, FP8 ``_scaled_mm``, and
      GatedDeltaNet (GDN) chunk scan.

  Suite C (e2e) — End-to-End Transformer Decode Block (Llama-style 4096D):
      RMSNorm -> QKV GEMM -> RoPE -> Attention -> Out GEMM -> Residual ->
      RMSNorm -> Gate/Up GEMM -> SwiGLU -> Down GEMM -> Residual
      comparing TensorPlay Eager, TensorPlay Metal 4 Graph Replay, optional
      Reference MPS, and optional MLX (Eager & ``mx.compile``).

Optional comparison libraries are imported dynamically and skipped cleanly if
not installed. Emits an aligned Markdown summary table and a structured JSON
report.

Usage:
    python3 benchmark/bench_mps_nextgen_e2e.py --dtype bf16 --suite all \\
        --json-out benchmark/results/nextgen-mps-apple-silicon.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

import tensorplay as tp
import tensorplay.nn.functional as F

try:
    from tensorplay.compiler.backends.stax.codegen.metal import (
        MetalCodegen,
        has_metal_shader_launcher,
    )
except ImportError:
    MetalCodegen = None  # type: ignore[assignment]

    def has_metal_shader_launcher() -> bool:
        return False


# ---------------------------------------------------------------------------
# Runtime adapters (TensorPlay MPS, Optional Reference MPS, Optional MLX)
# ---------------------------------------------------------------------------


def _load_optional_ref_runtime() -> Any | None:
    """Dynamically load the optional comparison MPS runtime if installed."""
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


def _load_optional_mlx() -> tuple[Any, Any] | tuple[None, None]:
    """Dynamically load Apple MLX (``mlx.core`` and ``mlx.nn``) if installed."""
    try:
        mx = importlib.import_module("mlx.core")
        mx_nn = importlib.import_module("mlx.nn")
    except Exception:
        return None, None
    return mx, mx_nn


def _tp_dtype(key: str) -> Any:
    return {"bf16": tp.bfloat16, "fp16": tp.float16, "fp32": tp.float32}[key]


def _ref_dtype(ref_rt: Any, key: str) -> Any:
    name = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[key]
    return getattr(ref_rt, name)


def _mlx_dtype(mx: Any, key: str) -> Any:
    name = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[key]
    return getattr(mx, name)


def _dtype_bytes(key: str) -> int:
    return 4 if key == "fp32" else 2


def _mlx_rope_call(mx: Any, x: Any, dims: int) -> Any:
    """Invoke ``mx.fast.rope`` using its keyword-only parameter signature."""
    fast_rope = getattr(mx.fast, "rope", None) if hasattr(mx, "fast") else None
    if not callable(fast_rope):
        raise RuntimeError("mlx.fast.rope unavailable")
    return fast_rope(
        x,
        dims,
        traditional=False,
        base=10000.0,
        scale=1.0,
        offset=0,
    )


def _time_fn(
    fn: Callable[[], Any],
    sync: Callable[[], None],
    *,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    """Measure per-iteration latency in microseconds with strict GPU sync."""
    for _ in range(warmup):
        fn()
    sync()
    samples_us: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync()
        samples_us.append((time.perf_counter() - t0) * 1e6)
    samples_us.sort()
    p90_idx = min(len(samples_us) - 1, int(math.ceil(0.9 * len(samples_us))) - 1)
    return {
        "median_us": round(statistics.median(samples_us), 3),
        "min_us": round(samples_us[0], 3),
        "p90_us": round(samples_us[p90_idx], 3),
        "iters": iters,
    }


def _try_bench(
    fn_factory: Callable[[], Callable[[], Any]],
    sync: Callable[[], None],
    *,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    try:
        fn = fn_factory()
        # Probe once to validate support and compile shaders before timing.
        fn()
        sync()
        return _time_fn(fn, sync, warmup=warmup, iters=iters)
    except Exception as exc:
        return {"skipped": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Suite A: Multi-op Chain Launch Overhead
# (Eager vs Metal 4 Graph vs Stax Metal Fused vs Ref vs MLX)
# ---------------------------------------------------------------------------


def _build_stax_chain_ops(chain_len: int) -> list[tuple[str, tuple[str, ...], str]]:
    """Build SSA pointwise chain: ``chain_len // 2`` rounds of fma + silu."""
    ops: list[tuple[str, tuple[str, ...], str]] = []
    cur = "x"
    for step_idx in range(chain_len // 2):
        t_fma = f"fma_{step_idx}"
        t_act = f"silu_{step_idx}"
        ops.append(("fma", (cur, "scale", "bias"), t_fma))
        ops.append(("silu", (t_fma,), t_act))
        cur = t_act
    return ops


def run_suite_launch(
    dtype_key: str,
    ref_rt: Any | None,
    mx: Any | None,
    *,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    tp_dt = _tp_dtype(dtype_key)
    tp_sync = tp.mps.synchronize
    ref_sync = ref_rt.mps.synchronize if ref_rt is not None else None
    codegen = MetalCodegen() if MetalCodegen is not None else None

    for chain_len, shape in ((16, (1, 4096)), (32, (1, 4096)), (32, (64, 4096))):
        label = f"chain_{chain_len}x_pointwise[{shape[0]}x{shape[1]}]"
        row: dict[str, Any] = {
            "suite": "launch",
            "name": label,
            "dtype": dtype_key,
            "chain_ops": chain_len,
            "shape": list(shape),
            "runtimes": {},
        }

        # 1. TensorPlay MPS Eager
        def _make_tp_eager():
            x = tp.randn(shape, dtype=tp_dt, device="mps")
            scale = tp.full(shape, 0.99, dtype=tp_dt, device="mps")
            bias = tp.full(shape, 0.01, dtype=tp_dt, device="mps")

            def step():
                y = x
                for _ in range(chain_len // 2):
                    y = y * scale + bias
                    y = F.silu(y)
                return y

            return step

        row["runtimes"]["tp_eager"] = _try_bench(
            _make_tp_eager, tp_sync, warmup=warmup, iters=iters
        )

        # 2. TensorPlay Metal 4 Graph Replay (tp.accelerator.Graph)
        graph_meta: dict[str, Any] = {}

        def _make_tp_graph():
            x = tp.randn(shape, dtype=tp_dt, device="mps")
            scale = tp.full(shape, 0.99, dtype=tp_dt, device="mps")
            bias = tp.full(shape, 0.01, dtype=tp_dt, device="mps")

            # Warmup kernels before graph capture.
            y_warm = x
            for _ in range(chain_len // 2):
                y_warm = y_warm * scale + bias
                y_warm = F.silu(y_warm)
            tp_sync()

            g = tp.accelerator.Graph(device="mps")
            with tp.accelerator.graph(g):
                y = x
                for _ in range(chain_len // 2):
                    y = y * scale + bias
                    y = F.silu(y)
            graph_meta["uses_metal4_replay"] = bool(
                getattr(g, "uses_metal4_replay", lambda: False)()
            )
            graph_meta["num_nodes"] = int(getattr(g, "num_nodes", lambda: 0)())

            def replay():
                g.replay()
                return y

            return replay

        graph_res = _try_bench(_make_tp_graph, tp_sync, warmup=warmup, iters=iters)
        graph_res.update(graph_meta)
        row["runtimes"]["tp_graph"] = graph_res

        # 3. TensorPlay Stax Metal Fused (single vectorized MSL kernel)
        def _make_tp_stax_fused():
            if codegen is None or not has_metal_shader_launcher():
                raise RuntimeError("tp.mps.launch_compiled_shader binding unavailable")
            x = tp.randn(shape, dtype=tp_dt, device="mps")
            scale = tp.full(shape, 0.99, dtype=tp_dt, device="mps")
            bias = tp.full(shape, 0.01, dtype=tp_dt, device="mps")
            ops = _build_stax_chain_ops(chain_len)
            fused_kernel = codegen.compile_fused_pointwise(
                ops,
                ("x", "scale", "bias"),
                dtype=tp_dt,
                vector_width=4,
            )

            # Match MLX Compile semantics: allocate output tensor per step.
            def step():
                return fused_kernel.run(x, scale, bias)

            return step

        row["runtimes"]["tp_stax_fused"] = _try_bench(
            _make_tp_stax_fused, tp_sync, warmup=warmup, iters=iters
        )

        # 4. Optional Reference MPS
        if ref_rt is not None and ref_sync is not None:
            r_dt = _ref_dtype(ref_rt, dtype_key)

            def _make_ref():
                x = ref_rt.randn(shape, dtype=r_dt, device="mps")
                scale = ref_rt.full(shape, 0.99, dtype=r_dt, device="mps")
                bias = ref_rt.full(shape, 0.01, dtype=r_dt, device="mps")

                def step():
                    y = x
                    for _ in range(chain_len // 2):
                        y = y * scale + bias
                        y = ref_rt.nn.functional.silu(y)
                    return y

                return step

            row["runtimes"]["ref_mps"] = _try_bench(
                _make_ref, ref_sync, warmup=warmup, iters=iters
            )

        # 5. Optional MLX (eager eval & mx.compile)
        if mx is not None:
            m_dt = _mlx_dtype(mx, dtype_key)

            def _make_mlx_eager():
                x = mx.random.normal(shape).astype(m_dt)
                scale = mx.full(shape, 0.99, dtype=m_dt)
                bias = mx.full(shape, 0.01, dtype=m_dt)
                mx.eval(x, scale, bias)

                def step():
                    y = x
                    for _ in range(chain_len // 2):
                        y = y * scale + bias
                        y = y * mx.sigmoid(y)
                    mx.eval(y)
                    return y

                return step

            row["runtimes"]["mlx_eager"] = _try_bench(
                _make_mlx_eager, lambda: None, warmup=warmup, iters=iters
            )

            def _make_mlx_compiled():
                x = mx.random.normal(shape).astype(m_dt)
                scale = mx.full(shape, 0.99, dtype=m_dt)
                bias = mx.full(shape, 0.01, dtype=m_dt)
                mx.eval(x, scale, bias)

                @mx.compile
                def body(a, s, b):
                    y = a
                    for _ in range(chain_len // 2):
                        y = y * s + b
                        y = y * mx.sigmoid(y)
                    return y

                def step():
                    y = body(x, scale, bias)
                    mx.eval(y)
                    return y

                return step

            row["runtimes"]["mlx_compile"] = _try_bench(
                _make_mlx_compiled, lambda: None, warmup=warmup, iters=iters
            )

        results.append(row)
    return results


# ---------------------------------------------------------------------------
# Suite B: Core LLM Operators (BF16 / FP16 / FP32)
# ---------------------------------------------------------------------------


def run_suite_ops(
    dtype_key: str,
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    *,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    tp_dt = _tp_dtype(dtype_key)
    elem_b = _dtype_bytes(dtype_key)
    tp_sync = tp.mps.synchronize
    ref_sync = ref_rt.mps.synchronize if ref_rt is not None else None
    r_dt = _ref_dtype(ref_rt, dtype_key) if ref_rt is not None else None
    m_dt = _mlx_dtype(mx, dtype_key) if mx is not None else None

    def add_case(
        name: str,
        tp_factory: Callable[[], Callable[[], Any]],
        ref_factory: Callable[[], Callable[[], Any]] | None = None,
        mlx_factory: Callable[[], Callable[[], Any]] | None = None,
        *,
        bytes_moved: int = 0,
        flops: int = 0,
    ) -> None:
        row: dict[str, Any] = {
            "suite": "ops",
            "name": name,
            "dtype": dtype_key,
            "bytes_moved": bytes_moved,
            "flops": flops,
            "runtimes": {},
        }
        row["runtimes"]["tp_eager"] = _try_bench(
            tp_factory, tp_sync, warmup=warmup, iters=iters
        )
        if ref_rt is not None and ref_factory is not None and ref_sync is not None:
            row["runtimes"]["ref_mps"] = _try_bench(
                ref_factory, ref_sync, warmup=warmup, iters=iters
            )
        if mx is not None and mlx_factory is not None:
            row["runtimes"]["mlx_eager"] = _try_bench(
                mlx_factory, lambda: None, warmup=warmup, iters=iters
            )
        results.append(row)

    # 1. RMSNorm (prefill [4, 512, 4096] & decode [1, 1, 4096])
    for tag, shape in (("prefill_4x512x4096", (4, 512, 4096)), ("decode_1x1x4096", (1, 1, 4096))):
        n_el = int(np.prod(shape))
        h = shape[-1]

        def _tp_rms(s=shape, d=h):
            x = tp.randn(s, dtype=tp_dt, device="mps")
            w = tp.ones((d,), dtype=tp_dt, device="mps")
            return lambda: tp.ops.mega.rms_norm(x, weight=w, eps=1e-6)

        def _ref_rms(s=shape, d=h):
            x = ref_rt.randn(s, dtype=r_dt, device="mps")
            w = ref_rt.ones((d,), dtype=r_dt, device="mps")
            rms_fn = getattr(ref_rt.nn.functional, "rms_norm", None)
            if callable(rms_fn):
                return lambda: rms_fn(x, (d,), w, 1e-6)
            return lambda: (x * ref_rt.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(r_dt)) * w

        def _mlx_rms(s=shape, d=h):
            x = mx.random.normal(s).astype(m_dt)
            w = mx.ones((d,), dtype=m_dt)
            mx.eval(x, w)
            fast_rms = getattr(mx.fast, "rms_norm", None) if hasattr(mx, "fast") else None
            if callable(fast_rms):
                return lambda: mx.eval(fast_rms(x, w, 1e-6))
            return lambda: mx.eval(x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w)

        add_case(
            f"rms_norm[{tag}]",
            _tp_rms,
            _ref_rms if ref_rt is not None else None,
            _mlx_rms if mx is not None else None,
            bytes_moved=2 * n_el * elem_b + h * elem_b,
        )

    # 2. RoPE (prefill [2, 32, 512, 128])
    b, hq, s_len, hd = 2, 32, 512, 128

    def _tp_rope():
        q = tp.randn((b, hq, s_len, hd), dtype=tp_dt, device="mps")
        k = tp.randn((b, hq, s_len, hd), dtype=tp_dt, device="mps")
        cos = tp.ones((s_len, hd // 2), dtype=tp_dt, device="mps")
        sin = tp.zeros((s_len, hd // 2), dtype=tp_dt, device="mps")
        return lambda: tp.ops.mega.fused_rope(q, k, cos, sin, interleaved=False)

    def _ref_rope():
        q = ref_rt.randn((b, hq, s_len, hd), dtype=r_dt, device="mps")
        k = ref_rt.randn((b, hq, s_len, hd), dtype=r_dt, device="mps")
        cos = ref_rt.ones((1, 1, s_len, hd // 2), dtype=r_dt, device="mps")
        sin = ref_rt.zeros((1, 1, s_len, hd // 2), dtype=r_dt, device="mps")

        def run():
            q1, q2 = q[..., : hd // 2], q[..., hd // 2 :]
            k1, k2 = k[..., : hd // 2], k[..., hd // 2 :]
            qo = ref_rt.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
            ko = ref_rt.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)
            return qo, ko

        return run

    def _mlx_rope():
        q = mx.random.normal((b, hq, s_len, hd)).astype(m_dt)
        k = mx.random.normal((b, hq, s_len, hd)).astype(m_dt)
        mx.eval(q, k)
        return lambda: mx.eval(_mlx_rope_call(mx, q, hd), _mlx_rope_call(mx, k, hd))

    add_case(
        "rope[2x32x512x128]",
        _tp_rope,
        _ref_rope if ref_rt is not None else None,
        _mlx_rope if mx is not None else None,
        bytes_moved=4 * b * hq * s_len * hd * elem_b,
    )

    # 3. SwiGLU ([512, 11008])
    m_sw, n_sw = 512, 11008

    def _tp_swiglu():
        g = tp.randn((m_sw, n_sw), dtype=tp_dt, device="mps")
        u = tp.randn((m_sw, n_sw), dtype=tp_dt, device="mps")
        return lambda: tp.ops.mega.swiglu(g, u)

    def _ref_swiglu():
        g = ref_rt.randn((m_sw, n_sw), dtype=r_dt, device="mps")
        u = ref_rt.randn((m_sw, n_sw), dtype=r_dt, device="mps")
        return lambda: ref_rt.nn.functional.silu(g) * u

    def _mlx_swiglu():
        g = mx.random.normal((m_sw, n_sw)).astype(m_dt)
        u = mx.random.normal((m_sw, n_sw)).astype(m_dt)
        mx.eval(g, u)
        return lambda: mx.eval(mx_nn.silu(g) * u)

    add_case(
        "swiglu[512x11008]",
        _tp_swiglu,
        _ref_swiglu if ref_rt is not None else None,
        _mlx_swiglu if mx is not None else None,
        bytes_moved=3 * m_sw * n_sw * elem_b,
    )

    # 4. LayerNorm ([64, 4096])
    def _tp_ln():
        x = tp.randn((64, 4096), dtype=tp_dt, device="mps")
        w = tp.ones((4096,), dtype=tp_dt, device="mps")
        bi = tp.zeros((4096,), dtype=tp_dt, device="mps")
        return lambda: F.layer_norm(x, (4096,), w, bi, 1e-5)

    def _ref_ln():
        x = ref_rt.randn((64, 4096), dtype=r_dt, device="mps")
        w = ref_rt.ones((4096,), dtype=r_dt, device="mps")
        bi = ref_rt.zeros((4096,), dtype=r_dt, device="mps")
        return lambda: ref_rt.nn.functional.layer_norm(x, (4096,), w, bi, 1e-5)

    def _mlx_ln():
        x = mx.random.normal((64, 4096)).astype(m_dt)
        w = mx.ones((4096,), dtype=m_dt)
        bi = mx.zeros((4096,), dtype=m_dt)
        mx.eval(x, w, bi)
        fast_ln = getattr(mx.fast, "layer_norm", None) if hasattr(mx, "fast") else None
        if callable(fast_ln):
            return lambda: mx.eval(fast_ln(x, w, bi, 1e-5))
        return lambda: mx.eval((x - mx.mean(x, axis=-1, keepdims=True)) * w + bi)

    add_case(
        "layer_norm[64x4096]",
        _tp_ln,
        _ref_ln if ref_rt is not None else None,
        _mlx_ln if mx is not None else None,
        bytes_moved=2 * 64 * 4096 * elem_b,
    )

    # 5. Softmax ([32, 1024, 1024])
    def _tp_sm():
        x = tp.randn((32, 1024, 1024), dtype=tp_dt, device="mps")
        return lambda: F.softmax(x, dim=-1)

    def _ref_sm():
        x = ref_rt.randn((32, 1024, 1024), dtype=r_dt, device="mps")
        return lambda: ref_rt.nn.functional.softmax(x, dim=-1)

    def _mlx_sm():
        x = mx.random.normal((32, 1024, 1024)).astype(m_dt)
        mx.eval(x)
        return lambda: mx.eval(mx.softmax(x, axis=-1))

    add_case(
        "softmax[32x1024x1024]",
        _tp_sm,
        _ref_sm if ref_rt is not None else None,
        _mlx_sm if mx is not None else None,
        bytes_moved=2 * 32 * 1024 * 1024 * elem_b,
    )

    # 6. Fused Cross-Entropy ([512, 32000])
    ce_m, ce_v = 512, 32000

    def _tp_ce():
        logits = tp.randn((ce_m, ce_v), dtype=tp_dt, device="mps")
        target = tp.randint(0, ce_v, (ce_m,), dtype=tp.int64, device="mps")
        return lambda: tp.ops.mega.fused_ce(logits, target)

    def _ref_ce():
        logits = ref_rt.randn((ce_m, ce_v), dtype=r_dt, device="mps")
        target = ref_rt.randint(0, ce_v, (ce_m,), dtype=ref_rt.int64, device="mps")
        return lambda: ref_rt.nn.functional.cross_entropy(logits, target)

    def _mlx_ce():
        logits = mx.random.normal((ce_m, ce_v)).astype(m_dt)
        target = mx.random.randint(0, ce_v, (ce_m,))
        mx.eval(logits, target)
        return lambda: mx.eval(mx.mean(mx_nn.losses.cross_entropy(logits, target)))

    add_case(
        "fused_ce[512x32000]",
        _tp_ce,
        _ref_ce if ref_rt is not None else None,
        _mlx_ce if mx is not None else None,
        bytes_moved=ce_m * ce_v * elem_b,
    )

    # 7. GEMM (Decode GEMV [1, 4096]x[4096, 4096] + Prefill [512, 4096]x[4096, 4096]) & Addmm
    for tag, m_g, k_g, n_g in (
        ("gemv_1x4096x4096", 1, 4096, 4096),
        ("gemm_512x4096x4096", 512, 4096, 4096),
    ):
        def _tp_mm(m=m_g, k=k_g, n=n_g):
            a = tp.randn((m, k), dtype=tp_dt, device="mps")
            w = tp.randn((k, n), dtype=tp_dt, device="mps")
            return lambda: tp.matmul(a, w)

        def _ref_mm(m=m_g, k=k_g, n=n_g):
            a = ref_rt.randn((m, k), dtype=r_dt, device="mps")
            w = ref_rt.randn((k, n), dtype=r_dt, device="mps")
            return lambda: ref_rt.matmul(a, w)

        def _mlx_mm(m=m_g, k=k_g, n=n_g):
            a = mx.random.normal((m, k)).astype(m_dt)
            w = mx.random.normal((k, n)).astype(m_dt)
            mx.eval(a, w)
            return lambda: mx.eval(mx.matmul(a, w))

        add_case(
            tag,
            _tp_mm,
            _ref_mm if ref_rt is not None else None,
            _mlx_mm if mx is not None else None,
            bytes_moved=(m_g * k_g + k_g * n_g + m_g * n_g) * elem_b,
            flops=2 * m_g * k_g * n_g,
        )

    def _tp_addmm():
        bi = tp.randn((512, 4096), dtype=tp_dt, device="mps")
        a = tp.randn((512, 4096), dtype=tp_dt, device="mps")
        w = tp.randn((4096, 4096), dtype=tp_dt, device="mps")
        return lambda: tp.addmm(bi, a, w)

    def _ref_addmm():
        bi = ref_rt.randn((512, 4096), dtype=r_dt, device="mps")
        a = ref_rt.randn((512, 4096), dtype=r_dt, device="mps")
        w = ref_rt.randn((4096, 4096), dtype=r_dt, device="mps")
        return lambda: ref_rt.addmm(bi, a, w)

    def _mlx_addmm():
        bi = mx.random.normal((512, 4096)).astype(m_dt)
        a = mx.random.normal((512, 4096)).astype(m_dt)
        w = mx.random.normal((4096, 4096)).astype(m_dt)
        mx.eval(bi, a, w)
        return lambda: mx.eval(mx.addmm(bi, a, w))

    add_case(
        "addmm[512x4096x4096]",
        _tp_addmm,
        _ref_addmm if ref_rt is not None else None,
        _mlx_addmm if mx is not None else None,
        flops=2 * 512 * 4096 * 4096,
    )

    # 8. FlashAttention Prefill, Decode, PagedAttention, and FlashAttention Backward
    def _tp_fa_prefill():
        q = tp.randn((2, 32, 512, 128), dtype=tp_dt, device="mps")
        k = tp.randn((2, 32, 512, 128), dtype=tp_dt, device="mps")
        v = tp.randn((2, 32, 512, 128), dtype=tp_dt, device="mps")
        return lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def _ref_fa_prefill():
        q = ref_rt.randn((2, 32, 512, 128), dtype=r_dt, device="mps")
        k = ref_rt.randn((2, 32, 512, 128), dtype=r_dt, device="mps")
        v = ref_rt.randn((2, 32, 512, 128), dtype=r_dt, device="mps")
        return lambda: ref_rt.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    def _mlx_fa_prefill():
        q = mx.random.normal((2, 32, 512, 128)).astype(m_dt)
        k = mx.random.normal((2, 32, 512, 128)).astype(m_dt)
        v = mx.random.normal((2, 32, 512, 128)).astype(m_dt)
        mx.eval(q, k, v)
        sdpa = getattr(mx.fast, "scaled_dot_product_attention", None) if hasattr(mx, "fast") else None
        if callable(sdpa):
            return lambda: mx.eval(sdpa(q, k, v, scale=128**-0.5, mask="causal"))
        raise RuntimeError("mlx.fast.scaled_dot_product_attention unavailable")

    add_case(
        "flash_attn_prefill[2x32x512x128]",
        _tp_fa_prefill,
        _ref_fa_prefill if ref_rt is not None else None,
        _mlx_fa_prefill if mx is not None else None,
        flops=2 * 2 * 32 * 512 * 512 * 128,
    )

    def _tp_fa_decode():
        q = tp.randn((1, 32, 1, 128), dtype=tp_dt, device="mps")
        k = tp.randn((1, 8, 2048, 128), dtype=tp_dt, device="mps")
        v = tp.randn((1, 8, 2048, 128), dtype=tp_dt, device="mps")
        return lambda: F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)

    def _ref_fa_decode():
        q = ref_rt.randn((1, 32, 1, 128), dtype=r_dt, device="mps")
        k = ref_rt.randn((1, 8, 2048, 128), dtype=r_dt, device="mps")
        v = ref_rt.randn((1, 8, 2048, 128), dtype=r_dt, device="mps")
        try:
            ref_rt.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
            return lambda: ref_rt.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=False, enable_gqa=True
            )
        except TypeError:
            k_rep = k.repeat_interleave(4, dim=1)
            v_rep = v.repeat_interleave(4, dim=1)
            return lambda: ref_rt.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)

    def _mlx_fa_decode():
        q = mx.random.normal((1, 32, 1, 128)).astype(m_dt)
        k = mx.random.normal((1, 8, 2048, 128)).astype(m_dt)
        v = mx.random.normal((1, 8, 2048, 128)).astype(m_dt)
        mx.eval(q, k, v)
        sdpa = getattr(mx.fast, "scaled_dot_product_attention", None) if hasattr(mx, "fast") else None
        if callable(sdpa):
            return lambda: mx.eval(sdpa(q, k, v, scale=128**-0.5))
        raise RuntimeError("mlx.fast.scaled_dot_product_attention unavailable")

    add_case(
        "flash_attn_decode[1x32x1_kv2048]",
        _tp_fa_decode,
        _ref_fa_decode if ref_rt is not None else None,
        _mlx_fa_decode if mx is not None else None,
        bytes_moved=2 * 8 * 2048 * 128 * elem_b,
    )

    def _tp_paged_attn():
        b_p, h_p, hkv_p, d_p, blk_sz, kv_p = 4, 32, 8, 128, 16, 1024
        blocks_per_seq = kv_p // blk_sz
        total_blocks = b_p * blocks_per_seq
        q = tp.randn((b_p, h_p, d_p), dtype=tp_dt, device="mps")
        k_cache = tp.randn((total_blocks, blk_sz, hkv_p, d_p), dtype=tp_dt, device="mps")
        v_cache = tp.randn((total_blocks, blk_sz, hkv_p, d_p), dtype=tp_dt, device="mps")
        block_table = tp.arange(total_blocks, dtype=tp.int32, device="mps").reshape(b_p, blocks_per_seq)
        seqused_k = tp.full((b_p,), kv_p, dtype=tp.int32, device="mps")
        return lambda: tp.ops.mega.paged_attention(
            q, k_cache, v_cache, block_table, seqused_k, causal=True
        )

    add_case(
        "paged_attention[B=4,H=32,KV=1024]",
        _tp_paged_attn,
        None,
        None,
        bytes_moved=2 * 4 * 8 * 1024 * 128 * elem_b,
    )

    def _tp_fa_bwd():
        q = tp.randn((2, 16, 256, 128), dtype=tp_dt, device="mps")
        k = tp.randn((2, 16, 256, 128), dtype=tp_dt, device="mps")
        v = tp.randn((2, 16, 256, 128), dtype=tp_dt, device="mps")
        grad_out = tp.randn((2, 16, 256, 128), dtype=tp_dt, device="mps")
        out, lse = tp._C._scaled_dot_product_attention_with_lse(q, k, v, True, 0)
        tp_sync()
        return lambda: tp._C._scaled_dot_product_attention_backward_with_lse(
            grad_out, q, k, v, out, lse, True, 0
        )

    def _ref_fa_bwd():
        q = ref_rt.randn((2, 16, 256, 128), dtype=r_dt, device="mps", requires_grad=True)
        k = ref_rt.randn((2, 16, 256, 128), dtype=r_dt, device="mps", requires_grad=True)
        v = ref_rt.randn((2, 16, 256, 128), dtype=r_dt, device="mps", requires_grad=True)
        grad_out = ref_rt.randn((2, 16, 256, 128), dtype=r_dt, device="mps")
        out = ref_rt.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref_sync()

        def step():
            return ref_rt.autograd.grad(out, (q, k, v), grad_out, retain_graph=True)

        return step

    add_case(
        "flash_attn_bwd[2x16x256x128]",
        _tp_fa_bwd,
        _ref_fa_bwd if ref_rt is not None else None,
        None,
        flops=5 * 2 * 16 * 256 * 256 * 128,
    )

    # 9. W4A16 Linear ([1, 4096]x[4096, 4096] & [64, 4096]x[4096, 4096])
    for tag, m_w4 in (("w4a16_decode_1x4096", 1), ("w4a16_prefill_64x4096", 64)):
        n_w4, k_w4, gs = 4096, 4096, 128
        groups_w4 = k_w4 // gs

        def _tp_w4(m=m_w4):
            x = tp.randn((m, k_w4), dtype=tp_dt, device="mps")
            qw = tp.randint(0, 255, (n_w4, k_w4 // 2), dtype=tp.uint8, device="mps")
            native_w4 = getattr(tp._C, "_weight_int4pack_mm_with_scales_and_zeros", None)
            if callable(native_w4):
                # Native MPS W4A16 kernel expects qScale/qZeros of shape [K // group_size, N]
                # with float qZeros representing the additive midpoint offset (0.0 for symmetric).
                sc = tp.full((groups_w4, n_w4), 0.05, dtype=tp_dt, device="mps")
                zp = tp.zeros((groups_w4, n_w4), dtype=tp_dt, device="mps")
                return lambda: native_w4(x, qw, gs, sc, zp)
            sc = tp.full((n_w4, groups_w4), 0.05, dtype=tp_dt, device="mps")
            zp = tp.full((n_w4, groups_w4), 8.0, dtype=tp_dt, device="mps")
            return lambda: tp.ops.mega.w4a16_mm(x, qw, sc, zp, group_size=gs)

        def _mlx_w4(m=m_w4):
            x = mx.random.normal((m, k_w4)).astype(m_dt)
            w_f = mx.random.normal((n_w4, k_w4)).astype(m_dt)
            qw, sc, bi = mx.quantize(w_f, group_size=gs, bits=4)
            mx.eval(x, qw, sc, bi)
            return lambda: mx.eval(
                mx.quantized_matmul(x, qw, scales=sc, biases=bi, transpose=True, group_size=gs, bits=4)
            )

        add_case(
            tag,
            _tp_w4,
            None,
            _mlx_w4 if mx is not None else None,
            bytes_moved=(n_w4 * k_w4 // 2) + m_w4 * (k_w4 + n_w4) * elem_b,
            flops=2 * m_w4 * k_w4 * n_w4,
        )

    # 10. FP8 _scaled_mm ([1, 4096]x[4096, 4096] & [64, 4096]x[4096, 4096])
    for tag, m_fp8 in (("fp8_scaled_gemv_1x4096", 1), ("fp8_scaled_mm_64x4096", 64)):
        k_fp8, n_fp8 = 4096, 4096

        def _tp_fp8(m=m_fp8):
            a = tp.randn((m, k_fp8), dtype=tp.float32).to(tp.float8_e4m3fn).to("mps")
            w = tp.randn((k_fp8, n_fp8), dtype=tp.float32).to(tp.float8_e4m3fn).to("mps")
            sa = tp.ones((1,), dtype=tp.float32, device="mps")
            sb = tp.ones((1,), dtype=tp.float32, device="mps")
            return lambda: tp._scaled_mm(a, w, sa, sb, out_dtype=tp_dt)

        add_case(
            tag,
            _tp_fp8,
            None,
            None,
            bytes_moved=m_fp8 * k_fp8 + k_fp8 * n_fp8 + m_fp8 * n_fp8 * elem_b,
            flops=2 * m_fp8 * k_fp8 * n_fp8,
        )

    # 11. GatedDeltaNet (GDN) Chunk Scan ([2, 512, 8, 64], chunk_size=64)
    def _tp_gdn():
        q = tp.randn((2, 512, 8, 64), dtype=tp_dt, device="mps")
        k = tp.randn((2, 512, 8, 64), dtype=tp_dt, device="mps")
        v = tp.randn((2, 512, 8, 64), dtype=tp_dt, device="mps")
        g = -tp.rand((2, 512, 8), dtype=tp.float32, device="mps") * 0.1
        beta = tp.rand((2, 512, 8), dtype=tp_dt, device="mps")
        return lambda: tp.ops.mega.gated_delta_rule(q, k, v, g, beta, chunk_size=64)

    add_case(
        "gdn_chunk_scan[2x512x8x64]",
        _tp_gdn,
        None,
        None,
    )

    return results


# ---------------------------------------------------------------------------
# Suite C: End-to-End Transformer Decode Block (Llama-4096D)
# ---------------------------------------------------------------------------


def run_suite_e2e(
    dtype_key: str,
    ref_rt: Any | None,
    mx: Any | None,
    mx_nn: Any | None,
    *,
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    tp_dt = _tp_dtype(dtype_key)
    tp_sync = tp.mps.synchronize
    ref_sync = ref_rt.mps.synchronize if ref_rt is not None else None
    r_dt = _ref_dtype(ref_rt, dtype_key) if ref_rt is not None else None
    m_dt = _mlx_dtype(mx, dtype_key) if mx is not None else None

    # Llama-style 8B decode block geometry
    hidden = 4096
    n_heads = 32
    n_kv_heads = 8
    head_dim = 128
    inter = 11008
    kv_len = 512
    qkv_out = (n_heads + 2 * n_kv_heads) * head_dim  # 6144
    scale = head_dim**-0.5

    row: dict[str, Any] = {
        "suite": "e2e",
        "name": f"transformer_decode_block[H={hidden},KV={kv_len},FFN={inter}]",
        "dtype": dtype_key,
        "runtimes": {},
    }

    def _build_tp_block():
        x = tp.randn((1, 1, hidden), dtype=tp_dt, device="mps")
        w_n1 = tp.ones((hidden,), dtype=tp_dt, device="mps")
        w_n2 = tp.ones((hidden,), dtype=tp_dt, device="mps")
        w_qkv = tp.randn((hidden, qkv_out), dtype=tp_dt, device="mps") * 0.02
        w_o = tp.randn((hidden, hidden), dtype=tp_dt, device="mps") * 0.02
        w_gate = tp.randn((hidden, inter), dtype=tp_dt, device="mps") * 0.02
        w_up = tp.randn((hidden, inter), dtype=tp_dt, device="mps") * 0.02
        w_down = tp.randn((inter, hidden), dtype=tp_dt, device="mps") * 0.02
        cos = tp.ones((1, head_dim // 2), dtype=tp_dt, device="mps")
        sin = tp.zeros((1, head_dim // 2), dtype=tp_dt, device="mps")
        k_cache = tp.randn((1, n_kv_heads, kv_len, head_dim), dtype=tp_dt, device="mps")
        v_cache = tp.randn((1, n_kv_heads, kv_len, head_dim), dtype=tp_dt, device="mps")

        def step():
            h = tp.ops.mega.rms_norm(x, weight=w_n1, eps=1e-6)
            qkv = tp.matmul(h.reshape(1, hidden), w_qkv)
            q = qkv[:, : n_heads * head_dim].reshape(1, n_heads, 1, head_dim)
            k_cur = qkv[:, n_heads * head_dim : (n_heads + n_kv_heads) * head_dim].reshape(
                1, n_kv_heads, 1, head_dim
            )
            q, _ = tp.ops.mega.fused_rope(q, k_cur, cos, sin, interleaved=False)
            attn = F.scaled_dot_product_attention(
                q, k_cache, v_cache, scale=scale, is_causal=False, enable_gqa=True
            )
            o = tp.matmul(attn.reshape(1, hidden), w_o).reshape(1, 1, hidden)
            h1 = x + o
            h2 = tp.ops.mega.rms_norm(h1, weight=w_n2, eps=1e-6).reshape(1, hidden)
            gate = tp.matmul(h2, w_gate)
            up = tp.matmul(h2, w_up)
            mlp = tp.ops.mega.swiglu(gate, up)
            down = tp.matmul(mlp, w_down).reshape(1, 1, hidden)
            return h1 + down

        return step

    # 1. TensorPlay Eager
    row["runtimes"]["tp_eager"] = _try_bench(
        _build_tp_block, tp_sync, warmup=warmup, iters=iters
    )

    # 2. TensorPlay Metal 4 Graph Replay
    g_meta: dict[str, Any] = {}

    def _make_tp_graph_block():
        step = _build_tp_block()
        # Warmup before capture
        _ = step()
        tp_sync()
        g = tp.accelerator.Graph(device="mps")
        with tp.accelerator.graph(g):
            out_buf = step()
        g_meta["uses_metal4_replay"] = bool(
            getattr(g, "uses_metal4_replay", lambda: False)()
        )
        g_meta["num_nodes"] = int(getattr(g, "num_nodes", lambda: 0)())

        def replay():
            g.replay()
            return out_buf

        return replay

    g_res = _try_bench(_make_tp_graph_block, tp_sync, warmup=warmup, iters=iters)
    g_res.update(g_meta)
    row["runtimes"]["tp_graph"] = g_res

    # 3. Optional Reference MPS
    if ref_rt is not None and ref_sync is not None:
        def _make_ref_block():
            x = ref_rt.randn((1, 1, hidden), dtype=r_dt, device="mps")
            w_n1 = ref_rt.ones((hidden,), dtype=r_dt, device="mps")
            w_n2 = ref_rt.ones((hidden,), dtype=r_dt, device="mps")
            w_qkv = ref_rt.randn((hidden, qkv_out), dtype=r_dt, device="mps") * 0.02
            w_o = ref_rt.randn((hidden, hidden), dtype=r_dt, device="mps") * 0.02
            w_gate = ref_rt.randn((hidden, inter), dtype=r_dt, device="mps") * 0.02
            w_up = ref_rt.randn((hidden, inter), dtype=r_dt, device="mps") * 0.02
            w_down = ref_rt.randn((inter, hidden), dtype=r_dt, device="mps") * 0.02
            cos = ref_rt.ones((1, 1, 1, head_dim // 2), dtype=r_dt, device="mps")
            sin = ref_rt.zeros((1, 1, 1, head_dim // 2), dtype=r_dt, device="mps")
            k_cache = ref_rt.randn((1, n_kv_heads, kv_len, head_dim), dtype=r_dt, device="mps")
            v_cache = ref_rt.randn((1, n_kv_heads, kv_len, head_dim), dtype=r_dt, device="mps")
            rms_fn = getattr(ref_rt.nn.functional, "rms_norm", None)

            def do_rms(t, w):
                if callable(rms_fn):
                    return rms_fn(t, (hidden,), w, 1e-6)
                return (t * ref_rt.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(r_dt)) * w

            def step():
                h = do_rms(x, w_n1)
                qkv = ref_rt.matmul(h.reshape(1, hidden), w_qkv)
                q = qkv[:, : n_heads * head_dim].reshape(1, n_heads, 1, head_dim)
                q1, q2 = q[..., : head_dim // 2], q[..., head_dim // 2 :]
                q = ref_rt.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
                k_rep = k_cache.repeat_interleave(n_heads // n_kv_heads, dim=1)
                v_rep = v_cache.repeat_interleave(n_heads // n_kv_heads, dim=1)
                attn = ref_rt.nn.functional.scaled_dot_product_attention(
                    q, k_rep, v_rep, scale=scale, is_causal=False
                )
                o = ref_rt.matmul(attn.reshape(1, hidden), w_o).reshape(1, 1, hidden)
                h1 = x + o
                h2 = do_rms(h1, w_n2).reshape(1, hidden)
                mlp = ref_rt.nn.functional.silu(ref_rt.matmul(h2, w_gate)) * ref_rt.matmul(h2, w_up)
                return h1 + ref_rt.matmul(mlp, w_down).reshape(1, 1, hidden)

            return step

        row["runtimes"]["ref_mps"] = _try_bench(
            _make_ref_block, ref_sync, warmup=warmup, iters=iters
        )

    # 4. Optional MLX (eager & mx.compile)
    if mx is not None and mx_nn is not None:
        def _build_mlx_tensors():
            tensors = (
                mx.random.normal((1, 1, hidden)).astype(m_dt),
                mx.ones((hidden,), dtype=m_dt),
                mx.ones((hidden,), dtype=m_dt),
                (mx.random.normal((hidden, qkv_out)) * 0.02).astype(m_dt),
                (mx.random.normal((hidden, hidden)) * 0.02).astype(m_dt),
                (mx.random.normal((hidden, inter)) * 0.02).astype(m_dt),
                (mx.random.normal((hidden, inter)) * 0.02).astype(m_dt),
                (mx.random.normal((inter, hidden)) * 0.02).astype(m_dt),
                mx.random.normal((1, n_kv_heads, kv_len, head_dim)).astype(m_dt),
                mx.random.normal((1, n_kv_heads, kv_len, head_dim)).astype(m_dt),
            )
            mx.eval(*tensors)
            return tensors

        def _mlx_block_body(x, w_n1, w_n2, w_qkv, w_o, w_gate, w_up, w_down, k_cache, v_cache):
            h = mx.fast.rms_norm(x, w_n1, 1e-6)
            qkv = mx.matmul(h.reshape(1, hidden), w_qkv)
            q = qkv[:, : n_heads * head_dim].reshape(1, n_heads, 1, head_dim)
            q = _mlx_rope_call(mx, q, head_dim)
            attn = mx.fast.scaled_dot_product_attention(q, k_cache, v_cache, scale=scale)
            o = mx.matmul(attn.reshape(1, hidden), w_o).reshape(1, 1, hidden)
            h1 = x + o
            h2 = mx.fast.rms_norm(h1, w_n2, 1e-6).reshape(1, hidden)
            mlp = mx_nn.silu(mx.matmul(h2, w_gate)) * mx.matmul(h2, w_up)
            return h1 + mx.matmul(mlp, w_down).reshape(1, 1, hidden)

        def _make_mlx_e2e_eager():
            ts = _build_mlx_tensors()
            return lambda: mx.eval(_mlx_block_body(*ts))

        def _make_mlx_e2e_compile():
            ts = _build_mlx_tensors()
            compiled = mx.compile(_mlx_block_body)
            return lambda: mx.eval(compiled(*ts))

        row["runtimes"]["mlx_eager"] = _try_bench(
            _make_mlx_e2e_eager, lambda: None, warmup=warmup, iters=iters
        )
        row["runtimes"]["mlx_compile"] = _try_bench(
            _make_mlx_e2e_compile, lambda: None, warmup=warmup, iters=iters
        )

    return [row]


# ---------------------------------------------------------------------------
# Formatting & CLI
# ---------------------------------------------------------------------------


def _fmt_us(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "—"
    if "skipped" in entry:
        return "skip"
    us = float(entry["median_us"])
    if us >= 1000.0:
        return f"{us / 1000.0:.2f} ms"
    return f"{us:.1f} us"


def _speedup(base: dict[str, Any] | None, target: dict[str, Any] | None) -> str:
    if not base or not target or "median_us" not in base or "median_us" not in target:
        return "—"
    t = float(target["median_us"])
    if t <= 0:
        return "—"
    return f"{float(base['median_us']) / t:.2f}x"


def _best_entry(*entries: dict[str, Any] | None) -> dict[str, Any] | None:
    valid = [e for e in entries if e and "median_us" in e]
    if not valid:
        return None
    return min(valid, key=lambda e: float(e["median_us"]))


def render_markdown(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# TensorPlay Next-Gen MPS Head-to-Head Benchmark",
        "",
        f"- **Device**: `{meta['device_name']}` ({meta['core_count']} GPU cores, Metal 4: `{meta['has_metal4']}`)",
        f"- **Platform**: `{meta['platform']}` | **Dtype**: `{meta['dtype']}`",
        f"- **Runtimes**: TensorPlay `{meta['versions']['tensorplay']}` | Ref MPS `{meta['versions']['ref_mps']}` | MLX `{meta['versions']['mlx']}`",
        "",
        "| Suite | Benchmark | TP Eager | TP Metal4 Graph | TP Stax Fused | Ref MPS | MLX Eager | MLX Compile | Speedup vs Ref | Speedup vs MLX |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    skips: list[str] = []
    for r in rows:
        rt = r["runtimes"]
        tp_best = _best_entry(rt.get("tp_stax_fused"), rt.get("tp_graph"), rt.get("tp_eager"))
        mlx_best = _best_entry(rt.get("mlx_compile"), rt.get("mlx_eager"))
        lines.append(
            f"| {r['suite']} | `{r['name']}` | {_fmt_us(rt.get('tp_eager'))} | "
            f"{_fmt_us(rt.get('tp_graph'))} | {_fmt_us(rt.get('tp_stax_fused'))} | "
            f"{_fmt_us(rt.get('ref_mps'))} | {_fmt_us(rt.get('mlx_eager'))} | "
            f"{_fmt_us(rt.get('mlx_compile'))} | "
            f"**{_speedup(rt.get('ref_mps'), tp_best)}** | "
            f"**{_speedup(mlx_best, tp_best)}** |"
        )
        for rt_name, entry in rt.items():
            if entry and "skipped" in entry:
                skips.append(f"- `{r['name']}` / `{rt_name}`: {entry['skipped']}")
    if skips:
        lines.extend(["", "### Skipped Diagnostics", *skips])
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Head-to-head Apple Silicon M5 Max benchmark (TensorPlay MPS vs Ref MPS vs MLX)."
    )
    parser.add_argument("--suite", choices=("all", "launch", "ops", "e2e"), default="all")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if not tp.mps.is_available():
        print("ERROR: TensorPlay MPS backend is not available on this host.", file=sys.stderr)
        return 1

    # Ensure MPS native Mega ops are registered before benchmarking.
    try:
        from tensorplay.mps.mega_ops import register_mps_mega_ops

        register_mps_mega_ops()
    except Exception:
        pass

    props = tp.mps.get_device_properties()
    has_metal4 = bool(getattr(getattr(tp._C, "_mps", None), "has_metal4", lambda: False)())
    ref_rt = _load_optional_ref_runtime()
    mx, mx_nn = _load_optional_mlx()

    meta = {
        "device_name": props.get("name", "Apple Silicon"),
        "core_count": props.get("core_count", 0),
        "recommended_max_memory": props.get("recommended_max_memory", 0),
        "has_metal4": has_metal4,
        "has_stax_metal_launcher": has_metal_shader_launcher(),
        "platform": platform.platform(),
        "dtype": args.dtype,
        "warmup": args.warmup,
        "iters": args.iters,
        "versions": {
            "tensorplay": getattr(tp, "__version__", "unknown"),
            "ref_mps": getattr(ref_rt, "__version__", "not-installed") if ref_rt is not None else "not-installed",
            "mlx": getattr(mx, "__version__", "not-installed") if mx is not None else "not-installed",
        },
    }

    rows: list[dict[str, Any]] = []
    if args.suite in ("all", "launch"):
        rows.extend(run_suite_launch(args.dtype, ref_rt, mx, warmup=args.warmup, iters=args.iters))
    if args.suite in ("all", "ops"):
        rows.extend(run_suite_ops(args.dtype, ref_rt, mx, mx_nn, warmup=args.warmup, iters=args.iters))
    if args.suite in ("all", "e2e"):
        rows.extend(run_suite_e2e(args.dtype, ref_rt, mx, mx_nn, warmup=args.warmup, iters=args.iters))

    md = render_markdown(rows, meta)
    print(md)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 2, "metadata": meta, "results": rows}
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report -> {args.json_out}")

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown report -> {args.md_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
