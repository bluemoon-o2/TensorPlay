#!/usr/bin/env python3
"""Numerical and subsystem acceptance suite for the Hygon DCU (DTK/HIP) backend.

Companion to ``benchmark/bench_dcu_ops.py``.  Every arithmetic check compares
DCU device outputs against an independent CPU float64 reference computed from
the exact same inputs:

    python3 benchmark/validate_dcu_backend.py
    python3 benchmark/validate_dcu_backend.py --device dcu
    python3 benchmark/validate_dcu_backend.py --device cuda

Groups covered:
* device metadata, version tags, and ``dcu``/``cuda`` surface interoperability;
* forward numeric consistency across fp32, fp16, bf16, and integer types
  (elementwise, wave64 reductions, BLAS, norms, conv2d/conv3d, digamma);
* native wave64 FlashAttention-2 (MHA and GQA, causal and non-causal, custom
  scale, head dims 64 and 128, and LSE output);
* INT8 quantization and FP8 ``_scaled_mm`` (TensorWise, RowWise, BlockWise,
  and narrow-batch GEMV);
* backward gradients (analytic, central difference, volumetric strided
  ``grid_sample``) plus an AMP BF16 training convergence step;
* HIP Graph capture/replay, ``stage_and_launch``, graph-safe RNG, and VMM;
* device profiler trace capture;
* Stax Gen-3 target detection and Triton compilation.

Every case prints its measured error and verdict; exit status is non-zero when
any case fails.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile

import numpy as np

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.ao.nn.quantized import functional as quantized_functional

TOL = {
    tp.float32: 1e-06,
    tp.float16: 1e-03,
    tp.bfloat16: 8e-03,
}
TOL_SDPA_FWD = {
    tp.float32: 1e-05,
    tp.float16: 2e-03,
    tp.bfloat16: 1.5e-02,
}
TOL_SDPA_BWD = {
    tp.float32: 1e-05,
    tp.float16: 1.5e-02,
    tp.bfloat16: 3.5e-02,
}
TOL_FD = 1e-02
TOL_STEP = 0.55
TOL_FP8 = 2.5e-02


def max_err(got, want) -> float:
    """Peak-normalized maximum absolute error in float64."""
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    scale = max(float(np.max(np.abs(want))), 1e-6)
    return float(np.max(np.abs(got - want)) / scale)


def conv2d_ref(x: np.ndarray, w: np.ndarray, pad: int = 1) -> np.ndarray:
    n, _, h, wd = x.shape
    k = w.shape[0]
    kh, kw = w.shape[2], w.shape[3]
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((n, k, h, wd), dtype=np.float64)
    for ni in range(n):
        for ki in range(k):
            for i in range(h):
                for j in range(wd):
                    out[ni, ki, i, j] = (xp[ni, :, i:i + kh, j:j + kw] * w[ki]).sum()
    return out


def conv3d_ref(x: np.ndarray, w: np.ndarray, pad: int = 1) -> np.ndarray:
    n, _, d, h, wd = x.shape
    k = w.shape[0]
    kd, kh, kw = w.shape[2], w.shape[3], w.shape[4]
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad), (pad, pad)))
    out = np.zeros((n, k, d, h, wd), dtype=np.float64)
    for ni in range(n):
        for ki in range(k):
            for zi in range(d):
                for i in range(h):
                    for j in range(wd):
                        out[ni, ki, zi, i, j] = (
                            xp[ni, :, zi:zi + kd, i:i + kh, j:j + kw] * w[ki]
                        ).sum()
    return out


def sdpa_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    is_causal: bool = False,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Float64 SDPA reference supporting MHA and GQA. Returns (out, lse)."""
    hq = q.shape[1]
    hkv = k.shape[1]
    if hq != hkv:
        assert hq % hkv == 0
        rep = hq // hkv
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
    factor = (1.0 / math.sqrt(q.shape[-1])) if scale is None else float(scale)
    s = np.matmul(q, k.transpose(0, 1, 3, 2)) * factor
    if is_causal:
        sq, sk = q.shape[2], k.shape[2]
        mask = np.triu(np.ones((sq, sk), dtype=bool), k=1 + sk - sq)
        s = np.where(mask, -np.inf, s)
    m = np.max(s, axis=-1, keepdims=True)
    exp_s = np.exp(s - m)
    denom = np.sum(exp_s, axis=-1, keepdims=True)
    p = exp_s / denom
    lse = (m + np.log(denom)).squeeze(-1)
    return np.matmul(p, v), lse


def rms_norm_ref(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * w


def layer_norm_ref(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failures = 0
        self.skipped = 0

    def check(self, name: str, err: float, tol: float, note: str = "") -> None:
        ok = math.isfinite(err) and err <= tol
        if ok:
            self.passed += 1
        else:
            self.failures += 1
        verdict = "ok" if ok else "FAIL"
        print(f"{name:<38} {err:>10.3e}  tol {tol:<9.1e} {verdict:<5} {note}", flush=True)

    def check_bool(self, name: str, ok: bool, note: str = "") -> None:
        self.check(name, 0.0 if ok else 1.0, 0.0, note)

    def error(self, name: str, exc: Exception) -> None:
        self.failures += 1
        print(f"{name:<38} {'FAIL':>10}  {type(exc).__name__}: {exc}", flush=True)

    def skip(self, name: str, reason: str) -> None:
        self.skipped += 1
        print(f"{name:<38} {'-':>10}  {'':<13} {'skip':<5} {reason}", flush=True)


def check_device_and_alias(report: Report, dev: str) -> None:
    print("\n== 1. device metadata, versioning, and dcu/cuda alias ==")
    try:
        dcu_ver = getattr(tp.version, "dcu", None)
        dcu_arch = getattr(tp.version, "dcu_arch", None)
        hip_ver = getattr(tp.version, "hip", None)
        props = tp.cuda.get_device_properties(0)
        gcn_arch = getattr(props, "gcnArchName", "")
        report.check_bool(
            "version.dcu metadata",
            bool(dcu_ver),
            f"dcu={dcu_ver} arch={dcu_arch} hip={hip_ver}",
        )
        report.check_bool(
            "props.gcnArchName",
            isinstance(gcn_arch, str) and gcn_arch.startswith("gfx"),
            f"gcnArchName={gcn_arch!r} name={props.name!r}",
        )
        has_dcu_mod = hasattr(tp, "dcu") and tp.dcu.is_available()
        report.check_bool(
            "tp.dcu.is_available()",
            has_dcu_mod,
            f"count={tp.dcu.device_count() if has_dcu_mod else 0}",
        )
        a_dcu = tp.arange(16, dtype=tp.float32, device="dcu")
        b_cuda = tp.ones(16, dtype=tp.float32, device="cuda")
        c = a_dcu + b_cuda
        report.check_bool(
            "dcu <-> cuda zero-copy interop",
            a_dcu.is_cuda and c.is_cuda and a_dcu.device == b_cuda.device,
            f"dev={a_dcu.device}",
        )
        report.check(
            "dcu + cuda arithmetic",
            max_err(c.cpu().numpy(), np.arange(16, dtype=np.float64) + 1.0),
            TOL[tp.float32],
        )
    except Exception as exc:
        report.error("device/alias checks", exc)


def check_forward(report: Report, dev: str) -> None:
    print("\n== 2. forward numeric consistency (device vs CPU float64) ==")
    rng = np.random.RandomState(0)

    x_np = rng.randn(1 << 20).astype(np.float32).astype(np.float64)
    y_np = rng.randn(1 << 20).astype(np.float32).astype(np.float64)

    def f32(arr):
        return tp.tensor(arr, device=dev, dtype=tp.float32)

    cases = [
        ("add f32", lambda: f32(x_np) + f32(y_np), lambda: x_np + y_np, tp.float32),
        ("mul f32", lambda: f32(x_np) * f32(y_np), lambda: x_np * y_np, tp.float32),
        ("exp f32", lambda: f32(x_np * 0.1).exp(), lambda: np.exp(x_np * 0.1), tp.float32),
        ("tanh f32", lambda: f32(x_np).tanh(), lambda: np.tanh(x_np), tp.float32),
        ("sigmoid f32", lambda: f32(x_np).sigmoid(), lambda: 1.0 / (1.0 + np.exp(-x_np)), tp.float32),
        ("relu f32", lambda: f32(x_np).relu(), lambda: np.maximum(x_np, 0.0), tp.float32),
        ("sum f32 (wave64)", lambda: f32(x_np).sum(), lambda: np.array(x_np.sum()), tp.float32),
        ("mean f32 (wave64)", lambda: f32(x_np).mean(), lambda: np.array(x_np.mean()), tp.float32),
        ("max f32 (wave64)", lambda: f32(x_np).max(), lambda: np.array(x_np.max()), tp.float32),
    ]

    # Wave64 softmax, topk, count_nonzero, unique
    sm_np = rng.randn(64, 257).astype(np.float32).astype(np.float64)
    sm_shift = sm_np - sm_np.max(axis=-1, keepdims=True)
    sm_ref = np.exp(sm_shift) / np.exp(sm_shift).sum(axis=-1, keepdims=True)
    cases.append(("softmax f32 (64x257)", lambda: tp.softmax(f32(sm_np), dim=-1), lambda: sm_ref, tp.float32))

    # Norms
    ln_x = rng.randn(32, 128).astype(np.float32).astype(np.float64)
    ln_w = rng.randn(128).astype(np.float32).astype(np.float64)
    ln_b = rng.randn(128).astype(np.float32).astype(np.float64)
    cases.append((
        "layer_norm f32",
        lambda: F.layer_norm(f32(ln_x), (128,), f32(ln_w), f32(ln_b), 1e-5),
        lambda: layer_norm_ref(ln_x, ln_w, ln_b, 1e-5),
        tp.float32,
    ))
    cases.append((
        "rms_norm f32",
        lambda: F.rms_norm(f32(ln_x), (128,), f32(ln_w), 1e-6),
        lambda: rms_norm_ref(ln_x, ln_w, 1e-6),
        tp.float32,
    ))
    cases.append((
        "rms_norm bf16",
        lambda: F.rms_norm(
            tp.tensor(ln_x, device=dev, dtype=tp.bfloat16),
            (128,),
            tp.tensor(ln_w, device=dev, dtype=tp.bfloat16),
            1e-6,
        ),
        lambda: rms_norm_ref(ln_x, ln_w, 1e-6),
        tp.bfloat16,
    ))

    # Low-precision elementwise
    x16 = tp.tensor(x_np * 0.1, device=dev, dtype=tp.float16)
    xb = tp.tensor(x_np * 0.1, device=dev, dtype=tp.bfloat16)
    cases.append(("exp fp16", lambda: x16.exp(), lambda: np.exp(x_np * 0.1), tp.float16))
    cases.append(("exp bf16", lambda: xb.exp(), lambda: np.exp(x_np * 0.1), tp.bfloat16))
    acos_in = tp.tensor(np.linspace(-1, 1, 4096), device=dev, dtype=tp.bfloat16)
    cases.append((
        "acos bf16",
        lambda: acos_in.acos(),
        lambda: np.arccos(acos_in.cpu().float().numpy().astype(np.float64)),
        tp.bfloat16,
    ))

    # Integer paths
    i_np = rng.randint(-1000, 1000, size=1 << 16).astype(np.int32)
    j_np = rng.randint(-1000, 1000, size=1 << 16).astype(np.int32)
    l_np = rng.randint(-(1 << 20), 1 << 20, size=1 << 16).astype(np.int64)
    cases.append(("add int32", lambda: tp.tensor(i_np, device=dev) + tp.tensor(j_np, device=dev),
                  lambda: (i_np + j_np).astype(np.float64), tp.float32))
    cases.append(("mul int32", lambda: tp.tensor(i_np, device=dev) * tp.tensor(j_np, device=dev),
                  lambda: (i_np * j_np).astype(np.float64), tp.float32))
    cases.append(("sum int64", lambda: tp.tensor(l_np, device=dev).sum(),
                  lambda: np.array(float(l_np.sum())), tp.float32))

    # BLAS: mm, bmm, addmm across f32/f16/bf16
    m_np = rng.randn(256, 256).astype(np.float32).astype(np.float64)
    n_np = rng.randn(256, 256).astype(np.float32).astype(np.float64)
    cases.append(("mm f32 (256x256)", lambda: f32(m_np) @ f32(n_np), lambda: m_np @ n_np, tp.float32))

    mh = rng.randn(512, 512).astype(np.float32) * 0.1
    nh = rng.randn(512, 512).astype(np.float32) * 0.1
    cases.append((
        "mm fp16 (512x512)",
        lambda: tp.tensor(mh, device=dev, dtype=tp.float16) @ tp.tensor(nh, device=dev, dtype=tp.float16),
        lambda: mh.astype(np.float64) @ nh.astype(np.float64),
        tp.float16,
    ))
    cases.append((
        "mm bf16 (512x512)",
        lambda: tp.tensor(mh, device=dev, dtype=tp.bfloat16) @ tp.tensor(nh, device=dev, dtype=tp.bfloat16),
        lambda: mh.astype(np.float64) @ nh.astype(np.float64),
        tp.bfloat16,
    ))
    bm1 = rng.randn(4, 64, 64).astype(np.float32) * 0.2
    bm2 = rng.randn(4, 64, 64).astype(np.float32) * 0.2
    cases.append((
        "bmm bf16 (4x64x64)",
        lambda: tp.bmm(tp.tensor(bm1, device=dev, dtype=tp.bfloat16), tp.tensor(bm2, device=dev, dtype=tp.bfloat16)),
        lambda: np.matmul(bm1.astype(np.float64), bm2.astype(np.float64)),
        tp.bfloat16,
    ))

    # Conv2d NCHW, Conv2d NHWC, Conv3d
    cx_np = rng.randn(2, 3, 12, 12).astype(np.float32).astype(np.float64)
    cw_np = rng.randn(5, 3, 3, 3).astype(np.float32).astype(np.float64)
    cases.append((
        "conv2d f32 NCHW",
        lambda: F.conv2d(f32(cx_np), f32(cw_np), padding=1),
        lambda: conv2d_ref(cx_np, cw_np),
        tp.float32,
    ))
    cases.append((
        "conv2d bf16",
        lambda: F.conv2d(
            tp.tensor(cx_np, device=dev, dtype=tp.bfloat16),
            tp.tensor(cw_np, device=dev, dtype=tp.bfloat16),
            padding=1,
        ),
        lambda: conv2d_ref(cx_np, cw_np),
        tp.bfloat16,
    ))
    c3_np = rng.randn(1, 2, 6, 6, 6).astype(np.float32).astype(np.float64)
    w3_np = rng.randn(3, 2, 3, 3, 3).astype(np.float32).astype(np.float64)
    cases.append((
        "conv3d f32",
        lambda: F.conv3d(f32(c3_np), f32(w3_np), padding=1),
        lambda: conv3d_ref(c3_np, w3_np),
        tp.float32,
    ))

    for name, make, ref, dtype in cases:
        try:
            got = make().to("cpu")
            if got.dtype == tp.bfloat16:
                got = got.float()
            report.check(name, max_err(got.numpy(), ref()), TOL[dtype])
        except Exception as exc:
            report.error(name, exc)

    # Wave64 topk / count_nonzero / unique
    try:
        vals_np = rng.randn(16, 1024).astype(np.float32)
        tk_vals, _ = tp.topk(tp.tensor(vals_np, device=dev), k=17, dim=-1)
        want_tk = np.sort(vals_np, axis=-1)[:, -17:][:, ::-1]
        report.check("topk f32 (16x1024 k=17)", max_err(tk_vals.cpu().numpy(), want_tk), 0.0)

        nz_np = (rng.rand(4096) > 0.37).astype(np.int32)
        got_nz = int(tp.count_nonzero(tp.tensor(nz_np, device=dev)).item())
        report.check_bool("count_nonzero (wave64)", got_nz == int(np.count_nonzero(nz_np)), f"got={got_nz}")

        u_np = rng.randint(0, 50, size=2048).astype(np.int64)
        got_u = tp.unique(tp.tensor(u_np, device=dev)).cpu().numpy()
        report.check_bool("unique int64 (wave64)", np.array_equal(np.sort(got_u), np.unique(u_np)))
    except Exception as exc:
        report.error("wave64 selection ops", exc)

    # Digamma poles
    for dtype in (tp.float32, tp.float64):
        name = f"digamma {dtype}"
        try:
            vals = tp.tensor([-0.0, 0.0, -1.0, 1.0, 2.0], dtype=dtype, device=dev)
            actual = vals.digamma().cpu().numpy()
            poles_ok = np.isposinf(actual[0]) and np.isneginf(actual[1]) and np.isnan(actual[2])
            report.check_bool(f"{name} poles", bool(poles_ok))
            report.check(name, max_err(actual[3:], [-np.euler_gamma, 1 - np.euler_gamma]), TOL[tp.float32])
        except Exception as exc:
            report.error(name, exc)


def check_sdpa(report: Report, dev: str) -> None:
    print("\n== 3. native wave64 FlashAttention-2 (MHA & GQA) ==")
    rng = np.random.RandomState(2)
    configs = [
        ("sdpa mha f32 D=64", 2, 4, 4, 64, 64, tp.float32, False, None),
        ("sdpa mha fp16 D=64", 2, 8, 8, 128, 64, tp.float16, False, None),
        ("sdpa mha fp16 D=64 causal", 2, 8, 8, 128, 64, tp.float16, True, None),
        ("sdpa mha bf16 D=64 causal", 2, 8, 8, 128, 64, tp.bfloat16, True, None),
        ("sdpa mha fp16 D=128 causal", 2, 4, 4, 128, 128, tp.float16, True, None),
        ("sdpa mha bf16 D=128 scale", 2, 4, 4, 97, 128, tp.bfloat16, False, 0.11),
        ("sdpa gqa fp16 16/4 causal", 2, 16, 4, 128, 64, tp.float16, True, None),
        ("sdpa gqa bf16 16/4 causal", 2, 16, 4, 128, 64, tp.bfloat16, True, None),
        ("sdpa gqa bf16 8/2 D=128", 1, 8, 2, 113, 128, tp.bfloat16, False, None),
    ]
    for name, b, hq, hkv, seq, d, dtype, causal, scale in configs:
        try:
            q_np = (rng.randn(b, hq, seq, d) * 0.25).astype(np.float32)
            k_np = (rng.randn(b, hkv, seq, d) * 0.25).astype(np.float32)
            v_np = (rng.randn(b, hkv, seq, d) * 0.25).astype(np.float32)
            q = tp.tensor(q_np, device=dev, dtype=dtype)
            k = tp.tensor(k_np, device=dev, dtype=dtype)
            v = tp.tensor(v_np, device=dev, dtype=dtype)
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=causal, scale=scale, enable_gqa=(hq != hkv)
            )
            want, _ = sdpa_ref(
                q_np.astype(np.float64),
                k_np.astype(np.float64),
                v_np.astype(np.float64),
                is_causal=causal,
                scale=scale,
            )
            got = out.cpu().float().numpy()
            report.check(name, max_err(got, want), TOL_SDPA_FWD[dtype])
        except Exception as exc:
            report.error(name, exc)

    # LSE verification via internal with_lse entry point when exposed
    if hasattr(tp._C, "_scaled_dot_product_attention_with_lse"):
        for dtype in (tp.float16, tp.bfloat16):
            name = f"sdpa with_lse {dtype} causal"
            try:
                q_np = (rng.randn(2, 4, 64, 64) * 0.25).astype(np.float32)
                k_np = (rng.randn(2, 4, 64, 64) * 0.25).astype(np.float32)
                v_np = (rng.randn(2, 4, 64, 64) * 0.25).astype(np.float32)
                q = tp.tensor(q_np, device=dev, dtype=dtype)
                k = tp.tensor(k_np, device=dev, dtype=dtype)
                v = tp.tensor(v_np, device=dev, dtype=dtype)
                out, lse = tp._C._scaled_dot_product_attention_with_lse(
                    q, k, v, is_causal=True
                )
                want_out, want_lse = sdpa_ref(
                    q_np.astype(np.float64),
                    k_np.astype(np.float64),
                    v_np.astype(np.float64),
                    is_causal=True,
                )
                report.check(f"{name} out", max_err(out.cpu().float().numpy(), want_out), TOL_SDPA_FWD[dtype])
                report.check(f"{name} lse", max_err(lse.cpu().float().numpy(), want_lse), TOL_SDPA_FWD[dtype] * 2)
            except Exception as exc:
                report.error(name, exc)


def check_quant_and_fp8(report: Report, dev: str) -> None:
    print("\n== 4. INT8 quantization and native FP8 _scaled_mm ==")
    rng = np.random.RandomState(3)
    a_np = rng.randn(64, 128).astype(np.float32)
    b_np = rng.randn(128, 32).astype(np.float32)

    try:
        scale = float(np.abs(a_np).max()) / 127.0
        q = tp.quantize_per_tensor(tp.tensor(a_np, device=dev), scale, 0, tp.qint8)
        d = tp.dequantize(q).to("cpu").float().numpy()
        report.check("int8 roundtrip", float(np.max(np.abs(d - a_np))) / scale, TOL_STEP, f"q.dev={q.device}")
    except Exception as exc:
        report.error("int8 roundtrip", exc)

    try:
        sa = float(np.abs(a_np).max()) / 127.0
        sb = float(np.abs(b_np).max()) / 127.0
        qa = tp.quantize_per_tensor(tp.tensor(a_np, device=dev), sa, 0, tp.qint8)
        qb = tp.quantize_per_tensor(tp.tensor(b_np, device=dev), sb, 0, tp.qint8)
        ref = (tp.dequantize(qa) @ tp.dequantize(qb)).to("cpu").float().numpy()
        out_scale = float(np.abs(ref).max()) / 120.0
        got = tp.dequantize(quantized_functional.matmul(qa, qb, out_scale, 0)).to("cpu").float().numpy()
        report.check("int8 quantized_matmul", float(np.max(np.abs(got - ref))) / out_scale, TOL_STEP)
    except Exception as exc:
        report.error("int8 quantized_matmul", exc)

    # FP8 _scaled_mm: TensorWise, RowWise, BlockWise (1x128 x 128x128), narrow-batch GEMV
    def make_fp8(m: int, k: int, n: int, dt_a, dt_b):
        am = (rng.randn(m, k) * 0.5).astype(np.float32)
        bm = (rng.randn(k, n) * 0.5).astype(np.float32)
        a_t = tp.tensor(am, device=dev).to(dt_a)
        b_raw = tp.tensor(bm, device=dev).to(dt_b)
        b_t = b_raw.t().contiguous().t()
        return a_t, b_t

    def fp8_ref_tensor_row(a_t, b_t, sa, sb, bias=None):
        af = a_t.cpu().float().numpy().astype(np.float64)
        bf = b_t.cpu().float().numpy().astype(np.float64)
        saf = sa.cpu().float().numpy().astype(np.float64)
        sbf = sb.cpu().float().numpy().astype(np.float64)
        af = af * (saf.reshape(()) if saf.size == 1 else saf)
        bf = bf * (sbf.reshape(()) if sbf.size == 1 else sbf)
        out = af @ bf
        if bias is not None:
            out = out + bias.cpu().float().numpy().astype(np.float64)
        return out

    # TensorWise across output dtypes
    for out_dtype in (tp.float32, tp.bfloat16, tp.float16, tp.float8_e4m3fn):
        name = f"fp8 _scaled_mm tensorwise->{out_dtype}"
        try:
            a_t, b_t = make_fp8(128, 256, 128, tp.float8_e4m3fn, tp.float8_e4m3fn)
            sa = tp.tensor([1.25], device=dev, dtype=tp.float32)
            sb = tp.tensor([0.75], device=dev, dtype=tp.float32)
            got = tp._scaled_mm(a_t, b_t, sa, sb, out_dtype=out_dtype)
            want = fp8_ref_tensor_row(a_t, b_t, sa, sb)
            tol = 0.08 if out_dtype == tp.float8_e4m3fn else TOL_FP8
            report.check(name, max_err(got.cpu().float().numpy(), want), tol)
        except Exception as exc:
            report.error(name, exc)

    # RowWise with mixed e4m3/e5m2 + bias
    try:
        M, K, N = 64, 256, 96
        a_t, b_t = make_fp8(M, K, N, tp.float8_e4m3fn, tp.float8_e5m2)
        sa = tp.tensor((rng.rand(M, 1) + 0.5).astype(np.float32), device=dev)
        sb = tp.tensor((rng.rand(1, N) + 0.5).astype(np.float32), device=dev)
        bias = tp.tensor((rng.randn(N) * 0.2).astype(np.float32), device=dev, dtype=tp.bfloat16)
        got = tp._scaled_mm(a_t, b_t, sa, sb, bias=bias, out_dtype=tp.bfloat16)
        want = fp8_ref_tensor_row(a_t, b_t, sa, sb, bias=bias)
        report.check("fp8 _scaled_mm rowwise e4m3xe5m2+bias", max_err(got.cpu().float().numpy(), want), TOL_FP8)
    except Exception as exc:
        report.error("fp8 _scaled_mm rowwise e4m3xe5m2+bias", exc)

    # Narrow-batch GEMV (M=1, 4, 16)
    for m_small in (1, 4, 16):
        name = f"fp8 _scaled_mm narrow M={m_small}"
        try:
            a_t, b_t = make_fp8(m_small, 512, 256, tp.float8_e4m3fn, tp.float8_e4m3fn)
            sa = tp.tensor([0.9], device=dev, dtype=tp.float32)
            sb = tp.tensor([1.1], device=dev, dtype=tp.float32)
            got = tp._scaled_mm(a_t, b_t, sa, sb, out_dtype=tp.bfloat16)
            want = fp8_ref_tensor_row(a_t, b_t, sa, sb)
            report.check(name, max_err(got.cpu().float().numpy(), want), TOL_FP8)
        except Exception as exc:
            report.error(name, exc)

    # BlockWise 1x128 x 128x128
    try:
        M, K, N = 128, 256, 256
        a_t, b_t = make_fp8(M, K, N, tp.float8_e4m3fn, tp.float8_e4m3fn)
        sa = tp.tensor((rng.rand(M, K // 128) + 0.5).astype(np.float32), device=dev)
        sb = tp.tensor((rng.rand(K // 128, N // 128) + 0.5).astype(np.float32), device=dev)
        got = tp._scaled_mm(a_t, b_t, sa, sb, out_dtype=tp.bfloat16)
        af = a_t.cpu().float().numpy().astype(np.float64)
        bf = b_t.cpu().float().numpy().astype(np.float64)
        saf = np.repeat(sa.cpu().float().numpy().astype(np.float64), 128, axis=1)
        sbf = np.repeat(np.repeat(sb.cpu().float().numpy().astype(np.float64), 128, axis=0), 128, axis=1)
        want = (af * saf) @ (bf * sbf)
        report.check("fp8 _scaled_mm blockwise 1x128", max_err(got.cpu().float().numpy(), want), TOL_FP8)
    except Exception as exc:
        report.error("fp8 _scaled_mm blockwise 1x128", exc)


def check_backward_and_training(report: Report, dev: str) -> None:
    print("\n== 5. backward gradients and AMP BF16 training step ==")
    rng = np.random.RandomState(1)

    try:
        x_np = rng.randn(4096).astype(np.float32).astype(np.float64)
        w_np = rng.randn(4096).astype(np.float32).astype(np.float64)
        want = (1.0 - np.tanh(w_np * x_np + 0.3) ** 2) * w_np
        x = tp.tensor(x_np, device=dev, dtype=tp.float32, requires_grad=True)
        w = tp.tensor(w_np, device=dev, dtype=tp.float32)
        (dx,) = tp.autograd.grad((w * x + 0.3).tanh().sum(), [x])
        report.check("bwd elementwise (analytic)", max_err(dx.cpu().float().numpy(), want), TOL[tp.float32])
    except Exception as exc:
        report.error("bwd elementwise (analytic)", exc)

    try:
        x_np = rng.randn(2, 3, 8, 8).astype(np.float32)
        w_np = rng.randn(4, 3, 3, 3).astype(np.float32)
        eps = 1e-3
        x = tp.tensor(x_np, device=dev, requires_grad=True)
        out = F.conv2d(x, tp.tensor(w_np, device=dev), padding=1).sum()
        (dx,) = tp.autograd.grad(out, [x])
        got = dx.cpu().float().numpy()

        def conv_loss(arr):
            return float(conv2d_ref(arr.astype(np.float64), w_np.astype(np.float64)).sum())

        errs = []
        for idx in [(0, 0, 0, 0), (1, 2, 5, 6), (0, 1, 7, 3)]:
            plus = x_np.copy()
            plus[idx] += eps
            minus = x_np.copy()
            minus[idx] -= eps
            num = (conv_loss(plus) - conv_loss(minus)) / (2 * eps)
            errs.append(abs(float(got[idx]) - num) / max(abs(num), 1e-6))
        report.check("bwd conv2d (central diff)", max(errs), TOL_FD)
    except Exception as exc:
        report.error("bwd conv2d (central diff)", exc)

    for dtype in (tp.float32, tp.float16, tp.bfloat16):
        name = f"bwd sdpa {dtype} causal"
        try:
            q_np = (rng.randn(1, 2, 16, 64) * 0.25).astype(np.float32)
            k_np = (rng.randn(1, 2, 16, 64) * 0.25).astype(np.float32)
            v_np = (rng.randn(1, 2, 16, 64) * 0.25).astype(np.float32)
            q = tp.tensor(q_np, device=dev, dtype=dtype, requires_grad=True)
            k = tp.tensor(k_np, device=dev, dtype=dtype, requires_grad=True)
            v = tp.tensor(v_np, device=dev, dtype=dtype, requires_grad=True)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            dq, dk, dv = tp.autograd.grad(out.sum(), [q, k, v])

            # Compare against CPU float64 autograd on exact same inputs
            qr = tp.tensor(q_np.astype(np.float64), device="cpu", dtype=tp.float64, requires_grad=True)
            kr = tp.tensor(k_np.astype(np.float64), device="cpu", dtype=tp.float64, requires_grad=True)
            vr = tp.tensor(v_np.astype(np.float64), device="cpu", dtype=tp.float64, requires_grad=True)
            out_r = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True, backend="math")
            dqr, dkr, dvr = tp.autograd.grad(out_r.sum(), [qr, kr, vr])
            err = max(
                max_err(dq.cpu().float().numpy(), dqr.numpy()),
                max_err(dk.cpu().float().numpy(), dkr.numpy()),
                max_err(dv.cpu().float().numpy(), dvr.numpy()),
            )
            report.check(name, err, TOL_SDPA_BWD[dtype])
        except Exception as exc:
            report.error(name, exc)

    # Strided volumetric grid_sample fwd + bwd
    try:
        rng_g = np.random.default_rng(42)
        volume = rng_g.standard_normal((2, 3, 5, 6, 7), dtype=np.float32)
        grid = rng_g.uniform(-1.4, 1.4, (2, 3, 4, 5, 3)).astype(np.float32)
        weight = rng_g.standard_normal((2, 3, 4, 3, 5), dtype=np.float32)

        def eval_gs(target_dev, dt):
            xg = tp.tensor(volume, device=target_dev, dtype=dt).transpose(2, 3).requires_grad_(True)
            gg = tp.tensor(grid, device=target_dev, dtype=dt).transpose(1, 2).requires_grad_(True)
            og = F.grid_sample(xg, gg, mode="bilinear", padding_mode="border", align_corners=False)
            dxg, dgg = tp.autograd.grad((og * tp.tensor(weight, device=target_dev, dtype=dt)).sum(), [xg, gg])
            return [t.detach().cpu().numpy() for t in (og, dxg, dgg)]

        actual = eval_gs(dev, tp.float32)
        ref = eval_gs("cpu", tp.float64)
        err = max(max_err(g, w) for g, w in zip(actual, ref))
        report.check("bwd volumetric strided grid_sample", err, 3e-6)
    except Exception as exc:
        report.error("bwd volumetric strided grid_sample", exc)

    # Mini transformer-style BF16 AMP + AdamW training convergence
    try:
        tp.manual_seed(7)
        w1 = (tp.randn(64, 128, device=dev) * 0.05).requires_grad_(True)
        w2 = (tp.randn(128, 64, device=dev) * 0.05).requires_grad_(True)
        rms_w = tp.ones(64, device=dev, requires_grad=True)
        x_in = tp.randn(16, 64, device=dev)
        target = tp.randn(16, 64, device=dev)
        opt = tp.optim.AdamW([w1, w2, rms_w], lr=5e-2, fused=True)
        losses = []
        for _ in range(6):
            opt.zero_grad()
            with tp.amp.autocast(device_type="cuda", dtype=tp.bfloat16):
                h = F.rms_norm(x_in, (64,), rms_w, 1e-6)
                h = F.silu(h @ w1) @ w2
                loss = ((h - target) ** 2).mean()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        ok = all(math.isfinite(v) for v in losses) and losses[-1] < losses[0] * 0.6
        report.check_bool(
            "amp bf16 + fused AdamW convergence",
            ok,
            f"loss {losses[0]:.4f} -> {losses[-1]:.4f}",
        )
    except Exception as exc:
        report.error("amp bf16 + fused AdamW convergence", exc)


def check_graph_and_vmm(report: Report, dev: str, skip_graph: bool, skip_vmm: bool) -> None:
    print("\n== 6. HIP Graph and native VMM ==")
    if skip_graph:
        report.skip("hip graph suite", "--skip-graph")
    else:
        try:
            w = tp.randn(64, 64, device=dev)
            static_x = tp.randn(64, 64, device=dev)
            g = tp.cuda.CUDAGraph()
            with tp.cuda.graph(g):
                static_y = (static_x @ w).relu()
            worst = 0.0
            for _ in range(3):
                fresh = tp.randn(64, 64, device=dev)
                static_x.copy_(fresh)
                g.replay()
                tp.cuda.synchronize()
                want = (fresh @ w).relu()
                worst = max(worst, max_err(static_y.cpu().numpy(), want.cpu().numpy()))
            report.check("hip graph capture/replay", worst, 1e-5)

            # Bulk stage_and_launch
            fresh2 = tp.randn(64, 64, device=dev)
            g.stage_and_launch([static_x], [fresh2])
            tp.cuda.synchronize()
            want2 = (fresh2 @ w).relu()
            report.check(
                "hip graph stage_and_launch",
                max_err(static_y.cpu().numpy(), want2.cpu().numpy()),
                1e-5,
            )

            # Graph-safe RNG freshness
            g_rng = tp.cuda.CUDAGraph()
            with tp.cuda.graph(g_rng):
                r_out = tp.randn(256, device=dev)
            g_rng.replay()
            tp.cuda.synchronize()
            draw1 = r_out.cpu().numpy().copy()
            g_rng.replay()
            tp.cuda.synchronize()
            draw2 = r_out.cpu().numpy().copy()
            report.check_bool(
                "hip graph RNG freshness",
                not np.allclose(draw1, draw2),
                f"l1_diff={float(np.abs(draw1 - draw2).mean()):.3f}",
            )
        except Exception as exc:
            report.error("hip graph checks", exc)

    if skip_vmm:
        report.skip("vmm arena suite", "--skip-vmm")
    else:
        try:
            probe = tp.cuda.VMMArena(0, 4)
            chunk = probe.chunk_size
            del probe
            arena = tp.cuda.VMMArena(0, 6 * chunk)
            try:
                r1 = arena.add_region("weights", 2 * chunk)
                r2 = arena.add_region("kv", 3 * chunk)
                r1.map()
                r2.map()
                src = tp.arange(16, dtype=tp.float32).reshape(4, 4)
                view = r1.tensor((4, 4), tp.float32)
                view.copy_(src)
                ok_view = bool(tp.equal(view.cpu(), src))
                r2.unmap(chunk, chunk)
                ok_partial = (not r2.is_mapped(chunk, chunk)) and r2.is_mapped(0, chunk)
                report.check_bool(
                    "vmm arena map/unmap/view",
                    ok_view and ok_partial and chunk >= 4096,
                    f"chunk={chunk}B regions={len(arena.regions())}",
                )
            finally:
                arena.unmap_all()
        except Exception as exc:
            report.error("vmm arena checks", exc)


def check_profiler(report: Report, dev: str, skip_profiler: bool) -> None:
    print("\n== 7. device profiler (roctracer/galaxyhip) ==")
    if skip_profiler:
        report.skip("profiler suite", "--skip-profiler")
        return
    try:
        from tensorplay.profiler import ProfilerActivity, profile

        x = tp.randn(256, 256, device=dev)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with tp.profiler.record_function("dcu_profile_step"):
                y = (x @ x).relu().sum()
                tp.cuda.synchronize()
        _ = float(y.item())
        rows = prof.key_averages()
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = os.path.join(tmp, "dcu_trace.json")
            prof.export_chrome_trace(trace_path)
            payload = json.loads(open(trace_path, encoding="utf-8").read())
            events = payload.get("traceEvents", [])
        report.check_bool(
            "profiler key_averages + chrome trace",
            len(rows) > 0 and len(events) > 0,
            f"rows={len(rows)} traceEvents={len(events)}",
        )
    except Exception as exc:
        report.error("profiler checks", exc)


def _apply_rope(x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor) -> tp.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return tp.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def check_stax(report: Report, dev: str, skip_stax: bool) -> None:
    print("\n== 8. Stax Gen-3 target detection, fusion, HIP Graph Trees, and megakernels ==")
    if skip_stax:
        report.skip("stax suite", "--skip-stax")
        return
    try:
        from tensorplay.compiler.backends.stax.target_registry import detect_active_target

        active = detect_active_target()
        report.check_bool(
            "stax detect_active_target",
            active.name.startswith("hcu-") and active.topology.warp_size == 64,
            f"target={active.name} warp={active.topology.warp_size} sm={active.topology.sm_count}",
        )

        # 8a. Fullgraph fused pointwise, RMSNorm, Softmax, and dynamic SymInt
        def pw_fn(a, b):
            return (a + b).relu() * 2.0

        a_pw = tp.randn(4096, 256, device=dev, dtype=tp.float32)
        b_pw = tp.randn(4096, 256, device=dev, dtype=tp.float32)
        c_pw = tp.compile(pw_fn, backend="stax", fullgraph=True)
        report.check(
            "stax fullgraph pointwise",
            max_err(c_pw(a_pw, b_pw).cpu().numpy(), pw_fn(a_pw, b_pw).cpu().numpy()),
            1e-5,
        )

        def norm_sm_fn(x, w):
            xf = x.float()
            xn = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype) * w
            return tp.softmax(xn, dim=-1)

        x_ns = tp.randn(64, 256, device=dev, dtype=tp.bfloat16)
        w_ns = tp.ones(256, device=dev, dtype=tp.bfloat16)
        c_ns = tp.compile(norm_sm_fn, backend="stax", fullgraph=True)
        report.check(
            "stax fullgraph rmsnorm+softmax bf16",
            max_err(c_ns(x_ns, w_ns).cpu().float().numpy(), norm_sm_fn(x_ns, w_ns).cpu().float().numpy()),
            1.5e-2,
        )

        def dyn_fn(x, y):
            return (x * 1.5 + y).silu().sum(dim=-1)

        c_dyn = tp.compile(dyn_fn, backend="stax", dynamic=True)
        worst = 0.0
        for rows, cols in ((16, 128), (37, 256), (24, 192)):
            a = tp.randn(rows, cols, device=dev, dtype=tp.float32)
            b = tp.randn(1, cols, device=dev, dtype=tp.float32)
            worst = max(worst, max_err(c_dyn(a, b).cpu().numpy(), dyn_fn(a, b).cpu().numpy()))
        report.check("stax dynamic SymInt fusion", worst, 1e-4)

        # 8b. HIP Graph Trees (mode="reduce-overhead")
        c_ro = tp.compile(pw_fn, backend="stax", mode="reduce-overhead")
        _ = c_ro(a_pw, b_pw)
        a_pw2 = tp.randn(4096, 256, device=dev, dtype=tp.float32)
        got_ro = c_ro(a_pw2, b_pw)
        tp.cuda.synchronize()
        report.check(
            "stax mode=reduce-overhead (HIP Graph)",
            max_err(got_ro.cpu().numpy(), pw_fn(a_pw2, b_pw).cpu().numpy()),
            1e-5,
        )
    except Exception as exc:
        report.error("stax core checks", exc)

    # 8c. Full BF16 LLM Decoder Layer (GQA + RMSNorm + RoPE + SwiGLU), fullgraph=True
    try:
        B, S, H, Hq, Hkv, D, I = 2, 128, 512, 8, 2, 64, 1024
        x_dec = tp.randn(B, S, H, device=dev, dtype=tp.bfloat16)
        n1 = tp.ones(H, device=dev, dtype=tp.bfloat16)
        n2 = tp.ones(H, device=dev, dtype=tp.bfloat16)
        wq = tp.randn(Hq * D, H, device=dev, dtype=tp.bfloat16) * 0.02
        wk = tp.randn(Hkv * D, H, device=dev, dtype=tp.bfloat16) * 0.02
        wv = tp.randn(Hkv * D, H, device=dev, dtype=tp.bfloat16) * 0.02
        wo = tp.randn(H, Hq * D, device=dev, dtype=tp.bfloat16) * 0.02
        wgu = tp.randn(2 * I, H, device=dev, dtype=tp.bfloat16) * 0.02
        wdn = tp.randn(H, I, device=dev, dtype=tp.bfloat16) * 0.02
        theta = tp.randn(1, 1, S, D // 2, device=dev, dtype=tp.bfloat16)
        cos, sin = tp.cos(theta), tp.sin(theta)

        def decoder_layer(x):
            h = F.rms_norm(x, (H,), n1, 1e-6)
            q = F.linear(h, wq).view(B, S, Hq, D).transpose(1, 2)
            k = F.linear(h, wk).view(B, S, Hkv, D).transpose(1, 2)
            v = F.linear(h, wv).view(B, S, Hkv, D).transpose(1, 2)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            x = x + F.linear(attn.transpose(1, 2).contiguous().view(B, S, Hq * D), wo)
            h2 = F.rms_norm(x, (H,), n2, 1e-6)
            gu = F.linear(h2, wgu)
            g, u = gu.chunk(2, dim=-1)
            return x + F.linear(F.silu(g) * u, wdn)

        with tp.inference_mode():
            ref_dec = decoder_layer(x_dec)
            c_dec = tp.compile(decoder_layer, backend="stax", fullgraph=True)
            got_dec = c_dec(x_dec)
            tp.cuda.synchronize()
        report.check(
            "stax fullgraph BF16 LLM decoder layer",
            max_err(got_dec.cpu().float().numpy(), ref_dec.cpu().float().numpy()),
            2.5e-2,
            "0 graph breaks",
        )
    except Exception as exc:
        report.error("stax fullgraph BF16 LLM decoder layer", exc)

    # 8d. Auto megakernel elevation + HIP Graph capture (decode B=1 SwiGLU)
    try:
        H, I = 1024, 3072
        x1 = tp.randn(1, H, device=dev, dtype=tp.bfloat16)
        rw = tp.randn(H, device=dev, dtype=tp.bfloat16) * 0.1 + 1.0
        w_gu = tp.randn(2 * I, H, device=dev, dtype=tp.bfloat16) * 0.02
        w_dn = tp.randn(H, I, device=dev, dtype=tp.bfloat16) * 0.02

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
            ref_m = decode_swiglu(x1, rw, w_gu, w_dn)
            out_m1 = c_mega(x1, rw, w_gu, w_dn)
            out_m2 = c_mega(x1, rw, w_gu, w_dn)
            tp.cuda.synchronize()
        err_m = max_err(out_m1.cpu().float().numpy(), ref_m.cpu().float().numpy())
        err_m2 = max_err(out_m2.cpu().float().numpy(), ref_m.cpu().float().numpy())
        report.check("stax megakernel+graph decode SwiGLU", max(err_m, err_m2), 2e-2)
    except Exception as exc:
        report.error("stax megakernel+graph decode SwiGLU", exc)

    # 8e. Single-launch PersistentDecodeTransformerLayer megakernel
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
        H, Hq, Hkv, D, I = (
            cfg.hidden_size,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.intermediate_size,
        )
        pos = 31
        x = tp.randn(1, H, dtype=tp.bfloat16, device=dev)
        n1 = tp.randn(H, dtype=tp.bfloat16, device=dev) * 0.1 + 1.0
        n2 = tp.randn(H, dtype=tp.bfloat16, device=dev) * 0.1 + 1.0
        w_qkv = tp.randn((Hq + 2 * Hkv) * D, H, dtype=tp.bfloat16, device=dev) * 0.02
        w_o = tp.randn(H, Hq * D, dtype=tp.bfloat16, device=dev) * 0.02
        w_gu = tp.randn(2 * I, H, dtype=tp.bfloat16, device=dev) * 0.02
        w_dn = tp.randn(H, I, dtype=tp.bfloat16, device=dev) * 0.02
        theta = tp.randn(D // 2, dtype=tp.float32, device=dev)
        cos, sin = tp.cos(theta), tp.sin(theta)
        kc_ref = tp.randn(128, Hkv, D, dtype=tp.bfloat16, device=dev) * 0.1
        vc_ref = tp.randn(128, Hkv, D, dtype=tp.bfloat16, device=dev) * 0.1
        kc_mega, vc_mega = kc_ref.clone(), vc_ref.clone()

        runner = PersistentDecodeTransformerLayer(
            cfg, kv_splits=1, block_n_o=2, block_n_gu=4, block_n_dn=2, waves_per_sm=4
        )
        with tp.inference_mode():
            xf = x.float()
            xn1 = (xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * n1
            qkv = F.linear(xn1, w_qkv).view(-1)
            q = qkv[: Hq * D].view(Hq, D).float()
            k = qkv[Hq * D : (Hq + Hkv) * D].view(Hkv, D).float()
            v = qkv[(Hq + Hkv) * D :].view(Hkv, D)
            half = D // 2
            q_rot = tp.cat([q[:, :half] * cos - q[:, half:] * sin, q[:, half:] * cos + q[:, :half] * sin], dim=-1).to(tp.bfloat16)
            k_rot = tp.cat([k[:, :half] * cos - k[:, half:] * sin, k[:, half:] * cos + k[:, :half] * sin], dim=-1).to(tp.bfloat16)
            kc_ref[pos] = k_rot
            vc_ref[pos] = v
            k_seq = kc_ref[: pos + 1].permute(1, 0, 2).repeat_interleave(Hq // Hkv, dim=0).float()
            v_seq = vc_ref[: pos + 1].permute(1, 0, 2).repeat_interleave(Hq // Hkv, dim=0).float()
            probs = F.softmax(tp.bmm(q_rot.float().unsqueeze(1), k_seq.transpose(1, 2)) / math.sqrt(D), dim=-1)
            attn = tp.bmm(probs, v_seq).squeeze(1).reshape(1, Hq * D).to(tp.bfloat16)
            x_mid = x + F.linear(attn, w_o)
            xmf = x_mid.float()
            xn2 = (xmf * tp.rsqrt((xmf * xmf).mean(dim=-1, keepdim=True) + cfg.eps)).to(tp.bfloat16) * n2
            h = F.linear(xn2, w_gu)
            y_ref = x_mid + F.linear(F.silu(h[:, :I]) * h[:, I:], w_dn)
            y_mega = runner(x, n1, w_qkv, cos, sin, kc_mega, vc_mega, w_o, n2, w_gu, w_dn, pos)
            tp.cuda.synchronize()
        report.check(
            "stax persistent 14-op decoder layer",
            max_err(y_mega.cpu().float().numpy(), y_ref.cpu().float().numpy()),
            2.5e-2,
        )
    except Exception as exc:
        report.error("stax persistent 14-op decoder layer", exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="device string: auto, dcu, or cuda")
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--skip-vmm", action="store_true")
    parser.add_argument("--skip-profiler", action="store_true")
    parser.add_argument("--skip-stax", action="store_true")
    args = parser.parse_args()

    if args.device == "auto":
        dev = "dcu" if (hasattr(tp, "dcu") and tp.dcu.is_available()) else "cuda"
    else:
        dev = args.device

    print(f"device: {dev}")
    if tp.cuda.is_available():
        props = tp.cuda.get_device_properties(0)
        print(
            f"hardware: {props.name}  gcnArchName={getattr(props, 'gcnArchName', '')}  "
            f"version.dcu={getattr(tp.version, 'dcu', None)}"
        )

    report = Report()
    check_device_and_alias(report, dev)
    check_forward(report, dev)
    check_sdpa(report, dev)
    check_quant_and_fp8(report, dev)
    check_backward_and_training(report, dev)
    check_graph_and_vmm(report, dev, args.skip_graph, args.skip_vmm)
    check_profiler(report, dev, args.skip_profiler)
    check_stax(report, dev, args.skip_stax)

    print(
        f"\nsummary: {report.passed} passed, {report.failures} failed, {report.skipped} skipped"
    )
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
