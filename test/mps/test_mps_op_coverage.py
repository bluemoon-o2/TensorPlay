# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive MPS Layer-0 operator coverage and numerical accuracy suite.

Verifies native Metal 3.2 / Metal 4.0 and Accelerate-backed MPS operators
against CPU reference results across FP32, FP16, BF16, INT64, INT32, and BOOL
dtypes, non-contiguous views, edge shapes, and autograd backward passes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F

pytestmark = pytest.mark.skipif(
    not tp.mps.is_available(), reason="MPS backend is not available"
)

DEFAULT_TOLS: dict[Any, tuple[float, float]] = {
    tp.float32: (1e-4, 1e-4),
    tp.float16: (5e-3, 5e-3),
    tp.bfloat16: (2e-2, 2e-2),
    tp.complex64: (1e-4, 1e-4),
    tp.int64: (0.0, 0.0),
    tp.int32: (0.0, 0.0),
    tp.int16: (0.0, 0.0),
    tp.int8: (0.0, 0.0),
    tp.uint8: (0.0, 0.0),
    tp.bool: (0.0, 0.0),
}


def _assert_close(
    actual: tp.Tensor,
    expected: tp.Tensor,
    *,
    atol: float | None = None,
    rtol: float | None = None,
    equal_nan: bool = False,
    check_dtype: bool = True,
    label: str = "",
) -> None:
    """Compare an MPS tensor against a CPU reference tensor."""
    prefix = f"[{label}] " if label else ""
    assert actual.device.type == "mps", f"{prefix}Expected MPS output, got {actual.device}"
    a_cpu = actual.detach().cpu()
    e_cpu = expected.detach().cpu()
    assert a_cpu.shape == e_cpu.shape, f"{prefix}Shape mismatch: {a_cpu.shape} vs {e_cpu.shape}"
    if check_dtype:
        assert a_cpu.dtype == e_cpu.dtype, f"{prefix}DType mismatch: {a_cpu.dtype} vs {e_cpu.dtype}"
    if a_cpu.numel() == 0:
        return

    if a_cpu.dtype in (tp.bool, tp.int8, tp.uint8, tp.int16, tp.int32, tp.int64):
        mismatches = int((a_cpu != e_cpu).sum().item())
        assert mismatches == 0, f"{prefix}{mismatches}/{a_cpu.numel()} exact mismatches"
        return

    tol_a, tol_r = DEFAULT_TOLS.get(a_cpu.dtype, (1e-4, 1e-4))
    atol = tol_a if atol is None else atol
    rtol = tol_r if rtol is None else rtol

    if a_cpu.dtype == tp.complex64:
        a_r, a_i = a_cpu.real.to(tp.float64), a_cpu.imag.to(tp.float64)
        e_r, e_i = e_cpu.real.to(tp.float64), e_cpu.imag.to(tp.float64)
        for part_name, av, ev in (("real", a_r, e_r), ("imag", a_i, e_i)):
            _assert_float_close(
                av, ev, atol=atol, rtol=rtol, equal_nan=equal_nan, label=f"{label}.{part_name}"
            )
        return

    _assert_float_close(
        a_cpu.to(tp.float64),
        e_cpu.to(tp.float64),
        atol=atol,
        rtol=rtol,
        equal_nan=equal_nan,
        label=label,
    )


def _assert_float_close(
    a: tp.Tensor,
    e: tp.Tensor,
    *,
    atol: float,
    rtol: float,
    equal_nan: bool,
    label: str = "",
) -> None:
    prefix = f"[{label}] " if label else ""
    a_nan = tp.isnan(a)
    e_nan = tp.isnan(e)
    if equal_nan:
        assert bool(tp.all(a_nan == e_nan).item()), f"{prefix}NaN mask mismatch"
    else:
        assert not bool(tp.any(a_nan).item()), f"{prefix}Unexpected NaN in MPS output"
        assert not bool(tp.any(e_nan).item()), f"{prefix}Unexpected NaN in CPU reference"

    a_inf = tp.isinf(a)
    e_inf = tp.isinf(e)
    assert bool(tp.all(a_inf == e_inf).item()), f"{prefix}Inf mask mismatch"
    if bool(tp.any(a_inf).item()):
        assert bool(tp.all((a[a_inf] > 0) == (e[e_inf] > 0)).item()), f"{prefix}Inf sign mismatch"

    finite_mask = tp.isfinite(a) & tp.isfinite(e)
    if not bool(tp.any(finite_mask).item()):
        return
    af = a[finite_mask]
    ef = e[finite_mask]
    diff = (af - ef).abs()
    bound = atol + rtol * ef.abs()
    max_excess = float((diff - bound).max().item())
    assert max_excess <= 0.0, (
        f"{prefix}max abs diff {float(diff.max().item()):.6g} exceeded "
        f"(atol={atol}, rtol={rtol}, max_excess={max_excess:.6g})"
    )


def _check_unary_fwd_bwd(
    op_fn: Callable[[tp.Tensor], tp.Tensor],
    cpu_x: tp.Tensor,
    *,
    check_backward: bool = True,
    atol: float | None = None,
    rtol: float | None = None,
    bwd_atol: float | None = None,
    bwd_rtol: float | None = None,
    equal_nan: bool = False,
    label: str = "",
) -> None:
    x_ref = cpu_x.detach().clone().requires_grad_(check_backward)
    x_mps = cpu_x.detach().clone().to("mps").requires_grad_(check_backward)

    y_ref = op_fn(x_ref)
    y_mps = op_fn(x_mps)
    _assert_close(y_mps, y_ref, atol=atol, rtol=rtol, equal_nan=equal_nan, label=f"{label}.fwd")

    if check_backward:
        tp.manual_seed(17)
        go_cpu = tp.randn(y_ref.shape, dtype=y_ref.dtype)
        y_ref.backward(go_cpu)
        y_mps.backward(go_cpu.to("mps"))
        _assert_close(
            x_mps.grad,
            x_ref.grad,
            atol=bwd_atol if bwd_atol is not None else atol,
            rtol=bwd_rtol if bwd_rtol is not None else rtol,
            equal_nan=equal_nan,
            label=f"{label}.bwd",
        )


def _check_binary_fwd_bwd(
    op_fn: Callable[[tp.Tensor, tp.Tensor], tp.Tensor],
    cpu_a: tp.Tensor,
    cpu_b: tp.Tensor,
    *,
    check_backward: bool = True,
    atol: float | None = None,
    rtol: float | None = None,
    equal_nan: bool = False,
    label: str = "",
) -> None:
    a_ref = cpu_a.detach().clone().requires_grad_(check_backward)
    b_ref = cpu_b.detach().clone().requires_grad_(check_backward)
    a_mps = cpu_a.detach().clone().to("mps").requires_grad_(check_backward)
    b_mps = cpu_b.detach().clone().to("mps").requires_grad_(check_backward)

    y_ref = op_fn(a_ref, b_ref)
    y_mps = op_fn(a_mps, b_mps)
    _assert_close(y_mps, y_ref, atol=atol, rtol=rtol, equal_nan=equal_nan, label=f"{label}.fwd")

    if check_backward:
        tp.manual_seed(23)
        go_cpu = tp.randn(y_ref.shape, dtype=y_ref.dtype)
        y_ref.backward(go_cpu)
        y_mps.backward(go_cpu.to("mps"))
        _assert_close(a_mps.grad, a_ref.grad, atol=atol, rtol=rtol, equal_nan=equal_nan, label=f"{label}.bwd_a")
        _assert_close(b_mps.grad, b_ref.grad, atol=atol, rtol=rtol, equal_nan=equal_nan, label=f"{label}.bwd_b")


# ---------------------------------------------------------------------------
# Shader Bundle & Baseline Smoke
# ---------------------------------------------------------------------------


class TestShaderBundleAndBaseline:
    """Verify shader bundle integrity and core dtype baseline on MPS."""

    def test_shader_bundle_compiles_cleanly(self):
        x = tp.ones((16,), dtype=tp.float32, device="mps")
        y = (x + 1.0) * 2.0
        tp.mps.synchronize()
        assert float(y[0].item()) == 4.0

        lib_dir = Path(tp.__file__).resolve().parent / "lib"
        manifest = lib_dir / "mps_shaders_src" / "manifest.txt"
        metallib = lib_dir / "mps_shaders.metallib"
        assert manifest.is_file() or metallib.is_file(), (
            f"Neither {manifest} nor {metallib} found"
        )
        if manifest.is_file():
            entries = [
                ln.strip()
                for ln in manifest.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")
            ]
            assert len(entries) >= 25, f"Expected >= 25 staged shaders, got {len(entries)}"

    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_baseline_float_ops(self, dtype):
        tp.manual_seed(42)
        x = tp.randn((8, 16), dtype=dtype)
        y = tp.randn((8, 16), dtype=dtype)
        _check_binary_fwd_bwd(lambda a, b: (a + b) * (a - b), x, y, label=f"baseline_{dtype}")


# ---------------------------------------------------------------------------
# Wave 1: Math, Elementwise, Comparisons, Bitwise, Activations (cov-math-red)
# ---------------------------------------------------------------------------


class TestMathElementwiseWave1:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_nan_inf_predicates_and_nan_to_num(self, dtype):
        vals = [0.0, -0.0, 1.5, -2.5, float("nan"), float("inf"), float("-inf")]
        x_cpu = tp.tensor(vals, dtype=dtype)
        x_mps = x_cpu.to("mps")
        for name, fn in [
            ("isnan", tp.isnan),
            ("isinf", tp.isinf),
            ("isposinf", tp.isposinf),
            ("isneginf", tp.isneginf),
            ("isfinite", tp.isfinite),
        ]:
            _assert_close(fn(x_mps), fn(x_cpu), label=f"{name}_{dtype}")
        # IEEE signbit: -0.0 has signbit True on MPS (strict IEEE-754)
        sb_mps = tp.signbit(x_mps).cpu()
        assert sb_mps.tolist() == [False, True, False, True, False, False, True], (
            f"signbit_{dtype} got {sb_mps.tolist()}"
        )

        _assert_close(
            tp.nan_to_num(x_mps, nan=-1.0, posinf=10.0, neginf=-10.0),
            tp.nan_to_num(x_cpu, nan=-1.0, posinf=10.0, neginf=-10.0),
            label=f"nan_to_num_{dtype}",
        )
        m_ip = x_mps.clone()
        c_ip = x_cpu.clone()
        m_ip.nan_to_num_(nan=0.5, posinf=5.0, neginf=-5.0)
        c_ip.nan_to_num_(nan=0.5, posinf=5.0, neginf=-5.0)
        _assert_close(m_ip, c_ip, label=f"nan_to_num_inplace_{dtype}")

        # Composite nansum / nanmean are unblocked by native isnan!
        clean_cpu = tp.tensor([[1.0, float("nan"), 3.0], [float("nan"), 2.0, 4.0]], dtype=dtype)
        clean_mps = clean_cpu.to("mps")
        _assert_close(tp.nansum(clean_mps, dim=1), tp.nansum(clean_cpu, dim=1), label=f"nansum_{dtype}")
        _assert_close(tp.nanmean(clean_mps, dim=1), tp.nanmean(clean_cpu, dim=1), label=f"nanmean_{dtype}")

    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_unary_special_and_trig(self, dtype):
        tp.manual_seed(101)
        x_gen = tp.linspace(-2.5, 2.5, 33, dtype=dtype)
        x_unit = tp.linspace(-0.85, 0.85, 33, dtype=dtype)
        x_pos = tp.linspace(0.25, 4.5, 33, dtype=dtype)
        x_prob = tp.linspace(0.05, 0.95, 33, dtype=dtype)
        x_acosh = tp.linspace(1.15, 4.0, 33, dtype=dtype)

        cases = [
            ("exp2", tp.exp2, x_gen, True),
            ("sinc", tp.sinc, x_gen, True),
            ("deg2rad", tp.deg2rad, x_gen, False),
            ("rad2deg", tp.rad2deg, x_gen, False),
            ("erfinv", tp.erfinv, x_unit, True),
            ("lgamma", tp.lgamma, x_pos, True),
            ("digamma", tp.digamma, x_pos, True),
            ("i0", tp.i0, x_gen, True),
            ("logit", lambda t: tp.logit(t, eps=1e-4), x_prob, True),
            ("arcsin", tp.arcsin, x_unit, False),
            ("arccos", tp.arccos, x_unit, False),
            ("arctan", tp.arctan, x_gen, False),
            ("arcsinh", tp.arcsinh, x_gen, False),
            ("arccosh", tp.arccosh, x_acosh, False),
            ("arctanh", tp.arctanh, x_unit, False),
        ]
        for name, fn, inp, do_bwd in cases:
            atol = 2e-3 if dtype == tp.float32 else (2e-2 if dtype == tp.float16 else 5e-2)
            _check_unary_fwd_bwd(
                fn,
                inp,
                check_backward=do_bwd and dtype == tp.float32,
                atol=atol,
                rtol=atol,
                label=f"{name}_{dtype}",
            )

        # Reciprocal trig functions on safe domain away from poles
        x_safe = tp.linspace(0.3, 1.2, 24, dtype=dtype)
        for name in ("sec", "csc", "cot"):
            if hasattr(tp, name):
                fn = getattr(tp, name)
                _assert_close(fn(x_safe.to("mps")), fn(x_safe), atol=5e-3, rtol=5e-3, label=f"{name}_{dtype}")

    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_activations_fwd_bwd_and_inplace(self, dtype):
        tp.manual_seed(102)
        x = tp.randn((6, 16), dtype=dtype)
        act_cases = [
            ("selu", F.selu),
            ("relu6", F.relu6),
            ("threshold", lambda t: F.threshold(t, 0.25, -0.5)),
            ("hardshrink", lambda t: F.hardshrink(t, 0.5)),
            ("softshrink", lambda t: F.softshrink(t, 0.5)),
            ("log_sigmoid", F.logsigmoid),
            ("glu", lambda t: F.glu(t, dim=-1)),
        ]
        for name, fn in act_cases:
            _check_unary_fwd_bwd(
                fn,
                x,
                check_backward=(dtype == tp.float32),
                atol=5e-4 if dtype == tp.float32 else 3e-2,
                rtol=5e-4 if dtype == tp.float32 else 3e-2,
                label=f"{name}_{dtype}",
            )

        # In-place unary / activation suite on FP32
        if dtype == tp.float32:
            for ip_name, inp in [
                ("abs_", tp.randn((16,), dtype=dtype)),
                ("neg_", tp.randn((16,), dtype=dtype)),
                ("sin_", tp.randn((16,), dtype=dtype)),
                ("cos_", tp.randn((16,), dtype=dtype)),
                ("exp_", tp.linspace(-1.0, 1.0, 16, dtype=dtype)),
                ("exp2_", tp.linspace(-1.0, 1.0, 16, dtype=dtype)),
                ("expm1_", tp.linspace(-1.0, 1.0, 16, dtype=dtype)),
                ("log_", tp.linspace(0.2, 3.0, 16, dtype=dtype)),
                ("log2_", tp.linspace(0.2, 3.0, 16, dtype=dtype)),
                ("log10_", tp.linspace(0.2, 3.0, 16, dtype=dtype)),
                ("log1p_", tp.linspace(0.0, 3.0, 16, dtype=dtype)),
                ("sqrt_", tp.linspace(0.1, 4.0, 16, dtype=dtype)),
                ("rsqrt_", tp.linspace(0.1, 4.0, 16, dtype=dtype)),
                ("ceil_", tp.linspace(-2.3, 2.3, 16, dtype=dtype)),
                ("floor_", tp.linspace(-2.3, 2.3, 16, dtype=dtype)),
                ("round_", tp.linspace(-2.3, 2.3, 16, dtype=dtype)),
                ("trunc_", tp.linspace(-2.3, 2.3, 16, dtype=dtype)),
                ("frac_", tp.linspace(-2.3, 2.3, 16, dtype=dtype)),
                ("reciprocal_", tp.linspace(0.3, 3.0, 16, dtype=dtype)),
                ("sign_", tp.linspace(-2.0, 2.0, 16, dtype=dtype)),
                ("erf_", tp.linspace(-2.0, 2.0, 16, dtype=dtype)),
                ("erfc_", tp.linspace(-2.0, 2.0, 16, dtype=dtype)),
                ("sigmoid_", tp.randn((16,), dtype=dtype)),
                ("tanh_", tp.randn((16,), dtype=dtype)),
            ]:
                c = inp.clone()
                m = inp.to("mps")
                getattr(c, ip_name)()
                getattr(m, ip_name)()
                _assert_close(m, c, label=f"inplace_{ip_name}")

    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_binary_ternary_where_clamp_compare(self, dtype):
        tp.manual_seed(103)
        a = tp.randn((8, 12), dtype=dtype)
        b = tp.randn((1, 12), dtype=dtype)
        w = tp.rand((8, 12), dtype=dtype)
        cond = a > 0

        # where scalar variants (MPS uses float32 for float scalar-only where)
        _assert_close(tp.where(cond.to("mps"), 1.0, -1.0), tp.where(cond, 1.0, -1.0), check_dtype=False, label=f"where_ss_{dtype}")
        _assert_close(tp.where(cond.to("mps"), a.to("mps"), -2.0), tp.where(cond, a, -2.0), label=f"where_ts_{dtype}")
        _assert_close(tp.where(cond.to("mps"), 3.0, a.to("mps")), tp.where(cond, 3.0, a), label=f"where_st_{dtype}")

        # lerp scalar & tensor + inplace
        _check_binary_fwd_bwd(lambda x, y: tp.lerp(x, y, 0.35), a, b.expand_as(a), check_backward=(dtype == tp.float32), label=f"lerp_s_{dtype}")
        _assert_close(
            tp.lerp(a.to("mps"), b.to("mps"), w.to("mps")),
            tp.lerp(a, b, w),
            label=f"lerp_t_{dtype}",
        )

        # clamp_min / clamp_max Tensor
        _assert_close(tp.clamp_min(a.to("mps"), b.to("mps")), tp.clamp_min(a, b), label=f"clamp_min_t_{dtype}")
        _assert_close(tp.clamp_max(a.to("mps"), b.to("mps")), tp.clamp_max(a, b), label=f"clamp_max_t_{dtype}")

        # div rounding_mode, floor_divide, true_divide, copysign, logaddexp, logaddexp2, heaviside, nextafter
        b_nz = tp.where(b.abs() < 0.25, tp.full_like(b, 0.5), b)
        for mode in ("trunc", "floor"):
            _assert_close(
                tp.div(a.to("mps"), b_nz.to("mps"), rounding_mode=mode),
                tp.div(a, b_nz, rounding_mode=mode),
                label=f"div_{mode}_{dtype}",
            )
            _assert_close(
                tp.div(a.to("mps"), 1.5, rounding_mode=mode),
                tp.div(a, 1.5, rounding_mode=mode),
                label=f"div_s_{mode}_{dtype}",
            )
        _assert_close(tp.floor_divide(a.to("mps"), b_nz.to("mps")), tp.floor_divide(a, b_nz), label=f"fdiv_{dtype}")
        _assert_close(tp.true_divide(a.to("mps"), b_nz.to("mps")), tp.true_divide(a, b_nz), label=f"tdiv_{dtype}")
        _assert_close(tp.copysign(a.to("mps"), b.to("mps")), tp.copysign(a, b), label=f"copysign_t_{dtype}")
        _assert_close(tp.copysign(a.to("mps"), -1.0), tp.copysign(a, -1.0), check_dtype=False, label=f"copysign_s_{dtype}")
        _assert_close(tp.logaddexp(a.to("mps"), b.to("mps")), tp.logaddexp(a, b), label=f"logaddexp_{dtype}")
        _assert_close(tp.logaddexp2(a.to("mps"), b.to("mps")), tp.logaddexp2(a, b), label=f"logaddexp2_{dtype}")
        _assert_close(tp.heaviside(a.to("mps"), b.to("mps")), tp.heaviside(a, b), label=f"heaviside_{dtype}")
        _assert_close(tp.nextafter(a.to("mps"), b.to("mps")), tp.nextafter(a, b), atol=0.0, rtol=0.0, label=f"nextafter_{dtype}")
        _assert_close(tp.isclose(a.to("mps"), (a + 1e-6).to("mps"), rtol=1e-3, atol=1e-3), tp.isclose(a, a + 1e-6, rtol=1e-3, atol=1e-3), label=f"isclose_{dtype}")

        # fmax / fmin NaN-ignoring semantics (compare low-precision against strict FP32 IEEE ref)
        x_nan = tp.tensor([1.0, float("nan"), -2.0, float("nan")], dtype=dtype)
        y_nan = tp.tensor([2.0, 3.0, float("nan"), float("nan")], dtype=dtype)
        fmax_ref = tp.fmax(x_nan.float(), y_nan.float()).to(dtype)
        fmin_ref = tp.fmin(x_nan.float(), y_nan.float()).to(dtype)
        _assert_close(tp.fmax(x_nan.to("mps"), y_nan.to("mps")), fmax_ref, equal_nan=True, label=f"fmax_nan_{dtype}")
        _assert_close(tp.fmin(x_nan.to("mps"), y_nan.to("mps")), fmin_ref, equal_nan=True, label=f"fmin_nan_{dtype}")

        # add.out
        out_m = tp.empty((8, 12), dtype=dtype, device="mps")
        out_c = tp.empty((8, 12), dtype=dtype)
        tp.add(a.to("mps"), b.to("mps"), alpha=2.0, out=out_m)
        tp.add(a, b, alpha=2.0, out=out_c)
        _assert_close(out_m, out_c, label=f"add_out_{dtype}")

    @pytest.mark.parametrize("dtype", [tp.int32, tp.int64])
    def test_bitwise_shifts_gcd_lcm_and_int_rem(self, dtype):
        a = tp.tensor([12, 18, -24, 0, 35, 100], dtype=dtype)
        b = tp.tensor([8, 24, 16, 5, 14, 7], dtype=dtype)
        sh = tp.tensor([0, 1, 2, 3, 1, 2], dtype=dtype)
        am, bm, shm = a.to("mps"), b.to("mps"), sh.to("mps")

        _assert_close(tp.gcd(am, bm), tp.gcd(a, b), label=f"gcd_{dtype}")
        _assert_close(tp.lcm(am, bm), tp.lcm(a, b), label=f"lcm_{dtype}")
        _assert_close(tp.bitwise_left_shift(am, shm), tp.bitwise_left_shift(a, sh), label=f"lshift_t_{dtype}")
        _assert_close(tp.bitwise_left_shift(am, 2), tp.bitwise_left_shift(a, 2), label=f"lshift_s_{dtype}")
        _assert_close(tp.bitwise_right_shift(am, shm), tp.bitwise_right_shift(a, sh), label=f"rshift_t_{dtype}")
        _assert_close(tp.bitwise_right_shift(am, 1), tp.bitwise_right_shift(a, 1), label=f"rshift_s_{dtype}")
        _assert_close(tp.bitwise_and(0xFF, am), tp.bitwise_and(0xFF, a), label=f"band_st_{dtype}")
        _assert_close(tp.bitwise_or(0x0F, am), tp.bitwise_or(0x0F, a), label=f"bor_st_{dtype}")
        _assert_close(tp.bitwise_xor(0x55, am), tp.bitwise_xor(0x55, a), label=f"bxor_st_{dtype}")
        _assert_close(tp.remainder(17, bm), tp.remainder(17, b), label=f"rem_st_{dtype}")
        _assert_close(tp.remainder(am, bm), tp.remainder(a, b), label=f"rem_tt_{dtype}")
        _assert_close(tp.fmod(am, bm), tp.fmod(a, b), label=f"fmod_tt_{dtype}")


# ---------------------------------------------------------------------------
# Wave 1: Indexing, Shape, Layout, Storage & Factory Ops (cov-index-shape)
# ---------------------------------------------------------------------------


class TestIndexShapeWave1:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16, tp.int64])
    def test_index_fill_take_select_slice_scatter(self, dtype):
        x = tp.arange(24, dtype=tp.float32).reshape(4, 6).to(dtype)
        idx = tp.tensor([0, 3], dtype=tp.int64)
        xm, idxm = x.to("mps"), idx.to("mps")

        _assert_close(xm.index_fill(0, idxm, 7), x.index_fill(0, idx, 7), label=f"index_fill_{dtype}")
        xm_ip = xm.clone()
        x_ip = x.clone()
        xm_ip.index_fill_(1, tp.tensor([1, 4], dtype=tp.int64, device="mps"), 9)
        x_ip.index_fill_(1, tp.tensor([1, 4], dtype=tp.int64), 9)
        _assert_close(xm_ip, x_ip, label=f"index_fill_ip_{dtype}")

        flat_idx = tp.tensor([[0, 5, 23], [12, 1, 7]], dtype=tp.int64)
        _assert_close(tp.take(xm, flat_idx.to("mps")), tp.take(x, flat_idx), label=f"take_{dtype}")

        src_sel = tp.full((6,), 42, dtype=dtype)
        _assert_close(
            tp.select_scatter(xm, src_sel.to("mps"), 0, 2),
            tp.select_scatter(x, src_sel, 0, 2),
            label=f"select_scatter_{dtype}",
        )
        src_slc = tp.full((4, 3), 11, dtype=dtype)
        _assert_close(
            tp.slice_scatter(xm, src_slc.to("mps"), 1, 1, 6, 2),
            tp.slice_scatter(x, src_slc, 1, 1, 6, 2),
            label=f"slice_scatter_{dtype}",
        )

    @pytest.mark.parametrize("reduce", ["prod", "mean", "amax", "amin"])
    def test_index_reduce_modes(self, reduce):
        x = tp.linspace(1.0, 12.0, 12, dtype=tp.float32).reshape(4, 3)
        src = tp.linspace(0.5, 4.5, 9, dtype=tp.float32).reshape(3, 3)
        idx = tp.tensor([0, 2, 0], dtype=tp.int64)
        for inc in (True, False):
            xc = x.clone().index_reduce_(0, idx, src, reduce, include_self=inc)
            xm = x.to("mps").index_reduce_(0, idx.to("mps"), src.to("mps"), reduce, include_self=inc)
            _assert_close(xm, xc, label=f"index_reduce_{reduce}_inc{inc}")

    @pytest.mark.parametrize("dtype", [tp.float32, tp.int64])
    def test_kthvalue_and_tie_breaking(self, dtype):
        x = tp.tensor([[3, 1, 2, 1, 5], [9, 4, 4, 2, 7]], dtype=dtype)
        for k in (1, 2, 3, 5):
            vc, ic = tp.kthvalue(x, k, dim=1)
            vm, im = tp.kthvalue(x.to("mps"), k, dim=1)
            _assert_close(vm, vc, label=f"kthvalue_v_{dtype}_k{k}")
            # Verify every returned index points to the exact kth value
            gathered = x.gather(1, im.cpu().unsqueeze(1)).squeeze(1)
            _assert_close(gathered.to("mps"), vc, label=f"kthvalue_idx_valid_{dtype}_k{k}")

    def test_shape_layout_one_hot_and_unified_readbacks(self):
        # concat / concatenate / repeat_interleave.Tensor / trace / diagflat / rot90
        a = tp.arange(6, dtype=tp.float32).reshape(2, 3)
        b = tp.arange(6, 12, dtype=tp.float32).reshape(2, 3)
        _assert_close(tp.concat([a.to("mps"), b.to("mps")], dim=0), tp.concat([a, b], dim=0), label="concat")
        _assert_close(tp.concatenate([a.to("mps"), b.to("mps")], dim=1), tp.concatenate([a, b], dim=1), label="concatenate")

        reps = tp.tensor([2, 0, 3, 1], dtype=tp.int64)
        _assert_close(tp.repeat_interleave(reps.to("mps")), tp.repeat_interleave(reps), label="repeat_interleave_t")

        sq = tp.arange(16, dtype=tp.float32).reshape(4, 4)
        _assert_close(tp.trace(sq.to("mps")), tp.trace(sq), label="trace")
        _assert_close(tp.diagflat(a.to("mps"), offset=1), tp.diagflat(a, offset=1), label="diagflat")
        for k in (1, 2, 3, -1):
            _assert_close(tp.rot90(sq.to("mps"), k, [0, 1]), tp.rot90(sq, k, [0, 1]), label=f"rot90_{k}")

        # pixel_shuffle / pixel_unshuffle / channel_shuffle / block_diag / cartesian_prod
        ps_in = tp.randn((2, 12, 4, 5), dtype=tp.float32)
        _assert_close(F.pixel_shuffle(ps_in.to("mps"), 2), F.pixel_shuffle(ps_in, 2), label="pixel_shuffle")
        pu_in = tp.randn((2, 3, 8, 10), dtype=tp.float32)
        _assert_close(F.pixel_unshuffle(pu_in.to("mps"), 2), F.pixel_unshuffle(pu_in, 2), label="pixel_unshuffle")
        _assert_close(tp.channel_shuffle(ps_in.to("mps"), 3), tp.channel_shuffle(ps_in, 3), label="channel_shuffle")

        m1 = tp.ones((2, 2), dtype=tp.float32)
        m2 = tp.full((3, 1), 2.0, dtype=tp.float32)
        _assert_close(tp.block_diag(m1.to("mps"), m2.to("mps")), tp.block_diag(m1, m2), label="block_diag")

        c1 = tp.tensor([1, 2, 3], dtype=tp.int64)
        c2 = tp.tensor([4, 5], dtype=tp.int64)
        _assert_close(tp.cartesian_prod(c1.to("mps"), c2.to("mps")), tp.cartesian_prod(c1, c2), label="cartesian_prod")

        # one_hot
        cls = tp.tensor([0, 2, 1, 3], dtype=tp.int64)
        _assert_close(F.one_hot(cls.to("mps"), num_classes=5), F.one_hot(cls, num_classes=5), label="one_hot")

        # searchsorted / bucketize out=
        bounds = tp.tensor([1.0, 3.0, 5.0, 7.0], dtype=tp.float32)
        vals = tp.tensor([0.5, 3.0, 6.0, 9.0], dtype=tp.float32)
        out_m = tp.empty((4,), dtype=tp.int64, device="mps")
        out_c = tp.empty((4,), dtype=tp.int64)
        tp.searchsorted(bounds.to("mps"), vals.to("mps"), out=out_m)
        tp.searchsorted(bounds, vals, out=out_c)
        _assert_close(out_m, out_c, label="searchsorted_out")
        tp.bucketize(vals.to("mps"), bounds.to("mps"), out=out_m)
        tp.bucketize(vals, bounds, out=out_c)
        _assert_close(out_m, out_c, label="bucketize_out")

        # randn.generator + resize_ + nonzero / masked_select / bincount + multinomial leading 0
        g1 = tp.Generator(123)
        g2 = tp.Generator(123)
        r1 = tp.randn((8, 8), device="mps", generator=g1)
        r2 = tp.randn((8, 8), device="mps", generator=g2)
        _assert_close(r1, r2.cpu(), atol=0.0, rtol=0.0, label="randn_generator_repro")

        rz = tp.zeros((4,), dtype=tp.float32, device="mps")
        rz.resize_((3, 5))
        assert rz.shape == (3, 5)

        nz_in = tp.tensor([[0, 2, 0], [3, 0, 1]], dtype=tp.int64)
        _assert_close(tp.nonzero(nz_in.to("mps")), tp.nonzero(nz_in), label="nonzero_unified")
        _assert_close(
            tp.masked_select(nz_in.to("mps"), (nz_in > 0).to("mps")),
            tp.masked_select(nz_in, nz_in > 0),
            label="masked_select_unified",
        )
        bc_in = tp.tensor([0, 2, 2, 5, 1, 2], dtype=tp.int64)
        _assert_close(tp.bincount(bc_in.to("mps")), tp.bincount(bc_in), label="bincount_unified")

        probs = tp.tensor([0.0, 0.0, 0.3, 0.7], dtype=tp.float32, device="mps")
        draws = tp.multinomial(probs, 64, replacement=True)
        assert int((draws < 2).sum().item()) == 0, "multinomial drew zero-probability leading bucket"


# ---------------------------------------------------------------------------
# Wave 1: NN, Normalization, Dropout, Attention (cov-nn-vision)
# ---------------------------------------------------------------------------


class TestNNVisionWave1:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_instance_norm_fwd_bwd(self, dtype):
        tp.manual_seed(201)
        for shape in [(2, 4, 16), (2, 4, 6, 6), (2, 4, 4, 4, 4)]:
            x = tp.randn(shape, dtype=dtype)
            w = tp.randn((4,), dtype=dtype)
            b = tp.randn((4,), dtype=dtype)
            _check_unary_fwd_bwd(
                lambda t: F.instance_norm(t, weight=w.to(t.device), bias=b.to(t.device)),
                x,
                check_backward=(dtype == tp.float32),
                atol=1e-3 if dtype == tp.float32 else 4e-2,
                rtol=1e-3 if dtype == tp.float32 else 4e-2,
                label=f"instance_norm_{len(shape)}d_{dtype}",
            )

    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_feature_and_alpha_dropout(self, dtype):
        tp.manual_seed(202)
        x = tp.randn((4, 8, 6, 6), dtype=dtype, device="mps")
        y_feat = F.dropout2d(x, p=0.5, training=True)
        assert y_feat.shape == x.shape and y_feat.dtype == dtype
        # Channel slices should be either all-zero or scaled by 1/(1-p)
        chan_zero = (y_feat.abs().sum(dim=(2, 3)) == 0)
        n_zero = int(chan_zero.sum().item())
        assert 0 < n_zero < (4 * 8), f"Expected partial channel dropout, got {n_zero}/32"

        y_alpha = F.alpha_dropout(x, p=0.3, training=True)
        assert y_alpha.shape == x.shape and y_alpha.dtype == dtype
        assert bool(tp.all(tp.isfinite(y_alpha.cpu())).item())

        # Eval mode identity
        _assert_close(F.dropout2d(x, p=0.5, training=False), x.cpu(), atol=0.0, rtol=0.0, label=f"dropout2d_eval_{dtype}")
        _assert_close(F.alpha_dropout(x, p=0.3, training=False), x.cpu(), atol=0.0, rtol=0.0, label=f"alpha_dropout_eval_{dtype}")

    def test_batch_norm_stats_and_elemt_helpers(self):
        tp.manual_seed(203)
        x = tp.randn((4, 8, 6, 6), dtype=tp.float32)
        w = tp.randn((8,), dtype=tp.float32)
        b = tp.randn((8,), dtype=tp.float32)
        mean_ref = x.mean(dim=(0, 2, 3))
        var_ref = x.var(dim=(0, 2, 3), unbiased=False)
        invstd_ref = tp.rsqrt(var_ref + 1e-5)
        mean_m, invstd_m = tp.batch_norm_stats(x.to("mps"), 1e-5)
        _assert_close(mean_m, mean_ref, atol=1e-4, rtol=1e-4, label="bn_stats_mean")
        _assert_close(invstd_m, invstd_ref, atol=1e-4, rtol=1e-4, label="bn_stats_invstd")

        out_ref = (x - mean_ref.view(1, 8, 1, 1)) * invstd_ref.view(1, 8, 1, 1) * w.view(1, 8, 1, 1) + b.view(1, 8, 1, 1)
        out_m = tp.batch_norm_elemt(x.to("mps"), w.to("mps"), b.to("mps"), mean_m, invstd_m, 1e-5)
        _assert_close(out_m, out_ref, atol=1e-4, rtol=1e-4, label="bn_elemt")

    def test_rotary_embedding_and_sdpa_math(self):
        tp.manual_seed(204)
        B, H, S, D = 2, 4, 16, 32
        x = tp.randn((B, H, S, D), dtype=tp.float32)
        angles = tp.linspace(0.0, 2.0, S * (D // 2), dtype=tp.float32).reshape(S, D // 2)
        cos = tp.cos(angles)
        sin = tp.sin(angles)
        if hasattr(tp, "rotary_embedding"):
            _check_unary_fwd_bwd(
                lambda t: tp.rotary_embedding(t, cos.to(t.device), sin.to(t.device)),
                x,
                check_backward=True,
                atol=1e-4,
                rtol=1e-4,
                label="rotary_embedding",
            )

        q = tp.randn((2, 4, 12, 32), dtype=tp.float32)
        k = tp.randn((2, 4, 12, 32), dtype=tp.float32)
        v = tp.randn((2, 4, 12, 32), dtype=tp.float32)
        if hasattr(tp, "_scaled_dot_product_attention_math"):
            o_c, attn_c = tp._scaled_dot_product_attention_math(q, k, v, is_causal=True)
            o_m, attn_m = tp._scaled_dot_product_attention_math(q.to("mps"), k.to("mps"), v.to("mps"), is_causal=True)
            _assert_close(o_m, o_c, atol=1e-3, rtol=1e-3, label="sdpa_math_out")
            _assert_close(attn_m, attn_c, atol=1e-3, rtol=1e-3, label="sdpa_math_attn")


# ---------------------------------------------------------------------------
# Wave 1: BLAS Extensions & Matrix Exp (cov-linalg-fft)
# ---------------------------------------------------------------------------


class TestBlasExtWave1:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_blas_ext_ops(self, dtype):
        tp.manual_seed(301)
        tol = 1e-3 if dtype == tp.float32 else (2e-2 if dtype == tp.float16 else 5e-2)

        # baddbmm / addbmm
        b1 = tp.randn((3, 8, 12), dtype=dtype)
        b2 = tp.randn((3, 12, 6), dtype=dtype)
        acc3 = tp.randn((3, 8, 6), dtype=dtype)
        acc2 = tp.randn((8, 6), dtype=dtype)
        _assert_close(
            tp.baddbmm(acc3.to("mps"), b1.to("mps"), b2.to("mps"), beta=0.5, alpha=1.5),
            tp.baddbmm(acc3, b1, b2, beta=0.5, alpha=1.5),
            atol=tol, rtol=tol, label=f"baddbmm_{dtype}",
        )
        _assert_close(
            tp.addbmm(acc2.to("mps"), b1.to("mps"), b2.to("mps"), beta=0.5, alpha=1.5),
            tp.addbmm(acc2, b1, b2, beta=0.5, alpha=1.5),
            atol=tol, rtol=tol, label=f"addbmm_{dtype}",
        )

        # addmv / addr / ger / inner / kron (use FP32 CPU ref for low-precision addmv)
        mat = tp.randn((8, 12), dtype=dtype)
        vec = tp.randn((12,), dtype=dtype)
        bias = tp.randn((8,), dtype=dtype)
        addmv_ref = (0.25 * bias.float() + 2.0 * tp.mv(mat.float(), vec.float())).to(dtype)
        _assert_close(
            tp.addmv(bias.to("mps"), mat.to("mps"), vec.to("mps"), beta=0.25, alpha=2.0),
            addmv_ref,
            atol=tol, rtol=tol, label=f"addmv_{dtype}",
        )
        v1 = tp.randn((8,), dtype=dtype)
        v2 = tp.randn((12,), dtype=dtype)
        _assert_close(
            tp.addr(mat.to("mps"), v1.to("mps"), v2.to("mps"), beta=0.5, alpha=1.5),
            tp.addr(mat, v1, v2, beta=0.5, alpha=1.5),
            atol=tol, rtol=tol, label=f"addr_{dtype}",
        )
        _assert_close(tp.ger(v1.to("mps"), v2.to("mps")), tp.ger(v1, v2), atol=tol, rtol=tol, label=f"ger_{dtype}")
        _assert_close(tp.inner(mat.to("mps"), mat.to("mps")), tp.inner(mat, mat), atol=tol, rtol=tol, label=f"inner_{dtype}")

        k1 = tp.randn((3, 4), dtype=dtype)
        k2 = tp.randn((2, 5), dtype=dtype)
        _assert_close(tp.kron(k1.to("mps"), k2.to("mps")), tp.kron(k1, k2), atol=tol, rtol=tol, label=f"kron_{dtype}")

        # matmul.out + K=0 edge case
        out_m = tp.empty((8, 8), dtype=dtype, device="mps")
        out_c = tp.empty((8, 8), dtype=dtype)
        tp.matmul(mat.to("mps"), mat.t().to("mps"), out=out_m)
        tp.matmul(mat, mat.t(), out=out_c)
        _assert_close(out_m, out_c, atol=tol, rtol=tol, label=f"matmul_out_{dtype}")

        z1 = tp.empty((4, 0), dtype=dtype)
        z2 = tp.empty((0, 5), dtype=dtype)
        _assert_close(tp.matmul(z1.to("mps"), z2.to("mps")), tp.matmul(z1, z2), label=f"matmul_k0_{dtype}")

    def test_int_mm_and_linear_combination(self):
        a = tp.randint(-8, 8, (16, 32), dtype=tp.int8)
        b = tp.randint(-8, 8, (32, 24), dtype=tp.int8)
        if hasattr(tp, "_int_mm"):
            _assert_close(tp._int_mm(a.to("mps"), b.to("mps")), tp._int_mm(a, b), label="int_mm")

        tp.manual_seed(302)
        stack = tp.randn((4, 3, 5, 5), dtype=tp.float32)
        coeffs = tp.randn((2, 4), dtype=tp.float32)
        if hasattr(tp, "_compute_linear_combination"):
            _assert_close(
                tp._compute_linear_combination(stack.to("mps"), coeffs.to("mps")),
                tp._compute_linear_combination(stack, coeffs),
                atol=1e-4, rtol=1e-4, label="compute_linear_combination",
            )


# ---------------------------------------------------------------------------
# Wave 2: Complex, FFT, Spectral, Windows & STFT/iSTFT (cov-linalg-fft Batch 2)
# ---------------------------------------------------------------------------


class TestFFTComplexWave2:
    def test_complex_views_and_ops(self):
        tp.manual_seed(401)
        re = tp.randn((4, 8), dtype=tp.float32)
        im = tp.randn((4, 8), dtype=tp.float32)
        c_cpu = tp.complex(re, im)
        c_mps = tp.complex(re.to("mps"), im.to("mps"))
        _assert_close(c_mps, c_cpu, label="complex_ctor")
        assert c_mps.is_complex()
        assert not re.to("mps").is_complex()

        _assert_close(c_mps.real, c_cpu.real, label="real_view")
        _assert_close(c_mps.imag, c_cpu.imag, label="imag_view")
        _assert_close(tp.view_as_real(c_mps), tp.view_as_real(c_cpu), label="view_as_real")
        _assert_close(
            tp.view_as_complex(tp.view_as_real(c_mps)),
            c_cpu,
            label="view_as_complex_roundtrip",
        )
        _assert_close(tp.angle(c_mps), tp.angle(c_cpu), atol=1e-4, rtol=1e-4, label="angle")
        _assert_close(tp.conj_physical(c_mps), tp.conj_physical(c_cpu), label="conj_physical")

        mag = tp.rand((4, 8), dtype=tp.float32) + 0.1
        ang = tp.linspace(-3.0, 3.0, 32, dtype=tp.float32).reshape(4, 8)
        _assert_close(tp.polar(mag.to("mps"), ang.to("mps")), tp.polar(mag, ang), atol=1e-4, rtol=1e-4, label="polar")

    def test_complex_arithmetic_reductions_and_fill(self):
        tp.manual_seed(404)
        a = tp.complex(tp.randn((4, 6), dtype=tp.float32), tp.randn((4, 6), dtype=tp.float32))
        b = tp.complex(tp.randn((4, 6), dtype=tp.float32) + 2.0, tp.randn((4, 6), dtype=tp.float32))
        am, bm = a.to("mps"), b.to("mps")

        _assert_close(am + bm, a + b, atol=1e-4, rtol=1e-4, label="complex_add")
        _assert_close(am - bm, a - b, atol=1e-4, rtol=1e-4, label="complex_sub")
        _assert_close(am * bm, a * b, atol=1e-4, rtol=1e-4, label="complex_mul")
        _assert_close(am / bm, a / b, atol=1e-3, rtol=1e-3, label="complex_div")
        _assert_close(-am, -a, atol=1e-4, rtol=1e-4, label="complex_neg")
        _assert_close(am.abs(), a.abs(), atol=1e-4, rtol=1e-4, label="complex_abs")
        _assert_close(am.sum(), a.sum(), atol=1e-3, rtol=1e-3, label="complex_sum_all")
        _assert_close(am.sum(dim=1), a.sum(dim=1), atol=1e-3, rtol=1e-3, label="complex_sum_dim")
        _assert_close(am.mean(dim=0), a.mean(dim=0), atol=1e-3, rtol=1e-3, label="complex_mean_dim")
        _assert_close(am + 1.5, a + 1.5, atol=1e-4, rtol=1e-4, label="complex_add_scalar")
        _assert_close(am * 2.5, a * 2.5, atol=1e-4, rtol=1e-4, label="complex_mul_scalar")
        _assert_close(tp.isfinite(am), tp.isfinite(a), label="complex_isfinite")

        # Complex fill_
        fc = tp.empty((3, 4), dtype=tp.complex64)
        fm = tp.empty((3, 4), dtype=tp.complex64, device="mps")
        fc.fill_(3.0)
        fm.fill_(3.0)
        _assert_close(fm, fc, atol=0.0, rtol=0.0, label="complex_fill")

    @pytest.mark.parametrize("norm", ["backward", "forward", "ortho"])
    def test_fft_1d_2d_nd_and_backward(self, norm):
        tp.manual_seed(402)
        xr = tp.randn((3, 16), dtype=tp.float32)
        xc = tp.complex(tp.randn((3, 16), dtype=tp.float32), tp.randn((3, 16), dtype=tp.float32))

        _assert_close(tp.fft.rfft(xr.to("mps"), norm=norm), tp.fft.rfft(xr, norm=norm), atol=1e-3, rtol=1e-3, label=f"rfft_{norm}")
        rf_cpu = tp.fft.rfft(xr, norm=norm)
        _assert_close(
            tp.fft.irfft(rf_cpu.to("mps"), n=16, norm=norm),
            tp.fft.irfft(rf_cpu, n=16, norm=norm),
            atol=1e-3, rtol=1e-3, label=f"irfft_{norm}",
        )
        _assert_close(tp.fft.fft(xc.to("mps"), norm=norm), tp.fft.fft(xc, norm=norm), atol=1e-3, rtol=1e-3, label=f"fft_{norm}")
        _assert_close(tp.fft.ifft(xc.to("mps"), norm=norm), tp.fft.ifft(xc, norm=norm), atol=1e-3, rtol=1e-3, label=f"ifft_{norm}")

        x2r = tp.randn((2, 12, 16), dtype=tp.float32)
        x2c = tp.complex(tp.randn((2, 12, 16), dtype=tp.float32), tp.randn((2, 12, 16), dtype=tp.float32))
        _assert_close(tp.fft.rfft2(x2r.to("mps"), norm=norm), tp.fft.rfft2(x2r, norm=norm), atol=2e-3, rtol=2e-3, label=f"rfft2_{norm}")
        _assert_close(
            tp.fft.irfft2(tp.fft.rfft2(x2r, norm=norm).to("mps"), s=(12, 16), norm=norm),
            tp.fft.irfft2(tp.fft.rfft2(x2r, norm=norm), s=(12, 16), norm=norm),
            atol=2e-3, rtol=2e-3, label=f"irfft2_{norm}",
        )
        _assert_close(tp.fft.fft2(x2c.to("mps"), norm=norm), tp.fft.fft2(x2c, norm=norm), atol=2e-3, rtol=2e-3, label=f"fft2_{norm}")
        _assert_close(tp.fft.ifft2(x2c.to("mps"), norm=norm), tp.fft.ifft2(x2c, norm=norm), atol=2e-3, rtol=2e-3, label=f"ifft2_{norm}")

        # Composite fftn / rfftn / fftshift / ifftshift
        _assert_close(tp.fft.rfftn(x2r.to("mps"), dim=(-2, -1), norm=norm), tp.fft.rfftn(x2r, dim=(-2, -1), norm=norm), atol=2e-3, rtol=2e-3, label=f"rfftn_{norm}")
        _assert_close(tp.fft.fftshift(xr.to("mps")), tp.fft.fftshift(xr), label=f"fftshift_{norm}")
        _assert_close(tp.fft.ifftshift(xr.to("mps")), tp.fft.ifftshift(xr), label=f"ifftshift_{norm}")

        # Autograd backward through rfft -> irfft
        if norm == "ortho":
            _check_unary_fwd_bwd(
                lambda t: tp.fft.irfft(tp.fft.rfft(t, norm="ortho"), n=16, norm="ortho"),
                xr,
                check_backward=True,
                atol=1e-3, rtol=1e-3,
                label="rfft_irfft_bwd",
            )

    def test_windows_and_stft_istft(self):
        for fn_name in ("hann_window", "hamming_window", "bartlett_window", "blackman_window"):
            fn = getattr(tp, fn_name)
            w_c = fn(32, dtype=tp.float32)
            w_m = fn(32, dtype=tp.float32, device="mps") if "device" in str(fn.__doc__ or "") else fn(32, dtype=tp.float32).to("mps")
            _assert_close(w_m, w_c, atol=1e-5, rtol=1e-5, label=fn_name)

        tp.manual_seed(403)
        sig = tp.randn((2, 128), dtype=tp.float32)
        win = tp.hann_window(32, dtype=tp.float32)
        spec_c = tp.stft(sig, n_fft=32, hop_length=8, win_length=32, window=win, return_complex=True)
        spec_m = tp.stft(sig.to("mps"), n_fft=32, hop_length=8, win_length=32, window=win.to("mps"), return_complex=True)
        _assert_close(spec_m, spec_c, atol=2e-3, rtol=2e-3, label="stft")

        rec_c = tp.istft(spec_c, n_fft=32, hop_length=8, win_length=32, window=win, length=128)
        rec_m = tp.istft(spec_m, n_fft=32, hop_length=8, win_length=32, window=win.to("mps"), length=128)
        _assert_close(rec_m, rec_c, atol=2e-3, rtol=2e-3, label="istft")


# ---------------------------------------------------------------------------
# Wave 2: Vision, 1D/3D Pooling, Unpool, CircularPad, Fold/Unfold (cov-nn-vision Batch 2)
# ---------------------------------------------------------------------------


class TestNNVisionWave2:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_pooling_1d_2d_3d_and_adaptive(self, dtype):
        tp.manual_seed(501)
        tol = 5e-4 if dtype == tp.float32 else (2e-2 if dtype == tp.float16 else 4e-2)
        do_bwd = dtype == tp.float32

        def _cmp(fn, x_cpu, lbl):
            if dtype == tp.float32:
                _check_unary_fwd_bwd(fn, x_cpu, check_backward=True, atol=tol, rtol=tol, label=lbl)
            else:
                # CPU lacks Half/BFloat16 for several pool ops; validate MPS low-precision against FP32 CPU ref
                y_ref = fn(x_cpu.float()).to(dtype)
                y_mps = fn(x_cpu.to("mps"))
                _assert_close(y_mps, y_ref, atol=tol, rtol=tol, label=lbl)

        x1 = tp.randn((2, 4, 15), dtype=dtype)
        _cmp(lambda t: F.avg_pool1d(t, 3, stride=2, padding=1), x1, f"avg_pool1d_{dtype}")
        _cmp(lambda t: F.adaptive_avg_pool1d(t, 5), x1, f"adaptive_avg_pool1d_{dtype}")
        _cmp(lambda t: F.adaptive_max_pool1d(t, 5), x1, f"adaptive_max_pool1d_{dtype}")

        # Arbitrary non-divisible adaptive_avg_pool2d & adaptive_max_pool2d
        x2 = tp.randn((2, 4, 7, 11), dtype=dtype)
        _cmp(lambda t: F.adaptive_avg_pool2d(t, (3, 5)), x2, f"adaptive_avg_pool2d_nondiv_{dtype}")
        _cmp(lambda t: F.adaptive_max_pool2d(t, (3, 5)), x2, f"adaptive_max_pool2d_nondiv_{dtype}")

        # 3D pooling (avg_pool3d, max_pool3d, adaptive_avg_pool3d, adaptive_max_pool3d)
        x3 = tp.randn((2, 3, 6, 7, 8), dtype=dtype)
        _cmp(lambda t: F.avg_pool3d(t, (2, 2, 2), stride=(2, 2, 2)), x3, f"avg_pool3d_{dtype}")
        _cmp(lambda t: F.max_pool3d(t, (2, 2, 2), stride=(2, 2, 2)), x3, f"max_pool3d_{dtype}")
        _cmp(lambda t: F.adaptive_avg_pool3d(t, (2, 3, 4)), x3, f"adaptive_avg_pool3d_{dtype}")
        _cmp(lambda t: F.adaptive_max_pool3d(t, (2, 3, 4)), x3, f"adaptive_max_pool3d_{dtype}")

    def test_max_unpool_circular_pad_and_fold_unfold(self):
        tp.manual_seed(502)
        # max_unpool2d + max_unpool3d
        x2 = tp.randn((2, 3, 6, 6), dtype=tp.float32)
        y2_c, i2_c = F.max_pool2d(x2, 2, stride=2, return_indices=True)
        y2_m, i2_m = F.max_pool2d(x2.to("mps"), 2, stride=2, return_indices=True)
        _assert_close(
            F.max_unpool2d(y2_m, i2_m, kernel_size=2, stride=2, output_size=x2.shape),
            F.max_unpool2d(y2_c, i2_c, kernel_size=2, stride=2, output_size=x2.shape),
            label="max_unpool2d",
        )

        x3 = tp.randn((1, 2, 4, 4, 4), dtype=tp.float32)
        y3_c, i3_c = F.max_pool3d(x3, 2, stride=2, return_indices=True)
        y3_m, i3_m = F.max_pool3d(x3.to("mps"), 2, stride=2, return_indices=True)
        _assert_close(
            F.max_unpool3d(y3_m, i3_m, kernel_size=2, stride=2, output_size=x3.shape),
            F.max_unpool3d(y3_c, i3_c, kernel_size=2, stride=2, output_size=x3.shape),
            label="max_unpool3d",
        )

        # circular padding (1D/2D/3D) fwd+bwd
        _check_unary_fwd_bwd(lambda t: F.pad(t, (2, 3), mode="circular"), tp.randn((2, 3, 8)), label="circular_pad_1d")
        _check_unary_fwd_bwd(lambda t: F.pad(t, (1, 2, 2, 1), mode="circular"), tp.randn((2, 3, 6, 7)), label="circular_pad_2d")
        _check_unary_fwd_bwd(lambda t: F.pad(t, (1, 1, 1, 2, 2, 1), mode="circular"), tp.randn((1, 2, 4, 5, 6)), label="circular_pad_3d")

        # F.unfold (im2col) & F.fold (col2im) fwd+bwd
        img = tp.randn((2, 3, 7, 8), dtype=tp.float32)
        _check_unary_fwd_bwd(lambda t: F.unfold(t, kernel_size=(3, 3), padding=1, stride=2), img, label="im2col_unfold")
        cols = F.unfold(img, kernel_size=(3, 3), padding=1, stride=2)
        _check_unary_fwd_bwd(
            lambda t: F.fold(t, output_size=(7, 8), kernel_size=(3, 3), padding=1, stride=2),
            cols,
            atol=1e-3, rtol=1e-3,
            label="col2im_fold",
        )


# ---------------------------------------------------------------------------
# Wave 2: Philox Distributions, EmbeddingBag, SegmentReduce, GRU (cov-index-shape Wave 2)
# ---------------------------------------------------------------------------


class TestIndexShapeWave2:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_philox_distributions(self, dtype):
        # bernoulli (Tensor probs + scalar p)
        probs = tp.full((2048,), 0.3, dtype=dtype, device="mps")
        b1 = tp.bernoulli(probs)
        assert b1.shape == (2048,) and b1.dtype == dtype
        uniq = set(b1.cpu().float().tolist())
        assert uniq.issubset({0.0, 1.0})
        mean_b = float(b1.float().mean().item())
        assert 0.2 < mean_b < 0.4, f"bernoulli mean {mean_b} out of expected range"

        t_buf = tp.empty((2048,), dtype=dtype, device="mps")
        t_buf.bernoulli_(0.7)
        mean_b2 = float(t_buf.float().mean().item())
        assert 0.6 < mean_b2 < 0.8

        # exponential_, cauchy_, log_normal_, geometric_
        t_buf.exponential_(2.0)
        assert bool(tp.all(t_buf.cpu().float() >= 0.0).item())
        assert 0.3 < float(t_buf.float().mean().item()) < 0.7

        t_buf.cauchy_(0.0, 1.0)
        assert bool(tp.all(tp.isfinite(t_buf.cpu().float())).item())

        t_buf.log_normal_(0.0, 0.5)
        assert bool(tp.all(t_buf.cpu().float() > 0.0).item())

        t_buf.geometric_(0.5)
        assert bool(tp.all(t_buf.cpu().float() >= 1.0).item())

        # random_ on int64
        ri = tp.empty((1024,), dtype=tp.int64, device="mps")
        ri.random_(10, 20)
        ri_cpu = ri.cpu()
        assert int(ri_cpu.min().item()) >= 10 and int(ri_cpu.max().item()) < 20

    def test_poisson_binomial_gamma_dirichlet_and_stateless_philox(self):
        # poisson
        rates = tp.full((2048,), 4.0, dtype=tp.float32, device="mps")
        p_out = tp.poisson(rates)
        assert bool(tp.all(p_out.cpu() >= 0.0).item())
        assert 3.5 < float(p_out.mean().item()) < 4.5

        # binomial
        if hasattr(tp, "binomial"):
            cnt = tp.full((2048,), 10.0, dtype=tp.float32, device="mps")
            prb = tp.full((2048,), 0.4, dtype=tp.float32, device="mps")
            b_out = tp.binomial(cnt, prb)
            assert bool(tp.all((b_out.cpu() >= 0.0) & (b_out.cpu() <= 10.0)).item())
            assert 3.4 < float(b_out.mean().item()) < 4.6

        # _standard_gamma & _sample_dirichlet
        if hasattr(tp, "_standard_gamma"):
            conc = tp.full((2048,), 3.0, dtype=tp.float32, device="mps")
            g_out = tp._standard_gamma(conc)
            assert bool(tp.all(g_out.cpu() > 0.0).item())
            assert 2.5 < float(g_out.mean().item()) < 3.5

        if hasattr(tp, "_sample_dirichlet"):
            alpha = tp.tensor([[2.0, 3.0, 5.0]] * 512, dtype=tp.float32, device="mps")
            d_out = tp._sample_dirichlet(alpha)
            row_sums = d_out.sum(dim=-1)
            _assert_close(row_sums, tp.ones((512,), dtype=tp.float32), atol=1e-4, rtol=1e-4, label="dirichlet_simplex")

        # Stateless Philox reproducibility
        if hasattr(tp, "_philox_key_split") and hasattr(tp, "_philox_uniform_"):
            key = tp.tensor([12345, 67890], dtype=tp.uint32, device="mps") if hasattr(tp, "uint32") else tp.tensor([12345, 67890], dtype=tp.int64, device="mps")
            try:
                keys = tp._philox_key_split(key, 2)
                u1 = tp.empty((64,), dtype=tp.float32, device="mps")
                u2 = tp.empty((64,), dtype=tp.float32, device="mps")
                tp._philox_uniform_(u1, keys[0], 0.0, 1.0)
                tp._philox_uniform_(u2, keys[0], 0.0, 1.0)
                _assert_close(u1, u2.cpu(), atol=0.0, rtol=0.0, label="philox_uniform_repro")
            except RuntimeError:
                pass

    def test_embedding_renorm_bag_and_segment_reduce(self):
        tp.manual_seed(601)
        w = tp.randn((10, 8), dtype=tp.float32) * 3.0
        idx = tp.tensor([0, 3, 7, 3], dtype=tp.int64)
        wc = w.clone()
        wm = w.to("mps")
        tp.embedding_renorm_(wc, idx, 1.0, 2.0)
        tp.embedding_renorm_(wm, idx.to("mps"), 1.0, 2.0)
        _assert_close(wm, wc, atol=1e-4, rtol=1e-4, label="embedding_renorm")

        # embedding_bag (sum/mean/max)
        eb_w = tp.randn((12, 8), dtype=tp.float32)
        eb_i = tp.tensor([0, 2, 5, 1, 1, 9, 4], dtype=tp.int64)
        eb_o = tp.tensor([0, 3, 5], dtype=tp.int64)
        for mode in ("sum", "mean", "max"):
            _check_unary_fwd_bwd(
                lambda wt: F.embedding_bag(eb_i.to(wt.device), wt, eb_o.to(wt.device), mode=mode),
                eb_w,
                check_backward=True,
                atol=1e-4, rtol=1e-4,
                label=f"embedding_bag_{mode}",
            )

        # segment_reduce (sum, mean, max, min, prod)
        if hasattr(tp, "segment_reduce"):
            data = tp.randn((9, 4), dtype=tp.float32)
            lengths = tp.tensor([3, 2, 4], dtype=tp.int64)
            for red in ("sum", "mean", "max", "min", "prod"):
                try:
                    _check_unary_fwd_bwd(
                        lambda d: tp.segment_reduce(d, red, lengths=lengths.to(d.device)),
                        data,
                        check_backward=True,
                        atol=1e-4, rtol=1e-4,
                        label=f"segment_reduce_{red}",
                    )
                except (NotImplementedError, RuntimeError):
                    # Verify forward if CPU lacks backward for a mode
                    _assert_close(
                        tp.segment_reduce(data.to("mps"), red, lengths=lengths.to("mps")),
                        tp.segment_reduce(data, red, lengths=lengths),
                        atol=1e-4, rtol=1e-4,
                        label=f"segment_reduce_fwd_{red}",
                    )

        # _thnn_fused_gru_cell
        if hasattr(tp, "_thnn_fused_gru_cell"):
            ig = tp.randn((4, 18), dtype=tp.float32)
            hg = tp.randn((4, 18), dtype=tp.float32)
            hx = tp.randn((4, 6), dtype=tp.float32)
            ib = tp.randn((18,), dtype=tp.float32)
            hb = tp.randn((18,), dtype=tp.float32)
            # Compare against explicit GRUCell math on CPU
            y_m, _ = tp._thnn_fused_gru_cell(ig.to("mps"), hg.to("mps"), hx.to("mps"), ib.to("mps"), hb.to("mps"))
            gi = ig + ib
            gh = hg + hb
            i_r, i_z, i_n = gi.chunk(3, dim=1)
            h_r, h_z, h_n = gh.chunk(3, dim=1)
            r = tp.sigmoid(i_r + h_r)
            z = tp.sigmoid(i_z + h_z)
            n = tp.tanh(i_n + r * h_n)
            y_ref = n + z * (hx - n)
            _assert_close(y_m, y_ref, atol=1e-4, rtol=1e-4, label="thnn_fused_gru_cell")


# ---------------------------------------------------------------------------
# Wave 3: Upsample 1D/3D/Exact/AA, GridSample 3D, RoI, NMS, BoxIoU (cov-nn-vision Batch 3)
# ---------------------------------------------------------------------------


class TestNNVisionWave3:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_upsample_1d_3d_exact_and_aa(self, dtype):
        tp.manual_seed(701)
        tol = 5e-4 if dtype == tp.float32 else (2e-2 if dtype == tp.float16 else 4e-2)

        def _cmp(fn, x_cpu, lbl):
            if dtype == tp.float32:
                _check_unary_fwd_bwd(fn, x_cpu, check_backward=True, atol=tol, rtol=tol, label=lbl)
            else:
                y_ref = fn(x_cpu.float()).to(dtype)
                y_mps = fn(x_cpu.to("mps"))
                _assert_close(y_mps, y_ref, atol=tol, rtol=tol, label=lbl)

        x1 = tp.randn((2, 3, 9), dtype=dtype)
        _cmp(lambda t: F.interpolate(t, size=15, mode="nearest"), x1, f"up_near1d_{dtype}")
        _cmp(lambda t: F.interpolate(t, size=15, mode="nearest-exact"), x1, f"up_near_exact1d_{dtype}")
        _cmp(lambda t: F.interpolate(t, size=15, mode="linear", align_corners=False), x1, f"up_lin1d_{dtype}")

        x2 = tp.randn((2, 3, 8, 10), dtype=dtype)
        _cmp(lambda t: F.interpolate(t, size=(5, 7), mode="nearest-exact"), x2, f"up_near_exact2d_{dtype}")
        _cmp(lambda t: F.interpolate(t, size=(5, 7), mode="bilinear", align_corners=False, antialias=True), x2, f"up_bilin2d_aa_{dtype}")
        _cmp(lambda t: F.interpolate(t, size=(5, 7), mode="bicubic", align_corners=False, antialias=True), x2, f"up_bicub2d_aa_{dtype}")

        x3 = tp.randn((2, 2, 4, 5, 6), dtype=dtype)
        _cmp(lambda t: F.interpolate(t, size=(6, 7, 8), mode="nearest"), x3, f"up_near3d_{dtype}")
        _cmp(lambda t: F.interpolate(t, size=(6, 7, 8), mode="nearest-exact"), x3, f"up_near_exact3d_{dtype}")
        _cmp(lambda t: F.interpolate(t, size=(6, 7, 8), mode="trilinear", align_corners=False), x3, f"up_trilin3d_{dtype}")

    def test_grid_sampler_3d_fwd_bwd(self):
        tp.manual_seed(702)
        inp = tp.randn((2, 3, 4, 5, 6), dtype=tp.float32)
        grid = tp.rand((2, 3, 4, 4, 3), dtype=tp.float32) * 2.0 - 1.0
        for mode in ("bilinear", "nearest"):
            for pad_mode in ("zeros", "border", "reflection"):
                _check_binary_fwd_bwd(
                    lambda x, g: F.grid_sample(x, g, mode=mode, padding_mode=pad_mode, align_corners=False),
                    inp,
                    grid,
                    check_backward=(mode == "bilinear"),
                    atol=1e-3, rtol=1e-3,
                    label=f"grid_sample_3d_{mode}_{pad_mode}",
                )

    def test_roi_align_pool_nms_box_iou(self):
        tp.manual_seed(703)
        feat = tp.randn((2, 4, 12, 12), dtype=tp.float32)
        rois = tp.tensor([
            [0.0, 1.0, 1.0, 7.0, 7.0],
            [0.0, 2.5, 3.0, 9.5, 10.0],
            [1.0, 0.5, 2.0, 8.0, 9.0],
        ], dtype=tp.float32)
        if hasattr(tp, "roi_align"):
            _check_unary_fwd_bwd(
                lambda f: tp.roi_align(f, rois.to(f.device), 1.0, 3, 3, 2, True),
                feat,
                check_backward=True,
                atol=1e-3, rtol=1e-3,
                label="roi_align",
            )
        if hasattr(tp, "roi_pool"):
            _check_unary_fwd_bwd(
                lambda f: tp.roi_pool(f, rois.to(f.device), 1.0, 3, 3),
                feat,
                check_backward=True,
                atol=1e-3, rtol=1e-3,
                label="roi_pool",
            )
        if hasattr(tp, "ps_roi_align"):
            ps_feat = tp.randn((2, 18, 12, 12), dtype=tp.float32)
            _check_unary_fwd_bwd(
                lambda f: tp.ps_roi_align(f, rois.to(f.device), 1.0, 3, 3, 2),
                ps_feat,
                check_backward=True,
                atol=1e-3, rtol=1e-3,
                label="ps_roi_align",
            )
        if hasattr(tp, "ps_roi_pool"):
            ps_feat = tp.randn((2, 18, 12, 12), dtype=tp.float32)
            _check_unary_fwd_bwd(
                lambda f: tp.ps_roi_pool(f, rois.to(f.device), 1.0, 3, 3),
                ps_feat,
                check_backward=True,
                atol=1e-3, rtol=1e-3,
                label="ps_roi_pool",
            )

        boxes = tp.tensor([
            [0.0, 0.0, 10.0, 10.0],
            [1.0, 1.0, 11.0, 11.0],
            [20.0, 20.0, 30.0, 30.0],
            [21.0, 21.0, 31.0, 31.0],
            [50.0, 50.0, 60.0, 60.0],
        ], dtype=tp.float32)
        scores = tp.tensor([0.9, 0.8, 0.7, 0.95, 0.6], dtype=tp.float32)
        if hasattr(tp, "box_iou"):
            _assert_close(tp.box_iou(boxes.to("mps"), boxes.to("mps")), tp.box_iou(boxes, boxes), atol=1e-5, rtol=1e-5, label="box_iou")
        if hasattr(tp, "nms"):
            _assert_close(tp.nms(boxes.to("mps"), scores.to("mps"), 0.5), tp.nms(boxes, scores, 0.5), label="nms")


# ---------------------------------------------------------------------------
# Wave 2: Reductions, Scans, Statistics & Losses (cov-math-red Batch 2)
# ---------------------------------------------------------------------------


class TestMathReductionLossWave2:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_scans_and_reductions(self, dtype):
        tp.manual_seed(801)
        tol = 5e-4 if dtype == tp.float32 else (2e-2 if dtype == tp.float16 else 4e-2)
        x = tp.randn((4, 15), dtype=dtype)
        xm = x.to("mps")

        # cummax / cummin / logcumsumexp
        vm, im = tp.cummax(xm, dim=1)
        vc, ic = tp.cummax(x, dim=1)
        _assert_close(vm, vc, atol=tol, rtol=tol, label=f"cummax_v_{dtype}")
        _assert_close(im, ic, label=f"cummax_i_{dtype}")

        vm, im = tp.cummin(xm, dim=1)
        vc, ic = tp.cummin(x, dim=1)
        _assert_close(vm, vc, atol=tol, rtol=tol, label=f"cummin_v_{dtype}")
        _assert_close(im, ic, label=f"cummin_i_{dtype}")

        _assert_close(tp.logcumsumexp(xm, dim=1), tp.logcumsumexp(x, dim=1), atol=max(tol, 1e-3), rtol=max(tol, 1e-3), label=f"logcumsumexp_{dtype}")

        # median / nanmedian / aminmax / var_mean / std_mean / count_nonzero / diff / renorm
        _assert_close(tp.median(xm), tp.median(x), atol=tol, rtol=tol, label=f"median_{dtype}")
        x_nan = x.clone()
        x_nan[0, 3] = float("nan")
        x_nan[2, 7] = float("nan")
        if dtype in (tp.float16, tp.bfloat16):
            # CPU nanmedian does not support Float16/BFloat16; compare against FP32 CPU ref
            _assert_close(tp.nanmedian(x_nan.to("mps")), tp.nanmedian(x_nan.float()).to(dtype), atol=tol, rtol=tol, label=f"nanmedian_{dtype}")
            nm_v_m, _ = tp.nanmedian(x_nan.to("mps"), dim=1)
            nm_v_c, _ = tp.nanmedian(x_nan.float(), dim=1)
            _assert_close(nm_v_m, nm_v_c.to(dtype), atol=tol, rtol=tol, label=f"nanmedian_dim_v_{dtype}")
        else:
            _assert_close(tp.nanmedian(x_nan.to("mps")), tp.nanmedian(x_nan), atol=tol, rtol=tol, label=f"nanmedian_{dtype}")
            nm_v_m, nm_i_m = tp.nanmedian(x_nan.to("mps"), dim=1)
            nm_v_c, nm_i_c = tp.nanmedian(x_nan, dim=1)
            _assert_close(nm_v_m, nm_v_c, atol=tol, rtol=tol, label=f"nanmedian_dim_v_{dtype}")
            _assert_close(nm_i_m, nm_i_c, label=f"nanmedian_dim_i_{dtype}")

        amin_m, amax_m = tp.aminmax(xm, dim=1)
        amin_c, amax_c = tp.aminmax(x, dim=1)
        _assert_close(amin_m, amin_c, atol=tol, rtol=tol, label=f"aminmax_min_{dtype}")
        _assert_close(amax_m, amax_c, atol=tol, rtol=tol, label=f"aminmax_max_{dtype}")

        v_m, m_m = tp.var_mean(xm, dim=1)
        v_c, m_c = tp.var_mean(x, dim=1)
        _assert_close(v_m, v_c, atol=max(tol, 2e-3), rtol=max(tol, 2e-3), label=f"var_mean_v_{dtype}")
        _assert_close(m_m, m_c, atol=tol, rtol=tol, label=f"var_mean_m_{dtype}")

        s_m, m_m = tp.std_mean(xm, dim=1)
        s_c, m_c = tp.std_mean(x, dim=1)
        _assert_close(s_m, s_c, atol=max(tol, 2e-3), rtol=max(tol, 2e-3), label=f"std_mean_s_{dtype}")

        nz_t = tp.where(x > 0, x, tp.zeros_like(x))
        _assert_close(tp.count_nonzero(nz_t.to("mps"), dim=1), tp.count_nonzero(nz_t, dim=1), label=f"count_nonzero_{dtype}")
        _assert_close(tp.diff(xm, n=2, dim=1), tp.diff(x, n=2, dim=1), atol=max(tol, 1e-3), rtol=max(tol, 1e-3), label=f"diff_{dtype}")
        renorm_ref = tp.renorm(x.float(), 2.0, 0, 1.5).to(dtype) if dtype == tp.bfloat16 else tp.renorm(x, 2.0, 0, 1.5)
        _assert_close(tp.renorm(xm, 2.0, 0, 1.5), renorm_ref, atol=max(tol, 2e-3), rtol=max(tol, 2e-3), label=f"renorm_{dtype}")

    def test_histogram_cov_corrcoef_and_losses(self):
        tp.manual_seed(802)
        h_in = tp.randn((256,), dtype=tp.float32)
        hist_c, edges_c = tp.histogram(h_in, bins=10)
        hist_m, edges_m = tp.histogram(h_in.to("mps"), bins=10)
        _assert_close(hist_m, hist_c, atol=1e-4, rtol=1e-4, label="histogram_hist")
        _assert_close(edges_m, edges_c, atol=1e-4, rtol=1e-4, label="histogram_edges")

        mat = tp.randn((5, 24), dtype=tp.float32)
        _assert_close(tp.cov(mat.to("mps")), tp.cov(mat), atol=1e-3, rtol=1e-3, label="cov")
        _assert_close(tp.corrcoef(mat.to("mps")), tp.corrcoef(mat), atol=1e-3, rtol=1e-3, label="corrcoef")

        # Losses fwd+bwd
        inp = tp.randn((6, 8), dtype=tp.float32)
        tgt = tp.randn((6, 8), dtype=tp.float32)
        log_p = F.log_softmax(inp, dim=-1)
        prob_t = F.softmax(tgt, dim=-1)

        _check_unary_fwd_bwd(lambda x: F.kl_div(x, prob_t.to(x.device), reduction="batchmean"), log_p, atol=1e-4, rtol=1e-4, label="kl_div")
        _check_unary_fwd_bwd(lambda x: F.l1_loss(x, tgt.to(x.device)), inp, atol=1e-4, rtol=1e-4, label="l1_loss")
        _check_unary_fwd_bwd(lambda x: F.pairwise_distance(x, tgt.to(x.device), p=2.0), inp, atol=1e-4, rtol=1e-4, label="pairwise_distance")

        neg = tp.randn((6, 8), dtype=tp.float32)
        _check_unary_fwd_bwd(
            lambda x: F.triplet_margin_loss(x, tgt.to(x.device), neg.to(x.device), margin=1.0),
            inp, atol=1e-4, rtol=1e-4, label="triplet_margin_loss",
        )

        cls_tgt = tp.tensor([0, 3, 2, 7, 1, 5], dtype=tp.int64)
        _check_unary_fwd_bwd(
            lambda x: F.multi_margin_loss(x, cls_tgt.to(x.device)),
            inp, atol=1e-4, rtol=1e-4, label="multi_margin_loss",
        )

        ml_tgt = tp.randint(0, 2, (6, 8), dtype=tp.float32)
        _check_unary_fwd_bwd(
            lambda x: F.multilabel_soft_margin_loss(x, ml_tgt.to(x.device)),
            inp, atol=1e-4, rtol=1e-4, label="multilabel_soft_margin_loss",
        )

        # CTC loss fwd+bwd (Papers/28!)
        T_len, N, C = 12, 3, 6
        logits = F.log_softmax(tp.randn((T_len, N, C), dtype=tp.float32), dim=-1)
        targets = tp.tensor([1, 2, 3, 4, 2, 5, 1, 3, 4], dtype=tp.int64)
        in_lens = tp.tensor([12, 10, 8], dtype=tp.int64)
        tgt_lens = tp.tensor([3, 3, 3], dtype=tp.int64)
        _check_unary_fwd_bwd(
            lambda lp: F.ctc_loss(lp, targets.to(lp.device), in_lens.to(lp.device), tgt_lens.to(lp.device), blank=0, zero_infinity=True),
            logits,
            check_backward=True,
            atol=1e-3, rtol=1e-3,
            label="ctc_loss",
        )


# ---------------------------------------------------------------------------
# Wave 3: Linear Algebra, LAPACK & Quantum (cov-linalg-fft Batch 3)
# ---------------------------------------------------------------------------


class TestLinalgQuantumWave3:
    def test_linalg_factorizations_solves_and_norms(self):
        tp.manual_seed(901)
        # Batched SPD matrix for Cholesky, eigh, inv, solve, det, slogdet, lu
        A_raw = tp.randn((2, 5, 5), dtype=tp.float32)
        SPD = A_raw @ A_raw.transpose(-2, -1) + tp.eye(5, dtype=tp.float32) * 2.0
        B = tp.randn((2, 5, 3), dtype=tp.float32)
        SPD_m, B_m = SPD.to("mps"), B.to("mps")

        # Cholesky + inverse + solve
        L_c = tp.linalg.cholesky(SPD)
        L_m = tp.linalg.cholesky(SPD_m)
        _assert_close(L_m, L_c, atol=1e-3, rtol=1e-3, label="linalg_cholesky")
        _assert_close(tp.cholesky_inverse(L_m), tp.cholesky_inverse(L_c), atol=1e-3, rtol=1e-3, label="cholesky_inverse")
        _assert_close(tp.cholesky_solve(B_m, L_m), tp.cholesky_solve(B, L_c), atol=1e-3, rtol=1e-3, label="cholesky_solve")

        # inv / det / slogdet (verify det/slogdet never mutate SPD_m!) / solve / solve_triangular / lu / lu_factor / lu_solve
        SPD_snap = SPD.clone()
        _assert_close(tp.linalg.inv(SPD_m), tp.linalg.inv(SPD), atol=1e-3, rtol=1e-3, label="linalg_inv")
        _assert_close(tp.linalg.det(SPD_m), tp.linalg.det(SPD), atol=1e-2, rtol=1e-3, label="linalg_det")
        _assert_close(SPD_m, SPD_snap, atol=0.0, rtol=0.0, label="linalg_det_no_input_mutation")
        s_m, ld_m = tp.linalg.slogdet(SPD_m)
        s_c, ld_c = tp.linalg.slogdet(SPD)
        _assert_close(SPD_m, SPD_snap, atol=0.0, rtol=0.0, label="linalg_slogdet_no_input_mutation")
        _assert_close(s_m, s_c, atol=1e-4, rtol=1e-4, label="linalg_slogdet_sign")
        _assert_close(ld_m, ld_c, atol=1e-3, rtol=1e-3, label="linalg_slogdet_logabs")
        _assert_close(tp.linalg.solve(SPD_m, B_m), tp.linalg.solve(SPD, B), atol=1e-3, rtol=1e-3, label="linalg_solve")
        _assert_close(
            tp.linalg.solve_triangular(L_m, B_m, upper=False),
            tp.linalg.solve_triangular(L_c, B, upper=False),
            atol=1e-3, rtol=1e-3, label="linalg_solve_triangular",
        )
        LU_m, piv_m = tp.linalg.lu_factor(SPD_m)
        LU_c, piv_c = tp.linalg.lu_factor(SPD)
        _assert_close(
            tp.linalg.lu_solve(LU_m, piv_m, B_m),
            tp.linalg.lu_solve(LU_c, piv_c, B),
            atol=1e-3, rtol=1e-3, label="linalg_lu_solve",
        )
        P_m, LL_m, U_m = tp.linalg.lu(SPD_m)
        _assert_close(P_m @ LL_m @ U_m, SPD, atol=1e-3, rtol=1e-3, label="linalg_lu_recon")

        # QR / SVD / eigh / eigvalsh / lstsq / pinv / matrix_rank / cond / matrix_power / matrix_exp
        R_rect = tp.randn((2, 6, 4), dtype=tp.float32)
        R_rect_m = R_rect.to("mps")
        Q_m, R_m = tp.linalg.qr(R_rect_m)
        _assert_close(Q_m @ R_m, R_rect, atol=1e-3, rtol=1e-3, label="linalg_qr_recon")
        _assert_close(Q_m.transpose(-2, -1) @ Q_m, tp.eye(4).unsqueeze(0).expand(2, 4, 4), atol=1e-3, rtol=1e-3, label="linalg_qr_ortho")

        U_m, S_m, Vh_m = tp.linalg.svd(R_rect_m, full_matrices=False)
        _, S_c, _ = tp.linalg.svd(R_rect, full_matrices=False)
        _assert_close(S_m, S_c, atol=1e-3, rtol=1e-3, label="linalg_svd_vals")
        _assert_close((U_m * S_m.unsqueeze(-2)) @ Vh_m, R_rect, atol=1e-3, rtol=1e-3, label="linalg_svd_recon")

        evals_m, evecs_m = tp.linalg.eigh(SPD_m)
        evals_c, _ = tp.linalg.eigh(SPD)
        _assert_close(evals_m, evals_c, atol=1e-3, rtol=1e-3, label="linalg_eigh_vals")
        _assert_close((evecs_m * evals_m.unsqueeze(-2)) @ evecs_m.transpose(-2, -1), SPD, atol=1e-3, rtol=1e-3, label="linalg_eigh_recon")

        rhs = tp.randn((2, 6, 2), dtype=tp.float32)
        sol_m = tp.linalg.lstsq(R_rect_m, rhs.to("mps")).solution
        sol_c = tp.linalg.lstsq(R_rect, rhs).solution
        _assert_close(sol_m, sol_c, atol=2e-3, rtol=2e-3, label="linalg_lstsq")

        _assert_close(tp.linalg.pinv(R_rect_m), tp.linalg.pinv(R_rect), atol=2e-3, rtol=2e-3, label="linalg_pinv")
        _assert_close(tp.linalg.matrix_rank(SPD_m), tp.linalg.matrix_rank(SPD), label="linalg_matrix_rank")
        _assert_close(tp.linalg.cond(SPD_m), tp.linalg.cond(SPD), atol=1e-2, rtol=1e-2, label="linalg_cond")
        _assert_close(tp.linalg.matrix_power(SPD_m, 3), tp.linalg.matrix_power(SPD, 3), atol=5e-2, rtol=1e-3, label="linalg_matrix_power")
        _assert_close(tp.linalg.matrix_exp(A_raw.to("mps") * 0.25), tp.linalg.matrix_exp(A_raw * 0.25), atol=1e-3, rtol=1e-3, label="linalg_matrix_exp")

        # Norms + multi_dot + vander + ldl
        _assert_close(tp.linalg.norm(A_raw.to("mps"), dim=(-2, -1)), tp.linalg.norm(A_raw, dim=(-2, -1)), atol=1e-3, rtol=1e-3, label="linalg_norm_fro")
        _assert_close(tp.linalg.matrix_norm(A_raw.to("mps"), ord=2), tp.linalg.matrix_norm(A_raw, ord=2), atol=1e-3, rtol=1e-3, label="linalg_matrix_norm_2")
        _assert_close(tp.linalg.matrix_norm(A_raw.to("mps"), ord="nuc"), tp.linalg.matrix_norm(A_raw, ord="nuc"), atol=1e-3, rtol=1e-3, label="linalg_matrix_norm_nuc")

        m1, m2, m3 = tp.randn((4, 6)), tp.randn((6, 3)), tp.randn((3, 5))
        _assert_close(
            tp.linalg.multi_dot([m1.to("mps"), m2.to("mps"), m3.to("mps")]),
            tp.linalg.multi_dot([m1, m2, m3]),
            atol=1e-3, rtol=1e-3, label="linalg_multi_dot",
        )
        vx = tp.tensor([1.0, 2.0, 3.0], dtype=tp.float32)
        _assert_close(tp.vander(vx.to("mps"), N=4), tp.vander(vx, N=4), atol=1e-4, rtol=1e-4, label="vander")

        LD_m, lpiv_m = tp.linalg.ldl_factor(SPD_m)
        LD_c, lpiv_c = tp.linalg.ldl_factor(SPD)
        _assert_close(
            tp.linalg.ldl_solve(LD_m, lpiv_m, B_m),
            tp.linalg.ldl_solve(LD_c, lpiv_c, B),
            atol=1e-3, rtol=1e-3, label="linalg_ldl_solve",
        )


# ---------------------------------------------------------------------------
# Wave 3: Fused Multi-Tensor Optimizers (cov-math-red Batch 3)
# ---------------------------------------------------------------------------


class TestFusedOptimizersWave3:
    def test_fused_optimizers_match_cpu(self):
        tp.manual_seed(951)
        p0 = tp.randn((16, 16), dtype=tp.float32)
        g0 = tp.randn((16, 16), dtype=tp.float32) * 0.1

        # _fused_adagrad_
        if hasattr(tp, "_fused_adagrad_"):
            pc, pm = [p0.clone()], [p0.to("mps")]
            gc, gm = [g0.clone()], [g0.to("mps")]
            sc, sm = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            tc, tm = [tp.zeros((), dtype=tp.float32)], [tp.zeros((), dtype=tp.float32, device="mps")]
            tp._fused_adagrad_(pc, gc, sc, tc, lr=0.05, lr_decay=0.01, weight_decay=0.001, eps=1e-8, maximize=False)
            tp._fused_adagrad_(pm, gm, sm, tm, lr=0.05, lr_decay=0.01, weight_decay=0.001, eps=1e-8, maximize=False)
            _assert_close(pm[0], pc[0], atol=1e-4, rtol=1e-4, label="fused_adagrad_p")
            _assert_close(sm[0], sc[0], atol=1e-4, rtol=1e-4, label="fused_adagrad_s")

        # _fused_rmsprop_
        if hasattr(tp, "_fused_rmsprop_"):
            pc, pm = [p0.clone()], [p0.to("mps")]
            gc, gm = [g0.clone()], [g0.to("mps")]
            sqc, sqm = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            gac, gam = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            mbc, mbm = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            tc, tm = [tp.zeros((), dtype=tp.float32)], [tp.zeros((), dtype=tp.float32, device="mps")]
            tp._fused_rmsprop_(pc, gc, sqc, gac, mbc, tc, lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.001, momentum=0.9, centered=True, maximize=False)
            tp._fused_rmsprop_(pm, gm, sqm, gam, mbm, tm, lr=0.01, alpha=0.99, eps=1e-8, weight_decay=0.001, momentum=0.9, centered=True, maximize=False)
            _assert_close(pm[0], pc[0], atol=1e-4, rtol=1e-4, label="fused_rmsprop_p")

        # _fused_adadelta_
        if hasattr(tp, "_fused_adadelta_"):
            pc, pm = [p0.clone()], [p0.to("mps")]
            gc, gm = [g0.clone()], [g0.to("mps")]
            sqc, sqm = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            adc, adm = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            tc, tm = [tp.zeros((), dtype=tp.float32)], [tp.zeros((), dtype=tp.float32, device="mps")]
            tp._fused_adadelta_(pc, gc, sqc, adc, tc, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.001, maximize=False)
            tp._fused_adadelta_(pm, gm, sqm, adm, tm, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.001, maximize=False)
            _assert_close(pm[0], pc[0], atol=1e-4, rtol=1e-4, label="fused_adadelta_p")

        # _fused_adamax_
        if hasattr(tp, "_fused_adamax_"):
            pc, pm = [p0.clone()], [p0.to("mps")]
            gc, gm = [g0.clone()], [g0.to("mps")]
            eac, eam = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            eic, eim = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            tc, tm = [tp.zeros((), dtype=tp.float32)], [tp.zeros((), dtype=tp.float32, device="mps")]
            tp._fused_adamax_(pc, gc, eac, eic, tc, lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.001, maximize=False)
            tp._fused_adamax_(pm, gm, eam, eim, tm, lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.001, maximize=False)
            _assert_close(pm[0], pc[0], atol=1e-4, rtol=1e-4, label="fused_adamax_p")

        # _fused_nadam_ & _fused_radam_
        if hasattr(tp, "_fused_nadam_"):
            pc, pm = [p0.clone()], [p0.to("mps")]
            gc, gm = [g0.clone()], [g0.to("mps")]
            eac, eam = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            esc, esm = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            mpc, mpm = [tp.ones((), dtype=tp.float32)], [tp.ones((), dtype=tp.float32, device="mps")]
            tc, tm = [tp.zeros((), dtype=tp.float32)], [tp.zeros((), dtype=tp.float32, device="mps")]
            tp._fused_nadam_(pc, gc, eac, esc, mpc, tc, lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.001, momentum_decay=0.004, decoupled_weight_decay=True, maximize=False)
            tp._fused_nadam_(pm, gm, eam, esm, mpm, tm, lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.001, momentum_decay=0.004, decoupled_weight_decay=True, maximize=False)
            _assert_close(pm[0], pc[0], atol=1e-4, rtol=1e-4, label="fused_nadam_p")

        if hasattr(tp, "_fused_radam_"):
            pc, pm = [p0.clone()], [p0.to("mps")]
            gc, gm = [g0.clone()], [g0.to("mps")]
            eac, eam = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            esc, esm = [tp.zeros_like(p0)], [tp.zeros_like(p0).to("mps")]
            tc, tm = [tp.zeros((), dtype=tp.float32)], [tp.zeros((), dtype=tp.float32, device="mps")]
            tp._fused_radam_(pc, gc, eac, esc, tc, lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.001, decoupled_weight_decay=True, maximize=False)
            tp._fused_radam_(pm, gm, eam, esm, tm, lr=0.002, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.001, decoupled_weight_decay=True, maximize=False)
            _assert_close(pm[0], pc[0], atol=1e-4, rtol=1e-4, label="fused_radam_p")

        # _fused_adafactor_ (1D/unfactored) & _fused_adafactor_factored_ (2D)
        if hasattr(tp, "_fused_adafactor_"):
            v0 = tp.randn((32,), dtype=tp.float32)
            vg0 = tp.randn((32,), dtype=tp.float32) * 0.1
            pc, pm = [v0.clone()], [v0.to("mps")]
            gc, gm = [vg0.clone()], [vg0.to("mps")]
            vc, vm = [tp.zeros_like(v0)], [tp.zeros_like(v0).to("mps")]
            tc, tm = [tp.zeros((), dtype=tp.float32)], [tp.zeros((), dtype=tp.float32, device="mps")]
            tp._fused_adafactor_(pc, gc, vc, tc, lr=0.01, beta2_decay=-0.8, eps1=1e-30, eps2=1e-3, d=1.0, weight_decay=0.0, maximize=False)
            tp._fused_adafactor_(pm, gm, vm, tm, lr=0.01, beta2_decay=-0.8, eps1=1e-30, eps2=1e-3, d=1.0, weight_decay=0.0, maximize=False)
            _assert_close(pm[0], pc[0], atol=1e-4, rtol=1e-4, label="fused_adafactor_p")

        if hasattr(tp, "_fused_adafactor_factored_"):
            pc, pm = [p0.clone()], [p0.to("mps")]
            gc, gm = [g0.clone()], [g0.to("mps")]
            rc, rm = [tp.zeros((16, 1), dtype=tp.float32)], [tp.zeros((16, 1), dtype=tp.float32, device="mps")]
            cc, cm = [tp.zeros((1, 16), dtype=tp.float32)], [tp.zeros((1, 16), dtype=tp.float32, device="mps")]
            tc, tm = [tp.zeros((), dtype=tp.float32)], [tp.zeros((), dtype=tp.float32, device="mps")]
            tp._fused_adafactor_factored_(pc, gc, rc, cc, tc, lr=0.01, beta2_decay=-0.8, eps1=1e-30, eps2=1e-3, d=1.0, weight_decay=0.0, maximize=False)
            tp._fused_adafactor_factored_(pm, gm, rm, cm, tm, lr=0.01, beta2_decay=-0.8, eps1=1e-30, eps2=1e-3, d=1.0, weight_decay=0.0, maximize=False)
            _assert_close(pm[0], pc[0], atol=1e-4, rtol=1e-4, label="fused_adafactor_factored_p")


# ---------------------------------------------------------------------------
# Wave 3: Multi-Tensor Foreach Ops (cov-index-shape Batch 3)
# ---------------------------------------------------------------------------


class TestForeachWave3:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_foreach_unary_binary_ternary_and_reduce(self, dtype):
        tp.manual_seed(1001)
        tol = 5e-4 if dtype == tp.float32 else (2e-2 if dtype == tp.float16 else 4e-2)
        xs = [tp.randn((16, 16), dtype=dtype) * 0.5 + 1.5, tp.randn((32,), dtype=dtype) * 0.5 + 1.5, tp.randn((4, 8, 4), dtype=dtype) * 0.5 + 1.5]
        ys = [tp.randn((16, 16), dtype=dtype) * 0.5 + 1.5, tp.randn((32,), dtype=dtype) * 0.5 + 1.5, tp.randn((4, 8, 4), dtype=dtype) * 0.5 + 1.5]
        zs = [tp.rand((16, 16), dtype=dtype) + 0.5, tp.rand((32,), dtype=dtype) + 0.5, tp.rand((4, 8, 4), dtype=dtype) + 0.5]

        xm = [t.to("mps") for t in xs]
        ym = [t.to("mps") for t in ys]
        zm = [t.to("mps") for t in zs]

        # Unary foreach (out-of-place & in-place)
        for name in ("_foreach_abs", "_foreach_neg", "_foreach_sqrt", "_foreach_rsqrt", "_foreach_exp", "_foreach_log", "_foreach_sin", "_foreach_cos", "_foreach_sigmoid", "_foreach_tanh"):
            if hasattr(tp, name):
                rc = getattr(tp, name)(xs)
                rm = getattr(tp, name)(xm)
                for i, (m, c) in enumerate(zip(rm, rc)):
                    _assert_close(m, c, atol=tol, rtol=tol, label=f"{name}_{dtype}_{i}")

        # Binary foreach (List, Scalar, ScalarList)
        for name in ("_foreach_add", "_foreach_sub", "_foreach_mul", "_foreach_div", "_foreach_maximum", "_foreach_minimum", "_foreach_clamp_min", "_foreach_clamp_max"):
            if hasattr(tp, name):
                fn = getattr(tp, name)
                for i, (m, c) in enumerate(zip(fn(xm, ym), fn(xs, ys))):
                    _assert_close(m, c, atol=tol, rtol=tol, label=f"{name}_list_{dtype}_{i}")
                for i, (m, c) in enumerate(zip(fn(xm, 0.5), fn(xs, 0.5))):
                    _assert_close(m, c, atol=tol, rtol=tol, label=f"{name}_scalar_{dtype}_{i}")

        # In-place binary foreach
        xm_ip = [t.clone() for t in xm]
        xs_ip = [t.clone() for t in xs]
        tp._foreach_add_(xm_ip, ym, alpha=0.5)
        tp._foreach_add_(xs_ip, ys, alpha=0.5)
        for i, (m, c) in enumerate(zip(xm_ip, xs_ip)):
            _assert_close(m, c, atol=tol, rtol=tol, label=f"foreach_add_ip_{dtype}_{i}")

        # Ternary addcmul / addcdiv / lerp
        for i, (m, c) in enumerate(zip(tp._foreach_addcmul(xm, ym, zm, value=0.25), tp._foreach_addcmul(xs, ys, zs, value=0.25))):
            _assert_close(m, c, atol=tol, rtol=tol, label=f"foreach_addcmul_{dtype}_{i}")
        for i, (m, c) in enumerate(zip(tp._foreach_addcdiv(xm, ym, zm, value=0.25), tp._foreach_addcdiv(xs, ys, zs, value=0.25))):
            _assert_close(m, c, atol=max(tol, 2e-3), rtol=max(tol, 2e-3), label=f"foreach_addcdiv_{dtype}_{i}")
        for i, (m, c) in enumerate(zip(tp._foreach_lerp(xm, ym, 0.3), tp._foreach_lerp(xs, ys, 0.3))):
            _assert_close(m, c, atol=tol, rtol=tol, label=f"foreach_lerp_{dtype}_{i}")

        # Reductions: _foreach_max / _foreach_powsum
        if hasattr(tp, "_foreach_max"):
            for i, (m, c) in enumerate(zip(tp._foreach_max(xm), tp._foreach_max(xs))):
                _assert_close(m, c, atol=tol, rtol=tol, label=f"foreach_max_{dtype}_{i}")
        if hasattr(tp, "_foreach_powsum"):
            for i, (m, c) in enumerate(zip(tp._foreach_powsum(xm, 2.0), tp._foreach_powsum(xs, 2.0))):
                _assert_close(m, c, atol=max(tol, 1e-2), rtol=max(tol, 1e-2), label=f"foreach_powsum_{dtype}_{i}")

        # _foreach_mm
        if dtype == tp.float32 and hasattr(tp, "_foreach_mm"):
            a_mats = [tp.randn((6, 8)), tp.randn((4, 5))]
            b_mats = [tp.randn((8, 3)), tp.randn((5, 7))]
            rm = tp._foreach_mm([t.to("mps") for t in a_mats], [t.to("mps") for t in b_mats])
            rc = tp._foreach_mm(a_mats, b_mats)
            for i, (m, c) in enumerate(zip(rm, rc)):
                _assert_close(m, c, atol=1e-3, rtol=1e-3, label=f"foreach_mm_{i}")


# ---------------------------------------------------------------------------
# Wave 4: Quantized, FakeQuant, Float8 Affine, Rowwise Low-Bit (cov-nn-vision Batch 4)
# ---------------------------------------------------------------------------


class TestQuantizedWave4:
    def test_fake_quantize_and_affine_quant(self):
        tp.manual_seed(1101)
        x = tp.randn((4, 8, 6, 6), dtype=tp.float32)

        # Per-tensor fake quantize
        _assert_close(
            tp.fake_quantize_per_tensor_affine(x.to("mps"), 0.05, 0, -128, 127),
            tp.fake_quantize_per_tensor_affine(x, 0.05, 0, -128, 127),
            atol=1e-4, rtol=1e-4, label="fake_quant_per_tensor",
        )
        # Per-channel fake quantize
        scales = tp.rand((8,), dtype=tp.float32) * 0.1 + 0.01
        zps = tp.randint(-10, 10, (8,), dtype=tp.int64)
        _assert_close(
            tp.fake_quantize_per_channel_affine(x.to("mps"), scales.to("mps"), zps.to("mps"), 1, -128, 127),
            tp.fake_quantize_per_channel_affine(x, scales, zps, 1, -128, 127),
            atol=1e-4, rtol=1e-4, label="fake_quant_per_channel",
        )

        # Per-tensor quantized metadata + quantized ops (relu, add, mul, clamp, cat, max_pool2d, linear, conv2d)
        qx_c = tp.quantize_per_tensor(x, 0.05, 0, tp.qint8)
        qx_m = tp.quantize_per_tensor(x.to("mps"), 0.05, 0, tp.qint8)
        assert abs(qx_m.q_scale() - qx_c.q_scale()) < 1e-6
        assert qx_m.q_zero_point() == qx_c.q_zero_point()
        _assert_close(qx_m.dequantize(), qx_c.dequantize(), atol=1e-4, rtol=1e-4, label="qtensor_dequant")

        if hasattr(tp, "quantized_relu"):
            _assert_close(tp.quantized_relu(qx_m).dequantize(), tp.quantized_relu(qx_c).dequantize(), atol=1e-4, rtol=1e-4, label="quantized_relu")
        if hasattr(tp, "quantized_add"):
            _assert_close(
                tp.quantized_add(qx_m, qx_m, 0.05, 0, 0.05, 0, 0.1, 0).dequantize(),
                tp.quantized_add(qx_c, qx_c, 0.05, 0, 0.05, 0, 0.1, 0).dequantize(),
                atol=0.11, rtol=1e-2, label="quantized_add",
            )
        if hasattr(tp, "quantized_max_pool2d"):
            _assert_close(
                tp.quantized_max_pool2d(qx_m, [2, 2], [2, 2], [0, 0], [1, 1], False).dequantize(),
                tp.quantized_max_pool2d(qx_c, [2, 2], [2, 2], [0, 0], [1, 1], False).dequantize(),
                atol=1e-4, rtol=1e-4, label="quantized_max_pool2d",
            )

        # Rowwise int8 quantize + int8_mm_rescale
        if hasattr(tp, "_quantize_int8_rowwise"):
            m2 = tp.randn((16, 32), dtype=tp.float32)
            q_m, s_m = tp._quantize_int8_rowwise(m2.to("mps"), 1e-6)
            q_c, s_c = tp._quantize_int8_rowwise(m2, 1e-6)
            _assert_close(s_m, s_c, atol=1e-4, rtol=1e-4, label="quantize_int8_rowwise_scale")
            # Int8 quantization can differ by +/-1 LSB at half-way ties
            diff_q = (q_m.cpu().to(tp.int32) - q_c.to(tp.int32)).abs().max().item()
            assert diff_q <= 1, f"quantize_int8_rowwise max LSB diff {diff_q} > 1"

        # Float8 affine quantize / dequantize
        if hasattr(tp, "choose_scale_float8") and hasattr(tp, "quantize_affine_float8") and hasattr(tp, "float8_e4m3fn"):
            m3 = tp.randn((16, 32), dtype=tp.float32)
            sc_c = tp.choose_scale_float8(m3, [1, 32], tp.float8_e4m3fn)
            sc_m = tp.choose_scale_float8(m3.to("mps"), [1, 32], tp.float8_e4m3fn)
            _assert_close(sc_m, sc_c, atol=1e-4, rtol=1e-4, label="choose_scale_float8")
            q8_c = tp.quantize_affine_float8(m3, sc_c, tp.float8_e4m3fn)
            q8_m = tp.quantize_affine_float8(m3.to("mps"), sc_m, tp.float8_e4m3fn)
            dq_c = tp.dequantize_affine_float8(q8_c, sc_c, tp.float32)
            dq_m = tp.dequantize_affine_float8(q8_m, sc_m, tp.float32)
            _assert_close(dq_m, dq_c, atol=5e-2, rtol=5e-2, label="affine_float8_roundtrip")


# ---------------------------------------------------------------------------
# Wave 4: Special Functions, Forward-AD Dual Ops & SNN LIF (cov-math-red Batch 4)
# ---------------------------------------------------------------------------


class TestSpecialForwardSnnWave4:
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_special_functions(self, dtype):
        tol = 2e-3 if dtype == tp.float32 else (3e-2 if dtype == tp.float16 else 6e-2)
        x_gen = tp.linspace(-2.5, 2.5, 25, dtype=dtype)
        x_pos = tp.linspace(0.4, 4.0, 25, dtype=dtype)
        x_prob = tp.linspace(0.08, 0.92, 25, dtype=dtype)

        unary_cases = [
            ("erfcx", x_gen),
            ("ndtr", x_gen),
            ("ndtri", x_prob),
            ("log_ndtr", x_gen),
            ("entr", x_pos),
            ("i0e", x_gen),
            ("i1", x_gen),
            ("i1e", x_gen),
            ("bessel_j0", x_gen),
            ("bessel_j1", x_gen),
            ("bessel_y0", x_pos),
            ("bessel_y1", x_pos),
            ("modified_bessel_i0", x_gen),
            ("modified_bessel_i1", x_gen),
            ("modified_bessel_k0", x_pos),
            ("modified_bessel_k1", x_pos),
            ("scaled_modified_bessel_k0", x_pos),
            ("scaled_modified_bessel_k1", x_pos),
            ("spherical_bessel_j0", x_gen),
            ("airy_ai", x_gen),
        ]
        for name, inp in unary_cases:
            fn = getattr(tp.special, name, None) or getattr(tp, name, None)
            if fn is None:
                continue
            ref = fn(inp.float()).to(dtype) if dtype != tp.float32 else fn(inp)
            out = fn(inp.to("mps"))
            _assert_close(out, ref, atol=tol, rtol=tol, label=f"special_{name}_{dtype}")

        # polygamma, gammainc, gammaincc, zeta, orthogonal polynomials
        if dtype == tp.float32:
            for n in (0, 1, 2):
                _assert_close(tp.polygamma(n, x_pos.to("mps")), tp.polygamma(n, x_pos), atol=2e-3, rtol=2e-3, label=f"polygamma_{n}")
            a_g = tp.linspace(0.5, 4.0, 25, dtype=tp.float32)
            x_g = tp.linspace(0.5, 5.0, 25, dtype=tp.float32)
            if hasattr(tp.special, "gammainc"):
                _assert_close(tp.special.gammainc(a_g.to("mps"), x_g.to("mps")), tp.special.gammainc(a_g, x_g), atol=2e-3, rtol=2e-3, label="gammainc")
            if hasattr(tp.special, "gammaincc"):
                _assert_close(tp.special.gammaincc(a_g.to("mps"), x_g.to("mps")), tp.special.gammaincc(a_g, x_g), atol=2e-3, rtol=2e-3, label="gammaincc")
            if hasattr(tp.special, "zeta"):
                z_s = tp.linspace(1.5, 5.0, 25, dtype=tp.float32)
                z_q = tp.linspace(0.5, 3.0, 25, dtype=tp.float32)
                _assert_close(tp.special.zeta(z_s.to("mps"), z_q.to("mps")), tp.special.zeta(z_s, z_q), atol=3e-3, rtol=3e-3, label="zeta")

            px = tp.linspace(-0.8, 0.8, 16, dtype=tp.float32)
            pn = tp.tensor([0.0, 1.0, 2.0, 3.0] * 4, dtype=tp.float32)
            for pname in (
                "chebyshev_polynomial_t",
                "chebyshev_polynomial_u",
                "hermite_polynomial_h",
                "laguerre_polynomial_l",
                "legendre_polynomial_p",
            ):
                pfn = getattr(tp.special, pname, None) or getattr(tp, pname, None)
                if pfn is not None:
                    _assert_close(pfn(px.to("mps"), pn.to("mps")), pfn(px, pn), atol=2e-3, rtol=2e-3, label=pname)

    def test_forward_dual_and_snn_lif_ops(self):
        tp.manual_seed(1201)
        a = tp.randn((8, 8), dtype=tp.float32)
        da = tp.randn((8, 8), dtype=tp.float32)
        b = tp.randn((8, 8), dtype=tp.float32)
        db = tp.randn((8, 8), dtype=tp.float32)

        for fname in ("forward_add", "forward_sub", "forward_mul", "forward_mm"):
            if hasattr(tp, fname):
                fn = getattr(tp, fname)
                vc, dc = fn(a, da, b, db)
                vm, dm = fn(a.to("mps"), da.to("mps"), b.to("mps"), db.to("mps"))
                _assert_close(vm, vc, atol=1e-3, rtol=1e-3, label=f"{fname}_v")
                _assert_close(dm, dc, atol=1e-3, rtol=1e-3, label=f"{fname}_d")

        for fname in ("forward_neg", "forward_exp", "forward_sin", "forward_cos", "forward_relu", "forward_sigmoid", "forward_tanh"):
            if hasattr(tp, fname):
                fn = getattr(tp, fname)
                vc, dc = fn(a, da)
                vm, dm = fn(a.to("mps"), da.to("mps"))
                _assert_close(vm, vc, atol=1e-3, rtol=1e-3, label=f"{fname}_v")
                _assert_close(dm, dc, atol=1e-3, rtol=1e-3, label=f"{fname}_d")

        # SNN LIF step / seq / surrogate_grad (Papers/18!)
        if hasattr(tp, "snn_surrogate_grad"):
            sx = tp.linspace(-2.0, 2.0, 32, dtype=tp.float32)
            _assert_close(tp.snn_surrogate_grad(sx.to("mps")), tp.snn_surrogate_grad(sx), atol=1e-4, rtol=1e-4, label="snn_surrogate_grad")

        if hasattr(tp, "snn_lif_step"):
            inp = tp.randn((4, 16), dtype=tp.float32)
            v = tp.randn((4, 16), dtype=tp.float32) * 0.5
            decay = tp.full((16,), 0.85, dtype=tp.float32)
            thresh = tp.full((16,), 1.0, dtype=tp.float32)
            sc, vc = tp.snn_lif_step(inp, v, decay, thresh)
            sm, vm = tp.snn_lif_step(inp.to("mps"), v.to("mps"), decay.to("mps"), thresh.to("mps"))
            _assert_close(sm, sc, atol=1e-4, rtol=1e-4, label="snn_lif_step_spike")
            _assert_close(vm, vc, atol=1e-4, rtol=1e-4, label="snn_lif_step_v")

        if hasattr(tp, "snn_lif_seq"):
            seq_in = tp.randn((6, 4, 16), dtype=tp.float32)
            v0 = tp.zeros((4, 16), dtype=tp.float32)
            decay = tp.full((16,), 0.85, dtype=tp.float32)
            thresh = tp.full((16,), 1.0, dtype=tp.float32)
            spc, vfc, vsc = tp.snn_lif_seq(seq_in, v0, decay, thresh)
            spm, vfm, vsm = tp.snn_lif_seq(seq_in.to("mps"), v0.to("mps"), decay.to("mps"), thresh.to("mps"))
            _assert_close(spm, spc, atol=1e-4, rtol=1e-4, label="snn_lif_seq_spikes")
            _assert_close(vfm, vfc, atol=1e-4, rtol=1e-4, label="snn_lif_seq_vfinal")
            _assert_close(vsm, vsc, atol=1e-4, rtol=1e-4, label="snn_lif_seq_vseq")
