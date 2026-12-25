"""Comprehensive CPU + CUDA tests for Track 2C kernels and vmap batching rules.

Covers:
1. Native C++ `_grouped_mm` and `_scaled_grouped_mm` (CPU, CUDA, Meta) across
   all four rank combinations plus the `F.scaled_grouped_mm` native fast path.
2. 2:4 semi-structured sparsity: SM80 `mma.sp` fast path, shared-memory tiled
   fallback, FP8 support (`float8_e4m3fn` / `float8_e5m2`), column-broadcast
   `bias` in `addmm`, and `semi_sparse_scaled_mm` with `bias` & `scale_result`.
3. CUDA foreach multi-tensor apply (MTA) fusion: tensor-scalar add/sub/addcmul/
   addcdiv (0-D and 1-D CUDA scalar tensors + `_out` variants), returning/list
   lerp/addcmul/addcdiv, and fused `L1`/`L2`/`LInf` norm with NaN propagation.
4. Vision CUDA BFloat16 kernels (`deform_conv2d`, `roi_align`, `roi_pool`,
   `ps_roi_pool`, `ps_roi_align` fwd+bwd) and `nms`/`box_iou` multi-dtype
   dispatch (`float32`, `float64`, `float16`, `bfloat16`, and invalid-dtype error).
5. `vmap` randomness enforcement (`error`/`same`/`different`) across all random
   ops and SDPA dropout, `batch_size == 0` fallback shape inference, and the
   13 native batch rules (`addmm`, `baddbmm`, `masked_fill`, `topk`, `sort`,
   `diagonal`, `triu`, `einsum`, `add_`, `mul_`, `fill_`, `zero_`).
"""

import math
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay import sparse as tp_sparse
from tensorplay.vision import ops as vops


HAS_CUDA = tp.cuda.is_available()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]
CUDA_ONLY = pytest.mark.skipif(not HAS_CUDA, reason="CUDA device required")


def _assert_close(got: tp.Tensor, expected: tp.Tensor, rtol: float = 1e-3, atol: float = 1e-3):
    assert tuple(got.shape) == tuple(expected.shape), (
        f"shape mismatch: {tuple(got.shape)} vs {tuple(expected.shape)}"
    )
    assert got.dtype == expected.dtype, f"dtype mismatch: {got.dtype} vs {expected.dtype}"
    g = got.detach().to("cpu").to(tp.float32)
    e = expected.detach().to("cpu").to(tp.float32)
    assert tp.allclose(g, e, rtol=rtol, atol=atol), (
        f"max abs diff={(g - e).abs().max().item():.6g}, "
        f"rtol={rtol}, atol={atol}"
    )


def _reference_grouped_mm(a: tp.Tensor, b: tp.Tensor, offs, out_dtype: tp.dtype) -> tp.Tensor:
    af = a.detach().to("cpu").to(tp.float32)
    bf = b.detach().to("cpu").to(tp.float32)
    ends = offs.detach().to("cpu").tolist() if offs is not None else None
    if af.dim() == 2 and bf.dim() == 3:
        out = tp.zeros((af.size(0), bf.size(2)), dtype=tp.float32)
        prev = 0
        for g, end in enumerate(ends):
            if end > prev:
                out[prev:end] = af[prev:end] @ bf[g]
            prev = end
        return out.to(out_dtype)
    if af.dim() == 3 and bf.dim() == 2:
        out = tp.zeros((af.size(1), bf.size(1)), dtype=tp.float32)
        prev = 0
        for g, end in enumerate(ends):
            if end > prev:
                out[:, prev:end] = af[g] @ bf[:, prev:end]
            prev = end
        return out.to(out_dtype)
    if af.dim() == 2 and bf.dim() == 2:
        out = tp.zeros((len(ends), af.size(0), bf.size(1)), dtype=tp.float32)
        prev = 0
        for g, end in enumerate(ends):
            if end > prev:
                out[g] = af[:, prev:end] @ bf[prev:end, :]
            prev = end
        return out.to(out_dtype)
    return tp.bmm(af, bf).to(out_dtype)


def _make_24_sparse_dense(rows: int, cols: int, dtype: tp.dtype, device: str, seed: int = 0) -> tp.Tensor:
    """Create a deterministic dense matrix with exact 2:4 (or 1:2 for fp32) pattern."""
    tp.manual_seed(seed)
    if dtype == tp.int8:
        base = tp.randint(-5, 6, (rows, cols), dtype=tp.int32).to(tp.float32)
    else:
        base = tp.randn((rows, cols), dtype=tp.float32) * 0.5
    group = 2 if dtype == tp.float32 else 4
    keep = 1 if dtype == tp.float32 else 2
    reshaped = base.reshape(rows, cols // group, group)
    # Zero out non-kept positions deterministically so compress -> to_dense is lossless.
    mask = tp.zeros_like(reshaped)
    if group == 2:
        mask[:, :, 0] = 1.0
    else:
        # Alternate kept pair positions across groups to exercise metadata decoding.
        for g in range(cols // group):
            p0 = g % 3
            p1 = (p0 + 1) % 4
            if p0 > p1:
                p0, p1 = p1, p0
            mask[:, g, p0] = 1.0
            mask[:, g, p1] = 1.0
            # Ensure kept elements have non-zero magnitude larger than zeroed slots.
            reshaped[:, g, p0] = reshaped[:, g, p0].abs() + 1.0
            reshaped[:, g, p1] = -(reshaped[:, g, p1].abs() + 1.0)
        if dtype == tp.int8:
            reshaped = reshaped.clamp(-5, 5).round()
    if group == 2:
        reshaped[:, :, 0] = reshaped[:, :, 0].abs() + 1.0
    masked = (reshaped * mask).reshape(rows, cols)
    if dtype == tp.int8:
        return masked.to(tp.int8).to(device)
    return masked.to(dtype).to(device)


# =============================================================================
# 1. Native C++ _grouped_mm, _scaled_grouped_mm, and F.scaled_grouped_mm
# =============================================================================


class TestGroupedMM:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("combo", ["2d3d", "3d2d", "2d2d", "2d2d_t", "3d3d"])
    @pytest.mark.parametrize("out_dtype", [tp.bfloat16, tp.float32])
    def test_grouped_mm_all_rank_combos(self, device, combo, out_dtype):
        tp.manual_seed(101)
        dtype = tp.bfloat16
        if combo == "2d3d":
            a = tp.randn((24, 32), dtype=dtype, device=device)
            b = tp.randn((4, 32, 16), dtype=dtype, device=device)
            offs = tp.tensor([6, 6, 15, 24], dtype=tp.int32, device=device)
        elif combo == "3d2d":
            a = tp.randn((3, 16, 32), dtype=dtype, device=device)
            b = tp.randn((32, 24), dtype=dtype, device=device)
            offs = tp.tensor([8, 16, 24], dtype=tp.int32, device=device)
        elif combo == "2d2d":
            a = tp.randn((16, 32), dtype=dtype, device=device)
            b = tp.randn((32, 24), dtype=dtype, device=device)
            offs = tp.tensor([8, 8, 20, 32], dtype=tp.int32, device=device)
        elif combo == "2d2d_t":
            # Transposed contiguous operands exercise the tensor-op dw path on CUDA.
            a_src = tp.randn((64, 32), dtype=dtype, device=device)
            a = a_src.transpose(0, 1)
            b = tp.randn((64, 32), dtype=dtype, device=device)
            offs = tp.tensor([16, 32, 48, 64], dtype=tp.int32, device=device)
        else:
            a = tp.randn((4, 16, 32), dtype=dtype, device=device)
            b = tp.randn((4, 32, 24), dtype=dtype, device=device)
            offs = None

        got = tp.functional._grouped_mm(a, b, offs=offs, out_dtype=out_dtype)
        ref = _reference_grouped_mm(a, b, offs, out_dtype)
        tol = 5e-2 if out_dtype == tp.bfloat16 else 2e-2
        _assert_close(got, ref, rtol=tol, atol=tol)

    @pytest.mark.parametrize("combo", ["2d3d", "3d2d", "2d2d", "3d3d"])
    def test_grouped_mm_meta_shapes(self, combo):
        if combo == "2d3d":
            a = tp.empty((20, 32), dtype=tp.bfloat16, device="meta")
            b = tp.empty((4, 32, 16), dtype=tp.bfloat16, device="meta")
            offs = tp.empty((4,), dtype=tp.int32, device="meta")
            expected = (20, 16)
        elif combo == "3d2d":
            a = tp.empty((3, 12, 32), dtype=tp.bfloat16, device="meta")
            b = tp.empty((32, 18), dtype=tp.bfloat16, device="meta")
            offs = tp.empty((3,), dtype=tp.int32, device="meta")
            expected = (12, 18)
        elif combo == "2d2d":
            a = tp.empty((12, 40), dtype=tp.bfloat16, device="meta")
            b = tp.empty((40, 18), dtype=tp.bfloat16, device="meta")
            offs = tp.empty((5,), dtype=tp.int32, device="meta")
            expected = (5, 12, 18)
        else:
            a = tp.empty((4, 12, 32), dtype=tp.bfloat16, device="meta")
            b = tp.empty((4, 32, 18), dtype=tp.bfloat16, device="meta")
            offs = None
            expected = (4, 12, 18)

        out = tp.functional._grouped_mm(a, b, offs=offs, out_dtype=tp.float32)
        assert out.device.type == "meta"
        assert tuple(out.shape) == expected
        assert out.dtype == tp.float32

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("combo", ["2d3d", "3d2d", "2d2d", "3d3d"])
    @pytest.mark.parametrize("mode", ["tensorwise", "rowwise"])
    def test_scaled_grouped_mm_native_and_functional(self, device, combo, mode):
        tp.manual_seed(202)
        fp8 = tp.float8_e4m3fn
        if combo == "2d3d":
            a_f = tp.randn((32, 32), dtype=tp.float32, device=device) * 0.5
            b_f = tp.randn((2, 32, 16), dtype=tp.float32, device=device) * 0.5
            offs = tp.tensor([16, 32], dtype=tp.int32, device=device)
            if mode == "tensorwise":
                sa = tp.tensor([0.75], dtype=tp.float32, device=device)
                sb = tp.tensor([1.25], dtype=tp.float32, device=device)
                sa_ref, sb_ref = sa.item(), sb.item()
            else:
                sa = (tp.rand((32, 1), dtype=tp.float32, device=device) + 0.5)
                sb = (tp.rand((2, 1, 16), dtype=tp.float32, device=device) + 0.5)
                sa_ref, sb_ref = sa, sb
        elif combo == "3d2d":
            a_f = tp.randn((2, 16, 32), dtype=tp.float32, device=device) * 0.5
            b_f = tp.randn((32, 32), dtype=tp.float32, device=device) * 0.5
            offs = tp.tensor([16, 32], dtype=tp.int32, device=device)
            if mode == "tensorwise":
                sa = tp.tensor([0.8], dtype=tp.float32, device=device)
                sb = tp.tensor([1.1], dtype=tp.float32, device=device)
                sa_ref, sb_ref = sa.item(), sb.item()
            else:
                sa = (tp.rand((2, 16, 1), dtype=tp.float32, device=device) + 0.5)
                sb = (tp.rand((1, 32), dtype=tp.float32, device=device) + 0.5)
                sa_ref, sb_ref = sa, sb
        elif combo == "2d2d":
            a_f = tp.randn((16, 32), dtype=tp.float32, device=device) * 0.5
            b_f = tp.randn((32, 16), dtype=tp.float32, device=device) * 0.5
            offs = tp.tensor([16, 32], dtype=tp.int32, device=device)
            if mode == "tensorwise":
                sa = tp.tensor([0.9], dtype=tp.float32, device=device)
                sb = tp.tensor([1.3], dtype=tp.float32, device=device)
                sa_ref, sb_ref = sa.item(), sb.item()
            else:
                sa = (tp.rand((2, 16, 1), dtype=tp.float32, device=device) + 0.5)
                sb = (tp.rand((2, 1, 16), dtype=tp.float32, device=device) + 0.5)
                sa_ref, sb_ref = sa, sb
        else:
            a_f = tp.randn((3, 16, 32), dtype=tp.float32, device=device) * 0.5
            b_f = tp.randn((3, 32, 16), dtype=tp.float32, device=device) * 0.5
            offs = None
            if mode == "tensorwise":
                sa = tp.tensor([0.7], dtype=tp.float32, device=device)
                sb = tp.tensor([1.2], dtype=tp.float32, device=device)
                sa_ref, sb_ref = sa.item(), sb.item()
            else:
                sa = (tp.rand((3, 16, 1), dtype=tp.float32, device=device) + 0.5)
                sb = (tp.rand((3, 1, 16), dtype=tp.float32, device=device) + 0.5)
                sa_ref, sb_ref = sa, sb

        a_q = a_f.to(fp8)
        b_q = b_f.to(fp8)
        # Compute exact FP32 reference from the quantized FP8 values.
        a_deq = a_q.to(tp.float32)
        b_deq = b_q.to(tp.float32)
        if combo == "2d2d" and mode == "rowwise":
            ref_raw = _reference_grouped_mm(a_deq, b_deq, offs, tp.float32)
            ref = (ref_raw * sa_ref.to("cpu") * sb_ref.to("cpu")).to(tp.bfloat16)
        else:
            ref = _reference_grouped_mm(
                a_deq * sa_ref, b_deq * sb_ref, offs, tp.bfloat16
            )

        got_native = tp.functional._scaled_grouped_mm(
            a_q, b_q, sa, sb, offs=offs, out_dtype=tp.bfloat16
        )
        _assert_close(got_native, ref, rtol=5e-2, atol=5e-2)

        recipe = (
            F.ScalingType.TensorWise
            if mode == "tensorwise"
            else F.ScalingType.RowWise
        )
        got_func = F.scaled_grouped_mm(
            a_q, b_q, sa, recipe, sb, recipe, offs=offs, output_dtype=tp.bfloat16
        )
        _assert_close(got_func, ref, rtol=5e-2, atol=5e-2)

    @CUDA_ONLY
    def test_scaled_grouped_mm_fast_path_no_host_sync(self, monkeypatch):
        """Verify F.scaled_grouped_mm fast path does not call offs.tolist() on CUDA."""
        tp.manual_seed(203)
        a = (tp.randn((32, 32), device="cuda") * 0.5).to(tp.float8_e4m3fn)
        b = (tp.randn((2, 32, 16), device="cuda") * 0.5).to(tp.float8_e4m3fn)
        sa = tp.tensor([1.0], dtype=tp.float32, device="cuda")
        sb = tp.tensor([1.0], dtype=tp.float32, device="cuda")
        offs = tp.tensor([16, 32], dtype=tp.int32, device="cuda")

        def _forbid_tolist(self, *args, **kwargs):
            raise AssertionError("offs.tolist() must not be called on native fast path")

        monkeypatch.setattr(tp.Tensor, "tolist", _forbid_tolist)
        out = F.scaled_grouped_mm(
            a,
            b,
            sa,
            F.ScalingType.TensorWise,
            sb,
            F.ScalingType.TensorWise,
            offs=offs,
            output_dtype=tp.bfloat16,
        )
        assert tuple(out.shape) == (32, 16)
        assert out.dtype == tp.bfloat16

    def test_scaled_grouped_mm_meta(self):
        a = tp.empty((32, 64), dtype=tp.float8_e4m3fn, device="meta")
        b = tp.empty((4, 64, 32), dtype=tp.float8_e4m3fn, device="meta")
        sa = tp.empty((1,), dtype=tp.float32, device="meta")
        sb = tp.empty((1,), dtype=tp.float32, device="meta")
        offs = tp.empty((4,), dtype=tp.int32, device="meta")
        out = tp.functional._scaled_grouped_mm(
            a, b, sa, sb, offs=offs, out_dtype=tp.bfloat16
        )
        assert out.device.type == "meta"
        assert tuple(out.shape) == (32, 32)
        assert out.dtype == tp.bfloat16


# =============================================================================
# 2. 2:4 Semi-Structured Sparsity (SM80 mma.sp + Tiled Fallback + FP8 + Scaled)
# =============================================================================


class TestSemiStructuredSparsity:
    @CUDA_ONLY
    @pytest.mark.parametrize(
        "dtype,out_dtype,rtol,atol",
        [
            (tp.float16, tp.float16, 2e-2, 2e-2),
            (tp.float16, tp.float32, 1e-2, 1e-2),
            (tp.bfloat16, tp.bfloat16, 5e-2, 5e-2),
            (tp.bfloat16, tp.float32, 2e-2, 2e-2),
            (tp.float32, tp.float32, 2e-2, 2e-2),
            (tp.int8, tp.int32, 0.0, 0.0),
            (tp.int8, tp.int8, 0.0, 0.0),
        ],
    )
    def test_cuda_sm80_aligned_mm_and_addmm(self, dtype, out_dtype, rtol, atol):
        """Exercise aligned SM80 sparse GEMM path (rows=64, cols=128, out_cols=64)."""
        rows, cols, out_cols = 64, 128, 64
        dense_a = _make_24_sparse_dense(rows, cols, dtype, "cuda", seed=301)
        tp.manual_seed(302)
        if dtype == tp.int8:
            dense_b = tp.randint(-2, 3, (cols, out_cols), dtype=tp.int8, device="cuda")
            if out_dtype == tp.int8:
                # Keep products well within int8 range so exact match holds.
                dense_a = dense_a.clamp(-1, 1)
                dense_b = dense_b.clamp(-1, 1)
        else:
            dense_b = (tp.randn((cols, out_cols), dtype=tp.float32, device="cuda") * 0.25).to(dtype)

        packed, meta = tp._C._to_sparse_semi_structured(dense_a)
        recon = tp._C._sparse_semi_structured_to_dense(packed, meta)
        _assert_close(recon, dense_a, rtol=0.0, atol=0.0)

        got = tp._C._sparse_semi_structured_mm(packed, meta, dense_b, out_dtype=out_dtype)
        ref = (recon.to(tp.float32) @ dense_b.to(tp.float32)).to(out_dtype)
        _assert_close(got, ref, rtol=rtol, atol=atol)

        # Verify column-broadcast bias[row] with non-trivial alpha and beta.
        if dtype != tp.int8 or out_dtype == tp.int32:
            if out_dtype == tp.int32:
                bias = tp.arange(rows, dtype=tp.int32, device="cuda") - 30
                alpha, beta = 2.0, 3.0
            else:
                bias = tp.linspace(-1.5, 1.5, rows, dtype=tp.float32, device="cuda").to(out_dtype)
                alpha, beta = 1.5, 0.75
            got_addmm = tp._C._sparse_semi_structured_addmm(
                bias, packed, meta, dense_b, alpha=alpha, beta=beta, out_dtype=out_dtype
            )
            ref_addmm = (
                alpha * (recon.to(tp.float32) @ dense_b.to(tp.float32))
                + beta * bias.to(tp.float32).unsqueeze(1)
            ).to(out_dtype)
            _assert_close(got_addmm, ref_addmm, rtol=rtol, atol=atol)

    @CUDA_ONLY
    @pytest.mark.parametrize("shape", [(17, 32, 19), (35, 64, 37)])
    def test_cuda_tiled_fallback_unaligned(self, shape):
        """Exercise the 32x32 shared-memory tiled fallback across partial tiles."""
        rows, cols, out_cols = shape
        dense_a = _make_24_sparse_dense(rows, cols, tp.float16, "cuda", seed=310)
        tp.manual_seed(311)
        dense_b = (tp.randn((cols, out_cols), dtype=tp.float32, device="cuda") * 0.25).to(tp.float16)
        bias = tp.linspace(-1.0, 2.0, rows, dtype=tp.float32, device="cuda").to(tp.float16)

        packed, meta = tp._C._to_sparse_semi_structured(dense_a)
        recon = tp._C._sparse_semi_structured_to_dense(packed, meta)
        got = tp._C._sparse_semi_structured_addmm(
            bias, packed, meta, dense_b, alpha=1.25, beta=0.5, out_dtype=tp.float16
        )
        ref = (
            1.25 * (recon.to(tp.float32) @ dense_b.to(tp.float32))
            + 0.5 * bias.to(tp.float32).unsqueeze(1)
        ).to(tp.float16)
        _assert_close(got, ref, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("fp8_dtype", [tp.float8_e4m3fn, tp.float8_e5m2])
    def test_semi_structured_fp8_full_ops(self, device, fp8_dtype):
        rows, cols, out_cols = 32, 64, 32
        dense_a = _make_24_sparse_dense(rows, cols, fp8_dtype, device, seed=320)
        tp.manual_seed(321)
        dense_b = (tp.randn((cols, out_cols), dtype=tp.float32, device=device) * 0.25).to(fp8_dtype)
        dense_left = (tp.randn((16, rows), dtype=tp.float32, device=device) * 0.25).to(fp8_dtype)

        packed, meta = tp._C._to_sparse_semi_structured(dense_a)
        assert meta.dtype == tp.int32
        recon = tp._C._sparse_semi_structured_to_dense(packed, meta)
        _assert_close(recon, dense_a, rtol=0.0, atol=0.0)

        for out_dt in (tp.float32, tp.bfloat16, tp.float16, fp8_dtype):
            got = tp._C._sparse_semi_structured_mm(packed, meta, dense_b, out_dtype=out_dt)
            ref = (recon.to(tp.float32) @ dense_b.to(tp.float32)).to(out_dt)
            tol = 0.2 if out_dt == fp8_dtype else 5e-2
            _assert_close(got, ref, rtol=tol, atol=tol)

        got_right = tp._C._sparse_semi_structured_mm_right(
            dense_left, packed, meta, out_dtype=tp.float32
        )
        ref_right = dense_left.to(tp.float32) @ recon.to(tp.float32)
        _assert_close(got_right, ref_right, rtol=5e-2, atol=5e-2)

        bias = tp.linspace(-0.5, 0.5, rows, dtype=tp.float32, device=device)
        got_addmm = tp._C._sparse_semi_structured_addmm(
            bias, packed, meta, dense_b, alpha=1.5, beta=0.5, out_dtype=tp.float32
        )
        ref_addmm = 1.5 * (recon.to(tp.float32) @ dense_b.to(tp.float32)) + 0.5 * bias.unsqueeze(1)
        _assert_close(got_addmm, ref_addmm, rtol=5e-2, atol=5e-2)

        grad = (tp.randn((rows, cols), dtype=tp.float32, device=device) * 0.5).to(fp8_dtype)
        masked_g = tp._C._sparse_semi_structured_mask_grad(grad, packed, meta)
        gathered_g = tp._C._sparse_semi_structured_gather_grad(grad, packed, meta)
        assert tuple(masked_g.shape) == (rows, cols)
        assert tuple(gathered_g.shape) == (rows, cols // 2)
        # Non-zero mask positions in recon must match masked_g.
        nz = recon.to(tp.float32) != 0
        _assert_close(
            masked_g.to(tp.float32) * nz.to(tp.float32),
            grad.to(tp.float32) * nz.to(tp.float32),
            rtol=1e-3,
            atol=1e-3,
        )

        # High-level SparseSemiStructuredTensor wrapper + .indices().
        sp = tp_sparse.to_sparse_semi_structured(dense_a)
        assert sp.dtype == fp8_dtype
        assert sp.indices().dtype == tp.int32

    @pytest.mark.parametrize("device", DEVICES)
    def test_semi_sparse_scaled_mm_bias_and_result_scale(self, device):
        """Verify semi_sparse_scaled_mm applies scale_a, scale_b, bias, scale_result, out_dtype."""
        rows, cols, out_cols = 32, 64, 32
        dense_a = _make_24_sparse_dense(rows, cols, tp.float8_e4m3fn, device, seed=330)
        tp.manual_seed(331)
        dense_b = (tp.randn((cols, out_cols), dtype=tp.float32, device=device) * 0.25).to(
            tp.float8_e4m3fn
        )
        sp_a = tp_sparse.to_sparse_semi_structured(dense_a)
        recon_a = sp_a.to_dense().to(tp.float32)

        scale_a = tp.tensor([0.75], dtype=tp.float32, device=device)
        scale_b = tp.tensor([1.25], dtype=tp.float32, device=device)
        bias = tp.linspace(-1.0, 1.0, out_cols, dtype=tp.float32, device=device)
        scale_result = tp.tensor([2.0], dtype=tp.float32, device=device)

        got = tp._scaled_mm(
            sp_a,
            dense_b,
            scale_a=scale_a,
            scale_b=scale_b,
            bias=bias,
            scale_result=scale_result,
            out_dtype=tp.bfloat16,
        )
        ref = (
            ((recon_a @ dense_b.to(tp.float32)) * scale_a * scale_b + bias)
            * scale_result
        ).to(tp.bfloat16)
        _assert_close(got, ref, rtol=5e-2, atol=5e-2)


# =============================================================================
# 3. CUDA Foreach MTA Fusion
# =============================================================================


class TestForeachMTA:
    @CUDA_ONLY
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_foreach_add_sub_tensor_mta(self, dtype):
        tp.manual_seed(401)
        xs = [tp.randn(s, dtype=dtype, device="cuda") for s in [(17,), (33, 5), (4, 8, 9)]]
        scalar_t = tp.tensor(1.75, dtype=tp.float32, device="cuda")

        got_add = tp._foreach_add(xs, scalar_t, alpha=2.0)
        got_sub = tp._foreach_sub(xs, scalar_t, alpha=0.5)
        for x, ga, gs in zip(xs, got_add, got_sub):
            _assert_close(ga, (x.to(tp.float32) + 2.0 * 1.75).to(dtype), rtol=2e-2, atol=2e-2)
            _assert_close(gs, (x.to(tp.float32) - 0.5 * 1.75).to(dtype), rtol=2e-2, atol=2e-2)

        xs_add = [x.clone() for x in xs]
        xs_sub = [x.clone() for x in xs]
        tp._foreach_add_(xs_add, scalar_t, alpha=2.0)
        tp._foreach_sub_(xs_sub, scalar_t, alpha=0.5)
        for ga, gi in zip(got_add, xs_add):
            _assert_close(gi, ga, rtol=1e-4, atol=1e-4)
        for gs, gi in zip(got_sub, xs_sub):
            _assert_close(gi, gs, rtol=1e-4, atol=1e-4)

    @CUDA_ONLY
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_foreach_addcmul_addcdiv_all_variants(self, dtype):
        tp.manual_seed(402)
        shapes = [(19,), (16, 17), (3, 7, 11)]
        xs = [tp.randn(s, dtype=dtype, device="cuda") for s in shapes]
        t1 = [tp.randn(s, dtype=dtype, device="cuda") for s in shapes]
        t2 = [(tp.randn(s, dtype=dtype, device="cuda").abs() + 0.5) for s in shapes]

        # 1) Scalar returning + inplace
        got_cm_s = tp._foreach_addcmul(xs, t1, t2, value=1.5)
        got_cd_s = tp._foreach_addcdiv(xs, t1, t2, value=-0.75)
        for x, a, b, cm, cd in zip(xs, t1, t2, got_cm_s, got_cd_s):
            ref_cm = (x.to(tp.float32) + 1.5 * a.to(tp.float32) * b.to(tp.float32)).to(dtype)
            ref_cd = (x.to(tp.float32) - 0.75 * a.to(tp.float32) / b.to(tp.float32)).to(dtype)
            _assert_close(cm, ref_cm, rtol=3e-2, atol=3e-2)
            _assert_close(cd, ref_cd, rtol=3e-2, atol=3e-2)

        # 2) ScalarList returning
        vals = [0.5, -1.25, 2.0]
        got_cm_sl = tp._foreach_addcmul(xs, t1, t2, vals)
        got_cd_sl = tp._foreach_addcdiv(xs, t1, t2, vals)
        for x, a, b, v, cm, cd in zip(xs, t1, t2, vals, got_cm_sl, got_cd_sl):
            ref_cm = (x.to(tp.float32) + v * a.to(tp.float32) * b.to(tp.float32)).to(dtype)
            ref_cd = (x.to(tp.float32) + v * a.to(tp.float32) / b.to(tp.float32)).to(dtype)
            _assert_close(cm, ref_cm, rtol=3e-2, atol=3e-2)
            _assert_close(cd, ref_cd, rtol=3e-2, atol=3e-2)

        # 3) Tensor scalar: BOTH 0-D CUDA scalar AND 1-D per-tensor CUDA scalar
        s0 = tp.tensor(1.5, dtype=tp.float32, device="cuda")
        s1 = tp.tensor(vals, dtype=tp.float32, device="cuda")
        for s_ten, ref_cm_list, ref_cd_list in [
            (s0, got_cm_s, tp._foreach_addcdiv(xs, t1, t2, value=1.5)),
            (s1, got_cm_sl, got_cd_sl),
        ]:
            got_cm_t = tp._foreach_addcmul(xs, t1, t2, s_ten)
            got_cd_t = tp._foreach_addcdiv(xs, t1, t2, s_ten)
            for g, r in zip(got_cm_t, ref_cm_list):
                _assert_close(g, r, rtol=2e-2, atol=2e-2)
            for g, r in zip(got_cd_t, ref_cd_list):
                _assert_close(g, r, rtol=2e-2, atol=2e-2)

            xc = [x.clone() for x in xs]
            xd = [x.clone() for x in xs]
            tp._foreach_addcmul_(xc, t1, t2, s_ten)
            tp._foreach_addcdiv_(xd, t1, t2, s_ten)
            for g, r in zip(xc, got_cm_t):
                _assert_close(g, r, rtol=1e-4, atol=1e-4)
            for g, r in zip(xd, got_cd_t):
                _assert_close(g, r, rtol=1e-4, atol=1e-4)

            # _out variants
            out_cm = [tp.empty_like(x) for x in xs]
            out_cd = [tp.empty_like(x) for x in xs]
            tp.ops.tp._foreach_addcmul.Tensor_out(xs, t1, t2, s_ten, out=out_cm)
            tp.ops.tp._foreach_addcdiv.Tensor_out(xs, t1, t2, s_ten, out=out_cd)
            for g, r in zip(out_cm, got_cm_t):
                _assert_close(g, r, rtol=1e-4, atol=1e-4)
            for g, r in zip(out_cd, got_cd_t):
                _assert_close(g, r, rtol=1e-4, atol=1e-4)

    @CUDA_ONLY
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    def test_foreach_lerp_variants(self, dtype):
        tp.manual_seed(403)
        shapes = [(21,), (15, 19), (2, 5, 13)]
        xs = [tp.randn(s, dtype=dtype, device="cuda") for s in shapes]
        ys = [tp.randn(s, dtype=dtype, device="cuda") for s in shapes]
        ws = [tp.rand(s, dtype=dtype, device="cuda") for s in shapes]

        # Scalar returning
        got_s = tp._foreach_lerp(xs, ys, 0.3)
        for x, y, g in zip(xs, ys, got_s):
            ref = (x.to(tp.float32) + 0.3 * (y.to(tp.float32) - x.to(tp.float32))).to(dtype)
            _assert_close(g, ref, rtol=2e-2, atol=2e-2)

        # ScalarList returning
        wlist = [0.2, 0.5, 0.8]
        got_sl = tp._foreach_lerp(xs, ys, wlist)
        for x, y, w, g in zip(xs, ys, wlist, got_sl):
            ref = (x.to(tp.float32) + w * (y.to(tp.float32) - x.to(tp.float32))).to(dtype)
            _assert_close(g, ref, rtol=2e-2, atol=2e-2)

        # List returning + inplace
        got_l = tp._foreach_lerp(xs, ys, ws)
        xs_ip = [x.clone() for x in xs]
        tp._foreach_lerp_(xs_ip, ys, ws)
        for x, y, w, g, gi in zip(xs, ys, ws, got_l, xs_ip):
            ref = (
                x.to(tp.float32)
                + w.to(tp.float32) * (y.to(tp.float32) - x.to(tp.float32))
            ).to(dtype)
            _assert_close(g, ref, rtol=2e-2, atol=2e-2)
            _assert_close(gi, g, rtol=1e-4, atol=1e-4)

    @CUDA_ONLY
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
    @pytest.mark.parametrize("ord_val", [1.0, 2.0, float("inf")])
    def test_foreach_norm_mta_l1_l2_linf(self, dtype, ord_val):
        tp.manual_seed(404)
        xs = [tp.randn(s, dtype=dtype, device="cuda") for s in [(13,), (256, 33), (8, 128)]]
        got = tp._foreach_norm(xs, ord=ord_val)
        for x, g in zip(xs, got):
            xf = x.detach().to("cpu").to(tp.float32)
            if ord_val == 1.0:
                ref = xf.abs().sum()
            elif ord_val == 2.0:
                ref = (xf * xf).sum().sqrt()
            else:
                ref = xf.abs().max()
            _assert_close(g.to(tp.float32), ref, rtol=3e-2, atol=3e-2)

    @CUDA_ONLY
    def test_foreach_norm_linf_nan_propagation(self):
        """LInf fused MTA norm must propagate NaN rather than swallowing it."""
        x_ok = tp.tensor([1.0, -3.5, 2.0], dtype=tp.float32, device="cuda")
        x_nan = tp.tensor([1.0, float("nan"), 5.0], dtype=tp.float32, device="cuda")
        n_ok, n_nan = tp._foreach_norm([x_ok, x_nan], ord=float("inf"))
        assert math.isclose(n_ok.item(), 3.5, rel_tol=1e-5)
        assert math.isnan(n_nan.item())


# =============================================================================
# 4. Vision CUDA BF16 + NmsKernels.cu Bugfix
# =============================================================================


class TestVisionCudaBF16AndNms:
    @CUDA_ONLY
    def test_deform_conv2d_bf16_fwd_bwd(self):
        tp.manual_seed(501)
        x_f32 = tp.randn((1, 2, 6, 6), dtype=tp.float32, device="cuda", requires_grad=True)
        w_f32 = tp.randn((3, 2, 3, 3), dtype=tp.float32, device="cuda", requires_grad=True)
        off_f32 = (tp.randn((1, 18, 4, 4), dtype=tp.float32, device="cuda") * 0.25).detach().requires_grad_(True)
        mask_f32 = tp.rand((1, 9, 4, 4), dtype=tp.float32, device="cuda", requires_grad=True)
        bias_f32 = tp.randn((3,), dtype=tp.float32, device="cuda", requires_grad=True)

        x_bf = x_f32.detach().to(tp.bfloat16).requires_grad_(True)
        w_bf = w_f32.detach().to(tp.bfloat16).requires_grad_(True)
        off_bf = off_f32.detach().to(tp.bfloat16).requires_grad_(True)
        mask_bf = mask_f32.detach().to(tp.bfloat16).requires_grad_(True)
        bias_bf = bias_f32.detach().to(tp.bfloat16).requires_grad_(True)

        y_f32 = vops.deform_conv2d(x_f32, off_f32, w_f32, bias=bias_f32, mask=mask_f32)
        y_bf = vops.deform_conv2d(x_bf, off_bf, w_bf, bias=bias_bf, mask=mask_bf)
        assert y_bf.dtype == tp.bfloat16
        _assert_close(y_bf.to(tp.float32), y_f32, rtol=5e-2, atol=5e-2)

        grad_out = tp.randn(tuple(y_f32.shape), dtype=tp.float32, device="cuda")
        y_f32.backward(grad_out)
        y_bf.backward(grad_out.to(tp.bfloat16))
        for g_bf, g_f32 in [
            (x_bf.grad, x_f32.grad),
            (w_bf.grad, w_f32.grad),
            (off_bf.grad, off_f32.grad),
            (mask_bf.grad, mask_f32.grad),
            (bias_bf.grad, bias_f32.grad),
        ]:
            assert g_bf.dtype == tp.bfloat16
            _assert_close(g_bf.to(tp.float32), g_f32, rtol=1e-1, atol=1e-1)

    @CUDA_ONLY
    def test_roi_align_bf16_fwd_bwd(self):
        tp.manual_seed(502)
        x_f32 = tp.randn((2, 4, 8, 8), dtype=tp.float32, device="cuda", requires_grad=True)
        rois_f32 = tp.tensor(
            [[0.0, 0.5, 0.5, 6.5, 6.5], [1.0, 1.0, 2.0, 7.0, 7.5]],
            dtype=tp.float32,
            device="cuda",
        )
        x_bf = x_f32.detach().to(tp.bfloat16).requires_grad_(True)
        rois_bf = rois_f32.to(tp.bfloat16)

        y_f32 = vops.roi_align(x_f32, rois_f32, (3, 3), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        y_bf = vops.roi_align(x_bf, rois_bf, (3, 3), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        assert y_bf.dtype == tp.bfloat16
        _assert_close(y_bf.to(tp.float32), y_f32, rtol=5e-2, atol=5e-2)

        g = tp.randn(tuple(y_f32.shape), dtype=tp.float32, device="cuda")
        y_f32.backward(g)
        y_bf.backward(g.to(tp.bfloat16))
        assert x_bf.grad.dtype == tp.bfloat16
        _assert_close(x_bf.grad.to(tp.float32), x_f32.grad, rtol=8e-2, atol=8e-2)

    @CUDA_ONLY
    def test_roi_pool_and_ps_roi_ops_bf16_fwd_bwd(self):
        tp.manual_seed(503)
        # Channels = 2 * 2 * 2 = 8 so PS-ROI ops with output_size=(2, 2) have C_out=2.
        x_f32 = tp.randn((2, 8, 8, 8), dtype=tp.float32, device="cuda", requires_grad=True)
        rois_f32 = tp.tensor(
            [[0.0, 0.0, 0.0, 6.0, 6.0], [1.0, 1.0, 1.0, 7.0, 7.0]],
            dtype=tp.float32,
            device="cuda",
        )
        rois_bf = rois_f32.to(tp.bfloat16)

        for name, fn in [
            ("roi_pool", lambda x, r: vops.roi_pool(x, r, (2, 2), spatial_scale=1.0)),
            ("ps_roi_pool", lambda x, r: vops.ps_roi_pool(x, r, 2, spatial_scale=1.0)),
            ("ps_roi_align", lambda x, r: vops.ps_roi_align(x, r, 2, spatial_scale=1.0, sampling_ratio=2)),
        ]:
            # Quantize reference input to BF16-representable values so discontinuous
            # max-pooling argmax indices match between FP32 and BF16.
            xa = x_f32.detach().to(tp.bfloat16).to(tp.float32).requires_grad_(True)
            xb = x_f32.detach().to(tp.bfloat16).requires_grad_(True)
            ya = fn(xa, rois_f32)
            yb = fn(xb, rois_bf)
            assert yb.dtype == tp.bfloat16, f"{name} output dtype mismatch"
            _assert_close(yb.to(tp.float32), ya, rtol=6e-2, atol=6e-2)

            g = tp.randn(tuple(ya.shape), dtype=tp.float32, device="cuda")
            ya.backward(g.to(tp.bfloat16).to(tp.float32))
            yb.backward(g.to(tp.bfloat16))
            assert xb.grad.dtype == tp.bfloat16, f"{name} grad dtype mismatch"
            _assert_close(xb.grad.to(tp.float32), xa.grad, rtol=1e-1, atol=1e-1)

    @CUDA_ONLY
    @pytest.mark.parametrize("dtype", [tp.float32, tp.float64, tp.float16, tp.bfloat16])
    def test_nms_and_box_iou_all_float_dtypes(self, dtype):
        """Ensure float16/bfloat16 are dispatched with proper storage types (no double* aliasing)."""
        boxes_f32 = tp.tensor(
            [
                [0.0, 0.0, 10.0, 10.0],
                [1.0, 1.0, 11.0, 11.0],
                [50.0, 50.0, 60.0, 60.0],
                [50.5, 50.5, 60.5, 60.5],
            ],
            dtype=tp.float32,
            device="cuda",
        )
        scores_f32 = tp.tensor([0.9, 0.8, 0.7, 0.6], dtype=tp.float32, device="cuda")

        ref_keep = vops.nms(boxes_f32, scores_f32, 0.5).to("cpu").tolist()
        got_keep = vops.nms(boxes_f32.to(dtype), scores_f32.to(dtype), 0.5).to("cpu").tolist()
        assert got_keep == ref_keep == [0, 2]

        ref_iou = tp.functional.box_iou(boxes_f32, boxes_f32)
        got_iou = tp.functional.box_iou(boxes_f32.to(dtype), boxes_f32.to(dtype))
        assert got_iou.dtype == dtype
        _assert_close(got_iou.to(tp.float32), ref_iou, rtol=2e-2, atol=2e-2)

    @CUDA_ONLY
    def test_nms_and_box_iou_invalid_dtype_raises_type_error(self):
        boxes_i32 = tp.tensor([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=tp.int32, device="cuda")
        scores_i32 = tp.tensor([1, 2], dtype=tp.int32, device="cuda")
        with pytest.raises(TypeError):
            vops.nms(boxes_i32, scores_i32, 0.5)
        with pytest.raises(TypeError):
            tp.functional.box_iou(boxes_i32, boxes_i32)


# =============================================================================
# 5. BatchingKernels / vmap: Randomness, batch_size == 0, and 13 Batch Rules
# =============================================================================


class TestVmapRandomnessAndBatchRules:
    @pytest.mark.parametrize("device", DEVICES)
    def test_vmap_randomness_error_same_different(self, device):
        B = 4
        x = tp.ones((B, 64), dtype=tp.float32, device=device)
        probs = tp.full((B, 64), 0.5, dtype=tp.float32, device=device)
        rates = tp.full((B, 64), 3.0, dtype=tp.float32, device=device)
        means = tp.zeros((B, 64), dtype=tp.float32, device=device)
        stds = tp.ones((B, 64), dtype=tp.float32, device=device)
        weights = tp.ones((B, 16), dtype=tp.float32, device=device)

        batched_same_cases = [
            ("dropout", lambda t: F.dropout(t, p=0.5, training=True), x),
            ("native_dropout", lambda t: tp.ops.tp.native_dropout(t, 0.5, True)[0], x),
            ("bernoulli_p", lambda t: tp.ops.tp.bernoulli.p(t, 0.5), x),
            ("normal_tf", lambda t: tp.normal(t, 1.0), means),
            ("normal_ft", lambda t: tp.normal(0.0, t), stds),
            ("normal_tt", lambda t: tp.normal(t, tp.ones_like(t)), means),
            (
                "normal_ff",
                lambda t: t + tp.normal(0.0, 1.0, size=(64,), device=t.device),
                means,
            ),
            ("uniform_", lambda t: t.clone().uniform_(0.0, 1.0), x),
            ("normal_", lambda t: t.clone().normal_(0.0, 1.0), x),
        ]

        for name, fn, arg in batched_same_cases:
            with pytest.raises(RuntimeError):
                tp.vmap(fn, randomness="error")(arg)

            tp.manual_seed(600)
            out_same = tp.vmap(fn, randomness="same")(arg)
            assert tuple(out_same.shape)[0] == B, f"{name} same shape"
            # For inputs that are identical across the batch, randomness="same"
            # must produce identical slices for all batch items.
            for b in range(1, B):
                _assert_close(out_same[b], out_same[0], rtol=0.0, atol=0.0)

            tp.manual_seed(601)
            out_diff = tp.vmap(fn, randomness="different")(arg)
            assert tuple(out_diff.shape)[0] == B, f"{name} diff shape"
            any_diff = any(
                not tp.equal(out_diff[b].to("cpu"), out_diff[0].to("cpu"))
                for b in range(1, B)
            )
            assert any_diff, f"{name} randomness='different' produced identical rows"

        # Distribution-parameter ops reject randomness="same" when the parameter
        # tensor itself is batched, and support unbatched parameters under "same"
        # as well as batched parameters under "different".
        param_random_cases = [
            ("bernoulli", lambda t: tp.bernoulli(t), probs, probs[0]),
            ("poisson", lambda t: tp.poisson(t), rates, rates[0]),
            ("multinomial", lambda t: tp.multinomial(t, 8, replacement=True), weights, weights[0]),
        ]
        for name, fn, batched_arg, unbatched_arg in param_random_cases:
            with pytest.raises(RuntimeError):
                tp.vmap(fn, randomness="error")(batched_arg)

            with pytest.raises(RuntimeError):
                tp.vmap(fn, randomness="same")(batched_arg)

            tp.manual_seed(600)
            out_same = tp.vmap(
                lambda dummy, p: fn(p) + dummy * 0, in_dims=(0, None), randomness="same"
            )(tp.zeros((B, 1), dtype=tp.float32, device=device), unbatched_arg)
            assert tuple(out_same.shape)[0] == B, f"{name} unbatched same shape"
            for b in range(1, B):
                _assert_close(out_same[b], out_same[0], rtol=0.0, atol=0.0)

            tp.manual_seed(601)
            out_diff = tp.vmap(fn, randomness="different")(batched_arg)
            assert tuple(out_diff.shape)[0] == B, f"{name} diff shape"
            any_diff = any(
                not tp.equal(out_diff[b].to("cpu"), out_diff[0].to("cpu"))
                for b in range(1, B)
            )
            assert any_diff, f"{name} randomness='different' produced identical rows"

    @pytest.mark.parametrize("device", DEVICES)
    def test_vmap_sdpa_dropout_randomness(self, device):
        tp.manual_seed(610)
        q = tp.randn((3, 2, 8, 16), dtype=tp.float32, device=device)
        k = tp.randn((3, 2, 8, 16), dtype=tp.float32, device=device)
        v = tp.randn((3, 2, 8, 16), dtype=tp.float32, device=device)

        # dropout_p == 0.0 is deterministic and must succeed under randomness="error".
        out_det = tp.vmap(
            lambda qq, kk, vv: F.scaled_dot_product_attention(qq, kk, vv, dropout_p=0.0),
            randomness="error",
        )(q, k, v)
        assert tuple(out_det.shape) == (3, 2, 8, 16)

        # dropout_p > 0.0 must raise under randomness="error" and succeed under "different".
        with pytest.raises(RuntimeError):
            tp.vmap(
                lambda qq, kk, vv: F.scaled_dot_product_attention(qq, kk, vv, dropout_p=0.2),
                randomness="error",
            )(q, k, v)

        out_drop = tp.vmap(
            lambda qq, kk, vv: F.scaled_dot_product_attention(qq, kk, vv, dropout_p=0.2),
            randomness="different",
        )(q, k, v)
        assert tuple(out_drop.shape) == (3, 2, 8, 16)

    @pytest.mark.parametrize("device", DEVICES)
    def test_vmap_batch_size_zero_boxed_fallback(self, device):
        """Empty batch dim (batch_size == 0) in boxed fallback infers [0, S...] via Meta."""
        x = tp.empty((0, 4, 5), dtype=tp.float32, device=device)
        out_lce = tp.vmap(lambda t: tp.logcumsumexp(t, dim=-1))(x)
        assert tuple(out_lce.shape) == (0, 4, 5)
        assert out_lce.dtype == tp.float32
        assert out_lce.device.type == device

        out_diff = tp.vmap(lambda t: tp.diff(t, dim=-1))(x)
        assert tuple(out_diff.shape) == (0, 4, 4)
        assert out_diff.dtype == tp.float32
        assert out_diff.device.type == device

    @pytest.mark.parametrize("device", DEVICES)
    def test_vmap_addmm_and_baddbmm(self, device):
        tp.manual_seed(620)
        B = 4
        s = tp.randn((B, 3, 5), device=device)
        m1 = tp.randn((B, 3, 4), device=device)
        m2 = tp.randn((B, 4, 5), device=device)

        got = tp.vmap(lambda a, b, c: tp.addmm(a, b, c, beta=0.5, alpha=1.5))(s, m1, m2)
        ref = tp.stack([tp.addmm(s[i], m1[i], m2[i], beta=0.5, alpha=1.5) for i in range(B)])
        _assert_close(got, ref, rtol=1e-4, atol=1e-4)

        # Mixed batched/unbatched addmm
        s_u = tp.randn((3, 5), device=device)
        m2_u = tp.randn((4, 5), device=device)
        got_mix = tp.vmap(lambda b: tp.addmm(s_u, b, m2_u, beta=0.7, alpha=1.2))(m1)
        ref_mix = tp.stack([tp.addmm(s_u, m1[i], m2_u, beta=0.7, alpha=1.2) for i in range(B)])
        _assert_close(got_mix, ref_mix, rtol=1e-4, atol=1e-4)

        # baddbmm
        sb = tp.randn((B, 2, 3, 5), device=device)
        b1 = tp.randn((B, 2, 3, 4), device=device)
        b2 = tp.randn((B, 2, 4, 5), device=device)
        got_b = tp.vmap(lambda a, b, c: tp.baddbmm(a, b, c, beta=0.25, alpha=2.0))(sb, b1, b2)
        ref_b = tp.stack([tp.baddbmm(sb[i], b1[i], b2[i], beta=0.25, alpha=2.0) for i in range(B)])
        _assert_close(got_b, ref_b, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", DEVICES)
    def test_vmap_masked_fill_scalar_and_tensor(self, device):
        tp.manual_seed(621)
        B = 4
        x = tp.randn((B, 3, 5), device=device)
        mask = tp.randn((B, 3, 5), device=device) > 0
        vals = tp.tensor([10.0, 20.0, 30.0, 40.0], device=device)

        got_s = tp.vmap(lambda a, m: a.masked_fill(m, -9.0))(x, mask)
        ref_s = tp.stack([x[i].masked_fill(mask[i], -9.0) for i in range(B)])
        _assert_close(got_s, ref_s, rtol=0.0, atol=0.0)

        got_t = tp.vmap(lambda a, m, v: a.masked_fill(m, v))(x, mask, vals)
        ref_t = tp.stack([x[i].masked_fill(mask[i], vals[i]) for i in range(B)])
        _assert_close(got_t, ref_t, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("device", DEVICES)
    def test_vmap_topk_sort_diagonal_triu(self, device):
        tp.manual_seed(622)
        B = 3
        x = tp.randn((B, 4, 6), device=device)

        # topk
        gv, gi = tp.vmap(lambda t: tp.topk(t, k=3, dim=-1, largest=True, sorted=True))(x)
        rv = tp.stack([tp.topk(x[i], k=3, dim=-1)[0] for i in range(B)])
        ri = tp.stack([tp.topk(x[i], k=3, dim=-1)[1] for i in range(B)])
        _assert_close(gv, rv, rtol=0.0, atol=0.0)
        _assert_close(gi, ri, rtol=0.0, atol=0.0)

        # sort and sort.stable
        sv, si = tp.vmap(lambda t: tp.sort(t, dim=0, descending=True))(x)
        rsv = tp.stack([tp.sort(x[i], dim=0, descending=True)[0] for i in range(B)])
        ref_sort_idx = tp.stack([tp.sort(x[i], dim=0, descending=True)[1] for i in range(B)])
        _assert_close(sv, rsv, rtol=0.0, atol=0.0)
        _assert_close(si, ref_sort_idx, rtol=0.0, atol=0.0)

        ties = tp.tensor(
            [[[1.0, 2.0, 1.0, 2.0]], [[3.0, 1.0, 3.0, 1.0]], [[0.0, 0.0, 0.0, 0.0]]],
            device=device,
        )
        stv, sti = tp.vmap(lambda t: tp.sort(t, dim=-1, stable=True))(ties)
        rsti = tp.stack([tp.sort(ties[i], dim=-1, stable=True)[1] for i in range(B)])
        _assert_close(sti, rsti, rtol=0.0, atol=0.0)

        # diagonal
        gd = tp.vmap(lambda t: tp.diagonal(t, offset=1, dim1=-2, dim2=-1))(x)
        rd = tp.stack([tp.diagonal(x[i], offset=1, dim1=-2, dim2=-1) for i in range(B)])
        _assert_close(gd, rd, rtol=0.0, atol=0.0)

        # triu
        gt = tp.vmap(lambda t: tp.triu(t, diagonal=-1))(x)
        rt = tp.stack([tp.triu(x[i], diagonal=-1) for i in range(B)])
        _assert_close(gt, rt, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("device", DEVICES)
    def test_vmap_einsum_explicit_implicit_ellipsis_mixed(self, device):
        tp.manual_seed(623)
        B = 4
        a = tp.randn((B, 3, 5), device=device)
        b = tp.randn((B, 5, 4), device=device)
        w = tp.randn((5, 4), device=device)

        # Explicit equation
        got_exp = tp.vmap(lambda x, y: tp.einsum("ij,jk->ik", x, y))(a, b)
        ref_exp = tp.stack([tp.einsum("ij,jk->ik", a[i], b[i]) for i in range(B)])
        _assert_close(got_exp, ref_exp, rtol=1e-4, atol=1e-4)

        # Implicit equation
        got_imp = tp.vmap(lambda x, y: tp.einsum("ij,jk", x, y))(a, b)
        ref_imp = tp.stack([tp.einsum("ij,jk", a[i], b[i]) for i in range(B)])
        _assert_close(got_imp, ref_imp, rtol=1e-4, atol=1e-4)

        # Ellipsis equation
        a4 = tp.randn((B, 2, 3, 5), device=device)
        b4 = tp.randn((B, 2, 5, 4), device=device)
        got_ell = tp.vmap(lambda x, y: tp.einsum("...ij,...jk->...ik", x, y))(a4, b4)
        ref_ell = tp.stack([tp.einsum("...ij,...jk->...ik", a4[i], b4[i]) for i in range(B)])
        _assert_close(got_ell, ref_ell, rtol=1e-4, atol=1e-4)

        # Mixed batched + unbatched operand
        got_mix = tp.vmap(lambda x: tp.einsum("ij,jk->ik", x, w))(a)
        ref_mix = tp.stack([tp.einsum("ij,jk->ik", a[i], w) for i in range(B)])
        _assert_close(got_mix, ref_mix, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", DEVICES)
    def test_vmap_inplace_add_mul_fill_zero(self, device):
        tp.manual_seed(624)
        B = 4
        x = tp.randn((B, 3, 5), device=device)
        y = tp.randn((B, 3, 5), device=device)
        vals = tp.tensor([1.0, 2.0, 3.0, 4.0], device=device)

        # add_ (Tensor & Scalar)
        got_add_t = tp.vmap(lambda a, b: a.clone().add_(b, alpha=2.0))(x, y)
        _assert_close(got_add_t, x + 2.0 * y, rtol=1e-5, atol=1e-5)

        got_add_s = tp.vmap(lambda a: a.clone().add_(3.0, alpha=0.5))(x)
        _assert_close(got_add_s, x + 1.5, rtol=1e-5, atol=1e-5)

        # mul_ (Tensor & Scalar)
        got_mul_t = tp.vmap(lambda a, b: a.clone().mul_(b))(x, y)
        _assert_close(got_mul_t, x * y, rtol=1e-5, atol=1e-5)

        got_mul_s = tp.vmap(lambda a: a.clone().mul_(2.5))(x)
        _assert_close(got_mul_s, x * 2.5, rtol=1e-5, atol=1e-5)

        # fill_ (Scalar & batched Tensor)
        got_fill_s = tp.vmap(lambda a: a.clone().fill_(7.0))(x)
        _assert_close(got_fill_s, tp.full_like(x, 7.0), rtol=0.0, atol=0.0)

        got_fill_t = tp.vmap(lambda a, v: a.clone().fill_(v))(x, vals)
        ref_fill_t = vals.reshape(B, 1, 1).expand(B, 3, 5)
        _assert_close(got_fill_t, ref_fill_t, rtol=0.0, atol=0.0)

        # zero_
        got_zero = tp.vmap(lambda a: a.clone().zero_())(x)
        _assert_close(got_zero, tp.zeros_like(x), rtol=0.0, atol=0.0)

        # Mutating an unbatched tensor with a batched RHS must raise RuntimeError.
        unbatched = tp.zeros((3, 5), device=device)
        with pytest.raises(RuntimeError):
            tp.vmap(lambda b: unbatched.add_(b))(y)
