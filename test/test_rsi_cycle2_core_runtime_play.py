"""RSI Cycle 2 Track 2A tests: core runtime, autograd thread safety / sparse grad
accumulation, saved-tensor leaf preservation, NCCL FP8/complex collectives,
exact C++ profiler FLOPs, and .play C11 runtime hardening & dynamic shapes.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from datetime import timedelta

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.export as tp_export
from tensorplay.compiler.backends.stax.aot_package import (
    build_package,
    load_package,
)
from tensorplay.export.dynamic_shapes import Dim
from tensorplay.export.play import compile_play, load_play
from tensorplay import profiler as tp_prof

requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA runtime is not available"
)


# ---------------------------------------------------------------------------
# 1. Autograd thread safety: concurrent backward & lazy accumulator creation
# ---------------------------------------------------------------------------


class TestAutogradThreadSafety:
    def test_concurrent_backward_shared_leaf_exact_sum(self):
        num_threads = 8
        iters_per_thread = 16
        w = tp.ones(8, 8, dtype=tp.float32, requires_grad=True)
        barrier = threading.Barrier(num_threads)
        errors: list[BaseException] = []

        # Deterministic per-thread inputs so the exact analytical sum is known.
        inputs = [
            tp.full((4, 8), float(t + 1), dtype=tp.float32)
            for t in range(num_threads)
        ]

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                x = inputs[tid]
                for _ in range(iters_per_thread):
                    y = (x @ w).sum()
                    y.backward()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(tid,))
            for tid in range(num_threads)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert not errors, f"Worker thread error(s): {errors}"
        # Each call contributes d/dw sum(x @ w) = x^T @ ones(4, 8) = 4 * (tid + 1)
        expected_val = sum(
            iters_per_thread * 4.0 * float(tid + 1)
            for tid in range(num_threads)
        )
        expected = tp.full((8, 8), expected_val, dtype=tp.float32)
        assert w.grad is not None
        assert tp.allclose(w.grad, expected, atol=1e-4, rtol=1e-4)

    def test_concurrent_lazy_grad_accumulator_creation(self):
        num_threads = 8
        x = tp.randn(6, 6, dtype=tp.float32, requires_grad=True)
        barrier = threading.Barrier(num_threads)
        results: list[tp.Tensor | None] = [None] * num_threads
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                scale = float(tid + 1)
                barrier.wait()
                y = (x * scale).sum()
                (gx,) = tp.autograd.grad(y, x)
                results[tid] = gx
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(tid,))
            for tid in range(num_threads)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert not errors, f"Worker thread error(s): {errors}"
        for tid in range(num_threads):
            expected = tp.full((6, 6), float(tid + 1), dtype=tp.float32)
            assert results[tid] is not None
            assert tp.allclose(results[tid], expected)


# ---------------------------------------------------------------------------
# 2. Sparse / compressed / mixed gradient accumulation
# ---------------------------------------------------------------------------


class _InjectGradFn(tp.autograd.Function):
    @staticmethod
    def forward(ctx, x, grad_to_return):
        ctx.grad_to_return = grad_to_return
        return x.sum()

    @staticmethod
    def backward(ctx, grad_output):
        return ctx.grad_to_return, None


def _make_coo(rows: list[int], cols: list[int], vals: list[float], shape=(4, 4), device="cpu"):
    indices = tp.tensor([rows, cols], dtype=tp.int64, device=device)
    values = tp.tensor(vals, dtype=tp.float32, device=device)
    return tp.sparse_coo_tensor(indices, values, size=list(shape)).coalesce()


class TestSparseCompressedGradAccumulation:
    @pytest.mark.parametrize(
        "device",
        ["cpu"] + (["cuda"] if tp.cuda.is_available() else []),
    )
    def test_coo_plus_coo_and_mixed_sparse_dense(self, device):
        g_coo1 = _make_coo([0, 2], [1, 3], [2.0, -1.5], (4, 4), device=device)
        g_coo2 = _make_coo([0, 1], [1, 2], [3.0, 4.0], (4, 4), device=device)
        g_dense = tp.full((4, 4), 0.5, dtype=tp.float32, device=device)

        # COO + COO remains sparse COO with summed values.
        w1 = tp.zeros(4, 4, dtype=tp.float32, device=device, requires_grad=True)
        _InjectGradFn.apply(w1, g_coo1).backward()
        _InjectGradFn.apply(w1, g_coo2).backward()
        assert w1.grad is not None and w1.grad.is_sparse
        assert tp.allclose(
            w1.grad.to_dense(), g_coo1.to_dense() + g_coo2.to_dense()
        )

        # Sparse COO grad followed by dense grad -> dense out-of-place sum.
        w2 = tp.zeros(4, 4, dtype=tp.float32, device=device, requires_grad=True)
        _InjectGradFn.apply(w2, g_coo1).backward()
        assert w2.grad is not None and w2.grad.is_sparse
        _InjectGradFn.apply(w2, g_dense).backward()
        assert w2.grad is not None and not w2.grad.is_sparse
        assert tp.allclose(w2.grad, g_coo1.to_dense() + g_dense)

        # Dense grad followed by sparse COO grad -> dense in-place sum.
        w3 = tp.zeros(4, 4, dtype=tp.float32, device=device, requires_grad=True)
        _InjectGradFn.apply(w3, g_dense).backward()
        orig_ptr = w3.grad.data_ptr()
        _InjectGradFn.apply(w3, g_coo1).backward()
        assert w3.grad is not None and not w3.grad.is_sparse
        assert w3.grad.data_ptr() == orig_ptr
        assert tp.allclose(w3.grad, g_dense + g_coo1.to_dense())

    @pytest.mark.parametrize(
        "device",
        ["cpu"] + (["cuda"] if tp.cuda.is_available() else []),
    )
    def test_compressed_csr_grad_accumulation_all_pairs(self, device):
        g_coo1 = _make_coo([0, 2], [1, 3], [1.5, 2.5], (4, 4), device=device)
        g_coo2 = _make_coo([1, 2], [0, 3], [3.0, -0.5], (4, 4), device=device)
        g_csr1 = g_coo1.to_dense().to_sparse_csr()
        g_csr2 = g_coo2.to_dense().to_sparse_csr()
        g_dense = tp.ones(4, 4, dtype=tp.float32, device=device)

        # CSR + CSR
        w_cc = tp.zeros(4, 4, dtype=tp.float32, device=device, requires_grad=True)
        _InjectGradFn.apply(w_cc, g_csr1).backward()
        _InjectGradFn.apply(w_cc, g_csr2).backward()
        assert tp.allclose(
            w_cc.grad.to_dense() if w_cc.grad.is_sparse else w_cc.grad,
            g_coo1.to_dense() + g_coo2.to_dense(),
        )

        # CSR + COO
        w_co = tp.zeros(4, 4, dtype=tp.float32, device=device, requires_grad=True)
        _InjectGradFn.apply(w_co, g_csr1).backward()
        _InjectGradFn.apply(w_co, g_coo2).backward()
        assert tp.allclose(
            w_co.grad.to_dense() if w_co.grad.is_sparse else w_co.grad,
            g_coo1.to_dense() + g_coo2.to_dense(),
        )

        # COO + CSR
        w_oc = tp.zeros(4, 4, dtype=tp.float32, device=device, requires_grad=True)
        _InjectGradFn.apply(w_oc, g_coo1).backward()
        _InjectGradFn.apply(w_oc, g_csr2).backward()
        assert tp.allclose(
            w_oc.grad.to_dense() if w_oc.grad.is_sparse else w_oc.grad,
            g_coo1.to_dense() + g_coo2.to_dense(),
        )

        # CSR + Dense
        w_cd = tp.zeros(4, 4, dtype=tp.float32, device=device, requires_grad=True)
        _InjectGradFn.apply(w_cd, g_csr1).backward()
        _InjectGradFn.apply(w_cd, g_dense).backward()
        assert not w_cd.grad.is_sparse
        assert tp.allclose(w_cd.grad, g_coo1.to_dense() + g_dense)

        # Dense + CSR (in-place into dense grad buffer)
        w_dc = tp.zeros(4, 4, dtype=tp.float32, device=device, requires_grad=True)
        _InjectGradFn.apply(w_dc, g_dense).backward()
        orig_ptr = w_dc.grad.data_ptr()
        _InjectGradFn.apply(w_dc, g_csr1).backward()
        assert not w_dc.grad.is_sparse
        assert w_dc.grad.data_ptr() == orig_ptr
        assert tp.allclose(w_dc.grad, g_dense + g_coo1.to_dense())

    def test_channels_last_param_accepts_sparse_grad_without_repack(self):
        w = (
            tp.zeros(2, 3, 4, 4, dtype=tp.float32)
            .to(memory_format=tp.channels_last)
            .detach()
            .requires_grad_(True)
        )
        indices = tp.tensor([[0, 1], [1, 2], [2, 0], [3, 1]], dtype=tp.int64)
        values = tp.tensor([2.0, -3.0], dtype=tp.float32)
        g_sparse = tp.sparse_coo_tensor(indices, values, size=[2, 3, 4, 4]).coalesce()
        _InjectGradFn.apply(w, g_sparse).backward()
        assert w.grad is not None and w.grad.is_sparse
        assert tp.allclose(w.grad.to_dense(), g_sparse.to_dense())


# ---------------------------------------------------------------------------
# 3. SavedFunctionValues::unpack() leaf preservation under saved_tensors_hooks
# ---------------------------------------------------------------------------


class TestSavedFunctionValuesLeafFix:
    def test_custom_function_unpacked_leaf_stays_leaf_under_hooks(self):
        observed: dict[str, object] = {}

        class _ScaleSquare(tp.autograd.Function):
            @staticmethod
            def forward(ctx, leaf_in, non_leaf_in):
                ctx.save_for_backward(leaf_in, non_leaf_in)
                return (leaf_in * leaf_in + non_leaf_in).sum()

            @staticmethod
            def backward(ctx, grad_output):
                saved_leaf, saved_non_leaf = ctx.saved_tensors
                observed["leaf_is_leaf"] = saved_leaf.is_leaf
                observed["leaf_requires_grad"] = saved_leaf.requires_grad
                observed["leaf_grad_fn"] = saved_leaf.grad_fn
                observed["non_leaf_is_leaf"] = saved_non_leaf.is_leaf
                observed["non_leaf_requires_grad"] = saved_non_leaf.requires_grad
                observed["non_leaf_grad_fn"] = saved_non_leaf.grad_fn
                return 2.0 * saved_leaf * grad_output, tp.ones_like(saved_non_leaf) * grad_output

        packed_store: list[tp.Tensor] = []

        def pack_hook(t: tp.Tensor):
            idx = len(packed_store)
            packed_store.append(t.clone())
            return idx

        def unpack_hook(idx: int) -> tp.Tensor:
            return packed_store[idx]

        x = tp.tensor([1.0, 2.0, 3.0], dtype=tp.float32, requires_grad=True)
        z = tp.tensor([0.5, -1.0, 2.0], dtype=tp.float32, requires_grad=True)
        y = z * 3.0  # non-leaf

        with tp.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            out = _ScaleSquare.apply(x, y)

        # Double backward verifies the unpacked leaf routes gradients back to x.
        (gx, gz) = tp.autograd.grad(out, (x, z), create_graph=True)
        assert observed["leaf_is_leaf"] is True
        assert observed["leaf_requires_grad"] is True
        assert observed["leaf_grad_fn"] is None
        assert observed["non_leaf_is_leaf"] is False
        assert observed["non_leaf_requires_grad"] is True
        assert observed["non_leaf_grad_fn"] is not None

        assert tp.allclose(gx, 2.0 * x)
        assert tp.allclose(gz, tp.full_like(z, 3.0))

        # Second derivative w.r.t. x should be 2.0 everywhere.
        (g2x,) = tp.autograd.grad(gx.sum(), x)
        assert tp.allclose(g2x, tp.full_like(x, 2.0))


# ---------------------------------------------------------------------------
# 4. ProcessGroupNCCL FP8 & Complex64/128 collectives
# ---------------------------------------------------------------------------


@requires_cuda
class TestNCCLFp8AndComplex:
    def test_single_rank_complex_and_fp8_collectives(self, tmp_path):
        if sys.platform != "linux" or not tp.version.cuda:
            pytest.skip("NCCL collectives require Linux CUDA build")
        dist.init_process_group(
            backend="nccl",
            init_method=f"file://{tmp_path / 'nccl_fp8_complex_rdzv'}",
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=30),
        )
        try:
            native = dist.group.WORLD.comm
            assert native is not None

            # --- Complex64 & Complex128 ---
            for ctype in (tp.complex64, tp.complex128):
                real = tp.tensor([1.25, -2.5, 3.0, 0.5], device="cuda",
                                 dtype=tp.float32 if ctype == tp.complex64 else tp.float64)
                imag = tp.tensor([-0.5, 4.0, -1.5, 2.0], device="cuda",
                                 dtype=tp.float32 if ctype == tp.complex64 else tp.float64)
                c = tp.complex(real, imag)
                ref = c.clone()

                # Direct ProcessGroupNCCL all_reduce Sum & Avg
                native.all_reduce(c, dist.ReduceOp.SUM, False)
                assert tp.allclose(c, ref)
                native.all_reduce(c, dist.ReduceOp.AVG, False)
                assert tp.allclose(c, ref)

                # Non-reduction collectives: broadcast & all_gather
                native.broadcast(c, 0, False)
                assert tp.allclose(c, ref)
                gathered = tp.empty_like(c)
                native.all_gather(gathered, c, False)
                assert tp.allclose(gathered, ref)

                # Disallowed complex reductions must reject cleanly.
                for bad_op in (dist.ReduceOp.PRODUCT, dist.ReduceOp.MIN, dist.ReduceOp.MAX):
                    with pytest.raises((RuntimeError, ValueError)):
                        native.all_reduce(c, bad_op, False)

            # --- FP8 (float8_e4m3fn & float8_e5m2) ---
            for fp8_dtype in (tp.float8_e4m3fn, tp.float8_e5m2):
                src = tp.tensor([1.0, -2.0, 0.5, 3.0], dtype=tp.float32, device="cuda").to(fp8_dtype)
                ref_f32 = src.to(tp.float32)

                # Non-reduction collectives work across all NCCL versions.
                b = src.clone()
                native.broadcast(b, 0, False)
                assert tp.allclose(b.to(tp.float32), ref_f32)

                gathered = tp.empty_like(src)
                native.all_gather(gathered, src, False)
                assert tp.allclose(gathered.to(tp.float32), ref_f32)

                # Reduction collective: succeeds on NCCL >= 2.24, rejects cleanly otherwise.
                r = src.clone()
                try:
                    native.all_reduce(r, dist.ReduceOp.SUM, False)
                    assert tp.allclose(r.to(tp.float32), ref_f32)
                except RuntimeError as exc:
                    assert "NCCL 2.24" in str(exc)
        finally:
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 5. C++ profiler exact conv & modern op FLOPs
# ---------------------------------------------------------------------------


class TestProfilerExactFlops:
    def test_exact_conv2d_linear_and_sdpa_flops_end_to_end(self):
        # Strided valid-padded conv2d:
        # input (2, 3, 10, 10), weight (8, 3, 3, 3), stride=2, padding=0 -> out (2, 8, 4, 4)
        x_conv = tp.randn(2, 3, 10, 10)
        w_conv = tp.randn(8, 3, 3, 3)
        with tp_prof.profile(record_shapes=True, with_flops=True) as prof:
            y_conv = tp.nn.functional.conv2d(x_conv, w_conv, stride=2, padding=0)
        assert tuple(y_conv.shape) == (2, 8, 4, 4)
        expected_conv_flops = 2 * (2 * 8 * 4 * 4) * (3 * 3 * 3)
        conv_events = [e for e in prof.key_averages() if e.name.startswith("conv2d")]
        assert conv_events, "Expected conv2d profiler event"
        assert conv_events[0].flops == expected_conv_flops

        # Dilated valid-padded conv2d:
        # input (1, 4, 9, 9), weight (6, 4, 3, 3), dilation=2, padding=0 -> out (1, 6, 5, 5)
        x_dil = tp.randn(1, 4, 9, 9)
        w_dil = tp.randn(6, 4, 3, 3)
        with tp_prof.profile(record_shapes=True, with_flops=True) as prof_dil:
            y_dil = tp.nn.functional.conv2d(x_dil, w_dil, dilation=2, padding=0)
        assert tuple(y_dil.shape) == (1, 6, 5, 5)
        expected_dil_flops = 2 * (1 * 6 * 5 * 5) * (4 * 3 * 3)
        dil_events = [e for e in prof_dil.key_averages() if e.name.startswith("conv2d")]
        assert dil_events and dil_events[0].flops == expected_dil_flops

        # Linear: (4, 5, 16) @ (12, 16)^T -> 2 * 4 * 5 * 12 * 16
        x_lin = tp.randn(4, 5, 16)
        w_lin = tp.randn(12, 16)
        with tp_prof.profile(record_shapes=True, with_flops=True) as prof_lin:
            tp.nn.functional.linear(x_lin, w_lin)
        expected_lin_flops = 2 * 4 * 5 * 12 * 16
        lin_events = [e for e in prof_lin.key_averages() if e.name.startswith("linear")]
        assert lin_events and lin_events[0].flops == expected_lin_flops

        # SDPA (B=2, H=4, Sq=16, Sk=24, Dqk=32, Dv=32):
        q = tp.randn(2, 4, 16, 32)
        k = tp.randn(2, 4, 24, 32)
        v = tp.randn(2, 4, 24, 32)
        with tp_prof.profile(record_shapes=True, with_flops=True) as prof_sdpa:
            tp.nn.functional.scaled_dot_product_attention(q, k, v)
        expected_sdpa_flops = 2 * 2 * 4 * 16 * 24 * (32 + 32)
        sdpa_events = [
            e for e in prof_sdpa.key_averages() if "scaled_dot_product_attention" in e.name
        ]
        assert sdpa_events and sdpa_events[0].flops == expected_sdpa_flops

    def test_direct_cpp_flop_formulas_layouts_and_modern_ops(self):
        est = tp._C._profiler_estimate_flops
        f32_code = int(tp.float32)

        # Exact convolution via out_bytes
        assert est("convolution", [[2, 3, 10, 10], [8, 3, 3, 3]], [f32_code, f32_code], 2 * 8 * 4 * 4 * 4) == (
            2 * (2 * 8 * 4 * 4) * (3 * 3 * 3)
        )

        # _scaled_mm and _scaled_mm_v2
        assert est("_scaled_mm", [[32, 64], [64, 128], [1], [1]]) == 2 * 32 * 64 * 128
        assert est("_scaled_mm_v2", [[16, 48], [48, 24], [1], [1]]) == 2 * 16 * 48 * 24

        # grouped_mm / _grouped_mm across all 4 rank combinations
        assert est("grouped_mm", [[100, 32], [4, 32, 64], [4]]) == 2 * 100 * 32 * 64
        assert est("_grouped_mm", [[4, 16, 32], [32, 80], [4]]) == 2 * 16 * 32 * 80
        assert est("_grouped_mm", [[32, 128], [128, 64], [4]]) == 2 * 32 * 128 * 64
        assert est("_grouped_mm", [[4, 16, 32], [4, 32, 64]]) == 2 * 4 * 16 * 32 * 64

        # SDPA (B, H, S, D) vs (B, S, H, D) layouts with distinct H != S
        # B=2, H_q=8, H_kv=4 (GQA), S_q=16, S_k=12, D_qk=64, D_v=32
        expected_attn = 2 * 2 * 8 * 16 * 12 * (64 + 32)
        bhsd_shapes = [[2, 8, 16, 64], [2, 4, 12, 64], [2, 4, 12, 32]]
        bshd_shapes = [[2, 16, 8, 64], [2, 12, 4, 64], [2, 12, 4, 32]]
        for op_name in (
            "scaled_dot_product_attention",
            "_scaled_dot_product_attention_with_lse",
            "_scaled_dot_product_flash_attention",
            "_scaled_dot_product_cudnn_attention",
            "_scaled_dot_product_efficient_attention",
        ):
            assert est(op_name, bhsd_shapes) == expected_attn

        for op_name in (
            "_flash_attention_forward",
            "_efficient_attention_forward",
        ):
            assert est(op_name, bshd_shapes) == expected_attn


# ---------------------------------------------------------------------------
# 6. .play C11 runtime hardening & dynamic shapes
# ---------------------------------------------------------------------------


class _DynamicMLP(tp.nn.Module):
    def __init__(self, in_dim: int = 8, hidden: int = 12, out_dim: int = 4) -> None:
        super().__init__()
        self.fc1 = tp.nn.Linear(in_dim, hidden)
        self.fc2 = tp.nn.Linear(hidden, out_dim)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.fc2(self.fc1(x).relu())


def _find_play_c_runtime_paths():
    pkg_dir = Path(tp.__file__).resolve().parent
    repo_root = pkg_dir.parent
    include_dir = None
    for candidate in (repo_root / "p10" / "include", pkg_dir / "include" / "p10"):
        if (candidate / "tensorplay" / "play" / "c_api.h").is_file():
            include_dir = candidate
            break
    libp10 = pkg_dir / "lib" / "libp10.so"
    if include_dir is None or not libp10.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(libp10))
        if not hasattr(lib, "tp_play_open_from_memory"):
            return None
    except OSError:
        return None
    return include_dir, libp10


class TestPlayC11HardeningAndDynamicShapes:
    @pytest.mark.parametrize(
        "device",
        ["cpu"] + (["cuda"] if tp.cuda.is_available() else []),
    )
    def test_aot_package_dynamic_shapes_and_high_water_mark_scratch(self, tmp_path, device):
        model = _DynamicMLP(8, 12, 4).to(device).eval()
        x_ex = tp.randn(3, 8, device=device)
        ep = tp_export.export(model, x_ex, dynamic_shapes={"x": {0: Dim("batch")}})

        pkg_dir = str(tmp_path / f"dyn_pkg_{device}")
        build_package(ep, [x_ex], pkg_dir, overwrite=True)
        mod = load_package(pkg_dir)

        assert len(mod.spec.sizevar_names) == 1
        sv_name = mod.spec.sizevar_names[0]
        assert mod.spec.inputs[0].shape == (-1, 8)
        assert mod.spec.outputs[0].shape == (-1, 4)

        # Exercise growing & shrinking batch sizes (1 -> 7 -> 16 -> 2)
        for batch in (1, 7, 16, 2):
            x = tp.randn(batch, 8, device=device)
            with tp.no_grad():
                ref = model(x)
            # Inferred sizevars
            got_inferred = mod(x)
            assert tuple(got_inferred.shape) == (batch, 4)
            assert tp.allclose(got_inferred, ref, atol=1e-4, rtol=1e-4)
            # Explicit sizevars
            got_explicit = mod(x, sizevars={sv_name: batch})
            assert tp.allclose(got_explicit, ref, atol=1e-4, rtol=1e-4)

    def test_aot_package_multithreaded_concurrent_calls(self, tmp_path):
        model = _DynamicMLP(8, 12, 4).eval()
        x_ex = tp.randn(4, 8)
        pkg_dir = str(tmp_path / "mt_pkg")
        build_package(model, [x_ex], pkg_dir, overwrite=True)
        mod = load_package(pkg_dir)

        num_threads = 6
        barrier = threading.Barrier(num_threads)
        inputs = [tp.randn(4, 8) for _ in range(num_threads)]
        with tp.no_grad():
            refs = [model(x) for x in inputs]
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for _ in range(15):
                    out = mod(inputs[tid])
                    assert tp.allclose(out, refs[tid], atol=1e-5, rtol=1e-5)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(tid,))
            for tid in range(num_threads)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors, f"Concurrent AOTIModule error(s): {errors}"

    def test_play_c11_tmpdir_memory_threads_and_dynamic_shapes(self, tmp_path):
        paths = _find_play_c_runtime_paths()
        if paths is None:
            pytest.skip("libp10.so does not yet export v1.1 tp_play_* C11 symbols")
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            pytest.skip("C++ compiler not available")

        include_dir, libp10 = paths

        # 1. Build a dynamic-shape CPU .play image (auto-detected from ExportedProgram).
        model = _DynamicMLP(8, 12, 4).eval()
        x_ex = tp.randn(3, 8)
        ep = tp_export.export(model, x_ex, dynamic_shapes={"x": {0: Dim("batch")}})
        play_path = tmp_path / "dynamic_mlp.play"
        compile_play(ep, [x_ex], str(play_path), targets=("cpu",), include_ir=False)

        # Verify Python load_play also handles dynamic batches seamlessly.
        py_runner = load_play(str(play_path), device="cpu", verify=True)
        try:
            for b in (2, 9):
                xb = tp.randn(b, 8)
                with tp.no_grad():
                    assert tp.allclose(py_runner(xb), model(xb), atol=1e-5)
        finally:
            py_runner.close()

        # Prepare reference test inputs/outputs for batch sizes 1, 5, 13, 3.
        batches = [1, 5, 13, 3]
        ref_blob_path = tmp_path / "refs.bin"
        with open(ref_blob_path, "wb") as fp:
            fp.write(ctypes.c_int32(len(batches)))
            for b in batches:
                xb = tp.randn(b, 8).contiguous()
                with tp.no_grad():
                    yb = model(xb).contiguous()
                fp.write(ctypes.c_int32(b))
                fp.write(ctypes.string_at(xb.data_ptr(), xb.numel() * 4))
                fp.write(ctypes.string_at(yb.data_ptr(), yb.numel() * 4))

        custom_tmpdir = tmp_path / "custom_tmpdir"
        custom_tmpdir.mkdir()

        cpp_src = tmp_path / "c11_hardening_driver.cpp"
        cpp_src.write_text(
            r"""
#include "tensorplay/play/c_api.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static void die(const char* msg) {
    std::fprintf(stderr, "FAIL: %s (last_error=%s)\n", msg, tp_play_last_error());
    std::exit(1);
}

struct CaseData {
    int32_t batch;
    std::vector<float> input;
    std::vector<float> expected;
};

int main(int argc, char** argv) {
    if (argc != 4) die("usage: driver <play_path> <refs_path> <custom_tmpdir>");
    const char* play_path = argv[1];
    const char* refs_path = argv[2];
    const std::string custom_tmp = argv[3];

    // 1. Check ABI version >= 1.1
    uint32_t maj = 0, min = 0;
    if (tp_play_abi_version(&maj, &min) != TP_PLAY_OK || maj != 1u || min < 1u) {
        die("unexpected tp_play_abi_version");
    }

    // Load reference cases
    std::ifstream rf(refs_path, std::ios::binary);
    int32_t num_cases = 0;
    rf.read(reinterpret_cast<char*>(&num_cases), sizeof(int32_t));
    std::vector<CaseData> cases(static_cast<size_t>(num_cases));
    for (int32_t i = 0; i < num_cases; ++i) {
        auto& c = cases[static_cast<size_t>(i)];
        rf.read(reinterpret_cast<char*>(&c.batch), sizeof(int32_t));
        c.input.resize(static_cast<size_t>(c.batch) * 8);
        c.expected.resize(static_cast<size_t>(c.batch) * 4);
        rf.read(reinterpret_cast<char*>(c.input.data()),
                static_cast<std::streamsize>(c.input.size() * sizeof(float)));
        rf.read(reinterpret_cast<char*>(c.expected.data()),
                static_cast<std::streamsize>(c.expected.size() * sizeof(float)));
    }

    // 2. Read .play bytes into memory, open via tp_play_open_from_memory,
    //    verify TMPDIR staging directory is created inside custom_tmp, then
    //    wipe and free the caller buffer to verify independent ownership.
    std::ifstream pf(play_path, std::ios::binary | std::ios::ate);
    const std::streamsize sz = pf.tellg();
    pf.seekg(0, std::ios::beg);
    std::vector<uint8_t> mem_buf(static_cast<size_t>(sz));
    if (!pf.read(reinterpret_cast<char*>(mem_buf.data()), sz)) {
        die("failed to read .play file into memory");
    }

    TP_PlayOpenOptions opts{};
    opts.struct_size = sizeof(TP_PlayOpenOptions);
    opts.device_preference = TP_PLAY_DEVICE_CPU;
    opts.device_index = -1;
    opts.verify_crc32 = 1;

    TP_PlayHandle handle = nullptr;
    if (tp_play_open_from_memory(mem_buf.data(), mem_buf.size(), &opts, &handle) != TP_PLAY_OK) {
        die("tp_play_open_from_memory failed");
    }
    // Overwrite and release caller buffer immediately!
    std::memset(mem_buf.data(), 0xAA, mem_buf.size());
    mem_buf.clear();
    mem_buf.shrink_to_fit();

    // Confirm TMPDIR was used for staging
    int staged_entries = 0;
    for (const auto& entry : std::filesystem::directory_iterator(custom_tmp)) {
        if (entry.path().filename().string().rfind("tp_play_c_", 0) == 0) {
            ++staged_entries;
        }
    }
    if (staged_entries != 1) {
        die("expected staging directory inside TMPDIR");
    }

    // 3. Query dynamic sizevar metadata
    int32_t num_sv = -1;
    if (tp_play_get_num_sizevars(handle, &num_sv) != TP_PLAY_OK || num_sv != 1) {
        die("expected exactly 1 dynamic sizevar");
    }
    const char* sv_name = nullptr;
    if (tp_play_get_sizevar_name(handle, 0, &sv_name) != TP_PLAY_OK ||
        !sv_name || sv_name[0] == '\0') {
        die("invalid sizevar name");
    }
    TP_PlaySlotInfo static_out{};
    if (tp_play_get_output_slot(handle, 0, &static_out) != TP_PLAY_OK) {
        die("tp_play_get_output_slot failed");
    }
    if (static_out.dim != 2 || static_out.sizes[0] != -1 || static_out.sizes[1] != 4 ||
        static_out.nbytes != -1) {
        die("expected dynamic -1 extent in static output slot");
    }

    // 4. Dynamic shape query + execution across varying batches (1, 5, 13, 3)
    for (const auto& c : cases) {
        const int64_t sv[1] = {static_cast<int64_t>(c.batch)};
        TP_PlaySlotInfo qslot{};
        if (tp_play_query_output_slot(handle, 0, sv, &qslot) != TP_PLAY_OK) {
            die("tp_play_query_output_slot failed");
        }
        const int64_t expected_bytes = static_cast<int64_t>(c.batch) * 4 * 4;
        if (qslot.dim != 2 || qslot.sizes[0] != c.batch || qslot.sizes[1] != 4 ||
            qslot.nbytes != expected_bytes) {
            die("queried output slot dimensions/nbytes mismatch");
        }
        std::vector<float> out(static_cast<size_t>(c.batch) * 4, 0.0f);
        const void* ins[1] = {c.input.data()};
        void* outs[1] = {out.data()};
        if (tp_play_run(handle, ins, outs, sv, nullptr) != TP_PLAY_OK) {
            die("tp_play_run failed for dynamic batch");
        }
        for (size_t k = 0; k < out.size(); ++k) {
            if (std::fabs(out[k] - c.expected[k]) > 1e-4f) {
                die("dynamic output numerical mismatch");
            }
        }
    }

    // 5. Concurrent multithreaded tp_play_run on the same handle across varying batches
    constexpr int kThreads = 6;
    std::vector<std::thread> workers;
    int fail_flag = 0;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            for (int iter = 0; iter < 12; ++iter) {
                const auto& c = cases[static_cast<size_t>((t + iter) % cases.size())];
                const int64_t sv[1] = {static_cast<int64_t>(c.batch)};
                std::vector<float> out(static_cast<size_t>(c.batch) * 4, 0.0f);
                const void* ins[1] = {c.input.data()};
                void* outs[1] = {out.data()};
                if (tp_play_run(handle, ins, outs, sv, nullptr) != TP_PLAY_OK) {
                    fail_flag = 1;
                    return;
                }
                for (size_t k = 0; k < out.size(); ++k) {
                    if (std::fabs(out[k] - c.expected[k]) > 1e-4f) {
                        fail_flag = 2;
                        return;
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (fail_flag != 0) {
        die("concurrent multithreaded tp_play_run failed");
    }

    tp_play_close(handle);

    // Staging dir inside TMPDIR must be cleaned up on close.
    for (const auto& entry : std::filesystem::directory_iterator(custom_tmp)) {
        if (entry.path().filename().string().rfind("tp_play_c_", 0) == 0) {
            die("staging directory inside TMPDIR was not cleaned up on close");
        }
    }
    return 0;
}
"""
        )

        bin_path = tmp_path / "c11_hardening_driver"
        compile_cmd = [
            cxx,
            "-std=c++17",
            "-O2",
            "-pthread",
            f"-I{include_dir}",
            str(cpp_src),
            str(libp10),
            f"-Wl,-rpath,{libp10.parent}",
            "-o",
            str(bin_path),
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=60)
        assert comp.returncode == 0, comp.stderr + comp.stdout

        env = os.environ.copy()
        env["TMPDIR"] = str(custom_tmpdir)
        run = subprocess.run(
            [str(bin_path), str(play_path), str(ref_blob_path), str(custom_tmpdir)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert run.returncode == 0, run.stderr + run.stdout
