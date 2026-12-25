"""Tests for native C++ TensorImpl symbolic shape metadata (SymbolicShapeMeta)."""

import concurrent.futures
import gc
import pytest

import tensorplay as tp
from tensorplay.graph.experimental.symbolic_shapes import has_symbolic_sizes_strides


class TestTensorImplSymbolicShapes:
    def test_concrete_tensor_has_no_symbolic_sizes_strides(self):
        t = tp.empty((3, 4))
        assert not t._has_symbolic_sizes_strides
        assert not has_symbolic_sizes_strides(t)
        assert tp.sym_size(t, 0) == 3
        assert tp.sym_size(t, 1) == 4
        assert type(tp.sym_size(t, 0)) is int
        assert tp.sym_stride(t, 0) == 4
        assert tp.sym_stride(t, 1) == 1
        assert tp.sym_numel(t) == 12
        assert tp.sym_storage_offset(t) == 0
        assert tp.sym_is_contiguous(t) is True

    def test_set_sym_sizes_contiguous_on_meta_tensor(self):
        b = tp.SymInt.symbolic("b", 4)
        s = tp.SymInt.symbolic("s", 8)
        t = tp._C._empty_symint([b, s, 16], tp.float32, tp.device("meta"))

        assert t.device.type == "meta"
        assert t._has_symbolic_sizes_strides is True
        assert has_symbolic_sizes_strides(t) is True
        assert t.dim() == 3

        s0 = tp.sym_size(t, 0)
        s1 = tp.sym_size(t, 1)
        s2 = tp.sym_size(t, 2)
        assert isinstance(s0, tp.SymInt) and s0.is_symbolic()
        assert isinstance(s1, tp.SymInt) and s1.is_symbolic()
        assert type(s2) is int and s2 == 16
        assert s0.guard_int("test", 1) == 4
        assert s1.guard_int("test", 2) == 8

        # Row-major symbolic strides: [s * 16, 16, 1]
        st0 = tp.sym_stride(t, 0)
        st1 = tp.sym_stride(t, 1)
        st2 = tp.sym_stride(t, 2)
        assert isinstance(st0, tp.SymInt) and st0.is_symbolic()
        assert st0.guard_int("test", 3) == 128
        assert type(st1) is int and st1 == 16
        assert type(st2) is int and st2 == 1

        # Symbolic numel = b * s * 16
        n = tp.sym_numel(t)
        assert isinstance(n, tp.SymInt) and n.is_symbolic()
        assert n.guard_int("test", 4) == 4 * 8 * 16

        # Negative dim indexing wraps properly
        assert tp.sym_size(t, -1) == 16
        assert tp.sym_size(t, -3).guard_int("test", 5) == 4
        assert tp.sym_stride(t, -1) == 1
        assert tp.sym_stride(t, -3).guard_int("test", 6) == 128

        # Symbolic storage offset defaults to 0
        assert tp.sym_storage_offset(t) == 0

        # Symbolic contiguity holds without materializing concrete sizes
        contig = tp.sym_is_contiguous(t)
        assert bool(contig) is True

    def test_custom_symbolic_strides_and_offset(self):
        n = tp.SymInt.symbolic("n", 5)
        m = tp.SymInt.symbolic("m", 7)
        off = tp.SymInt.symbolic("off", 3)
        t = tp.empty((5, 7), device="meta")
        tp._C._set_sym_sizes_and_strides(t, [n, m], [tp.SymInt(1), n], off)

        assert t._has_symbolic_sizes_strides is True
        assert tp.sym_size(t, 0).guard_int("test", 1) == 5
        assert tp.sym_size(t, 1).guard_int("test", 2) == 7
        assert tp.sym_stride(t, 0) == 1
        assert tp.sym_stride(t, 1).guard_int("test", 3) == 5
        got_off = tp.sym_storage_offset(t)
        assert isinstance(got_off, tp.SymInt) and got_off.is_symbolic()
        assert got_off.guard_int("test", 4) == 3

        # Column-major [1, n] is non-contiguous for (5, 7)
        contig = tp.sym_is_contiguous(t)
        assert bool(contig) is False

    def test_unbacked_symbolic_dimensions(self):
        u0 = tp.SymInt.symbolic("u0")
        t = tp._C._empty_symint([u0, 6], tp.float32, tp.device("meta"))
        assert t._has_symbolic_sizes_strides is True
        s0 = tp.sym_size(t, 0)
        assert s0.is_symbolic()
        assert not s0.has_hint()
        with pytest.raises(RuntimeError):
            s0.guard_int("test", 1)
        numel = tp.sym_numel(t)
        assert numel.is_symbolic()
        assert not numel.has_hint()

    def test_concrete_sym_sizes_clears_symbolic_flag(self):
        n = tp.SymInt.symbolic("n", 4)
        t = tp._C._empty_symint([n, 3], tp.float32, tp.device("meta"))
        assert t._has_symbolic_sizes_strides is True
        tp._C._set_sym_sizes_contiguous(t, [tp.SymInt(4), tp.SymInt(3)])
        assert t._has_symbolic_sizes_strides is False
        assert type(tp.sym_size(t, 0)) is int
        assert tp.sym_size(t, 0) == 4
        assert tp.sym_numel(t) == 12

    def test_symbolic_tensor_lifecycle_and_multithread_safety(self):
        def worker(tid: int):
            for step in range(25):
                s = tp.SymInt.symbolic(f"s_{tid}_{step}", tid + step + 2)
                t = tp._C._empty_symint([s, 4], tp.float32, tp.device("meta"))
                assert t._has_symbolic_sizes_strides is True
                assert tp.sym_numel(t).guard_int("mt", step) == (tid + step + 2) * 4
                # Alias / shallow detach preserves metadata cleanly
                d = t.detach()
                assert d._has_symbolic_sizes_strides is True
                assert tp.sym_size(d, 0).guard_int("mt", step) == tid + step + 2
                del t, d
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            assert all(pool.map(worker, range(6)))
        gc.collect()
