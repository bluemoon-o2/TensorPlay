"""Tests for Tensor intrusive pointer layout, inline Python wrapping, and PyObject preservation."""

import gc
import sys
import weakref

import pytest

import tensorplay as tp
from tensorplay.autograd import Function
from tensorplay.utils.weak import TensorWeakRef


class TaggedTensor(tp.Tensor):
    pass


class CustomInitTensor(tp.Tensor):
    def __init__(self, tag):
        self.tag = tag


class SaveInputFn(Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * 2.0

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * 2.0


def test_pyobject_preserved_across_cpp_saved_variable():
    x = tp.Tensor([1.0, 2.0, 3.0], requires_grad=True)
    x.custom_tag = "preserved-attr"
    x_ref = weakref.ref(x)

    y = SaveInputFn.apply(x)
    ctx = y.grad_fn._py_ctx
    del x
    gc.collect()

    # The C++ SavedVariable keeps the Python wrapper alive while the graph lives.
    assert x_ref() is not None
    assert x_ref().custom_tag == "preserved-attr"

    (saved,) = ctx.saved_tensors
    assert saved is x_ref()
    assert saved.custom_tag == "preserved-attr"

    del saved, ctx, y
    gc.collect()
    assert x_ref() is None


def test_subclass_identity_preserved_across_cpp_roundtrip():
    base = tp.randn(4, requires_grad=True)
    sub = base.as_subclass(TaggedTensor)
    assert type(sub) is TaggedTensor
    assert sub._impl_id != base._impl_id
    assert sub.data_ptr() == base.data_ptr()
    sub.meta_label = "subclass-meta"
    sub_ref = weakref.ref(sub)

    out = SaveInputFn.apply(sub)
    ctx = out.grad_fn._py_ctx
    del sub
    gc.collect()

    assert sub_ref() is not None
    (saved,) = ctx.saved_tensors
    assert type(saved) is TaggedTensor
    assert saved is sub_ref()
    assert saved.meta_label == "subclass-meta"

    out.sum().backward()
    assert base.grad is not None
    assert base.grad.tolist() == [2.0, 2.0, 2.0, 2.0]

    del saved, ctx, out
    gc.collect()
    assert sub_ref() is None


def test_make_subclass_supports_custom_init_and_preserves_wrapper():
    data = tp.tensor([1.0, 2.0])
    sub = tp._C._make_subclass(CustomInitTensor, data, True)
    assert type(sub) is CustomInitTensor
    assert sub.requires_grad is True
    assert sub._impl_id != data._impl_id
    assert sub.data_ptr() == data.data_ptr()
    sub.tag = "custom-ok"
    assert sub.to(sub.dtype) is sub


def test_parameter_and_buffer_own_independent_impls():
    raw = tp.tensor([1.0, 2.0], requires_grad=False)
    param = tp.nn.Parameter(raw, requires_grad=True)
    buf = tp.nn.Buffer(raw)

    assert param._impl_id != raw._impl_id
    assert buf._impl_id != raw._impl_id
    assert param._impl_id != buf._impl_id
    assert param.data_ptr() == raw.data_ptr()
    assert buf.data_ptr() == raw.data_ptr()
    assert raw.requires_grad is False
    assert param.requires_grad is True

    # Identity checks return the Parameter wrapper itself, never the raw Tensor.
    assert param.to(param.dtype) is param


def test_tensor_weakref_and_fix_weakref():
    t = tp.randn(3)
    t._fix_weakref()
    w = TensorWeakRef(t)
    assert w() is t
    del t
    gc.collect()
    assert w() is None


def test_swap_tensors_updates_preserved_pyobj_slots():
    a = tp.tensor([1.0, 2.0])
    b = tp.tensor([3.0, 4.0])
    a.label = "A"
    b.label = "B"
    id_a_before = a._impl_id
    id_b_before = b._impl_id

    tp.utils.swap_tensors(a, b)
    assert a._impl_id == id_b_before
    assert b._impl_id == id_a_before
    assert a.tolist() == [3.0, 4.0]
    assert b.tolist() == [1.0, 2.0]
    assert a.to(a.dtype) is a
    assert b.to(b.dtype) is b

    ref_a = weakref.ref(a)
    ref_b = weakref.ref(b)
    del a, b
    gc.collect()
    assert ref_a() is None
    assert ref_b() is None


def test_high_rank_tensor_sizes_and_strides_union():
    x = tp.arange(64, dtype=tp.float32).reshape(2, 2, 2, 2, 2, 2)
    assert x.dim() == 6
    assert x.numel() == 64
    assert list(x.shape) == [2, 2, 2, 2, 2, 2]

    t = x.transpose(0, 5)
    assert not t.is_contiguous()
    c = t.contiguous()
    assert c.is_contiguous()
    assert c.dim() == 6
    assert c.numel() == 64

    x7 = tp.ones(2, 1, 2, 1, 2, 1, 3)
    assert x7.dim() == 7
    assert x7.numel() == 24
    assert (x7 + 1).sum().item() == pytest.approx(48.0)


def test_inline_wrapper_mass_allocation_reclaims_cleanly():
    refs = []
    for _ in range(2000):
        t = tp.ones(4) + 1.0
        refs.append(weakref.ref(t))
        del t
    gc.collect()
    assert all(r() is None for r in refs)


def test_refcount_balanced_on_single_and_tuple_returns():
    a = tp.randn(4)
    # Only local binding + getrefcount temporary argument.
    assert sys.getrefcount(a) == 2

    parts = a.split(2)
    for p in parts:
        assert sys.getrefcount(p) == 3  # tuple slot + loop var + getrefcount arg


def test_pickle_and_setstate_on_inline_tensor_and_parameter():
    import pickle

    src = tp.tensor([1.5, -2.5, 3.0], requires_grad=True)
    state = src.__getstate__()

    # Parameter.__new__(Parameter) + __setstate__ (multiprocessing / pickle path).
    p = tp.nn.Parameter.__new__(tp.nn.Parameter)
    p.__setstate__(state)
    assert type(p) is tp.nn.Parameter
    assert p.tolist() == [1.5, -2.5, 3.0]
    assert p.requires_grad is True
    assert p.to(p.dtype) is p

    # Calling __setstate__ directly on an inline-allocated Tensor must not crash.
    inline_t = tp.ones(2) + 1.0
    inline_t.__setstate__(state)
    assert inline_t.tolist() == [1.5, -2.5, 3.0]
    assert inline_t.to(inline_t.dtype) is inline_t

    roundtrip = pickle.loads(pickle.dumps(p))
    assert type(roundtrip) is tp.nn.Parameter
    assert roundtrip.tolist() == [1.5, -2.5, 3.0]
    assert roundtrip.requires_grad is True


def test_pure_cpython_tpvariable_layout_and_cached_metadata():
    t = tp.empty((2, 3), dtype=tp.float32)
    # Pure CPython heap type directly inheriting from object (no pybind11 base).
    assert type(t).__mro__ == (tp.Tensor, object)
    assert sys.getsizeof(t) <= 64
    assert hash(t) == id(t)

    # Singleton DType and cached immutable Device identity.
    assert t.dtype is tp.float32
    assert tp.empty(1, dtype=tp.int64).dtype is tp.int64
    assert t.device is tp.empty(1).device

    # Custom subclass supports __dict__, weakrefs, and GC cycle collection.
    class CustomTensor(tp.Tensor):
        pass

    sub = CustomTensor([1.0, 2.0])
    assert type(sub) is CustomTensor
    assert sub.tolist() == [1.0, 2.0]
    sub.tag = "ok"
    sub.self_ref = sub
    w = weakref.ref(sub)
    assert w() is sub
    del sub
    gc.collect()
    assert w() is None


def test_pure_cpython_tpstorage_identity_and_cow():
    t = tp.arange(12, dtype=tp.float32).reshape(3, 4)
    s1 = t.untyped_storage()
    s2 = t.untyped_storage()
    s3 = t.view(-1).untyped_storage()

    assert type(s1).__mro__ == (tp.UntypedStorage, object)
    assert sys.getsizeof(s1) <= 40
    assert s1 is s2
    assert s1 is s3
    assert tp.is_storage(s1)
    assert len(s1) == 48 and s1.nbytes() == 48 and s1.size() == 48
    assert s1.device is t.device

    w = weakref.ref(s1)
    assert w() is s1
    del s1, s2, s3
    gc.collect()
    # Tensor `t` still owns StorageImpl, so preserved UntypedStorage survives
    # across C++ <-> Python crossings until both `t` and all wrappers are gone.
    assert t.untyped_storage() is w()

    # Lazy COW / negation preserves source values and materializes cleanly.
    a = tp.tensor([1.0, -2.0, 3.0, -4.0])
    b = -a
    assert b.tolist() == [-1.0, 2.0, -3.0, 4.0]
    assert a.tolist() == [1.0, -2.0, 3.0, -4.0]
