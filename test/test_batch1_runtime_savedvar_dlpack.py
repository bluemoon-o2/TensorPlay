"""Tests for Batch 1 Step 5: SavedVariable double-backward under hooks/checkpoint, respect_saved_tensors_hooks, and DLPack v1.0/FP8/stream/strided."""

from __future__ import annotations

import ctypes

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.autograd.graph import save_on_cpu, saved_tensors_hooks
from tensorplay.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if tp.cuda.is_available() else []))
def test_saved_variable_double_backward_under_save_on_cpu_and_hooks(device: str) -> None:
    tp.manual_seed(42)

    def _fn(x: tp.Tensor) -> tp.Tensor:
        # Exercises leaf saved input (sin), non-leaf saved input ((x*x).sin()),
        # and saved output (exp) across C++ autograd nodes.
        return ((x * x).sin() + x.exp() * 0.25).sum()

    x_ref = tp.randn(6, device=device, requires_grad=True)
    (gx_ref,) = tp.autograd.grad(_fn(x_ref), x_ref, create_graph=True)
    (ggx_ref,) = tp.autograd.grad(gx_ref.sum(), x_ref)

    # 1. save_on_cpu()
    x1 = x_ref.detach().clone().requires_grad_(True)
    with save_on_cpu():
        y1 = _fn(x1)
    (gx1,) = tp.autograd.grad(y1, x1, create_graph=True)
    (ggx1,) = tp.autograd.grad(gx1.sum(), x1)
    assert tp.allclose(gx1, gx_ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(ggx1, ggx_ref, atol=1e-5, rtol=1e-5)

    # 2. Custom saved_tensors_hooks (clone + scale round-trip)
    pack_calls = 0
    unpack_calls = 0

    def pack(t: tp.Tensor):
        nonlocal pack_calls
        pack_calls += 1
        return (t.device, t.cpu().clone())

    def unpack(packed):
        nonlocal unpack_calls
        unpack_calls += 1
        dev, buf = packed
        return buf.to(dev)

    x2 = x_ref.detach().clone().requires_grad_(True)
    with saved_tensors_hooks(pack, unpack):
        y2 = _fn(x2)
    (gx2,) = tp.autograd.grad(y2, x2, create_graph=True)
    (ggx2,) = tp.autograd.grad(gx2.sum(), x2)
    assert pack_calls > 0 and unpack_calls > 0
    assert tp.allclose(gx2, gx_ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(ggx2, ggx_ref, atol=1e-5, rtol=1e-5)

    # 3. Non-reentrant activation checkpoint double backward
    x3 = x_ref.detach().clone().requires_grad_(True)
    y3 = checkpoint(_fn, x3, use_reentrant=False)
    (gx3,) = tp.autograd.grad(y3, x3, create_graph=True)
    (ggx3,) = tp.autograd.grad(gx3.sum(), x3)
    assert tp.allclose(gx3, gx_ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(ggx3, ggx_ref, atol=1e-5, rtol=1e-5)


def test_checkpoint_respect_saved_tensors_hooks() -> None:
    tp.manual_seed(7)
    w = tp.randn(8, 8, requires_grad=True)

    def block(x: tp.Tensor) -> tp.Tensor:
        h = F.linear(x, w)
        return (h * h).sin().sum()

    def policy_fn(ctx, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE

    # With respect_saved_tensors_hooks=True, outer hook receives cached tensors
    packed_true = []
    unpacked_true = []

    def _pack_true(t):
        packed_true.append(tuple(t.shape))
        return t.clone()

    def _unpack_true(t):
        unpacked_true.append(tuple(t.shape))
        return t

    x1 = tp.randn(4, 8, requires_grad=True)
    with saved_tensors_hooks(_pack_true, _unpack_true):
        y1 = checkpoint(
            block,
            x1,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(policy_fn),
            respect_saved_tensors_hooks=True,
        )
    y1.backward()
    assert x1.grad is not None

    # With respect_saved_tensors_hooks=False, outer hook is bypassed for SAC cache
    packed_false = []
    unpacked_false = []

    def _pack_false(t):
        packed_false.append(tuple(t.shape))
        return t.clone()

    def _unpack_false(t):
        unpacked_false.append(tuple(t.shape))
        return t

    x2 = x1.detach().clone().requires_grad_(True)
    w.grad = None
    with saved_tensors_hooks(_pack_false, _unpack_false):
        y2 = checkpoint(
            block,
            x2,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(policy_fn),
            respect_saved_tensors_hooks=False,
        )
    y2.backward()
    assert tp.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert len(packed_false) <= len(packed_true)
    if packed_true:
        assert len(packed_false) == 0


def test_dlpack_v1_versioned_strided_and_fp8() -> None:
    pycapsule_get_name = ctypes.pythonapi.PyCapsule_GetName
    pycapsule_get_name.argtypes = [ctypes.py_object]
    pycapsule_get_name.restype = ctypes.c_char_p

    # 1. DLPack v1.0 versioned capsule & reuse protection
    x = tp.arange(12, dtype=tp.float32).reshape(3, 4)
    cap_v1 = x.__dlpack__(max_version=(1, 0))
    assert pycapsule_get_name(cap_v1) == b"dltensor_versioned"
    y_v1 = tp.from_dlpack(cap_v1)
    assert tp.equal(y_v1, x)
    with pytest.raises(ValueError, match="already been consumed"):
        tp.from_dlpack(cap_v1)

    # Legacy v0.x capsule still works
    cap_v0 = x.__dlpack__()
    assert pycapsule_get_name(cap_v0) == b"dltensor"
    y_v0 = tp.from_dlpack(cap_v0)
    assert tp.equal(y_v0, x)

    # 2. Strided non-contiguous view storage nbytes calculation
    base = tp.arange(24, dtype=tp.float32).reshape(4, 6)
    strided = base[:, ::2].transpose(0, 1)  # shape (3, 4), strides (2, 6) -> max offset = 2*2 + 3*6 = 22
    imported = tp.from_dlpack(strided)
    assert tuple(imported.shape) == (3, 4)
    assert tuple(imported.stride()) == (2, 6)
    assert tp.equal(imported, strided)
    assert imported.untyped_storage().nbytes() >= (22 + 1) * 4

    # 3. FP8 dtypes round-trip via DLPack v1.0
    fp8_dtypes = [
        tp.float8_e4m3fn,
        tp.float8_e5m2,
        tp.float8_e4m3fnuz,
        tp.float8_e5m2fnuz,
        tp.float8_e8m0fnu,
    ]
    for dt in fp8_dtypes:
        src = tp.tensor([1.0, 2.0, 0.5, 4.0], dtype=tp.float32).to(dt)
        rt = tp.from_dlpack(src)
        assert rt.dtype == dt
        assert tp.equal(rt.view(tp.uint8), src.view(tp.uint8))

    # 4. copy=True creates an independent copy
    x_copy = tp.from_dlpack(x.__dlpack__(max_version=(1, 0), copy=True))
    x_copy[0, 0] = -999.0
    assert float(x[0, 0]) == 0.0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA")
def test_dlpack_cuda_stream_sync_fp8_and_dl_device() -> None:
    # 1. FP8 on CUDA via DLPack v1.0
    src_fp8 = tp.randn(8, 8, device="cuda").to(tp.float8_e4m3fn)
    rt_fp8 = tp.from_dlpack(src_fp8)
    assert rt_fp8.device.type == "cuda"
    assert rt_fp8.dtype == tp.float8_e4m3fn
    assert tp.equal(rt_fp8.view(tp.uint8), src_fp8.view(tp.uint8))

    # 2. Cross-stream CUDA synchronization via __dlpack__(stream=...)
    producer = tp.cuda.Stream()
    consumer = tp.cuda.Stream()
    with tp.cuda.stream(producer):
        a = tp.ones((1024, 1024), device="cuda")
        for _ in range(8):
            a = a + 1.0
        # Export on producer stream, synchronized to consumer stream
        cap = a.__dlpack__(stream=int(consumer.cuda_stream), max_version=(1, 0))
    with tp.cuda.stream(consumer):
        b = tp.from_dlpack(cap)
        result = b.sum()
    consumer.synchronize()
    assert abs(float(result.item()) - 9.0 * 1024 * 1024) < 1e-1

    # 3. dl_device transfer + copy=False BufferError
    cpu_t = tp.tensor([1.0, 2.0, 3.0])
    with pytest.raises(BufferError):
        cpu_t.__dlpack__(max_version=(1, 0), dl_device=(2, 0), copy=False)
    cuda_t = tp.from_dlpack(cpu_t.__dlpack__(max_version=(1, 0), dl_device=(2, 0)))
    assert cuda_t.device.type == "cuda"
    assert tp.equal(cuda_t.cpu(), cpu_t)
