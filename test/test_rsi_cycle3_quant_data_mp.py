"""Regression tests for vectorized E2M1/NF4 quantization, sync-free NVFP4 cat,
multiprocessing _fdsharer descriptor cleanup, and DataLoader worker lifecycle.
"""

from __future__ import annotations

import gc
import math
import multiprocessing
import os
import pickle
import random
import sys
import time
import warnings

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.ao import quantize_
from tensorplay.ao.quantization import (
    MXFP4Tensor,
    NF4Tensor,
    NVFP4Tensor,
    mxfp4_weight_only,
    nf4_weight_only,
    nvfp4_weight_only,
    qat,
)
from tensorplay.ao.quantization.nextgen_formats import (
    _E2M1_LEVELS,
    _E2M1_MIDPOINTS,
    _NF4_LEVELS,
    _NF4_MIDPOINTS,
    _encode_e2m1_tensor,
    _encode_nf4_tensor,
)
from tensorplay.ao.quantization.qat_api import _fake_quant_weight
from tensorplay.utils.data import (
    DataLoader,
    Dataset,
    IterableDataset,
    TensorDataset,
    get_worker_info,
)

HAS_CUDA = tp.cuda.is_available()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


# ---------------------------------------------------------------------------
# 1. Vectorized E2M1 & NF4 encoding bit-for-bit exactness + QAT
# ---------------------------------------------------------------------------


def _ref_encode_e2m1_loop(x: tp.Tensor) -> tp.Tensor:
    xf = x.to(tp.float32)
    sign = (xf < 0).to(tp.uint8) << 3
    mag = xf.abs()
    code = tp.zeros(mag.shape, dtype=tp.uint8, device=xf.device)
    for mp in _E2M1_MIDPOINTS:
        code = code + (mag > mp).to(tp.uint8)
    return code | sign


def _ref_encode_nf4_loop(norm: tp.Tensor, dtype=tp.uint8) -> tp.Tensor:
    nf = norm.to(tp.float32)
    code = tp.zeros(nf.shape, dtype=dtype, device=nf.device)
    for mp in _NF4_MIDPOINTS:
        code = code + (nf > mp).to(dtype)
    return code


@pytest.mark.parametrize("device", DEVICES)
def test_vectorized_e2m1_encoder_bit_exact_including_tie_breaking(device):
    """Vectorized E2M1 encoder matches the midpoint-loop oracle bit-for-bit
    on all exact midpoints, ±eps neighbors, zeros, infinities, NaNs, and randoms.
    """
    edge_vals = [0.0, -0.0, 6.0, -6.0, 100.0, -100.0, float("inf"), float("-inf"), float("nan")]
    for mp in _E2M1_MIDPOINTS:
        for delta in (-1e-6, 0.0, 1e-6):
            edge_vals.append(mp + delta)
            edge_vals.append(-(mp + delta))
    edges = tp.tensor(edge_vals, dtype=tp.float32, device=device)

    tp.manual_seed(101)
    rand_vals = tp.randn(256, 64, dtype=tp.float32, device=device) * 3.0

    for tensor in (edges, rand_vals, tp.empty((0, 32), dtype=tp.float32, device=device)):
        actual = _encode_e2m1_tensor(tensor)
        expected = _ref_encode_e2m1_loop(tensor)
        assert actual.dtype == tp.uint8
        assert actual.device == tensor.device
        assert tp.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out_dtype", [tp.uint8, tp.int64])
def test_vectorized_nf4_encoder_bit_exact_including_tie_breaking(device, out_dtype):
    """Vectorized NF4 encoder matches the 15-step midpoint-loop oracle
    bit-for-bit on all exact midpoints, levels, extremes, NaNs, and randoms.
    """
    edge_vals = list(_NF4_LEVELS) + [
        -1.5,
        1.5,
        -0.0,
        0.0,
        float("-inf"),
        float("inf"),
        float("nan"),
    ]
    for mp in _NF4_MIDPOINTS:
        for delta in (-1e-6, 0.0, 1e-6):
            edge_vals.append(mp + delta)
    edges = tp.tensor(edge_vals, dtype=tp.float32, device=device)

    tp.manual_seed(202)
    rand_vals = (tp.rand(128, 64, dtype=tp.float32, device=device) * 2.4) - 1.2

    for tensor in (edges, rand_vals, tp.empty((0, 64), dtype=tp.float32, device=device)):
        actual = _encode_nf4_tensor(tensor, dtype=out_dtype)
        expected = _ref_encode_nf4_loop(tensor, dtype=out_dtype)
        assert actual.dtype == out_dtype
        assert actual.device == tensor.device
        assert tp.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "cfg,expected_cls",
    [
        (nvfp4_weight_only(), NVFP4Tensor),
        (mxfp4_weight_only(block_size=32), MXFP4Tensor),
        (nf4_weight_only(block_size=64, double_quant=True), NF4Tensor),
        (nf4_weight_only(block_size=64, double_quant=False), NF4Tensor),
    ],
)
def test_qat_fake_quant_e2m1_and_nf4_exact_and_differentiable(device, cfg, expected_cls):
    """Vectorized QAT STE matches exact codebook lookup, propagates gradients,
    and converts cleanly into the target quantized weight subclass.
    """
    tp.manual_seed(303)
    w = nn.Parameter(tp.randn(32, 64, dtype=tp.float32, device=device))
    q = _fake_quant_weight(w, cfg)
    assert q.shape == w.shape
    assert q.dtype == w.dtype
    assert q.device == w.device
    assert tp.isfinite(q).all().item()

    # Exact forward agreement with reference midpoint lookup for NF4/E2M1.
    if isinstance(cfg, type(nf4_weight_only())):
        blocks = w.detach().reshape(32, 1, 64)
        scale = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        norm = (blocks / scale).clamp(-1.0, 1.0)
        ref_code = _ref_encode_nf4_loop(norm, dtype=tp.int64)
        lut = tp.tensor(list(_NF4_LEVELS), dtype=tp.float32, device=device)
        ref_q = (tp.index_select(lut, 0, ref_code.reshape(-1)).reshape(norm.shape) * scale).reshape(32, 64)
        assert tp.equal(q.detach(), ref_q)

    # STE backward passes gradients directly to weight.
    loss = (q * tp.linspace(-1.0, 1.0, 32 * 64, device=device).reshape(32, 64)).sum()
    loss.backward()
    assert w.grad is not None
    assert tp.isfinite(w.grad).all().item()
    assert float(w.grad.abs().max().item()) > 0.0

    # End-to-end QAT prepare -> step -> convert.
    model = nn.Sequential(nn.Linear(64, 32, device=device))
    x = tp.randn(4, 64, device=device)
    quantize_(model, qat(cfg, step="prepare"))
    y = model(x)
    y.sum().backward()
    assert model[0].weight.grad is not None
    quantize_(model, qat(cfg, step="convert"))
    assert isinstance(model[0].weight, expected_cls)


@pytest.mark.parametrize("device", DEVICES)
def test_compile_vectorized_e2m1_nf4_and_qat_fake_quant(device):
    """tp.compile must trace vectorized E2M1/NF4 encoders and QAT fake-quant
    without triggering Proxy boolean control-flow errors.
    """
    tp.manual_seed(314)
    x = tp.randn(16, 32, dtype=tp.float32, device=device)

    @tp.compile
    def encode_both(inp):
        return _encode_e2m1_tensor(inp), _encode_nf4_tensor(inp)

    e2m1_c, nf4_c = encode_both(x)
    assert tp.equal(e2m1_c, _encode_e2m1_tensor(x))
    assert tp.equal(nf4_c, _encode_nf4_tensor(x))

    for cfg in (nvfp4_weight_only(), nf4_weight_only(block_size=64)):
        model = nn.Sequential(nn.Linear(64, 32, device=device))
        quantize_(model, qat(cfg, step="prepare"))
        inp = tp.randn(4, 64, device=device)
        ref = model(inp).detach()
        compiled = tp.compile(model)
        out = compiled(inp)
        assert tp.allclose(out, ref, atol=1e-5, rtol=1e-5)
        out.sum().backward()
        assert model[0].weight.grad is not None


# ---------------------------------------------------------------------------
# 2. NVFP4Tensor._cat_tensors: zero .item() GPU-CPU syncs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_nvfp4_cat_tensors_eliminates_item_syncs(device, monkeypatch):
    """NVFP4Tensor._cat_tensors must never call .item() for either shared,
    equal-value, or distinct global scales, while preserving dequantized values.
    """
    tp.manual_seed(404)
    w_full = tp.randn(64, 64, dtype=tp.float32, device=device)
    nv_full = NVFP4Tensor.from_float(w_full)

    # Case A: narrow views sharing the exact same _zero tensor.
    top = nv_full.narrow(0, 0, 32)
    bot = nv_full.narrow(0, 32, 32)

    # Case B: distinct tensors with equal global scales (cloned _zero).
    bot_cloned_zero = NVFP4Tensor._from_payload(
        {"_qdata": bot._qdata.clone(), "_scale": bot._scale.clone(), "_zero": bot._zero.clone()},
        bot._base_shape,
        None,
        bot._logical_dtype,
        bot._config,
        False,
    )

    # Case C: distinct tensors with materially different global scales.
    nv_small = NVFP4Tensor.from_float(tp.randn(32, 64, dtype=tp.float32, device=device) * 0.5)
    nv_large = NVFP4Tensor.from_float(tp.randn(32, 64, dtype=tp.float32, device=device) * 4.0)
    ref_diff_dense = tp.cat([nv_small.dequantize(tp.float32), nv_large.dequantize(tp.float32)], dim=0)

    item_calls = []
    orig_item = tp.Tensor.item

    def _forbid_item(self, *args, **kwargs):
        item_calls.append(self.shape)
        return orig_item(self, *args, **kwargs)

    monkeypatch.setattr(tp.Tensor, "item", _forbid_item)
    try:
        cat_shared = tp.cat([top, bot], dim=0)
        cat_equal = tp.cat([top, bot_cloned_zero], dim=0)
        cat_diff = tp.cat([nv_small, nv_large], dim=0)
    finally:
        monkeypatch.setattr(tp.Tensor, "item", orig_item)

    assert item_calls == [], f"NVFP4Tensor._cat_tensors called .item(): {item_calls}"

    assert isinstance(cat_shared, NVFP4Tensor)
    assert isinstance(cat_equal, NVFP4Tensor)
    assert isinstance(cat_diff, NVFP4Tensor)
    assert tp.equal(cat_shared.dequantize(tp.float32), nv_full.dequantize(tp.float32))
    assert tp.equal(cat_equal.dequantize(tp.float32), nv_full.dequantize(tp.float32))

    # Rescaled concatenation preserves dequantized values accurately and tracks max global scale.
    got_diff = cat_diff.dequantize(tp.float32)
    rel_err = float(((got_diff - ref_diff_dense).norm() / (ref_diff_dense.norm() + 1e-12)).item())
    assert rel_err < 0.08
    expected_gmax = max(float(nv_small.global_scale.item()), float(nv_large.global_scale.item()))
    assert math.isclose(float(cat_diff.global_scale.item()), expected_gmax, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 3. Multiprocessing _fdsharer unconsumed dup(fd) cleanup
# ---------------------------------------------------------------------------


def _discard_shared_fd_child(q_in, q_out):
    # Receive a pickled SharedFd, discard it WITHOUT calling detach(), then
    # force GC so __del__ sends the remote cancel request, and afterwards verify
    # a second real SharedFd transfer on the same peer connection still works.
    sf_discard = q_in.get(timeout=30)
    del sf_discard
    gc.collect()
    q_out.put("discarded")

    sf_live = q_in.get(timeout=30)
    fd = sf_live.detach()
    try:
        data = os.pread(fd, 5, 0)
    finally:
        os.close(fd)
    q_out.put(data)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract socket fdsharer")
def test_fdsharer_reclaims_unconsumed_local_and_remote_descriptors():
    """Verify _fdsharer cleans up unconsumed dup(fd) entries locally, via
    explicit close(), via cross-process remote cancel, and under orphan pressure.
    """
    from tensorplay.multiprocessing import _fdsharer

    # 1. Local unpickled SharedFd GC + explicit close() release FDs immediately.
    src_fd = os.memfd_create("tp-fdsharer-local-test", flags=os.MFD_CLOEXEC)
    try:
        os.ftruncate(src_fd, 64)
        os.pwrite(src_fd, b"hello", 0)
        # Warm listener once so listener socket FD is part of baseline.
        warm = _fdsharer.SharedFd(src_fd)
        warm.close()

        pending_before = len(_fdsharer._pending)
        fds_before = _open_fd_count()

        for _ in range(32):
            sf = _fdsharer.SharedFd(src_fd)
            del sf
        gc.collect()

        assert len(_fdsharer._pending) == pending_before
        assert _open_fd_count() <= fds_before + 1

        # 2. Cross-process discarded SharedFd sends remote cancel & keeps channel alive.
        ctx = multiprocessing.get_context("fork")
        q_in, q_out = ctx.Queue(), ctx.Queue()
        proc = ctx.Process(target=_discard_shared_fd_child, args=(q_in, q_out))
        proc.start()
        try:
            sf_orphan = _fdsharer.SharedFd(src_fd)
            orphan_key = sf_orphan._id[1]
            q_in.put(sf_orphan)
            assert q_out.get(timeout=30) == "discarded"

            # Wait briefly for sender's _serve_connection thread to process cancel.
            deadline = time.monotonic() + 5.0
            while orphan_key in _fdsharer._pending and time.monotonic() < deadline:
                time.sleep(0.01)
            assert orphan_key not in _fdsharer._pending

            # Follow-up live detach on the same persistent connection must succeed.
            sf_live = _fdsharer.SharedFd(src_fd)
            q_in.put(sf_live)
            assert q_out.get(timeout=30) == b"hello"
        finally:
            q_in.close()
            q_out.close()
            proc.join(timeout=30)
        assert proc.exitcode == 0

        # 3. Orphaned pickled handles stay strictly bounded by _max_pending_fds().
        cap = _fdsharer._max_pending_fds()
        handles = []
        for _ in range(cap + 25):
            sf = _fdsharer.SharedFd(src_fd)
            _ = pickle.dumps(sf)  # marks _pickled=True without any consumer
            handles.append(sf._id)
        assert len(_fdsharer._pending) <= cap
        for handle in handles:
            _fdsharer.cancel(handle)
        assert len(_fdsharer._pending) == pending_before
    finally:
        os.close(src_fd)


# ---------------------------------------------------------------------------
# 4. DataLoader persistent_workers epoch re-seeding & queue cleanup
# ---------------------------------------------------------------------------


class _SeedProbeDataset(Dataset):
    def __init__(self, size: int):
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        info = get_worker_info()
        wid = -1 if info is None else info.id
        wseed = -1 if info is None else info.seed
        return (
            idx,
            wid,
            wseed,
            random.random(),
            float(np.random.rand()),
            float(tp.rand(1).item()),
        )


class _SizedIterableDataset(IterableDataset):
    def __init__(self, per_worker: int):
        self.per_worker = per_worker

    def __len__(self) -> int:
        return self.per_worker * 2

    def __iter__(self):
        info = get_worker_info()
        wid = 0 if info is None else info.id
        for i in range(self.per_worker):
            yield (wid, i)


def test_dataloader_persistent_workers_reseeds_per_epoch_with_generator():
    """persistent_workers=True re-seeds worker RNGs (random, numpy, tp,
    WorkerInfo.seed) each epoch using loader.generator with no cross-epoch
    seed collisions and resets _num_yielded across epochs.
    """
    ds = _SeedProbeDataset(size=8)

    def _collect_epochs(seed: int):
        gen = tp.Generator()
        gen.manual_seed(seed)
        loader = DataLoader(
            ds,
            batch_size=None,
            num_workers=2,
            persistent_workers=True,
            generator=gen,
        )
        epochs = []
        try:
            for _ in range(3):
                epochs.append(list(loader))
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()
        return epochs

    run1 = _collect_epochs(12345)
    run2 = _collect_epochs(12345)

    # Deterministic across identical seeded generators (including epoch 1 & 2!).
    assert run1 == run2

    # Distinct per-worker seeds across all 3 epochs with zero cross-epoch collisions.
    all_worker_seeds = set()
    epoch_rng_tuples = []
    for epoch in run1:
        worker_seeds = {row[1]: row[2] for row in epoch}
        assert set(worker_seeds.keys()) == {0, 1}
        assert worker_seeds[0] != worker_seeds[1]
        for wseed in worker_seeds.values():
            assert wseed not in all_worker_seeds, "worker seed collided across epochs"
            all_worker_seeds.add(wseed)
        epoch_rng_tuples.append(tuple((row[3], row[4], row[5]) for row in epoch))

    assert len(set(epoch_rng_tuples)) == 3

    # IterableDataset with __len__ + persistent_workers must not emit spurious
    # length warnings on epoch 2 (_num_yielded reset in _reset).
    iter_ds = _SizedIterableDataset(per_worker=3)
    iter_loader = DataLoader(
        iter_ds,
        batch_size=None,
        num_workers=2,
        persistent_workers=True,
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ep0 = list(iter_loader)
            ep1 = list(iter_loader)
        assert len(ep0) == 6
        assert len(ep1) == 6
        len_warnings = [
            str(w.message) for w in caught if "Length of IterableDataset" in str(w.message)
        ]
        assert not len_warnings, f"unexpected IterableDataset warnings: {len_warnings}"
    finally:
        if iter_loader._iterator is not None:
            iter_loader._iterator._shutdown_workers()


def test_dataloader_pin_memory_false_closes_worker_result_queue_no_fd_leak():
    """With pin_memory=False, DataLoader must close _worker_result_queue and
    reclaim all worker/queue file descriptors on full iteration and early break.
    """
    ds = TensorDataset(tp.arange(32, dtype=tp.float32).reshape(16, 2))
    loader = DataLoader(ds, batch_size=2, num_workers=2, pin_memory=False)

    # Warm up one cycle so any one-time multiprocessing/fdsharer FDs are established.
    it_warm = iter(loader)
    list(it_warm)
    assert it_warm._worker_result_queue._closed is True
    del it_warm
    gc.collect()

    fds_before = _open_fd_count()

    # Repeated full iterations + early breaks must close queues & keep FD count stable.
    for i in range(6):
        it = iter(loader)
        if i % 2 == 0:
            batches = list(it)
            assert len(batches) == 8
        else:
            first = next(it)
            assert first[0].shape == (2, 2)
            it._shutdown_workers()
        assert it._shutdown is True
        assert it._worker_result_queue._closed is True
        assert all(q._closed for q in it._index_queues)
        assert all(not w.is_alive() for w in it._workers)
        del it

    gc.collect()
    fds_after = _open_fd_count()
    assert fds_after <= fds_before + 2, (
        f"DataLoader(pin_memory=False) leaked FDs: before={fds_before}, after={fds_after}"
    )


def test_utils_data_preserves_submodules_and_device_agnostic_move():
    """Ensure Cycle 3A edits preserve standard submodule re-exports and
    device-agnostic _move_to_device behavior.
    """
    import tensorplay.utils.data as data_pkg
    from tensorplay.utils.data.dataloader import DataLoader as SubDataLoader
    from tensorplay.utils.data.dataset import TensorDataset as SubTensorDataset
    from tensorplay.utils.data.distributed import DistributedSampler
    from tensorplay.utils.data.sampler import RandomSampler

    assert SubDataLoader is data_pkg.DataLoader
    assert SubTensorDataset is data_pkg.TensorDataset
    assert DistributedSampler is data_pkg.DistributedSampler
    assert RandomSampler is data_pkg.RandomSampler

    ds = SubTensorDataset(tp.arange(6, dtype=tp.float32).reshape(3, 2))
    meta_loader = SubDataLoader(ds, batch_size=3, device="meta")
    batches = list(meta_loader)
    assert len(batches) == 1
    assert batches[0][0].device.type == "meta"
