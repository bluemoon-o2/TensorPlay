"""Unit tests for upstream multi-chip runtime hooks (no accelerator card needed).

Verifies:
1. Optimizer foreach / fused / capturable device allowlists dynamically include
   the active PrivateUse1 backend name (e.g. ``npu``, ``musa``, ``mlu``, ``gcu``).
2. Activation checkpointing ``_capture_autocast_states`` includes the renamed
   PrivateUse1 backend name rather than only literal ``"privateuse1"``.
3. Stax ``target_registry`` distinguishes MTT S4000 (``mthreads-mp22``,
   ``warp_size=128``) from MTT S5000 / PH1 (``mthreads-mp31``, ``warp_size=32``)
   and PH1S (``mthreads-mp32``).
"""

from __future__ import annotations

import pytest

import tensorplay as tp
from tensorplay.compiler.backends.stax.target_registry import (
    get_target_spec,
    list_target_specs,
)
from tensorplay.optim.optimizer import _get_capturable_supported_devices
from tensorplay.utils import _foreach_utils, checkpoint


@pytest.mark.parametrize("backend_name", ["npu", "musa", "mlu", "gcu"])
def test_optimizer_allowlists_include_renamed_privateuse1(monkeypatch, backend_name):
    monkeypatch.setattr(
        tp._C, "_get_privateuse1_backend_name", lambda: backend_name
    )
    foreach_devs = _foreach_utils._get_foreach_kernels_supported_devices()
    fused_devs = _foreach_utils._get_fused_kernels_supported_devices()
    capturable_devs = _get_capturable_supported_devices()

    assert "cuda" in foreach_devs
    assert backend_name in foreach_devs

    assert "cuda" in fused_devs
    assert "cpu" in fused_devs
    assert "mps" in fused_devs
    assert backend_name in fused_devs

    assert "cuda" in capturable_devs
    assert backend_name in capturable_devs


def test_checkpoint_capture_autocast_checks_renamed_privateuse1(monkeypatch):
    probed: list[str] = []

    monkeypatch.setattr(tp._C, "_get_privateuse1_backend_name", lambda: "musa")
    monkeypatch.setattr(
        tp.amp,
        "is_autocast_available",
        lambda dev: (probed.append(dev) or dev in ("cpu", "musa")),
    )
    monkeypatch.setattr(
        tp, "is_autocast_enabled", lambda dev: dev == "musa"
    )
    monkeypatch.setattr(
        tp, "get_autocast_dtype", lambda dev: tp.bfloat16 if dev == "musa" else tp.float32
    )

    states = checkpoint._capture_autocast_states()
    assert "musa" in probed
    by_dev = {dev: (enabled, dtype) for dev, enabled, dtype, _ in states}
    assert by_dev["musa"] == (True, tp.bfloat16)


def test_stax_target_registry_musa_s4000_vs_s5000():
    names = set(list_target_specs())
    assert {"mthreads-mp22", "mthreads-mp31", "mthreads-mp32"}.issubset(names)

    s4000 = get_target_spec("mthreads-mp22")
    assert s4000.topology.profile_id == "mthreads-s4000"
    assert s4000.topology.arch == "mp_22"
    assert s4000.topology.warp_size == 128
    assert s4000.topology.shared_memory_per_sm_bytes == 96 * 1024
    assert not s4000.capabilities.async_mma
    assert not s4000.capabilities.tma_descriptor

    s5000 = get_target_spec("mthreads-mp31")
    assert s5000.topology.profile_id == "mthreads-s5000"
    assert s5000.topology.arch == "mp_31"
    assert s5000.topology.warp_size == 32
    assert s5000.topology.shared_memory_per_sm_bytes == 228 * 1024
    assert s5000.capabilities.async_mma
    assert s5000.capabilities.tma_descriptor

    ph1s = get_target_spec("mthreads-mp32")
    assert ph1s.topology.profile_id == "mthreads-ph1s"
    assert ph1s.topology.arch == "mp_32"
    assert ph1s.topology.warp_size == 32
