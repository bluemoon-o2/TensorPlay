"""Unit tests for deform_conv2d backward bounds safety and determinism."""

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.vision.ops as vops


def _make_dcn_inputs(device: str, offset_scale: float = 0.5, seed: int = 42):
    rng = np.random.default_rng(seed)
    inp = tp.from_numpy(rng.standard_normal((2, 8, 12, 12)).astype(np.float32)).to(device)
    off = tp.from_numpy((rng.standard_normal((2, 18, 12, 12)) * offset_scale).astype(np.float32)).to(device)
    mask = tp.from_numpy(rng.uniform(0.5, 1.5, (2, 9, 12, 12)).astype(np.float32)).to(device)
    w = tp.from_numpy((rng.standard_normal((12, 8, 3, 3)) * 0.2).astype(np.float32)).to(device)
    b = tp.from_numpy(rng.standard_normal((12,)).astype(np.float32)).to(device)
    gy = tp.from_numpy(rng.standard_normal((2, 12, 12, 12)).astype(np.float32)).to(device)
    return inp, off, mask, w, b, gy


def test_deform_conv2d_cpu_backward_deterministic_with_oob_offsets():
    """Repeated CPU backward passes with out-of-bounds offsets must be identical."""
    inp0, off0, mask0, w0, b0, gy = _make_dcn_inputs("cpu", offset_scale=4.0, seed=42)
    ref_gi = None
    ref_gw = None
    ref_go = None
    ref_gm = None
    ref_gb = None
    for _ in range(6):
        inp = inp0.clone().requires_grad_(True)
        off = off0.clone().requires_grad_(True)
        mask = mask0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        y = vops.deform_conv2d(inp, off, w, b, (1, 1), (1, 1), (1, 1), mask)
        y.backward(gy)
        if ref_gi is None:
            ref_gi = inp.grad.clone()
            ref_gw = w.grad.clone()
            ref_go = off.grad.clone()
            ref_gm = mask.grad.clone()
            ref_gb = b.grad.clone()
        else:
            assert float((inp.grad - ref_gi).abs().max().item()) == 0.0
            assert float((w.grad - ref_gw).abs().max().item()) == 0.0
            assert float((off.grad - ref_go).abs().max().item()) == 0.0
            assert float((mask.grad - ref_gm).abs().max().item()) == 0.0
            assert float((b.grad - ref_gb).abs().max().item()) == 0.0


def test_deform_conv2d_cpu_backward_extreme_offsets_finite():
    """Large positive/negative offsets beyond feature bounds must produce finite grads."""
    inp, off, mask, w, b, gy = _make_dcn_inputs("cpu", offset_scale=50.0, seed=7)
    inp.requires_grad_(True)
    off.requires_grad_(True)
    mask.requires_grad_(True)
    w.requires_grad_(True)
    b.requires_grad_(True)
    y = vops.deform_conv2d(inp, off, w, b, (1, 1), (1, 1), (1, 1), mask)
    y.backward(gy)
    for g in (inp.grad, off.grad, mask.grad, w.grad, b.grad):
        assert g is not None
        assert bool(tp.isfinite(g).all().item())
    # Bias gradient equals spatial+batch sum of grad_output regardless of offsets.
    expected_gb = gy.sum(dim=(0, 2, 3))
    assert float((b.grad - expected_gb).abs().max().item()) < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_deform_conv2d_cuda_backward_matches_cpu_with_oob_offsets():
    """CUDA deform_conv2d backward with OOB offsets matches CPU without illegal writes."""
    inp_c, off_c, mask_c, w_c, b_c, gy_c = _make_dcn_inputs("cpu", offset_scale=4.0, seed=13)
    inp_g = inp_c.cuda().requires_grad_(True)
    off_g = off_c.cuda().requires_grad_(True)
    mask_g = mask_c.cuda().requires_grad_(True)
    w_g = w_c.cuda().requires_grad_(True)
    b_g = b_c.cuda().requires_grad_(True)
    gy_g = gy_c.cuda()

    inp_c.requires_grad_(True)
    off_c.requires_grad_(True)
    mask_c.requires_grad_(True)
    w_c.requires_grad_(True)
    b_c.requires_grad_(True)

    y_c = vops.deform_conv2d(inp_c, off_c, w_c, b_c, (1, 1), (1, 1), (1, 1), mask_c)
    y_c.backward(gy_c)
    y_g = vops.deform_conv2d(inp_g, off_g, w_g, b_g, (1, 1), (1, 1), (1, 1), mask_g)
    y_g.backward(gy_g)
    tp.cuda.synchronize()

    assert float((y_g.cpu() - y_c).abs().max().item()) < 1e-4
    assert float((inp_g.grad.cpu() - inp_c.grad).abs().max().item()) < 1e-4
    assert float((w_g.grad.cpu() - w_c.grad).abs().max().item()) < 1e-4
    assert float((off_g.grad.cpu() - off_c.grad).abs().max().item()) < 1e-4
    assert float((mask_g.grad.cpu() - mask_c.grad).abs().max().item()) < 1e-4
    assert float((b_g.grad.cpu() - b_c.grad).abs().max().item()) < 1e-4
