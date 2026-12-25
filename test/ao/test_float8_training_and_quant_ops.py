"""Comprehensive CPU + CUDA tests for FP8 training and AO quantization operators.

Covers:
1. Production Float8 training API (``Float8LinearConfig``, ``Float8Linear``,
   ``convert_to_float8_training``, ``sync_float8_amax_and_scale_history``):
   dynamic tensor-wise, dynamic row-wise, and delayed tensor-wise scaling,
   forward/backward gradient fidelity vs BF16/FP32 reference ``nn.Linear``,
   ring-buffer ``amax_history`` rotation & eviction, ``pad_inner_dim``,
   ``module_filter_fn``, and multi-step training convergence.
2. Native CUDA inference dispatch in ``Float8WeightOnlyInferenceLinear``
   (``_weight_fp8_mm``) and ``Float8DynamicActivationInferenceLinear``
   (``_scaled_mm``), plus ``Float8MixedPrecisionTrainingLinear`` fast-accum.
3. AWQ calibration hoisting (exact match + halved ``F.linear`` call count)
   and GPTQ block-diagonal extraction accuracy.
4. Real group-wise INT4 weight quantization & GEMM in
   ``Int8DynActInt4WeightLinear`` (``groupsize=32`` vs ``groupsize=in_features``,
   validation of invalid ``groupsize``, and STE backward including bias).
5. Native CUDA ``_sparse_semi_structured_mm`` / ``_addmm`` dispatch in
   ``SemiStructured24Tensor`` (interleaved & non-interleaved shapes, plain and
   2:4+INT8, with/without bias) on CPU and CUDA.
6. Zero-sync on-device FP8 scale updates in ``QuantizedKVCache`` (including
   outlier spikes) and safe MHA / GQA-2 / GQA-4 / GQA-8 attention across FP8,
   INT8, and INT4 on CPU and CUDA.
"""

from __future__ import annotations

import copy
import inspect

import pytest
import tensorplay as tp
from tensorplay import nn
from tensorplay.nn import functional as F

from tensorplay.ao import quantize_, sparsify_
from tensorplay.ao.nn import QuantizedKVCache
from tensorplay.ao.pruning import SemiStructured24Tensor, sparse_24
from tensorplay.ao.quantization import (
    AWQConfig,
    Float8DynamicActivationFloat8WeightConfig,
    Float8DynamicActivationInferenceLinear,
    Float8Linear,
    Float8LinearConfig,
    Float8MixedPrecisionTrainingLinear,
    Float8WeightOnlyInferenceLinear,
    Int8DynActInt4WeightLinear,
    Int4WeightOnlyConfig,
    ScalingGranularity,
    ScalingType,
    awq,
    convert_to_float8_training,
    gptq,
    gptq_quantize_weight,
    int4_weight_only,
    int8_dynamic_activation_int4_weight,
    sync_float8_amax_and_scale_history,
)

HAS_CUDA = tp.cuda.is_available()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _rel_l2(a: tp.Tensor, b: tp.Tensor) -> float:
    af = a.detach().to(tp.float32)
    bf = b.detach().to(tp.float32)
    return float(((af - bf).norm() / (bf.norm() + 1e-12)).item())


# ---------------------------------------------------------------------------
# 1. Production Float8 Training API
# ---------------------------------------------------------------------------


def test_float8_linear_config_validation_and_recipes():
    cfg_default = Float8LinearConfig()
    assert cfg_default.scaling_type is ScalingType.DYNAMIC
    assert cfg_default.scaling_granularity is ScalingGranularity.TENSORWISE
    assert cfg_default.use_fast_accum is True
    assert cfg_default.use_fast_accum_bwd is False

    cfg_tw = Float8LinearConfig.from_recipe_name("tensorwise")
    assert cfg_tw.scaling_type is ScalingType.DYNAMIC
    assert cfg_tw.scaling_granularity is ScalingGranularity.TENSORWISE

    cfg_rw = Float8LinearConfig(recipe_name="rowwise", pad_inner_dim=True)
    assert cfg_rw.scaling_type is ScalingType.DYNAMIC
    assert cfg_rw.scaling_granularity is ScalingGranularity.ROWWISE
    assert cfg_rw.pad_inner_dim is True

    cfg_del = Float8LinearConfig(
        recipe_name="delayed",
        amax_history_len=8,
        enable_fsdp_float8_all_gather=True,
    )
    assert cfg_del.scaling_type is ScalingType.DELAYED
    assert cfg_del.scaling_granularity is ScalingGranularity.TENSORWISE
    assert cfg_del.amax_history_len == 8
    assert cfg_del.enable_fsdp_float8_all_gather is True

    cfg_hp = Float8LinearConfig.from_recipe_name("rowwise_with_gw_hp")
    assert cfg_hp.scaling_granularity is ScalingGranularity.ROWWISE
    assert cfg_hp.grad_weight_hp is True

    with pytest.raises(ValueError):
        Float8LinearConfig(scaling_type="delayed", scaling_granularity="rowwise")
    with pytest.raises(ValueError):
        Float8LinearConfig(amax_history_len=0)
    with pytest.raises(ValueError):
        Float8LinearConfig(recipe_name="unknown_recipe")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "recipe",
    ["tensorwise", "rowwise", "delayed", "rowwise_with_gw_hp"],
)
@pytest.mark.parametrize("bias", [True, False])
def test_float8_linear_fwd_bwd_matches_reference(device, recipe, bias):
    tp.manual_seed(42)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    ref_lin = nn.Linear(64, 48, bias=bias, device=device, dtype=dtype)
    fp8_lin = Float8Linear.from_float(
        copy.deepcopy(ref_lin),
        config=Float8LinearConfig.from_recipe_name(recipe, amax_history_len=4),
    )

    x_ref = tp.randn(4, 16, 64, device=device, dtype=dtype, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    grad_out = tp.randn(4, 16, 48, device=device, dtype=dtype)

    y_ref = ref_lin(x_ref)
    y_ref.backward(grad_out)

    y_fp8 = fp8_lin(x_fp8)
    y_fp8.backward(grad_out)

    assert y_fp8.shape == y_ref.shape
    assert y_fp8.dtype == dtype
    assert _rel_l2(y_fp8, y_ref) < 0.08
    assert _rel_l2(x_fp8.grad, x_ref.grad) < 0.12
    assert _rel_l2(fp8_lin.weight.grad, ref_lin.weight.grad) < 0.12
    if bias:
        assert fp8_lin.bias.grad is not None
        assert _rel_l2(fp8_lin.bias.grad, ref_lin.bias.grad) < 0.02


@pytest.mark.parametrize("device", DEVICES)
def test_float8_delayed_scaling_amax_history_and_sync(device):
    tp.manual_seed(7)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    cfg = Float8LinearConfig(
        scaling_type=ScalingType.DELAYED,
        amax_history_len=3,
        amax_compute_algo="max",
    )
    model = nn.Sequential(nn.Linear(64, 64, device=device, dtype=dtype))
    convert_to_float8_training(model, config=cfg)
    layer = model[0]
    assert isinstance(layer, Float8Linear)
    assert layer.fp8_amax_history_x.shape == (3,)
    assert layer.fp8_scale_x.shape == (1,)

    # Step 1: magnitude ~ 2.0
    x1 = tp.full((16, 64), 2.0, device=device, dtype=dtype, requires_grad=True)
    y1 = model(x1)
    y1.backward(tp.full_like(y1, 1.5))
    sync_float8_amax_and_scale_history(model)
    assert layer.fp8_amax_history_x[0].item() == pytest.approx(2.0, rel=1e-2)
    assert layer.fp8_scale_x.item() == pytest.approx(2.0 / 448.0, rel=1e-2)
    assert layer.fp8_amax_history_d_y[0].item() == pytest.approx(1.5, rel=1e-2)
    assert layer.fp8_scale_d_y.item() == pytest.approx(1.5 / 57344.0, rel=1e-2)

    # Step 2: spike magnitude ~ 10.0; forward uses Step 1 delayed scale,
    # then sync updates scale to reflect max(10.0, 2.0) = 10.0.
    x2 = tp.full((16, 64), 10.0, device=device, dtype=dtype, requires_grad=True)
    y2 = model(x2)
    y2.backward(tp.full_like(y2, 4.0))
    assert layer.fp8_amax_history_x[0].item() == pytest.approx(10.0, rel=1e-2)
    assert layer.fp8_amax_history_x[1].item() == pytest.approx(2.0, rel=1e-2)
    sync_float8_amax_and_scale_history(model)
    assert layer.fp8_scale_x.item() == pytest.approx(10.0 / 448.0, rel=1e-2)

    # Steps 3, 4, 5 with magnitude 1.0 evict the 10.0 spike from history len 3.
    for _ in range(3):
        xk = tp.full((16, 64), 1.0, device=device, dtype=dtype, requires_grad=True)
        yk = model(xk)
        yk.backward(tp.full_like(yk, 0.5))
        sync_float8_amax_and_scale_history(model)
    assert layer.fp8_amax_history_x.amax().item() == pytest.approx(1.0, rel=1e-2)
    assert layer.fp8_scale_x.item() == pytest.approx(1.0 / 448.0, rel=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_float8_delayed_scaling_checkpoint_roundtrip_eval_and_resume(device):
    import io

    tp.manual_seed(11)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    cfg = Float8LinearConfig(
        scaling_type=ScalingType.DELAYED,
        amax_history_len=4,
        amax_compute_algo="max",
    )

    m1 = nn.Sequential(nn.Linear(64, 48, device=device, dtype=dtype))
    convert_to_float8_training(m1, config=cfg)

    # Train m1 for two steps with distinct input scales so delayed buffers are populated.
    for mag in (2.0, 5.0):
        x_step = tp.randn(16, 64, device=device, dtype=dtype) * mag
        y = m1(x_step)
        y.backward(tp.randn_like(y))
        sync_float8_amax_and_scale_history(m1)

    # Save & reload state_dict into a fresh delayed-scaling model m2.
    buf = io.BytesIO()
    tp.save(m1.state_dict(), buf)
    buf.seek(0)
    loaded_sd = tp.load(buf, weights_only=True)

    m2 = nn.Sequential(nn.Linear(64, 48, device=device, dtype=dtype))
    convert_to_float8_training(m2, config=cfg)
    m2.load_state_dict(loaded_sd)

    assert m2[0]._amax_recorded_x is True
    assert m2[0]._amax_recorded_w is True
    assert m2[0]._amax_recorded_d_y is True
    assert m2[0]._amax_dirty_x is False

    # Eval mode: use an input with a much smaller magnitude so dynamic scaling
    # would diverge from the loaded delayed scale; outputs must match identically.
    m1.eval()
    m2.eval()
    x_eval = tp.randn(8, 64, device=device, dtype=dtype) * 0.05
    with tp.no_grad():
        y1_eval = m1(x_eval)
        y2_eval = m2(x_eval)
    assert bool(tp.equal(y1_eval, y2_eval)), (
        f"Loaded delayed Float8Linear eval output drifted: max diff "
        f"{(y1_eval.float() - y2_eval.float()).abs().max().item()}"
    )

    # Resumed training step: history must roll (not overwrite slot 0) and match m1 identically.
    m1.train()
    m2.train()
    x_res = tp.randn(16, 64, device=device, dtype=dtype) * 3.0
    g_res = tp.randn(16, 48, device=device, dtype=dtype)
    prev_h0 = m1[0].fp8_amax_history_x[0].item()

    y1_res = m1(x_res)
    y1_res.backward(g_res)
    y2_res = m2(x_res)
    y2_res.backward(g_res)

    assert bool(tp.equal(y1_res, y2_res))
    assert m2[0].fp8_amax_history_x[1].item() == pytest.approx(prev_h0, rel=1e-6)
    tp.testing.assert_close(m2[0].fp8_amax_history_x, m1[0].fp8_amax_history_x, atol=0.0, rtol=0.0)
    tp.testing.assert_close(m2[0].fp8_amax_history_w, m1[0].fp8_amax_history_w, atol=0.0, rtol=0.0)
    tp.testing.assert_close(m2[0].fp8_amax_history_d_y, m1[0].fp8_amax_history_d_y, atol=0.0, rtol=0.0)

    sync_float8_amax_and_scale_history(m1)
    sync_float8_amax_and_scale_history(m2)
    tp.testing.assert_close(m2[0].fp8_scale_x, m1[0].fp8_scale_x, atol=0.0, rtol=0.0)
    tp.testing.assert_close(m2[0].fp8_scale_w, m1[0].fp8_scale_w, atol=0.0, rtol=0.0)
    tp.testing.assert_close(m2[0].fp8_scale_d_y, m1[0].fp8_scale_d_y, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise", "delayed"])
def test_convert_to_float8_training_convergence_and_filter(device, recipe):
    tp.manual_seed(13)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32

    class _TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 64, device=device, dtype=dtype)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(64, 32, device=device, dtype=dtype)
            self.head = nn.Linear(32, 16, device=device, dtype=dtype)

        def forward(self, x):
            return self.head(self.fc2(self.act(self.fc1(x))))

    model = _TinyMLP()
    cfg = Float8LinearConfig.from_recipe_name(recipe, amax_history_len=8)
    convert_to_float8_training(
        model,
        config=cfg,
        module_filter_fn=lambda mod, fqn: fqn != "head",
    )
    assert isinstance(model.fc1, Float8Linear)
    assert isinstance(model.fc2, Float8Linear)
    assert isinstance(model.head, nn.Linear) and not isinstance(model.head, Float8Linear)

    x = tp.randn(32, 64, device=device, dtype=dtype)
    target = tp.randn(32, 16, device=device, dtype=dtype)
    opt = tp.optim.AdamW(model.parameters(), lr=1e-2)

    losses = []
    for _ in range(25):
        opt.zero_grad()
        out = model(x)
        loss = ((out.to(tp.float32) - target.to(tp.float32)) ** 2).mean()
        loss.backward()
        if recipe == "delayed":
            sync_float8_amax_and_scale_history(model)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.4, f"{recipe} did not converge: {losses[:3]} -> {losses[-3:]}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise", "delayed"])
def test_float8_linear_pad_inner_dim_non_multiple_of_16(device, recipe):
    tp.manual_seed(19)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    ref = nn.Linear(37, 29, bias=True, device=device, dtype=dtype)
    fp8 = Float8Linear.from_float(
        copy.deepcopy(ref),
        config=Float8LinearConfig.from_recipe_name(recipe, pad_inner_dim=True),
    )
    x_ref = tp.randn(13, 37, device=device, dtype=dtype, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    go = tp.randn(13, 29, device=device, dtype=dtype)

    ref(x_ref).backward(go)
    y_fp8 = fp8(x_fp8)
    y_fp8.backward(go)

    assert y_fp8.shape == (13, 29)
    assert _rel_l2(y_fp8, ref(x_ref.detach())) < 0.09
    assert _rel_l2(x_fp8.grad, x_ref.grad) < 0.14
    assert _rel_l2(fp8.weight.grad, ref.weight.grad) < 0.14


@pytest.mark.parametrize("device", DEVICES)
def test_float8_mixed_precision_training_respects_use_fast_accum(device):
    tp.manual_seed(23)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    model = nn.Linear(64, 32, bias=True, device=device, dtype=dtype)
    quantize_(model, Float8DynamicActivationFloat8WeightConfig(use_fast_accum=True))
    assert isinstance(model, Float8MixedPrecisionTrainingLinear)
    assert model.use_fast_accum is True

    x = tp.randn(32, 64, device=device, dtype=dtype, requires_grad=True)
    y = model(x)
    y.sum().backward()
    assert x.grad is not None and model.weight.grad is not None
    assert bool(tp.isfinite(y).all())
    assert bool(tp.isfinite(x.grad).all())
    assert bool(tp.isfinite(model.weight.grad).all())


# ---------------------------------------------------------------------------
# 2. Native CUDA Inference Dispatch for Float8 Inference Modules
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("M", [1, 8, 32])
@pytest.mark.parametrize("bias", [True, False])
def test_float8_inference_modules_native_cuda_dispatch(monkeypatch, dtype, M, bias):
    tp.manual_seed(31)
    base = nn.Linear(128, 64, bias=bias, device="cuda", dtype=dtype)
    x = tp.randn(M, 128, device="cuda", dtype=dtype)
    with tp.no_grad():
        ref = base(x)

    # Weight-only inference -> dispatches to tp._C._weight_fp8_mm
    wo = Float8WeightOnlyInferenceLinear.from_float(base)
    wo_calls = []
    orig_wo_mm = tp._C._weight_fp8_mm

    def _spy_wo_mm(*args, **kwargs):
        wo_calls.append(True)
        return orig_wo_mm(*args, **kwargs)

    monkeypatch.setattr(tp._C, "_weight_fp8_mm", _spy_wo_mm)
    with tp.no_grad():
        y_wo = wo(x)
    assert len(wo_calls) == 1, "Float8WeightOnlyInferenceLinear did not dispatch to _weight_fp8_mm"
    assert y_wo.dtype == dtype and y_wo.shape == (M, 64)
    assert _rel_l2(y_wo, ref) < 0.06

    # Dynamic-activation inference -> dispatches to tp._C._scaled_mm
    da = Float8DynamicActivationInferenceLinear.from_float(base)
    da_calls = []
    orig_scaled_mm = tp._C._scaled_mm

    def _spy_scaled_mm(*args, **kwargs):
        da_calls.append(True)
        return orig_scaled_mm(*args, **kwargs)

    monkeypatch.setattr(tp._C, "_scaled_mm", _spy_scaled_mm)
    with tp.no_grad():
        y_da = da(x)
    assert len(da_calls) == 1, "Float8DynamicActivationInferenceLinear did not dispatch to _scaled_mm"
    assert y_da.dtype == dtype and y_da.shape == (M, 64)
    assert _rel_l2(y_da, ref) < 0.08


# ---------------------------------------------------------------------------
# 3. AWQ Hoisting & GPTQ Block-Diagonal Calibration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_awq_hoisted_orig_out_halves_linear_calls_and_matches_reference(monkeypatch, device):
    tp.manual_seed(41)
    w = tp.randn(32, 64, device=device)
    w[:, :4] = w[:, :4] * 8.0
    b = tp.randn(32, device=device)
    x = tp.randn(64, 64, device=device)
    x[:, :4] = x[:, :4] * 5.0

    lin = nn.Linear(64, 32, bias=True, device=device)
    with tp.no_grad():
        lin.weight.copy_(w)
        lin.bias.copy_(b)

    # Exact reference scale search (unhoisted formula)
    from tensorplay.ao.quantization.awq import AWQObserver, _get_act_scale, _quantize_dequant_int4

    x_max = _get_act_scale(x)
    ref_orig = F.linear(x, w, b)
    best_loss = float("inf")
    ref_scales = None
    search_size = 20
    for i in range(search_size):
        ratio = i * 1.0 / search_size
        s = x_max.pow(ratio).to(w.dtype).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        wq = _quantize_dequant_int4(w * s, 32)
        q_out = F.linear(x / s, wq, b)
        loss = float(((ref_orig - q_out) ** 2).mean().item())
        if loss < best_loss:
            best_loss = loss
            ref_scales = s

    # Count F.linear invocations during AWQObserver.calculate_qparams
    obs = AWQObserver(lin.weight, lin.bias, scale_search_space_size=search_size, groupsize=32)
    obs(x, ref_orig)
    linear_calls = []
    orig_linear = F.linear

    def _counting_linear(*args, **kwargs):
        linear_calls.append(True)
        return orig_linear(*args, **kwargs)

    monkeypatch.setattr(F, "linear", _counting_linear)
    got_scales = obs.calculate_qparams()
    # Must be 1 (orig_out) + search_size (candidates), NOT 2 * search_size
    assert len(linear_calls) == 1 + search_size
    tp.testing.assert_close(got_scales, ref_scales, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("actorder", [False, True])
def test_gptq_block_diagonal_calibration_beats_rtn(device, actorder):
    tp.manual_seed(51)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    latent = tp.randn(256, 32, dtype=dtype, device=device)
    proj = tp.randn(32, 256, dtype=dtype, device=device) * 0.25
    x = (latent @ proj).to(dtype)
    x[:, :8] = x[:, :8] * 12.0

    base = nn.Sequential(nn.Linear(256, 64, dtype=dtype, device=device))
    with tp.no_grad():
        ref = base(x)

    m_rtn = copy.deepcopy(base)
    quantize_(m_rtn, Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True))
    err_rtn = _rel_l2(m_rtn(x), ref)

    m_gptq = copy.deepcopy(base)
    cfg_prep = gptq(
        Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True),
        step="prepare",
        blocksize=64,
        actorder=actorder,
    )
    cfg_conv = gptq(
        Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True),
        step="convert",
        blocksize=64,
        actorder=actorder,
    )
    quantize_(m_gptq, cfg_prep)
    with tp.no_grad():
        m_gptq(x)
    quantize_(m_gptq, cfg_conv)
    err_gptq = _rel_l2(m_gptq(x), ref)
    assert err_gptq < err_rtn, f"GPTQ err {err_gptq} not better than RTN {err_rtn}"


# ---------------------------------------------------------------------------
# 4. Real Group-Wise INT8-Dyn-Act / INT4-Weight
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_int8_dyn_act_int4_weight_real_groupwise_and_validation(device):
    tp.manual_seed(61)
    K, N = 128, 32
    # Place a strong weight outlier in group 0 while groups 1..3 hold moderate
    # weights; per-row quantization destroys precision in groups 1..3 whereas
    # groupsize=32 isolates the outlier to group 0.
    w = tp.randn(N, K, device=device) * 0.5
    w[:, 0] = 25.0
    b = tp.randn(N, device=device) * 0.1
    x = tp.randn(16, K, device=device)
    x[:, 0] = x[:, 0] * 0.1
    ref = F.linear(x, w, b)

    lin_row = Int8DynActInt4WeightLinear(K, N, bias=True, groupsize=K).to(device)
    lin_grp = Int8DynActInt4WeightLinear(K, N, bias=True, groupsize=32).to(device)
    with tp.no_grad():
        lin_row.weight.copy_(w)
        lin_row.bias.copy_(b)
        lin_grp.weight.copy_(w)
        lin_grp.bias.copy_(b)

    _, scales_row = lin_row.quantize_weight()
    _, scales_grp = lin_grp.quantize_weight()
    assert scales_row.shape == (N, 1)
    assert scales_grp.shape == (N, K // 32)
    # Group 0 has a much larger scale than groups 1..3.
    assert float(scales_grp[:, 0].mean().item()) > 10.0 * float(scales_grp[:, 1:].mean().item())

    out_row = lin_row(x)
    out_grp = lin_grp(x)
    err_row = _rel_l2(out_row, ref)
    err_grp = _rel_l2(out_grp, ref)
    assert err_grp < err_row * 0.6, f"expected groupsize=32 err {err_grp} << per-row err {err_row}"

    # Verify non-16-aligned groupsize (groupsize=8) further reduces error and supports autograd
    lin_g8 = Int8DynActInt4WeightLinear(K, N, bias=True, groupsize=8).to(device)
    with tp.no_grad():
        lin_g8.weight.copy_(w)
        lin_g8.bias.copy_(b)
    x_req = x.clone().requires_grad_(True)
    y_g8 = lin_g8(x_req)
    err_g8 = _rel_l2(y_g8, ref)
    assert err_g8 < err_grp, f"expected groupsize=8 err {err_g8} < groupsize=32 err {err_grp}"
    y_g8.sum().backward()
    assert x_req.grad is not None and lin_g8.weight.grad is not None and lin_g8.bias.grad is not None

    # Invalid groupsize must raise ValueError instead of being silently ignored
    for bad_g in (0, -32, 30, 96, 256):
        with pytest.raises(ValueError):
            Int8DynActInt4WeightLinear(K, N, groupsize=bad_g)
        with pytest.raises(ValueError):
            quantize_(nn.Linear(K, N), int8_dynamic_activation_int4_weight(groupsize=bad_g))


# ---------------------------------------------------------------------------
# 5. SemiStructured24Tensor Native CUDA Dispatch & Numerical Fidelity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(64, 128), (48, 32), (16, 16)])
@pytest.mark.parametrize("quantize_values", [None, "int8"])
@pytest.mark.parametrize("bias", [True, False])
def test_semi_structured_24_linear_matches_dense(device, shape, quantize_values, bias):
    tp.manual_seed(71)
    N, K = shape
    dtypes = [tp.bfloat16, tp.float16] if device == "cuda" else [tp.float32]
    for dtype in dtypes:
        lin = nn.Linear(K, N, bias=bias, device=device, dtype=dtype)
        sparsify_(lin, sparse_24(method="magnitude", quantize_values=quantize_values))
        assert isinstance(lin.weight, SemiStructured24Tensor)
        x = tp.randn(2, 7, K, device=device, dtype=dtype)
        with tp.no_grad():
            got = lin(x)
            dense_w = lin.weight.dequantize(dtype)
            ref = F.linear(x, dense_w, lin.bias)
        assert got.shape == ref.shape and got.dtype == dtype
        tol = 0.02 if dtype in (tp.bfloat16, tp.float16) else 1e-4
        assert _rel_l2(got, ref) < tol


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("quantize_values", [None, "int8"])
def test_semi_structured_24_dispatches_native_cuda_kernel(monkeypatch, bias, quantize_values):
    tp.manual_seed(73)
    lin = nn.Linear(128, 64, bias=bias, device="cuda", dtype=tp.bfloat16)
    sparsify_(lin, sparse_24(method="magnitude", quantize_values=quantize_values))
    x = tp.randn(8, 128, device="cuda", dtype=tp.bfloat16)

    native_calls = []
    if bias:
        orig_fn = tp._C._sparse_semi_structured_addmm

        def _spy(*args, **kwargs):
            native_calls.append(True)
            return orig_fn(*args, **kwargs)

        monkeypatch.setattr(tp._C, "_sparse_semi_structured_addmm", _spy)
    else:
        orig_fn = tp._C._sparse_semi_structured_mm

        def _spy(*args, **kwargs):
            native_calls.append(True)
            return orig_fn(*args, **kwargs)

        monkeypatch.setattr(tp._C, "_sparse_semi_structured_mm", _spy)

    # Also prove _dequantize_canonical is NOT called during native CUDA forward
    def _forbid_dequant(*args, **kwargs):
        raise AssertionError("SemiStructured24Tensor fell back to dense _dequantize_canonical on CUDA")

    monkeypatch.setattr(lin.weight, "_dequantize_canonical", _forbid_dequant)
    with tp.no_grad():
        out = lin(x)
    assert len(native_calls) == 1
    assert out.shape == (8, 64) and out.dtype == tp.bfloat16


# ---------------------------------------------------------------------------
# 6. QuantizedKVCache: Zero-Sync FP8 Update & MHA / GQA-2 / GQA-4 / GQA-8
# ---------------------------------------------------------------------------


def test_kv_cache_fp8_update_has_zero_host_sync_item_calls():
    src = inspect.getsource(QuantizedKVCache.update)
    assert ".item()" not in src, "QuantizedKVCache.update must not call .item() host syncs"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("qdtype,max_err", [("fp8", 0.08), ("int8", 0.04), ("int4", 0.25)])
@pytest.mark.parametrize("h_q,h_kv", [(8, 8), (8, 4), (8, 2), (8, 1)])
def test_kv_cache_mha_and_gqa_ratios(device, qdtype, max_err, h_q, h_kv):
    tp.manual_seed(81)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    B, S_prefill, S_decode, D = 1, 24, 8, 128

    cache = QuantizedKVCache(quant_dtype=qdtype, max_seq_len=64)
    k_prefill = tp.randn(B, h_kv, S_prefill, D, dtype=dtype, device=device)
    v_prefill = tp.randn(B, h_kv, S_prefill, D, dtype=dtype, device=device)
    assert cache.update(0, k_prefill, v_prefill) == S_prefill

    k_list = [k_prefill]
    v_list = [v_prefill]
    for step in range(S_decode):
        k_tok = tp.randn(B, h_kv, 1, D, dtype=dtype, device=device)
        v_tok = tp.randn(B, h_kv, 1, D, dtype=dtype, device=device)
        if step == 4:
            # Inject an outlier spike to exercise on-device scale growth
            k_tok = k_tok * 8.0
            v_tok = v_tok * 8.0
        k_list.append(k_tok)
        v_list.append(v_tok)
        assert cache.update(0, k_tok, v_tok) == S_prefill + step + 1

    q = tp.randn(B, h_q, 1, D, dtype=dtype, device=device)
    out = cache.attention(0, q)
    k_all = tp.cat(k_list, dim=2)
    v_all = tp.cat(v_list, dim=2)
    ref = F.scaled_dot_product_attention(
        q, k_all, v_all, enable_gqa=(h_q != h_kv)
    )
    assert out.shape == ref.shape
    assert bool(tp.isfinite(out).all())
    assert _rel_l2(out, ref) < max_err


def test_kv_cache_rejects_invalid_gqa_ratio():
    cache = QuantizedKVCache(quant_dtype="fp8")
    k = tp.randn(1, 3, 8, 64)
    v = tp.randn(1, 3, 8, 64)
    cache.update(0, k, v)
    q = tp.randn(1, 8, 1, 64)
    with pytest.raises(ValueError, match="multiple"):
        cache.attention(0, q)
