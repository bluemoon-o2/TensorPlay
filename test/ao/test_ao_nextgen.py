"""Comprehensive test suite for next-generation tensorplay.ao capabilities.

Covers:
1. Composable microscaling & 4-bit formats (NVFP4, MXFP4, MXFP8, NF4 + double quant):
   compression, accuracy, views/narrow/cat, device round-trip, FSDP2 shard/gather
   protocol, Stax compilation (zero lowering fallbacks), and weights_only=True
   serialization.
2. Accelerated CUDA quantized kernels (DP4A _int_mm M<=16, BF16/FP16
   _weight_int8pack_mm, fused _int8_mm_rescale_epilogue, shared-LUT
   _weight_fp8_mm, fused _quantize_fp8_rowwise, rowwise transposed _scaled_mm,
   GPU _nvfp4_pack/_nvfp4_dequant/_nvfp4_gemv).
3. Declarative FqnToConfig & sensitivity-driven auto_quantize_mixed_precision.
4. SOTA calibration & rotation: GPTQ, SmoothQuant, Hadamard/QuaRot, composable AWQ.
5. Modern two-step composable QAT (prepare -> train with autograd -> convert).
6. 2:4 Semi-Structured Sparsity (SemiStructured24Tensor + 2:4 INT8) & Wanda pruning.
7. QuantizedKVCache (FP8 native CUDA _fp8_kv_attention, INT8, INT4).
8. Low-bit optimizers (AdamW8bit, AdamW4bit) memory reduction & convergence.
"""

from __future__ import annotations

import copy
import io
import warnings

import pytest
import tensorplay as tp
from tensorplay import nn
from tensorplay.ao import (
    FqnToConfig,
    auto_quantize_mixed_precision,
    quantize_,
    sparsify_,
)
from tensorplay.ao.nn import QuantizedKVCache
from tensorplay.ao.optim import AdamW4bit, AdamW8bit
from tensorplay.ao.pruning import SemiStructured24Tensor, sparse_24
from tensorplay.ao.quantization import (
    AWQConfig,
    Float8Tensor,
    Float8WeightOnlyInferenceConfig,
    Float8DynamicActivationFloat8WeightInferenceConfig,
    Int4Tensor,
    Int4WeightOnlyConfig,
    Int8DynamicActivationInt8WeightConfig,
    Int8Tensor,
    Int8WeightOnlyConfig,
    MXFP4Tensor,
    MXFP8Tensor,
    NF4Tensor,
    NVFP4Tensor,
    QuantizedWeightTensor,
    fwht,
    gptq,
    hadamard_quantize,
    mxfp4_weight_only,
    mxfp8_weight_only,
    nf4_weight_only,
    nvfp4_weight_only,
    qat,
    smoothquant,
)

HAS_CUDA = tp.cuda.is_available()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _rel_l2(a: tp.Tensor, b: tp.Tensor) -> float:
    af = a.detach().to(tp.float32)
    bf = b.detach().to(tp.float32)
    return float(((af - bf).norm() / (bf.norm() + 1e-12)).item())


# ---------------------------------------------------------------------------
# 1. Top-level API discoverability
# ---------------------------------------------------------------------------


def test_ao_top_level_exports():
    import tensorplay.ao as ao

    names = dir(ao)
    for expected in (
        "nn",
        "ns",
        "optim",
        "pruning",
        "quantization",
        "quantize_",
        "sparsify_",
        "FqnToConfig",
        "auto_quantize_mixed_precision",
    ):
        assert expected in names
        assert getattr(ao, expected) is not None


# ---------------------------------------------------------------------------
# 2. Next-gen composable formats: NVFP4, MXFP4, MXFP8, NF4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "fmt_name,cfg_fn,tensor_cls,min_comp,max_rel_err",
    [
        ("nvfp4", lambda: nvfp4_weight_only(), NVFP4Tensor, 3.0, 0.16),
        ("mxfp4", lambda: mxfp4_weight_only(block_size=32), MXFP4Tensor, 3.2, 0.16),
        ("mxfp8", lambda: mxfp8_weight_only(block_size=32), MXFP8Tensor, 1.8, 0.05),
        ("nf4_dq", lambda: nf4_weight_only(block_size=64, double_quant=True), NF4Tensor, 3.2, 0.14),
        ("nf4", lambda: nf4_weight_only(block_size=64, double_quant=False), NF4Tensor, 3.2, 0.14),
    ],
)
def test_nextgen_formats_e2e(device, fmt_name, cfg_fn, tensor_cls, min_comp, max_rel_err):
    tp.manual_seed(42)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    mod = nn.Linear(128, 64, dtype=dtype, device=device)
    dense_bytes = 128 * 64 * 2 if dtype == tp.bfloat16 else 128 * 64 * 4
    x = tp.randn(8, 128, dtype=dtype, device=device)
    with tp.no_grad():
        ref = mod(x)
    quantize_(mod, cfg_fn())
    assert isinstance(mod, nn.Linear)
    assert isinstance(mod.weight, tensor_cls)
    assert isinstance(mod.weight, QuantizedWeightTensor)
    if dtype == tp.bfloat16:
        assert dense_bytes / mod.weight.payload_nbytes >= min_comp

    # Linear forward (both small M and wide M)
    with tp.no_grad():
        y_small = mod(x)
        x_wide = tp.randn(32, 128, dtype=dtype, device=device)
        y_wide = mod(x_wide)
        ref_wide = tp.nn.functional.linear(x_wide, mod.weight.dequantize(dtype), mod.bias)
    assert y_small.shape == (8, 64)
    assert y_small.dtype == dtype
    assert _rel_l2(y_small, ref) < max_rel_err
    assert _rel_l2(y_wide, ref_wide) < 0.03

    # Narrow + cat preserve subclass & output
    w_top = mod.weight.narrow(0, 0, 32)
    w_bot = mod.weight.narrow(0, 32, 32)
    assert isinstance(w_top, tensor_cls)
    w_cat = tp.cat([w_top, w_bot], dim=0)
    assert isinstance(w_cat, tensor_cls)
    assert _rel_l2(w_cat.dequantize(tp.float32), mod.weight.dequantize(tp.float32)) < 1e-4

    # weights_only=True serialization round-trip
    buf = io.BytesIO()
    tp.save(mod.state_dict(), buf)
    buf.seek(0)
    sd = tp.load(buf, weights_only=True)
    assert isinstance(sd["weight"], tensor_cls)
    assert _rel_l2(sd["weight"].dequantize(tp.float32), mod.weight.dequantize(tp.float32)) < 1e-5

    # FSDP2 shard / pre-all-gather / post-all-gather round-trip (single rank)
    local_shard = mod.weight.fsdp_shard_param(0, rank=0, world_size=1)
    ag_outs, meta = local_shard.fsdp_pre_all_gather(mesh=None)
    rebuilt, _ = local_shard.fsdp_post_all_gather(ag_outs, meta, param_dtype=None)
    assert isinstance(rebuilt, tensor_cls)
    assert _rel_l2(rebuilt.dequantize(tp.float32), mod.weight.dequantize(tp.float32)) < 1e-5

    # Stax compilation (zero lowering fallbacks on CUDA)
    if device == "cuda":
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            compiled = tp.compile(mod, backend="stax")
            yc = compiled(x)
        fallbacks = [str(w.message) for w in wrec if "lowering failed" in str(w.message)]
        assert not fallbacks, f"{fmt_name} triggered Stax fallback: {fallbacks}"
        assert _rel_l2(yc, y_small) < 0.03


# ---------------------------------------------------------------------------
# 3. Accelerated CUDA kernel exactness across M = 1, 3, 8, 16, 32, 64
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("M", [1, 3, 8, 16, 32, 64])
def test_cuda_accelerated_kernels_match_reference(dtype, M):
    tp.manual_seed(7)
    N, K = 256, 256
    w = tp.randn(N, K, dtype=dtype, device="cuda") * 0.05
    b = tp.randn(N, dtype=dtype, device="cuda") * 0.05
    x = tp.randn(M, K, dtype=dtype, device="cuda")
    ref = tp.nn.functional.linear(x, w, b)

    # Int8 weight-only (BF16/FP16 warp GEMV + wide vectorized dequant)
    w_i8 = Int8Tensor.from_float(w, dynamic_activation=False)
    y_i8 = tp.nn.functional.linear(x, w_i8, b)
    assert y_i8.dtype == dtype and _rel_l2(y_i8, ref) < 0.03

    # Int8 dynamic activation (DP4A M<=16 + cuBLASLt M>16 + fused epilogue)
    w_i8d = Int8Tensor.from_float(w, dynamic_activation=True)
    y_i8d = tp.nn.functional.linear(x, w_i8d, b)
    assert y_i8d.dtype == dtype and _rel_l2(y_i8d, ref) < 0.04

    # FP8 weight-only (shared-LUT warp GEMV + wide vectorized dequant)
    w_f8 = Float8Tensor.from_float(w, dynamic_activation=False)
    y_f8 = tp.nn.functional.linear(x, w_f8, b)
    assert y_f8.dtype == dtype and _rel_l2(y_f8, ref) < 0.05

    # FP8 dynamic activation (fused rowwise quant + transposed LUT GEMV / half TC)
    w_f8d = Float8Tensor.from_float(w, dynamic_activation=True)
    y_f8d = tp.nn.functional.linear(x, w_f8d, b)
    assert y_f8d.dtype == dtype and _rel_l2(y_f8d, ref) < 0.07

    # NVFP4 (GPU pack + _nvfp4_gemv M<=16 + vectorized _nvfp4_dequant M>16)
    w_nv = NVFP4Tensor.from_float(w)
    y_nv = tp.nn.functional.linear(x, w_nv, b)
    assert y_nv.dtype == dtype and _rel_l2(y_nv, ref) < 0.14


# ---------------------------------------------------------------------------
# 4. FqnToConfig & auto_quantize_mixed_precision
# ---------------------------------------------------------------------------


def test_fqn_to_config_and_auto_mixed_precision():
    tp.manual_seed(11)
    model = nn.Sequential(
        nn.Linear(128, 128),
        nn.GELU(),
        nn.Linear(128, 128),
        nn.GELU(),
        nn.Linear(128, 64),
    )
    m_fqn = copy.deepcopy(model)
    cfg = FqnToConfig(
        {
            "0": nvfp4_weight_only(),
            "re:^2$": Int8WeightOnlyConfig(),
            "4": None,  # skip head
        }
    )
    quantize_(m_fqn, cfg)
    assert isinstance(m_fqn[0].weight, NVFP4Tensor)
    assert isinstance(m_fqn[2].weight, Int8Tensor)
    assert not isinstance(m_fqn[4].weight, QuantizedWeightTensor)

    # Auto mixed-precision under 6.5-bit budget
    m_auto = copy.deepcopy(model)
    x = tp.randn(32, 128)
    with tp.no_grad():
        ref = m_auto(x)
    fqn_cfg, rep = auto_quantize_mixed_precision(
        m_auto, lambda m: m(x), target_bits=6.5, skip_patterns=[r"^4$"]
    )
    assert isinstance(fqn_cfg, FqnToConfig)
    assert rep["achieved_avg_bits"] <= 6.55
    assert not isinstance(m_auto[4].weight, QuantizedWeightTensor)
    assert isinstance(m_auto[0].weight, QuantizedWeightTensor)
    assert _rel_l2(m_auto(x), ref) < 0.15


# ---------------------------------------------------------------------------
# 5. Calibration & Rotation: GPTQ, SmoothQuant, Hadamard, Composable AWQ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_calibration_and_rotation_suite(device):
    tp.manual_seed(123)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    # Correlated outlier activations + linear layer
    latent = tp.randn(256, 32, dtype=dtype, device=device)
    proj = tp.randn(32, 128, dtype=dtype, device=device) * 0.2
    x = (latent @ proj).to(dtype)
    x[:, :4] = x[:, :4] * 20.0

    base = nn.Sequential(nn.Linear(128, 128, dtype=dtype, device=device))
    with tp.no_grad():
        ref = base(x)

    # RTN Int4 baseline
    m_rtn = copy.deepcopy(base)
    quantize_(m_rtn, Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True))
    err_rtn = _rel_l2(m_rtn(x), ref)

    # GPTQ Int4 -> produces composable Int4Tensor with lower error than RTN
    m_gptq = copy.deepcopy(base)
    quantize_(m_gptq, gptq(Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True), step="prepare"))
    with tp.no_grad():
        m_gptq(x)
    quantize_(m_gptq, gptq(Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True), step="convert"))
    assert isinstance(m_gptq[0].weight, Int4Tensor)
    err_gptq = _rel_l2(m_gptq(x), ref)
    assert err_gptq < err_rtn

    # Composable AWQ -> keeps nn.Linear + Int4Tensor with act_pre_scale
    m_awq = copy.deepcopy(base)
    quantize_(m_awq, AWQConfig(Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True), step="prepare"))
    with tp.no_grad():
        m_awq(x)
    quantize_(m_awq, AWQConfig(Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True), step="convert"))
    assert isinstance(m_awq[0], nn.Linear)
    assert isinstance(m_awq[0].weight, Int4Tensor)
    assert m_awq[0].weight.act_pre_scale is not None
    # Verify act_pre_scale survives weights_only serialization
    buf = io.BytesIO()
    tp.save(m_awq.state_dict(), buf)
    buf.seek(0)
    sd = tp.load(buf, weights_only=True)
    assert sd["0.weight"].act_pre_scale is not None

    # SmoothQuant -> reduces outlier-heavy W8A8 error significantly
    m_i8 = copy.deepcopy(base)
    quantize_(m_i8, Int8DynamicActivationInt8WeightConfig())
    err_i8 = _rel_l2(m_i8(x), ref)

    m_sq = copy.deepcopy(base)
    quantize_(m_sq, smoothquant(Int8DynamicActivationInt8WeightConfig(), step="prepare", alpha=0.5))
    with tp.no_grad():
        m_sq(x)
    quantize_(m_sq, smoothquant(Int8DynamicActivationInt8WeightConfig(), step="convert", alpha=0.5))
    assert isinstance(m_sq[0].weight, Int8Tensor)
    assert m_sq[0].weight.act_pre_scale is not None
    err_sq = _rel_l2(m_sq(x), ref)
    assert err_sq < err_i8

    # FWHT orthogonality (self-inverse) & Hadamard quantization
    y_fwht = fwht(fwht(x, block_size=64), block_size=64)
    assert _rel_l2(y_fwht, x) < 1e-2
    m_had = copy.deepcopy(base)
    quantize_(m_had, hadamard_quantize(nvfp4_weight_only(), block_size=64))
    assert _rel_l2(m_had(x), ref) < 0.25


# ---------------------------------------------------------------------------
# 6. Modern Two-Step Composable QAT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "base_cfg,expected_cls",
    [
        (Int4WeightOnlyConfig(groupsize=64, tensor_subclass=True), Int4Tensor),
        (nvfp4_weight_only(), NVFP4Tensor),
        (Int8WeightOnlyConfig(), Int8Tensor),
    ],
)
def test_composable_qat_prepare_train_convert(base_cfg, expected_cls):
    tp.manual_seed(5)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16))
    x = tp.randn(16, 64)
    target = tp.randn(16, 16)

    quantize_(model, qat(base_cfg, step="prepare"))
    opt = tp.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        loss = ((model(x) - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]

    with tp.no_grad():
        qat_out = model(x)
    quantize_(model, qat(base_cfg, step="convert"))
    assert isinstance(model[0].weight, expected_cls)
    assert isinstance(model[2].weight, expected_cls)
    with tp.no_grad():
        conv_out = model(x)
    assert _rel_l2(conv_out, qat_out) < 0.08


# ---------------------------------------------------------------------------
# 7. 2:4 Semi-Structured Sparsity & Wanda Pruning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_semi_structured_24_and_wanda(device):
    tp.manual_seed(9)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    x = tp.randn(32, 128, dtype=dtype, device=device)
    x[:, :16] = x[:, :16] * 10.0  # salient channels
    base = nn.Sequential(nn.Linear(128, 64, dtype=dtype, device=device))
    with tp.no_grad():
        ref = base(x)

    # Magnitude 2:4
    m_mag = copy.deepcopy(base)
    sparsify_(m_mag, sparse_24(method="magnitude"))
    w24 = m_mag[0].weight
    assert isinstance(w24, SemiStructured24Tensor)
    dense = w24.dequantize(tp.float32)
    # Exactly 2 non-zeros (or <=2) per group of 4
    nz_per_group = (dense.reshape(64, 32, 4) != 0).sum(dim=-1)
    assert int(nz_per_group.max().item()) <= 2
    assert float((dense == 0).to(tp.float32).mean().item()) >= 0.5
    if dtype == tp.bfloat16:
        assert (128 * 64 * 2) / w24.payload_nbytes > 1.7

    # Combined 2:4 + INT8 sparse-quantized (3.2x compression vs BF16!)
    m_sq24 = copy.deepcopy(base)
    sparsify_(m_sq24, sparse_24(method="magnitude", quantize_values="int8"))
    if dtype == tp.bfloat16:
        assert (128 * 64 * 2) / m_sq24[0].weight.payload_nbytes > 3.0

    # Wanda 2:4 outperforms naive magnitude 2:4 under activation outliers
    m_wanda = copy.deepcopy(base)
    sparsify_(m_wanda, sparse_24(method="wanda", step="prepare"))
    with tp.no_grad():
        m_wanda(x)
    sparsify_(m_wanda, sparse_24(method="wanda", step="convert"))
    assert isinstance(m_wanda[0].weight, SemiStructured24Tensor)
    assert _rel_l2(m_wanda(x), ref) < _rel_l2(m_mag(x), ref)

    # Serialization round-trip
    buf = io.BytesIO()
    tp.save(m_sq24.state_dict(), buf)
    buf.seek(0)
    sd = tp.load(buf, weights_only=True)
    assert isinstance(sd["0.weight"], SemiStructured24Tensor)
    assert _rel_l2(sd["0.weight"].dequantize(tp.float32), m_sq24[0].weight.dequantize(tp.float32)) < 1e-5


# ---------------------------------------------------------------------------
# 8. QuantizedKVCache (FP8 native CUDA, INT8, INT4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("qdtype,min_comp,max_err", [
    ("fp8", 1.9, 0.08),
    ("int8", 1.8, 0.04),
    ("int4", 3.5, 0.22),
])
def test_quantized_kv_cache(device, qdtype, min_comp, max_err):
    tp.manual_seed(17)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    B, H_q, H_kv, S1, S2, D = 1, 8, 2, 32, 16, 128
    k1 = tp.randn(B, H_kv, S1, D, dtype=dtype, device=device)
    v1 = tp.randn(B, H_kv, S1, D, dtype=dtype, device=device)
    k2 = tp.randn(B, H_kv, S2, D, dtype=dtype, device=device)
    v2 = tp.randn(B, H_kv, S2, D, dtype=dtype, device=device)
    q = tp.randn(B, H_q, 1, D, dtype=dtype, device=device)

    cache = QuantizedKVCache(quant_dtype=qdtype)
    assert cache.update(0, k1, v1) == S1
    assert cache.update(0, k2, v2) == S1 + S2
    assert cache.compression_ratio(elem_size=2) >= min_comp

    out = cache.attention(0, q)
    k_all = tp.cat([k1, k2], dim=2)
    v_all = tp.cat([v1, v2], dim=2)
    ref = tp.nn.functional.scaled_dot_product_attention(q, k_all, v_all, enable_gqa=True)
    assert out.shape == ref.shape
    assert _rel_l2(out, ref) < max_err


# ---------------------------------------------------------------------------
# 9. Low-Bit Optimizers (AdamW8bit, AdamW4bit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("opt_cls,min_savings", [(AdamW8bit, 3.5), (AdamW4bit, 6.5)])
def test_lowbit_adamw_memory_and_convergence(device, opt_cls, min_savings):
    tp.manual_seed(21)
    model = nn.Sequential(nn.Linear(128, 128, device=device), nn.ReLU(), nn.Linear(128, 32, device=device))
    x = tp.randn(32, 128, device=device)
    y = tp.randn(32, 32, device=device)

    opt = opt_cls(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(25):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.25
    fp32_state_bytes = sum(int(p.numel()) * 4 * 2 for p in model.parameters())
    actual_bytes = opt.state_memory_bytes()
    assert fp32_state_bytes / actual_bytes >= min_savings
