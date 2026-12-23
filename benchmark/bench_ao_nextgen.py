#!/usr/bin/env python3
"""Comprehensive next-generation tensorplay.ao benchmark vs PyTorch 2.13 + torchao 0.18.

Suites:
1. Single-layer 4096x4096 BF16 linear (M in 1, 8, 64, 512): Dense, Int4, NVFP4,
   MXFP4, NF4(DQ), Int8, Int8Dyn, FP8, FP8Dyn, MXFP8, Sparse24, Sparse24+Int8
   vs PyTorch Dense and torchao 0.18.0.
2. End-to-end 4-layer Llama-style Transformer decode (M=1) & prefill (M=128)
   comparing dense vs composable quantized weights vs torchao 0.18.0.
3. Calibration & outlier suppression accuracy: RTN vs GPTQ vs AWQ vs AutoMP,
   plain W8A8 vs SmoothQuant W8A8, Magnitude 2:4 vs Wanda 2:4.
4. QuantizedKVCache FP8 native CUDA decode attention vs BF16 dense SDPA
   (seq=4096, 16384, Hq=32, Hkv=8, D=128).
5. Low-bit optimizers (AdamW8bit, AdamW4bit) vs FP32 AdamW state memory & loss.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

warnings.filterwarnings("ignore", category=UserWarning)

import tensorplay as tp
from tensorplay import nn
from tensorplay.ao import FqnToConfig, auto_quantize_mixed_precision, quantize_, sparsify_
from tensorplay.ao.nn import QuantizedKVCache
from tensorplay.ao.optim import AdamW4bit, AdamW8bit
from tensorplay.ao.pruning import SemiStructured24Tensor, sparse_24
from tensorplay.ao.quantization import (
    AWQConfig,
    Float8DynamicActivationFloat8WeightInferenceConfig,
    Float8Tensor,
    Float8WeightOnlyInferenceConfig,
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
    gptq,
    nvfp4_weight_only,
    smoothquant,
)
from tensorplay.nn import functional as F

try:
    import torchao
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig as TAOFloat8Dyn,
        Float8WeightOnlyConfig as TAOFloat8WO,
        Int4WeightOnlyConfig as TAOInt4WO,
        Int8DynamicActivationInt8WeightConfig as TAOInt8Dyn,
        Int8WeightOnlyConfig as TAOInt8WO,
        quantize_ as tao_quantize_,
    )
    TORCHAO_VERSION = getattr(torchao, "__version__", "unknown")
    HAS_TORCHAO = True
except Exception:
    TORCHAO_VERSION = None
    HAS_TORCHAO = False

SEED = 2026


def _sync():
    torch.cuda.synchronize()
    if tp.cuda.is_available():
        tp.cuda.synchronize()


def _time_us(fn: Callable[[], Any], warmup: int = 8, reps: int = 30) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        _sync()
        samples.append(s.elapsed_time(e) * 1000.0)
    return float(statistics.median(samples))


def _to_tp(t: torch.Tensor, dtype=tp.bfloat16) -> tp.Tensor:
    return tp.from_numpy(t.detach().cpu().float().numpy().copy()).to(device="cuda", dtype=dtype)


def _rel_l2(a_np: np.ndarray, ref_np: np.ndarray) -> float:
    diff = a_np.astype(np.float64) - ref_np.astype(np.float64)
    return float(np.linalg.norm(diff) / (np.linalg.norm(ref_np.astype(np.float64)) + 1e-12))


def _payload_bytes(w) -> int:
    if isinstance(w, QuantizedWeightTensor):
        return int(w.payload_nbytes)
    if isinstance(w, torch.Tensor) and hasattr(w, "__tensor_flatten__"):
        attrs, _ = w.__tensor_flatten__()
        total = 0
        for a in attrs:
            v = getattr(w, a, None)
            if isinstance(v, torch.Tensor):
                total += int(v.numel() * v.element_size())
        return total
    return int(w.numel() * w.element_size())


def suite_single_layer() -> dict[str, Any]:
    N = K = 4096
    torch.manual_seed(SEED)
    w_pt = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.02
    b_pt = torch.randn(N, dtype=torch.bfloat16, device="cuda") * 0.02
    w_tp = _to_tp(w_pt, tp.bfloat16)
    b_tp = _to_tp(b_pt, tp.bfloat16)
    dense_bytes = N * K * 2

    tp_weights = {
        "tp_dense": w_tp,
        "tp_nvfp4": NVFP4Tensor.from_float(w_tp),
        "tp_int4": Int4Tensor.from_float(w_tp, 128),
        "tp_mxfp4": MXFP4Tensor.from_float(w_tp, 32),
        "tp_nf4_dq": NF4Tensor.from_float(w_tp, 64, double_quant=True),
        "tp_int8": Int8Tensor.from_float(w_tp, dynamic_activation=False),
        "tp_int8_dyn": Int8Tensor.from_float(w_tp, dynamic_activation=True),
        "tp_fp8": Float8Tensor.from_float(w_tp, dynamic_activation=False),
        "tp_fp8_dyn": Float8Tensor.from_float(w_tp, dynamic_activation=True),
        "tp_mxfp8": MXFP8Tensor.from_float(w_tp, 32),
        "tp_sparse24": SemiStructured24Tensor.from_float(w_tp),
        "tp_sparse24_i8": SemiStructured24Tensor.from_float(w_tp, quantize_values="int8"),
    }

    tao_models = {}
    tao_unsupported = {}
    if HAS_TORCHAO:
        for name, cfg_fn in [
            ("torchao_int8", TAOInt8WO),
            ("torchao_int8_dyn", TAOInt8Dyn),
            ("torchao_fp8", TAOFloat8WO),
            ("torchao_fp8_dyn", TAOFloat8Dyn),
            ("torchao_int4", lambda: TAOInt4WO(group_size=128)),
        ]:
            lin = torch.nn.Linear(K, N, bias=True, device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                lin.weight.copy_(w_pt)
                lin.bias.copy_(b_pt)
            try:
                tao_quantize_(lin, cfg_fn())
                _ = lin(torch.randn(1, K, device="cuda", dtype=torch.bfloat16))
                _sync()
                tao_models[name] = lin
            except Exception as exc:
                tao_unsupported[name] = f"{type(exc).__name__}: {exc}"

    results: dict[str, Any] = {"shape": [N, K], "dtype": "bfloat16", "unsupported": tao_unsupported, "by_m": {}}
    for M in (1, 8, 64, 512):
        torch.manual_seed(SEED + M)
        x_pt = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        x_tp = _to_tp(x_pt, tp.bfloat16)
        ref = torch.nn.functional.linear(x_pt.float(), w_pt.float(), b_pt.float()).cpu().numpy()

        row: dict[str, Any] = {}
        # PyTorch dense
        y_pt = torch.nn.functional.linear(x_pt, w_pt, b_pt)
        row["torch_dense"] = {
            "us": _time_us(lambda: torch.nn.functional.linear(x_pt, w_pt, b_pt)),
            "bytes": dense_bytes,
            "comp": 1.0,
            "rel_l2": _rel_l2(y_pt.float().cpu().numpy(), ref),
        }
        # TensorPlay candidates
        for name, wt in tp_weights.items():
            fn = (lambda ww: (lambda: F.linear(x_tp, ww, b_tp)))(wt)
            y = fn()
            pb = _payload_bytes(wt)
            row[name] = {
                "us": _time_us(fn),
                "bytes": pb,
                "comp": dense_bytes / pb,
                "rel_l2": _rel_l2(y.float().cpu().numpy(), ref),
            }
        # torchao candidates
        with torch.no_grad():
            for name, mod in tao_models.items():
                fn = (lambda mm: (lambda: mm(x_pt)))(mod)
                y = fn()
                pb = _payload_bytes(mod.weight)
                row[name] = {
                    "us": _time_us(fn),
                    "bytes": pb,
                    "comp": dense_bytes / pb,
                    "rel_l2": _rel_l2(y.detach().float().cpu().numpy(), ref),
                }
        results["by_m"][f"m{M}"] = row
    return results


class _TPTransformerMLPBlock(nn.Module):
    def __init__(self, d=1024, ff=2816, dtype=tp.bfloat16):
        super().__init__()
        self.qkv = nn.Linear(d, d * 3, bias=False, dtype=dtype, device="cuda")
        self.proj = nn.Linear(d, d, bias=False, dtype=dtype, device="cuda")
        self.w1 = nn.Linear(d, ff, bias=False, dtype=dtype, device="cuda")
        self.w2 = nn.Linear(ff, d, bias=False, dtype=dtype, device="cuda")
        self.w3 = nn.Linear(d, ff, bias=False, dtype=dtype, device="cuda")

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        h = x + self.proj(v)
        return h + self.w2(F.silu(self.w1(h)) * self.w3(h))


class _PTTransformerMLPBlock(torch.nn.Module):
    def __init__(self, d=1024, ff=2816, dtype=torch.bfloat16):
        super().__init__()
        self.qkv = torch.nn.Linear(d, d * 3, bias=False, dtype=dtype, device="cuda")
        self.proj = torch.nn.Linear(d, d, bias=False, dtype=dtype, device="cuda")
        self.w1 = torch.nn.Linear(d, ff, bias=False, dtype=dtype, device="cuda")
        self.w2 = torch.nn.Linear(ff, d, bias=False, dtype=dtype, device="cuda")
        self.w3 = torch.nn.Linear(d, ff, bias=False, dtype=dtype, device="cuda")

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        h = x + self.proj(v)
        return h + self.w2(torch.nn.functional.silu(self.w1(h)) * self.w3(h))


def suite_e2e_transformer() -> dict[str, Any]:
    layers = 4
    d, ff = 1024, 2816
    torch.manual_seed(SEED)
    pt_model = torch.nn.Sequential(*[_PTTransformerMLPBlock(d, ff) for _ in range(layers)]).eval()
    tp_model = nn.Sequential(*[_TPTransformerMLPBlock(d, ff) for _ in range(layers)]).eval()
    for pm, tm in zip(pt_model, tp_model):
        for attr in ("qkv", "proj", "w1", "w2", "w3"):
            getattr(tm, attr).weight.data.copy_(_to_tp(getattr(pm, attr).weight, tp.bfloat16))

    dense_bytes = sum(_payload_bytes(p) for p in tp_model.parameters())
    out: dict[str, Any] = {"layers": layers, "hidden": d, "ff": ff, "dense_bytes": dense_bytes}

    for tag, M in (("decode_m1", 1), ("prefill_m128", 128)):
        torch.manual_seed(SEED + M)
        x_pt = torch.randn(M, d, dtype=torch.bfloat16, device="cuda") * 0.1
        x_tp = _to_tp(x_pt, tp.bfloat16)
        with torch.no_grad():
            ref = pt_model(x_pt).float().cpu().numpy()

        cases: dict[str, Any] = {}
        with torch.no_grad():
            cases["torch_dense"] = {
                "us": _time_us(lambda: pt_model(x_pt), warmup=5, reps=20),
                "bytes": dense_bytes,
                "comp": 1.0,
            }
            cases["tp_dense"] = {
                "us": _time_us(lambda: tp_model(x_tp), warmup=5, reps=20),
                "bytes": dense_bytes,
                "comp": 1.0,
            }
            for cname, cfg in [
                ("tp_nvfp4", nvfp4_weight_only()),
                ("tp_int4", Int4WeightOnlyConfig(groupsize=128, tensor_subclass=True)),
                ("tp_int8", Int8WeightOnlyConfig()),
                ("tp_int8_dyn", Int8DynamicActivationInt8WeightConfig()),
                ("tp_fp8", Float8WeightOnlyInferenceConfig(tensor_subclass=True)),
                ("tp_fp8_dyn", Float8DynamicActivationFloat8WeightInferenceConfig(tensor_subclass=True)),
            ]:
                m = copy.deepcopy(tp_model)
                quantize_(m, cfg)
                pb = sum(_payload_bytes(p) for p in m.parameters())
                y = m(x_tp)
                cases[cname] = {
                    "us": _time_us(lambda: m(x_tp), warmup=5, reps=20),
                    "bytes": pb,
                    "comp": dense_bytes / pb,
                    "rel_l2": _rel_l2(y.float().cpu().numpy(), ref),
                }
            if HAS_TORCHAO:
                for cname, cfg_fn in [
                    ("torchao_int8", TAOInt8WO),
                    ("torchao_int8_dyn", TAOInt8Dyn),
                    ("torchao_fp8", TAOFloat8WO),
                ]:
                    m = copy.deepcopy(pt_model)
                    tao_quantize_(m, cfg_fn())
                    pb = sum(_payload_bytes(p) for p in m.parameters())
                    y = m(x_pt)
                    cases[cname] = {
                        "us": _time_us(lambda: m(x_pt), warmup=5, reps=20),
                        "bytes": pb,
                        "comp": dense_bytes / pb,
                        "rel_l2": _rel_l2(y.float().cpu().numpy(), ref),
                    }
        out[tag] = cases
    return out


def suite_calibration_accuracy() -> dict[str, Any]:
    tp.manual_seed(SEED)
    latent = tp.randn(512, 64, dtype=tp.bfloat16, device="cuda")
    proj = tp.randn(64, 512, dtype=tp.bfloat16, device="cuda") * 0.15
    x = (latent @ proj).to(tp.bfloat16)
    x[:, :16] = x[:, :16] * 25.0  # strong structured activation outliers
    base = nn.Sequential(
        nn.Linear(512, 512, dtype=tp.bfloat16, device="cuda"),
        nn.GELU(),
        nn.Linear(512, 256, dtype=tp.bfloat16, device="cuda"),
    )
    with tp.no_grad():
        ref = base(x).float().cpu().numpy()

    def eval_err(m):
        with tp.no_grad():
            return _rel_l2(m(x).float().cpu().numpy(), ref)

    m_rtn = copy.deepcopy(base)
    quantize_(m_rtn, Int4WeightOnlyConfig(groupsize=128, tensor_subclass=True))

    m_gptq = copy.deepcopy(base)
    quantize_(m_gptq, gptq(Int4WeightOnlyConfig(groupsize=128, tensor_subclass=True), step="prepare"))
    with tp.no_grad():
        m_gptq(x)
    quantize_(m_gptq, gptq(Int4WeightOnlyConfig(groupsize=128, tensor_subclass=True), step="convert"))

    m_awq = copy.deepcopy(base)
    quantize_(m_awq, AWQConfig(Int4WeightOnlyConfig(groupsize=128, tensor_subclass=True), step="prepare"))
    with tp.no_grad():
        m_awq(x)
    quantize_(m_awq, AWQConfig(Int4WeightOnlyConfig(groupsize=128, tensor_subclass=True), step="convert"))

    m_i8 = copy.deepcopy(base)
    quantize_(m_i8, Int8DynamicActivationInt8WeightConfig())

    m_sq = copy.deepcopy(base)
    quantize_(m_sq, smoothquant(Int8DynamicActivationInt8WeightConfig(), step="prepare", alpha=0.5))
    with tp.no_grad():
        m_sq(x)
    quantize_(m_sq, smoothquant(Int8DynamicActivationInt8WeightConfig(), step="convert", alpha=0.5))

    m_amp = copy.deepcopy(base)
    _, amp_rep = auto_quantize_mixed_precision(m_amp, lambda m: m(x), target_bits=6.0)

    m_mag24 = copy.deepcopy(base)
    sparsify_(m_mag24, sparse_24(method="magnitude"))

    m_wanda24 = copy.deepcopy(base)
    sparsify_(m_wanda24, sparse_24(method="wanda", step="prepare"))
    with tp.no_grad():
        m_wanda24(x)
    sparsify_(m_wanda24, sparse_24(method="wanda", step="convert"))

    return {
        "rtn_int4_rel_l2": eval_err(m_rtn),
        "gptq_int4_rel_l2": eval_err(m_gptq),
        "awq_subclass_int4_rel_l2": eval_err(m_awq),
        "auto_mp_6bit_rel_l2": eval_err(m_amp),
        "auto_mp_avg_bits": amp_rep["achieved_avg_bits"],
        "plain_w8a8_rel_l2": eval_err(m_i8),
        "smoothquant_w8a8_rel_l2": eval_err(m_sq),
        "magnitude_24_rel_l2": eval_err(m_mag24),
        "wanda_24_rel_l2": eval_err(m_wanda24),
    }


def suite_kv_cache() -> dict[str, Any]:
    B, Hq, Hkv, D = 1, 32, 8, 128
    out = {}
    for seq in (4096, 16384):
        torch.manual_seed(SEED + seq)
        q_pt = torch.randn(B, Hq, 1, D, dtype=torch.bfloat16, device="cuda")
        k_pt = torch.randn(B, Hkv, seq, D, dtype=torch.bfloat16, device="cuda")
        v_pt = torch.randn(B, Hkv, seq, D, dtype=torch.bfloat16, device="cuda")
        q_tp = _to_tp(q_pt, tp.bfloat16)
        k_tp = _to_tp(k_pt, tp.bfloat16)
        v_tp = _to_tp(v_pt, tp.bfloat16)

        cache = QuantizedKVCache("fp8")
        cache.update(0, k_tp, v_tp)
        ref = torch.nn.functional.scaled_dot_product_attention(q_pt, k_pt, v_pt, enable_gqa=True)
        got = cache.attention(0, q_tp)
        t_pt = _time_us(lambda: torch.nn.functional.scaled_dot_product_attention(q_pt, k_pt, v_pt, enable_gqa=True))
        t_tp_fp8 = _time_us(lambda: cache.attention(0, q_tp))
        out[f"seq_{seq}"] = {
            "torch_bf16_sdpa_us": t_pt,
            "tp_fp8_kv_us": t_tp_fp8,
            "speedup_vs_bf16": t_pt / t_tp_fp8,
            "compression": cache.compression_ratio(elem_size=2),
            "rel_l2": _rel_l2(got.float().cpu().numpy(), ref.float().cpu().numpy()),
        }
    return out


def suite_lowbit_optim() -> dict[str, Any]:
    tp.manual_seed(SEED)
    base = nn.Sequential(
        nn.Linear(1024, 2048, device="cuda"),
        nn.GELU(),
        nn.Linear(2048, 1024, device="cuda"),
    )
    x = tp.randn(32, 1024, device="cuda")
    y = tp.randn(32, 1024, device="cuda")
    fp32_state_bytes = sum(int(p.numel()) * 4 * 2 for p in base.parameters())
    res: dict[str, Any] = {"fp32_adamw_state_bytes": fp32_state_bytes}

    for name, opt_fn in [
        ("adamw_fp32", lambda ps: tp.optim.AdamW(ps, lr=1e-3)),
        ("adamw_8bit", lambda ps: AdamW8bit(ps, lr=1e-3)),
        ("adamw_4bit", lambda ps: AdamW4bit(ps, lr=1e-3)),
    ]:
        m = copy.deepcopy(base)
        opt = opt_fn(m.parameters())
        l0 = None
        lf = None
        for step in range(20):
            opt.zero_grad()
            loss = ((m(x) - y) ** 2).mean()
            if step == 0:
                l0 = float(loss.item())
            loss.backward()
            opt.step()
            lf = float(loss.item())
        sb = opt.state_memory_bytes() if hasattr(opt, "state_memory_bytes") else fp32_state_bytes
        res[name] = {
            "init_loss": l0,
            "final_loss": lf,
            "state_bytes": sb,
            "memory_reduction": fp32_state_bytes / sb,
        }
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmark/results/ao-nextgen-rtx3090.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    report = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "torchao_version": TORCHAO_VERSION,
        "single_layer": suite_single_layer(),
        "e2e_transformer": suite_e2e_transformer(),
        "calibration_accuracy": suite_calibration_accuracy(),
        "kv_cache": suite_kv_cache(),
        "lowbit_optim": suite_lowbit_optim(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved {out_path} in {report['elapsed_s']:.1f}s")

    print("\n=== Single Layer 4096x4096 BF16 (us) ===")
    for mkey, cases in report["single_layer"]["by_m"].items():
        line = [f"{mkey:>4s}"]
        for k in ("torch_dense", "tp_dense", "tp_nvfp4", "tp_int4", "tp_int8", "tp_int8_dyn", "tp_fp8", "tp_fp8_dyn", "torchao_int8", "torchao_int8_dyn", "torchao_fp8"):
            if k in cases:
                line.append(f"{k}={cases[k]['us']:.1f}")
        print(" | ".join(line))

    print("\n=== 4L Llama-style Transformer E2E (us) ===")
    for tag in ("decode_m1", "prefill_m128"):
        cases = report["e2e_transformer"][tag]
        print(f"  {tag}: " + " | ".join(f"{k}={v['us']:.1f}({v['comp']:.2f}x)" for k, v in cases.items()))

    print("\n=== Calibration & Sparsity Accuracy (rel_l2) ===")
    for k, v in report["calibration_accuracy"].items():
        print(f"  {k}: {v:.4f}")

    print("\n=== QuantizedKVCache FP8 Decode Attention ===")
    for k, v in report["kv_cache"].items():
        print(f"  {k}: PT_bf16={v['torch_bf16_sdpa_us']:.1f}us vs TP_fp8={v['tp_fp8_kv_us']:.1f}us ({v['speedup_vs_bf16']:.2f}x faster, {v['compression']:.2f}x mem, rel_l2={v['rel_l2']:.4f})")

    print("\n=== Low-Bit Optimizers ===")
    for k in ("adamw_fp32", "adamw_8bit", "adamw_4bit"):
        v = report["lowbit_optim"][k]
        print(f"  {k}: loss {v['init_loss']:.4f}->{v['final_loss']:.4f}, state={v['state_bytes']/1e6:.2f}MB ({v['memory_reduction']:.2f}x reduction)")


if __name__ == "__main__":
    main()
