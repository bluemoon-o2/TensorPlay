#!/usr/bin/env python3
"""Quantized weight subclass benchmark against framework and library baselines.

Two suites are measured on the same device and inputs:

* single layer (N=K=4096, bf16, M in 1/8/64/512) comparing dense execution,
  TensorPlay's composable quantized weight parameters, the reference
  framework's dense linear, and the reference quantization library's
  Int8 weight-only, Int8 dynamic-activation and Float8 weight-only tensors;
* end-to-end ``vit_b_32`` inference in fp16 with every linear weight
  quantized by the same candidates, checking output agreement with the dense
  reference.

Every candidate reports payload bytes (linear weight storage), median latency
and output error against a float32 dense reference.  Unsupported reference
configurations are recorded with their error message instead of aborting.

Usage:
  python3 benchmark/bench_quantized_weights.py \
      --output benchmark/results/quantized-weights-rtx3090.json
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"the reference framework is required: {exc}")

warnings.filterwarnings("ignore", category=UserWarning)

import tensorplay as tp  # noqa: E402
from tensorplay import nn  # noqa: E402
from tensorplay.ao.quantization import (  # noqa: E402
    Float8DynamicActivationFloat8WeightInferenceConfig,
    Float8Tensor,
    Float8WeightOnlyInferenceConfig,
    Int4Tensor,
    Int4WeightOnlyConfig,
    Int8DynamicActivationInt8WeightConfig,
    Int8Tensor,
    Int8WeightOnlyConfig,
    QuantizedWeightTensor,
    quantize_,
)
from tensorplay.nn import functional as F  # noqa: E402
from tensorplay.vision import models as tp_models  # noqa: E402

try:
    import torchvision
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"the reference vision models are required: {exc}")

try:
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
        Int4WeightOnlyConfig as TAOInt4WeightOnlyConfig,
        Int8DynamicActivationInt8WeightConfig as TAOInt8DynamicConfig,
        Int8WeightOnlyConfig as TAOInt8WeightOnlyConfig,
    )
    from torchao.quantization import quantize_ as tao_quantize_

    TORCHAO_AVAILABLE = True
except Exception:  # pragma: no cover
    TORCHAO_AVAILABLE = False

try:
    import torchao

    TORCHAO_VERSION = getattr(torchao, "__version__", "unknown")
except Exception:  # pragma: no cover
    TORCHAO_VERSION = None

SEED = 2026


class TPLinear(nn.Module):
    def __init__(self, weight: Any, bias: Any):
        super().__init__()
        self.weight = weight
        self.bias = nn.Parameter(bias) if bias is not None else None

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def _sync():
    torch.cuda.synchronize()
    if tp.cuda.is_available():
        tp.cuda.synchronize()


def _time_ms(fn: Callable[[], Any], warmup: int, reps: int) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        if tp.cuda.is_available():
            tp.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return float(statistics.median(samples))


def _to_tp_tensor(tensor: torch.Tensor, dtype: Any) -> tp.Tensor:
    host = tensor.detach().cpu().float().numpy().copy(order="C")
    return tp.from_numpy(host).to(device=tensor.device.type, dtype=dtype)


def _payload_bytes(weight: Any) -> int:
    if isinstance(weight, QuantizedWeightTensor):
        return int(weight.payload_nbytes)
    if isinstance(weight, torch.Tensor) and hasattr(weight, "__tensor_flatten__"):
        attrs, _ = weight.__tensor_flatten__()
        total = 0
        for name in attrs:
            item = getattr(weight, name, None)
            if isinstance(item, torch.Tensor):
                total += int(item.numel() * item.element_size())
            elif isinstance(item, (list, tuple)):
                for sub in item:
                    if isinstance(sub, torch.Tensor):
                        total += int(sub.numel() * sub.element_size())
        return total
    if isinstance(weight, tp.Tensor):
        return int(weight.numel() * weight.element_size())
    return int(weight.numel() * weight.element_size())


def _module_weight_bytes(module: Any) -> int:
    total = 0
    for _, parameter in module.named_parameters():
        total += _payload_bytes(parameter)
    return total


def _error_stats(output: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    if not np.isfinite(output).all():
        return {
            "max_abs": None,
            "mean_abs": None,
            "relative_l2": None,
            "top1_agreement": None,
        }
    diff = output.astype(np.float64) - reference.astype(np.float64)
    ref_norm = np.linalg.norm(reference.astype(np.float64))
    return {
        "max_abs": float(np.max(np.abs(diff))),
        "mean_abs": float(np.mean(np.abs(diff))),
        "relative_l2": float(np.linalg.norm(diff) / (ref_norm + 1e-12)),
        "top1_agreement": float(
            np.mean(np.argmax(output, axis=-1) == np.argmax(reference, axis=-1))
        ),
    }


def _make_tp_candidate(name: str, dense_weight: tp.Tensor, dense_bias: tp.Tensor):
    if name == "tp_int4":
        weight = Int4Tensor.from_float(dense_weight, 128)
    elif name == "tp_int8":
        weight = Int8Tensor.from_float(dense_weight)
    elif name == "tp_int8_dynamic":
        weight = Int8Tensor.from_float(dense_weight, dynamic_activation=True)
    elif name == "tp_fp8":
        weight = Float8Tensor.from_float(dense_weight)
    elif name == "tp_fp8_dynamic":
        weight = Float8Tensor.from_float(dense_weight, dynamic_activation=True)
    else:
        raise AssertionError(name)
    return TPLinear(weight, dense_bias)


TP_CONFIGS = [
    ("tp_int4", lambda: Int4WeightOnlyConfig(groupsize=128, tensor_subclass=True)),
    ("tp_int8", lambda: Int8WeightOnlyConfig()),
    ("tp_int8_dynamic", lambda: Int8DynamicActivationInt8WeightConfig()),
    ("tp_fp8", lambda: Float8WeightOnlyInferenceConfig(tensor_subclass=True)),
    (
        "tp_fp8_dynamic",
        lambda: Float8DynamicActivationFloat8WeightInferenceConfig(tensor_subclass=True),
    ),
]

TAO_CONFIGS = [
    ("torchao_int8", lambda: TAOInt8WeightOnlyConfig()),
    ("torchao_int8_dynamic", lambda: TAOInt8DynamicConfig()),
    ("torchao_fp8", lambda: Float8WeightOnlyConfig()),
    ("torchao_fp8_dynamic", lambda: Float8DynamicActivationFloat8WeightConfig()),
    ("torchao_int4", lambda: TAOInt4WeightOnlyConfig(group_size=128)),
]


def single_layer_suite(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda"
    n = k = args.hidden
    torch_dtype = torch.bfloat16
    tp_dtype = tp.bfloat16
    torch.manual_seed(SEED)
    weight_torch = torch.randn(n, k, dtype=torch_dtype, device=device) * 0.02
    bias_torch = torch.randn(n, dtype=torch_dtype, device=device) * 0.02
    weight_tp = _to_tp_tensor(weight_torch, tp_dtype)
    bias_tp = _to_tp_tensor(bias_torch, tp_dtype)

    dense_bytes = n * k * 2
    candidates: list[tuple[str, Callable[[Any], Any], int, str]] = [
        (
            "tp_dense",
            lambda x: F.linear(x, weight_tp, bias_tp),
            dense_bytes,
            "tensorplay",
        ),
        (
            "torch_dense",
            lambda x: torch.nn.functional.linear(
                x, weight_torch, bias_torch
            ),
            dense_bytes,
            "reference",
        ),
    ]
    unsupported: dict[str, str] = {}

    for name, _ in TP_CONFIGS:
        try:
            module = _make_tp_candidate(name, weight_tp, bias_tp)
            candidates.append(
                (
                    name,
                    (lambda m: (lambda x: m(x)))(module),
                    int(module.weight.payload_nbytes),
                    "tensorplay",
                )
            )
        except Exception as exc:  # pragma: no cover
            unsupported[name] = f"{type(exc).__name__}: {exc}"

    if TORCHAO_AVAILABLE:
        for name, factory in TAO_CONFIGS:
            try:
                module = torch.nn.Sequential(
                    torch.nn.Linear(k, n, bias=True, dtype=torch_dtype, device=device)
                )
                with torch.no_grad():
                    module[0].weight.copy_(weight_torch)
                    module[0].bias.copy_(bias_torch)
                tao_quantize_(module, factory())
                candidates.append(
                    (
                        name,
                        (lambda m: (lambda x: m(x)))(module),
                        _payload_bytes(module[0].weight),
                        "reference_quant_library",
                    )
                )
            except Exception as exc:
                unsupported[name] = f"{type(exc).__name__}: {exc}"
    else:
        unsupported["reference_quant_library"] = "torchao is not installed"

    results: dict[str, Any] = {}
    for m in args.m_tokens:
        torch.manual_seed(SEED + m)
        x_torch = torch.randn(m, k, dtype=torch_dtype, device=device)
        x_tp = _to_tp_tensor(x_torch, tp_dtype)
        with torch.no_grad():
            reference = torch.nn.functional.linear(
                x_torch.float(), weight_torch.float(), bias_torch.float()
            )
        reference_np = reference.detach().cpu().numpy()

        row: dict[str, Any] = {"tokens": int(x_torch.shape[0]), "cases": {}}
        for name, call, payload_bytes, family in candidates:
            try:
                if name.startswith("tp_"):
                    run = lambda call=call, arg=x_tp: call(arg)
                else:
                    run = lambda call=call, arg=x_torch: call(arg)
                with torch.no_grad(), tp.no_grad():
                    output = run()
                if isinstance(output, tp.Tensor):
                    output_np = output.cpu().float().numpy()
                else:
                    output_np = output.detach().cpu().float().numpy()
                latency = _time_ms(
                    run, warmup=args.warmup, reps=args.reps
                )
                stats = _error_stats(output_np, reference_np)
                row["cases"][name] = {
                    "family": family,
                    "latency_ms": latency,
                    "payload_bytes": payload_bytes,
                    "compression_ratio": float(dense_bytes / max(payload_bytes, 1)),
                    "max_abs": stats["max_abs"],
                    "mean_abs": stats["mean_abs"],
                    "relative_l2": stats["relative_l2"],
                    "finite": bool(np.isfinite(output_np).all()),
                }
            except Exception as exc:  # pragma: no cover
                row["cases"][name] = {
                    "family": family,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        results[f"m{int(x_torch.shape[0])}"] = row

    return {
        "shape": [n, k],
        "dtype": "bfloat16",
        "group_size": 128,
        "unsupported": unsupported,
        "results": results,
    }


def _vision_state_to_tp(state: dict[str, torch.Tensor]) -> OrderedDict:
    converted: OrderedDict[str, Any] = OrderedDict()
    for key, value in state.items():
        host = value.detach().cpu()
        if host.dtype == torch.bfloat16:
            host = host.float()
        converted[key] = tp.from_numpy(host.numpy().copy(order="C"))
    metadata = getattr(state, "_metadata", None)
    if metadata is not None:
        converted._metadata = {
            prefix: dict(entries) for prefix, entries in metadata.items()
        }
    return converted


def vision_suite(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda"
    torch_dtype = torch.float16
    tp_dtype = tp.float16
    model_name = args.vision_model
    torch.manual_seed(SEED)
    reference_model = torchvision.models.get_model_builder(model_name)(weights=None)
    # The builder leaves the classification head at zero, which would erase
    # all output differences between dense and quantized weights.
    with torch.no_grad():
        for name, parameter in reference_model.named_parameters():
            if "heads.head" in name or "class_token" in name:
                parameter.normal_(0.0, 0.02)
    tp_model = tp_models.get_model_builder(model_name)(weights=None)
    tp_model.load_state_dict(_vision_state_to_tp(reference_model.state_dict()))
    reference_model = reference_model.eval().to(dtype=torch_dtype, device=device)
    tp_model = tp_model.eval().to(dtype=tp_dtype, device=device)

    torch.manual_seed(SEED + 1)
    input_torch = torch.randn(
        args.vision_batch, 3, 224, 224, dtype=torch_dtype, device=device
    )
    input_tp = _to_tp_tensor(input_torch, tp_dtype)

    with torch.no_grad():
        reference_output = reference_model(input_torch)
    with tp.no_grad():
        tp_dense_output = tp_model(input_tp)
    reference_np = reference_output.detach().cpu().float().numpy()
    tp_dense_np = tp_dense_output.cpu().float().numpy()

    dense_bytes = _module_weight_bytes(reference_model)
    cases: dict[str, Any] = {}

    def record(name: str, family: str, module: Any, run: Callable[[], Any], payload: int, output_np: np.ndarray):
        latency = _time_ms(run, warmup=args.warmup, reps=args.vision_reps)
        stats = _error_stats(output_np, reference_np)
        cases[name] = {
            "family": family,
            "latency_ms": latency,
            "payload_bytes": payload,
            "compression_ratio": float(dense_bytes / max(payload, 1)),
            "max_abs": stats["max_abs"],
            "mean_abs": stats["mean_abs"],
            "relative_l2": stats["relative_l2"],
            "top1_agreement": stats["top1_agreement"],
            "finite": bool(np.isfinite(output_np).all()),
        }

    with torch.no_grad():
        torch_run = lambda: reference_model(input_torch)
        record(
            "torch_dense",
            "reference",
            reference_model,
            torch_run,
            _module_weight_bytes(reference_model),
            reference_np,
        )
    with tp.no_grad():
        tp_run = lambda: tp_model(input_tp)
        record(
            "tp_dense",
            "tensorplay",
            tp_model,
            tp_run,
            _module_weight_bytes(tp_model),
            tp_dense_np,
        )

    unsupported: dict[str, str] = {}
    for name, factory in TP_CONFIGS:
        try:
            candidate = copy.deepcopy(tp_model)
            quantize_(candidate, factory())
            with tp.no_grad():
                output = candidate(input_tp)
            output_np = output.cpu().float().numpy()
            with tp.no_grad():
                run = lambda m=candidate: m(input_tp)
            record(
                name,
                "tensorplay",
                candidate,
                run,
                _module_weight_bytes(candidate),
                output_np,
            )
        except Exception as exc:  # pragma: no cover
            unsupported[name] = f"{type(exc).__name__}: {exc}"

    if TORCHAO_AVAILABLE:
        for name, factory in TAO_CONFIGS:
            try:
                candidate = copy.deepcopy(reference_model)
                tao_quantize_(candidate, factory())
                with torch.no_grad():
                    output = candidate(input_torch)
                output_np = output.detach().cpu().float().numpy()
                with torch.no_grad():
                    run = lambda m=candidate: m(input_torch)
                record(
                    name,
                    "reference_quant_library",
                    candidate,
                    run,
                    _module_weight_bytes(candidate),
                    output_np,
                )
            except Exception as exc:
                unsupported[name] = f"{type(exc).__name__}: {exc}"
    else:
        unsupported["reference_quant_library"] = "torchao is not installed"

    return {
        "model": model_name,
        "dtype": "float16",
        "batch": int(args.vision_batch),
        "linear_count": int(
            sum(isinstance(m, torch.nn.Linear) for m in reference_model.modules())
        ),
        "unsupported": unsupported,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--m-tokens", type=int, nargs="+", default=[1, 8, 64, 512])
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--vision-model", default="vit_b_32")
    parser.add_argument("--vision-batch", type=int, default=4)
    parser.add_argument("--vision-reps", type=int, default=5)
    parser.add_argument("--skip-vision", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")

    started = time.time()
    payload: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "reference_version": torch.__version__,
        "tensorplay_version": getattr(tp, "__version__", "unknown"),
        "quant_library_version": TORCHAO_VERSION,
        "seed": SEED,
        "single_layer": single_layer_suite(args),
    }
    if not args.skip_vision:
        payload["vision"] = vision_suite(args)
    payload["elapsed_seconds"] = time.time() - started

    text = json.dumps(payload, indent=2, allow_nan=False)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
