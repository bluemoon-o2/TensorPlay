"""Declarative per-module quantization & sensitivity-driven auto mixed-precision.

Provides:

* :class:`FqnToConfig` — map exact module FQNs, ``re:<pattern>`` regular
  expressions, and ``_default`` fallback to heterogeneous quantization configs
  (or ``None`` to skip sensitive layers such as ``lm_head``) in a single
  ``quantize_(model, config)`` call.
* :func:`auto_quantize_mixed_precision` — profile activation-weighted per-layer
  quantization SQNR across candidate formats and solve a greedy marginal
  distortion-per-bit allocation to meet a target average bit-width budget.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import tensorplay as tp
from tensorplay import nn
from tensorplay.nn import functional as F

from .quantize_api import _QUANTIZE_MODULE_HANDLERS, _set_module_at

__all__ = [
    "FqnToConfig",
    "auto_quantize_mixed_precision",
]


@dataclass
class FqnToConfig:
    """Per-module heterogeneous quantization configuration.

    Keys in ``module_fqn_to_config`` are matched in priority order:

    1. Exact module FQN (e.g. ``"transformer.lm_head"``).
    2. Regex keys prefixed with ``"re:"`` (checked in insertion order).
    3. ``"_default"`` fallback key if present.

    A resolved value of ``None`` explicitly leaves the matched module
    unquantized.
    """

    module_fqn_to_config: Dict[str, Any] = field(default_factory=dict)

    def resolve(self, fqn: str) -> Tuple[bool, Any]:
        """Return ``(matched, config_or_none)`` for ``fqn``."""
        mapping = self.module_fqn_to_config
        if fqn in mapping:
            return True, mapping[fqn]
        for key, cfg in mapping.items():
            if isinstance(key, str) and key.startswith("re:"):
                if re.search(key[3:], fqn) is not None:
                    return True, cfg
        if "_default" in mapping:
            return True, mapping["_default"]
        return False, None


def _apply_fqn_to_config(
    model: nn.Module,
    config: FqnToConfig,
    filter_fn: Optional[Callable] = None,
    device=None,
) -> nn.Module:
    if device is not None:
        model = model.to(device)
    result = model
    for name, module in list(model.named_modules()):
        if filter_fn is not None and not filter_fn(module, name):
            continue
        matched, sub_cfg = config.resolve(name)
        if not matched or sub_cfg is None:
            continue
        if filter_fn is None and not isinstance(module, nn.Linear):
            # Allow exact-FQN targeting of non-Linear modules only if matched explicitly
            if name not in config.module_fqn_to_config:
                continue
        handler = _QUANTIZE_MODULE_HANDLERS.get(type(sub_cfg))
        if handler is None:
            raise TypeError(
                f"FqnToConfig: no registered handler for config {type(sub_cfg).__name__}"
            )
        replacement = handler(module, sub_cfg)
        if replacement is not None and replacement is not module:
            if name == "":
                result = replacement
            else:
                _set_module_at(model, name, replacement)
    return result


def _default_mixed_precision_candidates(weight: tp.Tensor) -> List[Tuple[str, float, Any]]:
    """Return feasible ``(name, bits, config_or_none)`` candidates for ``weight``."""
    from .float8 import Float8WeightOnlyInferenceConfig
    from .int4_weight_only import Int4WeightOnlyConfig
    from .nextgen_formats import (
        MXFP4WeightOnlyConfig,
        NF4WeightOnlyConfig,
        NVFP4WeightOnlyConfig,
    )
    from .quantized_weight import Int8WeightOnlyConfig

    K = int(weight.shape[1])
    cands: List[Tuple[str, float, Any]] = []
    if K >= 128 and K % 128 == 0:
        cands.append(("int4_g128", 4.25, Int4WeightOnlyConfig(groupsize=128, tensor_subclass=True)))
    elif K >= 32 and K % 32 == 0:
        cands.append(("int4_g32", 4.5, Int4WeightOnlyConfig(groupsize=32, tensor_subclass=True)))
    if K % 64 == 0:
        cands.append(("nf4_dq", 4.125, NF4WeightOnlyConfig(block_size=64, double_quant=True)))
    if K % 32 == 0:
        cands.append(("mxfp4", 4.25, MXFP4WeightOnlyConfig(block_size=32)))
        cands.append(("nvfp4", 4.5, NVFP4WeightOnlyConfig()))
    cands.append(("int8", 8.0, Int8WeightOnlyConfig()))
    cands.append(("fp8", 8.0, Float8WeightOnlyInferenceConfig(tensor_subclass=True)))
    cands.append(("dense", float(weight.element_size() * 8), None))
    return cands


@tp.no_grad()
def auto_quantize_mixed_precision(
    model: nn.Module,
    calibration_fn: Callable[[nn.Module], Any],
    *,
    target_bits: float = 6.0,
    candidates: Optional[Sequence[Tuple[str, float, Any]]] = None,
    skip_patterns: Optional[Sequence[str]] = None,
    apply: bool = True,
    max_calib_tokens: int = 512,
) -> Tuple[FqnToConfig, Dict[str, Any]]:
    """Sensitivity-driven mixed-precision quantization under a bit-width budget.

    Runs ``calibration_fn(model)`` once to capture representative input
    activations for each ``nn.Linear`` layer, measures each candidate format's
    activation-weighted relative MSE / SQNR, and solves a greedy marginal
    error-reduction-per-bit knapsack so the parameter-weighted average bit-width
    is ``<= target_bits`` while minimizing total layerwise distortion.

    Returns:
        ``(fqn_config, report)`` where ``fqn_config`` is an :class:`FqnToConfig`
        ready for ``quantize_`` (already applied if ``apply=True``), and
        ``report`` contains achieved average bits, compression ratio, and
        per-layer sensitivity metrics.
    """
    skip_regexes = [re.compile(p) for p in (skip_patterns or ())]
    linear_modules: Dict[str, nn.Linear] = {}
    captured_inputs: Dict[str, List[tp.Tensor]] = {}
    hooks = []

    for fqn, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(rx.search(fqn) is not None for rx in skip_regexes):
            continue
        linear_modules[fqn] = mod
        captured_inputs[fqn] = []

        def _make_hook(key: str):
            def _hook(_mod, args):
                if not args or not isinstance(args[0], tp.Tensor):
                    return
                x = args[0].detach()
                flat = x.reshape(-1, x.shape[-1])
                if flat.shape[0] > max_calib_tokens:
                    flat = flat[:max_calib_tokens]
                captured_inputs[key].append(flat)
            return _hook

        hooks.append(mod.register_forward_pre_hook(_make_hook(fqn)))

    try:
        calibration_fn(model)
    finally:
        for h in hooks:
            h.remove()

    # Evaluate each candidate on every profiled linear layer.
    layer_profiles: Dict[str, List[Dict[str, Any]]] = {}
    total_params = 0
    for fqn, mod in linear_modules.items():
        w = mod.weight.detach()
        nparams = int(w.numel())
        total_params += nparams
        xs = captured_inputs.get(fqn) or []
        if xs:
            x_cal = tp.cat(xs, dim=0)
            if x_cal.shape[0] > max_calib_tokens:
                x_cal = x_cal[:max_calib_tokens]
            x_cal = x_cal.to(device=w.device, dtype=w.dtype)
            ref_out = F.linear(x_cal, w, None).to(tp.float32)
            ref_energy = float((ref_out * ref_out).sum().item()) + 1e-12
        else:
            x_cal = None
            ref_out = None
            ref_energy = float((w.to(tp.float32) ** 2).sum().item()) + 1e-12

        layer_cands = (
            list(candidates)
            if candidates is not None
            else _default_mixed_precision_candidates(w)
        )
        entries: List[Dict[str, Any]] = []
        for cname, bits, cfg in layer_cands:
            if cfg is None:
                mse = 0.0
                rel_l2 = 0.0
            else:
                handler = _QUANTIZE_MODULE_HANDLERS.get(type(cfg))
                if handler is None:
                    continue
                probe = nn.Linear(
                    mod.in_features,
                    mod.out_features,
                    bias=False,
                    device=w.device,
                    dtype=w.dtype,
                )
                probe.weight = nn.Parameter(w.clone(), requires_grad=False)
                try:
                    qmod = handler(probe, cfg)
                    if x_cal is not None:
                        q_out = qmod(x_cal).to(tp.float32)
                        diff = q_out - ref_out
                    else:
                        qw = qmod.weight
                        dq = qw.dequantize(tp.float32) if hasattr(qw, "dequantize") else qw.to(tp.float32)
                        diff = dq - w.to(tp.float32)
                    err_energy = float((diff * diff).sum().item())
                    rel_l2 = (err_energy / ref_energy) ** 0.5
                    mse = err_energy / ref_energy
                except Exception:
                    continue
            sqnr_db = 99.0 if mse <= 1e-12 else float(-10.0 * tp.log10(tp.tensor(mse)).item())
            entries.append(
                {
                    "name": cname,
                    "bits": float(bits),
                    "config": cfg,
                    "rel_mse": float(mse),
                    "rel_l2": float(rel_l2),
                    "sqnr_db": sqnr_db,
                    "nparams": nparams,
                }
            )
        # Keep Pareto-optimal candidates ordered by increasing bit-width.
        entries.sort(key=lambda e: (e["bits"], e["rel_mse"]))
        pareto: List[Dict[str, Any]] = []
        best_mse = float("inf")
        for e in entries:
            if e["rel_mse"] < best_mse - 1e-9 or not pareto:
                if pareto and abs(pareto[-1]["bits"] - e["bits"]) < 1e-9:
                    if e["rel_mse"] < pareto[-1]["rel_mse"]:
                        pareto[-1] = e
                else:
                    pareto.append(e)
                best_mse = min(best_mse, e["rel_mse"])
        layer_profiles[fqn] = pareto

    # Greedy marginal-error-reduction-per-bit knapsack starting from lowest bit.
    selected_idx: Dict[str, int] = {fqn: 0 for fqn in layer_profiles}
    budget_bits = float(target_bits) * max(total_params, 1)
    used_bits = sum(
        layer_profiles[fqn][0]["bits"] * layer_profiles[fqn][0]["nparams"]
        for fqn in layer_profiles
        if layer_profiles[fqn]
    )

    while True:
        best_gain = -1.0
        best_move = None
        for fqn, pareto in layer_profiles.items():
            cur_i = selected_idx[fqn]
            if cur_i + 1 >= len(pareto):
                continue
            cur = pareto[cur_i]
            nparams = cur["nparams"]
            for nxt_i in range(cur_i + 1, len(pareto)):
                nxt = pareto[nxt_i]
                extra_bits = (nxt["bits"] - cur["bits"]) * nparams
                if extra_bits <= 0 or used_bits + extra_bits > budget_bits + 1e-6:
                    continue
                error_drop = cur["rel_mse"] - nxt["rel_mse"]
                gain = error_drop / extra_bits
                if gain > best_gain:
                    best_gain = gain
                    best_move = (fqn, nxt_i, extra_bits)
        if best_move is None:
            break
        fqn, nxt_i, extra_bits = best_move
        selected_idx[fqn] = nxt_i
        used_bits += extra_bits

    fqn_map: Dict[str, Any] = {}
    per_layer_report: Dict[str, Dict[str, Any]] = {}
    for fqn, pareto in layer_profiles.items():
        chosen = pareto[selected_idx[fqn]]
        fqn_map[fqn] = chosen["config"]
        per_layer_report[fqn] = {
            "selected": chosen["name"],
            "bits": chosen["bits"],
            "rel_l2": chosen["rel_l2"],
            "sqnr_db": chosen["sqnr_db"],
            "nparams": chosen["nparams"],
        }

    for fqn, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and fqn not in fqn_map:
            fqn_map[fqn] = None

    fqn_config = FqnToConfig(fqn_map)
    if apply:
        _apply_fqn_to_config(model, fqn_config)

    avg_bits = used_bits / max(total_params, 1)
    report = {
        "target_bits": float(target_bits),
        "achieved_avg_bits": float(avg_bits),
        "compression_ratio_vs_16bit": 16.0 / max(avg_bits, 1e-6),
        "total_profiled_params": total_params,
        "layers": per_layer_report,
    }
    return fqn_config, report
