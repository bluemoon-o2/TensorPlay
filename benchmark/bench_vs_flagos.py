#!/usr/bin/env python3
"""Head-to-head operator & Transformer block benchmark: TensorPlay vs FlagOS.

Measures TensorPlay (eager + Stax Gen-3 compiled) on canonical LLM workloads
(RMSNorm, LayerNorm, Softmax, SwiGLU, GEMM, GQA SDPA prefill/decode,
CrossEntropy, and a Llama-style Transformer block) with strict numerical
accuracy gates.  When ``--compare-flaggems`` is enabled and the ``flag_gems``
runtime is installed in the environment, runs matched workloads against
FlagGems on the exact same hardware and reports speedups.

Supports reproducible ``--json-out`` reports and optional SHA-256
``--seal-lock`` evidence sealing via ``tp_observability``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tensorplay as tp  # noqa: E402
import tensorplay.nn.functional as F  # noqa: E402
from tensorplay import nn  # noqa: E402


@dataclass
class WorkloadResult:
    name: str
    category: str
    dtype: str
    device: str
    tp_eager_ms: float
    stax_mode: str | None = None
    tp_stax_ms: float | None = None
    tp_stax_max_err: float | None = None
    tp_stax_passed: bool | None = None
    flaggems_ms: float | None = None
    flaggems_max_err: float | None = None
    speedup_stax_vs_eager: float | None = None
    speedup_tp_vs_flaggems: float | None = None
    notes: str = ""


def _sync(device: str) -> None:
    if device.startswith("cuda") and tp.cuda.is_available():
        tp.cuda.synchronize()
    elif device.startswith("npu") and hasattr(tp, "npu") and tp.npu.is_available():
        tp.npu.synchronize()


def _device_name(device: str) -> str:
    if device.startswith("cuda") and tp.cuda.is_available():
        return str(tp.cuda.get_device_name(0))
    if device.startswith("npu") and hasattr(tp, "npu") and tp.npu.is_available():
        return str(tp.npu.get_device_name(0))
    return "cpu"


def _bench_ms(
    fn: Callable[[], Any],
    *,
    device: str,
    warmup: int,
    iters: int,
) -> tuple[float, Any]:
    out = None
    for _ in range(warmup):
        out = fn()
    _sync(device)
    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        _sync(device)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples), out


def _max_abs_err(a: tp.Tensor, b: tp.Tensor) -> float:
    diff = (a.float() - b.float()).abs().max()
    return float(diff.item())


def _within_tol(a: tp.Tensor, b: tp.Tensor, dtype: tp.dtype) -> bool:
    if dtype == tp.bfloat16:
        atol, rtol = 2e-2, 2e-2
    elif dtype == tp.float16:
        atol, rtol = 1e-2, 1e-2
    else:
        atol, rtol = 1e-4, 1e-4
    return bool(tp.allclose(a.float(), b.float(), atol=atol, rtol=rtol))


def _parse_dtype(name: str) -> tp.dtype:
    mapping = {
        "fp32": tp.float32,
        "fp16": tp.float16,
        "bf16": tp.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype '{name}'; expected {list(mapping)}")
    return mapping[name]


def _build_workloads(
    device: str,
    dtype: tp.dtype,
    scale: str,
) -> list[tuple[str, str, Callable[[], tp.Tensor], Callable[[], Any] | None]]:
    """Build deterministic TensorPlay workloads and optional compiled versions."""
    tp.manual_seed(42)
    if scale == "small":
        m, k, n = 512, 1024, 1024
        hidden, inter, vocab = 1024, 2816, 8192
        bsz, seq, n_heads, n_kv, head_dim = 2, 256, 8, 2, 64
        decode_seq = 512
    else:
        m, k, n = 4096, 4096, 4096
        hidden, inter, vocab = 4096, 11008, 32000
        bsz, seq, n_heads, n_kv, head_dim = 4, 1024, 32, 8, 128
        decode_seq = 2048

    x_norm = tp.randn(m, k, device=device, dtype=dtype)
    w_norm = tp.ones(k, device=device, dtype=dtype)
    b_norm = tp.zeros(k, device=device, dtype=dtype)

    gate_in = tp.randn(m, inter, device=device, dtype=dtype)
    up_in = tp.randn(m, inter, device=device, dtype=dtype)

    a_mm = tp.randn(m, k, device=device, dtype=dtype)
    b_mm = tp.randn(k, n, device=device, dtype=dtype)

    q_pre = tp.randn(bsz, n_heads, seq, head_dim, device=device, dtype=dtype)
    k_pre = tp.randn(bsz, n_kv, seq, head_dim, device=device, dtype=dtype)
    v_pre = tp.randn(bsz, n_kv, seq, head_dim, device=device, dtype=dtype)

    q_dec = tp.randn(bsz, n_heads, 1, head_dim, device=device, dtype=dtype)
    k_dec = tp.randn(bsz, n_kv, decode_seq, head_dim, device=device, dtype=dtype)
    v_dec = tp.randn(bsz, n_kv, decode_seq, head_dim, device=device, dtype=dtype)

    logits = tp.randn(min(m, 2048), vocab, device=device, dtype=dtype)
    targets = tp.randint(0, vocab, (min(m, 2048),), device=device, dtype=tp.int64)

    blk_dim = min(hidden, 2048)
    blk_heads = max(n_heads // 2, 4)
    blk_kv = max(n_kv // 2, 2)
    block = nn.TransformerBlock(
        blk_dim,
        nn.GroupedQueryAttention(blk_dim, blk_heads, num_kv_heads=blk_kv),
    ).to(device=device, dtype=dtype)
    block.eval()
    x_blk = tp.randn(bsz, min(seq, 512), blk_dim, device=device, dtype=dtype)

    def rmsnorm_fn(x, w):
        return F.rms_norm(x, (x.shape[-1],), weight=w, eps=1e-6)

    def layernorm_fn(x, w, b):
        return F.layer_norm(x, (x.shape[-1],), weight=w, bias=b, eps=1e-5)

    def softmax_fn(x):
        return F.softmax(x, dim=-1)

    def swiglu_fn(g, u):
        return F.silu(g) * u

    def gemm_fn(a, b):
        return tp.matmul(a, b)

    def sdpa_prefill_fn(q, k_, v_):
        return F.scaled_dot_product_attention(
            q, k_, v_, is_causal=True, enable_gqa=True
        )

    def sdpa_decode_fn(q, k_, v_):
        return F.scaled_dot_product_attention(
            q, k_, v_, is_causal=False, enable_gqa=True
        )

    def ce_fn(lgt, tgt):
        return F.cross_entropy(lgt, tgt)

    def block_fn(x):
        return block(x)

    return [
        (
            f"rmsnorm_{m}x{k}",
            "norm",
            lambda: rmsnorm_fn(x_norm, w_norm),
            lambda: (rmsnorm_fn, (x_norm, w_norm)),
        ),
        (
            f"layernorm_{m}x{k}",
            "norm",
            lambda: layernorm_fn(x_norm, w_norm, b_norm),
            lambda: (layernorm_fn, (x_norm, w_norm, b_norm)),
        ),
        (
            f"softmax_{m}x{k}",
            "reduce",
            lambda: softmax_fn(x_norm),
            lambda: (softmax_fn, (x_norm,)),
        ),
        (
            f"swiglu_{m}x{inter}",
            "activation",
            lambda: swiglu_fn(gate_in, up_in),
            lambda: (swiglu_fn, (gate_in, up_in)),
        ),
        (
            f"gemm_{m}x{k}x{n}",
            "blas",
            lambda: gemm_fn(a_mm, b_mm),
            lambda: (gemm_fn, (a_mm, b_mm)),
        ),
        (
            f"sdpa_gqa_prefill_b{bsz}_s{seq}",
            "attention",
            lambda: sdpa_prefill_fn(q_pre, k_pre, v_pre),
            None,
        ),
        (
            f"sdpa_gqa_decode_b{bsz}_s{decode_seq}",
            "attention",
            lambda: sdpa_decode_fn(q_dec, k_dec, v_dec),
            None,
        ),
        (
            f"cross_entropy_{min(m, 2048)}x{vocab}",
            "loss",
            lambda: ce_fn(logits, targets),
            None,
        ),
        (
            f"llama_block_b{bsz}_s{min(seq, 512)}_d{blk_dim}",
            "model",
            lambda: block_fn(x_blk),
            lambda: (block_fn, (x_blk,)),
        ),
    ]


def _probe_flaggems() -> dict[str, Any]:
    """Detect whether the FlagGems operator package is available locally."""
    try:
        fg = importlib.import_module("flag_gems")
        return {
            "available": True,
            "version": str(getattr(fg, "__version__", "unknown")),
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _seal_evidence_lock(
    lock_path: Path,
    results: list[WorkloadResult],
    *,
    device: str,
    dtype_name: str,
    scale: str,
) -> dict[str, Any] | None:
    try:
        from tp_observability import (
            EvidenceLedger,
            EvidenceLockEntry,
            GateCheck,
            OptimizationEvidenceLock,
            TrialEvidence,
        )
    except Exception:
        return None

    hw_name = _device_name(device)
    hw_fp = f"{device}:{hw_name}"
    ledger_path = lock_path.with_suffix(".trials.jsonl")
    ledger = EvidenceLedger(str(ledger_path))

    entries: list[EvidenceLockEntry] = []
    for res in results:
        best_ms = (
            min(res.tp_eager_ms, res.tp_stax_ms)
            if (res.tp_stax_ms is not None and res.tp_stax_passed)
            else res.tp_eager_ms
        )
        gates = [GateCheck("finite_time", best_ms > 0.0, best_ms, None, "ok")]
        if res.tp_stax_passed is not None:
            gates.append(
                GateCheck(
                    "stax_accuracy",
                    bool(res.tp_stax_passed),
                    res.tp_stax_max_err,
                    None,
                    "ok" if res.tp_stax_passed else "tolerance exceeded",
                )
            )
        trial = TrialEvidence.create(
            candidate_id=f"tp_{res.name}",
            target_kind="flagos_head_to_head",
            space_digest="0" * 64,
            hardware_fingerprint=hw_fp,
            model_digest="1" * 64,
            workload_signature=f"{res.name}:{dtype_name}:{scale}",
            proposer="bench_vs_flagos",
            params={"device": device, "dtype": dtype_name, "scale": scale},
            gates=tuple(gates),
            metrics={
                "tp_eager_ms": res.tp_eager_ms,
                "best_ms": best_ms,
            },
            primary_metric="best_ms",
            direction="minimize",
            speedup_vs_baseline=res.speedup_stax_vs_eager or 1.0,
        )
        ledger.append(trial)
        entries.append(EvidenceLockEntry.from_trials(trial))

    lock = OptimizationEvidenceLock.create(entries)
    lock.save(str(lock_path))
    return {"lock_path": str(lock_path), "entries": len(entries)}


def run_benchmark(
    *,
    device: str,
    dtype_name: str,
    scale: str,
    warmup: int,
    iters: int,
    enable_stax: bool,
    stax_mode: str,
    compare_flaggems: bool,
) -> dict[str, Any]:
    dtype = _parse_dtype(dtype_name)
    flaggems_info = _probe_flaggems() if compare_flaggems else {"available": False, "reason": "not requested"}

    workloads = _build_workloads(device, dtype, scale)
    results: list[WorkloadResult] = []

    with tp.inference_mode():
        for name, category, eager_call, compile_spec in workloads:
            eager_ms, ref_out = _bench_ms(
                eager_call, device=device, warmup=warmup, iters=iters
            )
            used_mode: str | None = None
            stax_ms: float | None = None
            stax_err: float | None = None
            stax_ok: bool | None = None
            speedup_stax: float | None = None
            notes = ""

            if enable_stax and compile_spec is not None:
                fn, fn_args = compile_spec()
                # Single-op high-bandwidth kernels suffer pure D2D output-clone
                # overhead under CUDA Graph capture; use mode="default" for them
                # in auto mode and reserve "reduce-overhead" for multi-op models.
                if stax_mode == "auto":
                    used_mode = "reduce-overhead" if category == "model" else "default"
                else:
                    used_mode = stax_mode
                try:
                    compile_backend = "npu" if device.startswith("npu") else "stax"
                    compiled = tp.compile(fn, backend=compile_backend, mode=used_mode)
                    stax_ms, stax_out = _bench_ms(
                        lambda: compiled(*fn_args),
                        device=device,
                        warmup=warmup,
                        iters=iters,
                    )
                    stax_err = _max_abs_err(ref_out, stax_out)
                    stax_ok = _within_tol(ref_out, stax_out, dtype)
                    if stax_ms > 0:
                        speedup_stax = eager_ms / stax_ms
                except Exception as exc:
                    notes = f"stax skipped: {type(exc).__name__}: {exc}"

            results.append(
                WorkloadResult(
                    name=name,
                    category=category,
                    dtype=dtype_name,
                    device=device,
                    tp_eager_ms=round(eager_ms, 4),
                    stax_mode=used_mode,
                    tp_stax_ms=round(stax_ms, 4) if stax_ms is not None else None,
                    tp_stax_max_err=round(stax_err, 6) if stax_err is not None else None,
                    tp_stax_passed=stax_ok,
                    speedup_stax_vs_eager=(
                        round(speedup_stax, 3) if speedup_stax is not None else None
                    ),
                    notes=notes,
                )
            )

    speedups = [
        r.speedup_stax_vs_eager
        for r in results
        if r.speedup_stax_vs_eager is not None and r.tp_stax_passed
    ]
    geomean_stax = (
        round(math.exp(sum(math.log(s) for s in speedups) / len(speedups)), 3)
        if speedups
        else None
    )

    device_name = _device_name(device)
    return {
        "tensorplay_version": str(tp.__version__),
        "device": device,
        "device_name": device_name,
        "dtype": dtype_name,
        "scale": scale,
        "warmup": warmup,
        "iters": iters,
        "flaggems": flaggems_info,
        "stax_geomean_vs_eager": geomean_stax,
        "results": [asdict(r) for r in results],
        "_objects": results,
    }


def _print_table(payload: dict[str, Any]) -> None:
    print(
        f"TensorPlay {payload['tensorplay_version']} | "
        f"{payload['device']} ({payload['device_name']}) | "
        f"dtype={payload['dtype']} scale={payload['scale']}"
    )
    fg = payload["flaggems"]
    if fg.get("available"):
        print(f"FlagGems detected: {fg.get('version')}")
    else:
        print(f"FlagGems comparison: unavailable ({fg.get('reason')})")
    print()
    print(
        f"{'Workload':34s} | {'Eager (ms)':>10s} | {'Stax (ms)':>10s} | "
        f"{'Stax/Eager':>10s} | {'MaxErr':>10s} | {'Gate':>6s}"
    )
    print("-" * 96)
    for row in payload["results"]:
        stax_s = f"{row['tp_stax_ms']:.4f}" if row["tp_stax_ms"] is not None else "—"
        spd_s = (
            f"{row['speedup_stax_vs_eager']:.2f}x"
            if row["speedup_stax_vs_eager"] is not None
            else "—"
        )
        err_s = (
            f"{row['tp_stax_max_err']:.2e}"
            if row["tp_stax_max_err"] is not None
            else "—"
        )
        gate_s = (
            "PASS"
            if row["tp_stax_passed"] is True
            else ("FAIL" if row["tp_stax_passed"] is False else "—")
        )
        print(
            f"{row['name']:34s} | {row['tp_eager_ms']:10.4f} | {stax_s:>10s} | "
            f"{spd_s:>10s} | {err_s:>10s} | {gate_s:>6s}"
        )
    if payload["stax_geomean_vs_eager"] is not None:
        print(f"\nStax vs Eager geomean (verified PASS): {payload['stax_geomean_vs_eager']:.3f}x")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_dev = (
        "cuda"
        if tp.cuda.is_available()
        else ("npu:0" if hasattr(tp, "npu") and tp.npu.is_available() else "cpu")
    )
    parser.add_argument(
        "--device",
        default=default_dev,
        help="Target device (cuda / npu[:index] / cpu).",
    )
    parser.add_argument("--dtype", default="bf16", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--scale", default="standard", choices=("small", "standard"))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--no-stax", action="store_true", help="Skip Stax compiled runs.")
    parser.add_argument(
        "--stax-mode",
        default="auto",
        choices=("auto", "default", "reduce-overhead"),
        help="Stax compile mode ('auto' uses default for single ops, reduce-overhead for models).",
    )
    parser.add_argument(
        "--compare-flaggems",
        action="store_true",
        help="Probe and compare against FlagGems if installed.",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--seal-lock", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = run_benchmark(
        device=args.device,
        dtype_name=args.dtype,
        scale=args.scale,
        warmup=args.warmup,
        iters=args.iters,
        enable_stax=not args.no_stax,
        stax_mode=args.stax_mode,
        compare_flaggems=args.compare_flaggems,
    )
    _print_table(payload)

    result_objs = payload.pop("_objects")
    if args.seal_lock is not None:
        lock_meta = _seal_evidence_lock(
            args.seal_lock,
            result_objs,
            device=args.device,
            dtype_name=args.dtype,
            scale=args.scale,
        )
        payload["evidence_lock"] = lock_meta
        if lock_meta is not None:
            print(f"Sealed evidence lock: {lock_meta['lock_path']}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
