"""Benchmark shared-prefix KV caching: VMM paged cache against dense baselines.

The scenarios model speculative/beam inference where many rows share one long
prompt prefix and then append private suffix tokens.  For each scenario the
script measures memory, metadata-only row forking, decode attention latency,
and suspend/offload costs, and checks VMM paged attention against the
reference dense implementation.

Usage:
  python benchmark/bench_vmm_kv_cache.py \
      --json-out benchmark/results/vmm-paged-cache-rtx3090.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

import tensorplay as tp
from tensorplay.nn.cache import VMMPagedCache


SCENARIOS = [
    {
        "name": "shared_prefix_b8_p2048",
        "batch_size": 8,
        "prefix_len": 2048,
        "suffix_len": 128,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "block_size": 128,
    },
    {
        "name": "shared_prefix_b16_p4096",
        "batch_size": 16,
        "prefix_len": 4096,
        "suffix_len": 128,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "block_size": 128,
    },
    {
        "name": "shared_prefix_b8_p2048_verify2",
        "batch_size": 8,
        "prefix_len": 2048,
        "suffix_len": 128,
        "query_len": 2,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "block_size": 128,
    },
    {
        "name": "shared_prefix_b8_p2048_verify4",
        "batch_size": 8,
        "prefix_len": 2048,
        "suffix_len": 128,
        "query_len": 4,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "block_size": 128,
    },
    {
        "name": "shared_prefix_b8_p2048_verify8",
        "batch_size": 8,
        "prefix_len": 2048,
        "suffix_len": 128,
        "query_len": 8,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "block_size": 128,
    },
    {
        "name": "shared_prefix_b16_p4096_verify2",
        "batch_size": 16,
        "prefix_len": 4096,
        "suffix_len": 128,
        "query_len": 2,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "block_size": 128,
    },
    {
        "name": "shared_prefix_b16_p4096_verify4",
        "batch_size": 16,
        "prefix_len": 4096,
        "suffix_len": 128,
        "query_len": 4,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "block_size": 128,
    },
    {
        "name": "shared_prefix_b16_p4096_verify8",
        "batch_size": 16,
        "prefix_len": 4096,
        "suffix_len": 128,
        "query_len": 8,
        "kv_heads": 8,
        "q_heads": 32,
        "head_dim": 128,
        "block_size": 128,
    },
]


def to_tp(tensor: torch.Tensor) -> Any:
    return tp.from_dlpack(torch.utils.dlpack.to_dlpack(tensor))


def to_ref(tensor: Any) -> torch.Tensor:
    return torch.from_dlpack(tp.to_dlpack(tensor))


def summarize_ms(values: list[float]) -> dict[str, float]:
    return {
        "median_ms": float(statistics.median(values)),
        "min_ms": float(min(values)),
        "mean_ms": float(statistics.fmean(values)),
        "samples_ms": [float(v) for v in values],
    }


def time_cuda_callable(
    fn: Callable[[], Any], *, warmup: int, reps: int
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return summarize_ms(samples)


def error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    a = actual.detach().float().cpu().numpy()
    b = expected.detach().float().cpu().numpy()
    diff = np.abs(a - b)
    scale = float(np.max(np.abs(b), initial=0.0))
    max_abs = float(np.max(diff, initial=0.0))
    relative_l2 = float(np.linalg.norm((a - b).ravel())) / max(
        float(np.linalg.norm(b.ravel())), 1e-12
    )
    return {
        "shape": list(a.shape),
        "max_abs": max_abs,
        "relative_scale": max_abs / max(scale, 1e-12),
        "relative_l2": relative_l2,
    }


def make_inputs(case: dict[str, Any]) -> dict[str, Any]:
    torch.manual_seed(0)
    device = "cuda:0"
    dtype = torch.float16
    B = int(case["batch_size"])
    P = int(case["prefix_len"])
    S = int(case["suffix_len"])
    Hkv = int(case["kv_heads"])
    Hq = int(case["q_heads"])
    D = int(case["head_dim"])
    Q = int(case.get("query_len", 1))

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=device, dtype=dtype) * 0.2

    return {
        "k_prefix": rand(1, Hkv, P, D),
        "v_prefix": rand(1, Hkv, P, D),
        "k_suffix": rand(B, Hkv, S, D),
        "v_suffix": rand(B, Hkv, S, D),
        "query": rand(B, Hq, Q, D),
        "device": device,
        "dtype": dtype,
    }


def reference_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    query_len: int,
    seq_len: int,
    scale: float,
    enable_gqa: bool,
) -> torch.Tensor:
    if query_len == 1:
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=False,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    return F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=causal_lower_right(query_len, seq_len),
        scale=scale,
        enable_gqa=enable_gqa,
    )


def make_vmm_cache(
    case: dict[str, Any],
    inputs: dict[str, Any],
    *,
    include_suffix: bool,
    extra_pages: int = 0,
) -> VMMPagedCache:
    B = int(case["batch_size"])
    P = int(case["prefix_len"])
    S = int(case["suffix_len"])
    Hkv = int(case["kv_heads"])
    D = int(case["head_dim"])
    block = int(case["block_size"])
    prefix_pages = (P + block - 1) // block
    suffix_pages = (S + block - 1) // block
    num_pages = (
        prefix_pages
        + (B * suffix_pages if include_suffix else 0)
        + B * int(extra_pages)
    )
    cache = VMMPagedCache(
        block_size=block,
        num_pages=num_pages,
        batch_size=B,
        num_kv_heads=Hkv,
        head_dim=D,
        dtype=tp.float16,
        device=inputs["device"],
    )
    cache.append_row(
        to_tp(inputs["k_prefix"][0]), to_tp(inputs["v_prefix"][0]), 0
    )
    for row in range(1, B):
        cache.fork_row(target_row=row, source_row=0)
    if include_suffix:
        cache.append(
            to_tp(inputs["k_suffix"]),
            to_tp(inputs["v_suffix"]),
        )
    return cache


def build_reference_dense(inputs: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, int]:
    B = int(inputs["k_suffix"].shape[0])
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    k_dense = torch.cat(
        [inputs["k_prefix"].expand(B, -1, -1, -1), inputs["k_suffix"]], dim=2
    ).contiguous()
    v_dense = torch.cat(
        [inputs["v_prefix"].expand(B, -1, -1, -1), inputs["v_suffix"]], dim=2
    ).contiguous()
    torch.cuda.synchronize()
    measured = int(torch.cuda.memory_allocated() - before)
    return k_dense, v_dense, measured


def measure_vmm_fork(
    case: dict[str, Any], inputs: dict[str, Any]
) -> dict[str, Any]:
    B = int(case["batch_size"])
    P = int(case["prefix_len"])
    block = int(case["block_size"])
    prefix_pages = (P + block - 1) // block

    def one_trial(timed: bool) -> tuple[list[float], int, int]:
        cache = VMMPagedCache(
            block_size=block,
            num_pages=prefix_pages,
            batch_size=B,
            num_kv_heads=int(case["kv_heads"]),
            head_dim=int(case["head_dim"]),
            dtype=tp.float16,
            device=inputs["device"],
        )
        cache.append_row(
            to_tp(inputs["k_prefix"][0]), to_tp(inputs["v_prefix"][0]), 0
        )
        pages_before = cache.allocated_pages(0)
        mapped_before = cache.mapped_bytes
        torch.cuda.synchronize()
        samples: list[float] = []
        if timed:
            start = time.perf_counter()
        for row in range(1, B):
            cache.fork_row(target_row=row, source_row=0)
        if timed:
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
        else:
            torch.cuda.synchronize()
        pages_after = cache.allocated_pages(0)
        mapped_after = cache.mapped_bytes
        del cache
        return samples, pages_after - pages_before, mapped_after - mapped_before

    one_trial(False)
    samples: list[float] = []
    page_delta = 0
    mapped_delta = 0
    for _ in range(7):
        measured, page_delta, mapped_delta = one_trial(True)
        samples.extend(measured)
    return {
        **summarize_ms(samples),
        "vmm_allocated_page_delta": page_delta,
        "vmm_mapped_bytes_delta": mapped_delta,
        "source_rows": B - 1,
    }


def measure_ref_fork(
    case: dict[str, Any], inputs: dict[str, Any]
) -> dict[str, Any]:
    B = int(case["batch_size"])
    P = int(case["prefix_len"])
    Hkv = int(case["kv_heads"])
    D = int(case["head_dim"])
    dtype = inputs["dtype"]
    device = inputs["device"]
    k_target = torch.empty(B, Hkv, P, D, device=device, dtype=dtype)
    v_target = torch.empty(B, Hkv, P, D, device=device, dtype=dtype)
    k_target[0].copy_(inputs["k_prefix"][0])
    v_target[0].copy_(inputs["v_prefix"][0])
    k_source = inputs["k_prefix"][0].unsqueeze(0)
    v_source = inputs["v_prefix"][0].unsqueeze(0)

    def fork_copy() -> None:
        k_target[1:].copy_(k_source.expand(B - 1, -1, -1, -1))
        v_target[1:].copy_(v_source.expand(B - 1, -1, -1, -1))

    result = time_cuda_callable(fork_copy, warmup=3, reps=9)
    extra_bytes = int(
        (B - 1) * 2 * Hkv * P * D * torch.empty((), dtype=dtype).element_size()
    )
    return {
        **result,
        "reference_extra_bytes": extra_bytes,
        "source_rows": B - 1,
    }


def run_vmm_suspend_resume(
    cache: VMMPagedCache,
    query_tp: Any,
    *,
    scale: float,
    max_k: int,
) -> dict[str, Any]:
    # Warm the temporary buffers used while snapshotting pages so the free
    # memory delta measures returned VMM chunks rather than allocator warmup.
    cache.suspend()
    cache.resume()
    torch.cuda.synchronize()
    cache.suspend()
    cache.resume()
    torch.cuda.synchronize()

    out_before = to_ref(
        cache.attention(query_tp, scale=scale, window_size=(-1, 0), max_k=max_k)
    ).clone()
    mapped_before = cache.mapped_bytes
    page_bytes = cache.page_bytes
    allocated_pages = cache.allocated_pages(0)
    host_snapshot_bytes = allocated_pages * 2 * page_bytes

    torch.cuda.synchronize()
    free_before, _ = torch.cuda.mem_get_info()
    start = time.perf_counter()
    cache.suspend()
    torch.cuda.synchronize()
    first_suspend_ms = (time.perf_counter() - start) * 1000.0
    free_after, _ = torch.cuda.mem_get_info()
    mapped_suspended = cache.mapped_bytes
    start = time.perf_counter()
    cache.resume()
    torch.cuda.synchronize()
    first_resume_ms = (time.perf_counter() - start) * 1000.0
    out_after = to_ref(
        cache.attention(query_tp, scale=scale, window_size=(-1, 0), max_k=max_k)
    )
    match = error_metrics(out_after, out_before)

    suspend_samples: list[float] = [first_suspend_ms]
    resume_samples: list[float] = [first_resume_ms]
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        cache.suspend()
        torch.cuda.synchronize()
        suspend_samples.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        cache.resume()
        torch.cuda.synchronize()
        resume_samples.append((time.perf_counter() - start) * 1000.0)
    return {
        "vmm_mapped_bytes_before": int(mapped_before),
        "vmm_mapped_bytes_suspended": int(mapped_suspended),
        "vmm_allocated_pages": int(allocated_pages),
        "vmm_host_snapshot_bytes": int(host_snapshot_bytes),
        "vmm_gpu_free_delta_bytes": int(free_after - free_before),
        "vmm_suspend": summarize_ms(suspend_samples),
        "vmm_resume": summarize_ms(resume_samples),
        "resume_output_error": match,
    }


def measure_decode_loop(
    case: dict[str, Any],
    inputs: dict[str, Any],
    *,
    steps: int,
    reps: int,
) -> dict[str, Any]:
    """Time an incremental decode loop.  Each step appends ``Q`` new tokens
    per row and runs one attention step over ``Q`` queries, where ``Q`` is the
    scenario ``query_len`` (1 for plain decode, 4 for speculative
    verification blocks).  The VMM cache starts with the shared prefix and
    initial suffix populated; reference baselines use a preallocated dense
    per-row KV cache and a shared-prefix cache that cats prefix and suffix
    every step."""
    B = int(case["batch_size"])
    P = int(case["prefix_len"])
    S = int(case["suffix_len"])
    Hkv = int(case["kv_heads"])
    Hq = int(case["q_heads"])
    D = int(case["head_dim"])
    T = P + S
    block = int(case["block_size"])
    Q = int(case.get("query_len", 1))
    stream = steps * Q
    scale = 1.0 / math.sqrt(D)
    device = inputs["device"]
    dtype = inputs["dtype"]
    enable_gqa = Hq != Hkv
    torch.manual_seed(17)
    k_steps = [
        torch.randn(B, Hkv, Q, D, device=device, dtype=dtype) * 0.2
        for _ in range(steps)
    ]
    v_steps = [
        torch.randn(B, Hkv, Q, D, device=device, dtype=dtype) * 0.2
        for _ in range(steps)
    ]
    q_steps = [
        torch.randn(B, Hq, Q, D, device=device, dtype=dtype) * 0.3
        for _ in range(steps)
    ]
    k_steps_tp = [to_tp(tensor) for tensor in k_steps]
    v_steps_tp = [to_tp(tensor) for tensor in v_steps]
    q_steps_tp = [to_tp(tensor) for tensor in q_steps]
    extra_pages = (stream + block - 1) // block + 1

    # Warm the kernels and VMM plans on a throwaway cache.
    warm_cache = make_vmm_cache(
        case, inputs, include_suffix=True, extra_pages=extra_pages
    )
    for i in range(min(3, steps)):
        warm_cache.append(k_steps_tp[i], v_steps_tp[i])
        warm_cache.attention(
            q_steps_tp[i], scale=scale, window_size=(-1, 0),
            max_k=T + stream,
        )
    torch.cuda.synchronize()
    del warm_cache

    vmm_samples: list[float] = []
    vmm_last_out = None
    vmm_last_mapped = 0
    for _ in range(reps):
        cache = make_vmm_cache(
            case, inputs, include_suffix=True, extra_pages=extra_pages
        )
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = None
        for i in range(steps):
            cache.append(k_steps_tp[i], v_steps_tp[i])
            out = cache.attention(
                q_steps_tp[i], scale=scale, window_size=(-1, 0),
                max_k=T + stream,
            )
        end.record()
        torch.cuda.synchronize()
        vmm_samples.append(float(start.elapsed_time(end)))
        vmm_last_out = to_ref(out).clone()
        vmm_last_mapped = int(cache.mapped_bytes)
        del cache

    # Preallocated dense per-row KV cache baseline.
    max_t = T + stream
    k_dense = torch.empty(B, Hkv, max_t, D, device=device, dtype=dtype)
    v_dense = torch.empty_like(k_dense)
    k_dense[:, :, :T].copy_(
        torch.cat(
            [inputs["k_prefix"].expand(B, -1, -1, -1), inputs["k_suffix"]],
            dim=2,
        )
    )
    v_dense[:, :, :T].copy_(
        torch.cat(
            [inputs["v_prefix"].expand(B, -1, -1, -1), inputs["v_suffix"]],
            dim=2,
        )
    )
    for i in range(min(3, steps)):
        reference_sdpa(
            q_steps[i], k_dense[:, :, :T], v_dense[:, :, :T],
            query_len=Q, seq_len=T, scale=scale, enable_gqa=enable_gqa,
        )
    dense_samples: list[float] = []
    dense_last_out = None
    for _ in range(reps):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = None
        for i in range(steps):
            pos = T + i * Q
            k_dense[:, :, pos : pos + Q].copy_(k_steps[i])
            v_dense[:, :, pos : pos + Q].copy_(v_steps[i])
            out = reference_sdpa(
                q_steps[i],
                k_dense[:, :, : pos + Q],
                v_dense[:, :, : pos + Q],
                query_len=Q,
                seq_len=pos + Q,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        end.record()
        torch.cuda.synchronize()
        dense_samples.append(float(start.elapsed_time(end)))
        dense_last_out = out.clone()
    dense_static_bytes = int(
        2 * B * Hkv * max_t * D * torch.empty((), dtype=dtype).element_size()
    )

    # Shared-prefix baseline that cats prefix and suffix every step.
    max_s = S + stream
    k_suffix_buf = torch.empty(B, Hkv, max_s, D, device=device, dtype=dtype)
    v_suffix_buf = torch.empty_like(k_suffix_buf)
    k_suffix_buf[:, :, :S].copy_(inputs["k_suffix"])
    v_suffix_buf[:, :, :S].copy_(inputs["v_suffix"])
    k_pre = inputs["k_prefix"].expand(B, -1, -1, -1)
    v_pre = inputs["v_prefix"].expand(B, -1, -1, -1)
    for i in range(min(3, steps)):
        k_cat = torch.cat([k_pre, k_suffix_buf[:, :, :S]], dim=2)
        v_cat = torch.cat([v_pre, v_suffix_buf[:, :, :S]], dim=2)
        reference_sdpa(
            q_steps[i], k_cat, v_cat,
            query_len=Q, seq_len=T, scale=scale, enable_gqa=enable_gqa,
        )
    cat_samples: list[float] = []
    for _ in range(reps):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for i in range(steps):
            pos = S + i * Q
            k_suffix_buf[:, :, pos : pos + Q].copy_(k_steps[i])
            v_suffix_buf[:, :, pos : pos + Q].copy_(v_steps[i])
            k_cat = torch.cat([k_pre, k_suffix_buf[:, :, : pos + Q]], dim=2)
            v_cat = torch.cat([v_pre, v_suffix_buf[:, :, : pos + Q]], dim=2)
            reference_sdpa(
                q_steps[i], k_cat, v_cat,
                query_len=Q, seq_len=P + pos + Q, scale=scale,
                enable_gqa=enable_gqa,
            )
        end.record()
        torch.cuda.synchronize()
        cat_samples.append(float(start.elapsed_time(end)))

    def loop_stats(samples: list[float]) -> dict[str, Any]:
        median_ms = float(statistics.median(samples))
        return {
            "median_ms": median_ms,
            "min_ms": float(min(samples)),
            "samples_ms": [float(value) for value in samples],
            "us_per_step": float(median_ms / steps * 1000.0),
            "steps_per_second": float(steps / (median_ms / 1000.0)),
            "tokens_per_second": float(stream / (median_ms / 1000.0)),
        }

    vmm_loop = loop_stats(vmm_samples)
    dense_loop = loop_stats(dense_samples)
    cat_loop = loop_stats(cat_samples)
    return {
        "steps": steps,
        "reps": reps,
        "batch_size": B,
        "tokens_per_step": Q,
        "total_tokens_per_row": stream,
        "vmm": {
            **vmm_loop,
            "mapped_bytes_after": vmm_last_mapped,
        },
        "reference_dense_static": {
            **dense_loop,
            "kv_cache_bytes": dense_static_bytes,
        },
        "reference_shared_cat": cat_loop,
        "vmm_over_dense_latency_ratio": float(
            vmm_loop["median_ms"] / max(dense_loop["median_ms"], 1e-9)
        ),
        "vmm_over_shared_cat_latency_ratio": float(
            vmm_loop["median_ms"] / max(cat_loop["median_ms"], 1e-9)
        ),
        "speedup_over_dense": float(
            dense_loop["median_ms"] / max(vmm_loop["median_ms"], 1e-9)
        ),
        "speedup_over_shared_cat": float(
            cat_loop["median_ms"] / max(vmm_loop["median_ms"], 1e-9)
        ),
        "output_error_vs_dense": error_metrics(vmm_last_out, dense_last_out),
    }

def run_scenario(
    case: dict[str, Any],
    *,
    reps: int,
    warmup: int,
    skip_reference: bool,
    loop_steps: int = 128,
    loop_reps: int = 3,
) -> dict[str, Any]:
    inputs = make_inputs(case)
    B = int(case["batch_size"])
    P = int(case["prefix_len"])
    S = int(case["suffix_len"])
    Hkv = int(case["kv_heads"])
    Hq = int(case["q_heads"])
    D = int(case["head_dim"])
    T = P + S
    Q = int(case.get("query_len", 1))
    scale = 1.0 / math.sqrt(D)
    itemsize = int(torch.empty((), dtype=inputs["dtype"]).element_size())

    cache = make_vmm_cache(case, inputs, include_suffix=True)
    query_tp = to_tp(inputs["query"])
    vmm_out = to_ref(
        cache.attention(query_tp, scale=scale, window_size=(-1, 0), max_k=T)
    ).clone()
    torch.cuda.synchronize()

    vmm_allocated_pages = int(cache.allocated_pages(0))
    vmm_page_bytes = int(cache.page_bytes)
    vmm_physical_bytes = vmm_allocated_pages * 2 * vmm_page_bytes
    vmm_mapped_bytes = int(cache.mapped_bytes)
    vmm_virtual_bytes = int(cache.virtual_bytes)
    page_table = cache.block_table(0).cpu().tolist()
    shared_prefix_table = all(
        page_table[row][: (P + int(case["block_size"]) - 1) // int(case["block_size"])]
        == page_table[0][: (P + int(case["block_size"]) - 1) // int(case["block_size"])]
        for row in range(1, B)
    )

    dense_bytes_theoretical = int(2 * B * Hkv * T * D * itemsize)
    shared_raw_bytes = int(
        2 * (1 * Hkv * P * D + B * Hkv * S * D) * itemsize
    )

    fork_vmm = measure_vmm_fork(case, inputs)
    fork_ref = measure_ref_fork(case, inputs)

    decode_vmm = time_cuda_callable(
        lambda: cache.attention(
            query_tp, scale=scale, window_size=(-1, 0), max_k=T
        ),
        warmup=warmup,
        reps=reps,
    )

    result: dict[str, Any] = {
        "name": case["name"],
        "config": {
            "batch_size": B,
            "prefix_len": P,
            "suffix_len": S,
            "seq_len": T,
            "query_len": Q,
            "kv_heads": Hkv,
            "q_heads": Hq,
            "head_dim": D,
            "block_size": int(case["block_size"]),
            "dtype": "float16",
        },
        "memory": {
            "vmm_mapped_bytes": vmm_mapped_bytes,
            "vmm_physical_kv_bytes": int(vmm_physical_bytes),
            "vmm_virtual_bytes": vmm_virtual_bytes,
            "vmm_allocated_pages": vmm_allocated_pages,
            "vmm_page_bytes": vmm_page_bytes,
            "vmm_partial_prefix_shared": bool(shared_prefix_table),
            "reference_dense_bytes_theoretical": dense_bytes_theoretical,
            "reference_shared_prefix_raw_bytes": shared_raw_bytes,
            "reference_dense_over_vmm_ratio": float(
                dense_bytes_theoretical / max(vmm_mapped_bytes, 1)
            ),
            "reference_dense_over_shared_ratio": float(
                dense_bytes_theoretical / max(shared_raw_bytes, 1)
            ),
            "vmm_over_shared_raw_ratio": float(
                vmm_mapped_bytes / max(shared_raw_bytes, 1)
            ),
        },
        "fork": {
            "vmm": fork_vmm,
            "reference": fork_ref,
            "vmm_latency_ratio": float(
                fork_vmm["median_ms"] / max(fork_ref["median_ms"], 1e-9)
            ),
        },
        "decode_attention": {
            "vmm": decode_vmm,
        },
    }

    if not skip_reference:
        k_dense, v_dense, dense_measured = build_reference_dense(inputs)
        result["memory"]["reference_dense_bytes_measured"] = dense_measured
        reference_out = reference_sdpa(
            inputs["query"],
            k_dense,
            v_dense,
            query_len=Q,
            seq_len=T,
            scale=scale,
            enable_gqa=(Hq != Hkv),
        )
        result["numerical"] = {
            "vmm_vs_reference_dense": error_metrics(vmm_out, reference_out),
        }

        dense_decode = time_cuda_callable(
            lambda: reference_sdpa(
                inputs["query"],
                k_dense,
                v_dense,
                query_len=Q,
                seq_len=T,
                scale=scale,
                enable_gqa=(Hq != Hkv),
            ),
            warmup=warmup,
            reps=reps,
        )
        k_prefix_expanded = inputs["k_prefix"].expand(
            B, -1, -1, -1
        )
        v_prefix_expanded = inputs["v_prefix"].expand(
            B, -1, -1, -1
        )

        def shared_cat_attention() -> torch.Tensor:
            k_cat = torch.cat([k_prefix_expanded, inputs["k_suffix"]], dim=2)
            v_cat = torch.cat([v_prefix_expanded, inputs["v_suffix"]], dim=2)
            return reference_sdpa(
                inputs["query"],
                k_cat,
                v_cat,
                query_len=Q,
                seq_len=T,
                scale=scale,
                enable_gqa=(Hq != Hkv),
            )

        shared_cat_out = shared_cat_attention()
        result["numerical"]["reference_shared_cat_vs_dense"] = error_metrics(
            shared_cat_out, reference_out
        )
        shared_cat_decode = time_cuda_callable(
            shared_cat_attention, warmup=warmup, reps=reps
        )
        result["decode_attention"].update(
            {
                "reference_dense_sdpa": dense_decode,
                "reference_shared_cat_sdpa": shared_cat_decode,
                "vmm_over_dense_latency_ratio": float(
                    decode_vmm["median_ms"]
                    / max(dense_decode["median_ms"], 1e-9)
                ),
                "vmm_over_shared_cat_latency_ratio": float(
                    decode_vmm["median_ms"]
                    / max(shared_cat_decode["median_ms"], 1e-9)
                ),
                "shared_cat_over_dense_latency_ratio": float(
                    shared_cat_decode["median_ms"]
                    / max(dense_decode["median_ms"], 1e-9)
                ),
            }
        )

        out_before_offload = reference_sdpa(
            inputs["query"],
            k_dense,
            v_dense,
            query_len=Q,
            seq_len=T,
            scale=scale,
            enable_gqa=(Hq != Hkv),
        ).clone()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free_before, _ = torch.cuda.mem_get_info()
        start = time.perf_counter()
        k_host = k_dense.cpu()
        v_host = v_dense.cpu()
        torch.cuda.synchronize()
        offload_ms = (time.perf_counter() - start) * 1000.0
        host_bytes = int(
            k_host.numel() * k_host.element_size()
            + v_host.numel() * v_host.element_size()
        )
        del k_dense, v_dense
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free_after, _ = torch.cuda.mem_get_info()
        start = time.perf_counter()
        k_reloaded = k_host.to(inputs["device"])
        v_reloaded = v_host.to(inputs["device"])
        torch.cuda.synchronize()
        reload_ms = (time.perf_counter() - start) * 1000.0
        out_after_offload = reference_sdpa(
            inputs["query"],
            k_reloaded,
            v_reloaded,
            query_len=Q,
            seq_len=T,
            scale=scale,
            enable_gqa=(Hq != Hkv),
        )
        offload_error = error_metrics(out_after_offload, out_before_offload)
        reference_offload = {
            "reference_host_bytes": host_bytes,
            "reference_gpu_free_delta_bytes": int(free_after - free_before),
            "reference_offload_ms": float(offload_ms),
            "reference_reload_ms": float(reload_ms),
            "reload_output_error": offload_error,
        }
        del k_host, v_host, k_reloaded, v_reloaded
        del out_before_offload, out_after_offload, reference_out, shared_cat_out
        torch.cuda.empty_cache()
        vmm_suspend = run_vmm_suspend_resume(
            cache, query_tp, scale=scale, max_k=T
        )
        reference_offload["host_bytes_ratio"] = float(
            reference_offload["reference_host_bytes"]
            / max(vmm_suspend["vmm_host_snapshot_bytes"], 1)
        )
        reference_offload["vmm_suspend_speedup"] = float(
            reference_offload["reference_offload_ms"]
            / max(vmm_suspend["vmm_suspend"]["median_ms"], 1e-9)
        )
        reference_offload["vmm_resume_speedup"] = float(
            reference_offload["reference_reload_ms"]
            / max(vmm_suspend["vmm_resume"]["median_ms"], 1e-9)
        )
        result["suspend_resume"] = {
            "vmm": vmm_suspend,
            "reference": reference_offload,
        }
    else:
        result["suspend_resume"] = {
            "vmm": run_vmm_suspend_resume(
                cache, query_tp, scale=scale, max_k=T
            )
        }

    if not skip_reference and loop_steps > 0:
        torch.cuda.empty_cache()
        result["decode_loop"] = measure_decode_loop(
            case, inputs, steps=loop_steps, reps=loop_reps
        )

    del cache, query_tp, vmm_out
    del inputs
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--reps", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--filter", default="")
    parser.add_argument(
        "--loop-steps",
        type=int,
        default=128,
        help="incremental single-token decode steps per loop (0 disables)",
    )
    parser.add_argument(
        "--loop-reps",
        type=int,
        default=5,
        help="repetitions of the incremental decode loop",
    )
    parser.add_argument(
        "--skip-reference",
        action="store_true",
        help="only measure the VMM side (for debugging)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    torch.cuda.init()
    scenarios = [
        case
        for case in SCENARIOS
        if not args.filter or args.filter in case["name"]
    ]
    report: dict[str, Any] = {
        "reference_framework": torch.__version__,
        "tensorplay_version": tp.__version__,
        "device": torch.cuda.get_device_name(0),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "reps": args.reps,
        "warmup": args.warmup,
        "scenarios": [],
    }
    for case in scenarios:
        print(f"== {case['name']} ==", flush=True)
        result = run_scenario(
            case,
            reps=args.reps,
            warmup=args.warmup,
            skip_reference=args.skip_reference,
            loop_steps=args.loop_steps,
            loop_reps=args.loop_reps,
        )
        report["scenarios"].append(result)
        mem = result["memory"]
        print(
            f"  memory: vmm={mem['vmm_mapped_bytes'] / 2**20:.1f} MiB "
            f"dense={mem['reference_dense_bytes_theoretical'] / 2**20:.1f} MiB "
            f"ratio={mem['reference_dense_over_vmm_ratio']:.2f}x",
            flush=True,
        )
        print(
            f"  fork: vmm={result['fork']['vmm']['median_ms']:.3f} ms "
            f"ref={result['fork']['reference']['median_ms']:.3f} ms",
            flush=True,
        )
        print(
            f"  attention(q={result['config']['query_len']}): vmm="
            f"{result['decode_attention']['vmm']['median_ms']:.3f} ms",
            flush=True,
        )
        if "reference_dense_sdpa" in result["decode_attention"]:
            print(
                "  decode ref dense="
                f"{result['decode_attention']['reference_dense_sdpa']['median_ms']:.3f} ms "
                "shared-cat="
                f"{result['decode_attention']['reference_shared_cat_sdpa']['median_ms']:.3f} ms",
                flush=True,
            )
            suspend = result["suspend_resume"]
            print(
                "  suspend: vmm="
                f"{suspend['vmm']['vmm_suspend']['median_ms']:.3f} ms "
                "ref="
                f"{suspend['reference']['reference_offload_ms']:.3f} ms; "
                "host bytes ratio="
                f"{suspend['reference']['host_bytes_ratio']:.2f}x",
                flush=True,
            )
        if "decode_loop" in result:
            loop = result["decode_loop"]
            print(
                f"  decode loop ({loop['steps']} steps x q="
                f"{loop['tokens_per_step']}): vmm="
                f"{loop['vmm']['us_per_step']:.1f} us/step "
                f"dense={loop['reference_dense_static']['us_per_step']:.1f} "
                f"shared-cat={loop['reference_shared_cat']['us_per_step']:.1f} "
                f"speedup dense={loop['speedup_over_dense']:.2f}x "
                f"shared-cat={loop['speedup_over_shared_cat']:.2f}x "
                f"err={loop['output_error_vs_dense']['max_abs']:.2e}",
                flush=True,
            )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
