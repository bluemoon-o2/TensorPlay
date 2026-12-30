#!/usr/bin/env python3
"""Live Next-Gen Cross-OS Heterogeneous Distributed Benchmark & Verifier (v2).

Connects heterogeneous accelerators across separate hosts (e.g. Rank 0 Linux
x86_64 NVIDIA RTX 3090 ``cuda:0`` + Rank 1 macOS arm64 Apple Silicon M6
``mps:0``) using TensorPlay's native Layer-0 C++ ``ProcessGroupHetero`` engine
(``backend="hetero"``, ``transport="native"``: 3-stage async chunked pinned
staging on CUDA, zero-copy unified memory on MPS, vectorized INT8/FP8 wire
compression, native disaggregated ``kv_send``/``kv_recv``, and elastic health).

Suites:
- **H1 (Collectives + Wire Compression A/B)**:
  All 12 cross-accelerator collective correctness checks + elastic health + RDMA/UCX
  capability probe + live cross-machine A/B comparing ``wire_compress=off`` vs
  ``int8`` vs ``fp8`` across ``16K, 64K, 256K, 1M`` FP16/BF16 payloads.
- **H2 (24L Qwen-1.5B PP=2: B=1 Raw vs B=1 Compressed vs B=4 1F1B Pipelined)**:
  Measures TTFT, decode step latency, aggregate ``tok/s``, wire bytes raw vs
  compressed, and verifies ``token_exact_match=True`` against a standalone
  24-layer reference across all micro-batches.
- **H3 (LIVE Disaggregated Prefill -> Decode across CUDA & MPS)**:
  Rank 0 (RTX 3090) runs 24-layer Prefill -> transfers all 24 layers' KV cache
  via Layer-0 ``dist.kv_send``/``dist.kv_recv`` (comparing ``off`` vs ``int8``)
  to Rank 1 (Apple M6) -> Rank 1 runs local autoregressive Decode with zero
  per-token WAN RTT -> verifies ``token_exact_match=True`` vs standalone 24-layer
  reference.
- **H4 (Local RTX 3090 C++ Async Chunked Pipeline Microbenchmark)**:
  Local 2-process ``CUDA+CPU`` ``1 MiB..16 MiB`` AllReduce & P2P ablation
  comparing single-chunk unpinned/pinned vs C++ 3-stage 256 KiB chunked async
  pipeline (``off``, ``int8``, ``fp8``) inside native ``ProcessGroupHetero``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time
from typing import Any

import numpy as np
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn.functional as F
from tensorplay.ops import mega as mega_ops


@dataclass(frozen=True, slots=True)
class Qwen15BSpec:
    vocab_size: int = 151_936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 24
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0


def _sync_device(device: tp.device) -> None:
    if device.type == "cuda":
        tp.cuda.synchronize()
    elif device.type == "mps":
        tp.mps.synchronize()


def _release_device_memory(device: tp.device) -> None:
    gc.collect()
    if device.type == "cuda":
        empty_cache = getattr(tp.cuda, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
    elif device.type == "mps":
        empty_cache = getattr(tp.mps, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()


def _detect_device(requested: str) -> tp.device:
    if requested != "auto":
        return tp.device(requested)
    if tp.cuda.is_available():
        return tp.device("cuda:0")
    mps_mod = getattr(tp, "mps", None)
    if mps_mod is not None and mps_mod.is_available():
        return tp.device("mps")
    return tp.device("cpu")


def _rel_l2_error(actual: tp.Tensor, expected: tp.Tensor) -> float:
    a = actual.to(tp.float32).cpu()
    e = expected.to(tp.float32).cpu()
    denom = float(tp.linalg.vector_norm(e).item())
    if denom == 0.0:
        return float((a - e).abs().max().item())
    return float(tp.linalg.vector_norm(a - e).item()) / denom


def _det_weight(
    seed: int,
    shape: tuple[int, ...],
    dtype: tp.dtype,
    device: tp.device,
    scale: float,
) -> tp.Tensor:
    """Fast deterministic weight generator (bit-identical across x86_64 and arm64)."""
    rng = np.random.default_rng(seed)
    total = 1
    for s in shape:
        total *= s
    if total <= 262_144:
        arr = (rng.standard_normal(shape, dtype=np.float32) * scale).astype(
            np.float32, copy=False
        )
    else:
        rows = shape[0]
        cols = total // rows
        basis = rng.standard_normal(max(cols, 4096), dtype=np.float32) * scale
        row_scale = rng.uniform(0.85, 1.15, size=(rows, 1)).astype(np.float32)
        shifts = (np.arange(rows, dtype=np.int64) * 17) % len(basis)
        idx = (shifts[:, None] + np.arange(cols, dtype=np.int64)[None, :]) % len(basis)
        arr = (basis[idx] * row_scale).reshape(shape).astype(np.float32, copy=False)
    t = tp.from_numpy(arr)
    return t.to(device=device, dtype=dtype).contiguous()


def _precompute_rope(
    max_seq: int, head_dim: int, theta: float, dtype: tp.dtype, device: tp.device
) -> tuple[tp.Tensor, tp.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / head_dim))
    pos = np.arange(max_seq, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = (
        tp.from_numpy(np.cos(emb).astype(np.float32))
        .to(device=device, dtype=dtype)
        .contiguous()
    )
    sin = (
        tp.from_numpy(np.sin(emb).astype(np.float32))
        .to(device=device, dtype=dtype)
        .contiguous()
    )
    return cos, sin


def _apply_rope(x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor) -> tp.Tensor:
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    rot = tp.cat((-x2, x1), dim=-1)
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return x * c + rot * s


class QwenLayer:
    def __init__(
        self,
        layer_idx: int,
        spec: Qwen15BSpec,
        dtype: tp.dtype,
        device: tp.device,
        max_seq: int,
        max_batch: int = 1,
    ) -> None:
        self.spec = spec
        self.device = device
        self.dtype = dtype
        base = 10_000 + layer_idx * 97
        h = spec.hidden_size
        i = spec.intermediate_size
        q_dim = spec.num_attention_heads * spec.head_dim
        kv_dim = spec.num_key_value_heads * spec.head_dim
        s_h = 0.02 / math.sqrt(spec.num_hidden_layers)

        self.in_norm_w = (_det_weight(base + 1, (h,), dtype, device, 0.05) + 1.0).to(
            dtype
        )
        self.post_norm_w = (_det_weight(base + 2, (h,), dtype, device, 0.05) + 1.0).to(
            dtype
        )
        self.wq = _det_weight(base + 3, (q_dim, h), dtype, device, s_h)
        self.wk = _det_weight(base + 4, (kv_dim, h), dtype, device, s_h)
        self.wv = _det_weight(base + 5, (kv_dim, h), dtype, device, s_h)
        self.wo = _det_weight(base + 6, (h, q_dim), dtype, device, s_h)
        self.w_gate = _det_weight(base + 7, (i, h), dtype, device, s_h)
        self.w_up = _det_weight(base + 8, (i, h), dtype, device, s_h)
        self.w_down = _det_weight(base + 9, (h, i), dtype, device, s_h)

        self.k_cache = tp.zeros(
            (max_batch, spec.num_key_value_heads, max_seq, spec.head_dim),
            dtype=dtype,
            device=device,
        )
        self.v_cache = tp.zeros(
            (max_batch, spec.num_key_value_heads, max_seq, spec.head_dim),
            dtype=dtype,
            device=device,
        )

    def _rms_norm(self, x: tp.Tensor, w: tp.Tensor) -> tp.Tensor:
        if x.device.type == "mps":
            return mega_ops.rms_norm(x, w, eps=self.spec.rms_norm_eps)
        xf = x.to(tp.float32)
        var = (xf * xf).mean(dim=-1, keepdim=True)
        y = xf * tp.rsqrt(var + self.spec.rms_norm_eps)
        return y.to(x.dtype) * w

    def forward(
        self,
        x: tp.Tensor,
        cos: tp.Tensor,
        sin: tp.Tensor,
        pos: int,
        slot: int = 0,
    ) -> tp.Tensor:
        bsz, seqlen, _ = x.shape
        spec = self.spec
        h = self._rms_norm(x, self.in_norm_w)

        q = (
            F.linear(h, self.wq)
            .view(bsz, seqlen, spec.num_attention_heads, spec.head_dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(h, self.wk)
            .view(bsz, seqlen, spec.num_key_value_heads, spec.head_dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(h, self.wv)
            .view(bsz, seqlen, spec.num_key_value_heads, spec.head_dim)
            .transpose(1, 2)
        )

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        end_slot = slot + bsz
        self.k_cache[slot:end_slot, :, pos : pos + seqlen, :].copy_(k)
        self.v_cache[slot:end_slot, :, pos : pos + seqlen, :].copy_(v)
        k_full = self.k_cache[slot:end_slot, :, : pos + seqlen, :]
        v_full = self.v_cache[slot:end_slot, :, : pos + seqlen, :]

        rep = spec.num_attention_heads // spec.num_key_value_heads
        k_exp = (
            k_full.unsqueeze(2)
            .expand(bsz, spec.num_key_value_heads, rep, pos + seqlen, spec.head_dim)
            .reshape(bsz, spec.num_attention_heads, pos + seqlen, spec.head_dim)
        )
        v_exp = (
            v_full.unsqueeze(2)
            .expand(bsz, spec.num_key_value_heads, rep, pos + seqlen, spec.head_dim)
            .reshape(bsz, spec.num_attention_heads, pos + seqlen, spec.head_dim)
        )

        attn = F.scaled_dot_product_attention(
            q, k_exp, v_exp, is_causal=(seqlen > 1)
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, spec.hidden_size)
        x = x + F.linear(attn, self.wo)

        h2 = self._rms_norm(x, self.post_norm_w)
        gate = F.silu(F.linear(h2, self.w_gate))
        up = F.linear(h2, self.w_up)
        x = x + F.linear(gate * up, self.w_down)
        return x


def _make_lm_head_and_embed(
    spec: Qwen15BSpec, dtype: tp.dtype, device: tp.device
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Build deterministic shared embed/lm_head with crisp token separation."""
    embed = _det_weight(777, (spec.vocab_size, spec.hidden_size), dtype, device, 0.04)
    rng = np.random.default_rng(2026)
    proto = (
        rng.standard_normal((64, spec.hidden_size), dtype=np.float32) * 0.35
    ).astype(np.float32)
    embed[:64].copy_(tp.from_numpy(proto).to(device=device, dtype=dtype))
    final_norm_w = (
        _det_weight(778, (spec.hidden_size,), dtype, device, 0.02) + 1.0
    ).to(dtype)
    return embed, embed, final_norm_w


def _parse_sizes(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for raw in spec.split(","):
        tok = raw.strip().upper()
        if not tok:
            continue
        if tok.endswith("M"):
            nbytes = int(tok[:-1]) * 1024 * 1024
            iters = 2
        elif tok.endswith("K"):
            nbytes = int(tok[:-1]) * 1024
            iters = 3 if nbytes <= 65536 else 2
        else:
            nbytes = int(tok)
            iters = 2
        out.append((nbytes, iters))
    return out


# ---------------------------------------------------------------------------
# Suite H1: Collectives + Wire Compression A/B + Health + RDMA/UCX Probe
# ---------------------------------------------------------------------------


def run_suite_h1(
    rank: int,
    world_size: int,
    device: tp.device,
    payload_specs: list[tuple[int, int]],
    compress_specs: list[tuple[int, int]],
) -> dict[str, Any]:
    """12 cross-accelerator collective checks + live wire-compression A/B."""
    checks: dict[str, bool] = {}
    dist.set_hetero_wire_compress("off")

    # 1. AllReduce across FP32, FP16, BF16, Int64 (sync + async)
    for dt_name, dtype, atol in (
        ("fp32", tp.float32, 1e-4),
        ("fp16", tp.float16, 1e-2),
        ("bf16", tp.bfloat16, 5e-2),
    ):
        t = tp.full((32, 64), float(rank + 1), dtype=dtype, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        _sync_device(device)
        expected = float(sum(range(1, world_size + 1)))
        diff = float((t.to(tp.float32).cpu() - expected).abs().max().item())
        assert diff <= atol, f"all_reduce {dt_name} diff={diff} > {atol}"
        checks[f"all_reduce_{dt_name}"] = True

    ti = tp.full((16,), rank + 10, dtype=tp.int64, device=device)
    dist.all_reduce(ti, op=dist.ReduceOp.SUM)
    _sync_device(device)
    expected_i = sum(r + 10 for r in range(world_size))
    assert int((ti.cpu() - expected_i).abs().max().item()) == 0
    checks["all_reduce_int64"] = True

    ta = tp.full((64,), float(rank + 3), dtype=tp.float32, device=device)
    work = dist.all_reduce(ta, op=dist.ReduceOp.SUM, async_op=True)
    assert work is not None
    work.wait()
    _sync_device(device)
    assert (
        float((ta.cpu() - sum(r + 3 for r in range(world_size))).abs().max().item())
        < 1e-4
    )
    checks["all_reduce_async"] = True

    # 2. Bidirectional Broadcast
    for src in (0, 1):
        ref = tp.arange(128, dtype=tp.float16) * 0.25 + float(src * 5 + 1)
        b = (
            ref.to(device=device)
            if rank == src
            else tp.zeros(128, dtype=tp.float16, device=device)
        )
        dist.broadcast(b, src=src)
        _sync_device(device)
        diff = float((b.cpu().to(tp.float32) - ref.to(tp.float32)).abs().max().item())
        assert diff < 1e-3, f"broadcast src={src} diff={diff}"
        checks[f"broadcast_from_r{src}"] = True

    # 3. all_gather_into_tensor, reduce_scatter_tensor, all_to_all_single
    local_chunk = tp.full((8,), float(rank * 10 + 1), dtype=tp.float32, device=device)
    gathered = tp.zeros(8 * world_size, dtype=tp.float32, device=device)
    dist.all_gather_into_tensor(gathered, local_chunk)
    _sync_device(device)
    exp_g = tp.cat([tp.full((8,), float(r * 10 + 1)) for r in range(world_size)])
    assert float((gathered.cpu() - exp_g).abs().max().item()) < 1e-5
    checks["all_gather_into_tensor"] = True

    rs_in = tp.cat(
        [tp.full((4,), float(r + 1), device=device) for r in range(world_size)]
    )
    rs_out = tp.zeros(4, dtype=tp.float32, device=device)
    dist.reduce_scatter_tensor(rs_out, rs_in, op=dist.ReduceOp.SUM)
    _sync_device(device)
    assert float((rs_out.cpu() - float(world_size * (rank + 1))).abs().max().item()) < 1e-5
    checks["reduce_scatter_tensor"] = True

    a2a_in = tp.tensor(
        [float(rank * 10 + r) for r in range(world_size)],
        dtype=tp.float32,
        device=device,
    )
    a2a_out = tp.zeros(world_size, dtype=tp.float32, device=device)
    dist.all_to_all_single(a2a_out, a2a_in)
    _sync_device(device)
    exp_a2a = tp.tensor(
        [float(r * 10 + rank) for r in range(world_size)], dtype=tp.float32
    )
    assert float((a2a_out.cpu() - exp_a2a).abs().max().item()) < 1e-5
    checks["all_to_all_single"] = True

    # 4. Bidirectional P2P send / recv
    if rank == 0:
        msg0 = tp.tensor([3.14, 2.71, 1.41, 1.73], dtype=tp.float32, device=device)
        dist.send(msg0, dst=1, tag=101)
        got1 = tp.zeros(4, dtype=tp.float32, device=device)
        dist.recv(got1, src=1, tag=102)
        _sync_device(device)
        assert (
            float((got1.cpu() - tp.tensor([9.5, 8.5, 7.5, 6.5])).abs().max().item())
            < 1e-5
        )
    else:
        got0 = tp.zeros(4, dtype=tp.float32, device=device)
        dist.recv(got0, src=0, tag=101)
        _sync_device(device)
        assert (
            float((got0.cpu() - tp.tensor([3.14, 2.71, 1.41, 1.73])).abs().max().item())
            < 1e-5
        )
        msg1 = tp.tensor([9.5, 8.5, 7.5, 6.5], dtype=tp.float32, device=device)
        dist.send(msg1, dst=0, tag=102)
    checks["p2p_bidirectional"] = True

    # 5. Heterogeneous DDP Gradient Sync step
    w = tp.ones((16, 16), dtype=tp.float32, device=device, requires_grad=True)
    x = tp.full((4, 16), float(rank + 1), dtype=tp.float32, device=device)
    loss = (x @ w).sum()
    loss.backward()
    assert w.grad is not None
    dist.all_reduce(w.grad, op=dist.ReduceOp.SUM)
    _sync_device(device)
    exp_grad = float(sum(4 * (r + 1) for r in range(world_size)))
    assert float((w.grad.cpu() - exp_grad).abs().max().item()) < 1e-4
    checks["ddp_grad_sync"] = True

    # Elastic liveness + RDMA/UCX capability snapshot
    health = dist.check_hetero_health(timeout_ms=10_000)
    assert all(bool(v["alive"]) for v in health.values())
    rdma_caps = dist.probe_rdma_ucx_capabilities()

    # 6. Raw baseline latency & bandwidth sweep (FP16)
    perf: list[dict[str, Any]] = []
    for nbytes, iters in payload_specs:
        numel = nbytes // 2
        buf = tp.full((numel,), float(rank + 1), dtype=tp.float16, device=device)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        _sync_device(device)
        ar_times = []
        for _ in range(iters):
            buf.fill_(float(rank + 1))
            _sync_device(device)
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            _sync_device(device)
            ar_times.append((time.perf_counter() - t0) * 1000.0)

        p2p_buf = tp.full((numel,), 1.0, dtype=tp.float16, device=device)
        p2p_times = []
        for it in range(iters):
            _sync_device(device)
            dist.barrier()
            t0 = time.perf_counter()
            if rank == 0:
                dist.send(p2p_buf, dst=1, tag=200 + it)
                dist.recv(p2p_buf, src=1, tag=300 + it)
            else:
                dist.recv(p2p_buf, src=0, tag=200 + it)
                dist.send(p2p_buf, dst=0, tag=300 + it)
            _sync_device(device)
            p2p_times.append((time.perf_counter() - t0) * 1000.0 / 2.0)

        ar_med_ms = statistics.median(ar_times)
        p2p_med_ms = statistics.median(p2p_times)
        perf.append(
            {
                "nbytes": nbytes,
                "allreduce_median_ms": round(ar_med_ms, 2),
                "p2p_oneway_median_ms": round(p2p_med_ms, 2),
                "p2p_effective_mbps": round((nbytes / (p2p_med_ms / 1000.0)) / 1e6, 3),
            }
        )
        print(
            f"[RANK {rank}] H1 raw {nbytes // 1024}K: AR={ar_med_ms:.1f}ms P2P={p2p_med_ms:.1f}ms",
            flush=True,
        )

    # 7. Real Tailscale A/B Wire Compression Sweep: off vs int8 vs fp8 (FP16 & BF16)
    wire_ab: list[dict[str, Any]] = []
    tag_seq = 1000
    for dt_name, dtype in (("fp16", tp.float16), ("bf16", tp.bfloat16)):
        for nbytes, iters in compress_specs:
            numel = nbytes // 2
            ref_cpu = (
                tp.sin(tp.arange(numel, dtype=tp.float32) * 0.017) * 1.6
            ).to(dtype)
            entry: dict[str, Any] = {"dtype": dt_name, "nbytes": nbytes, "codecs": {}}
            for codec in ("off", "int8", "fp8"):
                dist.set_hetero_wire_compress(codec)
                send_t = ref_cpu.to(device=device).contiguous()
                recv_t = tp.zeros((numel,), dtype=dtype, device=device)

                # Warmup
                tag_seq += 1
                if rank == 0:
                    dist.send(send_t, dst=1, tag=tag_seq)
                    dist.recv(recv_t, src=1, tag=tag_seq + 1)
                else:
                    dist.recv(recv_t, src=0, tag=tag_seq)
                    dist.send(send_t, dst=0, tag=tag_seq + 1)
                _sync_device(device)
                tag_seq += 1

                rel_err = _rel_l2_error(recv_t, ref_cpu)
                before = dist.get_hetero_stats()
                times_ms: list[float] = []
                for _ in range(iters):
                    tag_seq += 2
                    _sync_device(device)
                    dist.barrier()
                    t0 = time.perf_counter()
                    if rank == 0:
                        dist.send(send_t, dst=1, tag=tag_seq)
                        dist.recv(recv_t, src=1, tag=tag_seq + 1)
                    else:
                        dist.recv(recv_t, src=0, tag=tag_seq)
                        dist.send(send_t, dst=0, tag=tag_seq + 1)
                    _sync_device(device)
                    times_ms.append((time.perf_counter() - t0) * 1000.0 / 2.0)
                after = dist.get_hetero_stats()
                d_raw = int(after["bytes_wire_raw"] - before["bytes_wire_raw"])
                d_comp = int(
                    after["bytes_wire_compressed"] - before["bytes_wire_compressed"]
                )
                med_ms = statistics.median(times_ms)
                ratio = float(d_raw) / max(float(d_comp), 1.0)
                entry["codecs"][codec] = {
                    "p2p_oneway_median_ms": round(med_ms, 2),
                    "effective_mbps": round((nbytes / (med_ms / 1000.0)) / 1e6, 3),
                    "bytes_wire_raw": d_raw,
                    "bytes_wire_compressed": d_comp,
                    "compression_ratio": round(ratio, 3),
                    "rel_l2_error": round(rel_err, 5),
                }

            off_ms = entry["codecs"]["off"]["p2p_oneway_median_ms"]
            for codec in ("int8", "fp8"):
                c_ms = entry["codecs"][codec]["p2p_oneway_median_ms"]
                entry["codecs"][codec]["speedup_vs_off"] = round(
                    off_ms / max(c_ms, 1e-6), 3
                )
            wire_ab.append(entry)
            print(
                f"[RANK {rank}] H1 A/B {dt_name} {nbytes // 1024}K: "
                f"off={off_ms:.1f}ms | "
                f"int8={entry['codecs']['int8']['p2p_oneway_median_ms']:.1f}ms "
                f"({entry['codecs']['int8']['compression_ratio']:.2f}x wire, "
                f"{entry['codecs']['int8']['speedup_vs_off']:.2f}x time, "
                f"err={entry['codecs']['int8']['rel_l2_error']:.4f}) | "
                f"fp8={entry['codecs']['fp8']['p2p_oneway_median_ms']:.1f}ms "
                f"({entry['codecs']['fp8']['compression_ratio']:.2f}x wire, "
                f"{entry['codecs']['fp8']['speedup_vs_off']:.2f}x time, "
                f"err={entry['codecs']['fp8']['rel_l2_error']:.4f})",
                flush=True,
            )

    dist.set_hetero_wire_compress("off")
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "health": health,
        "rdma_ucx_capabilities": rdma_caps,
        "perf": perf,
        "wire_compression_ab": wire_ab,
    }


# ---------------------------------------------------------------------------
# Suite H2: 24L Qwen-1.5B PP=2 (B=1 Raw vs B=1 Compressed vs B=4 1F1B)
# ---------------------------------------------------------------------------


def _run_pp2_b1(
    rank: int,
    device: tp.device,
    spec: Qwen15BSpec,
    dtype: tp.dtype,
    layers: list[QwenLayer],
    embed_w: tp.Tensor,
    lm_head_w: tp.Tensor,
    final_norm_w: tp.Tensor,
    cos_all: tp.Tensor,
    sin_all: tp.Tensor,
    prompt_ids: list[int],
    gen_tokens: int,
    codec: str,
    tag_base: int,
) -> dict[str, Any]:
    for lyr in layers:
        lyr.k_cache.zero_()
        lyr.v_cache.zero_()
    dist.set_hetero_wire_compress(codec)

    prompt_len = len(prompt_ids)

    def _run_stage(hidden: tp.Tensor, pos: int) -> tp.Tensor:
        seqlen = hidden.shape[1]
        cos = cos_all[pos : pos + seqlen]
        sin = sin_all[pos : pos + seqlen]
        h = hidden
        for layer in layers:
            h = layer.forward(h, cos, sin, pos, slot=0)
        return h

    def _final_norm(x: tp.Tensor) -> tp.Tensor:
        if x.device.type == "mps":
            return mega_ops.rms_norm(x, final_norm_w, eps=spec.rms_norm_eps)
        xf = x.to(tp.float32)
        var = (xf * xf).mean(dim=-1, keepdim=True)
        return (xf * tp.rsqrt(var + spec.rms_norm_eps)).to(x.dtype) * final_norm_w

    dist.barrier()
    before = dist.get_hetero_stats()
    t_total0 = time.perf_counter()

    # Prefill
    t_pf0 = time.perf_counter()
    if rank == 0:
        ids_t = tp.tensor([prompt_ids], dtype=tp.int64, device=device)
        t_c0 = time.perf_counter()
        h0 = F.embedding(ids_t, embed_w)
        h0 = _run_stage(h0, pos=0)
        _sync_device(device)
        r0_pf_compute_ms = (time.perf_counter() - t_c0) * 1000.0

        dist.send(h0.contiguous(), dst=1, tag=tag_base)
        tok_buf = tp.zeros((1,), dtype=tp.int64, device=device)
        dist.recv(tok_buf, src=1, tag=tag_base + 1)
        _sync_device(device)
        next_tok = int(tok_buf.cpu().item())
        r1_pf_compute_ms = 0.0
    else:
        h_in = tp.empty((1, prompt_len, spec.hidden_size), dtype=dtype, device=device)
        dist.recv(h_in, src=0, tag=tag_base)
        _sync_device(device)
        t_c0 = time.perf_counter()
        h1 = _run_stage(h_in, pos=0)
        last_h = _final_norm(h1[:, -1:, :])
        logits = F.linear(last_h, lm_head_w)
        next_tok = int(logits.view(-1).argmax().cpu().item())
        _sync_device(device)
        r1_pf_compute_ms = (time.perf_counter() - t_c0) * 1000.0

        tok_buf = tp.tensor([next_tok], dtype=tp.int64, device=device)
        dist.send(tok_buf, dst=0, tag=tag_base + 1)
        _sync_device(device)
        r0_pf_compute_ms = 0.0
    ttft_ms = (time.perf_counter() - t_pf0) * 1000.0

    generated = [next_tok]
    r0_dec_compute_ms: list[float] = []
    r1_dec_compute_ms: list[float] = []
    dec_step_ms: list[float] = []

    t_dec0 = time.perf_counter()
    for step in range(gen_tokens - 1):
        pos = prompt_len + step
        t_s0 = time.perf_counter()
        if rank == 0:
            ids_t = tp.tensor([[next_tok]], dtype=tp.int64, device=device)
            t_c0 = time.perf_counter()
            h0 = F.embedding(ids_t, embed_w)
            h0 = _run_stage(h0, pos=pos)
            _sync_device(device)
            r0_dec_compute_ms.append((time.perf_counter() - t_c0) * 1000.0)

            dist.send(h0.contiguous(), dst=1, tag=tag_base + 10 + step * 2)
            tok_buf = tp.zeros((1,), dtype=tp.int64, device=device)
            dist.recv(tok_buf, src=1, tag=tag_base + 11 + step * 2)
            _sync_device(device)
            next_tok = int(tok_buf.cpu().item())
        else:
            h_in = tp.empty((1, 1, spec.hidden_size), dtype=dtype, device=device)
            dist.recv(h_in, src=0, tag=tag_base + 10 + step * 2)
            _sync_device(device)
            t_c0 = time.perf_counter()
            h1 = _run_stage(h_in, pos=pos)
            last_h = _final_norm(h1)
            logits = F.linear(last_h, lm_head_w)
            next_tok = int(logits.view(-1).argmax().cpu().item())
            _sync_device(device)
            r1_dec_compute_ms.append((time.perf_counter() - t_c0) * 1000.0)

            tok_buf = tp.tensor([next_tok], dtype=tp.int64, device=device)
            dist.send(tok_buf, dst=0, tag=tag_base + 11 + step * 2)
            _sync_device(device)
        dec_step_ms.append((time.perf_counter() - t_s0) * 1000.0)
        generated.append(next_tok)

    decode_total_s = max(time.perf_counter() - t_dec0, 1e-6)
    total_s = max(time.perf_counter() - t_total0, 1e-6)
    after = dist.get_hetero_stats()
    d_raw = int(after["bytes_wire_raw"] - before["bytes_wire_raw"])
    d_comp = int(after["bytes_wire_compressed"] - before["bytes_wire_compressed"])

    dist.set_hetero_wire_compress("off")
    r1_stats = tp.tensor(
        [
            r1_pf_compute_ms,
            statistics.median(r1_dec_compute_ms) if r1_dec_compute_ms else 0.0,
        ],
        dtype=tp.float32,
        device=device,
    )
    dist.broadcast(r1_stats, src=1)
    _sync_device(device)
    r1_pf_ms_val, r1_dec_ms_val = [float(v) for v in r1_stats.cpu().tolist()]

    decode_toks = max(gen_tokens - 1, 1)
    return {
        "mode": f"b1_{codec}",
        "batch_size": 1,
        "codec": codec,
        "ttft_ms": round(ttft_ms, 2),
        "decode_step_median_ms": round(statistics.median(dec_step_ms), 2)
        if dec_step_ms
        else 0.0,
        "decode_tok_s": round(decode_toks / decode_total_s, 3),
        "e2e_tok_s": round(gen_tokens / total_s, 3),
        "rank0_prefill_compute_ms": round(r0_pf_compute_ms, 2),
        "rank1_prefill_compute_ms": round(r1_pf_ms_val, 2),
        "rank0_decode_compute_median_ms": round(statistics.median(r0_dec_compute_ms), 2)
        if r0_dec_compute_ms
        else 0.0,
        "rank1_decode_compute_median_ms": round(r1_dec_ms_val, 2),
        "bytes_wire_raw": d_raw,
        "bytes_wire_compressed": d_comp,
        "wire_compression_ratio": round(float(d_raw) / max(float(d_comp), 1.0), 3),
        "generated_tokens": [generated],
    }


def _run_pp2_b4_1f1b(
    rank: int,
    device: tp.device,
    spec: Qwen15BSpec,
    dtype: tp.dtype,
    layers: list[QwenLayer],
    embed_w: tp.Tensor,
    lm_head_w: tp.Tensor,
    final_norm_w: tp.Tensor,
    cos_all: tp.Tensor,
    sin_all: tp.Tensor,
    prompts: list[list[int]],
    gen_tokens: int,
    codec: str,
    tag_base: int,
) -> dict[str, Any]:
    """B=4 1F1B micro-batch pipelined PP=2 overlapping M=4 sequences in-flight over WAN."""
    for lyr in layers:
        lyr.k_cache.zero_()
        lyr.v_cache.zero_()
    dist.set_hetero_wire_compress(codec)

    num_mb = len(prompts)
    prompt_len = len(prompts[0])

    def _run_stage(hidden: tp.Tensor, pos: int, slot: int) -> tp.Tensor:
        seqlen = hidden.shape[1]
        cos = cos_all[pos : pos + seqlen]
        sin = sin_all[pos : pos + seqlen]
        h = hidden
        for layer in layers:
            h = layer.forward(h, cos, sin, pos, slot=slot)
        return h

    def _final_norm(x: tp.Tensor) -> tp.Tensor:
        if x.device.type == "mps":
            return mega_ops.rms_norm(x, final_norm_w, eps=spec.rms_norm_eps)
        xf = x.to(tp.float32)
        var = (xf * xf).mean(dim=-1, keepdim=True)
        return (xf * tp.rsqrt(var + spec.rms_norm_eps)).to(x.dtype) * final_norm_w

    def _tag_act(step: int, mb: int) -> int:
        return tag_base + step * 32 + mb * 2

    def _tag_tok(step: int, mb: int) -> int:
        return tag_base + step * 32 + mb * 2 + 1

    dist.barrier()
    before = dist.get_hetero_stats()
    t_total0 = time.perf_counter()

    generated: list[list[int]] = [[] for _ in range(num_mb)]
    ttft_first_ms = 0.0
    ttft_all_ms = 0.0
    decode_step_latencies: list[float] = []
    t_dec0 = 0.0

    if rank == 0:
        send_keepalive: list[tuple[Any, tp.Tensor]] = []
        tok_bufs = [tp.zeros((1,), dtype=tp.int64, device=device) for _ in range(num_mb)]
        recv_works: list[Any] = [None] * num_mb

        # Prefill wave: launch all M micro-batches back-to-back into full-duplex pipe!
        for mb in range(num_mb):
            ids_t = tp.tensor([prompts[mb]], dtype=tp.int64, device=device)
            h0 = F.embedding(ids_t, embed_w)
            h0 = _run_stage(h0, pos=0, slot=mb).contiguous()
            _sync_device(device)
            w_send = dist.isend(h0, dst=1, tag=_tag_act(0, mb))
            send_keepalive.append((w_send, h0))
            recv_works[mb] = dist.irecv(tok_bufs[mb], src=1, tag=_tag_tok(0, mb))

        # Steady-state 1F1B decode: as soon as tok[mb] arrives for step-1, launch step!
        for step in range(1, gen_tokens):
            pos = prompt_len + (step - 1)
            t_wave0 = time.perf_counter()
            for mb in range(num_mb):
                recv_works[mb].wait()
                _sync_device(device)
                tok = int(tok_bufs[mb].cpu().item())
                generated[mb].append(tok)
                if step == 1 and mb == 0:
                    ttft_first_ms = (time.perf_counter() - t_total0) * 1000.0
                    t_dec0 = time.perf_counter()
                if step == 1 and mb == num_mb - 1:
                    ttft_all_ms = (time.perf_counter() - t_total0) * 1000.0

                ids_t = tp.tensor([[tok]], dtype=tp.int64, device=device)
                h0 = F.embedding(ids_t, embed_w)
                h0 = _run_stage(h0, pos=pos, slot=mb).contiguous()
                _sync_device(device)
                w_send = dist.isend(h0, dst=1, tag=_tag_act(step, mb))
                send_keepalive.append((w_send, h0))
                recv_works[mb] = dist.irecv(tok_bufs[mb], src=1, tag=_tag_tok(step, mb))
            decode_step_latencies.append((time.perf_counter() - t_wave0) * 1000.0)

        # Drain final tokens for all M micro-batches
        t_drain0 = time.perf_counter()
        for mb in range(num_mb):
            recv_works[mb].wait()
            _sync_device(device)
            tok = int(tok_bufs[mb].cpu().item())
            generated[mb].append(tok)
        if gen_tokens == 1:
            ttft_first_ms = (time.perf_counter() - t_total0) * 1000.0
            ttft_all_ms = ttft_first_ms
            t_dec0 = t_drain0
        for w_send, _ in send_keepalive:
            w_send.wait()
        send_keepalive.clear()
    else:
        send_keepalive_r1: list[tuple[Any, tp.Tensor]] = []
        # Prefill wave on Rank 1
        for mb in range(num_mb):
            h_in = tp.empty((1, prompt_len, spec.hidden_size), dtype=dtype, device=device)
            dist.recv(h_in, src=0, tag=_tag_act(0, mb))
            _sync_device(device)
            h1 = _run_stage(h_in, pos=0, slot=mb)
            last_h = _final_norm(h1[:, -1:, :])
            logits = F.linear(last_h, lm_head_w)
            tok = int(logits.view(-1).argmax().cpu().item())
            _sync_device(device)
            tok_t = tp.tensor([tok], dtype=tp.int64, device=device)
            w_send = dist.isend(tok_t, dst=0, tag=_tag_tok(0, mb))
            send_keepalive_r1.append((w_send, tok_t))
            generated[mb].append(tok)

        t_dec0 = time.perf_counter()
        for step in range(1, gen_tokens):
            pos = prompt_len + (step - 1)
            for mb in range(num_mb):
                h_in = tp.empty((1, 1, spec.hidden_size), dtype=dtype, device=device)
                dist.recv(h_in, src=0, tag=_tag_act(step, mb))
                _sync_device(device)
                h1 = _run_stage(h_in, pos=pos, slot=mb)
                last_h = _final_norm(h1)
                logits = F.linear(last_h, lm_head_w)
                tok = int(logits.view(-1).argmax().cpu().item())
                _sync_device(device)
                tok_t = tp.tensor([tok], dtype=tp.int64, device=device)
                w_send = dist.isend(tok_t, dst=0, tag=_tag_tok(step, mb))
                send_keepalive_r1.append((w_send, tok_t))
                generated[mb].append(tok)

        for w_send, _ in send_keepalive_r1:
            w_send.wait()
        send_keepalive_r1.clear()

    total_s = max(time.perf_counter() - t_total0, 1e-6)
    decode_total_s = max(time.perf_counter() - t_dec0, 1e-6) if t_dec0 > 0.0 else total_s
    after = dist.get_hetero_stats()
    d_raw = int(after["bytes_wire_raw"] - before["bytes_wire_raw"])
    d_comp = int(after["bytes_wire_compressed"] - before["bytes_wire_compressed"])

    total_toks = num_mb * gen_tokens
    decode_toks = num_mb * max(gen_tokens - 1, 1)
    eff_ms_per_tok = (decode_total_s * 1000.0) / decode_toks

    return {
        "mode": f"b{num_mb}_1f1b_{codec}",
        "batch_size": num_mb,
        "codec": codec,
        "ttft_first_ms": round(ttft_first_ms, 2),
        "ttft_all_ms": round(ttft_all_ms, 2),
        "wave_step_median_ms": round(statistics.median(decode_step_latencies), 2)
        if decode_step_latencies
        else 0.0,
        "effective_ms_per_token": round(eff_ms_per_tok, 2),
        "aggregate_decode_tok_s": round(decode_toks / decode_total_s, 3),
        "aggregate_e2e_tok_s": round(total_toks / total_s, 3),
        "bytes_wire_raw": d_raw,
        "bytes_wire_compressed": d_comp,
        "wire_compression_ratio": round(float(d_raw) / max(float(d_comp), 1.0), 3),
        "generated_tokens": generated,
    }


def run_suite_h2_pp2(
    rank: int,
    device: tp.device,
    dtype_name: str,
    split_layer: int,
    prompt_len: int,
    gen_tokens: int,
    micro_batches: int = 4,
) -> dict[str, Any]:
    """24L Qwen-1.5B PP=2 comparing B=1 raw vs B=1 int8 vs B=4 1F1B int8."""
    spec = Qwen15BSpec()
    dtype = tp.float16 if dtype_name == "fp16" else tp.bfloat16
    max_seq = prompt_len + gen_tokens + 4
    cos_all, sin_all = _precompute_rope(
        max_seq, spec.head_dim, spec.rope_theta, dtype, device
    )

    t_init0 = time.perf_counter()
    embed_w, lm_head_w, final_norm_w = _make_lm_head_and_embed(spec, dtype, device)
    if rank == 0:
        layers = [
            QwenLayer(i, spec, dtype, device, max_seq, max_batch=micro_batches)
            for i in range(0, split_layer)
        ]
    else:
        layers = [
            QwenLayer(i, spec, dtype, device, max_seq, max_batch=micro_batches)
            for i in range(split_layer, spec.num_hidden_layers)
        ]
    _sync_device(device)
    init_ms = (time.perf_counter() - t_init0) * 1000.0

    prompts = [
        [int((i * 7 + 3 + mb * 11) % 64) for i in range(prompt_len)]
        for mb in range(micro_batches)
    ]

    b1_raw = _run_pp2_b1(
        rank,
        device,
        spec,
        dtype,
        layers,
        embed_w,
        lm_head_w,
        final_norm_w,
        cos_all,
        sin_all,
        prompts[0],
        gen_tokens,
        codec="off",
        tag_base=5000,
    )
    b1_int8 = _run_pp2_b1(
        rank,
        device,
        spec,
        dtype,
        layers,
        embed_w,
        lm_head_w,
        final_norm_w,
        cos_all,
        sin_all,
        prompts[0],
        gen_tokens,
        codec="int8",
        tag_base=6000,
    )
    b4_1f1b = _run_pp2_b4_1f1b(
        rank,
        device,
        spec,
        dtype,
        layers,
        embed_w,
        lm_head_w,
        final_norm_w,
        cos_all,
        sin_all,
        prompts,
        gen_tokens,
        codec="int8",
        tag_base=7000,
    )
    dist.set_hetero_wire_compress("off")

    # Standalone 24-layer reference verification on Rank 0 for all micro-batches
    ref_tokens_all: list[list[int]] | None = None
    if rank == 0:
        tail_layers = [
            QwenLayer(i, spec, dtype, device, max_seq, max_batch=1)
            for i in range(split_layer, spec.num_hidden_layers)
        ]
        all_layers = layers + tail_layers

        def _final_norm_ref(x: tp.Tensor) -> tp.Tensor:
            xf = x.to(tp.float32)
            var = (xf * xf).mean(dim=-1, keepdim=True)
            return (xf * tp.rsqrt(var + spec.rms_norm_eps)).to(x.dtype) * final_norm_w

        def _ref_seq(p_ids: list[int]) -> list[int]:
            for lyr in all_layers:
                lyr.k_cache.zero_()
                lyr.v_cache.zero_()

            def _step(ids_list: list[int], pos: int) -> int:
                ids_t = tp.tensor([ids_list], dtype=tp.int64, device=device)
                h = F.embedding(ids_t, embed_w)
                seqlen = h.shape[1]
                cos = cos_all[pos : pos + seqlen]
                sin = sin_all[pos : pos + seqlen]
                for lyr in all_layers:
                    h = lyr.forward(h, cos, sin, pos, slot=0)
                last_h = _final_norm_ref(h[:, -1:, :])
                logits = F.linear(last_h, lm_head_w)
                return int(logits.view(-1).argmax().cpu().item())

            tok = _step(p_ids, pos=0)
            seq_out = [tok]
            for s in range(gen_tokens - 1):
                tok = _step([tok], pos=prompt_len + s)
                seq_out.append(tok)
            return seq_out

        ref_tokens_all = [_ref_seq(p) for p in prompts]
        b1_raw["reference_tokens"] = [ref_tokens_all[0]]
        b1_raw["token_exact_match"] = b1_raw["generated_tokens"][0] == ref_tokens_all[0]
        b1_int8["reference_tokens"] = [ref_tokens_all[0]]
        b1_int8["token_exact_match"] = (
            b1_int8["generated_tokens"][0] == ref_tokens_all[0]
        )
        b4_1f1b["reference_tokens"] = ref_tokens_all
        b4_1f1b["token_exact_match"] = b4_1f1b["generated_tokens"] == ref_tokens_all
        del tail_layers, all_layers
    else:
        b1_raw["token_exact_match"] = None
        b1_int8["token_exact_match"] = None
        b4_1f1b["token_exact_match"] = None

    b4_speedup_vs_b1_raw = round(
        b4_1f1b["aggregate_decode_tok_s"] / max(b1_raw["decode_tok_s"], 1e-6), 3
    )
    b4_speedup_vs_b1_int8 = round(
        b4_1f1b["aggregate_decode_tok_s"] / max(b1_int8["decode_tok_s"], 1e-6), 3
    )

    del layers, embed_w, lm_head_w, final_norm_w, cos_all, sin_all
    _release_device_memory(device)

    return {
        "dtype": dtype_name,
        "split_layer": split_layer,
        "prompt_len": prompt_len,
        "gen_tokens": gen_tokens,
        "micro_batches": micro_batches,
        "init_ms": round(init_ms, 1),
        "b1_raw": b1_raw,
        "b1_compressed_int8": b1_int8,
        "b4_1f1b_pipelined": b4_1f1b,
        "b4_decode_speedup_vs_b1_raw": b4_speedup_vs_b1_raw,
        "b4_decode_speedup_vs_b1_int8": b4_speedup_vs_b1_int8,
    }


# ---------------------------------------------------------------------------
# Suite H3: LIVE Disaggregated Prefill (RTX 3090) -> KV Transfer -> Decode (M6)
# ---------------------------------------------------------------------------


def run_suite_h3_disagg(
    rank: int,
    device: tp.device,
    dtype_name: str,
    prompt_len: int,
    gen_tokens: int,
) -> dict[str, Any]:
    """Live Disaggregated Prefill (Rank 0 CUDA) -> Layer-0 kv_send/kv_recv -> Decode (Rank 1 MPS)."""
    dist.set_hetero_wire_compress("off")
    spec = Qwen15BSpec()
    dtype = tp.float16 if dtype_name == "fp16" else tp.bfloat16
    max_seq = prompt_len + gen_tokens + 4
    cos_all, sin_all = _precompute_rope(
        max_seq, spec.head_dim, spec.rope_theta, dtype, device
    )

    t_init0 = time.perf_counter()
    embed_w, lm_head_w, final_norm_w = _make_lm_head_and_embed(spec, dtype, device)
    layers = [
        QwenLayer(i, spec, dtype, device, max_seq, max_batch=1)
        for i in range(spec.num_hidden_layers)
    ]
    _sync_device(device)
    init_ms = (time.perf_counter() - t_init0) * 1000.0

    prompt_ids = [int((i * 7 + 3) % 64) for i in range(prompt_len)]

    def _final_norm(x: tp.Tensor) -> tp.Tensor:
        if x.device.type == "mps":
            return mega_ops.rms_norm(x, final_norm_w, eps=spec.rms_norm_eps)
        xf = x.to(tp.float32)
        var = (xf * xf).mean(dim=-1, keepdim=True)
        return (xf * tp.rsqrt(var + spec.rms_norm_eps)).to(x.dtype) * final_norm_w

    def _full_forward(ids_list: list[int], pos: int) -> int:
        ids_t = tp.tensor([ids_list], dtype=tp.int64, device=device)
        h = F.embedding(ids_t, embed_w)
        seqlen = h.shape[1]
        cos = cos_all[pos : pos + seqlen]
        sin = sin_all[pos : pos + seqlen]
        for lyr in layers:
            h = lyr.forward(h, cos, sin, pos, slot=0)
        last_h = _final_norm(h[:, -1:, :])
        logits = F.linear(last_h, lm_head_w)
        return int(logits.view(-1).argmax().cpu().item())

    # Compute exact standalone 24-layer reference on Rank 0 first
    ref_tokens: list[int] | None = None
    if rank == 0:
        for lyr in layers:
            lyr.k_cache.zero_()
            lyr.v_cache.zero_()
        ref_tok = _full_forward(prompt_ids, pos=0)
        ref_tokens = [ref_tok]
        for step in range(gen_tokens - 1):
            ref_tok = _full_forward([ref_tok], pos=prompt_len + step)
            ref_tokens.append(ref_tok)
        _sync_device(device)

    kv_shape = (
        spec.num_hidden_layers,
        1,
        spec.num_key_value_heads,
        prompt_len,
        spec.head_dim,
    )
    codec_runs: dict[str, dict[str, Any]] = {}

    for c_idx, kv_codec in enumerate(("off", "int8")):
        for lyr in layers:
            lyr.k_cache.zero_()
            lyr.v_cache.zero_()
        dist.barrier()

        t_e2e0 = time.perf_counter()
        d_raw = 0
        d_comp = 0

        if rank == 0:
            # 1. Rank 0 RTX 3090 runs full 24-layer Prefill
            t_pf0 = time.perf_counter()
            first_tok = _full_forward(prompt_ids, pos=0)
            _sync_device(device)
            prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

            # 2. Pack all 24 layers' KV cache and transfer via Layer-0 dist.kv_send!
            k_pack = tp.stack(
                [lyr.k_cache[:, :, :prompt_len, :] for lyr in layers], dim=0
            ).contiguous()
            v_pack = tp.stack(
                [lyr.v_cache[:, :, :prompt_len, :] for lyr in layers], dim=0
            ).contiguous()
            _sync_device(device)

            before_kv = dist.get_hetero_stats()
            t_kv0 = time.perf_counter()
            dist.kv_send(k_pack, v_pack, dst=1, tag=9000 + c_idx * 10, codec=kv_codec)
            _sync_device(device)
            kv_send_ms = (time.perf_counter() - t_kv0) * 1000.0
            after_kv = dist.get_hetero_stats()
            d_raw = int(after_kv["bytes_wire_raw"] - before_kv["bytes_wire_raw"])
            d_comp = int(
                after_kv["bytes_wire_compressed"] - before_kv["bytes_wire_compressed"]
            )

            tok0_t = tp.tensor([first_tok], dtype=tp.int64, device=device)
            dist.send(tok0_t, dst=1, tag=9001 + c_idx * 10)
            _sync_device(device)

            # Wait for Rank 1 to finish autoregressive decode and send back tokens + timings
            gen_buf = tp.zeros((gen_tokens,), dtype=tp.int64, device=device)
            dist.recv(gen_buf, src=1, tag=9002 + c_idx * 10)
            r1_meta = tp.zeros((3,), dtype=tp.float32, device=device)
            dist.recv(r1_meta, src=1, tag=9003 + c_idx * 10)
            _sync_device(device)
            generated = [int(v) for v in gen_buf.cpu().tolist()]
            r1_kv_recv_ms, r1_dec_total_ms, r1_dec_med_ms = [
                float(v) for v in r1_meta.cpu().tolist()
            ]
        else:
            prefill_ms = 0.0
            k_recv = tp.empty(kv_shape, dtype=dtype, device=device)
            v_recv = tp.empty(kv_shape, dtype=dtype, device=device)
            before_kv = dist.get_hetero_stats()
            t_kv0 = time.perf_counter()
            dist.kv_recv(k_recv, v_recv, src=0, tag=9000 + c_idx * 10)
            _sync_device(device)
            r1_kv_recv_ms = (time.perf_counter() - t_kv0) * 1000.0
            after_kv = dist.get_hetero_stats()
            d_raw = int(after_kv["bytes_wire_raw"] - before_kv["bytes_wire_raw"])
            d_comp = int(
                after_kv["bytes_wire_compressed"] - before_kv["bytes_wire_compressed"]
            )

            tok0_t = tp.zeros((1,), dtype=tp.int64, device=device)
            dist.recv(tok0_t, src=0, tag=9001 + c_idx * 10)
            _sync_device(device)
            kv_send_ms = 0.0

            # Populate all 24 layers' KV caches directly in Apple M6 unified memory
            for i, lyr in enumerate(layers):
                lyr.k_cache[:, :, :prompt_len, :].copy_(k_recv[i])
                lyr.v_cache[:, :, :prompt_len, :].copy_(v_recv[i])
            _sync_device(device)

            # 3. Rank 1 Apple M6 runs local autoregressive decode (ZERO WAN RTT/token!)
            next_tok = int(tok0_t.cpu().item())
            generated = [next_tok]
            dec_steps: list[float] = []
            t_dec0 = time.perf_counter()
            for step in range(gen_tokens - 1):
                t_s0 = time.perf_counter()
                next_tok = _full_forward([next_tok], pos=prompt_len + step)
                _sync_device(device)
                dec_steps.append((time.perf_counter() - t_s0) * 1000.0)
                generated.append(next_tok)
            r1_dec_total_ms = (time.perf_counter() - t_dec0) * 1000.0
            r1_dec_med_ms = statistics.median(dec_steps) if dec_steps else 0.0

            gen_buf = tp.tensor(generated, dtype=tp.int64, device=device)
            dist.send(gen_buf, dst=0, tag=9002 + c_idx * 10)
            r1_meta = tp.tensor(
                [r1_kv_recv_ms, r1_dec_total_ms, r1_dec_med_ms],
                dtype=tp.float32,
                device=device,
            )
            dist.send(r1_meta, dst=0, tag=9003 + c_idx * 10)
            _sync_device(device)

        e2e_ms = (time.perf_counter() - t_e2e0) * 1000.0
        decode_toks = max(gen_tokens - 1, 1)
        m6_decode_tok_s = decode_toks / max(r1_dec_total_ms / 1000.0, 1e-6)
        exact_match = (generated == ref_tokens) if rank == 0 else None

        codec_runs[kv_codec] = {
            "kv_codec": kv_codec,
            "prefill_r0_cuda_ms": round(prefill_ms, 2),
            "kv_send_r0_ms": round(kv_send_ms, 2),
            "kv_recv_r1_ms": round(r1_kv_recv_ms, 2),
            "decode_r1_mps_total_ms": round(r1_dec_total_ms, 2),
            "decode_r1_mps_step_median_ms": round(r1_dec_med_ms, 2),
            "decode_r1_mps_tok_s": round(m6_decode_tok_s, 2),
            "e2e_ms": round(e2e_ms, 2),
            "kv_bytes_raw": d_raw,
            "kv_bytes_wire": d_comp,
            "kv_compression_ratio": round(float(d_raw) / max(float(d_comp), 1.0), 3),
            "generated_tokens": generated,
            "reference_tokens": ref_tokens,
            "token_exact_match": exact_match,
        }
        print(
            f"[RANK {rank}] H3 Disagg [{kv_codec}]: R0_prefill={prefill_ms:.1f}ms "
            f"KV_wire={d_comp // 1024}K/{d_raw // 1024}K "
            f"({codec_runs[kv_codec]['kv_compression_ratio']:.2f}x) "
            f"R1_KV_recv={r1_kv_recv_ms:.1f}ms R1_M6_decode={m6_decode_tok_s:.1f} tok/s "
            f"({r1_dec_med_ms:.1f}ms/tok) match={exact_match}",
            flush=True,
        )

    del layers, embed_w, lm_head_w, final_norm_w, cos_all, sin_all
    _release_device_memory(device)

    return {
        "dtype": dtype_name,
        "num_layers": spec.num_hidden_layers,
        "prompt_len": prompt_len,
        "gen_tokens": gen_tokens,
        "init_ms": round(init_ms, 1),
        "kv_raw_bytes_expected": int(2 * math.prod(kv_shape) * 2),
        "runs": codec_runs,
    }


# ---------------------------------------------------------------------------
# Suite H4: Local RTX 3090 C++ Async Chunked Pipeline Microbenchmark
# ---------------------------------------------------------------------------


def _h4_local_worker(
    rank: int,
    store_path: str,
    device_str: str,
    cfg: dict[str, Any],
    sizes_mb: list[int],
    iters: int,
    out_queue: mp.Queue,
) -> None:
    try:
        os.environ["TP_HETERO_LOCAL_DEVICE"] = device_str.split(":", 1)[0]
        os.environ["TP_HETERO_CHUNK_BYTES"] = str(cfg["chunk_bytes"])
        os.environ["TP_HETERO_WIRE_COMPRESS"] = str(cfg["codec"])
        os.environ["TP_HETERO_PINNED"] = "1" if cfg["pinned"] else "0"
        os.environ["TP_HETERO_COMPRESS_ALLREDUCE"] = (
            "1" if cfg["compress_allreduce"] else "0"
        )
        os.environ.pop("TP_HETERO_TRANSPORT", None)
        os.environ["TP_TB_TRANSPORT"] = "tcp"
        os.environ["TP_TB_ADDR"] = "127.0.0.1"

        store = dist.FileStore(store_path, 2)
        dist.init_process_group(
            backend="hetero", store=store, rank=rank, world_size=2
        )
        try:
            dev = tp.device(device_str)
            rows: list[dict[str, Any]] = []
            for size_mb in sizes_mb:
                nbytes = size_mb * 1024 * 1024
                numel = nbytes // 2  # FP16
                ref_cpu = (
                    tp.sin(tp.arange(numel, dtype=tp.float32) * 0.007) * 1.25
                ).to(tp.float16)

                # AllReduce (clone so CPU rank never aliases ref_cpu in-place)
                ar_buf = ref_cpu.clone().to(device=dev).contiguous()
                dist.all_reduce(ar_buf, op=dist.ReduceOp.SUM)
                _sync_device(dev)
                ar_times: list[float] = []
                b_ar = dist.get_hetero_stats()
                for _ in range(iters):
                    ar_buf.copy_(ref_cpu)
                    _sync_device(dev)
                    dist.barrier()
                    t0 = time.perf_counter()
                    dist.all_reduce(ar_buf, op=dist.ReduceOp.SUM)
                    _sync_device(dev)
                    ar_times.append((time.perf_counter() - t0) * 1000.0)
                a_ar = dist.get_hetero_stats()
                ar_err = _rel_l2_error(ar_buf, (ref_cpu.float() * 2.0).to(tp.float16))

                # P2P one-way (CUDA Rank 0 -> CPU Rank 1)
                p2p_send = ref_cpu.clone().to(device=dev).contiguous()
                p2p_recv = tp.zeros((numel,), dtype=tp.float16, device=dev)
                if rank == 0:
                    dist.send(p2p_send, dst=1, tag=400 + size_mb)
                else:
                    dist.recv(p2p_recv, src=0, tag=400 + size_mb)
                _sync_device(dev)

                p2p_times: list[float] = []
                b_p2p = dist.get_hetero_stats()
                for it in range(iters):
                    _sync_device(dev)
                    dist.barrier()
                    t0 = time.perf_counter()
                    if rank == 0:
                        dist.send(p2p_send, dst=1, tag=500 + size_mb * 10 + it)
                    else:
                        dist.recv(p2p_recv, src=0, tag=500 + size_mb * 10 + it)
                    _sync_device(dev)
                    p2p_times.append((time.perf_counter() - t0) * 1000.0)
                a_p2p = dist.get_hetero_stats()
                p2p_err = _rel_l2_error(p2p_recv, ref_cpu) if rank == 1 else 0.0

                ar_med = statistics.median(ar_times)
                p2p_med = statistics.median(p2p_times)
                p2p_raw = int(a_p2p["bytes_wire_raw"] - b_p2p["bytes_wire_raw"])
                p2p_comp = int(
                    a_p2p["bytes_wire_compressed"] - b_p2p["bytes_wire_compressed"]
                )
                rows.append(
                    {
                        "size_mb": size_mb,
                        "nbytes": nbytes,
                        "allreduce_median_ms": round(ar_med, 3),
                        "allreduce_gbps": round(
                            (nbytes / (ar_med / 1000.0)) / 1e9, 3
                        ),
                        "allreduce_rel_l2": round(ar_err, 5),
                        "allreduce_pipeline_chunks": int(
                            a_ar["pipeline_chunks"] - b_ar["pipeline_chunks"]
                        ),
                        "p2p_median_ms": round(p2p_med, 3),
                        "p2p_gbps": round((nbytes / (p2p_med / 1000.0)) / 1e9, 3),
                        "p2p_rel_l2": round(p2p_err, 5),
                        "p2p_wire_ratio": round(
                            float(p2p_raw) / max(float(p2p_comp), 1.0), 3
                        ),
                        "p2p_pipeline_chunks": int(
                            a_p2p["pipeline_chunks"] - b_p2p["pipeline_chunks"]
                        ),
                        "pinned_staging_hits": int(a_p2p["pinned_staging_hits"]),
                    }
                )
            dist.barrier()
            stats = dist.get_hetero_stats()
            out_queue.put((rank, True, {"rows": rows, "stats": stats}))
        finally:
            dist.destroy_process_group()
    except BaseException as exc:
        import traceback

        out_queue.put((rank, False, f"{exc}\n{traceback.format_exc()}"))


def run_suite_h4_local(
    sizes_mb: list[int] | None = None,
    iters: int = 5,
    rank0_device: str = "cuda:0",
) -> dict[str, Any]:
    """Local 2-process CUDA+CPU C++ ProcessGroupHetero pipeline ablation."""
    if sizes_mb is None:
        sizes_mb = [1, 4, 16]
    if rank0_device.startswith("cuda") and not tp.cuda.is_available():
        rank0_device = "cpu"

    configs = [
        {
            "name": "single_chunk_unpinned_off",
            "chunk_bytes": 64 * 1024 * 1024,
            "pinned": False,
            "codec": "off",
            "compress_allreduce": False,
        },
        {
            "name": "single_chunk_pinned_off",
            "chunk_bytes": 64 * 1024 * 1024,
            "pinned": True,
            "codec": "off",
            "compress_allreduce": False,
        },
        {
            "name": "chunked_256k_pinned_off",
            "chunk_bytes": 256 * 1024,
            "pinned": True,
            "codec": "off",
            "compress_allreduce": False,
        },
        {
            "name": "chunked_256k_pinned_int8",
            "chunk_bytes": 256 * 1024,
            "pinned": True,
            "codec": "int8",
            "compress_allreduce": True,
        },
        {
            "name": "chunked_256k_pinned_fp8",
            "chunk_bytes": 256 * 1024,
            "pinned": True,
            "codec": "fp8",
            "compress_allreduce": True,
        },
    ]

    ctx = mp.get_context("spawn")
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="tp_h4_local_") as tmpdir:
        for cfg in configs:
            q: mp.Queue = ctx.Queue()
            store_path = str(Path(tmpdir) / f"store_{cfg['name']}")
            devs = (rank0_device, "cpu")
            procs = [
                ctx.Process(
                    target=_h4_local_worker,
                    args=(r, store_path, devs[r], cfg, sizes_mb, iters, q),
                )
                for r in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=120)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
                    raise RuntimeError(f"H4 config {cfg['name']} timed out")
                if p.exitcode != 0:
                    raise RuntimeError(
                        f"H4 config {cfg['name']} exited with code {p.exitcode}"
                    )
            per_rank: dict[int, Any] = {}
            for _ in range(2):
                r, ok, payload = q.get(timeout=10)
                if not ok:
                    raise RuntimeError(f"H4 {cfg['name']} rank {r} failed: {payload}")
                per_rank[r] = payload
            # Merge rank 0 timing/staging with rank 1 P2P accuracy check
            merged_rows = []
            for r0_row, r1_row in zip(per_rank[0]["rows"], per_rank[1]["rows"]):
                row = dict(r0_row)
                row["p2p_rel_l2"] = r1_row["p2p_rel_l2"]
                merged_rows.append(row)
            results[cfg["name"]] = {
                "config": cfg,
                "rows": merged_rows,
                "rank0_stats": per_rank[0]["stats"],
            }
            summary_str = " | ".join(
                f"{row['size_mb']}M: AR={row['allreduce_median_ms']:.2f}ms "
                f"({row['allreduce_gbps']:.2f}GB/s) P2P={row['p2p_median_ms']:.2f}ms "
                f"({row['p2p_gbps']:.2f}GB/s, {row['p2p_wire_ratio']:.2f}x)"
                for row in merged_rows
            )
            print(f"[H4 {cfg['name']}] {summary_str}", flush=True)

    # Compute speedups vs single_chunk_unpinned_off baseline
    base_rows = {
        r["size_mb"]: r for r in results["single_chunk_unpinned_off"]["rows"]
    }
    for name, block in results.items():
        for row in block["rows"]:
            b = base_rows[row["size_mb"]]
            row["ar_speedup_vs_unpinned"] = round(
                b["allreduce_median_ms"] / max(row["allreduce_median_ms"], 1e-6), 3
            )
            row["p2p_speedup_vs_unpinned"] = round(
                b["p2p_median_ms"] / max(row["p2p_median_ms"], 1e-6), 3
            )

    return {
        "devices": [rank0_device, "cpu"],
        "sizes_mb": sizes_mb,
        "iters": iters,
        "configs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        type=str,
        default="cluster",
        choices=("cluster", "h4-local"),
        help="Run cross-machine cluster suites or standalone local H4 benchmark",
    )
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--master-addr", type=str, default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29610)
    parser.add_argument("--tb-addr", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--suites", type=str, default="h1,h2,h3")
    parser.add_argument("--split-layer", type=int, default=16)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--gen-tokens", type=int, default=8)
    parser.add_argument("--micro-batches", type=int, default=4)
    parser.add_argument("--dtypes", type=str, default="fp16,bf16")
    parser.add_argument("--h1-sizes", type=str, default="4K,16K,64K,256K")
    parser.add_argument("--h1-compress-sizes", type=str, default="16K,64K,256K,1M")
    parser.add_argument("--h3-dtype", type=str, default="fp16")
    parser.add_argument("--h3-prompt-len", type=int, default=64)
    parser.add_argument("--h3-gen-tokens", type=int, default=16)
    parser.add_argument("--h4-sizes-mb", type=str, default="1,4,16")
    parser.add_argument("--h4-iters", type=int, default=5)
    parser.add_argument("--run-h4-local", action="store_true")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    h4_sizes = [int(x.strip()) for x in args.h4_sizes_mb.split(",") if x.strip()]

    if args.mode == "h4-local":
        dev = _detect_device(args.device)
        h4 = run_suite_h4_local(
            sizes_mb=h4_sizes, iters=args.h4_iters, rank0_device=str(dev)
        )
        out = {
            "mode": "h4-local",
            "host": platform.node(),
            "platform": f"{platform.system()} {platform.machine()}",
            "device": str(dev),
            "suite_h4_local_pipeline": h4,
        }
        print(json.dumps(out, indent=2), flush=True)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n")
        return

    requested_suites = {s.strip().lower() for s in args.suites.split(",") if s.strip()}

    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    if args.tb_addr:
        os.environ["TP_TB_ADDR"] = args.tb_addr
    os.environ["TP_TB_TRANSPORT"] = "tcp"

    device = _detect_device(args.device)
    os.environ["TP_HETERO_LOCAL_DEVICE"] = device.type
    os.environ.pop("TP_HETERO_TRANSPORT", None)
    os.environ["TP_HETERO_WIRE_COMPRESS"] = "auto"

    dist.init_process_group(
        backend="hetero",
        rank=args.rank,
        world_size=args.world_size,
        timeout=dt.timedelta(seconds=180),
    )
    h1: dict[str, Any] | None = None
    h2_results: list[dict[str, Any]] = []
    h3: dict[str, Any] | None = None
    init_stats = dist.get_hetero_stats()
    try:
        print(
            f"[RANK {args.rank}] Connected native hetero: transport={init_stats['transport']} "
            f"wire={init_stats['active_transport']} auto_codec={init_stats['active_codec']} "
            f"link_rtt={init_stats['link_rtt_ms']:.2f}ms link_bw={init_stats['link_bw_mbps']:.2f}Mbps",
            flush=True,
        )
        if "h1" in requested_suites:
            h1 = run_suite_h1(
                args.rank,
                args.world_size,
                device,
                _parse_sizes(args.h1_sizes),
                _parse_sizes(args.h1_compress_sizes),
            )
            print(f"[RANK {args.rank}] Suite H1 ALL CHECKS PASSED", flush=True)

        if "h2" in requested_suites:
            for dt_name in [d.strip() for d in args.dtypes.split(",") if d.strip()]:
                res = run_suite_h2_pp2(
                    args.rank,
                    device,
                    dt_name,
                    split_layer=args.split_layer,
                    prompt_len=args.prompt_len,
                    gen_tokens=args.gen_tokens,
                    micro_batches=args.micro_batches,
                )
                print(
                    f"[RANK {args.rank}] Suite H2 PP=2 [{dt_name}] "
                    f"B1_raw={res['b1_raw']['decode_tok_s']}tok/s (match={res['b1_raw']['token_exact_match']}) | "
                    f"B1_int8={res['b1_compressed_int8']['decode_tok_s']}tok/s "
                    f"(wire={res['b1_compressed_int8']['wire_compression_ratio']}x, match={res['b1_compressed_int8']['token_exact_match']}) | "
                    f"B4_1F1B={res['b4_1f1b_pipelined']['aggregate_decode_tok_s']}tok/s "
                    f"({res['b4_decode_speedup_vs_b1_raw']}x vs B1_raw, match={res['b4_1f1b_pipelined']['token_exact_match']})",
                    flush=True,
                )
                h2_results.append(res)

        if "h3" in requested_suites:
            h3 = run_suite_h3_disagg(
                args.rank,
                device,
                dtype_name=args.h3_dtype,
                prompt_len=args.h3_prompt_len,
                gen_tokens=args.h3_gen_tokens,
            )
            print(f"[RANK {args.rank}] Suite H3 Disaggregated COMPLETED", flush=True)

        dist.barrier()
        final_stats = dist.get_hetero_stats()
    finally:
        dist.destroy_process_group()

    h4_local: dict[str, Any] | None = None
    if args.rank == 0 and (args.run_h4_local or "h4" in requested_suites):
        _release_device_memory(device)
        h4_local = run_suite_h4_local(
            sizes_mb=h4_sizes, iters=args.h4_iters, rank0_device=str(device)
        )

    summary = {
        "rank": args.rank,
        "host": platform.node(),
        "platform": f"{platform.system()} {platform.machine()}",
        "device": str(device),
        "init_hetero_stats": init_stats,
        "final_hetero_stats": final_stats,
        "suite_h1": h1,
        "suite_h2_pp2": h2_results,
        "suite_h3_disagg": h3,
        "suite_h4_local_pipeline": h4_local,
    }
    print(f"[RANK {args.rank}] {json.dumps(summary, indent=2)}", flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
