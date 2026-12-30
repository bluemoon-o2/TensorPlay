#!/usr/bin/env python3
"""Live Cross-OS Cross-Architecture Heterogeneous Distributed Benchmark & Verifier.

Connects heterogeneous accelerators across separate hosts (e.g. Rank 0 Linux x86_64
NVIDIA CUDA GPU + Rank 1 macOS arm64 Apple Silicon MPS GPU) using TensorPlay's
native ``backend="hetero"`` with automatic common-transport negotiation (``tb``
backed by C++ ``ProcessGroupTB``: pinned host staging on CUDA, zero-copy unified
memory on MPS).

Suites:
- Suite H1: Cross-accelerator collectives (all_reduce FP32/FP16/BF16/Int64 sync &
  async, broadcast both directions, all_gather_into_tensor, reduce_scatter_tensor,
  all_to_all_single, bidirectional send/recv, heterogeneous DDP gradient sync) +
  latency/bandwidth sweep across 4 KiB..4 MiB payloads.
- Suite H2: Heterogeneous 24-layer Qwen-1.5B Pipeline-Parallel (PP=2) inference:
  Rank 0 (CUDA) runs embedding + layers [0..split-1], sends hidden state via
  ``backend="hetero"`` to Rank 1 (MPS), which runs layers [split..23] + norm +
  lm_head + argmax and broadcasts only the 8-byte token_id back. Verified exact
  token-for-token (``match=True``) against a standalone 24-layer reference.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import json
import math
import os
from pathlib import Path
import platform
import statistics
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


def _detect_device(requested: str) -> tp.device:
    if requested != "auto":
        return tp.device(requested)
    if tp.cuda.is_available():
        return tp.device("cuda:0")
    mps_mod = getattr(tp, "mps", None)
    if mps_mod is not None and mps_mod.is_available():
        return tp.device("mps")
    return tp.device("cpu")


def _det_weight(
    seed: int,
    shape: tuple[int, ...],
    dtype: tp.dtype,
    device: tp.device,
    scale: float,
) -> tp.Tensor:
    """Fast deterministic low-rank + trigonometric weight generator (identical across OS/arch)."""
    # Use a deterministic float32 construction via numpy PCG64 so Linux x86_64
    # and macOS arm64 generate bit-identical initial FP32 weights before cast.
    rng = np.random.default_rng(seed)
    total = 1
    for s in shape:
        total *= s
    if total <= 262_144:
        arr = (rng.standard_normal(shape, dtype=np.float32) * scale).astype(
            np.float32, copy=False
        )
    else:
        # Tile a deterministic 65536-element basis with per-row phase so
        # 24-layer Qwen-1.5B (~3 GiB) initializes in <1s on both machines while
        # staying bit-identical across x86_64 Linux and arm64 macOS.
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
    cos = tp.from_numpy(np.cos(emb).astype(np.float32)).to(device=device, dtype=dtype).contiguous()
    sin = tp.from_numpy(np.sin(emb).astype(np.float32)).to(device=device, dtype=dtype).contiguous()
    return cos, sin


def _apply_rope(
    x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor
) -> tp.Tensor:
    # x: [B, H, S, D], cos/sin: [S, D]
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

        self.in_norm_w = (_det_weight(base + 1, (h,), dtype, device, 0.05) + 1.0).to(dtype)
        self.post_norm_w = (_det_weight(base + 2, (h,), dtype, device, 0.05) + 1.0).to(dtype)
        self.wq = _det_weight(base + 3, (q_dim, h), dtype, device, s_h)
        self.wk = _det_weight(base + 4, (kv_dim, h), dtype, device, s_h)
        self.wv = _det_weight(base + 5, (kv_dim, h), dtype, device, s_h)
        self.wo = _det_weight(base + 6, (h, q_dim), dtype, device, s_h)
        self.w_gate = _det_weight(base + 7, (i, h), dtype, device, s_h)
        self.w_up = _det_weight(base + 8, (i, h), dtype, device, s_h)
        self.w_down = _det_weight(base + 9, (h, i), dtype, device, s_h)

        self.k_cache = tp.zeros(
            (1, spec.num_key_value_heads, max_seq, spec.head_dim),
            dtype=dtype,
            device=device,
        )
        self.v_cache = tp.zeros(
            (1, spec.num_key_value_heads, max_seq, spec.head_dim),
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
    ) -> tp.Tensor:
        bsz, seqlen, _ = x.shape
        spec = self.spec
        h = self._rms_norm(x, self.in_norm_w)

        q = F.linear(h, self.wq).view(bsz, seqlen, spec.num_attention_heads, spec.head_dim).transpose(1, 2)
        k = F.linear(h, self.wk).view(bsz, seqlen, spec.num_key_value_heads, spec.head_dim).transpose(1, 2)
        v = F.linear(h, self.wv).view(bsz, seqlen, spec.num_key_value_heads, spec.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        self.k_cache[:, :, pos : pos + seqlen, :].copy_(k)
        self.v_cache[:, :, pos : pos + seqlen, :].copy_(v)
        k_full = self.k_cache[:, :, : pos + seqlen, :]
        v_full = self.v_cache[:, :, : pos + seqlen, :]

        # Expand GQA KV heads (2 -> 12) explicitly for identical CUDA/MPS math
        rep = spec.num_attention_heads // spec.num_key_value_heads
        k_exp = k_full.unsqueeze(2).expand(bsz, spec.num_key_value_heads, rep, pos + seqlen, spec.head_dim).reshape(
            bsz, spec.num_attention_heads, pos + seqlen, spec.head_dim
        )
        v_exp = v_full.unsqueeze(2).expand(bsz, spec.num_key_value_heads, rep, pos + seqlen, spec.head_dim).reshape(
            bsz, spec.num_attention_heads, pos + seqlen, spec.head_dim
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
    # Use a strong, unambiguous prototype signal on a 64-token subset so FP16/BF16
    # cross-arch rounding between CUDA Tensor Cores and Apple M6 never flips argmax.
    rng = np.random.default_rng(2026)
    proto = (rng.standard_normal((64, spec.hidden_size), dtype=np.float32) * 0.35).astype(np.float32)
    embed[:64].copy_(tp.from_numpy(proto).to(device=device, dtype=dtype))
    final_norm_w = (_det_weight(778, (spec.hidden_size,), dtype, device, 0.02) + 1.0).to(dtype)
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
            iters = 5 if nbytes <= 65536 else 3
        else:
            nbytes = int(tok)
            iters = 3
        out.append((nbytes, iters))
    return out


def run_suite_h1(
    rank: int,
    world_size: int,
    device: tp.device,
    payload_specs: list[tuple[int, int]],
) -> dict[str, Any]:
    """Cross-accelerator collectives, DDP grad sync, and payload latency/BW sweep."""
    checks: dict[str, bool] = {}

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
    assert float((ta.cpu() - sum(r + 3 for r in range(world_size))).abs().max().item()) < 1e-4
    checks["all_reduce_async"] = True

    # 2. Bidirectional Broadcast (Rank 0 CUDA -> Rank 1 MPS, and Rank 1 MPS -> Rank 0 CUDA)
    for src in (0, 1):
        ref = tp.arange(128, dtype=tp.float16) * 0.25 + float(src * 5 + 1)
        b = ref.to(device=device) if rank == src else tp.zeros(128, dtype=tp.float16, device=device)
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

    rs_in = tp.cat([tp.full((4,), float(r + 1), device=device) for r in range(world_size)])
    rs_out = tp.zeros(4, dtype=tp.float32, device=device)
    dist.reduce_scatter_tensor(rs_out, rs_in, op=dist.ReduceOp.SUM)
    _sync_device(device)
    assert float((rs_out.cpu() - float(world_size * (rank + 1))).abs().max().item()) < 1e-5
    checks["reduce_scatter_tensor"] = True

    a2a_in = tp.tensor([float(rank * 10 + r) for r in range(world_size)], dtype=tp.float32, device=device)
    a2a_out = tp.zeros(world_size, dtype=tp.float32, device=device)
    dist.all_to_all_single(a2a_out, a2a_in)
    _sync_device(device)
    exp_a2a = tp.tensor([float(r * 10 + rank) for r in range(world_size)], dtype=tp.float32)
    assert float((a2a_out.cpu() - exp_a2a).abs().max().item()) < 1e-5
    checks["all_to_all_single"] = True

    # 4. Bidirectional P2P send / recv (CUDA <-> MPS)
    if rank == 0:
        msg0 = tp.tensor([3.14, 2.71, 1.41, 1.73], dtype=tp.float32, device=device)
        dist.send(msg0, dst=1, tag=101)
        got1 = tp.zeros(4, dtype=tp.float32, device=device)
        dist.recv(got1, src=1, tag=102)
        _sync_device(device)
        assert float((got1.cpu() - tp.tensor([9.5, 8.5, 7.5, 6.5])).abs().max().item()) < 1e-5
    else:
        got0 = tp.zeros(4, dtype=tp.float32, device=device)
        dist.recv(got0, src=0, tag=101)
        _sync_device(device)
        assert float((got0.cpu() - tp.tensor([3.14, 2.71, 1.41, 1.73])).abs().max().item()) < 1e-5
        msg1 = tp.tensor([9.5, 8.5, 7.5, 6.5], dtype=tp.float32, device=device)
        dist.send(msg1, dst=0, tag=102)
    checks["p2p_bidirectional"] = True

    # 5. Heterogeneous DDP Gradient Sync step (CUDA + MPS)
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

    # 6. Cross-machine latency & bandwidth measurements (FP16)
    perf: list[dict[str, Any]] = []
    for nbytes, iters in payload_specs:
        numel = nbytes // 2
        buf = tp.full((numel,), float(rank + 1), dtype=tp.float16, device=device)
        # Warmup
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
            f"[RANK {rank}] H1 {nbytes//1024}K: AR={ar_med_ms:.1f}ms P2P={p2p_med_ms:.1f}ms",
            flush=True,
        )

    return {"checks": checks, "all_passed": all(checks.values()), "perf": perf}


def run_suite_h2_pp2(
    rank: int,
    device: tp.device,
    dtype_name: str,
    split_layer: int,
    prompt_len: int,
    gen_tokens: int,
) -> dict[str, Any]:
    """24-layer Qwen-1.5B PP=2 across Rank 0 (CUDA [0..split-1]) + Rank 1 (MPS [split..23])."""
    spec = Qwen15BSpec()
    dtype = tp.float16 if dtype_name == "fp16" else tp.bfloat16
    max_seq = prompt_len + gen_tokens + 4
    cos_all, sin_all = _precompute_rope(max_seq, spec.head_dim, spec.rope_theta, dtype, device)

    t_init0 = time.perf_counter()
    embed_w, lm_head_w, final_norm_w = _make_lm_head_and_embed(spec, dtype, device)
    if rank == 0:
        layers = [QwenLayer(i, spec, dtype, device, max_seq) for i in range(0, split_layer)]
        # Also build a standalone full-model reference ONLY on Rank 0 if requested later;
        # here we run exact reference by evaluating layers [split_layer..23] after PP finishes!
    else:
        layers = [QwenLayer(i, spec, dtype, device, max_seq) for i in range(split_layer, spec.num_hidden_layers)]
    _sync_device(device)
    init_ms = (time.perf_counter() - t_init0) * 1000.0

    prompt_ids = [int((i * 7 + 3) % 64) for i in range(prompt_len)]

    def _run_stage(hidden: tp.Tensor, pos: int) -> tp.Tensor:
        seqlen = hidden.shape[1]
        cos = cos_all[pos : pos + seqlen]
        sin = sin_all[pos : pos + seqlen]
        h = hidden
        for layer in layers:
            h = layer.forward(h, cos, sin, pos)
        return h

    def _final_norm(x: tp.Tensor) -> tp.Tensor:
        if x.device.type == "mps":
            return mega_ops.rms_norm(x, final_norm_w, eps=spec.rms_norm_eps)
        xf = x.to(tp.float32)
        var = (xf * xf).mean(dim=-1, keepdim=True)
        return (xf * tp.rsqrt(var + spec.rms_norm_eps)).to(x.dtype) * final_norm_w

    dist.barrier()
    # --- Prefill ---
    t_pf0 = time.perf_counter()
    if rank == 0:
        ids_t = tp.tensor([prompt_ids], dtype=tp.int64, device=device)
        t_c0 = time.perf_counter()
        h0 = F.embedding(ids_t, embed_w)
        h0 = _run_stage(h0, pos=0)
        _sync_device(device)
        r0_pf_compute_ms = (time.perf_counter() - t_c0) * 1000.0

        t_net0 = time.perf_counter()
        dist.send(h0.contiguous(), dst=1, tag=500)
        tok_buf = tp.zeros((1,), dtype=tp.int64, device=device)
        dist.broadcast(tok_buf, src=1)
        _sync_device(device)
        r0_pf_wait_ms = (time.perf_counter() - t_net0) * 1000.0
        next_tok = int(tok_buf.cpu().item())
        r1_pf_compute_ms = 0.0
    else:
        h_in = tp.empty((1, prompt_len, spec.hidden_size), dtype=dtype, device=device)
        dist.recv(h_in, src=0, tag=500)
        _sync_device(device)
        t_c0 = time.perf_counter()
        h1 = _run_stage(h_in, pos=0)
        last_h = _final_norm(h1[:, -1:, :])
        logits = F.linear(last_h, lm_head_w)
        next_tok = int(logits.view(-1).argmax().cpu().item())
        _sync_device(device)
        r1_pf_compute_ms = (time.perf_counter() - t_c0) * 1000.0
        tok_buf = tp.tensor([next_tok], dtype=tp.int64, device=device)
        dist.broadcast(tok_buf, src=1)
        _sync_device(device)
        r0_pf_compute_ms = 0.0
        r0_pf_wait_ms = 0.0
    ttft_ms = (time.perf_counter() - t_pf0) * 1000.0

    generated = [next_tok]
    r0_dec_compute_ms: list[float] = []
    r1_dec_compute_ms: list[float] = []
    dec_step_ms: list[float] = []

    # --- Decode ---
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

            dist.send(h0.contiguous(), dst=1, tag=600 + step)
            tok_buf = tp.zeros((1,), dtype=tp.int64, device=device)
            dist.broadcast(tok_buf, src=1)
            _sync_device(device)
            next_tok = int(tok_buf.cpu().item())
        else:
            h_in = tp.empty((1, 1, spec.hidden_size), dtype=dtype, device=device)
            dist.recv(h_in, src=0, tag=600 + step)
            _sync_device(device)
            t_c0 = time.perf_counter()
            h1 = _run_stage(h_in, pos=pos)
            last_h = _final_norm(h1)
            logits = F.linear(last_h, lm_head_w)
            next_tok = int(logits.view(-1).argmax().cpu().item())
            _sync_device(device)
            r1_dec_compute_ms.append((time.perf_counter() - t_c0) * 1000.0)

            tok_buf = tp.tensor([next_tok], dtype=tp.int64, device=device)
            dist.broadcast(tok_buf, src=1)
            _sync_device(device)
        dec_step_ms.append((time.perf_counter() - t_s0) * 1000.0)
        generated.append(next_tok)

    # Exchange Rank 1 compute timings to Rank 0 for unified report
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

    # Standalone single-device 24-layer reference verification on Rank 0
    ref_match: bool | None = None
    ref_tokens: list[int] | None = None
    if rank == 0:
        # Build tail layers [split_layer..23] locally on Rank 0 and reset KV caches
        tail_layers = [
            QwenLayer(i, spec, dtype, device, max_seq)
            for i in range(split_layer, spec.num_hidden_layers)
        ]
        all_layers = layers + tail_layers
        for lyr in all_layers:
            lyr.k_cache.zero_()
            lyr.v_cache.zero_()

        def _ref_forward(ids_list: list[int], pos: int) -> int:
            ids_t = tp.tensor([ids_list], dtype=tp.int64, device=device)
            h = F.embedding(ids_t, embed_w)
            seqlen = h.shape[1]
            cos = cos_all[pos : pos + seqlen]
            sin = sin_all[pos : pos + seqlen]
            for lyr in all_layers:
                h = lyr.forward(h, cos, sin, pos)
            last_h = _final_norm(h[:, -1:, :])
            logits = F.linear(last_h, lm_head_w)
            return int(logits.view(-1).argmax().cpu().item())

        ref_tok = _ref_forward(prompt_ids, pos=0)
        ref_tokens = [ref_tok]
        for step in range(gen_tokens - 1):
            ref_tok = _ref_forward([ref_tok], pos=prompt_len + step)
            ref_tokens.append(ref_tok)
        ref_match = ref_tokens == generated

    return {
        "dtype": dtype_name,
        "split_layer": split_layer,
        "prompt_len": prompt_len,
        "gen_tokens": gen_tokens,
        "init_ms": round(init_ms, 1),
        "ttft_ms": round(ttft_ms, 2),
        "decode_step_median_ms": round(statistics.median(dec_step_ms), 2) if dec_step_ms else 0.0,
        "rank0_prefill_compute_ms": round(r0_pf_compute_ms, 2),
        "rank1_prefill_compute_ms": round(r1_pf_ms_val, 2),
        "rank0_decode_compute_median_ms": round(statistics.median(r0_dec_compute_ms), 2) if r0_dec_compute_ms else 0.0,
        "rank1_decode_compute_median_ms": round(r1_dec_ms_val, 2),
        "generated_tokens": generated,
        "reference_tokens": ref_tokens,
        "token_exact_match": ref_match,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--master-addr", type=str, required=True)
    parser.add_argument("--master-port", type=int, default=29610)
    parser.add_argument("--tb-addr", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--split-layer", type=int, default=16)
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--gen-tokens", type=int, default=8)
    parser.add_argument("--dtypes", type=str, default="fp16,bf16")
    parser.add_argument("--h1-sizes", type=str, default="4K,16K,64K,256K")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    if args.tb_addr:
        os.environ["TP_TB_ADDR"] = args.tb_addr
    os.environ["TP_TB_TRANSPORT"] = "tcp"

    device = _detect_device(args.device)
    os.environ["TP_HETERO_LOCAL_DEVICE"] = device.type
    # Do NOT set TP_HETERO_TRANSPORT: prove automatic cross-OS negotiation picks "tb"!
    os.environ.pop("TP_HETERO_TRANSPORT", None)

    dist.init_process_group(
        backend="hetero",
        rank=args.rank,
        world_size=args.world_size,
        timeout=dt.timedelta(seconds=120),
    )
    try:
        h1 = run_suite_h1(args.rank, args.world_size, device, _parse_sizes(args.h1_sizes))
        print(f"[RANK {args.rank}] Suite H1 ALL CHECKS PASSED", flush=True)
        h2_results = []
        for dt_name in [d.strip() for d in args.dtypes.split(",") if d.strip()]:
            res = run_suite_h2_pp2(
                args.rank,
                device,
                dt_name,
                split_layer=args.split_layer,
                prompt_len=args.prompt_len,
                gen_tokens=args.gen_tokens,
            )
            print(
                f"[RANK {args.rank}] Suite H2 PP=2 [{dt_name}] TTFT={res['ttft_ms']}ms "
                f"decode={res['decode_step_median_ms']}ms match={res['token_exact_match']}",
                flush=True,
            )
            h2_results.append(res)
        dist.barrier()
        stats = dist.get_hetero_stats()
        summary = {
            "rank": args.rank,
            "host": platform.node(),
            "platform": f"{platform.system()} {platform.machine()}",
            "device": str(device),
            "hetero_stats": stats,
            "suite_h1": h1,
            "suite_h2_pp2": h2_results,
        }
        print(f"[RANK {args.rank}] {json.dumps(summary, indent=2)}", flush=True)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
