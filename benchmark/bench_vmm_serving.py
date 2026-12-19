"""End-to-end serving benchmark: VMM prefix-cached generation vs dense KV.

The benchmark runs a real multi-layer grouped-query causal language model on
two serving workloads.  TensorPlay prefills each request through
``VMMPagedCache`` + ``VMMPrefixCache``, automatically reusing the KV blocks of
a shared system prompt and running ragged batch decode through the shared
prefix fast path.  The reference implementation uses a dense per-row KV cache
with standard scaled-dot-product attention and recomputes every prompt.

Metrics cover end-to-end prefill/decode latency, prefill token work saved by
the radix prefix cache, VMM versus dense KV memory, evictions under a bounded
page budget, and numerical/token agreement between both implementations.

Usage:
  python benchmark/bench_vmm_serving.py \
      --json-out benchmark/results/vmm-serving-rtx3090.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import tensorplay as tp
from tensorplay.nn.cache import VMMPagedCache, VMMPrefixCache


@dataclass(frozen=True)
class ServingScenario:
    name: str
    batch_size: int
    waves: int
    prefix_len: int
    user_len: int
    gen_len: int
    capacity_pages: int


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 4096
    hidden_size: int = 1024
    intermediate_size: int = 2816
    q_heads: int = 16
    kv_heads: int = 4
    head_dim: int = 64
    layers: int = 4
    max_seq_len: int = 8192
    block_size: int = 128
    dtype: str = "float16"


SCENARIOS = [
    ServingScenario(
        name="shared_system_b16_p4096_single_wave",
        batch_size=16,
        waves=1,
        prefix_len=4096,
        user_len=96,
        gen_len=32,
        capacity_pages=68,
    ),
    ServingScenario(
        name="shared_system_b8_p4096_two_wave_lru",
        batch_size=8,
        waves=2,
        prefix_len=4096,
        user_len=96,
        gen_len=32,
        capacity_pages=44,
    ),
]


def to_tp(tensor: torch.Tensor) -> Any:
    return tp.from_dlpack(torch.utils.dlpack.to_dlpack(tensor))


def to_ref(tensor: Any) -> torch.Tensor:
    return torch.from_dlpack(tp.to_dlpack(tensor))


def build_weights(cfg: ModelConfig, seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    dev = "cuda:0"
    dt = getattr(torch, cfg.dtype)
    h = cfg.hidden_size
    hq = cfg.q_heads
    hkv = cfg.kv_heads
    d = cfg.head_dim
    inter = cfg.intermediate_size
    vocab = cfg.vocab_size

    def weight(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, device=dev, dtype=dt) * 0.02).contiguous()

    torch_model: dict[str, Any] = {
        "embed": weight(vocab, h),
        "final": torch.ones(h, device=dev, dtype=dt),
        "lm_head": weight(vocab, h),
        "layers": [],
    }
    for _ in range(cfg.layers):
        torch_model["layers"].append(
            {
                "q": weight(hq * d, h),
                "k": weight(hkv * d, h),
                "v": weight(hkv * d, h),
                "o": weight(h, hq * d),
                "gate": weight(inter, h),
                "up": weight(inter, h),
                "down": weight(h, inter),
                "n1": torch.ones(h, device=dev, dtype=dt),
                "n2": torch.ones(h, device=dev, dtype=dt),
            }
        )
    half = d // 2
    positions = torch.arange(cfg.max_seq_len, device=dev, dtype=torch.float32)
    inv_freq = 1.0 / (
        10000.0
        ** (torch.arange(half, device=dev, dtype=torch.float32) * 2.0 / d)
    )
    angles = positions[:, None] * inv_freq[None, :]
    cos = angles.cos().to(dt).contiguous()
    sin = angles.sin().to(dt).contiguous()
    torch_model["cos"] = cos
    torch_model["sin"] = sin

    tp_model: dict[str, Any] = {
        "embed": to_tp(torch_model["embed"]),
        "final": to_tp(torch_model["final"]),
        "lm_head": to_tp(torch_model["lm_head"].t().contiguous()),
        "cos": to_tp(cos),
        "sin": to_tp(sin),
        "layers": [],
        "_alive": [torch_model["lm_head"].t().contiguous()],
    }
    for layer in torch_model["layers"]:
        packed: dict[str, Any] = {}
        for name in ("q", "k", "v", "o", "gate", "up", "down"):
            transposed = layer[name].t().contiguous()
            tp_model["_alive"].append(transposed)
            packed[name] = to_tp(transposed)
        qkv = torch.cat([layer["q"], layer["k"], layer["v"]], dim=0).t().contiguous()
        gate_up = torch.cat([layer["gate"], layer["up"]], dim=0).t().contiguous()
        tp_model["_alive"].extend([qkv, gate_up])
        packed["qkv"] = to_tp(qkv)
        packed["gate_up"] = to_tp(gate_up)
        packed["n1"] = to_tp(layer["n1"])
        packed["n2"] = to_tp(layer["n2"])
        tp_model["layers"].append(packed)
    return torch_model, tp_model


# -- TensorPlay VMM path ----------------------------------------------------


def tp_prefill_row(
    cache: VMMPagedCache,
    manager: VMMPrefixCache,
    model: dict[str, Any],
    cfg: ModelConfig,
    row: int,
    tokens: list[int],
) -> Any:
    h = cfg.hidden_size
    hq = cfg.q_heads
    hkv = cfg.kv_heads
    d = cfg.head_dim
    matched = manager.adopt_prefix(
        row, tokens, layer_idx=0, leave_tokens=1, count_stats=True
    )
    suffix = tokens[matched:]
    seq_len = len(suffix)
    ids = tp.tensor([suffix], dtype=tp.int64, device="cuda:0")
    x = tp.embedding(model["embed"], ids)
    for layer_idx in range(cfg.layers):
        if layer_idx > 0:
            got = manager.adopt_prefix(
                row,
                tokens,
                layer_idx=layer_idx,
                leave_tokens=1,
                count_stats=False,
            )
            if got != matched:
                raise RuntimeError(
                    f"prefix match diverged across layers: {got} != {matched}"
                )
        layer = model["layers"][layer_idx]
        residual = x
        xn = tp.rms_norm(x, [h], layer["n1"], 1e-5)
        qkv = tp.matmul(xn.reshape([seq_len, h]), layer["qkv"])
        parts = tp.split(qkv, [hq * d, hkv * d, hkv * d], dim=-1)
        q = parts[0].reshape([1, seq_len, hq, d]).permute([0, 2, 1, 3])
        k = parts[1].reshape([1, seq_len, hkv, d]).permute([0, 2, 1, 3])
        v = parts[2].reshape([1, seq_len, hkv, d]).permute([0, 2, 1, 3])
        q, k = tp.fused_rope(
            q, k, model["cos"], model["sin"], position_offset=matched
        )
        cache.append_row(k[0], v[0], row, layer_idx=layer_idx)
        attn = cache.attention_row(
            row, q[0], layer_idx, window_size=(-1, 0)
        )
        attn = attn.transpose(0, 1).contiguous().reshape([1, seq_len, hq * d])
        x = residual + tp.matmul(
            attn.reshape([seq_len, hq * d]), layer["o"]
        ).reshape([1, seq_len, h])
        residual = x
        xn = tp.rms_norm(x, [h], layer["n2"], 1e-5)
        gated = tp.silu_and_mul(
            tp.matmul(xn.reshape([seq_len, h]), layer["gate_up"])
        )
        x = residual + tp.matmul(gated, layer["down"]).reshape([1, seq_len, h])
    x = tp.rms_norm(x, [h], model["final"], 1e-5)
    logits = tp.matmul(x.reshape([seq_len, h])[-1:], model["lm_head"])
    manager.register_row_blocks(row, tokens)
    return logits


def tp_decode_step(
    cache: VMMPagedCache,
    model: dict[str, Any],
    cfg: ModelConfig,
    tokens: list[int],
    position: int,
) -> Any:
    batch = len(tokens)
    h = cfg.hidden_size
    hq = cfg.q_heads
    hkv = cfg.kv_heads
    d = cfg.head_dim
    ids = tp.tensor([[tok] for tok in tokens], dtype=tp.int64, device="cuda:0")
    x = tp.embedding(model["embed"], ids)
    for layer_idx in range(cfg.layers):
        layer = model["layers"][layer_idx]
        residual = x
        xn = tp.rms_norm(x, [h], layer["n1"], 1e-5)
        qkv = tp.matmul(xn.reshape([batch, h]), layer["qkv"])
        parts = tp.split(qkv, [hq * d, hkv * d, hkv * d], dim=-1)
        q = parts[0].reshape([batch, hq, 1, d])
        k = parts[1].reshape([batch, hkv, 1, d])
        v = parts[2].reshape([batch, hkv, 1, d])
        q, k = tp.fused_rope(
            q, k, model["cos"], model["sin"], position_offset=position
        )
        cache.append(k, v, layer_idx=layer_idx)
        attn = cache.attention(
            q,
            layer_idx=layer_idx,
            window_size=(-1, 0),
            max_k=cfg.max_seq_len,
        )
        attn = attn.reshape([batch, hq * d])
        x = residual + tp.matmul(attn, layer["o"]).reshape([batch, 1, h])
        residual = x
        xn = tp.rms_norm(x, [h], layer["n2"], 1e-5)
        gated = tp.silu_and_mul(
            tp.matmul(xn.reshape([batch, h]), layer["gate_up"])
        )
        x = residual + tp.matmul(gated, layer["down"]).reshape([batch, 1, h])
    x = tp.rms_norm(x, [h], model["final"], 1e-5)
    return tp.matmul(x.reshape([batch, h]), model["lm_head"])


# -- Dense reference path ---------------------------------------------------


def torch_prefill_and_fill(
    model: dict[str, Any],
    cfg: ModelConfig,
    ids: torch.Tensor,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    batch, seq_len = ids.shape
    h = cfg.hidden_size
    hq = cfg.q_heads
    hkv = cfg.kv_heads
    d = cfg.head_dim
    x = F.embedding(ids, model["embed"])
    for layer_idx, layer in enumerate(model["layers"]):
        residual = x
        xn = F.rms_norm(x, (h,), layer["n1"], 1e-5)
        q = F.linear(xn, layer["q"]).view(batch, seq_len, hq, d).transpose(1, 2)
        k = F.linear(xn, layer["k"]).view(batch, seq_len, hkv, d).transpose(1, 2)
        v = F.linear(xn, layer["v"]).view(batch, seq_len, hkv, d).transpose(1, 2)
        cos = model["cos"][:seq_len][None, None]
        sin = model["sin"][:seq_len][None, None]

        def rope(z: torch.Tensor) -> torch.Tensor:
            even = z[..., 0::2]
            odd = z[..., 1::2]
            return torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            ).reshape_as(z)

        q = rope(q)
        k = rope(k)
        kv_cache[layer_idx][0][:, :, :seq_len].copy_(k)
        kv_cache[layer_idx][1][:, :, :seq_len].copy_(v)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        attn = attn.transpose(1, 2).reshape(batch, seq_len, hq * d)
        x = residual + F.linear(attn, layer["o"])
        residual = x
        xn = F.rms_norm(x, (h,), layer["n2"], 1e-5)
        gated = F.silu(F.linear(xn, layer["gate"])) * F.linear(xn, layer["up"])
        x = residual + F.linear(gated, layer["down"])
    x = F.rms_norm(x, (h,), model["final"], 1e-5)
    return F.linear(x[:, -1:], model["lm_head"]).float()


def torch_decode_step(
    model: dict[str, Any],
    cfg: ModelConfig,
    tokens: list[int],
    position: int,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    batch = len(tokens)
    h = cfg.hidden_size
    hq = cfg.q_heads
    hkv = cfg.kv_heads
    d = cfg.head_dim
    ids = torch.tensor(tokens, device="cuda:0", dtype=torch.long)[:, None]
    x = F.embedding(ids, model["embed"])
    for layer_idx, layer in enumerate(model["layers"]):
        residual = x
        xn = F.rms_norm(x, (h,), layer["n1"], 1e-5)
        q = F.linear(xn, layer["q"]).view(batch, 1, hq, d).transpose(1, 2)
        k = F.linear(xn, layer["k"]).view(batch, 1, hkv, d).transpose(1, 2)
        v = F.linear(xn, layer["v"]).view(batch, 1, hkv, d).transpose(1, 2)
        cos = model["cos"][position : position + 1][None, None]
        sin = model["sin"][position : position + 1][None, None]

        def rope(z: torch.Tensor) -> torch.Tensor:
            even = z[..., 0::2]
            odd = z[..., 1::2]
            return torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            ).reshape_as(z)

        q = rope(q)
        k = rope(k)
        kv_cache[layer_idx][0][:, :, position : position + 1].copy_(k)
        kv_cache[layer_idx][1][:, :, position : position + 1].copy_(v)
        dense_k = kv_cache[layer_idx][0][:, :, : position + 1]
        dense_v = kv_cache[layer_idx][1][:, :, : position + 1]
        attn = F.scaled_dot_product_attention(
            q, dense_k, dense_v, enable_gqa=True
        )
        attn = attn.transpose(1, 2).reshape(batch, 1, hq * d)
        x = residual + F.linear(attn, layer["o"])
        residual = x
        xn = F.rms_norm(x, (h,), layer["n2"], 1e-5)
        gated = F.silu(F.linear(xn, layer["gate"])) * F.linear(xn, layer["up"])
        x = residual + F.linear(gated, layer["down"])
    x = F.rms_norm(x, (h,), model["final"], 1e-5)
    return F.linear(x.reshape(batch, h), model["lm_head"]).float()


def error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    a = actual.detach().float()
    b = expected.detach().float()
    diff = a - b
    denom = float(b.norm().item())
    return {
        "max_abs": float(diff.abs().max().item()),
        "relative_l2": float(diff.norm().item() / max(denom, 1e-12)),
    }


def make_wave_tokens(
    cfg: ModelConfig,
    scenario: ServingScenario,
    seed: int = 42,
) -> list[list[list[int]]]:
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(seed)
    system_tokens = torch.randint(
        0, cfg.vocab_size, (scenario.prefix_len,), generator=gen, device="cuda:0"
    ).tolist()
    waves: list[list[list[int]]] = []
    for _ in range(scenario.waves):
        wave = []
        for _ in range(scenario.batch_size):
            user = torch.randint(
                0,
                cfg.vocab_size,
                (scenario.user_len,),
                generator=gen,
                device="cuda:0",
            ).tolist()
            wave.append(system_tokens + user)
        waves.append(wave)
    return waves


def make_cache(
    cfg: ModelConfig, scenario: ServingScenario
) -> tuple[VMMPagedCache, VMMPrefixCache]:
    cache = VMMPagedCache(
        block_size=cfg.block_size,
        num_pages=scenario.capacity_pages,
        batch_size=scenario.batch_size,
        num_kv_heads=cfg.kv_heads,
        head_dim=cfg.head_dim,
        dtype=tp.float16,
        num_layers=cfg.layers,
        device="cuda:0",
    )
    return cache, VMMPrefixCache(cache)


def run_vmm_wave(
    cache: VMMPagedCache,
    manager: VMMPrefixCache,
    model: dict[str, Any],
    cfg: ModelConfig,
    scenario: ServingScenario,
    wave_tokens: list[list[int]],
) -> tuple[list[list[int]], torch.Tensor, float, float, list[int]]:
    batch = scenario.batch_size
    full_len = scenario.prefix_len + scenario.user_len
    prefill_logits: list[torch.Tensor] = []
    tp.cuda.synchronize()
    start = time.perf_counter()
    for row, tokens in enumerate(wave_tokens):
        logits = tp_prefill_row(cache, manager, model, cfg, row, tokens)
        prefill_logits.append(to_ref(logits).clone())
    tp.cuda.synchronize()
    prefill_ms = (time.perf_counter() - start) * 1000.0
    first_tokens = (
        torch.stack(prefill_logits).squeeze(1).argmax(-1).tolist()
    )
    sequences = [list(tokens) for tokens in wave_tokens]
    for row in range(batch):
        sequences[row].append(first_tokens[row])
    current = first_tokens
    positions = [full_len] * batch
    registered_new_blocks: list[int] = []
    tp.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(scenario.gen_len):
        logits = tp_decode_step(cache, model, cfg, current, positions[0])
        current = [
            int(token) for token in to_ref(logits).float().argmax(-1).tolist()
        ]
        for row in range(batch):
            sequences[row].append(current[row])
            # The sampled token is not yet in the KV cache; a token block is
            # complete for caching once every token before the sampled tail is
            # materialized (len(sequences) - 1).
            if (len(sequences[row]) - 1) % cfg.block_size == 0:
                manager.register_row_blocks(row, sequences[row])
                registered_new_blocks.append(row)
        positions = [pos + 1 for pos in positions]
    tp.cuda.synchronize()
    decode_ms = (time.perf_counter() - start) * 1000.0
    stacked_logits = torch.stack(prefill_logits).squeeze(1)
    return sequences, stacked_logits, prefill_ms, decode_ms, registered_new_blocks


def run_vmm_waves(
    model: dict[str, Any],
    cfg: ModelConfig,
    scenario: ServingScenario,
    waves: list[list[list[int]]],
) -> dict[str, Any]:
    cache, manager = make_cache(cfg, scenario)
    sequences: list[list[int]] = []
    logits_list: list[torch.Tensor] = []
    prefill_ms = 0.0
    decode_ms = 0.0
    for wave in waves:
        seqs, logits, pms, dms, _ = run_vmm_wave(
            cache, manager, model, cfg, scenario, wave
        )
        sequences.extend(seqs)
        logits_list.append(logits)
        prefill_ms += pms
        decode_ms += dms
        for row in range(scenario.batch_size):
            manager.release_row(row)
    stats = manager.stats()
    return {
        "sequences": sequences,
        "prefill_logits": torch.cat(logits_list, dim=0),
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "stats": stats,
        "cache": cache,
    }


def run_dense_waves(
    model: dict[str, Any],
    cfg: ModelConfig,
    scenario: ServingScenario,
    waves: list[list[list[int]]],
) -> dict[str, Any]:
    batch = scenario.batch_size
    full_len = scenario.prefix_len + scenario.user_len
    max_len = full_len + scenario.gen_len + 4
    kv_cache = [
        (
            torch.empty(
                batch,
                cfg.kv_heads,
                max_len,
                cfg.head_dim,
                device="cuda:0",
                dtype=getattr(torch, cfg.dtype),
            ),
            torch.empty(
                batch,
                cfg.kv_heads,
                max_len,
                cfg.head_dim,
                device="cuda:0",
                dtype=getattr(torch, cfg.dtype),
            ),
        )
        for _ in range(cfg.layers)
    ]
    dense_bytes = int(
        sum(
            2 * batch * cfg.kv_heads * max_len * cfg.head_dim * 2
            for _ in range(cfg.layers)
        )
    )
    sequences: list[list[int]] = []
    logits_list: list[torch.Tensor] = []
    prefill_ms = 0.0
    decode_ms = 0.0
    for wave in waves:
        ids = torch.tensor(wave, device="cuda:0", dtype=torch.long)
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = torch_prefill_and_fill(model, cfg, ids, kv_cache)
        torch.cuda.synchronize()
        prefill_ms += (time.perf_counter() - start) * 1000.0
        logits_list.append(logits.squeeze(1).clone())
        current = logits.squeeze(1).argmax(-1).tolist()
        seqs = [list(tokens) for tokens in wave]
        for row in range(batch):
            seqs[row].append(current[row])
        position = full_len
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(scenario.gen_len):
            step_logits = torch_decode_step(model, cfg, current, position, kv_cache)
            current = step_logits.argmax(-1).tolist()
            for row in range(batch):
                seqs[row].append(current[row])
            position += 1
        torch.cuda.synchronize()
        decode_ms += (time.perf_counter() - start) * 1000.0
        sequences.extend(seqs)
    return {
        "sequences": sequences,
        "prefill_logits": torch.cat(logits_list, dim=0),
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "dense_bytes": dense_bytes,
    }


def verify_forced_decode_logits(
    tp_model: dict[str, Any],
    torch_model: dict[str, Any],
    cfg: ModelConfig,
    scenario: ServingScenario,
    waves: list[list[list[int]]],
    dense_sequences: list[list[int]],
) -> dict[str, Any]:
    """Compare decode logits over the exact dense reference token stream.

    Free-running greedy decoding can flip near-tied argmax tokens after tiny
    FP16 reduction-order differences, hiding whether the KV cache itself is
    correct.  This check feeds both implementations the same tokens and
    compares their next-token logits over every decode step.
    """
    batch = scenario.batch_size
    full_len = scenario.prefix_len + scenario.user_len
    max_len = full_len + scenario.gen_len + 4
    cache, manager = make_cache(cfg, scenario)
    kv_cache = [
        (
            torch.empty(
                batch,
                cfg.kv_heads,
                max_len,
                cfg.head_dim,
                device="cuda:0",
                dtype=getattr(torch, cfg.dtype),
            ),
            torch.empty(
                batch,
                cfg.kv_heads,
                max_len,
                cfg.head_dim,
                device="cuda:0",
                dtype=getattr(torch, cfg.dtype),
            ),
        )
        for _ in range(cfg.layers)
    ]
    step_max_abs = 0.0
    squared_error = 0.0
    squared_ref = 0.0
    compared = 0
    generation_steps = scenario.gen_len
    offset = 0
    for wave in waves:
        for row, tokens in enumerate(wave):
            tp_prefill_row(cache, manager, tp_model, cfg, row, tokens)
        ids = torch.tensor(wave, device="cuda:0", dtype=torch.long)
        torch_prefill_and_fill(torch_model, cfg, ids, kv_cache)
        for step in range(generation_steps):
            tokens = [
                int(dense_sequences[offset + row][full_len + step])
                for row in range(batch)
            ]
            position = full_len + step
            tp_logits = to_ref(
                tp_decode_step(cache, tp_model, cfg, tokens, position)
            ).float()
            torch_logits = torch_decode_step(
                torch_model, cfg, tokens, position, kv_cache
            )
            diff = tp_logits - torch_logits
            step_max_abs = max(
                step_max_abs, float(diff.abs().max().item())
            )
            squared_error += float((diff * diff).sum().item())
            squared_ref += float((torch_logits * torch_logits).sum().item())
            compared += int(diff.numel())
        offset += batch
        for row in range(batch):
            manager.release_row(row)
    return {
        "max_abs": step_max_abs,
        "relative_l2": float(
            math.sqrt(squared_error) / max(math.sqrt(squared_ref), 1e-12)
        ),
        "tokens_compared": compared,
        "decode_steps": generation_steps,
    }


def warmup(
    tp_model: dict[str, Any],
    torch_model: dict[str, Any],
    cfg: ModelConfig,
    scenario: ServingScenario,
    waves: list[list[list[int]]],
) -> None:
    cache, manager = make_cache(cfg, scenario)
    for wave in waves[:1]:
        for row, tokens in enumerate(wave):
            tp_prefill_row(cache, manager, tp_model, cfg, row, tokens)
        sample_tokens = [wave[0][-1]] * scenario.batch_size
        tp_decode_step(
            cache, tp_model, cfg, sample_tokens, scenario.prefix_len + scenario.user_len
        )
    tp.cuda.synchronize()
    del cache, manager
    batch = scenario.batch_size
    full_len = scenario.prefix_len + scenario.user_len
    max_len = full_len + scenario.gen_len + 4
    kv_cache = [
        (
            torch.empty(
                batch,
                cfg.kv_heads,
                max_len,
                cfg.head_dim,
                device="cuda:0",
                dtype=getattr(torch, cfg.dtype),
            ),
            torch.empty(
                batch,
                cfg.kv_heads,
                max_len,
                cfg.head_dim,
                device="cuda:0",
                dtype=getattr(torch, cfg.dtype),
            ),
        )
        for _ in range(cfg.layers)
    ]
    ids = torch.tensor(waves[0], device="cuda:0", dtype=torch.long)
    torch_prefill_and_fill(torch_model, cfg, ids, kv_cache)
    torch_decode_step(
        torch_model,
        cfg,
        [int(waves[0][0][-1])] * batch,
        full_len,
        kv_cache,
    )
    torch.cuda.synchronize()
    del kv_cache


def run_scenario(
    cfg: ModelConfig,
    scenario: ServingScenario,
    tp_model: dict[str, Any],
    torch_model: dict[str, Any],
    *,
    reps: int,
) -> dict[str, Any]:
    waves = make_wave_tokens(cfg, scenario)
    warmup(tp_model, torch_model, cfg, scenario, waves)

    vmm_reps: list[dict[str, Any]] = []
    dense_reps: list[dict[str, Any]] = []
    vmm_last = None
    dense_last = None
    for _ in range(reps):
        vmm_last = run_vmm_waves(tp_model, cfg, scenario, waves)
        vmm_reps.append(
            {
                "prefill_ms": vmm_last["prefill_ms"],
                "decode_ms": vmm_last["decode_ms"],
                "total_ms": vmm_last["prefill_ms"] + vmm_last["decode_ms"],
            }
        )
        dense_last = run_dense_waves(torch_model, cfg, scenario, waves)
        dense_reps.append(
            {
                "prefill_ms": dense_last["prefill_ms"],
                "decode_ms": dense_last["decode_ms"],
                "total_ms": dense_last["prefill_ms"] + dense_last["decode_ms"],
            }
        )
        del vmm_last["cache"]

    def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in ("prefill_ms", "decode_ms", "total_ms"):
            values = [float(sample[key]) for sample in samples]
            out[key] = {
                "median": float(statistics.median(values)),
                "min": float(min(values)),
                "max": float(max(values)),
                "samples": values,
            }
        return out

    vmm_summary = summarize(vmm_reps)
    dense_summary = summarize(dense_reps)

    # Re-run once for final cache memory/prefix statistics (timing excluded).
    vmm_final = run_vmm_waves(tp_model, cfg, scenario, waves)
    dense_final = run_dense_waves(torch_model, cfg, scenario, waves)
    vmm_cache = vmm_final["cache"]
    physical_bytes = int(
        sum(
            vmm_cache.allocated_pages(layer)
            * vmm_cache.page_bytes
            * 2
            for layer in vmm_cache.populated_layers()
        )
    )
    mapped_bytes = int(vmm_cache.mapped_bytes)
    virtual_bytes = int(vmm_cache.virtual_bytes)
    dense_bytes = int(dense_final["dense_bytes"])

    total_requests = scenario.waves * scenario.batch_size
    total_prompt_tokens = total_requests * (
        scenario.prefix_len + scenario.user_len
    )
    stats = dict(vmm_final["stats"])
    computed_prefill_tokens = total_prompt_tokens - int(
        stats["prefix_tokens_matched"]
    )

    prefill_logit_error = error_metrics(
        vmm_final["prefill_logits"], dense_final["prefill_logits"]
    )
    forced_decode_error = verify_forced_decode_logits(
        tp_model,
        torch_model,
        cfg,
        scenario,
        waves,
        dense_final["sequences"],
    )
    generated_vmm = [
        seq[scenario.prefix_len + scenario.user_len :]
        for seq in vmm_final["sequences"]
    ]
    generated_dense = [
        seq[scenario.prefix_len + scenario.user_len :]
        for seq in dense_final["sequences"]
    ]
    total_generated = sum(len(seq) for seq in generated_vmm)
    matching = sum(
        1
        for row_a, row_b in zip(generated_vmm, generated_dense)
        for a, b in zip(row_a, row_b)
        if a == b
    )
    first_token_exact = sum(
        1
        for row_a, row_b in zip(generated_vmm, generated_dense)
        if row_a and row_b and row_a[0] == row_b[0]
    )
    decode_tokens = total_generated

    return {
        "name": scenario.name,
        "workload": {
            **asdict(scenario),
            "total_requests": total_requests,
            "total_prompt_tokens": total_prompt_tokens,
            "computed_prefill_tokens_vmm": computed_prefill_tokens,
            "prefill_token_work_ratio": float(
                total_prompt_tokens / max(computed_prefill_tokens, 1)
            ),
            "generated_tokens": decode_tokens,
        },
        "model": asdict(cfg),
        "correctness": {
            "prefill_logits": prefill_logit_error,
            "forced_decode_logits": forced_decode_error,
            "first_token_exact": int(first_token_exact),
            "first_token_total": int(total_requests),
            "generated_token_agreement": float(
                matching / max(total_generated, 1)
            ),
            "generated_token_matches": int(matching),
            "generated_token_total": int(total_generated),
        },
        "prefix_cache": stats,
        "memory": {
            "vmm_mapped_bytes": mapped_bytes,
            "vmm_physical_kv_bytes": physical_bytes,
            "vmm_virtual_bytes": virtual_bytes,
            "vmm_allocated_pages_per_layer": {
                str(layer): int(vmm_cache.allocated_pages(layer))
                for layer in vmm_cache.populated_layers()
            },
            "reference_dense_kv_bytes": dense_bytes,
            "dense_over_vmm_mapped_ratio": float(
                dense_bytes / max(mapped_bytes, 1)
            ),
            "dense_over_vmm_physical_ratio": float(
                dense_bytes / max(physical_bytes, 1)
            ),
        },
        "vmm": {
            **vmm_summary,
            "decode_tokens_per_second": float(
                decode_tokens
                / (vmm_summary["decode_ms"]["median"] / 1000.0)
            ),
        },
        "dense_reference": {
            **dense_summary,
            "decode_tokens_per_second": float(
                decode_tokens
                / (dense_summary["decode_ms"]["median"] / 1000.0)
            ),
        },
        "speedup": {
            "prefill": float(
                dense_summary["prefill_ms"]["median"]
                / max(vmm_summary["prefill_ms"]["median"], 1e-9)
            ),
            "decode": float(
                dense_summary["decode_ms"]["median"]
                / max(vmm_summary["decode_ms"]["median"], 1e-9)
            ),
            "total": float(
                dense_summary["total_ms"]["median"]
                / max(vmm_summary["total_ms"]["median"], 1e-9)
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--filter", default="")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    torch.cuda.init()
    cfg = ModelConfig()
    torch_model, tp_model = build_weights(cfg)
    report: dict[str, Any] = {
        "reference_framework": torch.__version__,
        "tensorplay_version": tp.__version__,
        "device": torch.cuda.get_device_name(0),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "reps": args.reps,
        "scenarios": [],
    }
    for scenario in SCENARIOS:
        if args.filter and args.filter not in scenario.name:
            continue
        print(f"== {scenario.name} ==", flush=True)
        result = run_scenario(
            cfg, scenario, tp_model, torch_model, reps=args.reps
        )
        report["scenarios"].append(result)
        work = result["workload"]
        stats = result["prefix_cache"]
        memory = result["memory"]
        corr = result["correctness"]
        print(
            f"  prefix: hits={stats['prefix_hits']}/{stats['requests']} "
            f"matched={stats['prefix_tokens_matched']} "
            f"computed={work['computed_prefill_tokens_vmm']}/"
            f"{work['total_prompt_tokens']} "
            f"({work['prefill_token_work_ratio']:.1f}x fewer) "
            f"evicted={stats['blocks_evicted']}",
            flush=True,
        )
        print(
            f"  memory: vmm mapped={memory['vmm_mapped_bytes']/2**20:.1f} MiB "
            f"physical={memory['vmm_physical_kv_bytes']/2**20:.1f} MiB "
            f"dense={memory['reference_dense_kv_bytes']/2**20:.1f} MiB "
            f"ratio={memory['dense_over_vmm_mapped_ratio']:.2f}x "
            f"({memory['dense_over_vmm_physical_ratio']:.2f}x physical)",
            flush=True,
        )
        print(
            f"  latency: prefill vmm={result['vmm']['prefill_ms']['median']:.2f} ms "
            f"dense={result['dense_reference']['prefill_ms']['median']:.2f} ms "
            f"({result['speedup']['prefill']:.2f}x); "
            f"decode vmm={result['vmm']['decode_ms']['median']:.2f} ms "
            f"dense={result['dense_reference']['decode_ms']['median']:.2f} ms "
            f"({result['speedup']['decode']:.2f}x); "
            f"total {result['vmm']['total_ms']['median']:.2f} vs "
            f"{result['dense_reference']['total_ms']['median']:.2f} ms "
            f"({result['speedup']['total']:.2f}x)",
            flush=True,
        )
        forced = corr["forced_decode_logits"]
        print(
            f"  correctness: prefill max_abs={corr['prefill_logits']['max_abs']:.4f} "
            f"rel_l2={corr['prefill_logits']['relative_l2']:.5f}; "
            f"forced decode max_abs={forced['max_abs']:.4f} "
            f"rel_l2={forced['relative_l2']:.5f} "
            f"over {forced['decode_steps']} steps; "
            f"first_token={corr['first_token_exact']}/{corr['first_token_total']} "
            f"generated_agreement={corr['generated_token_agreement']:.4f}",
            flush=True,
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
