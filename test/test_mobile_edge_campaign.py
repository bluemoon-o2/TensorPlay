"""End-to-end tests for Wave 1 of the TensorPlay Mobile Campaign.

Verifies:
1. Full mobile LLM decoder layer (Pre-RMSNorm -> QKV -> NeoX RoPE -> Static-KV
   GQA decode attention -> O-proj + residual -> Post-RMSNorm -> SwiGLU + residual)
   in FP32 and Q4_0 across multi-step decode positions (pos=0..4) against a
   TensorPlay reference implementation.
2. Q4_0 x Q8_0 quantized dot product path (used with ARMv8.2 dotprod on mobile).
3. Live Android NDK arm64-v8a cross-compilation of Q4_0 SwiGLU and Qwen3-0.6B
   scale Decoder Layer shared libraries, verifying AArch64 ELF headers and
   ARMv8.2 ``sdot`` instruction emission when Android NDK is installed.
"""

from __future__ import annotations

import math
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax.codegen.edge_cpp import (
    EdgeCppDecoderQ4Runner,
    EdgeCppDecoderRunner,
    compile_edge_cpp_decoder_layer,
    compile_edge_cpp_decoder_layer_q4_0,
    compile_edge_cpp_swiglu_q4_0,
    dequantize_q4_0_numpy,
    detect_android_ndk,
    quantize_pack_q4_0_numpy,
)


def _ref_rmsnorm(x: tp.Tensor, w: tp.Tensor, eps: float) -> tp.Tensor:
    inv = tp.rsqrt((x * x).mean() + eps)
    return x * inv * w


def _ref_rope_neox(x: tp.Tensor, pos: int, theta: float) -> tp.Tensor:
    # x: [num_heads, head_dim]
    num_heads, head_dim = x.shape
    half = head_dim // 2
    out = x.clone()
    for i in range(half):
        inv_freq = theta ** (-2.0 * i / head_dim)
        angle = pos * inv_freq
        c, s = math.cos(angle), math.sin(angle)
        x0 = x[:, i]
        x1 = x[:, i + half]
        out[:, i] = x0 * c - x1 * s
        out[:, i + half] = x1 * c + x0 * s
    return out


def _ref_decoder_step(
    x: tp.Tensor,
    attn_norm_w: tp.Tensor,
    w_q: tp.Tensor,
    w_k: tp.Tensor,
    w_v: tp.Tensor,
    w_o: tp.Tensor,
    ffn_norm_w: tp.Tensor,
    w_gu: tp.Tensor,
    w_down: tp.Tensor,
    k_cache: tp.Tensor,
    v_cache: tp.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    pos: int,
    eps: float = 1e-6,
    rope_theta: float = 10000.0,
) -> tp.Tensor:
    xn = _ref_rmsnorm(x, attn_norm_w, eps)
    q = (w_q @ xn).reshape(num_heads, head_dim)
    k = (w_k @ xn).reshape(num_kv_heads, head_dim)
    v = (w_v @ xn).reshape(num_kv_heads, head_dim)

    q = _ref_rope_neox(q, pos, rope_theta)
    k = _ref_rope_neox(k, pos, rope_theta)

    k_cache[:, pos, :] = k
    v_cache[:, pos, :] = v

    group_size = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    attn_heads = []
    for h in range(num_heads):
        kv = h // group_size
        ks = k_cache[kv, : pos + 1, :]  # [pos+1, D]
        vs = v_cache[kv, : pos + 1, :]  # [pos+1, D]
        scores = (ks @ q[h]) * scale
        probs = F.softmax(scores, dim=0)
        attn_heads.append(probs @ vs)
    attn_out = tp.cat(attn_heads, dim=0)

    h_mid = x + (w_o @ attn_out)
    fn_in = _ref_rmsnorm(h_mid, ffn_norm_w, eps)
    inter = w_gu.shape[0] // 2
    g = w_gu[:inter] @ fn_in
    u = w_gu[inter:] @ fn_in
    ffn = w_down @ (F.silu(g) * u)
    return h_mid + ffn


def _make_decoder_weights(hidden: int, inter: int, n_heads: int, n_kv: int, head_dim: int):
    rng = np.random.default_rng(2026)
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    scale = 0.08
    return {
        "attn_norm_w": (rng.standard_normal(hidden) * 0.2 + 1.0).astype(np.float32),
        "w_q": (rng.standard_normal((q_dim, hidden)) * scale).astype(np.float32),
        "w_k": (rng.standard_normal((kv_dim, hidden)) * scale).astype(np.float32),
        "w_v": (rng.standard_normal((kv_dim, hidden)) * scale).astype(np.float32),
        "w_o": (rng.standard_normal((hidden, q_dim)) * scale).astype(np.float32),
        "ffn_norm_w": (rng.standard_normal(hidden) * 0.2 + 1.0).astype(np.float32),
        "w_gu": (rng.standard_normal((2 * inter, hidden)) * scale).astype(np.float32),
        "w_down": (rng.standard_normal((hidden, inter)) * scale).astype(np.float32),
    }


def test_mobile_decoder_layer_fp32_multistep_matches_reference(tmp_path: Path):
    hidden, inter, n_heads, n_kv, head_dim, max_seq = 128, 256, 4, 2, 32, 16
    artifact = compile_edge_cpp_decoder_layer(
        hidden,
        inter,
        n_heads,
        n_kv,
        head_dim,
        output_dir=tmp_path,
        eps=1e-6,
        rope_theta=10000.0,
        openmp=False,
    )
    assert artifact.quantization == "fp32"
    assert artifact.target_abi == "host"
    assert artifact.scratch_bytes == (hidden + 2 * 128 + 2 * 64 + inter) * 4

    runner = EdgeCppDecoderRunner(artifact)
    weights = _make_decoder_weights(hidden, inter, n_heads, n_kv, head_dim)
    tp_weights = {k: tp.tensor(v) for k, v in weights.items()}

    k_cache_np = np.zeros((n_kv, max_seq, head_dim), dtype=np.float32)
    v_cache_np = np.zeros((n_kv, max_seq, head_dim), dtype=np.float32)
    k_cache_tp = tp.zeros((n_kv, max_seq, head_dim), dtype=tp.float32)
    v_cache_tp = tp.zeros((n_kv, max_seq, head_dim), dtype=tp.float32)

    rng = np.random.default_rng(7)
    for pos in range(5):
        x_np = rng.standard_normal(hidden).astype(np.float32)
        out_edge = runner(
            x_np,
            weights["attn_norm_w"],
            weights["w_q"],
            weights["w_k"],
            weights["w_v"],
            weights["w_o"],
            weights["ffn_norm_w"],
            weights["w_gu"],
            weights["w_down"],
            k_cache_np,
            v_cache_np,
            pos=pos,
        )
        out_ref = _ref_decoder_step(
            tp.tensor(x_np),
            tp_weights["attn_norm_w"],
            tp_weights["w_q"],
            tp_weights["w_k"],
            tp_weights["w_v"],
            tp_weights["w_o"],
            tp_weights["ffn_norm_w"],
            tp_weights["w_gu"],
            tp_weights["w_down"],
            k_cache_tp,
            v_cache_tp,
            num_heads=n_heads,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            pos=pos,
        ).numpy()
        max_err = float(np.max(np.abs(out_edge - out_ref)))
        assert max_err < 1e-4, f"FP32 decoder mismatch at pos={pos}: max_err={max_err}"


def test_mobile_decoder_layer_q4_0_multistep_and_dot_q4_q8(tmp_path: Path):
    hidden, inter, n_heads, n_kv, head_dim, max_seq = 128, 256, 4, 2, 32, 16
    artifact = compile_edge_cpp_decoder_layer_q4_0(
        hidden,
        inter,
        n_heads,
        n_kv,
        head_dim,
        output_dir=tmp_path,
        eps=1e-6,
        rope_theta=10000.0,
        openmp=False,
    )
    assert artifact.quantization == "q4_0"

    runner = EdgeCppDecoderQ4Runner(artifact)
    weights = _make_decoder_weights(hidden, inter, n_heads, n_kv, head_dim)

    q_weights = {}
    deq_weights = {
        "attn_norm_w": tp.tensor(weights["attn_norm_w"]),
        "ffn_norm_w": tp.tensor(weights["ffn_norm_w"]),
    }
    for name in ("w_q", "w_k", "w_v", "w_o", "w_gu", "w_down"):
        qw, ws = quantize_pack_q4_0_numpy(weights[name])
        q_weights[name] = (qw, ws)
        deq_weights[name] = tp.tensor(dequantize_q4_0_numpy(qw, ws))

    k_cache_np = np.zeros((n_kv, max_seq, head_dim), dtype=np.float32)
    v_cache_np = np.zeros((n_kv, max_seq, head_dim), dtype=np.float32)
    k_cache_tp = tp.zeros((n_kv, max_seq, head_dim), dtype=tp.float32)
    v_cache_tp = tp.zeros((n_kv, max_seq, head_dim), dtype=tp.float32)

    rng = np.random.default_rng(11)
    for pos in range(5):
        x_np = rng.standard_normal(hidden).astype(np.float32)
        out_edge = runner(
            x_np,
            weights["attn_norm_w"],
            *q_weights["w_q"],
            *q_weights["w_k"],
            *q_weights["w_v"],
            *q_weights["w_o"],
            weights["ffn_norm_w"],
            *q_weights["w_gu"],
            *q_weights["w_down"],
            k_cache_np,
            v_cache_np,
            pos=pos,
        )
        out_ref = _ref_decoder_step(
            tp.tensor(x_np),
            deq_weights["attn_norm_w"],
            deq_weights["w_q"],
            deq_weights["w_k"],
            deq_weights["w_v"],
            deq_weights["w_o"],
            deq_weights["ffn_norm_w"],
            deq_weights["w_gu"],
            deq_weights["w_down"],
            k_cache_tp,
            v_cache_tp,
            num_heads=n_heads,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            pos=pos,
        ).numpy()
        max_err = float(np.max(np.abs(out_edge - out_ref)))
        assert max_err < 1e-4, f"Q4_0 decoder mismatch at pos={pos}: max_err={max_err}"

    # Verify Q4_0 x Q8_0 dotprod helper accuracy vs FP32 dequantized dot.
    qw0 = q_weights["w_q"][0][0]
    ws0 = q_weights["w_q"][1][0]
    x_vec = rng.standard_normal(hidden).astype(np.float32)
    q4_q8_val = runner.dot_q4_q8(qw0, ws0, x_vec)
    ref_dot = float(np.dot(deq_weights["w_q"][0].numpy(), x_vec))
    assert abs(q4_q8_val - ref_dot) < 5e-2


def _assert_aarch64_elf(path: Path) -> None:
    header = path.read_bytes()[:20]
    assert header[:4] == b"\x7fELF", f"{path} is not an ELF binary"
    assert header[4] == 2, f"{path} is not 64-bit ELF"
    assert header[5] == 1, f"{path} is not little-endian ELF"
    e_machine = struct.unpack("<H", header[18:20])[0]
    assert e_machine == 183, f"{path} expected EM_AARCH64 (183), got {e_machine}"


@pytest.mark.skipif(
    detect_android_ndk() is None,
    reason="Android NDK not installed on this machine",
)
def test_android_arm64_cross_compile_and_sdot_emission(tmp_path: Path):
    swiglu_art = compile_edge_cpp_swiglu_q4_0(
        1024,
        3072,
        output_dir=tmp_path,
        target="android-arm64",
    )
    assert swiglu_art.target_abi == "android-arm64"
    assert swiglu_art.isa_tag == "aarch64-neon-dotprod"
    _assert_aarch64_elf(swiglu_art.library_path)

    # Full Qwen3-0.6B scale decoder layer for Android arm64-v8a
    decoder_art = compile_edge_cpp_decoder_layer_q4_0(
        1024,
        3072,
        16,
        8,
        128,
        output_dir=tmp_path,
        rope_theta=1000000.0,
        target="android-arm64",
    )
    assert decoder_art.target_abi == "android-arm64"
    assert decoder_art.isa_tag == "aarch64-neon-dotprod"
    assert decoder_art.scratch_bytes == (1024 + 2 * 2048 + 2 * 1024 + 3072) * 4
    _assert_aarch64_elf(decoder_art.library_path)

    # Verify ARMv8.2 hardware `sdot` instruction was emitted inside tp_edge_dot_q4_q8.
    ndk = detect_android_ndk()
    assert ndk is not None
    objdump = next((ndk / "toolchains" / "llvm" / "prebuilt").glob("*/bin/llvm-objdump"))
    dis = subprocess.check_output(
        [str(objdump), "-d", "--disassemble-symbols=tp_edge_dot_q4_q8", str(decoder_art.library_path)],
        text=True,
    )
    assert "sdot" in dis.lower(), f"Expected ARMv8.2 sdot instruction in disassembly:\n{dis[:500]}"
