"""Blockwise quantized AdamW optimizers (``AdamW8bit`` and ``AdamW4bit``).

Stores first-moment ``exp_avg`` and second-moment ``exp_avg_sq`` states in
blockwise 8-bit or 4-bit quantized form with per-block FP32 scales, reducing
optimizer state VRAM by ~74% (8-bit) to ~86% (4-bit) while preserving FP32
AdamW convergence.
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import tensorplay as tp
from tensorplay.optim import Optimizer

__all__ = ["AdamW8bit", "AdamW4bit"]


def _quantize_blockwise_8bit(t: tp.Tensor, block_size: int, signed: bool) -> Tuple[tp.Tensor, tp.Tensor, int]:
    flat = t.to(tp.float32).reshape(-1)
    n = int(flat.numel())
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = tp.cat([flat, tp.zeros((pad,), dtype=tp.float32, device=flat.device)], dim=0)
    blocks = flat.reshape(-1, block_size)
    if signed:
        scale = (blocks.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
        q = tp.round(blocks / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(tp.int8)
    else:
        # Use square-root compression for non-negative exp_avg_sq (dynamic range!).
        root = tp.sqrt(blocks.clamp(min=0.0))
        scale = (root.amax(dim=-1) / 255.0).clamp(min=1e-12)
        q = tp.round(root / scale.unsqueeze(-1)).clamp(0.0, 255.0).to(tp.uint8)
    return q.reshape(-1)[:n].contiguous(), scale.contiguous(), n


def _dequantize_blockwise_8bit(q: tp.Tensor, scale: tp.Tensor, block_size: int, signed: bool, shape) -> tp.Tensor:
    n = int(q.numel())
    pad = (block_size - (n % block_size)) % block_size
    flat = q.to(tp.float32).reshape(-1)
    if pad:
        flat = tp.cat([flat, tp.zeros((pad,), dtype=tp.float32, device=flat.device)], dim=0)
    vals = (flat.reshape(-1, block_size) * scale.unsqueeze(-1)).reshape(-1)[:n]
    if not signed:
        vals = vals * vals
    return vals.reshape(shape)


def _quantize_blockwise_4bit(t: tp.Tensor, block_size: int, signed: bool) -> Tuple[tp.Tensor, tp.Tensor, int]:
    flat = t.to(tp.float32).reshape(-1)
    n = int(flat.numel())
    pad = (block_size - (n % block_size)) % block_size
    if pad:
        flat = tp.cat([flat, tp.zeros((pad,), dtype=tp.float32, device=flat.device)], dim=0)
    blocks = flat.reshape(-1, block_size)
    if signed:
        scale = (blocks.abs().amax(dim=-1) / 7.0).clamp(min=1e-12)
        codes = (tp.round(blocks / scale.unsqueeze(-1)).clamp(-7.0, 7.0) + 8.0).to(tp.uint8)
    else:
        root = tp.sqrt(blocks.clamp(min=0.0))
        scale = (root.amax(dim=-1) / 15.0).clamp(min=1e-12)
        codes = tp.round(root / scale.unsqueeze(-1)).clamp(0.0, 15.0).to(tp.uint8)
    pairs = codes.reshape(-1, 2)
    packed = ((pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)).contiguous()
    return packed, scale.contiguous(), n


def _dequantize_blockwise_4bit(packed: tp.Tensor, scale: tp.Tensor, block_size: int, signed: bool, n: int, shape) -> tp.Tensor:
    low = (packed & 0x0F).to(tp.float32)
    high = ((packed >> 4) & 0x0F).to(tp.float32)
    codes = tp.stack([low, high], dim=-1).reshape(-1, block_size)
    if signed:
        vals = ((codes - 8.0) * scale.unsqueeze(-1)).reshape(-1)[:n]
    else:
        r = (codes * scale.unsqueeze(-1)).reshape(-1)[:n]
        vals = r * r
    return vals.reshape(shape)


class _LowBitAdamWBase(Optimizer):
    """Shared implementation for blockwise 8-bit and 4-bit AdamW."""

    _bits: int = 8

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        block_size: int = 256,
        min_quantized_numel: int = 256,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if block_size <= 0 or block_size % 2 != 0:
            raise ValueError(f"block_size must be a positive even integer, got {block_size}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            block_size=block_size,
            min_quantized_numel=min_quantized_numel,
        )
        super().__init__(params, defaults)

    def state_memory_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, tp.Tensor):
                    total += int(v.numel() * v.element_size())
        return total

    @tp.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with tp.enable_grad():
                loss = closure()

        with tp.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                wd = group["weight_decay"]
                bs = int(group["block_size"])
                min_n = int(group["min_quantized_numel"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad.detach()
                    state = self.state[p]
                    n = int(p.numel())
                    quantize_state = n >= min_n

                    use_cuda_fused = (
                        quantize_state
                        and p.device.type == "cuda"
                        and grad.device.type == "cuda"
                        and p.is_contiguous()
                        and p.dtype in (tp.float32, tp.bfloat16, tp.float16)
                        and bs <= 4096
                        and hasattr(
                            tp._C,
                            "_lowbit_adamw_8bit_step"
                            if self._bits == 8
                            else "_lowbit_adamw_4bit_step",
                        )
                    )

                    if len(state) == 0:
                        state["step"] = 0
                        state["quantized"] = quantize_state
                        if quantize_state:
                            num_blocks = (n + bs - 1) // bs
                            if use_cuda_fused:
                                if self._bits == 8:
                                    q1 = tp.zeros((n,), dtype=tp.int8, device=p.device)
                                    q2 = tp.zeros((n,), dtype=tp.uint8, device=p.device)
                                else:
                                    # Signed 4-bit zero code is 8 in both low and high nibbles (0x88).
                                    q1 = tp.full(
                                        (num_blocks * (bs // 2),),
                                        0x88,
                                        dtype=tp.uint8,
                                        device=p.device,
                                    )
                                    q2 = tp.zeros(
                                        (num_blocks * (bs // 2),),
                                        dtype=tp.uint8,
                                        device=p.device,
                                    )
                                s1 = tp.full(
                                    (num_blocks,), 1e-12, dtype=tp.float32, device=p.device
                                )
                                s2 = tp.full(
                                    (num_blocks,), 1e-12, dtype=tp.float32, device=p.device
                                )
                                n1 = n
                            else:
                                z = tp.zeros_like(
                                    grad if grad.dtype == tp.float32 else grad.to(tp.float32)
                                )
                                if self._bits == 8:
                                    q1, s1, n1 = _quantize_blockwise_8bit(z, bs, signed=True)
                                    q2, s2, _ = _quantize_blockwise_8bit(z, bs, signed=False)
                                else:
                                    q1, s1, n1 = _quantize_blockwise_4bit(z, bs, signed=True)
                                    q2, s2, _ = _quantize_blockwise_4bit(z, bs, signed=False)
                            state["exp_avg_q"] = q1
                            state["exp_avg_s"] = s1
                            state["exp_avg_sq_q"] = q2
                            state["exp_avg_sq_s"] = s2
                            state["numel"] = n1
                        else:
                            state["exp_avg"] = tp.zeros(
                                list(p.shape), dtype=tp.float32, device=p.device
                            )
                            state["exp_avg_sq"] = tp.zeros(
                                list(p.shape), dtype=tp.float32, device=p.device
                            )

                    state["step"] += 1
                    step_t = state["step"]

                    if use_cuda_fused and state["quantized"]:
                        kernel = (
                            tp._C._lowbit_adamw_8bit_step
                            if self._bits == 8
                            else tp._C._lowbit_adamw_4bit_step
                        )
                        kernel(
                            p.data,
                            grad.contiguous(),
                            state["exp_avg_q"],
                            state["exp_avg_s"],
                            state["exp_avg_sq_q"],
                            state["exp_avg_sq_s"],
                            float(lr),
                            float(beta1),
                            float(beta2),
                            float(eps),
                            float(wd),
                            int(step_t),
                            bs,
                        )
                        continue

                    if grad.dtype != tp.float32:
                        grad = grad.to(tp.float32)
                    if state["quantized"]:
                        if self._bits == 8:
                            m = _dequantize_blockwise_8bit(
                                state["exp_avg_q"], state["exp_avg_s"], bs, True, p.shape
                            )
                            v = _dequantize_blockwise_8bit(
                                state["exp_avg_sq_q"], state["exp_avg_sq_s"], bs, False, p.shape
                            )
                        else:
                            n1 = state["numel"]
                            m = _dequantize_blockwise_4bit(
                                state["exp_avg_q"], state["exp_avg_s"], bs, True, n1, p.shape
                            )
                            v = _dequantize_blockwise_4bit(
                                state["exp_avg_sq_q"], state["exp_avg_sq_s"], bs, False, n1, p.shape
                            )
                    else:
                        m = state["exp_avg"]
                        v = state["exp_avg_sq"]

                    # In-place decoupled weight decay and moment updates in FP32
                    # avoid allocating redundant full-parameter temporaries.
                    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bc1 = 1.0 - (beta1 ** step_t)
                    bc2 = 1.0 - (beta2 ** step_t)
                    step_size = lr / bc1
                    denom = v.sqrt().div_(math.sqrt(bc2)).add_(eps)

                    if p.dtype == tp.float32:
                        pf = p.data
                        if wd != 0.0:
                            pf.mul_(1.0 - lr * wd)
                        pf.addcdiv_(m, denom, value=-step_size)
                    else:
                        pf = p.detach().to(tp.float32)
                        if wd != 0.0:
                            pf.mul_(1.0 - lr * wd)
                        pf.addcdiv_(m, denom, value=-step_size)
                        p.data.copy_(pf.to(p.dtype))

                    if state["quantized"]:
                        if self._bits == 8:
                            q1, s1, _ = _quantize_blockwise_8bit(m, bs, signed=True)
                            q2, s2, _ = _quantize_blockwise_8bit(v, bs, signed=False)
                        else:
                            q1, s1, _ = _quantize_blockwise_4bit(m, bs, signed=True)
                            q2, s2, _ = _quantize_blockwise_4bit(v, bs, signed=False)
                        state["exp_avg_q"] = q1
                        state["exp_avg_s"] = s1
                        state["exp_avg_sq_q"] = q2
                        state["exp_avg_sq_s"] = s2
                    else:
                        state["exp_avg"] = m
                        state["exp_avg_sq"] = v
        return loss


class AdamW8bit(_LowBitAdamWBase):
    """8-bit blockwise quantized AdamW (~74% optimizer state VRAM reduction)."""

    _bits = 8


class AdamW4bit(_LowBitAdamWBase):
    """4-bit blockwise quantized AdamW (~86% optimizer state VRAM reduction)."""

    _bits = 4

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        block_size: int = 128,
        min_quantized_numel: int = 256,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            block_size=block_size,
            min_quantized_numel=min_quantized_numel,
        )
