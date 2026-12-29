"""Tests for compiled activation checkpointing and RMSNorm rstd layout."""

from __future__ import annotations

import gc
import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.utils.checkpoint import checkpoint


class _TinyBlock(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return x + self.fc2(tp.nn.functional.silu(self.fc1(x)))


class _TwoBlockNet(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64, use_checkpoint: bool = True) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock(dim, hidden), _TinyBlock(dim, hidden)])
        self.head = nn.Linear(dim, dim, bias=False)
        self.use_checkpoint = use_checkpoint

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(x)


def test_compiled_checkpoint_recomputes_and_matches_eager_grads(monkeypatch) -> None:
    """Compiled checkpoint(use_reentrant=False) reduces saved tensors and matches eager."""
    from tensorplay.compiler._core import aot, aot_autograd

    tp.manual_seed(7)
    x = tp.randn(4, 16, 32, requires_grad=True)

    ref_net = _TwoBlockNet(32, 64, use_checkpoint=True)
    ckpt_net = _TwoBlockNet(32, 64, use_checkpoint=True)
    plain_net = _TwoBlockNet(32, 64, use_checkpoint=False)
    state = {k: v.detach().clone() for k, v in ref_net.state_dict().items()}
    ckpt_net.load_state_dict(state)
    plain_net.load_state_dict(state)

    y_ref = ref_net(x)
    y_ref.sum().backward()
    ref_x_grad = x.grad.detach().clone()
    ref_p_grads = {k: p.grad.detach().clone() for k, p in ref_net.named_parameters()}

    saved_counts: dict[str, int] = {}
    bwd_ac_order: list[int] = []
    orig_part = aot.partition_min_cut

    def _spy(joint, **kw):
        res = orig_part(joint, **kw)
        fwd, bwd = res[0], res[1]
        n_out = kw.get("num_fwd_outputs", 1)
        out_args = [n for n in fwd.graph.nodes if n.op == "output"][0].args[0]
        n_total = len(out_args) if isinstance(out_args, (tuple, list)) else 1
        saved_counts[current_tag] = n_total - n_out
        if current_tag == "ckpt":
            for node in bwd.graph.nodes:
                ac = node.meta.get("ac_graph_id")
                if (
                    node.op != "placeholder"
                    and ac is not None
                    and not node.meta.get("is_backward")
                ):
                    if not bwd_ac_order or bwd_ac_order[-1] != ac:
                        bwd_ac_order.append(ac)
        return res

    monkeypatch.setattr(aot, "partition_min_cut", _spy)
    monkeypatch.setattr(aot_autograd, "partition_min_cut", _spy, raising=False)
    current_tag = "plain"
    x_plain = x.detach().clone().requires_grad_(True)
    tp.compile(plain_net, mode="default")(x_plain).sum().backward()

    current_tag = "ckpt"
    x_ckpt = x.detach().clone().requires_grad_(True)
    y_ckpt = tp.compile(ckpt_net, mode="default")(x_ckpt)
    y_ckpt.sum().backward()

    assert saved_counts["ckpt"] < saved_counts["plain"], (
        f"expected checkpointed compile to save fewer tensors: {saved_counts}"
    )
    # Later checkpointed block must be recomputed before earlier block in backward.
    assert len(bwd_ac_order) >= 2 and bwd_ac_order[0] > bwd_ac_order[-1], (
        f"expected reverse block recompute order in backward, got {bwd_ac_order}"
    )
    assert float((y_ckpt.detach() - y_ref.detach()).abs().max().item()) < 1e-4
    assert float((x_ckpt.grad - ref_x_grad).abs().max().item()) < 1e-4
    for name, param in ckpt_net.named_parameters():
        assert param.grad is not None
        assert float((param.grad - ref_p_grads[name]).abs().max().item()) < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_compiled_checkpoint_cuda_reduces_saved_vram() -> None:
    """Checkpointed compiled forward holds less activation VRAM than uncheckpointed."""
    tp.manual_seed(11)
    x = tp.randn(2, 1024, 128, device="cuda")

    def _measure_after_fwd_mb(use_checkpoint: bool) -> float:
        gc.collect()
        tp.cuda.empty_cache()
        m = _TwoBlockNet(128, 512, use_checkpoint=use_checkpoint).to("cuda")
        fn = tp.compile(m, mode="default")
        # Warmup compile
        fn(x).sum().backward()
        m.zero_grad(set_to_none=True)
        tp.cuda.synchronize()
        base = tp.cuda.memory_allocated()
        out = fn(x)
        tp.cuda.synchronize()
        delta_mb = (tp.cuda.memory_allocated() - base) / (1024.0 * 1024.0)
        out.sum().backward()
        m.zero_grad(set_to_none=True)
        del out, fn, m
        return delta_mb

    plain_mb = _measure_after_fwd_mb(False)
    ckpt_mb = _measure_after_fwd_mb(True)
    assert ckpt_mb < plain_mb * 0.7, (
        f"expected checkpointed after-fwd VRAM ({ckpt_mb:.2f} MB) << plain ({plain_mb:.2f} MB)"
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_extern_rms_norm_rstd_shape_and_storage_compact() -> None:
    """_extern.rms_norm rstd must preserve leading batch/seq axes without inflated strides."""
    from tensorplay.compiler.backends.stax.codegen.cutedsl.kernels import _extern

    x = tp.randn(1, 2048, 256, device="cuda", dtype=tp.float32)
    w = tp.ones(256, device="cuda", dtype=tp.float32)
    y_ref, rstd_ref = tp._C._fused_rms_norm(x, [256], w, 1e-6)
    y_ext, rstd_ext = _extern.rms_norm(x, w, 1e-6)

    assert tuple(rstd_ext.shape) == (1, 2048, 1)
    assert tuple(rstd_ext.shape) == tuple(rstd_ref.shape)
    assert tuple(rstd_ext.stride()) == tuple(rstd_ref.stride())
    assert rstd_ext.untyped_storage().nbytes() == rstd_ext.numel() * 4
    assert float((y_ext - y_ref).abs().max().item()) < 1e-5


def _apply_rotary(x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor) -> tp.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return tp.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class _RotaryGQABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        kv_dim = n_kv_heads * self.head_dim

        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: tp.Tensor, cos: tp.Tensor, sin: tp.Tensor) -> tp.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        c = cos[:, :, :seq_len, :].to(dtype=q.dtype)
        s = sin[:, :, :seq_len, :].to(dtype=q.dtype)
        q = _apply_rotary(q, c, s)
        k = _apply_rotary(k, c, s)
        attn = tp.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        x = x + self.o_proj(attn.transpose(1, 2).reshape(bsz, seq_len, dim))
        h2 = self.norm2(x)
        return x + self.down_proj(tp.nn.functional.silu(self.gate_proj(h2)) * self.up_proj(h2))


class _RotaryGQALM(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 128,
        d_model: int = 256,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        d_ff: int = 512,
        n_layers: int = 2,
        max_len: int = 256,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [_RotaryGQABlock(d_model, n_heads, n_kv_heads, d_ff) for _ in range(n_layers)]
        )
        self.final_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        head_dim = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (tp.arange(0, head_dim, 2, dtype=tp.float32) / float(head_dim)))
        pos = tp.arange(max_len, dtype=tp.float32)
        freqs = pos.unsqueeze(-1) * inv_freq.unsqueeze(0)
        self.register_buffer("rope_cos", freqs.cos().unsqueeze(0).unsqueeze(0))
        self.register_buffer("rope_sin", freqs.sin().unsqueeze(0).unsqueeze(0))

    def forward(self, input_ids: tp.Tensor) -> tp.Tensor:
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            if self.training and self.use_checkpoint:
                x = checkpoint(blk, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = blk(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.final_norm(x))


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_checkpoint", [True, False])
@pytest.mark.parametrize("mode", ["default", "reduce-overhead"])
def test_compiled_checkpoint_bf16_rope_gqa_sdpa_matches_eager(
    use_checkpoint: bool, mode: str
) -> None:
    """BF16 autocast RoPE + GQA SDPA + checkpoint(use_reentrant=False) matches eager."""
    tp.manual_seed(23)
    vocab_size = 128
    seq_len = 128
    ref_model = _RotaryGQALM(
        vocab_size=vocab_size,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=512,
        n_layers=2,
        max_len=256,
        use_checkpoint=use_checkpoint,
    ).to("cuda")
    init_state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}
    cmp_model = _RotaryGQALM(
        vocab_size=vocab_size,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=512,
        n_layers=2,
        max_len=256,
        use_checkpoint=use_checkpoint,
    ).to("cuda")
    cmp_model.load_state_dict(init_state)

    compiled = tp.compile(cmp_model, mode=mode)
    for step in range(2):
        ids = tp.randint(0, vocab_size, (1, seq_len), device="cuda", dtype=tp.int64)
        tgt = tp.randint(0, vocab_size, (1, seq_len), device="cuda", dtype=tp.int64)

        ref_model.zero_grad(set_to_none=True)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16, enabled=True):
            out_ref = ref_model(ids)
            loss_ref = tp.nn.functional.cross_entropy(
                out_ref.float().reshape(-1, vocab_size), tgt.reshape(-1)
            )
        loss_ref.backward()

        cmp_model.zero_grad(set_to_none=True)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16, enabled=True):
            out_cmp = compiled(ids)
            loss_cmp = tp.nn.functional.cross_entropy(
                out_cmp.float().reshape(-1, vocab_size), tgt.reshape(-1)
            )
        loss_cmp.backward()

        o_ref = out_ref.detach().float().reshape(-1)
        o_cmp = out_cmp.detach().float().reshape(-1)
        out_cos = float(
            tp.nn.functional.cosine_similarity(o_ref.unsqueeze(0), o_cmp.unsqueeze(0)).item()
        )
        out_max_abs = float((o_ref - o_cmp).abs().max().item())
        assert out_cos > 0.999, (
            f"step={step} ckpt={use_checkpoint} mode={mode}: out_cos={out_cos:.6f}, "
            f"out_max_abs={out_max_abs:.4f}"
        )
        assert out_max_abs < 0.08, (
            f"step={step} ckpt={use_checkpoint} mode={mode}: out_max_abs={out_max_abs:.4f}"
        )

        for (name, p_ref), (_, p_cmp) in zip(
            ref_model.named_parameters(), cmp_model.named_parameters()
        ):
            assert p_ref.grad is not None and p_cmp.grad is not None, name
            g_ref = p_ref.grad.detach().float().reshape(-1)
            g_cmp = p_cmp.grad.detach().float().reshape(-1)
            g_cos = float(
                tp.nn.functional.cosine_similarity(g_ref.unsqueeze(0), g_cmp.unsqueeze(0)).item()
            )
            assert g_cos > 0.999, (
                f"step={step} ckpt={use_checkpoint} mode={mode} param={name}: "
                f"grad_cos={g_cos:.6f}"
            )
