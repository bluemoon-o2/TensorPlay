"""End-to-end tests for MoE layers, RoPE scaling, modern optimizers,
flex_attention, FlopCounterMode, Chrome trace FLOP metadata, and DataLoader layout.
"""

from __future__ import annotations

import copy
import json
import math
from collections import namedtuple

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.nn.modules.modern_block import SwiGLUMLP
from tensorplay.nn.modules.moe import (
    MoELayer,
    NoisyTopKRouter,
    RouterOutput,
    TopKRouter,
    permute_tokens,
    unpermute_tokens,
)
from tensorplay.nn.modules.rotary import RotaryEmbedding, apply_rotary_emb
from tensorplay.optim import AdamWScheduleFree, Lion
from tensorplay.utils.flop_counter import FlopCounterMode

HAS_CUDA = tp.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA device required")


# ---------------------------------------------------------------------------
# 1. Modern MoE Building Blocks
# ---------------------------------------------------------------------------
def _naive_moe_swiglu_reference(
    x: tp.Tensor,
    router_weights: tp.Tensor,
    router_indices: tp.Tensor,
    w_gate: tp.Tensor,
    w_up: tp.Tensor,
    w_down: tp.Tensor,
) -> tp.Tensor:
    """Reference per-expert loop for SwiGLU MoE."""
    leading = x.shape[:-1]
    hidden = x.shape[-1]
    x_2d = x.reshape(-1, hidden)
    w_2d = router_weights.reshape(-1, router_weights.shape[-1])
    idx_2d = router_indices.reshape(-1, router_indices.shape[-1])
    num_tokens, top_k = idx_2d.shape
    num_experts = w_gate.shape[0]

    out = x_2d.new_zeros((num_tokens, hidden))
    for e in range(num_experts):
        for k_slot in range(top_k):
            mask = idx_2d[:, k_slot] == e
            if bool(mask.any()):
                pos = mask.nonzero().squeeze(-1)
                tok = x_2d.index_select(0, pos)
                g = F.linear(tok, w_gate[e])
                u = F.linear(tok, w_up[e])
                h = F.silu(g) * u
                y = F.linear(h, w_down[e])
                wt = w_2d.index_select(0, pos)[:, k_slot].unsqueeze(-1).to(y.dtype)
                out = out.index_add(0, pos, y * wt)
    return out.reshape(*leading, hidden)


def test_moe_exports_available():
    for name in (
        "MoELayer",
        "TopKRouter",
        "NoisyTopKRouter",
        "RouterOutput",
        "permute_tokens",
        "unpermute_tokens",
    ):
        assert hasattr(nn, name), f"tensorplay.nn missing {name}"
        assert hasattr(nn.modules, name), f"tensorplay.nn.modules missing {name}"


@pytest.mark.parametrize("device", DEVICES)
def test_permute_and_unpermute_tokens_roundtrip_and_grads(device):
    tp.manual_seed(7)
    num_tokens, hidden, num_experts, top_k = 10, 12, 5, 2
    x = tp.randn(num_tokens, hidden, device=device, requires_grad=True)
    # Deliberately leave expert 3 empty
    indices = tp.tensor(
        [[0, 4], [2, 1], [4, 0], [1, 2], [0, 1], [2, 4], [0, 2], [4, 1], [1, 0], [2, 0]],
        dtype=tp.int64,
        device=device,
    )
    weights = tp.softmax(tp.randn(num_tokens, top_k, device=device), dim=-1)
    weights = weights.detach().clone().requires_grad_(True)

    permuted, row_map, offs = permute_tokens(x, indices, num_experts)
    assert permuted.shape == (num_tokens * top_k, hidden)
    assert row_map.shape == (num_tokens * top_k,)
    assert offs.dtype == tp.int32
    assert offs.shape == (num_experts,)
    offs_list = offs.tolist()
    assert offs_list[-1] == num_tokens * top_k
    # Expert 3 had zero assignments -> offs[3] == offs[2]
    assert offs_list[3] == offs_list[2]

    restored = unpermute_tokens(permuted, row_map, weights)
    # Since expert transform is identity, restored[t] == sum_k weights[t, k] * x[t] == x[t]
    assert tp.allclose(restored, x, atol=1e-5, rtol=1e-5)

    loss = (restored * tp.arange(1, hidden + 1, device=device, dtype=x.dtype)).sum()
    loss.backward()
    assert x.grad is not None and tp.isfinite(x.grad).all()
    assert weights.grad is not None and tp.isfinite(weights.grad).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_moe_layer_matches_naive_reference_fwd_and_bwd(device, dtype):
    tp.manual_seed(17)
    batch, seq, hidden, inter, num_experts, top_k = 2, 7, 16, 24, 4, 2
    moe = MoELayer(
        hidden_size=hidden,
        intermediate_size=inter,
        num_experts=num_experts,
        top_k=top_k,
        expert_type="swiglu",
        aux_loss_coef=0.05,
        z_loss_coef=0.01,
        device=device,
        dtype=dtype,
    )
    x_base = tp.randn(batch, seq, hidden, device=device, dtype=dtype) * 0.5
    grad_out = tp.randn(batch, seq, hidden, device=device, dtype=dtype) * 0.5

    # Run MoELayer
    x_moe = x_base.detach().clone().requires_grad_(True)
    y_moe, aux_loss, z_loss = moe(x_moe, return_aux=True)
    assert y_moe.shape == (batch, seq, hidden)
    assert aux_loss.ndim == 0 and float(aux_loss.item()) > 0.0
    assert z_loss.ndim == 0 and float(z_loss.item()) > 0.0
    assert moe.last_aux_loss is aux_loss
    assert moe.last_z_loss is z_loss

    (y_moe * grad_out).sum().backward()

    # Build reference with cloned weights and exact same router output
    x_ref = x_base.detach().clone().requires_grad_(True)
    w_gate_ref = moe.w_gate.detach().clone().requires_grad_(True)
    w_up_ref = moe.w_up.detach().clone().requires_grad_(True)
    w_down_ref = moe.w_down.detach().clone().requires_grad_(True)
    router_ref = TopKRouter(
        hidden,
        num_experts,
        top_k=top_k,
        aux_loss_coef=0.05,
        z_loss_coef=0.01,
        device=device,
        dtype=dtype,
    )
    with tp.no_grad():
        router_ref.gate.weight.copy_(moe.router.gate.weight)

    r_out = router_ref(x_ref)
    y_ref = _naive_moe_swiglu_reference(
        x_ref, r_out.weights, r_out.indices, w_gate_ref, w_up_ref, w_down_ref
    )
    (y_ref * grad_out).sum().backward()

    atol = 3e-2 if dtype == tp.bfloat16 else 1e-4
    rtol = 3e-2 if dtype == tp.bfloat16 else 1e-4
    assert tp.allclose(y_moe, y_ref, atol=atol, rtol=rtol)
    assert tp.allclose(x_moe.grad, x_ref.grad, atol=atol, rtol=rtol)
    assert tp.allclose(moe.w_gate.grad, w_gate_ref.grad, atol=atol, rtol=rtol)
    assert tp.allclose(moe.w_up.grad, w_up_ref.grad, atol=atol, rtol=rtol)
    assert tp.allclose(moe.w_down.grad, w_down_ref.grad, atol=atol, rtol=rtol)
    assert tp.allclose(
        moe.router.gate.weight.grad, router_ref.gate.weight.grad, atol=atol, rtol=rtol
    )


@pytest.mark.parametrize("device", DEVICES)
def test_moe_router_aux_z_loss_grads_capacity_and_noisy_and_shared(device):
    tp.manual_seed(29)
    hidden, num_experts, top_k = 16, 4, 2
    x = tp.randn(3, 8, hidden, device=device, requires_grad=True)

    # 1. Verify aux_loss and z_loss propagate real gradients into router.gate
    router = TopKRouter(
        hidden,
        num_experts,
        top_k=top_k,
        aux_loss_coef=0.1,
        z_loss_coef=0.05,
        device=device,
    )
    out = router(x)
    assert isinstance(out, RouterOutput)
    (out.aux_loss + out.z_loss).backward()
    assert router.gate.weight.grad is not None
    assert float(router.gate.weight.grad.abs().sum().item()) > 0.0

    # 2. Verify capacity_factor zeroes overflow assignments
    # Make all tokens prefer expert 0 overwhelmingly
    cap_router = TopKRouter(
        hidden,
        num_experts,
        top_k=1,
        capacity_factor=0.5,  # capacity = ceil(0.5 * 16 * 1 / 4) = 2
        device=device,
    )
    with tp.no_grad():
        cap_router.gate.weight.zero_()
        cap_router.gate.weight[0, 0] = 50.0
    x_biased = tp.ones(16, hidden, device=device)
    cap_out = cap_router(x_biased)
    nonzero_count = int((cap_out.weights > 0).sum().item())
    assert nonzero_count == 2

    # 3. NoisyTopKRouter: stochastic in train(), deterministic in eval(), grads in noise_proj
    noisy = NoisyTopKRouter(hidden, num_experts, top_k=top_k, device=device)
    noisy.train()
    x_n = tp.randn(8, hidden, device=device, requires_grad=True)
    tp.manual_seed(1)
    n1 = noisy(x_n)
    tp.manual_seed(2)
    n2 = noisy(x_n)
    assert not tp.allclose(n1.weights, n2.weights)
    (n1.weights.sum() + n1.aux_loss + n1.z_loss).backward()
    assert noisy.noise_proj.weight.grad is not None
    assert float(noisy.noise_proj.weight.grad.abs().sum().item()) > 0.0

    noisy.eval()
    e1 = noisy(x_n.detach())
    e2 = noisy(x_n.detach())
    assert tp.allclose(e1.weights, e2.weights)
    assert (e1.indices == e2.indices).all()

    # 4. MoELayer with MLP experts and shared_experts (int and Module)
    moe_mlp = MoELayer(
        hidden,
        intermediate_size=32,
        num_experts=4,
        top_k=2,
        expert_type="mlp",
        activation="gelu",
        noisy_gating=True,
        shared_experts=1,
        device=device,
    )
    x_s = tp.randn(2, 5, hidden, device=device, requires_grad=True)
    y_s, aux_s, z_s = moe_mlp(x_s, return_aux=True)
    assert y_s.shape == (2, 5, hidden)
    (y_s.sum() + aux_s + z_s).backward()
    assert x_s.grad is not None
    assert moe_mlp.shared_experts is not None
    for p in moe_mlp.shared_experts.parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0

    # Custom shared expert module
    custom_shared = SwiGLUMLP(hidden, intermediate_size=16, device=device)
    moe_custom = MoELayer(
        hidden,
        intermediate_size=16,
        num_experts=4,
        top_k=1,
        shared_experts=custom_shared,
        device=device,
    )
    assert moe_custom.shared_experts is custom_shared
    y_c = moe_custom(x_s.detach())
    assert y_c.shape == (2, 5, hidden)


# ---------------------------------------------------------------------------
# 2. RotaryEmbedding Enhancements (Zero Sync + Scaling Modes)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_rotary_no_item_sync_and_matches_cached(device, monkeypatch):
    dim = 32
    rope = RotaryEmbedding(dim=dim, base=10000.0, device=device)
    x = tp.randn(2, 4, 12, dim, device=device)
    pos_ids = tp.tensor(
        [list(range(12)), list(range(5, 17))], dtype=tp.int64, device=device
    )

    cos_cached, sin_cached = rope(x, pos_ids, max_position=20)

    # Guard Tensor.item to prove forward(..., max_position=None) does ZERO .item() calls
    def _forbid_item(self):
        raise AssertionError("RotaryEmbedding.forward triggered a host sync via .item()")

    monkeypatch.setattr(tp.Tensor, "item", _forbid_item)
    cos_live, sin_live = rope(x, pos_ids)
    monkeypatch.undo()

    assert cos_live.shape == (2, 12, dim // 2)
    assert sin_live.shape == (2, 12, dim // 2)
    assert tp.allclose(cos_live, cos_cached, atol=1e-6, rtol=1e-6)
    assert tp.allclose(sin_live, sin_cached, atol=1e-6, rtol=1e-6)

    q_rot, k_rot = apply_rotary_emb(x, x, cos_live, sin_live, interleaved=False)
    assert q_rot.shape == x.shape and k_rot.shape == x.shape


@requires_cuda
def test_rotary_cuda_graph_capture_proves_zero_d2h_sync():
    dim = 64
    rope = RotaryEmbedding(dim=dim, base=10000.0, device="cuda")
    static_x = tp.randn(2, 4, 16, dim, device="cuda", dtype=tp.bfloat16)
    static_pos = tp.arange(16, device="cuda", dtype=tp.int64).unsqueeze(0).expand(2, 16).contiguous()

    stream = tp.cuda.Stream()
    stream.wait_stream(tp.cuda.current_stream())
    with tp.cuda.stream(stream):
        for _ in range(2):
            _ = rope(static_x, static_pos)
    tp.cuda.current_stream().wait_stream(stream)
    tp.cuda.synchronize()

    g = tp.cuda.CUDAGraph()
    with tp.cuda.graph(g):
        cos_out, sin_out = rope(static_x, static_pos)

    new_pos = (tp.arange(16, device="cuda", dtype=tp.int64) + 100).unsqueeze(0).expand(2, 16)
    static_pos.copy_(new_pos)
    g.replay()
    tp.cuda.synchronize()

    cos_ref, sin_ref = rope(static_x, new_pos, max_position=128)
    assert tp.allclose(cos_out, cos_ref, atol=1e-2, rtol=1e-2)
    assert tp.allclose(sin_out, sin_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_rotary_scaling_modes_math_and_validation(device):
    dim = 64
    base = 10000.0
    orig_max = 2048
    x = tp.randn(1, 2, 8, dim, device=device)
    pos = tp.arange(8, device=device, dtype=tp.int64).unsqueeze(0)

    r_default = RotaryEmbedding(dim, base=base, device=device, rope_scaling="default")

    # 1. Linear scaling: inv_freq == default_inv_freq / factor
    r_linear = RotaryEmbedding(
        dim, base=base, device=device, rope_scaling={"type": "linear", "factor": 4.0}
    )
    assert tp.allclose(r_linear.inv_freq, r_default.inv_freq / 4.0, atol=1e-7)
    cos_l, sin_l = r_linear(x, pos)
    assert cos_l.shape == (1, 8, dim // 2) and sin_l.shape == (1, 8, dim // 2)

    # 2. Static NTK scaling: base rescaled by factor^(dim/(dim-2))
    factor = 4.0
    r_ntk = RotaryEmbedding(
        dim, base=base, device=device, rope_scaling={"type": "ntk", "factor": factor}
    )
    expected_base = base * (factor ** (dim / (dim - 2)))
    expected_ntk = 1.0 / (
        expected_base ** (tp.arange(0, dim, 2, device=device, dtype=tp.float32) / dim)
    )
    assert tp.allclose(r_ntk.inv_freq, expected_ntk, atol=1e-6)

    # Dynamic NTK: matches default for seq <= orig_max, rescales for seq > orig_max
    r_dyn = RotaryEmbedding(
        dim,
        base=base,
        device=device,
        max_position_embeddings=32,
        rope_scaling={"type": "ntk", "factor": 2.0, "dynamic": True},
    )
    cos_short, _ = r_dyn(x, pos)
    cos_def, _ = r_default(x, pos)
    assert tp.allclose(cos_short, cos_def, atol=1e-6)
    pos_long = tp.arange(64, device=device, dtype=tp.int64).unsqueeze(0)
    cos_long_dyn, _ = r_dyn(x, pos_long)
    cos_long_def, _ = r_default(x, pos_long)
    assert not tp.allclose(cos_long_dyn, cos_long_def, atol=1e-3)

    # 3. YaRN scaling: attention_scaling > 1, high freq preserved, low freq scaled by 1/factor
    r_yarn = RotaryEmbedding(
        dim,
        base=base,
        device=device,
        max_position_embeddings=orig_max,
        rope_scaling={"type": "yarn", "factor": 4.0},
    )
    expected_mscale = 0.1 * math.log(4.0) + 1.0
    assert math.isclose(r_yarn.attention_scaling, expected_mscale, rel_tol=1e-6)
    # Highest frequency preserved, lowest frequency interpolated
    assert tp.allclose(r_yarn.inv_freq[0], r_default.inv_freq[0], atol=1e-6)
    assert tp.allclose(r_yarn.inv_freq[-1], r_default.inv_freq[-1] / 4.0, atol=1e-6)
    # Cached and on-the-fly paths both apply attention_scaling identically
    cos_y_live, sin_y_live = r_yarn(x, pos)
    cos_y_cached, sin_y_cached = r_yarn(x, pos, max_position=16)
    assert tp.allclose(cos_y_live, cos_y_cached, atol=1e-6)
    assert tp.allclose(sin_y_live, sin_y_cached, atol=1e-6)
    # At position 0, cos(0) * attention_scaling == attention_scaling
    assert tp.allclose(
        cos_y_live[0, 0],
        tp.full((dim // 2,), expected_mscale, device=device),
        atol=1e-5,
    )

    # 4. Llama-3 smooth wavelength interpolation
    r_l3 = RotaryEmbedding(
        dim,
        base=500000.0,
        device=device,
        max_position_embeddings=8192,
        rope_scaling={
            "type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    )
    r_l3_base = RotaryEmbedding(dim, base=500000.0, device=device)
    # Highest freq (short wavelength) preserved; lowest freq (long wavelength) scaled by 1/8
    assert tp.allclose(r_l3.inv_freq[0], r_l3_base.inv_freq[0], atol=1e-6)
    assert tp.allclose(r_l3.inv_freq[-1], r_l3_base.inv_freq[-1] / 8.0, atol=1e-7)
    cos_l3, sin_l3 = r_l3(x, pos)
    assert cos_l3.shape == (1, 8, dim // 2) and sin_l3.shape == (1, 8, dim // 2)

    # Factor == 1.0 reduces every scaling mode back to default
    for mode in ("linear", "ntk", "yarn", "llama3"):
        r_one = RotaryEmbedding(
            dim, base=base, device=device, rope_scaling={"type": mode, "factor": 1.0}
        )
        assert tp.allclose(r_one.inv_freq, r_default.inv_freq, atol=1e-6)
        assert math.isclose(r_one.attention_scaling, 1.0, rel_tol=1e-6)

    # Validation checks
    with pytest.raises(ValueError):
        RotaryEmbedding(dim, rope_scaling="unknown_mode")
    with pytest.raises(ValueError):
        RotaryEmbedding(dim, rope_scaling={"type": "linear", "factor": 0.5})
    with pytest.raises(ValueError):
        RotaryEmbedding(
            dim,
            rope_scaling={
                "type": "llama3",
                "factor": 4.0,
                "low_freq_factor": 4.0,
                "high_freq_factor": 2.0,
            },
        )
    with pytest.raises(ValueError):
        RotaryEmbedding(
            dim,
            rope_scaling={"type": "yarn", "factor": 2.0, "beta_fast": 1.0, "beta_slow": 2.0},
        )


@pytest.mark.parametrize("device", DEVICES)
def test_rotary_string_shorthand_and_yarn_boundary_regimes(device):
    dim = 32
    x = tp.randn(1, 2, 8, dim, device=device)
    pos = tp.arange(8, device=device, dtype=tp.int64).unsqueeze(0)

    # All string shorthands populate mode-specific defaults without KeyError
    for mode in ("default", "linear", "ntk", "dynamic", "yarn", "llama3"):
        r_str = RotaryEmbedding(dim=dim, device=device, rope_scaling=mode)
        r_dict = RotaryEmbedding(dim=dim, device=device, rope_scaling={"type": mode})
        assert tp.allclose(r_str.inv_freq, r_dict.inv_freq, atol=1e-7)
        assert math.isclose(r_str.attention_scaling, r_dict.attention_scaling, rel_tol=1e-7)
        cos_s, sin_s = r_str(x, pos)
        assert cos_s.shape == (1, 8, dim // 2) and sin_s.shape == (1, 8, dim // 2)

    # YaRN boundary 1: low_raw >= half_dim (every pair is high-frequency -> unscaled)
    r_high_base = RotaryEmbedding(dim=dim, base=100.0, device=device)
    r_high_yarn = RotaryEmbedding(
        dim=dim,
        base=100.0,
        max_position_embeddings=100000,
        device=device,
        rope_scaling={
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 100000,
        },
    )
    assert tp.allclose(r_high_yarn.inv_freq, r_high_base.inv_freq, atol=1e-6)

    # YaRN boundary 2: high_raw <= 0 (every pair is low-frequency -> scaled by 1/factor)
    r_low_base = RotaryEmbedding(dim=dim, base=10000.0, device=device)
    r_low_yarn = RotaryEmbedding(
        dim=dim,
        base=10000.0,
        max_position_embeddings=4,
        device=device,
        rope_scaling={
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 4,
        },
    )
    assert tp.allclose(r_low_yarn.inv_freq, r_low_base.inv_freq / 4.0, atol=1e-7)

    # YaRN monotonic non-inversion check across straddling range
    r_straddle = RotaryEmbedding(
        dim=dim,
        base=10000.0,
        max_position_embeddings=64,
        device=device,
        rope_scaling={
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 64,
        },
    )
    ratios = r_straddle.inv_freq / r_low_base.inv_freq
    # Ratio goes monotonically down from <= 1.0 (extrapolation) toward 1/factor (interpolation)
    assert bool((ratios >= 0.25 - 1e-6).all()) and bool((ratios <= 1.0 + 1e-6).all())
    assert bool((ratios[1:] <= ratios[:-1] + 1e-6).all())


# ---------------------------------------------------------------------------
# 3. Modern Optimizers (Lion & AdamWScheduleFree)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_lion_single_vs_foreach_convergence_and_state_dict(device):
    # Verify exact agreement between foreach=False and foreach=True
    tp.manual_seed(101)
    p_single = [
        nn.Parameter(tp.randn(8, 6, device=device)),
        nn.Parameter(tp.randn(6, device=device)),
    ]
    p_foreach = [nn.Parameter(p.detach().clone()) for p in p_single]

    opt_s = Lion(p_single, lr=1e-2, betas=(0.9, 0.99), weight_decay=0.1, foreach=False)
    opt_f = Lion(p_foreach, lr=1e-2, betas=(0.9, 0.99), weight_decay=0.1, foreach=True)

    for step_idx in range(5):
        tp.manual_seed(200 + step_idx)
        grads = [tp.randn_like(p) for p in p_single]
        for p, g in zip(p_single, grads):
            p.grad = g.clone()
        for p, g in zip(p_foreach, grads):
            p.grad = g.clone()
        opt_s.step()
        opt_f.step()

    for ps, pf in zip(p_single, p_foreach):
        assert tp.allclose(ps, pf, atol=1e-6, rtol=1e-6)

    # Real convergence on a 2-layer MLP regression problem
    tp.manual_seed(7)
    x = tp.randn(32, 8, device=device)
    target = tp.sin(x[:, :4]) + 0.5 * x[:, 4:]
    model = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 4)).to(device)
    opt = Lion(model.parameters(), lr=3e-3, weight_decay=1e-2, foreach=True)

    init_loss = float(F.mse_loss(model(x), target).item())
    for _ in range(120):
        opt.zero_grad()
        loss = F.mse_loss(model(x), target)
        loss.backward()
        opt.step()
    final_loss = float(F.mse_loss(model(x), target).item())
    assert final_loss < init_loss * 0.15

    # state_dict roundtrip resumes identically
    sd = copy.deepcopy(opt.state_dict())
    assert len(sd["state"]) == len(list(model.parameters()))
    assert all("exp_avg" in s for s in sd["state"].values())
    model_copy = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 4)).to(device)
    model_copy.load_state_dict(copy.deepcopy(model.state_dict()))
    opt_copy = Lion(model_copy.parameters(), lr=3e-3, weight_decay=1e-2, foreach=True)
    opt_copy.load_state_dict(sd)

    for _ in range(3):
        opt.zero_grad()
        F.mse_loss(model(x), target).backward()
        opt.step()

        opt_copy.zero_grad()
        F.mse_loss(model_copy(x), target).backward()
        opt_copy.step()

    for p1, p2 in zip(model.parameters(), model_copy.parameters()):
        assert tp.allclose(p1, p2, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_schedule_free_adamw_swap_foreach_convergence_and_state_dict(device):
    # 1. Exact agreement between foreach=False and foreach=True (with warmup, wd, r)
    tp.manual_seed(303)
    p_s = [
        nn.Parameter(tp.randn(6, 5, device=device)),
        nn.Parameter(tp.randn(5, device=device)),
    ]
    p_f = [nn.Parameter(p.detach().clone()) for p in p_s]

    opt_s = AdamWScheduleFree(
        p_s, lr=0.05, betas=(0.9, 0.999), weight_decay=0.01, warmup_steps=3, r=0.5, foreach=False
    )
    opt_f = AdamWScheduleFree(
        p_f, lr=0.05, betas=(0.9, 0.999), weight_decay=0.01, warmup_steps=3, r=0.5, foreach=True
    )

    for step_idx in range(8):
        tp.manual_seed(400 + step_idx)
        grads = [tp.randn_like(p) for p in p_s]
        for p, g in zip(p_s, grads):
            p.grad = g.clone()
        for p, g in zip(p_f, grads):
            p.grad = g.clone()
        opt_s.step()
        opt_f.step()

    for ps, pf in zip(p_s, p_f):
        assert tp.allclose(ps, pf, atol=1e-5, rtol=1e-5)

    # 2. train() / eval() iterate swap roundtrip & idempotency & guard
    y_before = [p.detach().clone() for p in p_f]
    opt_f.eval()
    x_eval = [p.detach().clone() for p in p_f]
    # After multiple steps, eval iterate x differs from train iterate y
    assert not tp.allclose(x_eval[0], y_before[0], atol=1e-6)
    # Repeated eval() is a no-op
    opt_f.eval()
    assert tp.allclose(p_f[0], x_eval[0], atol=1e-7)
    # step() in eval mode raises RuntimeError
    with pytest.raises(RuntimeError, match="eval mode"):
        opt_f.step()
    # Swapping back to train() restores exact y
    opt_f.train()
    for p, yb in zip(p_f, y_before):
        assert tp.allclose(p, yb, atol=1e-5, rtol=1e-5)
    # Repeated train() is a no-op
    opt_f.train()
    assert tp.allclose(p_f[0], y_before[0], atol=1e-5)

    # 3. Real convergence on a quadratic + MLP task
    tp.manual_seed(11)
    target_w = tp.randn(8, 4, device=device)
    x = tp.randn(48, 8, device=device)
    y_target = x @ target_w
    net = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 4)).to(device)
    opt = AdamWScheduleFree(
        net.parameters(), lr=2e-2, warmup_steps=10, weight_decay=1e-3, foreach=True
    )
    opt.train()
    init_loss = float(F.mse_loss(net(x), y_target).item())
    for _ in range(150):
        opt.zero_grad()
        loss = F.mse_loss(net(x), y_target)
        loss.backward()
        opt.step()

    opt.eval()
    eval_loss = float(F.mse_loss(net(x), y_target).item())
    assert eval_loss < init_loss * 0.1

    # 4. state_dict roundtrip preserves eval/train state & resumes identically
    opt.train()
    sd = copy.deepcopy(opt.state_dict())
    assert all("z" in s and "exp_avg_sq" in s for s in sd["state"].values())
    net2 = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 4)).to(device)
    net2.load_state_dict(copy.deepcopy(net.state_dict()))
    opt2 = AdamWScheduleFree(
        net2.parameters(), lr=2e-2, warmup_steps=10, weight_decay=1e-3, foreach=True
    )
    opt2.load_state_dict(sd)
    assert opt2.param_groups[0]["k"] == 150
    assert opt2.param_groups[0]["train_mode"] is True

    for _ in range(4):
        opt.zero_grad()
        F.mse_loss(net(x), y_target).backward()
        opt.step()

        opt2.zero_grad()
        F.mse_loss(net2(x), y_target).backward()
        opt2.step()

    opt.eval()
    opt2.eval()
    for p1, p2 in zip(net.parameters(), net2.parameters()):
        assert tp.allclose(p1, p2, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. flex_attention Public API Module (Eager + Compiled)
# ---------------------------------------------------------------------------
def _causal_mask_mod(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


@pytest.mark.parametrize("device", DEVICES)
def test_flex_attention_public_api_eager_and_aux(device):
    import tensorplay.nn.attention.flex_attention as fa
    from tensorplay.nn.attention.flex_attention import (
        AuxOutput,
        AuxRequest,
        BlockMask,
        FlexKernelOptions,
        and_masks,
        create_block_mask,
        create_mask,
        flex_attention,
        noop_mask,
        or_masks,
    )

    assert fa.flex_attention is flex_attention
    assert tp.nn.attention.flex_attention is fa
    assert FlexKernelOptions is not None
    assert callable(and_masks) and callable(or_masks) and callable(noop_mask)
    assert callable(create_mask)

    tp.manual_seed(42)
    q = tp.randn(1, 2, 128, 32, device=device)
    k = tp.randn(1, 2, 128, 32, device=device)
    v = tp.randn(1, 2, 128, 32, device=device)
    bm = create_block_mask(_causal_mask_mod, 1, 1, 128, 128, device=device)
    assert isinstance(bm, BlockMask)

    out = flex_attention(q, k, v, block_mask=bm)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert tp.allclose(out, ref, atol=1e-3, rtol=1e-3)

    out_aux, aux = flex_attention(
        q, k, v, block_mask=bm, return_aux=AuxRequest(lse=True)
    )
    assert isinstance(aux, AuxOutput)
    assert aux.lse is not None and aux.lse.shape == (1, 2, 128)
    assert tp.allclose(out_aux, ref, atol=1e-3, rtol=1e-3)


@requires_cuda
def test_flex_attention_compiled_cuda():
    from tensorplay.nn.attention.flex_attention import (
        create_block_mask,
        flex_attention,
    )

    tp.manual_seed(55)
    bm = create_block_mask(_causal_mask_mod, 1, 1, 128, 128, device="cuda")
    q = tp.randn(1, 4, 128, 32, device="cuda")
    k = tp.randn(1, 4, 128, 32, device="cuda")
    v = tp.randn(1, 4, 128, 32, device="cuda")

    compiled_fn = tp.compile(
        lambda q_, k_, v_: flex_attention(q_, k_, v_, block_mask=bm),
        backend="stax",
        fullgraph=True,
    )
    out = compiled_fn(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert out.shape == ref.shape
    assert tp.allclose(out, ref, atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# 5. FlopCounterMode & Chrome Trace with_flops Metadata
# ---------------------------------------------------------------------------
class _MiniVisionTransformerBlock(nn.Module):
    """Combines Conv2d stem + Linear QKV/out + SDPA + MLP for FLOP validation."""

    def __init__(self, in_ch=3, embed_dim=32, num_heads=4):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, embed_dim, kernel_size=2, stride=2, bias=True)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        # x: [B, 3, 8, 8] -> [B, 32, 4, 4] -> tokens [B, 16, 32]
        feat = self.stem(x)
        b, c, h, w = feat.shape
        tokens = feat.reshape(b, c, h * w).transpose(1, 2)
        qkv = self.qkv(tokens)
        q, k, v = qkv.chunk(3, dim=-1)
        s = h * w
        q = q.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, s, c)
        return self.proj(attn)


@pytest.mark.parametrize("device", DEVICES)
def test_flop_counter_mode_standalone_ops(device):
    # mm: 2 * M * N * K
    a = tp.randn(16, 32, device=device)
    b = tp.randn(32, 24, device=device)
    with FlopCounterMode(display=False) as fc:
        _ = tp.mm(a, b)
    assert fc.get_total_flops() == 2 * 16 * 24 * 32

    # addmm: 2 * M * N * K
    bias = tp.randn(16, 24, device=device)
    with FlopCounterMode(display=False) as fc:
        _ = tp.addmm(bias, a, b)
    assert fc.get_total_flops() == 2 * 16 * 24 * 32

    # bmm & baddbmm: 2 * B * M * N * K
    ba = tp.randn(3, 8, 16, device=device)
    bb = tp.randn(3, 16, 10, device=device)
    bc = tp.randn(3, 8, 10, device=device)
    with FlopCounterMode(display=False) as fc:
        _ = tp.bmm(ba, bb)
        _ = tp.baddbmm(bc, ba, bb)
    assert fc.get_total_flops() == 2 * (2 * 3 * 8 * 10 * 16)

    # grouped_mm (2D @ 3D): 2 * M * N * K
    gx = tp.randn(20, 16, device=device)
    gw = tp.randn(4, 16, 12, device=device)
    offs = tp.tensor([5, 10, 15, 20], dtype=tp.int32, device=device)
    with FlopCounterMode(display=False) as fc:
        _ = F.grouped_mm(gx, gw, offs)
    assert fc.get_total_flops() == 2 * 20 * 12 * 16


@pytest.mark.parametrize("device", DEVICES)
def test_flop_counter_mode_transformer_conv_fwd_and_bwd(device):
    B, C_in, H, W = 2, 3, 8, 8
    D, H_attn = 32, 4
    S = (H // 2) * (W // 2)  # 16
    Hd = D // H_attn  # 8

    block = _MiniVisionTransformerBlock(C_in, D, H_attn).to(device)
    x = tp.randn(B, C_in, H, W, device=device, requires_grad=True)

    # Theoretical forward FLOPs
    conv_fwd = 2 * B * D * C_in * 2 * 2 * (H // 2) * (W // 2)
    qkv_fwd = 2 * (B * S) * (3 * D) * D
    sdpa_fwd = 2 * (B * H_attn) * S * S * Hd + 2 * (B * H_attn) * S * Hd * S  # 4*B*H*S^2*Hd
    proj_fwd = 2 * (B * S) * D * D
    expected_fwd = conv_fwd + qkv_fwd + sdpa_fwd + proj_fwd

    # Forward only
    with FlopCounterMode(display=False) as fc_fwd:
        out = block(x)
    assert fc_fwd.get_total_flops() == expected_fwd
    counts_fwd = fc_fwd.get_flop_counts()
    assert "_MiniVisionTransformerBlock" in counts_fwd
    assert "_MiniVisionTransformerBlock.stem" in counts_fwd
    assert "_MiniVisionTransformerBlock.qkv" in counts_fwd
    assert "_MiniVisionTransformerBlock.proj" in counts_fwd
    assert sum(counts_fwd["_MiniVisionTransformerBlock.stem"].values()) == conv_fwd
    assert sum(counts_fwd["_MiniVisionTransformerBlock.qkv"].values()) == qkv_fwd
    assert sum(counts_fwd["_MiniVisionTransformerBlock.proj"].values()) == proj_fwd

    # Forward + Backward:
    # - conv: fwd + grad_input + grad_weight = 3 * conv_fwd
    # - linear (qkv, proj): fwd + grad_input + grad_weight = 3 * linear_fwd
    # - sdpa: fwd (2 bmm) + bwd (5 bmm) = 7/2 * sdpa_fwd
    expected_bwd = 2 * conv_fwd + 2 * qkv_fwd + 2 * proj_fwd + (5 * 2 * (B * H_attn) * S * S * Hd)
    expected_total = expected_fwd + expected_bwd

    x2 = tp.randn(B, C_in, H, W, device=device, requires_grad=True)
    with FlopCounterMode(display=False) as fc_all:
        block(x2).sum().backward()
    assert fc_all.get_total_flops() == expected_total

    table = fc_all.get_table(depth=3)
    assert "_MiniVisionTransformerBlock" in table
    assert "stem" in table
    assert "qkv" in table
    assert "proj" in table


def test_chrome_trace_export_propagates_with_flops(tmp_path):
    # with_flops=True -> doc["with_flops"] is True and matmul event includes args["flops"]
    a = tp.randn(16, 32)
    b = tp.randn(32, 24)
    with tp.profiler.profile(with_flops=True) as prof_on:
        _ = tp.mm(a, b)
    trace_on = tmp_path / "trace_with_flops.json"
    prof_on.export_chrome_trace(trace_on, torch_compat=True)
    doc_on = json.loads(trace_on.read_text())
    assert doc_on["with_flops"] is True
    mm_events = [
        ev
        for ev in doc_on["traceEvents"]
        if ev.get("cat") == "cpu_op" and ev.get("name") == "mm"
    ]
    assert mm_events, "expected recorded mm event in chrome trace"
    assert mm_events[0]["args"].get("flops") == 2 * 16 * 24 * 32

    # with_flops=False -> doc["with_flops"] is False
    with tp.profiler.profile(with_flops=False) as prof_off:
        _ = tp.mm(a, b)
    trace_off = tmp_path / "trace_no_flops.json"
    prof_off.export_chrome_trace(trace_off, torch_compat=True)
    doc_off = json.loads(trace_off.read_text())
    assert doc_off["with_flops"] is False


# ---------------------------------------------------------------------------
# 6. tensorplay.utils.data Submodule Layout, _move_to_device, RandomSampler
# ---------------------------------------------------------------------------
def test_utils_data_standard_submodule_layout():
    import tensorplay.utils.data as data_pkg
    from tensorplay.utils.data.dataloader import (
        DataLoader,
        default_collate,
        default_convert,
        get_worker_info,
    )
    from tensorplay.utils.data.dataset import (
        ChainDataset,
        ConcatDataset,
        Dataset,
        IterableDataset,
        StackDataset,
        Subset,
        TensorDataset,
        random_split,
    )
    from tensorplay.utils.data.distributed import DistributedSampler
    from tensorplay.utils.data.sampler import (
        BatchSampler,
        RandomSampler,
        Sampler,
        SequentialSampler,
        SubsetRandomSampler,
        WeightedRandomSampler,
    )

    assert DistributedSampler is data_pkg.DistributedSampler
    assert Dataset is data_pkg.Dataset
    assert IterableDataset is data_pkg.IterableDataset
    assert TensorDataset is data_pkg.TensorDataset
    assert ConcatDataset is data_pkg.ConcatDataset
    assert ChainDataset is data_pkg.ChainDataset
    assert Subset is data_pkg.Subset
    assert StackDataset is data_pkg.StackDataset
    assert random_split is data_pkg.random_split
    assert Sampler is data_pkg.Sampler
    assert SequentialSampler is data_pkg.SequentialSampler
    assert RandomSampler is data_pkg.RandomSampler
    assert SubsetRandomSampler is data_pkg.SubsetRandomSampler
    assert WeightedRandomSampler is data_pkg.WeightedRandomSampler
    assert BatchSampler is data_pkg.BatchSampler
    assert DataLoader is data_pkg.DataLoader
    assert default_collate is data_pkg.default_collate
    assert default_convert is data_pkg.default_convert
    assert get_worker_info is data_pkg.get_worker_info

    # DistributedSampler works via submodule import
    ds = TensorDataset(tp.arange(10))
    sampler = DistributedSampler(ds, num_replicas=2, rank=1, shuffle=True, seed=0)
    assert len(list(sampler)) == 5


def test_dataloader_move_to_device_is_device_agnostic():
    from tensorplay.utils.data.dataloader import DataLoader
    from tensorplay.utils.data.dataset import TensorDataset

    Pair = namedtuple("Pair", ["x", "y"])
    ds = TensorDataset(tp.randn(6, 4), tp.arange(6))

    # Works with string "cpu" and tp.device("cpu")
    for cpu_dev in ("cpu", tp.device("cpu")):
        loader = DataLoader(ds, batch_size=3, device=cpu_dev)
        batches = list(loader)
        assert len(batches) == 2
        assert batches[0][0].device.type == "cpu"

    # Non-CPU, non-CUDA backend ("meta") dispatches generically via .to(device, non_blocking=...)
    meta_loader = DataLoader(ds, batch_size=3, device="meta")
    meta_batches = list(meta_loader)
    assert len(meta_batches) == 2
    assert meta_batches[0][0].device.type == "meta"
    assert meta_batches[0][0].shape == (3, 4)

    # Nested dict / list / namedtuple preservation
    nested = {
        "pair": Pair(tp.ones(2), tp.zeros(2)),
        "items": [tp.ones(3), "label"],
    }
    moved = meta_loader._move_to_device(nested)
    assert isinstance(moved["pair"], Pair)
    assert moved["pair"].x.device.type == "meta"
    assert moved["items"][0].device.type == "meta"
    assert moved["items"][1] == "label"

    if HAS_CUDA:
        cuda_loader = DataLoader(ds, batch_size=3, pin_memory=True, device=tp.device("cuda:0"))
        cuda_batches = list(cuda_loader)
        assert len(cuda_batches) == 2
        assert cuda_batches[0][0].device.type == "cuda"
        assert cuda_batches[0][1].device.type == "cuda"


def _seeded_gen(seed: int) -> tp.Generator:
    gen = tp.Generator()
    gen.manual_seed(seed)
    return gen


def test_random_sampler_chunked_streaming_and_reproducibility():
    from tensorplay.utils.data.sampler import RandomSampler

    # Crosses the 1024-element internal chunk boundary without replacement
    data_source = list(range(2500))
    g1 = _seeded_gen(1234)
    g2 = _seeded_gen(1234)
    s1 = list(RandomSampler(data_source, replacement=False, generator=g1))
    s2 = list(RandomSampler(data_source, replacement=False, generator=g2))
    assert s1 == s2
    assert len(s1) == 2500
    assert sorted(s1) == data_source

    # Partial iteration does not corrupt global RNG or hold locks
    g_part = _seeded_gen(99)
    it = iter(RandomSampler(data_source, replacement=False, generator=g_part))
    first_ten = [next(it) for _ in range(10)]
    assert len(set(first_ten)) == 10
    tp.manual_seed(77)
    r_a = tp.rand(4)
    tp.manual_seed(77)
    r_b = tp.rand(4)
    assert tp.allclose(r_a, r_b)

    # num_samples > len(data_source) without replacement & with replacement
    g3 = _seeded_gen(55)
    over = list(RandomSampler(list(range(10)), replacement=False, num_samples=25, generator=g3))
    assert len(over) == 25
    assert sorted(over[:10]) == list(range(10))
    assert sorted(over[10:20]) == list(range(10))
    assert len(set(over[20:])) == 5

    g4 = _seeded_gen(55)
    g5 = _seeded_gen(55)
    rep1 = list(RandomSampler(list(range(10)), replacement=True, num_samples=100, generator=g4))
    rep2 = list(RandomSampler(list(range(10)), replacement=True, num_samples=100, generator=g5))
    assert rep1 == rep2 and len(rep1) == 100
