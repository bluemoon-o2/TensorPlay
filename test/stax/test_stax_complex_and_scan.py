"""Tests for Stax complex lowering, selective scan rematerialization, degenerate bmm, and layout probing."""

from __future__ import annotations

import warnings

import pytest
import tensorplay as tp
import tensorplay.nn as nn


CUDA_AVAILABLE = tp.cuda.is_available()


# ---------------------------------------------------------------------------
# Stax complex64/complex128 lowering on CPU & CUDA (strict_native=True)
# ---------------------------------------------------------------------------


def _fft_conv(u: tp.Tensor, k: tp.Tensor) -> tp.Tensor:
    seqlen = u.shape[-1]
    n_fft = 2 * seqlen
    return tp.fft.irfft(
        tp.fft.rfft(u, n=n_fft, dim=-1)
        * tp.fft.rfft(k, n=n_fft, dim=-1).unsqueeze(0),
        n=n_fft,
        dim=-1,
    )[..., :seqlen]


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if CUDA_AVAILABLE else []),
)
@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
def test_fft_conv_strict_native_fwd_bwd(device, dtype):
    tp.compiler.reset()
    tp.manual_seed(3)
    u_ref = tp.randn(2, 4, 16, device=device, dtype=dtype, requires_grad=True)
    k_ref = tp.randn(4, 16, device=device, dtype=dtype, requires_grad=True)
    u_cmp = u_ref.detach().clone().requires_grad_(True)
    k_cmp = k_ref.detach().clone().requires_grad_(True)

    y_ref = _fft_conv(u_ref, k_ref)
    (y_ref ** 2).mean().backward()

    compiled = tp.compile(_fft_conv, strict_native=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y_cmp = compiled(u_cmp, k_cmp)
        (y_cmp ** 2).mean().backward()

    fallback_warnings = [
        str(w.message) for w in caught if "Stax lowering failed" in str(w.message)
    ]
    assert not fallback_warnings, f"Unexpected Stax fallback warnings: {fallback_warnings}"

    atol = 1e-4 if dtype == tp.float32 else 1e-8
    assert tp.allclose(y_cmp, y_ref, atol=atol, rtol=atol)
    assert tp.allclose(u_cmp.grad, u_ref.grad, atol=atol, rtol=atol)
    assert tp.allclose(k_cmp.grad, k_ref.grad, atol=atol, rtol=atol)
    tp.compiler.reset()


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if CUDA_AVAILABLE else []),
)
def test_complex_vandermonde_kernel_strict_native(device):
    tp.compiler.reset()

    def s4_kernel(log_dt, log_a_re, a_im, c_re, c_im):
        dt = tp.exp(log_dt).unsqueeze(-1)
        a = tp.complex(-tp.exp(log_a_re), a_im)
        c = tp.complex(c_re, c_im)
        idx = tp.arange(16, device=log_dt.device, dtype=tp.float32)
        vand = tp.exp((a * dt).unsqueeze(-1) * idx)
        return (c.unsqueeze(-1) * vand).real.sum(dim=1) * dt

    tp.manual_seed(4)
    args_ref = [
        tp.randn(8, device=device, requires_grad=True),
        tp.randn(8, 4, device=device, requires_grad=True),
        tp.randn(8, 4, device=device, requires_grad=True),
        tp.randn(8, 4, device=device, requires_grad=True),
        tp.randn(8, 4, device=device, requires_grad=True),
    ]
    args_cmp = [a.detach().clone().requires_grad_(True) for a in args_ref]

    y_ref = s4_kernel(*args_ref)
    y_ref.pow(2).sum().backward()

    compiled = tp.compile(s4_kernel, strict_native=True)
    y_cmp = compiled(*args_cmp)
    y_cmp.pow(2).sum().backward()

    assert tp.allclose(y_cmp, y_ref, atol=1e-4, rtol=1e-4)
    for r, c in zip(args_ref, args_cmp):
        assert tp.allclose(c.grad, r.grad, atol=1e-4, rtol=1e-4)
    tp.compiler.reset()


# ---------------------------------------------------------------------------
# Selective scan rematerialization, degenerate bmm, local-list pruning, layout probe
# ---------------------------------------------------------------------------


def _selective_scan(u, delta, A, B, C, D):
    bsz, seqlen, d_in = u.shape
    d_state = A.shape[1]
    u_f = u.float()
    delta_f = delta.float()
    dA = tp.exp(tp.einsum("bld,dn->bldn", delta_f, A.float()))
    dB_u = tp.einsum("bld,bln,bld->bldn", delta_f, B.float(), u_f)
    h = tp.zeros((bsz, d_in, d_state), device=u.device, dtype=tp.float32)
    ys = []
    for t in range(seqlen):
        h = dA[:, t] * h + dB_u[:, t]
        y_t = tp.einsum("bdn,bn->bd", h, C.float()[:, t])
        ys.append(y_t)
    y = tp.stack(ys, dim=1) + u_f * D.float()
    return y.to(u.dtype)


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if CUDA_AVAILABLE else []),
)
@pytest.mark.parametrize(
    "shape_a,shape_b",
    [
        ((4, 16, 1), (4, 1, 8)),    # K == 1 outer product
        ((4, 16, 8), (4, 8, 1)),    # N == 1 batched matvec
        ((4, 1, 16), (4, 16, 8)),   # M == 1 batched vecmat
        ((4, 1, 12), (4, 12, 1)),   # M == 1 and N == 1 dot product
    ],
)
def test_degenerate_bmm_and_matmul_accuracy(device, shape_a, shape_b):
    tp.compiler.reset()
    tp.manual_seed(5)
    for fn in (lambda a, b: tp.bmm(a, b), lambda a, b: tp.matmul(a, b)):
        a_ref = tp.randn(*shape_a, device=device, requires_grad=True)
        b_ref = tp.randn(*shape_b, device=device, requires_grad=True)
        a_cmp = a_ref.detach().clone().requires_grad_(True)
        b_cmp = b_ref.detach().clone().requires_grad_(True)

        y_ref = fn(a_ref, b_ref)
        y_ref.pow(2).sum().backward()

        compiled = tp.compile(fn, strict_native=True)
        y_cmp = compiled(a_cmp, b_cmp)
        y_cmp.pow(2).sum().backward()

        assert tp.allclose(y_cmp, y_ref, atol=1e-4, rtol=1e-4)
        assert tp.allclose(a_cmp.grad, a_ref.grad, atol=1e-4, rtol=1e-4)
        assert tp.allclose(b_cmp.grad, b_ref.grad, atol=1e-4, rtol=1e-4)
    tp.compiler.reset()


def test_local_list_append_does_not_record_external_actions():
    tp.compiler.reset()

    def local_loop(x: tp.Tensor) -> tp.Tensor:
        ys = []
        h = x
        for _ in range(8):
            h = h * 0.9 + x
            ys.append(h)
        return tp.stack(ys, dim=1)

    compiled = tp.compile(local_loop, backend="eager")
    x = tp.randn(2, 4)
    for _ in range(3):
        out = compiled(x)
        assert tp.allclose(out, local_loop(x), atol=1e-5, rtol=1e-5)

    disp = getattr(compiled, "_tensorplay_dispatcher", compiled)
    art = next(iter(disp._tensorplay_cache.values()))
    # Purely local ys.append must be pruned so _FrameCompiled is not wrapped.
    assert getattr(art, "_extra_count", 0) == 0
    assert not hasattr(art, "_actions")
    tp.compiler.reset()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_selective_scan_compiled_accuracy_remat_and_no_step_leak(dtype):
    tp.compiler.reset()
    tp.manual_seed(6)
    B, L, D, N = 4, 12, 64, 16
    u_ref = tp.randn(B, L, D, device="cuda", dtype=dtype, requires_grad=True)
    delta_ref = (tp.rand(B, L, D, device="cuda", dtype=dtype) * 0.1).detach().requires_grad_(True)
    A_ref = (-tp.rand(D, N, device="cuda", dtype=tp.float32) - 0.1).detach().requires_grad_(True)
    B_ref = tp.randn(B, L, N, device="cuda", dtype=dtype, requires_grad=True)
    C_ref = tp.randn(B, L, N, device="cuda", dtype=dtype, requires_grad=True)
    D_ref = tp.ones(D, device="cuda", dtype=tp.float32, requires_grad=True)

    refs = (u_ref, delta_ref, A_ref, B_ref, C_ref, D_ref)
    cmps = tuple(t.detach().clone().requires_grad_(True) for t in refs)

    y_ref = _selective_scan(*refs)
    y_ref.float().pow(2).mean().backward()

    compiled = tp.compile(_selective_scan)
    y_cmp = compiled(*cmps)
    y_cmp.float().pow(2).mean().backward()

    atol = 1e-3 if dtype == tp.float32 else 2e-2
    rtol = 1e-3 if dtype == tp.float32 else 2e-2
    assert tp.allclose(y_cmp.float(), y_ref.float(), atol=atol, rtol=rtol)
    for r, c in zip(refs, cmps):
        assert tp.allclose(c.grad.float(), r.grad.float(), atol=atol, rtol=rtol)

    # Verify exp (dA) is rematerialized instead of saved in forward outputs.
    disp = getattr(compiled, "_tensorplay_dispatcher", compiled)
    art = next(iter(disp._tensorplay_cache.values()))
    inner = getattr(art, "_compiled", art)
    _joint, fw_gm, _bw_gm = inner._tensorplay_aot_graphs
    fw_outs = fw_gm.graph.output_node.args[0]
    saved_exp = [
        o for o in fw_outs if getattr(getattr(o, "target", None), "_opname", "") == "exp"
    ]
    assert not saved_exp, f"Expected dA exp to be rematerialized, found saved: {saved_exp}"

    # Verify steady-state CUDA memory does not grow across steps (no leak/cycle).
    def run_once():
        ins = tuple(t.detach().clone().requires_grad_(True) for t in refs)
        out = compiled(*ins)
        out.float().pow(2).mean().backward()

    run_once()
    tp.cuda.synchronize()
    mem_step1 = tp.cuda.memory_allocated()
    for _ in range(4):
        run_once()
    tp.cuda.synchronize()
    mem_step5 = tp.cuda.memory_allocated()
    # Allow at most 1 MB variance (zero per-step accumulation).
    assert mem_step5 - mem_step1 < 1024 * 1024, (
        f"Per-step CUDA memory growth detected: step1={mem_step1}, step5={mem_step5}"
    )
    tp.compiler.reset()


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if CUDA_AVAILABLE else []),
)
@pytest.mark.parametrize("dynamic", [False, True])
def test_strided_depthwise_conv1d_backward_layout_probe(device, dynamic):
    """Non-dense transposed Conv1d input backward must use target-device strides.

    When backward shape propagation runs on meta stand-ins, conv1d_grad_input
    metadata can report transposed strides while the target backend returns a
    row-major contiguous tensor; fallback layout probing must observe the real
    output strides so downstream fused transpose/cat kernels index accurately.
    """
    tp.compiler.reset()
    tp.manual_seed(7)

    class _GatedCausalConv(nn.Module):
        def __init__(self, d_model: int = 32, d_inner: int = 64) -> None:
            super().__init__()
            self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
            self.conv1d = nn.Conv1d(
                d_inner, d_inner, kernel_size=4, padding=3, groups=d_inner, bias=True
            )

        def forward(self, h: tp.Tensor) -> tp.Tensor:
            seqlen = h.shape[1]
            xz = self.in_proj(h)
            x, z = xz.chunk(2, dim=-1)
            x_conv = self.conv1d(x.transpose(1, 2))[..., :seqlen].transpose(1, 2)
            return (tp.nn.functional.silu(x_conv) * tp.nn.functional.silu(z)).sum()

    m_ref = _GatedCausalConv().to(device)
    m_cmp = _GatedCausalConv().to(device)
    m_cmp.load_state_dict(m_ref.state_dict())

    h_ref = tp.randn(4, 16, 32, device=device, requires_grad=True)
    h_cmp = h_ref.detach().clone().requires_grad_(True)

    loss_ref = m_ref(h_ref)
    loss_ref.backward()

    compiled = tp.compile(m_cmp, dynamic=dynamic)
    loss_cmp = compiled(h_cmp)
    loss_cmp.backward()

    assert tp.allclose(loss_cmp, loss_ref, atol=1e-4, rtol=1e-4)
    assert tp.allclose(h_cmp.grad, h_ref.grad, atol=1e-4, rtol=1e-4)
    for (name, p_ref), (_, p_cmp) in zip(
        m_ref.named_parameters(), m_cmp.named_parameters()
    ):
        assert tp.allclose(p_cmp.grad, p_ref.grad, atol=1e-4, rtol=1e-4), (
            f"Gradient mismatch on {name} (device={device}, dynamic={dynamic})"
        )
    tp.compiler.reset()


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if CUDA_AVAILABLE else []),
)
def test_strided_conv_transpose1d_backward_layout_probe(device):
    """Non-contiguous transposed ConvTranspose1d backward uses true output strides."""
    tp.compiler.reset()
    tp.manual_seed(8)

    class _GatedDeconv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 32, bias=False)
            self.deconv = nn.ConvTranspose1d(16, 16, kernel_size=3, bias=True)

        def forward(self, h: tp.Tensor) -> tp.Tensor:
            a, b = self.proj(h).chunk(2, dim=-1)
            y = self.deconv(a.transpose(1, 2))[..., : h.shape[1]].transpose(1, 2)
            return (y * b).sum()

    m_ref = _GatedDeconv().to(device)
    m_cmp = _GatedDeconv().to(device)
    m_cmp.load_state_dict(m_ref.state_dict())

    h_ref = tp.randn(3, 12, 16, device=device, requires_grad=True)
    h_cmp = h_ref.detach().clone().requires_grad_(True)

    m_ref(h_ref).backward()
    tp.compile(m_cmp)(h_cmp).backward()

    assert tp.allclose(h_cmp.grad, h_ref.grad, atol=1e-4, rtol=1e-4)
    for (name, p_ref), (_, p_cmp) in zip(
        m_ref.named_parameters(), m_cmp.named_parameters()
    ):
        assert tp.allclose(p_cmp.grad, p_ref.grad, atol=1e-4, rtol=1e-4), (
            f"Gradient mismatch on {name} (device={device})"
        )
    tp.compiler.reset()


def test_fallback_probe_skips_user_custom_op():
    """Fallback layout probing must not speculatively invoke user custom ops."""
    from tensorplay._stax.stax import stax
    from tensorplay.graph.passes.shape_prop import ShapeProp

    tp.compiler.reset()
    calls = 0

    @tp.library.custom_op("stax_probe::counted_inc", mutates_args=())
    def counted_inc(x: tp.Tensor) -> tp.Tensor:
        nonlocal calls
        calls += 1
        return x + 1.0

    x = tp.randn(4, 8)
    gm = tp.graph.Tracer().trace(
        lambda a: counted_inc(a) * 2.0,
        sample_inputs={"a": x},
    )
    ShapeProp([x])(gm)
    calls_before_lower = calls
    compiled = stax(gm, [x])
    # Lowering must not invoke user custom ops during fallback stride probing.
    assert calls == calls_before_lower
    out = compiled(x)
    assert calls == calls_before_lower + 1
    assert tp.allclose(out, (x + 1.0) * 2.0)
    tp.compiler.reset()
