"""Phase 7 Stax & .play AOT packaging regression tests (P1-37, P1-39, P1-44, P1-45)."""

from __future__ import annotations

import warnings

import pytest
import sympy

import tensorplay as tp
import tensorplay.nn as nn


CUDA_AVAILABLE = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required")


# ---------------------------------------------------------------------------
# P1-37: non-persistent buffers & optional None inputs in compile_play
# ---------------------------------------------------------------------------


def test_p1_37_compile_play_non_persistent_buffer_and_mla_cpu(tmp_path):
    """compile_play must resolve non-persistent buffers (e.g. rope.inv_freq) on CPU."""
    from tensorplay.nn.modules.latent_attention import MultiheadLatentAttention

    tp.manual_seed(0)
    model = MultiheadLatentAttention(64, 4, 16, 16, 8, 16, q_lora_rank=24).eval()
    x = tp.randn(2, 16, 64)
    play_path = tmp_path / "mla_cpu.play"

    tp.export.compile_play(model, [x], str(play_path), targets=("cpu",))
    runner = tp.export.load_play(str(play_path), device="cpu")
    try:
        with tp.no_grad():
            ref = model(x)
            got = runner(x)
        assert float((got - ref).abs().max().item()) < 1e-5
    finally:
        runner.close()


@requires_cuda
def test_p1_37_compile_play_mla_cuda(tmp_path):
    """compile_play must resolve non-persistent buffers and internal views on CUDA."""
    from tensorplay.nn.modules.latent_attention import MultiheadLatentAttention

    tp.manual_seed(1)
    model = MultiheadLatentAttention(64, 4, 16, 16, 8, 16, q_lora_rank=24).cuda().eval()
    x = tp.randn(2, 16, 64, device="cuda")
    play_path = tmp_path / "mla_cuda.play"

    tp.export.compile_play(model, [x], str(play_path), targets=("cuda",))
    runner = tp.export.load_play(str(play_path), device="cuda")
    try:
        with tp.no_grad():
            ref = model(x)
            got = runner(x)
        assert float((got - ref).abs().max().item()) < 1e-5
    finally:
        runner.close()


def test_p1_37_non_persistent_buffer_module(tmp_path):
    """A custom module with persistent=False buffer compiles cleanly to .play."""

    class ScaledShift(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(16, 16)
            self.register_buffer("scale", tp.linspace(0.5, 1.5, 16), persistent=False)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            return self.linear(x) * self.scale

    tp.manual_seed(2)
    model = ScaledShift().eval()
    x = tp.randn(3, 16)
    play_path = tmp_path / "non_persistent.play"

    tp.export.compile_play(model, [x], str(play_path), targets=("cpu",))
    runner = tp.export.load_play(str(play_path), device="cpu")
    try:
        with tp.no_grad():
            ref = model(x)
            got = runner(x)
        assert float((got - ref).abs().max().item()) < 1e-5
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# P1-44: functional.rms_norm vs _extern.rms_norm lowering collision
# ---------------------------------------------------------------------------


def test_p1_44_rmsnorm_target_names_disjoint():
    """_extern.rms_norm and functional.rms_norm must dispatch to distinct keys."""
    from tensorplay.compiler.backends.stax.op_lowerings import LOWERINGS, target_name

    assert target_name(tp.nn.functional.rms_norm) == "rms_norm"
    assert "rms_norm" in LOWERINGS
    assert "_extern.rms_norm" in LOWERINGS
    assert LOWERINGS["rms_norm"] is not LOWERINGS["_extern.rms_norm"]

    try:
        from tensorplay.compiler.backends.stax.codegen.cutedsl.kernels import _extern

        assert target_name(_extern.rms_norm) == "_extern.rms_norm"
    except ImportError:
        pass


@pytest.mark.parametrize("eps", [None, 1e-6])
@pytest.mark.parametrize("affine", [True, False])
def test_p1_44_compile_play_rmsnorm_cpu(tmp_path, eps, affine):
    """compile_play must succeed on nn.RMSNorm models on CPU."""
    tp.manual_seed(3)
    model = nn.Sequential(
        nn.Linear(32, 64),
        nn.RMSNorm(64, eps=eps, elementwise_affine=affine),
        nn.Linear(64, 10),
    ).eval()
    x = tp.randn(4, 32)
    play_path = tmp_path / f"rmsnorm_cpu_{eps}_{affine}.play"

    tp.export.compile_play(model, [x], str(play_path), targets=("cpu",))
    runner = tp.export.load_play(str(play_path), device="cpu")
    try:
        with tp.no_grad():
            ref = model(x)
            got = runner(x)
        assert float((got - ref).abs().max().item()) < 1e-5
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# P1-45: CUDA compile_play with transposed nn.Linear constant views
# ---------------------------------------------------------------------------


@requires_cuda
def test_p1_45_compile_play_cuda_linear_layernorm_and_rmsnorm(tmp_path):
    """CUDA compile_play must package constant transposed nn.Linear views and support hot-swap."""
    tp.manual_seed(4)
    for tag, norm in (("ln", nn.LayerNorm(64)), ("rms", nn.RMSNorm(64))):
        model = nn.Sequential(
            nn.Linear(32, 64),
            norm,
            nn.ReLU(),
            nn.Linear(64, 10),
        ).cuda().eval()
        x = tp.randn(4, 32, device="cuda")
        play_path = tmp_path / f"cuda_{tag}.play"

        tp.export.compile_play(model, [x], str(play_path), targets=("cuda",))
        runner = tp.export.load_play(str(play_path), device="cuda")
        try:
            with tp.no_grad():
                ref = model(x)
                got = runner(x)
            assert got.device.type == "cuda"
            assert float((got - ref).abs().max().item()) < 1e-5

            # Verify weight hot-swap using original (out_features, in_features) shapes.
            new_state = {k: v.detach().cpu() * 0.5 for k, v in model.state_dict().items()}
            runner.load_constants(
                new_state, check_full_update=True, user_managed=False, allow_h2d_copy=True
            )
            model.load_state_dict({k: v.cuda() for k, v in new_state.items()})
            with tp.no_grad():
                ref2 = model(x)
                got2 = runner(x)
            assert float((got2 - ref2).abs().max().item()) < 1e-5
        finally:
            runner.close()


# ---------------------------------------------------------------------------
# P1-39: symbolic-int linear.default lowering & unbounded mod value ranges
# ---------------------------------------------------------------------------


def test_p1_39_unbounded_int_infinity_mod_and_sign_arithmetic():
    """Value-range mod on [-int_oo, int_oo] and negative integer infinity sign ops must not fail."""
    from tensorplay.compiler.backends.stax.bounds import ValueRangeAnalysis
    from tensorplay.graph.experimental.sympy_functions import (
        SymPyValueRangeAnalysis,
        ValueRanges,
        bound_sympy,
        int_oo,
    )

    assert (-int_oo) * 32 == -int_oo
    assert (-int_oo) * (-32) == int_oo
    assert (-int_oo) / 32 == -int_oo
    assert (-int_oo) / (-32) == sympy.S.Infinity
    assert (-int_oo <= -sympy.S.Infinity) is sympy.false
    assert (-int_oo <= 0) is sympy.true
    assert (int_oo % 32) is sympy.S.NaN
    assert ((-int_oo) % 32) is sympy.S.NaN

    r_sym = SymPyValueRangeAnalysis.mod(ValueRanges(-int_oo, int_oo), ValueRanges(32, 32))
    r_stax = ValueRangeAnalysis.mod(ValueRanges(-int_oo, int_oo), ValueRanges(32, 32))
    s = sympy.Symbol("s", integer=True)
    r_bound = bound_sympy(sympy.Mod(s, 32), {s: ValueRanges(-int_oo, int_oo)})
    for r in (r_sym, r_stax, r_bound):
        assert (int(r.lower), int(r.upper)) == (-31, 31)


@requires_cuda
@pytest.mark.parametrize("use_bias", [False, True])
def test_p1_39_symbolic_linear_cuda_no_fallback(use_bias):
    """Dynamic-shape 3D/4D CUDA linear must lower cleanly without symbolic-int fallback."""
    tp.manual_seed(5)

    class DynLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(32, 48, bias=use_bias)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            return tp.relu(self.fc(x))

    m_e = DynLinear().cuda()
    m_c = DynLinear().cuda()
    m_c.load_state_dict(m_e.state_dict())
    compiled = tp.compile(m_c, dynamic=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for t_steps, batch in ((4, 3), (6, 5)):
            x_e = tp.randn(t_steps, batch, 8, 32, device="cuda", requires_grad=True)
            x_c = x_e.detach().clone().requires_grad_(True)
            y_e = m_e(x_e)
            y_c = compiled(x_c)
            assert float((y_e - y_c).abs().max().item()) < 1e-5
            y_e.sum().backward()
            y_c.sum().backward()
            assert float((x_e.grad - x_c.grad).abs().max().item()) < 1e-4

    fallbacks = [str(w.message) for w in caught if "Stax lowering failed" in str(w.message)]
    assert not fallbacks, f"Unexpected Stax fallback warnings: {fallbacks}"
