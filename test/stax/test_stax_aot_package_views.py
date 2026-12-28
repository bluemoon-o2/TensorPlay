"""Tests for .play AOT packaging: non-persistent buffers, RMSNorm target disambiguation, and constant views."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn


CUDA_AVAILABLE = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required")


# ---------------------------------------------------------------------------
# Non-persistent buffers & optional None inputs in compile_play
# ---------------------------------------------------------------------------


def test_compile_play_non_persistent_buffer_and_mla_cpu(tmp_path):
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
def test_compile_play_mla_cuda(tmp_path):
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


def test_non_persistent_buffer_module(tmp_path):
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
# functional.rms_norm vs _extern.rms_norm lowering disambiguation
# ---------------------------------------------------------------------------


def test_rmsnorm_target_names_disjoint():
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
def test_compile_play_rmsnorm_cpu(tmp_path, eps, affine):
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
# CUDA compile_play with transposed nn.Linear constant views & hot-swap
# ---------------------------------------------------------------------------


@requires_cuda
def test_compile_play_cuda_linear_layernorm_and_rmsnorm(tmp_path):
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
