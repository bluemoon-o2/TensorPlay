"""Tests for CPU .play AOT build flags, 3D linear microkernel, and fast erf/GELU."""

from __future__ import annotations

import tempfile

import tensorplay as tp
import tensorplay.nn as nn


class _HybridLinearGeluNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(16)
        self.fc1 = nn.Linear(16, 37, bias=True)
        self.fc2 = nn.Linear(37, 19, bias=False)
        self.head = nn.Linear(19, 7, bias=True)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        y = self.conv(x)
        b, c, h, w = y.shape
        y = y.permute(0, 2, 3, 1).reshape(b, h * w, c)
        y = self.norm(y)
        y = tp.nn.functional.gelu(self.fc1(y))
        y = self.fc2(y)
        y = y.mean(dim=1)
        return self.head(y)


def test_cpp_wrapper_build_options_includes_vec_isa() -> None:
    """Host wrapper compilation flags must include the detected CPU vector ISA."""
    from tensorplay.compiler.backends.stax.cpp_builder import cpp_wrapper_build_options
    from tensorplay.compiler.backends.stax.cpu_vec_isa import pick_vec_isa

    isa = pick_vec_isa()
    opts = cpp_wrapper_build_options()
    for flag in isa.build_arch_flags():
        assert flag in opts.cflags
    for macro in isa.definitions():
        assert macro in opts.definitions


def test_play_cpu_3d_linear_odd_dims_and_gelu_accuracy() -> None:
    """CPU .play package with 3D/2D linears (odd M/N/K, with/without bias) and GELU matches eager."""
    tp.manual_seed(13)
    model = _HybridLinearGeluNet().eval()
    x = tp.randn(3, 3, 8, 8, dtype=tp.float32)

    with tp.no_grad():
        eager = model(x)
        ep = tp.export.export(model, (x,))
        with tempfile.TemporaryDirectory(prefix="tp_play_cpu_test_") as td:
            play_path = f"{td}/hybrid.play"
            tp.export.compile_play(ep, [x], play_path, targets=("cpu",))
            runner = tp.export.load_play(play_path, device="cpu", verify=True)
            try:
                out1 = runner(x)
                out2 = runner(x)
            finally:
                runner.close()

    assert float((out1 - eager).abs().max().item()) < 1e-4
    assert float((out2 - out1).abs().max().item()) == 0.0
