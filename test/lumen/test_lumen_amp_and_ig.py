"""Tests for tp.lumen attribution methods: LRP/DeepLift under CUDA FP16 AMP and IntegratedGradients."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn
from tensorplay import lumen


HAS_CUDA = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


@requires_cuda
def test_lumen_lrp_and_deeplift_fp16_amp():
    tp.manual_seed(17)
    mlp = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 4)).cuda().eval()
    x_mlp = tp.randn(4, 8, device="cuda")

    class _MiniCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 6, 3, padding=1)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(2)
            self.conv2 = nn.Conv2d(6, 8, 3, padding=1)
            self.relu2 = nn.ReLU()
            self.pool2 = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(8, 4)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            h = self.pool1(self.relu1(self.conv1(x)))
            h = self.pool2(self.relu2(self.conv2(h)))
            return self.fc(h.flatten(1))

    cnn = _MiniCNN().cuda().eval()
    x_cnn = tp.randn(4, 3, 16, 16, device="cuda")

    with tp.amp.autocast("cuda", dtype=tp.float16):
        lrp_mlp, lrp_mlp_delta = lumen.LRP(mlp).attribute(
            x_mlp, target=0, return_convergence_delta=True
        )
        dl_mlp, dl_mlp_delta = lumen.DeepLift(mlp).attribute(
            x_mlp, baselines=tp.zeros_like(x_mlp), target=0, return_convergence_delta=True
        )
        lrp_cnn, lrp_cnn_delta = lumen.LRP(cnn).attribute(
            x_cnn, target=1, return_convergence_delta=True
        )
        dl_cnn, dl_cnn_delta = lumen.DeepLift(cnn).attribute(
            x_cnn, baselines=tp.zeros_like(x_cnn), target=1, return_convergence_delta=True
        )

    for tensor in (
        lrp_mlp,
        lrp_mlp_delta,
        dl_mlp,
        dl_mlp_delta,
        lrp_cnn,
        lrp_cnn_delta,
        dl_cnn,
        dl_cnn_delta,
    ):
        assert int(tp.isnan(tensor).sum().item()) == 0
        assert int(tp.isinf(tensor).sum().item()) == 0

    assert float(dl_mlp_delta.abs().max().item()) < 5e-2
    assert float(dl_cnn_delta.abs().max().item()) < 5e-2


@pytest.mark.parametrize("device", DEVICES)
def test_lumen_integrated_gradients_exactness(device):
    tp.manual_seed(23)
    m = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(8, 4),
    ).to(device).eval()

    x = tp.randn(4, 3, 8, 8, device=device)
    baselines = tp.randn(4, 3, 8, 8, device=device) * 0.1
    targets = tp.tensor([0, 1, 2, 3], device=device, dtype=tp.int64)

    ig = lumen.IntegratedGradients(m)
    attr, delta = ig.attribute(
        x,
        baselines=baselines,
        target=targets,
        n_steps=24,
        method="gausslegendre",
        return_convergence_delta=True,
    )

    assert attr.shape == x.shape
    assert float(delta.abs().max().item()) < 5e-3

    # Verify against explicit step-by-step quadrature reference.
    from tensorplay.lumen._utils.approximation_methods import approximation_parameters

    step_sizes_fn, alphas_fn = approximation_parameters("gausslegendre")
    step_sizes = step_sizes_fn(24)
    alphas = alphas_fn(24)
    total = tp.zeros_like(x)
    for w, a in zip(step_sizes, alphas):
        xi = (baselines + a * (x - baselines)).detach().requires_grad_(True)
        out = m(xi)
        selected = out.gather(1, targets.unsqueeze(1)).squeeze(1)
        (g,) = tp.autograd.grad(selected.sum(), (xi,))
        total = total + w * g
    ref_attr = total * (x - baselines)
    assert float((attr - ref_attr).abs().max().item()) < 1e-5
