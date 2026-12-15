"""A compiled module reads its parameters and buffers as they are at each call.

The region takes the module's tensors as inputs, fetched on every call: a
parameter replaced after compiling, or values loaded into the existing ones,
are what the next call computes with -- in training, with the gradient
reaching the parameter that is there now.
"""

import pytest

import tensorplay as tp
import tensorplay.nn as nn

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        self.register_buffer("shift", tp.zeros(4))

    def forward(self, x):
        return self.body(x) + self.shift


@pytest.mark.parametrize("device", DEVICES)
def test_state_changed_after_compiling_is_read(device):
    tp.manual_seed(0)
    net = _Net().to(device)
    compiled = tp.compile(net)
    x = tp.randn(5, 8, device=device)
    assert tp.allclose(compiled(x), net(x), atol=1e-6)

    # A parameter replaced outright, and a buffer filled in place.
    net.body[2].weight = nn.Parameter(tp.randn(4, 16, device=device))
    net.shift.fill_(3.0)
    assert tp.allclose(compiled(x), net(x), atol=1e-5)

    # Values loaded into the existing tensors.
    other = _Net().to(device)
    net.load_state_dict(other.state_dict())
    assert tp.allclose(compiled(x), other(x), atol=1e-5)

    # The gradient reaches the parameter that is there now.
    compiled(x).sum().backward()
    assert net.body[2].weight.grad is not None
    expected = tp.autograd.grad(other(x).sum(), other.body[2].weight)[0]
    assert tp.allclose(net.body[2].weight.grad, expected, atol=1e-5)


def test_vision_caches_stay_out_of_captured_state():
    """Pure model caches must not capture graph stand-ins or force a recapture."""

    import importlib

    from tensorplay.vision.models.swin_transformer import SwinTransformer

    swin = importlib.import_module("tensorplay.vision.models.swin_transformer")
    swin._ATTENTION_MASK_CACHE.clear()
    model = SwinTransformer(
        patch_size=[2, 2],
        embed_dim=8,
        depths=[1, 1, 1, 1],
        num_heads=[2, 4, 8, 16],
        window_size=[2, 2],
        num_classes=4,
        stochastic_depth_prob=0.0,
    )
    x = tp.randn(1, 3, 8, 8)

    def backend(gm, inputs, **kwargs):
        return gm.forward

    for mode in ("train", "eval"):
        getattr(model, mode)()
        reference = SwinTransformer(
            patch_size=[2, 2],
            embed_dim=8,
            depths=[1, 1, 1, 1],
            num_heads=[2, 4, 8, 16],
            window_size=[2, 2],
            num_classes=4,
            stochastic_depth_prob=0.0,
        )
        getattr(reference, mode)()
        reference.load_state_dict(model.state_dict())
        expected = reference(x)
        swin._ATTENTION_MASK_CACHE.clear()
        compiled = tp.compile(
            model, backend=backend, fullgraph=True, strict_native=True
        )
        assert tp.allclose(compiled(x), expected, atol=1e-5)
        assert tp.allclose(compiled(x), expected, atol=1e-5)
        assert len(compiled._tensorplay_cache) == 1
        assert not swin._ATTENTION_MASK_CACHE
        for module in model.modules():
            cache = getattr(module, "_eval_position_bias", None)
            if cache is not None:
                assert not cache


def test_pure_memo_changes_stay_out_of_module_state_guard():
    from tensorplay.compiler.backends.stax.backend import stax
    from tensorplay.vision.models.swin_transformer import _PureMemo

    artifacts = []

    def backend(gm, inputs, **kwargs):
        artifact = stax(gm, inputs, **kwargs)
        artifacts.append(artifact)
        return artifact

    backend.lowers_operator_graphs = True
    backend.supports_symbolic_shapes = True
    backend.trace_decompositions = stax.trace_decompositions

    class Cached(tp.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(tp.randn(4, 4))
            self.cache = _PureMemo()

        def forward(self, x):
            return x @ self.weight

    model = Cached()
    compiled = tp.compile(
        model,
        backend=backend,
        fullgraph=True,
        dynamic=True,
        strict_native=True,
    )
    x = tp.randn(2, 4)
    assert tp.allclose(compiled(x), model(x))
    model.cache["entry"] = tp.randn(3)
    assert tp.allclose(compiled(x), model(x))
    assert len(artifacts) == 1
    assert len(compiled._tensorplay_cache) == 1
