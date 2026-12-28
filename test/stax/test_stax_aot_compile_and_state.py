"""Tests for AOT autograd capture, module state preservation, FakeTensorMode autocast, and compile threads."""

from __future__ import annotations

import copy
import os
import subprocess
import sys

import pytest
import tensorplay as tp
import tensorplay.nn as nn


CUDA_AVAILABLE = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")


@requires_cuda
def test_compile_no_spurious_version_bump_and_bn_restore():
    """Compile capture must not bump _version on untouched inputs/params, while restoring mutated buffers."""
    model = tp.nn.Sequential(tp.nn.Linear(4, 8), tp.nn.Tanh(), tp.nn.Linear(8, 2)).cuda()
    x = tp.randn(6, 4, device="cuda", requires_grad=True)
    v_x = x._version
    v_w = model[0].weight._version

    # Keep a live autograd graph referencing x and model weights before compiling.
    eager_loss = model(x).sum()
    compiled = tp.compile(model)
    _ = compiled(x)
    assert x._version == v_x
    assert model[0].weight._version == v_w
    eager_loss.backward()
    assert x.grad is not None

    # Mutated buffers (BatchNorm running stats) must still be restored after capture.
    bn = tp.nn.BatchNorm2d(4).cuda()
    bn_ref = tp.nn.BatchNorm2d(4).cuda()
    bn_ref.load_state_dict(bn.state_dict())
    xb = tp.randn(2, 4, 4, 4, device="cuda")
    c_bn = tp.compile(bn)
    _ = c_bn(xb)
    _ = bn_ref(xb)
    assert float((bn.running_mean - bn_ref.running_mean).abs().max().item()) < 1e-6
    assert float((bn.running_var - bn_ref.running_var).abs().max().item()) < 1e-6
    assert int(bn.num_batches_tracked.item()) == int(bn_ref.num_batches_tracked.item())


@requires_cuda
def test_compile_higher_order_autograd_create_graph():
    """Higher-order create_graph=True must not bake broadcast tangent strides or bump param versions."""
    mlp = tp.nn.Sequential(
        tp.nn.Linear(2, 16),
        tp.nn.Tanh(),
        tp.nn.Linear(16, 1),
    ).cuda()
    compiled = tp.compile(mlp)

    x_f = tp.randn(16, 2, device="cuda", requires_grad=True)
    x_ic = tp.randn(10, 2, device="cuda")
    u_f = compiled(x_f)
    du = tp.autograd.grad(u_f.sum(), x_f, create_graph=True)[0]
    d2u = tp.autograd.grad(du.sum(), x_f, create_graph=True)[0]
    pred_ic = compiled(x_ic)
    loss = (d2u ** 2).mean() + (pred_ic ** 2).mean()
    loss.backward()
    assert mlp[0].weight.grad is not None
    assert not tp.isnan(mlp[0].weight.grad).any().item()


def test_preserve_input_values_skips_sparse():
    """_preserve_input_values must skip sparse tensors without crashing on copy_."""
    from tensorplay.compiler._core.api import _preserve_input_values

    coo = tp.sparse_coo_tensor(tp.tensor([[0, 1], [1, 0]]), tp.ones(2), (2, 2)).coalesce()
    csr = coo.to_sparse_csr()
    with _preserve_input_values(coo, csr):
        pass


def test_default_compile_threads_capped_and_env_override():
    """Default stax compile_threads must be capped safely while honoring TP_COMPILE_THREADS."""
    base_env = {k: v for k, v in os.environ.items() if k != "TP_COMPILE_THREADS"}
    out = subprocess.check_output(
        [sys.executable, "-c", "from tensorplay.compiler.backends.stax import config; print(config.compile_threads)"],
        env=base_env,
    ).decode().strip()
    val = int(out)
    assert 1 <= val <= 8

    override_env = {**base_env, "TP_COMPILE_THREADS": "3"}
    out_ov = subprocess.check_output(
        [sys.executable, "-c", "from tensorplay.compiler.backends.stax import config; print(config.compile_threads)"],
        env=override_env,
    ).decode().strip()
    assert int(out_ov) == 3


@requires_cuda
def test_compile_lstm_no_proxy_pollution_or_recompilation():
    """Tracing nn.LSTM must not pollute _flat_weights with Proxy objects or recompile every step."""
    from tensorplay.compiler._core import api as core_api
    from tensorplay.graph.proxy import Proxy

    tp.manual_seed(0)
    lstm_e = nn.LSTM(16, 32, num_layers=1, batch_first=True).cuda()
    lstm_c = nn.LSTM(16, 32, num_layers=1, batch_first=True).cuda()
    lstm_c.load_state_dict(lstm_e.state_dict())

    compile_count = 0
    orig_compile_region = core_api._compile_region

    def counting_compile_region(*args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return orig_compile_region(*args, **kwargs)

    compiled = tp.compile(lstm_c)
    x = tp.randn(4, 6, 16, device="cuda", requires_grad=True)
    x_e = x.detach().clone().requires_grad_(True)

    core_api._compile_region = counting_compile_region
    try:
        for step in range(4):
            for p in lstm_c.parameters():
                p.grad = None
            x.grad = None
            out_c, (hc, cc) = compiled(x)
            (out_c.sum() + hc.sum() + cc.sum()).backward()

            if step == 0:
                out_e, (he, ce) = lstm_e(x_e)
                (out_e.sum() + he.sum() + ce.sum()).backward()
                assert float((out_c - out_e).abs().max().item()) < 1e-4
                assert float((x.grad - x_e.grad).abs().max().item()) < 1e-4
    finally:
        core_api._compile_region = orig_compile_region

    assert compile_count == 1, f"Expected 1 compile across 4 LSTM steps, got {compile_count}"
    for w in lstm_c._flat_weights:
        assert not isinstance(w, Proxy)
        assert isinstance(w, tp.Tensor)
    for ref in lstm_c._flat_weight_refs:
        assert ref is not None and ref() is not None


def test_fake_tensor_mode_to_device_no_meta_copy():
    """FakeTensorMode handles to.device / to.dtype_layout on meta stand-ins."""
    from tensorplay._higher_order_ops._hop_base import stand_in_device
    from tensorplay._subclasses.fake_tensor import FakeTensorMode
    from tensorplay.graph import Graph, GraphModule
    from tensorplay.graph.passes.shape_prop import ShapeProp

    target_dev = tp.device("cuda:0") if CUDA_AVAILABLE else tp.device("cpu")
    g = Graph()
    x_node = g.placeholder("x")
    y_node = g.call_function(
        tp.ops.tp.to.device,
        (x_node, target_dev, tp.float32, False, False, None),
    )
    z_node = g.call_function(
        tp.ops.tp.to.dtype_layout,
        (y_node,),
        {"dtype": tp.bfloat16, "device": target_dev},
    )
    g.output(z_node)
    gm = GraphModule(nn.Module(), g)

    sample = tp.randn(2, 8, 5, dtype=tp.bfloat16)
    ShapeProp([sample], FakeTensorMode(target_dev), record_values=True)(gm)

    y_val = y_node.meta["val"]
    z_val = z_node.meta["val"]
    assert y_val.device.type == "meta"
    assert y_val.dtype == tp.float32
    assert stand_in_device(y_val) == target_dev
    assert z_val.device.type == "meta"
    assert z_val.dtype == tp.bfloat16
    assert stand_in_device(z_val) == target_dev


@requires_cuda
@pytest.mark.parametrize("amp_dtype", [tp.bfloat16, tp.float16])
def test_compile_conv1d_no_bias_batchnorm_autocast(amp_dtype):
    """Compiled Conv1d(bias=False) + BatchNorm1d succeeds under CUDA autocast."""
    tp.manual_seed(42)
    m_eager = nn.Sequential(
        nn.Conv1d(16, 16, 3, padding=1, groups=16, bias=False),
        nn.BatchNorm1d(16),
    ).to("cuda")
    m_comp = copy.deepcopy(m_eager)
    x1 = tp.randn(2, 16, 17, device="cuda", requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    with tp.amp.autocast("cuda", dtype=amp_dtype):
        y_eager = m_eager(x1)
        y_comp = tp.compile(m_comp)(x2)

    assert float((y_eager.float() - y_comp.float()).abs().max().item()) < 1e-4

    y_eager.sum().backward()
    y_comp.sum().backward()
    assert x2.grad is not None
    assert float((x1.grad.float() - x2.grad.float()).abs().max().item()) < 2e-2
    assert float((m_eager[1].running_var - m_comp[1].running_var).abs().max().item()) < 1e-5

    # Inference path under autocast
    m_e_inf = copy.deepcopy(m_eager).eval()
    m_c_inf = copy.deepcopy(m_e_inf)
    xi = tp.randn(2, 16, 17, device="cuda")
    with tp.no_grad(), tp.amp.autocast("cuda", dtype=amp_dtype):
        yi_e = m_e_inf(xi)
        yi_c = tp.compile(m_c_inf)(xi)
    assert float((yi_e.float() - yi_c.float()).abs().max().item()) < 1e-4


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA_AVAILABLE else []))
def test_batchnorm_no_double_update_on_compile(device):
    """BatchNorm2d running statistics are updated once per step, not twice on compile."""
    tp.manual_seed(0)

    class ConvBnTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 16, 3, 2, 1, bias=False)
            self.bn = nn.BatchNorm2d(16)
            self.tr = nn.Transformer(16, 4, 1, 1, 32, dropout=0.0, batch_first=True)

        def forward(self, x):
            s = self.bn(self.conv(x)).flatten(2).transpose(1, 2)
            return self.tr(s, s[:, :4, :])

    m_eager = ConvBnTransformer().to(device)
    m_comp = copy.deepcopy(m_eager)
    compiled = tp.compile(m_comp)

    xs = [tp.randn(4, 3, 16, 16, device=device) * 2.0 for _ in range(5)]
    for x in xs:
        y_e = m_eager(x)
        y_c = compiled(x)
        assert float((y_e - y_c).abs().max().item()) < 1e-4
        assert float((m_eager.bn.running_mean - m_comp.bn.running_mean).abs().max().item()) < 1e-5
        assert float((m_eager.bn.running_var - m_comp.bn.running_var).abs().max().item()) < 1e-5
