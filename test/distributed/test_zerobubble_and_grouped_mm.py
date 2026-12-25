"""Tests for true ZeroBubble B/W autograd split (GradientEdge) and
zero-D2H-sync CUDA grouped_mm forward + backward (including CUDA Graph capture).
"""

import pytest

import tensorplay as tp
from tensorplay import nn
from tensorplay.autograd.graph import GradientEdge, get_gradient_edge
from tensorplay.distributed.pipelining import _backward


requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA required"
)


# ---------------------------------------------------------------------------
# 1. GradientEdge & True ZeroBubble B/W Backward Split
# ---------------------------------------------------------------------------


def test_gradient_edge_grad_and_backward_api():
    x = tp.randn(3, 4, requires_grad=True)
    w1 = tp.randn(4, 5, requires_grad=True)
    w2 = tp.randn(5, 2, requires_grad=True)

    h = (x @ w1).relu()
    y = h @ w2
    grad_y = tp.randn_like(y)

    # Full reference
    ref_x, ref_w1, ref_w2 = tp.autograd.grad(
        y, (x, w1, w2), grad_outputs=grad_y, retain_graph=True
    )

    # Differentiate via GradientEdge directly
    y_edge = get_gradient_edge(y)
    x_edge = get_gradient_edge(x)
    w1_edge = get_gradient_edge(w1)
    w2_edge = get_gradient_edge(w2)
    assert isinstance(y_edge, GradientEdge)
    got_x, got_w1, got_w2 = tp.autograd.grad(
        (y_edge,),
        (x_edge, w1_edge, w2_edge),
        grad_outputs=(grad_y,),
        retain_graph=True,
    )
    assert tp.allclose(got_x, ref_x, atol=1e-5, rtol=1e-5)
    assert tp.allclose(got_w1, ref_w1, atol=1e-5, rtol=1e-5)
    assert tp.allclose(got_w2, ref_w2, atol=1e-5, rtol=1e-5)

    # Backward via GradientEdge accumulates into .grad
    tp.autograd.backward((y_edge,), grad_tensors=(grad_y,))
    assert tp.allclose(x.grad, ref_x, atol=1e-5, rtol=1e-5)
    assert tp.allclose(w1.grad, ref_w1, atol=1e-5, rtol=1e-5)
    assert tp.allclose(w2.grad, ref_w2, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if tp.cuda.is_available() else []))
def test_zerobubble_true_bw_split_avoids_recomputing_b_during_w(device):
    """Prove stage_backward_weight resumes from intermediate GradientEdges
    without re-executing activation-side output nodes from stage_backward_input."""
    tp.manual_seed(17)

    class ResidualStage(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.fc2 = nn.Linear(16, 16)
            self.fc3 = nn.Linear(16, 8)

        def forward(self, x):
            h1 = self.fc1(x).relu()
            h2 = self.fc2(h1) + h1  # residual skip -> multi-intermediate group
            h3 = h2.tanh()
            out = self.fc3(h3)
            self._last_act_nodes = (h1.grad_fn, h2.grad_fn, h3.grad_fn)
            return out

    stage_ref = ResidualStage().to(device)
    stage_zb = ResidualStage().to(device)
    stage_zb.load_state_dict(stage_ref.state_dict())

    x_ref = tp.randn(6, 16, device=device, requires_grad=True)
    x_zb = x_ref.detach().clone().requires_grad_(True)
    grad_out = tp.randn(6, 8, device=device)

    # Reference full backward
    y_ref = stage_ref(x_ref)
    y_ref.backward(grad_out)

    # ZeroBubble B then W split
    y_zb = stage_zb(x_zb)
    # Track activation-only grad_fns (ReluBackward, AddBackward, TanhBackward):
    # they must execute ONCE during B and ZERO extra times during W!
    act_nodes = stage_zb._last_act_nodes
    assert all(n is not None for n in act_nodes)
    exec_counts = {i: 0 for i in range(len(act_nodes))}
    handles = []
    for i, node in enumerate(act_nodes):
        def _mk(idx):
            def _hook(grads):
                exec_counts[idx] += 1
                return None
            return _hook
        handles.append(node.register_prehook(_mk(i)))

    try:
        dinputs, param_groups = _backward.stage_backward_input(
            [y_zb], [grad_out], [x_zb], list(stage_zb.parameters())
        )
        assert all(c == 1 for c in exec_counts.values()), (
            f"Expected every activation node to execute once in B, got {exec_counts}"
        )
        # Weights have NOT received gradients yet
        for p in stage_zb.parameters():
            assert p.grad is None
        assert tp.allclose(dinputs[0], x_ref.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(x_zb.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

        # Now run W: activation-only nodes must NOT re-execute (true B/W split!)
        _backward.stage_backward_weight(list(stage_zb.parameters()), param_groups)
        assert all(c == 1 for c in exec_counts.values()), (
            f"ZeroBubble W phase re-executed activation nodes! counts={exec_counts}"
        )
    finally:
        for h in handles:
            h.remove()

    # Every parameter gradient must match standard backward exactly
    for (name, p_ref), (_, p_zb) in zip(
        stage_ref.named_parameters(), stage_zb.named_parameters()
    ):
        assert p_zb.grad is not None, f"missing grad for {name}"
        assert tp.allclose(p_zb.grad, p_ref.grad, atol=1e-4, rtol=1e-4), (
            f"ZeroBubble grad mismatch for {name}: "
            f"max diff={(p_zb.grad - p_ref.grad).abs().max().item()}"
        )


# ---------------------------------------------------------------------------
# 2. Zero-D2H-Sync CUDA grouped_mm Training Forward + Backward + CUDA Graph
# ---------------------------------------------------------------------------


def _grouped_mm_reference(x, w, offs_list):
    M, K = x.shape
    G, _, N = w.shape
    parts = []
    start = 0
    for g, end in enumerate(offs_list):
        if end > start:
            parts.append(x[start:end] @ w[g])
        start = end
    if start < M:
        parts.append(tp.zeros(M - start, N, dtype=x.dtype, device=x.device))
    return tp.cat(parts, dim=0) if parts else tp.zeros(M, N, dtype=x.dtype, device=x.device)


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16, tp.float16])
@pytest.mark.parametrize("offs_dtype", [tp.int32, tp.int64])
@pytest.mark.parametrize("transposed_w", [False, True])
def test_grouped_mm_cuda_training_forward_and_backward(dtype, offs_dtype, transposed_w):
    tp.manual_seed(23)
    M, K, N, G = 96, 64, 80, 6
    # Includes empty first group, odd/prime counts, empty middle group, and trailing uncovered rows
    offs_list = [0, 7, 7, 29, 64, 83]
    offs = tp.tensor(offs_list, dtype=offs_dtype, device="cuda")

    x_base = tp.randn(M, K, dtype=dtype, device="cuda") * 0.25
    if transposed_w:
        w_store = tp.randn(G, N, K, dtype=dtype, device="cuda") * 0.25
        w_ref_store = w_store.detach().clone().requires_grad_(True)
        w_got_store = w_store.detach().clone().requires_grad_(True)
        w_ref = w_ref_store.transpose(1, 2)
        w_got = w_got_store.transpose(1, 2)
    else:
        w_base = tp.randn(G, K, N, dtype=dtype, device="cuda") * 0.25
        w_ref_store = w_base.detach().clone().requires_grad_(True)
        w_got_store = w_base.detach().clone().requires_grad_(True)
        w_ref = w_ref_store
        w_got = w_got_store

    x_ref = x_base.detach().clone().requires_grad_(True)
    x_got = x_base.detach().clone().requires_grad_(True)
    grad_y = tp.randn(M, N, dtype=dtype, device="cuda") * 0.25

    y_ref = _grouped_mm_reference(x_ref, w_ref, offs_list)
    y_ref.backward(grad_y)

    y_got = tp.grouped_mm(x_got, w_got, offs)
    y_got.backward(grad_y)

    atol = 2e-2 if dtype == tp.bfloat16 else (5e-3 if dtype == tp.float16 else 1e-3)
    rtol = 2e-2 if dtype == tp.bfloat16 else (5e-3 if dtype == tp.float16 else 1e-3)
    assert tp.allclose(y_got, y_ref, atol=atol, rtol=rtol)
    assert tp.allclose(x_got.grad, x_ref.grad, atol=atol, rtol=rtol)
    assert tp.allclose(w_got_store.grad, w_ref_store.grad, atol=atol, rtol=rtol)
    # Empty groups (0 and 2) must receive exact zero gradients
    assert w_got_store.grad[0].abs().max().item() == 0.0
    assert w_got_store.grad[2].abs().max().item() == 0.0
    # Uncovered tail rows [83:96] must receive exact zero output and zero input grad
    assert y_got[83:].abs().max().item() == 0.0
    assert x_got.grad[83:].abs().max().item() == 0.0


@requires_cuda
def test_grouped_mm_cuda_partial_requires_grad():
    tp.manual_seed(31)
    M, K, N, G = 48, 64, 64, 4
    offs_list = [12, 24, 36, 48]
    offs = tp.tensor(offs_list, dtype=tp.int32, device="cuda")

    # Only self requires grad
    x = tp.randn(M, K, dtype=tp.bfloat16, device="cuda", requires_grad=True)
    w = tp.randn(G, K, N, dtype=tp.bfloat16, device="cuda", requires_grad=False)
    y = tp.grouped_mm(x, w, offs)
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == (M, K)
    assert w.grad is None

    # Only mat2 requires grad
    x2 = tp.randn(M, K, dtype=tp.bfloat16, device="cuda", requires_grad=False)
    w2 = tp.randn(G, K, N, dtype=tp.bfloat16, device="cuda", requires_grad=True)
    y2 = tp.grouped_mm(x2, w2, offs)
    y2.sum().backward()
    assert x2.grad is None
    assert w2.grad is not None and w2.grad.shape == (G, K, N)


@requires_cuda
def test_grouped_mm_cuda_forward_and_backward_zero_d2h_sync_cudagraph():
    """Capturing grouped_mm forward + backward inside a CUDA Graph proves
    strictly zero host synchronization or D2H copies on both passes."""
    tp.manual_seed(41)
    M, K, N, G = 64, 64, 64, 4
    static_x = tp.randn(M, K, dtype=tp.bfloat16, device="cuda", requires_grad=True)
    static_w = tp.randn(G, K, N, dtype=tp.bfloat16, device="cuda", requires_grad=True)
    static_offs = tp.tensor([16, 32, 48, 64], dtype=tp.int32, device="cuda")
    static_gy = tp.randn(M, N, dtype=tp.bfloat16, device="cuda")

    # Warmup on a non-default stream before CUDA Graph capture
    s = tp.cuda.Stream()
    s.wait_stream(tp.cuda.current_stream())
    with tp.cuda.stream(s):
        for _ in range(2):
            static_x.grad = None
            static_w.grad = None
            out = tp.grouped_mm(static_x, static_w, static_offs)
            out.backward(static_gy)
    tp.cuda.current_stream().wait_stream(s)
    tp.cuda.synchronize()

    # Capture forward + backward in a CUDA Graph (any D2H sync fails capture!)
    static_x.grad = tp.zeros_like(static_x)
    static_w.grad = tp.zeros_like(static_w)
    g = tp.cuda.CUDAGraph()
    with tp.cuda.graph(g):
        static_x.grad.zero_()
        static_w.grad.zero_()
        static_out = tp.grouped_mm(static_x, static_w, static_offs)
        static_out.backward(static_gy)

    # Replay with DIFFERENT GPU-resident offsets (never read back to host!)
    new_offs = [0, 11, 37, 64]
    with tp.no_grad():
        static_offs.copy_(tp.tensor(new_offs, dtype=tp.int32, device="cuda"))
    g.replay()
    tp.cuda.synchronize()

    # Compare replayed outputs & grads against fresh reference
    x_ref = static_x.detach().clone().requires_grad_(True)
    w_ref = static_w.detach().clone().requires_grad_(True)
    y_ref = _grouped_mm_reference(x_ref, w_ref, new_offs)
    y_ref.backward(static_gy)

    assert tp.allclose(static_out, y_ref, atol=2e-2, rtol=2e-2)
    assert tp.allclose(static_x.grad, x_ref.grad, atol=2e-2, rtol=2e-2)
    assert tp.allclose(static_w.grad, w_ref.grad, atol=2e-2, rtol=2e-2)
    assert static_w.grad[0].abs().max().item() == 0.0
