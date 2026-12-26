"""Tests for AOT double-backward input alignment, _AotForward guard caching,
and fast frame guard soundness on mutable closure/global/module containers.
"""

from __future__ import annotations

import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.compiler._core.aot_autograd import aot_module_simplified
from tensorplay.compiler._core.guards import build_fast_frame_guard


def _max_diff(a: tp.Tensor, b: tp.Tensor) -> float:
    return (a - b).abs().max().item()


def _available_devices():
    devs = ["cpu"]
    if tp.cuda.is_available():
        devs.append("cuda")
    return devs


# ---------------------------------------------------------------------------
# 1. Double-backward (create_graph=True) grad_mask / grad_reached alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["aot_eager", "stax"])
@pytest.mark.parametrize("device", _available_devices())
def test_double_backward_non_grad_input_before_grad_input(backend, device):
    """Non-differentiable tensor preceding a differentiable tensor must not
    misalign grad_mask and grad_reached or raise StopIteration."""

    def fn(scale_no_grad, x):
        return (x * scale_no_grad).sin() * x

    compiled = tp.compile(fn, backend=backend)

    def run_second_order(callable_fn):
        a = tp.tensor([1.5, -0.75, 0.5], device=device, requires_grad=False)
        x = tp.tensor([0.3, 0.7, -0.4], device=device, requires_grad=True)
        out = callable_fn(a, x)
        (gx,) = tp.autograd.grad(out.sum(), x, create_graph=True)
        (g2x,) = tp.autograd.grad((gx * x).sum(), x)
        return gx, g2x

    exp_gx, exp_g2x = run_second_order(fn)
    got_gx, got_g2x = run_second_order(compiled)

    assert got_gx.requires_grad
    assert _max_diff(got_gx, exp_gx) < 1e-5
    assert _max_diff(got_g2x, exp_g2x) < 1e-5


@pytest.mark.parametrize("backend", ["aot_eager", "stax"])
@pytest.mark.parametrize("device", _available_devices())
def test_double_backward_non_grad_and_unused_grad_before_used_grad(backend, device):
    """fn(a[no_grad], x[unused_grad], z[used_grad]) must compute exact first
    and second derivatives for z instead of shifting grad_reached to x."""

    def fn(a, x, z):
        return (z * a).sin().exp() + a * 0.25

    compiled = tp.compile(fn, backend=backend)

    def run_second_order(callable_fn):
        a = tp.tensor([0.8, -1.2], device=device, requires_grad=False)
        x = tp.tensor([2.0, 3.0], device=device, requires_grad=True)
        z = tp.tensor([0.4, -0.6], device=device, requires_grad=True)
        out = callable_fn(a, x, z)
        gx, gz = tp.autograd.grad(
            out.sum(), (x, z), allow_unused=True, create_graph=True
        )
        assert gx is None
        assert gz is not None
        (g2z,) = tp.autograd.grad(gz.sum(), z)
        return gz, g2z

    exp_gz, exp_g2z = run_second_order(fn)
    got_gz, got_g2z = run_second_order(compiled)

    assert got_gz.requires_grad
    assert _max_diff(got_gz, exp_gz) < 1e-5
    assert _max_diff(got_g2z, exp_g2z) < 1e-5


@pytest.mark.parametrize("backend", ["aot_eager", "stax"])
@pytest.mark.parametrize("device", _available_devices())
def test_double_backward_interleaved_no_grad_unused_used(backend, device):
    """Interleaved used/unused/no_grad inputs keep exact slot alignment."""

    def fn(x_used, buf0, y_unused, buf1, z_used):
        return (x_used.sin() * buf0) + (z_used.cos() * buf1)

    compiled = tp.compile(fn, backend=backend)

    def run_second_order(callable_fn):
        x = tp.tensor([0.2, 0.9], device=device, requires_grad=True)
        b0 = tp.tensor([1.2, 0.5], device=device, requires_grad=False)
        y = tp.tensor([5.0, 6.0], device=device, requires_grad=True)
        b1 = tp.tensor([-0.7, 1.3], device=device, requires_grad=False)
        z = tp.tensor([-0.3, 0.6], device=device, requires_grad=True)
        out = callable_fn(x, b0, y, b1, z)
        gx, gy, gz = tp.autograd.grad(
            out.sum(), (x, y, z), allow_unused=True, create_graph=True
        )
        assert gy is None
        assert gx is not None and gz is not None
        g2x, g2z = tp.autograd.grad((gx + gz).sum(), (x, z))
        return gx, gz, g2x, g2z

    exp = run_second_order(fn)
    got = run_second_order(compiled)
    for g, e in zip(got, exp):
        assert _max_diff(g, e) < 1e-5


@pytest.mark.parametrize("backend", ["aot_eager", "stax"])
@pytest.mark.parametrize("device", _available_devices())
def test_double_backward_module_with_buffer_before_parameter(backend, device):
    """An nn.Module whose non-grad buffer precedes a parameter in state order
    must compute exact higher-order gradients with create_graph=True."""

    class BufferFirstModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", tp.tensor([1.5, 0.5], device=device))
            self.weight = nn.Parameter(tp.tensor([0.4, -0.8], device=device))

        def forward(self, x):
            return ((x * self.scale) * self.weight).sin().sum()

    eager = BufferFirstModule()
    mod = BufferFirstModule()
    compiled = tp.compile(mod, backend=backend)

    x_e = tp.tensor([0.3, 0.6], device=device, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)

    ge_w, ge_x = tp.autograd.grad(
        eager(x_e), (eager.weight, x_e), create_graph=True
    )
    gc_w, gc_x = tp.autograd.grad(
        compiled(x_c), (mod.weight, x_c), create_graph=True
    )
    assert _max_diff(gc_w, ge_w) < 1e-5
    assert _max_diff(gc_x, ge_x) < 1e-5

    g2e_w, g2e_x = tp.autograd.grad((ge_w + ge_x).sum(), (eager.weight, x_e))
    g2c_w, g2c_x = tp.autograd.grad((gc_w + gc_x).sum(), (mod.weight, x_c))
    assert _max_diff(g2c_w, g2e_w) < 1e-5
    assert _max_diff(g2c_x, g2e_x) < 1e-5


@pytest.mark.parametrize("backend", ["aot_eager", "stax"])
@pytest.mark.parametrize("device", _available_devices())
def test_double_backward_mixed_non_diff_and_diff_multi_output(backend, device):
    """Multi-output region with a non-differentiable output plus non-grad and
    unused-grad inputs must align both outputs and reached input gradients."""

    def fn(buf, x_used, y_unused, z_used):
        return buf * 2.0, (x_used * z_used * buf).sin()

    compiled = tp.compile(fn, backend=backend)

    def run_second_order(callable_fn):
        buf = tp.tensor([0.7, -1.1], device=device, requires_grad=False)
        x = tp.tensor([0.5, 0.3], device=device, requires_grad=True)
        y = tp.tensor([4.0, 5.0], device=device, requires_grad=True)
        z = tp.tensor([-0.4, 0.8], device=device, requires_grad=True)
        out_nodiff, out_diff = callable_fn(buf, x, y, z)
        assert not out_nodiff.requires_grad
        gx, gy, gz = tp.autograd.grad(
            out_diff.sum(), (x, y, z), allow_unused=True, create_graph=True
        )
        assert gy is None
        assert gx is not None and gz is not None
        g2x, g2z = tp.autograd.grad((gx + gz).sum(), (x, z))
        return gx, gz, g2x, g2z

    exp = run_second_order(fn)
    got = run_second_order(compiled)
    for g, e in zip(got, exp):
        assert _max_diff(g, e) < 1e-5


# ---------------------------------------------------------------------------
# 2. _AotForward._tensorplay_guard negative result must never poison cache
# ---------------------------------------------------------------------------


def test_aot_forward_guard_does_not_cache_rejected_inputs():
    """Calling _tensorplay_guard twice with the same invalid input must return
    False both times instead of caching on the first call and returning True."""

    class SimpleMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(tp.tensor([2.0, 3.0, 4.0]))

        def forward(self, x):
            return (x * self.w).sum()

    mod = SimpleMod()
    x_valid = tp.randn(3, requires_grad=True)
    x_bad = tp.randn(5, requires_grad=True)

    aot_fwd = aot_module_simplified(
        mod,
        [x_valid],
        fw_compiler=lambda gm, _inputs: gm.forward,
        bw_compiler=lambda gm, _inputs: gm.forward,
    )

    # First and repeated calls with invalid shape must all return False.
    assert aot_fwd._tensorplay_guard(x_bad) is False
    assert aot_fwd._tensorplay_guard(x_bad) is False
    assert aot_fwd._tensorplay_guard(x_bad) is False

    # Valid input passes and populates cache; invalid input afterwards still fails repeatedly.
    assert aot_fwd._tensorplay_guard(x_valid) is True
    assert aot_fwd._tensorplay_guard(x_valid) is True
    assert aot_fwd._tensorplay_guard(x_bad) is False
    assert aot_fwd._tensorplay_guard(x_bad) is False
    assert aot_fwd._tensorplay_guard(x_valid) is True


def test_aot_forward_guard_custom_backend_rejects_repeatedly():
    """Verify _AotForward._tensorplay_guard works with a custom backend guard
    in inference mode as well as training mode."""

    class ScaleMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", tp.tensor([2.0, 2.0, 2.0, 2.0]))

        def forward(self, x):
            return x * self.scale

    mod = ScaleMod()
    x_ok = tp.ones(4)
    x_bad = tp.ones(6)

    def infer_compiler(gm, _inputs):
        def compiled(*args):
            return gm.forward(*args)

        compiled._tensorplay_guard = lambda _scale, inp: tuple(inp.shape) == (4,)
        return compiled

    with tp.no_grad():
        aot_fwd = aot_module_simplified(
            mod,
            [x_ok],
            fw_compiler=infer_compiler,
            inference_compiler=infer_compiler,
        )
        assert aot_fwd._tensorplay_guard(x_bad) is False
        assert aot_fwd._tensorplay_guard(x_bad) is False
        assert aot_fwd._tensorplay_guard(x_ok) is True
        assert aot_fwd._tensorplay_guard(x_bad) is False
        assert aot_fwd._tensorplay_guard(x_bad) is False


def test_aot_forward_guard_detects_inplace_resize_on_same_tensor():
    """Even when the same Python tensor object is passed again, an in-place
    shape change invalidates the cached guard decision."""

    class IdentityMod(nn.Module):
        def forward(self, x):
            return x + 1.0

    mod = IdentityMod()
    x = tp.ones(4, requires_grad=True)
    aot_fwd = aot_module_simplified(
        mod,
        [x],
        fw_compiler=lambda gm, _inputs: gm.forward,
        bw_compiler=lambda gm, _inputs: gm.forward,
    )
    assert aot_fwd._tensorplay_guard(x) is True
    with tp.no_grad():
        x.resize_(6)
    assert aot_fwd._tensorplay_guard(x) is False
    assert aot_fwd._tensorplay_guard(x) is False


# ---------------------------------------------------------------------------
# 3. build_fast_frame_guard soundness on closure / global / module containers
# ---------------------------------------------------------------------------


_GLOBAL_DICT = {"scale": 2.0}
_GLOBAL_LIST = [2.0]
_GLOBAL_NESTED_LIST = {"inner": [2.0]}
_GLOBAL_NESTED_DICT = {"inner": {"scale": 2.0}}
_GLOBAL_TUPLE_OF_LIST = ([2.0],)
_GLOBAL_TUPLE_OF_DICT = ({"scale": 2.0},)


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_closure_dict_mutation_recompiles(backend):
    cfg = {"scale": 2.0}

    def fn(x):
        return x * cfg["scale"]

    compiled = tp.compile(fn, backend=backend)
    x = tp.tensor([1.0, 2.0, 3.0])

    with tp.no_grad():
        assert compiled(x).tolist() == [2.0, 4.0, 6.0]
        assert compiled(x).tolist() == [2.0, 4.0, 6.0]
        cfg["scale"] = 10.0
        assert compiled(x).tolist() == [10.0, 20.0, 30.0]
        assert compiled(x).tolist() == [10.0, 20.0, 30.0]
        cfg["scale"] = 2.0
        assert compiled(x).tolist() == [2.0, 4.0, 6.0]


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_closure_list_mutation_recompiles(backend):
    lst = [2.0]

    def fn(x):
        return x * lst[0]

    compiled = tp.compile(fn, backend=backend)
    x = tp.tensor([1.0, 2.0, 3.0])

    with tp.no_grad():
        assert compiled(x).tolist() == [2.0, 4.0, 6.0]
        assert compiled(x).tolist() == [2.0, 4.0, 6.0]
        lst[0] = 10.0
        assert compiled(x).tolist() == [10.0, 20.0, 30.0]
        assert compiled(x).tolist() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_global_dict_and_list_and_nested_containers_recompile(backend):
    _GLOBAL_DICT["scale"] = 2.0
    _GLOBAL_LIST[0] = 2.0
    _GLOBAL_NESTED_LIST["inner"][0] = 2.0
    _GLOBAL_NESTED_DICT["inner"]["scale"] = 2.0
    _GLOBAL_TUPLE_OF_LIST[0][0] = 2.0
    _GLOBAL_TUPLE_OF_DICT[0]["scale"] = 2.0

    def fn_gdict(x):
        return x * _GLOBAL_DICT["scale"]

    def fn_glist(x):
        return x * _GLOBAL_LIST[0]

    def fn_gnest_list(x):
        return x * _GLOBAL_NESTED_LIST["inner"][0]

    def fn_gnest_dict(x):
        return x * _GLOBAL_NESTED_DICT["inner"]["scale"]

    def fn_gtup_list(x):
        return x * _GLOBAL_TUPLE_OF_LIST[0][0]

    def fn_gtup_dict(x):
        return x * _GLOBAL_TUPLE_OF_DICT[0]["scale"]

    x = tp.tensor([1.0, 2.0])
    cases = [
        (fn_gdict, lambda: _GLOBAL_DICT.__setitem__("scale", 10.0)),
        (fn_glist, lambda: _GLOBAL_LIST.__setitem__(0, 10.0)),
        (fn_gnest_list, lambda: _GLOBAL_NESTED_LIST["inner"].__setitem__(0, 10.0)),
        (fn_gnest_dict, lambda: _GLOBAL_NESTED_DICT["inner"].__setitem__("scale", 10.0)),
        (fn_gtup_list, lambda: _GLOBAL_TUPLE_OF_LIST[0].__setitem__(0, 10.0)),
        (fn_gtup_dict, lambda: _GLOBAL_TUPLE_OF_DICT[0].__setitem__("scale", 10.0)),
    ]

    with tp.no_grad():
        for fn, mutate in cases:
            compiled = tp.compile(fn, backend=backend)
            assert compiled(x).tolist() == [2.0, 4.0]
            assert compiled(x).tolist() == [2.0, 4.0]
            mutate()
            assert compiled(x).tolist() == [10.0, 20.0]
            assert compiled(x).tolist() == [10.0, 20.0]


def test_user_object_and_module_nested_mutable_containers_recompile():
    class ConfigBox:
        def __init__(self):
            self.cfg = {"scale": 2.0}
            self.scales = [2.0]

    box_dict = ConfigBox()
    box_list = ConfigBox()

    def fn_box_dict(x):
        return x * box_dict.cfg["scale"]

    def fn_box_list(x):
        return x * box_list.scales[0]

    class ModWithContainers(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {"scale": 2.0}
            self.scales = [1.0]

        def forward(self, x):
            return x * self.cfg["scale"] + self.scales[0]

    mod = ModWithContainers()
    x = tp.tensor([1.0, 2.0])

    with tp.no_grad():
        c_bd = tp.compile(fn_box_dict, backend="eager")
        assert c_bd(x).tolist() == [2.0, 4.0]
        box_dict.cfg["scale"] = 10.0
        assert c_bd(x).tolist() == [10.0, 20.0]

        c_bl = tp.compile(fn_box_list, backend="eager")
        assert c_bl(x).tolist() == [2.0, 4.0]
        box_list.scales[0] = 10.0
        assert c_bl(x).tolist() == [10.0, 20.0]

        c_mod = tp.compile(mod, backend="eager")
        assert c_mod(x).tolist() == [3.0, 5.0]
        mod.cfg["scale"] = 5.0
        assert c_mod(x).tolist() == [6.0, 11.0]
        mod.scales[0] = 4.0
        assert c_mod(x).tolist() == [9.0, 14.0]


def test_build_fast_frame_guard_direct_soundness_and_fast_path():
    """Verify build_fast_frame_guard directly:
    - watches flat and nested plain dicts via PyDict_Watch (returns fast guard
      that invalidates immediately on mutation);
    - returns None for unwatchable mutable containers (lists, nested lists,
      tuples holding lists, slotted mutable objects) so Python guards run."""

    x = tp.tensor([1.0, 2.0])

    with tp.no_grad():
        # Flat closure dict: watched in C++ and invalidated on in-place update.
        cfg = {"scale": 2.0}

        def fn_dict(t):
            return t * cfg["scale"]

        ev_dict = build_fast_frame_guard(fn_dict, (x,), dynamic=False, grad_mode=0)
        assert ev_dict is not None
        assert ev_dict.check_tuple((x,)) is True
        cfg["scale"] = 10.0
        assert ev_dict.check_tuple((x,)) is False

        # Nested dict of dicts: watched recursively in C++ and invalidated on inner update.
        nested_dict = {"inner": {"scale": 2.0}}

        def fn_nested_dict(t):
            return t * nested_dict["inner"]["scale"]

        ev_nd = build_fast_frame_guard(
            fn_nested_dict, (x,), dynamic=False, grad_mode=0
        )
        assert ev_nd is not None
        assert ev_nd.check_tuple((x,)) is True
        nested_dict["inner"]["scale"] = 10.0
        assert ev_nd.check_tuple((x,)) is False

        # Closure list: cannot be watched via PyDict_Watch -> must return None.
        lst = [2.0]

        def fn_list(t):
            return t * lst[0]

        assert (
            build_fast_frame_guard(fn_list, (x,), dynamic=False, grad_mode=0)
            is None
        )

        # Dict containing a list: must return None.
        nested_list = {"inner": [2.0]}

        def fn_nested_list(t):
            return t * nested_list["inner"][0]

        assert (
            build_fast_frame_guard(
                fn_nested_list, (x,), dynamic=False, grad_mode=0
            )
            is None
        )

        # Tuple containing a list: must return None.
        tup_list = ([2.0],)

        def fn_tup_list(t):
            return t * tup_list[0][0]

        assert (
            build_fast_frame_guard(fn_tup_list, (x,), dynamic=False, grad_mode=0)
            is None
        )

        # Slotted mutable object without __dict__: must return None.
        class SlottedConfig:
            __slots__ = ("scale",)

            def __init__(self, scale):
                self.scale = scale

        sc = SlottedConfig(2.0)

        def fn_slotted(t):
            return t * sc.scale

        assert (
            build_fast_frame_guard(fn_slotted, (x,), dynamic=False, grad_mode=0)
            is None
        )

        # Cyclic plain dicts terminate cleanly and still invalidate on inner edit.
        cyc = {"scale": 2.0}
        cyc["self"] = cyc

        def fn_cyclic(t):
            return t * cyc["self"]["scale"]

        ev_cyc = build_fast_frame_guard(
            fn_cyclic, (x,), dynamic=False, grad_mode=0
        )
        assert ev_cyc is not None
        assert ev_cyc.check_tuple((x,)) is True
        cyc["scale"] = 10.0
        assert ev_cyc.check_tuple((x,)) is False
