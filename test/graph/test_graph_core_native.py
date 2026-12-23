"""Tests for the native C++20 tensorplay.graph core (GraphCore)."""

from __future__ import annotations

import copy
import operator
import pickle

import pytest

import tensorplay as tp
import tensorplay.graph as tpg
from tensorplay._C import _graph as _cgraph
from tensorplay.compiler._core.api import _grad_state_component, _input_signature
from tensorplay.compiler._core.guards import build_guard_chain
from tensorplay.graph import (
    Graph,
    GraphCaptureError,
    GraphModule,
    GuardEvaluator,
    Interpreter,
    replace_pattern,
    symbolic_trace,
)
from tensorplay.graph.passes.utils.matcher_utils import SubgraphMatcher


def test_cnode_intrusive_doubly_linked_list_ops():
    g = Graph()
    x = g.placeholder("x")
    a = g.call_function(operator.add, (x, 1))
    b = g.call_function(operator.mul, (a, 2))
    c = g.call_function(operator.neg, (b,))
    out = g.output(c)

    assert isinstance(g.nodes, _cgraph._CNodeList)
    assert len(g.nodes) == 5
    assert x.prev is None and x.next is a
    assert a.prev is x and a.next is b
    assert out.prev is c and out.next is None
    assert g.nodes[0] is x and g.nodes[-1] is out
    assert a in g.nodes
    assert list(reversed(g.nodes)) == [out, c, b, a, x]

    # O(1) mid-graph insertion and erasure
    with g.inserting_after(a):
        tmp1 = g.call_function(operator.abs, (a,))
        tmp2 = g.call_function(operator.pos, (a,))
    # inserting_after splices right after anchor (reverse creation order)
    assert list(g.nodes) == [x, a, tmp2, tmp1, b, c, out]
    assert tmp2.prev is a and tmp2.next is tmp1
    assert tmp1.prev is tmp2 and tmp1.next is b

    # Safe erasure during iteration
    erased = []
    for n in g.nodes:
        if n in (tmp1, tmp2):
            g.erase_node(n)
            erased.append(n)
    assert len(erased) == 2
    assert list(g.nodes) == [x, a, b, c, out]
    assert tmp1 not in g.nodes and tmp1.prev is None and tmp1.next is None
    g.lint()


def test_cnode_move_prepend_append_and_ordering():
    g = Graph()
    x = g.placeholder("x")
    n1 = g.call_function(operator.neg, (x,))
    n2 = g.call_function(operator.abs, (x,))
    s = g.call_function(operator.add, (n1, n2))
    g.output(s)

    assert n1 < n2 < s
    n1.prepend(n2)
    assert list(g.nodes) == [x, n2, n1, s, g.output_node]
    assert n2 < n1 < s
    g.lint()

    n1.append(n2)
    assert list(g.nodes) == [x, n1, n2, s, g.output_node]
    assert n1 < n2 < s
    g.lint()


def test_cnamespace_o1_allocation_and_reclaim():
    ns = _cgraph.Namespace()
    names = [ns.create_name("add") for _ in range(200)]
    assert names[0] == "add"
    assert names[1] == "add_0"
    assert names[-1] == "add_198"
    assert len(set(names)) == 200

    # Keyword / illegal collision
    kw = ns.create_name("return")
    assert kw == "return_0"

    # Release and reclaim
    ns.release_name("add_5")
    assert ns.create_name("add") == "add_5"
    # Subsequent allocation resumes cleanly without collision
    nxt = ns.create_name("add")
    assert nxt not in set(names)


def test_clookup_table_tracks_dynamic_mutations():
    g = Graph()
    x = g.placeholder("x")
    a = g.call_function(operator.add, (x, 1))
    b = g.call_function(operator.mul, (a, 2))
    g.output(b)

    assert g.find_nodes(op="call_function", target=operator.add) == [a]
    assert g.find_nodes(op="call_function", target=operator.mul) == [b]

    # Mutate target in place -> lookup table updates automatically
    a.target = operator.sub
    assert g.find_nodes(op="call_function", target=operator.add) == []
    assert g.find_nodes(op="call_function", target=operator.sub) == [a]

    g.erase_node(g.output_node)
    g.erase_node(b)
    assert g.find_nodes(op="call_function", target=operator.mul) == []


def test_cpp_lint_and_dce():
    g = Graph()
    x = g.placeholder("x")
    live = g.call_function(operator.add, (x, 1))
    dead1 = g.call_function(operator.mul, (x, 2))
    dead2 = g.call_function(operator.neg, (dead1,))
    g.output(live)
    g.lint()

    removed = g.eliminate_dead_code()
    assert removed == 2
    assert list(g.nodes) == [x, live, g.output_node]
    assert dead1._erased and dead2._erased
    assert len(x.users) == 1 and live in x.users
    g.lint()

    # Out-of-order lint check
    y = g.call_function(operator.neg, (live,))
    g.nodes.move_before_node(live, y)
    with pytest.raises(GraphCaptureError, match="topologically ordered"):
        g.lint()


def test_cpp_interpreter_fast_and_gc_modes():
    def fn(x, y, scale=2.0):
        h = tp.relu(x + y)
        return (h * scale).sum()

    gm = symbolic_trace(fn)
    x = tp.randn(4, 8)
    y = tp.randn(4, 8)
    ref = fn(x, y, scale=3.0)

    interp = Interpreter(gm, garbage_collect_values=True)
    assert interp._fast_run_eligible is True
    got = interp.run(x, y, scale=3.0)
    assert tp.allclose(got, ref)
    assert len(interp.env) == 1

    # Non-GC mode preserves full env
    interp_keep = Interpreter(gm, garbage_collect_values=False)
    got2 = interp_keep.run(x, y, scale=3.0)
    assert tp.allclose(got2, ref)
    assert len(interp_keep.env) == len(gm.graph.nodes)

    # Error enrichment preserves failing node info
    with pytest.raises(RuntimeError, match="While executing"):
        interp.run(tp.randn(4, 8), tp.randn(3, 7))


def test_cpp_subgraph_matcher_and_replace_pattern():
    def model(x):
        for _ in range(10):
            x = tp.relu(x) + x
        return x

    def pattern(a):
        return tp.relu(a) + a

    def replacement(a):
        return tp.relu(a) - a

    gm = symbolic_trace(model)
    pat_g = symbolic_trace(pattern).graph
    matcher = SubgraphMatcher(pat_g)
    matches = matcher.match(gm.graph)
    assert len(matches) == 10

    replaced = replace_pattern(gm, pattern, replacement)
    assert len(replaced) == 10
    x = tp.randn(3, 5)
    expected = x
    for _ in range(10):
        expected = tp.relu(expected) - expected
    assert tp.allclose(gm(x), expected)


def test_cpp_guard_evaluator_static_and_dynamic():
    a = tp.randn(8, 16, 32)
    b = tp.randn(8, 32, 16)

    # Static guard
    ev = GuardEvaluator(2, 1)
    assert ev.add_tensor_guard(0, a, dynamic=False) is True
    assert ev.add_tensor_guard(1, b, dynamic=False) is True
    assert ev.check(a, b) is True
    assert ev.check(tp.randn(8, 16, 32), tp.randn(8, 32, 16)) is True
    # Shape mismatch
    assert ev.check(tp.randn(4, 16, 32), b) is False
    # Dtype mismatch
    assert ev.check(a.double(), b) is False
    # Stride mismatch (non-contiguous)
    assert ev.check(a.transpose(1, 2).transpose(1, 2), b) is True
    assert ev.check(tp.randn(8, 32, 16).transpose(1, 2), b) is False
    # requires_grad mismatch
    assert ev.check(a.clone().requires_grad_(True), b) is False
    # GradMode mismatch
    with tp.no_grad():
        assert ev.check(a, b) is False
    # Arity mismatch / non-tensor
    assert ev.check(a) is False
    assert ev.check(123, b) is False

    # Dynamic guard with bounds, divisibility, and cross-tensor equality
    ev_dyn = GuardEvaluator(2, -1)
    ev_dyn.add_tensor_guard(0, a, dynamic=True)
    ev_dyn.add_tensor_guard(1, b, dynamic=True)
    ev_dyn.add_dim_bound(0, 0, 2, 64, 2)  # batch in [2, 64] and even
    ev_dyn.add_dim_eq(0, 0, 1, 0)         # a.shape[0] == b.shape[0]
    ev_dyn.add_dim_eq(0, 2, 1, 1)         # a.shape[2] == b.shape[1]

    assert ev_dyn.check(tp.randn(16, 10, 24), tp.randn(16, 24, 9)) is True
    assert ev_dyn.check(tp.randn(3, 10, 24), tp.randn(3, 24, 9)) is False   # odd batch
    assert ev_dyn.check(tp.randn(16, 10, 24), tp.randn(8, 24, 9)) is False  # batch mismatch
    assert ev_dyn.check(tp.randn(16, 10, 24), tp.randn(16, 20, 9)) is False # inner dim mismatch

    # GuardChain integration uses C++ GuardEvaluator automatically
    sig = (_input_signature((a, b), {}, dynamic=False), (), (), _grad_state_component(), ())
    gc = build_guard_chain(sig, args=(a, b), kwargs={}, dynamic=False, target=None)
    assert gc._c_guard is not None
    assert gc.evaluate((a, b), {}) is True
    assert gc.hits == 1
    assert gc.evaluate((tp.randn(4, 16, 32), b), {}) is False
    assert len(gc.explain((tp.randn(4, 16, 32), b), {})) > 0


def _pickle_target_fn(x):
    return (tp.relu(x) + 1.0) * 2.0


def test_graph_pickle_and_deepcopy_roundtrip():
    gm = symbolic_trace(_pickle_target_fn)
    gm2 = copy.deepcopy(gm)
    gm3 = pickle.loads(pickle.dumps(gm))
    x = tp.randn(3, 4)
    assert tp.allclose(gm(x), gm2(x))
    assert tp.allclose(gm(x), gm3(x))
    gm2.graph.lint()
    gm3.graph.lint()
