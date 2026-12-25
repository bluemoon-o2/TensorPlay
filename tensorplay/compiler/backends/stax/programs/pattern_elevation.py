"""Automatic Stax GraphModule pattern elevation into Persistent Megakernels & Fused SwiGLU.

Inspects captured ``GraphModule`` IR inside ``tp.compile(..., backend="stax",
options={"stax.megakernel": True})`` and seamlessly elevates matching SwiGLU
DenseMLP and ``RMSNorm + SwiGLU + Residual`` subgraphs across a 3-tier
dynamic-to-megakernel runtime continuum:
  - ``B == 1``:       ``PersistentDecodeMLP`` (1-launch cooperative megakernel)
  - ``2 <= B <= 16``: ``PersistentBatchedDecodeMLP`` (1-launch Tensor Core megakernel)
  - ``B > 16``:       ``fused_swiglu_gemm`` + down projection (prefill fused GEMM)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import tensorplay as tp
import tensorplay.nn.functional as F

from ..checkpoint import CheckpointSession, StageSelectionDecision
from ..runtime import triton_compat
from ..target_registry import detect_active_target
from .megakernel_codegen import PersistentDecodeMLP, fused_swiglu_gemm
from .quant_megakernel import PersistentBatchedDecodeMLP


@dataclass(frozen=True)
class MatchedSwiGLUBlock:
    """Extracted placeholder indices and flags for a matched SwiGLU MLP block."""

    x_idx: int
    w_gu_idx: int
    w_dn_idx: int
    rms_w_idx: int | None
    eps: float
    has_rmsnorm: bool
    has_residual: bool
    hidden_size: int
    intermediate_size: int
    single_output: bool


def _target_name(node: Any) -> str:
    tgt = getattr(node, "target", None)
    if tgt is None:
        return ""
    if callable(tgt) and getattr(tgt, "__name__", None):
        return str(tgt.__name__)
    return str(tgt)


def _is_op(node: Any, *substrings: str) -> bool:
    if getattr(node, "op", None) != "call_function":
        return False
    t = _target_name(node)
    return any(s == t or t.endswith(f".{s}") or t.startswith(f"tp.{s}") for s in substrings)


def _is_none_arg(
    arg: Any,
    placeholder_index: dict[Any, int],
    example_inputs: list[Any],
) -> bool:
    if arg is None:
        return True
    if arg in placeholder_index:
        return example_inputs[placeholder_index[arg]] is None
    return False


def _unwrap_identity_slices(node: Any, linear_gu: Any) -> tuple[Any, int | None, int | None]:
    """Unwrap slice chains to recover ``(root, start, end)`` on the last dim."""
    cur = node
    last_start = None
    last_end = None
    for _ in range(4):
        if _is_op(cur, "slice.Tensor", "slice"):
            args = cur.args
            if len(args) >= 3:
                dim = int(args[1])
                start = args[2]
                end = args[3] if len(args) >= 4 else None
                if dim in (1, -1):
                    last_start = int(start) if start is not None else 0
                    last_end = int(end) if end is not None else None
                cur = args[0]
                continue
        break
    return cur, last_start, last_end


def _match_silu_mul_pair(mul_node: Any, inter: int) -> tuple[Any, Any] | None:
    """Match ``silu(gate) * up`` or ``(gate * sigmoid(gate)) * up`` from one ``linear_gu``."""
    if not _is_op(mul_node, "mul.Tensor", "mul") or len(mul_node.args) != 2:
        return None
    a, b = mul_node.args

    for left, right in ((a, b), (b, a)):
        gate_node = None
        if _is_op(left, "silu.default", "silu") and len(left.args) >= 1:
            gate_node = left.args[0]
        elif _is_op(left, "mul.Tensor", "mul") and len(left.args) == 2:
            m0, m1 = left.args
            if _is_op(m1, "sigmoid.default", "sigmoid") and m1.args and m1.args[0] is m0:
                gate_node = m0
            elif _is_op(m0, "sigmoid.default", "sigmoid") and m0.args and m0.args[0] is m1:
                gate_node = m1
        if gate_node is None:
            continue
        up_node = right

        # Case 1: chunk(linear_gu, 2, -1) -> getitem 0 & 1
        if (
            _target_name(gate_node) == "getitem"
            and _target_name(up_node) == "getitem"
            and len(gate_node.args) == 2
            and len(up_node.args) == 2
            and gate_node.args[0] is up_node.args[0]
            and gate_node.args[1] == 0
            and up_node.args[1] == 1
        ):
            chunk_node = gate_node.args[0]
            if (
                _is_op(chunk_node, "chunk.default", "chunk")
                and len(chunk_node.args) >= 2
                and int(chunk_node.args[1]) == 2
            ):
                lin_gu = chunk_node.args[0]
                if _is_op(lin_gu, "linear.default", "linear"):
                    return lin_gu, gate_node

        # Case 2: explicit slices [:, :inter] and [:, inter:]
        root_g, sg, eg = _unwrap_identity_slices(gate_node, None)
        root_u, su, eu = _unwrap_identity_slices(up_node, None)
        if (
            root_g is root_u
            and _is_op(root_g, "linear.default", "linear")
            and sg == 0
            and eg == inter
            and su == inter
            and (eu is None or eu >= 2 * inter)
        ):
            return root_g, gate_node
    return None


def _match_rmsnorm(node: Any, placeholder_index: dict[Any, int]) -> tuple[Any, int, float] | None:
    """Match ``(x.float() * rsqrt((x.float()^2).mean(-1, keepdim=True) + eps)).to(bf16) * rms_w``."""
    if not _is_op(node, "mul.Tensor", "mul") or len(node.args) != 2:
        return None
    a, b = node.args
    for lhs, rhs in ((a, b), (b, a)):
        if rhs not in placeholder_index:
            continue
        rms_w_idx = placeholder_index[rhs]
        cur = lhs
        if _is_op(cur, "to.dtype", "to") and cur.args:
            cur = cur.args[0]
        if not _is_op(cur, "mul.Tensor", "mul") or len(cur.args) != 2:
            continue
        ma, mb = cur.args
        for x_side, r_side in ((ma, mb), (mb, ma)):
            if not _is_op(r_side, "rsqrt.default", "rsqrt") or not r_side.args:
                continue
            add_eps = r_side.args[0]
            if not _is_op(add_eps, "add.Scalar", "add.Tensor", "add") or len(add_eps.args) < 2:
                continue
            mean_node, eps_val = add_eps.args[0], add_eps.args[1]
            if not isinstance(eps_val, (int, float)):
                continue
            if not _is_op(mean_node, "mean.dim", "mean") or not mean_node.args:
                continue
            sq_node = mean_node.args[0]
            if (
                not _is_op(sq_node, "mul.Tensor", "mul")
                or len(sq_node.args) != 2
                or sq_node.args[0] is not x_side
                or sq_node.args[1] is not x_side
            ):
                continue
            raw_x = x_side.args[0] if (_is_op(x_side, "to.dtype", "to") and x_side.args) else x_side
            if raw_x in placeholder_index:
                return raw_x, rms_w_idx, float(eps_val)
    return None


def match_swiglu_graph_module(
    graph_module: Any,
    example_inputs: list[Any],
) -> MatchedSwiGLUBlock | None:
    """Detect whether ``graph_module`` is a whole-region SwiGLU / RMSNorm+SwiGLU+Residual block."""
    graph = getattr(graph_module, "graph", None)
    if graph is None:
        return None
    nodes = list(graph.nodes)
    if not nodes:
        return None

    placeholders = [n for n in nodes if getattr(n, "op", None) == "placeholder"]
    placeholder_index = {n: i for i, n in enumerate(placeholders)}
    if len(placeholders) > len(example_inputs):
        return None

    out_node = nodes[-1]
    if getattr(out_node, "op", None) != "output" or not out_node.args:
        return None
    raw_out = out_node.args[0]
    if isinstance(raw_out, tuple):
        if len(raw_out) != 1:
            return None
        root = raw_out[0]
        single_output = False
    else:
        root = raw_out
        single_output = True

    # Optional trailing residual add: x + down_linear
    has_residual = False
    res_x_node = None
    down_node = root
    if _is_op(root, "add.Tensor", "add") and len(root.args) == 2:
        a0, a1 = root.args
        if _is_op(a1, "linear.default", "linear") and a0 in placeholder_index:
            has_residual = True
            res_x_node = a0
            down_node = a1
        elif _is_op(a0, "linear.default", "linear") and a1 in placeholder_index:
            has_residual = True
            res_x_node = a1
            down_node = a0

    if not _is_op(down_node, "linear.default", "linear") or len(down_node.args) < 2:
        return None
    # Bias-free fast path for megakernel
    if len(down_node.args) >= 3 and not _is_none_arg(
        down_node.args[2], placeholder_index, example_inputs
    ):
        return None
    swiglu_mul, w_dn_node = down_node.args[0], down_node.args[1]
    if w_dn_node not in placeholder_index:
        return None
    w_dn_idx = placeholder_index[w_dn_node]
    w_dn_val = example_inputs[w_dn_idx]
    if not isinstance(w_dn_val, tp.Tensor) or w_dn_val.ndim != 2:
        return None
    hidden_size, inter_size = int(w_dn_val.shape[0]), int(w_dn_val.shape[1])

    matched_gu = _match_silu_mul_pair(swiglu_mul, inter_size)
    if matched_gu is None:
        return None
    lin_gu, _ = matched_gu
    if len(lin_gu.args) < 2 or (
        len(lin_gu.args) >= 3
        and not _is_none_arg(lin_gu.args[2], placeholder_index, example_inputs)
    ):
        return None
    mlp_in, w_gu_node = lin_gu.args[0], lin_gu.args[1]
    if w_gu_node not in placeholder_index:
        return None
    w_gu_idx = placeholder_index[w_gu_node]
    w_gu_val = example_inputs[w_gu_idx]
    if (
        not isinstance(w_gu_val, tp.Tensor)
        or w_gu_val.ndim != 2
        or int(w_gu_val.shape[0]) != 2 * inter_size
        or int(w_gu_val.shape[1]) != hidden_size
    ):
        return None

    has_rmsnorm = False
    rms_w_idx: int | None = None
    eps = 1e-6
    if mlp_in in placeholder_index:
        x_node = mlp_in
    else:
        rms_match = _match_rmsnorm(mlp_in, placeholder_index)
        if rms_match is None:
            return None
        x_node, rms_w_idx, eps = rms_match
        has_rmsnorm = True
        rms_val = example_inputs[rms_w_idx]
        if (
            not isinstance(rms_val, tp.Tensor)
            or rms_val.ndim != 1
            or int(rms_val.shape[0]) != hidden_size
        ):
            return None

    if has_residual and res_x_node is not x_node:
        return None
    x_idx = placeholder_index[x_node]
    x_val = example_inputs[x_idx]
    if (
        not isinstance(x_val, tp.Tensor)
        or x_val.ndim != 2
        or int(x_val.shape[1]) != hidden_size
    ):
        return None

    return MatchedSwiGLUBlock(
        x_idx=x_idx,
        w_gu_idx=w_gu_idx,
        w_dn_idx=w_dn_idx,
        rms_w_idx=rms_w_idx,
        eps=eps,
        has_rmsnorm=has_rmsnorm,
        has_residual=has_residual,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        single_output=single_output,
    )


def try_elevate_megakernel(
    graph_module: Any,
    example_inputs: list[Any],
    *,
    training: bool = False,
) -> Callable[..., Any] | None:
    """Attempt automatic elevation of a captured Stax region into a Gen-3 Megakernel.

    Returns a fast callable implementing the dynamic-to-megakernel continuum
    (``B==1 -> PersistentDecodeMLP``, ``2<=B<=16 -> PersistentBatchedDecodeMLP``,
    ``B>16 -> fused_swiglu_gemm + down``), or ``None`` if the graph should take
    standard Stax lowering.
    """
    if training or triton_compat.triton is None or not tp.cuda.is_available():
        return None
    matched = match_swiglu_graph_module(graph_module, example_inputs)
    if matched is None:
        return None

    x_ex = example_inputs[matched.x_idx]
    w_gu_ex = example_inputs[matched.w_gu_idx]
    w_dn_ex = example_inputs[matched.w_dn_idx]
    if (
        x_ex.device.type != "cuda"
        or w_gu_ex.device.type != "cuda"
        or w_dn_ex.device.type != "cuda"
        or x_ex.dtype != tp.bfloat16
        or w_gu_ex.dtype != tp.bfloat16
        or w_dn_ex.dtype != tp.bfloat16
    ):
        return None

    H, I = matched.hidden_size, matched.intermediate_size
    target = detect_active_target("cuda")
    block_n_dn = 2 if H <= 1024 else 4

    decode1_runner: list[PersistentDecodeMLP | None] = [None]
    batched_runner: list[PersistentBatchedDecodeMLP | None] = [None]

    def _get_decode1() -> PersistentDecodeMLP:
        r = decode1_runner[0]
        if r is None:
            r = PersistentDecodeMLP(
                H,
                I,
                eps=matched.eps,
                has_rmsnorm=matched.has_rmsnorm,
                has_residual=matched.has_residual,
                target=target,
                block_n_gu=4,
                block_n_dn=block_n_dn,
                block_k=256,
                num_warps=4,
                waves_per_sm=4,
            )
            decode1_runner[0] = r
        return r

    def _get_batched() -> PersistentBatchedDecodeMLP:
        r = batched_runner[0]
        if r is None:
            r = PersistentBatchedDecodeMLP(
                H,
                I,
                max_batch=16,
                eps=matched.eps,
                has_rmsnorm=matched.has_rmsnorm,
                has_residual=matched.has_residual,
                target=target,
                block_n_gu=32,
                block_n_dn=32,
                block_k=64,
                num_warps=4,
                waves_per_sm=2,
            )
            batched_runner[0] = r
        return r

    def _run_elevated(*args: Any) -> Any:
        x = args[matched.x_idx]
        w_gu = args[matched.w_gu_idx]
        w_dn = args[matched.w_dn_idx]
        rms_w = args[matched.rms_w_idx] if matched.rms_w_idx is not None else None
        tokens = int(x.shape[0])

        if tokens == 1:
            out = _get_decode1()(x, w_gu, w_dn, rms_w)
        elif tokens <= 16:
            out = _get_batched()(x, w_gu, w_dn, rms_w)
        else:
            if matched.has_rmsnorm and rms_w is not None:
                xf = x.float()
                xn = (
                    xf * tp.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + matched.eps)
                ).to(tp.bfloat16) * rms_w
            else:
                xn = x
            mid = fused_swiglu_gemm(xn, w_gu)
            out = F.linear(mid, w_dn)
            if matched.has_residual:
                out = x + out

        return out if matched.single_output else (out,)

    # Eagerly instantiate active tier for example batch so warm-up compiles once.
    ex_tokens = int(x_ex.shape[0])
    chosen_tier = (
        "persistent_decode_b1"
        if ex_tokens == 1
        else ("persistent_batched_tc" if ex_tokens <= 16 else "fused_swiglu_prefill")
    )
    if ex_tokens == 1:
        _get_decode1()
    elif ex_tokens <= 16:
        _get_batched()

    ckpt = CheckpointSession.current()
    if ckpt is not None:
        ckpt.record(
            "scheduled",
            nodes=[
                {
                    "name": f"elevated_swiglu_{H}_{I}",
                    "op": chosen_tier,
                    "has_rmsnorm": matched.has_rmsnorm,
                    "has_residual": matched.has_residual,
                }
            ],
            selections=[
                StageSelectionDecision(
                    stage="scheduled",
                    selection_point="megakernel_elevation",
                    chosen=chosen_tier,
                    candidates=("persistent_decode_b1", "persistent_batched_tc", "fused_swiglu_prefill"),
                    reason=f"matched SwiGLU block (H={H}, I={I}, tokens={ex_tokens})",
                )
            ],
        )

    _run_elevated._stax_megakernel_match = matched  # type: ignore[attr-defined]
    _run_elevated._stax_megakernel_tier = chosen_tier  # type: ignore[attr-defined]
    return _run_elevated


__all__ = [
    "MatchedSwiGLUBlock",
    "match_swiglu_graph_module",
    "try_elevate_megakernel",
]
