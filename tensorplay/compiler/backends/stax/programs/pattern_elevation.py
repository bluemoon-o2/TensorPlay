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
from .moe_megakernel import MoELayerConfig, PersistentDecodeMoELayer
from .quant_megakernel import PersistentBatchedDecodeMLP
from .transformer_megakernel import (
    PersistentDecodeTransformerLayer,
    TransformerLayerConfig,
)


@dataclass(frozen=True)
class MatchedMoEBlock:
    """Extracted placeholder indices and geometry for a Sparse MoE decode block."""

    x_idx: int
    w_router_idx: int
    w_gu_experts_idx: int
    w_dn_experts_idx: int
    rms_w_idx: int | None
    w_gu_shared_idx: int | None
    w_dn_shared_idx: int | None
    config: MoELayerConfig
    has_rmsnorm: bool
    has_residual: bool
    single_output: bool


@dataclass(frozen=True)
class MatchedTransformerLayer:
    """Extracted placeholder indices and geometry for a GQA Transformer decoder layer."""

    x_idx: int
    norm1_w_idx: int
    w_qkv_idx: int
    cos_idx: int
    sin_idx: int
    k_cache_idx: int
    v_cache_idx: int
    w_o_idx: int
    norm2_w_idx: int
    w_gu_idx: int
    w_dn_idx: int
    pos_idx: int | None
    config: TransformerLayerConfig
    single_output: bool
    num_outputs: int = 1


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


def match_moe_graph_module(
    graph_module: Any,
    example_inputs: list[Any],
) -> MatchedMoEBlock | None:
    """Detect a Sparse MoE decode block (Router -> Softmax -> Top-K -> Routed SwiGLU Experts)."""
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
    single_output = not isinstance(raw_out, tuple)
    num_outputs = 1 if single_output else len(raw_out)
    # Functionalized in-place KV cache writes yield either 3 outputs
    # (out, k_cache_mut, v_cache_mut) or 6 outputs
    # (out, pos, k_rot, v_cur, k_cache_mut, v_cache_mut).
    if num_outputs not in (1, 3, 6):
        return None

    # Find topk(softmax(linear(x_or_rms, w_router)), K)
    topk_nodes = [n for n in nodes if _is_op(n, "topk.default", "topk")]
    softmax_nodes = [
        n for n in nodes if _is_op(n, "softmax.default", "softmax.int", "_softmax.default", "softmax")
    ]
    if not topk_nodes or not softmax_nodes:
        return None

    topk_node = topk_nodes[0]
    if len(topk_node.args) < 2 or not isinstance(topk_node.args[1], int):
        return None
    top_k = int(topk_node.args[1])

    # Identify 3D expert weight banks [E, 2*I_moe, H] and [E, H, I_moe].
    w_gu_exp_idx: int | None = None
    w_dn_exp_idx: int | None = None
    for idx, val in enumerate(example_inputs):
        if isinstance(val, tp.Tensor) and val.ndim == 3 and val.dtype == tp.bfloat16:
            # Candidate expert bank
            if w_gu_exp_idx is None:
                w_gu_exp_idx = idx
            elif w_dn_exp_idx is None:
                w_dn_exp_idx = idx
    if w_gu_exp_idx is None or w_dn_exp_idx is None:
        return None
    gu_e = example_inputs[w_gu_exp_idx]
    dn_e = example_inputs[w_dn_exp_idx]
    # Normalize ordering if down_proj appeared before gate_up_proj.
    if (
        int(gu_e.shape[0]) == int(dn_e.shape[0])
        and int(gu_e.shape[1]) == int(dn_e.shape[2])
        and int(dn_e.shape[1]) == 2 * int(gu_e.shape[2])
    ):
        w_gu_exp_idx, w_dn_exp_idx = w_dn_exp_idx, w_gu_exp_idx
        gu_e, dn_e = dn_e, gu_e
    E = int(gu_e.shape[0])
    two_im, H = int(gu_e.shape[1]), int(gu_e.shape[2])
    if (
        int(dn_e.shape[0]) != E
        or two_im % 2 != 0
        or int(dn_e.shape[1]) != H
        or int(dn_e.shape[2]) != two_im // 2
    ):
        return None
    I_moe = two_im // 2
    if top_k <= 0 or top_k > E:
        return None

    # Locate router weight [E, H] used in a linear op feeding softmax.
    w_router_idx: int | None = None
    x_idx: int | None = None
    rms_w_idx: int | None = None
    has_rmsnorm = False
    eps = 1e-6
    for node in nodes:
        if _is_op(node, "linear.default", "linear") and len(node.args) >= 2:
            w_arg = node.args[1]
            if w_arg in placeholder_index:
                wi = placeholder_index[w_arg]
                wv = example_inputs[wi]
                if (
                    isinstance(wv, tp.Tensor)
                    and wv.ndim == 2
                    and int(wv.shape[0]) == E
                    and int(wv.shape[1]) == H
                ):
                    w_router_idx = wi
                    inp = node.args[0]
                    if inp in placeholder_index:
                        x_idx = placeholder_index[inp]
                    else:
                        rm = _match_rmsnorm(inp, placeholder_index)
                        if rm is not None:
                            x_node, rms_w_idx, eps = rm
                            x_idx = placeholder_index[x_node]
                            has_rmsnorm = True
                    break
    if w_router_idx is None or x_idx is None:
        return None
    x_val = example_inputs[x_idx]
    if not isinstance(x_val, tp.Tensor) or x_val.ndim != 2 or int(x_val.shape[1]) != H:
        return None

    # Optional shared expert weights [2*I_sh, H] and [H, I_sh].
    w_gu_sh_idx: int | None = None
    w_dn_sh_idx: int | None = None
    I_sh = 0
    used_2d = {x_idx, w_router_idx}
    cand_2d = [
        i
        for i, v in enumerate(example_inputs)
        if i not in used_2d and isinstance(v, tp.Tensor) and v.ndim == 2 and v.dtype == tp.bfloat16
    ]
    for i in cand_2d:
        vi = example_inputs[i]
        if int(vi.shape[1]) == H and int(vi.shape[0]) % 2 == 0:
            inter_c = int(vi.shape[0]) // 2
            for j in cand_2d:
                if j == i:
                    continue
                vj = example_inputs[j]
                if int(vj.shape[0]) == H and int(vj.shape[1]) == inter_c:
                    w_gu_sh_idx, w_dn_sh_idx, I_sh = i, j, inter_c
                    break
            if w_gu_sh_idx is not None:
                break

    # Detect trailing residual add with x.
    root = raw_out[0] if isinstance(raw_out, tuple) else raw_out
    cur = root
    if _is_op(cur, "to.dtype", "to") and cur.args:
        cur = cur.args[0]
    has_residual = False
    if _is_op(cur, "add.Tensor", "add") and len(cur.args) == 2:
        for side in cur.args:
            s_raw = side.args[0] if (_is_op(side, "to.dtype", "to") and side.args) else side
            if s_raw in placeholder_index and placeholder_index[s_raw] == x_idx:
                has_residual = True
                break

    return MatchedMoEBlock(
        x_idx=x_idx,
        w_router_idx=w_router_idx,
        w_gu_experts_idx=w_gu_exp_idx,
        w_dn_experts_idx=w_dn_exp_idx,
        rms_w_idx=rms_w_idx,
        w_gu_shared_idx=w_gu_sh_idx,
        w_dn_shared_idx=w_dn_sh_idx,
        config=MoELayerConfig(
            hidden_size=H,
            moe_intermediate_size=I_moe,
            num_experts=E,
            top_k=top_k,
            shared_intermediate_size=I_sh,
            eps=eps,
        ),
        has_rmsnorm=has_rmsnorm,
        has_residual=has_residual,
        single_output=single_output,
    )


def match_transformer_layer_graph_module(
    graph_module: Any,
    example_inputs: list[Any],
) -> MatchedTransformerLayer | None:
    """Detect a 14-op GQA Transformer Decoder Layer for single-launch decode elevation."""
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
    single_output = not isinstance(raw_out, tuple)
    num_outputs = 1 if single_output else len(raw_out)
    # Functionalized in-place KV cache writes yield either 3 outputs
    # (out, k_cache_mut, v_cache_mut) or 6 outputs
    # (out, pos, k_rot, v_cur, k_cache_mut, v_cache_mut).
    if num_outputs not in (1, 3, 6):
        return None

    # Require attention softmax + 2 RMSNorm rsqrt + at least 4 linear projections.
    has_softmax = any(
        _is_op(n, "softmax.default", "softmax.int", "_softmax.default", "softmax")
        for n in nodes
    )
    rsqrt_count = sum(1 for n in nodes if _is_op(n, "rsqrt.default", "rsqrt"))
    linears = [n for n in nodes if _is_op(n, "linear.default", "linear") and len(n.args) >= 2]
    if not has_softmax or rsqrt_count < 2 or len(linears) < 4:
        return None

    # Identify 3D KV caches [max_seq, Hkv, D].
    kv_indices = [
        i
        for i, v in enumerate(example_inputs)
        if isinstance(v, tp.Tensor) and v.ndim == 3 and v.dtype == tp.bfloat16
    ]
    if len(kv_indices) < 2:
        return None
    k_idx, v_idx = kv_indices[0], kv_indices[1]
    kc, vc = example_inputs[k_idx], example_inputs[v_idx]
    if tuple(kc.shape) != tuple(vc.shape):
        return None
    Hkv, D = int(kc.shape[1]), int(kc.shape[2])
    if D <= 0 or (D & (D - 1)) != 0:
        return None

    # Identify cos/sin [D//2] and norm1/norm2 [H].
    half_d = D // 2
    rope_1d = [
        i
        for i, v in enumerate(example_inputs)
        if isinstance(v, tp.Tensor) and v.ndim == 1 and int(v.shape[0]) == half_d
    ]
    if len(rope_1d) < 2:
        return None
    cos_idx, sin_idx = rope_1d[0], rope_1d[1]

    # Collect linear weight placeholder indices in topological order: QKV, O, GateUp, Down.
    lin_w_indices: list[int] = []
    for ln in linears:
        wa = ln.args[1]
        if wa in placeholder_index:
            lin_w_indices.append(placeholder_index[wa])
    if len(lin_w_indices) < 4:
        return None
    w_qkv_idx, w_o_idx, w_gu_idx, w_dn_idx = lin_w_indices[:4]
    wqkv = example_inputs[w_qkv_idx]
    wo = example_inputs[w_o_idx]
    wgu = example_inputs[w_gu_idx]
    wdn = example_inputs[w_dn_idx]
    if not all(isinstance(t, tp.Tensor) and t.ndim == 2 for t in (wqkv, wo, wgu, wdn)):
        return None
    H = int(wqkv.shape[1])
    q_dim = int(wo.shape[1])
    if q_dim % D != 0:
        return None
    Hq = q_dim // D
    if (
        int(wqkv.shape[0]) != (Hq + 2 * Hkv) * D
        or int(wo.shape[0]) != H
        or int(wgu.shape[1]) != H
        or int(wgu.shape[0]) % 2 != 0
    ):
        return None
    I = int(wgu.shape[0]) // 2
    if int(wdn.shape[0]) != H or int(wdn.shape[1]) != I or Hq % Hkv != 0:
        return None

    norm_1d = [
        i
        for i, v in enumerate(example_inputs)
        if isinstance(v, tp.Tensor)
        and v.ndim == 1
        and int(v.shape[0]) == H
        and i not in (cos_idx, sin_idx)
    ]
    if len(norm_1d) < 2:
        return None
    n1_idx, n2_idx = norm_1d[0], norm_1d[1]

    x_cands = [
        i
        for i, v in enumerate(example_inputs)
        if isinstance(v, tp.Tensor)
        and v.ndim == 2
        and int(v.shape[1]) == H
        and i not in (w_qkv_idx, w_o_idx, w_gu_idx, w_dn_idx)
    ]
    if not x_cands:
        return None
    x_idx = x_cands[0]

    pos_idx = next((i for i, v in enumerate(example_inputs) if isinstance(v, int)), None)

    return MatchedTransformerLayer(
        x_idx=x_idx,
        norm1_w_idx=n1_idx,
        w_qkv_idx=w_qkv_idx,
        cos_idx=cos_idx,
        sin_idx=sin_idx,
        k_cache_idx=k_idx,
        v_cache_idx=v_idx,
        w_o_idx=w_o_idx,
        norm2_w_idx=n2_idx,
        w_gu_idx=w_gu_idx,
        w_dn_idx=w_dn_idx,
        pos_idx=pos_idx,
        config=TransformerLayerConfig(
            hidden_size=H,
            num_q_heads=Hq,
            num_kv_heads=Hkv,
            head_dim=D,
            intermediate_size=I,
        ),
        single_output=single_output,
        num_outputs=num_outputs,
    )


def try_elevate_megakernel(
    graph_module: Any,
    example_inputs: list[Any],
    *,
    training: bool = False,
) -> Callable[..., Any] | None:
    """Attempt automatic elevation of a captured Stax region into a Gen-3 Megakernel.

    Supports three whole-region families:
      1. SwiGLU MLP / RMSNorm+SwiGLU+Residual (``B==1`` persistent, ``2..16``
         Tensor Core batched, ``>16`` autotuned fused SwiGLU GEMM w/ shared arena).
      2. Sparse MoE decode block (``PersistentDecodeMoELayer`` in 1 launch).
      3. Full 14-op GQA Transformer Decoder Layer (``PersistentDecodeTransformerLayer``).
    Honors ``CheckpointSession`` selection overrides (e.g. ``megakernel_elevation="standard"``).
    """
    if training or triton_compat.triton is None or not tp.cuda.is_available():
        return None
    ckpt = CheckpointSession.current()
    if ckpt is not None and ckpt.decisions.get("megakernel_elevation") == "standard":
        ckpt.record(
            "scheduled",
            nodes=[{"name": "elevation_skipped_by_override", "op": "standard"}],
            selections=[
                ckpt.resolve_selection(
                    stage="scheduled",
                    selection_point="megakernel_elevation",
                    default_choice="standard",
                    candidates=("persistent_megakernel", "standard"),
                    reason="overridden via CheckpointSession",
                )
            ],
        )
        return None

    # 1. Try full Transformer Decoder Layer elevation (14 ops -> 1 launch)
    tf_match = match_transformer_layer_graph_module(graph_module, example_inputs)
    if tf_match is not None and tf_match.pos_idx is not None:
        x_tf = example_inputs[tf_match.x_idx]
        if (
            x_tf.device.type == "cuda"
            and x_tf.dtype == tp.bfloat16
            and int(x_tf.shape[0]) == 1
        ):
            tf_runner = PersistentDecodeTransformerLayer(
                tf_match.config, target=detect_active_target("cuda")
            )

            def _run_tf(*args: Any) -> Any:
                out = tf_runner(
                    args[tf_match.x_idx],
                    args[tf_match.norm1_w_idx],
                    args[tf_match.w_qkv_idx],
                    args[tf_match.cos_idx],
                    args[tf_match.sin_idx],
                    args[tf_match.k_cache_idx],
                    args[tf_match.v_cache_idx],
                    args[tf_match.w_o_idx],
                    args[tf_match.norm2_w_idx],
                    args[tf_match.w_gu_idx],
                    args[tf_match.w_dn_idx],
                    int(args[tf_match.pos_idx]),
                )
                if tf_match.single_output:
                    return out
                pos_val = int(args[tf_match.pos_idx])
                kc_t = args[tf_match.k_cache_idx]
                vc_t = args[tf_match.v_cache_idx]
                if tf_match.num_outputs == 3:
                    return (out, kc_t, vc_t)
                if tf_match.num_outputs == 6:
                    return (out, pos_val, kc_t[pos_val], vc_t[pos_val], kc_t, vc_t)
                return (out,)

            if ckpt is not None:
                sel = ckpt.resolve_selection(
                    stage="scheduled",
                    selection_point="megakernel_elevation",
                    default_choice="persistent_transformer_14op",
                    candidates=("persistent_transformer_14op", "standard"),
                    reason=f"matched 14-op GQA Transformer layer (H={tf_match.config.hidden_size})",
                )
                ckpt.record(
                    "scheduled",
                    nodes=[{"name": "elevated_transformer_layer", "op": sel.chosen}],
                    selections=[sel],
                )
            _run_tf._stax_megakernel_match = tf_match  # type: ignore[attr-defined]
            _run_tf._stax_megakernel_tier = "persistent_transformer_14op"  # type: ignore[attr-defined]
            return _run_tf

    # 2. Try Sparse MoE Decode elevation (10+ ops -> 1 launch)
    moe_match = match_moe_graph_module(graph_module, example_inputs)
    if moe_match is not None:
        x_moe = example_inputs[moe_match.x_idx]
        if (
            x_moe.device.type == "cuda"
            and x_moe.dtype == tp.bfloat16
            and int(x_moe.shape[0]) == 1
        ):
            moe_runner = PersistentDecodeMoELayer(
                moe_match.config,
                has_rmsnorm=moe_match.has_rmsnorm,
                has_residual=moe_match.has_residual,
                target=detect_active_target("cuda"),
            )

            def _run_moe(*args: Any) -> Any:
                out = moe_runner(
                    args[moe_match.x_idx],
                    args[moe_match.w_router_idx],
                    args[moe_match.w_gu_experts_idx],
                    args[moe_match.w_dn_experts_idx],
                    rms_w=args[moe_match.rms_w_idx] if moe_match.rms_w_idx is not None else None,
                    w_gu_shared=args[moe_match.w_gu_shared_idx] if moe_match.w_gu_shared_idx is not None else None,
                    w_dn_shared=args[moe_match.w_dn_shared_idx] if moe_match.w_dn_shared_idx is not None else None,
                )
                return out if moe_match.single_output else (out,)

            if ckpt is not None:
                sel = ckpt.resolve_selection(
                    stage="scheduled",
                    selection_point="megakernel_elevation",
                    default_choice="persistent_sparse_moe",
                    candidates=("persistent_sparse_moe", "standard"),
                    reason=f"matched Sparse MoE (E={moe_match.config.num_experts}, K={moe_match.config.top_k})",
                )
                ckpt.record(
                    "scheduled",
                    nodes=[{"name": "elevated_sparse_moe", "op": sel.chosen}],
                    selections=[sel],
                )
            _run_moe._stax_megakernel_match = moe_match  # type: ignore[attr-defined]
            _run_moe._stax_megakernel_tier = "persistent_sparse_moe"  # type: ignore[attr-defined]
            return _run_moe

    # 3. SwiGLU DenseMLP / RMSNorm+SwiGLU+Residual elevation (3-tier continuum)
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
                num_warps=None,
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
                num_warps=None,
                waves_per_sm=2,
            )
            batched_runner[0] = r
        return r

    from ..memory_plan import align_up, get_shared_scratch_arena

    prefill_arena = get_shared_scratch_arena(
        align_up(max(1, int(x_ex.shape[0])) * I * 2, 256),
        device=str(x_ex.device),
        pool_key="stax_prefill_swiglu_scratch",
    )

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
            need_bytes = tokens * I * 2
            if need_bytes > prefill_arena.capacity_bytes:
                prefill_arena.ensure_capacity(need_bytes)
            mid_buf = prefill_arena._buffer[:need_bytes].view(tp.bfloat16).reshape(tokens, I)
            mid = fused_swiglu_gemm(xn, w_gu, out=mid_buf)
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
    "MatchedMoEBlock",
    "MatchedSwiGLUBlock",
    "MatchedTransformerLayer",
    "match_moe_graph_module",
    "match_swiglu_graph_module",
    "match_transformer_layer_graph_module",
    "try_elevate_megakernel",
]
