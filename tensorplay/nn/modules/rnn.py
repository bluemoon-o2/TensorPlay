r"""Recurrent modules: RNN, LSTM, GRU and their single-step cells.

Implements stacked unidirectional and bidirectional RNN, LSTM, and GRU layers
over dense and packed sequences using batched input pre-projection GEMMs,
fused gate activations, and native CPU fused kernels when eligible.
"""

import math
import numbers
import warnings
import weakref

import tensorplay as tp
from tensorplay import Tensor
from .module import Module
from ..parameter import Parameter
from .. import init
from ..utils.rnn import PackedSequence, invert_permutation
from .. import functional as F

__all__ = [
    "RNNBase",
    "RNN",
    "LSTM",
    "GRU",
    "RNNCellBase",
    "RNNCell",
    "LSTMCell",
    "GRUCell",
]


def _apply_permutation(tensor: Tensor, permutation: Tensor, dim: int = 1) -> Tensor:
    return tensor.index_select(dim, permutation)


# ---------------------------------------------------------------------------
#
#   cell(input, hidden, params, pre_compute_input=False) -> hidden
# where params is the (w_ih, w_hh, b_ih, b_hh, w_hr) tuple of CellParams and
# pre_compute_input indicates that `input` already holds linear_ih(input).
# ---------------------------------------------------------------------------


def _rnn_tanh_cell(input, hidden, params, pre_compute_input=False):
    w_ih, w_hh, b_ih, b_hh, _ = params
    # Out-of-place add: in-place add_ on an op result drops the input-side
    # branch from the autograd graph (no version-counter fixup here).
    out = F.linear(hidden, w_hh, b_hh) + (
        input if pre_compute_input else F.linear(input, w_ih, b_ih))
    return out.tanh()


def _rnn_relu_cell(input, hidden, params, pre_compute_input=False):
    w_ih, w_hh, b_ih, b_hh, _ = params
    out = F.linear(hidden, w_hh, b_hh) + (
        input if pre_compute_input else F.linear(input, w_ih, b_ih))
    return out.relu()


def _lstm_cell(input, hidden, params, pre_compute_input=False):
    w_ih, w_hh, b_ih, b_hh, w_hr = params
    hx, cx = hidden

    gates = F.linear(hx, w_hh, b_hh) + (
        input if pre_compute_input else F.linear(input, w_ih, b_ih))
    # The gates are as wide as the cell state; a projected hx is narrower.
    H = cx.size(1)
    # narrow (not chunk) keeps the autograd graph: chunk has no registered
    # derivative, while narrow is a differentiable view on every backend.
    ingate = gates.narrow(1, 0, H).sigmoid()
    forgetgate = gates.narrow(1, H, H).sigmoid()
    cellgate = gates.narrow(1, 2 * H, H).tanh()
    outgate = gates.narrow(1, 3 * H, H).sigmoid()
    cy = forgetgate * cx + ingate * cellgate
    hy = outgate * cy.tanh()
    if w_hr is not None:
        hy = hy.matmul(w_hr.t())
    return hy, cy


def _gru_cell(input, hidden, params, pre_compute_input=False):
    w_ih, w_hh, b_ih, b_hh, _ = params

    igates = input if pre_compute_input else F.linear(input, w_ih, b_ih)
    hgates = F.linear(hidden, w_hh, b_hh)
    H = hidden.size(1)
    # narrow instead of chunk: chunk slices carry no autograd history.
    ri = igates.narrow(1, 0, H)
    zi = igates.narrow(1, H, H)
    ni = igates.narrow(1, 2 * H, H)
    rh = hgates.narrow(1, 0, H)
    zh = hgates.narrow(1, H, H)
    nh = hgates.narrow(1, 2 * H, H)
    reset_gate = (rh + ri).sigmoid()
    input_gate = (zh + zi).sigmoid()
    new_gate = (ni + nh * reset_gate).tanh()
    return (hidden - new_gate) * input_gate + new_gate


# ---------------------------------------------------------------------------
# Generic helpers over "hidden" values (Tensor for RNN/GRU, (h, c) for LSTM);
# ---------------------------------------------------------------------------


def _hidden_slice(hidden, start, end):
    length = end - start
    if isinstance(hidden, tuple):
        return (hidden[0].narrow(0, start, length), hidden[1].narrow(0, start, length))
    return hidden.narrow(0, start, length)


def _hidden_cat(hiddens):
    if isinstance(hiddens[0], tuple):
        return (
            tp.cat([h[0] for h in hiddens], 0),
            tp.cat([h[1] for h in hiddens], 0),
        )
    return tp.cat(hiddens, 0)


def _hidden_as_output(hidden):
    if isinstance(hidden, tuple):
        return hidden[0]
    return hidden


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def _is_eager_tensor(tensor) -> bool:
    return type(tensor) in (Tensor, Parameter)


def _is_cuda_tensor(tensor) -> bool:
    return (
        _is_eager_tensor(tensor)
        and getattr(tensor, "device", None) is not None
        and tensor.device.type == "cuda"
    )


def _is_mps_tensor(tensor) -> bool:
    return (
        _is_eager_tensor(tensor)
        and getattr(tensor, "device", None) is not None
        and tensor.device.type == "mps"
    )


_EMPTY_MPS_LSTM_SENTINELS: dict[tuple, Tensor] = {}


def _get_empty_mps_sentinel(dtype, device) -> Tensor:
    key = (dtype, str(device))
    t = _EMPTY_MPS_LSTM_SENTINELS.get(key)
    if t is None:
        t = tp.empty((0,), dtype=dtype, device=device)
        _EMPTY_MPS_LSTM_SENTINELS[key] = t
    return t


class _FusedLstmGatesMPS(tp.autograd.Function):
    @staticmethod
    def forward(ctx, gates: Tensor, cx: Tensor):
        empty_h = _get_empty_mps_sentinel(gates.dtype, gates.device)
        hy, cy, ws = tp._C._thnn_fused_lstm_cell(gates, empty_h, cx, None, None)
        ctx.save_for_backward(cx, cy, ws)
        return hy, cy

    @staticmethod
    def backward(ctx, grad_hy, grad_cy):
        cx, cy, ws = ctx.saved_tensors
        d_gates, d_cx, _ = tp._C._thnn_fused_lstm_cell_backward_impl(
            grad_hy, grad_cy, cx, cy, ws, False
        )
        return d_gates, d_cx


class _FusedLstmGatesPair(tp.autograd.Function):
    """Vendor-neutral fused LSTM cell wrapper for accelerators implementing
    ``_thnn_fused_lstm_cell`` / ``_thnn_fused_lstm_cell_backward_impl``."""

    @staticmethod
    def forward(ctx, input_gates: Tensor, hidden_gates: Tensor, cx: Tensor):
        hy, cy, ws = tp._C._thnn_fused_lstm_cell(input_gates, hidden_gates, cx, None, None)
        ctx.save_for_backward(cx, cy, ws)
        return hy, cy

    @staticmethod
    def backward(ctx, grad_hy, grad_cy):
        cx, cy, ws = ctx.saved_tensors
        d_gates, d_cx, _ = tp._C._thnn_fused_lstm_cell_backward_impl(
            grad_hy, grad_cy, cx, cy, ws, False
        )
        return d_gates, d_gates, d_cx


_NATIVE_LSTM_BACKENDS = {}


def register_native_lstm_backend(device_type: str, runner) -> None:
    """Register an out-of-tree accelerator sequence-LSTM runner."""
    _NATIVE_LSTM_BACKENDS[str(device_type)] = runner


def _can_use_fused_lstm_pair(tensor) -> bool:
    if not _is_eager_tensor(tensor):
        return False
    dt = tensor.device.type
    if dt in ("cpu", "cuda", "mps"):
        return False
    if tensor.dtype not in (tp.float32, tp.float16, tp.bfloat16):
        return False
    if _LEN_DISPATCH_MODE is not None and _LEN_DISPATCH_MODE() > 0:
        return False
    return hasattr(tp._C, "_thnn_fused_lstm_cell") and hasattr(
        tp._C, "_thnn_fused_lstm_cell_backward_impl"
    )


_LEN_DISPATCH_MODE = getattr(getattr(tp, "_C", None), "_len_dispatch_mode", None)
_MPS_LSTM_FWD_FN = getattr(getattr(tp, "_C", None), "_mps_lstm_fwd", None)
_MPS_LSTM_BWD_FN = getattr(getattr(tp, "_C", None), "_mps_lstm_bwd", None)


class _MPSLstmFunction(tp.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: Tensor,
        h0: Tensor,
        c0: Tensor,
        has_biases: bool,
        num_layers: int,
        bidirectional: bool,
        batch_first: bool,
        *flat_weights: Tensor,
    ):
        output, hn, cn, h_all, c_all, ws_all, layer_inputs = _MPS_LSTM_FWD_FN(
            input,
            h0,
            c0,
            flat_weights,
            has_biases,
            num_layers,
            bidirectional,
            batch_first,
            True,
        )
        ctx.has_biases = has_biases
        ctx.num_layers = num_layers
        ctx.bidirectional = bidirectional
        ctx.batch_first = batch_first
        ctx.save_for_backward(
            input, h0, c0, h_all, c_all, ws_all, layer_inputs, *flat_weights
        )
        return output, hn, cn

    @staticmethod
    def backward(ctx, grad_output, grad_hn, grad_cn):
        saved = ctx.saved_tensors
        input, h0, c0, h_all, c_all, ws_all, layer_inputs = saved[:7]
        flat_weights = saved[7:]
        needs = ctx.needs_input_grad
        grad_input, grad_h0, grad_c0, grad_params = _MPS_LSTM_BWD_FN(
            grad_output,
            grad_hn,
            grad_cn,
            input,
            h0,
            c0,
            h_all,
            c_all,
            ws_all,
            layer_inputs,
            flat_weights,
            ctx.has_biases,
            ctx.num_layers,
            ctx.bidirectional,
            ctx.batch_first,
            bool(needs[0]),
        )
        return (
            grad_input if needs[0] else None,
            grad_h0 if needs[1] else None,
            grad_c0 if needs[2] else None,
            None,
            None,
            None,
            None,
            *(gp if needs[7 + i] else None for i, gp in enumerate(grad_params)),
        )


def _can_use_native_mps_lstm(
    input,
    hx,
    flat_weights,
    num_layers: int,
    batch_first: bool,
    has_projections: bool,
) -> bool:
    """Check whether native C++ sequence-level MPS LSTM is eligible."""
    if _MPS_LSTM_FWD_FN is None or has_projections or not _is_mps_tensor(input):
        return False
    if input.dtype not in (tp.float32, tp.float16, tp.bfloat16):
        return False
    if input.dim() != 3:
        return False
    seq_len = input.size(1) if batch_first else input.size(0)
    batch_size = input.size(0) if batch_first else input.size(1)
    if seq_len <= 0 or batch_size <= 0 or num_layers <= 0:
        return False
    if _LEN_DISPATCH_MODE is not None and _LEN_DISPATCH_MODE() > 0:
        return False
    if not _is_mps_tensor(hx[0]) or not _is_mps_tensor(hx[1]):
        return False
    return all(w is not None and _is_mps_tensor(w) for w in flat_weights)


def _run_native_mps_lstm(
    input,
    hx,
    flat_weights,
    has_biases: bool,
    num_layers: int,
    dropout_p: float,
    train: bool,
    bidirectional: bool,
    batch_first: bool,
):
    h0, c0 = hx
    grad_on = tp.is_grad_enabled()
    use_dropout = dropout_p != 0.0 and train and num_layers > 1
    if not use_dropout:
        if grad_on:
            return _MPSLstmFunction.apply(
                input,
                h0,
                c0,
                bool(has_biases),
                int(num_layers),
                bool(bidirectional),
                bool(batch_first),
                *flat_weights,
            )
        output, hn, cn, _, _, _, _ = _MPS_LSTM_FWD_FN(
            input,
            h0,
            c0,
            flat_weights,
            bool(has_biases),
            int(num_layers),
            bool(bidirectional),
            bool(batch_first),
            False,
        )
        return output, hn, cn

    # Multi-layer training with dropout: execute each layer via the C++ MPS
    # sequence kernel and apply autograd-tracked dropout between layers.
    dirs = 2 if bidirectional else 1
    stride = (4 if has_biases else 2) * dirs
    layer_in = input
    hns = []
    cns = []
    for layer in range(num_layers):
        l_h0 = h0.narrow(0, layer * dirs, dirs)
        l_c0 = c0.narrow(0, layer * dirs, dirs)
        l_weights = flat_weights[layer * stride : (layer + 1) * stride]
        if grad_on:
            layer_out, l_hn, l_cn = _MPSLstmFunction.apply(
                layer_in,
                l_h0,
                l_c0,
                bool(has_biases),
                1,
                bool(bidirectional),
                bool(batch_first),
                *l_weights,
            )
        else:
            layer_out, l_hn, l_cn, _, _, _, _ = _MPS_LSTM_FWD_FN(
                layer_in,
                l_h0,
                l_c0,
                l_weights,
                bool(has_biases),
                1,
                bool(bidirectional),
                bool(batch_first),
                False,
            )
        hns.append(l_hn)
        cns.append(l_cn)
        layer_in = (
            F.dropout(layer_out, dropout_p, True)
            if layer < num_layers - 1
            else layer_out
        )
    return layer_in, tp.cat(hns, 0), tp.cat(cns, 0)


def _can_use_mps_fused_lstm_gates(tensor) -> bool:
    if not _is_mps_tensor(tensor):
        return False
    if tensor.dtype not in (tp.float32, tp.float16, tp.bfloat16):
        return False
    len_modes = getattr(getattr(tp, "_C", None), "_len_dispatch_mode", None)
    if callable(len_modes) and len_modes() > 0:
        return False
    return True


def _combine_biases(b_ih, b_hh):
    if b_ih is not None and b_hh is not None:
        return b_ih + b_hh
    return b_ih if b_ih is not None else b_hh


def _can_use_native_cpu_lstm(
    input,
    hx,
    flat_weights,
    has_biases: bool,
    num_layers: int,
    dropout_p: float,
    train: bool,
    batch_first: bool,
    has_projections: bool,
) -> bool:
    """Check whether the native fused CPU LSTM kernel is exact and eligible."""
    if not _is_eager_tensor(input) or input.device.type != "cpu":
        return False
    if has_projections or not has_biases:
        return False
    if _any_autocast_enabled():
        return False
    # Keep active dispatch modes (such as FlopCounterMode) on the decomposed
    # matmul/linear path so mode hooks observe the individual op dispatches.
    len_modes = getattr(getattr(tp, "_C", None), "_len_dispatch_mode", None)
    if callable(len_modes) and len_modes() > 0:
        return False
    try:
        from tensorplay.utils._dispatch import is_in_tensorplay_dispatch_mode

        if is_in_tensorplay_dispatch_mode():
            return False
    except Exception:
        pass
    if dropout_p != 0.0 and train and num_layers > 1:
        return False
    if not _is_eager_tensor(input) or input.device.type != "cpu":
        return False
    if input.dtype != tp.float32:
        return False
    seq_len = input.size(1) if batch_first else input.size(0)
    batch_size = input.size(0) if batch_first else input.size(1)
    hidden_size = hx[1].size(2)
    # Weight-layout packing in the fused CPU kernel only pays off once the
    # sequence-batch-hidden work exceeds the packing/dispatch overhead.
    if seq_len <= 0 or hidden_size < 16 or seq_len * batch_size * hidden_size < 4096:
        return False
    if not _is_eager_tensor(hx[0]) or not _is_eager_tensor(hx[1]):
        return False
    return all(_is_eager_tensor(w) for w in flat_weights)


def _can_use_native_cuda_rnn(
    input,
    hiddens,
    flat_weights,
    num_layers: int,
    dropout_p: float,
    train: bool,
    batch_first: bool,
    has_projections: bool = False,
) -> bool:
    """Check whether native CUDA cuDNN-backed sequence RNN kernels are eligible."""
    if not _is_cuda_tensor(input):
        return False
    if has_projections:
        return False
    # Keep active dispatch modes (such as FlopCounterMode) on the decomposed
    # matmul/linear path so mode hooks observe individual op dispatches.
    len_modes = getattr(getattr(tp, "_C", None), "_len_dispatch_mode", None)
    if callable(len_modes) and len_modes() > 0:
        return False
    try:
        from tensorplay.utils._dispatch import is_in_tensorplay_dispatch_mode

        if is_in_tensorplay_dispatch_mode():
            return False
    except Exception:
        pass
    if dropout_p != 0.0 and train and num_layers > 1:
        return False
    if not _is_cuda_tensor(input):
        return False
    if input.dtype not in (tp.float32, tp.float16, tp.bfloat16, tp.float64):
        return False
    seq_len = input.size(1) if batch_first else input.size(0)
    batch_size = input.size(0) if batch_first else input.size(1)
    if seq_len <= 0 or batch_size <= 0:
        return False
    if not all(_is_cuda_tensor(h) for h in hiddens):
        return False
    return all(w is not None and _is_cuda_tensor(w) for w in flat_weights)


class _NativeRNNBreak:
    """Callable wrapper for sequence-level native RNN execution across graph breaks."""

    __slots__ = (
        "fn",
        "num_hiddens",
        "has_biases",
        "num_layers",
        "dropout_p",
        "train",
        "bidirectional",
        "batch_first",
        "__name__",
    )

    def __init__(
        self,
        fn,
        num_hiddens: int,
        has_biases: bool,
        num_layers: int,
        dropout_p: float,
        train: bool,
        bidirectional: bool,
        batch_first: bool,
    ) -> None:
        self.fn = fn
        self.num_hiddens = num_hiddens
        self.has_biases = bool(has_biases)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout_p)
        self.train = bool(train)
        self.bidirectional = bool(bidirectional)
        self.batch_first = bool(batch_first)
        self.__name__ = f"native_{getattr(fn, '__name__', 'rnn')}"

    def __call__(self, input, *tensors):
        hiddens = list(tensors[: self.num_hiddens])
        weights = list(tensors[self.num_hiddens :])
        return self.fn(
            input,
            hiddens,
            weights,
            self.has_biases,
            self.num_layers,
            self.dropout_p,
            self.train,
            self.bidirectional,
            self.batch_first,
        )

    def __repr__(self) -> str:
        return f"_NativeRNNBreak({self.__name__})"


def _maybe_trace_native_rnn(
    op_fn,
    input,
    hiddens,
    flat_weights,
    has_biases: bool,
    num_layers: int,
    dropout_p: float,
    train: bool,
    bidirectional: bool,
    batch_first: bool,
    *,
    has_projections: bool = False,
    allow_cpu_lstm: bool = False,
    num_outputs: int = 2,
):
    """Emit a fused native RNN graph-break node when tracing under compilation."""
    if (
        _is_eager_tensor(input)
        and all(_is_eager_tensor(h) for h in hiddens)
        and all(w is None or _is_eager_tensor(w) for w in flat_weights)
    ):
        return None
    from tensorplay.graph.proxy import Proxy

    all_tensors = (input, *hiddens, *flat_weights)
    tracer = None
    for value in all_tensors:
        if isinstance(value, Proxy):
            tracer = value.tracer
            break
    if tracer is None:
        return None

    compiler = getattr(tp, "compiler", None)
    if compiler is not None and compiler.is_exporting():
        return None
    from tensorplay.graph.frame_frontend import _OpaqueCall, _fullgraph_mode

    if _fullgraph_mode.get():
        return None

    def _sample(value):
        return value._sample() if isinstance(value, Proxy) else value

    s_input = _sample(input)
    s_hiddens = [_sample(h) for h in hiddens]
    s_weights = [_sample(w) for w in flat_weights]
    if (
        s_input is None
        or any(h is None for h in s_hiddens)
        or any(w is None for w in s_weights)
    ):
        return None

    eligible = _can_use_native_cuda_rnn(
        s_input,
        s_hiddens,
        s_weights,
        num_layers,
        dropout_p,
        train,
        batch_first,
        has_projections=has_projections,
    )
    if not eligible and allow_cpu_lstm:
        eligible = _can_use_native_cpu_lstm(
            s_input,
            s_hiddens,
            s_weights,
            has_biases,
            num_layers,
            dropout_p,
            train,
            batch_first,
            has_projections,
        )
    if not eligible:
        return None

    break_fn = _NativeRNNBreak(
        op_fn,
        len(hiddens),
        has_biases,
        num_layers,
        dropout_p,
        train,
        bidirectional,
        batch_first,
    )
    res_proxy = tracer.create_proxy(
        "call_function",
        _OpaqueCall(break_fn, reuse_capture_output=False),
        all_tensors,
        {},
    )
    outputs = tuple(res_proxy[i] for i in range(num_outputs))
    for out in outputs:
        if isinstance(out, Proxy):
            out.node.meta["tp_sample_is_tensor"] = True
    return outputs


def _layer_scan(step_inputs, hidden, params, cell, pre_compute_input):
    w_ih, w_hh, b_ih, b_hh, w_hr = params
    if pre_compute_input:
        first_inp = step_inputs[0] if step_inputs else None
        use_addmm = first_inp is not None and (
            _is_cuda_tensor(first_inp)
            or _is_mps_tensor(first_inp)
            or (_is_eager_tensor(first_inp) and first_inp.device.type != "cpu")
        )
        w_hh_t = w_hh.t() if use_addmm else None
        if cell is _lstm_cell:
            hx, cx = hidden
            H = cx.size(1)
            w_hr_t = w_hr.t() if w_hr is not None else None
            step_outputs = []
            if first_inp is not None and _can_use_mps_fused_lstm_gates(first_inp):
                grad_on = tp.is_grad_enabled()
                empty_h = (
                    None
                    if grad_on
                    else _get_empty_mps_sentinel(first_inp.dtype, first_inp.device)
                )
                for inp in step_inputs:
                    gates = tp.addmm(inp, hx, w_hh_t)
                    if grad_on:
                        hx, cx = _FusedLstmGatesMPS.apply(gates, cx)
                    else:
                        hx, cx, _ = tp._C._thnn_fused_lstm_cell(
                            gates, empty_h, cx, None, None
                        )
                    if w_hr_t is not None:
                        hx = hx.matmul(w_hr_t)
                    step_outputs.append(hx)
            elif use_addmm:
                for inp in step_inputs:
                    gates = tp.addmm(inp, hx, w_hh_t)
                    if_gates = gates.narrow(1, 0, 2 * H).sigmoid()
                    cx = (
                        if_gates.narrow(1, H, H) * cx
                        + if_gates.narrow(1, 0, H) * gates.narrow(1, 2 * H, H).tanh()
                    )
                    hx = gates.narrow(1, 3 * H, H).sigmoid() * cx.tanh()
                    if w_hr_t is not None:
                        hx = hx.matmul(w_hr_t)
                    step_outputs.append(hx)
            else:
                for inp in step_inputs:
                    gates = F.linear(hx, w_hh) + inp
                    if_gates = gates.narrow(1, 0, 2 * H).sigmoid()
                    cx = (
                        if_gates.narrow(1, H, H) * cx
                        + if_gates.narrow(1, 0, H) * gates.narrow(1, 2 * H, H).tanh()
                    )
                    hx = gates.narrow(1, 3 * H, H).sigmoid() * cx.tanh()
                    if w_hr_t is not None:
                        hx = hx.matmul(w_hr_t)
                    step_outputs.append(hx)
            return step_outputs, (hx, cx)
        if cell is _gru_cell:
            H = hidden.size(1)
            step_outputs = []
            if use_addmm:
                for inp in step_inputs:
                    hgates = (
                        tp.addmm(b_hh, hidden, w_hh_t)
                        if b_hh is not None
                        else hidden.matmul(w_hh_t)
                    )
                    rz = (
                        hgates.narrow(1, 0, 2 * H) + inp.narrow(1, 0, 2 * H)
                    ).sigmoid()
                    new_gate = (
                        inp.narrow(1, 2 * H, H)
                        + hgates.narrow(1, 2 * H, H) * rz.narrow(1, 0, H)
                    ).tanh()
                    hidden = (hidden - new_gate) * rz.narrow(1, H, H) + new_gate
                    step_outputs.append(hidden)
            else:
                for inp in step_inputs:
                    hgates = F.linear(hidden, w_hh, b_hh)
                    rz = (
                        hgates.narrow(1, 0, 2 * H) + inp.narrow(1, 0, 2 * H)
                    ).sigmoid()
                    new_gate = (
                        inp.narrow(1, 2 * H, H)
                        + hgates.narrow(1, 2 * H, H) * rz.narrow(1, 0, H)
                    ).tanh()
                    hidden = (hidden - new_gate) * rz.narrow(1, H, H) + new_gate
                    step_outputs.append(hidden)
            return step_outputs, hidden
        if cell is _rnn_tanh_cell:
            step_outputs = []
            if use_addmm:
                for inp in step_inputs:
                    hidden = tp.addmm(inp, hidden, w_hh_t).tanh()
                    step_outputs.append(hidden)
            else:
                for inp in step_inputs:
                    hidden = (F.linear(hidden, w_hh) + inp).tanh()
                    step_outputs.append(hidden)
            return step_outputs, hidden
        if cell is _rnn_relu_cell:
            step_outputs = []
            if use_addmm:
                for inp in step_inputs:
                    hidden = tp.addmm(inp, hidden, w_hh_t).relu()
                    step_outputs.append(hidden)
            else:
                for inp in step_inputs:
                    hidden = (F.linear(hidden, w_hh) + inp).relu()
                    step_outputs.append(hidden)
            return step_outputs, hidden

    step_outputs = []
    for inp in step_inputs:
        hidden = cell(inp, hidden, params, pre_compute_input)
        step_outputs.append(_hidden_as_output(hidden))
    return step_outputs, hidden


def _precompute_bias(params, cell):
    """Bias for the batched input projection (fuses b_ih + b_hh when valid)."""
    if cell in (_lstm_cell, _rnn_tanh_cell, _rnn_relu_cell):
        return _combine_biases(params[2], params[3])
    return params[2]


def _step_fast(step_input, hidden, params, cell, w_hh_t, w_hr_t, use_addmm):
    """Execute one pre-projected recurrence step with hoisted weight views."""
    w_ih, w_hh, b_ih, b_hh, w_hr = params
    if cell is _lstm_cell:
        hx, cx = hidden
        if use_addmm and _can_use_fused_lstm_pair(step_input):
            hgates = hx.matmul(w_hh_t)
            if tp.is_grad_enabled():
                hy, cy = _FusedLstmGatesPair.apply(step_input, hgates, cx)
            else:
                hy, cy, _ = tp._C._thnn_fused_lstm_cell(step_input, hgates, cx, None, None)
            if w_hr_t is not None:
                hy = hy.matmul(w_hr_t)
            return hy, cy
        H = cx.size(1)
        gates = (
            tp.addmm(step_input, hx, w_hh_t)
            if use_addmm
            else F.linear(hx, w_hh) + step_input
        )
        if_gates = gates.narrow(1, 0, 2 * H).sigmoid()
        cy = (
            if_gates.narrow(1, H, H) * cx
            + if_gates.narrow(1, 0, H) * gates.narrow(1, 2 * H, H).tanh()
        )
        hy = gates.narrow(1, 3 * H, H).sigmoid() * cy.tanh()
        if w_hr_t is not None:
            hy = hy.matmul(w_hr_t)
        return hy, cy
    if cell is _gru_cell:
        H = hidden.size(1)
        if use_addmm:
            hgates = (
                tp.addmm(b_hh, hidden, w_hh_t)
                if b_hh is not None
                else hidden.matmul(w_hh_t)
            )
        else:
            hgates = F.linear(hidden, w_hh, b_hh)
        rz = (
            hgates.narrow(1, 0, 2 * H) + step_input.narrow(1, 0, 2 * H)
        ).sigmoid()
        new_gate = (
            step_input.narrow(1, 2 * H, H)
            + hgates.narrow(1, 2 * H, H) * rz.narrow(1, 0, H)
        ).tanh()
        return (hidden - new_gate) * rz.narrow(1, H, H) + new_gate
    if cell is _rnn_tanh_cell:
        pre = (
            tp.addmm(step_input, hidden, w_hh_t)
            if use_addmm
            else F.linear(hidden, w_hh) + step_input
        )
        return pre.tanh()
    if cell is _rnn_relu_cell:
        pre = (
            tp.addmm(step_input, hidden, w_hh_t)
            if use_addmm
            else F.linear(hidden, w_hh) + step_input
        )
        return pre.relu()
    return cell(step_input, hidden, params, True)


def _full_layer(input, input_hidden, params, cell, pre_compute_input=True):
    # Pre-compute the input-to-hidden projection across all time steps in one
    # batched GEMM on both CPU and GPU to avoid T small matmul launches.
    if pre_compute_input:
        proj_bias = _precompute_bias(params, cell)
        if input.size(0) == 1:
            step_inputs = [F.linear(input.select(0, 0), params[0], proj_bias)]
        else:
            input_w = F.linear(input, params[0], proj_bias)
            # select views keep the autograd graph intact on every backend.
            step_inputs = [input_w.select(0, i) for i in range(input_w.size(0))]
        step_outputs, final_hidden = _layer_scan(
            step_inputs, input_hidden, params, cell, True
        )
    else:
        step_inputs = [input.select(0, i) for i in range(input.size(0))]
        step_outputs, final_hidden = _layer_scan(
            step_inputs, input_hidden, params, cell, False
        )
    if not step_outputs:
        raise RuntimeError("Expected sequence length to be larger than 0 in RNN")
    if len(step_outputs) == 1:
        return step_outputs[0].unsqueeze(0), final_hidden
    return tp.stack(step_outputs, 0), final_hidden


def _full_bidirectional_layer(input, input_hidden, params_pair, cell, pre_compute_input=True):
    fw_params, rev_params = params_pair
    fw_hidden, rev_hidden = input_hidden
    if pre_compute_input:
        fw_bias = _precompute_bias(fw_params, cell)
        rev_bias = _precompute_bias(rev_params, cell)
        gate_dim = fw_params[0].size(0)
        w_ih_bi = tp.cat([fw_params[0], rev_params[0]], 0)
        b_ih_bi = (
            tp.cat([fw_bias, rev_bias], 0)
            if (fw_bias is not None and rev_bias is not None)
            else None
        )
        input_w_bi = F.linear(input, w_ih_bi, b_ih_bi)
        fw_input_w = input_w_bi.narrow(2, 0, gate_dim)
        rev_input_w = input_w_bi.narrow(2, gate_dim, gate_dim)
        seq_len = input_w_bi.size(0)
        fw_outputs, fw_hidden_out = _layer_scan(
            [fw_input_w.select(0, i) for i in range(seq_len)],
            fw_hidden, fw_params, cell, True
        )
        if not fw_outputs:
            raise RuntimeError("Expected sequence length to be larger than 0 in RNN")
        fw_output = tp.stack(fw_outputs, 0)
        rev_step_inputs = [rev_input_w.select(0, i) for i in range(seq_len - 1, -1, -1)]
        rev_outputs, rev_hidden_out = _layer_scan(
            rev_step_inputs, rev_hidden, rev_params, cell, True
        )
        rev_outputs.reverse()
        rev_output = tp.stack(rev_outputs, 0)
    else:
        step_inputs = [input.select(0, i) for i in range(input.size(0))]
        fw_outputs, fw_hidden_out = _layer_scan(
            step_inputs, fw_hidden, fw_params, cell, False
        )
        if not fw_outputs:
            raise RuntimeError("Expected sequence length to be larger than 0 in RNN")
        fw_output = tp.stack(fw_outputs, 0)
        rev_step_inputs = list(step_inputs)[::-1]
        rev_outputs, rev_hidden_out = _layer_scan(
            rev_step_inputs, rev_hidden, rev_params, cell, False
        )
        rev_outputs.reverse()
        rev_output = tp.stack(rev_outputs, 0)
    output = tp.cat([fw_output, rev_output], fw_output.dim() - 1)
    return output, (fw_hidden_out, rev_hidden_out)


def _packed_layer(
    packed_input,
    input_hidden,
    params,
    cell,
    is_cpu,
    batch_sizes_list=None,
    precomputed_data=None,
):
    data = precomputed_data if precomputed_data is not None else packed_input.data
    batch_sizes = (
        batch_sizes_list
        if batch_sizes_list is not None
        else packed_input.batch_sizes.tolist()
    )
    step_outputs = []
    hiddens = []
    input_offset = 0
    num_steps = len(batch_sizes)
    last_batch_size = batch_sizes[0]

    pre_compute_input = precomputed_data is not None
    if is_cpu and not pre_compute_input:
        data = F.linear(data, params[0], _precompute_bias(params, cell))
        pre_compute_input = True

    use_addmm = pre_compute_input and (
        _is_cuda_tensor(data)
        or _is_mps_tensor(data)
        or (_is_eager_tensor(data) and data.device.type != "cpu")
    )
    w_hh_t = params[1].t() if use_addmm else None
    w_hr_t = params[4].t() if (pre_compute_input and params[4] is not None) else None

    # Batch sizes is a sequence of decreasing lengths, which are offsets
    # into a 1D list of inputs. At every step we slice out batch_size elements,
    # and possibly account for the decrease in the batch size since the last
    # step, which requires us to slice the hidden state (since some sequences
    # are completed now). The sliced parts are also saved, because we will
    # need to return a tensor of final hidden state.
    hidden = input_hidden
    for i in range(num_steps):
        batch_size = batch_sizes[i]
        step_input = data.narrow(0, input_offset, batch_size)
        input_offset += batch_size
        dec = last_batch_size - batch_size
        if dec > 0:
            hiddens.append(
                _hidden_slice(hidden, last_batch_size - dec, last_batch_size)
            )
            hidden = _hidden_slice(hidden, 0, last_batch_size - dec)

        last_batch_size = batch_size
        if pre_compute_input:
            hidden = _step_fast(
                step_input, hidden, params, cell, w_hh_t, w_hr_t, use_addmm
            )
        else:
            hidden = cell(step_input, hidden, params, False)
        step_outputs.append(_hidden_as_output(hidden))
    hiddens.append(hidden)
    hiddens.reverse()

    output = PackedSequence(tp.cat(step_outputs, 0), packed_input.batch_sizes)
    return output, _hidden_cat(hiddens)


def _reversed_packed_layer(
    packed_input,
    input_hidden,
    params,
    cell,
    is_cpu,
    batch_sizes_list=None,
    precomputed_data=None,
):
    data = precomputed_data if precomputed_data is not None else packed_input.data
    batch_sizes = (
        batch_sizes_list
        if batch_sizes_list is not None
        else packed_input.batch_sizes.tolist()
    )
    step_outputs = []
    input_offset = data.size(0)
    num_steps = len(batch_sizes)
    last_batch_size = batch_sizes[num_steps - 1]

    pre_compute_input = precomputed_data is not None
    if is_cpu and not pre_compute_input:
        data = F.linear(data, params[0], _precompute_bias(params, cell))
        pre_compute_input = True

    use_addmm = pre_compute_input and (
        _is_cuda_tensor(data)
        or _is_mps_tensor(data)
        or (_is_eager_tensor(data) and data.device.type != "cpu")
    )
    w_hh_t = params[1].t() if use_addmm else None
    w_hr_t = params[4].t() if (pre_compute_input and params[4] is not None) else None

    # Here the situation is similar to above, except we start out with the
    # smallest batch size (and a small set of hidden states we actually use),
    # and progressively expand the hidden states, as we move backwards over
    # the 1D list of inputs.
    hidden = _hidden_slice(input_hidden, 0, batch_sizes[num_steps - 1])
    for i in range(num_steps - 1, -1, -1):
        batch_size = batch_sizes[i]
        inc = batch_size - last_batch_size
        if inc > 0:
            hidden = _hidden_cat(
                [hidden, _hidden_slice(input_hidden, last_batch_size, batch_size)]
            )
        step_input = data.narrow(0, input_offset - batch_size, batch_size)
        input_offset -= batch_size
        last_batch_size = batch_size
        if pre_compute_input:
            hidden = _step_fast(
                step_input, hidden, params, cell, w_hh_t, w_hr_t, use_addmm
            )
        else:
            hidden = cell(step_input, hidden, params, False)
        step_outputs.append(_hidden_as_output(hidden))
    step_outputs.reverse()
    output = PackedSequence(tp.cat(step_outputs, 0), packed_input.batch_sizes)
    return output, hidden


def _packed_bidirectional_layer(
    packed_input, input_hidden, params_pair, cell, is_cpu, batch_sizes_list=None
):
    fw_params, rev_params = params_pair
    fw_hidden, rev_hidden = input_hidden
    if batch_sizes_list is None:
        batch_sizes_list = packed_input.batch_sizes.tolist()
    fw_pre = None
    rev_pre = None
    if is_cpu:
        fw_bias = _precompute_bias(fw_params, cell)
        rev_bias = _precompute_bias(rev_params, cell)
        gate_dim = fw_params[0].size(0)
        w_ih_bi = tp.cat([fw_params[0], rev_params[0]], 0)
        b_ih_bi = (
            tp.cat([fw_bias, rev_bias], 0)
            if (fw_bias is not None and rev_bias is not None)
            else None
        )
        data_bi = F.linear(packed_input.data, w_ih_bi, b_ih_bi)
        fw_pre = data_bi.narrow(1, 0, gate_dim)
        rev_pre = data_bi.narrow(1, gate_dim, gate_dim)
    fw_result = _packed_layer(
        packed_input,
        fw_hidden,
        fw_params,
        cell,
        is_cpu,
        batch_sizes_list=batch_sizes_list,
        precomputed_data=fw_pre,
    )
    rev_result = _reversed_packed_layer(
        packed_input,
        rev_hidden,
        rev_params,
        cell,
        is_cpu,
        batch_sizes_list=batch_sizes_list,
        precomputed_data=rev_pre,
    )
    output = PackedSequence(
        tp.cat([fw_result[0].data, rev_result[0].data], -1), packed_input.batch_sizes
    )
    return output, (fw_result[1], rev_result[1])


def _rnn_dropout(input, p):
    if isinstance(input, PackedSequence):
        return PackedSequence(F.dropout(input.data, p, True), input.batch_sizes)
    return F.dropout(input, p, True)


def _apply_layer_stack(layer_fn, input, hiddens, params, num_layers, dropout_p, train):
    if num_layers != len(hiddens):
        raise RuntimeError("Expected more hidden states in stacked_rnn")
    if num_layers != len(params):
        raise RuntimeError("Expected more hidden states in stacked_rnn")

    layer_input = input
    final_hiddens = []
    for l in range(num_layers):
        layer_output, final_hidden = layer_fn(layer_input, hiddens[l], params[l])
        final_hiddens.append(final_hidden)
        layer_input = layer_output

        if dropout_p != 0 and train and l < num_layers - 1:
            layer_input = _rnn_dropout(layer_input, dropout_p)

    return layer_input, final_hiddens


def _gather_params(flat_weights, has_biases, has_projections=False):
    # Parses a flat list of parameter tensors into per-(layer, direction)
    # (w_ih, w_hh, b_ih, b_hh, w_hr) tuples; gather parameter blocks.
    result = []
    if has_biases:
        if has_projections:
            if len(flat_weights) % 5 != 0:
                raise RuntimeError("got an incorrect number of RNN parameters")
            for i in range(0, len(flat_weights), 5):
                result.append(tuple(flat_weights[i : i + 5]))
        else:
            if len(flat_weights) % 4 != 0:
                raise RuntimeError("got an incorrect number of RNN parameters")
            for i in range(0, len(flat_weights), 4):
                result.append(
                    (flat_weights[i], flat_weights[i + 1], flat_weights[i + 2], flat_weights[i + 3], None)
                )
    else:
        if has_projections:
            if len(flat_weights) % 3 != 0:
                raise RuntimeError("got an incorrect number of RNN parameters")
            for i in range(0, len(flat_weights), 3):
                result.append((flat_weights[i], flat_weights[i + 1], None, None, flat_weights[i + 2]))
        else:
            if len(flat_weights) % 2 != 0:
                raise RuntimeError("got an incorrect number of RNN parameters")
            for i in range(0, len(flat_weights), 2):
                result.append((flat_weights[i], flat_weights[i + 1], None, None, None))
    return result


def _autocast_rnn_tensors(input, hiddens, flat_weights):
    """Cast eligible floating-point RNN inputs, states, and weights under active autocast."""
    device = getattr(input, "device", None)
    if device is None:
        return input, hiddens, flat_weights
    device_type = device.type
    try:
        enabled = bool(tp.is_autocast_enabled(device_type))
    except Exception:
        enabled = False
    if not enabled:
        return input, hiddens, flat_weights
    if not input.is_floating_point() or input.dtype == tp.float64:
        return input, hiddens, flat_weights
    target_dtype = tp.get_autocast_dtype(device_type)
    if target_dtype is None:
        return input, hiddens, flat_weights

    def _cast(tensor):
        if (
            tensor is None
            or not tensor.is_floating_point()
            or tensor.dtype == tp.float64
            or tensor.device.type != device_type
            or tensor.dtype == target_dtype
        ):
            return tensor
        return tensor.to(dtype=target_dtype)

    cast_input = _cast(input)
    cast_hiddens = [_cast(h) for h in hiddens]
    cast_weights = [_cast(w) for w in flat_weights]
    return cast_input, cast_hiddens, cast_weights


def _check_attributes(input, flat_weights, hiddens):
    # the hidden states must share one dtype and live on one device.
    for tensor in flat_weights:
        if tensor is None:
            continue
        if tensor.dtype != input.dtype or tensor.device != input.device:
            raise RuntimeError(
                "Input and parameter tensors have different dtype or device: "
                f"input {input.dtype} {input.device}, parameter {tensor.dtype} {tensor.device}"
            )
    for hidden in hiddens:
        if hidden.dtype != input.dtype or hidden.device != input.device:
            raise RuntimeError(
                "Input and hidden tensors have different dtype or device: "
                f"input {input.dtype} {input.device}, hidden {hidden.dtype} {hidden.device}"
            )


def _one_hidden_rnn(cell, input, hx, flat_weights, has_biases, num_layers,
                    dropout_p, train, bidirectional, batch_first):
    input, [hx], flat_weights = _autocast_rnn_tensors(input, [hx], flat_weights)
    _check_attributes(input, flat_weights, [hx])
    native_op = (
        tp._C.gru
        if cell is _gru_cell
        else (
            tp._C.rnn_tanh
            if cell is _rnn_tanh_cell
            else (tp._C.rnn_relu if cell is _rnn_relu_cell else None)
        )
    )
    if native_op is not None:
        traced = _maybe_trace_native_rnn(
            native_op,
            input,
            [hx],
            flat_weights,
            has_biases,
            num_layers,
            dropout_p,
            train,
            bidirectional,
            batch_first,
            num_outputs=2,
        )
        if traced is not None:
            return traced
    if _can_use_native_cuda_rnn(
        input, [hx], flat_weights, num_layers, dropout_p, train, batch_first
    ):
        if cell is _gru_cell:
            return tp.gru(
                input,
                [hx],
                list(flat_weights),
                has_biases,
                num_layers,
                float(dropout_p),
                bool(train),
                bool(bidirectional),
                bool(batch_first),
            )
        if cell is _rnn_tanh_cell:
            return tp.rnn_tanh(
                input,
                [hx],
                list(flat_weights),
                has_biases,
                num_layers,
                float(dropout_p),
                bool(train),
                bool(bidirectional),
                bool(batch_first),
            )
        if cell is _rnn_relu_cell:
            return tp.rnn_relu(
                input,
                [hx],
                list(flat_weights),
                has_biases,
                num_layers,
                float(dropout_p),
                bool(train),
                bool(bidirectional),
                bool(batch_first),
            )
    input = input.transpose(0, 1) if batch_first else input
    params = _gather_params(flat_weights, has_biases)
    pre_compute_input = True
    if bidirectional:
        params = [(params[2 * i], params[2 * i + 1]) for i in range(num_layers)]
        hiddens = [(hx[2 * i], hx[2 * i + 1]) for i in range(num_layers)]

        def layer_fn(layer_input, hidden, param):
            return _full_bidirectional_layer(layer_input, hidden, param, cell, pre_compute_input)

        layer_input, final_hidden = _apply_layer_stack(
            layer_fn, input, hiddens, params, num_layers, dropout_p, train
        )
        flat_hiddens = []
        for pair in final_hidden:
            flat_hiddens.extend(pair)
        output, hy = layer_input, tp.stack(flat_hiddens, 0)
    else:

        def layer_fn(layer_input, hidden, param):
            return _full_layer(layer_input, hidden, param, cell, pre_compute_input)

        output, final_hidden = _apply_layer_stack(
            layer_fn, input,
        [hx.select(0, i) for i in range(hx.size(0))], params, num_layers,
        dropout_p, train
        )
        hy = tp.stack(final_hidden, 0)
    if batch_first:
        output = output.transpose(0, 1)
    return output, hy


def _one_hidden_rnn_packed(cell, data, batch_sizes, hx, flat_weights, has_biases,
                           num_layers, dropout_p, train, bidirectional):
    data, [hx], flat_weights = _autocast_rnn_tensors(data, [hx], flat_weights)
    packed_input = PackedSequence(data, batch_sizes)
    _check_attributes(data, flat_weights, [hx])
    params = _gather_params(flat_weights, has_biases)
    batch_sizes_list = batch_sizes.tolist()
    pre_compute_input = True
    if bidirectional:
        params = [(params[2 * i], params[2 * i + 1]) for i in range(num_layers)]
        hiddens = [(hx[2 * i], hx[2 * i + 1]) for i in range(num_layers)]

        def layer_fn(layer_input, hidden, param):
            return _packed_bidirectional_layer(
                layer_input,
                hidden,
                param,
                cell,
                pre_compute_input,
                batch_sizes_list=batch_sizes_list,
            )

        layer_input, final_hidden = _apply_layer_stack(
            layer_fn, packed_input, hiddens, params, num_layers, dropout_p, train
        )
        flat_hiddens = []
        for pair in final_hidden:
            flat_hiddens.extend(pair)
        hy = tp.stack(flat_hiddens, 0)
    else:

        def layer_fn(layer_input, hidden, param):
            return _packed_layer(
                layer_input,
                hidden,
                param,
                cell,
                pre_compute_input,
                batch_sizes_list=batch_sizes_list,
            )

        layer_input, final_hidden = _apply_layer_stack(
            layer_fn, packed_input,
        [hx.select(0, i) for i in range(hx.size(0))], params, num_layers,
        dropout_p, train
        )
        hy = tp.stack(final_hidden, 0)
    return layer_input.data, hy


def _lstm_impl(cell, packed_input, hx, cx, params, num_layers, dropout_p, train,
               bidirectional, is_cpu, batch_sizes_list=None):
    # into per-layer pairs, run the stack, and stack hy/cy back.
    layer_hx = [hx.select(0, i) for i in range(hx.size(0))]
    layer_cx = [cx.select(0, i) for i in range(cx.size(0))]
    total_layers = len(layer_hx)
    hiddens = [(layer_hx[i], layer_cx[i]) for i in range(total_layers)]

    if bidirectional:
        param_pairs = [(params[2 * i], params[2 * i + 1]) for i in range(num_layers)]
        hidden_pairs = [(hiddens[2 * i], hiddens[2 * i + 1]) for i in range(num_layers)]
        if isinstance(packed_input, PackedSequence):

            def layer_fn(layer_input, hidden, param):
                return _packed_bidirectional_layer(
                    layer_input,
                    hidden,
                    param,
                    cell,
                    is_cpu,
                    batch_sizes_list=batch_sizes_list,
                )

        else:

            def layer_fn(layer_input, hidden, param):
                return _full_bidirectional_layer(layer_input, hidden, param, cell, is_cpu)

        layer_input, final_hidden = _apply_layer_stack(
            layer_fn, packed_input, hidden_pairs, param_pairs, num_layers, dropout_p, train
        )
        # unpair the per-layer (fw, rev) pairs into the layer-major order the
        # module API uses
        hiddens = []
        for pair in final_hidden:
            hiddens.extend(pair)
    else:
        if isinstance(packed_input, PackedSequence):

            def layer_fn(layer_input, hidden, param):
                return _packed_layer(
                    layer_input,
                    hidden,
                    param,
                    cell,
                    is_cpu,
                    batch_sizes_list=batch_sizes_list,
                )

        else:

            def layer_fn(layer_input, hidden, param):
                return _full_layer(layer_input, hidden, param, cell, is_cpu)

        layer_input, hiddens = _apply_layer_stack(
            layer_fn, packed_input, hiddens, params, num_layers, dropout_p, train
        )

    hy = [hidden[0] for hidden in hiddens]
    cy = [hidden[1] for hidden in hiddens]
    return layer_input, tp.stack(hy, 0), tp.stack(cy, 0)


def _lstm(input, hx, flat_weights, has_biases, num_layers, dropout_p, train,
          bidirectional, batch_first):
    if len(hx) != 2:
        raise RuntimeError("lstm expects two hidden states")
    has_projections = hx[0].size(2) != hx[1].size(2)
    if (
        not has_projections
        and _is_eager_tensor(input)
        and (_LEN_DISPATCH_MODE is None or _LEN_DISPATCH_MODE() == 0)
    ):
        backend_runner = _NATIVE_LSTM_BACKENDS.get(input.device.type)
        if backend_runner is not None:
            res = backend_runner(
                input,
                hx,
                flat_weights,
                bool(has_biases),
                int(num_layers),
                float(dropout_p),
                bool(train),
                bool(bidirectional),
                bool(batch_first),
            )
            if res is not None:
                return res
    input, hx_cast, flat_weights = _autocast_rnn_tensors(input, hx, flat_weights)
    hx = (hx_cast[0], hx_cast[1])
    _check_attributes(input, flat_weights, hx)
    # if cells are of different size, that means projections are used
    traced = _maybe_trace_native_rnn(
        tp._C.lstm,
        input,
        [hx[0], hx[1]],
        flat_weights,
        has_biases,
        num_layers,
        dropout_p,
        train,
        bidirectional,
        batch_first,
        has_projections=has_projections,
        allow_cpu_lstm=True,
        num_outputs=3,
    )
    if traced is not None:
        return traced
    if _can_use_native_mps_lstm(
        input,
        hx,
        flat_weights,
        num_layers,
        batch_first,
        has_projections,
    ):
        return _run_native_mps_lstm(
            input,
            hx,
            flat_weights,
            has_biases,
            num_layers,
            float(dropout_p),
            bool(train),
            bool(bidirectional),
            bool(batch_first),
        )
    if _can_use_native_cpu_lstm(
        input,
        hx,
        flat_weights,
        has_biases,
        num_layers,
        dropout_p,
        train,
        batch_first,
        has_projections,
    ) or _can_use_native_cuda_rnn(
        input,
        hx,
        flat_weights,
        num_layers,
        dropout_p,
        train,
        batch_first,
        has_projections=has_projections,
    ):
        return tp.lstm(
            input,
            [hx[0], hx[1]],
            list(flat_weights),
            has_biases,
            num_layers,
            float(dropout_p),
            bool(train),
            bool(bidirectional),
            bool(batch_first),
        )
    input = input.transpose(0, 1) if batch_first else input
    params = _gather_params(flat_weights, has_biases, has_projections)
    output, hy, cy = _lstm_impl(
        _lstm_cell, input, hx[0], hx[1], params, num_layers, dropout_p, train,
        bidirectional, True,
    )
    if batch_first:
        output = output.transpose(0, 1)
    return output, hy, cy


def _lstm_packed(data, batch_sizes, hx, flat_weights, has_biases, num_layers,
                 dropout_p, train, bidirectional):
    if len(hx) != 2:
        raise RuntimeError("lstm expects two hidden states")
    data, hx_cast, flat_weights = _autocast_rnn_tensors(data, hx, flat_weights)
    hx = (hx_cast[0], hx_cast[1])
    packed_input = PackedSequence(data, batch_sizes)
    _check_attributes(data, flat_weights, hx)
    # if cells are of different size, that means projections are used
    has_projections = hx[0].size(2) != hx[1].size(2)
    params = _gather_params(flat_weights, has_biases, has_projections)
    batch_sizes_list = batch_sizes.tolist()
    output, hy, cy = _lstm_impl(
        _lstm_cell, packed_input, hx[0], hx[1], params, num_layers, dropout_p,
        train, bidirectional, True, batch_sizes_list=batch_sizes_list,
    )
    return output.data, hy, cy


def _any_autocast_enabled(device_type: str | None = None) -> bool:
    # enabled per device type.
    if device_type is not None:
        try:
            if tp.is_autocast_enabled(device_type):
                return True
        except Exception:
            pass
    if (
        tp.is_autocast_enabled("cpu")
        or tp.is_autocast_enabled("cuda")
        or tp.is_autocast_enabled("mps")
    ):
        return True
    try:
        acc = tp.accelerator.current_accelerator()
        if acc is not None and tp.is_autocast_enabled(acc.type):
            return True
    except Exception:
        pass
    return False


class RNNBase(Module):
    r"""Base class for RNN modules (RNN, LSTM, GRU).

    Implements aspects of RNNs shared by the RNN, LSTM, and GRU classes, such as module initialization
    and utility methods for parameter storage management.

    .. note::
        The forward method is not implemented by the RNNBase class.

    .. note::
        LSTM and GRU classes override some methods implemented by RNNBase.
    """

    __constants__ = [
        "mode",
        "input_size",
        "hidden_size",
        "num_layers",
        "bias",
        "batch_first",
        "dropout",
        "bidirectional",
        "proj_size",
    ]
    __jit_unused_properties__ = ["all_weights"]

    mode: str
    input_size: int
    hidden_size: int
    num_layers: int
    bias: bool
    batch_first: bool
    dropout: float
    bidirectional: bool
    proj_size: int

    def __init__(
        self,
        mode: str,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        proj_size: int = 0,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.mode = mode
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bias = bias
        self.batch_first = batch_first
        self.dropout = float(dropout)
        self.bidirectional = bidirectional
        self.proj_size = proj_size
        self._flat_weight_refs: list = []
        num_directions = 2 if bidirectional else 1

        if (
            not isinstance(dropout, numbers.Number)
            or not 0 <= dropout <= 1
            or isinstance(dropout, bool)
        ):
            raise ValueError(
                "dropout should be a number in range [0, 1] "
                "representing the probability of an element being "
                "zeroed"
            )
        if dropout > 0 and num_layers == 1:
            warnings.warn(
                "dropout option adds dropout after all but last "
                "recurrent layer, so non-zero dropout expects "
                f"num_layers greater than 1, but got dropout={dropout} and "
                f"num_layers={num_layers}",
                stacklevel=2,
            )

        if not isinstance(bias, bool):
            raise TypeError(f"bias should be of type bool, got: {type(bias).__name__}")
        if not isinstance(batch_first, bool):
            raise TypeError(
                f"batch_first should be of type bool, got: {type(batch_first).__name__}"
            )
        if not isinstance(input_size, int):
            raise TypeError(
                f"input_size should be of type int, got: {type(input_size).__name__}"
            )
        if input_size <= 0:
            raise ValueError("input_size must be greater than zero")
        if not isinstance(hidden_size, int):
            raise TypeError(
                f"hidden_size should be of type int, got: {type(hidden_size).__name__}"
            )
        if hidden_size <= 0:
            raise ValueError("hidden_size must be greater than zero")
        if num_layers <= 0:
            raise ValueError("num_layers must be greater than zero")
        if proj_size < 0:
            raise ValueError(
                "proj_size should be a positive integer or zero to disable projections"
            )
        if proj_size >= hidden_size:
            raise ValueError("proj_size has to be smaller than hidden_size")

        if mode == "LSTM":
            gate_size = 4 * hidden_size
        elif mode == "GRU":
            gate_size = 3 * hidden_size
        elif mode == "RNN_TANH":
            gate_size = hidden_size
        elif mode == "RNN_RELU":
            gate_size = hidden_size
        else:
            raise ValueError("Unrecognized RNN mode: " + mode)

        self._flat_weights_names = []
        self._all_weights = []
        for layer in range(num_layers):
            for direction in range(num_directions):
                real_hidden_size = proj_size if proj_size > 0 else hidden_size
                layer_input_size = (
                    input_size if layer == 0 else real_hidden_size * num_directions
                )

                w_ih = Parameter(
                    tp.empty((gate_size, layer_input_size), **factory_kwargs)
                )
                w_hh = Parameter(
                    tp.empty((gate_size, real_hidden_size), **factory_kwargs)
                )
                b_ih = Parameter(tp.empty(gate_size, **factory_kwargs))
                # Second bias vector included for CuDNN compatibility. Only one
                # bias vector is needed in standard definition.
                b_hh = Parameter(tp.empty(gate_size, **factory_kwargs))
                layer_params = ()
                if self.proj_size == 0:
                    if bias:
                        layer_params = (w_ih, w_hh, b_ih, b_hh)
                    else:
                        layer_params = (w_ih, w_hh)
                else:
                    w_hr = Parameter(
                        tp.empty((proj_size, hidden_size), **factory_kwargs)
                    )
                    if bias:
                        layer_params = (w_ih, w_hh, b_ih, b_hh, w_hr)
                    else:
                        layer_params = (w_ih, w_hh, w_hr)

                suffix = "_reverse" if direction == 1 else ""
                param_names = ["weight_ih_l{}{}", "weight_hh_l{}{}"]
                if bias:
                    param_names += ["bias_ih_l{}{}", "bias_hh_l{}{}"]
                if self.proj_size > 0:
                    param_names += ["weight_hr_l{}{}"]
                param_names = [x.format(layer, suffix) for x in param_names]

                for name, param in zip(param_names, layer_params):
                    setattr(self, name, param)
                self._flat_weights_names.extend(param_names)
                self._all_weights.append(param_names)

        self._init_flat_weights()

        self.reset_parameters()

    def _init_flat_weights(self) -> None:
        self._flat_weights = [
            getattr(self, wn) if hasattr(self, wn) else None
            for wn in self._flat_weights_names
        ]
        self._flat_weight_refs = [
            weakref.ref(w) if w is not None else None for w in self._flat_weights
        ]
        self.flatten_parameters()

    def __setattr__(self, attr, value) -> None:
        if hasattr(self, "_flat_weights_names") and attr in self._flat_weights_names:
            # keep self._flat_weights up to date if you do self.weight = ...
            idx = self._flat_weights_names.index(attr)
            self._flat_weights[idx] = value
        super().__setattr__(attr, value)

    def flatten_parameters(self) -> None:
        r"""Reset parameter data pointer so that they can use faster code paths.

        Right now, this works only if the module is on the GPU and cuDNN is enabled.
        Otherwise, it's a no-op.

        TensorPlay has no cuDNN-backed fused RNN, so this is always a no-op
        """
        # Short-circuits if _flat_weights is only partially instantiated
        if len(self._flat_weights) != len(self._flat_weights_names):
            return

        for w in self._flat_weights:
            if not isinstance(w, Tensor):
                return
        return

    def _apply(self, fn, recurse=True):
        self._flat_weight_refs = []
        ret = super()._apply(fn, recurse)

        # Resets _flat_weights
        # Note: be v. careful before removing this, as 3rd party device types
        # likely rely on this behavior to properly .to() modules like LSTM.
        self._init_flat_weights()

        return ret

    def reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.hidden_size) if self.hidden_size > 0 else 0
        for weight in self.parameters():
            init.uniform_(weight, -stdv, stdv)

    def check_input(self, input: Tensor, batch_sizes) -> None:
        if (
            input.dtype != self._flat_weights[0].dtype
            and not _any_autocast_enabled(getattr(getattr(input, "device", None), "type", None))
        ):
            raise ValueError(
                f"RNN input dtype ({input.dtype}) does not match weight dtype ({self._flat_weights[0].dtype}). "
                f"Convert input: input.to({self._flat_weights[0].dtype}), or convert model: model.to({input.dtype})"
            )
        expected_input_dim = 2 if batch_sizes is not None else 3
        if input.dim() != expected_input_dim:
            raise RuntimeError(
                f"input must have {expected_input_dim} dimensions, got {input.dim()}"
            )
        if self.input_size != input.size(-1):
            raise RuntimeError(
                f"input.size(-1) must be equal to input_size. Expected {self.input_size}, got {input.size(-1)}"
            )

    def get_expected_hidden_size(
        self, input: Tensor, batch_sizes
    ) -> tuple[int, int, int]:
        if batch_sizes is not None:
            mini_batch = int(batch_sizes[0].item())
        else:
            mini_batch = input.size(0) if self.batch_first else input.size(1)
        num_directions = 2 if self.bidirectional else 1
        if self.proj_size > 0:
            expected_hidden_size = (
                self.num_layers * num_directions,
                mini_batch,
                self.proj_size,
            )
        else:
            expected_hidden_size = (
                self.num_layers * num_directions,
                mini_batch,
                self.hidden_size,
            )
        return expected_hidden_size

    def get_expected_cell_size(
        self, input: Tensor, batch_sizes
    ) -> tuple[int, int, int]:
        if batch_sizes is not None:
            mini_batch = int(batch_sizes[0].item())
        else:
            mini_batch = input.size(0) if self.batch_first else input.size(1)
        num_directions = 2 if self.bidirectional else 1
        expected_cell_size = (
            self.num_layers * num_directions,
            mini_batch,
            self.hidden_size,
        )
        return expected_cell_size

    def check_hidden_size(
        self,
        hx: Tensor,
        expected_hidden_size: tuple[int, int, int],
        msg: str = "Expected hidden size {}, got {}",
    ) -> None:
        if tuple(hx.shape) != tuple(expected_hidden_size):
            raise RuntimeError(msg.format(expected_hidden_size, list(hx.shape)))

    def _weights_have_changed(self):
        # Returns True if the weight tensors have changed since the last forward pass.
        # This is the case when used with functional_call(), for example.
        weights_changed = False
        for ref, name in zip(self._flat_weight_refs, self._flat_weights_names):
            weight = getattr(self, name) if hasattr(self, name) else None
            if weight is not None and ref is not None and ref() is not weight:
                weights_changed = True
                break
        return weights_changed

    def check_forward_args(
        self, input: Tensor, hidden: Tensor, batch_sizes
    ) -> None:
        self.check_input(input, batch_sizes)
        expected_hidden_size = self.get_expected_hidden_size(input, batch_sizes)

        self.check_hidden_size(hidden, expected_hidden_size)

    def permute_hidden(self, hx: Tensor, permutation):
        if permutation is None:
            return hx
        return _apply_permutation(hx, permutation)

    def extra_repr(self) -> str:
        s = "{input_size}, {hidden_size}"
        if self.proj_size != 0:
            s += ", proj_size={proj_size}"
        if self.num_layers != 1:
            s += ", num_layers={num_layers}"
        if self.bias is not True:
            s += ", bias={bias}"
        if self.batch_first is not False:
            s += ", batch_first={batch_first}"
        if self.dropout != 0:
            s += ", dropout={dropout}"
        if self.bidirectional is not False:
            s += ", bidirectional={bidirectional}"
        return s.format(**self.__dict__)

    def _update_flat_weights(self) -> None:
        if self._weights_have_changed():
            self._init_flat_weights()

    def __getstate__(self):
        # If weights have been changed, update the _flat_weights in __getstate__ here.
        self._update_flat_weights()
        # Don't serialize the weight references.
        state = self.__dict__.copy()
        del state["_flat_weight_refs"]
        return state

    def __setstate__(self, d):
        super().__setstate__(d)
        if "all_weights" in d:
            self._all_weights = d["all_weights"]
        # don't have it, so to preserve compatibility we set proj_size here.
        if "proj_size" not in d:
            self.proj_size = 0

        if not isinstance(self._all_weights[0][0], str):
            num_layers = self.num_layers
            num_directions = 2 if self.bidirectional else 1
            self._flat_weights_names = []
            self._all_weights = []
            for layer in range(num_layers):
                for direction in range(num_directions):
                    suffix = "_reverse" if direction == 1 else ""
                    weights = [
                        "weight_ih_l{}{}",
                        "weight_hh_l{}{}",
                        "bias_ih_l{}{}",
                        "bias_hh_l{}{}",
                        "weight_hr_l{}{}",
                    ]
                    weights = [x.format(layer, suffix) for x in weights]
                    if self.bias:
                        if self.proj_size > 0:
                            self._all_weights += [weights]
                            self._flat_weights_names.extend(weights)
                        else:
                            self._all_weights += [weights[:4]]
                            self._flat_weights_names.extend(weights[:4])
                    else:
                        if self.proj_size > 0:
                            self._all_weights += [weights[:2]] + [weights[-1:]]
                            self._flat_weights_names.extend(
                                weights[:2] + [weights[-1:]]
                            )
                        else:
                            self._all_weights += [weights[:2]]
                            self._flat_weights_names.extend(weights[:2])
            self._flat_weights = [
                getattr(self, wn) if hasattr(self, wn) else None
                for wn in self._flat_weights_names
            ]

        self._flat_weight_refs = [
            weakref.ref(w) if w is not None else None for w in self._flat_weights
        ]

    @property
    def all_weights(self):
        return [
            [getattr(self, weight) for weight in weights]
            for weights in self._all_weights
        ]


class RNN(RNNBase):
    r"""__init__(input_size, hidden_size, num_layers=1, nonlinearity='tanh', bias=True,
    batch_first=False, dropout=0.0, bidirectional=False, device=None, dtype=None)

    Apply a multi-layer Elman RNN with :math:`\tanh` or :math:`\text{ReLU}`
    non-linearity to an input sequence. For each element in the input sequence,
    each layer computes the following function:

    .. math::
        h_t = \tanh(x_t W_{ih}^T + b_{ih} + h_{t-1}W_{hh}^T + b_{hh})

    where :math:`h_t` is the hidden state at time `t`, :math:`x_t` is
    the input at time `t`, and :math:`h_{(t-1)}` is the hidden state of the
    previous layer at time `t-1` or the initial hidden state at time `0`.
    If :attr:`nonlinearity` is ``'relu'``, then :math:`\text{ReLU}` is used instead of :math:`\tanh`.

    Args:
        input_size: The number of expected features in the input `x`
        hidden_size: The number of features in the hidden state `h`
        num_layers: Number of recurrent layers. E.g., setting ``num_layers=2``
            would mean stacking two RNNs together to form a `stacked RNN`,
            with the second RNN taking in outputs of the first RNN and
            computing the final results. Default: 1
        nonlinearity: The non-linearity to use. Can be either ``'tanh'`` or ``'relu'``. Default: ``'tanh'``
        bias: If ``False``, then the layer does not use bias weights `b_ih` and `b_hh`.
            Default: ``True``
        batch_first: If ``True``, then the input and output tensors are provided
            as `(batch, seq, feature)` instead of `(seq, batch, feature)`.
            Note that this does not apply to hidden or cell states. See the
            Inputs/Outputs sections below for details.  Default: ``False``
        dropout: If non-zero, introduces a `Dropout` layer on the outputs of each
            RNN layer except the last layer, with dropout probability equal to
            :attr:`dropout`. Default: 0
        bidirectional: If ``True``, becomes a bidirectional RNN. Default: ``False``

    Inputs: input, hx
        * **input**: tensor of shape :math:`(L, H_{in})` for unbatched input,
          :math:`(L, N, H_{in})` when ``batch_first=False`` or
          :math:`(N, L, H_{in})` when ``batch_first=True`` containing the features of
          the input sequence.  The input can also be a packed variable length sequence.
          See :func:`tensorplay.nn.utils.rnn.pack_padded_sequence` or
          :func:`tensorplay.nn.utils.rnn.pack_sequence` for details.
        * **hx**: tensor of shape :math:`(D * \text{num\_layers}, H_{out})` for unbatched input or
          :math:`(D * \text{num\_layers}, N, H_{out})` containing the initial hidden
          state for the input sequence batch. Defaults to zeros if not provided.

        where:

        .. math::
            \begin{aligned}
                N ={} & \text{batch size} \\
                L ={} & \text{sequence length} \\
                D ={} & 2 \text{ if bidirectional=True otherwise } 1 \\
                H_{in} ={} & \text{input\_size} \\
                H_{out} ={} & \text{hidden\_size}
            \end{aligned}

    Outputs: output, h_n
        * **output**: tensor of shape :math:`(L, D * H_{out})` for unbatched input,
          :math:`(L, N, D * H_{out})` when ``batch_first=False`` or
          :math:`(N, L, D * H_{out})` when ``batch_first=True`` containing the output features
          `(h_t)` from the last layer of the RNN, for each `t`. If a
          :class:`~tensorplay.nn.utils.rnn.PackedSequence` has been given as the input, the output
          will also be a packed sequence.
        * **h_n**: tensor of shape :math:`(D * \text{num\_layers}, H_{out})` for unbatched input or
          :math:`(D * \text{num\_layers}, N, H_{out})` containing the final hidden state
          for each element in the batch.

    Attributes:
        weight_ih_l[k]: the learnable input-hidden weights of the k-th layer,
            of shape `(hidden_size, input_size)` for `k = 0`. Otherwise, the shape is
            `(hidden_size, num_directions * hidden_size)`
        weight_hh_l[k]: the learnable hidden-hidden weights of the k-th layer,
            of shape `(hidden_size, hidden_size)`
        bias_ih_l[k]: the learnable input-hidden bias of the k-th layer,
            of shape `(hidden_size)`
        bias_hh_l[k]: the learnable hidden-hidden bias of the k-th layer,
            of shape `(hidden_size)`

    .. note::
        All the weights and biases are initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`
        where :math:`k = \frac{1}{\text{hidden\_size}}`

    .. note::
        For bidirectional RNNs, forward and backward are directions 0 and 1 respectively.
        Example of splitting the output layers when ``batch_first=False``:
        ``output.view(seq_len, batch, num_directions, hidden_size)``.

    .. note::
        ``batch_first`` argument is ignored for unbatched inputs.

    Examples::

        >>> rnn = tp.nn.RNN(10, 20, 2)
        >>> input = tp.randn(5, 3, 10)
        >>> h0 = tp.randn(2, 3, 20)
        >>> output, hn = rnn(input, h0)
    """

    def __init__(self, *args, **kwargs):
        if "proj_size" in kwargs:
            raise ValueError(
                "proj_size argument is only supported for LSTM, not RNN or GRU"
            )
        if len(args) > 3:
            self.nonlinearity = args[3]
            args = args[:3] + args[4:]
        else:
            self.nonlinearity = kwargs.pop("nonlinearity", "tanh")
        if self.nonlinearity == "tanh":
            mode = "RNN_TANH"
        elif self.nonlinearity == "relu":
            mode = "RNN_RELU"
        else:
            raise ValueError(
                f"Unknown nonlinearity '{self.nonlinearity}'. Select from 'tanh' or 'relu'."
            )
        super().__init__(mode, *args, **kwargs)

    def forward(self, input, hx=None):
        """
        Runs the forward pass.
        """
        self._update_flat_weights()

        num_directions = 2 if self.bidirectional else 1
        orig_input = input

        if isinstance(orig_input, PackedSequence):
            input, batch_sizes, sorted_indices, unsorted_indices = input
            max_batch_size = int(batch_sizes[0].item())
            if hx is None:
                hx = tp.zeros(
                    self.num_layers * num_directions,
                    max_batch_size,
                    self.hidden_size,
                    dtype=input.dtype,
                    device=input.device,
                )
            else:
                # Each batch of the hidden state should match the input sequence that
                # the user believes he/she is passing in.
                hx = self.permute_hidden(hx, sorted_indices)
        else:
            batch_sizes = None
            if input.dim() not in (2, 3):
                raise ValueError(
                    f"RNN: Expected input to be 2D or 3D, got {input.dim()}D tensor instead"
                )
            is_batched = input.dim() == 3
            batch_dim = 0 if self.batch_first else 1
            if not is_batched:
                input = input.unsqueeze(batch_dim)
                if hx is not None:
                    if hx.dim() != 2:
                        raise RuntimeError(
                            f"For unbatched 2-D input, hx should also be 2-D but got {hx.dim()}-D tensor"
                        )
                    hx = hx.unsqueeze(1)
            else:
                if hx is not None and hx.dim() != 3:
                    raise RuntimeError(
                        f"For batched 3-D input, hx should also be 3-D but got {hx.dim()}-D tensor"
                    )
            max_batch_size = input.size(0) if self.batch_first else input.size(1)
            sorted_indices = None
            unsorted_indices = None
            if hx is None:
                hx = tp.zeros(
                    self.num_layers * num_directions,
                    max_batch_size,
                    self.hidden_size,
                    dtype=input.dtype,
                    device=input.device,
                )
            else:
                # Each batch of the hidden state should match the input sequence that
                # the user believes he/she is passing in.
                hx = self.permute_hidden(hx, sorted_indices)

        if hx is None:
            raise AssertionError("hx must not be None")
        self.check_forward_args(input, hx, batch_sizes)
        if self.mode != "RNN_TANH" and self.mode != "RNN_RELU":
            raise AssertionError(f"mode must be RNN_TANH or RNN_RELU, got {self.mode}")
        cell = _rnn_tanh_cell if self.mode == "RNN_TANH" else _rnn_relu_cell
        if batch_sizes is None:
            result = _one_hidden_rnn(
                cell,
                input,
                hx,
                self._flat_weights,
                self.bias,
                self.num_layers,
                self.dropout,
                self.training,
                self.bidirectional,
                self.batch_first,
            )
        else:
            result = _one_hidden_rnn_packed(
                cell,
                input,
                batch_sizes,
                hx,
                self._flat_weights,
                self.bias,
                self.num_layers,
                self.dropout,
                self.training,
                self.bidirectional,
            )

        output = result[0]
        hidden = result[1]

        if isinstance(orig_input, PackedSequence):
            output_packed = PackedSequence(
                output,
                batch_sizes,
                sorted_indices,
                unsorted_indices,
            )
            return output_packed, self.permute_hidden(hidden, unsorted_indices)

        if not is_batched:
            output = output.squeeze(batch_dim)
            hidden = hidden.squeeze(1)

        return output, self.permute_hidden(hidden, unsorted_indices)


class LSTM(RNNBase):
    r"""__init__(input_size, hidden_size, num_layers=1, bias=True, batch_first=False,
    dropout=0.0, bidirectional=False, proj_size=0, device=None, dtype=None)

    Apply a multi-layer long short-term memory (LSTM) RNN to an input
    sequence. For each element in the input sequence, each layer computes the following
    function:

    .. math::
        \begin{array}{ll} \\
            i_t = \sigma(W_{ii} x_t + b_{ii} + W_{hi} h_{(t-1)} + b_{hi}) \\
            f_t = \sigma(W_{if} x_t + b_{if} + W_{hf} h_{(t-1)} + b_{hf}) \\
            g_t = \tanh(W_{ig} x_t + b_{ig} + W_{hg} h_{(t-1)} + b_{hg}) \\
            o_t = \sigma(W_{io} x_t + b_{io} + W_{ho} h_{(t-1)} + b_{ho}) \\
            c_t = f_t \odot c_{(t-1)} + i_t \odot g_t \\
            h_t = o_t \odot \tanh(c_t) \\
        \end{array}

    where :math:`h_t` is the hidden state at time `t`, :math:`c_t` is the cell
    state at time `t`, :math:`x_t` is the input at time `t`, :math:`h_{(t-1)}`
    is the hidden state of the layer at time `t-1` or the initial hidden
    state at time `0`, and :math:`i_t`,
    :math:`f_t`, :math:`g_t`, :math:`o_t` are the input, forget, cell,
    and output gates, respectively. :math:`\sigma` is the sigmoid function,
    and :math:`\odot` is the Hadamard product.

    In a multilayer LSTM, the input :math:`x^{(l)}_t` of the :math:`l`-th layer
    (:math`l >= 2`) is the hidden state :math:`h^{(l-1)}_t` of the previous layer multiplied by
    dropout :math:`\varphi^{(l-1)}_t` where each :math:`\varphi^{(l-1)}_t` is a Bernoulli random
    variable which is :math:`0` with probability :attr:`dropout`.

    If ``proj_size > 0`` is specified, LSTM with projections will be used. This changes
    the LSTM cell in the following way. First, the dimension of :math:`h_t` will be changed from
    ``hidden_size`` to ``proj_size`` (dimensions of :math:`W_{hi}` will be changed accordingly).
    Second, the output hidden state of each layer will be multiplied by a learnable projection
    matrix: :math:`h_t = W_{hr}h_t`. Note that as a consequence of this, the output
    of such LSTM will be of different shape as well. See Inputs/Outputs sections below for exact
    dimensions of all variables.

    Args:
        input_size: The number of expected features in the input `x`
        hidden_size: The number of features in the hidden state `h`
        num_layers: Number of recurrent layers. E.g., setting ``num_layers=2``
            would mean stacking two LSTMs together to form a `stacked LSTM`,
            with the second LSTM taking in outputs of the first LSTM and
            computing the final results. Default: 1
        bias: If ``False``, then the layer does not use bias weights `b_ih` and `b_hh`.
            Default: ``True``
        batch_first: If ``True``, then the input and output tensors are provided
            as `(batch, seq, feature)` instead of `(seq, batch, feature)`.
            Note that this does not apply to hidden or cell states. See the
            Inputs/Outputs sections below for details.  Default: ``False``
        dropout: If non-zero, introduces a `Dropout` layer on the outputs of each
            LSTM layer except the last layer, with dropout probability equal to
            :attr:`dropout`. Default: 0
        bidirectional: If ``True``, becomes a bidirectional LSTM. Default: ``False``
        proj_size: If ``> 0``, will use LSTM with projections of corresponding size. Default: 0

    Inputs: input, (h_0, c_0)
        * **input**: tensor of shape :math:`(L, H_{in})` for unbatched input,
          :math:`(L, N, H_{in})` when ``batch_first=False`` or
          :math:`(N, L, H_{in})` when ``batch_first=True`` containing the features of
          the input sequence.  The input can also be a packed variable length sequence.
          See :func:`tensorplay.nn.utils.rnn.pack_padded_sequence` for details.
        * **h_0**: tensor of shape :math:`(D * \text{num\_layers}, H_{out})` for unbatched input or
          :math:`(D * \text{num\_layers}, N, H_{out})` containing the
          initial hidden state for each element in the input sequence.
          Defaults to zeros if (h_0, c_0) is not provided.
        * **c_0**: tensor of shape :math:`(D * \text{num\_layers}, H_{cell})` for unbatched input or
          :math:`(D * \text{num\_layers}, N, H_{cell})` containing the
          initial cell state for each element in the input sequence.
          Defaults to zeros if (h_0, c_0) is not provided.

        where:

        .. math::
            \begin{aligned}
                N ={} & \text{batch size} \\
                L ={} & \text{sequence length} \\
                D ={} & 2 \text{ if bidirectional=True otherwise } 1 \\
                H_{in} ={} & \text{input\_size} \\
                H_{cell} ={} & \text{hidden\_size} \\
                H_{out} ={} & \text{proj\_size if } \text{proj\_size}>0 \text{ otherwise hidden\_size} \\
            \end{aligned}

    Outputs: output, (h_n, c_n)
        * **output**: tensor of shape :math:`(L, D * H_{out})` for unbatched input,
          :math:`(L, N, D * H_{out})` when ``batch_first=False`` or
          :math:`(N, L, D * H_{out})` when ``batch_first=True`` containing the output features
          `(h_t)` from the last layer of the LSTM, for each `t`. If a
          :class:`~tensorplay.nn.utils.rnn.PackedSequence` has been given as the input, the output
          will also be a packed sequence.
        * **h_n**: tensor of shape :math:`(D * \text{num\_layers}, H_{out})` for unbatched input or
          :math:`(D * \text{num\_layers}, N, H_{out})` containing the
          final hidden state for each element in the sequence.
        * **c_n**: tensor of shape :math:`(D * \text{num\_layers}, H_{cell})` for unbatched input or
          :math:`(D * \text{num\_layers}, N, H_{cell})` containing the
          final cell state for each element in the sequence.

    Attributes:
        weight_ih_l[k]: the learnable input-hidden weights of the k-th layer
            :math:`(W_{ii}|W_{if}|W_{ig}|W_{io})`, of shape
            `(4*hidden_size, input_size)` for `k = 0`. Otherwise, the shape is
            `(4*hidden_size, num_directions * hidden_size)`. If ``proj_size > 0``
            was specified, the shape will be `(4*hidden_size, num_directions * proj_size)`.
        weight_hh_l[k]: the learnable hidden-hidden weights of the k-th layer
            :math:`(W_{hi}|W_{hf}|W_{hg}|W_{ho})`, of shape
            `(4*hidden_size, hidden_size)`. If ``proj_size > 0`` was specified,
            the shape will be `(4*hidden_size, proj_size)`.
        bias_ih_l[k]: the learnable input-hidden bias of the k-th layer
            :math:`(b_{ii}|b_{if}|b_{ig}|b_{io})`, of shape `(4*hidden_size)`
        bias_hh_l[k]: the learnable hidden-hidden bias of the k-th layer
            :math:`(b_{hi}|b_{hf}|b_{hg}|b_{ho})`, of shape `(4*hidden_size)`
        weight_hr_l[k]: the learnable projection weights of the k-th layer
            :math:`W_{hr}`, of shape `(proj_size, hidden_size)`. Only present
            when ``proj_size > 0`` was specified.

    .. note::
        All the weights and biases are initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`
        where :math:`k = \frac{1}{\text{hidden\_size}}`

    .. note::
        For bidirectional LSTMs, forward and backward are directions 0 and 1 respectively.
        Example of splitting the output layers when ``batch_first=False``:
        ``output.view(seq_len, batch, num_directions, hidden_size)``.

    .. note::
        ``batch_first`` argument is ignored for unbatched inputs.

    .. note::
        For unbatched input, the ``h_n`` and ``c_n`` are tensors of shape `(num_layers * num_directions, H_out)`
        and `(num_layers * num_directions, H_cell)` respectively.

    Examples::

        >>> rnn = tp.nn.LSTM(10, 20, 2)
        >>> input = tp.randn(5, 3, 10)
        >>> h0 = tp.randn(2, 3, 20)
        >>> c0 = tp.randn(2, 3, 20)
        >>> output, (hn, cn) = rnn(input, (h0, c0))
    """

    def __init__(self, *args, **kwargs):
        super().__init__("LSTM", *args, **kwargs)

    def forward(self, input, hx=None):
        """
        Runs the forward pass.
        """
        self._update_flat_weights()

        orig_input = input
        batch_sizes = None
        num_directions = 2 if self.bidirectional else 1
        real_hidden_size = self.proj_size if self.proj_size > 0 else self.hidden_size
        if isinstance(orig_input, PackedSequence):
            input, batch_sizes, sorted_indices, unsorted_indices = input
            max_batch_size = int(batch_sizes[0].item())
            if hx is None:
                h_zeros = tp.zeros(
                    self.num_layers * num_directions,
                    max_batch_size,
                    real_hidden_size,
                    dtype=input.dtype,
                    device=input.device,
                )
                c_zeros = tp.zeros(
                    self.num_layers * num_directions,
                    max_batch_size,
                    self.hidden_size,
                    dtype=input.dtype,
                    device=input.device,
                )
                hx = (h_zeros, c_zeros)
            else:
                # Each batch of the hidden state should match the input sequence that
                # the user believes he/she is passing in.
                hx = self.permute_hidden(hx, sorted_indices)
        else:
            if input.dim() not in (2, 3):
                raise ValueError(
                    f"LSTM: Expected input to be 2D or 3D, got {input.dim()}D instead"
                )
            is_batched = input.dim() == 3
            batch_dim = 0 if self.batch_first else 1
            if not is_batched:
                input = input.unsqueeze(batch_dim)
            max_batch_size = input.size(0) if self.batch_first else input.size(1)
            sorted_indices = None
            unsorted_indices = None
            if hx is None:
                h_zeros = tp.zeros(
                    self.num_layers * num_directions,
                    max_batch_size,
                    real_hidden_size,
                    dtype=input.dtype,
                    device=input.device,
                )
                c_zeros = tp.zeros(
                    self.num_layers * num_directions,
                    max_batch_size,
                    self.hidden_size,
                    dtype=input.dtype,
                    device=input.device,
                )
                hx = (h_zeros, c_zeros)
                self.check_forward_args(input, hx, batch_sizes)
            else:
                if is_batched:
                    if hx[0].dim() != 3 or hx[1].dim() != 3:
                        msg = (
                            "For batched 3-D input, hx and cx should "
                            f"also be 3-D but got ({hx[0].dim()}-D, {hx[1].dim()}-D) tensors"
                        )
                        raise RuntimeError(msg)
                else:
                    if hx[0].dim() != 2 or hx[1].dim() != 2:
                        msg = (
                            "For unbatched 2-D input, hx and cx should "
                            f"also be 2-D but got ({hx[0].dim()}-D, {hx[1].dim()}-D) tensors"
                        )
                        raise RuntimeError(msg)
                    hx = (hx[0].unsqueeze(1), hx[1].unsqueeze(1))
                # Each batch of the hidden state should match the input sequence that
                # the user believes he/she is passing in.
                self.check_forward_args(input, hx, batch_sizes)
                hx = self.permute_hidden(hx, sorted_indices)

        if batch_sizes is None:
            result = _lstm(
                input,
                hx,
                self._flat_weights,
                self.bias,
                self.num_layers,
                self.dropout,
                self.training,
                self.bidirectional,
                self.batch_first,
            )
        else:
            result = _lstm_packed(
                input,
                batch_sizes,
                hx,
                self._flat_weights,
                self.bias,
                self.num_layers,
                self.dropout,
                self.training,
                self.bidirectional,
            )
        output = result[0]
        hidden = result[1:]
        if isinstance(orig_input, PackedSequence):
            output_packed = PackedSequence(
                output,
                batch_sizes,
                sorted_indices,
                unsorted_indices,
            )
            return output_packed, self.permute_hidden(hidden, unsorted_indices)
        else:
            if not is_batched:
                output = output.squeeze(batch_dim)
                hidden = (hidden[0].squeeze(1), hidden[1].squeeze(1))
            return output, self.permute_hidden(hidden, unsorted_indices)

    def check_forward_args(
        self,
        input: Tensor,
        hidden: tuple,
        batch_sizes,
    ) -> None:
        self.check_input(input, batch_sizes)
        self.check_hidden_size(
            hidden[0],
            self.get_expected_hidden_size(input, batch_sizes),
            "Expected hidden[0] size {}, got {}",
        )
        self.check_hidden_size(
            hidden[1],
            self.get_expected_cell_size(input, batch_sizes),
            "Expected hidden[1] size {}, got {}",
        )

    def permute_hidden(
        self, hx, permutation
    ):
        if permutation is None:
            return hx
        return _apply_permutation(hx[0], permutation), _apply_permutation(
            hx[1], permutation
        )


class GRU(RNNBase):
    r"""__init__(input_size, hidden_size, num_layers=1, bias=True, batch_first=False,
    dropout=0.0, bidirectional=False, device=None, dtype=None)

    Apply a multi-layer gated recurrent unit (GRU) RNN to an input sequence.
    For each element in the input sequence, each layer computes the following
    function:

    .. math::
        \begin{array}{ll} \\
            r_t = \sigma(W_{ir} x_t + b_{ir} + W_{hr} h_{(t-1)} + b_{hr}) \\
            z_t = \sigma(W_{iz} x_t + b_{iz} + W_{hz} h_{(t-1)} + b_{hz}) \\
            n_t = \tanh(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{(t-1)} + b_{hn})) \\
            h_t = (1 - z_t) \odot n_t + z_t \odot h_{(t-1)} \\
        \end{array}

    where :math:`h_t` is the hidden state at time `t`, :math:`x_t` is the input
    at time `t`, :math:`h_{(t-1)}` is the hidden state of the layer at time `t-1`
    or the initial hidden state at time 0, and :math:`r_t`,
    :math:`z_t`, :math:`n_t` are the reset, update, and new gates, respectively.
    :math:`\sigma` is the sigmoid function, and :math:`\odot` is the Hadamard product.

    Args:
        input_size: The number of expected features in the input `x`
        hidden_size: The number of features in the hidden state `h`
        num_layers: Number of recurrent layers. E.g., setting ``num_layers=2``
            would mean stacking two GRUs together to form a `stacked GRU`,
            with the second GRU taking in outputs of the first GRU and
            computing the final results. Default: 1
        bias: If ``False``, then the layer does not use bias weights `b_ih` and `b_hh`.
            Default: ``True``
        batch_first: If ``True``, then the input and output tensors are provided
            as `(batch, seq, feature)` instead of `(seq, batch, feature)`.
            Note that this does not apply to hidden or cell states. See the
            Inputs/Outputs sections below for details.  Default: ``False``
        dropout: If non-zero, introduces a `Dropout` layer on the outputs of each
            GRU layer except the last layer, with dropout probability equal to
            :attr:`dropout`. Default: 0
        bidirectional: If ``True``, becomes a bidirectional GRU. Default: ``False``

    Inputs: input, h_0
        * **input**: tensor of shape :math:`(L, H_{in})` for unbatched input,
          :math:`(L, N, H_{in})` when ``batch_first=False`` or
          :math:`(N, L, H_{in})` when ``batch_first=True`` containing the features of
          the input sequence.  The input can also be a packed variable length sequence.
          See :func:`tensorplay.nn.utils.rnn.pack_padded_sequence` for details.
        * **h_0**: tensor of shape :math:`(D * \text{num\_layers}, H_{out})` for unbatched input or
          :math:`(D * \text{num\_layers}, N, H_{out})` containing the initial hidden
          state for each element in the input sequence. Defaults to zeros if not provided.

        where:

        .. math::
            \begin{aligned}
                N ={} & \text{batch size} \\
                L ={} & \text{sequence length} \\
                D ={} & 2 \text{ if bidirectional=True otherwise } 1 \\
                H_{in} ={} & \text{input\_size} \\
                H_{out} ={} & \text{hidden\_size}
            \end{aligned}

    Outputs: output, h_n
        * **output**: tensor of shape :math:`(L, D * H_{out})` for unbatched input,
          :math:`(L, N, D * H_{out})` when ``batch_first=False`` or
          :math:`(N, L, D * H_{out})` when ``batch_first=True`` containing the output features
          `(h_t)` from the last layer of the GRU, for each `t`. If a
          :class:`~tensorplay.nn.utils.rnn.PackedSequence` has been given as the input, the output
          will also be a packed sequence.
        * **h_n**: tensor of shape :math:`(D * \text{num\_layers}, H_{out})` for unbatched input or
          :math:`(D * \text{num\_layers}, N, H_{out})` containing the final hidden state
          for each element in the batch.

    Attributes:
        weight_ih_l[k]: the learnable input-hidden weights of the k-th layer
            :math:`(W_{ir}|W_{iz}|W_{in})`, of shape
            `(3*hidden_size, input_size)` for `k = 0`. Otherwise, the shape is
            `(3*hidden_size, num_directions * hidden_size)`
        weight_hh_l[k]: the learnable hidden-hidden weights of the k-th layer
            :math:`(W_{hr}|W_{hz}|W_{hn})`, of shape
            `(3*hidden_size, hidden_size)`
        bias_ih_l[k]: the learnable input-hidden bias of the k-th layer
            :math:`(b_{ir}|b_{iz}|b_{in})`, of shape `(3*hidden_size)`
        bias_hh_l[k]: the learnable hidden-hidden bias of the k-th layer
            :math:`(b_{hr}|b_{hz}|b_{hn})`, of shape `(3*hidden_size)`

    .. note::
        All the weights and biases are initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`
        where :math:`k = \frac{1}{\text{hidden\_size}}`

    .. note::
        For bidirectional GRUs, forward and backward are directions 0 and 1 respectively.
        Example of splitting the output layers when ``batch_first=False``:
        ``output.view(seq_len, batch, num_directions, hidden_size)``.

    .. note::
        ``batch_first`` argument is ignored for unbatched inputs.

    Examples::

        >>> rnn = tp.nn.GRU(10, 20, 2)
        >>> input = tp.randn(5, 3, 10)
        >>> h0 = tp.randn(2, 3, 20)
        >>> output, hn = rnn(input, h0)
    """

    def __init__(self, *args, **kwargs):
        if "proj_size" in kwargs:
            raise ValueError(
                "proj_size argument is only supported for LSTM, not RNN or GRU"
            )
        super().__init__("GRU", *args, **kwargs)

    def forward(self, input, hx=None):
        """
        Runs the forward pass.
        """
        self._update_flat_weights()

        orig_input = input
        batch_sizes = None
        num_directions = 2 if self.bidirectional else 1
        if isinstance(orig_input, PackedSequence):
            input, batch_sizes, sorted_indices, unsorted_indices = input
            max_batch_size = int(batch_sizes[0].item())
            if hx is None:
                hx = tp.zeros(
                    self.num_layers * num_directions,
                    max_batch_size,
                    self.hidden_size,
                    dtype=input.dtype,
                    device=input.device,
                )
            else:
                # Each batch of the hidden state should match the input sequence that
                # the user believes he/she is passing in.
                hx = self.permute_hidden(hx, sorted_indices)
        else:
            if input.dim() not in (2, 3):
                raise ValueError(
                    f"GRU: Expected input to be 2D or 3D, got {input.dim()}D instead"
                )
            is_batched = input.dim() == 3
            batch_dim = 0 if self.batch_first else 1
            if not is_batched:
                input = input.unsqueeze(batch_dim)
                if hx is not None:
                    if hx.dim() != 2:
                        raise RuntimeError(
                            f"For unbatched 2-D input, hx should also be 2-D but got {hx.dim()}-D tensor"
                        )
                    hx = hx.unsqueeze(1)
            else:
                if hx is not None and hx.dim() != 3:
                    raise RuntimeError(
                        f"For batched 3-D input, hx should also be 3-D but got {hx.dim()}-D tensor"
                    )
            max_batch_size = input.size(0) if self.batch_first else input.size(1)
            sorted_indices = None
            unsorted_indices = None
            if hx is None:
                hx = tp.zeros(
                    self.num_layers * num_directions,
                    max_batch_size,
                    self.hidden_size,
                    dtype=input.dtype,
                    device=input.device,
                )
            else:
                # Each batch of the hidden state should match the input sequence that
                # the user believes he/she is passing in.
                hx = self.permute_hidden(hx, sorted_indices)

        self.check_forward_args(input, hx, batch_sizes)
        if self.mode != "GRU":
            raise AssertionError(f"mode must be GRU, got {self.mode}")

        if batch_sizes is None:
            result = _one_hidden_rnn(
                _gru_cell,
                input,
                hx,
                self._flat_weights,
                self.bias,
                self.num_layers,
                self.dropout,
                self.training,
                self.bidirectional,
                self.batch_first,
            )
        else:
            result = _one_hidden_rnn_packed(
                _gru_cell,
                input,
                batch_sizes,
                hx,
                self._flat_weights,
                self.bias,
                self.num_layers,
                self.dropout,
                self.training,
                self.bidirectional,
            )
        output = result[0]
        hidden = result[1]
        if isinstance(orig_input, PackedSequence):
            output_packed = PackedSequence(
                output,
                batch_sizes,
                sorted_indices,
                unsorted_indices,
            )
            return output_packed, self.permute_hidden(hidden, unsorted_indices)
        else:
            if not is_batched:
                output = output.squeeze(batch_dim)
                hidden = hidden.squeeze(1)
            return output, self.permute_hidden(hidden, unsorted_indices)


class RNNCellBase(Module):
    __constants__ = ["input_size", "hidden_size", "bias"]

    input_size: int
    hidden_size: int
    bias: bool
    weight_ih: Tensor
    weight_hh: Tensor
    # WARNING: bias_ih and bias_hh purposely not defined here.

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool,
        num_chunks: int,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias
        self.weight_ih = Parameter(
            tp.empty((num_chunks * hidden_size, input_size), **factory_kwargs)
        )
        self.weight_hh = Parameter(
            tp.empty((num_chunks * hidden_size, hidden_size), **factory_kwargs)
        )
        if bias:
            self.bias_ih = Parameter(
                tp.empty(num_chunks * hidden_size, **factory_kwargs)
            )
            self.bias_hh = Parameter(
                tp.empty(num_chunks * hidden_size, **factory_kwargs)
            )
        else:
            self.register_parameter("bias_ih", None)
            self.register_parameter("bias_hh", None)

        self.reset_parameters()

    def extra_repr(self) -> str:
        s = "{input_size}, {hidden_size}"
        if "bias" in self.__dict__ and self.bias is not True:
            s += ", bias={bias}"
        if "nonlinearity" in self.__dict__ and self.nonlinearity != "tanh":
            s += ", nonlinearity={nonlinearity}"
        return s.format(**self.__dict__)

    def reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.hidden_size) if self.hidden_size > 0 else 0
        for weight in self.parameters():
            init.uniform_(weight, -stdv, stdv)


class RNNCell(RNNCellBase):
    r"""An Elman RNN cell with tanh or ReLU non-linearity.

    .. math::

        h' = \tanh(W_{ih} x + b_{ih}  +  W_{hh} h + b_{hh})

    If :attr:`nonlinearity` is `'relu'`, then ReLU is used in place of tanh.

    Args:
        input_size: The number of expected features in the input `x`
        hidden_size: The number of features in the hidden state `h`
        bias: If ``False``, then the layer does not use bias weights `b_ih` and `b_hh`.
            Default: ``True``
        nonlinearity: The non-linearity to use. Can be either ``'tanh'`` or ``'relu'``. Default: ``'tanh'``

    Inputs: input, hidden
        - **input**: tensor containing input features
        - **hidden**: tensor containing the initial hidden state
          Defaults to zero if not provided.

    Outputs: h'
        - **h'** of shape `(batch, hidden_size)`: tensor containing the next hidden state
          for each element in the batch

    Shape:
        - input: :math:`(N, H_{in})` or :math:`(H_{in})` tensor containing input features where
          :math:`H_{in}` = `input_size`.
        - hidden: :math:`(N, H_{out})` or :math:`(H_{out})` tensor containing the initial hidden
          state where :math:`H_{out}` = `hidden_size`. Defaults to zero if not provided.
        - output: :math:`(N, H_{out})` or :math:`(H_{out})` tensor containing the next hidden state.

    Attributes:
        weight_ih: the learnable input-hidden weights, of shape
            `(hidden_size, input_size)`
        weight_hh: the learnable hidden-hidden weights, of shape
            `(hidden_size, hidden_size)`
        bias_ih: the learnable input-hidden bias, of shape `(hidden_size)`
        bias_hh: the learnable hidden-hidden bias, of shape `(hidden_size)`

    .. note::
        All the weights and biases are initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`
        where :math:`k = \frac{1}{\text{hidden\_size}}`

    Examples::

        >>> rnn = tp.nn.RNNCell(10, 20)
        >>> input = tp.randn(6, 3, 10)
        >>> hx = tp.randn(3, 20)
        >>> output = []
        >>> for i in range(6):
        ...     hx = rnn(input[i], hx)
        ...     output.append(hx)
    """

    __constants__ = ["input_size", "hidden_size", "bias", "nonlinearity"]
    nonlinearity: str

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        nonlinearity: str = "tanh",
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(input_size, hidden_size, bias, num_chunks=1, **factory_kwargs)
        self.nonlinearity = nonlinearity

    def forward(self, input: Tensor, hx: Tensor | None = None) -> Tensor:
        if input.dim() not in (1, 2):
            raise ValueError(
                f"RNNCell: Expected input to be 1D or 2D, got {input.dim()}D instead"
            )
        if hx is not None and hx.dim() not in (1, 2):
            raise ValueError(
                f"RNNCell: Expected hidden to be 1D or 2D, got {hx.dim()}D instead"
            )
        is_batched = input.dim() == 2
        if not is_batched:
            input = input.unsqueeze(0)

        if hx is None:
            hx = tp.zeros(
                input.size(0), self.hidden_size, dtype=input.dtype, device=input.device
            )
        else:
            hx = hx.unsqueeze(0) if not is_batched else hx

        input, [hx], params = _autocast_rnn_tensors(
            input, [hx], (self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh, None)
        )
        if self.nonlinearity == "tanh":
            ret = _rnn_tanh_cell(input, hx, params)
        elif self.nonlinearity == "relu":
            ret = _rnn_relu_cell(input, hx, params)
        else:
            raise RuntimeError(f"Unknown nonlinearity: {self.nonlinearity}")

        if not is_batched:
            ret = ret.squeeze(0)

        return ret


class LSTMCell(RNNCellBase):
    r"""A long short-term memory (LSTM) cell.

    .. math::

        \begin{array}{ll}
        i = \sigma(W_{ii} x + b_{ii} + W_{hi} h + b_{hi}) \\
        f = \sigma(W_{if} x + b_{if} + W_{hf} h + b_{hf}) \\
        g = \tanh(W_{ig} x + b_{ig} + W_{hg} h + b_{hg}) \\
        o = \sigma(W_{io} x + b_{io} + W_{ho} h + b_{ho}) \\
        c' = f \odot c + i \odot g \\
        h' = o \odot \tanh(c') \\
        \end{array}

    where :math:`\sigma` is the sigmoid function, and :math:`\odot` is the Hadamard product.

    Args:
        input_size: The number of expected features in the input `x`
        hidden_size: The number of features in the hidden state `h`
        bias: If ``False``, then the layer does not use bias weights `b_ih` and
            `b_hh`. Default: ``True``

    Inputs: input, (h_0, c_0)
        - **input** of shape `(batch, input_size)` or `(input_size)`: tensor containing input features
        - **h_0** of shape `(batch, hidden_size)` or `(hidden_size)`: tensor containing the initial hidden state
        - **c_0** of shape `(batch, hidden_size)` or `(hidden_size)`: tensor containing the initial cell state

          If `(h_0, c_0)` is not provided, both **h_0** and **c_0** default to zero.

    Outputs: (h_1, c_1)
        - **h_1** of shape `(batch, hidden_size)` or `(hidden_size)`: tensor containing the next hidden state
        - **c_1** of shape `(batch, hidden_size)` or `(hidden_size)`: tensor containing the next cell state

    Attributes:
        weight_ih: the learnable input-hidden weights, of shape
            `(4*hidden_size, input_size)`
        weight_hh: the learnable hidden-hidden weights, of shape
            `(4*hidden_size, hidden_size)`
        bias_ih: the learnable input-hidden bias, of shape `(4*hidden_size)`
        bias_hh: the learnable hidden-hidden bias, of shape `(4*hidden_size)`

    .. note::
        All the weights and biases are initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`
        where :math:`k = \frac{1}{\text{hidden\_size}}`

    Examples::

        >>> rnn = tp.nn.LSTMCell(10, 20)  # (input_size, hidden_size)
        >>> input = tp.randn(2, 3, 10)  # (time_steps, batch, input_size)
        >>> hx = tp.randn(3, 20)  # (batch, hidden_size)
        >>> cx = tp.randn(3, 20)
        >>> output = []
        >>> for i in range(input.size()[0]):
        ...     hx, cx = rnn(input[i], (hx, cx))
        ...     output.append(hx)
        >>> output = tp.stack(output, dim=0)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(input_size, hidden_size, bias, num_chunks=4, **factory_kwargs)

    def forward(self, input: Tensor, hx=None):
        if input.dim() not in (1, 2):
            raise ValueError(
                f"LSTMCell: Expected input to be 1D or 2D, got {input.dim()}D instead"
            )
        if hx is not None:
            for idx, value in enumerate(hx):
                if value.dim() not in (1, 2):
                    raise ValueError(
                        f"LSTMCell: Expected hx[{idx}] to be 1D or 2D, got {value.dim()}D instead"
                    )
        is_batched = input.dim() == 2
        if not is_batched:
            input = input.unsqueeze(0)

        if hx is None:
            zeros = tp.zeros(
                input.size(0), self.hidden_size, dtype=input.dtype, device=input.device
            )
            hx = (zeros, zeros)
        else:
            hx = (hx[0].unsqueeze(0), hx[1].unsqueeze(0)) if not is_batched else hx

        input, hx_cast, params = _autocast_rnn_tensors(
            input, hx, (self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh, None)
        )
        hx = (hx_cast[0], hx_cast[1])
        ret = _lstm_cell(input, hx, params)

        if not is_batched:
            ret = (ret[0].squeeze(0), ret[1].squeeze(0))
        return ret


class GRUCell(RNNCellBase):
    r"""A gated recurrent unit (GRU) cell.

    .. math::

        \begin{array}{ll}
        r = \sigma(W_{ir} x + b_{ir} + W_{hr} h + b_{hr}) \\
        z = \sigma(W_{iz} x + b_{iz} + W_{hz} h + b_{hz}) \\
        n = \tanh(W_{in} x + b_{in} + r \odot (W_{hn} h + b_{hn})) \\
        h' = (1 - z) \odot n + z \odot h
        \end{array}

    where :math:`\sigma` is the sigmoid function, and :math:`\odot` is the Hadamard product.

    Args:
        input_size: The number of expected features in the input `x`
        hidden_size: The number of features in the hidden state `h`
        bias: If ``False``, then the layer does not use bias weights `b_ih` and
            `b_hh`. Default: ``True``

    Inputs: input, hidden
        - **input** : tensor containing input features
        - **hidden** : tensor containing the initial hidden
          state for each element in the batch.
          Defaults to zero if not provided.

    Outputs: h'
        - **h'** : tensor containing the next hidden state
          for each element in the batch

    Shape:
        - input: :math:`(N, H_{in})` or :math:`(H_{in})` tensor containing input features where
          :math:`H_{in}` = `input_size`.
        - hidden: :math:`(N, H_{out})` or :math:`(H_{out})` tensor containing the initial hidden
          state where :math:`H_{out}` = `hidden_size`. Defaults to zero if not provided.
        - output: :math:`(N, H_{out})` or :math:`(H_{out})` tensor containing the next hidden state.

    Attributes:
        weight_ih: the learnable input-hidden weights, of shape
            `(3*hidden_size, input_size)`
        weight_hh: the learnable hidden-hidden weights, of shape
            `(3*hidden_size, hidden_size)`
        bias_ih: the learnable input-hidden bias, of shape `(3*hidden_size)`
        bias_hh: the learnable hidden-hidden bias, of shape `(3*hidden_size)`

    .. note::
        All the weights and biases are initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`
        where :math:`k = \frac{1}{\text{hidden\_size}}`

    Examples::

        >>> rnn = tp.nn.GRUCell(10, 20)
        >>> input = tp.randn(6, 3, 10)
        >>> hx = tp.randn(3, 20)
        >>> output = []
        >>> for i in range(6):
        ...     hx = rnn(input[i], hx)
        ...     output.append(hx)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__(input_size, hidden_size, bias, num_chunks=3, **factory_kwargs)

    def forward(self, input: Tensor, hx: Tensor | None = None) -> Tensor:
        if input.dim() not in (1, 2):
            raise ValueError(
                f"GRUCell: Expected input to be 1D or 2D, got {input.dim()}D instead"
            )
        if hx is not None and hx.dim() not in (1, 2):
            raise ValueError(
                f"GRUCell: Expected hidden to be 1D or 2D, got {hx.dim()}D instead"
            )
        is_batched = input.dim() == 2
        if not is_batched:
            input = input.unsqueeze(0)

        if hx is None:
            hx = tp.zeros(
                input.size(0), self.hidden_size, dtype=input.dtype, device=input.device
            )
        else:
            hx = hx.unsqueeze(0) if not is_batched else hx

        input, [hx], params = _autocast_rnn_tensors(
            input, [hx], (self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh, None)
        )
        ret = _gru_cell(input, hx, params)

        if not is_batched:
            ret = ret.squeeze(0)

        return ret
