"""The operator database (``op_db``) for the op-parameterized suite.

Each entry is an :class:`~tensorplay.testing._internal.opinfo.core.OpInfo`
pairing a tensorplay operator with its supported dtypes, sample-input
generator, and optional NumPy reference.

Core elementwise and reduction definitions live in
:mod:`tensorplay.testing._internal.opinfo.definitions`; this module combines
them with modern linear algebra, neural-network, spectral, special-function,
and view/indexing operator entries under the canonical ``op_db`` export.
"""

from __future__ import annotations

import math
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.testing._internal.opinfo import (
    OpInfo,
    SampleInput,
    get_binary_opinfo_list,
    get_opinfo_list,
    get_reduction_opinfo_list,
    get_unary_opinfo_list,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import scipy.special as _scipy_special
except ImportError:
    _scipy_special = None

__all__ = [
    "op_db",
    "extended_op_db",
    "unary_ufuncs",
    "binary_ufuncs",
    "reductions",
]

_FLOAT_DT = (tp.float32, tp.float64)
_FLOAT_HALF_DT = (tp.float32, tp.float64, tp.float16, tp.bfloat16)
_SDPA_DT = (tp.float32, tp.float16, tp.bfloat16)
_COMPLEX_DT = (tp.complex64, tp.complex128)
_FLOAT_AND_COMPLEX_DT = (tp.float32, tp.float64, tp.complex64, tp.complex128)


# ---------------------------------------------------------------------------
# Deterministic tensor constructors
# ---------------------------------------------------------------------------


def _make_tensor(
    shape: tuple[int, ...],
    device: str,
    dtype: Any,
    low: float = -1.5,
    high: float = 1.5,
    requires_grad: bool = False,
    seed: int = 0,
) -> tp.Tensor:
    """Create a deterministic tensor in ``[low, high)`` with clean values."""
    numel = 1
    for s in shape:
        numel *= s
    if numel == 0:
        t = tp.empty(shape, device=device, dtype=dtype)
    elif dtype in (tp.complex64, tp.complex128):
        idx = tp.arange(numel, device="cpu", dtype=tp.float64)
        u_r = ((idx * 0.6180339887498949 + seed * 0.3141592653589793) % 1.0)
        u_i = ((idx * 0.7548776662466927 + (seed + 7) * 0.2718281828459045) % 1.0)
        real = (low + (high - low) * u_r).reshape(shape)
        imag = (low + (high - low) * u_i).reshape(shape)
        t = tp.complex(real, imag).to(device=device, dtype=dtype)
    elif dtype == tp.bool:
        idx = tp.arange(numel, device="cpu", dtype=tp.int64)
        t = (((idx + seed) % 2) == 0).reshape(shape).to(device=device)
    else:
        idx = tp.arange(numel, device="cpu", dtype=tp.float64)
        u = (idx * 0.6180339887498949 + seed * 0.3141592653589793) % 1.0
        vals = (low + (high - low) * u).reshape(shape)
        t = vals.to(device=device, dtype=dtype)
    t = t.detach()
    if requires_grad and (tp.is_floating_point(t) or t.is_complex()):
        t.requires_grad_(True)
    return t


def _make_distinct_dyadic(
    shape: tuple[int, ...],
    device: str,
    dtype: Any,
    requires_grad: bool = False,
    seed: int = 0,
) -> tp.Tensor:
    """Create a tensor with distinct exact dyadic values (no ties even in bf16)."""
    numel = 1
    for s in shape:
        numel *= s
    # Deterministic permutation using a coprime stride.
    perm = [((i * 7 + seed * 3 + 2) % numel) for i in range(numel)]
    vals = [(p - numel / 2.0 + 0.5) * 0.25 for p in perm]
    t = tp.tensor(vals, device="cpu", dtype=tp.float64).reshape(shape).to(
        device=device, dtype=dtype
    ).detach()
    if requires_grad and tp.is_floating_point(t):
        t.requires_grad_(True)
    return t


def _make_invertible_matrix(
    shape: tuple[int, ...],
    device: str,
    dtype: Any,
    requires_grad: bool = False,
    seed: int = 0,
) -> tp.Tensor:
    """Create a well-conditioned diagonally dominant matrix (or batch)."""
    m, n = shape[-2], shape[-1]
    base = _make_tensor(shape, "cpu", tp.float64, -0.35, 0.35, seed=seed)
    k = min(m, n)
    eye = tp.zeros((m, n), dtype=tp.float64)
    for i in range(k):
        eye[i, i] = 2.0 + 0.3 * i
    mat = (base + eye).to(device=device, dtype=dtype).detach()
    if requires_grad and tp.is_floating_point(mat):
        mat.requires_grad_(True)
    return mat


def _make_spd_matrix(
    shape: tuple[int, ...],
    device: str,
    dtype: Any,
    requires_grad: bool = False,
    seed: int = 0,
) -> tp.Tensor:
    """Create a well-conditioned symmetric positive-definite matrix (or batch)."""
    n = shape[-1]
    a = _make_tensor(shape, "cpu", tp.float64, -0.4, 0.4, seed=seed)
    ata = tp.matmul(a, a.transpose(-2, -1))
    diag = tp.zeros((n, n), dtype=tp.float64)
    for i in range(n):
        diag[i, i] = 2.5 + 0.4 * i
    mat = (ata + diag).to(device=device, dtype=dtype).detach()
    if requires_grad and tp.is_floating_point(mat):
        mat.requires_grad_(True)
    return mat


# ---------------------------------------------------------------------------
# Pure NumPy / math reference implementations
# ---------------------------------------------------------------------------


def _digamma_scalar(x: float) -> float:
    result = 0.0
    while x < 10.0:
        result -= 1.0 / x
        x += 1.0
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    result += (
        math.log(x)
        - 0.5 * inv_x
        - inv_x2
        * (
            1.0 / 12.0
            - inv_x2
            * (
                1.0 / 120.0
                - inv_x2
                * (
                    1.0 / 252.0
                    - inv_x2 * (1.0 / 240.0 - inv_x2 * (1.0 / 132.0))
                )
            )
        )
    )
    return result


def _erfinv_scalar(x: float) -> float:
    if x == 0.0:
        return 0.0
    y = x * math.sqrt(math.pi) * 0.5
    c = 2.0 / math.sqrt(math.pi)
    for _ in range(8):
        err = math.erf(y) - x
        deriv = c * math.exp(-y * y)
        step = err / deriv
        y -= step
        if abs(step) <= 1e-15:
            break
    return y


def _ref_linalg_norm(x, ord=None, dim=None, keepdim=False):
    x64 = x.astype(np.float64)
    axis = dim
    if axis is None and ord is None and x64.ndim > 2:
        return np.linalg.norm(x64.reshape(-1), keepdims=keepdim)
    return np.linalg.norm(x64, ord=ord, axis=axis, keepdims=keepdim)


def _ref_linalg_inv(a):
    return np.linalg.inv(a.astype(np.float64))


def _ref_linalg_cholesky(a, upper=False):
    l_mat = np.linalg.cholesky(a.astype(np.float64))
    if upper:
        return np.swapaxes(l_mat, -2, -1)
    return l_mat


def _ref_linalg_solve(a, b, left=True):
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    if not left:
        res = np.linalg.solve(np.swapaxes(a64, -2, -1), np.swapaxes(b64, -2, -1))
        return np.swapaxes(res, -2, -1)
    if b64.ndim == a64.ndim - 1:
        return np.linalg.solve(a64, b64[..., None])[..., 0]
    return np.linalg.solve(a64, b64)


def _ref_linalg_det(a):
    return np.linalg.det(a.astype(np.float64))


def _ref_linalg_slogdet(a):
    res = np.linalg.slogdet(a.astype(np.float64))
    return (np.asarray(res.sign), np.asarray(res.logabsdet))


def _ref_linalg_pinv(a):
    return np.linalg.pinv(a.astype(np.float64))


def _ref_gelu(x, approximate="none"):
    x64 = x.astype(np.float64)
    if approximate == "tanh":
        k = math.sqrt(2.0 / math.pi)
        return 0.5 * x64 * (1.0 + np.tanh(k * (x64 + 0.044715 * (x64 ** 3))))
    erf_vec = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * x64 * (1.0 + erf_vec(x64 / math.sqrt(2.0)))


def _ref_silu(x):
    x64 = x.astype(np.float64)
    return x64 / (1.0 + np.exp(-x64))


def _ref_mish(x):
    x64 = x.astype(np.float64)
    softplus = np.log1p(np.exp(-np.abs(x64))) + np.maximum(x64, 0.0)
    return x64 * np.tanh(softplus)


def _ref_rms_norm(x, normalized_shape, weight=None, eps=None):
    x64 = x.astype(np.float64)
    norm_dims = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    axes = tuple(range(x64.ndim - len(norm_dims), x64.ndim))
    eps_val = float(np.finfo(x.dtype).eps) if eps is None else float(eps)
    mean_sq = np.mean(x64 * x64, axis=axes, keepdims=True)
    out = x64 / np.sqrt(mean_sq + eps_val)
    if weight is not None:
        out = out * weight.astype(np.float64)
    return out


def _ref_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    x64 = x.astype(np.float64)
    norm_dims = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    axes = tuple(range(x64.ndim - len(norm_dims), x64.ndim))
    mean = np.mean(x64, axis=axes, keepdims=True)
    var = np.mean((x64 - mean) ** 2, axis=axes, keepdims=True)
    out = (x64 - mean) / np.sqrt(var + float(eps))
    if weight is not None:
        out = out * weight.astype(np.float64)
    if bias is not None:
        out = out + bias.astype(np.float64)
    return out


def _ref_softmax(x, dim=-1):
    x64 = x.astype(np.float64)
    shifted = x64 - np.max(x64, axis=dim, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=dim, keepdims=True)


def _ref_log_softmax(x, dim=-1):
    x64 = x.astype(np.float64)
    shifted = x64 - np.max(x64, axis=dim, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
    return shifted - lse


def _ref_sdpa(
    q,
    k,
    v,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    if enable_gqa and q64.ndim >= 3 and q64.shape[-3] != k64.shape[-3]:
        repeat = q64.shape[-3] // k64.shape[-3]
        k64 = np.repeat(k64, repeat, axis=-3)
        v64 = np.repeat(v64, repeat, axis=-3)
    scale_factor = (1.0 / math.sqrt(q64.shape[-1])) if scale is None else float(scale)
    scores = np.matmul(q64, np.swapaxes(k64, -2, -1)) * scale_factor
    l_len, s_len = q64.shape[-2], k64.shape[-2]
    if is_causal:
        causal_mask = np.triu(np.ones((l_len, s_len), dtype=bool), k=1)
        scores = np.where(causal_mask, -np.inf, scores)
    if attn_mask is not None:
        if attn_mask.dtype == np.bool_:
            scores = np.where(attn_mask, scores, -np.inf)
        else:
            scores = scores + attn_mask.astype(np.float64)
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v64)


def _ref_conv1d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    st = stride[0] if isinstance(stride, (tuple, list)) else stride
    pad = padding[0] if isinstance(padding, (tuple, list)) else padding
    dil = dilation[0] if isinstance(dilation, (tuple, list)) else dilation
    if pad > 0:
        x64 = np.pad(x64, ((0, 0), (0, 0), (pad, pad)), mode="constant")
    n, c_in, l_in = x64.shape
    c_out, c_per_g, k_len = w64.shape
    l_out = (l_in - dil * (k_len - 1) - 1) // st + 1
    out = np.zeros((n, c_out, l_out), dtype=np.float64)
    out_per_g = c_out // groups
    for g in range(groups):
        x_g = x64[:, g * c_per_g:(g + 1) * c_per_g, :]
        w_g = w64[g * out_per_g:(g + 1) * out_per_g]
        for o_i in range(l_out):
            start = o_i * st
            patch = x_g[:, :, start:start + dil * k_len:dil]
            out[:, g * out_per_g:(g + 1) * out_per_g, o_i] = np.tensordot(
                patch, w_g, axes=([1, 2], [1, 2])
            )
    if bias is not None:
        out = out + bias.astype(np.float64)[None, :, None]
    return out


def _ref_conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    x64 = x.astype(np.float64)
    w64 = weight.astype(np.float64)
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    dh, dw = (dilation, dilation) if isinstance(dilation, int) else dilation
    if ph > 0 or pw > 0:
        x64 = np.pad(x64, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    n, _, h_in, w_in = x64.shape
    c_out, c_per_g, kh, kw = w64.shape
    h_out = (h_in - dh * (kh - 1) - 1) // sh + 1
    w_out = (w_in - dw * (kw - 1) - 1) // sw + 1
    out = np.zeros((n, c_out, h_out, w_out), dtype=np.float64)
    out_per_g = c_out // groups
    for g in range(groups):
        x_g = x64[:, g * c_per_g:(g + 1) * c_per_g, :, :]
        w_g = w64[g * out_per_g:(g + 1) * out_per_g]
        for oh in range(h_out):
            hs = oh * sh
            for ow in range(w_out):
                ws = ow * sw
                patch = x_g[:, :, hs:hs + dh * kh:dh, ws:ws + dw * kw:dw]
                out[:, g * out_per_g:(g + 1) * out_per_g, oh, ow] = np.tensordot(
                    patch, w_g, axes=([1, 2, 3], [1, 2, 3])
                )
    if bias is not None:
        out = out + bias.astype(np.float64)[None, :, None, None]
    return out


def _ref_linear(x, weight, bias=None):
    out = np.matmul(x.astype(np.float64), weight.astype(np.float64).T)
    if bias is not None:
        out = out + bias.astype(np.float64)
    return out


def _ref_embedding(indices, weight):
    return weight[indices]


def _ref_elu(x, alpha=1.0):
    x64 = x.astype(np.float64)
    return np.where(x64 > 0.0, x64, float(alpha) * np.expm1(x64))


def _ref_leaky_relu(x, negative_slope=0.01):
    x64 = x.astype(np.float64)
    return np.where(x64 >= 0.0, x64, x64 * float(negative_slope))


def _ref_softplus(x, beta=1.0, threshold=20.0):
    x64 = x.astype(np.float64)
    bx = x64 * float(beta)
    return np.where(bx > float(threshold), x64, np.log1p(np.exp(np.minimum(bx, float(threshold)))) / float(beta))


def _ref_fft(x, n=None, dim=-1, norm=None):
    return np.fft.fft(x, n=n, axis=dim, norm=norm)


def _ref_ifft(x, n=None, dim=-1, norm=None):
    return np.fft.ifft(x, n=n, axis=dim, norm=norm)


def _ref_rfft(x, n=None, dim=-1, norm=None):
    return np.fft.rfft(x, n=n, axis=dim, norm=norm)


def _ref_irfft(x, n=None, dim=-1, norm=None):
    return np.fft.irfft(x, n=n, axis=dim, norm=norm)


def _ref_special_erf(x):
    return np.vectorize(math.erf, otypes=[np.float64])(x.astype(np.float64))


def _ref_special_erfc(x):
    return np.vectorize(math.erfc, otypes=[np.float64])(x.astype(np.float64))


def _ref_special_digamma(x):
    x64 = x.astype(np.float64)
    if _scipy_special is not None:
        return _scipy_special.digamma(x64)
    return np.vectorize(_digamma_scalar, otypes=[np.float64])(x64)


def _ref_special_gammaln(x):
    return np.vectorize(math.lgamma, otypes=[np.float64])(x.astype(np.float64))


def _ref_special_erfinv(x):
    x64 = x.astype(np.float64)
    if _scipy_special is not None:
        return _scipy_special.erfinv(x64)
    return np.vectorize(_erfinv_scalar, otypes=[np.float64])(x64)


def _ref_transpose(x, dim0, dim1):
    return np.swapaxes(x, dim0, dim1)


def _ref_permute(x, dims):
    return np.transpose(x, dims)


def _ref_reshape(x, shape):
    return np.reshape(x, shape)


def _ref_gather(x, dim, index):
    return np.take_along_axis(x, index, axis=dim)


def _ref_scatter(x, dim, index, src):
    out = x.copy()
    np.put_along_axis(out, index, src, axis=dim)
    return out


def _ref_index_select(x, dim, index):
    return np.take(x, index, axis=dim)


def _ref_topk(x, k, dim=-1, largest=True, sorted=True):
    axis = dim if dim >= 0 else x.ndim + dim
    order = np.argsort(-x if largest else x, axis=axis, kind="stable")
    slc = [slice(None)] * x.ndim
    slc[axis] = slice(0, k)
    indices = order[tuple(slc)].astype(np.int64)
    values = np.take_along_axis(x, indices, axis=axis)
    return (values, indices)


def _ref_sort(x, dim=-1, descending=False):
    axis = dim if dim >= 0 else x.ndim + dim
    indices = np.argsort(-x if descending else x, axis=axis, kind="stable").astype(np.int64)
    values = np.take_along_axis(x, indices, axis=axis)
    return (values, indices)


def _ref_cumsum(x, dim=0):
    return np.cumsum(x.astype(np.float64), axis=dim)


def _ref_cumprod(x, dim=0):
    return np.cumprod(x.astype(np.float64), axis=dim)


def _ref_einsum(eq, *operands):
    return np.einsum(eq, *(op.astype(np.float64) for op in operands))


def _ref_where(cond, x, y):
    return np.where(cond, x, y)


def _ref_masked_fill(x, mask, value):
    return np.where(mask, value, x)


def _ref_matmul(a, b):
    return np.matmul(a.astype(np.float64), b.astype(np.float64))


def _ref_clamp(x, min=None, max=None):
    return np.clip(x, a_min=min, a_max=max)


def _ref_flip(x, dims):
    return np.flip(x, axis=tuple(dims))


def _ref_tril(x, diagonal=0):
    return np.tril(x, k=diagonal)


def _ref_triu(x, diagonal=0):
    return np.triu(x, k=diagonal)


# ---------------------------------------------------------------------------
# Sample input generators
# ---------------------------------------------------------------------------


def _sample_inputs_linalg_norm(op_info, device, dtype, requires_grad):
    # Distinct non-zero values keep L1/L2/inf derivatives well-defined.
    v = _make_distinct_dyadic((6,), device, dtype, requires_grad, seed=1)
    # Shift slightly away from exact zero so subgradients are unique.
    v_nz = (v.detach() + 0.125).requires_grad_(requires_grad) if requires_grad else (v + 0.125)
    yield SampleInput(v_nz, name="1d_default")
    yield SampleInput(
        _make_tensor((6,), device, dtype, 0.4, 2.0, requires_grad, seed=2),
        kwargs={"ord": 1},
        name="1d_ord1",
    )
    yield SampleInput(
        _make_tensor((6,), device, dtype, 0.4, 2.0, requires_grad, seed=3),
        kwargs={"ord": 2},
        name="1d_ord2",
    )
    yield SampleInput(
        _make_tensor((3, 4), device, dtype, 0.3, 1.8, requires_grad, seed=4),
        kwargs={"dim": 1, "keepdim": True},
        name="2d_dim1_keepdim",
    )
    yield SampleInput(
        _make_tensor((2, 3, 4), device, dtype, 0.3, 1.8, requires_grad, seed=5),
        kwargs={"dim": -1},
        name="3d_dim_neg1",
    )
    if dtype in _FLOAT_DT:
        yield SampleInput(
            _make_tensor((3, 4), device, dtype, 0.3, 1.8, requires_grad, seed=6),
            kwargs={"ord": "fro"},
            name="2d_fro",
        )


def _sample_inputs_linalg_square_inv(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_invertible_matrix((3, 3), device, dtype, requires_grad, seed=1), name="3x3")
    yield SampleInput(_make_invertible_matrix((4, 4), device, dtype, requires_grad, seed=2), name="4x4")
    yield SampleInput(_make_invertible_matrix((2, 3, 3), device, dtype, requires_grad, seed=3), name="batched")


def _sample_inputs_linalg_svd(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_invertible_matrix((3, 3), device, dtype, requires_grad, seed=1), name="square")
    yield SampleInput(
        _make_invertible_matrix((4, 3), device, dtype, requires_grad, seed=2),
        kwargs={"full_matrices": False},
        name="tall_reduced",
    )
    yield SampleInput(
        _make_invertible_matrix((3, 4), device, dtype, requires_grad, seed=3),
        kwargs={"full_matrices": True},
        name="wide_full",
    )
    yield SampleInput(
        _make_invertible_matrix((2, 3, 3), device, dtype, requires_grad, seed=4),
        kwargs={"full_matrices": False},
        name="batched",
    )


def _sample_inputs_linalg_qr(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_invertible_matrix((3, 3), device, dtype, requires_grad, seed=1), name="square")
    yield SampleInput(
        _make_invertible_matrix((4, 3), device, dtype, requires_grad, seed=2),
        kwargs={"mode": "reduced"},
        name="tall_reduced",
    )
    yield SampleInput(
        _make_invertible_matrix((3, 4), device, dtype, requires_grad, seed=3),
        kwargs={"mode": "complete"},
        name="wide_complete",
    )
    yield SampleInput(
        _make_invertible_matrix((2, 3, 3), device, dtype, requires_grad, seed=4),
        name="batched",
    )


def _sample_inputs_linalg_cholesky(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_spd_matrix((3, 3), device, dtype, requires_grad, seed=1), name="lower_3x3")
    yield SampleInput(
        _make_spd_matrix((4, 4), device, dtype, requires_grad, seed=2),
        kwargs={"upper": True},
        name="upper_4x4",
    )
    yield SampleInput(_make_spd_matrix((2, 3, 3), device, dtype, requires_grad, seed=3), name="batched")


def _sample_inputs_linalg_solve(op_info, device, dtype, requires_grad):
    yield SampleInput(
        _make_invertible_matrix((3, 3), device, dtype, requires_grad, seed=1),
        args=(_make_tensor((3, 2), device, dtype, -1.0, 1.0, requires_grad, seed=2),),
        name="2d_rhs",
    )
    yield SampleInput(
        _make_invertible_matrix((3, 3), device, dtype, requires_grad, seed=3),
        args=(_make_tensor((3,), device, dtype, -1.0, 1.0, requires_grad, seed=4),),
        name="1d_rhs",
    )
    yield SampleInput(
        _make_invertible_matrix((2, 3, 3), device, dtype, requires_grad, seed=5),
        args=(_make_tensor((2, 3, 2), device, dtype, -1.0, 1.0, requires_grad, seed=6),),
        name="batched",
    )


def _sample_inputs_linalg_pinv(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_invertible_matrix((3, 3), device, dtype, requires_grad, seed=1), name="square")
    yield SampleInput(_make_invertible_matrix((4, 3), device, dtype, requires_grad, seed=2), name="tall")
    yield SampleInput(_make_invertible_matrix((3, 4), device, dtype, requires_grad, seed=3), name="wide")
    yield SampleInput(_make_invertible_matrix((2, 3, 3), device, dtype, requires_grad, seed=4), name="batched")


def _sample_inputs_linalg_eigh(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_spd_matrix((3, 3), device, dtype, requires_grad, seed=1), name="lower_3x3")
    yield SampleInput(
        _make_spd_matrix((4, 4), device, dtype, requires_grad, seed=2),
        kwargs={"UPLO": "U"},
        name="upper_4x4",
    )
    yield SampleInput(_make_spd_matrix((2, 3, 3), device, dtype, requires_grad, seed=3), name="batched")


def _sample_inputs_activation(op_info, device, dtype, requires_grad):
    low, high = op_info.domain if op_info.domain is not None else (-2.0, 2.0)
    yield SampleInput(_make_tensor((8,), device, dtype, low, high, requires_grad, seed=1), name="1d")
    yield SampleInput(_make_tensor((3, 4), device, dtype, low, high, requires_grad, seed=2), name="2d")
    base = _make_tensor((4, 3), device, dtype, low, high, requires_grad, seed=3)
    yield SampleInput(base.transpose(0, 1), name="noncontiguous")


def _sample_inputs_gelu(op_info, device, dtype, requires_grad):
    yield from _sample_inputs_activation(op_info, device, dtype, requires_grad)
    yield SampleInput(
        _make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=4),
        kwargs={"approximate": "tanh"},
        name="tanh_approx",
    )


def _sample_inputs_elu(op_info, device, dtype, requires_grad):
    # Values away from 0 keep the derivative smooth for finite-difference checks.
    x = tp.tensor([-1.75, -0.75, 0.5, 1.5], device=device, dtype=dtype).detach()
    if requires_grad:
        x.requires_grad_(True)
    yield SampleInput(x, name="default")
    x2 = tp.tensor([[-1.5, 0.75], [-0.5, 1.25]], device=device, dtype=dtype).detach()
    if requires_grad:
        x2.requires_grad_(True)
    yield SampleInput(x2, kwargs={"alpha": 0.5}, name="alpha_0_5")


def _sample_inputs_leaky_relu(op_info, device, dtype, requires_grad):
    x = tp.tensor([-1.75, -0.75, 0.5, 1.5], device=device, dtype=dtype).detach()
    if requires_grad:
        x.requires_grad_(True)
    yield SampleInput(x, name="default")
    x2 = tp.tensor([[-1.5, 0.75], [-0.5, 1.25]], device=device, dtype=dtype).detach()
    if requires_grad:
        x2.requires_grad_(True)
    yield SampleInput(x2, kwargs={"negative_slope": 0.2}, name="slope_0_2")


def _sample_inputs_softplus(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=1), name="default")
    yield SampleInput(
        _make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=2),
        kwargs={"beta": 2.0},
        name="beta_2",
    )


def _sample_inputs_rms_norm(op_info, device, dtype, requires_grad):
    yield SampleInput(
        _make_tensor((2, 4), device, dtype, -1.5, 1.5, requires_grad, seed=1),
        args=((4,), _make_tensor((4,), device, dtype, 0.5, 1.5, requires_grad, seed=2)),
        kwargs={"eps": 1e-5},
        name="2d_weighted",
    )
    yield SampleInput(
        _make_tensor((2, 3, 4), device, dtype, -1.5, 1.5, requires_grad, seed=3),
        args=((3, 4), _make_tensor((3, 4), device, dtype, 0.5, 1.5, requires_grad, seed=4)),
        kwargs={"eps": 1e-4},
        name="3d_multidim",
    )
    yield SampleInput(
        _make_tensor((2, 4), device, dtype, -1.5, 1.5, requires_grad, seed=5),
        args=((4,),),
        kwargs={"eps": 1e-5},
        name="no_weight",
    )


def _sample_inputs_layer_norm(op_info, device, dtype, requires_grad):
    yield SampleInput(
        _make_tensor((2, 4), device, dtype, -1.5, 1.5, requires_grad, seed=1),
        args=(
            (4,),
            _make_tensor((4,), device, dtype, 0.5, 1.5, requires_grad, seed=2),
            _make_tensor((4,), device, dtype, -0.5, 0.5, requires_grad, seed=3),
        ),
        kwargs={"eps": 1e-5},
        name="2d_affine",
    )
    yield SampleInput(
        _make_tensor((2, 3, 4), device, dtype, -1.5, 1.5, requires_grad, seed=4),
        args=(
            (3, 4),
            _make_tensor((3, 4), device, dtype, 0.5, 1.5, requires_grad, seed=5),
            _make_tensor((3, 4), device, dtype, -0.5, 0.5, requires_grad, seed=6),
        ),
        kwargs={"eps": 1e-3},
        name="3d_multidim",
    )
    yield SampleInput(
        _make_tensor((2, 4), device, dtype, -1.5, 1.5, requires_grad, seed=7),
        args=((4,),),
        name="no_affine",
    )


def _sample_inputs_softmax(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((6,), device, dtype, -1.5, 1.5, requires_grad, seed=1), kwargs={"dim": 0}, name="1d")
    yield SampleInput(_make_tensor((3, 4), device, dtype, -1.5, 1.5, requires_grad, seed=2), kwargs={"dim": -1}, name="2d_last")
    yield SampleInput(_make_tensor((3, 4), device, dtype, -1.5, 1.5, requires_grad, seed=3), kwargs={"dim": 0}, name="2d_first")
    yield SampleInput(_make_tensor((2, 3, 4), device, dtype, -1.5, 1.5, requires_grad, seed=4), kwargs={"dim": 1}, name="3d_mid")


def _sample_inputs_sdpa(op_info, device, dtype, requires_grad):
    q = _make_tensor((2, 2, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=1)
    k = _make_tensor((2, 2, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=2)
    v = _make_tensor((2, 2, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=3)
    yield SampleInput(q, args=(k, v), name="basic")

    qc = _make_tensor((2, 2, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=4)
    kc = _make_tensor((2, 2, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=5)
    vc = _make_tensor((2, 2, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=6)
    yield SampleInput(qc, args=(kc, vc), kwargs={"is_causal": True}, name="causal")

    qm = _make_tensor((2, 2, 4, 6), device, dtype, -0.8, 0.8, requires_grad, seed=7)
    km = _make_tensor((2, 2, 5, 6), device, dtype, -0.8, 0.8, requires_grad, seed=8)
    vm = _make_tensor((2, 2, 5, 6), device, dtype, -0.8, 0.8, requires_grad, seed=9)
    mask = _make_tensor((4, 5), device, dtype, -0.5, 0.5, False, seed=10)
    yield SampleInput(qm, args=(km, vm), kwargs={"attn_mask": mask}, name="additive_mask")

    qg = _make_tensor((2, 4, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=11)
    kg = _make_tensor((2, 2, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=12)
    vg = _make_tensor((2, 2, 4, 8), device, dtype, -0.8, 0.8, requires_grad, seed=13)
    yield SampleInput(qg, args=(kg, vg), kwargs={"enable_gqa": True}, name="gqa")


def _sample_inputs_conv1d(op_info, device, dtype, requires_grad):
    yield SampleInput(
        _make_tensor((2, 3, 6), device, dtype, -1.0, 1.0, requires_grad, seed=1),
        args=(
            _make_tensor((4, 3, 3), device, dtype, -0.5, 0.5, requires_grad, seed=2),
            _make_tensor((4,), device, dtype, -0.5, 0.5, requires_grad, seed=3),
        ),
        name="basic",
    )
    yield SampleInput(
        _make_tensor((2, 4, 7), device, dtype, -1.0, 1.0, requires_grad, seed=4),
        args=(
            _make_tensor((4, 2, 3), device, dtype, -0.5, 0.5, requires_grad, seed=5),
        ),
        kwargs={"stride": 2, "padding": 1, "groups": 2},
        name="strided_padded_grouped",
    )


def _sample_inputs_conv2d(op_info, device, dtype, requires_grad):
    yield SampleInput(
        _make_tensor((1, 2, 5, 5), device, dtype, -1.0, 1.0, requires_grad, seed=1),
        args=(
            _make_tensor((3, 2, 3, 3), device, dtype, -0.4, 0.4, requires_grad, seed=2),
            _make_tensor((3,), device, dtype, -0.4, 0.4, requires_grad, seed=3),
        ),
        name="basic",
    )
    yield SampleInput(
        _make_tensor((1, 4, 5, 5), device, dtype, -1.0, 1.0, requires_grad, seed=4),
        args=(
            _make_tensor((4, 2, 3, 3), device, dtype, -0.4, 0.4, requires_grad, seed=5),
        ),
        kwargs={"stride": 2, "padding": 1, "groups": 2},
        name="strided_padded_grouped",
    )


def _sample_inputs_linear(op_info, device, dtype, requires_grad):
    yield SampleInput(
        _make_tensor((3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=1),
        args=(
            _make_tensor((5, 4), device, dtype, -0.5, 0.5, requires_grad, seed=2),
            _make_tensor((5,), device, dtype, -0.5, 0.5, requires_grad, seed=3),
        ),
        name="2d_bias",
    )
    yield SampleInput(
        _make_tensor((2, 3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=4),
        args=(
            _make_tensor((5, 4), device, dtype, -0.5, 0.5, requires_grad, seed=5),
        ),
        name="3d_no_bias",
    )


def _sample_inputs_embedding(op_info, device, dtype, requires_grad):
    idx1 = tp.tensor([0, 3, 1, 3], device=device, dtype=tp.int64)
    w1 = _make_tensor((6, 4), device, dtype, -1.5, 1.5, requires_grad, seed=1)
    yield SampleInput(idx1, args=(w1,), name="1d_indices")

    idx2 = tp.tensor([[1, 4, 0], [2, 5, 1]], device=device, dtype=tp.int64)
    w2 = _make_tensor((6, 5), device, dtype, -1.5, 1.5, requires_grad, seed=2)
    yield SampleInput(idx2, args=(w2,), name="2d_indices")


def _sample_inputs_fft(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((8,), device, dtype, -1.0, 1.0, requires_grad, seed=1), name="1d")
    yield SampleInput(
        _make_tensor((3, 8), device, dtype, -1.0, 1.0, requires_grad, seed=2),
        kwargs={"dim": -1},
        name="2d_last",
    )
    yield SampleInput(
        _make_tensor((4, 6), device, dtype, -1.0, 1.0, requires_grad, seed=3),
        kwargs={"dim": 0, "norm": "ortho"},
        name="2d_dim0_ortho",
    )


def _sample_inputs_irfft(op_info, device, dtype, requires_grad):
    # Hermitian-symmetric inputs derived from real signals yield exact real irfft.
    real_dtype = tp.float32 if dtype == tp.complex64 else tp.float64
    s1 = tp.fft.rfft(_make_tensor((8,), device, real_dtype, -1.0, 1.0, False, seed=1)).to(dtype).detach()
    if requires_grad:
        s1.requires_grad_(True)
    yield SampleInput(s1, name="1d_even")

    s2 = tp.fft.rfft(_make_tensor((3, 8), device, real_dtype, -1.0, 1.0, False, seed=2), dim=-1).to(dtype).detach()
    if requires_grad:
        s2.requires_grad_(True)
    yield SampleInput(s2, kwargs={"n": 8, "dim": -1, "norm": "ortho"}, name="2d_ortho")


def _sample_inputs_special_unary(op_info, device, dtype, requires_grad):
    low, high = op_info.domain if op_info.domain is not None else (-2.0, 2.0)
    yield SampleInput(_make_tensor((8,), device, dtype, low, high, requires_grad, seed=1), name="1d")
    yield SampleInput(_make_tensor((3, 4), device, dtype, low, high, requires_grad, seed=2), name="2d")
    base = _make_tensor((4, 3), device, dtype, low, high, requires_grad, seed=3)
    yield SampleInput(base.transpose(0, 1), name="noncontiguous")
    yield SampleInput(_make_tensor((), device, dtype, low, high, requires_grad, seed=4), name="scalar")


def _sample_inputs_transpose(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=1), args=(0, 1), name="2d")
    yield SampleInput(_make_tensor((2, 3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=2), args=(0, 2), name="3d_0_2")
    yield SampleInput(_make_tensor((2, 3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=3), args=(-2, -1), name="3d_neg")


def _sample_inputs_permute(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=1), args=((1, 0),), name="2d")
    yield SampleInput(_make_tensor((2, 3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=2), args=((2, 0, 1),), name="3d")
    yield SampleInput(_make_tensor((2, 3, 2, 4), device, dtype, -2.0, 2.0, requires_grad, seed=3), args=((0, 3, 1, 2),), name="4d")


def _sample_inputs_reshape(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((2, 6), device, dtype, -2.0, 2.0, requires_grad, seed=1), args=((3, 4),), name="2d_to_2d")
    yield SampleInput(_make_tensor((2, 3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=2), args=((-1, 6),), name="infer_dim")
    base = _make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=3)
    yield SampleInput(base.transpose(0, 1), args=((-1,),), name="noncontiguous_flatten")


def _sample_inputs_gather(op_info, device, dtype, requires_grad):
    idx1 = tp.tensor([[0, 2], [3, 1], [2, 0]], device=device, dtype=tp.int64)
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=1), args=(1, idx1), name="2d_dim1")

    idx0 = tp.tensor([[2, 0, 1, 2], [0, 2, 0, 1]], device=device, dtype=tp.int64)
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=2), args=(0, idx0), name="2d_dim0")

    idx3 = tp.tensor([[[1, 0], [2, 1]], [[0, 2], [1, 0]]], device=device, dtype=tp.int64)
    yield SampleInput(_make_tensor((2, 2, 3), device, dtype, -2.0, 2.0, requires_grad, seed=3), args=(2, idx3), name="3d_dim2")


def _sample_inputs_scatter(op_info, device, dtype, requires_grad):
    # Unique indices per slice ensure deterministic scatter semantics on CUDA.
    idx1 = tp.tensor([[0, 2], [3, 1], [2, 0]], device=device, dtype=tp.int64)
    src1 = _make_tensor((3, 2), device, dtype, -1.5, 1.5, requires_grad, seed=2)
    yield SampleInput(_make_tensor((3, 4), device, dtype, -1.5, 1.5, requires_grad, seed=1), args=(1, idx1, src1), name="2d_dim1")

    idx0 = tp.tensor([[0, 2, 1, 0], [2, 0, 2, 1]], device=device, dtype=tp.int64)
    src0 = _make_tensor((2, 4), device, dtype, -1.5, 1.5, requires_grad, seed=4)
    yield SampleInput(_make_tensor((3, 4), device, dtype, -1.5, 1.5, requires_grad, seed=3), args=(0, idx0, src0), name="2d_dim0")


def _sample_inputs_index_select(op_info, device, dtype, requires_grad):
    idx0 = tp.tensor([0, 2, 3], device=device, dtype=tp.int64)
    yield SampleInput(_make_tensor((4, 3), device, dtype, -2.0, 2.0, requires_grad, seed=1), args=(0, idx0), name="2d_dim0")

    idx1 = tp.tensor([2, 0], device=device, dtype=tp.int64)
    yield SampleInput(_make_tensor((4, 3), device, dtype, -2.0, 2.0, requires_grad, seed=2), args=(1, idx1), name="2d_dim1")

    idx3 = tp.tensor([1, 0], device=device, dtype=tp.int64)
    yield SampleInput(_make_tensor((2, 3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=3), args=(1, idx3), name="3d_dim1")


def _sample_inputs_topk(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_distinct_dyadic((6,), device, dtype, requires_grad, seed=1), args=(3,), name="1d_largest")
    yield SampleInput(
        _make_distinct_dyadic((3, 5), device, dtype, requires_grad, seed=2),
        args=(2,),
        kwargs={"dim": 1, "largest": True},
        name="2d_largest",
    )
    yield SampleInput(
        _make_distinct_dyadic((3, 5), device, dtype, requires_grad, seed=3),
        args=(2,),
        kwargs={"dim": 1, "largest": False},
        name="2d_smallest",
    )


def _sample_inputs_sort(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_distinct_dyadic((6,), device, dtype, requires_grad, seed=1), name="1d_asc")
    yield SampleInput(
        _make_distinct_dyadic((3, 5), device, dtype, requires_grad, seed=2),
        kwargs={"dim": 1, "descending": False},
        name="2d_asc",
    )
    yield SampleInput(
        _make_distinct_dyadic((3, 5), device, dtype, requires_grad, seed=3),
        kwargs={"dim": 1, "descending": True},
        name="2d_desc",
    )


def _sample_inputs_cumsum(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((5,), device, dtype, -1.0, 1.0, requires_grad, seed=1), kwargs={"dim": 0}, name="1d")
    yield SampleInput(_make_tensor((3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=2), kwargs={"dim": 1}, name="2d_dim1")
    yield SampleInput(_make_tensor((2, 3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=3), kwargs={"dim": -1}, name="3d_neg")


def _sample_inputs_cumprod(op_info, device, dtype, requires_grad):
    # Keep entries close to 1 to avoid float16/bfloat16 overflow.
    yield SampleInput(_make_tensor((4,), device, dtype, 0.7, 1.2, requires_grad, seed=1), kwargs={"dim": 0}, name="1d")
    yield SampleInput(_make_tensor((3, 4), device, dtype, 0.7, 1.2, requires_grad, seed=2), kwargs={"dim": 1}, name="2d_dim1")
    yield SampleInput(_make_tensor((2, 3, 3), device, dtype, 0.7, 1.2, requires_grad, seed=3), kwargs={"dim": -1}, name="3d_neg")


def _sample_inputs_einsum(op_info, device, dtype, requires_grad):
    yield SampleInput(
        "ij,jk->ik",
        args=(
            _make_tensor((3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=1),
            _make_tensor((4, 2), device, dtype, -1.0, 1.0, requires_grad, seed=2),
        ),
        name="matmul",
    )
    yield SampleInput(
        "bij,bjk->bik",
        args=(
            _make_tensor((2, 3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=3),
            _make_tensor((2, 4, 2), device, dtype, -1.0, 1.0, requires_grad, seed=4),
        ),
        name="bmm",
    )
    yield SampleInput(
        "ij->ji",
        args=(_make_tensor((3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=5),),
        name="transpose",
    )


def _sample_inputs_where(op_info, device, dtype, requires_grad):
    cond = tp.tensor([[True, False, True], [False, True, False]], device=device, dtype=tp.bool)
    x = _make_tensor((2, 3), device, dtype, -2.0, 2.0, requires_grad, seed=1)
    y = _make_tensor((2, 3), device, dtype, -2.0, 2.0, requires_grad, seed=2)
    yield SampleInput(cond, args=(x, y), name="same_shape")

    cond_b = tp.tensor([[True], [False]], device=device, dtype=tp.bool)
    xb = _make_tensor((2, 3), device, dtype, -2.0, 2.0, requires_grad, seed=3)
    yb = _make_tensor((1, 3), device, dtype, -2.0, 2.0, requires_grad, seed=4)
    yield SampleInput(cond_b, args=(xb, yb), name="broadcast")


def _sample_inputs_masked_fill(op_info, device, dtype, requires_grad):
    mask = tp.tensor([[True, False, True], [False, True, False]], device=device, dtype=tp.bool)
    yield SampleInput(_make_tensor((2, 3), device, dtype, -2.0, 2.0, requires_grad, seed=1), args=(mask, -1.0), name="2d")

    mask_b = tp.tensor([[True], [False]], device=device, dtype=tp.bool)
    yield SampleInput(_make_tensor((2, 3), device, dtype, -2.0, 2.0, requires_grad, seed=2), args=(mask_b, 0.5), name="broadcast")


def _sample_inputs_matmul(op_info, device, dtype, requires_grad):
    yield SampleInput(
        _make_tensor((3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=1),
        args=(_make_tensor((4, 5), device, dtype, -1.0, 1.0, requires_grad, seed=2),),
        name="2d_2d",
    )
    yield SampleInput(
        _make_tensor((2, 3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=3),
        args=(_make_tensor((2, 4, 3), device, dtype, -1.0, 1.0, requires_grad, seed=4),),
        name="3d_3d",
    )
    yield SampleInput(
        _make_tensor((3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=5),
        args=(_make_tensor((4,), device, dtype, -1.0, 1.0, requires_grad, seed=6),),
        name="2d_1d",
    )


def _sample_inputs_bmm(op_info, device, dtype, requires_grad):
    yield SampleInput(
        _make_tensor((2, 3, 4), device, dtype, -1.0, 1.0, requires_grad, seed=1),
        args=(_make_tensor((2, 4, 5), device, dtype, -1.0, 1.0, requires_grad, seed=2),),
        name="basic",
    )
    yield SampleInput(
        _make_tensor((3, 2, 3), device, dtype, -1.0, 1.0, requires_grad, seed=3),
        args=(_make_tensor((3, 3, 2), device, dtype, -1.0, 1.0, requires_grad, seed=4),),
        name="square_batch",
    )


def _sample_inputs_clamp(op_info, device, dtype, requires_grad):
    # Keep entries away from exact clamp boundaries for smooth finite differences.
    x = tp.tensor([-1.75, -0.35, 0.35, 1.75], device=device, dtype=dtype).detach()
    if requires_grad:
        x.requires_grad_(True)
    yield SampleInput(x, kwargs={"min": -1.0, "max": 1.0}, name="min_max")
    x2 = tp.tensor([[-1.25, 0.25], [0.75, 1.5]], device=device, dtype=dtype).detach()
    if requires_grad:
        x2.requires_grad_(True)
    yield SampleInput(x2, kwargs={"min": -0.5}, name="min_only")
    x3 = tp.tensor([[-1.25, 0.25], [0.75, 1.5]], device=device, dtype=dtype).detach()
    if requires_grad:
        x3.requires_grad_(True)
    yield SampleInput(x3, kwargs={"max": 0.5}, name="max_only")


def _sample_inputs_flip(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((5,), device, dtype, -2.0, 2.0, requires_grad, seed=1), args=([0],), name="1d")
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=2), args=([1],), name="2d_dim1")
    yield SampleInput(_make_tensor((2, 3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=3), args=([0, 2],), name="3d_multi")


def _sample_inputs_triangular(op_info, device, dtype, requires_grad):
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=1), name="2d_default")
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=2), kwargs={"diagonal": 1}, name="diag_pos")
    yield SampleInput(_make_tensor((3, 4), device, dtype, -2.0, 2.0, requires_grad, seed=3), kwargs={"diagonal": -1}, name="diag_neg")
    yield SampleInput(_make_tensor((2, 3, 3), device, dtype, -2.0, 2.0, requires_grad, seed=4), name="batched")


# ---------------------------------------------------------------------------
# Extended OpInfo registry (53 modern operators across linalg/nn/fft/special/views)
# ---------------------------------------------------------------------------


def _build_extended_op_db() -> list[OpInfo]:
    has_np = np is not None
    entries: list[OpInfo] = [
        # ---- Linear algebra ----
        OpInfo(
            name="linalg.norm",
            op=tp.linalg.norm,
            sample_inputs_func=_sample_inputs_linalg_norm,
            ref=_ref_linalg_norm if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="linalg.inv",
            op=tp.linalg.inv,
            sample_inputs_func=_sample_inputs_linalg_square_inv,
            ref=_ref_linalg_inv if has_np else None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="linalg.svd",
            op=tp.linalg.svd,
            sample_inputs_func=_sample_inputs_linalg_svd,
            ref=None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        OpInfo(
            name="linalg.qr",
            op=tp.linalg.qr,
            sample_inputs_func=_sample_inputs_linalg_qr,
            ref=None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        OpInfo(
            name="linalg.cholesky",
            op=tp.linalg.cholesky,
            sample_inputs_func=_sample_inputs_linalg_cholesky,
            ref=_ref_linalg_cholesky if has_np else None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=False,
        ),
        OpInfo(
            name="linalg.solve",
            op=tp.linalg.solve,
            sample_inputs_func=_sample_inputs_linalg_solve,
            ref=_ref_linalg_solve if has_np else None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="linalg.det",
            op=tp.linalg.det,
            sample_inputs_func=_sample_inputs_linalg_square_inv,
            ref=_ref_linalg_det if has_np else None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="linalg.slogdet",
            op=tp.linalg.slogdet,
            sample_inputs_func=_sample_inputs_linalg_square_inv,
            ref=_ref_linalg_slogdet if has_np else None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        OpInfo(
            name="linalg.pinv",
            op=tp.linalg.pinv,
            sample_inputs_func=_sample_inputs_linalg_pinv,
            ref=_ref_linalg_pinv if has_np else None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="linalg.eigh",
            op=tp.linalg.eigh,
            sample_inputs_func=_sample_inputs_linalg_eigh,
            ref=None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        # ---- Neural network activations, normalization, layers ----
        OpInfo(
            name="nn.functional.gelu",
            op=F.gelu,
            sample_inputs_func=_sample_inputs_gelu,
            ref=_ref_gelu if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
            domain=(-2.0, 2.0),
        ),
        OpInfo(
            name="nn.functional.silu",
            op=F.silu,
            sample_inputs_func=_sample_inputs_activation,
            ref=_ref_silu if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
            domain=(-2.0, 2.0),
        ),
        OpInfo(
            name="nn.functional.mish",
            op=F.mish,
            sample_inputs_func=_sample_inputs_activation,
            ref=_ref_mish if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
            domain=(-2.0, 2.0),
        ),
        OpInfo(
            name="nn.functional.rms_norm",
            op=F.rms_norm,
            sample_inputs_func=_sample_inputs_rms_norm,
            ref=_ref_rms_norm if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.layer_norm",
            op=F.layer_norm,
            sample_inputs_func=_sample_inputs_layer_norm,
            ref=_ref_layer_norm if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.softmax",
            op=F.softmax,
            sample_inputs_func=_sample_inputs_softmax,
            ref=_ref_softmax if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.log_softmax",
            op=F.log_softmax,
            sample_inputs_func=_sample_inputs_softmax,
            ref=_ref_log_softmax if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.scaled_dot_product_attention",
            op=F.scaled_dot_product_attention,
            sample_inputs_func=_sample_inputs_sdpa,
            ref=_ref_sdpa if has_np else None,
            dtypes=_SDPA_DT,
            supports_autograd=True,
            supports_gradcheck=False,
        ),
        OpInfo(
            name="nn.functional.conv1d",
            op=F.conv1d,
            sample_inputs_func=_sample_inputs_conv1d,
            ref=_ref_conv1d if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.conv2d",
            op=F.conv2d,
            sample_inputs_func=_sample_inputs_conv2d,
            ref=_ref_conv2d if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.linear",
            op=F.linear,
            sample_inputs_func=_sample_inputs_linear,
            ref=_ref_linear if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.embedding",
            op=F.embedding,
            sample_inputs_func=_sample_inputs_embedding,
            ref=_ref_embedding if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=False,
        ),
        OpInfo(
            name="nn.functional.elu",
            op=F.elu,
            sample_inputs_func=_sample_inputs_elu,
            ref=_ref_elu if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.leaky_relu",
            op=F.leaky_relu,
            sample_inputs_func=_sample_inputs_leaky_relu,
            ref=_ref_leaky_relu if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="nn.functional.softplus",
            op=F.softplus,
            sample_inputs_func=_sample_inputs_softplus,
            ref=_ref_softplus if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        # ---- Spectral (FFT) ----
        OpInfo(
            name="fft.fft",
            op=tp.fft.fft,
            sample_inputs_func=_sample_inputs_fft,
            ref=_ref_fft if has_np else None,
            dtypes=_FLOAT_AND_COMPLEX_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        OpInfo(
            name="fft.ifft",
            op=tp.fft.ifft,
            sample_inputs_func=_sample_inputs_fft,
            ref=_ref_ifft if has_np else None,
            dtypes=_FLOAT_AND_COMPLEX_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        OpInfo(
            name="fft.rfft",
            op=tp.fft.rfft,
            sample_inputs_func=_sample_inputs_fft,
            ref=_ref_rfft if has_np else None,
            dtypes=_FLOAT_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        OpInfo(
            name="fft.irfft",
            op=tp.fft.irfft,
            sample_inputs_func=_sample_inputs_irfft,
            ref=_ref_irfft if has_np else None,
            dtypes=_COMPLEX_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        # ---- Special functions ----
        OpInfo(
            name="special.erf",
            op=tp.special.erf,
            sample_inputs_func=_sample_inputs_special_unary,
            ref=_ref_special_erf if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
            domain=(-2.0, 2.0),
        ),
        OpInfo(
            name="special.erfc",
            op=tp.special.erfc,
            sample_inputs_func=_sample_inputs_special_unary,
            ref=_ref_special_erfc if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
            domain=(-2.0, 2.0),
        ),
        OpInfo(
            name="special.digamma",
            op=tp.special.digamma,
            sample_inputs_func=_sample_inputs_special_unary,
            ref=_ref_special_digamma if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
            domain=(0.5, 4.0),
        ),
        OpInfo(
            name="special.gammaln",
            op=tp.special.gammaln,
            sample_inputs_func=_sample_inputs_special_unary,
            ref=_ref_special_gammaln if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
            domain=(0.5, 4.0),
        ),
        OpInfo(
            name="special.erfinv",
            op=tp.special.erfinv,
            sample_inputs_func=_sample_inputs_special_unary,
            ref=_ref_special_erfinv if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
            domain=(-0.8, 0.8),
        ),
        # ---- Views, indexing, scans, and tensor ops ----
        OpInfo(
            name="transpose",
            op=tp.transpose,
            sample_inputs_func=_sample_inputs_transpose,
            ref=_ref_transpose if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="permute",
            op=tp.permute,
            sample_inputs_func=_sample_inputs_permute,
            ref=_ref_permute if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="reshape",
            op=tp.reshape,
            sample_inputs_func=_sample_inputs_reshape,
            ref=_ref_reshape if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="gather",
            op=tp.gather,
            sample_inputs_func=_sample_inputs_gather,
            ref=_ref_gather if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="scatter",
            op=tp.scatter,
            sample_inputs_func=_sample_inputs_scatter,
            ref=_ref_scatter if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="index_select",
            op=tp.index_select,
            sample_inputs_func=_sample_inputs_index_select,
            ref=_ref_index_select if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="topk",
            op=tp.topk,
            sample_inputs_func=_sample_inputs_topk,
            ref=_ref_topk if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        OpInfo(
            name="sort",
            op=tp.sort,
            sample_inputs_func=_sample_inputs_sort,
            ref=_ref_sort if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=False,
            check_output_dtype=False,
        ),
        OpInfo(
            name="cumsum",
            op=tp.cumsum,
            sample_inputs_func=_sample_inputs_cumsum,
            ref=_ref_cumsum if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="cumprod",
            op=tp.cumprod,
            sample_inputs_func=_sample_inputs_cumprod,
            ref=_ref_cumprod if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="einsum",
            op=tp.einsum,
            sample_inputs_func=_sample_inputs_einsum,
            ref=_ref_einsum if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=False,
        ),
        OpInfo(
            name="where",
            op=tp.where,
            sample_inputs_func=_sample_inputs_where,
            ref=_ref_where if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=False,
        ),
        OpInfo(
            name="masked_fill",
            op=tp.masked_fill,
            sample_inputs_func=_sample_inputs_masked_fill,
            ref=_ref_masked_fill if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="matmul",
            op=tp.matmul,
            sample_inputs_func=_sample_inputs_matmul,
            ref=_ref_matmul if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="bmm",
            op=tp.bmm,
            sample_inputs_func=_sample_inputs_bmm,
            ref=_ref_matmul if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="clamp",
            op=tp.clamp,
            sample_inputs_func=_sample_inputs_clamp,
            ref=_ref_clamp if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="flip",
            op=tp.flip,
            sample_inputs_func=_sample_inputs_flip,
            ref=_ref_flip if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="tril",
            op=tp.tril,
            sample_inputs_func=_sample_inputs_triangular,
            ref=_ref_tril if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
        OpInfo(
            name="triu",
            op=tp.triu,
            sample_inputs_func=_sample_inputs_triangular,
            ref=_ref_triu if has_np else None,
            dtypes=_FLOAT_HALF_DT,
            supports_autograd=True,
            supports_gradcheck=True,
        ),
    ]
    return entries


_base_op_db = get_opinfo_list()
extended_op_db = _build_extended_op_db()
op_db = _base_op_db + extended_op_db
unary_ufuncs = get_unary_opinfo_list()
binary_ufuncs = get_binary_opinfo_list()
reductions = get_reduction_opinfo_list()
