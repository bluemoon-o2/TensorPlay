"""Arithmetic, reductions and linear algebra over sparse tensors."""
import tensorplay

from ._construction import _as_index
from ._triton_ops import (
    _can_use_triton_bsr,
    bsr_dense_addmm as _triton_bsr_dense_addmm,
    bsr_dense_mm as _triton_bsr_dense_mm,
    sampled_addmm as _triton_bsr_sampled_addmm,
)

__all__ = [
    "add",
    "addmm",
    "log_softmax",
    "mm",
    "mul",
    "sampled_addmm",
    "solve",
    "spsolve",
    "softmax",
    "sum",
]

_COMPRESSED_LAYOUTS = (
    tensorplay.sparse_csr,
    tensorplay.sparse_csc,
    tensorplay.sparse_bsr,
    tensorplay.sparse_bsc,
)
_ALL_SPARSE_LAYOUTS = (tensorplay.sparse_coo, *_COMPRESSED_LAYOUTS)


def _normalize_dims(dim, ndim):
    if dim is None:
        return None
    if isinstance(dim, bool):
        raise TypeError("dim must be an integer or a sequence of integers")
    try:
        values = [_as_index(dim, "dim")]
    except TypeError:
        try:
            values = [_as_index(value, "dim") for value in dim]
        except TypeError as error:
            raise TypeError("dim must be an integer or a sequence of integers") from error
    normalized = []
    for value in values:
        if value < 0:
            value += ndim
        if value < 0 or value >= ndim:
            raise IndexError(f"dimension {value} out of range for {ndim}-D input")
        if value in normalized:
            raise ValueError(f"dim {value} appears more than once")
        normalized.append(value)
    return normalized


def _require_sparse(value, name):
    if not isinstance(value, tensorplay.Tensor) or not value.is_sparse:
        raise RuntimeError(f"{name} must be a sparse tensor")
    if value.layout not in _ALL_SPARSE_LAYOUTS:
        raise NotImplementedError(f"{name} has unsupported sparse layout {value.layout}")
    return value


def _require_sparse_matrix(value, name):
    if not isinstance(value, tensorplay.Tensor) or not value.is_sparse:
        raise RuntimeError(f"{name} must be a sparse tensor")
    if value.layout not in (tensorplay.sparse_coo, tensorplay.sparse_csr):
        raise NotImplementedError(
            f"{name} currently supports sparse COO and CSR tensors"
        )
    return value


def _blocksize_of(tensor):
    if tensor.layout in (tensorplay.sparse_bsr, tensorplay.sparse_bsc):
        vals = tensor.values()
        return (int(vals.shape[-2]), int(vals.shape[-1]))
    return None


def _compressed_to_coo_raw(tensor):
    """Structurally convert a 2-D compressed sparse tensor (CSR/CSC/BSR/BSC) to coalesced COO."""
    layout = tensor.layout
    if layout == tensorplay.sparse_coo:
        return tensor
    if layout == tensorplay.sparse_csr:
        return tensor.to_sparse()
    if tensor.dim() != 2 or tensor.dense_dim() != 0:
        raise NotImplementedError(
            "compressed sparse conversion currently supports 2-D non-hybrid matrices"
        )
    m, n = int(tensor.size(0)), int(tensor.size(1))
    dev = tensor.device
    if layout == tensorplay.sparse_csc:
        ccol = tensor.ccol_indices().to(tensorplay.int64)
        row = tensor.row_indices().to(tensorplay.int64)
        vals = tensor.values()
        if vals.numel() == 0:
            empty_idx = tensorplay.empty((2, 0), dtype=tensorplay.int64, device=dev)
            return tensorplay.sparse_coo_tensor(empty_idx, vals, size=(m, n), is_coalesced=True)
        counts = ccol[1:] - ccol[:-1]
        cols = tensorplay.repeat_interleave(
            tensorplay.arange(n, dtype=tensorplay.int64, device=dev), counts
        )
        indices = tensorplay.stack([row, cols], dim=0)
        return tensorplay.sparse_coo_tensor(indices, vals, size=(m, n)).coalesce()

    bm, bk = _blocksize_of(tensor)
    vals = tensor.values()
    nnz = int(vals.shape[0])
    if nnz == 0:
        empty_idx = tensorplay.empty((2, 0), dtype=tensorplay.int64, device=dev)
        empty_val = tensorplay.empty((0,), dtype=vals.dtype, device=dev)
        return tensorplay.sparse_coo_tensor(empty_idx, empty_val, size=(m, n), is_coalesced=True)

    r_off = tensorplay.arange(bm, dtype=tensorplay.int64, device=dev).reshape(1, bm, 1)
    c_off = tensorplay.arange(bk, dtype=tensorplay.int64, device=dev).reshape(1, 1, bk)
    if layout == tensorplay.sparse_bsr:
        crow = tensor.crow_indices().to(tensorplay.int64)
        col = tensor.col_indices().to(tensorplay.int64)
        counts = crow[1:] - crow[:-1]
        blk_r = tensorplay.repeat_interleave(
            tensorplay.arange(m // bm, dtype=tensorplay.int64, device=dev), counts
        )
        blk_c = col
    else:
        ccol = tensor.ccol_indices().to(tensorplay.int64)
        row = tensor.row_indices().to(tensorplay.int64)
        counts = ccol[1:] - ccol[:-1]
        blk_c = tensorplay.repeat_interleave(
            tensorplay.arange(n // bk, dtype=tensorplay.int64, device=dev), counts
        )
        blk_r = row

    rows = (blk_r.reshape(nnz, 1, 1) * bm + r_off).expand(nnz, bm, bk).reshape(-1)
    cols = (blk_c.reshape(nnz, 1, 1) * bk + c_off).expand(nnz, bm, bk).reshape(-1)
    indices = tensorplay.stack([rows, cols], dim=0)
    return tensorplay.sparse_coo_tensor(indices, vals.reshape(-1), size=(m, n)).coalesce()


def _coo_to_layout_raw(coo, layout, blocksize=None):
    """Structurally convert a COO tensor into the requested sparse layout."""
    if layout == tensorplay.sparse_coo:
        return coo
    if layout == tensorplay.sparse_csr:
        return coo.to_sparse_csr()
    dev = coo.device
    if dev.type == "cpu":
        if layout == tensorplay.sparse_csc:
            return coo.to_sparse_csc()
        if layout == tensorplay.sparse_bsr:
            return coo.to_sparse_bsr(blocksize)
        if layout == tensorplay.sparse_bsc:
            return coo.to_sparse_bsc(blocksize)
    # Construct compressed index/value tensors directly on device for CUDA.
    m, n = int(coo.size(0)), int(coo.size(1))
    c = coo.coalesce()
    idx = c.indices()
    vals = c.values()
    if layout == tensorplay.sparse_csc:
        if vals.numel() == 0:
            ccol = tensorplay.zeros((n + 1,), dtype=tensorplay.int64, device=dev)
            row = tensorplay.empty((0,), dtype=tensorplay.int64, device=dev)
            return tensorplay.sparse_csc_tensor(ccol, row, vals, size=(m, n))
        rows, cols = idx[0], idx[1]
        order = tensorplay.argsort(cols * m + rows)
        rows = rows.index_select(0, order)
        cols = cols.index_select(0, order)
        vals = vals.index_select(0, order)
        counts = tensorplay.bincount(cols, minlength=n)
        ccol = tensorplay.cat(
            [tensorplay.zeros((1,), dtype=tensorplay.int64, device=dev), tensorplay.cumsum(counts, 0)],
            dim=0,
        )
        return tensorplay.sparse_csc_tensor(ccol, rows, vals, size=(m, n))

    # Blocked layouts (BSR / BSC) on CUDA: convert via CPU construction and move back.
    cpu_coo = c.to("cpu")
    if layout == tensorplay.sparse_bsr:
        cpu_res = cpu_coo.to_sparse_bsr(blocksize)
        return tensorplay.sparse_bsr_tensor(
            cpu_res.crow_indices().to(dev),
            cpu_res.col_indices().to(dev),
            cpu_res.values().to(dev),
            size=(m, n),
        )
    if layout == tensorplay.sparse_bsc:
        cpu_res = cpu_coo.to_sparse_bsc(blocksize)
        return tensorplay.sparse_bsc_tensor(
            cpu_res.ccol_indices().to(dev),
            cpu_res.row_indices().to(dev),
            cpu_res.values().to(dev),
            size=(m, n),
        )
    raise NotImplementedError(f"unsupported sparse layout {layout}")


def _grad_to_sparse_layout(grad_output, target_layout, blocksize, coo_pattern):
    """Project and convert an incoming gradient into ``target_layout``."""
    if not grad_output.is_sparse:
        grad_coo = grad_output.sparse_mask(coo_pattern)
    elif grad_output.layout == target_layout and (
        blocksize is None or _blocksize_of(grad_output) == blocksize
    ):
        return grad_output
    elif grad_output.layout == tensorplay.sparse_coo:
        grad_coo = grad_output.coalesce()
    else:
        grad_coo = _compressed_to_coo_raw(grad_output)
    return _coo_to_layout_raw(grad_coo, target_layout, blocksize)


class _CompressedToCooFn(tensorplay.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        detached = tensor.detach()
        coo = _compressed_to_coo_raw(detached)
        ctx._target_layout = detached.layout
        ctx._blocksize = _blocksize_of(detached)
        ctx._coo_pattern = coo.detach()
        return coo

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None
        return _grad_to_sparse_layout(
            grad_output, ctx._target_layout, ctx._blocksize, ctx._coo_pattern
        )


class _CooToLayoutFn(tensorplay.autograd.Function):
    @staticmethod
    def forward(ctx, coo, layout, blocksize):
        detached = coo.detach().coalesce()
        ctx._coo_pattern = detached
        return _coo_to_layout_raw(detached, layout, blocksize)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None
        if not grad_output.is_sparse:
            return grad_output.sparse_mask(ctx._coo_pattern), None, None
        if grad_output.layout == tensorplay.sparse_coo:
            return grad_output, None, None
        return _compressed_to_coo_raw(grad_output), None, None


class _SparseSumAllFn(tensorplay.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, dtype):
        detached = tensor.detach()
        ctx._pattern = detached
        ctx._in_dtype = detached.dtype
        if detached.layout == tensorplay.sparse_coo:
            return tensorplay.sparse_sum(detached, dim=None, dtype=dtype)
        vals = detached.values()
        if dtype is not None and vals.dtype != dtype:
            vals = vals.to(dtype)
        return vals.sum()

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None
        pattern = ctx._pattern
        g = grad_output.to(ctx._in_dtype)
        layout = pattern.layout
        if layout == tensorplay.sparse_coo:
            c = pattern.coalesce()
            vals = g.expand(c.values().shape).clone()
            return (
                tensorplay.sparse_coo_tensor(
                    c.indices(), vals, size=c.shape, is_coalesced=True
                ),
                None,
            )
        vals = g.expand(pattern.values().shape).clone()
        if layout == tensorplay.sparse_csr:
            return (
                tensorplay.sparse_csr_tensor(
                    pattern.crow_indices(), pattern.col_indices(), vals, size=pattern.shape
                ),
                None,
            )
        if layout == tensorplay.sparse_csc:
            return (
                tensorplay.sparse_csc_tensor(
                    pattern.ccol_indices(), pattern.row_indices(), vals, size=pattern.shape
                ),
                None,
            )
        if layout == tensorplay.sparse_bsr:
            return (
                tensorplay.sparse_bsr_tensor(
                    pattern.crow_indices(), pattern.col_indices(), vals, size=pattern.shape
                ),
                None,
            )
        if layout == tensorplay.sparse_bsc:
            return (
                tensorplay.sparse_bsc_tensor(
                    pattern.ccol_indices(), pattern.row_indices(), vals, size=pattern.shape
                ),
                None,
            )
        return None, None


class _SparseSumDimFn(tensorplay.autograd.Function):
    @staticmethod
    def forward(ctx, coo, dims, dtype):
        detached = coo.detach().coalesce()
        ctx._coo_pattern = detached
        ctx._dims = tuple(dims)
        ctx._in_dtype = detached.dtype
        return tensorplay.sparse_sum(detached, dim=list(dims), dtype=dtype)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None
        pattern = ctx._coo_pattern
        kept_dims = [d for d in range(pattern.dim()) if d not in ctx._dims]
        grad_dense = grad_output.to_dense() if grad_output.is_sparse else grad_output
        grad_dense = grad_dense.to(ctx._in_dtype)
        idx = pattern.indices()
        if not kept_dims:
            vals = grad_dense.expand(pattern.values().shape).clone()
        else:
            sparse_dim = pattern.sparse_dim()
            kept_sparse = [d for d in kept_dims if d < sparse_dim]
            coords = tuple(idx[d] for d in kept_sparse)
            vals = grad_dense[coords] if coords else grad_dense.unsqueeze(0)
            reduced_dense = [d - sparse_dim for d in ctx._dims if d >= sparse_dim]
            for rd in sorted(reduced_dense):
                vals = vals.unsqueeze(1 + rd)
            if vals.shape != pattern.values().shape:
                vals = vals.expand(pattern.values().shape).clone()
        grad_coo = tensorplay.sparse_coo_tensor(
            idx, vals.contiguous(), size=pattern.shape, is_coalesced=True
        )
        return grad_coo, None, None


def _compressed_to_coo(tensor):
    """Convert a 2-D compressed sparse tensor (CSR/CSC/BSR/BSC) to coalesced COO."""
    layout = tensor.layout
    if layout == tensorplay.sparse_coo:
        return tensor
    if layout == tensorplay.sparse_csr:
        return tensor.to_sparse()
    if tensorplay.is_grad_enabled() and tensor.requires_grad:
        return _CompressedToCooFn.apply(tensor)
    return _compressed_to_coo_raw(tensor)


def _coo_to_layout(coo, layout, blocksize=None):
    """Convert a COO tensor into the requested sparse layout."""
    if layout == tensorplay.sparse_coo:
        return coo
    if layout == tensorplay.sparse_csr:
        return coo.to_sparse_csr()
    if coo.device.type == "cpu":
        if layout == tensorplay.sparse_csc:
            return coo.to_sparse_csc()
        if layout == tensorplay.sparse_bsr:
            return coo.to_sparse_bsr(blocksize)
        if layout == tensorplay.sparse_bsc:
            return coo.to_sparse_bsc(blocksize)
    if tensorplay.is_grad_enabled() and coo.requires_grad:
        return _CooToLayoutFn.apply(coo, layout, blocksize)
    return _coo_to_layout_raw(coo, layout, blocksize)


def _compressed_to_csr(tensor):
    if tensor.layout == tensorplay.sparse_csr:
        return tensor
    if tensor.device.type == "cpu":
        return tensor.to_sparse_csr()
    return _compressed_to_coo(tensor).to_sparse_csr()


def add(self, other):
    """Adds two sparse tensors (COO/CSR/CSC/BSR/BSC) with the same shape and dtype."""
    self = _require_sparse(self, "self")
    other = _require_sparse(other, "other")
    if self.shape != other.shape:
        raise RuntimeError("sparse.add(): operands must have identical sizes")
    if self.dtype != other.dtype:
        raise TypeError("sparse.add(): operands must share one dtype")
    if self.device != other.device:
        raise RuntimeError("sparse.add(): operands must share one device")
    if self.layout == tensorplay.sparse_coo and other.layout == tensorplay.sparse_coo:
        return tensorplay.sparse_add(self, other)
    res_coo = tensorplay.sparse_add(_compressed_to_coo(self), _compressed_to_coo(other))
    return _coo_to_layout(res_coo, self.layout, _blocksize_of(self))


def mul(self, other):
    """Multiplies two sparse tensors (COO/CSR/CSC/BSR/BSC) elementwise on shared coordinates."""
    self = _require_sparse(self, "self")
    other = _require_sparse(other, "other")
    if self.shape != other.shape:
        raise RuntimeError("sparse.mul(): operands must have identical sizes")
    if self.dtype != other.dtype:
        raise TypeError("sparse.mul(): operands must share one dtype")
    if self.device != other.device:
        raise RuntimeError("sparse.mul(): operands must share one device")
    if self.layout == tensorplay.sparse_coo and other.layout == tensorplay.sparse_coo:
        return tensorplay.sparse_mul(self, other)
    res_coo = tensorplay.sparse_mul(_compressed_to_coo(self), _compressed_to_coo(other))
    return _coo_to_layout(res_coo, self.layout, _blocksize_of(self))


def mm(sparse, dense, *, reduce="sum"):
    """Matrix product of a supported sparse tensor with a dense matrix.

    ``reduce`` selects how duplicated coordinates are combined during the
    evaluation: ``"sum"``, ``"mean"``, ``"amax"`` or ``"amin"`` (default
    ``"sum"``).  Multiplying a sparse matrix by a dense matrix returns a dense
    tensor across all supported sparse layouts (COO/CSR/CSC/BSR/BSC).
    Eligible CUDA BSR inputs with ``reduce="sum"`` execute on the Triton
    block-sparse matmul kernel without dense materialization.
    """
    from tensorplay.graph.proxy import Proxy

    if isinstance(sparse, Proxy) or isinstance(dense, Proxy):
        from tensorplay.graph.frame_frontend import _OpaqueCall

        tracer = sparse.tracer if isinstance(sparse, Proxy) else dense.tracer
        proxy = tracer.create_proxy(
            "call_function",
            _OpaqueCall(mm),
            (sparse, dense),
            {"reduce": reduce},
        )
        proxy.node.meta["tp_sample_is_tensor"] = True
        return proxy
    if (
        isinstance(sparse, tensorplay.Tensor)
        and type(sparse) is not tensorplay.Tensor
        and callable(getattr(sparse, "__tensorplay_dispatch__", None))
    ):
        return tensorplay.mm(sparse, dense)
    if not isinstance(sparse, tensorplay.Tensor) or not sparse.is_sparse:
        raise RuntimeError("sparse.mm(): first operand must be sparse")
    if not isinstance(dense, tensorplay.Tensor) or dense.is_sparse:
        raise RuntimeError("sparse.mm(): second operand must be dense")
    if sparse.dim() != 2 or dense.dim() != 2:
        raise RuntimeError("sparse.mm(): both operands must be 2-D")
    if sparse.size(1) != dense.size(0):
        raise RuntimeError("sparse.mm(): operand shapes are incompatible for matmul")
    if sparse.device != dense.device:
        raise RuntimeError("sparse.mm(): operands must share one device")
    if sparse.dtype != dense.dtype:
        raise TypeError("sparse.mm(): operands must share one dtype")
    if sparse.layout == tensorplay.sparse_csr:
        result, _ = tensorplay.functional._sparse_mm_reduce_impl(
            sparse, dense, reduce
        )
        return result
    if sparse.layout == tensorplay.sparse_coo:
        csr = sparse.to_sparse_csr()
        result, _ = tensorplay.functional._sparse_mm_reduce_impl(
            csr, dense, reduce
        )
        return result
    if (
        sparse.layout == tensorplay.sparse_bsr
        and reduce == "sum"
        and _can_use_triton_bsr(sparse, dense)
        and not (sparse.requires_grad or dense.requires_grad)
    ):
        return _triton_bsr_dense_mm(sparse, dense)
    if sparse.device.type != "cpu":
        csr = _compressed_to_csr(sparse)
        result, _ = tensorplay.functional._sparse_mm_reduce_impl(
            csr, dense, reduce
        )
        return result
    result, _ = tensorplay.functional._sparse_mm_reduce_impl(
        sparse, dense, reduce
    )
    return result


def addmm(mat, mat1, mat2, *, beta=1.0, alpha=1.0):
    """Computes ``beta * mat + alpha * (mat1 @ mat2)`` with sparse ``mat1``.

    ``mat1`` may be any sparse layout (COO/CSR/CSC/BSR/BSC) or dense; ``mat2``
    and ``mat`` are dense.  Eligible CUDA BSR inputs route directly to the
    Triton block-sparse addmm kernel without dense materialization.
    """
    from tensorplay.graph.proxy import Proxy

    if any(isinstance(value, Proxy) for value in (mat, mat1, mat2)):
        from tensorplay.graph.frame_frontend import _OpaqueCall

        tracer = next(value.tracer for value in (mat, mat1, mat2) if isinstance(value, Proxy))
        proxy = tracer.create_proxy(
            "call_function",
            _OpaqueCall(addmm),
            (mat, mat1, mat2),
            {"beta": beta, "alpha": alpha},
        )
        proxy.node.meta["tp_sample_is_tensor"] = True
        return proxy
    if any(
        isinstance(value, tensorplay.Tensor)
        and type(value) is not tensorplay.Tensor
        and callable(getattr(value, "__tensorplay_dispatch__", None))
        for value in (mat1, mat2)
    ):
        return tensorplay.addmm(mat, mat1, mat2, beta=beta, alpha=alpha)
    if not isinstance(mat1, tensorplay.Tensor) or not isinstance(
        mat2, tensorplay.Tensor
    ):
        raise TypeError("sparse.addmm(): matrix operands must be Tensor objects")
    if mat1.is_sparse:
        if (
            mat1.layout == tensorplay.sparse_bsr
            and _can_use_triton_bsr(mat1, mat2, mat if beta != 0 else None)
            and not (mat.requires_grad or mat1.requires_grad or mat2.requires_grad)
        ):
            return _triton_bsr_dense_addmm(mat, mat1, mat2, beta=beta, alpha=alpha)
        if mat1.device.type != "cpu" and mat1.layout in (
            tensorplay.sparse_csc,
            tensorplay.sparse_bsr,
            tensorplay.sparse_bsc,
        ):
            mat1 = _compressed_to_csr(mat1)
        return tensorplay.functional._sparse_addmm(
            mat, mat1, mat2, beta=beta, alpha=alpha
        )
    return tensorplay.addmm(mat, mat1, mat2, beta=beta, alpha=alpha)


def sampled_addmm(input, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    """Computes ``beta * input + alpha * (mat1 @ mat2)`` on ``input``'s
    sparsity pattern (COO/CSR/CSC/BSR/BSC).

    Eligible CUDA BSR inputs execute on the Triton sampled-addmm kernel
    directly into BSR values without materializing a dense M x N matrix.
    """
    if not isinstance(input, tensorplay.Tensor) or not input.is_sparse:
        raise RuntimeError("sparse.sampled_addmm(): first operand must be sparse")
    if not isinstance(mat1, tensorplay.Tensor) or not isinstance(
        mat2, tensorplay.Tensor
    ):
        raise TypeError("sparse.sampled_addmm(): matrix operands must be Tensor objects")
    needs_grad = tensorplay.is_grad_enabled() and (
        input.requires_grad or mat1.requires_grad or mat2.requires_grad
    )
    if input.layout == tensorplay.sparse_bsr:
        if not needs_grad:
            return _triton_bsr_sampled_addmm(
                input, mat1, mat2, beta=beta, alpha=alpha, out=out
            )
        if out is not None:
            raise RuntimeError(
                "sparse.sampled_addmm(): out= is not supported when operands require gradients"
            )
        if input.dim() == 2 and mat1.dim() == 2 and mat2.dim() == 2:
            csr_in = _compressed_to_csr(input)
            res_csr = tensorplay.sparse_sampled_addmm(
                csr_in, mat1, mat2, beta=beta, alpha=alpha
            )
            return _coo_to_layout(
                res_csr.to_sparse(), tensorplay.sparse_bsr, _blocksize_of(input)
            )
        raise NotImplementedError(
            "sparse.sampled_addmm(): autograd on BSR currently supports 2-D matrices"
        )
    if input.layout == tensorplay.sparse_coo:
        if out is not None and needs_grad:
            raise RuntimeError(
                "sparse.sampled_addmm(): out= is not supported when operands require gradients"
            )
        result = tensorplay.sparse_sampled_addmm(
            input.to_sparse_csr(), mat1, mat2, beta=beta, alpha=alpha
        )
        res_coo = result.to_sparse()
        if out is not None:
            res_c = res_coo.coalesce()
            out_c = out.coalesce() if not out.is_coalesced() else out
            if out_c.values().shape != res_c.values().shape:
                raise RuntimeError(
                    "sparse.sampled_addmm(): out sparsity pattern does not match input"
                )
            out.values().copy_(res_c.values())
            return out
        return res_coo
    if input.layout == tensorplay.sparse_csr:
        return tensorplay.sparse_sampled_addmm(
            input, mat1, mat2, beta=beta, alpha=alpha, out=out
        )
    if input.layout in (tensorplay.sparse_csc, tensorplay.sparse_bsc):
        if out is not None and needs_grad:
            raise RuntimeError(
                "sparse.sampled_addmm(): out= is not supported when operands require gradients"
            )
        csr_in = _compressed_to_csr(input)
        res_csr = tensorplay.sparse_sampled_addmm(
            csr_in, mat1, mat2, beta=beta, alpha=alpha
        )
        res = _coo_to_layout(res_csr.to_sparse(), input.layout, _blocksize_of(input))
        if out is not None:
            out.values().copy_(res.values())
            return out
        return res
    raise NotImplementedError(f"sparse.sampled_addmm(): unsupported layout {input.layout}")


def sum(input, dim=None, dtype=None):
    """Sum of ``input``'s values over ``dim`` across COO/CSR/CSC/BSR/BSC."""
    input = _require_sparse(input, "input")
    dims = _normalize_dims(dim, input.dim())
    full_reduce = dims is None or set(dims) == set(range(input.dim()))
    if tensorplay.is_grad_enabled() and input.requires_grad:
        if full_reduce:
            return _SparseSumAllFn.apply(input, dtype)
        coo = (
            input
            if input.layout == tensorplay.sparse_coo
            else _compressed_to_coo(input)
        )
        if coo.device.type == "cpu" and dtype is None:
            return tensorplay.functional._sparse_sum(coo, dims)
        return _SparseSumDimFn.apply(coo, dims, dtype)
    if input.layout == tensorplay.sparse_coo:
        return tensorplay.sparse_sum(input, dim=dims, dtype=dtype)
    if full_reduce:
        vals = input.values()
        if dtype is not None and vals.dtype != dtype:
            vals = vals.to(dtype)
        return vals.sum()
    return tensorplay.sparse_sum(_compressed_to_coo(input), dim=dims, dtype=dtype)


def softmax(input, dim, *, dtype=None):
    r"""Applies a softmax over the stored entries of a sparse tensor (COO/CSR/CSC/BSR/BSC).

    :math:`\text{Softmax}(x_i) = \frac{\exp(x_i)}{\sum_j \exp(x_j)}` where
    ``i`` and ``j`` run over the stored coordinates of one slice.  Unspecified
    entries are ignored (treated as :math:`-\infty`).
    """
    input = _require_sparse(input, "input")
    if input.layout == tensorplay.sparse_coo:
        return tensorplay.functional._sparse_softmax(input, dim, dtype)
    out_coo = tensorplay.functional._sparse_softmax(_compressed_to_coo(input), dim, dtype)
    return _coo_to_layout(out_coo, input.layout, _blocksize_of(input))


def log_softmax(input, dim, *, dtype=None):
    """Applies ``log(softmax(input, dim))`` over the stored entries (COO/CSR/CSC/BSR/BSC)."""
    input = _require_sparse(input, "input")
    if input.layout == tensorplay.sparse_coo:
        return tensorplay.functional._sparse_log_softmax(input, dim, dtype)
    out_coo = tensorplay.functional._sparse_log_softmax(_compressed_to_coo(input), dim, dtype)
    return _coo_to_layout(out_coo, input.layout, _blocksize_of(input))


def solve(input, other, *, left=True):
    """Solves the linear system ``input @ X = other`` for a sparse ``input``.

    Args:
        input (Tensor): square sparse COO/CSR matrix of shape ``(n, n)``.
        other (Tensor): dense right-hand side, ``(n,)`` or ``(n, k)``.
        left (bool): when ``False``, solves ``X @ input = other`` instead.

    The solve runs on the sparse CSR form of ``input`` directly: a native
    sparse LU factorization (CPU) or cuSOLVER sparse QR (CUDA), so neither the
    matrix nor the factorization materializes a dense ``(n, n)`` operand.
    """
    input = _require_sparse_matrix(input, "input")
    if input.dim() != 2 or input.size(0) != input.size(1):
        raise RuntimeError("sparse.solve(): input must be a square 2-D matrix")
    if not isinstance(other, tensorplay.Tensor) or other.is_sparse:
        raise RuntimeError("sparse.solve(): other must be a dense tensor")
    n = input.size(0)
    if other.dim() not in (1, 2):
        raise RuntimeError("sparse.solve(): other must be 1-D or 2-D")
    if other.device != input.device:
        raise RuntimeError("sparse.solve(): operands must share one device")
    if other.dtype != input.dtype:
        raise TypeError("sparse.solve(): operands must share one dtype")
    if not input.is_sparse_csr:
        input = tensorplay.to_sparse_csr(input)
    if left:
        if other.size(0) != n:
            raise RuntimeError("sparse.solve(): other has an incompatible leading dimension")
        return tensorplay.functional._spsolve(input, other, left=True)
    if other.dim() == 1:
        if other.size(0) != n:
            raise RuntimeError("sparse.solve(): other has an incompatible trailing dimension")
        return tensorplay.functional._spsolve(input, other, left=False)
    if other.size(-1) != n:
        raise RuntimeError("sparse.solve(): other has an incompatible trailing dimension")
    return tensorplay.functional._spsolve(input, other, left=False)


def spsolve(input, other):
    """Solves ``input @ X = other`` for a sparse square ``input``.

    This is the same operation as :func:`solve` with ``left=True``.
    """
    return solve(input, other, left=True)
