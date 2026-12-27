"""Jagged-layout nested tensor subclass.

A jagged ``NestedTensor`` represents an ``N``-dimensional ragged batch
``(B, ..., *, ...)`` backed by a dense ``(N - 1)``-dimensional ``_values``
tensor whose ``_ragged_idx - 1`` axis concatenates every sequence in the
batch, together with a 1-D ``int64`` ``_offsets`` tensor of length ``B + 1``
and an optional 1-D ``int64`` ``_lengths`` tensor of length ``B`` when rows
are separated by holes in the values buffer.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

import tensorplay as tp


class _NestedFlag:
    """Boolean-like flag that also supports zero-argument method calls.

    Allows both attribute truthiness checks (``nt.is_nested``,
    ``nt.is_quantized``) and zero-argument method calls (``nt.is_nested()``,
    ``nt.is_quantized()``) on jagged nested tensors.
    """

    def __init__(self, value: bool = True) -> None:
        self._value = bool(value)

    def __bool__(self) -> bool:
        return self._value

    def __call__(self) -> bool:
        return self._value

    def __eq__(self, other: Any) -> Any:
        if isinstance(other, (bool, int)):
            return bool(other) is self._value
        if isinstance(other, _NestedFlag):
            return other._value is self._value
        return NotImplemented

    def __ne__(self, other: Any) -> Any:
        eq = self.__eq__(other)
        if eq is NotImplemented:
            return NotImplemented
        return not eq

    def __hash__(self) -> int:
        return hash(self._value)

    def __repr__(self) -> str:
        return repr(self._value)


_IS_NESTED_TRUE = _NestedFlag(True)
_IS_QUANTIZED_FALSE = _NestedFlag(False)


def _canonicalize_dim(ndim: int, dim: int) -> int:
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {dim})"
        )
    return dim + ndim if dim < 0 else dim


def extract_jagged_kwargs(nt: "NestedTensor") -> dict[str, Any]:
    """Extracts jagged metadata kwargs to preserve across shape-compatible ops."""
    return {
        "offsets": nt._offsets,
        "lengths": nt._lengths,
        "_ragged_idx": nt._ragged_idx,
        "_min_seqlen": nt._min_seqlen_cache,
        "_max_seqlen": nt._max_seqlen_cache,
    }


def _rebuild_njt(constructor_kwargs: dict[str, Any]) -> "NestedTensor":
    return NestedTensor(**constructor_kwargs)


class NestedTensor(tp.Tensor):
    """Jagged-layout nested tensor subclass wrapping dense ``_values`` and ``_offsets``."""

    _values: tp.Tensor
    _offsets: tp.Tensor
    _lengths: Optional[tp.Tensor]
    _ragged_idx: int
    _min_seqlen_cache: Optional[int]
    _max_seqlen_cache: Optional[int]
    _B: int

    is_nested = _IS_NESTED_TRUE
    is_quantized = _IS_QUANTIZED_FALSE

    def __init__(
        self,
        values: tp.Tensor,
        offsets: tp.Tensor,
        *,
        lengths: Optional[tp.Tensor] = None,
        _ragged_idx: int = 1,
        _min_seqlen: Optional[int] = None,
        _max_seqlen: Optional[int] = None,
        requires_grad: Optional[bool] = None,
    ) -> None:
        if offsets is None:
            raise ValueError("NestedTensor: offsets must not be None")
        if not isinstance(offsets, tp.Tensor) or offsets.dim() != 1:
            raise RuntimeError("NestedTensor: offsets must be a 1-D tensor")
        if offsets.dtype != tp.int64:
            raise RuntimeError("NestedTensor: offsets must hold 64-bit integers")
        if offsets.size(0) < 1:
            raise RuntimeError("NestedTensor: offsets must have at least 1 entry")
        if isinstance(values, NestedTensor):
            raise ValueError("NestedTensor: values must not be a NestedTensor")
        if values.dim() < 1:
            raise RuntimeError("NestedTensor: values must be at least 1-D")
        if values.device != offsets.device:
            raise RuntimeError(
                f"NestedTensor: values and offsets must be on the same device, "
                f"got {values.device} and {offsets.device}"
            )

        ragged_idx = int(_ragged_idx)
        if ragged_idx < 1 or ragged_idx > values.dim():
            raise ValueError(
                f"NestedTensor: expected 1 <= ragged_idx <= {values.dim()}, "
                f"got {ragged_idx}"
            )

        batch = int(offsets.size(0) - 1)
        if lengths is not None:
            if not isinstance(lengths, tp.Tensor) or lengths.dim() != 1:
                raise RuntimeError("NestedTensor: lengths must be a 1-D tensor")
            if lengths.dtype != tp.int64:
                raise RuntimeError(
                    "NestedTensor: lengths must hold 64-bit integers"
                )
            if int(lengths.size(0)) != batch:
                raise RuntimeError(
                    f"NestedTensor: offsets batch size ({batch}) must match "
                    f"lengths size ({lengths.size(0)})"
                )
            if lengths.device != values.device:
                raise RuntimeError(
                    f"NestedTensor: lengths must be on the same device as values, "
                    f"got {lengths.device} and {values.device}"
                )

        super().__init__(values.detach())
        self._values = values
        self._offsets = offsets
        self._lengths = lengths
        self._ragged_idx = ragged_idx
        self._min_seqlen_cache = int(_min_seqlen) if _min_seqlen is not None else None
        self._max_seqlen_cache = int(_max_seqlen) if _max_seqlen is not None else None
        self._B = batch

        if requires_grad is not None:
            self._values.requires_grad_(bool(requires_grad))

    # ------------------------------------------------------------------
    # Jagged component & metadata accessors
    # ------------------------------------------------------------------

    def values(self) -> tp.Tensor:
        return self._values

    def offsets(self) -> tp.Tensor:
        return self._offsets

    def lengths(self) -> Optional[tp.Tensor]:
        return self._lengths

    def _effective_lengths(self) -> tp.Tensor:
        if self._lengths is not None:
            return self._lengths
        return self._offsets[1:] - self._offsets[:-1]

    def _get_max_seqlen(self) -> int:
        if self._max_seqlen_cache is None:
            if self._B == 0:
                self._max_seqlen_cache = 0
            else:
                self._max_seqlen_cache = int(self._effective_lengths().max().item())
        return self._max_seqlen_cache

    def _get_min_seqlen(self) -> int:
        if self._min_seqlen_cache is None:
            if self._B == 0:
                self._min_seqlen_cache = 0
            else:
                self._min_seqlen_cache = int(self._effective_lengths().min().item())
        return self._min_seqlen_cache

    @property
    def _max_seqlen(self) -> int:
        return self._get_max_seqlen()

    @property
    def _min_seqlen(self) -> int:
        return self._get_min_seqlen()

    @property
    def _maybe_max_seqlen(self) -> Optional[int]:
        return self._max_seqlen_cache

    @property
    def _maybe_min_seqlen(self) -> Optional[int]:
        return self._min_seqlen_cache

    # ------------------------------------------------------------------
    # Core tensor properties
    # ------------------------------------------------------------------

    @property
    def layout(self):
        return tp.jagged

    @property
    def dtype(self):
        return self._values.dtype

    @property
    def device(self):
        return self._values.device

    @property
    def is_cuda(self) -> bool:
        return self._values.device.type == "cuda"

    @property
    def is_cpu(self) -> bool:
        return self._values.device.type == "cpu"

    @property
    def ndim(self) -> int:
        return self._values.dim() + 1

    def dim(self) -> int:
        return self._values.dim() + 1

    def size(self, dim: Optional[int] = None):
        nd = self.dim()
        r = self._ragged_idx - 1
        if dim is None:
            max_len = self._get_max_seqlen()
            vshape = tuple(self._values.shape)
            return (self._B, *vshape[:r], max_len, *vshape[r + 1 :])
        d = _canonicalize_dim(nd, int(dim))
        if d == 0:
            return self._B
        if d == self._ragged_idx:
            return self._get_max_seqlen()
        return self._values.size(d - 1)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.size()

    def numel(self) -> int:
        if self._B == 0:
            return 0
        if self._lengths is None:
            return int(self._values.numel())
        r = self._ragged_idx - 1
        fixed = math.prod(
            int(s) for i, s in enumerate(self._values.shape) if i != r
        )
        return int(self._lengths.sum().item()) * fixed

    def _nested_tensor_size(self) -> tp.Tensor:
        """Returns a 2-D ``[B, R]`` ``int64`` tensor of per-constituent shapes."""
        vdim = self._values.dim()
        if self._B == 0:
            return tp.empty((0, vdim), dtype=tp.int64, device=self.device)
        lens = self._effective_lengths().to(tp.int64)
        r = self._ragged_idx - 1
        cols = []
        for i, extent in enumerate(self._values.shape):
            if i == r:
                cols.append(lens)
            else:
                cols.append(
                    tp.full(
                        (self._B,), int(extent), dtype=tp.int64, device=self.device
                    )
                )
        return tp.stack(cols, dim=1)

    def is_contiguous(self, memory_format=None) -> bool:
        if self._lengths is not None:
            return False
        return bool(self._values.is_contiguous())

    def contiguous(self, memory_format=None) -> "NestedTensor":
        if self._lengths is None and self._values.is_contiguous():
            return self
        if self._lengths is not None:
            parts = self.unbind(0)
            r = self._ragged_idx - 1
            packed = tp.cat(parts, dim=r).contiguous()
            new_offsets = tp.cat(
                [
                    tp.zeros(1, dtype=tp.int64, device=packed.device),
                    self._lengths.cumsum(0),
                ],
                dim=0,
            )
            return NestedTensor(
                packed,
                new_offsets,
                lengths=None,
                _ragged_idx=self._ragged_idx,
                _min_seqlen=self._min_seqlen_cache,
                _max_seqlen=self._max_seqlen_cache,
            )
        return NestedTensor(
            self._values.contiguous(),
            self._offsets,
            lengths=None,
            _ragged_idx=self._ragged_idx,
            _min_seqlen=self._min_seqlen_cache,
            _max_seqlen=self._max_seqlen_cache,
        )

    # ------------------------------------------------------------------
    # Autograd forwarding to ``_values``
    # ------------------------------------------------------------------

    @property
    def requires_grad(self) -> bool:
        return bool(self._values.requires_grad)

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        self._values.requires_grad_(bool(value))

    def requires_grad_(self, requires_grad: bool = True) -> "NestedTensor":
        self._values.requires_grad_(bool(requires_grad))
        return self

    @property
    def grad_fn(self):
        return self._values.grad_fn

    @property
    def is_leaf(self) -> bool:
        return bool(self._values.is_leaf)

    @property
    def grad(self) -> Optional["NestedTensor"]:
        g = self._values.grad
        if g is None:
            return None
        return NestedTensor(
            g,
            self._offsets,
            lengths=self._lengths,
            _ragged_idx=self._ragged_idx,
            _min_seqlen=self._min_seqlen_cache,
            _max_seqlen=self._max_seqlen_cache,
        )

    @grad.setter
    def grad(self, value: Optional[tp.Tensor]) -> None:
        if value is None:
            self._values.grad = None
        elif isinstance(value, NestedTensor):
            self._values.grad = value._values
        else:
            self._values.grad = value

    def retain_grad(self) -> None:
        self._values.retain_grad()

    def backward(
        self,
        gradient: Optional[tp.Tensor] = None,
        retain_graph: Optional[bool] = None,
        create_graph: bool = False,
    ) -> None:
        grad_v = gradient._values if isinstance(gradient, NestedTensor) else gradient
        kwargs: dict[str, Any] = {}
        if retain_graph is not None:
            kwargs["retain_graph"] = retain_graph
        if create_graph:
            kwargs["create_graph"] = create_graph
        if grad_v is not None:
            self._values.backward(grad_v, **kwargs)
        else:
            self._values.backward(**kwargs)

    # ------------------------------------------------------------------
    # Lifecycle / conversion / shape methods
    # ------------------------------------------------------------------

    def detach(self) -> "NestedTensor":
        return NestedTensor(
            self._values.detach(),
            self._offsets,
            lengths=self._lengths,
            _ragged_idx=self._ragged_idx,
            _min_seqlen=self._min_seqlen_cache,
            _max_seqlen=self._max_seqlen_cache,
        )

    def detach_(self) -> "NestedTensor":
        self._values.detach_()
        return self

    def clone(self, memory_format=None) -> "NestedTensor":
        return NestedTensor(
            self._values.clone(),
            self._offsets.clone(),
            lengths=self._lengths.clone() if self._lengths is not None else None,
            _ragged_idx=self._ragged_idx,
            _min_seqlen=self._min_seqlen_cache,
            _max_seqlen=self._max_seqlen_cache,
        )

    def to(self, *args, **kwargs) -> "NestedTensor":
        # Parse target device/dtype/copy/non_blocking without mutating offsets dtype.
        target_device = kwargs.get("device", None)
        target_dtype = kwargs.get("dtype", None)
        non_blocking = bool(kwargs.get("non_blocking", False))
        copy = bool(kwargs.get("copy", False))

        for arg in args:
            if isinstance(arg, tp.Tensor):
                target_device = arg.device
                target_dtype = arg.dtype
            elif isinstance(arg, tp.device) or isinstance(arg, str):
                target_device = tp.device(arg)
            elif isinstance(arg, tp.dtype):
                target_dtype = arg

        if isinstance(target_device, str):
            target_device = tp.device(target_device)

        cur_device = self._values.device
        cur_dtype = self._values.dtype
        same_device = target_device is None or target_device == cur_device
        same_dtype = target_dtype is None or target_dtype == cur_dtype
        if not copy and same_device and same_dtype:
            return self

        to_kwargs: dict[str, Any] = {}
        if target_device is not None:
            to_kwargs["device"] = target_device
        if target_dtype is not None:
            to_kwargs["dtype"] = target_dtype
        if non_blocking:
            to_kwargs["non_blocking"] = non_blocking
        if copy:
            to_kwargs["copy"] = copy

        new_values = self._values.to(**to_kwargs)
        dest_device = new_values.device
        new_offsets = (
            self._offsets
            if self._offsets.device == dest_device
            else self._offsets.to(device=dest_device, non_blocking=non_blocking)
        )
        new_lengths = None
        if self._lengths is not None:
            new_lengths = (
                self._lengths
                if self._lengths.device == dest_device
                else self._lengths.to(device=dest_device, non_blocking=non_blocking)
            )
        return NestedTensor(
            new_values,
            new_offsets,
            lengths=new_lengths,
            _ragged_idx=self._ragged_idx,
            _min_seqlen=self._min_seqlen_cache,
            _max_seqlen=self._max_seqlen_cache,
        )

    def cpu(self) -> "NestedTensor":
        return self.to(device="cpu")

    def cuda(self, device=None) -> "NestedTensor":
        if device is None:
            return self.to(device="cuda")
        if isinstance(device, int):
            return self.to(device=f"cuda:{device}")
        return self.to(device=device)

    def float(self) -> "NestedTensor":
        return self.to(dtype=tp.float32)

    def double(self) -> "NestedTensor":
        return self.to(dtype=tp.float64)

    def half(self) -> "NestedTensor":
        return self.to(dtype=tp.float16)

    def bfloat16(self) -> "NestedTensor":
        return self.to(dtype=tp.bfloat16)

    def int(self) -> "NestedTensor":
        return self.to(dtype=tp.int32)

    def long(self) -> "NestedTensor":
        return self.to(dtype=tp.int64)

    def bool(self) -> "NestedTensor":
        return self.to(dtype=tp.bool)

    def unbind(self, dim: int = 0):
        from .ops import jagged_unbind

        return jagged_unbind(self, dim=dim)

    def chunk(self, chunks: int, dim: int = 0) -> Tuple["NestedTensor", ...]:
        from .ops import jagged_chunk

        return jagged_chunk(self, chunks, dim=dim)

    def split(
        self, split_size_or_sections, dim: int = 0
    ) -> Tuple["NestedTensor", ...]:
        from .ops import jagged_split

        return jagged_split(self, split_size_or_sections, dim=dim)

    def split_with_sizes(
        self, split_sizes: Sequence[int], dim: int = 0
    ) -> Tuple["NestedTensor", ...]:
        from .ops import jagged_split_with_sizes

        return jagged_split_with_sizes(self, split_sizes, dim=dim)

    def to_padded_tensor(
        self, padding: float, output_size: Optional[Sequence[int]] = None
    ) -> tp.Tensor:
        from .ops import jagged_to_padded_tensor

        return jagged_to_padded_tensor(self, padding, output_size=output_size)

    def transpose(self, dim0: int, dim1: int) -> "NestedTensor":
        from .ops import jagged_transpose

        return jagged_transpose(self, dim0, dim1)

    def reshape(self, *shape) -> "NestedTensor":
        from .ops import jagged_view

        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return jagged_view(self, shape, allow_copy=True)

    def view(self, *shape) -> "NestedTensor":
        from .ops import jagged_view

        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return jagged_view(self, shape, allow_copy=False)

    def softmax(self, dim: int, dtype=None) -> "NestedTensor":
        from .ops import jagged_softmax

        return jagged_softmax(self, dim, dtype=dtype, log=False)

    def log_softmax(self, dim: int, dtype=None) -> "NestedTensor":
        from .ops import jagged_softmax

        return jagged_softmax(self, dim, dtype=dtype, log=True)

    def sum(self, dim=None, keepdim: bool = False, *, dtype=None):
        from .ops import jagged_sum

        return jagged_sum(self, dim=dim, keepdim=keepdim, dtype=dtype)

    def mean(self, dim=None, keepdim: bool = False, *, dtype=None):
        from .ops import jagged_mean

        return jagged_mean(self, dim=dim, keepdim=keepdim, dtype=dtype)

    def matmul(self, other):
        from .ops import jagged_matmul

        return jagged_matmul(self, other)

    # ------------------------------------------------------------------
    # Subclass flattening & representation
    # ------------------------------------------------------------------

    def __tensor_flatten__(self):
        names = ["_values", "_offsets"]
        if self._lengths is not None:
            names.append("_lengths")
        meta = {
            "ragged_idx": self._ragged_idx,
            "min_seqlen": self._min_seqlen_cache,
            "max_seqlen": self._max_seqlen_cache,
            "requires_grad": self.requires_grad,
        }
        return names, meta

    @classmethod
    def __tensor_unflatten__(
        cls,
        inner_tensors: dict[str, tp.Tensor],
        meta: dict[str, Any],
        outer_size=None,
        outer_stride=None,
    ) -> "NestedTensor":
        del outer_size, outer_stride
        return cls(
            inner_tensors["_values"],
            inner_tensors["_offsets"],
            lengths=inner_tensors.get("_lengths", None),
            _ragged_idx=meta["ragged_idx"],
            _min_seqlen=meta.get("min_seqlen", None),
            _max_seqlen=meta.get("max_seqlen", None),
            requires_grad=meta.get("requires_grad", None),
        )

    def __repr__(self) -> str:
        r = self._ragged_idx - 1
        vshape = tuple(self._values.shape)
        ragged_sym: Any = (
            f"j({self._max_seqlen_cache})"
            if self._max_seqlen_cache is not None
            else "*"
        )
        size_str = f"({self._B}, " + ", ".join(
            [str(s) for s in vshape[:r]]
            + [str(ragged_sym)]
            + [str(s) for s in vshape[r + 1 :]]
        ) + ")"
        grad_str = ""
        if self.grad_fn is not None:
            grad_str = f", grad_fn={self.grad_fn}"
        elif self.requires_grad:
            grad_str = ", requires_grad=True"
        return (
            f"NestedTensor(size={size_str}, dtype={self.dtype}, "
            f"device={self.device}, layout=jagged{grad_str})"
        )

    # ------------------------------------------------------------------
    # Python function & subclass dispatch hooks
    # ------------------------------------------------------------------

    @classmethod
    def __tensorplay_function__(cls, func, types, args=(), kwargs=None):
        from .ops import handle_jagged_function

        return handle_jagged_function(func, types, args, kwargs or {})

    @classmethod
    def __tensorplay_dispatch__(cls, func, types, args=(), kwargs=None):
        from .ops import handle_jagged_dispatch

        return handle_jagged_dispatch(func, types, args, kwargs or {})


# ----------------------------------------------------------------------
# Construction helpers
# ----------------------------------------------------------------------


def _lengths_to_offsets(lengths: tp.Tensor) -> tp.Tensor:
    lengths = lengths.to(tp.int64)
    return tp.cat(
        [
            tp.zeros(1, dtype=tp.int64, device=lengths.device),
            lengths.cumsum(0),
        ],
        dim=0,
    )


def _infer_ragged_axis(sizes: Sequence[Tuple[int, ...]]) -> int:
    component_dim = len(sizes[0])
    ragged_idx: Optional[int] = None
    for d in range(component_dim):
        if any(size[d] != sizes[0][d] for size in sizes):
            if ragged_idx is None:
                ragged_idx = d + 1
            else:
                raise RuntimeError(
                    "nested tensor construction: the jagged representation "
                    "allows a single ragged axis"
                )
    return 1 if ragged_idx is None else ragged_idx


def jagged_from_list(
    tensors: Sequence[tp.Tensor],
    offsets: Optional[tp.Tensor] = None,
    *,
    dtype=None,
    device=None,
) -> Tuple[NestedTensor, tp.Tensor]:
    """Constructs a jagged ``NestedTensor`` from a non-empty sequence of tensors."""
    tensors = list(tensors)
    if not tensors:
        raise RuntimeError(
            "nested tensor construction: expected a non-empty list of tensors"
        )
    if len({t.dim() for t in tensors}) != 1:
        raise RuntimeError(
            "nested tensor construction: all constituents must have the same "
            "dim()"
        )
    if tensors[0].dim() == 0:
        raise RuntimeError(
            "nested tensor construction: constituents must not be zero-dim"
        )
    sizes = [tuple(int(x) for x in t.shape) for t in tensors]
    ragged_idx = _infer_ragged_axis(sizes)
    values = tp.cat(tensors, dim=ragged_idx - 1)
    if dtype is not None or device is not None:
        to_kwargs: dict[str, Any] = {}
        if device is not None:
            to_kwargs["device"] = device
        if dtype is not None:
            to_kwargs["dtype"] = dtype
        values = values.to(**to_kwargs)

    row_lens = [size[ragged_idx - 1] for size in sizes]
    if offsets is None:
        ragged_lengths = tp.tensor(row_lens, dtype=tp.int64, device=values.device)
        offsets = _lengths_to_offsets(ragged_lengths)
    else:
        offsets = offsets.to(dtype=tp.int64, device=values.device)

    min_seqlen = min(row_lens)
    max_seqlen = max(row_lens)
    nt = NestedTensor(
        values,
        offsets,
        lengths=None,
        _ragged_idx=ragged_idx,
        _min_seqlen=min_seqlen,
        _max_seqlen=max_seqlen,
    )
    return nt, offsets


def jagged_from_dense(
    ts: tp.Tensor, *, dtype=None, device=None
) -> NestedTensor:
    """Converts a dense ``[B, S, ...]`` tensor into a jagged ``NestedTensor``."""
    if ts.dim() < 2:
        raise RuntimeError(
            "as_nested_tensor(): expected the tensor argument to have "
            f"dim() > 1, got {ts.dim()}"
        )
    batch = int(ts.size(0))
    seq_len = int(ts.size(1))
    values = ts.contiguous().reshape(batch * seq_len, *tuple(ts.shape)[2:])
    if dtype is not None or device is not None:
        to_kwargs: dict[str, Any] = {}
        if device is not None:
            to_kwargs["device"] = device
        if dtype is not None:
            to_kwargs["dtype"] = dtype
        values = values.to(**to_kwargs)
    offsets = tp.arange(
        0, batch * seq_len + 1, seq_len, dtype=tp.int64, device=values.device
    )
    return NestedTensor(
        values,
        offsets,
        lengths=None,
        _ragged_idx=1,
        _min_seqlen=seq_len,
        _max_seqlen=seq_len,
    )


def nested_view_from_values_offsets(
    values: tp.Tensor,
    offsets: tp.Tensor,
    *,
    lengths: Optional[tp.Tensor] = None,
    ragged_idx: int = 1,
    min_seqlen: Optional[int] = None,
    max_seqlen: Optional[int] = None,
) -> NestedTensor:
    return NestedTensor(
        values,
        offsets,
        lengths=lengths,
        _ragged_idx=ragged_idx,
        _min_seqlen=min_seqlen,
        _max_seqlen=max_seqlen,
    )


def nested_from_padded(
    padded: tp.Tensor,
    offsets: tp.Tensor,
    *,
    ragged_idx: int = 1,
    min_seqlen: Optional[int] = None,
    max_seqlen: Optional[int] = None,
    total_L: Optional[int] = None,
) -> NestedTensor:
    from .ops import padded_dense_to_jagged

    if ragged_idx > 1:
        padded_work = padded.transpose(ragged_idx, 1).contiguous()
    else:
        padded_work = padded
    values = padded_dense_to_jagged(padded_work, offsets, total_L=total_L)
    if ragged_idx > 1:
        values = values.transpose(ragged_idx - 1, 0)
    return NestedTensor(
        values,
        offsets,
        lengths=None,
        _ragged_idx=ragged_idx,
        _min_seqlen=min_seqlen,
        _max_seqlen=max_seqlen,
    )
