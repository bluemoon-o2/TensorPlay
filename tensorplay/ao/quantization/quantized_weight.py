"""Composable quantized weight tensors for inference.

The classes in this module keep quantized payloads directly on a
``nn.Parameter`` subclass.  A quantized weight therefore stays a single module
parameter that participates in eager operator dispatch, compiled regions,
distributed all-gather hooks and checkpoint serialization without swapping the
owning ``nn.Linear`` module.  The logical shape, dtype and device are exposed
by the wrapper while the payload tensors hold packed codes plus scaling data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import tensorplay as tp
from tensorplay import Tensor, nn
from tensorplay.overrides import redispatch_function

from tensorplay.ao.quantization.quantize_api import register_quantize_module_handler

__all__ = [
    "QuantizedWeightTensor",
    "Int4Tensor",
    "Int8Tensor",
    "Int2Tensor",
    "BinaryTensor",
    "IntxTensor",
    "Float8Tensor",
    "Int8WeightOnlyConfig",
    "Int8DynamicActivationInt8WeightConfig",
    "int8_weight_only",
    "int8_dynamic_activation_int8_weight",
]

_FLOAT_DTYPES = (
    tp.float32,
    tp.float16,
    tp.bfloat16,
    tp.float64,
    tp.float8_e4m3fn,
    tp.float8_e5m2,
    tp.float8_e4m3fnuz,
    tp.float8_e5m2fnuz,
)

_KERNEL_DTYPES = (tp.float32, tp.float16, tp.bfloat16)


def _dtype_by_name(name: str):
    if not isinstance(name, str):
        return name
    return getattr(tp, name)


def _dtype_name(dtype) -> str:
    return getattr(dtype, "name", str(dtype).replace("tensorplay.", ""))


def _logical_dtype_for(weight: Tensor, dtype=None):
    if dtype is not None:
        return dtype
    return weight.dtype if weight.dtype in _FLOAT_DTYPES else tp.float32


def _op_name(func) -> str:
    name = getattr(func, "__name__", func)
    if isinstance(name, str):
        return name.split(".")[0]
    return str(func)


def _contiguous_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    strides = [1] * len(shape)
    running = 1
    for index in range(len(shape) - 1, -1, -1):
        strides[index] = running
        running *= max(1, int(shape[index]))
    return tuple(strides)


def _normalize_shape(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    return tuple(int(value) for value in shape)


def _resolve_view_shape(old_shape: Tuple[int, ...], args) -> Tuple[int, ...]:
    if len(args) == 1 and isinstance(args[0], (tuple, list, tp.Size)):
        dims = tuple(int(value) for value in args[0])
    else:
        dims = tuple(int(value) for value in args)
    total = math.prod(old_shape)
    negative = None
    known = 1
    for index, value in enumerate(dims):
        if value == -1:
            if negative is not None:
                raise RuntimeError("view: only one dimension can be inferred")
            negative = index
        elif value < 0:
            raise RuntimeError("view: invalid shape dimension")
        else:
            known *= value
    if negative is not None:
        if known == 0 or total % known != 0:
            raise RuntimeError(
                f"view: cannot reshape {old_shape} into {dims}"
            )
        resolved = list(dims)
        resolved[negative] = total // known
        dims = tuple(resolved)
    if math.prod(dims) != total:
        raise RuntimeError(f"view: cannot reshape {old_shape} into {dims}")
    return dims


def _parse_to_args(args, kwargs):
    device = kwargs.pop("device", None)
    dtype = kwargs.pop("dtype", None)
    kwargs.pop("non_blocking", None)
    kwargs.pop("copy", None)
    kwargs.pop("memory_format", None)
    if "other" in kwargs:
        other = kwargs.pop("other")
        if isinstance(other, Tensor):
            device = other.device
            dtype = other.dtype
    positional = list(args)
    if len(positional) == 1 and isinstance(positional[0], (tuple, list)):
        positional = list(positional[0]) + positional[1:]
    if positional:
        first = positional[0]
        if first is not None:
            if isinstance(first, tp.dtype):
                if dtype is None:
                    dtype = first
            elif isinstance(first, Tensor):
                device = first.device
                if dtype is None:
                    dtype = first.dtype
            elif isinstance(first, tp.device) or isinstance(first, str) or isinstance(first, int):
                if device is None:
                    device = first
            else:
                raise TypeError(f"to(): unsupported argument {type(first).__name__}")
    if len(positional) >= 2 and positional[1] is not None:
        if not isinstance(positional[1], tp.dtype):
            raise TypeError("to(): dtype must be a dtype")
        if dtype is None:
            dtype = positional[1]
    if kwargs:
        raise TypeError(f"to(): unexpected keyword argument {next(iter(kwargs))!r}")
    return device, dtype


def _is_tracing_tensor(tensor) -> bool:
    if tensor is None:
        return False
    tname = type(tensor).__name__
    if tname in ("FakeTensor", "Proxy", "_ProxyTensor", "FunctionalTensor"):
        return True
    compiler_mod = getattr(tp, "compiler", None)
    is_compiling = getattr(compiler_mod, "is_compiling", None) if compiler_mod is not None else None
    if callable(is_compiling) and is_compiling():
        return True
    try:
        from tensorplay.graph import _utils as _graph_state

        if getattr(_graph_state, "_TRACE_DEPTH", 0) > 0:
            return True
    except Exception:
        pass
    graph_mod = getattr(tp, "graph", None)
    graph_utils = getattr(graph_mod, "_utils", None) if graph_mod is not None else None
    if graph_utils is not None and getattr(graph_utils, "_TRACE_DEPTH", 0) > 0:
        return True
    return bool(getattr(tensor, "is_meta", False))


def _out_dtype_code(dtype) -> int:
    if dtype == tp.float16:
        return 1
    if dtype == tp.bfloat16:
        return 2
    return 0


class QuantizedWeightTensor(nn.Parameter):
    """Base class for inference weights stored in a compressed format.

    Subclasses own one or more payload tensors (packed codes and scaling
    tensors) and expose the dense matrix geometry through ``shape``, ``dtype``
    and ``device``.  The wrapper is an ``nn.Parameter`` so it can replace a
    linear layer's weight directly and still be discovered by module
    traversal, compilation and sharding.
    """

    format: str = "quantized"
    bits: float = 0.0
    _payload_attrs: Tuple[str, ...] = ("_qdata",)

    def __init__(self, *args, **kwargs):  # pragma: no cover - built by factory
        raise TypeError(
            f"{type(self).__name__} is built with from_float() or _from_payload()"
        )

    # -- construction / metadata -------------------------------------------

    @classmethod
    def _from_payload(
        cls,
        payload: dict,
        base_shape: Tuple[int, ...],
        shape: Optional[Tuple[int, ...]] = None,
        dtype=None,
        config: Optional[dict] = None,
        transposed: bool = False,
    ):
        obj = cls.__new__(cls)
        obj._initializing = True
        for name in ("_qdata", "_scale", "_zero", "_act_pre_scale"):
            if name in payload and payload[name] is not None:
                setattr(obj, name, payload[name])
            else:
                setattr(obj, name, None)
        for name in cls._payload_attrs:
            if name not in ("_qdata", "_scale", "_zero", "_act_pre_scale"):
                setattr(obj, name, payload.get(name, None))
        obj._base_shape = _normalize_shape(base_shape)
        obj._shape = (
            _normalize_shape(shape) if shape is not None else obj._base_shape
        )
        obj._logical_dtype = dtype if dtype is not None else tp.float32
        obj._config = dict(config or {})
        obj._transposed = bool(transposed)
        obj._fast_cache = {}
        nn.Parameter.__init__(obj, payload["_qdata"], requires_grad=False)
        obj._initializing = False
        return obj

    def _payload_dict(self) -> dict:
        d = {
            name: getattr(self, name, None)
            for name in self._payload_attrs
            if getattr(self, name, None) is not None
        }
        pre = getattr(self, "_act_pre_scale", None)
        if pre is not None and "_act_pre_scale" not in d:
            d["_act_pre_scale"] = pre
        return d

    def _derive(self, payload: Optional[dict] = None, **meta):
        merged = self._payload_dict()
        if payload:
            merged.update(payload)
        result = type(self)._from_payload(
            merged,
            meta.get("base_shape", self._base_shape),
            meta.get("shape", self._shape),
            meta.get("dtype", self._logical_dtype),
            meta.get("config", self._config),
            meta.get("transposed", self._transposed),
        )
        if hasattr(self, "_fsdp_sharding"):
            result._fsdp_sharding = dict(self._fsdp_sharding)
        return result

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._logical_dtype

    @property
    def device(self):
        return self._qdata.device

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def is_cuda(self) -> bool:
        return self._qdata.is_cuda

    @property
    def is_meta(self) -> bool:
        return self._qdata.is_meta

    @property
    def is_sparse(self) -> bool:
        return False

    @property
    def is_quantized(self) -> bool:
        return False

    @property
    def layout(self):
        return self._qdata.layout

    @property
    def T(self):
        return self.t()

    @property
    def mT(self):
        if self.ndim < 2:
            return self
        return self.transpose(-2, -1)

    @property
    def data(self):
        return self.detach()

    @data.setter
    def data(self, value):
        if getattr(self, "_initializing", False):
            Tensor.data.__set__(self, value)
            return
        if isinstance(value, QuantizedWeightTensor):
            if type(value) is not type(self):
                dense = value.dequantize()
                self._assign_from_dense(dense)
                return
            self._assign_from_other(value)
            return
        if isinstance(value, Tensor):
            self._assign_from_dense(value)
            return
        raise TypeError(
            f"data must be a Tensor or {type(self).__name__}, got "
            f"{type(value).__name__}"
        )

    def _assign_from_other(self, other: "QuantizedWeightTensor") -> None:
        if tuple(other.shape) != tuple(self.shape):
            raise RuntimeError(
                f"cannot assign shape {tuple(other.shape)} to {tuple(self.shape)}"
            )
        can_copy = True
        for name in self._payload_attrs:
            source = getattr(other, name, None)
            target = getattr(self, name, None)
            if source is None:
                continue
            if (
                target is None
                or tuple(target.shape) != tuple(source.shape)
                or target.dtype != source.dtype
                or str(target.device) != str(source.device)
            ):
                can_copy = False
                break
        if can_copy:
            for name in self._payload_attrs:
                source = getattr(other, name, None)
                target = getattr(self, name, None)
                if source is None:
                    setattr(self, name, None)
                else:
                    target.copy_(source)
        else:
            for name in self._payload_attrs:
                setattr(self, name, getattr(other, name, None))
        self._base_shape = other._base_shape
        self._shape = other._shape
        self._logical_dtype = other._logical_dtype
        self._config = dict(other._config)
        self._transposed = other._transposed
        self._copy_act_pre_scale_from(other)
        if hasattr(other, "_fsdp_sharding"):
            self._fsdp_sharding = dict(other._fsdp_sharding)
        Tensor.data.__set__(self, self._qdata)

    def _copy_act_pre_scale_from(self, other: "QuantizedWeightTensor") -> None:
        other_pre = getattr(other, "_act_pre_scale", None)
        self_pre = getattr(self, "_act_pre_scale", None)
        if other_pre is None:
            self._act_pre_scale = None
        elif (
            self_pre is not None
            and tuple(self_pre.shape) == tuple(other_pre.shape)
            and self_pre.dtype == other_pre.dtype
            and str(self_pre.device) == str(other_pre.device)
        ):
            self_pre.copy_(other_pre)
        else:
            self._act_pre_scale = other_pre.detach().clone().to(device=self._qdata.device)

    def _assign_from_dense(self, dense: Tensor) -> None:
        if tuple(dense.shape) != tuple(self._base_shape):
            raise RuntimeError(
                f"expected dense weight shape {self._base_shape}, got {tuple(dense.shape)}"
            )
        rebuilt = type(self).from_float(dense.detach(), **self._config)
        self._assign_from_other(rebuilt)

    def _payload_tensors(self) -> Tuple[Tensor, ...]:
        return tuple(t for t in self._payload_dict().values() if t is not None)

    @property
    def dynamic_activation(self) -> bool:
        return False

    @property
    def payload_tensors(self) -> Tuple[Tensor, ...]:
        return self._payload_tensors()

    @property
    def payload_nbytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self._payload_tensors()))

    @property
    def dense_nbytes(self) -> int:
        return int(math.prod(self._shape) * max(1, int(self.element_size())))

    def numel(self) -> int:
        return int(math.prod(self._shape))

    def nelement(self) -> int:
        return self.numel()

    def dim(self) -> int:
        return len(self._shape)

    def ndimension(self) -> int:
        return len(self._shape)

    def size(self, dim=None):
        if dim is None:
            return self._shape
        dim = int(dim)
        if dim < 0:
            dim += len(self._shape)
        return self._shape[dim]

    def __len__(self) -> int:
        return self._shape[0]

    def stride(self, dim=None):
        strides = _contiguous_strides(self._shape)
        if dim is None:
            return strides
        dim = int(dim)
        if dim < 0:
            dim += self.ndim
        return strides[dim]

    def is_contiguous(self, memory_format=None) -> bool:
        del memory_format
        return True

    def is_floating_point(self) -> bool:
        return self._logical_dtype in _FLOAT_DTYPES

    def element_size(self) -> int:
        return int(tp.empty(0, dtype=self._logical_dtype).element_size())

    def itemsize(self) -> int:
        return self.element_size()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(shape={tuple(self._shape)}, "
            f"dtype={_dtype_name(self._logical_dtype)}, device={self.device}, "
            f"bits={self.bits})"
        )

    # -- flatten / serialization -------------------------------------------

    def __tensor_flatten__(self):
        attrs = [
            name
            for name in self._payload_attrs
            if getattr(self, name, None) is not None
        ]
        ctx = {
            "base_shape": tuple(self._base_shape),
            "shape": tuple(self._shape),
            "dtype": _dtype_name(self._logical_dtype),
            "config": dict(self._config),
            "transposed": bool(self._transposed),
        }
        return attrs, ctx

    @classmethod
    def __tensor_unflatten__(
        cls, inner_tensors, ctx, outer_size=None, outer_stride=None
    ):
        del outer_stride
        payload = {name: inner_tensors.get(name) for name in ("_qdata", "_scale", "_zero")}
        shape = tuple(ctx.get("shape", ctx.get("base_shape")))
        if outer_size is not None and math.prod(tuple(int(v) for v in outer_size)) == math.prod(shape):
            shape = tuple(int(v) for v in outer_size)
        return cls._from_payload(
            payload,
            tuple(ctx["base_shape"]),
            shape,
            _dtype_by_name(ctx["dtype"]),
            dict(ctx.get("config", {})),
            bool(ctx.get("transposed", False)),
        )

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]
        payload = {
            name: tensor.clone() if tensor is not None else None
            for name, tensor in self._payload_dict().items()
        }
        result = self._from_payload(
            payload,
            self._base_shape,
            self._shape,
            self._logical_dtype,
            self._config,
            self._transposed,
        )
        memo[id(self)] = result
        return result

    def __reduce_ex__(self, proto):
        del proto
        payloads = []
        fp8_dtypes = {}
        attr_names = list(self._payload_attrs)
        if getattr(self, "_act_pre_scale", None) is not None and "_act_pre_scale" not in attr_names:
            attr_names.append("_act_pre_scale")
        for idx, name in enumerate(attr_names):
            value = getattr(self, name, None)
            if value is not None and value.dtype in (tp.float8_e4m3fn, tp.float8_e5m2):
                fp8_dtypes[name] = _dtype_name(value.dtype)
                value = value.view(tp.uint8)
            payloads.append(value)
        payloads = tuple(payloads)
        config = {
            key: (_dtype_name(value) if isinstance(value, tp.dtype) else value)
            for key, value in self._config.items()
        }
        if fp8_dtypes:
            config["_fp8_payload_dtypes"] = fp8_dtypes
        if "_act_pre_scale" in attr_names and "_act_pre_scale" not in self._payload_attrs:
            config["_has_act_pre_scale"] = True
        return (
            _rebuild_quantized_weight,
            (
                self.format,
                payloads,
                tuple(self._base_shape),
                tuple(self._shape),
                _dtype_name(self._logical_dtype),
                config,
                bool(self._transposed),
            ),
        )

    # -- dequantization / linear -------------------------------------------

    def _dequantize_canonical(self, out_dtype) -> Tensor:  # pragma: no cover
        raise NotImplementedError

    def dequantize(self, out_dtype=None) -> Tensor:
        target = out_dtype if out_dtype is not None else self._logical_dtype
        dense = self._dequantize_canonical(target)
        if self._transposed:
            dense = dense.t()
        if tuple(dense.shape) != tuple(self._shape):
            dense = dense.reshape(self._shape)
        if dense.dtype != target:
            dense = dense.to(target)
        return dense

    def _canonical_dense(self, out_dtype) -> Tensor:
        return self._dequantize_canonical(out_dtype)

    def _linear(self, input: Tensor, bias: Optional[Tensor] = None) -> Tensor:
        pre = getattr(self, "_act_pre_scale", None)
        if pre is not None:
            input = input * pre.to(device=input.device, dtype=input.dtype)
        if self._transposed or tuple(self._shape) != tuple(self._base_shape):
            dense = self.dequantize(input.dtype)
            out = input @ dense.t().contiguous()
            if bias is not None:
                out = out + bias
            return out
        return self._canonical_linear(input, bias)

    @property
    def act_pre_scale(self) -> Optional[Tensor]:
        return getattr(self, "_act_pre_scale", None)

    @act_pre_scale.setter
    def act_pre_scale(self, value: Optional[Tensor]) -> None:
        self._act_pre_scale = value

    def _canonical_linear(
        self, input: Tensor, bias: Optional[Tensor] = None
    ) -> Tensor:  # pragma: no cover
        dense = self._canonical_dense(input.dtype)
        out = input @ dense.t().contiguous()
        if bias is not None:
            out = out + bias
        return out

    # -- moves / views ------------------------------------------------------

    def _cast_payload(self, device=None, dtype=None):
        target_dtype = dtype if dtype is not None else self._logical_dtype
        if dtype is not None and dtype not in _FLOAT_DTYPES:
            raise TypeError(
                f"quantized weights only support floating logical dtypes, got {dtype}"
            )
        payload = {}
        for name, tensor in self._payload_dict().items():
            if tensor is None:
                payload[name] = None
                continue
            moved = tensor
            if device is not None:
                moved = moved.to(device=device)
            # Packed code tensors keep their storage width; scaling tensors
            # follow the requested compute dtype.
            if (
                dtype is not None
                and name != "_qdata"
                and moved.is_floating_point()
                and moved.dtype not in (tp.float8_e4m3fn, tp.float8_e5m2)
                and not (getattr(self, "format", "") == "nvfp4" and name == "_zero")
                and moved.dtype != dtype
            ):
                moved = moved.to(dtype=dtype)
            payload[name] = moved
        return payload

    def to(self, *args, **kwargs):
        device, dtype = _parse_to_args(args, kwargs)
        if device is None and dtype is None:
            return self
        same_device = device is None or str(self.device) == str(
            tp.device(device) if not isinstance(device, tp.device) else device
        )
        same_dtype = dtype is None or dtype == self._logical_dtype
        if same_device and same_dtype:
            return self
        payload = self._cast_payload(device=device, dtype=dtype)
        return self._derive(
            payload=payload,
            dtype=dtype if dtype is not None else self._logical_dtype,
        )

    def cuda(self, device=None):
        if device is None:
            return self.to("cuda")
        return self.to(device)

    def cpu(self):
        return self.to("cpu")

    def float(self):
        return self.to(tp.float32)

    def half(self):
        return self.to(tp.float16)

    def bfloat16(self):
        return self.to(tp.bfloat16)

    def double(self):
        return self.to(tp.float64)

    def type(self, dtype=None, non_blocking=False, **kwargs):
        del non_blocking, kwargs
        if dtype is None:
            return f"tensorplay.{_dtype_name(self._logical_dtype)}Tensor"
        if isinstance(dtype, str):
            name = dtype.replace("tensorplay.", "").replace("Tensor", "")
            lowered = name.lower()
            mapping = {
                "float": tp.float32,
                "double": tp.float64,
                "half": tp.float16,
                "bfloat16": tp.bfloat16,
            }
            dtype = mapping.get(lowered)
            if dtype is None:
                raise TypeError(f"unsupported dtype string {name!r}")
        return self.to(dtype)

    def requires_grad_(self, requires_grad: bool = True):
        if requires_grad:
            raise RuntimeError(
                "quantized inference weights do not support gradients"
            )
        return self

    def detach(self):
        payload = {
            name: tensor.detach() for name, tensor in self._payload_dict().items()
        }
        return self._derive(payload=payload)

    def clone(self, *args, **kwargs):
        del args, kwargs
        payload = {
            name: tensor.clone() for name, tensor in self._payload_dict().items()
        }
        return self._derive(payload=payload)

    def contiguous(self, *args, **kwargs):
        del args, kwargs
        payload = {}
        changed = False
        for name, tensor in self._payload_dict().items():
            if not tensor.is_contiguous():
                changed = True
                payload[name] = tensor.contiguous()
            else:
                payload[name] = tensor
        if not changed:
            return self
        return self._derive(payload=payload)

    def view(self, *shape, **kwargs):
        if "dtype" in kwargs and kwargs["dtype"] is not None:
            raise NotImplementedError("dtype view is not supported on quantized weights")
        if kwargs:
            raise TypeError(f"view(): unexpected keyword {next(iter(kwargs))!r}")
        new_shape = _resolve_view_shape(self._shape, shape)
        return self._derive(shape=new_shape)

    def reshape(self, *shape, **kwargs):
        return self.view(*shape, **kwargs)

    def as_strided(self, size, stride=None, storage_offset=None, **kwargs):
        del stride, storage_offset, kwargs
        new_shape = _normalize_shape(tuple(size))
        if math.prod(new_shape) != self.numel():
            raise RuntimeError(
                f"as_strided: size {new_shape} does not match numel {self.numel()}"
            )
        return self._derive(shape=new_shape)

    def t(self):
        if self.ndim != 2:
            raise RuntimeError("t() expects a 2-D quantized weight")
        return self._derive(
            shape=(self._shape[1], self._shape[0]),
            transposed=not self._transposed,
        )

    def transpose(self, dim0, dim1):
        dim0 = int(dim0)
        dim1 = int(dim1)
        if dim0 < 0:
            dim0 += self.ndim
        if dim1 < 0:
            dim1 += self.ndim
        if dim0 == dim1:
            return self
        if {dim0, dim1} != {0, 1} or self.ndim != 2:
            shape = list(self._shape)
            shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
            dense = self.dequantize().transpose(dim0, dim1)
            del shape
            return dense
        return self.t()

    def permute(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        normalized = [int(d) + (self.ndim if int(d) < 0 else 0) for d in dims]
        if self.ndim == 2 and tuple(normalized) == (1, 0):
            return self.t()
        if tuple(normalized) == tuple(range(self.ndim)):
            return self
        return self.dequantize().permute(*normalized)

    def narrow(self, dim, start, length):
        dim = int(dim)
        if dim < 0:
            dim += self.ndim
        start = int(start)
        length = int(length)
        if dim < 0 or dim >= self.ndim:
            raise IndexError(f"narrow: dimension {dim} out of range")
        size = self._shape[dim]
        if start < 0:
            start += size
        if length < 0 or start < 0 or start + length > size:
            raise RuntimeError(
                f"narrow: invalid range start={start} length={length} for size={size}"
            )
        if self.ndim != 2 or self._transposed or tuple(self._shape) != tuple(self._base_shape):
            dense = self.dequantize().narrow(dim, start, length)
            if dense.ndim == 2:
                return type(self).from_float(dense, **self._config)
            return dense
        if dim == 0:
            if start == 0 and length == self._base_shape[0]:
                return self._derive()
            result = self._narrow_rows(start, length)
            if result is not None:
                return result
            dense = self.dequantize().narrow(0, start, length)
            return type(self).from_float(dense, **self._config)
        dense = self.dequantize().narrow(1, start, length)
        return type(self).from_float(dense, **self._config)

    def _narrow_rows(self, start: int, length: int):
        """Optional exact row-slice view shared by row-independent formats."""
        return None

    def split(self, split_size, dim=0):
        if isinstance(split_size, (list, tuple)):
            sections = [int(value) for value in split_size]
        else:
            size = int(split_size)
            if size <= 0:
                raise RuntimeError("split: split_size must be positive")
            dim = int(dim)
            if dim < 0:
                dim += self.ndim
            total = self._shape[dim]
            sections = []
            remaining = total
            while remaining > 0:
                sections.append(min(size, remaining))
                remaining -= size
        result = []
        offset = 0
        for section in sections:
            result.append(self.narrow(dim, offset, section))
            offset += section
        return result

    def chunk(self, chunks, dim=0):
        chunks = int(chunks)
        if chunks <= 0:
            raise RuntimeError("chunk: chunks must be positive")
        dim = int(dim)
        if dim < 0:
            dim += self.ndim
        total = self._shape[dim]
        size = (total + chunks - 1) // chunks
        if size == 0:
            return [self.narrow(dim, 0, 0)]
        result = []
        offset = 0
        while offset < total:
            length = min(size, total - offset)
            result.append(self.narrow(dim, offset, length))
            offset += length
        return result

    def slice(self, dim=0, start=None, end=None, step=1):
        if step not in (None, 1):
            dense = self.dequantize().slice(dim, start, end, step)
            if dense.ndim == 2:
                return type(self).from_float(dense, **self._config)
            return dense
        dim = int(dim)
        if dim < 0:
            dim += self.ndim
        size = self._shape[dim]
        begin = 0 if start is None else int(start)
        finish = size if end is None else int(end)
        if begin < 0:
            begin = max(0, begin + size)
        if finish < 0:
            finish = max(0, finish + size)
        begin = min(max(begin, 0), size)
        finish = min(max(finish, begin), size)
        return self.narrow(dim, begin, finish - begin)

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2:
            row, col = key
            full_col = isinstance(col, slice) and col.start is None and col.stop is None and col.step in (None, 1)
            if full_col:
                key = row
            else:
                dense = self.dequantize()
                result = dense[key]
                if isinstance(result, Tensor) and result.ndim == 2:
                    return type(self).from_float(result, **self._config)
                return result
        if isinstance(key, slice):
            start = key.start
            stop = key.stop
            step = key.step if key.step is not None else 1
            return self.slice(0, start, stop, step)
        if isinstance(key, int):
            index = key + self._shape[0] if key < 0 else key
            return self.narrow(0, index, 1).dequantize()[0]
        dense = self.dequantize()[key]
        return dense

    def __matmul__(self, other):
        return _dispatch_mm(self, other)

    def __rmatmul__(self, other):
        return _dispatch_mm(other, self)

    def copy_(self, other, non_blocking=False):
        del non_blocking
        if isinstance(other, QuantizedWeightTensor):
            if type(other) is type(self) and tuple(other.shape) == tuple(self.shape):
                for name in self._payload_attrs:
                    source = getattr(other, name, None)
                    target = getattr(self, name, None)
                    if source is None:
                        continue
                    if target is None or tuple(target.shape) != tuple(source.shape) or target.dtype != source.dtype:
                        setattr(self, name, source.clone())
                    else:
                        target.copy_(source)
                self._base_shape = other._base_shape
                self._shape = other._shape
                self._logical_dtype = other._logical_dtype
                self._config = dict(other._config)
                self._transposed = other._transposed
                self._copy_act_pre_scale_from(other)
                Tensor.data.__set__(self, self._qdata)
                return self
            other = other.dequantize()
        if not isinstance(other, Tensor):
            raise TypeError(f"copy_: expected a Tensor, got {type(other).__name__}")
        if tuple(other.shape) != tuple(self._shape):
            raise RuntimeError(
                f"copy_: shape mismatch {tuple(other.shape)} vs {tuple(self._shape)}"
            )
        rebuilt = type(self).from_float(other.detach(), **self._config)
        for name in self._payload_attrs:
            source = getattr(rebuilt, name, None)
            target = getattr(self, name, None)
            if source is None:
                continue
            if target is None or tuple(target.shape) != tuple(source.shape) or target.dtype != source.dtype:
                setattr(self, name, source.clone())
            else:
                target.copy_(source)
        self._logical_dtype = rebuilt._logical_dtype
        Tensor.data.__set__(self, self._qdata)
        return self

    def pin_memory(self, *args, **kwargs):
        del args, kwargs
        if self.device.type != "cpu":
            return self
        payload = {
            name: tensor.pin_memory() for name, tensor in self._payload_dict().items()
        }
        return self._derive(payload=payload)

    def new_zeros(self, size, dtype=None, device=None, requires_grad=False, layout=None, pin_memory=None):
        del layout, pin_memory, requires_grad
        return tp.zeros(
            tuple(int(v) for v in size),
            dtype=dtype if dtype is not None else self.dtype,
            device=device if device is not None else self.device,
        )

    def new_empty(self, size, dtype=None, device=None, requires_grad=False, layout=None, pin_memory=None):
        del layout, pin_memory, requires_grad
        return tp.empty(
            tuple(int(v) for v in size),
            dtype=dtype if dtype is not None else self.dtype,
            device=device if device is not None else self.device,
        )

    def zeros_like(self, *args, **kwargs):
        dtype = kwargs.get("dtype", self.dtype)
        device = kwargs.get("device", self.device)
        return tp.zeros(tuple(self._shape), dtype=dtype, device=device)

    def empty_like(self, *args, **kwargs):
        dtype = kwargs.get("dtype", self.dtype)
        device = kwargs.get("device", self.device)
        return tp.empty(tuple(self._shape), dtype=dtype, device=device)

    # -- distributed hooks --------------------------------------------------

    def fsdp_shard_param(self, shard_dim=0, rank=0, world_size=1):
        """Return the local row shard stored as the same quantized class.

        The shard keeps the packed payload representation and records the
        original logical geometry so the all-gather hooks can rebuild the
        full weight from packed pieces.
        """
        shard_dim = int(shard_dim)
        world_size = int(world_size)
        rank = int(rank)
        if shard_dim != 0:
            raise NotImplementedError(
                "quantized weight sharding supports row shards (dim=0)"
            )
        if self._transposed or tuple(self._shape) != tuple(self._base_shape):
            dense = self.dequantize()
            shard = dense.chunk(world_size, dim=shard_dim)[rank]
            local = type(self).from_float(shard, **self._config)
            local._fsdp_sharding = {
                "shard_dim": 0,
                "rank": rank,
                "world_size": world_size,
                "orig_shape": tuple(self._shape),
                "orig_base_shape": tuple(self._base_shape),
                "local_rows": tuple(local._shape)[0],
            }
            return local
        orig_shape = tuple(self._shape)
        if world_size <= 1:
            shard = self
            local = self.detach()
        else:
            chunks = self.chunk(world_size, dim=0)
            target_rows = chunks[0].shape[0] if chunks else 0
            if rank < len(chunks):
                selected = chunks[rank]
            else:
                selected = None
            if selected is None or selected.shape[0] < target_rows:
                have = 0 if selected is None else int(selected.shape[0])
                pad_rows = target_rows - have
                zeros = type(self).from_float(
                    tp.zeros(
                        (pad_rows, self._base_shape[1]),
                        dtype=self._logical_dtype,
                        device=self.device,
                    ),
                    **self._config,
                )
                selected = zeros if selected is None else tp.cat([selected, zeros], dim=0)
            local = selected
        local._fsdp_sharding = {
            "shard_dim": 0,
            "rank": rank,
            "world_size": world_size,
            "orig_shape": orig_shape,
            "orig_base_shape": tuple(self._base_shape),
            "local_rows": int(local._shape[0]),
        }
        return local

    def fsdp_update_shard(self, full_param, shard_dim=0, rank=0, world_size=1):
        """Refresh the local shard payload from a gathered full weight."""
        rebuilt = full_param.fsdp_shard_param(shard_dim, rank, world_size)
        self.copy_(rebuilt)
        if hasattr(full_param, "_fsdp_sharding"):
            self._fsdp_sharding = dict(full_param._fsdp_sharding)
        return self

    def fsdp_pre_all_gather(
        self,
        mesh,
        outer_size=None,
        outer_stride=None,
        module=None,
        mp_policy=None,
    ):
        del mesh, outer_size, outer_stride, module
        payload = self._payload_dict()
        sharding = getattr(self, "_fsdp_sharding", None)
        if sharding is not None:
            base_shape = tuple(sharding["orig_base_shape"])
            full_shape = tuple(sharding["orig_shape"])
            world_size = int(sharding["world_size"])
            local_rows = int(self._shape[0])
        else:
            base_shape = tuple(self._base_shape)
            full_shape = tuple(self._shape)
            world_size = 1
            local_rows = int(self._shape[0])
        dtype = None
        if mp_policy is not None:
            dtype = getattr(mp_policy, "param_dtype", None)
        outputs = []
        names = []
        transforms = []
        for name, tensor in payload.items():
            if isinstance(self, Int4Tensor) and name == "_scale":
                value = tensor.permute(1, 0, 2).contiguous()
                tag = "int4_scale"
            elif isinstance(self, Int8Tensor) and name == "_qdata":
                value = tensor.view(tp.int8).contiguous()
                tag = "int8_codes"
            elif isinstance(self, Float8Tensor) and name == "_qdata":
                value = tensor.view(tp.uint8).contiguous()
                tag = "fp8_codes"
            elif tensor.dtype == tp.float8_e4m3fn:
                value = tensor.view(tp.uint8).contiguous()
                tag = "fp8_e4m3"
            elif tensor.dtype == tp.float8_e5m2:
                value = tensor.view(tp.uint8).contiguous()
                tag = "fp8_e5m2"
            elif name == "_zero" and tensor.dim() == 1 and int(tensor.shape[0]) == 1:
                value = tensor.contiguous()
                tag = "global_scalar"
            elif name == "_act_pre_scale":
                value = tensor.contiguous()
                tag = "act_pre_scale"
            else:
                value = tensor.contiguous()
                tag = "plain"
            if (
                dtype is not None
                and value.is_floating_point()
                and value.dtype != dtype
            ):
                value = value.to(dtype)
            outputs.append(value)
            names.append(name)
            transforms.append(tag)
        metadata = {
            "names": tuple(names),
            "transforms": tuple(transforms),
            "base_shape": base_shape,
            "shape": full_shape,
            "dtype": _dtype_name(self._logical_dtype),
            "config": dict(self._config),
            "transposed": bool(self._transposed),
            "sharded": sharding is not None,
            "world_size": world_size,
            "local_rows": local_rows,
        }
        if isinstance(self, Int4Tensor):
            metadata["int4_groups"] = int(self._scale.shape[0])
            metadata["int4_payload_rows"] = int(self._scale.shape[1])
        return tuple(outputs), metadata

    def _fsdp_reassemble_int4(self, outputs, names, transforms, metadata, dtype):
        q_index = names.index("_qdata")
        s_index = names.index("_scale")
        q_value = outputs[q_index]
        scale_value = outputs[s_index]
        base_shape = tuple(metadata["base_shape"])
        world_size = int(metadata.get("world_size", 1))
        payload_rows = int(metadata.get("int4_payload_rows", self._scale.shape[1]))
        groups = int(metadata.get("int4_groups", self._scale.shape[0]))
        local_rows = int(metadata.get("local_rows", base_shape[0]))
        N, K = base_shape
        if world_size <= 1:
            scale_back = scale_value.permute(1, 0, 2)
            return {"_qdata": q_value, "_scale": scale_back}
        if q_value.device.type == "cuda":
            tiles = int(q_value.shape[0]) // world_size
            q_chunks = q_value.reshape(world_size, tiles, *q_value.shape[1:])
            code_parts = [
                Int4Tensor._unpack_cuda_from(q_chunks[r], payload_rows, K)[:local_rows]
                for r in range(world_size)
            ]
        else:
            q_chunks = q_value.reshape(world_size, payload_rows, K // 2)
            code_parts = [
                Int4Tensor._unpack_cpu_from(q_chunks[r], payload_rows, K)[:local_rows]
                for r in range(world_size)
            ]
        codes = tp.cat(code_parts, dim=0)
        scale_chunks = scale_value.reshape(world_size, payload_rows, groups, 2)
        scale_parts = [
            scale_chunks[r].permute(1, 0, 2)[:, :local_rows, :]
            for r in range(world_size)
        ]
        scale = tp.cat(scale_parts, dim=1)
        codes = codes[:N].contiguous()
        scale = scale[:, :N, :].contiguous()
        rebuilt = Int4Tensor._build_from_codes(
            codes,
            scale,
            dict(metadata.get("config", {})),
            dtype,
            N,
            K,
        )
        return {"_qdata": rebuilt._qdata, "_scale": rebuilt._scale}

    def fsdp_post_all_gather(
        self,
        all_gather_outputs,
        metadata,
        param_dtype,
        *,
        out: Optional["QuantizedWeightTensor"] = None,
    ):
        names = metadata["names"]
        transforms = metadata.get("transforms") or tuple(
            "plain" for _ in names
        )
        dtype = _dtype_by_name(metadata["dtype"])
        if param_dtype is not None and isinstance(param_dtype, tp.dtype):
            dtype = param_dtype
        outputs = tuple(all_gather_outputs)
        base_shape = tuple(metadata["base_shape"])
        full_shape = tuple(metadata["shape"])
        config = dict(metadata.get("config", {}))
        if isinstance(self, Int4Tensor):
            payload = self._fsdp_reassemble_int4(
                outputs, names, transforms, metadata, dtype
            )
        else:
            payload = {}
            rows = int(base_shape[0])
            for name, value, tag in zip(names, outputs, transforms):
                if tag == "int8_codes":
                    codes = value
                    if int(codes.shape[0]) > rows:
                        codes = codes.narrow(0, 0, rows)
                    payload[name] = tp._C._make_per_tensor_quantized_tensor(
                        codes.contiguous(), 1.0, 0
                    )
                elif tag == "fp8_codes":
                    fp8_dtype = _dtype_by_name(
                        config.get("dtype", "float8_e4m3fn")
                    )
                    converted = value.view(fp8_dtype)
                    if int(converted.shape[0]) > rows:
                        converted = converted.narrow(0, 0, rows)
                    payload[name] = converted
                elif tag == "fp8_e4m3":
                    converted = value.view(tp.float8_e4m3fn)
                    if int(converted.shape[0]) > rows:
                        converted = converted.narrow(0, 0, rows)
                    payload[name] = converted
                elif tag == "fp8_e5m2":
                    converted = value.view(tp.float8_e5m2)
                    if int(converted.shape[0]) > rows:
                        converted = converted.narrow(0, 0, rows)
                    payload[name] = converted
                elif tag == "global_scalar":
                    payload[name] = value.narrow(0, 0, 1).contiguous()
                elif tag == "act_pre_scale":
                    K_cols = int(base_shape[1])
                    payload[name] = value.narrow(0, 0, K_cols).contiguous()
                else:
                    if int(value.shape[0]) > rows:
                        value = value.narrow(0, 0, rows)
                    payload[name] = value
        for name in ("_qdata", "_scale", "_zero", "_act_pre_scale"):
            payload.setdefault(name, None)
        if out is not None:
            if not isinstance(out, QuantizedWeightTensor):
                raise TypeError(
                    "out must be a QuantizedWeightTensor, got "
                    f"{type(out).__name__}"
                )
            with tp.no_grad():
                out._copy_payload_from_rebuild(payload, metadata, dtype)
            return out, outputs
        rebuilt = type(self)._from_payload(
            payload,
            base_shape,
            full_shape,
            dtype,
            config,
            bool(metadata.get("transposed", False)),
        )
        return rebuilt, outputs

    def _copy_payload_from_rebuild(self, payload, metadata, dtype):
        for name in ("_qdata", "_scale", "_zero"):
            value = payload.get(name)
            if value is None:
                continue
            current = getattr(self, name, None)
            same_meta = (
                current is not None
                and tuple(current.shape) == tuple(value.shape)
                and current.dtype == value.dtype
            )
            if same_meta:
                try:
                    same_storage = (
                        int(current.untyped_storage().data_ptr())
                        == int(value.untyped_storage().data_ptr())
                    )
                except (AttributeError, RuntimeError):
                    same_storage = False
                if not same_storage:
                    current.copy_(value)
            else:
                setattr(self, name, value.clone())
        self._base_shape = tuple(metadata["base_shape"])
        self._shape = tuple(metadata["shape"])
        self._logical_dtype = dtype
        self._config = dict(metadata.get("config", {}))
        self._transposed = bool(metadata.get("transposed", False))
        self._fast_cache = {}
        Tensor.data.__set__(self, self._qdata)

    # -- dispatch -----------------------------------------------------------

    @classmethod
    def __tensorplay_dispatch__(cls, func, types, args, kwargs=None):
        kwargs = dict(kwargs or {})
        op = _op_name(func)
        if op == "linear":
            input = args[0] if args else kwargs.pop("input")
            weight = args[1] if len(args) > 1 else kwargs.pop("weight")
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            if not isinstance(weight, QuantizedWeightTensor):
                # The input may be the quantized wrapper in exotic calls; only
                # weight-side wrapping is meaningful for linear.
                return _dense_redispatch(func, args, kwargs)
            return weight._linear(input, bias)
        if op in ("mm", "matmul"):
            if args:
                left = args[0]
                right = args[1] if len(args) > 1 else kwargs.pop("other")
            else:
                left = kwargs.pop("input")
                right = kwargs.pop("other")
            return _dispatch_mm(left, right)
        if op == "addmm":
            beta = kwargs.pop("beta", args[3] if len(args) > 3 else 1)
            alpha = kwargs.pop("alpha", args[4] if len(args) > 4 else 1)
            input = args[0] if args else kwargs.pop("input")
            mat1 = args[1] if len(args) > 1 else kwargs.pop("mat1")
            mat2 = args[2] if len(args) > 2 else kwargs.pop("mat2")
            product = _dispatch_mm(mat1, mat2)
            if alpha != 1:
                product = product * alpha
            if beta == 0:
                return product
            return input * beta + product
        if op == "cat":
            tensors = args[0] if args else kwargs.pop("tensors")
            dim = args[1] if len(args) > 1 else kwargs.pop("dim", 0)
            return _dispatch_cat(tensors, dim)
        if op == "stack":
            tensors = args[0] if args else kwargs.pop("tensors")
            dim = args[1] if len(args) > 1 else kwargs.pop("dim", 0)
            dense = tp.stack(
                [
                    t.dequantize() if isinstance(t, QuantizedWeightTensor) else t
                    for t in tensors
                ],
                dim=dim,
            )
            return dense
        if op == "clone":
            self = args[0] if args else kwargs.pop("input")
            return self.clone()
        if op == "detach":
            self = args[0] if args else kwargs.pop("input")
            return self.detach()
        if op == "t":
            self = args[0] if args else kwargs.pop("input")
            return self.t()
        if op == "transpose":
            self = args[0] if args else kwargs.pop("input")
            dim0 = args[1] if len(args) > 1 else kwargs.pop("dim0")
            dim1 = args[2] if len(args) > 2 else kwargs.pop("dim1")
            return self.transpose(dim0, dim1)
        if op == "permute":
            self = args[0] if args else kwargs.pop("input")
            dims = args[1:] if len(args) > 1 else kwargs.pop("dims")
            return self.permute(*dims)
        if op == "narrow":
            self = args[0] if args else kwargs.pop("input")
            dim = args[1] if len(args) > 1 else kwargs.pop("dim")
            start = args[2] if len(args) > 2 else kwargs.pop("start")
            length = args[3] if len(args) > 3 else kwargs.pop("length")
            return self.narrow(dim, start, length)
        if op == "slice":
            self = args[0] if args else kwargs.pop("input")
            dim = args[1] if len(args) > 1 else kwargs.pop("dim", 0)
            start = args[2] if len(args) > 2 else kwargs.pop("start", None)
            end = args[3] if len(args) > 3 else kwargs.pop("end", None)
            step = args[4] if len(args) > 4 else kwargs.pop("step", 1)
            return self.slice(dim, start, end, step)
        if op == "split":
            self = args[0] if args else kwargs.pop("input")
            split_size = args[1] if len(args) > 1 else kwargs.pop("split_size")
            dim = args[2] if len(args) > 2 else kwargs.pop("dim", 0)
            return self.split(split_size, dim)
        if op == "chunk":
            self = args[0] if args else kwargs.pop("input")
            chunks = args[1] if len(args) > 1 else kwargs.pop("chunks")
            dim = args[2] if len(args) > 2 else kwargs.pop("dim", 0)
            return self.chunk(chunks, dim)
        if op == "view":
            self = args[0] if args else kwargs.pop("input")
            shape_args = args[1:] if len(args) > 1 else (kwargs.pop("size"),)
            return self.view(*shape_args)
        if op == "reshape":
            self = args[0] if args else kwargs.pop("input")
            shape_args = args[1:] if len(args) > 1 else (kwargs.pop("shape"),)
            return self.reshape(*shape_args)
        if op == "as_strided":
            self = args[0] if args else kwargs.pop("input")
            size = args[1] if len(args) > 1 else kwargs.pop("size")
            stride = args[2] if len(args) > 2 else kwargs.pop("stride", None)
            offset = args[3] if len(args) > 3 else kwargs.pop("storage_offset", None)
            return self.as_strided(size, stride, offset)
        if op in ("zeros_like", "empty_like"):
            self = args[0] if args else kwargs.pop("input")
            dtype = kwargs.get("dtype", self.dtype)
            device = kwargs.get("device", self.device)
            if dtype is None:
                dtype = self.dtype
            if device is None:
                device = self.device
            factory = tp.zeros if op == "zeros_like" else tp.empty
            return factory(tuple(self.shape), dtype=dtype, device=device)
        if op in ("_new_zeros", "new_zeros", "_new_empty", "new_empty"):
            self = args[0] if args else kwargs.pop("self")
            size = args[1] if len(args) > 1 else kwargs.pop("size")
            dtype = kwargs.get("dtype")
            device = kwargs.get("device")
            factory = tp.zeros if "zeros" in op else tp.empty
            return factory(
                tuple(int(v) for v in size),
                dtype=dtype if dtype is not None else self.dtype,
                device=device if device is not None else self.device,
            )
        if op == "_to_copy":
            self = args[0] if args else kwargs.pop("input")
            device = kwargs.pop("device", None)
            dtype = kwargs.pop("dtype", None)
            return self.to(device=device, dtype=dtype)
        if op == "copy_":
            target = args[0] if args else kwargs.pop("input")
            other = args[1] if len(args) > 1 else kwargs.pop("src")
            if isinstance(target, QuantizedWeightTensor):
                return target.copy_(other)
            source = (
                other.dequantize(target.dtype)
                if isinstance(other, QuantizedWeightTensor)
                else other
            )
            return target.copy_(source)
        if op == "dequantize":
            self = args[0] if args else kwargs.pop("input")
            return self.dequantize()
        if op in ("pin_memory", "_pin_memory"):
            self = args[0] if args else kwargs.pop("input")
            return self.pin_memory()
        if op in ("contiguous",):
            self = args[0] if args else kwargs.pop("input")
            return self.contiguous()
        return _dense_redispatch(func, args, kwargs)


def _dense_redispatch(func, args, kwargs):
    def replace(value):
        if isinstance(value, QuantizedWeightTensor):
            return value.dequantize()
        if isinstance(value, (list, tuple)):
            return type(value)(replace(item) for item in value)
        return value

    new_args = tuple(replace(value) for value in args)
    new_kwargs = {key: replace(value) for key, value in kwargs.items()}
    return func(*new_args, **new_kwargs)


def _dispatch_mm(left, right):
    if isinstance(right, QuantizedWeightTensor):
        if right._transposed and tuple(right._shape) == (
            right._base_shape[1],
            right._base_shape[0],
        ):
            return right._transposed_linear(left)
        dense = right.dequantize(left.dtype)
        return tp.matmul(left, dense)
    if isinstance(left, QuantizedWeightTensor):
        if left._transposed and tuple(left._shape) == (
            left._base_shape[1],
            left._base_shape[0],
        ):
            return left._transposed_linear(right)
        dense = left.dequantize(right.dtype)
        return tp.matmul(dense, right)
    raise TypeError("mm: neither operand is a quantized weight")


def _dispatch_cat(tensors, dim):
    tensors = list(tensors)
    if not tensors:
        raise RuntimeError("cat: expected a non-empty tensor sequence")
    first = tensors[0]
    if not isinstance(first, QuantizedWeightTensor):
        return tp.cat(
            [
                t.dequantize() if isinstance(t, QuantizedWeightTensor) else t
                for t in tensors
            ],
            dim=dim,
        )
    cls = type(first)
    for item in tensors:
        if not isinstance(item, QuantizedWeightTensor) or type(item) is not cls:
            raise TypeError("cat: all quantized operands must share a class")
    combined = cls._cat_tensors(tensors, int(dim))
    if combined is not None:
        return combined
    dense = tp.cat([item.dequantize() for item in tensors], dim=int(dim))
    if dense.ndim != 2:
        return dense
    return cls.from_float(dense, **first._config)


# ---------------------------------------------------------------------------
# INT4
# ---------------------------------------------------------------------------


def _cpu_int4_columns() -> int:
    try:
        from tensorplay.backends.cpu import get_cpu_capability

        capability = str(get_cpu_capability()).lower()
    except Exception:
        capability = "avx2"
    if "avx512" in capability:
        return 64
    if "avx2" in capability or "sve256" in capability:
        return 32
    return 16


class Int4Tensor(QuantizedWeightTensor):
    """Group-wise 4-bit weight stored in the native packed layout."""

    format = "int4"
    bits = 4.0
    _payload_attrs = ("_qdata", "_scale")

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        groupsize: int = 128,
        *,
        inner_k_tiles: int = 2,
        dtype=None,
    ) -> "Int4Tensor":
        from tensorplay.ao.quantization.int4_weight_only import (
            _pack_int4_weight,
        )

        if not isinstance(weight, Tensor):
            raise TypeError("Int4Tensor.from_float expects a Tensor")
        if weight.dim() != 2:
            raise ValueError("Int4Tensor expects a 2-D weight")
        if inner_k_tiles != 2:
            raise ValueError("Int4Tensor currently supports inner_k_tiles=2")
        w = weight.detach().contiguous()
        logical_shape = tuple(w.shape)
        rows = logical_shape[0]
        padded_rows = ((rows + 15) // 16) * 16
        if padded_rows != rows:
            w = tp.cat(
                [
                    w,
                    tp.zeros(
                        (padded_rows - rows, logical_shape[1]),
                        dtype=w.dtype,
                        device=w.device,
                    ),
                ],
                dim=0,
            )
        packed, scale_zero = _pack_int4_weight(w, int(groupsize))
        logical_dtype = _logical_dtype_for(weight, dtype)
        if logical_dtype != scale_zero.dtype:
            scale_zero = scale_zero.to(logical_dtype)
        return cls._from_payload(
            {"_qdata": packed, "_scale": scale_zero},
            logical_shape,
            None,
            logical_dtype,
            {"groupsize": int(groupsize)},
            False,
        )

    @property
    def groupsize(self) -> int:
        return int(self._config["groupsize"])

    @property
    def qdata(self):
        return self._qdata

    @property
    def scale_zero(self):
        return self._scale

    def _cast_payload(self, device=None, dtype=None):
        target_device = None
        if device is not None:
            try:
                target_device = (
                    device if isinstance(device, tp.device) else tp.device(device)
                )
            except Exception:
                target_device = None
        cross_device = (
            target_device is not None
            and str(target_device.type) != str(self.device.type)
        )
        if not cross_device:
            return super()._cast_payload(device=device, dtype=dtype)
        codes = self._unpack_codes().to(target_device)
        packed = self._pack_codes(codes, self._base_shape[0], target_device)
        scale = self._scale.to(device=target_device)
        if dtype is not None and scale.dtype != dtype:
            scale = scale.to(dtype=dtype)
        return {"_qdata": packed, "_scale": scale.contiguous()}

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        N, K = self._base_shape
        padded_rows = self._scale.shape[1]
        scale_zero = self._scale.to(out_dtype)
        scale = scale_zero[:, :, 0].t()  # (padded_rows, groups)
        zero = scale_zero[:, :, 1].t()
        groups = scale.shape[1]
        groupsize = self.groupsize
        if self._qdata.device.type == "cuda":
            raw = self._unpack_cuda_codes(padded_rows, K)
        else:
            raw = self._unpack_cpu_codes(padded_rows, K)
        codes = raw.to(out_dtype)
        grouped = codes.reshape(padded_rows, groups, groupsize)
        dense = (
            (grouped - 8.0) * scale.unsqueeze(-1) + zero.unsqueeze(-1)
        ).reshape(padded_rows, K)
        if padded_rows != N:
            dense = dense[:N]
        return dense

    def _unpack_cuda_codes(self, N: int, K: int) -> Tensor:
        return self._unpack_cuda_from(self._qdata, N, K)

    @staticmethod
    def _unpack_cuda_from(qdata: Tensor, N: int, K: int) -> Tensor:
        n_tiles = (N + 7) // 8
        k_super = qdata.shape[1]
        words = qdata.reshape(n_tiles, k_super, 32).to(tp.int32)
        # Split the 32-bit word into eight nibbles ordered by fragment layout.
        nibbles = [((words >> (4 * i)) & 0xF) for i in range(8)]
        stacked = tp.stack(nibbles, dim=0)  # (8, n_tiles, k_super, 32)
        stacked = stacked.reshape(2, 4, n_tiles, k_super, 8, 4)
        # dims: odd, group, n_tiles, k_super, row8, r
        ordered = stacked.permute(2, 4, 3, 1, 5, 0)
        # -> (n_tiles, row8, k_super, group, r, odd)
        padded_k = k_super * 32
        codes = ordered.reshape(n_tiles * 8, padded_k)
        return codes[:N, :K].to(tp.int32)

    def _unpack_cpu_codes(self, N: int, K: int) -> Tensor:
        return self._unpack_cpu_from(self._qdata, N, K)

    @staticmethod
    def _unpack_cpu_from(qdata: Tensor, N: int, K: int) -> Tensor:
        columns = _cpu_int4_columns()
        flat = qdata.reshape(-1)
        blocks = (N + columns - 1) // columns
        aligned_capability = columns in (32, 64)
        chunks = []
        for block in range(blocks):
            first = block * columns
            width = min(columns, N - first)
            if width <= 0:
                continue
            count = width * K // 2
            offset = first * K // 2
            chunk = flat.narrow(0, offset, count).reshape(K, width // 2).t()
            low = (chunk & 0xF).to(tp.int32)
            high = ((chunk >> 4) & 0xF).to(tp.int32)
            if aligned_capability and width == columns:
                block_codes = tp.cat([low, high], dim=0)
            else:
                block_codes = tp.stack([low, high], dim=1).reshape(width, K)
            chunks.append(block_codes)
        if not chunks:
            return tp.empty((0, K), dtype=tp.int32, device=qdata.device)
        return tp.cat(chunks, dim=0)

    def _unpack_codes(self) -> Tensor:
        N, K = self._base_shape
        padded_rows = self._scale.shape[1]
        if self._qdata.device.type == "cuda":
            raw = self._unpack_cuda_codes(padded_rows, K)
        else:
            raw = self._unpack_cpu_codes(padded_rows, K)
        return raw[:N]

    @staticmethod
    def _pack_codes(codes: Tensor, rows: int, device) -> Tensor:
        padded_rows = ((rows + 15) // 16) * 16
        if codes.shape[0] != padded_rows:
            codes = tp.cat(
                [
                    codes,
                    tp.full(
                        (padded_rows - codes.shape[0], codes.shape[1]),
                        8,
                        dtype=tp.int32,
                        device=codes.device,
                    ),
                ],
                dim=0,
            )
        codes = codes.to(tp.int32).contiguous()
        if device.type == "cuda":
            return tp._C._convert_weight_to_int4pack(codes, 2)
        return tp._C._convert_weight_to_int4pack_for_cpu(codes, 2)

    def _packed_scale_zero(self) -> Tensor:
        groups = self._scale.shape[0]
        N = self._base_shape[0]
        return self._scale[:, :N, :].contiguous()

    @classmethod
    def _build_from_codes(cls, codes: Tensor, scale_zero: Tensor, config, dtype, rows: int, cols: int):
        padded_rows = ((rows + 15) // 16) * 16
        if padded_rows != rows:
            groups = scale_zero.shape[0]
            pad = padded_rows - rows
            scale_pad = tp.zeros((groups, pad, 2), dtype=scale_zero.dtype, device=scale_zero.device)
            scale_zero = tp.cat([scale_zero, scale_pad], dim=1)
        packed = cls._pack_codes(
            codes,
            rows,
            codes.device,
        )
        return cls._from_payload(
            {"_qdata": packed, "_scale": scale_zero.contiguous()},
            (rows, cols),
            None,
            dtype,
            config,
            False,
        )

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        batch = tuple(input.shape[:-1])
        K = self._base_shape[1]
        x = input.reshape(-1, K)
        tracing = _is_tracing_tensor(input) or _is_tracing_tensor(self._qdata)
        if not tracing and input.dtype in _KERNEL_DTYPES and input.device == self.device:
            sz = self._scale
            if sz.dtype != input.dtype:
                sz = sz.to(input.dtype)
            if self.device.type == "cuda":
                flat = x.contiguous()
                out = tp._C._weight_int4pack_mm(flat, self._qdata, self.groupsize, sz)
            else:
                out = tp._C._weight_int4pack_mm_for_cpu(
                    x.contiguous(), self._qdata, self.groupsize, sz
                )
        else:
            dense = self._canonical_dense(input.dtype)
            out = x @ dense.t().contiguous()
        if out.shape[-1] != self._base_shape[0]:
            out = out[:, : self._base_shape[0]]
        out = out.reshape(*batch, self._base_shape[0])
        if bias is not None:
            out = out + bias
        return out

    def _narrow_rows(self, start, length):
        codes = self._unpack_codes().narrow(0, start, length).contiguous()
        scale_zero = self._scale.narrow(1, start, length).contiguous()
        return type(self)._build_from_codes(
            codes,
            scale_zero,
            self._config,
            self._logical_dtype,
            length,
            self._base_shape[1],
        )

    @classmethod
    def _cat_tensors(cls, tensors, dim):
        if dim not in (0, -2):
            return None
        first = tensors[0]
        if any(
            tuple(t._base_shape[1:]) != tuple(first._base_shape[1:])
            or t.groupsize != first.groupsize
            or t._logical_dtype != first._logical_dtype
            for t in tensors
        ):
            return None
        codes = tp.cat([t._unpack_codes().contiguous() for t in tensors], dim=0)
        scale_zero = tp.cat(
            [t._scale[:, : t._base_shape[0], :].contiguous() for t in tensors],
            dim=1,
        )
        rows = sum(t._base_shape[0] for t in tensors)
        return cls._build_from_codes(
            codes,
            scale_zero,
            first._config,
            first._logical_dtype,
            rows,
            first._base_shape[1],
        )


# ---------------------------------------------------------------------------
# INT8
# ---------------------------------------------------------------------------


def _quantize_int8_rows(weight: Tensor, eps: float = 1e-8):
    if weight.dim() != 2:
        raise ValueError("INT8 weight quantization expects a 2-D weight")
    w = weight.detach().float().contiguous()
    if w.device.type == "cuda":
        codes, scale = tp._C._quantize_int8_rowwise(w, eps)
        codes = codes.to(tp.int8)
        scale = scale.reshape(-1)
    else:
        absmax = w.abs().amax(dim=-1).clamp(min=eps)
        scale = absmax / 127.0
        if w.numel() >= (1 << 21):
            codes = tp._C.quantize_affine(
                w.reshape(-1, w.shape[1]),
                [1, w.shape[1]],
                scale.unsqueeze(-1),
                None,
                tp.qint8,
                -127,
                127,
            ).to(tp.int8)
        else:
            codes = (
                (w / scale.unsqueeze(-1)).round().clamp(-127, 127).to(tp.int8)
            )
        scale = scale.reshape(-1)
    return codes.contiguous(), scale


class Int8Tensor(QuantizedWeightTensor):
    """Row-wise 8-bit weight with native signed integer matrix products."""

    format = "int8"
    bits = 8.0
    _payload_attrs = ("_qdata", "_scale")

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        *,
        dynamic_activation: bool = False,
        dtype=None,
    ) -> "Int8Tensor":
        if not isinstance(weight, Tensor):
            raise TypeError("Int8Tensor.from_float expects a Tensor")
        codes, scale = _quantize_int8_rows(weight)
        qdata = tp._C._make_per_tensor_quantized_tensor(codes, 1.0, 0)
        logical_dtype = _logical_dtype_for(weight, dtype)
        if scale.dtype != logical_dtype:
            scale = scale.to(logical_dtype)
        return cls._from_payload(
            {"_qdata": qdata, "_scale": scale},
            tuple(weight.shape),
            None,
            logical_dtype,
            {"dynamic_activation": bool(dynamic_activation)},
            False,
        )

    @property
    def dynamic_activation(self) -> bool:
        return bool(self._config.get("dynamic_activation", False))

    @property
    def qdata(self):
        return self._qdata.view(tp.int8)

    @property
    def scale(self):
        return self._scale

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        codes = self._qdata.view(tp.int8).to(out_dtype)
        return codes * self._scale.to(out_dtype).unsqueeze(-1)

    def _narrow_rows(self, start, length):
        q = self._qdata.narrow(0, start, length)
        s = self._scale.narrow(0, start, length)
        payload = {"_qdata": q, "_scale": s}
        return self._derive(payload=payload, base_shape=(length, self._base_shape[1]), shape=(length, self._base_shape[1]))

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        batch = tuple(input.shape[:-1])
        K = self._base_shape[1]
        x = input.reshape(-1, K)
        tracing = _is_tracing_tensor(input) or _is_tracing_tensor(self._qdata)
        if input.dtype in _KERNEL_DTYPES and input.device == self.device:
            if not tracing:
                cache = self._fast_cache
                scale = cache.get("scale_f32")
                if scale is None or scale.device != self._scale.device:
                    scale = self._scale.to(tp.float32).reshape(-1).contiguous()
                    cache["scale_f32"] = scale
                if self.dynamic_activation:
                    from tensorplay.ao.quantization.bitnet import quantize_int8_rowwise

                    x_i8, row_scale = quantize_int8_rowwise(x)
                    codes_t = cache.get("codes_t")
                    if codes_t is None or codes_t.device != self._qdata.device:
                        codes_t = self._qdata.view(tp.int8).contiguous().t()
                        cache["codes_t"] = codes_t
                    integer_out = tp.ops.tp._int_mm(x_i8, codes_t)
                    if (
                        input.device.type == "cuda"
                        and hasattr(tp._C, "_int8_mm_rescale_epilogue")
                    ):
                        out = tp._C._int8_mm_rescale_epilogue(
                            integer_out,
                            row_scale.reshape(-1),
                            scale,
                            bias,
                            _out_dtype_code(input.dtype),
                        )
                        return out.reshape(*batch, self._base_shape[0])
                    out = tp._C._int8_mm_rescale(
                        integer_out,
                        row_scale.to(tp.float32) if row_scale.dtype != tp.float32 else row_scale,
                        scale.unsqueeze(-1),
                    ).to(input.dtype)
                else:
                    qdata_c = cache.get("qdata_c")
                    if qdata_c is None or qdata_c.device != self._qdata.device:
                        qdata_c = self._qdata.contiguous()
                        cache["qdata_c"] = qdata_c
                    out = tp._C._weight_int8pack_mm(x.contiguous(), qdata_c, scale)
            else:
                scale = self._scale.to(tp.float32)
                if self.dynamic_activation:
                    from tensorplay.ao.quantization.bitnet import quantize_int8_rowwise

                    x_i8, row_scale = quantize_int8_rowwise(x)
                    codes = self._qdata.view(tp.int8).contiguous()
                    integer_out = tp.ops.tp._int_mm(x_i8, codes.t())
                    out = tp._C._int8_mm_rescale(
                        integer_out, row_scale, scale.unsqueeze(-1)
                    )
                    out = out.to(input.dtype)
                else:
                    out = tp._C._weight_int8pack_mm(
                        x.contiguous(),
                        self._qdata.contiguous(),
                        scale.reshape(-1),
                    )
        else:
            dense = self.dequantize(input.dtype)
            out = x @ dense.t().contiguous()
        out = out.reshape(*batch, self._base_shape[0])
        if bias is not None:
            out = out + bias
        return out

    @classmethod
    def _cat_tensors(cls, tensors, dim):
        if dim not in (0, -2):
            return None
        if any(tuple(t._base_shape[1:]) != tuple(tensors[0]._base_shape[1:]) for t in tensors):
            return None
        qdata = tp.cat([t._qdata for t in tensors], dim=0)
        scale = tp.cat([t._scale for t in tensors], dim=0)
        base_shape = (sum(t._base_shape[0] for t in tensors), tensors[0]._base_shape[1])
        return cls._from_payload(
            {"_qdata": qdata, "_scale": scale},
            base_shape,
            None,
            tensors[0]._logical_dtype,
            tensors[0]._config,
            False,
        )


# ---------------------------------------------------------------------------
# Low-bit packed formats (INT2, binary, generic n-bit)
# ---------------------------------------------------------------------------


class _PackedGroupwiseTensor(QuantizedWeightTensor):
    _payload_attrs = ("_qdata", "_scale", "_zero")

    @property
    def qdata(self):
        return self._qdata

    def _groupwise_dense(self, codes: Tensor, out_dtype) -> Tensor:
        N, K = self._base_shape
        groupsize = int(self._config["groupsize"])
        groups = K // groupsize
        scale = self._scale.to(out_dtype)
        zero = self._zero.to(out_dtype) if self._zero is not None else 0.0
        grouped = codes.reshape(N, groups, groupsize)
        if isinstance(zero, Tensor):
            dense = ((grouped - zero.unsqueeze(-1)) * scale.unsqueeze(-1))
        else:
            dense = (grouped - zero) * scale.unsqueeze(-1)
        return dense.reshape(N, K)

    def _narrow_rows(self, start, length):
        payload = {
            "_qdata": self._qdata.narrow(0, start, length),
            "_scale": self._scale.narrow(0, start, length),
            "_zero": self._zero.narrow(0, start, length) if self._zero is not None else None,
        }
        return self._derive(
            payload=payload,
            base_shape=(length, self._base_shape[1]),
            shape=(length, self._base_shape[1]),
        )

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        dense = self._canonical_dense(input.dtype)
        out = input @ dense.t().contiguous()
        if bias is not None:
            out = out + bias
        return out

    @classmethod
    def _cat_tensors(cls, tensors, dim):
        if dim not in (0, -2):
            return None
        if any(tuple(t._base_shape[1:]) != tuple(tensors[0]._base_shape[1:]) for t in tensors):
            return None
        qdata = tp.cat([t._qdata for t in tensors], dim=0)
        scale = tp.cat([t._scale for t in tensors], dim=0)
        zero = None
        if any(t._zero is not None for t in tensors):
            zero = tp.cat([t._zero for t in tensors], dim=0)
        base_shape = (sum(t._base_shape[0] for t in tensors), tensors[0]._base_shape[1])
        return cls._from_payload(
            {"_qdata": qdata, "_scale": scale, "_zero": zero},
            base_shape,
            None,
            tensors[0]._logical_dtype,
            tensors[0]._config,
            False,
        )


class Int2Tensor(_PackedGroupwiseTensor):
    """Group-wise 2-bit weight with four codes packed per byte."""

    format = "int2"
    bits = 2.0

    @classmethod
    def from_float(cls, weight: Tensor, groupsize: int = 128, *, dtype=None) -> "Int2Tensor":
        from tensorplay.ao.quantization.int2_weight_only import (
            _quantize_int2_groupwise,
            pack_int2,
        )

        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("Int2Tensor expects a 2-D weight")
        codes, scale, zero = _quantize_int2_groupwise(weight.detach(), int(groupsize))
        packed = pack_int2(codes)
        logical_dtype = _logical_dtype_for(weight, dtype)
        scale = scale.to(logical_dtype)
        zero = zero.to(logical_dtype)
        # Store per-row layout (N, groups) for direct row slicing.
        return cls._from_payload(
            {"_qdata": packed, "_scale": scale, "_zero": zero},
            tuple(weight.shape),
            None,
            logical_dtype,
            {"groupsize": int(groupsize)},
            False,
        )

    @property
    def groupsize(self) -> int:
        return int(self._config["groupsize"])

    @property
    def scale(self):
        return self._scale

    @property
    def zero(self):
        return self._zero

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        from tensorplay.ao.quantization.int2_weight_only import unpack_int2

        N, K = self._base_shape
        codes = unpack_int2(self._qdata, K).to(out_dtype)
        return self._groupwise_dense(codes, out_dtype)


class BinaryTensor(_PackedGroupwiseTensor):
    """One-bit sign weight with a per-row scale."""

    format = "binary"
    bits = 1.0

    @classmethod
    def from_float(cls, weight: Tensor, *, dtype=None) -> "BinaryTensor":
        from tensorplay.ao.quantization.binary import (
            _quantize_binary_weight,
            pack_binary,
        )

        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("BinaryTensor expects a 2-D weight")
        sign_bits, scale = _quantize_binary_weight(weight.detach())
        packed = pack_binary(sign_bits)
        logical_dtype = _logical_dtype_for(weight, dtype)
        scale = scale.to(logical_dtype)
        return cls._from_payload(
            {"_qdata": packed, "_scale": scale, "_zero": None},
            tuple(weight.shape),
            None,
            logical_dtype,
            {},
            False,
        )

    @property
    def groupsize(self) -> int:
        return int(self._scale.shape[-1])

    @property
    def scale(self):
        return self._scale

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        from tensorplay.ao.quantization.binary import unpack_binary

        N, K = self._base_shape
        bits = unpack_binary(self._qdata, K).to(out_dtype)
        codes = bits * 2.0 - 1.0
        return codes * self._scale.to(out_dtype)

    def _groupwise_dense(self, codes, out_dtype):
        return codes * self._scale.to(out_dtype)


class IntxTensor(_PackedGroupwiseTensor):
    """Generic n-bit affine group-wise weight (1 <= bits <= 8)."""

    format = "intx"
    bits = 2.0

    @classmethod
    def from_float(
        cls, weight: Tensor, bits: int = 2, groupsize: int = 128, *, dtype=None
    ) -> "IntxTensor":
        from tensorplay.ao.quantization.intx_weight_only import (
            _quantize_intx_groupwise,
            pack_intx,
        )

        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("IntxTensor expects a 2-D weight")
        bits = int(bits)
        if not (1 <= bits <= 8):
            raise ValueError(f"bits must be in [1, 8], got {bits}")
        codes, scale, zero = _quantize_intx_groupwise(
            weight.detach(), int(groupsize), bits
        )
        packed = pack_intx(codes, bits)
        logical_dtype = _logical_dtype_for(weight, dtype)
        scale = scale.to(logical_dtype)
        zero = zero.to(logical_dtype)
        obj = cls._from_payload(
            {"_qdata": packed, "_scale": scale, "_zero": zero},
            tuple(weight.shape),
            None,
            logical_dtype,
            {"bits": bits, "groupsize": int(groupsize)},
            False,
        )
        obj.bits = float(bits)
        return obj

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

    def _derive(self, payload=None, **meta):
        result = super()._derive(payload=payload, **meta)
        result.bits = float(self._config.get("bits", 2))
        return result

    @classmethod
    def _from_payload(cls, payload, base_shape, shape=None, dtype=None, config=None, transposed=False):
        obj = super()._from_payload(payload, base_shape, shape, dtype, config, transposed)
        obj.bits = float(obj._config.get("bits", 2))
        return obj

    @property
    def qbits(self) -> int:
        return int(self._config["bits"])

    @property
    def groupsize(self) -> int:
        return int(self._config["groupsize"])

    @property
    def scale(self):
        return self._scale

    @property
    def zero(self):
        return self._zero

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        from tensorplay.ao.quantization.intx_weight_only import unpack_intx

        N, K = self._base_shape
        codes = unpack_intx(self._qdata, int(self._config["bits"]), K).to(out_dtype)
        return self._groupwise_dense(codes, out_dtype)


# ---------------------------------------------------------------------------
# FP8
# ---------------------------------------------------------------------------


class Float8Tensor(QuantizedWeightTensor):
    """Row-wise FP8 weight, optionally with dynamic FP8 activations."""

    format = "float8"
    bits = 8.0
    _payload_attrs = ("_qdata", "_scale")

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        dtype: str = "float8_e4m3fn",
        dynamic_activation: bool = False,
        *,
        logical_dtype=None,
    ) -> "Float8Tensor":
        from tensorplay.ao.quantization.float8 import (
            _fp8_dtype,
            _quantize_fp8_rowwise,
        )

        if not isinstance(weight, Tensor) or weight.dim() != 2:
            raise ValueError("Float8Tensor expects a 2-D weight")
        fp8_dtype = _fp8_dtype(dtype)
        codes, scale = _quantize_fp8_rowwise(weight.detach(), fp8_dtype)
        selected = _logical_dtype_for(weight, logical_dtype)
        if scale.dtype != selected:
            scale = scale.to(selected)
        return cls._from_payload(
            {"_qdata": codes, "_scale": scale},
            tuple(weight.shape),
            None,
            selected,
            {"dtype": _dtype_name(fp8_dtype), "dynamic_activation": bool(dynamic_activation)},
            False,
        )

    @property
    def dynamic_activation(self) -> bool:
        return bool(self._config.get("dynamic_activation", False))

    @property
    def fp8_dtype(self):
        return _dtype_by_name(self._config.get("dtype", "float8_e4m3fn"))

    @property
    def qdata(self):
        return self._qdata

    @property
    def scale(self):
        return self._scale

    def _dequantize_canonical(self, out_dtype) -> Tensor:
        return self._qdata.to(out_dtype) * self._scale.to(out_dtype)

    def _narrow_rows(self, start, length):
        payload = {
            "_qdata": self._qdata.narrow(0, start, length),
            "_scale": self._scale.narrow(0, start, length),
        }
        return self._derive(
            payload=payload,
            base_shape=(length, self._base_shape[1]),
            shape=(length, self._base_shape[1]),
        )

    def _canonical_linear(self, input: Tensor, bias=None) -> Tensor:
        batch = tuple(input.shape[:-1])
        K = self._base_shape[1]
        N = self._base_shape[0]
        tracing = _is_tracing_tensor(input) or _is_tracing_tensor(self._qdata)
        if self.dynamic_activation:
            x = input.reshape(-1, K)
            out_dtype = input.dtype if input.dtype in _KERNEL_DTYPES else tp.float32
            if tracing:
                fp8_max = float(tp.finfo(self.fp8_dtype).max)
                x_f = x.to(tp.float32)
                sa = (x_f.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp(min=1e-12)
                qa = (x_f / sa).clamp(-fp8_max, fp8_max).to(self.fp8_dtype)
                qa_deq = qa.to(tp.float32) * sa
                w_deq = self._qdata.to(tp.float32) * self._scale.reshape(N, 1).to(
                    tp.float32
                )
                out = (qa_deq @ w_deq.t()).to(out_dtype)
                if bias is not None:
                    out = out + bias.to(out_dtype)
                return out.reshape(*batch, N)
            from tensorplay.ao.quantization.float8 import _quantize_fp8_rowwise

            qa, sa = _quantize_fp8_rowwise(x, self.fp8_dtype)
            if input.device.type == "cuda":
                cache = self._fast_cache
                w_t = cache.get("w_t")
                if w_t is None or w_t.device != self._qdata.device:
                    w_t = self._qdata.contiguous().t()
                    cache["w_t"] = w_t
                sb = cache.get("scale_row_f32")
                if sb is None or sb.device != self._scale.device:
                    sb = self._scale.reshape(1, N).to(tp.float32).contiguous()
                    cache["scale_row_f32"] = sb
                out = tp._C._scaled_mm(
                    qa, w_t, sa.reshape(-1, 1), sb, bias, None, out_dtype, False
                )
                return out.reshape(*batch, N)
            w_t = self._qdata.contiguous().t()
            out = tp.nn.functional.scaled_mm(
                qa,
                w_t,
                sa.reshape(-1, 1),
                "rowwise",
                self._scale.reshape(1, N).to(tp.float32),
                "rowwise",
                bias=bias,
                output_dtype=out_dtype,
            )
            if out.dim() == 2:
                out = out.reshape(*batch, out.shape[-1])
            return out
        if (
            not tracing
            and input.device.type == "cuda"
            and self._qdata.device.type == "cuda"
            and input.dtype in (tp.bfloat16, tp.float16)
            and self.fp8_dtype in (tp.float8_e4m3fn, tp.float8_e5m2)
            and hasattr(tp._C, "_weight_fp8_mm")
        ):
            cache = self._fast_cache
            scale_1d = cache.get("scale_1d_f32")
            if scale_1d is None or scale_1d.device != self._scale.device:
                scale_1d = self._scale.reshape(-1).to(tp.float32).contiguous()
                cache["scale_1d_f32"] = scale_1d
            qdata_c = cache.get("qdata_c")
            if qdata_c is None or qdata_c.device != self._qdata.device:
                qdata_c = self._qdata.contiguous()
                cache["qdata_c"] = qdata_c
            x = input.reshape(-1, K)
            out = tp._C._weight_fp8_mm(x, qdata_c, scale_1d, bias)
            return out.reshape(*batch, N)
        dense = self._canonical_dense(input.dtype)
        out = input @ dense.t().contiguous()
        if bias is not None:
            out = out + bias
        return out

    @classmethod
    def _cat_tensors(cls, tensors, dim):
        if dim not in (0, -2):
            return None
        if any(tuple(t._base_shape[1:]) != tuple(tensors[0]._base_shape[1:]) for t in tensors):
            return None
        qdata = tp.cat([t._qdata for t in tensors], dim=0)
        scale = tp.cat([t._scale for t in tensors], dim=0)
        base_shape = (sum(t._base_shape[0] for t in tensors), tensors[0]._base_shape[1])
        return cls._from_payload(
            {"_qdata": qdata, "_scale": scale},
            base_shape,
            None,
            tensors[0]._logical_dtype,
            tensors[0]._config,
            False,
        )


# ---------------------------------------------------------------------------
# Rebuild helpers (pickle / weights-only checkpoints)
# ---------------------------------------------------------------------------


_FORMAT_CLASSES = {}


def _register_format(cls):
    _FORMAT_CLASSES[cls.format] = cls
    return cls


for _cls in (
    Int4Tensor,
    Int8Tensor,
    Int2Tensor,
    BinaryTensor,
    IntxTensor,
    Float8Tensor,
):
    _register_format(_cls)


def _rebuild_quantized_weight(
    format_name,
    payloads,
    base_shape,
    shape,
    dtype_name,
    config,
    transposed=False,
):
    cls = _FORMAT_CLASSES.get(format_name)
    if cls is None:
        # Lazily import nextgen formats & semi-structured sparsity formats
        # in case a checkpoint is loaded before those submodules were imported.
        try:
            import tensorplay.ao.quantization.nextgen_formats  # noqa: F401
        except Exception:
            pass
        try:
            import tensorplay.ao.pruning.semi_structured  # noqa: F401
        except Exception:
            pass
        cls = _FORMAT_CLASSES.get(format_name)
    if cls is None:
        raise ValueError(f"unknown quantized weight format {format_name!r}")
    config = dict(config or {})
    fp8_payload_dtypes = config.pop("_fp8_payload_dtypes", None) or {}
    has_act_pre_scale = bool(config.pop("_has_act_pre_scale", False))
    attr_names = list(cls._payload_attrs)
    if has_act_pre_scale and "_act_pre_scale" not in attr_names:
        attr_names.append("_act_pre_scale")
    payload = {
        name: value
        for name, value in zip(attr_names, payloads)
    }
    for name in ("_qdata", "_scale", "_zero", "_act_pre_scale"):
        payload.setdefault(name, None)
    for name, fp8_name in fp8_payload_dtypes.items():
        tensor = payload.get(name)
        if tensor is not None:
            target_dt = _dtype_by_name(fp8_name)
            if tensor.dtype != target_dt:
                payload[name] = tensor.view(target_dt)
    if cls is Float8Tensor:
        fp8_dtype = _dtype_by_name(config.get("dtype", "float8_e4m3fn"))
        qdata = payload.get("_qdata")
        if qdata is not None and qdata.dtype != fp8_dtype:
            payload["_qdata"] = qdata.view(fp8_dtype)
    return cls._from_payload(
        payload,
        tuple(base_shape),
        tuple(shape),
        _dtype_by_name(dtype_name),
        config,
        bool(transposed),
    )


# ---------------------------------------------------------------------------
# INT8 inference configurations
# ---------------------------------------------------------------------------


@dataclass
class Int8WeightOnlyConfig:
    """Configuration for INT8 weight-only inference.

    The default ``tensor_subclass=True`` keeps ``nn.Linear`` in place and
    replaces its weight with :class:`Int8Tensor`.  Setting it to ``False`` uses
    the same parameter representation through a module transform.
    """

    tensor_subclass: bool = True


@dataclass
class Int8DynamicActivationInt8WeightConfig:
    """Configuration for dynamic INT8 activation / INT8 weight inference."""

    tensor_subclass: bool = True


int8_weight_only = Int8WeightOnlyConfig
int8_dynamic_activation_int8_weight = Int8DynamicActivationInt8WeightConfig


@register_quantize_module_handler(Int8WeightOnlyConfig)
def _int8_weight_only_transform(module, config):
    if not isinstance(module, nn.Linear):
        return module
    if not config.tensor_subclass:
        raise ValueError(
            "Int8WeightOnlyConfig requires tensor_subclass=True"
        )
    module.weight = Int8Tensor.from_float(
        module.weight.detach(), dynamic_activation=False
    )
    return module


@register_quantize_module_handler(Int8DynamicActivationInt8WeightConfig)
def _int8_dynamic_activation_transform(module, config):
    if not isinstance(module, nn.Linear):
        return module
    if not config.tensor_subclass:
        raise ValueError(
            "Int8DynamicActivationInt8WeightConfig requires tensor_subclass=True"
        )
    module.weight = Int8Tensor.from_float(
        module.weight.detach(), dynamic_activation=True
    )
    return module


# Give Int4Tensor an explicit helper for deriving a transposed linear product
# without exposing it in the public class surface.
def _transposed_linear(self, input, bias=None):
    if tuple(input.shape[-1:]) == (self._base_shape[1],):
        return self._canonical_linear(input, bias)
    dense = self.dequantize(input.dtype)
    out = tp.matmul(input, dense)
    if bias is not None:
        out = out + bias
    return out


QuantizedWeightTensor._transposed_linear = _transposed_linear

