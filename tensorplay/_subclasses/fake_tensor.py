"""A tensor that carries no memory: its shape is known, its values are not.

A compiler asks questions of shapes -- how big is this, how is it laid out,
what type is it -- long before anything has been computed, and on a machine
where the answer may not be the answer.  A value traced on one machine, or
before an input is known, cannot be handed those questions directly: running
it would compute something, and running it here would compute the wrong
something.  So a value in that state is described rather than carried: this
module holds that description, the mode that produces it, and the way a
description is told apart from a real value.

The description answers shape questions from a symbolic shape environment, so
two traces of the same computation agree about what is fixed and what is not,
and a guard can be recorded about the part that is not.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import tensorplay as tp

from tensorplay.primitives.common import suggest_memory_format

log = logging.getLogger(__name__)


#: The layouts a tensor can have, as the runtime numbers them.  A value in this
#: module is only ever asked which of these it has, and the number is what the
#: runtime answers in, so the names are here for the code that asks.
class Layout:
    """How a tensor's values sit relative to its shape."""

    Strided = 5
    SparseCOO = 0
    SparseCSR = 1
    SparseCSC = 2
    SparseBSR = 3
    SparseBSC = 4

    @staticmethod
    def is_sparse(layout: int) -> bool:
        return layout != Layout.Strided


#: The layouts that store their values in blocks rather than one per position.
_SPARSE_LAYOUTS = frozenset(
    {Layout.SparseCOO, Layout.SparseCSR, Layout.SparseCSC,
     Layout.SparseBSR, Layout.SparseBSC}
)


def is_sparse_any(t) -> bool:
    """Whether this value is stored sparsely, in any of the sparse layouts."""

    return Layout.is_sparse(t.layout)


def is_sparse_coo(t) -> bool:
    return t.layout == Layout.SparseCOO


def is_sparse_compressed(t) -> bool:
    """Whether the values are behind one or two compressed indices."""

    return t.layout in (
        Layout.SparseCSR,
        Layout.SparseCSC,
        Layout.SparseBSR,
        Layout.SparseBSC,
    )


@dataclasses.dataclass
class TensorMetadata:
    """Everything about a tensor that decides whether two of them are the same.

    Not the values -- a description of a value is not a value, and the whole
    point of this is to name a computation rather than to hold its result.  So
    this is the geometry, the type, the device, and the flags that change what
    reading the values means: whether they are conjugate, negated, quantized,
    or laid out so that reading them in order is not reading them all.
    """

    dtype: Any
    shape: tuple
    stride: tuple
    device: Any
    layout: Any
    memory_format: Any
    storage_offset: Any
    storage_bytes: Any | None
    requires_grad: bool
    is_quantized: bool
    is_conj: bool
    is_neg: bool
    is_inference: bool
    is_sparse: bool
    is_coalesced: bool | None
    dense_dim: int | None
    sparse_dim: int | None

    def _flatten_into(self, result: list, mode, state) -> None:
        """Write this out field by field, turning shapes into hashable text.

        A shape can hold a value that is not yet a number, and hashing that
        directly would hash the symbol rather than what it will be; so the
        fields are handed to the mode, which knows how to write down a value
        that is not settled yet.
        """

        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if isinstance(value, (tuple, list, tp.Size)):
                mode._prep_args_for_hash(result, value, state, [])
            elif isinstance(value, tp.SymInt):
                state.convert_sym_int(result, value)
            else:
                result.append(value)


def _is_nested_tensor(t: Any) -> bool:
    flag = getattr(t, "is_nested", False)
    return bool(flag() if callable(flag) else flag)


def extract_tensor_metadata(t) -> TensorMetadata:
    """The metadata of a tensor, with what does not belong to it removed.

    A description meant for hashing should not carry a field that says where
    the storage happens to start: two tensors with the same values in different
    places are the same computation, and a name that distinguishes them is a
    name that misses.
    """

    layout = t.layout
    nested = _is_nested_tensor(t)
    sparse = (not nested) and is_sparse_any(t)
    # Whether a tensor is contiguous has to be asked with numbers in hand.  A
    # tensor whose shape is not yet a number has no answer to that question,
    # and asking anyway would work it out by arithmetic on symbols -- producing
    # a value that is then thrown away, and producing guards as it went.
    if getattr(t, "_has_symbolic_sizes_strides", False) or sparse or nested:
        memory_format = None
    else:
        memory_format = suggest_memory_format(t)
        if not t.is_contiguous(memory_format=memory_format):
            memory_format = None

    if nested:
        try:
            shape = tuple(t.shape)
        except (TypeError, RuntimeError):
            shape = ()
        stride = ()
        storage_offset = 0
        storage_bytes = None
        is_quantized = False
        is_conj = False
        is_neg = False
        is_inference = bool(getattr(t, "is_inference", False))
        is_sparse = False
    else:
        shape = t.shape
        stride = t.stride() if layout == Layout.Strided else ()
        storage_offset = t.storage_offset()
        # A sparse tensor has no storage of its own to measure.
        storage_bytes = t.untyped_storage().nbytes() if not sparse else None
        is_quantized = t.is_quantized
        is_conj = t.is_conj()
        is_neg = t.is_neg()
        is_inference = t.is_inference
        is_sparse = t.is_sparse

    return TensorMetadata(
        t.dtype,
        shape,
        stride,
        t.device,
        layout,
        memory_format,
        storage_offset,
        storage_bytes,
        t.requires_grad,
        is_quantized,
        is_conj,
        is_neg,
        is_inference,
        is_sparse,
        t.is_coalesced() if is_sparse else None,
        t.dense_dim() if sparse else None,
        t.sparse_dim() if sparse else None,
    )


class FakeTensorMode:
    """A region in which a value is described by a stand-in that holds no data.

    Propagation exists to answer what a computation is shaped like, and
    answering by computing it on real values costs the memory those values
    take -- one region's worth of activations, kept alive for as long as the
    graph that recorded them is read.  Inside this region a value is replaced,
    as soon as it has been computed, by one allocated on the meta device: the
    stand-in carries the geometry, the type and the layout of the value it
    stands for, and no element of it can be read.  A graph propagated here
    therefore describes a computation without ever having held one of its
    results.

    Standing in for what is computed rather than for what is handed in is
    what reaches every value a graph reads: what it reads off its module,
    what it allocates for itself, and what it makes out of a call.  A value
    that is already a stand-in stands for itself.

    Nothing here is allocated where the computation would run, so a caller
    that needs to say where a result would live has to be told: ``device``
    names the device the stand-ins stand for.
    """

    def __init__(self, device: Any = None) -> None:
        self.device = device

    @staticmethod
    def _normalize_device(device: Any) -> Any:
        if isinstance(device, str):
            return tp.device(device)
        return device

    def _meta_device_result(self, result: Any, out_device: Any) -> Any:
        from tensorplay._higher_order_ops._hop_base import mark_fake_tensor

        target_device = (
            self._normalize_device(out_device)
            if out_device is not None
            else self.device
        )
        return mark_fake_tensor(result, target_device)

    def run_call(
        self,
        op: str,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[bool, Any]:
        """Handle device-transfer calls on stand-ins without copying real data.

        Stand-ins live on the meta device while carrying their target device
        in side-table metadata. Executing a device transfer directly would ask
        the runtime to move storage out of meta; instead, the conversion runs
        on meta to preserve shape, dtype, and layout, and the requested device
        is recorded on the resulting stand-in.
        """

        from tensorplay._higher_order_ops._hop_base import stand_in_device

        if not args or not isinstance(args[0], tp.Tensor) or args[0].device.type != "meta":
            return False, None

        inp = args[0]
        inp_device = stand_in_device(inp)
        if inp_device is None:
            inp_device = self.device
        meta_device = tp.device("meta")

        if op == "call_function":
            opname = getattr(target, "_opname", None)
            overload = getattr(target, "_overloadname", None)

            if opname == "to" and overload == "device":
                if len(args) > 1:
                    out_device = args[1] if args[1] is not None else inp_device
                    new_args = (inp, meta_device, *args[2:])
                    result = target(*new_args, **kwargs)
                else:
                    out_device = kwargs.get("device")
                    if out_device is None:
                        out_device = inp_device
                    new_kwargs = dict(kwargs)
                    new_kwargs["device"] = meta_device
                    result = target(*args, **new_kwargs)
                return True, self._meta_device_result(result, out_device)

            if (opname == "to" and overload == "dtype_layout") or (
                opname == "_to_copy" and overload == "default"
            ):
                out_device = kwargs.get("device")
                if out_device is None:
                    out_device = inp_device
                new_kwargs = dict(kwargs)
                if new_kwargs.get("device") is not None:
                    new_kwargs["device"] = meta_device
                if new_kwargs.get("pin_memory"):
                    new_kwargs["pin_memory"] = False
                result = target(*args, **new_kwargs)
                return True, self._meta_device_result(result, out_device)

            if opname == "to" and overload == "other" and len(args) >= 2:
                other = args[1]
                if isinstance(other, tp.Tensor):
                    if other.device.type == "meta":
                        out_device = stand_in_device(other) or inp_device
                        other_meta = other
                    else:
                        out_device = other.device
                        other_meta = self.from_tensor(other)
                    result = target(inp, other_meta, *args[2:], **kwargs)
                    return True, self._meta_device_result(result, out_device)

        elif op == "call_method":
            if target == "to":
                out_device = kwargs.get("device")
                new_args = list(args)
                new_kwargs = dict(kwargs)
                if "device" in new_kwargs and new_kwargs["device"] is not None:
                    new_kwargs["device"] = meta_device
                elif len(new_args) > 1:
                    first = new_args[1]
                    if isinstance(first, (tp.device, str)):
                        out_device = first
                        new_args[1] = meta_device
                    elif isinstance(first, tp.Tensor):
                        if first.device.type == "meta":
                            out_device = stand_in_device(first) or inp_device
                        else:
                            out_device = first.device
                            new_args[1] = self.from_tensor(first)
                if out_device is None:
                    out_device = inp_device
                result = inp.to(*new_args[1:], **new_kwargs)
                return True, self._meta_device_result(result, out_device)

            if target == "cuda":
                dev_arg = args[1] if len(args) > 1 else kwargs.get("device")
                if isinstance(dev_arg, int):
                    out_device = tp.device(f"cuda:{dev_arg}")
                elif dev_arg is not None:
                    out_device = self._normalize_device(dev_arg)
                else:
                    out_device = tp.device("cuda")
                return True, self._meta_device_result(inp.clone(), out_device)

            if target == "cpu":
                return True, self._meta_device_result(inp.clone(), tp.device("cpu"))

        return False, None

    def stand_in(self, value: Any) -> Any:
        """A stand-in for a value the region computed, or for one it was given.

        A value computed out of stand-ins is already on the meta device; it is
        still a description of a value rather than one, and saying so is what
        lets a reader tell it apart from a tensor that really has no memory to
        be read out of.  Anything else is described the way an input is.
        """

        if isinstance(value, tp.Tensor) and value.device.type == "meta":
            from tensorplay._higher_order_ops._hop_base import (
                mark_fake_tensor,
                stand_in_device,
            )

            existing = stand_in_device(value)
            return mark_fake_tensor(
                value, existing if existing is not None else self.device
            )
        return self.from_tensor(value)

    def from_tensor(self, value: Any) -> Any:
        """A stand-in for ``value``, or ``value`` itself if it is not a tensor.

        The layout is carried over as well as the geometry: whether a value
        is contiguous decides whether reshaping it needs a copy, and which
        strides it has decides what reads it satisfy without one.
        """

        if not isinstance(value, tp.Tensor):
            return value
        if value.device.type == "meta" or _is_nested_tensor(value):
            return value
        from tensorplay._higher_order_ops._hop_base import mark_fake_tensor

        shape = [int(size) for size in value.shape]
        stand_in = tp.empty(list(shape), dtype=value.dtype, device="meta")
        strides = [int(stride) for stride in value.stride()]
        if strides != list(stand_in.stride()) or value.storage_offset() != 0:
            stand_in = stand_in.as_strided(
                list(shape), list(strides), int(value.storage_offset())
            )
        # Recorded as a stand-in, so that what reads it can tell it apart from a
        # value that is really on the meta device and holds nothing to describe.
        return mark_fake_tensor(stand_in, value.device if self.device is None else self.device)
