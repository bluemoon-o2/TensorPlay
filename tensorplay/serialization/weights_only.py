"""Restricted pickle reader used for checkpoint metadata.

Checkpoint files are untrusted input: a pickle stream is a program for the
pickle virtual machine, and the standard ``Unpickler`` will happily run it.
Restricting only ``find_class`` is not enough, because the remaining opcodes
still instantiate arbitrary objects, apply arbitrary state and call any
allowlisted callable with any arguments.

The reader below is an opcode-level interpreter built on the pure-Python
pickle machine. It keeps the standard instructions for plain data (ints,
strings, tuples, lists, dicts) and narrows the ones that can execute code:

* ``GLOBAL``/``STACK_GLOBAL`` resolve through a curated table only;
* ``REDUCE`` may only call a function that was itself admitted by ``GLOBAL``;
* ``NEWOBJ``/``NEWOBJ_EX`` may only create an admitted class or a parameter;
* ``BUILD`` may only fill a tensor, a parameter, an ordered/counted mapping,
  or an admitted type;
* ``APPEND``/``APPENDS`` target plain lists;
* ``SETITEM``/``SETITEMS`` target dict-like containers;
* persistent ids may only name storages.

Full fidelity loading for trusted files is available through the normal
unpickler when a caller explicitly asks for it.
"""

from __future__ import annotations

import pickle
from collections import Counter, OrderedDict, defaultdict


_BLOCKED_MODULES = frozenset({"os", "posix", "nt", "subprocess", "sys"})


def _tp():
    import tensorplay as tp

    return tp


def _numpy():
    try:
        import numpy as np
    except ImportError:
        return None
    return np


class WeightsOnlyUnpickler(pickle._Unpickler):
    """Resolve and run only the globals a checkpoint is allowed to touch."""

    dispatch = pickle._Unpickler.dispatch.copy()

    def __init__(self, file, *, persistent_load, resolve_global, **kwargs):
        super().__init__(file, **kwargs)
        self._persistent_load_fn = persistent_load
        self._resolve_global = resolve_global
        # Objects admitted through GLOBAL, keyed by identity so that REDUCE,
        # NEWOBJ and BUILD can only use what the resolution table returned.
        self._admitted: dict[int, object] = {}
        # Objects explicitly allowlisted by the user via add_safe_globals.
        self._user_admitted: dict[int, object] = {}

    def persistent_load(self, saved_id):
        return self._persistent_load_fn(saved_id)

    # -- global resolution --------------------------------------------------

    def _resolve_with_origin(self, module, name):
        from _compat_pickle import IMPORT_MAPPING, NAME_MAPPING

        if (module, name) in NAME_MAPPING:
            module, name = NAME_MAPPING[(module, name)]
        elif module in IMPORT_MAPPING:
            module = IMPORT_MAPPING[module]
        if module in _BLOCKED_MODULES:
            raise pickle.UnpicklingError(
                f"Unsupported global: GLOBAL {module}.{name} was not allowlisted "
                "(blocked module)"
            )
        resolved = self._resolve_global(module, name)
        if resolved is not None:
            return resolved, False
        from .policy import _get_safe_global

        resolved = _get_safe_global(module, name)
        if resolved is not None:
            return resolved, True
        raise pickle.UnpicklingError(
            f"Unsupported global: GLOBAL {module}.{name} was not allowlisted by "
            "the TensorPlay weights-only loader."
        )

    def find_class(self, module, name):
        resolved, _ = self._resolve_with_origin(module, name)
        return resolved

    def _admit(self, module, name):
        resolved, is_user_safe = self._resolve_with_origin(module, name)
        self._admitted[id(resolved)] = resolved
        if is_user_safe:
            self._user_admitted[id(resolved)] = resolved
        return resolved

    def _read_global(self):
        module = self.readline()[:-1].decode("utf-8")
        name = self.readline()[:-1].decode("utf-8")
        return module, name

    def load_global(self):
        module, name = self._read_global()
        self.append(self._admit(module, name))

    def load_stack_global(self):
        name = self.stack.pop()
        module = self.stack.pop()
        if type(name) is not str or type(module) is not str:
            raise pickle.UnpicklingError(
                "STACK_GLOBAL requires str arguments"
            )
        self.append(self._admit(module, name))

    # -- object construction ------------------------------------------------

    def _is_parameter(self, value) -> bool:
        parameter = getattr(_tp().nn, "Parameter", None)
        return parameter is not None and value is parameter

    def _admitted_value(self, value):
        return self._admitted.get(id(value))

    def load_reduce(self):
        stack = self.stack
        args = stack.pop()
        func = stack[-1]
        if self._admitted_value(func) is None:
            raise pickle.UnpicklingError(
                f"Trying to call reduce for unrecognized function {func!r}"
            )
        stack[-1] = func(*args)

    def load_newobj(self):
        args = self.stack.pop()
        cls = self.stack.pop()
        if self._is_parameter(cls):
            self.append(cls(*args))
            return
        if self._admitted_value(cls) is None or not isinstance(cls, type):
            raise pickle.UnpicklingError(
                f"Can only create new objects for admitted classes, got {cls!r}"
            )
        self.append(cls.__new__(cls, *args))

    def load_newobj_ex(self):
        kwargs = self.stack.pop()
        args = self.stack.pop()
        cls = self.stack.pop()
        if self._is_parameter(cls):
            self.append(cls(*args, **kwargs))
            return
        if self._admitted_value(cls) is None or not isinstance(cls, type):
            raise pickle.UnpicklingError(
                f"Can only create new objects for admitted classes, got {cls!r}"
            )
        self.append(cls.__new__(cls, *args, **kwargs))

    def _tensor_types(self):
        tp = _tp()
        parameter = getattr(tp.nn, "Parameter", None)
        if parameter is None:
            return (tp.Tensor,)
        return (tp.Tensor, parameter)

    @staticmethod
    def _is_internal_storage_type(inst_type: type) -> bool:
        return (
            inst_type.__module__ == "tensorplay.serialization.archive"
            and inst_type.__name__ == "_StorageType"
        )

    def _build_target_allowed(self, inst) -> bool:
        if isinstance(inst, type):
            return False
        tensor_types = self._tensor_types()
        if isinstance(inst, tensor_types):
            return True
        inst_type = type(inst)
        if inst_type is OrderedDict or self._is_internal_storage_type(inst_type):
            return True
        if id(inst_type) in self._user_admitted:
            return True
        np = _numpy()
        if np is not None:
            if inst_type is np.ndarray:
                return True
            if isinstance(inst, np.dtype) and (
                id(np.dtype) in self._admitted
                or id(inst_type) in self._admitted
            ):
                return not inst.hasobject
        return False

    @staticmethod
    def _validate_state_dict(mapping: object, label: str) -> None:
        if not isinstance(mapping, dict):
            raise pickle.UnpicklingError(
                f"Expected dict {label} in BUILD, got {type(mapping)!r}"
            )
        for key in mapping:
            if type(key) is not str:
                raise pickle.UnpicklingError(
                    f"Refusing non-string attribute key {key!r} in weights_only BUILD"
                )
            if key.startswith("__") and key.endswith("__"):
                raise pickle.UnpicklingError(
                    f"Refusing to overwrite dunder attribute {key!r} in weights_only BUILD"
                )

    def load_build(self):
        state = self.stack.pop()
        inst = self.stack[-1]
        if not self._build_target_allowed(inst):
            raise pickle.UnpicklingError(
                "Can only build tensors, parameters, OrderedDict, or user-allowlisted types, "
                f"but got {type(inst)!r}"
            )
        tp = _tp()
        if type(inst) is tp.Tensor:
            if not isinstance(state, tuple):
                raise pickle.UnpicklingError(
                    f"Expected tuple state for Tensor BUILD, got {type(state)!r}"
                )
            inst.set_(*state)
            return
        if self._is_internal_storage_type(type(inst)):
            self._validate_state_dict(state, "state")
            if set(state.keys()) != {"dtype_name"} or type(state["dtype_name"]) is not str:
                raise pickle.UnpicklingError(
                    "Invalid _StorageType state in weights_only BUILD"
                )
            inst.__dict__.update(state)
            return
        np = _numpy()
        if np is not None and isinstance(inst, np.dtype):
            if inst.hasobject:
                raise pickle.UnpicklingError(
                    "Object numpy.dtype is not allowed in weights_only BUILD"
                )
            inst.__setstate__(state)
            if inst.hasobject:
                raise pickle.UnpicklingError(
                    "Object numpy.dtype is not allowed in weights_only BUILD"
                )
            return
        if np is not None and type(inst) is np.ndarray:
            if not isinstance(state, tuple) or len(state) < 5:
                raise pickle.UnpicklingError(
                    "Invalid numpy.ndarray state in weights_only BUILD"
                )
            dtype = state[2]
            if not isinstance(dtype, np.dtype) or dtype.hasobject:
                raise pickle.UnpicklingError(
                    "Object dtype numpy.ndarray is not allowed in weights_only BUILD"
                )
            inst.__setstate__(state)
            if inst.dtype.hasobject:
                raise pickle.UnpicklingError(
                    "Object dtype numpy.ndarray is not allowed in weights_only BUILD"
                )
            return
        if type(inst) is OrderedDict:
            if state:
                self._validate_state_dict(state, "state")
                inst.__dict__.update(state)
            return
        setstate = getattr(inst, "__setstate__", None)
        if setstate is not None:
            setstate(state)
            return
        slotstate = None
        if isinstance(state, tuple) and len(state) == 2:
            state, slotstate = state
        if state:
            self._validate_state_dict(state, "state")
            if not hasattr(inst, "__dict__"):
                raise pickle.UnpicklingError(
                    f"Target {type(inst)!r} has no __dict__ for weights_only BUILD"
                )
            inst.__dict__.update(state)
        if slotstate:
            self._validate_state_dict(slotstate, "slotstate")
            for key, value in slotstate.items():
                setattr(inst, key, value)

    # -- container mutation -------------------------------------------------

    def _check_append_target(self, target):
        if type(target) is not list:
            raise pickle.UnpicklingError(
                f"Can only append to lists, but got {type(target)!r}"
            )

    def _check_setitem_target(self, target):
        if type(target) not in (dict, OrderedDict, Counter):
            raise pickle.UnpicklingError(
                "Can only assign items in a dict, collections.OrderedDict or "
                f"collections.Counter, but got {type(target)!r}"
            )

    def load_append(self):
        item = self.stack.pop()
        target = self.stack[-1]
        self._check_append_target(target)
        target.append(item)

    def load_appends(self):
        items = self.pop_mark()
        target = self.stack[-1]
        self._check_append_target(target)
        target.extend(items)

    def load_setitem(self):
        value = self.stack.pop()
        key = self.stack.pop()
        self._check_setitem_target(self.stack[-1])
        self.stack[-1][key] = value

    def load_setitems(self):
        items = self.pop_mark()
        self._check_setitem_target(self.stack[-1])
        for index in range(0, len(items), 2):
            self.stack[-1][items[index]] = items[index + 1]

    # -- persistent ids -----------------------------------------------------

    def _check_persistent_id(self, saved_id):
        if type(saved_id) is int or type(saved_id) is str:
            # Legacy streams name storages by raw key; modern streams use the
            # ("storage", ...) tuple checked below.
            return
        if type(saved_id) is not tuple or not saved_id:
            raise pickle.UnpicklingError(
                f"persistent id must be a non-empty tuple or int, got {type(saved_id)!r}"
            )
        head = saved_id[0]
        if isinstance(head, bytes):
            head = head.decode("ascii", "replace")
        if head != "storage":
            raise pickle.UnpicklingError(
                f"persistent ids may only name storages, got {head!r}"
            )

    def load_persid(self):
        saved_id = self.readline()[:-1].decode("ascii")
        self._check_persistent_id(saved_id)
        self.append(self.persistent_load(saved_id))

    def load_binpersid(self):
        saved_id = self.stack.pop()
        self._check_persistent_id(saved_id)
        self.append(self.persistent_load(saved_id))

    # -- unsafe / unsupported opcodes ---------------------------------------

    def load_additems(self):
        raise pickle.UnpicklingError(
            "the ADDITEMS opcode is not supported in weights_only mode"
        )

    def load_ext(self):
        raise pickle.UnpicklingError(
            "the EXT opcode is not supported in weights_only mode"
        )

    def load_next_buffer(self):
        raise pickle.UnpicklingError("the NEXT_BUFFER opcode is not supported")

    def load_readonly_buffer(self):
        raise pickle.UnpicklingError("the READONLY_BUFFER opcode is not supported")

    def load_inst(self):
        raise pickle.UnpicklingError("the INST opcode is not supported")

    def load_obj(self):
        raise pickle.UnpicklingError("the OBJ opcode is not supported")


for opcode, handler in (
    (pickle.GLOBAL, WeightsOnlyUnpickler.load_global),
    (pickle.STACK_GLOBAL, WeightsOnlyUnpickler.load_stack_global),
    (pickle.REDUCE, WeightsOnlyUnpickler.load_reduce),
    (pickle.NEWOBJ, WeightsOnlyUnpickler.load_newobj),
    (pickle.NEWOBJ_EX, WeightsOnlyUnpickler.load_newobj_ex),
    (pickle.BUILD, WeightsOnlyUnpickler.load_build),
    (pickle.APPEND, WeightsOnlyUnpickler.load_append),
    (pickle.APPENDS, WeightsOnlyUnpickler.load_appends),
    (pickle.SETITEM, WeightsOnlyUnpickler.load_setitem),
    (pickle.SETITEMS, WeightsOnlyUnpickler.load_setitems),
    (pickle.ADDITEMS, WeightsOnlyUnpickler.load_additems),
    (pickle.EXT1, WeightsOnlyUnpickler.load_ext),
    (pickle.EXT2, WeightsOnlyUnpickler.load_ext),
    (pickle.EXT4, WeightsOnlyUnpickler.load_ext),
    (pickle.NEXT_BUFFER, WeightsOnlyUnpickler.load_next_buffer),
    (pickle.READONLY_BUFFER, WeightsOnlyUnpickler.load_readonly_buffer),
    (pickle.PERSID, WeightsOnlyUnpickler.load_persid),
    (pickle.BINPERSID, WeightsOnlyUnpickler.load_binpersid),
    (pickle.INST, WeightsOnlyUnpickler.load_inst),
    (pickle.OBJ, WeightsOnlyUnpickler.load_obj),
):
    WeightsOnlyUnpickler.dispatch[opcode[0]] = handler


_WeightsOnlyUnpickler = WeightsOnlyUnpickler


class _MetadataObject(dict):
    __hash__ = object.__hash__
    __eq__ = object.__eq__

    def append(self, value):
        pass

    def extend(self, values):
        pass

    def add(self, value):
        pass


class StorageMetadataUnpickler(pickle._Unpickler):
    """Discover storage references without constructing checkpoint objects."""

    _resolve_with_origin = WeightsOnlyUnpickler._resolve_with_origin
    find_class = WeightsOnlyUnpickler.find_class
    load_additems = WeightsOnlyUnpickler.load_additems
    load_ext = WeightsOnlyUnpickler.load_ext
    load_next_buffer = WeightsOnlyUnpickler.load_next_buffer
    load_readonly_buffer = WeightsOnlyUnpickler.load_readonly_buffer

    def __init__(self, file, *, persistent_load, resolve_global, **kwargs):
        super().__init__(file, **kwargs)
        self.persistent_load = persistent_load
        self._resolve_global = resolve_global

    def load_stack_global(self):
        name = self.stack.pop()
        module = self.stack.pop()
        if type(name) is not str or type(module) is not str:
            raise pickle.UnpicklingError("STACK_GLOBAL requires str arguments")
        self.append(self.find_class(module, name))

    def load_reduce(self):
        from codecs import encode

        args = self.stack.pop()
        func = self.stack[-1]
        self.stack[-1] = encode(*args) if func is encode else _MetadataObject()

    def load_newobj(self):
        self.stack.pop()
        self.stack[-1] = _MetadataObject()

    def load_newobj_ex(self):
        self.stack.pop()
        self.stack.pop()
        self.stack[-1] = _MetadataObject()

    def load_build(self):
        self.stack.pop()

    load_obj = WeightsOnlyUnpickler.load_obj
    load_inst = WeightsOnlyUnpickler.load_inst

    dispatch = pickle._Unpickler.dispatch.copy()
    dispatch[pickle.STACK_GLOBAL[0]] = load_stack_global
    dispatch[pickle.REDUCE[0]] = load_reduce
    dispatch[pickle.NEWOBJ[0]] = load_newobj
    dispatch[pickle.NEWOBJ_EX[0]] = load_newobj_ex
    dispatch[pickle.BUILD[0]] = load_build
    dispatch[pickle.OBJ[0]] = load_obj
    dispatch[pickle.INST[0]] = load_inst
    dispatch[pickle.ADDITEMS[0]] = load_additems
    dispatch[pickle.EXT1[0]] = load_ext
    dispatch[pickle.EXT2[0]] = load_ext
    dispatch[pickle.EXT4[0]] = load_ext
    dispatch[pickle.NEXT_BUFFER[0]] = load_next_buffer
    dispatch[pickle.READONLY_BUFFER[0]] = load_readonly_buffer


class _FullUnpickler(pickle.Unpickler):
    """Standard unpickler, used only when a caller disables weight-only mode.

    Known checkpoint globals still go through the resolution table so storage
    markers keep their internal representation; anything else is imported
    normally, which is the whole point of the opt-out.
    """

    def __init__(self, file, *, persistent_load, resolve_global=None, **kwargs):
        super().__init__(file, **kwargs)
        self._persistent_load_fn = persistent_load
        self._resolve_global = resolve_global

    def persistent_load(self, saved_id):
        return self._persistent_load_fn(saved_id)

    def find_class(self, module, name):
        if self._resolve_global is not None:
            try:
                resolved = self._resolve_global(module, name)
            except NotImplementedError:
                resolved = None
            if resolved is not None:
                return resolved
        return super().find_class(module, name)


__all__ = ["WeightsOnlyUnpickler", "StorageMetadataUnpickler"]