"""State containers and hooks for composable sharding."""

import functools
import warnings
from contextlib import contextmanager
from typing import Any, Iterable

import tensorplay as tp
from tensorplay.autograd import Function, Variable

from .._common_utils import TrainingState, collect_grad_tensors
from ...device_mesh import DeviceMesh
from ...utils import _apply_to_tensors, _to_kwargs
from ._fsdp_common import DataParallelMeshInfo, _cast_fp_tensor, _disable_capture
from ._fsdp_collectives import _current_stream, _wait_event, _wait_stream
from ._fsdp_init import _init_default_mesh, _init_param_group
from ._fsdp_param import FSDPParam, ParamModuleInfo
from ._fsdp_param_group import FSDPCommContext, FSDPParamGroup

__all__ = [
    "FSDPStateContext",
    "FSDPState",
    "RegisterPreBackwardFunction",
    "_get_module_fsdp_state",
    "_register_group_forward_hooks",
]


def _unwrap_local_tensor(value: Any) -> Any:
    """Return local shard for DTensor parameters or the tensor itself otherwise."""
    from tensorplay.graph import Proxy, capture_call

    if isinstance(value, Proxy):
        return capture_call(_unwrap_local_tensor, (value,), {})
    to_local = getattr(value, "to_local", None)
    return to_local() if callable(to_local) else value


_PENDING_COLLECTIVE_WORK: dict[tuple[int, str], tuple[Any, Any, Any]] = {}


def _dtype_to_name(dtype: Any) -> str:
    if dtype is None:
        return ""
    name = str(dtype)
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    return name if hasattr(tp, name) else ""


def _record_pending_collective(
    tensor: tp.Tensor,
    work: Any,
    send_buf: Any = None,
    post_div: Any = None,
) -> None:
    if work is None and post_div is None:
        return
    try:
        tensor._tp_collective_work = work
        tensor._tp_collective_send_buf = send_buf
        if post_div is not None:
            tensor._tp_collective_post_div = post_div
    except AttributeError:
        pass
    try:
        key = (int(tensor.data_ptr()), str(tensor.device))
        _PENDING_COLLECTIVE_WORK[key] = (work, send_buf, post_div)
    except (AttributeError, RuntimeError):
        pass


def _ensure_traceable_collective_ops() -> tuple[Any, Any, Any, Any, Any]:
    """Ensure async functional collective custom operators are registered."""
    from tensorplay.graph.node import register_effectful_op
    from ..._functional_collectives import (
        _all_gather_shape,
        _normalize_reduce_op,
        _reduce_scatter_shape,
        _resolve_group,
    )
    from ... import distributed_core as dist

    if not tp.library.has_op("tp_collectives::wait_tensor"):

        @tp.library.custom_op("tp_collectives::wait_tensor", mutates_args=())
        def _wait_tensor_op(tensor: tp.Tensor) -> tp.Tensor:
            work = getattr(tensor, "_tp_collective_work", None)
            post_div = getattr(tensor, "_tp_collective_post_div", None)
            try:
                key = (int(tensor.data_ptr()), str(tensor.device))
                entry = _PENDING_COLLECTIVE_WORK.pop(key, None)
            except (AttributeError, RuntimeError):
                entry = None
            if entry is not None:
                entry_work, _, entry_div = entry
                if work is None:
                    work = entry_work
                if post_div is None:
                    post_div = entry_div
            if work is not None:
                if work.wait() is False:
                    raise TimeoutError("collective wait timed out")
            for attr in (
                "_tp_collective_work",
                "_tp_collective_send_buf",
                "_tp_collective_post_div",
            ):
                if hasattr(tensor, attr):
                    try:
                        setattr(tensor, attr, None)
                    except AttributeError:
                        pass
            if post_div is not None and post_div != 1:
                tensor = tensor / post_div
            return tensor

        @_wait_tensor_op.register_fake
        def _(tensor: tp.Tensor) -> tp.Tensor:
            return tp.empty_like(tensor)

        def _wait_tensor_backward(ctx: Any, grad: tp.Tensor) -> tp.Tensor:
            del ctx
            return grad

        _wait_tensor_op.register_autograd(_wait_tensor_backward)
        register_effectful_op(_wait_tensor_op)

    wait_op = tp.library.get_op("tp_collectives::wait_tensor")

    if not tp.library.has_op("tp_collectives::all_reduce_async"):

        @tp.library.custom_op("tp_collectives::all_reduce_async", mutates_args=())
        def _all_reduce_async_op(
            tensor_input: tp.Tensor, reduce_op: str, group: str
        ) -> tp.Tensor:
            name, op_int = _normalize_reduce_op(reduce_op)
            if name not in ("sum", "avg"):
                raise ValueError(
                    f"all_reduce_async supports sum and avg, got {name!r}"
                )
            pg = _resolve_group(group)
            output = tensor_input.detach().clone().contiguous()
            work = dist.all_reduce(output, op=op_int, group=pg, async_op=True)
            post_div = max(1, pg.size()) if name == "avg" else None
            _record_pending_collective(output, work, post_div=post_div)
            return output

        @_all_reduce_async_op.register_fake
        def _(tensor_input: tp.Tensor, reduce_op: str, group: str) -> tp.Tensor:
            del reduce_op, group
            return tp.empty_like(tensor_input)

        def _ar_async_setup(ctx: Any, inputs: Any, output: Any) -> None:
            del output
            ctx.reduce_op = inputs[1]
            ctx.group = inputs[2]

        def _ar_async_backward(
            ctx: Any, grad: tp.Tensor
        ) -> tuple[tp.Tensor, None, None]:
            summed = wait_op(_all_reduce_async_op(grad.contiguous(), "sum", ctx.group))
            if ctx.reduce_op == "avg":
                summed = summed / max(1, _resolve_group(ctx.group).size())
            return summed, None, None

        _all_reduce_async_op.register_autograd(
            _ar_async_backward, setup_context=_ar_async_setup
        )
        register_effectful_op(_all_reduce_async_op)

    all_reduce_async_op = tp.library.get_op("tp_collectives::all_reduce_async")

    if not tp.library.has_op("tp_collectives::reduce_scatter_async"):

        @tp.library.custom_op("tp_collectives::reduce_scatter_async", mutates_args=())
        def _reduce_scatter_async_op(
            tensor_input: tp.Tensor, group: str
        ) -> tp.Tensor:
            pg = _resolve_group(group)
            size = pg.size()
            shape = tuple(int(dim) for dim in tensor_input.shape)
            if not shape:
                raise ValueError("reduce_scatter requires a non-scalar input")
            if shape[0] % size:
                raise ValueError(
                    "reduce_scatter requires the leading dimension to divide "
                    "evenly by the group size"
                )
            out = tp.empty(
                _reduce_scatter_shape(shape, size),
                dtype=tensor_input.dtype,
                device=tensor_input.device,
            )
            send_buf = tensor_input.contiguous().reshape(-1)
            work = dist.reduce_scatter_single(
                out,
                send_buf,
                op=dist.ReduceOp.SUM,
                group=pg,
                async_op=True,
            )
            _record_pending_collective(out, work, send_buf=send_buf)
            return out

        @_reduce_scatter_async_op.register_fake
        def _(tensor_input: tp.Tensor, group: str) -> tp.Tensor:
            shape = _reduce_scatter_shape(
                tensor_input.shape, _resolve_group(group).size()
            )
            return tp.empty(
                shape, dtype=tensor_input.dtype, device=tensor_input.device
            )

        def _rs_async_setup(ctx: Any, inputs: Any, output: Any) -> None:
            del output
            ctx.group = inputs[1]

        def _rs_async_backward(
            ctx: Any, grad: tp.Tensor
        ) -> tuple[tp.Tensor, None]:
            ag_op = tp.library.get_op("tp_collectives::all_gather_async")
            return (
                wait_op(ag_op(grad.contiguous(), ctx.group, 1.0, "", "", 1.0)),
                None,
            )

        _reduce_scatter_async_op.register_autograd(
            _rs_async_backward, setup_context=_rs_async_setup
        )
        register_effectful_op(_reduce_scatter_async_op)

    reduce_scatter_async_op = tp.library.get_op("tp_collectives::reduce_scatter_async")

    if not tp.library.has_op("tp_collectives::all_gather_async"):

        @tp.library.custom_op("tp_collectives::all_gather_async", mutates_args=())
        def _all_gather_async_op(
            tensor_input: tp.Tensor,
            group: str,
            divide_factor: float = 1.0,
            reduce_dtype_name: str = "",
            replicate_group: str = "",
            replicate_divide_factor: float = 1.0,
        ) -> tp.Tensor:
            del (
                divide_factor,
                reduce_dtype_name,
                replicate_group,
                replicate_divide_factor,
            )
            pg = _resolve_group(group)
            out = tp.empty(
                _all_gather_shape(tensor_input.shape, pg.size()),
                dtype=tensor_input.dtype,
                device=tensor_input.device,
            )
            send_buf = tensor_input.contiguous()
            work = dist.all_gather_single(out, send_buf, group=pg, async_op=True)
            _record_pending_collective(out, work, send_buf=send_buf)
            return out

        @_all_gather_async_op.register_fake
        def _(
            tensor_input: tp.Tensor,
            group: str,
            divide_factor: float = 1.0,
            reduce_dtype_name: str = "",
            replicate_group: str = "",
            replicate_divide_factor: float = 1.0,
        ) -> tp.Tensor:
            del (
                divide_factor,
                reduce_dtype_name,
                replicate_group,
                replicate_divide_factor,
            )
            shape = _all_gather_shape(
                tensor_input.shape, _resolve_group(group).size()
            )
            return tp.empty(
                shape, dtype=tensor_input.dtype, device=tensor_input.device
            )

        def _ag_async_setup(ctx: Any, inputs: Any, output: Any) -> None:
            del output
            ctx.group = inputs[1]
            ctx.divide_factor = float(inputs[2]) if len(inputs) > 2 else 1.0
            ctx.reduce_dtype_name = str(inputs[3]) if len(inputs) > 3 else ""
            ctx.replicate_group = str(inputs[4]) if len(inputs) > 4 else ""
            ctx.replicate_divide_factor = (
                float(inputs[5]) if len(inputs) > 5 else 1.0
            )
            ctx.input_dtype = inputs[0].dtype

        def _ag_async_backward(
            ctx: Any, grad: tp.Tensor
        ) -> tuple[tp.Tensor, None, None, None, None, None]:
            grad_to_reduce = grad
            if ctx.reduce_dtype_name:
                target_dtype = getattr(tp, ctx.reduce_dtype_name, None)
                if target_dtype is not None and grad_to_reduce.dtype != target_dtype:
                    grad_to_reduce = grad_to_reduce.to(target_dtype)
            scattered = wait_op(
                reduce_scatter_async_op(grad_to_reduce.contiguous(), ctx.group)
            )
            if ctx.divide_factor != 1.0:
                scattered = scattered / ctx.divide_factor
            if ctx.replicate_group:
                scattered = wait_op(
                    all_reduce_async_op(
                        scattered.contiguous(), "sum", ctx.replicate_group
                    )
                )
                if ctx.replicate_divide_factor != 1.0:
                    scattered = scattered / ctx.replicate_divide_factor
            if scattered.dtype != ctx.input_dtype:
                scattered = scattered.to(ctx.input_dtype)
            return scattered, None, None, None, None, None

        _all_gather_async_op.register_autograd(
            _ag_async_backward, setup_context=_ag_async_setup
        )
        register_effectful_op(_all_gather_async_op)

    all_gather_async_op = tp.library.get_op("tp_collectives::all_gather_async")

    if not tp.library.has_op("tp_collectives::fsdp_replicate_sync"):

        @tp.library.custom_op("tp_collectives::fsdp_replicate_sync", mutates_args=())
        def _fsdp_replicate_sync_op(
            tensor_input: tp.Tensor,
            reduce_dtype_name: str = "",
            replicate_group: str = "",
            replicate_divide_factor: float = 1.0,
        ) -> tp.Tensor:
            del reduce_dtype_name, replicate_group, replicate_divide_factor
            return tensor_input

        @_fsdp_replicate_sync_op.register_fake
        def _(
            tensor_input: tp.Tensor,
            reduce_dtype_name: str = "",
            replicate_group: str = "",
            replicate_divide_factor: float = 1.0,
        ) -> tp.Tensor:
            del reduce_dtype_name, replicate_group, replicate_divide_factor
            return tp.empty_like(tensor_input)

        def _rep_sync_setup(ctx: Any, inputs: Any, output: Any) -> None:
            del output
            ctx.reduce_dtype_name = str(inputs[1]) if len(inputs) > 1 else ""
            ctx.replicate_group = str(inputs[2]) if len(inputs) > 2 else ""
            ctx.replicate_divide_factor = (
                float(inputs[3]) if len(inputs) > 3 else 1.0
            )
            ctx.input_dtype = inputs[0].dtype

        def _rep_sync_backward(
            ctx: Any, grad: tp.Tensor
        ) -> tuple[tp.Tensor, None, None, None]:
            grad_to_reduce = grad
            if ctx.reduce_dtype_name:
                target_dtype = getattr(tp, ctx.reduce_dtype_name, None)
                if target_dtype is not None and grad_to_reduce.dtype != target_dtype:
                    grad_to_reduce = grad_to_reduce.to(target_dtype)
            reduced = grad_to_reduce
            if ctx.replicate_group:
                reduced = wait_op(
                    all_reduce_async_op(
                        reduced.contiguous(), "sum", ctx.replicate_group
                    )
                )
                if ctx.replicate_divide_factor != 1.0:
                    reduced = reduced / ctx.replicate_divide_factor
            if reduced.dtype != ctx.input_dtype:
                reduced = reduced.to(ctx.input_dtype)
            return reduced, None, None, None

        _fsdp_replicate_sync_op.register_autograd(
            _rep_sync_backward, setup_context=_rep_sync_setup
        )
        register_effectful_op(_fsdp_replicate_sync_op)

    replicate_sync_op = tp.library.get_op("tp_collectives::fsdp_replicate_sync")
    return (
        all_gather_async_op,
        reduce_scatter_async_op,
        all_reduce_async_op,
        wait_op,
        replicate_sync_op,
    )


class FSDPStateContext:
    def __init__(self) -> None:
        self.states: list[FSDPState] = []
        self.iter_forward_root: FSDPState | None = None
        self.post_backward_final_callback_queued = False
        self.is_last_backward = True
        self.post_optim_event = None
        self.is_root = False


class FSDPState:
    """Per-module communication and parameter state."""

    def __init__(self, module: Any = None) -> None:
        self.module = module
        self._root_modules: tuple[Any, ...] = (module,) if module is not None else ()
        self._state = self
        self._fsdp_state = self
        self._training_state = TrainingState.IDLE
        self._param_group: FSDPParamGroup | None = None
        self._fsdp_param_groups: list[FSDPParamGroup] = []
        self._handle = None
        self._requires_gradient_sync = True
        self._requires_all_reduce = True
        self._reshard_after_forward = True
        self._reshard_after_backward = True
        self._auto_reshard_after_forward: bool | None = True
        self._is_root: bool | None = None
        self._initialized = False
        self._mp_policy = None
        self._forward_hooks_registered = False
        self._pre_forward_handles: list[Any] = []
        self._post_forward_handles: list[Any] = []
        self._root_pre_forward_handles: list[Any] = []
        self._post_backward_final_callback_queued = False
        self._post_optim_event = None
        self._state_ctx = FSDPStateContext()
        self._comm_ctx = FSDPCommContext()
        self._states_to_forward_prefetch: list[FSDPState] = []
        self._states_to_backward_prefetch: list[FSDPState] = []
        self._modules_to_run_forward: set[Any] = set()

    def _get_state_for_module(self, module: Any) -> "FSDPState | None":
        return getattr(module, "_fsdp_state", None)

    def _fsdp_param_group(self) -> FSDPParamGroup:
        if len(self._fsdp_param_groups) > 1:
            raise AssertionError(
                "a single parameter group is required; use _all_param_groups()"
            )
        if self._param_group is None:
            raise RuntimeError("FSDP state has not been initialized")
        return self._param_group

    def _all_param_groups(self) -> list[FSDPParamGroup]:
        if self._fsdp_param_groups:
            return self._fsdp_param_groups
        if self._param_group is not None:
            return [self._param_group]
        if self._initialized:
            return []
        raise RuntimeError("FSDP state has not been initialized")

    def init(
        self,
        modules: Iterable[Any],
        device: Any,
        mp_policy: Any,
        auto_reshard_after_forward: bool,
        shard_placement_fn: Any = None,
        post_forward_mesh_info: DataParallelMeshInfo | None = None,
        reshard_after_forward: Any = True,
        managed_modules: Iterable[Any] | None = None,
    ) -> None:
        modules = tuple(modules)
        if not modules:
            raise ValueError("FSDP state requires at least one root module")
        managed_modules = tuple(
            managed_modules if managed_modules is not None else modules
        )
        self._device = device
        if self.module is None:
            self.module = modules[0]
        self._root_modules = modules
        mesh = getattr(self, "mesh", None)
        if mesh is None:
            mesh = _init_default_mesh()
        self.mesh = mesh
        mesh_info = getattr(self, "mesh_info", None)
        if mesh_info is None:
            mesh_info = DataParallelMeshInfo(mesh, 0)
        module_prefixes: dict[int, str] = {}
        for root_module in modules:
            module_prefixes.update(
                {
                    id(candidate): prefix
                    for prefix, candidate in root_module.named_modules()
                }
            )
        params: list[FSDPParam] = []
        param_infos: dict[int, ParamModuleInfo] = {}
        seen_occurrences: set[tuple[int, str]] = set()
        ignored_params = getattr(self, "ignored_params", set())
        for module in managed_modules:
            for name, param in module.named_parameters(
                recurse=False, remove_duplicate=False
            ):
                if param in ignored_params:
                    continue
                occurrence = (id(module), str(name))
                if occurrence in seen_occurrences:
                    continue
                seen_occurrences.add(occurrence)
                prefix = module_prefixes.get(id(module), "")
                fqn = f"{prefix}.{name}" if prefix else name
                module_info = param_infos.get(id(param))
                if module_info is not None:
                    module_info.shared_modules.append(module)
                    module_info.shared_param_names.append(str(name))
                    continue
                module_info = ParamModuleInfo(module, fqn, str(name))
                param_infos[id(param)] = module_info
                params.append(
                    FSDPParam(
                        param,
                        module_info,
                        mesh_info,
                        post_forward_mesh_info=post_forward_mesh_info,
                        device=device,
                        shard_placement_fn=shard_placement_fn,
                        mp_policy=mp_policy,
                        offload_policy=getattr(self, "offload_policy", None),
                    )
                )
        self._fsdp_param_groups = []
        _init_param_group(
            self,
            params,
            modules,
            mesh_info,
            post_forward_mesh_info,
            device,
            shard_placement_fn,
            mp_policy,
            getattr(self, "offload_policy", None),
            reshard_after_forward,
        )
        self._param_group = (
            self._fsdp_param_groups[0] if self._fsdp_param_groups else None
        )
        self._handle = self._param_group
        self._mp_policy = mp_policy
        self._auto_reshard_after_forward = bool(auto_reshard_after_forward)
        self._reshard_after_forward = post_forward_mesh_info is not None
        for group in self._fsdp_param_groups:
            group._fsdp_state = self
            group._reshard_after_forward_enabled = self._reshard_after_forward
            group._reshard_after_backward_enabled = self._reshard_after_backward
        self._initialized = True
        self._register_hooks(modules)

    def _register_hooks(self, modules: Iterable[Any]) -> None:
        if self._forward_hooks_registered:
            return
        modules = list(modules)
        if len(modules) > 1:
            _register_group_forward_hooks(
                modules,
                self._pre_forward_hook,
                self._post_forward_hook,
                self._modules_to_run_forward,
                self._cast_output_dtype,
            )
        else:
            for module in modules:
                self._pre_forward_handles.append(module.register_forward_pre_hook(
                    self._pre_forward_hook, prepend=True, with_kwargs=True
                ))
                self._post_forward_handles.append(module.register_forward_hook(
                    self._post_forward_hook,
                    with_kwargs=True,
                    always_call=True,
                ))
        self._forward_hooks_registered = True

    def _pre_forward_hook(self, module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return self._pre_forward(module, args, kwargs)

    def _post_forward_hook(self, module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        del kwargs
        return self._post_forward(module, args, output)

    def _root_pre_forward(self, module: Any, args: Any, kwargs: Any) -> tuple[Any, Any]:
        self._lazy_init()
        if self._state_ctx.iter_forward_root is not None:
            return args, kwargs
        self._state_ctx.iter_forward_root = self
        post_optim_event = self._state_ctx.post_optim_event
        if post_optim_event is None:
            post_optim_event = self._post_optim_event
        if post_optim_event is not None:
            groups = self._all_param_groups()
            if groups:
                groups[0]._wait_all_gather_streams_on_event(post_optim_event)
            else:
                _wait_event(post_optim_event, self._comm_ctx.all_gather_copy_in_stream)
                _wait_event(post_optim_event, self._comm_ctx.all_gather_stream)
            self._state_ctx.post_optim_event = None
            self._post_optim_event = None
        else:
            comm_ctx = self._comm_ctx
            groups = self._all_param_groups()
            device = groups[0].device if groups else self._device
            current_stream = _current_stream(device)
            _wait_stream(comm_ctx.all_gather_copy_in_stream, current_stream)
            _wait_stream(comm_ctx.all_gather_stream, current_stream)
        groups = self._all_param_groups()
        device = groups[0].device if groups else self._device
        device_type = str(getattr(device, "type", device)).split(":", 1)[0].lower()
        if device_type in {"cuda", "hpu", "xpu", "mtia"} and (args or kwargs):
            args_tuple, kwargs_tuple = _to_kwargs(args, kwargs, device, False)
            args = args_tuple[0]
            kwargs = kwargs_tuple[0]
        return args, kwargs

    def _lazy_init(self) -> None:
        if self._is_root is not None:
            return
        self._is_root = True
        self._state_ctx.is_root = True
        if self.module is None:
            raise RuntimeError("FSDP state has no root module")
        visited: set[int] = set()
        root_modules = self._root_modules or (self.module,)
        root_set = set(root_modules)
        for root_module in root_modules:
            for _, candidate in root_module.named_modules():
                state = self._get_state_for_module(candidate)
                if state is None or id(state) in visited:
                    continue
                if candidate not in root_set and state is not self:
                    if state._is_root is not None:
                        raise RuntimeError(
                            "nested FSDP state was initialized before its root state"
                        )
                    state._is_root = False
                visited.add(id(state))
                self._state_ctx.states.append(state)
                state._state_ctx = self._state_ctx
                state._shared_state = self._state_ctx
        if self._auto_reshard_after_forward:
            for root_group in self._all_param_groups():
                root_group.post_forward_mesh_info = None
                root_group._reshard_after_forward_enabled = False
            self._reshard_after_forward = False
        self._init_fqns()
        self._init_shared_state()
        self._validate_no_duplicate_params()
        for state in self._state_ctx.states or [self]:
            for group in state._all_param_groups():
                group.lazy_init()

    def _validate_no_duplicate_params(self) -> None:
        seen: set[int] = set()
        for state in self._state_ctx.states or [self]:
            for group in state._all_param_groups():
                for param in group.params:
                    identity = param._orig_param_uid
                    if identity in seen:
                        raise ValueError(
                            f"Parameter '{param._param_fqn}' is shared with a parameter "
                            "already managed by another FSDP group"
                        )
                    seen.add(identity)

    def _init_shared_state(self) -> None:
        self._shared_state = self._state_ctx
        self._comm_ctx.lazy_init(self._device)
        shared_context = self._comm_ctx
        self._comm_ctx = shared_context
        for state in self._state_ctx.states or [self]:
            state._state_ctx = self._state_ctx
            state._shared_state = self._state_ctx
            state._comm_ctx = shared_context
            groups = state._all_param_groups()
            for index, group in enumerate(groups):
                group.comm_ctx = shared_context
                group._param_group_index = index
                group._num_param_groups = len(groups)
        shared_context.reduce_scatter_max_input_buffers = max(
            (
                group.reduce_scatter_max_input_buffers
                for state in self._state_ctx.states or [self]
                for group in state._all_param_groups()
            ),
            default=1,
        )

    def _init_fqns(self) -> None:
        if self._is_root is not True:
            raise AssertionError("expected the root state to initialize parameter names")
        param_to_fsdp_param: dict[Any, FSDPParam] = {}
        module_to_groups: dict[Any, list[FSDPParamGroup]] = {}
        states = self._state_ctx.states or [self]
        for state in states:
            for group in state._all_param_groups():
                for param in group.params:
                    value = getattr(param, "sharded_param", None)
                    if value is None:
                        value = param.param
                    param_to_fsdp_param[value] = param
                    owner = param.module_info.module
                    current = getattr(owner, "_parameters", {}).get(
                        param.module_info.name
                    )
                    if current is not None:
                        param_to_fsdp_param[current] = param
                for module in group.modules:
                    module_to_groups.setdefault(module, []).append(group)
        for root_module in self._root_modules or (self.module,):
            for name, param in root_module.named_parameters():
                fsdp_param = param_to_fsdp_param.get(param)
                if fsdp_param is not None:
                    fsdp_param.module_info.fqn = name
            for module_name, module in root_module.named_modules():
                for group in module_to_groups.get(module, ()):
                    if group._module_fqn is None:
                        group._module_fqn = module_name
                    elif module_name not in group._module_fqn.split(", "):
                        group._module_fqn = f"{group._module_fqn}, {module_name}"
        self._fqns = [
            param.module_info.fqn
            for state in states
            for group in state._all_param_groups()
            for param in group.params
        ]

    def _traceable_pre_forward(
        self, module: Any, args: Any, kwargs: Any
    ) -> tuple[Any, Any]:
        """Functional traceable unshard path used when tracing under ``tp.compile``.

        Casts shards to ``param_dtype`` before communication, supports arbitrary
        sharding dimensions, respects ``reduce_dtype`` and HSDP replication
        groups in backward, and emits async collective + ``wait_tensor`` pairs
        for downstream bucketing and overlap passes.
        """
        import math
        from tensorplay.graph._utils import suspend_capture
        from ...tensor import Shard

        with suspend_capture():
            self._lazy_init()

        (
            all_gather_async_op,
            _,
            _,
            wait_tensor_op,
            replicate_sync_op,
        ) = _ensure_traceable_collective_ops()

        saved_params: list[tuple[Any, str, Any]] = []
        for group in self._all_param_groups():
            mesh_info = group.mesh_info
            shard_size = int(getattr(mesh_info, "shard_mesh_size", 1) or 1)
            shard_pg = getattr(mesh_info, "shard_process_group", None)
            replicate_size = int(getattr(mesh_info, "replicate_mesh_size", 1) or 1)
            replicate_pg = getattr(mesh_info, "replicate_process_group", None)
            reduce_grads = bool(getattr(group, "reduce_grads", True))
            all_reduce_grads = bool(getattr(group, "all_reduce_grads", True))
            use_replicate_ar = (
                reduce_grads
                and all_reduce_grads
                and replicate_size > 1
                and replicate_pg is not None
            )
            rep_group_name = replicate_pg.group_name if use_replicate_ar else ""
            explicit_div = getattr(group, "gradient_divide_factor", None)

            pending_unshards: list[dict[str, Any]] = []
            for fsdp_param in group.params:
                owner = fsdp_param.module_info.module
                pname = fsdp_param.module_info.param_name
                if pname not in owner.__dict__:
                    continue
                traced_param = owner.__dict__[pname]
                saved_params.append((owner, pname, traced_param))
                local_shard = _unwrap_local_tensor(traced_param)
                orig_size = tuple(int(d) for d in fsdp_param._orig_size)
                orig_numel = math.prod(orig_size) if orig_size else 1

                # Cast local shard to param_dtype BEFORE all-gather to halve
                # mixed-precision communication volume.
                comm_dtype = fsdp_param.param_dtype or fsdp_param.orig_dtype
                if (
                    fsdp_param.param_dtype is not None
                    and fsdp_param.param_dtype != fsdp_param.orig_dtype
                ):
                    local_shard = local_shard.to(fsdp_param.param_dtype)

                reduce_dtype = getattr(fsdp_param, "reduce_dtype", None)
                reduce_dtype_name = (
                    _dtype_to_name(reduce_dtype)
                    if reduce_dtype is not None and reduce_dtype != comm_dtype
                    else ""
                )

                placement = getattr(
                    fsdp_param,
                    "fsdp_placement",
                    getattr(fsdp_param, "_placement", None),
                )
                use_shard = (
                    shard_size > 1
                    and shard_pg is not None
                    and isinstance(placement, Shard)
                )

                if explicit_div is not None:
                    factor = float(explicit_div)
                    shard_div = factor if use_shard else 1.0
                    rep_div = 1.0 if use_shard else (factor if use_replicate_ar else 1.0)
                else:
                    shard_div = (
                        float(shard_size) if (use_shard and reduce_grads) else 1.0
                    )
                    rep_div = float(replicate_size) if use_replicate_ar else 1.0

                if use_shard:
                    shard_dim = int(getattr(placement, "dim", 0))
                    if orig_size and shard_dim < 0:
                        shard_dim += len(orig_size)
                    sharded_size = tuple(int(d) for d in fsdp_param.sharded_size)
                    flat_shard = local_shard.reshape(-1)
                    padded_shard_numel = 0
                    if shard_dim == 0:
                        dim0 = orig_size[0] if orig_size else 1
                        row_elems = orig_numel // dim0 if dim0 > 0 else 1
                        max_dim0 = (dim0 + shard_size - 1) // shard_size
                        padded_shard_numel = max_dim0 * row_elems
                        cur_numel = (
                            math.prod(sharded_size) if sharded_size else 0
                        )
                        if cur_numel < padded_shard_numel:
                            pad = tp.zeros(
                                (padded_shard_numel - cur_numel,),
                                dtype=comm_dtype,
                                device=group.device,
                            )
                            flat_shard = tp.cat([flat_shard, pad], dim=0)
                    ag_handle = all_gather_async_op(
                        flat_shard,
                        shard_pg.group_name,
                        float(shard_div),
                        reduce_dtype_name,
                        rep_group_name,
                        float(rep_div),
                    )
                    pending_unshards.append(
                        {
                            "owner": owner,
                            "pname": pname,
                            "ag_handle": ag_handle,
                            "orig_size": orig_size,
                            "orig_numel": orig_numel,
                            "shard_dim": shard_dim,
                            "sharded_size": sharded_size,
                            "padded_shard_numel": padded_shard_numel,
                            "shard_size": shard_size,
                        }
                    )
                else:
                    unsharded = local_shard.reshape(orig_size)
                    if use_replicate_ar:
                        unsharded = replicate_sync_op(
                            unsharded,
                            reduce_dtype_name,
                            rep_group_name,
                            float(rep_div),
                        )
                    owner.__dict__[pname] = unsharded

            # Wait on all launched async all-gathers in this parameter group.
            for item in pending_unshards:
                gathered = wait_tensor_op(item["ag_handle"])
                shard_dim = item["shard_dim"]
                orig_size = item["orig_size"]
                if shard_dim == 0:
                    if (
                        item["padded_shard_numel"] * item["shard_size"]
                        != item["orig_numel"]
                    ):
                        gathered = gathered.narrow(0, 0, item["orig_numel"])
                    unsharded = gathered.reshape(orig_size)
                else:
                    unsharded = (
                        gathered.reshape((item["shard_size"], *item["sharded_size"]))
                        .movedim(0, shard_dim)
                        .contiguous()
                        .reshape(orig_size)
                    )
                item["owner"].__dict__[item["pname"]] = unsharded

        stack = getattr(self, "_traced_param_stack", None)
        if stack is None:
            stack = []
            self._traced_param_stack = stack
        stack.append(saved_params)
        return self._cast_forward_inputs(args, kwargs)

    def _traceable_post_forward(self, module: Any, input: Any, output: Any) -> Any:
        del module, input
        stack = getattr(self, "_traced_param_stack", None)
        if stack:
            for owner, pname, saved_param in reversed(stack.pop()):
                owner.__dict__[pname] = saved_param
        return self._cast_output_dtype(output)

    def _pre_forward(self, module: Any, args: Any, kwargs: Any) -> tuple[Any, Any]:
        from tensorplay.graph import capturing

        if capturing():
            return self._traceable_pre_forward(module, args, kwargs)
        return self._eager_pre_forward(module, args, kwargs)

    @_disable_capture
    def _eager_pre_forward(self, module: Any, args: Any, kwargs: Any) -> tuple[Any, Any]:
        if self._training_state == TrainingState.PRE_BACKWARD:
            for group in self._all_param_groups():
                if not group.is_unsharded():
                    group.unshard()
                    group.wait_for_unshard()
            return self._cast_forward_inputs(args, kwargs)
        self._lazy_init()
        entering_forward_pass = self._training_state != TrainingState.FORWARD
        self._training_state = TrainingState.FORWARD
        if entering_forward_pass:
            args, kwargs = self._root_pre_forward(module, args, kwargs)
        for group in self._all_param_groups():
            args, kwargs = group.pre_forward(module, args, kwargs)
        if entering_forward_pass:
            for state in self._states_to_forward_prefetch:
                for group in state._all_param_groups():
                    group._prefetch_unshard(group, "forward")
        return args, kwargs

    def _post_forward(self, module: Any, input: Any, output: Any) -> Any:
        from tensorplay.graph import capturing

        if capturing():
            return self._traceable_post_forward(module, input, output)
        return self._eager_post_forward(module, input, output)

    @_disable_capture
    def _eager_post_forward(self, module: Any, input: Any, output: Any) -> Any:
        if self._training_state == TrainingState.PRE_BACKWARD:
            return self._cast_output_dtype(output)
        result = output
        for group in self._all_param_groups():
            result = group.post_forward(module, input, result)
        result = self._register_pre_backward_hook(result)
        self._training_state = TrainingState.IDLE
        if self._state_ctx.iter_forward_root is self:
            result = self._force_complete_incomplete_states(result)
            for state in self._state_ctx.states or [self]:
                for group in state._all_param_groups():
                    group.finalize_forward()
            all_gather_state = self._comm_ctx.all_gather_state
            if all_gather_state is not None:
                _wait_event(
                    all_gather_state.event,
                    self._comm_ctx.all_gather_copy_in_stream,
                )
                _wait_event(
                    all_gather_state.event,
                    self._comm_ctx.all_gather_stream,
                )
                self._comm_ctx.all_gather_state = None
            self._state_ctx.iter_forward_root = None
        return self._cast_output_dtype(result)

    def _cast_forward_inputs(self, args: Any, kwargs: Any) -> tuple[Any, Any]:
        policy = self._mp_policy
        if getattr(policy, "cast_forward_inputs", False):
            dtype = getattr(policy, "param_dtype", None)
            if dtype is not None:
                args = _cast_tree(args, dtype)
                kwargs = _cast_tree(kwargs, dtype)
        return args, kwargs

    def _cast_output_dtype(self, output: Any) -> Any:
        dtype = getattr(self._mp_policy, "output_dtype", None)
        if dtype is None:
            return output
        return _cast_tree(output, dtype)

    def _force_complete_incomplete_states(self, output: Any) -> Any:
        for state in reversed(self._state_ctx.states):
            if state is self or not state._modules_to_run_forward:
                continue
            for group in state._all_param_groups():
                output = group.post_forward(None, None, output)
            output = state._register_pre_backward_hook(output)
            state._training_state = TrainingState.IDLE
            output = state._cast_output_dtype(output)
            state._modules_to_run_forward.clear()
        return output

    @_disable_capture
    def _pre_backward(self, grad: Any) -> Any:
        if self._training_state == TrainingState.PRE_BACKWARD:
            return grad
        self._training_state = TrainingState.PRE_BACKWARD
        self._register_root_post_backward_final_callback()
        default_prefetch = not self._states_to_backward_prefetch
        for group in self._all_param_groups():
            group.pre_backward(default_prefetch)
        for state in self._states_to_backward_prefetch:
            for group in reversed(state._all_param_groups()):
                with group.use_training_state(TrainingState.PRE_BACKWARD):
                    group.unshard(group.unshard_async_op)
        return grad

    @_disable_capture
    def _root_post_backward_final_callback(self) -> None:
        state_ctx = self._state_ctx
        state_ctx.iter_forward_root = None
        states = state_ctx.states or [self]
        for state in states:
            state._modules_to_run_forward.clear()
            for group in reversed(state._all_param_groups()):
                if group._training_state != TrainingState.POST_BACKWARD:
                    group.post_backward()
                group._training_state = TrainingState.IDLE
            state._training_state = TrainingState.IDLE
            if state_ctx.is_last_backward:
                for group in state._all_param_groups():
                    group.finalize_backward()
        if state_ctx.is_last_backward:
            comm_ctx = self._comm_ctx
            comm_ctx.post_forward_order.clear()
            groups = self._all_param_groups()
            device = groups[0].device if groups else self._device
            current_stream = _current_stream(device)
            for reduce_scatter_state in comm_ctx.reduce_scatter_states:
                _wait_event(reduce_scatter_state.event, current_stream)
            comm_ctx.reduce_scatter_states.clear()
        state_ctx.post_backward_final_callback_queued = False
        for state in states:
            state._post_backward_final_callback_queued = False

    def _register_pre_backward_hook(self, output: Any) -> Any:
        if not getattr(tp, "is_grad_enabled", lambda: True)():
            return output
        for value in collect_grad_tensors(output):
            is_view = getattr(value, "_is_view", None)
            if callable(is_view) and is_view():
                warnings.warn(
                    "A sharded module returned a view tensor. An in-place operation "
                    "on this view can remove the pre-backward hook and skip parameter "
                    "gathering. Use an out-of-place operation or clone the output "
                    "before mutation.",
                    UserWarning,
                    stacklevel=2,
                )
            hook = getattr(value, "register_hook", None)
            if callable(hook):
                hook(self._pre_backward)
        active_check = getattr(
            getattr(tp, "_C", None), "_are_functorch_transforms_active", None
        )
        if callable(active_check) and active_check():
            return _apply_to_tensors(
                lambda value: RegisterPreBackwardFunction.apply(self, value)
                if not getattr(value, "requires_grad", False)
                and (
                    getattr(value, "is_floating_point", lambda: False)()
                    or getattr(value, "is_complex", lambda: False)()
                )
                else value,
                output,
            )
        return output

    def _post_backward_output(self, grad: Any) -> Any:
        return grad

    def _register_root_post_backward_final_callback(self) -> None:
        if self._state_ctx.post_backward_final_callback_queued:
            return
        self._state_ctx.post_backward_final_callback_queued = True
        self._post_backward_final_callback_queued = True
        Variable._execution_engine.queue_callback(
            self._root_post_backward_final_callback
        )

    def _reset_lazy_init(self) -> None:
        self._is_root = None

    def _reset_iter_state(self) -> None:
        if self._is_root is False:
            raise RuntimeError("reset_iter_state must be called on the root FSDP module")
        groups = self._all_param_groups()
        device = groups[0].device if groups else self._device
        current_stream = _current_stream(device)
        all_gather_state = self._comm_ctx.all_gather_state
        if all_gather_state is not None:
            _wait_event(all_gather_state.event, current_stream)
            self._comm_ctx.all_gather_state = None
        for reduce_scatter_state in self._comm_ctx.reduce_scatter_states:
            _wait_event(reduce_scatter_state.event, current_stream)
        self._comm_ctx.reduce_scatter_states.clear()
        for event in self._comm_ctx._last_post_reduce_events.values():
            _wait_event(event, current_stream)
        self._comm_ctx._last_post_reduce_events.clear()
        self._comm_ctx.post_forward_order.clear()
        states = self._state_ctx.states or [self]
        for state in states:
            state._modules_to_run_forward.clear()
            state._training_state = TrainingState.IDLE
            state._post_backward_final_callback_queued = False
            for group in state._all_param_groups():
                group._reset_iter_state()
        self._state_ctx.iter_forward_root = None
        self._state_ctx.post_backward_final_callback_queued = False


def _cast_tree(value: Any, dtype: Any) -> Any:
    return _apply_to_tensors(functools.partial(_cast_fp_tensor, dtype), value)


def _get_module_fsdp_state(module: Any) -> FSDPState | None:
    return getattr(module, "_fsdp_state", None)


def _register_group_forward_hooks(
    modules: Iterable[Any],
    pre_hook: Any,
    post_hook: Any,
    modules_to_run: Any = None,
    cast_output_dtype: Any = None,
) -> None:
    modules = list(modules)
    modules_set = set(modules)
    modules_to_run = modules_to_run if modules_to_run is not None else set()

    @_disable_capture
    @functools.wraps(pre_hook)
    def wrapped_pre_hook(module: Any, args: Any, kwargs: Any) -> Any:
        if not modules_to_run:
            modules_to_run.update(modules_set)
        return pre_hook(module, args, kwargs)

    def get_wrapped_post_hook(module: Any) -> Any:
        @_disable_capture
        @functools.wraps(post_hook)
        def wrapped_post_hook(
            hook_module: Any, input: Any, kwargs: Any, output: Any
        ) -> Any:
            if module in modules_to_run:
                modules_to_run.remove(module)
                if not modules_to_run:
                    return post_hook(hook_module, input, kwargs, output)
            if callable(cast_output_dtype):
                return cast_output_dtype(output)
            return output

        return wrapped_post_hook

    for module in modules:
        module.register_forward_pre_hook(
            wrapped_pre_hook, prepend=True, with_kwargs=True
        )
        module.register_forward_hook(
            get_wrapped_post_hook(module),
            with_kwargs=True,
            always_call=True,
        )


class RegisterPreBackwardFunction(Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(state: FSDPState, output: Any) -> Any:
        return output

    @staticmethod
    def setup_context(ctx: Any, inputs: Any, output: Any) -> None:
        ctx.state = inputs[0]

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[None, ...]:
        if len(grad_outputs) != 1:
            raise RuntimeError("pre-backward marker expects one gradient")
        return (None, ctx.state._pre_backward(grad_outputs[0]))

    @staticmethod
    def jvp(ctx: Any, *grad_inputs: Any) -> Any:
        tangent = grad_inputs[1]
        if tangent is None:
            return None
        return RegisterPreBackwardFunction.apply(ctx.state, tangent)
