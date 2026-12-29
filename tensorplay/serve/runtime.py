# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Lean in-process ``GraphRuntime`` for stateless / bounded-step tensor graphs.

Targets CNN (ResNet, ConvNeXt, MobileNet, UNet), hierarchical vision
transformers (Swin, MaxViT), standalone ViT (CLIP, SigLIP, DINOv2), VLM
vision/audio encoders (including 5-D Conv3d video/image towers), diffusion
denoising steps, and policy heads.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay import Tensor
from tensorplay.accelerator import Graph, graph, is_graph_supported
from tensorplay.ops.mega import detect_backend, pinned_host_alloc

from .backends import BackendRegistration, resolve_serve_backend
from .batcher import DynamicBatcher
from .export import export_artifact

__all__ = [
    "GraphExecutionStats",
    "GraphRuntimeConfig",
    "GraphRuntime",
]


@dataclass
class GraphRuntimeConfig:
    """Configuration for :class:`GraphRuntime`.

    Attributes:
        backend (str): Compiler backend name or ``"auto"`` for device-priority
            negotiation (e.g. ``"tensorrt"``, ``"stax"``, ``"npu"``,
            ``"musa"``, ``"magicmind"``, ``"gcu"``, or ``"eager"``).
        backend_preference (tuple[str, ...] | None): Optional ordered override
            checked ahead of the default per-device backend priority when
            ``backend="auto"``.
        device (Any): Target device to move an ``nn.Module`` onto at startup,
            or ``None`` to infer from module parameters/buffers.
        dtype (Any): Optional target dtype to cast module weights onto.
        use_accelerator_graph (bool): If ``True``, capture and replay a
            device-agnostic :class:`tensorplay.accelerator.Graph` per shape
            bucket on supported non-CPU accelerators.
        max_cached_buckets (int): Maximum number of compiled shape buckets kept
            in the LRU cache before evicting the least-recently-used entry.
        dynamic (bool): Whether to pass ``dynamic=True`` to the backend
            compiler.
        fallback_to_eager (bool): If ``True``, fall back transparently to the
            original eager callable when compilation or compiled execution
            raises an exception.
        compile_options (dict[str, Any]): Extra backend-specific compiler
            options forwarded to ``compile_fn``.
        max_batch_size (int): Maximum coalesced batch size for the lazy
            :class:`DynamicBatcher` returned by :meth:`GraphRuntime.batcher`.
        max_wait_ms (float): Maximum coalescing window in milliseconds for
            :class:`DynamicBatcher`.
        auto_wake (bool): If ``True``, calling :meth:`GraphRuntime.infer` while
            sleeping automatically invokes :meth:`GraphRuntime.wake` instead of
            raising ``RuntimeError``.
    """

    backend: str = "auto"
    backend_preference: tuple[str, ...] | None = None
    device: Any = None
    dtype: Any = None
    use_accelerator_graph: bool = False
    max_cached_buckets: int = 32
    dynamic: bool = False
    fallback_to_eager: bool = True
    compile_options: dict[str, Any] = field(default_factory=dict)
    max_batch_size: int = 16
    max_wait_ms: float = 2.0
    auto_wake: bool = False


@dataclass
class GraphExecutionStats:
    """Runtime execution, cache, and lifecycle counters for :class:`GraphRuntime`.

    Attributes:
        backend (str): Resolved primary backend name.
        bucket_hits (int): Number of invocations served from an existing shape
            bucket.
        bucket_misses (int): Number of shape-bucket compilations triggered.
        bucket_evictions (int): Number of LRU shape buckets evicted.
        executions (int): Total completed :meth:`GraphRuntime.infer` calls.
        graph_replays (int): Executions served via captured accelerator graph
            replay.
        sleep_count (int): Number of :meth:`GraphRuntime.sleep` transitions.
        wake_count (int): Number of :meth:`GraphRuntime.wake` transitions.
        active_buckets (int): Number of shape buckets currently resident in
            cache.
        is_sleeping (bool): Whether the runtime is currently asleep.
    """

    backend: str
    bucket_hits: int = 0
    bucket_misses: int = 0
    bucket_evictions: int = 0
    executions: int = 0
    graph_replays: int = 0
    sleep_count: int = 0
    wake_count: int = 0
    active_buckets: int = 0
    is_sleeping: bool = False


def _extract_key_item(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return ("T", tuple(int(s) for s in obj.shape), str(obj.dtype), str(obj.device))
    if isinstance(obj, (int, float, bool, str, type(None))):
        return ("S", obj)
    if isinstance(obj, (tuple, list)):
        return ("L", tuple(_extract_key_item(x) for x in obj))
    if isinstance(obj, dict):
        return ("D", tuple((k, _extract_key_item(v)) for k, v in sorted(obj.items())))
    return ("O", type(obj).__name__)


def _bucket_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    return (_extract_key_item(args), _extract_key_item(kwargs))


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    return obj


def _copy_tree_(dst: Any, src: Any) -> None:
    if isinstance(dst, Tensor) and isinstance(src, Tensor):
        dst.copy_(src)
        return
    if isinstance(dst, (tuple, list)) and isinstance(src, (tuple, list)):
        for d, s in zip(dst, src):
            _copy_tree_(d, s)
        return
    if isinstance(dst, dict) and isinstance(src, dict):
        for k in dst:
            _copy_tree_(dst[k], src[k])


@dataclass
class _CompiledBucket:
    key: Any
    callable_fn: Any
    backend_name: str
    captured_graph: Graph | None = None
    static_args: tuple[Any, ...] | None = None
    static_kwargs: dict[str, Any] | None = None
    static_output: Any = None

    def release_graph(self) -> None:
        if self.captured_graph is not None:
            try:
                self.captured_graph.reset()
            except Exception:
                pass
            self.captured_graph = None
        self.static_args = None
        self.static_kwargs = None
        self.static_output = None


class GraphRuntime:
    """In-process compiled execution runtime for stateless / spatial tensor graphs.

    Features:
    - Automatic backend selection (``backend="auto"`` -> ``tensorrt | stax |
      npu | musa | magicmind | eager``).
    - LRU multi-shape bucket cache with optional device-agnostic
      :class:`tensorplay.accelerator.Graph` capture/replay.
    - Dynamic batch coalescing via :meth:`batcher` / :meth:`submit`.
    - ``sleep()`` / ``wake()`` allocator lifecycle for RL / co-located serving.
    - ``refit()`` in-place weight updates and ``.play`` / ``.engine`` / ``.onnx``
      export hooks.
    """

    def __init__(
        self,
        module: Callable[..., Any],
        config: GraphRuntimeConfig | None = None,
        *,
        name: str = "",
    ) -> None:
        self.module = module
        self.config = config if config is not None else GraphRuntimeConfig()
        self.name = name or type(module).__name__
        if isinstance(module, nn.Module):
            module.eval()
            if self.config.device is not None or self.config.dtype is not None:
                module.to(device=self.config.device, dtype=self.config.dtype)

        self._device = self._infer_device()
        self._backend_reg: BackendRegistration = resolve_serve_backend(
            self.config.backend,
            device=self._device,
            preference=self.config.backend_preference,
        )
        self._lock = threading.RLock()
        self._buckets: OrderedDict[Any, _CompiledBucket] = OrderedDict()
        self._sleeping = False
        self._offloaded_params: dict[str, tuple[Tensor, tp.device, tp.dtype]] = {}
        self._offloaded_buffers: dict[str, tuple[Tensor, tp.device, tp.dtype]] = {}
        self._sleep_hooks: list[Callable[[GraphRuntime], None]] = []
        self._wake_hooks: list[Callable[[GraphRuntime], None]] = []
        self._batcher: DynamicBatcher | None = None
        self._stats = GraphExecutionStats(backend=self._backend_reg.name)

    def _infer_device(self) -> Any:
        if self.config.device is not None:
            return self.config.device
        if isinstance(self.module, nn.Module):
            for p in self.module.parameters():
                return p.device
            for b in self.module.buffers():
                return b.device
        return tp.device("cpu")

    @property
    def backend_name(self) -> str:
        """str: Name of the resolved serving compiler backend."""
        return self._backend_reg.name

    @property
    def device(self) -> Any:
        """tensorplay.device: Target device inferred or configured for this runtime."""
        return self._device

    @property
    def is_sleeping(self) -> bool:
        """bool: Whether the runtime is currently in the sleeping state."""
        return self._sleeping

    @property
    def stats(self) -> GraphExecutionStats:
        """GraphExecutionStats: Thread-safe snapshot of execution and cache counters."""
        with self._lock:
            self._stats.active_buckets = len(self._buckets)
            self._stats.is_sleeping = self._sleeping
            return GraphExecutionStats(**self._stats.__dict__)

    def register_allocator_hook(
        self,
        *,
        on_sleep: Callable[["GraphRuntime"], None] | None = None,
        on_wake: Callable[["GraphRuntime"], None] | None = None,
    ) -> None:
        """Register lifecycle callbacks invoked during :meth:`sleep` and :meth:`wake`.

        Args:
            on_sleep (Callable[[GraphRuntime], None] | None, optional): Hook
                called with ``self`` after :meth:`sleep` releases graphs and
                offloads weights.
            on_wake (Callable[[GraphRuntime], None] | None, optional): Hook
                called with ``self`` after :meth:`wake` restores weights.
        """
        with self._lock:
            if on_sleep is not None:
                self._sleep_hooks.append(on_sleep)
            if on_wake is not None:
                self._wake_hooks.append(on_wake)

    def _compile_bucket(self, key: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> _CompiledBucket:
        reg = self._backend_reg
        compiled = self.module
        used_backend = reg.name
        if reg.name != "eager":
            try:
                compiled = reg.compile_fn(
                    self.module,
                    dynamic=self.config.dynamic,
                    options=self.config.compile_options,
                )
            except Exception:
                if not self.config.fallback_to_eager:
                    raise
                compiled = self.module
                used_backend = "eager"

        bucket = _CompiledBucket(key=key, callable_fn=compiled, backend_name=used_backend)

        # Warm up once on the shape to trigger compilation and optional graph capture.
        if (
            self.config.use_accelerator_graph
            and reg.supports_graph_capture
            and detect_backend(self._device) != "cpu"
            and is_graph_supported(self._device)
        ):
            try:
                with tp.inference_mode():
                    _ = compiled(*args, **kwargs)
                static_args = _clone_tree(args)
                static_kwargs = _clone_tree(kwargs)
                g = Graph(device=self._device)
                with graph(g):
                    with tp.inference_mode():
                        static_out = compiled(*static_args, **static_kwargs)
                bucket.captured_graph = g
                bucket.static_args = static_args
                bucket.static_kwargs = static_kwargs
                bucket.static_output = static_out
            except Exception:
                bucket.release_graph()

        return bucket

    def _get_or_compile_bucket(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> _CompiledBucket:
        key = _bucket_key(args, kwargs)
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is not None:
                self._buckets.move_to_end(key)
                self._stats.bucket_hits += 1
                return bucket
            self._stats.bucket_misses += 1

        # Compile outside lock only for slow work, then insert safely.
        bucket = self._compile_bucket(key, args, kwargs)
        with self._lock:
            self._buckets[key] = bucket
            self._buckets.move_to_end(key)
            while len(self._buckets) > max(1, int(self.config.max_cached_buckets)):
                _, evicted = self._buckets.popitem(last=False)
                evicted.release_graph()
                self._stats.bucket_evictions += 1
        return bucket

    def warmup(self, *args: Any, **kwargs: Any) -> Any:
        """Pre-compile and cache a shape bucket ahead of live serving.

        Args:
            *args: Example positional inputs for the shape bucket to warm up.
            **kwargs: Example keyword inputs for the shape bucket to warm up.

        Returns:
            Any: Output produced by running the compiled module on the warmup
            inputs.
        """
        return self.infer(*args, **kwargs)

    def infer(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the wrapped module under ``tensorplay.inference_mode()``.

        Compiles and caches a shape bucket on first sight of an input
        shape/dtype/device signature, replaying a captured accelerator graph
        when enabled and supported.

        Args:
            *args: Positional inputs forwarded to the wrapped module.
            **kwargs: Keyword inputs forwarded to the wrapped module.

        Returns:
            Any: Module output (cloned from static graph buffers when replaying
            a captured accelerator graph).

        Raises:
            RuntimeError: If the runtime is sleeping and
                ``config.auto_wake`` is ``False``.
        """
        if self._sleeping:
            if self.config.auto_wake:
                self.wake()
            else:
                raise RuntimeError(
                    f"GraphRuntime '{self.name}' is sleeping; call wake() before infer()"
                )
        bucket = self._get_or_compile_bucket(args, kwargs)
        with tp.inference_mode():
            if bucket.captured_graph is not None and bucket.static_args is not None:
                _copy_tree_(bucket.static_args, args)
                if bucket.static_kwargs is not None:
                    _copy_tree_(bucket.static_kwargs, kwargs)
                bucket.captured_graph.replay()
                with self._lock:
                    self._stats.executions += 1
                    self._stats.graph_replays += 1
                return _clone_tree(bucket.static_output)
            try:
                out = bucket.callable_fn(*args, **kwargs)
            except Exception:
                if not self.config.fallback_to_eager or bucket.callable_fn is self.module:
                    raise
                bucket.callable_fn = self.module
                bucket.backend_name = "eager"
                out = self.module(*args, **kwargs)
        with self._lock:
            self._stats.executions += 1
        return out

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.infer(*args, **kwargs)

    def refit(self, state_dict: dict[str, Tensor], *, strict: bool = False) -> None:
        """Update model weights in-place and refresh or invalidate compiled buckets.

        Args:
            state_dict (dict[str, Tensor]): Mapping of parameter/buffer names
                to updated weight tensors.
            strict (bool, optional): Forwarded to ``module.load_state_dict``.
                Defaults to ``False``.
        """
        with self._lock:
            if isinstance(self.module, nn.Module):
                self.module.load_state_dict(state_dict, strict=strict)
            for bucket in self._buckets.values():
                refit_fn = getattr(bucket.callable_fn, "refit", None)
                if callable(refit_fn):
                    refit_fn(state_dict)
                else:
                    bucket.release_graph()
            if not self._backend_reg.supports_refit:
                self._buckets.clear()

    update_weights = refit

    def sleep(self, *, offload_weights: bool = True) -> int:
        """Release captured graphs and optionally offload weights to pinned host memory.

        Clears all cached compiled buckets, empties the device caching
        allocator on non-CPU accelerators, and invokes registered ``on_sleep``
        hooks. Calling ``sleep()`` when already sleeping is a no-op returning
        ``0``.

        Args:
            offload_weights (bool, optional): If ``True``, copy module
                parameters and buffers into page-locked CPU buffers and replace
                device storage with empty placeholders. Defaults to ``True``.

        Returns:
            int: Total number of device bytes offloaded to host memory.
        """
        with self._lock:
            if self._sleeping:
                return 0
            for bucket in self._buckets.values():
                bucket.release_graph()
            self._buckets.clear()

            offloaded_bytes = 0
            if offload_weights and isinstance(self.module, nn.Module):
                for name, param in self.module.named_parameters():
                    src = param.data
                    nbytes = int(src.numel()) * int(src.element_size())
                    host_buf = pinned_host_alloc(tuple(src.shape), dtype=src.dtype)
                    host_buf.copy_(src.to("cpu"))
                    self._offloaded_params[name] = (host_buf, src.device, src.dtype)
                    param.data = tp.empty((0,), dtype=src.dtype, device="cpu")
                    offloaded_bytes += nbytes
                for name, buf in self.module.named_buffers():
                    src = buf.data
                    nbytes = int(src.numel()) * int(src.element_size())
                    host_buf = pinned_host_alloc(tuple(src.shape), dtype=src.dtype)
                    host_buf.copy_(src.to("cpu"))
                    self._offloaded_buffers[name] = (host_buf, src.device, src.dtype)
                    buf.data = tp.empty((0,), dtype=src.dtype, device="cpu")
                    offloaded_bytes += nbytes

            self._sleeping = True
            self._stats.sleep_count += 1
            hooks = list(self._sleep_hooks)

        if detect_backend(self._device) != "cpu":
            try:
                tp.accelerator.empty_cache()
            except Exception:
                pass
        for hook in hooks:
            hook(self)
        return offloaded_bytes

    def wake(self) -> None:
        """Restore offloaded weights back onto their original target device.

        Invokes registered ``on_wake`` hooks after weights are restored.
        Calling ``wake()`` when not sleeping is a no-op.
        """
        with self._lock:
            if not self._sleeping:
                return
            if isinstance(self.module, nn.Module):
                params = dict(self.module.named_parameters())
                for name, (host_buf, dev, dtype) in self._offloaded_params.items():
                    if name in params:
                        params[name].data = host_buf.to(device=dev, dtype=dtype)
                self._offloaded_params.clear()
                buffers = dict(self.module.named_buffers())
                for name, (host_buf, dev, dtype) in self._offloaded_buffers.items():
                    if name in buffers:
                        buffers[name].data = host_buf.to(device=dev, dtype=dtype)
                self._offloaded_buffers.clear()
            self._sleeping = False
            self._stats.wake_count += 1
            hooks = list(self._wake_hooks)

        for hook in hooks:
            hook(self)

    def batcher(self) -> DynamicBatcher:
        """Return (and lazily start) a :class:`DynamicBatcher` bound to this runtime."""
        with self._lock:
            if self._batcher is None:
                self._batcher = DynamicBatcher(
                    self.infer,
                    max_batch_size=self.config.max_batch_size,
                    max_wait_ms=self.config.max_wait_ms,
                )
            return self._batcher

    def submit(self, tensor: Tensor):
        """Submit a single request tensor to the attached :class:`DynamicBatcher`.

        Args:
            tensor (Tensor): Input tensor with a leading batch dimension
                (``ndim >= 1``).

        Returns:
            concurrent.futures.Future: Future resolved with the split output
            corresponding to ``tensor``.
        """
        return self.batcher().submit(tensor)

    def export(
        self,
        output_path: str | Path,
        example_inputs: Any,
        *,
        fmt: str = "auto",
        **kwargs: Any,
    ) -> Path:
        """Export the wrapped module to ``.play`` v2, TensorRT ``.engine``, or ``.onnx``.

        Automatically wakes the runtime first if it is currently sleeping.

        Args:
            output_path (str | Path): Destination artifact file path.
            example_inputs (Any): Example input tensor or tuple/list of input
                tensors used for tracing/compilation.
            fmt (str, optional): Target format: ``"auto"`` (inferred from file
                extension), ``"play"``, ``"engine"``, or ``"onnx"``.
            **kwargs: Additional keyword arguments forwarded to the underlying
                exporter.

        Returns:
            Path: Destination path of the written artifact.
        """
        if self._sleeping:
            self.wake()
        return export_artifact(self.module, example_inputs, output_path, fmt=fmt, **kwargs)

    def close(self) -> None:
        """Stop any attached :class:`DynamicBatcher` and release all cached buckets and graphs."""
        with self._lock:
            batcher = self._batcher
            self._batcher = None
            for bucket in self._buckets.values():
                bucket.release_graph()
            self._buckets.clear()
        if batcher is not None:
            batcher.stop(wait=True)
