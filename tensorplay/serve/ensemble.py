# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Multi-model DAG execution pipeline (``GraphEnsemble``) with zero-copy handoff.

Composes preprocessing, vision/audio encoders, projectors, and downstream heads
(``GpuVisionPreprocessor``, ``GraphRuntime``, ``VisionTowerRunner``, or
``nn.Module``) into an acyclic DAG with zero host-copy handoff between device
stages and unified ``sleep()`` / ``wake()`` lifecycle control.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import tensorplay as tp
import tensorplay.nn as nn

from .runtime import GraphRuntime
from .vision import VisionTowerRunner

__all__ = [
    "EnsembleNode",
    "EnsembleStats",
    "GraphEnsemble",
]


@dataclass(frozen=True)
class EnsembleNode:
    """One executable stage inside a :class:`GraphEnsemble` DAG.

    Args:
        name: unique node identifier within the DAG.
        stage: callable, :class:`GraphRuntime`, :class:`VisionTowerRunner`, or
            :class:`tensorplay.nn.Module`.
        inputs: sequence of upstream tensor keys (either ensemble-level input
            names or earlier node output names) passed positionally to ``stage``.
        outputs: output key name (or tuple of names for multi-output stages).
            Defaults to ``(name,)``.
    """

    name: str
    stage: Any
    inputs: tuple[str, ...]
    outputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("EnsembleNode name must be a non-empty string")
        if isinstance(self.inputs, str):
            object.__setattr__(self, "inputs", (self.inputs,))
        else:
            object.__setattr__(self, "inputs", tuple(self.inputs))
        if not self.outputs:
            object.__setattr__(self, "outputs", (self.name,))
        elif isinstance(self.outputs, str):
            object.__setattr__(self, "outputs", (self.outputs,))
        else:
            object.__setattr__(self, "outputs", tuple(self.outputs))


@dataclass
class EnsembleStats:
    """Execution counters and per-stage latency telemetry for :class:`GraphEnsemble`."""

    name: str
    executions: int = 0
    sleep_count: int = 0
    wake_count: int = 0
    is_sleeping: bool = False
    stage_last_ms: dict[str, float] = field(default_factory=dict)


def _invoke_stage(stage: Any, args: list[Any]) -> Any:
    if isinstance(stage, VisionTowerRunner):
        return stage.encode(*args)
    if isinstance(stage, GraphRuntime):
        return stage.infer(*args)
    return stage(*args)


class GraphEnsemble:
    """Acyclic multi-stage execution pipeline with zero-copy tensor handoff.

    Validates DAG topology via Kahn's algorithm at construction time, executes
    stages in topological order under ``tp.inference_mode()``, and propagates
    ``sleep()`` / ``wake()`` / ``close()`` atomically across all managed stages.
    """

    def __init__(
        self,
        nodes: Sequence[EnsembleNode],
        *,
        outputs: Sequence[str] | str | None = None,
        name: str = "ensemble",
    ) -> None:
        if not nodes:
            raise ValueError("GraphEnsemble requires at least one EnsembleNode")
        self.name = str(name)
        self._lock = threading.RLock()
        self._nodes_by_name: dict[str, EnsembleNode] = {}
        self._producer_of: dict[str, str] = {}

        for node in nodes:
            if node.name in self._nodes_by_name:
                raise ValueError(f"Duplicate EnsembleNode name: {node.name!r}")
            self._nodes_by_name[node.name] = node
            for out_key in node.outputs:
                if out_key in self._producer_of:
                    raise ValueError(
                        f"Duplicate output key {out_key!r} produced by both "
                        f"{self._producer_of[out_key]!r} and {node.name!r}"
                    )
                self._producer_of[out_key] = node.name

        # Topological sort (Kahn's algorithm) to detect cycles early.
        in_degree: dict[str, int] = {n.name: 0 for n in nodes}
        dependents: dict[str, list[str]] = {n.name: [] for n in nodes}
        external_inputs: list[str] = []

        for node in nodes:
            seen_deps: set[str] = set()
            for inp in node.inputs:
                producer = self._producer_of.get(inp)
                if producer is None:
                    if inp not in external_inputs:
                        external_inputs.append(inp)
                else:
                    if producer == node.name:
                        raise ValueError(f"Self-cycle detected on EnsembleNode {node.name!r}")
                    if producer not in seen_deps:
                        seen_deps.add(producer)
                        dependents[producer].append(node.name)
                        in_degree[node.name] += 1

        ready = deque(n.name for n in nodes if in_degree[n.name] == 0)
        ordered: list[EnsembleNode] = []
        while ready:
            cur = ready.popleft()
            ordered.append(self._nodes_by_name[cur])
            for nxt in dependents[cur]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)

        if len(ordered) != len(nodes):
            raise ValueError("Cycle detected in GraphEnsemble DAG")

        self._order: tuple[EnsembleNode, ...] = tuple(ordered)
        self._external_inputs: tuple[str, ...] = tuple(external_inputs)

        if outputs is None:
            self._output_keys: tuple[str, ...] = self._order[-1].outputs
        elif isinstance(outputs, str):
            self._output_keys = (outputs,)
        else:
            self._output_keys = tuple(outputs)

        for key in self._output_keys:
            if key not in self._producer_of and key not in self._external_inputs:
                raise ValueError(f"Ensemble output key {key!r} is not produced by any node")

        self._sleeping = False
        self._stats = EnsembleStats(name=self.name)

    @classmethod
    def sequential(
        cls,
        stages: Sequence[tuple[str, Any]],
        *,
        input_name: str = "input",
        name: str = "sequential_ensemble",
    ) -> "GraphEnsemble":
        """Build a linear multi-stage ensemble from ``[(stage_name, stage), ...]``.

        Args:
            stages (Sequence[tuple[str, Any]]): Ordered ``(name, stage)`` pairs
                where each stage consumes the previous stage's output.
            input_name (str, optional): External input key fed into the first
                stage. Defaults to ``"input"``.
            name (str, optional): Ensemble identifier. Defaults to
                ``"sequential_ensemble"``.

        Returns:
            GraphEnsemble: Configured linear ensemble.

        Raises:
            ValueError: If ``stages`` is empty.
        """
        if not stages:
            raise ValueError("sequential() requires at least one (name, stage) pair")
        nodes: list[EnsembleNode] = []
        prev_key = input_name
        for stage_name, stage_obj in stages:
            nodes.append(
                EnsembleNode(
                    name=stage_name,
                    stage=stage_obj,
                    inputs=(prev_key,),
                    outputs=(stage_name,),
                )
            )
            prev_key = stage_name
        return cls(nodes, outputs=(prev_key,), name=name)

    @property
    def execution_order(self) -> tuple[str, ...]:
        """tuple[str, ...]: Topologically sorted stage names executed on :meth:`infer`."""
        return tuple(n.name for n in self._order)

    @property
    def input_keys(self) -> tuple[str, ...]:
        """tuple[str, ...]: External input key names required by the ensemble."""
        return self._external_inputs

    @property
    def output_keys(self) -> tuple[str, ...]:
        """tuple[str, ...]: Output key names produced by the ensemble."""
        return self._output_keys

    @property
    def is_sleeping(self) -> bool:
        """bool: Whether the ensemble and its managed stages are currently asleep."""
        return self._sleeping

    @property
    def stats(self) -> EnsembleStats:
        """EnsembleStats: Thread-safe snapshot of execution counts and per-stage latencies."""
        with self._lock:
            return EnsembleStats(
                name=self._stats.name,
                executions=self._stats.executions,
                sleep_count=self._stats.sleep_count,
                wake_count=self._stats.wake_count,
                is_sleeping=self._sleeping,
                stage_last_ms=dict(self._stats.stage_last_ms),
            )

    def infer(
        self,
        inputs: Mapping[str, Any] | Any,
        *,
        return_dict: bool = False,
    ) -> Any:
        """Execute all stages in topological order under ``tensorplay.inference_mode()``.

        Args:
            inputs (Mapping[str, Any] | Any): Mapping from :attr:`input_keys` to
                input values, or a single value when the ensemble has exactly
                one external input key.
            return_dict (bool, optional): If ``True``, always return a dict
                keyed by :attr:`output_keys`, even for single-output ensembles.
                Defaults to ``False``.

        Returns:
            Any: Single output value when ``len(output_keys) == 1`` and
            ``return_dict=False``; otherwise a ``dict[str, Any]`` mapping each
            key in :attr:`output_keys` to its result.

        Raises:
            RuntimeError: If the ensemble is currently sleeping.
            TypeError: If a non-mapping input is supplied for a multi-input
                ensemble.
            KeyError: If any required key in :attr:`input_keys` is missing.
            ValueError: If a multi-output stage returns a mismatched number of
                outputs.
        """
        if self._sleeping:
            raise RuntimeError(
                f"GraphEnsemble '{self.name}' is sleeping; call wake() before infer()"
            )

        if isinstance(inputs, Mapping):
            env: dict[str, Any] = dict(inputs)
        elif len(self._external_inputs) == 1:
            env = {self._external_inputs[0]: inputs}
        else:
            raise TypeError(
                f"GraphEnsemble '{self.name}' expects a mapping with keys "
                f"{self._external_inputs}, got {type(inputs).__name__}"
            )

        missing = [k for k in self._external_inputs if k not in env]
        if missing:
            raise KeyError(f"Missing required ensemble inputs: {missing}")

        stage_timings: dict[str, float] = {}
        with tp.inference_mode():
            for node in self._order:
                args = [env[k] for k in node.inputs]
                t0 = time.perf_counter()
                res = _invoke_stage(node.stage, args)
                stage_timings[node.name] = (time.perf_counter() - t0) * 1000.0
                if len(node.outputs) == 1:
                    env[node.outputs[0]] = res
                else:
                    if not isinstance(res, (tuple, list)) or len(res) != len(node.outputs):
                        raise ValueError(
                            f"Node {node.name!r} declared {len(node.outputs)} outputs "
                            f"but returned {type(res).__name__}"
                        )
                    for key, val in zip(node.outputs, res):
                        env[key] = val

        with self._lock:
            self._stats.executions += 1
            self._stats.stage_last_ms = stage_timings

        if return_dict or len(self._output_keys) > 1:
            return {k: env[k] for k in self._output_keys}
        return env[self._output_keys[0]]

    def __call__(self, inputs: Mapping[str, Any] | Any, *, return_dict: bool = False) -> Any:
        return self.infer(inputs, return_dict=return_dict)

    def sleep(self, *, offload_weights: bool = True) -> int:
        """Propagate :meth:`GraphRuntime.sleep` across all unique managed stages.

        Args:
            offload_weights (bool, optional): Forwarded to each stage's
                ``sleep()`` hook. Defaults to ``True``.

        Returns:
            int: Total device bytes offloaded across all managed stages (``0``
            if already sleeping).
        """
        with self._lock:
            if self._sleeping:
                return 0
            total_freed = 0
            seen: set[int] = set()
            for node in self._order:
                stage = node.stage
                if id(stage) in seen:
                    continue
                seen.add(id(stage))
                sleep_fn = getattr(stage, "sleep", None)
                if callable(sleep_fn):
                    freed = sleep_fn(offload_weights=offload_weights)
                    if isinstance(freed, int):
                        total_freed += freed
            self._sleeping = True
            self._stats.sleep_count += 1
            return total_freed

    def wake(self) -> None:
        """Propagate :meth:`GraphRuntime.wake` across all unique managed stages."""
        with self._lock:
            if not self._sleeping:
                return
            seen: set[int] = set()
            for node in self._order:
                stage = node.stage
                if id(stage) in seen:
                    continue
                seen.add(id(stage))
                wake_fn = getattr(stage, "wake", None)
                if callable(wake_fn):
                    wake_fn()
            self._sleeping = False
            self._stats.wake_count += 1

    def close(self) -> None:
        """Propagate ``close()`` to every unique stage in the ensemble."""
        seen: set[int] = set()
        for node in self._order:
            stage = node.stage
            if id(stage) in seen:
                continue
            seen.add(id(stage))
            close_fn = getattr(stage, "close", None)
            if callable(close_fn):
                close_fn()
