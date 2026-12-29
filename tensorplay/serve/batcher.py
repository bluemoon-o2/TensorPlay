# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Dynamic batch coalescing for stateless tensor-graph requests."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import tensorplay as tp
from tensorplay import Tensor

__all__ = ["BatchRequest", "DynamicBatcher"]


@dataclass
class BatchRequest:
    """Single queued request for :class:`DynamicBatcher`."""

    tensor: Tensor
    future: concurrent.futures.Future[Any]
    enqueue_time: float
    batch_size: int
    shape_key: tuple[tuple[int, ...], Any, str]


def _shape_signature(t: Tensor) -> tuple[tuple[int, ...], Any, str]:
    if t.dim() == 0:
        raise ValueError("DynamicBatcher requires tensors with a leading batch dimension (ndim >= 1)")
    return (tuple(int(s) for s in t.shape[1:]), t.dtype, str(t.device))


def _split_output(output: Any, sizes: Sequence[int]) -> list[Any]:
    if isinstance(output, Tensor):
        chunks = tp.split(output, list(sizes), dim=0)
        return list(chunks)
    if isinstance(output, tuple):
        per_elem = [_split_output(item, sizes) for item in output]
        return [tuple(per_elem[j][i] for j in range(len(per_elem))) for i in range(len(sizes))]
    if isinstance(output, list):
        per_elem = [_split_output(item, sizes) for item in output]
        return [[per_elem[j][i] for j in range(len(per_elem))] for i in range(len(sizes))]
    if isinstance(output, dict):
        per_key = {k: _split_output(v, sizes) for k, v in output.items()}
        return [{k: per_key[k][i] for k in per_key} for i in range(len(sizes))]
    return [output for _ in sizes]


class DynamicBatcher:
    """Coalesces concurrent stateless tensor requests into batched executions.

    Requests sharing identical non-batch trailing shape, dtype, and device are
    grouped up to ``max_batch_size`` within ``max_wait_ms`` milliseconds,
    concatenated along dim 0, executed in a single call to ``run_fn``, and
    split back to each caller's :class:`~concurrent.futures.Future`.
    """

    def __init__(
        self,
        run_fn: Callable[[Tensor], Any],
        *,
        max_batch_size: int = 16,
        max_wait_ms: float = 2.0,
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive, got {max_batch_size}")
        if max_wait_ms < 0.0:
            raise ValueError(f"max_wait_ms must be non-negative, got {max_wait_ms}")
        self._run_fn = run_fn
        self.max_batch_size = int(max_batch_size)
        self.max_wait_s = float(max_wait_ms) / 1000.0
        self._cond = threading.Condition()
        self._queue: list[BatchRequest] = []
        self._running = False
        self._thread: threading.Thread | None = None
        self.batches_executed = 0
        self.requests_served = 0

    def start(self) -> "DynamicBatcher":
        """Start the background batch-coalescing worker thread if not already running.

        Returns:
            DynamicBatcher: ``self`` for convenient chaining or context-manager
            use.
        """
        with self._cond:
            if self._running:
                return self
            self._running = True
            self._thread = threading.Thread(
                target=self._worker_loop, name="tp-graph-batcher", daemon=True
            )
            self._thread.start()
        return self

    def stop(self, *, wait: bool = True) -> None:
        """Signal the background batcher worker thread to stop.

        Args:
            wait (bool, optional): If ``True``, join the worker thread (up to
                5 seconds) until queued work drains. Defaults to ``True``.
        """
        with self._cond:
            self._running = False
            self._cond.notify_all()
            thread = self._thread
            self._thread = None
        if wait and thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def __enter__(self) -> "DynamicBatcher":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop(wait=True)

    def submit(self, tensor: Tensor) -> concurrent.futures.Future[Any]:
        """Enqueue a request tensor for asynchronous coalesced execution.

        Lazily starts the worker thread on first submission.

        Args:
            tensor (Tensor): Input tensor with leading batch dimension
                (shape ``[B_i, ...]``, ``ndim >= 1``).

        Returns:
            concurrent.futures.Future[Any]: Future resolved with the caller's
            slice of the batched ``run_fn`` output.

        Raises:
            ValueError: If ``tensor`` is 0-D (lacks a batch dimension).
        """
        sig = _shape_signature(tensor)
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        req = BatchRequest(
            tensor=tensor,
            future=fut,
            enqueue_time=time.monotonic(),
            batch_size=int(tensor.shape[0]),
            shape_key=sig,
        )
        with self._cond:
            if not self._running:
                self.start()
            self._queue.append(req)
            self._cond.notify_all()
        return fut

    def run_batch(self, tensors: Sequence[Tensor]) -> list[Any]:
        """Synchronously coalesce and execute a sequence of request tensors.

        Groups tensors with matching trailing shape, dtype, and device into
        chunks up to ``max_batch_size``, invokes ``run_fn`` once per chunk, and
        returns per-request outputs in the original input order.

        Args:
            tensors (Sequence[Tensor]): Sequence of tensors with leading batch
                dimensions (``ndim >= 1``).

        Returns:
            list[Any]: Outputs corresponding 1-to-1 with ``tensors``.

        Raises:
            ValueError: If any tensor in ``tensors`` is 0-D.
        """
        if not tensors:
            return []
        # Group by shape signature while preserving input order.
        results: list[Any] = [None] * len(tensors)
        groups: dict[tuple[tuple[int, ...], Any, str], list[tuple[int, Tensor]]] = {}
        for idx, t in enumerate(tensors):
            groups.setdefault(_shape_signature(t), []).append((idx, t))

        for items in groups.values():
            pos = 0
            while pos < len(items):
                chunk: list[tuple[int, Tensor]] = []
                total_b = 0
                while pos < len(items):
                    idx, t = items[pos]
                    b = int(t.shape[0])
                    if chunk and total_b + b > self.max_batch_size:
                        break
                    chunk.append((idx, t))
                    total_b += b
                    pos += 1
                batched = tp.cat([t for _, t in chunk], dim=0) if len(chunk) > 1 else chunk[0][1]
                out = self._run_fn(batched)
                sizes = [int(t.shape[0]) for _, t in chunk]
                pieces = _split_output(out, sizes) if len(chunk) > 1 else [out]
                for (orig_idx, _), piece in zip(chunk, pieces):
                    results[orig_idx] = piece
                self.batches_executed += 1
                self.requests_served += len(chunk)
        return results

    def _pop_next_batch(self) -> list[BatchRequest]:
        with self._cond:
            while not self._queue and self._running:
                self._cond.wait(timeout=0.05)
            if not self._queue:
                return []

            head = self._queue[0]
            deadline = head.enqueue_time + self.max_wait_s
            while self._running:
                matching_total = sum(
                    r.batch_size for r in self._queue if r.shape_key == head.shape_key
                )
                if matching_total >= self.max_batch_size:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)

            selected: list[BatchRequest] = []
            leftover: list[BatchRequest] = []
            total_b = 0
            for req in self._queue:
                if (
                    req.shape_key == head.shape_key
                    and (not selected or total_b + req.batch_size <= self.max_batch_size)
                ):
                    selected.append(req)
                    total_b += req.batch_size
                else:
                    leftover.append(req)
            self._queue = leftover
            return selected

    def _worker_loop(self) -> None:
        while True:
            batch = self._pop_next_batch()
            if not batch:
                with self._cond:
                    if not self._running and not self._queue:
                        return
                continue
            try:
                batched = (
                    tp.cat([r.tensor for r in batch], dim=0)
                    if len(batch) > 1
                    else batch[0].tensor
                )
                out = self._run_fn(batched)
                sizes = [r.batch_size for r in batch]
                pieces = _split_output(out, sizes) if len(batch) > 1 else [out]
                for req, piece in zip(batch, pieces):
                    if not req.future.done():
                        req.future.set_result(piece)
                self.batches_executed += 1
                self.requests_served += len(batch)
            except Exception as exc:
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(exc)
