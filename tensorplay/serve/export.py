# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Export hooks for ``GraphRuntime`` (.play v2, TensorRT .engine, ONNX)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tensorplay as tp

__all__ = [
    "export_play",
    "export_tensorrt_engine",
    "export_onnx",
    "export_artifact",
]


def _as_tuple(example_inputs: Any) -> tuple[Any, ...]:
    if isinstance(example_inputs, tuple):
        return example_inputs
    if isinstance(example_inputs, list):
        return tuple(example_inputs)
    return (example_inputs,)


def export_play(
    module: Any,
    example_inputs: Any,
    output_path: str | Path,
    *,
    dynamic_shapes: Any = None,
    **kwargs: Any,
) -> Path:
    """Compile and package ``module`` into a ``.play`` v2 archive.

    Attempts ahead-of-time compilation via ``tensorplay.export.play.compile_play``
    first and falls back to saving an :class:`~tensorplay.export.ExportedProgram`
    archive via ``save_play`` if native AOT codegen is unavailable.

    Args:
        module (Any): Module or callable to export.
        example_inputs (Any): Example input tensor or sequence of inputs.
        output_path (str | Path): Destination ``.play`` file path.
        dynamic_shapes (Any, optional): Optional dynamic shape specification
            forwarded to export/compilation.
        **kwargs: Additional keyword arguments forwarded to ``compile_play``.

    Returns:
        Path: Destination path of the written ``.play`` archive.
    """
    from tensorplay.export.play import compile_play, save_play

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = _as_tuple(example_inputs)
    try:
        compile_play(
            module,
            args,
            str(dest),
            dynamic_shapes=dynamic_shapes,
            **kwargs,
        )
    except Exception:
        # Fallback to ExportedProgram archive if AOT native codegen is unavailable.
        ep = tp.export.export(module, args, dynamic_shapes=dynamic_shapes)
        save_play(ep, str(dest))
    return dest


def export_tensorrt_engine(
    module: Any,
    example_inputs: Any,
    output_path: str | Path,
    *,
    precision: str = "fp16",
    refit: bool = False,
    **options: Any,
) -> Path:
    """Compile ``module`` via ``tensorplay-tensorrt`` and save an AOT ``.engine`` file.

    Args:
        module (Any): Module or callable to compile.
        example_inputs (Any): Example input tensor or sequence of inputs used
            to trigger compilation.
        output_path (str | Path): Destination TensorRT engine file path.
        precision (str, optional): Target TensorRT precision (e.g. ``"fp16"``,
            ``"fp32"``). Defaults to ``"fp16"``.
        refit (bool, optional): Whether to build a refittable TensorRT engine.
            Defaults to ``False``.
        **options: Additional backend compiler options.

    Returns:
        Path: Destination path of the saved TensorRT engine.

    Raises:
        RuntimeError: If ``tensorplay-tensorrt`` is not installed or the
            compiled callable does not expose a ``save()`` hook.
    """
    try:
        import tensorplay_tensorrt  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "export_tensorrt_engine requires the 'tensorplay-tensorrt' package"
        ) from exc

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = _as_tuple(example_inputs)
    compile_opts = {"precision": precision, "refit": refit, **options}
    compiled = tp.compile(module, backend="tensorrt", options=compile_opts)
    with tp.inference_mode():
        compiled(*args)

    saver = getattr(compiled, "save", None)
    if callable(saver):
        saver(str(dest))
        return dest
    runner = getattr(compiled, "runner", None) or getattr(compiled, "_runner", None)
    if runner is not None and callable(getattr(runner, "save", None)):
        runner.save(str(dest))
        return dest
    raise RuntimeError(
        "Compiled TensorRT callable does not expose a save() / runner.save() hook"
    )


def export_onnx(
    module: Any,
    example_inputs: Any,
    output_path: str | Path,
    *,
    opset_version: int = 18,
    dynamic_axes: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Path:
    """Export ``module`` to an ONNX file via ``tensorplay.onnx.export``.

    Args:
        module (Any): Module or callable to export.
        example_inputs (Any): Example input tensor or sequence of inputs.
        output_path (str | Path): Destination ``.onnx`` file path.
        opset_version (int, optional): Target ONNX opset version. Defaults to
            ``18``.
        dynamic_axes (dict[str, Any] | None, optional): Optional dynamic axes
            mapping forwarded to ``tensorplay.onnx.export``.
        **kwargs: Additional keyword arguments forwarded to
            ``tensorplay.onnx.export``.

    Returns:
        Path: Destination path of the written ``.onnx`` file.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = _as_tuple(example_inputs)
    tp.onnx.export(
        module,
        args,
        str(dest),
        opset_version=opset_version,
        dynamic_axes=dynamic_axes,
        **kwargs,
    )
    return dest


def export_artifact(
    module: Any,
    example_inputs: Any,
    output_path: str | Path,
    *,
    fmt: str = "auto",
    **kwargs: Any,
) -> Path:
    """Dispatch artifact export by ``fmt`` or output file suffix.

    Args:
        module (Any): Module or callable to export.
        example_inputs (Any): Example input tensor or sequence of inputs.
        output_path (str | Path): Destination artifact path.
        fmt (str, optional): Target format: ``"auto"`` (infer from ``.play``,
            ``.engine``/``.trt``/``.plan``, or ``.onnx`` suffix), ``"play"``,
            ``"engine"`` (or ``"trt"``/``"tensorrt"``), or ``"onnx"``.
        **kwargs: Additional keyword arguments forwarded to the selected
            exporter.

    Returns:
        Path: Destination path of the written artifact.

    Raises:
        ValueError: If ``fmt="auto"`` cannot infer a format from the file
            suffix, or if ``fmt`` is unsupported.
    """
    dest = Path(output_path)
    chosen = fmt.strip().lower()
    if chosen == "auto":
        suffix = dest.suffix.lower()
        if suffix == ".play":
            chosen = "play"
        elif suffix in (".engine", ".trt", ".plan"):
            chosen = "engine"
        elif suffix == ".onnx":
            chosen = "onnx"
        else:
            raise ValueError(
                f"Cannot infer export format from suffix {suffix!r}; pass fmt='play'|'engine'|'onnx'"
            )
    if chosen == "play":
        return export_play(module, example_inputs, dest, **kwargs)
    if chosen in ("engine", "trt", "tensorrt"):
        return export_tensorrt_engine(module, example_inputs, dest, **kwargs)
    if chosen == "onnx":
        return export_onnx(module, example_inputs, dest, **kwargs)
    raise ValueError(f"Unsupported export format {fmt!r}")
