"""Graph capture, dynamic shape declarations, and ``.play`` model executables."""

from typing import Any

from .decomp_utils import CustomDecompTable
from .custom_obj import register_dataclass
from .play import (
    PLAY_EXTENSION,
    PLAY_MAGIC,
    PlayFormatError,
    PlayManifest,
    PlayRunner,
    WeightType,
    compile_play,
    inspect_play,
    is_play_file,
    load_play,
    load_play_programs,
    probe_intel_npu,
    probe_play_delegate,
    save_play,
)
from .dynamic_shapes import (
    AdditionalInputs,
    Constraint,
    ConstraintsExceededError,
    DerivedDim,
    Dim,
    ShapesCollection,
    dims,
    refine_dynamic_shapes_from_suggested_fixes,
)
from .exported_program import (
    EqualityConstraint,
    ExportedProgram,
    ModuleCallEntry,
    ModuleCallSignature,
    default_decompositions,
)
from .graph_signature import (
    ArgumentSpec,
    ConstantArgument,
    CustomObjArgument,
    ExportBackwardSignature,
    ExportGraphSignature,
    GraphSignature,
    InputKind,
    InputSpec,
    OutputKind,
    OutputSpec,
    SymBoolArgument,
    SymFloatArgument,
    SymIntArgument,
    TensorArgument,
    TokenArgument,
)
from ._trace import export, export_for_training
from ._draft_export import draft_export

from .unflatten import FlatArgsAdapter, UnflattenedModule, unflatten

__all__ = [
    "AdditionalInputs",
    "ArgumentSpec",
    "ConstantArgument",
    "Constraint",
    "ConstraintsExceededError",
    "CustomDecompTable",
    "CustomObjArgument",
    "DerivedDim",
    "Dim",
    "EqualityConstraint",
    "ExportBackwardSignature",
    "ExportGraphSignature",
    "ExportedProgram",
    "FlatArgsAdapter",
    "GraphSignature",
    "InputKind",
    "InputSpec",
    "ModuleCallEntry",
    "ModuleCallSignature",
    "OutputKind",
    "OutputSpec",
    "PLAY_EXTENSION",
    "PLAY_MAGIC",
    "PlayFormatError",
    "PlayManifest",
    "PlayRunner",
    "ShapesCollection",
    "SymBoolArgument",
    "SymFloatArgument",
    "SymIntArgument",
    "TensorArgument",
    "TokenArgument",
    "UnflattenedModule",
    "WeightType",
    "compile_play",
    "default_decompositions",
    "dims",
    "draft_export",
    "export",
    "export_for_training",
    "inspect_play",
    "is_play_file",
    "load",
    "load_play",
    "load_play_programs",
    "probe_intel_npu",
    "probe_play_delegate",
    "refine_dynamic_shapes_from_suggested_fixes",
    "register_dataclass",
    "save",
    "save_play",
    "unflatten",
]


def save(
    ep: Any,
    f: Any,
    *,
    extra_files: dict[str, Any] | None = None,
    external_weights: bool = False,
) -> None:
    """Save an :class:`ExportedProgram` to a page-aligned, zero-pickle ``.play`` image."""

    if not isinstance(ep, ExportedProgram):
        raise TypeError(
            f"The 'ep' parameter must be an ExportedProgram, got {type(ep).__name__}"
        )
    save_play(ep, f, extra_files=extra_files, external_weights=external_weights)


def load(
    f: Any,
    *,
    extra_files: dict[str, Any] | None = None,
    model_name: str | None = None,
    verify: bool = False,
) -> Any:
    """Load an :class:`ExportedProgram` previously written by :func:`save`."""

    kwargs: dict[str, Any] = {
        "device": "ir",
        "verify": verify,
        "allow_ir_fallback": True,
    }
    if model_name is not None:
        kwargs["model_name"] = model_name
    runner = load_play(f, **kwargs)
    if extra_files is not None:
        extra_files.update(runner.extra_files)
    if runner.exported_program is None:
        raise ValueError("the .play image does not contain an exported program")
    return runner.exported_program
