"""Graph capture, dynamic shape declarations, and exported programs."""

from typing import Any

from .decomp_utils import CustomDecompTable
from .custom_obj import register_dataclass
from .play import (
    PLAY_EXTENSION,
    PLAY_MAGIC,
    PlayFormatError,
    PlayManifest,
    PlayRunner,
    compile_play,
    inspect_play,
    is_play_file,
    load_play,
    save_play,
)
from .pt2_archive import (
    PT2ArchiveContents,
    TPCompiledModel,
    WeightType,
    load_pt2,
    package_pt2,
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
    "PT2ArchiveContents",
    "PlayFormatError",
    "PlayManifest",
    "PlayRunner",
    "TPCompiledModel",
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
    "load_play",
    "refine_dynamic_shapes_from_suggested_fixes",
    "register_dataclass",
    "save",
    "save_play",
    "load",
    "unflatten",
]


def save(
    ep: Any,
    f: Any,
    *,
    extra_files: dict[str, Any] | None = None,
    opset_version: dict[str, int] | None = None,
    pickle_protocol: int = 4,
) -> None:
    """Save an :class:`ExportedProgram` to a ``.play`` or ``.pt2`` file/buffer."""

    import os

    if not isinstance(ep, ExportedProgram):
        raise TypeError(
            f"The 'ep' parameter must be an ExportedProgram, got {type(ep).__name__}"
        )
    if isinstance(f, (str, os.PathLike)) and os.fspath(f).lower().endswith(
        PLAY_EXTENSION
    ):
        save_play(ep, f, extra_files=extra_files)
        return
    package_pt2(
        f,
        exported_programs=ep,
        extra_files=extra_files,
        opset_version=opset_version,
        pickle_protocol=pickle_protocol,
    )


def load(
    f: Any,
    *,
    extra_files: dict[str, Any] | None = None,
    expected_opset_version: dict[str, int] | None = None,
) -> Any:
    """Load an :class:`ExportedProgram` previously written by :func:`save`."""

    if is_play_file(f):
        runner = load_play(f, device="ir", allow_ir_fallback=True)
        if extra_files is not None:
            extra_files.update(runner.extra_files)
        if runner.exported_program is None:
            raise ValueError("the .play image does not contain an exported program")
        return runner.exported_program
    contents = load_pt2(f, expected_opset_version=expected_opset_version)
    if extra_files is not None:
        extra_files.update(contents.extra_files)
    if not contents.exported_programs:
        raise ValueError("the archive does not contain an exported program")
    return contents.exported_programs["model"]
