"""Ahead-of-time C++20 static micro-tensor backend for edge/CPU/DSP/MCU targets."""

from .emitter import (
    HEADER_PATH,
    EdgeCppArtifact,
    EdgeCppRunner,
    compile_edge_cpp_swiglu,
    emit_edge_cpp_swiglu_source,
)

__all__ = [
    "HEADER_PATH",
    "EdgeCppArtifact",
    "EdgeCppRunner",
    "compile_edge_cpp_swiglu",
    "emit_edge_cpp_swiglu_source",
]
