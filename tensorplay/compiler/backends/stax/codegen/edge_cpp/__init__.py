"""Ahead-of-time C++20 static micro-tensor backend for edge/CPU/DSP/MCU targets."""

from .emitter import (
    HEADER_PATH,
    EdgeCppArtifact,
    EdgeCppQ4Runner,
    EdgeCppRunner,
    compile_edge_cpp_swiglu,
    compile_edge_cpp_swiglu_q4_0,
    dequantize_q4_0_numpy,
    emit_edge_cpp_swiglu_q4_0_source,
    emit_edge_cpp_swiglu_source,
    quantize_pack_q4_0_numpy,
)

__all__ = [
    "EdgeCppArtifact",
    "EdgeCppQ4Runner",
    "EdgeCppRunner",
    "HEADER_PATH",
    "compile_edge_cpp_swiglu",
    "compile_edge_cpp_swiglu_q4_0",
    "dequantize_q4_0_numpy",
    "emit_edge_cpp_swiglu_q4_0_source",
    "emit_edge_cpp_swiglu_source",
    "quantize_pack_q4_0_numpy",
]
