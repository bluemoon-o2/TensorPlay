"""Built-in kernel provider implementations (CuTeDSL, TileLang, Triton, Edge C++)."""

from __future__ import annotations

import shutil

from .base import KernelProvider
from ..runtime import triton_compat
from ..target_registry import BackendCapabilitySpec, TargetSpec


class CuTeDSLKernelProvider(KernelProvider):
    """CUTLASS Python DSL provider for NVIDIA Ampere/Hopper/Blackwell targets."""

    name = "cutedsl"
    priority = 85

    def is_available(self, target: TargetSpec) -> bool:
        if target.topology.vendor != "nvidia" or target.topology.backend_kind != "cuda":
            return False
        try:
            import cutlass  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            return False
        return True

    def capabilities(self, target: TargetSpec) -> BackendCapabilitySpec:
        caps = BackendCapabilitySpec(
            smem_alloc=True,
            async_pipe=True,
            explicit_layout=True,
            cooperative_grid=True,
            tma_descriptor=target.capabilities.tma_descriptor,
            warp_specialize=target.capabilities.warp_specialize,
            async_mma=target.capabilities.async_mma,
            pdl=target.capabilities.pdl,
        )
        return target.capabilities.intersect(caps)


class TileLangKernelProvider(KernelProvider):
    """TileLang provider for structured tile kernels across CUDA/HIP/NPU."""

    name = "tilelang"
    priority = 70

    def is_available(self, target: TargetSpec) -> bool:
        if target.topology.backend_kind not in ("cuda", "hip", "maca", "npu"):
            return False
        try:
            import tilelang  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            return False
        return True

    def capabilities(self, target: TargetSpec) -> BackendCapabilitySpec:
        caps = BackendCapabilitySpec(
            smem_alloc=True,
            async_pipe=True,
            explicit_layout=True,
            warp_specialize=target.capabilities.warp_specialize,
            tma_descriptor=target.capabilities.tma_descriptor,
            dsa_explicit_buffers=target.capabilities.dsa_explicit_buffers,
        )
        return target.capabilities.intersect(caps)


class TritonKernelProvider(KernelProvider):
    """Standard and vendor Triton provider."""

    name = "triton"
    priority = 60

    def is_available(self, target: TargetSpec) -> bool:
        if target.topology.backend_kind in ("cpu", "hexagon", "mcu"):
            return False
        return triton_compat.triton is not None

    def capabilities(self, target: TargetSpec) -> BackendCapabilitySpec:
        caps = BackendCapabilitySpec(
            warp_specialize=bool(triton_compat.HAS_WARP_SPEC and target.capabilities.warp_specialize),
            tma_descriptor=bool(
                triton_compat.has_triton_block_ptr() and target.capabilities.tma_descriptor
            ),
            cooperative_grid=target.capabilities.cooperative_grid,
            pdl=target.capabilities.pdl,
        )
        return target.capabilities.intersect(caps)


class EdgeCppKernelProvider(KernelProvider):
    """Ahead-of-time C++20 static micro-tensor provider for CPU, DSP, RISC-V, and MCU."""

    name = "edge_cpp"
    priority = 50

    def is_available(self, target: TargetSpec) -> bool:
        if not target.capabilities.static_cpp_microkernel:
            return False
        return any(shutil.which(cc) is not None for cc in ("g++", "clang++", "c++"))

    def capabilities(self, target: TargetSpec) -> BackendCapabilitySpec:
        return BackendCapabilitySpec(
            static_cpp_microkernel=True,
            dsa_explicit_buffers=target.capabilities.dsa_explicit_buffers,
        )


__all__ = [
    "CuTeDSLKernelProvider",
    "EdgeCppKernelProvider",
    "TileLangKernelProvider",
    "TritonKernelProvider",
]
