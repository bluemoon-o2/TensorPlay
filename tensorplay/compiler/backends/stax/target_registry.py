"""Hardware target registry, device topology profiles, and capability specs.

Centralizes architectural properties (compute units, memory hierarchy, warp
geometry, binary format, cost-model parameters) and fine-grained kernel
capabilities across GPU, accelerator, DSA, and edge targets.  Out-of-tree
device plugins can register or override target specs without modifying Stax
core scheduling or codegen modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import os
import re
from typing import Any


@dataclass(frozen=True)
class DeviceTopology:
    """Physical and microarchitectural parameters of a compute target."""

    profile_id: str
    target_name: str
    vendor: str
    backend_kind: str
    arch: str
    warp_size: int
    binary_ext: str
    sm_count: int
    l2_cache_bytes: int
    shared_memory_per_sm_bytes: int
    max_warps_per_sm: int = 48
    max_threads_per_sm: int = 1536
    max_blocks_per_sm: int = 16
    registers_per_sm: int = 65536
    dram_bandwidth_gbps: float = 900.0
    clock_mhz: float = 1700.0
    warpgroup_warps: int = 4
    simt_fma_per_sm_cycle: int = 64
    tensor_core_mac_per_sm_cycle: int = 512
    dp4a_mac_per_sm_cycle: int = 256
    grid_sync_cycles: int = 2200
    ordinary_launch_cycles: int = 2800
    inter_chip_bandwidth_gbps: float = 100.0
    inter_chip_collective_latency_cycles: float = 8000.0

    def bandwidth_bytes_per_cycle(self) -> float:
        """Estimated DRAM bandwidth in bytes per core clock cycle."""
        ghz = max(self.clock_mhz * 1e-3, 1e-6)
        return max(1.0, self.dram_bandwidth_gbps / ghz)

    def default_cooperative_grid(self) -> tuple[int, int]:
        """Choose a balanced 2D CTA grid `(y, x)` for cooperative megakernels."""
        if self.sm_count < 8:
            return (1, max(1, self.sm_count))
        x = min(16, 1 << ((self.sm_count // 4).bit_length() - 1))
        y = max(1, (self.sm_count // x) & ~1)
        if y == 0:
            y = max(1, self.sm_count // x)
        return (y, x)

    def estimate_occupancy(
        self,
        *,
        registers_per_thread: int | None,
        num_warps: int,
        shared_memory_bytes: int,
    ) -> dict[str, Any]:
        """Estimate active CTA waves per SM and identify the primary limiter."""
        warps = max(1, int(num_warps))
        warp_width = max(1, self.warp_size)
        threads_per_cta = warps * warp_width

        warp_bound = max(0, self.max_warps_per_sm // warps)
        thread_bound = max(0, self.max_threads_per_sm // threads_per_cta)
        block_bound = self.max_blocks_per_sm

        if registers_per_thread and registers_per_thread > 0 and self.registers_per_sm > 0:
            regs_per_warp = math.ceil((registers_per_thread * warp_width) / 256.0) * 256
            reg_bound = self.registers_per_sm // max(1, regs_per_warp * warps)
        else:
            reg_bound = block_bound

        if shared_memory_bytes > 0 and self.shared_memory_per_sm_bytes > 0:
            smem_bound = self.shared_memory_per_sm_bytes // shared_memory_bytes
        else:
            smem_bound = block_bound

        bounds = {
            "warps": warp_bound,
            "threads": thread_bound,
            "blocks": block_bound,
            "registers": reg_bound,
            "shared_memory": smem_bound,
        }
        waves = min(bounds.values())
        limiter = min(bounds, key=lambda k: bounds[k])
        active_warps = min(self.max_warps_per_sm, waves * warps)
        occupancy_ratio = (
            active_warps / float(self.max_warps_per_sm)
            if self.max_warps_per_sm > 0
            else 0.0
        )
        return {
            "waves_per_sm": waves,
            "active_warps_per_sm": active_warps,
            "occupancy_ratio": round(occupancy_ratio, 4),
            "limiter": limiter,
            "bounds": bounds,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BackendCapabilitySpec:
    """Fine-grained kernel and execution capabilities for a target/provider."""

    smem_alloc: bool = False
    smem_local_ptr: bool = False
    async_pipe: bool = False
    cluster_pipe: bool = False
    warp_specialize: bool = False
    async_mma: bool = False
    tma_descriptor: bool = False
    raw_tensor_map_table: bool = False
    explicit_layout: bool = False
    non_po2_tiled_smem: bool = False
    pdl: bool = False
    cooperative_grid: bool = False
    device_remote_comm: bool = False
    dsa_explicit_buffers: bool = False
    raw_inline_dialect: bool = False
    static_cpp_microkernel: bool = False

    def supports(self, *capabilities: str) -> bool:
        return all(bool(getattr(self, cap, False)) for cap in capabilities)

    def missing(self, *capabilities: str) -> tuple[str, ...]:
        return tuple(cap for cap in capabilities if not getattr(self, cap, False))

    def union(self, other: BackendCapabilitySpec) -> BackendCapabilitySpec:
        merged = {
            name: bool(getattr(self, name) or getattr(other, name))
            for name in self.__dataclass_fields__
        }
        return BackendCapabilitySpec(**merged)

    def intersect(self, other: BackendCapabilitySpec) -> BackendCapabilitySpec:
        merged = {
            name: bool(getattr(self, name) and getattr(other, name))
            for name in self.__dataclass_fields__
        }
        return BackendCapabilitySpec(**merged)

    def enabled_names(self) -> tuple[str, ...]:
        return tuple(
            name for name in self.__dataclass_fields__ if getattr(self, name)
        )

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass(frozen=True)
class TargetSpec:
    """Complete hardware specification combining topology, capabilities, and SDK info."""

    topology: DeviceTopology
    capabilities: BackendCapabilitySpec
    sdk_env_vars: tuple[str, ...] = ()
    driver_libs: tuple[str, ...] = ()
    notes: str = ""

    @property
    def name(self) -> str:
        return self.topology.target_name

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "topology": self.topology.to_dict(),
            "capabilities": self.capabilities.to_dict(),
            "sdk_env_vars": list(self.sdk_env_vars),
            "driver_libs": list(self.driver_libs),
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Built-in target catalog spanning 17 accelerator/DSA families + edge targets
# ---------------------------------------------------------------------------

def _builtin_target_specs() -> dict[str, TargetSpec]:
    specs: list[TargetSpec] = [
        # --- NVIDIA CUDA / TileIR ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="nvidia-a100-sxm",
                target_name="nvidia-sm80",
                vendor="nvidia",
                backend_kind="cuda",
                arch="sm_80",
                warp_size=32,
                binary_ext="cubin",
                sm_count=108,
                l2_cache_bytes=40 * 1024 * 1024,
                shared_memory_per_sm_bytes=164 * 1024,
                max_warps_per_sm=64,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=2039.0,
                clock_mhz=1410.0,
                tensor_core_mac_per_sm_cycle=1024,
                inter_chip_bandwidth_gbps=300.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                explicit_layout=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("CUDA_HOME", "CUDA_PATH"),
            driver_libs=("libcuda.so.1", "libcudart.so"),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="nvidia-rtx3090",
                target_name="nvidia-sm86",
                vendor="nvidia",
                backend_kind="cuda",
                arch="sm_86",
                warp_size=32,
                binary_ext="cubin",
                sm_count=82,
                l2_cache_bytes=6 * 1024 * 1024,
                shared_memory_per_sm_bytes=100 * 1024,
                max_warps_per_sm=48,
                max_threads_per_sm=1536,
                max_blocks_per_sm=16,
                dram_bandwidth_gbps=936.2,
                clock_mhz=1695.0,
                tensor_core_mac_per_sm_cycle=512,
                inter_chip_bandwidth_gbps=56.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                explicit_layout=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("CUDA_HOME", "CUDA_PATH"),
            driver_libs=("libcuda.so.1", "libcudart.so"),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="nvidia-rtx4090",
                target_name="nvidia-sm89",
                vendor="nvidia",
                backend_kind="cuda",
                arch="sm_89",
                warp_size=32,
                binary_ext="cubin",
                sm_count=128,
                l2_cache_bytes=72 * 1024 * 1024,
                shared_memory_per_sm_bytes=100 * 1024,
                max_warps_per_sm=48,
                max_threads_per_sm=1536,
                max_blocks_per_sm=24,
                dram_bandwidth_gbps=1008.0,
                clock_mhz=2520.0,
                tensor_core_mac_per_sm_cycle=512,
                inter_chip_bandwidth_gbps=31.5,
                inter_chip_collective_latency_cycles=37800.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                explicit_layout=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("CUDA_HOME", "CUDA_PATH"),
            driver_libs=("libcuda.so.1", "libcudart.so"),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="nvidia-h800-sxm",
                target_name="nvidia-sm90",
                vendor="nvidia",
                backend_kind="cuda",
                arch="sm_90a",
                warp_size=32,
                binary_ext="cubin",
                sm_count=132,
                l2_cache_bytes=50 * 1024 * 1024,
                shared_memory_per_sm_bytes=228 * 1024,
                max_warps_per_sm=64,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=3352.32,
                clock_mhz=1755.0,
                tensor_core_mac_per_sm_cycle=2048,
                inter_chip_bandwidth_gbps=200.0,
                inter_chip_collective_latency_cycles=8000.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                cluster_pipe=True,
                warp_specialize=True,
                async_mma=True,
                tma_descriptor=True,
                raw_tensor_map_table=True,
                explicit_layout=True,
                non_po2_tiled_smem=True,
                pdl=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("CUDA_HOME", "CUDA_PATH"),
            driver_libs=("libcuda.so.1", "libcudart.so"),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="nvidia-b200-sxm",
                target_name="nvidia-sm100",
                vendor="nvidia",
                backend_kind="cuda",
                arch="sm_100a",
                warp_size=32,
                binary_ext="cubin",
                sm_count=148,
                l2_cache_bytes=126 * 1024 * 1024,
                shared_memory_per_sm_bytes=228 * 1024,
                max_warps_per_sm=64,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=8000.0,
                clock_mhz=1850.0,
                tensor_core_mac_per_sm_cycle=4096,
                inter_chip_bandwidth_gbps=900.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                cluster_pipe=True,
                warp_specialize=True,
                async_mma=True,
                tma_descriptor=True,
                raw_tensor_map_table=True,
                explicit_layout=True,
                non_po2_tiled_smem=True,
                pdl=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("CUDA_HOME", "CUDA_PATH"),
            driver_libs=("libcuda.so.1", "libcudart.so"),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="nvidia-rtx5090",
                target_name="nvidia-sm120",
                vendor="nvidia",
                backend_kind="cuda",
                arch="sm_120",
                warp_size=32,
                binary_ext="cubin",
                sm_count=170,
                l2_cache_bytes=96 * 1024 * 1024,
                shared_memory_per_sm_bytes=100 * 1024,
                max_warps_per_sm=48,
                max_threads_per_sm=1536,
                max_blocks_per_sm=24,
                dram_bandwidth_gbps=1792.0,
                clock_mhz=2407.0,
                tensor_core_mac_per_sm_cycle=1024,
                inter_chip_bandwidth_gbps=63.0,
                inter_chip_collective_latency_cycles=36105.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                async_mma=True,
                tma_descriptor=True,
                raw_tensor_map_table=True,
                explicit_layout=True,
                non_po2_tiled_smem=True,
                pdl=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("CUDA_HOME", "CUDA_PATH"),
            driver_libs=("libcuda.so.1", "libcudart.so"),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="nvidia-tileir-sm90",
                target_name="nvidia-tileir",
                vendor="nvidia",
                backend_kind="tileir",
                arch="sm_90a",
                warp_size=32,
                binary_ext="cubin",
                sm_count=132,
                l2_cache_bytes=50 * 1024 * 1024,
                shared_memory_per_sm_bytes=228 * 1024,
                max_warps_per_sm=64,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=3352.32,
                clock_mhz=1755.0,
            ),
            capabilities=BackendCapabilitySpec(
                tma_descriptor=True,
                explicit_layout=True,
            ),
            sdk_env_vars=("CUDA_HOME",),
            driver_libs=("libcuda.so.1",),
            notes="TileIR view/memory-token backend for NVIDIA accelerators.",
        ),
        # --- AMD ROCm / RDNA & CDNA ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="amd-mi300x",
                target_name="amd-gfx942",
                vendor="amd",
                backend_kind="hip",
                arch="gfx942",
                warp_size=64,
                binary_ext="hsaco",
                sm_count=304,
                l2_cache_bytes=256 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=5300.0,
                clock_mhz=2100.0,
                inter_chip_bandwidth_gbps=448.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                cooperative_grid=True,
            ),
            sdk_env_vars=("ROCM_PATH", "HIP_PATH"),
            driver_libs=("libamdhip64.so",),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="amd-rdna3-w7900",
                target_name="amd-gfx1100",
                vendor="amd",
                backend_kind="hip",
                arch="gfx1100",
                warp_size=32,
                binary_ext="hsaco",
                sm_count=96,
                l2_cache_bytes=96 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=864.0,
                clock_mhz=2500.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                cooperative_grid=True,
            ),
            sdk_env_vars=("ROCM_PATH", "HIP_PATH"),
            driver_libs=("libamdhip64.so",),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="amd-rdna35-8060s",
                target_name="amd-gfx1151",
                vendor="amd",
                backend_kind="hip",
                arch="gfx1151",
                warp_size=32,
                binary_ext="hsaco",
                sm_count=40,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=256.0,
                clock_mhz=2900.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                cooperative_grid=True,
                static_cpp_microkernel=True,
            ),
            sdk_env_vars=("ROCM_PATH", "HIP_PATH"),
            driver_libs=("libamdhip64.so",),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="amd-rdna4-r9700",
                target_name="amd-gfx1201",
                vendor="amd",
                backend_kind="hip",
                arch="gfx1201",
                warp_size=32,
                binary_ext="hsaco",
                sm_count=64,
                l2_cache_bytes=64 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=640.0,
                clock_mhz=2970.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                cooperative_grid=True,
            ),
            sdk_env_vars=("ROCM_PATH", "HIP_PATH"),
            driver_libs=("libamdhip64.so",),
        ),
        # --- MetaX C500 / C550 (HPCC / MACA, 64-lane) ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="metax-c550",
                target_name="metax-c550",
                vendor="metax",
                backend_kind="maca",
                arch="htcore1002",
                warp_size=64,
                binary_ext="mcfatbin",
                sm_count=104,
                l2_cache_bytes=8 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                registers_per_sm=131072,
                dram_bandwidth_gbps=1600.0,
                clock_mhz=1600.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                explicit_layout=True,
                cooperative_grid=True,
            ),
            sdk_env_vars=("HPCC_PATH", "MACA_PATH"),
            driver_libs=("libhcruntime.so", "libmcruntime.so"),
        ),
        # --- Iluvatar CoreX (BI-V150 / MR100, 64-lane) ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="iluvatar-bi-v150",
                target_name="iluvatar-bi-v150",
                vendor="iluvatar",
                backend_kind="corex",
                arch="ivcore11",
                warp_size=64,
                binary_ext="cubin",
                sm_count=16,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=128 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=1200.0,
                clock_mhz=1500.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                explicit_layout=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
                static_cpp_microkernel=True,
            ),
            sdk_env_vars=("COREX_PATH",),
            driver_libs=("libcuda.so.1",),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="iluvatar-mr100",
                target_name="iluvatar-mr100",
                vendor="iluvatar",
                backend_kind="corex",
                arch="ivcore20",
                warp_size=64,
                binary_ext="cubin",
                sm_count=32,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=128 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=1024.0,
                clock_mhz=1500.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                explicit_layout=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("COREX_PATH",),
            driver_libs=("libcuda.so.1",),
        ),
        # --- Huawei Ascend NPU (910B / 910C) ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="ascend-910c-24aic",
                target_name="ascend-910",
                vendor="ascend",
                backend_kind="npu",
                arch="Ascend910_93",
                warp_size=32,
                binary_ext="npubin",
                sm_count=24,
                l2_cache_bytes=192 * 1024 * 1024,
                shared_memory_per_sm_bytes=256 * 1024,
                max_warps_per_sm=16,
                max_threads_per_sm=512,
                max_blocks_per_sm=24,
                dram_bandwidth_gbps=1555.0,
                clock_mhz=1600.0,
            ),
            capabilities=BackendCapabilitySpec(
                async_pipe=True,
                device_remote_comm=True,
                dsa_explicit_buffers=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"),
            driver_libs=("libascendcl.so",),
            notes="Cube/Vector DSA with explicit UB/L1/L0 on-chip memory hierarchy.",
        ),
        # --- Moore Threads MUSA ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="mthreads-s4000",
                target_name="mthreads-mp22",
                vendor="mthreads",
                backend_kind="musa",
                arch="mp_22",
                warp_size=128,
                binary_ext="mubin",
                sm_count=128,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=96 * 1024,
                max_warps_per_sm=16,
                max_threads_per_sm=2048,
                max_blocks_per_sm=16,
                dram_bandwidth_gbps=768.0,
                clock_mhz=1800.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                cooperative_grid=True,
                device_remote_comm=True,
            ),
            sdk_env_vars=("MUSA_HOME",),
            driver_libs=("libmusa.so", "libmusart.so"),
            notes="MTT S4000 (mp_22): warpSize=128, 96 KiB SMEM/SM, BF16/FP16/INT8 tensor cores.",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="mthreads-s5000",
                target_name="mthreads-mp31",
                vendor="mthreads",
                backend_kind="musa",
                arch="mp_31",
                warp_size=32,
                binary_ext="mubin",
                sm_count=128,
                l2_cache_bytes=64 * 1024 * 1024,
                shared_memory_per_sm_bytes=228 * 1024,
                max_warps_per_sm=48,
                max_threads_per_sm=1536,
                max_blocks_per_sm=24,
                dram_bandwidth_gbps=1600.0,
                clock_mhz=1900.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                async_mma=True,
                tma_descriptor=True,
                cooperative_grid=True,
                device_remote_comm=True,
            ),
            sdk_env_vars=("MUSA_HOME",),
            driver_libs=("libmusa.so", "libmusart.so"),
            notes="MTT S5000 / PH1 (mp_31): warpSize=32, 228 KiB SMEM/SM, TME, SQMMA, native FP8.",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="mthreads-ph1s",
                target_name="mthreads-mp32",
                vendor="mthreads",
                backend_kind="musa",
                arch="mp_32",
                warp_size=32,
                binary_ext="mubin",
                sm_count=128,
                l2_cache_bytes=64 * 1024 * 1024,
                shared_memory_per_sm_bytes=228 * 1024,
                max_warps_per_sm=48,
                max_threads_per_sm=1536,
                max_blocks_per_sm=24,
                dram_bandwidth_gbps=1600.0,
                clock_mhz=1900.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                async_mma=True,
                tma_descriptor=True,
                cooperative_grid=True,
                device_remote_comm=True,
            ),
            sdk_env_vars=("MUSA_HOME",),
            driver_libs=("libmusa.so", "libmusart.so"),
            notes="MTT PH1S (mp_32): warpSize=32, 228 KiB SMEM/SM, TME, SQMMA, native FP8.",
        ),
        # --- Enflame GCU ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="enflame-gcu400",
                target_name="enflame-gcu400",
                vendor="enflame",
                backend_kind="gcu",
                arch="gcu400",
                warp_size=1,
                binary_ext="fatbin",
                sm_count=24,
                l2_cache_bytes=96 * 1024 * 1024,
                shared_memory_per_sm_bytes=512 * 1024,
                max_warps_per_sm=16,
                max_threads_per_sm=256,
                max_blocks_per_sm=16,
                dram_bandwidth_gbps=1600.0,
                clock_mhz=1500.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                cluster_pipe=True,
                warp_specialize=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("TOPS_PATH", "ENFLAME_ROOT"),
            driver_libs=("libtopsrt.so",),
        ),
        # --- Cambricon MLU ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="cambricon-mlu590",
                target_name="cambricon-mlu590",
                vendor="cambricon",
                backend_kind="mlu",
                arch="mlu590",
                warp_size=1,
                binary_ext="mlubin",
                sm_count=48,
                l2_cache_bytes=96 * 1024 * 1024,
                shared_memory_per_sm_bytes=512 * 1024,
                max_warps_per_sm=16,
                max_threads_per_sm=256,
                max_blocks_per_sm=16,
                dram_bandwidth_gbps=2048.0,
                clock_mhz=1500.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
                device_remote_comm=True,
            ),
            sdk_env_vars=("NEUWARE_HOME",),
            driver_libs=("libcnrt.so", "libcnnl.so"),
        ),
        # --- Hygon HCU (DCU, HIP-compatible, modern wave64 family) ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="hcu-dcu-gfx928",
                target_name="hcu-gfx928",
                vendor="hygon",
                backend_kind="hip",
                arch="gfx928",
                warp_size=64,
                binary_ext="hsaco",
                sm_count=60,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=2048,
                max_blocks_per_sm=32,
                dram_bandwidth_gbps=1200.0,
                clock_mhz=1700.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                explicit_layout=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("DTK_ROOT", "ROCM_PATH"),
            driver_libs=("libgalaxyhip.so.5", "libgalaxyhip.so", "libamdhip64.so"),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="hcu-bw1000",
                target_name="hcu-gfx936",
                vendor="hygon",
                backend_kind="hip",
                arch="gfx936",
                warp_size=64,
                binary_ext="hsaco",
                sm_count=80,
                l2_cache_bytes=8 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=40,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                registers_per_sm=196608,
                dram_bandwidth_gbps=1400.0,
                clock_mhz=1500.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                explicit_layout=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("DTK_ROOT", "ROCM_PATH"),
            driver_libs=("libgalaxyhip.so.5", "libgalaxyhip.so", "libamdhip64.so"),
            notes="Hygon BW1000 DCU (DTK-HIP wave64, 80 CUs, 64 GB HBM).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="hcu-dcu-gfx938",
                target_name="hcu-gfx938",
                vendor="hygon",
                backend_kind="hip",
                arch="gfx938",
                warp_size=64,
                binary_ext="hsaco",
                sm_count=80,
                l2_cache_bytes=16 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=40,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                dram_bandwidth_gbps=1600.0,
                clock_mhz=1600.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                explicit_layout=True,
                cooperative_grid=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("DTK_ROOT", "ROCM_PATH"),
            driver_libs=("libgalaxyhip.so.5", "libgalaxyhip.so", "libamdhip64.so"),
            notes="Hygon next-generation DCU (DTK-HIP wave64, native FP8 MMAC).",
        ),
        # --- Kunlunxin XPU ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="kunlunxin-xpu3",
                target_name="kunlunxin-xpu3",
                vendor="kunlunxin",
                backend_kind="xpu",
                arch="xpu3",
                warp_size=1,
                binary_ext="xpubin",
                sm_count=64,
                l2_cache_bytes=64 * 1024 * 1024,
                shared_memory_per_sm_bytes=256 * 1024,
                max_warps_per_sm=16,
                max_threads_per_sm=256,
                max_blocks_per_sm=16,
                dram_bandwidth_gbps=1200.0,
                clock_mhz=1400.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                dsa_explicit_buffers=True,
                device_remote_comm=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("XPU_SDK_ROOT",),
            driver_libs=("libxpurt.so",),
        ),
        # --- T-Head PPU ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="thead-ppu",
                target_name="thead-ppu",
                vendor="thead",
                backend_kind="cuda",
                arch="sm_80",
                warp_size=32,
                binary_ext="hgbin",
                sm_count=64,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=128 * 1024,
                max_warps_per_sm=48,
                max_threads_per_sm=1536,
                max_blocks_per_sm=24,
                dram_bandwidth_gbps=1200.0,
                clock_mhz=1500.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
                async_pipe=True,
                warp_specialize=True,
                explicit_layout=True,
                raw_inline_dialect=True,
            ),
            sdk_env_vars=("PPU_HOME",),
            driver_libs=("libcuda.so.1",),
        ),
        # --- Tsingmicro TX81 ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="tsingmicro-tx81",
                target_name="tsingmicro-tx81",
                vendor="tsingmicro",
                backend_kind="txda",
                arch="tx81",
                warp_size=16,
                binary_ext="so",
                sm_count=16,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=256 * 1024,
                max_warps_per_sm=8,
                max_threads_per_sm=128,
                max_blocks_per_sm=8,
                dram_bandwidth_gbps=512.0,
                clock_mhz=1200.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
                device_remote_comm=True,
            ),
            sdk_env_vars=("TSM_SDK_HOME",),
        ),
        # --- DAMO Thrive ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="thrive-dsa",
                target_name="thrive-dsa",
                vendor="damo",
                backend_kind="thrive",
                arch="thrive",
                warp_size=1,
                binary_ext="dfcafb",
                sm_count=4,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=512 * 1024,
                max_warps_per_sm=4,
                max_threads_per_sm=64,
                max_blocks_per_sm=4,
                dram_bandwidth_gbps=512.0,
                clock_mhz=1200.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
                device_remote_comm=True,
            ),
            notes="Multi-die DSA with explicit inter-die RMA primitives.",
        ),
        # --- Sunrise STCU ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="sunrise-s2",
                target_name="sunrise-s2",
                vendor="sunrise",
                backend_kind="ptpu",
                arch="S2",
                warp_size=32,
                binary_ext="stcu",
                sm_count=32,
                l2_cache_bytes=16 * 1024 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                dram_bandwidth_gbps=600.0,
                clock_mhz=1400.0,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                smem_local_ptr=True,
            ),
        ),
        # --- Huixi RPU ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="huixi-rpu-v1",
                target_name="huixi-rpu-v1",
                vendor="huixi",
                backend_kind="rpu",
                arch="rpu-v1",
                warp_size=1,
                binary_ext="rpuelf",
                sm_count=8,
                l2_cache_bytes=16 * 1024 * 1024,
                shared_memory_per_sm_bytes=256 * 1024,
                max_warps_per_sm=8,
                max_threads_per_sm=64,
                max_blocks_per_sm=8,
                dram_bandwidth_gbps=256.0,
                clock_mhz=1000.0,
            ),
            capabilities=BackendCapabilitySpec(dsa_explicit_buffers=True),
        ),
        # --- EVAS Intelligence ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="evas-epoch100",
                target_name="evas-epoch100",
                vendor="evas",
                backend_kind="evaca",
                arch="epoch100",
                warp_size=1,
                binary_ext="elf",
                sm_count=32,
                l2_cache_bytes=32 * 1024 * 1024,
                shared_memory_per_sm_bytes=256 * 1024,
                max_warps_per_sm=8,
                max_threads_per_sm=64,
                max_blocks_per_sm=8,
                dram_bandwidth_gbps=512.0,
                clock_mhz=1200.0,
            ),
            capabilities=BackendCapabilitySpec(dsa_explicit_buffers=True),
        ),
        # --- Edge, CPU, DSP, RISC-V & MCU ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="cpu-x86_64",
                target_name="cpu-x86_64",
                vendor="generic",
                backend_kind="cpu",
                arch="x86_64",
                warp_size=1,
                binary_ext="so",
                sm_count=max(1, os.cpu_count() or 8),
                l2_cache_bytes=16 * 1024 * 1024,
                shared_memory_per_sm_bytes=512 * 1024,
                max_warps_per_sm=1,
                max_threads_per_sm=2,
                max_blocks_per_sm=1,
                registers_per_sm=0,
                dram_bandwidth_gbps=80.0,
                clock_mhz=3200.0,
            ),
            capabilities=BackendCapabilitySpec(static_cpp_microkernel=True),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="cpu-aarch64",
                target_name="cpu-aarch64",
                vendor="arm",
                backend_kind="cpu",
                arch="armv9.2-a+sve2+bf16",
                warp_size=1,
                binary_ext="so",
                sm_count=8,
                l2_cache_bytes=12 * 1024 * 1024,
                shared_memory_per_sm_bytes=512 * 1024,
                max_warps_per_sm=1,
                max_threads_per_sm=1,
                max_blocks_per_sm=1,
                registers_per_sm=0,
                dram_bandwidth_gbps=68.0,
                clock_mhz=2600.0,
            ),
            capabilities=BackendCapabilitySpec(static_cpp_microkernel=True),
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="spacemit-k3",
                target_name="spacemit-k3",
                vendor="spacemit",
                backend_kind="cpu",
                arch="spacemit-x100+ime2",
                warp_size=1,
                binary_ext="so",
                sm_count=8,
                l2_cache_bytes=8 * 1024 * 1024,
                shared_memory_per_sm_bytes=256 * 1024,
                max_warps_per_sm=1,
                max_threads_per_sm=1,
                max_blocks_per_sm=1,
                registers_per_sm=0,
                dram_bandwidth_gbps=51.2,
                clock_mhz=2000.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
                static_cpp_microkernel=True,
            ),
            notes="RISC-V RVV 1.0 + IME2/TCM accelerator.",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="hexagon-v73",
                target_name="hexagon-v73",
                vendor="qualcomm",
                backend_kind="hexagon",
                arch="v73",
                warp_size=1,
                binary_ext="so",
                sm_count=4,
                l2_cache_bytes=4 * 1024 * 1024,
                shared_memory_per_sm_bytes=2048 * 1024,
                max_warps_per_sm=4,
                max_threads_per_sm=4,
                max_blocks_per_sm=4,
                registers_per_sm=0,
                dram_bandwidth_gbps=68.0,
                clock_mhz=1400.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
                static_cpp_microkernel=True,
            ),
            sdk_env_vars=("HEXAGON_SDK_ROOT",),
            notes="HVX 128B vector + HMX matrix DSP.",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="hexagon-v81",
                target_name="hexagon-v81",
                vendor="qualcomm",
                backend_kind="hexagon",
                arch="v81",
                warp_size=1,
                binary_ext="so",
                sm_count=6,
                l2_cache_bytes=8 * 1024 * 1024,
                shared_memory_per_sm_bytes=4096 * 1024,
                max_warps_per_sm=6,
                max_threads_per_sm=6,
                max_blocks_per_sm=6,
                registers_per_sm=0,
                dram_bandwidth_gbps=135.0,
                clock_mhz=1600.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
                static_cpp_microkernel=True,
            ),
            sdk_env_vars=("HEXAGON_SDK_ROOT",),
            notes="Next-gen HVX + native W8A8 HMX DSP.",
        ),
        # --- Intel AI PC NPUs (Level Zero ZE_extension_graph .play v2 Delegates) ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="intel-npu-3720",
                target_name="intel-npu-3720",
                vendor="intel",
                backend_kind="npu_delegate",
                arch="npu3720",
                warp_size=1,
                binary_ext="npublob",
                sm_count=2,
                l2_cache_bytes=4 * 1024 * 1024,
                shared_memory_per_sm_bytes=2048 * 1024,
                max_warps_per_sm=2,
                max_threads_per_sm=2,
                max_blocks_per_sm=2,
                registers_per_sm=0,
                dram_bandwidth_gbps=89.6,
                clock_mhz=1400.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
            ),
            driver_libs=("libze_loader.so.1", "libze_intel_npu.so.1"),
            notes="Intel Core Ultra Meteor Lake / Arrow Lake NPU 3720 (2 tiles, Level Zero Graph .play delegate).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="intel-npu-4000",
                target_name="intel-npu-4000",
                vendor="intel",
                backend_kind="npu_delegate",
                arch="npu4000",
                warp_size=1,
                binary_ext="npublob",
                sm_count=6,
                l2_cache_bytes=9 * 1024 * 1024,
                shared_memory_per_sm_bytes=1536 * 1024,
                max_warps_per_sm=6,
                max_threads_per_sm=6,
                max_blocks_per_sm=6,
                registers_per_sm=0,
                dram_bandwidth_gbps=136.0,
                clock_mhz=1950.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
            ),
            driver_libs=("libze_loader.so.1", "libze_intel_npu.so.1"),
            notes="Intel Core Ultra Lunar Lake NPU 4000 (up to 6 tiles, 48 TOPS INT8, Level Zero Graph .play delegate).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="intel-npu-5000",
                target_name="intel-npu-5000",
                vendor="intel",
                backend_kind="npu_delegate",
                arch="npu5000",
                warp_size=1,
                binary_ext="npublob",
                sm_count=6,
                l2_cache_bytes=12 * 1024 * 1024,
                shared_memory_per_sm_bytes=2048 * 1024,
                max_warps_per_sm=6,
                max_threads_per_sm=6,
                max_blocks_per_sm=6,
                registers_per_sm=0,
                dram_bandwidth_gbps=153.6,
                clock_mhz=2000.0,
            ),
            capabilities=BackendCapabilitySpec(
                dsa_explicit_buffers=True,
            ),
            driver_libs=("libze_loader.so.1", "libze_intel_npu.so.1"),
            notes="Intel Core Ultra Panther Lake NPU 5000 (6 tiles, 50 TOPS INT8, Level Zero Graph .play delegate).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="espressif-esp32p4",
                target_name="espressif-esp32p4",
                vendor="espressif",
                backend_kind="mcu",
                arch="rv32imafc",
                warp_size=1,
                binary_ext="bflt",
                sm_count=2,
                l2_cache_bytes=768 * 1024,
                shared_memory_per_sm_bytes=64 * 1024,
                max_warps_per_sm=1,
                max_threads_per_sm=1,
                max_blocks_per_sm=1,
                registers_per_sm=0,
                dram_bandwidth_gbps=3.2,
                clock_mhz=400.0,
            ),
            capabilities=BackendCapabilitySpec(static_cpp_microkernel=True),
            notes="Bare-metal embedded RISC-V MCU.",
        ),
        # --- Apple Silicon (Metal 3.2 / Metal 4.0 Unified Memory GPUs) ---
        TargetSpec(
            topology=DeviceTopology(
                profile_id="apple-m1",
                target_name="apple-m1",
                vendor="apple",
                backend_kind="mps",
                arch="apple7",
                warp_size=32,
                binary_ext="metallib",
                sm_count=8,
                l2_cache_bytes=12 * 1024 * 1024,
                shared_memory_per_sm_bytes=32 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                registers_per_sm=65536,
                dram_bandwidth_gbps=68.25,
                clock_mhz=1278.0,
                tensor_core_mac_per_sm_cycle=256,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                explicit_layout=True,
            ),
            sdk_env_vars=("DEVELOPER_DIR",),
            notes="Apple M1 (Apple7, Metal 3.2, simdgroup_matrix, unified memory).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="apple-m2",
                target_name="apple-m2",
                vendor="apple",
                backend_kind="mps",
                arch="apple8",
                warp_size=32,
                binary_ext="metallib",
                sm_count=10,
                l2_cache_bytes=16 * 1024 * 1024,
                shared_memory_per_sm_bytes=32 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                registers_per_sm=65536,
                dram_bandwidth_gbps=100.0,
                clock_mhz=1398.0,
                tensor_core_mac_per_sm_cycle=256,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                explicit_layout=True,
            ),
            sdk_env_vars=("DEVELOPER_DIR",),
            notes="Apple M2 (Apple8, Metal 3.2, simdgroup_matrix, unified memory).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="apple-m3",
                target_name="apple-m3",
                vendor="apple",
                backend_kind="mps",
                arch="apple9",
                warp_size=32,
                binary_ext="metallib",
                sm_count=10,
                l2_cache_bytes=16 * 1024 * 1024,
                shared_memory_per_sm_bytes=32 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                registers_per_sm=65536,
                dram_bandwidth_gbps=100.0,
                clock_mhz=1398.0,
                tensor_core_mac_per_sm_cycle=512,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                explicit_layout=True,
            ),
            sdk_env_vars=("DEVELOPER_DIR",),
            notes="Apple M3 (Apple9, Metal 3.2, dynamic caching, unified memory).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="apple-m4",
                target_name="apple-m4",
                vendor="apple",
                backend_kind="mps",
                arch="apple9",
                warp_size=32,
                binary_ext="metallib",
                sm_count=10,
                l2_cache_bytes=24 * 1024 * 1024,
                shared_memory_per_sm_bytes=32 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                registers_per_sm=65536,
                dram_bandwidth_gbps=120.0,
                clock_mhz=1470.0,
                tensor_core_mac_per_sm_cycle=512,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                explicit_layout=True,
            ),
            sdk_env_vars=("DEVELOPER_DIR",),
            notes="Apple M4 (Apple9, Metal 3.2, dynamic caching, unified memory).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="apple-m5",
                target_name="apple-m5",
                vendor="apple",
                backend_kind="mps",
                arch="apple10",
                warp_size=32,
                binary_ext="metallib",
                sm_count=32,
                l2_cache_bytes=48 * 1024 * 1024,
                shared_memory_per_sm_bytes=32 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                registers_per_sm=65536,
                dram_bandwidth_gbps=546.0,
                clock_mhz=1550.0,
                tensor_core_mac_per_sm_cycle=1024,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                async_pipe=True,
                async_mma=True,
                explicit_layout=True,
            ),
            sdk_env_vars=("DEVELOPER_DIR",),
            notes="Apple M5 (Apple10, Metal 4.0, per-core GPU Neural Accelerators / MPP).",
        ),
        TargetSpec(
            topology=DeviceTopology(
                profile_id="apple-m6",
                target_name="apple-m6",
                vendor="apple",
                backend_kind="mps",
                arch="apple11",
                warp_size=32,
                binary_ext="metallib",
                sm_count=40,
                l2_cache_bytes=64 * 1024 * 1024,
                shared_memory_per_sm_bytes=32 * 1024,
                max_warps_per_sm=32,
                max_threads_per_sm=1024,
                max_blocks_per_sm=16,
                registers_per_sm=65536,
                dram_bandwidth_gbps=640.0,
                clock_mhz=1650.0,
                tensor_core_mac_per_sm_cycle=1536,
            ),
            capabilities=BackendCapabilitySpec(
                smem_alloc=True,
                async_pipe=True,
                async_mma=True,
                explicit_layout=True,
            ),
            sdk_env_vars=("DEVELOPER_DIR",),
            notes="Apple M6 (Apple11, Metal 4+, next-gen GPU Neural Accelerators / MPP).",
        ),
    ]
    return {spec.name: spec for spec in specs}


_TARGET_REGISTRY: dict[str, TargetSpec] = _builtin_target_specs()


def register_target_spec(spec: TargetSpec, *, overwrite: bool = True) -> None:
    """Register or update a hardware TargetSpec in the global catalog."""
    if not overwrite and spec.name in _TARGET_REGISTRY:
        raise ValueError(f"target spec {spec.name!r} is already registered")
    _TARGET_REGISTRY[spec.name] = spec


def get_target_spec(name: str) -> TargetSpec:
    """Look up a registered TargetSpec by canonical name."""
    try:
        return _TARGET_REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(_TARGET_REGISTRY))
        raise KeyError(f"unknown target spec {name!r}; known: {known}") from exc


def list_target_specs() -> tuple[str, ...]:
    """Return sorted canonical names of all registered target specs."""
    return tuple(sorted(_TARGET_REGISTRY))


def _match_nvidia_preset(major: int, minor: int, name: str) -> TargetSpec:
    norm = name.lower()
    cc = major * 10 + minor
    if cc >= 120:
        base = _TARGET_REGISTRY["nvidia-sm120"]
    elif cc >= 100:
        base = _TARGET_REGISTRY["nvidia-sm100"]
    elif cc >= 90:
        base = _TARGET_REGISTRY["nvidia-sm90"]
    elif cc >= 89:
        base = _TARGET_REGISTRY["nvidia-sm89"]
    elif cc >= 86:
        base = _TARGET_REGISTRY["nvidia-sm86"]
    else:
        base = _TARGET_REGISTRY["nvidia-sm80"]
    if re.search(r"\b5060\s*ti\b", norm):
        base = replace(
            base,
            topology=replace(
                base.topology,
                profile_id="nvidia-rtx5060ti",
                sm_count=36,
                l2_cache_bytes=32 * 1024 * 1024,
                dram_bandwidth_gbps=448.0,
                clock_mhz=2572.0,
            ),
        )
    elif re.search(r"\bh20\b", norm):
        base = replace(
            base,
            topology=replace(
                base.topology,
                profile_id="nvidia-h20-sxm",
                sm_count=78,
                l2_cache_bytes=60 * 1024 * 1024,
                dram_bandwidth_gbps=4000.0,
                clock_mhz=1980.0,
            ),
        )
    return base


def _match_apple_preset(name: str, core_count: int) -> TargetSpec:
    norm = name.lower()
    gen_match = re.search(r"\bm(\d+)\b", norm)
    gen = int(gen_match.group(1)) if gen_match else None
    if gen is not None:
        if gen >= 6:
            base = _TARGET_REGISTRY["apple-m6"]
        elif gen == 5:
            base = _TARGET_REGISTRY["apple-m5"]
        elif gen == 4:
            base = _TARGET_REGISTRY["apple-m4"]
        elif gen == 3:
            base = _TARGET_REGISTRY["apple-m3"]
        elif gen == 2:
            base = _TARGET_REGISTRY["apple-m2"]
        else:
            base = _TARGET_REGISTRY["apple-m1"]
    else:
        # Unknown or future Apple Silicon GPU: map cleanly to latest Metal 4+ target.
        base = _TARGET_REGISTRY["apple-m6"] if core_count >= 36 else _TARGET_REGISTRY["apple-m5"]

    topo = base.topology
    bw = topo.dram_bandwidth_gbps
    is_legacy_gen = gen in (1, 2)
    if "ultra" in norm:
        bw = max(bw, 800.0 if (gen is None or gen <= 5) else 1024.0)
    elif "max" in norm:
        if is_legacy_gen:
            bw = max(bw, 400.0)
        elif gen is not None and gen >= 6:
            bw = max(bw, 640.0)
        else:
            bw = max(bw, 546.0)
    elif "pro" in norm:
        bw = max(bw, 200.0 if is_legacy_gen else 273.0)

    cores = core_count if core_count > 0 else topo.sm_count
    target_tag = f"apple-m{gen}" if (gen is not None and gen > 6) else topo.target_name
    return replace(
        base,
        topology=replace(
            topo,
            profile_id=f"auto-{target_tag}-{cores}gpu",
            sm_count=cores,
            dram_bandwidth_gbps=bw,
        ),
    )


def detect_active_target(
    device_type: str | None = None,
    device_idx: int | None = None,
) -> TargetSpec:
    """Detect the active device and synthesize an exact TargetSpec."""
    import tensorplay as tp

    if device_type is None:
        if tp.cuda.is_available():
            device_type = "cuda"
        elif hasattr(tp, "mps") and tp.mps.is_available():
            device_type = "mps"
        else:
            device_type = "cpu"

    norm = device_type.lower()
    if norm in ("mps", "metal"):
        if hasattr(tp, "mps") and tp.mps.is_available():
            try:
                props = tp.mps.get_device_properties()
                dev_name = str(props.get("name", ""))
                cores = int(props.get("core_count", 0))
                return _match_apple_preset(dev_name, cores)
            except Exception:
                pass
        return _TARGET_REGISTRY["apple-m5"]
    if norm in ("cpu", "x86_64"):
        import platform

        machine = platform.machine().lower()
        if machine in ("aarch64", "arm64"):
            base = _TARGET_REGISTRY["cpu-aarch64"]
        elif "riscv" in machine:
            base = _TARGET_REGISTRY["spacemit-k3"]
        else:
            base = _TARGET_REGISTRY["cpu-x86_64"]
        return replace(
            base,
            topology=replace(
                base.topology,
                sm_count=max(1, os.cpu_count() or base.topology.sm_count),
            ),
        )

    if norm in ("cuda", "hip", "dcu", "hcu", "maca", "hpcc", "corex"):
        if not tp.cuda.is_available():
            return _TARGET_REGISTRY["cpu-x86_64"]
        idx = tp.cuda.current_device() if device_idx is None else int(device_idx)
        props = tp.cuda.get_device_properties(idx)
        dev_name = str(getattr(props, "name", ""))
        sm_count = int(getattr(props, "multi_processor_count", 0))
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0))
        smem_per_sm = int(
            getattr(props, "shared_memory_per_multiprocessor", 0)
            or getattr(props, "max_shared_memory_per_multiprocessor", 0)
            or getattr(props, "shared_memory_per_block_optin", 0)
        )
        regs_per_sm = int(getattr(props, "regs_per_multiprocessor", 0))
        warp_sz = int(getattr(props, "warp_size", 0))
        major = int(getattr(props, "major", 0))
        minor = int(getattr(props, "minor", 0))

        version_mod = getattr(tp, "version", None)
        hip_ver = getattr(version_mod, "hip", None)
        dcu_ver = getattr(version_mod, "dcu", None)
        dcu_arch = getattr(version_mod, "dcu_arch", None)
        dev_lower = dev_name.lower()
        gcn = str(getattr(props, "gcnArchName", "") or "").split(":", 1)[0].lower()
        is_hygon_arch = gcn in ("gfx928", "gfx936", "gfx938")
        is_hygon_name = bool(
            re.search(r"\b(bw\d*|hygon|dcu|hcu)\b", dev_lower)
            or "hygon" in dev_lower
            or "dcu" in dev_lower
        )
        if (
            dcu_ver
            or dcu_arch
            or is_hygon_arch
            or is_hygon_name
            or norm in ("dcu", "hcu")
        ):
            resolved_arch = (
                gcn
                or str(dcu_arch or "gfx936").split(":", 1)[0].lower()
            )
            base = _TARGET_REGISTRY.get(
                f"hcu-{resolved_arch}",
                _TARGET_REGISTRY["hcu-gfx936"],
            )
        elif hip_ver:
            amd_gcn = gcn or "gfx1100"
            base = _TARGET_REGISTRY.get(f"amd-{amd_gcn}", _TARGET_REGISTRY["amd-gfx1100"])
        elif (
            os.environ.get("HPCC_PATH")
            or os.environ.get("MACA_PATH")
            or "metax" in dev_lower
            or "mars" in dev_lower
            or "c550" in dev_lower
            or "c500" in dev_lower
        ):
            base = _TARGET_REGISTRY["metax-c550"]
        elif os.environ.get("COREX_PATH") or "iluvatar" in dev_lower:
            base = _TARGET_REGISTRY["iluvatar-bi-v150"]
        else:
            base = _match_nvidia_preset(major, minor, dev_name)

        topo = base.topology
        updated_topo = replace(
            topo,
            profile_id=f"auto-{topo.target_name}-{sm_count or topo.sm_count}sm",
            sm_count=sm_count if sm_count > 0 else topo.sm_count,
            warp_size=warp_sz if warp_sz > 0 else topo.warp_size,
            registers_per_sm=regs_per_sm if regs_per_sm > 0 else topo.registers_per_sm,
            l2_cache_bytes=l2_bytes if l2_bytes > 0 else topo.l2_cache_bytes,
            shared_memory_per_sm_bytes=(
                smem_per_sm if smem_per_sm > 0 else topo.shared_memory_per_sm_bytes
            ),
        )
        return replace(base, topology=updated_topo)

    # Direct match by backend_kind or registered name for PrivateUse1 plugins.
    if norm in _TARGET_REGISTRY:
        return _TARGET_REGISTRY[norm]
    for spec in _TARGET_REGISTRY.values():
        if spec.topology.backend_kind == norm or spec.topology.vendor == norm:
            return spec
    return _TARGET_REGISTRY["cpu-x86_64"]


__all__ = [
    "BackendCapabilitySpec",
    "DeviceTopology",
    "TargetSpec",
    "detect_active_target",
    "get_target_spec",
    "list_target_specs",
    "register_target_spec",
]
