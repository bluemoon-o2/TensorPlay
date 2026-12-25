"""Stax Gen-3 ProgramGraph: 4-tier execution elevation (Standard -> SharedPool -> PDL/DAG -> Persistent Megakernel)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..target_registry import TargetSpec, detect_active_target
from .mesh_sbp import MeshPlacement, select_optimal_matmul_sharding
from .program_dag import ProgramNode, assign_critical_path_streams, verify_joint_resources


class ExecutionTier(str, Enum):
    """Progressive execution elevation tiers under one Stax IR."""

    STANDARD = "standard"
    SHARED_POOL_MULTI_BUCKET = "shared_pool_multi_bucket"
    PDL_WAVE = "pdl_wave"
    CONCURRENT_DAG = "concurrent_dag"
    PERSISTENT_MEGAKERNEL = "persistent_megakernel"


@dataclass(frozen=True)
class ProgramPlan:
    """Execution plan emitted by Stax ProgramGraph planning."""

    region_name: str
    target_name: str
    tier: ExecutionTier
    placement: str
    programs: tuple[ProgramNode, ...]
    streams: dict[str, int]
    residency_check: dict[str, Any]
    launch_pdl: bool = False
    cooperative_grid: bool = False
    reason: str = ""
    sharding_hints: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_name": self.region_name,
            "target_name": self.target_name,
            "tier": self.tier.value,
            "placement": self.placement,
            "program_count": len(self.programs),
            "streams": dict(self.streams),
            "residency_check": dict(self.residency_check),
            "launch_pdl": self.launch_pdl,
            "cooperative_grid": self.cooperative_grid,
            "reason": self.reason,
            "sharding_hints": dict(self.sharding_hints),
        }


def plan_execution_program(
    region_name: str,
    programs: Sequence[ProgramNode],
    *,
    target: TargetSpec | None = None,
    batch_tokens: int = 1,
    has_multiple_buckets: bool = False,
    allow_megakernel: bool = True,
    matmul_shape: tuple[int, int, int] | None = None,
    element_size: int = 2,
    num_chips: int = 1,
) -> ProgramPlan:
    """Elevate a region's program list to the highest sound execution tier for ``target``."""
    resolved = target or detect_active_target()
    topo = resolved.topology
    caps = resolved.capabilities
    placement = MeshPlacement.from_topology(topo, num_chips=num_chips)

    sharding_hints: dict[str, Any] = {}
    if matmul_shape is not None:
        m, k, n = matmul_shape
        sharding_hints = select_optimal_matmul_sharding(
            m, k, n, element_size, topo, num_chips=num_chips
        )

    progs = tuple(programs)
    streams = assign_critical_path_streams(progs)
    residency = verify_joint_resources(progs, topo, stream_assignment=streams)
    stream_count = residency["stream_count"]

    # Tier 3: Persistent cooperative megakernel for low-batch decode / latency-bound regions.
    if (
        allow_megakernel
        and batch_tokens <= 16
        and caps.cooperative_grid
        and len(progs) >= 2
        and all(p.shared_memory_bytes <= topo.shared_memory_per_sm_bytes for p in progs)
    ):
        coop_grid = placement.block_grid()
        total_ctas = coop_grid[0] * (coop_grid[1] if len(coop_grid) > 1 else 1)
        mega_node = ProgramNode(
            symbol=f"{region_name}_persistent_mega",
            grid=(total_ctas, 1, 1),
            num_warps=max((p.num_warps for p in progs), default=4),
            registers_per_thread=max((p.registers_per_thread for p in progs), default=64),
            shared_memory_bytes=max((p.shared_memory_bytes for p in progs), default=0),
            requires_grid_sync=True,
            estimated_cycles=sum(p.estimated_cycles for p in progs),
        )
        mega_residency = verify_joint_resources([mega_node], topo)
        if mega_residency["admitted"]:
            return ProgramPlan(
                region_name=region_name,
                target_name=resolved.name,
                tier=ExecutionTier.PERSISTENT_MEGAKERNEL,
                placement=placement.format_spec(),
                programs=(mega_node,),
                streams={mega_node.symbol: 0},
                residency_check=mega_residency,
                launch_pdl=caps.pdl,
                cooperative_grid=True,
                reason="low_batch_latency_bound_cooperative_megakernel",
                sharding_hints=sharding_hints,
            )

    # Tier 2a: Concurrent multi-stream DAG if parallel branches exist and fit SM residency.
    if stream_count > 1 and residency["admitted"]:
        return ProgramPlan(
            region_name=region_name,
            target_name=resolved.name,
            tier=ExecutionTier.CONCURRENT_DAG,
            placement=placement.format_spec(),
            programs=progs,
            streams=streams,
            residency_check=residency,
            launch_pdl=caps.pdl,
            cooperative_grid=False,
            reason="parallel_branches_admitted_by_antichain_residency",
            sharding_hints=sharding_hints,
        )

    # Tier 2b: PDL wave overlap on SM90+ / Blackwell targets.
    if caps.pdl and len(progs) >= 2:
        serial_streams = {p.symbol: 0 for p in progs}
        serial_res = verify_joint_resources(progs, topo, stream_assignment=serial_streams)
        return ProgramPlan(
            region_name=region_name,
            target_name=resolved.name,
            tier=ExecutionTier.PDL_WAVE,
            placement=placement.format_spec(),
            programs=progs,
            streams=serial_streams,
            residency_check=serial_res,
            launch_pdl=True,
            cooperative_grid=False,
            reason="pdl_tail_head_wave_overlap",
            sharding_hints=sharding_hints,
        )

    # Tier 1: Shared static pool across multiple shape buckets.
    serial_streams = {p.symbol: 0 for p in progs}
    serial_res = verify_joint_resources(progs, topo, stream_assignment=serial_streams)
    tier = (
        ExecutionTier.SHARED_POOL_MULTI_BUCKET
        if has_multiple_buckets
        else ExecutionTier.STANDARD
    )
    return ProgramPlan(
        region_name=region_name,
        target_name=resolved.name,
        tier=tier,
        placement=placement.format_spec(),
        programs=progs,
        streams=serial_streams,
        residency_check=serial_res,
        launch_pdl=False,
        cooperative_grid=False,
        reason="shared_bucket_arena" if has_multiple_buckets else "standard_serial",
        sharding_hints=sharding_hints,
    )


__all__ = [
    "ExecutionTier",
    "ProgramPlan",
    "plan_execution_program",
]
