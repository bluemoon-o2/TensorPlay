"""Unified hierarchical Mesh SBP algebra connecting inter-chip meshes to CTA grids.

Models multi-node, multi-device, block-cluster, and intra-chip block meshes
under a single placement and SBP (Broadcast / Split / Partial / Exclusive)
cost algebra so distributed parallelism and cooperative megakernel CTA
partitioning can be planned jointly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Sequence

from ..target_registry import DeviceTopology


class HierarchyLevel(str, Enum):
    NODE = "n"
    CHIP = "c"
    CLUSTER = "d"
    BLOCK = "b"


class ReduceKind(str, Enum):
    SUM = "sum"
    MAX = "max"
    MIN = "min"
    PROD = "prod"


@dataclass(frozen=True)
class MeshPlacement:
    """Hierarchical device + CTA execution mesh (e.g. ``cyx=4x8x16/cbb``)."""

    shape: tuple[int, ...]
    axis_names: tuple[str, ...]
    levels: tuple[HierarchyLevel, ...]

    def __post_init__(self) -> None:
        if not (len(self.shape) == len(self.axis_names) == len(self.levels)):
            raise ValueError("shape, axis_names, and levels must have equal length")
        if any(dim <= 0 for dim in self.shape):
            raise ValueError(f"invalid non-positive mesh shape: {self.shape}")

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def total_units(self) -> int:
        return math.prod(self.shape)

    def chip_count(self) -> int:
        return math.prod(
            dim
            for dim, lvl in zip(self.shape, self.levels)
            if lvl in (HierarchyLevel.NODE, HierarchyLevel.CHIP)
        )

    def block_grid(self) -> tuple[int, ...]:
        grid = tuple(
            dim
            for dim, lvl in zip(self.shape, self.levels)
            if lvl in (HierarchyLevel.CLUSTER, HierarchyLevel.BLOCK)
        )
        return grid or (1,)

    def format_spec(self) -> str:
        names = "".join(self.axis_names)
        dims = "x".join(str(d) for d in self.shape)
        lvls = "".join(lvl.value for lvl in self.levels)
        return f"{names}={dims}/{lvls}"

    @classmethod
    def from_topology(
        cls,
        topology: DeviceTopology,
        *,
        num_chips: int = 1,
    ) -> MeshPlacement:
        by, bx = topology.default_cooperative_grid()
        if num_chips > 1:
            return cls(
                shape=(int(num_chips), by, bx),
                axis_names=("c", "y", "x"),
                levels=(HierarchyLevel.CHIP, HierarchyLevel.BLOCK, HierarchyLevel.BLOCK),
            )
        return cls(
            shape=(by, bx),
            axis_names=("y", "x"),
            levels=(HierarchyLevel.BLOCK, HierarchyLevel.BLOCK),
        )

    @classmethod
    def from_device_mesh(
        cls,
        device_mesh: Any,
        *,
        topology: DeviceTopology | None = None,
    ) -> MeshPlacement:
        """Lift a TensorPlay distributed ``DeviceMesh`` into a unified ``Chip x CTA`` mesh."""
        from ..target_registry import detect_active_target

        topo = topology or detect_active_target().topology
        mesh_shape = tuple(int(d) for d in getattr(device_mesh, "shape", ()))
        if not mesh_shape:
            mesh_shape = (1,)
        raw_names = getattr(device_mesh, "mesh_dim_names", None)
        if raw_names and len(raw_names) == len(mesh_shape):
            chip_names = tuple(str(n)[0] if str(n) else f"c{i}" for i, n in enumerate(raw_names))
        elif len(mesh_shape) == 1:
            chip_names = ("c",)
        else:
            chip_names = tuple("n" if i == 0 else "c" for i in range(len(mesh_shape)))
        chip_levels = tuple(
            HierarchyLevel.NODE if (len(mesh_shape) > 1 and i == 0) else HierarchyLevel.CHIP
            for i in range(len(mesh_shape))
        )
        by, bx = topo.default_cooperative_grid()
        return cls(
            shape=(*mesh_shape, by, bx),
            axis_names=(*chip_names, "y", "x"),
            levels=(*chip_levels, HierarchyLevel.BLOCK, HierarchyLevel.BLOCK),
        )


@dataclass(frozen=True)
class SBPBroadcast:
    """Replicated across the mesh axis."""

    kind: str = "B"


@dataclass(frozen=True)
class SBPSplit:
    """Partitioned along tensor dimension ``dim`` (contiguous or block-cyclic)."""

    dim: int
    cyclic_block: int | None = None
    kind: str = "S"


@dataclass(frozen=True)
class SBPPartial:
    """Partial reduction state across the mesh axis."""

    reduce_op: ReduceKind = ReduceKind.SUM
    kind: str = "P"


@dataclass(frozen=True)
class SBPExclusive:
    """Value owned exclusively by ``owner_coords`` along the mesh axis."""

    owner_coords: tuple[int, ...] = (0,)
    kind: str = "E"


SBPPolicy = SBPBroadcast | SBPSplit | SBPPartial | SBPExclusive


def sbp_from_dtensor_placements(placements: Sequence[Any]) -> tuple[SBPPolicy, ...]:
    """Convert TensorPlay ``DTensor`` placements (``Shard``/``Replicate``/``Partial``) to SBP."""
    from tensorplay.distributed.tensor.placement_types import Partial, Replicate, Shard

    out: list[SBPPolicy] = []
    for p in placements:
        if isinstance(p, Replicate):
            out.append(SBPBroadcast())
        elif isinstance(p, Shard):
            out.append(SBPSplit(dim=int(p.dim)))
        elif isinstance(p, Partial):
            op_str = str(getattr(p, "reduce_op", "sum")).lower()
            kind = ReduceKind(op_str) if op_str in ("sum", "max", "min", "prod") else ReduceKind.SUM
            out.append(SBPPartial(reduce_op=kind))
        else:
            raise TypeError(f"unsupported DTensor placement: {p!r}")
    return tuple(out)


def sbp_to_dtensor_placements(policies: Sequence[SBPPolicy]) -> tuple[Any, ...]:
    """Convert Stax SBP policies back into TensorPlay ``DTensor`` placement objects."""
    from tensorplay.distributed.tensor.placement_types import Partial, Replicate, Shard

    out: list[Any] = []
    for p in policies:
        if isinstance(p, SBPBroadcast):
            out.append(Replicate())
        elif isinstance(p, SBPSplit):
            out.append(Shard(p.dim))
        elif isinstance(p, SBPPartial):
            out.append(Partial(p.reduce_op.value))
        elif isinstance(p, SBPExclusive):
            out.append(Replicate())
        else:
            raise TypeError(f"unsupported SBP policy: {p!r}")
    return tuple(out)


@dataclass(frozen=True)
class DistributedTensorLayout:
    """Tensor shape/dtype bound to a hierarchical ``MeshPlacement`` and per-axis SBP."""

    shape: tuple[int, ...]
    element_size: int
    placement: MeshPlacement
    axis_policies: tuple[SBPPolicy, ...]

    def __post_init__(self) -> None:
        if len(self.axis_policies) != self.placement.ndim:
            raise ValueError("axis_policies length must equal placement.ndim")

    def global_bytes(self) -> int:
        return math.prod(self.shape) * self.element_size

    def local_shard_shape(self) -> tuple[int, ...]:
        dims = list(self.shape)
        for mesh_dim, policy in zip(self.placement.shape, self.axis_policies):
            if isinstance(policy, SBPSplit):
                dims[policy.dim] = math.ceil(dims[policy.dim] / float(mesh_dim))
        return tuple(dims)

    def local_shard_bytes(self) -> int:
        return math.prod(self.local_shard_shape()) * self.element_size


def estimate_reshard_cycles(
    src: DistributedTensorLayout,
    dst: DistributedTensorLayout,
    topology: DeviceTopology,
) -> float:
    """Estimate cycle cost of transforming ``src`` layout into ``dst`` on ``topology``."""
    if src.placement != dst.placement:
        raise ValueError("reshard cost requires matching MeshPlacement")
    total_cycles = 0.0
    dram_b_per_cy = topology.bandwidth_bytes_per_cycle()
    ghz = max(topology.clock_mhz * 1e-3, 1e-6)
    chip_b_per_cy = max(1.0, topology.inter_chip_bandwidth_gbps / ghz)
    nbytes = float(src.global_bytes())

    for axis_size, lvl, p_src, p_dst in zip(
        src.placement.shape,
        src.placement.levels,
        src.axis_policies,
        dst.axis_policies,
    ):
        if p_src == p_dst or axis_size <= 1:
            continue
        is_inter_chip = lvl in (HierarchyLevel.NODE, HierarchyLevel.CHIP)
        bw = chip_b_per_cy if is_inter_chip else dram_b_per_cy
        sync_lat = (
            topology.inter_chip_collective_latency_cycles
            if is_inter_chip
            else float(topology.grid_sync_cycles)
        )
        # All-reduce (P -> B) moves ~2*(P-1)/P data; scatter/gather moves ~(P-1)/P.
        factor = 2.0 * (axis_size - 1) / axis_size if isinstance(p_src, SBPPartial) else (axis_size - 1) / axis_size
        total_cycles += sync_lat + (nbytes * factor) / bw
    return round(total_cycles, 2)


def select_optimal_matmul_sharding(
    m: int,
    k: int,
    n: int,
    element_size: int,
    topology: DeviceTopology,
    *,
    num_chips: int = 1,
) -> dict[str, Any]:
    """Choose minimum-cost hierarchical SBP sharding for ``[M, K] x [K, N]``."""
    placement = MeshPlacement.from_topology(topology, num_chips=num_chips)
    candidates: list[tuple[float, str, tuple[SBPPolicy, ...]]] = []

    if placement.ndim == 2:
        # Candidate 1: Output-stationary (split M on y, split N on x) — zero reduction!
        candidates.append((0.0, "output_stationary_mn", (SBPSplit(0), SBPSplit(1))))
        # Candidate 2: Split-K on y, split N on x (great for small-M decode GEMV!)
        out_partial = DistributedTensorLayout(
            (m, n), element_size, placement, (SBPPartial(), SBPSplit(1))
        )
        out_final = DistributedTensorLayout(
            (m, n), element_size, placement, (SBPBroadcast(), SBPSplit(1))
        )
        k_cost = estimate_reshard_cycles(out_partial, out_final, topology)
        # Penalize under-utilized y-axis when M < y.
        y_dim = placement.shape[0]
        if m < y_dim:
            mn_penalty = float(topology.ordinary_launch_cycles) * (y_dim - m)
            candidates[0] = (mn_penalty, "output_stationary_mn", (SBPSplit(0), SBPSplit(1)))
        candidates.append((k_cost, "split_k_n", (SBPPartial(), SBPSplit(1))))
        # Candidate 3: Pure N-split across full grid (batch=1 decode GEMV across all CTAs)
        candidates.append((0.0 if m <= 8 else float(m * 10), "row_broadcast_split_n", (SBPBroadcast(), SBPSplit(1))))
    else:
        # Multi-chip: column-parallel N across chips + intra-chip N/M split.
        candidates.append(
            (0.0, "chip_col_parallel", (SBPSplit(1), SBPSplit(0), SBPSplit(1)))
        )
        out_p = DistributedTensorLayout(
            (m, n), element_size, placement, (SBPPartial(), SBPBroadcast(), SBPSplit(1))
        )
        out_b = DistributedTensorLayout(
            (m, n), element_size, placement, (SBPBroadcast(), SBPBroadcast(), SBPSplit(1))
        )
        candidates.append(
            (
                estimate_reshard_cycles(out_p, out_b, topology),
                "chip_row_parallel_allreduce",
                (SBPPartial(), SBPBroadcast(), SBPSplit(1)),
            )
        )

    best_cost, strategy, policies = min(candidates, key=lambda c: c[0])
    return {
        "placement": placement.format_spec(),
        "strategy": strategy,
        "estimated_sync_cycles": best_cost,
        "policies": [p.kind for p in policies],
    }


__all__ = [
    "DistributedTensorLayout",
    "HierarchyLevel",
    "MeshPlacement",
    "ReduceKind",
    "SBPBroadcast",
    "SBPExclusive",
    "SBPPartial",
    "SBPPolicy",
    "SBPSplit",
    "estimate_reshard_cycles",
    "sbp_from_dtensor_placements",
    "sbp_to_dtensor_placements",
    "select_optimal_matmul_sharding",
]
