"""Exact lifetime buffer planning, symbolic affine pools, and multi-bucket shared arenas.

Eliminates per-bucket workspace duplication by computing verified reuse offsets
(deterministic first-fit / multi-strategy / optional CP-SAT), symbolic affine
pool bounds for dynamic dimensions, and a single high-water GPU/CPU
``SharedScratchArena`` safe for CUDA Graph capture across all shape buckets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence


def align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return int(value)
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


@dataclass(frozen=True)
class BufferLifetime:
    """Inclusive liveness interval ``[live_start, live_end]`` of one logical buffer."""

    buffer_id: str
    nbytes: int
    live_start: int
    live_end: int
    alignment: int = 256
    memory_space: str = "global"

    def __post_init__(self) -> None:
        if self.nbytes < 0:
            raise ValueError(f"negative buffer size for {self.buffer_id!r}: {self.nbytes}")
        if self.live_end < self.live_start:
            raise ValueError(
                f"invalid lifetime for {self.buffer_id!r}: [{self.live_start}, {self.live_end}]"
            )
        if self.alignment <= 0:
            raise ValueError(f"invalid alignment for {self.buffer_id!r}: {self.alignment}")


@dataclass(frozen=True)
class AllocationPlan:
    """Verified byte-offset placement for a set of buffer lifetimes."""

    offsets: dict[str, int]
    pool_bytes: int
    peak_live_bytes: int
    total_unshared_bytes: int
    granularity: int
    solver_used: str
    avoid_conflicts: int = 0

    @property
    def reuse_ratio(self) -> float:
        if self.total_unshared_bytes <= 0:
            return 1.0
        return round(self.pool_bytes / float(self.total_unshared_bytes), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "offsets": dict(sorted(self.offsets.items())),
            "pool_bytes": self.pool_bytes,
            "peak_live_bytes": self.peak_live_bytes,
            "total_unshared_bytes": self.total_unshared_bytes,
            "reuse_ratio": self.reuse_ratio,
            "granularity": self.granularity,
            "solver_used": self.solver_used,
            "avoid_conflicts": self.avoid_conflicts,
        }


def compute_peak_live_bytes(
    lifetimes: Sequence[BufferLifetime],
    *,
    granularity: int = 256,
) -> int:
    """Compute the exact sweep-line lower bound on peak simultaneous live bytes."""
    events: list[tuple[int, int, int]] = []
    for lt in lifetimes:
        if lt.nbytes == 0:
            continue
        size = align_up(lt.nbytes, max(lt.alignment, granularity))
        # Inclusive intervals: add before start, subtract after end.
        events.append((lt.live_start, 0, size))
        events.append((lt.live_end, 1, -size))
    events.sort(key=lambda e: (e[0], e[1]))
    cur = 0
    peak = 0
    for _, _, delta in events:
        cur += delta
        if cur > peak:
            peak = cur
    return peak


def verify_allocation(
    lifetimes: Sequence[BufferLifetime],
    plan: AllocationPlan,
    *,
    granularity: int | None = None,
) -> None:
    """Verify exact ID coverage, alignment, non-overlap on inclusive intervals, and pool size."""
    gran = plan.granularity if granularity is None else granularity
    by_id = {lt.buffer_id: lt for lt in lifetimes}
    if set(by_id) != set(plan.offsets):
        missing = sorted(set(by_id) - set(plan.offsets))
        extra = sorted(set(plan.offsets) - set(by_id))
        raise AssertionError(f"allocation ID mismatch: missing={missing} extra={extra}")

    peak = 0
    non_empty: list[tuple[BufferLifetime, int, int]] = []
    for lt in lifetimes:
        off = plan.offsets[lt.buffer_id]
        if off < 0:
            raise AssertionError(f"negative offset for {lt.buffer_id!r}: {off}")
        if lt.nbytes == 0:
            if off != 0:
                raise AssertionError(f"zero-byte buffer {lt.buffer_id!r} must be at offset 0")
            continue
        req_align = max(lt.alignment, gran)
        if off % req_align != 0:
            raise AssertionError(
                f"unaligned offset for {lt.buffer_id!r}: offset={off} req_align={req_align}"
            )
        end = off + lt.nbytes
        if end > peak:
            peak = end
        non_empty.append((lt, off, end))

    # Sweep-line exact non-overlap check on inclusive [live_start, live_end].
    for i in range(len(non_empty)):
        lt_a, start_a, end_a = non_empty[i]
        for j in range(i + 1, len(non_empty)):
            lt_b, start_b, end_b = non_empty[j]
            time_overlap = not (lt_a.live_end < lt_b.live_start or lt_b.live_end < lt_a.live_start)
            if not time_overlap:
                continue
            addr_overlap = not (end_a <= start_b or end_b <= start_a)
            if addr_overlap:
                raise AssertionError(
                    f"memory overlap between {lt_a.buffer_id!r} [{start_a},{end_a}) "
                    f"and {lt_b.buffer_id!r} [{start_b},{end_b}) "
                    f"during [{max(lt_a.live_start, lt_b.live_start)},"
                    f"{min(lt_a.live_end, lt_b.live_end)}]"
                )

    aligned_peak = align_up(peak, gran)
    if plan.pool_bytes < aligned_peak:
        raise AssertionError(
            f"pool_bytes={plan.pool_bytes} smaller than aligned peak={aligned_peak}"
        )


def _count_avoid_conflicts(
    lifetimes: Sequence[BufferLifetime],
    offsets: Mapping[str, int],
    avoid_reuse: Sequence[tuple[str, str]],
) -> int:
    by_id = {lt.buffer_id: lt for lt in lifetimes}
    conflicts = 0
    for a, b in avoid_reuse:
        if a not in by_id or b not in by_id:
            continue
        la, lb = by_id[a], by_id[b]
        if la.nbytes == 0 or lb.nbytes == 0:
            continue
        sa, ea = offsets[a], offsets[a] + la.nbytes
        sb, eb = offsets[b], offsets[b] + lb.nbytes
        if not (ea <= sb or eb <= sa):
            conflicts += 1
    return conflicts


def _place_with_order(
    ordered: Sequence[BufferLifetime],
    *,
    granularity: int,
    best_fit: bool,
    avoid_set: frozenset[tuple[str, str]] = frozenset(),
) -> dict[str, int]:
    offsets: dict[str, int] = {}
    placed: list[BufferLifetime] = []
    for lt in ordered:
        if lt.nbytes == 0:
            offsets[lt.buffer_id] = 0
            continue
        req_align = max(lt.alignment, granularity)
        # Collect occupied intervals from time-overlapping buffers or avoid_reuse partners.
        blocked: list[tuple[int, int]] = []
        for other in placed:
            time_overlap = not (
                other.live_end < lt.live_start or lt.live_end < other.live_start
            )
            avoid = (
                (other.buffer_id, lt.buffer_id) in avoid_set
                or (lt.buffer_id, other.buffer_id) in avoid_set
            )
            if time_overlap or avoid:
                s = offsets[other.buffer_id]
                blocked.append((s, s + other.nbytes))
        blocked.sort()

        candidates: list[tuple[int, int]] = []
        cursor = 0
        for bs, be in blocked:
            aligned = align_up(cursor, req_align)
            if aligned + lt.nbytes <= bs:
                waste = bs - (aligned + lt.nbytes)
                candidates.append((waste, aligned))
                if not best_fit:
                    break
            if be > cursor:
                cursor = be
        if not candidates or best_fit:
            tail = align_up(cursor, req_align)
            candidates.append((1 << 60, tail))

        chosen = min(candidates, key=lambda c: (c[0], c[1]))[1] if best_fit else candidates[0][1]
        offsets[lt.buffer_id] = chosen
        placed.append(lt)
    return offsets


def plan_first_fit(
    lifetimes: Sequence[BufferLifetime],
    *,
    granularity: int = 256,
    avoid_reuse: Sequence[tuple[str, str]] = (),
) -> AllocationPlan:
    """Deterministic sweep-line first-fit buffer placement."""
    ordered = sorted(lifetimes, key=lambda lt: (lt.live_start, -lt.nbytes, lt.buffer_id))
    offsets = _place_with_order(ordered, granularity=granularity, best_fit=False)
    peak = max((offsets[lt.buffer_id] + lt.nbytes for lt in lifetimes if lt.nbytes > 0), default=0)
    pool_bytes = align_up(peak, granularity)
    plan = AllocationPlan(
        offsets=offsets,
        pool_bytes=pool_bytes,
        peak_live_bytes=compute_peak_live_bytes(lifetimes, granularity=granularity),
        total_unshared_bytes=sum(lt.nbytes for lt in lifetimes),
        granularity=granularity,
        solver_used="first_fit",
        avoid_conflicts=_count_avoid_conflicts(lifetimes, offsets, avoid_reuse),
    )
    verify_allocation(lifetimes, plan)
    return plan


def plan_buffers(
    lifetimes: Sequence[BufferLifetime],
    *,
    granularity: int = 256,
    avoid_reuse: Sequence[tuple[str, str]] = (),
    optimization_level: str = "optimized",
    max_time_seconds: float = 10.0,
) -> AllocationPlan:
    """Plan verified buffer offsets using first-fit, multi-strategy, or CP-SAT."""
    if not lifetimes:
        return AllocationPlan(
            offsets={},
            pool_bytes=0,
            peak_live_bytes=0,
            total_unshared_bytes=0,
            granularity=granularity,
            solver_used="empty",
        )

    base = plan_first_fit(lifetimes, granularity=granularity, avoid_reuse=avoid_reuse)
    if optimization_level == "fast":
        return base

    lower_bound = base.peak_live_bytes
    if base.pool_bytes <= lower_bound and base.avoid_conflicts == 0:
        return AllocationPlan(
            offsets=base.offsets,
            pool_bytes=base.pool_bytes,
            peak_live_bytes=lower_bound,
            total_unshared_bytes=base.total_unshared_bytes,
            granularity=granularity,
            solver_used="exact_certificate",
            avoid_conflicts=0,
        )

    best = base
    avoid_set = frozenset(avoid_reuse)
    strategies = (
        (
            "best_fit_time",
            sorted(lifetimes, key=lambda lt: (lt.live_start, -lt.nbytes, lt.buffer_id)),
            True,
            frozenset(),
        ),
        (
            "best_fit_size",
            sorted(lifetimes, key=lambda lt: (-lt.nbytes, lt.live_start, lt.buffer_id)),
            True,
            frozenset(),
        ),
        (
            "best_fit_duration",
            sorted(
                lifetimes,
                key=lambda lt: (-(lt.live_end - lt.live_start), -lt.nbytes, lt.buffer_id),
            ),
            True,
            frozenset(),
        ),
    )
    if avoid_set:
        strategies = (
            *strategies,
            (
                "best_fit_avoid_reuse",
                sorted(lifetimes, key=lambda lt: (-lt.nbytes, lt.live_start, lt.buffer_id)),
                True,
                avoid_set,
            ),
        )

    for label, ordered, use_best_fit, av in strategies:
        offsets = _place_with_order(
            ordered, granularity=granularity, best_fit=use_best_fit, avoid_set=av
        )
        peak = max(
            (offsets[lt.buffer_id] + lt.nbytes for lt in lifetimes if lt.nbytes > 0),
            default=0,
        )
        cand = AllocationPlan(
            offsets=offsets,
            pool_bytes=align_up(peak, granularity),
            peak_live_bytes=lower_bound,
            total_unshared_bytes=base.total_unshared_bytes,
            granularity=granularity,
            solver_used=label,
            avoid_conflicts=_count_avoid_conflicts(lifetimes, offsets, avoid_reuse),
        )
        verify_allocation(lifetimes, cand)
        if (cand.pool_bytes, cand.avoid_conflicts) < (best.pool_bytes, best.avoid_conflicts):
            best = cand

    # Optional exact 2D no-overlap CP-SAT refinement when OR-Tools is installed.
    if best.pool_bytes > lower_bound or best.avoid_conflicts > 0:
        cp_plan = _try_cp_sat_plan(
            lifetimes,
            upper_bound=best.pool_bytes,
            lower_bound=lower_bound,
            granularity=granularity,
            avoid_reuse=avoid_reuse,
            warm_start=best.offsets,
            max_time_seconds=max_time_seconds,
        )
        if cp_plan is not None and (
            cp_plan.pool_bytes,
            cp_plan.avoid_conflicts,
        ) < (best.pool_bytes, best.avoid_conflicts):
            best = cp_plan

    return best


def _try_cp_sat_plan(
    lifetimes: Sequence[BufferLifetime],
    *,
    upper_bound: int,
    lower_bound: int,
    granularity: int,
    avoid_reuse: Sequence[tuple[str, str]],
    warm_start: Mapping[str, int],
    max_time_seconds: float,
) -> AllocationPlan | None:
    try:
        from ortools.sat.python import cp_model  # type: ignore[import-not-found]
    except Exception:
        return None

    model = cp_model.CpModel()
    time_intervals = []
    addr_intervals = []
    start_vars: dict[str, Any] = {}
    end_vars = []

    for lt in lifetimes:
        if lt.nbytes == 0:
            continue
        req_align = max(lt.alignment, granularity)
        max_q = max(0, (upper_bound - lt.nbytes) // req_align)
        q = model.NewIntVar(0, max_q, f"q_{lt.buffer_id}")
        s = model.NewIntVar(0, upper_bound, f"s_{lt.buffer_id}")
        e = model.NewIntVar(0, upper_bound, f"e_{lt.buffer_id}")
        model.Add(s == q * req_align)
        model.Add(e == s + lt.nbytes)
        if lt.buffer_id in warm_start:
            model.AddHint(q, warm_start[lt.buffer_id] // req_align)
        start_vars[lt.buffer_id] = s
        end_vars.append(e)
        time_intervals.append(
            model.NewFixedSizeIntervalVar(
                lt.live_start, lt.live_end - lt.live_start + 1, f"t_{lt.buffer_id}"
            )
        )
        addr_intervals.append(model.NewIntervalVar(s, lt.nbytes, e, f"a_{lt.buffer_id}"))

    if not addr_intervals:
        return None

    model.AddNoOverlap2D(time_intervals, addr_intervals)
    pool_end = model.NewIntVar(lower_bound, upper_bound, "pool_end")
    model.AddMaxEquality(pool_end, end_vars)
    model.Minimize(pool_end)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = max(0.1, float(max_time_seconds))
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    offsets = {
        lt.buffer_id: (0 if lt.nbytes == 0 else int(solver.Value(start_vars[lt.buffer_id])))
        for lt in lifetimes
    }
    peak = max((offsets[lt.buffer_id] + lt.nbytes for lt in lifetimes if lt.nbytes > 0), default=0)
    plan = AllocationPlan(
        offsets=offsets,
        pool_bytes=align_up(peak, granularity),
        peak_live_bytes=lower_bound,
        total_unshared_bytes=sum(lt.nbytes for lt in lifetimes),
        granularity=granularity,
        solver_used="cp_sat_no_overlap_2d",
        avoid_conflicts=_count_avoid_conflicts(lifetimes, offsets, avoid_reuse),
    )
    verify_allocation(lifetimes, plan)
    return plan


# ---------------------------------------------------------------------------
# 2-Component Symbolic Affine Pool (sound for all dynamic sizes S in [lo, hi])
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AffineBufferSpec:
    """Buffer whose byte size is ``fixed_bytes + linear_bytes * S``."""

    buffer_id: str
    fixed_bytes: int
    linear_bytes: int
    live_start: int
    live_end: int
    alignment: int = 256


@dataclass(frozen=True)
class AffinePlacement:
    """Buffer offset ``fixed_offset + linear_stride * S`` valid for all S >= 0."""

    fixed_offset: int
    linear_stride: int

    def offset_at(self, sym_val: int) -> int:
        return self.fixed_offset + self.linear_stride * int(sym_val)


@dataclass(frozen=True)
class AffinePoolPlan:
    """2-component affine buffer plan guaranteeing zero overlap for every S >= 0."""

    symbol: str
    lower: int
    upper: int
    granularity: int
    placements: dict[str, AffinePlacement]
    pool_fixed_bytes: int
    pool_linear_bytes: int

    def pool_bytes_at(self, sym_val: int) -> int:
        return align_up(self.pool_fixed_bytes + self.pool_linear_bytes * int(sym_val), self.granularity)

    def materialize_at(self, sym_val: int) -> dict[str, int]:
        return {
            bid: align_up(pl.offset_at(sym_val), self.granularity)
            for bid, pl in self.placements.items()
        }


def plan_affine_pool(
    specs: Sequence[AffineBufferSpec],
    *,
    symbol: str = "S",
    lower: int = 1,
    upper: int = 4096,
    granularity: int = 256,
) -> AffinePoolPlan:
    """Solve a sound 2-component symbolic affine pool over dynamic dimension ``S``."""
    fixed_specs = [s for s in specs if s.linear_bytes == 0]
    dyn_specs = [s for s in specs if s.linear_bytes > 0]

    fixed_lifetimes = [
        BufferLifetime(
            buffer_id=s.buffer_id,
            nbytes=s.fixed_bytes,
            live_start=s.live_start,
            live_end=s.live_end,
            alignment=s.alignment,
        )
        for s in fixed_specs
    ]
    fixed_plan = plan_buffers(fixed_lifetimes, granularity=granularity)
    fixed_height = fixed_plan.pool_bytes

    dyn_stride_lifetimes = [
        BufferLifetime(
            buffer_id=s.buffer_id,
            nbytes=s.linear_bytes,
            live_start=s.live_start,
            live_end=s.live_end,
            alignment=1,
        )
        for s in dyn_specs
    ]
    stride_plan = plan_buffers(dyn_stride_lifetimes, granularity=1)

    placements: dict[str, AffinePlacement] = {
        s.buffer_id: AffinePlacement(fixed_offset=fixed_plan.offsets[s.buffer_id], linear_stride=0)
        for s in fixed_specs
    }

    # Propagate fixed bases in increasing linear-stride order for 2-component dominance.
    dyn_sorted = sorted(
        dyn_specs,
        key=lambda s: (stride_plan.offsets[s.buffer_id], s.live_start, s.buffer_id),
    )
    placed_dyn: list[tuple[AffineBufferSpec, int, int]] = []
    pool_fixed = fixed_height
    pool_linear = 0

    for s in dyn_sorted:
        k_i = stride_plan.offsets[s.buffer_id]
        base = fixed_height
        for prev_spec, prev_o, prev_k in placed_dyn:
            time_overlap = not (
                prev_spec.live_end < s.live_start or s.live_end < prev_spec.live_start
            )
            if time_overlap and prev_k + prev_spec.linear_bytes <= k_i:
                base = max(base, prev_o + prev_spec.fixed_bytes)
        req_align = max(s.alignment, granularity)
        o_i = align_up(base, req_align)
        placements[s.buffer_id] = AffinePlacement(fixed_offset=o_i, linear_stride=k_i)
        placed_dyn.append((s, o_i, k_i))
        pool_fixed = max(pool_fixed, o_i + s.fixed_bytes)
        pool_linear = max(pool_linear, k_i + s.linear_bytes)

    return AffinePoolPlan(
        symbol=symbol,
        lower=lower,
        upper=upper,
        granularity=granularity,
        placements=placements,
        pool_fixed_bytes=align_up(pool_fixed, granularity),
        pool_linear_bytes=pool_linear,
    )


# ---------------------------------------------------------------------------
# Multi-Bucket Shared Static Scratch Pool & Runtime Arena
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MultiBucketMemoryPlan:
    """Single shared high-water workspace plan covering all shape buckets."""

    bucket_plans: dict[str, AllocationPlan]
    shared_pool_bytes: int
    sum_of_unshared_buckets_bytes: int
    granularity: int

    @property
    def saved_bytes(self) -> int:
        return max(0, self.sum_of_unshared_buckets_bytes - self.shared_pool_bytes)

    @property
    def savings_ratio(self) -> float:
        if self.sum_of_unshared_buckets_bytes <= 0:
            return 0.0
        return round(self.saved_bytes / float(self.sum_of_unshared_buckets_bytes), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shared_pool_bytes": self.shared_pool_bytes,
            "sum_of_unshared_buckets_bytes": self.sum_of_unshared_buckets_bytes,
            "saved_bytes": self.saved_bytes,
            "savings_ratio": self.savings_ratio,
            "granularity": self.granularity,
            "buckets": {k: v.to_dict() for k, v in sorted(self.bucket_plans.items())},
        }


def plan_multi_bucket_pool(
    bucket_lifetimes: Mapping[str, Sequence[BufferLifetime]],
    *,
    granularity: int = 256,
    optimization_level: str = "optimized",
) -> MultiBucketMemoryPlan:
    """Solve each bucket's exact reuse plan and lock one shared high-water arena."""
    plans: dict[str, AllocationPlan] = {}
    max_pool = 0
    unshared_sum = 0
    for bucket_id, lifetimes in sorted(bucket_lifetimes.items()):
        p = plan_buffers(
            lifetimes,
            granularity=granularity,
            optimization_level=optimization_level,
        )
        plans[bucket_id] = p
        if p.pool_bytes > max_pool:
            max_pool = p.pool_bytes
        unshared_sum += p.total_unshared_bytes
    return MultiBucketMemoryPlan(
        bucket_plans=plans,
        shared_pool_bytes=align_up(max_pool, granularity),
        sum_of_unshared_buckets_bytes=unshared_sum,
        granularity=granularity,
    )


class SharedScratchArena:
    """Runtime single-slab GPU/CPU arena shared across all compiled buckets.

    Holds one fixed-address ``uint8`` backing tensor sized to the high-water
    mark so every bucket carves zero-copy typed views without per-bucket
    workspace allocation, remaining safe for CUDA Graph capture and replay.
    """

    def __init__(
        self,
        nbytes: int,
        *,
        device: str = "cuda",
        granularity: int = 256,
    ) -> None:
        import tensorplay as tp

        self._device = device
        self._granularity = max(1, int(granularity))
        self._capacity = align_up(max(0, int(nbytes)), self._granularity)
        self._buffer = tp.empty((max(1, self._capacity),), dtype=tp.uint8, device=device)

    @property
    def capacity_bytes(self) -> int:
        return self._capacity

    @property
    def device(self) -> str:
        return self._device

    @property
    def data_ptr(self) -> int:
        return int(self._buffer.data_ptr())

    def ensure_capacity(self, required_bytes: int) -> None:
        """Grow the arena monotonically if a larger bucket arrives before graph capture."""
        import tensorplay as tp

        aligned = align_up(max(0, int(required_bytes)), self._granularity)
        if aligned > self._capacity:
            self._buffer = tp.empty((max(1, aligned),), dtype=tp.uint8, device=self._device)
            self._capacity = aligned

    def view(
        self,
        offset_bytes: int,
        shape: Sequence[int],
        dtype: Any,
    ) -> Any:
        """Carve a zero-copy typed tensor view at ``offset_bytes`` inside the slab."""
        import tensorplay as tp

        numel = math.prod(int(d) for d in shape) if shape else 1
        probe = tp.empty((1,), dtype=dtype, device="cpu")
        elem_size = int(probe.element_size())
        byte_len = numel * elem_size
        if offset_bytes < 0 or offset_bytes + byte_len > self._capacity:
            raise ValueError(
                f"arena slice [{offset_bytes}, {offset_bytes + byte_len}) exceeds "
                f"capacity {self._capacity}"
            )
        if offset_bytes % max(1, elem_size) != 0:
            raise ValueError(
                f"offset {offset_bytes} not aligned to dtype element_size {elem_size}"
            )
        raw_slice = self._buffer[offset_bytes : offset_bytes + byte_len]
        typed = raw_slice.view(dtype)
        return typed.reshape(tuple(int(d) for d in shape))


_ARENA_REGISTRY: dict[tuple[str, str], SharedScratchArena] = {}


def get_shared_scratch_arena(
    nbytes: int,
    *,
    device: str = "cuda",
    pool_key: str = "default",
    granularity: int = 256,
) -> SharedScratchArena:
    """Return (or monotonically grow) the process-wide shared scratch arena."""
    key = (str(device), str(pool_key))
    arena = _ARENA_REGISTRY.get(key)
    if arena is None:
        arena = SharedScratchArena(nbytes, device=device, granularity=granularity)
        _ARENA_REGISTRY[key] = arena
    else:
        arena.ensure_capacity(nbytes)
    return arena


def clear_shared_scratch_arenas() -> None:
    _ARENA_REGISTRY.clear()


__all__ = [
    "AffineBufferSpec",
    "AffinePlacement",
    "AffinePoolPlan",
    "AllocationPlan",
    "BufferLifetime",
    "MultiBucketMemoryPlan",
    "SharedScratchArena",
    "align_up",
    "clear_shared_scratch_arenas",
    "compute_peak_live_bytes",
    "get_shared_scratch_arena",
    "plan_affine_pool",
    "plan_buffers",
    "plan_first_fit",
    "plan_multi_bucket_pool",
    "verify_allocation",
]
