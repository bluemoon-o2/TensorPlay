"""Concurrent ProgramDAG scheduler, Dinic weighted antichain residency verification,
and critical-path stream chain partitioning.

Implements polynomial-time weighted Dilworth antichain reduction via Dinic's
max-flow so concurrent multi-stream kernel frontiers are proven to fit within
SM registers, shared memory, threads, and resident blocks before CUDA/HIP Graph
capture.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from ..target_registry import DeviceTopology


@dataclass(frozen=True)
class ProgramNode:
    """Single compiled kernel program inside a concurrent ProgramDAG."""

    symbol: str
    depends_on: tuple[str, ...] = ()
    grid: tuple[int, int, int] = (1, 1, 1)
    num_warps: int = 4
    registers_per_thread: int = 32
    shared_memory_bytes: int = 0
    requires_grid_sync: bool = False
    estimated_cycles: float = 1000.0
    stream_index: int = 0


def _dinic_max_flow(num_nodes: int, edges: Sequence[tuple[int, int, int]], source: int, sink: int) -> int:
    """Iterative Dinic max-flow supporting arbitrarily large integer weights."""
    adj: list[list[list[int]]] = [[] for _ in range(num_nodes)]

    def add_edge(u: int, v: int, cap: int) -> None:
        if cap <= 0:
            return
        adj[u].append([v, cap, len(adj[v])])
        adj[v].append([u, 0, len(adj[u]) - 1])

    for u, v, cap in edges:
        add_edge(u, v, cap)

    total_flow = 0
    while True:
        level = [-1] * num_nodes
        level[source] = 0
        q: deque[int] = deque([source])
        while q:
            u = q.popleft()
            for v, cap, _ in adj[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    q.append(v)
        if level[sink] < 0:
            break

        it = [0] * num_nodes

        def dfs(u: int, pushed: int) -> int:
            if u == sink or pushed == 0:
                return pushed
            while it[u] < len(adj[u]):
                edge = adj[u][it[u]]
                v, cap, rev = edge
                if cap > 0 and level[v] == level[u] + 1:
                    tr = dfs(v, min(pushed, cap))
                    if tr > 0:
                        edge[1] -= tr
                        adj[v][rev][1] += tr
                        return tr
                it[u] += 1
            return 0

        while True:
            pushed = dfs(source, 1 << 62)
            if pushed == 0:
                break
            total_flow += pushed
    return total_flow


def maximum_antichain_weight(
    ancestors: Sequence[frozenset[int]],
    weights: Sequence[int],
) -> int:
    """Compute exact maximum weight of any pairwise-incomparable antichain in a DAG.

    Uses weighted Dilworth reduction on a ``2N + 2`` bipartite flow network:
    ``max_antichain = sum(weights) - min_vertex_cover_weight``.
    """
    n = len(weights)
    if n == 0:
        return 0
    if len(ancestors) != n:
        raise ValueError("ancestors and weights must have equal length")
    total = sum(int(w) for w in weights)
    if total == 0:
        return 0

    source = 2 * n
    sink = 2 * n + 1
    inf_cap = total + 1
    edges: list[tuple[int, int, int]] = []
    for i, w in enumerate(weights):
        wi = int(w)
        if wi < 0:
            raise ValueError(f"negative weight at index {i}: {wi}")
        if wi > 0:
            edges.append((source, i, wi))
            edges.append((i + n, sink, wi))
        for parent in ancestors[i]:
            edges.append((parent, i + n, inf_cap))

    flow = _dinic_max_flow(2 * n + 2, edges, source, sink)
    return total - flow


def compute_program_ancestors(programs: Sequence[ProgramNode]) -> list[frozenset[int]]:
    """Validate topological DAG ordering and compute transitive ancestor index sets."""
    index_of: dict[str, int] = {}
    ancestors: list[frozenset[int]] = []
    for idx, prog in enumerate(programs):
        if prog.symbol in index_of:
            raise ValueError(f"duplicate program symbol {prog.symbol!r}")
        anc: set[int] = set()
        for dep in prog.depends_on:
            if dep not in index_of:
                raise ValueError(
                    f"program {prog.symbol!r} depends on unknown or non-preceding {dep!r}"
                )
            p_idx = index_of[dep]
            anc.add(p_idx)
            anc.update(ancestors[p_idx])
        index_of[prog.symbol] = idx
        ancestors.append(frozenset(anc))
    return ancestors


def assign_critical_path_streams(programs: Sequence[ProgramNode]) -> dict[str, int]:
    """Partition a DAG into minimum concurrent streams keeping the critical path serial.

    Uses minimum chain cover via augmenting paths on the transitive DAG with
    critical-path edges prioritized first.
    """
    n = len(programs)
    if n == 0:
        return {}
    ancestors = compute_program_ancestors(programs)
    direct_deps: list[set[int]] = []
    idx_map = {p.symbol: i for i, p in enumerate(programs)}
    for p in programs:
        direct_deps.append({idx_map[d] for d in p.depends_on})

    # Compute longest path to/from each node to prioritize critical-path chaining.
    depth = [0.0] * n
    for i in range(n):
        best_pred = max((depth[p] for p in direct_deps[i]), default=0.0)
        depth[i] = best_pred + programs[i].estimated_cycles
    tail = [0.0] * n
    for i in range(n - 1, -1, -1):
        succs = [j for j in range(i + 1, n) if i in direct_deps[j]]
        best_succ = max((tail[j] for j in succs), default=0.0)
        tail[i] = best_succ + programs[i].estimated_cycles
    longest = max((depth[i] + tail[i] - programs[i].estimated_cycles for i in range(n)), default=0.0)

    # Order outgoing edges preferring critical-path and direct edges.
    adj: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        cands = [v for v in range(u + 1, n) if u in ancestors[v]]
        cands.sort(
            key=lambda v: (
                0 if abs((depth[u] + tail[v]) - longest) < 1e-6 else 1,
                0 if u in direct_deps[v] else 1,
                v,
            )
        )
        adj[u] = cands

    match_r = [-1] * n
    match_l = [-1] * n

    def try_augment(u: int, seen: list[bool]) -> bool:
        for v in adj[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] == -1 or try_augment(match_r[v], seen):
                match_r[v] = u
                match_l[u] = v
                return True
        return False

    for u in range(n):
        try_augment(u, [False] * n)

    # Extract disjoint chains as stream IDs.
    stream_of: dict[str, int] = {}
    stream_id = 0
    for i in range(n):
        if match_r[i] != -1:
            continue
        cur = i
        while cur != -1:
            stream_of[programs[cur].symbol] = stream_id
            cur = match_l[cur]
        stream_id += 1
    return stream_of


def verify_joint_resources(
    programs: Sequence[ProgramNode],
    topology: DeviceTopology,
    *,
    stream_assignment: Mapping[str, int] | None = None,
    cta_shared_overhead_bytes: int = 1024,
) -> dict[str, Any]:
    """Verify joint 4D SM residency across all concurrent antichains of a ProgramDAG."""
    if not programs:
        return {
            "admitted": True,
            "stream_count": 0,
            "antichain_peaks": {"registers": 0, "shared_bytes": 0, "threads": 0, "blocks": 0},
            "limits": {
                "registers": topology.registers_per_sm,
                "shared_bytes": topology.shared_memory_per_sm_bytes,
                "threads": topology.max_threads_per_sm,
                "blocks": topology.max_blocks_per_sm,
            },
            "violations": [],
        }

    base_ancestors = [set(a) for a in compute_program_ancestors(programs)]
    streams = (
        dict(stream_assignment)
        if stream_assignment is not None
        else {p.symbol: p.stream_index for p in programs}
    )

    # Serialize nodes sharing the same stream into the transitive order.
    last_on_stream: dict[int, int] = {}
    for idx, prog in enumerate(programs):
        sid = streams.get(prog.symbol, 0)
        if sid in last_on_stream:
            prev = last_on_stream[sid]
            base_ancestors[idx].add(prev)
            base_ancestors[idx].update(base_ancestors[prev])
        last_on_stream[sid] = idx

    # Re-close transitivity after adding stream edges.
    for idx in range(len(programs)):
        closure = set(base_ancestors[idx])
        for p in list(closure):
            closure.update(base_ancestors[p])
        base_ancestors[idx] = closure
    ancestors = [frozenset(a) for a in base_ancestors]

    warp_size = max(1, topology.warp_size)
    reg_weights: list[int] = []
    smem_weights: list[int] = []
    thread_weights: list[int] = []
    block_weights: list[int] = []

    for prog in programs:
        grid_ctas = math.prod(max(1, int(g)) for g in prog.grid)
        resident = (
            max(1, math.ceil(grid_ctas / float(max(1, topology.sm_count))))
            if prog.requires_grid_sync
            else 1
        )
        threads = prog.num_warps * warp_size
        regs_aligned = math.ceil(max(0, prog.registers_per_thread) / 8.0) * 8
        smem_aligned = (
            math.ceil(max(0, prog.shared_memory_bytes) / 256.0) * 256
            + (cta_shared_overhead_bytes if prog.shared_memory_bytes > 0 else 0)
        )
        reg_weights.append(regs_aligned * threads * resident)
        smem_weights.append(smem_aligned * resident)
        thread_weights.append(threads * resident)
        block_weights.append(resident)

    peaks = {
        "registers": maximum_antichain_weight(ancestors, reg_weights),
        "shared_bytes": maximum_antichain_weight(ancestors, smem_weights),
        "threads": maximum_antichain_weight(ancestors, thread_weights),
        "blocks": maximum_antichain_weight(ancestors, block_weights),
    }
    limits = {
        "registers": topology.registers_per_sm,
        "shared_bytes": topology.shared_memory_per_sm_bytes,
        "threads": topology.max_threads_per_sm,
        "blocks": topology.max_blocks_per_sm,
    }
    violations: list[str] = []
    for dim, peak_val in peaks.items():
        cap = limits[dim]
        if cap > 0 and peak_val > cap:
            violations.append(f"{dim}: peak={peak_val} > sm_limit={cap}")

    return {
        "admitted": not violations,
        "stream_count": len(set(streams.values())),
        "streams": streams,
        "antichain_peaks": peaks,
        "limits": limits,
        "violations": violations,
    }


@dataclass(frozen=True)
class PDLLaunchSpec:
    """Symmetric SM90+ Programmatic Dependent Launch plan for one DAG node."""

    symbol: str
    stream_id: int
    pdl_wait: bool
    pdl_launch_dependents: bool


def plan_pdl_launch_schedule(
    programs: Sequence[ProgramNode],
    *,
    pdl_supported: bool,
    stream_assignment: Mapping[str, int] | None = None,
) -> list[PDLLaunchSpec]:
    """Emit symmetric PDL wait/launch pairs for same-stream sequential chains.

    Guarantees balanced ``pdl_launch_dependents`` <-> ``pdl_wait`` handoffs
    along each stream lane when the target supports SM90+ PDL, and disables
    PDL cleanly on pre-SM90 hardware.
    """
    streams = (
        dict(stream_assignment)
        if stream_assignment is not None
        else assign_critical_path_streams(programs)
    )
    if not pdl_supported:
        return [
            PDLLaunchSpec(p.symbol, streams[p.symbol], False, False) for p in programs
        ]

    # Group nodes by stream in topological order and pair direct same-stream deps.
    by_stream: dict[int, list[ProgramNode]] = {}
    for p in programs:
        by_stream.setdefault(streams[p.symbol], []).append(p)

    wait_set: set[str] = set()
    signal_set: set[str] = set()
    for lane_nodes in by_stream.values():
        for prev, nxt in zip(lane_nodes, lane_nodes[1:]):
            if prev.symbol in nxt.depends_on:
                signal_set.add(prev.symbol)
                wait_set.add(nxt.symbol)

    return [
        PDLLaunchSpec(
            symbol=p.symbol,
            stream_id=streams[p.symbol],
            pdl_wait=p.symbol in wait_set,
            pdl_launch_dependents=p.symbol in signal_set,
        )
        for p in programs
    ]


class ConcurrentProgramExecutor:
    """Tier-2 multi-stream CUDA DAG executor backed by ``ProgramDAG`` admission."""

    def __init__(
        self,
        programs: Sequence[ProgramNode],
        *,
        topology: DeviceTopology,
        pdl_supported: bool = False,
    ) -> None:
        self.programs = tuple(programs)
        self.topology = topology
        self.streams = assign_critical_path_streams(self.programs)
        self.admission = verify_joint_resources(
            self.programs, topology, stream_assignment=self.streams
        )
        if not self.admission["admitted"]:
            raise RuntimeError(
                f"ProgramDAG rejected by joint SM resource gate: {self.admission['violations']}"
            )
        self.pdl_plan = plan_pdl_launch_schedule(
            self.programs, pdl_supported=pdl_supported, stream_assignment=self.streams
        )
        self._stream_ids = sorted(set(self.streams.values()))

    def execute(
        self,
        callables: Mapping[str, Any],
        *,
        use_cuda_streams: bool = True,
    ) -> dict[str, Any]:
        """Run DAG nodes concurrently across assigned CUDA streams with event sync."""
        import tensorplay as tp

        results: dict[str, Any] = {}
        cuda_ok = use_cuda_streams and tp.cuda.is_available() and len(self._stream_ids) > 1
        if not cuda_ok:
            for node in self.programs:
                results[node.symbol] = callables[node.symbol](results)
            return results

        caller_stream = tp.cuda.current_stream()
        start_ev = tp.cuda.Event()
        start_ev.record(caller_stream)

        lane_streams = {sid: tp.cuda.Stream() for sid in self._stream_ids}
        for s in lane_streams.values():
            s.wait_event(start_ev)

        node_events: dict[str, Any] = {}
        for node in self.programs:
            sid = self.streams[node.symbol]
            stream = lane_streams[sid]
            for dep in node.depends_on:
                if self.streams[dep] != sid:
                    stream.wait_event(node_events[dep])
            with tp.cuda.stream(stream):
                results[node.symbol] = callables[node.symbol](results)
                ev = tp.cuda.Event()
                ev.record(stream)
                node_events[node.symbol] = ev

        for s in lane_streams.values():
            ev_done = tp.cuda.Event()
            ev_done.record(s)
            caller_stream.wait_event(ev_done)
        return results


__all__ = [
    "ConcurrentProgramExecutor",
    "PDLLaunchSpec",
    "ProgramNode",
    "assign_critical_path_streams",
    "compute_program_ancestors",
    "maximum_antichain_weight",
    "plan_pdl_launch_schedule",
    "verify_joint_resources",
]
