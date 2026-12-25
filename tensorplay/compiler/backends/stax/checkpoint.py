"""White-box stage checkpoints, selection overrides, and numerical contracts.

Provides deterministic, JSON-and-Python serializable snapshots at every major
Stax compilation boundary so developers and automated agents can inspect, diff,
verify, override selection decisions, and resume compilation cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


CHECKPOINT_SCHEMA = "tensorplay.stax.checkpoint/v1"
CONTRACT_SCHEMA = "tensorplay.stax.numerical-contract/v1"

STAGES: tuple[str, ...] = (
    "captured",
    "post_grad",
    "post_fusion",
    "scheduled",
    "bufferized",
    "codegen",
)


def canonical_json(value: Any) -> str:
    """Serialize any nested structure deterministically without NaN/Inf."""
    return json.dumps(
        _jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(v) for v in value), key=lambda x: canonical_json(x))
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _jsonable(value.to_dict())
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    return str(value)


def sha256_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class NumericalContract:
    """Explicit numerical semantics sealed into a compiled region's hash."""

    profile: str = "default"
    preserve_rounding_boundaries: bool = True
    activation_quantization: str = "none"
    rtol: float = 1e-2
    atol: float = 1e-2
    relaxed_transforms: tuple[str, ...] = ()

    def with_relaxed(self, transform_name: str) -> NumericalContract:
        if transform_name in self.relaxed_transforms:
            return self
        return NumericalContract(
            profile=self.profile,
            preserve_rounding_boundaries=self.preserve_rounding_boundaries,
            activation_quantization=self.activation_quantization,
            rtol=self.rtol,
            atol=self.atol,
            relaxed_transforms=tuple(sorted((*self.relaxed_transforms, transform_name))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CONTRACT_SCHEMA,
            "profile": self.profile,
            "preserve_rounding_boundaries": self.preserve_rounding_boundaries,
            "activation_quantization": self.activation_quantization,
            "rtol": self.rtol,
            "atol": self.atol,
            "relaxed_transforms": list(self.relaxed_transforms),
        }

    def digest(self) -> str:
        return sha256_canonical(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NumericalContract:
        return cls(
            profile=str(data.get("profile", "default")),
            preserve_rounding_boundaries=bool(
                data.get("preserve_rounding_boundaries", True)
            ),
            activation_quantization=str(data.get("activation_quantization", "none")),
            rtol=float(data.get("rtol", 1e-2)),
            atol=float(data.get("atol", 1e-2)),
            relaxed_transforms=tuple(str(x) for x in data.get("relaxed_transforms", ())),
        )


@dataclass(frozen=True)
class StageSelectionDecision:
    """Recorded candidate selection at a Stax decision boundary."""

    stage: str
    selection_point: str
    chosen: str
    candidates: tuple[str, ...] = ()
    reason: str = ""
    overridden: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "selection_point": self.selection_point,
            "chosen": self.chosen,
            "candidates": list(self.candidates),
            "reason": self.reason,
            "overridden": self.overridden,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageSelectionDecision:
        return cls(
            stage=str(data["stage"]),
            selection_point=str(data["selection_point"]),
            chosen=str(data["chosen"]),
            candidates=tuple(str(c) for c in data.get("candidates", ())),
            reason=str(data.get("reason", "")),
            overridden=bool(data.get("overridden", False)),
        )


@dataclass(frozen=True)
class StageCheckpoint:
    """Immutable white-box snapshot of a Stax compilation stage."""

    stage: str
    region_name: str
    target_name: str
    nodes: tuple[dict[str, Any], ...]
    numerical_contract: NumericalContract = field(default_factory=NumericalContract)
    selections: tuple[StageSelectionDecision, ...] = ()
    parent_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    generated_source: str | None = None
    semantic_hash: str = ""

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"unknown checkpoint stage {self.stage!r}; expected one of {STAGES}")
        computed = self.compute_semantic_hash()
        if not self.semantic_hash:
            object.__setattr__(self, "semantic_hash", computed)

    def compute_semantic_hash(self) -> str:
        """Compute deterministic structural hash excluding non-semantic timings."""
        payload = {
            "schema": CHECKPOINT_SCHEMA,
            "stage": self.stage,
            "region_name": self.region_name,
            "target_name": self.target_name,
            "nodes": list(self.nodes),
            "numerical_contract": self.numerical_contract.to_dict(),
            "selections": [s.to_dict() for s in self.selections],
            "parent_hash": self.parent_hash,
            "generated_source": self.generated_source,
        }
        return sha256_canonical(payload)

    def verify(self) -> dict[str, Any]:
        """Verify structural integrity, semantic hash, and numerical contract."""
        errors: list[str] = []
        expected = self.compute_semantic_hash()
        if self.semantic_hash != expected:
            errors.append(
                f"semantic_hash mismatch: recorded={self.semantic_hash} computed={expected}"
            )
        if (
            self.numerical_contract.preserve_rounding_boundaries
            and self.numerical_contract.relaxed_transforms
        ):
            # Relaxed transforms are permitted when explicitly listed; record for audit.
            relaxed = list(self.numerical_contract.relaxed_transforms)
        else:
            relaxed = []
        seen_names: set[str] = set()
        for idx, node in enumerate(self.nodes):
            name = str(node.get("name", f"node_{idx}"))
            if name in seen_names:
                errors.append(f"duplicate node name {name!r} at index {idx}")
            seen_names.add(name)
        return {
            "ok": not errors,
            "stage": self.stage,
            "semantic_hash": self.semantic_hash,
            "node_count": len(self.nodes),
            "relaxed_transforms": relaxed,
            "errors": errors,
        }

    def diff(self, other: StageCheckpoint) -> dict[str, Any]:
        """Compute a deterministic structural diff against another checkpoint."""
        left_nodes = {str(n.get("name", i)): n for i, n in enumerate(self.nodes)}
        right_nodes = {str(n.get("name", i)): n for i, n in enumerate(other.nodes)}
        added = sorted(set(right_nodes) - set(left_nodes))
        removed = sorted(set(left_nodes) - set(right_nodes))
        changed = sorted(
            name
            for name in set(left_nodes) & set(right_nodes)
            if canonical_json(left_nodes[name]) != canonical_json(right_nodes[name])
        )
        left_sel = {s.selection_point: s.chosen for s in self.selections}
        right_sel = {s.selection_point: s.chosen for s in other.selections}
        selection_deltas = {
            k: {"before": left_sel.get(k), "after": right_sel.get(k)}
            for k in sorted(set(left_sel) | set(right_sel))
            if left_sel.get(k) != right_sel.get(k)
        }
        return {
            "before_stage": self.stage,
            "after_stage": other.stage,
            "before_hash": self.semantic_hash,
            "after_hash": other.semantic_hash,
            "hash_changed": self.semantic_hash != other.semantic_hash,
            "contract_changed": (
                self.numerical_contract.digest() != other.numerical_contract.digest()
            ),
            "nodes_added": added,
            "nodes_removed": removed,
            "nodes_changed": changed,
            "selection_deltas": selection_deltas,
        }

    def with_override(
        self,
        *,
        selection_overrides: Mapping[str, str] | None = None,
        numerical_contract: NumericalContract | None = None,
        metadata_updates: Mapping[str, Any] | None = None,
        reason: str = "checkpoint_override",
    ) -> StageCheckpoint:
        """Return a derived checkpoint carrying explicit overrides and parent lineage."""
        overrides = dict(selection_overrides or {})
        existing: dict[str, StageSelectionDecision] = {
            s.selection_point: s for s in self.selections
        }
        updated_sels: list[StageSelectionDecision] = []
        seen: set[str] = set()
        for s in self.selections:
            seen.add(s.selection_point)
            if s.selection_point in overrides:
                updated_sels.append(
                    StageSelectionDecision(
                        stage=s.stage,
                        selection_point=s.selection_point,
                        chosen=overrides[s.selection_point],
                        candidates=s.candidates,
                        reason=f"overridden:{reason}",
                        overridden=True,
                    )
                )
            else:
                updated_sels.append(s)
        for pt, chosen in sorted(overrides.items()):
            if pt not in seen:
                updated_sels.append(
                    StageSelectionDecision(
                        stage=self.stage,
                        selection_point=pt,
                        chosen=chosen,
                        candidates=(chosen,),
                        reason=f"overridden:{reason}",
                        overridden=True,
                    )
                )
        new_meta = dict(self.metadata)
        if metadata_updates:
            new_meta.update(metadata_updates)
        return StageCheckpoint(
            stage=self.stage,
            region_name=self.region_name,
            target_name=self.target_name,
            nodes=self.nodes,
            numerical_contract=numerical_contract or self.numerical_contract,
            selections=tuple(updated_sels),
            parent_hash=self.semantic_hash,
            metadata=new_meta,
            generated_source=self.generated_source,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CHECKPOINT_SCHEMA,
            "stage": self.stage,
            "region_name": self.region_name,
            "target_name": self.target_name,
            "semantic_hash": self.semantic_hash,
            "parent_hash": self.parent_hash,
            "numerical_contract": self.numerical_contract.to_dict(),
            "selections": [s.to_dict() for s in self.selections],
            "nodes": list(self.nodes),
            "metadata": _jsonable(self.metadata),
            "generated_source": self.generated_source,
        }

    def to_python_script(self) -> str:
        """Render an editable Python module that reconstructs this checkpoint."""
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)
        return (
            '"""Editable Stax stage checkpoint reconstruction script."""\n'
            "from __future__ import annotations\n\n"
            "import json\n"
            "from tensorplay.compiler.backends.stax.checkpoint import StageCheckpoint\n\n"
            f"CHECKPOINT_JSON = r'''{payload}'''\n\n"
            "def build_checkpoint() -> StageCheckpoint:\n"
            "    return StageCheckpoint.from_dict(json.loads(CHECKPOINT_JSON))\n"
        )

    def save(self, directory: str | Path) -> dict[str, Path]:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.stage}.checkpoint.json"
        py_path = out_dir / f"{self.stage}.checkpoint.py"
        json_path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        py_path.write_text(self.to_python_script(), encoding="utf-8")
        return {"json": json_path, "python": py_path}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageCheckpoint:
        if data.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError(
                f"unsupported checkpoint schema {data.get('schema')!r}; expected {CHECKPOINT_SCHEMA!r}"
            )
        return cls(
            stage=str(data["stage"]),
            region_name=str(data["region_name"]),
            target_name=str(data["target_name"]),
            nodes=tuple(dict(n) for n in data.get("nodes", ())),
            numerical_contract=NumericalContract.from_dict(
                data.get("numerical_contract", {})
            ),
            selections=tuple(
                StageSelectionDecision.from_dict(s) for s in data.get("selections", ())
            ),
            parent_hash=data.get("parent_hash"),
            metadata=dict(data.get("metadata", {})),
            generated_source=data.get("generated_source"),
            semantic_hash=str(data.get("semantic_hash", "")),
        )

    @classmethod
    def load(cls, path: str | Path) -> StageCheckpoint:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


class CheckpointStopRequested(RuntimeError):
    """Raised intentionally when a CheckpointSession stops at ``stop_after``."""

    def __init__(self, checkpoint: StageCheckpoint) -> None:
        super().__init__(f"stopped at Stax stage {checkpoint.stage!r}")
        self.checkpoint = checkpoint


class CheckpointSession:
    """Thread-local recorder for Stax white-box stage checkpoints and overrides."""

    _active: CheckpointSession | None = None

    def __init__(
        self,
        *,
        region_name: str = "region",
        target_name: str = "auto",
        dump_dir: str | Path | None = None,
        stop_after: str | None = None,
        decisions: Mapping[str, str] | None = None,
        numerical_contract: NumericalContract | None = None,
        resume_from: StageCheckpoint | str | Path | None = None,
    ) -> None:
        if stop_after is not None and stop_after not in STAGES:
            raise ValueError(f"invalid stop_after stage {stop_after!r}")
        resumed: StageCheckpoint | None = None
        if resume_from is not None:
            resumed = (
                resume_from
                if isinstance(resume_from, StageCheckpoint)
                else StageCheckpoint.load(resume_from)
            )
            ver = resumed.verify()
            if not ver["ok"]:
                raise ValueError(f"cannot resume from corrupted checkpoint: {ver['errors']}")
        self.region_name = resumed.region_name if resumed is not None and region_name == "region" else region_name
        self.target_name = resumed.target_name if resumed is not None and target_name == "auto" else target_name
        self.dump_dir = Path(dump_dir) if dump_dir is not None else None
        self.stop_after = stop_after
        merged_decisions: dict[str, str] = {}
        if resumed is not None:
            for sel in resumed.selections:
                if sel.overridden:
                    merged_decisions[sel.selection_point] = sel.chosen
        if decisions:
            merged_decisions.update(decisions)
        self.decisions = merged_decisions
        self.numerical_contract = (
            numerical_contract
            if numerical_contract is not None
            else (resumed.numerical_contract if resumed is not None else NumericalContract())
        )
        self.resumed_from: StageCheckpoint | None = resumed
        self.checkpoints: dict[str, StageCheckpoint] = {}
        self._last_hash: str | None = resumed.semantic_hash if resumed is not None else None
        if resumed is not None:
            self.checkpoints[resumed.stage] = resumed
        self._prev: CheckpointSession | None = None

    def stage_already_completed(self, stage: str) -> bool:
        """Return True when ``stage`` is at or before the resumed checkpoint stage."""
        if self.resumed_from is None:
            return False
        return STAGES.index(stage) <= STAGES.index(self.resumed_from.stage)

    @classmethod
    def resume(
        cls,
        checkpoint: StageCheckpoint | str | Path,
        *,
        decisions: Mapping[str, str] | None = None,
        dump_dir: str | Path | None = None,
        stop_after: str | None = None,
        numerical_contract: NumericalContract | None = None,
    ) -> CheckpointSession:
        """Open a new ``CheckpointSession`` continuing from ``checkpoint``."""
        return cls(
            resume_from=checkpoint,
            decisions=decisions,
            dump_dir=dump_dir,
            stop_after=stop_after,
            numerical_contract=numerical_contract,
        )

    def __enter__(self) -> CheckpointSession:
        self._prev = CheckpointSession._active
        CheckpointSession._active = self
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        CheckpointSession._active = self._prev
        return False

    @classmethod
    def current(cls) -> CheckpointSession | None:
        return cls._active

    def resolve_selection(
        self,
        *,
        stage: str,
        selection_point: str,
        default_choice: str,
        candidates: Sequence[str] = (),
        reason: str = "",
    ) -> StageSelectionDecision:
        override = self.decisions.get(selection_point)
        if override is not None:
            return StageSelectionDecision(
                stage=stage,
                selection_point=selection_point,
                chosen=override,
                candidates=tuple(candidates),
                reason=f"overridden:{reason}" if reason else "overridden",
                overridden=True,
            )
        return StageSelectionDecision(
            stage=stage,
            selection_point=selection_point,
            chosen=default_choice,
            candidates=tuple(candidates),
            reason=reason,
            overridden=False,
        )

    def record(
        self,
        stage: str,
        *,
        nodes: Sequence[Mapping[str, Any]],
        selections: Sequence[StageSelectionDecision] = (),
        metadata: Mapping[str, Any] | None = None,
        generated_source: str | None = None,
        target_name: str | None = None,
    ) -> StageCheckpoint:
        merged_sels: list[StageSelectionDecision] = []
        prior = self.checkpoints.get(stage)
        if prior is not None:
            merged_sels.extend(prior.selections)
        seen_pts = {s.selection_point for s in merged_sels}
        for s in selections:
            if s.selection_point not in seen_pts:
                merged_sels.append(s)
                seen_pts.add(s.selection_point)
        parent = prior.parent_hash if prior is not None else self._last_hash
        ckpt = StageCheckpoint(
            stage=stage,
            region_name=self.region_name,
            target_name=target_name or self.target_name,
            nodes=tuple(dict(n) for n in nodes),
            numerical_contract=self.numerical_contract,
            selections=tuple(merged_sels),
            parent_hash=parent,
            metadata=dict(metadata or {}),
            generated_source=generated_source,
        )
        self.checkpoints[stage] = ckpt
        self._last_hash = ckpt.semantic_hash
        if self.dump_dir is not None:
            ckpt.save(self.dump_dir)
        if self.stop_after == stage:
            raise CheckpointStopRequested(ckpt)
        return ckpt


def snapshot_graph_module_nodes(graph_module: Any) -> list[dict[str, Any]]:
    """Extract a canonical node list from a TensorPlay GraphModule."""
    graph = getattr(graph_module, "graph", None)
    if graph is None:
        return []
    nodes_out: list[dict[str, Any]] = []
    for node in graph.nodes:
        meta = getattr(node, "meta", {}) or {}
        val = meta.get("val")
        shape = None
        dtype = None
        device = None
        if val is not None and hasattr(val, "shape"):
            shape = [str(d) for d in val.shape]
            dtype = str(getattr(val, "dtype", ""))
            device = str(getattr(val, "device", ""))
        nodes_out.append(
            {
                "name": str(getattr(node, "name", "")),
                "op": str(getattr(node, "op", "")),
                "target": str(getattr(node, "target", "")),
                "shape": shape,
                "dtype": dtype,
                "device": device,
            }
        )
    return nodes_out


__all__ = [
    "CHECKPOINT_SCHEMA",
    "CONTRACT_SCHEMA",
    "STAGES",
    "CheckpointSession",
    "CheckpointStopRequested",
    "NumericalContract",
    "StageCheckpoint",
    "StageSelectionDecision",
    "canonical_json",
    "sha256_canonical",
    "snapshot_graph_module_nodes",
]
