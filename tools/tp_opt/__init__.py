"""TensorPlay code-enforced agent optimization loop (`tools.tp_opt`)."""

from .gates import REDLINE_RE, run_generalization_gate, run_redline_gate
from .runner import CandidateVariant, run_autonomous_opt_loop
from .state import (
    EVENT_SCHEMA,
    LOOP_STAGES,
    MIN_RUNS,
    PHASES,
    RUN_SCHEMA,
    UNWAIVABLE_CHECKS,
    MeasurementRecord,
    OptStateMachine,
    gain_exceeds_noise,
    summarize_runs,
)
from .worktree import FileGpuLease, GitWorktreeSandbox

__all__ = [
    "EVENT_SCHEMA",
    "LOOP_STAGES",
    "MIN_RUNS",
    "PHASES",
    "REDLINE_RE",
    "RUN_SCHEMA",
    "UNWAIVABLE_CHECKS",
    "CandidateVariant",
    "FileGpuLease",
    "GitWorktreeSandbox",
    "MeasurementRecord",
    "OptStateMachine",
    "gain_exceeds_noise",
    "run_autonomous_opt_loop",
    "run_generalization_gate",
    "run_redline_gate",
    "summarize_runs",
]
