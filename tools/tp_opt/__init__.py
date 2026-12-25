"""TensorPlay code-enforced agent optimization loop (`tools.tp_opt`)."""

from .gates import REDLINE_RE, run_generalization_gate, run_redline_gate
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

__all__ = [
    "EVENT_SCHEMA",
    "LOOP_STAGES",
    "MIN_RUNS",
    "PHASES",
    "REDLINE_RE",
    "RUN_SCHEMA",
    "UNWAIVABLE_CHECKS",
    "MeasurementRecord",
    "OptStateMachine",
    "gain_exceeds_noise",
    "run_generalization_gate",
    "run_redline_gate",
    "summarize_runs",
]
