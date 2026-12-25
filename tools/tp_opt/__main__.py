"""Machine-readable CLI for `tools.tp_opt` (schema `tensorplay.cli/v1`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .gates import run_generalization_gate, run_redline_gate
from .runner import CandidateVariant, run_autonomous_opt_loop
from .state import OptStateMachine
from .worktree import FileGpuLease, GitWorktreeSandbox


CLI_SCHEMA = "tensorplay.cli/v1"


def _emit(ok: bool, command: str, result: dict[str, Any], code: int) -> int:
    print(
        json.dumps(
            {
                "schema": CLI_SCHEMA,
                "command": command,
                "ok": ok,
                "exit_code": code,
                "result": result,
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.tp_opt")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status")
    p_status.add_argument("--workdir", required=True)

    p_gen = sub.add_parser("gate-generalization")
    p_gen.add_argument("files", nargs="*")

    p_red = sub.add_parser("gate-redline")
    p_red.add_argument("files", nargs="+")

    args = parser.parse_args(argv)
    if args.cmd == "status":
        sm = OptStateMachine(args.workdir)
        return _emit(True, "opt.status", sm.state, 0)
    if args.cmd == "gate-generalization":
        res = run_generalization_gate(args.files)
        return _emit(res["passed"], "opt.gate-generalization", res, 0 if res["passed"] else 50)
    if args.cmd == "gate-redline":
        res = run_redline_gate(args.files)
        return _emit(res["passed"], "opt.gate-redline", res, 0 if res["passed"] else 50)
    return 1


if __name__ == "__main__":
    sys.exit(main())
