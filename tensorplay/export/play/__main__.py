"""CLI for inspecting and independently verifying ``.play`` archives.

Usage::

    python3 -m tensorplay.export.play verify model.play
"""

from __future__ import annotations

import argparse
import json
import sys

from ._verify import verify_play_archive

CLI_SCHEMA = "tensorplay.cli/v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tensorplay.export.play")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ver = sub.add_parser("verify", help="Verify header, CRC32, SHA-256 blobs, and ABI contract")
    p_ver.add_argument("path", help="Path to .play archive")
    args = parser.parse_args(argv)

    if args.cmd == "verify":
        res = verify_play_archive(args.path)
        code = 0 if res["ok"] else 20
        print(
            json.dumps(
                {
                    "schema": CLI_SCHEMA,
                    "command": "play.verify",
                    "ok": bool(res["ok"]),
                    "exit_code": code,
                    "result": res,
                },
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        return code
    return 1


if __name__ == "__main__":
    sys.exit(main())
