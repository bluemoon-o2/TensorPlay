#!/usr/bin/env python3
"""Evaluate Sphinx linkcheck output.json with strict first-party gating.

- Fails (exit 1) if any broken link targets first-party resources
  (`github.com/bluemoon-o2/TensorPlay`, `tensorplay.cn`, or local/relative links).
- Emits GitHub Actions `::warning::` annotations for broken third-party external
  links so transient upstream outages never spuriously break CI.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

FIRST_PARTY_HOSTS = frozenset(
    {
        "tensorplay.cn",
        "www.tensorplay.cn",
        "docs.tensorplay.cn",
        "forum.tensorplay.org",
    }
)


def is_first_party_uri(uri: str) -> bool:
    if not uri:
        return True
    parsed = urlparse(uri)
    if not parsed.scheme:
        return True
    host = (parsed.hostname or "").lower()
    if host in FIRST_PARTY_HOSTS:
        return True
    if host == "github.com":
        path_lower = parsed.path.lower().lstrip("/")
        return path_lower.startswith("bluemoon-o2/tensorplay")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report",
        type=Path,
        help="Path to Sphinx linkcheck output.json (e.g. docs/build/linkcheck/output.json).",
    )
    parser.add_argument(
        "--strict-external",
        action="store_true",
        help="Fail on broken third-party external links as well.",
    )
    args = parser.parse_args()

    if not args.report.is_file():
        print(f"Linkcheck report not found: {args.report}", file=sys.stderr)
        return 1

    counts: Counter[str] = Counter()
    first_party_broken: list[dict[str, object]] = []
    third_party_broken: list[dict[str, object]] = []

    for raw in args.report.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        entry = json.loads(raw)
        status = str(entry.get("status", "unknown"))
        counts[status] += 1
        if status == "broken":
            uri = str(entry.get("uri", ""))
            if is_first_party_uri(uri):
                first_party_broken.append(entry)
            else:
                third_party_broken.append(entry)

    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "no links checked"
    print(f"Linkcheck summary: {summary}")

    for item in third_party_broken:
        loc = f"{item.get('filename', '?')}:{item.get('lineno', '?')}"
        print(f"::warning::External link broken at {loc}: {item.get('uri')} ({item.get('info')})")

    failed = first_party_broken + (third_party_broken if args.strict_external else [])
    if failed:
        print("\nFirst-party / strict linkcheck failures:", file=sys.stderr)
        for item in failed:
            loc = f"{item.get('filename', '?')}:{item.get('lineno', '?')}"
            print(f"  - {loc}: {item.get('uri')} ({item.get('info')})", file=sys.stderr)
        return 1

    print(
        f"Linkcheck PASSED (first-party broken: 0, third-party warnings: {len(third_party_broken)})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
