#!/usr/bin/env python3
"""Strict documentation hygiene checks for TensorPlay.

Verifies:
1. No stray `docs/build/` or `docs/source/generated/` files are tracked in git.
2. Every `{toctree}` target in `index.md`, `guide/index.md`, and `notes/index.md`
   resolves to an existing documentation file.
3. Every `.. autosummary::` entry across `docs/source/**/*.md` resolves to a real
   importable Python object (zero broken autosummary stubs).
4. Public `__all__` API coverage for key modules (`tensorplay.accelerator` and
   its submodules).
5. `linkcode_resolve` from `docs/source/conf.py` resolves real Python symbols
   (functions, classes, methods, properties, wrapped callables, modules) to valid
   GitHub blob URLs with accurate line ranges, and returns `None` cleanly for
   C++ `_C` extension types/builtins.
6. Optional `--html-dir`: verifies built HTML contains `index.html`, zero
   `_modules/` dumps, real GitHub `linkcode` `[source]` anchors, and reports any
   case-insensitive filename collisions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_SOURCE = REPO_ROOT / "docs" / "source"


def _is_repo_root_entry(entry: str) -> bool:
    try:
        path = Path.cwd() if entry == "" else Path(entry)
        return path.resolve() == REPO_ROOT
    except OSError:
        return False


def _ensure_tensorplay_importable() -> None:
    """Prefer installed site-packages tensorplay over unbuilt repo-root sources."""
    if "tensorplay" in sys.modules:
        return
    orig_sys_path = list(sys.path)
    sys.path[:] = [p for p in orig_sys_path if not _is_repo_root_entry(p)]
    try:
        import tensorplay  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "tensorplay":
            raise
        sys.path[:] = orig_sys_path
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import tensorplay  # noqa: F401


def check_no_tracked_build_artifacts() -> list[str]:
    errors: list[str] = []
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "docs/build", "docs/source/generated"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0:
        tracked = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if tracked:
            errors.append(
                f"Tracked Sphinx build artifacts found in git ({len(tracked)} files, "
                f"e.g. {tracked[:5]}). Remove them from git tracking."
            )
    return errors


def check_toctree_targets() -> tuple[int, list[str]]:
    errors: list[str] = []
    total = 0
    for idx_rel in ("index.md", "guide/index.md", "notes/index.md"):
        idx_path = DOCS_SOURCE / idx_rel
        if not idx_path.is_file():
            errors.append(f"Missing toctree index file: {idx_rel}")
            continue

        in_toctree = False
        seen: set[str] = set()
        for lineno, line in enumerate(idx_path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if "{toctree}" in stripped and stripped.startswith("```"):
                in_toctree = True
                continue
            if not in_toctree:
                continue
            if stripped == "```":
                in_toctree = False
                continue
            if not stripped or stripped.startswith(":"):
                continue

            match = re.search(r"<([^>]+)>$", stripped)
            target = match.group(1).strip() if match else stripped
            if target.startswith(("http://", "https://")):
                continue

            total += 1
            if target in seen:
                errors.append(f"{idx_rel}:{lineno}: duplicate toctree entry '{target}'")
            seen.add(target)

            base = idx_path.parent / target
            if not (
                base.with_suffix(".md").is_file()
                or base.with_suffix(".rst").is_file()
                or (base / "index.md").is_file()
            ):
                errors.append(f"{idx_rel}:{lineno}: broken toctree target '{target}'")
    return total, errors


def _resolve_symbol(fqn: str) -> bool:
    parts = fqn.split(".")
    for split in range(len(parts), 0, -1):
        mod_name = ".".join(parts[:split])
        try:
            obj = importlib.import_module(mod_name)
            for attr in parts[split:]:
                obj = getattr(obj, attr)
            return True
        except Exception:
            continue
    return False


def check_autosummary_entries() -> tuple[int, list[str]]:
    _ensure_tensorplay_importable()
    import tensorplay  # noqa: F401
    import tensorplay._C  # noqa: F401
    import tensorplay._docs  # noqa: F401

    errors: list[str] = []
    total = 0
    mod_directive = re.compile(
        r"^\s*(?:\.\.\s+(?:py:)?(?:currentmodule|automodule|module)::|"
        r"```\{(?:py:)?(?:currentmodule|module)\})\s*(\S+)"
    )
    auto_directive = re.compile(r"^(\s*)\.\.\s+autosummary::")

    for md in sorted(DOCS_SOURCE.rglob("*.md")):
        curmod: str | None = None
        in_auto = False
        auto_indent = 0
        block_seen: set[str] = set()

        for lineno, line in enumerate(md.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            m_cm = mod_directive.match(line)
            if m_cm:
                curmod = m_cm.group(1)

            m_as = auto_directive.match(line)
            if m_as:
                in_auto = True
                auto_indent = len(m_as.group(1))
                block_seen = set()
                continue

            if not in_auto:
                continue

            stripped = line.strip()
            if not stripped:
                continue
            indent = len(line) - len(line.lstrip())
            if indent <= auto_indent or stripped.startswith("```"):
                in_auto = False
                continue
            if stripped.startswith(":"):
                continue

            entry = stripped.lstrip("~")
            rel_md = md.relative_to(DOCS_SOURCE).as_posix()
            if entry in block_seen:
                errors.append(f"{rel_md}:{lineno}: duplicate autosummary entry '{entry}'")
            block_seen.add(entry)

            total += 1
            candidates = (
                [entry]
                if ("." in entry and entry.startswith("tensorplay"))
                else ([f"{curmod}.{entry}", entry] if curmod else [entry])
            )
            if not any(_resolve_symbol(c) for c in candidates):
                errors.append(f"{rel_md}:{lineno}: unresolvable autosummary symbol '{candidates[0]}'")

    return total, errors


def check_module_all_coverage() -> list[str]:
    """Verify public __all__ exports of flagship modules are documented."""
    errors: list[str] = []
    coverage_targets = [
        ("tensorplay.accelerator", DOCS_SOURCE / "accelerator.md"),
    ]
    for mod_name, doc_path in coverage_targets:
        if not doc_path.is_file():
            errors.append(f"Missing reference doc for {mod_name}: {doc_path}")
            continue
        mod = importlib.import_module(mod_name)
        exports = getattr(mod, "__all__", [])
        doc_text = doc_path.read_text(encoding="utf-8")
        missing = [
            sym
            for sym in exports
            if f"{mod_name}.{sym}" not in doc_text and f"`{sym}`" not in doc_text
        ]
        if missing:
            errors.append(
                f"{doc_path.relative_to(REPO_ROOT)} is missing __all__ exports from {mod_name}: "
                + ", ".join(missing)
            )
    return errors


def check_linkcode_resolve() -> list[str]:
    errors: list[str] = []
    if str(DOCS_SOURCE) not in sys.path:
        sys.path.insert(0, str(DOCS_SOURCE))
    import conf  # type: ignore[import-not-found]

    resolve = getattr(conf, "linkcode_resolve", None)
    if not callable(resolve):
        return ["docs/source/conf.py does not define a callable linkcode_resolve(domain, info)."]

    # Python symbols that MUST resolve to valid GitHub blob URLs with line ranges.
    must_resolve = [
        ("py", {"module": "tensorplay.accelerator", "fullname": "current_accelerator"}),
        ("py", {"module": "tensorplay.accelerator", "fullname": "Graph"}),
        ("py", {"module": "tensorplay.accelerator", "fullname": "Graph.capture_begin"}),
        ("py", {"module": "tensorplay.nn.modules.linear", "fullname": "Linear"}),
        ("py", {"module": "tensorplay.nn.modules.linear", "fullname": "Linear.forward"}),
        ("py", {"module": "tensorplay.accelerator", "fullname": "memory"}),
    ]
    # Add decorated contextmanager `graph` if present in the active package.
    import tensorplay.accelerator as _acc

    if hasattr(_acc, "graph"):
        must_resolve.append(("py", {"module": "tensorplay.accelerator", "fullname": "graph"}))

    url_re = re.compile(
        r"^https://github\.com/bluemoon-o2/TensorPlay/blob/[^/]+/(.+)#L(\d+)-L(\d+)$"
    )
    for domain, info in must_resolve:
        url = resolve(domain, info)
        if not url:
            errors.append(f"linkcode_resolve returned None for {info}")
            continue
        m = url_re.match(url)
        if not m:
            errors.append(f"linkcode_resolve returned malformed URL for {info}: {url}")
            continue
        rel_path, start_s, end_s = m.group(1), m.group(2), m.group(3)
        start, end = int(start_s), int(end_s)
        target_file = REPO_ROOT / rel_path
        if not target_file.is_file():
            errors.append(f"linkcode_resolve path does not exist in repo for {info}: {rel_path}")
            continue
        line_count = len(target_file.read_text(encoding="utf-8", errors="ignore").splitlines())
        if not (1 <= start <= end <= line_count):
            errors.append(
                f"linkcode_resolve line range L{start}-L{end} out of bounds "
                f"(1..{line_count}) for {rel_path}"
            )

    # C++ / non-py / invalid symbols MUST return None cleanly without raising.
    must_return_none = [
        ("c", {"names": ["foo"]}),
        ("py", {"module": "tensorplay._C", "fullname": "TensorBase"}),
        ("py", {"module": "tensorplay", "fullname": "Tensor"}),
        ("py", {"module": "tensorplay", "fullname": "float32"}),
        ("py", {"module": "tensorplay", "fullname": "__nonexistent_symbol__"}),
        ("py", {"module": "nonexistent_module_xyz", "fullname": "foo"}),
        ("py", {"module": "", "fullname": ""}),
    ]
    for domain, info in must_return_none:
        try:
            url = resolve(domain, info)
        except Exception as exc:
            errors.append(f"linkcode_resolve raised {type(exc).__name__} for {info}: {exc}")
            continue
        if url is not None:
            errors.append(f"linkcode_resolve should return None for {info}, got: {url}")

    return errors


def check_html_output(html_dir: Path) -> list[str]:
    errors: list[str] = []
    if not html_dir.is_dir():
        return [f"HTML output directory does not exist: {html_dir}"]

    index_html = html_dir / "index.html"
    if not index_html.is_file() or index_html.stat().st_size == 0:
        errors.append(f"Missing or empty index.html in {html_dir}")

    modules_dir = html_dir / "_modules"
    if modules_dir.exists():
        errors.append(
            f"Unexpected _modules/ directory found in {html_dir}; "
            "sphinx.ext.viewcode should be replaced by sphinx.ext.linkcode."
        )

    # Verify at least one generated API page contains a GitHub linkcode [source] anchor.
    linkcode_anchor_re = re.compile(
        r'href="https://github\.com/bluemoon-o2/TensorPlay/blob/[^"]+#L\d+-L\d+"[^>]*>'
        r'<span class="viewcode-link">'
    )
    sample_pages = list((html_dir / "generated").glob("*.html"))[:50] if (html_dir / "generated").is_dir() else []
    sample_pages.extend(p for p in [html_dir / "accelerator.html", html_dir / "nn.html"] if p.is_file())
    found_linkcode = any(
        linkcode_anchor_re.search(p.read_text(encoding="utf-8", errors="ignore"))
        for p in sample_pages
    )
    if sample_pages and not found_linkcode:
        errors.append(
            "No GitHub linkcode [source] anchors found in sampled HTML pages "
            f"({len(sample_pages)} files checked)."
        )

    # Informational check for case-insensitive collisions (handled by tar.gz artifact).
    lower_map: dict[str, list[str]] = defaultdict(list)
    for p in html_dir.rglob("*"):
        if p.is_file():
            rel = p.relative_to(html_dir).as_posix()
            lower_map[rel.lower()].append(rel)
    collisions = {k: sorted(v) for k, v in lower_map.items() if len(v) > 1}
    if collisions:
        print(
            f"Note: {len(collisions)} case-insensitive HTML path pair(s) detected "
            f"(e.g. {next(iter(collisions.values()))}); archive packaging protects CI artifacts."
        )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--html-dir",
        type=Path,
        default=None,
        help="Optional built Sphinx HTML directory to verify post-build invariants.",
    )
    parser.add_argument(
        "--html-only",
        action="store_true",
        help="Only run post-build HTML checks (requires --html-dir).",
    )
    args = parser.parse_args()

    errors: list[str] = []

    if not args.html_only:
        errors.extend(check_no_tracked_build_artifacts())
        toc_count, toc_errs = check_toctree_targets()
        errors.extend(toc_errs)
        auto_count, auto_errs = check_autosummary_entries()
        errors.extend(auto_errs)
        errors.extend(check_module_all_coverage())
        errors.extend(check_linkcode_resolve())
        print(
            f"Docs hygiene summary: toctree={toc_count} targets, "
            f"autosummary={auto_count} symbols, errors={len(errors)}"
        )

    if args.html_dir is not None:
        html_errs = check_html_output(args.html_dir)
        errors.extend(html_errs)
        print(f"HTML output check ({args.html_dir}): errors={len(html_errs)}")

    if errors:
        print("\nDocs hygiene FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Docs hygiene PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
