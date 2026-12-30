#!/usr/bin/env python3
"""CPU-safe documentation code snippet runner (doctest gate).

Executes fenced Python code blocks in curated CPU-verifiable documentation pages
inside an isolated temporary working directory, plus a compact core CPU API
smoke check. Blocks requiring GPUs, external downloads, third-party optional
libraries, or explicitly marked `# doctest: +SKIP` are skipped cleanly.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback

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

DEFAULT_PAGES = (
    "guide/tensors.md",
    "guide/autograd.md",
    "guide/models.md",
    "guide/datasets.md",
    "guide/transforms.md",
    "guide/saveload.md",
    "accelerator.md",
    "futures.md",
    "random.md",
    "monitor.md",
)

# Skip blocks that explicitly opt out, require accelerators/network/optional
# libraries, or use placeholder ellipses / interactive REPL syntax.
SKIP_SUBSTRINGS = (
    "doctest: +SKIP",
    "cuda",
    "mps",
    "rocm",
    "http://",
    "https://",
    "import PIL",
    "from PIL",
    "download=True",
    "resnet",
    "MyAccelGraph",
    "myaccel",
    "...",
)

FENCE_RE = re.compile(r"```python\s*\n(.*?)\n```", re.DOTALL)


def _should_skip(code: str) -> str | None:
    stripped = code.strip()
    if not stripped:
        return "empty"
    if stripped.startswith(">>>"):
        return "interactive REPL block"
    for token in SKIP_SUBSTRINGS:
        if token in code:
            return f"contains {token!r}"
    return None


def run_page_snippets(page_rel: str, *, verbose: bool = False) -> tuple[int, int, list[str]]:
    _ensure_tensorplay_importable()
    import tensorplay as tp

    page_path = DOCS_SOURCE / page_rel
    if not page_path.is_file():
        return 0, 0, [f"Missing documentation page: {page_rel}"]

    blocks = FENCE_RE.findall(page_path.read_text(encoding="utf-8"))
    ns: dict[str, object] = {"tensorplay": tp, "tp": tp}
    passed = 0
    skipped = 0
    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="tp-doctest-") as tmpdir:
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            for idx, code in enumerate(blocks, 1):
                reason = _should_skip(code)
                if reason is not None:
                    skipped += 1
                    if verbose:
                        print(f"  [skip] {page_rel}#block{idx} ({reason})")
                    continue
                try:
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        exec(compile(code, f"{page_rel}#block{idx}", "exec"), ns)  # noqa: S102
                    passed += 1
                    if verbose:
                        print(f"  [pass] {page_rel}#block{idx}")
                except Exception:
                    tb = traceback.format_exc()
                    failures.append(f"{page_rel}#block{idx} failed:\n{tb}")
        finally:
            os.chdir(old_cwd)

    return passed, skipped, failures


def run_core_cpu_smoke() -> list[str]:
    """Verify core CPU TensorPlay APIs documented in the reference manual."""
    _ensure_tensorplay_importable()
    import tensorplay as tp

    failures: list[str] = []
    try:
        tp.manual_seed(0)
        x = tp.randn(4, 3, requires_grad=True)
        layer = tp.nn.Linear(3, 2)
        y = layer(x).sum()
        y.backward()
        assert x.grad is not None and tuple(x.grad.shape) == (4, 3)

        # Device-agnostic accelerator queries must be safe on CPU-only machines.
        dev = tp.accelerator.current_accelerator(check_available=True)
        assert dev is None or isinstance(dev, tp.device)
        assert isinstance(tp.accelerator.is_available(), bool)
        assert isinstance(tp.accelerator.device_count(), int)

        # Core numerics smoke check.
        a = tp.eye(3)
        assert tp.allclose(tp.linalg.inv(a), a)
        fft_out = tp.fft.fft(tp.tensor([1.0, 0.0, 0.0, 0.0]))
        assert tuple(fft_out.shape) == (4,)
    except Exception:
        failures.append(f"core_cpu_smoke failed:\n{traceback.format_exc()}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pages",
        nargs="+",
        default=list(DEFAULT_PAGES),
        help="Relative paths under docs/source/ to execute.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-block results.")
    parser.add_argument(
        "--allow-gpu",
        action="store_true",
        help="Do not mask CUDA_VISIBLE_DEVICES (default forces deterministic CPU execution).",
    )
    args = parser.parse_args()

    if not args.allow_gpu:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    total_passed = 0
    total_skipped = 0
    all_failures: list[str] = []

    for page in args.pages:
        passed, skipped, failures = run_page_snippets(page, verbose=args.verbose)
        total_passed += passed
        total_skipped += skipped
        all_failures.extend(failures)
        status = "FAIL" if failures else "PASS"
        print(f"[{status}] {page}: passed={passed}, skipped={skipped}, failed={len(failures)}")

    smoke_failures = run_core_cpu_smoke()
    all_failures.extend(smoke_failures)
    print(f"[{'FAIL' if smoke_failures else 'PASS'}] core_cpu_smoke")

    print(
        f"CPU docs doctest summary: passed={total_passed}, "
        f"skipped={total_skipped}, failures={len(all_failures)}"
    )

    if all_failures:
        for msg in all_failures:
            print(msg, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
