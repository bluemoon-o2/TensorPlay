"""End-to-end verification of TensorPlay's Stable C ABI (v1.0).

Compiles and runs two out-of-tree PrivateUse1 backend plugins:
  1. Pure C11 (`cc -std=c11 -Werror`) including ONLY <tensorplay/stable/c_api.h>
  2. C++17 (`c++ -std=c++17 -Werror`) including ONLY <tensorplay/stable/cpp_api.h>

Both plugins are verified with `nm -D -u` to import ZERO internal C++ symbols
from libp10.so (strictly `tp_stable_*`), then exercised end-to-end through
factories, copies, native kernels, views, host fallbacks, autograd, and
profiler device timing.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("tensorplay")

HERE = Path(__file__).resolve().parent
SCENARIO = HERE / "stable_abi" / "scenario.py"

CASES = [
    "symbol_isolation",
    "device_and_factories",
    "native_kernel_and_views",
    "host_fallbacks",
    "autograd",
    "profiler_timer",
]


def _has_c_and_cxx() -> bool:
    has_cc = bool(shutil.which(os.environ.get("CC", "cc")) or shutil.which("gcc"))
    has_cxx = bool(shutil.which(os.environ.get("CXX", "c++")) or shutil.which("g++"))
    return has_cc and has_cxx and bool(shutil.which("nm"))


pytestmark = pytest.mark.skipif(
    not _has_c_and_cxx(),
    reason="requires C compiler, C++ compiler, and nm to build and verify Stable ABI plugins",
)


@pytest.fixture(scope="module", params=["c11", "cpp17"])
def suite(request, tmp_path_factory):
    mode = request.param
    env = dict(os.environ)
    env["STABLE_ABI_BUILD_DIR"] = str(tmp_path_factory.mktemp(f"stable_abi_{mode}"))
    env["TENSORPLAY_DEVICE_BACKEND_AUTOLOAD"] = "0"
    proc = subprocess.run(
        [sys.executable, str(SCENARIO), mode],
        capture_output=True, text=True, env=env, timeout=300,
    )
    lines = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not lines:
        pytest.fail(
            f"stable_abi ({mode}) crashed (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return mode, json.loads(lines[-1])


@pytest.mark.parametrize("case", CASES)
def test_stable_abi_plugin(suite, case):
    mode, results = suite
    if "load_backend" in results:
        pytest.fail(f"[{mode}] building or loading plugin failed:\n{results['load_backend']}")
    assert case in results, f"[{mode}] case {case} did not run; ran: {sorted(results)}"
    assert results[case] == "ok", f"[{mode}] {case} failed:\n{results[case]}"
