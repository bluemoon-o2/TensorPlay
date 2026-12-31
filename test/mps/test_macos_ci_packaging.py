# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""macOS CI release packaging, single-wheel deployment target, dual-standard
Metal shader library, and ProcessGroupTB configuration tests.

Covers:
  1. `.github/ci/macos/build_env_setup.py`: defaults `USE_TP_DISTRIBUTED=1` and
     `MACOSX_DEPLOYMENT_TARGET=15.0` (both overridable via environment) so a
     single `macosx_15_0_arm64` wheel built on `macos-26` ships ProcessGroupTB
     and installs cleanly across macOS 15, 26, and 27 on M1-M6 Macs.
  2. Dual-standard offline metallib (`mps_shaders.metallib` Metal 3.2 base +
     `mps_shaders_m4.metallib` Metal 4.0 overlay) and Xcode-free runtime
     `mps_shaders_src/` staging contract in `p10/CMakeLists.txt`,
     `tools/stage_mps_shaders.py`, `MetalShaderLibrary.{h,mm}`, and
     `pyproject.toml`.
  3. `.github/workflows/mps-acceptance.yml`: default `macos-26` runner with
     optional `macos-15` workflow_dispatch selector and full MPS suite coverage.
  4. Live MPS runtime packaging and Metal 3.2 fallback smoke checks on macOS.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml


EXPECTED_COOP_METAL_STEMS = frozenset(
    {"CooperativeOps", "FusedOptimizer", "PrefillAttention", "Quantized"}
)


def _find_repo_root() -> Path | None:
    """Locate the repository root both in-tree and from CI's .ci-test-tmp."""
    candidates: list[Path] = [Path(__file__).resolve()]
    if gh_ws := os.environ.get("GITHUB_WORKSPACE"):
        candidates.append(Path(gh_ws).resolve())
    candidates.append(Path.cwd().resolve())

    seen: set[Path] = set()
    for base in candidates:
        for parent in (base, *base.parents):
            if parent in seen:
                continue
            seen.add(parent)
            if (
                (parent / ".github" / "ci" / "macos" / "build_env_setup.py").is_file()
                and (parent / "p10" / "CMakeLists.txt").is_file()
            ):
                return parent
    return None


REPO_ROOT = _find_repo_root()


def _require_repo_root() -> Path:
    if REPO_ROOT is None:
        pytest.skip("Repository source tree not available in this test environment")
    return REPO_ROOT


def _load_build_env_setup(repo_root: Path):
    script_path = repo_root / ".github" / "ci" / "macos" / "build_env_setup.py"
    spec = importlib.util.spec_from_file_location("tp_macos_build_env_setup", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_exports(text: str) -> dict[str, str]:
    exports: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("export "):
            continue
        k, _, v = line[len("export ") :].partition("=")
        if len(v) >= 2 and v[0] == "'" and v[-1] == "'":
            v = v[1:-1]
        exports[k] = v
    return exports


# ---------------------------------------------------------------------------
# 1. macOS CI Build Environment Setup (USE_TP_DISTRIBUTED=1 & 15.0 Target)
# ---------------------------------------------------------------------------


class TestMacOSBuildEnvSetup:
    def test_static_build_env_enables_distributed_and_mps(self) -> None:
        repo = _require_repo_root()
        mod = _load_build_env_setup(repo)
        env = mod.MACOS_BUILD_ENV
        assert env["TENSORPLAY_BINARY_BUILD"] == "1"
        assert env["CMAKE_OSX_ARCHITECTURES"] == "arm64"
        assert env["USE_CUDA"] == "0"
        assert env["USE_MPS"] == "1"
        assert env["USE_TP_DISTRIBUTED"] == "1"
        assert env["USE_MKLDNN"] == "OFF"
        assert env["USE_NNPACK"] == "OFF"
        assert env["BLAS_PROVIDER"] == "Accelerate"

    def test_deployment_target_defaults_to_15_0_and_supports_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _require_repo_root()
        mod = _load_build_env_setup(repo)

        monkeypatch.delenv("MACOSX_DEPLOYMENT_TARGET", raising=False)
        assert mod.DEFAULT_DEPLOYMENT_TARGET == "15.0"
        assert mod.deployment_target() == "15.0"

        monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "26.0")
        assert mod.deployment_target() == "26.0"

        monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "  15.4  ")
        assert mod.deployment_target() == "15.4"

    def test_cli_env_out_emits_defaults_and_honors_overrides(
        self, tmp_path: Path
    ) -> None:
        repo = _require_repo_root()
        script = repo / ".github" / "ci" / "macos" / "build_env_setup.py"

        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("MACOSX_DEPLOYMENT_TARGET", "USE_TP_DISTRIBUTED")
        }
        default_out = tmp_path / "default.env"
        subprocess.run(
            [sys.executable, str(script), "--env-out", str(default_out)],
            check=True,
            env=base_env,
        )
        parsed = _parse_exports(default_out.read_text(encoding="utf-8"))
        assert parsed["MACOSX_DEPLOYMENT_TARGET"] == "15.0"
        assert parsed["USE_TP_DISTRIBUTED"] == "1"
        assert parsed["USE_MPS"] == "1"
        assert parsed["CMAKE_OSX_ARCHITECTURES"] == "arm64"

        override_env = dict(base_env)
        override_env["MACOSX_DEPLOYMENT_TARGET"] = "26.0"
        override_env["USE_TP_DISTRIBUTED"] = "0"
        override_out = tmp_path / "override.env"
        subprocess.run(
            [sys.executable, str(script), "--env-out", str(override_out)],
            check=True,
            env=override_env,
        )
        parsed_ov = _parse_exports(override_out.read_text(encoding="utf-8"))
        assert parsed_ov["MACOSX_DEPLOYMENT_TARGET"] == "26.0"
        assert parsed_ov["USE_TP_DISTRIBUTED"] == "0"


# ---------------------------------------------------------------------------
# 2. CMake, Dual-Standard Metallib & Packaging Contracts
# ---------------------------------------------------------------------------


class TestDualStandardMetallibAndPackaging:
    def test_cmake_enables_tb_only_distributed_on_apple(self) -> None:
        repo = _require_repo_root()
        root_cmake = (repo / "CMakeLists.txt").read_text(encoding="utf-8")
        assert 'cmake_dependent_option(TP_USE_TB' in root_cmake
        assert '"USE_TP_DISTRIBUTED AND NOT WIN32"' in root_cmake
        assert '"USE_TP_DISTRIBUTED AND NOT APPLE"' in root_cmake
        assert '"USE_TP_DISTRIBUTED AND NOT WIN32 AND NOT APPLE"' in root_cmake
        assert "src/distributed/tb/ProcessGroupTB.cpp" in root_cmake

    def test_macos_libomp_is_bundled_with_rpath(self) -> None:
        repo = _require_repo_root()
        install_script = (repo / ".github" / "ci" / "macos" / "install_libomp.sh").read_text(
            encoding="utf-8"
        )
        assert 'install_name_tool -id "@rpath/libomp.dylib" lib/libomp.dylib' in install_script
        assert 'install_name_tool -id "${OMP_PREFIX}/lib/libomp.dylib"' not in install_script

        root_cmake = (repo / "CMakeLists.txt").read_text(encoding="utf-8")
        assert 'RENAME libomp.dylib' in root_cmake
        assert 'set(_tp_lib_build_rpath "${_tp_lib_rpath}")' in root_cmake
        assert 'set(_tp_ext_build_rpath "${_tp_ext_rpath}")' in root_cmake
        assert 'INSTALL_RPATH "${_tp_lib_rpath}"' in root_cmake
        assert 'INSTALL_RPATH "${_tp_ext_rpath}"' in root_cmake
        assert 'list(APPEND _tp_lib_rpath "${_tp_omp_lib_dir}")' not in root_cmake
        assert 'list(APPEND _tp_ext_rpath "${_tp_omp_lib_dir}")' not in root_cmake

    def test_no_eager_static_metal_shader_library_init(self) -> None:
        repo = _require_repo_root()
        mps_dir = repo / "p10" / "src" / "backend" / "mps"
        bad_pattern = re.compile(
            r"^\s*static\s+auto&\s+\w+\s*=\s*MetalShaderLibrary::getBundledLibrary\s*\(",
            re.MULTILINE,
        )
        offenders = [
            p.name
            for p in sorted(mps_dir.glob("*.mm"))
            if bad_pattern.search(p.read_text(encoding="utf-8"))
        ]
        assert not offenders, (
            "Eager file-scope MetalShaderLibrary::getBundledLibrary() crashes "
            f"import on GPU-less macOS hosts: {offenders}"
        )

    def test_macos_codecs_staged_bundled_and_verified(self) -> None:
        repo = _require_repo_root()
        install_codecs = (
            repo / ".github" / "ci" / "macos" / "install_codecs.sh"
        ).read_text(encoding="utf-8")
        for token in ("libzlib", "libpng", "libjpeg-turbo", "libjpeg.8.dylib", "libpng16.16.dylib", "libz.1.dylib"):
            assert token in install_codecs, f"Missing {token} in install_codecs.sh"

        build_sh = (repo / ".github" / "ci" / "macos" / "build.sh").read_text(encoding="utf-8")
        assert "install_codecs.sh" in build_sh
        assert "TP_CODEC_PREFIX" in build_sh

        root_cmake = (repo / "CMakeLists.txt").read_text(encoding="utf-8")
        for token in (
            'HINTS "${_tp_codec_prefix}/lib" NO_DEFAULT_PATH',
            "find_library(TP_ZLIB_LIBRARY NAMES libz.1.dylib z libz",
            "RENAME libjpeg.8.dylib",
            "RENAME libpng16.16.dylib",
            "RENAME libz.1.dylib",
        ):
            assert token in root_cmake, f"Missing {token} in CMakeLists.txt"

        assert "verify_macos_wheel.py" in build_sh
        assert '--max-macos "${MACOSX_DEPLOYMENT_TARGET:-15.0}"' in build_sh

    def test_verify_macos_wheel_flags_host_deps_and_high_minos(
        self, tmp_path: Path
    ) -> None:
        import struct
        import zipfile

        repo = _require_repo_root()
        verifier_path = repo / ".github" / "scripts" / "verify_macos_wheel.py"
        spec = importlib.util.spec_from_file_location("verify_macos_wheel", verifier_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        def make_macho(minos: tuple[int, int, int], loads: list[str], rpaths: list[str] = ()) -> bytes:
            cmds = bytearray()
            ncmds = 0
            # LC_BUILD_VERSION
            packed_minos = (minos[0] << 16) | (minos[1] << 8) | minos[2]
            cmds += struct.pack("<IIIIII", 0x32, 24, 1, packed_minos, packed_minos, 0)
            ncmds += 1
            for rp in rpaths:
                b = rp.encode("utf-8") + b"\x00"
                pad = (4 - (len(b) % 4)) % 4
                cmdsize = 12 + len(b) + pad
                cmds += struct.pack("<III", 0x8000001C, cmdsize, 12) + b + b"\x00" * pad
                ncmds += 1
            for dep in loads:
                b = dep.encode("utf-8") + b"\x00"
                pad = (4 - (len(b) % 4)) % 4
                cmdsize = 24 + len(b) + pad
                cmds += struct.pack("<IIIIII", 0xC, cmdsize, 24, 0, 0, 0) + b + b"\x00" * pad
                ncmds += 1
            header = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, ncmds, len(cmds), 0, 0)
            return header + bytes(cmds)

        good_whl = tmp_path / "good.whl"
        with zipfile.ZipFile(good_whl, "w") as zf:
            zf.writestr(
                "tensorplay/_C/__init__.cpython-312-darwin.so",
                make_macho((15, 0, 0), ["@rpath/libjpeg.8.dylib", "/usr/lib/libSystem.B.dylib"], ["@loader_path/../lib"]),
            )
            zf.writestr(
                "tensorplay/lib/libjpeg.8.dylib",
                make_macho((11, 0, 0), ["/usr/lib/libSystem.B.dylib"], ["@loader_path/"]),
            )
        assert mod.verify_wheel(good_whl, max_macos="15.0") == []

        bad_whl = tmp_path / "bad.whl"
        with zipfile.ZipFile(bad_whl, "w") as zf:
            zf.writestr(
                "tensorplay/_C/__init__.cpython-312-darwin.so",
                make_macho(
                    (26, 0, 0),
                    ["/opt/homebrew/opt/jpeg-turbo/lib/libjpeg.8.dylib", "@rpath/missing.dylib"],
                    ["@loader_path/../lib"],
                ),
            )
        errs = mod.verify_wheel(bad_whl, max_macos="15.0")
        assert any("26.0.0 exceeds target 15.0.0" in e for e in errs)
        assert any("/opt/homebrew/opt/jpeg-turbo/lib/libjpeg.8.dylib" in e for e in errs)
        assert any("unresolved @rpath/missing.dylib" in e for e in errs)

    def test_p10_cmake_dual_standard_metallib_and_runtime_bundle(self) -> None:
        repo = _require_repo_root()
        p10_cmake = (repo / "p10" / "CMakeLists.txt").read_text(encoding="utf-8")

        # Cooperative Metal 4 stem set matches stage_mps_shaders.py exactly.
        m_stems = re.search(r"set\(MPS_COOP_METAL_STEMS([^)]+)\)", p10_cmake)
        assert m_stems is not None, "MPS_COOP_METAL_STEMS not found in p10/CMakeLists.txt"
        cmake_stems = set(m_stems.group(1).split())
        assert cmake_stems == EXPECTED_COOP_METAL_STEMS

        # Offline dual-standard outputs + install rules.
        assert 'set(TP_MPS_METAL_DEPLOYMENT_TARGET "15.0"' in p10_cmake
        assert 'set(TP_MPS_METAL4_DEPLOYMENT_TARGET "26.0"' in p10_cmake
        assert 'set(MPS_METALLIB "${TP_PACKAGE_DIR}/lib/mps_shaders.metallib")' in p10_cmake
        assert 'set(MPS_METALLIB_M4 "${TP_PACKAGE_DIR}/lib/mps_shaders_m4.metallib")' in p10_cmake
        assert 'install(FILES "${MPS_METALLIB}" DESTINATION tensorplay/lib)' in p10_cmake
        assert 'install(FILES "${MPS_METALLIB_M4}" DESTINATION tensorplay/lib)' in p10_cmake

        # Base metallib loop compiles ALL shaders at TP_MPS_METAL_STD (not MPS_COOP_METAL_STD).
        base_loop_start = p10_cmake.index("# Compile ALL Metal shaders at the base standard")
        base_loop_end = p10_cmake.index('set(MPS_METALLIB "${TP_PACKAGE_DIR}/lib/mps_shaders.metallib")')
        base_loop_body = p10_cmake[base_loop_start:base_loop_end]
        assert "-std=${TP_MPS_METAL_STD}" in base_loop_body
        assert "MPS_COOP_METAL_STD" not in base_loop_body

        # Metal 4 overlay compiles only MPS_COOP_METAL_STEMS with target 26.0.
        m4_start = p10_cmake.index("if(TP_MPS_HAS_METAL4 AND NOT TP_MPS_METAL_STD")
        m4_end = p10_cmake.index("if(TP_MPS_EMBED_METALLIB)", m4_start)
        m4_body = p10_cmake[m4_start:m4_end]
        assert "metal_stem IN_LIST MPS_COOP_METAL_STEMS" in m4_body
        assert "MACOSX_DEPLOYMENT_TARGET=${TP_MPS_METAL4_DEPLOYMENT_TARGET}" in m4_body
        assert "-std=${MPS_COOP_METAL_STD}" in m4_body

        # Xcode-free runtime source bundle path remains intact.
        assert 'set(MPS_SHADER_BUNDLE_DIR "${TP_PACKAGE_DIR}/lib/mps_shaders_src")' in p10_cmake
        assert 'install(DIRECTORY "${MPS_SHADER_BUNDLE_DIR}" DESTINATION tensorplay/lib)' in p10_cmake

    def test_stage_mps_shaders_produces_28_units_and_4_coop_m4_entries(
        self, tmp_path: Path
    ) -> None:
        repo = _require_repo_root()
        kernels_dir = repo / "p10" / "src" / "backend" / "mps" / "kernels"
        stage_script = repo / "tools" / "stage_mps_shaders.py"

        metal_files = sorted(kernels_dir.glob("*.metal"))
        assert len(metal_files) >= 28

        out_dir = tmp_path / "mps_shaders_src"
        subprocess.run(
            [
                sys.executable,
                str(stage_script),
                "--src-dir",
                str(kernels_dir),
                "--out-dir",
                str(out_dir),
                "--base-std",
                "metal3.2",
                "--coop-std",
                "metal4.0",
            ],
            check=True,
        )
        manifest = out_dir / "manifest.txt"
        assert manifest.is_file()

        entries: dict[str, str] = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            fname, std_ver, sha = line.split("|")
            assert len(sha) == 64
            assert (out_dir / fname).is_file()
            entries[Path(fname).stem] = std_ver

        assert len(entries) == len(metal_files)
        m4_stems = {stem for stem, ver in entries.items() if ver == "4.0"}
        m32_stems = {stem for stem, ver in entries.items() if ver == "3.2"}
        assert m4_stems == EXPECTED_COOP_METAL_STEMS
        assert len(m32_stems) == len(metal_files) - len(EXPECTED_COOP_METAL_STEMS)

    def test_pyproject_wheel_packaging_does_not_exclude_metallibs(self) -> None:
        repo = _require_repo_root()
        pyproject = (repo / "pyproject.toml").read_text(encoding="utf-8")
        assert 'packages = ["tensorplay"]' in pyproject
        # Ensure none of the wheel excludes strip .metallib or mps_shaders_src.
        assert ".metallib" not in pyproject
        assert "mps_shaders" not in pyproject

    def test_metal_shader_library_dual_standard_implementation(self) -> None:
        repo = _require_repo_root()
        hdr = (repo / "p10" / "include" / "backend" / "mps" / "MetalShaderLibrary.h").read_text(
            encoding="utf-8"
        )
        src = (repo / "p10" / "src" / "backend" / "mps" / "MetalShaderLibrary.mm").read_text(
            encoding="utf-8"
        )

        for token in (
            "static bool supportsMetal4();",
            "bool hasMetal4Library() const;",
            "bool loadMetal4Overlay(const std::string& m4_path);",
            "bool loadMetal4OverlayData(const unsigned char* data, unsigned long size);",
            "MTLLibrary_t base_library_ = nil;",
            "MTLLibrary_t m4_library_ = nil;",
        ):
            assert token in hdr, f"Missing declaration in MetalShaderLibrary.h: {token}"

        for token in (
            "deriveMetal4OverlayPath",
            '"_m4.metallib"',
            '"mps_shaders_m4.metallib"',
            "MetalShaderLibrary::supportsMetal4()",
            "is_macos_at_least(MacOSVersion::MACOS_26_0) && has_metal4()",
            "indexBundledLibrary(m4_library_, /*overwrite=*/true)",
            "TP_MPS_EMBED_METALLIB_M4",
        ):
            assert token in src, f"Missing implementation token in MetalShaderLibrary.mm: {token}"

    def test_macos15_deployment_target_availability_guards(self) -> None:
        repo = _require_repo_root()
        # Every Metal 4 type usage in MPS ObjC++ sources must stay inside a
        # __MAC_26_0 compile guard so -mmacosx-version-min=15.0 compiles cleanly.
        mps_files = list((repo / "p10" / "src" / "backend" / "mps").glob("*.mm"))
        mps_files.append(repo / "p10" / "src" / "ProfilerMps.mm")
        mtl4_type_re = re.compile(
            r"\b(id<MTL4[A-Za-z0-9_]+>|MTL4[A-Za-z0-9_]+Descriptor|MTLLanguageVersion4_0)\b"
        )

        for path in mps_files:
            lines = path.read_text(encoding="utf-8").splitlines()
            mac26_depth = 0
            if_stack: list[bool] = []
            for lineno, line in enumerate(lines, start=1):
                stripped = line.strip()
                if stripped.startswith("//"):
                    continue
                if re.match(r"^#\s*if\b", stripped):
                    is_mac26 = "__MAC_26_0" in stripped
                    if_stack.append(is_mac26)
                    if is_mac26:
                        mac26_depth += 1
                elif re.match(r"^#\s*(ifdef|ifndef)\b", stripped):
                    is_mac26 = "__MAC_26_0" in stripped and "ifndef" not in stripped
                    if_stack.append(is_mac26)
                    if is_mac26:
                        mac26_depth += 1
                elif re.match(r"^#\s*else\b", stripped):
                    if if_stack and if_stack[-1]:
                        mac26_depth -= 1
                        if_stack[-1] = False
                elif re.match(r"^#\s*endif\b", stripped):
                    if if_stack:
                        if if_stack.pop():
                            mac26_depth -= 1
                elif mtl4_type_re.search(stripped):
                    assert mac26_depth > 0, (
                        f"{path.name}:{lineno} uses Metal 4 SDK symbol outside "
                        f"#if defined(__MAC_26_0): {stripped}"
                    )

        # ProcessGroupTB must resolve librdma.dylib dynamically via dlopen/dlsym.
        tb_src = (repo / "src" / "distributed" / "tb" / "ProcessGroupTB.cpp").read_text(
            encoding="utf-8"
        )
        assert '"librdma.dylib"' in tb_src
        assert "::dlopen(" in tb_src
        assert "::dlsym(" in tb_src


# ---------------------------------------------------------------------------
# 3. GitHub Actions Workflow (mps-acceptance.yml)
# ---------------------------------------------------------------------------


class TestMPSAcceptanceWorkflow:
    def test_mps_acceptance_workflow_targets_macos26_and_covers_all_suites(self) -> None:
        repo = _require_repo_root()
        wf_path = repo / ".github" / "workflows" / "mps-acceptance.yml"
        wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(wf, dict)

        triggers = wf.get("on", wf.get(True))
        assert isinstance(triggers, dict)

        # workflow_dispatch inputs preserve pytest_extra_args and add runs_on selector.
        dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
        assert "pytest_extra_args" in dispatch_inputs
        runs_on_input = dispatch_inputs["runs_on"]
        assert runs_on_input["type"] == "choice"
        assert runs_on_input["default"] == "macos-26"
        assert "macos-26" in runs_on_input["options"]
        assert "macos-15" in runs_on_input["options"]

        # pull_request paths cover MPS backend, ProcessGroupTB, tests, and macOS CI scripts.
        pr_paths = set(triggers["pull_request"]["paths"])
        for required_path in (
            "p10/src/backend/mps/**",
            "p10/include/backend/mps/**",
            "src/distributed/tb/**",
            "test/mps/**",
            "p10/CMakeLists.txt",
            ".github/ci/macos/**",
            ".github/workflows/mps-acceptance.yml",
        ):
            assert required_path in pr_paths

        # Job calls _binary-build-test.yml on macos-26 by default (matching wheel-platforms.json).
        job = wf["jobs"]["mps-acceptance"]
        assert job["uses"] == "./.github/workflows/_binary-build-test.yml"
        job_with = job["with"]
        assert "macos-26" in job_with["runs_on"]
        assert job_with["runs_on"] != "macos-15"

        platforms = json.loads(
            (repo / ".github" / "config" / "wheel-platforms.json").read_text(encoding="utf-8")
        )
        macos_entry = next(
            p for p in platforms["cpu_platforms"] if p["name"] == "macos-arm64"
        )
        assert macos_entry["runner"] == runs_on_input["default"] == "macos-26"

        # Every MPS test suite is included and exists on disk.
        matrix = json.loads(job_with["test_matrix"])
        assert isinstance(matrix, list) and len(matrix) >= 1
        all_files: set[str] = set()
        for shard in matrix:
            all_files.update(shard["test_files"].split())

        for required_suite in (
            "test/mps/test_mps.py",
            "test/mps/test_mps_graph_cache.py",
            "test/mps/test_mps_llm.py",
            "test/mps/test_mps_nextgen.py",
            "test/mps/test_mps_op_coverage.py",
            "test/mps/test_mps_prof_dist.py",
            "test/mps/test_macos_ci_packaging.py",
        ):
            assert required_suite in all_files
            assert (repo / required_suite).is_file(), f"Missing test file: {required_suite}"


# ---------------------------------------------------------------------------
# 4. Live macOS Runtime Packaging & Metal 3.2 Fallback Smoke
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS runtime packaging check")
class TestLiveMacOSRuntimePackaging:
    def test_installed_mps_shader_assets_and_tb_distributed(self) -> None:
        import tensorplay as tp
        import tensorplay.distributed as dist

        if not tp.mps.is_available():
            pytest.skip("MPS device is not available on this macOS host")

        lib_dir = Path(tp.__file__).resolve().parent / "lib"
        base_metallib = lib_dir / "mps_shaders.metallib"
        m4_metallib = lib_dir / "mps_shaders_m4.metallib"
        src_manifest = lib_dir / "mps_shaders_src" / "manifest.txt"

        assert base_metallib.is_file() or src_manifest.is_file(), (
            f"Expected either {base_metallib} or {src_manifest} in {lib_dir}"
        )
        if base_metallib.is_file() and m4_metallib.is_file():
            assert base_metallib.stat().st_size > 0
            assert m4_metallib.stat().st_size > 0

        # When compiled with USE_TP_DISTRIBUTED=1 (default on macOS CI wheels),
        # ProcessGroupTB must be registered with zero external deps.
        if dist.is_available():
            assert dist.is_tb_available() is True
            assert dist.get_default_backend_for_device("mps") == "tb"

    def test_metal32_fallback_mode_via_env_override(self) -> None:
        import tensorplay as tp

        if not tp.mps.is_available():
            pytest.skip("MPS device is not available on this macOS host")

        env = dict(os.environ)
        env["TP_MPS_METAL4_LIB"] = "0"
        code = (
            "import tensorplay as tp\n"
            "x = tp.randn((16, 32), dtype=tp.float16, device='mps')\n"
            "w = tp.randn((32, 16), dtype=tp.float16, device='mps')\n"
            "y = (x @ w).relu()\n"
            "tp.mps.synchronize()\n"
            "assert y.shape == (16, 16)\n"
            "assert bool(tp.all(tp.isfinite(y.cpu())).item())\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=env)
