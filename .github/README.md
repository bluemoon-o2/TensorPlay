# TensorPlay CI/CD Architecture

Next-generation, zero-legacy CI built on `pyproject.toml` + `scikit-build-core` + `Ninja`,
Ubuntu 24.04 (`manylinux_2_39`), macOS 26 (ARM64 MPS), Windows, CUDA 13.2 (`cu132`),
ROCm 10.2 (`rocm102-multiarch`), OIDC Trusted Publishing, and Sigstore attestations.

## Directory Layout

- `actions/` — Reusable Composite Actions keeping workflows modular and DRY:
  - `setup-cuda/` — Preinstalled toolkit detection, `jimver/cuda-toolkit` install, and cuDNN/NCCL runtime setup
  - `setup-sccache/` — Mandatory object-storage `sccache` configuration
  - `resolve-version/` — PEP 440 version resolution for release tags, RCs, and nightlies
  - `run-benchmarks/` — CPU and MPS operator/training/Stax benchmarks and regression floors
  - `publish-bench-data/` — Merge benchmark artifacts and publish single-commit `bench-data` snapshots
- `config/` — Declarative release matrices and repository taxonomy:
  - `wheel-platforms.json` — Supported Python versions and platform runners
  - `cuda-variants.json` — Active CUDA release variant (`cu132` / `13.2.2`)
  - `rocm-variants.json` — Active ROCm release variants (`rocm102`, `rocm102-multiarch` on `rocm/dev-ubuntu-24.04:10.2.0-full`)
  - `labels.yml`, `labeler.yml` — Repository labels and PR auto-labeling rules
- `ci/{linux,macos,windows}/` — Per-platform build, dependency (`uv`-accelerated), sharded prewarm, and wheel packaging scripts
- `scripts/` — Shared release helpers (`filter_published_wheels.py`, `nightly_version.py`, `prune_superseded_wheels.py`, `restore-vendored-deps.sh`, `warm_sccache.sh`)
- `workflows/` — Flat GitHub Actions entrypoints grouped by role:
  - **Core engine**: `_binary-build-test.yml`, `_prewarm-shards.yml`, `auto-retry-timeout.yml`
  - **Code & PR gates**: `pull.yml`, `trunk.yml`, `lint.yml`
  - **Release & index**: `publish.yml`, `publish-tag.yml`, `nightly.yml`, `wheel-index.yml`, `release-sign.yml`
  - **Hardware acceptance & benchmarks**: `cuda-acceptance.yml`, `mps-acceptance.yml`, `operator-benchmark.yml`, `mps-benchmark.yml`
  - **Docs & repo ops**: `docs.yml`, `readme-stats.yml`, `submodule-update.yml`, `labeler.yml`, `label-sync.yml`, `add-to-project.yml`, `project-status-sync.yml`, `milestone-guard.yml`, `stale.yml`
