# TensorPlay CI/CD Architecture

Next-generation, zero-legacy CI built on `pyproject.toml` + `scikit-build-core` + `Ninja`,
Ubuntu 24.04 (`manylinux_2_39`), macOS 26 (ARM64 MPS), Windows, CUDA 13.2 (`cu132`),
ROCm 10.2 (`rocm102`), Hygon DCU DTK 26.10 (`dtk2610`), MetaX MACA 3.10.3 (`maca310`), OIDC Trusted Publishing, and Sigstore attestations.

## Directory Layout

- `actions/` — Reusable Composite Actions keeping workflows modular and DRY:
  - `setup-cuda/` — Preinstalled toolkit detection, `jimver/cuda-toolkit` install, and cuDNN/NCCL runtime setup
  - `setup-dcu/` — DTK 26.10 tarball download, checksum verification, caching, and runtime library preload setup
  - `setup-maca/` — MetaX MXMACA 3.10.3 APT fallback action (no auth, no Actions Cache footprint) and runtime library setup
  - `setup-ccache/` — Mandatory object-storage `ccache` + `ccache-storage-s3` configuration
  - `resolve-version/` — PEP 440 version resolution for release tags, RCs, and nightlies
  - `run-benchmarks/` — CPU (`x86_64` / `arm64`), Apple MPS (operator + optional Next-Gen E2E), and CUDA operator/Layer-0 benchmarks, self-tests, and two-run regression floors
  - `publish-bench-data/` — Merge benchmark artifacts into multi-arch `bench-data` snapshots with atomic compare-and-swap (`--force-with-lease`) retry
- `config/` — Declarative release matrices and repository taxonomy:
  - `wheel-platforms.json` — Supported Python versions and platform runners
  - `cuda-variants.json` — Active CUDA release variant (`cu132` / `13.2.2`)
  - `rocm-variants.json` — Active ROCm release variant (`rocm102` on `rocm/dev-ubuntu-24.04:10.2.0-full`, multi-arch)
  - `dcu-variants.json` — Active Hygon DCU release variant (`dtk2610` / DTK `26.10`, `gfx928;gfx936;gfx938`)
  - `maca-variants.json` — Active MetaX MACA release variant (`maca310` on `ghcr.io/ohtensorplay/tensorplay-maca:3.10.3.5`, `xcore1000` covering C500/C550 `x86_64`)
  - `labels.yml`, `labeler.yml` — Repository labels and PR auto-labeling rules
- `ci/{linux,macos,windows}/` — Per-platform build, dependency (`uv`-accelerated), sharded prewarm, and wheel packaging scripts
- `scripts/` — Shared release helpers (`filter_published_wheels.py`, `nightly_version.py`, `prune_superseded_wheels.py`, `restore-vendored-deps.sh`, `warm_ccache.sh`)
- `workflows/` — Flat GitHub Actions entrypoints grouped by role:
  - **Core engine**: `_binary-build-test.yml`, `_prewarm-shards.yml`, `auto-retry-timeout.yml`
  - **Code & PR gates**: `pull.yml`, `trunk.yml`, `lint.yml`
  - **Release & index**: `publish.yml`, `publish-tag.yml`, `nightly.yml`, `wheel-index.yml`, `release-sign.yml`
  - **Hardware acceptance & benchmarks**: `cuda-acceptance.yml`, `mps-acceptance.yml`, `operator-benchmark.yml`, `mps-benchmark.yml`, `cuda-benchmark.yml`
  - **Docs & repo ops**: `docs.yml`, `readme-stats.yml`, `submodule-update.yml`, `labeler.yml`, `label-sync.yml`, `add-to-project.yml`, `project-status-sync.yml`, `milestone-guard.yml`, `stale.yml`
