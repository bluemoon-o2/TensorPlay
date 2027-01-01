Rolling preview builds of TensorPlay, published automatically from `main`.
Expect the newest capabilities — and the occasional rough edge.

## Install

Wheels cover Python 3.11–3.13. `--pre` is required to select dev builds.

### CPU (Linux x86_64 / aarch64, macOS arm64, Windows x86_64)

```bash
pip install --pre tensorplay \
  --index-url https://download.tensorplay.cn/whl/nightly/cpu/ \
  --extra-index-url https://pypi.org/simple
```

### CUDA 13.2 (Linux x86_64, Windows x86_64)

```bash
pip install --pre tensorplay \
  --index-url https://download.tensorplay.cn/whl/nightly/cu132/ \
  --extra-index-url https://pypi.org/simple
```

### ROCm 10.2 / Hygon DCU DTK 26.10 (Linux x86_64)

```bash
pip install --pre tensorplay \
  --index-url https://download.tensorplay.cn/whl/nightly/rocm102/ \
  --extra-index-url https://pypi.org/simple

pip install --pre tensorplay \
  --index-url https://download.tensorplay.cn/whl/nightly/dtk2610/ \
  --extra-index-url https://pypi.org/simple
```

### Pin a specific build

```bash
pip install --pre tensorplay==1.5.0.dev20261231+cu132 \
  --index-url https://download.tensorplay.cn/whl/nightly/cu132/ \
  --extra-index-url https://pypi.org/simple
```

## About this channel

- Runs daily at 02:30 UTC (skipped when `main` has not moved since the last nightly attempt), on pushes to the `nightly` branch, on `ciflow/nightly/*` tags, and via `workflow_dispatch`.
- Retains the newest 3 distinct calendar days per `(variant, python/platform)` group (keeping only the highest same-day `.post<N>` build); older wheels are pruned by `wheel-index`.
- Nightly wheels do not include `.sigstore.json` provenance sidecars; use stable or RC releases if you need Sigstore attestations.
- The same wheels are served from the plain indexes at `https://download.tensorplay.cn/whl/nightly/<variant>/`.
- For production work prefer the [stable releases](https://github.com/bluemoon-o2/TensorPlay/releases) or [PyPI](https://pypi.org/project/tensorplay/).
- Hit a problem? [Open a bug report](https://github.com/bluemoon-o2/TensorPlay/issues/new?template=bug-report.yml) and include the version printed by `python -c "import tensorplay; print(tensorplay.__version__)"`.
