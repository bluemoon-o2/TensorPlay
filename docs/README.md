# TensorPlay docs

This directory hosts the Sphinx documentation system and ecosystem overview:

- [`ecosystem.md`](./ecosystem.md) / [`ecosystem.zh.md`](./ecosystem.zh.md) — 4-layer acyclic Mega ecosystem overview (3 Mega product repos + 12 backends)

```
docs/
├── Makefile            # sphinx-build driver (SPHINXPROJ=TensorPlay)
├── requirements.txt    # doc toolchain
└── source/
    ├── conf.py         # Sphinx configuration
    ├── index.md        # master toctree
    └── *.md            # one reference page per module
```

## Build

```bash
cd docs
pip install -r requirements.txt
make html
# output: docs/build/html/index.html
```
