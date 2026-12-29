# TensorPlay docs

This directory hosts the Sphinx documentation system and ecosystem architecture guides:

- [`ecosystem.md`](./ecosystem.md) / [`ecosystem.zh.md`](./ecosystem.zh.md) — 4-layer acyclic Mega ecosystem overview
- [`architecture-nextgen.zh.md`](./architecture-nextgen.zh.md) — Next-Gen 3-Mega-repo engineering architecture handbook (Layer 0 contracts, execution-physics split, multi-chip $O(M)$ onboarding, CI gates)
- [`industry-benchmark-and-roadmap.zh.md`](./industry-benchmark-and-roadmap.zh.md) — 2025–2026 global industry benchmark, 7-gap audit, local-closed capabilities, and hardware/cluster-deferred roadmap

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
