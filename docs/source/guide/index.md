# Getting Started

This guide is the fastest path from a fresh TensorPlay install to training,
compiling, exporting, and serving real models. Each tutorial lesson is short
enough to read and run in one sitting, and every snippet is copy-paste
runnable against an installed TensorPlay.

```{toctree}
:maxdepth: 1

tensors
datasets
transforms
models
autograd
training
saveload
lumen
```

## Learning path

Follow the stages in order, or jump straight to the capability you need:

| Stage | Focus | Where to go |
| --- | --- | --- |
| **1. Zero-to-First-Success** | Install verification, tensor creation, indexing, broadcasting, datasets, and transforms | [Install & smoke test](#install-and-check-it-works) → [Tensors](tensors.md) → [Datasets & DataLoaders](datasets.md) → [Transforms](transforms.md) |
| **2. Models, Autograd & Training** | Build `nn.Module` architectures, inspect gradients, run training loops, checkpoint `.mega` weights, and probe internals | [Models](models.md) → [Autograd](autograd.md) → [Training](training.md) → [Save & Load](saveload.md) → [Interpretability with lumen](lumen.md) |
| **3. Compilation (`tp.compile` & Stax Gen-3)** | Accelerate models with PEP 523 frame evaluation, multi-subgraph graph breaks, dynamic shapes, and cooperative megakernels | {doc}`../compiler` → {doc}`../stax` → {doc}`../graph` |
| **4. Export & In-Process Serving** | Capture standalone `ExportedProgram`s, package zero-pickle `.play v2` archives, and serve compiled graphs with `GraphRuntime` | {doc}`../export` → {doc}`../serve` → {doc}`../vision` |
| **5. Multi-Accelerator & Distributed Scale** | Write device-agnostic code with `tp.accelerator`, scale across GPUs with DDP/FSDP/DTensor, or port a `PrivateUse1` backend | {doc}`../accelerator` → {doc}`../cuda` → {doc}`../distributed` → {doc}`../notes/backends` |

## Core lessons in order

1. [Tensors](tensors.md) — create, inspect, index, reshape, and run vectorized math.
2. [Datasets and DataLoaders](datasets.md) — structure datasets, samplers, collation, and batched loading.
3. [Transforms](transforms.md) — preprocess and augment inputs with `tensorplay.vision.transforms`.
4. [Models](models.md) — compose parameterized neural networks with `tensorplay.nn.Module`.
5. [Autograd](autograd.md) — track computation graphs, compute gradients, and disable tracking for inference.
6. [Training](training.md) — wire model, loss, optimizer, learning-rate schedule, and evaluation together.
7. [Save and Load](saveload.md) — persist `state_dict` weights and training checkpoints in `.mega` files.
8. [Interpretability with lumen](lumen.md) — run feature attribution, TCAV, logit lens, sparse autoencoders, and feature circuits natively.

## What TensorPlay gives you

TensorPlay is a full-stack tensor library and compiler for deep learning:

- **Tensors & device-agnostic execution** — multi-dimensional arrays carrying a
  device and dtype (`tensorplay.Tensor`), backed by a unified accelerator
  surface (`tensorplay.accelerator`) across CPU, CUDA, ROCm, MetaX, CoreX,
  MPS, Vulkan, and `PrivateUse1` plugins.
- **Explicit, readable automatic differentiation** — every differentiable op
  records into an explicit DAG so calling `loss.backward()` populates `.grad`
  tensors (`tensorplay.autograd`) with first- and higher-order derivatives.
- **Neural networks, compilation & deployment** — `tensorplay.nn.Module`,
  optimizers (`tensorplay.optim`), data utilities (`tensorplay.utils.data`),
  `tp.compile` / Stax Gen-3 (`tensorplay.compiler`, `tensorplay.stax`),
  zero-pickle `.play v2` export (`tensorplay.export`), and in-process compiled
  serving (`tensorplay.serve`).

## Install and check it works

Install the latest release or build from source — see the
[README](https://github.com/bluemoon-o2/TensorPlay/blob/main/README.md) for
platform and GPU build options. Once installed, run this smoke test:

```python
import tensorplay as tp

x = tp.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad)  # tensor([2., 4., 6.])

# Optional: check for an active accelerator without hardcoding a vendor
dev = tp.accelerator.current_accelerator(check_available=True)
print("active accelerator:", dev)  # e.g. device(type='cuda') or None on CPU-only builds
```

If `x.grad` prints `tensor([2., 4., 6.])`, your installation is working.

## Where to go next

- **API Reference** — start at {doc}`../tensorplay` for the core tensor API,
  {doc}`../nn` for layers and losses, {doc}`../optim` for optimizers,
  {doc}`../compiler` for `tp.compile`, and {doc}`../serve` for `GraphRuntime`.
- **Developer Notes** — read {doc}`../notes/index` for architectural deep dives
  into autograd mechanics, broadcasting rules, numerical accuracy,
  reproducibility, `.mega` serialization, and extending TensorPlay.
