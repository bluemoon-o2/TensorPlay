<h1 align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bluemoon-o2/TensorPlay/main/docs/images/tensorplay-lockup-dark.png">
        <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/bluemoon-o2/TensorPlay/main/docs/images/tensorplay-lockup.png">
        <img src="https://raw.githubusercontent.com/bluemoon-o2/TensorPlay/main/docs/images/tensorplay-lockup.png" alt="TensorPlay" width="600">
    </picture>
</h1>

<div align="center">
<h3><samp>Travel light. Reach the frontier.</samp></h3>
<p><samp>Open full-stack AI infrastructure — core compute, lock-free autograd, Gen-3 whole-program compiler, cloud-to-edge deployment, and KV serving — unified across multiple hardware families.</samp></p>

<p>
    <a href="https://www.tensorplay.cn/"><strong>Website</strong></a> ·
    <a href="https://www.tensorplay.cn/docs/"><strong>Docs</strong></a> ·
    <a href="#installation"><strong>Install</strong></a> ·
    <a href="#quick-start"><strong>Quick Start</strong></a> ·
    <a href="#benchmarks"><strong>Benchmarks</strong></a> ·
    <a href="https://mega.tensorplay.cn/"><strong>MegaHub</strong></a> ·
    <a href="./README.zh.md"><strong>中文</strong></a>
</p>

<p>
    <a href="https://download.tensorplay.cn/project/tensorplay/"><img src="https://badge.tensorplay.cn/v1/badge/tensorplay/version.svg?v=2" alt="TensorPlay version"></a>
    <a href="https://download.tensorplay.cn/status/"><img src="https://badge.tensorplay.cn/v1/badge/tensorplay/status.svg?v=2" alt="Service status"></a>
    <a href="#installation"><img src="https://badge.tensorplay.cn/v1/badge/tensorplay/python.svg?v=2" alt="Python versions"></a>
    <a href="./LICENSE"><img src="https://badge.tensorplay.cn/v1/badge/tensorplay/license.svg?v=2" alt="License"></a>
    <a href="https://download.tensorplay.cn/project/tensorplay/stats/"><img src="https://badge.tensorplay.cn/v1/badge/tensorplay/downloads.svg?v=2" alt="Weekly downloads"></a>
    <a href="https://github.com/bluemoon-o2/TensorPlay/actions/workflows/lint.yml"><img src="https://img.shields.io/github/actions/workflow/status/bluemoon-o2/TensorPlay/lint.yml?style=flat-square&label=lint&color=23347A&labelColor=11B5D1&logo=githubactions&logoColor=white" alt="Lint"></a>
    <!-- tp-stats:tests-badge:begin -->
    <a href="https://github.com/bluemoon-o2/TensorPlay/actions/workflows/trunk.yml">
        <img src="https://img.shields.io/badge/tests-19300%20defined-23347A?style=flat-square&labelColor=11B5D1&logo=pytest&logoColor=white" alt="Tests">
    </a>
    <!-- tp-stats:tests-badge:end -->
    <a href="https://github.com/bluemoon-o2/TensorPlay/stargazers"><img src="https://img.shields.io/github/stars/bluemoon-o2/TensorPlay?style=flat-square&color=23347A&labelColor=11B5D1&logo=github&logoColor=white" alt="GitHub Stars"></a>
    <a href="https://discord.gg/u6T5e2kGJm"><img src="https://img.shields.io/discord/1467167983616000062?style=flat-square&color=23347A&labelColor=11B5D1&label=Discord&logo=discord&logoColor=white" alt="Discord"></a>
    <a href="https://deepwiki.com/bluemoon-o2/TensorPlay"><img src="https://img.shields.io/badge/DeepWiki-ask-23347A?style=flat-square&labelColor=11B5D1" alt="Ask DeepWiki"></a>
</p>

<p>
    <img src="https://img.shields.io/badge/Win%20%7C%20Linux%20%7C%20macOS-23347A?style=flat-square&label=OS&labelColor=11B5D1" alt="OS">
    <img src="https://img.shields.io/badge/CPU-available-11B5D1?style=flat-square&labelColor=23347A" alt="CPU">
    <img src="https://img.shields.io/badge/CUDA-13.2-23347A?style=flat-square&labelColor=11B5D1&logo=nvidia&logoColor=white" alt="NVIDIA CUDA">
    <img src="https://img.shields.io/badge/ROCm-10.2-23347A?style=flat-square&labelColor=11B5D1&logo=amd&logoColor=white" alt="AMD ROCm">
    <a href="./docs/metax.md"><img src="https://img.shields.io/badge/MetaX-C550%20%7C%20C500-23347A?style=flat-square&labelColor=11B5D1" alt="MetaX"></a>
    <a href="./docs/corex.md"><img src="https://img.shields.io/badge/CoreX-Iluvatar-23347A?style=flat-square&labelColor=11B5D1" alt="Iluvatar CoreX"></a>
    <a href="./docs/dcu.md"><img src="https://img.shields.io/badge/Hygon%20DCU-BW1000%20%7C%20gfx936-23347A?style=flat-square&labelColor=11B5D1" alt="Hygon DCU"></a>
    <img src="https://img.shields.io/badge/Vulkan-1.0-23347A?style=flat-square&labelColor=11B5D1&logo=vulkan&logoColor=white" alt="Vulkan">
    <img src="https://img.shields.io/badge/MPS-Metal-23347A?style=flat-square&labelColor=11B5D1&logo=apple&logoColor=white" alt="Apple MPS">
    <img src="https://img.shields.io/badge/MLU-Cambricon-23347A?style=flat-square&labelColor=11B5D1" alt="Cambricon MLU">
    <img src="https://img.shields.io/badge/NPU-Ascend-23347A?style=flat-square&labelColor=11B5D1" alt="Ascend NPU">
    <img src="https://img.shields.io/badge/MUSA-Moore%20Threads-23347A?style=flat-square&labelColor=11B5D1" alt="Moore Threads MUSA">
    <img src="https://img.shields.io/badge/GCU-Enflame-23347A?style=flat-square&labelColor=11B5D1" alt="Enflame GCU">
</p>
</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/tp-fullstack-en-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/tp-fullstack-en-light.png">
    <img src="./docs/images/architecture/tp-fullstack-en-light.png" alt="TensorPlay Full-Stack Architecture" width="100%">
  </picture>
</p>

<details align="center">
  <summary><strong>Watch the TensorPlay launch film</strong></summary>
  <br>
  <video src="https://github.com/user-attachments/assets/e4ba112d-62a3-4639-aa7f-2e2b050a9b4d" controls preload="metadata" width="100%" style="max-width: 960px; display: block; margin: 0 auto; border-radius: 8px;"></video>
  <p><sub><a href="https://www.bilibili.com/video/BV1JcaD64E8H">Watch the full film on Bilibili</a></sub></p>
</details>

---

## Why TensorPlay

TensorPlay combines a C++20 tensor core (`P10`), lock-free autograd (`TPX`), a whole-program multi-DSL compiler (`Stax Gen-3`), zero-Python `.play v2` edge binaries, and built-in VMM KV caching in one open codebase across multiple hardware families.

| Dimension | TensorPlay | Conventional Stacks |
| --- | --- | --- |
| **Core & ABI** | C++20 `P10` engine, 128-bit lock-free dispatcher, versioned **C11/C++17 Stable ABI v1.0**, unified **`VMMPhysicalChunkPool`** + Tier-1 zero-copy virtual defrag, native C++ **`ProcessGroupHetero`** (RDMA/UCX) | Tightly coupled C++ internals; out-of-tree plugins break across releases |
| **Autograd (`TPX`)** | Explicit DAG, lock-free single-producer / parallel backward, instant activation release, **Compiled Autograd**, **302-op nested Forward AD** | Implicit tape & lock contention; higher small-graph overhead |
| **Frontend & IR** | Native C++20 `GraphCore` IR, PEP 523 `eval_frame`, `PyDict_Watch` **34 ns** guards, zero-frame dispatch, cross-break Autograd | Pure-Python graph tracing, slower cold compile & guard evaluation |
| **Compiler (`Stax Gen-3`)** | **45-target** registry (incl. Intel NPU `3720`/`4000`/`5000`), fork-free multi-DSL (Triton / TileLang / CuTeDSL / TLE / Edge C++20), **persistent megakernels**, device-initiated **`device_comm`** (`GEMM+put+signal`), white-box `StageCheckpoint`, 3-tier SASS/HPCC LLIR static analysis | Single-DSL lowering and opaque compilation pipelines |
| **Cloud → Edge** | Native Layer 0 sharded-norm decode GEMV & single-launch persistent megakernels (Dense, 14-op GQA, Paged-KV W4A16, Sparse MoE) + **zero-Python C11 `.play v2`** (`AVX2` / `AVX-VNNI` / `NEON` / `RVV Q4_0` + pluggable NPU delegates, built-in **Intel NPU Level Zero**) | Separate server and edge export runtimes |
| **KV Serving & Hardware** | Built-in `VMMPagedCache` / `VMMPrefixCache` + non-CUDA `SlabPagedCache` (`create_paged_cache`), unified `tp.accelerator.Graph()`, 13 canonical `tensorplay.ops.mega` primitives; **Multiple backends** | External KV managers; single-vendor optimization focus |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/tp-pipeline-en-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/tp-pipeline-en-light.png">
    <img src="./docs/images/architecture/tp-pipeline-en-light.png" alt="TensorPlay Dual-Path Compilation and Execution Pipeline" width="100%">
  </picture>
</p>

## Installation

```bash
# CPU (PyPI) — macOS arm64 wheels ship Apple MPS enabled by default
pip install tensorplay --upgrade

# NVIDIA CUDA 13.2 (cu132) — Linux & Windows x86_64
pip install tensorplay \
  --index-url https://download.tensorplay.cn/whl/cu132/ \
  --extra-index-url https://pypi.org/simple

# AMD ROCm 10.2 (rocm102: gfx90a / gfx942 / gfx950 / gfx1100 / gfx1201)
pip install tensorplay \
  --index-url https://download.tensorplay.cn/whl/rocm102/ \
  --extra-index-url https://pypi.org/simple

# Out-of-tree accelerator plugins (PrivateUse1)
pip install tensorplay-mlu    # Cambricon MLU
pip install tensorplay-npu    # Huawei Ascend NPU
pip install tensorplay-musa   # Moore Threads MUSA
pip install tensorplay-gcu    # Enflame GCU
```

> [!NOTE]
> Prebuilt wheels cover **Python 3.11–3.13**; Python **3.14–3.15** build from source. The `cu132` wheels carry compressed native SASS for SM `7.5`, `8.0`, `8.6`, `9.0`, `10.0`, and `12.0` (nightly also embeds `12.0` PTX). Active wheel matrices live in [`.github/config/cuda-variants.json`](.github/config/cuda-variants.json), [`.github/config/rocm-variants.json`](.github/config/rocm-variants.json), and [`.github/config/dcu-variants.json`](.github/config/dcu-variants.json).

<details>
<summary><strong>Nightly (preview) builds</strong></summary>

Rolling daily builds (`X.Y.0.dev<UTC date>+cu132` / `+cpu` / `+rocm102`); only the latest day per variant is kept.

```bash
pip install --pre tensorplay --index-url https://download.tensorplay.cn/whl/nightly/cu132/ --extra-index-url https://pypi.org/simple
pip install --pre tensorplay --index-url https://download.tensorplay.cn/whl/nightly/cpu/ --extra-index-url https://pypi.org/simple
pip install --pre tensorplay --index-url https://download.tensorplay.cn/whl/nightly/rocm102/ --extra-index-url https://pypi.org/simple
```

</details>

<details>
<summary><strong>Build from source</strong></summary>

Prerequisites: Python `>=3.11,<3.16`, CMake `>=3.18,<4.0`, C++20 compiler (GCC/Clang/MSVC 2022), optional CUDA 13.2 / ROCm 10.2 / Metal toolchain.

```bash
git clone https://github.com/bluemoon-o2/TensorPlay.git
cd TensorPlay
git submodule update --init --recursive
pip install -r requirements-build.txt
pip install -e . --no-build-isolation   # incremental editable build
# or: python -m build --wheel
```

Environment variables control CMake directly — no `-D` flags needed:

| Variable | Default | Description |
| --- | --- | --- |
| `USE_CUDA` / `USE_ROCM` | auto / `OFF` | GPU backend (mutually exclusive with `USE_METAX` / `USE_COREX` / `USE_DCU`) |
| `USE_METAX` / `USE_COREX` / `USE_DCU` | `OFF` | MetaX HPCC/MACA ([guide](docs/metax.md)) / Iluvatar CoreX ([guide](docs/corex.md)) / Hygon DCU DTK-HIP ([guide](docs/dcu.md)) |
| `USE_VULKAN` / `USE_MPS` | auto | Vulkan 1.0+ / Apple Metal Performance Shaders (default on macOS) |
| `USE_BLAS` / `USE_ONEDNN` | `ON` | Host math libraries |
| `TP_CUDA_ARCH_LIST` / `CMAKE_CUDA_ARCHITECTURES` | native | Override target GPU architectures (e.g. `"8.6;12.0"`) |
| `MAX_JOBS` / `DEBUG` / `BUILD_TESTS` | auto / unset / `OFF` | Parallelism, `-O0 -g`, C++ tests |

Quick verification: `python -c "import tensorplay as tp; print(tp.__version__, tp.cuda.is_available(), tp.mps.is_available(), tp.is_vulkan_available())"`

</details>

## Quick Start

### 1. Explicit-DAG Autograd (`TPX`)

```python
import tensorplay as tp

x = tp.Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = tp.Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
loss = (x.matmul(y) + tp.ones_like(x)).sum()
loss.backward()
print(x.grad)  # [[11., 15.], [11., 15.]]
```

### 2. Whole-Program Compilation (`Stax Gen-3`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/stax/stax-gen3-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/stax/stax-gen3-architecture-light.svg">
    <img src="docs/images/stax/stax-gen3-architecture-light.svg" alt="TensorPlay Stax Gen-3 Architecture: Cloud GPUs to Zero-Python Edge" width="960">
  </picture>
</p>

`tp.compile` and `tp.compiler.eval_frame` combine C++20 `GraphCore` IR, PEP 523 frame evaluation, `PyDict_Watch` 34 ns guards, graph breaks with cross-break Autograd, CUDA Graph Trees, dynamic native CUDA C++ wrappers, and single-launch **persistent cooperative megakernels** verified deadlock-free via post-compile `n_regs`/`shared` residency admission:

```python
import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax.checkpoint import CheckpointSession

# CUDA Graph Trees (`reduce-overhead`) or max-autotune fused GEMM + epilogue
fast_train = tp.compile(model, mode="reduce-overhead")
fast_mlp = tp.compile(lambda x, w, b: F.silu(tp.mm(x, w) + b), mode="max-autotune")

# Native PEP 523 frame eval (unwrapped function, ~0.71 us dispatch)
@tp.compiler.eval_frame(backend="stax")
def fast_block(x):
    return (x * 2.0 + 1.0).relu()

# Automatic persistent megakernel elevation + white-box stage checkpointing
fast_decode = tp.compile(
    decoder_layer, backend="stax",
    options={"stax.megakernel": True, "stax.cudagraphs": True},
)
with CheckpointSession(region_name="decode_layer", dump_dir="./ckpt") as sess:
    out = fast_decode(x, *weights)
print(sess.checkpoints["scheduled"].selections)
```

```bash
# 3-tier static analysis (Schedule / TTGIR / SASS & MetaX HPCC LLIR)
python3 -m tensorplay.compiler.backends.stax.analyze ./triton_cache --target auto

# Verify a cloud+edge fat .play v2 archive (CRC32 + zero-copy mmap + C11 ABI)
python3 -m tensorplay.export.play verify model_fat.play

# Autonomous optimization gates (redline + 8-target generalization)
python3 -m tools.tp_opt gate-generalization
```

Full compiler & IR guide: [**docs/source/stax.md**](docs/source/stax.md) · [**docs/source/compiler.md**](docs/source/compiler.md) · [**docs/source/autograd.md**](docs/source/autograd.md).

### 3. Modern LLM Block, Serving & Parallelism

```python
import tensorplay as tp
from tensorplay import nn
from tensorplay.nn.cache import DynamicCache  # or VMMPagedCache / VMMPrefixCache
from tensorplay.nn.generation import generate

class TinyLM(nn.Module):
    def __init__(self, vocab=256, dim=128, layers=4, heads=8, kv_heads=2):
        super().__init__()
        self.vocab_size = vocab
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([
            nn.TransformerBlock(dim, nn.GroupedQueryAttention(dim, heads, num_kv_heads=kv_heads, qk_norm=True, layer_idx=i))
            for i in range(layers)
        ])
        self.norm, self.lm_head = nn.RMSNorm(dim), nn.Linear(dim, vocab, bias=False)

    def forward(self, ids, position_ids=None, past_key_values=None):
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, position_ids=position_ids, past_key_values=past_key_values)
        return self.lm_head(self.norm(x))

    def create_empty_cache(self):
        return DynamicCache()

model = TinyLM()
out = generate(model, (tp.arange(8) % model.vocab_size).unsqueeze(0), max_new_tokens=16, top_k=50)
```

Composable mixers (`MultiheadLatentAttention`, `GatedDeltaNet`, `KimiDeltaAttention`, `CompressedSparseAttention`, `flex_attention`) and swappable KV caches (`StaticCache`, `SlidingWindowCache`, `PagedCache`, **`SlabPagedCache`**, `QuantizedCache`, `LinearStateCache`, **`VMMPagedCache`**, **`VMMPrefixCache`**) plug into the same `TransformerBlock` (with `create_paged_cache(..., prefer_vmm=True)` selecting VMM or portable slab automatically across accelerators).

For multi-GPU training (`tprun --nproc-per-node=...`), every parallel axis works directly on plain `nn.Module`: **`DistributedDataParallel`**, **`fully_shard` (FSDP2 / HSDP + DCP)**, **`apply_tensor_parallel`** (`Column`/`Row`/`QKV`/sequence-parallel/vocab-parallel), **`context_parallel_attention` / `RingAttention` / Ulysses CP**, **`ZeroRedundancyOptimizer`**, and **`pipeline()` (`Schedule1F1B` / `ZeroBubble` / `ScheduleDualPipeV`)**. See [**docs/source/distributed.md**](docs/source/distributed.md) and [tutorials](https://www.tensorplay.cn/guide/tutorials).

## Supported Backends

| Backend | Hardware & Runtime | Enable / Package | Check |
| --- | --- | --- | --- |
| <img src="docs/images/backends/cpu.svg" height="16" alt="CPU">&nbsp;**CPU** | x86_64 / aarch64 — SIMD, BLAS, oneDNN, MKL | built in | `tp.cpu.is_available()` |
| <img src="docs/images/backends/nvidia.svg" height="16" alt="NVIDIA">&nbsp;**CUDA** | NVIDIA GPUs — CUDA 13.2, cuBLASLt, CuTe FlashAttn | `USE_CUDA=ON` / `cu132` wheel | `tp.cuda.is_available()` |
| <img src="docs/images/backends/amd.svg" height="16" alt="AMD">&nbsp;**ROCm / HIP** | AMD GPUs — ROCm 10.2, MIOpen | `USE_ROCM=ON` / `rocm102` | build flag / wheel |
| <img src="docs/images/backends/metax.png" height="16" alt="MetaX">&nbsp;[**MetaX**](docs/metax.md) | C550 / C500 (曦云) — HPCC, MACA | `USE_METAX=ON` | `tp.cuda.is_available()` |
| <img src="docs/images/backends/iluvatar.png" height="16" alt="Iluvatar">&nbsp;[**Iluvatar CoreX**](docs/corex.md) | 天垓 / 智铠 — CoreX SDK | `USE_COREX=ON` | build flag |
| <img src="docs/images/backends/hygon.png" height="16" alt="Hygon DCU">&nbsp;[**Hygon DCU**](docs/dcu.md) | BW1000 / K100-AI — DTK 26.04, MIOpen, RCCL | `USE_DCU=ON` | `tp.dcu.is_available()` |
| <img src="docs/images/backends/vulkan.svg" height="16" alt="Vulkan">&nbsp;**Vulkan** | Any Vulkan 1.0+ GPU | `USE_VULKAN=ON` | `tp.is_vulkan_available()` |
| <img src="docs/images/backends/apple-mps.svg" height="16" alt="Apple">&nbsp;**MPS** | Apple Silicon / Metal GPUs | `USE_MPS=ON` (default on macOS) | `tp.mps.is_available()` |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/backends/cambricon-mlu-dark.png"><img src="docs/images/backends/cambricon-mlu.png" height="16" alt="Cambricon"></picture>&nbsp;**Cambricon MLU** | CNRT / CNNL, host fallback | [`tensorplay-mlu`](https://github.com/ohtensorplay/tensorplay-mlu) | `device="mlu"` |
| <img src="docs/images/backends/ascend.svg" height="16" alt="Ascend">&nbsp;**Ascend NPU** | Huawei CANN, host fallback | [`tensorplay-npu`](https://github.com/ohtensorplay/tensorplay-npu) | `device="npu"` |
| <img src="docs/images/backends/musa.png" height="16" alt="MUSA">&nbsp;**Moore Threads MUSA** | MUSA SDK, muBLAS / muDNN / MCCL | [`tensorplay-musa`](https://github.com/ohtensorplay/tensorplay-musa) | `tp.musa.is_available()` |
| <img src="docs/images/backends/enflame.png" height="16" alt="Enflame">&nbsp;**Enflame GCU** | TopsRider SDK, ECCL, host fallback | [`tensorplay-gcu`](https://github.com/ohtensorplay/tensorplay-gcu) | `tp.gcu.is_available()` |

In-tree GPU backends (`USE_CUDA`, `USE_ROCM`, `USE_METAX`, `USE_COREX`, `USE_DCU`) are mutually exclusive per build. Out-of-tree plugins link against the versioned C11 Stable ABI over the `PrivateUse1` slot — see [adding a device backend](docs/source/notes/backends.md).

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/tp-benchmarks-en-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/tp-benchmarks-en-light.png">
    <img src="./docs/images/architecture/tp-benchmarks-en-light.png" alt="TensorPlay Verified Efficiency Gains" width="100%">
  </picture>
</p>

Every benchmark in [`benchmark/`](benchmark/) runs both runtimes from identical initial weights, deterministic data order, and matched batch/optimizer settings. **Strict correctness gate:** logits and gradients must match within `allclose` / BF16 ULP tolerance and Top-1 predictions must match before any timing is reported. Every script supports `--json-out` for reproducible reports.

### Compiler, Serving & Runtime (RTX 3090, vs Reference 2.13.0+cu130)

| Workload (BF16 unless noted) | TensorPlay | Reference 2.13.0+cu130 | Result |
| --- | ---: | ---: | --- |
| **4L Llama + LMHead + CE — Peak VRAM (`B=4, S=512, V=32k`)** | **609.2 MiB** | 644.9 MiB | **-35.7 MiB (-5.5%)** |
| **4L Llama + LMHead + CE (`default` / `reduce-overhead`)** | **18.52 / 17.16 ms** | 18.87 / 18.31 ms | **1.02× / 1.07× faster** |
| **4L Llama + LMHead + CE Cold Compile (first step)** | **5.46 s** | 6.06 s | **1.11× faster** |
| **1L Llama Block `B=8` (`default` / `reduce-overhead`)** | **5.69 / 5.52 ms** | 5.85 / 5.92 ms | **1.03× / 1.07× faster** |
| **LLM CrossEntropy `4096×32000` (`default` fwd+bwd)** | **1.31 ms** | 1.44 ms | **1.09× faster** |
| **ViT/BERT Block `B=8` / ResNet-50 Bottleneck `B=32`** | **1.84 / 0.88 ms** | 1.98 / 1.14 ms | **1.07× / 1.29× faster** |
| **EfficientNet-B0 Training (`reduce-overhead`, FP32)** | **4.17 ms** | 15.26 ms | **3.66× faster** |
| **2L Residual GELU MLP (`max-autotune`, 2 fused kernels)** | **2.27 ms** | 2.36 ms | **1.04× faster** |
| **CUDA C++ Wrapper — 10L Chain (`stax.cuda_codegen`, FP32)** | **0.131 ms** | 0.146 ms | **1.12× faster** |
| **CUDA C++ Wrapper — Dynamic 4L MLP (`B=16/64/128`)** | **0.058 ms** | 0.061 ms | **1.05× faster** |
| **VMM Prefix-Cached 4L Llama Serving (`B=16, P=4096`)** | **71.8 ms / 24 MiB** | 186.7 ms / 264 MiB | **2.60× faster, 11.0× less KV VRAM** |
| **Unbacked SymInt MoE Training (`4096×512`, 8 experts)** | **3.29 ms** | 4.95 ms (eager) | **1.50× faster** |
| **Autograd DAG Backward (CPU 200× chain / CUDA 30× diamond)** | **0.38 / 0.47 ms** | 1.28 / 0.81 ms | **3.39× / 1.73× faster** |
| **GraphCore IR (`SubgraphMatcher` / `ShapeEnv` / `build+DCE+lint`)** | **0.078 / 0.145 / 3.72 ms** | 1.532 / 0.556 / 8.33 ms | **19.76× / 3.85× / 2.24× faster** |
| **Guard Evaluation (`GuardEvaluator` + `PyDict_Watch`)** | **0.034 us** | 0.185 us | **5.43× faster** |
| **PEP 523 `eval_frame` / `CompiledFrameDispatcher` Dispatch** | **0.715 / 1.255 us** | 7.710 / 9.090 us | **10.79× / 7.24× faster** |
| **Cold Compile Latency (single graph / 2-subgraph Graph Break)** | **0.956 / 1.378 ms** | 19.698 / 43.311 ms | **20.61× / 31.44× faster** |
| **2-Subgraph Graph Break CUDA Inference / Train fwd+bwd** | **0.032 / 0.223 ms** | 0.040 / 0.517 ms | **1.25× / 2.31× faster** |

Reproduce: [`bench_nextgen_proof.py`](benchmark/bench_nextgen_proof.py) · [`bench_graph_vs_fx.py`](benchmark/bench_graph_vs_fx.py) · [`bench_compile_vs_inductor.py`](benchmark/bench_compile_vs_inductor.py) · [`bench_ao_nextgen.py`](benchmark/bench_ao_nextgen.py) · Full logs & methodology: [`benchmark/README.md`](benchmark/README.md).

### Stax Gen-3 Cloud-to-Edge Real Silicon (RTX 3090 · MetaX C550 · ARM64 NEON)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/stax/stax-gen3-benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/stax/stax-gen3-benchmarks-light.svg">
    <img src="docs/images/stax/stax-gen3-benchmarks-light.svg" alt="Stax Gen-3 Measured Speedups on RTX 3090, MetaX C550, and ARM64 NEON" width="960">
  </picture>
</p>

| Real-Silicon Workload | Hardware | Measured | Verification / Gain |
| --- | --- | ---: | --- |
| **28L `Qwen3-0.6B` Decode — Stax Mega 1L×28 BF16** (`pos=255`) | MetaX C550 (64-lane) | **4.721 ms · 211.8 tok/s** (28 vs 392 launches) | **10.84× vs eager** · `spills=0`, `ld128=13`, `rel_err=3.38e-3` |
| **28L `Qwen3-0.6B` Decode — Stax Paged-KV W4A16** (`pos=255`) | MetaX C550 (64-lane) | **5.116 ms · 195.5 tok/s** (28 launches) | **10.01× vs eager** · `spills=0`, `ld128=9`, `rel_err=3.29e-3` |
| **28L `Qwen3-0.6B` Decode — Stax Mega 4L×7 BF16** (`pos=255`) | MetaX C550 (64-lane) | **6.797 ms · 147.1 tok/s** (7 launches) | **7.53× vs eager** · 3 waves/SM auto-admitted |
| **28L `Qwen3-0.6B` Decode — Stax Paged-KV W4A16** (`pos=255`) | NVIDIA RTX 3090 (SM86) | **1.313 ms · 761.6 tok/s** | **9.56× vs eager** · `18.67 MB/bucket` shared arena |
| **16L `Llama-3.2-1B` + LM Head — Native `p10` Sharded Decode** (`seq=256`, BF16) | NVIDIA RTX 3090 (SM86) | **3.240 ms · 308.7 tok/s · 765.5 GB/s** | **+20% vs Eager+Graph** · zero Triton JIT · LM Head **93.6%** HBM peak (`876.5 GB/s`) |
| **Vectorized Layer 0 CUDA (`RMSNorm` / `SwiGLU` / Infer `F.cross_entropy`)** | NVIDIA RTX 3090 (SM86) | **771 / 829 / 799–843 GB/s** | **~100% of `clone()`** · `SwiGLU` **1.66×** · `CE` **1.83×–1.99×** |
| **Stax `device_comm` Fused `GEMM+put+signal`** (FP16/BF16) | NVIDIA RTX 3090 (SM86) | L2-swizzled Tensor Core + CUDA IPC | **1.07×–1.10×** vs unfused `mm+copy+signal` |
| **`MiniCPM5-15B-A2.5B` Sparse MoE (`160E/Top16 + Shared`)** | MetaX C550 (64-lane) | **188.8 us BF16 / 178.4 us W4A16** (1 launch) | **23.27× / 24.63× vs eager** · `spills=0`, `rel_err=3.55e-3` |
| **`Qwen3-0.6B` L0 Batched `B=8` TC Decode MLP** | MetaX C550 (64-lane) | **78.2 us · 241.3 GB/s** (1 launch) | **5.29× vs eager** (`B=1`: **3.87×–4.10×**) |
| **Prefill `fused_swiglu_gemm` (`Qwen3-0.6B/1.7B/4B`)** | NVIDIA RTX 3090 (SM86) | Coalesced `[BLOCK_N, BLOCK_K]` + `tl.trans` | **1.05×–1.27×** vs cuBLASLt + Triton `silu_and_mul` |
| **Live Multi-DSL (`TileLang` + `CuTeDSL` DLPack)** | RTX 3090 & MetaX C550 | `TileLang 0.1.15` (CUDA) / `0.1.9+hpcc` (C550) | Native execution (`rel_err <= 6.45e-3`) |
| **`Qwen3-0.6B` L0 Edge `Q4_0` + Zero-Python `.play v2`** | ARM64 NEON (`aarch64`) | **0.367 ms** (vs `0.672 ms` FP32) · **5.62 MB** | **1.83× faster · 6.40× smaller · `zero_copy_mmap=1` · `0.00e+00` diff** |
| **Zero-Python `.play v2` NPU Delegate (`HeavyResStage` / `FFNBlock`)** | Intel Arrow Lake NPU (`npu3720`, Level Zero) | **2.578 ms / 0.853 ms** (vs `13.840 / 2.080 ms` CPU) | **5.37× / 2.44× vs 20-core CPU · zero OpenVINO runtime · `zero_copy_mmap=1`** |

### Full-Stack MetaX C550 (HPCC 3.8.2.5, 64 GB HBM2e, BF16)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/metax/metax-c550-qwen3-06b-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/metax/metax-c550-qwen3-06b-light.svg">
    <img src="docs/images/metax/metax-c550-qwen3-06b-light.svg" alt="Qwen3-0.6B End-to-End Serving on MetaX C550: MegaInfer vs vLLM-Mars" width="880">
  </picture>
</p>

| Full-Stack Workload (1× MetaX C550 unless noted) | TensorPlay + Mega Stack | Reference (`vllm-mars` / Vendor) | Result |
| --- | ---: | ---: | --- |
| **`MegaInfer` Qwen3-0.6B Cold Start** | **11.50 s** | 158.21 s (`vllm 0.28.0`) | **13.76× faster** |
| **`MegaInfer` Qwen3-0.6B Prefill (`B=4×2048` / `8×2048`)** | **85,580 / 85,003 tok/s** | 67,622 / 78,406 tok/s | **+26.6% / +8.4% faster** |
| **`MegaInfer` Qwen3-0.6B Decode (`B=1` / `128` / `256` E2E)** | **394 / 10,283 / 11,144 tok/s** | 266 / 7,968 / 9,631 tok/s | **+48.0% / +29.1% / +15.7% (11/11 sweep)** |
| **`MegaInfer` Qwen3-8B `B=1` Decode / `B=8×2048` Prefill** | **86.1 tok/s (1,413.7 GB/s) / 215.2 TF** | 76.7 tok/s / 14.58k tok/s | **94.2% HBM2e peak (+12.3%) · 79.7% compute peak** |
| **`megaTrain` Qwen3-4B Full / Qwen3-8B LoRA (`16K` BF16)** | **3,742 tok/s (115.6 TF) / 2,787 tok/s (132.3 TF)** | — | **-10.6 GB VRAM via fused CE + GQA `with_lse`** |
| **FP8 BlockWise `_scaled_mm` / SDPA / 2× MarsLink HCCL** | **193.9 TF / 2.26× SDPA / 43.91 GB/s** | Vendor ref fails FP8 | **24/24 validation · `libp10.so` 223.5 MB (10× smaller)** |
| **`megaRL` Closed-Loop GRPO (`Qwen3-0.6B`, ARM64)** | **16 trajs → 512.5 ms LoRA update** | — | **End-to-end verified** |

Full MetaX blueprint, roofline charts, and build guide: [**docs/metax.md**](docs/metax.md) ([中文版](docs/metax.zh.md)).

### Coverage & Verification Snapshot

From the [TensorPlay & Mega White Paper](docs/whitepaper/main.pdf) (6 chapters + appendix, `v1.5.0a0`): dispatcher adds sub-1% overhead across CPU, CUDA, and Vulkan; Vulkan now ships **576** registered ops across **302** GLSL shaders (25.7k lines); Apple MPS ships **282** ops across 38 `.mm` + 24 `.metal` kernels with CI regression floors ([`bench_mps_operator.py`](benchmark/bench_mps_operator.py), [`mps-benchmark.yml`](.github/workflows/mps-benchmark.yml)). Fused CPU regression metrics beat reference baselines by **3.3×** (MSE 10k×64), **2.8×** (MAE 10k×64), and **26×** (Kendall tau-b, n=200). The pytest suite defines <!-- tp-stats:tests-collected:begin -->19,300<!-- tp-stats:tests-collected:end --> test functions.

## Architecture & Domain Stacks

| Pillar | What Lives Inside |
| --- | --- |
| **`p10`** | C++20 core: 128-bit lock-free dispatcher, C11/C++17 Stable ABI v1.0, unified `VMMPhysicalChunkPool` + Tier-1 zero-copy virtual defrag, `cuBLASLt` autotuned GEMM, native `_grouped_mm` / `_scaled_grouped_mm`, CUTLASS SM86 2:4 sparse GEMM, native sharded-norm decode GEMV & vectorized norm/SwiGLU/CE, native CPU serving ops + lock-free thread pool, 322 `vmap` rules, native CuTe FlashAttention (GQA/Varlen/Paged/ALiBi/softcap/zero-copy `dQKV`), cuSOLVER complex linalg, NCCL FP8/Complex, native C++ `ProcessGroupHetero` (`HeteroDeviceAdapterV1` DMA ABI, 1-RTT hierarchical C2C, IB/RoCEv2 GPUDirect RDMA + UCX) |
| **`tpx`** | Decoupled autograd: explicit DAG, lock-free single-producer / parallel backward, instant activation release, Compiled Autograd, 302-op nested Forward AD, `Function.jvp` / `Function.vmap` |
| **`graph & stax`** | Native C++20 `GraphCore` IR, PEP 523 `eval_frame`, `PyDict_Watch` guards, 45-target multi-DSL compiler, persistent megakernels + native Layer 0 sharded decode elevation, device-initiated `device_comm` (`SymmetricBuffer` / fused `GEMM+put+signal`), CUDAGraph clone-cost gate, `StageCheckpoint`, 3-tier static analyzer, `SharedScratchArena`, PDL `ProgramDAG`, zero-Python C11 `.play v2` (CPU/CUDA/Intel NPU Level Zero delegate), `tp-opt` |
| **`nn / ops.mega / serve`** | Modern LLM blocks, `Module`, `DataLoader`, optimizers (`AdamW`, `Lion`, `Muon`, `Adafactor`, `AdamWScheduleFree`, `LBFGS`), 13 canonical Layer 0 `tensorplay.ops.mega` primitives, unified `tp.accelerator.Graph()`, in-process `tensorplay.serve.GraphRuntime` (CNN/Swin/ViT/5-D Conv3d VLM), Hub v2 TOML `tensorplay.vision`, custom ops & cross-platform `cpp_extension` |

Built-in domain suites — no extra runtimes to wire up:

- **`tensorplay.ao`** ([docs](docs/source/quantization.md)) — `Int4`/`Int8`/`Float8`/`NVFP4`/`MXFP4`/`MXFP8`/`NF4` subclasses, delayed-scaling `Float8Linear`, GPTQ/SmoothQuant/AWQ/QAT, 2:4 pruning, `QuantizedKVCache`, fused CUDA `AdamW8bit`/`AdamW4bit`.
- **`tensorplay.snn`** ([docs](docs/source/snn.md)) — Fused CPU/CUDA LIF/IF/PLIF/ALIF kernels, 15 native surrogate gradients, multi-step BPTT (~31 Gspikes/s CUDA, ~250 Mspikes/s CPU).
- **`tensorplay.quantum`** ([docs](docs/source/quantum.md)) — Circuits, variational ansätze, local Kraus noise channels, Lindblad dynamics (`mesolve`/`sesolve`), `param_shift` gradients.
- **`tensorplay.lumen`** ([docs](docs/source/guide/lumen.md)) — Integrated gradients, DeepLIFT, LRP, SHAP, TCAV, sparse autoencoders, transcoders, attribution graphs, logit lens, causal tracing.
- **`tensorplay.metrics`** (`test/metrics/`) — Stateful & functional metrics across classification, regression, image/AIGC, audio, text, retrieval, nominal, and remote sensing with fused dual-input reductions.

## The Mega Ecosystem

TensorPlay is the Layer 0 core substrate; the **Mega Ecosystem** stays strictly within **three Mega product repositories** (`megaTrain`, `MegaInfer`, `megaRL`) with clean 4-layer acyclic package isolation across all supported hardware families:

| Layer | Project | Responsibility |
| --- | --- | --- |
| **Layer 0 — Core & Graph Runtime** | **TensorPlay** (this repo) | `p10`, `tpx`, **Stax Gen-3** (`dynamic=True`, `B>=1`), 13 `tensorplay.ops.mega` primitives, `tp.accelerator.Graph()`, `VMMPagedCache`/`SlabPagedCache`, in-process `tensorplay.serve.GraphRuntime`, Hub v2 TOML `tensorplay.vision`, `.play v2` C11 edge runtime |
| **Plane 0.5 — Observability** | **[tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)** | Prometheus/OTLP telemetry, structured logs, SHA-256 `EvidenceLedger`, unified `tp_observability.search` |
| **Mega Repo 1 — Inference & Control Plane** | **[MegaInfer](https://github.com/ohtensorplay/megainfer)** | Slim stateful `TokenRuntime` (`src/megainfer/`: continuous batching, paged/prefix/quantized KV, multi-LoRA, embedded `GraphRuntime` vision towers), shared Rust `rust/control-plane/` (`/v1/vision/infer`, `/v1/graph/*`, Radix cache), isolated optional `recipes/` (`megainfer-recipes`: diffusion/embodied/physics/cua) |
| **Mega Repo 2 — Training & Model Package** | **[megaTrain](https://github.com/ohtensorplay/megatrain)** | Slim `TrainRuntime` (`src/megatrain/`: canonical `StepExecutor`, composable `ParallelPlan` + 1F1B `pipeline`, core `DCP` + HF `safetensors`, `BaseTrainer.for_vision`), isolated Layer 2 sub-package `packages/mega-model/` (`mega_spec` + `mega_models`, zero runtime deps), optional `recipes/` |
| **Mega Repo 3 — RL Orchestration** | **[megaRL](https://github.com/ohtensorplay/megarl)** | Slim `OrchestrationRuntime` (`src/megarl/`: async policy versioning, staleness admission, unified `WeightDeltaStream` `MGWS` v1, `UnifiedRuntimeLifecycle`, reusing `megaTrain.StepExecutor` & `megaInfer/rust/control-plane`), isolated optional `recipes/` (`megarl-recipes`: 10 `dllm` papers + `rl_envs`) |
| **Hub & Format** | **[MegaHub](https://mega.tensorplay.cn/)** · **[megatensors](https://github.com/ohtensorplay/megatensors)** | Open model & Space hub, `.mega` checkpoints, `mega://` streaming shards, signed artifacts |
| **Compiler & Device Plugins** | **[tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt)** · **[tensorplay-npu](https://github.com/ohtensorplay/tensorplay-npu)** · **[tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa)** · **[tensorplay-mlu](https://github.com/ohtensorplay/tensorplay-mlu)** · **[tensorplay-gcu](https://github.com/ohtensorplay/tensorplay-gcu)** | Full CNN/Swin/ViT/UNet TensorRT lowering + out-of-tree `PrivateUse1` backends registering Layer 0 `ops.mega`, `ACLGraph`/`MUSAGraph`, VMM probes, and `GraphRuntime` |

Full ecosystem map: [**docs/ecosystem.md**](docs/ecosystem.md) ([中文](docs/ecosystem.zh.md)).

## Testing, Releases & Community

```bash
pytest test/ -q                          # full suite
pytest test/vulkan/test_vulkan.py -q     # single backend
ruff check .                             # lint rules in pyproject.toml
```

- **CI matrix**: Python 3.11–3.13 across Linux x86_64/aarch64 (Ubuntu 24.04), macOS arm64 (MPS), and Windows x86_64; CUDA **`cu132`** (Linux & Windows), ROCm **`rocm102`** (Linux), and Hygon DCU **`dtk2610`** (Linux, `gfx928;gfx936;gfx938`, DTK 26.10 build + import smoke). See [`.github/workflows/`](.github/workflows/).
- **Releases**: Single version source in [`version.txt`](version.txt). Push `vMAJOR.MINOR.0` to publish CPU wheels to PyPI and `cu132` / `rocm102` / `dtk2610` wheels to GitHub Releases + PEP 503 indexes. See [RELEASE.md](RELEASE.md).
- **Contribute**: [CONTRIBUTING.md](CONTRIBUTING.md) · [Newcomer Hub](docs/newcomers.md) · [White Paper](docs/whitepaper/main.pdf) · [Blog Series](docs/blogs/00-index.md) · [Discord](https://discord.gg/u6T5e2kGJm) · [Issues](https://github.com/bluemoon-o2/TensorPlay/issues) · `feedback@tensorplay.org`
- **AI Docs**: [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/bluemoon-o2/TensorPlay) — auto-indexed codebase Q&A and architecture walkthroughs
- **License**: [Apache 2.0](LICENSE)

<a href="https://github.com/bluemoon-o2/TensorPlay/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=bluemoon-o2/TensorPlay&columns=10" alt="Contributors" />
</a>

<a href="https://www.star-history.com/?repos=bluemoon-o2%2FTensorPlay&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=bluemoon-o2/TensorPlay&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=bluemoon-o2/TensorPlay&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=bluemoon-o2/TensorPlay&type=date&legend=top-left" />
 </picture>
</a>

<table align="center">
    <tr>
        <td width="88" align="center">
            <a href="https://github.com/ohtensorplay"><img src="https://avatars.githubusercontent.com/u/274771799?v=4" alt="ohtensorplay" width="64"></a>
        </td>
        <td>
            <strong><a href="https://github.com/ohtensorplay">ohtensorplay</a></strong> — Open tools and infrastructure for AI builders.<br>
            <sub>Built with <a href="https://numpy.org/">NumPy</a> · <a href="https://www.sympy.org/">SymPy</a> · <a href="https://github.com/tensorflow/tensorboard">TensorBoard</a> · <a href="https://python-pillow.org/">Pillow</a> · <a href="https://github.com/pybind/pybind11">pybind11</a></sub>
        </td>
    </tr>
</table>
