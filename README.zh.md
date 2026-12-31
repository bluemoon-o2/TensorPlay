<h1 align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bluemoon-o2/TensorPlay/main/docs/images/tensorplay-lockup-dark.png">
        <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/bluemoon-o2/TensorPlay/main/docs/images/tensorplay-lockup.png">
        <img src="https://raw.githubusercontent.com/bluemoon-o2/TensorPlay/main/docs/images/tensorplay-lockup.png" alt="TensorPlay" width="600">
    </picture>
</h1>

<div align="center">
<h3><samp>轻装上阵，直抵前沿。</samp></h3>
<p><samp>面向多种硬件后端家族的开放 AI 核心框架：统一张量计算、无锁自动微分、第三代全程序编译器、云到端部署与 VMM KV 服务。</samp></p>

<p>
    <a href="https://www.tensorplay.cn/"><strong>官网</strong></a> ·
    <a href="https://www.tensorplay.cn/docs/"><strong>文档</strong></a> ·
    <a href="#安装"><strong>安装</strong></a> ·
    <a href="#快速上手"><strong>快速上手</strong></a> ·
    <a href="#基准测试"><strong>基准测试</strong></a> ·
    <a href="https://mega.tensorplay.cn/"><strong>MegaHub</strong></a> ·
    <a href="./README.md"><strong>EN</strong></a>
</p>

<p>
    <a href="https://download.tensorplay.cn/project/tensorplay/"><img src="https://badge.tensorplay.cn/v1/badge/tensorplay/version.svg?v=2" alt="TensorPlay version"></a>
    <a href="https://download.tensorplay.cn/status/"><img src="https://badge.tensorplay.cn/v1/badge/tensorplay/status.svg?v=2" alt="Service status"></a>
    <a href="#安装"><img src="https://badge.tensorplay.cn/v1/badge/tensorplay/python.svg?v=2" alt="Python versions"></a>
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
    <a href="./docs/metax.zh.md"><img src="https://img.shields.io/badge/MetaX-C550%20%7C%20C500-23347A?style=flat-square&labelColor=11B5D1" alt="MetaX"></a>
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
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/tp-fullstack-zh-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/tp-fullstack-zh-light.png">
    <img src="./docs/images/architecture/tp-fullstack-zh-light.png" alt="TensorPlay 全栈全景架构" width="100%">
  </picture>
</p>

<details align="center">
  <summary><strong>观看 TensorPlay 宣传片</strong></summary>
  <br>
  <video src="https://github.com/user-attachments/assets/e4ba112d-62a3-4639-aa7f-2e2b050a9b4d" controls preload="metadata" width="100%" style="max-width: 960px; display: block; margin: 0 auto; border-radius: 8px;"></video>
  <p><sub><a href="https://www.bilibili.com/video/BV1JcaD64E8H">前往 Bilibili 观看完整宣传片</a></sub></p>
</details>

---

## 为什么选择 TensorPlay

TensorPlay 在单一开源代码库内集成 C++20 张量核（`P10`）、无锁自动微分（`TPX`）、全程序多 DSL 编译器（`Stax Gen-3`）、零 Python C11 边缘容器（`.play v2`）与 VMM KV 缓存，支持多种硬件后端家族，并作为上层 **Mega 生态**（`megaTrain` / `MegaInfer` / `megaRL` / `MegaHub`）的统一算子与运行时底座。

| 维度 | TensorPlay | 传统框架栈 |
| --- | --- | --- |
| **核心与 ABI** | C++20 `P10` 引擎、128-bit 无锁分发器、版本化 **C11/C++17 Stable ABI v1.0**、统一 **`VMMPhysicalChunkPool`** + Tier-1 零拷贝虚拟整理、原生 C++ **`ProcessGroupHetero`**（RDMA/UCX） | C++ 内部符号紧耦合；树外插件随小版本易失效 |
| **自动微分（`TPX`）** | 显式 DAG、无锁单生产者/节点并行反向、即时释放激活、**Compiled Autograd**、**302 算子嵌套前向 AD** | 隐式 tape 与锁竞争；小图调度开销高 |
| **前端与 IR** | 原生 C++20 `GraphCore` IR、PEP 523 `eval_frame`、`PyDict_Watch` **34 ns** 守卫、零帧分发、跨断点 Autograd | 纯 Python 构图追踪，冷编译与守卫开销偏高 |
| **编译器（`Stax Gen-3`）** | **32 目标**注册表、无分叉多 DSL 协商（Triton / TileLang / CuTeDSL / TLE / Edge C++20）、**持久巨核**、设备侧主动通信 **`device_comm`**（`GEMM+put+signal`）、白盒 `StageCheckpoint`、3 层 SASS/HPCC LLIR 静态分析 | 单一 DSL 降级、编译流程黑盒化 |
| **云 → 端部署** | Layer 0 原生分片归一化解码 GEMV 与单次启动持久巨核（Dense、14 算子 GQA、Paged-KV W4A16、稀疏 MoE）+ **零 Python C11 `.play v2`**（`AVX2` / `AVX-VNNI` / `NEON` / `RVV Q4_0`） | 云端推理引擎与端侧导出运行时割裂 |
| **KV 服务与硬件** | 内置 `VMMPagedCache` / `VMMPrefixCache` + 非 CUDA `SlabPagedCache`（`create_paged_cache`）、统一 `tp.accelerator.Graph()`、13 个标准 `tensorplay.ops.mega` 原语；**多种硬件后端** | 依赖外部 KV 管理器；围绕单一厂商生态优化 |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/tp-pipeline-zh-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/tp-pipeline-zh-light.png">
    <img src="./docs/images/architecture/tp-pipeline-zh-light.png" alt="TensorPlay 双路径编译与执行流水线" width="100%">
  </picture>
</p>

## 安装

```bash
# CPU（PyPI）—— macOS arm64 wheel 默认内置 Apple MPS 后端
pip install tensorplay --upgrade

# NVIDIA CUDA 13.2（cu132）—— Linux & Windows x86_64
pip install tensorplay \
  --index-url https://download.tensorplay.cn/whl/cu132/ \
  --extra-index-url https://pypi.org/simple

# AMD ROCm 10.2（rocm102：gfx90a / gfx942 / gfx950 / gfx1100 / gfx1201）
pip install tensorplay \
  --index-url https://download.tensorplay.cn/whl/rocm102/ \
  --extra-index-url https://pypi.org/simple

# 树外加速器插件（PrivateUse1）
pip install tensorplay-mlu    # 寒武纪 MLU
pip install tensorplay-npu    # 华为昇腾 NPU
pip install tensorplay-musa   # 摩尔线程 MUSA
pip install tensorplay-gcu    # 燧原 GCU
```

> [!NOTE]
> 预编译 wheel 覆盖 **Python 3.11–3.13**；Python **3.14–3.15** 请源码构建。`cu132` wheel 内置压缩后的 SM `7.5`、`8.0`、`8.6`、`9.0`、`10.0`、`12.0` 原生 SASS（nightly 额外嵌入 `12.0` PTX）。当前生效的构建矩阵见 [`.github/config/cuda-variants.json`](.github/config/cuda-variants.json)、[`.github/config/rocm-variants.json`](.github/config/rocm-variants.json) 与 [`.github/config/dcu-variants.json`](.github/config/dcu-variants.json)。

<details>
<summary><strong>Nightly（预览版）构建</strong></summary>

每日滚动构建（`X.Y.0.dev<UTC date>+cu132` / `+cpu` / `+rocm102`），每个变体仅保留最新一天。

```bash
pip install --pre tensorplay --index-url https://download.tensorplay.cn/whl/nightly/cu132/ --extra-index-url https://pypi.org/simple
pip install --pre tensorplay --index-url https://download.tensorplay.cn/whl/nightly/cpu/ --extra-index-url https://pypi.org/simple
pip install --pre tensorplay --index-url https://download.tensorplay.cn/whl/nightly/rocm102/ --extra-index-url https://pypi.org/simple
```

</details>

<details>
<summary><strong>从源码构建</strong></summary>

环境要求：Python `>=3.11,<3.16`、CMake `>=3.18,<4.0`、C++20 编译器（GCC/Clang/MSVC 2022），以及可选的 CUDA 13.2 / ROCm 10.2 / Metal 工具链。

```bash
git clone https://github.com/bluemoon-o2/TensorPlay.git
cd TensorPlay
git submodule update --init --recursive
pip install -r requirements-build.txt
pip install -e . --no-build-isolation   # 增量可编辑安装
# 或生成 wheel：python -m build --wheel
```

通过环境变量直接驱动 CMake，无需 `-D` 参数：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `USE_CUDA` / `USE_ROCM` | 自动 / `OFF` | GPU 后端（与 `USE_METAX` / `USE_COREX` / `USE_DCU` 互斥） |
| `USE_METAX` / `USE_COREX` / `USE_DCU` | `OFF` | 沐曦 HPCC/MACA（[指南](docs/metax.zh.md)）/ 天数智芯 CoreX（[指南](docs/corex.md)）/ 海光 DCU DTK-HIP（[指南](docs/dcu.md)） |
| `USE_VULKAN` / `USE_MPS` | 自动 | Vulkan 1.0+ / Apple Metal（macOS 默认开启） |
| `USE_BLAS` / `USE_ONEDNN` | `ON` | 宿主数学库加速 |
| `TP_CUDA_ARCH_LIST` / `CMAKE_CUDA_ARCHITECTURES` | native | 指定目标 GPU 架构（如 `"8.6;12.0"`） |
| `MAX_JOBS` / `DEBUG` / `BUILD_TESTS` | 自动 / 未设 / `OFF` | 并行度、`-O0 -g`、C++ 测试 |

验证安装：`python -c "import tensorplay as tp; print(tp.__version__, tp.cuda.is_available(), tp.mps.is_available(), tp.is_vulkan_available())"`

</details>

## 快速上手

### 1. 显式 DAG 自动微分（`TPX`）

```python
import tensorplay as tp

x = tp.Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = tp.Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
loss = (x.matmul(y) + tp.ones_like(x)).sum()
loss.backward()
print(x.grad)  # [[11., 15.], [11., 15.]]
```

### 2. 全程序编译（`Stax Gen-3`）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/stax/stax-gen3-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/stax/stax-gen3-architecture-light.svg">
    <img src="docs/images/stax/stax-gen3-architecture-light.svg" alt="TensorPlay Stax Gen-3 架构：从云端 GPU 到零 Python 边缘端" width="960">
  </picture>
</p>

`tp.compile` 与 `tp.compiler.eval_frame` 整合 C++20 `GraphCore` IR、PEP 523 帧求值、`PyDict_Watch` 34 ns 守卫、跨断点 Autograd 图切分、CUDA Graph Trees、动态 CUDA C++ wrapper，以及经编译后 `n_regs`/`shared` 驻留门禁校验无死锁的单次启动**持久协作巨核**：

```python
import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax.checkpoint import CheckpointSession

# CUDA Graph Trees（`reduce-overhead`）或 max-autotune 融合 GEMM + epilogue
fast_train = tp.compile(model, mode="reduce-overhead")
fast_mlp = tp.compile(lambda x, w, b: F.silu(tp.mm(x, w) + b), mode="max-autotune")

# 原生 PEP 523 帧求值（返回未包装原函数，约 0.71 us 分发）
@tp.compiler.eval_frame(backend="stax")
def fast_block(x):
    return (x * 2.0 + 1.0).relu()

# 自动持久巨核提升 + 白盒阶段检查点
fast_decode = tp.compile(
    decoder_layer, backend="stax",
    options={"stax.megakernel": True, "stax.cudagraphs": True},
)
with CheckpointSession(region_name="decode_layer", dump_dir="./ckpt") as sess:
    out = fast_decode(x, *weights)
print(sess.checkpoints["scheduled"].selections)
```

```bash
# 三层静态二进制分析（Schedule / TTGIR / SASS & MetaX HPCC LLIR）
python3 -m tensorplay.compiler.backends.stax.analyze ./triton_cache --target auto

# 自校验云端+边缘 fat .play v2 归档（CRC32 + 零拷贝 mmap + C11 ABI）
python3 -m tensorplay.export.play verify model_fat.play

# 自治优化门禁（红线 + 8 目标异构泛化）
python3 -m tools.tp_opt gate-generalization
```

完整编译器与 IR 文档：[**docs/source/stax.md**](docs/source/stax.md) · [**docs/source/compiler.md**](docs/source/compiler.md) · [**docs/source/autograd.md**](docs/source/autograd.md)。

### 3. 现代 LLM 模块、KV 服务与分布式并行

```python
import tensorplay as tp
from tensorplay import nn
from tensorplay.nn.cache import DynamicCache  # 或 VMMPagedCache / VMMPrefixCache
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

同一 `TransformerBlock` 可直接切换 `MultiheadLatentAttention`、`GatedDeltaNet`、`KimiDeltaAttention`、`CompressedSparseAttention`、`flex_attention` 与 KV 缓存（`StaticCache`、`SlidingWindowCache`、`PagedCache`、**`SlabPagedCache`**、`QuantizedCache`、`LinearStateCache`、**`VMMPagedCache`**、**`VMMPrefixCache`**；`create_paged_cache(..., prefer_vmm=True)` 按硬件自动选择 VMM 或可移植 Slab 池）。

多卡并行（`tprun --nproc-per-node=...`）直接作用于原生 `nn.Module`：**`DistributedDataParallel`**、**`fully_shard`（FSDP2 / HSDP + DCP）**、**`apply_tensor_parallel`**（`Column`/`Row`/`QKV`/序列并行/词表并行）、**`context_parallel_attention` / `RingAttention` / Ulysses CP**、**`ZeroRedundancyOptimizer`**，以及 **`pipeline()`（`Schedule1F1B` / `ZeroBubble` / `ScheduleDualPipeV`）**。详见 [**docs/source/distributed.md**](docs/source/distributed.md) 与 [教程](https://www.tensorplay.cn/guide/tutorials)。

## 支持的后端

| 后端 | 目标硬件与运行时 | 启用方式 / 包名 | 可用性检查 |
| --- | --- | --- | --- |
| <img src="docs/images/backends/cpu.svg" height="16" alt="CPU">&nbsp;**CPU** | x86_64 / aarch64 — SIMD、BLAS、oneDNN、MKL | 内置 | `tp.cpu.is_available()` |
| <img src="docs/images/backends/nvidia.svg" height="16" alt="NVIDIA">&nbsp;**CUDA** | NVIDIA GPU — CUDA 13.2、cuBLASLt、CuTe FlashAttn | `USE_CUDA=ON` / `cu132` wheel | `tp.cuda.is_available()` |
| <img src="docs/images/backends/amd.svg" height="16" alt="AMD">&nbsp;**ROCm / HIP** | AMD GPU — ROCm 10.2、MIOpen | `USE_ROCM=ON` / `rocm102` | 构建开关 / wheel |
| <img src="docs/images/backends/metax.png" height="16" alt="MetaX">&nbsp;[**MetaX（沐曦）**](docs/metax.zh.md) | C550 / C500 — HPCC、MACA | `USE_METAX=ON` | `tp.cuda.is_available()` |
| <img src="docs/images/backends/iluvatar.png" height="16" alt="Iluvatar">&nbsp;[**天数智芯 CoreX**](docs/corex.md) | 天垓 / 智铠 — CoreX SDK | `USE_COREX=ON` | 构建开关 |
| <img src="docs/images/backends/hygon.png" height="16" alt="Hygon DCU">&nbsp;[**海光 DCU**](docs/dcu.md) | BW1000 / K100-AI — DTK 26.04、MIOpen、RCCL | `USE_DCU=ON` | `tp.dcu.is_available()` |
| <img src="docs/images/backends/vulkan.svg" height="16" alt="Vulkan">&nbsp;**Vulkan** | 任意 Vulkan 1.0+ GPU | `USE_VULKAN=ON` | `tp.is_vulkan_available()` |
| <img src="docs/images/backends/apple-mps.svg" height="16" alt="Apple">&nbsp;**MPS** | Apple Silicon / Metal GPU | `USE_MPS=ON`（macOS 默认开启） | `tp.mps.is_available()` |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/images/backends/cambricon-mlu-dark.png"><img src="docs/images/backends/cambricon-mlu.png" height="16" alt="Cambricon"></picture>&nbsp;**寒武纪 MLU** | CNRT / CNNL，算子缺省回退宿主 | [`tensorplay-mlu`](https://github.com/ohtensorplay/tensorplay-mlu) | `device="mlu"` |
| <img src="docs/images/backends/ascend.svg" height="16" alt="Ascend">&nbsp;**华为昇腾 NPU** | CANN，算子缺省回退宿主 | [`tensorplay-npu`](https://github.com/ohtensorplay/tensorplay-npu) | `device="npu"` |
| <img src="docs/images/backends/musa.png" height="16" alt="MUSA">&nbsp;**摩尔线程 MUSA** | MUSA SDK、muBLAS / muDNN / MCCL | [`tensorplay-musa`](https://github.com/ohtensorplay/tensorplay-musa) | `tp.musa.is_available()` |
| <img src="docs/images/backends/enflame.png" height="16" alt="Enflame">&nbsp;**燧原 GCU** | TopsRider SDK、ECCL，算子缺省回退宿主 | [`tensorplay-gcu`](https://github.com/ohtensorplay/tensorplay-gcu) | `tp.gcu.is_available()` |

树内 GPU 后端（`USE_CUDA`、`USE_ROCM`、`USE_METAX`、`USE_COREX`、`USE_DCU`）单次构建互斥。树外插件通过 `PrivateUse1` 槽位与版本化 C11 Stable ABI 接入，见 [新增设备后端指南](docs/source/notes/backends.md)。

## 基准测试

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/tp-benchmarks-zh-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/tp-benchmarks-zh-light.png">
    <img src="./docs/images/architecture/tp-benchmarks-zh-light.png" alt="TensorPlay 实测效率对比" width="100%">
  </picture>
</p>

[`benchmark/`](benchmark/) 中所有对照均从相同初始权重、确定性数据顺序与一致的批大小/优化器配置出发。**严格数值门禁**：logits 与梯度必须先通过 `allclose` / BF16 ULP 容差且 Top-1 预测完全一致，才会报告耗时；所有脚本均支持 `--json-out` 导出可复现报告。

### 编译器、服务与运行时（RTX 3090，对比参考框架 2.13.0+cu130）

| 基准场景（除注明外均为 BF16） | TensorPlay | 参考框架 2.13.0+cu130 | 实测结果 |
| --- | ---: | ---: | --- |
| **4L Llama + LMHead + CE — 峰值显存（`B=4, S=512, V=32k`）** | **609.2 MiB** | 644.9 MiB | **降低 35.7 MiB（-5.5%）** |
| **4L Llama + LMHead + CE（`default` / `reduce-overhead`）** | **18.52 / 17.16 ms** | 18.87 / 18.31 ms | **快 1.02× / 1.07×** |
| **4L Llama + LMHead + CE 冷编译首步** | **5.46 s** | 6.06 s | **快 1.11×** |
| **1L Llama Block `B=8`（`default` / `reduce-overhead`）** | **5.69 / 5.52 ms** | 5.85 / 5.92 ms | **快 1.03× / 1.07×** |
| **LLM CrossEntropy `4096×32000`（`default` 前+反向）** | **1.31 ms** | 1.44 ms | **快 1.09×** |
| **ViT/BERT Block `B=8` / ResNet-50 Bottleneck `B=32`** | **1.84 / 0.88 ms** | 1.98 / 1.14 ms | **快 1.07× / 1.29×** |
| **EfficientNet-B0 训练（`reduce-overhead`，FP32）** | **4.17 ms** | 15.26 ms | **快 3.66×** |
| **2L 残差 GELU MLP（`max-autotune`，2 个融合核）** | **2.27 ms** | 2.36 ms | **快 1.04×** |
| **CUDA C++ Wrapper — 10L 链（`stax.cuda_codegen`，FP32）** | **0.131 ms** | 0.146 ms | **快 1.12×** |
| **CUDA C++ Wrapper — 动态 4L MLP（`B=16/64/128`）** | **0.058 ms** | 0.061 ms | **快 1.05×** |
| **VMM 前缀缓存 4L Llama 服务（`B=16, P=4096`）** | **71.8 ms / 24 MiB** | 186.7 ms / 264 MiB | **快 2.60×，KV 显存降 11.0×** |
| **Unbacked SymInt MoE 训练（`4096×512`，8 专家）** | **3.29 ms** | 4.95 ms（eager） | **快 1.50×** |
| **Autograd DAG 反向（CPU 200× 链 / CUDA 30× 菱形）** | **0.38 / 0.47 ms** | 1.28 / 0.81 ms | **快 3.39× / 1.73×** |
| **GraphCore IR（`SubgraphMatcher` / `ShapeEnv` / `build+DCE+lint`）** | **0.078 / 0.145 / 3.72 ms** | 1.532 / 0.556 / 8.33 ms | **快 19.76× / 3.85× / 2.24×** |
| **守卫求值（`GuardEvaluator` + `PyDict_Watch`）** | **0.034 us** | 0.185 us | **快 5.43×** |
| **PEP 523 `eval_frame` / `CompiledFrameDispatcher` 分发** | **0.715 / 1.255 us** | 7.710 / 9.090 us | **快 10.79× / 7.24×** |
| **冷编译延迟（单图 / 2 子图 Graph Break）** | **0.956 / 1.378 ms** | 19.698 / 43.311 ms | **快 20.61× / 31.44×** |
| **2 子图 Graph Break CUDA 推理 / 训练前+反向** | **0.032 / 0.223 ms** | 0.040 / 0.517 ms | **快 1.25× / 2.31×** |

复现脚本：[`bench_nextgen_proof.py`](benchmark/bench_nextgen_proof.py) · [`bench_graph_vs_fx.py`](benchmark/bench_graph_vs_fx.py) · [`bench_compile_vs_inductor.py`](benchmark/bench_compile_vs_inductor.py) · [`bench_ao_nextgen.py`](benchmark/bench_ao_nextgen.py) · 完整日志与口径：[`benchmark/README.md`](benchmark/README.md)。

### Stax Gen-3 云到端真机实测（RTX 3090 · MetaX C550 · ARM64 NEON）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/stax/stax-gen3-benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/stax/stax-gen3-benchmarks-light.svg">
    <img src="docs/images/stax/stax-gen3-benchmarks-light.svg" alt="Stax Gen-3 在 RTX 3090、MetaX C550 与 ARM64 NEON 上的实测加速" width="960">
  </picture>
</p>

| 真机负载 | 硬件平台 | 实测性能 | 加速比 / 校验 |
| --- | --- | ---: | --- |
| **28L `Qwen3-0.6B` 解码 — Stax Mega 1L×28 BF16**（`pos=255`） | MetaX C550（64 线程束） | **4.721 ms · 211.8 tok/s**（28 vs 392 次启动） | **10.84× vs eager** · `spills=0`, `ld128=13`, `rel_err=3.38e-3` |
| **28L `Qwen3-0.6B` 解码 — Stax Paged-KV W4A16**（`pos=255`） | MetaX C550（64 线程束） | **5.116 ms · 195.5 tok/s**（28 次启动） | **10.01× vs eager** · `spills=0`, `ld128=9`, `rel_err=3.29e-3` |
| **28L `Qwen3-0.6B` 解码 — Stax Mega 4L×7 BF16**（`pos=255`） | MetaX C550（64 线程束） | **6.797 ms · 147.1 tok/s**（7 次启动） | **7.53× vs eager** · 3 waves/SM 自动准入 |
| **28L `Qwen3-0.6B` 解码 — Stax Paged-KV W4A16**（`pos=255`） | NVIDIA RTX 3090（SM86） | **1.313 ms · 761.6 tok/s** | **9.56× vs eager** · `18.67 MB/bucket` 共享 arena |
| **16L `Llama-3.2-1B` + LM Head — 原生 `p10` 分片解码**（`seq=256`，BF16） | NVIDIA RTX 3090（SM86） | **3.240 ms · 308.7 tok/s · 765.5 GB/s** | **+20% vs Eager+Graph** · 零 Triton JIT · LM Head 达 **93.6%** HBM 峰值（`876.5 GB/s`） |
| **Layer 0 向量化 CUDA（`RMSNorm` / `SwiGLU` / 推理 `F.cross_entropy`）** | NVIDIA RTX 3090（SM86） | **771 / 829 / 799–843 GB/s** | **逼近 100% `clone()`** · `SwiGLU` **1.66×** · `CE` **1.83×–1.99×** |
| **Stax `device_comm` 融合 `GEMM+put+signal`**（FP16/BF16） | NVIDIA RTX 3090（SM86） | L2-swizzle Tensor Core + CUDA IPC | **1.07×–1.10×**（对比未融合 `mm+copy+signal`） |
| **`MiniCPM5-15B-A2.5B` 稀疏 MoE（`160E/Top16 + Shared`）** | MetaX C550（64 线程束） | **188.8 us BF16 / 178.4 us W4A16**（1 次启动） | **23.27× / 24.63× vs eager** · `spills=0`, `rel_err=3.55e-3` |
| **`Qwen3-0.6B` L0 批处理 `B=8` TC 解码 MLP** | MetaX C550（64 线程束） | **78.2 us · 241.3 GB/s**（1 次启动） | **5.29× vs eager**（`B=1`：**3.87×–4.10×**） |
| **Prefill `fused_swiglu_gemm`（`Qwen3-0.6B/1.7B/4B`）** | NVIDIA RTX 3090（SM86） | 合并 `[BLOCK_N, BLOCK_K]` + `tl.trans` | **1.05×–1.27×**（对比 cuBLASLt + Triton `silu_and_mul`） |
| **实机多 DSL（`TileLang` + `CuTeDSL` 零拷贝 DLPack）** | RTX 3090 & MetaX C550 | `TileLang 0.1.15`（CUDA）/ `0.1.9+hpcc`（C550） | 原生执行通过（`rel_err <= 6.45e-3`） |
| **`Qwen3-0.6B` L0 边缘 `Q4_0` + 零 Python `.play v2`** | ARM64 NEON（`aarch64`） | **0.367 ms**（对比 `0.672 ms` FP32）· **5.62 MB** | **快 1.83× · 缩小 6.40× · `zero_copy_mmap=1` · `0.00e+00` 误差** |

### 沐曦 MetaX C550 全栈实测（HPCC 3.8.2.5，64 GB HBM2e，BF16）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/metax/metax-c550-qwen3-06b-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/metax/metax-c550-qwen3-06b-light.svg">
    <img src="docs/images/metax/metax-c550-qwen3-06b-light.svg" alt="MetaX C550 上 Qwen3-0.6B 端到端推理：MegaInfer 对比 vLLM-Mars" width="880">
  </picture>
</p>

| 全栈负载（除注明外均为单卡 MetaX C550） | TensorPlay + Mega 栈 | 对照基线（`vllm-mars` / 厂商库） | 实测结果 |
| --- | ---: | ---: | --- |
| **`MegaInfer` Qwen3-0.6B 冷启动耗时** | **11.50 s** | 158.21 s（`vllm 0.28.0`） | **快 13.76×** |
| **`MegaInfer` Qwen3-0.6B Prefill（`B=4×2048` / `8×2048`）** | **85,580 / 85,003 tok/s** | 67,622 / 78,406 tok/s | **+26.6% / +8.4%** |
| **`MegaInfer` Qwen3-0.6B Decode（`B=1` / `128` / `256` 端到端）** | **394 / 10,283 / 11,144 tok/s** | 266 / 7,968 / 9,631 tok/s | **+48.0% / +29.1% / +15.7%（11/11 全胜）** |
| **`MegaInfer` Qwen3-8B `B=1` 解码 / `B=8×2048` Prefill** | **86.1 tok/s（1,413.7 GB/s）/ 215.2 TF** | 76.7 tok/s / 14.58k tok/s | **94.2% HBM2e 峰值（+12.3%）· 79.7% 算力峰值** |
| **`megaTrain` Qwen3-4B 全参 / Qwen3-8B LoRA（`16K` BF16）** | **3,742 tok/s（115.6 TF）/ 2,787 tok/s（132.3 TF）** | — | **融合 CE + GQA `with_lse` 省显存 10.6 GB** |
| **FP8 分块 `_scaled_mm` / SDPA / 双卡 MarsLink HCCL** | **193.9 TF / 2.26× SDPA / 43.91 GB/s** | 厂商参考库 FP8 失败 | **24/24 验证通过 · `libp10.so` 223.5 MB（缩小 10×）** |
| **`megaRL` 闭环 GRPO（`Qwen3-0.6B`，ARM64）** | **16 条轨迹 → 512.5 ms LoRA 更新** | — | **端到端验证通过** |

完整 MetaX 架构蓝图、屋顶线图与构建指南：[**docs/metax.zh.md**](docs/metax.zh.md)（[English](docs/metax.md)）。

### 覆盖度与验证快照

来自 [TensorPlay 与 Mega 生态技术白皮书](docs/whitepaper/main.pdf)（6 章 + 附录，`v1.5.0a0`）：dispatcher 在 CPU、CUDA 与 Vulkan 路径上开销均低于 1%；Vulkan 现已交付 **576** 条算子注册与 **302** 个 GLSL 计算着色器（25.7k 行）；Apple MPS 交付 **282** 条算子（38 个 `.mm` + 24 个 `.metal`）并在 CI 中维护性能底线（[`bench_mps_operator.py`](benchmark/bench_mps_operator.py)、[`mps-benchmark.yml`](.github/workflows/mps-benchmark.yml)）。CPU 融合回归指标较参考实现分别加速 **3.3×**（MSE 10k×64）、**2.8×**（MAE 10k×64）与 **26×**（Kendall tau-b, n=200）。pytest 套件共定义 <!-- tp-stats:tests-collected:begin -->19,300<!-- tp-stats:tests-collected:end --> 个测试函数。

## 核心架构与领域套件

| 核心模块 | 职责 |
| --- | --- |
| **`p10`** | C++20 核心引擎：128-bit 无锁分发器、C11/C++17 Stable ABI v1.0、统一 `VMMPhysicalChunkPool` + Tier-1 零拷贝虚拟整理、`cuBLASLt` 自动调优 GEMM、原生 `_grouped_mm` / `_scaled_grouped_mm`、CUTLASS SM86 2:4 稀疏 GEMM、原生分片归一化解码 GEMV 与向量化 norm/SwiGLU/CE、原生 CPU 服务算子与无锁线程池、322 条 `vmap` 规则、原生 CuTe FlashAttention（GQA/Varlen/Paged/ALiBi/softcap/零拷贝 `dQKV`）、cuSOLVER 复数线代、NCCL FP8/复数、原生 C++ `ProcessGroupHetero`（`HeteroDeviceAdapterV1` DMA ABI、1-RTT 分层 C2C、IB/RoCEv2 GPUDirect RDMA + UCX） |
| **`tpx`** | 独立自动微分引擎：显式 DAG、无锁单生产者/节点并行反向、即时释放激活、Compiled Autograd、302 算子嵌套前向 AD、`Function.jvp` / `Function.vmap` |
| **`graph & stax`** | 原生 C++20 `GraphCore` IR、PEP 523 `eval_frame`、`PyDict_Watch` 守卫、32 目标多 DSL 编译器、持久巨核 + Layer 0 原生分片解码提升、设备侧主动通信 `device_comm`（`SymmetricBuffer` / 融合 `GEMM+put+signal`）、CUDAGraph 克隆代价门控、`StageCheckpoint`、3 层静态分析、`SharedScratchArena`、PDL `ProgramDAG`、零 Python C11 `.play v2`、`tp-opt` |
| **`nn / ops.mega / serve`** | 现代 LLM 模块、`Module`、`DataLoader`、优化器（`AdamW`、`Lion`、`Muon`、`Adafactor`、`AdamWScheduleFree`、`LBFGS`）、13 个 Layer 0 `tensorplay.ops.mega` 原语、统一 `tp.accelerator.Graph()`、进程内 `tensorplay.serve.GraphRuntime`（CNN/Swin/ViT/5-D Conv3d VLM）、Hub v2 TOML `tensorplay.vision`、自定义算子与跨平台 `cpp_extension` |

内置领域栈，无需拼装第三方运行时：

- **`tensorplay.ao`**（[文档](docs/source/quantization.md)）：`Int4`/`Int8`/`Float8`/`NVFP4`/`MXFP4`/`MXFP8`/`NF4` 子类、延迟缩放 `Float8Linear`、GPTQ/SmoothQuant/AWQ/QAT、2:4 半结构化剪枝、`QuantizedKVCache`、融合 CUDA `AdamW8bit`/`AdamW4bit`。
- **`tensorplay.snn`**（[文档](docs/source/snn.md)）：融合 CPU/CUDA LIF/IF/PLIF/ALIF 内核、15 种原生替代梯度、多步 BPTT（CUDA ~31 Gspikes/s、CPU ~250 Mspikes/s）。
- **`tensorplay.quantum`**（[文档](docs/source/quantum.md)）：量子线路、变分 ansatz、局部 Kraus 噪声信道、Lindblad 动力学（`mesolve`/`sesolve`）、`param_shift` 梯度。
- **`tensorplay.lumen`**（[文档](docs/source/guide/lumen.md)）：积分梯度、DeepLIFT、LRP、SHAP、TCAV、稀疏自编码器、transcoder、归因图、logit lens、因果追踪。
- **`tensorplay.metrics`**（`test/metrics/`）：覆盖分类、回归、图像/AIGC、音频、文本、检索、标称与遥感的有状态/函数式指标套件，含融合双输入归约。

## Mega 生态

TensorPlay 是底层的 **Layer 0 核心底座**；**Mega 生态**严格收敛在**三个 Mega 产品仓**（`megaTrain`、`MegaInfer`、`megaRL`）内，以独立包边界实现四层无环隔离并在多种硬件家族上共享一套语义：

| 层级 | 项目 | 职责 |
| --- | --- | --- |
| **Layer 0 — 核心与编译图运行时** | **TensorPlay**（本仓库） | `p10`、`tpx`、**Stax Gen-3**（`dynamic=True`、`B>=1`）、13 个 `tensorplay.ops.mega` 原语、`tp.accelerator.Graph()`、`VMMPagedCache`/`SlabPagedCache`、进程内 `tensorplay.serve.GraphRuntime`、Hub v2 TOML `tensorplay.vision`、`.play v2` 零 Python C11 边缘运行时 |
| **Plane 0.5 — 可观测性** | **[tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)** | Prometheus/OTLP 链路追踪、结构化日志、SHA-256 `EvidenceLedger`、统一 `tp_observability.search` |
| **Mega 产品仓 1 — 推理与共享控制面** | **[MegaInfer](https://github.com/ohtensorplay/megainfer)** | 精简有状态 `TokenRuntime`（`src/megainfer/`：连续批处理、分页/前缀/量化 KV、多 LoRA、进程内嵌入 `GraphRuntime` 视觉塔）、共享 Rust `rust/control-plane/`（`/v1/vision/infer`、`/v1/graph/*`、Radix 缓存）、可选隔离 `recipes/`（`megainfer-recipes`：diffusion/embodied/physics/cua） |
| **Mega 产品仓 2 — 训练与独立模型包** | **[megaTrain](https://github.com/ohtensorplay/megatrain)** | 精简 `TrainRuntime`（`src/megatrain/`：唯一 `StepExecutor`、可组合 `ParallelPlan` + 1F1B `pipeline`、核心 `DCP` + HF `safetensors`、`BaseTrainer.for_vision`）、独立隔离 Layer 2 子包 `packages/mega-model/`（`mega_spec` + `mega_models`，零运行时依赖）、可选 `recipes/` |
| **Mega 产品仓 3 — RL 编排** | **[megaRL](https://github.com/ohtensorplay/megarl)** | 精简 `OrchestrationRuntime`（`src/megarl/`：异步策略版本控制、陈旧度准入、统一 `WeightDeltaStream` `MGWS` v1、`UnifiedRuntimeLifecycle`，复用 `megaTrain.StepExecutor` 与 `megaInfer/rust/control-plane`）、可选隔离 `recipes/`（`megarl-recipes`：10 篇 `dllm` 算法 + `rl_envs`） |
| **模型中心与格式** | **[MegaHub](https://mega.tensorplay.cn/)** · **[megatensors](https://github.com/ohtensorplay/megatensors)** | 开源模型与 Space 中心、`.mega` 检查点、`mega://` 流式分片、签名制品 |
| **编译与设备插件** | **[tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt)** · **[tensorplay-npu](https://github.com/ohtensorplay/tensorplay-npu)** · **[tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa)** · **[tensorplay-mlu](https://github.com/ohtensorplay/tensorplay-mlu)** · **[tensorplay-gcu](https://github.com/ohtensorplay/tensorplay-gcu)** | 完整 CNN/Swin/ViT/UNet TensorRT 下沉 + 基于 `PrivateUse1` 的树外设备后端，统一注册 Layer 0 `ops.mega`、`ACLGraph`/`MUSAGraph`、VMM 探测与 `GraphRuntime` |

完整生态地图：[**docs/ecosystem.zh.md**](docs/ecosystem.zh.md)（[English](docs/ecosystem.md)）。

## 测试、发布与社区

```bash
pytest test/ -q                          # 全量测试
pytest test/vulkan/test_vulkan.py -q     # 单个后端
ruff check .                             # 代码规范（配置见 pyproject.toml）
```

- **CI 矩阵**：Python 3.11–3.13，覆盖 Linux x86_64/aarch64（Ubuntu 24.04）、macOS arm64（含 MPS）、Windows x86_64；CUDA **`cu132`**（Linux & Windows）、ROCm **`rocm102`**（Linux）与海光 DCU **`dtk2610`**（Linux，`gfx928;gfx936;gfx938`，DTK 26.10 构建 + 导入冒烟）。详见 [`.github/workflows/`](.github/workflows/)。
- **发布机制**：[`version.txt`](version.txt) 为唯一版本来源。推送 `v主版本.次版本.0` tag 即自动将 CPU wheel 发布至 PyPI，并将 `cu132` / `rocm102` / `dtk2610` wheel 发布至 GitHub Release 与 PEP 503 索引。详见 [RELEASE.md](RELEASE.md)。
- **参与贡献**：[CONTRIBUTING.md](CONTRIBUTING.md) · [新人指南](docs/newcomers.md) · [白皮书](docs/whitepaper/main.pdf) · [技术博客](docs/blogs/00-index.md) · [Discord](https://discord.gg/u6T5e2kGJm) · [Issues](https://github.com/bluemoon-o2/TensorPlay/issues) · `feedback@tensorplay.org`
- **AI 文档**：[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/bluemoon-o2/TensorPlay) — 自动索引的代码库问答与架构导览
- **许可证**：[Apache 2.0](LICENSE)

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
            <strong><a href="https://github.com/ohtensorplay">ohtensorplay</a></strong> —— 面向 AI 构建者的开放工具与基础设施。<br>
            <sub>其他依赖：<a href="https://numpy.org/">NumPy</a> · <a href="https://www.sympy.org/">SymPy</a> · <a href="https://github.com/tensorflow/tensorboard">TensorBoard</a> · <a href="https://python-pillow.org/">Pillow</a> · <a href="https://github.com/pybind/pybind11">pybind11</a></sub>
        </td>
    </tr>
</table>
