<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/metax-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/metax-lockup.svg">
    <img src="images/metax-lockup.svg" alt="MetaX 沐曦" width="380">
  </picture>
</p>

<h1 align="center">沐曦 MetaX（HPCC / MACA）全栈后端</h1>

<div align="center">
  <p>
    <strong>面向沐曦曦云 GPU 的生产级全栈 AI 计算基础设施——一套运行时贯通 <a href="https://github.com/bluemoon-o2/TensorPlay">TensorPlay</a>、<a href="https://github.com/ohtensorplay/megainfer">MegaInfer</a>、<a href="https://github.com/ohtensorplay/megatrain">megaTrain</a> 与 <a href="https://github.com/ohtensorplay/megarl">megaRL</a>。</strong>
  </p>
  <p>
    <a href="./metax.md">EN</a> ·
    <a href="./metax.zh.md"><strong>中文</strong></a> ·
    <a href="#核心成果一览">核心成果</a> ·
    <a href="#全栈架构">全栈架构</a> ·
    <a href="#c550-mega-生态端到端实测">Mega 生态实测</a> ·
    <a href="#核心算子编译器与多卡实测c550">算子与多卡</a> ·
    <a href="#快速开始与源码构建">构建与发包</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/MetaX-C550%20%7C%20C500-23347A?style=flat-square&labelColor=11B5D1" alt="MetaX C550 | C500">
    <img src="https://img.shields.io/badge/HPCC-3.8.2.5-23347A?style=flat-square&labelColor=11B5D1" alt="HPCC 3.8.2.5">
    <img src="https://img.shields.io/badge/MACA-3.3.0-23347A?style=flat-square&labelColor=11B5D1" alt="MACA 3.3.0">
    <img src="https://img.shields.io/badge/验收通过-24%2F24-059669?style=flat-square&labelColor=23347A" alt="验收通过 24/24">
    <img src="https://img.shields.io/badge/libp10.so-223.5%20MB-059669?style=flat-square&labelColor=23347A" alt="libp10.so 223.5 MB">
  </p>
</div>

---

## 核心成果一览

TensorPlay 采用**树内零分叉集成（`-DUSE_METAX=ON`）**，将完整的 CUDA C++20 引擎与内核体系直接编译至 **沐曦 C550（Mars X203，HPCC 3.8.2，`htcc`，`htcore1002`）** 与 **沐曦 C500（MACA 3.3.0，`mxcc`，`xcore1000`）**，对外保持完全一致的 `"cuda"` 设备接口。基础算子、`stax` 图编译器、`MegaInfer` 推理服务、`megaTrain` 全参/LoRA 训练与 `megaRL` 强化学习后训练均共享同一套内核与内存语义。

| 维度 | 沐曦 C550（64 GB HBM2e, BF16）实测成绩 | 对比基准与硬件遥测 |
| --- | --- | --- |
| **`MegaInfer` Qwen3-0.6B 在线推理** | **11/11 全指标反超**——冷启动 **11.50 s**、Prefill **85,580 tok/s**、Decode `B=256` 纯解码 **15,869 tok/s** / E2E **11,144 tok/s**、贪心 100% 比特级一致 | 对比 `vllm 0.28.0 + vllm-mars`：冷启动快 **13.76×**、Prefill 快 **+26.6%**、全批大小 E2E 快 **+10%–+48%**、纯解码快 **+26%–+65%** |
| **`MegaInfer` Qwen3-8B 芯片打满** | `B=1` 有效显存带宽 **1,413.7 GB/s（94.2% HBM2e 峰值）**（**86.1 tok/s**，420W）；`B=8×2048` Prefill **215.2 TFLOP/s（79.7% 算力峰值）**（423W，97% util） | 冷启动快 **8.33×**（`20.05 s` vs `166.99 s`）；`B=1/4/16` 反超 `vllm-mars`，`B=32` 达 `99.8%`，`B=64` 达 **99% GPU 利用率** |
| **`megaTrain` 融合 CE + GQA `with_lse`** | `Qwen3-0.6B` 无 ckpt 16K **19,948 tok/s**；`Qwen3-4B` 全参 **3,742 tok/s（115.6 TF HFU）**；`Qwen3-8B` LoRA **132.3 TF HFU（49.0% 峰值）** | 151k 词表下原生 `_fused_ce_fwd`/`_bwd_inplace` 直省 **~10.6 GB 峰值显存**；GQA 单次前向反向（误差 `0.00000`，提速 **1.19×**） |
| **`megaRL` GRPO 全闭环** | ARM64 C550 端到端通过：`MegaInfer` 采样（16 轨迹 / 732 tok）→ 数学验证（`0.375`）+ GRPO 优势 → `megaTrain` LoRA 策略更新（**512.5 ms**） | 内置可移植纯 Python 回退层，无 Rust 工具链开箱即用；导出适配器可直接热加载至 `MegaInfer` |
| **核心算子、FP8 与多卡互联** | **270.8 TF** FP16 GEMM · **193.9 TF** FP8 块级 `_scaled_mm` · SDPA 快 **2.26×** · 编译 RMSNorm 快 **1.47×** · 2× MarsLink HCCL `all_reduce` **43.91 GB/s** | **24/24** 后端验收全绿；`--offload-compress` 将 `libp10.so` 压缩 **10×**（`2.24 GB → 223.5 MB`）；2× C550 DDP 与双卡 `VMMArena` 验证通过 |
| **Stax Gen-3 持久化 Megakernel 与多 DSL** | 真实 28 层 `Qwen3-0.6B` 解码 **211.8 tok/s（10.84×）** BF16 / **195.5 tok/s（10.01×）** Paged-KV W4A16；`MiniCPM5-15B` 160 专家 Top-16 MoE **188.8 us（23.27×，570 GB/s）** / **178.4 us（24.63×）** W4A16 | C550 + ARM64 实机 **23/23** 全绿；64-lane `num_warps=2` 128-bit `v8i16` 满宽加载、编译后 `n_regs` 防死锁准入、`hcfatbin+llir` 静态分析、`TileLang 0.1.9+hpcc` 实机直跑、ARM64 零 Python C11 `.play v2`（`0.00e+00`） |

---

## 全栈架构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/metax/metax-c550-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/metax/metax-c550-architecture-light.svg">
    <img src="images/metax/metax-c550-architecture-light.svg" alt="TensorPlay Mega 沐曦全栈架构图" width="100%">
  </picture>
</p>

### 为什么选择树内集成（零分叉、统一 `"cuda"` 接口）

与使用非 CUDA 运行时、通过 `PrivateUse1` 树外插件接入的加速器不同，沐曦 HPCC 与 MACA 协议栈提供了完整的类 CUDA 设备编译器（`htcc` / `mxcc`）及 `tools/cu-bridge` 兼容层。通过 `-DUSE_METAX=ON` 在树内直接集成带来三项根本优势：

1. **复用全部 CUDA 内核并面向 64-lane Wavefront 深度调优**：逐元素、归约、排序、Top-K、量化 GEMM 与归一化内核直接复用 `p10/src/backend/cuda/` 源码，以 `TP_WARP_SIZE=64`、全带宽向量化 `StreamingAccess.cuh` 及无分支 `BFloat16` RNE 转换编译执行。
2. **关键路径直连沐曦原生库**：注意力直连 `libhcFlashAttn.so`（`mha_fwd_kvcache` 分页 split-KV 解码、`mha_varlen_fwd` 变长分页预填充、GQA `with_lse` 单次前向反向）；矩阵乘直连 `libhcblas`/`libhcblasLt`；MoE 分组矩阵乘直连 `libhctlassEx`；多卡通信与性能分析分别直连 `libhccl` 与 `libhcpti`。
3. **上层生态零改动迁移**：模型代码、`MegaInfer`、`megaTrain` 与 `megaRL` 均保持标准 `"cuda"` / `tensorplay.cuda` 写法，在 NVIDIA、AMD ROCm 与沐曦硬件间无缝切换。

```python
import tensorplay as tp

x = tp.randn(4096, 4096, device="cuda", dtype=tp.bfloat16)  # 保持统一 "cuda" 接口
y = (x @ x).relu()
print(tp.cuda.get_device_name(0), tp.version.metax_stack, tp.version.metax)
```

---

## C550 Mega 生态端到端实测

以下数据全部实测于同一台 **单卡沐曦 C550（Mars X203，64 GB HBM2e，峰值带宽 1,500 GB/s，BF16 峰值 270 TFLOP/s，450W TDP，`aarch64`，HPCC 3.8.2.5）**，全程开启 `ht-smi` 实时硬件遥测，对比基线为同卡官方 **`vllm 0.28.0 + vllm-mars`**（独立进程、相同权重与相同提示词）。

### 1. `MegaInfer` — 真实 `Qwen3-0.6B` 服务实测（11/11 全面反超 `vllm-mars`）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/metax/metax-c550-qwen3-06b-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/metax/metax-c550-qwen3-06b-light.svg">
    <img src="images/metax/metax-c550-qwen3-06b-light.svg" alt="Qwen3-0.6B 端到端推理：MegaInfer 对比 vLLM-Mars" width="100%">
  </picture>
</p>

模型权重为 Moark 官方仓库 `hf-models/Qwen-Qwen3-0.6B`（28 层，`H=1024`，16Q:8KV GQA，`D=128`，QK-Norm，词表 `151,936`，BF16）。Decode 扫描固定 `prompt=256`、`output=128`、贪心采样，开启 CUDA Graph 全桶 `(1..256)`、`decode_chunk_steps=8`、`mixed_prefill_chunk_size=16384` 与 `emit_engine_events=False`。

| 测试项 | `vllm 0.28.0 (vllm-mars)` | `MegaInfer` (TensorPlay) | 相对 `vllm-mars` 提升 |
| --- | ---: | ---: | ---: |
| **冷启动耗时**（加载 + KV 池 + CUDA Graph 捕获） | 158.21 s | **11.50 s** | **快 13.76×** |
| **贪心复现一致性**（3 组中英代码提示词） | — | **100% 比特级一致 (3/3)** | 完全确定性 |
| **Prefill `B=4×2048`**（8,192 tok） | 67,622 tok/s | **85,580 tok/s**（95.7 ms） | **+26.6%** |
| **Prefill `B=8×2048`**（16,384 tok） | 78,406 tok/s | **85,003 tok/s**（192.8 ms） | **+8.4%** |
| **Decode `B=1`**（E2E / 纯解码） | 266.0 tok/s | **393.8 / 435.2 tok/s**（2.30 ms TPOT） | **+48.0% E2E / +63.6% Pure** |
| **Decode `B=4`**（E2E / 纯解码） | 957.1 tok/s | **1,355.7 / 1,489.6 tok/s**（2.69 ms TPOT） | **+41.6% E2E / +55.6% Pure** |
| **Decode `B=16`**（E2E / 纯解码） | 2,847.7 tok/s | **4,180.3 / 4,712.7 tok/s**（3.40 ms TPOT） | **+46.8% E2E / +65.5% Pure** |
| **Decode `B=32`**（E2E / 纯解码） | 4,475.1 tok/s | **6,090.7 / 7,053.1 tok/s**（4.54 ms TPOT） | **+36.1% E2E / +57.6% Pure** |
| **Decode `B=64`**（E2E / 纯解码） | 6,241.0 tok/s | **6,882.1 / 7,882.4 tok/s**（8.12 ms TPOT） | **+10.3% E2E / +26.3% Pure** |
| **Decode `B=128`**（E2E / 纯解码） | 7,968.2 tok/s | **10,283.1 / 13,099.3 tok/s**（9.77 ms TPOT） | **+29.1% E2E / +64.4% Pure** |
| **Decode `B=256`**（E2E / 纯解码） | 9,631.4 tok/s | **11,143.8 / 15,868.7 tok/s**（16.13 ms TPOT） | **+15.7% E2E / +64.8% Pure** |

### 2. `Qwen3-8B` 芯片打满、`megaTrain` 训练加速与 `megaRL` GRPO 闭环

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/metax/metax-c550-8b-and-train-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/metax/metax-c550-8b-and-train-light.svg">
    <img src="images/metax/metax-c550-8b-and-train-light.svg" alt="Qwen3-8B 硬件饱和度与 MegaTrain / MegaRL 实测" width="100%">
  </picture>
</p>

#### `MegaInfer` — `Qwen3-8B`（36 层，`H=4096`，32Q:8KV，`D=128`，16.38 GB BF16）

| 测试项 | `vllm 0.28.0 (vllm-mars)` | `MegaInfer` (TensorPlay) | 硬件遥测（`ht-smi`）与对比 |
| --- | ---: | ---: | --- |
| **冷启动耗时** | 166.99 s | **20.05 s** | **快 8.33×**（6/6 Graph 桶全部捕获） |
| **Prefill `B=4×2048`** | 14,446 tok/s | **13,424 tok/s**（211.3 TF） | 78.3% BF16 峰值 · 92% util · 368W |
| **Prefill `B=8×2048`** | 14,583 tok/s | **13,670 tok/s**（215.2 TF） | **79.7% BF16 峰值 · 97% util · 423W / 450W TDP** |
| **Decode `B=1`**（E2E / 纯解码） | 76.7 tok/s | **81.0 E2E / 86.1 Pure**（11.62 ms） | **1,413.7 GB/s（94.2% HBM2e 峰值）· 420W（+12.3%）** |
| **Decode `B=4`**（E2E / 纯解码） | 291.0 tok/s | **302.8 E2E / 324.5 Pure**（12.33 ms） | **1,342.6 GB/s（89.5% HBM2e）· 398W（+11.5%）** |
| **Decode `B=16`**（纯解码） | 1,091.6 tok/s | **1,144.9 tok/s**（13.98 ms） | **1,220.8 GB/s（81.4% HBM2e）· 94% util（+4.8%）** |
| **Decode `B=32`**（纯解码） | 1,994.1 tok/s | **1,990.3 tok/s**（16.08 ms） | **1,103.4 GB/s · 92% util · 350W（达 vLLM 99.8%）** |
| **Decode `B=64`**（纯解码） | 3,333.9 tok/s | **3,261.0 tok/s**（19.63 ms） | **973.2 GB/s · 99% GPU util · 385W** |
| **Decode `B=128`**（纯解码） | 4,892.5 tok/s | **4,163.4 tok/s**（30.74 ms） | **98% GPU util · 398W** |

#### `megaTrain` 与 `megaRL` — 全参 SFT、LoRA、热加载推理与 GRPO 闭环

| 训练 / RL 任务（1× C550 64 GB, BF16） | tok/step | 吞吐 | MFU / HFU | 峰值显存 | 收敛 / 状态 | `ht-smi` 峰值 |
| --- | ---: | ---: | --- | ---: | --- | --- |
| `Qwen3-0.6B` 全参 Eager（融合 CE，**无 ckpt**） | 16,384 | **19,948 tok/s** | 59.8 / 59.8 TF | 42.14 GB | Loss `7.72 → 1.97` | **95% / 341W** |
| `Qwen3-0.6B` 全参 GradCkpt（GA=2） | 32,768 | **13,297 tok/s** | 44.5 / 56.2 TF | **20.82 GB** | Loss **`10.99 → 0.001`** | 93% / 326W |
| `Qwen3-0.6B` LoRA r=16 → **导出 → `MegaInfer` 热加载** | 16,384 | **13,466 tok/s** | 29.0 / 41.2 TF | 40.67 GB | 训推闭环 **PASS** | **97% / 323W** |
| `Qwen3-4B` 全参 GradCkpt（GA=2，融合 CE + GQA LSE） | 8,192 | **3,236 tok/s** | 76.4 / 99.9 TF | **46.65 GB**（省 10.65 GB） | Loss `327 → 151` | 87% / 332W |
| `Qwen3-4B` 全参 GradCkpt（**16K**，GA=2） | 16,384 | **3,742 tok/s** | **88.4 / 115.6 TF (42.8%)** | **58.01 GB** | Loss **`178.9 → 7.30`** | **92% / 368W** |
| `Qwen3-8B` LoRA r=16 GradCkpt（GA=2，融合 CE + GQA LSE） | 8,192 | **2,443 tok/s** | 78.8 / 116.0 TF | **30.90 GB**（省 10.60 GB） | Loss `12.0 → 8.28` | 90% / 368W |
| `Qwen3-8B` LoRA r=16 GradCkpt（**16K**，GA=2） | 16,384 | **2,787 tok/s** | **89.9 / 132.3 TF (49.0%)** | **45.09 GB** | Loss **`7.48 → 0.30`** | **93% / 381W** |
| `Qwen3-8B` LoRA r=16 **Eager（无 ckpt）** | 4,096 | **2,780 tok/s** | **89.7 TF 纯 MFU (33.2%)** | **45.08 GB** | Loss **`0.174 → 0.021`** | **93% / 379W** |
| **`megaRL` GRPO 全闭环**（`Qwen3-0.6B`，ARM64） | 16 轨迹 | 732 tok / 12.7 s 采样 | 512.5 ms LoRA 更新 | 单卡轻松运行 | `mean_reward=0.375`, `loss=5.5e-4`, 导出 LoRA **PASS** | 验证通过 |

### 3. Stax Gen-3 持久化 Megakernel、`TileLang 0.1.9+hpcc` 与 ARM64 `.play v2` 实机闭环（C550）

完整 Stax Gen-3 套件（`test/stax/test_stax_nextgen.py`，**23/23 全部通过，48.2 s**）已在真实沐曦 C550（`Mars X203`，104 SM，`warp_size=64`，`131072 regs/SM`）+ ARM64（`aarch64`）实机上端到端验证：

- **64-lane 满宽向量化与编译后防死锁准入**：`_default_num_warps(target, 128)` 在 C550 上自动选用 `num_warps=2`（`2×64 = 128` 线程/CTA），解锁 **100% 128-bit `@llvm.htc.ldg.predicator.v8i16` 满宽加载**（`Qwen3-0.6B` `ld128=13, spills=0`）并翻倍 SM 驻留波次；`_admit_and_launch_persistent_kernel` 在首次启动前读取实编 `n_regs`/`shared` 并经 `ProgramDAG` 重验，彻底杜绝协作网格屏障死锁。
- **HPCC 二进制静态分析与多 DSL 直跑**：`stax analyze` 原生解析 `hcfatbin+llir`（`@llvm.htc.ldg.*`、`@llvm.htc.barrier` 与硬件 `n_regs`/`n_spills`），`TileLangKernelProvider` 原生驱动 `TileLang 0.1.9+hpcc`（`target="auto" -> hpcc`）直接在 TensorPlay 张量上运行 BF16 GEMM 与融合 SwiGLU。

| Stax Gen-3 实机测试项（C550 + ARM64） | 实测延迟 / 吞吐 | 相对 Eager 加速 | 硬件审计与精度验证 |
| --- | ---: | ---: | --- |
| **真实 28 层 `Qwen3-0.6B` 解码 — Stax Mega 1L×28 BF16**（`pos=255`） | **4.721 ms · 211.8 tok/s** | **快 10.84×**（28 vs 392 次发射） | `ctas=416, warps=2, regs=198, spills=0, ld128=13, rel_err=3.38e-3` |
| **真实 28 层 `Qwen3-0.6B` 解码 — Stax Paged-KV W4A16**（`pos=255`） | **5.116 ms · 195.5 tok/s** | **快 10.01×**（28 次发射） | `ctas=416, warps=2, regs=160, spills=0, ld128=9, rel_err=3.29e-3` |
| **真实 28 层 `Qwen3-0.6B` 解码 — Stax Mega 4L×7 BF16**（`pos=255`） | **6.797 ms · 147.1 tok/s** | **快 7.53×**（仅 7 次发射） | `ctas=312, warps=2, 3 波/SM` 自动准入 |
| **真实 `Qwen3-0.6B` L0 解码 MLP（`B=1` BF16 / W4A16 / FP8 / `B=8` TC）** | **87.7 / 90.1 / 92.8 / 78.2 us** | **4.10× / 3.99× / 3.87× / 5.29×** | 单层最高 **241.3 GB/s**（`H=1024, I=3072`） |
| **`MiniCPM5-15B-A2.5B` 稀疏 MoE（`160E/Top16 + 共享专家`）— BF16 / W4A16** | **188.8 us / 178.4 us**（单发射） | **快 23.27× / 24.63×** | BF16 **570.0 GB/s** · 均 **`spills=0`** · `rel_err=3.55e-3` |
| **实机 `TileLang 0.1.9+hpcc` 与 `fused_swiglu_gemm`**（`M=1024`） | 原生 `hpcc` 后端执行 | 端到端通过 | `rel_err=6.45e-3`，零外部框架依赖 |
| **ARM64 NEON 端侧 `Q4_0` + 零 Python C11 `.play v2`**（`Qwen3-0.6B` L0） | **0.367 ms**（FP32 `0.672 ms`） | **快 1.83× · 体积缩 6.40×** | `5.62 MB`，`zero_copy_mmap=1`，**位精确 `0.00e+00`** |

---

## 核心算子、编译器与多卡实测（C550）

同卡实测（`Mars X203`，`aarch64`，HPCC 3.8.2.5，`allow_tf32=True`），独立进程对比厂商参考构建（`2.10.0+mars3.8.2.2`）：

| 算子 / 子系统 | TensorPlay | 厂商参考构建 | 对比结论 |
| --- | ---: | ---: | --- |
| `relu / exp / sigmoid / gelu` f32（`16M`） | **0.093–0.095 ms (1,414–1,436 GB/s)** | 0.094–0.096 ms (1,399–1,429 GB/s) | **快 1.01×** |
| `sum / mean / max` f32（`16M`） | **0.054–0.055 ms (1,215–1,237 GB/s)** | 0.059–0.060 ms (1,113–1,134 GB/s) | **快 1.09×** |
| `softmax` f32（`4096×4096`） | **0.101 ms (1,331 GB/s)** | 0.101 ms (1,329 GB/s) | **持平（1.00×）** |
| `mm` f32 (TF32) / f16（`4096×4096`） | **1.289 ms (106.7 TF) / 0.508 ms (270.8 TF)** | 1.288 ms / 0.507 ms | **持平（打满 100% 峰值）** |
| `conv2d` f32 / f16（`8×64×56×56 k3`） | **0.127 / 0.133 ms (14.56 / 13.93 TF)** | 0.139 / 0.148 ms (13.29 / 12.53 TF) | **快 1.09× / 1.11×** |
| `sdpa` f16 / bf16（`2×8×1024×64`） | **0.087 / 0.087 ms (49.64 / 49.58 TF)** | 0.195 / 0.197 ms (22.03 / 21.80 TF) | **快 2.24× / 2.26×** |
| GQA `sdpa` 前反向 bf16（`2×32/8×2048×128`） | **2.449 ms（`with_lse`，误差 `0.00000`）** | 2.908 ms（重算前向） | **快 1.19×** |
| `_scaled_mm` FP8 E4M3→BF16 tw / blk（`4096`） | **0.715 / 0.709 ms (192.2 / 193.9 TF)** | 报错（`CUBLAS_STATUS_INVALID_VALUE`） | **较软件 FP8 快 5.2×；参考构建失败** |
| `stax` 编译 `(a+b).relu()*2`（`16M`） | **0.138–0.140 ms (2.40×–2.42×)** | 0.141 ms (2.30×) | **更快** |
| `stax` 编译 `RMSNorm`（`4096×4096` bf16） | **0.093–0.107 ms (5.05×–6.31×)** | 0.137 ms (3.95×) | **快 1.28×–1.47×** |
| `stax` 编译 BF16 LLM Decoder Layer（`8192` tok, GQA 32/8） | **12.849 ms（638k tok/s，0 图断）** | 12.988 ms（631k tok/s，发生图断） | **更快且零图断** |
| **双卡 C550 MarsLink HCCL**（`64 MB all_reduce`） | **43.91 GB/s 总线带宽** | — | `hcclCommSplit`、DDP 与双卡 `VMMArena` 全通过 |

`benchmark/validate_metax_backend.py --device cuda` 在 C550 上 **24/24** 全部通过。

---

## 算子能力与兼容性矩阵

| 能力域 | `-DUSE_METAX=ON` 实现状态 |
| --- | --- |
| **逐元素、激活与归约** | 共享 CUDA 源码经 `htcc`/`mxcc` 以 `TP_WARP_SIZE=64` 编译；向量化 `StreamingAccess.cuh`、多 CTA 自复位 `flat_global_reduce_kernel`、无分支 `BFloat16` RNE 转换、`__expf` + 16-bit `exp_cache` Softmax、原生 `relu.out` |
| **BLAS（`mm` / `addmm` / `bmm` / `_scaled_mm`）** | 经 cuBLAS 兼容头调用 `hcblas`/`mcblas` 与 `hcblasLt`（TF32、FP16/BF16 达 270.8 TF、FP8 TensorWise / RowWise / DeepSeek `1×128 × 128×128` 块级缩放达 192–194 TF，W600/C600 自动适配原生 `hcblasLt` scale 布局） |
| **Transformers 注意力** | 原生 FlashAttention v2（`libhcFlashAttn.so` / `SdpaMetax.cpp`）：FP16/BF16 前反向、零拷贝 BHSD/BSHD、GQA/MQA 单次前向 `with_lse` 反向、causal、softcap、滑动窗口、ALiBi、变长 `mha_varlen_fwd` 及专用分页 split-KV 解码 `mha_fwd_kvcache`；FP32 自动回退 `SdpaComposed.cpp` |
| **Grouped GEMM 与量化 GEMM** | 零拷贝 `libhctlassEx.so`（`GroupedGemmMetax.cpp`）加速 MoE 分组矩阵乘 + 64-wave `QuantGemmKernels.cu`（INT8/INT4 仅权重量化与 W8A8） |
| **卷积与归一化** | 共享 v7/v8 内核对接 `hcdnn`/`mcdnn`（`CudnnFrontendCompat.h` 自动缓存回退至 TF32 自调优描述符路径） |
| **图编译（`stax` Gen-3）** | `tp.compile` 对接沐曦 64-lane Triton 后端（自动设置 `HPCC_PATH=/opt/hpcc`）与实机 `TileLang 0.1.9+hpcc`；支持自动持久化 Megakernel 抬升（`stax.megakernel=True`）、编译后 `n_regs` 防死锁准入、`num_warps=2` 128-bit `v8i16` 加载与 `hcfatbin+llir` 静态分析 |
| **CUDA Graph 捕获与回放** | 支持完整捕获、实例化、回放及设备端自循环解码（`MegaInfer` 实测 `B=1..256` 9/9 桶 0 失败）；CUDA ≥ 12.4 条件节点按版本门控拒绝 |
| **多卡集合通信** | `USE_NCCL=ON` 时 `ProcessGroupNCCL` 链接 `libhccl.so`（HPCC 2.16.5）或 `libmccl.so`（MACA），支持 `all_reduce` / `all_gather` / `reduce_scatter` / `all_to_all` / `hcclCommSplit` / `hcclMemAlloc` / P2P 与 `DistributedDataParallel` |
| **虚拟显存与跨进程 IPC** | 支持 2 MiB 粒度 CUDA VMM（`expandable_segments:True`、`tp.cuda.VMMArena`）及 Linux 跨进程张量/事件 IPC |
| **性能分析** | `ProfilerCupti.cpp` 自动加载 `libhcpti.so` / `libmcpti.so`，通过 `tensorplay.profiler` 输出算子与内核级耗时 |

### 平台兼容性

| 组件 | 沐曦 C550 / Mars X203（HPCC） | 沐曦 C500（MACA） |
| --- | --- | --- |
| **集成方式** | 树内后端（`USE_METAX=ON`） | 树内后端（`USE_METAX=ON`） |
| **验证 SDK** | HPCC 3.8.2.5（`/opt/hpcc`） | MACA 3.3.0（`/opt/maca`） |
| **目标架构 / 编译器** | `htcore1002` · `htcc`（`--offload-compress`） | `xcore1000` · `mxcc` |
| **核心厂商库** | `libhcFlashAttn`、`libhctlassEx`、`libhcblas/Lt`、`libhcdnn`、`libhccl` 2.16.5、`libhcpti` | `libmcblas`、`libmcdnn`、`libmccl`、`libmcpti` |
| **`libp10.so` 体积** | **223.5 MB**（`--offload-compress` + 精简 `CUDALoops`，缩减 10×） | ~2.24 GB（未压缩） |
| **多卡验证** | 2× Mars X203（MarsLink `HT`，43.91 GB/s `all_reduce`，DDP，双卡 VMM） | 单卡验证通过 |

---

## 快速开始与源码构建

### 环境要求

- 沐曦 C550 / Mars X203（`ht-smi`，HPCC SDK ≥ 3.8.2，位于 `/opt/hpcc`）或 C500（`mx-smi`，MACA SDK ≥ 3.3.0，位于 `/opt/maca`），已解压 `tools/cu-bridge`
- CMake ≥ 3.18、Ninja、C++20 宿主编译器（推荐安装 `ccache` 4.x 加速增量构建）

```bash
# cmake/LoadMACA.cmake 自动识别当前 SDK：
export HPCC_PATH=/opt/hpcc               # C550 / Mars X203（默认架构 htcore1002）
# export MACA_PATH=/opt/maca             # C500（默认架构 xcore1000）
# export TP_MACA_DEVICE_ARCH=htcore1002  # 可选：手动指定设备架构

cmake -S . -B build-metax -G Ninja \
  -DUSE_METAX=ON -DCMAKE_BUILD_TYPE=Release
ninja -C build-metax -j 6 p10
ninja -C build-metax -j 6 _C

# 运行 24 项后端验收套件：
python3 benchmark/validate_metax_backend.py --device cuda
```

> **构建工程说明**：设备编译任务通过按物理内存（`TP_MACA_MB_PER_JOB=3072`）与 Linux cgroup 配额自动限流的 Ninja 任务池 `tp_maca_device`（可用 `TP_MACA_JOBS=<n>` 覆盖）并行调度；默认开启 `TP_MACA_USE_CCACHE=ON`（`CCACHE_COMPILERCHECK=content`）与 `TP_MACA_OFFLOAD_COMPRESS=ON`（自动探测 `--offload-compress`，将 `libp10.so` 从 ~2.24 GB 压缩至 **223.5 MB**）。

### 构建与发布 Wheel

```bash
# C550 / HPCC 3.8.2 (aarch64)
export HPCC_PATH=/opt/hpcc PATH=/opt/hpcc/htgpu_llvm/bin:$PATH
export TENSORPLAY_BUILD_VERSION=1.5.0+hpcc382
export TENSORPLAY_BUILD_NUMBER=1
export SKBUILD_BUILD_DIR=build-metax
export SKBUILD_CMAKE_DEFINE="USE_CUDA=OFF;USE_METAX=ON;USE_MPI=OFF"
python -m build --wheel --no-isolation --outdir dist
```

`tensorplay/version.py` 会记录 `tp.version.metax`、`tp.version.metax_arch`、`tp.version.metax_stack`（`"hpcc"` 或 `"maca"`）及 cu-bridge CUDA 兼容版本 `tp.version.cuda`；`tools/build_simple_index.py` 原生支持 `+hpcc*`、`+maca*` 与 `+mars*` 版本标签。

### 性能分析

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
```

---

## 许可协议

遵循本仓库统一的 Apache License 2.0 许可协议。

*MetaX、曦云与沐曦为沐曦集成电路（上海）股份有限公司商标。本项目为独立开源实现，与沐曦官方无隶属或背书关系；页面顶部标识仅用于指代所支持的硬件平台。*
