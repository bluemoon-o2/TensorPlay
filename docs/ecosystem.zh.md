# TensorPlay Mega 生态

<p>
  <a href="./ecosystem.md"><strong>EN</strong></a> ·
  <a href="./ecosystem.zh.md"><strong>中文</strong></a> ·
  <a href="https://www.tensorplay.cn/zh-CN/">官网</a> ·
  <a href="https://www.tensorplay.cn/docs/">文档</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

> **轻装上阵，直抵前沿。**
> 一套编译与显存底座 + 按执行物理拆分的极简运行时 + 数据驱动的声明式模型；严格收敛在**三个 Mega 产品仓**（`megaTrain`、`MegaInfer`、`megaRL`）内实现四层无环包隔离。

TensorPlay 是整个无环、跨硬件 AI 生态的 **Layer 0 底座**。上层运行时不再各自复制张量引擎、重写硬件核或互相循环依赖，而是统一落在同一套张量运行时、分发器、自动微分、编译器与标准加速原语之上。

本文介绍这套栈中可自行部署的分层与对应开源仓库。托管服务见 [tensorplay.cn](https://www.tensorplay.cn/zh-CN/)、[MegaHub](https://mega.tensorplay.cn/) 与 [download.tensorplay.cn](https://download.tensorplay.cn/)。

## 四层无环架构（严格 3 个 Mega 产品仓）

```mermaid
flowchart TB
    L3["Layer 3 · 可选隔离配方包\nmegaTrain/recipes · megaInfer/recipes（megainfer-recipes）· megaRL/recipes（megarl-recipes）"]
    L2["Layer 2 · 独立隔离模型与契约子包\nmegaTrain/packages/mega-model（纯 stdlib mega_spec + 纯 nn.Module mega_models；零运行时依赖）"]

    subgraph L1["Layer 1 · 按执行物理拆分的极简运行时"]
      GR["GraphRuntime（tensorplay.serve）\n无状态/空间图：CNN · Swin · ViT · 5D Conv3d VLM · DiT"]
      TR["MegaInfer（src/megainfer · TokenRuntime）\n有状态序列：LLM · MoE · GDN · 连续批处理 · Radix KV"]
      TN["megaTrain（src/megatrain · TrainRuntime）\nStepExecutor · ParallelPlan · DCP · 视觉与大模型训练"]
      RL["megaRL（src/megarl · OrchestrationRuntime）\n异步 RL · WeightDeltaStream · UnifiedRuntimeLifecycle"]
    end

    subgraph P05["Plane 0.5 · 共享控制面与可观测性"]
      CP["megaInfer/rust/control-plane（Rust 5 Crates）\nprotocol · observability · radix · router · gateway（/v1/vision/infer, /v1/graph/*）"]
      OBS["tensorplay-observability\nPrometheus · OTLP · EvidenceLedger · tp_observability.search"]
    end

    L0["Layer 0 · TensorPlay 核心底座\np10 · tpx · Stax Gen-3（dynamic=True, B>=1）· ops.mega（13 原语）· accelerator.Graph · VMM/Slab KV · .play v2 C11 · Hub v2 视觉"]
    HW["硬件与编译插件\nCUDA · ROCm · MetaX · CoreX · DCU · MPS · Vulkan · tensorplay-tensorrt · NPU · MUSA · MLU · GCU"]

    L3 --> L2
    L3 --> L1
    L1 --> L2
    RL --> TR
    RL --> TN
    TR --> GR
    L1 --> P05
    L2 --> L0
    L1 --> L0
    L0 --> HW
```

### 四条架构铁律

1. **三仓收敛 + 严格无环包边界。** 无需膨胀出额外 Mega 仓库，在既有 3 个产品仓内以独立包边界强制隔离：
   - `megaTrain/packages/mega-model/`（`mega_spec` + `mega_models`）仅依赖 Layer 0（`tensorplay`）与 Python 标准库，绝不反向依赖 `megatrain` / `megainfer` / `megarl`。
   - 核心运行时（`megaInfer/src/megainfer/`、`megaTrain/src/megatrain/`、`megaRL/src/megarl/`）禁止内部循环导入，且严禁导入外置 `recipes/` 可选包（`megainfer-recipes`、`megarl-recipes`）。
2. **按执行物理拆分，而不是按模态割裂。**
   - **有状态序列物理**（变长连续批处理、常驻分页/Radix KV 与线性循环状态、多 LoRA、投机解码）归属 **`MegaInfer`**（`src/megainfer/`）。
   - **无状态与定步长空间张量图物理**（CNN、ConvNeXt、Swin、独立 ViT、5-D Conv3d VLM 视觉塔、扩散单步去噪、具身/物理算子头）归属 **`tensorplay.serve.GraphRuntime`**；`MegaInfer` 进程内直接嵌入它实现零拷贝 VLM 视觉编码，独立视觉服务则挂载到 `megaInfer/rust/control-plane/` 网关（`/v1/vision/infer`、`/v1/graph/*`）。
3. **硬件适配收敛到 Layer 0。** 13 个标准加速原语（`tensorplay.ops.mega`）、设备无关图捕获（`tp.accelerator.Graph()`）、VMM/Slab 分页缓存（`VMMPagedCache` / `SlabPagedCache`）与 `Stax` / `GraphRuntime` 后端均在 Layer 0 一次性注册，彻底消除上层运行时中的厂商锁死。
4. **声明式数据优先，不背内部旧包袱。** 预训练权重清单（`tensorplay.vision` Hub v2 TOML）、模型几何契约（`mega_spec`）、并行拓扑（`ParallelPlan`）与寻优证据锁（`tp_observability.search`）均为纯数据声明；同时对外完整保留 Hugging Face `safetensors`/`config.json`/`tokenizer.json`、OpenAI/Anthropic HTTP 接口、TensorRT `.engine`、ONNX 与 `.play v2` 互通。

## 分层与仓库总览

| 层级 | 仓库 / 子包 | 职责 |
| --- | --- | --- |
| **Layer 0 — 核心与编译图运行时** | **[TensorPlay](https://github.com/bluemoon-o2/TensorPlay)**（`p10`、`tpx`、`stax`、`ops.mega`、`accelerator`、`distributed`、`export.play`、`vision`、`serve`） | C++20 张量运行时与 128-bit 分发器、C11 Stable ABI v1.0、`tpx` DAG 自动微分、**Stax Gen-3**（`dynamic=True` 符号形状、`B>=1` 多后端降级、持久巨核、`.play v2` 零 Python C11 边缘运行时）、13 个 `tensorplay.ops.mega` 原语、统一 `tp.accelerator.Graph()`、`VMMPagedCache` + 非 CUDA `SlabPagedCache`、进程内 `tensorplay.serve.GraphRuntime`、Hub v2 TOML `tensorplay.vision`（139 个声明式权重制品）、`DeviceMesh`/`DTensor`/FSDP2/TP/CP/PP/`DCP` |
| **Plane 0.5 — 可观测性** | **[tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)** | 跨语言（Python + Rust）Prometheus 指标、OTLP 链路追踪、结构化日志、SHA-256 `EvidenceLedger` 与统一 `tp_observability.search`（`EvidenceSearch`） |
| **Mega 产品仓 1 — 推理与共享控制面** | **[MegaInfer](https://github.com/ohtensorplay/megainfer)**（`src/megainfer/`、`rust/control-plane/`、`recipes/`） | 精简有状态 LLM / MoE / GDN / VLM `TokenRuntime`（连续批处理、分页/前缀/量化 KV、多 LoRA、进程内嵌入 `GraphRuntime` 视觉塔与 Stax 编译子图）；共享 5-crate Rust 控制面（`mega-cp-{protocol,observability,radix,router,gateway}` + `/v1/vision/infer`、`/v1/graph/*`）；可选隔离包 `recipes/`（`megainfer-recipes`：diffusion/embodied/physics/cua） |
| **Mega 产品仓 2 — 训练与独立模型包** | **[megaTrain](https://github.com/ohtensorplay/megatrain)**（`src/megatrain/`、`packages/mega-model/`、`recipes/`） | 精简 `TrainRuntime`（唯一 `StepExecutor`、可组合 `ParallelPlan` + 1F1B `pipeline`、核心 `DCP` + 双向 HF `safetensors`、`BaseTrainer.for_vision` CNN/Swin/ViT 与 LLM/VLM/MoE 训练）；独立隔离 Layer 2 子包 `packages/mega-model/`（纯 stdlib `mega_spec` + 纯 `nn.Module` `mega_models`，零运行时依赖）；可选训练 `recipes/` |
| **Mega 产品仓 3 — RL 编排** | **[megaRL](https://github.com/ohtensorplay/megarl)**（`src/megarl/`、`recipes/`） | 精简 `OrchestrationRuntime`（异步策略版本控制、陈旧度准入、统一 `WeightDeltaStream` `MGWS` v1、`UnifiedRuntimeLifecycle`，复用 `megaTrain.StepExecutor` 与 `megaInfer/rust/control-plane`，零第三方张量库依赖）；可选隔离包 `recipes/`（`megarl-recipes`：10 篇 `dllm` RL 算法 + `rl_envs`） |
| **中心与序列化** | **[MegaHub](https://mega.tensorplay.cn/)** · **[megatensors](https://github.com/ohtensorplay/megatensors)** | 开源模型/数据集/Space 中心、`.mega` 检查点、`mega://` 流式分片、Hub v2 TOML 清单 |
| **编译后端插件** | **[tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt)** | `tp.compile(..., backend="tensorrt")`，完整覆盖 CNN/ConvNeXt/MobileNet/Swin/UNet/ViT 单引擎降级、FP8/NVFP4、`refit()` 与 TRT+Stax 混合切分 |
| **设备后端插件（共 12 后端：8 树内 + 4 树外）** | **[tensorplay-npu](https://github.com/ohtensorplay/tensorplay-npu)** · **[tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa)** · **[tensorplay-mlu](https://github.com/ohtensorplay/tensorplay-mlu)** · **[tensorplay-gcu](https://github.com/ohtensorplay/tensorplay-gcu)** | 4 个基于 `PrivateUse1` 槽位的树外插件，统一注册 `tensorplay.ops.mega` 原语、`ACLGraph`/`MUSAGraph`/`GCUGraph`、VMM 探测与 `GraphRuntime` 后端；另含 8 个树内后端（`cpu`、`cuda`、`rocm`、`metax` 沐曦、`corex` 天数智芯、`dcu` 海光、`vulkan`、`mps`） |

## 从哪里开始

| 你想做什么 | 从这里开始 |
| --- | --- |
| 用模块、损失和优化器搭建模型 | `tensorplay.nn`、`tensorplay.optim` |
| 编译动态或静态计算图并云到端部署 | `tp.compile(..., backend="stax")` · `.play v2`（`tensorplay.export.play`） |
| 运行或服务 CNN / ConvNeXt / Swin / ViT / 5-D Conv3d VLM 视觉塔 | `tensorplay.serve.GraphRuntime` · `tensorplay.vision.serve_model` |
| 提供 OpenAI / Anthropic 兼容的 LLM / VLM 服务 | `MegaInfer`（`src/megainfer/` + `rust/control-plane/`） |
| 以可组合多维并行训练 LLM / VLM / 视觉模型 | `megaTrain`（`StepExecutor`、`ParallelPlan`、`BaseTrainer.for_vision`） |
| 跑异步 RL 后训练（GRPO / PPO / DPO / 智能体） | `megaRL`（`WeightDeltaStream`、`UnifiedRuntimeLifecycle`） |
| 仅复用模型定义与契约而不引入运行时 | `megaTrain/packages/mega-model/`（`mega_spec`、`mega_models`） |
| 运行 Diffusion / 具身 / 物理 / CUA / 10 篇 dLLM RL 配方 | `megaInfer/recipes/`（`megainfer_recipes`）· `megaRL/recipes/`（`megarl_recipes`） |
| 将 CNN / Swin / ViT / Transformer 下沉到 TensorRT | `tensorplay-tensorrt`（`backend="tensorrt"`） |
| 指标、链路追踪与可验证寻优证据锁 | `tensorplay-observability`（`tp_observability.search`） |
| 接入一块新加速卡并一次赋能全部上层运行时 | `PrivateUse1` 插件 + `tensorplay.ops.mega` + `tp.accelerator.register_graph_backend` + `tp.serve.register_serve_backend` |

所有项目均以 Apache License 2.0 发布。
