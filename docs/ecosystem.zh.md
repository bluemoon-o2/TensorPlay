# TensorPlay Mega 生态

<p>
  <a href="./ecosystem.md"><strong>EN</strong></a> ·
  <a href="./ecosystem.zh.md"><strong>中文</strong></a> ·
  <a href="https://www.tensorplay.cn/zh-CN/">官网</a> ·
  <a href="https://www.tensorplay.cn/docs/">文档</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

> **轻装上阵，直抵前沿。**
> 一套编译与显存底座 + 按执行物理拆分的极简运行时 + 数据驱动的声明式模型；从数据中心异构算力到零 Python 边缘端，彻底告别拼装式框架栈。

TensorPlay 是整个无环、跨硬件 AI 生态的 **Layer 0 底座**。上层运行时不再各自复制张量引擎、重写硬件核或互相循环依赖，而是统一落在同一套张量运行时、分发器、自动微分、编译器与标准加速原语之上。

本文介绍这套栈中可自行部署的分层与对应开源仓库（完整工程契约、多芯片接入与防臃肿门禁详见 [**新一代架构工程手册**](./architecture-nextgen.zh.md)）。托管服务见 [tensorplay.cn](https://www.tensorplay.cn/zh-CN/)、[MegaHub](https://mega.tensorplay.cn/) 与 [download.tensorplay.cn](https://download.tensorplay.cn/)。

## 四层无环架构

```mermaid
flowchart TB
    L3["Layer 3 · megaRecipe\n外置配方与实验（dLLM 10 篇算法、RL 环境、Diffusion/具身/物理/CUA）"]
    L2["Layer 2 · megaModel\nmega_spec（纯 stdlib 数据契约）+ mega_models（纯 nn.Module 模型包）"]

    subgraph L1["Layer 1 · 按执行物理拆分的极简运行时"]
      GR["GraphRuntime（tensorplay.serve）\n无状态/空间图：CNN · Swin · ViT · 5D Conv3d VLM · DiT"]
      TR["MegaInfer（TokenRuntime）\n有状态序列：LLM · MoE · GDN · 连续批处理 · Radix KV"]
      TN["megaTrain（TrainRuntime）\nStepExecutor · ParallelPlan · DCP · 视觉与大模型训练"]
      RL["megaRL（OrchestrationRuntime）\n异步 RL · WeightDeltaStream · UnifiedRuntimeLifecycle"]
    end

    subgraph P05["Plane 0.5 · 共享控制面与可观测性"]
      CP["megaControlPlane（Rust）\nprotocol · gateway（/v1/vision/infer, /v1/graph/*）· radix · router"]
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

1. **严格无环 DAG 依赖。** 模型层（`megaModel`）仅依赖 Layer 0（`tensorplay`）与纯标准库 `mega_spec`，绝不反向依赖训练、推理或 RL 运行时；各运行时之间禁止内部循环导入。
2. **按执行物理拆分，而不是按模态割裂。**
   - **有状态序列物理**（变长连续批处理、常驻分页/Radix KV 与线性循环状态、多 LoRA、投机解码）归属 **`MegaInfer`**（`TokenRuntime`）。
   - **无状态与定步长空间张量图物理**（CNN、ConvNeXt、Swin、独立 ViT、5-D Conv3d VLM 视觉塔、扩散单步去噪、具身/物理算子头）归属 **`tensorplay.serve.GraphRuntime`**；`MegaInfer` 进程内直接嵌入它实现零拷贝 VLM 视觉编码，独立视觉服务则挂载到同一套 Rust 网关上。
3. **硬件适配收敛到 Layer 0。** 13 个标准加速原语（`tensorplay.ops.mega`）、设备无关图捕获（`tp.accelerator.Graph()`）、VMM/Slab 分页缓存（`VMMPagedCache` / `SlabPagedCache`）与 `Stax` / `GraphRuntime` 后端均在 Layer 0 一次性注册，彻底消除上层运行时中的厂商锁死。
4. **声明式数据优先，不背内部旧包袱。** 预训练权重清单（`tensorplay.vision` Hub v2 TOML）、模型几何契约（`mega_spec`）、并行拓扑（`ParallelPlan`）与寻优证据锁（`tp_observability.search`）均为纯数据声明；同时对外完整保留 Hugging Face `safetensors`/`config.json`/`tokenizer.json`、OpenAI/Anthropic HTTP 接口、TensorRT `.engine`、ONNX 与 `.play v2` 互通。

## 分层总览

| 层级 | 仓库 / 模块 | 职责 |
| --- | --- | --- |
| **Layer 0 — 核心与编译器** | **[TensorPlay](https://github.com/bluemoon-o2/TensorPlay)**（`p10`、`tpx`、`stax`、`ops.mega`、`accelerator`、`distributed`、`export.play`、`vision`、`serve`） | C++20 张量运行时与 128-bit 分发器、C11 Stable ABI v1.0、`tpx` DAG 自动微分、**Stax Gen-3**（`dynamic=True` 符号形状、`B>=1` 多后端降级、持久巨核、`.play v2` 零 Python C11 边缘运行时）、13 个 `tensorplay.ops.mega` 原语、统一 `tp.accelerator.Graph()`、`VMMPagedCache` + 非 CUDA `SlabPagedCache`、进程内 `tensorplay.serve.GraphRuntime`、Hub v2 TOML `tensorplay.vision`（139 个声明式权重制品）、`DeviceMesh`/`DTensor`/FSDP2/TP/CP/PP/`DCP` |
| **Plane 0.5 — 共享控制面** | **[megaControlPlane](https://github.com/ohtensorplay/megacontrolplane)** | 统一 Rust 工作区（`mega-cp-protocol`、`mega-cp-observability`、`mega-cp-radix`、`mega-cp-router`、`mega-cp-gateway`），提供 Axum HTTP/SSE 网关、SHA-256 Bearer 鉴权、权威 Radix 前缀缓存、MGLM/MGRL 帧协议，以及 `/v1/vision/infer` 与 `/v1/graph/*` 路由 |
| **Plane 0.5 — 可观测性** | **[tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)** | 跨语言（Python + Rust）Prometheus 指标、OTLP 链路追踪、结构化日志、SHA-256 `EvidenceLedger` 与统一 `tp_observability.search`（`EvidenceSearch`） |
| **Layer 1 — 编译图运行时** | **`tensorplay.serve`**（Layer 0 进程内库） | 极简进程内 `GraphRuntime`（`backend="auto"` 自动协商 TensorRT / Stax / NPU / MUSA / MagicMind / eager）、LRU 多形状分桶缓存、`DynamicBatcher`、`sleep()`/`wake()` 显存卸载、5-D `Conv3dVisionTower` 与 `VisionTowerRunner`、`.play v2` / `.engine` / ONNX 导出 |
| **Layer 1 — 序列推理运行时** | **[MegaInfer](https://github.com/ohtensorplay/megainfer)** | 精简后的有状态 LLM / MoE / GDN / VLM 推理引擎：连续批处理、分页/前缀/量化 KV、多 LoRA、投机解码、通过 `megaControlPlane` 提供 OpenAI/Anthropic 接口、进程内嵌入 `GraphRuntime` 视觉塔与 Stax 编译子图 |
| **Layer 1 — 训练运行时** | **[megaTrain](https://github.com/ohtensorplay/megatrain)** | 唯一 `StepExecutor`、可组合声明式 `ParallelPlan`（`DeviceMesh` + `DTensor` + FSDP2/TP/CP/PP 1F1B/EP）、核心 `DCP` + 双向 HF `safetensors`、`BaseTrainer.for_vision`（CNN/Swin/ViT）与 LLM/VLM/MoE 训练 |
| **Layer 1 — RL 编排运行时** | **[megaRL](https://github.com/ohtensorplay/megarl)** | 异步策略版本控制、陈旧度准入、统一 `WeightDeltaStream`（`MGWS` v1）、`UnifiedRuntimeLifecycle`（统一调度 token/graph 运行时 `sleep`/`wake`），直接复用 `megaTrain.StepExecutor` 与 `megaControlPlane`，零第三方张量库依赖 |
| **Layer 2 — 模型与契约** | **[megaModel](https://github.com/ohtensorplay/megamodel)**（`mega-model`） | 纯标准库 `mega_spec` 数据契约 + 纯 TensorPlay `mega_models`（`llm`、`vision`、`diffusion`、`embodied`、`physics`、`cua`），零运行时依赖 |
| **Layer 3 — 配方与实验** | **[megaRecipe](https://github.com/ohtensorplay/megarecipe)**（`mega-recipe`） | 外置领域工作流与研究配方（`diffusion`、`embodied`、`physics`、`cua`、10 篇 `dllm` RL 算法、`rl_envs`），与核心运行时彻底解耦 |
| **中心与序列化** | **[MegaHub](https://mega.tensorplay.cn/)** · **[megatensors](https://github.com/ohtensorplay/megatensors)** | 开源模型/数据集/Space 中心、`.mega` 检查点、`mega://` 流式分片、Hub v2 TOML 清单 |
| **编译后端插件** | **[tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt)** | `tp.compile(..., backend="tensorrt")`，完整覆盖 CNN/ConvNeXt/MobileNet/Swin/UNet/ViT 单引擎降级、FP8/NVFP4、`refit()` 与 TRT+Stax 混合切分 |
| **设备后端插件** | **[tensorplay-npu](https://github.com/ohtensorplay/tensorplay-npu)** · **[tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa)** · **[tensorplay-mlu](https://github.com/ohtensorplay/tensorplay-mlu)** · **[tensorplay-gcu](https://github.com/ohtensorplay/tensorplay-gcu)** | 基于 `PrivateUse1` 槽位的树外插件，统一注册 `tensorplay.ops.mega` 原语、`ACLGraph`/`MUSAGraph`、VMM 探测与 `GraphRuntime` 后端；MetaX、天数智芯 CoreX 与海光 DCU 另提供树内后端 |

## 从哪里开始

| 你想做什么 | 从这里开始 |
| --- | --- |
| 用模块、损失和优化器搭建模型 | `tensorplay.nn`、`tensorplay.optim` |
| 编译动态或静态计算图并云到端部署 | `tp.compile(..., backend="stax")` · `.play v2`（`tensorplay.export.play`） |
| 运行或服务 CNN / ConvNeXt / Swin / ViT / 5-D Conv3d VLM 视觉塔 | `tensorplay.serve.GraphRuntime` · `tensorplay.vision.serve_model` |
| 提供 OpenAI / Anthropic 兼容的 LLM / VLM 服务 | `MegaInfer` + `megaControlPlane` |
| 以可组合多维并行训练 LLM / VLM / 视觉模型 | `megaTrain`（`StepExecutor`、`ParallelPlan`、`BaseTrainer.for_vision`） |
| 跑异步 RL 后训练（GRPO / PPO / DPO / 智能体） | `megaRL`（`WeightDeltaStream`、`UnifiedRuntimeLifecycle`） |
| 仅复用模型定义与契约而不引入运行时 | `megaModel`（`mega_spec`、`mega_models`） |
| 运行 dLLM RL / Diffusion / 具身 / 物理 / CUA 配方 | `megaRecipe`（`mega_recipes`） |
| 将 CNN / Swin / ViT / Transformer 下沉到 TensorRT | `tensorplay-tensorrt`（`backend="tensorrt"`） |
| 指标、链路追踪与可验证寻优证据锁 | `tensorplay-observability`（`tp_observability.search`） |
| 接入一块新加速卡并一次赋能全部上层运行时 | `PrivateUse1` 插件 + `tensorplay.ops.mega` + `tp.accelerator.register_graph_backend` + `tp.serve.register_serve_backend` |

所有项目均以 Apache License 2.0 发布。
