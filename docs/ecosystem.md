# The TensorPlay Mega Ecosystem

<p>
  <a href="./ecosystem.md"><strong>EN</strong></a> ·
  <a href="./ecosystem.zh.md"><strong>中文</strong></a> ·
  <a href="https://www.tensorplay.cn/">Website</a> ·
  <a href="https://www.tensorplay.cn/docs/">Docs</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

> **Travel light. Reach the frontier.**
> One compiled tensor and memory substrate, physics-split minimal runtimes, and declarative data-first models — organized across **three Mega product repositories** (`megaTrain`, `MegaInfer`, `megaRL`) with strict acyclic package isolation.

TensorPlay is the Layer 0 core of an acyclic, multi-accelerator AI ecosystem. Every upper layer reuses the same tensor runtime, dispatcher, autograd engine, compiler, and canonical accelerator primitives instead of shipping duplicate engines or hardcoding vendor kernels.

This page describes the self-hostable layers of the stack and the open-source repository owning each layer. Hosted services live at [tensorplay.cn](https://www.tensorplay.cn/), [MegaHub](https://mega.tensorplay.cn/), and [download.tensorplay.cn](https://download.tensorplay.cn/).

## Four-Layer Acyclic Architecture (3 Mega Product Repos)

```mermaid
flowchart TB
    L3["Layer 3 · Optional Isolated Recipes\nmegaTrain/recipes · megaInfer/recipes (megainfer-recipes) · megaRL/recipes (megarl-recipes)"]
    L2["Layer 2 · Isolated Models & Specs\nmegaTrain/packages/mega-model (mega_spec stdlib IR + mega_models nn.Module; ZERO runtime deps)"]

    subgraph L1["Layer 1 · Physics-Split Minimal Runtimes"]
      GR["GraphRuntime (tensorplay.serve)\nStateless/spatial CNN · Swin · ViT · 5D Conv3d VLM · DiT"]
      TR["MegaInfer (src/megainfer · TokenRuntime)\nStateful LLM · MoE · GDN · Cont. Batch · Radix KV"]
      TN["megaTrain (src/megatrain · TrainRuntime)\nStepExecutor · ParallelPlan · DCP · Vision & LLM"]
      RL["megaRL (src/megarl · OrchestrationRuntime)\nAsync RL · WeightDeltaStream · UnifiedRuntimeLifecycle"]
    end

    subgraph P05["Plane 0.5 · Shared Control Plane & Observability"]
      CP["megaInfer/rust/control-plane (Rust 5 Crates)\nprotocol · observability · radix · router · gateway (/v1/vision/infer, /v1/graph/*)"]
      OBS["tensorplay-observability\nPrometheus · OTLP · EvidenceLedger · tp_observability.search"]
    end

    L0["Layer 0 · TensorPlay Core\np10 · tpx · Stax Gen-3 (dynamic=True, B>=1) · ops.mega (13 ops) · accelerator.Graph · VMM/Slab KV · .play v2 C11 · Hub v2 Vision"]
    HW["Hardware & Compiler Plugins\nCUDA · ROCm · MetaX · CoreX · DCU · MPS · Vulkan · tensorplay-tensorrt · NPU · MUSA · MLU · GCU"]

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

### Architectural Invariants

1. **Acyclic package boundaries inside 3 Mega product repos.** Logical layering is enforced at the package boundary — no extra Mega repositories required:
   - `megaTrain/packages/mega-model/` (`mega_spec` + `mega_models`) depends **only** on Layer 0 (`tensorplay`) and stdlib — never on `megatrain`, `megainfer`, or `megarl`.
   - Core runtimes (`megaInfer/src/megainfer/`, `megaTrain/src/megatrain/`, `megaRL/src/megarl/`) never cross-import each other's internals and never import optional `recipes/` packages (`megainfer-recipes`, `megarl-recipes`).
2. **Split by execution physics, not by modality silos.**
   - **Stateful sequence physics** (ragged continuous batching, persistent paged/radix KV and linear-RNN states, multi-LoRA, speculative decoding) lives in **`MegaInfer`** (`src/megainfer/`).
   - **Stateless and bounded-step spatial graph physics** (CNN, ConvNeXt, Swin, standalone ViT, 5-D Conv3d VLM vision towers, diffusion steps, VLA/physics heads) lives in **`tensorplay.serve.GraphRuntime`**, which `MegaInfer` embeds in-process for zero-copy VLM vision encoding and which mounts onto `megaInfer/rust/control-plane/` for standalone HTTP serving (`/v1/vision/infer`, `/v1/graph/*`).
3. **Hardware adaptation is confined to Layer 0.** All 13 canonical accelerator primitives (`tensorplay.ops.mega`), capture/replay graphs (`tp.accelerator.Graph()`), VMM/slab KV storage (`VMMPagedCache` / `SlabPagedCache`), and `Stax` / `GraphRuntime` backend plugins register once against Layer 0 — eliminating vendor lock-in in upper runtimes.
4. **Data-first declarations, zero legacy baggage.** Pretrained weights (`tensorplay.vision` Hub v2 TOML manifests), model architectures (`mega_spec`), distributed placements (`ParallelPlan`), and optimization trials (`tp_observability.search`) are declarative data, while external interoperability remains bidirectional across Hugging Face `safetensors` / `config.json` / `tokenizer.json`, OpenAI / Anthropic HTTP APIs, TensorRT `.engine`, ONNX, and `.play v2`.

## Layers & Repositories at a Glance

| Layer | Repository / Sub-Package | Responsibility |
| --- | --- | --- |
| **Layer 0 — Core & Graph Runtime** | **[TensorPlay](https://github.com/bluemoon-o2/TensorPlay)** (`p10`, `tpx`, `stax`, `ops.mega`, `accelerator`, `distributed`, `export.play`, `vision`, `serve`) | C++20 tensor runtime & 128-bit dispatcher, C11 Stable ABI v1.0, `tpx` DAG autograd, **Stax Gen-3** (`dynamic=True` symbolic shapes, `B>=1` multi-backend lowering, persistent megakernels, `.play v2` zero-Python C11 edge runtime), 13 canonical `tensorplay.ops.mega` primitives, unified `tp.accelerator.Graph()`, `VMMPagedCache` + non-CUDA `SlabPagedCache`, in-process `tensorplay.serve.GraphRuntime`, Hub v2 TOML `tensorplay.vision` (139 artifacts), `DeviceMesh`/`DTensor`/FSDP2/TP/CP/PP/`DCP` |
| **Plane 0.5 — Observability** | **[tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)** | Cross-language (Python + Rust) Prometheus metrics, OTLP traces, structured logging, SHA-256 `EvidenceLedger`, and unified `tp_observability.search` (`EvidenceSearch`) |
| **Mega Repo 1 — Inference & Shared Control Plane** | **[MegaInfer](https://github.com/ohtensorplay/megainfer)** (`src/megainfer/`, `rust/control-plane/`, `recipes/`) | Slim stateful LLM / MoE / GDN / VLM `TokenRuntime` (continuous batching, paged/prefix/quantized KV, multi-LoRA, embedded `GraphRuntime` vision towers, Stax compiled subgraphs); shared 5-crate Rust control plane (`mega-cp-{protocol,observability,radix,router,gateway}` + `/v1/vision/infer` & `/v1/graph/*`); isolated optional `recipes/` (`megainfer-recipes`: diffusion/embodied/physics/cua) |
| **Mega Repo 2 — Training & Isolated Model Package** | **[megaTrain](https://github.com/ohtensorplay/megatrain)** (`src/megatrain/`, `packages/mega-model/`, `recipes/`) | Slim `TrainRuntime` (`StepExecutor`, composable `ParallelPlan` + 1F1B `pipeline`, core `DCP` + bidirectional HF `safetensors`, `BaseTrainer.for_vision` CNN/Swin/ViT & LLM/VLM/MoE); standalone isolated Layer 2 sub-package `packages/mega-model/` (`mega_spec` pure stdlib IR + `mega_models` pure `nn.Module`, zero runtime deps); optional training `recipes/` |
| **Mega Repo 3 — RL Orchestration** | **[megaRL](https://github.com/ohtensorplay/megarl)** (`src/megarl/`, `recipes/`) | Slim `OrchestrationRuntime` (async policy versioning, staleness admission, unified `WeightDeltaStream` `MGWS` v1, `UnifiedRuntimeLifecycle` `sleep`/`wake`, reusing `megaTrain.StepExecutor` and `megaInfer/rust/control-plane`, zero third-party tensor-library deps); isolated optional `recipes/` (`megarl-recipes`: 10 `dllm` RL papers + `rl_envs`) |
| **Hub & Serialization** | **[MegaHub](https://mega.tensorplay.cn/)** · **[megatensors](https://github.com/ohtensorplay/megatensors)** | Open model/dataset/Space hub, `.mega` checkpoints, `mega://` streaming shards, Hub v2 TOML manifests |
| **Compiler Plugin** | **[tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt)** | `tp.compile(..., backend="tensorrt")` with full CNN/ConvNeXt/MobileNet/Swin/UNet/ViT single-engine lowering, FP8/NVFP4, `refit()`, and hybrid TRT+Stax partitioning |
| **Device Plugins (12 Backends: 8 In-Tree + 4 Out-of-Tree)** | **[tensorplay-npu](https://github.com/ohtensorplay/tensorplay-npu)** · **[tensorplay-musa](https://github.com/ohtensorplay/tensorplay-musa)** · **[tensorplay-mlu](https://github.com/ohtensorplay/tensorplay-mlu)** · **[tensorplay-gcu](https://github.com/ohtensorplay/tensorplay-gcu)** | 4 out-of-tree `PrivateUse1` plugins registering native `tensorplay.ops.mega` kernels, `ACLGraph`/`MUSAGraph`/`GCUGraph`, VMM probes, and `GraphRuntime` backends; 8 in-tree backends (`cpu`, `cuda`, `rocm`, `metax`, `corex`, `dcu`, `vulkan`, `mps`) ship directly in core |

## Find Your Entry Point

| If you want to… | Start with |
| --- | --- |
| Build models from modules, losses, and optimizers | `tensorplay.nn`, `tensorplay.optim` |
| Compile dynamic or static graphs cloud-to-edge | `tp.compile(..., backend="stax")` · `.play v2` (`tensorplay.export.play`) |
| Serve CNN, ConvNeXt, Swin, ViT, or 5-D Conv3d VLM towers | `tensorplay.serve.GraphRuntime` · `tensorplay.vision.serve_model` |
| Serve LLMs / MoE / VLMs behind OpenAI/Anthropic APIs | `MegaInfer` (`src/megainfer/` + `rust/control-plane/`) |
| Train LLMs, VLMs, or CNN/Swin/ViT with composable parallelism | `megaTrain` (`StepExecutor`, `ParallelPlan`, `BaseTrainer.for_vision`) |
| Run async RL post-training (GRPO / PPO / DPO / agentic) | `megaRL` (`WeightDeltaStream`, `UnifiedRuntimeLifecycle`) |
| Reuse model architectures or schemas without pulling runtimes | `megaTrain/packages/mega-model/` (`mega_spec`, `mega_models`) |
| Explore Diffusion, Embodied, Physics, CUA, or 10 dLLM RL papers | `megaInfer/recipes/` (`megainfer_recipes`) · `megaRL/recipes/` (`megarl_recipes`) |
| Lower CNN/Swin/ViT/Transformer graphs to TensorRT | `tensorplay-tensorrt` (`backend="tensorrt"`) |
| Track metrics, traces, and evidence-locked tuning | `tensorplay-observability` (`tp_observability.search`) |
| Integrate a new accelerator chip once for all runtimes | `PrivateUse1` plugin + `tensorplay.ops.mega` + `tp.accelerator.register_graph_backend` + `tp.serve.register_serve_backend` |

All projects are released under the Apache License 2.0.
