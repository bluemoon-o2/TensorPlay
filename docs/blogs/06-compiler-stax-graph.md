# 新一代计算图与编译栈：C++20 GraphCore、PEP 523 FrameEval、多子图 Graph Break 与 Stax

**关键词**：计算图；GraphCore；PEP 523；PyDict_Watch；Graph Break；Stax 编译器

## 摘要

即时执行（Eager）的代价是高频 Python/C++ 分发开销与跨算子融合的缺失。新一代深度学习编译器需要同时回答四个问题：如何以近零开销拦截 Python 帧（包括无源码函数）、如何用亚微秒守卫保证语义严格保真、如何在遇到 Python/NumPy 断点时切分出最大可融合纯张量子图并贯通反向传播，以及如何以 C++20 图底座支撑工业级融合代码生成。本文系统介绍 TensorPlay 的新一代编译栈——以原生 C++20 `GraphCore` IR（`tensorplay.graph`）、CPython PEP 523 帧评估引擎（`tp.compiler.eval_frame`）、`PyDict_Watch` 34 ns 守卫与 `CompiledFrameDispatcher`、真多子图 `region_splitter`（`tp.compiler.graph_break()`）与 **Stax** 后端（AOTAutograd Min-Cut、CuTeDSL、Triton `max-autotune`、CUDA Graph Trees 与原生 CUDA C++ Wrapper）构成的端到端流水线。

## 1 引言

逐行调度的直观性以性能为代价：每次算子调用皆需跨越 Python 解释器边界并反复读写显存中间张量。然而，传统「纯 Python 图容器 + 解释器包装函数 + 单体全图捕获」方案同样面临三大瓶颈：

1. **图 IR 自身开销过高**：Python `list` 维护节点与正则生成名字会在大图手术与子图匹配中退化为 $O(N^2)$；
2. **前端拦截与守卫开销不可忽略**：每次稳态调用在 Python 中组装签名、检查全局/模块状态并进入多层包装函数，轻易消耗数微秒；
3. **遇到断点即失去融合**：现实模型常混杂 `print`、日志记录、NumPy 转换或显式断点，若无法按数据流切分并保留精确副作用时序，后端要么放弃融合、要么丢失跨断点自动微分。

TensorPlay 选择用 **C++20 原生内核 + 极简透明的分层架构** 彻底解决上述问题：保留 Python 优先的可读接口，同时将节点存储、遍历、子图匹配、图执行、帧拦截、守卫校验与分发全线下沉至 C++20。

## 2 原生 C++20 `GraphCore` 图 IR 底座（`tensorplay.graph`）

`tensorplay.graph` 的底层数据结构与高频算法全部实现于原生模块 `tensorplay._C._graph`（`src/bindings/python/GraphCore.cpp`）：

* **零 `__dict__` 侵入式 $O(1)$ 节点与图容器**：`Node` 继承自支持 CPython 垃圾回收协议的 C++ `PyTypeObject`（`_CNodeBase`），挂载于侵入式双向链表 `_CNodeList` 并增量维护 `(op, target)` 索引表 `_CFindNodesLookupTable`。`prev`/`next`、`inserting_after`、`move_before`、`erase_node` 与安全边迭代边删除全部达到 **$O(1)$**，消除全表重排；惰性 generation 序号表让拓扑序比较与 `lint` 均为单遍 $O(N+E)$ C 扫描。
* **$O(1)$ C++ `Namespace` 与 use-def 原语**：纯 C++ ASCII 标识符净化与高水位计数器取代每节点两次 Python 正则；`update_args_kwargs`、`map_arg`、`iter_nodes`、`replace_input_with`、零哈希表 epoch 标记的 `eliminate_dead_code` 与 `compute_last_uses` 均在 C++ 中完成。
* **C++ 编译期图执行器 `run_graph`**：`Interpreter` 按图版本编译扁平整数槽位计划，以 `PyObject_Vectorcall` / `PyObject_VectorcallMethod` 零字典寻址执行，并按最后一次使用计数即时释放中间张量。
* **C++ 轨迹回溯 `SubgraphMatcher` 与批量 `replace_pattern`**：利用 `(op, target)` 索引表剪枝候选锚点，以零拷贝 trail-undo 回溯匹配子图，单次批量 DCE 取代每匹配一次全图重建。

在 RTX 3090 上对标 PyTorch 2.13 `torch.fx`（`benchmark/bench_graph_vs_fx.py`），`tensorplay.graph` 实现 **12/13 胜出 + 1 持平**，其中 `SubgraphMatcher` 提速 **19.76×**、`ShapeEnv` 提速 **3.85×**、图中 `insert+erase` 提速 **2.46×**（较纯 Python 版本提速 **399×**）、图构建+DCE+lint 提速 **2.24×**。

> 🎨 **图 1 · 捕获、分区与编译流水线**
> Python：`python docs/blogs/assets/gen_06_pipeline.py --out docs/blogs/assets/06_pipeline.png`
> ![流水线](assets/06_pipeline.png)

## 3 PEP 523 原生帧评估与 `PyDict_Watch` 亚微秒守卫

编译的保真核心在于守卫，编译的稳态下限在于分发。TensorPlay 在前端提供了两层原生 C++20 分发通路：

* **原生 CPython PEP 523 帧评估引擎（`tensorplay._C._frame_eval` / `tp.compiler.eval_frame`）**：通过 `_PyInterpreterState_SetEvalFrameFunc` 挂载轻量 C++ 钩子，利用 `PyUnstable_Code_GetExtra/SetExtra` 在每个 `PyCodeObject` 的 `co_extra` 中 $O(1)$ 缓存 `(GuardEvaluator, artifact)`。稳态命中时直接在 C++ 读取 `frame->localsplus` 校验守卫、零拷贝窃取实参引用（100,000 次连续命中零引用计数泄漏）、安全清理并弹出 CPython 帧后通过 `PyObject_Vectorcall` 直达编译产物（纯分发仅 **68.8 ns/call**）。装饰器返回**原未包装函数对象**，同时支持 `with tp.compiler.eval_frame():` 整块拦截嵌套张量函数及无源码 `exec()` 动态函数；`tp.compiler.reset()` 通过原子 `g_reset_epoch` $O(1)$ 全局失效。
* **`GuardEvaluator` v2 + `PyDict_Watch` + `CompiledFrameDispatcher`**：直接经 `tpx_tensor_slot_meta` 读取 `TensorImpl` 的秩/形状/步幅/dtype/设备/`requires_grad` 及动态维约束与 `GradMode`，并接入 CPython 3.12+ `PyDict_AddWatcher`/`PyDict_Watch` 为函数全局字典与 `nn.Module` 的 `__dict__`/`_modules`/`_parameters`/`_buffers` 提供 **1 ns 原子版本号校验**，同时覆盖标量实参、闭包单元与 `module.training` 属性。`CompiledFrameDispatcher`（`tp_vectorcall`，纯分发 **55.6 ns/call**）覆盖 `tp.compile` 全路径并在 C++ 侧检查 `currentCaptureState()` 严格遵守 `disable_capture()`/`export()`。

> **📌 定义 3.1 — 捕获与守卫的完备性**
> 捕获完备当且仅当原函数在任意满足守卫条件的输入与环境状态下，其数值输出、反向梯度及外部可观测副作用时序与原 Python 语义严格等价；任意全局字典、闭包标量、模块模式、张量元数据或求导状态变化都会在纳秒级触发守卫失效与自动重编译。

## 4 捕获、洗图与真多子图 `Graph Break`（`region_splitter`）

捕获层协同代理追踪（`Tracer` / `SymbolicShapeTracer`）与帧前端（`frame_frontend`），捕获后的图依次通过 **NormalizeOperators → ConstFold → DecomposePass → CSEPass → DeadCodeElimination → PointwiseFusionHint** 六步洗图流水线。

当程序中出现显式断点 `tp.compiler.graph_break()`、不透明 Python/NumPy 调用（`_OpaqueCall`）或离域方法（`.numpy()` / `.tolist()`）时：

* **`fullgraph=True` 模式**：立即抛出 `GraphCaptureError` 并报告准确断点原因；
* **`fullgraph=False` 模式**：`tensorplay/graph/region_splitter.py` 通过前向数据流精确界定张量域与非张量域边界，再基于反向活跃性分析提取最大纯张量子图序列 `[Subgraph_0, Break/Effect, Subgraph_1, ...]`：
  1. **每段纯张量子图独立编译**：每段均以标准 `GraphModule` 独立进入 Stax 融合（Triton / CuTeDSL / CUDA Graph）与 AOTAutograd，**CPU 与 CUDA 反向传播梯度自动跨越断点无缝贯通**；
  2. **严格原始副作用时序**：通过 `_EffectMarker` 将 `list.append`、属性/下标写入、`print` 等副作用锚定在断点前后的精确时序位置，并在首调复用捕获样本避免不透明调用重复执行；
  3. **扁平槽位与即时内存释放**：`SegmentedGraphRunner` 以整数槽位数组执行，零字典寻址，按最后一次使用步即时清空死中间张量。

> 🎨 **图 2 · 洗图流水线**
> Python：`python docs/blogs/assets/gen_06_pass.py --out docs/blogs/assets/06_pass.png`
> ![洗图](assets/06_pass.png)

## 5 Stax 后端：融合、重算与原生代码生成

经过洗图与分区的每个纯张量子图，均由 **Stax** 后端下沉至高性能硬件执行：

* **AOTAutograd Min-Cut 激活重算**：在联合前反向图上求解最小割，避免把廉价可重算中间值写入显存；
* **多层次融合与代码生成**：结合单遍流式 **CuTeDSL** 内核（残差 RMSNorm、原地缓冲捐赠 CrossEntropy）、**Triton** `max-autotune` GEMM + Epilogue 融合、零拷贝 `cuBLASLt` 与 FlashAttention `dQKV`；
* **动态与数据决定形状（`Unbacked SymInt`）**：原生编译 MoE 路由等数据决定长度的动态图；
* **零 Python 启动开销**：支持 **CUDA Graph Trees**（`mode="reduce-overhead"`）与原生 **CUDA C++ Wrapper**（`options={"stax.cuda_codegen": True}`）及分层内容哈希磁盘缓存。

## 6 实测对照（RTX 3090，vs PyTorch 2.13.0+cu130）

在 RTX 3090 上对标 PyTorch 2.13.0+cu130 TorchDynamo + TorchInductor（`benchmark/bench_vs_dynamo.py` → `benchmark/results/vs-dynamo-rtx3090.json`），全部 **11/11 项胜出（1.25×–31.44×）** 且数值与反向梯度严格一致：

| 对比维度 | TensorPlay | PyTorch 2.13 Dynamo/Inductor | 加速比 |
|---|---:|---:|---:|
| **冷启动编译（2 子图 Graph Break，eager）** | **1.378 ms** | 43.311 ms | **31.44×** |
| **冷启动编译（单图，eager）** | **0.956 ms** | 19.698 ms | **20.61×** |
| **稳态分发（PEP 523 `eval_frame` vs Dynamo）** | **0.715 us** | 7.710 us | **10.79×** |
| **无源码 `exec()` PEP 523 稳态分发** | **1.297 us** | 10.707 us | **8.25×** |
| **动态形状稳态分发（4 batch sizes，`dynamic=True`）** | **6.536 us** | 49.076 us | **7.51×** |
| **守卫单次校验（张量 + `PyDict_Watch` 全局字典版本）** | **0.034 us** | 0.185 us | **5.43×** |
| **2 子图 Graph Break CUDA 训练前反向（Stax vs Inductor）** | **0.223 ms** | 0.517 ms | **2.31×** |
| **2 子图 Graph Break CUDA 推理（Stax vs Inductor）** | **0.032 ms** | 0.040 ms | **1.25×** |

## 7 结语

通过将图容器（`GraphCore`）、帧拦截（PEP 523 `FrameEval`）、守卫分发（`GuardEvaluator` v2 + `PyDict_Watch` + `CompiledFrameDispatcher`）下沉为清晰紧凑的 C++20 模块，并结合多子图 `region_splitter` 与 Stax 代码生成，TensorPlay 在保持每一层代码可读、可调试的同时，实现了从图基础设施、前端编译分发到端到端训练推理的全链路新一代跨越。

### 附录

```bash
python benchmark/bench_graph_vs_fx.py --json-out benchmark/results/graph-vs-fx-rtx3090.json
python benchmark/bench_vs_dynamo.py --json-out benchmark/results/vs-dynamo-rtx3090.json
python docs/blogs/assets/gen_06_pipeline.py --out docs/blogs/assets/06_pipeline.png
```
