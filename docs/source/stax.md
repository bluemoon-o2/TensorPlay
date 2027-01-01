# tensorplay.stax (Stax Gen-3)

```{eval-rst}
.. currentmodule:: tensorplay.stax
```

**Stax Gen-3** is TensorPlay's whole-program, multi-DSL, cloud-to-edge compiler.
It traces eager execution into a static or symbolic graph, applies graph-level
and whole-program scheduling passes, negotiates the strongest available kernel
provider for the active hardware target without maintaining forked backend
trees, and emits either GPU kernels (Triton, TileLang, CuTeDSL, structured TLE
templates, CUDA C++ wrappers) or zero-Python C++20/C11 `.play v2` edge binaries.

---

## Architecture Overview

Stax Gen-3 is organized around five composable pillars:

1. **32-Target Hardware Registry & Fork-Free Multi-DSL Capability Protocol**
   - `tensorplay.compiler.backends.stax.target_registry` registers 32 hardware
     `TargetSpec` profiles spanning NVIDIA (`SM80`–`SM120`, TileIR), AMD
     (`CDNA2/3`, `RDNA3/4`), MetaX (`C550` / `Mars X203`, `C500`), domestic
     accelerators (Ascend NPU, Cambricon MLU, Moore Threads MUSA, Enflame GCU,
     Iluvatar CoreX, Hygon DCU, Biren, Kunlunxin), and edge processors (x86_64
     AVX2/AVX-512, ARM64 NEON, RISC-V RVV 1.0, Qualcomm Hexagon DSP, SpacemiT
     K3, bare-metal MCU).
   - `detect_active_target()` probes live SM count, warp size (32 vs 64 lanes),
     register file per SM, shared memory, and L2 cache directly from the active
     device.
   - `tensorplay.compiler.backends.stax.kernel_providers` provides a **Tile-First
     Pluggable Provider Interface** (`TileKernelSpec`, `TileConfig`,
     `TileProvider`, `TritonTileProvider`, pluggable `CuTeDSLTileProvider` and
     `TileLangTileProvider` hooks, plus `select_analytical_tile_config`) that
     negotiates between `TLE`, `CuTeDSL`, `TileLang`, `Triton`, and `Edge C++20`
     using explicit hardware capability intersection (`BackendCapabilitySpec`) and
     cuts cold Triton autotune overhead via analytical compile-time tile selection.

2. **Single-Launch Persistent Cooperative Megakernels & Automatic Pattern Elevation**
   - `tensorplay.compiler.backends.stax.programs` provides single-launch
     cooperative megakernels synchronized by a self-resetting sense-reversing
     GPU barrier over an L2-hot `SharedScratchArena`:
     - `PersistentDecodeMLP` & `PersistentMultiLayerMLP` (BF16)
     - `PersistentDecodeMLP_W4A16` (INT4 group-128), `PersistentDecodeMLP_FP8`
       (universal E4M3FN), `PersistentBatchedDecodeMLP` (B=1..16 Tensor Core)
     - `PersistentDecodeTransformerLayer` (14-op full GQA decoder layer:
       RMSNorm1 + paired-RoPE QKV + KV scatter + split-KV GQA Flash-Decoding +
       O-proj + Residual + RMSNorm2 + SwiGLU + Down + Residual)
     - `PersistentDecodeTransformerLayer_PagedW4A16` (Paged-KV `block_table` +
       W4A16 INT4) & `PersistentMultiLayerTransformer` (multi-layer chaining)
     - `PersistentDecodeMoELayer` & `PersistentDecodeMoELayer_W4A16` (in-kernel
       exact Top-K routing + multi-expert + shared expert)
     - `ShardedDecodeMLP`, `ShardedMultiLayerMLP`, and
       `ShardedDecodeTransformerLayer` (native Layer 0 `p10` CUDA C++
       sharded-norm multi-CTA decode GEMV & layer pipeline with epilogue
       sharded `sum_sq` handoff, wave-aligned `ld.global.cs` weight streaming,
       and GPU `pos_tensor` single-graph multi-step decode — zero Triton JIT
       overhead)
     - `fused_swiglu_gemm` (coalesced `[BLOCK_N, BLOCK_K]` + `tl.trans`
       autotuned prefill GEMM + SiLU*Up epilogue)
   - **64-lane warp-invariant geometry & post-compile residency admission**:
     `_default_num_warps(target, 128)` selects `num_warps=4` on 32-lane GPUs
     and `num_warps=2` on 64-lane GPUs (MetaX C550 / AMD CDNA), preserving full
     128-bit vectorized weight loads and doubling wave residency. Before first
     launch, `_admit_and_launch_persistent_kernel` compiles via `.warmup()` and
     inspects real compiled `n_regs`/`shared` against `ProgramDAG` residency
     limits, automatically downshifting `NUM_CTAS` if needed to mathematically
     prevent cooperative grid-barrier deadlocks.
   - Passing `options={"stax.megakernel": True}` to `tp.compile` automatically
     recognizes and elevates Dense SwiGLU, Sparse MoE, and 14-op GQA
     Transformer graphs (including functionalized KV-cache mutations) and
     composes cleanly with `stax.cudagraphs=True` (which applies an output-clone
     cost gate in `CudagraphCompiledCallable` to skip capture on single-op large
     outputs where clone overhead outweighs launch savings).
   - **Device-initiated communication & fused compute-comm**
     (`tensorplay.compiler.backends.stax.device_comm`): provides
     `SymmetricBuffer`, `DeviceCommContext`, CUDA IPC symmetric-heap export/open,
     L2-swizzled FP16/BF16 Tensor Core `fused_matmul_put_signal` (1.07–1.10× on
     RTX 3090), and link-RTT/FLOP cost-gated tile-pipelined
     `fused_mm_all_reduce` / `fused_mm_reduce_scatter`.

3. **Whole-Program Scheduling, Multi-Bucket Memory Planning & Mesh SBP**
   - `ProgramGraph` & `ProgramDAG` verify joint multi-CTA residency using Dinic
     maximum-flow antichains and execute multi-stream CUDA DAGs with symmetric
     SM90+ PDL planning (`ConcurrentProgramExecutor`).
   - `SharedScratchArena` & exact affine multi-bucket planning reuse a single
     shared workspace across decode/prefill shape buckets (`shared_workspace_pool=True`).
   - `MeshPlacement.from_device_mesh` bridges `DeviceMesh` + `DTensor`
     (`Shard` / `Replicate` / `Partial`) with 4D topology SBP descriptors.

4. **White-Box Stage Checkpoints & 3-Tier Static Bottleneck Analysis**
   - `CheckpointSession` records content-addressed, schema-validated stage
     checkpoints (`captured` → `scheduled` → `codegen`), supporting intentional
     `stop_after`, semantic `diff()`, `with_override(...)`, and
     `CheckpointSession.resume(...)`. Active sessions automatically bypass the
     persistent disk artifact cache so every stage is emitted cleanly.
   - `tensorplay.compiler.backends.stax.analyze` audits kernels across three
     tiers:
     1. **Schedule** (`schedule_rules.py`): unfused concat/slice/cast
        fragmentation and workspace inflation.
     2. **TTGIR** (`ttgir_rules.py`): layout conversion thrashing and shared
        memory bank hazards.
     3. **Hardware Binary / IR** (`cubin_rules.py` & `engine.py`): disassembles
        NVIDIA `.cubin`/`.ptx` via `cuobjdump` **and** parses MetaX HPCC
        `hcfatbin+llir` (`@llvm.htc.ldg.*`, `@llvm.htc.barrier`) and AMD/LLVM
        GPU IR for register spills, SM occupancy, and 128-bit load width.

5. **Zero-Python Edge C++20 Codegen, `.play v2` Fat Archives & `tp-opt`**
   - `tensorplay.compiler.backends.stax.codegen.edge_cpp` emits standalone
     C++20 micro-tensor kernels with AVX2/AVX-VNNI (vectorized `Q8_0` row
     quantization, `Q4_0xQ8_0` dot products, and multi-head parallel SIMD GQA
     decode), ARM64 NEON, and RISC-V RVV 1.0 SIMD plus OpenMP
     (`-Wl,-z,nodelete` for safe `dlclose` under embedded runtimes) for both
     FP32 and `Q4_0` block quantization.
   - `tensorplay.export.play` packages cloud + edge artifacts into `.play v2`
     fat archives verifiable offline via `python3 -m tensorplay.export.play verify`
     and executable from pure C11 (`libp10.so`, `zero_copy_mmap=1`, bit-exact).
   - `tools.tp_opt` provides an autonomous optimization harness with
     `FileGpuLease`, `GitWorktreeSandbox`, multi-run noise rejection, static
     binary audits, and CLI verification gates (`gate-redline`,
     `gate-generalization`).

---

## Quick Examples

### Automatic Megakernel Elevation & White-Box Checkpoints

```python
import tensorplay as tp
from tensorplay.compiler.backends.stax.checkpoint import CheckpointSession

compiled = tp.compile(
    decoder_layer,
    backend="stax",
    options={"stax.megakernel": True, "stax.cudagraphs": True},
)

with CheckpointSession(region_name="decode", dump_dir="./ckpts") as sess:
    with tp.inference_mode():
        y = compiled(x, *weights)

print(sess.checkpoints["scheduled"].selections)
```

### Static Analysis, `.play v2` Verification & `tp-opt` CLIs

```bash
# Audit compiled Triton/HPCC/CUBIN caches across Schedule, TTGIR, and Binary tiers
python3 -m tensorplay.compiler.backends.stax.analyze ./triton_cache --target auto

# Verify a .play v2 cloud+edge archive (CRC32, mmap alignment, C11 ABI contract)
python3 -m tensorplay.export.play verify model_fat.play

# Run 8-target heterogeneous generalization gate
python3 -m tools.tp_opt gate-generalization
```

---

## Device Routing

`stax` lowers a device-agnostic loop IR and selects the target route from the
active `TargetSpec` and installed providers:

- **CPU** — `p10/include/cpu/vec/vec.h` SIMD (`stax-cpu-native` /
  `stax-cpu-isa`) or zero-Python `edge_cpp` (AVX2 / ARM64 NEON / RVV `Q4_0`).
- **CUDA-family GPUs** (NVIDIA CUDA, AMD ROCm/HIP, MetaX HPCC/MACA, Iluvatar
  CoreX) — Triton (default, with 32/64-lane warp heuristics and persistent
  megakernels), live `TileLang` (CUDA & MetaX `hpcc`), live `CuTeDSL` (NVIDIA),
  or native C++ wrapper codegen (`stax.cuda_codegen=True`).
- **Vulkan / MPS** — lowers through Triton where available, or falls back to
  the framework executor.
- **Out-of-tree accelerators** (Cambricon MLU, Huawei Ascend NPU, Moore Threads
  MUSA, Enflame GCU) — routes through the `TargetSpec` + provider protocol and
  plugin compilers.

---

## Dynamic Shapes, Batched Lowering & Multi-Backend Convergence

Use `tensorplay.compile(fn, backend="stax", dynamic=True)` to keep input
extents symbolic across sequence lengths and spatial vision dimensions
(`Conv2d`, `ViT`, `Swin`, biased vision MLPs, and dense MLPs) with **zero
recompilation** across shape variations. Shape reads through `shape`, `size()`
and `numel()` remain symbolic expressions; generated CPU and GPU kernels bind
their extents and inferred strides directly from the supplied tensors while
sharing a bounded workspace arena.

In addition to `B=1` single-launch persistent decode megakernels, Stax Gen-3
lowers **`B >= 1` batched decode and prefill subgraphs** (including
`RMSNorm + SwiGLU + Residual` and continuous-batching `B=1..16` decode MLPs
compatible with `tp.accelerator.Graph()` capture/replay) and integrates cleanly
with `tensorplay.ops.mega` (Layer 0 canonical primitives), `TargetSpec`
multi-backend routing (CUDA, MetaX, ROCm, DCU, NPU, MUSA, CPU), and
`tensorplay.serve.GraphRuntime` for stateless spatial and VLM vision serving.

---

## Hardware Verification Boundary & Deferred Silicon Roadmap

Stax separates what is **verified on local Ampere SM86 (RTX 3090) & CPU** from
capabilities that require physical next-generation silicon or multi-node clusters:

| Capability | Status | Scope / Verification |
| --- | --- | --- |
| Dynamic symbolic shapes (`dynamic=True`) across 2D MLP, 3D ViT `LayerNorm`, 4D `Conv2d` / Swin `roll`, `SDPA` | **Verified locally (RTX 3090 SM86)** | Zero recompilation across variable sequence/spatial shapes; shared dynamic artifact cache keys |
| Tile-first pluggable provider interface (`TileKernelSpec`, `TritonTileProvider`, pluggable `CuTeDSLTileProvider` / `TileLangTileProvider`) + compile-time analytical tile selector | **Verified locally (RTX 3090 SM86 & CPU)** | Production GPU execution runs through `TritonTileProvider` with analytical tile configs (cutting cold autotune latency); `CuTeDSL` / `TileLang` hooks activate when optional packages and target capabilities are present |
| `B >= 1` continuous-batching decode MLP / `RMSNorm + SwiGLU` lowering + `tp.accelerator.Graph()` capture/replay | **Verified locally (RTX 3090 SM86)** | `B=1` persistent cooperative, `B=2..16` Tensor Core batched, `B>16` / biased 2D-3D `fused_swiglu_gemm` over `SharedScratchArena` |
| Non-CUDA `TargetSpec` routing via Layer 0 `tensorplay.ops.mega` | **Contract verified offline (CPU/mocked targets)** | Physical Ascend A2/A3, MUSA S4000, MLU590, GCU400 silicon benchmarks **deferred to hardware bring-up** |
| Hopper SM90 / Blackwell SM100/SM120 CuTeDSL FA4 (2-CTA MMA / TMEM / TMA), native NVFP4/MXFP4 tensor cores, native SM89+ FP8 MMA | **Deferred (hardware-blocked on SM86)** | Provider contracts and template emitters are in place; physical silicon tuning awaits SM90/SM100 hardware |
| Multi-GPU NVSHMEM in-kernel compute-communication overlap (SM-level persistent megakernels across ranks) | **Deferred (multi-GPU cluster-blocked)** | Single-GPU persistent cooperative decode is verified; multi-rank NVSHMEM overlap awaits NVLink/IB cluster bring-up |
| Intel AI PC NPU `.play v2` delegate (`intel-npu-3720` / `4000` / `5000`, C11 ABI v1.3 `TP_PlayDelegateVTable` + Level Zero `ZE_extension_graph`) | **Verified locally (Intel Core Ultra 7 265K Arrow Lake NPU `npu3720`)** | Zero-Python, zero-OpenVINO runtime via `libze_loader.so.1`; single `.play` fat archive spans CUDA + Intel NPU + CPU (`HeavyResStage` **5.37×** vs CPU, `FFNBlock` **2.44×** vs CPU) |
| Mobile NPU delegates (QNN / CoreML / Arm Ethos-U / NeuroPilot) for `.play v2` | **Deferred (edge hardware-blocked)** | Generic C11 `tp_play_register_delegate` ABI v1.3 is live; vendor mobile NPU plugins remain on the roadmap |

### Verified Local Measurements (NVIDIA RTX 3090 SM86, BF16, Warm GPU)

- **Analytical tile selector (`select_analytical_tile_config`) cold-start & throughput (`fused_swiglu_gemm`)**:
  - `dense (M=512, K=2048, N=5632)`: cold compile **115.2 ms** (vs ~1.8 s autotune), steady latency `0.840 ms -> 0.585 ms` (**1.44×** vs eager).
  - `vision biased (M=1024, K=3584, N=4608)`: cold compile **143.8 ms** (vs **3,394 ms** autotune = **23.6×** faster cold start), steady latency `1.946 ms -> 1.585 ms` (**1.23×** vs eager).
  - `dense (M=1024, K=1024, N=2816)`: steady latency `0.469 ms -> 0.306 ms` (**1.53×** vs eager).
- **Batched `B = 1..16` Decode `RMSNorm + SwiGLU + Residual` (`H=1024, I=2816`) inside `tp.accelerator.Graph()`**:
  - `B=1`: `0.0444 ms -> 0.0264 ms` (**1.68×**), max rel err `4.2e-3`
  - `B=2`: `0.0490 ms -> 0.0330 ms` (**1.49×**), max rel err `7.6e-3`
  - `B=4`: `0.0496 ms -> 0.0331 ms` (**1.50×**), max rel err `6.2e-3`
  - `B=8`: `0.0496 ms -> 0.0332 ms` (**1.49×**), max rel err `7.8e-3`
  - `B=16`: `0.0506 ms -> 0.0343 ms` (**1.48×**), max rel err `7.6e-3`

```python
import tensorplay as tp

def flatten_rows(x):
    return x.reshape(x.size(0), -1) * 2

compiled = tp.compile(flatten_rows, dynamic=True, strict_native=True)
compiled(tp.randn(3, 7))
compiled(tp.randn(5, 11))
```

Reuse checks the shape decisions and layout relations made during capture and
lowering. A different branch, broadcast pattern or stride arrangement selects
another guarded artifact; sizes zero and one have separate specializations.
`strict_native=True` raises when a region cannot be generated instead of
falling back to eager execution.

Training preserves saved dimensions as symbolic scalar values across pointwise,
reduction, broadcast, reshape/expand, squeeze, slice/select, unflatten,
diagonal and repeat derivatives, with variance and standard-deviation backward
reductions computed from runtime dimensions.

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    stax
    is_available
```
