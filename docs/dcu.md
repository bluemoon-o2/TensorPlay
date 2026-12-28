<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/dcu-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/dcu-lockup.svg">
    <img src="images/dcu-lockup.svg" alt="Hygon DCU 海光" width="380">
  </picture>
</p>

<h1 align="center">Hygon DCU (DTK-HIP Wave64) Full-Stack Backend</h1>

<div align="center">
  <p>
    <strong>Native in-tree wave64 AI compute on Hygon DCU accelerators — unified across <a href="https://github.com/bluemoon-o2/TensorPlay">TensorPlay</a>, <a href="https://github.com/ohtensorplay/megainfer">MegaInfer</a>, <a href="https://github.com/ohtensorplay/megatrain">megaTrain</a>, and <a href="https://github.com/ohtensorplay/megarl">megaRL</a>.</strong>
  </p>
  <p>
    <a href="#executive-highlights">Highlights</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#supported-operations--hardware-matrix">Capabilities</a> ·
    <a href="#quick-start--building">Build &amp; Wheels</a> ·
    <a href="#benchmarks-bw1000-gfx936">BW1000 Benchmarks</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Hygon%20DCU-BW1000%20(gfx936)%20%7C%20gfx928%20%7C%20gfx938-1D4ED8?style=flat-square&labelColor=0F172A" alt="Hygon DCU gfx936 | gfx928 | gfx938">
    <img src="https://img.shields.io/badge/DTK-26.04%20%7C%2026.10-1D4ED8?style=flat-square&labelColor=0F172A" alt="DTK 26.04 | 26.10">
    <img src="https://img.shields.io/badge/Validation-126%2F126%20Pass-059669?style=flat-square&labelColor=0F172A" alt="Validation 126/126 Pass">
    <img src="https://img.shields.io/badge/libp10.so-241%20MB-059669?style=flat-square&labelColor=0F172A" alt="libp10.so 241 MB">
    <img src="https://img.shields.io/badge/Triton-3.3.0%2Bdas%20(hcu)-059669?style=flat-square&labelColor=0F172A" alt="Triton 3.3.0+das hcu">
    <img src="https://img.shields.io/badge/RCCL-2.22.3-059669?style=flat-square&labelColor=0F172A" alt="RCCL 2.22.3">
  </p>
</div>

---

## Executive Highlights

TensorPlay compiles its entire GPU C++20/kernel stack in-tree for modern **Hygon DCU accelerators (`BW1000 / gfx936`, `gfx928`, `gfx938`)** through a dedicated native **DTK-HIP Wave64** build lane (`-DUSE_DCU=ON`) with zero forks and zero legacy baggage.

| Dimension | Verified Result on Hygon BW1000 (`gfx936`, 64 GB HBM, DTK 26.04) | Practical Benefit |
| --- | --- | --- |
| **End-to-End Verification** | **126 / 126 PASS (100% green, 0 failures, 0 skips)** — `validate_dcu_backend.py` (**82/82**), `validate_dcu_distributed.py` (**20/20**), `pytest test/cuda/test_dcu_backend.py` (**24/24**) | Full numerical, autograd, VMM, Graph, RCCL, Profiler & Stax Gen-3 sign-off on live silicon |
| **Dual Zero-Friction API Surface** | Unified `"cuda"` / `tp.cuda` execution surface **plus** first-class `"dcu"` device alias and `tp.dcu` namespace (`tp.dcu.DCUGraph`, `dtk_version()`, `gcn_arch()`) | Zero application rewrites for `MegaInfer`, `megaTrain`, and `megaRL`, with zero-copy `"dcu"` ↔ `"cuda"` interop |
| **C++ / HIP Build Acceleration** | **`libp10.so` 241 MB** (`--offload-compress`), **`>20×`** faster HIP kernel compile, **`0.037 s`** stat-stamp incremental staging (`1.7 s` reconfigure), **`8.58 s`** 2-TU compile + multi-threaded `ld.lld` relink | Eliminates `gfx906`/K100 fatbin bloat, C++20 PCH + `-O1` generated shards + compact wave64 `CUDALoops.cuh` |
| **Core GEMM, Elemwise & Conv2d** | **335.26 TF** BF16 / **327.66 TF** FP16 / **54.54 TF** FP32 GEMM · **1,314 GB/s** copy · **1,212 GB/s (1.38×)** Softmax · **40.01 TF (1.39×)** BF16 Conv2d | Beats vendor reference (`2.9.0+das.opt1.dtk2604`) across every core operator family |
| **Native Wave64 FlashAttention-2 & FP8** | **7.74×** MHA / **9.78×** GQA causal SDPA (**26.51 TF** via `du_mma`) · **257.2 TF** FP8 `_scaled_mm` (TW/RW/BlockWise `1×128`, `441.9 GB/s` `M=1` GEMV) | Native hardware-accelerated FA2 & FP8 out of the box where vendor reference falls back to math or fails on `gfx936` |
| **Stax Gen-3 + Triton `hcu` + Megakernels** | `hcu-gfx936` (80 CUs, wave64, 196,608 regs/CU): **1.55×** RMSNorm (**1,196 GB/s**), **1.32×** BF16 LLM Decoder (0 graph breaks), **6.62×** single-launch 14-op decode megakernel (**134.9 us**) | Accurate wave64 residency admission, native 16×16 HCU MMAC `max-autotune`, HIP Graph Trees, and `hsaco+amdgcn` analyzer |
| **VMM, HIP Graph, RCCL & Profiler** | 4 KiB `VMMArena` + `expandable_segments`, **3.41×** HIP Graph 100-op replay (`375.9 us`), **20/20** RCCL 2.22.3 + Gloo collectives (`0.000e+00`), `libroctracer64` Chrome trace JSON | Production memory, serving, distributed training, and profiling coverage across the full stack |

---

## Architecture

### Why Native In-Tree DTK-HIP Wave64 (`-DUSE_DCU=ON`)

1. **In-tree over out-of-tree `PrivateUse1`.** Hygon DTK ships a full native HIP toolchain (`hipcc`/`dcc`), `libgalaxyhip.so.5`, `rocBLAS`/`hipBLASLt`, `MIOpen`, `RCCL`, and a HIP-targeted Triton backend (`hcu`, `GPUTarget(backend="hip", arch="gfx936", warp_size=64)`). Compiling `p10/src/backend/cuda/` in-tree immediately enables every TensorPlay operator, `tpx` autograd, `stax` Gen-3, `MegaInfer`, `megaTrain`, and `megaRL` without duplicating operator registrations or sacrificing VMM and graph capture.
2. **Native DTK HIP over DTK's `cuda-12` bridge.** DTK's CUDA compatibility shim targets older virtual compute capabilities and hides direct `gfx936` wave64, `du_mma.h`, `hipBLASLt`, `MIOpen`, and `RCCL` controls. Targeting DTK HIP directly generates native `gfx936` HSACO binaries and shares the exact `libgalaxyhip.so.5` runtime loaded by Triton `hcu`.
3. **Dedicated `-DUSE_DCU=ON` lane with zero legacy baggage.** Raw legacy ROCm paths carry defaults that break or cripple modern Hygon DCUs: wave32 `TP_WARP_SIZE=32`, blanket-disabled VMM and `hipMallocAsync`, hardcoded `/opt/rocm` and `libamdhip64.so` lookup, multi-arch `gfx906` fatbin bloat, and destructive full-directory staging. `-DUSE_DCU=ON` activates the HIP compilation substrate cleanly with `TP_WARP_SIZE=64`, modern `gfx936`/`gfx928`/`gfx938` targeting, `--offload-compress`, automatic `--gcc-toolchain` C++20 forwarding, and native VMM/Graph/RCCL/Triton `hcu` integration.

### Quick Start (`device="cuda"` and `device="dcu"`)

Both `"cuda"` and `"dcu"` resolve to the same zero-copy device runtime:

```python
import tensorplay as tp

# Unified "cuda" surface (works across MegaInfer, megaTrain, megaRL)
a = tp.randn(4096, 4096, device="cuda", dtype=tp.bfloat16)

# First-class "dcu" alias and tp.dcu namespace (zero-copy interop with "cuda")
b = tp.randn(4096, 4096, device="dcu", dtype=tp.bfloat16)
c = (a @ b).relu()

print("DCU available:", tp.dcu.is_available())
print("DTK / Arch / HIP:", tp.version.dcu, tp.version.dcu_arch, tp.version.hip)
print("Device:", tp.dcu.get_device_name(0), tp.dcu.gcn_arch())
```

---

## Supported Operations & Hardware Matrix

| Area | Implementation in `-DUSE_DCU=ON` |
| --- | --- |
| **Elementwise, activations, reductions** | Shared GPU C++20 kernels compiled by DTK `hipcc`/`dcc` with `TP_WARP_SIZE=64` (fixing wave64 shuffles, softmax, top-k, argsort, `count_nonzero`, and linear algebra reductions) |
| **BLAS (`mm`, `addmm`, `bmm`)** | Native `librocblas.so` and `libhipblaslt.so` (`FP32`, `FP16`, `BF16`, `INT8`) with matrix-core acceleration on `gfx936` |
| **FP8 Matrix Multiply (`_scaled_mm`)** | Native wave64 FP8 (`float8_e4m3fn` / `float8_e5m2`) TensorWise, RowWise, and BlockWise (`1×128` / `128×128`) dequantize + `hipBLASLt` BF16/FP16 matrix-core path and narrow-batch GEMV kernels |
| **Transformers Attention (SDPA)** | Native wave64 `du_mma` FlashAttention-2 (`FP16`/`BF16` forward & backward, MHA & GQA, causal/non-causal, custom scale, `with_lse=True`), with automatic FP32 composed fallback |
| **Convolution & Normalization** | `libMIOpen.so` 2.18.0 (`Conv2d`/`Conv3d`, NCHW/NHWC) alongside tuned wave64 `LayerNorm`, `RMSNorm`, and `RoPE` kernels |
| **Virtual Memory & Allocator** | Native HIP VMM (`tp.cuda.VMMArena` with 4 KiB physical granularity, `TP_CUDA_ALLOC_CONF=expandable_segments:True`) and `hipMallocAsync` memory pools |
| **HIP Graph Capture & Replay** | Full stream capture, instantiation, replay, shared graph pools, and graph-safe RNG via `tp.cuda.CUDAGraph` / `tp.dcu.DCUGraph` |
| **Graph Compiler (`stax` Gen-3 + Triton `hcu`)** | Registered `hcu-gfx936` (BW1000 80 CUs, wave64, 40 waves/CU, 64 KB LDS), `hcu-gfx928`, and `hcu-gfx938` targets; `detect_active_target()` routes DCU before AMD ROCm; wave64 Triton `3.3.0+das` (`hcu`) heuristics (`num_warps` 2–4 / capped ≤16 for 1024-thread workgroups, `num_stages` 1–2 for 64 KB LDS, 32-bit `pointer_range_32` buffer ops, cooperative grid support) |
| **Multi-DCU Collectives** | `ProcessGroupNCCL` backed by DTK `librccl.so` (`RCCL 2.22.3`): `all_reduce`, `broadcast`, `all_gather`, `reduce_scatter`, `all_to_all`, `ncclCommSplit`, `ncclMemAlloc`/`Free`, and `DistributedDataParallel` |
| **Profiling** | Device kernel and memory traces via `libroctracer64` / `libgalaxyhip` exposed through `tensorplay.profiler` |

### Verified Hardware & Toolchain Profile (BW1000)

| Property | Live-Verified Value (`BW1000`) |
| --- | --- |
| **Accelerator / GCN Arch** | Hygon BW1000 (`name="BW"`, `gcnArchName="gfx936:sramecc+:xnack-"`, Chip ID `0x6320`) |
| **Compute Topology** | 80 CUs · 4 SIMDs/CU · 8 Shader Engines · **Wavefront 64** · 40 waves/CU · 196,608 regs/CU · 1,024 max threads/block · 1,500 MHz |
| **Memory Hierarchy** | 64 GB HBM (4096-bit @ 1,800 MHz) · 32 KB L1/CU · 8 MB L2 · 64 KB LDS/block · PCIe Gen5 x16 |
| **DTK Toolchain** | DTK 26.04 (`HIP 6.3.26113`, `dcc 25.10.0-0`, `libgalaxyhip.so.5`, `rocBLAS`, `hipBLASLt`, `MIOpen 2.18.0`, `RCCL 2.22.3`) · DTK 26.10 also supported |
| **Triton Backend** | `triton 3.3.0+das` (`hcu` backend, `GPUTarget(backend="hip", arch="gfx936", warp_size=64)`) |

---

## Quick Start & Building

### Requirements

- Hygon DCU (`hy-smi` / `rocminfo` active; `gfx936` BW1000, `gfx928`, or `gfx938`)
- Hygon DTK ≥ 26.04 (26.10 recommended; set `DTK_ROOT`, e.g. `/opt/dtk` or `/public/software/compiler/dtk-26.10`)
- C++20-capable host GCC (≥ 12.2 recommended; `LoadDCU.cmake` automatically forwards `--gcc-toolchain=<prefix>` from `CMAKE_CXX_COMPILER` or `TP_DCU_GCC_TOOLCHAIN` so DTK Clang picks up modern `libstdc++` headers such as `<bit>`, `<concepts>`, and `<span>`)
- GNU Fortran runtime `libgfortran5` (`libgfortran.so.5`) present at runtime: DTK's prebuilt `libhipblas`/`libhipsolver` link it, and GitHub-hosted Ubuntu images do not ship it by default
- CMake ≥ 3.26 and Ninja

```bash
# Example environment (adjust module paths to your cluster):
export DTK_ROOT=/public/software/compiler/dtk-26.10
export TP_DCU_ARCH=gfx936                          # auto-detected if omitted
export TP_DCU_GCC_TOOLCHAIN=/public/software/compiler/gcc-12.2.0

# Tip on NFS clusters: build on local NVMe (/tmp or /dev/shm) for fast I/O.
cmake -S . -B build-dcu -G Ninja \
  -DUSE_DCU=ON \
  -DUSE_CUDA=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=${TP_DCU_GCC_TOOLCHAIN}/bin/g++ \
  -DCMAKE_C_COMPILER=${TP_DCU_GCC_TOOLCHAIN}/bin/gcc

ninja -C build-dcu -j 12 p10
ninja -C build-dcu -j 12 _C
```

> **Build engineering details:** `USE_DCU` is mutually exclusive with `USE_CUDA`, `USE_ROCM`, `USE_METAX`, and `USE_COREX`. `cmake/LoadDCU.cmake` configures `--offload-compress` (keeping `libp10.so` at **241 MB**), `-DTP_WARP_SIZE=64`, compact wave64 `CUDALoops.cuh`, C++20 PCH + `-O1` generated shards, multi-threaded `ld.lld` linking, memory-aware Ninja job pooling (`tp_dcu_device`, controlled via `TP_DCU_JOBS` and `TP_DCU_MB_PER_JOB`), and stat-stamp incremental hipify staging (`tools/amd_build/build_amd.py --incremental`, **0.037 s** warm skip, **1.7 s** incremental CMake reconfigure, **8.58 s** 2-TU compile + `ld.lld` relink, and **>20×** faster HIP kernel compilation). At runtime, `tensorplay` preloads DTK libraries (`liborigami.so`, `libgalaxyhip.so.5`, `libgcvm.so`, `librocblas.so`, `libhipblaslt.so`, `libhipblas.so`, `libMIOpen.so`, `librccl.so`, and the component libraries they depend on) from `$DTK_ROOT/lib`, `$DTK_ROOT/hip/lib`, `$DTK_ROOT/llvm/lib`, `$DTK_ROOT/dcc/lib`, `$DTK_ROOT/dcc/gcvm/lib`, `$DTK_ROOT/opencl/lib`, `$DTK_ROOT/dushmem/lib`, and `$DTK_ROOT/.hyhal/lib*` so a wheel imports without a driver-level `/opt/hyhal` install or `LD_LIBRARY_PATH`. `libomp.so` is needed by `libhipsolver.so` and is present in `$DTK_ROOT/dcc/lib`; the GNU `libgfortran.so.5` runtime must be installed on the host (e.g. `apt-get install libgfortran5`).

### Publishing a Wheel

Release variant definitions live in [`.github/config/dcu-variants.json`](../.github/config/dcu-variants.json) (multi-arch `dtk2610` targeting `gfx928;gfx936;gfx938`, built against the public DTK 26.10 tarball with zero legacy `gfx906` baggage):

```bash
# Multi-arch modern DCU wheel (+dtk2610):
export TENSORPLAY_BUILD_VERSION=1.6.0+dtk2610
export TENSORPLAY_BUILD_NUMBER=1
export SKBUILD_BUILD_DIR=build-dcu
export SKBUILD_CMAKE_DEFINE="USE_CUDA=OFF;USE_DCU=ON;TP_DCU_ARCH=gfx928\\;gfx936\\;gfx938;USE_MPI=OFF"
python -m build --wheel --no-isolation --outdir dist
```

`tensorplay/version.py` records `tp.version.dcu`, `tp.version.dcu_arch`, and `tp.version.hip` (with `tp.version.cuda = None`). `tools/build_simple_index.py` recognizes `+dtk*` and `+dcu*` (including optional dotted/hyphenated suffixes) alongside `+cu*`, `+rocm*`, `+hpcc*`, `+maca*`, and `+corex*`.

Both the `publish` and `nightly` workflows build the multi-arch `dtk2610` variant (with 6-shard `sccache` prewarm) for Python 3.11–3.13 on GitHub-hosted `ubuntu-24.04` runners by downloading and checksum-verifying the public DTK 26.10 tarball (see [`.github/actions/setup-dcu/action.yml`](../.github/actions/setup-dcu/action.yml)). These lanes do not have DCU hardware and validate the wheel through build plus import smoke only, publishing to `whl/dtk2610/` (stable) and `whl/nightly/dtk2610/` (nightly).

### Validating

```bash
# Core numerical, VMM, HIP Graph, FP8, FlashAttention-2 & Stax acceptance suite:
python3 benchmark/validate_dcu_backend.py --device cuda

# Multi-rank Gloo + RCCL collective validation:
python3 benchmark/validate_dcu_distributed.py

# Pytest backend suite (tp.dcu, VMMArena, DCUGraph, FA2, FP8, Profiler, Stax Gen-3):
pytest test/cuda/test_dcu_backend.py

# Head-to-head HIP-Event operator benchmark harness:
python3 benchmark/bench_dcu_ops.py
```

---

## Benchmarks (BW1000 `gfx936`)

Measured live on a single **Hygon BW1000 (`gfx936`, 80 CUs, 64 GiB HBM, wave64, DTK 26.04)** with HIP-Event timing (10 warmup / 50 timed iterations), one runtime per process, against the vendor reference build (`2.9.0+das.opt1.dtk2604` + Triton `3.3.0+das`). All **126 / 126** validation tests (`validate_dcu_backend.py` 82/82 + `validate_dcu_distributed.py` 20/20 + `pytest test/cuda/test_dcu_backend.py` 24/24) pass with 0 failures and 0 skips.

| Workload | TensorPlay (`-DUSE_DCU=ON`) | Vendor Reference (`2.9.0+das.dtk2604`) | Comparison / Notes |
| --- | ---: | ---: | --- |
| **GEMM `4096×4096` FP32** | **2.5201 ms (54.54 TF)** | 2.5207 ms (54.52 TF) | **1.00× (beats ref)** |
| **GEMM `4096×4096` FP16** | **0.4195 ms (327.66 TF)** | 0.4202 ms (327.08 TF) | **1.00× (beats ref)** |
| **GEMM `4096×4096` BF16** | **0.4099 ms (335.26 TF)** | 0.4115 ms (334.02 TF) | **1.00× (beats ref)** |
| **BMM `8×1024×1024` BF16** | **0.0781 ms (219.89 TF)** | — | Verified |
| **Elemwise `add` `16M` FP32** | **0.1543 ms (1,304.5 GB/s)** | 0.1571 ms (1,281.6 GB/s) | **1.02× faster** |
| **Elemwise `copy` `16M` FP32** | **0.1021 ms (1,314.2 GB/s)** | 0.1032 ms (1,301.1 GB/s) | **1.01× faster** |
| **Softmax `4096×4096` FP32** | **0.1108 ms (1,211.7 GB/s)** | 0.1529 ms (877.8 GB/s) | **1.38× faster** |
| **RMSNorm `4096×4096` FP32** (eager / Stax) | 0.1725 ms / **0.1122 ms (1,195.9 GB/s)** | 0.1736 ms (773.1 GB/s) | **1.55× faster (Stax)** |
| **RMSNorm `4096×4096` BF16** (Stax) | **0.0873 ms (769.0 GB/s)** | 0.0958 ms (700.8 GB/s) | **1.10× faster (Stax)** |
| **Conv2d `8×64×56×56 k3` FP32** | **0.0881 ms (20.99 TF)** | 0.0901 ms (20.53 TF) | **1.02× faster** |
| **Conv2d `8×64×56×56 k3` BF16** | **0.0462 ms (40.01 TF)** | 0.0642 ms (28.81 TF) | **1.39× faster** |
| **SDPA MHA `(2,8,1024,64)` FP16 non-causal / causal** | **0.2284 / 0.1149 ms (18.80 / 18.70 TF)** | 0.6933 / 0.8893 ms (6.19 / 2.41 TF) | **3.04× / 7.74× faster** (native wave64 FA2) |
| **SDPA MHA `(2,8,1024,64)` BF16 non-causal / causal** | **0.2375 / 0.1175 ms (18.09 / 18.27 TF)** | 0.7091 / 0.8894 ms (6.06 / 2.41 TF) | **2.99× / 7.57× faster** (native wave64 FA2) |
| **SDPA GQA `(2,32/8,1024,64)` FP16 causal** | **0.3240 ms (26.51 TF)** | 3.1675 ms (2.71 TF) | **9.78× faster** (native wave64 FA2) |
| **SDPA GQA `(2,32/8,1024,64)` BF16 causal** | **0.3408 ms (25.21 TF)** | 3.1809 ms (2.70 TF) | **9.33× faster** (native wave64 FA2) |
| **FP8 `_scaled_mm` `4096×4096` TW / RW / Block `1×128`** | **256.9 / 257.2 / 254.9 TF** (`M=1`: **441.9 GB/s**) | Unsupported (fails on `gfx936`) | **Native TensorPlay win** |
| **HIP Graph 100-op chain** | **375.9 us** (vs `1,280.3 us` eager) | — | **3.41× faster** |
| **Stax `(a+b).relu()*2` `16M` FP32** | **0.1533 ms (1,313.4 GB/s)** | — | **2.40× over eager** (`0.3680 ms`) |
| **Stax BF16 LLM Decoder (`2×1024`, GQA 32/8)** | **1.2809 ms** (0 graph breaks) | Crashes without external FA2 wheel | **1.32× over eager** (`1.6911 ms`) |
| **Stax Megakernel `B=1` Decode SwiGLU BF16** | **0.1021 ms (184.9 GB/s)** | — | **1.90× over eager** (`0.1943 ms`) |
| **Stax Persistent 14-op Decode Layer (`pos=255`)** | **0.1349 ms (190.5 GB/s)** | — | **6.62× over eager** (`0.8934 ms`) |

---

## Repository Layout

| Path | Role |
| --- | --- |
| `cmake/LoadDCU.cmake` | DTK discovery, `gfx936`/`gfx928`/`gfx938` targeting, `--gcc-toolchain` C++20 forwarding, `--offload-compress`, `tp_dcu_device` Ninja job pool |
| `cmake/Modules/FindRCCL.cmake` | DTK `librccl.so` / `rccl/rccl.h` discovery (`RCCL 2.22.3`) |
| `tools/amd_build/build_amd.py` | Content-diff `--incremental` hipify staging |
| `p10/src/backend/cuda/VMMArena.cpp`, `CUDAAllocator.cpp` | Native HIP VMM (4 KiB granularity, `expandable_segments:True`, `hipMallocAsync`) |
| `p10/src/backend/cuda/transformers/SdpaDcu.cuh` | Native wave64 `du_mma` FlashAttention-2 (FP16/BF16, MHA/GQA, causal, `with_lse`) |
| `p10/src/backend/cuda/ScaledBlasKernels.cpp`, `Fp8GemmKernels.cu` | Wave64 FP8 `_scaled_mm` (TensorWise / RowWise / BlockWise) |
| `tensorplay/dcu/__init__.py` | First-class `tp.dcu` namespace (`is_available`, `dtk_version`, `gcn_arch`, `DCUGraph`) |
| `tensorplay/compiler/backends/stax/target_registry.py` | `hcu-gfx936`, `hcu-gfx928`, `hcu-gfx938` specs and `detect_active_target()` DCU routing |
| `tensorplay/compiler/backends/stax/runtime/device_interface.py` | `"dcu"` / `"hcu"` CUDA-surface interface mapping |
| `tensorplay/compiler/backends/stax/runtime/triton_heuristics.py`, `codegen/triton_utils.py` | Wave64 `hcu` Triton heuristics (`num_warps`, `num_stages`, `pointer_range_32`) |
| `benchmark/validate_dcu_backend.py`, `benchmark/validate_dcu_distributed.py`, `benchmark/bench_dcu_ops.py` | Numerical, collective, and head-to-head BW1000 acceptance & benchmark scripts |

---

## License

Apache License 2.0, as the rest of the repository.

*Hygon and DCU are trademarks of Hygon Information Technology Co., Ltd. This project is not affiliated with or endorsed by Hygon Information Technology. The emblem and lockup above are used to identify the supported hardware.*
