<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/metax-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/metax-lockup.svg">
    <img src="images/metax-lockup.svg" alt="MetaX 沐曦" width="380">
  </picture>
</p>

<h1 align="center">MetaX (HPCC / MACA) Full-Stack Backend</h1>

<div align="center">
  <p>
    <strong>Production full-stack AI compute on MetaX 曦云 GPUs — unified across <a href="https://github.com/bluemoon-o2/TensorPlay">TensorPlay</a>, <a href="https://github.com/ohtensorplay/megainfer">MegaInfer</a>, <a href="https://github.com/ohtensorplay/megatrain">megaTrain</a>, and <a href="https://github.com/ohtensorplay/megarl">megaRL</a>.</strong>
  </p>
  <p>
    <a href="./metax.md"><strong>EN</strong></a> ·
    <a href="./metax.zh.md">中文</a> ·
    <a href="#executive-highlights">Highlights</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#full-stack-mega-ecosystem-benchmarks-c550">Mega Ecosystem Benchmarks</a> ·
    <a href="#operator-compiler--multi-gpu-benchmarks-c550">Operator &amp; Multi-GPU</a> ·
    <a href="#quick-start--building">Build &amp; Wheels</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/MetaX-C550%20%7C%20C500-23347A?style=flat-square&labelColor=11B5D1" alt="MetaX C550 | C500">
    <img src="https://img.shields.io/badge/HPCC-3.8.2.5-23347A?style=flat-square&labelColor=11B5D1" alt="HPCC 3.8.2.5">
    <img src="https://img.shields.io/badge/MACA-3.3.0-23347A?style=flat-square&labelColor=11B5D1" alt="MACA 3.3.0">
    <img src="https://img.shields.io/badge/Validation-24%2F24%20Pass-059669?style=flat-square&labelColor=23347A" alt="Validation 24/24 Pass">
    <img src="https://img.shields.io/badge/libp10.so-223.5%20MB-059669?style=flat-square&labelColor=23347A" alt="libp10.so 223.5 MB">
  </p>
</div>

---

## Executive Highlights

TensorPlay compiles its entire CUDA C++20/kernel stack in-tree for **MetaX C550 (`Mars X203`, HPCC 3.8.2, `htcc`, `htcore1002`)** and **MetaX C500 (MACA 3.3.0, `mxcc`, `xcore1000`)** with zero forks and a single `"cuda"` API surface. Every layer of the TensorPlay Mega Ecosystem — core operators, `stax` graph compilation, `MegaInfer` serving, `megaTrain` SFT/LoRA, and `megaRL` GRPO — runs natively on the same runtime.

| Dimension | Verified Result on MetaX C550 (64 GB HBM2e, BF16) | Reference / Hardware Context |
| --- | --- | --- |
| **`MegaInfer` Qwen3-0.6B Serving** | **Faster on 11/11 metrics** — **11.50 s** cold start, **85,580 tok/s** prefill, **15,869 tok/s** pure / **11,144 tok/s** E2E decode (`B=256`), 100% bit-exact greedy | **13.76×** faster cold start, **+26.6%** prefill, **+10%–+48%** E2E & **+26%–+65%** pure decode vs `vllm 0.28.0 + vllm-mars` |
| **`MegaInfer` Qwen3-8B Chip Saturation** | **1,413.7 GB/s (94.2% HBM2e peak)** at `B=1` (**86.1 tok/s**, 420W); **215.2 TFLOP/s (79.7% compute peak)** prefill (`B=8×2048`, 423W, 97% util) | **8.33×** faster cold start (`20.05 s` vs `166.99 s`); beats `vllm-mars` at `B=1/4/16`, matches `B=32` (`99.8%`), reaches **99% GPU util** at `B=64` |
| **`megaTrain` Fused CE + GQA `with_lse`** | `Qwen3-0.6B` eager 16K **19,948 tok/s**; `Qwen3-4B` full-param **3,742 tok/s (115.6 TF HFU)**; `Qwen3-8B` LoRA **132.3 TF HFU (49.0% peak)** | **-10.6 GB VRAM** on 151k-vocab models via native `_fused_ce_fwd`/`_bwd_inplace`; single-forward GQA FlashAttention backward (`0.00000` max diff, **1.19×** faster) |
| **`megaRL` Closed-Loop GRPO** | End-to-end ARM64 C550 pass: `MegaInfer` rollout (16 trajs / 732 tok) → math reward (`0.375`) + GRPO advantage → `megaTrain` LoRA update (**512.5 ms**) | Zero Rust toolchain required on ARM64 via portable fallback; live LoRA adapter hot-served back into `MegaInfer` |
| **Core Operators, FP8 & Multi-GPU** | **270.8 TF** FP16 GEMM · **193.9 TF** FP8 BlockWise `_scaled_mm` · **2.26×** faster SDPA · **1.47×** faster compiled RMSNorm · **43.91 GB/s** 2× MarsLink HCCL `all_reduce` | **24/24** backend validation pass; `--offload-compress` cuts `libp10.so` **10×** (`2.24 GB → 223.5 MB`); 2× C550 DDP & dual-GPU `VMMArena` verified |
| **Stax Gen-3 Megakernels & Multi-DSL** | Real 28L `Qwen3-0.6B` decode **211.8 tok/s (10.84×)** BF16 / **195.5 tok/s (10.01×)** Paged-KV W4A16; `MiniCPM5-15B` 160E/Top-16 MoE **188.8 us (23.27×, 570 GB/s)** / **178.4 us (24.63×)** W4A16 | **23/23** Gen-3 suite pass on C550 + ARM64; 64-lane `num_warps=2` 128-bit `v8i16` loads, post-compile `n_regs` deadlock-free admission, `hcfatbin+llir` analyzer, live `TileLang 0.1.9+hpcc`, zero-Python C11 `.play v2` (`0.00e+00`) |

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/metax/metax-c550-architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/metax/metax-c550-architecture-light.svg">
    <img src="images/metax/metax-c550-architecture-light.svg" alt="TensorPlay Mega Full-Stack Architecture on MetaX (HPCC / MACA)" width="100%">
  </picture>
</p>

### Why In-Tree (Zero Fork, Single `"cuda"` Surface)

Unlike accelerators with non-CUDA runtimes that plug into TensorPlay's out-of-tree `PrivateUse1` slot (such as `tensorplay-mlu` or `tensorplay-npu`), MetaX's HPCC and MACA stacks expose a CUDA-compatible device compiler (`htcc` / `mxcc`) and runtime libraries through `tools/cu-bridge`. Integrating MetaX **in-tree** under `-DUSE_METAX=ON` delivers three architectural advantages:

1. **Full CUDA kernel reuse with 64-lane wavefront tuning.** Elementwise, reduction, sorting, top-k, quantized GEMM, and normalization kernels compile directly from `p10/src/backend/cuda/` with `TP_WARP_SIZE=64`, full-bandwidth vectorized `StreamingAccess.cuh`, and branchless `BFloat16` RNE conversions.
2. **Direct C-API binding to native MetaX libraries.** Performance-critical paths bind straight to `libhcFlashAttn.so` (`mha_fwd_kvcache`, `mha_varlen_fwd`, GQA `mha_fwd`/`mha_bwd`), `libhcblas`/`libhcblasLt`, `libhctlassEx` (zero-copy Grouped GEMM for MoE), `libhcdnn`, `libhccl` (MarsLink collectives), and `libhcpti` (CUPTI-compatible profiling).
3. **One binary, zero application changes.** User code, `MegaInfer`, `megaTrain`, and `megaRL` target `"cuda"` and `tensorplay.cuda` identically across NVIDIA, AMD ROCm, and MetaX.

```python
import tensorplay as tp

x = tp.randn(4096, 4096, device="cuda", dtype=tp.bfloat16)  # speaks the unified "cuda" surface
y = (x @ x).relu()
print(tp.cuda.get_device_name(0), tp.version.metax_stack, tp.version.metax)
```

---

## Full-Stack Mega Ecosystem Benchmarks (C550)

All measurements below were captured on a single **MetaX C550 (`Mars X203`, 64 GB HBM2e, 1,500 GB/s peak bandwidth, 270 TFLOP/s BF16 peak, 450W TDP, `aarch64`, HPCC 3.8.2.5)** with live `ht-smi` hardware telemetry, running one runtime per process against official **`vllm 0.28.0 + vllm-mars`** on identical checkpoints, prompts, and sampling configurations.

### 1. `MegaInfer` — Real `Qwen3-0.6B` Serving (11/11 Sweep vs `vllm-mars`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/metax/metax-c550-qwen3-06b-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/metax/metax-c550-qwen3-06b-light.svg">
    <img src="images/metax/metax-c550-qwen3-06b-light.svg" alt="Qwen3-0.6B End-to-End Serving: MegaInfer vs vLLM-Mars on MetaX C550" width="100%">
  </picture>
</p>

Checkpoint: real Moark model `hf-models/Qwen-Qwen3-0.6B` (28 layers, `H=1024`, 16Q:8KV GQA, `D=128`, QK-Norm, `V=151,936`, BF16). Decode sweep uses `prompt=256`, `output=128`, greedy sampling, CUDA Graph buckets `(1..256)` with `decode_chunk_steps=8`, `mixed_prefill_chunk_size=16384`, and `emit_engine_events=False`.

| Workload | `vllm 0.28.0 (vllm-mars)` | `MegaInfer` (TensorPlay) | Delta vs `vllm-mars` |
| --- | ---: | ---: | ---: |
| **Cold Start** (load + KV pool + Graph capture) | 158.21 s | **11.50 s** | **13.76× faster** |
| **Greedy Repeat Determinism** (3 prompts) | — | **100% bit-exact (3/3)** | Verified |
| **Prefill `B=4×2048`** (8,192 tok) | 67,622 tok/s | **85,580 tok/s** (95.7 ms) | **+26.6%** |
| **Prefill `B=8×2048`** (16,384 tok) | 78,406 tok/s | **85,003 tok/s** (192.8 ms) | **+8.4%** |
| **Decode `B=1`** (E2E / Pure) | 266.0 tok/s | **393.8 / 435.2 tok/s** (2.30 ms TPOT) | **+48.0% E2E / +63.6% Pure** |
| **Decode `B=4`** (E2E / Pure) | 957.1 tok/s | **1,355.7 / 1,489.6 tok/s** (2.69 ms TPOT) | **+41.6% E2E / +55.6% Pure** |
| **Decode `B=16`** (E2E / Pure) | 2,847.7 tok/s | **4,180.3 / 4,712.7 tok/s** (3.40 ms TPOT) | **+46.8% E2E / +65.5% Pure** |
| **Decode `B=32`** (E2E / Pure) | 4,475.1 tok/s | **6,090.7 / 7,053.1 tok/s** (4.54 ms TPOT) | **+36.1% E2E / +57.6% Pure** |
| **Decode `B=64`** (E2E / Pure) | 6,241.0 tok/s | **6,882.1 / 7,882.4 tok/s** (8.12 ms TPOT) | **+10.3% E2E / +26.3% Pure** |
| **Decode `B=128`** (E2E / Pure) | 7,968.2 tok/s | **10,283.1 / 13,099.3 tok/s** (9.77 ms TPOT) | **+29.1% E2E / +64.4% Pure** |
| **Decode `B=256`** (E2E / Pure) | 9,631.4 tok/s | **11,143.8 / 15,868.7 tok/s** (16.13 ms TPOT) | **+15.7% E2E / +64.8% Pure** |

### 2. `Qwen3-8B` Hardware Saturation, `megaTrain` Scaling & `megaRL` GRPO

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/metax/metax-c550-8b-and-train-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/metax/metax-c550-8b-and-train-light.svg">
    <img src="images/metax/metax-c550-8b-and-train-light.svg" alt="Qwen3-8B Hardware Roofline and MegaTrain / MegaRL Scaling on MetaX C550" width="100%">
  </picture>
</p>

#### `MegaInfer` — `Qwen3-8B` (36L, `H=4096`, 32Q:8KV, `D=128`, 16.38 GB BF16)

| Workload | `vllm 0.28.0 (vllm-mars)` | `MegaInfer` (TensorPlay) | Hardware Telemetry (`ht-smi`) & Notes |
| --- | ---: | ---: | --- |
| **Cold Start** | 166.99 s | **20.05 s** | **8.33× faster** (6/6 Graph buckets captured) |
| **Prefill `B=4×2048`** | 14,446 tok/s | **13,424 tok/s** (211.3 TF) | 78.3% BF16 peak · 92% util · 368W |
| **Prefill `B=8×2048`** | 14,583 tok/s | **13,670 tok/s** (215.2 TF) | **79.7% BF16 peak · 97% util · 423W / 450W TDP** |
| **Decode `B=1`** (E2E / Pure) | 76.7 tok/s | **81.0 E2E / 86.1 Pure** (11.62 ms) | **1,413.7 GB/s (94.2% HBM2e peak!) · 420W (+12.3%)** |
| **Decode `B=4`** (E2E / Pure) | 291.0 tok/s | **302.8 E2E / 324.5 Pure** (12.33 ms) | **1,342.6 GB/s (89.5% HBM2e) · 398W (+11.5%)** |
| **Decode `B=16`** (Pure) | 1,091.6 tok/s | **1,144.9 tok/s** (13.98 ms) | **1,220.8 GB/s (81.4% HBM2e) · 94% util (+4.8%)** |
| **Decode `B=32`** (Pure) | 1,994.1 tok/s | **1,990.3 tok/s** (16.08 ms) | **1,103.4 GB/s · 92% util · 350W (99.8% of vLLM)** |
| **Decode `B=64`** (Pure) | 3,333.9 tok/s | **3,261.0 tok/s** (19.63 ms) | **973.2 GB/s · 99% GPU util · 385W** |
| **Decode `B=128`** (Pure) | 4,892.5 tok/s | **4,163.4 tok/s** (30.74 ms) | **98% GPU util · 398W** |

#### `megaTrain` & `megaRL` — Full-Param SFT, LoRA, Closed-Loop Serving & GRPO

| Workload (1× C550 64 GB, BF16) | tok/step | Throughput | MFU / HFU | Peak VRAM | Convergence / Status | `ht-smi` Peak |
| --- | ---: | ---: | --- | ---: | --- | --- |
| `Qwen3-0.6B` Full-Param Eager (Fused CE, **no ckpt**) | 16,384 | **19,948 tok/s** | 59.8 / 59.8 TF | 42.14 GB | Loss `7.72 → 1.97` | **95% / 341W** |
| `Qwen3-0.6B` Full-Param GradCkpt (GA=2) | 32,768 | **13,297 tok/s** | 44.5 / 56.2 TF | **20.82 GB** | Loss **`10.99 → 0.001`** | 93% / 326W |
| `Qwen3-0.6B` LoRA r=16 → **Export → `MegaInfer` Live Serve** | 16,384 | **13,466 tok/s** | 29.0 / 41.2 TF | 40.67 GB | Closed-loop **PASS** | **97% / 323W** |
| `Qwen3-4B` Full-Param GradCkpt (GA=2, Fused CE + GQA LSE) | 8,192 | **3,236 tok/s** | 76.4 / 99.9 TF | **46.65 GB** (-10.65 GB) | Loss `327 → 151` | 87% / 332W |
| `Qwen3-4B` Full-Param GradCkpt (**16K**, GA=2) | 16,384 | **3,742 tok/s** | **88.4 / 115.6 TF (42.8%)** | **58.01 GB** | Loss **`178.9 → 7.30`** | **92% / 368W** |
| `Qwen3-8B` LoRA r=16 GradCkpt (GA=2, Fused CE + GQA LSE) | 8,192 | **2,443 tok/s** | 78.8 / 116.0 TF | **30.90 GB** (-10.60 GB) | Loss `12.0 → 8.28` | 90% / 368W |
| `Qwen3-8B` LoRA r=16 GradCkpt (**16K**, GA=2) | 16,384 | **2,787 tok/s** | **89.9 / 132.3 TF (49.0%)** | **45.09 GB** | Loss **`7.48 → 0.30`** | **93% / 381W** |
| `Qwen3-8B` LoRA r=16 **Eager (no ckpt)** | 4,096 | **2,780 tok/s** | **89.7 TF pure MFU (33.2%)** | **45.08 GB** | Loss **`0.174 → 0.021`** | **93% / 379W** |
| **`megaRL` Closed-Loop GRPO** (`Qwen3-0.6B`, ARM64) | 16 trajs | 732 tok / 12.7 s rollout | 512.5 ms LoRA update | Fits single card | `mean_reward=0.375`, `loss=5.5e-4`, LoRA export **PASS** | Verified |

### 3. Stax Gen-3 Persistent Megakernels, Live `TileLang 0.1.9+hpcc` & ARM64 `.play v2` (C550)

The full Stax Gen-3 compiler suite (`test/stax/test_stax_nextgen.py`, **23/23 passing in 48.2 s**) is verified end-to-end on real MetaX C550 (`Mars X203`, 104 SMs, `warp_size=64`, `131072 regs/SM`) + ARM64 (`aarch64`) silicon:

- **64-lane warp-invariant geometry & zero-deadlock admission**: `_default_num_warps(target, 128)` automatically selects `num_warps=2` (`2×64 = 128` threads/CTA) on MetaX C550, unlocking **100% 128-bit `@llvm.htc.ldg.predicator.v8i16` weight loads** (`ld128=13, spills=0` on Qwen3-0.6B) and doubling SM wave residency; `_admit_and_launch_persistent_kernel` inspects actual post-compile `n_regs`/`shared` before first launch and re-verifies `ProgramDAG` joint residency so cooperative grid barriers never deadlock.
- **Native HPCC binary audit & live multi-DSL**: `stax analyze` parses `hcfatbin+llir` directly (`@llvm.htc.ldg.*`, `@llvm.htc.barrier`, hardware `n_regs`/`n_spills`), and `TileLangKernelProvider` runs live `TileLang 0.1.9+hpcc` (`target="auto" -> hpcc`) BF16 GEMM and fused SwiGLU GEMM directly on TensorPlay tensors.

| Stax Gen-3 Workload (Real C550 + ARM64 Silicon) | Latency / Throughput | Speedup vs Eager | Hardware Audit / Numerics |
| --- | ---: | ---: | --- |
| **Real 28L `Qwen3-0.6B` Decode — Stax Mega 1L×28 BF16** (`pos=255`) | **4.721 ms · 211.8 tok/s** | **10.84×** (28 vs 392 launches) | `ctas=416, warps=2, regs=198, spills=0, ld128=13, rel_err=3.38e-3` |
| **Real 28L `Qwen3-0.6B` Decode — Stax Paged-KV W4A16** (`pos=255`) | **5.116 ms · 195.5 tok/s** | **10.01×** (28 launches) | `ctas=416, warps=2, regs=160, spills=0, ld128=9, rel_err=3.29e-3` |
| **Real 28L `Qwen3-0.6B` Decode — Stax Mega 4L×7 BF16** (`pos=255`) | **6.797 ms · 147.1 tok/s** | **7.53×** (only 7 launches) | `ctas=312, warps=2, 3 waves/SM` auto-admitted |
| **Real `Qwen3-0.6B` L0 Decode MLP (`B=1` BF16 / W4A16 / FP8 / `B=8` TC)** | **87.7 / 90.1 / 92.8 / 78.2 us** | **4.10× / 3.99× / 3.87× / 5.29×** | Up to **241.3 GB/s** on single-layer L0 (`H=1024, I=3072`) |
| **`MiniCPM5-15B-A2.5B` Sparse MoE (`160E/Top16 + Shared`) — BF16 / W4A16** | **188.8 us / 178.4 us** (1 launch) | **23.27× / 24.63×** | **570.0 GB/s** BF16 · `spills=0` (both) · `rel_err=3.55e-3` |
| **Live `TileLang 0.1.9+hpcc` & `fused_swiglu_gemm`** (`M=1024`) | Native `hpcc` execution | Verified end-to-end | `rel_err=6.45e-3`, zero external framework imports |
| **ARM64 NEON Edge `Q4_0` + Zero-Python C11 `.play v2`** (`Qwen3-0.6B` L0) | **0.367 ms** (vs `0.672 ms` FP32) | **1.83× · 6.40× smaller** | `5.62 MB`, `zero_copy_mmap=1`, bit-exact **`0.00e+00`** diff |

---

## Operator, Compiler & Multi-GPU Benchmarks (C550)

Measured on the same MetaX C550 (`Mars X203`, `aarch64`, HPCC 3.8.2.5, `allow_tf32=True`), one library per process, against the vendor's reference build (`2.10.0+mars3.8.2.2`):

| Workload | TensorPlay | Vendor Reference | Comparison |
| --- | ---: | ---: | --- |
| `relu / exp / sigmoid / gelu` f32 (`16M`) | **0.093–0.095 ms (1,414–1,436 GB/s)** | 0.094–0.096 ms (1,399–1,429 GB/s) | **1.01× faster** |
| `sum / mean / max` f32 (`16M`) | **0.054–0.055 ms (1,215–1,237 GB/s)** | 0.059–0.060 ms (1,113–1,134 GB/s) | **1.09× faster** |
| `softmax` f32 (`4096×4096`) | **0.101 ms (1,331 GB/s)** | 0.101 ms (1,329 GB/s) | **1.00× tie** |
| `mm` f32 (TF32) / f16 (`4096×4096`) | **1.289 ms (106.7 TF) / 0.508 ms (270.8 TF)** | 1.288 ms / 0.507 ms | **1.00× tie (100% peak)** |
| `conv2d` f32 / f16 (`8×64×56×56 k3`) | **0.127 / 0.133 ms (14.56 / 13.93 TF)** | 0.139 / 0.148 ms (13.29 / 12.53 TF) | **1.09× / 1.11× faster** |
| `sdpa` f16 / bf16 (`2×8×1024×64`) | **0.087 / 0.087 ms (49.64 / 49.58 TF)** | 0.195 / 0.197 ms (22.03 / 21.80 TF) | **2.24× / 2.26× faster** |
| GQA `sdpa` fwd+bwd bf16 (`2×32/8×2048×128`) | **2.449 ms (`with_lse`, 0.00000 diff)** | 2.908 ms (recompute backward) | **1.19× faster** |
| `_scaled_mm` FP8 E4M3→BF16 tw / blk (`4096`) | **0.715 / 0.709 ms (192.2 / 193.9 TF)** | fails (`CUBLAS_STATUS_INVALID_VALUE`) | **5.2× over SW FP8; ref fails** |
| `stax` compiled `(a+b).relu()*2` (`16M`) | **0.138–0.140 ms (2.40×–2.42×)** | 0.141 ms (2.30×) | **faster** |
| `stax` compiled `RMSNorm` (`4096×4096` bf16) | **0.093–0.107 ms (5.05×–6.31×)** | 0.137 ms (3.95×) | **1.28×–1.47× faster** |
| `stax` compiled BF16 LLM Decoder Layer (`8192` tok, GQA 32/8) | **12.849 ms (638k tok/s, 0 graph breaks)** | 12.988 ms (631k tok/s, graph break) | **faster, zero graph breaks** |
| **2× C550 MarsLink HCCL** (`64 MB all_reduce`) | **43.91 GB/s busbw** | — | `hcclCommSplit`, DDP & dual-GPU `VMMArena` pass |

`benchmark/validate_metax_backend.py --device cuda` passes **24/24** cases on C550.

---

## Supported Operations & Hardware Matrix

| Area | Implementation in `-DUSE_METAX=ON` |
| --- | --- |
| **Elementwise, activations, reductions** | Shared CUDA kernels compiled by `htcc`/`mxcc` with `TP_WARP_SIZE=64`, vectorized `StreamingAccess.cuh`, multi-CTA `flat_global_reduce_kernel` with self-resetting arrival counter, branchless `BFloat16` RNE conversion, `__expf` + 16-bit `exp_cache` softmax, and native `relu.out` |
| **BLAS (`mm`, `addmm`, `bmm`, `_scaled_mm`)** | `hcblas`/`mcblas` & `hcblasLt` through cuBLAS compatibility headers (TF32, FP16/BF16 at 270.8 TF, and FP8 TensorWise / RowWise / DeepSeek `1×128 × 128×128` BlockWise at 192–194 TF on C550 BF16 tensor cores, plus native `hcblasLt` scale-layout adaptation on W600/C600) |
| **Transformers Attention** | Native FlashAttention v2 (`libhcFlashAttn.so` / `SdpaMetax.cpp`): FP16/BF16 forward & backward, zero-copy BHSD/BSHD, GQA/MQA single-forward `with_lse` backward, causal, softcap, sliding window, ALiBi, packed varlen `mha_varlen_fwd`, and dedicated split-KV paged decode `mha_fwd_kvcache` (`block_table` + `seqused_k`); falls back to `SdpaComposed.cpp` for FP32 or SDKs without `FlashAttn` |
| **Grouped GEMM & Quantized GEMM** | Zero-copy `libhctlassEx.so` (`GroupedGemmMetax.cpp` / `hctlassExGroupGemmBasic`) for MoE stacks + 64-wave `QuantGemmKernels.cu` (INT8/INT4 weight-only & W8A8 rescale); falls back to `GroupedGemmFallback.cpp` on SDKs without `tlassEx` |
| **Convolution** | Shared v7/v8 kernels against `hcdnn`/`mcdnn` (`CudnnFrontendCompat.h` with cached automatic fallback to TF32-aware autotuned descriptor path) |
| **Graph Compilation (`stax` Gen-3)** | `tp.compile` lowers through MetaX's 64-lane Triton backend (`hpcc`/`maca` heuristics, auto-populating `HPCC_PATH=/opt/hpcc`) and live `TileLang 0.1.9+hpcc`; supports automatic persistent megakernel elevation (`stax.megakernel=True`), post-compile `n_regs` deadlock-free residency admission, `num_warps=2` 128-bit `v8i16` loads, and `hcfatbin+llir` static analysis |
| **CUDA Graph Capture & Replay** | Full capture, instantiate, replay, and device-side decode self-loop (`MegaInfer` captures 9/9 buckets up to `B=256`); conditional nodes (CUDA ≥ 12.4) are cleanly version-gated |
| **Multi-GPU Collectives** | `ProcessGroupNCCL` backed by `libhccl.so` (HPCC 2.16.5) or `libmccl.so` (MACA) when `USE_NCCL=ON`: `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `hcclCommSplit`, `hcclMemAlloc`/`Free`, P2P `send`/`recv`, and `DistributedDataParallel` |
| **Virtual Memory & IPC** | CUDA VMM (`TP_CUDA_ALLOC_CONF=expandable_segments:True`, 2 MiB granularity `tp.cuda.VMMArena`) and Linux cross-process CUDA tensor & event IPC (`CUDAIPC.cpp`, `CUDAIPCSignals.cu`) |
| **Profiling** | Per-operation device time and kernel-level traces through `libhcpti.so` (HPCC) or `libmcpti.so` (MACA) via `tensorplay.profiler` |
| **Sparse Linear Algebra** | Solver library builds; sparse-solver handle creation is not supported by the runtime and raises cleanly when invoked |

### Platform Compatibility

| Component | MetaX C550 / Mars X203 (HPCC) | MetaX C500 (MACA) |
| --- | --- | --- |
| **Integration** | In-tree (`USE_METAX=ON`) | In-tree (`USE_METAX=ON`) |
| **Verified SDK** | HPCC 3.8.2.5 (`/opt/hpcc`) | MACA 3.3.0 (`/opt/maca`) |
| **Offload Arch / Driver** | `htcore1002` · `htcc` (`--offload-compress`) | `xcore1000` · `mxcc` |
| **Core Vendor Libraries** | `libhcFlashAttn`, `libhctlassEx`, `libhcblas/Lt`, `libhcdnn`, `libhccl` 2.16.5, `libhcpti` | `libmcblas`, `libmcdnn`, `libmccl`, `libmcpti` |
| **`libp10.so` Footprint** | **223.5 MB** (10× reduction via `--offload-compress` + compact `CUDALoops`) | ~2.24 GB (pre-compression) |
| **Multi-GPU Verification** | 2× Mars X203 (MarsLink `HT`, 43.91 GB/s `all_reduce`, DDP, dual-GPU VMM) | Single-GPU verified |

---

## Quick Start & Building

### Requirements

- MetaX C550 / Mars X203 (`ht-smi`, HPCC SDK ≥ 3.8.2 at `/opt/hpcc`) or MetaX C500 (`mx-smi`, MACA SDK ≥ 3.3.0 at `/opt/maca`), with `tools/cu-bridge` extracted
- CMake ≥ 3.18, Ninja, C++20 host compiler (optional `ccache` 4.x for fast incremental rebuilds)

```bash
# Auto-detected by cmake/LoadMACA.cmake:
export HPCC_PATH=/opt/hpcc               # C550 / Mars X203 (default arch: htcore1002)
# export MACA_PATH=/opt/maca             # C500 (default arch: xcore1000)
# export TP_MACA_DEVICE_ARCH=htcore1002  # optional arch override

cmake -S . -B build-metax -G Ninja \
  -DUSE_METAX=ON -DCMAKE_BUILD_TYPE=Release
ninja -C build-metax -j 6 p10
ninja -C build-metax -j 6 _C

# Verify 24/24 backend acceptance suite:
python3 benchmark/validate_metax_backend.py --device cuda
```

> **Build engineering details:** `USE_METAX` and `USE_CUDA` are mutually exclusive; a MetaX build keeps the `USE_CUDA` kernel code paths enabled while routing `.cu` translation units through `tp_maca_compile_object` on a memory- and cgroup-aware Ninja job pool (`tp_maca_device`, configurable via `TP_MACA_JOBS=<n>` and `TP_MACA_MB_PER_JOB`, default `3072`). `TP_MACA_USE_CCACHE=ON` wraps device compiles with `CCACHE_COMPILERCHECK=content`, and `TP_MACA_OFFLOAD_COMPRESS=ON` probes `--offload-compress` automatically (shrinking `libp10.so` from ~2.24 GB to **223.5 MB**).

### Publishing a Wheel

Because the HPCC/MACA SDK is licensed to hardware hosts and acceptance requires a physical card, MetaX wheels are built directly on a C550/C500 host and reused from `build-metax`:

```bash
# C550 / HPCC 3.8.2 (aarch64)
export HPCC_PATH=/opt/hpcc PATH=/opt/hpcc/htgpu_llvm/bin:$PATH
export TENSORPLAY_BUILD_VERSION=1.5.0+hpcc382
export TENSORPLAY_BUILD_NUMBER=1
export SKBUILD_BUILD_DIR=build-metax
export SKBUILD_CMAKE_DEFINE="USE_CUDA=OFF;USE_METAX=ON;USE_MPI=OFF"
python -m build --wheel --no-isolation --outdir dist

# C500 / MACA 3.3.0 (x86_64): use MACA_PATH=/opt/maca and +maca330
```

`tensorplay/version.py` records `tp.version.metax`, `tp.version.metax_arch`, `tp.version.metax_stack` (`"hpcc"` or `"maca"`), and the cu-bridge CUDA compatibility version in `tp.version.cuda`. `tools/build_simple_index.py` accepts `+hpcc*`, `+maca*`, and `+mars*` local labels alongside `+cu*`, `+rocm*`, and `+corex*`.

### Profiling

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
```

`ProfilerCupti.cpp` loads `libhcpti.so` (HPCC) or `libmcpti.so` (MACA) automatically so device kernel records arrive through the same profiler API as on NVIDIA.

---

## Repository Layout

| Path | Role |
| --- | --- |
| `cmake/LoadMACA.cmake` | HPCC/MACA SDK discovery, `htcc`/`mxcc` compile rules, `--offload-compress` probe, memory-aware job pool, host/device include isolation |
| `cmake/mc_fatbin_layout.ld` | Places `.mc_fatbin` after writable segments so host 32-bit relocations stay in range |
| `p10/src/backend/cuda/transformers/SdpaMetax.cpp` | Native `libhcFlashAttn` / `libmcFlashAttn` integration (`mha_fwd_kvcache`, `mha_varlen_fwd`, GQA `with_lse` fwd/bwd) |
| `p10/src/backend/cuda/GroupedGemmMetax.cpp` | Native `libhctlassEx` zero-copy Grouped GEMM for MoE |
| `p10/src/backend/cuda/CudnnFrontendCompat.h` | HPCC/MACA cuDNN v8 compatibility wrapper with cached descriptor fallback |
| `p10/src/backend/cuda/*.cu` | Shared CUDA device kernels compiled with `TP_WARP_SIZE=64` |
| `p10/src/ProfilerCupti.cpp` | `libhcpti.so` / `libmcpti.so` kernel profiler loader |
| `benchmark/validate_metax_backend.py` | 24-case backend acceptance suite |
| `docs/images/metax/gen_metax_charts.py` | Reproducible dual-theme SVG figure generator |

---

<details>
<summary><strong>Advanced Developer Notes: Single-TU Compilation &amp; Historical C500 / MACA 3.3.0 Verification</strong></summary>

### Compiling One Translation Unit (MACA / C500)

```bash
mxcc -c -std=c++20 -offload-arch=xcore1000 \
  -D__CUDACC__ -Xdevice -D__CUDA_ARCH__=800 -include climits \
  -I p10/include -I p10/src -I p10/src/backend/cuda -I tpx/include \
  -I build/generated -I build-metax/metax_cutlass_shim \
  -I /opt/maca/tools/cu-bridge/include -I /opt/maca/include \
  -I /opt/maca/include/mcr -I /opt/maca/include/mcblas \
  -I /opt/maca/include/mcdnn -I /opt/maca/include/mccl \
  -I /opt/maca/include/mcrand -I /opt/maca/include/mcfft \
  -I /opt/maca/include/mcsolver -I /opt/maca/include/mcsparse \
  -I /opt/maca/include/mctlass -I /opt/maca/include/mccub \
  -I /opt/maca/include/cute \
  -DUSE_CUDA -DUSE_CUDNN \
  p10/src/backend/cuda/CopyKernels.cu -o /tmp/copy.o
```

Host-only runtime-compilation units (`JitUtils.cpp`, `Jiterator.cpp`) compile via `mxcc`/`htcc` without `-offload-arch`, `-D__CUDACC__`, or `-Xdevice` so host standard-library definitions stay active while resolving SDK vector types.

### Historical C500 (MACA 3.3.0, Python 3.12) Bring-Up Summary

- **Graph compilation (`stax` warm on C500)**: `(a+b).relu()*2` 16M/64M **144 / 538 us (2.5× over eager, 1.35×–1.40× faster than reference compiler)**; `softmax` `65536×256` **151 us (4.3× over eager)**.
- **Workloads (`bf16`, one library per process, ratio = TensorPlay / reference)**: VL decode text/image **16.2 vs 33.4 / 29.0 ms/tok (0.49× / 0.56×)**; VL prefill **0.83× / 0.96×**; LLM prefill 128/512/2048 **0.84× / 0.87× / 0.98×**.
- **Correctness suites**: reduction suites **77 passed**, `test_sort_native.py` **24 passed**, `test_topk_native.py` **33 passed (1,120 randomized checks)**; CV & LLM training steps match the reference loss trajectory to 6 decimals and matmul gradients to `2e-7` relative.

</details>

---

## License

Apache License 2.0, as the rest of the repository.

*MetaX, 曦云 and 沐曦 are trademarks of MetaX Technologies Inc. This project is not affiliated with or endorsed by MetaX Technologies. The lockup above is the vendor's public logo, used to identify the supported hardware.*
