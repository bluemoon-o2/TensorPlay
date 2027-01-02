#include "Tensor.h"
#include "Context.h"
#include "CUDNNAttention.h"
#include "CUDAGenerator.h"
#include "Dispatcher.h"
#include "GatedDeltaKernels.h"
#include "CUDARuntime.h"
#include "CudaGemm.h"
#include "Exception.h"
#include "Allocator.h"
#include "GradMode.h"
#include "AttentionUtils.cuh"
#include "../composite/AttentionComposite.h"
#include "../composite/AttentionPrivate.h"
#include <cuda_runtime.h>
// Tensor-core primitive API: <mma.h> on the CUDA toolchain; on HIP the
// RDNA3 WMMA instruction backs a compatible subset (WmmaRocmCompat.cuh).
#if defined(USE_ROCM)
#include "WmmaRocmCompat.cuh"
#else
#include <mma.h>
#endif
#if defined(USE_DCU)
#include "SdpaDcu.cuh"
#endif
#include <optional>
#include <vector>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>
#include <type_traits>

// Native aligned flash reference.  This is the standalone CUDA/CUTE kernel
// source used for the schedule comparison; FLASHATTENTION_DISABLE_DROPOUT
//
// The kernel headers are the copy this tree keeps beside its launcher, not
// the ones the registered submodule carries.  That is the single definition
// of the launch parameters: the leaves under src/backend/cuda/transformers
// compile against this copy through FlashFwdLauncher.h, so a second copy
// reached from here would be a second definition of the same structure in the
// same namespace, and the two would agree only for as long as someone kept
// them edited together.
#if !defined(USE_ROCM) && \
    __has_include("flash/flash.h") && \
    __has_include("../../../../third_party/cutlass/include/cute/tensor.hpp")
#define TP_HAS_NATIVE_CUTE_FLASH 1
#include "FlashFwdParams.h"
#include "FlashBwdParams.h"
// The forward launcher picks the kernel by element type, head width and causal
// choice and is defined in a translation unit of its own, one leaf per file, so
// that no file holds every instantiation at once.  It is declared here, inside
// the namespace, because that is where the leaves it calls are declared.
namespace tensorplay_native_flash {
void run_mha_fwd(Flash_fwd_params& params, cudaStream_t stream,
                 bool force_split_kernel = false);
}  // namespace tensorplay_native_flash
#endif

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
       TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

#if defined(USE_ROCM)
// Host-side AMD architecture probe.  Device code picks the WMMA/MFMA path
// with __gfx*__ macros at compile time; host code (launch parameter choice)
// cannot, so it asks the runtime once per device.  Returns true for the
// CDNA families that expose MFMA but no RDNA3 wave32 WMMA instruction.
static bool tp_is_cdna_device() {
    static thread_local int cached_device = -1;
    static thread_local bool is_cdna = false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    if (cached_device != device) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) == hipSuccess) {
            const char* arch = prop.gcnArchName;
            is_cdna = (strncmp(arch, "gfx90a", 6) == 0) ||
                      (strncmp(arch, "gfx942", 6) == 0) ||
                      (strncmp(arch, "gfx950", 6) == 0) ||
                      (strncmp(arch, "gfx926", 6) == 0) ||
                      (strncmp(arch, "gfx928", 6) == 0) ||
                      (strncmp(arch, "gfx936", 6) == 0) ||
                      (strncmp(arch, "gfx938", 6) == 0);
        }
        cached_device = device;
    }
    return is_cdna;
}
#endif

#if defined(USE_ROCM) && \
    (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
// MFMA primitives for the CDNA flash-attention kernel.  The wave64
// f32_16x16x16_f16 matrix instruction distributes one 16x16x16 product
// over 64 lanes: each lane holds four A elements (one 16-column row slice),
// four B elements (one 16-row column slice) and four f32 accumulators.
// Operand addressing follows the instruction's data layout documented in
// the CDNA ISA reference.
using tp_mfma_f16x4 = _Float16 __attribute__((ext_vector_type(4)));
using tp_mfma_f32x4 = float __attribute__((ext_vector_type(4)));

__device__ inline tp_mfma_f32x4 tp_mfma_f32_f16(
    tp_mfma_f16x4 a, tp_mfma_f16x4 b, tp_mfma_f32x4 c) {
    return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0);
}

// Load one 16x16 row-major half tile from shared memory into the MFMA A
// operand layout (row = lane % 16, column = 4*(lane/16) + i).
__device__ inline tp_mfma_f16x4 tp_mfma_load_a(
    const __half* base, int ldm, int lane) {
    const _Float16* p = reinterpret_cast<const _Float16*>(base);
    tp_mfma_f16x4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r[i] = p[(lane % 16) * ldm + 4 * (lane / 16) + i];
    return r;
}

// Load one 16x16 half tile as the MFMA B operand (row = i + 4*(lane/16),
// column = lane % 16).  `base` points at the row-major tile start.
__device__ inline tp_mfma_f16x4 tp_mfma_load_b(
    const __half* base, int ldm, int lane) {
    const _Float16* p = reinterpret_cast<const _Float16*>(base);
    tp_mfma_f16x4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r[i] = p[(i + 4 * (lane / 16)) * ldm + (lane % 16)];
    return r;
}

// Store four f32 accumulator elements into a row-major float tile.
__device__ inline void tp_mfma_store_c(
    float* base, int ldm, int lane, tp_mfma_f32x4 c) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
        base[(i + 4 * (lane / 16)) * ldm + (lane % 16)] = c[i];
}

// Read four f32 accumulator elements from a row-major float tile.
__device__ inline tp_mfma_f32x4 tp_mfma_load_c(
    const float* base, int ldm, int lane) {
    tp_mfma_f32x4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r[i] = base[(i + 4 * (lane / 16)) * ldm + (lane % 16)];
    return r;
}
#endif


// Scaled dot-product attention forward.
// References:
//   - impl 0 (naive): textbook O(T^2 * D) math attention, scores in smem.
//   - impl 1 (flash): flash-attention-v1 style tiling with online softmax
//     (rescaling), no O(T^2) memory; kv tiled in blocks of Br.
//     cuda/attention.cu (FlashAttentionForwardKernel) — simplified to a
//     non-cutlass reference implementation.

namespace tensorplay {
namespace cuda {

template <typename DT>
Tensor sdpa_gemm_native(
    const Tensor& q, const Tensor& k, const Tensor& v,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Tq, int64_t Tkv, int64_t D,
    bool is_causal);

// The fused wide-precision schedule, defined in a translation unit of its own
// because its tile shape and its register budget belong to it alone.  A wide
// precision otherwise reaches a schedule that writes its score matrix out and
// reads it back twice, which for a wide context costs more than the operands
// themselves.  The schedule is built from instructions the AMD toolchain does
// not have, so on that toolchain it is absent and both arms below fall back to
// the composite.
#if !defined(USE_ROCM)
Tensor sdpa_wide_tiled_cuda(const Tensor& query, const Tensor& key,
                            const Tensor& value, bool is_causal);
// The same schedule with the row log-sum-exp written out, for the fused entry
// that returns it alongside the attention.
Tensor sdpa_wide_tiled_cuda_with_lse(const Tensor& query, const Tensor& key,
                                   const Tensor& value, bool is_causal,
                                   Tensor& lse);
#endif

namespace {

#define TP_CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
       TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

template <typename T>
__device__ inline T subwarp32ReduceMax(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    val = max(val, __shfl_down_sync(0xffffffffffffffffull, val, offset, 32));
  return val;
}

template <typename T>
__device__ inline T subwarp32ReduceSum(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xffffffffffffffffull, val, offset, 32);
  return val;
}

template <typename T>
__device__ inline T blockReduceMax(T val, T* smem) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  val = subwarp32ReduceMax(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : static_cast<T>(-INFINITY);
  if (wid == 0) val = subwarp32ReduceMax(val);
  if (threadIdx.x == 0) smem[0] = val;
  __syncthreads();
  return smem[0];
}

template <typename T>
__device__ inline T blockReduceSum(T val, T* smem) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  val = subwarp32ReduceSum(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : static_cast<T>(0);
  if (wid == 0) val = subwarp32ReduceSum(val);
  if (threadIdx.x == 0) smem[0] = val;
  __syncthreads();
  return smem[0];
}

// ---------------------------------------------------------------------------
// Fused short-sequence attention.
//
// One block owns one (batch, head) and keeps the whole score matrix in shared
// memory, so the probabilities are never written out: the query tile, the
// key tile and the value tile are staged, the scores are formed in place, the
// row reduction runs on that buffer, and the product with the value tile
// produces the output.  No part of a row is owned by a single lane, which is
// what lets a short sequence cost a few microseconds rather than a few hundred.
//
// Two choices keep the shared reads cheap.  A row of each staged tile is
// padded by one float, so a walk down the feature axis of a fixed row lands on
// consecutive banks instead of one bank stride D times over.  Each thread then
// holds a 4x4 patch of a product in registers, so an inner step costs eight
// shared reads per sixteen multiply-adds rather than one read per
// multiply-add.
//
// The host side admits a shape here only when the feature count is a multiple
// of four, which is what lets the staged moves and the stores travel four
// floats at a time, and only when the storage is a plain contiguous one, so the
// base address is the allocator's and therefore aligned well past what a
// four-float access needs.  Everything the gate declines keeps the kernel it
// had.
// ---------------------------------------------------------------------------

constexpr int kSdpaFusedMaxTokens = 64;
constexpr int kSdpaFusedMaxDim = 32;
constexpr int kSdpaFusedThreads = 128;
constexpr int kSdpaFusedTile = 4;
// The pad after each staged row.  It is one tile, not one float, so a row of a
// staged tile still begins on a sixteen-byte boundary -- which is what the
// four-float staged moves require -- while still moving the bank a walk down
// the feature axis of a fixed row off a single bank.  The host derives its
// shared-memory request from this same value; if the two ever disagree the
// kernel writes past the block's shared allocation, so there is exactly one
// definition of the pad and both sides name it.
constexpr int kSdpaFusedRowPad = kSdpaFusedTile;

template <typename DT>
__global__ void sdpa_fused_short_kernel(
    const DT* __restrict__ q, const DT* __restrict__ k,
    const DT* __restrict__ v, DT* __restrict__ out,
    float* __restrict__ lse_out, int64_t B, int64_t H, int64_t T, int64_t D,
    float scale, bool is_causal) {
  // The staged tiles are padded by one float along the feature axis and the
  // score buffer by one float along the key axis, for the same reason.  The
  // tile pad is four floats rather than one so a row of the tile still starts
  // on a sixteen-byte boundary, which is what the four-float staged moves need.
  const int dstride = static_cast<int>(D) + kSdpaFusedRowPad;
  const int tstride = static_cast<int>(T) + 1;
  extern __shared__ float smem[];
  float* s_q = smem;
  float* s_k = s_q + T * dstride;
  float* s_v = s_k + T * dstride;
  float* s_s = s_v + T * dstride;

  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  const int64_t base = bh * T * D;
  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);

  // Stage the three input tiles.  Their element count is a multiple of four
  // because the feature count is, so a four-float move never straddles a row.
  const int64_t count = T * D;
  for (int64_t i = tid; i < count / 4; i += nthreads) {
    const int64_t row = i / (D / 4);
    const int64_t col = (i % (D / 4)) * 4;
    const float4 qv = *reinterpret_cast<const float4*>(q + base + i * 4);
    const float4 kv = *reinterpret_cast<const float4*>(k + base + i * 4);
    const float4 vv = *reinterpret_cast<const float4*>(v + base + i * 4);
    *reinterpret_cast<float4*>(s_q + row * dstride + col) = qv;
    *reinterpret_cast<float4*>(s_k + row * dstride + col) = kv;
    *reinterpret_cast<float4*>(s_v + row * dstride + col) = vv;
  }
  // The one-float pad after each row is never read, but leaving shared memory
  // undefined is a trap for whoever reads the tile next, so clear it.
  const int64_t padded = T * dstride;
  for (int64_t i = count + tid; i < padded; i += nthreads) {
    if (i % dstride >= D) {
      s_q[i] = 0.f;
      s_k[i] = 0.f;
      s_v[i] = 0.f;
    }
  }
  __syncthreads();
  // Form the scores.  A thread owns a 4x4 patch, and the patch coordinates
  // come from the flat patch index so every thread does the same work.
  const int tiles = (static_cast<int>(T) + kSdpaFusedTile - 1) / kSdpaFusedTile;
  const int ntiles = tiles * tiles;
  for (int tile = tid; tile < ntiles; tile += nthreads) {
    const int ti = tile / tiles;
    const int tj = tile - ti * tiles;
    const int i0 = ti * kSdpaFusedTile;
    const int j0 = tj * kSdpaFusedTile;
    float acc[kSdpaFusedTile][kSdpaFusedTile];
#pragma unroll
    for (int u = 0; u < kSdpaFusedTile; ++u)
#pragma unroll
      for (int w = 0; w < kSdpaFusedTile; ++w) acc[u][w] = 0.f;
    for (int64_t d = 0; d < D; ++d) {
      float a[kSdpaFusedTile];
      float b[kSdpaFusedTile];
#pragma unroll
      for (int u = 0; u < kSdpaFusedTile; ++u)
        a[u] = (i0 + u < T) ? s_q[(i0 + u) * dstride + d] : 0.f;
#pragma unroll
      for (int w = 0; w < kSdpaFusedTile; ++w)
        b[w] = (j0 + w < T) ? s_k[(j0 + w) * dstride + d] : 0.f;
#pragma unroll
      for (int u = 0; u < kSdpaFusedTile; ++u)
#pragma unroll
        for (int w = 0; w < kSdpaFusedTile; ++w) acc[u][w] += a[u] * b[w];
    }
#pragma unroll
    for (int u = 0; u < kSdpaFusedTile; ++u) {
      if (i0 + u >= T) continue;
      for (int w = 0; w < kSdpaFusedTile; ++w) {
        const int j = j0 + w;
        if (j >= T) continue;
        // A causal call has no score past the query's own position.  Row zero
        // always keeps its own key, so a row is never left without one and the
        // normaliser is never taken from an empty row.
        s_s[(i0 + u) * tstride + j] =
            (is_causal && j > i0 + u) ? -INFINITY : acc[u][w] * scale;
      }
    }
  }
  __syncthreads();

  // Row reduction over the staged scores.  One warp per row, so a row's
  // maximum and its total are both tree reductions across the warp.  The
  // shuffle reduction leaves the total in the first lane only, so it is passed
  // back out to the whole warp before anyone uses it; a block-wide reduction
  // cannot be used here, because warps on different rows reach it a different
  // number of times.
  const int warps = nthreads >> 5;
  for (int64_t row = tid >> 5; row < T; row += warps) {
    const int lane = tid & 31;
    float mx = -INFINITY;
    for (int j = lane; j < T; j += 32) mx = max(mx, s_s[row * tstride + j]);
    mx = __shfl_sync(0xffffffffffffffffull, subwarp32ReduceMax(mx), 0, 32);
    float sum = 0.f;
    for (int j = lane; j < T; j += 32) {
      const float score = s_s[row * tstride + j];
      const float p = isfinite(score) ? expf(score - mx) : 0.f;
      s_s[row * tstride + j] = p;
      sum += p;
    }
    sum = __shfl_sync(0xffffffffffffffffull, subwarp32ReduceSum(sum), 0, 32);
    const float inv = (sum > 0.f) ? (1.f / sum) : 0.f;
    for (int j = lane; j < T; j += 32) s_s[row * tstride + j] *= inv;
    if (lane == 0 && lse_out != nullptr) lse_out[bh * T + row] = mx + logf(sum);
  }
  __syncthreads();

  // Product with the value tile, again a 4x4 patch per thread.
  const int dtile_n = (static_cast<int>(D) + kSdpaFusedTile - 1) / kSdpaFusedTile;
  const int dtiles = tiles * dtile_n;
  for (int tile = tid; tile < dtiles; tile += nthreads) {
    const int ti = tile / dtile_n;
    const int tj = tile - ti * dtile_n;
    const int i0 = ti * kSdpaFusedTile;
    const int d0 = tj * kSdpaFusedTile;
    float acc[kSdpaFusedTile][kSdpaFusedTile];
#pragma unroll
    for (int u = 0; u < kSdpaFusedTile; ++u)
#pragma unroll
      for (int w = 0; w < kSdpaFusedTile; ++w) acc[u][w] = 0.f;
    for (int64_t j = 0; j < T; ++j) {
      float p[kSdpaFusedTile];
      float w[kSdpaFusedTile];
#pragma unroll
      for (int u = 0; u < kSdpaFusedTile; ++u)
        p[u] = (i0 + u < T) ? s_s[(i0 + u) * tstride + j] : 0.f;
#pragma unroll
      for (int e = 0; e < kSdpaFusedTile; ++e)
        w[e] = (d0 + e < D) ? s_v[j * dstride + d0 + e] : 0.f;
#pragma unroll
      for (int u = 0; u < kSdpaFusedTile; ++u)
#pragma unroll
        for (int e = 0; e < kSdpaFusedTile; ++e) acc[u][e] += p[u] * w[e];
    }
#pragma unroll
    for (int u = 0; u < kSdpaFusedTile; ++u) {
      if (i0 + u >= T) continue;
#pragma unroll
      for (int e = 0; e < kSdpaFusedTile; ++e) {
        if (d0 + e >= D) continue;
        out[base + (i0 + u) * D + d0 + e] = from_float<DT>(acc[u][e]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// impl 0: naive math attention. One block per (b, h, t). scores row in smem.
// Requires T <= 4096 (scores fit in shared memory).
// ---------------------------------------------------------------------------

__global__ void sdpa_naive_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out,
    int64_t B, int64_t H, int64_t T, int64_t D, float scale, bool is_causal) {
  extern __shared__ float smem[];  // scores[T] + blockDim floats
  float* scores = smem;
  float* red = smem + T;

  int64_t bh = blockIdx.x;
  int64_t t = blockIdx.y;
  int64_t b = bh / H, h = bh % H;
  int64_t bhT = (b * H + h) * T;
  const float* q_row = q + (bhT + t) * D;
  const float* k_base = k + bhT * D;
  const float* v_base = v + bhT * D;
  float* out_row = out + (bhT + t) * D;

  for (int64_t kk = threadIdx.x; kk < T; kk += blockDim.x) {
    if (is_causal && kk > t) {
      scores[kk] = -INFINITY;
      continue;
    }
    const float* k_row = k_base + kk * D;
    float s = 0.f;
    for (int64_t d = 0; d < D; ++d)
      s += q_row[d] * k_row[d];
    scores[kk] = s * scale;
  }
  __syncthreads();

  float mx = -INFINITY;
  for (int64_t kk = threadIdx.x; kk < T; kk += blockDim.x)
    mx = max(mx, scores[kk]);
  mx = blockReduceMax(mx, red);

  float sum = 0.f;
  for (int64_t kk = threadIdx.x; kk < T; kk += blockDim.x) {
    float e = expf(scores[kk] - mx);
    scores[kk] = e;
    sum += e;
  }
  sum = blockReduceSum(sum, red);
  for (int64_t kk = threadIdx.x; kk < T; kk += blockDim.x)
    scores[kk] /= sum;
  __syncthreads();  // output phase reads all of scores; must wait for the division

  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.f;
    for (int64_t kk = 0; kk < T; ++kk)
      acc += scores[kk] * v_base[kk * D + d];
    out_row[d] = acc;
  }
}

// ---------------------------------------------------------------------------
// impl 1: flash-attention-v1 style tiling + online softmax.
// One block per (b, h, q-tile of Bq rows); kv processed in tiles of Br.
// Supports T of any size; D <= 128. fp32/fp16/bf16 inputs.
// ---------------------------------------------------------------------------

template <typename DT>
__global__ void sdpa_flash_kernel(
    const DT* __restrict__ q, const DT* __restrict__ k, const DT* __restrict__ v,
    DT* __restrict__ out,
    int64_t B, int64_t H, int64_t T, int64_t D, float scale, bool is_causal) {
  constexpr int Bq = 16, Br = 16, kThreads = 128;
  // smem layout: q_s[Bq*128] | s_s[Bq*Br] | m_s[Bq] | l_s[Bq] | mnew_s[Bq] |
  //              alpha_s[Bq] | acc_s[Bq*128] | red_s[Bq*8]
  extern __shared__ float smem[];
  float* q_s = smem;
  float* s_s = q_s + Bq * 128;
  float* m_s = s_s + Bq * Br;
  float* l_s = m_s + Bq;
  float* mnew_s = l_s + Bq;
  float* alpha_s = mnew_s + Bq;
  float* acc_s = alpha_s + Bq;
  float* red_s = acc_s + Bq * 128;

  int64_t bh = blockIdx.x;
  int64_t q_tile = blockIdx.y;
  int64_t b = bh / H, h = bh % H;
  int64_t bhT = (b * H + h) * T;
  const DT* q_base = q + bhT * D;
  const DT* k_base = k + bhT * D;
  const DT* v_base = v + bhT * D;
  DT* out_base = out + bhT * D;

  int qk_lane = threadIdx.x & 15;
  int lane8 = threadIdx.x >> 4;  // 0..7

  // q tile stored as [Bq][128] (stride matches the score loop's q_row access);
  // entries beyond D are zeroed.
  for (int d = threadIdx.x; d < Bq * 128; d += kThreads) {
    int qk = d / 128, dd = d % 128;
    int64_t qg = q_tile * Bq + qk;
    q_s[d] = (qg < T && dd < D) ? to_float(q_base[qg * D + dd]) : 0.f;
  }
  if (threadIdx.x < Bq) {
    m_s[threadIdx.x] = -INFINITY;
    l_s[threadIdx.x] = 0.f;
  }
  for (int d = threadIdx.x; d < Bq * 128; d += kThreads)
    acc_s[d] = 0.f;
  __syncthreads();

  for (int64_t kk0 = 0; kk0 < T; kk0 += Br) {
    // 1. scores[Bq][Br]: each thread computes 2 entries (idx = qk*Br + kk)
    for (int half = 0; half < 2; ++half) {
      int idx = threadIdx.x + half * kThreads;
      int qk = idx >> 4, kk = idx & 15;
      int64_t kk_g = kk0 + kk;
      int64_t qg = q_tile * Bq + qk;
      float s = -INFINITY;
      if (kk_g < T && (!is_causal || qg >= kk_g)) {
        const DT* k_row = k_base + kk_g * D;
        const float* q_row = q_s + qk * 128;
        float dot = 0.f;
        for (int64_t d = 0; d < D; ++d)
          dot += q_row[d] * to_float(k_row[d]);
        s = dot * scale;
      }
      s_s[idx] = s;
    }
    __syncthreads();

    // 2. online softmax: per q-row, 8 lanes each max over 2 scores
    float mnew = -INFINITY;
    for (int i = lane8; i < Br; i += 8)
      mnew = max(mnew, s_s[qk_lane * Br + i]);
    red_s[qk_lane * 8 + lane8] = mnew;
    __syncthreads();
    if (lane8 == 0) {
      float m = -INFINITY;
      for (int i = 0; i < 8; ++i) m = max(m, red_s[qk_lane * 8 + i]);
      m = max(m, m_s[qk_lane]);
      float alpha = expf(m_s[qk_lane] - m);
      float rowsum = 0.f;
      for (int i = 0; i < Br; ++i)
        rowsum += expf(s_s[qk_lane * Br + i] - m);
      l_s[qk_lane] = l_s[qk_lane] * alpha + rowsum;
      m_s[qk_lane] = m;
      mnew_s[qk_lane] = m;
      alpha_s[qk_lane] = alpha;
    }
    __syncthreads();

    // 3. accumulate: thread (qk_lane, lane8) owns d in {lane8, lane8+8, ...}
    for (int d = lane8; d < D; d += 8) {
      float a = acc_s[qk_lane * 128 + d] * alpha_s[qk_lane];
      for (int kk = 0; kk < Br; ++kk) {
        float p = expf(s_s[qk_lane * Br + kk] - mnew_s[qk_lane]);
        if (p > 0.f) {
          int64_t kk_g = kk0 + kk;
          a += p * to_float(v_base[kk_g * D + d]);
        }
      }
      acc_s[qk_lane * 128 + d] = a;
    }
    __syncthreads();
  }

  // 4. normalize and write out
  int64_t qg = q_tile * Bq + qk_lane;
  if (qg < T && l_s[qk_lane] > 0.f) {
    for (int d = lane8; d < D; d += 8)
      out_base[qg * D + d] = from_float<DT>(acc_s[qk_lane * 128 + d] / l_s[qk_lane]);
  }
}

// Warp-tiled online-softmax attention.  The original impl=1 kernel assigns
// one thread to each score and serializes all D dot-product terms in that
// thread.  That is functional but leaves tensor-core capable GPUs mostly
// idle for Llama's D=128 heads.  This variant assigns one warp to one query
// row: lanes cooperate on the D reduction and then accumulate V in parallel.
// It keeps the O(T) workspace and exact causal semantics of impl=1 while
// avoiding the O(T^2) score materialization used by impl=2.
template <typename DT>
__global__ void sdpa_warp_flash_kernel(
    const DT* __restrict__ q, const DT* __restrict__ k,
    const DT* __restrict__ v, DT* __restrict__ out,
    int64_t B, int64_t H, int64_t T, int64_t D, float scale,
    bool is_causal) {
  constexpr int q_rows_per_block = 4;
  constexpr int k_tile = 64;
  constexpr int warp_threads = 32;
  constexpr unsigned long long full_mask = 0xffffffffffffffffull;

  const int lane = threadIdx.x & (warp_threads - 1);
  const int warp = threadIdx.x / warp_threads;
  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  const int64_t qg = static_cast<int64_t>(blockIdx.y) * q_rows_per_block + warp;
  if (qg >= T) return;

  const int64_t bh_base = bh * T * D;
  const DT* q_row = q + bh_base + qg * D;
  const DT* k_base = k + bh_base;
  const DT* v_base = v + bh_base;
  DT* out_row = out + bh_base + qg * D;

  // Lane 0 writes one score/probability row; the rest of the warp consumes
  // it after the warp-local barriers.  Four independent rows share one
  // block, so the shared footprint is only 1 KiB.
  __shared__ float probabilities[q_rows_per_block][k_tile];

  float accumulator[4] = {0.f, 0.f, 0.f, 0.f};
  float row_max = -INFINITY;
  float row_sum = 0.f;

  for (int64_t k0 = 0; k0 < T; k0 += k_tile) {
    for (int kk = 0; kk < k_tile; ++kk) {
      const int64_t kg = k0 + kk;
      float dot = 0.f;
      if (kg < T && (!is_causal || kg <= qg)) {
        const DT* k_row = k_base + kg * D;
        for (int64_t d = lane; d < D; d += warp_threads)
          dot += to_float(q_row[d]) * to_float(k_row[d]);
        for (int offset = 16; offset > 0; offset >>= 1)
          dot += __shfl_down_sync(full_mask, dot, offset, 32);
        if (lane == 0) probabilities[warp][kk] = dot * scale;
      } else if (lane == 0) {
        probabilities[warp][kk] = -INFINITY;
      }
    }
    __syncwarp(full_mask);

    float alpha_lane = 0.f;
    if (lane == 0) {
      float tile_max = -INFINITY;
      for (int kk = 0; kk < k_tile; ++kk)
        tile_max = max(tile_max, probabilities[warp][kk]);
      const float new_max = max(row_max, tile_max);
      alpha_lane = isfinite(row_max) ? expf(row_max - new_max) : 0.f;
      float tile_sum = 0.f;
      for (int kk = 0; kk < k_tile; ++kk) {
        const float score = probabilities[warp][kk];
        const float p = isfinite(score) ? expf(score - new_max) : 0.f;
        probabilities[warp][kk] = p;
        tile_sum += p;
      }
      row_sum = row_sum * alpha_lane + tile_sum;
      row_max = new_max;
    }
    __syncwarp(full_mask);

    const float alpha = __shfl_sync(full_mask, alpha_lane, 0, 32);
    for (int j = 0; j < 4; ++j) {
      const int64_t d = lane + static_cast<int64_t>(j) * warp_threads;
      if (d >= D) continue;
      float value = accumulator[j] * alpha;
      for (int kk = 0; kk < k_tile; ++kk) {
        const int64_t kg = k0 + kk;
        if (kg < T) {
          value += probabilities[warp][kk] * to_float(v_base[kg * D + d]);
        }
      }
      accumulator[j] = value;
    }
    __syncwarp(full_mask);
  }

  const float normalizer = __shfl_sync(full_mask, row_sum, 0, 32);
  if (normalizer > 0.f) {
    for (int j = 0; j < 4; ++j) {
      const int64_t d = lane + static_cast<int64_t>(j) * warp_threads;
      if (d < D)
        out_row[d] = from_float<DT>(accumulator[j] / normalizer);
    }
  }
}

// A compact FP16 Tensor Core attention path for the Llama head shape
// (D=128).  It follows the same fused QK -> online softmax -> PV structure
// TensorPlay tensor ABI and dispatcher independent.  One block owns 16 query
// rows of one head; four warps compute QK tiles and eight warps compute the
// PV output tiles.  The 16 remaining warps each own one online-softmax row.
//
// WMMA primitives exist only for compute capability 7.0 and newer CUDA
// targets; the toolkit omits the namespace from older device passes, so the
// kernels below are compiled only for the targets that expose them.  The HIP
// compatibility header defines the namespace for every target it serves.
#if defined(USE_ROCM) || !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
__device__ inline __half tp_half_to_cuda(tensorplay::Half value) {
  return *reinterpret_cast<const __half*>(&value);
}

__device__ inline tensorplay::Half tp_half_from_cuda(__half value) {
  tensorplay::Half result;
  result.x = __half_as_ushort(value);
  return result;
}

__global__ void sdpa_wmma_flash_half_kernel(
    const tensorplay::Half* __restrict__ q,
    const tensorplay::Half* __restrict__ k,
    const tensorplay::Half* __restrict__ v,
    tensorplay::Half* __restrict__ out,
    int64_t B, int64_t H, int64_t T, int64_t D, float scale,
    bool is_causal) {
#if defined(USE_DCU)
  // DCU targets use the native wave64 du_mma FlashAttention-2 path; omit the
  // dead wave32 WMMA fallback body to avoid unrolling 3K+ shuffle ops.
  (void)q; (void)k; (void)v; (void)out; (void)B; (void)H; (void)T; (void)D;
  (void)scale; (void)is_causal;
#else
  using namespace nvcuda;
  constexpr int q_tile = 16;
  constexpr int k_tile = 64;
  constexpr int tile_d = 128;
  constexpr int threads = 512;
  constexpr unsigned long long full_mask = 0xffffffffffffffffull;

  const int thread = threadIdx.x;
  const int warp = thread >> 5;
  const int lane = thread & 31;
  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  const int64_t q0 = static_cast<int64_t>(blockIdx.y) * q_tile;
  const int64_t bh_base = bh * T * D;

  __shared__ __half k_s[k_tile][tile_d];
  __shared__ __half v_s[k_tile][tile_d];
  __shared__ float score_s[q_tile][k_tile];
  __shared__ __half p_s[q_tile][k_tile];
  __shared__ float acc_s[q_tile][tile_d];
  __shared__ float row_max[q_tile];
  __shared__ float row_sum[q_tile];
  __shared__ float row_alpha[q_tile];

  if (thread < q_tile) {
    row_max[thread] = -INFINITY;
    row_sum[thread] = 0.f;
    row_alpha[thread] = 0.f;
  }
  for (int idx = thread; idx < q_tile * tile_d; idx += threads) {
    const int qr = idx / tile_d;
    const int d = idx % tile_d;
    acc_s[qr][d] = 0.f;
  }
  __syncthreads();

  // Causal attention never needs key tiles past the end of the query tile
  // (rows q0..q0+15 only attend to keys 0..q0+15); the non-causal walk must
  // cover the whole key axis.  The final tile may still contain masked
  // columns either way.
  const int64_t last_k =
      is_causal ? min(T, q0 + q_tile) : T;
  for (int64_t k0 = 0; k0 < last_k; k0 += k_tile) {
    for (int idx = thread; idx < k_tile * tile_d; idx += threads) {
      const int kr = idx / tile_d;
      const int d = idx % tile_d;
      const int64_t kg = k0 + kr;
      const bool valid = kg < T && d < D;
      k_s[kr][d] = valid
          ? tp_half_to_cuda(k[bh_base + kg * D + d])
          : __float2half(0.f);
      v_s[kr][d] = valid
          ? tp_half_to_cuda(v[bh_base + kg * D + d])
          : __float2half(0.f);
    }
    __syncthreads();

    // QK^T: one warp owns each 16x16 score tile.  The column-major view of
    // K reads the row-major shared tile as K^T without another transpose.
    if (warp < q_tile / 16 * k_tile / 16) {
      const int n0 = (warp % (k_tile / 16)) * 16;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
                     wmma::row_major> a_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
                     wmma::col_major> b_frag;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
      wmma::fill_fragment(c_frag, 0.f);
      for (int d0 = 0; d0 < tile_d; d0 += 16) {
        const int64_t q_offset = bh_base + q0 * D + d0;
        const __half* q_ptr = reinterpret_cast<const __half*>(q + q_offset);
        wmma::load_matrix_sync(a_frag, q_ptr, D);
        wmma::load_matrix_sync(b_frag, &k_s[n0][d0], tile_d);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
      wmma::store_matrix_sync(&score_s[0][n0], c_frag, k_tile,
                              wmma::mem_row_major);
    }
    __syncthreads();

    // Online softmax: one warp per query row, with lanes walking the 64-key
    // tile.  The score tile is rewritten in place as half probabilities for
    // the following Tensor Core PV multiply.
    if (warp < q_tile) {
      const int qr = warp;
      const int64_t qg = q0 + qr;
      float maximum = -INFINITY;
      for (int kk = lane; kk < k_tile; kk += 32) {
        const int64_t kg = k0 + kk;
        float score = score_s[qr][kk] * scale;
        if (is_causal && kg > qg) score = -INFINITY;
        if (kg >= T || qg >= T) score = -INFINITY;
        score_s[qr][kk] = score;
        maximum = max(maximum, score);
      }
      maximum = warpReduceMax(maximum);
      maximum = __shfl_sync(full_mask, maximum, 0);

      float alpha = 0.f;
      if (lane == 0) {
        const float old_max = row_max[qr];
        const float new_max = max(old_max, maximum);
        alpha = isfinite(old_max) ? expf(old_max - new_max) : 0.f;
        float tile_sum = 0.f;
        for (int kk = 0; kk < k_tile; ++kk) {
          const float score = score_s[qr][kk];
          const float probability = isfinite(score)
              ? expf(score - new_max) : 0.f;
          p_s[qr][kk] = __float2half(probability);
          tile_sum += probability;
        }
        row_max[qr] = new_max;
        row_sum[qr] = row_sum[qr] * alpha + tile_sum;
        row_alpha[qr] = alpha;
      }
    }
    __syncthreads();

    // Rescale the previous numerator before adding this tile's P@V.
    for (int idx = thread; idx < q_tile * tile_d; idx += threads) {
      const int qr = idx / tile_d;
      acc_s[qr][idx % tile_d] *= row_alpha[qr];
    }
    __syncthreads();

    // PV: eight warps cover the eight 16-column tiles of the D=128 output.
    if (warp < tile_d / 16) {
      const int d0 = warp * 16;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
                     wmma::row_major> a_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
                     wmma::row_major> b_frag;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
      wmma::load_matrix_sync(c_frag, &acc_s[0][d0], tile_d,
                              wmma::mem_row_major);
      for (int k1 = 0; k1 < k_tile; k1 += 16) {
        wmma::load_matrix_sync(a_frag, &p_s[0][k1], k_tile);
        wmma::load_matrix_sync(b_frag, &v_s[k1][d0], tile_d);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
      wmma::store_matrix_sync(&acc_s[0][d0], c_frag, tile_d,
                              wmma::mem_row_major);
    }
    __syncthreads();
  }

  for (int idx = thread; idx < q_tile * tile_d; idx += threads) {
    const int qr = idx / tile_d;
    const int d = idx % tile_d;
    const int64_t qg = q0 + qr;
    if (qg < T && d < D && row_sum[qr] > 0.f) {
      out[bh_base + qg * D + d] = tp_half_from_cuda(
          __float2half(acc_s[qr][d] / row_sum[qr]));
    }
  }
#endif
}

// Q/K/V tiles on chip while the online softmax advances through the keys.
// The first WMMA prototype above used 512 threads for a 16-row tile; most of
// those warps were idle in each phase.  This variant follows the useful part
// 64x64 tile, Q is loaded once, and each warp carries two 16-column output
// fragments.  The Q/accumulator buffers are overlaid because Q is dead after
// the last PV iteration.
struct TpWmmaFlashShared {
  __half q[64][128];
  __half k[64][128];
  __half v[64][128];
  float score[64][64];
  __half probability[64][64];
  float row_max[64];
  float row_sum[64];
  float row_alpha[64];
};

__global__ void sdpa_wmma_flash_half_4warp_kernel(
    const tensorplay::Half* __restrict__ q,
    const tensorplay::Half* __restrict__ k,
    const tensorplay::Half* __restrict__ v,
    tensorplay::Half* __restrict__ out,
    int64_t B, int64_t H, int64_t T, int64_t D, float scale,
    bool is_causal) {
#if defined(USE_DCU)
  (void)q; (void)k; (void)v; (void)out; (void)B; (void)H; (void)T; (void)D;
  (void)scale; (void)is_causal;
#else
  using namespace nvcuda;
  constexpr int q_tile = 64;
  constexpr int k_tile = 64;
  constexpr int tile_d = 128;
  constexpr int warps = 4;
  constexpr int threads = warps * 32;
  constexpr unsigned long long full_mask = 0xffffffffffffffffull;
  constexpr float log2e = 1.4426950408889634f;

  extern __shared__ unsigned char smem_raw[];
  TpWmmaFlashShared& smem = *reinterpret_cast<TpWmmaFlashShared*>(smem_raw);
  const int thread = threadIdx.x;
  const int warp = thread >> 5;
  const int lane = thread & 31;
  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  const int64_t q0 = static_cast<int64_t>(blockIdx.y) * q_tile;
  const int64_t bh_base = bh * T * D;

  // Load Q once per query block.  The half representation is ABI-compatible
  // with CUDA's __half, so no conversion kernel or temporary tensor is
// needed on the hot path.
  for (int idx = thread; idx < q_tile * tile_d; idx += threads) {
    const int qr = idx / tile_d;
    const int d = idx % tile_d;
    const int64_t qg = q0 + qr;
    smem.q[qr][d] =
        (qg < T && d < D)
        ? *reinterpret_cast<const __half*>(q + bh_base + qg * D + d)
        : __float2half(0.f);
  }
  if (thread < q_tile) {
    smem.row_max[thread] = -INFINITY;
    smem.row_sum[thread] = 0.f;
    smem.row_alpha[thread] = 0.f;
  }
  __syncthreads();

  // The largest query in this block is q0 + 63.  Causal attention therefore
  // never needs a key tile beginning after that row; the non-causal walk
  // covers the whole key axis.
  const int64_t last_k = is_causal ? min(T, q0 + q_tile) : T;

  using AccFragment =
      wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
  // One warp owns a 16-column output strip and all four 16-row strips.  The
  // eight fragments fit in registers and are reused across key tiles.
  AccFragment accum[4][2];
  if (warp < warps) {
#pragma unroll
    for (int qr_tile = 0; qr_tile < 4; ++qr_tile) {
#pragma unroll
      for (int d_tile = 0; d_tile < 2; ++d_tile)
        wmma::fill_fragment(accum[qr_tile][d_tile], 0.f);
    }
  }
  bool first_tile = true;

  for (int64_t k0 = 0; k0 < last_k; k0 += k_tile) {
    for (int idx = thread; idx < k_tile * tile_d; idx += threads) {
      const int kr = idx / tile_d;
      const int d = idx % tile_d;
      const int64_t kg = k0 + kr;
      const bool valid = kg < T && d < D;
      smem.k[kr][d] = valid
          ? *reinterpret_cast<const __half*>(k + bh_base + kg * D + d)
          : __float2half(0.f);
      smem.v[kr][d] = valid
          ? *reinterpret_cast<const __half*>(v + bh_base + kg * D + d)
          : __float2half(0.f);
    }
    __syncthreads();

    // QK^T: warp w owns one 16-column key strip and walks the four query
    // strips.  This is the same 16x16 Tensor Core decomposition used by the
    if (warp < warps) {
      const int n0 = warp * 16;
#pragma unroll
      for (int m0 = 0; m0 < q_tile; m0 += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
                       wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
                       wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
        wmma::fill_fragment(c_frag, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < tile_d; d0 += 16) {
          wmma::load_matrix_sync(a_frag, &smem.q[m0][d0], tile_d);
          wmma::load_matrix_sync(b_frag, &smem.k[n0][d0], tile_d);
          wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(&smem.score[m0][n0], c_frag, k_tile,
                                wmma::mem_row_major);
      }
    }
    __syncthreads();

    // Online softmax: one warp owns 16 rows and all lanes participate in the
    // max/sum reductions.  Unlike the prototype, exponentials and stores are
    // distributed across the warp rather than serialized in lane zero.
    if (warp < warps) {
      const int row_begin = warp * 16;
#pragma unroll 1
      for (int qr = row_begin; qr < row_begin + 16; ++qr) {
        const int64_t qg = q0 + qr;
        float maximum = -INFINITY;
        for (int kk = lane; kk < k_tile; kk += 32) {
          const int64_t kg = k0 + kk;
          float score = smem.score[qr][kk] * scale;
          if ((is_causal && kg > qg) || kg >= T || qg >= T)
            score = -INFINITY;
          maximum = max(maximum, score);
        }
        maximum = warpReduceMax(maximum);
        maximum = __shfl_sync(full_mask, maximum, 0);

        const float old_max = smem.row_max[qr];
        const float new_max = max(old_max, maximum);
        const float alpha = isfinite(old_max)
            ? exp2f((old_max - new_max) * log2e)
            : 0.f;
        float partial_sum = 0.f;
        for (int kk = lane; kk < k_tile; kk += 32) {
          const int64_t kg = k0 + kk;
          const float score = smem.score[qr][kk] * scale;
          const float p = ((is_causal && kg > qg) || kg >= T || qg >= T)
              ? 0.f
              : exp2f((score - new_max) * log2e);
          smem.probability[qr][kk] = __float2half(p);
          partial_sum += p;
        }
        partial_sum = warpReduceSum(partial_sum);
        partial_sum = __shfl_sync(full_mask, partial_sum, 0);
        if (lane == 0) {
          smem.row_max[qr] = new_max;
          smem.row_sum[qr] = smem.row_sum[qr] * alpha + partial_sum;
          smem.row_alpha[qr] = alpha;
        }
      }
    }
    __syncthreads();

    if (!first_tile && warp < warps) {
#pragma unroll
      for (int qr_tile = 0; qr_tile < 4; ++qr_tile) {
#pragma unroll
        for (int d_tile = 0; d_tile < 2; ++d_tile) {
          auto& c = accum[qr_tile][d_tile];
#pragma unroll
          for (int i = 0; i < c.num_elements; ++i) {
#if defined(USE_ROCM)
            const int row = (i & 7) + 8 * (lane >= 16);
#else
            const int row = (lane >> 2) + ((i & 2) ? 8 : 0);
#endif
            c.x[i] *= smem.row_alpha[qr_tile * 16 + row];
          }
        }
      }
    }

    // P@V.  Each warp covers two adjacent 16-column output tiles and all
    // four 16-row strips.  Rescaling happens in registers before the current
    // probability tile is accumulated.
    if (warp < warps) {
      const int d0 = warp * 32;
#pragma unroll
      for (int qr_tile = 0; qr_tile < 4; ++qr_tile) {
        const int qr0 = qr_tile * 16;
        const float alpha = smem.row_alpha[qr0];
        const float alpha1 = smem.row_alpha[qr0 + 1];
        const float alpha2 = smem.row_alpha[qr0 + 2];
        const float alpha3 = smem.row_alpha[qr0 + 3];
        // The four 16-row fragments each own one row group.  All rows in a
        // WMMA fragment do not share a single scalar, so rescale from shared
        // state after the matrix multiply instead of attempting a fragment-
        // wide multiply here.
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
                       wmma::row_major> p_frag[4][2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
                       wmma::row_major> v_frag[4][2];
        (void)alpha;
        (void)alpha1;
        (void)alpha2;
        (void)alpha3;
        // Keep the accumulator fragments in the same warp-local mapping and
        // use the row scalars during the epilogue; WMMA's fragment layout is
        // deliberately opaque, so this avoids an invalid lane mapping.
#pragma unroll
        for (int d_tile = 0; d_tile < 2; ++d_tile) {
          wmma::fragment<wmma::accumulator, 16, 16, 16, float>& c =
              accum[qr_tile][d_tile];
#pragma unroll
          for (int k1 = 0; k1 < k_tile; k1 += 16) {
            wmma::load_matrix_sync(
                p_frag[qr_tile][d_tile], &smem.probability[qr0][k1], k_tile);
            wmma::load_matrix_sync(
                v_frag[qr_tile][d_tile], &smem.v[k1][d0 + d_tile * 16],
                tile_d);
            wmma::mma_sync(c, p_frag[qr_tile][d_tile],
                           v_frag[qr_tile][d_tile], c);
          }
        }
      }
    }
    __syncthreads();
    first_tile = false;
  }

  // Normalize and convert directly from each register fragment.
  if (warp < warps) {
    const int d0 = warp * 32;
#pragma unroll
    for (int qr_tile = 0; qr_tile < 4; ++qr_tile) {
      const int qr0 = qr_tile * 16;
#pragma unroll
      for (int d_tile = 0; d_tile < 2; ++d_tile) {
        auto& c = accum[qr_tile][d_tile];
#pragma unroll
        for (int i = 0; i < c.num_elements; ++i) {
#if defined(USE_ROCM)
          // RDNA3 WMMA accumulator order: element i of lane l covers local
          // row (i & 7) + 8 * (l >= 16) and local column l & 15.
          const int local_row = (i & 7) + 8 * (lane >= 16);
          const int local_col = lane & 15;
#else
          const int local_row = (lane >> 2) + ((i & 2) ? 8 : 0);
          const int local_col = ((lane & 3) * 2) + (i & 1) +
                                ((i >= 4) ? 8 : 0);
#endif
          const int qr = qr0 + local_row;
          const int d = d0 + d_tile * 16 + local_col;
          const float denom = smem.row_sum[qr];
          out[bh_base + (q0 + qr) * D + d] = tp_half_from_cuda(
              __float2half(denom > 0.f ? c.x[i] / denom : 0.f));
        }
      }
    }
  }
#endif
}

#if defined(USE_ROCM)
// CDNA (MI200/MI300/MI350) flash attention over the wave64 MFMA matrix
// instruction.  The tile decomposition matches the WMMA 4-warp kernel but
// each software warp is a full 64-lane wavefront: one warp owns a 16-column
// key strip for QK^T and a 32-column output strip for P@V, with the MFMA
// accumulator covering 16x16 tiles in four elements per lane.
//
// The kernel is compiled for every AMD target so host code can reference it
// unconditionally; on non-CDNA targets the body is empty because the wave32
// WMMA kernel handles those parts.  Host code selects the CDNA body at runtime
// through the device-architecture probe and only launches it there.
__global__ void sdpa_mfma_flash_half_4warp_kernel(
    const tensorplay::Half* __restrict__ q,
    const tensorplay::Half* __restrict__ k,
    const tensorplay::Half* __restrict__ v,
    tensorplay::Half* __restrict__ out,
    int64_t B, int64_t H, int64_t T, int64_t D, float scale,
    bool is_causal) {
#if defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
  constexpr int q_tile = 64;
  constexpr int k_tile = 64;
  constexpr int tile_d = 128;
  constexpr int warps = 4;
  constexpr int warp_size = 64;
  constexpr int threads = warps * warp_size;
  constexpr unsigned long long full_mask = 0xffffffffffffffffull;
  constexpr float log2e = 1.4426950408889634f;

  extern __shared__ unsigned char smem_raw[];
  TpWmmaFlashShared& smem = *reinterpret_cast<TpWmmaFlashShared*>(smem_raw);
  const int thread = threadIdx.x;
  const int warp = thread / warp_size;
  const int lane = thread % warp_size;
  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  const int64_t q0 = static_cast<int64_t>(blockIdx.y) * q_tile;
  const int64_t bh_base = bh * T * D;

  for (int idx = thread; idx < q_tile * tile_d; idx += threads) {
    const int qr = idx / tile_d;
    const int d = idx % tile_d;
    const int64_t qg = q0 + qr;
    smem.q[qr][d] =
        (qg < T && d < D)
        ? *reinterpret_cast<const __half*>(q + bh_base + qg * D + d)
        : __float2half(0.f);
  }
  if (thread < q_tile) {
    smem.row_max[thread] = -INFINITY;
    smem.row_sum[thread] = 0.f;
    smem.row_alpha[thread] = 0.f;
  }
  __syncthreads();

  const int64_t last_k = is_causal ? min(T, q0 + q_tile) : T;

  tp_mfma_f32x4 accum[4][2];
  if (warp < warps) {
#pragma unroll
    for (int qr_tile = 0; qr_tile < 4; ++qr_tile)
#pragma unroll
      for (int d_tile = 0; d_tile < 2; ++d_tile)
        accum[qr_tile][d_tile] = tp_mfma_f32x4{0.f, 0.f, 0.f, 0.f};
  }
  bool first_tile = true;

  for (int64_t k0 = 0; k0 < last_k; k0 += k_tile) {
    for (int idx = thread; idx < k_tile * tile_d; idx += threads) {
      const int kr = idx / tile_d;
      const int d = idx % tile_d;
      const int64_t kg = k0 + kr;
      const bool valid = kg < T && d < D;
      smem.k[kr][d] = valid
          ? *reinterpret_cast<const __half*>(k + bh_base + kg * D + d)
          : __float2half(0.f);
      smem.v[kr][d] = valid
          ? *reinterpret_cast<const __half*>(v + bh_base + kg * D + d)
          : __float2half(0.f);
    }
    __syncthreads();

    // QK^T: warp w owns the 16-column key strip starting at n0 = warp*16
    // and walks the four 16-row query strips.
    if (warp < warps) {
      const int n0 = warp * 16;
#pragma unroll
      for (int m0 = 0; m0 < q_tile; m0 += 16) {
        tp_mfma_f32x4 c_frag = tp_mfma_f32x4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d0 = 0; d0 < tile_d; d0 += 16) {
          const tp_mfma_f16x4 a_frag = tp_mfma_load_a(
              &smem.q[m0][d0], tile_d, lane);
          // K strip transposed: B[k][n] = K[n0+n][d0+k].
          const tp_mfma_f16x4 b_frag = tp_mfma_load_b(
              &smem.k[n0][d0], tile_d, lane);
          c_frag = tp_mfma_f32_f16(a_frag, b_frag, c_frag);
        }
        tp_mfma_store_c(&smem.score[m0][0], k_tile, lane, c_frag);
      }
    }
    __syncthreads();

    // Online softmax: one warp owns 16 rows; the 64 lanes walk the 64-key
    // tile in a single pass.
    if (warp < warps) {
      const int row_begin = warp * 16;
#pragma unroll 1
      for (int qr = row_begin; qr < row_begin + 16; ++qr) {
        const int64_t qg = q0 + qr;
        float maximum = -INFINITY;
        for (int kk = lane; kk < k_tile; kk += warp_size) {
          const int64_t kg = k0 + kk;
          float score = smem.score[qr][kk] * scale;
          if ((is_causal && kg > qg) || kg >= T || qg >= T)
            score = -INFINITY;
          maximum = max(maximum, score);
        }
        maximum = warpReduceMax<float, warp_size>(maximum);
        maximum = __shfl_sync(full_mask, maximum, 0);

        const float old_max = smem.row_max[qr];
        const float new_max = max(old_max, maximum);
        const float alpha = isfinite(old_max)
            ? exp2f((old_max - new_max) * log2e)
            : 0.f;
        float partial_sum = 0.f;
        for (int kk = lane; kk < k_tile; kk += warp_size) {
          const int64_t kg = k0 + kk;
          const float score = smem.score[qr][kk] * scale;
          const float p = ((is_causal && kg > qg) || kg >= T || qg >= T)
              ? 0.f
              : exp2f((score - new_max) * log2e);
          smem.probability[qr][kk] = __float2half(p);
          partial_sum += p;
        }
        partial_sum = warpReduceSum<float, warp_size>(partial_sum);
        partial_sum = __shfl_sync(full_mask, partial_sum, 0);
        if (lane == 0) {
          smem.row_max[qr] = new_max;
          smem.row_sum[qr] = smem.row_sum[qr] * alpha + partial_sum;
          smem.row_alpha[qr] = alpha;
        }
      }
    }
    __syncthreads();

    if (!first_tile && warp < warps) {
#pragma unroll
      for (int qr_tile = 0; qr_tile < 4; ++qr_tile) {
#pragma unroll
        for (int d_tile = 0; d_tile < 2; ++d_tile) {
          tp_mfma_f32x4& c = accum[qr_tile][d_tile];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int row = qr_tile * 16 + i + 4 * (lane / 16);
            c[i] *= smem.row_alpha[row];
          }
        }
      }
    }

    // P@V: warp w covers two 16-column output tiles and all four 16-row
    // strips of its 64-row query block.
    if (warp < warps) {
      const int d0 = warp * 32;
#pragma unroll
      for (int qr_tile = 0; qr_tile < 4; ++qr_tile) {
        const int qr0 = qr_tile * 16;
#pragma unroll
        for (int d_tile = 0; d_tile < 2; ++d_tile) {
          tp_mfma_f32x4& c = accum[qr_tile][d_tile];
#pragma unroll
          for (int k1 = 0; k1 < k_tile; k1 += 16) {
            const tp_mfma_f16x4 p_frag = tp_mfma_load_a(
                &smem.probability[qr0][k1], k_tile, lane);
            const tp_mfma_f16x4 v_frag = tp_mfma_load_b(
                &smem.v[k1][d0 + d_tile * 16], tile_d, lane);
            c = tp_mfma_f32_f16(p_frag, v_frag, c);
          }
        }
      }
    }
    __syncthreads();
    first_tile = false;
  }

  // Normalize and store from registers.
  if (warp < warps) {
    const int d0 = warp * 32;
#pragma unroll
    for (int qr_tile = 0; qr_tile < 4; ++qr_tile) {
      const int qr0 = qr_tile * 16;
#pragma unroll
      for (int d_tile = 0; d_tile < 2; ++d_tile) {
        const tp_mfma_f32x4& c = accum[qr_tile][d_tile];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int local_row = i + 4 * (lane / 16);
          const int local_col = lane % 16;
          const int qr = qr0 + local_row;
          const int d = d0 + d_tile * 16 + local_col;
          const float denom = smem.row_sum[qr];
          out[bh_base + (q0 + qr) * D + d] = tp_half_from_cuda(
              __float2half(denom > 0.f ? c[i] / denom : 0.f));
        }
      }
    }
  }
#else
  // Non-CDNA AMD targets: the wave32 WMMA kernel owns this path, so this
  // body is intentionally empty; silence the unused-parameter diagnostics.
  (void)q;
  (void)k;
  (void)v;
  (void)out;
  (void)B;
  (void)H;
  (void)T;
  (void)D;
  (void)scale;
  (void)is_causal;
#endif  // CDNA MFMA path
}
#endif  // ROCm MFMA flash kernel

// Aligned native flash path for the benchmark's Llama head shape.  This is
// symbols are part of the dependency graph.
struct TpWmmaFlashAlignedShared {
  // Keep the aligned Q/V tiles on chip for the whole Q block.  Q is reused for
  // every K tile; K remains a direct aligned read because the compiler can use
  // the read-only cache without paying a shared-memory round trip.
  __half q[64][128];
  __half v[64][128];
  // score/P have matching row strides and safely share the other 16-KiB slot.
  union {
    float score[64][64];
    // Keep P's physical row stride equal to the float score row stride.  Only
    // the first 64 columns are used, but the padding prevents a half write in
    // one row from aliasing the score of an adjacent row during conversion.
    __half probability[64][128];
  } transient;
  float row_max[64];
  float row_sum[64];
  float row_alpha[64];
};

// Epilogue helper for the aligned kernel: normalizes one 16x16 accumulator
// fragment in registers and writes the FP16 result straight to the output.
// The fragment element -> (local row, local column) mapping differs between
// the two toolchains; both mappings are noted inline.
template <typename FragT>
__device__ inline void tp_wmma_store_norm(
    FragT& c, int qr0, int d0, int lane, const float* row_sum,
    __half* out_half, int64_t bh_base, int q0, int64_t D) {
  for (int i = 0; i < c.num_elements; ++i) {
#if defined(USE_ROCM)
    // RDNA3 WMMA accumulator order: element i of lane l covers local row
    // (i & 7) + 8 * (l >= 16) and local column l & 15.
    const int local_row = (i & 7) + 8 * (lane >= 16);
    const int local_col = lane & 15;
#else
    const int local_row = (lane >> 2) + ((i & 2) ? 8 : 0);
    const int local_col = ((lane & 3) * 2) + (i & 1) + ((i >= 4) ? 8 : 0);
#endif
    const int qr = qr0 + local_row;
    const int d = d0 + local_col;
    const float denom = row_sum[qr];
    out_half[bh_base + (q0 + qr) * D + d] =
        __float2half(denom > 0.f ? c.x[i] / denom : 0.f);
  }
}

__global__ __launch_bounds__(256, 2) void sdpa_wmma_flash_half_aligned_kernel(
    const tensorplay::Half* __restrict__ q,
    const tensorplay::Half* __restrict__ k,
    const tensorplay::Half* __restrict__ v,
    tensorplay::Half* __restrict__ out,
    int64_t B, int64_t H, int64_t T, int64_t D, float scale,
    bool is_causal) {
#if defined(USE_DCU)
  (void)q; (void)k; (void)v; (void)out; (void)B; (void)H; (void)T; (void)D;
  (void)scale; (void)is_causal;
#else
  using namespace nvcuda;
  constexpr int q_tile = 64;
  constexpr int k_tile = 64;
  constexpr int tile_d = 128;
  constexpr int warps = 8;
  constexpr int threads = warps * 32;
  constexpr unsigned long long full_mask = 0xffffffffffffffffull;
  constexpr float log2e = 1.4426950408889634f;

  extern __shared__ unsigned char smem_raw[];
  auto& smem = *reinterpret_cast<TpWmmaFlashAlignedShared*>(smem_raw);
  const int thread = threadIdx.x;
  const int warp = thread >> 5;
  const int lane = thread & 31;
  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  const int64_t q0 = static_cast<int64_t>(blockIdx.y) * q_tile;
  const int64_t bh_base = bh * T * D;
  __half* out_half = reinterpret_cast<__half*>(out);

  // Q is invariant across the online-softmax loop, so load it once.  The
  // benchmark uses T%64==0 here; keep the bounds checks for the public impl.
  for (int idx = thread; idx < q_tile * tile_d; idx += threads) {
    const int qr = idx / tile_d;
    const int d = idx % tile_d;
    const int64_t qg = q0 + qr;
    smem.q[qr][d] =
        (qg < T && d < D)
        ? *reinterpret_cast<const __half*>(q + bh_base + qg * D + d)
        : __float2half(0.f);
  }
  if (thread < q_tile) {
    smem.row_max[thread] = -INFINITY;
    smem.row_sum[thread] = 0.f;
    smem.row_alpha[thread] = 0.f;
  }
  __syncthreads();

  using AccFragment =
      wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
  // Keep each accumulator as a named fragment.  WMMA fragments are compiler
  // managed register objects; on SM89, indexing an array of them through a
  // loop can make the compiler assign an incomplete register tuple to some
  // rows.  The four explicit objects also make the epilogue's ownership
  // visible to the compiler without changing the tile schedule.
  AccFragment accum0;
  AccFragment accum1;
  AccFragment accum2;
  AccFragment accum3;
  bool first_tile = true;

  const int64_t last_k = is_causal ? min(T, q0 + q_tile) : T;
  for (int64_t k0 = 0; k0 < last_k; k0 += k_tile) {
    for (int idx = thread; idx < k_tile * tile_d; idx += threads) {
      const int kr = idx / tile_d;
      const int d = idx % tile_d;
      const int64_t kg = k0 + kr;
      smem.v[kr][d] = *reinterpret_cast<const __half*>(
          v + bh_base + kg * D + d);
    }
    __syncthreads();

    // QK^T.  A warp owns one 16-column key strip and two 16-row strips.  Both
    // operands are aligned row-major tensors; WMMA's column-major B view
    // consumes the K rows as the transposed operand.
    if (warp < warps) {
      const int n0 = (warp >> 1) * 16;
      const int m_begin = (warp & 1) * 16;
#pragma unroll
      for (int m0 = m_begin; m0 < q_tile; m0 += 32) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
                       wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
                       wmma::col_major> b;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
        wmma::fill_fragment(c, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < tile_d; d0 += 16) {
        wmma::load_matrix_sync(
              a, &smem.q[m0][d0], tile_d);
          wmma::load_matrix_sync(
              b,
              reinterpret_cast<const __half*>(
                  k + bh_base + (k0 + n0) * D + d0),
              D);
          wmma::mma_sync(c, a, b, c);
        }
        wmma::store_matrix_sync(&smem.transient.score[m0][n0], c, k_tile,
                                wmma::mem_row_major);
      }
    }
    __syncthreads();

    // Online softmax over this key tile.  All lanes participate in both
    // reductions; lane zero only publishes the three scalar row states.
    if (warp < warps) {
      const int row_begin = warp * 8;
#pragma unroll 1
      for (int qr = row_begin; qr < row_begin + 8; ++qr) {
        const int64_t qg = q0 + qr;
        // Score and probability share storage with different element sizes.
        // Read both values owned by this lane before any lane writes the half
        // probability tile; this makes the aliasing safe and removes a second
        // shared-memory score pass.
        const int kk0 = lane;
        const int kk1 = lane + 32;
        float score0 = smem.transient.score[qr][kk0] * scale;
        float score1 = smem.transient.score[qr][kk1] * scale;
        if (is_causal && k0 + kk0 > qg) score0 = -INFINITY;
        if (is_causal && k0 + kk1 > qg) score1 = -INFINITY;
        float maximum = max(score0, score1);
        maximum = warpReduceMax(maximum);
        maximum = __shfl_sync(full_mask, maximum, 0);

        const float old_max = smem.row_max[qr];
        const float new_max = max(old_max, maximum);
        const float alpha = isfinite(old_max)
            ? exp2f((old_max - new_max) * log2e)
            : 0.f;
        const float p0 = isfinite(score0)
            ? exp2f((score0 - new_max) * log2e) : 0.f;
        const float p1 = isfinite(score1)
            ? exp2f((score1 - new_max) * log2e) : 0.f;
        float partial_sum = p0 + p1;
        partial_sum = warpReduceSum(partial_sum);
        partial_sum = __shfl_sync(full_mask, partial_sum, 0);
        if (lane == 0) {
          smem.row_max[qr] = new_max;
          smem.row_sum[qr] = smem.row_sum[qr] * alpha + partial_sum;
          smem.row_alpha[qr] = alpha;
        }
        smem.transient.probability[qr][kk0] = __float2half(p0);
        smem.transient.probability[qr][kk1] = __float2half(p1);
      }
    }
    __syncthreads();

    // Bring the previous numerator into the new max coordinate before the
    // Tensor Core PV update.  Each lane's accumulator fragment elements map
    // to local rows per the layout note at the epilogue below.  Keeping the
    // rescale in registers saves a shared-memory round trip per key tile.
    if (!first_tile) {
      if (warp < warps) {
#pragma unroll
        for (int i = 0; i < accum0.num_elements; ++i) {
#if defined(USE_ROCM)
          const int row = (i & 7) + 8 * (lane >= 16);
#else
          const int row = (lane >> 2) + ((i & 2) ? 8 : 0);
#endif
          accum0.x[i] *= smem.row_alpha[row];
          accum1.x[i] *= smem.row_alpha[16 + row];
          accum2.x[i] *= smem.row_alpha[32 + row];
          accum3.x[i] *= smem.row_alpha[48 + row];
        }
      }
    } else if (warp < warps) {
      wmma::fill_fragment(accum0, 0.f);
      wmma::fill_fragment(accum1, 0.f);
      wmma::fill_fragment(accum2, 0.f);
      wmma::fill_fragment(accum3, 0.f);
    }
    __syncthreads();

    // PV: one warp owns a 32-column strip (two 16-column WMMA tiles) and
    // walks the four query strips.  This exactly covers [64, 128] output.
    if (warp < warps) {
      const int d0 = warp * 16;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half,
                     wmma::row_major> p_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half,
                     wmma::row_major> v_frag;
#pragma unroll
      for (int k1 = 0; k1 < k_tile; k1 += 16) {
        // V is shared by all four query fragments in this warp.  Load it
        // once per K sub-tile instead of issuing the same shared-memory
        // matrix load once for every 16-row fragment.
        wmma::load_matrix_sync(v_frag, &smem.v[k1][d0], tile_d);
        wmma::load_matrix_sync(
            p_frag, &smem.transient.probability[0][k1], tile_d);
        wmma::mma_sync(accum0, p_frag, v_frag, accum0);
        wmma::load_matrix_sync(
            p_frag, &smem.transient.probability[16][k1], tile_d);
        wmma::mma_sync(accum1, p_frag, v_frag, accum1);
        wmma::load_matrix_sync(
            p_frag, &smem.transient.probability[32][k1], tile_d);
        wmma::mma_sync(accum2, p_frag, v_frag, accum2);
        wmma::load_matrix_sync(
            p_frag, &smem.transient.probability[48][k1], tile_d);
        wmma::mma_sync(accum3, p_frag, v_frag, accum3);
      }
    }
    __syncthreads();
    first_tile = false;
  }

    // The accumulator fragment's element order is stable for this fixed
    // 16x16x16 WMMA shape (per-toolchain mapping noted inline).  Normalize
    // in registers and write one FP16 value per lane; this removes the 32KB
    // float output staging tile and leaves the block below the shared-memory
    // occupancy cliff.
  if (warp < warps) {
    const int d0 = warp * 16;
    tp_wmma_store_norm(accum0, 0, d0, lane, smem.row_sum, out_half,
                       bh_base, q0, D);
    tp_wmma_store_norm(accum1, 16, d0, lane, smem.row_sum, out_half,
                       bh_base, q0, D);
    tp_wmma_store_norm(accum2, 32, d0, lane, smem.row_sum, out_half,
                       bh_base, q0, D);
    tp_wmma_store_norm(accum3, 48, d0, lane, smem.row_sum, out_half,
                       bh_base, q0, D);
  }
#endif
}
#endif  // WMMA kernels require compute capability 7.0 or newer.

#if defined(TP_HAS_NATIVE_CUTE_FLASH)
// What one launch needs beyond the three tensors: the two window bounds, the
// sequence table when the batch is packed, and whether the caller wants the
// normalizing constant handed back.
//
// The mask is not a field, because the reference does not carry one either: it
// is what the two bounds say.  Causal is the window whose right bound is zero
// with the left unbounded, and a window is anything else with a finite bound,
// and the launcher below reads it off the bounds the way the reference does.
struct SdpaFusedLaunch {
  int64_t window_left = -1;
  int64_t window_right = -1;
  // How far the causal diagonal sits to the right of the query origin, in
  // keys.  Zero is the top-left diagonal, and the token-count difference is
  // the bottom-right one; callers pick whichever corner their contract means.
  int64_t causal_diagonal_offset = 0;
  // When true the diagonal stays at zero over packed sequences too, where the
  // kernel otherwise derives each sequence's key-minus-query difference.
  bool causal_diagonal_top_left = false;
  // A non-null table means the sequences sit back to back with nothing marking
  // the joins, and the kernel finds each one's own extent from it.
  const int32_t* cu_seqlens_q = nullptr;
  const int32_t* cu_seqlens_k = nullptr;
  int64_t num_seqs = 1;
  int64_t max_seqlen_q = 0;
  int64_t max_seqlen_k = 0;
  // How many key slices to cut the call into, or zero to let the split choice
  // make it from the block count.  That is the same meaning the count carries
  // on the call this schedule's entry point takes.
  int num_splits = 0;
  double dropout_p = 0.0;
  std::optional<double> softcap;
  bool return_debug_mask = false;
  const Tensor* alibi_slopes = nullptr;
  Tensor* rng_state_out = nullptr;
  Tensor* debug_mask_out = nullptr;
  Tensor* lse_out = nullptr;
  // A paged call names each chunk of a sequence through block_table and its
  // live token count through seqused_k; the kernel walks those pages instead
  // of reading one contiguous per-sequence run of keys.
  const int32_t* seqused_k = nullptr;
  const int32_t* block_table = nullptr;
  int64_t block_table_batch_stride = 0;
  int64_t page_block_size = 0;
};

// Fill the reference's forward parameters from this tree's tensors and launch.
//
// The split schedule: a block covers a slice of the key axis rather than all of
// it, which is what gives a short query against a long context enough blocks to
// fill the device.  It needs a second pass, because each slice's softmax saw
// only its own keys and so carries its own normalizer.
//
// The two pieces below are the reference's own split setup, transcribed because
// the reference keeps them beside its tensor entry points rather than in a
// header this layer reads: the choice of how many slices, and the buffers the
// slices write for the reduction to read.

// How many key slices to cut a call into.  Cutting costs a second pass over the
// slices and extra writes, so a call that already fills the device is cut once.
// Among the rest, the smallest cut that reaches 85% of the best occupancy the
// cut sizes allow: a cut that divides the key blocks unevenly leaves a slice
// short, and those sizes are skipped rather than scored.
inline int sdpa_num_splits(int batch_nheads_mblocks, int num_sms,
                           int num_n_blocks, int max_splits) {
  if (batch_nheads_mblocks >= 0.8f * num_sms) return 1;
  max_splits = std::min({max_splits, num_sms, num_n_blocks});
  float max_efficiency = 0.f;
  // The split count is bounded by 128, so the efficiency table rides the
  // stack; a heap allocation on every call is a cost a decode loop pays for
  // a table that fits in a few cache lines.
  float efficiency[128];
  auto ceildiv = [](int a, int b) { return (a + b - 1) / b; };
  auto is_split_eligible = [&ceildiv, &num_n_blocks](int n) {
    return n == 1 || ceildiv(num_n_blocks, n) != ceildiv(num_n_blocks, n - 1);
  };
  for (int n = 1; n <= max_splits; n++) {
    if (!is_split_eligible(n)) {
      efficiency[n - 1] = 0.f;
      continue;
    }
    const float n_waves = float(batch_nheads_mblocks * n) / num_sms;
    const float eff = n_waves / std::ceil(n_waves);
    if (eff > max_efficiency) max_efficiency = eff;
    efficiency[n - 1] = eff;
  }
  for (int n = 1; n <= max_splits; n++) {
    if (!is_split_eligible(n)) continue;
    if (efficiency[n - 1] >= 0.85f * max_efficiency) return n;
  }
  return 1;
}

// The reference's split setup: the key block width here has to agree with the
// one the split dispatch tiles by, and the two names it is written under are the
// head width and the query's own length.  A caller that names no split count
// gets the chosen one.  Returns the buffers the slices write, which the
// reduction reads; they are handed back rather than kept local so that they
// outlive the launches.
struct SdpaSplitBuffers {
  Tensor lse_accum;
  Tensor out_accum;
};

SdpaSplitBuffers sdpa_set_params_splitkv(
    ::tensorplay_native_flash::Flash_fwd_params& params, int64_t batch_size,
    int64_t num_heads, int64_t head_size, int64_t max_seqlen_k,
    int64_t max_seqlen_q, int64_t head_size_rounded, int num_splits,
    const Device& device) {
  // The key tile the split dispatch uses, spelled the same way so the two
  // counts below are the same counts.  The wide precision halves it because
  // its operands take twice the shared memory of the reduced precisions'.
  const int block_n = params.is_fp32
      ? (head_size <= 64 ? 128 : 64)
      : (head_size <= 64 ? 256 : (head_size <= 128 ? 128 : 64));
  const int num_n_blocks = static_cast<int>((max_seqlen_k + block_n - 1) / block_n);
  const int num_m_blocks = static_cast<int>((max_seqlen_q + 64 - 1) / 64);
  params.num_splits = num_splits;
  SdpaSplitBuffers buffers;
  if (num_splits < 1) {
    // The processor count is a property of the device, not of the call, so it
    // is read once and kept; a hot decode loop would otherwise pay a runtime
    // query on every step for a number that never changes.
    static const int num_sms = []() {
      int count = 0;
      TP_CUDA_CHECK(cudaDeviceGetAttribute(
          &count, cudaDevAttrMultiProcessorCount,
          getCurrentCUDAStream().device_index()));
      return count;
    }();
    // Twice the processor count is the occupancy budget, because a block here is
    // 128 threads and two of them fit a processor.
    params.num_splits = sdpa_num_splits(
        static_cast<int>(batch_size * num_heads) * num_m_blocks, num_sms * 2,
        num_n_blocks, 128);
  }
  if (params.num_splits > 1) {
    buffers.lse_accum = Tensor::empty(
        {params.num_splits, batch_size, num_heads, max_seqlen_q},
        DType::Float32, device);
    buffers.out_accum = Tensor::empty(
        {params.num_splits, batch_size, num_heads, max_seqlen_q,
         head_size_rounded},
        DType::Float32, device);
    params.softmax_lseaccum_ptr = buffers.lse_accum.data_ptr<float>();
    params.oaccum_ptr = buffers.out_accum.data_ptr<float>();
  }
  if (params.num_splits > 128) {
    TP_THROW(RuntimeError, "num_splits > 128 not supported");
  }
  return buffers;
}

// Every field is set here under the reference's own name, so what is set and
// what the kernel reads are the same thing spelled once.  The three strides are
// in the reference's logical order -- batch, then token, then head -- which is
// not always the caller's own order: a packed tensor puts the token and head
// axes the other way round from a batched one, so they are taken from the
// layout at hand rather than assumed.
//
// A packed batch is not a separate call.  The kernels read the sequence table
// out of these parameters, so the same call serves both layouts and the grid
// is the one the reference computes: one block per query tile of the longest
// sequence, per sequence, per query head.
template <typename Params>
void set_alibi_slopes(Params& params, const std::optional<Tensor>& alibi_slopes,
                      const Tensor& q, int64_t grid_b, int64_t heads) {
  params.alibi_slopes_ptr = nullptr;
  params.alibi_slopes_batch_stride = 0;
  if (!alibi_slopes.has_value()) return;
  const Tensor& slopes = *alibi_slopes;
  TP_CHECK(slopes.dtype() == DType::Float32,
           "flash attention: ALiBi slopes must use float32");
  TP_CHECK(slopes.device() == q.device(),
           "flash attention: ALiBi slopes must be on the query device");
  TP_CHECK(slopes.dim() == 1 || slopes.dim() == 2,
           "flash attention: ALiBi slopes must have one or two axes");
  TP_CHECK(slopes.stride(-1) == 1 && slopes.size(-1) == heads,
           "flash attention: ALiBi slopes must have a contiguous query-head axis");
  TP_CHECK(slopes.dim() == 1 || slopes.size(0) == grid_b,
           "flash attention: two-axis ALiBi slopes must be (batch, heads)");
  params.alibi_slopes_ptr = slopes.data_ptr();
  params.alibi_slopes_batch_stride = slopes.dim() == 2 ? slopes.stride(0) : 0;
}

std::tuple<Tensor, Tensor> sdpa_fused_forward_cuda(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const SdpaFusedLaunch& launch, std::optional<double> scale, bool enable_gqa) {
  composite::check_softcap_dropout(launch.softcap, launch.dropout_p);
  const bool packed = launch.cu_seqlens_q != nullptr;
  const bool paged = launch.block_table != nullptr;
  TP_CHECK(!paged || packed,
           "sdpa fused: a paged key/value pool needs a packed query");
  const int64_t rank = query.dim();
  TP_CHECK(packed ? rank == 3 : rank == 4, "sdpa fused: expected ",
           packed ? "a packed (total, heads, dim) query" : "a 4-axis query",
           ", got ", rank, " axes");
  // The schedule vectorises its innermost dimension, so a head axis that is
  // not the contiguous one is materialized; every other axis is addressed by
  // the caller's real strides and is consumed as given.
  auto head_contiguous = [](const Tensor& t) {
    return t.stride(-1) == 1 ? t : t.contiguous();
  };
  const Tensor q = head_contiguous(query);
  const Tensor k = head_contiguous(key);
  const Tensor v = head_contiguous(value);
  // A packed tensor is (total, heads, dim) and only gains a leading axis to be
  // read, so its heads sit one axis later than a batched tensor's.  A paged
  // key/value tensor is already four-dimensional but its axes are pages, page
  // rows, heads and dim, so it keeps its own strides and head count instead
  // of pretending to be a one-entry batch.
  const Tensor q4 = packed ? q.unsqueeze(0) : q;
  const Tensor k4 = packed && !paged ? k.unsqueeze(0) : k;
  const Tensor v4 = packed && !paged ? v.unsqueeze(0) : v;
  const int64_t B = packed ? 1 : q4.size(0);
  const int64_t head_axis = packed ? 2 : 1;
  const int64_t row_axis = packed ? 1 : 2;
  const int64_t Hq = q4.size(head_axis);
  const int64_t Hkv = paged ? k.size(2)
                            : (enable_gqa ? k4.size(head_axis) : Hq);
  const int64_t Tq = q4.size(row_axis);
  const int64_t Tkv = paged ? 0 : k4.size(row_axis);
  const int64_t D = q4.size(3);

  // A decode step is one query row against a long context, and a block per
  // query tile is then a block for the whole device.  Reading the group as the
  // row axis puts several query heads in one tile, which is what the reference
  // does for the same shape and under the same conditions: one query row, more
  // query heads than key heads, and no bound tying row i to key i.
  if (!packed && launch.window_left < 0 && launch.window_right < 0 &&
      launch.dropout_p == 0.0 && launch.alibi_slopes == nullptr &&
      enable_gqa && Tq == 1 && Hq > Hkv) {
    const int64_t group = Hq / Hkv;
    SdpaFusedLaunch flat = launch;
    Tensor q_grouped = tpx::ops::reshape(q4, {B, Hkv, group, D});
    Tensor grouped_lse;
    flat.lse_out = &grouped_lse;
    auto [out, lse] = sdpa_fused_forward_cuda(q_grouped, k4, v4, flat, scale,
                                              /*enable_gqa=*/false);
    // The result already lands on query head hk * group + s, so putting the
    // group back is a view.  The constant is indexed the same way, (hk, s) for
    // the one query row, so it reads back as (batch, query heads, 1).
    Tensor head_lse = tpx::ops::reshape(lse, {B, Hq, Tq});
    if (launch.lse_out) *launch.lse_out = head_lse;
    return {tpx::ops::reshape(out, {B, Hq, Tq, D}), head_lse};
  }

  // The output of a packed call is the whole run of tokens, not one such run
  // per sequence: the kernel places each sequence's tokens at its own offset
  // inside it, so an allocation sized per sequence would be as many times too
  // large and would leave the tail untouched.
  const int64_t grid_b = packed ? launch.num_seqs : B;
  // The output and the logsumexp are laid out the way the inputs are.  A
  // packed call keeps the tokens on the row axis and the heads on the head
  // axis; a batched call is the other way round, because the transpose above
  // put the heads second for it.  Writing either result in the batched order
  // would leave the kernel reading a row at one stride and writing it at
  // another, which fills the buffer with plausible numbers in the wrong slots.
  // Use sequence-major layout (B, Tq, Hq, D).transpose(1, 2) for 4-D batched
  // runs with Tq > 1 so downstream attn.transpose(1, 2).reshape(B, Tq, Hq * D)
  // is zero-copy even when query arrived head-major (e.g., from RoPE cat).
  const bool seq_major_out = !packed && Tq > 1;
  Tensor out = seq_major_out
      ? Tensor::empty({B, Tq, Hq, D}, q.dtype(), q.device()).transpose(1, 2)
      : Tensor::empty(
            {packed ? 1 : B, packed ? Tq : Hq, packed ? Hq : Tq, D}, q.dtype(),
            q.device());
  Tensor lse = packed ? Tensor::empty({Hq, Tq}, DType::Float32, q.device())
                      : Tensor::empty({B, Hq, Tq}, DType::Float32, q.device());

  ::tensorplay_native_flash::Flash_fwd_params params{};
  params.q_ptr = q.data_ptr();
  params.k_ptr = k.data_ptr();
  params.v_ptr = v.data_ptr();
  params.o_ptr = out.data_ptr();
  params.softmax_lse_ptr = lse.data_ptr<float>();
  params.q_batch_stride = q4.stride(0);
  params.k_batch_stride = paged ? k.stride(0) : k4.stride(0);
  params.v_batch_stride = paged ? v.stride(0) : v4.stride(0);
  params.q_row_stride = q4.stride(row_axis);
  params.k_row_stride = paged ? k.stride(1) : k4.stride(row_axis);
  params.v_row_stride = paged ? v.stride(1) : v4.stride(row_axis);
  params.q_head_stride = q4.stride(head_axis);
  params.k_head_stride = paged ? k.stride(2) : k4.stride(head_axis);
  params.v_head_stride = paged ? v.stride(2) : v4.stride(head_axis);
  params.o_batch_stride = out.stride(0);
  params.o_row_stride = out.stride(row_axis);
  params.o_head_stride = out.stride(head_axis);
  // Grouped-query heads: the kernel reads the key head as bidh / ratio, so one
  // key head serves a contiguous block of ratio query heads.
  params.h = static_cast<int>(Hq);
  params.h_k = static_cast<int>(Hkv);
  params.h_h_k_ratio = static_cast<int>(Hq / Hkv);
  params.b = static_cast<int>(grid_b);
  // A packed call reports the longest sequence here; each block reads its own
  // sequence's extent from the table, and these values only bound the grid.
  const int64_t seqlen_q = packed ? launch.max_seqlen_q : Tq;
  const int64_t seqlen_k = packed ? launch.max_seqlen_k : Tkv;
  params.seqlen_q = static_cast<int>(seqlen_q);
  params.seqlen_k = static_cast<int>(seqlen_k);
  params.seqlen_q_rounded = static_cast<int>((seqlen_q + 127) / 128 * 128);
  params.seqlen_k_rounded = static_cast<int>((seqlen_k + 127) / 128 * 128);
  params.seqlen_knew = 0;
  params.d = static_cast<int>(D);
  params.d_rounded = static_cast<int>(
      (D > 0 && D <= 256 && (D & 7) == 0)
          ? (D <= 32 ? 32 : (D <= 64 ? 64 : (D <= 96 ? 96 : (D <= 128 ? 128 : (D <= 192 ? 192 : 256)))))
          : D);
  params.rotary_dim = 0;
  // A packed call arrives as one buffer of every token in the batch, so its
  // row extent is already the total and the sequence count does not multiply
  // into it again.  A batched call has one extent per batch entry, and there
  // the total is the product of the two.
  params.total_q = static_cast<int>(packed ? Tq : Tq * grid_b);
  params.cu_seqlens_q = const_cast<int32_t*>(launch.cu_seqlens_q);
  // A paged key/value pool does not have a packed key run to fall back on: its
  // live extent arrives through seqused_k, so an absent key table stays absent
  // rather than borrowing the query table.
  params.cu_seqlens_k = const_cast<int32_t*>(
      launch.cu_seqlens_k != nullptr
          ? launch.cu_seqlens_k
          : (paged ? nullptr : launch.cu_seqlens_q));
  // The tables hold running totals, so a block reads its own start and its own
  // extent by differencing two entries.
  params.is_seqlens_k_cumulative = packed && params.cu_seqlens_k != nullptr;
  // Over a packed batch the constant has no batch axis to sit on: the heads and
  // the total token count are what index it, which is the layout the packed
  // callers declare.
  params.unpadded_lse = packed;
  params.seqlenq_ngroups_swapped = false;

  // Both window bounds are measured from the diagonal running from the top
  // left corner to the bottom right one, which the kernel applies itself from
  // the two lengths; what arrives here is how far either side reaches.  A
  // negative bound is unbounded, and the kernel is given a reach rather than a
  // sentinel.  It has to cover every row and column, including the negative
  // lower-right offset when the query run is the longer one, so the key length
  // alone is not wide enough.  Causal is the case the reference names by the
  // bounds alone -- right bound zero, left not -- and it is read that way here
  // too.
  int64_t window_left = launch.window_left;
  int64_t window_right = launch.window_right;
  params.is_causal = window_left < 0 && window_right == 0;
  const int64_t window_sentinel = seqlen_q + seqlen_k + 1;
  if (window_left < 0 && window_right >= 0) window_left = window_sentinel;
  if (window_left >= 0 && window_right < 0) window_right = window_sentinel;
  params.window_size_left = static_cast<int>(window_left);
  params.window_size_right = static_cast<int>(window_right);
  params.causal_diagonal_offset =
      static_cast<int>(launch.causal_diagonal_offset);
  params.causal_diagonal_top_left = launch.causal_diagonal_top_left;

  // The score normaliser is the caller's scale when one was given, and the
  // head width's reciprocal square root otherwise.
  const double s =
      scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(D));
  if (composite::softcap_active(launch.softcap)) {
    // The reference forward applies cap * tanh(score * scale / cap); its
    // kernel takes the reciprocal scale in ``softcap`` and the cap itself as
    // the softmax scale, which is what the log2 normaliser carries.
    params.softcap = static_cast<float>(s / *launch.softcap);
    params.scale_softmax = static_cast<float>(*launch.softcap);
    params.scale_softmax_log2 = params.scale_softmax * 1.4426950408889634f;
  } else {
    params.scale_softmax = static_cast<float>(s);
    params.scale_softmax_log2 = params.scale_softmax * 1.4426950408889634f;
    params.softcap = 0.f;
  }
  const float keep_probability = static_cast<float>(1.0 - launch.dropout_p);
  params.p_dropout = keep_probability;
  params.p_dropout_in_uint8_t =
      static_cast<uint8_t>(std::floor(keep_probability * 255.0f));
  params.rp_dropout = 1.0f / keep_probability;
  params.scale_softmax_rp_dropout = params.rp_dropout * params.scale_softmax;
  params.rng_state = nullptr;
  if (launch.rng_state_out) {
    *launch.rng_state_out = Tensor::zeros({2}, DType::UInt64, q.device());
  }
  if (launch.debug_mask_out) {
    *launch.debug_mask_out = Tensor::empty({0}, q.dtype(), q.device());
    if (launch.return_debug_mask && launch.dropout_p > 0.0) {
      *launch.debug_mask_out = Tensor::zeros(
          {grid_b, Hq, params.seqlen_q_rounded, params.seqlen_k_rounded},
          q.dtype(), q.device());
      params.p_ptr = launch.debug_mask_out->data_ptr();
    }
  }
  if (launch.dropout_p > 0.0) {
    const PhiloxCudaState rng = philox_cuda_state(
        static_cast<uint64_t>(grid_b * Hq * 32));
    if (rng.captured) {
      params.philox_args[0] = reinterpret_cast<uint64_t>(rng.seed_dev);
      params.philox_args[1] = reinterpret_cast<uint64_t>(rng.offset_dev);
      params.philox_args[2] = 1;
      params.philox_args[3] = rng.offset_intragraph;
    } else {
      params.philox_args[0] = rng.seed;
      params.philox_args[1] = rng.offset;
    }
    if (launch.rng_state_out) {
      params.rng_state = launch.rng_state_out->data_ptr<uint64_t>();
    }
  }
  params.is_bf16 = q.dtype() == DType::BFloat16;
  params.is_fp32 = q.dtype() == DType::Float32;
  params.is_rotary_interleaved = false;
  if (launch.alibi_slopes) {
    const std::optional<Tensor> slopes = *launch.alibi_slopes;
    set_alibi_slopes(params, slopes, q, grid_b, Hq);
  } else {
    set_alibi_slopes(params, std::nullopt, q, grid_b, Hq);
  }
  params.leftpad_k = nullptr;
  params.seqused_k = const_cast<int32_t*>(launch.seqused_k);
  params.knew_ptr = nullptr;
  params.vnew_ptr = nullptr;
  params.cache_batch_idx = nullptr;
  params.block_table = const_cast<int32_t*>(launch.block_table);
  params.block_table_batch_stride = launch.block_table_batch_stride;
  params.page_block_size = static_cast<int>(launch.page_block_size);
   // The block count is what decides the cut, not the shape: a call that already
   // fills the device is cut once, however long its context is.  A packed batch
   // is left alone because its extents come from a table rather than a length.
   // A causal call bounds the walk of the rows a split serves by the diagonal:
   // the rows a block owns admit no key past their own index, so the context
   // tiles past the last query row of the whole call are dead weight -- the
   // split count is capped by the blocks the diagonal actually covers, which
   // keeps a one-row decode step from paying for slices that read keys no row
   // can reach and a combine pass over slices that hold nothing.
   const int64_t split_seqlen_k =
       params.is_causal && !packed ? std::min(Tkv, Tq) : Tkv;
   const bool fp32_d64 = q.dtype() == DType::Float32 && D == 64;
   const SdpaSplitBuffers split = packed || launch.dropout_p > 0.0 || fp32_d64
       ? SdpaSplitBuffers{}
       : sdpa_set_params_splitkv(params, grid_b, Hq, D, split_seqlen_k, Tq, D,
                                 launch.num_splits, q.device());
    // Each key tile draws dropout positions when it is visited.  Evaluating a
    // second key partition would repeat those draws, so dropout uses one pass.
    // The float32 head-64 leaf is single-pass only, so keep num_splits at 1.
    if (launch.dropout_p > 0.0 || fp32_d64) params.num_splits = 1;
    // The page-table walk lives in the splitting leaf, and asking it for one
    // partition selects the aligned tile whose key width fits a page.
    if (paged) params.num_splits = 1;

  ::tensorplay_native_flash::run_mha_fwd(
      params, getCurrentCUDAStream().stream(),
      /*force_split_kernel=*/params.num_splits > 1);
  TP_CUDA_CHECK(cudaGetLastError());
  if (launch.lse_out) *launch.lse_out = lse;
  // The schedule answers with the head on the second axis; each contract names
  // its own order and restates it.  A packed result is already the whole token
  // run, which is the order a packed contract names.
  return {packed ? out.reshape({Tq, Hq, D}) : out, lse};
}
#endif

// ---------------------------------------------------------------------------
// Reference backward for the flash/naive forward implementations.
//
// The forward kernel intentionally does not retain an O(T^2) probability
// matrix.  Backward reconstructs the probabilities once and then uses three
// streaming matrix-vector kernels.  This keeps the autograd path correct for
// training while bounding workspace to three fp32 [B,H,T,T] buffers rather
// than retaining every forward intermediate.
// ---------------------------------------------------------------------------

// The scores arrive scaled and unmasked, one query row per block; masking and
// normalizing them in place leaves the probability rows the gradient products
// read.
__global__ void sdpa_backward_softmax_rows_kernel(
    float* __restrict__ probs, int64_t query_rows, int64_t T, bool is_causal) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= query_rows) return;
  const int64_t t = row % T;
  float* p_row = probs + row * T;
  __shared__ float reduce_smem[32];

  float local_max = -INFINITY;
  for (int64_t kk = threadIdx.x; kk < T; kk += blockDim.x) {
    float score = p_row[kk];
    if (is_causal && kk > t) {
      score = -INFINITY;
      p_row[kk] = score;
    }
    local_max = max(local_max, score);
  }
  const float row_max = blockReduceMax(local_max, reduce_smem);

  float local_sum = 0.f;
  for (int64_t kk = threadIdx.x; kk < T; kk += blockDim.x) {
    const float score = p_row[kk];
    const float p = isfinite(score) ? expf(score - row_max) : 0.f;
    p_row[kk] = p;
    local_sum += p;
  }
  const float total_exp = blockReduceSum(local_sum, reduce_smem);
  const float inverse = total_exp > 0.f ? 1.f / total_exp : 0.f;

  for (int64_t kk = threadIdx.x; kk < T; kk += blockDim.x)
    p_row[kk] = p_row[kk] * inverse;
}

// The row statistic that the score gradient subtracts.  Written once per query
// row -- one value for every (batch, head, query) triple -- so the score
// gradient is a single pass that reads it, rather than a pass that re-reduces
// the whole row at every element of it.  A row is owned by one block, which is
// what lets the reduction over it be a block reduction.
__global__ void sdpa_backward_delta_kernel(
    const float* __restrict__ probs, const float* __restrict__ dprob,
    float* __restrict__ delta, int64_t num_query_rows, int64_t T) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (r >= num_query_rows) return;
  const float* p_row = probs + r * T;
  const float* dp_row = dprob + r * T;
  float local = 0.f;
  for (int64_t j = threadIdx.x; j < T; j += blockDim.x)
    local += p_row[j] * dp_row[j];
  __shared__ float reduce_smem[32];
  delta[r] = blockReduceSum(local, reduce_smem);
}

// dS[t, j] = P[t, j] * (dP[t, j] - delta[t]), written over dP: each element is
// read and then written by the one thread that owns it, so the two pointers
// may name the same memory and neither is declared unaliased.
__global__ void sdpa_backward_dscore_kernel(
    const float* __restrict__ probs, const float* dprob,
    const float* __restrict__ delta, float* dscore, int64_t rows,
    int64_t T, float scale) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = rows * T * T;
  if (idx >= total) return;
  const int64_t query_row = idx / T;
  dscore[idx] = probs[idx] * (dprob[idx] - delta[query_row]) * scale;
}

// The row statistic the score gradient subtracts, read off the forward's
// output: sum_j P[t, j] dP[t, j] = sum_j P[t, j] (dO[t] . V[j]) = dO[t] . O[t],
// a dot product over the head width instead of a pass over the score row.
// One warp owns one query row.
__global__ void sdpa_backward_delta_from_output_kernel(
    const float* __restrict__ grad_out, const float* __restrict__ out,
    float* __restrict__ delta, int64_t num_query_rows, int64_t D) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) +
                    threadIdx.x / 32;
  if (r >= num_query_rows) return;
  const int lane = threadIdx.x % 32;
  const float* go_row = grad_out + r * D;
  const float* o_row = out + r * D;
  float local = 0.f;
  for (int64_t d = lane; d < D; d += 32) local += go_row[d] * o_row[d];
  local = subwarp32ReduceSum(local);
  if (lane == 0) delta[r] = local;
}

// Probabilities and score gradient in one pass, from the scaled scores and
// the forward's log-sum-exp: P = exp(S - lse) and dS = P (dP - delta) scale.
// Each element is read and written by the one thread that owns it, so the
// results overwrite the scores and the probability gradient in place.  Keys
// past the query under the causal mask have no probability and no gradient.
__global__ void sdpa_backward_scores_from_lse_kernel(
    float* scores_to_probs, float* dprob_to_dscore,
    const float* __restrict__ lse, const float* __restrict__ delta,
    int64_t rows, int64_t T, float scale, bool is_causal) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = rows * T * T;
  if (idx >= total) return;
  const int64_t query_row = idx / T;
  const int64_t key = idx - query_row * T;
  if (is_causal && key > query_row % T) {
    scores_to_probs[idx] = 0.f;
    dprob_to_dscore[idx] = 0.f;
    return;
  }
  const float p = expf(scores_to_probs[idx] - lse[query_row]);
  scores_to_probs[idx] = p;
  dprob_to_dscore[idx] = p * (dprob_to_dscore[idx] - delta[query_row]) * scale;
}

// Every product the backward needs is a batched matrix product over the
// (batch, head) pairs -- the scores Q K^T, the probability gradient dO V^T,
// and the three operand gradients P^T dO, dS K and dS^T Q -- so each is one
// strided-batched library call; only the row softmax, the row statistic and
// the score gradient are kernels of their own.  The two score-sized
// intermediates are materialized, as the forward of the same shapes does.  A
// reduced-precision operand is widened once on the way in, so the scores and
// every accumulation stay in float whatever the call's element type.
std::tuple<Tensor, Tensor, Tensor> sdpa_backward_impl(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, bool is_causal) {
  const DType dtype = query.dtype();
  const int64_t B = query.size(0), H = query.size(1);
  const int64_t T = query.size(2), D = query.size(3);
  const int64_t batch = B * H;
  const int64_t query_rows = batch * T;
  if (query_rows == 0 || D == 0) {
    return {Tensor::zeros({B, H, T, D}, dtype, query.device()),
            Tensor::zeros({B, H, T, D}, dtype, query.device()),
            Tensor::zeros({B, H, T, D}, dtype, query.device())};
  }
  auto packed = [&](const Tensor& t) {
    Tensor widened = t.dtype() == DType::Float32 ? t : t.to(DType::Float32);
    return widened.contiguous().reshape({batch, T, D});
  };
  const Tensor q = packed(query);
  const Tensor k = packed(key);
  const Tensor v = packed(value);
  const Tensor go = packed(grad_output);
  Tensor probs = Tensor::empty({batch, T, T}, DType::Float32, query.device());
  Tensor dprob = Tensor::empty({batch, T, T}, DType::Float32, query.device());
  const float scale = 1.f / sqrtf(static_cast<float>(D));
  const long long td = static_cast<long long>(T) * D;
  const long long tt = static_cast<long long>(T) * T;
  cudaStream_t stream = getCurrentCUDAStream().stream();

  gemm_strided_batched_3d_op(q, k, probs, batch, T, T, D, td, td,
                             /*transpose_b=*/true, scale, 0.0);
  sdpa_backward_softmax_rows_kernel<<<
      static_cast<unsigned>(query_rows), 128, 0, stream>>>(
      probs.data_ptr<float>(), query_rows, T, is_causal);
  gemm_strided_batched_3d_op(go, v, dprob, batch, T, T, D, td, td,
                             /*transpose_b=*/true, 1.0, 0.0);
  Tensor delta = Tensor::empty({query_rows}, DType::Float32, query.device());
  sdpa_backward_delta_kernel<<<
      static_cast<unsigned>(query_rows), 128, 0, stream>>>(
      probs.data_ptr<float>(), dprob.data_ptr<float>(),
      delta.data_ptr<float>(), query_rows, T);
  constexpr int threads = 256;
  const int64_t score_elems = batch * tt;
  sdpa_backward_dscore_kernel<<<
      static_cast<unsigned>((score_elems + threads - 1) / threads), threads, 0,
      stream>>>(
      probs.data_ptr<float>(), dprob.data_ptr<float>(), delta.data_ptr<float>(),
      dprob.data_ptr<float>(), batch, T, scale);
  TP_CUDA_CHECK(cudaGetLastError());

  Tensor d_q = Tensor::empty({batch, T, D}, DType::Float32, query.device());
  Tensor d_k = Tensor::empty({batch, T, D}, DType::Float32, query.device());
  Tensor d_v = Tensor::empty({batch, T, D}, DType::Float32, query.device());
  gemm_strided_batched_3d_ops(probs, go, d_v, batch, T, D, T, tt, td,
                              /*transpose_a=*/true, /*transpose_b=*/false,
                              1.0, 0.0);
  gemm_strided_batched_3d(dprob, k, d_q, batch, T, D, T, tt, td, 1.0, 0.0);
  gemm_strided_batched_3d_ops(dprob, q, d_k, batch, T, D, T, tt, td,
                              /*transpose_a=*/true, /*transpose_b=*/false,
                              1.0, 0.0);
  auto restored = [&](const Tensor& t) {
    Tensor shaped = t.reshape({B, H, T, D});
    return dtype == DType::Float32 ? shaped : shaped.to(dtype);
  };
  return {restored(d_q), restored(d_k), restored(d_v)};
}

// The same products when the forward kept its output and each row's
// log-sum-exp: the probabilities are one exponential per score and the row
// statistic is read off the output, so the score rows are never normalized
// again -- one pass over the two score-sized buffers instead of three.
std::tuple<Tensor, Tensor, Tensor> sdpa_backward_from_lse(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& output, const Tensor& logsumexp,
    bool is_causal) {
  const DType dtype = query.dtype();
  const int64_t B = query.size(0), H = query.size(1);
  const int64_t T = query.size(2), D = query.size(3);
  const int64_t batch = B * H;
  const int64_t query_rows = batch * T;
  if (T == 1) {
    // A single query attending to one key always has softmax probability 1,
    // so dQ and dK are identically zero and dV equals grad_output.
    Tensor zq = Tensor::zeros({B, H, 1, D}, dtype, query.device());
    Tensor zk = Tensor::zeros({B, H, 1, D}, dtype, query.device());
    Tensor dv = grad_output.dtype() == dtype ? grad_output.contiguous()
                                             : grad_output.to(dtype).contiguous();
    return {zq, zk, dv};
  }
  auto packed = [&](const Tensor& t) {
    Tensor widened = t.dtype() == DType::Float32 ? t : t.to(DType::Float32);
    return widened.contiguous().reshape({batch, T, D});
  };
  const Tensor q = packed(query);
  const Tensor k = packed(key);
  const Tensor v = packed(value);
  const Tensor go = packed(grad_output);
  const Tensor o = packed(output);
  Tensor probs = Tensor::empty({batch, T, T}, DType::Float32, query.device());
  Tensor dprob = Tensor::empty({batch, T, T}, DType::Float32, query.device());
  const float scale = 1.f / sqrtf(static_cast<float>(D));
  const long long td = static_cast<long long>(T) * D;
  const long long tt = static_cast<long long>(T) * T;
  cudaStream_t stream = getCurrentCUDAStream().stream();

  Tensor delta = Tensor::empty({query_rows}, DType::Float32, query.device());
  constexpr int rows_per_block = 4;
  sdpa_backward_delta_from_output_kernel<<<
      static_cast<unsigned>((query_rows + rows_per_block - 1) / rows_per_block),
      32 * rows_per_block, 0, stream>>>(
      go.data_ptr<float>(), o.data_ptr<float>(), delta.data_ptr<float>(),
      query_rows, D);
  gemm_strided_batched_3d_op(q, k, probs, batch, T, T, D, td, td,
                             /*transpose_b=*/true, scale, 0.0);
  gemm_strided_batched_3d_op(go, v, dprob, batch, T, T, D, td, td,
                             /*transpose_b=*/true, 1.0, 0.0);
  constexpr int threads = 256;
  const int64_t score_elems = batch * tt;
  sdpa_backward_scores_from_lse_kernel<<<
      static_cast<unsigned>((score_elems + threads - 1) / threads), threads, 0,
      stream>>>(
      probs.data_ptr<float>(), dprob.data_ptr<float>(),
      logsumexp.data_ptr<float>(), delta.data_ptr<float>(), batch, T, scale,
      is_causal);
  TP_CUDA_CHECK(cudaGetLastError());

  Tensor d_q = Tensor::empty({batch, T, D}, DType::Float32, query.device());
  Tensor d_k = Tensor::empty({batch, T, D}, DType::Float32, query.device());
  Tensor d_v = Tensor::empty({batch, T, D}, DType::Float32, query.device());
  gemm_strided_batched_3d_ops(probs, go, d_v, batch, T, D, T, tt, td,
                              /*transpose_a=*/true, /*transpose_b=*/false,
                              1.0, 0.0);
  gemm_strided_batched_3d(dprob, k, d_q, batch, T, D, T, tt, td, 1.0, 0.0);
  gemm_strided_batched_3d_ops(dprob, q, d_k, batch, T, D, T, tt, td,
                              /*transpose_a=*/true, /*transpose_b=*/false,
                              1.0, 0.0);
  auto restored = [&](const Tensor& t) {
    Tensor shaped = t.reshape({B, H, T, D});
    return dtype == DType::Float32 ? shaped : shaped.to(dtype);
  };
  return {restored(d_q), restored(d_k), restored(d_v)};
}

// ---------------------------------------------------------------------------
// Block-tiled BF16/FP16 Tensor-Core LSE backward with native GQA folding.
//
// Targets Hygon DCU (gfx936) and non-CuTe-Flash GPUs across all head widths
// (including Qwen3.8-27B's D=256, 24Q/4KV GQA) with O(T) workspace (~48 MB
// regardless of sequence length), 2x causal tile skip, zero KV head expansion,
// and FP32 accumulation of scores, probabilities, and dQ/dK/dV.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void __launch_bounds__(256)
sdpa_bwd_delta_typed_kernel(const T* __restrict__ grad_out,
                            const T* __restrict__ out,
                            float* __restrict__ delta,
                            int64_t num_rows,
                            int64_t D) {
  constexpr int kRowsPerBlock = 4;
  constexpr int kLanesPerRow = 64;
  const int row_in_blk = static_cast<int>(threadIdx.x) / kLanesPerRow;
  const int lane = static_cast<int>(threadIdx.x) & (kLanesPerRow - 1);
  const int64_t r = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_blk;
  __shared__ float smem[kRowsPerBlock][kLanesPerRow];
  float local = 0.0f;
  if (r < num_rows) {
    const T* go_row = grad_out + r * D;
    const T* o_row = out + r * D;
    for (int64_t d = lane; d < D; d += kLanesPerRow) {
      local = fmaf(static_cast<float>(go_row[d]), static_cast<float>(o_row[d]),
                   local);
    }
  }
  smem[row_in_blk][lane] = local;
  __syncthreads();
  for (int off = kLanesPerRow / 2; off > 0; off >>= 1) {
    if (lane < off) {
      smem[row_in_blk][lane] += smem[row_in_blk][lane + off];
    }
    __syncthreads();
  }
  if (lane == 0 && r < num_rows) {
    delta[r] = smem[row_in_blk][0];
  }
}

template <typename T>
__global__ void __launch_bounds__(256)
sdpa_bwd_pack_q_do_tile_kernel(const T* __restrict__ q_full,
                               const T* __restrict__ do_full,
                               T* __restrict__ q_tile,
                               T* __restrict__ do_tile,
                               int64_t BHq,
                               int64_t Tq,
                               int64_t q0,
                               int64_t q_len,
                               int64_t D) {
  const int64_t total = BHq * q_len * D;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t d = idx % D;
    const int64_t rem = idx / D;
    const int64_t qi = rem % q_len;
    const int64_t bhq = rem / q_len;
    const int64_t src_idx = (bhq * Tq + (q0 + qi)) * D + d;
    q_tile[idx] = q_full[src_idx];
    do_tile[idx] = do_full[src_idx];
  }
}

template <typename T>
__global__ void __launch_bounds__(256)
sdpa_bwd_unpack_dq_tile_kernel(const float* __restrict__ dq_tile,
                               T* __restrict__ dq_full,
                               int64_t BHq,
                               int64_t Tq,
                               int64_t q0,
                               int64_t q_len,
                               int64_t D) {
  const int64_t total = BHq * q_len * D;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t d = idx % D;
    const int64_t rem = idx / D;
    const int64_t qi = rem % q_len;
    const int64_t bhq = rem / q_len;
    const int64_t dst_idx = (bhq * Tq + (q0 + qi)) * D + d;
    dq_full[dst_idx] = static_cast<T>(dq_tile[idx]);
  }
}

template <typename T>
__global__ void __launch_bounds__(256)
sdpa_bwd_tile_probs_dscore_kernel(const float* __restrict__ s_tile,
                                  const float* __restrict__ dp_tile,
                                  const float* __restrict__ lse,
                                  const float* __restrict__ delta,
                                  T* __restrict__ p_out,
                                  T* __restrict__ ds_out,
                                  int64_t BHq,
                                  int64_t Tq,
                                  int64_t q0,
                                  int64_t q_len,
                                  int64_t k0,
                                  int64_t k_len,
                                  float scale,
                                  bool is_causal) {
  const int64_t total = BHq * q_len * k_len;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t ki = idx % k_len;
    const int64_t row = idx / k_len;
    const int64_t qi = row % q_len;
    const int64_t bhq = row / q_len;
    const int64_t q_pos = q0 + qi;
    const int64_t k_pos = k0 + ki;
    if (is_causal && k_pos > q_pos) {
      p_out[idx] = static_cast<T>(0.0f);
      ds_out[idx] = static_cast<T>(0.0f);
      continue;
    }
    const int64_t stat_idx = bhq * Tq + q_pos;
    const float lse_v = lse[stat_idx];
    if (!isfinite(lse_v)) {
      p_out[idx] = static_cast<T>(0.0f);
      ds_out[idx] = static_cast<T>(0.0f);
      continue;
    }
    const float p = expf(s_tile[idx] - lse_v);
    const float ds = p * (dp_tile[idx] - delta[stat_idx]) * scale;
    p_out[idx] = static_cast<T>(p);
    ds_out[idx] = static_cast<T>(ds);
  }
}

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_tiled_lse_gqa(
    const Tensor& grad_output,
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& output,
    const Tensor& logsumexp,
    bool is_causal,
    float scale) {
  OptionalCUDAGuard device_guard(query.device());
  const DType dtype = query.dtype();
  const int64_t B = query.size(0);
  const int64_t Hq = query.size(1);
  const int64_t Tq = query.size(2);
  const int64_t D = query.size(3);
  const int64_t Hkv = key.size(1);
  const int64_t Tk = key.size(2);
  const int64_t G = Hq / Hkv;
  const int64_t BHq = B * Hq;
  const int64_t BHkv = B * Hkv;
  const Device dev = query.device();
  const cudaStream_t stream = getCurrentCUDAStream().stream();

  Tensor q_c = query.is_contiguous() ? query : query.contiguous();
  Tensor k_c = (key.is_contiguous() ? key : key.contiguous()).reshape({BHkv, Tk, D});
  Tensor v_c = (value.is_contiguous() ? value : value.contiguous()).reshape({BHkv, Tk, D});
  Tensor go_c = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
  Tensor o_c = output.is_contiguous() ? output : output.contiguous();
  Tensor lse_c = logsumexp.is_contiguous() ? logsumexp : logsumexp.contiguous();

  // 1. delta[bhq, tq] = sum_d (dO * O) directly from BF16/FP16 inputs.
  const int64_t query_rows = BHq * Tq;
  Tensor delta = Tensor::empty({query_rows}, DType::Float32, dev);
  if (query_rows > 0) {
    const unsigned delta_blocks =
        static_cast<unsigned>((query_rows + 3) / 4);
    if (dtype == DType::BFloat16) {
      sdpa_bwd_delta_typed_kernel<tensorplay::BFloat16>
          <<<delta_blocks, 256, 0, stream>>>(
              go_c.data_ptr<tensorplay::BFloat16>(),
              o_c.data_ptr<tensorplay::BFloat16>(),
              delta.data_ptr<float>(), query_rows, D);
    } else {
      sdpa_bwd_delta_typed_kernel<tensorplay::Half>
          <<<delta_blocks, 256, 0, stream>>>(
              go_c.data_ptr<tensorplay::Half>(),
              o_c.data_ptr<tensorplay::Half>(),
              delta.data_ptr<float>(), query_rows, D);
    }
    TP_CUDA_CHECK(cudaGetLastError());
  }

  Tensor dq_out = Tensor::empty({B, Hq, Tq, D}, dtype, dev);
  Tensor dk_f32 = Tensor::zeros({BHkv, Tk, D}, DType::Float32, dev);
  Tensor dv_f32 = Tensor::zeros({BHkv, Tk, D}, DType::Float32, dev);

  constexpr int64_t kBq = 256;
  constexpr int64_t kBk = 512;
  const int64_t max_q = std::min<int64_t>(kBq, Tq);
  const int64_t max_k = std::min<int64_t>(kBk, Tk);

  // Allocate reusable O(T)-independent tile scratch buffers once.
  Tensor q_tile_buf = Tensor::empty({BHkv * G * max_q * D}, dtype, dev);
  Tensor do_tile_buf = Tensor::empty({BHkv * G * max_q * D}, dtype, dev);
  Tensor dq_tile_buf = Tensor::empty({BHkv * G * max_q * D}, DType::Float32, dev);
  Tensor s_tile_buf = Tensor::empty({BHkv * G * max_q * max_k}, DType::Float32, dev);
  Tensor dp_tile_buf = Tensor::empty({BHkv * G * max_q * max_k}, DType::Float32, dev);
  Tensor p_tile_buf = Tensor::empty({BHkv * G * max_q * max_k}, dtype, dev);
  Tensor ds_tile_buf = Tensor::empty({BHkv * G * max_q * max_k}, dtype, dev);

  const long long stride_kv = static_cast<long long>(Tk) * D;

  for (int64_t q0 = 0; q0 < Tq; q0 += kBq) {
    const int64_t q_len = std::min<int64_t>(kBq, Tq - q0);
    const int64_t M_q = G * q_len;
    const int64_t q_elems = BHq * q_len * D;
    const unsigned q_blocks = static_cast<unsigned>(
        std::min<int64_t>((q_elems + 255) / 256, 65535));

    Tensor q_tile = q_tile_buf.slice(0, 0, q_elems).reshape({BHkv, M_q, D});
    Tensor do_tile = do_tile_buf.slice(0, 0, q_elems).reshape({BHkv, M_q, D});
    Tensor dq_tile = dq_tile_buf.slice(0, 0, q_elems).reshape({BHkv, M_q, D});

    if (dtype == DType::BFloat16) {
      sdpa_bwd_pack_q_do_tile_kernel<tensorplay::BFloat16>
          <<<q_blocks, 256, 0, stream>>>(
              q_c.data_ptr<tensorplay::BFloat16>(),
              go_c.data_ptr<tensorplay::BFloat16>(),
              q_tile.data_ptr<tensorplay::BFloat16>(),
              do_tile.data_ptr<tensorplay::BFloat16>(),
              BHq, Tq, q0, q_len, D);
    } else {
      sdpa_bwd_pack_q_do_tile_kernel<tensorplay::Half>
          <<<q_blocks, 256, 0, stream>>>(
              q_c.data_ptr<tensorplay::Half>(),
              go_c.data_ptr<tensorplay::Half>(),
              q_tile.data_ptr<tensorplay::Half>(),
              do_tile.data_ptr<tensorplay::Half>(),
              BHq, Tq, q0, q_len, D);
    }

    const int64_t k_limit = is_causal ? std::min<int64_t>(Tk, q0 + q_len) : Tk;
    const long long stride_q = static_cast<long long>(M_q) * D;

    if (k_limit <= 0) {
      dq_tile.zero_();
    }
    for (int64_t k0 = 0; k0 < k_limit; k0 += kBk) {
      const int64_t k_len = std::min<int64_t>(kBk, k_limit - k0);
      const int64_t score_elems = BHq * q_len * k_len;
      const long long stride_s = static_cast<long long>(M_q) * k_len;

      Tensor s_tile = s_tile_buf.slice(0, 0, score_elems).reshape({BHkv, M_q, k_len});
      Tensor dp_tile = dp_tile_buf.slice(0, 0, score_elems).reshape({BHkv, M_q, k_len});
      Tensor p_tile = p_tile_buf.slice(0, 0, score_elems).reshape({BHkv, M_q, k_len});
      Tensor ds_tile = ds_tile_buf.slice(0, 0, score_elems).reshape({BHkv, M_q, k_len});

      Tensor k_slice = k_c.select(1, k0);
      Tensor v_slice = v_c.select(1, k0);
      Tensor dk_slice = dk_f32.select(1, k0);
      Tensor dv_slice = dv_f32.select(1, k0);

      // S_tile (FP32) = scale * Q_tile (low) @ K_slice (low)^T
      gemm_strided_batched_3d_window(
          q_tile, k_slice, s_tile, BHkv, M_q, k_len, D,
          stride_q, stride_kv, stride_s, D, D,
          /*transpose_a=*/false, /*transpose_b=*/true, scale, 0.0);
      // dP_tile (FP32) = dO_tile (low) @ V_slice (low)^T
      gemm_strided_batched_3d_window(
          do_tile, v_slice, dp_tile, BHkv, M_q, k_len, D,
          stride_q, stride_kv, stride_s, D, D,
          /*transpose_a=*/false, /*transpose_b=*/true, 1.0, 0.0);

      // Compute P_tile (low) and dS_tile (low) from S_tile, dP_tile, lse, delta.
      const unsigned s_blocks = static_cast<unsigned>(
          std::min<int64_t>((score_elems + 255) / 256, 65535));
      if (dtype == DType::BFloat16) {
        sdpa_bwd_tile_probs_dscore_kernel<tensorplay::BFloat16>
            <<<s_blocks, 256, 0, stream>>>(
                s_tile.data_ptr<float>(), dp_tile.data_ptr<float>(),
                lse_c.data_ptr<float>(), delta.data_ptr<float>(),
                p_tile.data_ptr<tensorplay::BFloat16>(),
                ds_tile.data_ptr<tensorplay::BFloat16>(),
                BHq, Tq, q0, q_len, k0, k_len, scale, is_causal);
      } else {
        sdpa_bwd_tile_probs_dscore_kernel<tensorplay::Half>
            <<<s_blocks, 256, 0, stream>>>(
                s_tile.data_ptr<float>(), dp_tile.data_ptr<float>(),
                lse_c.data_ptr<float>(), delta.data_ptr<float>(),
                p_tile.data_ptr<tensorplay::Half>(),
                ds_tile.data_ptr<tensorplay::Half>(),
                BHq, Tq, q0, q_len, k0, k_len, scale, is_causal);
      }

      // dV_slice (FP32) += P_tile (low)^T @ dO_tile (low)  (folds all G heads!)
      gemm_strided_batched_3d_window(
          p_tile, do_tile, dv_slice, BHkv, k_len, D, M_q,
          stride_s, stride_q, stride_kv, k_len, D,
          /*transpose_a=*/true, /*transpose_b=*/false, 1.0, 1.0);
      // dK_slice (FP32) += dS_tile (low)^T @ Q_tile (low)  (folds all G heads!)
      gemm_strided_batched_3d_window(
          ds_tile, q_tile, dk_slice, BHkv, k_len, D, M_q,
          stride_s, stride_q, stride_kv, k_len, D,
          /*transpose_a=*/true, /*transpose_b=*/false, 1.0, 1.0);
      // dQ_tile (FP32) += dS_tile (low) @ K_slice (low)
      gemm_strided_batched_3d_window(
          ds_tile, k_slice, dq_tile, BHkv, M_q, D, k_len,
          stride_s, stride_kv, stride_q, k_len, D,
          /*transpose_a=*/false, /*transpose_b=*/false, 1.0,
          k0 == 0 ? 0.0 : 1.0);
    }

    if (dtype == DType::BFloat16) {
      sdpa_bwd_unpack_dq_tile_kernel<tensorplay::BFloat16>
          <<<q_blocks, 256, 0, stream>>>(
              dq_tile.data_ptr<float>(),
              dq_out.data_ptr<tensorplay::BFloat16>(),
              BHq, Tq, q0, q_len, D);
    } else {
      sdpa_bwd_unpack_dq_tile_kernel<tensorplay::Half>
          <<<q_blocks, 256, 0, stream>>>(
              dq_tile.data_ptr<float>(),
              dq_out.data_ptr<tensorplay::Half>(),
              BHq, Tq, q0, q_len, D);
    }
  }
  TP_CUDA_CHECK(cudaGetLastError());

  Tensor dk_out = dk_f32.reshape({B, Hkv, Tk, D}).to(dtype);
  Tensor dv_out = dv_f32.reshape({B, Hkv, Tk, D}).to(dtype);
  return {dq_out, dk_out, dv_out};
}

// ---------------------------------------------------------------------------
// O(S) memory-efficient tiled FP32 attention forward & backward.
//
// Avoids materializing O(S^2) score/probability buffers for float32 attention
// by streaming key/value tiles in shared memory and accumulating gradients in
// registers.  Output tensors are always contiguous [B, H, T, D] so the meta
// stride contract stays exact across every head width.
// ---------------------------------------------------------------------------

inline bool fp32_tiled_sdp_allowed(const Context& ctx) {
  return ctx.userEnabledMemEfficientSDP() ||
         (ctx.userEnabledFlashSDP() && !ctx.userEnabledMathSDP());
}

struct Fp32MaskDesc {
  int mode = 0;  // 0: none, 1: bool, 2: float32
  const void* ptr = nullptr;
  int64_t bs = 0, hs = 0, rs = 0, cs = 0;
};

inline bool resolve_fp32_tiled_mask(
    const std::optional<Tensor>& attn_mask,
    int64_t B, int64_t Hq, int64_t Tq, int64_t Tk,
    const Device& device, Fp32MaskDesc& desc) {
  desc = Fp32MaskDesc{};
  if (!attn_mask.has_value() || !attn_mask->defined()) {
    return true;
  }
  const Tensor& m = *attn_mask;
  if (m.device() != device || m.numel() == 0) return false;
  if (m.dtype() == DType::Bool) {
    desc.mode = 1;
  } else if (m.dtype() == DType::Float32) {
    desc.mode = 2;
  } else {
    return false;
  }
  const int64_t nd = m.dim();
  if (nd < 1 || nd > 4) return false;
  const int64_t target[4] = {B, Hq, Tq, Tk};
  int64_t strides[4] = {0, 0, 0, 0};
  for (int64_t d = 0; d < 4; ++d) {
    const int64_t md = d - (4 - nd);
    if (md < 0) {
      strides[d] = 0;
    } else {
      const int64_t sz = m.size(md);
      if (sz == 1) {
        strides[d] = 0;
      } else if (sz == target[d]) {
        strides[d] = m.stride(md);
      } else {
        return false;
      }
    }
  }
  desc.ptr = m.data_ptr();
  desc.bs = strides[0];
  desc.hs = strides[1];
  desc.rs = strides[2];
  desc.cs = strides[3];
  return true;
}

template <int kWarps, int kBM, int kBN, int kMaxD, bool HasSoftcap,
          int MaskMode = 0>
__global__ __launch_bounds__(kWarps * 32) void sdpa_fp32_tiled_fwd_kernel(
    const float* __restrict__ q_ptr, const float* __restrict__ k_ptr,
    const float* __restrict__ v_ptr, float* __restrict__ out_ptr,
    float* __restrict__ lse_ptr, int64_t B, int64_t Hq, int64_t Hkv,
    int64_t Tq, int64_t Tk, int64_t D, int64_t q_bs, int64_t q_hs,
    int64_t q_rs, int64_t k_bs, int64_t k_hs, int64_t k_rs, int64_t v_bs,
    int64_t v_hs, int64_t v_rs, float scale, float softcap, bool is_causal,
    const void* __restrict__ mask_ptr, int64_t m_bs, int64_t m_hs,
    int64_t m_rs, int64_t m_cs) {
  static_assert(kBM % (kWarps * 4) == 0 && kBN % 8 == 0 && kMaxD % 8 == 0,
                "Forward tile dimensions must match warp register layout");
  constexpr int kThreads = kWarps * 32;
  constexpr int kWM = kBM / kWarps;
  constexpr int kRM = kWM / 4;
  constexpr int kCN = kBN / 8;
  constexpr int kCD = kMaxD / 8;
  constexpr int kD_pad = kMaxD + 1;
  static_assert(kRM * kCN <= 32, "Forward mask bitmask must fit in uint32_t");
#if defined(USE_ROCM)
  constexpr unsigned long long kFullMask = 0xffffffffffffffffull;
#else
  constexpr unsigned kFullMask = 0xffffffffu;
#endif

  extern __shared__ float smem[];
  float* sQ = smem;
  float* sK = sQ + kBM * kD_pad;
  float* sV = sK + kBN * kD_pad;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_lane = lane >> 3;
  const int c_lane = lane & 7;

  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  const int64_t b = bh / Hq;
  const int64_t hq = bh - b * Hq;
  const int64_t hkv = hq / (Hq / Hkv);
  const int64_t q0 = static_cast<int64_t>(blockIdx.y) * kBM;

  const float* q_head = q_ptr + b * q_bs + hq * q_hs;
  const float* k_head = k_ptr + b * k_bs + hkv * k_hs;
  const float* v_head = v_ptr + b * v_bs + hkv * v_hs;
  float* out_head = out_ptr + bh * Tq * D;

  for (int idx = tid; idx < kBM * kMaxD; idx += kThreads) {
    const int m = idx / kMaxD;
    const int d = idx - m * kMaxD;
    const int64_t qg = q0 + m;
    sQ[m * kD_pad + d] = (qg < Tq && d < D) ? q_head[qg * q_rs + d] : 0.f;
  }

  float acc_O[kRM][kCD];
  float row_max[kRM];
  float row_sum[kRM];
#pragma unroll
  for (int r = 0; r < kRM; ++r) {
    row_max[r] = -INFINITY;
    row_sum[r] = 0.f;
#pragma unroll
    for (int cd = 0; cd < kCD; ++cd) {
      acc_O[r][cd] = 0.f;
    }
  }

  const int64_t max_k = (MaskMode == 0 && is_causal) ? min(Tk, q0 + kBM) : Tk;
  const int d_lim = static_cast<int>(D);

#pragma unroll 1
  for (int64_t k0 = 0; k0 < max_k; k0 += kBN) {
    uint32_t keep_bits = 0u;
    if constexpr (MaskMode == 1) {
      const bool* m_head =
          static_cast<const bool*>(mask_ptr) + b * m_bs + hq * m_hs;
#pragma unroll
      for (int r = 0; r < kRM; ++r) {
        const int64_t qg = q0 + warp * kWM + r_lane + r * 4;
        if (qg < Tq) {
          const bool* m_row = m_head + qg * m_rs;
#pragma unroll
          for (int c = 0; c < kCN; ++c) {
            const int64_t kg = k0 + c_lane + c * 8;
            if (kg < Tk && m_row[kg * m_cs]) {
              keep_bits |= (1u << (r * kCN + c));
            }
          }
        }
      }
      if (!__syncthreads_or(keep_bits != 0u)) continue;
    }

    for (int idx = tid; idx < kBN * kMaxD; idx += kThreads) {
      const int n = idx / kMaxD;
      const int d = idx - n * kMaxD;
      const int64_t kg = k0 + n;
      const bool valid = (kg < Tk) && (d < D);
      sK[n * kD_pad + d] = valid ? k_head[kg * k_rs + d] : 0.f;
      sV[n * kD_pad + d] = valid ? v_head[kg * v_rs + d] : 0.f;
    }
    __syncthreads();

    float s_reg[kRM][kCN];
#pragma unroll
    for (int r = 0; r < kRM; ++r) {
#pragma unroll
      for (int c = 0; c < kCN; ++c) {
        s_reg[r][c] = 0.f;
      }
    }

#pragma unroll 1
    for (int d = 0; d < d_lim; ++d) {
      float qv[kRM];
      float kv[kCN];
#pragma unroll
      for (int r = 0; r < kRM; ++r) {
        qv[r] = sQ[(warp * kWM + r_lane + r * 4) * kD_pad + d];
      }
#pragma unroll
      for (int c = 0; c < kCN; ++c) {
        kv[c] = sK[(c_lane + c * 8) * kD_pad + d];
      }
#pragma unroll
      for (int r = 0; r < kRM; ++r) {
#pragma unroll
        for (int c = 0; c < kCN; ++c) {
          s_reg[r][c] = fmaf(qv[r], kv[c], s_reg[r][c]);
        }
      }
    }

    const bool full_tile =
        (MaskMode == 0) && (k0 + kBN <= Tk) &&
        (!is_causal || (k0 + kBN - 1 <= q0));
    const float* fm_head = (MaskMode == 2)
        ? (static_cast<const float*>(mask_ptr) + b * m_bs + hq * m_hs)
        : nullptr;
#pragma unroll
    for (int r = 0; r < kRM; ++r) {
      const int64_t qg = q0 + warp * kWM + r_lane + r * 4;
      const float* fm_row =
          (MaskMode == 2 && qg < Tq) ? (fm_head + qg * m_rs) : nullptr;
      float m_loc = -INFINITY;
#pragma unroll
      for (int c = 0; c < kCN; ++c) {
        const int64_t kg = k0 + c_lane + c * 8;
        float sc;
        if constexpr (MaskMode == 1) {
          if (((keep_bits >> (r * kCN + c)) & 1u) != 0u) {
            sc = s_reg[r][c] * scale;
            if constexpr (HasSoftcap) {
              sc = softcap * tanhf(sc / softcap);
            }
          } else {
            sc = -INFINITY;
          }
        } else if constexpr (MaskMode == 2) {
          if (qg < Tq && kg < Tk) {
            sc = s_reg[r][c] * scale;
            if constexpr (HasSoftcap) {
              sc = softcap * tanhf(sc / softcap);
            }
            sc += fm_row[kg * m_cs];
          } else {
            sc = -INFINITY;
          }
        } else {
          if (full_tile || (kg < Tk && (!is_causal || kg <= qg))) {
            sc = s_reg[r][c] * scale;
            if constexpr (HasSoftcap) {
              sc = softcap * tanhf(sc / softcap);
            }
          } else {
            sc = -INFINITY;
          }
        }
        s_reg[r][c] = sc;
        m_loc = max(m_loc, sc);
      }
      m_loc = max(m_loc, __shfl_xor_sync(kFullMask, m_loc, 4, 32));
      m_loc = max(m_loc, __shfl_xor_sync(kFullMask, m_loc, 2, 32));
      m_loc = max(m_loc, __shfl_xor_sync(kFullMask, m_loc, 1, 32));

      const float new_max = max(row_max[r], m_loc);
      const float alpha =
          isfinite(row_max[r]) ? expf(row_max[r] - new_max) : 0.f;
      float l_loc = 0.f;
#pragma unroll
      for (int c = 0; c < kCN; ++c) {
        const float sc = s_reg[r][c];
        const float p = isfinite(sc) ? expf(sc - new_max) : 0.f;
        s_reg[r][c] = p;
        l_loc += p;
      }
      l_loc += __shfl_xor_sync(kFullMask, l_loc, 4, 32);
      l_loc += __shfl_xor_sync(kFullMask, l_loc, 2, 32);
      l_loc += __shfl_xor_sync(kFullMask, l_loc, 1, 32);

      row_sum[r] = row_sum[r] * alpha + l_loc;
      row_max[r] = new_max;
#pragma unroll
      for (int cd = 0; cd < kCD; ++cd) {
        acc_O[r][cd] *= alpha;
      }
    }

    const int kk_lim =
        static_cast<int>(min(static_cast<int64_t>(kBN), Tk - k0));
#pragma unroll
    for (int c = 0; c < kCN; ++c) {
#pragma unroll
      for (int src = 0; src < 8; ++src) {
        const int kk = src + c * 8;
        if (kk >= kk_lim) break;
        float vv[kCD];
#pragma unroll
        for (int cd = 0; cd < kCD; ++cd) {
          vv[cd] = sV[kk * kD_pad + (c_lane + cd * 8)];
        }
        const int src_lane = (r_lane << 3) | src;
#pragma unroll
        for (int r = 0; r < kRM; ++r) {
          const float pv = __shfl_sync(kFullMask, s_reg[r][c], src_lane, 32);
#pragma unroll
          for (int cd = 0; cd < kCD; ++cd) {
            acc_O[r][cd] = fmaf(pv, vv[cd], acc_O[r][cd]);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < kRM; ++r) {
    const int64_t qg = q0 + warp * kWM + r_lane + r * 4;
    if (qg < Tq) {
      const float inv = row_sum[r] > 0.f ? (1.f / row_sum[r]) : 0.f;
      float* out_row = out_head + qg * D;
#pragma unroll
      for (int cd = 0; cd < kCD; ++cd) {
        const int d = c_lane + cd * 8;
        if (d < D) out_row[d] = acc_O[r][cd] * inv;
      }
      if (c_lane == 0 && lse_ptr != nullptr) {
        lse_ptr[bh * Tq + qg] =
            row_sum[r] > 0.f ? (row_max[r] + logf(row_sum[r])) : -INFINITY;
      }
    }
  }
}

template <int kWarps, int kBM, int kBN, int kMaxD, bool HasSoftcap,
          int MaskMode = 0>
void launch_sdpa_fp32_tiled_fwd(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
    float* lse_ptr, int64_t B, int64_t Hq, int64_t Hkv, int64_t Tq,
    int64_t Tk, int64_t D, float scale, float softcap, bool is_causal,
    const Fp32MaskDesc& mask, cudaStream_t stream) {
  const size_t smem_bytes =
      static_cast<size_t>(kBM + 2 * kBN) * (kMaxD + 1) * sizeof(float);
  dim3 grid(static_cast<unsigned>(B * Hq),
            static_cast<unsigned>((Tq + kBM - 1) / kBM));
  sdpa_fp32_tiled_fwd_kernel<kWarps, kBM, kBN, kMaxD, HasSoftcap, MaskMode>
      <<<grid, kWarps * 32, smem_bytes, stream>>>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
          out.data_ptr<float>(), lse_ptr, B, Hq, Hkv, Tq, Tk, D,
          q.stride(0), q.stride(1), q.stride(2),
          k.stride(0), k.stride(1), k.stride(2),
          v.stride(0), v.stride(1), v.stride(2),
          scale, softcap, is_causal,
          mask.ptr, mask.bs, mask.hs, mask.rs, mask.cs);
  TP_CUDA_CHECK(cudaGetLastError());
}

template <int MaskMode>
void dispatch_sdpa_fp32_tiled_fwd_nomaskcap(
    const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
    float* lse_ptr, int64_t B, int64_t Hq, int64_t Hkv, int64_t Tq,
    int64_t Tk, int64_t D, float s, bool is_causal,
    const Fp32MaskDesc& mask, cudaStream_t stream) {
#if !defined(USE_DCU)
  if (D <= 32) {
    launch_sdpa_fp32_tiled_fwd<2, 32, 32, 32, false, MaskMode>(
        q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, 0.f, is_causal,
        mask, stream);
  } else
#endif
  if (D <= 64) {
    launch_sdpa_fp32_tiled_fwd<4, 32, 32, 64, false, MaskMode>(
        q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, 0.f, is_causal,
        mask, stream);
  } else if (D <= 128) {
    launch_sdpa_fp32_tiled_fwd<4, 32, 16, 128, false, MaskMode>(
        q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, 0.f, is_causal,
        mask, stream);
  } else {
    launch_sdpa_fp32_tiled_fwd<4, 16, 8, 256, false, MaskMode>(
        q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, 0.f, is_causal,
        mask, stream);
  }
}

template <int MaskMode>
__global__ void sdpa_fwd_scores_softmax_reg_f32_vec4_kernel(
    float4* __restrict__ scores, float* __restrict__ lse_out,
    int64_t total_rows, int64_t bh0, int64_t Hq, int64_t group,
    int64_t q_mod, int64_t q_row_offset, int64_t stat_stride,
    int64_t Tk4, bool is_causal, const float* __restrict__ mask_ptr,
    int64_t m_bs, int64_t m_hs, int64_t m_rs) {
  constexpr int kMaxVec4 = 4;  // 4 * 32 * 4 = 512 floats
  constexpr unsigned kFullMask = 0xffffffffu;
  constexpr float kLog2e = 1.4426950408889634f;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int64_t row =
      (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (row >= total_rows) return;
  const int64_t bh = row / q_mod;
  const int64_t q_local = row - bh * q_mod;
  const int64_t q_row = q_local + q_row_offset;
  const int64_t stat_row =
      (stat_stride == q_mod) ? row : (bh * stat_stride + q_row);
  const float4* fm_row4 = nullptr;
  if constexpr (MaskMode == 2) {
    const int64_t M = group * stat_stride;
    const int64_t row_full = bh * stat_stride + q_row;
    const int64_t bh_kv = row_full / M;
    const int64_t rem = row_full - bh_kv * M;
    const int64_t g = rem / stat_stride;
    const int64_t q_loc = rem - g * stat_stride;
    const int64_t bhq = (bh0 + bh_kv) * group + g;
    const int64_t b = bhq / Hq;
    const int64_t hq = bhq - b * Hq;
    fm_row4 = reinterpret_cast<const float4*>(
        mask_ptr + b * m_bs + hq * m_hs + q_loc * m_rs);
  }
  float4* s_row4 = scores + row * Tk4;
  float4 vals[kMaxVec4];
  float m_loc = -INFINITY;
  bool saw_nan = false;
  int n_vals = 0;
  for (int64_t k4 = lane; k4 < Tk4; k4 += 32) {
    const int64_t key0 = k4 << 2;
    float4 v;
    if constexpr (MaskMode == 2) {
      const float4 s = s_row4[k4];
      const float4 fm = fm_row4[k4];
      v.x = s.x + fm.x;
      v.y = s.y + fm.y;
      v.z = s.z + fm.z;
      v.w = s.w + fm.w;
    } else if (!is_causal || key0 + 3 <= q_row) {
      v = s_row4[k4];
    } else if (key0 > q_row) {
      v = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    } else {
      const float4 s = s_row4[k4];
      v.x = (key0 + 0 <= q_row) ? s.x : -INFINITY;
      v.y = (key0 + 1 <= q_row) ? s.y : -INFINITY;
      v.z = (key0 + 2 <= q_row) ? s.z : -INFINITY;
      v.w = -INFINITY;
    }
    vals[n_vals++] = v;
    saw_nan = saw_nan || (v.x != v.x) || (v.y != v.y) || (v.z != v.z) || (v.w != v.w);
    m_loc = fmaxf(m_loc, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
  }
  if (__any_sync(kFullMask, saw_nan)) {
    m_loc = NAN;
  } else {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      m_loc = fmaxf(m_loc, __shfl_xor_sync(kFullMask, m_loc, off, 32));
    }
  }
  if (m_loc == -INFINITY) {
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int i = 0; i < n_vals; ++i) {
      s_row4[lane + static_cast<int64_t>(i) * 32] = z;
    }
    if (lane == 0 && lse_out != nullptr) {
      lse_out[stat_row] = -INFINITY;
    }
    return;
  }
  const bool finite_max = isfinite(m_loc);
  const float max_log2 = m_loc * kLog2e;
  float l_loc = 0.f;
  auto exp_step = [&](float sc) {
    return finite_max
               ? ((sc == -INFINITY) ? 0.f : exp2f(fmaf(sc, kLog2e, -max_log2)))
               : expf(sc - m_loc);
  };
  for (int i = 0; i < n_vals; ++i) {
    float4 p;
    p.x = exp_step(vals[i].x);
    p.y = exp_step(vals[i].y);
    p.z = exp_step(vals[i].z);
    p.w = exp_step(vals[i].w);
    vals[i] = p;
    l_loc += (p.x + p.y) + (p.z + p.w);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_loc += __shfl_xor_sync(kFullMask, l_loc, off, 32);
  }
  const float inv_sum = 1.f / l_loc;
  for (int i = 0; i < n_vals; ++i) {
    float4 p = vals[i];
    p.x *= inv_sum;
    p.y *= inv_sum;
    p.z *= inv_sum;
    p.w *= inv_sum;
    s_row4[lane + static_cast<int64_t>(i) * 32] = p;
  }
  if (lane == 0 && lse_out != nullptr) {
    lse_out[stat_row] = m_loc + logf(l_loc);
  }
}

template <int MaskMode>
__device__ inline float sdpa_f32_nan_max(float a, float b) {
  return (a != a) ? a : ((b != b) ? b : (a > b ? a : b));
}

template <int MaskMode>
__global__ void sdpa_fwd_scores_softmax_reg_f32_kernel(
    float* __restrict__ scores, float* __restrict__ lse_out,
    int64_t total_rows, int64_t bh0, int64_t Hq, int64_t group, int64_t Tq,
    int64_t Tk, bool is_causal, const float* __restrict__ mask_ptr,
    int64_t m_bs, int64_t m_hs, int64_t m_rs, int64_t m_cs) {
  constexpr int kMaxPerLane = 16;  // covers Tk <= 512
  constexpr unsigned kFullMask = 0xffffffffu;
  constexpr float kLog2e = 1.4426950408889634f;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int64_t row =
      (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (row >= total_rows) return;
  const int64_t M = group * Tq;
  const int64_t bh = row / M;
  const int64_t rem = row - bh * M;
  const int64_t g = rem / Tq;
  const int64_t q_loc = rem - g * Tq;
  const float* fm_row = nullptr;
  if constexpr (MaskMode == 2) {
    const int64_t bhq = (bh0 + bh) * group + g;
    const int64_t b = bhq / Hq;
    const int64_t hq = bhq - b * Hq;
    fm_row = mask_ptr + b * m_bs + hq * m_hs + q_loc * m_rs;
  }
  float* s_row = scores + row * Tk;
  float vals[kMaxPerLane];
  float m_loc = -INFINITY;
  int n_vals = 0;
  for (int64_t k = lane; k < Tk; k += 32) {
    float v;
    if constexpr (MaskMode == 2) {
      v = s_row[k] + fm_row[k * m_cs];
    } else {
      v = (!is_causal || k <= q_loc) ? s_row[k] : -INFINITY;
    }
    vals[n_vals++] = v;
    m_loc = sdpa_f32_nan_max<MaskMode>(m_loc, v);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float other = __shfl_xor_sync(kFullMask, m_loc, off, 32);
    m_loc = sdpa_f32_nan_max<MaskMode>(m_loc, other);
  }
  if (m_loc == -INFINITY) {
    for (int i = 0; i < n_vals; ++i) {
      s_row[lane + static_cast<int64_t>(i) * 32] = 0.f;
    }
    if (lane == 0 && lse_out != nullptr) {
      lse_out[row] = -INFINITY;
    }
    return;
  }
  const bool finite_max = isfinite(m_loc);
  float l_loc = 0.f;
  for (int i = 0; i < n_vals; ++i) {
    const float sc = vals[i];
    const float p = finite_max
                        ? ((sc == -INFINITY) ? 0.f : exp2f((sc - m_loc) * kLog2e))
                        : expf(sc - m_loc);
    vals[i] = p;
    l_loc += p;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_loc += __shfl_xor_sync(kFullMask, l_loc, off, 32);
  }
  const float inv_sum = 1.f / l_loc;
  for (int i = 0; i < n_vals; ++i) {
    s_row[lane + static_cast<int64_t>(i) * 32] = vals[i] * inv_sum;
  }
  if (lane == 0 && lse_out != nullptr) {
    lse_out[row] = m_loc + logf(l_loc);
  }
}

template <int MaskMode>
__global__ void sdpa_fwd_scores_softmax_f32_kernel(
    float* __restrict__ scores, float* __restrict__ lse_out,
    int64_t total_rows, int64_t bh0, int64_t Hq, int64_t group, int64_t Tq,
    int64_t Tk, bool is_causal, const float* __restrict__ mask_ptr,
    int64_t m_bs, int64_t m_hs, int64_t m_rs, int64_t m_cs) {
  constexpr unsigned kFullMask = 0xffffffffu;
  constexpr float kLog2e = 1.4426950408889634f;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int64_t row =
      (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  if (row >= total_rows) return;
  const int64_t M = group * Tq;
  const int64_t bh = row / M;
  const int64_t rem = row - bh * M;
  const int64_t g = rem / Tq;
  const int64_t q_loc = rem - g * Tq;
  const float* fm_row = nullptr;
  if constexpr (MaskMode == 2) {
    const int64_t bhq = (bh0 + bh) * group + g;
    const int64_t b = bhq / Hq;
    const int64_t hq = bhq - b * Hq;
    fm_row = mask_ptr + b * m_bs + hq * m_hs + q_loc * m_rs;
  }
  float* s_row = scores + row * Tk;
  float m_loc = -INFINITY;
  for (int64_t k = lane; k < Tk; k += 32) {
    float v;
    if constexpr (MaskMode == 2) {
      v = s_row[k] + fm_row[k * m_cs];
    } else {
      v = (!is_causal || k <= q_loc) ? s_row[k] : -INFINITY;
    }
    m_loc = sdpa_f32_nan_max<MaskMode>(m_loc, v);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float other = __shfl_xor_sync(kFullMask, m_loc, off, 32);
    m_loc = sdpa_f32_nan_max<MaskMode>(m_loc, other);
  }
  if (m_loc == -INFINITY) {
    for (int64_t k = lane; k < Tk; k += 32) {
      s_row[k] = 0.f;
    }
    if (lane == 0 && lse_out != nullptr) {
      lse_out[row] = -INFINITY;
    }
    return;
  }
  const bool finite_max = isfinite(m_loc);
  float l_loc = 0.f;
  for (int64_t k = lane; k < Tk; k += 32) {
    float v;
    if constexpr (MaskMode == 2) {
      v = s_row[k] + fm_row[k * m_cs];
    } else {
      v = (!is_causal || k <= q_loc) ? s_row[k] : -INFINITY;
    }
    const float p = finite_max
                        ? ((v == -INFINITY) ? 0.f : exp2f((v - m_loc) * kLog2e))
                        : expf(v - m_loc);
    s_row[k] = p;
    l_loc += p;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    l_loc += __shfl_xor_sync(kFullMask, l_loc, off, 32);
  }
  const float inv_sum = 1.f / l_loc;
  for (int64_t k = lane; k < Tk; k += 32) {
    s_row[k] *= inv_sum;
  }
  if (lane == 0 && lse_out != nullptr) {
    lse_out[row] = m_loc + logf(l_loc);
  }
}

bool try_sdpa_fp32_gemm_forward_cuda(
    const Tensor& q_in, const Tensor& k_in, const Tensor& v_in,
    Tensor& out, float* lse_ptr, int64_t B, int64_t Hq, int64_t Hkv,
    int64_t Tq, int64_t Tk, int64_t D, float scale, bool is_causal,
    const Fp32MaskDesc& mask, cudaStream_t stream) {
  if (mask.mode != 0 && mask.mode != 2) return false;
  if (D < 64 || D > 256 || Tq < 128 || Tk < 128) return false;
  // Keep FP32 mask-free D=64/128 on the native Flash path; route non-Flash
  // head dims (e.g. 80, 96) and additive float-masked attention to SGEMM.
  if (mask.mode == 0 && (D == 64 || D == 128)) return false;
  const int64_t group = Hq / Hkv;
  const int64_t bhkv = B * Hkv;
  const int64_t M = group * Tq;
  constexpr int64_t kMaxFwdScoreElems = 32LL * 1024 * 1024;  // 128 MiB
  if (bhkv <= 0 || M <= 0 || Tk <= 0) return false;
  if (M > kMaxFwdScoreElems / Tk) return false;
  if (B * Hq * Tq > kMaxFwdScoreElems / Tk) return false;
  const int64_t chunk_bh =
      std::max<int64_t>(1, std::min<int64_t>(bhkv, kMaxFwdScoreElems / (M * Tk)));

  Tensor q_c = q_in.is_contiguous() ? q_in : q_in.contiguous();
  Tensor k_c = k_in.is_contiguous() ? k_in : k_in.contiguous();
  Tensor v_c = v_in.is_contiguous() ? v_in : v_in.contiguous();
  Tensor q_cat = q_c.reshape({bhkv, M, D});
  Tensor k_cat = k_c.reshape({bhkv, Tk, D});
  Tensor v_cat = v_c.reshape({bhkv, Tk, D});
  Tensor out_cat = out.reshape({bhkv, M, D});
  Tensor scores_buf =
      Tensor::empty({chunk_bh * M * Tk}, DType::Float32, q_in.device());

  const long long md = static_cast<long long>(M) * D;
  const long long tkd = static_cast<long long>(Tk) * D;
  const long long mtk = static_cast<long long>(M) * Tk;
  constexpr int kWarpsPerBlock = 4;
  constexpr int kThreads = kWarpsPerBlock * 32;
  const float* mask_ptr =
      (mask.mode == 2) ? static_cast<const float*>(mask.ptr) : nullptr;
  const bool aligned_m_v4 =
      (mask.mode == 2) && (Tk & 3) == 0 && mask.cs == 1 &&
      (mask.rs & 3) == 0 && (mask.hs & 3) == 0 && (mask.bs & 3) == 0 &&
      ((reinterpret_cast<uintptr_t>(mask_ptr) & 15) == 0);
  const bool split_causal_2 =
      mask.mode == 0 && is_causal && group == 1 && (Tq == Tk) &&
      (Tq >= 256 && Tq <= 512) && ((Tq % 8) == 0) && ((D & 3) == 0);

  for (int64_t bh0 = 0; bh0 < bhkv; bh0 += chunk_bh) {
    const int64_t ch = std::min<int64_t>(chunk_bh, bhkv - bh0);
    const bool full = (ch == bhkv && bh0 == 0);
    Tensor q_ch = full ? q_cat : q_cat.slice(0, bh0, bh0 + ch);
    Tensor k_ch = full ? k_cat : k_cat.slice(0, bh0, bh0 + ch);
    Tensor v_ch = full ? v_cat : v_cat.slice(0, bh0, bh0 + ch);
    Tensor o_ch = full ? out_cat : out_cat.slice(0, bh0, bh0 + ch);
    float* lse_ch = lse_ptr ? (lse_ptr + bh0 * M) : nullptr;
    if (split_causal_2) {
      const int64_t q_len_half = Tq >> 1;
      const long long tqd = md;
      for (int half = 0; half < 2; ++half) {
        const int64_t q0 = half * q_len_half;
        const int64_t k_len = (half == 0) ? q_len_half : Tk;
        const long long mtk_h = static_cast<long long>(q_len_half) * k_len;
        Tensor q_use = q_ch.slice(1, q0, q0 + q_len_half);
        Tensor k_use = (k_len == Tk) ? k_ch : k_ch.slice(1, 0, k_len);
        Tensor v_use = (k_len == Tk) ? v_ch : v_ch.slice(1, 0, k_len);
        Tensor o_use = o_ch.slice(1, q0, q0 + q_len_half);
        Tensor scores =
            scores_buf.slice(0, 0, ch * q_len_half * k_len)
                .reshape({ch, q_len_half, k_len});
        gemm_strided_batched_3d_window(q_use, k_use, scores, ch, q_len_half,
                                       k_len, D, tqd, tkd, mtk_h, D, D,
                                       /*transpose_a=*/false,
                                       /*transpose_b=*/true, scale, 0.0);
        const int64_t total_rows = ch * q_len_half;
        const unsigned blocks = static_cast<unsigned>(
            (total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        if (k_len <= 512 && (k_len & 3) == 0) {
          sdpa_fwd_scores_softmax_reg_f32_vec4_kernel<0><<<blocks, kThreads, 0, stream>>>(
              reinterpret_cast<float4*>(scores.data_ptr<float>()), lse_ch,
              total_rows, bh0, Hq, 1, q_len_half, q0, Tq, k_len >> 2, true,
              nullptr, 0, 0, 0);
        } else {
          // Offset q_row_offset through lse_ch/total_rows fallback for non-512
          // split halves.
          sdpa_fwd_scores_softmax_f32_kernel<0><<<blocks, kThreads, 0, stream>>>(
              scores.data_ptr<float>(), lse_ch ? (lse_ch + q0) : nullptr,
              total_rows, bh0, Hq, 1, q_len_half, k_len, true, nullptr, 0, 0, 0, 0);
        }
        TP_CUDA_CHECK(cudaGetLastError());
        gemm_strided_batched_3d_window(scores, v_use, o_use, ch, q_len_half, D,
                                       k_len, mtk_h, tkd, tqd, k_len, D,
                                       /*transpose_a=*/false,
                                       /*transpose_b=*/false, 1.0, 0.0);
      }
      continue;
    }
    Tensor scores =
        scores_buf.slice(0, 0, ch * M * Tk).reshape({ch, M, Tk});
    gemm_strided_batched_3d_op(q_ch, k_ch, scores, ch, M, Tk, D, md, tkd,
                               /*transpose_b=*/true, scale, 0.0);
    const int64_t total_rows = ch * M;
    const unsigned blocks = static_cast<unsigned>(
        (total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    if (mask.mode == 2) {
      if (Tk <= 512 && aligned_m_v4) {
        sdpa_fwd_scores_softmax_reg_f32_vec4_kernel<2><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<float4*>(scores.data_ptr<float>()), lse_ch,
            total_rows, bh0, Hq, group, Tq, 0, Tq, Tk >> 2, false,
            mask_ptr, mask.bs, mask.hs, mask.rs);
      } else if (Tk <= 512) {
        sdpa_fwd_scores_softmax_reg_f32_kernel<2><<<blocks, kThreads, 0, stream>>>(
            scores.data_ptr<float>(), lse_ch, total_rows, bh0, Hq, group, Tq,
            Tk, false, mask_ptr, mask.bs, mask.hs, mask.rs, mask.cs);
      } else {
        sdpa_fwd_scores_softmax_f32_kernel<2><<<blocks, kThreads, 0, stream>>>(
            scores.data_ptr<float>(), lse_ch, total_rows, bh0, Hq, group, Tq,
            Tk, false, mask_ptr, mask.bs, mask.hs, mask.rs, mask.cs);
      }
    } else {
      if (Tk <= 512 && (Tk & 3) == 0) {
        sdpa_fwd_scores_softmax_reg_f32_vec4_kernel<0><<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<float4*>(scores.data_ptr<float>()), lse_ch,
            total_rows, bh0, Hq, group, Tq, 0, Tq, Tk >> 2, is_causal,
            nullptr, 0, 0, 0);
      } else if (Tk <= 512) {
        sdpa_fwd_scores_softmax_reg_f32_kernel<0><<<blocks, kThreads, 0, stream>>>(
            scores.data_ptr<float>(), lse_ch, total_rows, bh0, Hq, group, Tq,
            Tk, is_causal, nullptr, 0, 0, 0, 0);
      } else {
        sdpa_fwd_scores_softmax_f32_kernel<0><<<blocks, kThreads, 0, stream>>>(
            scores.data_ptr<float>(), lse_ch, total_rows, bh0, Hq, group, Tq,
            Tk, is_causal, nullptr, 0, 0, 0, 0);
      }
    }
    TP_CUDA_CHECK(cudaGetLastError());
    gemm_strided_batched_3d(scores, v_ch, o_ch, ch, M, D, Tk, mtk, tkd,
                            1.0, 0.0);
  }
  return true;
}

std::tuple<Tensor, Tensor> sdpa_fp32_tiled_forward_cuda(
    const Tensor& query, const Tensor& key, const Tensor& value,
    bool is_causal, std::optional<double> scale, bool enable_gqa,
    std::optional<double> softcap, bool compute_lse,
    const Fp32MaskDesc& mask = Fp32MaskDesc{}) {
  auto feature_contiguous = [](const Tensor& t) {
    return t.stride(3) == 1 ? t : t.contiguous();
  };
  const Tensor q = feature_contiguous(query);
  const Tensor k = feature_contiguous(key);
  const Tensor v = feature_contiguous(value);
  const int64_t B = q.size(0), Hq = q.size(1), Tq = q.size(2), D = q.size(3);
  const int64_t Hkv = enable_gqa ? k.size(1) : Hq;
  const int64_t Tk = k.size(2);
  Tensor out = Tensor::empty({B, Hq, Tq, D}, DType::Float32, q.device());
  Tensor lse = compute_lse
      ? Tensor::empty({B, Hq, Tq}, DType::Float32, q.device())
      : Tensor::empty({0}, DType::Float32, q.device());
  if (B == 0 || Hq == 0 || Tq == 0 || D == 0) {
    return {out, lse};
  }
  const float s = static_cast<float>(
      scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(D)));
  const bool has_softcap = composite::softcap_active(softcap);
  const float cap = has_softcap ? static_cast<float>(*softcap) : 0.f;
  float* lse_ptr = compute_lse ? lse.data_ptr<float>() : nullptr;
  cudaStream_t stream = getCurrentCUDAStream().stream();

  if (!has_softcap &&
      try_sdpa_fp32_gemm_forward_cuda(q, k, v, out, lse_ptr, B, Hq, Hkv, Tq,
                                      Tk, D, s, is_causal, mask, stream)) {
    return {out, lse};
  }

  if (has_softcap) {
#if !defined(USE_DCU)
    if (D <= 32) {
      launch_sdpa_fp32_tiled_fwd<2, 32, 32, 32, true, 0>(
          q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, cap, is_causal,
          mask, stream);
    } else
#endif
    if (D <= 64) {
      launch_sdpa_fp32_tiled_fwd<4, 32, 32, 64, true, 0>(
          q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, cap, is_causal,
          mask, stream);
    } else if (D <= 128) {
      launch_sdpa_fp32_tiled_fwd<4, 32, 16, 128, true, 0>(
          q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, cap, is_causal,
          mask, stream);
    } else {
      launch_sdpa_fp32_tiled_fwd<4, 16, 8, 256, true, 0>(
          q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, cap, is_causal,
          mask, stream);
    }
  } else if (mask.mode == 1) {
    dispatch_sdpa_fp32_tiled_fwd_nomaskcap<1>(
        q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, false, mask, stream);
  } else if (mask.mode == 2) {
    dispatch_sdpa_fp32_tiled_fwd_nomaskcap<2>(
        q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, false, mask, stream);
  } else {
    dispatch_sdpa_fp32_tiled_fwd_nomaskcap<0>(
        q, k, v, out, lse_ptr, B, Hq, Hkv, Tq, Tk, D, s, is_causal, mask,
        stream);
  }
  return {out, lse};
}

__global__ void sdpa_fp32_bwd_delta_strided_kernel(
    const float* __restrict__ do_ptr, const float* __restrict__ o_ptr,
    float* __restrict__ delta_ptr, int64_t B, int64_t Hq, int64_t Tq,
    int64_t D, int64_t do_bs, int64_t do_hs, int64_t do_rs, int64_t o_bs,
    int64_t o_hs, int64_t o_rs) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) +
                    (threadIdx.x >> 5);
  const int64_t total_rows = B * Hq * Tq;
  if (r >= total_rows) return;
  const int lane = threadIdx.x & 31;
  const int64_t bh = r / Tq;
  const int64_t qg = r - bh * Tq;
  const int64_t b = bh / Hq;
  const int64_t hq = bh - b * Hq;
  const float* do_row = do_ptr + b * do_bs + hq * do_hs + qg * do_rs;
  const float* o_row = o_ptr + b * o_bs + hq * o_hs + qg * o_rs;
  float acc = 0.f;
  for (int64_t d = lane; d < D; d += 32) {
    acc = fmaf(do_row[d], o_row[d], acc);
  }
  acc = subwarp32ReduceSum(acc);
  if (lane == 0) delta_ptr[r] = acc;
}

template <int kBM, int kBN, int kMaxD, bool HasSoftcap, int MaskMode = 0>
__global__ __launch_bounds__(256) void sdpa_fp32_tiled_bwd_kernel(
    const float* __restrict__ q_ptr, const float* __restrict__ k_ptr,
    const float* __restrict__ v_ptr, const float* __restrict__ do_ptr,
    const float* __restrict__ lse_ptr, const float* __restrict__ delta_ptr,
    float* __restrict__ dq_ptr, float* __restrict__ dk_ptr,
    float* __restrict__ dv_ptr, int64_t Hq, int64_t Hkv, int64_t Tq,
    int64_t Tk, int64_t D, int64_t q_bs, int64_t q_hs, int64_t q_rs,
    int64_t k_bs, int64_t k_hs, int64_t k_rs, int64_t v_bs, int64_t v_hs,
    int64_t v_rs, int64_t do_bs, int64_t do_hs, int64_t do_rs, float scale,
    float softcap, bool is_causal, const void* __restrict__ mask_ptr,
    int64_t m_bs, int64_t m_hs, int64_t m_rs, int64_t m_cs) {
  static_assert(kBM % 16 == 0 && kBN % 16 == 0 && kMaxD % 16 == 0,
                "Tile dimensions must be multiples of 16");
  constexpr int kTM = kBM / 16;
  constexpr int kTN = kBN / 16;
  constexpr int kTD = kMaxD / 16;
  constexpr int kD_pad = kMaxD + 1;
  constexpr int kBN_pad = kBN + 1;
  static_assert(kTM * kTN <= 32, "Backward mask bitmask must fit in uint32_t");

  extern __shared__ float smem[];
  float* sK = smem;
  float* sV = sK + kBN * kD_pad;
  float* sQ = sV + kBN * kD_pad;
  float* sDO = sQ + kBM * kD_pad;
  float* sP = sDO + kBM * kD_pad;
  float* sLse = sP + kBM * kBN_pad;
  float* sDelta = sLse + kBM;

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 4;
  const int tx = tid & 15;

  const int64_t b = static_cast<int64_t>(blockIdx.z);
  const int64_t hq = static_cast<int64_t>(blockIdx.y);
  const int64_t group = Hq / Hkv;
  const int64_t hkv = hq / group;
  const int64_t k0 = static_cast<int64_t>(blockIdx.x) * kBN;

  const float* q_base = q_ptr + b * q_bs + hq * q_hs;
  const float* k_base = k_ptr + b * k_bs + hkv * k_hs;
  const float* v_base = v_ptr + b * v_bs + hkv * v_hs;
  const float* do_base = do_ptr + b * do_bs + hq * do_hs;
  const float* lse_base = lse_ptr + (b * Hq + hq) * Tq;
  const float* delta_base = delta_ptr + (b * Hq + hq) * Tq;
  float* dq_base = dq_ptr + (b * Hq + hq) * Tq * D;
  float* dk_base = dk_ptr + (b * Hkv + hkv) * Tk * D;
  float* dv_base = dv_ptr + (b * Hkv + hkv) * Tk * D;

  for (int idx = tid; idx < kBN * kMaxD; idx += 256) {
    const int n = idx / kMaxD;
    const int d = idx - n * kMaxD;
    const int64_t kg = k0 + n;
    const bool valid = (kg < Tk) && (d < D);
    sK[n * kD_pad + d] = valid ? k_base[kg * k_rs + d] : 0.f;
    sV[n * kD_pad + d] = valid ? v_base[kg * v_rs + d] : 0.f;
  }
  __syncthreads();

  float acc_dK[kTN][kTD];
  float acc_dV[kTN][kTD];
#pragma unroll
  for (int r = 0; r < kTN; ++r) {
#pragma unroll
    for (int c = 0; c < kTD; ++c) {
      acc_dK[r][c] = 0.f;
      acc_dV[r][c] = 0.f;
    }
  }

  const int64_t q_start = (MaskMode == 0 && is_causal) ? (k0 / kBM) * kBM : 0;
#pragma unroll 1
  for (int64_t q0 = q_start; q0 < Tq; q0 += kBM) {
    uint32_t keep_bits = 0u;
    if constexpr (MaskMode == 1) {
      const bool* m_head =
          static_cast<const bool*>(mask_ptr) + b * m_bs + hq * m_hs;
#pragma unroll
      for (int r = 0; r < kTM; ++r) {
        const int64_t qg = q0 + ty + r * 16;
        if (qg < Tq) {
          const bool* m_row = m_head + qg * m_rs;
#pragma unroll
          for (int c = 0; c < kTN; ++c) {
            const int64_t kg = k0 + tx + c * 16;
            if (kg < Tk && m_row[kg * m_cs]) {
              keep_bits |= (1u << (r * kTN + c));
            }
          }
        }
      }
      if (!__syncthreads_or(keep_bits != 0u)) continue;
    }

    for (int idx = tid; idx < kBM * kMaxD; idx += 256) {
      const int m = idx / kMaxD;
      const int d = idx - m * kMaxD;
      const int64_t qg = q0 + m;
      const bool valid = (qg < Tq) && (d < D);
      sQ[m * kD_pad + d] = valid ? q_base[qg * q_rs + d] : 0.f;
      sDO[m * kD_pad + d] = valid ? do_base[qg * do_rs + d] : 0.f;
    }
    if (tid < kBM) {
      const int64_t qg = q0 + tid;
      sLse[tid] = (qg < Tq) ? lse_base[qg] : 0.f;
      sDelta[tid] = (qg < Tq) ? delta_base[qg] : 0.f;
    }
    __syncthreads();

    // 1. S = Q @ K^T * scale, P = exp(S - lse) (zero on masked/padded cells).
    float cap_deriv[HasSoftcap ? kTM : 1][HasSoftcap ? kTN : 1];
    (void)cap_deriv;
    const int d_lim = static_cast<int>(D);
    const int m_lim = (q0 + kBM <= Tq) ? kBM : static_cast<int>(Tq - q0);
    const int n_lim = (k0 + kBN <= Tk) ? kBN : static_cast<int>(Tk - k0);
    const bool full_tile = (MaskMode == 0) && (q0 + kBM <= Tq) &&
                           (k0 + kBN <= Tk) &&
                           (!is_causal || (k0 + kBN - 1 <= q0));
    const float* fm_head = (MaskMode == 2)
        ? (static_cast<const float*>(mask_ptr) + b * m_bs + hq * m_hs)
        : nullptr;
    {
      float p_reg[kTM][kTN];
#pragma unroll
      for (int r = 0; r < kTM; ++r)
#pragma unroll
        for (int c = 0; c < kTN; ++c) p_reg[r][c] = 0.f;

#pragma unroll 1
      for (int d = 0; d < d_lim; ++d) {
        float qv[kTM];
        float kv[kTN];
#pragma unroll
        for (int r = 0; r < kTM; ++r) qv[r] = sQ[(ty + r * 16) * kD_pad + d];
#pragma unroll
        for (int c = 0; c < kTN; ++c) kv[c] = sK[(tx + c * 16) * kD_pad + d];
#pragma unroll
        for (int r = 0; r < kTM; ++r)
#pragma unroll
          for (int c = 0; c < kTN; ++c)
            p_reg[r][c] = fmaf(qv[r], kv[c], p_reg[r][c]);
      }

#pragma unroll
      for (int r = 0; r < kTM; ++r) {
        const int m = ty + r * 16;
        const int64_t qg = q0 + m;
        const float lse_m = sLse[m];
        const float* fm_row =
            (MaskMode == 2 && qg < Tq) ? (fm_head + qg * m_rs) : nullptr;
#pragma unroll
        for (int c = 0; c < kTN; ++c) {
          const int n = tx + c * 16;
          const int64_t kg = k0 + n;
          float p = 0.f;
          float cd = 1.f;
          if constexpr (MaskMode == 1) {
            if (((keep_bits >> (r * kTN + c)) & 1u) != 0u) {
              float sc = p_reg[r][c] * scale;
              if constexpr (HasSoftcap) {
                const float th = tanhf(sc / softcap);
                sc = softcap * th;
                cd = 1.f - th * th;
              }
              p = (isfinite(sc) && isfinite(lse_m)) ? expf(sc - lse_m) : 0.f;
            }
          } else if constexpr (MaskMode == 2) {
            if (qg < Tq && kg < Tk) {
              float sc = p_reg[r][c] * scale;
              if constexpr (HasSoftcap) {
                const float th = tanhf(sc / softcap);
                sc = softcap * th;
                cd = 1.f - th * th;
              }
              sc += fm_row[kg * m_cs];
              p = (isfinite(sc) && isfinite(lse_m)) ? expf(sc - lse_m) : 0.f;
            }
          } else {
            if (full_tile || (qg < Tq && kg < Tk && (!is_causal || kg <= qg))) {
              float sc = p_reg[r][c] * scale;
              if constexpr (HasSoftcap) {
                const float th = tanhf(sc / softcap);
                sc = softcap * th;
                cd = 1.f - th * th;
              }
              p = isfinite(lse_m) ? expf(sc - lse_m) : 0.f;
            }
          }
          if constexpr (HasSoftcap) cap_deriv[r][c] = cd;
          sP[m * kBN_pad + n] = p;
        }
      }
    }
    __syncthreads();

    // 2. dV += P^T @ dO.
#pragma unroll 1
    for (int m = 0; m < m_lim; ++m) {
      float pv[kTN];
      float dov[kTD];
#pragma unroll
      for (int r = 0; r < kTN; ++r) pv[r] = sP[m * kBN_pad + (ty + r * 16)];
#pragma unroll
      for (int c = 0; c < kTD; ++c) dov[c] = sDO[m * kD_pad + (tx + c * 16)];
#pragma unroll
      for (int r = 0; r < kTN; ++r)
#pragma unroll
        for (int c = 0; c < kTD; ++c)
          acc_dV[r][c] = fmaf(pv[r], dov[c], acc_dV[r][c]);
    }

    // 3. dP = dO @ V^T, dS = P * (dP - delta) * scale (* cap_deriv).
    float dp_reg[kTM][kTN];
#pragma unroll
    for (int r = 0; r < kTM; ++r)
#pragma unroll
      for (int c = 0; c < kTN; ++c) dp_reg[r][c] = 0.f;

    for (int d = 0; d < d_lim; ++d) {
      float dov[kTM];
      float vv[kTN];
#pragma unroll
      for (int r = 0; r < kTM; ++r) dov[r] = sDO[(ty + r * 16) * kD_pad + d];
#pragma unroll
      for (int c = 0; c < kTN; ++c) vv[c] = sV[(tx + c * 16) * kD_pad + d];
#pragma unroll
      for (int r = 0; r < kTM; ++r)
#pragma unroll
        for (int c = 0; c < kTN; ++c)
          dp_reg[r][c] = fmaf(dov[r], vv[c], dp_reg[r][c]);
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < kTM; ++r) {
      const int m = ty + r * 16;
      const float delta_m = sDelta[m];
#pragma unroll
      for (int c = 0; c < kTN; ++c) {
        const int n = tx + c * 16;
        const float p = sP[m * kBN_pad + n];
        float ds = (p == 0.f) ? 0.f : (p * (dp_reg[r][c] - delta_m) * scale);
        if constexpr (HasSoftcap) ds *= cap_deriv[r][c];
        sP[m * kBN_pad + n] = ds;
      }
    }
    __syncthreads();

    // 4. dK += dS^T @ Q.
    for (int m = 0; m < m_lim; ++m) {
      float dsv[kTN];
      float qv[kTD];
#pragma unroll
      for (int r = 0; r < kTN; ++r) dsv[r] = sP[m * kBN_pad + (ty + r * 16)];
#pragma unroll
      for (int c = 0; c < kTD; ++c) qv[c] = sQ[m * kD_pad + (tx + c * 16)];
#pragma unroll
      for (int r = 0; r < kTN; ++r)
#pragma unroll
        for (int c = 0; c < kTD; ++c)
          acc_dK[r][c] = fmaf(dsv[r], qv[c], acc_dK[r][c]);
    }

    // 5. dQ += dS @ K.
    float dq_reg[kTM][kTD];
#pragma unroll
    for (int r = 0; r < kTM; ++r)
#pragma unroll
      for (int c = 0; c < kTD; ++c) dq_reg[r][c] = 0.f;

    for (int n = 0; n < n_lim; ++n) {
      float dsv[kTM];
      float kv[kTD];
#pragma unroll
      for (int r = 0; r < kTM; ++r) dsv[r] = sP[(ty + r * 16) * kBN_pad + n];
#pragma unroll
      for (int c = 0; c < kTD; ++c) kv[c] = sK[n * kD_pad + (tx + c * 16)];
#pragma unroll
      for (int r = 0; r < kTM; ++r)
#pragma unroll
        for (int c = 0; c < kTD; ++c)
          dq_reg[r][c] = fmaf(dsv[r], kv[c], dq_reg[r][c]);
    }

    const bool plain_dq_store =
        (gridDim.x == 1) ||
        (MaskMode == 0 && is_causal && k0 == 0 && q0 + kBM <= kBN);
#pragma unroll
    for (int r = 0; r < kTM; ++r) {
      const int64_t qg = q0 + ty + r * 16;
      if (qg < Tq) {
#pragma unroll
        for (int c = 0; c < kTD; ++c) {
          const int d = tx + c * 16;
          if (d < D) {
            if (plain_dq_store) {
              dq_base[qg * D + d] = dq_reg[r][c];
            } else {
              atomicAdd(&dq_base[qg * D + d], dq_reg[r][c]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < kTN; ++r) {
    const int64_t kg = k0 + ty + r * 16;
    if (kg < Tk) {
#pragma unroll
      for (int c = 0; c < kTD; ++c) {
        const int d = tx + c * 16;
        if (d < D) {
          if (group == 1) {
            dk_base[kg * D + d] = acc_dK[r][c];
            dv_base[kg * D + d] = acc_dV[r][c];
          } else {
            atomicAdd(&dk_base[kg * D + d], acc_dK[r][c]);
            atomicAdd(&dv_base[kg * D + d], acc_dV[r][c]);
          }
        }
      }
    }
  }
}

template <int kBM, int kBN, int kMaxD, bool HasSoftcap, int MaskMode = 0>
void launch_sdpa_fp32_tiled_bwd(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& go,
    const Tensor& lse, const Tensor& delta, Tensor& dQ, Tensor& dK, Tensor& dV,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Tq, int64_t Tk, int64_t D,
    float scale, float softcap, bool is_causal, const Fp32MaskDesc& mask,
    cudaStream_t stream) {
  const size_t smem_bytes =
      (static_cast<size_t>(2 * kBN + 2 * kBM) * (kMaxD + 1) +
       static_cast<size_t>(kBM) * (kBN + 1) +
       static_cast<size_t>(2 * kBM)) *
      sizeof(float);
  if (smem_bytes > 48 * 1024) {
    TP_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(
            &sdpa_fp32_tiled_bwd_kernel<kBM, kBN, kMaxD, HasSoftcap, MaskMode>),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  }
  dim3 grid(static_cast<unsigned>((Tk + kBN - 1) / kBN),
            static_cast<unsigned>(Hq), static_cast<unsigned>(B));
  sdpa_fp32_tiled_bwd_kernel<kBM, kBN, kMaxD, HasSoftcap, MaskMode>
      <<<grid, 256, smem_bytes, stream>>>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
          go.data_ptr<float>(), lse.data_ptr<float>(), delta.data_ptr<float>(),
          dQ.data_ptr<float>(), dK.data_ptr<float>(), dV.data_ptr<float>(),
          Hq, Hkv, Tq, Tk, D, q.stride(0), q.stride(1), q.stride(2),
          k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1),
          v.stride(2), go.stride(0), go.stride(1), go.stride(2), scale,
          softcap, is_causal, mask.ptr, mask.bs, mask.hs, mask.rs, mask.cs);
  TP_CUDA_CHECK(cudaGetLastError());
}

#if !defined(USE_DCU)
template <int MaskMode>
void dispatch_sdpa_fp32_tiled_bwd_nomaskcap(
    const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& go,
    const Tensor& lse, const Tensor& delta, Tensor& dQ, Tensor& dK, Tensor& dV,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Tq, int64_t Tk, int64_t D,
    float s, bool is_causal, int max_smem, const Fp32MaskDesc& mask,
    cudaStream_t stream) {
  if (D <= 32) {
    launch_sdpa_fp32_tiled_bwd<32, 64, 32, false, MaskMode>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, 0.f,
        is_causal, mask, stream);
  } else if (D <= 64) {
    if (max_smem >= 84 * 1024) {
      launch_sdpa_fp32_tiled_bwd<64, 64, 64, false, MaskMode>(
          q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, 0.f,
          is_causal, mask, stream);
    } else {
      launch_sdpa_fp32_tiled_bwd<32, 32, 64, false, MaskMode>(
          q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, 0.f,
          is_causal, mask, stream);
    }
  } else if (D <= 128) {
    launch_sdpa_fp32_tiled_bwd<32, 32, 128, false, MaskMode>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, 0.f,
        is_causal, mask, stream);
  } else {
    launch_sdpa_fp32_tiled_bwd<16, 16, 256, false, MaskMode>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, 0.f,
        is_causal, mask, stream);
  }
}
#endif

// Fused score-to-probability and score-gradient pass for grouped FP32 GEMM
// backward, where each batch entry folds G query heads into M = G * Tq rows.
__global__ void sdpa_bwd_gqa_scores_from_lse_kernel(
    float* __restrict__ scores_to_probs, float* __restrict__ dprob_to_dscore,
    const float* __restrict__ lse, const float* __restrict__ delta,
    int64_t total_rows, int64_t q_mod, int64_t q_row_offset, int64_t stat_stride,
    int64_t Tk, float scale, bool is_causal) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = total_rows * Tk;
  if (idx >= total) return;
  const int64_t row = idx / Tk;
  const int64_t key = idx - row * Tk;
  const int64_t q_local = row % q_mod;
  if (is_causal && key > (q_local + q_row_offset)) {
    scores_to_probs[idx] = 0.f;
    dprob_to_dscore[idx] = 0.f;
    return;
  }
  const int64_t stat_row =
      (stat_stride == q_mod) ? row : ((row / q_mod) * stat_stride + q_local + q_row_offset);
  const float lse_r = lse[stat_row];
  const float p = (lse_r != -INFINITY) ? expf(scores_to_probs[idx] - lse_r) : 0.f;
  scores_to_probs[idx] = p;
  dprob_to_dscore[idx] = (lse_r == -INFINITY) ? 0.f : (p * (dprob_to_dscore[idx] - delta[stat_row]) * scale);
}

__global__ void sdpa_bwd_gqa_scores_from_lse_vec4_kernel(
    float4* __restrict__ scores_to_probs, float4* __restrict__ dprob_to_dscore,
    const float* __restrict__ lse, const float* __restrict__ delta,
    int64_t total_rows, int64_t q_mod, int64_t q_row_offset, int64_t stat_stride,
    int64_t Tk4, float scale, bool is_causal) {
  constexpr float kLog2e = 1.4426950408889634f;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = total_rows * Tk4;
  if (idx >= total4) return;
  const int64_t row = idx / Tk4;
  const int64_t key0 = (idx - row * Tk4) * 4;
  const int64_t q_local = is_causal || (stat_stride != q_mod) ? (row % q_mod) : 0;
  const int64_t q_row = is_causal ? (q_local + q_row_offset) : 0;
  if (is_causal && key0 > q_row) {
    scores_to_probs[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    dprob_to_dscore[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }
  const int64_t stat_row =
      (stat_stride == q_mod) ? row : ((row / q_mod) * stat_stride + q_local + q_row_offset);
  const float lse_r = lse[stat_row];
  if (lse_r == -INFINITY) {
    scores_to_probs[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    dprob_to_dscore[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }
  const float lse_log2 = lse_r * kLog2e;
  const float d_r = delta[stat_row];
  const float4 s = scores_to_probs[idx];
  const float4 dp = dprob_to_dscore[idx];
  float4 p, ds;
  if (!is_causal || key0 + 3 <= q_row) {
    p.x = exp2f(fmaf(s.x, kLog2e, -lse_log2));
    p.y = exp2f(fmaf(s.y, kLog2e, -lse_log2));
    p.z = exp2f(fmaf(s.z, kLog2e, -lse_log2));
    p.w = exp2f(fmaf(s.w, kLog2e, -lse_log2));
    ds.x = p.x * (dp.x - d_r) * scale;
    ds.y = p.y * (dp.y - d_r) * scale;
    ds.z = p.z * (dp.z - d_r) * scale;
    ds.w = p.w * (dp.w - d_r) * scale;
  } else {
    p.x = (key0 + 0 <= q_row) ? exp2f(fmaf(s.x, kLog2e, -lse_log2)) : 0.f;
    p.y = (key0 + 1 <= q_row) ? exp2f(fmaf(s.y, kLog2e, -lse_log2)) : 0.f;
    p.z = (key0 + 2 <= q_row) ? exp2f(fmaf(s.z, kLog2e, -lse_log2)) : 0.f;
    p.w = 0.f;
    ds.x = (key0 + 0 <= q_row) ? p.x * (dp.x - d_r) * scale : 0.f;
    ds.y = (key0 + 1 <= q_row) ? p.y * (dp.y - d_r) * scale : 0.f;
    ds.z = (key0 + 2 <= q_row) ? p.z * (dp.z - d_r) * scale : 0.f;
    ds.w = 0.f;
  }
  scores_to_probs[idx] = p;
  dprob_to_dscore[idx] = ds;
}

__global__ void gqa_pack_q_go_lse_delta_f32_vec4_kernel(
    const float4* __restrict__ q_src, const float4* __restrict__ go_src,
    const float* __restrict__ lse_src, const float* __restrict__ delta_src,
    float4* __restrict__ q_dst, float4* __restrict__ go_dst,
    float* __restrict__ lse_dst, float* __restrict__ delta_dst,
    int64_t ch_g, int64_t Tq, int64_t q0, int64_t q_len, int64_t D4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t row_elems = q_len * D4;
  const int64_t total = ch_g * row_elems;
  if (idx >= total) return;
  const int64_t bg = idx / row_elems;
  const int64_t rem = idx - bg * row_elems;
  const int64_t q_local = rem / D4;
  const int64_t d4 = rem - q_local * D4;
  const int64_t src_row = bg * Tq + (q0 + q_local);
  const int64_t src_idx = src_row * D4 + d4;
  q_dst[idx] = q_src[src_idx];
  go_dst[idx] = go_src[src_idx];
  if (d4 == 0) {
    const int64_t dst_row = bg * q_len + q_local;
    lse_dst[dst_row] = lse_src[src_row];
    delta_dst[dst_row] = delta_src[src_row];
  }
}

__global__ void gqa_unpack_dq_f32_vec4_kernel(
    const float4* __restrict__ dq_src, float4* __restrict__ dq_dst,
    int64_t ch_g, int64_t Tq, int64_t q0, int64_t q_len, int64_t D4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t row_elems = q_len * D4;
  const int64_t total = ch_g * row_elems;
  if (idx >= total) return;
  const int64_t bg = idx / row_elems;
  const int64_t rem = idx - bg * row_elems;
  const int64_t q_local = rem / D4;
  const int64_t d4 = rem - q_local * D4;
  dq_dst[(bg * Tq + (q0 + q_local)) * D4 + d4] = dq_src[idx];
}

__global__ void gqa_fold_dk_dv_f32_vec4_kernel(
    const float4* __restrict__ dk_in, const float4* __restrict__ dv_in,
    float4* __restrict__ dk_out, float4* __restrict__ dv_out,
    int64_t ch, int64_t group, int64_t in_k_len, int64_t out_k_len,
    int64_t acc_k_end, int64_t D4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t in_stride_bh = in_k_len * D4;
  const int64_t out_stride_bh = out_k_len * D4;
  const int64_t total = ch * in_stride_bh;
  if (idx >= total) return;
  const int64_t bh = idx / in_stride_bh;
  const int64_t rem = idx - bh * in_stride_bh;
  const int64_t base = bh * group * in_stride_bh + rem;
  const int64_t out_idx = bh * out_stride_bh + rem;
  float4 sk = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 sv = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int64_t g = 0; g < group; ++g) {
    const float4 k = dk_in[base + g * in_stride_bh];
    const float4 v = dv_in[base + g * in_stride_bh];
    sk.x += k.x; sk.y += k.y; sk.z += k.z; sk.w += k.w;
    sv.x += v.x; sv.y += v.y; sv.z += v.z; sv.w += v.w;
  }
  if ((rem / D4) < acc_k_end) {
    const float4 pk = dk_out[out_idx];
    const float4 pv = dv_out[out_idx];
    sk.x += pk.x; sk.y += pk.y; sk.z += pk.z; sk.w += pk.w;
    sv.x += pv.x; sv.y += pv.y; sv.z += pv.z; sv.w += pv.w;
  }
  dk_out[out_idx] = sk;
  dv_out[out_idx] = sv;
}

__global__ void sdpa_bwd_scores_from_lse_fmask_kernel(
    float* __restrict__ scores_to_probs, float* __restrict__ dprob_to_dscore,
    const float* __restrict__ lse, const float* __restrict__ delta,
    int64_t total_rows, int64_t bh0, int64_t Hq, int64_t group, int64_t Tq,
    int64_t Tk, float scale, const float* __restrict__ mask_ptr,
    int64_t m_bs, int64_t m_hs, int64_t m_rs, int64_t m_cs) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = total_rows * Tk;
  if (idx >= total) return;
  const int64_t row = idx / Tk;
  const int64_t key = idx - row * Tk;
  const int64_t M = group * Tq;
  const int64_t bh = row / M;
  const int64_t rem = row - bh * M;
  const int64_t g = rem / Tq;
  const int64_t q_loc = rem - g * Tq;
  const int64_t bhq = (bh0 + bh) * group + g;
  const int64_t b = bhq / Hq;
  const int64_t hq = bhq - b * Hq;
  const float sc =
      scores_to_probs[idx] +
      mask_ptr[b * m_bs + hq * m_hs + q_loc * m_rs + key * m_cs];
  const float lse_r = lse[row];
  const bool zero = (lse_r == -INFINITY) || (isfinite(lse_r) && sc == -INFINITY);
  const float p = zero ? 0.f : expf(sc - lse_r);
  scores_to_probs[idx] = p;
  dprob_to_dscore[idx] = zero ? 0.f : (p * (dprob_to_dscore[idx] - delta[row]) * scale);
}

__global__ void sdpa_bwd_scores_from_lse_fmask_vec4_kernel(
    float4* __restrict__ scores_to_probs, float4* __restrict__ dprob_to_dscore,
    const float* __restrict__ lse, const float* __restrict__ delta,
    int64_t total_rows, int64_t bh0, int64_t Hq, int64_t group, int64_t Tq,
    int64_t Tk4, float scale, const float* __restrict__ mask_ptr,
    int64_t m_bs, int64_t m_hs, int64_t m_rs) {
  constexpr float kLog2e = 1.4426950408889634f;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = total_rows * Tk4;
  if (idx >= total4) return;
  const int64_t row = idx / Tk4;
  const int64_t k4 = idx - row * Tk4;
  const float lse_r = lse[row];
  if (lse_r == -INFINITY) {
    scores_to_probs[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    dprob_to_dscore[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }
  const int64_t M = group * Tq;
  const int64_t bh = row / M;
  const int64_t rem = row - bh * M;
  const int64_t g = rem / Tq;
  const int64_t q_loc = rem - g * Tq;
  const int64_t bhq = (bh0 + bh) * group + g;
  const int64_t b = bhq / Hq;
  const int64_t hq = bhq - b * Hq;
  const float4 fm = *reinterpret_cast<const float4*>(
      mask_ptr + b * m_bs + hq * m_hs + q_loc * m_rs + (k4 << 2));
  const float4 s = scores_to_probs[idx];
  const float4 dp = dprob_to_dscore[idx];
  const float d_r = delta[row];
  const float lse_log2 = lse_r * kLog2e;
  const bool finite_lse = isfinite(lse_r);
  float4 p, ds;
  auto step = [&](float sv, float mv, float dpv, float& pv, float& dsv) {
    const float sc = sv + mv;
    if (finite_lse && sc == -INFINITY) {
      pv = 0.f;
      dsv = 0.f;
    } else {
      pv = finite_lse ? exp2f(fmaf(sc, kLog2e, -lse_log2)) : expf(sc - lse_r);
      dsv = pv * (dpv - d_r) * scale;
    }
  };
  step(s.x, fm.x, dp.x, p.x, ds.x);
  step(s.y, fm.y, dp.y, p.y, ds.y);
  step(s.z, fm.z, dp.z, p.z, ds.z);
  step(s.w, fm.w, dp.w, p.w, ds.w);
  scores_to_probs[idx] = p;
  dprob_to_dscore[idx] = ds;
}

// Exact-FP32 cuBLAS strided-batched backward folding GQA group G into M=G*Tq
// per KV head for S/dP/dQ, while keeping dV/dK batched across ch*G (K=Tq)
// followed by a fast float4 fold so cuBLAS picks 128x128 kernels instead of
// tall-skinny align1 split-K kernels.  For long square causal attention, a
// 2-half query-tile split skips the masked upper-right quarter of all GEMMs
// and score traffic.  Score buffers stay <= 512 MiB via bhkv chunking, plus
// temporary dk_tmp/dv_tmp when split_gqa_dkdv and compact half buffers when
// splitting grouped causal queries.
std::optional<std::tuple<Tensor, Tensor, Tensor>> try_sdpa_fp32_gemm_backward_cuda(
    const Tensor& q_in, const Tensor& k_in, const Tensor& v_in,
    const Tensor& o_in, const Tensor& go_in, const Tensor& lse_in,
    int64_t B, int64_t Hq, int64_t Hkv, int64_t Tq, int64_t Tk, int64_t D,
    double scale, bool is_causal, const Fp32MaskDesc& mask,
    cudaStream_t stream) {
  const int64_t group = Hq / Hkv;
  const int64_t bhkv = B * Hkv;
  const int64_t M = group * Tq;
  constexpr int64_t kMaxScoreElemsPerBuf = 64LL * 1024 * 1024;  // 256 MiB/buf
  if (M <= 0 || Tk <= 0 || D <= 0 || bhkv <= 0) return std::nullopt;
  if (M > kMaxScoreElemsPerBuf / Tk) return std::nullopt;
  const int64_t chunk_bh =
      std::max<int64_t>(1, std::min<int64_t>(bhkv, kMaxScoreElemsPerBuf / (M * Tk)));

  Tensor delta_in = Tensor::empty({B, Hq, Tq}, DType::Float32, q_in.device());
  const int64_t total_delta_rows = B * Hq * Tq;
  constexpr int kDeltaWarpsFast = 4;
  sdpa_fp32_bwd_delta_strided_kernel<<<
      static_cast<unsigned>((total_delta_rows + kDeltaWarpsFast - 1) /
                            kDeltaWarpsFast),
      kDeltaWarpsFast * 32, 0, stream>>>(
      go_in.data_ptr<float>(), o_in.data_ptr<float>(),
      delta_in.data_ptr<float>(), B, Hq, Tq, D, go_in.stride(0),
      go_in.stride(1), go_in.stride(2), o_in.stride(0), o_in.stride(1),
      o_in.stride(2));
  TP_CUDA_CHECK(cudaGetLastError());

  Tensor q_c = q_in.is_contiguous() ? q_in : q_in.contiguous();
  Tensor k_c = k_in.is_contiguous() ? k_in : k_in.contiguous();
  Tensor v_c = v_in.is_contiguous() ? v_in : v_in.contiguous();
  Tensor go_c = go_in.is_contiguous() ? go_in : go_in.contiguous();
  Tensor lse_c = lse_in.is_contiguous() ? lse_in : lse_in.contiguous();
  Tensor delta_c = delta_in.is_contiguous() ? delta_in : delta_in.contiguous();

  Tensor q_cat = q_c.reshape({bhkv, M, D});
  Tensor k_cat = k_c.reshape({bhkv, Tk, D});
  Tensor v_cat = v_c.reshape({bhkv, Tk, D});
  Tensor go_cat = go_c.reshape({bhkv, M, D});
  Tensor lse_cat = lse_c.reshape({bhkv, M});
  Tensor delta_cat = delta_c.reshape({bhkv, M});

  Tensor dQ = Tensor::empty({B, Hq, Tq, D}, DType::Float32, q_in.device());
  Tensor dK = Tensor::empty({B, Hkv, Tk, D}, DType::Float32, q_in.device());
  Tensor dV = Tensor::empty({B, Hkv, Tk, D}, DType::Float32, q_in.device());
  Tensor dq_cat = dQ.reshape({bhkv, M, D});
  Tensor dk_cat = dK.reshape({bhkv, Tk, D});
  Tensor dv_cat = dV.reshape({bhkv, Tk, D});

  const bool split_causal_2 =
      mask.mode == 0 && is_causal && (Tq == Tk) && (Tq >= 512) &&
      ((Tq % 8) == 0) && ((D & 3) == 0);
  const int64_t q_len_half = split_causal_2 ? (Tq >> 1) : Tq;
  const int64_t m_half = group * q_len_half;
  const bool split_gqa_dkdv = (group > 1 && q_len_half >= 64 && (D & 3) == 0);
  const bool pack_gqa_half = split_causal_2 && (group > 1);

  Tensor probs_buf = Tensor::empty({chunk_bh * M * Tk}, DType::Float32, q_in.device());
  Tensor dprob_buf = Tensor::empty({chunk_bh * M * Tk}, DType::Float32, q_in.device());
  Tensor dk_tmp_buf, dv_tmp_buf;
  if (split_gqa_dkdv) {
    dk_tmp_buf = Tensor::empty({chunk_bh * group * Tk * D}, DType::Float32, q_in.device());
    dv_tmp_buf = Tensor::empty({chunk_bh * group * Tk * D}, DType::Float32, q_in.device());
  }
  Tensor q_half_buf, go_half_buf, dq_half_buf, lse_half_buf, delta_half_buf;
  if (pack_gqa_half) {
    q_half_buf = Tensor::empty({chunk_bh * m_half * D}, DType::Float32, q_in.device());
    go_half_buf = Tensor::empty({chunk_bh * m_half * D}, DType::Float32, q_in.device());
    dq_half_buf = Tensor::empty({chunk_bh * m_half * D}, DType::Float32, q_in.device());
    lse_half_buf = Tensor::empty({chunk_bh * m_half}, DType::Float32, q_in.device());
    delta_half_buf = Tensor::empty({chunk_bh * m_half}, DType::Float32, q_in.device());
  }

  const long long md = static_cast<long long>(M) * D;
  const long long tqd = static_cast<long long>(Tq) * D;
  const long long tkd = static_cast<long long>(Tk) * D;
  const long long mtk = static_cast<long long>(M) * Tk;
  const long long tqtk = static_cast<long long>(Tq) * Tk;
  const float scale_f = static_cast<float>(scale);
  constexpr int kThreads = 256;
  const int64_t d4 = D >> 2;

  for (int64_t bh0 = 0; bh0 < bhkv; bh0 += chunk_bh) {
    const int64_t ch = std::min<int64_t>(chunk_bh, bhkv - bh0);
    const bool full = (ch == bhkv && bh0 == 0);
    Tensor q_ch = full ? q_cat : q_cat.slice(0, bh0, bh0 + ch);
    Tensor k_ch = full ? k_cat : k_cat.slice(0, bh0, bh0 + ch);
    Tensor v_ch = full ? v_cat : v_cat.slice(0, bh0, bh0 + ch);
    Tensor go_ch = full ? go_cat : go_cat.slice(0, bh0, bh0 + ch);
    Tensor dq_ch = full ? dq_cat : dq_cat.slice(0, bh0, bh0 + ch);
    Tensor dk_ch = full ? dk_cat : dk_cat.slice(0, bh0, bh0 + ch);
    Tensor dv_ch = full ? dv_cat : dv_cat.slice(0, bh0, bh0 + ch);
    Tensor lse_ch = full ? lse_cat : lse_cat.slice(0, bh0, bh0 + ch);
    Tensor delta_ch = full ? delta_cat : delta_cat.slice(0, bh0, bh0 + ch);

    if (split_causal_2) {
      const int64_t ch_g = ch * group;
      for (int half = 0; half < 2; ++half) {
        const int64_t q0 = half * q_len_half;
        const int64_t k_len = (half == 0) ? q_len_half : Tk;
        const int64_t acc_k_end = (half == 0) ? 0 : q_len_half;
        const long long mtk_h = static_cast<long long>(m_half) * k_len;

        Tensor k_use = (k_len == Tk) ? k_ch : k_ch.slice(1, 0, k_len);
        Tensor v_use = (k_len == Tk) ? v_ch : v_ch.slice(1, 0, k_len);
        Tensor probs = probs_buf.slice(0, 0, ch * m_half * k_len)
                           .reshape({ch, m_half, k_len});
        Tensor dprob = dprob_buf.slice(0, 0, ch * m_half * k_len)
                           .reshape({ch, m_half, k_len});

        Tensor q_use, go_use, dq_use, lse_use, delta_use;
        int64_t stat_stride = q_len_half;
        long long q_stride_b = static_cast<long long>(m_half) * D;
        if (pack_gqa_half) {
          q_use = q_half_buf.slice(0, 0, ch * m_half * D)
                      .reshape({ch, m_half, D});
          go_use = go_half_buf.slice(0, 0, ch * m_half * D)
                       .reshape({ch, m_half, D});
          dq_use = dq_half_buf.slice(0, 0, ch * m_half * D)
                       .reshape({ch, m_half, D});
          lse_use = lse_half_buf.slice(0, 0, ch * m_half);
          delta_use = delta_half_buf.slice(0, 0, ch * m_half);
          const int64_t pack_total = ch_g * q_len_half * d4;
          gqa_pack_q_go_lse_delta_f32_vec4_kernel<<<
              static_cast<unsigned>((pack_total + kThreads - 1) / kThreads),
              kThreads, 0, stream>>>(
              reinterpret_cast<const float4*>(q_ch.data_ptr<float>()),
              reinterpret_cast<const float4*>(go_ch.data_ptr<float>()),
              lse_ch.data_ptr<float>(), delta_ch.data_ptr<float>(),
              reinterpret_cast<float4*>(q_use.data_ptr<float>()),
              reinterpret_cast<float4*>(go_use.data_ptr<float>()),
              lse_use.data_ptr<float>(), delta_use.data_ptr<float>(),
              ch_g, Tq, q0, q_len_half, d4);
          TP_CUDA_CHECK(cudaGetLastError());
        } else {
          q_use = q_ch.slice(1, q0, q0 + q_len_half);
          go_use = go_ch.slice(1, q0, q0 + q_len_half);
          dq_use = dq_ch.slice(1, q0, q0 + q_len_half);
          lse_use = lse_ch;
          delta_use = delta_ch;
          stat_stride = Tq;
          q_stride_b = tqd;
        }

        gemm_strided_batched_3d_window(q_use, k_use, probs, ch, m_half, k_len,
                                       D, q_stride_b, tkd, mtk_h, D, D,
                                       /*transpose_a=*/false,
                                       /*transpose_b=*/true, scale, 0.0);
        gemm_strided_batched_3d_window(go_use, v_use, dprob, ch, m_half, k_len,
                                       D, q_stride_b, tkd, mtk_h, D, D,
                                       /*transpose_a=*/false,
                                       /*transpose_b=*/true, 1.0, 0.0);

        const int64_t total_rows = ch * m_half;
        const int64_t k_len4 = k_len >> 2;
        const int64_t total4 = total_rows * k_len4;
        sdpa_bwd_gqa_scores_from_lse_vec4_kernel<<<
            static_cast<unsigned>((total4 + kThreads - 1) / kThreads), kThreads,
            0, stream>>>(
            reinterpret_cast<float4*>(probs.data_ptr<float>()),
            reinterpret_cast<float4*>(dprob.data_ptr<float>()),
            lse_use.data_ptr<float>(), delta_use.data_ptr<float>(),
            total_rows, q_len_half, q0, stat_stride, k_len4, scale_f, true);
        TP_CUDA_CHECK(cudaGetLastError());

        gemm_strided_batched_3d_window(dprob, k_use, dq_use, ch, m_half, D,
                                       k_len, mtk_h, tkd, q_stride_b, k_len, D,
                                       /*transpose_a=*/false,
                                       /*transpose_b=*/false, 1.0, 0.0);
        if (pack_gqa_half) {
          const int64_t unpack_total = ch_g * q_len_half * d4;
          gqa_unpack_dq_f32_vec4_kernel<<<
              static_cast<unsigned>((unpack_total + kThreads - 1) / kThreads),
              kThreads, 0, stream>>>(
              reinterpret_cast<const float4*>(dq_use.data_ptr<float>()),
              reinterpret_cast<float4*>(dq_ch.data_ptr<float>()),
              ch_g, Tq, q0, q_len_half, d4);
          TP_CUDA_CHECK(cudaGetLastError());
          Tensor probs_g = probs.reshape({ch_g, q_len_half, k_len});
          Tensor dprob_g = dprob.reshape({ch_g, q_len_half, k_len});
          Tensor go_g = go_use.reshape({ch_g, q_len_half, D});
          Tensor q_g = q_use.reshape({ch_g, q_len_half, D});
          Tensor dk_tmp = dk_tmp_buf.slice(0, 0, ch_g * k_len * D)
                              .reshape({ch_g, k_len, D});
          Tensor dv_tmp = dv_tmp_buf.slice(0, 0, ch_g * k_len * D)
                              .reshape({ch_g, k_len, D});
          const long long q_klen = static_cast<long long>(q_len_half) * k_len;
          const long long q_d = static_cast<long long>(q_len_half) * D;
          gemm_strided_batched_3d_ops(probs_g, go_g, dv_tmp, ch_g, k_len, D,
                                      q_len_half, q_klen, q_d,
                                      /*transpose_a=*/true,
                                      /*transpose_b=*/false, 1.0, 0.0);
          gemm_strided_batched_3d_ops(dprob_g, q_g, dk_tmp, ch_g, k_len, D,
                                      q_len_half, q_klen, q_d,
                                      /*transpose_a=*/true,
                                      /*transpose_b=*/false, 1.0, 0.0);
          const int64_t fold_total = ch * k_len * d4;
          gqa_fold_dk_dv_f32_vec4_kernel<<<
              static_cast<unsigned>((fold_total + kThreads - 1) / kThreads),
              kThreads, 0, stream>>>(
              reinterpret_cast<const float4*>(dk_tmp.data_ptr<float>()),
              reinterpret_cast<const float4*>(dv_tmp.data_ptr<float>()),
              reinterpret_cast<float4*>(dk_ch.data_ptr<float>()),
              reinterpret_cast<float4*>(dv_ch.data_ptr<float>()),
              ch, group, k_len, Tk, acc_k_end, d4);
          TP_CUDA_CHECK(cudaGetLastError());
        } else {
          if (half == 0) {
            Tensor dv_lo = dv_ch.slice(1, 0, q_len_half);
            Tensor dk_lo = dk_ch.slice(1, 0, q_len_half);
            gemm_strided_batched_3d_window(probs, go_use, dv_lo, ch, q_len_half,
                                           D, q_len_half, mtk_h, tqd, tkd,
                                           q_len_half, D, /*transpose_a=*/true,
                                           /*transpose_b=*/false, 1.0, 0.0);
            gemm_strided_batched_3d_window(dprob, q_use, dk_lo, ch, q_len_half,
                                           D, q_len_half, mtk_h, tqd, tkd,
                                           q_len_half, D, /*transpose_a=*/true,
                                           /*transpose_b=*/false, 1.0, 0.0);
          } else {
            Tensor dv_lo = dv_ch.slice(1, 0, q_len_half);
            Tensor dv_hi = dv_ch.slice(1, q_len_half, Tk);
            Tensor dk_lo = dk_ch.slice(1, 0, q_len_half);
            Tensor dk_hi = dk_ch.slice(1, q_len_half, Tk);
            Tensor probs_hi = probs.slice(2, q_len_half, Tk);
            Tensor dprob_hi = dprob.slice(2, q_len_half, Tk);
            gemm_strided_batched_3d_window(probs, go_use, dv_lo, ch, q_len_half,
                                           D, q_len_half, mtk_h, tqd, tkd, Tk,
                                           D, /*transpose_a=*/true,
                                           /*transpose_b=*/false, 1.0, 1.0);
            gemm_strided_batched_3d_window(probs_hi, go_use, dv_hi, ch,
                                           Tk - q_len_half, D, q_len_half,
                                           mtk_h, tqd, tkd, Tk, D,
                                           /*transpose_a=*/true,
                                           /*transpose_b=*/false, 1.0, 0.0);
            gemm_strided_batched_3d_window(dprob, q_use, dk_lo, ch, q_len_half,
                                           D, q_len_half, mtk_h, tqd, tkd, Tk,
                                           D, /*transpose_a=*/true,
                                           /*transpose_b=*/false, 1.0, 1.0);
            gemm_strided_batched_3d_window(dprob_hi, q_use, dk_hi, ch,
                                           Tk - q_len_half, D, q_len_half,
                                           mtk_h, tqd, tkd, Tk, D,
                                           /*transpose_a=*/true,
                                           /*transpose_b=*/false, 1.0, 0.0);
          }
        }
      }
      continue;
    }

    Tensor probs = probs_buf.slice(0, 0, ch * M * Tk).reshape({ch, M, Tk});
    Tensor dprob = dprob_buf.slice(0, 0, ch * M * Tk).reshape({ch, M, Tk});

    gemm_strided_batched_3d_op(q_ch, k_ch, probs, ch, M, Tk, D, md, tkd,
                               /*transpose_b=*/true, scale, 0.0);
    gemm_strided_batched_3d_op(go_ch, v_ch, dprob, ch, M, Tk, D, md, tkd,
                               /*transpose_b=*/true, 1.0, 0.0);

    const int64_t total_rows = ch * M;
    if (mask.mode == 2) {
      const float* mask_ptr = static_cast<const float*>(mask.ptr);
      const bool aligned_m =
          (Tk & 3) == 0 && mask.cs == 1 && (mask.rs & 3) == 0 &&
          (mask.hs & 3) == 0 && (mask.bs & 3) == 0 &&
          ((reinterpret_cast<uintptr_t>(mask_ptr) & 15) == 0);
      if (aligned_m) {
        const int64_t tk4 = Tk >> 2;
        const int64_t total4 = total_rows * tk4;
        sdpa_bwd_scores_from_lse_fmask_vec4_kernel<<<
            static_cast<unsigned>((total4 + kThreads - 1) / kThreads), kThreads,
            0, stream>>>(
            reinterpret_cast<float4*>(probs.data_ptr<float>()),
            reinterpret_cast<float4*>(dprob.data_ptr<float>()),
            lse_ch.data_ptr<float>(), delta_ch.data_ptr<float>(),
            total_rows, bh0, Hq, group, Tq, tk4, scale_f, mask_ptr,
            mask.bs, mask.hs, mask.rs);
      } else {
        const int64_t total = total_rows * Tk;
        sdpa_bwd_scores_from_lse_fmask_kernel<<<
            static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads,
            0, stream>>>(
            probs.data_ptr<float>(), dprob.data_ptr<float>(),
            lse_ch.data_ptr<float>(), delta_ch.data_ptr<float>(),
            total_rows, bh0, Hq, group, Tq, Tk, scale_f, mask_ptr,
            mask.bs, mask.hs, mask.rs, mask.cs);
      }
    } else if ((Tk & 3) == 0) {
      const int64_t tk4 = Tk >> 2;
      const int64_t total4 = total_rows * tk4;
      sdpa_bwd_gqa_scores_from_lse_vec4_kernel<<<
          static_cast<unsigned>((total4 + kThreads - 1) / kThreads), kThreads, 0,
          stream>>>(reinterpret_cast<float4*>(probs.data_ptr<float>()),
                    reinterpret_cast<float4*>(dprob.data_ptr<float>()),
                    lse_ch.data_ptr<float>(), delta_ch.data_ptr<float>(),
                    total_rows, Tq, 0, Tq, tk4, scale_f, is_causal);
    } else {
      const int64_t total = total_rows * Tk;
      sdpa_bwd_gqa_scores_from_lse_kernel<<<
          static_cast<unsigned>((total + kThreads - 1) / kThreads), kThreads, 0,
          stream>>>(probs.data_ptr<float>(), dprob.data_ptr<float>(),
                    lse_ch.data_ptr<float>(), delta_ch.data_ptr<float>(),
                    total_rows, Tq, 0, Tq, Tk, scale_f, is_causal);
    }
    TP_CUDA_CHECK(cudaGetLastError());

    gemm_strided_batched_3d(dprob, k_ch, dq_ch, ch, M, D, Tk, mtk, tkd,
                            1.0, 0.0);
    if (split_gqa_dkdv) {
      const int64_t ch_g = ch * group;
      Tensor probs_g = probs.reshape({ch_g, Tq, Tk});
      Tensor dprob_g = dprob.reshape({ch_g, Tq, Tk});
      Tensor go_g = go_ch.reshape({ch_g, Tq, D});
      Tensor q_g = q_ch.reshape({ch_g, Tq, D});
      Tensor dk_tmp = dk_tmp_buf.slice(0, 0, ch_g * Tk * D)
                          .reshape({ch_g, Tk, D});
      Tensor dv_tmp = dv_tmp_buf.slice(0, 0, ch_g * Tk * D)
                          .reshape({ch_g, Tk, D});
      gemm_strided_batched_3d_ops(probs_g, go_g, dv_tmp, ch_g, Tk, D, Tq, tqtk,
                                  tqd, /*transpose_a=*/true,
                                  /*transpose_b=*/false, 1.0, 0.0);
      gemm_strided_batched_3d_ops(dprob_g, q_g, dk_tmp, ch_g, Tk, D, Tq, tqtk,
                                  tqd, /*transpose_a=*/true,
                                  /*transpose_b=*/false, 1.0, 0.0);
      const int64_t fold_total = ch * Tk * d4;
      gqa_fold_dk_dv_f32_vec4_kernel<<<
          static_cast<unsigned>((fold_total + kThreads - 1) / kThreads),
          kThreads, 0, stream>>>(
          reinterpret_cast<const float4*>(dk_tmp.data_ptr<float>()),
          reinterpret_cast<const float4*>(dv_tmp.data_ptr<float>()),
          reinterpret_cast<float4*>(dk_ch.data_ptr<float>()),
          reinterpret_cast<float4*>(dv_ch.data_ptr<float>()),
          ch, group, Tk, Tk, 0, d4);
      TP_CUDA_CHECK(cudaGetLastError());
    } else {
      gemm_strided_batched_3d_ops(probs, go_ch, dv_ch, ch, Tk, D, M, mtk, md,
                                  /*transpose_a=*/true, /*transpose_b=*/false,
                                  1.0, 0.0);
      gemm_strided_batched_3d_ops(dprob, q_ch, dk_ch, ch, Tk, D, M, mtk, md,
                                  /*transpose_a=*/true, /*transpose_b=*/false,
                                  1.0, 0.0);
    }
  }
  return std::make_tuple(std::move(dQ), std::move(dK), std::move(dV));
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> sdpa_fp32_tiled_backward_cuda(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& output, const Tensor& logsumexp,
    bool is_causal, double scale, double softcap,
    const Fp32MaskDesc& mask = Fp32MaskDesc{}) {
  const int64_t B = query.size(0), Hq = query.size(1), Tq = query.size(2),
                D = query.size(3);
  const int64_t Hkv = key.size(1), Tk = key.size(2);
  if (B == 0 || Hq == 0 || Hkv == 0 || Tq == 0 || Tk == 0 || D == 0) {
    return std::make_tuple(
        Tensor::zeros({B, Hq, Tq, D}, DType::Float32, query.device()),
        Tensor::zeros({B, Hkv, Tk, D}, DType::Float32, query.device()),
        Tensor::zeros({B, Hkv, Tk, D}, DType::Float32, query.device()));
  }
  if (D > 256 || B > 65535 || Hq > 65535 || Hq % Hkv != 0) {
    return std::nullopt;
  }
  const bool has_softcap = softcap > 0.0;
  if (has_softcap && mask.mode != 0) return std::nullopt;
  const int64_t group = Hq / Hkv;
  if (!has_softcap && mask.mode == 0 && group == 1 && Tq == 1 && Tk == 1) {
    // A single query attending to one key always has softmax probability 1,
    // so dQ and dK are identically zero and dV equals grad_output.
    return std::make_tuple(
        Tensor::zeros({B, Hq, 1, D}, DType::Float32, query.device()),
        Tensor::zeros({B, Hkv, 1, D}, DType::Float32, query.device()),
        grad_output.clone());
  }
  int max_smem = 0;
  TP_CUDA_CHECK(cudaDeviceGetAttribute(
      &max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
      getCurrentCUDAStream().device_index()));
#if !defined(USE_DCU)
  constexpr int64_t kMaxBwdScoreElems = 32LL * 1024 * 1024;
  const bool score_fits_32m =
      (B <= kMaxBwdScoreElems / Hq) &&
      ((B * Hq) <= kMaxBwdScoreElems / Tq) &&
      ((B * Hq * Tq) <= kMaxBwdScoreElems / Tk);
  const bool gemm_bwd_eligible =
      !has_softcap && (mask.mode == 0 || mask.mode == 2) &&
      (D >= 128 || (group > 1 && Tq == 1) ||
       (D >= 64 && Tq >= 128 && Tk >= 128 && score_fits_32m));
  if (gemm_bwd_eligible) {
    auto feature_contiguous_fast = [](const Tensor& t) {
      return t.stride(3) == 1 ? t : t.contiguous();
    };
    const Tensor o_fast = feature_contiguous_fast(output);
    const Tensor go_fast = feature_contiguous_fast(grad_output);
    const Tensor lse_fast =
        logsumexp.is_contiguous() ? logsumexp : logsumexp.contiguous();
    auto gemm_bwd = try_sdpa_fp32_gemm_backward_cuda(
        query, key, value, o_fast, go_fast, lse_fast, B, Hq, Hkv, Tq, Tk, D,
        scale, is_causal, mask, getCurrentCUDAStream().stream());
    if (gemm_bwd.has_value()) return *gemm_bwd;
  }
#endif
#if defined(USE_DCU)
  // DCU 64 KB LDS fits only D <= 64 tiled FP32 backward.
  if (D > 64) return std::nullopt;
#else
  if (D > 64 && D <= 128 && max_smem < 72 * 1024) return std::nullopt;
  if (D > 128 && max_smem < 68 * 1024) return std::nullopt;
#endif

  auto feature_contiguous = [](const Tensor& t) {
    return t.stride(3) == 1 ? t : t.contiguous();
  };
  const Tensor q = feature_contiguous(query);
  const Tensor k = feature_contiguous(key);
  const Tensor v = feature_contiguous(value);
  const Tensor o = feature_contiguous(output);
  const Tensor go = feature_contiguous(grad_output);
  const Tensor lse = logsumexp.is_contiguous() ? logsumexp : logsumexp.contiguous();

#if defined(USE_DCU)
  const int64_t chosen_kBN = 32;
#else
  const int64_t chosen_kBN = has_softcap
                                 ? (D <= 128 ? 32 : 16)
                                 : (D <= 32 ? 64
                                    : (D <= 64 ? (max_smem >= 84 * 1024 ? 64 : 32)
                                       : (D <= 128 ? 32 : 16)));
#endif
  Tensor delta = Tensor::empty({B, Hq, Tq}, DType::Float32, query.device());
  Tensor dQ = (Tk <= chosen_kBN && mask.mode == 0)
      ? Tensor::empty({B, Hq, Tq, D}, DType::Float32, query.device())
      : Tensor::zeros({B, Hq, Tq, D}, DType::Float32, query.device());
  Tensor dK = (group == 1)
      ? Tensor::empty({B, Hkv, Tk, D}, DType::Float32, query.device())
      : Tensor::zeros({B, Hkv, Tk, D}, DType::Float32, query.device());
  Tensor dV = (group == 1)
      ? Tensor::empty({B, Hkv, Tk, D}, DType::Float32, query.device())
      : Tensor::zeros({B, Hkv, Tk, D}, DType::Float32, query.device());

  cudaStream_t stream = getCurrentCUDAStream().stream();
  const int64_t total_rows = B * Hq * Tq;
  constexpr int kDeltaWarps = 4;
  sdpa_fp32_bwd_delta_strided_kernel<<<
      static_cast<unsigned>((total_rows + kDeltaWarps - 1) / kDeltaWarps),
      kDeltaWarps * 32, 0, stream>>>(
      go.data_ptr<float>(), o.data_ptr<float>(), delta.data_ptr<float>(),
      B, Hq, Tq, D, go.stride(0), go.stride(1), go.stride(2),
      o.stride(0), o.stride(1), o.stride(2));
  TP_CUDA_CHECK(cudaGetLastError());

  const float s = static_cast<float>(scale);
  const float cap = has_softcap ? static_cast<float>(softcap) : 0.f;
#if defined(USE_DCU)
  // DCU 64 KB LDS fits only D <= 64 tiled FP32 backward (D > 64 already
  // returns std::nullopt above); instantiate only the reachable D <= 64
  // schedules to keep device IR compact.
  if (D > 64) return std::nullopt;
  if (has_softcap) {
    launch_sdpa_fp32_tiled_bwd<32, 32, 64, true, 0>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, cap,
        is_causal, mask, stream);
  } else if (mask.mode == 1) {
    launch_sdpa_fp32_tiled_bwd<32, 32, 64, false, 1>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, 0.f,
        false, mask, stream);
  } else if (mask.mode == 2) {
    launch_sdpa_fp32_tiled_bwd<32, 32, 64, false, 2>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, 0.f,
        false, mask, stream);
  } else {
    launch_sdpa_fp32_tiled_bwd<32, 32, 64, false, 0>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, 0.f,
        is_causal, mask, stream);
  }
#else
  if (has_softcap) {
    if (D <= 32) {
      launch_sdpa_fp32_tiled_bwd<32, 32, 32, true, 0>(
          q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, cap,
          is_causal, mask, stream);
    } else if (D <= 64) {
      launch_sdpa_fp32_tiled_bwd<32, 32, 64, true, 0>(
          q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, cap,
          is_causal, mask, stream);
    } else if (D <= 128) {
      launch_sdpa_fp32_tiled_bwd<32, 32, 128, true, 0>(
          q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, cap,
          is_causal, mask, stream);
    } else {
      launch_sdpa_fp32_tiled_bwd<16, 16, 256, true, 0>(
          q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, cap,
          is_causal, mask, stream);
    }
  } else if (mask.mode == 1) {
    dispatch_sdpa_fp32_tiled_bwd_nomaskcap<1>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, false,
        max_smem, mask, stream);
  } else if (mask.mode == 2) {
    dispatch_sdpa_fp32_tiled_bwd_nomaskcap<2>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s, false,
        max_smem, mask, stream);
  } else {
    dispatch_sdpa_fp32_tiled_bwd_nomaskcap<0>(
        q, k, v, go, lse, delta, dQ, dK, dV, B, Hq, Hkv, Tq, Tk, D, s,
        is_causal, max_smem, mask, stream);
  }
#endif
  return std::make_tuple(std::move(dQ), std::move(dK), std::move(dV));
}

std::optional<std::tuple<Tensor, Tensor, Tensor>>
try_sdpa_fp32_tiled_backward_cuda(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask,
    bool is_causal, std::optional<double> scale,
    bool enable_gqa, std::optional<double> softcap) {
  if (query.dtype() != DType::Float32 || key.dtype() != DType::Float32 ||
      value.dtype() != DType::Float32 || grad_output.dtype() != DType::Float32) {
    return std::nullopt;
  }
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4 ||
      grad_output.dim() != 4) {
    return std::nullopt;
  }
  const int64_t B = query.size(0), Hq = query.size(1), Tq = query.size(2),
                D = query.size(3);
  const int64_t Hkv = key.size(1), Tk = key.size(2);
  if (B <= 0 || Hq <= 0 || Hkv <= 0 || Tq <= 0 || Tk <= 0 || D <= 0 ||
      D > 256) {
    return std::nullopt;
  }
  if (key.size(0) != B || value.size(0) != B || value.size(1) != Hkv ||
      value.size(2) != Tk || key.size(3) != D || value.size(3) != D) {
    return std::nullopt;
  }
  if (grad_output.size(0) != B || grad_output.size(1) != Hq ||
      grad_output.size(2) != Tq || grad_output.size(3) != D) {
    return std::nullopt;
  }
  if (enable_gqa ? (Hq % Hkv != 0) : (Hq != Hkv)) return std::nullopt;
  if (key.device() != query.device() || value.device() != query.device() ||
      grad_output.device() != query.device()) {
    return std::nullopt;
  }
  Fp32MaskDesc mask_desc;
  if (!resolve_fp32_tiled_mask(attn_mask, B, Hq, Tq, Tk, query.device(),
                               mask_desc)) {
    return std::nullopt;
  }
  if (mask_desc.mode != 0 && (is_causal || composite::softcap_active(softcap))) {
    return std::nullopt;
  }

  Tensor out, lse;
  bool used_cute_fwd = false;
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
  if (mask_desc.mode == 0 && (D == 64 || D == 128)) {
    int major = 0;
    TP_CUDA_CHECK(cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor,
        getCurrentCUDAStream().device_index()));
    if (major >= 8) {
      SdpaFusedLaunch launch;
      launch.window_right = is_causal ? 0 : -1;
      launch.causal_diagonal_top_left = true;
      launch.softcap = softcap;
      launch.lse_out = &lse;
      if (D == 64) launch.num_splits = 1;
      std::tie(out, lse) = sdpa_fused_forward_cuda(
          query, key, value, launch, scale, enable_gqa);
      used_cute_fwd = true;
    }
  }
#endif
  if (!used_cute_fwd) {
    std::tie(out, lse) = sdpa_fp32_tiled_forward_cuda(
        query, key, value, is_causal, scale, enable_gqa, softcap,
        /*compute_lse=*/true, mask_desc);
  }
  const double s =
      scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(D));
  const double cap = composite::softcap_active(softcap) ? *softcap : 0.0;
  return sdpa_fp32_tiled_backward_cuda(
      grad_output, query, key, value, out, lse, is_causal, s, cap, mask_desc);
}

#if defined(TP_HAS_NATIVE_CUTE_FLASH)
std::optional<std::tuple<Tensor, Tensor, Tensor>> try_sdpa_backward_cuda(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, bool is_causal, std::optional<double> scale,
    bool enable_gqa, std::optional<double> softcap);
#endif

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_kernel_cuda(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask, double dropout_p,
    bool is_causal, std::optional<double> scale, bool enable_gqa,
    std::optional<double> softcap) {
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4 || grad_output.dim() != 4) {
    TP_THROW(RuntimeError, "sdpa backward: q/k/v/grad_output must be 4D");
  }
  composite::check_softcap_dropout(softcap, dropout_p);
  if (dropout_p == 0.0 && query.dtype() == DType::Float32 &&
      fp32_tiled_sdp_allowed(globalContext()) &&
      !(is_causal && attn_mask.has_value() && attn_mask->defined())) {
    auto tiled = try_sdpa_fp32_tiled_backward_cuda(
        grad_output, query, key, value, attn_mask, is_causal, scale,
        enable_gqa, softcap);
    if (tiled.has_value()) return *tiled;
  }
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
  // The public forward already hands fp16/bf16 calls with grouped heads, a
  // rectangular context, an explicit scale or a softcap to the fused schedule.
  // Its backward recomputes the saved output and row constant and runs the
  // same shared kernel, so the score matrix is never materialized in either
  // direction.  Masked and dropped calls keep the composed path because the
  // public backward signature does not carry the forward's dropout mask.
  if (!attn_mask.has_value() && dropout_p == 0.0) {
    auto fused = try_sdpa_backward_cuda(
        grad_output, query, key, value, is_causal, scale, enable_gqa, softcap);
    if (fused.has_value()) return *fused;
  }
#elif defined(USE_DCU)
  // On Hygon DCU (gfx936), recompute output + LSE via native du_mma Flash2
  // forward (O(T) memory) and run block-tiled BF16/FP16 Tensor-Core GQA
  // backward instead of O(T^2) FP32 sdpa_math_backward_composite.
  if (!attn_mask.has_value() && dropout_p == 0.0 &&
      !composite::softcap_active(softcap) &&
      dcu_sdpa::dcu_flash2_can_serve(query, key, value, enable_gqa) &&
      grad_output.shape() == query.shape()) {
    Tensor go_c = grad_output.dtype() == query.dtype()
                      ? grad_output
                      : grad_output.to(query.dtype());
    Tensor lse;
    Tensor out = dcu_sdpa::sdpa_dcu_flash2_forward(
        query, key, value, is_causal, scale, enable_gqa, &lse);
    const float sc = scale.has_value()
                         ? static_cast<float>(*scale)
                         : (1.0f / std::sqrt(static_cast<float>(query.size(3))));
    return sdpa_backward_tiled_lse_gqa(go_c, query, key, value, out, lse,
                                       is_causal, sc);
  }
#endif
  if (attn_mask.has_value() || dropout_p != 0.0 || scale.has_value() ||
      enable_gqa || composite::softcap_active(softcap)) {
    return composite::sdpa_math_backward_composite(
        grad_output, query, key, value, attn_mask, dropout_p, is_causal, scale,
        enable_gqa, softcap);
  }
  if (static_cast<std::vector<int64_t>>(key.shape()) != static_cast<std::vector<int64_t>>(value.shape()) ||
      static_cast<std::vector<int64_t>>(query.shape()) != static_cast<std::vector<int64_t>>(grad_output.shape())) {
    TP_THROW(RuntimeError, "sdpa backward: q/k/v/grad_output shapes must match");
  }
  if (query.size(0) != key.size(0) || query.size(1) != key.size(1) ||
      query.size(3) != key.size(3)) {
    TP_THROW(RuntimeError,
             "sdpa backward: without enable_gqa the query and key/value must "
             "agree on batch, head count and head dimension");
  }
  // The specialised backward below reads a key/value pair as long as the
  // query, so it serves exactly the self-attention shape.  A query shorter or
  // longer than its context is a different shape, not an impossible one, and
  // the composed reference covers it; refusing it instead would take
  // cross-attention and every one-row decode step out of reach.
  if (query.size(2) != key.size(2)) {
    return composite::sdpa_math_backward_composite(
        grad_output, query, key, value, attn_mask, dropout_p, is_causal, scale,
        enable_gqa, softcap);
  }
  Tensor query_c = query;
  Tensor key_c = key;
  Tensor value_c = value;
  Tensor grad_output_c = grad_output;
  const DType compute_dtype = query.dtype();
  if (key_c.dtype() != compute_dtype) key_c = key_c.to(compute_dtype);
  if (value_c.dtype() != compute_dtype) value_c = value_c.to(compute_dtype);
  if (grad_output_c.dtype() != compute_dtype) {
    grad_output_c = grad_output_c.to(compute_dtype);
  }
  if (compute_dtype == DType::Float32 || compute_dtype == DType::Float16 ||
      compute_dtype == DType::BFloat16) {
    return sdpa_backward_impl(grad_output_c, query_c, key_c, value_c, is_causal);
  }
  TP_THROW(NotImplementedError, "sdpa backward: only float32/float16/bfloat16 supported");
}

#if defined(TP_HAS_NATIVE_CUTE_FLASH)
inline int64_t round_flash_head_dim(int64_t d) {
  if (d <= 0 || d > 256 || (d & 7) != 0) return -1;
  if (d <= 32) return 32;
  if (d <= 64) return 64;
  if (d <= 96) return 96;
  if (d <= 128) return 128;
  if (d <= 192) return 192;
  return 256;
}

// The head widths a fused backward schedule exists for, and whether the
// device offers the shared memory that schedule's launch asks for.
bool flash_bwd_schedule_serves(int64_t d) {
  const int64_t bucket = round_flash_head_dim(d);
  if (bucket < 0) return false;
  const int wanted = ::tensorplay_native_flash::tp_flash_bwd_smem_bytes(bucket);
  if (wanted < 0) return false;
  int max_smem = 0;
  TP_CUDA_CHECK(cudaDeviceGetAttribute(
      &max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
      getCurrentCUDAStream().device_index()));
  return wanted <= max_smem;
}

// Packed calls read each sequence's extent from cumulative tables and lay the
// dQ accumulator out with a 128-row gutter per sequence, so the host setup
// needs the tables and the longest query/key lengths alongside the tensors.
struct FlashBwdPackedLayout {
  const int32_t* cu_seqlens_q;
  const int32_t* cu_seqlens_k;
  int64_t num_seqs;
  int64_t max_q;
  int64_t max_k;
};

template <typename T>
__global__ void gqa_fold_dk_dv_vec4_kernel(
    const T* __restrict__ dk_in,
    const T* __restrict__ dv_in,
    T* __restrict__ dk_out,
    T* __restrict__ dv_out,
    int64_t B,
    int64_t Hkv,
    int64_t group,
    int64_t lk,
    int64_t d,
    int64_t dk_out_b_stride,
    int64_t dk_out_h_stride,
    int64_t dk_out_t_stride,
    int64_t dv_out_b_stride,
    int64_t dv_out_h_stride,
    int64_t dv_out_t_stride) {
  const int64_t d4 = d >> 2;
  const int64_t total4 = B * Hkv * lk * d4;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total4) return;

  const int64_t j4 = idx % d4;
  int64_t rem = idx / d4;
  const int64_t t = rem % lk;
  rem /= lk;
  const int64_t hkv = rem % Hkv;
  const int64_t b = rem / Hkv;

  const int64_t j = j4 << 2;
  const int64_t in_head_stride = lk * d;
  const int64_t in_base = ((b * Hkv + hkv) * group * lk + t) * d + j;

  float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f;
  float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
  for (int64_t g = 0; g < group; ++g) {
    const int64_t off = in_base + g * in_head_stride;
    const uint2 kpack = *reinterpret_cast<const uint2*>(dk_in + off);
    const uint2 vpack = *reinterpret_cast<const uint2*>(dv_in + off);
    const T* kp = reinterpret_cast<const T*>(&kpack);
    const T* vp = reinterpret_cast<const T*>(&vpack);
    k0 += to_float<T>(kp[0]);
    k1 += to_float<T>(kp[1]);
    k2 += to_float<T>(kp[2]);
    k3 += to_float<T>(kp[3]);
    v0 += to_float<T>(vp[0]);
    v1 += to_float<T>(vp[1]);
    v2 += to_float<T>(vp[2]);
    v3 += to_float<T>(vp[3]);
  }

  T ko[4] = {from_float<T>(k0), from_float<T>(k1),
             from_float<T>(k2), from_float<T>(k3)};
  T vo[4] = {from_float<T>(v0), from_float<T>(v1),
             from_float<T>(v2), from_float<T>(v3)};
  const int64_t k_out_off =
      b * dk_out_b_stride + hkv * dk_out_h_stride + t * dk_out_t_stride + j;
  const int64_t v_out_off =
      b * dv_out_b_stride + hkv * dv_out_h_stride + t * dv_out_t_stride + j;
  *reinterpret_cast<uint2*>(dk_out + k_out_off) =
      *reinterpret_cast<const uint2*>(ko);
  *reinterpret_cast<uint2*>(dv_out + v_out_off) =
      *reinterpret_cast<const uint2*>(vo);
}

std::tuple<Tensor, Tensor, Tensor> sdpa_flash_backward_cute(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& output, const Tensor& logsumexp,
    int64_t d, double scale, bool is_dropout, bool is_causal,
    double dropout_p, const Tensor& rng_state,
    const std::optional<Tensor>& alibi_slopes,
    std::optional<double> softcap = std::nullopt,
    const FlashBwdPackedLayout* packed_layout = nullptr,
    bool causal_diagonal_top_left = false,
    int64_t window_left = -1, int64_t window_right = -1) {
  const int64_t d_rounded = round_flash_head_dim(d);
  if (d_rounded == 256 && is_dropout) {
    TP_THROW(NotImplementedError,
             "no fused attention backward with dropout for head width 256");
  }
  if (d_rounded < 0 ||
      ::tensorplay_native_flash::tp_flash_bwd_smem_bytes(d_rounded) < 0) {
    TP_THROW(NotImplementedError,
             "no fused attention backward for head width ", d);
  }
  const bool packed = packed_layout != nullptr;
  const int64_t H = query.size(1);
  const int64_t Hkv = key.size(1);
  const int64_t group = H / Hkv;
  const int64_t B = packed ? packed_layout->num_seqs : query.size(0);
  const int64_t lq = packed ? packed_layout->max_q : query.size(2);
  const int64_t lk = packed ? packed_layout->max_k : key.size(2);
  const int64_t total_q = packed ? query.size(0) : B * lq;
  const int64_t total_k = packed ? key.size(0) : B * lk;
  // The accumulators the kernels walk over a 128-row pitch, whatever row
  // block height the schedule for this head width runs.
  const int64_t lq_rounded = (lq + 127) / 128 * 128;
  const int64_t lk_rounded = (lk + 127) / 128 * 128;
  auto row_stride = [packed](const Tensor& tensor) {
    return packed ? tensor.stride(0) : tensor.stride(2);
  };
  auto feature_contiguous = [](const Tensor& tensor) {
    return tensor.stride(tensor.dim() - 1) == 1 ? tensor : tensor.contiguous();
  };
  Tensor q = feature_contiguous(query);
  Tensor k = feature_contiguous(key);
  Tensor v = feature_contiguous(value);
  Tensor go = feature_contiguous(grad_output);
  Tensor out = feature_contiguous(output);
  // When Q, K, V are slices of a fused [B, S, 3*H*D] QKV projection, allocate
  // a single contiguous [B, S, 3, H, D] gradient buffer and write dQ/dK/dV
  // directly into its 3 slices so downstream cat([dQ, dK, dV], -1) is a
  // zero-copy O(1) view (eliminating 96 MB/layer of copy traffic + 1 kernel).
  const int64_t qkv_row_stride = 3 * H * d;
  const int64_t qkv_batch_stride = lq * qkv_row_stride;
  const bool fused_qkv_layout =
      !packed && group == 1 && lq == lk && lq > 1 &&
      q.stride(1) == d && k.stride(1) == d && v.stride(1) == d &&
      q.stride(2) == qkv_row_stride && k.stride(2) == qkv_row_stride &&
      v.stride(2) == qkv_row_stride &&
      (B == 1 || (q.stride(0) == qkv_batch_stride &&
                  k.stride(0) == qkv_batch_stride &&
                  v.stride(0) == qkv_batch_stride));
  // Otherwise match sequence-major strides (B, S, H, D).transpose(1, 2) when
  // inputs came from a projection so TransposeBackward + ViewBackward are zero-copy.
  const bool q_seq_major =
      !packed && lq > 1 && q.stride(1) == d && q.stride(2) >= H * d;
  const bool k_seq_major =
      !packed && group == 1 && lk > 1 && k.stride(1) == d && k.stride(2) >= H * d;
  const bool v_seq_major =
      !packed && group == 1 && lk > 1 && v.stride(1) == d && v.stride(2) >= H * d;
  Tensor d_q, d_k, d_v;
  if (fused_qkv_layout) {
    Tensor d_qkv = Tensor::empty({B, lq, 3, H, d}, query.dtype(), query.device());
    d_q = d_qkv.select(2, 0).transpose(1, 2);
    d_k = d_qkv.select(2, 1).transpose(1, 2);
    d_v = d_qkv.select(2, 2).transpose(1, 2);
  } else {
    d_q = packed
        ? Tensor::empty({total_q, H, d}, query.dtype(), query.device())
        : (q_seq_major
               ? Tensor::empty({B, lq, H, d}, query.dtype(), query.device()).transpose(1, 2)
               : Tensor::empty({B, H, lq, d}, query.dtype(), query.device()));
    // Grouped query heads share a key/value head, so each query head writes its
    // own gradient slot and the group is folded once the kernel has run.
    d_k = packed
        ? Tensor::empty({total_k, H, d}, query.dtype(), query.device())
        : (k_seq_major
               ? Tensor::empty({B, lk, H, d}, query.dtype(), query.device()).transpose(1, 2)
               : Tensor::empty({B, H, lk, d}, query.dtype(), query.device()));
    d_v = packed
        ? Tensor::empty({total_k, H, d}, query.dtype(), query.device())
        : (v_seq_major
               ? Tensor::empty({B, lk, H, d}, query.dtype(), query.device()).transpose(1, 2)
               : Tensor::empty({B, H, lk, d}, query.dtype(), query.device()));
  }
  const bool deterministic = globalContext().deterministicAlgorithms();
  int num_sm = 0;
  if (deterministic) {
    TP_CUDA_CHECK(cudaDeviceGetAttribute(
        &num_sm, cudaDevAttrMultiProcessorCount,
        getCurrentCUDAStream().device_index()));
  }
  const int64_t det_splits = deterministic
      ? std::max<int64_t>(1, (static_cast<int64_t>(num_sm) + B * H - 1) / (B * H))
      : 1;
  Tensor dq_accum = deterministic
      ? (packed
             ? Tensor::zeros({det_splits, total_q + 128 * B, H, d_rounded},
                             DType::Float32, query.device())
             : Tensor::zeros({det_splits, B, lq_rounded, H, d_rounded},
                             DType::Float32, query.device()))
      : (packed
             ? Tensor::empty({total_q + 128 * B, H, d_rounded},
                             DType::Float32, query.device())
             : Tensor::empty({B, lq_rounded, H, d_rounded},
                             DType::Float32, query.device()));
  Tensor dsoftmax_sum = packed
      ? Tensor::empty({H, total_q + 128 * B}, DType::Float32, query.device())
      : Tensor::empty({B, H, lq_rounded}, DType::Float32, query.device());

  ::tensorplay_native_flash::Flash_bwd_params params{};
  params.q_ptr = q.data_ptr();
  params.k_ptr = k.data_ptr();
  params.v_ptr = v.data_ptr();
  params.o_ptr = out.data_ptr();
  params.softmax_lse_ptr = logsumexp.data_ptr<float>();
  params.q_batch_stride = q.stride(0);
  params.k_batch_stride = k.stride(0);
  params.v_batch_stride = v.stride(0);
  params.q_row_stride = row_stride(q);
  params.k_row_stride = row_stride(k);
  params.v_row_stride = row_stride(v);
  params.q_head_stride = q.stride(1);
  params.k_head_stride = k.stride(1);
  params.v_head_stride = v.stride(1);
  params.o_batch_stride = out.stride(0);
  params.o_row_stride = row_stride(out);
  params.o_head_stride = out.stride(1);
  params.h = static_cast<int>(H);
  params.h_k = static_cast<int>(Hkv);
  params.h_h_k_ratio = static_cast<int>(group);
  params.b = static_cast<int>(B);
  params.seqlen_q = static_cast<int>(lq);
  params.seqlen_k = static_cast<int>(lk);
  params.seqlen_q_rounded = static_cast<int>(lq_rounded);
  params.seqlen_k_rounded = static_cast<int>(lk_rounded);
  params.total_q = static_cast<int>(total_q);
  params.d = static_cast<int>(d);
  params.d_rounded = static_cast<int>(d_rounded);
  if (composite::softcap_active(softcap)) {
    composite::check_softcap_dropout(softcap, dropout_p);
    params.softcap = static_cast<float>(scale / *softcap);
    params.scale_softmax = static_cast<float>(*softcap);
    params.scale_softmax_log2 = params.scale_softmax * 1.4426950408889634f;
  } else {
    params.softcap = 0.f;
    params.scale_softmax = static_cast<float>(scale);
    params.scale_softmax_log2 = params.scale_softmax * 1.4426950408889634f;
  }
  if (is_dropout) {
    const float keep_probability = static_cast<float>(1.0 - dropout_p);
    params.p_dropout = keep_probability;
    params.p_dropout_in_uint8_t =
        static_cast<uint8_t>(std::floor(keep_probability * 255.0f));
    params.rp_dropout = 1.0f / keep_probability;
    params.scale_softmax_rp_dropout = params.rp_dropout * params.scale_softmax;
    params.rng_state = rng_state.data_ptr<uint64_t>();
  } else {
    (void)dropout_p;
    (void)rng_state;
    params.p_dropout = 1.f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.f;
    params.scale_softmax_rp_dropout = params.scale_softmax;
    params.rng_state = nullptr;
  }
  // A negative window bound is unbounded.  The kernel reads the bounds as
  // reaches, so an unbounded side is widened enough to cover every row and
  // column under either causal corner, including a negative lower-right
  // offset when the query run is longer than the key run.
  const int64_t window_sentinel = lq + lk + 1;
  int64_t resolved_window_left = window_left;
  int64_t resolved_window_right = window_right;
  if (is_causal) {
    if (resolved_window_right < 0) resolved_window_right = 0;
  }
  if (resolved_window_left < 0 && resolved_window_right >= 0) {
    resolved_window_left = window_sentinel;
  }
  if (resolved_window_left >= 0 && resolved_window_right < 0) {
    resolved_window_right = window_sentinel;
  }
  params.window_size_left = static_cast<int>(resolved_window_left);
  params.window_size_right = static_cast<int>(resolved_window_right);
  params.is_bf16 = (query.dtype() == DType::BFloat16);
  params.is_causal = is_causal;
  params.causal_diagonal_top_left = causal_diagonal_top_left;
  params.is_seqlens_k_cumulative = packed;
  params.is_rotary_interleaved = false;
  params.num_splits = 1;
  params.unpadded_lse = packed;
  params.seqlenq_ngroups_swapped = false;
  params.cu_seqlens_q = packed
      ? const_cast<int32_t*>(packed_layout->cu_seqlens_q)
      : nullptr;
  params.cu_seqlens_k = packed
      ? const_cast<int32_t*>(packed_layout->cu_seqlens_k)
      : nullptr;
  params.do_ptr = go.data_ptr();
  params.dq_ptr = d_q.data_ptr();
  params.dk_ptr = d_k.data_ptr();
  params.dv_ptr = d_v.data_ptr();
  params.do_batch_stride = go.stride(0);
  params.do_row_stride = row_stride(go);
  params.do_head_stride = go.stride(1);
  params.dq_batch_stride = d_q.stride(0);
  params.dk_batch_stride = d_k.stride(0);
  params.dv_batch_stride = d_v.stride(0);
  params.dq_row_stride = row_stride(d_q);
  params.dk_row_stride = row_stride(d_k);
  params.dv_row_stride = row_stride(d_v);
  params.dq_head_stride = d_q.stride(1);
  params.dk_head_stride = d_k.stride(1);
  params.dv_head_stride = d_v.stride(1);
  params.dq_accum_ptr = dq_accum.data_ptr<float>();
  params.dk_accum_ptr = nullptr;
  params.dv_accum_ptr = nullptr;
  params.dsoftmax_sum = dsoftmax_sum.data_ptr<float>();
  params.deterministic = deterministic;
  params.dq_accum_split_stride = deterministic ? dq_accum.stride(0) : 0;
  set_alibi_slopes(params, alibi_slopes, q, B, H);

  const cudaStream_t stream = getCurrentCUDAStream().stream();
  ::tensorplay_native_flash::run_tp_flash_bwd(
      params, B, H, lq, lk, alibi_slopes.has_value(), packed, is_dropout,
      stream);
  Tensor d_k_out = d_k;
  Tensor d_v_out = d_v;
  if (group > 1) {
    if (packed) {
      d_k_out = tpx::ops::sum(
          tpx::ops::view(d_k, {total_k, Hkv, group, d}), {2}, false);
      d_v_out = tpx::ops::sum(
          tpx::ops::view(d_v, {total_k, Hkv, group, d}), {2}, false);
    } else if ((d & 3) == 0 && d_k.is_contiguous() && d_v.is_contiguous() &&
               (query.dtype() == DType::Float16 ||
                query.dtype() == DType::BFloat16)) {
      const bool k_out_seq_major =
          lk > 1 && k.stride(1) == d && k.stride(2) >= Hkv * d;
      const bool v_out_seq_major =
          lk > 1 && v.stride(1) == d && v.stride(2) >= Hkv * d;
      d_k_out = k_out_seq_major
          ? Tensor::empty({B, lk, Hkv, d}, query.dtype(), query.device()).transpose(1, 2)
          : Tensor::empty({B, Hkv, lk, d}, query.dtype(), query.device());
      d_v_out = v_out_seq_major
          ? Tensor::empty({B, lk, Hkv, d}, query.dtype(), query.device()).transpose(1, 2)
          : Tensor::empty({B, Hkv, lk, d}, query.dtype(), query.device());
      const int64_t total4 = B * Hkv * lk * (d >> 2);
      if (total4 > 0) {
        constexpr int kThreads = 256;
        const int blocks = static_cast<int>((total4 + kThreads - 1) / kThreads);
        if (query.dtype() == DType::BFloat16) {
          gqa_fold_dk_dv_vec4_kernel<tensorplay::BFloat16><<<blocks, kThreads, 0, stream>>>(
              d_k.data_ptr<tensorplay::BFloat16>(),
              d_v.data_ptr<tensorplay::BFloat16>(),
              d_k_out.data_ptr<tensorplay::BFloat16>(),
              d_v_out.data_ptr<tensorplay::BFloat16>(),
              B, Hkv, group, lk, d,
              d_k_out.stride(0), d_k_out.stride(1), d_k_out.stride(2),
              d_v_out.stride(0), d_v_out.stride(1), d_v_out.stride(2));
        } else {
          gqa_fold_dk_dv_vec4_kernel<tensorplay::Half><<<blocks, kThreads, 0, stream>>>(
              d_k.data_ptr<tensorplay::Half>(),
              d_v.data_ptr<tensorplay::Half>(),
              d_k_out.data_ptr<tensorplay::Half>(),
              d_v_out.data_ptr<tensorplay::Half>(),
              B, Hkv, group, lk, d,
              d_k_out.stride(0), d_k_out.stride(1), d_k_out.stride(2),
              d_v_out.stride(0), d_v_out.stride(1), d_v_out.stride(2));
        }
        TP_CUDA_CHECK(cudaGetLastError());
      }
    } else {
      d_k_out = composite::attention::fold_heads(d_k, Hkv);
      d_v_out = composite::attention::fold_heads(d_v, Hkv);
    }
  }
  return {d_q, d_k_out, d_v_out};
}
#endif

std::tuple<Tensor, Tensor, Tensor> sdpa_backward_kernel_cuda_with_lse(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& output, const Tensor& logsumexp,
    bool is_causal, int64_t impl) {
  if (query.numel() == 0 || key.numel() == 0) {
    // Without query rows or keys every product is empty and every gradient
    // is zero.
    auto zeros_shaped = [](const Tensor& like) {
      return Tensor::zeros(static_cast<std::vector<int64_t>>(like.shape()),
                           like.dtype(), like.device());
    };
    return std::make_tuple(zeros_shaped(query), zeros_shaped(key),
                           zeros_shaped(value));
  }
  Tensor query_c = query;
  Tensor key_c = key;
  Tensor value_c = value;
  Tensor output_c = output;
  Tensor grad_output_c = grad_output;
  const DType compute_dtype = query.dtype();
  if (key_c.dtype() != compute_dtype) key_c = key_c.to(compute_dtype);
  if (value_c.dtype() != compute_dtype) value_c = value_c.to(compute_dtype);
  if (output_c.dtype() != compute_dtype) output_c = output_c.to(compute_dtype);
  if (grad_output_c.dtype() != compute_dtype) {
    grad_output_c = grad_output_c.to(compute_dtype);
  }
  if (impl == 0 && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
      output.dim() == 4 && grad_output.dim() == 4 &&
      query_c.size(3) == key_c.size(3) && key_c.size(3) == value_c.size(3) &&
      query_c.dtype() == grad_output_c.dtype() &&
      query_c.dtype() == key_c.dtype() && query_c.dtype() == value_c.dtype() &&
      logsumexp.dtype() == DType::Float32 && logsumexp.is_contiguous() &&
      logsumexp.numel() == query_c.size(0) * query_c.size(1) * query_c.size(2) &&
      (query_c.dtype() == DType::Float16 || query_c.dtype() == DType::BFloat16)) {
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
    const double s = composite::attention::resolve_scale(
        std::nullopt, query_c.size(3));
    const bool valid_cudnn_bwd_shape =
        query_c.size(2) > 0 && key_c.size(2) > 0 &&
        query_c.size(0) == key_c.size(0) &&
        key_c.size(1) > 0 && query_c.size(1) % key_c.size(1) == 0 &&
        key_c.shape() == value_c.shape() &&
        query_c.shape() == output_c.shape() &&
        query_c.shape() == grad_output_c.shape();
    const bool try_cudnn_bwd =
        valid_cudnn_bwd_shape &&
        ((!is_causal && query_c.size(2) == 1 && key_c.size(2) >= 512 &&
          query_c.size(0) * query_c.size(1) >= 256) ||
         !flash_bwd_schedule_serves(query_c.size(3)));
    if (try_cudnn_bwd &&
        can_use_cudnn_sdpa(query_c, key_c, value_c, std::nullopt, 0.0,
                           is_causal,
                           /*enable_gqa=*/query_c.size(1) != key_c.size(1),
                           /*debug=*/false)) {
      Tensor dQ, dK, dV;
      if (try_cudnn_sdpa_backward(grad_output_c, query_c, key_c, value_c,
                                  output_c, logsumexp, Tensor(), Tensor(),
                                  std::nullopt, 0.0, is_causal,
                                  s, dQ, dK, dV)) {
        return std::make_tuple(std::move(dQ), std::move(dK), std::move(dV));
      }
    }
    if (flash_bwd_schedule_serves(query_c.size(3))) {
      int major = 0;
      TP_CUDA_CHECK(cudaDeviceGetAttribute(
          &major, cudaDevAttrComputeCapabilityMajor,
          getCurrentCUDAStream().device_index()));
      if (major >= 8 && valid_cudnn_bwd_shape) {
        return sdpa_flash_backward_cute(
            grad_output_c, query_c, key_c, value_c, output_c, logsumexp,
            query_c.size(3), s, /*is_dropout=*/false, is_causal, 0.0, Tensor(),
            std::nullopt, std::nullopt, /*packed_layout=*/nullptr,
            /*causal_diagonal_top_left=*/true);
      }
    }
#endif
  }
  if (impl == 0 && compute_dtype == DType::Float32 &&
      fp32_tiled_sdp_allowed(globalContext()) &&
      query_c.dim() == 4 && key_c.dim() == 4 && value_c.dim() == 4 &&
      output_c.dim() == 4 && grad_output_c.dim() == 4 &&
      query_c.size(0) == key_c.size(0) && key_c.size(0) == value_c.size(0) &&
      key_c.size(1) > 0 && query_c.size(1) % key_c.size(1) == 0 &&
      key_c.size(1) == value_c.size(1) &&
      key_c.size(2) == value_c.size(2) &&
      query_c.size(3) == key_c.size(3) && key_c.size(3) == value_c.size(3) &&
      query_c.shape() == output_c.shape() &&
      query_c.shape() == grad_output_c.shape() &&
      query_c.size(3) > 0 && query_c.size(3) <= 256 &&
      logsumexp.dtype() == DType::Float32 && logsumexp.is_contiguous() &&
      logsumexp.numel() == query_c.size(0) * query_c.size(1) * query_c.size(2)) {
    const double s = 1.0 / std::sqrt(static_cast<double>(query_c.size(3)));
    auto tiled = sdpa_fp32_tiled_backward_cuda(
        grad_output_c, query_c, key_c, value_c, output_c, logsumexp,
        is_causal, s, /*softcap=*/0.0);
    if (tiled.has_value()) return *tiled;
  }
  if (impl == 0 && query_c.dim() == 4 && key_c.dim() == 4 && value_c.dim() == 4 &&
      output_c.dim() == 4 && grad_output_c.dim() == 4 &&
      query_c.size(0) == key_c.size(0) && key_c.size(0) == value_c.size(0) &&
      key_c.size(1) > 0 && query_c.size(1) % key_c.size(1) == 0 &&
      key_c.size(1) == value_c.size(1) &&
      key_c.size(2) == value_c.size(2) &&
      query_c.size(3) == key_c.size(3) && key_c.size(3) == value_c.size(3) &&
      query_c.shape() == output_c.shape() &&
      query_c.shape() == grad_output_c.shape() && query_c.size(3) > 0 &&
      logsumexp.dtype() == DType::Float32 && logsumexp.is_contiguous() &&
      logsumexp.numel() == query_c.size(0) * query_c.size(1) * query_c.size(2) &&
      (compute_dtype == DType::Float16 || compute_dtype == DType::BFloat16)) {
    const float sc = 1.0f / std::sqrt(static_cast<float>(query_c.size(3)));
    return sdpa_backward_tiled_lse_gqa(grad_output_c, query_c, key_c, value_c,
                                       output_c, logsumexp, is_causal, sc);
  }
  if (impl == 0 && query_c.dim() == 4 && output_c.dim() == 4 &&
      query_c.shape() == key_c.shape() && key_c.shape() == value_c.shape() &&
      query_c.shape() == output_c.shape() &&
      query_c.shape() == grad_output_c.shape() && query_c.size(3) > 0 &&
      logsumexp.dtype() == DType::Float32 && logsumexp.is_contiguous() &&
      logsumexp.numel() == query_c.size(0) * query_c.size(1) * query_c.size(2) &&
      compute_dtype == DType::Float32) {
    return sdpa_backward_from_lse(grad_output_c, query_c, key_c, value_c,
                                  output_c, logsumexp, is_causal);
  }
  const bool gqa = query_c.dim() == 4 && key_c.dim() == 4 &&
                   query_c.size(1) != key_c.size(1);
  return sdpa_backward_kernel_cuda(
      grad_output_c, query_c, key_c, value_c, /*attn_mask=*/std::nullopt,
      /*dropout_p=*/0.0, is_causal, /*scale=*/std::nullopt,
      /*enable_gqa=*/gqa, /*softcap=*/std::nullopt);
}

// ---------------------------------------------------------------------------
// Host wrapper
// ---------------------------------------------------------------------------

// The kernel family below is what a plain call is computed by: no mask, no
// drop, no grouping, and the scale left at the one the head size implies.
Tensor sdpa_kernel_cuda_plain(const Tensor& query, const Tensor& key,
                                 const Tensor& value, bool is_causal,
                                 int64_t impl) {
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) {
    TP_THROW(RuntimeError, "sdpa: query/key/value must be 4D [B, H, T, D]");
  }
  int64_t B = query.size(0), H = query.size(1), T = query.size(2), D = query.size(3);
  if (key.size(0) != B || key.size(1) != H || value.size(0) != B || value.size(1) != H) {
    TP_THROW(RuntimeError, "sdpa: batch/head dims must match across q/k/v");
  }
  if (key.size(2) != value.size(2) || key.size(3) != D || value.size(3) != D) {
    TP_THROW(RuntimeError, "sdpa: key/value shapes must match [B, H, T, D]");
  }
  if (key.size(2) != T) {
    // Every kernel behind this entry reads one token count for query, key and
    // value alike, so a context of a different length than the query is not a
    // shape it can express -- and taking the query's count for all three would
    // quietly answer a different question.  Callers that can have such a shape
    // ask the composed reference instead.
    TP_THROW(RuntimeError,
             "sdpa: query and key/value token counts must match; this entry "
             "point serves shapes where all three are the same length");
  }
  DType dtype = query.dtype();
  if (dtype != key.dtype() || dtype != value.dtype()) {
    TP_THROW(RuntimeError, "sdpa: q/k/v dtypes must match");
  }
  if (dtype != DType::Float32 && dtype != DType::Float16 && dtype != DType::BFloat16) {
    TP_THROW(NotImplementedError, "sdpa: only float32/float16/bfloat16 supported");
  }
#if defined(USE_DCU)
  if (impl == 0 && dcu_sdpa::dcu_flash2_can_serve(query, key, value,
                                                  /*enable_gqa=*/false)) {
    return dcu_sdpa::sdpa_dcu_flash2_forward(
        query, key, value, is_causal, /*scale_opt=*/std::nullopt,
        /*enable_gqa=*/false, /*lse_out=*/nullptr);
  }
#endif
  float scale = 1.f / sqrtf((float)D);

  constexpr int kThreads = 256;

  // Default (impl=0) routing: fp16/bf16 with head_dim 32/64/96/128/192/256
  // takes the tensor-core flash path, which beats the warp-per-row kernel on
  // compact GPUs; every other supported dtype at head_dim <= 128 keeps the
  // warp-per-row flash kernel, avoiding the naive kernel's float32 upcast.
  // The naive row-per-block kernel stays as the fallback for wider heads.
  auto route = [&]() {
    const bool flash_tensor_core_dtype =
        (dtype == DType::Float16 || dtype == DType::BFloat16) &&
        (D == 64 || D == 96 || D == 128
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
         || D == 32 || D == 192 || D == 256
#endif
        )
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
        // The wide precision's native flash leaves serve heads 64 and 128.
        || (dtype == DType::Float32 && (D == 64 || D == 128))
#endif
        ;
    bool tensor_cores_available = true;
#if !defined(USE_ROCM)
    if (impl == 0 && flash_tensor_core_dtype) {
      int major = 0;
      TP_CUDA_CHECK(cudaDeviceGetAttribute(
          &major, cudaDevAttrComputeCapabilityMajor,
          getCurrentCUDAStream().device_index()));
      tensor_cores_available = major >= ((D == 32 || D == 192 || D == 256) ? 8 : 7);
    }
#endif
    if (impl == 0 && flash_tensor_core_dtype && tensor_cores_available) {
#if defined(USE_ROCM)
      if (tp_is_cdna_device()) {
        // CDNA has no wave32 WMMA instruction and the wave32-shaped kernels
        // below rely on warp-scoped shuffles that span half a wavefront
        // there, so the matrix paths are restricted to the wave64 MFMA flash
        // (one exact shape) and the BLAS GEMM schedule for everything else.
        if (dtype == DType::Float16 && D == 128 && (T % 64) == 0) {
          impl = 8;
        } else {
          impl = 2;
        }
      } else {
        impl = 5;
      }
#else
      impl = 5;
#endif
    } else if (impl == 0 && D <= 128) {
      // Scalar-precision attention outgrows the warp-per-row flash quickly:
      // the GEMM-native route runs tuned BLAS kernels and wins from short
      // sequences onward (crossover measured near T=64; at T=1024 it is an
      // order of magnitude ahead).  Short sequences keep the flash kernel's
      // single-launch simplicity.
      impl = (dtype == DType::Float32 && T >= 64) ? 2 : 3;
    }
  };

  // A short sequence with a narrow head is answered by the fused kernel: the
  // whole score matrix fits in one block's shared memory, so it never reaches
  // global memory and the row reduction is a tree instead of a single lane's
  // serial pass.  The gate is the one a four-float access needs anyway: a
  // feature count that is a multiple of four, a storage offset that keeps the
  // base address on a sixteen-byte boundary, and contiguous storage so the base
  // is the allocator's own.  A shape outside the gate is not slower for having
  // been turned away; it keeps the kernel it had.
  const bool fused_short_shape =
      impl == 0 && dtype == DType::Float32 && T > 0 && T <= kSdpaFusedMaxTokens &&
      D > 0 && D <= kSdpaFusedMaxDim && (D % 4) == 0;
  // Which schedule answers the call decides what it needs of its operands,
  // so the route is settled before anything is copied.
  if (!fused_short_shape) route();
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
  const bool native_flash = impl == 5 || impl == 6 || impl == 7;
#else
  constexpr bool native_flash = false;
#endif
  // The standalone CUTE/CUTLASS kernel supports arbitrary strides in its
  // batch/head/token coordinates, but its innermost dimension is vectorized.
  // Preserve a compatible view and only materialize inputs whose D dimension
  // is not contiguous -- the heads read straight out of a packed projection.
  // GEMM and the legacy kernels retain their canonical contiguous-input
  // contract.
  auto flash_input = [](const Tensor& input) {
    return input.stride(3) == 1 ? input : input.contiguous();
  };
  Tensor q = native_flash ? flash_input(query) : query.contiguous();
  Tensor k = native_flash ? flash_input(key) : key.contiguous();
  Tensor v = native_flash ? flash_input(value) : value.contiguous();

  const auto offset_aligned = [](const Tensor& t) {
    return (t.storage_offset() * static_cast<int64_t>(t.itemsize())) % 16 == 0;
  };
  if (fused_short_shape && q.is_contiguous() && k.is_contiguous() &&
      v.is_contiguous() && offset_aligned(q) && offset_aligned(k) &&
      offset_aligned(v)) {
    const int dstride = static_cast<int>(D) + kSdpaFusedRowPad;
    const int tstride = static_cast<int>(T) + 1;
    const size_t smem = static_cast<size_t>(3 * T * dstride + T * tstride) *
                        sizeof(float);
    Tensor out = Tensor::empty({B, H, T, D}, dtype, q.device());
    sdpa_fused_short_kernel<float>
        <<<static_cast<unsigned>(B * H), kSdpaFusedThreads, smem,
           getCurrentCUDAStream().stream()>>>(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            out.data_ptr<float>(), nullptr, B, H, T, D, scale, is_causal);
    TP_CUDA_CHECK(cudaGetLastError());
    return out;
  }
  // A short shape the fused kernel turned away is routed like any other; its
  // operands are already dense, which every route reads.
  if (fused_short_shape) route();

  if (impl == 0) {
    Tensor out;
    if (dtype != DType::Float32) {
      q = q.to(DType::Float32);
      k = k.to(DType::Float32);
      v = v.to(DType::Float32);
      out = Tensor::empty({B, H, T, D}, DType::Float32, q.device());
    }
    if (T > 4096) {
      TP_THROW(NotImplementedError, "sdpa impl=0 (naive) supports T <= 4096; use impl=1");
    }
    if (dtype == DType::Float32) {
      out = Tensor::empty({B, H, T, D}, dtype, q.device());
    }
    size_t smem = (T + kThreads) * sizeof(float);
    dim3 grid((unsigned)(B * H), (unsigned)T);
    sdpa_naive_kernel<<<grid, kThreads, smem, getCurrentCUDAStream().stream()>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
        B, H, T, D, scale, is_causal);
    TP_CUDA_CHECK(cudaGetLastError());
    return out;
  } else if (impl == 1) {
    Tensor out = Tensor::empty({B, H, T, D}, dtype, q.device());
    if (D > 128) {
      TP_THROW(NotImplementedError, "sdpa impl=1 (flash) supports D <= 128; use impl=0");
    }
    // smem: Bq*128 + Bq*Br + 4*Bq + Bq*128 + Bq*8 floats
    size_t smem = (16 * 128 + 16 * 16 + 4 * 16 + 16 * 128 + 16 * 8) * sizeof(float);
    dim3 grid((unsigned)(B * H), (unsigned)((T + 15) / 16));
    if (dtype == DType::Float32) {
      sdpa_flash_kernel<float><<<grid, 128, smem, getCurrentCUDAStream().stream()>>>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
          B, H, T, D, scale, is_causal);
    } else if (dtype == DType::Float16) {
      sdpa_flash_kernel<tensorplay::Half><<<grid, 128, smem, getCurrentCUDAStream().stream()>>>(
          q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
          v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
          B, H, T, D, scale, is_causal);
    } else {
      sdpa_flash_kernel<tensorplay::BFloat16><<<grid, 128, smem, getCurrentCUDAStream().stream()>>>(
          q.data_ptr<tensorplay::BFloat16>(), k.data_ptr<tensorplay::BFloat16>(),
          v.data_ptr<tensorplay::BFloat16>(), out.data_ptr<tensorplay::BFloat16>(),
          B, H, T, D, scale, is_causal);
    }
    TP_CUDA_CHECK(cudaGetLastError());
    return out;
  } else if (impl == 3) {
    Tensor out = Tensor::empty({B, H, T, D}, dtype, q.device());
    if (D > 128) {
      TP_THROW(NotImplementedError, "sdpa impl=3 (warp flash) supports D <= 128");
    }
    constexpr int q_rows_per_block = 4;
    dim3 grid((unsigned)(B * H),
              (unsigned)((T + q_rows_per_block - 1) / q_rows_per_block));
    if (dtype == DType::Float32) {
      sdpa_warp_flash_kernel<float><<<grid, 128, 0, getCurrentCUDAStream().stream()>>>(
          q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
          out.data_ptr<float>(), B, H, T, D, scale, is_causal);
    } else if (dtype == DType::Float16) {
      sdpa_warp_flash_kernel<tensorplay::Half><<<grid, 128, 0, getCurrentCUDAStream().stream()>>>(
          q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
          v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
          B, H, T, D, scale, is_causal);
    } else {
      sdpa_warp_flash_kernel<tensorplay::BFloat16><<<grid, 128, 0, getCurrentCUDAStream().stream()>>>(
          q.data_ptr<tensorplay::BFloat16>(), k.data_ptr<tensorplay::BFloat16>(),
          v.data_ptr<tensorplay::BFloat16>(), out.data_ptr<tensorplay::BFloat16>(),
          B, H, T, D, scale, is_causal);
    }
    TP_CUDA_CHECK(cudaGetLastError());
    return out;
  } else if (impl == 8) {
#if defined(USE_ROCM) || !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    Tensor out = Tensor::empty({B, H, T, D}, dtype, q.device());
    if (dtype != DType::Float16 || D != 128) {
      TP_THROW(NotImplementedError,
               "sdpa impl=8 (4-warp FP16 WMMA flash) requires dtype=float16 and D=128");
    }
    if ((T & 63) != 0) {
#if defined(USE_ROCM)
      // CDNA: the tail-shape wave32 WMMA prototype is unsafe on a wave64
      // machine, so the GEMM schedule answers every tail instead.
      if (tp_is_cdna_device()) {
        return sdpa_gemm_native<tensorplay::Half>(
            q, k, v, B, H, H, T, T, D, is_causal);
      }
#endif
      constexpr int q_tile = 16;
      dim3 grid((unsigned)(B * H),
                (unsigned)((T + q_tile - 1) / q_tile));
      sdpa_wmma_flash_half_kernel<<<grid, 512, 0,
                                    getCurrentCUDAStream().stream()>>>(
          q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
          v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
          B, H, T, D, scale, is_causal);
      TP_CUDA_CHECK(cudaGetLastError());
      return out;
    }
    static bool shared_memory_configured = false;
    if (!shared_memory_configured) {
#if defined(USE_ROCM)
      // CDNA launches the wave64 MFMA kernel with four 64-lane warps; other
      // AMD targets and CUDA launch the wave32 WMMA kernel.  Both kernels
      // share the same shared-memory descriptor, so a single attribute set
      // covers the active one.
      const bool use_mfma = tp_is_cdna_device();
      const void* flash_4warp_kernel =
          use_mfma
              ? reinterpret_cast<const void*>(&sdpa_mfma_flash_half_4warp_kernel)
              : reinterpret_cast<const void*>(&sdpa_wmma_flash_half_4warp_kernel);
#else
      const void* flash_4warp_kernel =
          reinterpret_cast<const void*>(&sdpa_wmma_flash_half_4warp_kernel);
#endif
      TP_CUDA_CHECK(cudaFuncSetAttribute(
          flash_4warp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(TpWmmaFlashShared))));
      shared_memory_configured = true;
    }
    constexpr int q_tile = 64;
    dim3 grid((unsigned)(B * H),
              (unsigned)((T + q_tile - 1) / q_tile));
#if defined(USE_ROCM)
    const bool use_mfma = tp_is_cdna_device();
    if (use_mfma) {
      sdpa_mfma_flash_half_4warp_kernel<<<
          grid, 256, sizeof(TpWmmaFlashShared),
          getCurrentCUDAStream().stream()>>>(
          q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
          v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
          B, H, T, D, scale, is_causal);
    } else {
      sdpa_wmma_flash_half_4warp_kernel<<<
          grid, 128, sizeof(TpWmmaFlashShared),
          getCurrentCUDAStream().stream()>>>(
          q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
          v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
          B, H, T, D, scale, is_causal);
    }
#else
    sdpa_wmma_flash_half_4warp_kernel<<<
        grid, 128, sizeof(TpWmmaFlashShared),
        getCurrentCUDAStream().stream()>>>(
        q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
        v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
        B, H, T, D, scale, is_causal);
#endif
    TP_CUDA_CHECK(cudaGetLastError());
    return out;
#else
    TP_THROW(NotImplementedError,
             "sdpa impl=8 (4-warp FP16 WMMA flash) requires compute capability 7.0 or newer");
#endif
  } else if (impl == 5 || impl == 6 || impl == 7) {
    bool supported_head_dim = D == 64 || D == 96 || D == 128;
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
    supported_head_dim =
        supported_head_dim || D == 32 || D == 192 || D == 256;
#endif
    const bool wide_flash = dtype == DType::Float32 && (D == 64 || D == 128);
    if ((!wide_flash && dtype != DType::Float16 && dtype != DType::BFloat16) ||
        !supported_head_dim) {
      TP_THROW(NotImplementedError,
               "sdpa impl=5 (aligned WMMA flash) requires dtype=float16/bfloat16 and a supported head dimension");
    }
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
    int major = 0;
    TP_CUDA_CHECK(cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor,
        getCurrentCUDAStream().device_index()));
    if (major >= 8) {
      // Use the native CUTE/CUTLASS aligned path for both full and tail tiles;
      // its internal predicate schedule is also needed by autoregressive decode
      // once T grows past a multiple of 64.
      SdpaFusedLaunch launch;
      // Causal is the window whose right bound is zero with the left unbounded;
      // the launcher reads the mask off the bounds the same way.
      launch.window_right = is_causal ? 0 : -1;
      return std::get<0>(
          sdpa_fused_forward_cuda(q, k, v, launch, scale, /*enable_gqa=*/false));
    }
    if (dtype == DType::Float16) {
      return sdpa_gemm_native<tensorplay::Half>(
          q, k, v, B, H, H, T, T, D, is_causal);
    }
    if (dtype == DType::BFloat16) {
      return sdpa_gemm_native<tensorplay::BFloat16>(
          q, k, v, B, H, H, T, T, D, is_causal);
    }
    return sdpa_gemm_native<float>(q, k, v, B, H, H, T, T, D, is_causal);
#elif defined(USE_ROCM) || !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
#if defined(USE_ROCM)
    // CDNA has no wave32 WMMA instruction; the aligned flash body below is
    // wave32-shaped and unsafe there, so the GEMM schedule answers instead.
    if (tp_is_cdna_device()) {
      if (dtype == DType::Float16) {
        return sdpa_gemm_native<tensorplay::Half>(
            q, k, v, B, H, H, T, T, D, is_causal);
      }
      return sdpa_gemm_native<tensorplay::BFloat16>(
          q, k, v, B, H, H, T, T, D, is_causal);
    }
#endif
    Tensor out = Tensor::empty({B, H, T, D}, dtype, q.device());
    // The native 64x64 schedule deliberately requires the original aligned
    // Llama shape.  Keep the older tail-safe kernel for arbitrary lengths.
    if ((T & 63) != 0) {
      constexpr int q_tile = 16;
      dim3 grid((unsigned)(B * H),
                (unsigned)((T + q_tile - 1) / q_tile));
      sdpa_wmma_flash_half_kernel<<<grid, 512, 0,
                                    getCurrentCUDAStream().stream()>>>(
          q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
          v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
          B, H, T, D, scale, is_causal);
      TP_CUDA_CHECK(cudaGetLastError());
      return out;
    }
    static bool shared_memory_configured = false;
    if (!shared_memory_configured) {
#if defined(USE_ROCM)
      const void* flash_aligned_kernel =
          reinterpret_cast<const void*>(&sdpa_wmma_flash_half_aligned_kernel);
#else
      const void* flash_aligned_kernel =
          reinterpret_cast<const void*>(sdpa_wmma_flash_half_aligned_kernel);
#endif
      TP_CUDA_CHECK(cudaFuncSetAttribute(
          flash_aligned_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(sizeof(TpWmmaFlashAlignedShared))));
      shared_memory_configured = true;
    }
    constexpr int q_tile = 64;
    dim3 grid((unsigned)(B * H),
              (unsigned)((T + q_tile - 1) / q_tile));
    sdpa_wmma_flash_half_aligned_kernel<<<
        grid, 256, sizeof(TpWmmaFlashAlignedShared),
        getCurrentCUDAStream().stream()>>>(
        q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
        v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
        B, H, T, D, scale, is_causal);
    TP_CUDA_CHECK(cudaGetLastError());
    return out;
#else
    TP_THROW(NotImplementedError,
             "sdpa impl=5 (aligned FP16 WMMA flash) requires compute capability 7.0 or newer");
#endif  // TP_HAS_NATIVE_CUTE_FLASH
  } else if (impl == 4) {
#if defined(USE_ROCM) || !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
#if defined(USE_ROCM)
    if (tp_is_cdna_device()) {
      if (dtype != DType::Float16 || D != 128) {
        TP_THROW(NotImplementedError,
                 "sdpa impl=4 (FP16 WMMA flash) requires dtype=float16 and D=128");
      }
      return sdpa_gemm_native<tensorplay::Half>(
          q, k, v, B, H, H, T, T, D, is_causal);
    }
#endif
    Tensor out = Tensor::empty({B, H, T, D}, dtype, q.device());
    if (dtype != DType::Float16 || D != 128) {
      TP_THROW(NotImplementedError,
               "sdpa impl=4 (FP16 WMMA flash) requires dtype=float16 and D=128");
    }
    constexpr int q_tile = 16;
    dim3 grid((unsigned)(B * H),
              (unsigned)((T + q_tile - 1) / q_tile));
    sdpa_wmma_flash_half_kernel<<<grid, 512, 0,
                                  getCurrentCUDAStream().stream()>>>(
        q.data_ptr<tensorplay::Half>(), k.data_ptr<tensorplay::Half>(),
        v.data_ptr<tensorplay::Half>(), out.data_ptr<tensorplay::Half>(),
        B, H, T, D, scale, is_causal);
    TP_CUDA_CHECK(cudaGetLastError());
    return out;
#else
    TP_THROW(NotImplementedError,
             "sdpa impl=4 (FP16 WMMA flash) requires compute capability 7.0 or newer");
#endif
  } else if (impl == 2) {
    if (dtype == DType::Float32) {
      return sdpa_gemm_native<float>(q, k, v, B, H, H, T, T, D, is_causal);
    } else if (dtype == DType::Float16) {
      return sdpa_gemm_native<tensorplay::Half>(
          q, k, v, B, H, H, T, T, D, is_causal);
    } else {
      return sdpa_gemm_native<tensorplay::BFloat16>(
          q, k, v, B, H, H, T, T, D, is_causal);
    }
  } else {
    TP_THROW(RuntimeError, "sdpa: unknown impl " + std::to_string(impl));
  }
}

// The GEMM-backed schedule over a context whose length differs from the
// query's, or over grouped heads -- the two shapes the square entry point
// cannot state.  It materializes the score matrix instead of tiling it, so it is
// what answers a precision the tiled schedule has no tiles for; within a
// precision the tiled schedule is preferred wherever it applies, because it
// never writes the scores out at all.
Tensor sdpa_gemm_cross_cuda(const Tensor& query, const Tensor& key,
                            const Tensor& value, bool is_causal) {
  const Tensor q = query.contiguous();
  const Tensor k = key.contiguous();
  const Tensor v = value.contiguous();
  const int64_t B = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t Hkv = k.size(1);
  const int64_t Tq = q.size(2);
  const int64_t Tkv = k.size(2);
  const int64_t D = q.size(3);
  if (q.dtype() == DType::Float32) {
    return sdpa_gemm_native<float>(q, k, v, B, Hq, Hkv, Tq, Tkv, D, is_causal);
  }
  if (q.dtype() == DType::Float16) {
    return sdpa_gemm_native<tensorplay::Half>(
        q, k, v, B, Hq, Hkv, Tq, Tkv, D, is_causal);
  }
  return sdpa_gemm_native<tensorplay::BFloat16>(
      q, k, v, B, Hq, Hkv, Tq, Tkv, D, is_causal);
}

#if defined(TP_HAS_NATIVE_CUTE_FLASH)
// The fused schedule for a call that carries arguments the square self-
// attention entry point does not take: an explicit score normaliser, grouped
// heads, and a context whose length differs from the query's.  The kernel reads
// all three as launch parameters, so nothing here has to widen a tensor or
// materialise a score matrix; what is left to the caller is only the head
// dimension and the innermost stride, both of which the predicate has already
// The fused entry point for a call carrying what the square self-attention one
// does not: an explicit normaliser, grouped heads, a context whose length
// differs from the query's, a sliding window, or sequences packed end to end.
//
// The schedule vectorises its innermost dimension, so a head axis that is not
// the contiguous one is materialized; every other axis is addressed by the
// caller's real strides and is consumed as given.
//
// A packed batch arrives as (total, heads, dim) with no batch axis at all, so
// it is read as a batch of one whose single sequence is the whole packed run;
Tensor sdpa_fused_extended_cuda(const Tensor& query, const Tensor& key,
                                const Tensor& value, bool is_causal,
                                std::optional<double> scale, bool enable_gqa) {
  SdpaFusedLaunch launch;
  launch.window_right = is_causal ? 0 : -1;
  return std::get<0>(
      sdpa_fused_forward_cuda(query, key, value, launch, scale, enable_gqa));
}
#endif  // TP_HAS_NATIVE_CUTE_FLASH

// The public attention call names a mask, a drop, a scale and grouped heads, and
// the composite is what says what each of them means, for every call alike: a
// caller that named none of them is asking for the same attention, and
// answering it by a different route would make two spellings of one computation
// disagree.  The exception is a call a device schedule can state outright, which
// the selector names, so that a caller arriving here directly is not left paying
// for a score matrix the tiled schedule never materialises.  The predicate is
// the selector's own, so the two cannot drift apart.  The self-attention shape
// with the default normaliser goes to the square entry point, which is also the
// one the matching fused backward hangs off, so a training call keeps the fast
// backward.
Tensor sdpa_kernel_cuda(const Tensor& query, const Tensor& key,
                        const Tensor& value,
                        const std::optional<Tensor>& attn_mask, double dropout_p,
                        bool is_causal, std::optional<double> scale,
                        bool enable_gqa, std::optional<double> softcap) {
  composite::check_softcap_dropout(softcap, dropout_p);
  auto& ctx = globalContext();
  const auto order = ctx.sdpPriorityOrder();
  for (SDPBackend backend : order) {
    if (backend == SDPBackend::flash_attention && ctx.userEnabledFlashSDP()) {
      if (query.dtype() == DType::Float32 && !fp32_tiled_sdp_allowed(ctx)) {
        continue;
      }
      if (composite::softcap_active(softcap)) {
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
        const DType dt = query.dtype();
        const int64_t D = query.dim() == 4 ? query.size(3) : 0;
        const bool native_shape =
            query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
            !attn_mask.has_value() && key.dtype() == dt && value.dtype() == dt &&
            key.size(3) == D && value.size(3) == D &&
            key.size(0) == query.size(0) && value.size(0) == query.size(0) &&
            value.size(1) == key.size(1) &&
            key.size(2) == value.size(2) && query.size(2) > 0 &&
            key.size(2) > 0 && query.size(1) > 0 && key.size(1) > 0 &&
            (((dt == DType::Float16 || dt == DType::BFloat16) &&
              (D == 32 || D == 64 || D == 96 || D == 128 || D == 192 ||
               D == 256)) ||
             (dt == DType::Float32 && (D == 64 || D == 128)));
        const int64_t hq = query.size(1), hk = key.size(1);
        const bool heads_ok =
            enable_gqa ? (hk > 0 && hq % hk == 0) : hq == hk;
        if (native_shape && heads_ok) {
          int major = 0;
          TP_CUDA_CHECK(cudaDeviceGetAttribute(
              &major, cudaDevAttrComputeCapabilityMajor,
              getCurrentCUDAStream().device_index()));
          if (major >= 8) {
            SdpaFusedLaunch launch;
            launch.window_right = is_causal ? 0 : -1;
            launch.causal_diagonal_top_left = true;
            launch.softcap = softcap;
            return std::get<0>(sdpa_fused_forward_cuda(
                query, key, value, launch, scale, enable_gqa));
          }
        }
#endif
        continue;
      }
      switch (composite::fused_sdpa_schedule(query, key, value, attn_mask,
                                             dropout_p, scale, enable_gqa,
                                             is_causal, softcap)) {
        case composite::FusedSdpaSchedule::kSquare:
          return sdpa_kernel_cuda_plain(query, key, value, is_causal,
                                        /*impl=*/0);
        case composite::FusedSdpaSchedule::kTiled:
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
          return sdpa_fused_extended_cuda(query, key, value, is_causal, scale,
                                          enable_gqa);
#elif defined(USE_DCU)
          if (dcu_sdpa::dcu_flash2_can_serve(query, key, value, enable_gqa)) {
            return dcu_sdpa::sdpa_dcu_flash2_forward(
                query, key, value, is_causal, scale, enable_gqa,
                /*lse_out=*/nullptr);
          }
          break;
#else
          break;
#endif
        case composite::FusedSdpaSchedule::kWideTiled:
#if !defined(USE_ROCM)
          return sdpa_wide_tiled_cuda(query, key, value, is_causal);
#else
          break;
#endif
        case composite::FusedSdpaSchedule::kCrossGemm:
          if (query.dtype() == DType::Float32 &&
              ctx.userEnabledMemEfficientSDP()) {
            break;
          }
          return sdpa_gemm_cross_cuda(query, key, value, is_causal);
        case composite::FusedSdpaSchedule::kNone:
          break;
      }
    } else if (backend == SDPBackend::efficient_attention &&
               ctx.userEnabledMemEfficientSDP()) {
      const DType dt = query.dtype();
      const bool has_mask = attn_mask.has_value() && attn_mask->defined();
      const bool valid_4d =
          dropout_p == 0.0 &&
          query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
          key.dtype() == dt && value.dtype() == dt &&
          key.size(0) == query.size(0) && value.size(0) == query.size(0) &&
          value.size(1) == key.size(1) && key.size(2) == value.size(2) &&
          key.size(3) == query.size(3) && value.size(3) == query.size(3) &&
          query.size(0) > 0 && query.size(1) > 0 && key.size(1) > 0 &&
          query.size(2) > 0 && key.size(2) > 0 && query.size(3) > 0;
      if (valid_4d) {
        const int64_t hq = query.size(1), hk = key.size(1);
        const int64_t D = query.size(3);
        const bool heads_ok = enable_gqa ? (hq % hk == 0) : (hq == hk);
        if (heads_ok) {
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
          const bool cute_supported =
              !has_mask &&
              ((dt == DType::Float32 && (D == 64 || D == 128)) ||
               ((dt == DType::Float16 || dt == DType::BFloat16) &&
                (D == 32 || D == 64 || D == 96 || D == 128 || D == 192 ||
                 D == 256)));
          if (cute_supported) {
            int major = 0;
            TP_CUDA_CHECK(cudaDeviceGetAttribute(
                &major, cudaDevAttrComputeCapabilityMajor,
                getCurrentCUDAStream().device_index()));
            if (major >= 8) {
              SdpaFusedLaunch launch;
              launch.window_right = is_causal ? 0 : -1;
              launch.causal_diagonal_top_left = true;
              launch.softcap = softcap;
              return std::get<0>(sdpa_fused_forward_cuda(
                  query, key, value, launch, scale, enable_gqa));
            }
          }
#endif
#if defined(USE_DCU)
          if (!has_mask && !composite::softcap_active(softcap) &&
              dcu_sdpa::dcu_flash2_can_serve(query, key, value, enable_gqa)) {
            return dcu_sdpa::sdpa_dcu_flash2_forward(
                query, key, value, is_causal, scale, enable_gqa,
                /*lse_out=*/nullptr);
          }
#endif
          if (dt == DType::Float32 && D <= 256 && !(is_causal && has_mask)) {
            Fp32MaskDesc mask_desc;
            const bool mask_ok =
                (!has_mask || !composite::softcap_active(softcap)) &&
                resolve_fp32_tiled_mask(attn_mask, query.size(0), hq,
                                        query.size(2), key.size(2),
                                        query.device(), mask_desc);
            if (mask_ok) {
              return std::get<0>(sdpa_fp32_tiled_forward_cuda(
                  query, key, value, is_causal, scale, enable_gqa, softcap,
                  /*compute_lse=*/false, mask_desc));
            }
          }
        }
      }
    } else if (backend == SDPBackend::cudnn_attention &&
               ctx.userEnabledCuDNNSDP()) {
      if (!composite::softcap_active(softcap) &&
          can_use_cudnn_sdpa(query, key, value, attn_mask, dropout_p, is_causal,
                             enable_gqa, /*debug=*/false)) {
        std::optional<Tensor> bias_opt = attn_mask;
        if (bias_opt.has_value() && bias_opt->defined() &&
            bias_opt->dtype() == DType::Bool) {
          bias_opt = composite::ops::where(
              *bias_opt, Tensor::zeros({}, query.dtype(), query.device()),
              Tensor::full({}, Scalar(-std::numeric_limits<double>::infinity()),
                           query.dtype(), query.device()));
        }
        Tensor out, lse, seed, offset;
        if (try_cudnn_sdpa_forward(query, key, value, bias_opt,
                                   /*compute_logsumexp=*/false, dropout_p,
                                   is_causal, scale, out, lse, seed, offset)) {
          return out;
        }
      }
    } else if (backend == SDPBackend::math && ctx.userEnabledMathSDP()) {
      break;
    }
  }
  // The composite answers with the attention and the normalizer it built along
  // the way; only the attention is what was asked for.
  auto [output, logsumexp] = composite::sdpa_math_composite(
      query, key, value, attn_mask, dropout_p, is_causal,
      /*dropout_mask=*/std::nullopt, scale, enable_gqa, softcap);
  (void)logsumexp;
  return output;
}

std::tuple<Tensor, Tensor> sdpa_kernel_cuda_with_lse(
    const Tensor& query, const Tensor& key, const Tensor& value,
    bool is_causal, int64_t impl) {
  if (query.dim() == 4 && value.dim() == 4 && query.numel() == 0) {
    // No query rows: nothing to attend from, and no kernel to launch over
    // an empty grid.
    return std::make_tuple(
        Tensor::empty({query.size(0), query.size(1), query.size(2), value.size(3)},
                      query.dtype(), query.device()),
        Tensor::empty({query.size(0), query.size(1), query.size(2)},
                      DType::Float32, query.device()));
  }
  if (impl == 0 && query.dtype() == DType::Float32 &&
      !fp32_tiled_sdp_allowed(globalContext())) {
    const bool gqa = query.dim() == 4 && key.dim() == 4 &&
                     query.size(1) != key.size(1);
    return composite::sdpa_math_composite(
        query, key, value, /*attn_mask=*/std::nullopt, /*dropout_p=*/0.0,
        is_causal, /*dropout_mask=*/std::nullopt, /*scale=*/std::nullopt,
        /*enable_gqa=*/gqa, /*softcap=*/std::nullopt);
  }
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
  if (impl == 0 && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
      query.size(3) == 32 &&
      (query.dtype() == DType::Float16 || query.dtype() == DType::BFloat16) &&
      query.dtype() == key.dtype() && query.dtype() == value.dtype() &&
      query.size(0) == key.size(0) &&
      key.size(1) > 0 && query.size(1) % key.size(1) == 0 &&
      query.size(2) == key.size(2) && query.size(3) == key.size(3) &&
      static_cast<std::vector<int64_t>>(key.shape()) ==
          static_cast<std::vector<int64_t>>(value.shape())) {
    int major = 0;
    TP_CUDA_CHECK(cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor,
        getCurrentCUDAStream().device_index()));
    if (major >= 8) {
      auto feature_contiguous = [](const Tensor& tensor) {
        return tensor.stride(3) == 1 ? tensor : tensor.contiguous();
      };
      Tensor q = feature_contiguous(query);
      Tensor k = feature_contiguous(key);
      Tensor v = feature_contiguous(value);
      const int64_t D = q.size(3);
      const double s = 1.0 / std::sqrt(static_cast<double>(D));
      Tensor lse;
      SdpaFusedLaunch launch;
      launch.lse_out = &lse;
      launch.window_right = is_causal ? 0 : -1;
      launch.causal_diagonal_top_left = true;
      return sdpa_fused_forward_cuda(q, k, v, launch, s,
                                     /*enable_gqa=*/q.size(1) != k.size(1));
    }
  }
#endif
  // A context of a different length than the query is served here too, by
  // the same schedule the public entry uses: the reduced precisions' tile path
  // carries its own log-sum-exp, and the wide precision writes the same row
  // statistics out of its kernel.
  if (impl == 0 && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
      query.size(2) != key.size(2) && query.size(0) == key.size(0) &&
      key.size(1) > 0 && query.size(1) % key.size(1) == 0 &&
      key.size(1) == value.size(1) &&
      query.size(3) == key.size(3) && key.size(3) == value.size(3) &&
      key.size(2) == value.size(2) &&
      query.dtype() == key.dtype() && key.dtype() == value.dtype()) {
    const DType dtype = query.dtype();
    if (dtype == DType::Float16 || dtype == DType::BFloat16) {
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
      int major = 0;
      TP_CUDA_CHECK(cudaDeviceGetAttribute(
          &major, cudaDevAttrComputeCapabilityMajor,
          getCurrentCUDAStream().device_index()));
      if (major >= 8) {
        const double s = 1.0 / std::sqrt(static_cast<double>(query.size(3)));
        if (!is_causal && query.size(2) == 1 && key.size(2) >= 256 &&
            query.size(0) > 0 && query.size(1) > 0 &&
            query.size(3) > 0 && query.size(3) <= 256 &&
            query.device() == key.device() && query.device() == value.device()) {
          return sdpa_decode_gqa_with_lse_cuda(query, key, value, std::nullopt,
                                               s);
        }
        auto feature_contiguous = [](const Tensor& tensor) {
          return tensor.stride(3) == 1 ? tensor : tensor.contiguous();
        };
        Tensor q = feature_contiguous(query);
        Tensor k = feature_contiguous(key);
        Tensor v = feature_contiguous(value);
        Tensor lse;
        SdpaFusedLaunch launch;
        launch.lse_out = &lse;
        launch.window_right = is_causal ? 0 : -1;
        launch.causal_diagonal_top_left = true;
        return sdpa_fused_forward_cuda(q, k, v, launch, s,
                                       /*enable_gqa=*/q.size(1) != k.size(1));
      }
#endif
    } else if (dtype == DType::Float32 && query.size(1) == key.size(1) &&
               (query.size(3) == 64 || query.size(3) == 128)) {
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
      int major = 0;
      TP_CUDA_CHECK(cudaDeviceGetAttribute(
          &major, cudaDevAttrComputeCapabilityMajor,
          getCurrentCUDAStream().device_index()));
      if (major >= 8) {
        auto feature_contiguous = [](const Tensor& tensor) {
          return tensor.stride(3) == 1 ? tensor : tensor.contiguous();
        };
        Tensor q = feature_contiguous(query);
        Tensor k = feature_contiguous(key);
        Tensor v = feature_contiguous(value);
        const double s = 1.0 / std::sqrt(static_cast<double>(q.size(3)));
        Tensor lse;
        SdpaFusedLaunch launch;
        launch.lse_out = &lse;
        launch.window_right = is_causal ? 0 : -1;
        launch.causal_diagonal_top_left = true;
        return sdpa_fused_forward_cuda(q, k, v, launch, s,
                                       /*enable_gqa=*/false);
      }
#endif
#if !defined(USE_ROCM)
      if (query.size(3) == 128) {
        Tensor lse;
        Tensor output =
            sdpa_wide_tiled_cuda_with_lse(query, key, value, is_causal, lse);
        return {output, lse};
      }
#endif
    }
  }
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
  // The fused schedule writes each row's log-sum-exp as it goes.  A
  // same-length call it serves hands that back, so the backward reads the
  // probabilities off it instead of normalizing every score row again.
  const bool is_reduced =
      query.dtype() == DType::Float16 || query.dtype() == DType::BFloat16;
  const bool flash_head =
      query.dim() == 4 &&
      ((query.dtype() == DType::Float32 &&
        (query.size(3) == 64 || query.size(3) == 128)) ||
       (is_reduced && query.size(3) > 0 && query.size(3) <= 256 &&
        (query.size(3) & 7) == 0));
  if (impl == 0 && flash_head && key.dim() == 4 && value.dim() == 4 &&
      query.dtype() == key.dtype() && key.dtype() == value.dtype() &&
      query.size(0) == key.size(0) &&
      query.size(2) == key.size(2) && query.size(3) == key.size(3) &&
      key.shape() == value.shape() &&
      (is_reduced ? (key.size(1) > 0 && query.size(1) % key.size(1) == 0)
                  : (query.size(1) == key.size(1)))) {
    int major = 0;
    TP_CUDA_CHECK(cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor,
        getCurrentCUDAStream().device_index()));
    if (major >= 8) {
      auto feature_contiguous = [](const Tensor& tensor) {
        return tensor.stride(3) == 1 ? tensor : tensor.contiguous();
      };
      Tensor lse;
      SdpaFusedLaunch launch;
      launch.lse_out = &lse;
      launch.window_right = is_causal ? 0 : -1;
      launch.causal_diagonal_top_left = true;
      return sdpa_fused_forward_cuda(
          feature_contiguous(query), feature_contiguous(key),
          feature_contiguous(value), launch,
          1.0 / std::sqrt(static_cast<double>(query.size(3))),
          /*enable_gqa=*/query.size(1) != key.size(1));
    }
  }
#endif
#if defined(USE_DCU)
  if (impl == 0 && query.dim() == 4 && key.dim() == 4 && value.dim() == 4) {
    const bool gqa = query.size(1) != key.size(1);
    if (dcu_sdpa::dcu_flash2_can_serve(query, key, value, gqa)) {
      Tensor lse;
      Tensor output = dcu_sdpa::sdpa_dcu_flash2_forward(
          query, key, value, is_causal, /*scale_opt=*/std::nullopt, gqa, &lse);
      return {output, lse};
    }
  }
#endif
  if (impl == 0 && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
      (query.dtype() == DType::Float16 || query.dtype() == DType::BFloat16) &&
      can_use_cudnn_sdpa(query, key, value, /*attn_mask=*/std::nullopt,
                         /*dropout_p=*/0.0, is_causal,
                         /*enable_gqa=*/query.size(1) != key.size(1),
                         /*debug=*/false)) {
    Tensor out, lse, seed, offset;
    const double s = 1.0 / std::sqrt(static_cast<double>(query.size(3)));
    if (try_cudnn_sdpa_forward(query, key, value, /*attn_bias=*/std::nullopt,
                               /*compute_logsumexp=*/true, /*dropout_p=*/0.0,
                               is_causal, s, out, lse, seed, offset)) {
      if (lse.dim() == 4 && lse.size(3) == 1) lse = lse.squeeze(3);
      return {out, lse};
    }
  }
  if (impl == 0 && query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
      query.dtype() == DType::Float32 && key.dtype() == DType::Float32 &&
      value.dtype() == DType::Float32 &&
      query.size(0) == key.size(0) && key.size(0) == value.size(0) &&
      key.size(1) > 0 && query.size(1) % key.size(1) == 0 &&
      key.size(1) == value.size(1) &&
      key.size(2) == value.size(2) &&
      query.size(3) == key.size(3) && key.size(3) == value.size(3) &&
      query.size(3) > 0 && query.size(3) <= 256) {
    return sdpa_fp32_tiled_forward_cuda(
        query, key, value, is_causal, /*scale=*/std::nullopt,
        /*enable_gqa=*/query.size(1) != key.size(1), /*softcap=*/std::nullopt,
        /*compute_lse=*/true);
  }
  if (query.dim() == 4 && key.dim() == 4 && query.size(1) != key.size(1)) {
    Tensor output = sdpa_kernel_cuda(
        query, key, value, /*attn_mask=*/std::nullopt, /*dropout_p=*/0.0,
        is_causal, /*scale=*/std::nullopt, /*enable_gqa=*/true,
        /*softcap=*/std::nullopt);
    Tensor lse = Tensor::empty({0}, DType::Float32, query.device());
    return {output, lse};
  }
  Tensor output = sdpa_kernel_cuda_plain(query, key, value, is_causal, impl);
  Tensor lse = Tensor::empty({0}, DType::Float32, query.device());
  return {output, lse};
}

#if defined(TP_HAS_NATIVE_CUTE_FLASH)
// The three contracts below differ in which axis the sequence is on, in what
// the mask is named, and in what else the result carries, but they are the same
// computation and the same schedule.  These helpers say what they share so the
// three bodies stay about their own spelling.

// A negative bound is unbounded, and the kernel decides which mask it is by
// the same rule: unbounded on the left and zero on the right is causal, any
// other pair of finite bounds is a window, and both unbounded is no mask.

// The heads of a batched tensor are the second axis for the kernel and the
// third for two of the three contracts, so a sequence-major caller is read
// through a transpose.  That is a view: the schedule addresses every axis by
// the tensor's own strides, so nothing is copied and only the last axis, which
// the schedule vectorises over, has to be contiguous.
void heads_second(const Tensor& t, bool sequence_major, Tensor* out) {
  *out = sequence_major ? t.transpose(1, 2) : t;
}

bool device_supports_sm80_flash(const Tensor& q) {
  int major = 0;
  const int dev = q.device().index() >= 0
      ? q.device().index()
      : getCurrentCUDAStream().device_index();
  TP_CUDA_CHECK(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  return major >= 8;
}

// Whether the fused schedule can answer this call at all.  Inputs are in the
// heads-second layout the schedule reads: (batch, heads, sequence, dim) for a
// batched call and (total, heads, dim) for a packed one.  Everything it cannot
// answer is answered by the composite instead, in the same body, so a caller
// never has to know which of the two ran.
bool fused_schedule_serves(const Tensor& q, const Tensor& k, const Tensor& v,
                           bool packed, int64_t rank) {
  if (!device_supports_sm80_flash(q)) return false;
  if (packed) {
    if (rank != 3) return false;
  } else if (rank != 4) {
    return false;
  }
  const DType dt = q.dtype();
  if (dt != DType::Float16 && dt != DType::BFloat16) return false;
  if (k.dtype() != dt || v.dtype() != dt) return false;
  const int64_t head_dim = q.size(-1);
  if (head_dim != 32 && head_dim != 64 && head_dim != 96 && head_dim != 128 &&
      head_dim != 192 && head_dim != 256) {
    return false;
  }
  if (k.size(-1) != head_dim || v.size(-1) != head_dim) return false;
  if (v.size(-2) != k.size(-2)) return false;  // value and key share an extent
  if (q.size(-2) == 0 || k.size(-2) == 0) return false;
  // Grouped heads are read as one key head serving a contiguous run of query
  // heads, so the query head count has to be a whole number of runs.  A packed
  // tensor carries the head axis at a fixed position, while a batched one is
  // heads-second and keeps it on the second-last axis.
  const int64_t heads_q = packed ? q.size(1) : q.size(-3);
  const int64_t heads_k = packed ? k.size(1) : k.size(-3);
  const int64_t heads_v = packed ? v.size(1) : v.size(-3);
  if (heads_q == 0 || heads_k == 0 || heads_v != heads_k) return false;
  if (heads_q % heads_k != 0) return false;
  return true;
}

// Whether the fused schedule can answer a paged call: packed query
// (total, heads, dim), a pool of key/value pages (pages, page_size, heads,
// dim) with any positive page_size, and grouped heads a whole number of runs.
// Page sizes that divide the tile width use tile-level page-table walks;
// arbitrary smaller or unaligned page sizes resolve pages per row with direct
// cp.async loads inside the fused schedule.
bool paged_schedule_serves(const Tensor& q, const Tensor& k, const Tensor& v) {
  if (!device_supports_sm80_flash(q)) return false;
  if (q.dim() != 3 || k.dim() != 4 || v.dim() != 4) return false;
  const DType dt = q.dtype();
  if (dt != DType::Float16 && dt != DType::BFloat16) return false;
  if (k.dtype() != dt || v.dtype() != dt) return false;
  const int64_t head_dim = q.size(-1);
  if (head_dim != 32 && head_dim != 64 && head_dim != 96 && head_dim != 128 &&
      head_dim != 192 && head_dim != 256) {
    return false;
  }
  if (k.size(3) != head_dim || v.size(3) != head_dim) return false;
  if (k.size(0) != v.size(0) || k.size(1) != v.size(1) ||
      k.size(2) != v.size(2)) {
    return false;
  }
  if (q.size(0) <= 0 || q.size(1) <= 0 || k.size(0) <= 0 || k.size(1) <= 0 ||
      k.size(2) <= 0) {
    return false;
  }
  if (q.size(1) % k.size(2) != 0) return false;
  return true;
}

// Whether the keys and values carry fewer heads than the query.  None of these
// three contracts names grouped heads, but the head counts say so plainly, and
// reading it here keeps the schedule from being handed a shape it cannot use.
bool heads_are_grouped(const Tensor& q, const Tensor& k, bool packed) {
  const int64_t axis = packed ? 1 : -3;
  return q.size(axis) != k.size(axis);
}

Tensor flash_empty_scalar(const Tensor& like) {
  return Tensor::zeros({}, DType::UInt64, like.device());
}

// The schedule answers with the heads on the second axis, and a packed batch's
// output written straight through the token axis as the table describes it.
// Its constant is already in the layout every contract names -- (batch,
// heads, queries), or (heads, total) when packed -- so only the output moves.
Tensor restore_output(const Tensor& out, bool packed, bool sequence_major,
                      int64_t total, int64_t heads, int64_t dim) {
  if (packed) return out.reshape({total, heads, dim});
  return sequence_major ? out.transpose(1, 2) : out;
}

// `_flash_attention_forward`: batched inputs are (batch, sequence, heads,
// dim); a cumulative-length table means they are packed as (total, heads, dim)
// instead.  The causal flag is the window whose right bound is zero.  What the
// fused schedule cannot express is answered by the composite.
std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> flash_attention_forward_cuda(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& cum_seq_q, const std::optional<Tensor>& cum_seq_k,
    int64_t max_q, int64_t max_k, double dropout_p, bool is_causal,
    bool return_debug_mask, std::optional<double> scale,
    std::optional<int64_t> window_size_left, std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& seqused_k, const std::optional<Tensor>& alibi_slopes,
    const std::optional<Tensor>& block_table, std::optional<int64_t> num_splits,
    std::optional<double> softcap) {
  const bool packed = cum_seq_q.has_value();
  const bool paged = block_table.has_value() && block_table->defined();
  const int64_t left = window_size_left.value_or(-1);
  const int64_t right = is_causal ? 0 : window_size_right.value_or(-1);
  composite::attention::check_dropout(dropout_p, "flash attention");
  composite::check_softcap_dropout(softcap, dropout_p);
  Tensor q, k, v;
  heads_second(query, !packed, &q);
  heads_second(key, !packed, &k);
  heads_second(value, !packed, &v);
  // Head width 256 with dropout keeps the forward and backward RNG contract on
  // the composed path: the fused backward tile needs an even dropout block
  // count, which the 256-wide schedule's 32-column key tile does not offer,
  // so the composed backward must see the mask drawn by the composed forward.
  const bool dropout_on_composed_only =
      dropout_p > 0.0 && query.size(-1) == 256;
  // The paged and prefix-table arguments are read into contiguous int32
  // buffers here and must outlive the launch below, so they live beside it.
  Tensor seqused_c;
  Tensor block_table_c;
  const int32_t* seqused_ptr = nullptr;
  const int32_t* block_table_ptr = nullptr;
  int64_t block_table_stride = 0;
  int64_t page_size = 0;
  int64_t paged_seqs = 0;
  bool paged_ready = false;
  if (paged) {
    if (packed && query.dim() == 3 && key.dim() == 4 && value.dim() == 4 &&
        cum_seq_q->defined() && cum_seq_q->dtype() == DType::Int32 &&
        cum_seq_q->dim() == 1 && cum_seq_q->size(0) >= 2 &&
        cum_seq_q->is_contiguous() &&
        (!cum_seq_k.has_value() || !cum_seq_k->defined() ||
         (cum_seq_k->dtype() == DType::Int32 && cum_seq_k->dim() == 1 &&
          cum_seq_k->size(0) == cum_seq_q->size(0) &&
          cum_seq_k->is_contiguous())) &&
        (block_table->dtype() == DType::Int32 ||
         block_table->dtype() == DType::Int64) && block_table->dim() == 2 &&
        block_table->size(0) == cum_seq_q->size(0) - 1 &&
        block_table->size(1) > 0 && block_table->device() == query.device() &&
        seqused_k.has_value() && seqused_k->defined() &&
        seqused_k->dtype() == DType::Int32 && seqused_k->dim() == 1 &&
        seqused_k->size(0) == block_table->size(0) &&
        seqused_k->device() == query.device() &&
        key.device() == query.device() && value.device() == query.device() &&
        max_q > 0 && max_k > 0 && paged_schedule_serves(q, k, v)) {
      block_table_c = block_table->dtype() == DType::Int32
                          ? block_table->contiguous()
                          : block_table->to(DType::Int32).contiguous();
      seqused_c = seqused_k->contiguous();
      block_table_ptr = block_table_c.data_ptr<int32_t>();
      seqused_ptr = seqused_c.data_ptr<int32_t>();
      block_table_stride = block_table_c.stride(0);
      page_size = key.size(1);
      paged_seqs = block_table_c.size(0);
      paged_ready = true;
    }
  } else if (seqused_k.has_value() && seqused_k->defined()) {
    const int64_t batch_entries =
        packed ? cum_seq_q->size(0) - 1 : query.size(0);
    if (seqused_k->dtype() == DType::Int32 && seqused_k->dim() == 1 &&
        seqused_k->size(0) == batch_entries &&
        seqused_k->device() == query.device()) {
      seqused_c = seqused_k->contiguous();
      seqused_ptr = seqused_c.data_ptr<int32_t>();
    }
  }
  bool servable = false;
  if (!dropout_on_composed_only) {
    if (paged) {
      servable = paged_ready;
    } else if (seqused_k.has_value()) {
      servable = seqused_ptr != nullptr &&
                 (cum_seq_q.has_value() == cum_seq_k.has_value()) &&
                 fused_schedule_serves(q, k, v, packed, query.dim());
    } else {
      servable = (cum_seq_q.has_value() == cum_seq_k.has_value()) &&
                 fused_schedule_serves(q, k, v, packed, query.dim());
    }
  }
  if (!servable) {
    return composite::attention::flash_forward(
        query, key, value, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p,
        is_causal, return_debug_mask, scale, window_size_left, window_size_right,
        seqused_k, alibi_slopes, block_table, num_splits, softcap);
  }
  SdpaFusedLaunch launch;
  launch.window_left = left;
  launch.window_right = right;
  launch.dropout_p = dropout_p;
  launch.softcap = softcap;
  launch.return_debug_mask = return_debug_mask;
  if (alibi_slopes.has_value()) launch.alibi_slopes = &*alibi_slopes;
  if (paged) {
    launch.cu_seqlens_q = cum_seq_q->data_ptr<int32_t>();
    launch.cu_seqlens_k = cum_seq_k.has_value() && cum_seq_k->defined()
                              ? cum_seq_k->data_ptr<int32_t>()
                              : nullptr;
    launch.num_seqs = paged_seqs;
    launch.max_seqlen_q = max_q;
    launch.max_seqlen_k = max_k;
    launch.seqused_k = seqused_ptr;
    launch.block_table = block_table_ptr;
    launch.block_table_batch_stride = block_table_stride;
    launch.page_block_size = page_size;
  } else if (packed) {
    launch.cu_seqlens_q = cum_seq_q->data_ptr<int32_t>();
    launch.cu_seqlens_k = cum_seq_k->data_ptr<int32_t>();
    launch.num_seqs = cum_seq_q->size(0) - 1;
    launch.max_seqlen_q = max_q;
    launch.max_seqlen_k = max_k;
    launch.seqused_k = seqused_ptr;
  } else {
    // The flash contract aligns causal and window bounds, and the linear bias
    // distance, to the bottom-right diagonal.
    launch.causal_diagonal_offset = key.size(1) - query.size(1);
    launch.seqused_k = seqused_ptr;
  }
  Tensor lse, rng_state, debug_mask;
  launch.lse_out = &lse;
  launch.rng_state_out = &rng_state;
  launch.debug_mask_out = &debug_mask;
  // The caller's own count, or none for the split choice to make from the
  // block count.  A packed batch is answered without a cut, so the count is
  // only read on the batched path.
  launch.num_splits = static_cast<int>(num_splits.value_or(0));
  const bool grouped = paged ? (query.size(1) != key.size(2))
                             : heads_are_grouped(q, k, packed);
  Tensor out = std::get<0>(sdpa_fused_forward_cuda(
      q, k, v, launch, scale, grouped));
  out = restore_output(out, packed, /*sequence_major=*/true, query.size(0),
                       query.size(1), value.size(-1));
  return {out, lse, rng_state, flash_empty_scalar(query), debug_mask};
}

// `_cudnn_attention_forward`: batched inputs are head-major and the causal
// flag keeps the keys at or before the query index; a packed call hands its
// tables back unchanged.
std::tuple<Tensor, Tensor, Tensor, Tensor, SymInt, SymInt, Tensor, Tensor,
           Tensor>
cudnn_attention_forward_cuda(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_bias, const std::optional<Tensor>& cum_seq_q,
    const std::optional<Tensor>& cum_seq_k, int64_t max_q, int64_t max_k,
    bool compute_logsumexp, double dropout_p, bool is_causal,
    bool return_debug_mask, std::optional<double> scale,
    const std::optional<Tensor>& seqused_k, const std::optional<Tensor>& block_table) {
  const bool packed = cum_seq_q.has_value();
  if (!packed && !cum_seq_k.has_value() && !seqused_k.has_value() &&
      !block_table.has_value() && !return_debug_mask) {
    Tensor out, lse, seed, offset;
    if (try_cudnn_sdpa_forward(query, key, value, attn_bias, compute_logsumexp,
                               dropout_p, is_causal, scale, out, lse, seed,
                               offset)) {
      if (!seed.defined()) {
        seed = Tensor::zeros({}, DType::Int64, query.device());
      }
      if (!offset.defined()) {
        offset = Tensor::zeros({}, DType::Int64, query.device());
      }
      return {out,
              lse,
              Tensor(),
              Tensor(),
              SymInt(query.size(2)),
              SymInt(key.size(2)),
              seed,
              offset,
              Tensor()};
    }
  }
  const bool paged = block_table.has_value() && block_table->defined();
  Tensor seqused_c;
  Tensor block_table_c;
  const int32_t* seqused_ptr = nullptr;
  const int32_t* block_table_ptr = nullptr;
  int64_t block_table_stride = 0;
  int64_t page_size = 0;
  int64_t paged_seqs = 0;
  bool paged_ready = false;
  if (paged) {
    if (packed && dropout_p == 0.0 && !attn_bias.has_value() &&
        cum_seq_q.has_value() && cum_seq_k.has_value() &&
        query.dim() == 3 && key.dim() == 4 && value.dim() == 4 &&
        cum_seq_q->defined() &&
        cum_seq_q->dtype() == DType::Int32 && cum_seq_q->dim() == 1 &&
        cum_seq_q->size(0) >= 2 && cum_seq_q->is_contiguous() &&
        cum_seq_q->device() == query.device() && cum_seq_k->defined() &&
        cum_seq_k->dtype() == DType::Int32 && cum_seq_k->dim() == 1 &&
        cum_seq_k->size(0) == cum_seq_q->size(0) &&
        cum_seq_k->is_contiguous() &&
        cum_seq_k->device() == query.device() &&
        (block_table->dtype() == DType::Int32 ||
         block_table->dtype() == DType::Int64) &&
        block_table->dim() == 2 &&
        block_table->size(0) == cum_seq_q->size(0) - 1 &&
        block_table->size(1) > 0 && block_table->device() == query.device() &&
        seqused_k.has_value() && seqused_k->defined() &&
        seqused_k->dtype() == DType::Int32 && seqused_k->dim() == 1 &&
        seqused_k->size(0) == block_table->size(0) &&
        seqused_k->device() == query.device() &&
        key.device() == query.device() && value.device() == query.device() &&
        max_q > 0 && max_k > 0 &&
        paged_schedule_serves(query, key, value)) {
      block_table_c = block_table->dtype() == DType::Int32
                          ? block_table->contiguous()
                          : block_table->to(DType::Int32).contiguous();
      seqused_c = seqused_k->contiguous();
      block_table_ptr = block_table_c.data_ptr<int32_t>();
      seqused_ptr = seqused_c.data_ptr<int32_t>();
      block_table_stride = block_table_c.stride(0);
      page_size = key.size(1);
      paged_seqs = block_table_c.size(0);
      paged_ready = true;
    }
  } else if (seqused_k.has_value() && seqused_k->defined()) {
    const int64_t batch_entries =
        packed ? cum_seq_q->size(0) - 1 : query.size(0);
    if (seqused_k->dtype() == DType::Int32 && seqused_k->dim() == 1 &&
        seqused_k->size(0) == batch_entries &&
        seqused_k->device() == query.device()) {
      seqused_c = seqused_k->contiguous();
      seqused_ptr = seqused_c.data_ptr<int32_t>();
    }
  }
  const bool tables_ok =
      !packed ||
      (cum_seq_q.has_value() && cum_seq_q->defined() &&
       cum_seq_k.has_value() && cum_seq_k->defined() &&
       cum_seq_q->dtype() == DType::Int32 &&
       cum_seq_k->dtype() == DType::Int32 && cum_seq_q->dim() == 1 &&
       cum_seq_k->dim() == 1 && cum_seq_q->size(0) >= 2 &&
       cum_seq_q->size(0) == cum_seq_k->size(0) &&
       cum_seq_q->is_contiguous() && cum_seq_k->is_contiguous() &&
       cum_seq_q->device() == query.device() &&
       cum_seq_k->device() == query.device());
  bool servable = false;
  if (paged) {
    servable = paged_ready;
  } else if (dropout_p == 0.0 && !attn_bias.has_value() && tables_ok &&
             cum_seq_k.has_value() == packed &&
             fused_schedule_serves(query, key, value, packed, query.dim())) {
    servable = !seqused_k.has_value() || seqused_ptr != nullptr;
  }
  if (!servable) {
    return composite::attention::cudnn_forward(
        query, key, value, attn_bias, cum_seq_q, cum_seq_k, max_q, max_k,
        compute_logsumexp, dropout_p, is_causal, return_debug_mask, scale,
        seqused_k, block_table);
  }
  SdpaFusedLaunch launch;
  launch.window_left = -1;
  // The cuDNN contract aligns its causal mask to the upper-left corner, which
  // is also the corner its dense path uses; the fused schedule follows that
  // diagonal over batched, packed and paged calls alike.
  launch.window_right = is_causal ? 0 : -1;
  launch.causal_diagonal_top_left = is_causal;
  if (paged) {
    launch.cu_seqlens_q = cum_seq_q->data_ptr<int32_t>();
    launch.cu_seqlens_k = cum_seq_k->data_ptr<int32_t>();
    launch.num_seqs = paged_seqs;
    launch.max_seqlen_q = max_q;
    launch.max_seqlen_k = max_k;
    launch.seqused_k = seqused_ptr;
    launch.block_table = block_table_ptr;
    launch.block_table_batch_stride = block_table_stride;
    launch.page_block_size = page_size;
  } else if (packed) {
    launch.cu_seqlens_q = cum_seq_q->data_ptr<int32_t>();
    launch.cu_seqlens_k = cum_seq_k->data_ptr<int32_t>();
    launch.num_seqs = cum_seq_q->size(0) - 1;
    launch.max_seqlen_q = max_q;
    launch.max_seqlen_k = max_k;
    launch.seqused_k = seqused_ptr;
  } else {
    launch.seqused_k = seqused_ptr;
  }
  Tensor lse;
  if (compute_logsumexp) launch.lse_out = &lse;
  const bool grouped = paged ? (query.size(1) != key.size(2))
                             : heads_are_grouped(query, key, packed);
  Tensor out = std::get<0>(sdpa_fused_forward_cuda(
      query, key, value, launch, scale, grouped));
  out = restore_output(out, packed, /*sequence_major=*/false, query.size(0),
                       query.size(1), value.size(-1));
  if (compute_logsumexp && !packed) lse = lse.unsqueeze(-1);
  return {out,
          lse,
          packed ? *cum_seq_q : Tensor(),
          packed ? *cum_seq_k : Tensor(),
          SymInt(packed ? max_q : query.size(2)),
          SymInt(packed ? max_k : key.size(2)),
          Tensor::zeros({}, DType::Int64, query.device()),
          Tensor::zeros({}, DType::Int64, query.device()),
          Tensor()};
}

// `_efficient_attention_forward`: batched inputs are (batch, sequence, heads,
// dim) like the flash-shaped one, and the mask alignment arrives as a code.
// Its constant is padded to a multiple of 32 queries with positive infinity.
std::tuple<Tensor, Tensor, Tensor, Tensor, SymInt, SymInt>
efficient_attention_forward_cuda(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& bias, const std::optional<Tensor>& cu_seqlens_q,
    const std::optional<Tensor>& cu_seqlens_k,
    std::optional<int64_t> max_seqlen_q, std::optional<int64_t> max_seqlen_k,
    double dropout_p, int64_t custom_mask_type, bool compute_log_sumexp,
    std::optional<double> scale, const std::optional<Tensor>& seqlen_k,
    std::optional<int64_t> window_size) {
  const bool packed = cu_seqlens_q.has_value();
  const bool mask_ok =
      custom_mask_type == composite::attention::kNoCustomMask ||
      custom_mask_type == composite::attention::kCausalFromTopLeft ||
      custom_mask_type == composite::attention::kCausalFromBottomRight;
  // The packed constant is laid out per sequence, which needs the table on the
  // host; only a packed call that does not ask for it is left to the schedule.
  const bool packed_rank_ok = !packed || query.dim() == 3;
  const bool tables_ok =
      !packed || (cu_seqlens_q->defined() && cu_seqlens_k.has_value() &&
                  cu_seqlens_k->defined() &&
                  cu_seqlens_q->dtype() == DType::Int32 &&
                  cu_seqlens_k->dtype() == DType::Int32 &&
                  cu_seqlens_q->dim() == 1 && cu_seqlens_k->dim() == 1 &&
                  cu_seqlens_q->size(0) >= 2 &&
                  cu_seqlens_q->size(0) == cu_seqlens_k->size(0) &&
                  cu_seqlens_q->is_contiguous() &&
                  cu_seqlens_k->is_contiguous() &&
                  cu_seqlens_q->device() == query.device() &&
                  cu_seqlens_k->device() == query.device());
  Tensor q, k, v;
  heads_second(query, !packed, &q);
  heads_second(key, !packed, &k);
  heads_second(value, !packed, &v);
  const bool servable =
      mask_ok && dropout_p == 0.0 && !bias.has_value() &&
      !seqlen_k.has_value() && packed_rank_ok && tables_ok &&
      !(packed && compute_log_sumexp) &&
      cu_seqlens_q.has_value() == cu_seqlens_k.has_value() &&
      fused_schedule_serves(q, k, v, packed, query.dim());
  if (!servable) {
    return composite::attention::efficient_forward(
        query, key, value, bias, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
        max_seqlen_k, dropout_p, custom_mask_type, compute_log_sumexp, scale,
        seqlen_k, window_size);
  }
  const int64_t length_q = packed ? query.size(0) : query.size(1);
  const int64_t length_k = packed ? key.size(0) : key.size(1);
  SdpaFusedLaunch launch;
  const bool causal = custom_mask_type != composite::attention::kNoCustomMask;
  const bool has_window = window_size.has_value() && *window_size > 0;
  // The efficient contract's band keeps only the last ``window_size`` keys at
  // or before its diagonal.  With no mask that diagonal stays at zero; the
  // top-left causal corner also stays at zero, and only the bottom-right one
  // carries the key-minus-query offset.
  launch.window_left = has_window ? *window_size - 1 : -1;
  launch.window_right = causal ? 0 : -1;
  launch.causal_diagonal_top_left =
      custom_mask_type != composite::attention::kCausalFromBottomRight;
  // On a batched call the kernel reads this offset directly; a packed call
  // derives the bottom-right difference from each sequence's own lengths.
  launch.causal_diagonal_offset = length_k - length_q;
  if (packed) {
    launch.cu_seqlens_q = cu_seqlens_q->data_ptr<int32_t>();
    launch.cu_seqlens_k = cu_seqlens_k->data_ptr<int32_t>();
    launch.num_seqs = cu_seqlens_q->size(0) - 1;
    launch.max_seqlen_q = max_seqlen_q.value_or(length_q);
    launch.max_seqlen_k = max_seqlen_k.value_or(length_k);
  }
  Tensor lse;
  if (compute_log_sumexp) launch.lse_out = &lse;
  Tensor out = std::get<0>(sdpa_fused_forward_cuda(
      q, k, v, launch, scale, heads_are_grouped(q, k, packed)));
  out = restore_output(out, packed, /*sequence_major=*/true, query.size(0),
                       query.size(1), value.size(-1));
  const int64_t batch = packed ? cu_seqlens_q->size(0) - 1 : query.size(0);
  const int64_t heads = packed ? query.size(1) : query.size(2);
  if (compute_log_sumexp) {
    Tensor padded = composite::attention::infinite(
        {batch, heads, composite::attention::round_up_32(length_q)},
        DType::Float32, query.device());
    composite::attention::write_rows(padded, 2, 0, lse);
    lse = padded;
  } else {
    lse = Tensor::empty({batch, heads, 0}, DType::Float32, query.device());
  }
  return {out, lse, Tensor::zeros({}, DType::Int64, query.device()),
          Tensor::zeros({}, DType::Int64, query.device()),
          SymInt(packed ? launch.max_seqlen_q : length_q),
          SymInt(packed ? launch.max_seqlen_k : length_k)};
}

// The fused half-precision backward shared by the flash, memory-efficient and
// cuDNN contracts.  The three agree on the head layout and the saved constant;
// what differs is which corner their causal diagonal starts from.  A
// sliding-window band is served as well: the band bounds are handed to the
// local-mask schedule, with a negative side widened to cover the whole run.
std::optional<std::tuple<Tensor, Tensor, Tensor>>
try_flash_attention_backward_cuda(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& out, const Tensor& logsumexp,
    const Tensor& cum_seq_q, const Tensor& cum_seq_k, int64_t max_q,
    int64_t max_k, double dropout_p, bool is_causal, const Tensor& rng_state,
    std::optional<double> scale, std::optional<int64_t> window_size_left,
    std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& alibi_slopes,
    std::optional<double> softcap, bool causal_diagonal_top_left) {
  const bool dropout_active = dropout_p > 0.0;
  const int64_t left = window_size_left.value_or(-1);
  const int64_t right = is_causal ? 0 : window_size_right.value_or(-1);
  const bool causal = left < 0 && right == 0;
  const DType dt = query.dtype();
  const bool cum_packed = cum_seq_q.defined() && cum_seq_k.defined();
  const bool cum_partial = cum_seq_q.defined() != cum_seq_k.defined();
  const bool batched_ok =
      query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
      query.size(3) == key.size(3) && query.size(3) == value.size(3) &&
      key.size(2) > 0 && query.size(2) % key.size(2) == 0 &&
      key.shape() == value.shape() && query.shape() == out.shape() &&
      query.shape() == grad_out.shape() && query.size(0) > 0 &&
      query.size(1) > 0 && query.size(2) > 0 &&
      logsumexp.dim() == 3 &&
      logsumexp.numel() == query.size(0) * query.size(1) * query.size(2);
  const bool packed_ok =
      query.dim() == 3 && key.dim() == 3 && value.dim() == 3 &&
      query.size(2) == key.size(2) && query.size(2) == value.size(2) &&
      key.size(1) > 0 && query.size(1) % key.size(1) == 0 &&
      key.shape() == value.shape() && query.shape() == out.shape() &&
      query.shape() == grad_out.shape() && query.size(0) > 0 &&
      query.size(1) > 0 && key.size(0) > 0 && max_q > 0 && max_k > 0 &&
      cum_seq_q.dtype() == DType::Int32 && cum_seq_k.dtype() == DType::Int32 &&
      cum_seq_q.dim() == 1 && cum_seq_k.dim() == 1 &&
      cum_seq_q.size(0) >= 2 && cum_seq_q.is_contiguous() &&
      cum_seq_k.is_contiguous() &&
      cum_seq_k.size(0) == cum_seq_q.size(0) &&
      logsumexp.dim() == 2 && logsumexp.size(0) == query.size(1) &&
      logsumexp.size(1) == query.size(0);
  const bool fused =
      grad_out.defined() && !cum_partial &&
      (dt == DType::Float16 || dt == DType::BFloat16) && key.dtype() == dt &&
      value.dtype() == dt && grad_out.dtype() == dt && out.dtype() == dt &&
      logsumexp.dtype() == DType::Float32 && logsumexp.is_contiguous() &&
      (cum_packed ? packed_ok : batched_ok);
  if (!fused) return std::nullopt;
  const int64_t head_dim = cum_packed ? query.size(2) : query.size(3);
  int major = 0;
  TP_CUDA_CHECK(cudaDeviceGetAttribute(
      &major, cudaDevAttrComputeCapabilityMajor,
      getCurrentCUDAStream().device_index()));
  if (major < 8 || !flash_bwd_schedule_serves(head_dim) ||
      (dropout_active && head_dim == 256)) {
    return std::nullopt;
  }
  const double s = composite::attention::resolve_scale(scale, head_dim);
  Tensor go, q, k, v, o;
  FlashBwdPackedLayout layout{};
  const FlashBwdPackedLayout* packed_layout = nullptr;
  if (cum_packed) {
    q = query;
    k = key;
    v = value;
    o = out;
    go = grad_out;
    layout.cu_seqlens_q = cum_seq_q.data_ptr<int32_t>();
    layout.cu_seqlens_k = cum_seq_k.data_ptr<int32_t>();
    layout.num_seqs = cum_seq_q.size(0) - 1;
    layout.max_q = max_q;
    layout.max_k = max_k;
    packed_layout = &layout;
  } else {
    go = grad_out.transpose(1, 2);
    q = query.transpose(1, 2);
    k = key.transpose(1, 2);
    v = value.transpose(1, 2);
    o = out.transpose(1, 2);
  }
  std::tuple<Tensor, Tensor, Tensor> grads = sdpa_flash_backward_cute(
      go, q, k, v, o, logsumexp, head_dim, s, dropout_active, causal,
      dropout_active ? dropout_p : 0.0, rng_state, alibi_slopes, softcap,
      packed_layout, causal_diagonal_top_left, left, right);
  if (cum_packed) return grads;
  return std::make_tuple(std::get<0>(grads).transpose(1, 2),
                         std::get<1>(grads).transpose(1, 2),
                         std::get<2>(grads).transpose(1, 2));
}

// Shared fused backward for the public scaled-dot-product entry point.  The
// forward route for fp16/bf16 calls without a mask or dropout is the same
// fused schedule, so recomputing its output and log-sum-exp here is
// deterministic and lets backward read the probabilities from that constant
// without materializing the score matrix.  The public contract aligns causal
// bounds to the upper-left corner, which is the diagonal passed through.
std::optional<std::tuple<Tensor, Tensor, Tensor>> try_sdpa_backward_cuda(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, bool is_causal, std::optional<double> scale,
    bool enable_gqa, std::optional<double> softcap) {
  const DType dt = query.dtype();
  if (dt != DType::Float16 && dt != DType::BFloat16) return std::nullopt;
  if (key.dtype() != dt || value.dtype() != dt || grad_output.dtype() != dt) {
    return std::nullopt;
  }
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4 ||
      grad_output.dim() != 4) {
    return std::nullopt;
  }
  const int64_t B = query.size(0), Hq = query.size(1);
  const int64_t Tq = query.size(2), D = query.size(3);
  const int64_t Hkv = key.size(1), Tk = key.size(2);
  if (B <= 0 || Hq <= 0 || Hkv <= 0 || Tq <= 0 || Tk <= 0 || D <= 0) {
    return std::nullopt;
  }
  if (key.size(0) != B || value.size(0) != B || value.size(1) != Hkv ||
      value.size(2) != Tk || key.size(3) != D || value.size(3) != D) {
    return std::nullopt;
  }
  if (grad_output.size(0) != B || grad_output.size(1) != Hq ||
      grad_output.size(2) != Tq || grad_output.size(3) != D) {
    return std::nullopt;
  }
  if (enable_gqa ? (Hq % Hkv != 0) : (Hq != Hkv)) return std::nullopt;
  if (key.device() != query.device() || value.device() != query.device() ||
      grad_output.device() != query.device()) {
    return std::nullopt;
  }
  if (!flash_bwd_schedule_serves(D)) {
    if (!composite::softcap_active(softcap) &&
        can_use_cudnn_sdpa(query, key, value, std::nullopt, 0.0, is_causal,
                           enable_gqa, /*debug=*/false)) {
      Tensor out, lse, seed, offset, dQ, dK, dV;
      const double s = composite::attention::resolve_scale(scale, D);
      if (try_cudnn_sdpa_forward(query, key, value, std::nullopt,
                                 /*compute_logsumexp=*/true, 0.0, is_causal, s,
                                 out, lse, seed, offset) &&
          try_cudnn_sdpa_backward(grad_output, query, key, value, out, lse,
                                  seed, offset, std::nullopt, 0.0, is_causal, s,
                                  dQ, dK, dV)) {
        return std::make_tuple(std::move(dQ), std::move(dK), std::move(dV));
      }
    }
    return std::nullopt;
  }
  int major = 0;
  TP_CUDA_CHECK(cudaDeviceGetAttribute(
      &major, cudaDevAttrComputeCapabilityMajor,
      getCurrentCUDAStream().device_index()));
  if (major < 8) return std::nullopt;

  SdpaFusedLaunch launch;
  launch.window_right = is_causal ? 0 : -1;
  launch.causal_diagonal_top_left = true;
  launch.softcap = softcap;
  Tensor lse;
  launch.lse_out = &lse;
  Tensor out = std::get<0>(
      sdpa_fused_forward_cuda(query, key, value, launch, scale, enable_gqa));
  if (!composite::softcap_active(softcap) && Tq == 1 && !is_causal &&
      Tk >= 512 && B * Hq >= 256 &&
      can_use_cudnn_sdpa(query, key, value, std::nullopt, 0.0,
                         /*is_causal=*/false, /*enable_gqa=*/enable_gqa,
                         /*debug=*/false)) {
    Tensor dQ, dK, dV;
    if (try_cudnn_sdpa_backward(grad_output, query, key, value, out, lse,
                                Tensor(), Tensor(), std::nullopt, 0.0,
                                /*is_causal=*/false, scale, dQ, dK, dV)) {
      return std::make_tuple(std::move(dQ), std::move(dK), std::move(dV));
    }
  }
  // The shared backward takes the flash/sequence-major layout; the public
  // entry point is head-major, so the operands and the returned gradients are
  // transposed around the call.
  auto fused = try_flash_attention_backward_cuda(
      grad_output.transpose(1, 2), query.transpose(1, 2), key.transpose(1, 2),
      value.transpose(1, 2), out.transpose(1, 2), lse, Tensor(), Tensor(),
      Tq, Tk, 0.0, is_causal, Tensor(), scale, std::nullopt, std::nullopt,
      std::nullopt, softcap, /*causal_diagonal_top_left=*/true);
  if (!fused.has_value()) return std::nullopt;
  return std::make_tuple(std::get<0>(*fused).transpose(1, 2),
                         std::get<1>(*fused).transpose(1, 2),
                         std::get<2>(*fused).transpose(1, 2));
}

// `_flash_attention_backward`: the fused backward serves the half-precision
// self-attention shape -- any head width a schedule exists for, no window but
// the causal one, optional seeded dropout, optional linear bias, and either the
// scale the head width implies or one the caller passes; every other call is
// the composite's.
std::tuple<Tensor, Tensor, Tensor> flash_attention_backward_cuda(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& out, const Tensor& logsumexp,
    const Tensor& cum_seq_q, const Tensor& cum_seq_k, int64_t max_q,
    int64_t max_k, double dropout_p, bool is_causal, const Tensor& rng_state,
    const Tensor& unused, std::optional<double> scale,
    std::optional<int64_t> window_size_left, std::optional<int64_t> window_size_right,
    const std::optional<Tensor>& alibi_slopes,
    std::optional<double> softcap) {
  composite::attention::check_dropout(dropout_p, "flash attention backward");
  composite::check_softcap_dropout(softcap, dropout_p);
  if (dropout_p > 0.0) {
    TP_CHECK(rng_state.defined() &&
                 rng_state.dim() == 1 && rng_state.size(0) == 2 &&
                 rng_state.dtype() == DType::UInt64 &&
                 rng_state.device() == query.device() &&
                 rng_state.is_contiguous(),
             "flash attention backward: dropout needs the saved RNG state as "
             "a contiguous uint64 tensor of shape (2) on the query device");
  }
  auto fused = try_flash_attention_backward_cuda(
      grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q,
      max_k, dropout_p, is_causal, rng_state, scale, window_size_left,
      window_size_right, alibi_slopes, softcap,
      /*causal_diagonal_top_left=*/false);
  if (fused.has_value()) return *fused;
  return composite::attention::flash_backward(
      grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q,
      max_k, dropout_p, is_causal, rng_state, unused, scale, window_size_left,
      window_size_right, alibi_slopes, softcap);
}

// `_efficient_attention_backward`: the memory-efficient contract keeps its
// padded log-sum-exp layout and upper-left causal diagonal.  Calls without a
// bias, dropout or a band reuse the fused backward once the constant is laid
// out the way that schedule reads it.
std::tuple<Tensor, Tensor, Tensor, Tensor> efficient_attention_backward_cuda(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& bias, const Tensor& out,
    const std::optional<Tensor>& cu_seqlens_q,
    const std::optional<Tensor>& cu_seqlens_k, int64_t max_seqlen_q,
    int64_t max_seqlen_k, const Tensor& logsumexp, double dropout_p,
    const Tensor& philox_seed, const Tensor& philox_offset,
    int64_t custom_mask_type, bool bias_requires_grad,
    std::optional<double> scale, std::optional<int64_t> num_splits_key,
    std::optional<int64_t> window_size, bool shared_storage_dqdkdv) {
  if (!grad_out.defined()) {
    return {Tensor(), Tensor(), Tensor(), Tensor()};
  }
  composite::attention::NoGradScope no_grad;
  const bool has_bias = bias.has_value() && bias->defined();
  const bool cum_q = cu_seqlens_q.has_value() && cu_seqlens_q->defined();
  const bool cum_k = cu_seqlens_k.has_value() && cu_seqlens_k->defined();
  const bool mask_ok =
      custom_mask_type == composite::attention::kNoCustomMask ||
      custom_mask_type == composite::attention::kCausalFromTopLeft ||
      custom_mask_type == composite::attention::kCausalFromBottomRight;
  bool eligible = !has_bias && !bias_requires_grad && dropout_p == 0.0 &&
                  mask_ok && (cum_q == cum_k);
  const bool causal = custom_mask_type != composite::attention::kNoCustomMask;
  const bool has_window = window_size.has_value() && *window_size > 0;
  const bool top_left_diagonal =
      custom_mask_type != composite::attention::kCausalFromBottomRight;
  Tensor lse = logsumexp;
  if (eligible && cum_q) {
    // The efficient packed constant is one padded row block per sequence; the
    // fused schedule reads one contiguous [heads, total] run.
    if (query.dim() == 3 && key.dim() == 3 && value.dim() == 3 &&
        out.dim() == 3 && logsumexp.dim() == 3 &&
        cu_seqlens_q->dtype() == DType::Int32 && cu_seqlens_q->dim() == 1 &&
        cu_seqlens_q->is_contiguous() && cu_seqlens_k->dtype() == DType::Int32 &&
        cu_seqlens_k->dim() == 1 && cu_seqlens_k->is_contiguous() &&
        cu_seqlens_k->size(0) == cu_seqlens_q->size(0) &&
        logsumexp.dtype() == DType::Float32 &&
        logsumexp.size(1) == query.size(1) &&
        cu_seqlens_q->size(0) >= 2 &&
        cu_seqlens_q->device() == query.device() &&
        cu_seqlens_k->device() == query.device()) {
      const auto bounds = composite::attention::read_tables(
          *cu_seqlens_q, *cu_seqlens_k);
      if (static_cast<int64_t>(bounds.count()) == logsumexp.size(0)) {
        Tensor packed_lse = Tensor::empty(
            {query.size(1), query.size(0)}, DType::Float32, query.device());
        bool built = true;
        for (size_t seq = 0; seq < bounds.count(); ++seq) {
          const int64_t start = bounds.q[seq];
          const int64_t length = bounds.q[seq + 1] - start;
          if (length < 0 || length > logsumexp.size(2)) {
            built = false;
            break;
          }
          if (length == 0) continue;
          Tensor piece = tpx::ops::select(logsumexp, 0, static_cast<int64_t>(seq));
          piece = tpx::ops::slice(piece, 1, 0, length, 1);
          composite::attention::write_rows(packed_lse, 1, start, piece);
        }
        if (built) {
          lse = packed_lse;
        } else {
          eligible = false;
        }
      } else {
        eligible = false;
      }
    } else {
      eligible = false;
    }
  } else if (eligible) {
    if (query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
        out.dim() == 4 && logsumexp.dim() == 3 &&
        logsumexp.dtype() == DType::Float32 &&
        logsumexp.size(0) == query.size(0) &&
        logsumexp.size(1) == query.size(2) &&
        logsumexp.size(2) >= query.size(1)) {
      lse = tpx::ops::slice(logsumexp, 2, 0, query.size(1), 1).contiguous();
    } else {
      eligible = false;
    }
  }
  if (eligible) {
    Tensor cq = cum_q ? *cu_seqlens_q : Tensor();
    Tensor ck = cum_k ? *cu_seqlens_k : Tensor();
    const int64_t window_left = has_window ? *window_size - 1 : -1;
    const int64_t window_right = causal ? 0 : -1;
    auto fused = try_flash_attention_backward_cuda(
        grad_out, query, key, value, out, lse, cq, ck, max_seqlen_q,
        max_seqlen_k, 0.0, causal, Tensor(), scale,
        std::optional<int64_t>(window_left),
        std::optional<int64_t>(window_right), std::nullopt, std::nullopt,
        top_left_diagonal);
    if (fused.has_value()) {
      return {std::get<0>(*fused), std::get<1>(*fused),
              std::get<2>(*fused), Tensor()};
    }
  }
  return composite::attention::efficient_backward(
      grad_out, query, key, value, bias, out, cu_seqlens_q, cu_seqlens_k,
      max_seqlen_q, max_seqlen_k, logsumexp, dropout_p, philox_seed,
      philox_offset, custom_mask_type, bias_requires_grad, scale,
      num_splits_key, window_size, shared_storage_dqdkdv);
}
#endif  // TP_HAS_NATIVE_CUTE_FLASH

std::tuple<Tensor, Tensor, Tensor> cudnn_attention_backward_cuda(
    const Tensor& grad_out, const Tensor& query, const Tensor& key,
    const Tensor& value, const Tensor& out, const Tensor& logsumexp,
    const Tensor& philox_seed, const Tensor& philox_offset,
    const Tensor& attn_bias, const Tensor& cum_seq_q, const Tensor& cum_seq_k,
    int64_t max_q, int64_t max_k, double dropout_p, bool is_causal,
    std::optional<double> scale) {
  if (grad_out.defined() && !cum_seq_q.defined() && !cum_seq_k.defined()) {
    std::optional<Tensor> bias_opt;
    if (attn_bias.defined()) bias_opt = attn_bias;
    Tensor dQ, dK, dV;
    if (try_cudnn_sdpa_backward(grad_out, query, key, value, out, logsumexp,
                                philox_seed, philox_offset, bias_opt, dropout_p,
                                is_causal, scale, dQ, dK, dV)) {
      return {dQ, dK, dV};
    }
  }
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
  // The cuDNN contract's dense path above uses cuDNN's own graph; packed calls
  // and dense calls whose graph cannot take the shape share the flash
  // schedule's backward, with the cuDNN contract's top-left diagonal.
  if (grad_out.defined() && !attn_bias.defined() && dropout_p == 0.0) {
    const bool item_packed = cum_seq_q.defined() && cum_seq_k.defined();
    if (item_packed) {
      if (query.dim() == 3 && key.dim() == 3 && value.dim() == 3 &&
          out.dim() == 3 && grad_out.dim() == 3 &&
          cum_seq_q.device() == query.device() &&
          cum_seq_k.device() == query.device()) {
        auto fused = try_flash_attention_backward_cuda(
            grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k,
            max_q, max_k, 0.0, is_causal, Tensor(), scale, std::nullopt,
            std::nullopt, std::nullopt, std::nullopt,
            /*causal_diagonal_top_left=*/true);
        if (fused.has_value()) return *fused;
      }
    } else if (query.dim() == 4 && key.dim() == 4 && value.dim() == 4 &&
               out.dim() == 4 && grad_out.dim() == 4 &&
               query.size(0) == key.size(0) && query.size(0) == value.size(0) &&
               query.size(0) == out.size(0) &&
               query.size(0) == grad_out.size(0) &&
               query.size(3) == key.size(3) && query.size(3) == value.size(3) &&
               query.size(3) == out.size(3) &&
               query.size(3) == grad_out.size(3) &&
               query.size(1) == out.size(1) &&
               query.size(1) == grad_out.size(1) &&
               key.size(1) == value.size(1) && logsumexp.dim() >= 3 &&
               logsumexp.dim() <= 4 &&
               logsumexp.size(0) == query.size(0) &&
               logsumexp.size(1) == query.size(1) &&
               logsumexp.size(2) == query.size(2)) {
      Tensor lse = logsumexp;
      if (lse.dim() == 4) {
        if (lse.size(3) != 1) lse = Tensor();
        else lse = lse.squeeze(3);
      }
      if (lse.defined()) {
        lse = lse.contiguous();
        auto fused = try_flash_attention_backward_cuda(
            grad_out.transpose(1, 2), query.transpose(1, 2),
            key.transpose(1, 2), value.transpose(1, 2), out.transpose(1, 2),
            lse, Tensor(), Tensor(), max_q, max_k, 0.0, is_causal, Tensor(),
            scale, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
            /*causal_diagonal_top_left=*/true);
        if (fused.has_value()) {
          return {std::get<0>(*fused).transpose(1, 2),
                  std::get<1>(*fused).transpose(1, 2),
                  std::get<2>(*fused).transpose(1, 2)};
        }
      }
    }
  }
#endif
  return composite::attention::cudnn_backward(
      grad_out, query, key, value, out, logsumexp, philox_seed, philox_offset,
      attn_bias, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p, is_causal,
      scale);
}

// Dispatcher-level primitives for the MoE grouped-GEMM composite (defined in
// TPXOpsGenerated.cpp; declared locally because tpx headers are not visible
// below the p10 layer -- same pattern as Einsum.cpp).
}  // namespace (anonymous kernels end here)


// Reopen at global scope so the declarations land in the REAL
// tensorplay::tpx::ops (defined in TPXOpsGenerated.cpp); declaring them
// under tensorplay::cuda::tensorplay would shadow the namespace and break
// both lookup and linkage.
}  // namespace cuda

}  // namespace tensorplay

namespace tensorplay {
namespace cuda {


TENSORPLAY_LIBRARY_IMPL(CUDA, AttentionKernels) {
  m.impl("scaled_dot_product_attention", sdpa_kernel_cuda);
  m.impl("scaled_dot_product_attention_backward", sdpa_backward_kernel_cuda);
  m.impl("_scaled_dot_product_attention_with_lse", sdpa_kernel_cuda_with_lse);
  m.impl("_scaled_dot_product_attention_backward_with_lse",
         sdpa_backward_kernel_cuda_with_lse);
#if defined(TP_HAS_NATIVE_CUTE_FLASH)
  // These three carry a mask, a window, grouped heads or a packed batch that
  // the plain entry point does not take.  Each answers from the fused schedule
  // when that schedule can express the call and from the composite otherwise,
  // so a caller gets one answer either way and never has to know which ran.
  m.impl("_flash_attention_forward", flash_attention_forward_cuda);
  m.impl("_cudnn_attention_forward", cudnn_attention_forward_cuda);
  m.impl("_efficient_attention_forward", efficient_attention_forward_cuda);
  m.impl("_flash_attention_backward", flash_attention_backward_cuda);
  m.impl("_efficient_attention_backward", efficient_attention_backward_cuda);
#endif
  m.impl("_cudnn_attention_backward", cudnn_attention_backward_cuda);
}

} // namespace cuda
} // namespace tensorplay
