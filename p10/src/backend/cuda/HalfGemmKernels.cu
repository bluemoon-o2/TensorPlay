// Half-precision GEMV for memory-bound skinny products: one output axis of
// size 1 (matrix @ vector) or a small activation batch (up to 8 rows) against
// a large output axis.  The classic BLAS GEMM entry routes these shapes to
// tile kernels sized for square workloads and measures two orders of
// magnitude below the copy bandwidth on integrated GPUs, so these shapes run
// through dedicated kernels here:
//
//   rows kernel  - weight rows contiguous (row-major (rows, K) storage):
//                  out[b, n] = alpha * dot(w[n, :], x[b, :]) + beta * out[b, n]
//                  One block per output row; lanes stride over 16-byte
//                  packets (8 storage values) of weights and activations,
//                  accumulate in fp32, and the block is reduced through wave
//                  shuffles plus a shared-memory pass.  Reduction lengths
//                  that do not pack into whole packets run through a
//                  scalar-load variant of the same schedule.
//
//   cols kernel  - weight columns strided (row-major (K, N) storage, the
//                  reduction walks the non-contiguous axis):
//                  out[b, n] = alpha * dot(x[b, :], mat[:, n]) + beta * out[b, n]
//                  One thread per output column; at each reduction step the
//                  warp reads N-consecutive values (coalesced), and four
//                  independent fp32 accumulators per column break the
//                  dependent fma chain.
//
// The fp32-accumulate contract matches the BLAS entry's compute type for
// reduced-precision inputs (alpha/beta applied in fp32, result stored once).

#include "CudaGemm.h"
#include "CUDARuntime.h"
#include "DType.h"
#include "Exception.h"
#include "Half.h"
#include "BFloat16.h"
#include "StreamingAccess.cuh"
#include "Tensor.h"

#include <cuda_runtime.h>
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <cstdint>

namespace tensorplay {
namespace cuda {

namespace {

constexpr int kHalfGemvThreads = 256;
constexpr int kHalfGemvMaxBatch = 8;

// Wave width is probed on the host once and passed as a kernel argument.
inline int half_gemv_wave_size() {
    static int wave = []() {
        int dev = 0, lanes = 32;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&lanes, cudaDevAttrWarpSize, dev);
        return lanes > 0 ? lanes : 32;
    }();
    return wave;
}

// Epilogue store.  When beta is zero the prior contents of the output are
// ignored by contract (they may be uninitialized arbitrary bits, including
// NaN patterns, which would poison the result through 0 * NaN), so the old
// value is folded in only when beta is non-zero.
template <typename storage_t>
__device__ __forceinline__ void half_gemv_store(storage_t* o, float total,
                                                float alpha, float beta) {
    const float base = (beta == 0.f) ? 0.f : static_cast<float>(*o);
    *o = storage_t(alpha * total + beta * base);
}

// Block-wide reduction of up to kHalfGemvMaxBatch accumulators at once.
// Wave partials for every batch item land in shared memory behind a single
// barrier, the first wave folds them, and one trailing barrier publishes the
// results in scratch[0 .. batch-1] -- two barriers total instead of two per
// batch item.  The caller must not touch acc[] afterwards.
template <int HW_WAVE>
__device__ __forceinline__ void half_gemv_block_sum_batch(
    float* acc, int batch, float* scratch) {
    constexpr int kNumWaves = kHalfGemvThreads / HW_WAVE;
    const int lane = static_cast<int>(threadIdx.x) & (HW_WAVE - 1);
    const int wid = static_cast<int>(threadIdx.x) / HW_WAVE;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU)
    constexpr unsigned long long kMask =
        HW_WAVE == 64 ? 0xffffffffffffffffull : 0xffffffffull;
#endif
#pragma unroll
    for (int offset = HW_WAVE / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int b = 0; b < kHalfGemvMaxBatch; ++b) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM) || defined(USE_DCU)
            if (b < batch) acc[b] += __shfl_xor(acc[b], offset, HW_WAVE);
#else
            if (b < batch) acc[b] += __shfl_xor_sync(kMask, acc[b], offset, HW_WAVE);
#endif
        }
    }
    if (lane == 0) {
        for (int b = 0; b < batch; ++b) {
            scratch[wid * kHalfGemvMaxBatch + b] = acc[b];
        }
    }
    __syncthreads();
    // Second pass: fold the per-wave partials.  Slot [0*MAXB + b] is
    // overwritten with the total for item b; all reads for item b happen
    // before the write through the first shuffle of the reduction chain.
    if (wid == 0) {
        for (int b = 0; b < batch; ++b) {
            float value = (lane < kNumWaves)
                              ? scratch[lane * kHalfGemvMaxBatch + b]
                              : 0.f;
#pragma unroll
            for (int offset = HW_WAVE / 2; offset > 0; offset /= 2) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM) || defined(USE_DCU)
                value += __shfl_xor(value, offset, HW_WAVE);
#else
                value += __shfl_xor_sync(kMask, value, offset, HW_WAVE);
#endif
            }
            if (lane == 0) scratch[b] = value;
        }
    }
    __syncthreads();
}

#define TP_HALF_GEMV_BLOCK_SUM(acc, batch, scratch, wave_size)           \
    (wave_size == 64                                                     \
         ? half_gemv_block_sum_batch<64>(acc, batch, scratch)            \
         : half_gemv_block_sum_batch<32>(acc, batch, scratch))

template <typename storage_t>
__device__ __forceinline__ float dot_u4_f32(uint4 wp, uint4 xp, float acc) {
    const storage_t* wv = reinterpret_cast<const storage_t*>(&wp);
    const storage_t* xv = reinterpret_cast<const storage_t*>(&xp);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc = fmaf(static_cast<float>(wv[e]), static_cast<float>(xv[e]), acc);
    }
    return acc;
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
template <>
__device__ __forceinline__ float dot_u4_f32<Half>(uint4 wp, uint4 xp, float acc) {
    const __half2* w2 = reinterpret_cast<const __half2*>(&wp);
    const __half2* x2 = reinterpret_cast<const __half2*>(&xp);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __half22float2(w2[i]);
        const float2 xf = __half22float2(x2[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

template <>
__device__ __forceinline__ float dot_u4_f32<BFloat16>(uint4 wp, uint4 xp, float acc) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xp);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(w2[i]);
        const float2 xf = __bfloat1622float2(x2[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}
#endif

// Rows kernel: one block per weight row; K must be a multiple of 8 so every
// row base stays 16-byte aligned (gated by the host launcher).
template <typename storage_t, bool HAS_BIAS = false>
__global__ void __launch_bounds__(kHalfGemvThreads)
half_gemv_rows_kernel(storage_t* __restrict__ out,
                      const storage_t* __restrict__ w,
                      const storage_t* __restrict__ x,
                      int64_t K, int64_t rows, int batch,
                      float alpha, float beta, int wave_size,
                      const storage_t* __restrict__ bias = nullptr) {
    __shared__ float scratch[kHalfGemvThreads / 32 * kHalfGemvMaxBatch];
    const int64_t n = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    const uint4* w_row = reinterpret_cast<const uint4*>(w + n * K);
    const int64_t npackets = K / 8;

    float acc[kHalfGemvMaxBatch];
#pragma unroll
    for (int b = 0; b < kHalfGemvMaxBatch; ++b) acc[b] = 0.f;

    if (batch == 1) {
        const uint4* x_row = reinterpret_cast<const uint4*>(x);
        // Two packets in flight per lane keep an independent fma chain
        // running while the loads for the next stride are outstanding.
        int64_t p = tid;
        for (; p + nthreads < npackets; p += 2 * nthreads) {
            const uint4 wp0 = tp_ldcs(w_row + p);
            const uint4 xp0 = x_row[p];
            const uint4 wp1 = tp_ldcs(w_row + p + nthreads);
            const uint4 xp1 = x_row[p + nthreads];
            acc[0] = dot_u4_f32<storage_t>(wp0, xp0, acc[0]);
            acc[1] = dot_u4_f32<storage_t>(wp1, xp1, acc[1]);
        }
        for (; p < npackets; p += nthreads) {
            const uint4 wp = tp_ldcs(w_row + p);
            const uint4 xp = x_row[p];
            acc[0] = dot_u4_f32<storage_t>(wp, xp, acc[0]);
        }
        acc[0] += acc[1];
        TP_HALF_GEMV_BLOCK_SUM(acc, 1, scratch, wave_size);
        if (tid == 0) {
            if (HAS_BIAS) {
                out[n] = storage_t(alpha * scratch[0] +
                                   static_cast<float>(bias[n]));
            } else {
                half_gemv_store<storage_t>(out + n, scratch[0], alpha, beta);
            }
        }
        return;
    }

    for (int64_t p = tid; p < npackets; p += nthreads) {
        const uint4 wp = tp_ldcs(w_row + p);
        for (int b = 0; b < batch; ++b) {
            const uint4 xp =
                reinterpret_cast<const uint4*>(x + static_cast<int64_t>(b) * K)[p];
            acc[b] = dot_u4_f32<storage_t>(wp, xp, acc[b]);
        }
    }
    TP_HALF_GEMV_BLOCK_SUM(acc, batch, scratch, wave_size);
    if (tid == 0) {
        for (int b = 0; b < batch; ++b) {
            half_gemv_store<storage_t>(
                out + static_cast<int64_t>(b) * rows + n, scratch[b], alpha,
                beta);
        }
    }
}

// Scalar-load variant of the rows schedule for reduction lengths that do not
// pack into whole 16-byte packets (K < 8 or K not a multiple of 8): identical
// block-per-row decomposition and fp32 accumulate, unit-stride element walk,
// no alignment requirement.
template <typename storage_t, bool HAS_BIAS = false>
__global__ void __launch_bounds__(kHalfGemvThreads)
half_gemv_rows_generic_kernel(storage_t* __restrict__ out,
                              const storage_t* __restrict__ w,
                              const storage_t* __restrict__ x,
                              int64_t K, int64_t rows, int batch,
                              float alpha, float beta, int wave_size,
                              const storage_t* __restrict__ bias = nullptr) {
    __shared__ float scratch[kHalfGemvThreads / 32 * kHalfGemvMaxBatch];
    const int64_t n = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    const storage_t* w_row = w + n * K;

    float acc[kHalfGemvMaxBatch];
#pragma unroll
    for (int b = 0; b < kHalfGemvMaxBatch; ++b) acc[b] = 0.f;

    if (batch == 1) {
        int64_t k = tid;
        for (; k + nthreads < K; k += 2 * nthreads) {
            acc[0] = fmaf(static_cast<float>(w_row[k]),
                          static_cast<float>(x[k]), acc[0]);
            acc[1] = fmaf(static_cast<float>(w_row[k + nthreads]),
                          static_cast<float>(x[k + nthreads]), acc[1]);
        }
        for (; k < K; k += nthreads) {
            acc[0] = fmaf(static_cast<float>(w_row[k]),
                          static_cast<float>(x[k]), acc[0]);
        }
        acc[0] += acc[1];
        TP_HALF_GEMV_BLOCK_SUM(acc, 1, scratch, wave_size);
        if (tid == 0) {
            if (HAS_BIAS) {
                out[n] = storage_t(alpha * scratch[0] +
                                   static_cast<float>(bias[n]));
            } else {
                half_gemv_store<storage_t>(out + n, scratch[0], alpha, beta);
            }
        }
        return;
    }

    for (int64_t k = tid; k < K; k += nthreads) {
        const float wv = static_cast<float>(w_row[k]);
        for (int b = 0; b < batch; ++b) {
            acc[b] = fmaf(wv,
                          static_cast<float>(
                              x[static_cast<int64_t>(b) * K + k]),
                          acc[b]);
        }
    }
    TP_HALF_GEMV_BLOCK_SUM(acc, batch, scratch, wave_size);
    if (tid == 0) {
        for (int b = 0; b < batch; ++b) {
            half_gemv_store<storage_t>(
                out + static_cast<int64_t>(b) * rows + n, scratch[b], alpha,
                beta);
        }
    }
}

// Cols kernel: one thread per output column; four partial accumulators per
// activation row keep the fma chains independent across the reduction walk.
template <typename storage_t>
__global__ void __launch_bounds__(kHalfGemvThreads)
half_gemv_cols_kernel(storage_t* __restrict__ out,
                      const storage_t* __restrict__ mat,
                      const storage_t* __restrict__ x,
                      int64_t K, int64_t N, int batch,
                      float alpha, float beta) {
    const int64_t col =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= N) return;

    float acc[kHalfGemvMaxBatch][4];
    for (int b = 0; b < batch; ++b) {
        acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
    }
    int64_t k = 0;
    for (; k + 4 <= K; k += 4) {
        const float m0 = static_cast<float>(mat[(k + 0) * N + col]);
        const float m1 = static_cast<float>(mat[(k + 1) * N + col]);
        const float m2 = static_cast<float>(mat[(k + 2) * N + col]);
        const float m3 = static_cast<float>(mat[(k + 3) * N + col]);
        for (int b = 0; b < batch; ++b) {
            const storage_t* xr = x + static_cast<int64_t>(b) * K + k;
            acc[b][0] = fmaf(static_cast<float>(xr[0]), m0, acc[b][0]);
            acc[b][1] = fmaf(static_cast<float>(xr[1]), m1, acc[b][1]);
            acc[b][2] = fmaf(static_cast<float>(xr[2]), m2, acc[b][2]);
            acc[b][3] = fmaf(static_cast<float>(xr[3]), m3, acc[b][3]);
        }
    }
    for (; k < K; ++k) {
        const float m = static_cast<float>(mat[k * N + col]);
        for (int b = 0; b < batch; ++b) {
            acc[b][0] = fmaf(static_cast<float>(x[b * K + k]), m, acc[b][0]);
        }
    }
    for (int b = 0; b < batch; ++b) {
        const float total = (acc[b][0] + acc[b][1]) + (acc[b][2] + acc[b][3]);
        half_gemv_store<storage_t>(out + static_cast<int64_t>(b) * N + col,
                                   total, alpha, beta);
    }
}

template <typename storage_t, typename VectorT>
__device__ __forceinline__ void fma_vec_f32(float* acc, float x, VectorT m);

template <>
__device__ __forceinline__ void fma_vec_f32<float, float4>(
    float* acc, float x, float4 m) {
    acc[0] = fmaf(x, m.x, acc[0]);
    acc[1] = fmaf(x, m.y, acc[1]);
    acc[2] = fmaf(x, m.z, acc[2]);
    acc[3] = fmaf(x, m.w, acc[3]);
}

template <>
__device__ __forceinline__ void fma_vec_f32<Half, uint4>(
    float* acc, float x, uint4 m) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
    const __half2* p = reinterpret_cast<const __half2*>(&m);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(p[i]);
        acc[2 * i] = fmaf(x, f.x, acc[2 * i]);
        acc[2 * i + 1] = fmaf(x, f.y, acc[2 * i + 1]);
    }
#else
    const Half* p = reinterpret_cast<const Half*>(&m);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc[e] = fmaf(x, static_cast<float>(p[e]), acc[e]);
    }
#endif
}

template <>
__device__ __forceinline__ void fma_vec_f32<BFloat16, uint4>(
    float* acc, float x, uint4 m) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&m);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        acc[2 * i] = fmaf(x, f.x, acc[2 * i]);
        acc[2 * i + 1] = fmaf(x, f.y, acc[2 * i + 1]);
    }
#else
    const BFloat16* p = reinterpret_cast<const BFloat16*>(&m);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc[e] = fmaf(x, static_cast<float>(p[e]), acc[e]);
    }
#endif
}

template <typename storage_t, typename VectorT, int VecElems>
__device__ __forceinline__ void store_vec_f32(
    VectorT* dst, const float* total, float alpha, float beta) {
    VectorT out_v;
    storage_t* out_s = reinterpret_cast<storage_t*>(&out_v);
    if (beta == 0.f) {
#pragma unroll
        for (int e = 0; e < VecElems; ++e) {
            out_s[e] = storage_t(alpha * total[e]);
        }
    } else {
        const VectorT old_v = *dst;
        const storage_t* old_s = reinterpret_cast<const storage_t*>(&old_v);
#pragma unroll
        for (int e = 0; e < VecElems; ++e) {
            out_s[e] = storage_t(alpha * total[e] +
                                 beta * static_cast<float>(old_s[e]));
        }
    }
    *dst = out_v;
}

template <typename storage_t, typename VectorT, int VecElems>
__device__ __forceinline__ void store_vec_bias_f32(
    VectorT* dst, const float* total, float alpha, VectorT bias_v) {
    VectorT out_v;
    storage_t* out_s = reinterpret_cast<storage_t*>(&out_v);
    const storage_t* bias_s = reinterpret_cast<const storage_t*>(&bias_v);
#pragma unroll
    for (int e = 0; e < VecElems; ++e) {
        out_s[e] = storage_t(alpha * total[e] + static_cast<float>(bias_s[e]));
    }
    *dst = out_v;
}

template <typename storage_t>
__device__ __forceinline__ float ldg_elem_f32(const storage_t* p) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU)
    return static_cast<float>(*p);
#else
    return static_cast<float>(*p);
#endif
}

// Coalesced vectorized column-strided GEMV (and batched M=1 GEMV):
// Each thread reads one 16-byte packet along contiguous N using streaming
// loads, while TY threads split the K reduction inside one CTA and reduce
// via warp shuffles plus 1 KiB of shared memory (single kernel, deterministic,
// zero workspace, no atomicAdd).  TX * sizeof(VectorT) is 64 B or 128 B
// (exact 32-byte sectors), so memory reads remain fully coalesced.
template <typename storage_t, typename VectorT, int VecElems, int TX, int TY,
          bool HAS_BIAS = false>
__global__ void __launch_bounds__(TX * TY)
gemv_cols_vec_m1_kernel(storage_t* __restrict__ out,
                        const storage_t* __restrict__ mat,
                        const storage_t* __restrict__ x,
                        int64_t K, int64_t nvec,
                        long long stride_a, long long stride_b,
                        long long stride_c,
                        float alpha, float beta,
                        const storage_t* __restrict__ bias = nullptr) {
    static_assert((TX * TY) % 32 == 0, "block size must be a warp multiple");
    static_assert((TX & (TX - 1)) == 0 && TX <= 16, "TX must be power of two <= 16");
    constexpr int kWarps = (TX * TY) / 32;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU)
    constexpr unsigned int kMask = 0xffffffffu;
#endif
    __shared__ float smem[kWarps][TX][VecElems];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & (TX - 1);
    const int ty = tid / TX;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t vec_col = static_cast<int64_t>(blockIdx.x) * TX + tx;
    const bool col_ok = vec_col < nvec;

    const int64_t batch_idx = static_cast<int64_t>(blockIdx.y);
    const storage_t* x_b = x + batch_idx * stride_a;
    const VectorT* mat_b = reinterpret_cast<const VectorT*>(mat + batch_idx * stride_b);
    VectorT* out_b = reinterpret_cast<VectorT*>(out + batch_idx * stride_c);

    float acc[VecElems];
#pragma unroll
    for (int e = 0; e < VecElems; ++e) acc[e] = 0.f;

    if (col_ok) {
        const VectorT* col_ptr = mat_b + vec_col;
        int64_t k = ty;
        for (; k + 3 * TY < K; k += 4 * TY) {
            const VectorT m0 = tp_ldcs(col_ptr + k * nvec);
            const VectorT m1 = tp_ldcs(col_ptr + (k + TY) * nvec);
            const VectorT m2 = tp_ldcs(col_ptr + (k + 2 * TY) * nvec);
            const VectorT m3 = tp_ldcs(col_ptr + (k + 3 * TY) * nvec);
            const float x0 = ldg_elem_f32(x_b + k);
            const float x1 = ldg_elem_f32(x_b + k + TY);
            const float x2 = ldg_elem_f32(x_b + k + 2 * TY);
            const float x3 = ldg_elem_f32(x_b + k + 3 * TY);
            fma_vec_f32<storage_t, VectorT>(acc, x0, m0);
            fma_vec_f32<storage_t, VectorT>(acc, x1, m1);
            fma_vec_f32<storage_t, VectorT>(acc, x2, m2);
            fma_vec_f32<storage_t, VectorT>(acc, x3, m3);
        }
        for (; k < K; k += TY) {
            const VectorT m0 = tp_ldcs(col_ptr + k * nvec);
            const float x0 = ldg_elem_f32(x_b + k);
            fma_vec_f32<storage_t, VectorT>(acc, x0, m0);
        }
    }

#pragma unroll
    for (int offset = 16; offset >= TX; offset >>= 1) {
#pragma unroll
        for (int e = 0; e < VecElems; ++e) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM) || defined(USE_DCU)
            acc[e] += __shfl_down(acc[e], offset, 32);
#else
            acc[e] += __shfl_down_sync(kMask, acc[e], offset, 32);
#endif
        }
    }
    if (lane < TX) {
#pragma unroll
        for (int e = 0; e < VecElems; ++e) {
            smem[wid][lane][e] = acc[e];
        }
    }
    __syncthreads();
    if (wid == 0 && lane < TX && col_ok) {
        float total[VecElems];
#pragma unroll
        for (int e = 0; e < VecElems; ++e) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                s += smem[w][lane][e];
            }
            total[e] = s;
        }
        if (HAS_BIAS) {
            const VectorT* bias_v = reinterpret_cast<const VectorT*>(bias);
            store_vec_bias_f32<storage_t, VectorT, VecElems>(
                out_b + vec_col, total, alpha, bias_v[vec_col]);
        } else {
            store_vec_f32<storage_t, VectorT, VecElems>(
                out_b + vec_col, total, alpha, beta);
        }
    }
}

inline bool has_storage_alias(const Tensor& dst, const Tensor& src) {
    const auto& dst_impl = dst.unsafeGetTensorImpl();
    const auto& src_impl = src.unsafeGetTensorImpl();
    return dst_impl && dst_impl->storage().defined() &&
           src_impl && src_impl->storage().defined() &&
           dst_impl->storage().data() == src_impl->storage().data();
}

inline bool bias_ok_for_m1(const Tensor& bias, const Tensor& self,
                           const Tensor& other, const Tensor& result,
                           int64_t N) {
    const bool shape_ok =
        (bias.dim() == 1 && bias.size(0) == N) ||
        (bias.dim() == 2 && bias.size(0) == 1 && bias.size(1) == N);
    if (!shape_ok || !bias.is_contiguous()) return false;
    if (bias.dtype() != self.dtype() || bias.device() != self.device()) {
        return false;
    }
    if (has_storage_alias(result, self) || has_storage_alias(result, other) ||
        has_storage_alias(result, bias)) {
        return false;
    }
    return true;
}

inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

template <typename storage_t>
void launch_half_gemv_rows(const Tensor& w, const Tensor& x, Tensor& out,
                           int64_t K, int64_t rows, int batch, double alpha,
                           double beta, cudaStream_t stream) {
    const int wave = half_gemv_wave_size();
    half_gemv_rows_kernel<storage_t>
        <<<static_cast<unsigned>(rows), kHalfGemvThreads, 0, stream>>>(
            out.data_ptr<storage_t>(), w.data_ptr<storage_t>(),
            x.data_ptr<storage_t>(), K, rows, batch,
            static_cast<float>(alpha), static_cast<float>(beta), wave);
}

template <typename storage_t>
void launch_half_gemv_rows_generic(const Tensor& w, const Tensor& x,
                                   Tensor& out, int64_t K, int64_t rows,
                                   int batch, double alpha, double beta,
                                   cudaStream_t stream) {
    const int wave = half_gemv_wave_size();
    half_gemv_rows_generic_kernel<storage_t>
        <<<static_cast<unsigned>(rows), kHalfGemvThreads, 0, stream>>>(
            out.data_ptr<storage_t>(), w.data_ptr<storage_t>(),
            x.data_ptr<storage_t>(), K, rows, batch,
            static_cast<float>(alpha), static_cast<float>(beta), wave);
}

template <typename storage_t>
void launch_half_gemv_cols(const Tensor& mat, const Tensor& x, Tensor& out,
                           int64_t N, int batch, double alpha, double beta,
                           cudaStream_t stream) {
    const unsigned blocks =
        static_cast<unsigned>((N + kHalfGemvThreads - 1) / kHalfGemvThreads);
    half_gemv_cols_kernel<storage_t>
        <<<blocks, kHalfGemvThreads, 0, stream>>>(
            out.data_ptr<storage_t>(), mat.data_ptr<storage_t>(),
            x.data_ptr<storage_t>(), mat.size(0), N, batch,
            static_cast<float>(alpha), static_cast<float>(beta));
}

}  // namespace

// Shape dispatch, expressed in the logical GEMM frame result(M, N) =
// alpha * self(M, K) @ other(K, N) + beta * result:
//
//   N == 1 (matrix @ vector): the weight is `self`; rows kernel with
//       rows = M, batch = 1 when self is row-major contiguous.
//
//   other stored as its (N, K) transpose (the linear-layer pattern
//   x @ W.t()): the weight rows are `other`'s contiguous rows; rows kernel
//       with rows = N, batch = M (M capped at kHalfGemvMaxBatch).
//
//   other row-major (K, N) with a small activation batch: cols kernel with
//       N columns, batch = M.
//
// Row kernels pick the packet schedule when K packs into whole 16-byte
// packets with aligned bases, and the scalar schedule otherwise.  Anything
// else (larger batches, exotic strides) stays on the caller's GEMM path;
// returns false in that case.
// Batched / single-row vectorized column-strided GEMV:
// result[b, 0, n] = alpha * dot(self[b, 0, :], other[b, :, n]) + beta * result[b, 0, n]
bool try_batched_gemv(const Tensor& self, const Tensor& other, Tensor& result,
                      int64_t batch_size, int64_t M, int64_t N, int64_t K,
                      long long stride_a, long long stride_b,
                      long long stride_c, double alpha, double beta) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM) || defined(USE_DCU)
    (void)self; (void)other; (void)result; (void)batch_size;
    (void)M; (void)N; (void)K; (void)stride_a; (void)stride_b;
    (void)stride_c; (void)alpha; (void)beta;
    return false;
#else
    if (M != 1 || batch_size <= 0 || batch_size > 65535) return false;
    if (K < 64 || N < 256) return false;
    if (stride_a < 0 || stride_b < 0 || stride_c < 0) return false;
    if (self.dim() < 2 || other.dim() < 2 || result.dim() < 2) return false;
    if (self.device() != other.device() || self.device() != result.device()) {
        return false;
    }
    if (self.stride(self.dim() - 1) != 1 ||
        other.stride(other.dim() - 1) != 1 ||
        other.stride(other.dim() - 2) != N ||
        result.stride(result.dim() - 1) != 1) {
        return false;
    }
    // Reject storage aliasing because the kernel uses __restrict__ pointers.
    const auto& res_impl = result.unsafeGetTensorImpl();
    const auto& self_impl = self.unsafeGetTensorImpl();
    const auto& other_impl = other.unsafeGetTensorImpl();
    if (res_impl && res_impl->storage().defined()) {
        const auto& res_stor = res_impl->storage();
        if ((self_impl && self_impl->storage().defined() &&
             res_stor.data() == self_impl->storage().data()) ||
            (other_impl && other_impl->storage().defined() &&
             res_stor.data() == other_impl->storage().data())) {
            return false;
        }
    }
    const DType dt = self.dtype();
    if (other.dtype() != dt || result.dtype() != dt) return false;
    if (dt != DType::Float16 && dt != DType::BFloat16 && dt != DType::Float32) {
        return false;
    }
    if (!aligned16(other.data_ptr()) || !aligned16(result.data_ptr())) {
        return false;
    }
    // Only engage when the problem is large enough to saturate bandwidth.
    if (static_cast<double>(batch_size) * static_cast<double>(K) *
            static_cast<double>(N) < 65536.0) {
        return false;
    }
    // The fast path uses 32-lane warps.
    if (half_gemv_wave_size() != 32) return false;

    cudaStream_t stream = getCurrentCUDAStream().stream();
    if (dt == DType::Float32) {
        if ((N & 3) != 0 || (stride_b & 3) != 0 || (stride_c & 3) != 0) {
            return false;
        }
        const int64_t nvec = N / 4;
        constexpr int kTX = 8;
        constexpr int kTY = 32;
        const dim3 grid(static_cast<unsigned>((nvec + kTX - 1) / kTX),
                        static_cast<unsigned>(batch_size));
        gemv_cols_vec_m1_kernel<float, float4, 4, kTX, kTY>
            <<<grid, kTX * kTY, 0, stream>>>(
                result.data_ptr<float>(), other.data_ptr<float>(),
                self.data_ptr<float>(), K, nvec,
                stride_a, stride_b, stride_c,
                static_cast<float>(alpha), static_cast<float>(beta));
        return true;
    }

    if ((N & 7) != 0 || (stride_b & 7) != 0 || (stride_c & 7) != 0) {
        return false;
    }
    const int64_t nvec = N / 8;
    constexpr int kTX = 8;
    if (batch_size == 1 && nvec < kTX * 256) {
        constexpr int kTY = 64;
        const dim3 grid(static_cast<unsigned>((nvec + kTX - 1) / kTX), 1u);
        if (dt == DType::Float16) {
            gemv_cols_vec_m1_kernel<Half, uint4, 8, kTX, kTY>
                <<<grid, kTX * kTY, 0, stream>>>(
                    result.data_ptr<Half>(), other.data_ptr<Half>(),
                    self.data_ptr<Half>(), K, nvec,
                    stride_a, stride_b, stride_c,
                    static_cast<float>(alpha), static_cast<float>(beta));
        } else {
            gemv_cols_vec_m1_kernel<BFloat16, uint4, 8, kTX, kTY>
                <<<grid, kTX * kTY, 0, stream>>>(
                    result.data_ptr<BFloat16>(), other.data_ptr<BFloat16>(),
                    self.data_ptr<BFloat16>(), K, nvec,
                    stride_a, stride_b, stride_c,
                    static_cast<float>(alpha), static_cast<float>(beta));
        }
        return true;
    }
    constexpr int kTY = 32;
    const dim3 grid(static_cast<unsigned>((nvec + kTX - 1) / kTX),
                    static_cast<unsigned>(batch_size));
    if (dt == DType::Float16) {
        gemv_cols_vec_m1_kernel<Half, uint4, 8, kTX, kTY>
            <<<grid, kTX * kTY, 0, stream>>>(
                result.data_ptr<Half>(), other.data_ptr<Half>(),
                self.data_ptr<Half>(), K, nvec,
                stride_a, stride_b, stride_c,
                static_cast<float>(alpha), static_cast<float>(beta));
    } else {
        gemv_cols_vec_m1_kernel<BFloat16, uint4, 8, kTX, kTY>
            <<<grid, kTX * kTY, 0, stream>>>(
                result.data_ptr<BFloat16>(), other.data_ptr<BFloat16>(),
                self.data_ptr<BFloat16>(), K, nvec,
                stride_a, stride_b, stride_c,
                static_cast<float>(alpha), static_cast<float>(beta));
    }
    return true;
#endif
}

bool try_half_gemv_rows_bias(const Tensor& self, const Tensor& other,
                             const Tensor& bias, Tensor& result, double alpha) {
    const DType dt = self.dtype();
    if (dt != DType::Float16 && dt != DType::BFloat16) return false;
    if (other.dtype() != dt || result.dtype() != dt) return false;
    if (self.dim() != 2 || other.dim() != 2 || result.dim() != 2) return false;
    if (self.device() != other.device() || self.device() != result.device()) {
        return false;
    }

    const int64_t M = self.size(0), K = self.size(1);
    const int64_t N = other.size(1);
    if (M != 1 || N <= 0 || K <= 0) return false;
    if (other.size(0) != K || result.size(0) != 1 || result.size(1) != N) {
        return false;
    }
    if (!self.is_contiguous() || !result.is_contiguous()) return false;
    if (other.stride(0) != 1 || other.stride(1) != K) return false;
    if (!bias_ok_for_m1(bias, self, other, result, N)) return false;

    cudaStream_t stream = getCurrentCUDAStream().stream();
    const int wave = half_gemv_wave_size();
    const bool packet_ok = K >= 8 && (K & 7) == 0 &&
                           aligned16(other.data_ptr()) &&
                           aligned16(self.data_ptr());
    const float alpha_f = static_cast<float>(alpha);
    if (dt == DType::Float16) {
        if (packet_ok) {
            half_gemv_rows_kernel<Half, true>
                <<<static_cast<unsigned>(N), kHalfGemvThreads, 0, stream>>>(
                    result.data_ptr<Half>(), other.data_ptr<Half>(),
                    self.data_ptr<Half>(), K, N, 1, alpha_f, 0.f, wave,
                    bias.data_ptr<Half>());
        } else {
            half_gemv_rows_generic_kernel<Half, true>
                <<<static_cast<unsigned>(N), kHalfGemvThreads, 0, stream>>>(
                    result.data_ptr<Half>(), other.data_ptr<Half>(),
                    self.data_ptr<Half>(), K, N, 1, alpha_f, 0.f, wave,
                    bias.data_ptr<Half>());
        }
    } else {
        if (packet_ok) {
            half_gemv_rows_kernel<BFloat16, true>
                <<<static_cast<unsigned>(N), kHalfGemvThreads, 0, stream>>>(
                    result.data_ptr<BFloat16>(), other.data_ptr<BFloat16>(),
                    self.data_ptr<BFloat16>(), K, N, 1, alpha_f, 0.f, wave,
                    bias.data_ptr<BFloat16>());
        } else {
            half_gemv_rows_generic_kernel<BFloat16, true>
                <<<static_cast<unsigned>(N), kHalfGemvThreads, 0, stream>>>(
                    result.data_ptr<BFloat16>(), other.data_ptr<BFloat16>(),
                    self.data_ptr<BFloat16>(), K, N, 1, alpha_f, 0.f, wave,
                    bias.data_ptr<BFloat16>());
        }
    }
    return true;
}

bool try_batched_gemv_bias(const Tensor& self, const Tensor& other,
                           const Tensor& bias, Tensor& result,
                           int64_t N, int64_t K, double alpha) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM) || defined(USE_DCU)
    (void)self; (void)other; (void)bias; (void)result;
    (void)N; (void)K; (void)alpha;
    return false;
#else
    if (K < 64 || N < 256) return false;
    if (self.dim() != 2 || other.dim() != 2 || result.dim() != 2) return false;
    if (self.size(0) != 1 || result.size(0) != 1 || result.size(1) != N) {
        return false;
    }
    if (self.device() != other.device() || self.device() != result.device()) {
        return false;
    }
    if (self.stride(1) != 1 || other.stride(1) != 1 ||
        other.stride(0) != N || result.stride(1) != 1) {
        return false;
    }
    if (!bias_ok_for_m1(bias, self, other, result, N)) return false;
    const DType dt = self.dtype();
    if (other.dtype() != dt || result.dtype() != dt) return false;
    if (dt != DType::Float16 && dt != DType::BFloat16 && dt != DType::Float32) {
        return false;
    }
    if (!aligned16(other.data_ptr()) || !aligned16(result.data_ptr()) ||
        !aligned16(bias.data_ptr())) {
        return false;
    }
    if (static_cast<double>(K) * static_cast<double>(N) < 65536.0) {
        return false;
    }
    if (half_gemv_wave_size() != 32) return false;

    cudaStream_t stream = getCurrentCUDAStream().stream();
    const float alpha_f = static_cast<float>(alpha);
    if (dt == DType::Float32) {
        if ((N & 3) != 0) return false;
        const int64_t nvec = N / 4;
        constexpr int kTX = 8;
        constexpr int kTY = 32;
        const dim3 grid(static_cast<unsigned>((nvec + kTX - 1) / kTX), 1u);
        gemv_cols_vec_m1_kernel<float, float4, 4, kTX, kTY, true>
            <<<grid, kTX * kTY, 0, stream>>>(
                result.data_ptr<float>(), other.data_ptr<float>(),
                self.data_ptr<float>(), K, nvec, K, K * N, N, alpha_f, 0.f,
                bias.data_ptr<float>());
        return true;
    }

    if ((N & 7) != 0) return false;
    const int64_t nvec = N / 8;
    constexpr int kTX = 8;
    if (nvec < kTX * 256) {
        constexpr int kTY = 64;
        const dim3 grid(static_cast<unsigned>((nvec + kTX - 1) / kTX), 1u);
        if (dt == DType::Float16) {
            gemv_cols_vec_m1_kernel<Half, uint4, 8, kTX, kTY, true>
                <<<grid, kTX * kTY, 0, stream>>>(
                    result.data_ptr<Half>(), other.data_ptr<Half>(),
                    self.data_ptr<Half>(), K, nvec, K, K * N, N, alpha_f, 0.f,
                    bias.data_ptr<Half>());
        } else {
            gemv_cols_vec_m1_kernel<BFloat16, uint4, 8, kTX, kTY, true>
                <<<grid, kTX * kTY, 0, stream>>>(
                    result.data_ptr<BFloat16>(), other.data_ptr<BFloat16>(),
                    self.data_ptr<BFloat16>(), K, nvec, K, K * N, N, alpha_f,
                    0.f, bias.data_ptr<BFloat16>());
        }
        return true;
    }
    constexpr int kTY = 32;
    const dim3 grid(static_cast<unsigned>((nvec + kTX - 1) / kTX), 1u);
    if (dt == DType::Float16) {
        gemv_cols_vec_m1_kernel<Half, uint4, 8, kTX, kTY, true>
            <<<grid, kTX * kTY, 0, stream>>>(
                result.data_ptr<Half>(), other.data_ptr<Half>(),
                self.data_ptr<Half>(), K, nvec, K, K * N, N, alpha_f, 0.f,
                bias.data_ptr<Half>());
    } else {
        gemv_cols_vec_m1_kernel<BFloat16, uint4, 8, kTX, kTY, true>
            <<<grid, kTX * kTY, 0, stream>>>(
                result.data_ptr<BFloat16>(), other.data_ptr<BFloat16>(),
                self.data_ptr<BFloat16>(), K, nvec, K, K * N, N, alpha_f, 0.f,
                bias.data_ptr<BFloat16>());
    }
    return true;
#endif
}

bool try_half_gemv(const Tensor& self, const Tensor& other, Tensor& result,
                   double alpha, double beta, bool other_transposed) {
    const DType dt = self.dtype();
    if (dt != DType::Float16 && dt != DType::BFloat16) return false;
    if (other.dtype() != dt || result.dtype() != dt) return false;
    if (self.dim() != 2 || other.dim() != 2 || result.dim() != 2) return false;

    const int64_t M = self.size(0), K = self.size(1);
    const int64_t N = other.size(1);
    if (other.size(0) != K || result.size(0) != M || result.size(1) != N) {
        return false;
    }
    if (M == 0 || N == 0 || K == 0) return false;
    if (!result.is_contiguous()) return false;
    if (M > kHalfGemvMaxBatch && N != 1) return false;

    cudaStream_t stream = getCurrentCUDAStream().stream();

    // One packet covers 8 storage values; per-row alignment follows from the
    // row length once the base pointers are 16-byte aligned.
    const bool packet_ok = K >= 8 && (K & 7) == 0;

    if (N == 1) {
        if (!self.is_contiguous() || !other.is_contiguous()) return false;
        const bool aligned =
            aligned16(self.data_ptr()) && aligned16(other.data_ptr());
        if (dt == DType::Float16) {
            if (packet_ok && aligned) {
                launch_half_gemv_rows<Half>(self, other, result, K, M, 1, alpha,
                                            beta, stream);
            } else {
                launch_half_gemv_rows_generic<Half>(self, other, result, K, M,
                                                    1, alpha, beta, stream);
            }
        } else {
            if (packet_ok && aligned) {
                launch_half_gemv_rows<BFloat16>(self, other, result, K, M, 1,
                                                alpha, beta, stream);
            } else {
                launch_half_gemv_rows_generic<BFloat16>(self, other, result, K,
                                                        M, 1, alpha, beta,
                                                        stream);
            }
        }
        return true;
    }

    if (!self.is_contiguous()) return false;

    if (other_transposed) {
        // `other` is a live (K, N) view of contiguous (N, K) row-major
        // storage: its rows are the weight rows the rows kernel walks.
        if (other.stride(0) != 1 || other.stride(1) != K) {
            return false;
        }
        const bool aligned =
            aligned16(other.data_ptr()) && aligned16(self.data_ptr());
        if (dt == DType::Float16) {
            if (packet_ok && aligned) {
                launch_half_gemv_rows<Half>(other, self, result, K, N,
                                            static_cast<int>(M), alpha, beta,
                                            stream);
            } else {
                launch_half_gemv_rows_generic<Half>(other, self, result, K, N,
                                                    static_cast<int>(M), alpha,
                                                    beta, stream);
            }
        } else {
            if (packet_ok && aligned) {
                launch_half_gemv_rows<BFloat16>(other, self, result, K, N,
                                                static_cast<int>(M), alpha,
                                                beta, stream);
            } else {
                launch_half_gemv_rows_generic<BFloat16>(other, self, result, K,
                                                        N, static_cast<int>(M),
                                                        alpha, beta, stream);
            }
        }
        return true;
    }

    if (other.is_contiguous()) {
        if (M == 1 &&
            try_batched_gemv(self, other, result, 1, M, N, K, K, K * N, N,
                             alpha, beta)) {
            return true;
        }
        if (dt == DType::Float16) {
            launch_half_gemv_cols<Half>(other, self, result, N,
                                        static_cast<int>(M), alpha, beta,
                                        stream);
        } else {
            launch_half_gemv_cols<BFloat16>(other, self, result, N,
                                            static_cast<int>(M), alpha, beta,
                                            stream);
        }
        return true;
    }
    return false;
}

}  // namespace cuda
}  // namespace tensorplay
