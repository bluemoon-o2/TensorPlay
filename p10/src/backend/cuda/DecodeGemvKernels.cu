// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0
//
// Wave-aligned multi-CTA sharded-norm decode GEMV kernels (BF16 / FP16, B=1..16).
//
// Migrates the core microarchitectural properties of high-throughput non-cooperative
// decode pipelines directly into native Layer 0 p10 CUDA:
//   1. Epilogue-fused sharded sum-of-squares handoff (zero atomicAdd, zero
//      standalone RMSNorm kernel launch and zero activation re-read across layers).
//   2. 128-bit streaming weight loads (ld.global.cs / tp_ldcs) so single-use
//      weights never evict activations or KV cache from L2.
//   3. Zero-SMEM L1/L2-cached activation streaming for high-K projections (100%
//      occupancy, 4x MLP unroll) and once-per-step unpacked activations for
//      multi-row fused RMSNorm + Gate/Up SwiGLU projections.

#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "StreamingAccess.cuh"
#include "Tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

constexpr int kDecodeWarps = 4;
constexpr int kDecodeThreads = kDecodeWarps * 32;  // 128 threads/CTA
constexpr int kGuRowsPerWarp = 2;
constexpr int kGuRowsPerCta = kDecodeWarps * kGuRowsPerWarp;  // 8 pairs/CTA
constexpr int kDownRowsPerWarp = 1;
constexpr int kDownRowsPerCta = kDecodeWarps * kDownRowsPerWarp;  // 4 rows/CTA
constexpr int64_t kMaxSmemElems = 8192;  // <= 16 KiB keeps high occupancy on SM86/SM90

__device__ __forceinline__ float2 pair_to_f2(__nv_bfloat162 v) {
    return __bfloat1622float2(v);
}

__device__ __forceinline__ float2 pair_to_f2(__half2 v) {
    return __half22float2(v);
}

__device__ __forceinline__ __nv_bfloat162 f2_to_pair(__nv_bfloat16*, float2 v) {
    return __float22bfloat162_rn(v);
}

__device__ __forceinline__ __half2 f2_to_pair(__half*, float2 v) {
    return __float22half2_rn(v);
}

__device__ __forceinline__ float scalar_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ float scalar_to_f32(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T f32_to_scalar(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 f32_to_scalar<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half f32_to_scalar<__half>(float v) {
    return __float2half(v);
}

template <typename T>
struct PairType;

template <>
struct PairType<__nv_bfloat16> {
    using type = __nv_bfloat162;
};

template <>
struct PairType<__half> {
    using type = __half2;
};

struct Unpacked8 {
    float2 v[4];
};

template <typename T>
__device__ __forceinline__ Unpacked8 unpack_u4(uint4 raw) {
    using P = typename PairType<T>::type;
    const P* p = reinterpret_cast<const P*>(&raw);
    Unpacked8 out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out.v[i] = pair_to_f2(p[i]);
    }
    return out;
}

template <typename T>
__device__ __forceinline__ float dot_unpacked(const Unpacked8& x, uint4 wv, float acc) {
    using P = typename PairType<T>::type;
    const P* wp = reinterpret_cast<const P*>(&wv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = pair_to_f2(wp[i]);
        acc = fmaf(x.v[i].x, wf.x, acc);
        acc = fmaf(x.v[i].y, wf.y, acc);
    }
    return acc;
}

template <typename T>
__device__ __forceinline__ float sq_u4(uint4 xv) {
    const Unpacked8 u = unpack_u4<T>(xv);
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s = fmaf(u.v[i].x, u.v[i].x, s);
        s = fmaf(u.v[i].y, u.v[i].y, s);
    }
    return s;
}

template <typename T>
__device__ __forceinline__ uint4 scale_u4(uint4 xv, float inv_rms, const uint4* rw_opt) {
    using P = typename PairType<T>::type;
    const Unpacked8 xu = unpack_u4<T>(xv);
    uint4 out;
    P* op = reinterpret_cast<P*>(&out);
    if (rw_opt != nullptr) {
        const Unpacked8 wu = unpack_u4<T>(*rw_opt);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 y = make_float2(
                xu.v[i].x * inv_rms * wu.v[i].x,
                xu.v[i].y * inv_rms * wu.v[i].y);
            op[i] = f2_to_pair(static_cast<T*>(nullptr), y);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 y = make_float2(xu.v[i].x * inv_rms, xu.v[i].y * inv_rms);
            op[i] = f2_to_pair(static_cast<T*>(nullptr), y);
        }
    }
    return out;
}

#if defined(USE_ROCM)
constexpr unsigned long long kDecodeWarpMask = 0xffffffffffffffffull;
#else
constexpr unsigned int kDecodeWarpMask = 0xffffffffu;
#endif
constexpr int kDecodeSubWarpWidth = 32;

template <typename P>
__device__ __forceinline__ P ldg_val(const P* p) {
#if defined(USE_ROCM)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 ldg_u4(const uint4* p) {
    return ldg_val(p);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(kDecodeWarpMask, v, offset, kDecodeSubWarpWidth);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_4warps(float v, float* smem_red) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_red[wid] = v;
    __syncthreads();
    float sum = (lane < kDecodeWarps) ? smem_red[lane] : 0.0f;
    sum += __shfl_down_sync(kDecodeWarpMask, sum, 2, kDecodeSubWarpWidth);
    sum += __shfl_down_sync(kDecodeWarpMask, sum, 1, kDecodeSubWarpWidth);
    return __shfl_sync(kDecodeWarpMask, sum, 0, kDecodeSubWarpWidth);
}

__device__ __forceinline__ float fast_silu(float x) {
#if defined(USE_ROCM)
    return x / (1.0f + __expf(-x));
#else
    return __fdividef(x, 1.0f + __expf(-x));
#endif
}

template <typename T, bool UseSmem>
__device__ __forceinline__ float prepare_norm_activation(
    const T* __restrict__ x_row,
    const T* __restrict__ rms_w,
    const float* __restrict__ sharded_sq_row,
    int64_t num_shards,
    uint4* smem_x,
    float* smem_red,
    int64_t K,
    float eps,
    bool has_rms) {
    const int64_t nvec = K >> 3;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
    const uint4* rw_vec = rms_w ? reinterpret_cast<const uint4*>(rms_w) : nullptr;

    float inv_rms = 1.0f;
    if (has_rms) {
        float local_sq = 0.0f;
        if (sharded_sq_row != nullptr && num_shards > 0) {
            for (int64_t s = threadIdx.x; s < num_shards; s += kDecodeThreads) {
                local_sq += sharded_sq_row[s];
            }
            const float total_sq = block_reduce_sum_4warps(local_sq, smem_red);
            inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);
            if constexpr (UseSmem) {
                for (int64_t i = threadIdx.x; i < nvec; i += kDecodeThreads) {
                    const uint4 xv = ldg_u4(x_vec + i);
                    if (rw_vec != nullptr) {
                        const uint4 wv = ldg_u4(rw_vec + i);
                        smem_x[i] = scale_u4<T>(xv, inv_rms, &wv);
                    } else {
                        smem_x[i] = scale_u4<T>(xv, inv_rms, nullptr);
                    }
                }
                __syncthreads();
            }
        } else {
            for (int64_t i = threadIdx.x; i < nvec; i += kDecodeThreads) {
                const uint4 xv = ldg_u4(x_vec + i);
                if constexpr (UseSmem) {
                    smem_x[i] = xv;
                }
                local_sq += sq_u4<T>(xv);
            }
            const float total_sq = block_reduce_sum_4warps(local_sq, smem_red);
            inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);
            if constexpr (UseSmem) {
                for (int64_t i = threadIdx.x; i < nvec; i += kDecodeThreads) {
                    const uint4 xv = smem_x[i];
                    if (rw_vec != nullptr) {
                        const uint4 wv = ldg_u4(rw_vec + i);
                        smem_x[i] = scale_u4<T>(xv, inv_rms, &wv);
                    } else {
                        smem_x[i] = scale_u4<T>(xv, inv_rms, nullptr);
                    }
                }
                __syncthreads();
            }
        }
    } else if constexpr (UseSmem) {
        for (int64_t i = threadIdx.x; i < nvec; i += kDecodeThreads) {
            smem_x[i] = ldg_u4(x_vec + i);
        }
        __syncthreads();
    }
    return inv_rms;
}

// ===========================================================================
// 1. Fused RMSNorm (optional sharded_sq) + Paired Gate/Up GEMV + SwiGLU
//    w_gu layout: [2 * I, H] contiguous (first I rows = gate, next I rows = up)
//    Template RowsPerWarp = 2 (8 pairs/CTA) or 4 (16 pairs/CTA for smaller H).
// ===========================================================================
template <typename T, bool UseSmem, int RowsPerWarp>
__global__ __launch_bounds__(kDecodeThreads) void rms_gate_up_swiglu_gemv_kernel(
    const T* __restrict__ x,
    const T* __restrict__ rms_w,
    const T* __restrict__ w_gu,
    const float* __restrict__ sharded_sq,
    T* __restrict__ out,
    int64_t H,
    int64_t I,
    int64_t num_shards,
    float eps,
    bool has_rms) {
    extern __shared__ uint4 smem_x[];
    __shared__ float smem_red[kDecodeWarps];

    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const T* x_row = x + b * H;
    const float* sq_row = (sharded_sq != nullptr && num_shards > 0)
        ? (sharded_sq + b * num_shards)
        : nullptr;

    const float inv_rms = prepare_norm_activation<T, UseSmem>(
        x_row, rms_w, sq_row, num_shards, smem_x, smem_red, H, eps, has_rms);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    constexpr int kRowsPerCta = kDecodeWarps * RowsPerWarp;
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * kRowsPerCta +
                             wid * RowsPerWarp;
    if (row_base >= I) return;

    const int64_t nvec = H >> 3;
    const uint4* x_src = UseSmem ? smem_x : reinterpret_cast<const uint4*>(x_row);
    const uint4* rw_vec = rms_w ? reinterpret_cast<const uint4*>(rms_w) : nullptr;

    const uint4* wg[RowsPerWarp];
    const uint4* wu[RowsPerWarp];
    bool ok[RowsPerWarp];
    float ag[RowsPerWarp];
    float au[RowsPerWarp];
    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int64_t rr = row_base + r;
        ok[r] = (rr < I);
        const int64_t safe_r = ok[r] ? rr : row_base;
        wg[r] = reinterpret_cast<const uint4*>(w_gu + safe_r * H);
        wu[r] = reinterpret_cast<const uint4*>(w_gu + (safe_r + I) * H);
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }

    int64_t k = lane;
    for (; k + 32 < nvec; k += 64) {
        uint4 xv0 = UseSmem ? x_src[k] : ldg_u4(x_src + k);
        uint4 xv1 = UseSmem ? x_src[k + 32] : ldg_u4(x_src + k + 32);
        if constexpr (!UseSmem) {
            if (has_rms) {
                const uint4 rw0 = rw_vec ? ldg_u4(rw_vec + k) : make_uint4(0, 0, 0, 0);
                const uint4 rw1 = rw_vec ? ldg_u4(rw_vec + k + 32) : make_uint4(0, 0, 0, 0);
                xv0 = scale_u4<T>(xv0, inv_rms, rw_vec ? &rw0 : nullptr);
                xv1 = scale_u4<T>(xv1, inv_rms, rw_vec ? &rw1 : nullptr);
            }
        }
        const Unpacked8 xu0 = unpack_u4<T>(xv0);
        const Unpacked8 xu1 = unpack_u4<T>(xv1);
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            if (r == 0 || ok[r]) {
                const uint4 ga = tp_ldcs(wg[r] + k);
                const uint4 ua = tp_ldcs(wu[r] + k);
                const uint4 gb = tp_ldcs(wg[r] + k + 32);
                const uint4 ub = tp_ldcs(wu[r] + k + 32);
                ag[r] = dot_unpacked<T>(xu0, ga, ag[r]);
                au[r] = dot_unpacked<T>(xu0, ua, au[r]);
                ag[r] = dot_unpacked<T>(xu1, gb, ag[r]);
                au[r] = dot_unpacked<T>(xu1, ub, au[r]);
            }
        }
    }
    for (; k < nvec; k += 32) {
        uint4 xv = UseSmem ? x_src[k] : ldg_u4(x_src + k);
        if constexpr (!UseSmem) {
            if (has_rms) {
                const uint4 rw0 = rw_vec ? ldg_u4(rw_vec + k) : make_uint4(0, 0, 0, 0);
                xv = scale_u4<T>(xv, inv_rms, rw_vec ? &rw0 : nullptr);
            }
        }
        const Unpacked8 xu = unpack_u4<T>(xv);
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            if (r == 0 || ok[r]) {
                ag[r] = dot_unpacked<T>(xu, tp_ldcs(wg[r] + k), ag[r]);
                au[r] = dot_unpacked<T>(xu, tp_ldcs(wu[r] + k), au[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < RowsPerWarp; ++r) {
        if (r == 0 || ok[r]) {
            ag[r] = warp_reduce_sum(ag[r]);
            au[r] = warp_reduce_sum(au[r]);
        }
    }

    if (lane == 0) {
        T* out_row = out + b * I;
        #pragma unroll
        for (int r = 0; r < RowsPerWarp; ++r) {
            if (r == 0 || ok[r]) {
                out_row[row_base + r] = f32_to_scalar<T>(fast_silu(ag[r]) * au[r]);
            }
        }
    }
}

// ===========================================================================
// 2. Fused GEMV + Residual Add + Epilogue Sharded sum_sq (O-proj / Down-proj)
//    Zero dynamic SMEM: x stays hot in L1/L2 via __ldg, enabling 12 CTAs/SM
//    (100% SM86/SM90 occupancy) and 4x K-unrolled streaming weight loads.
// ===========================================================================
template <typename T, bool EmitSq>
__global__ __launch_bounds__(kDecodeThreads) void gemv_residual_norm_stats_kernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    const T* __restrict__ residual,
    T* __restrict__ out,
    float* __restrict__ sharded_sq,
    int64_t K,
    int64_t N) {
    __shared__ float smem_sq[kDecodeWarps];

    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t nvec = K >> 3;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x + b * K);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kDownRowsPerCta + wid;
    const bool ok = row < N;

    float acc = 0.0f;
    if (ok) {
        const uint4* w_row = reinterpret_cast<const uint4*>(w + row * K);
        int64_t k = lane;
        for (; k + 96 < nvec; k += 128) {
            const uint4 w0 = tp_ldcs(w_row + k);
            const uint4 w1 = tp_ldcs(w_row + k + 32);
            const uint4 w2 = tp_ldcs(w_row + k + 64);
            const uint4 w3 = tp_ldcs(w_row + k + 96);
            const Unpacked8 x0 = unpack_u4<T>(ldg_u4(x_vec + k));
            const Unpacked8 x1 = unpack_u4<T>(ldg_u4(x_vec + k + 32));
            const Unpacked8 x2 = unpack_u4<T>(ldg_u4(x_vec + k + 64));
            const Unpacked8 x3 = unpack_u4<T>(ldg_u4(x_vec + k + 96));
            acc = dot_unpacked<T>(x0, w0, acc);
            acc = dot_unpacked<T>(x1, w1, acc);
            acc = dot_unpacked<T>(x2, w2, acc);
            acc = dot_unpacked<T>(x3, w3, acc);
        }
        for (; k < nvec; k += 32) {
            const Unpacked8 x0 = unpack_u4<T>(ldg_u4(x_vec + k));
            acc = dot_unpacked<T>(x0, tp_ldcs(w_row + k), acc);
        }
        acc = warp_reduce_sum(acc);
    }

    if (lane == 0) {
        float w_sq = 0.0f;
        if (ok) {
            if (residual != nullptr) {
                acc += scalar_to_f32(residual[b * N + row]);
            }
            const T y = f32_to_scalar<T>(acc);
            out[b * N + row] = y;
            if constexpr (EmitSq) {
                const float fy = scalar_to_f32(y);
                w_sq = fy * fy;
            }
        }
        if constexpr (EmitSq) {
            smem_sq[wid] = w_sq;
        }
    }

    if constexpr (EmitSq) {
        __syncthreads();
        if (threadIdx.x == 0) {
            const float cta_sq =
                (smem_sq[0] + smem_sq[1]) + (smem_sq[2] + smem_sq[3]);
            sharded_sq[b * static_cast<int64_t>(gridDim.x) + blockIdx.x] = cta_sq;
        }
    }
}

// ===========================================================================
// 3. Fused RMSNorm (optional sharded_sq) + Projection GEMV (QKV / LM Head)
// ===========================================================================
template <typename T, bool UseSmem>
__global__ __launch_bounds__(kDecodeThreads) void rms_proj_gemv_kernel(
    const T* __restrict__ x,
    const T* __restrict__ rms_w,
    const T* __restrict__ w,
    const float* __restrict__ sharded_sq,
    T* __restrict__ out,
    int64_t K,
    int64_t N,
    int64_t num_shards,
    float eps,
    bool has_rms) {
    extern __shared__ uint4 smem_x[];
    __shared__ float smem_red[kDecodeWarps];

    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const T* x_row = x + b * K;
    const float* sq_row = (sharded_sq != nullptr && num_shards > 0)
        ? (sharded_sq + b * num_shards)
        : nullptr;

    const float inv_rms = prepare_norm_activation<T, UseSmem>(
        x_row, rms_w, sq_row, num_shards, smem_x, smem_red, K, eps, has_rms);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * kGuRowsPerCta +
                         wid * kGuRowsPerWarp;
    const int64_t row1 = row0 + 1;
    const bool ok0 = row0 < N;
    const bool ok1 = row1 < N;
    if (!ok0) return;

    const int64_t nvec = K >> 3;
    const uint4* x_src = UseSmem ? smem_x : reinterpret_cast<const uint4*>(x_row);
    const uint4* rw_vec = rms_w ? reinterpret_cast<const uint4*>(rms_w) : nullptr;
    const uint4* w0 = reinterpret_cast<const uint4*>(w + row0 * K);
    const uint4* w1 = ok1 ? reinterpret_cast<const uint4*>(w + row1 * K) : w0;

    float a0 = 0.0f;
    float a1 = 0.0f;

    int64_t k = lane;
    for (; k + 32 < nvec; k += 64) {
        uint4 xv0 = UseSmem ? x_src[k] : ldg_u4(x_src + k);
        uint4 xv1 = UseSmem ? x_src[k + 32] : ldg_u4(x_src + k + 32);
        if constexpr (!UseSmem) {
            if (has_rms) {
                const uint4 rw0 = rw_vec ? ldg_u4(rw_vec + k) : make_uint4(0, 0, 0, 0);
                const uint4 rw1 = rw_vec ? ldg_u4(rw_vec + k + 32) : make_uint4(0, 0, 0, 0);
                xv0 = scale_u4<T>(xv0, inv_rms, rw_vec ? &rw0 : nullptr);
                xv1 = scale_u4<T>(xv1, inv_rms, rw_vec ? &rw1 : nullptr);
            }
        }
        const Unpacked8 xu0 = unpack_u4<T>(xv0);
        const Unpacked8 xu1 = unpack_u4<T>(xv1);
        const uint4 w0_a = tp_ldcs(w0 + k);
        const uint4 w0_b = tp_ldcs(w0 + k + 32);
        a0 = dot_unpacked<T>(xu0, w0_a, a0);
        a0 = dot_unpacked<T>(xu1, w0_b, a0);
        if (ok1) {
            const uint4 w1_a = tp_ldcs(w1 + k);
            const uint4 w1_b = tp_ldcs(w1 + k + 32);
            a1 = dot_unpacked<T>(xu0, w1_a, a1);
            a1 = dot_unpacked<T>(xu1, w1_b, a1);
        }
    }
    for (; k < nvec; k += 32) {
        uint4 xv = UseSmem ? x_src[k] : ldg_u4(x_src + k);
        if constexpr (!UseSmem) {
            if (has_rms) {
                const uint4 rw0 = rw_vec ? ldg_u4(rw_vec + k) : make_uint4(0, 0, 0, 0);
                xv = scale_u4<T>(xv, inv_rms, rw_vec ? &rw0 : nullptr);
            }
        }
        const Unpacked8 xu = unpack_u4<T>(xv);
        a0 = dot_unpacked<T>(xu, tp_ldcs(w0 + k), a0);
        if (ok1) {
            a1 = dot_unpacked<T>(xu, tp_ldcs(w1 + k), a1);
        }
    }

    a0 = warp_reduce_sum(a0);
    if (ok1) a1 = warp_reduce_sum(a1);

    if (lane == 0) {
        T* out_row = out + b * N;
        out_row[row0] = f32_to_scalar<T>(a0);
        if (ok1) {
            out_row[row1] = f32_to_scalar<T>(a1);
        }
    }
}

// ===========================================================================
// 4. Fused RMSNorm (optional sharded_sq) + Paired-RoPE QKV GEMV + KV Scatter
//    2 pairs/warp (8 pairs = 16 weight rows/CTA): halves norm-prep overhead and
//    reuses each unpacked activation vector across 4 weight rows (like Gate/Up).
// ===========================================================================
constexpr int kQkvPairsPerWarp = 2;
constexpr int kQkvPairsPerCta = kDecodeWarps * kQkvPairsPerWarp;  // 8 pairs/CTA

template <typename T, bool UseSmem>
__global__ __launch_bounds__(kDecodeThreads) void rms_qkv_rope_kv_scatter_gemv_kernel(
    const T* __restrict__ x,
    const T* __restrict__ rms_w,
    const T* __restrict__ w_qkv,
    const T* __restrict__ cos_table,
    const T* __restrict__ sin_table,
    const float* __restrict__ sharded_sq,
    const int64_t* __restrict__ pos_i64,
    const int32_t* __restrict__ pos_i32,
    T* __restrict__ q_out,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    int64_t H,
    int64_t HQ,
    int64_t HKV,
    int64_t HEAD_DIM,
    int64_t num_shards,
    int64_t pos_scalar,
    bool table_2d,
    int64_t stride_kb,
    int64_t stride_kt,
    int64_t stride_kh,
    int64_t stride_vb,
    int64_t stride_vt,
    int64_t stride_vh,
    float eps,
    bool has_rms) {
    extern __shared__ uint4 smem_x[];
    __shared__ float smem_red[kDecodeWarps];

    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const T* x_row = x + b * H;
    const float* sq_row = (sharded_sq != nullptr && num_shards > 0)
        ? (sharded_sq + b * num_shards)
        : nullptr;

    const float inv_rms = prepare_norm_activation<T, UseSmem>(
        x_row, rms_w, sq_row, num_shards, smem_x, smem_red, H, eps, has_rms);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int64_t half_d = HEAD_DIM >> 1;
    const int64_t q_pairs = HQ * half_d;
    const int64_t qk_pairs = (HQ + HKV) * half_d;
    const int64_t total_pairs = (HQ + 2 * HKV) * half_d;

    const int64_t pair_base = static_cast<int64_t>(blockIdx.x) * kQkvPairsPerCta +
                              wid * kQkvPairsPerWarp;
    if (pair_base >= total_pairs) return;

    int64_t p_idx[kQkvPairsPerWarp];
    int64_t h_idx[kQkvPairsPerWarp];
    int64_t d_idx[kQkvPairsPerWarp];
    int64_t r0[kQkvPairsPerWarp];
    int64_t r1[kQkvPairsPerWarp];
    bool ok[kQkvPairsPerWarp];
    const uint4* w0[kQkvPairsPerWarp];
    const uint4* w1[kQkvPairsPerWarp];
    float a0[kQkvPairsPerWarp];
    float a1[kQkvPairsPerWarp];

    #pragma unroll
    for (int p = 0; p < kQkvPairsPerWarp; ++p) {
        const int64_t pidx = pair_base + p;
        ok[p] = (pidx < total_pairs);
        const int64_t safe_p = ok[p] ? pidx : pair_base;
        p_idx[p] = safe_p;
        h_idx[p] = safe_p / half_d;
        d_idx[p] = safe_p - h_idx[p] * half_d;
        r0[p] = h_idx[p] * HEAD_DIM + d_idx[p];
        r1[p] = r0[p] + half_d;
        w0[p] = reinterpret_cast<const uint4*>(w_qkv + r0[p] * H);
        w1[p] = reinterpret_cast<const uint4*>(w_qkv + r1[p] * H);
        a0[p] = 0.0f;
        a1[p] = 0.0f;
    }

    const int64_t nvec = H >> 3;
    const uint4* x_src = UseSmem ? smem_x : reinterpret_cast<const uint4*>(x_row);
    const uint4* rw_vec = rms_w ? reinterpret_cast<const uint4*>(rms_w) : nullptr;

    int64_t k = lane;
    for (; k + 32 < nvec; k += 64) {
        uint4 xv0 = UseSmem ? x_src[k] : ldg_u4(x_src + k);
        uint4 xv1 = UseSmem ? x_src[k + 32] : ldg_u4(x_src + k + 32);
        if constexpr (!UseSmem) {
            if (has_rms) {
                const uint4 rw0 = rw_vec ? ldg_u4(rw_vec + k) : make_uint4(0, 0, 0, 0);
                const uint4 rw1 = rw_vec ? ldg_u4(rw_vec + k + 32) : make_uint4(0, 0, 0, 0);
                xv0 = scale_u4<T>(xv0, inv_rms, rw_vec ? &rw0 : nullptr);
                xv1 = scale_u4<T>(xv1, inv_rms, rw_vec ? &rw1 : nullptr);
            }
        }
        const Unpacked8 xu0 = unpack_u4<T>(xv0);
        const Unpacked8 xu1 = unpack_u4<T>(xv1);
        #pragma unroll
        for (int p = 0; p < kQkvPairsPerWarp; ++p) {
            if (p == 0 || ok[p]) {
                const uint4 w0_a = tp_ldcs(w0[p] + k);
                const uint4 w1_a = tp_ldcs(w1[p] + k);
                const uint4 w0_b = tp_ldcs(w0[p] + k + 32);
                const uint4 w1_b = tp_ldcs(w1[p] + k + 32);
                a0[p] = dot_unpacked<T>(xu0, w0_a, a0[p]);
                a1[p] = dot_unpacked<T>(xu0, w1_a, a1[p]);
                a0[p] = dot_unpacked<T>(xu1, w0_b, a0[p]);
                a1[p] = dot_unpacked<T>(xu1, w1_b, a1[p]);
            }
        }
    }
    for (; k < nvec; k += 32) {
        uint4 xv = UseSmem ? x_src[k] : ldg_u4(x_src + k);
        if constexpr (!UseSmem) {
            if (has_rms) {
                const uint4 rw0 = rw_vec ? ldg_u4(rw_vec + k) : make_uint4(0, 0, 0, 0);
                xv = scale_u4<T>(xv, inv_rms, rw_vec ? &rw0 : nullptr);
            }
        }
        const Unpacked8 xu = unpack_u4<T>(xv);
        #pragma unroll
        for (int p = 0; p < kQkvPairsPerWarp; ++p) {
            if (p == 0 || ok[p]) {
                a0[p] = dot_unpacked<T>(xu, tp_ldcs(w0[p] + k), a0[p]);
                a1[p] = dot_unpacked<T>(xu, tp_ldcs(w1[p] + k), a1[p]);
            }
        }
    }

    #pragma unroll
    for (int p = 0; p < kQkvPairsPerWarp; ++p) {
        if (p == 0 || ok[p]) {
            a0[p] = warp_reduce_sum(a0[p]);
            a1[p] = warp_reduce_sum(a1[p]);
        }
    }

    if (lane == 0) {
        const int64_t pos = pos_i64 != nullptr
            ? pos_i64[b]
            : (pos_i32 != nullptr ? static_cast<int64_t>(pos_i32[b]) : pos_scalar);
        T* q_row = q_out + b * (HQ * HEAD_DIM);
        #pragma unroll
        for (int p = 0; p < kQkvPairsPerWarp; ++p) {
            if (p != 0 && !ok[p]) continue;
            float o0 = a0[p];
            float o1 = a1[p];
            if (p_idx[p] < qk_pairs) {
                const int64_t cs_off = table_2d ? (pos * half_d + d_idx[p]) : d_idx[p];
                const float c = scalar_to_f32(cos_table[cs_off]);
                const float s = scalar_to_f32(sin_table[cs_off]);
                o0 = a0[p] * c - a1[p] * s;
                o1 = a1[p] * c + a0[p] * s;
            }
            if (p_idx[p] < q_pairs) {
                q_row[r0[p]] = f32_to_scalar<T>(o0);
                q_row[r1[p]] = f32_to_scalar<T>(o1);
            } else if (p_idx[p] < qk_pairs) {
                const int64_t k_head = h_idx[p] - HQ;
                const int64_t base = b * stride_kb + pos * stride_kt + k_head * stride_kh;
                k_cache[base + d_idx[p]] = f32_to_scalar<T>(o0);
                k_cache[base + half_d + d_idx[p]] = f32_to_scalar<T>(o1);
            } else {
                const int64_t v_head = h_idx[p] - (HQ + HKV);
                const int64_t base = b * stride_vb + pos * stride_vt + v_head * stride_vh;
                v_cache[base + d_idx[p]] = f32_to_scalar<T>(o0);
                v_cache[base + half_d + d_idx[p]] = f32_to_scalar<T>(o1);
            }
        }
    }
}

// ===========================================================================
// 5. Split-Free 4-Token-Tiled Vectorized Online-Softmax GQA Decode Attention
//    1 CTA per query head (4 warps = 128 threads), vectorized pair loads,
//    4-token tile softmax (75% fewer rescales + 4x K/V ILP), 1 merge barrier.
// ===========================================================================
constexpr int kAttnWarps = 4;
constexpr int kAttnThreads = kAttnWarps * 32;

template <typename T, int Pairs>
__device__ __forceinline__ void load_pairs_f2(const T* ptr, float2 dst[Pairs]) {
    using P = typename PairType<T>::type;
    const P* p = reinterpret_cast<const P*>(ptr);
    #pragma unroll
    for (int i = 0; i < Pairs; ++i) {
        dst[i] = pair_to_f2(ldg_val(p + i));
    }
}

template <typename T, int HEAD_DIM>
__global__ __launch_bounds__(kAttnThreads) void gqa_decode_attention_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    const int64_t* __restrict__ pos_i64,
    const int32_t* __restrict__ pos_i32,
    T* __restrict__ out,
    int64_t HQ,
    int64_t HKV,
    int64_t pos_scalar,
    float sm_scale,
    int64_t stride_kb,
    int64_t stride_kt,
    int64_t stride_kh,
    int64_t stride_vb,
    int64_t stride_vt,
    int64_t stride_vh) {
    static_assert(HEAD_DIM % 64 == 0, "HEAD_DIM must be multiple of 64");
    constexpr int Pairs = HEAD_DIM / 64;  // 1 for D=64, 2 for D=128, 4 for D=256

    __shared__ float smem_m[kAttnWarps];
    __shared__ float smem_l[kAttnWarps];
    __shared__ float2 smem_o[kAttnWarps * (HEAD_DIM / 2)];

    const int64_t qh = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t gqa_group = HQ / HKV;
    const int64_t kvh = qh / gqa_group;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int d_base = lane * (Pairs * 2);

    const int64_t pos = pos_i64 != nullptr
        ? pos_i64[b]
        : (pos_i32 != nullptr ? static_cast<int64_t>(pos_i32[b]) : pos_scalar);
    const int64_t seq_len = pos + 1;

    const T* q_head = q + (b * HQ + qh) * HEAD_DIM;
    float2 q_reg[Pairs];
    load_pairs_f2<T, Pairs>(q_head + d_base, q_reg);
    #pragma unroll
    for (int i = 0; i < Pairs; ++i) {
        q_reg[i].x *= sm_scale;
        q_reg[i].y *= sm_scale;
    }

    const T* k_base_ptr = k_cache + b * stride_kb + kvh * stride_kh + d_base;
    const T* v_base_ptr = v_cache + b * stride_vb + kvh * stride_vh + d_base;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float2 o_w[Pairs];
    #pragma unroll
    for (int i = 0; i < Pairs; ++i) o_w[i] = make_float2(0.0f, 0.0f);

    // 4-token tiled online softmax: 4x K/V ILP, 1 rescale per 4 tokens.
    int64_t t = wid * 4;
    const int64_t t_step = kAttnWarps * 4;
    for (; t + 3 < seq_len; t += t_step) {
        float2 k0[Pairs], k1[Pairs], k2[Pairs], k3[Pairs];
        load_pairs_f2<T, Pairs>(k_base_ptr + (t + 0) * stride_kt, k0);
        load_pairs_f2<T, Pairs>(k_base_ptr + (t + 1) * stride_kt, k1);
        load_pairs_f2<T, Pairs>(k_base_ptr + (t + 2) * stride_kt, k2);
        load_pairs_f2<T, Pairs>(k_base_ptr + (t + 3) * stride_kt, k3);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < Pairs; ++i) {
            d0 = fmaf(q_reg[i].x, k0[i].x, fmaf(q_reg[i].y, k0[i].y, d0));
            d1 = fmaf(q_reg[i].x, k1[i].x, fmaf(q_reg[i].y, k1[i].y, d1));
            d2 = fmaf(q_reg[i].x, k2[i].x, fmaf(q_reg[i].y, k2[i].y, d2));
            d3 = fmaf(q_reg[i].x, k3[i].x, fmaf(q_reg[i].y, k3[i].y, d3));
        }
        const float s0 = __shfl_sync(kDecodeWarpMask, warp_reduce_sum(d0), 0, kDecodeSubWarpWidth);
        const float s1 = __shfl_sync(kDecodeWarpMask, warp_reduce_sum(d1), 0, kDecodeSubWarpWidth);
        const float s2 = __shfl_sync(kDecodeWarpMask, warp_reduce_sum(d2), 0, kDecodeSubWarpWidth);
        const float s3 = __shfl_sync(kDecodeWarpMask, warp_reduce_sum(d3), 0, kDecodeSubWarpWidth);

        const float m_tile = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float m_new = fmaxf(m_w, m_tile);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float p0 = __expf(s0 - m_new);
        const float p1 = __expf(s1 - m_new);
        const float p2 = __expf(s2 - m_new);
        const float p3 = __expf(s3 - m_new);
        l_w = l_w * alpha + ((p0 + p1) + (p2 + p3));

        float2 v0[Pairs], v1[Pairs], v2[Pairs], v3[Pairs];
        load_pairs_f2<T, Pairs>(v_base_ptr + (t + 0) * stride_vt, v0);
        load_pairs_f2<T, Pairs>(v_base_ptr + (t + 1) * stride_vt, v1);
        load_pairs_f2<T, Pairs>(v_base_ptr + (t + 2) * stride_vt, v2);
        load_pairs_f2<T, Pairs>(v_base_ptr + (t + 3) * stride_vt, v3);
        #pragma unroll
        for (int i = 0; i < Pairs; ++i) {
            float ox = o_w[i].x * alpha;
            float oy = o_w[i].y * alpha;
            ox = fmaf(p0, v0[i].x, ox); oy = fmaf(p0, v0[i].y, oy);
            ox = fmaf(p1, v1[i].x, ox); oy = fmaf(p1, v1[i].y, oy);
            ox = fmaf(p2, v2[i].x, ox); oy = fmaf(p2, v2[i].y, oy);
            ox = fmaf(p3, v3[i].x, ox); oy = fmaf(p3, v3[i].y, oy);
            o_w[i] = make_float2(ox, oy);
        }
        m_w = m_new;
    }
    for (; t < seq_len; ++t) {
        float2 kv[Pairs];
        load_pairs_f2<T, Pairs>(k_base_ptr + t * stride_kt, kv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < Pairs; ++i) {
            dot = fmaf(q_reg[i].x, kv[i].x, fmaf(q_reg[i].y, kv[i].y, dot));
        }
        const float score = __shfl_sync(kDecodeWarpMask, warp_reduce_sum(dot), 0, kDecodeSubWarpWidth);
        const float m_new = fmaxf(m_w, score);
        const float alpha = (m_w == -FLT_MAX) ? 0.0f : __expf(m_w - m_new);
        const float p = __expf(score - m_new);
        l_w = l_w * alpha + p;
        float2 vv[Pairs];
        load_pairs_f2<T, Pairs>(v_base_ptr + t * stride_vt, vv);
        #pragma unroll
        for (int i = 0; i < Pairs; ++i) {
            o_w[i].x = fmaf(p, vv[i].x, o_w[i].x * alpha);
            o_w[i].y = fmaf(p, vv[i].y, o_w[i].y * alpha);
        }
        m_w = m_new;
    }

    if (lane == 0) {
        smem_m[wid] = m_w;
        smem_l[wid] = l_w;
    }
    const int p_base = lane * Pairs;
    #pragma unroll
    for (int i = 0; i < Pairs; ++i) {
        smem_o[wid * (HEAD_DIM / 2) + p_base + i] = o_w[i];
    }
    __syncthreads();

    if (wid == 0) {
        float m_all = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            if (smem_l[w] > 0.0f) m_all = fmaxf(m_all, smem_m[w]);
        }
        float l_all = 0.0f;
        float2 o_all[Pairs];
        #pragma unroll
        for (int i = 0; i < Pairs; ++i) o_all[i] = make_float2(0.0f, 0.0f);

        #pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            const float lw = smem_l[w];
            if (lw > 0.0f) {
                const float scale_w = __expf(smem_m[w] - m_all);
                l_all += lw * scale_w;
                #pragma unroll
                for (int i = 0; i < Pairs; ++i) {
                    const float2 ow = smem_o[w * (HEAD_DIM / 2) + p_base + i];
                    o_all[i].x = fmaf(ow.x, scale_w, o_all[i].x);
                    o_all[i].y = fmaf(ow.y, scale_w, o_all[i].y);
                }
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        using P = typename PairType<T>::type;
        P* out_head = reinterpret_cast<P*>(out + (b * HQ + qh) * HEAD_DIM + d_base);
        #pragma unroll
        for (int i = 0; i < Pairs; ++i) {
            out_head[i] = f2_to_pair(
                static_cast<T*>(nullptr),
                make_float2(o_all[i].x * inv_l, o_all[i].y * inv_l));
        }
    }
}

inline bool is_16b_aligned(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

inline void check_decode_gemv_cuda(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        TP_THROW(RuntimeError, std::string(op) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

Tensor cuda_rms_gate_up_swiglu_gemv(
    const Tensor& x,
    const std::optional<Tensor>& rms_w_opt,
    const Tensor& w_gu,
    const std::optional<Tensor>& sharded_sq_opt,
    const std::optional<Tensor>& out_opt,
    double eps,
    bool has_rms) {
    if (x.dim() != 1 && x.dim() != 2) {
        TP_THROW(RuntimeError, "_cuda_rms_gate_up_swiglu_gemv: x must be 1-D or 2-D");
    }
    if (w_gu.dim() != 2 || (w_gu.size(0) & 1) != 0) {
        TP_THROW(RuntimeError, "_cuda_rms_gate_up_swiglu_gemv: w_gu must be [2*I, H]");
    }
    const bool is_1d = (x.dim() == 1);
    const int64_t B = is_1d ? 1 : x.size(0);
    const int64_t H = is_1d ? x.size(0) : x.size(1);
    const int64_t I = w_gu.size(0) / 2;
    if (w_gu.size(1) != H || (H & 7) != 0) {
        TP_THROW(RuntimeError, "_cuda_rms_gate_up_swiglu_gemv: H mismatch or not multiple of 8");
    }
    if (x.dtype() != DType::BFloat16 && x.dtype() != DType::Float16) {
        TP_THROW(NotImplementedError, "_cuda_rms_gate_up_swiglu_gemv: supports BF16/FP16 only");
    }
    if (w_gu.dtype() != x.dtype()) {
        TP_THROW(RuntimeError, "_cuda_rms_gate_up_swiglu_gemv: dtype mismatch");
    }

    CUDAGuard guard(x.device());
    Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    Tensor w_c = w_gu.is_contiguous() ? w_gu : w_gu.contiguous();
    const bool has_w = has_rms && rms_w_opt.has_value() && rms_w_opt->defined();
    Tensor rw_c;
    if (has_w) {
        if (rms_w_opt->numel() != H || rms_w_opt->dtype() != x_c.dtype()) {
            TP_THROW(RuntimeError, "_cuda_rms_gate_up_swiglu_gemv: rms_w shape/dtype mismatch");
        }
        rw_c = rms_w_opt->is_contiguous() ? *rms_w_opt : rms_w_opt->contiguous();
    }
    const bool has_sq = sharded_sq_opt.has_value() && sharded_sq_opt->defined() &&
                        sharded_sq_opt->numel() > 0;
    Tensor sq_c;
    int64_t num_shards = 0;
    if (has_sq) {
        sq_c = sharded_sq_opt->is_contiguous() ? *sharded_sq_opt : sharded_sq_opt->contiguous();
        if (sq_c.dtype() != DType::Float32 || (sq_c.numel() % B) != 0) {
            TP_THROW(RuntimeError, "_cuda_rms_gate_up_swiglu_gemv: sharded_sq must be FP32 [B, S]");
        }
        num_shards = sq_c.numel() / B;
    }

    std::vector<int64_t> out_shape = is_1d ? std::vector<int64_t>{I}
                                           : std::vector<int64_t>{B, I};
    Tensor out = (out_opt.has_value() && out_opt->defined())
        ? *out_opt
        : Tensor::empty(out_shape, x_c.dtype(), x_c.device());
    if (!out.is_contiguous() || out.numel() != B * I || out.dtype() != x_c.dtype()) {
        TP_THROW(RuntimeError, "_cuda_rms_gate_up_swiglu_gemv: invalid out buffer");
    }
    if (B == 0 || I == 0) return out;
    if (!is_16b_aligned(x_c.data_ptr()) || !is_16b_aligned(w_c.data_ptr()) ||
        (has_w && !is_16b_aligned(rw_c.data_ptr()))) {
        TP_THROW(RuntimeError, "_cuda_rms_gate_up_swiglu_gemv: 16B alignment required");
    }

    const bool use_smem = (H <= kMaxSmemElems);
    const size_t smem_bytes = use_smem ? static_cast<size_t>(H) * 2 : 0;
    const bool wide_cta = (H <= 2048 && I >= 4096);
    const int64_t rows_per_cta = wide_cta ? (kDecodeWarps * 4) : kGuRowsPerCta;
    const dim3 grid(
        static_cast<unsigned int>((I + rows_per_cta - 1) / rows_per_cta),
        static_cast<unsigned int>(B));
    auto stream = getCurrentCUDAStream().stream();

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        if (use_smem && wide_cta) {
            rms_gate_up_swiglu_gemv_kernel<T, true, 4>
                <<<grid, kDecodeThreads, smem_bytes, stream>>>(
                    reinterpret_cast<const T*>(x_c.data_ptr()),
                    has_w ? reinterpret_cast<const T*>(rw_c.data_ptr()) : nullptr,
                    reinterpret_cast<const T*>(w_c.data_ptr()),
                    has_sq ? static_cast<const float*>(sq_c.data_ptr()) : nullptr,
                    reinterpret_cast<T*>(out.data_ptr()),
                    H, I, num_shards, static_cast<float>(eps), has_rms);
        } else if (use_smem) {
            rms_gate_up_swiglu_gemv_kernel<T, true, 2>
                <<<grid, kDecodeThreads, smem_bytes, stream>>>(
                    reinterpret_cast<const T*>(x_c.data_ptr()),
                    has_w ? reinterpret_cast<const T*>(rw_c.data_ptr()) : nullptr,
                    reinterpret_cast<const T*>(w_c.data_ptr()),
                    has_sq ? static_cast<const float*>(sq_c.data_ptr()) : nullptr,
                    reinterpret_cast<T*>(out.data_ptr()),
                    H, I, num_shards, static_cast<float>(eps), has_rms);
        } else {
            rms_gate_up_swiglu_gemv_kernel<T, false, 2>
                <<<grid, kDecodeThreads, 0, stream>>>(
                    reinterpret_cast<const T*>(x_c.data_ptr()),
                    has_w ? reinterpret_cast<const T*>(rw_c.data_ptr()) : nullptr,
                    reinterpret_cast<const T*>(w_c.data_ptr()),
                    has_sq ? static_cast<const float*>(sq_c.data_ptr()) : nullptr,
                    reinterpret_cast<T*>(out.data_ptr()),
                    H, I, num_shards, static_cast<float>(eps), has_rms);
        }
    };

    if (x_c.dtype() == DType::BFloat16) {
        launch(__nv_bfloat16{});
    } else {
        launch(__half{});
    }
    check_decode_gemv_cuda(cudaGetLastError(), "_cuda_rms_gate_up_swiglu_gemv");
    return out;
}

std::tuple<Tensor, Tensor> cuda_gemv_residual_norm_stats(
    const Tensor& x,
    const Tensor& w,
    const std::optional<Tensor>& residual_opt,
    const std::optional<Tensor>& out_opt,
    const std::optional<Tensor>& sharded_sq_opt,
    bool emit_sharded_sq) {
    if (x.dim() != 1 && x.dim() != 2) {
        TP_THROW(RuntimeError, "_cuda_gemv_residual_norm_stats: x must be 1-D or 2-D");
    }
    if (w.dim() != 2) {
        TP_THROW(RuntimeError, "_cuda_gemv_residual_norm_stats: w must be [N, K]");
    }
    const bool is_1d = (x.dim() == 1);
    const int64_t B = is_1d ? 1 : x.size(0);
    const int64_t K = is_1d ? x.size(0) : x.size(1);
    const int64_t N = w.size(0);
    if (w.size(1) != K || (K & 7) != 0) {
        TP_THROW(RuntimeError, "_cuda_gemv_residual_norm_stats: K mismatch or not multiple of 8");
    }
    if (x.dtype() != DType::BFloat16 && x.dtype() != DType::Float16) {
        TP_THROW(NotImplementedError, "_cuda_gemv_residual_norm_stats: supports BF16/FP16 only");
    }
    if (w.dtype() != x.dtype()) {
        TP_THROW(RuntimeError, "_cuda_gemv_residual_norm_stats: dtype mismatch");
    }

    CUDAGuard guard(x.device());
    Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    Tensor w_c = w.is_contiguous() ? w : w.contiguous();
    const bool has_res = residual_opt.has_value() && residual_opt->defined();
    Tensor res_c;
    if (has_res) {
        if (residual_opt->numel() != B * N || residual_opt->dtype() != x_c.dtype()) {
            TP_THROW(RuntimeError, "_cuda_gemv_residual_norm_stats: residual shape/dtype mismatch");
        }
        res_c = residual_opt->is_contiguous() ? *residual_opt : residual_opt->contiguous();
    }

    std::vector<int64_t> out_shape = is_1d ? std::vector<int64_t>{N}
                                           : std::vector<int64_t>{B, N};
    Tensor out = (out_opt.has_value() && out_opt->defined())
        ? *out_opt
        : Tensor::empty(out_shape, x_c.dtype(), x_c.device());
    if (!out.is_contiguous() || out.numel() != B * N || out.dtype() != x_c.dtype()) {
        TP_THROW(RuntimeError, "_cuda_gemv_residual_norm_stats: invalid out buffer");
    }

    const int64_t num_ctas = (N + kDownRowsPerCta - 1) / kDownRowsPerCta;
    Tensor sq;
    if (emit_sharded_sq) {
        std::vector<int64_t> sq_shape = is_1d ? std::vector<int64_t>{num_ctas}
                                              : std::vector<int64_t>{B, num_ctas};
        sq = (sharded_sq_opt.has_value() && sharded_sq_opt->defined())
            ? *sharded_sq_opt
            : Tensor::empty(sq_shape, DType::Float32, x_c.device());
        if (!sq.is_contiguous() || sq.numel() < B * num_ctas || sq.dtype() != DType::Float32) {
            TP_THROW(RuntimeError, "_cuda_gemv_residual_norm_stats: invalid sharded_sq buffer");
        }
    } else {
        sq = Tensor::empty({0}, DType::Float32, x_c.device());
    }

    if (B == 0 || N == 0) return std::make_tuple(out, sq);
    if (!is_16b_aligned(x_c.data_ptr()) || !is_16b_aligned(w_c.data_ptr())) {
        TP_THROW(RuntimeError, "_cuda_gemv_residual_norm_stats: 16B alignment required");
    }

    const dim3 grid(static_cast<unsigned int>(num_ctas), static_cast<unsigned int>(B));
    auto stream = getCurrentCUDAStream().stream();

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        if (emit_sharded_sq) {
            gemv_residual_norm_stats_kernel<T, true>
                <<<grid, kDecodeThreads, 0, stream>>>(
                    reinterpret_cast<const T*>(x_c.data_ptr()),
                    reinterpret_cast<const T*>(w_c.data_ptr()),
                    has_res ? reinterpret_cast<const T*>(res_c.data_ptr()) : nullptr,
                    reinterpret_cast<T*>(out.data_ptr()),
                    static_cast<float*>(sq.data_ptr()),
                    K, N);
        } else {
            gemv_residual_norm_stats_kernel<T, false>
                <<<grid, kDecodeThreads, 0, stream>>>(
                    reinterpret_cast<const T*>(x_c.data_ptr()),
                    reinterpret_cast<const T*>(w_c.data_ptr()),
                    has_res ? reinterpret_cast<const T*>(res_c.data_ptr()) : nullptr,
                    reinterpret_cast<T*>(out.data_ptr()),
                    nullptr,
                    K, N);
        }
    };

    if (x_c.dtype() == DType::BFloat16) {
        launch(__nv_bfloat16{});
    } else {
        launch(__half{});
    }
    check_decode_gemv_cuda(cudaGetLastError(), "_cuda_gemv_residual_norm_stats");
    return std::make_tuple(out, sq);
}

Tensor cuda_rms_proj_gemv(
    const Tensor& x,
    const std::optional<Tensor>& rms_w_opt,
    const Tensor& w,
    const std::optional<Tensor>& sharded_sq_opt,
    const std::optional<Tensor>& out_opt,
    double eps,
    bool has_rms) {
    if (x.dim() != 1 && x.dim() != 2) {
        TP_THROW(RuntimeError, "_cuda_rms_proj_gemv: x must be 1-D or 2-D");
    }
    if (w.dim() != 2) {
        TP_THROW(RuntimeError, "_cuda_rms_proj_gemv: w must be [N, K]");
    }
    const bool is_1d = (x.dim() == 1);
    const int64_t B = is_1d ? 1 : x.size(0);
    const int64_t K = is_1d ? x.size(0) : x.size(1);
    const int64_t N = w.size(0);
    if (w.size(1) != K || (K & 7) != 0) {
        TP_THROW(RuntimeError, "_cuda_rms_proj_gemv: K mismatch or not multiple of 8");
    }
    if (x.dtype() != DType::BFloat16 && x.dtype() != DType::Float16) {
        TP_THROW(NotImplementedError, "_cuda_rms_proj_gemv: supports BF16/FP16 only");
    }
    if (w.dtype() != x.dtype()) {
        TP_THROW(RuntimeError, "_cuda_rms_proj_gemv: dtype mismatch");
    }

    CUDAGuard guard(x.device());
    Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    Tensor w_c = w.is_contiguous() ? w : w.contiguous();
    const bool has_w = has_rms && rms_w_opt.has_value() && rms_w_opt->defined();
    Tensor rw_c;
    if (has_w) {
        if (rms_w_opt->numel() != K || rms_w_opt->dtype() != x_c.dtype()) {
            TP_THROW(RuntimeError, "_cuda_rms_proj_gemv: rms_w shape/dtype mismatch");
        }
        rw_c = rms_w_opt->is_contiguous() ? *rms_w_opt : rms_w_opt->contiguous();
    }
    const bool has_sq = sharded_sq_opt.has_value() && sharded_sq_opt->defined() &&
                        sharded_sq_opt->numel() > 0;
    Tensor sq_c;
    int64_t num_shards = 0;
    if (has_sq) {
        sq_c = sharded_sq_opt->is_contiguous() ? *sharded_sq_opt : sharded_sq_opt->contiguous();
        if (sq_c.dtype() != DType::Float32 || (sq_c.numel() % B) != 0) {
            TP_THROW(RuntimeError, "_cuda_rms_proj_gemv: sharded_sq must be FP32 [B, S]");
        }
        num_shards = sq_c.numel() / B;
    }

    std::vector<int64_t> out_shape = is_1d ? std::vector<int64_t>{N}
                                           : std::vector<int64_t>{B, N};
    Tensor out = (out_opt.has_value() && out_opt->defined())
        ? *out_opt
        : Tensor::empty(out_shape, x_c.dtype(), x_c.device());
    if (!out.is_contiguous() || out.numel() != B * N || out.dtype() != x_c.dtype()) {
        TP_THROW(RuntimeError, "_cuda_rms_proj_gemv: invalid out buffer");
    }
    if (B == 0 || N == 0) return out;
    if (!is_16b_aligned(x_c.data_ptr()) || !is_16b_aligned(w_c.data_ptr()) ||
        (has_w && !is_16b_aligned(rw_c.data_ptr()))) {
        TP_THROW(RuntimeError, "_cuda_rms_proj_gemv: 16B alignment required");
    }

    const dim3 grid(
        static_cast<unsigned int>((N + kGuRowsPerCta - 1) / kGuRowsPerCta),
        static_cast<unsigned int>(B));
    const bool use_smem = (K <= kMaxSmemElems);
    const size_t smem_bytes = use_smem ? static_cast<size_t>(K) * 2 : 0;
    auto stream = getCurrentCUDAStream().stream();

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        if (use_smem) {
            rms_proj_gemv_kernel<T, true><<<grid, kDecodeThreads, smem_bytes, stream>>>(
                reinterpret_cast<const T*>(x_c.data_ptr()),
                has_w ? reinterpret_cast<const T*>(rw_c.data_ptr()) : nullptr,
                reinterpret_cast<const T*>(w_c.data_ptr()),
                has_sq ? static_cast<const float*>(sq_c.data_ptr()) : nullptr,
                reinterpret_cast<T*>(out.data_ptr()),
                K, N, num_shards, static_cast<float>(eps), has_rms);
        } else {
            rms_proj_gemv_kernel<T, false><<<grid, kDecodeThreads, 0, stream>>>(
                reinterpret_cast<const T*>(x_c.data_ptr()),
                has_w ? reinterpret_cast<const T*>(rw_c.data_ptr()) : nullptr,
                reinterpret_cast<const T*>(w_c.data_ptr()),
                has_sq ? static_cast<const float*>(sq_c.data_ptr()) : nullptr,
                reinterpret_cast<T*>(out.data_ptr()),
                K, N, num_shards, static_cast<float>(eps), has_rms);
        }
    };

    if (x_c.dtype() == DType::BFloat16) {
        launch(__nv_bfloat16{});
    } else {
        launch(__half{});
    }
    check_decode_gemv_cuda(cudaGetLastError(), "_cuda_rms_proj_gemv");
    return out;
}

Tensor cuda_rms_qkv_rope_kv_scatter_gemv(
    const Tensor& x,
    const std::optional<Tensor>& rms_w_opt,
    const Tensor& w_qkv,
    const Tensor& cos_table,
    const Tensor& sin_table,
    Tensor k_cache,
    Tensor v_cache,
    const std::optional<Tensor>& sharded_sq_opt,
    const std::optional<Tensor>& pos_tensor_opt,
    const std::optional<Tensor>& q_out_opt,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t pos_scalar,
    double eps,
    bool has_rms) {
    if (x.dim() != 1 && x.dim() != 2) {
        TP_THROW(RuntimeError, "_cuda_rms_qkv_rope_kv_scatter_gemv: x must be 1-D or 2-D");
    }
    const bool is_1d = (x.dim() == 1);
    const int64_t B = is_1d ? 1 : x.size(0);
    const int64_t H = is_1d ? x.size(0) : x.size(1);
    const int64_t expected_rows = (num_q_heads + 2 * num_kv_heads) * head_dim;
    if (w_qkv.dim() != 2 || w_qkv.size(0) != expected_rows || w_qkv.size(1) != H) {
        TP_THROW(RuntimeError, "_cuda_rms_qkv_rope_kv_scatter_gemv: w_qkv shape mismatch");
    }
    if ((H & 7) != 0 || (head_dim & 1) != 0) {
        TP_THROW(RuntimeError, "_cuda_rms_qkv_rope_kv_scatter_gemv: H%8==0 and head_dim%2==0 required");
    }
    if (x.dtype() != DType::BFloat16 && x.dtype() != DType::Float16) {
        TP_THROW(NotImplementedError, "_cuda_rms_qkv_rope_kv_scatter_gemv: supports BF16/FP16 only");
    }

    CUDAGuard guard(x.device());
    Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    Tensor w_c = w_qkv.is_contiguous() ? w_qkv : w_qkv.contiguous();
    Tensor cos_c = cos_table.is_contiguous() ? cos_table : cos_table.contiguous();
    Tensor sin_c = sin_table.is_contiguous() ? sin_table : sin_table.contiguous();
    if (cos_c.dtype() != x_c.dtype()) cos_c = cos_c.to(x_c.dtype()).contiguous();
    if (sin_c.dtype() != x_c.dtype()) sin_c = sin_c.to(x_c.dtype()).contiguous();
    const bool table_2d = (cos_c.dim() == 2);

    const bool has_w = has_rms && rms_w_opt.has_value() && rms_w_opt->defined();
    Tensor rw_c;
    if (has_w) {
        rw_c = rms_w_opt->is_contiguous() ? *rms_w_opt : rms_w_opt->contiguous();
    }
    const bool has_sq = sharded_sq_opt.has_value() && sharded_sq_opt->defined() &&
                        sharded_sq_opt->numel() > 0;
    Tensor sq_c;
    int64_t num_shards = 0;
    if (has_sq) {
        sq_c = sharded_sq_opt->is_contiguous() ? *sharded_sq_opt : sharded_sq_opt->contiguous();
        num_shards = sq_c.numel() / B;
    }

    const int64_t* pos_i64_ptr = nullptr;
    const int32_t* pos_i32_ptr = nullptr;
    Tensor pos_c;
    if (pos_tensor_opt.has_value() && pos_tensor_opt->defined()) {
        pos_c = pos_tensor_opt->is_contiguous() ? *pos_tensor_opt : pos_tensor_opt->contiguous();
        if (pos_c.dtype() == DType::Int64) {
            pos_i64_ptr = static_cast<const int64_t*>(pos_c.data_ptr());
        } else if (pos_c.dtype() == DType::Int32) {
            pos_i32_ptr = static_cast<const int32_t*>(pos_c.data_ptr());
        } else {
            TP_THROW(TypeError, "_cuda_rms_qkv_rope_kv_scatter_gemv: pos_tensor must be int32/int64");
        }
    }

    const int64_t q_dim = num_q_heads * head_dim;
    std::vector<int64_t> q_shape = is_1d ? std::vector<int64_t>{q_dim}
                                         : std::vector<int64_t>{B, q_dim};
    Tensor q_out = (q_out_opt.has_value() && q_out_opt->defined())
        ? *q_out_opt
        : Tensor::empty(q_shape, x_c.dtype(), x_c.device());

    int64_t stride_kb = 0, stride_kt = 0, stride_kh = 0;
    int64_t stride_vb = 0, stride_vt = 0, stride_vh = 0;
    if (k_cache.dim() == 3) {
        stride_kt = k_cache.stride(0);
        stride_kh = k_cache.stride(1);
        stride_vt = v_cache.stride(0);
        stride_vh = v_cache.stride(1);
    } else if (k_cache.dim() == 4) {
        stride_kb = k_cache.stride(0);
        stride_kt = k_cache.stride(1);
        stride_kh = k_cache.stride(2);
        stride_vb = v_cache.stride(0);
        stride_vt = v_cache.stride(1);
        stride_vh = v_cache.stride(2);
    } else {
        TP_THROW(RuntimeError, "_cuda_rms_qkv_rope_kv_scatter_gemv: k_cache/v_cache must be 3-D or 4-D");
    }

    const int64_t total_pairs = (num_q_heads + 2 * num_kv_heads) * (head_dim / 2);
    const dim3 grid(
        static_cast<unsigned int>((total_pairs + kQkvPairsPerCta - 1) / kQkvPairsPerCta),
        static_cast<unsigned int>(B));
    const bool use_smem = (H <= kMaxSmemElems);
    const size_t smem_bytes = use_smem ? static_cast<size_t>(H) * 2 : 0;
    auto stream = getCurrentCUDAStream().stream();

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        if (use_smem) {
            rms_qkv_rope_kv_scatter_gemv_kernel<T, true>
                <<<grid, kDecodeThreads, smem_bytes, stream>>>(
                    reinterpret_cast<const T*>(x_c.data_ptr()),
                    has_w ? reinterpret_cast<const T*>(rw_c.data_ptr()) : nullptr,
                    reinterpret_cast<const T*>(w_c.data_ptr()),
                    reinterpret_cast<const T*>(cos_c.data_ptr()),
                    reinterpret_cast<const T*>(sin_c.data_ptr()),
                    has_sq ? static_cast<const float*>(sq_c.data_ptr()) : nullptr,
                    pos_i64_ptr, pos_i32_ptr,
                    reinterpret_cast<T*>(q_out.data_ptr()),
                    reinterpret_cast<T*>(k_cache.data_ptr()),
                    reinterpret_cast<T*>(v_cache.data_ptr()),
                    H, num_q_heads, num_kv_heads, head_dim, num_shards, pos_scalar,
                    table_2d, stride_kb, stride_kt, stride_kh, stride_vb, stride_vt,
                    stride_vh, static_cast<float>(eps), has_rms);
        } else {
            rms_qkv_rope_kv_scatter_gemv_kernel<T, false>
                <<<grid, kDecodeThreads, 0, stream>>>(
                    reinterpret_cast<const T*>(x_c.data_ptr()),
                    has_w ? reinterpret_cast<const T*>(rw_c.data_ptr()) : nullptr,
                    reinterpret_cast<const T*>(w_c.data_ptr()),
                    reinterpret_cast<const T*>(cos_c.data_ptr()),
                    reinterpret_cast<const T*>(sin_c.data_ptr()),
                    has_sq ? static_cast<const float*>(sq_c.data_ptr()) : nullptr,
                    pos_i64_ptr, pos_i32_ptr,
                    reinterpret_cast<T*>(q_out.data_ptr()),
                    reinterpret_cast<T*>(k_cache.data_ptr()),
                    reinterpret_cast<T*>(v_cache.data_ptr()),
                    H, num_q_heads, num_kv_heads, head_dim, num_shards, pos_scalar,
                    table_2d, stride_kb, stride_kt, stride_kh, stride_vb, stride_vt,
                    stride_vh, static_cast<float>(eps), has_rms);
        }
    };

    if (x_c.dtype() == DType::BFloat16) {
        launch(__nv_bfloat16{});
    } else {
        launch(__half{});
    }
    check_decode_gemv_cuda(cudaGetLastError(), "_cuda_rms_qkv_rope_kv_scatter_gemv");
    return q_out;
}

Tensor cuda_gqa_decode_attention(
    const Tensor& q,
    const Tensor& k_cache,
    const Tensor& v_cache,
    const std::optional<Tensor>& pos_tensor_opt,
    const std::optional<Tensor>& out_opt,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t pos_scalar,
    double sm_scale) {
    if (q.dtype() != DType::BFloat16 && q.dtype() != DType::Float16) {
        TP_THROW(NotImplementedError, "_cuda_gqa_decode_attention: supports BF16/FP16 only");
    }
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        TP_THROW(NotImplementedError, "_cuda_gqa_decode_attention: supports head_dim in {64, 128, 256}");
    }
    const int64_t q_dim = num_q_heads * head_dim;
    const int64_t B = q.numel() / q_dim;
    if (B * q_dim != q.numel()) {
        TP_THROW(RuntimeError, "_cuda_gqa_decode_attention: q numel mismatch");
    }

    CUDAGuard guard(q.device());
    Tensor q_c = q.is_contiguous() ? q : q.contiguous();
    Tensor out = (out_opt.has_value() && out_opt->defined())
        ? *out_opt
        : Tensor::empty(static_cast<std::vector<int64_t>>(q_c.shape()), q_c.dtype(), q_c.device());

    const int64_t* pos_i64_ptr = nullptr;
    const int32_t* pos_i32_ptr = nullptr;
    Tensor pos_c;
    if (pos_tensor_opt.has_value() && pos_tensor_opt->defined()) {
        pos_c = pos_tensor_opt->is_contiguous() ? *pos_tensor_opt : pos_tensor_opt->contiguous();
        if (pos_c.dtype() == DType::Int64) {
            pos_i64_ptr = static_cast<const int64_t*>(pos_c.data_ptr());
        } else if (pos_c.dtype() == DType::Int32) {
            pos_i32_ptr = static_cast<const int32_t*>(pos_c.data_ptr());
        } else {
            TP_THROW(TypeError, "_cuda_gqa_decode_attention: pos_tensor must be int32/int64");
        }
    }

    int64_t stride_kb = 0, stride_kt = 0, stride_kh = 0;
    int64_t stride_vb = 0, stride_vt = 0, stride_vh = 0;
    if (k_cache.dim() == 3) {
        stride_kt = k_cache.stride(0);
        stride_kh = k_cache.stride(1);
        stride_vt = v_cache.stride(0);
        stride_vh = v_cache.stride(1);
    } else if (k_cache.dim() == 4) {
        stride_kb = k_cache.stride(0);
        stride_kt = k_cache.stride(1);
        stride_kh = k_cache.stride(2);
        stride_vb = v_cache.stride(0);
        stride_vt = v_cache.stride(1);
        stride_vh = v_cache.stride(2);
    } else {
        TP_THROW(RuntimeError, "_cuda_gqa_decode_attention: k_cache/v_cache must be 3-D or 4-D");
    }

    const dim3 grid(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(B));
    auto stream = getCurrentCUDAStream().stream();

    auto launch = [&](auto tag) {
        using T = decltype(tag);
        if (head_dim == 64) {
            gqa_decode_attention_kernel<T, 64><<<grid, kAttnThreads, 0, stream>>>(
                reinterpret_cast<const T*>(q_c.data_ptr()),
                reinterpret_cast<const T*>(k_cache.data_ptr()),
                reinterpret_cast<const T*>(v_cache.data_ptr()),
                pos_i64_ptr, pos_i32_ptr,
                reinterpret_cast<T*>(out.data_ptr()),
                num_q_heads, num_kv_heads, pos_scalar, static_cast<float>(sm_scale),
                stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh);
        } else if (head_dim == 128) {
            gqa_decode_attention_kernel<T, 128><<<grid, kAttnThreads, 0, stream>>>(
                reinterpret_cast<const T*>(q_c.data_ptr()),
                reinterpret_cast<const T*>(k_cache.data_ptr()),
                reinterpret_cast<const T*>(v_cache.data_ptr()),
                pos_i64_ptr, pos_i32_ptr,
                reinterpret_cast<T*>(out.data_ptr()),
                num_q_heads, num_kv_heads, pos_scalar, static_cast<float>(sm_scale),
                stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh);
        } else {
            gqa_decode_attention_kernel<T, 256><<<grid, kAttnThreads, 0, stream>>>(
                reinterpret_cast<const T*>(q_c.data_ptr()),
                reinterpret_cast<const T*>(k_cache.data_ptr()),
                reinterpret_cast<const T*>(v_cache.data_ptr()),
                pos_i64_ptr, pos_i32_ptr,
                reinterpret_cast<T*>(out.data_ptr()),
                num_q_heads, num_kv_heads, pos_scalar, static_cast<float>(sm_scale),
                stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh);
        }
    };

    if (q_c.dtype() == DType::BFloat16) {
        launch(__nv_bfloat16{});
    } else {
        launch(__half{});
    }
    check_decode_gemv_cuda(cudaGetLastError(), "_cuda_gqa_decode_attention");
    return out;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, DecodeGemvKernels) {
    m.impl("_cuda_rms_gate_up_swiglu_gemv", cuda_rms_gate_up_swiglu_gemv);
    m.impl("_cuda_gemv_residual_norm_stats", cuda_gemv_residual_norm_stats);
    m.impl("_cuda_rms_proj_gemv", cuda_rms_proj_gemv);
    m.impl("_cuda_rms_qkv_rope_kv_scatter_gemv", cuda_rms_qkv_rope_kv_scatter_gemv);
    m.impl("_cuda_gqa_decode_attention", cuda_gqa_decode_attention);
}

}  // namespace cuda
}  // namespace tensorplay
