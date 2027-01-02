// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA kernels for continuous-field physics attention, geometric
// neighborhood search, and fused cross entropy.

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

namespace tensorplay {
namespace cuda {

#if defined(TP_THROW)
#undef TP_THROW
#endif
#define TP_THROW(err_type, ...)                                               \
  throw ::tensorplay::err_type(                                               \
      {__FILE__, __func__, __LINE__},                                         \
      ::tensorplay::detail::format_msg(__VA_ARGS__))

namespace {

#define TP_PHYSICS_CUDA_CHECK(cond)                                           \
  do {                                                                        \
    cudaError_t err__ = (cond);                                               \
    if (err__ != cudaSuccess) {                                               \
      TP_THROW(RuntimeError,                                                  \
               std::string("CUDA error: ") + cudaGetErrorString(err__));      \
    }                                                                         \
  } while (0)

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ float to_f32<double>(double v) {
  return static_cast<float>(v);
}
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename AccT, typename T>
__device__ __forceinline__ AccT to_acc(T v) {
  return static_cast<AccT>(to_f32(v));
}

template <>
__device__ __forceinline__ double to_acc<double, double>(double v) {
  return v;
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ double from_f32<double>(float v) {
  return static_cast<double>(v);
}
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

template <typename T, typename AccT>
__device__ __forceinline__ T from_acc(AccT v) {
  return from_f32<T>(static_cast<float>(v));
}
template <>
__device__ __forceinline__ double from_acc<double, double>(double v) {
  return v;
}

template <typename AccT>
__device__ __forceinline__ AccT dev_exp(AccT v);
template <>
__device__ __forceinline__ float dev_exp<float>(float v) {
  return __expf(v);
}
template <>
__device__ __forceinline__ double dev_exp<double>(double v) {
  return ::exp(v);
}

template <typename AccT>
__device__ __forceinline__ AccT dev_sqrt(AccT v);
template <>
__device__ __forceinline__ float dev_sqrt<float>(float v) {
  return ::sqrtf(v);
}
template <>
__device__ __forceinline__ double dev_sqrt<double>(double v) {
  return ::sqrt(v);
}

template <typename AccT>
__device__ __forceinline__ AccT warp_reduce_sum(AccT v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffffffffffull, v, offset);
  }
  return v;
}

template <typename AccT>
__device__ __forceinline__ AccT warp_reduce_max(AccT v) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    AccT other = __shfl_xor_sync(0xffffffffffffffffull, v, offset);
    v = other > v ? other : v;
  }
  return v;
}

// ---------------------------------------------------------------------------
// 1. Physics-Slice Aggregate Forward & Backward (shared-memory tiled, zero
//    [BH, N, M] global materialization)
// ---------------------------------------------------------------------------

// Fast shared-memory tiled forward for FP32 accumulation (bank-conflict-free
// odd strides M_PAD / D_PAD; zero per-point global atomics).
constexpr int kTileN = 32;
constexpr int kFwdThreads = 256;

template <typename FeatT, typename LogitT>
__global__ void physics_slice_fwd_tiled_f32_kernel(
    const FeatT* __restrict__ feat,
    const LogitT* __restrict__ logits,
    const float* __restrict__ point_mask,
    float* __restrict__ num_out,
    float* __restrict__ den_out,
    int64_t N,
    int64_t M,
    int64_t D,
    int64_t H,
    int64_t M_pad,
    int64_t D_pad,
    float inv_temp,
    bool has_mask) {
  extern __shared__ float smem[];
  // Layout: smem_w [kTileN, M_pad] | smem_f [kTileN, D_pad]
  float* smem_w = smem;
  float* smem_f = smem + kTileN * M_pad;

  const int64_t bh = static_cast<int64_t>(blockIdx.y);
  const int64_t b = bh / H;
  const int tid = threadIdx.x;
  const int warps_per_block = blockDim.x / warpSize;
  const int warp_id = tid / warpSize;
  const int lane = tid % warpSize;

  constexpr int kMaxPerThread = 64;
  float acc_num[kMaxPerThread];
  const int64_t total_md = M * D;
  int count_md = 0;
  for (int64_t idx = tid; idx < total_md; idx += blockDim.x) {
    acc_num[count_md++] = 0.0f;
  }
  float acc_den = 0.0f;

  const int64_t tiles_total = (N + kTileN - 1) / kTileN;
  const int64_t tiles_per_block = (tiles_total + gridDim.x - 1) / gridDim.x;
  const int64_t tile_start = static_cast<int64_t>(blockIdx.x) * tiles_per_block;
  const int64_t tile_end = min(tiles_total, tile_start + tiles_per_block);

  for (int64_t tile = tile_start; tile < tile_end; ++tile) {
    const int64_t n0 = tile * kTileN;
    const int64_t rem_n = N - n0;
    const int64_t valid_n = rem_n < kTileN ? rem_n : static_cast<int64_t>(kTileN);

    for (int r = warp_id; r < valid_n; r += warps_per_block) {
      const int64_t n = n0 + r;
      const float pm = has_mask ? point_mask[b * N + n] : 1.0f;
      const int64_t l_base = (bh * N + n) * M;
      float* w_row = smem_w + r * M_pad;
      if (pm == 0.0f) {
        for (int64_t m = lane; m < M; m += warpSize) {
          w_row[m] = 0.0f;
        }
        continue;
      }
      float peak = -FLT_MAX;
      for (int64_t m = lane; m < M; m += warpSize) {
        const float v = to_f32(logits[l_base + m]) * inv_temp;
        peak = v > peak ? v : peak;
      }
      peak = warp_reduce_max(peak);

      float sum_exp = 0.0f;
      for (int64_t m = lane; m < M; m += warpSize) {
        const float e = __expf(to_f32(logits[l_base + m]) * inv_temp - peak);
        w_row[m] = e;
        sum_exp += e;
      }
      sum_exp = warp_reduce_sum(sum_exp);
      const float inv_sum = pm / fmaxf(sum_exp, 1e-20f);
      for (int64_t m = lane; m < M; m += warpSize) {
        w_row[m] *= inv_sum;
      }
    }

    const int64_t total_fd = valid_n * D;
    const int64_t f_tile_base = (bh * N + n0) * D;
    for (int64_t idx = tid; idx < total_fd; idx += blockDim.x) {
      const int64_t r = idx / D;
      const int64_t d = idx % D;
      smem_f[r * D_pad + d] = to_f32(feat[f_tile_base + idx]);
    }
    __syncthreads();

    if (tid < M) {
      float d_sum = 0.0f;
      for (int r = 0; r < valid_n; ++r) {
        d_sum += smem_w[r * M_pad + tid];
      }
      acc_den += d_sum;
    }

    int slot = 0;
    for (int64_t idx = tid; idx < total_md; idx += blockDim.x) {
      const int64_t m = idx / D;
      const int64_t d = idx % D;
      float s = acc_num[slot];
#pragma unroll 4
      for (int r = 0; r < valid_n; ++r) {
        s = fmaf(smem_w[r * M_pad + m], smem_f[r * D_pad + d], s);
      }
      acc_num[slot++] = s;
    }
    __syncthreads();
  }

  const int64_t out_n_base = bh * M * D;
  const int64_t out_d_base = bh * M;
  if (tid < M) {
    atomicAdd(den_out + out_d_base + tid, acc_den);
  }
  int slot = 0;
  for (int64_t idx = tid; idx < total_md; idx += blockDim.x) {
    atomicAdd(num_out + out_n_base + idx, acc_num[slot++]);
  }
}

// Bank-conflict-free tiled backward for FP32 accumulation (M <= 128, D <= 128):
// stages grad_num [M, D_pad] and grad_den [M] into shared memory once per
// block with odd stride D_pad (gcd(D_pad, 32) == 1 -> zero bank conflicts),
// processes kBwdTileN=32 points per tile with 4-row register reuse of grad_num.
constexpr int kBwdThreads = 256;
constexpr int kBwdTileN = 32;
constexpr int kBwdTilesPerBlock = 4;

template <typename FeatT, typename LogitT>
__global__ void physics_slice_bwd_tiled_f32_kernel(
    const float* __restrict__ grad_num,
    const float* __restrict__ grad_den,
    const FeatT* __restrict__ feat,
    const LogitT* __restrict__ logits,
    const float* __restrict__ point_mask,
    FeatT* __restrict__ g_feat_out,
    LogitT* __restrict__ g_logits_out,
    int64_t N,
    int64_t M,
    int64_t D,
    int64_t H,
    int64_t M_pad,
    int64_t D_pad,
    float inv_temp,
    bool has_mask) {
  extern __shared__ float smem[];
  // Layout:
  //   smem_gn [M, D_pad]
  //   smem_gd [M]
  //   smem_w  [kBwdTileN, M_pad]
  //   smem_f  [kBwdTileN, D_pad]
  //   smem_pm [kBwdTileN]
  float* smem_gn = smem;
  float* smem_gd = smem_gn + M * D_pad;
  float* smem_w = smem_gd + M;
  float* smem_f = smem_w + kBwdTileN * M_pad;
  float* smem_pm = smem_f + kBwdTileN * D_pad;

  const int64_t bh = static_cast<int64_t>(blockIdx.y);
  const int64_t b = bh / H;
  const int tid = threadIdx.x;
  const int warps_per_block = blockDim.x / warpSize;  // 8
  const int warp_id = tid / warpSize;
  const int lane = tid % warpSize;

  // Stage grad_num [M, D_pad] and grad_den [M] once per block.
  const int64_t gn_base = bh * M * D;
  const int64_t gd_base = bh * M;
  for (int64_t idx = tid; idx < M * D; idx += blockDim.x) {
    const int64_t m = idx / D;
    const int64_t d = idx % D;
    smem_gn[m * D_pad + d] = grad_num[gn_base + idx];
  }
  for (int64_t m = tid; m < M; m += blockDim.x) {
    smem_gd[m] = grad_den[gd_base + m];
  }
  __syncthreads();

  const int64_t block_tile_start = static_cast<int64_t>(blockIdx.x) * kBwdTilesPerBlock;

  for (int t_idx = 0; t_idx < kBwdTilesPerBlock; ++t_idx) {
    const int64_t n0 = (block_tile_start + t_idx) * kBwdTileN;
    if (n0 >= N) {
      break;
    }
    const int64_t rem_n = N - n0;
    const int64_t valid_n = rem_n < kBwdTileN ? rem_n : static_cast<int64_t>(kBwdTileN);

    // Step 1: Compute softmax p[r, m] into smem_w and load pm[r].
    for (int r = warp_id; r < valid_n; r += warps_per_block) {
      const int64_t n = n0 + r;
      const float pm = has_mask ? point_mask[b * N + n] : 1.0f;
      if (lane == 0) {
        smem_pm[r] = pm;
      }
      const int64_t l_base = (bh * N + n) * M;
      float* w_row = smem_w + r * M_pad;
      if (pm == 0.0f) {
        for (int64_t m = lane; m < M; m += warpSize) {
          w_row[m] = 0.0f;
        }
        continue;
      }
      float peak = -FLT_MAX;
      for (int64_t m = lane; m < M; m += warpSize) {
        const float v = to_f32(logits[l_base + m]) * inv_temp;
        peak = v > peak ? v : peak;
      }
      peak = warp_reduce_max(peak);

      float sum_exp = 0.0f;
      for (int64_t m = lane; m < M; m += warpSize) {
        const float e = __expf(to_f32(logits[l_base + m]) * inv_temp - peak);
        w_row[m] = e;
        sum_exp += e;
      }
      sum_exp = warp_reduce_sum(sum_exp);
      const float inv_sum = 1.0f / fmaxf(sum_exp, 1e-20f);
      for (int64_t m = lane; m < M; m += warpSize) {
        w_row[m] *= inv_sum;
      }
    }

    // Cooperatively load feat[n0..n0+valid_n, 0..D] into bank-conflict-free smem_f.
    const int64_t f_tile_base = (bh * N + n0) * D;
    const int64_t total_fd = valid_n * D;
    for (int64_t idx = tid; idx < total_fd; idx += blockDim.x) {
      const int64_t r = idx / D;
      const int64_t d = idx % D;
      smem_f[r * D_pad + d] = to_f32(feat[f_tile_base + idx]);
    }
    __syncthreads();

    // Step 2: g_feat = (p * pm) @ smem_gn (coalesced across d, broadcast across w).
    for (int64_t idx = tid; idx < total_fd; idx += blockDim.x) {
      const int64_t r = idx / D;
      const int64_t d = idx % D;
      const float pm = smem_pm[r];
      if (pm == 0.0f) {
        g_feat_out[f_tile_base + idx] = from_f32<FeatT>(0.0f);
        continue;
      }
      const float* w_row = smem_w + r * M_pad;
      float acc = 0.0f;
#pragma unroll 4
      for (int64_t m = 0; m < M; ++m) {
        acc = fmaf(w_row[m], smem_gn[m * D_pad + d], acc);
      }
      g_feat_out[f_tile_base + idx] = from_f32<FeatT>(acc * pm);
    }

    // Step 3: g_logits via 4-row register-reused GEMM smem_f @ smem_gn^T + softmax Jacobian.
    // Warp warp_id owns up to 4 contiguous rows: r0 = warp_id * 4 .. r0 + 3.
    const int r0 = warp_id * 4;
    if (r0 < valid_n) {
      const int nr = (valid_n - r0) < 4 ? static_cast<int>(valid_n - r0) : 4;
      float pm0 = smem_pm[r0];
      float pm1 = (nr > 1) ? smem_pm[r0 + 1] : 0.0f;
      float pm2 = (nr > 2) ? smem_pm[r0 + 2] : 0.0f;
      float pm3 = (nr > 3) ? smem_pm[r0 + 3] : 0.0f;

      const float* f0 = smem_f + r0 * D_pad;
      const float* f1 = smem_f + (r0 + 1) * D_pad;
      const float* f2 = smem_f + (r0 + 2) * D_pad;
      const float* f3 = smem_f + (r0 + 3) * D_pad;

      const float* w0 = smem_w + r0 * M_pad;
      const float* w1 = smem_w + (r0 + 1) * M_pad;
      const float* w2 = smem_w + (r0 + 2) * M_pad;
      const float* w3 = smem_w + (r0 + 3) * M_pad;

      float gp0[4], gp1[4], gp2[4], gp3[4];
      float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
      int s_idx = 0;

      for (int64_t m = lane; m < M; m += warpSize) {
        const float gd_m = smem_gd[m];
        const float* gn_row = smem_gn + m * D_pad;  // odd stride D_pad -> ZERO bank conflicts!
        float d0 = gd_m, d1 = gd_m, d2 = gd_m, d3 = gd_m;
#pragma unroll 4
        for (int64_t d = 0; d < D; ++d) {
          const float gval = gn_row[d];
          d0 = fmaf(f0[d], gval, d0);
          if (nr > 1) d1 = fmaf(f1[d], gval, d1);
          if (nr > 2) d2 = fmaf(f2[d], gval, d2);
          if (nr > 3) d3 = fmaf(f3[d], gval, d3);
        }
        const float v0 = d0 * pm0;
        const float v1 = d1 * pm1;
        const float v2 = d2 * pm2;
        const float v3 = d3 * pm3;
        gp0[s_idx] = v0;
        gp1[s_idx] = v1;
        gp2[s_idx] = v2;
        gp3[s_idx] = v3;
        dg0 = fmaf(w0[m], v0, dg0);
        if (nr > 1) dg1 = fmaf(w1[m], v1, dg1);
        if (nr > 2) dg2 = fmaf(w2[m], v2, dg2);
        if (nr > 3) dg3 = fmaf(w3[m], v3, dg3);
        ++s_idx;
      }

      dg0 = warp_reduce_sum(dg0);
      if (nr > 1) dg1 = warp_reduce_sum(dg1);
      if (nr > 2) dg2 = warp_reduce_sum(dg2);
      if (nr > 3) dg3 = warp_reduce_sum(dg3);

      const int64_t l0_base = (bh * N + n0 + r0) * M;
      s_idx = 0;
      for (int64_t m = lane; m < M; m += warpSize) {
        g_logits_out[l0_base + m] =
            from_f32<LogitT>(pm0 == 0.0f ? 0.0f : w0[m] * (gp0[s_idx] - dg0) * inv_temp);
        if (nr > 1) {
          g_logits_out[l0_base + M + m] =
              from_f32<LogitT>(pm1 == 0.0f ? 0.0f : w1[m] * (gp1[s_idx] - dg1) * inv_temp);
        }
        if (nr > 2) {
          g_logits_out[l0_base + 2 * M + m] =
              from_f32<LogitT>(pm2 == 0.0f ? 0.0f : w2[m] * (gp2[s_idx] - dg2) * inv_temp);
        }
        if (nr > 3) {
          g_logits_out[l0_base + 3 * M + m] =
              from_f32<LogitT>(pm3 == 0.0f ? 0.0f : w3[m] * (gp3[s_idx] - dg3) * inv_temp);
        }
        ++s_idx;
      }
    }
    __syncthreads();
  }
}

// Generic fallback kernel supporting arbitrary M, D and float64 accumulation.
template <typename FeatT, typename LogitT, typename AccT>
__global__ void physics_slice_fwd_generic_kernel(
    const FeatT* __restrict__ feat,
    const LogitT* __restrict__ logits,
    const float* __restrict__ point_mask,
    AccT* __restrict__ num_out,
    AccT* __restrict__ den_out,
    int64_t N,
    int64_t M,
    int64_t D,
    int64_t H,
    AccT inv_temp,
    bool has_mask) {
  const int64_t bh = static_cast<int64_t>(blockIdx.y);
  const int64_t b = bh / H;
  const int warps_per_block = blockDim.x / warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const int lane = threadIdx.x % warpSize;

  const int64_t stride = static_cast<int64_t>(gridDim.x) * warps_per_block;
  const int64_t start_n = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_id;

  const int64_t out_n_base = bh * M * D;
  const int64_t out_d_base = bh * M;

  for (int64_t n = start_n; n < N; n += stride) {
    const AccT pm = has_mask ? static_cast<AccT>(point_mask[b * N + n]) : AccT(1);
    if (pm == AccT(0)) {
      continue;
    }

    const int64_t l_base = (bh * N + n) * M;
    const int64_t f_base = (bh * N + n) * D;

    AccT peak = -AccT(1e30);
    for (int64_t m = lane; m < M; m += warpSize) {
      const AccT v = to_acc<AccT>(logits[l_base + m]) * inv_temp;
      peak = v > peak ? v : peak;
    }
    peak = warp_reduce_max(peak);

    AccT sum_exp = AccT(0);
    for (int64_t m = lane; m < M; m += warpSize) {
      const AccT v = to_acc<AccT>(logits[l_base + m]) * inv_temp;
      sum_exp += dev_exp(v - peak);
    }
    sum_exp = warp_reduce_sum(sum_exp);
    const AccT inv_sum = pm / (sum_exp > AccT(1e-20) ? sum_exp : AccT(1e-20));

    for (int64_t m = 0; m < M; ++m) {
      AccT w = AccT(0);
      if (lane == 0) {
        const AccT v = to_acc<AccT>(logits[l_base + m]) * inv_temp;
        w = dev_exp(v - peak) * inv_sum;
        atomicAdd(den_out + out_d_base + m, w);
      }
      w = __shfl_sync(0xffffffffffffffffull, w, 0);
      for (int64_t d = lane; d < D; d += warpSize) {
        const AccT fv = to_acc<AccT>(feat[f_base + d]);
        atomicAdd(num_out + out_n_base + m * D + d, w * fv);
      }
    }
  }
}

template <typename FeatT, typename LogitT, typename AccT>
__global__ void physics_slice_bwd_generic_kernel(
    const AccT* __restrict__ grad_num,
    const AccT* __restrict__ grad_den,
    const FeatT* __restrict__ feat,
    const LogitT* __restrict__ logits,
    const float* __restrict__ point_mask,
    FeatT* __restrict__ g_feat_out,
    LogitT* __restrict__ g_logits_out,
    int64_t N,
    int64_t M,
    int64_t D,
    int64_t H,
    AccT inv_temp,
    bool has_mask) {
  const int64_t bh = static_cast<int64_t>(blockIdx.y);
  const int64_t b = bh / H;
  const int warps_per_block = blockDim.x / warpSize;
  const int warp_id = threadIdx.x / warpSize;
  const int lane = threadIdx.x % warpSize;

  const int64_t n = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_id;
  if (n >= N) {
    return;
  }

  const int64_t l_base = (bh * N + n) * M;
  const int64_t f_base = (bh * N + n) * D;
  const AccT pm = has_mask ? static_cast<AccT>(point_mask[b * N + n]) : AccT(1);

  if (pm == AccT(0)) {
    for (int64_t d = lane; d < D; d += warpSize) {
      g_feat_out[f_base + d] = from_acc<FeatT, AccT>(AccT(0));
    }
    for (int64_t m = lane; m < M; m += warpSize) {
      g_logits_out[l_base + m] = from_acc<LogitT, AccT>(AccT(0));
    }
    return;
  }

  const int64_t gn_base = bh * M * D;
  const int64_t gd_base = bh * M;

  AccT peak = -AccT(1e30);
  for (int64_t m = lane; m < M; m += warpSize) {
    const AccT v = to_acc<AccT>(logits[l_base + m]) * inv_temp;
    peak = v > peak ? v : peak;
  }
  peak = warp_reduce_max(peak);

  AccT sum_exp = AccT(0);
  for (int64_t m = lane; m < M; m += warpSize) {
    const AccT v = to_acc<AccT>(logits[l_base + m]) * inv_temp;
    sum_exp += dev_exp(v - peak);
  }
  sum_exp = warp_reduce_sum(sum_exp);
  const AccT inv_sum = AccT(1) / (sum_exp > AccT(1e-20) ? sum_exp : AccT(1e-20));

  for (int64_t d = lane; d < D; d += warpSize) {
    AccT acc = AccT(0);
    for (int64_t m = 0; m < M; ++m) {
      const AccT v = to_acc<AccT>(logits[l_base + m]) * inv_temp;
      const AccT p_m = dev_exp(v - peak) * inv_sum;
      acc += (p_m * pm) * grad_num[gn_base + m * D + d];
    }
    g_feat_out[f_base + d] = from_acc<FeatT, AccT>(acc);
  }

  AccT dot_gp = AccT(0);
  for (int64_t m = 0; m < M; ++m) {
    AccT partial = AccT(0);
    for (int64_t d = lane; d < D; d += warpSize) {
      partial += to_acc<AccT>(feat[f_base + d]) * grad_num[gn_base + m * D + d];
    }
    AccT dot = warp_reduce_sum(partial);
    if (lane == 0) {
      const AccT v = to_acc<AccT>(logits[l_base + m]) * inv_temp;
      const AccT p_m = dev_exp(v - peak) * inv_sum;
      const AccT g_pm = (dot + grad_den[gd_base + m]) * pm;
      dot_gp += p_m * g_pm;
      g_logits_out[l_base + m] = from_acc<LogitT, AccT>(g_pm);
    }
  }
  dot_gp = __shfl_sync(0xffffffffffffffffull, dot_gp, 0);

  for (int64_t m = lane; m < M; m += warpSize) {
    const AccT v = to_acc<AccT>(logits[l_base + m]) * inv_temp;
    const AccT p_m = dev_exp(v - peak) * inv_sum;
    const AccT g_pm = to_acc<AccT>(g_logits_out[l_base + m]);
    const AccT gl = p_m * (g_pm - dot_gp) * inv_temp;
    g_logits_out[l_base + m] = from_acc<LogitT, AccT>(gl);
  }
}

// ---------------------------------------------------------------------------
// 2. Native CUDA Shared-Memory Tiled k-Nearest Neighbors (zero O(B*N*M) HBM)
// ---------------------------------------------------------------------------

constexpr int kKnnMaxRegK = 32;
constexpr int kKnnBlock = 128;
constexpr int kKnnTileM = 128;

// Fast specialized 3-D point cloud kernel (stages support coordinates in
// shared memory so every block loads support only once per 128 queries).
template <typename T, typename AccT>
__global__ void knn_search_3d_tiled_kernel(
    const T* __restrict__ query,
    const T* __restrict__ support,
    T* __restrict__ dists_out,
    int64_t* __restrict__ idx_out,
    int64_t N,
    int64_t M,
    int64_t K,
    bool return_squared) {
  __shared__ AccT sx[kKnnTileM];
  __shared__ AccT sy[kKnnTileM];
  __shared__ AccT sz[kKnnTileM];

  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = (n < N);

  AccT qx = AccT(0), qy = AccT(0), qz = AccT(0);
  if (active) {
    const int64_t q_base = (b * N + n) * 3;
    qx = to_acc<AccT>(query[q_base + 0]);
    qy = to_acc<AccT>(query[q_base + 1]);
    qz = to_acc<AccT>(query[q_base + 2]);
  }

  AccT best_d[kKnnMaxRegK];
  int64_t best_i[kKnnMaxRegK];
  for (int64_t j = 0; j < K; ++j) {
    best_d[j] = AccT(1e38);
    best_i[j] = -1;
  }

  const int64_t s_batch = b * M * 3;
  for (int64_t m0 = 0; m0 < M; m0 += kKnnTileM) {
    const int64_t rem_m = M - m0;
    const int64_t tile_len = rem_m < kKnnTileM ? rem_m : static_cast<int64_t>(kKnnTileM);
    if (threadIdx.x < tile_len) {
      const int64_t s_base = s_batch + (m0 + threadIdx.x) * 3;
      sx[threadIdx.x] = to_acc<AccT>(support[s_base + 0]);
      sy[threadIdx.x] = to_acc<AccT>(support[s_base + 1]);
      sz[threadIdx.x] = to_acc<AccT>(support[s_base + 2]);
    }
    __syncthreads();

    if (active) {
      AccT worst = best_d[K - 1];
      for (int t = 0; t < tile_len; ++t) {
        const AccT dx = qx - sx[t];
        const AccT dy = qy - sy[t];
        const AccT dz = qz - sz[t];
        const AccT dist2 = dx * dx + dy * dy + dz * dz;
        if (dist2 < worst) {
          int64_t pos = K - 1;
          while (pos > 0 && dist2 < best_d[pos - 1]) {
            best_d[pos] = best_d[pos - 1];
            best_i[pos] = best_i[pos - 1];
            --pos;
          }
          best_d[pos] = dist2;
          best_i[pos] = m0 + t;
          worst = best_d[K - 1];
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    const int64_t out_base = (b * N + n) * K;
    for (int64_t j = 0; j < K; ++j) {
      const AccT val =
          return_squared ? best_d[j] : dev_sqrt(best_d[j] > AccT(0) ? best_d[j] : AccT(0));
      dists_out[out_base + j] = from_acc<T, AccT>(val);
      idx_out[out_base + j] = best_i[j];
    }
  }
}

template <typename T, typename AccT>
__global__ void knn_search_nd_kernel(
    const T* __restrict__ query,
    const T* __restrict__ support,
    T* __restrict__ dists_out,
    int64_t* __restrict__ idx_out,
    int64_t N,
    int64_t M,
    int64_t D,
    int64_t K,
    bool return_squared) {
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n >= N) {
    return;
  }

  AccT best_d[kKnnMaxRegK];
  int64_t best_i[kKnnMaxRegK];
  for (int64_t j = 0; j < K; ++j) {
    best_d[j] = AccT(1e38);
    best_i[j] = -1;
  }

  const int64_t q_base = (b * N + n) * D;
  const int64_t s_batch = b * M * D;

  for (int64_t m = 0; m < M; ++m) {
    AccT dist2 = AccT(0);
    const int64_t s_base = s_batch + m * D;
    for (int64_t d = 0; d < D; ++d) {
      const AccT diff = to_acc<AccT>(query[q_base + d]) - to_acc<AccT>(support[s_base + d]);
      dist2 += diff * diff;
    }
    if (dist2 < best_d[K - 1]) {
      int64_t pos = K - 1;
      while (pos > 0 && dist2 < best_d[pos - 1]) {
        best_d[pos] = best_d[pos - 1];
        best_i[pos] = best_i[pos - 1];
        --pos;
      }
      best_d[pos] = dist2;
      best_i[pos] = m;
    }
  }

  const int64_t out_base = (b * N + n) * K;
  for (int64_t j = 0; j < K; ++j) {
    const AccT val =
        return_squared ? best_d[j] : dev_sqrt(best_d[j] > AccT(0) ? best_d[j] : AccT(0));
    dists_out[out_base + j] = from_acc<T, AccT>(val);
    idx_out[out_base + j] = best_i[j];
  }
}

// ---------------------------------------------------------------------------
// 3. Native CUDA Fused Cross Entropy Forward & In-Place Backward
// ---------------------------------------------------------------------------

constexpr int kCeThreads = 256;

__device__ __forceinline__ float block_reduce_max_f32(float val, float* smem) {
  const int lane = threadIdx.x % warpSize;
  const int wid = threadIdx.x / warpSize;
  const int num_warps = blockDim.x / warpSize;
  val = warp_reduce_max(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < num_warps) ? smem[lane] : -FLT_MAX;
  if (wid == 0) {
    val = warp_reduce_max(val);
    if (lane == 0) smem[0] = val;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ float block_reduce_sum_f32(float val, float* smem) {
  const int lane = threadIdx.x % warpSize;
  const int wid = threadIdx.x / warpSize;
  const int num_warps = blockDim.x / warpSize;
  val = warp_reduce_sum(val);
  if (lane == 0) smem[wid] = val;
  __syncthreads();
  val = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
  if (wid == 0) {
    val = warp_reduce_sum(val);
    if (lane == 0) smem[0] = val;
  }
  __syncthreads();
  return smem[0];
}

// Single-pass 128-bit vectorized online-softmax cross entropy forward kernel.
// Reads each logits row exactly once using uint4 loads and rescales the running
// denominator only when a 4/8-element chunk exceeds the thread's running max.
// Warp-per-row 128-bit vectorized online-softmax CE forward for compact
// vocabularies (zero shared memory, zero block barriers, 4 rows/block).
template <typename LogitT, typename TargetT, int Vec>
__global__ void fused_ce_fwd_warp_vec_kernel(
    const LogitT* __restrict__ logits,
    const TargetT* __restrict__ target,
    float* __restrict__ tok_loss_out,
    float* __restrict__ max_out,
    float* __restrict__ sum_out,
    int64_t R,
    int64_t V,
    int64_t ignore_index) {
  const int lane = threadIdx.x & (warpSize - 1);
  const int warp = threadIdx.x / warpSize;
  const int warps_per_block = blockDim.x / warpSize;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
  if (row >= R) return;
  const int64_t tgt = static_cast<int64_t>(target[row]);
  if (tgt == ignore_index) {
    if (lane == 0) {
      max_out[row] = 0.0f;
      sum_out[row] = 1.0f;
      tok_loss_out[row] = 0.0f;
    }
    return;
  }

  const int64_t base = row * V;
  const int64_t nvec = V / Vec;
  const uint4* row_vec = reinterpret_cast<const uint4*>(logits + base);

  float local_max = -FLT_MAX;
  float local_sum = 0.0f;
  for (int64_t i = lane; i < nvec; i += warpSize) {
    const uint4 raw = row_vec[i];
    const LogitT* elem = reinterpret_cast<const LogitT*>(&raw);
    float vals[Vec];
    float cmax = to_f32(elem[0]);
    vals[0] = cmax;
#pragma unroll
    for (int k = 1; k < Vec; ++k) {
      const float x = to_f32(elem[k]);
      vals[k] = x;
      cmax = x > cmax ? x : cmax;
    }
    if (cmax > local_max) {
      local_sum = (local_max == -FLT_MAX)
          ? 0.0f
          : local_sum * __expf(local_max - cmax);
      local_max = cmax;
    }
    float csum = 0.0f;
#pragma unroll
    for (int k = 0; k < Vec; ++k) {
      csum += __expf(vals[k] - local_max);
    }
    local_sum += csum;
  }

  const float peak = warp_reduce_max(local_max);
  const float scaled = (local_max > -FLT_MAX)
      ? local_sum * __expf(local_max - peak)
      : 0.0f;
  const float total = warp_reduce_sum(scaled);

  if (lane == 0) {
    const int64_t safe_t = tgt < 0 ? 0 : (tgt >= V ? V - 1 : tgt);
    const float t_logit = to_f32(logits[base + safe_t]);
    max_out[row] = peak;
    sum_out[row] = total;
    tok_loss_out[row] = logf(total) + peak - t_logit;
  }
}

template <typename LogitT, typename TargetT, int Vec>
__global__ void fused_ce_fwd_vec_kernel(
    const LogitT* __restrict__ logits,
    const TargetT* __restrict__ target,
    float* __restrict__ tok_loss_out,
    float* __restrict__ max_out,
    float* __restrict__ sum_out,
    int64_t V,
    int64_t ignore_index) {
  __shared__ float smem[32];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t tgt = static_cast<int64_t>(target[row]);
  if (tgt == ignore_index) {
    if (threadIdx.x == 0) {
      max_out[row] = 0.0f;
      sum_out[row] = 1.0f;
      tok_loss_out[row] = 0.0f;
    }
    return;
  }

  const int64_t base = row * V;
  const int64_t nvec = V / Vec;
  const uint4* row_vec = reinterpret_cast<const uint4*>(logits + base);

  float local_max = -FLT_MAX;
  float local_sum = 0.0f;
  for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    const uint4 raw = row_vec[i];
    const LogitT* elem = reinterpret_cast<const LogitT*>(&raw);
    float vals[Vec];
    float cmax = to_f32(elem[0]);
    vals[0] = cmax;
#pragma unroll
    for (int k = 1; k < Vec; ++k) {
      const float x = to_f32(elem[k]);
      vals[k] = x;
      cmax = x > cmax ? x : cmax;
    }
    if (cmax > local_max) {
      local_sum = (local_max == -FLT_MAX)
          ? 0.0f
          : local_sum * __expf(local_max - cmax);
      local_max = cmax;
    }
    float csum = 0.0f;
#pragma unroll
    for (int k = 0; k < Vec; ++k) {
      csum += __expf(vals[k] - local_max);
    }
    local_sum += csum;
  }

  const float peak = block_reduce_max_f32(local_max, smem);
  const float scaled = (local_max > -FLT_MAX)
      ? local_sum * __expf(local_max - peak)
      : 0.0f;
  const float total = block_reduce_sum_f32(scaled, smem);

  if (threadIdx.x == 0) {
    const int64_t safe_t = tgt < 0 ? 0 : (tgt >= V ? V - 1 : tgt);
    const float t_logit = to_f32(logits[base + safe_t]);
    max_out[row] = peak;
    sum_out[row] = total;
    tok_loss_out[row] = logf(total) + peak - t_logit;
  }
}

template <typename LogitT, typename TargetT>
__global__ void fused_ce_fwd_kernel(
    const LogitT* __restrict__ logits,
    const TargetT* __restrict__ target,
    float* __restrict__ tok_loss_out,
    float* __restrict__ max_out,
    float* __restrict__ sum_out,
    int64_t V,
    int64_t ignore_index) {
  __shared__ float smem[32];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t tgt = static_cast<int64_t>(target[row]);
  if (tgt == ignore_index) {
    if (threadIdx.x == 0) {
      max_out[row] = 0.0f;
      sum_out[row] = 1.0f;
      tok_loss_out[row] = 0.0f;
    }
    return;
  }

  const int64_t base = row * V;
  float local_max = -FLT_MAX;
  for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
    const float x = to_f32(logits[base + v]);
    local_max = x > local_max ? x : local_max;
  }
  const float peak = block_reduce_max_f32(local_max, smem);

  float local_sum = 0.0f;
  for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
    local_sum += __expf(to_f32(logits[base + v]) - peak);
  }
  const float total = block_reduce_sum_f32(local_sum, smem);

  if (threadIdx.x == 0) {
    const int64_t safe_t = tgt < 0 ? 0 : (tgt >= V ? V - 1 : tgt);
    const float t_logit = to_f32(logits[base + safe_t]);
    max_out[row] = peak;
    sum_out[row] = total;
    tok_loss_out[row] = logf(total) + peak - t_logit;
  }
}

// Vectorized 128-bit in-place cross entropy backward kernel.
// Uses uint4 loads and streaming stores; ignored rows zero out with no expf.
template <typename LogitT, typename TargetT, int Vec>
__global__ void fused_ce_bwd_inplace_vec_kernel(
    LogitT* __restrict__ logits,
    const TargetT* __restrict__ target,
    const float* __restrict__ max_in,
    const float* __restrict__ sum_in,
    const float* __restrict__ grad_in,
    int64_t V,
    int64_t ignore_index,
    bool scalar_grad) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t tgt = static_cast<int64_t>(target[row]);
  const int64_t base = row * V;
  const int64_t nvec = V / Vec;
  uint4* row_vec = reinterpret_cast<uint4*>(logits + base);

  if (tgt == ignore_index) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
      tp_stcs(row_vec + i, zero);
    }
    return;
  }

  const float peak = max_in[row];
  const float scale = scalar_grad ? grad_in[0] : grad_in[row];
  const float inv_scale = scale / sum_in[row];

  for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    const uint4 raw = row_vec[i];
    const LogitT* in_elem = reinterpret_cast<const LogitT*>(&raw);
    uint4 out_raw;
    LogitT* out_elem = reinterpret_cast<LogitT*>(&out_raw);
    const int64_t col0 = i * Vec;
    const bool has_tgt = (tgt >= col0 && tgt < col0 + Vec);
#pragma unroll
    for (int k = 0; k < Vec; ++k) {
      float d = __expf(to_f32(in_elem[k]) - peak) * inv_scale;
      if (has_tgt && (col0 + k == tgt)) {
        d -= scale;
      }
      out_elem[k] = from_f32<LogitT>(d);
    }
    tp_stcs(row_vec + i, out_raw);
  }
}

template <typename LogitT, typename TargetT>
__global__ void fused_ce_bwd_inplace_kernel(
    LogitT* __restrict__ logits,
    const TargetT* __restrict__ target,
    const float* __restrict__ max_in,
    const float* __restrict__ sum_in,
    const float* __restrict__ grad_in,
    int64_t V,
    int64_t ignore_index,
    bool scalar_grad) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t tgt = static_cast<int64_t>(target[row]);
  const bool keep = (tgt != ignore_index);
  const float peak = max_in[row];
  const float inv = 1.0f / sum_in[row];
  const float g = scalar_grad ? grad_in[0] : grad_in[row];
  const float scale = keep ? g : 0.0f;

  const int64_t base = row * V;
  for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
    const float x = to_f32(logits[base + v]);
    float d = __expf(x - peak) * inv * scale;
    if (v == tgt) {
      d -= scale;
    }
    logits[base + v] = from_f32<LogitT>(d);
  }
}

template <typename FeatT, typename LogitT>
void launch_physics_slice_fwd_f32(
    const Tensor& feat_c,
    const Tensor& logits_c,
    const float* mask_ptr,
    Tensor& num,
    Tensor& den,
    int64_t B,
    int64_t H,
    int64_t N,
    int64_t M,
    int64_t D,
    double inv_temp,
    bool has_mask,
    cudaStream_t stream) {
  const int64_t M_pad = M | 1;
  const int64_t D_pad = D | 1;
  const size_t smem_bytes = static_cast<size_t>(kTileN * (M_pad + D_pad)) * sizeof(float);
  if (M <= 128 && D <= 128 && M * D <= 16384 && smem_bytes <= 48 * 1024) {
    const int64_t tiles = (N + kTileN - 1) / kTileN;
    const int64_t blocks_x = std::max<int64_t>(1, std::min<int64_t>(tiles, 32));
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(B * H));
    physics_slice_fwd_tiled_f32_kernel<FeatT, LogitT><<<grid, kFwdThreads, smem_bytes, stream>>>(
        reinterpret_cast<const FeatT*>(feat_c.data_ptr()),
        reinterpret_cast<const LogitT*>(logits_c.data_ptr()),
        mask_ptr,
        static_cast<float*>(num.data_ptr()),
        static_cast<float*>(den.data_ptr()),
        N, M, D, H, M_pad, D_pad, static_cast<float>(inv_temp), has_mask);
  } else {
    const int threads = 128;
    const int warps = threads / 32;
    const int64_t blocks_x = std::max<int64_t>(1, std::min<int64_t>(32, (N + warps - 1) / warps));
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(B * H));
    physics_slice_fwd_generic_kernel<FeatT, LogitT, float><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const FeatT*>(feat_c.data_ptr()),
        reinterpret_cast<const LogitT*>(logits_c.data_ptr()),
        mask_ptr,
        static_cast<float*>(num.data_ptr()),
        static_cast<float*>(den.data_ptr()),
        N, M, D, H, static_cast<float>(inv_temp), has_mask);
  }
  TP_PHYSICS_CUDA_CHECK(cudaGetLastError());
}

template <typename FeatT, typename LogitT>
void launch_physics_slice_bwd_f32(
    const Tensor& gn_c,
    const Tensor& gd_c,
    const Tensor& feat_c,
    const Tensor& logits_c,
    const float* mask_ptr,
    Tensor& g_feat,
    Tensor& g_logits,
    int64_t B,
    int64_t H,
    int64_t N,
    int64_t M,
    int64_t D,
    double inv_temp,
    bool has_mask,
    cudaStream_t stream) {
  const int64_t M_pad = M | 1;
  const int64_t D_pad = D | 1;
  const size_t smem_bytes =
      static_cast<size_t>(M * D_pad + M + kBwdTileN * (M_pad + D_pad + 1)) * sizeof(float);
  if (M <= 128 && D <= 128 && smem_bytes <= 48 * 1024) {
    const int64_t pts_per_block = static_cast<int64_t>(kBwdTileN) * kBwdTilesPerBlock;
    const int64_t blocks_x = std::max<int64_t>(1, (N + pts_per_block - 1) / pts_per_block);
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(B * H));
    physics_slice_bwd_tiled_f32_kernel<FeatT, LogitT><<<grid, kBwdThreads, smem_bytes, stream>>>(
        static_cast<const float*>(gn_c.data_ptr()),
        static_cast<const float*>(gd_c.data_ptr()),
        reinterpret_cast<const FeatT*>(feat_c.data_ptr()),
        reinterpret_cast<const LogitT*>(logits_c.data_ptr()),
        mask_ptr,
        reinterpret_cast<FeatT*>(g_feat.data_ptr()),
        reinterpret_cast<LogitT*>(g_logits.data_ptr()),
        N, M, D, H, M_pad, D_pad, static_cast<float>(inv_temp), has_mask);
  } else {
    const int threads = 128;
    const int w = threads / 32;
    const int64_t blocks_x = std::max<int64_t>(1, (N + w - 1) / w);
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(B * H));
    physics_slice_bwd_generic_kernel<FeatT, LogitT, float><<<grid, threads, 0, stream>>>(
        static_cast<const float*>(gn_c.data_ptr()),
        static_cast<const float*>(gd_c.data_ptr()),
        reinterpret_cast<const FeatT*>(feat_c.data_ptr()),
        reinterpret_cast<const LogitT*>(logits_c.data_ptr()),
        mask_ptr,
        reinterpret_cast<FeatT*>(g_feat.data_ptr()),
        reinterpret_cast<LogitT*>(g_logits.data_ptr()),
        N, M, D, H, static_cast<float>(inv_temp), has_mask);
  }
  TP_PHYSICS_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::tuple<Tensor, Tensor> physics_slice_aggregate_cuda(
    const Tensor& features,
    const Tensor& slice_logits,
    const std::optional<Tensor>& point_mask,
    double inv_temp) {
  if (features.dim() != 4 || slice_logits.dim() != 4) {
    TP_THROW(RuntimeError,
             "_physics_slice_aggregate: expected 4-D features [B,H,N,D] and slice_logits [B,H,N,M]");
  }
  const int64_t B = features.size(0);
  const int64_t H = features.size(1);
  const int64_t N = features.size(2);
  const int64_t D = features.size(3);
  const int64_t M = slice_logits.size(3);
  if (slice_logits.size(0) != B || slice_logits.size(1) != H || slice_logits.size(2) != N) {
    TP_THROW(RuntimeError, "_physics_slice_aggregate: leading dimensions [B,H,N] must match");
  }

  Tensor feat_c = features.contiguous();
  Tensor logits_c = (slice_logits.dtype() == feat_c.dtype())
                        ? slice_logits.contiguous()
                        : slice_logits.to(feat_c.dtype()).contiguous();
  std::optional<Tensor> mask_c;
  const float* mask_ptr = nullptr;
  if (point_mask.has_value()) {
    mask_c = point_mask->to(DType::Float32).contiguous();
    mask_ptr = static_cast<const float*>(mask_c->data_ptr());
  }

  const bool is_f64 = (feat_c.dtype() == DType::Float64);
  const DType acc_dtype = is_f64 ? DType::Float64 : DType::Float32;
  Tensor num = Tensor::zeros({B, H, M, D}, acc_dtype, feat_c.device());
  Tensor den = Tensor::zeros({B, H, M, 1}, acc_dtype, feat_c.device());

  if (B == 0 || H == 0 || N == 0 || M == 0 || D == 0) {
    return std::make_tuple(num, den);
  }

  auto stream = getCurrentCUDAStream().stream();
  const bool has_mask = (mask_ptr != nullptr);
  switch (feat_c.dtype()) {
    case DType::Float32:
      launch_physics_slice_fwd_f32<float, float>(
          feat_c, logits_c, mask_ptr, num, den, B, H, N, M, D, inv_temp, has_mask, stream);
      break;
    case DType::Float16:
      launch_physics_slice_fwd_f32<__half, __half>(
          feat_c, logits_c, mask_ptr, num, den, B, H, N, M, D, inv_temp, has_mask, stream);
      break;
    case DType::BFloat16:
      launch_physics_slice_fwd_f32<__nv_bfloat16, __nv_bfloat16>(
          feat_c, logits_c, mask_ptr, num, den, B, H, N, M, D, inv_temp, has_mask, stream);
      break;
    case DType::Float64: {
      const int threads = 128;
      const int warps = threads / 32;
      const int64_t blocks_x = std::max<int64_t>(1, std::min<int64_t>(32, (N + warps - 1) / warps));
      dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(B * H));
      physics_slice_fwd_generic_kernel<double, double, double><<<grid, threads, 0, stream>>>(
          static_cast<const double*>(feat_c.data_ptr()),
          static_cast<const double*>(logits_c.data_ptr()),
          mask_ptr,
          static_cast<double*>(num.data_ptr()),
          static_cast<double*>(den.data_ptr()),
          N, M, D, H, inv_temp, has_mask);
      TP_PHYSICS_CUDA_CHECK(cudaGetLastError());
      break;
    }
    default:
      TP_THROW(TypeError, "_physics_slice_aggregate CUDA: unsupported dtype");
  }
  return std::make_tuple(num, den);
}

std::tuple<Tensor, Tensor> physics_slice_aggregate_backward_cuda(
    const Tensor& grad_num,
    const Tensor& grad_den,
    const Tensor& features,
    const Tensor& slice_logits,
    const std::optional<Tensor>& point_mask,
    double inv_temp) {
  const int64_t B = features.size(0);
  const int64_t H = features.size(1);
  const int64_t N = features.size(2);
  const int64_t D = features.size(3);
  const int64_t M = slice_logits.size(3);

  const bool is_f64 = (features.dtype() == DType::Float64);
  const DType acc_dtype = is_f64 ? DType::Float64 : DType::Float32;

  Tensor feat_c = features.contiguous();
  Tensor logits_c = (slice_logits.dtype() == feat_c.dtype())
                        ? slice_logits.contiguous()
                        : slice_logits.to(feat_c.dtype()).contiguous();
  Tensor gn_c = grad_num.to(acc_dtype).contiguous();
  Tensor gd_c = grad_den.to(acc_dtype).contiguous();

  std::optional<Tensor> mask_c;
  const float* mask_ptr = nullptr;
  if (point_mask.has_value()) {
    mask_c = point_mask->to(DType::Float32).contiguous();
    mask_ptr = static_cast<const float*>(mask_c->data_ptr());
  }

  Tensor g_feat = Tensor::empty({B, H, N, D}, feat_c.dtype(), feat_c.device());
  Tensor g_logits = Tensor::empty({B, H, N, M}, feat_c.dtype(), feat_c.device());

  if (B > 0 && H > 0 && N > 0 && M > 0 && D > 0) {
    auto stream = getCurrentCUDAStream().stream();
    const bool has_mask = (mask_ptr != nullptr);
    switch (feat_c.dtype()) {
      case DType::Float32:
        launch_physics_slice_bwd_f32<float, float>(
            gn_c, gd_c, feat_c, logits_c, mask_ptr, g_feat, g_logits,
            B, H, N, M, D, inv_temp, has_mask, stream);
        break;
      case DType::Float16:
        launch_physics_slice_bwd_f32<__half, __half>(
            gn_c, gd_c, feat_c, logits_c, mask_ptr, g_feat, g_logits,
            B, H, N, M, D, inv_temp, has_mask, stream);
        break;
      case DType::BFloat16:
        launch_physics_slice_bwd_f32<__nv_bfloat16, __nv_bfloat16>(
            gn_c, gd_c, feat_c, logits_c, mask_ptr, g_feat, g_logits,
            B, H, N, M, D, inv_temp, has_mask, stream);
        break;
      case DType::Float64: {
        const int threads = 128;
        const int warps = threads / 32;
        const int64_t blocks_x = std::max<int64_t>(1, (N + warps - 1) / warps);
        dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(B * H));
        physics_slice_bwd_generic_kernel<double, double, double><<<grid, threads, 0, stream>>>(
            static_cast<const double*>(gn_c.data_ptr()),
            static_cast<const double*>(gd_c.data_ptr()),
            static_cast<const double*>(feat_c.data_ptr()),
            static_cast<const double*>(logits_c.data_ptr()),
            mask_ptr,
            static_cast<double*>(g_feat.data_ptr()),
            static_cast<double*>(g_logits.data_ptr()),
            N, M, D, H, inv_temp, has_mask);
        TP_PHYSICS_CUDA_CHECK(cudaGetLastError());
        break;
      }
      default:
        TP_THROW(TypeError, "_physics_slice_aggregate_backward CUDA: unsupported dtype");
    }
  }

  if (g_logits.dtype() != slice_logits.dtype()) {
    g_logits = g_logits.to(slice_logits.dtype());
  }
  return std::make_tuple(g_feat, g_logits);
}

std::tuple<Tensor, Tensor> knn_search_cuda(
    const Tensor& query,
    const Tensor& support,
    int64_t k,
    bool return_squared) {
  if (query.dim() != 3 || support.dim() != 3) {
    TP_THROW(RuntimeError, "_knn_search: expected 3-D query [B,N,D] and support [B,M,D]");
  }
  const int64_t B = query.size(0);
  const int64_t N = query.size(1);
  const int64_t D = query.size(2);
  const int64_t M = support.size(1);
  if (support.size(0) != B || support.size(2) != D) {
    TP_THROW(RuntimeError, "_knn_search: batch and coordinate dimensions must match");
  }
  if (k < 1 || k > M) {
    TP_THROW(RuntimeError, "_knn_search: k must be in [1, M]");
  }
  if (k > kKnnMaxRegK) {
    TP_THROW(NotImplementedError,
             "_knn_search CUDA native kernel supports k <= 32; larger k uses chunked fallback");
  }

  Tensor q_c = query.contiguous();
  Tensor s_c = (support.dtype() == q_c.dtype()) ? support.contiguous()
                                                : support.to(q_c.dtype()).contiguous();
  Tensor dists = Tensor::empty({B, N, k}, q_c.dtype(), q_c.device());
  Tensor indices = Tensor::empty({B, N, k}, DType::Int64, q_c.device());

  if (B > 0 && N > 0) {
    dim3 grid(static_cast<unsigned int>((N + kKnnBlock - 1) / kKnnBlock),
              static_cast<unsigned int>(B));
    auto stream = getCurrentCUDAStream().stream();

#define LAUNCH_KNN(T, ACC_T)                                                      \
  do {                                                                            \
    if (D == 3) {                                                                 \
      knn_search_3d_tiled_kernel<T, ACC_T><<<grid, kKnnBlock, 0, stream>>>(       \
          reinterpret_cast<const T*>(q_c.data_ptr()),                             \
          reinterpret_cast<const T*>(s_c.data_ptr()),                             \
          reinterpret_cast<T*>(dists.data_ptr()),                                 \
          static_cast<int64_t*>(indices.data_ptr()),                              \
          N, M, k, return_squared);                                               \
    } else {                                                                      \
      knn_search_nd_kernel<T, ACC_T><<<grid, kKnnBlock, 0, stream>>>(             \
          reinterpret_cast<const T*>(q_c.data_ptr()),                             \
          reinterpret_cast<const T*>(s_c.data_ptr()),                             \
          reinterpret_cast<T*>(dists.data_ptr()),                                 \
          static_cast<int64_t*>(indices.data_ptr()),                              \
          N, M, D, k, return_squared);                                            \
    }                                                                             \
  } while (0)

    switch (q_c.dtype()) {
      case DType::Float32:
        LAUNCH_KNN(float, float);
        break;
      case DType::Float64:
        LAUNCH_KNN(double, double);
        break;
      case DType::Float16:
        LAUNCH_KNN(__half, float);
        break;
      case DType::BFloat16:
        LAUNCH_KNN(__nv_bfloat16, float);
        break;
      default:
        TP_THROW(TypeError, "_knn_search CUDA: unsupported dtype");
    }
#undef LAUNCH_KNN
    TP_PHYSICS_CUDA_CHECK(cudaGetLastError());
  }
  return std::make_tuple(dists, indices);
}

std::tuple<Tensor, Tensor, Tensor> fused_ce_fwd_cuda(
    const Tensor& logits,
    const Tensor& target,
    int64_t ignore_index) {
  if (logits.dim() != 2 || target.dim() != 1 || logits.size(0) != target.size(0)) {
    TP_THROW(RuntimeError, "_fused_ce_fwd: expected 2-D logits [R,V] and 1-D target [R]");
  }
  CUDAGuard device_guard(logits.device());
  const int64_t R = logits.size(0);
  const int64_t V = logits.size(1);
  Tensor l_c = logits.contiguous();
  Tensor t_c = target.contiguous();

  if (R == 0 || V == 0) {
    Tensor tok_loss = Tensor::zeros({R}, DType::Float32, l_c.device());
    Tensor maxes = Tensor::zeros({R}, DType::Float32, l_c.device());
    Tensor sums = Tensor::ones({R}, DType::Float32, l_c.device());
    return std::make_tuple(tok_loss, maxes, sums);
  }

  Tensor tok_loss = Tensor::empty({R}, DType::Float32, l_c.device());
  Tensor maxes = Tensor::empty({R}, DType::Float32, l_c.device());
  Tensor sums = Tensor::empty({R}, DType::Float32, l_c.device());

  auto stream = getCurrentCUDAStream().stream();
  const dim3 grid(static_cast<unsigned int>(R));
  const bool is_i64 = (t_c.dtype() == DType::Int64);
  if (!is_i64 && t_c.dtype() != DType::Int32) {
    TP_THROW(TypeError, "_fused_ce_fwd: target must be int32 or int64");
  }

  const bool ptr_aligned =
      (reinterpret_cast<uintptr_t>(l_c.data_ptr()) & 15) == 0;

#if !defined(USE_ROCM) && !defined(USE_COREX) && !defined(__ILUVATAR__)
  constexpr bool kCeUseWarp32 = true;
#else
  constexpr bool kCeUseWarp32 = false;
#endif

#define LAUNCH_CE_FWD(LOGIT_T)                                                \
  do {                                                                        \
    constexpr int kVec = static_cast<int>(16 / sizeof(LOGIT_T));              \
    const bool use_vec = ptr_aligned && (sizeof(LOGIT_T) <= 4) &&             \
                         (V % kVec == 0);                                     \
    if (kCeUseWarp32 && use_vec && (V / kVec) <= 256) {                       \
      constexpr int kWarpBlock = 128;                                         \
      constexpr int kRowsPerBlock = kWarpBlock / 32;                          \
      const dim3 wgrid(static_cast<unsigned int>(                             \
          (R + kRowsPerBlock - 1) / kRowsPerBlock));                          \
      if (is_i64) {                                                           \
        fused_ce_fwd_warp_vec_kernel<LOGIT_T, int64_t, kVec>                  \
            <<<wgrid, kWarpBlock, 0, stream>>>(                               \
                reinterpret_cast<const LOGIT_T*>(l_c.data_ptr()),             \
                static_cast<const int64_t*>(t_c.data_ptr()),                  \
                static_cast<float*>(tok_loss.data_ptr()),                     \
                static_cast<float*>(maxes.data_ptr()),                        \
                static_cast<float*>(sums.data_ptr()),                         \
                R, V, ignore_index);                                          \
      } else {                                                                \
        fused_ce_fwd_warp_vec_kernel<LOGIT_T, int32_t, kVec>                  \
            <<<wgrid, kWarpBlock, 0, stream>>>(                               \
                reinterpret_cast<const LOGIT_T*>(l_c.data_ptr()),             \
                static_cast<const int32_t*>(t_c.data_ptr()),                  \
                static_cast<float*>(tok_loss.data_ptr()),                     \
                static_cast<float*>(maxes.data_ptr()),                        \
                static_cast<float*>(sums.data_ptr()),                         \
                R, V, ignore_index);                                          \
      }                                                                       \
    } else if (use_vec) {                                                            \
      if (is_i64) {                                                           \
        fused_ce_fwd_vec_kernel<LOGIT_T, int64_t, kVec>                       \
            <<<grid, kCeThreads, 0, stream>>>(                                \
                reinterpret_cast<const LOGIT_T*>(l_c.data_ptr()),             \
                static_cast<const int64_t*>(t_c.data_ptr()),                  \
                static_cast<float*>(tok_loss.data_ptr()),                     \
                static_cast<float*>(maxes.data_ptr()),                        \
                static_cast<float*>(sums.data_ptr()),                         \
                V, ignore_index);                                             \
      } else {                                                                \
        fused_ce_fwd_vec_kernel<LOGIT_T, int32_t, kVec>                       \
            <<<grid, kCeThreads, 0, stream>>>(                                \
                reinterpret_cast<const LOGIT_T*>(l_c.data_ptr()),             \
                static_cast<const int32_t*>(t_c.data_ptr()),                  \
                static_cast<float*>(tok_loss.data_ptr()),                     \
                static_cast<float*>(maxes.data_ptr()),                        \
                static_cast<float*>(sums.data_ptr()),                         \
                V, ignore_index);                                             \
      }                                                                       \
    } else if (is_i64) {                                                      \
      fused_ce_fwd_kernel<LOGIT_T, int64_t><<<grid, kCeThreads, 0, stream>>>( \
          reinterpret_cast<const LOGIT_T*>(l_c.data_ptr()),                   \
          static_cast<const int64_t*>(t_c.data_ptr()),                        \
          static_cast<float*>(tok_loss.data_ptr()),                           \
          static_cast<float*>(maxes.data_ptr()),                              \
          static_cast<float*>(sums.data_ptr()),                               \
          V, ignore_index);                                                   \
    } else {                                                                  \
      fused_ce_fwd_kernel<LOGIT_T, int32_t><<<grid, kCeThreads, 0, stream>>>( \
          reinterpret_cast<const LOGIT_T*>(l_c.data_ptr()),                   \
          static_cast<const int32_t*>(t_c.data_ptr()),                        \
          static_cast<float*>(tok_loss.data_ptr()),                           \
          static_cast<float*>(maxes.data_ptr()),                              \
          static_cast<float*>(sums.data_ptr()),                               \
          V, ignore_index);                                                   \
    }                                                                         \
  } while (0)

  switch (l_c.dtype()) {
    case DType::Float32:
      LAUNCH_CE_FWD(float);
      break;
    case DType::Float64:
      LAUNCH_CE_FWD(double);
      break;
    case DType::Float16:
      LAUNCH_CE_FWD(__half);
      break;
    case DType::BFloat16:
      LAUNCH_CE_FWD(__nv_bfloat16);
      break;
    default:
      TP_THROW(TypeError, "_fused_ce_fwd CUDA: unsupported logits dtype");
  }
#undef LAUNCH_CE_FWD

  TP_PHYSICS_CUDA_CHECK(cudaGetLastError());
  return std::make_tuple(tok_loss, maxes, sums);
}

Tensor fused_ce_bwd_inplace_cuda(
    const Tensor& logits,
    const Tensor& target,
    const Tensor& maxes,
    const Tensor& sums,
    const Tensor& grad_out,
    int64_t ignore_index) {
  if (!logits.is_contiguous()) {
    TP_THROW(RuntimeError, "_fused_ce_bwd_inplace: logits must be contiguous");
  }
  CUDAGuard device_guard(logits.device());
  const int64_t R = logits.size(0);
  const int64_t V = logits.size(1);
  if (R == 0 || V == 0) {
    return logits;
  }

  Tensor t_c = target.contiguous();
  Tensor m_c = maxes.to(DType::Float32).contiguous();
  Tensor s_c = sums.to(DType::Float32).contiguous();
  Tensor g_c = grad_out.to(DType::Float32).contiguous();
  const bool scalar_grad = (g_c.dim() == 0);
  const bool is_i64 = (t_c.dtype() == DType::Int64);
  if (!is_i64 && t_c.dtype() != DType::Int32) {
    TP_THROW(TypeError, "_fused_ce_bwd_inplace: target must be int32 or int64");
  }

  auto stream = getCurrentCUDAStream().stream();
  const dim3 grid(static_cast<unsigned int>(R));
  const bool ptr_aligned =
      (reinterpret_cast<uintptr_t>(logits.data_ptr()) & 15) == 0;

#define LAUNCH_CE_BWD(LOGIT_T)                                                        \
  do {                                                                                \
    constexpr int kVec = static_cast<int>(16 / sizeof(LOGIT_T));                      \
    const bool use_vec = ptr_aligned && (sizeof(LOGIT_T) <= 4) &&                     \
                         (V % kVec == 0);                                             \
    if (use_vec) {                                                                    \
      if (is_i64) {                                                                   \
        fused_ce_bwd_inplace_vec_kernel<LOGIT_T, int64_t, kVec>                       \
            <<<grid, kCeThreads, 0, stream>>>(                                        \
                reinterpret_cast<LOGIT_T*>(logits.data_ptr()),                        \
                static_cast<const int64_t*>(t_c.data_ptr()),                          \
                static_cast<const float*>(m_c.data_ptr()),                            \
                static_cast<const float*>(s_c.data_ptr()),                            \
                static_cast<const float*>(g_c.data_ptr()),                            \
                V, ignore_index, scalar_grad);                                        \
      } else {                                                                        \
        fused_ce_bwd_inplace_vec_kernel<LOGIT_T, int32_t, kVec>                       \
            <<<grid, kCeThreads, 0, stream>>>(                                        \
                reinterpret_cast<LOGIT_T*>(logits.data_ptr()),                        \
                static_cast<const int32_t*>(t_c.data_ptr()),                          \
                static_cast<const float*>(m_c.data_ptr()),                            \
                static_cast<const float*>(s_c.data_ptr()),                            \
                static_cast<const float*>(g_c.data_ptr()),                            \
                V, ignore_index, scalar_grad);                                        \
      }                                                                               \
    } else if (is_i64) {                                                              \
      fused_ce_bwd_inplace_kernel<LOGIT_T, int64_t><<<grid, kCeThreads, 0, stream>>>( \
          reinterpret_cast<LOGIT_T*>(logits.data_ptr()),                              \
          static_cast<const int64_t*>(t_c.data_ptr()),                                \
          static_cast<const float*>(m_c.data_ptr()),                                  \
          static_cast<const float*>(s_c.data_ptr()),                                  \
          static_cast<const float*>(g_c.data_ptr()),                                  \
          V, ignore_index, scalar_grad);                                              \
    } else {                                                                          \
      fused_ce_bwd_inplace_kernel<LOGIT_T, int32_t><<<grid, kCeThreads, 0, stream>>>( \
          reinterpret_cast<LOGIT_T*>(logits.data_ptr()),                              \
          static_cast<const int32_t*>(t_c.data_ptr()),                                \
          static_cast<const float*>(m_c.data_ptr()),                                  \
          static_cast<const float*>(s_c.data_ptr()),                                  \
          static_cast<const float*>(g_c.data_ptr()),                                  \
          V, ignore_index, scalar_grad);                                              \
    }                                                                                 \
  } while (0)

  switch (logits.dtype()) {
    case DType::Float32:
      LAUNCH_CE_BWD(float);
      break;
    case DType::Float64:
      LAUNCH_CE_BWD(double);
      break;
    case DType::Float16:
      LAUNCH_CE_BWD(__half);
      break;
    case DType::BFloat16:
      LAUNCH_CE_BWD(__nv_bfloat16);
      break;
    default:
      TP_THROW(TypeError, "_fused_ce_bwd_inplace CUDA: unsupported logits dtype");
  }
#undef LAUNCH_CE_BWD

  TP_PHYSICS_CUDA_CHECK(cudaGetLastError());
  return logits;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PhysicsKernels) {
  m.impl("_physics_slice_aggregate", physics_slice_aggregate_cuda);
  m.impl("_physics_slice_aggregate_backward", physics_slice_aggregate_backward_cuda);
  m.impl("_knn_search", knn_search_cuda);
  m.impl("_fused_ce_fwd", fused_ce_fwd_cuda);
  m.impl("_fused_ce_bwd_inplace", fused_ce_bwd_inplace_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
