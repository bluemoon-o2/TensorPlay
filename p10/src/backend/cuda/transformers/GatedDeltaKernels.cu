// Native CUDA / Hygon DCU fused kernels for chunked GatedDeltaNet (GDN).
//
// Eliminates Python per-chunk loops, 7-pass decay matrix HBM round-trips,
// and 6-level Schur-complement autograd graphs across 48 GDN layers.
// Every kernel carries explicit __launch_bounds__ and wave64/wave32-safe
// reductions for Hygon BW1000 (gfx936) and NVIDIA CUDA alike.

#include "GatedDeltaKernels.h"
#include "BFloat16.h"
#include "CUDAGraph.h"
#include "CUDARuntime.h"
#include "CUDNNAttention.h"
#include "CudaGemm.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "Half.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>

namespace tensorplay {
namespace cuda {

namespace {

#define TP_GDN_CUDA_CHECK(condition)                                         \
  do {                                                                       \
    cudaError_t err__ = (condition);                                         \
    if (err__ != cudaSuccess) {                                              \
      TP_THROW(RuntimeError,                                                 \
               std::string("GDN CUDA Error: ") + cudaGetErrorString(err__)); \
    }                                                                        \
  } while (0)

constexpr int kGdnMaxChunk = 64;

// Disable autograd recording inside low-level CUDA kernels so internal
// contiguous/copy/view operations never attach stray backward nodes to
// kernel outputs or saved intermediates.
struct GdnNoGradGuard {
  bool prev;
  GdnNoGradGuard() : prev(GradMode::is_enabled()) {
    GradMode::set_enabled(false);
  }
  ~GdnNoGradGuard() { GradMode::set_enabled(prev); }
};

// ---------------------------------------------------------------------------
// 1. Fused chunk decay matrix: decay[n, i, j] = (j <= i) ? exp(min(g[i]-g[j], 0)) : 0
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
gdn_chunk_decay_fwd_kernel(const float* __restrict__ g,
                           float* __restrict__ decay,
                           int64_t num_mats,
                           int C) {
  const int64_t n = static_cast<int64_t>(blockIdx.x);
  if (n >= num_mats) return;
  __shared__ float sg[128];
  const float* g_row = g + n * C;
  for (int i = static_cast<int>(threadIdx.x); i < C;
       i += static_cast<int>(blockDim.x)) {
    sg[i] = g_row[i];
  }
  __syncthreads();

  float* out = decay + n * static_cast<int64_t>(C) * C;
  const int total = C * C;
  for (int idx = static_cast<int>(threadIdx.x); idx < total;
       idx += static_cast<int>(blockDim.x)) {
    const int i = idx / C;
    const int j = idx - i * C;
    if (j <= i) {
      const float diff = sg[i] - sg[j];
      out[idx] = expf(diff < 0.0f ? diff : 0.0f);
    } else {
      out[idx] = 0.0f;
    }
  }
}

__global__ void __launch_bounds__(128)
gdn_chunk_decay_bwd_kernel(const float* __restrict__ grad_decay,
                           const float* __restrict__ decay,
                           const float* __restrict__ g,
                           float* __restrict__ grad_g,
                           int64_t num_mats,
                           int C) {
  const int64_t n = static_cast<int64_t>(blockIdx.x);
  if (n >= num_mats) return;
  __shared__ float sg[128];
  const int tid = static_cast<int>(threadIdx.x);
  const float* g_row = g + n * C;
  if (tid < C) {
    sg[tid] = g_row[tid];
  }
  __syncthreads();

  if (tid >= C) return;
  const float gt = sg[tid];
  const float* gd = grad_decay + n * static_cast<int64_t>(C) * C;
  const float* d = decay + n * static_cast<int64_t>(C) * C;

  // For j < tid: diff = g[tid] - g[j]; clamp(max=0) passes grad when diff <= 0.
  float row_sum = 0.0f;
  const int row_base = tid * C;
  for (int j = 0; j < tid; ++j) {
    if (gt <= sg[j]) {
      row_sum = fmaf(gd[row_base + j], d[row_base + j], row_sum);
    }
  }
  // For r > tid: diff = g[r] - g[tid]; derivative w.r.t. g[tid] is -1.
  float col_sum = 0.0f;
  for (int r = tid + 1; r < C; ++r) {
    if (sg[r] <= gt) {
      const int off = r * C + tid;
      col_sum = fmaf(gd[off], d[off], col_sum);
    }
  }
  grad_g[n * C + tid] = row_sum - col_sum;
}

// ---------------------------------------------------------------------------
// 2. Unit lower-triangular inverse: A = (I - tril(strict_lower, -1))^{-1}
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(64)
gdn_unit_lower_tri_inv_fwd_kernel(const float* __restrict__ in,
                                  float* __restrict__ out,
                                  int64_t num_mats,
                                  int C) {
  const int64_t n = static_cast<int64_t>(blockIdx.x);
  if (n >= num_mats) return;
  const int tid = static_cast<int>(threadIdx.x);

  // +1 column padding eliminates LDS / shared-memory bank conflicts on both
  // 32-bank CUDA and 32-bank AMDGPU/DCU.
  __shared__ float s[kGdnMaxChunk][kGdnMaxChunk + 1];

  const float* in_m = in + n * static_cast<int64_t>(C) * C;
  float* out_m = out + n * static_cast<int64_t>(C) * C;

  for (int r = 0; r < C; ++r) {
    if (tid < C) {
      s[r][tid] = (tid < r) ? in_m[r * C + tid] : (tid == r ? 1.0f : 0.0f);
    }
  }
  __syncthreads();

  for (int r = 1; r < C; ++r) {
    float acc = 0.0f;
    if (tid < r) {
      for (int k = tid; k < r; ++k) {
        acc = fmaf(s[r][k], s[k][tid], acc);
      }
    }
    __syncthreads();
    if (tid < r) {
      s[r][tid] = acc;
    }
    __syncthreads();
  }

  for (int r = 0; r < C; ++r) {
    if (tid < C) {
      out_m[r * C + tid] = s[r][tid];
    }
  }
}

__global__ void __launch_bounds__(256)
gdn_mask_strict_lower_inplace_kernel(float* __restrict__ mat,
                                     int64_t num_mats,
                                     int C) {
  const int64_t n = static_cast<int64_t>(blockIdx.x);
  if (n >= num_mats) return;
  float* m = mat + n * static_cast<int64_t>(C) * C;
  const int total = C * C;
  for (int idx = static_cast<int>(threadIdx.x); idx < total;
       idx += static_cast<int>(blockDim.x)) {
    const int r = idx / C;
    const int c = idx - r * C;
    if (c >= r) {
      m[idx] = 0.0f;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Inter-chunk state scaling & dot-product helpers
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
gdn_state_scale_kernel(const float* __restrict__ src,
                       float* __restrict__ dst,
                       const float* __restrict__ last_exp,
                       int64_t BH,
                       int64_t num_chunks,
                       int64_t chunk_idx,
                       int64_t state_elems) {
  const int64_t total = BH * state_elems;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t bh = idx / state_elems;
    const float s = last_exp[bh * num_chunks + chunk_idx];
    dst[idx] = src[idx] * s;
  }
}

__global__ void __launch_bounds__(256)
gdn_state_dot_kernel(const float* __restrict__ d_state,
                     const float* __restrict__ state_c,
                     float* __restrict__ grad_last_exp,
                     int64_t BH,
                     int64_t num_chunks,
                     int64_t chunk_idx,
                     int64_t state_elems) {
  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  if (bh >= BH) return;
  const float* ds = d_state + bh * state_elems;
  const float* sc = state_c + bh * state_elems;
  float sum = 0.0f;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < state_elems;
       i += static_cast<int64_t>(blockDim.x)) {
    sum = fmaf(ds[i], sc[i], sum);
  }
  __shared__ float smem[256];
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (static_cast<int>(threadIdx.x) < off) {
      smem[threadIdx.x] += smem[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    grad_last_exp[bh * num_chunks + chunk_idx] = smem[0];
  }
}

template <typename LowT>
__global__ void __launch_bounds__(256)
gdn_cast_f32_to_low_kernel(const float* __restrict__ src,
                           LowT* __restrict__ dst,
                           int64_t n) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += stride) {
    dst[idx] = LowT(src[idx]);
  }
}

template <typename LowT>
__global__ void __launch_bounds__(256)
gdn_cast_two_f32_to_low_kernel(const float* __restrict__ src1,
                               LowT* __restrict__ dst1,
                               const float* __restrict__ src2,
                               LowT* __restrict__ dst2,
                               int64_t n) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < n; idx += stride) {
    dst1[idx] = LowT(src1[idx]);
    dst2[idx] = LowT(src2[idx]);
  }
}

inline void launch_cast_f32_to_low(const Tensor& src_f32,
                                   Tensor& dst_low,
                                   int64_t n,
                                   cudaStream_t stream) {
  if (n <= 0) return;
  const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 65535));
  if (dst_low.dtype() == DType::BFloat16) {
    gdn_cast_f32_to_low_kernel<tensorplay::BFloat16>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            src_f32.data_ptr<float>(),
            dst_low.data_ptr<tensorplay::BFloat16>(), n);
  } else {
    gdn_cast_f32_to_low_kernel<tensorplay::Half>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            src_f32.data_ptr<float>(),
            dst_low.data_ptr<tensorplay::Half>(), n);
  }
}

inline void launch_cast_two_f32_to_low(const Tensor& src1_f32,
                                       Tensor& dst1_low,
                                       const Tensor& src2_f32,
                                       Tensor& dst2_low,
                                       int64_t n,
                                       cudaStream_t stream) {
  if (n <= 0) return;
  const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 65535));
  if (dst1_low.dtype() == DType::BFloat16) {
    gdn_cast_two_f32_to_low_kernel<tensorplay::BFloat16>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            src1_f32.data_ptr<float>(),
            dst1_low.data_ptr<tensorplay::BFloat16>(),
            src2_f32.data_ptr<float>(),
            dst2_low.data_ptr<tensorplay::BFloat16>(), n);
  } else {
    gdn_cast_two_f32_to_low_kernel<tensorplay::Half>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            src1_f32.data_ptr<float>(),
            dst1_low.data_ptr<tensorplay::Half>(),
            src2_f32.data_ptr<float>(),
            dst2_low.data_ptr<tensorplay::Half>(), n);
  }
}

}  // namespace

Tensor gdn_chunk_decay_fwd_cuda(const Tensor& g) {
  GdnNoGradGuard no_grad;
  TP_CHECK(g.device().is_cuda() && g.dtype() == DType::Float32 && g.dim() >= 1,
           "gdn_chunk_decay_fwd_cuda: expected CUDA float32 tensor with dim >= 1");
  const int64_t C = g.size(-1);
  TP_CHECK(C > 0 && C <= 128,
           "gdn_chunk_decay_fwd_cuda: chunk size must be in [1, 128]");
  OptionalCUDAGuard device_guard(g.device());
  Tensor gc = g.is_contiguous() ? g : g.contiguous();
  const int64_t num_mats = gc.numel() / C;
  const auto gc_shape = gc.shape();
  std::vector<int64_t> out_shape(gc_shape.begin(), gc_shape.end());
  out_shape.push_back(C);
  Tensor decay = Tensor::empty(out_shape, DType::Float32, gc.device());
  if (num_mats == 0) return decay;
  const int threads = (C * C <= 64) ? 64 : ((C * C <= 128) ? 128 : 256);
  gdn_chunk_decay_fwd_kernel<<<static_cast<unsigned>(num_mats), threads, 0,
                               getCurrentCUDAStream().stream()>>>(
      gc.data_ptr<float>(), decay.data_ptr<float>(), num_mats,
      static_cast<int>(C));
  TP_GDN_CUDA_CHECK(cudaGetLastError());
  return decay;
}

Tensor gdn_chunk_decay_bwd_cuda(const Tensor& grad_decay,
                                const Tensor& decay,
                                const Tensor& g) {
  GdnNoGradGuard no_grad;
  TP_CHECK(g.device().is_cuda() && g.dtype() == DType::Float32,
           "gdn_chunk_decay_bwd_cuda: expected CUDA float32 tensors");
  const int64_t C = g.size(-1);
  TP_CHECK(C > 0 && C <= 128,
           "gdn_chunk_decay_bwd_cuda: chunk size must be in [1, 128]");
  OptionalCUDAGuard device_guard(g.device());
  Tensor gc = g.is_contiguous() ? g : g.contiguous();
  Tensor dc = decay.is_contiguous() ? decay : decay.contiguous();
  Tensor gdc = grad_decay.is_contiguous() ? grad_decay : grad_decay.contiguous();
  const int64_t num_mats = gc.numel() / C;
  const auto gc_shape = gc.shape();
  Tensor grad_g = Tensor::empty(
      std::vector<int64_t>(gc_shape.begin(), gc_shape.end()),
      DType::Float32, gc.device());
  if (num_mats == 0) return grad_g;
  const int threads = (C <= 64) ? 64 : 128;
  gdn_chunk_decay_bwd_kernel<<<static_cast<unsigned>(num_mats), threads, 0,
                               getCurrentCUDAStream().stream()>>>(
      gdc.data_ptr<float>(), dc.data_ptr<float>(), gc.data_ptr<float>(),
      grad_g.data_ptr<float>(), num_mats, static_cast<int>(C));
  TP_GDN_CUDA_CHECK(cudaGetLastError());
  return grad_g;
}

Tensor gdn_unit_lower_tri_inv_fwd_cuda(const Tensor& strict_lower) {
  GdnNoGradGuard no_grad;
  TP_CHECK(strict_lower.device().is_cuda() && strict_lower.dtype() == DType::Float32 &&
               strict_lower.dim() >= 2,
           "gdn_unit_lower_tri_inv_fwd_cuda: expected CUDA float32 tensor with dim >= 2");
  const int64_t C = strict_lower.size(-1);
  TP_CHECK(strict_lower.size(-2) == C && C > 0 && C <= kGdnMaxChunk,
           "gdn_unit_lower_tri_inv_fwd_cuda: last two dims must be square with C in [1, 64]");
  OptionalCUDAGuard device_guard(strict_lower.device());
  Tensor in_c = strict_lower.is_contiguous() ? strict_lower : strict_lower.contiguous();
  const int64_t num_mats = in_c.numel() / (C * C);
  const auto in_shape = in_c.shape();
  Tensor out = Tensor::empty(
      std::vector<int64_t>(in_shape.begin(), in_shape.end()),
      DType::Float32, in_c.device());
  if (num_mats == 0) return out;
  gdn_unit_lower_tri_inv_fwd_kernel<<<static_cast<unsigned>(num_mats), 64, 0,
                                      getCurrentCUDAStream().stream()>>>(
      in_c.data_ptr<float>(), out.data_ptr<float>(), num_mats,
      static_cast<int>(C));
  TP_GDN_CUDA_CHECK(cudaGetLastError());
  return out;
}

Tensor gdn_unit_lower_tri_inv_bwd_cuda(const Tensor& grad_inv,
                                       const Tensor& inv) {
  GdnNoGradGuard no_grad;
  TP_CHECK(inv.device().is_cuda() && inv.dtype() == DType::Float32 && inv.dim() >= 2,
           "gdn_unit_lower_tri_inv_bwd_cuda: expected CUDA float32 tensor with dim >= 2");
  const int64_t C = inv.size(-1);
  TP_CHECK(inv.size(-2) == C && C > 0 && C <= kGdnMaxChunk,
           "gdn_unit_lower_tri_inv_bwd_cuda: last two dims must be square with C in [1, 64]");
  OptionalCUDAGuard device_guard(inv.device());
  Tensor inv_c = inv.is_contiguous() ? inv : inv.contiguous();
  Tensor ginv_c = grad_inv.is_contiguous() ? grad_inv : grad_inv.contiguous();
  const int64_t num_mats = inv_c.numel() / (C * C);
  const auto inv_shape = inv_c.shape();
  Tensor grad_lower = Tensor::empty(
      std::vector<int64_t>(inv_shape.begin(), inv_shape.end()),
      DType::Float32, inv_c.device());
  if (num_mats == 0) return grad_lower;

  // dL = tril((A^T @ dA) @ A^T, diagonal=-1)
  Tensor tmp = Tensor::empty({num_mats, C, C}, DType::Float32, inv_c.device());
  Tensor inv_3d = inv_c.reshape({num_mats, C, C});
  Tensor ginv_3d = ginv_c.reshape({num_mats, C, C});
  Tensor gl_3d = grad_lower.reshape({num_mats, C, C});
  const long long cc = static_cast<long long>(C) * C;
  gemm_strided_batched_3d_ops(inv_3d, ginv_3d, tmp, num_mats, C, C, C, cc, cc,
                              /*transpose_a=*/true, /*transpose_b=*/false, 1.0,
                              0.0);
  gemm_strided_batched_3d_ops(tmp, inv_3d, gl_3d, num_mats, C, C, C, cc, cc,
                              /*transpose_a=*/false, /*transpose_b=*/true, 1.0,
                              0.0);
  const int threads = (C * C <= 64) ? 64 : ((C * C <= 128) ? 128 : 256);
  gdn_mask_strict_lower_inplace_kernel<<<static_cast<unsigned>(num_mats),
                                         threads, 0,
                                         getCurrentCUDAStream().stream()>>>(
      grad_lower.data_ptr<float>(), num_mats, static_cast<int>(C));
  TP_GDN_CUDA_CHECK(cudaGetLastError());
  return grad_lower;
}

std::tuple<Tensor, Tensor, Tensor, Tensor> gdn_chunk_scan_fwd_cuda(
    const Tensor& value,
    const Tensor& k_cumdecay,
    const Tensor& q_scaled,
    const Tensor& attn_all,
    const Tensor& last_exp,
    const Tensor& k_decay_t,
    const Tensor& initial_state) {
  GdnNoGradGuard no_grad;
  const DType mat_dtype = value.dtype();
  TP_CHECK(value.device().is_cuda() &&
               (mat_dtype == DType::Float32 || mat_dtype == DType::BFloat16 ||
                mat_dtype == DType::Float16) &&
               value.dim() == 4,
           "gdn_chunk_scan_fwd_cuda: value must be 4D CUDA fp32/bf16/fp16 [BH, NC, C, Dv]");
  TP_CHECK(k_cumdecay.dtype() == mat_dtype && q_scaled.dtype() == mat_dtype &&
               attn_all.dtype() == mat_dtype && k_decay_t.dtype() == mat_dtype &&
               last_exp.dtype() == DType::Float32 &&
               initial_state.dtype() == DType::Float32,
           "gdn_chunk_scan_fwd_cuda: matmul inputs must match value dtype; last_exp/initial_state must be float32");
  OptionalCUDAGuard device_guard(value.device());

  Tensor val_c = value.is_contiguous() ? value : value.contiguous();
  Tensor kc_c = k_cumdecay.is_contiguous() ? k_cumdecay : k_cumdecay.contiguous();
  Tensor qs_c = q_scaled.is_contiguous() ? q_scaled : q_scaled.contiguous();
  Tensor att_c = attn_all.is_contiguous() ? attn_all : attn_all.contiguous();
  Tensor le_c = last_exp.is_contiguous() ? last_exp : last_exp.contiguous();
  Tensor kd_c = k_decay_t.is_contiguous() ? k_decay_t : k_decay_t.contiguous();
  Tensor st0_c = initial_state.is_contiguous() ? initial_state : initial_state.contiguous();

  const int64_t BH = val_c.size(0);
  const int64_t NC = val_c.size(1);
  const int64_t C = val_c.size(2);
  const int64_t Dv = val_c.size(3);
  const int64_t Dk = kc_c.size(3);

  TP_CHECK(kc_c.shape() == std::vector<int64_t>({BH, NC, C, Dk}) &&
               qs_c.shape() == std::vector<int64_t>({BH, NC, C, Dk}) &&
               att_c.shape() == std::vector<int64_t>({BH, NC, C, C}) &&
               le_c.shape() == std::vector<int64_t>({BH, NC}) &&
               kd_c.shape() == std::vector<int64_t>({BH, NC, Dk, C}) &&
               st0_c.shape() == std::vector<int64_t>({BH, Dk, Dv}),
           "gdn_chunk_scan_fwd_cuda: input tensor shape mismatch");

  Tensor states_hist =
      Tensor::empty({NC + 1, BH, Dk, Dv}, DType::Float32, val_c.device());
  states_hist.select(0, 0).copy_(st0_c);

  Tensor v_new_all = Tensor::empty({BH, NC, C, Dv}, mat_dtype, val_c.device());
  v_new_all.copy_(val_c);
  Tensor out = Tensor::empty({BH, NC, C, Dv}, mat_dtype, val_c.device());

  const bool low_prec = (mat_dtype != DType::Float32);
  Tensor st_lo;
  if (low_prec) {
    st_lo = Tensor::empty({BH, Dk, Dv}, mat_dtype, val_c.device());
  }

  const long long s_cdv = static_cast<long long>(NC) * C * Dv;
  const long long s_cdk = static_cast<long long>(NC) * C * Dk;
  const long long s_dkc = static_cast<long long>(NC) * Dk * C;
  const long long s_dd = static_cast<long long>(Dk) * Dv;
  const int64_t state_elems = Dk * Dv;
  const int scale_blocks = static_cast<int>(
      std::min<int64_t>((BH * state_elems + 255) / 256, 65535));
  const cudaStream_t stream = getCurrentCUDAStream().stream();

  for (int64_t c = 0; c < NC; ++c) {
    Tensor st_cur = states_hist.select(0, c);
    Tensor st_nxt = states_hist.select(0, c + 1);
    Tensor v_new_slice = v_new_all.select(1, c);
    Tensor out_slice = out.select(1, c);
    Tensor kc_slice = kc_c.select(1, c);
    Tensor qs_slice = qs_c.select(1, c);
    Tensor kd_slice = kd_c.select(1, c);

    if (low_prec) {
      launch_cast_f32_to_low(st_cur, st_lo, BH * state_elems, stream);
    }
    const Tensor& st_gemm = low_prec ? st_lo : st_cur;

    // v_new[c] = value[c] - k_cumdecay[c] @ state[c]
    gemm_strided_batched_3d_window(kc_slice, st_gemm, v_new_slice, BH, C, Dv,
                                   Dk, s_cdk, s_dd, s_cdv, Dk, Dv, false, false,
                                   -1.0, 1.0);
    // out[c] = q_scaled[c] @ state[c]
    gemm_strided_batched_3d_window(qs_slice, st_gemm, out_slice, BH, C, Dv, Dk,
                                   s_cdk, s_dd, s_cdv, Dk, Dv, false, false,
                                   1.0, 0.0);
    // state[c+1] (FP32) = state[c] * last_exp[:, c] + k_decay_t[c] @ v_new[c]
    if (BH * state_elems > 0) {
      gdn_state_scale_kernel<<<static_cast<unsigned>(scale_blocks), 256, 0,
                               stream>>>(
          st_cur.data_ptr<float>(), st_nxt.data_ptr<float>(),
          le_c.data_ptr<float>(), BH, NC, c, state_elems);
    }
    gemm_strided_batched_3d_window(kd_slice, v_new_slice, st_nxt, BH, Dk, Dv, C,
                                   s_dkc, s_cdv, s_dd, C, Dv, false, false,
                                   1.0, 1.0);
  }
  TP_GDN_CUDA_CHECK(cudaGetLastError());

  // Hoisted intra-chunk contribution across ALL BH * NC chunks in 1 GEMM:
  // out += attn_all @ v_new_all
  const int64_t total_chunks = BH * NC;
  Tensor att_3d = att_c.reshape({total_chunks, C, C});
  Tensor vnew_3d = v_new_all.reshape({total_chunks, C, Dv});
  Tensor out_3d = out.reshape({total_chunks, C, Dv});
  gemm_strided_batched_3d_window(att_3d, vnew_3d, out_3d, total_chunks, C, Dv,
                                 C, static_cast<long long>(C) * C,
                                 static_cast<long long>(C) * Dv,
                                 static_cast<long long>(C) * Dv, C, Dv, false,
                                 false, 1.0, 1.0);

  Tensor final_state = states_hist.select(0, NC);
  return {out, final_state, states_hist, v_new_all};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor>
gdn_chunk_scan_bwd_cuda(
    const Tensor& grad_out,
    const std::optional<Tensor>& grad_final_state,
    const Tensor& k_cumdecay,
    const Tensor& q_scaled,
    const Tensor& attn_all,
    const Tensor& last_exp,
    const Tensor& k_decay_t,
    const Tensor& states_hist,
    const Tensor& v_new_all) {
  GdnNoGradGuard no_grad;
  const DType mat_dtype = grad_out.dtype();
  TP_CHECK(grad_out.device().is_cuda() &&
               (mat_dtype == DType::Float32 || mat_dtype == DType::BFloat16 ||
                mat_dtype == DType::Float16) &&
               grad_out.dim() == 4,
           "gdn_chunk_scan_bwd_cuda: grad_out must be 4D CUDA fp32/bf16/fp16");
  TP_CHECK(k_cumdecay.dtype() == mat_dtype && q_scaled.dtype() == mat_dtype &&
               attn_all.dtype() == mat_dtype && k_decay_t.dtype() == mat_dtype &&
               v_new_all.dtype() == mat_dtype &&
               last_exp.dtype() == DType::Float32 &&
               states_hist.dtype() == DType::Float32,
           "gdn_chunk_scan_bwd_cuda: dtype mismatch");
  OptionalCUDAGuard device_guard(grad_out.device());

  Tensor go_c = grad_out.is_contiguous() ? grad_out : grad_out.contiguous();
  Tensor kc_c = k_cumdecay.is_contiguous() ? k_cumdecay : k_cumdecay.contiguous();
  Tensor qs_c = q_scaled.is_contiguous() ? q_scaled : q_scaled.contiguous();
  Tensor att_c = attn_all.is_contiguous() ? attn_all : attn_all.contiguous();
  Tensor le_c = last_exp.is_contiguous() ? last_exp : last_exp.contiguous();
  Tensor kd_c = k_decay_t.is_contiguous() ? k_decay_t : k_decay_t.contiguous();
  Tensor sh_c = states_hist.is_contiguous() ? states_hist : states_hist.contiguous();
  Tensor vn_c = v_new_all.is_contiguous() ? v_new_all : v_new_all.contiguous();

  const int64_t BH = go_c.size(0);
  const int64_t NC = go_c.size(1);
  const int64_t C = go_c.size(2);
  const int64_t Dv = go_c.size(3);
  const int64_t Dk = kc_c.size(3);
  const int64_t total_chunks = BH * NC;

  Tensor grad_attn = Tensor::empty({BH, NC, C, C}, mat_dtype, go_c.device());
  Tensor grad_v_new = Tensor::empty({BH, NC, C, Dv}, mat_dtype, go_c.device());
  Tensor grad_kc = Tensor::empty({BH, NC, C, Dk}, mat_dtype, go_c.device());
  Tensor grad_qs = Tensor::empty({BH, NC, C, Dk}, mat_dtype, go_c.device());
  Tensor grad_le = Tensor::empty({BH, NC}, DType::Float32, go_c.device());
  Tensor grad_kd = Tensor::empty({BH, NC, Dk, C}, mat_dtype, go_c.device());

  Tensor d_state;
  if (grad_final_state.has_value() && grad_final_state->defined()) {
    Tensor gfs = grad_final_state->dtype() == DType::Float32
                     ? *grad_final_state
                     : grad_final_state->to(DType::Float32);
    d_state = Tensor::empty({BH, Dk, Dv}, DType::Float32, go_c.device());
    d_state.copy_(gfs);
  } else {
    d_state = Tensor::zeros({BH, Dk, Dv}, DType::Float32, go_c.device());
  }

  const bool low_prec = (mat_dtype != DType::Float32);
  Tensor st_lo, dst_lo;
  if (low_prec) {
    st_lo = Tensor::empty({BH, Dk, Dv}, mat_dtype, go_c.device());
    dst_lo = Tensor::empty({BH, Dk, Dv}, mat_dtype, go_c.device());
  }

  // Batched intra-chunk gradients across ALL BH * NC chunks:
  //   grad_attn  = grad_out @ v_new^T
  //   grad_v_new = attn^T @ grad_out
  {
    Tensor go_3d = go_c.reshape({total_chunks, C, Dv});
    Tensor vn_3d = vn_c.reshape({total_chunks, C, Dv});
    Tensor att_3d = att_c.reshape({total_chunks, C, C});
    Tensor gatt_3d = grad_attn.reshape({total_chunks, C, C});
    Tensor gvn_3d = grad_v_new.reshape({total_chunks, C, Dv});
    const long long cdv = static_cast<long long>(C) * Dv;
    const long long cc = static_cast<long long>(C) * C;
    gemm_strided_batched_3d_window(go_3d, vn_3d, gatt_3d, total_chunks, C, C,
                                   Dv, cdv, cdv, cc, Dv, Dv, false, true, 1.0,
                                   0.0);
    gemm_strided_batched_3d_window(att_3d, go_3d, gvn_3d, total_chunks, C, Dv,
                                   C, cc, cdv, cdv, C, Dv, true, false, 1.0,
                                   0.0);
  }

  const long long s_cdv = static_cast<long long>(NC) * C * Dv;
  const long long s_cdk = static_cast<long long>(NC) * C * Dk;
  const long long s_dkc = static_cast<long long>(NC) * Dk * C;
  const long long s_dd = static_cast<long long>(Dk) * Dv;
  const int64_t state_elems = Dk * Dv;
  const int scale_blocks = static_cast<int>(
      std::min<int64_t>((BH * state_elems + 255) / 256, 65535));
  const cudaStream_t stream = getCurrentCUDAStream().stream();

  for (int64_t c = NC - 1; c >= 0; --c) {
    Tensor st_cur = sh_c.select(0, c);
    Tensor go_slice = go_c.select(1, c);
    Tensor vn_slice = vn_c.select(1, c);
    Tensor gvn_slice = grad_v_new.select(1, c);
    Tensor kc_slice = kc_c.select(1, c);
    Tensor qs_slice = qs_c.select(1, c);
    Tensor kd_slice = kd_c.select(1, c);
    Tensor gkc_slice = grad_kc.select(1, c);
    Tensor gqs_slice = grad_qs.select(1, c);
    Tensor gkd_slice = grad_kd.select(1, c);

    if (low_prec) {
      launch_cast_two_f32_to_low(st_cur, st_lo, d_state, dst_lo,
                                 BH * state_elems, stream);
    }
    const Tensor& st_gemm = low_prec ? st_lo : st_cur;
    const Tensor& dst_gemm = low_prec ? dst_lo : d_state;

    // 1. grad_v_new[c] += kd_c^T @ d_state
    gemm_strided_batched_3d_window(kd_slice, dst_gemm, gvn_slice, BH, C, Dv, Dk,
                                   s_dkc, s_dd, s_cdv, C, Dv, true, false, 1.0,
                                   1.0);
    // 2. grad_kd[c] = d_state @ v_new[c]^T
    gemm_strided_batched_3d_window(dst_gemm, vn_slice, gkd_slice, BH, Dk, C, Dv,
                                   s_dd, s_cdv, s_dkc, Dv, Dv, false, true, 1.0,
                                   0.0);
    // 3. grad_last_exp[:, c] = sum_{Dk, Dv}(d_state * state[c])  (FP32)
    if (BH > 0) {
      gdn_state_dot_kernel<<<static_cast<unsigned>(BH), 256, 0, stream>>>(
          d_state.data_ptr<float>(), st_cur.data_ptr<float>(),
          grad_le.data_ptr<float>(), BH, NC, c, state_elems);
    }
    // 4. grad_q_scaled[c] = grad_out[c] @ state[c]^T
    gemm_strided_batched_3d_window(go_slice, st_gemm, gqs_slice, BH, C, Dk, Dv,
                                   s_cdv, s_dd, s_cdk, Dv, Dv, false, true, 1.0,
                                   0.0);
    // 5. grad_k_cumdecay[c] = -(grad_v_new[c] @ state[c]^T)
    gemm_strided_batched_3d_window(gvn_slice, st_gemm, gkc_slice, BH, C, Dk, Dv,
                                   s_cdv, s_dd, s_cdk, Dv, Dv, false, true,
                                   -1.0, 0.0);
    // 6. d_state (FP32) = d_state * last_exp[:, c] + qs_c^T @ grad_out[c] - kc_c^T @ grad_v_new[c]
    if (BH * state_elems > 0) {
      gdn_state_scale_kernel<<<static_cast<unsigned>(scale_blocks), 256, 0,
                               stream>>>(
          d_state.data_ptr<float>(), d_state.data_ptr<float>(),
          le_c.data_ptr<float>(), BH, NC, c, state_elems);
    }
    gemm_strided_batched_3d_window(qs_slice, go_slice, d_state, BH, Dk, Dv, C,
                                   s_cdk, s_cdv, s_dd, Dk, Dv, true, false, 1.0,
                                   1.0);
    gemm_strided_batched_3d_window(kc_slice, gvn_slice, d_state, BH, Dk, Dv, C,
                                   s_cdk, s_cdv, s_dd, Dk, Dv, true, false,
                                   -1.0, 1.0);
  }
  TP_GDN_CUDA_CHECK(cudaGetLastError());

  // grad_value == grad_v_new (no extra copy!)
  return {grad_v_new, grad_kc, grad_qs, grad_attn, grad_le, grad_kd, d_state};
}

// ---------------------------------------------------------------------------
// 4. Fused single-token GDN decode kernels (conv1d+silu & recurrence+GatedRMSNorm)
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float gdn_load_f32_kind(const void* ptr,
                                                   int kind,
                                                   int64_t idx) {
  if (kind == 0) return static_cast<const float*>(ptr)[idx];
  if (kind == 1) return static_cast<float>(static_cast<const tensorplay::BFloat16*>(ptr)[idx]);
  return static_cast<float>(static_cast<const tensorplay::Half*>(ptr)[idx]);
}

__device__ __forceinline__ bool gdn_read_active_flag(const void* ptr,
                                                     int kind,
                                                     int64_t b) {
  if (ptr == nullptr || kind < 0) return true;
  if (kind == 0) return static_cast<const bool*>(ptr)[b];
  if (kind == 1) return static_cast<const int64_t*>(ptr)[b] != 0;
  if (kind == 2) return static_cast<const int32_t*>(ptr)[b] != 0;
  if (kind == 3) return static_cast<const float*>(ptr)[b] != 0.0f;
  if (kind == 4) return static_cast<float>(static_cast<const tensorplay::BFloat16*>(ptr)[b]) != 0.0f;
  return static_cast<float>(static_cast<const tensorplay::Half*>(ptr)[b]) != 0.0f;
}

inline int gdn_float_kind(DType dt, const char* name) {
  if (dt == DType::Float32) return 0;
  if (dt == DType::BFloat16) return 1;
  if (dt == DType::Float16) return 2;
  TP_THROW(RuntimeError, std::string(name) + ": expected float32/bfloat16/float16");
}

inline int gdn_mask_kind(const std::optional<Tensor>& mask_opt,
                         Tensor& mask_holder,
                         int64_t B,
                         const char* name) {
  if (!mask_opt.has_value() || !mask_opt->defined()) return -1;
  TP_CHECK(mask_opt->device().is_cuda() && mask_opt->numel() == B,
           std::string(name) + ": active_mask must be a CUDA tensor with B elements");
  mask_holder = mask_opt->is_contiguous() ? *mask_opt : mask_opt->contiguous();
  const DType dt = mask_holder.dtype();
  if (dt == DType::Bool) return 0;
  if (dt == DType::Int64) return 1;
  if (dt == DType::Int32) return 2;
  if (dt == DType::Float32) return 3;
  if (dt == DType::BFloat16) return 4;
  if (dt == DType::Float16) return 5;
  TP_THROW(RuntimeError, std::string(name) + ": unsupported active_mask dtype");
}

template <typename T>
__global__ void __launch_bounds__(256)
gdn_conv1d_silu_step_kernel(T* __restrict__ conv_state,
                            const T* __restrict__ x,
                            const void* __restrict__ weight,
                            int w_kind,
                            const void* __restrict__ bias,
                            int b_kind,
                            const void* __restrict__ active_mask,
                            int mask_kind,
                            T* __restrict__ out,
                            int64_t B,
                            int64_t C,
                            int K) {
  const int64_t total = B * C;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const int km1 = K - 1;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t b = idx / C;
    const int64_t c = idx - b * C;
    const bool active = gdn_read_active_flag(active_mask, mask_kind, b);
    const float x_val = active ? static_cast<float>(x[idx]) : 0.0f;

    T* st = conv_state + idx * km1;
    const int64_t w_base = c * K;
    float acc = (bias != nullptr) ? gdn_load_f32_kind(bias, b_kind, c) : 0.0f;
    float hist[8];
    for (int j = 0; j < km1; ++j) {
      hist[j] = static_cast<float>(st[j]);
      acc = fmaf(hist[j], gdn_load_f32_kind(weight, w_kind, w_base + j), acc);
    }
    acc = fmaf(x_val, gdn_load_f32_kind(weight, w_kind, w_base + km1), acc);

    // SiLU activation
    const float silu_v = acc / (1.0f + expf(-acc));
    out[idx] = T(silu_v);

    // In-place shift of conv_state only for active batch rows
    if (active && km1 > 0) {
      for (int j = 0; j < km1 - 1; ++j) {
        st[j] = T(hist[j + 1]);
      }
      st[km1 - 1] = T(x_val);
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(512)
gdn_decode_step_kernel(const T* __restrict__ q,
                       const T* __restrict__ k,
                       const T* __restrict__ v,
                       const void* __restrict__ a_ptr,
                       int a_kind,
                       const void* __restrict__ b_ptr,
                       int b_kind,
                       const void* __restrict__ A_log_ptr,
                       int A_log_kind,
                       const void* __restrict__ dt_bias_ptr,
                       int dt_bias_kind,
                       float* __restrict__ state,
                       const void* __restrict__ norm_w_ptr,
                       int norm_w_kind,
                       const T* __restrict__ z,
                       const void* __restrict__ active_mask,
                       int mask_kind,
                       T* __restrict__ out,
                       int64_t H_k,
                       int64_t H_v,
                       int64_t key_repeat,
                       int64_t D_k,
                       int64_t D_v,
                       float scale,
                       float eps,
                       bool output_gate_sigmoid) {
  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  const int64_t b = bh / H_v;
  const int64_t hv = bh - b * H_v;
  const int64_t hk = hv / key_repeat;
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid & 127;  // column j in [0, 127]
  const int ty = tid >> 7;   // row-quarter 0..3 (32 rows per thread -> zero register spill!)

  const bool active = gdn_read_active_flag(active_mask, mask_kind, b);

  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float s_mem[4][128];
  __shared__ float s_out[4][128];
  __shared__ float s_red[128];

  // 1. Load and L2-normalize q & k for head hk (zero repeat_interleave)
  const int64_t qk_base = (b * H_k + hk) * D_k;
  float qv = 0.0f;
  float kv = 0.0f;
  if (ty == 0) {
    if (tx < D_k) {
      qv = static_cast<float>(q[qk_base + tx]);
      kv = static_cast<float>(k[qk_base + tx]);
    }
    s_red[tx] = qv * qv;
  }
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (ty == 0 && tx < off) {
      s_red[tx] += s_red[tx + off];
    }
    __syncthreads();
  }
  if (ty == 0) {
    const float q_inv = rsqrtf(s_red[0] + 1e-6f) * scale;
    sq[tx] = (tx < D_k) ? (qv * q_inv) : 0.0f;
  }
  __syncthreads();
  if (ty == 0) {
    s_red[tx] = kv * kv;
  }
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (ty == 0 && tx < off) {
      s_red[tx] += s_red[tx + off];
    }
    __syncthreads();
  }
  if (ty == 0) {
    const float k_inv = active ? rsqrtf(s_red[0] + 1e-6f) : 0.0f;
    sk[tx] = (tx < D_k) ? (kv * k_inv) : 0.0f;
  }
  __syncthreads();

  // 2. Scalar decay & beta for (b, hv)
  const float a_val = gdn_load_f32_kind(a_ptr, a_kind, bh) +
                      gdn_load_f32_kind(dt_bias_ptr, dt_bias_kind, hv);
  const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
  const float log_decay =
      active ? (-expf(gdn_load_f32_kind(A_log_ptr, A_log_kind, hv)) * sp)
             : 0.0f;
  const float decay = expf(log_decay);
  const float b_val = gdn_load_f32_kind(b_ptr, b_kind, bh);
  const float beta = active ? (1.0f / (1.0f + expf(-b_val))) : 0.0f;

  // 3. Single-pass 32-reg/thread fully-unrolled in-place state update (ZERO spill, 1R+1W!)
  float* st_ptr = state + bh * (D_k * D_v);
  float s_reg[32];
  float mem_part = 0.0f;
  const int row_base = ty * 32;
  if (tx < D_v) {
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      const int row = row_base + r;
      if (row < D_k) {
        const float sv = st_ptr[row * D_v + tx] * decay;
        s_reg[r] = sv;
        mem_part = fmaf(sk[row], sv, mem_part);
      }
    }
  }
  if (tx < D_v) {
    s_mem[ty][tx] = mem_part;
  }
  __syncthreads();

  const int64_t vz_base = bh * D_v;
  if (ty == 0 && tx < D_v) {
    const float mem = s_mem[0][tx] + s_mem[1][tx] + s_mem[2][tx] + s_mem[3][tx];
    const float vv = active ? static_cast<float>(v[vz_base + tx]) : 0.0f;
    s_mem[0][tx] = (vv - mem) * beta;
  }
  __syncthreads();

  const float delta_j = (tx < D_v) ? s_mem[0][tx] : 0.0f;
  float out_part = 0.0f;
  if (tx < D_v) {
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      const int row = row_base + r;
      if (row < D_k) {
        const float sv = fmaf(sk[row], delta_j, s_reg[r]);
        st_ptr[row * D_v + tx] = sv;
        out_part = fmaf(sq[row], sv, out_part);
      }
    }
  }
  if (tx < D_v) {
    s_out[ty][tx] = out_part;
  }
  __syncthreads();

  // 4. Fused GatedRMSNorm in shared memory -> write final BF16/FP16/FP32 output
  float out_val = 0.0f;
  if (ty == 0) {
    if (tx < D_v) {
      out_val = s_out[0][tx] + s_out[1][tx] + s_out[2][tx] + s_out[3][tx];
    }
    s_red[tx] = out_val * out_val;
  }
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (ty == 0 && tx < off) {
      s_red[tx] += s_red[tx + off];
    }
    __syncthreads();
  }
  if (ty == 0 && tx < D_v) {
    const float rstd = rsqrtf(s_red[0] / static_cast<float>(D_v) + eps);
    const float nw = gdn_load_f32_kind(norm_w_ptr, norm_w_kind, tx);
    const float zv = static_cast<float>(z[vz_base + tx]);
    const float sig = 1.0f / (1.0f + expf(-zv));
    const float z_act = output_gate_sigmoid ? sig : (zv * sig);
    out[vz_base + tx] = T(out_val * rstd * nw * z_act);
  }
}

}  // namespace

Tensor gdn_conv1d_silu_step_cuda(
    Tensor& conv_state,
    const Tensor& x,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& active_mask) {
  GdnNoGradGuard no_grad;
  TP_CHECK(conv_state.device().is_cuda() && conv_state.is_contiguous() &&
               conv_state.dim() == 3,
           "gdn_conv1d_silu_step_cuda: conv_state must be contiguous 3D CUDA [B, C, K-1]");
  const int64_t B = conv_state.size(0);
  const int64_t C = conv_state.size(1);
  const int64_t km1 = conv_state.size(2);
  const int64_t K = km1 + 1;
  TP_CHECK(K >= 1 && K <= 8,
           "gdn_conv1d_silu_step_cuda: kernel size K must be in [1, 8]");
  const DType dt = conv_state.dtype();
  TP_CHECK(dt == DType::BFloat16 || dt == DType::Float16 || dt == DType::Float32,
           "gdn_conv1d_silu_step_cuda: expected bf16/fp16/fp32 conv_state");
  TP_CHECK(x.device() == conv_state.device() && x.dtype() == dt && x.numel() == B * C,
           "gdn_conv1d_silu_step_cuda: x must match device/dtype and have B*C elements");
  OptionalCUDAGuard device_guard(conv_state.device());

  Tensor xc = x.is_contiguous() ? x : x.contiguous();
  Tensor wc = weight.is_contiguous() ? weight : weight.contiguous();
  TP_CHECK(wc.device() == conv_state.device() && wc.numel() == C * K,
           "gdn_conv1d_silu_step_cuda: weight must have C*K elements");
  const int w_kind = gdn_float_kind(wc.dtype(), "gdn_conv1d_silu_step_cuda weight");

  Tensor bc;
  const void* b_ptr = nullptr;
  int b_kind = 0;
  if (bias.has_value() && bias->defined()) {
    TP_CHECK(bias->device() == conv_state.device() && bias->numel() == C,
             "gdn_conv1d_silu_step_cuda: bias must have C elements");
    bc = bias->is_contiguous() ? *bias : bias->contiguous();
    b_ptr = bc.data_ptr();
    b_kind = gdn_float_kind(bc.dtype(), "gdn_conv1d_silu_step_cuda bias");
  }

  Tensor mask_holder;
  const int mask_kind =
      gdn_mask_kind(active_mask, mask_holder, B, "gdn_conv1d_silu_step_cuda");
  const void* mask_ptr = (mask_kind >= 0) ? mask_holder.data_ptr() : nullptr;

  Tensor out = Tensor::empty({B, 1, C}, dt, conv_state.device());
  const int64_t total = B * C;
  if (total == 0) return out;
  const int blocks =
      static_cast<int>(std::min<int64_t>((total + 255) / 256, 65535));
  const cudaStream_t stream = getCurrentCUDAStream().stream();

  if (dt == DType::BFloat16) {
    gdn_conv1d_silu_step_kernel<tensorplay::BFloat16>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            conv_state.data_ptr<tensorplay::BFloat16>(),
            xc.data_ptr<tensorplay::BFloat16>(), wc.data_ptr(), w_kind, b_ptr,
            b_kind, mask_ptr, mask_kind, out.data_ptr<tensorplay::BFloat16>(),
            B, C, static_cast<int>(K));
  } else if (dt == DType::Float16) {
    gdn_conv1d_silu_step_kernel<tensorplay::Half>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            conv_state.data_ptr<tensorplay::Half>(),
            xc.data_ptr<tensorplay::Half>(), wc.data_ptr(), w_kind, b_ptr,
            b_kind, mask_ptr, mask_kind, out.data_ptr<tensorplay::Half>(), B, C,
            static_cast<int>(K));
  } else {
    gdn_conv1d_silu_step_kernel<float>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            conv_state.data_ptr<float>(), xc.data_ptr<float>(), wc.data_ptr(),
            w_kind, b_ptr, b_kind, mask_ptr, mask_kind, out.data_ptr<float>(),
            B, C, static_cast<int>(K));
  }
  TP_GDN_CUDA_CHECK(cudaGetLastError());
  return out;
}

Tensor gdn_decode_step_cuda(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& a,
    const Tensor& b,
    const Tensor& A_log,
    const Tensor& dt_bias,
    Tensor& state,
    const Tensor& norm_weight,
    const Tensor& z,
    const std::optional<Tensor>& active_mask,
    double scale,
    double eps,
    bool output_gate_sigmoid) {
  GdnNoGradGuard no_grad;
  TP_CHECK(state.device().is_cuda() && state.is_contiguous() &&
               state.dtype() == DType::Float32 && state.dim() == 4,
           "gdn_decode_step_cuda: state must be contiguous 4D CUDA float32 [B, Hv, Dk, Dv]");
  const int64_t B = state.size(0);
  const int64_t H_v = state.size(1);
  const int64_t D_k = state.size(2);
  const int64_t D_v = state.size(3);
  TP_CHECK(D_k > 0 && D_k <= 128 && D_v > 0 && D_v <= 128,
           "gdn_decode_step_cuda: D_k and D_v must be in [1, 128]");
  TP_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && z.dim() == 3,
           "gdn_decode_step_cuda: q/k [B, Hk, Dk], v/z [B, Hv, Dv] must be 3D");
  const int64_t H_k = q.size(1);
  TP_CHECK(q.size(0) == B && q.size(2) == D_k && k.size(0) == B &&
               k.size(1) == H_k && k.size(2) == D_k && v.size(0) == B &&
               v.size(1) == H_v && v.size(2) == D_v && z.size(0) == B &&
               z.size(1) == H_v && z.size(2) == D_v && H_k > 0 && H_v % H_k == 0,
           "gdn_decode_step_cuda: input shape mismatch");
  const DType dt = z.dtype();
  TP_CHECK((dt == DType::BFloat16 || dt == DType::Float16 || dt == DType::Float32) &&
               q.dtype() == dt && k.dtype() == dt && v.dtype() == dt,
           "gdn_decode_step_cuda: q, k, v, z must share bf16/fp16/fp32 dtype");
  OptionalCUDAGuard device_guard(state.device());

  Tensor qc = q.is_contiguous() ? q : q.contiguous();
  Tensor kc = k.is_contiguous() ? k : k.contiguous();
  Tensor vc = v.is_contiguous() ? v : v.contiguous();
  Tensor zc = z.is_contiguous() ? z : z.contiguous();
  Tensor ac = a.is_contiguous() ? a : a.contiguous();
  Tensor bc = b.is_contiguous() ? b : b.contiguous();
  Tensor A_c = A_log.is_contiguous() ? A_log : A_log.contiguous();
  Tensor dtb_c = dt_bias.is_contiguous() ? dt_bias : dt_bias.contiguous();
  Tensor nw_c = norm_weight.is_contiguous() ? norm_weight : norm_weight.contiguous();

  TP_CHECK(ac.numel() == B * H_v && bc.numel() == B * H_v &&
               A_c.numel() == H_v && dtb_c.numel() == H_v && nw_c.numel() == D_v,
           "gdn_decode_step_cuda: parameter element count mismatch");

  const int a_kind = gdn_float_kind(ac.dtype(), "gdn_decode_step_cuda a");
  const int b_kind = gdn_float_kind(bc.dtype(), "gdn_decode_step_cuda b");
  const int A_kind = gdn_float_kind(A_c.dtype(), "gdn_decode_step_cuda A_log");
  const int dtb_kind = gdn_float_kind(dtb_c.dtype(), "gdn_decode_step_cuda dt_bias");
  const int nw_kind = gdn_float_kind(nw_c.dtype(), "gdn_decode_step_cuda norm_weight");

  Tensor mask_holder;
  const int mask_kind =
      gdn_mask_kind(active_mask, mask_holder, B, "gdn_decode_step_cuda");
  const void* mask_ptr = (mask_kind >= 0) ? mask_holder.data_ptr() : nullptr;

  Tensor out = Tensor::empty({B, 1, H_v, D_v}, dt, state.device());
  const int64_t total_heads = B * H_v;
  if (total_heads == 0) return out;
  const int64_t key_repeat = H_v / H_k;
  const cudaStream_t stream = getCurrentCUDAStream().stream();

  if (dt == DType::BFloat16) {
    gdn_decode_step_kernel<tensorplay::BFloat16>
        <<<static_cast<unsigned>(total_heads), 512, 0, stream>>>(
            qc.data_ptr<tensorplay::BFloat16>(),
            kc.data_ptr<tensorplay::BFloat16>(),
            vc.data_ptr<tensorplay::BFloat16>(), ac.data_ptr(), a_kind,
            bc.data_ptr(), b_kind, A_c.data_ptr(), A_kind, dtb_c.data_ptr(),
            dtb_kind, state.data_ptr<float>(), nw_c.data_ptr(), nw_kind,
            zc.data_ptr<tensorplay::BFloat16>(), mask_ptr, mask_kind,
            out.data_ptr<tensorplay::BFloat16>(), H_k, H_v, key_repeat, D_k,
            D_v, static_cast<float>(scale), static_cast<float>(eps),
            output_gate_sigmoid);
  } else if (dt == DType::Float16) {
    gdn_decode_step_kernel<tensorplay::Half>
        <<<static_cast<unsigned>(total_heads), 512, 0, stream>>>(
            qc.data_ptr<tensorplay::Half>(), kc.data_ptr<tensorplay::Half>(),
            vc.data_ptr<tensorplay::Half>(), ac.data_ptr(), a_kind,
            bc.data_ptr(), b_kind, A_c.data_ptr(), A_kind, dtb_c.data_ptr(),
            dtb_kind, state.data_ptr<float>(), nw_c.data_ptr(), nw_kind,
            zc.data_ptr<tensorplay::Half>(), mask_ptr, mask_kind,
            out.data_ptr<tensorplay::Half>(), H_k, H_v, key_repeat, D_k, D_v,
            static_cast<float>(scale), static_cast<float>(eps),
            output_gate_sigmoid);
  } else {
    gdn_decode_step_kernel<float>
        <<<static_cast<unsigned>(total_heads), 512, 0, stream>>>(
            qc.data_ptr<float>(), kc.data_ptr<float>(), vc.data_ptr<float>(),
            ac.data_ptr(), a_kind, bc.data_ptr(), b_kind, A_c.data_ptr(),
            A_kind, dtb_c.data_ptr(), dtb_kind, state.data_ptr<float>(),
            nw_c.data_ptr(), nw_kind, zc.data_ptr<float>(), mask_ptr, mask_kind,
            out.data_ptr<float>(), H_k, H_v, key_repeat, D_k, D_v,
            static_cast<float>(scale), static_cast<float>(eps),
            output_gate_sigmoid);
  }
  TP_GDN_CUDA_CHECK(cudaGetLastError());
  return out;
}


namespace {
// ---------------------------------------------------------------------------
// Fused Single-Token GQA Decode SDPA (masked & unmasked, D <= 256, CUDA/DCU/MetaX)
// and Zero-Allocation Accelerator-Graph-Safe Static KV-Cache Update
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sdpa_dec_subwarp32_sum(float val) {
#if defined(USE_ROCM) || defined(USE_METAX)
  constexpr unsigned long long kMask = 0xffffffffffffffffull;
#else
  constexpr unsigned int kMask = 0xffffffffu;
#endif
  val += __shfl_xor_sync(kMask, val, 16, 32);
  val += __shfl_xor_sync(kMask, val, 8, 32);
  val += __shfl_xor_sync(kMask, val, 4, 32);
  val += __shfl_xor_sync(kMask, val, 2, 32);
  val += __shfl_xor_sync(kMask, val, 1, 32);
  return val;
}

__device__ __forceinline__ bool sdpa_dec_read_mask(
    const void* mask_ptr,
    int mask_kind,
    int64_t offset,
    float& bias_out) {
  if (mask_kind == 0 || mask_ptr == nullptr) {
    bias_out = 0.0f;
    return true;
  }
  if (mask_kind == 1) {
    if (!static_cast<const bool*>(mask_ptr)[offset]) return false;
    bias_out = 0.0f;
    return true;
  }
  float mv = 0.0f;
  if (mask_kind == 2) {
    mv = static_cast<const float*>(mask_ptr)[offset];
  } else if (mask_kind == 3) {
    mv = static_cast<float>(static_cast<const tensorplay::BFloat16*>(mask_ptr)[offset]);
  } else {
    mv = static_cast<float>(static_cast<const tensorplay::Half*>(mask_ptr)[offset]);
  }
  if (mv <= -1e30f) return false;
  bias_out = mv;
  return true;
}

// Vectorized 128-bit/64-bit/32-bit K/V load & register unpack helpers.
template <typename T, int kElems>
struct SdpaVecTraits;

template <>
struct SdpaVecTraits<tensorplay::BFloat16, 8> {
  using Pack = uint4;
  static constexpr size_t kAlign = 16;
  __device__ __forceinline__ static Pack load(const tensorplay::BFloat16* p) {
    return *reinterpret_cast<const uint4*>(p);
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[8]) {
    out[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    out[3] = __uint_as_float(v.y & 0xFFFF0000u);
    out[4] = __uint_as_float((v.z & 0xFFFFu) << 16);
    out[5] = __uint_as_float(v.z & 0xFFFF0000u);
    out[6] = __uint_as_float((v.w & 0xFFFFu) << 16);
    out[7] = __uint_as_float(v.w & 0xFFFF0000u);
  }
};

template <>
struct SdpaVecTraits<tensorplay::BFloat16, 4> {
  using Pack = uint2;
  static constexpr size_t kAlign = 8;
  __device__ __forceinline__ static Pack load(const tensorplay::BFloat16* p) {
    return *reinterpret_cast<const uint2*>(p);
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[4]) {
    out[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    out[3] = __uint_as_float(v.y & 0xFFFF0000u);
  }
};

template <>
struct SdpaVecTraits<tensorplay::BFloat16, 2> {
  using Pack = unsigned int;
  static constexpr size_t kAlign = 4;
  __device__ __forceinline__ static Pack load(const tensorplay::BFloat16* p) {
    return *reinterpret_cast<const unsigned int*>(p);
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[2]) {
    out[0] = __uint_as_float((v & 0xFFFFu) << 16);
    out[1] = __uint_as_float(v & 0xFFFF0000u);
  }
};

template <>
struct SdpaVecTraits<tensorplay::Half, 8> {
  using Pack = uint4;
  static constexpr size_t kAlign = 16;
  __device__ __forceinline__ static Pack load(const tensorplay::Half* p) {
    return *reinterpret_cast<const uint4*>(p);
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[8]) {
    const auto* h = reinterpret_cast<const tensorplay::Half*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = static_cast<float>(h[i]);
  }
};

template <>
struct SdpaVecTraits<tensorplay::Half, 4> {
  using Pack = uint2;
  static constexpr size_t kAlign = 8;
  __device__ __forceinline__ static Pack load(const tensorplay::Half* p) {
    return *reinterpret_cast<const uint2*>(p);
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[4]) {
    const auto* h = reinterpret_cast<const tensorplay::Half*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = static_cast<float>(h[i]);
  }
};

template <>
struct SdpaVecTraits<tensorplay::Half, 2> {
  using Pack = unsigned int;
  static constexpr size_t kAlign = 4;
  __device__ __forceinline__ static Pack load(const tensorplay::Half* p) {
    return *reinterpret_cast<const unsigned int*>(p);
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[2]) {
    const auto* h = reinterpret_cast<const tensorplay::Half*>(&v);
    out[0] = static_cast<float>(h[0]);
    out[1] = static_cast<float>(h[1]);
  }
};

struct SdpaFloat8 {
  float4 lo;
  float4 hi;
};

template <>
struct SdpaVecTraits<float, 8> {
  using Pack = SdpaFloat8;
  static constexpr size_t kAlign = 16;
  __device__ __forceinline__ static Pack load(const float* p) {
    Pack res;
    res.lo = *reinterpret_cast<const float4*>(p);
    res.hi = *reinterpret_cast<const float4*>(p + 4);
    return res;
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[8]) {
    out[0] = v.lo.x;
    out[1] = v.lo.y;
    out[2] = v.lo.z;
    out[3] = v.lo.w;
    out[4] = v.hi.x;
    out[5] = v.hi.y;
    out[6] = v.hi.z;
    out[7] = v.hi.w;
  }
};

template <>
struct SdpaVecTraits<float, 4> {
  using Pack = float4;
  static constexpr size_t kAlign = 16;
  __device__ __forceinline__ static Pack load(const float* p) {
    return *reinterpret_cast<const float4*>(p);
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[4]) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
};

template <>
struct SdpaVecTraits<float, 2> {
  using Pack = float2;
  static constexpr size_t kAlign = 8;
  __device__ __forceinline__ static Pack load(const float* p) {
    return *reinterpret_cast<const float2*>(p);
  }
  __device__ __forceinline__ static void unpack(Pack v, float out[2]) {
    out[0] = v.x;
    out[1] = v.y;
  }
};

// 8 sub-warps of 32 lanes (256 threads/block, wave64 & wave32 safe).
// Groups up to kGChunk (2/4/6/8) query heads per KV head in a single block so
// K/V are read ONCE from HBM2e, stores Q in bank-conflict-free SoA LDS
// (reused for the epilogue accumulator merge, 8 KB total LDS), uses 128-bit
// vectorized K/V loads with overlapped K+V HBM requests, and Split-KV across
// blocks for full CU/SM saturation.
template <typename T, int kElems, int kGChunk, bool kVec>
__global__ void __launch_bounds__(256)
sdpa_decode_gqa_kernel(const T* __restrict__ q_ptr,
                       const T* __restrict__ k_ptr,
                       const T* __restrict__ v_ptr,
                       const void* __restrict__ mask_ptr,
                       int mask_kind,
                       int64_t mask_bs,
                       int64_t mask_hs,
                       int64_t mask_ts,
                       T* __restrict__ out_ptr,
                       float* __restrict__ lse_ptr,
                       float* __restrict__ partial_out,
                       float* __restrict__ partial_m,
                       float* __restrict__ partial_l,
                       int64_t B,
                       int64_t Hq,
                       int64_t Hkv,
                       int64_t G,
                       int64_t num_g_chunks,
                       int64_t Tk,
                       int64_t D,
                       int64_t q_bs,
                       int64_t q_hs,
                       int64_t k_bs,
                       int64_t k_hs,
                       int64_t k_ts,
                       int64_t v_bs,
                       int64_t v_hs,
                       int64_t v_ts,
                       float scale,
                       int num_splits) {
  constexpr int kSubWarps = 8;
  using Vec = SdpaVecTraits<T, kElems>;
  using PackT = typename Vec::Pack;

  const int64_t block_idx = static_cast<int64_t>(blockIdx.x);
  const int split = static_cast<int>(block_idx % num_splits);
  const int64_t bh_g = block_idx / num_splits;
  const int64_t g_chunk = bh_g % num_g_chunks;
  const int64_t bhkv = bh_g / num_g_chunks;
  const int64_t b = bhkv / Hkv;
  const int64_t hkv = bhkv - b * Hkv;

  const int64_t g_base = g_chunk * kGChunk;
  const int g_cnt = static_cast<int>(
      (g_base + kGChunk <= G) ? kGChunk : (G - g_base));
  const int64_t hq_base = hkv * G + g_base;

  const int tid = static_cast<int>(threadIdx.x);
  const int sub = tid >> 5;   // 0..7
  const int lane = tid & 31;  // 0..31

  // 8 KB shared union: bank-conflict-free SoA Q during KV scan,
  // then epilogue sub-warp accumulator merge after KV scan.
  __shared__ union {
    float q[kGChunk][kElems][32];
    float acc[kSubWarps][256];
  } smem_buf;
  __shared__ float smem_m[kSubWarps];
  __shared__ float smem_l[kSubWarps];

  constexpr float kLog2e = 1.4426950408889634f;
  // Parallel Q load: each sub-warp sub < g_cnt loads one query head into SoA
  // LDS pre-scaled by scale * log2(e) so softmax runs in base-2 with exp2f.
  if (sub < g_cnt) {
    const T* qh = q_ptr + b * q_bs + (hq_base + sub) * q_hs;
    const float scale_log2 = scale * kLog2e;
#pragma unroll
    for (int r = 0; r < kElems; ++r) {
      const int d = lane * kElems + r;
      smem_buf.q[sub][r][lane] =
          (d < D) ? (static_cast<float>(qh[d]) * scale_log2) : 0.0f;
    }
  }
  __syncthreads();

  float acc[kGChunk][kElems];
  float m_loc[kGChunk];
  float l_loc[kGChunk];

#pragma unroll
  for (int g = 0; g < kGChunk; ++g) {
    m_loc[g] = -INFINITY;
    l_loc[g] = 0.0f;
#pragma unroll
    for (int r = 0; r < kElems; ++r) {
      acc[g][r] = 0.0f;
    }
  }

  const int64_t tokens_per_split = (Tk + num_splits - 1) / num_splits;
  const int64_t t_start = static_cast<int64_t>(split) * tokens_per_split;
  const int64_t t_end = (t_start + tokens_per_split < Tk)
                            ? (t_start + tokens_per_split)
                            : Tk;

  const T* k_head = k_ptr + b * k_bs + hkv * k_hs;
  const T* v_head = v_ptr + b * v_bs + hkv * v_hs;
  const bool shared_head_mask = (mask_kind == 0 || mask_hs == 0);
  const int64_t mask_b_base = b * mask_bs;
  const int lane_d = lane * kElems;

  for (int64_t t = t_start + sub; t < t_end; t += kSubWarps) {
    float shared_bias = 0.0f;
    if (shared_head_mask && mask_kind != 0) {
      if (!sdpa_dec_read_mask(mask_ptr, mask_kind, mask_b_base + t * mask_ts,
                              shared_bias)) {
        continue;
      }
    }

    const T* kt = k_head + t * k_ts;
    const T* vt = v_head + t * v_ts;

    float kv_reg[kElems];
    PackT v_pack;
    if constexpr (kVec) {
      const PackT k_pack = Vec::load(kt + lane_d);
      // Issue V vector load immediately while K dot/shfl/exp executes -> overlaps HBM latency.
      if (shared_head_mask) {
        v_pack = Vec::load(vt + lane_d);
      }
      Vec::unpack(k_pack, kv_reg);
    } else {
#pragma unroll
      for (int r = 0; r < kElems; ++r) {
        const int d = lane_d + r;
        kv_reg[r] = (d < D) ? static_cast<float>(kt[d]) : 0.0f;
      }
    }

    float p_val[kGChunk];
    bool any_active = false;
#pragma unroll
    for (int g = 0; g < kGChunk; ++g) {
      p_val[g] = 0.0f;
      if (g >= g_cnt) continue;
      float bias = shared_bias;
      if (!shared_head_mask) {
        const int64_t m_off =
            mask_b_base + (hq_base + g) * mask_hs + t * mask_ts;
        if (!sdpa_dec_read_mask(mask_ptr, mask_kind, m_off, bias)) continue;
      }
      float dot = 0.0f;
#pragma unroll
      for (int r = 0; r < kElems; ++r) {
        dot = fmaf(smem_buf.q[g][r][lane], kv_reg[r], dot);
      }
      const float score =
          sdpa_dec_subwarp32_sum(dot) + (mask_kind != 0 ? bias * kLog2e : 0.0f);
      const float m_old = m_loc[g];
      const float m_new = (score > m_old) ? score : m_old;
      const float alpha = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
      const float p = exp2f(score - m_new);
      m_loc[g] = m_new;
      l_loc[g] = l_loc[g] * alpha + p;
      // Uniform across all 32 lanes of the sub-warp (zero divergence).
      if (alpha != 1.0f) {
#pragma unroll
        for (int r = 0; r < kElems; ++r) {
          acc[g][r] *= alpha;
        }
      }
      p_val[g] = p;
      any_active = true;
    }

    if (!any_active) continue;

    if constexpr (kVec) {
      if (!shared_head_mask) {
        v_pack = Vec::load(vt + lane_d);
      }
      Vec::unpack(v_pack, kv_reg);
    } else {
#pragma unroll
      for (int r = 0; r < kElems; ++r) {
        const int d = lane_d + r;
        kv_reg[r] = (d < D) ? static_cast<float>(vt[d]) : 0.0f;
      }
    }
#pragma unroll
    for (int g = 0; g < kGChunk; ++g) {
      if (g < g_cnt && p_val[g] != 0.0f) {
        const float pg = p_val[g];
#pragma unroll
        for (int r = 0; r < kElems; ++r) {
          acc[g][r] = fmaf(pg, kv_reg[r], acc[g][r]);
        }
      }
    }
  }

  // Ensure all sub-warps have finished reading smem_buf.q before reusing it for acc.
  __syncthreads();

#pragma unroll
  for (int g = 0; g < kGChunk; ++g) {
    if (g >= g_cnt) break;
    if (lane == 0) {
      smem_m[sub] = m_loc[g];
      smem_l[sub] = l_loc[g];
    }
#pragma unroll
    for (int r = 0; r < kElems; ++r) {
      const int d = lane_d + r;
      if (d < D) {
        smem_buf.acc[sub][d] = acc[g][r];
      }
    }
    __syncthreads();

    if (tid < D) {
      float m_max = -INFINITY;
#pragma unroll
      for (int s = 0; s < kSubWarps; ++s) {
        if (smem_m[s] > m_max) m_max = smem_m[s];
      }
      float l_tot = 0.0f;
      float o_val = 0.0f;
      if (m_max != -INFINITY) {
#pragma unroll
        for (int s = 0; s < kSubWarps; ++s) {
          if (smem_l[s] > 0.0f) {
            const float w = exp2f(smem_m[s] - m_max);
            l_tot += smem_l[s] * w;
            o_val = fmaf(smem_buf.acc[s][tid], w, o_val);
          }
        }
      }
      const int64_t hq = hq_base + g;
      const int64_t bhq = b * Hq + hq;
      if (num_splits == 1) {
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        out_ptr[bhq * D + tid] = T(o_val * inv_l);
        if (tid == 0 && lse_ptr != nullptr) {
          constexpr float kLn2 = 0.6931471805599453f;
          lse_ptr[bhq] = (l_tot > 0.0f) ? (m_max * kLn2 + logf(l_tot)) : -INFINITY;
        }
      } else {
        const int64_t slot = bhq * num_splits + split;
        partial_out[slot * D + tid] = o_val;
        if (tid == 0) {
          partial_m[slot] = m_max;
          partial_l[slot] = l_tot;
        }
      }
    }
    __syncthreads();
  }
}

template <typename T>
__global__ void __launch_bounds__(256)
sdpa_decode_gqa_reduce_kernel(const float* __restrict__ partial_out,
                              const float* __restrict__ partial_m,
                              const float* __restrict__ partial_l,
                              T* __restrict__ out_ptr,
                              float* __restrict__ lse_ptr,
                              int64_t num_bhq,
                              int64_t D,
                              int num_splits) {
  const int64_t bhq = static_cast<int64_t>(blockIdx.x);
  if (bhq >= num_bhq) return;
  const int d = static_cast<int>(threadIdx.x);
  if (d >= D) return;

  const int64_t base = bhq * num_splits;
  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const float ms = partial_m[base + s];
    if (ms > m_max) m_max = ms;
  }
  float l_tot = 0.0f;
  float o_val = 0.0f;
  if (m_max != -INFINITY) {
    for (int s = 0; s < num_splits; ++s) {
      const float ls = partial_l[base + s];
      if (ls > 0.0f) {
        const float w = exp2f(partial_m[base + s] - m_max);
        l_tot += ls * w;
        o_val = fmaf(partial_out[(base + s) * D + d], w, o_val);
      }
    }
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  out_ptr[bhq * D + d] = T(o_val * inv_l);
  if (d == 0 && lse_ptr != nullptr) {
    constexpr float kLn2 = 0.6931471805599453f;
    lse_ptr[bhq] = (l_tot > 0.0f) ? (m_max * kLn2 + logf(l_tot)) : -INFINITY;
  }
}

template <typename ScalarT, int kElems, int kGChunk>
inline void sdpa_decode_gqa_launch_inner(
    const Tensor& q_v,
    const Tensor& k_v,
    const Tensor& v_v,
    const void* mask_ptr,
    int mask_kind,
    int64_t mask_bs,
    int64_t mask_hs,
    int64_t mask_ts,
    Tensor& out,
    float* lse_ptr,
    float* po_ptr,
    float* pm_ptr,
    float* pl_ptr,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t G,
    int64_t num_g_chunks,
    int64_t Tk,
    int64_t D,
    float scale,
    int num_splits,
    unsigned grid,
    cudaStream_t stream) {
  const auto* qp = q_v.data_ptr<ScalarT>();
  const auto* kp = k_v.data_ptr<ScalarT>();
  const auto* vp = v_v.data_ptr<ScalarT>();
  constexpr size_t kAlign = SdpaVecTraits<ScalarT, kElems>::kAlign;
  const bool vec_ok =
      (D == kElems * 32) &&
      ((reinterpret_cast<uintptr_t>(kp) % kAlign) == 0) &&
      ((reinterpret_cast<uintptr_t>(vp) % kAlign) == 0) &&
      ((k_v.stride(0) % kElems) == 0) &&
      ((k_v.stride(1) % kElems) == 0) &&
      ((k_v.stride(2) % kElems) == 0) &&
      ((v_v.stride(0) % kElems) == 0) &&
      ((v_v.stride(1) % kElems) == 0) &&
      ((v_v.stride(2) % kElems) == 0);
  if (vec_ok) {
    sdpa_decode_gqa_kernel<ScalarT, kElems, kGChunk, true>
        <<<grid, 256, 0, stream>>>(
            qp, kp, vp, mask_ptr, mask_kind, mask_bs, mask_hs, mask_ts,
            out.data_ptr<ScalarT>(), lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G,
            num_g_chunks, Tk, D, q_v.stride(0), q_v.stride(1), k_v.stride(0),
            k_v.stride(1), k_v.stride(2), v_v.stride(0), v_v.stride(1),
            v_v.stride(2), scale, num_splits);
  } else {
    sdpa_decode_gqa_kernel<ScalarT, kElems, kGChunk, false>
        <<<grid, 256, 0, stream>>>(
            qp, kp, vp, mask_ptr, mask_kind, mask_bs, mask_hs, mask_ts,
            out.data_ptr<ScalarT>(), lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G,
            num_g_chunks, Tk, D, q_v.stride(0), q_v.stride(1), k_v.stride(0),
            k_v.stride(1), k_v.stride(2), v_v.stride(0), v_v.stride(1),
            v_v.stride(2), scale, num_splits);
  }
}

template <typename ScalarT, int kElems>
inline void sdpa_decode_gqa_launch_g(
    int g_chunk_sz,
    const Tensor& q_v,
    const Tensor& k_v,
    const Tensor& v_v,
    const void* mask_ptr,
    int mask_kind,
    int64_t mask_bs,
    int64_t mask_hs,
    int64_t mask_ts,
    Tensor& out,
    float* lse_ptr,
    float* po_ptr,
    float* pm_ptr,
    float* pl_ptr,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t G,
    int64_t num_g_chunks,
    int64_t Tk,
    int64_t D,
    float scale,
    int num_splits,
    unsigned grid,
    cudaStream_t stream) {
  if (g_chunk_sz == 2) {
    sdpa_decode_gqa_launch_inner<ScalarT, kElems, 2>(
        q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs, mask_ts, out,
        lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G, num_g_chunks, Tk, D,
        scale, num_splits, grid, stream);
  } else if (g_chunk_sz == 4) {
    sdpa_decode_gqa_launch_inner<ScalarT, kElems, 4>(
        q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs, mask_ts, out,
        lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G, num_g_chunks, Tk, D,
        scale, num_splits, grid, stream);
  } else if (g_chunk_sz == 6) {
    sdpa_decode_gqa_launch_inner<ScalarT, kElems, 6>(
        q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs, mask_ts, out,
        lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G, num_g_chunks, Tk, D,
        scale, num_splits, grid, stream);
  } else {
    sdpa_decode_gqa_launch_inner<ScalarT, kElems, 8>(
        q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs, mask_ts, out,
        lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G, num_g_chunks, Tk, D,
        scale, num_splits, grid, stream);
  }
}

template <typename ScalarT>
inline void sdpa_decode_gqa_launch_dtype(
    int g_chunk_sz,
    const Tensor& q_v,
    const Tensor& k_v,
    const Tensor& v_v,
    const void* mask_ptr,
    int mask_kind,
    int64_t mask_bs,
    int64_t mask_hs,
    int64_t mask_ts,
    Tensor& out,
    float* lse_ptr,
    float* po_ptr,
    float* pm_ptr,
    float* pl_ptr,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t G,
    int64_t num_g_chunks,
    int64_t Tk,
    int64_t D,
    float scale,
    int num_splits,
    unsigned grid,
    cudaStream_t stream) {
  if (D <= 64) {
    sdpa_decode_gqa_launch_g<ScalarT, 2>(
        g_chunk_sz, q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs,
        mask_ts, out, lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G,
        num_g_chunks, Tk, D, scale, num_splits, grid, stream);
  } else if (D <= 128) {
    sdpa_decode_gqa_launch_g<ScalarT, 4>(
        g_chunk_sz, q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs,
        mask_ts, out, lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G,
        num_g_chunks, Tk, D, scale, num_splits, grid, stream);
  } else {
    sdpa_decode_gqa_launch_g<ScalarT, 8>(
        g_chunk_sz, q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs,
        mask_ts, out, lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G,
        num_g_chunks, Tk, D, scale, num_splits, grid, stream);
  }
  if (num_splits > 1) {
    sdpa_decode_gqa_reduce_kernel<ScalarT>
        <<<static_cast<unsigned>(B * Hq), 256, 0, stream>>>(
            po_ptr, pm_ptr, pl_ptr, out.data_ptr<ScalarT>(), lse_ptr, B * Hq, D,
            num_splits);
  }
}

constexpr size_t kDecodeGqaSharedWsBytes = 16 * 1024 * 1024;

inline float* decode_gqa_shared_workspace(const Device& device,
                                          int64_t need_floats,
                                          Tensor& fallback_owner) {
  const size_t need_bytes = static_cast<size_t>(need_floats) * sizeof(float);
  if (need_bytes > kDecodeGqaSharedWsBytes) {
    fallback_owner = Tensor::empty({need_floats}, DType::Float32, device);
    return fallback_owner.data_ptr<float>();
  }
  struct Entry {
    Tensor buf;
    float* ptr = nullptr;
    size_t bytes = 0;
  };
  static std::mutex ws_mu;
  static auto* table = new std::map<std::pair<int, void*>, Entry>();
  const bool capturing = tensorplay::cuda::isCapturing();
  void* key_stream = capturing ? nullptr : getCurrentCUDAStream().stream();
  const int dev_idx = device.index();
  std::lock_guard<std::mutex> lock(ws_mu);
  auto& entry = (*table)[{dev_idx, key_stream}];
  if (entry.bytes < need_bytes) {
    if (capturing) {
      fallback_owner = Tensor::empty({need_floats}, DType::Float32, device);
      return fallback_owner.data_ptr<float>();
    }
    entry.buf = Tensor::empty(
        {static_cast<int64_t>(kDecodeGqaSharedWsBytes / sizeof(float))},
        DType::Float32, device);
    entry.ptr = entry.buf.data_ptr<float>();
    entry.bytes = kDecodeGqaSharedWsBytes;
  }
  return entry.ptr;
}

Tensor sdpa_decode_gqa_cuda_body(const Tensor& query,
                            const Tensor& key,
                            const Tensor& value,
                            const std::optional<Tensor>& attn_mask,
                            std::optional<double> scale_opt,
                            Tensor* lse_out = nullptr) {
  TP_CHECK(query.device().is_cuda() && key.device() == query.device() &&
               value.device() == query.device(),
           "_sdpa_decode_gqa: q, k, v must be on the same CUDA device");
  TP_CHECK(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
           "_sdpa_decode_gqa: q, k, v must be 4D [B, H, T, D]");
  const int64_t B = query.size(0);
  const int64_t Hq = query.size(1);
  const int64_t Tq = query.size(2);
  const int64_t D = query.size(3);
  const int64_t Hkv = key.size(1);
  const int64_t Tk = key.size(2);
  TP_CHECK(Tq == 1 && Tk > 0 && D > 0 && D <= 256 &&
               key.size(0) == B && value.size(0) == B &&
               value.size(1) == Hkv && value.size(2) == Tk &&
               key.size(3) == D && value.size(3) == D &&
               Hkv > 0 && Hq % Hkv == 0,
           "_sdpa_decode_gqa: invalid decode shape (expected Tq==1, D<=256, Hq%Hkv==0)");
  const DType dt = query.dtype();
  TP_CHECK((dt == DType::BFloat16 || dt == DType::Float16 || dt == DType::Float32) &&
               key.dtype() == dt && value.dtype() == dt,
           "_sdpa_decode_gqa: q, k, v must share bf16/fp16/fp32 dtype");
  OptionalCUDAGuard device_guard(query.device());

  // Preserve non-contiguous static KV cache views without copying!
  Tensor q_v = (query.stride(3) == 1) ? query : query.contiguous();
  Tensor k_v = (key.stride(3) == 1) ? key : key.contiguous();
  Tensor v_v = (value.stride(3) == 1) ? value : value.contiguous();

  Tensor mask_holder;
  const void* mask_ptr = nullptr;
  int mask_kind = 0;
  int64_t mask_bs = 0, mask_hs = 0, mask_ts = 1;
  if (attn_mask.has_value() && attn_mask->defined()) {
    const Tensor& m = *attn_mask;
    TP_CHECK(m.device() == query.device() && m.dim() == 4 &&
                 m.size(2) == 1 && m.size(3) == Tk &&
                 (m.size(0) == 1 || m.size(0) == B) &&
                 (m.size(1) == 1 || m.size(1) == Hq),
             "_sdpa_decode_gqa: attn_mask must be 4D [1|B, 1|Hq, 1, Tk]");
    mask_holder = m;
    mask_ptr = mask_holder.data_ptr();
    mask_bs = (mask_holder.size(0) == 1) ? 0 : mask_holder.stride(0);
    mask_hs = (mask_holder.size(1) == 1) ? 0 : mask_holder.stride(1);
    mask_ts = mask_holder.stride(3);
    if (mask_holder.dtype() == DType::Bool) mask_kind = 1;
    else if (mask_holder.dtype() == DType::Float32) mask_kind = 2;
    else if (mask_holder.dtype() == DType::BFloat16) mask_kind = 3;
    else if (mask_holder.dtype() == DType::Float16) mask_kind = 4;
    else TP_THROW(RuntimeError, "_sdpa_decode_gqa: unsupported attn_mask dtype");
  }

  const int64_t G = Hq / Hkv;
  if ((!attn_mask.has_value() || !attn_mask->defined()) &&
      (dt == DType::BFloat16 || dt == DType::Float16) &&
      G >= 4 && Tk >= 512 && B * Hkv >= 8 &&
      can_use_cudnn_sdpa(query, key, value, std::nullopt, 0.0,
                         /*is_causal=*/false, /*enable_gqa=*/G > 1,
                         /*debug=*/false)) {
    Tensor out_cudnn, lse_cudnn, seed_unused, offset_unused;
    if (try_cudnn_sdpa_forward(query, key, value, std::nullopt,
                               /*compute_logsumexp=*/lse_out != nullptr, 0.0,
                               /*is_causal=*/false, scale_opt,
                               out_cudnn, lse_cudnn, seed_unused,
                               offset_unused)) {
      if (lse_out != nullptr) {
        *lse_out = lse_cudnn.dim() == 4 ? lse_cudnn.squeeze(-1) : lse_cudnn;
      }
      return out_cudnn;
    }
  }

  Tensor out = Tensor::empty({B, Hq, 1, D}, dt, query.device());
  Tensor lse;
  float* lse_ptr = nullptr;
  if (lse_out != nullptr) {
    lse = Tensor::empty({B, Hq, 1}, DType::Float32, query.device());
    lse_ptr = lse.data_ptr<float>();
  }
  if (B == 0 || Hq == 0) {
    if (lse_out != nullptr) *lse_out = std::move(lse);
    return out;
  }

  const float scale = scale_opt.has_value()
                          ? static_cast<float>(*scale_opt)
                          : (1.0f / sqrtf(static_cast<float>(D)));
  const int g_chunk_sz = (G <= 2) ? 2 : ((G <= 4) ? 4 : ((G <= 6) ? 6 : 8));
  const int64_t num_g_chunks = (G + g_chunk_sz - 1) / g_chunk_sz;
  const int64_t base_blocks = B * Hkv * num_g_chunks;

  // FlashDecoding Split-KV: target >= 384 blocks to saturate 104-AP MetaX C550
  // & 82-SM Ampere GPUs while avoiding unnecessary reduce-kernel overhead when
  // base_blocks already saturates all CUs/SMs.
  int num_splits = 1;
  if (base_blocks < 384 && Tk >= 256) {
    const int max_by_tk = static_cast<int>(Tk / 128);
    const int target = static_cast<int>((384 + base_blocks - 1) / base_blocks);
    num_splits = std::max(1, std::min(16, std::min(max_by_tk, target)));
  }

  Tensor split_scratch;
  float* po_ptr = nullptr;
  float* pm_ptr = nullptr;
  float* pl_ptr = nullptr;
  if (num_splits > 1) {
    const int64_t out_elems = B * Hq * num_splits * D;
    const int64_t stat_elems = B * Hq * num_splits;
    po_ptr = decode_gqa_shared_workspace(
        query.device(), out_elems + 2 * stat_elems, split_scratch);
    pm_ptr = po_ptr + out_elems;
    pl_ptr = pm_ptr + stat_elems;
  }

  const unsigned grid = static_cast<unsigned>(base_blocks * num_splits);
  const cudaStream_t stream = getCurrentCUDAStream().stream();

  if (dt == DType::BFloat16) {
    sdpa_decode_gqa_launch_dtype<tensorplay::BFloat16>(
        g_chunk_sz, q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs,
        mask_ts, out, lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G,
        num_g_chunks, Tk, D, scale, num_splits, grid, stream);
  } else if (dt == DType::Float16) {
    sdpa_decode_gqa_launch_dtype<tensorplay::Half>(
        g_chunk_sz, q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs,
        mask_ts, out, lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G,
        num_g_chunks, Tk, D, scale, num_splits, grid, stream);
  } else {
    sdpa_decode_gqa_launch_dtype<float>(
        g_chunk_sz, q_v, k_v, v_v, mask_ptr, mask_kind, mask_bs, mask_hs,
        mask_ts, out, lse_ptr, po_ptr, pm_ptr, pl_ptr, B, Hq, Hkv, G,
        num_g_chunks, Tk, D, scale, num_splits, grid, stream);
  }

  TP_GDN_CUDA_CHECK(cudaGetLastError());
  if (lse_out != nullptr) *lse_out = std::move(lse);
  return out;
}

template <typename T>
__global__ void __launch_bounds__(256)
kv_cache_update_kernel(T* __restrict__ k_cache,
                       T* __restrict__ v_cache,
                       const T* __restrict__ k_new,
                       const T* __restrict__ v_new,
                       const int64_t* __restrict__ cache_pos,
                       bool per_batch_pos,
                       int64_t B,
                       int64_t Hkv,
                       int64_t T_new,
                       int64_t MaxT,
                       int64_t D,
                       int64_t kc_bs,
                       int64_t kc_hs,
                       int64_t kc_ts,
                       int64_t vc_bs,
                       int64_t vc_hs,
                       int64_t vc_ts) {
  const int64_t total = B * Hkv * T_new * D;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    int64_t rem = idx;
    const int64_t d = rem % D; rem /= D;
    const int64_t t = rem % T_new; rem /= T_new;
    const int64_t h = rem % Hkv; rem /= Hkv;
    const int64_t b = rem;
    const int64_t dst_t = (per_batch_pos ? cache_pos[b] : cache_pos[0]) + t;
    if (dst_t >= 0 && dst_t < MaxT) {
      k_cache[b * kc_bs + h * kc_hs + dst_t * kc_ts + d] = k_new[idx];
      v_cache[b * vc_bs + h * vc_hs + dst_t * vc_ts + d] = v_new[idx];
    }
  }
}

void kv_cache_update_cuda_body(Tensor& k_cache,
                          Tensor& v_cache,
                          const Tensor& k_new,
                          const Tensor& v_new,
                          const Tensor& cache_pos) {
  TP_CHECK(k_cache.device().is_cuda() && v_cache.device() == k_cache.device() &&
               k_new.device() == k_cache.device() &&
               v_new.device() == k_cache.device() &&
               cache_pos.device() == k_cache.device(),
           "_kv_cache_update: all tensors must be on the same CUDA device");
  TP_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 && k_new.dim() == 4 &&
               v_new.dim() == 4 && k_cache.stride(3) == 1 &&
               v_cache.stride(3) == 1,
           "_kv_cache_update: expected 4D [B, Hkv, T, D] tensors with stride(3)==1");
  const int64_t B = k_new.size(0);
  const int64_t Hkv = k_new.size(1);
  const int64_t T_new = k_new.size(2);
  const int64_t D = k_new.size(3);
  const int64_t MaxT = k_cache.size(2);
  TP_CHECK(k_cache.size(0) == B && k_cache.size(1) == Hkv &&
               k_cache.size(3) == D && v_cache.size(0) == B &&
               v_cache.size(1) == Hkv && v_cache.size(2) == MaxT &&
               v_cache.size(3) == D && v_new.size(0) == B &&
               v_new.size(1) == Hkv && v_new.size(2) == T_new &&
               v_new.size(3) == D,
           "_kv_cache_update: shape mismatch");
  TP_CHECK(cache_pos.dtype() == DType::Int64 &&
               (cache_pos.numel() == 1 || cache_pos.numel() == B),
           "_kv_cache_update: cache_pos must be CUDA int64 with 1 or B elements");
  const DType dt = k_cache.dtype();
  TP_CHECK((dt == DType::BFloat16 || dt == DType::Float16 || dt == DType::Float32) &&
               v_cache.dtype() == dt && k_new.dtype() == dt && v_new.dtype() == dt,
           "_kv_cache_update: dtype mismatch");
  OptionalCUDAGuard device_guard(k_cache.device());

  Tensor kn = k_new.is_contiguous() ? k_new : k_new.contiguous();
  Tensor vn = v_new.is_contiguous() ? v_new : v_new.contiguous();
  Tensor cp = cache_pos.is_contiguous() ? cache_pos : cache_pos.contiguous();
  const int64_t total = B * Hkv * T_new * D;
  if (total == 0) return;
  const bool per_batch = (cp.numel() == B && B > 1);
  const int blocks =
      static_cast<int>(std::min<int64_t>((total + 255) / 256, 65535));
  const cudaStream_t stream = getCurrentCUDAStream().stream();

  if (dt == DType::BFloat16) {
    kv_cache_update_kernel<tensorplay::BFloat16>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            k_cache.data_ptr<tensorplay::BFloat16>(),
            v_cache.data_ptr<tensorplay::BFloat16>(),
            kn.data_ptr<tensorplay::BFloat16>(),
            vn.data_ptr<tensorplay::BFloat16>(), cp.data_ptr<int64_t>(),
            per_batch, B, Hkv, T_new, MaxT, D, k_cache.stride(0),
            k_cache.stride(1), k_cache.stride(2), v_cache.stride(0),
            v_cache.stride(1), v_cache.stride(2));
  } else if (dt == DType::Float16) {
    kv_cache_update_kernel<tensorplay::Half>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            k_cache.data_ptr<tensorplay::Half>(),
            v_cache.data_ptr<tensorplay::Half>(),
            kn.data_ptr<tensorplay::Half>(), vn.data_ptr<tensorplay::Half>(),
            cp.data_ptr<int64_t>(), per_batch, B, Hkv, T_new, MaxT, D,
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2));
  } else {
    kv_cache_update_kernel<float>
        <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            k_cache.data_ptr<float>(), v_cache.data_ptr<float>(),
            kn.data_ptr<float>(), vn.data_ptr<float>(), cp.data_ptr<int64_t>(),
            per_batch, B, Hkv, T_new, MaxT, D, k_cache.stride(0),
            k_cache.stride(1), k_cache.stride(2), v_cache.stride(0),
            v_cache.stride(1), v_cache.stride(2));
  }
  TP_GDN_CUDA_CHECK(cudaGetLastError());
}


}  // namespace

Tensor sdpa_decode_gqa_cuda(const Tensor& query,
                            const Tensor& key,
                            const Tensor& value,
                            const std::optional<Tensor>& attn_mask,
                            std::optional<double> scale_opt) {
  return sdpa_decode_gqa_cuda_body(query, key, value, attn_mask, scale_opt);
}

std::tuple<Tensor, Tensor> sdpa_decode_gqa_with_lse_cuda(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    std::optional<double> scale_opt) {
  Tensor lse;
  Tensor out = sdpa_decode_gqa_cuda_body(query, key, value, attn_mask, scale_opt,
                                         &lse);
  return std::make_tuple(std::move(out), std::move(lse));
}

void kv_cache_update_cuda(Tensor& k_cache,
                          Tensor& v_cache,
                          const Tensor& k_new,
                          const Tensor& v_new,
                          const Tensor& cache_pos) {
  kv_cache_update_cuda_body(k_cache, v_cache, k_new, v_new, cache_pos);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, GatedDeltaKernels) {
  m.impl("_gdn_chunk_decay", gdn_chunk_decay_fwd_cuda);
  m.impl("_gdn_chunk_decay_backward", gdn_chunk_decay_bwd_cuda);
  m.impl("_gdn_unit_lower_tri_inv", gdn_unit_lower_tri_inv_fwd_cuda);
  m.impl("_gdn_unit_lower_tri_inv_backward", gdn_unit_lower_tri_inv_bwd_cuda);
  m.impl("_gdn_chunk_scan", gdn_chunk_scan_fwd_cuda);
  m.impl("_gdn_chunk_scan_backward", gdn_chunk_scan_bwd_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
