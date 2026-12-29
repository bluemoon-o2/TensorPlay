// Native CUDA / Hygon DCU fused kernels for chunked GatedDeltaNet (GDN).
//
// Eliminates Python per-chunk loops, 7-pass decay matrix HBM round-trips,
// and 6-level Schur-complement autograd graphs across 48 GDN layers.
// Every kernel carries explicit __launch_bounds__ and wave64/wave32-safe
// reductions for Hygon BW1000 (gfx936) and NVIDIA CUDA alike.

#include "GatedDeltaKernels.h"
#include "BFloat16.h"
#include "CUDARuntime.h"
#include "CudaGemm.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "Half.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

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
