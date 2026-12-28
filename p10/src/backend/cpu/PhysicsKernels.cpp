// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0
//
// Native CPU kernels for continuous-field physics attention, geometric
// neighborhood search, and fused cross entropy.

#include "BFloat16.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Half.h"
#include "Parallel.h"
#include "Tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace tensorplay {
namespace cpu {

namespace {

template <typename T>
inline double load_as_double(const T* ptr, int64_t idx) {
  return static_cast<double>(ptr[idx]);
}

template <>
inline double load_as_double<Half>(const Half* ptr, int64_t idx) {
  return static_cast<double>(static_cast<float>(ptr[idx]));
}

template <>
inline double load_as_double<BFloat16>(const BFloat16* ptr, int64_t idx) {
  return static_cast<double>(static_cast<float>(ptr[idx]));
}

template <typename T>
inline void store_from_double(T* ptr, int64_t idx, double val) {
  ptr[idx] = static_cast<T>(val);
}

template <>
inline void store_from_double<Half>(Half* ptr, int64_t idx, double val) {
  ptr[idx] = Half(static_cast<float>(val));
}

template <>
inline void store_from_double<BFloat16>(BFloat16* ptr, int64_t idx, double val) {
  ptr[idx] = BFloat16(static_cast<float>(val));
}

inline double load_elem(const void* data, DType dtype, int64_t idx) {
  switch (dtype) {
    case DType::Float32:
      return static_cast<double>(static_cast<const float*>(data)[idx]);
    case DType::Float64:
      return static_cast<const double*>(data)[idx];
    case DType::Float16:
      return load_as_double(static_cast<const Half*>(data), idx);
    case DType::BFloat16:
      return load_as_double(static_cast<const BFloat16*>(data), idx);
    default:
      TP_THROW(TypeError, "unsupported floating dtype for physics/CE CPU kernel");
  }
}

inline void store_elem(void* data, DType dtype, int64_t idx, double val) {
  switch (dtype) {
    case DType::Float32:
      static_cast<float*>(data)[idx] = static_cast<float>(val);
      return;
    case DType::Float64:
      static_cast<double*>(data)[idx] = val;
      return;
    case DType::Float16:
      store_from_double(static_cast<Half*>(data), idx, val);
      return;
    case DType::BFloat16:
      store_from_double(static_cast<BFloat16*>(data), idx, val);
      return;
    default:
      TP_THROW(TypeError, "unsupported floating dtype for physics/CE CPU kernel");
  }
}

inline int64_t load_index(const void* data, DType dtype, int64_t idx) {
  if (dtype == DType::Int64) {
    return static_cast<const int64_t*>(data)[idx];
  }
  if (dtype == DType::Int32) {
    return static_cast<int64_t>(static_cast<const int32_t*>(data)[idx]);
  }
  TP_THROW(TypeError, "target index tensor must be int32 or int64");
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool physics_avx2_ok() {
  static const bool ok =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return ok;
}

__attribute__((target("avx2,fma")))
void physics_fmadd_row_f32_avx2(float* __restrict__ dst,
                                const float* __restrict__ src,
                                float scale, int64_t D) {
  const __m256 vs = _mm256_set1_ps(scale);
  int64_t d = 0;
  for (; d + 16 <= D; d += 16) {
    _mm256_storeu_ps(
        dst + d,
        _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + d), _mm256_loadu_ps(dst + d)));
    _mm256_storeu_ps(
        dst + d + 8,
        _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + d + 8),
                        _mm256_loadu_ps(dst + d + 8)));
  }
  for (; d + 8 <= D; d += 8) {
    _mm256_storeu_ps(
        dst + d,
        _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + d), _mm256_loadu_ps(dst + d)));
  }
  for (; d < D; ++d) {
    dst[d] += scale * src[d];
  }
}

__attribute__((target("avx2,fma")))
float physics_bwd_row_f32_avx2(float* __restrict__ gf_row,
                               const float* __restrict__ f_row,
                               const float* __restrict__ gn_row,
                               float wm, int64_t D) {
  const __m256 vw = _mm256_set1_ps(wm);
  __m256 vdot0 = _mm256_setzero_ps();
  __m256 vdot1 = _mm256_setzero_ps();
  int64_t d = 0;
  for (; d + 16 <= D; d += 16) {
    const __m256 vg0 = _mm256_loadu_ps(gn_row + d);
    const __m256 vg1 = _mm256_loadu_ps(gn_row + d + 8);
    _mm256_storeu_ps(gf_row + d,
                     _mm256_fmadd_ps(vw, vg0, _mm256_loadu_ps(gf_row + d)));
    _mm256_storeu_ps(gf_row + d + 8,
                     _mm256_fmadd_ps(vw, vg1, _mm256_loadu_ps(gf_row + d + 8)));
    vdot0 = _mm256_fmadd_ps(_mm256_loadu_ps(f_row + d), vg0, vdot0);
    vdot1 = _mm256_fmadd_ps(_mm256_loadu_ps(f_row + d + 8), vg1, vdot1);
  }
  vdot0 = _mm256_add_ps(vdot0, vdot1);
  for (; d + 8 <= D; d += 8) {
    const __m256 vg = _mm256_loadu_ps(gn_row + d);
    _mm256_storeu_ps(gf_row + d,
                     _mm256_fmadd_ps(vw, vg, _mm256_loadu_ps(gf_row + d)));
    vdot0 = _mm256_fmadd_ps(_mm256_loadu_ps(f_row + d), vg, vdot0);
  }
  alignas(32) float buf[8];
  _mm256_store_ps(buf, vdot0);
  float dot = buf[0] + buf[1] + buf[2] + buf[3] +
              buf[4] + buf[5] + buf[6] + buf[7];
  for (; d < D; ++d) {
    const float g = gn_row[d];
    gf_row[d] += wm * g;
    dot += f_row[d] * g;
  }
  return dot;
}
#endif

}  // namespace

std::tuple<Tensor, Tensor> physics_slice_aggregate_cpu(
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
  Tensor logits_c = slice_logits.contiguous();
  std::optional<Tensor> mask_c;
  if (point_mask.has_value()) {
    if (point_mask->dim() != 2 || point_mask->size(0) != B || point_mask->size(1) != N) {
      TP_THROW(RuntimeError, "_physics_slice_aggregate: point_mask must have shape [B, N]");
    }
    mask_c = point_mask->contiguous();
  }

  const DType out_dtype =
      (feat_c.dtype() == DType::Float64) ? DType::Float64 : DType::Float32;
  Tensor num = Tensor::zeros({B, H, M, D}, out_dtype, feat_c.device());
  Tensor den = Tensor::zeros({B, H, M, 1}, out_dtype, feat_c.device());

  const void* feat_ptr = feat_c.data_ptr();
  const void* logit_ptr = logits_c.data_ptr();
  const void* mask_ptr = mask_c.has_value() ? mask_c->data_ptr() : nullptr;
  const DType f_dt = feat_c.dtype();
  const DType l_dt = logits_c.dtype();
  const DType m_dt = mask_c.has_value() ? mask_c->dtype() : DType::Float32;
  void* num_ptr = num.data_ptr();
  void* den_ptr = den.data_ptr();

  const int64_t BH = B * H;
  if (f_dt == DType::Float32 && l_dt == DType::Float32 &&
      out_dtype == DType::Float32 &&
      (!mask_c.has_value() || m_dt == DType::Float32)) {
    const float* f_f32 = static_cast<const float*>(feat_ptr);
    const float* l_f32 = static_cast<const float*>(logit_ptr);
    const float* m_f32 = static_cast<const float*>(mask_ptr);
    float* num_f32 = static_cast<float*>(num_ptr);
    float* den_f32 = static_cast<float*>(den_ptr);
    const float inv_t = static_cast<float>(inv_temp);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_avx2 = physics_avx2_ok() && D >= 8;
#else
    const bool use_avx2 = false;
#endif
    parallel::internal::invoke_parallel(0, BH, 1, [&](int64_t begin, int64_t end) {
      std::vector<float> weights(static_cast<size_t>(M));
      for (int64_t bh = begin; bh < end; ++bh) {
        const int64_t b = bh / H;
        float* num_bh = num_f32 + bh * M * D;
        float* den_bh = den_f32 + bh * M;
        for (int64_t n = 0; n < N; ++n) {
          const float pm = m_f32 ? m_f32[b * N + n] : 1.0f;
          if (pm == 0.0f) continue;
          const float* l_row = l_f32 + (bh * N + n) * M;
          float peak = -std::numeric_limits<float>::infinity();
          for (int64_t m = 0; m < M; ++m) {
            const float v = l_row[m] * inv_t;
            if (v > peak) peak = v;
          }
          float sum_exp = 0.0f;
          for (int64_t m = 0; m < M; ++m) {
            const float e = std::exp(l_row[m] * inv_t - peak);
            weights[static_cast<size_t>(m)] = e;
            sum_exp += e;
          }
          const float inv_sum = pm / std::max(sum_exp, 1e-20f);
          const float* f_row = f_f32 + (bh * N + n) * D;
          for (int64_t m = 0; m < M; ++m) {
            const float w = weights[static_cast<size_t>(m)] * inv_sum;
            den_bh[m] += w;
            float* num_row = num_bh + m * D;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (use_avx2) {
              physics_fmadd_row_f32_avx2(num_row, f_row, w, D);
              continue;
            }
#endif
            for (int64_t d = 0; d < D; ++d) {
              num_row[d] += w * f_row[d];
            }
          }
        }
      }
    });
    return std::make_tuple(num, den);
  }

  parallel::internal::invoke_parallel(0, BH, 1, [&](int64_t begin, int64_t end) {
    std::vector<double> weights(static_cast<size_t>(M));
    std::vector<double> acc_num(static_cast<size_t>(M * D));
    std::vector<double> acc_den(static_cast<size_t>(M));
    for (int64_t bh = begin; bh < end; ++bh) {
      std::fill(acc_num.begin(), acc_num.end(), 0.0);
      std::fill(acc_den.begin(), acc_den.end(), 0.0);
      const int64_t b = bh / H;
      for (int64_t n = 0; n < N; ++n) {
        const double pm = mask_ptr ? load_elem(mask_ptr, m_dt, b * N + n) : 1.0;
        if (pm == 0.0) {
          continue;
        }
        const int64_t l_base = (bh * N + n) * M;
        double peak = -std::numeric_limits<double>::infinity();
        for (int64_t m = 0; m < M; ++m) {
          const double v = load_elem(logit_ptr, l_dt, l_base + m) * inv_temp;
          if (v > peak) peak = v;
        }
        double sum_exp = 0.0;
        for (int64_t m = 0; m < M; ++m) {
          const double e = std::exp(load_elem(logit_ptr, l_dt, l_base + m) * inv_temp - peak);
          weights[static_cast<size_t>(m)] = e;
          sum_exp += e;
        }
        const double inv_sum = pm / std::max(sum_exp, 1e-20);
        const int64_t f_base = (bh * N + n) * D;
        for (int64_t m = 0; m < M; ++m) {
          const double w = weights[static_cast<size_t>(m)] * inv_sum;
          acc_den[static_cast<size_t>(m)] += w;
          double* num_row = acc_num.data() + m * D;
          for (int64_t d = 0; d < D; ++d) {
            num_row[d] += w * load_elem(feat_ptr, f_dt, f_base + d);
          }
        }
      }
      const int64_t out_n_base = bh * M * D;
      const int64_t out_d_base = bh * M;
      for (int64_t m = 0; m < M; ++m) {
        store_elem(den_ptr, out_dtype, out_d_base + m, acc_den[static_cast<size_t>(m)]);
        for (int64_t d = 0; d < D; ++d) {
          store_elem(num_ptr, out_dtype, out_n_base + m * D + d,
                     acc_num[static_cast<size_t>(m * D + d)]);
        }
      }
    }
  });

  return std::make_tuple(num, den);
}

std::tuple<Tensor, Tensor> physics_slice_aggregate_backward_cpu(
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

  Tensor gn_c = grad_num.contiguous();
  Tensor gd_c = grad_den.contiguous();
  Tensor feat_c = features.contiguous();
  Tensor logits_c = slice_logits.contiguous();
  std::optional<Tensor> mask_c;
  if (point_mask.has_value()) {
    mask_c = point_mask->contiguous();
  }

  Tensor g_feat = Tensor::zeros({B, H, N, D}, feat_c.dtype(), feat_c.device());
  Tensor g_logits = Tensor::zeros({B, H, N, M}, logits_c.dtype(), logits_c.device());

  const void* gn_ptr = gn_c.data_ptr();
  const void* gd_ptr = gd_c.data_ptr();
  const void* f_ptr = feat_c.data_ptr();
  const void* l_ptr = logits_c.data_ptr();
  const void* m_ptr = mask_c.has_value() ? mask_c->data_ptr() : nullptr;
  void* gf_ptr = g_feat.data_ptr();
  void* gl_ptr = g_logits.data_ptr();

  const DType gn_dt = gn_c.dtype();
  const DType gd_dt = gd_c.dtype();
  const DType f_dt = feat_c.dtype();
  const DType l_dt = logits_c.dtype();
  const DType m_dt = mask_c.has_value() ? mask_c->dtype() : DType::Float32;

  const int64_t BH = B * H;
  if (gn_dt == DType::Float32 && gd_dt == DType::Float32 &&
      f_dt == DType::Float32 && l_dt == DType::Float32 &&
      (!mask_c.has_value() || m_dt == DType::Float32)) {
    const float* gn_f32 = static_cast<const float*>(gn_ptr);
    const float* gd_f32 = static_cast<const float*>(gd_ptr);
    const float* f_f32 = static_cast<const float*>(f_ptr);
    const float* l_f32 = static_cast<const float*>(l_ptr);
    const float* m_f32 = static_cast<const float*>(m_ptr);
    float* gf_f32 = static_cast<float*>(gf_ptr);
    float* gl_f32 = static_cast<float*>(gl_ptr);
    const float inv_t = static_cast<float>(inv_temp);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_avx2 = physics_avx2_ok() && D >= 8;
#else
    const bool use_avx2 = false;
#endif
    parallel::internal::invoke_parallel(0, BH, 1, [&](int64_t begin, int64_t end) {
      std::vector<float> probs(static_cast<size_t>(M));
      std::vector<float> gp(static_cast<size_t>(M));
      for (int64_t bh = begin; bh < end; ++bh) {
        const int64_t b = bh / H;
        const float* gn_bh = gn_f32 + bh * M * D;
        const float* gd_bh = gd_f32 + bh * M;
        for (int64_t n = 0; n < N; ++n) {
          const float pm = m_f32 ? m_f32[b * N + n] : 1.0f;
          if (pm == 0.0f) continue;
          const float* l_row = l_f32 + (bh * N + n) * M;
          const float* f_row = f_f32 + (bh * N + n) * D;
          float* gf_row = gf_f32 + (bh * N + n) * D;
          float* gl_row = gl_f32 + (bh * N + n) * M;

          float peak = -std::numeric_limits<float>::infinity();
          for (int64_t m = 0; m < M; ++m) {
            const float v = l_row[m] * inv_t;
            if (v > peak) peak = v;
          }
          float sum_exp = 0.0f;
          for (int64_t m = 0; m < M; ++m) {
            const float e = std::exp(l_row[m] * inv_t - peak);
            probs[static_cast<size_t>(m)] = e;
            sum_exp += e;
          }
          const float inv_sum = 1.0f / std::max(sum_exp, 1e-20f);
          for (int64_t m = 0; m < M; ++m) {
            probs[static_cast<size_t>(m)] *= inv_sum;
          }

          float dot_gp = 0.0f;
          for (int64_t m = 0; m < M; ++m) {
            const float p = probs[static_cast<size_t>(m)];
            const float wm = p * pm;
            const float* gn_row = gn_bh + m * D;
            float dot = 0.0f;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (use_avx2) {
              dot = physics_bwd_row_f32_avx2(gf_row, f_row, gn_row, wm, D);
            } else
#endif
            {
              for (int64_t d = 0; d < D; ++d) {
                const float g = gn_row[d];
                gf_row[d] += wm * g;
                dot += f_row[d] * g;
              }
            }
            const float g_pm = (gd_bh[m] + dot) * pm;
            gp[static_cast<size_t>(m)] = g_pm;
            dot_gp += p * g_pm;
          }
          for (int64_t m = 0; m < M; ++m) {
            gl_row[m] =
                probs[static_cast<size_t>(m)] *
                (gp[static_cast<size_t>(m)] - dot_gp) * inv_t;
          }
        }
      }
    });
    return std::make_tuple(g_feat, g_logits);
  }

  parallel::internal::invoke_parallel(0, BH, 1, [&](int64_t begin, int64_t end) {
    std::vector<double> probs(static_cast<size_t>(M));
    std::vector<double> gp(static_cast<size_t>(M));
    std::vector<double> f_row(static_cast<size_t>(D));
    for (int64_t bh = begin; bh < end; ++bh) {
      const int64_t b = bh / H;
      const int64_t gn_base = bh * M * D;
      const int64_t gd_base = bh * M;
      for (int64_t n = 0; n < N; ++n) {
        const double pm = m_ptr ? load_elem(m_ptr, m_dt, b * N + n) : 1.0;
        if (pm == 0.0) {
          continue;
        }
        const int64_t l_base = (bh * N + n) * M;
        const int64_t f_base = (bh * N + n) * D;
        double peak = -std::numeric_limits<double>::infinity();
        for (int64_t m = 0; m < M; ++m) {
          const double v = load_elem(l_ptr, l_dt, l_base + m) * inv_temp;
          if (v > peak) peak = v;
        }
        double sum_exp = 0.0;
        for (int64_t m = 0; m < M; ++m) {
          const double e = std::exp(load_elem(l_ptr, l_dt, l_base + m) * inv_temp - peak);
          probs[static_cast<size_t>(m)] = e;
          sum_exp += e;
        }
        const double inv_sum = 1.0 / std::max(sum_exp, 1e-20);
        for (int64_t m = 0; m < M; ++m) {
          probs[static_cast<size_t>(m)] *= inv_sum;
        }
        for (int64_t d = 0; d < D; ++d) {
          f_row[static_cast<size_t>(d)] = load_elem(f_ptr, f_dt, f_base + d);
        }

        for (int64_t d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int64_t m = 0; m < M; ++m) {
            acc += (probs[static_cast<size_t>(m)] * pm) *
                   load_elem(gn_ptr, gn_dt, gn_base + m * D + d);
          }
          store_elem(gf_ptr, f_dt, f_base + d, acc);
        }

        double dot_gp = 0.0;
        for (int64_t m = 0; m < M; ++m) {
          double dot = load_elem(gd_ptr, gd_dt, gd_base + m);
          for (int64_t d = 0; d < D; ++d) {
            dot += f_row[static_cast<size_t>(d)] *
                   load_elem(gn_ptr, gn_dt, gn_base + m * D + d);
          }
          const double g_pm = dot * pm;
          gp[static_cast<size_t>(m)] = g_pm;
          dot_gp += probs[static_cast<size_t>(m)] * g_pm;
        }

        for (int64_t m = 0; m < M; ++m) {
          const double gl =
              probs[static_cast<size_t>(m)] * (gp[static_cast<size_t>(m)] - dot_gp) * inv_temp;
          store_elem(gl_ptr, l_dt, l_base + m, gl);
        }
      }
    }
  });

  return std::make_tuple(g_feat, g_logits);
}

std::tuple<Tensor, Tensor> knn_search_cpu(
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

  Tensor q_c = query.contiguous();
  Tensor s_c = support.contiguous();
  Tensor dists = Tensor::empty({B, N, k}, q_c.dtype(), q_c.device());
  Tensor indices = Tensor::empty({B, N, k}, DType::Int64, q_c.device());

  const void* q_ptr = q_c.data_ptr();
  const void* s_ptr = s_c.data_ptr();
  void* d_ptr = dists.data_ptr();
  auto* i_ptr = static_cast<int64_t*>(indices.data_ptr());
  const DType q_dt = q_c.dtype();
  const DType s_dt = s_c.dtype();

  const int64_t BN = B * N;
  parallel::internal::invoke_parallel(0, BN, 64, [&](int64_t begin, int64_t end) {
    std::vector<double> best_d(static_cast<size_t>(k));
    std::vector<int64_t> best_i(static_cast<size_t>(k));
    std::vector<double> q_row(static_cast<size_t>(D));
    for (int64_t bn = begin; bn < end; ++bn) {
      const int64_t b = bn / N;
      const int64_t n = bn % N;
      const int64_t q_base = (b * N + n) * D;
      for (int64_t d = 0; d < D; ++d) {
        q_row[static_cast<size_t>(d)] = load_elem(q_ptr, q_dt, q_base + d);
      }
      std::fill(best_d.begin(), best_d.end(), std::numeric_limits<double>::infinity());
      std::fill(best_i.begin(), best_i.end(), int64_t(-1));

      const int64_t s_batch = b * M * D;
      for (int64_t m = 0; m < M; ++m) {
        double dist2 = 0.0;
        const int64_t s_base = s_batch + m * D;
        for (int64_t d = 0; d < D; ++d) {
          const double diff = q_row[static_cast<size_t>(d)] - load_elem(s_ptr, s_dt, s_base + d);
          dist2 += diff * diff;
        }
        if (dist2 < best_d[static_cast<size_t>(k - 1)]) {
          int64_t pos = k - 1;
          while (pos > 0 && dist2 < best_d[static_cast<size_t>(pos - 1)]) {
            best_d[static_cast<size_t>(pos)] = best_d[static_cast<size_t>(pos - 1)];
            best_i[static_cast<size_t>(pos)] = best_i[static_cast<size_t>(pos - 1)];
            --pos;
          }
          best_d[static_cast<size_t>(pos)] = dist2;
          best_i[static_cast<size_t>(pos)] = m;
        }
      }

      const int64_t out_base = bn * k;
      for (int64_t j = 0; j < k; ++j) {
        const double dval = return_squared ? best_d[static_cast<size_t>(j)]
                                           : std::sqrt(std::max(0.0, best_d[static_cast<size_t>(j)]));
        store_elem(d_ptr, q_dt, out_base + j, dval);
        i_ptr[out_base + j] = best_i[static_cast<size_t>(j)];
      }
    }
  });

  return std::make_tuple(dists, indices);
}

std::tuple<Tensor, Tensor, Tensor> fused_ce_fwd_cpu(
    const Tensor& logits,
    const Tensor& target,
    int64_t ignore_index) {
  if (logits.dim() != 2 || target.dim() != 1 || logits.size(0) != target.size(0)) {
    TP_THROW(RuntimeError, "_fused_ce_fwd: expected 2-D logits [R,V] and 1-D target [R]");
  }
  const int64_t R = logits.size(0);
  const int64_t V = logits.size(1);
  Tensor l_c = logits.contiguous();
  Tensor t_c = target.contiguous();

  Tensor tok_loss = Tensor::zeros({R}, DType::Float32, l_c.device());
  Tensor maxes = Tensor::zeros({R}, DType::Float32, l_c.device());
  Tensor sums = Tensor::ones({R}, DType::Float32, l_c.device());

  const void* l_ptr = l_c.data_ptr();
  const void* t_ptr = t_c.data_ptr();
  auto* loss_ptr = static_cast<float*>(tok_loss.data_ptr());
  auto* max_ptr = static_cast<float*>(maxes.data_ptr());
  auto* sum_ptr = static_cast<float*>(sums.data_ptr());
  const DType l_dt = l_c.dtype();
  const DType t_dt = t_c.dtype();

  parallel::internal::invoke_parallel(0, R, 16, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t tgt = load_index(t_ptr, t_dt, r);
      if (tgt == ignore_index) {
        max_ptr[r] = 0.0f;
        sum_ptr[r] = 1.0f;
        loss_ptr[r] = 0.0f;
        continue;
      }
      const int64_t base = r * V;
      double peak = -std::numeric_limits<double>::infinity();
      for (int64_t v = 0; v < V; ++v) {
        const double x = load_elem(l_ptr, l_dt, base + v);
        if (x > peak) peak = x;
      }
      double total = 0.0;
      for (int64_t v = 0; v < V; ++v) {
        total += std::exp(load_elem(l_ptr, l_dt, base + v) - peak);
      }
      const int64_t safe_t = std::max<int64_t>(0, std::min<int64_t>(V - 1, tgt));
      const double t_val = load_elem(l_ptr, l_dt, base + safe_t);
      max_ptr[r] = static_cast<float>(peak);
      sum_ptr[r] = static_cast<float>(total);
      loss_ptr[r] = static_cast<float>(std::log(total) + peak - t_val);
    }
  });

  return std::make_tuple(tok_loss, maxes, sums);
}

Tensor fused_ce_bwd_inplace_cpu(
    const Tensor& logits,
    const Tensor& target,
    const Tensor& maxes,
    const Tensor& sums,
    const Tensor& grad_out,
    int64_t ignore_index) {
  if (!logits.is_contiguous()) {
    TP_THROW(RuntimeError, "_fused_ce_bwd_inplace: logits must be contiguous");
  }
  const int64_t R = logits.size(0);
  const int64_t V = logits.size(1);
  Tensor t_c = target.contiguous();
  Tensor m_c = maxes.contiguous();
  Tensor s_c = sums.contiguous();
  Tensor g_c = grad_out.contiguous();
  const bool scalar_grad = (g_c.dim() == 0);

  void* l_ptr = logits.data_ptr();
  const void* t_ptr = t_c.data_ptr();
  const auto* max_ptr = static_cast<const float*>(m_c.data_ptr());
  const auto* sum_ptr = static_cast<const float*>(s_c.data_ptr());
  const DType l_dt = logits.dtype();
  const DType t_dt = t_c.dtype();
  const DType g_dt = g_c.dtype();
  const void* g_ptr = g_c.data_ptr();

  parallel::internal::invoke_parallel(0, R, 16, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t tgt = load_index(t_ptr, t_dt, r);
      const bool keep = (tgt != ignore_index);
      const double g = load_elem(g_ptr, g_dt, scalar_grad ? 0 : r);
      const double scale = keep ? g : 0.0;
      const double peak = static_cast<double>(max_ptr[r]);
      const double inv = 1.0 / static_cast<double>(sum_ptr[r]);
      const int64_t base = r * V;
      for (int64_t v = 0; v < V; ++v) {
        const double x = load_elem(l_ptr, l_dt, base + v);
        double d = std::exp(x - peak) * inv * scale;
        if (v == tgt) {
          d -= scale;
        }
        store_elem(l_ptr, l_dt, base + v, d);
      }
    }
  });

  return logits;
}

TENSORPLAY_LIBRARY_IMPL(CPU, PhysicsKernels) {
  m.impl("_physics_slice_aggregate", physics_slice_aggregate_cpu);
  m.impl("_physics_slice_aggregate_backward", physics_slice_aggregate_backward_cpu);
  m.impl("_knn_search", knn_search_cpu);
  m.impl("_fused_ce_fwd", fused_ce_fwd_cpu);
  m.impl("_fused_ce_bwd_inplace", fused_ce_bwd_inplace_cpu);
}

}  // namespace cpu
}  // namespace tensorplay
