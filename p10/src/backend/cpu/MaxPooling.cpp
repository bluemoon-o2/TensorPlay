// Optimized 1-D max pooling.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "Parallel.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay::cpu {

namespace ops = tensorplay::tpx::ops;

namespace {

int64_t div_rtn(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

int64_t pooling_output_shape(int64_t input, int64_t kernel, int64_t padding,
                             int64_t stride, int64_t dilation, bool ceil_mode) {
    if (stride == 0) TP_THROW(RuntimeError, "stride should not be zero");
    if (padding < 0) TP_THROW(RuntimeError, "padding must be non-negative");
    if (kernel <= 0) TP_THROW(RuntimeError, "kernel_size must be greater than zero");
    if (stride <= 0) TP_THROW(RuntimeError, "stride must be greater than zero");
    if (dilation <= 0) TP_THROW(RuntimeError, "dilation must be greater than zero");
    if (padding > ((kernel - 1) * dilation + 1) / 2) {
        TP_THROW(RuntimeError, "padding should be at most half of effective kernel size");
    }
    int64_t output = div_rtn(
        input + 2 * padding - dilation * (kernel - 1) - 1 +
            (ceil_mode ? stride - 1 : 0),
        stride) + 1;
    if (ceil_mode && (output - 1) * stride >= input + padding) --output;
    return output;
}

void check_max_pool1d_args(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (self.dim() != 2 && self.dim() != 3) {
        TP_THROW(RuntimeError, "max_pool1d() expected 2D or 3D input tensor");
    }
    if (kernel_size.size() != 1) {
        TP_THROW(RuntimeError, "max_pool1d() kernel_size must contain one int");
    }
    if (!stride.empty() && stride.size() != 1) {
        TP_THROW(RuntimeError, "max_pool1d() stride must contain one int");
    }
    if (padding.size() != 1 || dilation.size() != 1) {
        TP_THROW(RuntimeError,
                 "max_pool1d() padding and dilation must contain one int");
    }
    const int64_t step = stride.empty() ? kernel_size[0] : stride[0];
    if ((self.dim() == 2 && (self.size(0) == 0 || self.size(1) == 0)) ||
        (self.dim() == 3 && (self.size(1) == 0 || self.size(2) == 0))) {
        TP_THROW(RuntimeError, "max_pool1d(): input dimensions must be non-zero");
    }
    if (kernel_size[0] <= 0) {
        TP_THROW(RuntimeError, "max_pool1d() kernel_size must be greater than zero");
    }
    if (step <= 0) {
        TP_THROW(RuntimeError, "max_pool1d() stride must be greater than zero");
    }
    if (padding[0] < 0) {
        TP_THROW(RuntimeError, "max_pool1d() padding must be non-negative");
    }
    if (padding[0] > kernel_size[0] / 2) {
        TP_THROW(RuntimeError,
                 "max_pool1d() padding should be at most half of kernel size");
    }
    if (dilation[0] <= 0) {
        TP_THROW(RuntimeError, "max_pool1d() dilation must be greater than zero");
    }
    if (pooling_output_shape(self.size(-1), kernel_size[0], padding[0], step,
                             dilation[0], ceil_mode) <= 0) {
        TP_THROW(RuntimeError, "max_pool1d() Invalid computed output size");
    }
}

template <typename scalar_t>
struct max_pool_accum {
    using type = scalar_t;
};

template <>
struct max_pool_accum<tensorplay::Half> {
    using type = float;
};

template <>
struct max_pool_accum<tensorplay::BFloat16> {
    using type = float;
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool maxpool1d_has_avx512() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0;
    return ok;
}
inline bool maxpool1d_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0;
    return ok;
}

__attribute__((target("avx512f"), noinline))
void max_pool1d_f32_k2s2_avx512(
        float* output, const float* input,
        int64_t begin, int64_t end, int64_t iw, int64_t ow) {
    const __m512i idx_even = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_odd = _mm512_set_epi32(
        31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    for (int64_t plane = begin; plane < end; ++plane) {
        float* op = output + plane * ow;
        const float* ip = input + plane * iw;
        int64_t oj = 0;
        for (; oj + 16 <= ow; oj += 16) {
            const __m512 v0 = _mm512_loadu_ps(ip + 2 * oj);
            const __m512 v1 = _mm512_loadu_ps(ip + 2 * oj + 16);
            const __m512 a = _mm512_permutex2var_ps(v0, idx_even, v1);
            const __m512 b = _mm512_permutex2var_ps(v0, idx_odd, v1);
            const __mmask16 take_b =
                _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ) |
                _mm512_cmp_ps_mask(b, b, _CMP_UNORD_Q);
            _mm512_storeu_ps(op + oj, _mm512_mask_blend_ps(take_b, a, b));
        }
        for (; oj + 8 <= ow; oj += 8) {
            const __m256 v0 = _mm256_loadu_ps(ip + 2 * oj);
            const __m256 v1 = _mm256_loadu_ps(ip + 2 * oj + 8);
            const __m256 a = _mm256_shuffle_ps(v0, v1, 0x88);
            const __m256 b = _mm256_shuffle_ps(v0, v1, 0xDD);
            const __m256 take_b = _mm256_or_ps(
                _mm256_cmp_ps(a, b, _CMP_LT_OQ),
                _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
            const __m256 best = _mm256_blendv_ps(a, b, take_b);
            const __m256 ordered = _mm256_castsi256_ps(
                _mm256_permute4x64_epi64(_mm256_castps_si256(best), 0xD8));
            _mm256_storeu_ps(op + oj, ordered);
        }
        for (; oj < ow; ++oj) {
            const float a = ip[2 * oj], b = ip[2 * oj + 1];
            op[oj] = (std::isnan(b) || a < b) ? b : a;
        }
    }
}

__attribute__((target("avx2"), noinline))
void max_pool1d_f32_k2s2_avx2(
        float* output, const float* input,
        int64_t begin, int64_t end, int64_t iw, int64_t ow) {
    for (int64_t plane = begin; plane < end; ++plane) {
        float* op = output + plane * ow;
        const float* ip = input + plane * iw;
        int64_t oj = 0;
        for (; oj + 8 <= ow; oj += 8) {
            const __m256 v0 = _mm256_loadu_ps(ip + 2 * oj);
            const __m256 v1 = _mm256_loadu_ps(ip + 2 * oj + 8);
            const __m256 a = _mm256_shuffle_ps(v0, v1, 0x88);
            const __m256 b = _mm256_shuffle_ps(v0, v1, 0xDD);
            const __m256 take_b = _mm256_or_ps(
                _mm256_cmp_ps(a, b, _CMP_LT_OQ),
                _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
            const __m256 best = _mm256_blendv_ps(a, b, take_b);
            const __m256 ordered = _mm256_castsi256_ps(
                _mm256_permute4x64_epi64(_mm256_castps_si256(best), 0xD8));
            _mm256_storeu_ps(op + oj, ordered);
        }
        for (; oj < ow; ++oj) {
            const float a = ip[2 * oj], b = ip[2 * oj + 1];
            op[oj] = (std::isnan(b) || a < b) ? b : a;
        }
    }
}
#elif defined(__aarch64__)
inline void max_pool1d_f32_k2s2_neon(
        float* output, const float* input,
        int64_t begin, int64_t end, int64_t iw, int64_t ow) {
    for (int64_t plane = begin; plane < end; ++plane) {
        float* op = output + plane * ow;
        const float* ip = input + plane * iw;
        int64_t oj = 0;
        for (; oj + 8 <= ow; oj += 8) {
            const float32x4x2_t p0 = vld2q_f32(ip + 2 * oj);
            const float32x4x2_t p1 = vld2q_f32(ip + 2 * oj + 8);
            vst1q_f32(op + oj, vmaxq_f32(p0.val[0], p0.val[1]));
            vst1q_f32(op + oj + 4, vmaxq_f32(p1.val[0], p1.val[1]));
        }
        for (; oj + 4 <= ow; oj += 4) {
            const float32x4x2_t p0 = vld2q_f32(ip + 2 * oj);
            vst1q_f32(op + oj, vmaxq_f32(p0.val[0], p0.val[1]));
        }
        for (; oj < ow; ++oj) {
            const float a = ip[2 * oj], b = ip[2 * oj + 1];
            op[oj] = (std::isnan(b) || a < b) ? b : a;
        }
    }
}
#endif

template <typename scalar_t>
void max_pool1d_kernel(
    scalar_t* output, const scalar_t* input, int64_t nb, int64_t nc,
    int64_t iw, int64_t ow, int64_t kw, int64_t sj, int64_t pj, int64_t dj) {
    using acc_t = typename max_pool_accum<scalar_t>::type;
    const acc_t fill = -std::numeric_limits<acc_t>::infinity();
    const int64_t total_planes = nb * nc;
    const bool interior_only =
        (pj == 0) && (ow > 0) && ((ow - 1) * sj + (kw - 1) * dj < iw);

    auto run_range = [&](int64_t begin, int64_t end) {
        if (interior_only && kw == 2 && dj == 1) {
            if constexpr (std::is_same_v<scalar_t, float>) {
                if (sj == 2) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                    if (maxpool1d_has_avx512()) {
                        max_pool1d_f32_k2s2_avx512(output, input, begin, end, iw, ow);
                        return;
                    }
                    if (maxpool1d_has_avx2()) {
                        max_pool1d_f32_k2s2_avx2(output, input, begin, end, iw, ow);
                        return;
                    }
#elif defined(__aarch64__)
                    max_pool1d_f32_k2s2_neon(output, input, begin, end, iw, ow);
                    return;
#endif
                }
            }
            for (int64_t plane = begin; plane < end; ++plane) {
                scalar_t* op = output + plane * ow;
                const scalar_t* ip = input + plane * iw;
                int64_t ij = 0;
                for (int64_t oj = 0; oj < ow; ++oj, ij += sj) {
                    const acc_t a = static_cast<acc_t>(ip[ij]);
                    const acc_t b = static_cast<acc_t>(ip[ij + 1]);
                    const acc_t best =
                        (std::isnan(b) || a < b) ? b : a;
                    op[oj] = static_cast<scalar_t>(best);
                }
            }
            return;
        }
        if (interior_only) {
            for (int64_t plane = begin; plane < end; ++plane) {
                scalar_t* op = output + plane * ow;
                const scalar_t* ip = input + plane * iw;
                int64_t base = 0;
                for (int64_t oj = 0; oj < ow; ++oj, base += sj) {
                    acc_t best = static_cast<acc_t>(ip[base]);
                    for (int64_t kj = 1; kj < kw; ++kj) {
                        const acc_t v = static_cast<acc_t>(ip[base + kj * dj]);
                        if (std::isnan(v) || best < v) best = v;
                    }
                    op[oj] = static_cast<scalar_t>(best);
                }
            }
            return;
        }
        for (int64_t plane = begin; plane < end; ++plane) {
            scalar_t* op = output + plane * ow;
            const scalar_t* ip = input + plane * iw;
            std::fill_n(op, ow, static_cast<scalar_t>(fill));

            // position updates only the output interval it can reach.
            for (int64_t kj = 0; kj < kw; ++kj) {
                int64_t oj = std::max<int64_t>(0, (pj - kj * dj + sj - 1) / sj);
                int64_t oe = ow;
                const int64_t last = (ow - 1) * sj + kj * dj - pj;
                if (last >= iw) oe -= (last - (iw - 1) + sj - 1) / sj;
                int64_t ij = oj * sj + kj * dj - pj;
                for (; oj < oe; ++oj, ij += sj) {
                    const acc_t value = static_cast<acc_t>(ip[ij]);
                    const acc_t current = static_cast<acc_t>(op[oj]);
                    if (std::isnan(value) || current < value) {
                        op[oj] = static_cast<scalar_t>(value);
                    }
                }
            }
        }
    };

    const int64_t work_per_plane = std::max<int64_t>(ow * kw, 1);
    if (total_planes * work_per_plane <= 65536) {
        run_range(0, total_planes);
        return;
    }
    const int64_t plane_grain = std::max<int64_t>(1, 32768 / work_per_plane);
    tensorplay::parallel::parallel_for(0, total_planes, plane_grain, run_range);
}

Tensor max_pool1d_impl(const Tensor& self,
                       const std::vector<int64_t>& kernel_size,
                       const std::vector<int64_t>& stride,
                       const std::vector<int64_t>& padding,
                       const std::vector<int64_t>& dilation, bool ceil_mode) {
    const int64_t nb = self.dim() == 3 ? self.size(-3) : 1;
    const int64_t nc = self.size(-2);
    const int64_t iw = self.size(-1);
    const int64_t kw = kernel_size[0];
    const int64_t sj = stride.empty() ? kw : stride[0];
    const int64_t pj = padding[0];
    const int64_t dj = dilation[0];
    const int64_t ow = pooling_output_shape(iw, kw, pj, sj, dj, ceil_mode);
    if (ow <= 0) TP_THROW(RuntimeError, "max_pool1d() Invalid computed output size");

    const Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor output = Tensor::empty({nb, nc, ow}, self.dtype(), self.device());
    switch (self.dtype()) {
        case DType::Float32:
            max_pool1d_kernel(output.data_ptr<float>(), input.data_ptr<float>(),
                              nb, nc, iw, ow, kw, sj, pj, dj);
            break;
        case DType::Float64:
            max_pool1d_kernel(output.data_ptr<double>(), input.data_ptr<double>(),
                              nb, nc, iw, ow, kw, sj, pj, dj);
            break;
        case DType::Float16:
            max_pool1d_kernel(output.data_ptr<tensorplay::Half>(),
                              input.data_ptr<tensorplay::Half>(), nb, nc, iw, ow,
                              kw, sj, pj, dj);
            break;
        case DType::BFloat16:
            max_pool1d_kernel(output.data_ptr<tensorplay::BFloat16>(),
                              input.data_ptr<tensorplay::BFloat16>(), nb, nc, iw,
                              ow, kw, sj, pj, dj);
            break;
        default:
            return std::get<0>(ops::max_pool1d_with_indices(
                self, kernel_size, stride, padding, dilation, ceil_mode));
    }
    return self.dim() == 2 ? ops::squeeze(output, 0) : output;
}

} // namespace

Tensor max_pool1d_native_cpu(
    const Tensor& self, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    check_max_pool1d_args(self, kernel_size, stride, padding, dilation, ceil_mode);
    if (self.requires_grad() && tensorplay::GradMode::is_enabled()) {
        return std::get<0>(ops::max_pool1d_with_indices(
            self, kernel_size, stride, padding, dilation, ceil_mode));
    }
    return max_pool1d_impl(self, kernel_size, stride, padding, dilation,
                           ceil_mode);
}

TENSORPLAY_LIBRARY_IMPL(CPU, NativeMaxPooling) {
    m.impl("max_pool1d", max_pool1d_native_cpu);
}

} // namespace tensorplay::cpu
