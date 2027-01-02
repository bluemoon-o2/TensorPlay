#include "QuantNative.h"
#include "Allocator.h"
#include "Dispatcher.h"
#include "MemoryFormat.h"
#include "Parallel.h"
#include "Quantizer.h"
#include "cpu/QuantizedElementwiseKernels.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay::cpu {
namespace {

inline Tensor alloc_channels_last_qtensor_cpu(
        const std::vector<int64_t>& shape, int64_t numel, DType dtype,
        double scale, int64_t zp) {
    auto grid = make_per_tensor_affine_quantizer(scale, zp, dtype);
    const size_t nbytes = static_cast<size_t>(numel) * elementSize(dtype);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto strides = get_channels_last_strides(shape);
    auto impl = make_intrusive<TensorImpl>(
        std::move(storage), shape, std::move(strides), dtype, 0);
    impl->set_quantizer(std::move(grid));
    return Tensor(std::move(impl));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool qbn_has_avx512() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0 &&
                           __builtin_cpu_supports("avx512bw") != 0 &&
                           __builtin_cpu_supports("avx512vl") != 0;
    return ok;
}
inline bool qbn_has_avx2_fma() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0 &&
                           __builtin_cpu_supports("fma") != 0;
    return ok;
}

__attribute__((target("sse2"), always_inline))
inline void transpose_16x16_u8_sse2(__m128i r[16]) {
    // 4-stage butterfly: 8-bit -> 16-bit -> 32-bit -> 64-bit
    __m128i t[16];
    for (int i = 0; i < 8; ++i) {
        t[2 * i]     = _mm_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
        r[4 * i + 0] = _mm_unpacklo_epi16(t[4 * i + 0], t[4 * i + 2]);
        r[4 * i + 1] = _mm_unpackhi_epi16(t[4 * i + 0], t[4 * i + 2]);
        r[4 * i + 2] = _mm_unpacklo_epi16(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm_unpackhi_epi16(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int i = 0; i < 2; ++i) {
        t[8 * i + 0] = _mm_unpacklo_epi32(r[8 * i + 0], r[8 * i + 4]);
        t[8 * i + 1] = _mm_unpackhi_epi32(r[8 * i + 0], r[8 * i + 4]);
        t[8 * i + 2] = _mm_unpacklo_epi32(r[8 * i + 1], r[8 * i + 5]);
        t[8 * i + 3] = _mm_unpackhi_epi32(r[8 * i + 1], r[8 * i + 5]);
        t[8 * i + 4] = _mm_unpacklo_epi32(r[8 * i + 2], r[8 * i + 6]);
        t[8 * i + 5] = _mm_unpackhi_epi32(r[8 * i + 2], r[8 * i + 6]);
        t[8 * i + 6] = _mm_unpacklo_epi32(r[8 * i + 3], r[8 * i + 7]);
        t[8 * i + 7] = _mm_unpackhi_epi32(r[8 * i + 3], r[8 * i + 7]);
    }
    for (int i = 0; i < 8; ++i) {
        r[2 * i]     = _mm_unpacklo_epi64(t[i], t[i + 8]);
        r[2 * i + 1] = _mm_unpackhi_epi64(t[i], t[i + 8]);
    }
}

template <bool IsU8>
__attribute__((target("avx512f,avx512bw,avx512vl"), noinline))
void qbn_nchw_to_nhwc_avx512(
        const std::conditional_t<IsU8, uint8_t, int8_t>* __restrict src,
        std::conditional_t<IsU8, uint8_t, int8_t>* __restrict dst,
        int64_t n_begin, int64_t n_end, int64_t C, int64_t HW,
        const float* __restrict alpha, const float* __restrict beta,
        int32_t xz, int32_t yz, bool relu) {
    using T = std::conditional_t<IsU8, uint8_t, int8_t>;
    constexpr int32_t qmin = IsU8 ? 0 : -128;
    constexpr int32_t qmax = IsU8 ? 255 : 127;
    const __m512i vxz = _mm512_set1_epi32(xz);
    const __m512i vyz = _mm512_set1_epi32(yz);
    const __m512 vlo = _mm512_set1_ps(static_cast<float>(qmin - yz));
    const __m512 vhi = _mm512_set1_ps(static_cast<float>(qmax - yz));
    const __m512 vzero = _mm512_setzero_ps();
    const int64_t img_elems = C * HW;

    for (int64_t n = n_begin; n < n_end; ++n) {
        const T* nsrc = src + n * img_elems;
        T* ndst = dst + n * img_elems;
        int64_t cb = 0;
        for (; cb + 16 <= C; cb += 16) {
            int64_t s = 0;
            for (; s + 16 <= HW; s += 16) {
                __m128i tile[16];
                for (int k = 0; k < 16; ++k) {
                    const int64_t c = cb + k;
                    const __m128i raw = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(nsrc + c * HW + s));
                    __m512i q = IsU8 ? _mm512_cvtepu8_epi32(raw) : _mm512_cvtepi8_epi32(raw);
                    if (xz != 0) q = _mm512_sub_epi32(q, vxz);
                    __m512 v = _mm512_fmadd_ps(_mm512_set1_ps(alpha[c]),
                                               _mm512_cvtepi32_ps(q),
                                               _mm512_set1_ps(beta[c]));
                    if (relu) v = _mm512_max_ps(v, vzero);
                    v = _mm512_min_ps(_mm512_max_ps(v, vlo), vhi);
                    __m512i qi = _mm512_cvtps_epi32(v);
                    if (yz != 0) qi = _mm512_add_epi32(qi, vyz);
                    tile[k] = _mm512_cvtepi32_epi8(qi);
                }
                transpose_16x16_u8_sse2(tile);
                for (int r = 0; r < 16; ++r) {
                    _mm_storeu_si128(
                        reinterpret_cast<__m128i*>(ndst + (s + r) * C + cb), tile[r]);
                }
            }
            for (; s < HW; ++s) {
                for (int k = 0; k < 16; ++k) {
                    const int64_t c = cb + k;
                    float val = alpha[c] * static_cast<float>(static_cast<int32_t>(nsrc[c * HW + s]) - xz) + beta[c];
                    if (relu) val = std::fmax(val, 0.f);
                    ndst[s * C + c] = quant::encode<T>(val, 1.f, yz);
                }
            }
        }
        for (; cb < C; ++cb) {
            const float a = alpha[cb], b = beta[cb];
            const T* csrc = nsrc + cb * HW;
            for (int64_t s = 0; s < HW; ++s) {
                float val = a * static_cast<float>(static_cast<int32_t>(csrc[s]) - xz) + b;
                if (relu) val = std::fmax(val, 0.f);
                ndst[s * C + cb] = quant::encode<T>(val, 1.f, yz);
            }
        }
    }
}

template <bool IsU8>
__attribute__((target("avx2,fma"), noinline))
void qbn_nchw_to_nhwc_avx2(
        const std::conditional_t<IsU8, uint8_t, int8_t>* __restrict src,
        std::conditional_t<IsU8, uint8_t, int8_t>* __restrict dst,
        int64_t n_begin, int64_t n_end, int64_t C, int64_t HW,
        const float* __restrict alpha, const float* __restrict beta,
        int32_t xz, int32_t yz, bool relu) {
    using T = std::conditional_t<IsU8, uint8_t, int8_t>;
    constexpr int32_t qmin = IsU8 ? 0 : -128;
    constexpr int32_t qmax = IsU8 ? 255 : 127;
    const __m256i vxz = _mm256_set1_epi32(xz);
    const __m256i vyz = _mm256_set1_epi32(yz);
    const __m256 vlo = _mm256_set1_ps(static_cast<float>(qmin - yz));
    const __m256 vhi = _mm256_set1_ps(static_cast<float>(qmax - yz));
    const __m256 vzero = _mm256_setzero_ps();
    const int64_t img_elems = C * HW;

    for (int64_t n = n_begin; n < n_end; ++n) {
        const T* nsrc = src + n * img_elems;
        T* ndst = dst + n * img_elems;
        int64_t cb = 0;
        for (; cb + 16 <= C; cb += 16) {
            int64_t s = 0;
            for (; s + 16 <= HW; s += 16) {
                __m128i tile[16];
                for (int k = 0; k < 16; ++k) {
                    const int64_t c = cb + k;
                    const __m256 va = _mm256_set1_ps(alpha[c]);
                    const __m256 vb = _mm256_set1_ps(beta[c]);
                    const __m128i raw = _mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(nsrc + c * HW + s));
                    __m256i q0 = IsU8 ? _mm256_cvtepu8_epi32(raw) : _mm256_cvtepi8_epi32(raw);
                    __m256i q1 = IsU8 ? _mm256_cvtepu8_epi32(_mm_srli_si128(raw, 8))
                                      : _mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8));
                    if (xz != 0) { q0 = _mm256_sub_epi32(q0, vxz); q1 = _mm256_sub_epi32(q1, vxz); }
                    __m256 v0 = _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(q0), vb);
                    __m256 v1 = _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(q1), vb);
                    if (relu) { v0 = _mm256_max_ps(v0, vzero); v1 = _mm256_max_ps(v1, vzero); }
                    v0 = _mm256_min_ps(_mm256_max_ps(v0, vlo), vhi);
                    v1 = _mm256_min_ps(_mm256_max_ps(v1, vlo), vhi);
                    __m256i i0 = _mm256_cvtps_epi32(v0), i1 = _mm256_cvtps_epi32(v1);
                    if (yz != 0) { i0 = _mm256_add_epi32(i0, vyz); i1 = _mm256_add_epi32(i1, vyz); }
                    __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                    __m128i lo16 = _mm256_castsi256_si128(p16);
                    __m128i hi16 = _mm256_extracti128_si256(p16, 1);
                    tile[k] = IsU8 ? _mm_packus_epi16(lo16, hi16) : _mm_packs_epi16(lo16, hi16);
                }
                transpose_16x16_u8_sse2(tile);
                for (int r = 0; r < 16; ++r) {
                    _mm_storeu_si128(
                        reinterpret_cast<__m128i*>(ndst + (s + r) * C + cb), tile[r]);
                }
            }
            for (; s < HW; ++s) {
                for (int k = 0; k < 16; ++k) {
                    const int64_t c = cb + k;
                    float val = alpha[c] * static_cast<float>(static_cast<int32_t>(nsrc[c * HW + s]) - xz) + beta[c];
                    if (relu) val = std::fmax(val, 0.f);
                    ndst[s * C + c] = quant::encode<T>(val, 1.f, yz);
                }
            }
        }
        for (; cb < C; ++cb) {
            const float a = alpha[cb], b = beta[cb];
            const T* csrc = nsrc + cb * HW;
            for (int64_t s = 0; s < HW; ++s) {
                float val = a * static_cast<float>(static_cast<int32_t>(csrc[s]) - xz) + b;
                if (relu) val = std::fmax(val, 0.f);
                ndst[s * C + cb] = quant::encode<T>(val, 1.f, yz);
            }
        }
    }
}
#endif

bool try_fast_quantized_batch_norm_cpu(
        const Tensor& input, const std::optional<Tensor>& weight_opt,
        const std::optional<Tensor>& bias_opt, const Tensor& mean,
        const Tensor& var, double eps, double output_scale,
        int64_t output_zero_point, bool relu, Tensor& result) {
    if (!quantized::is_quantized(input) || input.device().type() != DeviceType::CPU ||
        !weight_opt || !bias_opt || input.numel() == 0 ||
        (input.dtype() != DType::QInt8 && input.dtype() != DType::QUInt8) ||
        input.dim() != 4 || std::fegetround() != FE_TONEAREST) {
        return false;
    }
    if (!input.impl()->quantizer() ||
        !(output_scale > 0.0) || !std::isfinite(output_scale)) {
        return false;
    }
    const int64_t qmin = (input.dtype() == DType::QUInt8) ? 0 : -128;
    const int64_t qmax = (input.dtype() == DType::QUInt8) ? 255 : 127;
    if (output_zero_point < qmin || output_zero_point > qmax) return false;
    const int64_t N = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    const int64_t HW = H * W;
    for (const Tensor* p : {&*weight_opt, &*bias_opt, &mean, &var}) {
        if (p->device().type() != DeviceType::CPU || p->dtype() != DType::Float32 ||
            p->numel() != C) {
            return false;
        }
    }
    const double xs = quantized::q_scale(input);
    const int64_t xz = quantized::q_zero_point(input);
    if (xz < -1000000 || xz > 1000000 || output_zero_point < -1000000 || output_zero_point > 1000000) {
        return false;
    }
    const bool is_cl = input.is_contiguous(MemoryFormat::ChannelsLast);
    const bool is_nchw = !is_cl && input.is_contiguous();
    if (!is_cl && !is_nchw) return false;
#if !defined(__x86_64__) || !(defined(__GNUC__) || defined(__clang__))
    if (is_nchw) return false;
#else
    if (is_nchw && !qbn_has_avx512() && !qbn_has_avx2_fma()) return false;
#endif

    Tensor w_buf, b_buf, m_buf, v_buf;
    const Tensor& wt = weight_opt->is_contiguous() ? *weight_opt : (w_buf = weight_opt->contiguous());
    const Tensor& bt = bias_opt->is_contiguous() ? *bias_opt : (b_buf = bias_opt->contiguous());
    const Tensor& mt = mean.is_contiguous() ? mean : (m_buf = mean.contiguous());
    const Tensor& vt = var.is_contiguous() ? var : (v_buf = var.contiguous());

    float alpha_stack[1024], beta_stack[1024];
    std::vector<float> alpha_heap, beta_heap;
    float* ap = alpha_stack;
    float* bp = beta_stack;
    if (C > 1024) {
        alpha_heap.resize(static_cast<size_t>(C));
        beta_heap.resize(static_cast<size_t>(C));
        ap = alpha_heap.data();
        bp = beta_heap.data();
    }
    const float* wp = wt.data_ptr<float>();
    const float* biasp = bt.data_ptr<float>();
    const float* mp = mt.data_ptr<float>();
    const float* vp = vt.data_ptr<float>();
    const float eps_f = static_cast<float>(eps);
    const double s_ratio = xs / output_scale;
    for (int64_t c = 0; c < C; ++c) {
        const float inv = static_cast<float>(1.0 / std::sqrt(vp[c] + eps_f));
        ap[c] = static_cast<float>(static_cast<double>(inv) * wp[c] * s_ratio);
        bp[c] = static_cast<float>((biasp[c] - mp[c] * inv * wp[c]) / output_scale);
    }

    const std::vector<int64_t> shape = {N, C, H, W};
    result = alloc_channels_last_qtensor_cpu(shape, input.numel(), input.dtype(),
                                             output_scale, output_zero_point);
    if (is_cl) {
        const int64_t rows = N * HW;
        const int64_t row_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(C, 1));
        if (input.dtype() == DType::QUInt8) {
            const uint8_t* src = input.data_ptr<uint8_t>();
            uint8_t* dst = result.data_ptr<uint8_t>();
            parallel::parallel_for(0, rows, row_grain, [&](int64_t first, int64_t last) {
                quantized_batch_norm_stub(DeviceType::CPU, src + first * C, dst + first * C,
                    C, DType::QUInt8, ap, bp, xz, output_zero_point, relu, last - first);
            });
        } else {
            const int8_t* src = input.data_ptr<int8_t>();
            int8_t* dst = result.data_ptr<int8_t>();
            parallel::parallel_for(0, rows, row_grain, [&](int64_t first, int64_t last) {
                quantized_batch_norm_stub(DeviceType::CPU, src + first * C, dst + first * C,
                    C, DType::QInt8, ap, bp, xz, output_zero_point, relu, last - first);
            });
        }
        return true;
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const int64_t img_elems = C * HW;
    const int64_t n_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(img_elems, 1));
    const bool use512 = qbn_has_avx512();
    const int32_t xz32 = static_cast<int32_t>(xz);
    const int32_t yz32 = static_cast<int32_t>(output_zero_point);
    if (input.dtype() == DType::QUInt8) {
        const uint8_t* src = input.data_ptr<uint8_t>();
        uint8_t* dst = result.data_ptr<uint8_t>();
        auto run = [&](int64_t nb, int64_t ne) {
            if (use512) qbn_nchw_to_nhwc_avx512<true>(src, dst, nb, ne, C, HW, ap, bp, xz32, yz32, relu);
            else qbn_nchw_to_nhwc_avx2<true>(src, dst, nb, ne, C, HW, ap, bp, xz32, yz32, relu);
        };
        if (input.numel() <= 32768 || N <= 1) run(0, N);
        else parallel::parallel_for(0, N, n_grain, run);
    } else {
        const int8_t* src = input.data_ptr<int8_t>();
        int8_t* dst = result.data_ptr<int8_t>();
        auto run = [&](int64_t nb, int64_t ne) {
            if (use512) qbn_nchw_to_nhwc_avx512<false>(src, dst, nb, ne, C, HW, ap, bp, xz32, yz32, relu);
            else qbn_nchw_to_nhwc_avx2<false>(src, dst, nb, ne, C, HW, ap, bp, xz32, yz32, relu);
        };
        if (input.numel() <= 32768 || N <= 1) run(0, N);
        else parallel::parallel_for(0, N, n_grain, run);
    }
    return true;
#else
    return false;
#endif
}

} // namespace

Tensor quantized_batch_norm_cpu(
    const Tensor& input, const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, const Tensor& mean,
    const Tensor& var, double eps, double output_scale,
    int64_t output_zero_point) {
    Tensor fast_out;
    if (try_fast_quantized_batch_norm_cpu(
            input, weight_opt, bias_opt, mean, var, eps,
            output_scale, output_zero_point, false, fast_out)) {
        return fast_out;
    }
    return quant::batch_norm_cpu(input, weight_opt, bias_opt, mean, var,
        eps, output_scale, output_zero_point, false);
}

TENSORPLAY_LIBRARY_IMPL(CPU, QuantBatchNormKernels) {
    m.impl("quantized_batch_norm", quantized_batch_norm_cpu);
}

} // namespace tensorplay::cpu