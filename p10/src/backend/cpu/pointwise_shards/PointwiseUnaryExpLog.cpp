#include "backend/cpu/PointwiseKernelsCommon.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TP_EXP_CPU_X86_AVX2 1
#endif

namespace tensorplay {
namespace cpu {

#ifdef TP_EXP_CPU_X86_AVX2
namespace {

static bool exp_cpu_supports_avx2_fma() {
    static const bool supported =
        __builtin_cpu_supports("avx2") != 0 &&
        __builtin_cpu_supports("fma") != 0;
    return supported;
}

static inline __attribute__((always_inline, target("avx2,fma"))) __m256
exp_f32_avx2_vec(__m256 x, __m256 is_under, __m256 v_lo, __m256 v_log2e,
                 __m256 v_ln2_hi, __m256 v_ln2_lo, __m256 v_c6, __m256 v_c5,
                 __m256 v_c4, __m256 v_c3, __m256 v_c2, __m256 v_one,
                 __m256i v_127) {
    const __m256 xc = _mm256_max_ps(x, v_lo);
    const __m256 k = _mm256_round_ps(
        _mm256_mul_ps(xc, v_log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, v_ln2_hi, xc);
    r = _mm256_fnmadd_ps(k, v_ln2_lo, r);
    __m256 p = _mm256_fmadd_ps(v_c6, r, v_c5);
    p = _mm256_fmadd_ps(p, r, v_c4);
    p = _mm256_fmadd_ps(p, r, v_c3);
    p = _mm256_fmadd_ps(p, r, v_c2);
    p = _mm256_fmadd_ps(p, r, v_one);
    p = _mm256_fmadd_ps(p, r, v_one);
    const __m256i ki = _mm256_cvtps_epi32(k);
    const __m256 pow2k = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(ki, v_127), 23));
    return _mm256_andnot_ps(is_under, _mm256_mul_ps(p, pow2k));
}

// Inline AVX2+FMA float32 exp(x) using Cody-Waite range reduction and a
// degree-6 polynomial (~1 ULP accuracy over normal inputs).  Underflow and
// -inf lanes (<= -103.972f) zero out branchlessly in registers; rare overflow,
// subnormal, or NaN lanes fall back to exact std::exp.
static __attribute__((target("avx2,fma"), noinline)) void exp_f32_avx2_range(
    const float* src, float* dst, int64_t n) {
    const __m256 v_lo = _mm256_set1_ps(-87.33654f);
    const __m256 v_hi = _mm256_set1_ps(88.37626f);
    const __m256 v_under = _mm256_set1_ps(-103.972077f);
    const __m256 v_log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 v_ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
    const __m256 v_c6 = _mm256_set1_ps(0.00138888889f);
    const __m256 v_c5 = _mm256_set1_ps(0.00833333333f);
    const __m256 v_c4 = _mm256_set1_ps(0.0416666667f);
    const __m256 v_c3 = _mm256_set1_ps(0.166666667f);
    const __m256 v_c2 = _mm256_set1_ps(0.5f);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256i v_127 = _mm256_set1_epi32(127);

    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 x0 = _mm256_loadu_ps(src + i);
        const __m256 x1 = _mm256_loadu_ps(src + i + 8);
        const __m256 u0 = _mm256_cmp_ps(x0, v_under, _CMP_LE_OQ);
        const __m256 u1 = _mm256_cmp_ps(x1, v_under, _CMP_LE_OQ);
        const __m256 ok0 = _mm256_or_ps(
            u0, _mm256_and_ps(_mm256_cmp_ps(x0, v_lo, _CMP_GE_OQ),
                              _mm256_cmp_ps(x0, v_hi, _CMP_LE_OQ)));
        const __m256 ok1 = _mm256_or_ps(
            u1, _mm256_and_ps(_mm256_cmp_ps(x1, v_lo, _CMP_GE_OQ),
                              _mm256_cmp_ps(x1, v_hi, _CMP_LE_OQ)));
        if (_mm256_movemask_ps(_mm256_and_ps(ok0, ok1)) == 0xFF) {
            const __m256 y0 = exp_f32_avx2_vec(
                x0, u0, v_lo, v_log2e, v_ln2_hi, v_ln2_lo,
                v_c6, v_c5, v_c4, v_c3, v_c2, v_one, v_127);
            const __m256 y1 = exp_f32_avx2_vec(
                x1, u1, v_lo, v_log2e, v_ln2_hi, v_ln2_lo,
                v_c6, v_c5, v_c4, v_c3, v_c2, v_one, v_127);
            _mm256_storeu_ps(dst + i, y0);
            _mm256_storeu_ps(dst + i + 8, y1);
        } else {
            if (_mm256_movemask_ps(ok0) == 0xFF) {
                _mm256_storeu_ps(
                    dst + i,
                    exp_f32_avx2_vec(x0, u0, v_lo, v_log2e, v_ln2_hi, v_ln2_lo,
                                     v_c6, v_c5, v_c4, v_c3, v_c2, v_one, v_127));
            } else {
                for (int64_t j = 0; j < 8; ++j) dst[i + j] = std::exp(src[i + j]);
            }
            if (_mm256_movemask_ps(ok1) == 0xFF) {
                _mm256_storeu_ps(
                    dst + i + 8,
                    exp_f32_avx2_vec(x1, u1, v_lo, v_log2e, v_ln2_hi, v_ln2_lo,
                                     v_c6, v_c5, v_c4, v_c3, v_c2, v_one, v_127));
            } else {
                for (int64_t j = 8; j < 16; ++j) dst[i + j] = std::exp(src[i + j]);
            }
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 x0 = _mm256_loadu_ps(src + i);
        const __m256 u0 = _mm256_cmp_ps(x0, v_under, _CMP_LE_OQ);
        const __m256 ok0 = _mm256_or_ps(
            u0, _mm256_and_ps(_mm256_cmp_ps(x0, v_lo, _CMP_GE_OQ),
                              _mm256_cmp_ps(x0, v_hi, _CMP_LE_OQ)));
        if (_mm256_movemask_ps(ok0) == 0xFF) {
            _mm256_storeu_ps(
                dst + i,
                exp_f32_avx2_vec(x0, u0, v_lo, v_log2e, v_ln2_hi, v_ln2_lo,
                                 v_c6, v_c5, v_c4, v_c3, v_c2, v_one, v_127));
        } else {
            for (int64_t j = 0; j < 8; ++j) dst[i + j] = std::exp(src[i + j]);
        }
    }
    for (; i < n; ++i) {
        dst[i] = std::exp(src[i]);
    }
}

}  // namespace
#endif

#define TP_DEFINE_CPLX_FLOAT_PAIR(name, vop, cplx_fn)                          \
    static constexpr auto name##_scalar = [](auto x) { return std::name(x); }; \
    Tensor name##_kernel(const Tensor& self) {                                 \
        if (isComplexType(self.dtype()))                                       \
            return cplx_unary_vec(self, veccomplex::Op::vop,                   \
                                  [](auto x) { return cplx_fn(x); });          \
        return unary_float_op_kernel(self, name##_scalar, vecunary::VOp::vop); \
    }                                                                          \
    Tensor& name##_out_cpu(const Tensor& self, Tensor& out) {                  \
        return unary_float_out_kernel(                                         \
            self, out, name##_kernel, name##_scalar, vecunary::VOp::vop);      \
    }

#define TP_DEFINE_REAL_FLOAT_PAIR(name, vop)                                   \
    static constexpr auto name##_scalar = [](auto x) { return std::name(x); }; \
    Tensor name##_kernel(const Tensor& self) {                                 \
        return unary_float_op_kernel(self, name##_scalar, vecunary::VOp::vop); \
    }                                                                          \
    Tensor& name##_out_cpu(const Tensor& self, Tensor& out) {                  \
        return unary_float_out_kernel(                                         \
            self, out, name##_kernel, name##_scalar, vecunary::VOp::vop);      \
    }

static constexpr auto exp_scalar = [](auto x) { return std::exp(x); };
Tensor exp_kernel(const Tensor& self) {
    if (isComplexType(self.dtype()))
        return cplx_unary_vec(self, veccomplex::Op::Exp,
                              [](auto x) { return tensorplay::exp(x); });
#ifdef TP_EXP_CPU_X86_AVX2
    if (self.is_contiguous() && self.dtype() == DType::Float32 &&
        exp_cpu_supports_avx2_fma()) {
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(self.shape()),
            DType::Float32, self.device());
        const int64_t n = self.numel();
        const float* src = self.data_ptr<float>();
        float* dst = result.data_ptr<float>();
        parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
            exp_f32_avx2_range(src + b, dst + b, e - b);
        });
        return result;
    }
#endif
    return unary_float_op_kernel(self, exp_scalar, vecunary::VOp::Exp);
}
Tensor& exp_out_cpu(const Tensor& self, Tensor& out) {
#ifdef TP_EXP_CPU_X86_AVX2
    if (self.is_contiguous() && out.is_contiguous() &&
        self.dtype() == DType::Float32 && out.dtype() == DType::Float32 &&
        self.shape() == out.shape() && exp_cpu_supports_avx2_fma()) {
        const int64_t n = self.numel();
        const float* src = self.data_ptr<float>();
        float* dst = out.data_ptr<float>();
        parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
            exp_f32_avx2_range(src + b, dst + b, e - b);
        });
        return out;
    }
#endif
    return unary_float_out_kernel(
        self, out, exp_kernel, exp_scalar, vecunary::VOp::Exp);
}

TP_DEFINE_CPLX_FLOAT_PAIR(expm1, Expm1, cx_expm1)
TP_DEFINE_REAL_FLOAT_PAIR(erf, Erf)
TP_DEFINE_REAL_FLOAT_PAIR(erfc, Erfc)
TP_DEFINE_CPLX_FLOAT_PAIR(log, Log, tensorplay::log)
TP_DEFINE_CPLX_FLOAT_PAIR(log10, Log10, tensorplay::log10)
TP_DEFINE_CPLX_FLOAT_PAIR(log1p, Log1p, cx_log1p)
TP_DEFINE_CPLX_FLOAT_PAIR(log2, Log2, cx_log2)
TP_DEFINE_REAL_FLOAT_PAIR(lgamma, Lgamma)
TP_DEFINE_CPLX_FLOAT_PAIR(sqrt, Sqrt, tensorplay::sqrt)
#undef TP_DEFINE_CPLX_FLOAT_PAIR
#undef TP_DEFINE_REAL_FLOAT_PAIR

static constexpr auto rsqrt_scalar = [](auto x) {
    using T = decltype(x);
    return static_cast<T>(1) / std::sqrt(x);
};
Tensor rsqrt_kernel(const Tensor& self) {
    if (isComplexType(self.dtype()))
        return cplx_unary_vec(self, veccomplex::Op::Rsqrt,
                              [](auto x) { return cx_rsqrt(x); });
    return unary_float_op_kernel(self, rsqrt_scalar, vecunary::VOp::Rsqrt);
}
Tensor& rsqrt_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_out_kernel(
        self, out, rsqrt_kernel, rsqrt_scalar, vecunary::VOp::Rsqrt);
}

static constexpr auto sigmoid_scalar = [](auto x) {
    using T = decltype(x);
    return static_cast<T>(1) / (static_cast<T>(1) + std::exp(-x));
};
Tensor sigmoid_kernel(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 4);
    if (isComplexType(self.dtype()))
        return cplx_unary_vec(self, veccomplex::Op::Sigmoid,
                              [](auto x) { return cx_sigmoid(x); });
    const DType dt = self.dtype();
    if (self.is_contiguous() &&
        (dt == DType::Float32 || dt == DType::Float64)) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), dt, self.device());
        const int64_t n = self.numel();
        if (dt == DType::Float32) {
            const float* src = self.data_ptr<float>();
            float* dst = result.data_ptr<float>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
                sigmoid_f32_stub(DeviceType::CPU, src + b, dst + b, e - b);
            });
        } else {
            const double* src = self.data_ptr<double>();
            double* dst = result.data_ptr<double>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t b, int64_t e) {
                sigmoid_f64_stub(DeviceType::CPU, src + b, dst + b, e - b);
            });
        }
        return result;
    }
    return unary_float_op_kernel(self, sigmoid_scalar, vecunary::VOp::Sigmoid);
}
Tensor& sigmoid_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_out_kernel(
        self, out, sigmoid_kernel, sigmoid_scalar, vecunary::VOp::Sigmoid);
}

TENSORPLAY_LIBRARY_IMPL(CPU, PointwiseUnaryExpLog) {
    m.impl("exp.out", exp_out_cpu);
    m.impl("expm1.out", expm1_out_cpu);
    m.impl("erf.out", erf_out_cpu);
    m.impl("erfc.out", erfc_out_cpu);
    m.impl("log.out", log_out_cpu);
    m.impl("log10.out", log10_out_cpu);
    m.impl("log1p.out", log1p_out_cpu);
    m.impl("log2.out", log2_out_cpu);
    m.impl("lgamma.out", lgamma_out_cpu);
    m.impl("sqrt.out", sqrt_out_cpu);
    m.impl("rsqrt.out", rsqrt_out_cpu);
    m.impl("sigmoid.out", sigmoid_out_cpu);
    m.impl("exp", exp_kernel);
    m.impl("expm1", expm1_kernel);
    m.impl("erf", erf_kernel);
    m.impl("erfc", erfc_kernel);
    m.impl("log", log_kernel);
    m.impl("log10", log10_kernel);
    m.impl("log1p", log1p_kernel);
    m.impl("log2", log2_kernel);
    m.impl("lgamma", lgamma_kernel);
    m.impl("sqrt", sqrt_kernel);
    m.impl("rsqrt", rsqrt_kernel);
    m.impl("sigmoid", sigmoid_kernel);
}

} // namespace cpu
} // namespace tensorplay
