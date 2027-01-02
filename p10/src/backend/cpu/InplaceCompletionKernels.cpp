// Generated batch completion of the in-place op family ("In-place family
// completion" section of the native schema).  Every wrapper
// re-dispatches the functional op on `self` and lands the result back via
// copy_ -- the established abs_/lerp_ pattern -- under a local grad-disabled
// guard so the composite does not record autograd nodes.
//
// The CPU and CUDA copies of this file are textually identical apart from
// namespace and library key; no device-specific kernel code lives here.
#include <algorithm>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <limits>
#include <optional>
#include <string>

#include "Dispatcher.h"
#include "GradMode.h"
#include "Parallel.h"
#include "Tensor.h"
#include "cpu/VecUnary.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace cpu {

namespace {

// RAII over thread-local GradMode for mutation-free sections.
struct NoGradGuard {
    bool prev;
    NoGradGuard() : prev(GradMode::is_enabled()) { GradMode::set_enabled(false); }
    ~NoGradGuard() { GradMode::set_enabled(prev); }
};

// Direct contiguous Float32/Float64 in-place fast path bypassing the
// redispatch_*_out_function dispatcher hop and shape-vector checks.
static inline bool inplace_unary_vec_fast(Tensor& self, vecunary::VOp op,
                                          vecunary::VParams prm = {}) {
    if (!self.is_contiguous() || !vecunary::vec_ready()) return false;
    const DType dt = self.dtype();
    if (dt != DType::Float32 && dt != DType::Float64) return false;
    const int64_t n = self.numel();
    if (n == 0) return true;
    using tensorplay::parallel::parallel_for;
    using tensorplay::parallel::GRAIN_SIZE;
    if (dt == DType::Float32) {
        float* p = self.data_ptr<float>();
        if (n <= GRAIN_SIZE) {
            vecunary::run_f32(op, prm, p, p, 0, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                vecunary::run_f32(op, prm, p, p, b, e);
            });
        }
        return true;
    }
    double* p = self.data_ptr<double>();
    if (n <= GRAIN_SIZE) {
        vecunary::run_f64(op, prm, p, p, 0, n);
    } else {
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            vecunary::run_f64(op, prm, p, p, b, e);
        });
    }
    return true;
}

Tensor& acos_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Acos)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_acos_out_function(self, self);
    return self;
}

Tensor& acosh_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Acosh)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_acosh_out_function(self, self);
    return self;
}

Tensor& addbmm_inplace_kernel(Tensor& self, const Tensor& batch1, const Tensor& batch2, const Scalar& beta, const Scalar& alpha) {
    NoGradGuard __tp_nograd;
    self.copy_(Tensor::addbmm(self, batch1, batch2, beta, alpha));
    return self;
}

Tensor& addmm_inplace_kernel(Tensor& self, const Tensor& mat1, const Tensor& mat2, const Scalar& beta, const Scalar& alpha) {
    NoGradGuard __tp_nograd;
    self.copy_(Tensor::addmm(self, mat1, mat2, beta, alpha));
    return self;
}

Tensor& addmv_inplace_kernel(Tensor& self, const Tensor& mat, const Tensor& vec, const Scalar& beta, const Scalar& alpha) {
    NoGradGuard __tp_nograd;
    self.copy_(Tensor::addmv(self, mat, vec, beta, alpha));
    return self;
}

Tensor& addr_inplace_kernel(Tensor& self, const Tensor& vec1, const Tensor& vec2, const Scalar& beta, const Scalar& alpha) {
    NoGradGuard __tp_nograd;
    self.copy_(Tensor::addr(self, vec1, vec2, beta, alpha));
    return self;
}

Tensor& asin_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Asin)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_asin_out_function(self, self);
    return self;
}

Tensor& asinh_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Asinh)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_asinh_out_function(self, self);
    return self;
}

Tensor& atan2_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(self.atan2(other));
    return self;
}

Tensor& atan_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Atan)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_atan_out_function(self, self);
    return self;
}

Tensor& atanh_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Atanh)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_atanh_out_function(self, self);
    return self;
}

Tensor& bitwise_not_inplace_kernel(Tensor& self) {
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_bitwise_not_out_function(self, self);
    return self;
}

Tensor& baddbmm_inplace_kernel(Tensor& self, const Tensor& batch1, const Tensor& batch2, const Scalar& beta, const Scalar& alpha) {
    NoGradGuard __tp_nograd;
    self.copy_(Tensor::baddbmm(self, batch1, batch2, beta, alpha));
    return self;
}

Tensor& ceil_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Ceil)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_ceil_out_function(self, self);
    return self;
}

Tensor& celu_inplace_kernel(Tensor& self, const Scalar& alpha) {
    NoGradGuard __tp_nograd;
    self.copy_(self.celu(alpha));
    return self;
}

Tensor& clip_inplace_kernel(Tensor& self, const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    NoGradGuard __tp_nograd;
    // Single in-place sweep; the optional bounds each stay unset or clamp.
    if (!self.is_contiguous() || !isFloatingType(self.dtype())) {
        self.copy_(self.clamp(min, max));
        return self;
    }
    int64_t n = self.numel();
    bool has_min = min.has_value(), has_max = max.has_value();
    switch (self.dtype()) {
    case DType::Float32: {
        float* dp = self.data_ptr<float>();
        float lo = has_min ? static_cast<float>(min->toDouble()) : -std::numeric_limits<float>::infinity();
        float hi = has_max ? static_cast<float>(max->toDouble()) : std::numeric_limits<float>::infinity();
        using tensorplay::parallel::parallel_for; tensorplay::parallel::parallel_for(0, n, tensorplay::parallel::GRAIN_SIZE, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                float v = dp[i];
                v = v < lo ? lo : v;
                dp[i] = v > hi ? hi : v;
            }
        });
        break;
    }
    case DType::Float64: {
        double* dp = self.data_ptr<double>();
        double lo = has_min ? min->toDouble() : -std::numeric_limits<double>::infinity();
        double hi = has_max ? max->toDouble() : std::numeric_limits<double>::infinity();
        using tensorplay::parallel::parallel_for; tensorplay::parallel::parallel_for(0, n, tensorplay::parallel::GRAIN_SIZE, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                double v = dp[i];
                v = v < lo ? lo : v;
                dp[i] = v > hi ? hi : v;
            }
        });
        break;
    }
    default:
        self.copy_(self.clamp(min, max));
        break;
    }
    return self;
}

Tensor& cos_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Cos)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_cos_out_function(self, self);
    return self;
}

Tensor& cosh_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Cosh)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_cosh_out_function(self, self);
    return self;
}

Tensor& cumprod_inplace_kernel(Tensor& self, int64_t dim, std::optional<DType> dtype) {
    NoGradGuard __tp_nograd;
    self.copy_(self.cumprod(dim, dtype));
    return self;
}

Tensor& cumsum_inplace_kernel(Tensor& self, int64_t dim, std::optional<DType> dtype) {
    NoGradGuard __tp_nograd;
    self.copy_(self.cumsum(dim, dtype));
    return self;
}

Tensor& deg2rad_inplace_kernel(Tensor& self) {
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_deg2rad_out_function(self, self);
    return self;
}

Tensor& elu_inplace_kernel(Tensor& self, const Scalar& alpha, const Scalar& scale, const Scalar& input_scale) {
    const double s = scale.toDouble();
    const vecunary::VParams prm{alpha.toDouble() * s, s, input_scale.toDouble()};
    if (inplace_unary_vec_fast(self, vecunary::VOp::Elu, prm)) return self;
    NoGradGuard __tp_nograd;
    self.copy_(self.elu(alpha, scale, input_scale));
    return self;
}

Tensor& erf_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Erf)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_erf_out_function(self, self);
    return self;
}

Tensor& erfc_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Erfc)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_erfc_out_function(self, self);
    return self;
}

Tensor& erfinv_inplace_kernel(Tensor& self) {
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_erfinv_out_function(self, self);
    return self;
}

Tensor& exp2_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Exp2)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_exp2_out_function(self, self);
    return self;
}

Tensor& exp_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Exp)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_exp_out_function(self, self);
    return self;
}

Tensor& expm1_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Expm1)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_expm1_out_function(self, self);
    return self;
}

Tensor& floor_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Floor)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_floor_out_function(self, self);
    return self;
}

Tensor& frac_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Frac)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_frac_out_function(self, self);
    return self;
}

Tensor& gcd_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(self.gcd(other));
    return self;
}

Tensor& gelu_inplace_kernel(Tensor& self, const std::string& approximate) {
    if (approximate == "none") {
        if (inplace_unary_vec_fast(self, vecunary::VOp::GeluNone)) return self;
    } else if (approximate == "tanh") {
        if (inplace_unary_vec_fast(self, vecunary::VOp::GeluTanh)) return self;
    }
    NoGradGuard __tp_nograd;
    self.copy_(self.gelu(approximate));
    return self;
}

Tensor& hardsigmoid_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Hardsigmoid)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_hardsigmoid_out_function(self, self);
    return self;
}

Tensor& hardswish_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Hardswish)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_hardswish_out_function(self, self);
    return self;
}

Tensor& hardtanh_inplace_kernel(Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    const vecunary::VParams prm{min_val.toDouble(), max_val.toDouble(), 0.0};
    if (inplace_unary_vec_fast(self, vecunary::VOp::Hardtanh, prm)) return self;
    NoGradGuard __tp_nograd;
    self.copy_(self.hardtanh(min_val, max_val));
    return self;
}

Tensor& heaviside_inplace_kernel(Tensor& self, const Tensor& values) {
    NoGradGuard __tp_nograd;
    self.copy_(self.heaviside(values));
    return self;
}

Tensor& hypot_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(self.hypot(other));
    return self;
}

Tensor& xlogy_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(self.xlogy(other));
    return self;
}

Tensor& xlog1py_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(self.xlog1py(other));
    return self;
}

Tensor& index_reduce_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index, const Tensor& source, const std::string& reduce, bool include_self) {
    NoGradGuard __tp_nograd;
    self.copy_(self.index_reduce(dim, index, source, reduce, include_self));
    return self;
}

Tensor& lcm_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(self.lcm(other));
    return self;
}

Tensor& leaky_relu_inplace_kernel(Tensor& self, const Scalar& negative_slope) {
    const vecunary::VParams prm{negative_slope.toDouble(), 0.0, 0.0};
    if (inplace_unary_vec_fast(self, vecunary::VOp::LeakyRelu, prm)) return self;
    NoGradGuard __tp_nograd;
    self.copy_(self.leaky_relu(negative_slope));
    return self;
}

Tensor& lgamma_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Lgamma)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_lgamma_out_function(self, self);
    return self;
}

Tensor& log10_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Log10)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_log10_out_function(self, self);
    return self;
}

Tensor& log1p_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Log1p)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_log1p_out_function(self, self);
    return self;
}

Tensor& log2_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Log2)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_log2_out_function(self, self);
    return self;
}

Tensor& log_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Log)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_log_out_function(self, self);
    return self;
}

Tensor& logical_and_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(Tensor::logical_and(self, other));
    return self;
}

Tensor& logical_not_inplace_kernel(Tensor& self) {
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_logical_not_out_function(self, self);
    return self;
}

Tensor& logical_or_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(Tensor::logical_or(self, other));
    return self;
}

Tensor& logical_xor_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(Tensor::logical_xor(self, other));
    return self;
}

Tensor& logit_inplace_kernel(Tensor& self, const std::optional<Scalar>& eps) {
    NoGradGuard __tp_nograd;
    self.copy_(self.logit(eps));
    return self;
}

Tensor& masked_scatter_inplace_kernel(Tensor& self, const Tensor& mask, const Tensor& source) {
    NoGradGuard __tp_nograd;
    self.copy_(self.masked_scatter(mask, source));
    return self;
}

Tensor& mish_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Mish)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_mish_out_function(self, self);
    return self;
}

// In-place NaN/±inf replacement for contiguous float32: checks 4 vectors at a
// time for non-finite exponent bits (0x7f800000) and skips writing finite
// blocks completely (halving memory traffic on finite tensors). Compares
// original v against ±inf so nan_c == ±inf is not rewritten.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void nan_to_num_f32_sweep_avx512(float* dp, int64_t n, float nan_c,
                                        float pv, float nv) {
    int64_t i = 0;
    const __m512i exp_mask = _mm512_set1_epi32(0x7f800000);
    const __m512 vnan = _mm512_set1_ps(nan_c);
    const __m512 vpos = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    const __m512 vneg = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const __m512 vpv = _mm512_set1_ps(pv);
    const __m512 vnv = _mm512_set1_ps(nv);
#define TP_NTN512_IP_FIX(dst_, src_)                                                     \
    do {                                                                                 \
        __m512 _r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask((src_), (src_), _CMP_UNORD_Q), \
                                         (src_), vnan);                                  \
        _r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask((src_), vpos, _CMP_EQ_OQ), _r, vpv); \
        (dst_) = _mm512_mask_blend_ps(_mm512_cmp_ps_mask((src_), vneg, _CMP_EQ_OQ), _r, vnv); \
    } while (0)
    for (; i + 64 <= n; i += 64) {
        const __m512 v0 = _mm512_loadu_ps(dp + i);
        const __m512 v1 = _mm512_loadu_ps(dp + i + 16);
        const __m512 v2 = _mm512_loadu_ps(dp + i + 32);
        const __m512 v3 = _mm512_loadu_ps(dp + i + 48);
        const __mmask16 bad =
            _mm512_cmpeq_epi32_mask(_mm512_and_epi32(_mm512_castps_si512(v0), exp_mask), exp_mask) |
            _mm512_cmpeq_epi32_mask(_mm512_and_epi32(_mm512_castps_si512(v1), exp_mask), exp_mask) |
            _mm512_cmpeq_epi32_mask(_mm512_and_epi32(_mm512_castps_si512(v2), exp_mask), exp_mask) |
            _mm512_cmpeq_epi32_mask(_mm512_and_epi32(_mm512_castps_si512(v3), exp_mask), exp_mask);
        if (__builtin_expect(bad != 0, 0)) {
            __m512 r0, r1, r2, r3;
            TP_NTN512_IP_FIX(r0, v0);
            TP_NTN512_IP_FIX(r1, v1);
            TP_NTN512_IP_FIX(r2, v2);
            TP_NTN512_IP_FIX(r3, v3);
            _mm512_storeu_ps(dp + i,      r0);
            _mm512_storeu_ps(dp + i + 16, r1);
            _mm512_storeu_ps(dp + i + 32, r2);
            _mm512_storeu_ps(dp + i + 48, r3);
        }
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(dp + i);
        if (_mm512_cmpeq_epi32_mask(_mm512_and_epi32(_mm512_castps_si512(v), exp_mask), exp_mask) != 0) {
            __m512 r;
            TP_NTN512_IP_FIX(r, v);
            _mm512_storeu_ps(dp + i, r);
        }
    }
#undef TP_NTN512_IP_FIX
    for (; i < n; ++i) {
        const float v = dp[i];
        if (v != v) dp[i] = nan_c;
        else if (v == std::numeric_limits<float>::infinity()) dp[i] = pv;
        else if (v == -std::numeric_limits<float>::infinity()) dp[i] = nv;
    }
}

__attribute__((target("avx2"), noinline))
static void nan_to_num_f32_sweep(float* dp, int64_t n, float nan_c,
                                 float pv, float nv) {
    int64_t i = 0;
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    const __m256i exp_inc = _mm256_set1_epi32(0x00800000);
    const __m256 vnan = _mm256_set1_ps(nan_c);
    const __m256 vpos = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 vneg = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    const __m256 vpv = _mm256_set1_ps(pv);
    const __m256 vnv = _mm256_set1_ps(nv);
#define TP_NTN256_IP_FIX(dst_, src_)                                              \
    do {                                                                          \
        __m256 _r = _mm256_blendv_ps((src_), vnan,                                \
                                     _mm256_cmp_ps((src_), (src_), _CMP_UNORD_Q)); \
        _r = _mm256_blendv_ps(_r, vpv, _mm256_cmp_ps((src_), vpos, _CMP_EQ_OQ));  \
        (dst_) = _mm256_blendv_ps(_r, vnv, _mm256_cmp_ps((src_), vneg, _CMP_EQ_OQ)); \
    } while (0)
    for (; i + 32 <= n; i += 32) {
        const __m256 v0 = _mm256_loadu_ps(dp + i);
        const __m256 v1 = _mm256_loadu_ps(dp + i + 8);
        const __m256 v2 = _mm256_loadu_ps(dp + i + 16);
        const __m256 v3 = _mm256_loadu_ps(dp + i + 24);
        const __m256i b0 = _mm256_add_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_inc);
        const __m256i b1 = _mm256_add_epi32(_mm256_and_si256(_mm256_castps_si256(v1), exp_mask), exp_inc);
        const __m256i b2 = _mm256_add_epi32(_mm256_and_si256(_mm256_castps_si256(v2), exp_mask), exp_inc);
        const __m256i b3 = _mm256_add_epi32(_mm256_and_si256(_mm256_castps_si256(v3), exp_mask), exp_inc);
        const __m256i any_bad = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
        if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(any_bad)) != 0, 0)) {
            __m256 r0, r1, r2, r3;
            TP_NTN256_IP_FIX(r0, v0);
            TP_NTN256_IP_FIX(r1, v1);
            TP_NTN256_IP_FIX(r2, v2);
            TP_NTN256_IP_FIX(r3, v3);
            _mm256_storeu_ps(dp + i,      r0);
            _mm256_storeu_ps(dp + i + 8,  r1);
            _mm256_storeu_ps(dp + i + 16, r2);
            _mm256_storeu_ps(dp + i + 24, r3);
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(dp + i);
        const __m256i b = _mm256_add_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_inc);
        if (_mm256_movemask_ps(_mm256_castsi256_ps(b)) != 0) {
            __m256 r;
            TP_NTN256_IP_FIX(r, v);
            _mm256_storeu_ps(dp + i, r);
        }
    }
#undef TP_NTN256_IP_FIX
    for (; i < n; ++i) {
        const float v = dp[i];
        if (v != v) dp[i] = nan_c;
        else if (v == std::numeric_limits<float>::infinity()) dp[i] = pv;
        else if (v == -std::numeric_limits<float>::infinity()) dp[i] = nv;
    }
}
#elif defined(__aarch64__)
static inline float32x4_t nan_to_num_ip_fix_neon(float32x4_t v, float32x4_t vnan,
                                                 float32x4_t vpos, float32x4_t vneg,
                                                 float32x4_t vpv, float32x4_t vnv) {
    const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(v, v));
    float32x4_t r = vbslq_f32(is_nan, vnan, v);
    r = vbslq_f32(vceqq_f32(v, vpos), vpv, r);
    r = vbslq_f32(vceqq_f32(v, vneg), vnv, r);
    return r;
}

static void nan_to_num_f32_sweep_neon(float* dp, int64_t n, float nan_c,
                                      float pv, float nv) {
    int64_t i = 0;
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    const float32x4_t vnan = vdupq_n_f32(nan_c);
    const float32x4_t vpos = vdupq_n_f32(std::numeric_limits<float>::infinity());
    const float32x4_t vneg = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    const float32x4_t vpv = vdupq_n_f32(pv);
    const float32x4_t vnv = vdupq_n_f32(nv);
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = vld1q_f32(dp + i);
        const float32x4_t v1 = vld1q_f32(dp + i + 4);
        const float32x4_t v2 = vld1q_f32(dp + i + 8);
        const float32x4_t v3 = vld1q_f32(dp + i + 12);
        const uint32x4_t b0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask);
        const uint32x4_t b1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask);
        const uint32x4_t b2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v2), exp_mask), exp_mask);
        const uint32x4_t b3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v3), exp_mask), exp_mask);
        if (__builtin_expect(vmaxvq_u32(vorrq_u32(vorrq_u32(b0, b1), vorrq_u32(b2, b3))) != 0, 0)) {
            vst1q_f32(dp + i,      nan_to_num_ip_fix_neon(v0, vnan, vpos, vneg, vpv, vnv));
            vst1q_f32(dp + i + 4,  nan_to_num_ip_fix_neon(v1, vnan, vpos, vneg, vpv, vnv));
            vst1q_f32(dp + i + 8,  nan_to_num_ip_fix_neon(v2, vnan, vpos, vneg, vpv, vnv));
            vst1q_f32(dp + i + 12, nan_to_num_ip_fix_neon(v3, vnan, vpos, vneg, vpv, vnv));
        }
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(dp + i);
        const uint32x4_t b = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask);
        if (vmaxvq_u32(b) != 0) {
            vst1q_f32(dp + i, nan_to_num_ip_fix_neon(v, vnan, vpos, vneg, vpv, vnv));
        }
    }
    for (; i < n; ++i) {
        const float v = dp[i];
        if (v != v) dp[i] = nan_c;
        else if (v == std::numeric_limits<float>::infinity()) dp[i] = pv;
        else if (v == -std::numeric_limits<float>::infinity()) dp[i] = nv;
    }
}
#endif  // __x86_64__ / __aarch64__

Tensor& nan_to_num_inplace_kernel(Tensor& self, const Scalar& nan, const std::optional<Scalar>& posinf, const std::optional<Scalar>& neginf) {
    using tensorplay::parallel::parallel_for;
    using tensorplay::parallel::GRAIN_SIZE;
    // Single in-place sweep: replace NaN with nan, +inf with posinf, -inf
    // with neginf, without the allocate-then-copy round trip.
    if (!self.is_contiguous() || !isFloatingType(self.dtype())) {
        NoGradGuard __tp_nograd;
        self.copy_(self.nan_to_num(nan, posinf, neginf));
        return self;
    }
    int64_t n = self.numel();
    if (n == 0) return self;
    double nan_v = nan.toDouble();
    bool has_pos = posinf.has_value(), has_neg = neginf.has_value();
    double pos_v = has_pos ? posinf->toDouble() : std::numeric_limits<double>::infinity();
    double neg_v = has_neg ? neginf->toDouble() : -std::numeric_limits<double>::infinity();
    switch (self.dtype()) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    case DType::Float32: {
        float* dp = self.data_ptr<float>();
        float pv = has_pos ? static_cast<float>(pos_v) : std::numeric_limits<float>::max();
        float nv = has_neg ? static_cast<float>(neg_v) : std::numeric_limits<float>::lowest();
        float nan_c = static_cast<float>(nan_v);
        const bool use_avx512 = vecunary::avx512_available();
        const bool use_avx2 = !use_avx512 && vecunary::avx2_available();
        if (use_avx512 || use_avx2) {
            if (n <= GRAIN_SIZE) {
                if (use_avx512) nan_to_num_f32_sweep_avx512(dp, n, nan_c, pv, nv);
                else nan_to_num_f32_sweep(dp, n, nan_c, pv, nv);
            } else {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                    if (use_avx512) nan_to_num_f32_sweep_avx512(dp + b, e - b, nan_c, pv, nv);
                    else nan_to_num_f32_sweep(dp + b, e - b, nan_c, pv, nv);
                });
            }
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    float v = dp[i];
                    if (v != v) dp[i] = nan_c;
                    else if (v == std::numeric_limits<float>::infinity()) dp[i] = pv;
                    else if (v == -std::numeric_limits<float>::infinity()) dp[i] = nv;
                }
            });
        }
        break;
    }
#elif defined(__aarch64__)
    case DType::Float32: {
        float* dp = self.data_ptr<float>();
        float pv = has_pos ? static_cast<float>(pos_v) : std::numeric_limits<float>::max();
        float nv = has_neg ? static_cast<float>(neg_v) : std::numeric_limits<float>::lowest();
        float nan_c = static_cast<float>(nan_v);
        if (n <= GRAIN_SIZE) {
            nan_to_num_f32_sweep_neon(dp, n, nan_c, pv, nv);
        } else {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                nan_to_num_f32_sweep_neon(dp + b, e - b, nan_c, pv, nv);
            });
        }
        break;
    }
#endif
    case DType::Float64: {
        double* dp = self.data_ptr<double>();
        double pv = has_pos ? pos_v : std::numeric_limits<double>::max();
        double nv = has_neg ? neg_v : std::numeric_limits<double>::lowest();
        double nan_c = nan_v;
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                double v = dp[i];
                if (std::isnan(v)) dp[i] = nan_c;
                else if (v == std::numeric_limits<double>::infinity()) dp[i] = pv;
                else if (v == -std::numeric_limits<double>::infinity()) dp[i] = nv;
            }
        });
        break;
    }
    default: {
        NoGradGuard __tp_nograd;
        self.copy_(self.nan_to_num(nan, posinf, neginf));
        break;
    }
    }
    return self;
}

Tensor& nextafter_inplace_kernel(Tensor& self, const Tensor& other) {
    NoGradGuard __tp_nograd;
    self.copy_(self.nextafter(other));
    return self;
}

Tensor& rad2deg_inplace_kernel(Tensor& self) {
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_rad2deg_out_function(self, self);
    return self;
}

Tensor& reciprocal_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Reciprocal)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_reciprocal_out_function(self, self);
    return self;
}

Tensor& relu6_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Relu6)) return self;
    NoGradGuard __tp_nograd;
    self.copy_(self.relu6());
    return self;
}

Tensor& renorm_inplace_kernel(Tensor& self, const Scalar& p, int64_t dim, const Scalar& maxnorm) {
    NoGradGuard __tp_nograd;
    self.copy_(self.renorm(p, dim, maxnorm));
    return self;
}

Tensor& round_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Round)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_round_out_function(self, self);
    return self;
}

Tensor& selu_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Selu)) return self;
    NoGradGuard __tp_nograd;
    self.copy_(self.selu());
    return self;
}

Tensor& sgn_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Sign)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_sgn_out_function(self, self);
    return self;
}

Tensor& sigmoid_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Sigmoid)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_sigmoid_out_function(self, self);
    return self;
}

Tensor& sign_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Sign)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_sign_out_function(self, self);
    return self;
}

Tensor& silu_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Silu)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_silu_out_function(self, self);
    return self;
}

Tensor& sin_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Sin)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_sin_out_function(self, self);
    return self;
}

Tensor& sinc_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Sinc)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_sinc_out_function(self, self);
    return self;
}

Tensor& sinh_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Sinh)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_sinh_out_function(self, self);
    return self;
}

Tensor& square_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Square)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_square_out_function(self, self);
    return self;
}

Tensor& tan_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Tan)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_tan_out_function(self, self);
    return self;
}

Tensor& tanh_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Tanh)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_tanh_out_function(self, self);
    return self;
}

Tensor& tril_inplace_kernel(Tensor& self, int64_t diagonal) {
    NoGradGuard __tp_nograd;
    self.copy_(self.tril(diagonal));
    return self;
}

Tensor& triu_inplace_kernel(Tensor& self, int64_t diagonal) {
    NoGradGuard __tp_nograd;
    self.copy_(self.triu(diagonal));
    return self;
}

Tensor& trunc_inplace_kernel(Tensor& self) {
    if (inplace_unary_vec_fast(self, vecunary::VOp::Trunc)) return self;
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_trunc_out_function(self, self);
    return self;
}

Tensor& threshold_inplace_kernel(Tensor& self, const Scalar& threshold, const Scalar& value) {
    const vecunary::VParams prm{threshold.toDouble(), value.toDouble(), 0.0};
    if (inplace_unary_vec_fast(self, vecunary::VOp::Threshold, prm)) return self;
    NoGradGuard __tp_nograd;
    // Write through the functional out variant in place instead of materialising
    // a fresh result and copying it back over the input.
    tensorplay::detail::redispatch_threshold_out_function(self, threshold, value, self);
    return self;
}
Tensor& i0_inplace_kernel(Tensor& self) {
    NoGradGuard __tp_nograd;
    tensorplay::detail::redispatch_i0_out_function(self, self);
    return self;
}

Tensor& pow_scalar_inplace_kernel(Tensor& self, const Scalar& exponent) {
    NoGradGuard __tp_nograd;
    self.copy_(self.pow(exponent));
    return self;
}

Tensor& pow_tensor_inplace_kernel(Tensor& self, const Tensor& exponent) {
    NoGradGuard __tp_nograd;
    self.copy_(self.pow(exponent));
    return self;
}

Tensor& float_power_scalar_inplace_kernel(Tensor& self, const Scalar& exponent) {
    NoGradGuard __tp_nograd;
    self.copy_(self.float_power(exponent));
    return self;
}

Tensor& float_power_tensor_inplace_kernel(Tensor& self, const Tensor& exponent) {
    NoGradGuard __tp_nograd;
    self.copy_(self.float_power(exponent));
    return self;
}

// Writes the main diagonal (positions k * sum-of-strides from the storage
// start) and, when wrap is set on a tall 2-D matrix, the continuation
// positions past the column edge.  Raw strided writes: the diagonal of a
// row-major matrix is never contiguous, so a linear fill would corrupt the
// layout.
Tensor& fill_diagonal__kernel(Tensor& self, const Scalar& fill_value, bool wrap) {
    NoGradGuard __tp_nograd;
    const int64_t n_dims = self.dim();
    if (n_dims < 2) {
        TP_THROW(ValueError, "fill_diagonal_ expects a tensor with at least 2 dimensions");
    }
    const int64_t height = self.size(0);
    const int64_t width = self.size(1);
    if (n_dims > 2) {
        for (int64_t i = 1; i < n_dims; ++i) {
            if (self.size(i) != height) {
                TP_THROW(ValueError, "all dimensions of input must be of equal length");
            }
        }
    }
    const auto strides = self.strides();
    int64_t diag_stride = 0;
    for (int64_t i = 0; i < n_dims; ++i) {
        diag_stride += strides[i];
    }
    const int64_t base = static_cast<int64_t>(
        self.unsafeGetTensorImpl()->storage_offset());
    const int64_t diag_size = std::min(height, width);

    auto fill_run = [&](int64_t start, int64_t count) {
        #define TP_FILL_DIAG_CASE(ctype, name) \
        case DType::name: { \
            ctype* data = self.data_ptr<ctype>(); \
            const ctype val = fill_value.to<ctype>(); \
            int64_t off = start; \
            for (int64_t k = 0; k < count; ++k, off += diag_stride) { \
                data[off] = val; \
            } \
            break; \
        }
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_FILL_DIAG_CASE)
            default:
                TP_THROW(NotImplementedError,
                         "fill_diagonal_ not implemented for this dtype");
        }
        #undef TP_FILL_DIAG_CASE
    };

    fill_run(base, diag_size);
    if (wrap && n_dims == 2 && height > width + 1) {
        const int64_t step = width + 1;
        const int64_t wrap_count =
            (self.numel() + step - 1) / step - diag_size;
        fill_run(base + self.stride(0) * step, wrap_count);
    }
    return self;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CPU, InplaceCompletionKernels) {
    m.impl("acos_", acos_inplace_kernel);
    m.impl("acosh_", acosh_inplace_kernel);
    m.impl("addbmm_", addbmm_inplace_kernel);
    m.impl("addmm_", addmm_inplace_kernel);
    m.impl("addmv_", addmv_inplace_kernel);
    m.impl("addr_", addr_inplace_kernel);
    m.impl("asin_", asin_inplace_kernel);
    m.impl("asinh_", asinh_inplace_kernel);
    m.impl("atan2_", atan2_inplace_kernel);
    m.impl("arctan2_", atan2_inplace_kernel);
    m.impl("atan_", atan_inplace_kernel);
    m.impl("atanh_", atanh_inplace_kernel);
    m.impl("bitwise_not_", bitwise_not_inplace_kernel);
    m.impl("baddbmm_", baddbmm_inplace_kernel);
    m.impl("ceil_", ceil_inplace_kernel);
    m.impl("celu_", celu_inplace_kernel);
    m.impl("clip_", clip_inplace_kernel);
    m.impl("cos_", cos_inplace_kernel);
    m.impl("cosh_", cosh_inplace_kernel);
    m.impl("cumprod_", cumprod_inplace_kernel);
    m.impl("cumsum_", cumsum_inplace_kernel);
    m.impl("deg2rad_", deg2rad_inplace_kernel);
    m.impl("elu_", elu_inplace_kernel);
    m.impl("erf_", erf_inplace_kernel);
    m.impl("erfc_", erfc_inplace_kernel);
    m.impl("erfinv_", erfinv_inplace_kernel);
    m.impl("exp2_", exp2_inplace_kernel);
    m.impl("exp_", exp_inplace_kernel);
    m.impl("expm1_", expm1_inplace_kernel);
    m.impl("floor_", floor_inplace_kernel);
    m.impl("frac_", frac_inplace_kernel);
    m.impl("gcd_", gcd_inplace_kernel);
    m.impl("gelu_", gelu_inplace_kernel);
    m.impl("hardsigmoid_", hardsigmoid_inplace_kernel);
    m.impl("hardswish_", hardswish_inplace_kernel);
    m.impl("hardtanh_", hardtanh_inplace_kernel);
    m.impl("heaviside_", heaviside_inplace_kernel);
    m.impl("hypot_", hypot_inplace_kernel);
    m.impl("index_reduce_", index_reduce_inplace_kernel);
    m.impl("lcm_", lcm_inplace_kernel);
    m.impl("leaky_relu_", leaky_relu_inplace_kernel);
    m.impl("lgamma_", lgamma_inplace_kernel);
    m.impl("log10_", log10_inplace_kernel);
    m.impl("log1p_", log1p_inplace_kernel);
    m.impl("log2_", log2_inplace_kernel);
    m.impl("log_", log_inplace_kernel);
    m.impl("logical_and_", logical_and_inplace_kernel);
    m.impl("logical_not_", logical_not_inplace_kernel);
    m.impl("logical_or_", logical_or_inplace_kernel);
    m.impl("logical_xor_", logical_xor_inplace_kernel);
    m.impl("logit_", logit_inplace_kernel);
    m.impl("masked_scatter_", masked_scatter_inplace_kernel);
    m.impl("mish_", mish_inplace_kernel);
    m.impl("nan_to_num_", nan_to_num_inplace_kernel);
    m.impl("nextafter_", nextafter_inplace_kernel);
    m.impl("rad2deg_", rad2deg_inplace_kernel);
    m.impl("reciprocal_", reciprocal_inplace_kernel);
    m.impl("relu6_", relu6_inplace_kernel);
    m.impl("renorm_", renorm_inplace_kernel);
    m.impl("round_", round_inplace_kernel);
    m.impl("selu_", selu_inplace_kernel);
    m.impl("sgn_", sgn_inplace_kernel);
    m.impl("sigmoid_", sigmoid_inplace_kernel);
    m.impl("sign_", sign_inplace_kernel);
    m.impl("silu_", silu_inplace_kernel);
    m.impl("sin_", sin_inplace_kernel);
    m.impl("sinc_", sinc_inplace_kernel);
    m.impl("sinh_", sinh_inplace_kernel);
    m.impl("square_", square_inplace_kernel);
    m.impl("tan_", tan_inplace_kernel);
    m.impl("tanh_", tanh_inplace_kernel);
    m.impl("tril_", tril_inplace_kernel);
    m.impl("triu_", triu_inplace_kernel);
    m.impl("trunc_", trunc_inplace_kernel);
    m.impl("threshold_", threshold_inplace_kernel);
    m.impl("i0_", i0_inplace_kernel);
    m.impl("pow_.Scalar", pow_scalar_inplace_kernel);
    m.impl("pow_.Tensor", pow_tensor_inplace_kernel);
    m.impl("float_power_.Scalar", float_power_scalar_inplace_kernel);
    m.impl("float_power_.Tensor", float_power_tensor_inplace_kernel);
    m.impl("fill_diagonal_", fill_diagonal__kernel);
    m.impl("xlogy_", xlogy_inplace_kernel);
    m.impl("xlogy_.Tensor", xlogy_inplace_kernel);
    m.impl("xlog1py_", xlog1py_inplace_kernel);
}

} // namespace cpu
} // namespace tensorplay
