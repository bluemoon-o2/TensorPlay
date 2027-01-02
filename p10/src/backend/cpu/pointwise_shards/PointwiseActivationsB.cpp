#include "backend/cpu/PointwiseKernelsCommon.h"
#include "cpu/VecUnaryPrimitives.h"

namespace tensorplay {
namespace cpu {

namespace {

static inline Tensor alloc_contiguous_cpu_actb(const Tensor& like, DType dt) {
    const IntArrayRef sz = like.sizes();
    const size_t nbytes = static_cast<size_t>(like.numel()) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto out_impl = make_intrusive<TensorImpl>(
        std::move(storage),
        std::vector<int64_t>(sz.begin(), sz.end()),
        dt);
    return Tensor(std::move(out_impl));
}

static inline Tensor run_unary_f32_direct_actb(const Tensor& self, vecunary::VOp op,
                                               vecunary::VParams prm = {}) {
    Tensor out = alloc_contiguous_cpu_actb(self, DType::Float32);
    const int64_t n = self.numel();
    if (n == 0) return out;
    const float* s = self.data_ptr<float>();
    float* d = out.data_ptr<float>();
    if (n <= kUnaryGrain) {
        vecunary::run_f32(op, prm, s, d, 0, n);
    } else {
        parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
            vecunary::run_f32(op, prm, s, d, beg, end);
        });
    }
    return out;
}

}  // namespace

static constexpr auto hardswish_map = [](auto x) {
    using T = decltype(x);
    T xf = static_cast<T>(static_cast<activation_math_t<T>>(x));
    T clamped = (xf + T(3) < T(0)) ? T(0) : (xf + T(3) > T(6)) ? T(6) : xf + T(3);
    return xf * clamped / T(6);
};

Tensor hardswish_kernel_impl(const Tensor& self) {
    reject_boolean_operand(self);
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_actb(self, vecunary::VOp::Hardswish);
    }
    return unary_float_op_kernel(self, hardswish_map, vecunary::VOp::Hardswish);
}

Tensor& hardswish_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_strict_out_kernel(self, out, "hardswish",
                                         hardswish_kernel_impl, hardswish_map,
                                         vecunary::VOp::Hardswish);
}

// One sweep of the hardswish gradient for contiguous float32 pairs: a
// piecewise-linear map with the bounds compared per lane.  The target
// attribute is what keeps the lane loop; the translation unit compiles
// without the ISA.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
template <bool GradScalar>
TP_TARGET_AVX2_FMA
static void hardswish_backward_f32_sweep(const float* gp, const float* xp,
                                         float* dp, int64_t n) {
    const __m256 neg3 = _mm256_set1_ps(-3.0f);
    const __m256 pos3 = _mm256_set1_ps(3.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 g0 = GradScalar ? _mm256_set1_ps(gp[0]) : _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(xp + i);
        const __m256 g = GradScalar ? g0 : _mm256_loadu_ps(gp + i);
        // dy * (x/3 + 0.5) on the open band, dy above 3, zero below -3.
        // The divide-then-add order matches the scalar form bit for bit; a
        // fused multiply-add keeps an extra bit and drifts a last ulp.
        const __m256 slope = _mm256_add_ps(_mm256_div_ps(x, pos3), half);
        const __m256 mid = _mm256_mul_ps(g, slope);
        __m256 r = _mm256_blendv_ps(mid, g, _mm256_cmp_ps(x, pos3, _CMP_GE_OQ));
        r = _mm256_blendv_ps(r, _mm256_setzero_ps(), _mm256_cmp_ps(x, neg3, _CMP_LE_OQ));
        _mm256_storeu_ps(dp + i, r);
    }
    const float gs = GradScalar ? gp[0] : 0.0f;
    for (; i < n; ++i) {
        const float x = xp[i];
        const float g = GradScalar ? gs : gp[i];
        dp[i] = x <= -3.0f ? 0.0f : (x < 3.0f ? g * (x / 3.0f + 0.5f) : g);
    }
}
#endif  // __x86_64__ || __i386__

Tensor hardswish_backward_kernel_impl(const Tensor& grad_output, const Tensor& self) {
    // Contiguous float32 pairs (and 0-stride scalar grad_output) answer in
    // parallel AVX2 sweeps.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    if (grad_output.dtype() == DType::Float32 && self.dtype() == DType::Float32 &&
        grad_output.numel() == self.numel() && vecunary::avx2_available()) {
        const int64_t n = grad_output.numel();
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()),
                                      grad_output.dtype(), grad_output.device());
        if (n == 0) return result;
        const bool grad_scalar = is_zero_stride_scalar(grad_output);
        Tensor g_c = grad_scalar ? grad_output : grad_output.contiguous();
        Tensor x_c = self.contiguous();
        const float* gp = g_c.data_ptr<float>();
        const float* xp = x_c.data_ptr<float>();
        float* dp = result.data_ptr<float>();
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
            if (grad_scalar) {
                hardswish_backward_f32_sweep<true>(gp, xp + begin, dp + begin, end - begin);
            } else {
                hardswish_backward_f32_sweep<false>(gp + begin, xp + begin, dp + begin, end - begin);
            }
        });
        return result;
    }
#endif  // __x86_64__ || __i386__
    //   d/dx [x * relu6(x + 3) / 6]:
    //   x <= -3 -> 0 ; -3 < x < 3 -> dy * (x/3 + 0.5) ; x >= 3 -> dy
    return activation_backward_kernel(grad_output, self,
        [](auto dy, auto x) {
            using M = decltype(x);
            if (x <= M(-3)) return M(0);
            if (x < M(3)) return dy * (x / M(3) + M(0.5));
            return dy;
        });
}

// d/dx [x * sigmoid(x)] = sigmoid * (1 + x * (1 - sigmoid)), with the sigmoid
// rebuilt from the saved input.
struct SiluBackward {
    template <typename T>
    inline T operator()(T dy, T x) const {
        using M = activation_math_t<T>;
        const M g = static_cast<M>(dy);
        const M v = static_cast<M>(x);
        const M s = M(1) / (M(1) + std::exp(-v));
        return static_cast<T>(g * s * (M(1) + v * (M(1) - s)));
    }
};

#if defined(__x86_64__) || defined(_M_X64)
namespace {

TP_TARGET_AVX2_FMA_INLINE
inline __m256 silu_bwd_vec_f32_fast(__m256 dy, __m256 x, __m256 one, __m256 signbit) {
    const __m256 den = _mm256_add_ps(one, vecunary::v_exp_f32_fast(_mm256_xor_ps(x, signbit)));
    const __m256 s = vecunary::v_rcp_nr_ps(den);
    // s * (1 + x * (1 - s))
    const __m256 deriv = _mm256_mul_ps(s, _mm256_fmadd_ps(x, _mm256_sub_ps(one, s), one));
    return _mm256_mul_ps(dy, deriv);
}

TP_TARGET_AVX2_FMA_INLINE
inline __m256 silu_bwd_vec_f32_safe(__m256 dy, __m256 x, __m256 one, __m256 signbit) {
    const __m256 den = _mm256_add_ps(one, vecunary::v_exp_f32(_mm256_xor_ps(x, signbit)));
    const __m256 s = _mm256_div_ps(one, den);
    const __m256 deriv = _mm256_mul_ps(s, _mm256_fmadd_ps(x, _mm256_sub_ps(one, s), one));
    return _mm256_mul_ps(dy, deriv);
}

template <bool GradScalar>
TP_TARGET_AVX2_FMA
void silu_bwd_f32_avx2(const float* dy, const float* x, float* dst, int64_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const __m256 lo = _mm256_set1_ps(-87.0f);
    const __m256 hi = _mm256_set1_ps(87.0f);
    const __m256 g0 = GradScalar ? _mm256_set1_ps(dy[0]) : _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8);
        const __m256 x2 = _mm256_loadu_ps(x + i + 16);
        const __m256 x3 = _mm256_loadu_ps(x + i + 24);
        const __m256 dy0 = GradScalar ? g0 : _mm256_loadu_ps(dy + i);
        const __m256 dy1 = GradScalar ? g0 : _mm256_loadu_ps(dy + i + 8);
        const __m256 dy2 = GradScalar ? g0 : _mm256_loadu_ps(dy + i + 16);
        const __m256 dy3 = GradScalar ? g0 : _mm256_loadu_ps(dy + i + 24);
        __m256 bad = _mm256_or_ps(
            _mm256_or_ps(_mm256_cmp_ps(x0, lo, _CMP_NGE_UQ), _mm256_cmp_ps(x0, hi, _CMP_NLE_UQ)),
            _mm256_or_ps(_mm256_cmp_ps(x1, lo, _CMP_NGE_UQ), _mm256_cmp_ps(x1, hi, _CMP_NLE_UQ)));
        bad = _mm256_or_ps(bad, _mm256_or_ps(
            _mm256_or_ps(_mm256_cmp_ps(x2, lo, _CMP_NGE_UQ), _mm256_cmp_ps(x2, hi, _CMP_NLE_UQ)),
            _mm256_or_ps(_mm256_cmp_ps(x3, lo, _CMP_NGE_UQ), _mm256_cmp_ps(x3, hi, _CMP_NLE_UQ))));
        if (_mm256_movemask_ps(bad) == 0) {
            _mm256_storeu_ps(dst + i,      silu_bwd_vec_f32_fast(dy0, x0, one, signbit));
            _mm256_storeu_ps(dst + i + 8,  silu_bwd_vec_f32_fast(dy1, x1, one, signbit));
            _mm256_storeu_ps(dst + i + 16, silu_bwd_vec_f32_fast(dy2, x2, one, signbit));
            _mm256_storeu_ps(dst + i + 24, silu_bwd_vec_f32_fast(dy3, x3, one, signbit));
        } else {
            _mm256_storeu_ps(dst + i,      silu_bwd_vec_f32_safe(dy0, x0, one, signbit));
            _mm256_storeu_ps(dst + i + 8,  silu_bwd_vec_f32_safe(dy1, x1, one, signbit));
            _mm256_storeu_ps(dst + i + 16, silu_bwd_vec_f32_safe(dy2, x2, one, signbit));
            _mm256_storeu_ps(dst + i + 24, silu_bwd_vec_f32_safe(dy3, x3, one, signbit));
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 dy0 = GradScalar ? g0 : _mm256_loadu_ps(dy + i);
        _mm256_storeu_ps(dst + i, silu_bwd_vec_f32_safe(dy0, x0, one, signbit));
    }
    const float gs = GradScalar ? dy[0] : 0.0f;
    for (; i < n; ++i) {
        const float g = GradScalar ? gs : dy[i];
        const float xv = x[i];
        const float s = 1.0f / (1.0f + std::exp(-xv));
        dst[i] = g * s * (1.0f + xv * (1.0f - s));
    }
}

template <bool GradScalar>
TP_TARGET_AVX2_FMA
void silu_bwd_f64_avx2(const double* dy, const double* x, double* dst, int64_t n) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d signbit = _mm256_set1_pd(-0.0);
    const __m256d g0 = GradScalar ? _mm256_set1_pd(dy[0]) : _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d x0 = _mm256_loadu_pd(x + i);
        const __m256d dy0 = GradScalar ? g0 : _mm256_loadu_pd(dy + i);
        const __m256d den = _mm256_add_pd(one, vecunary::v_exp_f64(_mm256_xor_pd(x0, signbit)));
        const __m256d s = _mm256_div_pd(one, den);
        const __m256d deriv = _mm256_mul_pd(s, _mm256_fmadd_pd(x0, _mm256_sub_pd(one, s), one));
        _mm256_storeu_pd(dst + i, _mm256_mul_pd(dy0, deriv));
    }
    const double gs = GradScalar ? dy[0] : 0.0;
    for (; i < n; ++i) {
        const double g = GradScalar ? gs : dy[i];
        const double xv = x[i];
        const double s = 1.0 / (1.0 + std::exp(-xv));
        dst[i] = g * s * (1.0 + xv * (1.0 - s));
    }
}

template <bool GradScalar>
TP_TARGET_AVX2_FMA
void silu_bwd_bf16_avx2(const uint16_t* dy, const uint16_t* x, uint16_t* dst, int64_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const float gs = GradScalar ? vecreduced::widen_bf16_one(dy[0]) : 0.0f;
    const __m256 g0 = _mm256_set1_ps(gs);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 dy0 = GradScalar ? g0 : vecreduced::widen_bf16_8(dy + i);
        const __m256 x0 = vecreduced::widen_bf16_8(x + i);
        vecreduced::store_bf16_8(dst + i, silu_bwd_vec_f32_safe(dy0, x0, one, signbit));
    }
    for (; i < n; ++i) {
        const float g = GradScalar ? gs : vecreduced::widen_bf16_one(dy[i]);
        const float xv = vecreduced::widen_bf16_one(x[i]);
        const float s = 1.0f / (1.0f + std::exp(-xv));
        dst[i] = vecreduced::narrow_bf16_one(g * s * (1.0f + xv * (1.0f - s)));
    }
}

template <bool GradScalar>
TP_TARGET_AVX2_FMA_F16C
void silu_bwd_f16_avx2(const uint16_t* dy, const uint16_t* x, uint16_t* dst, int64_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const float gs = GradScalar ? vecreduced::widen_one(dy[0]) : 0.0f;
    const __m256 g0 = _mm256_set1_ps(gs);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 dy0 = GradScalar ? g0 : vecreduced::widen8(dy + i);
        const __m256 x0 = vecreduced::widen8(x + i);
        vecreduced::lay_f16_8<false>(dst + i, silu_bwd_vec_f32_safe(dy0, x0, one, signbit));
    }
    for (; i < n; ++i) {
        const float g = GradScalar ? gs : vecreduced::widen_one(dy[i]);
        const float xv = vecreduced::widen_one(x[i]);
        const float s = 1.0f / (1.0f + std::exp(-xv));
        dst[i] = vecreduced::narrow_one(g * s * (1.0f + xv * (1.0f - s)));
    }
}

} // namespace
#endif

Tensor silu_backward_kernel_impl(const Tensor& grad_output, const Tensor& self) {
#if defined(__x86_64__) || defined(_M_X64)
    const DType dt = grad_output.dtype();
    const bool vec_dt =
        (dt == DType::Float32 || dt == DType::Float64 || dt == DType::BFloat16 ||
         (dt == DType::Float16 && vecreduced::f16c_available()));
    if (vec_dt && self.dtype() == dt && grad_output.numel() == self.numel() &&
        vecunary::avx2_available()) {
        const int64_t n = grad_output.numel();
        Tensor result = Tensor::empty(
            static_cast<std::vector<int64_t>>(grad_output.shape()), dt, grad_output.device());
        if (n == 0) return result;
        const bool grad_scalar = is_zero_stride_scalar(grad_output);
        Tensor g_c = grad_scalar ? grad_output : grad_output.contiguous();
        Tensor x_c = self.contiguous();
        if (dt == DType::Float32) {
            const float* gp = g_c.data_ptr<float>();
            const float* xp = x_c.data_ptr<float>();
            float* dp = result.data_ptr<float>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) silu_bwd_f32_avx2<true>(gp, xp + begin, dp + begin, end - begin);
                else silu_bwd_f32_avx2<false>(gp + begin, xp + begin, dp + begin, end - begin);
            });
        } else if (dt == DType::Float64) {
            const double* gp = g_c.data_ptr<double>();
            const double* xp = x_c.data_ptr<double>();
            double* dp = result.data_ptr<double>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) silu_bwd_f64_avx2<true>(gp, xp + begin, dp + begin, end - begin);
                else silu_bwd_f64_avx2<false>(gp + begin, xp + begin, dp + begin, end - begin);
            });
        } else if (dt == DType::BFloat16) {
            const uint16_t* gp = reinterpret_cast<const uint16_t*>(g_c.data_ptr<BFloat16>());
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_c.data_ptr<BFloat16>());
            uint16_t* dp = reinterpret_cast<uint16_t*>(result.data_ptr<BFloat16>());
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) silu_bwd_bf16_avx2<true>(gp, xp + begin, dp + begin, end - begin);
                else silu_bwd_bf16_avx2<false>(gp + begin, xp + begin, dp + begin, end - begin);
            });
        } else {
            const uint16_t* gp = reinterpret_cast<const uint16_t*>(g_c.data_ptr<Half>());
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_c.data_ptr<Half>());
            uint16_t* dp = reinterpret_cast<uint16_t*>(result.data_ptr<Half>());
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) silu_bwd_f16_avx2<true>(gp, xp + begin, dp + begin, end - begin);
                else silu_bwd_f16_avx2<false>(gp + begin, xp + begin, dp + begin, end - begin);
            });
        }
        return result;
    }
#endif
    return activation_backward_kernel(grad_output, self, SiluBackward{});
}

Tensor& silu_backward_grad_input_cpu(const Tensor& grad_output, const Tensor& self,
                                     Tensor& grad_input) {
    return activation_backward_out_kernel(
        grad_output, self, grad_input, "silu_backward",
        [](const Tensor& g, const Tensor& s) {
            return silu_backward_kernel_impl(g, s);
        },
        SiluBackward{}, /*refuse_a_cast=*/true);
}

// relu6(x + 3) / 6
static constexpr auto hardsigmoid_map = [](auto x) {
    using T = decltype(x);
    T xf = static_cast<T>(static_cast<activation_math_t<T>>(x));
    T v = xf + T(3);
    v = v < T(0) ? T(0) : (v > T(6) ? T(6) : v);
    return v / T(6);
};

Tensor hardsigmoid_kernel_impl(const Tensor& self) {
    reject_boolean_operand(self);
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 3);
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_actb(self, vecunary::VOp::Hardsigmoid);
    }
    return unary_float_op_kernel(self, hardsigmoid_map, vecunary::VOp::Hardsigmoid);
}

Tensor& hardsigmoid_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_strict_out_kernel(self, out, "hardsigmoid",
                                         hardsigmoid_kernel_impl, hardsigmoid_map,
                                         vecunary::VOp::Hardsigmoid);
}

// d/dx [relu6(x + 3) / 6]: the gradient arrives scaled by 1/6 strictly inside
// (-3, 3) and is stopped at either edge.
struct HardsigmoidBackward {
    template <typename T>
    inline T operator()(T dy, T x) const {
        using M = activation_math_t<T>;
        const M g = static_cast<M>(dy);
        const M v = static_cast<M>(x);
        return static_cast<T>(v <= M(-3) || v >= M(3) ? M(0) : g / M(6));
    }
};

// One sweep of the hardsigmoid gradient for contiguous float32 pairs: the
// open band (-3, 3) scales the gradient by 1/6 and the bounds steer to zero.
// The target attribute is what keeps the lane loop; the translation unit
// compiles without the ISA.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
template <bool GradScalar>
TP_TARGET_AVX2_FMA
static void hardsigmoid_backward_f32_sweep(const float* gp, const float* xp,
                                           float* dp, int64_t n) {
    const __m256 neg3 = _mm256_set1_ps(-3.0f);
    const __m256 pos3 = _mm256_set1_ps(3.0f);
    const __m256 sixth = _mm256_set1_ps(1.0f / 6.0f);
    const __m256 g0 = GradScalar ? _mm256_set1_ps(gp[0]) : _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(xp + i);
        const __m256 g = GradScalar ? g0 : _mm256_loadu_ps(gp + i);
        const __m256 inside = _mm256_and_ps(
            _mm256_cmp_ps(x, neg3, _CMP_GT_OQ),
            _mm256_cmp_ps(x, pos3, _CMP_LT_OQ));
        _mm256_storeu_ps(dp + i, _mm256_mul_ps(g, _mm256_and_ps(inside, sixth)));
    }
    const float gs = GradScalar ? gp[0] : 0.0f;
    for (; i < n; ++i) {
        const float x = xp[i];
        const float g = GradScalar ? gs : gp[i];
        dp[i] = (x <= -3.0f || x >= 3.0f) ? 0.0f : g / 6.0f;
    }
}
#endif  // __x86_64__ || __i386__

Tensor hardsigmoid_backward_kernel_impl(const Tensor& grad_output, const Tensor& self) {
    // Contiguous float32 pairs (and 0-stride scalar grad_output) answer in
    // parallel AVX2 sweeps; the open band scales the gradient by 1/6.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    if (grad_output.dtype() == DType::Float32 && self.dtype() == DType::Float32 &&
        grad_output.numel() == self.numel() && vecunary::avx2_available()) {
        const int64_t n = grad_output.numel();
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()),
                                      grad_output.dtype(), grad_output.device());
        if (n == 0) return result;
        const bool grad_scalar = is_zero_stride_scalar(grad_output);
        Tensor g_c = grad_scalar ? grad_output : grad_output.contiguous();
        Tensor x_c = self.contiguous();
        const float* gp = g_c.data_ptr<float>();
        const float* xp = x_c.data_ptr<float>();
        float* dp = result.data_ptr<float>();
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
            if (grad_scalar) {
                hardsigmoid_backward_f32_sweep<true>(gp, xp + begin, dp + begin, end - begin);
            } else {
                hardsigmoid_backward_f32_sweep<false>(gp + begin, xp + begin, dp + begin, end - begin);
            }
        });
        return result;
    }
#endif  // __x86_64__ || __i386__
    return activation_backward_kernel(grad_output, self, HardsigmoidBackward{});
}

Tensor& hardsigmoid_backward_grad_input_cpu(const Tensor& grad_output,
                                            const Tensor& self, Tensor& grad_input) {
    return activation_backward_out_kernel(
        grad_output, self, grad_input, "hardsigmoid_backward",
        [](const Tensor& g, const Tensor& s) {
            return hardsigmoid_backward_kernel_impl(g, s);
        },
        HardsigmoidBackward{}, /*refuse_a_cast=*/true);
}

// Below zero the element is scaled by the slope; at or above it the operand
// passes through.  The slope is read back through the element's own width.
struct LeakyAt {
    double slope;

    template <typename T>
    inline T operator()(T x) const {
        const T xf = static_cast<T>(static_cast<activation_math_t<T>>(x));
        return xf < T(0) ? static_cast<T>(slope) * xf : xf;
    }
};

Tensor leaky_relu_kernel_impl(const Tensor& self, const Scalar& negative_slope) {
    reject_boolean_operand(self);
    if (isQuantizedType(self.dtype())) return quantized::activation(self, 0, negative_slope.toDouble());

    double slope = negative_slope.toDouble();
    vecunary::VParams prm;
    prm.p0 = slope;
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_actb(self, vecunary::VOp::LeakyRelu, prm);
    }
    return unary_float_op_kernel(self, LeakyAt{slope}, vecunary::VOp::LeakyRelu, prm);
}

Tensor& leaky_relu_out_cpu(const Tensor& self, const Scalar& negative_slope,
                           Tensor& out) {
    const double slope = negative_slope.toDouble();
    // The slope carries a packet's negative half onto a grid of its own, so the
    // destination decides where the answer lands: it is requantized at the
    // destination's scale and offset and stored into the bytes it stands on.
    if (isQuantizedType(self.dtype())) {
        return quantized::activation_out(self, out, 0, slope);
    }
    vecunary::VParams prm;
    prm.p0 = slope;
    return unary_float_out_kernel(
        self, out, [slope](const Tensor& v) {
            return leaky_relu_kernel_impl(v, Scalar(slope));
        },
        LeakyAt{slope}, vecunary::VOp::LeakyRelu, prm);
}

// Below zero the incoming gradient is scaled by the slope; at or above it the
// gradient passes through.  The value the branch reads is the operand the caller
// saved, compared at the width the answer comes in.
struct LeakyBackwardAt {
    double slope;

    template <typename T>
    inline T operator()(T dy, T x) const {
        using M = activation_math_t<T>;
        const M g = static_cast<M>(dy);
        const M v = static_cast<M>(x);
        return static_cast<T>(v > M(0) ? g : g * static_cast<M>(slope));
    }
};

Tensor leaky_relu_backward_kernel_impl(const Tensor& grad_output, const Tensor& self, const Scalar& negative_slope, bool self_is_result) {
    (void)self_is_result; // out-of-place call always receives the input itself
    double slope = negative_slope.toDouble();
    return activation_backward_kernel(grad_output, self, LeakyBackwardAt{slope});
}

Tensor& leaky_relu_backward_grad_input_cpu(const Tensor& grad_output, const Tensor& self,
                                           const Scalar& negative_slope,
                                           bool self_is_result, Tensor& grad_input) {
    const double slope = negative_slope.toDouble();
    return activation_backward_out_kernel(
        grad_output, self, grad_input, "leaky_relu_backward",
        [slope, self_is_result](const Tensor& g, const Tensor& s) {
            return leaky_relu_backward_kernel_impl(g, s, Scalar(slope), self_is_result);
        },
        LeakyBackwardAt{slope}, /*refuse_a_cast=*/true);
}

//   a < 0 ? expm1(a * input_scale) * negcoef : a * poscoef
struct EluAt {
    double negcoef;
    double poscoef;
    double negiptcoef;

    template <typename T>
    inline T operator()(T x) const {
        using M = activation_math_t<T>;
        const T a = static_cast<T>(static_cast<M>(x));
        return a < T(0)
            ? static_cast<T>(std::expm1(static_cast<M>(a) * static_cast<M>(negiptcoef)) *
                             static_cast<M>(negcoef))
            : a * static_cast<T>(poscoef);
    }
};

Tensor elu_kernel_impl(const Tensor& self, const Scalar& alpha, const Scalar& scale, const Scalar& input_scale) {
    reject_boolean_operand(self);
    double negcoef = alpha.toDouble() * scale.toDouble();
    double poscoef = scale.toDouble();
    double negiptcoef = input_scale.toDouble();
    vecunary::VParams prm; // p0=alpha*scale, p1=scale, p2=input_scale
    prm.p0 = negcoef;
    prm.p1 = poscoef;
    prm.p2 = negiptcoef;
    if (self.dtype() == DType::Float32 && self.is_contiguous() &&
        self.device().is_cpu() && vecunary::vec_ready()) {
        return run_unary_f32_direct_actb(self, vecunary::VOp::Elu, prm);
    }
    return unary_float_op_kernel(self, EluAt{negcoef, poscoef, negiptcoef},
                                 vecunary::VOp::Elu, prm);
}

Tensor& elu_out_cpu(const Tensor& self, const Scalar& alpha, const Scalar& scale,
                    const Scalar& input_scale, Tensor& out) {
    // The three derived coefficients are what both spellings need; the
    // allocating one is asked through its own parameters, so those are kept
    // beside the derived values rather than rebuilt from them.
    const double alpha_in = alpha.toDouble();
    const double scale_in = scale.toDouble();
    const double input_scale_in = input_scale.toDouble();
    const double negcoef = alpha_in * scale_in;
    const double poscoef = scale_in;
    const double negiptcoef = input_scale_in;
    vecunary::VParams prm;
    prm.p0 = negcoef;
    prm.p1 = poscoef;
    prm.p2 = negiptcoef;
    return unary_float_out_kernel(
        self, out, [=](const Tensor& v) {
            return elu_kernel_impl(v, Scalar(alpha_in), Scalar(scale_in),
                                   Scalar(input_scale_in));
        },
        EluAt{negcoef, poscoef, negiptcoef}, vecunary::VOp::Elu, prm);
}

// The gradient of elu, read either from the input the forward was given or from
// the answer it left behind -- the two differ below zero, where the saved value
// is the scaled exponential rather than the raw input.
struct EluBackwardAt {
    double negcoef;
    double poscoef;
    double negiptcoef;
    bool is_result;

    template <typename T>
    inline T operator()(T dy, T b) const {
        using M = activation_math_t<T>;
        const M g = static_cast<M>(dy);
        const M v = static_cast<M>(b);
        return static_cast<T>(
            v <= M(0)
                ? (is_result ? g * static_cast<M>(negiptcoef) *
                                       (v + static_cast<M>(negcoef))
                             : g * static_cast<M>(negiptcoef) *
                                   static_cast<M>(negcoef) *
                                   std::exp(v * static_cast<M>(negiptcoef)))
                : g * static_cast<M>(poscoef));
    }
};

// One sweep of the default elu gradient for contiguous float32 pairs: the
// positive branch passes the gradient, the negative branch scales by the
// exponential.  The target attribute is what keeps the lane loop; the
// translation unit compiles without the ISA.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
TP_TARGET_AVX2_FMA
static void elu_backward_f32_sweep(const float* gp, const float* xp,
                                   float* dp, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(xp + i);
        const __m256 g = _mm256_loadu_ps(gp + i);
        const __m256 neg = _mm256_mul_ps(g, vecunary::v_exp_f32(x));
        _mm256_storeu_ps(dp + i, _mm256_blendv_ps(neg, g,
            _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ)));
    }
    for (; i < n; ++i) {
        dp[i] = xp[i] > 0.0f ? gp[i] : gp[i] * std::exp(xp[i]);
    }
}
#endif  // __x86_64__ || __i386__

Tensor elu_backward_kernel_impl(const Tensor& grad_output, const Scalar& alpha, const Scalar& scale, const Scalar& input_scale, bool is_result, const Tensor& self_or_result) {
    //   is_result: b <= 0 ? a*negiptcoef*(b + negcoef) : a*poscoef
    //   else:      b <= 0 ? a*negiptcoef*negcoef*exp(b*negiptcoef) : a*poscoef
    double negcoef = alpha.toDouble() * scale.toDouble();
    double poscoef = scale.toDouble();
    double negiptcoef = input_scale.toDouble();
    // The default spelling with a contiguous float32 pair answers in one
    // lane sweep; the lane exp matches libm to its last ulp.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    if (!is_result && negcoef == 1.0 && poscoef == 1.0 && negiptcoef == 1.0 &&
        vecunary::avx2_available() && vecunary::fma_available() &&
        grad_output.dtype() == DType::Float32 &&
        grad_output.is_contiguous() && self_or_result.is_contiguous() &&
        grad_output.numel() == self_or_result.numel()) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()),
                                      grad_output.dtype(), grad_output.device());
        elu_backward_f32_sweep(grad_output.data_ptr<float>(), self_or_result.data_ptr<float>(),
                               result.data_ptr<float>(), grad_output.numel());
        return result;
    }
#endif  // __x86_64__ || __i386__
    return activation_backward_kernel(grad_output, self_or_result,
                                      EluBackwardAt{negcoef, poscoef, negiptcoef,
                                                    is_result});
}

Tensor& elu_backward_grad_input_cpu(const Tensor& grad_output, const Scalar& alpha,
                                    const Scalar& scale, const Scalar& input_scale,
                                    bool is_result, const Tensor& self_or_result,
                                    Tensor& grad_input) {
    const double a = alpha.toDouble();
    const double sc = scale.toDouble();
    const double isc = input_scale.toDouble();
    return activation_backward_out_kernel(
        grad_output, self_or_result, grad_input, "elu_backward",
        [a, sc, isc, is_result](const Tensor& g, const Tensor& s) {
            return elu_backward_kernel_impl(g, Scalar(a), Scalar(sc), Scalar(isc),
                                            is_result, s);
        },
        EluBackwardAt{a * sc, sc, isc, is_result}, /*refuse_a_cast=*/true);
}

// x * tanh(softplus(x))
static constexpr auto mish_map = [](auto x) {
    using T = decltype(x);
    T xf = static_cast<T>(static_cast<activation_math_t<T>>(x));
    T sp = std::log(T(1) + std::exp(xf));
    return xf * std::tanh(sp);
};

Tensor mish_kernel_impl(const Tensor& self) {
    reject_boolean_operand(self);
    return unary_float_op_kernel(self, mish_map, vecunary::VOp::Mish);
}

Tensor& mish_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_out_kernel(self, out, mish_kernel_impl, mish_map,
                                  vecunary::VOp::Mish);
}

// One sweep of the mish gradient for contiguous float32 pairs.  softplus,
// tanh and sigmoid run in the lane helpers; tanh comes from sigmoid as
// 2*sigmoid(2z) - 1.  The target attribute is what keeps the lane loop; the
// translation unit compiles without the ISA.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
TP_TARGET_AVX2_FMA
static void mish_backward_f32_sweep(const float* gp, const float* xp,
                                    float* dp, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        // The whole chain runs in f64 lanes: the gradient is a difference of
        // near-equal terms for a wide band of x, and f32 rounding there
        // costs the answer most of its digits.
        const __m256d x0 = _mm256_cvtps_pd(_mm_loadu_ps(xp + i));
        const __m256d x1 = _mm256_cvtps_pd(_mm_loadu_ps(xp + i + 4));
        const __m256d beta = _mm256_set1_pd(1.0);
        const __m256d threshold = _mm256_set1_pd(20.0);
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256d sp0 = vecunary::v_softplus_f64(beta, threshold, x0);
        const __m256d sp1 = vecunary::v_softplus_f64(beta, threshold, x1);
        const __m256d t0 = vecunary::v_tanh_f64(sp0);
        const __m256d t1 = vecunary::v_tanh_f64(sp1);
        const __m256d sech0 = _mm256_sub_pd(one, _mm256_mul_pd(t0, t0));
        const __m256d sech1 = _mm256_sub_pd(one, _mm256_mul_pd(t1, t1));
        const __m256d g0 = _mm256_div_pd(one, _mm256_add_pd(
            one, vecunary::v_exp_f64(_mm256_sub_pd(_mm256_setzero_pd(), x0))));
        const __m256d g1 = _mm256_div_pd(one, _mm256_add_pd(
            one, vecunary::v_exp_f64(_mm256_sub_pd(_mm256_setzero_pd(), x1))));
        const __m256d inner0 = _mm256_fmadd_pd(
            _mm256_mul_pd(x0, sech0), g0, t0);
        const __m256d inner1 = _mm256_fmadd_pd(
            _mm256_mul_pd(x1, sech1), g1, t1);
        _mm_storeu_ps(dp + i, _mm256_cvtpd_ps(_mm256_mul_pd(
            _mm256_cvtps_pd(_mm_loadu_ps(gp + i)), inner0)));
        _mm_storeu_ps(dp + i + 4, _mm256_cvtpd_ps(_mm256_mul_pd(
            _mm256_cvtps_pd(_mm_loadu_ps(gp + i + 4)), inner1)));
    }
    for (; i < n; ++i) {
        const float x = xp[i];
        const float sp = std::log1p(std::exp(x));
        const float tanh_sp = std::tanh(sp);
        const float sech2 = 1.0f - tanh_sp * tanh_sp;
        const float gsp = 1.0f / (1.0f + std::exp(-x));
        dp[i] = gp[i] * (tanh_sp + x * sech2 * gsp);
    }
}
#endif  // __x86_64__ || __i386__

Tensor mish_backward_kernel_impl(const Tensor& grad_output, const Tensor& self) {
    // Contiguous float32 pairs answer in one lane sweep; the composite map
    // below falls back to scalar libm calls per element.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    if (vecunary::avx2_available() && vecunary::fma_available() &&
        grad_output.dtype() == DType::Float32 &&
        grad_output.is_contiguous() && self.is_contiguous() &&
        grad_output.numel() == self.numel()) {
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()),
                                      grad_output.dtype(), grad_output.device());
        mish_backward_f32_sweep(grad_output.data_ptr<float>(), self.data_ptr<float>(),
                                result.data_ptr<float>(), grad_output.numel());
        return result;
    }
#endif  // __x86_64__ || __i386__
    //   sp = log1p(exp(x)); tanh_sp = tanh(sp); sech2 = 1 - tanh_sp^2
    //   return dy * (tanh_sp + x * sech2 * sigmoid(x))
    return activation_backward_kernel(grad_output, self,
        [](auto dy, auto x) {
            using M = decltype(x);
            M sp = std::log1p(std::exp(x));
            M tanh_sp = std::tanh(sp);
            M sech2 = M(1) - tanh_sp * tanh_sp;
            M gsp = M(1) / (M(1) + std::exp(-x));
            return dy * (tanh_sp + x * sech2 * gsp);
        });
}

Tensor selu_kernel_impl(const Tensor& self) {
    reject_boolean_operand(self);
    //   lambda_ = 1.0507009873554804934193349852946
    //   alpha_  = 1.6732632423543772848170429916717
    constexpr double lambda_ = 1.0507009873554804934193349852946;
    constexpr double alpha_ = 1.6732632423543772848170429916717;
    return unary_float_op_kernel(self, [lambda_, alpha_](auto x) {
        using T = decltype(x);
        T a = static_cast<T>(static_cast<activation_math_t<T>>(x));
        return a > T(0) ? a * static_cast<T>(lambda_)
                        : static_cast<T>(alpha_ * lambda_) * std::expm1(a);
    }, vecunary::VOp::Selu);
}

Tensor celu_kernel_impl(const Tensor& self, const Scalar& alpha) {
    double a = alpha.toDouble();
    if (a == 0.0) {
        TP_THROW(RuntimeError, "ZeroDivisionError: alpha cannot be 0 for CELU");
    }
    // The negative branch is alpha * expm1(x / alpha): the same shape elu
    // evaluates, with scale 1 and input_scale 1/alpha.  Going through that
    // kernel keeps one expm1-based formula (a plain exp(x) - 1 underflows to
    // +0 for |x / alpha| below ~1e-16) and the vectorized loop.
    return elu_kernel_impl(self, alpha, Scalar(1.0), Scalar(1.0 / a));
}

//   beta_in * a > threshold ? a : log1p(exp(beta_in * a)) / beta_in
struct SoftplusAt {
    double beta;
    double threshold;

    template <typename T>
    inline T operator()(T x) const {
        using M = activation_math_t<T>;
        const T a = static_cast<T>(static_cast<M>(x));
        const T beta_in_t = static_cast<T>(beta);
        return a * beta_in_t > static_cast<T>(threshold)
            ? a
            : static_cast<T>(std::log1p(std::exp(static_cast<M>(a * beta_in_t))) / beta_in_t);
    }
};

Tensor softplus_kernel_impl(const Tensor& self, const Scalar& beta, const Scalar& threshold) {
    reject_boolean_operand(self);
    double beta_in = beta.toDouble();
    double threshold_in = threshold.toDouble();
    vecunary::VParams prm; // p0=beta_in, p1=threshold_in
    prm.p0 = beta_in;
    prm.p1 = threshold_in;
    return unary_float_op_kernel(self, SoftplusAt{beta_in, threshold_in},
                                 vecunary::VOp::Softplus, prm);
}

Tensor& softplus_out_cpu(const Tensor& self, const Scalar& beta,
                         const Scalar& threshold, Tensor& out) {
    const double beta_in = beta.toDouble();
    const double threshold_in = threshold.toDouble();
    vecunary::VParams prm;
    prm.p0 = beta_in;
    prm.p1 = threshold_in;
    return unary_float_out_kernel(
        self, out, [=](const Tensor& v) {
            return softplus_kernel_impl(v, Scalar(beta_in), Scalar(threshold_in));
        },
        SoftplusAt{beta_in, threshold_in}, vecunary::VOp::Softplus, prm);
}

// The gradient of softplus: above the threshold the forward passed the input
// straight through, so the gradient does too; below it the gradient is scaled by
// the sigmoid the forward's derivative is made of.
struct SoftplusBackwardAt {
    double beta;
    double threshold;

    template <typename T>
    inline T operator()(T dy, T a) const {
        using M = activation_math_t<T>;
        const M g = static_cast<M>(dy);
        const M v = static_cast<M>(a);
        return static_cast<T>(
            v * static_cast<M>(beta) > static_cast<M>(threshold)
                ? g
                : g * (M(1) / (M(1) + std::exp(-v * static_cast<M>(beta)))));
    }
};

Tensor softplus_backward_kernel_impl(const Tensor& grad_output, const Tensor& self, const Scalar& beta, const Scalar& threshold) {
    //   beta_in * a > threshold ? dy : dy * sigmoid(beta_in * a)
    double beta_in = beta.toDouble();
    double threshold_in = threshold.toDouble();
    return activation_backward_kernel(grad_output, self,
                                      SoftplusBackwardAt{beta_in, threshold_in});
}

Tensor& softplus_backward_grad_input_cpu(const Tensor& grad_output, const Tensor& self,
                                         const Scalar& beta, const Scalar& threshold,
                                         Tensor& grad_input) {
    const double beta_in = beta.toDouble();
    const double threshold_in = threshold.toDouble();
    return activation_backward_out_kernel(
        grad_output, self, grad_input, "softplus_backward",
        [beta_in, threshold_in](const Tensor& g, const Tensor& s) {
            return softplus_backward_kernel_impl(g, s, Scalar(beta_in),
                                                 Scalar(threshold_in));
        },
        SoftplusBackwardAt{beta_in, threshold_in}, /*refuse_a_cast=*/true);
}

// ---------------------------------------------------------------------------
// log_sigmoid: out = min(x, 0) - log1p(exp(-|x|)).  The branch split keeps
// exp() bounded for both large-positive and large-negative inputs.
// ---------------------------------------------------------------------------
static constexpr auto log_sigmoid_map = [](auto x) {
    using T = decltype(x);
    T z = std::min(x, static_cast<T>(0));
    return static_cast<T>(z - std::log1p(std::exp(-std::abs(x))));
};

Tensor log_sigmoid_kernel_impl(const Tensor& self) {
    reject_boolean_operand(self);
    return unary_float_op_kernel(self, log_sigmoid_map, vecunary::VOp::LogSigmoid);
}

Tensor& log_sigmoid_out_cpu(const Tensor& self, Tensor& out) {
    return unary_float_strict_out_kernel(self, out, "log_sigmoid",
                                         log_sigmoid_kernel_impl, log_sigmoid_map,
                                         vecunary::VOp::LogSigmoid);
}

Tensor log_sigmoid_backward_kernel_impl(const Tensor& grad_output, const Tensor& self) {
    //   grad * sigmoid(-x), branch-split so exp() never overflows:
    //     x >= 0: grad * exp(-x) / (1 + exp(-x))
    //     x <  0: grad / (1 + exp(x))
    // Computed in the storage dtype (f16/bf16 widen to float opmath) so that
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()),
                                  grad_output.dtype(), grad_output.device());
    const int64_t n = grad_output.numel();
    if (n == 0) return result;
    const Tensor gc = grad_output.contiguous();
    const Tensor sc = self.contiguous();
    #define LSIG_BWD_CASE(ctype, name) \
    case DType::name: { \
        const ctype* gp = gc.data_ptr<ctype>(); \
        const ctype* xp = sc.data_ptr<ctype>(); \
        ctype* yp = result.data_ptr<ctype>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) { \
                const ctype dy = gp[i]; \
                const ctype x = xp[i]; \
                yp[i] = x >= ctype(0) \
                    ? dy * (std::exp(-x) / (ctype(1) + std::exp(-x))) \
                    : dy / (ctype(1) + std::exp(x)); \
            } \
        }); \
        break; \
    }
    switch (grad_output.dtype()) {
        LSIG_BWD_CASE(float, Float32)
        LSIG_BWD_CASE(double, Float64)
        case DType::Float16:
        case DType::BFloat16: {
            if (grad_output.dtype() == DType::Float16) {
                const Half* gp = gc.data_ptr<Half>();
                const Half* xp = sc.data_ptr<Half>();
                Half* yp = result.data_ptr<Half>();
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    for (int64_t i = begin; i < end; ++i) {
                        const float dy = static_cast<float>(gp[i]);
                        const float x = static_cast<float>(xp[i]);
                        const float v = x >= 0.0f
                            ? dy * (std::exp(-x) / (1.0f + std::exp(-x)))
                            : dy / (1.0f + std::exp(x));
                        yp[i] = Half(v);
                    }
                });
            } else {
                const BFloat16* gp = gc.data_ptr<BFloat16>();
                const BFloat16* xp = sc.data_ptr<BFloat16>();
                BFloat16* yp = result.data_ptr<BFloat16>();
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    for (int64_t i = begin; i < end; ++i) {
                        const float dy = static_cast<float>(gp[i]);
                        const float x = static_cast<float>(xp[i]);
                        const float v = x >= 0.0f
                            ? dy * (std::exp(-x) / (1.0f + std::exp(-x)))
                            : dy / (1.0f + std::exp(x));
                        yp[i] = BFloat16(v);
                    }
                });
            }
            break;
        }
        default: TP_THROW(TypeError, "Unsupported dtype for log_sigmoid_backward");
    }
    #undef LSIG_BWD_CASE
    return result;
}

// ---------------------------------------------------------------------------
// negative elements by the (caller-provided) noise tensor, eval is leaky_relu
// TensorPlay kernels consume the noise the caller generated (nn.functional.rrelu
// draws it with rand), which keeps the kernel deterministic and RNG-free.
// ---------------------------------------------------------------------------
template <typename Func>
static Tensor binary_float_kernel(const Tensor& a, const Tensor& b, Func func) {
    if (a.shape() != b.shape())
        TP_THROW(RuntimeError, "rrelu_with_noise: expected noise to have the same shape as input");
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(a.shape()), a.dtype(), a.device());
    int64_t n = a.numel();
    if (n == 0) return result;
    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    #define RRELU_BIN_CASE(ctype, name) \
    case DType::name: { \
        const ctype* ap = ac.data_ptr<ctype>(); \
        const ctype* bp = bc.data_ptr<ctype>(); \
        ctype* yp = result.data_ptr<ctype>(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            for (int64_t i = begin; i < end; ++i) { \
                using M = activation_math_t<ctype>; \
                yp[i] = static_cast<ctype>(func(static_cast<M>(ap[i]), static_cast<M>(bp[i]))); \
            } \
        }); \
        break; \
    }
    switch (a.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(RRELU_BIN_CASE)
        default: TP_THROW(TypeError, "Unsupported dtype for rrelu_with_noise");
    }
    #undef RRELU_BIN_CASE
    return result;
}

Tensor rrelu_with_noise_backward_kernel_impl(const Tensor& grad_output, const Tensor& self, const Tensor& noise, const Scalar& lower, const Scalar& upper, bool training, bool self_is_result) {
    const double mean_slope = (lower.toDouble() + upper.toDouble()) / 2.0;
    // Training: the forward recorded each slope in noise (1 for positive
    // inputs), so the gradient is grad * noise.
    if (training) {
        if (grad_output.shape() != self.shape() || grad_output.shape() != noise.shape())
            TP_THROW(RuntimeError, "rrelu_with_noise_backward: shape mismatch");
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()),
                                      grad_output.dtype(), grad_output.device());
        const int64_t n = grad_output.numel();
        if (n == 0) return result;
        const Tensor gc = grad_output.contiguous();
        const Tensor nc = noise.contiguous();
        #define RRELU_TERN_CASE(ctype, name) \
        case DType::name: { \
            const ctype* gp = gc.data_ptr<ctype>(); \
            const ctype* np = nc.data_ptr<ctype>(); \
            ctype* yp = result.data_ptr<ctype>(); \
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
                for (int64_t i = begin; i < end; ++i) { \
                    using M = activation_math_t<ctype>; \
                    yp[i] = static_cast<ctype>( \
                        static_cast<M>(gp[i]) * static_cast<M>(np[i])); \
                } \
            }); \
            break; \
        }
        switch (grad_output.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(RRELU_TERN_CASE)
            default: TP_THROW(TypeError, "Unsupported dtype for rrelu_with_noise_backward");
        }
        #undef RRELU_TERN_CASE
        return result;
    }
    (void)self_is_result; // result > 0 iff self > 0 for a positive slope.
    // The leaky slope applies at zero as well (x > 0 passes through).
    return binary_float_kernel(grad_output, self, [mean_slope](auto dy, auto x) {
        using M = decltype(x);
        return x > M(0) ? dy : dy * static_cast<M>(mean_slope);
    });
}


TENSORPLAY_LIBRARY_IMPL(CPU, PointwiseActivationsB) {
    m.impl("silu_backward", silu_backward_kernel_impl);
    m.impl("silu_backward.grad_input", silu_backward_grad_input_cpu);
    m.impl("hardswish", hardswish_kernel_impl);
    m.impl("hardswish.out", hardswish_out_cpu);
    m.impl("hardswish_backward", hardswish_backward_kernel_impl);
    m.impl("hardsigmoid", hardsigmoid_kernel_impl);
    m.impl("hardsigmoid.out", hardsigmoid_out_cpu);
    m.impl("hardsigmoid_backward", hardsigmoid_backward_kernel_impl);
    m.impl("hardsigmoid_backward.grad_input", hardsigmoid_backward_grad_input_cpu);
    m.impl("leaky_relu", leaky_relu_kernel_impl);
    m.impl("leaky_relu.out", leaky_relu_out_cpu);
    m.impl("leaky_relu_backward", leaky_relu_backward_kernel_impl);
    m.impl("leaky_relu_backward.grad_input", leaky_relu_backward_grad_input_cpu);
    m.impl("elu", elu_kernel_impl);
    m.impl("elu.out", elu_out_cpu);
    m.impl("elu_backward", elu_backward_kernel_impl);
    m.impl("elu_backward.grad_input", elu_backward_grad_input_cpu);
    m.impl("selu", selu_kernel_impl);
    m.impl("celu", celu_kernel_impl);
    m.impl("mish", mish_kernel_impl);
    m.impl("mish.out", mish_out_cpu);
    m.impl("mish_backward", mish_backward_kernel_impl);
    m.impl("softplus", softplus_kernel_impl);
    m.impl("softplus.out", softplus_out_cpu);
    m.impl("softplus_backward", softplus_backward_kernel_impl);
    m.impl("softplus_backward.grad_input", softplus_backward_grad_input_cpu);
    m.impl("log_sigmoid", log_sigmoid_kernel_impl);
    m.impl("log_sigmoid.out", log_sigmoid_out_cpu);
    m.impl("log_sigmoid_backward", log_sigmoid_backward_kernel_impl);
    m.impl("rrelu_with_noise_backward", rrelu_with_noise_backward_kernel_impl);
}

} // namespace cpu
} // namespace tensorplay
