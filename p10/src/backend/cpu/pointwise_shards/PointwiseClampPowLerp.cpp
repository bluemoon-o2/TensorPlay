#include "backend/cpu/PointwiseKernelsCommon.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {

namespace {

static inline Tensor alloc_contiguous_cpu_cpl(const Tensor& like, DType dt) {
    const IntArrayRef sz = like.sizes();
    const size_t nbytes = static_cast<size_t>(like.numel()) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto out_impl = make_intrusive<TensorImpl>(
        std::move(storage),
        std::vector<int64_t>(sz.begin(), sz.end()),
        dt);
    return Tensor(std::move(out_impl));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void pow3_f32_avx512(const float* s, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512 x0 = _mm512_loadu_ps(s + i);
        const __m512 x1 = _mm512_loadu_ps(s + i + 16);
        const __m512 x2 = _mm512_loadu_ps(s + i + 32);
        const __m512 x3 = _mm512_loadu_ps(s + i + 48);
        const __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(x0, x0), x0);
        const __m512 y1 = _mm512_mul_ps(_mm512_mul_ps(x1, x1), x1);
        const __m512 y2 = _mm512_mul_ps(_mm512_mul_ps(x2, x2), x2);
        const __m512 y3 = _mm512_mul_ps(_mm512_mul_ps(x3, x3), x3);
        _mm512_storeu_ps(d + i,      y0);
        _mm512_storeu_ps(d + i + 16, y1);
        _mm512_storeu_ps(d + i + 32, y2);
        _mm512_storeu_ps(d + i + 48, y3);
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(s + i);
        _mm512_storeu_ps(d + i, _mm512_mul_ps(_mm512_mul_ps(x, x), x));
    }
    for (; i < n; ++i) { const float x = s[i]; d[i] = x * x * x; }
}

__attribute__((target("avx2"), noinline))
static void pow3_f32_avx2(const float* s, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 x0 = _mm256_loadu_ps(s + i);
        const __m256 x1 = _mm256_loadu_ps(s + i + 8);
        const __m256 x2 = _mm256_loadu_ps(s + i + 16);
        const __m256 x3 = _mm256_loadu_ps(s + i + 24);
        const __m256 y0 = _mm256_mul_ps(_mm256_mul_ps(x0, x0), x0);
        const __m256 y1 = _mm256_mul_ps(_mm256_mul_ps(x1, x1), x1);
        const __m256 y2 = _mm256_mul_ps(_mm256_mul_ps(x2, x2), x2);
        const __m256 y3 = _mm256_mul_ps(_mm256_mul_ps(x3, x3), x3);
        _mm256_storeu_ps(d + i,      y0);
        _mm256_storeu_ps(d + i + 8,  y1);
        _mm256_storeu_ps(d + i + 16, y2);
        _mm256_storeu_ps(d + i + 24, y3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(s + i);
        _mm256_storeu_ps(d + i, _mm256_mul_ps(_mm256_mul_ps(x, x), x));
    }
    for (; i < n; ++i) { const float x = s[i]; d[i] = x * x * x; }
}

__attribute__((target("avx512f"), noinline))
static void pow3_f64_avx512(const double* s, double* d, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512d x0 = _mm512_loadu_pd(s + i);
        const __m512d x1 = _mm512_loadu_pd(s + i + 8);
        const __m512d x2 = _mm512_loadu_pd(s + i + 16);
        const __m512d x3 = _mm512_loadu_pd(s + i + 24);
        const __m512d y0 = _mm512_mul_pd(_mm512_mul_pd(x0, x0), x0);
        const __m512d y1 = _mm512_mul_pd(_mm512_mul_pd(x1, x1), x1);
        const __m512d y2 = _mm512_mul_pd(_mm512_mul_pd(x2, x2), x2);
        const __m512d y3 = _mm512_mul_pd(_mm512_mul_pd(x3, x3), x3);
        _mm512_storeu_pd(d + i,      y0);
        _mm512_storeu_pd(d + i + 8,  y1);
        _mm512_storeu_pd(d + i + 16, y2);
        _mm512_storeu_pd(d + i + 24, y3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m512d x = _mm512_loadu_pd(s + i);
        _mm512_storeu_pd(d + i, _mm512_mul_pd(_mm512_mul_pd(x, x), x));
    }
    for (; i < n; ++i) { const double x = s[i]; d[i] = x * x * x; }
}

__attribute__((target("avx2"), noinline))
static void pow3_f64_avx2(const double* s, double* d, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256d x0 = _mm256_loadu_pd(s + i);
        const __m256d x1 = _mm256_loadu_pd(s + i + 4);
        const __m256d x2 = _mm256_loadu_pd(s + i + 8);
        const __m256d x3 = _mm256_loadu_pd(s + i + 12);
        const __m256d y0 = _mm256_mul_pd(_mm256_mul_pd(x0, x0), x0);
        const __m256d y1 = _mm256_mul_pd(_mm256_mul_pd(x1, x1), x1);
        const __m256d y2 = _mm256_mul_pd(_mm256_mul_pd(x2, x2), x2);
        const __m256d y3 = _mm256_mul_pd(_mm256_mul_pd(x3, x3), x3);
        _mm256_storeu_pd(d + i,      y0);
        _mm256_storeu_pd(d + i + 4,  y1);
        _mm256_storeu_pd(d + i + 8,  y2);
        _mm256_storeu_pd(d + i + 12, y3);
    }
    for (; i + 4 <= n; i += 4) {
        const __m256d x = _mm256_loadu_pd(s + i);
        _mm256_storeu_pd(d + i, _mm256_mul_pd(_mm256_mul_pd(x, x), x));
    }
    for (; i < n; ++i) { const double x = s[i]; d[i] = x * x * x; }
}
#elif defined(__aarch64__)
__attribute__((noinline))
static void pow3_f32_neon(const float* s, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __builtin_prefetch(s + i + 64, 0, 1);
        const float32x4_t x0 = vld1q_f32(s + i);
        const float32x4_t x1 = vld1q_f32(s + i + 4);
        const float32x4_t x2 = vld1q_f32(s + i + 8);
        const float32x4_t x3 = vld1q_f32(s + i + 12);
        const float32x4_t y0 = vmulq_f32(vmulq_f32(x0, x0), x0);
        const float32x4_t y1 = vmulq_f32(vmulq_f32(x1, x1), x1);
        const float32x4_t y2 = vmulq_f32(vmulq_f32(x2, x2), x2);
        const float32x4_t y3 = vmulq_f32(vmulq_f32(x3, x3), x3);
        vst1q_f32(d + i,      y0);
        vst1q_f32(d + i + 4,  y1);
        vst1q_f32(d + i + 8,  y2);
        vst1q_f32(d + i + 12, y3);
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(s + i);
        vst1q_f32(d + i, vmulq_f32(vmulq_f32(x, x), x));
    }
    for (; i < n; ++i) { const float x = s[i]; d[i] = x * x * x; }
}

__attribute__((noinline))
static void pow3_f64_neon(const double* s, double* d, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float64x2_t x0 = vld1q_f64(s + i);
        const float64x2_t x1 = vld1q_f64(s + i + 2);
        const float64x2_t x2 = vld1q_f64(s + i + 4);
        const float64x2_t x3 = vld1q_f64(s + i + 6);
        const float64x2_t y0 = vmulq_f64(vmulq_f64(x0, x0), x0);
        const float64x2_t y1 = vmulq_f64(vmulq_f64(x1, x1), x1);
        const float64x2_t y2 = vmulq_f64(vmulq_f64(x2, x2), x2);
        const float64x2_t y3 = vmulq_f64(vmulq_f64(x3, x3), x3);
        vst1q_f64(d + i,     y0);
        vst1q_f64(d + i + 2, y1);
        vst1q_f64(d + i + 4, y2);
        vst1q_f64(d + i + 6, y3);
    }
    for (; i + 2 <= n; i += 2) {
        const float64x2_t x = vld1q_f64(s + i);
        vst1q_f64(d + i, vmulq_f64(vmulq_f64(x, x), x));
    }
    for (; i < n; ++i) { const double x = s[i]; d[i] = x * x * x; }
}
#endif

static inline Tensor run_pow_vop_f32_direct(const Tensor& self, vecunary::VOp op) {
    Tensor out = alloc_contiguous_cpu_cpl(self, DType::Float32);
    const int64_t n = self.numel();
    if (n == 0) return out;
    const float* s = self.data_ptr<float>();
    float* d = out.data_ptr<float>();
    if (n <= GRAIN_SIZE) {
        vecunary::run_f32(op, vecunary::VParams{}, s, d, 0, n);
    } else {
        parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
            vecunary::run_f32(op, vecunary::VParams{}, s, d, beg, end);
        });
    }
    return out;
}

static inline Tensor run_pow_vop_f64_direct(const Tensor& self, vecunary::VOp op) {
    Tensor out = alloc_contiguous_cpu_cpl(self, DType::Float64);
    const int64_t n = self.numel();
    if (n == 0) return out;
    const double* s = self.data_ptr<double>();
    double* d = out.data_ptr<double>();
    if (n <= GRAIN_SIZE) {
        vecunary::run_f64(op, vecunary::VParams{}, s, d, 0, n);
    } else {
        parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
            vecunary::run_f64(op, vecunary::VParams{}, s, d, beg, end);
        });
    }
    return out;
}

static inline Tensor run_pow3_f32_direct(const Tensor& self) {
    Tensor out = alloc_contiguous_cpu_cpl(self, DType::Float32);
    const int64_t n = self.numel();
    if (n == 0) return out;
    const float* s = self.data_ptr<float>();
    float* d = out.data_ptr<float>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use512 = vecunary::avx512_available();
    const bool use256 = !use512 && vecunary::avx2_available();
    if (use512 || use256) {
        if (n <= GRAIN_SIZE) {
            if (use512) pow3_f32_avx512(s, d, n);
            else pow3_f32_avx2(s, d, n);
        } else {
            parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
                if (use512) pow3_f32_avx512(s + beg, d + beg, end - beg);
                else pow3_f32_avx2(s + beg, d + beg, end - beg);
            });
        }
        return out;
    }
#elif defined(__aarch64__)
    if (n <= GRAIN_SIZE) {
        pow3_f32_neon(s, d, n);
    } else {
        parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
            pow3_f32_neon(s + beg, d + beg, end - beg);
        });
    }
    return out;
#endif
    parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
        for (int64_t i = beg; i < end; ++i) { const float x = s[i]; d[i] = x * x * x; }
    });
    return out;
}

static inline Tensor run_pow3_f64_direct(const Tensor& self) {
    Tensor out = alloc_contiguous_cpu_cpl(self, DType::Float64);
    const int64_t n = self.numel();
    if (n == 0) return out;
    const double* s = self.data_ptr<double>();
    double* d = out.data_ptr<double>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use512 = vecunary::avx512_available();
    const bool use256 = !use512 && vecunary::avx2_available();
    if (use512 || use256) {
        if (n <= GRAIN_SIZE) {
            if (use512) pow3_f64_avx512(s, d, n);
            else pow3_f64_avx2(s, d, n);
        } else {
            parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
                if (use512) pow3_f64_avx512(s + beg, d + beg, end - beg);
                else pow3_f64_avx2(s + beg, d + beg, end - beg);
            });
        }
        return out;
    }
#elif defined(__aarch64__)
    if (n <= GRAIN_SIZE) {
        pow3_f64_neon(s, d, n);
    } else {
        parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
            pow3_f64_neon(s + beg, d + beg, end - beg);
        });
    }
    return out;
#endif
    parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
        for (int64_t i = beg; i < end; ++i) { const double x = s[i]; d[i] = x * x * x; }
    });
    return out;
}

} // namespace

Tensor pow_scalar_kernel(const Tensor& self, const Scalar& exponent) {
    if (self.dtype() == DType::Bool) TP_THROW(TypeError, "pow is not supported for bool tensors");
    if (isComplexType(self.dtype()) || exponent.isComplex()) {
        // scalar both produce complex results.  Negative integer exponents
        // are fine over complex.
        DType base_dt = isComplexType(self.dtype())
            ? self.dtype()
            : (isFloatingType(self.dtype()) ? toComplexType(self.dtype())
                                            : DType::ComplexFloat);
        DType result_dtype = promoteTypes(base_dt,
            isComplexType(exponent.dtype()) ? exponent.dtype() : toComplexType(base_dt));
        Tensor base = self.to(result_dtype);
        if (!isComplexType(exponent.dtype())) {
            double ev = exponent.toDouble();
            if (ev == 0.5) return sqrt_kernel(base);
            if (ev == -0.5) return rsqrt_kernel(base);
            if (ev == 1.0) return base.clone();
            if (ev == 2.0) return square_kernel(base);
            if (ev == 3.0) return complex_unary_op_kernel(base, [](auto x) { return x * x * x; });
            return complex_unary_op_kernel(base, [ev](auto x) {
                using V = typename decltype(x)::value_type;
                return tensorplay::pow(x, static_cast<V>(ev));
            });
        }
        // Complex exponent: promote the scalar into the result dtype once.
        if (result_dtype == DType::ComplexDouble) {
            auto e = exponent.to<tensorplay::complex<double>>();
            return complex_unary_op_kernel(base, [e](auto x) {
                using V = typename decltype(x)::value_type;
                return tensorplay::pow(
                    x, tensorplay::complex<V>(static_cast<V>(e.real()), static_cast<V>(e.imag())));
            });
        }
        auto e = exponent.to<tensorplay::complex<float>>();
        return complex_unary_op_kernel(base, [e](auto x) {
            using V = typename decltype(x)::value_type;
            return tensorplay::pow(
                x, tensorplay::complex<V>(static_cast<V>(e.real()), static_cast<V>(e.imag())));
        });
    }
    if (isIntegralType(self.dtype()) && exponent.isIntegral() && exponent.to<int64_t>() < 0) {
        TP_THROW(RuntimeError, "Integers to negative integer powers are not allowed.");
    }
    // Direct contiguous CPU float32/float64 fast paths for the common algebraic
    // exponents: skip Tensor::empty dispatcher hop, Shape copy, and
    // unary_op_kernel layout checks.
    if (self.is_contiguous() && self.device().is_cpu() && vecunary::vec_ready()) {
        const DType dt = self.dtype();
        if (dt == DType::Float32) {
            const double ev = exponent.toDouble();
            if (ev == 2.0) return run_pow_vop_f32_direct(self, vecunary::VOp::Square);
            if (ev == 0.5) return run_pow_vop_f32_direct(self, vecunary::VOp::Sqrt);
            if (ev == -0.5) return run_pow_vop_f32_direct(self, vecunary::VOp::Rsqrt);
            if (ev == -1.0) return run_pow_vop_f32_direct(self, vecunary::VOp::Reciprocal);
            if (ev == 3.0) return run_pow3_f32_direct(self);
        } else if (dt == DType::Float64) {
            const double ev = exponent.toDouble();
            if (ev == 2.0) return run_pow_vop_f64_direct(self, vecunary::VOp::Square);
            if (ev == -1.0) return run_pow_vop_f64_direct(self, vecunary::VOp::Reciprocal);
            if (ev == 3.0) return run_pow3_f64_direct(self);
        }
    }
    if (exponent.isFloatingPoint()) {
        double exp_val = exponent.toDouble();
        if (exp_val == 0.5 && self.dtype() != DType::Float64) return sqrt_kernel(self);
        if (exp_val == -0.5 && self.dtype() != DType::Float64) return rsqrt_kernel(self);
        if (exp_val == 1.0) return self.clone();
        if (exp_val == 2.0) return square_kernel(self);
        if (exp_val == 3.0) {
            return unary_float_op_kernel(self, [](auto x) { using T = decltype(x); return x * x * x; });
        }
        return unary_float_op_kernel(self, [exp_val](auto x) { using T = decltype(x); return std::pow(x, static_cast<T>(exp_val)); });
    } else {
        int64_t exp_val = exponent.to<int64_t>();
        if (exp_val < 0) {
             return unary_float_op_kernel(self, [exp_val](auto x) { using T = decltype(x); return std::pow(x, static_cast<T>(static_cast<double>(exp_val))); });
        }
        // Small non-negative integer exponents reduce to cheap elementwise
        // forms instead of the per-element square-and-multiply loop.
        if (exp_val == 0) {
            Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
            return result.fill_(Scalar(1));
        }
        if (exp_val == 1) return self.clone();
        if (exp_val == 2) return square_kernel(self);
        if (exp_val == 3) {
            return unary_op_kernel(self, [](auto x) { using T = decltype(x); return x * x * x; });
        }
        return unary_op_kernel(self, [exp_val](auto x) {
             using T = decltype(x);
             T base = x;
             T acc = static_cast<T>(1);
             int64_t e = exp_val;
             while (e > 0) {
                 if (e & 1) acc = acc * base;
                 e >>= 1;
                 if (e) base = base * base;
             }
             return acc;
        });
    }
}



// The angle of a real number: zero at or above zero, pi below it, NaN stays NaN.
static constexpr auto angle_real_map = [](auto x) {
    if (x != x) return static_cast<double>(x);
    if (x >= 0) return 0.0;
    return 3.14159265358979323846;
};

namespace {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void angle_real_f32_avx512(const float* s, float* d, int64_t n) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 vpi = _mm512_set1_ps(3.14159265358979323846f);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(s);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(d);
    const bool disjoint = n <= 0 || ((d0 >= s0) ? (d0 - s0) : (s0 - d0)) >=
                                    static_cast<uintptr_t>(n) * sizeof(float);
    const uintptr_t delta4k = (d0 - s0) & 4095u;
    const bool backward = disjoint && (delta4k > 0u && delta4k < 2048u);
    const int64_t n64 = n & ~int64_t(63);
    const int64_t step = backward ? -64 : 64;
    int64_t idx = backward ? (n64 - 64) : 0;
    for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
        __m512 x0 = _mm512_loadu_ps(s + idx);
        __m512 x1 = _mm512_loadu_ps(s + idx + 16);
        __m512 x2 = _mm512_loadu_ps(s + idx + 32);
        __m512 x3 = _mm512_loadu_ps(s + idx + 48);
        asm("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));
        const __mmask16 u0 = _mm512_cmp_ps_mask(x0, x0, _CMP_UNORD_Q);
        const __mmask16 u1 = _mm512_cmp_ps_mask(x1, x1, _CMP_UNORD_Q);
        const __mmask16 u2 = _mm512_cmp_ps_mask(x2, x2, _CMP_UNORD_Q);
        const __mmask16 u3 = _mm512_cmp_ps_mask(x3, x3, _CMP_UNORD_Q);
        __m512 r0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x0, zero, _CMP_LT_OQ), vpi);
        __m512 r1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x1, zero, _CMP_LT_OQ), vpi);
        __m512 r2 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x2, zero, _CMP_LT_OQ), vpi);
        __m512 r3 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x3, zero, _CMP_LT_OQ), vpi);
        if (__builtin_expect((u0 | u1 | u2 | u3) != 0, 0)) {
            r0 = _mm512_mask_mov_ps(r0, u0, x0);
            r1 = _mm512_mask_mov_ps(r1, u1, x1);
            r2 = _mm512_mask_mov_ps(r2, u2, x2);
            r3 = _mm512_mask_mov_ps(r3, u3, x3);
        }
        _mm512_storeu_ps(d + idx,      r0);
        _mm512_storeu_ps(d + idx + 16, r1);
        _mm512_storeu_ps(d + idx + 32, r2);
        _mm512_storeu_ps(d + idx + 48, r3);
    }
    int64_t i = n64;
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(s + i);
        const __m512 r = _mm512_mask_mov_ps(_mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x, zero, _CMP_LT_OQ), vpi),
                                            _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), x);
        _mm512_storeu_ps(d + i, r);
    }
    for (; i < n; ++i) {
        const float x = s[i];
        d[i] = (x != x) ? x : (x < 0.0f ? 3.14159265358979323846f : 0.0f);
    }
}

__attribute__((target("avx2"), noinline))
static void angle_real_f32_avx2(const float* s, float* d, int64_t n) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 vpi = _mm256_set1_ps(3.14159265358979323846f);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(s);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(d);
    const bool disjoint = n <= 0 || ((d0 >= s0) ? (d0 - s0) : (s0 - d0)) >=
                                    static_cast<uintptr_t>(n) * sizeof(float);
    const uintptr_t delta4k = (d0 - s0) & 4095u;
    const bool backward = disjoint && (delta4k > 0u && delta4k < 2048u);
    const int64_t n32 = n & ~int64_t(31);
    const int64_t step = backward ? -32 : 32;
    int64_t idx = backward ? (n32 - 32) : 0;
    for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {
        __m256 x0 = _mm256_loadu_ps(s + idx);
        __m256 x1 = _mm256_loadu_ps(s + idx + 8);
        __m256 x2 = _mm256_loadu_ps(s + idx + 16);
        __m256 x3 = _mm256_loadu_ps(s + idx + 24);
        asm("" : "+x"(x0), "+x"(x1), "+x"(x2), "+x"(x3));
        const __m256 r0 = _mm256_or_ps(_mm256_and_ps(_mm256_cmp_ps(x0, zero, _CMP_LT_OQ), vpi),
                                       _mm256_and_ps(_mm256_cmp_ps(x0, x0, _CMP_UNORD_Q), x0));
        const __m256 r1 = _mm256_or_ps(_mm256_and_ps(_mm256_cmp_ps(x1, zero, _CMP_LT_OQ), vpi),
                                       _mm256_and_ps(_mm256_cmp_ps(x1, x1, _CMP_UNORD_Q), x1));
        const __m256 r2 = _mm256_or_ps(_mm256_and_ps(_mm256_cmp_ps(x2, zero, _CMP_LT_OQ), vpi),
                                       _mm256_and_ps(_mm256_cmp_ps(x2, x2, _CMP_UNORD_Q), x2));
        const __m256 r3 = _mm256_or_ps(_mm256_and_ps(_mm256_cmp_ps(x3, zero, _CMP_LT_OQ), vpi),
                                       _mm256_and_ps(_mm256_cmp_ps(x3, x3, _CMP_UNORD_Q), x3));
        _mm256_storeu_ps(d + idx,      r0);
        _mm256_storeu_ps(d + idx + 8,  r1);
        _mm256_storeu_ps(d + idx + 16, r2);
        _mm256_storeu_ps(d + idx + 24, r3);
    }
    int64_t i = n32;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(s + i);
        _mm256_storeu_ps(d + i, _mm256_or_ps(_mm256_and_ps(_mm256_cmp_ps(x, zero, _CMP_LT_OQ), vpi),
                                             _mm256_and_ps(_mm256_cmp_ps(x, x, _CMP_UNORD_Q), x)));
    }
    for (; i < n; ++i) {
        const float x = s[i];
        d[i] = (x != x) ? x : (x < 0.0f ? 3.14159265358979323846f : 0.0f);
    }
}

__attribute__((target("avx512f"), noinline))
static void angle_real_f64_avx512(const double* s, double* d, int64_t n) {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d vpi = _mm512_set1_pd(3.14159265358979323846);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512d x0 = _mm512_loadu_pd(s + i);
        const __m512d x1 = _mm512_loadu_pd(s + i + 8);
        const __m512d x2 = _mm512_loadu_pd(s + i + 16);
        const __m512d x3 = _mm512_loadu_pd(s + i + 24);
        const __m512d r0 = _mm512_mask_mov_pd(_mm512_maskz_mov_pd(_mm512_cmp_pd_mask(x0, zero, _CMP_LT_OQ), vpi),
                                              _mm512_cmp_pd_mask(x0, x0, _CMP_UNORD_Q), x0);
        const __m512d r1 = _mm512_mask_mov_pd(_mm512_maskz_mov_pd(_mm512_cmp_pd_mask(x1, zero, _CMP_LT_OQ), vpi),
                                              _mm512_cmp_pd_mask(x1, x1, _CMP_UNORD_Q), x1);
        const __m512d r2 = _mm512_mask_mov_pd(_mm512_maskz_mov_pd(_mm512_cmp_pd_mask(x2, zero, _CMP_LT_OQ), vpi),
                                              _mm512_cmp_pd_mask(x2, x2, _CMP_UNORD_Q), x2);
        const __m512d r3 = _mm512_mask_mov_pd(_mm512_maskz_mov_pd(_mm512_cmp_pd_mask(x3, zero, _CMP_LT_OQ), vpi),
                                              _mm512_cmp_pd_mask(x3, x3, _CMP_UNORD_Q), x3);
        _mm512_storeu_pd(d + i,      r0);
        _mm512_storeu_pd(d + i + 8,  r1);
        _mm512_storeu_pd(d + i + 16, r2);
        _mm512_storeu_pd(d + i + 24, r3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m512d x = _mm512_loadu_pd(s + i);
        const __m512d r = _mm512_mask_mov_pd(_mm512_maskz_mov_pd(_mm512_cmp_pd_mask(x, zero, _CMP_LT_OQ), vpi),
                                             _mm512_cmp_pd_mask(x, x, _CMP_UNORD_Q), x);
        _mm512_storeu_pd(d + i, r);
    }
    for (; i < n; ++i) {
        const double x = s[i];
        d[i] = (x != x) ? x : (x < 0.0 ? 3.14159265358979323846 : 0.0);
    }
}

__attribute__((target("avx2"), noinline))
static void angle_real_f64_avx2(const double* s, double* d, int64_t n) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d vpi = _mm256_set1_pd(3.14159265358979323846);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256d x0 = _mm256_loadu_pd(s + i);
        const __m256d x1 = _mm256_loadu_pd(s + i + 4);
        const __m256d x2 = _mm256_loadu_pd(s + i + 8);
        const __m256d x3 = _mm256_loadu_pd(s + i + 12);
        const __m256d r0 = _mm256_or_pd(_mm256_and_pd(_mm256_cmp_pd(x0, zero, _CMP_LT_OQ), vpi),
                                        _mm256_and_pd(_mm256_cmp_pd(x0, x0, _CMP_UNORD_Q), x0));
        const __m256d r1 = _mm256_or_pd(_mm256_and_pd(_mm256_cmp_pd(x1, zero, _CMP_LT_OQ), vpi),
                                        _mm256_and_pd(_mm256_cmp_pd(x1, x1, _CMP_UNORD_Q), x1));
        const __m256d r2 = _mm256_or_pd(_mm256_and_pd(_mm256_cmp_pd(x2, zero, _CMP_LT_OQ), vpi),
                                        _mm256_and_pd(_mm256_cmp_pd(x2, x2, _CMP_UNORD_Q), x2));
        const __m256d r3 = _mm256_or_pd(_mm256_and_pd(_mm256_cmp_pd(x3, zero, _CMP_LT_OQ), vpi),
                                        _mm256_and_pd(_mm256_cmp_pd(x3, x3, _CMP_UNORD_Q), x3));
        _mm256_storeu_pd(d + i,      r0);
        _mm256_storeu_pd(d + i + 4,  r1);
        _mm256_storeu_pd(d + i + 8,  r2);
        _mm256_storeu_pd(d + i + 12, r3);
    }
    for (; i + 4 <= n; i += 4) {
        const __m256d x = _mm256_loadu_pd(s + i);
        _mm256_storeu_pd(d + i, _mm256_or_pd(_mm256_and_pd(_mm256_cmp_pd(x, zero, _CMP_LT_OQ), vpi),
                                             _mm256_and_pd(_mm256_cmp_pd(x, x, _CMP_UNORD_Q), x)));
    }
    for (; i < n; ++i) {
        const double x = s[i];
        d[i] = (x != x) ? x : (x < 0.0 ? 3.14159265358979323846 : 0.0);
    }
}
#elif defined(__aarch64__)
__attribute__((noinline))
static void angle_real_f32_neon(const float* s, float* d, int64_t n) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const uint32x4_t vpi_u = vreinterpretq_u32_f32(vdupq_n_f32(3.14159265358979323846f));
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t x0 = vld1q_f32(s + i);
        const float32x4_t x1 = vld1q_f32(s + i + 4);
        const float32x4_t x2 = vld1q_f32(s + i + 8);
        const float32x4_t x3 = vld1q_f32(s + i + 12);
        const float32x4_t r0 = vbslq_f32(vceqq_f32(x0, x0), vreinterpretq_f32_u32(vandq_u32(vcltq_f32(x0, zero), vpi_u)), x0);
        const float32x4_t r1 = vbslq_f32(vceqq_f32(x1, x1), vreinterpretq_f32_u32(vandq_u32(vcltq_f32(x1, zero), vpi_u)), x1);
        const float32x4_t r2 = vbslq_f32(vceqq_f32(x2, x2), vreinterpretq_f32_u32(vandq_u32(vcltq_f32(x2, zero), vpi_u)), x2);
        const float32x4_t r3 = vbslq_f32(vceqq_f32(x3, x3), vreinterpretq_f32_u32(vandq_u32(vcltq_f32(x3, zero), vpi_u)), x3);
        vst1q_f32(d + i,      r0);
        vst1q_f32(d + i + 4,  r1);
        vst1q_f32(d + i + 8,  r2);
        vst1q_f32(d + i + 12, r3);
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(s + i);
        vst1q_f32(d + i, vbslq_f32(vceqq_f32(x, x), vreinterpretq_f32_u32(vandq_u32(vcltq_f32(x, zero), vpi_u)), x));
    }
    for (; i < n; ++i) {
        const float x = s[i];
        d[i] = (x != x) ? x : (x < 0.0f ? 3.14159265358979323846f : 0.0f);
    }
}

__attribute__((noinline))
static void angle_real_f64_neon(const double* s, double* d, int64_t n) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const uint64x2_t vpi_u = vreinterpretq_u64_f64(vdupq_n_f64(3.14159265358979323846));
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float64x2_t x0 = vld1q_f64(s + i);
        const float64x2_t x1 = vld1q_f64(s + i + 2);
        const float64x2_t x2 = vld1q_f64(s + i + 4);
        const float64x2_t x3 = vld1q_f64(s + i + 6);
        const float64x2_t r0 = vbslq_f64(vceqq_f64(x0, x0), vreinterpretq_f64_u64(vandq_u64(vcltq_f64(x0, zero), vpi_u)), x0);
        const float64x2_t r1 = vbslq_f64(vceqq_f64(x1, x1), vreinterpretq_f64_u64(vandq_u64(vcltq_f64(x1, zero), vpi_u)), x1);
        const float64x2_t r2 = vbslq_f64(vceqq_f64(x2, x2), vreinterpretq_f64_u64(vandq_u64(vcltq_f64(x2, zero), vpi_u)), x2);
        const float64x2_t r3 = vbslq_f64(vceqq_f64(x3, x3), vreinterpretq_f64_u64(vandq_u64(vcltq_f64(x3, zero), vpi_u)), x3);
        vst1q_f64(d + i,     r0);
        vst1q_f64(d + i + 2, r1);
        vst1q_f64(d + i + 4, r2);
        vst1q_f64(d + i + 6, r3);
    }
    for (; i + 2 <= n; i += 2) {
        const float64x2_t x = vld1q_f64(s + i);
        vst1q_f64(d + i, vbslq_f64(vceqq_f64(x, x), vreinterpretq_f64_u64(vandq_u64(vcltq_f64(x, zero), vpi_u)), x));
    }
    for (; i < n; ++i) {
        const double x = s[i];
        d[i] = (x != x) ? x : (x < 0.0 ? 3.14159265358979323846 : 0.0);
    }
}
#endif

static inline void run_angle_real_flat(const Tensor& self, Tensor& out) {
    const int64_t n = self.numel();
    if (n == 0) return;
    if (self.dtype() == DType::Float32) {
        const float* s = self.data_ptr<float>();
        float* d = out.data_ptr<float>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_512 = vecunary::avx512_available();
        const bool use_256 = !use_512 && vecunary::avx2_available();
        if (use_512 || use_256) {
            if (n <= kUnaryGrain) {
                if (use_512) angle_real_f32_avx512(s, d, n);
                else angle_real_f32_avx2(s, d, n);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
                    if (use_512) angle_real_f32_avx512(s + beg, d + beg, end - beg);
                    else angle_real_f32_avx2(s + beg, d + beg, end - beg);
                });
            }
            return;
        }
#elif defined(__aarch64__)
        if (n <= kUnaryGrain) {
            angle_real_f32_neon(s, d, n);
        } else {
            parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
                angle_real_f32_neon(s + beg, d + beg, end - beg);
            });
        }
        return;
#endif
        parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
            for (int64_t i = beg; i < end; ++i) {
                const float x = s[i];
                d[i] = (x != x) ? x : (x < 0.0f ? 3.14159265358979323846f : 0.0f);
            }
        });
    } else {
        const double* s = self.data_ptr<double>();
        double* d = out.data_ptr<double>();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_512 = vecunary::avx512_available();
        const bool use_256 = !use_512 && vecunary::avx2_available();
        if (use_512 || use_256) {
            if (n <= kUnaryGrain) {
                if (use_512) angle_real_f64_avx512(s, d, n);
                else angle_real_f64_avx2(s, d, n);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
                    if (use_512) angle_real_f64_avx512(s + beg, d + beg, end - beg);
                    else angle_real_f64_avx2(s + beg, d + beg, end - beg);
                });
            }
            return;
        }
#elif defined(__aarch64__)
        if (n <= kUnaryGrain) {
            angle_real_f64_neon(s, d, n);
        } else {
            parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
                angle_real_f64_neon(s + beg, d + beg, end - beg);
            });
        }
        return;
#endif
        parallel_for(0, n, kUnaryGrain, [&](int64_t beg, int64_t end) {
            for (int64_t i = beg; i < end; ++i) {
                const double x = s[i];
                d[i] = (x != x) ? x : (x < 0.0 ? 3.14159265358979323846 : 0.0);
            }
        });
    }
}

}  // namespace

Tensor angle_kernel(const Tensor& self) {
    reject_boolean_operand(self);
    const DType dt = self.dtype();
    if ((dt == DType::Float32 || dt == DType::Float64) &&
        self.is_contiguous() && self.device().is_cpu()) {
        Tensor out = alloc_contiguous_cpu_cpl(self, dt);
        run_angle_real_flat(self, out);
        return out;
    }
    if (isComplexType(dt)) {
        if ((self.dtype() == DType::ComplexFloat ||
             self.dtype() == DType::ComplexDouble) &&
            self.is_contiguous() && self.numel() > 0 &&
            veccomplex::avx2_available()) {
            Tensor out = Tensor::empty(
                static_cast<std::vector<int64_t>>(self.shape()),
                toRealValueType(self.dtype()), self.device());
            if (veccomplex::try_angle(self.data_ptr(), out.data_ptr(),
                                      self.numel(), self.dtype()))
                return out;
        }
        DType out_dtype = toRealValueType(self.dtype());
        Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), out_dtype, self.device());
        const int64_t n = self.numel();
        Tensor self_contig = self.contiguous();
        switch (self.dtype()) {
            case DType::ComplexHalf:
            case DType::BComplex32: {
                // Reduced complexes compute in float32.
                if (self.dtype() == DType::ComplexHalf) {
                    const tensorplay::complex<Half>* src =
                        reinterpret_cast<const tensorplay::complex<Half>*>(self_contig.data_ptr());
                    Half* dst = result.data_ptr<Half>();
                    parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                        for (int64_t i = begin; i < end; ++i) {
                            dst[i] = static_cast<Half>(std::atan2(
                                static_cast<float>(src[i].imag()),
                                static_cast<float>(src[i].real())));
                        }
                    });
                } else {
                    const tensorplay::complex<BFloat16>* src =
                        reinterpret_cast<const tensorplay::complex<BFloat16>*>(self_contig.data_ptr());
                    BFloat16* dst = result.data_ptr<BFloat16>();
                    parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                        for (int64_t i = begin; i < end; ++i) {
                            dst[i] = static_cast<BFloat16>(std::atan2(
                                static_cast<float>(src[i].imag()),
                                static_cast<float>(src[i].real())));
                        }
                    });
                }
                break;
            }
            case DType::ComplexFloat: {
                using c_t = tensorplay::complex<float>;
                const c_t* src = reinterpret_cast<const c_t*>(self_contig.data_ptr());
                float* dst = result.data_ptr<float>();
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    for (int64_t i = begin; i < end; ++i) {
                        dst[i] = std::atan2(src[i].imag(), src[i].real());
                    }
                });
                break;
            }
            case DType::ComplexDouble: {
                using c_t = tensorplay::complex<double>;
                const c_t* src = reinterpret_cast<const c_t*>(self_contig.data_ptr());
                double* dst = result.data_ptr<double>();
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                    for (int64_t i = begin; i < end; ++i) {
                        dst[i] = std::atan2(src[i].imag(), src[i].real());
                    }
                });
                break;
            }
            default: TP_THROW(TypeError, "angle: unsupported dtype");
        }
        return result;
    }
    // For real numbers, angle is 0 if >=0, pi if <0
    return unary_float_op_kernel(self, angle_real_map);
}

Tensor& angle_out_cpu(const Tensor& self, Tensor& out) {
    reject_boolean_operand(self);
    const DType dt = self.dtype();
    if ((dt == DType::Float32 || dt == DType::Float64) &&
        out.dtype() == dt && self.is_contiguous() && out.is_contiguous() &&
        self.device().is_cpu() && out.device().is_cpu() && self.sizes() == out.sizes()) {
        const size_t nbytes = static_cast<size_t>(self.numel()) * elementSize(dt);
        const auto ps = reinterpret_cast<uintptr_t>(self.data_ptr());
        const auto pd = reinterpret_cast<uintptr_t>(out.data_ptr());
        if (pd == ps || pd + nbytes <= ps || ps + nbytes <= pd) {
            run_angle_real_flat(self, out);
            return out;
        }
    }
    return unary_float_out_kernel(self, out, angle_kernel, angle_real_map,
                                  vecunary::VOp::None);
}

// --- Binary/Ternary Kernels ---

#if defined(__x86_64__)
namespace {
// The bound stays the first operand of max/min, so a NaN lane is returned
// unchanged exactly like the scalar tail.  4x unrolled to saturate AVX-512/AVX2
// load/store bandwidth on L2/L3-resident tensors.
__attribute__((target("avx512f"), noinline))
void clamp_f32_avx512(const float* src, float* dst, int64_t n,
                      float lo, float hi) {
    const __m512 vlo = _mm512_set1_ps(lo);
    const __m512 vhi = _mm512_set1_ps(hi);
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512 x0 = _mm512_loadu_ps(src + i);
        const __m512 x1 = _mm512_loadu_ps(src + i + 16);
        const __m512 x2 = _mm512_loadu_ps(src + i + 32);
        const __m512 x3 = _mm512_loadu_ps(src + i + 48);
        const __m512 y0 = _mm512_min_ps(vhi, _mm512_max_ps(vlo, x0));
        const __m512 y1 = _mm512_min_ps(vhi, _mm512_max_ps(vlo, x1));
        const __m512 y2 = _mm512_min_ps(vhi, _mm512_max_ps(vlo, x2));
        const __m512 y3 = _mm512_min_ps(vhi, _mm512_max_ps(vlo, x3));
        _mm512_storeu_ps(dst + i,      y0);
        _mm512_storeu_ps(dst + i + 16, y1);
        _mm512_storeu_ps(dst + i + 32, y2);
        _mm512_storeu_ps(dst + i + 48, y3);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(src + i);
        v = _mm512_max_ps(vlo, v);
        v = _mm512_min_ps(vhi, v);
        _mm512_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) {
        float v = src[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        dst[i] = v;
    }
}

__attribute__((target("avx512f"), noinline))
void clamp_f64_avx512(const double* src, double* dst, int64_t n,
                      double lo, double hi) {
    const __m512d vlo = _mm512_set1_pd(lo);
    const __m512d vhi = _mm512_set1_pd(hi);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512d x0 = _mm512_loadu_pd(src + i);
        const __m512d x1 = _mm512_loadu_pd(src + i + 8);
        const __m512d x2 = _mm512_loadu_pd(src + i + 16);
        const __m512d x3 = _mm512_loadu_pd(src + i + 24);
        const __m512d y0 = _mm512_min_pd(vhi, _mm512_max_pd(vlo, x0));
        const __m512d y1 = _mm512_min_pd(vhi, _mm512_max_pd(vlo, x1));
        const __m512d y2 = _mm512_min_pd(vhi, _mm512_max_pd(vlo, x2));
        const __m512d y3 = _mm512_min_pd(vhi, _mm512_max_pd(vlo, x3));
        _mm512_storeu_pd(dst + i,      y0);
        _mm512_storeu_pd(dst + i + 8,  y1);
        _mm512_storeu_pd(dst + i + 16, y2);
        _mm512_storeu_pd(dst + i + 24, y3);
    }
    for (; i + 8 <= n; i += 8) {
        __m512d v = _mm512_loadu_pd(src + i);
        v = _mm512_max_pd(vlo, v);
        v = _mm512_min_pd(vhi, v);
        _mm512_storeu_pd(dst + i, v);
    }
    for (; i < n; ++i) {
        double v = src[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        dst[i] = v;
    }
}

__attribute__((target("avx2"), noinline))
void clamp_f32_avx2(const float* src, float* dst, int64_t n,
                    float lo, float hi) {
    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vhi = _mm256_set1_ps(hi);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 x0 = _mm256_loadu_ps(src + i);
        const __m256 x1 = _mm256_loadu_ps(src + i + 8);
        const __m256 x2 = _mm256_loadu_ps(src + i + 16);
        const __m256 x3 = _mm256_loadu_ps(src + i + 24);
        const __m256 y0 = _mm256_min_ps(vhi, _mm256_max_ps(vlo, x0));
        const __m256 y1 = _mm256_min_ps(vhi, _mm256_max_ps(vlo, x1));
        const __m256 y2 = _mm256_min_ps(vhi, _mm256_max_ps(vlo, x2));
        const __m256 y3 = _mm256_min_ps(vhi, _mm256_max_ps(vlo, x3));
        _mm256_storeu_ps(dst + i,      y0);
        _mm256_storeu_ps(dst + i + 8,  y1);
        _mm256_storeu_ps(dst + i + 16, y2);
        _mm256_storeu_ps(dst + i + 24, y3);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(src + i);
        v = _mm256_max_ps(vlo, v);
        v = _mm256_min_ps(vhi, v);
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) {
        float v = src[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        dst[i] = v;
    }
}

__attribute__((target("avx2"), noinline))
void clamp_f64_avx2(const double* src, double* dst, int64_t n,
                    double lo, double hi) {
    const __m256d vlo = _mm256_set1_pd(lo);
    const __m256d vhi = _mm256_set1_pd(hi);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256d x0 = _mm256_loadu_pd(src + i);
        const __m256d x1 = _mm256_loadu_pd(src + i + 4);
        const __m256d x2 = _mm256_loadu_pd(src + i + 8);
        const __m256d x3 = _mm256_loadu_pd(src + i + 12);
        const __m256d y0 = _mm256_min_pd(vhi, _mm256_max_pd(vlo, x0));
        const __m256d y1 = _mm256_min_pd(vhi, _mm256_max_pd(vlo, x1));
        const __m256d y2 = _mm256_min_pd(vhi, _mm256_max_pd(vlo, x2));
        const __m256d y3 = _mm256_min_pd(vhi, _mm256_max_pd(vlo, x3));
        _mm256_storeu_pd(dst + i,      y0);
        _mm256_storeu_pd(dst + i + 4,  y1);
        _mm256_storeu_pd(dst + i + 8,  y2);
        _mm256_storeu_pd(dst + i + 12, y3);
    }
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(src + i);
        v = _mm256_max_pd(vlo, v);
        v = _mm256_min_pd(vhi, v);
        _mm256_storeu_pd(dst + i, v);
    }
    for (; i < n; ++i) {
        double v = src[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        dst[i] = v;
    }
}
} // namespace
#elif defined(__aarch64__)
namespace {
__attribute__((noinline))
void clamp_f32_neon(const float* s, float* d, int64_t n, float lo_f, float hi_f) {
    const float32x4_t vlo = vdupq_n_f32(lo_f);
    const float32x4_t vhi = vdupq_n_f32(hi_f);
    const float* sp = s;
    float* dp = d;
    const float* const end = s + (n & ~int64_t(15));
    const bool do_pf = (n > 131072) && ((d + n <= s) || (s + n <= d));
    for (; sp < end; sp += 16, dp += 16) {
        if (do_pf) __builtin_prefetch(sp + 128, 0, 1);
        const float32x4_t x0 = vld1q_f32(sp);
        const float32x4_t x1 = vld1q_f32(sp + 4);
        const float32x4_t x2 = vld1q_f32(sp + 8);
        const float32x4_t x3 = vld1q_f32(sp + 12);
        const float32x4_t y0 = vminq_f32(vmaxq_f32(x0, vlo), vhi);
        const float32x4_t y1 = vminq_f32(vmaxq_f32(x1, vlo), vhi);
        const float32x4_t y2 = vminq_f32(vmaxq_f32(x2, vlo), vhi);
        const float32x4_t y3 = vminq_f32(vmaxq_f32(x3, vlo), vhi);
        vst1q_f32(dp,      y0);
        vst1q_f32(dp + 4,  y1);
        vst1q_f32(dp + 8,  y2);
        vst1q_f32(dp + 12, y3);
    }
    int64_t i = static_cast<int64_t>(end - s);
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(d + i, vminq_f32(vmaxq_f32(vld1q_f32(s + i), vlo), vhi));
    }
    for (; i < n; ++i) {
        float v = s[i];
        if (v < lo_f) v = lo_f;
        if (v > hi_f) v = hi_f;
        d[i] = v;
    }
}

__attribute__((noinline))
void clamp_f64_neon(const double* s, double* d, int64_t n, double lo_d, double hi_d) {
    const float64x2_t vlo = vdupq_n_f64(lo_d);
    const float64x2_t vhi = vdupq_n_f64(hi_d);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float64x2_t x0 = vld1q_f64(s + i);
        const float64x2_t x1 = vld1q_f64(s + i + 2);
        const float64x2_t x2 = vld1q_f64(s + i + 4);
        const float64x2_t x3 = vld1q_f64(s + i + 6);
        const float64x2_t y0 = vminq_f64(vmaxq_f64(x0, vlo), vhi);
        const float64x2_t y1 = vminq_f64(vmaxq_f64(x1, vlo), vhi);
        const float64x2_t y2 = vminq_f64(vmaxq_f64(x2, vlo), vhi);
        const float64x2_t y3 = vminq_f64(vmaxq_f64(x3, vlo), vhi);
        vst1q_f64(d + i, y0);
        vst1q_f64(d + i + 2, y1);
        vst1q_f64(d + i + 4, y2);
        vst1q_f64(d + i + 6, y3);
    }
    for (; i + 2 <= n; i += 2) {
        vst1q_f64(d + i, vminq_f64(vmaxq_f64(vld1q_f64(s + i), vlo), vhi));
    }
    for (; i < n; ++i) {
        double v = s[i];
        if (v < lo_d) v = lo_d;
        if (v > hi_d) v = hi_d;
        d[i] = v;
    }
}
} // namespace
#endif

// Every branch below pairs element i of the source with element i of the
// destination, so the destination arrives already chosen: a fresh tensor for the
// functional form, the caller's own tensor for an out= or in-place call.
Tensor clamp_write(const Tensor& self, const std::optional<Scalar>& min,
                   const std::optional<Scalar>& max, Tensor result) {
    const int64_t n = self.numel();
    if (n == 0) return result;
    Tensor contig_buf;
    const Tensor& self_contig = self.is_contiguous() ? self : (contig_buf = self.contiguous());

#if defined(_M_X64)
    // The bounded pair is a tier chunk walk: vec::clamp is the same
    // min(max(lo, v), hi) the GCC clamp_f32_avx* bodies spell out, and a NaN
    // lane keeps its NaN through both compares.  It beats the local AVX2 strip
    // (8 lanes) because the tier body runs 16 lanes at a time and a 1M clamp
    // is L3-resident, so lanes -- not bytes -- decide the time.
    if (n > 0 &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        const double lo = min.has_value()
            ? min->toDouble() : -std::numeric_limits<double>::infinity();
        const double hi = max.has_value()
            ? max->toDouble() : std::numeric_limits<double>::infinity();
        const int dtype = static_cast<int>(self.dtype());
        if (self.dtype() == DType::Float32) {
            const float* src = self_contig.data_ptr<float>();
            float* dst = result.data_ptr<float>();
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                select_vec_stub(DeviceType::CPU, src + begin, nullptr,
                                dst + begin, end - begin, 0, lo, hi, dtype);
            });
        } else {
            const double* src = self_contig.data_ptr<double>();
            double* dst = result.data_ptr<double>();
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                select_vec_stub(DeviceType::CPU, src + begin, nullptr,
                                dst + begin, end - begin, 0, lo, hi, dtype);
            });
        }
        return result;
    }
#endif

#if defined(__x86_64__)
    if ((vecunary::avx512_available() || vecunary::avx2_available()) &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        const double lo = min.has_value()
            ? min->toDouble() : -std::numeric_limits<double>::infinity();
        const double hi = max.has_value()
            ? max->toDouble() : std::numeric_limits<double>::infinity();
        if (!std::isnan(lo) && !std::isnan(hi)) {
            const bool use512 = vecunary::avx512_available();
            if (self.dtype() == DType::Float32) {
                const float* src = self_contig.data_ptr<float>();
                float* dst = result.data_ptr<float>();
                const float lo_f = static_cast<float>(lo);
                const float hi_f = static_cast<float>(hi);
                if (n <= GRAIN_SIZE) {
                    if (use512) clamp_f32_avx512(src, dst, n, lo_f, hi_f);
                    else clamp_f32_avx2(src, dst, n, lo_f, hi_f);
                } else {
                    parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                        if (use512)
                            clamp_f32_avx512(src + begin, dst + begin, end - begin, lo_f, hi_f);
                        else
                            clamp_f32_avx2(src + begin, dst + begin, end - begin, lo_f, hi_f);
                    });
                }
            } else {
                const double* src = self_contig.data_ptr<double>();
                double* dst = result.data_ptr<double>();
                if (n <= GRAIN_SIZE) {
                    if (use512) clamp_f64_avx512(src, dst, n, lo, hi);
                    else clamp_f64_avx2(src, dst, n, lo, hi);
                } else {
                    parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                        if (use512)
                            clamp_f64_avx512(src + begin, dst + begin, end - begin, lo, hi);
                        else
                            clamp_f64_avx2(src + begin, dst + begin, end - begin, lo, hi);
                    });
                }
            }
            return result;
        }
    }
#elif defined(__aarch64__)
    if (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) {
        const double lo_d = min.has_value()
            ? min->toDouble() : -std::numeric_limits<double>::infinity();
        const double hi_d = max.has_value()
            ? max->toDouble() : std::numeric_limits<double>::infinity();
        if (!std::isnan(lo_d) && !std::isnan(hi_d)) {
            if (self.dtype() == DType::Float32) {
                const float* src = self_contig.data_ptr<float>();
                float* dst = result.data_ptr<float>();
                const float lo_f = static_cast<float>(lo_d);
                const float hi_f = static_cast<float>(hi_d);
                if (n <= GRAIN_SIZE) {
                    clamp_f32_neon(src, dst, n, lo_f, hi_f);
                } else {
                    parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                        clamp_f32_neon(src + begin, dst + begin, end - begin, lo_f, hi_f);
                    });
                }
            } else {
                const double* src = self_contig.data_ptr<double>();
                double* dst = result.data_ptr<double>();
                if (n <= GRAIN_SIZE) {
                    clamp_f64_neon(src, dst, n, lo_d, hi_d);
                } else {
                    parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                        clamp_f64_neon(src + begin, dst + begin, end - begin, lo_d, hi_d);
                    });
                }
            }
            return result;
        }
    }
#endif

    // A reduced storage chooses between three values that all live in its own
    // width, so each bound takes its storage value first -- the very compare the
    // per-element loop below makes -- and the chunk loops only select.  Nothing
    // is rounded, which leaves body, tail and fallback with no rounding rule to
    // disagree about.
    if (vecunary::vec_ready() &&
        (self.dtype() == DType::BFloat16 ||
         (self.dtype() == DType::Float16 && vecunary::f16c_available()))) {
        const bool bf16 = self.dtype() == DType::BFloat16;
        const double lo = min.has_value()
            ? (bf16 ? static_cast<double>(min->to<BFloat16>())
                    : static_cast<double>(min->to<Half>()))
            : -std::numeric_limits<double>::infinity();
        const double hi = max.has_value()
            ? (bf16 ? static_cast<double>(max->to<BFloat16>())
                    : static_cast<double>(max->to<Half>()))
            : std::numeric_limits<double>::infinity();
        // The chunk loops raise the floor and then lower the ceiling, so a pair
        // of bounds that is the other way round has to stay with the
        // per-element loop; otherwise a tail element would not match its own
        // vector.
        if (lo <= hi) {
            vecunary::VParams prm;
            prm.p0 = lo;
            prm.p1 = hi;
            if (bf16) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(
                    self_contig.data_ptr<BFloat16>());
                uint16_t* dst =
                    reinterpret_cast<uint16_t*>(result.data_ptr<BFloat16>());
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    vecunary::run_bf16(vecunary::VOp::Hardtanh, prm, src, dst,
                                       begin, end);
                });
            } else {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(
                    self_contig.data_ptr<Half>());
                uint16_t* dst =
                    reinterpret_cast<uint16_t*>(result.data_ptr<Half>());
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                    vecunary::run_f16(vecunary::VOp::Hardtanh, prm, src, dst,
                                      begin, end);
                });
            }
            return result;
        }
    }

    const bool has_min = min.has_value();
    const bool has_max = max.has_value();

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        const ctype* src = self_contig.data_ptr<ctype>(); \
        ctype* dst = result.data_ptr<ctype>(); \
        ctype min_val = has_min ? min->to<ctype>() : std::numeric_limits<ctype>::lowest(); \
        ctype max_val = has_max ? max->to<ctype>() : std::numeric_limits<ctype>::max(); \
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
        for(int64_t i=begin; i<end; ++i) { \
            ctype val = src[i]; \
            if (has_min && val < min_val) val = min_val; \
            if (has_max && val > max_val) val = max_val; \
            dst[i] = val; \
        } \
        }); \
        break; \
    }

    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(OP_CASE)
        default: TP_THROW(TypeError, "Unsupported dtype");
    }
    #undef OP_CASE
    return result;
}

// clamp(self, bound, nullopt); delegate to the same kernel here.
Tensor clamp_kernel(const Tensor& self, const std::optional<Scalar>& min,
                    const std::optional<Scalar>& max) {
    Tensor out = self.device().is_cpu()
        ? alloc_contiguous_cpu_cpl(self, self.dtype())
        : Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                        self.dtype(), self.device());
    return clamp_write(self, min, max, std::move(out));
}

Tensor clamp_min_kernel(const Tensor& self, const Scalar& min) {
    return clamp_kernel(self, min, std::nullopt);
}
Tensor clamp_max_kernel(const Tensor& self, const Scalar& max) {
    return clamp_kernel(self, std::nullopt, max);
}

// The destination-taking forms keep the clamp in one pass over the bytes it
// writes.  A destination that cannot be reached element for element -- a cast, a
// different shape, a view of the input's own block at another step -- is served
// by computing and handing the result over, as before.
//
// The pass makes its operand contiguous before walking it, so it pairs the
// operand's *logical* order with the destination's storage order: only a packed
// destination answers that, and a permutation the operand happens to carry is not
// enough.  That is a stricter judgement than the one the strided passes accept.
Tensor& clamp_out_kernel(const Tensor& self, const std::optional<Scalar>& min,
                         const std::optional<Scalar>& max, Tensor& out) {
    if (destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        clamp_write(self, min, max, out);
        return out;
    }
    return write_out(out, clamp_kernel(self, min, max));
}

Tensor& clamp_min_out_kernel(const Tensor& self, const Scalar& min,
                             Tensor& out) {
    return clamp_out_kernel(self, min, std::nullopt, out);
}

Tensor& clamp_max_out_kernel(const Tensor& self, const Scalar& max,
                             Tensor& out) {
    return clamp_out_kernel(self, std::nullopt, max, out);
}

Tensor& clip_out_cpu(const Tensor& self, const std::optional<Scalar>& min,
                     const std::optional<Scalar>& max, Tensor& out) {
    return clamp_out_kernel(self, min, max, out);
}

Tensor& clamp_min__kernel(Tensor& self, const Scalar& min) {
    if (destination_takes_flat(self, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        clamp_write(self, min, std::nullopt, self);
        return self;
    }
    self.copy_(clamp_kernel(self, min, std::nullopt));
    return self;
}
Tensor& clamp_max__kernel(Tensor& self, const Scalar& max) {
    if (destination_takes_flat(self, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self)) {
        clamp_write(self, std::nullopt, max, self);
        return self;
    }
    self.copy_(clamp_kernel(self, std::nullopt, max));
    return self;
}

#if defined(__x86_64__) || defined(_M_X64)
namespace {

template <bool GradScalar>
TP_TARGET_AVX2
void threshold_bwd_f32_avx2(const float* grad, const float* src, float* dst,
                            int64_t n, float thresh) {
    const __m256 vthr = _mm256_set1_ps(thresh);
    const __m256 g0 = GradScalar ? _mm256_set1_ps(grad[0]) : _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 m0 = _mm256_cmp_ps(_mm256_loadu_ps(src + i),      vthr, _CMP_LE_OQ);
        const __m256 m1 = _mm256_cmp_ps(_mm256_loadu_ps(src + i + 8),  vthr, _CMP_LE_OQ);
        const __m256 m2 = _mm256_cmp_ps(_mm256_loadu_ps(src + i + 16), vthr, _CMP_LE_OQ);
        const __m256 m3 = _mm256_cmp_ps(_mm256_loadu_ps(src + i + 24), vthr, _CMP_LE_OQ);
        _mm256_storeu_ps(dst + i,      _mm256_andnot_ps(m0, GradScalar ? g0 : _mm256_loadu_ps(grad + i)));
        _mm256_storeu_ps(dst + i + 8,  _mm256_andnot_ps(m1, GradScalar ? g0 : _mm256_loadu_ps(grad + i + 8)));
        _mm256_storeu_ps(dst + i + 16, _mm256_andnot_ps(m2, GradScalar ? g0 : _mm256_loadu_ps(grad + i + 16)));
        _mm256_storeu_ps(dst + i + 24, _mm256_andnot_ps(m3, GradScalar ? g0 : _mm256_loadu_ps(grad + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 m0 = _mm256_cmp_ps(_mm256_loadu_ps(src + i), vthr, _CMP_LE_OQ);
        _mm256_storeu_ps(dst + i, _mm256_andnot_ps(m0, GradScalar ? g0 : _mm256_loadu_ps(grad + i)));
    }
    const float gs = GradScalar ? grad[0] : 0.0f;
    for (; i < n; ++i) {
        dst[i] = (src[i] <= thresh) ? 0.0f : (GradScalar ? gs : grad[i]);
    }
}

template <bool GradScalar>
TP_TARGET_AVX2
void threshold_bwd_f64_avx2(const double* grad, const double* src, double* dst,
                            int64_t n, double thresh) {
    const __m256d vthr = _mm256_set1_pd(thresh);
    const __m256d g0 = GradScalar ? _mm256_set1_pd(grad[0]) : _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256d m0 = _mm256_cmp_pd(_mm256_loadu_pd(src + i),      vthr, _CMP_LE_OQ);
        const __m256d m1 = _mm256_cmp_pd(_mm256_loadu_pd(src + i + 4),  vthr, _CMP_LE_OQ);
        const __m256d m2 = _mm256_cmp_pd(_mm256_loadu_pd(src + i + 8),  vthr, _CMP_LE_OQ);
        const __m256d m3 = _mm256_cmp_pd(_mm256_loadu_pd(src + i + 12), vthr, _CMP_LE_OQ);
        _mm256_storeu_pd(dst + i,      _mm256_andnot_pd(m0, GradScalar ? g0 : _mm256_loadu_pd(grad + i)));
        _mm256_storeu_pd(dst + i + 4,  _mm256_andnot_pd(m1, GradScalar ? g0 : _mm256_loadu_pd(grad + i + 4)));
        _mm256_storeu_pd(dst + i + 8,  _mm256_andnot_pd(m2, GradScalar ? g0 : _mm256_loadu_pd(grad + i + 8)));
        _mm256_storeu_pd(dst + i + 12, _mm256_andnot_pd(m3, GradScalar ? g0 : _mm256_loadu_pd(grad + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        const __m256d m0 = _mm256_cmp_pd(_mm256_loadu_pd(src + i), vthr, _CMP_LE_OQ);
        _mm256_storeu_pd(dst + i, _mm256_andnot_pd(m0, GradScalar ? g0 : _mm256_loadu_pd(grad + i)));
    }
    const double gs = GradScalar ? grad[0] : 0.0;
    for (; i < n; ++i) {
        dst[i] = (src[i] <= thresh) ? 0.0 : (GradScalar ? gs : grad[i]);
    }
}

template <bool GradScalar>
TP_TARGET_AVX2
void threshold_bwd_bf16_avx2(const uint16_t* grad, const uint16_t* src, uint16_t* dst,
                             int64_t n, float thresh) {
    const __m256 vthr = _mm256_set1_ps(thresh);
    const float gs = GradScalar ? vecreduced::widen_bf16_one(grad[0]) : 0.0f;
    const __m256 g0 = _mm256_set1_ps(gs);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 m = _mm256_cmp_ps(vecreduced::widen_bf16_8(src + i), vthr, _CMP_LE_OQ);
        const __m256 g = GradScalar ? g0 : vecreduced::widen_bf16_8(grad + i);
        vecreduced::store_bf16_8(dst + i, _mm256_andnot_ps(m, g));
    }
    for (; i < n; ++i) {
        dst[i] = (vecreduced::widen_bf16_one(src[i]) <= thresh)
                     ? static_cast<uint16_t>(0)
                     : (GradScalar ? grad[0] : grad[i]);
    }
}

template <bool GradScalar>
TP_TARGET_AVX2_F16C
void threshold_bwd_f16_avx2(const uint16_t* grad, const uint16_t* src, uint16_t* dst,
                            int64_t n, float thresh) {
    const __m256 vthr = _mm256_set1_ps(thresh);
    const float gs = GradScalar ? vecreduced::widen_one(grad[0]) : 0.0f;
    const __m256 g0 = _mm256_set1_ps(gs);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 m = _mm256_cmp_ps(vecreduced::widen8(src + i), vthr, _CMP_LE_OQ);
        const __m256 g = GradScalar ? g0 : vecreduced::widen8(grad + i);
        vecreduced::lay_f16_8<false>(dst + i, _mm256_andnot_ps(m, g));
    }
    for (; i < n; ++i) {
        dst[i] = (vecreduced::widen_one(src[i]) <= thresh)
                     ? static_cast<uint16_t>(0)
                     : (GradScalar ? grad[0] : grad[i]);
    }
}

template <bool GradScalar>
TP_TARGET_AVX2
void clamp_bwd_f32_avx2(const float* grad, const float* src, float* dst, int64_t n,
                        bool has_min, float lo, bool has_max, float hi) {
    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vhi = _mm256_set1_ps(hi);
    const __m256 g0 = GradScalar ? _mm256_set1_ps(grad[0]) : _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        __m256 oob = _mm256_setzero_ps();
        if (has_min) oob = _mm256_cmp_ps(v, vlo, _CMP_LT_OQ);
        if (has_max) {
            const __m256 hi_m = _mm256_cmp_ps(v, vhi, _CMP_GT_OQ);
            oob = has_min ? _mm256_or_ps(oob, hi_m) : hi_m;
        }
        _mm256_storeu_ps(dst + i, _mm256_andnot_ps(oob, GradScalar ? g0 : _mm256_loadu_ps(grad + i)));
    }
    const float gs = GradScalar ? grad[0] : 0.0f;
    for (; i < n; ++i) {
        const float v = src[i];
        dst[i] = ((has_min && v < lo) || (has_max && v > hi)) ? 0.0f : (GradScalar ? gs : grad[i]);
    }
}

template <bool GradScalar>
TP_TARGET_AVX2
void clamp_bwd_f64_avx2(const double* grad, const double* src, double* dst, int64_t n,
                        bool has_min, double lo, bool has_max, double hi) {
    const __m256d vlo = _mm256_set1_pd(lo);
    const __m256d vhi = _mm256_set1_pd(hi);
    const __m256d g0 = GradScalar ? _mm256_set1_pd(grad[0]) : _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d v = _mm256_loadu_pd(src + i);
        __m256d oob = _mm256_setzero_pd();
        if (has_min) oob = _mm256_cmp_pd(v, vlo, _CMP_LT_OQ);
        if (has_max) {
            const __m256d hi_m = _mm256_cmp_pd(v, vhi, _CMP_GT_OQ);
            oob = has_min ? _mm256_or_pd(oob, hi_m) : hi_m;
        }
        _mm256_storeu_pd(dst + i, _mm256_andnot_pd(oob, GradScalar ? g0 : _mm256_loadu_pd(grad + i)));
    }
    const double gs = GradScalar ? grad[0] : 0.0;
    for (; i < n; ++i) {
        const double v = src[i];
        dst[i] = ((has_min && v < lo) || (has_max && v > hi)) ? 0.0 : (GradScalar ? gs : grad[i]);
    }
}

} // namespace
#endif

// Helper for clamp backward
Tensor clamp_backward_kernel(const Tensor& grad_output, const Tensor& self, const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()), grad_output.dtype(), grad_output.device());
    int64_t n = grad_output.numel();
    if (n == 0) return result;

    const bool grad_scalar = is_zero_stride_scalar(grad_output);
    Tensor self_contig = self.contiguous();
    Tensor grad_contig = grad_scalar ? grad_output : grad_output.contiguous();

#if defined(__x86_64__) || defined(_M_X64)
    if (vecunary::avx2_available() && self.dtype() == grad_output.dtype() &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        const bool has_min = min.has_value();
        const bool has_max = max.has_value();
        if (self.dtype() == DType::Float32) {
            const float* src = self_contig.data_ptr<float>();
            const float* grad = grad_contig.data_ptr<float>();
            float* dst = result.data_ptr<float>();
            const float lo = has_min ? min->to<float>() : 0.0f;
            const float hi = has_max ? max->to<float>() : 0.0f;
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) clamp_bwd_f32_avx2<true>(grad, src + begin, dst + begin, end - begin, has_min, lo, has_max, hi);
                else clamp_bwd_f32_avx2<false>(grad + begin, src + begin, dst + begin, end - begin, has_min, lo, has_max, hi);
            });
        } else {
            const double* src = self_contig.data_ptr<double>();
            const double* grad = grad_contig.data_ptr<double>();
            double* dst = result.data_ptr<double>();
            const double lo = has_min ? min->to<double>() : 0.0;
            const double hi = has_max ? max->to<double>() : 0.0;
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) clamp_bwd_f64_avx2<true>(grad, src + begin, dst + begin, end - begin, has_min, lo, has_max, hi);
                else clamp_bwd_f64_avx2<false>(grad + begin, src + begin, dst + begin, end - begin, has_min, lo, has_max, hi);
            });
        }
        return result;
    }
#endif

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        const ctype* src = self_contig.data_ptr<ctype>(); \
        const ctype* grad = grad_contig.data_ptr<ctype>(); \
        ctype* dst = result.data_ptr<ctype>(); \
        ctype min_val = min.has_value() ? min->to<ctype>() : std::numeric_limits<ctype>::lowest(); \
        ctype max_val = max.has_value() ? max->to<ctype>() : std::numeric_limits<ctype>::max(); \
        const ctype gs = grad_scalar ? grad[0] : ctype(0); \
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
        for(int64_t i = begin; i < end; ++i) { \
            ctype val = src[i]; \
            if ((min.has_value() && val < min_val) || (max.has_value() && val > max_val)) { \
                dst[i] = 0; \
            } else { \
                dst[i] = grad_scalar ? gs : grad[i]; \
            } \
        } \
        }); \
        break; \
    }

    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(OP_CASE)
        default: TP_THROW(TypeError, "Unsupported dtype");
    }
    #undef OP_CASE
    
    return result;
}

Tensor threshold_backward_kernel(const Tensor& grad_output, const Tensor& output, const Scalar& threshold) {
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(grad_output.shape()), grad_output.dtype(), grad_output.device());
    int64_t n = grad_output.numel();
    if (n == 0) return result;

    const bool grad_scalar = is_zero_stride_scalar(grad_output);
    Tensor output_contig = output.contiguous();
    Tensor grad_contig = grad_scalar ? grad_output : grad_output.contiguous();

#if defined(__x86_64__) || defined(_M_X64)
    if (vecunary::avx2_available() && output.dtype() == grad_output.dtype()) {
        const DType dt = output.dtype();
        if (dt == DType::Float32) {
            const float* src = output_contig.data_ptr<float>();
            const float* grad = grad_contig.data_ptr<float>();
            float* dst = result.data_ptr<float>();
            const float thresh = threshold.to<float>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) threshold_bwd_f32_avx2<true>(grad, src + begin, dst + begin, end - begin, thresh);
                else threshold_bwd_f32_avx2<false>(grad + begin, src + begin, dst + begin, end - begin, thresh);
            });
            return result;
        }
        if (dt == DType::Float64) {
            const double* src = output_contig.data_ptr<double>();
            const double* grad = grad_contig.data_ptr<double>();
            double* dst = result.data_ptr<double>();
            const double thresh = threshold.to<double>();
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) threshold_bwd_f64_avx2<true>(grad, src + begin, dst + begin, end - begin, thresh);
                else threshold_bwd_f64_avx2<false>(grad + begin, src + begin, dst + begin, end - begin, thresh);
            });
            return result;
        }
        if (dt == DType::BFloat16) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(output_contig.data_ptr<BFloat16>());
            const uint16_t* grad = reinterpret_cast<const uint16_t*>(grad_contig.data_ptr<BFloat16>());
            uint16_t* dst = reinterpret_cast<uint16_t*>(result.data_ptr<BFloat16>());
            const float thresh = static_cast<float>(threshold.to<BFloat16>());
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) threshold_bwd_bf16_avx2<true>(grad, src + begin, dst + begin, end - begin, thresh);
                else threshold_bwd_bf16_avx2<false>(grad + begin, src + begin, dst + begin, end - begin, thresh);
            });
            return result;
        }
        if (dt == DType::Float16 && vecreduced::f16c_available()) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(output_contig.data_ptr<Half>());
            const uint16_t* grad = reinterpret_cast<const uint16_t*>(grad_contig.data_ptr<Half>());
            uint16_t* dst = reinterpret_cast<uint16_t*>(result.data_ptr<Half>());
            const float thresh = static_cast<float>(threshold.to<Half>());
            parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) {
                if (grad_scalar) threshold_bwd_f16_avx2<true>(grad, src + begin, dst + begin, end - begin, thresh);
                else threshold_bwd_f16_avx2<false>(grad + begin, src + begin, dst + begin, end - begin, thresh);
            });
            return result;
        }
    }
#endif

    #define OP_CASE(ctype, name) \
    case DType::name: { \
        const ctype* src = output_contig.data_ptr<ctype>(); \
        const ctype* grad = grad_contig.data_ptr<ctype>(); \
        ctype* dst = result.data_ptr<ctype>(); \
        ctype thresh = threshold.to<ctype>(); \
        const ctype gs = grad_scalar ? grad[0] : ctype(0); \
        parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t end) { \
        for(int64_t i = begin; i < end; ++i) { \
            if (src[i] <= thresh) { \
                dst[i] = 0; \
            } else { \
                dst[i] = grad_scalar ? gs : grad[i]; \
            } \
        } \
        }); \
        break; \
    }

    switch (output.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(OP_CASE)
        default: TP_THROW(TypeError, "Unsupported dtype");
    }
    #undef OP_CASE
    
    return result;
}

// (max pass, exp+sum pass, write pass) instead of materializing 5 temporaries.
// Fast path: contiguous input, reduction over last dim. Fallback: composition.


inline DType wrapped_scalar_pair_dtype(DType tensor_dtype, DType scalar_dtype) {
    if (isFloatingOrComplexType(tensor_dtype)) return tensor_dtype;
    if (isComplexType(scalar_dtype)) return DType::ComplexFloat;
    if (isFloatingType(scalar_dtype)) return DType::Float32;
    return tensor_dtype;
}

#if defined(__x86_64__)
namespace {

// Runtime ISA gates; defined with the other x86 helpers further below.
bool pointwise_cpu_has_avx512();
bool pointwise_cpu_has_avx2();

// Vector power over dense same-shape operands.  libmvec-class u10 entries
// evaluate the whole vector at once; the scalar tail falls back to std::pow.
__attribute__((target("avx2,fma")))
void pow_tensor_f32_avx2(const float* base, const float* exp, float* out,
                         int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i,
                         tpsleef::pow(_mm256_loadu_ps(base + i),
                                      _mm256_loadu_ps(exp + i)));
    }
    for (; i < n; ++i) {
        out[i] = std::pow(base[i], exp[i]);
    }
}

__attribute__((target("avx2,fma")))
void pow_tensor_f64_avx2(const double* base, const double* exp, double* out,
                         int64_t n) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(out + i,
                         tpsleef::pow(_mm256_loadu_pd(base + i),
                                      _mm256_loadu_pd(exp + i)));
    }
    for (; i < n; ++i) {
        out[i] = std::pow(base[i], exp[i]);
    }
}

__attribute__((target("avx512f,fma")))
void pow_tensor_f32_avx512(const float* base, const float* exp, float* out,
                           int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(out + i,
                         tpsleef::pow(_mm512_loadu_ps(base + i),
                                      _mm512_loadu_ps(exp + i)));
    }
    for (; i < n; ++i) {
        out[i] = std::pow(base[i], exp[i]);
    }
}

__attribute__((target("avx512f,fma")))
void pow_tensor_f64_avx512(const double* base, const double* exp, double* out,
                           int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_pd(out + i,
                         tpsleef::pow(_mm512_loadu_pd(base + i),
                                      _mm512_loadu_pd(exp + i)));
    }
    for (; i < n; ++i) {
        out[i] = std::pow(base[i], exp[i]);
    }
}

template <typename T>
void pow_vec_contiguous(const T* base, const T* exp, T* out, int64_t n) {
#if defined(__x86_64__)
    if constexpr (std::is_same_v<T, float>) {
        if (pointwise_cpu_has_avx512()) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                pow_tensor_f32_avx512(base + b, exp + b, out + b, e - b);
            });
            return;
        }
        if (pointwise_cpu_has_avx2()) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                pow_tensor_f32_avx2(base + b, exp + b, out + b, e - b);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (pointwise_cpu_has_avx512()) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                pow_tensor_f64_avx512(base + b, exp + b, out + b, e - b);
            });
            return;
        }
        if (pointwise_cpu_has_avx2()) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                pow_tensor_f64_avx2(base + b, exp + b, out + b, e - b);
            });
            return;
        }
    }
#endif
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            out[i] = std::pow(base[i], exp[i]);
        }
    });
}

} // namespace
#endif

// Helper for pow (Tensor, Tensor)
Tensor pow_tensor_tensor_kernel(const Tensor& self, const Tensor& exponent) {
    std::vector<int64_t> out_shape = broadcast_shapes(self.sizes(), exponent.sizes());
    const bool self_wrapped =
        self.dim() == 0 && self.unsafeGetTensorImpl()->is_wrapped_number();
    const bool exp_wrapped =
        exponent.dim() == 0 && exponent.unsafeGetTensorImpl()->is_wrapped_number();
    DType result_dtype = promoteTypes(self.dtype(), exponent.dtype());
    if (self_wrapped != exp_wrapped) {
        result_dtype = self_wrapped
            ? wrapped_scalar_pair_dtype(exponent.dtype(), self.dtype())
            : wrapped_scalar_pair_dtype(self.dtype(), exponent.dtype());
    }

    Tensor result = Tensor::empty(out_shape, result_dtype, self.device());

    Tensor self_c = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
    Tensor exp_c = (exponent.dtype() == result_dtype) ? exponent : exponent.to(result_dtype);

    // The reduced widths are answered a vector of lanes at a time in single
    // precision: the operands widen, the power is answered there, and the
    // answer narrows once.
    if ((result_dtype == DType::Float16 || result_dtype == DType::BFloat16) &&
        pair_vector_takes(self_c, exp_c)) {
        return pair_math_alloc<vecbinary::BOp::Pow>(self_c, exp_c);
    }

    // Single vectorized pass when both operands are dense, share one shape
    // and stay in a vector-capable float dtype; anything else (broadcasting,
    // promotion, other dtypes) keeps the generic path below.
#if defined(__x86_64__)
    if (!isComplexType(result_dtype) &&
        (result_dtype == DType::Float32 || result_dtype == DType::Float64) &&
        self_c.dtype() == exp_c.dtype() &&
        self_c.is_contiguous() && exp_c.is_contiguous() &&
        self_c.sizes() == exp_c.sizes()) {
        const int64_t n = self_c.numel();
        if (result_dtype == DType::Float32) {
            pow_vec_contiguous<float>(self_c.data_ptr<float>(),
                                      exp_c.data_ptr<float>(),
                                      result.data_ptr<float>(), n);
        } else {
            pow_vec_contiguous<double>(self_c.data_ptr<double>(),
                                       exp_c.data_ptr<double>(),
                                       result.data_ptr<double>(), n);
        }
        return result;
    }
#endif

    if (isComplexType(result_dtype)) {
        // Reduced-width values compute in full precision before narrowing.
        if (result_dtype == DType::ComplexHalf || result_dtype == DType::BComplex32) {
            return pow_tensor_tensor_kernel(self.to(DType::ComplexFloat),
                                            exponent.to(DType::ComplexFloat))
                .to(result_dtype);
        }
        ti_apply_arith(result, self_c, exp_c,
            [](auto b, auto e) {
                using B = decltype(b);
                if constexpr (is_complex_type_v<B>) {
                    using V = typename B::value_type;
                    if constexpr (std::is_same_v<V, float> || std::is_same_v<V, double>) {
                        return tensorplay::pow(b, e);
                    } else {
                        using F = tensorplay::complex<float>;
                        const auto r =
                            tensorplay::pow(
                                F(static_cast<float>(b.real()), static_cast<float>(b.imag())),
                                F(static_cast<float>(e.real()), static_cast<float>(e.imag())));
                        return B(static_cast<V>(r.real()), static_cast<V>(r.imag()));
                    }
                } else {
                    return static_cast<B>(std::pow(static_cast<double>(b), static_cast<double>(e)));
                }
            });
        return result;
    }

    ti_apply_binary(result, self_c, exp_c,
        [](auto b, auto e) { return static_cast<decltype(b)>(std::pow(static_cast<double>(b), static_cast<double>(e))); });
    return result;
}

// Scalar-base power: a base of 1 short-circuits to ones, anything else
// wraps the scalar as a 0-dim tensor and reuses the Tensor_Tensor kernel.
Tensor pow_scalar_tensor_kernel(const Scalar& base, const Tensor& exponent) {
    const DType result_dtype = ops::result_type(base, exponent);
    if (!base.isComplex() && base.toDouble() == 1.0) {
        return Tensor::ones(static_cast<std::vector<int64_t>>(exponent.shape()),
                            result_dtype, exponent.device());
    }
    Tensor base_t = Tensor::full({}, base, result_dtype, exponent.device());
    Tensor exponent_cast = exponent.dtype() == result_dtype
        ? exponent : exponent.to(result_dtype);
    return pow_tensor_tensor_kernel(base_t, exponent_cast);
}

// Lerp implementations using composition
template <typename T, typename W>
inline T lerp_scalar_value(T self, T end, W weight) {
    using compute_t = std::conditional_t<
        std::is_same_v<T, double>, double, float>;
    const compute_t s = static_cast<compute_t>(self);
    const compute_t e = static_cast<compute_t>(end);
    const compute_t w = static_cast<compute_t>(weight);
    const compute_t value = std::abs(w) < compute_t(0.5)
        ? s + w * (e - s)
        : e - (e - s) * (compute_t(1) - w);
    return static_cast<T>(value);
}

inline bool lerp_same_shape(const Tensor& self, const Tensor& end) {
    if (self.dim() != end.dim()) return false;
    for (int64_t d = 0; d < self.dim(); ++d) {
        if (self.size(d) != end.size(d)) return false;
    }
    return true;
}

#if defined(__x86_64__)
namespace {

inline bool pointwise_cpu_has_avx512() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0 &&
                           __builtin_cpu_supports("fma") != 0;
    return ok;
}

inline bool pointwise_cpu_has_avx512_bf16() {
#if defined(TP_NO_AVX512BF16_ASM)
    return false;
#else
    static const bool ok = pointwise_cpu_has_avx512() &&
                           __builtin_cpu_supports("avx512bf16") != 0;
    return ok;
#endif
}

inline bool pointwise_cpu_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0 &&
                           __builtin_cpu_supports("fma") != 0;
    return ok;
}

inline bool pointwise_cpu_has_avx512dq() {
    static const bool ok = pointwise_cpu_has_avx512() &&
                           __builtin_cpu_supports("avx512dq") != 0;
    return ok;
}

__attribute__((target("avx512f,fma")))
void lerp_f32_avx512(const float* self, const float* end,
                     float* result, int64_t n, float weight) {
    const bool small = std::abs(weight) < 0.5f;
    const __m512 coeff = _mm512_set1_ps(small ? weight : (weight - 1.0f));
    const uintptr_t r0 = reinterpret_cast<uintptr_t>(result);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(self);
    const uintptr_t e0 = reinterpret_cast<uintptr_t>(end);
    const uintptr_t bytes = n > 0 ? static_cast<uintptr_t>(n) * sizeof(float) : 0u;
    const bool disjoint = (((r0 >= s0) ? (r0 - s0) : (s0 - r0)) >= bytes) &&
                          (((r0 >= e0) ? (r0 - e0) : (e0 - r0)) >= bytes);
    bool backward = false;
    if (disjoint && n >= 64) {
        const uintptr_t d1 = (r0 - s0) & 4095u;
        const uintptr_t d2 = (r0 - e0) & 4095u;
        const uintptr_t fwd_min = std::min(d1 ? d1 : uintptr_t(4096), d2 ? d2 : uintptr_t(4096));
        const uintptr_t bwd_min = std::min(d1 ? (uintptr_t(4096) - d1) : uintptr_t(4096),
                                           d2 ? (uintptr_t(4096) - d2) : uintptr_t(4096));
        backward = (bwd_min > fwd_min);
    }
    const int64_t n64 = n & ~int64_t(63);
    const int64_t step = backward ? -64 : 64;
    int64_t idx = backward ? (n64 - 64) : 0;
    if (small) {
        for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
            __m512 s0 = _mm512_loadu_ps(self + idx);
            __m512 e0 = _mm512_loadu_ps(end + idx);
            __m512 s1 = _mm512_loadu_ps(self + idx + 16);
            __m512 e1 = _mm512_loadu_ps(end + idx + 16);
            __m512 s2 = _mm512_loadu_ps(self + idx + 32);
            __m512 e2 = _mm512_loadu_ps(end + idx + 32);
            __m512 s3 = _mm512_loadu_ps(self + idx + 48);
            __m512 e3 = _mm512_loadu_ps(end + idx + 48);
            asm("" : "+v"(s0), "+v"(s1), "+v"(s2), "+v"(s3),
                     "+v"(e0), "+v"(e1), "+v"(e2), "+v"(e3));
            const __m512 r0 = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e0, s0), s0);
            const __m512 r1 = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e1, s1), s1);
            const __m512 r2 = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e2, s2), s2);
            const __m512 r3 = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e3, s3), s3);
            _mm512_storeu_ps(result + idx,      r0);
            _mm512_storeu_ps(result + idx + 16, r1);
            _mm512_storeu_ps(result + idx + 32, r2);
            _mm512_storeu_ps(result + idx + 48, r3);
        }
        int64_t i = n64;
        for (; i + 16 <= n; i += 16) {
            __m512 s = _mm512_loadu_ps(self + i);
            __m512 e = _mm512_loadu_ps(end + i);
            asm("" : "+v"(s), "+v"(e));
            _mm512_storeu_ps(result + i, _mm512_fmadd_ps(coeff, _mm512_sub_ps(e, s), s));
        }
        for (; i < n; ++i) result[i] = lerp_scalar_value(self[i], end[i], weight);
    } else {
        for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
            __m512 s0 = _mm512_loadu_ps(self + idx);
            __m512 e0 = _mm512_loadu_ps(end + idx);
            __m512 s1 = _mm512_loadu_ps(self + idx + 16);
            __m512 e1 = _mm512_loadu_ps(end + idx + 16);
            __m512 s2 = _mm512_loadu_ps(self + idx + 32);
            __m512 e2 = _mm512_loadu_ps(end + idx + 32);
            __m512 s3 = _mm512_loadu_ps(self + idx + 48);
            __m512 e3 = _mm512_loadu_ps(end + idx + 48);
            asm("" : "+v"(s0), "+v"(s1), "+v"(s2), "+v"(s3),
                     "+v"(e0), "+v"(e1), "+v"(e2), "+v"(e3));
            const __m512 r0 = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e0, s0), e0);
            const __m512 r1 = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e1, s1), e1);
            const __m512 r2 = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e2, s2), e2);
            const __m512 r3 = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e3, s3), e3);
            _mm512_storeu_ps(result + idx,      r0);
            _mm512_storeu_ps(result + idx + 16, r1);
            _mm512_storeu_ps(result + idx + 32, r2);
            _mm512_storeu_ps(result + idx + 48, r3);
        }
        int64_t i = n64;
        for (; i + 16 <= n; i += 16) {
            __m512 s = _mm512_loadu_ps(self + i);
            __m512 e = _mm512_loadu_ps(end + i);
            asm("" : "+v"(s), "+v"(e));
            _mm512_storeu_ps(result + i, _mm512_fmadd_ps(coeff, _mm512_sub_ps(e, s), e));
        }
        for (; i < n; ++i) result[i] = lerp_scalar_value(self[i], end[i], weight);
    }
}

__attribute__((target("avx512f,fma")))
void lerp_f64_avx512(const double* __restrict self, const double* __restrict end,
                     double* __restrict result, int64_t n, double weight) {
    const bool small = std::abs(weight) < 0.5;
    const __m512d coeff = _mm512_set1_pd(small ? weight : (weight - 1.0));
    int64_t i = 0;
    if (small) {
        for (; i + 32 <= n; i += 32) {
            const __m512d s0 = _mm512_loadu_pd(self + i);
            const __m512d e0 = _mm512_loadu_pd(end + i);
            const __m512d s1 = _mm512_loadu_pd(self + i + 8);
            const __m512d e1 = _mm512_loadu_pd(end + i + 8);
            const __m512d s2 = _mm512_loadu_pd(self + i + 16);
            const __m512d e2 = _mm512_loadu_pd(end + i + 16);
            const __m512d s3 = _mm512_loadu_pd(self + i + 24);
            const __m512d e3 = _mm512_loadu_pd(end + i + 24);
            _mm512_storeu_pd(result + i,      _mm512_fmadd_pd(coeff, _mm512_sub_pd(e0, s0), s0));
            _mm512_storeu_pd(result + i + 8,  _mm512_fmadd_pd(coeff, _mm512_sub_pd(e1, s1), s1));
            _mm512_storeu_pd(result + i + 16, _mm512_fmadd_pd(coeff, _mm512_sub_pd(e2, s2), s2));
            _mm512_storeu_pd(result + i + 24, _mm512_fmadd_pd(coeff, _mm512_sub_pd(e3, s3), s3));
        }
        for (; i + 8 <= n; i += 8) {
            const __m512d s = _mm512_loadu_pd(self + i);
            const __m512d e = _mm512_loadu_pd(end + i);
            _mm512_storeu_pd(result + i, _mm512_fmadd_pd(coeff, _mm512_sub_pd(e, s), s));
        }
    } else {
        for (; i + 32 <= n; i += 32) {
            const __m512d s0 = _mm512_loadu_pd(self + i);
            const __m512d e0 = _mm512_loadu_pd(end + i);
            const __m512d s1 = _mm512_loadu_pd(self + i + 8);
            const __m512d e1 = _mm512_loadu_pd(end + i + 8);
            const __m512d s2 = _mm512_loadu_pd(self + i + 16);
            const __m512d e2 = _mm512_loadu_pd(end + i + 16);
            const __m512d s3 = _mm512_loadu_pd(self + i + 24);
            const __m512d e3 = _mm512_loadu_pd(end + i + 24);
            _mm512_storeu_pd(result + i,      _mm512_fmadd_pd(coeff, _mm512_sub_pd(e0, s0), e0));
            _mm512_storeu_pd(result + i + 8,  _mm512_fmadd_pd(coeff, _mm512_sub_pd(e1, s1), e1));
            _mm512_storeu_pd(result + i + 16, _mm512_fmadd_pd(coeff, _mm512_sub_pd(e2, s2), e2));
            _mm512_storeu_pd(result + i + 24, _mm512_fmadd_pd(coeff, _mm512_sub_pd(e3, s3), e3));
        }
        for (; i + 8 <= n; i += 8) {
            const __m512d s = _mm512_loadu_pd(self + i);
            const __m512d e = _mm512_loadu_pd(end + i);
            _mm512_storeu_pd(result + i, _mm512_fmadd_pd(coeff, _mm512_sub_pd(e, s), e));
        }
    }
    for (; i < n; ++i) {
        result[i] = lerp_scalar_value(self[i], end[i], weight);
    }
}

#if !defined(TP_NO_AVX512BF16_ASM)
__attribute__((target("avx512f,avx512bf16,fma")))
void lerp_bf16_avx512(const uint16_t* self, const uint16_t* end,
                      uint16_t* result, int64_t n, float weight) {
    const __m512 w = _mm512_set1_ps(weight);
    const bool small = std::abs(weight) < 0.5f;
    const __m512 coeff = small ? w : _mm512_sub_ps(w, _mm512_set1_ps(1.0f));
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i sr = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(self + i));
        const __m256i er = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(end + i));
        const __m512 s = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(sr), 16));
        const __m512 e = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(er), 16));
        const __m512 base = small ? s : e;
        const __m512 out = _mm512_fmadd_ps(coeff, _mm512_sub_ps(e, s), base);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(result + i),
                            (__m256i)_mm512_cvtneps_pbh(out));
    }
    for (; i < n; ++i) {
        const float s = detail::bfloat16_to_float_bits(self[i]);
        const float e = detail::bfloat16_to_float_bits(end[i]);
        result[i] = detail::float_to_bfloat16_bits(
            lerp_scalar_value(s, e, weight));
    }
}
#endif  // !defined(TP_NO_AVX512BF16_ASM)

__attribute__((target("avx2,fma")))
void lerp_f32_avx2(const float* self, const float* end,
                   float* result, int64_t n, float weight) {
    const bool small = std::abs(weight) < 0.5f;
    const __m256 coeff = _mm256_set1_ps(small ? weight : (weight - 1.0f));
    const uintptr_t r0 = reinterpret_cast<uintptr_t>(result);
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(self);
    const uintptr_t e0 = reinterpret_cast<uintptr_t>(end);
    const uintptr_t bytes = n > 0 ? static_cast<uintptr_t>(n) * sizeof(float) : 0u;
    const bool disjoint = (((r0 >= s0) ? (r0 - s0) : (s0 - r0)) >= bytes) &&
                          (((r0 >= e0) ? (r0 - e0) : (e0 - r0)) >= bytes);
    bool backward = false;
    if (disjoint && n >= 32) {
        const uintptr_t d1 = (r0 - s0) & 4095u;
        const uintptr_t d2 = (r0 - e0) & 4095u;
        const uintptr_t fwd_min = std::min(d1 ? d1 : uintptr_t(4096), d2 ? d2 : uintptr_t(4096));
        const uintptr_t bwd_min = std::min(d1 ? (uintptr_t(4096) - d1) : uintptr_t(4096),
                                           d2 ? (uintptr_t(4096) - d2) : uintptr_t(4096));
        backward = (bwd_min > fwd_min);
    }
    const int64_t n32 = n & ~int64_t(31);
    const int64_t step = backward ? -32 : 32;
    int64_t idx = backward ? (n32 - 32) : 0;
    if (small) {
        for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {
            __m256 s0 = _mm256_loadu_ps(self + idx);
            __m256 e0 = _mm256_loadu_ps(end + idx);
            __m256 s1 = _mm256_loadu_ps(self + idx + 8);
            __m256 e1 = _mm256_loadu_ps(end + idx + 8);
            __m256 s2 = _mm256_loadu_ps(self + idx + 16);
            __m256 e2 = _mm256_loadu_ps(end + idx + 16);
            __m256 s3 = _mm256_loadu_ps(self + idx + 24);
            __m256 e3 = _mm256_loadu_ps(end + idx + 24);
            asm("" : "+x"(s0), "+x"(s1), "+x"(s2), "+x"(s3),
                     "+x"(e0), "+x"(e1), "+x"(e2), "+x"(e3));
            const __m256 r0 = _mm256_fmadd_ps(coeff, _mm256_sub_ps(e0, s0), s0);
            const __m256 r1 = _mm256_fmadd_ps(coeff, _mm256_sub_ps(e1, s1), s1);
            const __m256 r2 = _mm256_fmadd_ps(coeff, _mm256_sub_ps(e2, s2), s2);
            const __m256 r3 = _mm256_fmadd_ps(coeff, _mm256_sub_ps(e3, s3), s3);
            _mm256_storeu_ps(result + idx,      r0);
            _mm256_storeu_ps(result + idx + 8,  r1);
            _mm256_storeu_ps(result + idx + 16, r2);
            _mm256_storeu_ps(result + idx + 24, r3);
        }
        int64_t i = n32;
        for (; i + 8 <= n; i += 8) {
            __m256 s = _mm256_loadu_ps(self + i);
            __m256 e = _mm256_loadu_ps(end + i);
            asm("" : "+x"(s), "+x"(e));
            _mm256_storeu_ps(result + i, _mm256_fmadd_ps(coeff, _mm256_sub_ps(e, s), s));
        }
        for (; i < n; ++i) result[i] = lerp_scalar_value(self[i], end[i], weight);
    } else {
        for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {
            __m256 s0 = _mm256_loadu_ps(self + idx);
            __m256 e0 = _mm256_loadu_ps(end + idx);
            __m256 s1 = _mm256_loadu_ps(self + idx + 8);
            __m256 e1 = _mm256_loadu_ps(end + idx + 8);
            __m256 s2 = _mm256_loadu_ps(self + idx + 16);
            __m256 e2 = _mm256_loadu_ps(end + idx + 16);
            __m256 s3 = _mm256_loadu_ps(self + idx + 24);
            __m256 e3 = _mm256_loadu_ps(end + idx + 24);
            asm("" : "+x"(s0), "+x"(s1), "+x"(s2), "+x"(s3),
                     "+x"(e0), "+x"(e1), "+x"(e2), "+x"(e3));
            const __m256 r0 = _mm256_fmadd_ps(coeff, _mm256_sub_ps(e0, s0), e0);
            const __m256 r1 = _mm256_fmadd_ps(coeff, _mm256_sub_ps(e1, s1), e1);
            const __m256 r2 = _mm256_fmadd_ps(coeff, _mm256_sub_ps(e2, s2), e2);
            const __m256 r3 = _mm256_fmadd_ps(coeff, _mm256_sub_ps(e3, s3), e3);
            _mm256_storeu_ps(result + idx,      r0);
            _mm256_storeu_ps(result + idx + 8,  r1);
            _mm256_storeu_ps(result + idx + 16, r2);
            _mm256_storeu_ps(result + idx + 24, r3);
        }
        int64_t i = n32;
        for (; i + 8 <= n; i += 8) {
            __m256 s = _mm256_loadu_ps(self + i);
            __m256 e = _mm256_loadu_ps(end + i);
            asm("" : "+x"(s), "+x"(e));
            _mm256_storeu_ps(result + i, _mm256_fmadd_ps(coeff, _mm256_sub_ps(e, s), e));
        }
        for (; i < n; ++i) result[i] = lerp_scalar_value(self[i], end[i], weight);
    }
}

__attribute__((target("avx2,fma")))
void lerp_f64_avx2(const double* __restrict self, const double* __restrict end,
                   double* __restrict result, int64_t n, double weight) {
    const bool small = std::abs(weight) < 0.5;
    const __m256d coeff = _mm256_set1_pd(small ? weight : (weight - 1.0));
    int64_t i = 0;
    if (small) {
        for (; i + 16 <= n; i += 16) {
            const __m256d s0 = _mm256_loadu_pd(self + i);
            const __m256d e0 = _mm256_loadu_pd(end + i);
            const __m256d s1 = _mm256_loadu_pd(self + i + 4);
            const __m256d e1 = _mm256_loadu_pd(end + i + 4);
            const __m256d s2 = _mm256_loadu_pd(self + i + 8);
            const __m256d e2 = _mm256_loadu_pd(end + i + 8);
            const __m256d s3 = _mm256_loadu_pd(self + i + 12);
            const __m256d e3 = _mm256_loadu_pd(end + i + 12);
            _mm256_storeu_pd(result + i,      _mm256_fmadd_pd(coeff, _mm256_sub_pd(e0, s0), s0));
            _mm256_storeu_pd(result + i + 4,  _mm256_fmadd_pd(coeff, _mm256_sub_pd(e1, s1), s1));
            _mm256_storeu_pd(result + i + 8,  _mm256_fmadd_pd(coeff, _mm256_sub_pd(e2, s2), s2));
            _mm256_storeu_pd(result + i + 12, _mm256_fmadd_pd(coeff, _mm256_sub_pd(e3, s3), s3));
        }
        for (; i + 4 <= n; i += 4) {
            const __m256d s = _mm256_loadu_pd(self + i);
            const __m256d e = _mm256_loadu_pd(end + i);
            _mm256_storeu_pd(result + i, _mm256_fmadd_pd(coeff, _mm256_sub_pd(e, s), s));
        }
    } else {
        for (; i + 16 <= n; i += 16) {
            const __m256d s0 = _mm256_loadu_pd(self + i);
            const __m256d e0 = _mm256_loadu_pd(end + i);
            const __m256d s1 = _mm256_loadu_pd(self + i + 4);
            const __m256d e1 = _mm256_loadu_pd(end + i + 4);
            const __m256d s2 = _mm256_loadu_pd(self + i + 8);
            const __m256d e2 = _mm256_loadu_pd(end + i + 8);
            const __m256d s3 = _mm256_loadu_pd(self + i + 12);
            const __m256d e3 = _mm256_loadu_pd(end + i + 12);
            _mm256_storeu_pd(result + i,      _mm256_fmadd_pd(coeff, _mm256_sub_pd(e0, s0), e0));
            _mm256_storeu_pd(result + i + 4,  _mm256_fmadd_pd(coeff, _mm256_sub_pd(e1, s1), e1));
            _mm256_storeu_pd(result + i + 8,  _mm256_fmadd_pd(coeff, _mm256_sub_pd(e2, s2), e2));
            _mm256_storeu_pd(result + i + 12, _mm256_fmadd_pd(coeff, _mm256_sub_pd(e3, s3), e3));
        }
        for (; i + 4 <= n; i += 4) {
            const __m256d s = _mm256_loadu_pd(self + i);
            const __m256d e = _mm256_loadu_pd(end + i);
            _mm256_storeu_pd(result + i, _mm256_fmadd_pd(coeff, _mm256_sub_pd(e, s), e));
        }
    }
    for (; i < n; ++i) {
        result[i] = lerp_scalar_value(self[i], end[i], weight);
    }
}

// Tensor-weight lerp: the weight varies per lane, so the small-weight
// selection and the base operand are blended per lane instead of hoisted.
// The streamed variant writes its destination past the cache, which asks for
// whole aligned blocks: the span is given as its own pointers and length, so
// the elements before the first block are answered one at a time.
template <bool Stream>
__attribute__((target("avx2,fma")))
void lerp_tensor_f32_avx2(const float* self, const float* end,
                          const float* weight, float* result, int64_t n) {
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 abs_mask = _mm256_set1_ps(-0.0f);
    using tensorplay::cpu::streamdst::lay_f32_block;
    int64_t i = 0;
    if constexpr (Stream) {
        while (i < n &&
               (reinterpret_cast<uintptr_t>(result + i) & 31u) != 0) {
            result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
            ++i;
        }
    }
    // Two vectors are answered per step, and no wider: the three loads, the
    // two selects and the interpolation of four answers ask for more vectors
    // than the walk has, so a step of thirty-two begins storing its own
    // working set on the stack.  Of two answers the second does not wait on
    // the first, so the machine overlaps them.
    for (; i + 16 <= n; i += 16) {
        if constexpr (Stream) {
            // One line of each operand, asked for the distance eight of these
            // steps covers: the answer waits on the memory rather than on the
            // selects, and the destination is left out because it goes past
            // the cache anyway.
            _mm_prefetch(reinterpret_cast<const char*>(self + i + 128),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(end + i + 128),
                         _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(weight + i + 128),
                         _MM_HINT_T0);
        }
        const __m256 s0 = _mm256_loadu_ps(self + i);
        const __m256 e0 = _mm256_loadu_ps(end + i);
        const __m256 w0 = _mm256_loadu_ps(weight + i);
        const __m256 s1 = _mm256_loadu_ps(self + i + 8);
        const __m256 e1 = _mm256_loadu_ps(end + i + 8);
        const __m256 w1 = _mm256_loadu_ps(weight + i + 8);
        const __m256 small0 = _mm256_cmp_ps(
            _mm256_andnot_ps(abs_mask, w0), half, _CMP_LT_OQ);
        const __m256 small1 = _mm256_cmp_ps(
            _mm256_andnot_ps(abs_mask, w1), half, _CMP_LT_OQ);
        const __m256 coeff0 =
            _mm256_blendv_ps(_mm256_sub_ps(w0, one), w0, small0);
        const __m256 coeff1 =
            _mm256_blendv_ps(_mm256_sub_ps(w1, one), w1, small1);
        const __m256 base0 = _mm256_blendv_ps(e0, s0, small0);
        const __m256 base1 = _mm256_blendv_ps(e1, s1, small1);
        lay_f32_block<Stream>(
            result + i, _mm256_fmadd_ps(coeff0, _mm256_sub_ps(e0, s0), base0));
        lay_f32_block<Stream>(
            result + i + 8,
            _mm256_fmadd_ps(coeff1, _mm256_sub_ps(e1, s1), base1));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 s = _mm256_loadu_ps(self + i);
        const __m256 e = _mm256_loadu_ps(end + i);
        const __m256 w = _mm256_loadu_ps(weight + i);
        const __m256 small = _mm256_cmp_ps(
            _mm256_andnot_ps(abs_mask, w), half, _CMP_LT_OQ);
        const __m256 coeff = _mm256_blendv_ps(_mm256_sub_ps(w, one), w, small);
        const __m256 base = _mm256_blendv_ps(e, s, small);
        lay_f32_block<Stream>(
            result + i, _mm256_fmadd_ps(coeff, _mm256_sub_ps(e, s), base));
    }
    for (; i < n; ++i) {
        result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
    }
    if constexpr (Stream) {
        // The streamed blocks are complete once this returns; what reads the
        // destination afterwards has to see them in order.
        _mm_sfence();
    }
}

// The reduced width crosses between the two widths once at the end of the
// interpolation.  The hardware crossing does that in one instruction, where
// the software one takes several.
//
// The interpolation is computed in single precision and narrowed once, the
// same way the scalar walk computes it: the weight picks the nearer end
// when it is below a half, and the answer is narrowed where it is stored.
#if defined(TP_VECREDUCED_X86)
template <bool Stream>
TP_VECRED_AVX2_FMA_F16C_NOINLINE
void lerp_tensor_half_walk(const tensorplay::Half* self,
                           const tensorplay::Half* end,
                           const tensorplay::Half* weight,
                           tensorplay::Half* result, int64_t n) {
    const auto* self_bits = reinterpret_cast<const uint16_t*>(self);
    const auto* end_bits = reinterpret_cast<const uint16_t*>(end);
    const auto* weight_bits = reinterpret_cast<const uint16_t*>(weight);
    auto* out_bits = reinterpret_cast<uint16_t*>(result);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 abs_mask = _mm256_set1_ps(-0.0f);
    int64_t i = 0;
    if constexpr (Stream) {
        // A streamed store writes a whole 32-byte block, and the span the
        // thread was handed begins wherever the split left it, so the
        // elements before the first block are answered one at a time.
        while (i < n &&
               (reinterpret_cast<uintptr_t>(out_bits + i) & 31u) != 0) {
            result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
            ++i;
        }
    }
    for (; i + 16 <= n; i += 16) {
        // Each operand is taken as one block and crossed from it, so the
        // walk asks the memory for three blocks per step rather than six
        // halves of blocks.
        const __m256i self_raw =
            tensorplay::cpu::vecreduced::load_f16_16(self_bits + i);
        const __m256i end_raw =
            tensorplay::cpu::vecreduced::load_f16_16(end_bits + i);
        const __m256i weight_raw =
            tensorplay::cpu::vecreduced::load_f16_16(weight_bits + i);
        __m256 s0, s1, e0, e1, w0, w1;
        tensorplay::cpu::vecreduced::widen_f16_16_block(self_raw, s0, s1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(end_raw, e0, e1);
        tensorplay::cpu::vecreduced::widen_f16_16_block(weight_raw, w0, w1);
        const __m256 small0 =
            _mm256_cmp_ps(_mm256_andnot_ps(abs_mask, w0), half, _CMP_LT_OQ);
        const __m256 small1 =
            _mm256_cmp_ps(_mm256_andnot_ps(abs_mask, w1), half, _CMP_LT_OQ);
        // One expression answers both branches: the coefficient and the base
        // each pick their side, so the interpolation is a single multiply-add
        // instead of a near and a far answer that are blended afterwards.
        const __m256 coeff0 = _mm256_blendv_ps(_mm256_sub_ps(w0, one), w0, small0);
        const __m256 coeff1 = _mm256_blendv_ps(_mm256_sub_ps(w1, one), w1, small1);
        const __m256 base0 = _mm256_blendv_ps(e0, s0, small0);
        const __m256 base1 = _mm256_blendv_ps(e1, s1, small1);
        tensorplay::cpu::vecreduced::lay_f16_block<Stream>(
            out_bits + i,
            _mm256_fmadd_ps(coeff0, _mm256_sub_ps(e0, s0), base0),
            _mm256_fmadd_ps(coeff1, _mm256_sub_ps(e1, s1), base1));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 s = tensorplay::cpu::vecreduced::widen8(self_bits + i);
        const __m256 e = tensorplay::cpu::vecreduced::widen8(end_bits + i);
        const __m256 w = tensorplay::cpu::vecreduced::widen8(weight_bits + i);
        const __m256 small =
            _mm256_cmp_ps(_mm256_andnot_ps(abs_mask, w), half, _CMP_LT_OQ);
        const __m256 coeff = _mm256_blendv_ps(_mm256_sub_ps(w, one), w, small);
        const __m256 base = _mm256_blendv_ps(e, s, small);
        tensorplay::cpu::vecreduced::lay_f16_8<Stream>(
            out_bits + i,
            _mm256_fmadd_ps(coeff, _mm256_sub_ps(e, s), base));
    }
    for (; i < n; ++i) {
        result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
    }
    if constexpr (Stream) {
        // The streamed blocks are complete once this returns; what reads the
        // destination afterwards has to see them in order.
        _mm_sfence();
    }
}
#endif  // TP_VECREDUCED_X86

// The other reduced width crosses by a shift of the single-precision
// pattern, so its walk is the same shape as the half one.
__attribute__((target("avx2,fma"), noinline))
void lerp_tensor_bf16_walk(const tensorplay::BFloat16* self,
                           const tensorplay::BFloat16* end,
                           const tensorplay::BFloat16* weight,
                           tensorplay::BFloat16* result, int64_t n) {
    const auto* self_bits = reinterpret_cast<const uint16_t*>(self);
    const auto* end_bits = reinterpret_cast<const uint16_t*>(end);
    const auto* weight_bits = reinterpret_cast<const uint16_t*>(weight);
    auto* out_bits = reinterpret_cast<uint16_t*>(result);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 abs_mask = _mm256_set1_ps(-0.0f);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 s0, s1, e0, e1, w0, w1;
        tensorplay::cpu::vecreduced::widen_bf16_16(self_bits + i, s0, s1);
        tensorplay::cpu::vecreduced::widen_bf16_16(end_bits + i, e0, e1);
        tensorplay::cpu::vecreduced::widen_bf16_16(weight_bits + i, w0, w1);
        const __m256 small0 = _mm256_cmp_ps(
            _mm256_andnot_ps(abs_mask, w0), half, _CMP_LT_OQ);
        const __m256 small1 = _mm256_cmp_ps(
            _mm256_andnot_ps(abs_mask, w1), half, _CMP_LT_OQ);
        const __m256 coeff0 = _mm256_blendv_ps(_mm256_sub_ps(w0, one), w0, small0);
        const __m256 coeff1 = _mm256_blendv_ps(_mm256_sub_ps(w1, one), w1, small1);
        const __m256 base0 = _mm256_blendv_ps(e0, s0, small0);
        const __m256 base1 = _mm256_blendv_ps(e1, s1, small1);
        // One 16-wide store: packing the two answers before writing keeps the
        // crossing the same and drops a store from the step.
        tensorplay::cpu::vecreduced::store_bf16_16_pair(
            out_bits + i,
            _mm256_fmadd_ps(coeff0, _mm256_sub_ps(e0, s0), base0),
            _mm256_fmadd_ps(coeff1, _mm256_sub_ps(e1, s1), base1));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 s = tensorplay::cpu::vecreduced::widen_bf16_8(self_bits + i);
        const __m256 e = tensorplay::cpu::vecreduced::widen_bf16_8(end_bits + i);
        const __m256 w = tensorplay::cpu::vecreduced::widen_bf16_8(weight_bits + i);
        const __m256 small = _mm256_cmp_ps(
            _mm256_andnot_ps(abs_mask, w), half, _CMP_LT_OQ);
        const __m256 coeff = _mm256_blendv_ps(_mm256_sub_ps(w, one), w, small);
        const __m256 base = _mm256_blendv_ps(e, s, small);
        tensorplay::cpu::vecreduced::store_bf16_8(
            out_bits + i,
            _mm256_fmadd_ps(coeff, _mm256_sub_ps(e, s), base));
    }
    for (; i < n; ++i) {
        result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
    }
}

__attribute__((target("avx2,fma")))
void lerp_tensor_f64_avx2(const double* self, const double* end,
                          const double* weight, double* result, int64_t n) {
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d abs_mask = _mm256_set1_pd(-0.0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d s0 = _mm256_loadu_pd(self + i);
        const __m256d e0 = _mm256_loadu_pd(end + i);
        const __m256d w0 = _mm256_loadu_pd(weight + i);
        const __m256d s1 = _mm256_loadu_pd(self + i + 4);
        const __m256d e1 = _mm256_loadu_pd(end + i + 4);
        const __m256d w1 = _mm256_loadu_pd(weight + i + 4);
        const __m256d small0 = _mm256_cmp_pd(
            _mm256_andnot_pd(abs_mask, w0), half, _CMP_LT_OQ);
        const __m256d small1 = _mm256_cmp_pd(
            _mm256_andnot_pd(abs_mask, w1), half, _CMP_LT_OQ);
        const __m256d coeff0 = _mm256_blendv_pd(_mm256_sub_pd(w0, one), w0, small0);
        const __m256d coeff1 = _mm256_blendv_pd(_mm256_sub_pd(w1, one), w1, small1);
        const __m256d base0 = _mm256_blendv_pd(e0, s0, small0);
        const __m256d base1 = _mm256_blendv_pd(e1, s1, small1);
        _mm256_storeu_pd(result + i,
                         _mm256_fmadd_pd(coeff0, _mm256_sub_pd(e0, s0), base0));
        _mm256_storeu_pd(result + i + 4,
                         _mm256_fmadd_pd(coeff1, _mm256_sub_pd(e1, s1), base1));
    }
    for (; i + 4 <= n; i += 4) {
        const __m256d s = _mm256_loadu_pd(self + i);
        const __m256d e = _mm256_loadu_pd(end + i);
        const __m256d w = _mm256_loadu_pd(weight + i);
        const __m256d small = _mm256_cmp_pd(
            _mm256_andnot_pd(abs_mask, w), half, _CMP_LT_OQ);
        const __m256d coeff = _mm256_blendv_pd(_mm256_sub_pd(w, one), w, small);
        const __m256d base = _mm256_blendv_pd(e, s, small);
        _mm256_storeu_pd(result + i,
                         _mm256_fmadd_pd(coeff, _mm256_sub_pd(e, s), base));
    }
    for (; i < n; ++i) {
        result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
    }
}

__attribute__((target("avx512f,avx512dq,fma")))
void lerp_tensor_f32_avx512(const float* self, const float* end,
                            const float* weight, float* result, int64_t n) {
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 abs_mask = _mm512_set1_ps(-0.0f);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 s = _mm512_loadu_ps(self + i);
        const __m512 e = _mm512_loadu_ps(end + i);
        const __m512 w = _mm512_loadu_ps(weight + i);
        const __mmask16 small = _mm512_cmp_ps_mask(
            _mm512_xor_ps(abs_mask, w), half, _CMP_LT_OQ);
        const __m512 coeff = _mm512_mask_blend_ps(
            small, _mm512_sub_ps(w, one), w);
        const __m512 base = _mm512_mask_blend_ps(small, e, s);
        _mm512_storeu_ps(result + i,
                         _mm512_fmadd_ps(coeff, _mm512_sub_ps(e, s), base));
    }
    for (; i < n; ++i) {
        result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
    }
}

__attribute__((target("avx512f,avx512dq,fma")))
void lerp_tensor_f64_avx512(const double* self, const double* end,
                            const double* weight, double* result, int64_t n) {
    const __m512d half = _mm512_set1_pd(0.5);
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d abs_mask = _mm512_set1_pd(-0.0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512d s = _mm512_loadu_pd(self + i);
        const __m512d e = _mm512_loadu_pd(end + i);
        const __m512d w = _mm512_loadu_pd(weight + i);
        const __mmask8 small = _mm512_cmp_pd_mask(
            _mm512_xor_pd(abs_mask, w), half, _CMP_LT_OQ);
        const __m512d coeff = _mm512_mask_blend_pd(
            small, _mm512_sub_pd(w, one), w);
        const __m512d base = _mm512_mask_blend_pd(small, e, s);
        _mm512_storeu_pd(result + i,
                         _mm512_fmadd_pd(coeff, _mm512_sub_pd(e, s), base));
    }
    for (; i < n; ++i) {
        result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
    }
}

// Every vectorized walk below takes the fixed split.  Each answers an element
// in a fraction of a nanosecond, so a range of the size the drawn dispatch
// cuts is answered in about the time the team spends queueing for the shared
// counter, and that queue, not the memory, bounds the walk.  The scalar walks
// under them answer an element with a widened expression, several times slower
// and by a different amount on different kinds of core, so they keep the draw.
template <typename T>
void lerp_tensor_contiguous(const T* self, const T* end, const T* weight,
                            T* result, int64_t n) {
#if defined(__x86_64__)
    if constexpr (std::is_same_v<T, float>) {
        if (pointwise_cpu_has_avx512dq()) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_tensor_f32_avx512(self + begin, end + begin,
                                       weight + begin, result + begin,
                                       finish - begin);
            });
            return;
        }
        if (pointwise_cpu_has_avx2()) {
            if (tensorplay::cpu::streamdst::ternary_works_past_cache(
                    n, result, self, end, weight)) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                    lerp_tensor_f32_avx2<true>(self + begin, end + begin,
                                               weight + begin, result + begin,
                                               finish - begin);
                });
                return;
            }
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_tensor_f32_avx2<false>(self + begin, end + begin,
                                            weight + begin, result + begin,
                                            finish - begin);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (pointwise_cpu_has_avx512dq()) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_tensor_f64_avx512(self + begin, end + begin,
                                       weight + begin, result + begin,
                                       finish - begin);
            });
            return;
        }
        if (pointwise_cpu_has_avx2()) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_tensor_f64_avx2(self + begin, end + begin,
                                     weight + begin, result + begin,
                                     finish - begin);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, tensorplay::Half>) {
#if defined(TP_VECREDUCED_X86)
        if (tensorplay::cpu::vecreduced::f16c_available() &&
            ::tp_cpu_supports_fma()) {
            if (tensorplay::cpu::streamdst::ternary_works_past_cache(
                    n, result, self, end, weight)) {
                parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                    lerp_tensor_half_walk<true>(self + begin, end + begin,
                                                weight + begin, result + begin,
                                                finish - begin);
                });
                return;
            }
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_tensor_half_walk<false>(self + begin, end + begin,
                                             weight + begin, result + begin,
                                             finish - begin);
            });
            return;
        }
#endif
    } else if constexpr (std::is_same_v<T, tensorplay::BFloat16>) {
#if defined(TP_VECREDUCED_X86)
        if (pointwise_cpu_has_avx2()) {
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_tensor_bf16_walk(self + begin, end + begin,
                                      weight + begin, result + begin,
                                      finish - begin);
            });
            return;
        }
#endif
    }
#endif
    parallel_for_balanced(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
        for (int64_t i = begin; i < finish; ++i) {
            result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
        }
    });
}

// Single-pass fused lerp for three same-shape dense f32/f64 operands;
// anything else keeps the general broadcasting/promotion path.  The answer
// lands in `result`, which the caller either hands over already filled with the
// destination or leaves undefined for a block of its own.
bool lerp_tensor_fast(const Tensor& self, const Tensor& end,
                      const Tensor& weight, Tensor& result) {
    if (!self.is_contiguous() || !end.is_contiguous() ||
        !weight.is_contiguous()) {
        return false;
    }
    if (!lerp_same_shape(self, end) || !lerp_same_shape(self, weight)) {
        return false;
    }
    const DType dt = self.dtype();
    // The reduced widths walk the same way: the answer is computed in single
    // precision and stored at the width of the operands, which is what the
    // scalar-weight form already does.  Leaving them out would send every
    // reduced-weight pair through the composition, which is several
    // full-tensor passes with temporaries.
    if (end.dtype() != dt || weight.dtype() != dt ||
        (dt != DType::Float32 && dt != DType::Float64 &&
         dt != DType::Float16 && dt != DType::BFloat16)) {
        return false;
    }
    if (!result.defined()) {
        result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                               dt, self.device());
    }
    const int64_t n = self.numel();
    if (dt == DType::Float32) {
        lerp_tensor_contiguous<float>(self.data_ptr<float>(),
                                      end.data_ptr<float>(),
                                      weight.data_ptr<float>(),
                                      result.data_ptr<float>(), n);
    } else if (dt == DType::Float64) {
        lerp_tensor_contiguous<double>(self.data_ptr<double>(),
                                       end.data_ptr<double>(),
                                       weight.data_ptr<double>(),
                                       result.data_ptr<double>(), n);
    } else if (dt == DType::Float16) {
        lerp_tensor_contiguous<tensorplay::Half>(self.data_ptr<tensorplay::Half>(),
                                                 end.data_ptr<tensorplay::Half>(),
                                                 weight.data_ptr<tensorplay::Half>(),
                                                 result.data_ptr<tensorplay::Half>(), n);
    } else {
        lerp_tensor_contiguous<tensorplay::BFloat16>(
            self.data_ptr<tensorplay::BFloat16>(),
            end.data_ptr<tensorplay::BFloat16>(),
            weight.data_ptr<tensorplay::BFloat16>(),
            result.data_ptr<tensorplay::BFloat16>(), n);
    }
    return true;
}

} // namespace
#elif defined(__aarch64__)
namespace {

static inline void lerp_f32_neon(const float* self, const float* end,
                                 float* result, int64_t n, float w) {
    int64_t i = 0;
    if (std::abs(w) < 0.5f) {
        const float32x4_t vw = vdupq_n_f32(w);
        for (; i + 16 <= n; i += 16) {
            const float32x4_t s0 = vld1q_f32(self + i),      e0 = vld1q_f32(end + i);
            const float32x4_t s1 = vld1q_f32(self + i + 4),  e1 = vld1q_f32(end + i + 4);
            const float32x4_t s2 = vld1q_f32(self + i + 8),  e2 = vld1q_f32(end + i + 8);
            const float32x4_t s3 = vld1q_f32(self + i + 12), e3 = vld1q_f32(end + i + 12);
            vst1q_f32(result + i,      vfmaq_f32(s0, vw, vsubq_f32(e0, s0)));
            vst1q_f32(result + i + 4,  vfmaq_f32(s1, vw, vsubq_f32(e1, s1)));
            vst1q_f32(result + i + 8,  vfmaq_f32(s2, vw, vsubq_f32(e2, s2)));
            vst1q_f32(result + i + 12, vfmaq_f32(s3, vw, vsubq_f32(e3, s3)));
        }
        for (; i + 4 <= n; i += 4) {
            const float32x4_t s = vld1q_f32(self + i), e = vld1q_f32(end + i);
            vst1q_f32(result + i, vfmaq_f32(s, vw, vsubq_f32(e, s)));
        }
    } else {
        const float32x4_t vw1 = vdupq_n_f32(w - 1.0f);
        for (; i + 16 <= n; i += 16) {
            const float32x4_t s0 = vld1q_f32(self + i),      e0 = vld1q_f32(end + i);
            const float32x4_t s1 = vld1q_f32(self + i + 4),  e1 = vld1q_f32(end + i + 4);
            const float32x4_t s2 = vld1q_f32(self + i + 8),  e2 = vld1q_f32(end + i + 8);
            const float32x4_t s3 = vld1q_f32(self + i + 12), e3 = vld1q_f32(end + i + 12);
            vst1q_f32(result + i,      vfmaq_f32(e0, vw1, vsubq_f32(e0, s0)));
            vst1q_f32(result + i + 4,  vfmaq_f32(e1, vw1, vsubq_f32(e1, s1)));
            vst1q_f32(result + i + 8,  vfmaq_f32(e2, vw1, vsubq_f32(e2, s2)));
            vst1q_f32(result + i + 12, vfmaq_f32(e3, vw1, vsubq_f32(e3, s3)));
        }
        for (; i + 4 <= n; i += 4) {
            const float32x4_t s = vld1q_f32(self + i), e = vld1q_f32(end + i);
            vst1q_f32(result + i, vfmaq_f32(e, vw1, vsubq_f32(e, s)));
        }
    }
    for (; i < n; ++i) result[i] = lerp_scalar_value(self[i], end[i], w);
}

static inline void lerp_f64_neon(const double* self, const double* end,
                                 double* result, int64_t n, double w) {
    int64_t i = 0;
    if (std::abs(w) < 0.5) {
        const float64x2_t vw = vdupq_n_f64(w);
        for (; i + 4 <= n; i += 4) {
            const float64x2_t s0 = vld1q_f64(self + i),     e0 = vld1q_f64(end + i);
            const float64x2_t s1 = vld1q_f64(self + i + 2), e1 = vld1q_f64(end + i + 2);
            vst1q_f64(result + i,     vfmaq_f64(s0, vw, vsubq_f64(e0, s0)));
            vst1q_f64(result + i + 2, vfmaq_f64(s1, vw, vsubq_f64(e1, s1)));
        }
        for (; i + 2 <= n; i += 2) {
            const float64x2_t s = vld1q_f64(self + i), e = vld1q_f64(end + i);
            vst1q_f64(result + i, vfmaq_f64(s, vw, vsubq_f64(e, s)));
        }
    } else {
        const float64x2_t vw1 = vdupq_n_f64(w - 1.0);
        for (; i + 4 <= n; i += 4) {
            const float64x2_t s0 = vld1q_f64(self + i),     e0 = vld1q_f64(end + i);
            const float64x2_t s1 = vld1q_f64(self + i + 2), e1 = vld1q_f64(end + i + 2);
            vst1q_f64(result + i,     vfmaq_f64(e0, vw1, vsubq_f64(e0, s0)));
            vst1q_f64(result + i + 2, vfmaq_f64(e1, vw1, vsubq_f64(e1, s1)));
        }
        for (; i + 2 <= n; i += 2) {
            const float64x2_t s = vld1q_f64(self + i), e = vld1q_f64(end + i);
            vst1q_f64(result + i, vfmaq_f64(e, vw1, vsubq_f64(e, s)));
        }
    }
    for (; i < n; ++i) result[i] = lerp_scalar_value(self[i], end[i], w);
}

static inline void lerp_tensor_f32_neon(const float* self, const float* end,
                                        const float* weight, float* result, int64_t n) {
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        for (int64_t k = 0; k < 16; k += 4) {
            const float32x4_t s = vld1q_f32(self + i + k);
            const float32x4_t e = vld1q_f32(end + i + k);
            const float32x4_t w = vld1q_f32(weight + i + k);
            const uint32x4_t small = vcltq_f32(vabsq_f32(w), half);
            const float32x4_t coeff = vbslq_f32(small, w, vsubq_f32(w, one));
            const float32x4_t base = vbslq_f32(small, s, e);
            vst1q_f32(result + i + k, vfmaq_f32(base, coeff, vsubq_f32(e, s)));
        }
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t s = vld1q_f32(self + i);
        const float32x4_t e = vld1q_f32(end + i);
        const float32x4_t w = vld1q_f32(weight + i);
        const uint32x4_t small = vcltq_f32(vabsq_f32(w), half);
        const float32x4_t coeff = vbslq_f32(small, w, vsubq_f32(w, one));
        const float32x4_t base = vbslq_f32(small, s, e);
        vst1q_f32(result + i, vfmaq_f32(base, coeff, vsubq_f32(e, s)));
    }
    for (; i < n; ++i) result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
}

static inline void lerp_tensor_f64_neon(const double* self, const double* end,
                                        const double* weight, double* result, int64_t n) {
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t one = vdupq_n_f64(1.0);
    int64_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const float64x2_t s = vld1q_f64(self + i);
        const float64x2_t e = vld1q_f64(end + i);
        const float64x2_t w = vld1q_f64(weight + i);
        const uint64x2_t small = vcltq_f64(vabsq_f64(w), half);
        const float64x2_t coeff = vbslq_f64(small, w, vsubq_f64(w, one));
        const float64x2_t base = vbslq_f64(small, s, e);
        vst1q_f64(result + i, vfmaq_f64(base, coeff, vsubq_f64(e, s)));
    }
    for (; i < n; ++i) result[i] = lerp_scalar_value(self[i], end[i], weight[i]);
}

bool lerp_tensor_fast(const Tensor& self, const Tensor& end,
                      const Tensor& weight, Tensor& result) {
    if (!self.is_contiguous() || !end.is_contiguous() || !weight.is_contiguous()) return false;
    if (!lerp_same_shape(self, end) || !lerp_same_shape(self, weight)) return false;
    const DType dt = self.dtype();
    if (end.dtype() != dt || weight.dtype() != dt ||
        (dt != DType::Float32 && dt != DType::Float64)) {
        return false;
    }
    if (!result.defined()) {
        result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), dt, self.device());
    }
    const int64_t n = self.numel();
    if (dt == DType::Float32) {
        const float* s = self.data_ptr<float>();
        const float* e = end.data_ptr<float>();
        const float* w = weight.data_ptr<float>();
        float* r = result.data_ptr<float>();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t fin) {
            lerp_tensor_f32_neon(s + b, e + b, w + b, r + b, fin - b);
        });
    } else {
        const double* s = self.data_ptr<double>();
        const double* e = end.data_ptr<double>();
        const double* w = weight.data_ptr<double>();
        double* r = result.data_ptr<double>();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t fin) {
            lerp_tensor_f64_neon(s + b, e + b, w + b, r + b, fin - b);
        });
    }
    return true;
}

} // namespace
#endif

template <typename T, typename W>
void lerp_scalar_contiguous(const T* self, const T* end, T* result,
                            int64_t n, W weight) {
#if defined(__x86_64__)
    if constexpr (std::is_same_v<T, float>) {
        if (pointwise_cpu_has_avx512()) {
            const float w = static_cast<float>(weight);
            if (n <= kUnaryGrain) {
                lerp_f32_avx512(self, end, result, n, w);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t finish) {
                    lerp_f32_avx512(self + begin, end + begin, result + begin,
                                    finish - begin, w);
                });
            }
            return;
        }
        if (pointwise_cpu_has_avx2()) {
            const float w = static_cast<float>(weight);
            if (n <= kUnaryGrain) {
                lerp_f32_avx2(self, end, result, n, w);
            } else {
                parallel_for(0, n, kUnaryGrain, [&](int64_t begin, int64_t finish) {
                    lerp_f32_avx2(self + begin, end + begin, result + begin,
                                  finish - begin, w);
                });
            }
            return;
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (pointwise_cpu_has_avx512()) {
            const double w = static_cast<double>(weight);
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_f64_avx512(self + begin, end + begin, result + begin,
                                finish - begin, w);
            });
            return;
        }
        if (pointwise_cpu_has_avx2()) {
            const double w = static_cast<double>(weight);
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_f64_avx2(self + begin, end + begin, result + begin,
                              finish - begin, w);
            });
            return;
        }
    } else if constexpr (std::is_same_v<T, BFloat16>) {
#if !defined(TP_NO_AVX512BF16_ASM)
        if (pointwise_cpu_has_avx512_bf16()) {
            const auto* s = reinterpret_cast<const uint16_t*>(self);
            const auto* e = reinterpret_cast<const uint16_t*>(end);
            auto* r = reinterpret_cast<uint16_t*>(result);
            const float w = static_cast<float>(weight);
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
                lerp_bf16_avx512(s + begin, e + begin, r + begin,
                                 finish - begin, w);
            });
            return;
        }
#endif
    }
#elif defined(__aarch64__)
    if constexpr (std::is_same_v<T, float>) {
        const float w = static_cast<float>(weight);
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
            lerp_f32_neon(self + begin, end + begin, result + begin,
                          finish - begin, w);
        });
        return;
    } else if constexpr (std::is_same_v<T, double>) {
        const double w = static_cast<double>(weight);
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
            lerp_f64_neon(self + begin, end + begin, result + begin,
                          finish - begin, w);
        });
        return;
    }
#endif
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t finish) {
        for (int64_t i = begin; i < finish; ++i) {
            result[i] = lerp_scalar_value(self[i], end[i], weight);
        }
    });
}

// TensorIterator's generic lerp composition is several full-tensor passes
// for reduced floating types.  Muon calls scalar-weight lerp twice per
// both operands are already dense and have the same dtype.  The general
// broadcasting/promotion path below remains the semantic fallback.
template <typename W>
bool lerp_scalar_fast(const Tensor& self, const Tensor& end, Tensor& result,
                      W weight) {
    if (!self.is_contiguous() || !end.is_contiguous() ||
        self.dtype() != end.dtype() || !lerp_same_shape(self, end)) {
        return false;
    }
    const int64_t n = self.numel();
    switch (self.dtype()) {
        case DType::Float16:
            lerp_scalar_contiguous(self.data_ptr<Half>(), end.data_ptr<Half>(),
                                   result.data_ptr<Half>(), n,
                                   static_cast<float>(weight));
            return true;
        case DType::BFloat16:
            lerp_scalar_contiguous(self.data_ptr<BFloat16>(),
                                   end.data_ptr<BFloat16>(),
                                   result.data_ptr<BFloat16>(), n,
                                   static_cast<float>(weight));
            return true;
        case DType::Float32:
            lerp_scalar_contiguous(self.data_ptr<float>(), end.data_ptr<float>(),
                                   result.data_ptr<float>(), n,
                                   static_cast<float>(weight));
            return true;
        case DType::Float64:
            lerp_scalar_contiguous(self.data_ptr<double>(),
                                   end.data_ptr<double>(),
                                   result.data_ptr<double>(), n,
                                   static_cast<double>(weight));
            return true;
        default:
            return false;
    }
}

Tensor lerp_tensor_kernel(const Tensor& self, const Tensor& end, const Tensor& weight) {
    DType common_dtype = promoteTypes(self.dtype(), end.dtype());
    common_dtype = promoteTypes(common_dtype, weight.dtype());
    if (isIntegralType(common_dtype)) common_dtype = DType::Float32;

    // Single pass over three dense same-shape operands; the generic
    // composition below spends several full-tensor passes and temporaries.
    // lerp_tensor_fast lives in the x86 section above, so the other
    // architectures keep the general composition.
    if (self.dtype() == common_dtype && end.dtype() == common_dtype &&
        weight.dtype() == common_dtype) {
#if defined(__x86_64__) || defined(__aarch64__)
        Tensor result;
        if (lerp_tensor_fast(self, end, weight, result)) {
            return result;
        }
#endif
    }

    // result = self + weight * (end - self)
    // Ensure all operands are cast to common_dtype
    Tensor s = self.to(common_dtype);
    Tensor e = end.to(common_dtype);
    Tensor w = weight.to(common_dtype);

    return s + w * (e - s);
}

Tensor lerp_scalar_kernel(const Tensor& self, const Tensor& end, const Scalar& weight) {
    if (self.dtype() == end.dtype() && lerp_same_shape(self, end) &&
        self.is_contiguous() && end.is_contiguous() &&
        (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16 ||
         self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        // Native lerp keeps the reduced floating output dtype even though its
        // arithmetic is performed in float32.  This also avoids the three
        // temporary tensors used by the generic composition above.
        Tensor result = self.device().is_cpu()
            ? alloc_contiguous_cpu_cpl(self, self.dtype())
            : Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                            self.dtype(), self.device());
        if (lerp_scalar_fast(self, end, result, weight.to<double>())) {
            return result;
        }
    }

    DType common_dtype = promoteTypes(self.dtype(), end.dtype());
    if (weight.isFloatingPoint()) common_dtype = promoteTypes(common_dtype, DType::Float32);
    if (isIntegralType(common_dtype)) common_dtype = DType::Float32;

    Tensor s = self.to(common_dtype);
    Tensor e = end.to(common_dtype);

    double w = weight.toDouble();
    if (std::abs(w) < 0.5) {
        return s + weight * (e - s);
    }
    return e - (e - s) * (1.0 - w);
}

// The width the composition answers in; integral operands come back as float32.
static DType lerp_composition_dtype(const Tensor& self, const Tensor& end,
                                    const Tensor& weight) {
    DType common = promoteTypes(
        promoteTypes(self.dtype(), end.dtype()), weight.dtype());
    if (isIntegralType(common)) common = DType::Float32;
    return common;
}

// The composition ends in an addition, and that last step can be laid straight
// on the destination: the answer then comes in the caller's own bytes instead of
// being copied in from a block of its own.  The destination has to stand packed
// at the broadcast shape and at the width the promotion answers in, and the one
// operand the last step still reads may not be a second window of those bytes --
// the very view being written is allowed, since each element is read before the
// store lands on it.
static bool lerp_composition_takes(const Tensor& self, const Tensor& end,
                                   const Tensor& weight, const Tensor& out) {
    if (out.device() != self.device() || !out.is_contiguous()) {
        return false;
    }
    const DType common = lerp_composition_dtype(self, end, weight);
    if (out.dtype() != common) {
        return false;
    }
    const std::vector<int64_t> shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(end.shape()),
        static_cast<std::vector<int64_t>>(weight.shape()));
    if (static_cast<std::vector<int64_t>>(out.shape()) != shape) {
        return false;
    }
    return self.dtype() != common || read_while_write_is_safe(self, out);
}

// The composition laid down in `destination`: the difference and its scaling
// come in as they always did, and the last addition writes where the caller
// asked for the answer instead of into a block of its own.
static void lerp_composition_into(const Tensor& self, const Tensor& end,
                                  const Tensor& weight, Tensor& destination) {
    const DType common = lerp_composition_dtype(self, end, weight);
    Tensor s = self.dtype() == common ? self : self.to(common);
    Tensor e = end.dtype() == common ? end : end.to(common);
    Tensor w = weight.dtype() == common ? weight : weight.to(common);
    add_out_kernel(s, mul_kernel(w, sub_kernel(e, s, 1.0)), 1.0, destination);
}

// The destination-taking forms.  A fused walk pairs element i of every operand
// with element i of the answer, so the destination has to be packed at the
// operands' own shape and width and no operand may be a second window of the
// bytes it writes -- the very view being written is the one exception, since
// each element is read before the store lands on it.  Where no fused walk
// reaches, the composition still ends on the destination.  Anything else
// computes the answer and hands it over, as before.
Tensor& lerp_scalar_out_kernel(const Tensor& self, const Tensor& end,
                               const Scalar& weight, Tensor& out) {
    if (destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self, end)) {
        if (lerp_scalar_fast(self, end, out, weight.to<double>())) {
            return out;
        }
    }
    return write_out(out, lerp_scalar_kernel(self, end, weight));
}

Tensor& lerp_tensor_out_kernel(const Tensor& self, const Tensor& end,
                               const Tensor& weight, Tensor& out) {
#if defined(__x86_64__) || defined(__aarch64__)
    if (destination_takes_flat(out, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self, end) &&
        read_while_write_is_safe(weight, out)) {
        if (lerp_tensor_fast(self, end, weight, out)) {
            return out;
        }
    }
#endif
    if (lerp_composition_takes(self, end, weight, out)) {
        lerp_composition_into(self, end, weight, out);
        return out;
    }
    return write_out(out, lerp_tensor_kernel(self, end, weight));
}

Tensor& lerp_scalar_inplace_kernel(Tensor& self, const Tensor& end, const Scalar& weight) {
    if (self.dtype() == end.dtype() && lerp_same_shape(self, end) &&
        self.is_contiguous() && end.is_contiguous() &&
        (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16 ||
         self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        if (lerp_scalar_fast(self, end, self, weight.to<double>())) {
            return self;
        }
    }
    self.copy_(lerp_scalar_kernel(self, end, weight));
    return self;
}

Tensor& lerp_tensor_inplace_kernel(Tensor& self, const Tensor& end, const Tensor& weight) {
#if defined(__x86_64__) || defined(__aarch64__)
    // The input doubles as the destination here, so the walk is the one the
    // fused form already answers: it reads element i of the input before laying
    // the answer on it.  An operand that is a second window of those bytes, or a
    // destination reached at a stride, is left to the composition below.
    if (destination_takes_flat(self, self.device(), self.dtype(),
                               static_cast<std::vector<int64_t>>(self.shape()),
                               self, end) &&
        read_while_write_is_safe(weight, self)) {
        if (lerp_tensor_fast(self, end, weight, self)) {
            return self;
        }
    }
#endif
    // Where no fused walk reaches, the composition's last addition still lands
    // on the input rather than being copied onto it.
    if (lerp_composition_takes(self, end, weight, self)) {
        lerp_composition_into(self, end, weight, self);
        return self;
    }
    self.copy_(lerp_tensor_kernel(self, end, weight));
    return self;
}


TENSORPLAY_LIBRARY_IMPL(CPU, PointwiseClampPowLerp) {
    m.impl("pow.Tensor_Scalar", pow_scalar_kernel);
    m.impl("angle", angle_kernel);
    m.impl("angle.out", angle_out_cpu);
    m.impl("clamp", clamp_kernel);
    m.impl("clamp.out", clamp_out_kernel);
    m.impl("clip.out", clip_out_cpu);
    m.impl("clamp_min.out", clamp_min_out_kernel);
    m.impl("clamp_max.out", clamp_max_out_kernel);
    m.impl("clamp_min", clamp_min_kernel);
    m.impl("clamp_max", clamp_max_kernel);
    m.impl("clamp_min_", clamp_min__kernel);
    m.impl("clamp_max_", clamp_max__kernel);
    m.impl("clamp_backward", clamp_backward_kernel);
    m.impl("threshold_backward", threshold_backward_kernel);
    m.impl("pow.Tensor_Tensor", pow_tensor_tensor_kernel);
    m.impl("pow.Scalar", pow_scalar_tensor_kernel);
    m.impl("lerp", lerp_scalar_kernel);
    m.impl("lerp.Tensor", lerp_tensor_kernel);
    m.impl("lerp.Scalar_out", lerp_scalar_out_kernel);
    m.impl("lerp.Tensor_out", lerp_tensor_out_kernel);
    m.impl("lerp_.Scalar", lerp_scalar_inplace_kernel);
    m.impl("lerp_.Tensor", lerp_tensor_inplace_kernel);
}

} // namespace cpu
} // namespace tensorplay
