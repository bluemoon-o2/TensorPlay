#pragma once

// Vectorized fast paths for CPU unary kernels.
//
// Design notes:
// * Every kernel here is a single translation-unit-local function built with
//   GCC per-function target attributes ("avx2", "fma", "f16c"), so p10 keeps
//   compiling without ISA flags while the hot loops get real AVX2 codegen.
//   Dispatch happens once per chunk through avx2_available(); below-AVX2
//   machines transparently keep the previous scalar behaviour.
// * Transcendentals dispatch to the vendored SLEEF vector math through
//   cpu/vec/SleefShims.h (runtime-dispatched entry points, linked into
//   libp10).  Composite activations reuse those building blocks, so the
//   fast path and the scalar tail implement the same formulas.
// * lgamma has no libmvec entry point; it runs through the full-domain SLEEF
//   log-gamma entry point, so the reflection domain, poles and NaN lanes all
//   stay inside the vector body.
// * Bounded clamps are always written min(hi, max(lo, x)) — the clamped value
//   stays the *second* operand of both instructions.  On x86 VMAXPS/VMINPS
//   return the second operand when either side is NaN (and on a -0.0/+0.0
//   tie), so the reversed form would replace NaN with the lower bound and
//   normalize -0.0 to +0.0.  The scalar ops keep NaN, so both paths agree.

#include "cpu/vec/intrinsics.h"
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#include "Half.h"
#include "BFloat16.h"

#include <SpecialMath.h>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define TP_VECUNARY_X86 1
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define TP_VECUNARY_SLEEF 1
#elif defined(__aarch64__) && !defined(__ANDROID__) && \
    (defined(__GNUC__) || defined(__clang__))
#define TP_VECUNARY_NEON 1
#endif

// Portable per-function ISA target / noinline markers.
// On GCC/Clang these keep the baseline TU ISA-neutral while emitting AVX2/FMA/
// AVX-512 code inside the runtime-dispatched body. On MSVC, intrinsics are
// legal in baseline TUs and __declspec(noinline) keeps VEX/EVEX instructions
// behind the runtime capability gate.
#if defined(_MSC_VER)
#define TP_TARGET_AVX2 __declspec(noinline)
#define TP_TARGET_AVX2_FMA __declspec(noinline)
#define TP_TARGET_AVX2_F16C __declspec(noinline)
#define TP_TARGET_AVX2_FMA_F16C __declspec(noinline)
#define TP_TARGET_AVX512F __declspec(noinline)
#define TP_TARGET_AVX2_INLINE
#define TP_TARGET_AVX2_FMA_INLINE
#define TP_TARGET_AVX2_F16C_INLINE
#define TP_TARGET_AVX2_FMA_F16C_INLINE
#elif defined(__GNUC__) || defined(__clang__)
#define TP_TARGET_AVX2 __attribute__((target("avx2"), noinline))
#define TP_TARGET_AVX2_FMA __attribute__((target("avx2,fma"), noinline))
#define TP_TARGET_AVX2_F16C __attribute__((target("avx2,f16c"), noinline))
#define TP_TARGET_AVX2_FMA_F16C __attribute__((target("avx2,fma,f16c"), noinline))
#define TP_TARGET_AVX512F __attribute__((target("avx512f"), noinline))
#define TP_TARGET_AVX2_INLINE __attribute__((target("avx2"), always_inline))
#define TP_TARGET_AVX2_FMA_INLINE __attribute__((target("avx2,fma"), always_inline))
#define TP_TARGET_AVX2_F16C_INLINE __attribute__((target("avx2,f16c"), always_inline))
#define TP_TARGET_AVX2_FMA_F16C_INLINE __attribute__((target("avx2,fma,f16c"), always_inline))
#else
#define TP_TARGET_AVX2
#define TP_TARGET_AVX2_FMA
#define TP_TARGET_AVX2_F16C
#define TP_TARGET_AVX2_FMA_F16C
#define TP_TARGET_AVX512F
#define TP_TARGET_AVX2_INLINE
#define TP_TARGET_AVX2_FMA_INLINE
#define TP_TARGET_AVX2_F16C_INLINE
#define TP_TARGET_AVX2_FMA_F16C_INLINE
#endif

namespace tensorplay {
namespace cpu {
namespace vecunary {

enum class VOp : int {
    None = 0,
    // dtype-preserving / cheap bit ops
    Abs, Neg, Sign, Square, Reciprocal, Sqrt, Rsqrt,
    Floor, Ceil, Trunc, Round, Frac, Relu,
    // transcendental (libmvec)
    Exp, Exp2, Expm1, Log, Log2, Log10, Log1p,
    Sin, Cos, Tan, Asin, Acos, Atan,
    Sinh, Cosh, Tanh, Asinh, Acosh, Atanh,
    Erf, Erfc, ErfInv, Lgamma,
    // composed: a vector walk over one of the ops above plus an elementwise
    // fix-up, so they need no kernel of their own
    Sinc, Entr, Logit, SphBesselJ0,
    // Chebyshev series evaluated across the lanes (see the Bessel block below)
    I0e, I0, I1e, I1,
    // library-only: no vector form below, so these run the scalar tail unless
    // the library is linked in
    Ndtr, NdtrI, Erfcx,
    // composite activations
    Sigmoid, GeluNone, GeluTanh, Silu, Mish, Selu,
    Elu, Softplus, Hardswish, Hardsigmoid, LeakyRelu,
    Hardtanh, Relu6, Softshrink, Threshold, Hardshrink, LogSigmoid,
};

// Runtime scalars for parameterised ops (elu, softplus, celu, leaky_relu,
// hardtanh).  Stored as double so the Float64 kernels keep full precision;
// the Float32 kernels truncate exactly like the scalar lambdas do.
struct VParams {
    double p0 = 0.0, p1 = 0.0, p2 = 0.0;
};

inline bool avx2_available() {
#if defined(TP_VECUNARY_X86)
    static const bool ok = ::tp_cpu_supports_avx2();
    return ok;
#else
    return false;
#endif
}

inline bool f16c_available() {
#if defined(TP_VECUNARY_X86)
    static const bool ok = ::tp_cpu_supports_f16c();
    return ok;
#else
    return false;
#endif
}

inline bool fma_available() {
#if defined(TP_VECUNARY_X86)
    static const bool ok = ::tp_cpu_supports_fma();
    return ok;
#else
    return false;
#endif
}

// Zen4-class machines: full-width 512-bit datapath.  Runtime-checked; the
// 512-bit kernels below carry their own target attributes so p10 keeps
// compiling without global ISA flags.
inline bool avx512_available() {
#if defined(TP_VECUNARY_X86)
    static const bool ok = ::tp_cpu_supports_avx512();
    return ok;
#else
    return false;
#endif
}

// f64 kernels only the AVX2 tier carries; the 512-bit double kernels have no
// case for them, so they run there (or on the scalar loop) instead.
inline bool f64_avx2_only(VOp op) {
    return op == VOp::Elu || op == VOp::Softplus || op == VOp::LeakyRelu ||
           op == VOp::Hardswish || op == VOp::Hardsigmoid;
}

// ---------------------------------------------------------------------------
// SLEEF entry points are declared in cpu/vec/SleefShims.h; the runtime
// CPU dispatch happens inside libsleef.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Scalar reference implementations.  These reuse the formulas in
// PointwiseKernels.cpp one-for-one; they serve as both the non-AVX2 fallback
// and the vector-loop tail.
// ---------------------------------------------------------------------------
// sin(x)/x.  The series form is used below 0.5, where the quotient loses the
// leading digits; the caller supplies sin(x) so a vector walk can hand in the
// value it already has.
template <typename T>
inline T spherical_j0_from_sin(T x, T sinx) {
    if (std::isinf(x)) return T(0);
    if (std::fabs(x) < T(0.5)) {
        const T x2 = x * x;
        return T(1) + x2 * (T(-1.0) / T(6.0) +
               x2 * (T(1.0) / T(120.0) +
               x2 * (T(-1.0) / T(5040.0) +
               x2 * (T(1.0) / T(362880.0) +
               x2 * (T(-1.0) / T(39916800.0) +
               x2 * (T(1.0) / T(6227020800.0)))))));
    }
    return sinx / x;
}

template <typename T>
inline T scalar_apply(VOp op, VParams prm, T x) {
    constexpr T kHalf = static_cast<T>(0.5);
    switch (op) {
        case VOp::Abs: return std::abs(x);
        case VOp::Neg: return -x;
        case VOp::Sign: return x > T(0) ? T(1) : (x < T(0) ? T(-1) : T(0));
        case VOp::Square: return x * x;
        case VOp::Reciprocal: return T(1) / x;
        case VOp::Sqrt: return std::sqrt(x);
        case VOp::Rsqrt: return static_cast<T>(1) / std::sqrt(x);
        case VOp::Floor: return std::floor(x);
        case VOp::Ceil: return std::ceil(x);
        case VOp::Trunc: return std::trunc(x);
        case VOp::Round: return std::nearbyint(x);
        case VOp::Frac: return x - std::trunc(x);
        case VOp::Relu: return x < T(0) ? T(0) : x;
        case VOp::Exp: return std::exp(x);
        case VOp::Exp2: return std::exp2(x);
        case VOp::Expm1: return std::expm1(x);
        case VOp::Log: return std::log(x);
        case VOp::Log2: return std::log2(x);
        case VOp::Log10: return std::log10(x);
        case VOp::Log1p: return std::log1p(x);
        case VOp::Sin: return std::sin(x);
        case VOp::Cos: return std::cos(x);
        case VOp::Tan: return std::tan(x);
        case VOp::Asin: return std::asin(x);
        case VOp::Acos: return std::acos(x);
        case VOp::Atan: return std::atan(x);
        case VOp::Sinh: return std::sinh(x);
        case VOp::Cosh: return std::cosh(x);
        case VOp::Tanh: return std::tanh(x);
        case VOp::Asinh: return std::asinh(x);
        case VOp::Acosh: return std::acosh(x);
        case VOp::Atanh: return std::atanh(x);
        case VOp::Erf: return std::erf(x);
        case VOp::Erfc: return std::erfc(x);
        case VOp::ErfInv:
            return static_cast<T>(special_math::calc_erfinv(static_cast<double>(x)));
        case VOp::Ndtr:
            return static_cast<T>(special_math::calc_ndtr(static_cast<double>(x)));
        case VOp::NdtrI:
            return static_cast<T>(special_math::calc_ndtri(static_cast<double>(x)));
        case VOp::Erfcx:
            return static_cast<T>(special_math::calc_erfcx(static_cast<double>(x)));
        case VOp::Sinc: {
            const T px = static_cast<T>(3.14159265358979323846) * x;
            return std::fabs(px) < T(1e-30) ? T(1) : std::sin(px) / px;
        }
        case VOp::Entr:
            return x != x ? x
                 : (x > T(0) ? -x * std::log(x)
                             : (x == T(0) ? T(0)
                                          : -std::numeric_limits<T>::infinity()));
        case VOp::Logit: {
            T p = x;
            if (prm.p0 >= 0.0)
                p = std::min(std::max(p, static_cast<T>(prm.p0)),
                             T(1) - static_cast<T>(prm.p0));
            return std::log(p / (T(1) - p));
        }
        case VOp::SphBesselJ0: return spherical_j0_from_sin(x, std::sin(x));
        case VOp::I0e: return special_math::calc_i0e(x);
        case VOp::I0: return special_math::calc_i0(x);
        case VOp::I1e: return special_math::calc_i1e(x);
        case VOp::I1: return special_math::modified_bessel_i1_forward(x);
        case VOp::Lgamma: return std::lgamma(x);
        case VOp::Sigmoid: return T(1) / (T(1) + std::exp(-x));
        case VOp::LogSigmoid: {
            T z = std::min(x, static_cast<T>(0));
            return static_cast<T>(z - std::log1p(std::exp(-std::abs(x))));
        }
        case VOp::GeluNone: {
            const T kAlpha = static_cast<T>(0.70710678118654752440); // M_SQRT1_2
            return kHalf * x * (T(1) + std::erf(x * kAlpha));
        }
        case VOp::GeluTanh: {
            // scalar_gelu_approximated_with_tanh
            const T kBeta = static_cast<T>(1.41421356237309504880 * 1.12837916709551257390 * 0.5);
            const T kKappa = static_cast<T>(0.044715);
            T x_cube = x * x * x;
            T inner = kBeta * (x + kKappa * x_cube);
            return kHalf * x * (T(1) + std::tanh(inner));
        }
        case VOp::Silu: return x / (T(1) + std::exp(-x));
        case VOp::Mish: {
            T sp = std::log(T(1) + std::exp(x));
            return x * std::tanh(sp);
        }
        case VOp::Selu: {
            constexpr double lambda_ = 1.0507009873554804934193349852946;
            constexpr double alpha_ = 1.6732632423543772848170429916717;
            return x > T(0) ? x * static_cast<T>(lambda_)
                            : static_cast<T>(alpha_ * lambda_) * std::expm1(x);
        }
        case VOp::Elu: {
            const T negcoef = static_cast<T>(prm.p0); // alpha*scale
            const T poscoef = static_cast<T>(prm.p1); // scale
            const T negipt = static_cast<T>(prm.p2);  // input_scale
            return x < T(0) ? static_cast<T>(std::expm1(x * negipt) * negcoef)
                            : x * poscoef;
        }
        case VOp::Softplus: {
            const T beta = static_cast<T>(prm.p0);
            const T threshold = static_cast<T>(prm.p1);
            return x * beta > threshold
                ? x
                : static_cast<T>(std::log1p(std::exp(static_cast<T>(x * beta))) / beta);
        }
        case VOp::Hardswish: {
            T xf = x;
            T clamped = (xf + T(3) < T(0)) ? T(0) : (xf + T(3) > T(6)) ? T(6) : xf + T(3);
            return xf * clamped / T(6);
        }
        case VOp::Hardsigmoid: {
            T xf = x;
            T v = xf + T(3);
            v = v < T(0) ? T(0) : (v > T(6) ? T(6) : v);
            return v / T(6);
        }
        case VOp::LeakyRelu: {
            const T slope = static_cast<T>(prm.p0);
            T xf = x;
            return xf < T(0) ? slope * xf : xf;
        }
        case VOp::Softshrink: {
            // Inside the band the answer is x * 0: a finite value lands on
            // zero, a NaN keeps being a NaN.
            const T lam = static_cast<T>(prm.p0);
            return x > lam ? x - lam : (x < -lam ? x + lam : x * T(0));
        }
        case VOp::Threshold: {
            const T thr = static_cast<T>(prm.p0);
            const T val = static_cast<T>(prm.p1);
            return x <= thr ? val : x;
        }
        case VOp::Hardshrink: {
            // Ordered compares: a NaN fails both band arms and flows through
            // unchanged instead of being zeroed.
            const T lo = static_cast<T>(-prm.p0);
            const T hi = static_cast<T>(prm.p0);
            return (x >= lo && x <= hi) ? T(0) : x;
        }
        case VOp::Hardtanh: {
            const T lo = static_cast<T>(prm.p0);
            const T hi = static_cast<T>(prm.p1);
            return x < lo ? lo : (x > hi ? hi : x);
        }
        case VOp::Relu6: { // hardtanh(0, 6)
            return x < T(0) ? T(0) : (x > T(6) ? T(6) : x);
        }
        default: return x;
    }
}


inline bool vec_ready() {
#ifdef TP_VECUNARY_SLEEF
    return avx2_available();
#elif defined(TP_VECUNARY_NEON)
    return true;
#else
    return false;
#endif
}

// Ops whose reduced-width walk is written out as a case (rather than the
// generic fallback) in the Half and BFloat16 chunk kernels.  A caller deciding
// between that walk and an evaluate-at-Float32 pass asks here, so the answer
// cannot drift from the kernels below.
inline bool reduced_chunk_ready(VOp op) {
    switch (op) {
        // Sign-only maps and the parameterised activations, all written out
        // as their own case.
        case VOp::Abs:
        case VOp::Neg:
        case VOp::Reciprocal:
        case VOp::Elu:
        case VOp::Softplus:
        case VOp::LeakyRelu:
        case VOp::Hardtanh:
        case VOp::Softshrink:
        case VOp::Threshold:
        case VOp::Hardshrink:
        // libm-family maps and the composites built on them.
        case VOp::Exp:
        case VOp::Exp2:
        case VOp::Expm1:
        case VOp::Log:
        case VOp::Log2:
        case VOp::Log10:
        case VOp::Log1p:
        case VOp::Sin:
        case VOp::Cos:
        case VOp::Tan:
        case VOp::Asin:
        case VOp::Acos:
        case VOp::Atan:
        case VOp::Sinh:
        case VOp::Cosh:
        case VOp::Tanh:
        case VOp::Asinh:
        case VOp::Acosh:
        case VOp::Atanh:
        case VOp::Erf:
        case VOp::Erfc:
        case VOp::Lgamma:
        case VOp::Sinc:
        case VOp::Sigmoid:
        case VOp::GeluNone:
        case VOp::GeluTanh:
        case VOp::Silu:
        case VOp::Mish:
        case VOp::Selu:
            return true;
        default:
            return false;
    }
}


// Out-of-line chunk entry points (defined in VecUnaryImpl.cpp).
void run_f32(VOp op, VParams prm, const float* src, float* dst, int64_t b, int64_t e);
void run_f64(VOp op, VParams prm, const double* src, double* dst, int64_t b, int64_t e);
void run_f16(VOp op, VParams prm, const uint16_t* src, uint16_t* dst, int64_t b, int64_t e);
void run_bf16(VOp op, VParams prm, const uint16_t* src, uint16_t* dst, int64_t b, int64_t e);

} // namespace vecunary
} // namespace cpu
} // namespace tensorplay
