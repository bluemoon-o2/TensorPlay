#include "Tensor.h"
#include "TypePromotion.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Parallel.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "Utils.h"
#include "OneDNNContext.h"
#include "GradMode.h"
#include "DTypeNames.h"
#include "Complex.h"
#include "cpu/VecUnary.h"
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <vector>
#include <cmath>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <functional>
#include <cstdlib>
#include <optional>

// Dispatcher-level primitives for the linear composite (defined in
// TPXOpsGenerated.cpp; declared locally -- same pattern as Einsum.cpp).
// Dispatcher-level entry points come from the generated TPXOpsGenerated.h
// (included at the top).

// MKL dispatches AMD/Zen hosts to its generic kernel clones -- measured
// ~100x off tuned throughput on Zen4 (512^3 f32 GEMM: 291ms vs ~11ms).
// The documented debug knob doubles as the standard HPC workaround: force
// the closest Intel-tuned ISA family.  Runs once at library load, BEFORE
// the first MKL call initializes its CPU detection; an explicitly exported
// MKL_DEBUG_CPU_LIST always wins (no overwrite).
// GCC/Clang only: inline-asm CPUID, __builtin_cpu_supports, and setenv are
// all absent from MSVC, whose MKL builds ship their own dispatch tuning.
#if defined(USE_MKL) && (defined(__GNUC__) || defined(__clang__))
namespace {
struct MklAmdKernelWorkaround {
    MklAmdKernelWorkaround() {
        // __builtin_cpu_is only knows a vendor whitelist; read CPUID directly.
        unsigned __tp_ebx = 0, __tp_ecx = 0, __tp_edx = 0;
        const bool amd = ([&]() {
#if defined(__x86_64__) || defined(__i386__)
            unsigned leaf0_eax = 0;
            __asm__ volatile("cpuid"
                             : "=a"(leaf0_eax), "=b"(__tp_ebx),
                               "=c"(__tp_ecx), "=d"(__tp_edx)
                             : "a"(0));
            return __tp_ebx == 0x68747541u &&   // "Auth"
                   __tp_ecx == 0x444d4163u &&   // "cAMD"
                   __tp_edx == 0x69746e65u;     // "enti"
#else
            return false;
#endif
        })();
        if (!amd) return;
        if (!__builtin_cpu_supports("avx512f") &&
            !__builtin_cpu_supports("avx2")) return;
        if (std::getenv("MKL_DEBUG_CPU_LIST") != nullptr) return;
        setenv("MKL_DEBUG_CPU_LIST",
               __builtin_cpu_supports("avx512f") ? "SKX" : "CLX", 0);
    }
};
static MklAmdKernelWorkaround g_mkl_amd_workaround;
} // namespace
#endif // USE_MKL && (GCC || Clang)
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>


#ifdef USE_MKL
#include <mkl.h>
#elif defined(USE_BLAS)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

#ifdef USE_MKL
namespace {
struct MklLocalOneThreadGuard {
    int prev = 0;
    MklLocalOneThreadGuard() : prev(mkl_set_num_threads_local(1)) {}
    ~MklLocalOneThreadGuard() { mkl_set_num_threads_local(prev); }
};
}  // namespace
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tensorplay {
namespace cpu {

// Native F.linear CPU kernel; defined below addmm_kernel (its fast path).
Tensor linear_kernel(const Tensor& input, const Tensor& weight,
                     const std::optional<Tensor>& bias_opt);

using namespace tensorplay::parallel;

namespace {

void check_cpu_matmul_dtype(DType dtype) {
    switch (dtype) {
        case DType::Bool:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
            // rejection reads "addmm_impl_cpu_" not implemented for 'Bool'.
            TP_THROW(NotImplementedError, "\"addmm_impl_cpu_\" not implemented for '",
                     scalarTypeName(dtype), "'");
        case DType::ComplexHalf:
        case DType::BComplex32:
            TP_THROW(NotImplementedError, "\"addmm_impl_cpu_\" not implemented for '",
                     scalarTypeName(dtype), "'");
        default:
            return;
    }
}

// Naive matrix multiplication implementation (Optimized Loop Order M-K-N)
void gemm_naive(int64_t M, int64_t N, int64_t K, float alpha, const float* A, int64_t lda, const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
    // Scale C by beta first
    if (beta == 0.0f) {
        parallel_for(0, M, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m) {
            std::memset(C + m * ldc, 0, N * sizeof(float));
        }
        });
    } else if (beta != 1.0f) {
        parallel_for(0, M, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                C[m * ldc + n] *= beta;
            }
        }
        });
    }

    // Accumulate alpha * A * B
    // Loop order M-K-N optimizes cache access for RowMajor matrices B and C
    parallel_for(0, M, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            float a_val = alpha * A[m * lda + k];
            // Vectorization friendly inner loop
            for (int64_t n = 0; n < N; ++n) {
                C[m * ldc + n] += a_val * B[k * ldb + n];
            }
        }
    }
    });
}

// Generic strided GEMM used by matmul for dtypes that do not have a BLAS or
// oneDNN fast path.  The inputs are deliberately addressed through strides so
// batched matmul can consume transposed and broadcast-selected matrix views
// without flattening an expanded (zero-stride) tensor.
template <typename T>
struct MatmulAccumType {
    using type = T;
};

// Integral matmul returns the input dtype.  Accumulate in unsigned arithmetic
// wide enough to make the two's-complement wrap explicit instead of relying on
template <> struct MatmulAccumType<int8_t> { using type = uint32_t; };
template <> struct MatmulAccumType<int16_t> { using type = uint32_t; };
template <> struct MatmulAccumType<int32_t> { using type = uint64_t; };
#if defined(__SIZEOF_INT128__)
template <> struct MatmulAccumType<int64_t> { using type = unsigned __int128; };
#else
// MSVC on x86-64 has no __int128; the two's-complement wrap of uint64_t
// still yields the low 64 bits the integer matmul keeps.
template <> struct MatmulAccumType<int64_t> { using type = uint64_t; };
#endif
template <> struct MatmulAccumType<uint8_t> { using type = uint32_t; };
template <> struct MatmulAccumType<uint16_t> { using type = uint32_t; };
template <> struct MatmulAccumType<uint32_t> { using type = uint64_t; };
#if defined(__SIZEOF_INT128__)
template <> struct MatmulAccumType<uint64_t> { using type = unsigned __int128; };
#else
template <> struct MatmulAccumType<uint64_t> { using type = uint64_t; };
#endif
template <> struct MatmulAccumType<Half> { using type = float; };
template <> struct MatmulAccumType<BFloat16> { using type = float; };
template <> struct MatmulAccumType<complex<Half>> { using type = complex<float>; };
template <> struct MatmulAccumType<complex<BFloat16>> { using type = complex<float>; };

template <typename T>
typename MatmulAccumType<T>::type matmul_to_accum(const T& value) {
    return static_cast<typename MatmulAccumType<T>::type>(value);
}

inline complex<float> matmul_to_accum(const complex<Half>& value) {
    return {static_cast<float>(value.real()), static_cast<float>(value.imag())};
}

inline complex<float> matmul_to_accum(const complex<BFloat16>& value) {
    return {static_cast<float>(value.real()), static_cast<float>(value.imag())};
}

template <typename T>
void gemm_strided(
    int64_t M, int64_t N, int64_t K,
    const T* A, int64_t a_stride0, int64_t a_stride1,
    const T* B, int64_t b_stride0, int64_t b_stride1,
    T* C, int64_t c_stride0, int64_t c_stride1) {
    using AccT = typename MatmulAccumType<T>::type;
    parallel_for(0, M, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                AccT acc{};
                for (int64_t k = 0; k < K; ++k) {
                    acc += matmul_to_accum(A[m * a_stride0 + k * a_stride1]) *
                           matmul_to_accum(B[k * b_stride0 + n * b_stride1]);
                }
                C[m * c_stride0 + n * c_stride1] = static_cast<T>(acc);
            }
        }
    });
}

void gemm_strided_dispatch(
    const Tensor& self, const Tensor& other, Tensor& result,
    int64_t M, int64_t N, int64_t K) {
    if (self.dtype() == DType::Bool) {
        TP_THROW(NotImplementedError, "matmul: Bool is not supported on CPU");
    }

#define MATMUL_CASE(ctype, name) \
    case DType::name: \
        gemm_strided<ctype>(M, N, K, \
            self.data_ptr<ctype>(), self.stride(0), self.stride(1), \
            other.data_ptr<ctype>(), other.stride(0), other.stride(1), \
            result.data_ptr<ctype>(), result.stride(0), result.stride(1)); \
        return;

    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(MATMUL_CASE)
        case DType::ComplexHalf:
            gemm_strided<complex<Half>>(
                M, N, K, self.data_ptr<complex<Half>>(), self.stride(0), self.stride(1),
                other.data_ptr<complex<Half>>(), other.stride(0), other.stride(1),
                result.data_ptr<complex<Half>>(), result.stride(0), result.stride(1));
            return;
        case DType::ComplexFloat:
            gemm_strided<complex<float>>(
                M, N, K, self.data_ptr<complex<float>>(), self.stride(0), self.stride(1),
                other.data_ptr<complex<float>>(), other.stride(0), other.stride(1),
                result.data_ptr<complex<float>>(), result.stride(0), result.stride(1));
            return;
        case DType::ComplexDouble:
            gemm_strided<complex<double>>(
                M, N, K, self.data_ptr<complex<double>>(), self.stride(0), self.stride(1),
                other.data_ptr<complex<double>>(), other.stride(0), other.stride(1),
                result.data_ptr<complex<double>>(), result.stride(0), result.stride(1));
            return;
        case DType::BComplex32:
            gemm_strided<complex<BFloat16>>(
                M, N, K, self.data_ptr<complex<BFloat16>>(), self.stride(0), self.stride(1),
                other.data_ptr<complex<BFloat16>>(), other.stride(0), other.stride(1),
                result.data_ptr<complex<BFloat16>>(), result.stride(0), result.stride(1));
            return;
        default:
            TP_THROW(NotImplementedError, "matmul: unsupported dtype on CPU");
    }
#undef MATMUL_CASE
}

// The generic TensorIterator binary path is deliberately dtype-polymorphic,
// but its per-element BF16/F16 conversion is too expensive for the GEMM
// epilogue in Muon's Newton-Schulz loop.  Keep this narrow helper local to
// addmm: one pass over the already-contiguous result, with the same
// round-to-dtype store semantics as the public pointwise operation.
template <typename T>
void low_precision_gemm_epilogue(Tensor& result, const Tensor& seed,
                                 bool has_seed, float alpha, float beta) {
    T* dst = result.data_ptr<T>();
    const T* src = has_seed ? seed.data_ptr<T>() : nullptr;
    const int64_t n = result.numel();
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        if (has_seed) {
            if (alpha == 1.0f) {
                for (int64_t i = begin; i < end; ++i) {
                    dst[i] = static_cast<T>(static_cast<float>(dst[i]) +
                                             beta * static_cast<float>(src[i]));
                }
            } else {
                for (int64_t i = begin; i < end; ++i) {
                    dst[i] = static_cast<T>(alpha * static_cast<float>(dst[i]) +
                                             beta * static_cast<float>(src[i]));
                }
            }
        } else if (alpha != 1.0f) {
            for (int64_t i = begin; i < end; ++i) {
                dst[i] = static_cast<T>(alpha * static_cast<float>(dst[i]));
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Fast vectorized GEMM epilogue and low-precision conversion helpers.
// All target-attributed x86_64 helpers are standalone static functions (never
// lambdas) and gated on runtime CPUID checks.
// ---------------------------------------------------------------------------
namespace {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool la_has_avx512f() {
    static const bool ok = __builtin_cpu_supports("avx512f");
    return ok;
}

inline bool la_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
}

inline bool la_has_avx2_fma() {
    static const bool ok =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

inline bool la_has_avx2_fma_f16c() {
    static const bool ok = __builtin_cpu_supports("avx2") &&
                           __builtin_cpu_supports("fma") &&
                           __builtin_cpu_supports("f16c");
    return ok;
}

__attribute__((target("avx512f"), noinline))
static void la_add_contig_f32_avx512(float* __restrict__ out,
                                     const float* __restrict__ src,
                                     int64_t n, float beta) {
    int64_t i = 0;
    if (beta == 1.0f) {
        for (; i + 64 <= n; i += 64) {
            _mm512_storeu_ps(out + i,      _mm512_add_ps(_mm512_loadu_ps(out + i),      _mm512_loadu_ps(src + i)));
            _mm512_storeu_ps(out + i + 16, _mm512_add_ps(_mm512_loadu_ps(out + i + 16), _mm512_loadu_ps(src + i + 16)));
            _mm512_storeu_ps(out + i + 32, _mm512_add_ps(_mm512_loadu_ps(out + i + 32), _mm512_loadu_ps(src + i + 32)));
            _mm512_storeu_ps(out + i + 48, _mm512_add_ps(_mm512_loadu_ps(out + i + 48), _mm512_loadu_ps(src + i + 48)));
        }
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(out + i), _mm512_loadu_ps(src + i)));
        }
        for (; i < n; ++i) out[i] += src[i];
    } else {
        const __m512 vb = _mm512_set1_ps(beta);
        for (; i + 64 <= n; i += 64) {
            _mm512_storeu_ps(out + i,      _mm512_fmadd_ps(vb, _mm512_loadu_ps(src + i),      _mm512_loadu_ps(out + i)));
            _mm512_storeu_ps(out + i + 16, _mm512_fmadd_ps(vb, _mm512_loadu_ps(src + i + 16), _mm512_loadu_ps(out + i + 16)));
            _mm512_storeu_ps(out + i + 32, _mm512_fmadd_ps(vb, _mm512_loadu_ps(src + i + 32), _mm512_loadu_ps(out + i + 32)));
            _mm512_storeu_ps(out + i + 48, _mm512_fmadd_ps(vb, _mm512_loadu_ps(src + i + 48), _mm512_loadu_ps(out + i + 48)));
        }
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_fmadd_ps(vb, _mm512_loadu_ps(src + i), _mm512_loadu_ps(out + i)));
        }
        for (; i < n; ++i) out[i] += beta * src[i];
    }
}

__attribute__((target("avx2,fma"), noinline))
static void la_add_contig_f32_avx2(float* __restrict__ out,
                                   const float* __restrict__ src,
                                   int64_t n, float beta) {
    int64_t i = 0;
    if (beta == 1.0f) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(out + i,      _mm256_add_ps(_mm256_loadu_ps(out + i),      _mm256_loadu_ps(src + i)));
            _mm256_storeu_ps(out + i + 8,  _mm256_add_ps(_mm256_loadu_ps(out + i + 8),  _mm256_loadu_ps(src + i + 8)));
            _mm256_storeu_ps(out + i + 16, _mm256_add_ps(_mm256_loadu_ps(out + i + 16), _mm256_loadu_ps(src + i + 16)));
            _mm256_storeu_ps(out + i + 24, _mm256_add_ps(_mm256_loadu_ps(out + i + 24), _mm256_loadu_ps(src + i + 24)));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i), _mm256_loadu_ps(src + i)));
        }
        for (; i < n; ++i) out[i] += src[i];
    } else {
        const __m256 vb = _mm256_set1_ps(beta);
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(out + i,      _mm256_fmadd_ps(vb, _mm256_loadu_ps(src + i),      _mm256_loadu_ps(out + i)));
            _mm256_storeu_ps(out + i + 8,  _mm256_fmadd_ps(vb, _mm256_loadu_ps(src + i + 8),  _mm256_loadu_ps(out + i + 8)));
            _mm256_storeu_ps(out + i + 16, _mm256_fmadd_ps(vb, _mm256_loadu_ps(src + i + 16), _mm256_loadu_ps(out + i + 16)));
            _mm256_storeu_ps(out + i + 24, _mm256_fmadd_ps(vb, _mm256_loadu_ps(src + i + 24), _mm256_loadu_ps(out + i + 24)));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vb, _mm256_loadu_ps(src + i), _mm256_loadu_ps(out + i)));
        }
        for (; i < n; ++i) out[i] += beta * src[i];
    }
}

__attribute__((target("avx512f"), noinline))
static void la_add_scalar_f32_avx512(float* __restrict__ out, int64_t n, float val) {
    const __m512 vv = _mm512_set1_ps(val);
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        _mm512_storeu_ps(out + i,      _mm512_add_ps(_mm512_loadu_ps(out + i),      vv));
        _mm512_storeu_ps(out + i + 16, _mm512_add_ps(_mm512_loadu_ps(out + i + 16), vv));
        _mm512_storeu_ps(out + i + 32, _mm512_add_ps(_mm512_loadu_ps(out + i + 32), vv));
        _mm512_storeu_ps(out + i + 48, _mm512_add_ps(_mm512_loadu_ps(out + i + 48), vv));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(out + i), vv));
    }
    for (; i < n; ++i) out[i] += val;
}

__attribute__((target("avx2,fma"), noinline))
static void la_add_scalar_f32_avx2(float* __restrict__ out, int64_t n, float val) {
    const __m256 vv = _mm256_set1_ps(val);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm256_storeu_ps(out + i,      _mm256_add_ps(_mm256_loadu_ps(out + i),      vv));
        _mm256_storeu_ps(out + i + 8,  _mm256_add_ps(_mm256_loadu_ps(out + i + 8),  vv));
        _mm256_storeu_ps(out + i + 16, _mm256_add_ps(_mm256_loadu_ps(out + i + 16), vv));
        _mm256_storeu_ps(out + i + 24, _mm256_add_ps(_mm256_loadu_ps(out + i + 24), vv));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i), vv));
    }
    for (; i < n; ++i) out[i] += val;
}

__attribute__((target("avx512f"), noinline))
static void la_add_contig_f64_avx512(double* __restrict__ out,
                                     const double* __restrict__ src,
                                     int64_t n, double beta) {
    int64_t i = 0;
    if (beta == 1.0) {
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_pd(out + i,      _mm512_add_pd(_mm512_loadu_pd(out + i),      _mm512_loadu_pd(src + i)));
            _mm512_storeu_pd(out + i + 8,  _mm512_add_pd(_mm512_loadu_pd(out + i + 8),  _mm512_loadu_pd(src + i + 8)));
            _mm512_storeu_pd(out + i + 16, _mm512_add_pd(_mm512_loadu_pd(out + i + 16), _mm512_loadu_pd(src + i + 16)));
            _mm512_storeu_pd(out + i + 24, _mm512_add_pd(_mm512_loadu_pd(out + i + 24), _mm512_loadu_pd(src + i + 24)));
        }
        for (; i + 8 <= n; i += 8) {
            _mm512_storeu_pd(out + i, _mm512_add_pd(_mm512_loadu_pd(out + i), _mm512_loadu_pd(src + i)));
        }
        for (; i < n; ++i) out[i] += src[i];
    } else {
        const __m512d vb = _mm512_set1_pd(beta);
        for (; i + 32 <= n; i += 32) {
            _mm512_storeu_pd(out + i,      _mm512_fmadd_pd(vb, _mm512_loadu_pd(src + i),      _mm512_loadu_pd(out + i)));
            _mm512_storeu_pd(out + i + 8,  _mm512_fmadd_pd(vb, _mm512_loadu_pd(src + i + 8),  _mm512_loadu_pd(out + i + 8)));
            _mm512_storeu_pd(out + i + 16, _mm512_fmadd_pd(vb, _mm512_loadu_pd(src + i + 16), _mm512_loadu_pd(out + i + 16)));
            _mm512_storeu_pd(out + i + 24, _mm512_fmadd_pd(vb, _mm512_loadu_pd(src + i + 24), _mm512_loadu_pd(out + i + 24)));
        }
        for (; i + 8 <= n; i += 8) {
            _mm512_storeu_pd(out + i, _mm512_fmadd_pd(vb, _mm512_loadu_pd(src + i), _mm512_loadu_pd(out + i)));
        }
        for (; i < n; ++i) out[i] += beta * src[i];
    }
}

__attribute__((target("avx2,fma"), noinline))
static void la_add_contig_f64_avx2(double* __restrict__ out,
                                   const double* __restrict__ src,
                                   int64_t n, double beta) {
    int64_t i = 0;
    if (beta == 1.0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(out + i,      _mm256_add_pd(_mm256_loadu_pd(out + i),      _mm256_loadu_pd(src + i)));
            _mm256_storeu_pd(out + i + 4,  _mm256_add_pd(_mm256_loadu_pd(out + i + 4),  _mm256_loadu_pd(src + i + 4)));
            _mm256_storeu_pd(out + i + 8,  _mm256_add_pd(_mm256_loadu_pd(out + i + 8),  _mm256_loadu_pd(src + i + 8)));
            _mm256_storeu_pd(out + i + 12, _mm256_add_pd(_mm256_loadu_pd(out + i + 12), _mm256_loadu_pd(src + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(out + i, _mm256_add_pd(_mm256_loadu_pd(out + i), _mm256_loadu_pd(src + i)));
        }
        for (; i < n; ++i) out[i] += src[i];
    } else {
        const __m256d vb = _mm256_set1_pd(beta);
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_pd(out + i,      _mm256_fmadd_pd(vb, _mm256_loadu_pd(src + i),      _mm256_loadu_pd(out + i)));
            _mm256_storeu_pd(out + i + 4,  _mm256_fmadd_pd(vb, _mm256_loadu_pd(src + i + 4),  _mm256_loadu_pd(out + i + 4)));
            _mm256_storeu_pd(out + i + 8,  _mm256_fmadd_pd(vb, _mm256_loadu_pd(src + i + 8),  _mm256_loadu_pd(out + i + 8)));
            _mm256_storeu_pd(out + i + 12, _mm256_fmadd_pd(vb, _mm256_loadu_pd(src + i + 12), _mm256_loadu_pd(out + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(out + i, _mm256_fmadd_pd(vb, _mm256_loadu_pd(src + i), _mm256_loadu_pd(out + i)));
        }
        for (; i < n; ++i) out[i] += beta * src[i];
    }
}

__attribute__((target("avx512f"), noinline))
static void la_f16_to_f32_avx512(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_ps(dst + i,      _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
        _mm512_storeu_ps(dst + i + 16, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16))));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
    const auto* hs = reinterpret_cast<const Half*>(src);
    for (; i < n; ++i) dst[i] = static_cast<float>(hs[i]);
}

__attribute__((target("avx512f"), noinline))
static void la_f32_to_f16_avx512(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16),
                            _mm512_cvtps_ph(_mm512_loadu_ps(src + i + 16), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    auto* hd = reinterpret_cast<Half*>(dst);
    for (; i < n; ++i) hd[i] = static_cast<Half>(src[i]);
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void la_f16_to_f32_avx2(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
        _mm256_storeu_ps(dst + i + 8, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8))));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    }
    const auto* hs = reinterpret_cast<const Half*>(src);
    for (; i < n; ++i) dst[i] = static_cast<float>(hs[i]);
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void la_f32_to_f16_avx2(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i + 8), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    auto* hd = reinterpret_cast<Half*>(dst);
    for (; i < n; ++i) hd[i] = static_cast<Half>(src[i]);
}

__attribute__((target("avx512f"), noinline))
static void la_bf16_to_f32_avx512(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_ps(dst + i,      _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))), 16)));
        _mm512_storeu_ps(dst + i + 16, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16))), 16)));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))), 16)));
    }
    const auto* bs = reinterpret_cast<const BFloat16*>(src);
    for (; i < n; ++i) dst[i] = static_cast<float>(bs[i]);
}

__attribute__((target("avx512f"), noinline))
static void la_f32_to_bf16_avx512(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i v_7fff = _mm512_set1_epi32(0x7FFF);
    const __m512i v_abs = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_inf = _mm512_set1_epi32(0x7F800000);
    const __m512i v_qnan = _mm512_set1_epi32(0x0040);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i u = _mm512_castps_si512(_mm512_loadu_ps(src + i));
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
        const __m512i bias = _mm512_add_epi32(v_7fff, lsb);
        const __mmask16 is_nan = _mm512_cmpgt_epi32_mask(_mm512_and_si512(u, v_abs), v_inf);
        const __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
        const __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(u, 16), v_qnan);
        const __m512i res = _mm512_mask_blend_epi32(is_nan, rounded, nan_val);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm512_cvtepi32_epi16(res));
    }
    auto* bd = reinterpret_cast<BFloat16*>(dst);
    for (; i < n; ++i) bd[i] = static_cast<BFloat16>(src[i]);
}

__attribute__((target("avx2,fma"), noinline))
static void la_bf16_to_f32_avx2(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))), 16)));
        _mm256_storeu_ps(dst + i + 8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 8))), 16)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))), 16)));
    }
    const auto* bs = reinterpret_cast<const BFloat16*>(src);
    for (; i < n; ++i) dst[i] = static_cast<float>(bs[i]);
}

__attribute__((target("avx2,fma"), noinline))
static void la_f32_to_bf16_avx2(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const __m256i v_one = _mm256_set1_epi32(1);
    const __m256i v_7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i v_abs = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_inf = _mm256_set1_epi32(0x7F800000);
    const __m256i v_qnan = _mm256_set1_epi32(0x0040);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i u = _mm256_castps_si256(_mm256_loadu_ps(src + i));
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_one);
        const __m256i bias = _mm256_add_epi32(v_7fff, lsb);
        const __m256i is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, v_abs), v_inf);
        const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
        const __m256i nan_val = _mm256_or_si256(_mm256_srli_epi32(u, 16), v_qnan);
        const __m256i res = _mm256_blendv_epi8(rounded, nan_val, is_nan);
        const __m128i lo = _mm256_castsi256_si128(res);
        const __m128i hi = _mm256_extracti128_si256(res, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(lo, hi));
    }
    auto* bd = reinterpret_cast<BFloat16*>(dst);
    for (; i < n; ++i) bd[i] = static_cast<BFloat16>(src[i]);
}
#elif defined(__aarch64__)
static void la_add_contig_f32_neon(float* __restrict__ out,
                                   const float* __restrict__ src,
                                   int64_t n, float beta) {
    int64_t i = 0;
    if (beta == 1.0f) {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(out + i,      vaddq_f32(vld1q_f32(out + i),      vld1q_f32(src + i)));
            vst1q_f32(out + i + 4,  vaddq_f32(vld1q_f32(out + i + 4),  vld1q_f32(src + i + 4)));
            vst1q_f32(out + i + 8,  vaddq_f32(vld1q_f32(out + i + 8),  vld1q_f32(src + i + 8)));
            vst1q_f32(out + i + 12, vaddq_f32(vld1q_f32(out + i + 12), vld1q_f32(src + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(out + i, vaddq_f32(vld1q_f32(out + i), vld1q_f32(src + i)));
        }
        for (; i < n; ++i) out[i] += src[i];
    } else {
        const float32x4_t vb = vdupq_n_f32(beta);
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(out + i,      vfmaq_f32(vld1q_f32(out + i),      vb, vld1q_f32(src + i)));
            vst1q_f32(out + i + 4,  vfmaq_f32(vld1q_f32(out + i + 4),  vb, vld1q_f32(src + i + 4)));
            vst1q_f32(out + i + 8,  vfmaq_f32(vld1q_f32(out + i + 8),  vb, vld1q_f32(src + i + 8)));
            vst1q_f32(out + i + 12, vfmaq_f32(vld1q_f32(out + i + 12), vb, vld1q_f32(src + i + 12)));
        }
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), vb, vld1q_f32(src + i)));
        }
        for (; i < n; ++i) out[i] += beta * src[i];
    }
}

static void la_add_scalar_f32_neon(float* __restrict__ out, int64_t n, float val) {
    const float32x4_t vv = vdupq_n_f32(val);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out + i,      vaddq_f32(vld1q_f32(out + i),      vv));
        vst1q_f32(out + i + 4,  vaddq_f32(vld1q_f32(out + i + 4),  vv));
        vst1q_f32(out + i + 8,  vaddq_f32(vld1q_f32(out + i + 8),  vv));
        vst1q_f32(out + i + 12, vaddq_f32(vld1q_f32(out + i + 12), vv));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vaddq_f32(vld1q_f32(out + i), vv));
    }
    for (; i < n; ++i) out[i] += val;
}

static void la_add_contig_f64_neon(double* __restrict__ out,
                                   const double* __restrict__ src,
                                   int64_t n, double beta) {
    int64_t i = 0;
    if (beta == 1.0) {
        for (; i + 8 <= n; i += 8) {
            vst1q_f64(out + i,     vaddq_f64(vld1q_f64(out + i),     vld1q_f64(src + i)));
            vst1q_f64(out + i + 2, vaddq_f64(vld1q_f64(out + i + 2), vld1q_f64(src + i + 2)));
            vst1q_f64(out + i + 4, vaddq_f64(vld1q_f64(out + i + 4), vld1q_f64(src + i + 4)));
            vst1q_f64(out + i + 6, vaddq_f64(vld1q_f64(out + i + 6), vld1q_f64(src + i + 6)));
        }
        for (; i + 2 <= n; i += 2) {
            vst1q_f64(out + i, vaddq_f64(vld1q_f64(out + i), vld1q_f64(src + i)));
        }
        for (; i < n; ++i) out[i] += src[i];
    } else {
        const float64x2_t vb = vdupq_n_f64(beta);
        for (; i + 8 <= n; i += 8) {
            vst1q_f64(out + i,     vfmaq_f64(vld1q_f64(out + i),     vb, vld1q_f64(src + i)));
            vst1q_f64(out + i + 2, vfmaq_f64(vld1q_f64(out + i + 2), vb, vld1q_f64(src + i + 2)));
            vst1q_f64(out + i + 4, vfmaq_f64(vld1q_f64(out + i + 4), vb, vld1q_f64(src + i + 4)));
            vst1q_f64(out + i + 6, vfmaq_f64(vld1q_f64(out + i + 6), vb, vld1q_f64(src + i + 6)));
        }
        for (; i + 2 <= n; i += 2) {
            vst1q_f64(out + i, vfmaq_f64(vld1q_f64(out + i), vb, vld1q_f64(src + i)));
        }
        for (; i < n; ++i) out[i] += beta * src[i];
    }
}

static void la_f16_to_f32_neon(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i,      vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
        vst1q_f32(dst + i + 4,  vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i + 4))));
        vst1q_f32(dst + i + 8,  vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i + 8))));
        vst1q_f32(dst + i + 12, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i + 12))));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
    }
    const auto* hs = reinterpret_cast<const Half*>(src);
    for (; i < n; ++i) dst[i] = static_cast<float>(hs[i]);
}

static void la_f32_to_f16_neon(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1_u16(dst + i,      vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
        vst1_u16(dst + i + 4,  vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i + 4))));
        vst1_u16(dst + i + 8,  vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i + 8))));
        vst1_u16(dst + i + 12, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i + 12))));
    }
    for (; i + 4 <= n; i += 4) {
        vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
    }
    auto* hd = reinterpret_cast<Half*>(dst);
    for (; i < n; ++i) hd[i] = static_cast<Half>(src[i]);
}

static void la_bf16_to_f32_neon(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i,      vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(src + i)), 16)));
        vst1q_f32(dst + i + 4,  vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(src + i + 4)), 16)));
        vst1q_f32(dst + i + 8,  vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(src + i + 8)), 16)));
        vst1q_f32(dst + i + 12, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(src + i + 12)), 16)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(src + i)), 16)));
    }
    const auto* bs = reinterpret_cast<const BFloat16*>(src);
    for (; i < n; ++i) dst[i] = static_cast<float>(bs[i]);
}

static void la_f32_to_bf16_neon(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const uint32x4_t v_one = vdupq_n_u32(1);
    const uint32x4_t v_7fff = vdupq_n_u32(0x7FFF);
    const uint32x4_t v_abs = vdupq_n_u32(0x7FFFFFFF);
    const uint32x4_t v_inf = vdupq_n_u32(0x7F800000);
    const uint32x4_t v_qnan = vdupq_n_u32(0x0040);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(src + i));
        const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), v_one);
        const uint32x4_t bias = vaddq_u32(v_7fff, lsb);
        const uint32x4_t is_nan = vcgtq_u32(vandq_u32(u, v_abs), v_inf);
        const uint32x4_t rounded = vshrq_n_u32(vaddq_u32(u, bias), 16);
        const uint32x4_t nan_val = vorrq_u32(vshrq_n_u32(u, 16), v_qnan);
        vst1_u16(dst + i, vmovn_u32(vbslq_u32(is_nan, nan_val, rounded)));
    }
    auto* bd = reinterpret_cast<BFloat16*>(dst);
    for (; i < n; ++i) bd[i] = static_cast<BFloat16>(src[i]);
}
#endif

static void la_add_contig_f32_serial(float* __restrict__ out,
                                     const float* __restrict__ src,
                                     int64_t n, float beta) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (la_has_avx512f()) { la_add_contig_f32_avx512(out, src, n, beta); return; }
    if (la_has_avx2_fma()) { la_add_contig_f32_avx2(out, src, n, beta); return; }
#elif defined(__aarch64__)
    la_add_contig_f32_neon(out, src, n, beta);
    return;
#endif
    if (beta == 1.0f) {
        for (int64_t i = 0; i < n; ++i) out[i] += src[i];
    } else {
        for (int64_t i = 0; i < n; ++i) out[i] += beta * src[i];
    }
}

static void la_add_scalar_f32_serial(float* __restrict__ out, int64_t n, float val) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (la_has_avx512f()) { la_add_scalar_f32_avx512(out, n, val); return; }
    if (la_has_avx2_fma()) { la_add_scalar_f32_avx2(out, n, val); return; }
#elif defined(__aarch64__)
    la_add_scalar_f32_neon(out, n, val);
    return;
#endif
    for (int64_t i = 0; i < n; ++i) out[i] += val;
}

static void la_add_contig_f64_serial(double* __restrict__ out,
                                     const double* __restrict__ src,
                                     int64_t n, double beta) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (la_has_avx512f()) { la_add_contig_f64_avx512(out, src, n, beta); return; }
    if (la_has_avx2_fma()) { la_add_contig_f64_avx2(out, src, n, beta); return; }
#elif defined(__aarch64__)
    la_add_contig_f64_neon(out, src, n, beta);
    return;
#endif
    if (beta == 1.0) {
        for (int64_t i = 0; i < n; ++i) out[i] += src[i];
    } else {
        for (int64_t i = 0; i < n; ++i) out[i] += beta * src[i];
    }
}

static void epilogue_add_contig_f32(float* out, const float* src, int64_t n, float beta) {
    if (n <= GRAIN_SIZE) {
        la_add_contig_f32_serial(out, src, n, beta);
        return;
    }
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
        la_add_contig_f32_serial(out + b, src + b, e - b, beta);
    });
}

static void epilogue_add_row_f32(float* out, const float* bias, int64_t M, int64_t N, float beta) {
    if (M * N <= GRAIN_SIZE) {
        for (int64_t m = 0; m < M; ++m) la_add_contig_f32_serial(out + m * N, bias, N, beta);
        return;
    }
    const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(N, 1));
    parallel_for(0, M, grain, [&](int64_t mb, int64_t me) {
        for (int64_t m = mb; m < me; ++m) la_add_contig_f32_serial(out + m * N, bias, N, beta);
    });
}

static void epilogue_add_scalar_f32(float* out, int64_t n, float val) {
    if (n <= GRAIN_SIZE) {
        la_add_scalar_f32_serial(out, n, val);
        return;
    }
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
        la_add_scalar_f32_serial(out + b, e - b, val);
    });
}

static void epilogue_add_col_f32(float* out, const float* col, int64_t M, int64_t N, float beta) {
    if (M * N <= GRAIN_SIZE) {
        for (int64_t m = 0; m < M; ++m) la_add_scalar_f32_serial(out + m * N, N, beta * col[m]);
        return;
    }
    const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(N, 1));
    parallel_for(0, M, grain, [&](int64_t mb, int64_t me) {
        for (int64_t m = mb; m < me; ++m) la_add_scalar_f32_serial(out + m * N, N, beta * col[m]);
    });
}

static void epilogue_add_contig_f64(double* out, const double* src, int64_t n, double beta) {
    if (n <= GRAIN_SIZE) {
        la_add_contig_f64_serial(out, src, n, beta);
        return;
    }
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
        la_add_contig_f64_serial(out + b, src + b, e - b, beta);
    });
}

static void epilogue_add_row_f64(double* out, const double* bias, int64_t M, int64_t N, double beta) {
    if (M * N <= GRAIN_SIZE) {
        for (int64_t m = 0; m < M; ++m) la_add_contig_f64_serial(out + m * N, bias, N, beta);
        return;
    }
    const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(N, 1));
    parallel_for(0, M, grain, [&](int64_t mb, int64_t me) {
        for (int64_t m = mb; m < me; ++m) la_add_contig_f64_serial(out + m * N, bias, N, beta);
    });
}

static void epilogue_add_scalar_f64(double* out, int64_t n, double val) {
    if (n <= GRAIN_SIZE) {
        for (int64_t i = 0; i < n; ++i) out[i] += val;
        return;
    }
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) out[i] += val;
    });
}

static void epilogue_add_col_f64(double* out, const double* col, int64_t M, int64_t N, double beta) {
    const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(N, 1));
    parallel_for(0, M, grain, [&](int64_t mb, int64_t me) {
        for (int64_t m = mb; m < me; ++m) {
            const double v = beta * col[m];
            double* row = out + m * N;
            for (int64_t j = 0; j < N; ++j) row[j] += v;
        }
    });
}

static void la_convert_lowp_to_f32(DType dt, const void* src, float* dst, int64_t n) {
    auto run = [&](int64_t b, int64_t e) {
        const int64_t cnt = e - b;
        if (dt == DType::Float16) {
            const auto* s = static_cast<const uint16_t*>(src) + b;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (la_has_avx512f()) { la_f16_to_f32_avx512(s, dst + b, cnt); return; }
            if (la_has_avx2_fma_f16c()) { la_f16_to_f32_avx2(s, dst + b, cnt); return; }
#elif defined(__aarch64__)
            la_f16_to_f32_neon(s, dst + b, cnt);
            return;
#endif
            const auto* hs = static_cast<const Half*>(src) + b;
            for (int64_t i = 0; i < cnt; ++i) dst[b + i] = static_cast<float>(hs[i]);
        } else {
            const auto* s = static_cast<const uint16_t*>(src) + b;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (la_has_avx512f()) { la_bf16_to_f32_avx512(s, dst + b, cnt); return; }
            if (la_has_avx2_fma()) { la_bf16_to_f32_avx2(s, dst + b, cnt); return; }
#elif defined(__aarch64__)
            la_bf16_to_f32_neon(s, dst + b, cnt);
            return;
#endif
            const auto* bs = static_cast<const BFloat16*>(src) + b;
            for (int64_t i = 0; i < cnt; ++i) dst[b + i] = static_cast<float>(bs[i]);
        }
    };
    if (n <= GRAIN_SIZE) run(0, n);
    else parallel_for(0, n, GRAIN_SIZE, run);
}

static void la_convert_f32_to_lowp(DType dt, const float* src, void* dst, int64_t n) {
    auto run = [&](int64_t b, int64_t e) {
        const int64_t cnt = e - b;
        if (dt == DType::Float16) {
            auto* d = static_cast<uint16_t*>(dst) + b;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (la_has_avx512f()) { la_f32_to_f16_avx512(src + b, d, cnt); return; }
            if (la_has_avx2_fma_f16c()) { la_f32_to_f16_avx2(src + b, d, cnt); return; }
#elif defined(__aarch64__)
            la_f32_to_f16_neon(src + b, d, cnt);
            return;
#endif
            auto* hd = static_cast<Half*>(dst) + b;
            for (int64_t i = 0; i < cnt; ++i) hd[i] = static_cast<Half>(src[b + i]);
        } else {
            auto* d = static_cast<uint16_t*>(dst) + b;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (la_has_avx512f()) { la_f32_to_bf16_avx512(src + b, d, cnt); return; }
            if (la_has_avx2_fma()) { la_f32_to_bf16_avx2(src + b, d, cnt); return; }
#elif defined(__aarch64__)
            la_f32_to_bf16_neon(src + b, d, cnt);
            return;
#endif
            auto* bd = static_cast<BFloat16*>(dst) + b;
            for (int64_t i = 0; i < cnt; ++i) bd[i] = static_cast<BFloat16>(src[b + i]);
        }
    };
    if (n <= GRAIN_SIZE) run(0, n);
    else parallel_for(0, n, GRAIN_SIZE, run);
}

#if defined(USE_MKL) || defined(USE_BLAS)
// Fast low-precision GEMM fallback when native oneDNN matmul is absent or falls
// back to ref_matmul_t: vector-widens dense (row- or col-major) operands into
// reusable thread-local fp32 buffers, invokes cblas_sgemm directly preserving
// transpose flags, and vector-narrows back into result.
static bool mm_lowp_blas_fallback(const Tensor& self_p, const Tensor& mat2_p,
                                  Tensor& result, int64_t M, int64_t N, int64_t K) {
    const DType dt = self_p.dtype();
    if ((dt != DType::Float16 && dt != DType::BFloat16) ||
        mat2_p.dtype() != dt || result.dtype() != dt) return false;
    if (!result.is_contiguous()) return false;
    const bool a_rm = (self_p.stride(1) == 1 && self_p.stride(0) == K);
    const bool a_cm = (!a_rm && self_p.stride(0) == 1 && self_p.stride(1) == M);
    const bool b_rm = (mat2_p.stride(1) == 1 && mat2_p.stride(0) == N);
    const bool b_cm = (!b_rm && mat2_p.stride(0) == 1 && mat2_p.stride(1) == K);
    if ((!a_rm && !a_cm) || (!b_rm && !b_cm)) return false;
#ifndef USE_MKL
    if (M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) return false;
#endif
    const int64_t a_elems = M * K;
    const int64_t b_elems = K * N;
    const int64_t c_elems = M * N;
    if (a_elems > (16LL << 20) || b_elems > (16LL << 20) || c_elems > (16LL << 20)) {
        return false;
    }

    constexpr size_t kMaxLowpTlsFloats = 4ull << 20; // 16 MiB retained cap per thread
    thread_local std::vector<float> tl_buf;
    std::vector<float> local_buf;
    const size_t total = static_cast<size_t>(a_elems + b_elems + c_elems);
    float* a32 = nullptr;
    if (total <= kMaxLowpTlsFloats) {
        if (tl_buf.size() < total) {
            tl_buf.clear();
            tl_buf.reserve(total);
            tl_buf.resize(total);
        }
        a32 = tl_buf.data();
    } else {
        local_buf.resize(total);
        a32 = local_buf.data();
    }
    float* b32 = a32 + a_elems;
    float* c32 = b32 + b_elems;

    la_convert_lowp_to_f32(dt, self_p.data_ptr(), a32, a_elems);
    la_convert_lowp_to_f32(dt, mat2_p.data_ptr(), b32, b_elems);

    const CBLAS_TRANSPOSE TA = a_cm ? CblasTrans : CblasNoTrans;
    const CBLAS_TRANSPOSE TB = b_cm ? CblasTrans : CblasNoTrans;
    const int64_t lda = a_cm ? M : K;
    const int64_t ldb = b_cm ? K : N;
#ifdef USE_MKL
    cblas_sgemm(CblasRowMajor, TA, TB, M, N, K, 1.0f, a32, lda, b32, ldb, 0.0f, c32, N);
#else
    cblas_sgemm(CblasRowMajor, TA, TB, static_cast<int>(M), static_cast<int>(N),
                static_cast<int>(K), 1.0f, a32, static_cast<int>(lda),
                b32, static_cast<int>(ldb), 0.0f, c32, static_cast<int>(N));
#endif
    la_convert_f32_to_lowp(dt, c32, result.data_ptr(), c_elems);
    return true;
}
#endif

} // namespace

#ifdef USE_ONEDNN
// oneDNN primitive cache -- building a matmul::primitive_desc triggers JIT
// kernel selection costing microseconds, which dominates tiny GEMMs.
// Uses a zero-allocation stack key for ranks <= 8, user scratchpad mode with
// thread-local reusable scratchpad storage, and detects reference fallback
// (`ref`) once at primitive creation so f16/bf16 on CPUs without native ISA
// support immediately route to the vectorized BLAS path.
using namespace dnnl;

namespace {
std::mutex g_mm_pd_cache_mutex;

struct MatmulCacheKey {
    uint8_t ndims = 0;
    uint8_t dt = 0;
    uint8_t has_sum = 0;
    uint8_t has_alpha = 0;
    uint32_t sum_bits = 0;
    uint32_t alpha_bits = 0;
    int64_t vals[48] = {}; // s_dims, s_strides, w_dims, w_strides, d_dims, d_strides (max 8D each)

    bool operator==(const MatmulCacheKey& o) const {
        if (ndims != o.ndims || dt != o.dt || has_sum != o.has_sum ||
            has_alpha != o.has_alpha || sum_bits != o.sum_bits ||
            alpha_bits != o.alpha_bits) return false;
        const size_t n = static_cast<size_t>(ndims) * 6;
        return std::memcmp(vals, o.vals, n * sizeof(int64_t)) == 0;
    }
};

struct MatmulCacheKeyHash {
    size_t operator()(const MatmulCacheKey& k) const {
        size_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t x) {
            h ^= static_cast<size_t>(x) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix((static_cast<uint64_t>(k.ndims) << 24) | (static_cast<uint64_t>(k.dt) << 16) |
            (static_cast<uint64_t>(k.has_sum) << 8) | k.has_alpha);
        mix((static_cast<uint64_t>(k.sum_bits) << 32) | k.alpha_bits);
        const size_t n = static_cast<size_t>(k.ndims) * 6;
        for (size_t i = 0; i < n; ++i) mix(static_cast<uint64_t>(k.vals[i]));
        return h;
    }
};

struct CachedMatmulEntry {
    std::unique_ptr<matmul::primitive_desc> pd;
    matmul prim;
    memory::desc scratchpad_md;
    size_t scratchpad_bytes = 0;
    bool is_ref = false;
};

std::unordered_map<MatmulCacheKey, std::shared_ptr<CachedMatmulEntry>, MatmulCacheKeyHash>*
    g_mm_pd_cache = nullptr;

inline bool build_mm_cache_key(const memory::desc& s, const memory::desc& w,
                               const memory::desc& d,
                               std::optional<float> accum_sum_beta,
                               std::optional<float> output_alpha,
                               MatmulCacheKey& key) {
    const auto sd = s.get_dims();
    if (sd.size() > 8) return false;
    const auto ss = s.get_strides();
    const auto wd = w.get_dims();
    const auto ws = w.get_strides();
    const auto dd = d.get_dims();
    const auto ds = d.get_strides();
    if (wd.size() != sd.size() || dd.size() != sd.size()) return false;
    const size_t nd = sd.size();
    key.ndims = static_cast<uint8_t>(nd);
    key.dt = static_cast<uint8_t>(s.get_data_type());
    if (accum_sum_beta) {
        key.has_sum = 1;
        float f = *accum_sum_beta;
        std::memcpy(&key.sum_bits, &f, sizeof(f));
    }
    if (output_alpha) {
        key.has_alpha = 1;
        float f = *output_alpha;
        std::memcpy(&key.alpha_bits, &f, sizeof(f));
    }
    size_t idx = 0;
    for (size_t i = 0; i < nd; ++i) key.vals[idx++] = sd[i];
    for (size_t i = 0; i < nd; ++i) key.vals[idx++] = ss[i];
    for (size_t i = 0; i < nd; ++i) key.vals[idx++] = wd[i];
    for (size_t i = 0; i < nd; ++i) key.vals[idx++] = ws[i];
    for (size_t i = 0; i < nd; ++i) key.vals[idx++] = dd[i];
    for (size_t i = 0; i < nd; ++i) key.vals[idx++] = ds[i];
    return true;
}

inline void* mm_tl_scratchpad(size_t bytes, std::vector<uint8_t>& fallback) {
    constexpr size_t kMaxRetain = 16ull << 20; // 16 MiB retained cap per thread
    const size_t need = bytes + 64;
    uint8_t* base = nullptr;
    if (bytes <= kMaxRetain) {
        thread_local std::vector<uint8_t> buf;
        if (buf.size() < need) {
            buf.clear();
            buf.reserve(need);
            buf.resize(need);
        }
        base = buf.data();
    } else {
        fallback.resize(need);
        base = fallback.data();
    }
    uintptr_t p = reinterpret_cast<uintptr_t>(base);
    uintptr_t aligned = (p + 63u) & ~uintptr_t(63u);
    return reinterpret_cast<void*>(aligned);
}

std::shared_ptr<CachedMatmulEntry> cached_matmul_entry(
        engine& eng, const memory::desc& s, const memory::desc& w,
        const memory::desc& d,
        std::optional<float> accum_sum_beta = std::nullopt,
        std::optional<float> output_alpha = std::nullopt) {
    MatmulCacheKey key;
    const bool cacheable =
        build_mm_cache_key(s, w, d, accum_sum_beta, output_alpha, key);
    if (cacheable) {
        std::lock_guard<std::mutex> lk(g_mm_pd_cache_mutex);
        if (g_mm_pd_cache) {
            auto it = g_mm_pd_cache->find(key);
            if (it != g_mm_pd_cache->end() && it->second) return it->second;
        }
    }
    primitive_attr attr;
    attr.set_scratchpad_mode(scratchpad_mode::user);
    post_ops po;
    bool has_post_ops = false;
    if (output_alpha && *output_alpha != 1.0f) {
        po.append_eltwise(algorithm::eltwise_linear, *output_alpha, 0.0f);
        has_post_ops = true;
    }
    if (accum_sum_beta && *accum_sum_beta != 0.0f) {
        po.append_sum(*accum_sum_beta);
        has_post_ops = true;
    }
    if (has_post_ops) {
        attr.set_post_ops(po);
    }
    auto entry = std::make_shared<CachedMatmulEntry>();
    entry->pd = std::make_unique<matmul::primitive_desc>(eng, s, w, d, attr);
    const char* info = entry->pd->impl_info_str();
    entry->is_ref = (info != nullptr && std::strstr(info, "ref") != nullptr);
    entry->scratchpad_md = entry->pd->scratchpad_desc();
    entry->scratchpad_bytes = entry->scratchpad_md.get_size();
    if (!entry->is_ref) {
        entry->prim = matmul(*entry->pd);
    }
    if (cacheable) {
        std::lock_guard<std::mutex> lk(g_mm_pd_cache_mutex);
        if (!g_mm_pd_cache) {
            g_mm_pd_cache = new std::unordered_map<
                MatmulCacheKey, std::shared_ptr<CachedMatmulEntry>, MatmulCacheKeyHash>();
        }
        if (g_mm_pd_cache->size() >= 1024) g_mm_pd_cache->clear();
        g_mm_pd_cache->emplace(key, entry);
    }
    return entry;
}
} // namespace

// oneDNN natively accelerates bf16/f16 matmul (f32 accumulate) -- routing
// only f32 here left autocast GEMMs on a scalar fallback ~40x slower than
inline memory::data_type onednn_matmul_dt(DType t) {
    switch (t) {
        case DType::Float32:  return memory::data_type::f32;
        case DType::BFloat16: return memory::data_type::bf16;
        case DType::Float16:  return memory::data_type::f16;
        default:              return memory::data_type::f32;
    }
}

inline bool onednn_matmul_dtype_ok(DType t) {
    return t == DType::Float32 || t == DType::BFloat16 || t == DType::Float16;
}

// Keep the layout tag visible to oneDNN for the two dense layouts it can
// consume without a reorder.  An explicit-stride descriptor is semantically
// operand as `ba`; preserving that tag lets the primitive select its packed
// transposed-weight kernel (important for Muon's X @ X.T loop).
inline memory::desc onednn_2d_desc(const memory::dims& dims,
                                    memory::data_type dt,
                                    int64_t stride0, int64_t stride1) {
    if (dims.size() == 2) {
        if (stride0 == dims[1] && stride1 == 1) {
            return memory::desc(dims, dt, memory::format_tag::ab);
        }
        if (stride0 == 1 && stride1 == dims[0]) {
            return memory::desc(dims, dt, memory::format_tag::ba);
        }
    }
    return memory::desc(dims, dt, {stride0, stride1});
}

// Fused bias/beta GEMM epilogue: executes mat1 @ mat2 accumulating into a
// freshly allocated dst pre-seeded with `seed` (the broadcast-add operand),
// using the sum post-op so the final value is dst_initial * sum_scale +
// mat1@mat2 -- addmm's exact definition when alpha == 1, without ever
// materializing a separate mm temporary or a standalone elementwise add
// pass.  Weight strides are consumed natively (transposed views stay views).
std::optional<Tensor> addmm_onednn(const Tensor& input, const Tensor& mat1,
                                   const Tensor& mat2, double beta,
                                   double alpha,
                                   const Tensor& seed) {
    const auto dt_in = mat1.dtype();
    if (!onednn_matmul_dtype_ok(dt_in)) return std::nullopt;
    if (dt_in != mat2.dtype() || dt_in != input.dtype()) return std::nullopt;

    const int64_t M = mat1.size(0);
    const int64_t N = mat2.size(1);
    const bool has_seed = seed.defined();

    try {
        auto& engine = OneDNNContext::get_engine();
        auto& stream = OneDNNContext::get_stream();
        const memory::data_type dt = onednn_matmul_dt(dt_in);

        // Source/destination live in the freshly seeded buffer; the kernel
        // writes dst in place on top of the broadcast copy.
        Tensor src_contig =
            mat1.is_contiguous() ? mat1 : mat1.contiguous();

        memory::dims src_dims = {M, static_cast<int64_t>(mat1.size(1))};
        memory::dims src_strides = {src_contig.stride(0), src_contig.stride(1)};
        auto src_md = onednn_2d_desc(src_dims, dt,
                                     src_strides[0], src_strides[1]);

        memory::dims weights_dims = {static_cast<int64_t>(mat2.size(0)), N};
        memory::dims weights_strides = {mat2.stride(0), mat2.stride(1)};
        auto weights_md = onednn_2d_desc(weights_dims, dt,
                                         weights_strides[0], weights_strides[1]);

        memory::dims dst_dims = {M, N};
        memory::dims dst_strides = {N, 1};
        auto dst_md = onednn_2d_desc(dst_dims, dt,
                                     dst_strides[0], dst_strides[1]);

        std::optional<float> sum_scale;
        if (has_seed && beta != 0.0) sum_scale = static_cast<float>(beta);
        const std::optional<float> output_alpha = static_cast<float>(alpha);
        auto entry = cached_matmul_entry(engine, src_md, weights_md, dst_md,
                                         sum_scale, output_alpha);
        if (!entry || entry->is_ref) return std::nullopt;

        auto src_mem = memory(src_md, engine, src_contig.data_ptr());
        auto wei_mem = memory(weights_md, engine, mat2.data_ptr());
        void* dst_ptr;
        Tensor dst_holder;
        if (has_seed) {
            // seed was materialized contiguous {M,N} by the caller
            dst_holder = seed;
            dst_ptr = dst_holder.data_ptr();
        } else {
            dst_holder = Tensor::empty({M, N}, dt_in, mat1.device());
            dst_ptr = dst_holder.data_ptr();
        }
        auto dst_mem = memory(dst_md, engine, dst_ptr);

        std::vector<uint8_t> sp_fallback;
        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_WEIGHTS, wei_mem},
            {DNNL_ARG_DST, dst_mem}
        };
        if (entry->scratchpad_bytes > 0) {
            args.emplace(DNNL_ARG_SCRATCHPAD,
                         memory(entry->scratchpad_md, engine,
                                mm_tl_scratchpad(entry->scratchpad_bytes, sp_fallback)));
        }
        entry->prim.execute(stream, args);
        stream.wait();
        return dst_holder;
    } catch (dnnl::error& e) {
        return std::nullopt;
    }
}


// Execute a oneDNN matmul primitive with a stack-allocated C argument array
// to avoid per-call std::unordered_map<int, memory> heap allocations.
inline void onednn_matmul_exec(const matmul& prim, const stream& s,
                               const memory& src, const memory& weights,
                               const memory& dst,
                               const memory* scratch_opt = nullptr) {
    dnnl_exec_arg_t c_args[4];
    int nargs = 0;
    c_args[nargs++] = {DNNL_ARG_SRC, src.get()};
    c_args[nargs++] = {DNNL_ARG_WEIGHTS, weights.get()};
    c_args[nargs++] = {DNNL_ARG_DST, dst.get()};
    if (scratch_opt != nullptr) {
        c_args[nargs++] = {DNNL_ARG_SCRATCHPAD, scratch_opt->get()};
    }
    dnnl_status_t st = dnnl_primitive_execute(prim.get(), s.get(), nargs, c_args);
    if (st != dnnl_success) {
        throw dnnl::error(st, "could not execute a primitive");
    }
}

bool mm_onednn(const Tensor& self, const Tensor& mat2, Tensor& result,
               float output_alpha = 1.0f) {
    if (!OneDNNContext::is_enabled()) return false;
    if (!onednn_matmul_dtype_ok(self.dtype()) || self.dtype() != mat2.dtype() ||
        result.dtype() != self.dtype()) return false;

    const int64_t M = self.size(0);
    const int64_t K = self.size(1);
    const int64_t N = mat2.size(1);
    const int64_t s0 = self.stride(0), s1 = self.stride(1);
    const int64_t w0 = mat2.stride(0), w1 = mat2.stride(1);
    const int64_t d0 = result.stride(0), d1 = result.stride(1);

    try {
        auto& engine = OneDNNContext::get_engine();
        auto& stream = OneDNNContext::get_stream();
        const memory::data_type dt = onednn_matmul_dt(self.dtype());

        struct TlMm2dKey {
            int64_t M = 0, K = 0, N = 0;
            int64_t s0 = 0, s1 = 0, w0 = 0, w1 = 0, d0 = 0, d1 = 0;
            int dt_i = 0;
            uint32_t alpha_bits = 0;
            bool operator==(const TlMm2dKey& o) const {
                return M == o.M && K == o.K && N == o.N &&
                       s0 == o.s0 && s1 == o.s1 && w0 == o.w0 && w1 == o.w1 &&
                       d0 == o.d0 && d1 == o.d1 && dt_i == o.dt_i &&
                       alpha_bits == o.alpha_bits;
            }
        };
        struct TlMm2dSlot {
            TlMm2dKey key;
            std::shared_ptr<CachedMatmulEntry> entry;
            memory::desc src_md;
            memory::desc weights_md;
            memory::desc dst_md;
        };
        uint32_t alpha_bits = 0;
        std::memcpy(&alpha_bits, &output_alpha, sizeof(alpha_bits));
        const TlMm2dKey tl_key{M, K, N, s0, s1, w0, w1, d0, d1,
                               static_cast<int>(dt), alpha_bits};
        thread_local TlMm2dSlot tl_slot;

        if (!tl_slot.entry || !(tl_slot.key == tl_key)) {
            auto src_md = onednn_2d_desc({M, K}, dt, s0, s1);
            auto weights_md = onednn_2d_desc({K, N}, dt, w0, w1);
            auto dst_md = onednn_2d_desc({M, N}, dt, d0, d1);
            const std::optional<float> alpha_opt =
                (output_alpha != 1.0f) ? std::optional<float>(output_alpha) : std::nullopt;
            auto entry = cached_matmul_entry(engine, src_md, weights_md, dst_md,
                                             std::nullopt, alpha_opt);
            if (!entry || entry->is_ref) return false;
            tl_slot.key = tl_key;
            tl_slot.entry = std::move(entry);
            tl_slot.src_md = std::move(src_md);
            tl_slot.weights_md = std::move(weights_md);
            tl_slot.dst_md = std::move(dst_md);
        }

        const auto& entry = tl_slot.entry;
        auto src_mem = memory(tl_slot.src_md, engine, self.data_ptr());
        auto weights_mem = memory(tl_slot.weights_md, engine, mat2.data_ptr());
        auto dst_mem = memory(tl_slot.dst_md, engine, result.data_ptr());

        std::vector<uint8_t> sp_fallback;
        memory sp_mem;
        const memory* sp_ptr = nullptr;
        if (entry->scratchpad_bytes > 0) {
            sp_mem = memory(entry->scratchpad_md, engine,
                            mm_tl_scratchpad(entry->scratchpad_bytes, sp_fallback));
            sp_ptr = &sp_mem;
        }
        onednn_matmul_exec(entry->prim, stream, src_mem, weights_mem, dst_mem, sp_ptr);
        stream.wait();
        return true;
    } catch (dnnl::error& e) {
        return false;
    }
}

// The oneDNN matmul primitive is only efficient for contiguous or
// transposed-last-two-dims inputs whose batch dims are packed densely outside
// the matrix.  Other layouts (e.g. a permuted view whose innermost dim is a
// batch dim) make oneDNN fall back to a generic blocked kernel that can be
// orders of magnitude slower than the per-slice BLAS path, so they are
// normalized to contiguous copies before entering the primitive.
inline bool onednn_matmul_layout_ok(const Tensor& t) {
    if (t.is_contiguous()) return true;
    const int64_t d = t.dim();
    if (d < 2) return false;
    const auto& sizes = t.sizes();
    const auto& strides = t.strides();
    if (strides[d - 2] != 1 || strides[d - 1] != sizes[d - 2]) return false;
    int64_t expected = sizes[d - 2] * sizes[d - 1];
    for (int64_t i = d - 3; i >= 0; --i) {
        if (strides[i] != expected) return false;
        expected *= sizes[i];
    }
    return true;
}

bool matmul_onednn(const Tensor& src, const Tensor& weights, Tensor& dst,
                   float output_alpha = 1.0f) {
    if (!OneDNNContext::is_enabled()) return false;
    if (!onednn_matmul_dtype_ok(src.dtype()) || src.dtype() != weights.dtype() ||
        dst.dtype() != src.dtype()) return false;

    try {
        auto& engine = OneDNNContext::get_engine();
        auto& stream = OneDNNContext::get_stream();

        Tensor src_c = onednn_matmul_layout_ok(src) ? src : src.contiguous();
        Tensor weights_c = onednn_matmul_layout_ok(weights) ? weights : weights.contiguous();

        // Convert shapes and strides to memory::dims
        memory::dims src_dims = static_cast<std::vector<int64_t>>(src_c.shape());
        memory::dims src_strides = static_cast<std::vector<int64_t>>(src_c.strides());
        const memory::data_type mdt = onednn_matmul_dt(src_c.dtype());
        auto src_md = memory::desc(src_dims, mdt, src_strides);

        memory::dims weights_dims = static_cast<std::vector<int64_t>>(weights_c.shape());
        memory::dims weights_strides = static_cast<std::vector<int64_t>>(weights_c.strides());
        auto weights_md = memory::desc(weights_dims, mdt, weights_strides);

        memory::dims dst_dims = static_cast<std::vector<int64_t>>(dst.shape());
        memory::dims dst_strides = static_cast<std::vector<int64_t>>(dst.strides());
        auto dst_md = memory::desc(dst_dims, mdt, dst_strides);

        // Cached primitive (JIT selection happens once per shape)
        const std::optional<float> alpha_opt =
            (output_alpha != 1.0f) ? std::optional<float>(output_alpha) : std::nullopt;
        auto entry = cached_matmul_entry(engine, src_md, weights_md, dst_md,
                                         std::nullopt, alpha_opt);
        if (!entry || entry->is_ref) return false;

        // Create memories sharing data pointers
        auto src_mem = memory(src_md, engine, src_c.data_ptr());
        auto weights_mem = memory(weights_md, engine, weights_c.data_ptr());
        auto dst_mem = memory(dst_md, engine, dst.data_ptr());

        std::vector<uint8_t> sp_fallback;
        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_WEIGHTS, weights_mem},
            {DNNL_ARG_DST, dst_mem}
        };
        if (entry->scratchpad_bytes > 0) {
            args.emplace(DNNL_ARG_SCRATCHPAD,
                         memory(entry->scratchpad_md, engine,
                                mm_tl_scratchpad(entry->scratchpad_bytes, sp_fallback)));
        }
        entry->prim.execute(stream, args);

        stream.wait();
        return true;
    } catch (dnnl::error& e) {
        return false;
    }
}
#endif

} // anonymous namespace

// The array library's product of two float tables, written into a contiguous
// {M,N} destination.  Each operand may arrive row-major, column-major or in
// some layout neither kernel speaks, in which case it is materialized first.
static void mm_blas_f32(const Tensor& self_p, const Tensor& mat2_p,
                        Tensor& result, int64_t M, int64_t N, int64_t K) {
    bool transA = false;
    bool transB = false;
    int64_t lda = 0;
    int64_t ldb = 0;

    // Accept any non-overlapping row-major or col-major strided matrix view
    // directly in CBLAS without materializing a contiguous copy or bumping
    // TensorImpl refcounts on the fast path.
    Tensor a_tmp;
    const float* A = nullptr;
    if (self_p.stride(1) == 1 && self_p.stride(0) >= std::max<int64_t>(1, K)) {
        lda = self_p.stride(0);
        A = self_p.data_ptr<float>();
    } else if (self_p.stride(0) == 1 && self_p.stride(1) >= std::max<int64_t>(1, M)) {
        transA = true;
        lda = self_p.stride(1);
        A = self_p.data_ptr<float>();
    } else {
        a_tmp = detail::contiguous_clone(self_p);
        lda = K;
        A = a_tmp.data_ptr<float>();
    }

    Tensor b_tmp;
    const float* B = nullptr;
    if (mat2_p.stride(1) == 1 && mat2_p.stride(0) >= std::max<int64_t>(1, N)) {
        ldb = mat2_p.stride(0);
        B = mat2_p.data_ptr<float>();
    } else if (mat2_p.stride(0) == 1 && mat2_p.stride(1) >= std::max<int64_t>(1, K)) {
        transB = true;
        ldb = mat2_p.stride(1);
        B = mat2_p.data_ptr<float>();
    } else {
        b_tmp = detail::contiguous_clone(mat2_p);
        ldb = N;
        B = b_tmp.data_ptr<float>();
    }

    float* C = result.data_ptr<float>();

#if defined(USE_MKL) || defined(USE_BLAS)
    CBLAS_TRANSPOSE TransA = transA ? CblasTrans : CblasNoTrans;
    CBLAS_TRANSPOSE TransB = transB ? CblasTrans : CblasNoTrans;

#ifdef USE_MKL
    // Medium GEMMs (e.g. 128x256x128 = 4.2M MACs, 256x256x256 = 16.8M MACs):
    // MKL's libmkl_gnu_thread heuristic can intermittently drop to 1 thread in
    // this band, whereas explicit row-partitioning across parallel_for keeps
    // all workers saturated with zero false sharing and zero heap allocation
    // (small stack-captured context fits in std::function SBO).
    const int64_t nthreads = parallel::get_num_threads();
    const double macs = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    if (nthreads >= 2 && !parallel::in_parallel_region() &&
        M >= 32 * nthreads && N >= 64 && K >= 64 &&
        macs >= 2000000.0 && macs <= 20000000.0) {
        struct MmRowSplitCtx {
            const float* A;
            const float* B;
            float* C;
            int64_t M, N, K, lda, ldb, chunks;
            CBLAS_TRANSPOSE TransA, TransB;
            bool transA;
        };
        const MmRowSplitCtx ctx{A, B, C, M, N, K, lda, ldb, nthreads, TransA, TransB, transA};
        parallel::parallel_for(0, nthreads, 1, [&ctx](int64_t c0, int64_t c1) {
            MklLocalOneThreadGuard guard;
            const int64_t m0 = (ctx.M * c0) / ctx.chunks;
            const int64_t m1 = (ctx.M * c1) / ctx.chunks;
            if (m0 >= m1) return;
            const float* a_sub = ctx.transA ? (ctx.A + m0) : (ctx.A + m0 * ctx.lda);
            cblas_sgemm(CblasRowMajor, ctx.TransA, ctx.TransB,
                        m1 - m0, ctx.N, ctx.K, 1.0f, a_sub, ctx.lda, ctx.B, ctx.ldb,
                        0.0f, ctx.C + m0 * ctx.N, ctx.N);
        });
        return;
    }
    cblas_sgemm(CblasRowMajor, TransA, TransB,
                M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, N);
#else
    cblas_sgemm(CblasRowMajor, TransA, TransB,
                (int)M, (int)N, (int)K, 1.0f, A, (int)lda, B, (int)ldb, 0.0f, C, (int)N);
#endif
#else
    // Fallback to naive (no transpose support in naive yet, force clone)
    if (transA || transB || lda != K || ldb != N) {
        Tensor a_contig = self_p.contiguous();
        Tensor b_contig = mat2_p.contiguous();
        gemm_naive(M, N, K, 1.0f, a_contig.data_ptr<float>(), K, b_contig.data_ptr<float>(), N, 0.0f, C, N);
    } else {
        gemm_naive(M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
    }
#endif
}

#if defined(USE_ONEDNN) && !defined(USE_MKL)
namespace {

// A float product has two routes: the blocked kernel of the convolution
// library and the linked array library.  Neither is faster everywhere -- each
// partitions the operands differently, and a partition that suits a shape
// badly costs several times what the other route spends on it, so the choice
// cannot be read off the dimensions.  Above the primitive set-up cost the
// blocked kernel is the default, and a shape seen for the first time is timed
// through both routes; the array library takes the shape over only when it is
// faster by a margin past the spread of a single timing, so a shape the
// default already handles well is never moved off it.
enum class FloatRoute : uint8_t { kBlocked, kArray };

struct FloatRouteKey {
    int64_t M, N, K, lda, ldb, ldc, threads;
    bool operator==(const FloatRouteKey& o) const {
        return M == o.M && N == o.N && K == o.K && lda == o.lda &&
               ldb == o.ldb && ldc == o.ldc && threads == o.threads;
    }
};

struct FloatRouteKeyHash {
    size_t operator()(const FloatRouteKey& k) const {
        size_t h = std::hash<int64_t>()(k.M);
        for (int64_t v : {k.N, k.K, k.lda, k.ldb, k.ldc, k.threads}) {
            h = h * 31u + std::hash<int64_t>()(v);
        }
        return h;
    }
};

// Pick whichever route measured faster (symmetric 2-run min timing).
constexpr double kArrayRouteMargin = 1.00;

std::mutex g_float_route_mutex;
std::unordered_map<FloatRouteKey, FloatRoute, FloatRouteKeyHash> g_float_routes;

double product_us(const std::function<void()>& once) {
    const auto start = std::chrono::steady_clock::now();
    once();
    return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - start).count();
}

FloatRoute choose_float_route(const Tensor& self_p, const Tensor& mat2_p,
                              Tensor& result, const FloatRouteKey& key) {
    struct TlRouteSlot {
        FloatRouteKey key{};
        FloatRoute route = FloatRoute::kBlocked;
        bool valid = false;
    };
    thread_local TlRouteSlot tl_route;
    if (tl_route.valid && tl_route.key == key) {
        return tl_route.route;
    }
    {
        std::lock_guard<std::mutex> lk(g_float_route_mutex);
        auto it = g_float_routes.find(key);
        if (it != g_float_routes.end()) {
            tl_route.key = key;
            tl_route.route = it->second;
            tl_route.valid = true;
            return it->second;
        }
    }
    // A shape timed while the team is already busy measures the interference
    // rather than the kernel, and a caller nested in another kernel cannot
    // afford extra products: leave those on the default without recording it.
    if (in_parallel_region() || get_num_threads() <= 1) {
        return FloatRoute::kBlocked;
    }

    // Both routes write the whole destination -- the product adds nothing to
    // it -- so running one over the other only replaces an answer that was
    // already correct, and the value left behind is the product either way.
    bool blocked_worked = false;
    product_us([&] { blocked_worked = mm_onednn(self_p, mat2_p, result); });
    mm_blas_f32(self_p, mat2_p, result, key.M, key.N, key.K);
    if (!blocked_worked) {
        std::lock_guard<std::mutex> lk(g_float_route_mutex);
        if (g_float_routes.size() >= 4096) g_float_routes.clear();
        g_float_routes.emplace(key, FloatRoute::kArray);
        tl_route.key = key;
        tl_route.route = FloatRoute::kArray;
        tl_route.valid = true;
        return FloatRoute::kArray;
    }
    double blocked = product_us([&] { mm_onednn(self_p, mat2_p, result); });
    double array = product_us(
        [&] { mm_blas_f32(self_p, mat2_p, result, key.M, key.N, key.K); });
    array = std::min(array, product_us(
        [&] { mm_blas_f32(self_p, mat2_p, result, key.M, key.N, key.K); }));
    blocked = std::min(blocked, product_us([&] { mm_onednn(self_p, mat2_p, result); }));

    const FloatRoute route =
        (array * kArrayRouteMargin < blocked) ? FloatRoute::kArray
                                              : FloatRoute::kBlocked;
    {
        std::lock_guard<std::mutex> lk(g_float_route_mutex);
        if (g_float_routes.size() >= 4096) g_float_routes.clear();
        g_float_routes.emplace(key, route);
    }
    tl_route.key = key;
    tl_route.route = route;
    tl_route.valid = true;
    return route;
}

} // anonymous namespace
#endif // USE_ONEDNN && !USE_MKL

// Core GEMM writing into a caller-owned contiguous {M,N} result.  Shared by
// mm_kernel (fresh alloc) and the batched-matmul loops (output slice views)
// so the broadcast path never pays temp-alloc + copy_ per slice.
static void mm_into_impl(const Tensor& self_p, const Tensor& mat2_p,
                         Tensor& result) {
    const int64_t M = self_p.size(0);
    const int64_t K = self_p.size(1);
    const int64_t N = mat2_p.size(1);
    if (result.numel() == 0) return;
    if (K == 0) {
        // oneDNN and some BLAS implementations leave C untouched for a
        // beta*C + 0 and beta is zero for mm.
        result.fill_(Scalar(0));
        return;
    }

    if (isFloatingType(self_p.dtype())) {
        auto matrix_layout = [](const Tensor& tensor) {
            return (tensor.stride(1) == 1 &&
                    tensor.stride(0) >= std::max<int64_t>(1, tensor.size(1))) ||
                   (tensor.stride(0) == 1 &&
                    tensor.stride(1) >= std::max<int64_t>(1, tensor.size(0)));
        };
        const bool copy_a = !matrix_layout(self_p);
        const bool copy_b = !matrix_layout(mat2_p);
        if (copy_a || copy_b) {
            // Packed matrix kernels require non-overlapping rows or columns.
            // Materialize expanded and irregular views before selecting a
            // kernel so they can use the same optimized products as dense inputs.
            Tensor a = copy_a ? detail::contiguous_clone(self_p) : self_p;
            Tensor b = copy_b ? detail::contiguous_clone(mat2_p) : mat2_p;
            mm_into_impl(a, b, result);
            return;
        }
    }

    #ifdef USE_ONEDNN
    // Low-precision products try native oneDNN (hardware AMX/AVX512-FP16/BF16,
    // AVX2-VNNI-2, or ARM64 SVE BF16). cached_matmul_entry rejects ref_matmul_t
    // in O(1) so CPUs without native f16/bf16 ISA drop straight to our fast
    // SIMD convert + BLAS path below.
    const bool mm_low_precision =
        (self_p.dtype() == DType::Float16 || self_p.dtype() == DType::BFloat16);
#ifdef USE_MKL
    bool take_blocked = mm_low_precision;
#else
    static const int64_t onednn_min_macs = [] {
        if (const char* e = std::getenv("TP_MM_ONEDNN_MIN_MACS")) {
            char* end = nullptr;
            const long long v = std::strtoll(e, &end, 10);
            if (end != e && *end == '\0' && v >= 0) return static_cast<int64_t>(v);
        }
        return static_cast<int64_t>(524288);
    }();
    const bool skinny_fp32 = self_p.dtype() == DType::Float32 && (M == 1 || N == 1);
    bool take_blocked =
        mm_low_precision || (!skinny_fp32 && (M * K * N) >= onednn_min_macs);
    if (take_blocked && self_p.dtype() == DType::Float32) {
        take_blocked = choose_float_route(
                           self_p, mat2_p, result,
                           {M, N, K, self_p.stride(0), mat2_p.stride(0),
                            result.stride(0), get_num_threads()}) ==
                       FloatRoute::kBlocked;
    }
#endif
    if (take_blocked && mm_onednn(self_p, mat2_p, result)) {
        return;
    }
    #endif

    if (self_p.dtype() == DType::Float16 || self_p.dtype() == DType::BFloat16) {
#if defined(USE_MKL) || defined(USE_BLAS)
        if (mm_lowp_blas_fallback(self_p, mat2_p, result, M, N, K)) {
            return;
        }
#endif
        Tensor a32 = self_p.to(DType::Float32);
        Tensor b32 = mat2_p.to(DType::Float32);
        Tensor r32 = Tensor::empty({M, N}, DType::Float32, result.device());
        mm_into_impl(a32, b32, r32);
        result.copy_(r32);
        return;
    }

    if (self_p.dtype() == DType::Float32 && mat2_p.dtype() == DType::Float32) {
        mm_blas_f32(self_p, mat2_p, result, M, N, K);
        return;
    }

    if (self_p.dtype() == DType::Float64 && mat2_p.dtype() == DType::Float64) {
#ifdef USE_MKL
        bool transA = false;
        bool transB = false;
        int64_t lda = 0;
        int64_t ldb = 0;
        auto is_transposed = [](const Tensor& t) {
            return t.stride(0) == 1 && t.stride(1) == t.size(0);
        };
        Tensor a_input = self_p;
        if (self_p.is_contiguous()) {
            lda = K;
        } else if (is_transposed(self_p)) {
            transA = true;
            lda = M;
        } else {
            a_input = detail::contiguous_clone(self_p);
            lda = K;
        }
        Tensor b_input = mat2_p;
        if (mat2_p.is_contiguous()) {
            ldb = N;
        } else if (is_transposed(mat2_p)) {
            transB = true;
            ldb = K;
        } else {
            b_input = detail::contiguous_clone(mat2_p);
            ldb = N;
        }
        cblas_dgemm(CblasRowMajor,
                    transA ? CblasTrans : CblasNoTrans,
                    transB ? CblasTrans : CblasNoTrans,
                    M, N, K, 1.0, a_input.data_ptr<double>(), lda,
                    b_input.data_ptr<double>(), ldb, 0.0,
                    result.data_ptr<double>(), N);
        return;
#elif defined(USE_BLAS)
        // LP64 reference CBLAS: narrow the sizes.
        bool transA = false;
        bool transB = false;
        int64_t lda = K;
        int64_t ldb = N;
        Tensor a_input = self_p.contiguous();
        Tensor b_input = mat2_p.contiguous();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)M, (int)N, (int)K, 1.0,
                    a_input.data_ptr<double>(), (int)lda,
                    b_input.data_ptr<double>(), (int)ldb, 0.0,
                    result.data_ptr<double>(), (int)N);
        return;
#endif
    }

#if defined(USE_MKL) || defined(USE_BLAS)
    if ((self_p.dtype() == DType::ComplexFloat && mat2_p.dtype() == DType::ComplexFloat) ||
        (self_p.dtype() == DType::ComplexDouble && mat2_p.dtype() == DType::ComplexDouble)) {
        const bool is_c64 = (self_p.dtype() == DType::ComplexFloat);
        auto prepare_complex_2d = [&](const Tensor& t, int64_t rows, int64_t cols,
                                      Tensor& holder, const void*& ptr_out,
                                      CBLAS_TRANSPOSE& op_out, int64_t& ld_out) {
            const bool is_conj = t.is_conj();
            const bool is_neg = t.unsafeGetTensorImpl()->storage().is_negated();
            if (!is_conj) {
                if (t.stride(1) == 1 && t.stride(0) >= std::max<int64_t>(1, cols)) {
                    holder = t;
                    ptr_out = is_neg ? holder.data_ptr()
                                     : holder.unsafeGetTensorImpl()->raw_data_ptr();
                    op_out = CblasNoTrans;
                    ld_out = t.stride(0);
                    return;
                }
                if (t.stride(0) == 1 && t.stride(1) >= std::max<int64_t>(1, rows)) {
                    holder = t;
                    ptr_out = is_neg ? holder.data_ptr()
                                     : holder.unsafeGetTensorImpl()->raw_data_ptr();
                    op_out = CblasTrans;
                    ld_out = t.stride(1);
                    return;
                }
                holder = detail::contiguous_clone(t);
                ptr_out = holder.data_ptr();
                op_out = CblasNoTrans;
                ld_out = cols;
                return;
            }
            // Conjugated operand: use CblasConjTrans directly on raw bytes when
            // transposed (zero-copy for adjoint views), else pack+conjugate in
            // one pass without materializing the entire underlying storage.
            if (!is_neg && t.stride(0) == 1 && t.stride(1) >= std::max<int64_t>(1, rows)) {
                holder = t;
                ptr_out = holder.unsafeGetTensorImpl()->raw_data_ptr();
                op_out = CblasConjTrans;
                ld_out = t.stride(1);
                return;
            }
            Tensor packed = Tensor::empty({rows, cols}, t.dtype(), t.device());
            const int64_t s0 = t.stride(0);
            const int64_t s1 = t.stride(1);
            if (is_c64) {
                const auto* src = is_neg
                    ? t.data_ptr<complex<float>>()
                    : static_cast<const complex<float>*>(t.unsafeGetTensorImpl()->raw_data_ptr());
                auto* dst = packed.data_ptr<complex<float>>();
                const bool apply_conj = !is_neg;  // data_ptr() already resolved conj if is_neg
                for (int64_t r = 0; r < rows; ++r) {
                    const auto* src_row = src + r * s0;
                    auto* dst_row = dst + r * cols;
                    for (int64_t c = 0; c < cols; ++c) {
                        const auto v = src_row[c * s1];
                        dst_row[c] = apply_conj ? complex<float>(v.real(), -v.imag()) : v;
                    }
                }
            } else {
                const auto* src = is_neg
                    ? t.data_ptr<complex<double>>()
                    : static_cast<const complex<double>*>(t.unsafeGetTensorImpl()->raw_data_ptr());
                auto* dst = packed.data_ptr<complex<double>>();
                const bool apply_conj = !is_neg;
                for (int64_t r = 0; r < rows; ++r) {
                    const auto* src_row = src + r * s0;
                    auto* dst_row = dst + r * cols;
                    for (int64_t c = 0; c < cols; ++c) {
                        const auto v = src_row[c * s1];
                        dst_row[c] = apply_conj ? complex<double>(v.real(), -v.imag()) : v;
                    }
                }
            }
            holder = std::move(packed);
            ptr_out = holder.data_ptr();
            op_out = CblasNoTrans;
            ld_out = cols;
        };

        Tensor a_holder, b_holder;
        const void* a_ptr = nullptr;
        const void* b_ptr = nullptr;
        CBLAS_TRANSPOSE TA = CblasNoTrans;
        CBLAS_TRANSPOSE TB = CblasNoTrans;
        int64_t lda = 0, ldb = 0;
        prepare_complex_2d(self_p, M, K, a_holder, a_ptr, TA, lda);
        prepare_complex_2d(mat2_p, K, N, b_holder, b_ptr, TB, ldb);

        const int64_t ldc = (result.stride(1) == 1 && result.stride(0) >= std::max<int64_t>(1, N))
                                ? result.stride(0)
                                : N;
        Tensor c_buf = (result.stride(1) == 1 && result.stride(0) >= std::max<int64_t>(1, N))
                           ? result
                           : Tensor::empty({M, N}, self_p.dtype(), result.device());
        if (is_c64) {
            static_assert(sizeof(complex<float>) == 2 * sizeof(float), "complex<float> layout");
            const complex<float> alpha_c(1.0f, 0.0f);
            const complex<float> beta_c(0.0f, 0.0f);
#ifdef USE_MKL
            cblas_cgemm(CblasRowMajor, TA, TB, M, N, K,
                        &alpha_c, a_ptr, lda, b_ptr, ldb,
                        &beta_c, c_buf.data_ptr<complex<float>>(), ldc);
#else
            cblas_cgemm(CblasRowMajor, TA, TB, (int)M, (int)N, (int)K,
                        &alpha_c, a_ptr, (int)lda, b_ptr, (int)ldb,
                        &beta_c, c_buf.data_ptr<complex<float>>(), (int)ldc);
#endif
        } else {
            static_assert(sizeof(complex<double>) == 2 * sizeof(double), "complex<double> layout");
            const complex<double> alpha_z(1.0, 0.0);
            const complex<double> beta_z(0.0, 0.0);
#ifdef USE_MKL
            cblas_zgemm(CblasRowMajor, TA, TB, M, N, K,
                        &alpha_z, a_ptr, lda, b_ptr, ldb,
                        &beta_z, c_buf.data_ptr<complex<double>>(), ldc);
#else
            cblas_zgemm(CblasRowMajor, TA, TB, (int)M, (int)N, (int)K,
                        &alpha_z, a_ptr, (int)lda, b_ptr, (int)ldb,
                        &beta_z, c_buf.data_ptr<complex<double>>(), (int)ldc);
#endif
        }
        if (c_buf.data_ptr() != result.data_ptr()) {
            result.copy_(c_buf);
        }
        return;
    }
#endif
    gemm_strided_dispatch(self_p, mat2_p, result, M, N, K);
}

Tensor mm_kernel(const Tensor& self, const Tensor& mat2) {
    if (self.dim() != 2) TP_THROW(RuntimeError, "self must be a matrix");
    if (mat2.dim() != 2) TP_THROW(RuntimeError, "mat2 must be a matrix");
    if (self.size(1) != mat2.size(0)) {
        TP_THROW(RuntimeError, "mat1 and mat2 shapes cannot be multiplied (", self.size(0), "x", self.size(1),
                 " and ", mat2.size(0), "x", mat2.size(1), ")");
    }

    // dtype.  This is intentionally stricter than elementwise promotion.
    if (self.dtype() != mat2.dtype()) {
        TP_THROW(RuntimeError, "expected m1 and m2 to have the same dtype, but got: ",
                 elementTypeName(self.dtype()), " != ", elementTypeName(mat2.dtype()));
    }
    check_cpu_matmul_dtype(self.dtype());
    const int64_t M = self.size(0);
    const int64_t N = mat2.size(1);
    const size_t esz = elementSize(self.dtype());
    Tensor result;
    if (self.device().type() == DeviceType::CPU && M > 0 && N > 0 &&
        static_cast<size_t>(M) <= (std::numeric_limits<size_t>::max() / esz) / static_cast<size_t>(N)) {
        const size_t nbytes = static_cast<size_t>(M) * static_cast<size_t>(N) * esz;
        Storage result_storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        result = Tensor(make_intrusive<TensorImpl>(
            std::move(result_storage), std::vector<int64_t>{M, N}, self.dtype()));
    } else {
        result = Tensor::empty({M, N}, self.dtype(), self.device());
    }
    mm_into_impl(self, mat2, result);
    return result;
}

// reports mismatches through its expand wording.  Returns a (possibly
// zero-stride) view; callers materialize with clone() before mutating.
Tensor expand_gemm_input(const Tensor& input, const std::vector<int64_t>& target) {
    const int64_t td = target.size();
    const int64_t sd = input.dim();
    if (sd > td) {
        TP_THROW(RuntimeError, "expand: the number of sizes provided (", td,
                 ") must be greater or equal to the number of dimensions in the tensor (", sd, ")");
    }

    std::vector<int64_t> src(td, 1);
    std::vector<int64_t> src_strides(td, 0);
    for (int64_t i = 0; i < sd; ++i) {
        src[td - 1 - i] = input.size(sd - 1 - i);
        src_strides[td - 1 - i] = input.stride(sd - 1 - i);
    }

    // The offending-size text shows the tensor's real sizes, not the
    // left-padded broadcast view.
    for (int64_t k = td - 1; k >= 0; --k) {
        if (src[k] != 1 && src[k] != target[k]) {
            std::string tgt = "[";
            std::string own = "[";
            const auto own_sizes = static_cast<std::vector<int64_t>>(input.shape());
            for (size_t d = 0; d < td; ++d) {
                if (d) { tgt += ", "; }
                tgt += std::to_string(target[d]);
            }
            for (size_t d = 0; d < own_sizes.size(); ++d) {
                if (d) { own += ", "; }
                own += std::to_string(own_sizes[d]);
            }
            tgt += "]";
            own += "]";
            TP_THROW(RuntimeError, "The expanded size of the tensor (", target[k],
                     ") must match the existing size (", src[k], ") at non-singleton dimension ",
                     k, ".  Target sizes: ", tgt, ".  Tensor sizes: ", own);
        }
    }

    std::vector<int64_t> out_strides(td);
    for (int64_t k = 0; k < td; ++k) {
        out_strides[k] = (src[k] == 1 && target[k] != 1) ? 0 : src_strides[k];
    }
    return input.as_strided(target, out_strides);
}

Tensor addmm_kernel(const Tensor& input, const Tensor& mat1, const Tensor& mat2, const Scalar& beta, const Scalar& alpha) {
    if (mat1.dim() != 2 || mat2.dim() != 2) TP_THROW(RuntimeError, "mat1 and mat2 shapes cannot be multiplied (",
        mat1.dim(), "D and ", mat2.dim(), "D)");
    if (mat1.size(1) != mat2.size(0)) {
        TP_THROW(RuntimeError, "mat1 and mat2 shapes cannot be multiplied (", mat1.size(0), "x", mat1.size(1),
                 " and ", mat2.size(0), "x", mat2.size(1), ")");
    }
    // The seed is matched against the right operand before the two operands are
    // matched against each other, because that is the order the messages name.
    if (input.dtype() != mat2.dtype()) {
        TP_THROW(RuntimeError, "self and mat2 must have the same dtype, but got ",
                 scalarTypeName(input.dtype()), " and ", scalarTypeName(mat2.dtype()));
    }
    if (mat1.dtype() != mat2.dtype()) {
        TP_THROW(RuntimeError, "mat1 and mat2 must have the same dtype, but got ",
                 scalarTypeName(mat1.dtype()), " and ", scalarTypeName(mat2.dtype()));
    }

    int64_t M = mat1.size(0);
    int64_t N = mat2.size(1);
    const int64_t K = mat1.size(1);
    double alpha_v = alpha.toDouble();
    double beta_v = beta.toDouble();

    // A zero-sized answer has no values to produce, and an empty reduction has
    // no terms, so only the seed scaled by beta is left.  Neither is put to the
    // GEMM primitive: a reduction of length zero leaves the destination exactly
    // as it was handed over, so the beta factor it was supposed to apply never
    // arrives.
    if (M == 0 || N == 0) {
        return Tensor::empty({M, N}, mat1.dtype(), mat1.device());
    }
    if (K == 0) {
        Tensor result = detail::contiguous_clone(expand_gemm_input(input, {M, N}));
        if (beta_v == 0.0) {
            result.zero_();
        } else if (beta_v != 1.0) {
            result.mul_(beta_v);
        }
        return result;
    }

    // out = beta * input + alpha * (mat1 @ mat2)
    //
    // For Float32/Float64 with BLAS (MKL or OpenBLAS): run write-only GEMM
    // (beta = 0.0) directly into the fresh output buffer and apply a fused
    // SIMD epilogue (out += beta * input) while the output stays hot in cache.
    // This eliminates both the pre-GEMM seed allocation/broadcast-copy and
    // MKL/OpenBLAS beta!=0 read-modify-write microkernel slowdown (~1.39x on
    // addmm[256] and avoids ARM64 addmm_onednn overhead on linear[64x256x512]).
    const bool has_seed = beta_v != 0.0;

#if defined(USE_MKL) || defined(USE_BLAS)
    const bool blas_dims_ok =
#ifdef USE_MKL
        true;
#else
        (M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX);
#endif
    if (blas_dims_ok &&
        (mat1.dtype() == DType::Float32 || mat1.dtype() == DType::Float64)) {
        enum class AddmmSeedKind : uint8_t { None, Contig2D, Row1D, Scalar, Col2D, General };
        AddmmSeedKind seed_kind = AddmmSeedKind::None;
        Tensor seed_general;
        if (has_seed) {
            const bool not_neg = !input.unsafeGetTensorImpl()->storage().is_negated();
            if (not_neg && input.dim() == 2 && input.size(0) == M &&
                input.size(1) == N && input.is_contiguous()) {
                seed_kind = AddmmSeedKind::Contig2D;
            } else if (not_neg && input.is_contiguous() &&
                       ((input.dim() == 1 && input.size(0) == N) ||
                        (input.dim() == 2 && input.size(0) == 1 && input.size(1) == N))) {
                seed_kind = AddmmSeedKind::Row1D;
            } else if (not_neg && input.numel() == 1 &&
                       (input.dim() == 0 ||
                        (input.dim() == 1 && input.size(0) == 1) ||
                        (input.dim() == 2 && input.size(0) == 1 && input.size(1) == 1))) {
                seed_kind = AddmmSeedKind::Scalar;
            } else if (not_neg && input.dim() == 2 && input.size(0) == M &&
                       input.size(1) == 1 && input.is_contiguous()) {
                seed_kind = AddmmSeedKind::Col2D;
            } else {
                seed_general = detail::contiguous_clone(expand_gemm_input(input, {M, N}));
                seed_kind = AddmmSeedKind::General;
            }
        }

        bool transA = false, transB = false;
        int64_t lda = 0, ldb = 0;
        Tensor a_tmp, b_tmp;
        const void* a_raw = nullptr;
        const void* b_raw = nullptr;
        if (mat1.stride(1) == 1 && mat1.stride(0) >= std::max<int64_t>(1, K)) {
            lda = mat1.stride(0);
            a_raw = mat1.data_ptr();
        } else if (mat1.stride(0) == 1 && mat1.stride(1) >= std::max<int64_t>(1, M)) {
            transA = true;
            lda = mat1.stride(1);
            a_raw = mat1.data_ptr();
        } else {
            a_tmp = detail::contiguous_clone(mat1);
            lda = K;
            a_raw = a_tmp.data_ptr();
        }
        if (mat2.stride(1) == 1 && mat2.stride(0) >= std::max<int64_t>(1, N)) {
            ldb = mat2.stride(0);
            b_raw = mat2.data_ptr();
        } else if (mat2.stride(0) == 1 && mat2.stride(1) >= std::max<int64_t>(1, K)) {
            transB = true;
            ldb = mat2.stride(1);
            b_raw = mat2.data_ptr();
        } else {
            b_tmp = detail::contiguous_clone(mat2);
            ldb = N;
            b_raw = b_tmp.data_ptr();
        }

        Storage result_storage(
            static_cast<size_t>(M) * static_cast<size_t>(N) * elementSize(mat1.dtype()),
            getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        Tensor result(make_intrusive<TensorImpl>(
            std::move(result_storage), std::vector<int64_t>{M, N}, mat1.dtype()));
        const CBLAS_TRANSPOSE TA = transA ? CblasTrans : CblasNoTrans;
        const CBLAS_TRANSPOSE TB = transB ? CblasTrans : CblasNoTrans;
        if (mat1.dtype() == DType::Float32) {
            float* C = result.data_ptr<float>();
            const float fa = static_cast<float>(alpha_v);
            const float fb = static_cast<float>(beta_v);
            bool gemm_done = false;
#if defined(USE_ONEDNN) && !defined(USE_MKL)
            // On non-MKL builds (e.g. ARM64), consult the same per-shape
            // oneDNN-vs-BLAS route table as mm_into_impl so addmm[256] and
            // linear use whichever write-only GEMM is faster, then fuse the
            // SIMD bias epilogue on top.
            if (fa != 0.0f && M > 1 && N > 1 &&
                static_cast<double>(M) * static_cast<double>(K) * static_cast<double>(N) >= 524288.0) {
                const Tensor& a_v = a_tmp.defined() ? a_tmp : mat1;
                const Tensor& b_v = b_tmp.defined() ? b_tmp : mat2;
                const FloatRoute route = choose_float_route(
                    a_v, b_v, result,
                    {M, N, K, a_v.stride(0), b_v.stride(0),
                     result.stride(0), get_num_threads()});
                if (route == FloatRoute::kBlocked) {
                    gemm_done = mm_onednn(a_v, b_v, result, fa);
                }
            }
#endif
            if (!gemm_done) {
#ifdef USE_MKL
                cblas_sgemm(CblasRowMajor, TA, TB, M, N, K, fa,
                            static_cast<const float*>(a_raw), lda,
                            static_cast<const float*>(b_raw), ldb, 0.0f, C, N);
#else
                cblas_sgemm(CblasRowMajor, TA, TB, static_cast<int>(M),
                            static_cast<int>(N), static_cast<int>(K), fa,
                            static_cast<const float*>(a_raw), static_cast<int>(lda),
                            static_cast<const float*>(b_raw), static_cast<int>(ldb),
                            0.0f, C, static_cast<int>(N));
#endif
            }
            switch (seed_kind) {
                case AddmmSeedKind::None: break;
                case AddmmSeedKind::Contig2D:
                    epilogue_add_contig_f32(C, input.data_ptr<float>(), M * N, fb);
                    break;
                case AddmmSeedKind::Row1D:
                    epilogue_add_row_f32(C, input.data_ptr<float>(), M, N, fb);
                    break;
                case AddmmSeedKind::Scalar:
                    epilogue_add_scalar_f32(C, M * N, fb * input.data_ptr<float>()[0]);
                    break;
                case AddmmSeedKind::Col2D:
                    epilogue_add_col_f32(C, input.data_ptr<float>(), M, N, fb);
                    break;
                case AddmmSeedKind::General:
                    epilogue_add_contig_f32(C, seed_general.data_ptr<float>(), M * N, fb);
                    break;
            }
            return result;
        } else {
            double* C = result.data_ptr<double>();
#ifdef USE_MKL
            cblas_dgemm(CblasRowMajor, TA, TB, M, N, K, alpha_v,
                        static_cast<const double*>(a_raw), lda,
                        static_cast<const double*>(b_raw), ldb, 0.0, C, N);
#else
            cblas_dgemm(CblasRowMajor, TA, TB, static_cast<int>(M),
                        static_cast<int>(N), static_cast<int>(K), alpha_v,
                        static_cast<const double*>(a_raw), static_cast<int>(lda),
                        static_cast<const double*>(b_raw), static_cast<int>(ldb),
                        0.0, C, static_cast<int>(N));
#endif
            switch (seed_kind) {
                case AddmmSeedKind::None: break;
                case AddmmSeedKind::Contig2D:
                    epilogue_add_contig_f64(C, input.data_ptr<double>(), M * N, beta_v);
                    break;
                case AddmmSeedKind::Row1D:
                    epilogue_add_row_f64(C, input.data_ptr<double>(), M, N, beta_v);
                    break;
                case AddmmSeedKind::Scalar:
                    epilogue_add_scalar_f64(C, M * N, beta_v * input.data_ptr<double>()[0]);
                    break;
                case AddmmSeedKind::Col2D:
                    epilogue_add_col_f64(C, input.data_ptr<double>(), M, N, beta_v);
                    break;
                case AddmmSeedKind::General:
                    epilogue_add_contig_f64(C, seed_general.data_ptr<double>(), M * N, beta_v);
                    break;
            }
            return result;
        }
    }
#endif

    Tensor seed;
    if (has_seed) {
        // Left unscaled: beta is applied by the GEMM accumulate itself
        // (oneDNN sum scale) or the fallback tail below.
        seed = detail::contiguous_clone(expand_gemm_input(input, {M, N}));
    }

#ifdef USE_ONEDNN
    {
        const bool low_precision =
            (mat1.dtype() == DType::Float16 || mat1.dtype() == DType::BFloat16);
        const bool try_onednn_addmm = low_precision || (mat1.dtype() == DType::Float32);
        if (try_onednn_addmm) {
            if (low_precision) {
                if (auto fused = addmm_onednn(
                        input, mat1, mat2, beta_v, alpha_v, seed))
                    return *fused;
            } else if (alpha_v == 1.0) {
                if (auto fused = addmm_onednn(
                        input, mat1, mat2, beta_v, alpha_v, seed))
                    return *fused;
            }
        }
    }
#endif

    // Generic tail for dtypes without an accelerated accumulator (int8 etc.)
    // and builds without BLAS: decompose exactly as before.  A fresh seed is
    // materialized here because a failing accelerated route may have left
    // the previous buffer's contents unspecified.
    Tensor result = Tensor::empty({M, N}, mat1.dtype(), mat1.device());
    if (has_seed) {
        // seed was already expanded to {M,N} (broadcast copy of bias) by the
        // caller above; copy its contents in one shot instead of re-expanding.
        result.copy_(seed);
        if (beta_v != 1.0) result.mul_(beta);
    }
    Tensor mm = mm_kernel(mat1, mat2);
    if (alpha_v != 1.0) {
        mm = mm.mul(alpha_v);
    }
    result = result.add(mm, 1.0);
    return result;
}

std::vector<int64_t> decode_batch_index(
    int64_t linear_index, const std::vector<int64_t>& batch_shape) {
    std::vector<int64_t> index(batch_shape.size(), 0);
    for (int64_t dim = static_cast<int64_t>(batch_shape.size()) - 1; dim >= 0; --dim) {
        const int64_t size = batch_shape[dim];
        index[dim] = size == 0 ? 0 : linear_index % size;
        if (size != 0) linear_index /= size;
    }
    return index;
}

// Select one matrix from a possibly broadcast batch.  Dimensions are removed
// from high to low so the original dimension numbers remain valid.
Tensor select_batch_matrix(
    const Tensor& input,
    const std::vector<int64_t>& input_batch_shape,
    const std::vector<int64_t>& output_batch_shape,
    const std::vector<int64_t>& output_index) {
    Tensor matrix = input;
    const int64_t padding = static_cast<int64_t>(output_batch_shape.size()) -
                            static_cast<int64_t>(input_batch_shape.size());
    for (int64_t dim = static_cast<int64_t>(input_batch_shape.size()) - 1; dim >= 0; --dim) {
        const int64_t output_dim = padding + dim;
        const int64_t index = input_batch_shape[dim] == 1 ? 0 : output_index[output_dim];
        matrix = matrix.select(dim, index);
    }
    return matrix;
}

Tensor select_output_matrix(
    const Tensor& output,
    const std::vector<int64_t>& output_index) {
    Tensor matrix = output;
    for (int64_t dim = static_cast<int64_t>(output_index.size()) - 1; dim >= 0; --dim) {
        matrix = matrix.select(dim, output_index[dim]);
    }
    return matrix;
}

Tensor matmul_batched_2d(
    const Tensor& self, const Tensor& other,
    const std::vector<int64_t>& self_batch_shape,
    const std::vector<int64_t>& other_batch_shape) {
    if (self.dim() < 2 || other.dim() < 2) {
        TP_THROW(RuntimeError, "matmul: internal operands must be at least 2D");
    }
    const int64_t M = self.size(self.dim() - 2);
    const int64_t K = self.size(self.dim() - 1);
    if (K != other.size(other.dim() - 2)) {
        TP_THROW(RuntimeError, "matmul: size mismatch, got ", K, " and ", other.size(other.dim() - 2));
    }
    const int64_t N = other.size(other.dim() - 1);
    const std::vector<int64_t> batch_shape = broadcast_shapes(self_batch_shape, other_batch_shape);

    std::vector<int64_t> result_shape = batch_shape;
    result_shape.push_back(M);
    result_shape.push_back(N);
    Tensor result = Tensor::empty(result_shape, self.dtype(), self.device());

    int64_t batch_size = 1;
    for (const int64_t size : batch_shape) {
        if (size == 0) return result;
        if (batch_size > std::numeric_limits<int64_t>::max() / size) {
            TP_THROW(RuntimeError, "matmul: output batch size overflow");
        }
        batch_size *= size;
    }

    if (M == 0 || N == 0) {
        return result;
    }
    if (K == 0) {
        return result.fill_(Scalar(0));
    }

    // Fast path for FP32/FP64/Complex64/Complex128 batched matmul using flat
    // batch stride math: avoids per-slice Tensor::select/vector allocations and
    // dispatches directly to MKL batched GEMM (sgemm/dgemm/cgemm/zgemm_batch).
    if (self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
        self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble) {
        const int64_t nb = static_cast<int64_t>(batch_shape.size());
        const int64_t self_pad = nb - static_cast<int64_t>(self_batch_shape.size());
        const int64_t other_pad = nb - static_cast<int64_t>(other_batch_shape.size());
        const auto s_strides = self.strides();
        const auto o_strides = other.strides();
        std::vector<int64_t> sb_strides(static_cast<size_t>(nb), 0);
        std::vector<int64_t> ob_strides(static_cast<size_t>(nb), 0);
        for (int64_t d = 0; d < nb; ++d) {
            if (d >= self_pad && self_batch_shape[static_cast<size_t>(d - self_pad)] != 1) {
                sb_strides[static_cast<size_t>(d)] = s_strides[static_cast<size_t>(d - self_pad)];
            }
            if (d >= other_pad && other_batch_shape[static_cast<size_t>(d - other_pad)] != 1) {
                ob_strides[static_cast<size_t>(d)] = o_strides[static_cast<size_t>(d - other_pad)];
            }
        }
        const int64_t sa0 = s_strides[static_cast<size_t>(self.dim() - 2)];
        const int64_t sa1 = s_strides[static_cast<size_t>(self.dim() - 1)];
        const int64_t sb0 = o_strides[static_cast<size_t>(other.dim() - 2)];
        const int64_t sb1 = o_strides[static_cast<size_t>(other.dim() - 1)];
        const int64_t sc_batch = M * N;

        // Direct register-friendly kernel for tiny real matrices (e.g. 2x2, 3x3, 4x4):
        // avoids BLAS/oneDNN call overhead completely.
        if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
            M <= 8 && N <= 8 && K <= 8) {
            auto run_tiny = [&](auto tag) {
                using T = typename decltype(tag)::type;
                const T* a_base = self.data_ptr<T>();
                const T* b_base = other.data_ptr<T>();
                T* c_base = result.data_ptr<T>();
                auto exec_slice = [&](int64_t linear) {
                    int64_t rem = linear;
                    int64_t a_off = 0, b_off = 0;
                    for (int64_t d = nb - 1; d >= 0; --d) {
                        const int64_t sz = batch_shape[static_cast<size_t>(d)];
                        const int64_t idx = rem % sz;
                        rem /= sz;
                        a_off += idx * sb_strides[static_cast<size_t>(d)];
                        b_off += idx * ob_strides[static_cast<size_t>(d)];
                    }
                    const T* ap = a_base + a_off;
                    const T* bp = b_base + b_off;
                    T* cp = c_base + linear * sc_batch;
                    for (int64_t i = 0; i < M; ++i) {
                        for (int64_t j = 0; j < N; ++j) {
                            T acc = T(0);
                            for (int64_t k = 0; k < K; ++k) {
                                acc += ap[i * sa0 + k * sa1] * bp[k * sb0 + j * sb1];
                            }
                            cp[i * N + j] = acc;
                        }
                    }
                };
                if (batch_size * M * N * K >= 32768) {
                    parallel::parallel_for(0, batch_size, std::max<int64_t>(1, 4096 / std::max<int64_t>(1, M * N * K)),
                        [&](int64_t begin, int64_t end) {
                            for (int64_t linear = begin; linear < end; ++linear) exec_slice(linear);
                        });
                } else {
                    for (int64_t linear = 0; linear < batch_size; ++linear) exec_slice(linear);
                }
            };
            struct F32Tag { using type = float; };
            struct F64Tag { using type = double; };
            if (self.dtype() == DType::Float32) run_tiny(F32Tag{});
            else run_tiny(F64Tag{});
            return result;
        }

#ifdef USE_MKL
        const auto mkl_fits = [](int64_t v) {
            return v >= static_cast<int64_t>(std::numeric_limits<MKL_INT>::min()) &&
                   v <= static_cast<int64_t>(std::numeric_limits<MKL_INT>::max());
        };
        if (mkl_fits(batch_size) && mkl_fits(M) && mkl_fits(N) && mkl_fits(K)) {
            auto run_mkl_batch = [&](auto tag) {
                using T = typename decltype(tag)::type;
                constexpr bool is_cplx =
                    std::is_same_v<T, complex<float>> || std::is_same_v<T, complex<double>>;

                // Pack a non-BLAS-strided or unconjugatable batched operand ONCE
                // over its own (unbroadcast) batch shape, applying conjugation
                // inline without materializing the entire underlying storage.
                auto pack_operand = [&](const Tensor& src,
                                        const std::vector<int64_t>& src_bshape,
                                        int64_t rows, int64_t cols) -> Tensor {
                    std::vector<int64_t> out_shape = src_bshape;
                    out_shape.push_back(rows);
                    out_shape.push_back(cols);
                    Tensor packed = Tensor::empty(out_shape, src.dtype(), src.device());
                    int64_t src_bcount = 1;
                    for (int64_t sz : src_bshape) src_bcount *= sz;
                    if (src_bcount == 0 || rows == 0 || cols == 0) return packed;

                    const auto strides = src.strides();
                    const int64_t src_nb = static_cast<int64_t>(src_bshape.size());
                    const int64_t sr = strides[static_cast<size_t>(src.dim() - 2)];
                    const int64_t sc = strides[static_cast<size_t>(src.dim() - 1)];
                    const bool is_neg = src.unsafeGetTensorImpl()->storage().is_negated();
                    const bool apply_conj = is_cplx && src.is_conj() && !is_neg;
                    const T* src_base = is_neg
                        ? src.data_ptr<T>()
                        : static_cast<const T*>(src.unsafeGetTensorImpl()->raw_data_ptr());
                    T* dst_base = packed.data_ptr<T>();
                    const int64_t plane = rows * cols;
                    const int64_t total = src_bcount * plane;

                    auto copy_slice = [&](int64_t bidx) {
                        int64_t src_off = 0;
                        if (src_nb == 1) {
                            src_off = bidx * strides[0];
                        } else if (src_nb > 1) {
                            int64_t rem = bidx;
                            for (int64_t d = src_nb - 1; d >= 0; --d) {
                                const int64_t sz = src_bshape[static_cast<size_t>(d)];
                                const int64_t idx = rem % sz;
                                rem /= sz;
                                src_off += idx * strides[static_cast<size_t>(d)];
                            }
                        }
                        const T* sp = src_base + src_off;
                        T* dp = dst_base + bidx * plane;
                        for (int64_t r = 0; r < rows; ++r) {
                            const T* srow = sp + r * sr;
                            T* drow = dp + r * cols;
                            if constexpr (is_cplx) {
                                if (apply_conj) {
                                    for (int64_t c = 0; c < cols; ++c) {
                                        const T v = srow[c * sc];
                                        drow[c] = T(v.real(), -v.imag());
                                    }
                                    continue;
                                }
                            }
                            for (int64_t c = 0; c < cols; ++c) {
                                drow[c] = srow[c * sc];
                            }
                        }
                    };

                    if (total >= 8192 && src_bcount > 1) {
                        const int64_t grain = std::max<int64_t>(1, 4096 / std::max<int64_t>(1, plane));
                        parallel::parallel_for(0, src_bcount, grain,
                            [&](int64_t begin, int64_t end) {
                                for (int64_t bi = begin; bi < end; ++bi) copy_slice(bi);
                            });
                    } else {
                        for (int64_t bi = 0; bi < src_bcount; ++bi) copy_slice(bi);
                    }
                    return packed;
                };

                auto prepare_operand = [&](const Tensor& src,
                                           const std::vector<int64_t>& src_bshape,
                                           int64_t pad,
                                           int64_t rows, int64_t cols,
                                           int64_t s_r, int64_t s_c,
                                           std::vector<int64_t>& b_strides_out,
                                           Tensor& holder_out,
                                           const T*& base_out,
                                           CBLAS_TRANSPOSE& op_out,
                                           int64_t& ld_out) -> bool {
                    const bool is_neg = src.unsafeGetTensorImpl()->storage().is_negated();
                    const bool is_conj = is_cplx && src.is_conj();
                    bool direct = false;
                    if (!is_conj) {
                        if (s_c == 1 && s_r >= std::max<int64_t>(1, cols) && mkl_fits(s_r)) {
                            op_out = CblasNoTrans;
                            ld_out = s_r;
                            direct = true;
                        } else if (s_r == 1 && s_c >= std::max<int64_t>(1, rows) && mkl_fits(s_c)) {
                            op_out = CblasTrans;
                            ld_out = s_c;
                            direct = true;
                        }
                    } else if (!is_neg && s_r == 1 && s_c >= std::max<int64_t>(1, rows) && mkl_fits(s_c)) {
                        op_out = CblasConjTrans;
                        ld_out = s_c;
                        direct = true;
                    }
                    if (direct) {
                        holder_out = src;
                        base_out = is_neg
                            ? holder_out.data_ptr<T>()
                            : static_cast<const T*>(holder_out.unsafeGetTensorImpl()->raw_data_ptr());
                        return true;
                    }
                    holder_out = pack_operand(src, src_bshape, rows, cols);
                    base_out = holder_out.data_ptr<T>();
                    op_out = CblasNoTrans;
                    ld_out = cols;
                    const auto p_strides = holder_out.strides();
                    b_strides_out.assign(static_cast<size_t>(nb), 0);
                    for (int64_t d = 0; d < nb; ++d) {
                        if (d >= pad && src_bshape[static_cast<size_t>(d - pad)] != 1) {
                            b_strides_out[static_cast<size_t>(d)] =
                                p_strides[static_cast<size_t>(d - pad)];
                        }
                    }
                    return mkl_fits(ld_out);
                };

                Tensor a_holder, b_holder;
                const T* a_base = nullptr;
                const T* b_base = nullptr;
                CBLAS_TRANSPOSE TA = CblasNoTrans;
                CBLAS_TRANSPOSE TB = CblasNoTrans;
                int64_t lda = 0, ldb = 0;
                if (!prepare_operand(self, self_batch_shape, self_pad, M, K, sa0, sa1,
                                     sb_strides, a_holder, a_base, TA, lda) ||
                    !prepare_operand(other, other_batch_shape, other_pad, K, N, sb0, sb1,
                                     ob_strides, b_holder, b_base, TB, ldb)) {
                    return false;
                }

                T* c_base = result.data_ptr<T>();
                const MKL_INT m_mkl = static_cast<MKL_INT>(M);
                const MKL_INT n_mkl = static_cast<MKL_INT>(N);
                const MKL_INT k_mkl = static_cast<MKL_INT>(K);
                const MKL_INT lda_mkl = static_cast<MKL_INT>(lda);
                const MKL_INT ldb_mkl = static_cast<MKL_INT>(ldb);
                const MKL_INT ldc_mkl = static_cast<MKL_INT>(N);
                const MKL_INT group_count = 1;
                const MKL_INT group_size = static_cast<MKL_INT>(batch_size);

                auto fill_ptrs = [&](auto& a_ptrs, auto& b_ptrs, auto& c_ptrs) {
                    if (nb == 1) {
                        const int64_t s_a = sb_strides[0];
                        const int64_t s_b = ob_strides[0];
                        for (int64_t linear = 0; linear < batch_size; ++linear) {
                            a_ptrs[static_cast<size_t>(linear)] = a_base + linear * s_a;
                            b_ptrs[static_cast<size_t>(linear)] = b_base + linear * s_b;
                            c_ptrs[static_cast<size_t>(linear)] = c_base + linear * sc_batch;
                        }
                    } else {
                        for (int64_t linear = 0; linear < batch_size; ++linear) {
                            int64_t rem = linear;
                            int64_t a_off = 0, b_off = 0;
                            for (int64_t d = nb - 1; d >= 0; --d) {
                                const int64_t sz = batch_shape[static_cast<size_t>(d)];
                                const int64_t idx = rem % sz;
                                rem /= sz;
                                a_off += idx * sb_strides[static_cast<size_t>(d)];
                                b_off += idx * ob_strides[static_cast<size_t>(d)];
                            }
                            a_ptrs[static_cast<size_t>(linear)] = a_base + a_off;
                            b_ptrs[static_cast<size_t>(linear)] = b_base + b_off;
                            c_ptrs[static_cast<size_t>(linear)] = c_base + linear * sc_batch;
                        }
                    }
                };

                // Parallelize across batch slices with single-threaded MKL per
                // worker for moderate batched GEMMs (e.g. attention Q@K^T and
                // P@V): avoids MKL's narrow-output intra-slice contention while
                // scaling cleanly with OMP_NUM_THREADS and eliminating vector
                // pointer-table heap allocations.
                const double slice_macs = static_cast<double>(M) *
                                          static_cast<double>(N) *
                                          static_cast<double>(K);
                const int64_t nthreads = parallel::get_num_threads();
                if (batch_size >= 4 && slice_macs <= 1048576.0 &&
                    nthreads > 1 && !parallel::in_parallel_region()) {
                    const int64_t grain = std::max<int64_t>(1, batch_size / nthreads);
                    parallel::parallel_for(0, batch_size, grain, [&](int64_t begin, int64_t end) {
                        MklLocalOneThreadGuard guard;
                        for (int64_t linear = begin; linear < end; ++linear) {
                            int64_t a_off = 0, b_off = 0;
                            if (nb == 1) {
                                a_off = linear * sb_strides[0];
                                b_off = linear * ob_strides[0];
                            } else {
                                int64_t rem = linear;
                                for (int64_t d = nb - 1; d >= 0; --d) {
                                    const int64_t sz = batch_shape[static_cast<size_t>(d)];
                                    const int64_t idx = rem % sz;
                                    rem /= sz;
                                    a_off += idx * sb_strides[static_cast<size_t>(d)];
                                    b_off += idx * ob_strides[static_cast<size_t>(d)];
                                }
                            }
                            const T* a_slice = a_base + a_off;
                            const T* b_slice = b_base + b_off;
                            T* c_slice = c_base + linear * sc_batch;
                            if constexpr (std::is_same_v<T, float>) {
                                cblas_sgemm(CblasRowMajor, TA, TB, m_mkl, n_mkl, k_mkl,
                                            1.0f, a_slice, lda_mkl, b_slice, ldb_mkl,
                                            0.0f, c_slice, ldc_mkl);
                            } else if constexpr (std::is_same_v<T, double>) {
                                cblas_dgemm(CblasRowMajor, TA, TB, m_mkl, n_mkl, k_mkl,
                                            1.0, a_slice, lda_mkl, b_slice, ldb_mkl,
                                            0.0, c_slice, ldc_mkl);
                            } else if constexpr (std::is_same_v<T, complex<float>>) {
                                const complex<float> alpha_c(1.0f, 0.0f), beta_c(0.0f, 0.0f);
                                cblas_cgemm(CblasRowMajor, TA, TB, m_mkl, n_mkl, k_mkl,
                                            &alpha_c, a_slice, lda_mkl, b_slice, ldb_mkl,
                                            &beta_c, c_slice, ldc_mkl);
                            } else {
                                const complex<double> alpha_z(1.0, 0.0), beta_z(0.0, 0.0);
                                cblas_zgemm(CblasRowMajor, TA, TB, m_mkl, n_mkl, k_mkl,
                                            &alpha_z, a_slice, lda_mkl, b_slice, ldb_mkl,
                                            &beta_z, c_slice, ldc_mkl);
                            }
                        }
                    });
                    return true;
                }
                if constexpr (!is_cplx) {
                    std::vector<const T*> a_ptrs(static_cast<size_t>(batch_size));
                    std::vector<const T*> b_ptrs(static_cast<size_t>(batch_size));
                    std::vector<T*> c_ptrs(static_cast<size_t>(batch_size));
                    fill_ptrs(a_ptrs, b_ptrs, c_ptrs);
                    const T alpha_t = T(1), beta_t = T(0);
                    if constexpr (std::is_same_v<T, float>) {
                        cblas_sgemm_batch(CblasRowMajor, &TA, &TB, &m_mkl, &n_mkl, &k_mkl,
                                          &alpha_t, a_ptrs.data(), &lda_mkl,
                                          b_ptrs.data(), &ldb_mkl, &beta_t,
                                          c_ptrs.data(), &ldc_mkl, group_count, &group_size);
                    } else {
                        cblas_dgemm_batch(CblasRowMajor, &TA, &TB, &m_mkl, &n_mkl, &k_mkl,
                                          &alpha_t, a_ptrs.data(), &lda_mkl,
                                          b_ptrs.data(), &ldb_mkl, &beta_t,
                                          c_ptrs.data(), &ldc_mkl, group_count, &group_size);
                    }
                } else {
                    std::vector<const void*> a_ptrs(static_cast<size_t>(batch_size));
                    std::vector<const void*> b_ptrs(static_cast<size_t>(batch_size));
                    std::vector<void*> c_ptrs(static_cast<size_t>(batch_size));
                    fill_ptrs(a_ptrs, b_ptrs, c_ptrs);
                    if constexpr (std::is_same_v<T, complex<float>>) {
                        const complex<float> alpha_c(1.0f, 0.0f), beta_c(0.0f, 0.0f);
                        cblas_cgemm_batch(CblasRowMajor, &TA, &TB, &m_mkl, &n_mkl, &k_mkl,
                                          &alpha_c, a_ptrs.data(), &lda_mkl,
                                          b_ptrs.data(), &ldb_mkl, &beta_c,
                                          c_ptrs.data(), &ldc_mkl, group_count, &group_size);
                    } else {
                        const complex<double> alpha_z(1.0, 0.0), beta_z(0.0, 0.0);
                        cblas_zgemm_batch(CblasRowMajor, &TA, &TB, &m_mkl, &n_mkl, &k_mkl,
                                          &alpha_z, a_ptrs.data(), &lda_mkl,
                                          b_ptrs.data(), &ldb_mkl, &beta_z,
                                          c_ptrs.data(), &ldc_mkl, group_count, &group_size);
                    }
                }
                return true;
            };
            struct F32Tag { using type = float; };
            struct F64Tag { using type = double; };
            struct C64Tag { using type = complex<float>; };
            struct C128Tag { using type = complex<double>; };
            bool done = false;
            if (self.dtype() == DType::Float32) done = run_mkl_batch(F32Tag{});
            else if (self.dtype() == DType::Float64) done = run_mkl_batch(F64Tag{});
            else if (self.dtype() == DType::ComplexFloat) done = run_mkl_batch(C64Tag{});
            else done = run_mkl_batch(C128Tag{});
            if (done) return result;
        }
#endif
    }

    // Preserve the oneDNN N-D fast path when neither operand needs an
    // implicit broadcast/padding. Expanded views can have zero strides,
    // which oneDNN rightfully rejects.
#ifdef USE_ONEDNN
    if (self_batch_shape == batch_shape && other_batch_shape == batch_shape &&
        self.dim() == static_cast<int64_t>(batch_shape.size()) + 2 &&
        other.dim() == static_cast<int64_t>(batch_shape.size()) + 2 &&
        matmul_onednn(self, other, result)) {
        return result;
    }
#endif

    // Small or thin slices: per-call BLAS thread fan-up dominates, so spread
    // gets from a single batched-BLAS call.  Large, fat slices already fill
    // the machine on their own and stay on the serial path below.
    const int64_t slice_flops = M * N * K;
    const int64_t threads = parallel::get_num_threads();
    const bool batch_parallel =
        batch_size > 4 && threads > 1 && batch_size >= threads &&
        (slice_flops <= 131072 || M == 1 || N == 1);

    if (batch_parallel) {
        const int64_t grain = std::max<int64_t>(1, batch_size / (threads * 4));
        parallel::parallel_for(0, batch_size, grain, [&](int64_t begin, int64_t end) {
            for (int64_t linear = begin; linear < end; ++linear) {
                const std::vector<int64_t> output_index = decode_batch_index(linear, batch_shape);
                Tensor self_matrix = select_batch_matrix(self, self_batch_shape, batch_shape, output_index);
                Tensor other_matrix = select_batch_matrix(other, other_batch_shape, batch_shape, output_index);
                Tensor out_matrix = select_output_matrix(result, output_index);
                mm_into_impl(self_matrix, other_matrix, out_matrix);
            }
        });
        return result;
    }

    for (int64_t linear = 0; linear < batch_size; ++linear) {
        const std::vector<int64_t> output_index = decode_batch_index(linear, batch_shape);
        Tensor self_matrix = select_batch_matrix(self, self_batch_shape, batch_shape, output_index);
        Tensor other_matrix = select_batch_matrix(other, other_batch_shape, batch_shape, output_index);
        Tensor out_matrix = select_output_matrix(result, output_index);
        mm_into_impl(self_matrix, other_matrix, out_matrix);
    }
    return result;
}

Tensor dot_kernel(const Tensor& self_in, const Tensor& other_in);

Tensor matmul_kernel(const Tensor& self, const Tensor& other) {
    const int64_t dim1 = self.dim();
    const int64_t dim2 = other.dim();
    if (self.dim() < 1 || other.dim() < 1) {
        TP_THROW(RuntimeError, "matmul(): input operands must be at least 1D");
    }

    // 2D x 2D fast path before allocating shape vectors (avoids 2 heap
    // vector copies + per-slice select views on every 2D matmul call).
    if (dim1 == 2 && dim2 == 2) {
        return mm_kernel(self, other);
    }

    // vector/batch dimensions into matrix rows before reporting mismatches,
    // so the reported shapes depend on operand ranks:
    //   vec @ mat      -> "mat1 and mat2 shapes cannot be multiplied (1xN and KxM)"
    //   mat @ vec      -> "size mismatch, got input (M), mat (MxK), vec (V)"
    //   batched @ mat  -> batch*M folded into rows of mat1
    //   * @ batched    -> "Expected size for first two dimensions of batch2 tensor ..."
    const auto self_shape = static_cast<std::vector<int64_t>>(self.shape());
    const auto other_shape = static_cast<std::vector<int64_t>>(other.shape());

    if (dim1 == 1 && dim2 == 1) {
        if (self.size(0) != other.size(0)) {
            TP_THROW(RuntimeError, "inconsistent tensor size, expected tensor [", self.size(0),
                     "] and src [", other.size(0),
                     "] to have the same number of elements, but got ", self.size(0), " and ",
                     other.size(0), " elements respectively");
        }
    } else if (dim1 == 1) {
        const int64_t k = self.size(0);
        const int64_t other_k = other_shape[other_shape.size() - 2];
        if (k != other_k) {
            TP_THROW(RuntimeError, "mat1 and mat2 shapes cannot be multiplied (1x", k,
                     " and ", other_k, "x", other_shape.back(), ")");
        }
    } else if (dim2 == 1) {
        int64_t folded_m = self_shape[self_shape.size() - 2];
        for (size_t i = 0; i + 2 < self_shape.size(); ++i) folded_m *= self_shape[i];
        const int64_t k = self_shape.back();
        if (k != other.size(0)) {
            TP_THROW(RuntimeError, "size mismatch, got input (", folded_m, "), mat (", folded_m,
                     "x", k, "), vec (", other.size(0), ")");
        }
    } else {
        const int64_t k = self_shape.back();
        const int64_t other_k = other_shape[other_shape.size() - 2];
        if (k != other_k) {
            if (dim2 == 2) {
                int64_t folded_m = self_shape[self_shape.size() - 2];
                for (size_t i = 0; i + 2 < self_shape.size(); ++i) folded_m *= self_shape[i];
                TP_THROW(RuntimeError, "mat1 and mat2 shapes cannot be multiplied (", folded_m, "x", k,
                         " and ", other_k, "x", other_shape.back(), ")");
            } else {
                std::vector<int64_t> self_batch(self_shape.begin(), self_shape.end() - 2);
                std::vector<int64_t> other_batch(other_shape.begin(), other_shape.end() - 2);
                const std::vector<int64_t> batch = broadcast_shapes(self_batch, other_batch);
                int64_t prod_batch = 1;
                for (const int64_t s : batch) prod_batch *= s;
                TP_THROW(RuntimeError, "Expected size for first two dimensions of batch2 tensor to be: [",
                         prod_batch, ", ", k, "] but got: [", prod_batch, ", ", other_k, "].");
            }
        }
    }

    if (self.dtype() != other.dtype()) {
        TP_THROW(RuntimeError, "expected m1 and m2 to have the same dtype, but got: ",
                 elementTypeName(self.dtype()), " != ", elementTypeName(other.dtype()));
    }
    check_cpu_matmul_dtype(self.dtype());
    const Tensor& self_p = self;
    const Tensor& other_p = other;

    if (dim1 == 1 && dim2 == 1) {
        if (self_p.size(0) != other_p.size(0)) {
            TP_THROW(RuntimeError, "matmul: size mismatch, got ", self_p.size(0), " and ", other_p.size(0));
        }
        // A vector/vector product is a dot; the GEMM detour through
        // unsqueezed 1xN/Nx1 matrices pays several microseconds of reshaping
        // on top of the reduction itself.
        return dot_kernel(self_p, other_p);
    }

    if (dim1 == 1) {
        std::vector<int64_t> other_batch_shape(other_shape.begin(), other_shape.end() - 2);
        Tensor result = matmul_batched_2d(
            self_p.unsqueeze(0), other_p, {}, other_batch_shape);
        return result.squeeze(-2);
    }

    if (dim2 == 1) {
        std::vector<int64_t> self_batch_shape(self_shape.begin(), self_shape.end() - 2);
        Tensor result = matmul_batched_2d(
            self_p, other_p.unsqueeze(-1), self_batch_shape, {});
        return result.squeeze(-1);
    }

    // Fold (..., M, K) @ (K, N) into a single 2D mm when the leading dims
    // of self are collapsible into one contiguous row axis, avoiding a loop
    // of per-batch GEMMs (common in LinearBackward for 3D+ activations).
    if (dim1 >= 3 && dim2 == 2 && self_p.is_contiguous()) {
        const int64_t K = self_shape.back();
        const int64_t N = other_shape[1];
        const int64_t M_total = K > 0 ? (self_p.numel() / K) : 0;
        Tensor self_2d = self_p.as_strided({M_total, K}, {K, 1});
        Tensor out_2d = mm_kernel(self_2d, other_p);
        std::vector<int64_t> out_shape(self_shape.begin(), self_shape.end() - 1);
        out_shape.push_back(N);
        std::vector<int64_t> out_strides(out_shape.size(), 1);
        for (int64_t d = static_cast<int64_t>(out_shape.size()) - 2; d >= 0; --d) {
            out_strides[static_cast<size_t>(d)] =
                out_strides[static_cast<size_t>(d + 1)] * out_shape[static_cast<size_t>(d + 1)];
        }
        return out_2d.as_strided(out_shape, out_strides);
    }

    std::vector<int64_t> self_batch_shape(self_shape.begin(), self_shape.end() - 2);
    std::vector<int64_t> other_batch_shape(other_shape.begin(), other_shape.end() - 2);
    return matmul_batched_2d(self_p, other_p, self_batch_shape, other_batch_shape);
}

Tensor& matmul_out_kernel(const Tensor& self, const Tensor& other, Tensor& out) {
    if (out.device() != self.device()) {
        TP_THROW(DeviceMismatchError, "matmul: out tensor must be on the same device as the inputs");
    }
    if (out.dtype() != self.dtype()) {
        TP_THROW(RuntimeError, "Expected out tensor to have dtype ",
                 static_cast<int>(self.dtype()), ", but got ",
                 static_cast<int>(out.dtype()));
    }
    if (GradMode::is_enabled() &&
        (self.requires_grad() || other.requires_grad() || out.requires_grad())) {
        TP_THROW(RuntimeError,
                 "matmul(): functions with out=... arguments don't support automatic differentiation, "
                 "but one of the arguments requires grad.");
    }

    Tensor result = matmul_kernel(self, other);
    if (out.shape() == result.shape()) {
        out.copy_(result);
    } else {
        // Out variants resize a write-only destination to the inferred shape.
        // Replacing metadata also gives the resized tensor fresh contiguous
        // storage, matching TensorIterator's write-only resize contract.
        out.unsafeGetTensorImpl()->copy_metadata_from(*result.unsafeGetTensorImpl());
    }
    return out;
}

namespace {

Tensor transpose_last_two_view(const Tensor& input) {
    if (input.dim() < 2) {
        TP_THROW(RuntimeError, "matmul backward: expected a matrix operand");
    }
    std::vector<int64_t> sizes = static_cast<std::vector<int64_t>>(input.shape());
    std::vector<int64_t> strides = input.strides();
    std::swap(sizes[sizes.size() - 2], sizes[sizes.size() - 1]);
    std::swap(strides[strides.size() - 2], strides[strides.size() - 1]);
    return input.as_strided(sizes, strides);
}

template <typename Component>
Tensor conjugate_contiguous_cpu(const Tensor& input) {
    Tensor result = Tensor::empty(
        static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
    const auto* src = input.data_ptr<complex<Component>>();
    auto* dst = result.data_ptr<complex<Component>>();
    parallel_for(0, input.numel(), GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i)
            dst[i] = complex<Component>(src[i].real(), -src[i].imag());
    });
    return result;
}

Tensor adjoint_last_two_cpu(const Tensor& input) {
    Tensor transposed = transpose_last_two_view(input);
    if (input.dtype() == DType::ComplexFloat) {
        return conjugate_contiguous_cpu<float>(transposed.contiguous());
    }
    if (input.dtype() == DType::ComplexDouble) {
        return conjugate_contiguous_cpu<double>(transposed.contiguous());
    }
    return transposed;
}

template <typename T>
void sum_to_shape_recursive(
    const T* src, const std::vector<int64_t>& src_shape,
    const std::vector<int64_t>& src_strides,
    T* dst, const std::vector<int64_t>& dst_shape,
    const std::vector<int64_t>& dst_strides,
    int64_t dim, int64_t src_offset, int64_t dst_offset) {
    if (dim == static_cast<int64_t>(src_shape.size())) {
        dst[dst_offset] = static_cast<T>(
            matmul_to_accum(dst[dst_offset]) + matmul_to_accum(src[src_offset]));
        return;
    }

    const int64_t leading = static_cast<int64_t>(src_shape.size()) -
                            static_cast<int64_t>(dst_shape.size());
    const int64_t dst_dim = dim - leading;
    const bool reduce = dst_dim < 0 || dst_shape[dst_dim] == 1;
    const int64_t dst_stride = (dst_dim < 0 || reduce) ? 0 : dst_strides[dst_dim];
    for (int64_t i = 0; i < src_shape[dim]; ++i) {
        sum_to_shape_recursive(
            src, src_shape, src_strides, dst, dst_shape, dst_strides,
            dim + 1, src_offset + i * src_strides[dim],
            dst_offset + (reduce ? 0 : i * dst_stride));
    }
}

Tensor sum_to_shape_cpu(const Tensor& input, const std::vector<int64_t>& target_shape) {
    const auto source_shape = static_cast<std::vector<int64_t>>(input.shape());
    if (target_shape.size() > source_shape.size()) {
        TP_THROW(RuntimeError, "matmul backward: target rank exceeds source rank");
    }
    const int64_t leading = static_cast<int64_t>(source_shape.size()) -
                            static_cast<int64_t>(target_shape.size());
    for (size_t i = 0; i < target_shape.size(); ++i) {
        const int64_t source_dim = source_shape[leading + static_cast<int64_t>(i)];
        if (target_shape[i] != 1 && target_shape[i] != source_dim) {
            TP_THROW(RuntimeError, "matmul backward: incompatible gradient shape");
        }
    }

    if (source_shape == target_shape) return input;
    Tensor result = Tensor::zeros(target_shape, input.dtype(), input.device());

#define SUM_TO_CASE(ctype, name) \
    case DType::name: \
        sum_to_shape_recursive<ctype>( \
            input.data_ptr<ctype>(), source_shape, input.strides(), \
            result.data_ptr<ctype>(), target_shape, result.strides(), 0, 0, 0); \
        return result;

    switch (input.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(SUM_TO_CASE)
        case DType::ComplexHalf:
            sum_to_shape_recursive<complex<Half>>(
                input.data_ptr<complex<Half>>(), source_shape, input.strides(),
                result.data_ptr<complex<Half>>(), target_shape, result.strides(), 0, 0, 0);
            return result;
        case DType::ComplexFloat:
            sum_to_shape_recursive<complex<float>>(
                input.data_ptr<complex<float>>(), source_shape, input.strides(),
                result.data_ptr<complex<float>>(), target_shape, result.strides(), 0, 0, 0);
            return result;
        case DType::ComplexDouble:
            sum_to_shape_recursive<complex<double>>(
                input.data_ptr<complex<double>>(), source_shape, input.strides(),
                result.data_ptr<complex<double>>(), target_shape, result.strides(), 0, 0, 0);
            return result;
        case DType::BComplex32:
            sum_to_shape_recursive<complex<BFloat16>>(
                input.data_ptr<complex<BFloat16>>(), source_shape, input.strides(),
                result.data_ptr<complex<BFloat16>>(), target_shape, result.strides(), 0, 0, 0);
            return result;
        default:
            TP_THROW(NotImplementedError, "matmul backward: unsupported dtype");
    }
#undef SUM_TO_CASE
}

struct MatmulBackwardInputs {
    Tensor self_matrix;
    Tensor other_matrix;
    Tensor grad_matrix;
    std::vector<int64_t> self_shape;
    std::vector<int64_t> other_shape;
    bool self_vector = false;
    bool other_vector = false;
};

MatmulBackwardInputs normalize_matmul_backward_inputs(
    const Tensor& grad_output, const Tensor& self, const Tensor& other) {
    MatmulBackwardInputs normalized;
    normalized.self_vector = self.dim() == 1;
    normalized.other_vector = other.dim() == 1;
    normalized.self_shape = static_cast<std::vector<int64_t>>(self.shape());
    normalized.other_shape = static_cast<std::vector<int64_t>>(other.shape());
    normalized.self_matrix = normalized.self_vector ? self.unsqueeze(0) : self;
    normalized.other_matrix = normalized.other_vector ? other.unsqueeze(-1) : other;
    normalized.grad_matrix = grad_output;

    if (normalized.self_vector && normalized.other_vector) {
        normalized.grad_matrix = grad_output.unsqueeze(0).unsqueeze(0);
    } else if (normalized.self_vector) {
        normalized.grad_matrix = grad_output.unsqueeze(-2);
    } else if (normalized.other_vector) {
        normalized.grad_matrix = grad_output.unsqueeze(-1);
    }
    return normalized;
}

} // namespace

Tensor matmul_backward_self_kernel(
    const Tensor& grad_output, const Tensor& self, const Tensor& other) {
    const MatmulBackwardInputs normalized =
        normalize_matmul_backward_inputs(grad_output, self, other);
    Tensor grad = matmul_kernel(
        normalized.grad_matrix,
        adjoint_last_two_cpu(normalized.other_matrix));
    std::vector<int64_t> target_shape = static_cast<std::vector<int64_t>>(
        normalized.self_matrix.shape());
    grad = sum_to_shape_cpu(grad, target_shape);
    if (normalized.self_vector) grad = grad.squeeze(0);
    if (grad.dtype() != self.dtype()) grad = grad.to(self.dtype());
    return grad;
}

Tensor matmul_backward_other_kernel(
    const Tensor& grad_output, const Tensor& self, const Tensor& other) {
    const MatmulBackwardInputs normalized =
        normalize_matmul_backward_inputs(grad_output, self, other);
    Tensor grad = matmul_kernel(
        adjoint_last_two_cpu(normalized.self_matrix),
        normalized.grad_matrix);
    std::vector<int64_t> target_shape = static_cast<std::vector<int64_t>>(
        normalized.other_matrix.shape());
    grad = sum_to_shape_cpu(grad, target_shape);
    if (normalized.other_vector) grad = grad.squeeze(-1);
    if (grad.dtype() != other.dtype()) grad = grad.to(other.dtype());
    return grad;
}

namespace {

// True when every batch item is a row-major or transposed-view matrix, so a
// per-slice GEMM can consume the stack through strides without a copy.
bool batch_items_contiguous_or_transposed(const Tensor& t) {
    if (t.dim() != 3) return false;
    const int64_t s1 = t.size(1), s2 = t.size(2);
    const int64_t st1 = t.stride(1), st2 = t.stride(2);
    // Per-slice row-major (column stride 1, row stride covering the inner
    // extent) or its transposed-storage mirror (row stride 1, column stride
    // covering the outer extent).  Both must hold strictly: a size-1 inner
    // dimension with arbitrary strides can satisfy the stride pattern while
    // violating CBLAS's lead-dimension validation.
    return (st2 == 1 && st1 >= s2) ||
           (st1 == 1 && st2 >= s1);
}

#ifdef USE_MKL
// Bounded (<= 64 entry) cache of MKL JIT small-GEMM microkernels for small
// batched Float32/Float64 products (e.g. bmm[16x64x64]).  A JIT microkernel
// is inherently single-threaded and skips CBLAS dispatch, argument checks,
// and per-worker MKL_Set_Num_Threads_Local calls inside parallel_for.
struct MklJitGemmKey {
    MKL_INT m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
    uint64_t alpha_bits = 0, beta_bits = 0;
    bool trans_a = false, trans_b = false, is_double = false;
    bool operator==(const MklJitGemmKey& o) const {
        return m == o.m && n == o.n && k == o.k &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
               alpha_bits == o.alpha_bits && beta_bits == o.beta_bits &&
               trans_a == o.trans_a && trans_b == o.trans_b &&
               is_double == o.is_double;
    }
};

struct MklJitGemmEntry {
    std::shared_ptr<void> jitter;
    sgemm_jit_kernel_t sfn = nullptr;
    dgemm_jit_kernel_t dfn = nullptr;
};

class MklJitGemmCache {
public:
    MklJitGemmEntry get_or_create(const MklJitGemmKey& key,
                                  double alpha, double beta) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i].first == key) {
                    if (i != 0) {
                        auto hit = std::move(entries_[i]);
                        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
                        entries_.insert(entries_.begin(), std::move(hit));
                    }
                    return entries_.front().second;
                }
            }
        }
        void* raw = nullptr;
        const MKL_TRANSPOSE ta = key.trans_a ? MKL_TRANS : MKL_NOTRANS;
        const MKL_TRANSPOSE tb = key.trans_b ? MKL_TRANS : MKL_NOTRANS;
        MklJitGemmEntry created;
        mkl_jit_status_t st = MKL_JIT_ERROR;
        if (key.is_double) {
            st = mkl_jit_create_dgemm(&raw, MKL_ROW_MAJOR, ta, tb,
                                      key.m, key.n, key.k,
                                      alpha, key.lda, key.ldb, beta, key.ldc);
            if (st == MKL_JIT_SUCCESS && raw != nullptr) {
                created.jitter = std::shared_ptr<void>(raw, [](void* p) {
                    if (p) mkl_jit_destroy(p);
                });
                created.dfn = mkl_jit_get_dgemm_ptr(raw);
            } else if (raw != nullptr) {
                mkl_jit_destroy(raw);
            }
        } else {
            st = mkl_jit_create_sgemm(&raw, MKL_ROW_MAJOR, ta, tb,
                                      key.m, key.n, key.k,
                                      static_cast<float>(alpha), key.lda, key.ldb,
                                      static_cast<float>(beta), key.ldc);
            if (st == MKL_JIT_SUCCESS && raw != nullptr) {
                created.jitter = std::shared_ptr<void>(raw, [](void* p) {
                    if (p) mkl_jit_destroy(p);
                });
                created.sfn = mkl_jit_get_sgemm_ptr(raw);
            } else if (raw != nullptr) {
                mkl_jit_destroy(raw);
            }
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            for (const auto& e : entries_) {
                if (e.first == key) return e.second;
            }
            entries_.insert(entries_.begin(), {key, created});
            if (entries_.size() > 64) entries_.pop_back();
        }
        return created;
    }

private:
    std::mutex mtx_;
    std::vector<std::pair<MklJitGemmKey, MklJitGemmEntry>> entries_;
};

MklJitGemmCache& mkl_jit_gemm_cache() {
    static MklJitGemmCache* cache = new MklJitGemmCache();
    return *cache;
}
#endif

template <typename T>
void bgemm_batch(const Tensor& batch1, const Tensor& batch2, Tensor& result,
                 double alpha, double beta);

Tensor bmm_kernel(const Tensor& self, const Tensor& batch2) {
    if (self.dim() != 3) TP_THROW(RuntimeError, "batch1 must be a 3D tensor");
    if (batch2.dim() != 3) TP_THROW(RuntimeError, "batch2 must be a 3D tensor");
    // (B, M, K) @ (B, K, N): batch2's leading dims must match [B, K].
    if (self.size(0) != batch2.size(0) || self.size(2) != batch2.size(1)) {
        TP_THROW(RuntimeError, "Expected size for first two dimensions of batch2 tensor to be: [",
                 self.size(0), ", ", self.size(2), "] but got: [", batch2.size(0), ", ",
                 batch2.size(1), "].");
    }
    if (self.dtype() != batch2.dtype()) {
        TP_THROW(RuntimeError, "expected scalar type ", scalarTypeName(self.dtype()),
                 " but found ", scalarTypeName(batch2.dtype()));
    }
    check_cpu_matmul_dtype(self.dtype());
    const int64_t B = self.size(0), M = self.size(1), K = self.size(2);
    const int64_t N = batch2.size(2);
    // One batch item is the matrix product with the leading dimension folded
    // out.  The fold reaches the route that was timed for that matrix shape and
    // skips the batched primitive's setup, which costs more than it saves when
    // there is nothing to batch; the three views share the destination, so the
    // product is written straight into the result.
    if (B == 1) {
        Tensor result = Tensor::empty({B, M, N}, self.dtype(), self.device());
        Tensor lhs =
            self.as_strided({M, K}, {self.stride(1), self.stride(2)});
        Tensor rhs =
            batch2.as_strided({K, N}, {batch2.stride(1), batch2.stride(2)});
        Tensor lane =
            result.as_strided({M, N}, {result.stride(1), result.stride(2)});
        mm_into_impl(lhs, rhs, lane);
        return result;
    }
    // Under MKL, route contiguous/transposed 3D float/complex bmm straight to
    // bgemm_batch (bypassing matmul_batched_2d's N-D broadcast/vector setup).
    // On non-MKL builds, thin slices keep bgemm_batch while fat stacks use
    // matmul_batched_2d / oneDNN.
    if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
         self.dtype() == DType::ComplexFloat || self.dtype() == DType::ComplexDouble) &&
#ifndef USE_MKL
        (M == 1 || N == 1 || K == 1) &&
#endif
        batch_items_contiguous_or_transposed(self) &&
        batch_items_contiguous_or_transposed(batch2)) {
        if (B == 0 || M == 0 || N == 0) {
            return Tensor::empty({B, M, N}, self.dtype(), self.device());
        }
        if (K == 0) {
            return Tensor::zeros({B, M, N}, self.dtype(), self.device());
        }
        Tensor result = Tensor::empty({B, M, N}, self.dtype(), self.device());
        if (self.dtype() == DType::Float32) {
            bgemm_batch<float>(self, batch2, result, 1.0, 0.0);
        } else if (self.dtype() == DType::Float64) {
            bgemm_batch<double>(self, batch2, result, 1.0, 0.0);
        } else if (self.dtype() == DType::ComplexFloat) {
            bgemm_batch<complex<float>>(self, batch2, result, 1.0, 0.0);
        } else {
            bgemm_batch<complex<double>>(self, batch2, result, 1.0, 0.0);
        }
        return result;
    }
    return matmul_batched_2d(self, batch2, {self.size(0)}, {batch2.size(0)});
}

// One batched GEMM over per-slice raw pointers (batch dimension folded out):
// result[b] = alpha * op(A[b]) @ op(B[b]) + beta * result[b].  Operands must
// satisfy batch_items_contiguous_or_transposed and result must be
// contiguous; f32/f64 only (low precision keeps the opmath batched path).
template <typename T>
void bgemm_batch(const Tensor& batch1, const Tensor& batch2, Tensor& result,
                 double alpha, double beta) {
    const int64_t B = result.size(0);
    const int64_t M = result.size(1), N = result.size(2);
    const int64_t K = batch1.size(2);
    const int64_t s1_0 = batch1.stride(0), s1_1 = batch1.stride(1), s1_2 = batch1.stride(2);
    const int64_t s2_0 = batch2.stride(0), s2_1 = batch2.stride(1), s2_2 = batch2.stride(2);
    const int64_t sr_0 = result.stride(0), sr_1 = result.stride(1);
#if !defined(USE_MKL) && !defined(USE_BLAS)
    const int64_t sr_2 = result.stride(2);
#endif
    // Row-major CBLAS arguments; the per-slice matrix strides carry any
    // transposed views directly.  Each orientation carries a lead-dimension
    // requirement: NoTrans needs the row stride to cover the operand's inner
    // extent, Trans needs the column stride to cover the outer extent.  When
    // both strides are 1 (a degenerate inner dimension) either flag is
    // semantically fine but only one satisfies CBLAS validation, so pick by
    // the requirement instead of by stride pattern.
    auto pick_a = [&](bool& trans, int64_t& ld) {
        if (s1_2 == 1 && s1_1 >= K) { trans = false; ld = s1_1; return; }
        trans = true; ld = s1_2;
    };
    auto pick_b = [&](bool& trans, int64_t& ld) {
        if (s2_2 == 1 && s2_1 >= N) { trans = false; ld = s2_1; return; }
        trans = true; ld = s2_2;
    };
    bool trans_a; int64_t lda;
    bool trans_b; int64_t ldb;
    pick_a(trans_a, lda);
    pick_b(trans_b, ldb);
    const T* A = batch1.data_ptr<T>();
    const T* Bp = batch2.data_ptr<T>();
    T* C = result.data_ptr<T>();
    const T alpha_t = static_cast<T>(alpha);
    const T beta_t = static_cast<T>(beta);
#ifdef USE_MKL
    // The grouped interface uses MKL's native index type.  Keep the
    // per-slice path for oversized tensors and for nonzero beta, whose
    // historical first-slice/next-slice semantics cannot be represented by
    // one grouped call.
    const auto mkl_int_fits = [](int64_t value) {
        return value >= static_cast<int64_t>(std::numeric_limits<MKL_INT>::min()) &&
               value <= static_cast<int64_t>(std::numeric_limits<MKL_INT>::max());
    };
    if (B > 1 && beta_t == T(0) &&
        mkl_int_fits(B) && mkl_int_fits(M) && mkl_int_fits(N) &&
        mkl_int_fits(K) && mkl_int_fits(lda) && mkl_int_fits(ldb) &&
        mkl_int_fits(sr_1)) {
        const CBLAS_TRANSPOSE TA = trans_a ? CblasTrans : CblasNoTrans;
        const CBLAS_TRANSPOSE TB = trans_b ? CblasTrans : CblasNoTrans;
        const MKL_INT m = static_cast<MKL_INT>(M);
        const MKL_INT n = static_cast<MKL_INT>(N);
        const MKL_INT k = static_cast<MKL_INT>(K);
        const MKL_INT lda_mkl = static_cast<MKL_INT>(lda);
        const MKL_INT ldb_mkl = static_cast<MKL_INT>(ldb);
        const MKL_INT ldc_mkl = static_cast<MKL_INT>(sr_1);
        const MKL_INT group_count = 1;
        const MKL_INT group_size = static_cast<MKL_INT>(B);
        const double slice_macs = static_cast<double>(M) *
                                  static_cast<double>(N) *
                                  static_cast<double>(K);
        const int64_t nthreads = parallel::get_num_threads();
        if (B >= 4 && slice_macs <= 1048576.0 &&
            nthreads > 1 && !parallel::in_parallel_region()) {
            const int64_t grain = std::max<int64_t>(1, B / nthreads);
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
                if (M <= 128 && N <= 128 && K <= 128) {
                    MklJitGemmKey jkey;
                    jkey.m = m; jkey.n = n; jkey.k = k;
                    jkey.lda = lda_mkl; jkey.ldb = ldb_mkl; jkey.ldc = ldc_mkl;
                    jkey.trans_a = trans_a; jkey.trans_b = trans_b;
                    jkey.is_double = std::is_same_v<T, double>;
                    if constexpr (std::is_same_v<T, float>) {
                        uint32_t ab = 0, bb = 0;
                        std::memcpy(&ab, &alpha_t, sizeof(float));
                        std::memcpy(&bb, &beta_t, sizeof(float));
                        jkey.alpha_bits = ab; jkey.beta_bits = bb;
                    } else {
                        std::memcpy(&jkey.alpha_bits, &alpha_t, sizeof(double));
                        std::memcpy(&jkey.beta_bits, &beta_t, sizeof(double));
                    }
                    struct TlJitSlot {
                        bool valid = false;
                        MklJitGemmKey key;
                        MklJitGemmEntry entry;
                    };
                    thread_local TlJitSlot tl_jit;
                    if (!tl_jit.valid || !(tl_jit.key == jkey)) {
                        tl_jit.key = jkey;
                        tl_jit.entry = mkl_jit_gemm_cache().get_or_create(
                            jkey, static_cast<double>(alpha_t),
                            static_cast<double>(beta_t));
                        tl_jit.valid = true;
                    }
                    if (tl_jit.entry.jitter) {
                        void* jitter = tl_jit.entry.jitter.get();
                        if constexpr (std::is_same_v<T, float>) {
                            sgemm_jit_kernel_t jfn = tl_jit.entry.sfn;
                            if (jfn != nullptr) {
                                parallel::parallel_for(0, B, grain, [&](int64_t begin, int64_t end) {
                                    for (int64_t bi = begin; bi < end; ++bi) {
                                        jfn(jitter, const_cast<float*>(A + bi * s1_0),
                                            const_cast<float*>(Bp + bi * s2_0),
                                            C + bi * sr_0);
                                    }
                                });
                                return;
                            }
                        } else {
                            dgemm_jit_kernel_t jfn = tl_jit.entry.dfn;
                            if (jfn != nullptr) {
                                parallel::parallel_for(0, B, grain, [&](int64_t begin, int64_t end) {
                                    for (int64_t bi = begin; bi < end; ++bi) {
                                        jfn(jitter, const_cast<double*>(A + bi * s1_0),
                                            const_cast<double*>(Bp + bi * s2_0),
                                            C + bi * sr_0);
                                    }
                                });
                                return;
                            }
                        }
                    }
                }
            }
            parallel::parallel_for(0, B, grain, [&](int64_t begin, int64_t end) {
                MklLocalOneThreadGuard guard;
                for (int64_t bi = begin; bi < end; ++bi) {
                    const T* a_slice = A + bi * s1_0;
                    const T* b_slice = Bp + bi * s2_0;
                    T* c_slice = C + bi * sr_0;
                    if constexpr (std::is_same_v<T, float>) {
                        cblas_sgemm(CblasRowMajor, TA, TB, m, n, k, alpha_t,
                                    a_slice, lda_mkl, b_slice, ldb_mkl,
                                    beta_t, c_slice, ldc_mkl);
                    } else if constexpr (std::is_same_v<T, double>) {
                        cblas_dgemm(CblasRowMajor, TA, TB, m, n, k, alpha_t,
                                    a_slice, lda_mkl, b_slice, ldb_mkl,
                                    beta_t, c_slice, ldc_mkl);
                    } else if constexpr (std::is_same_v<T, complex<float>>) {
                        cblas_cgemm(CblasRowMajor, TA, TB, m, n, k, &alpha_t,
                                    a_slice, lda_mkl, b_slice, ldb_mkl,
                                    &beta_t, c_slice, ldc_mkl);
                    } else {
                        cblas_zgemm(CblasRowMajor, TA, TB, m, n, k, &alpha_t,
                                    a_slice, lda_mkl, b_slice, ldb_mkl,
                                    &beta_t, c_slice, ldc_mkl);
                    }
                }
            });
            return;
        }
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
            const T* a_stack[64];
            const T* b_stack[64];
            T* c_stack[64];
            std::vector<const T*> a_vec;
            std::vector<const T*> b_vec;
            std::vector<T*> c_vec;
            const T** a_ptrs = a_stack;
            const T** b_ptrs = b_stack;
            T** c_ptrs = c_stack;
            if (B > 64) {
                a_vec.resize(static_cast<size_t>(B));
                b_vec.resize(static_cast<size_t>(B));
                c_vec.resize(static_cast<size_t>(B));
                a_ptrs = a_vec.data();
                b_ptrs = b_vec.data();
                c_ptrs = c_vec.data();
            }
            for (int64_t bi = 0; bi < B; ++bi) {
                a_ptrs[bi] = A + bi * s1_0;
                b_ptrs[bi] = Bp + bi * s2_0;
                c_ptrs[bi] = C + bi * sr_0;
            }
            if constexpr (std::is_same_v<T, float>) {
                cblas_sgemm_batch(
                    CblasRowMajor, &TA, &TB, &m, &n, &k, &alpha_t,
                    a_ptrs, &lda_mkl, b_ptrs, &ldb_mkl,
                    &beta_t, c_ptrs, &ldc_mkl, group_count, &group_size);
            } else {
                cblas_dgemm_batch(
                    CblasRowMajor, &TA, &TB, &m, &n, &k, &alpha_t,
                    a_ptrs, &lda_mkl, b_ptrs, &ldb_mkl,
                    &beta_t, c_ptrs, &ldc_mkl, group_count, &group_size);
            }
        } else {
            std::vector<const void*> a_ptrs(static_cast<size_t>(B));
            std::vector<const void*> b_ptrs(static_cast<size_t>(B));
            std::vector<void*> c_ptrs(static_cast<size_t>(B));
            for (int64_t bi = 0; bi < B; ++bi) {
                a_ptrs[static_cast<size_t>(bi)] = A + bi * s1_0;
                b_ptrs[static_cast<size_t>(bi)] = Bp + bi * s2_0;
                c_ptrs[static_cast<size_t>(bi)] = C + bi * sr_0;
            }
            if constexpr (std::is_same_v<T, complex<float>>) {
                cblas_cgemm_batch(
                    CblasRowMajor, &TA, &TB, &m, &n, &k, &alpha_t,
                    a_ptrs.data(), &lda_mkl, b_ptrs.data(), &ldb_mkl,
                    &beta_t, c_ptrs.data(), &ldc_mkl, group_count, &group_size);
            } else {
                cblas_zgemm_batch(
                    CblasRowMajor, &TA, &TB, &m, &n, &k, &alpha_t,
                    a_ptrs.data(), &lda_mkl, b_ptrs.data(), &ldb_mkl,
                    &beta_t, c_ptrs.data(), &ldc_mkl, group_count, &group_size);
            }
        }
        return;
    }
#endif
    for (int64_t bi = 0; bi < B; ++bi) {
        const int64_t a_off = bi * s1_0;
        const int64_t b_off = bi * s2_0;
#if defined(USE_MKL) || defined(USE_BLAS)
        // beta == 0 must stay zero for every slice (bmm); only a nonzero
        // beta turns into an accumulate chain (baddbmm).
        const T beta_i = (bi == 0 || beta_t == T(0)) ? beta_t : T(1);
        const int64_t ldc = sr_1;
        const CBLAS_TRANSPOSE TA = trans_a ? CblasTrans : CblasNoTrans;
        const CBLAS_TRANSPOSE TB = trans_b ? CblasTrans : CblasNoTrans;
        if constexpr (std::is_same_v<T, float>) {
            cblas_sgemm(CblasRowMajor, TA, TB, (int)M, (int)N, (int)K,
                        alpha_t, A + a_off, (int)lda, Bp + b_off, (int)ldb,
                        beta_i, C + bi * sr_0, (int)ldc);
        } else if constexpr (std::is_same_v<T, double>) {
            cblas_dgemm(CblasRowMajor, TA, TB, (int)M, (int)N, (int)K,
                        alpha_t, A + a_off, (int)lda, Bp + b_off, (int)ldb,
                        beta_i, C + bi * sr_0, (int)ldc);
        } else if constexpr (std::is_same_v<T, complex<float>>) {
            cblas_cgemm(CblasRowMajor, TA, TB, (int)M, (int)N, (int)K,
                        &alpha_t, A + a_off, (int)lda, Bp + b_off, (int)ldb,
                        &beta_i, C + bi * sr_0, (int)ldc);
        } else {
            cblas_zgemm(CblasRowMajor, TA, TB, (int)M, (int)N, (int)K,
                        &alpha_t, A + a_off, (int)lda, Bp + b_off, (int)ldb,
                        &beta_i, C + bi * sr_0, (int)ldc);
        }
#else
        (void)alpha_t; (void)beta_t;
        gemm_strided<T>(M, N, K,
                        A + a_off, trans_a ? 1 : lda, trans_a ? lda : 1,
                        Bp + b_off, trans_b ? 1 : ldb, trans_b ? ldb : 1,
                        C + bi * sr_0, sr_1, sr_2);
#endif
    }
}

}  // namespace

Tensor baddbmm_kernel(const Tensor& input, const Tensor& batch1, const Tensor& batch2,
                      const Scalar& beta_arg, const Scalar& alpha) {
    Scalar beta = beta_arg;
    // against `input`, so a wrong K shows up as an expand error.
    if (batch1.dim() != 3) TP_THROW(RuntimeError, "batch1 must be a 3D tensor");
    if (batch2.dim() != 3) TP_THROW(RuntimeError, "batch2 must be a 3D tensor");
    if (batch1.size(0) != batch2.size(0) || batch1.size(2) != batch2.size(1)) {
        TP_THROW(RuntimeError, "Expected size for first two dimensions of batch2 tensor to be: [",
                 batch1.size(0), ", ", batch1.size(2), "] but got: [", batch2.size(0), ", ",
                 batch2.size(1), "].");
    }
    if (input.dtype() != batch1.dtype() || batch1.dtype() != batch2.dtype()) {
        TP_THROW(RuntimeError, "Input dtypes must be the same, got: input ",
                 elementTypeName(input.dtype()), ", batch1: ",
                 elementTypeName(batch1.dtype()), ", batch2: ",
                 elementTypeName(batch2.dtype()));
    }
    check_cpu_matmul_dtype(batch1.dtype());

    const int64_t B = batch1.size(0);
    const int64_t M = batch1.size(1);
    const int64_t N = batch2.size(2);
    const double beta_v = beta.toDouble();
    const double alpha_v = alpha.toDouble();

    const std::vector<int64_t> target{B, M, N};

#if defined(USE_MKL) || defined(USE_BLAS)
    // Fused batched GEMM: seed materializes the broadcast of `input` once,
    // then a single GEMM chain per slice applies beta/alpha natively -- no
    // standalone (B, M, N) product and no pointwise add pass.
    const bool fused_ok =
        (batch1.dtype() == DType::Float32 || batch1.dtype() == DType::Float64) &&
        batch_items_contiguous_or_transposed(batch1) &&
        batch_items_contiguous_or_transposed(batch2);
    if (fused_ok) {
        // GEMM always runs with beta = 0 into a fresh buffer (MKL's
        // beta != 0 kernel selection is markedly slower here); the seed
        // folds in through one pointwise pass afterwards.
        Tensor result = Tensor::empty(target, batch1.dtype(), batch1.device());
        if (B == 0 || M == 0 || N == 0) {
            if (beta_v != 0.0 && B > 0 && M > 0 && N > 0) {
                result.copy_(detail::contiguous_clone(expand_gemm_input(input, target)));
                if (beta_v != 1.0) result.mul_(beta);
            } else if (beta_v != 0.0 && (M == 0 || N == 0) && batch1.size(2) != 0) {
                // (B, M, 0) x (B, 0, N) contraction over an empty axis: the
                // product contributes nothing, beta * seed remains.
            }
            return result;
        }
        const int64_t K = batch1.size(2);
        if (K == 0) {
            // Empty contraction: the product contributes nothing.
            result.copy_(detail::contiguous_clone(expand_gemm_input(input, target)));
            if (beta_v != 1.0) result.mul_(beta);
            return result;
        }
        // Fused per-slice alpha GEMM (beta=0) + L1-hot SIMD epilogue when
        // input matches a common broadcast shape (eliminates separate mul_
        // and add_ dispatches + extra full-buffer passes).
        enum class BSeedKind : uint8_t { None, Full3D, Broadcast2D, Row1D, Scalar, Other };
        BSeedKind bseed = BSeedKind::None;
        if (beta_v != 0.0) {
            const bool not_neg = !input.unsafeGetTensorImpl()->storage().is_negated();
            if (not_neg && input.is_contiguous()) {
                if (input.dim() == 3 && input.size(0) == B && input.size(1) == M && input.size(2) == N) {
                    bseed = BSeedKind::Full3D;
                } else if ((input.dim() == 3 && input.size(0) == 1 && input.size(1) == M && input.size(2) == N) ||
                           (input.dim() == 2 && input.size(0) == M && input.size(1) == N)) {
                    bseed = BSeedKind::Broadcast2D;
                } else if ((input.dim() == 1 && input.size(0) == N) ||
                           (input.dim() == 2 && input.size(0) == 1 && input.size(1) == N) ||
                           (input.dim() == 3 && input.size(0) == 1 && input.size(1) == 1 && input.size(2) == N)) {
                    bseed = BSeedKind::Row1D;
                } else if (input.numel() == 1 &&
                           (input.dim() == 0 ||
                            (input.dim() == 1 && input.size(0) == 1) ||
                            (input.dim() == 2 && input.size(0) == 1 && input.size(1) == 1) ||
                            (input.dim() == 3 && input.size(0) == 1 && input.size(1) == 1 && input.size(2) == 1))) {
                    bseed = BSeedKind::Scalar;
                } else {
                    bseed = BSeedKind::Other;
                }
            } else {
                bseed = BSeedKind::Other;
            }
        }
#ifdef USE_MKL
        const auto s1 = batch1.strides();
        const auto s2 = batch2.strides();
        const bool trans_a = !(s1[2] == 1 && s1[1] >= K);
        const int64_t lda = trans_a ? s1[2] : s1[1];
        const bool trans_b = !(s2[2] == 1 && s2[1] >= N);
        const int64_t ldb = trans_b ? s2[2] : s2[1];
        const double slice_macs = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        const int64_t nthreads = parallel::get_num_threads();
        if (B >= 4 && slice_macs <= 1048576.0 && nthreads > 1 &&
            !parallel::in_parallel_region() && bseed != BSeedKind::Other) {
            const CBLAS_TRANSPOSE TA = trans_a ? CblasTrans : CblasNoTrans;
            const CBLAS_TRANSPOSE TB = trans_b ? CblasTrans : CblasNoTrans;
            const int64_t plane = M * N;
            const int64_t grain = std::max<int64_t>(1, B / nthreads);
            if (batch1.dtype() == DType::Float32) {
                const float* A = batch1.data_ptr<float>();
                const float* Bp = batch2.data_ptr<float>();
                float* C = result.data_ptr<float>();
                const float* in_ptr = (bseed != BSeedKind::None) ? input.data_ptr<float>() : nullptr;
                const float fa = static_cast<float>(alpha_v);
                const float fb = static_cast<float>(beta_v);
                const float fscalar = (bseed == BSeedKind::Scalar) ? (fb * in_ptr[0]) : 0.0f;
                parallel::parallel_for(0, B, grain, [&](int64_t begin, int64_t end) {
                    MklLocalOneThreadGuard guard;
                    for (int64_t bi = begin; bi < end; ++bi) {
                        float* c_slice = C + bi * plane;
                        cblas_sgemm(CblasRowMajor, TA, TB, M, N, K, fa,
                                    A + bi * s1[0], lda, Bp + bi * s2[0], ldb,
                                    0.0f, c_slice, N);
                        if (bseed == BSeedKind::Full3D) {
                            la_add_contig_f32_serial(c_slice, in_ptr + bi * plane, plane, fb);
                        } else if (bseed == BSeedKind::Broadcast2D) {
                            la_add_contig_f32_serial(c_slice, in_ptr, plane, fb);
                        } else if (bseed == BSeedKind::Row1D) {
                            for (int64_t m = 0; m < M; ++m) {
                                la_add_contig_f32_serial(c_slice + m * N, in_ptr, N, fb);
                            }
                        } else if (bseed == BSeedKind::Scalar) {
                            la_add_scalar_f32_serial(c_slice, plane, fscalar);
                        }
                    }
                });
                return result;
            } else {
                const double* A = batch1.data_ptr<double>();
                const double* Bp = batch2.data_ptr<double>();
                double* C = result.data_ptr<double>();
                const double* in_ptr = (bseed != BSeedKind::None) ? input.data_ptr<double>() : nullptr;
                const double dscalar = (bseed == BSeedKind::Scalar) ? (beta_v * in_ptr[0]) : 0.0;
                parallel::parallel_for(0, B, grain, [&](int64_t begin, int64_t end) {
                    MklLocalOneThreadGuard guard;
                    for (int64_t bi = begin; bi < end; ++bi) {
                        double* c_slice = C + bi * plane;
                        cblas_dgemm(CblasRowMajor, TA, TB, M, N, K, alpha_v,
                                    A + bi * s1[0], lda, Bp + bi * s2[0], ldb,
                                    0.0, c_slice, N);
                        if (bseed == BSeedKind::Full3D) {
                            la_add_contig_f64_serial(c_slice, in_ptr + bi * plane, plane, beta_v);
                        } else if (bseed == BSeedKind::Broadcast2D) {
                            la_add_contig_f64_serial(c_slice, in_ptr, plane, beta_v);
                        } else if (bseed == BSeedKind::Row1D) {
                            for (int64_t m = 0; m < M; ++m) {
                                la_add_contig_f64_serial(c_slice + m * N, in_ptr, N, beta_v);
                            }
                        } else if (bseed == BSeedKind::Scalar) {
                            for (int64_t i = 0; i < plane; ++i) c_slice[i] += dscalar;
                        }
                    }
                });
                return result;
            }
        }
#endif
        if (batch1.dtype() == DType::Float32) {
            bool bmm_done = false;
#if defined(USE_ONEDNN) && !defined(USE_MKL)
            // On non-MKL builds (e.g. ARM64), route non-thin batched f32 GEMM
            // (like baddbmm[16x64x64]) to oneDNN's multi-threaded 3D batched
            // matmul with fused alpha post-op instead of B serial OpenBLAS
            // calls, then apply the L2-hot NEON epilogue for beta * input.
            const float fa_bmm = static_cast<float>(alpha_v);
            if (B > 1 && M > 1 && N > 1 && K > 1 && fa_bmm != 0.0f) {
                bmm_done = matmul_onednn(batch1, batch2, result, fa_bmm);
            }
#endif
            if (!bmm_done) {
                bgemm_batch<float>(batch1, batch2, result, alpha_v, 0.0);
            }
            if (bseed == BSeedKind::Full3D) {
                epilogue_add_contig_f32(result.data_ptr<float>(), input.data_ptr<float>(), B * M * N, static_cast<float>(beta_v));
                return result;
            } else if (bseed == BSeedKind::Broadcast2D) {
                epilogue_add_row_f32(result.data_ptr<float>(), input.data_ptr<float>(), B, M * N, static_cast<float>(beta_v));
                return result;
            } else if (bseed == BSeedKind::Row1D) {
                epilogue_add_row_f32(result.data_ptr<float>(), input.data_ptr<float>(), B * M, N, static_cast<float>(beta_v));
                return result;
            } else if (bseed == BSeedKind::Scalar) {
                epilogue_add_scalar_f32(result.data_ptr<float>(), B * M * N, static_cast<float>(beta_v) * input.data_ptr<float>()[0]);
                return result;
            }
        } else {
            bgemm_batch<double>(batch1, batch2, result, alpha_v, 0.0);
            if (bseed == BSeedKind::Full3D) {
                epilogue_add_contig_f64(result.data_ptr<double>(), input.data_ptr<double>(), B * M * N, beta_v);
                return result;
            } else if (bseed == BSeedKind::Broadcast2D) {
                epilogue_add_row_f64(result.data_ptr<double>(), input.data_ptr<double>(), B, M * N, beta_v);
                return result;
            } else if (bseed == BSeedKind::Row1D) {
                epilogue_add_row_f64(result.data_ptr<double>(), input.data_ptr<double>(), B * M, N, beta_v);
                return result;
            } else if (bseed == BSeedKind::Scalar) {
                epilogue_add_scalar_f64(result.data_ptr<double>(), B * M * N, beta_v * input.data_ptr<double>()[0]);
                return result;
            }
        }
        return beta_v != 0.0 ? result.add_(input, beta) : result;
    }
#endif

    Tensor result;
    if (beta_v == 0.0) {
        result = Tensor::empty(target, batch1.dtype(), batch1.device());
    } else {
        result = detail::contiguous_clone(expand_gemm_input(input, target));
        if (beta_v != 1.0) result.mul_(beta);
    }

    Tensor product = bmm_kernel(batch1, batch2);
    if (alpha_v != 1.0) product = product.mul(alpha_v);
    return result.add(product, 1.0);
}

// Row-range matrix-vector product over tp's own thread pool.  Handles both
// row-major and transposed-view layouts; used for small/medium mv workloads
// where BLAS-pool wake latency outweighs its kernel efficiency.
template <typename acc_t>
Tensor gemv_rows(const Tensor& self, const Tensor& vec) {
    const int64_t M = self.size(0), K = self.size(1);
    const acc_t* base = self.data_ptr<acc_t>();
    const int64_t s_m = self.stride(0), s_k = self.stride(1);
    const acc_t* x = vec.data_ptr<acc_t>();
    Tensor result = Tensor::zeros({M}, self.dtype(), self.device());
    acc_t* y = result.data_ptr<acc_t>();
    const int64_t threads = parallel::get_num_threads();
    if (M * K <= 2048) {
        // Tiny: thread hand-off would dominate; a plain serial loop runs in
        // low single-digit microseconds, matching BLAS hot-path latency.
        for (int64_t m = 0; m < M; ++m) {
            const acc_t* row = base + m * s_m;
            acc_t acc{};
            for (int64_t k = 0; k < K; ++k) {
                acc += row[k * s_k] * x[k];
            }
            y[m] = acc;
        }
        return result;
    }
    if (s_k == 1) {
        // Row-major: each thread owns whole rows (sequential k, unit stride).
        const int64_t grain = std::max<int64_t>(1, M / (threads * 4));
        parallel::parallel_for(0, M, grain, [&](int64_t begin, int64_t end) {
            for (int64_t m = begin; m < end; ++m) {
                const acc_t* row = base + m * s_m;
                acc_t acc{};
                for (int64_t k = 0; k < K; ++k) {
                    acc += row[k] * x[k];
                }
                y[m] = acc;
            }
        });
    } else {
        // Transposed view: walk columns so A reads at unit stride and the
        // accumulator vector stays hot in cache.
        const int64_t grain = std::max<int64_t>(1, K / (threads * 4));
        parallel::parallel_for(0, K, grain, [&](int64_t begin, int64_t end) {
            for (int64_t k = begin; k < end; ++k) {
                const acc_t xk = x[k];
                const acc_t* col = base + k * s_k;
                for (int64_t m = 0; m < M; ++m) {
                    y[m] += col[m * s_m] * xk;
                }
            }
        });
    }
    return result;
}

Tensor parallel_gemv(const Tensor& self, const Tensor& vec) {
    if (self.dtype() == DType::Float32) return gemv_rows<float>(self, vec);
    if (self.dtype() == DType::Float64) return gemv_rows<double>(self, vec);
    TP_THROW(RuntimeError, "parallel_gemv: unsupported dtype");
}

Tensor mv_kernel(const Tensor& self, const Tensor& vec) {
    if (self.dim() != 2 || vec.dim() != 1) {
        TP_THROW(RuntimeError, "vector + matrix @ vector expected, got ", 1, ", ",
                 self.dim(), ", ", vec.dim());
    }
    if (self.size(1) != vec.size(0)) {
        TP_THROW(RuntimeError, "size mismatch, got input (", self.size(0), "), mat (",
                 self.size(0), "x", self.size(1), "), vec (", vec.size(0), ")");
    }
    if (self.dtype() != vec.dtype()) {
        // The leading value is addmv's accumulator slot; via mv it echoes vec.
        TP_THROW(RuntimeError, "addmv input tensors must have the same dtype, but got ",
                 scalarTypeName(vec.dtype()), ", ", scalarTypeName(self.dtype()), ", and ",
                 scalarTypeName(vec.dtype()));
    }
    check_cpu_matmul_dtype(self.dtype());

    // bmm-shaped wrapper's extra alloc/copy round-trip.  Both row-major and
    // transposed-view layouts are accepted without a copy, following
    // mm_kernel's stride policy; anything else falls through to the generic
    // batched path below.
#if defined(USE_MKL) || defined(USE_BLAS)
    if (self.dtype() == DType::Float32 || self.dtype() == DType::Float64) {
        const bool is_f32 = self.dtype() == DType::Float32;
        const int64_t M = self.size(0), K = self.size(1);
        const bool row_major = self.is_contiguous();
        const bool col_major_view = self.stride(0) == 1 && self.stride(1) == M;
        if (M != 0 && K != 0 && (row_major || col_major_view) && vec.is_contiguous()) {
            // Mid-size workloads run the row-range reduction on tp's own
            // always-warm intra-op pool: external-BLAS pool wake/sleep jitter
            // makes repeated small sgemv calls bimodal (fast when hot,
            // >100us after the workers park), which dominates real
            // einsum/attention workloads.  Tiny sizes stay serial (thread
            // hand-off would dominate); large ones go to BLAS, whose tuned
            // kernels win there.
            const int64_t mv_elems = M * K;
            if (mv_elems <= 2048) {
                // Tiny: serial self-kernel avoids every dispatch/hand-off
                // cost and runs in low single-digit microseconds.
                return parallel_gemv(self, vec);
            }
            // runtime), which is healthy now that both stacks share gomp.
            // Express both layouts in straight Fortran col-major terms (what
            // the BLAS underneath validates): a row-major MxK matrix reads as
            // a col-major KxM operand needing transposition; a transposed
            // view's buffer already is the col-major MxK matrix.
            Tensor result = Tensor::empty({M}, self.dtype(), self.device());
#ifdef USE_MKL
            // For mid-sized row-major matrices (e.g. 1024x1024), split M across
            // TensorPlay's always-warm spin-waiting IntraopThreadPool with
            // single-threaded MKL sgemv/dgemv per worker: keeps MKL's optimal
            // AVX-512/AVX2 microkernel while avoiding libgomp wake jitter.
            const int64_t nthreads = parallel::get_num_threads();
            if (row_major && nthreads > 1 && !parallel::in_parallel_region() &&
                M >= nthreads * 16 && mv_elems >= 32768 && mv_elems <= 16777216 &&
                M <= INT32_MAX && K <= INT32_MAX) {
                const int64_t grain = std::max<int64_t>(16, M / nthreads);
                if (is_f32) {
                    const float* A = self.data_ptr<float>();
                    const float* x = vec.data_ptr<float>();
                    float* y = result.data_ptr<float>();
                    parallel::parallel_for(0, M, grain, [&](int64_t begin, int64_t end) {
                        MklLocalOneThreadGuard guard;
                        cblas_sgemv(CblasColMajor, CblasTrans,
                                    static_cast<MKL_INT>(K),
                                    static_cast<MKL_INT>(end - begin), 1.0f,
                                    A + begin * K, static_cast<MKL_INT>(K),
                                    x, 1, 0.0f, y + begin, 1);
                    });
                } else {
                    const double* A = self.data_ptr<double>();
                    const double* x = vec.data_ptr<double>();
                    double* y = result.data_ptr<double>();
                    parallel::parallel_for(0, M, grain, [&](int64_t begin, int64_t end) {
                        MklLocalOneThreadGuard guard;
                        cblas_dgemv(CblasColMajor, CblasTrans,
                                    static_cast<MKL_INT>(K),
                                    static_cast<MKL_INT>(end - begin), 1.0,
                                    A + begin * K, static_cast<MKL_INT>(K),
                                    x, 1, 0.0, y + begin, 1);
                    });
                }
                return result;
            }
#endif
            const CBLAS_TRANSPOSE trans = row_major ? CblasTrans : CblasNoTrans;
            const int64_t cm_m = row_major ? K : M;   // col-major rows
            const int64_t cm_n = row_major ? M : K;   // col-major cols
            const int64_t lda = row_major ? K : M;
            if (is_f32) {
                cblas_sgemv(CblasColMajor, trans, (int)cm_m, (int)cm_n, 1.0f,
                            self.data_ptr<float>(), (int)lda,
                            vec.data_ptr<float>(), 1, 0.0f,
                            result.data_ptr<float>(), 1);
            } else {
                cblas_dgemv(CblasColMajor, trans, (int)cm_m, (int)cm_n, 1.0,
                            self.data_ptr<double>(), (int)lda,
                            vec.data_ptr<double>(), 1, 0.0,
                            result.data_ptr<double>(), 1);
            }
            return result;
        }
        if ((M == 0 || K == 0)) {
            return Tensor::zeros({M}, self.dtype(), self.device());
        }
    }
#endif
    return matmul_batched_2d(self, vec.unsqueeze(-1), {}, {}).squeeze(-1);
}

// Wide multiply-add reductions for dot: independent accumulators hide FMA
// latency and lanes collapse once at the end; the scalar tail keeps any
// remainder.  Each carries its own target attribute so the TU keeps
// compiling without global ISA flags.  They are called from the x86-only
// branch of dot_kernel below, so the definitions stay behind the same guard.
#if defined(__x86_64__)
__attribute__((target("avx512f,fma")))
static float dot_f32_avx512(const float* a, const float* b, int64_t n) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps();
    __m512 s3 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    for (; i + 16 <= n; i += 16)
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    const __m512 s = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
    float total = _mm512_reduce_add_ps(s);
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}

__attribute__((target("avx2,fma")))
static float dot_f32_avx2(const float* a, const float* b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm256_castps256_ps128(s1));
    h = _mm_add_ps(h, _mm256_extractf128_ps(s1, 1));
    h = _mm_add_ps(h, _mm256_castps256_ps128(s2));
    h = _mm_add_ps(h, _mm256_extractf128_ps(s2, 1));
    h = _mm_add_ps(h, _mm256_castps256_ps128(s3));
    h = _mm_add_ps(h, _mm256_extractf128_ps(s3, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    float total = _mm_cvtss_f32(h);
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}

__attribute__((target("avx512f,fma")))
static double dot_f64_avx512(const double* a, const double* b, int64_t n) {
    __m512d s0 = _mm512_setzero_pd();
    __m512d s1 = _mm512_setzero_pd();
    __m512d s2 = _mm512_setzero_pd();
    __m512d s3 = _mm512_setzero_pd();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i),      _mm512_loadu_pd(b + i),      s0);
        s1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 8),  _mm512_loadu_pd(b + i + 8),  s1);
        s2 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 16), _mm512_loadu_pd(b + i + 16), s2);
        s3 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i + 24), _mm512_loadu_pd(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + i), _mm512_loadu_pd(b + i), s0);
    const __m512d s = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
    double total = _mm512_reduce_add_pd(s);
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}

__attribute__((target("avx2,fma")))
static double dot_f64_avx2(const double* a, const double* b, int64_t n) {
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i),      _mm256_loadu_pd(b + i),      s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4),  _mm256_loadu_pd(b + i + 4),  s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 8),  _mm256_loadu_pd(b + i + 8),  s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12), s3);
    }
    for (; i + 4 <= n; i += 4)
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    __m128d h = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
    h = _mm_add_pd(h, _mm256_castpd256_pd128(s1));
    h = _mm_add_pd(h, _mm256_extractf128_pd(s1, 1));
    h = _mm_add_pd(h, _mm256_castpd256_pd128(s2));
    h = _mm_add_pd(h, _mm256_extractf128_pd(s2, 1));
    h = _mm_add_pd(h, _mm256_castpd256_pd128(s3));
    h = _mm_add_pd(h, _mm256_extractf128_pd(s3, 1));
    h = _mm_add_sd(h, _mm_unpackhi_pd(h, h));
    double total = _mm_cvtsd_f64(h);
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}
#elif defined(__aarch64__)
static float dot_f32_neon(const float* __restrict__ a, const float* __restrict__ b, int64_t n) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float total = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}

static double dot_f64_neon(const double* __restrict__ a, const double* __restrict__ b, int64_t n) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + i),     vld1q_f64(b + i));
        s1 = vfmaq_f64(s1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        s2 = vfmaq_f64(s2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        s3 = vfmaq_f64(s3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    for (; i + 2 <= n; i += 2) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double total = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}
#endif  // __x86_64__ / __aarch64__

Tensor dot_kernel(const Tensor& self_in, const Tensor& other_in) {
    // The loops below walk dense memory; a strided view (a column, a
    // stepped slice) is read through its own layout first.
    const Tensor self = self_in.contiguous();
    const Tensor other = other_in.contiguous();
    if (self.dim() != 1 || other.dim() != 1) {
        TP_THROW(RuntimeError, "1D tensors expected, but got ", self.dim(), "D and ",
                 other.dim(), "D tensors");
    }
    if (self.size(0) != other.size(0)) {
        TP_THROW(RuntimeError, "inconsistent tensor size, expected tensor [", self.size(0),
                 "] and src [", other.size(0),
                 "] to have the same number of elements, but got ", self.size(0), " and ",
                 other.size(0), " elements respectively");
    }
    if (self.dtype() != other.dtype()) {
        TP_THROW(RuntimeError, "dot : expected both vectors to have same dtype, but found ",
                 scalarTypeName(self.dtype()), " and ", scalarTypeName(other.dtype()));
    }

    const int64_t n = self.numel();
    Tensor result = Tensor::empty({}, self.dtype(), self.device());
    // Per-thread partial sums combined serially: no lock on the workers, and
    // the fixed lane order keeps the reduction deterministic.
    const int nthreads = std::max(1, parallel::get_num_threads());
#if defined(__x86_64__)
    // Wide multiply-add reduction for the two contiguous float types; the
    // generic case below evaluates one element per loop iteration.
    const bool has_avx512 = vecunary::avx512_available();
    const bool has_vec = has_avx512 || vecunary::avx2_available();
    if (has_vec && self.is_contiguous() && other.is_contiguous()
        && (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        if (self.dtype() == DType::Float32) {
            const float* a = self.data_ptr<float>();
            const float* b = other.data_ptr<float>();
            float stack_buf[64];
            std::vector<float> heap_buf;
            float* partials = stack_buf;
            if (nthreads <= 64) {
                std::memset(stack_buf, 0, static_cast<size_t>(nthreads) * sizeof(float));
            } else {
                heap_buf.assign(static_cast<size_t>(nthreads), 0.0f);
                partials = heap_buf.data();
            }
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                partials[static_cast<size_t>(parallel::get_thread_num())]
                    += has_avx512
                           ? dot_f32_avx512(a + begin, b + begin, end - begin)
                           : dot_f32_avx2(a + begin, b + begin, end - begin);
            });
            float total = 0.0f;
            for (int t = 0; t < nthreads; ++t) total += partials[t];
            result.data_ptr<float>()[0] = total;
            return result;
        }
        const double* a = self.data_ptr<double>();
        const double* b = other.data_ptr<double>();
        double stack_buf[64];
        std::vector<double> heap_buf;
        double* partials = stack_buf;
        if (nthreads <= 64) {
            std::memset(stack_buf, 0, static_cast<size_t>(nthreads) * sizeof(double));
        } else {
            heap_buf.assign(static_cast<size_t>(nthreads), 0.0);
            partials = heap_buf.data();
        }
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            partials[static_cast<size_t>(parallel::get_thread_num())]
                += has_avx512
                       ? dot_f64_avx512(a + begin, b + begin, end - begin)
                       : dot_f64_avx2(a + begin, b + begin, end - begin);
        });
        double total = 0.0;
        for (int t = 0; t < nthreads; ++t) total += partials[t];
        result.data_ptr<double>()[0] = total;
        return result;
    }
#elif defined(__aarch64__)
    if (self.is_contiguous() && other.is_contiguous()
        && (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        if (self.dtype() == DType::Float32) {
            const float* a = self.data_ptr<float>();
            const float* b = other.data_ptr<float>();
            float stack_buf[64];
            std::vector<float> heap_buf;
            float* partials = stack_buf;
            if (nthreads <= 64) {
                std::memset(stack_buf, 0, static_cast<size_t>(nthreads) * sizeof(float));
            } else {
                heap_buf.assign(static_cast<size_t>(nthreads), 0.0f);
                partials = heap_buf.data();
            }
            parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                partials[static_cast<size_t>(parallel::get_thread_num())]
                    += dot_f32_neon(a + begin, b + begin, end - begin);
            });
            float total = 0.0f;
            for (int t = 0; t < nthreads; ++t) total += partials[t];
            result.data_ptr<float>()[0] = total;
            return result;
        }
        const double* a = self.data_ptr<double>();
        const double* b = other.data_ptr<double>();
        double stack_buf[64];
        std::vector<double> heap_buf;
        double* partials = stack_buf;
        if (nthreads <= 64) {
            std::memset(stack_buf, 0, static_cast<size_t>(nthreads) * sizeof(double));
        } else {
            heap_buf.assign(static_cast<size_t>(nthreads), 0.0);
            partials = heap_buf.data();
        }
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            partials[static_cast<size_t>(parallel::get_thread_num())]
                += dot_f64_neon(a + begin, b + begin, end - begin);
        });
        double total = 0.0;
        for (int t = 0; t < nthreads; ++t) total += partials[t];
        result.data_ptr<double>()[0] = total;
        return result;
    }
#endif
    const auto accumulate = [&](auto&& body) {
        using Acc = decltype(body(int64_t{0}));
        std::vector<Acc> partials(static_cast<size_t>(nthreads), Acc{});
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            Acc part{};
            for (int64_t i = begin; i < end; ++i) part += body(i);
            partials[static_cast<size_t>(parallel::get_thread_num())] += part;
        });
        Acc total{};
        for (const auto& part : partials) total += part;
        return total;
    };

#define DOT_CASE(ctype, name) \
    case DType::name: { \
        if constexpr (std::is_same_v<ctype, bool>) { \
            TP_THROW(NotImplementedError, "\"dot\" not implemented for 'Bool'"); \
        } else { \
            const ctype* a = self.data_ptr<ctype>(); \
            const ctype* b = other.data_ptr<ctype>(); \
            ctype out = static_cast<ctype>(accumulate([&](int64_t i) { \
                return matmul_to_accum(a[i]) * matmul_to_accum(b[i]); })); \
            result.data_ptr<ctype>()[0] = out; \
            return result; \
        } \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(DOT_CASE)
        case DType::ComplexHalf:
        case DType::ComplexFloat:
        case DType::ComplexDouble:
        case DType::BComplex32:
            // Complex dot does not conjugate (that is vdot).
            switch (self.dtype()) {
                case DType::ComplexHalf: {
                    using c = complex<Half>;
                    const c* a = self.data_ptr<c>();
                    const c* b = other.data_ptr<c>();
                    complex<float> out{};
                    for (int64_t i = 0; i < n; ++i)
                        out += matmul_to_accum(a[i]) * matmul_to_accum(b[i]);
                    result.data_ptr<c>()[0] = static_cast<c>(out);
                    return result;
                }
                case DType::ComplexFloat: {
                    using c = complex<float>;
                    const c* a = self.data_ptr<c>();
                    const c* b = other.data_ptr<c>();
                    c out{};
                    for (int64_t i = 0; i < n; ++i) out += a[i] * b[i];
                    result.data_ptr<c>()[0] = out;
                    return result;
                }
                case DType::ComplexDouble: {
                    using c = complex<double>;
                    const c* a = self.data_ptr<c>();
                    const c* b = other.data_ptr<c>();
                    c out{};
                    for (int64_t i = 0; i < n; ++i) out += a[i] * b[i];
                    result.data_ptr<c>()[0] = out;
                    return result;
                }
                default: {
                    using c = complex<BFloat16>;
                    const c* a = self.data_ptr<c>();
                    const c* b = other.data_ptr<c>();
                    complex<float> out{};
                    for (int64_t i = 0; i < n; ++i)
                        out += matmul_to_accum(a[i]) * matmul_to_accum(b[i]);
                    result.data_ptr<c>()[0] = static_cast<c>(out);
                    return result;
                }
            }
        default:
            TP_THROW(NotImplementedError, "\"dot\" not implemented for '",
                     scalarTypeName(self.dtype()), "'");
    }
#undef DOT_CASE
}

namespace {

// Rows of the flattened (rows, n) operand: every dimension but the last.
int64_t inner_rows(const Tensor& t) {
    int64_t rows = 1;
    for (int64_t d = 0; d + 1 < t.dim(); ++d) rows *= t.size(d);
    return rows;
}

}  // namespace

Tensor inner_kernel(const Tensor& self, const Tensor& other) {
    // promotion); otherwise this is tensordot over the last dimension.
    if (self.dim() == 0 || other.dim() == 0) {
        return self * other;
    }
    const int64_t n = self.size(-1);
    if (other.size(-1) != n) {
        TP_THROW(RuntimeError, "inner() the last dimension must match on both input tensors but got shapes ",
                 Size(static_cast<std::vector<int64_t>>(self.shape())).toString(), " and ",
                 Size(static_cast<std::vector<int64_t>>(other.shape())).toString());
    }
    if (self.dim() == 1 && other.dim() == 1) {
        return dot_kernel(self, other);
    }
    if (self.dim() == 2 && other.dim() == 2 &&
        self.dtype() == other.dtype() &&
        self.device() == other.device() &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
         self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16)) {
        Tensor result = Tensor::empty({self.size(0), other.size(0)},
                                      self.dtype(), self.device());
        mm_into_impl(self, transpose_last_two_view(other), result);
        return result;
    }

    // Contract the last dimension: flatten all leading dims to rows and run
    // one (batched) GEMM against the transposed partner, then restore shape.
    // Explicit row counts: a zero-width last dimension leaves -1 ambiguous.
    Tensor a = self.reshape({inner_rows(self), n});
    Tensor b = other.reshape({inner_rows(other), n});
    std::vector<int64_t> out_shape;
    for (size_t i = 0; i + 1 < self.shape().size(); ++i) out_shape.push_back(self.shape()[i]);
    for (size_t i = 0; i + 1 < other.shape().size(); ++i) out_shape.push_back(other.shape()[i]);
    Tensor product = matmul_kernel(a, transpose_last_two_view(b));
    return product.reshape(out_shape);
}

#if defined(__x86_64__)
// A column times a row writes the same row vector once per output row,
// scaled by one entry of the column.  For large outputs (>= 8 MiB, exceeding
// LLC), non-temporal streaming stores avoid Read-For-Ownership traffic and
// double effective write bandwidth.  Each row loop carries its own target
// attribute so the TU compiles cleanly without global ISA flags.
__attribute__((target("avx512f")))
static void outer_scale_row_f32_avx512(const float* src, float* dst, int64_t n,
                                       float s) {
    const __m512 v = _mm512_set1_ps(s);
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        _mm512_storeu_ps(dst + i,      _mm512_mul_ps(v, _mm512_loadu_ps(src + i)));
        _mm512_storeu_ps(dst + i + 16, _mm512_mul_ps(v, _mm512_loadu_ps(src + i + 16)));
        _mm512_storeu_ps(dst + i + 32, _mm512_mul_ps(v, _mm512_loadu_ps(src + i + 32)));
        _mm512_storeu_ps(dst + i + 48, _mm512_mul_ps(v, _mm512_loadu_ps(src + i + 48)));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(v, _mm512_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] = src[i] * s;
}

__attribute__((target("avx512f")))
static void outer_scale_row_f32_avx512_nt(const float* src, float* dst, int64_t n,
                                          float s) {
    const __m512 v = _mm512_set1_ps(s);
    int64_t i = 0;
    while (i < n && (reinterpret_cast<uintptr_t>(dst + i) & 63u) != 0) {
        dst[i] = src[i] * s;
        ++i;
    }
    if ((reinterpret_cast<uintptr_t>(dst + i) & 63u) == 0) {
        for (; i + 64 <= n; i += 64) {
            _mm512_stream_ps(dst + i,      _mm512_mul_ps(v, _mm512_loadu_ps(src + i)));
            _mm512_stream_ps(dst + i + 16, _mm512_mul_ps(v, _mm512_loadu_ps(src + i + 16)));
            _mm512_stream_ps(dst + i + 32, _mm512_mul_ps(v, _mm512_loadu_ps(src + i + 32)));
            _mm512_stream_ps(dst + i + 48, _mm512_mul_ps(v, _mm512_loadu_ps(src + i + 48)));
        }
        for (; i + 16 <= n; i += 16) {
            _mm512_stream_ps(dst + i, _mm512_mul_ps(v, _mm512_loadu_ps(src + i)));
        }
    }
    for (; i < n; ++i) dst[i] = src[i] * s;
}

__attribute__((target("avx512f")))
static void outer_scale_row_f64_avx512(const double* src, double* dst, int64_t n,
                                       double s) {
    const __m512d v = _mm512_set1_pd(s);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_pd(dst + i,      _mm512_mul_pd(v, _mm512_loadu_pd(src + i)));
        _mm512_storeu_pd(dst + i + 8,  _mm512_mul_pd(v, _mm512_loadu_pd(src + i + 8)));
        _mm512_storeu_pd(dst + i + 16, _mm512_mul_pd(v, _mm512_loadu_pd(src + i + 16)));
        _mm512_storeu_pd(dst + i + 24, _mm512_mul_pd(v, _mm512_loadu_pd(src + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_pd(dst + i, _mm512_mul_pd(v, _mm512_loadu_pd(src + i)));
    }
    for (; i < n; ++i) dst[i] = src[i] * s;
}

__attribute__((target("avx512f")))
static void outer_scale_row_f64_avx512_nt(const double* src, double* dst, int64_t n,
                                          double s) {
    const __m512d v = _mm512_set1_pd(s);
    int64_t i = 0;
    while (i < n && (reinterpret_cast<uintptr_t>(dst + i) & 63u) != 0) {
        dst[i] = src[i] * s;
        ++i;
    }
    if ((reinterpret_cast<uintptr_t>(dst + i) & 63u) == 0) {
        for (; i + 32 <= n; i += 32) {
            _mm512_stream_pd(dst + i,      _mm512_mul_pd(v, _mm512_loadu_pd(src + i)));
            _mm512_stream_pd(dst + i + 8,  _mm512_mul_pd(v, _mm512_loadu_pd(src + i + 8)));
            _mm512_stream_pd(dst + i + 16, _mm512_mul_pd(v, _mm512_loadu_pd(src + i + 16)));
            _mm512_stream_pd(dst + i + 24, _mm512_mul_pd(v, _mm512_loadu_pd(src + i + 24)));
        }
        for (; i + 8 <= n; i += 8) {
            _mm512_stream_pd(dst + i, _mm512_mul_pd(v, _mm512_loadu_pd(src + i)));
        }
    }
    for (; i < n; ++i) dst[i] = src[i] * s;
}

__attribute__((target("avx2")))
static void outer_scale_row_f32(const float* src, float* dst, int64_t n,
                                float s) {
    const __m256 v = _mm256_set1_ps(s);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, _mm256_loadu_ps(src + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_mul_ps(v, _mm256_loadu_ps(src + i + 8)));
        _mm256_storeu_ps(dst + i + 16, _mm256_mul_ps(v, _mm256_loadu_ps(src + i + 16)));
        _mm256_storeu_ps(dst + i + 24, _mm256_mul_ps(v, _mm256_loadu_ps(src + i + 24)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] = src[i] * s;
}

__attribute__((target("avx2")))
static void outer_scale_row_f32_nt(const float* src, float* dst, int64_t n,
                                   float s) {
    const __m256 v = _mm256_set1_ps(s);
    int64_t i = 0;
    // Align to a full 64-byte cache line and stream in 64-byte pairs so no
    // cache line is ever split between non-temporal and temporal stores across
    // parallel worker boundaries.
    while (i < n && (reinterpret_cast<uintptr_t>(dst + i) & 63u) != 0) {
        dst[i] = src[i] * s;
        ++i;
    }
    if ((reinterpret_cast<uintptr_t>(dst + i) & 63u) == 0) {
        for (; i + 32 <= n; i += 32) {
            _mm256_stream_ps(dst + i,      _mm256_mul_ps(v, _mm256_loadu_ps(src + i)));
            _mm256_stream_ps(dst + i + 8,  _mm256_mul_ps(v, _mm256_loadu_ps(src + i + 8)));
            _mm256_stream_ps(dst + i + 16, _mm256_mul_ps(v, _mm256_loadu_ps(src + i + 16)));
            _mm256_stream_ps(dst + i + 24, _mm256_mul_ps(v, _mm256_loadu_ps(src + i + 24)));
        }
        for (; i + 16 <= n; i += 16) {
            _mm256_stream_ps(dst + i,     _mm256_mul_ps(v, _mm256_loadu_ps(src + i)));
            _mm256_stream_ps(dst + i + 8, _mm256_mul_ps(v, _mm256_loadu_ps(src + i + 8)));
        }
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] = src[i] * s;
}

__attribute__((target("avx2")))
static void outer_scale_row_f64(const double* src, double* dst, int64_t n,
                                double s) {
    const __m256d v = _mm256_set1_pd(s);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_pd(dst + i, _mm256_mul_pd(v, _mm256_loadu_pd(src + i)));
        _mm256_storeu_pd(dst + i + 4, _mm256_mul_pd(v, _mm256_loadu_pd(src + i + 4)));
        _mm256_storeu_pd(dst + i + 8, _mm256_mul_pd(v, _mm256_loadu_pd(src + i + 8)));
        _mm256_storeu_pd(dst + i + 12, _mm256_mul_pd(v, _mm256_loadu_pd(src + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_mul_pd(v, _mm256_loadu_pd(src + i)));
    }
    for (; i < n; ++i) dst[i] = src[i] * s;
}

__attribute__((target("avx2")))
static void outer_scale_row_f64_nt(const double* src, double* dst, int64_t n,
                                   double s) {
    const __m256d v = _mm256_set1_pd(s);
    int64_t i = 0;
    // Align to a full 64-byte cache line and stream in 64-byte pairs.
    while (i < n && (reinterpret_cast<uintptr_t>(dst + i) & 63u) != 0) {
        dst[i] = src[i] * s;
        ++i;
    }
    if ((reinterpret_cast<uintptr_t>(dst + i) & 63u) == 0) {
        for (; i + 16 <= n; i += 16) {
            _mm256_stream_pd(dst + i,      _mm256_mul_pd(v, _mm256_loadu_pd(src + i)));
            _mm256_stream_pd(dst + i + 4,  _mm256_mul_pd(v, _mm256_loadu_pd(src + i + 4)));
            _mm256_stream_pd(dst + i + 8,  _mm256_mul_pd(v, _mm256_loadu_pd(src + i + 8)));
            _mm256_stream_pd(dst + i + 12, _mm256_mul_pd(v, _mm256_loadu_pd(src + i + 12)));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_stream_pd(dst + i,     _mm256_mul_pd(v, _mm256_loadu_pd(src + i)));
            _mm256_stream_pd(dst + i + 4, _mm256_mul_pd(v, _mm256_loadu_pd(src + i + 4)));
        }
    }
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_mul_pd(v, _mm256_loadu_pd(src + i)));
    }
    for (; i < n; ++i) dst[i] = src[i] * s;
}

template <typename T, void (*ScaleRow)(const T*, T*, int64_t, T), bool UseSFence>
static void outer_x86_run(const T* col, const T* row, T* out, int64_t rows,
                          int64_t cols) {
    parallel_for(0, rows * cols, 4096, [&](int64_t begin, int64_t end) {
        int64_t r = begin / cols;
        int64_t pos = begin;
        int64_t col_at = begin - r * cols;
        while (pos < end) {
            const int64_t take = std::min(end - pos, cols - col_at);
            ScaleRow(row + col_at, out + pos, take, col[r]);
            pos += take;
            col_at += take;
            if (col_at == cols) {
                col_at = 0;
                ++r;
            }
        }
        if constexpr (UseSFence) {
            _mm_sfence();
        }
    });
}
#endif

Tensor outer_kernel(const Tensor& self, const Tensor& vec2) {
    if (self.dim() != 1 || vec2.dim() != 1) {
        TP_THROW(RuntimeError, "1D tensors expected, but got ", self.dim(), "D and ",
                 vec2.dim(), "D tensors");
    }
#if defined(__x86_64__)
    const int64_t rows = self.numel();
    const int64_t cols = vec2.numel();
    if (self.dtype() == vec2.dtype() && self.is_contiguous() &&
        vec2.is_contiguous() && (rows == 0 || cols <= INT64_MAX / rows)) {
        const bool has_avx512 = la_has_avx512f();
        const bool has_avx2 = has_avx512 || la_has_avx2();
        if (has_avx2 && self.dtype() == DType::Float32) {
            Tensor out = Tensor::empty({rows, cols}, DType::Float32, self.device());
            if (rows > 0 && cols > 0) {
                const bool use_nt =
                    static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * sizeof(float) >= (8ull << 20);
                if (has_avx512) {
                    if (use_nt) outer_x86_run<float, outer_scale_row_f32_avx512_nt, true>(
                        self.data_ptr<float>(), vec2.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
                    else outer_x86_run<float, outer_scale_row_f32_avx512, false>(
                        self.data_ptr<float>(), vec2.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
                } else {
                    if (use_nt) outer_x86_run<float, outer_scale_row_f32_nt, true>(
                        self.data_ptr<float>(), vec2.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
                    else outer_x86_run<float, outer_scale_row_f32, false>(
                        self.data_ptr<float>(), vec2.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
                }
            }
            return out;
        }
        if (has_avx2 && self.dtype() == DType::Float64) {
            Tensor out = Tensor::empty({rows, cols}, DType::Float64, self.device());
            if (rows > 0 && cols > 0) {
                const bool use_nt =
                    static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * sizeof(double) >= (8ull << 20);
                if (has_avx512) {
                    if (use_nt) outer_x86_run<double, outer_scale_row_f64_avx512_nt, true>(
                        self.data_ptr<double>(), vec2.data_ptr<double>(), out.data_ptr<double>(), rows, cols);
                    else outer_x86_run<double, outer_scale_row_f64_avx512, false>(
                        self.data_ptr<double>(), vec2.data_ptr<double>(), out.data_ptr<double>(), rows, cols);
                } else {
                    if (use_nt) outer_x86_run<double, outer_scale_row_f64_nt, true>(
                        self.data_ptr<double>(), vec2.data_ptr<double>(), out.data_ptr<double>(), rows, cols);
                    else outer_x86_run<double, outer_scale_row_f64, false>(
                        self.data_ptr<double>(), vec2.data_ptr<double>(), out.data_ptr<double>(), rows, cols);
                }
            }
            return out;
        }
    }
#elif defined(__aarch64__)
    const int64_t rows = self.numel();
    const int64_t cols = vec2.numel();
    if (self.dtype() == vec2.dtype() && self.is_contiguous() &&
        vec2.is_contiguous() && (rows == 0 || cols <= INT64_MAX / rows)) {
        if (self.dtype() == DType::Float32) {
            Storage out_st(static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(float),
                           getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
            Tensor out(make_intrusive<TensorImpl>(
                std::move(out_st), std::vector<int64_t>{rows, cols}, DType::Float32));
            if (rows > 0 && cols > 0) {
                const float* __restrict__ a = self.data_ptr<float>();
                const float* __restrict__ b = vec2.data_ptr<float>();
                float* __restrict__ o = out.data_ptr<float>();
                const bool use_nt =
                    (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * sizeof(float) >= (8ull << 20)) &&
                    cols >= 16;
                const int64_t row_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(cols, 1));
                parallel_for(0, rows, row_grain, [&](int64_t r0, int64_t r1) {
                    if (use_nt) {
                        for (int64_t r = r0; r < r1; ++r) {
                            const float ar = a[r];
                            const float32x4_t av = vdupq_n_f32(ar);
                            float* dst = o + r * cols;
                            int64_t c = 0;
                            // Align to a 64-byte cache line and emit full 64-byte
                            // stnp pairs (128B/iter unrolled) so boundary lines shared
                            // with adjacent workers only ever see coherent normal stores.
                            while (c < cols && (reinterpret_cast<uintptr_t>(dst + c) & 63u) != 0) {
                                dst[c] = ar * b[c];
                                ++c;
                            }
                            if ((reinterpret_cast<uintptr_t>(dst + c) & 63u) == 0) {
                                for (; c + 32 <= cols; c += 32) {
                                    const float32x4_t r0v = vmulq_f32(av, vld1q_f32(b + c));
                                    const float32x4_t r1v = vmulq_f32(av, vld1q_f32(b + c + 4));
                                    const float32x4_t r2v = vmulq_f32(av, vld1q_f32(b + c + 8));
                                    const float32x4_t r3v = vmulq_f32(av, vld1q_f32(b + c + 12));
                                    const float32x4_t r4v = vmulq_f32(av, vld1q_f32(b + c + 16));
                                    const float32x4_t r5v = vmulq_f32(av, vld1q_f32(b + c + 20));
                                    const float32x4_t r6v = vmulq_f32(av, vld1q_f32(b + c + 24));
                                    const float32x4_t r7v = vmulq_f32(av, vld1q_f32(b + c + 28));
                                    asm volatile(
                                        "stnp %q0, %q1, [%8]\n\t"
                                        "stnp %q2, %q3, [%8, #32]\n\t"
                                        "stnp %q4, %q5, [%8, #64]\n\t"
                                        "stnp %q6, %q7, [%8, #96]\n\t"
                                        :
                                        : "w"(r0v), "w"(r1v), "w"(r2v), "w"(r3v),
                                          "w"(r4v), "w"(r5v), "w"(r6v), "w"(r7v),
                                          "r"(dst + c)
                                        : "memory");
                                }
                                for (; c + 16 <= cols; c += 16) {
                                    const float32x4_t r0v = vmulq_f32(av, vld1q_f32(b + c));
                                    const float32x4_t r1v = vmulq_f32(av, vld1q_f32(b + c + 4));
                                    const float32x4_t r2v = vmulq_f32(av, vld1q_f32(b + c + 8));
                                    const float32x4_t r3v = vmulq_f32(av, vld1q_f32(b + c + 12));
                                    asm volatile(
                                        "stnp %q0, %q1, [%4]\n\t"
                                        "stnp %q2, %q3, [%4, #32]\n\t"
                                        :
                                        : "w"(r0v), "w"(r1v), "w"(r2v), "w"(r3v), "r"(dst + c)
                                        : "memory");
                                }
                            }
                            for (; c + 4 <= cols; c += 4) {
                                vst1q_f32(dst + c, vmulq_f32(av, vld1q_f32(b + c)));
                            }
                            for (; c < cols; ++c) dst[c] = ar * b[c];
                        }
                        asm volatile("dmb ishst" ::: "memory");
                    } else {
                        for (int64_t r = r0; r < r1; ++r) {
                            const float ar = a[r];
                            const float32x4_t av = vdupq_n_f32(ar);
                            float* dst = o + r * cols;
                            int64_t c = 0;
                            for (; c + 16 <= cols; c += 16) {
                                vst1q_f32(dst + c,      vmulq_f32(av, vld1q_f32(b + c)));
                                vst1q_f32(dst + c + 4,  vmulq_f32(av, vld1q_f32(b + c + 4)));
                                vst1q_f32(dst + c + 8,  vmulq_f32(av, vld1q_f32(b + c + 8)));
                                vst1q_f32(dst + c + 12, vmulq_f32(av, vld1q_f32(b + c + 12)));
                            }
                            for (; c + 4 <= cols; c += 4) {
                                vst1q_f32(dst + c, vmulq_f32(av, vld1q_f32(b + c)));
                            }
                            for (; c < cols; ++c) dst[c] = ar * b[c];
                        }
                    }
                });
            }
            return out;
        }
        if (self.dtype() == DType::Float64) {
            Tensor out = Tensor::empty({rows, cols}, DType::Float64, self.device());
            if (rows > 0 && cols > 0) {
                const double* __restrict__ a = self.data_ptr<double>();
                const double* __restrict__ b = vec2.data_ptr<double>();
                double* __restrict__ o = out.data_ptr<double>();
                const bool use_nt =
                    (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * sizeof(double) >= (8ull << 20)) &&
                    cols >= 8;
                const int64_t row_grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(cols, 1));
                parallel_for(0, rows, row_grain, [&](int64_t r0, int64_t r1) {
                    if (use_nt) {
                        for (int64_t r = r0; r < r1; ++r) {
                            const double ar = a[r];
                            const float64x2_t av = vdupq_n_f64(ar);
                            double* dst = o + r * cols;
                            int64_t c = 0;
                            while (c < cols && (reinterpret_cast<uintptr_t>(dst + c) & 63u) != 0) {
                                dst[c] = ar * b[c];
                                ++c;
                            }
                            if ((reinterpret_cast<uintptr_t>(dst + c) & 63u) == 0) {
                                for (; c + 8 <= cols; c += 8) {
                                    const float64x2_t r0v = vmulq_f64(av, vld1q_f64(b + c));
                                    const float64x2_t r1v = vmulq_f64(av, vld1q_f64(b + c + 2));
                                    const float64x2_t r2v = vmulq_f64(av, vld1q_f64(b + c + 4));
                                    const float64x2_t r3v = vmulq_f64(av, vld1q_f64(b + c + 6));
                                    asm volatile(
                                        "stnp %q0, %q1, [%4]\n\t"
                                        "stnp %q2, %q3, [%4, #32]\n\t"
                                        :
                                        : "w"(r0v), "w"(r1v), "w"(r2v), "w"(r3v), "r"(dst + c)
                                        : "memory");
                                }
                            }
                            for (; c + 2 <= cols; c += 2) {
                                vst1q_f64(dst + c, vmulq_f64(av, vld1q_f64(b + c)));
                            }
                            for (; c < cols; ++c) dst[c] = ar * b[c];
                        }
                        asm volatile("dmb ishst" ::: "memory");
                    } else {
                        for (int64_t r = r0; r < r1; ++r) {
                            const double ar = a[r];
                            const float64x2_t av = vdupq_n_f64(ar);
                            double* dst = o + r * cols;
                            int64_t c = 0;
                            for (; c + 8 <= cols; c += 8) {
                                vst1q_f64(dst + c,     vmulq_f64(av, vld1q_f64(b + c)));
                                vst1q_f64(dst + c + 2, vmulq_f64(av, vld1q_f64(b + c + 2)));
                                vst1q_f64(dst + c + 4, vmulq_f64(av, vld1q_f64(b + c + 4)));
                                vst1q_f64(dst + c + 6, vmulq_f64(av, vld1q_f64(b + c + 6)));
                            }
                            for (; c + 2 <= cols; c += 2) {
                                vst1q_f64(dst + c, vmulq_f64(av, vld1q_f64(b + c)));
                            }
                            for (; c < cols; ++c) dst[c] = ar * b[c];
                        }
                    }
                });
            }
            return out;
        }
    }
#endif
    // One entry of the product is one pair of readings, so the two vectors need
    // no shared element type; the broadcast product below decides the type its
    // entries are answered in.
    return self.unsqueeze(1).mul(vec2.unsqueeze(0));
}

// inner(A, B) == A2 @ B2^T over the flattened (rows, n) operands; a scalar
// operand scales the other instead.  Each gradient comes back in its
// operand's shape, a scalar operand's being the full contraction of
// grad_output with the other operand.
Tensor inner_backward_self_kernel(const Tensor& grad_output, const Tensor& self, const Tensor& other) {
    const std::vector<int64_t> shape = static_cast<std::vector<int64_t>>(self.shape());
    if (self.dim() == 0) return (grad_output * other).sum().reshape(shape);
    if (other.dim() == 0) return grad_output * other;
    const int64_t rows_a = inner_rows(self);
    const int64_t rows_b = inner_rows(other);
    // dA2 = grad2 @ B2.
    Tensor grad2 = grad_output.reshape({rows_a, rows_b});
    return matmul_kernel(grad2, other.reshape({rows_b, other.size(-1)})).reshape(shape);
}

Tensor inner_backward_other_kernel(const Tensor& grad_output, const Tensor& self, const Tensor& other) {
    const std::vector<int64_t> shape = static_cast<std::vector<int64_t>>(other.shape());
    if (other.dim() == 0) return (grad_output * self).sum().reshape(shape);
    if (self.dim() == 0) return grad_output * self;
    const int64_t rows_a = inner_rows(self);
    const int64_t rows_b = inner_rows(other);
    // dB2 = grad2^T @ A2.
    Tensor grad2 = grad_output.reshape({rows_a, rows_b});
    return matmul_kernel(transpose_last_two_view(grad2), self.reshape({rows_a, self.size(-1)})).reshape(shape);
}

TENSORPLAY_LIBRARY_IMPL(CPU, LinearAlgebraKernels) {
    m.impl("mm", mm_kernel);
    m.impl("matmul", matmul_kernel);
    m.impl("matmul.out", matmul_out_kernel);
    m.impl("matmul_backward_self", matmul_backward_self_kernel);
    m.impl("matmul_backward_other", matmul_backward_other_kernel);
    m.impl("addmm", addmm_kernel);
    m.impl("linear", linear_kernel);
    m.impl("bmm", bmm_kernel);
    m.impl("baddbmm", baddbmm_kernel);
    m.impl("mv", mv_kernel);
    m.impl("dot", dot_kernel);
    m.impl("inner", inner_kernel);
    m.impl("inner_backward_self", inner_backward_self_kernel);
    m.impl("inner_backward_other", inner_backward_other_kernel);
    m.impl("outer", outer_kernel);
}

// F.linear under Composite (einsum/gradient precedent): expressed through
// dispatcher primitives so autograd records inner nodes on every backend,
// while python callers drop a per-call addmm+t+add python-composite tax.
// faster" route).  Everything composes into one seeded-GEMM addmm on the
// flattened 2-D view, so the dispatcher records a single LinearBackward node
// instead of the composite's matmul/add/t chain.  weight.t() is a raw
// as_strided view -- no dispatch, no clone; its transposed layout is consumed
// natively by both the BLAS and the oneDNN routes of addmm_kernel.
Tensor linear_kernel(const Tensor& input, const Tensor& weight,
                     const std::optional<Tensor>& bias_opt) {
    const int64_t input_dim = input.dim();
    if (input_dim == 0 || weight.dim() == 0) {
        TP_THROW(RuntimeError,
                 "both arguments to linear need to be at least 1D, but they are ",
                 input_dim, "D and ", weight.dim(), "D");
    }
    if (weight.dim() != 2) {
        TP_THROW(RuntimeError, "linear(): weight must be 2D (out_features, in_features), got ",
                 weight.dim(), "D");
    }

#if defined(USE_MKL) || defined(USE_BLAS)
    // Direct BLAS fast path for contiguous Float32/Float64 linear (2D+):
    // skips flipped as_strided weight/input/output views, avoids pre-GEMM
    // broadcast seed copies, and routes ARM64 directly to OpenBLAS + NEON
    // bias add instead of oneDNN addmm.
    const bool has_bias = bias_opt.has_value() && bias_opt->defined();
    const int64_t out_features = weight.size(0);
    const int64_t in_features = weight.size(1);
    const bool bias_fast_ok = !has_bias ||
        (bias_opt->dtype() == input.dtype() && bias_opt->dim() == 1 &&
         bias_opt->size(0) == out_features && bias_opt->is_contiguous() &&
         !bias_opt->unsafeGetTensorImpl()->storage().is_negated());
    if (input_dim >= 2 &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64) &&
        weight.dtype() == input.dtype() && input.size(-1) == in_features &&
        input.is_contiguous() && weight.is_contiguous() &&
        !input.unsafeGetTensorImpl()->storage().is_negated() &&
        !weight.unsafeGetTensorImpl()->storage().is_negated() &&
        bias_fast_ok && in_features > 0 && out_features > 0) {
        const int64_t M_total = input.numel() / in_features;
#ifdef USE_MKL
        const bool dims_ok = M_total > 0;
#else
        const bool dims_ok = M_total > 0 && M_total <= INT32_MAX &&
                             out_features <= INT32_MAX && in_features <= INT32_MAX;
#endif
        if (dims_ok) {
            std::vector<int64_t> out_sizes(static_cast<size_t>(input_dim));
            for (int64_t d = 0; d < input_dim - 1; ++d) out_sizes[static_cast<size_t>(d)] = input.size(d);
            out_sizes[static_cast<size_t>(input_dim - 1)] = out_features;
            Tensor out;
            const size_t esz = elementSize(input.dtype());
            if (input.device().type() == DeviceType::CPU &&
                static_cast<size_t>(M_total) <=
                    (std::numeric_limits<size_t>::max() / esz) / static_cast<size_t>(out_features)) {
                const size_t nbytes = static_cast<size_t>(M_total) *
                                      static_cast<size_t>(out_features) * esz;
                Storage out_storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
                out = Tensor(make_intrusive<TensorImpl>(
                    std::move(out_storage), std::move(out_sizes), input.dtype()));
            } else {
                out = Tensor::empty(out_sizes, input.dtype(), input.device());
            }
            if (input.dtype() == DType::Float32) {
                float* C = out.data_ptr<float>();
                bool gemm_done = false;
#if defined(USE_ONEDNN) && !defined(USE_MKL)
                if (M_total > 1 && out_features > 1 &&
                    static_cast<double>(M_total) * static_cast<double>(out_features) *
                        static_cast<double>(in_features) >= 524288.0) {
                    Tensor in_2d = (input_dim == 2)
                        ? input
                        : input.as_strided({M_total, in_features}, {in_features, 1});
                    Tensor wt = weight.as_strided({in_features, out_features}, {1, in_features});
                    Tensor out_2d = (input_dim == 2)
                        ? out
                        : out.as_strided({M_total, out_features}, {out_features, 1});
                    const FloatRoute route = choose_float_route(
                        in_2d, wt, out_2d,
                        {M_total, out_features, in_features, in_features, 1,
                         out_features, get_num_threads()});
                    if (route == FloatRoute::kBlocked) {
                        gemm_done = mm_onednn(in_2d, wt, out_2d);
                    }
                }
#endif
                if (!gemm_done) {
#ifdef USE_MKL
                    const int64_t nthreads = parallel::get_num_threads();
                    const double macs = static_cast<double>(M_total) *
                                        static_cast<double>(out_features) *
                                        static_cast<double>(in_features);
                    if (nthreads >= 2 && !parallel::in_parallel_region() &&
                        M_total >= 32 * nthreads && out_features >= 64 && in_features >= 64 &&
                        macs >= 2000000.0 && macs <= 20000000.0) {
                        struct LinearRowSplitCtx {
                            const float* A;
                            const float* B;
                            float* C;
                            int64_t M, N, K, chunks;
                        };
                        const LinearRowSplitCtx ctx{
                            input.data_ptr<float>(), weight.data_ptr<float>(), C,
                            M_total, out_features, in_features, nthreads};
                        parallel::parallel_for(0, nthreads, 1, [&ctx](int64_t c0, int64_t c1) {
                            MklLocalOneThreadGuard guard;
                            const int64_t m0 = (ctx.M * c0) / ctx.chunks;
                            const int64_t m1 = (ctx.M * c1) / ctx.chunks;
                            if (m0 >= m1) return;
                            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                        m1 - m0, ctx.N, ctx.K, 1.0f,
                                        ctx.A + m0 * ctx.K, ctx.K,
                                        ctx.B, ctx.K, 0.0f,
                                        ctx.C + m0 * ctx.N, ctx.N);
                        });
                    } else {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    M_total, out_features, in_features, 1.0f,
                                    input.data_ptr<float>(), in_features,
                                    weight.data_ptr<float>(), in_features, 0.0f,
                                    C, out_features);
                    }
#else
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                static_cast<int>(M_total), static_cast<int>(out_features),
                                static_cast<int>(in_features), 1.0f,
                                input.data_ptr<float>(), static_cast<int>(in_features),
                                weight.data_ptr<float>(), static_cast<int>(in_features), 0.0f,
                                C, static_cast<int>(out_features));
#endif
                }
                if (has_bias) {
                    epilogue_add_row_f32(C, bias_opt->data_ptr<float>(), M_total, out_features, 1.0f);
                }
            } else {
                double* C = out.data_ptr<double>();
#ifdef USE_MKL
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            M_total, out_features, in_features, 1.0,
                            input.data_ptr<double>(), in_features,
                            weight.data_ptr<double>(), in_features, 0.0,
                            C, out_features);
#else
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(M_total), static_cast<int>(out_features),
                            static_cast<int>(in_features), 1.0,
                            input.data_ptr<double>(), static_cast<int>(in_features),
                            weight.data_ptr<double>(), static_cast<int>(in_features), 0.0,
                            C, static_cast<int>(out_features));
#endif
                if (has_bias) {
                    epilogue_add_row_f64(C, bias_opt->data_ptr<double>(), M_total, out_features, 1.0);
                }
            }
            return out;
        }
    }
#endif

    auto flipped_weight_view = [&] {
        std::vector<int64_t> sizes =
            static_cast<std::vector<int64_t>>(weight.shape());
        std::vector<int64_t> strides = weight.strides();
        std::swap(sizes[sizes.size() - 2], sizes[sizes.size() - 1]);
        std::swap(strides[strides.size() - 2], strides[strides.size() - 1]);
        return weight.as_strided(sizes, strides);
    };
    Tensor wt = flipped_weight_view();

    if (input_dim == 1) {
        Tensor row = input.as_strided({1, input.size(0)},
                                      {input.size(0), input.stride(0)});
        Tensor out = (bias_opt.has_value() && bias_opt->defined())
            ? addmm_kernel(*bias_opt, row, wt, Scalar(1), Scalar(1))
            : mm_kernel(row, wt);
        return out.as_strided({wt.size(1)}, {1});
    }

    Tensor in_flat = input;
    if (input_dim > 2) {
        in_flat = input.is_contiguous() ? input : input.contiguous();
        in_flat = in_flat.as_strided({in_flat.numel() / weight.size(1),
                                      weight.size(1)},
                                     {weight.size(1), 1});
    } else if (!input.is_contiguous()) {
        in_flat = input.contiguous();
    }

    Tensor out = (bias_opt.has_value() && bias_opt->defined())
        ? addmm_kernel(*bias_opt, in_flat, wt, Scalar(1), Scalar(1))
        : mm_kernel(in_flat, wt);

    if (input_dim == 2) return out;
    auto result_sizes =
        static_cast<std::vector<int64_t>>(input.shape());
    result_sizes[result_sizes.size() - 1] = weight.size(0);
    std::vector<int64_t> result_strides(result_sizes.size(), 1);
    for (int64_t d = static_cast<int64_t>(result_sizes.size()) - 2; d >= 0; --d)
        result_strides[d] = result_strides[d + 1] * result_sizes[d + 1];
    return out.as_strided(result_sizes, result_strides);
}

Tensor linear_composite(const Tensor& input, const Tensor& weight,
                        const std::optional<Tensor>& bias_opt) {
    if (input.dim() == 0 || weight.dim() == 0) {
        TP_THROW(RuntimeError,
                 "both arguments to linear need to be at least 1D, but they are ",
                 input.dim(), "D and ", weight.dim(), "D");
    }
    if (weight.dim() != 2) {
        TP_THROW(RuntimeError, "linear(): weight must be 2D (out_features, in_features), got ",
                 weight.dim(), "D");
    }
    Tensor out = tpx::ops::matmul(input, tpx::ops::transpose(weight, 0, 1));
    if (bias_opt.has_value() && bias_opt->defined())
        out = tpx::ops::add(out, *bias_opt, Scalar(1));
    return out;
}

TENSORPLAY_LIBRARY_IMPL(Composite, LinearAlgebraComposite) {
    m.impl("linear", linear_composite);
}

} // namespace cpu
} // namespace tensorplay
