// runtime-resolved ILP64 LAPACK (see cpu/Lapack.h).  All matrices follow the
// Fortran (batched column-major) layout that LAPACK expects, produced with
// cloneBatchedColumnMajor.

#include "Tensor.h"
#include "Complex.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "Parallel.h"
#include "Utils.h"
#include "DTypeNames.h"
#include "cpu/Lapack.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#ifdef USE_MKL
#include <mkl.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

namespace ops = tensorplay::tpx::ops;

namespace {

// ---------------------------------------------------------------- helpers --

template <class Kernel>
decltype(auto) run_real(DType dt, Kernel&& k) {
    switch (dt) {
        case DType::Float32:
            return k(static_cast<float*>(nullptr));
        case DType::Float64:
            return k(static_cast<double*>(nullptr));
        default:
            TP_THROW(NotImplementedError,
                     "unsupported dtype ", scalarTypeName(dt),
                     " for linalg on CPU (only float32/float64 are implemented)");
    }
}

template <typename T>
struct LinalgScalarTraits {
    using value_type = T;
    static constexpr bool is_complex = false;
};

template <typename T>
struct LinalgScalarTraits<complex<T>> {
    using value_type = T;
    static constexpr bool is_complex = true;
};

template <typename T>
auto linalg_abs(const T& value) {
    if constexpr (LinalgScalarTraits<T>::is_complex) {
        return std::abs(value);
    } else {
        return std::abs(value);
    }
}

template <class Kernel>
decltype(auto) run_linalg(DType dt, Kernel&& k) {
    switch (dt) {
        case DType::Float32:
            return k(static_cast<float*>(nullptr));
        case DType::Float64:
            return k(static_cast<double*>(nullptr));
        case DType::ComplexFloat:
            return k(static_cast<complex<float>*>(nullptr));
        case DType::ComplexDouble:
            return k(static_cast<complex<double>*>(nullptr));
        default:
            TP_THROW(NotImplementedError,
                     "unsupported dtype ", scalarTypeName(dt),
                     " for linalg on CPU");
    }
}

// Complex-only dispatch: kernels that wrap complex eigensolver routines
// routines carry no real-typed instantiation, so every switch arm must map
// onto a native complex element type for the template to type-check.
template <class Kernel>
decltype(auto) run_linalg_complex(DType dt, Kernel&& k) {
    switch (dt) {
        case DType::ComplexFloat:
            return k(static_cast<complex<float>*>(nullptr));
        case DType::ComplexDouble:
            return k(static_cast<complex<double>*>(nullptr));
        default:
            TP_THROW(NotImplementedError,
                     "unsupported dtype ", scalarTypeName(dt),
                     " for complex linalg on CPU");
    }
}

void write_linalg_output(const char* op, const Tensor& value, Tensor& out) {
    if (!out.defined()) {
        out = value;
        return;
    }
    if (out.dtype() != value.dtype()) {
        TP_THROW(TypeError, op, ": output dtype must match result dtype");
    }
    if (out.device() != value.device()) {
        TP_THROW(DeviceMismatchError,
                 op, ": output device must match input device");
    }
    out.resize_(static_cast<std::vector<int64_t>>(value.shape()));
    out.copy_(value);
}

template <typename T>
int64_t lapack_getrf(int64_t m, int64_t n, T* a, int64_t lda, int64_t* ipiv) {
    if constexpr (std::is_same_v<T, float>) {
        return lapack_sgetrf(m, n, a, lda, ipiv);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dgetrf(m, n, a, lda, ipiv);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cgetrf(m, n, a, lda, ipiv);
    } else {
        return lapack_zgetrf(m, n, a, lda, ipiv);
    }
}

template <typename T>
int64_t lapack_getrs(char trans, int64_t n, int64_t nrhs, const T* a,
                     int64_t lda, const int64_t* ipiv, T* b, int64_t ldb) {
    if constexpr (std::is_same_v<T, float>) {
        return lapack_sgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb);
    } else {
        return lapack_zgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb);
    }
}

template <typename T>
int64_t lapack_potrf(char uplo, int64_t n, T* a, int64_t lda) {
    if constexpr (std::is_same_v<T, float>) {
        return lapack_spotrf(uplo, n, a, lda);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dpotrf(uplo, n, a, lda);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cpotrf(uplo, n, a, lda);
    } else {
        return lapack_zpotrf(uplo, n, a, lda);
    }
}

template <typename T>
int64_t lapack_trtrs(char side, char uplo, char transa, char diag, int64_t n,
                     int64_t nrhs, const T* a, int64_t lda, T* b, int64_t ldb) {
    const int64_t order = 102;
    const int64_t side_code = side == 'L' ? 141 : 142;
    const int64_t uplo_code = uplo == 'U' ? 121 : 122;
    const int64_t trans_code = transa == 'N' ? 111 : (transa == 'T' ? 112 : 113);
    const int64_t diag_code = diag == 'U' ? 132 : 131;
    if constexpr (std::is_same_v<T, float>) {
        lapack_strsm(order, side_code, uplo_code, trans_code, diag_code, n, nrhs,
                     1.0f, a, lda, b, ldb);
        return 0;
    } else if constexpr (std::is_same_v<T, double>) {
        lapack_dtrsm(order, side_code, uplo_code, trans_code, diag_code, n, nrhs,
                     1.0, a, lda, b, ldb);
        return 0;
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        const complex<float> alpha(1.0f, 0.0f);
        lapack_ctrsm(order, side_code, uplo_code, trans_code, diag_code, n, nrhs,
                     &alpha, a, lda, b, ldb);
        return 0;
    } else {
        const complex<double> alpha(1.0, 0.0);
        lapack_ztrsm(order, side_code, uplo_code, trans_code, diag_code, n, nrhs,
                     &alpha, a, lda, b, ldb);
        return 0;
    }
}

template <typename T>
int64_t lapack_geqrf(int64_t m, int64_t n, T* a, int64_t lda, T* tau,
                     T* work, int64_t lwork) {
    if constexpr (std::is_same_v<T, float>) {
        return lapack_sgeqrf(m, n, a, lda, tau, work, lwork);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dgeqrf(m, n, a, lda, tau, work, lwork);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cgeqrf(m, n, a, lda, tau, work, lwork);
    } else {
        return lapack_zgeqrf(m, n, a, lda, tau, work, lwork);
    }
}

template <typename T>
int64_t lapack_orgqr(int64_t m, int64_t n, int64_t k, T* a, int64_t lda,
                     const T* tau, T* work, int64_t lwork) {
    if constexpr (std::is_same_v<T, float>) {
        return lapack_sorgqr(m, n, k, a, lda, tau, work, lwork);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dorgqr(m, n, k, a, lda, tau, work, lwork);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cungqr(m, n, k, a, lda, tau, work, lwork);
    } else {
        return lapack_zungqr(m, n, k, a, lda, tau, work, lwork);
    }
}

template <typename T>
int64_t lapack_gels(char trans, int64_t m, int64_t n, int64_t nrhs, T* a,
                    int64_t lda, T* b, int64_t ldb, T* work, int64_t lwork) {
    if constexpr (std::is_same_v<T, float>) {
        return lapack_sgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork);
    } else {
        return lapack_zgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork);
    }
}

enum class LstsqDriver { Gels, Gelsy, Gelsd, Gelss };

template <typename T>
int64_t lapack_gelsy(int64_t m, int64_t n, int64_t nrhs, T* a, int64_t lda,
                     T* b, int64_t ldb, int64_t* jpvt,
                     typename LinalgScalarTraits<T>::value_type rcond,
                     int64_t* rank, T* work, int64_t lwork,
                     typename LinalgScalarTraits<T>::value_type* rwork) {
    using R = typename LinalgScalarTraits<T>::value_type;
    if constexpr (std::is_same_v<T, float>) {
        return lapack_sgelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                             work, lwork);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dgelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                             work, lwork);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cgelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                             work, lwork, rwork);
    } else {
        return lapack_zgelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                             work, lwork, rwork);
    }
}

template <typename T>
int64_t lapack_gelsd(int64_t m, int64_t n, int64_t nrhs, T* a, int64_t lda,
                     T* b, int64_t ldb,
                     typename LinalgScalarTraits<T>::value_type* s,
                     typename LinalgScalarTraits<T>::value_type rcond,
                     int64_t* rank, T* work, int64_t lwork,
                     typename LinalgScalarTraits<T>::value_type* rwork,
                     int64_t* iwork) {
    using R = typename LinalgScalarTraits<T>::value_type;
    if constexpr (std::is_same_v<T, float>) {
        return lapack_sgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                             lwork, iwork);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                             lwork, iwork);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                             lwork, rwork, iwork);
    } else {
        return lapack_zgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                             lwork, rwork, iwork);
    }
}

template <typename T>
int64_t lapack_gelss(int64_t m, int64_t n, int64_t nrhs, T* a, int64_t lda,
                     T* b, int64_t ldb,
                     typename LinalgScalarTraits<T>::value_type* s,
                     typename LinalgScalarTraits<T>::value_type rcond,
                     int64_t* rank, T* work, int64_t lwork,
                     typename LinalgScalarTraits<T>::value_type* rwork) {
    using R = typename LinalgScalarTraits<T>::value_type;
    if constexpr (std::is_same_v<T, float>) {
        return lapack_sgelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                             lwork);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dgelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                             lwork);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return lapack_cgelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                             lwork, rwork);
    } else {
        return lapack_zgelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                             lwork, rwork);
    }
}

template <typename T>
int64_t lapack_lstsq_call(
        LstsqDriver driver, int64_t m, int64_t n, int64_t nrhs, T* a,
        int64_t lda, T* b, int64_t ldb, T* work, int64_t lwork,
        int64_t* jpvt, typename LinalgScalarTraits<T>::value_type rcond,
        int64_t* rank, typename LinalgScalarTraits<T>::value_type* rwork,
        typename LinalgScalarTraits<T>::value_type* s, int64_t* iwork) {
    switch (driver) {
        case LstsqDriver::Gels:
            return lapack_gels('N', m, n, nrhs, a, lda, b, ldb, work, lwork);
        case LstsqDriver::Gelsy:
            return lapack_gelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                                work, lwork, rwork);
        case LstsqDriver::Gelsd:
            return lapack_gelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank,
                                work, lwork, rwork, iwork);
        case LstsqDriver::Gelss:
            return lapack_gelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank,
                                work, lwork, rwork);
    }
    return -1;
}

template <typename T>
int64_t lapack_ldl_factor(char uplo, bool hermitian, int64_t n, T* a,
                          int64_t lda, int64_t* ipiv, T* work, int64_t lwork) {
    if constexpr (std::is_same_v<T, float>) {
        return lapack_ssytrf(uplo, n, a, lda, ipiv, work, lwork);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dsytrf(uplo, n, a, lda, ipiv, work, lwork);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return hermitian ? lapack_chetrf(uplo, n, a, lda, ipiv, work, lwork)
                         : lapack_csytrf(uplo, n, a, lda, ipiv, work, lwork);
    } else {
        return hermitian ? lapack_zhetrf(uplo, n, a, lda, ipiv, work, lwork)
                         : lapack_zsytrf(uplo, n, a, lda, ipiv, work, lwork);
    }
}

template <typename T>
int64_t lapack_ldl_solve(char uplo, bool hermitian, int64_t n, int64_t nrhs,
                         const T* a, int64_t lda, const int64_t* ipiv, T* b,
                         int64_t ldb) {
    if constexpr (std::is_same_v<T, float>) {
        return lapack_ssytrs(uplo, n, nrhs, a, lda, ipiv, b, ldb);
    } else if constexpr (std::is_same_v<T, double>) {
        return lapack_dsytrs(uplo, n, nrhs, a, lda, ipiv, b, ldb);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        return hermitian ? lapack_chetrs(uplo, n, nrhs, a, lda, ipiv, b, ldb)
                         : lapack_csytrs(uplo, n, nrhs, a, lda, ipiv, b, ldb);
    } else {
        return hermitian ? lapack_zhetrs(uplo, n, nrhs, a, lda, ipiv, b, ldb)
                         : lapack_zsytrs(uplo, n, nrhs, a, lda, ipiv, b, ldb);
    }
}

inline void check_is_matrix(const Tensor& A, const char* fn, const char* arg = "A") {
    if (A.dim() < 2) {
        TP_THROW(RuntimeError, fn, ": The input tensor ", arg,
                 " must have at least 2 dimensions.");
    }
}

inline void square_check_inputs(const Tensor& A, const char* fn, const char* arg = "A") {
    check_is_matrix(A, fn, arg);
    if (A.size(-1) != A.size(-2)) {
        TP_THROW(RuntimeError, fn, ": ", arg,
                 " must be batches of square matrices, but they are ",
                 A.size(-2), " by ", A.size(-1), " matrices");
    }
}

inline void check_inputs_solver(const Tensor& A, const Tensor& B, bool left, const char* fn) {
    square_check_inputs(A, fn, "A");
    check_is_matrix(B, fn, "B");
    if (A.device() != B.device()) {
        TP_THROW(DeviceMismatchError, fn, ": A and B must be on the same device");
    }
    if (A.dtype() != B.dtype()) {
        TP_THROW(RuntimeError, fn, ": A and B must have the same dtype, but got ",
                 scalarTypeName(A.dtype()), " and ", scalarTypeName(B.dtype()));
    }
    if (!(left ? A.size(-2) == B.size(-2) : A.size(-1) == B.size(-1))) {
        TP_THROW(RuntimeError, fn, ": Incompatible shapes of A and B for the equation ",
                 left ? "AX = B" : "XA = B",
                 " (", A.size(-2), "x", A.size(-1), " and ",
                 B.size(-2), "x", B.size(-1), ")");
    }
}

std::vector<int64_t> batch_shape_of(const Tensor& t) {
    const Size t_shape = t.shape();
    return std::vector<int64_t>(t_shape.begin(), t_shape.end() - 2);
}

int64_t matrix_stride_of(const Tensor& t) { return t.size(-1) * t.size(-2); }

int64_t batch_count_of(const Tensor& t) {
    const int64_t plane = matrix_stride_of(t);
    return plane == 0 ? 0 : t.numel() / plane;
}

// Fast cache-blocked SIMD transpose helpers for cloning contiguous row-major
// matrices into column-major buffers for LAPACK without dispatcher/thread-pool
// overhead on small/medium matrices (e.g. 128x128).
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool linalg_has_avx512f() {
    static const bool ok = __builtin_cpu_supports("avx512f");
    return ok;
}

inline bool linalg_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
}

__attribute__((target("avx512f"), noinline))
static void transpose_f32_avx512(const float* __restrict__ src,
                                 float* __restrict__ dst,
                                 int64_t m, int64_t n, int64_t dst_ld) {
    int64_t i = 0;
    for (; i + 16 <= m; i += 16) {
        int64_t j = 0;
        for (; j + 16 <= n; j += 16) {
            __m512 r[16];
            for (int k = 0; k < 16; ++k) {
                r[k] = _mm512_loadu_ps(src + (i + k) * n + j);
            }
            __m512 t[16];
            for (int k = 0; k < 8; ++k) {
                t[2 * k]     = _mm512_unpacklo_ps(r[2 * k], r[2 * k + 1]);
                t[2 * k + 1] = _mm512_unpackhi_ps(r[2 * k], r[2 * k + 1]);
            }
            __m512 s[16];
            for (int g = 0; g < 4; ++g) {
                s[4 * g + 0] = _mm512_shuffle_ps(t[4 * g + 0], t[4 * g + 2], 0x44);
                s[4 * g + 1] = _mm512_shuffle_ps(t[4 * g + 0], t[4 * g + 2], 0xEE);
                s[4 * g + 2] = _mm512_shuffle_ps(t[4 * g + 1], t[4 * g + 3], 0x44);
                s[4 * g + 3] = _mm512_shuffle_ps(t[4 * g + 1], t[4 * g + 3], 0xEE);
            }
            for (int c = 0; c < 4; ++c) {
                const __m512 u0 = _mm512_shuffle_f32x4(s[0 + c],  s[4 + c],  0x44);
                const __m512 u1 = _mm512_shuffle_f32x4(s[0 + c],  s[4 + c],  0xEE);
                const __m512 u2 = _mm512_shuffle_f32x4(s[8 + c],  s[12 + c], 0x44);
                const __m512 u3 = _mm512_shuffle_f32x4(s[8 + c],  s[12 + c], 0xEE);
                _mm512_storeu_ps(dst + (j + 0 + c)  * dst_ld + i, _mm512_shuffle_f32x4(u0, u2, 0x88));
                _mm512_storeu_ps(dst + (j + 4 + c)  * dst_ld + i, _mm512_shuffle_f32x4(u0, u2, 0xDD));
                _mm512_storeu_ps(dst + (j + 8 + c)  * dst_ld + i, _mm512_shuffle_f32x4(u1, u3, 0x88));
                _mm512_storeu_ps(dst + (j + 12 + c) * dst_ld + i, _mm512_shuffle_f32x4(u1, u3, 0xDD));
            }
        }
        for (; j < n; ++j) {
            for (int64_t ii = 0; ii < 16; ++ii) {
                dst[j * dst_ld + (i + ii)] = src[(i + ii) * n + j];
            }
        }
    }
    for (; i < m; ++i) {
        const float* srow = src + i * n;
        for (int64_t j = 0; j < n; ++j) dst[j * dst_ld + i] = srow[j];
    }
}

#ifdef USE_MKL
__attribute__((target("avx2"), noinline))
static bool max_abs_and_finite_f32_avx2(const float* __restrict__ p,
                                        int64_t n, float& out_max) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_flt_max = _mm256_set1_ps(std::numeric_limits<float>::max());
    __m256 vmax0 = _mm256_setzero_ps();
    __m256 vmax1 = _mm256_setzero_ps();
    __m256 vbad = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + i));
        const __m256 a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + i + 8));
        vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(a0, v_flt_max, _CMP_NLE_UQ));
        vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(a1, v_flt_max, _CMP_NLE_UQ));
        vmax0 = _mm256_max_ps(vmax0, a0);
        vmax1 = _mm256_max_ps(vmax1, a1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p + i));
        vbad = _mm256_or_ps(vbad, _mm256_cmp_ps(a0, v_flt_max, _CMP_NLE_UQ));
        vmax0 = _mm256_max_ps(vmax0, a0);
    }
    if (_mm256_movemask_ps(vbad) != 0) return false;
    vmax0 = _mm256_max_ps(vmax0, vmax1);
    const __m128 h4 = _mm_max_ps(_mm256_castps256_ps128(vmax0),
                                 _mm256_extractf128_ps(vmax0, 1));
    const __m128 h2 = _mm_max_ps(h4, _mm_movehl_ps(h4, h4));
    float mx = _mm_cvtss_f32(_mm_max_ss(h2, _mm_shuffle_ps(h2, h2, 1)));
    for (; i < n; ++i) {
        const float v = std::abs(p[i]);
        if (!std::isfinite(v)) return false;
        if (v > mx) mx = v;
    }
    out_max = mx;
    return true;
}
#endif

__attribute__((target("avx2"), noinline))
static void transpose_f32_avx2(const float* __restrict__ src,
                               float* __restrict__ dst,
                               int64_t m, int64_t n, int64_t dst_ld) {
    // src is row-major (m x n): src[i * n + j]
    // dst is col-major with column stride dst_ld: dst[j * dst_ld + i]
    int64_t i = 0;
    for (; i + 8 <= m; i += 8) {
        int64_t j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 r0 = _mm256_loadu_ps(src + (i + 0) * n + j);
            __m256 r1 = _mm256_loadu_ps(src + (i + 1) * n + j);
            __m256 r2 = _mm256_loadu_ps(src + (i + 2) * n + j);
            __m256 r3 = _mm256_loadu_ps(src + (i + 3) * n + j);
            __m256 r4 = _mm256_loadu_ps(src + (i + 4) * n + j);
            __m256 r5 = _mm256_loadu_ps(src + (i + 5) * n + j);
            __m256 r6 = _mm256_loadu_ps(src + (i + 6) * n + j);
            __m256 r7 = _mm256_loadu_ps(src + (i + 7) * n + j);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
            __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
            __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
            _mm256_storeu_ps(dst + (j + 0) * dst_ld + i, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(dst + (j + 1) * dst_ld + i, _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(dst + (j + 2) * dst_ld + i, _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(dst + (j + 3) * dst_ld + i, _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(dst + (j + 4) * dst_ld + i, _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(dst + (j + 5) * dst_ld + i, _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(dst + (j + 6) * dst_ld + i, _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(dst + (j + 7) * dst_ld + i, _mm256_permute2f128_ps(s3, s7, 0x31));
        }
        for (; j < n; ++j) {
            for (int64_t ii = 0; ii < 8; ++ii) {
                dst[j * dst_ld + (i + ii)] = src[(i + ii) * n + j];
            }
        }
    }
    for (; i < m; ++i) {
        const float* srow = src + i * n;
        for (int64_t j = 0; j < n; ++j) dst[j * dst_ld + i] = srow[j];
    }
}

__attribute__((target("avx2"), noinline))
static void transpose_f64_avx2(const double* __restrict__ src,
                               double* __restrict__ dst,
                               int64_t m, int64_t n, int64_t dst_ld) {
    int64_t i = 0;
    for (; i + 4 <= m; i += 4) {
        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            __m256d r0 = _mm256_loadu_pd(src + (i + 0) * n + j);
            __m256d r1 = _mm256_loadu_pd(src + (i + 1) * n + j);
            __m256d r2 = _mm256_loadu_pd(src + (i + 2) * n + j);
            __m256d r3 = _mm256_loadu_pd(src + (i + 3) * n + j);
            __m256d t0 = _mm256_unpacklo_pd(r0, r1);
            __m256d t1 = _mm256_unpackhi_pd(r0, r1);
            __m256d t2 = _mm256_unpacklo_pd(r2, r3);
            __m256d t3 = _mm256_unpackhi_pd(r2, r3);
            _mm256_storeu_pd(dst + (j + 0) * dst_ld + i, _mm256_permute2f128_pd(t0, t2, 0x20));
            _mm256_storeu_pd(dst + (j + 1) * dst_ld + i, _mm256_permute2f128_pd(t1, t3, 0x20));
            _mm256_storeu_pd(dst + (j + 2) * dst_ld + i, _mm256_permute2f128_pd(t0, t2, 0x31));
            _mm256_storeu_pd(dst + (j + 3) * dst_ld + i, _mm256_permute2f128_pd(t1, t3, 0x31));
        }
        for (; j < n; ++j) {
            for (int64_t ii = 0; ii < 4; ++ii) {
                dst[j * dst_ld + (i + ii)] = src[(i + ii) * n + j];
            }
        }
    }
    for (; i < m; ++i) {
        const double* srow = src + i * n;
        for (int64_t j = 0; j < n; ++j) dst[j * dst_ld + i] = srow[j];
    }
}
#elif defined(__aarch64__)
static void transpose_f32_neon(const float* __restrict__ src,
                               float* __restrict__ dst,
                               int64_t m, int64_t n, int64_t dst_ld) {
    int64_t i = 0;
    for (; i + 4 <= m; i += 4) {
        int64_t j = 0;
        for (; j + 4 <= n; j += 4) {
            float32x4_t r0 = vld1q_f32(src + (i + 0) * n + j);
            float32x4_t r1 = vld1q_f32(src + (i + 1) * n + j);
            float32x4_t r2 = vld1q_f32(src + (i + 2) * n + j);
            float32x4_t r3 = vld1q_f32(src + (i + 3) * n + j);
            float32x4x2_t t01 = vtrnq_f32(r0, r1);
            float32x4x2_t t23 = vtrnq_f32(r2, r3);
            vst1q_f32(dst + (j + 0) * dst_ld + i, vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
            vst1q_f32(dst + (j + 1) * dst_ld + i, vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])));
            vst1q_f32(dst + (j + 2) * dst_ld + i, vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])));
            vst1q_f32(dst + (j + 3) * dst_ld + i, vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])));
        }
        for (; j < n; ++j) {
            for (int64_t ii = 0; ii < 4; ++ii) dst[j * dst_ld + (i + ii)] = src[(i + ii) * n + j];
        }
    }
    for (; i < m; ++i) {
        const float* srow = src + i * n;
        for (int64_t j = 0; j < n; ++j) dst[j * dst_ld + i] = srow[j];
    }
}

static void transpose_f64_neon(const double* __restrict__ src,
                               double* __restrict__ dst,
                               int64_t m, int64_t n, int64_t dst_ld) {
    int64_t i = 0;
    for (; i + 2 <= m; i += 2) {
        int64_t j = 0;
        for (; j + 2 <= n; j += 2) {
            float64x2_t r0 = vld1q_f64(src + (i + 0) * n + j);
            float64x2_t r1 = vld1q_f64(src + (i + 1) * n + j);
            vst1q_f64(dst + (j + 0) * dst_ld + i, vtrn1q_f64(r0, r1));
            vst1q_f64(dst + (j + 1) * dst_ld + i, vtrn2q_f64(r0, r1));
        }
        for (; j < n; ++j) {
            dst[j * dst_ld + i] = src[i * n + j];
            dst[j * dst_ld + i + 1] = src[(i + 1) * n + j];
        }
    }
    for (; i < m; ++i) {
        const double* srow = src + i * n;
        for (int64_t j = 0; j < n; ++j) dst[j * dst_ld + i] = srow[j];
    }
}
#endif

template <typename T>
static void transpose_rm_to_cm(const T* __restrict__ src, T* __restrict__ dst,
                               int64_t m, int64_t n, int64_t dst_ld = -1) {
    if (dst_ld < 0) dst_ld = m;
    if constexpr (std::is_same_v<T, float>) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (linalg_has_avx512f() && m >= 16 && n >= 16) {
            transpose_f32_avx512(src, dst, m, n, dst_ld);
            return;
        }
        if (linalg_has_avx2()) { transpose_f32_avx2(src, dst, m, n, dst_ld); return; }
#elif defined(__aarch64__)
        transpose_f32_neon(src, dst, m, n, dst_ld);
        return;
#endif
    } else if constexpr (std::is_same_v<T, double>) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (linalg_has_avx2()) { transpose_f64_avx2(src, dst, m, n, dst_ld); return; }
#elif defined(__aarch64__)
        transpose_f64_neon(src, dst, m, n, dst_ld);
        return;
#endif
    }
    constexpr int64_t kTile = 16;
    for (int64_t i0 = 0; i0 < m; i0 += kTile) {
        const int64_t i1 = std::min(i0 + kTile, m);
        for (int64_t j0 = 0; j0 < n; j0 += kTile) {
            const int64_t j1 = std::min(j0 + kTile, n);
            for (int64_t i = i0; i < i1; ++i) {
                for (int64_t j = j0; j < j1; ++j) {
                    dst[j * dst_ld + i] = src[i * n + j];
                }
            }
        }
    }
}

// Bounded thread-local workspace helpers for LAPACK scratch buffers.
// Retains up to max_retain_bytes per thread (using exact reserve to avoid 2x
// vector growth slack); larger transient workspaces allocate into a
// caller-scoped fallback vector that is freed on return.
constexpr size_t kMaxLinalgTlsBytes = 4ull << 20; // 4 MiB per worker TLS buffer

template <typename T>
inline T* acquire_linalg_tls(std::vector<T>& tl, std::vector<T>& fallback,
                             size_t count,
                             size_t max_retain_bytes = kMaxLinalgTlsBytes) {
    const size_t max_elems = std::max<size_t>(1, max_retain_bytes / sizeof(T));
    if (count > max_elems) {
        fallback.resize(count);
        return fallback.data();
    }
    if (tl.size() < count) {
        tl.clear();
        tl.reserve(count);
        tl.resize(count);
    }
    return tl.data();
}

template <typename T>
inline T* acquire_linalg_tls_bytes(std::vector<char>& tl, std::vector<char>& fallback,
                                   size_t bytes,
                                   size_t max_retain_bytes = kMaxLinalgTlsBytes) {
    if (bytes > max_retain_bytes) {
        fallback.resize(bytes);
        return reinterpret_cast<T*>(fallback.data());
    }
    if (tl.size() < bytes) {
        tl.clear();
        tl.reserve(bytes);
        tl.resize(bytes);
    }
    return reinterpret_cast<T*>(tl.data());
}

#ifdef USE_MKL
struct LinalgMklOneThreadGuard {
    int prev;
    explicit LinalgMklOneThreadGuard() : prev(MKL_Set_Num_Threads_Local(1)) {}
    ~LinalgMklOneThreadGuard() { MKL_Set_Num_Threads_Local(prev); }
};

static_assert(sizeof(complex<float>) == sizeof(MKL_Complex8),
              "complex<float> must match MKL_Complex8");
static_assert(sizeof(complex<double>) == sizeof(MKL_Complex16),
              "complex<double> must match MKL_Complex16");
#endif

Tensor empty_column_major(std::vector<int64_t> shape, DType dt, Device dev) {
    std::swap(shape[shape.size() - 2], shape[shape.size() - 1]);
    return Tensor::empty(shape, dt, dev).transpose(-2, -1);
}

// Produce a fresh batched column-major buffer matching `src`'s logical shape
// so LAPACK can work in place with lda = size(-2).
Tensor clone_batched_column_major(const Tensor& src) {
    const int64_t nd = src.dim();
    if (nd >= 2 &&
        (src.dtype() == DType::Float32 || src.dtype() == DType::Float64) &&
        !src.unsafeGetTensorImpl()->storage().is_negated()) {
        const int64_t m = src.size(-2);
        const int64_t n = src.size(-1);
        const int64_t numel = src.numel();
        if (numel == 0) {
            return empty_column_major(
                static_cast<std::vector<int64_t>>(src.shape()),
                src.dtype(), src.device());
        }
        // Check if already densely column-major batched (single memcpy).
        bool already_cm = (src.stride(-2) == 1 && src.stride(-1) == m);
        if (already_cm && nd > 2) {
            int64_t expected = m * n;
            for (int64_t d = nd - 3; d >= 0; --d) {
                if (src.size(d) > 1 && src.stride(d) != expected) {
                    already_cm = false;
                    break;
                }
                expected *= src.size(d);
            }
        }
        if (already_cm) {
            Tensor out = empty_column_major(
                static_cast<std::vector<int64_t>>(src.shape()),
                src.dtype(), src.device());
            std::memcpy(out.data_ptr(), src.data_ptr(),
                        static_cast<size_t>(numel) * src.itemsize());
            return out;
        }
        if (src.is_contiguous()) {
            Tensor out = empty_column_major(
                static_cast<std::vector<int64_t>>(src.shape()),
                src.dtype(), src.device());
            const int64_t plane = m * n;
            const int64_t bs = numel / plane;
            auto run_batch = [&](auto tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                const T* s = src.data_ptr<T>();
                T* d = out.data_ptr<T>();
                if (bs > 1 && numel > 65536) {
                    const int64_t grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(plane, 1));
                    parallel_for(0, bs, grain, [&](int64_t b0, int64_t b1) {
                        for (int64_t b = b0; b < b1; ++b) {
                            transpose_rm_to_cm(s + b * plane, d + b * plane, m, n);
                        }
                    });
                } else if (bs == 1 && plane >= 32768 && m >= 64 &&
                           get_num_threads() >= 2 && !in_parallel_region()) {
                    const int64_t align_r = std::is_same_v<T, float> ? 16 : 8; // 64B cache-line disjoint strips
                    const int64_t nthreads = get_num_threads();
                    const int64_t chunks = std::min<int64_t>(nthreads, m / (2 * align_r));
                    if (chunks >= 2) {
                        parallel_for(0, chunks, 1, [&](int64_t c0, int64_t c1) {
                            auto bound = [&](int64_t c) -> int64_t {
                                if (c <= 0) return 0;
                                if (c >= chunks) return m;
                                const int64_t raw = (m * c) / chunks;
                                return std::min<int64_t>(m, ((raw + align_r - 1) / align_r) * align_r);
                            };
                            const int64_t r0 = bound(c0);
                            const int64_t r1 = bound(c1);
                            if (r0 < r1) {
                                transpose_rm_to_cm(s + r0 * n, d + r0, r1 - r0, n, m);
                            }
                        });
                    } else {
                        transpose_rm_to_cm(s, d, m, n);
                    }
                } else {
                    for (int64_t b = 0; b < bs; ++b) {
                        transpose_rm_to_cm(s + b * plane, d + b * plane, m, n);
                    }
                }
            };
            if (src.dtype() == DType::Float32) run_batch(static_cast<float*>(nullptr));
            else run_batch(static_cast<double*>(nullptr));
            return out;
        }
    }
    auto result = src.transpose(-2, -1).clone(static_cast<int64_t>(MemoryFormat::Contiguous));
    return result.transpose(-2, -1);
}

std::vector<int64_t> broadcast_batch(const Tensor& a, const Tensor& b) {
    const auto as = batch_shape_of(a);
    const auto bs = batch_shape_of(b);
    const size_t rank = std::max(as.size(), bs.size());
    std::vector<int64_t> out(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t da = i < rank - as.size() ? 1 : as[i - (rank - as.size())];
        const int64_t db = i < rank - bs.size() ? 1 : bs[i - (rank - bs.size())];
        if (da != db && da != 1 && db != 1) {
            TP_THROW(RuntimeError, "The size of tensor a (", da,
                     ") must match the size of tensor b (", db,
                     ") at non-singleton dimension ", i);
        }
        out[i] = std::max(da, db);
    }
    return out;
}

Tensor expand_to_batch(const Tensor& t, const std::vector<int64_t>& batch) {
    std::vector<int64_t> shape = batch;
    shape.push_back(t.size(-2));
    shape.push_back(t.size(-1));
    return t.expand(shape);
}

void linalg_check_errors(const Tensor& infos, std::string_view api_name, bool is_matrix) {
    if (infos.dtype() == DType::Int32 && infos.is_contiguous()) {
        const int32_t* ptr = infos.data_ptr<int32_t>();
        const int64_t n = infos.numel();
        bool any_err = false;
        for (int64_t i = 0; i < n; ++i) {
            if (ptr[i] != 0) { any_err = true; break; }
        }
        if (!any_err) return;
    } else if (!infos.any().item<bool>()) {
        return;
    }

    int64_t info = 0;
    std::string batch_str;
    if (is_matrix) {
        info = infos.item<int64_t>();
    } else {
        const auto* ptr = infos.data_ptr<int32_t>();
        const int64_t n = infos.numel();
        for (int64_t i = 0; i < n; ++i) {
            if (ptr[i] != 0) {
                info = ptr[i];
                batch_str = ": (Batch element " + std::to_string(i) + ")";
                break;
            }
        }
    }

    if (info < 0) {
        if (api_name.find("svd") != std::string_view::npos) {
            TP_THROW(RuntimeError, api_name, batch_str,
                     ": The algorithm failed to converge because the input matrix contained non-finite values.");
        }
        TP_THROW(RuntimeError, api_name, batch_str,
                 ": Argument ", -info, " has illegal value. Most certainly there is a bug in the implementation calling the backend library.");
    } else if (info > 0) {
        if (api_name.find("inv") != std::string_view::npos) {
            TP_THROW(RuntimeError, api_name, batch_str,
                     ": The diagonal element ", info, " is zero, the inversion could not be completed because the input matrix is singular.");
        } else if (api_name.find("solve") != std::string_view::npos &&
                   api_name.find("lu_solve") == std::string_view::npos) {
            TP_THROW(RuntimeError, api_name, batch_str,
                     ": The solver failed because the input matrix is singular.");
        } else if (api_name.find("cholesky") != std::string_view::npos) {
            TP_THROW(RuntimeError, api_name, batch_str,
                     ": The factorization could not be completed because the input is not positive-definite (the leading minor of order ", info, " is not positive-definite).");
        } else if (api_name.find("svd") != std::string_view::npos) {
            TP_THROW(RuntimeError, api_name, batch_str,
                     ": The algorithm failed to converge because the input matrix is ill-conditioned or has too many repeated singular values (error code: ", info, ").");
        } else if (api_name.find("eig") != std::string_view::npos ||
                   api_name.find("syevd") != std::string_view::npos) {
            TP_THROW(RuntimeError, api_name, batch_str,
                     ": The algorithm failed to converge because the input matrix is ill-conditioned or has too many repeated eigenvalues (error code: ", info, ").");
        } else if (api_name.find("lstsq") != std::string_view::npos) {
            TP_THROW(RuntimeError, api_name, batch_str,
                     ": The least squares solution could not be computed because the input matrix does not have full rank (error code: ", info, ").");
        } else if (api_name.find("lu_factor") != std::string_view::npos) {
            TP_THROW(RuntimeError, api_name, batch_str,
                     ": U[", info, ",", info, "] is zero and using it on lu_solve would result in a division by zero. "
                     "If you still want to perform the factorization, consider calling linalg.lu(A, pivot) or "
                     "linalg.lu_factor_ex(A, pivot)");
        } else {
            TP_THROW(RuntimeError, api_name, batch_str, ": failed with error code ", info, ".");
        }
    }
}

void linalg_check_errors_kernel(const Tensor& infos, const std::string& api_name,
                                bool is_matrix) {
    linalg_check_errors(infos, api_name, is_matrix);
}

// The status planes start at zero for every matrix, including the ones the
// backend library never sees because their trailing plane is empty; a
// successful factorization and an empty matrix both report zero.
Tensor empty_info_like(const Tensor& proto, const std::vector<int64_t>& batch) {
    return Tensor::zeros(batch, DType::Int32, proto.device());
}

Tensor empty_pivots(const Tensor& proto, const std::vector<int64_t>& batch, int64_t k) {
    std::vector<int64_t> shape = batch;
    shape.push_back(k);
    return Tensor::zeros(shape, DType::Int32, proto.device());
}

// Defined further below (geev section); used by pack_complex_outputs.
template <typename scalar_t, typename cplx_t>
void make_complex_eigenvectors(const Tensor& result, const Tensor& complex_values,
                               const Tensor& real_vectors);

std::vector<int64_t> repeat_batch(std::vector<int64_t> batch, int64_t last) {
    batch.push_back(last);
    return batch;
}

std::vector<int64_t> cat_batch(const std::vector<int64_t>& batch,
                               std::vector<int64_t> tail) {
    std::vector<int64_t> out = batch;
    for (int64_t v : tail) out.push_back(v);
    return out;
}

int64_t linear_batch_size(const std::vector<int64_t>& batch) {
    return static_cast<int64_t>(std::accumulate(batch.begin(), batch.end(), int64_t{1},
                                                std::multiplies<int64_t>()));
}

int64_t svd_real_workspace(char jobz, int64_t m, int64_t n) {
    const int64_t mn = std::min(m, n);
    const int64_t mx = std::max(m, n);
    if (jobz == 'N') return 5 * mn;
    if (mx > 10 * mn) return 5 * mn * mn + 5 * mn;
    return std::max(5 * mn * mn + 5 * mn,
                    2 * mx * mn + 2 * mn * mn + mn);
}

// Pack GEEV's real outputs into complex tensors: eigenvalues wr + i*wi and,
// when requested, the conjugate-pair eigenvector expansion.
void pack_complex_outputs(bool is_float_input, const Tensor& wr, const Tensor& wi,
                          const Tensor& rvectors, Tensor& values, Tensor& eigvecs,
                          bool compute_eigenvectors) {
    if (is_float_input) {
        auto* v = values.data_ptr<complex<float>>();
        const auto* r = wr.data_ptr<float>();
        const auto* im = wi.data_ptr<float>();
        for (int64_t i = 0; i < wr.numel(); ++i) v[i] = complex<float>(r[i], im[i]);
        if (compute_eigenvectors)
            make_complex_eigenvectors<float, complex<float>>(eigvecs, values, rvectors);
    } else {
        auto* v = values.data_ptr<complex<double>>();
        const auto* r = wr.data_ptr<double>();
        const auto* im = wi.data_ptr<double>();
        for (int64_t i = 0; i < wr.numel(); ++i) v[i] = complex<double>(r[i], im[i]);
        if (compute_eigenvectors)
            make_complex_eigenvectors<double, complex<double>>(eigvecs, values, rvectors);
    }
}

// ------------------------------------------------------------------- getrf --

template <typename scalar_t>
void apply_lu_factor(const Tensor& input, const Tensor& pivots, const Tensor& infos) {
    auto* input_data = input.data_ptr<scalar_t>();
    auto* pivots_data = pivots.data_ptr<int32_t>();
    auto* infos_data = infos.data_ptr<int32_t>();
    const int64_t input_matrix_stride = matrix_stride_of(input);
    const int64_t pivots_stride = pivots.size(-1);
    const int64_t batch_size = batch_count_of(input);
    const int64_t m = input.size(-2);
    const int64_t n = input.size(-1);
    const int64_t leading_dimension = std::max<int64_t>(1, m);
    const int64_t matrix_rank = std::min(m, n);
    const double rank3 = static_cast<double>(matrix_rank) * matrix_rank * matrix_rank;
    const int64_t chunk_size_per_thread = static_cast<int64_t>(
        std::min(1.0, rank3 == 0.0 ? 3200.0 : 3200.0 / rank3));
    auto run_one = [&](int64_t i) {
        scalar_t* a = &input_data[i * input_matrix_stride];
        int32_t* piv = &pivots_data[i * pivots_stride];
#ifdef USE_MKL
        if constexpr (sizeof(MKL_INT) == sizeof(int32_t)) {
            if (m <= INT32_MAX && n <= INT32_MAX && leading_dimension <= INT32_MAX) {
                MKL_INT mm = static_cast<MKL_INT>(m);
                MKL_INT nn = static_cast<MKL_INT>(n);
                MKL_INT lda_m = static_cast<MKL_INT>(leading_dimension);
                MKL_INT info_m = 0;
                MKL_INT* ipiv_m = reinterpret_cast<MKL_INT*>(piv);
                if constexpr (std::is_same_v<scalar_t, float>) {
                    sgetrf_(&mm, &nn, a, &lda_m, ipiv_m, &info_m);
                } else if constexpr (std::is_same_v<scalar_t, double>) {
                    dgetrf_(&mm, &nn, a, &lda_m, ipiv_m, &info_m);
                } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
                    cgetrf_(&mm, &nn, reinterpret_cast<MKL_Complex8*>(a), &lda_m, ipiv_m, &info_m);
                } else {
                    zgetrf_(&mm, &nn, reinterpret_cast<MKL_Complex16*>(a), &lda_m, ipiv_m, &info_m);
                }
                infos_data[i] = static_cast<int32_t>(info_m);
                return;
            }
        }
#endif
        thread_local std::vector<int64_t> tl_ipiv;
        std::vector<int64_t> ipiv_fallback;
        int64_t* ipiv = acquire_linalg_tls(tl_ipiv, ipiv_fallback,
                                           static_cast<size_t>(std::max<int64_t>(1, pivots_stride)));
        int64_t info = lapack_getrf(m, n, a, leading_dimension, ipiv);
        for (int64_t j = 0; j < pivots_stride; ++j) piv[j] = static_cast<int32_t>(ipiv[j]);
        infos_data[i] = static_cast<int32_t>(info);
    };
    if (batch_size <= 1) {
        if (batch_size == 1) run_one(0);
        return;
    }
    const int64_t grain_size = std::max<int64_t>(1, chunk_size_per_thread);
    parallel_for(0, batch_size, grain_size,
                 [&](int64_t begin, int64_t end) {
                     for (int64_t i = begin; i < end; ++i) run_one(i);
                 });
}

std::tuple<Tensor, Tensor, Tensor> lu_factor_ex_impl(
        const Tensor& A, bool /*pivot*/, bool check_errors, const char* api_name) {
    require_lapack(api_name);
    check_is_matrix(A, api_name);
    const auto batch = batch_shape_of(A);
    const int64_t k = std::min(A.size(-2), A.size(-1));
    Tensor LU = clone_batched_column_major(A);
    Tensor pivots = empty_pivots(A, batch, k);
    Tensor info = empty_info_like(A, batch);
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_lu_factor<T>(LU, pivots, info);
    });
    if (check_errors) linalg_check_errors(info, api_name, A.dim() == 2);
    return {LU.contiguous(), pivots, info};
}

// ------------------------------------------------------- det / slogdet ------

// The determinant of a permutation is determined by the number of its swaps.
int64_t lu_perm_sign(const int32_t* pivots, int64_t k) {
            int64_t sign_changes = 0;
    for (int64_t i = 0; i < k; ++i) {
                if (pivots[i] - 1 != static_cast<int32_t>(i)) ++sign_changes;
    }
            return (sign_changes % 2 == 0) ? 1 : -1;
}

std::tuple<Tensor, Tensor, Tensor> linalg_det_internal_kernel(const Tensor& A) {
    require_lapack("linalg.det");
    square_check_inputs(A, "linalg.det");
    // det(A^T) = det(A): reuse the contiguous layout as the column-major copy.
    const Tensor src = A.is_contiguous() ? A.transpose(-2, -1) : A;
    // Named locals: the lambda below references these, and structured
    // bindings are not capturable on every supported compiler.
    Tensor LU_tensor;
    Tensor pivots_tensor;
    std::tie(LU_tensor, pivots_tensor, std::ignore) =
        lu_factor_ex_impl(src, true, false, "linalg.lu_factor");
    // Counted from the batch shape rather than from the elements: an empty
    // matrix still has a batch of determinants to write, and every one of them
    // is the empty product.
    const int64_t batch_size = linear_batch_size(batch_shape_of(LU_tensor));
    const int64_t n = LU_tensor.size(-1);
    Tensor result = Tensor::empty(batch_shape_of(A), A.dtype(), A.device());
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        auto* lu = LU_tensor.data_ptr<T>();
        auto* out = result.data_ptr<T>();
        const auto* piv = pivots_tensor.data_ptr<int32_t>();
        const int64_t ms = matrix_stride_of(LU_tensor);
        for (int64_t b = 0; b < batch_size; ++b) {
            T det = T(1);
            for (int64_t i = 0; i < n; ++i) det *= lu[b * ms + i * n + i];
            const int64_t perm_sign =
                n == 0 ? 1 : lu_perm_sign(&piv[b * n], n);
            out[b] = det * static_cast<T>(perm_sign);
        }
    });
    return {result, LU_tensor, pivots_tensor};
}

std::tuple<Tensor, Tensor, Tensor> linalg_det_internal_out_kernel(
        const Tensor& A, Tensor& result, Tensor& LU, Tensor& pivots) {
    auto values = linalg_det_internal_kernel(A);
    write_linalg_output("linalg.det", std::get<0>(values), result);
    write_linalg_output("linalg.det", std::get<1>(values), LU);
    write_linalg_output("linalg.det", std::get<2>(values), pivots);
    return {result, LU, pivots};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_slogdet_internal_kernel(
        const Tensor& A) {
    require_lapack("linalg.slogdet");
    square_check_inputs(A, "linalg.slogdet");
    Tensor work = A.is_contiguous() ? A.transpose(-2, -1) : A;  // det(A^T) = det(A)
    Tensor LU_tensor;
    Tensor pivots_tensor;
    std::tie(LU_tensor, pivots_tensor, std::ignore) =
        lu_factor_ex_impl(work, true, false, "linalg.lu_factor");
    const int64_t batch_size = linear_batch_size(batch_shape_of(LU_tensor));
    const int64_t n = LU_tensor.size(-1);
    const auto batch = batch_shape_of(A);
    Tensor sign = Tensor::empty(batch, A.dtype(), A.device());
    const DType value_dtype = isComplexType(A.dtype()) ? toRealValueType(A.dtype()) : A.dtype();
    Tensor logabsdet = Tensor::empty(batch, value_dtype, A.device());
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        using R = typename LinalgScalarTraits<T>::value_type;
        auto* lu = LU_tensor.data_ptr<T>();
        auto* s_out = sign.data_ptr<T>();
        auto* l_out = logabsdet.data_ptr<R>();
        const auto* piv = pivots_tensor.data_ptr<int32_t>();
        const int64_t ms = matrix_stride_of(LU_tensor);
        const R neg_inf = -std::numeric_limits<R>::infinity();
        for (int64_t b = 0; b < batch_size; ++b) {
            R logdet = R(0);
            T det = T(1);
            bool singular = false;
            for (int64_t i = 0; i < n; ++i) {
                const T d = lu[b * ms + i * n + i];
                if (linalg_abs(d) == R(0)) { singular = true; break; }
                logdet += std::log(linalg_abs(d));
                det *= d;
            }
            const int64_t perm_sign =
                n == 0 ? 1 : lu_perm_sign(&piv[b * n], n);
            if (singular) {
                s_out[b] = T(0);
                l_out[b] = neg_inf;
            } else {
                det *= T(perm_sign);
                if constexpr (LinalgScalarTraits<T>::is_complex) {
                    s_out[b] = det / static_cast<R>(linalg_abs(det));
                } else {
                    s_out[b] = det < T(0) ? T(-1) : T(1);
                }
                l_out[b] = logdet;
            }
        }
    });
    return {sign, logabsdet, LU_tensor, pivots_tensor};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_slogdet_internal_out_kernel(
        const Tensor& A, Tensor& sign, Tensor& logabsdet, Tensor& LU,
        Tensor& pivots) {
    auto values = linalg_slogdet_internal_kernel(A);
    write_linalg_output("linalg.slogdet", std::get<0>(values), sign);
    write_linalg_output("linalg.slogdet", std::get<1>(values), logabsdet);
    write_linalg_output("linalg.slogdet", std::get<2>(values), LU);
    write_linalg_output("linalg.slogdet", std::get<3>(values), pivots);
    return {sign, logabsdet, LU, pivots};
}

// ------------------------------------------------------------- getrs solve --

// Core: solve op(A) X = B given LU/ipiv of A.  B is overwritten in place and
// must be column-major with ldb = B.size(-2).  Uses the same solve core without
// broadcasting (broadcasting resolved by callers).  Both operands are indexed
// by an explicit element offset, so a batched call must advance the
// factorization alongside the right-hand side.
template <typename scalar_t>
void getrs_inplace(char trans, const Tensor& LU, int64_t lu_offset,
                   const int32_t* pivots, int64_t pivots_stride, Tensor& B,
                   int64_t b_offset) {
    auto* lu = LU.data_ptr<scalar_t>() + lu_offset;
    auto* b = B.data_ptr<scalar_t>() + b_offset;
    const int64_t n = LU.size(-2);
    const int64_t nrhs = B.size(-1);
    const int64_t lda = std::max<int64_t>(1, n);
    const int64_t ldb = std::max<int64_t>(1, B.size(-2));
#ifdef USE_MKL
    if constexpr (sizeof(MKL_INT) == sizeof(int32_t)) {
        if (n <= INT32_MAX && nrhs <= INT32_MAX && lda <= INT32_MAX && ldb <= INT32_MAX) {
            MKL_INT nn = static_cast<MKL_INT>(n);
            MKL_INT nr = static_cast<MKL_INT>(nrhs);
            MKL_INT lda_m = static_cast<MKL_INT>(lda);
            MKL_INT ldb_m = static_cast<MKL_INT>(ldb);
            MKL_INT info_m = 0;
            const MKL_INT* ipiv_m = reinterpret_cast<const MKL_INT*>(pivots);
            if constexpr (std::is_same_v<scalar_t, float>) {
                sgetrs_(&trans, &nn, &nr, lu, &lda_m, ipiv_m, b, &ldb_m, &info_m);
            } else if constexpr (std::is_same_v<scalar_t, double>) {
                dgetrs_(&trans, &nn, &nr, lu, &lda_m, ipiv_m, b, &ldb_m, &info_m);
            } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
                cgetrs_(&trans, &nn, &nr, reinterpret_cast<const MKL_Complex8*>(lu),
                        &lda_m, ipiv_m, reinterpret_cast<MKL_Complex8*>(b), &ldb_m, &info_m);
            } else {
                zgetrs_(&trans, &nn, &nr, reinterpret_cast<const MKL_Complex16*>(lu),
                        &lda_m, ipiv_m, reinterpret_cast<MKL_Complex16*>(b), &ldb_m, &info_m);
            }
            (void)info_m;
            return;
        }
    }
#endif
    thread_local std::vector<int64_t> tl_ipiv;
    std::vector<int64_t> ipiv_fallback;
    int64_t* ipiv = acquire_linalg_tls(tl_ipiv, ipiv_fallback,
                                       static_cast<size_t>(std::max<int64_t>(1, pivots_stride)));
    for (int64_t j = 0; j < pivots_stride; ++j) ipiv[j] = pivots[j];
    int64_t info;
    info = lapack_getrs(trans, n, nrhs, lu, lda, ipiv, b, ldb);
    (void)info;  // only reports bad arguments
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_solve_ex_internal_kernel(
        const Tensor& A, const Tensor& B, bool left, bool check_errors) {
    const char* api = "linalg.solve_ex";
    require_lapack(api);
    bool vector_case = B.dim() == 1;
    if (!vector_case && A.dim() - 1 == B.dim()) {
        vector_case = true;
        for (int64_t i = 0; i < A.dim() - 1; ++i) {
            if (A.size(i) != B.size(i)) {
                vector_case = false;
                break;
            }
        }
    }
    Tensor B_2d = vector_case ? B.unsqueeze(-1) : B;
    check_inputs_solver(A, B_2d, left, api);
    if (!left && vector_case) {
        TP_THROW(RuntimeError,
                 "linalg.solve: Vector right-hand sides are not supported when left is false");
    }

    const bool simple_2d = (A.dim() == 2 && B_2d.dim() == 2);
    const int64_t n = A.size(-2);
    if (simple_2d && left &&
        (A.dtype() == DType::Float32 || A.dtype() == DType::Float64) &&
        A.is_contiguous() && B_2d.is_contiguous() &&
        !A.unsafeGetTensorImpl()->storage().is_negated() &&
        !B_2d.unsafeGetTensorImpl()->storage().is_negated() &&
        n > 0 && B_2d.size(-1) > 0) {
        const int64_t nrhs = B_2d.size(-1);
        Tensor LU_work = empty_column_major({n, n}, A.dtype(), A.device());
        Tensor work_cm = empty_column_major({n, nrhs}, A.dtype(), A.device());
        Tensor pivots = Tensor::empty({n}, DType::Int32, A.device());
        Tensor info = Tensor::empty({}, DType::Int32, A.device());
        auto run_fast_2d = [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            const T* a_src = A.data_ptr<T>();
            const T* b_src = B_2d.data_ptr<T>();
            T* lu_dst = LU_work.data_ptr<T>();
            T* b_dst = work_cm.data_ptr<T>();
            const int64_t total_elems = n * (n + nrhs);
            if (total_elems >= 32768 && n >= 64 &&
                get_num_threads() >= 2 && !in_parallel_region()) {
                const int64_t align_r = std::is_same_v<T, float> ? 16 : 8;
                const int64_t chunks = std::min<int64_t>(get_num_threads(), n / (2 * align_r));
                if (chunks >= 2) {
                    parallel_for(0, chunks, 1, [&](int64_t c0, int64_t c1) {
                        auto bound = [&](int64_t c) -> int64_t {
                            if (c <= 0) return 0;
                            if (c >= chunks) return n;
                            const int64_t raw = (n * c) / chunks;
                            return std::min<int64_t>(n, ((raw + align_r - 1) / align_r) * align_r);
                        };
                        const int64_t r0 = bound(c0);
                        const int64_t r1 = bound(c1);
                        if (r0 < r1) {
                            transpose_rm_to_cm(a_src + r0 * n, lu_dst + r0, r1 - r0, n, n);
                            transpose_rm_to_cm(b_src + r0 * nrhs, b_dst + r0, r1 - r0, nrhs, n);
                        }
                    });
                } else {
                    transpose_rm_to_cm(a_src, lu_dst, n, n);
                    transpose_rm_to_cm(b_src, b_dst, n, nrhs);
                }
            } else {
                transpose_rm_to_cm(a_src, lu_dst, n, n);
                transpose_rm_to_cm(b_src, b_dst, n, nrhs);
            }
            apply_lu_factor<T>(LU_work, pivots, info);
            if (info.data_ptr<int32_t>()[0] == 0) {
                getrs_inplace<T>('N', LU_work, 0, pivots.data_ptr<int32_t>(),
                                 n, work_cm, 0);
            }
        };
        if (A.dtype() == DType::Float32) run_fast_2d(static_cast<float*>(nullptr));
        else run_fast_2d(static_cast<double*>(nullptr));
        Tensor result = vector_case ? work_cm.squeeze(-1) : work_cm;
        if (check_errors) linalg_check_errors(info, api, A.dim() == 2 && B.dim() == 2);
        return {result, LU_work, pivots, info};
    }

    const std::vector<int64_t> batch = simple_2d ? std::vector<int64_t>{}
                                                 : broadcast_batch(A, B_2d);
    Tensor LU_work = clone_batched_column_major(simple_2d ? A : expand_to_batch(A, batch));
    Tensor pivots = empty_pivots(A, batch, n);
    Tensor info = empty_info_like(A, batch);
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_lu_factor<T>(LU_work, pivots, info);
    });

    const bool rhs_transposed = !left;
    Tensor work_cm;
    if (rhs_transposed) {
        work_cm = clone_batched_column_major(
            (simple_2d ? B_2d : expand_to_batch(B_2d, batch)).conj().transpose(-2, -1));
    } else {
        work_cm = clone_batched_column_major(simple_2d ? B_2d : expand_to_batch(B_2d, batch));
    }
    const int64_t bs = simple_2d ? int64_t{1}
                                 : std::max<int64_t>(1, static_cast<int64_t>(std::accumulate(
                                       batch.begin(), batch.end(), int64_t{1},
                                       std::multiplies<int64_t>())));
    const char trans = rhs_transposed
        ? (isComplexType(A.dtype()) ? 'C' : 'T')
        : 'N';
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const auto* piv = pivots.data_ptr<int32_t>();
        const auto* info_ptr = info.data_ptr<int32_t>();
        const int64_t piv_stride = pivots.size(-1);
        const int64_t lu_ms = matrix_stride_of(LU_work);
        const int64_t rhs_ms = matrix_stride_of(work_cm);
        for (int64_t i = 0; i < bs; ++i) {
            if (info_ptr[i] != 0) continue;
            getrs_inplace<T>(trans, LU_work, i * lu_ms, &piv[i * piv_stride],
                             piv_stride, work_cm, i * rhs_ms);
        }
    });

    Tensor result;
    if (rhs_transposed) {
        result = work_cm.conj().transpose(-2, -1);
    } else {
        result = work_cm;
    }
    if (vector_case) result = result.squeeze(-1);
    if (check_errors) linalg_check_errors(info, api, A.dim() == 2 && B.dim() == 2);
    return {result, LU_work, pivots, info};
}

std::tuple<Tensor, Tensor> linalg_solve_ex_kernel(
        const Tensor& A, const Tensor& B, bool left, bool check_errors) {
    auto values = linalg_solve_ex_internal_kernel(A, B, left, check_errors);
    return {std::get<0>(values), std::get<3>(values)};
}

// Fast CPU linalg_solve: bypasses the 3-hop composite chain
// (linalg_solve -> linalg_solve_ex -> _linalg_solve_ex -> _linalg_check_errors),
// avoids allocating unused LU/pivots/info tensors, and exploits row-major A ==
// col-major A^T via memcpy + getrf + getrs('T') with zero A transpose.
Tensor linalg_solve_kernel(const Tensor& A, const Tensor& B, bool left) {
    if (GradMode::is_enabled() && (A.requires_grad() || B.requires_grad())) {
        auto [result, info] = ops::linalg_solve_ex(A, B, left, false);
        ops::_linalg_check_errors(info, "linalg.solve", A.dim() == 2);
        return result;
    }
    const char* api = "linalg.solve";
    require_lapack(api);
    const bool vector_case = (B.dim() == 1);
    if (left && A.dim() == 2 && (B.dim() == 2 || vector_case) &&
        (A.dtype() == DType::Float32 || A.dtype() == DType::Float64) &&
        B.dtype() == A.dtype() &&
        !A.unsafeGetTensorImpl()->storage().is_negated() &&
        !B.unsafeGetTensorImpl()->storage().is_negated()) {
        const int64_t n = A.size(0);
        const bool a_rm = A.is_contiguous();
        const bool a_cm = (A.stride(0) == 1 && A.stride(1) == n);
        const bool b_rm = B.is_contiguous();
        const bool b_cm = (!vector_case && B.stride(0) == 1 && B.stride(1) == B.size(0));
        if ((a_rm || a_cm) && (b_rm || b_cm)) {
            Tensor B_2d = vector_case ? B.unsqueeze(-1) : B;
            check_inputs_solver(A, B_2d, left, api);
            const int64_t nrhs = B_2d.size(1);
            if (n == 0 || nrhs == 0) {
                return vector_case
                    ? Tensor::empty({n}, A.dtype(), A.device())
                    : empty_column_major({n, nrhs}, A.dtype(), A.device());
            }
            Tensor result;
            if (vector_case) {
                Storage storage(static_cast<size_t>(n) * elementSize(A.dtype()),
                                getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
                result = Tensor(make_intrusive<TensorImpl>(
                    std::move(storage), std::vector<int64_t>{n}, A.dtype()));
            } else {
                result = empty_column_major({n, nrhs}, A.dtype(), A.device());
            }
            const char trans = a_cm ? 'N' : 'T';
            int64_t err = 0;
            auto run_fast_solve = [&](auto tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                thread_local std::vector<char> tl_lu;
                std::vector<char> lu_fallback;
                const size_t lu_bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(T);
                T* lu_ptr = acquire_linalg_tls_bytes<T>(tl_lu, lu_fallback, lu_bytes);
                std::memcpy(lu_ptr, A.data_ptr<T>(), lu_bytes);

                T* res_ptr = result.data_ptr<T>();
                const T* b_src = B.data_ptr<T>();
                if (vector_case || b_cm) {
                    std::memcpy(res_ptr, b_src,
                                static_cast<size_t>(n) * static_cast<size_t>(nrhs) * sizeof(T));
                } else {
                    transpose_rm_to_cm(b_src, res_ptr, n, nrhs);
                }
#ifdef USE_MKL
                if constexpr (sizeof(MKL_INT) == sizeof(int32_t)) {
                    if (n <= INT32_MAX && nrhs <= INT32_MAX) {
                        thread_local std::vector<MKL_INT> tl_ipiv_m;
                        std::vector<MKL_INT> ipiv_m_fallback;
                        MKL_INT* ipiv = acquire_linalg_tls(tl_ipiv_m, ipiv_m_fallback,
                                                           static_cast<size_t>(n));
                        MKL_INT nn = static_cast<MKL_INT>(n);
                        MKL_INT nr = static_cast<MKL_INT>(nrhs);
                        MKL_INT info_m = 0;
                        if constexpr (std::is_same_v<T, float>) {
                            sgetrf_(&nn, &nn, lu_ptr, &nn, ipiv, &info_m);
                            if (info_m == 0) {
                                char tr = trans;
                                sgetrs_(&tr, &nn, &nr, lu_ptr, &nn, ipiv, res_ptr, &nn, &info_m);
                            }
                        } else {
                            dgetrf_(&nn, &nn, lu_ptr, &nn, ipiv, &info_m);
                            if (info_m == 0) {
                                char tr = trans;
                                dgetrs_(&tr, &nn, &nr, lu_ptr, &nn, ipiv, res_ptr, &nn, &info_m);
                            }
                        }
                        err = static_cast<int64_t>(info_m);
                        return;
                    }
                }
#endif
                thread_local std::vector<int64_t> tl_ipiv;
                std::vector<int64_t> ipiv_fallback;
                int64_t* ipiv = acquire_linalg_tls(tl_ipiv, ipiv_fallback,
                                                   static_cast<size_t>(n));
                err = lapack_getrf<T>(n, n, lu_ptr, n, ipiv);
                if (err == 0) {
                    (void)lapack_getrs<T>(trans, n, nrhs, lu_ptr, n, ipiv, res_ptr, n);
                }
            };
            if (A.dtype() == DType::Float32) run_fast_solve(static_cast<float*>(nullptr));
            else run_fast_solve(static_cast<double*>(nullptr));
            if (err != 0) {
                Tensor info = Tensor::empty({}, DType::Int32, A.device());
                info.data_ptr<int32_t>()[0] = static_cast<int32_t>(err);
                linalg_check_errors(info, api, true);
            }
            return result;
        }
    }
    auto values = linalg_solve_ex_internal_kernel(A, B, left, false);
    linalg_check_errors(std::get<3>(values), api, A.dim() == 2);
    return std::get<0>(values);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_solve_ex_internal_out_kernel(
        const Tensor& A, const Tensor& B, bool left, bool check_errors,
        Tensor& result, Tensor& LU, Tensor& pivots, Tensor& info) {
    auto values = linalg_solve_ex_internal_kernel(A, B, left, check_errors);
    write_linalg_output("linalg.solve_ex", std::get<0>(values), result);
    write_linalg_output("linalg.solve_ex", std::get<1>(values), LU);
    write_linalg_output("linalg.solve_ex", std::get<2>(values), pivots);
    write_linalg_output("linalg.solve_ex", std::get<3>(values), info);
    return {result, LU, pivots, info};
}

// linalg_solve_ex_out with result pre-filled with the identity).
std::tuple<Tensor, Tensor> linalg_inv_ex_kernel(const Tensor& A, bool check_errors) {
    // batch_shape_of here collapsed 2-D inputs to a 0-D scalar and made
    // linalg.inv reject its own RHS.
    Tensor identity = Tensor::empty(static_cast<std::vector<int64_t>>(A.shape()),
                                    A.dtype(), A.device());
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        auto* p = identity.data_ptr<T>();
        const int64_t n = A.size(-1);
        const int64_t ms = n * n;
        const int64_t bs = std::max<int64_t>(1, batch_count_of(A));
        for (int64_t b = 0; b < bs; ++b) {
            std::memset(p + b * ms, 0, sizeof(T) * ms);
            for (int64_t i = 0; i < n; ++i) p[b * ms + i * n + i] = T(1);
        }
    });
    auto [inv, info] = linalg_solve_ex_kernel(A, identity, /*left=*/true, false);
    if (check_errors) linalg_check_errors(info, "linalg.inv_ex", A.dim() == 2);
    return {inv, info};
}

// ------------------------------------------------------------------ potrf --

template <typename scalar_t>
void apply_cholesky(const Tensor& input, const Tensor& info, bool upper) {
    auto* input_data = input.data_ptr<scalar_t>();
    auto* info_data = info.data_ptr<int32_t>();
    const int64_t input_matrix_stride = matrix_stride_of(input);
    const int64_t batch_size = batch_count_of(input);
    const int64_t n = input.size(-2);
    const int64_t lda = std::max<int64_t>(1, n);
    for (int64_t i = 0; i < batch_size; ++i) {
        scalar_t* a = &input_data[i * input_matrix_stride];
        const char uplo = upper ? 'U' : 'L';
        int64_t err;
        err = lapack_potrf(uplo, n, a, lda);
        // (LAPACK leaves the input's untouched entries there).
        if (err == 0) {
            if (upper) {
                for (int64_t c = 0; c < n - 1; ++c) {
                    std::fill_n(a + c * n + (c + 1), n - 1 - c, scalar_t(0));
                }
            } else {
                for (int64_t c = 1; c < n; ++c) {
                    std::fill_n(a + c * n, c, scalar_t(0));
                }
            }
        }
        info_data[i] = static_cast<int32_t>(err);
    }
}

std::tuple<Tensor, Tensor> linalg_cholesky_ex_kernel(const Tensor& A, bool upper, bool check_errors) {
    const char* api = check_errors ? "linalg.cholesky_ex" : "linalg.cholesky";
    require_lapack(api);
    square_check_inputs(A, api);
    Tensor L = clone_batched_column_major(A);
    const auto batch = batch_shape_of(A);
    Tensor info = empty_info_like(A, batch);
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_cholesky<T>(L, info, upper);
    });
    if (check_errors) linalg_check_errors(info, api, A.dim() == 2);
    return {L, info};
}

// --------------------------------------------------------- triangular solve

Tensor linalg_solve_triangular_kernel(const Tensor& A, const Tensor& B,
                                      bool upper, bool left, bool unitriangular) {
    const char* api = "linalg.solve_triangular";
    require_lapack(api);
    check_is_matrix(A, api, "A");
    check_is_matrix(B, api, "B");
    if (A.device() != B.device()) {
        TP_THROW(DeviceMismatchError, api, ": A and B must be on the same device");
    }
    if (A.dtype() != B.dtype()) {
        TP_THROW(RuntimeError, api, ": A and B must have the same dtype, but got ",
                 scalarTypeName(A.dtype()), " and ", scalarTypeName(B.dtype()));
    }
    if (!(left ? A.size(-1) == B.size(-2) : A.size(-1) == B.size(-1))) {
        TP_THROW(RuntimeError, api, ": Incompatible shapes of A and B for the equation ",
                 left ? "AX = B" : "XA = B");
    }
    const auto batch = broadcast_batch(A, B);
    Tensor B_work = clone_batched_column_major(expand_to_batch(B, batch));
    Tensor A_work = clone_batched_column_major(expand_to_batch(A, batch));
    const char side = left ? 'L' : 'R';
    const char uplo = upper ? 'U' : 'L';
    const char diag = unitriangular ? 'U' : 'N';
    const int64_t bs = std::max<int64_t>(1, static_cast<int64_t>(std::accumulate(
                                            batch.begin(), batch.end(), int64_t{1},
                                            std::multiplies<int64_t>())));
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        auto* a = A_work.data_ptr<T>();
        auto* b = B_work.data_ptr<T>();
        const int64_t a_ms = matrix_stride_of(A_work);
        const int64_t b_ms = matrix_stride_of(B_work);
        // This allows to pass rectangular A and B when left = True.
        const int64_t m = left ? A.size(-1) : B.size(-2);
        const int64_t n = B.size(-1);
        const int64_t lda = std::max<int64_t>(1, A.size(-2));
        const int64_t ldb = std::max<int64_t>(1, B.size(-2));
        for (int64_t i = 0; i < bs; ++i) {
            int64_t info;
            info = lapack_trtrs(side, uplo, 'N', diag, m, n, &a[i * a_ms], lda,
                                &b[i * b_ms], ldb);
            (void)info;
        }
    });
    return B_work.contiguous();
}

// -------------------------------------------------------------- lu_solve ---

Tensor linalg_lu_solve_kernel(const Tensor& LU, const Tensor& pivots,
                              const Tensor& B, bool left, bool adjoint) {
    const char* api = "linalg.lu_solve";
    require_lapack(api);
    square_check_inputs(LU, api, "LU");
    if (B.dim() < 1) {
        TP_THROW(RuntimeError, api, ": B must have at least 1 dimension");
    }
    if (LU.device() != B.device()) {
        TP_THROW(DeviceMismatchError, api, ": LU and B must be on the same device");
    }
    if (LU.dtype() != B.dtype()) {
        TP_THROW(RuntimeError, api, ": LU and B must have the same dtype, but got ",
                 scalarTypeName(LU.dtype()), " and ", scalarTypeName(B.dtype()));
    }
    bool vector_case = B.dim() == 1;
    if (!vector_case && LU.dim() - 1 == B.dim()) {
        vector_case = true;
        for (int64_t i = 0; i < LU.dim() - 1; ++i) {
            if (LU.size(i) != B.size(i)) {
                vector_case = false;
                break;
            }
        }
    }
    Tensor B_2d = vector_case ? B.unsqueeze(-1) : B;
    if (pivots.dtype() != DType::Int32 || pivots.device() != LU.device()) {
        TP_THROW(RuntimeError, api, ": pivots must be Int32 on the same device as LU");
    }
    if (pivots.dim() < 1 || pivots.size(-1) != LU.size(-1)) {
        TP_THROW(RuntimeError, api, ": pivots must contain one entry per matrix column");
    }
    {
        const int64_t np = pivots.numel();
        const auto* pv = pivots.data_ptr<int32_t>();
        for (int64_t i = 0; i < np; ++i) {
            if (pv[i] <= 0) {
                TP_THROW(RuntimeError, "Pivots given to lu_solve must all be greater or equal to 1. "
                                       "Did you properly pass the result of lu_factor?");
            }
            if (pv[i] > LU.size(-2)) {
                TP_THROW(RuntimeError, "Pivots given to lu_solve must all be smaller or equal to LU.size(-2). "
                                       "Did you properly pass the result of lu_factor?");
            }
        }
    }
    if (!(left ? LU.size(-2) == B_2d.size(-2) : LU.size(-1) == B_2d.size(-1))) {
        TP_THROW(RuntimeError, api, ": Incompatible shapes of LU and B for the equation ",
                 left ? "AX = B" : "XA = B",
                 " (", LU.size(-2), "x", LU.size(-1), " and ",
                 B_2d.size(-2), "x", B_2d.size(-1), ")");
    }
    const auto batch = broadcast_batch(LU, B_2d);
    Tensor LU_work = clone_batched_column_major(expand_to_batch(LU, batch));
    std::vector<int64_t> piv_shape = batch;
    piv_shape.push_back(pivots.size(-1));
    Tensor piv_exp = pivots.expand(piv_shape).contiguous();
    const int64_t bs = std::max<int64_t>(1, static_cast<int64_t>(std::accumulate(
                                            batch.begin(), batch.end(), int64_t{1},
                                            std::multiplies<int64_t>())));
    // Effective getrs transposition:
    //   left,  !adj -> 'N' ; left,  adj -> 'T'
    //   !left, !adj -> X A = B <=> A^T X^T = B^T -> 'T' on the transposed RHS
    //   !left,  adj -> X A^T = B <=> A X^T = B^T -> 'N' on the transposed RHS
    const bool rhs_transposed = !left;
    Tensor work_cm;
    if (rhs_transposed) {
        // Logical (... , n, r) column-major copy of B^T.
        work_cm = clone_batched_column_major(
            expand_to_batch(B_2d, batch).conj().transpose(-2, -1));
    } else {
        work_cm = clone_batched_column_major(expand_to_batch(B_2d, batch));
    }
    const char trans = left
        ? (adjoint ? (isComplexType(LU.dtype()) ? 'C' : 'T') : 'N')
        : (adjoint ? 'N' : (isComplexType(LU.dtype()) ? 'C' : 'T'));
    run_linalg(LU.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const auto* piv = piv_exp.data_ptr<int32_t>();
        const int64_t piv_stride = pivots.size(-1);
        const int64_t lu_ms = matrix_stride_of(LU_work);
        const int64_t rhs_ms = matrix_stride_of(work_cm);
        for (int64_t i = 0; i < bs; ++i) {
            getrs_inplace<T>(trans, LU_work, i * lu_ms, &piv[i * piv_stride],
                             pivots.size(-1), work_cm, i * rhs_ms);
        }
    });
    if (rhs_transposed) {
        Tensor result = work_cm.contiguous().conj().transpose(-2, -1).contiguous();
        if (vector_case) result = result.squeeze(-1);
        return result;
    }
    Tensor result = work_cm.contiguous();
    if (vector_case) result = result.squeeze(-1);
    return result;
}

// ------------------------------------------------------------------ syevd --

template <typename scalar_t>
void apply_syevd(const Tensor& vectors, const Tensor& values, int32_t* infos_data,
                 bool upper, bool compute_eigenvectors) {
    using value_t = typename LinalgScalarTraits<scalar_t>::value_type;
    constexpr bool is_float = std::is_same_v<scalar_t, float>;
    constexpr bool is_double = std::is_same_v<scalar_t, double>;
    const char uplo = upper ? 'U' : 'L';
    const char jobz = compute_eigenvectors ? 'V' : 'N';
    auto* vectors_data = vectors.data_ptr<scalar_t>();
    auto* values_data = values.data_ptr<value_t>();
    const int64_t vectors_stride = matrix_stride_of(vectors);
    const int64_t values_stride = values.size(-1);
    const int64_t batch_size = batch_count_of(vectors);
    const int64_t n = vectors.size(-1);
    const int64_t lda = std::max<int64_t>(1, n);
    if (batch_size == 0) return;

#ifdef USE_MKL
    // For single small matrices (n <= 192), MKL divide-and-conquer OpenMP
    // barriers inside tiny subproblems add ~200-350us overhead vs 1 thread.
    struct ScopedMklSingleThread {
        bool active;
        int prev;
        explicit ScopedMklSingleThread(bool enable)
            : active(enable), prev(enable ? MKL_Set_Num_Threads_Local(1) : 0) {}
        ~ScopedMklSingleThread() {
            if (active) MKL_Set_Num_Threads_Local(prev);
        }
    } mkl_pin_guard(batch_size == 1 && n <= 192);

    // Direct MKL ssyevd_/dsyevd_ fast path: caches queried (lwork, liwork) in
    // TLS per (n, jobz, uplo) and uses native MKL_INT iwork TLS directly,
    // bypassing both the per-call workspace query and Lapack.cpp's int64->MKL_INT
    // SmallMklIntBuf conversion/copy overhead.
    if constexpr (is_float || is_double) {
        if (n > 0 && n <= std::numeric_limits<MKL_INT>::max()) {
            const MKL_INT nn = static_cast<MKL_INT>(n);
            const MKL_INT lda_mkl = static_cast<MKL_INT>(lda);
            char jobz_c = jobz;
            char uplo_c = uplo;
            struct SyevdLworkCache {
                int64_t n = 0;
                char jobz = 0;
                char uplo = 0;
                MKL_INT lwork = 0;
                MKL_INT liwork = 0;
            };
            thread_local SyevdLworkCache tl_lwork;
            bool lwork_ok = (tl_lwork.n == n && tl_lwork.jobz == jobz && tl_lwork.uplo == uplo);
            if (!lwork_ok) {
                scalar_t wq = scalar_t(0);
                MKL_INT iwq = 0;
                MKL_INT lq = -1;
                MKL_INT qinfo = 0;
                scalar_t dummy_a = scalar_t(0);
                value_t dummy_w = value_t(0);
                if constexpr (is_float) {
                    ssyevd_(&jobz_c, &uplo_c, &nn, &dummy_a, &lda_mkl, &dummy_w,
                            &wq, &lq, &iwq, &lq, &qinfo);
                } else {
                    dsyevd_(&jobz_c, &uplo_c, &nn, &dummy_a, &lda_mkl, &dummy_w,
                            &wq, &lq, &iwq, &lq, &qinfo);
                }
                const double wq_d = static_cast<double>(wq);
                if (qinfo == 0 && wq_d >= 1.0 &&
                    wq_d <= static_cast<double>(std::numeric_limits<MKL_INT>::max()) &&
                    iwq >= 1) {
                    tl_lwork.n = n;
                    tl_lwork.jobz = jobz;
                    tl_lwork.uplo = uplo;
                    tl_lwork.lwork = static_cast<MKL_INT>(wq);
                    tl_lwork.liwork = iwq;
                    lwork_ok = true;
                }
            }
            if (lwork_ok) {
                MKL_INT lwork_mkl = tl_lwork.lwork;
                MKL_INT liwork_mkl = tl_lwork.liwork;
                thread_local std::vector<char> tl_work;
                std::vector<char> work_fallback;
                const size_t work_bytes = static_cast<size_t>(lwork_mkl) * sizeof(scalar_t);
                auto* work_ptr = acquire_linalg_tls_bytes<scalar_t>(tl_work, work_fallback, work_bytes);
                thread_local std::vector<MKL_INT> tl_iwork_mkl;
                std::vector<MKL_INT> iwork_fallback;
                MKL_INT* iwork_ptr = acquire_linalg_tls(tl_iwork_mkl, iwork_fallback, static_cast<size_t>(liwork_mkl));

                for (int64_t i = 0; i < batch_size; ++i) {
                    scalar_t* v = &vectors_data[i * vectors_stride];
                    value_t* w = &values_data[i * values_stride];
                    MKL_INT mkl_info = 0;
                    if constexpr (is_float) {
                        ssyevd_(&jobz_c, &uplo_c, &nn, v, &lda_mkl, w,
                                work_ptr, &lwork_mkl, iwork_ptr, &liwork_mkl, &mkl_info);
                    } else {
                        dsyevd_(&jobz_c, &uplo_c, &nn, v, &lda_mkl, w,
                                work_ptr, &lwork_mkl, iwork_ptr, &liwork_mkl, &mkl_info);
                    }
                    infos_data[i] = static_cast<int32_t>(mkl_info);
                    if (mkl_info != 0) break;
                }
                return;
            }
        }
    }
#endif

    int64_t lwork = -1;
    int64_t lrwork = -1;
    int64_t liwork = -1;
    scalar_t work_q = scalar_t(0);
    value_t rwork_q = value_t(0);
    int64_t iwork_q = 0;
    if constexpr (is_float) {
        lapack_ssyevd(jobz, uplo, n, vectors_data, lda, values_data,
                      &work_q, lwork, &iwork_q, liwork);
    } else if constexpr (is_double) {
        lapack_dsyevd(jobz, uplo, n, vectors_data, lda, values_data,
                      &work_q, lwork, &iwork_q, liwork);
    } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
        lapack_cheevd(jobz, uplo, n, vectors_data, lda, values_data, &work_q,
                      lwork, &rwork_q, lrwork, &iwork_q, liwork);
    } else {
        lapack_zheevd(jobz, uplo, n, vectors_data, lda, values_data, &work_q,
                      lwork, &rwork_q, lrwork, &iwork_q, liwork);
    }
    if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q.real()));
        lrwork = std::max<int64_t>(1, static_cast<int64_t>(rwork_q));
    } else {
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_q));
    }
    liwork = std::max<int64_t>(1, iwork_q);
    thread_local std::vector<char> tl_work;
    std::vector<char> work_fallback;
    const size_t work_bytes = static_cast<size_t>(lwork) * sizeof(scalar_t);
    auto* work_ptr = acquire_linalg_tls_bytes<scalar_t>(tl_work, work_fallback, work_bytes);
    thread_local std::vector<char> tl_rwork;
    std::vector<char> rwork_fallback;
    value_t* rwork_ptr = nullptr;
    if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
        const size_t rwork_bytes = static_cast<size_t>(lrwork) * sizeof(value_t);
        rwork_ptr = acquire_linalg_tls_bytes<value_t>(tl_rwork, rwork_fallback, rwork_bytes);
    }
    thread_local std::vector<int64_t> tl_iwork;
    std::vector<int64_t> iwork_fallback;
    int64_t* iwork_ptr = acquire_linalg_tls(tl_iwork, iwork_fallback, static_cast<size_t>(liwork));

    for (int64_t i = 0; i < batch_size; ++i) {
        scalar_t* v = &vectors_data[i * vectors_stride];
        value_t* w = &values_data[i * values_stride];
        int64_t err;
        if constexpr (is_float) {
            err = lapack_ssyevd(jobz, uplo, n, v, lda, w, work_ptr, lwork,
                                iwork_ptr, liwork);
        } else if constexpr (is_double) {
            err = lapack_dsyevd(jobz, uplo, n, v, lda, w, work_ptr, lwork,
                                iwork_ptr, liwork);
        } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
            err = lapack_cheevd(jobz, uplo, n, v, lda, w, work_ptr, lwork,
                                rwork_ptr, lrwork, iwork_ptr, liwork);
        } else {
            err = lapack_zheevd(jobz, uplo, n, v, lda, w, work_ptr, lwork,
                                rwork_ptr, lrwork, iwork_ptr, liwork);
        }
        infos_data[i] = static_cast<int32_t>(err);
        if (err != 0) break;
    }
}

std::tuple<Tensor, Tensor> eigh_impl(const Tensor& A, bool upper, bool compute_eigenvectors) {
    require_lapack("linalg.eigh");
    square_check_inputs(A, "linalg.eigh");
    const int64_t n = A.size(-1);

    // Zero-transpose fast path for contiguous row-major 2D real symmetric
    // matrices: row-major bytes of A interpreted column-major are B = A^T, so
    // B's flipped triangle (!upper) contains the exact same symmetric matrix S
    // as A's requested triangle (upper). LAPACK overwrites B in place with S's
    // column-major eigenvectors {1, n}, avoiding both the O(n^2) transpose and
    // Tensor::empty / info-tensor allocation overhead.
    if (A.dim() == 2 && n > 0 && A.device().type() == DeviceType::CPU &&
        (A.dtype() == DType::Float32 || A.dtype() == DType::Float64) &&
        A.is_contiguous() && !A.unsafeGetTensorImpl()->storage().is_negated()) {
        const size_t esz = elementSize(A.dtype());
        const size_t mat_bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * esz;
        Storage vec_st(mat_bytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        std::memcpy(vec_st.data(), A.data_ptr(), mat_bytes);
        Tensor vectors(make_intrusive<TensorImpl>(
            std::move(vec_st), std::vector<int64_t>{n, n}, std::vector<int64_t>{1, n}, A.dtype()));
        Storage val_st(static_cast<size_t>(n) * esz, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        Tensor values(make_intrusive<TensorImpl>(
            std::move(val_st), std::vector<int64_t>{n}, A.dtype()));
        int32_t single_info = 0;
        if (A.dtype() == DType::Float32) {
            apply_syevd<float>(vectors, values, &single_info, !upper, compute_eigenvectors);
        } else {
            apply_syevd<double>(vectors, values, &single_info, !upper, compute_eigenvectors);
        }
        if (single_info != 0) {
            Tensor info = empty_info_like(A, {});
            info.data_ptr<int32_t>()[0] = single_info;
            linalg_check_errors(info, "linalg.eigh", true);
        }
        return {std::move(values), std::move(vectors)};
    }

    Tensor vectors = clone_batched_column_major(A);
    const auto batch = batch_shape_of(A);
    Tensor values = Tensor::empty(
        batch.empty() ? std::vector<int64_t>{n}
                      : cat_batch(batch, std::vector<int64_t>{n}),
        toRealValueType(A.dtype()), A.device());
    Tensor info = empty_info_like(A, batch);
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_syevd<T>(vectors, values, info.data_ptr<int32_t>(), upper, compute_eigenvectors);
    });
    linalg_check_errors(info, "linalg.eigh", A.dim() == 2);
    return {values, vectors};
}

std::tuple<Tensor, Tensor> linalg_eigh_internal_kernel(const Tensor& A,
                                                       const std::string& UPLO,
                                                       bool compute_v) {
    if (UPLO != "U" && UPLO != "L") {
        TP_THROW(RuntimeError, "linalg.eigh: UPLO argument must be 'U' or 'L', got ", UPLO);
    }
    return eigh_impl(A, UPLO == "U", compute_v);
}

// Public entries: schema passes UPLO as a string.
std::tuple<Tensor, Tensor> linalg_eigh_internal_out_kernel(
        const Tensor& A, const std::string& UPLO, bool compute_v, Tensor& values,
        Tensor& vectors) {
    auto result = linalg_eigh_internal_kernel(A, UPLO, compute_v);
    write_linalg_output("linalg.eigh", std::get<0>(result), values);
    write_linalg_output("linalg.eigh", std::get<1>(result), vectors);
    return {values, vectors};
}

std::tuple<Tensor, Tensor> linalg_eigh_eigvals_out_kernel(
        const Tensor& A, const std::string& UPLO, Tensor& values, Tensor& vectors) {
    return linalg_eigh_internal_out_kernel(A, UPLO, true, values, vectors);
}

Tensor& linalg_eigvalsh_out_kernel(const Tensor& A, const std::string& UPLO,
                                   Tensor& out) {
    auto result = linalg_eigh_internal_kernel(A, UPLO, false);
    write_linalg_output("linalg.eigvalsh", std::get<0>(result), out);
    return out;
}

// ------------------------------------------------------------------- geev --

template <typename scalar_t>
void apply_geev(const Tensor& input, const Tensor& wr, const Tensor& wi,
                const Tensor& rvectors, const Tensor& infos, bool compute_eigenvectors) {
    constexpr bool is_float = std::is_same_v<scalar_t, float>;
    auto* a_data = input.data_ptr<scalar_t>();
    auto* wr_data = wr.data_ptr<scalar_t>();
    auto* wi_data = wi.data_ptr<scalar_t>();
    auto* vr_data = compute_eigenvectors ? rvectors.data_ptr<scalar_t>() : nullptr;
    auto* infos_data = infos.data_ptr<int32_t>();
    const char jobvl = 'N';  // only right eigenvectors are computed
    const char jobvr = compute_eigenvectors ? 'V' : 'N';
    const int64_t n = input.size(-1);
    const int64_t lda = std::max<int64_t>(1, n);
    const int64_t ldvr = compute_eigenvectors ? lda : 1;
    const int64_t input_matrix_stride = matrix_stride_of(input);

    std::vector<scalar_t> work(1);
    int64_t info_q = 0;
    if constexpr (is_float) {
        lapack_sgeev(jobvl, jobvr, n, a_data, lda, wr_data, wi_data, nullptr, 1,
                     vr_data, ldvr, work.data(), -1);
    } else {
        lapack_dgeev(jobvl, jobvr, n, a_data, lda, wr_data, wi_data, nullptr, 1,
                     vr_data, ldvr, work.data(), -1);
    }
    int64_t lwork = std::max<int64_t>(1, static_cast<int64_t>(work[0]));
    work.resize(lwork);

    const int64_t batch_size = batch_count_of(input);
    for (int64_t i = 0; i < batch_size; ++i) {
        scalar_t* a = &a_data[i * input_matrix_stride];
        scalar_t* w_r = &wr_data[i * n];
        scalar_t* w_i = &wi_data[i * n];
        scalar_t* vr = compute_eigenvectors ? &vr_data[i * input_matrix_stride] : nullptr;
        int64_t err;
        if constexpr (is_float) {
            err = lapack_sgeev(jobvl, jobvr, n, a, lda, w_r, w_i, nullptr, 1, vr,
                               ldvr, work.data(), lwork);
        } else {
            err = lapack_dgeev(jobvl, jobvr, n, a, lda, w_r, w_i, nullptr, 1, vr,
                               ldvr, work.data(), lwork);
        }
        infos_data[i] = static_cast<int32_t>(err);
    }
}

template <typename scalar_t>
void apply_geev_complex(const Tensor& input, const Tensor& values,
                        const Tensor& vectors, const Tensor& infos,
                        bool compute_eigenvectors) {
    using value_t = typename LinalgScalarTraits<scalar_t>::value_type;
    auto* a_data = input.data_ptr<scalar_t>();
    auto* w_data = values.data_ptr<scalar_t>();
    auto* v_data = compute_eigenvectors ? vectors.data_ptr<scalar_t>() : nullptr;
    auto* infos_data = infos.data_ptr<int32_t>();
    const char jobvl = 'N';
    const char jobvr = compute_eigenvectors ? 'V' : 'N';
    const int64_t n = input.size(-1);
    const int64_t lda = std::max<int64_t>(1, n);
    const int64_t ldvr = compute_eigenvectors ? lda : 1;
    const int64_t matrix_stride = matrix_stride_of(input);
    std::vector<scalar_t> work(1);
    std::vector<value_t> rwork(static_cast<size_t>(std::max<int64_t>(1, 2 * n)));
    int64_t lwork = -1;
    if constexpr (std::is_same_v<scalar_t, complex<float>>) {
        lapack_cgeev(jobvl, jobvr, n, a_data, lda, w_data, nullptr, 1, v_data,
                     ldvr, work.data(), lwork, rwork.data());
    } else {
        lapack_zgeev(jobvl, jobvr, n, a_data, lda, w_data, nullptr, 1, v_data,
                     ldvr, work.data(), lwork, rwork.data());
    }
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work[0].real()));
    work.resize(static_cast<size_t>(lwork));

    const int64_t batch_size = batch_count_of(input);
    for (int64_t i = 0; i < batch_size; ++i) {
        scalar_t* a = &a_data[i * matrix_stride];
        scalar_t* w = &w_data[i * n];
        scalar_t* v = compute_eigenvectors ? &v_data[i * matrix_stride] : nullptr;
        int64_t err;
        if constexpr (std::is_same_v<scalar_t, complex<float>>) {
            err = lapack_cgeev(jobvl, jobvr, n, a, lda, w, nullptr, 1, v, ldvr,
                               work.data(), lwork, rwork.data());
        } else {
            err = lapack_zgeev(jobvl, jobvr, n, a, lda, w, nullptr, 1, v, ldvr,
                               work.data(), lwork, rwork.data());
        }
        infos_data[i] = static_cast<int32_t>(err);
    }
}

// Real-input GEEV stores conjugate pairs in adjacent real columns.
template <typename scalar_t, typename cplx_t>
void make_complex_eigenvectors(const Tensor& result, const Tensor& complex_values,
                               const Tensor& real_vectors) {
    const int64_t batch_size = batch_count_of(real_vectors);
    const int64_t n = real_vectors.size(-1);
    const int64_t matrix_stride = matrix_stride_of(real_vectors);
    auto* res = result.data_ptr<cplx_t>();
    const auto* vecs = real_vectors.data_ptr<scalar_t>();
    const auto* vals = complex_values.data_ptr<cplx_t>();
    for (int64_t b = 0; b < batch_size; ++b) {
        const scalar_t* v = &vecs[b * matrix_stride];
        cplx_t* r = &res[b * matrix_stride];
        const cplx_t* ev = &vals[b * n];
        for (int64_t j = 0; j < n; ++j) {
            if (ev[j].imag() == scalar_t(0)) {
                for (int64_t i = 0; i < n; ++i)
                    r[j * n + i] = cplx_t(v[j * n + i], scalar_t(0));
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    r[j * n + i] = cplx_t(v[j * n + i], v[(j + 1) * n + i]);
                    r[(j + 1) * n + i] = cplx_t(v[j * n + i], -v[(j + 1) * n + i]);
                }
                ++j;
            }
        }
    }
}

std::tuple<Tensor, Tensor> eig_impl(const Tensor& A, bool compute_eigenvectors) {
    require_lapack("linalg.eig");
    square_check_inputs(A, "linalg.eig");
    const bool is_float_input = A.dtype() == DType::Float32;
    Tensor input = clone_batched_column_major(A);
    const auto batch = batch_shape_of(A);
    const int64_t n = A.size(-1);
    if (isComplexType(A.dtype())) {
        Tensor values = Tensor::empty(repeat_batch(batch, n), A.dtype(), A.device());
        Tensor eigvecs;
        if (compute_eigenvectors) {
            eigvecs = empty_column_major(cat_batch(batch, {n, n}), A.dtype(), A.device());
        }
        Tensor info = empty_info_like(A, batch);
        run_linalg_complex(A.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            apply_geev_complex<T>(input, values, eigvecs, info, compute_eigenvectors);
        });
        linalg_check_errors(info, "linalg.eig", A.dim() == 2);
        return {values.contiguous(), compute_eigenvectors ? eigvecs.contiguous() : eigvecs};
    }
    Tensor wr = Tensor::empty(repeat_batch(batch, n), A.dtype(), A.device());
    Tensor wi = Tensor::empty(repeat_batch(batch, n), A.dtype(), A.device());
    Tensor rvectors;
    if (compute_eigenvectors) {
        // Logical shape (..., n, n): batch_shape_of collapses a 2-D input to
        // an empty vector, and empty_column_major indexes shape[-2] — build
        // the full shape explicitly.
        std::vector<int64_t> vshape = batch;
        vshape.push_back(n);
        vshape.push_back(n);
        rvectors = empty_column_major(vshape, A.dtype(), A.device());
    }
    Tensor info = empty_info_like(A, batch);
    run_real(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_geev<T>(input, wr, wi, rvectors, info, compute_eigenvectors);
    });

    // Complex outputs: cfloat/cdouble matching the input precision.
    const DType cdtype = is_float_input ? DType::ComplexFloat : DType::ComplexDouble;
    Tensor values = Tensor::empty(repeat_batch(batch, n), cdtype, A.device());
    Tensor eigvecs;
    if (compute_eigenvectors) {
        std::vector<int64_t> cshape = batch;
        cshape.push_back(n);
        cshape.push_back(n);
        eigvecs = empty_column_major(cshape, cdtype, A.device());
    }
    pack_complex_outputs(is_float_input, wr, wi, rvectors, values, eigvecs,
                         compute_eigenvectors);
    linalg_check_errors(info, "linalg.eig", A.dim() == 2);
    return {values.contiguous(), compute_eigenvectors ? eigvecs.contiguous() : eigvecs};
}

std::tuple<Tensor, Tensor> linalg_eig_kernel(const Tensor& A) {
    return eig_impl(A, true);
}

Tensor linalg_eigvals_kernel(const Tensor& A) {
    return std::get<0>(eig_impl(A, false));
}

std::tuple<Tensor, Tensor> linalg_eig_out_kernel(const Tensor& A,
                                                 Tensor& values,
                                                 Tensor& vectors) {
    auto result = linalg_eig_kernel(A);
    write_linalg_output("linalg.eig", std::get<0>(result), values);
    write_linalg_output("linalg.eig", std::get<1>(result), vectors);
    return {values, vectors};
}

Tensor& linalg_eigvals_out_kernel(const Tensor& A, Tensor& values) {
    write_linalg_output("linalg.eigvals", linalg_eigvals_kernel(A), values);
    return values;
}

// ------------------------------------------------------------------- gesdd --

#ifdef USE_MKL
// Fast real square SVD for medium single matrices (64 <= n <= 224) under MKL:
// runs bidiagonal reduction (gebrd) and divide-and-conquer (bdsdc) on 1 MKL
// thread for n <= 192 (eliminating libgomp barrier stalls on small Householder
// panels and tiny D&C subproblems while using queried optimal block workspace),
// then applies Q_B to column slices of U and P_B^T to row slices of Vh
// concurrently in ONE parallel_for (64B-aligned boundaries avoid false sharing).
// Accepts a contiguous row-major or column-major input tensor directly and
// Fast square SVD via ?gebrd + ?bdsdc + parallel ?ormbr (U and Vh concurrent).
// When transposed_rm is true (A_in is row-major contiguous, U and Vh are
// row-major contiguous), A_in's bytes are already column-major A^T, so we copy
// A_in with zero transpose, factor A^T = U_t * S * Vh_t writing U_t into Vh
// and Vh_t into U, and return contiguous row-major U = Vh_t^T, Vh = U_t^T.
template <typename T>
bool apply_svd_fast_square_mkl(const Tensor& A_in, const Tensor& U,
                               const Tensor& S, const Tensor& Vh,
                               bool transposed_rm = false) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    const int64_t n = A_in.size(-1);
    const bool in_rm = A_in.is_contiguous();
    const bool in_cm = (A_in.stride(-2) == 1 && A_in.stride(-1) == n);
    if (A_in.size(-2) != n ||
        A_in.unsafeGetTensorImpl()->storage().is_negated()) return false;
    if (transposed_rm) {
        if (!in_rm || !U.is_contiguous() || !Vh.is_contiguous()) return false;
    } else {
        if ((!in_rm && !in_cm) ||
            U.stride(-2) != 1 || Vh.stride(-2) != 1 ||
            U.stride(-1) != n || Vh.stride(-1) != n) return false;
    }
    const T* src_data = A_in.data_ptr<T>();
    // In transposed_rm mode we factor A^T = U_t * S * Vh_t:
    //   u_lapack  (= U_t,  col-major) lives in Vh's buffer -> row-major U_t^T = Vh
    //   vh_lapack (= Vh_t, col-major) lives in U's  buffer -> row-major Vh_t^T = U
    T* u_data = transposed_rm ? Vh.data_ptr<T>() : U.data_ptr<T>();
    T* s_data = S.data_ptr<T>();
    T* vh_data = transposed_rm ? U.data_ptr<T>() : Vh.data_ptr<T>();

    // Range/finiteness pre-check before touching scratch buffers: delegate
    // NaN, Inf, or extreme-exponent matrices to sgesdd/dgesdd so LAPACK
    // handles scaling and error codes identically.
    T anrm = T(0);
    const int64_t n2 = n * n;
    if constexpr (std::is_same_v<T, float>) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (linalg_has_avx2()) {
            if (!max_abs_and_finite_f32_avx2(src_data, n2, anrm)) return false;
        } else
#endif
        {
            for (int64_t i = 0; i < n2; ++i) {
                const T v = std::abs(src_data[i]);
                if (!std::isfinite(v)) return false;
                if (v > anrm) anrm = v;
            }
        }
    } else {
        for (int64_t i = 0; i < n2; ++i) {
            const T v = std::abs(src_data[i]);
            if (!std::isfinite(v)) return false;
            if (v > anrm) anrm = v;
        }
    }
    if (anrm == T(0)) {
        std::memset(s_data, 0, static_cast<size_t>(n) * sizeof(T));
        std::memset(u_data, 0, static_cast<size_t>(n2) * sizeof(T));
        std::memset(vh_data, 0, static_cast<size_t>(n2) * sizeof(T));
        for (int64_t i = 0; i < n; ++i) {
            u_data[i * n + i] = T(1);
            vh_data[i * n + i] = T(1);
        }
        return true;
    }
    constexpr T kSml = std::is_same_v<T, float> ? static_cast<T>(1e-10) : static_cast<T>(1e-100);
    constexpr T kBig = std::is_same_v<T, float> ? static_cast<T>(1e10) : static_cast<T>(1e100);
    if (anrm < kSml || anrm > kBig) return false;

    const MKL_INT nn = static_cast<MKL_INT>(n);
    MKL_INT info = 0;

    // Cache queried optimal ?gebrd / ?ormbr workspace sizes for this (n, T).
    struct SvdLworkCache {
        int64_t n = 0;
        MKL_INT lw_brd = 0;
        MKL_INT lw_orm = 0;
    };
    thread_local SvdLworkCache tl_lwork;
    if (tl_lwork.n != n) {
        T brd_wq = T(0), orm_wq = T(0), dummy = T(0);
        MKL_INT lq = -1;
        char vq = 'Q', sL = 'L', trN = 'N';
        if constexpr (std::is_same_v<T, float>) {
            sgebrd_(&nn, &nn, &dummy, &nn, &dummy, &dummy, &dummy, &dummy, &brd_wq, &lq, &info);
            sormbr_(&vq, &sL, &trN, &nn, &nn, &nn, &dummy, &nn, &dummy, &dummy, &nn, &orm_wq, &lq, &info);
        } else {
            dgebrd_(&nn, &nn, &dummy, &nn, &dummy, &dummy, &dummy, &dummy, &brd_wq, &lq, &info);
            dormbr_(&vq, &sL, &trN, &nn, &nn, &nn, &dummy, &nn, &dummy, &dummy, &nn, &orm_wq, &lq, &info);
        }
        tl_lwork.n = n;
        tl_lwork.lw_brd = std::max<MKL_INT>(static_cast<MKL_INT>(2 * n * 32),
                                            static_cast<MKL_INT>(brd_wq));
        tl_lwork.lw_orm = std::max<MKL_INT>(static_cast<MKL_INT>(n * 64),
                                            static_cast<MKL_INT>(orm_wq));
    }
    const MKL_INT lw_brd = tl_lwork.lw_brd;
    const MKL_INT lw_orm = tl_lwork.lw_orm;
    const size_t seq_work_elems = static_cast<size_t>(std::max<int64_t>(4 * n * n + 4 * n, lw_brd));

    thread_local std::vector<char> tl_a_work;
    thread_local std::vector<char> tl_seq_work;
    thread_local std::vector<char> tl_aux; // e[n], tauq[n], taup[n]
    thread_local std::vector<MKL_INT> tl_iwork;
    std::vector<char> a_work_fallback;
    std::vector<char> seq_work_fallback;
    std::vector<char> aux_fallback;
    std::vector<MKL_INT> iwork_fallback;
    T* a_data = acquire_linalg_tls_bytes<T>(tl_a_work, a_work_fallback, static_cast<size_t>(n2) * sizeof(T));
    T* work = acquire_linalg_tls_bytes<T>(tl_seq_work, seq_work_fallback, seq_work_elems * sizeof(T));
    T* e = acquire_linalg_tls_bytes<T>(tl_aux, aux_fallback, static_cast<size_t>(3 * n) * sizeof(T));
    MKL_INT* iwork = acquire_linalg_tls(tl_iwork, iwork_fallback, static_cast<size_t>(8 * n));
    T* tauq = e + n;
    T* taup = tauq + n;

    if (transposed_rm || in_cm) {
        std::memcpy(a_data, src_data, static_cast<size_t>(n2) * sizeof(T));
    } else {
        transpose_rm_to_cm(src_data, a_data, n, n);
    }

    const int64_t nthreads = get_num_threads();
    {
        // Let ?gebrd use multi-threaded MKL on 2-4 threads for n >= 96 (beats
        // 1-thread ?gebrd by ~4.5% at 128x128 on 2 cores), while pinning
        // ?bdsdc to 1 thread for n <= 192 where small D&C barriers dominate.
        const bool pin_brd = (n < 96 || nthreads > 4);
        const bool pin_dc = (n <= 192);
        const int prev_brd = pin_brd ? MKL_Set_Num_Threads_Local(1) : 0;
        if constexpr (std::is_same_v<T, float>) {
            sgebrd_(&nn, &nn, a_data, &nn, s_data, e, tauq, taup, work, &lw_brd, &info);
        } else {
            dgebrd_(&nn, &nn, a_data, &nn, s_data, e, tauq, taup, work, &lw_brd, &info);
        }
        if (pin_brd && !pin_dc) MKL_Set_Num_Threads_Local(prev_brd);
        if (info == 0) {
            const int prev_dc = (!pin_brd && pin_dc) ? MKL_Set_Num_Threads_Local(1) : prev_brd;
            char uplo = 'U', compq = 'I';
            T q_dummy = T(0);
            MKL_INT iq_dummy = 0;
            if constexpr (std::is_same_v<T, float>) {
                sbdsdc_(&uplo, &compq, &nn, s_data, e, u_data, &nn, vh_data, &nn,
                        &q_dummy, &iq_dummy, work, iwork, &info);
            } else {
                dbdsdc_(&uplo, &compq, &nn, s_data, e, u_data, &nn, vh_data, &nn,
                        &q_dummy, &iq_dummy, work, iwork, &info);
            }
            if (pin_dc) MKL_Set_Num_Threads_Local(prev_dc);
        } else if (pin_brd && pin_dc) {
            MKL_Set_Num_Threads_Local(prev_brd);
        }
        if (info != 0) return false;
    }

    const int64_t max_tasks = std::min<int64_t>(nthreads, 8);
    const int64_t align_blk = std::is_same_v<T, float> ? 16 : 8; // 64B cache line
    const int64_t max_slices = std::max<int64_t>(1, n / (2 * align_blk));
    const int64_t n_u = std::min<int64_t>(std::max<int64_t>(1, max_tasks / 2), max_slices);
    const int64_t n_v = std::min<int64_t>(std::max<int64_t>(1, max_tasks - n_u), max_slices);
    const int64_t total_tasks = n_u + n_v;
    auto split_bound = [&](int64_t idx, int64_t count) -> int64_t {
        if (idx <= 0) return 0;
        if (idx >= count) return n;
        const int64_t raw = (n * idx) / count;
        return std::min<int64_t>(n, ((raw + align_blk - 1) / align_blk) * align_blk);
    };

    std::atomic<int64_t> par_err{0};
    parallel_for(0, total_tasks, 1, [&](int64_t tb, int64_t te) {
        LinalgMklOneThreadGuard guard;
        thread_local std::vector<char> tl_orm_work;
        std::vector<char> orm_work_fallback;
        const size_t need_bytes = static_cast<size_t>(lw_orm) * sizeof(T);
        T* lwk = acquire_linalg_tls_bytes<T>(tl_orm_work, orm_work_fallback, need_bytes);
        for (int64_t t = tb; t < te; ++t) {
            MKL_INT linfo = 0;
            if (t < n_u) {
                const int64_t c0 = split_bound(t, n_u);
                const int64_t c1 = split_bound(t + 1, n_u);
                if (c0 >= c1) continue;
                const MKL_INT cols = static_cast<MKL_INT>(c1 - c0);
                char vq = 'Q', sL = 'L', trN = 'N';
                if constexpr (std::is_same_v<T, float>) {
                    sormbr_(&vq, &sL, &trN, &nn, &cols, &nn, a_data, &nn, tauq,
                            u_data + c0 * n, &nn, lwk, &lw_orm, &linfo);
                } else {
                    dormbr_(&vq, &sL, &trN, &nn, &cols, &nn, a_data, &nn, tauq,
                            u_data + c0 * n, &nn, lwk, &lw_orm, &linfo);
                }
            } else {
                const int64_t vi = t - n_u;
                const int64_t r0 = split_bound(vi, n_v);
                const int64_t r1 = split_bound(vi + 1, n_v);
                if (r0 >= r1) continue;
                const MKL_INT rows = static_cast<MKL_INT>(r1 - r0);
                char vp = 'P', sR = 'R', trT = 'T';
                if constexpr (std::is_same_v<T, float>) {
                    sormbr_(&vp, &sR, &trT, &rows, &nn, &nn, a_data, &nn, taup,
                            vh_data + r0, &nn, lwk, &lw_orm, &linfo);
                } else {
                    dormbr_(&vp, &sR, &trT, &rows, &nn, &nn, a_data, &nn, taup,
                            vh_data + r0, &nn, lwk, &lw_orm, &linfo);
                }
            }
            if (linfo != 0) par_err.store(linfo, std::memory_order_relaxed);
        }
    });
    return par_err.load(std::memory_order_relaxed) == 0;
}
#endif

template <typename scalar_t>
void apply_svd(const Tensor& A, bool full_matrices, bool compute_uv,
               const Tensor& U, const Tensor& S, const Tensor& Vh,
               int32_t* info_data) {
    using value_t = typename LinalgScalarTraits<scalar_t>::value_type;
    constexpr bool is_float = std::is_same_v<scalar_t, float>;
    constexpr bool is_double = std::is_same_v<scalar_t, double>;
    auto* a_data = A.data_ptr<scalar_t>();
    auto* u_data = compute_uv ? U.data_ptr<scalar_t>() : nullptr;
    auto* s_data = S.data_ptr<value_t>();
    auto* vh_data = compute_uv ? Vh.data_ptr<scalar_t>() : nullptr;
    const int64_t a_stride = matrix_stride_of(A);
    const int64_t s_stride = S.size(-1);
    const int64_t u_stride = compute_uv ? matrix_stride_of(U) : 1;
    const int64_t vh_stride = compute_uv ? matrix_stride_of(Vh) : 1;
    const int64_t batch_size = batch_count_of(A);
    const char jobz = compute_uv ? (full_matrices ? 'A' : 'S') : 'N';
    const int64_t m = A.size(-2);
    const int64_t n = A.size(-1);
    const int64_t k = std::min(m, n);
    const int64_t lda = A.stride(-1);
    const int64_t ldu = compute_uv ? U.stride(-1) : 1;
    const int64_t ldvh = compute_uv ? Vh.stride(-1) : 1;

    auto query_lwork = [&](int64_t* iwork_ptr, value_t* rwork_ptr) -> int64_t {
        int64_t lwork_q = -1;
        scalar_t work_q = scalar_t(0);
        if constexpr (is_float) {
            lapack_sgesdd(jobz, m, n, a_data, lda, s_data, u_data, ldu, vh_data, ldvh,
                          &work_q, lwork_q, iwork_ptr);
        } else if constexpr (is_double) {
            lapack_dgesdd(jobz, m, n, a_data, lda, s_data, u_data, ldu, vh_data, ldvh,
                          &work_q, lwork_q, iwork_ptr);
        } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
            lapack_cgesdd(jobz, m, n, a_data, lda, s_data, u_data, ldu, vh_data, ldvh,
                          &work_q, lwork_q, rwork_ptr, iwork_ptr);
        } else {
            lapack_zgesdd(jobz, m, n, a_data, lda, s_data, u_data, ldu, vh_data, ldvh,
                          &work_q, lwork_q, rwork_ptr, iwork_ptr);
        }
        if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
            return std::max<int64_t>(1, static_cast<int64_t>(work_q.real()));
        } else {
            return std::max<int64_t>(1, static_cast<int64_t>(work_q));
        }
    };

    auto run_range = [&](int64_t b0, int64_t b1, int64_t lwork) {
        thread_local std::vector<int64_t> tl_iwork;
        std::vector<int64_t> iwork_fallback;
        const size_t iwork_len = static_cast<size_t>(std::max<int64_t>(1, 8 * k));
        int64_t* iwork_ptr = acquire_linalg_tls(tl_iwork, iwork_fallback, iwork_len);
        thread_local std::vector<char> tl_rwork;
        std::vector<char> rwork_fallback;
        value_t* rwork_data = nullptr;
        if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
            const size_t rwork_bytes =
                static_cast<size_t>(std::max<int64_t>(1, svd_real_workspace(jobz, m, n))) *
                sizeof(value_t);
            rwork_data = acquire_linalg_tls_bytes<value_t>(tl_rwork, rwork_fallback, rwork_bytes);
        }
        thread_local std::vector<char> tl_work;
        std::vector<char> work_fallback;
        const size_t work_bytes = static_cast<size_t>(lwork) * sizeof(scalar_t);
        auto* work_ptr = acquire_linalg_tls_bytes<scalar_t>(tl_work, work_fallback, work_bytes);

        for (int64_t i = b0; i < b1; ++i) {
            int64_t err;
            if constexpr (is_float) {
                err = lapack_sgesdd(jobz, m, n, &a_data[i * a_stride], lda,
                                    &s_data[i * s_stride],
                                    compute_uv ? &u_data[i * u_stride] : nullptr, ldu,
                                    compute_uv ? &vh_data[i * vh_stride] : nullptr, ldvh,
                                    work_ptr, lwork, iwork_ptr);
            } else if constexpr (is_double) {
                err = lapack_dgesdd(jobz, m, n, &a_data[i * a_stride], lda,
                                    &s_data[i * s_stride],
                                    compute_uv ? &u_data[i * u_stride] : nullptr, ldu,
                                    compute_uv ? &vh_data[i * vh_stride] : nullptr, ldvh,
                                    work_ptr, lwork, iwork_ptr);
            } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
                err = lapack_cgesdd(jobz, m, n, &a_data[i * a_stride], lda,
                                    &s_data[i * s_stride],
                                    compute_uv ? &u_data[i * u_stride] : nullptr, ldu,
                                    compute_uv ? &vh_data[i * vh_stride] : nullptr, ldvh,
                                    work_ptr, lwork, rwork_data, iwork_ptr);
            } else {
                err = lapack_zgesdd(jobz, m, n, &a_data[i * a_stride], lda,
                                    &s_data[i * s_stride],
                                    compute_uv ? &u_data[i * u_stride] : nullptr, ldu,
                                    compute_uv ? &vh_data[i * vh_stride] : nullptr, ldvh,
                                    work_ptr, lwork, rwork_data, iwork_ptr);
            }
            info_data[i] = static_cast<int32_t>(err);
        }
    };

    if (batch_size > 1 && get_num_threads() > 1 && !in_parallel_region()) {
        int64_t lwork = 1;
        {
#ifdef USE_MKL
            LinalgMklOneThreadGuard guard;
#endif
            int64_t iw_dummy = 0;
            value_t rw_dummy = value_t(0);
            lwork = query_lwork(&iw_dummy, &rw_dummy);
        }
        parallel_for(0, batch_size, 1, [&](int64_t b0, int64_t b1) {
#ifdef USE_MKL
            LinalgMklOneThreadGuard guard;
#endif
            run_range(b0, b1, lwork);
        });
        return;
    }

#ifdef USE_MKL
    // Pin tiny single matrices (m*n <= 96*96) to 1 MKL thread so OpenMP
    // barriers don't dominate; larger single matrices use multi-threaded MKL
    // (and square 64..224 real matrices take apply_svd_fast_square_mkl).
    const bool pin_single_mkl = (batch_size == 1 && m * n <= 96 * 96);
    const int prev_mkl_threads = pin_single_mkl ? MKL_Set_Num_Threads_Local(1) : 0;
#endif
    int64_t iw_dummy = 0;
    value_t rw_dummy = value_t(0);
    const int64_t lwork = query_lwork(&iw_dummy, &rw_dummy);
    run_range(0, batch_size, lwork);
#ifdef USE_MKL
    if (pin_single_mkl) {
        MKL_Set_Num_Threads_Local(prev_mkl_threads);
    }
#endif
}

std::tuple<Tensor, Tensor, Tensor> svd_impl(const Tensor& A, bool full_matrices,
                                            bool compute_uv) {
    require_lapack("linalg.svd");
    check_is_matrix(A, "linalg.svd");
    const int64_t m = A.size(-2);
    const int64_t n = A.size(-1);
    const int64_t k = std::min(m, n);
    const auto batch = batch_shape_of(A);
    const int64_t bs = linear_batch_size(batch);
#ifdef USE_MKL
    // Zero-transpose row-major fast path for single square real matrices:
    // allocates U, S, Vh directly without as_strided/transpose views and
    // factors A^T via memcpy + ?gebrd + ?bdsdc + parallel ?ormbr.
    if (bs == 1 && A.dim() == 2 && compute_uv && m == n && m >= 64 && m <= 224 &&
        (A.dtype() == DType::Float32 || A.dtype() == DType::Float64) &&
        A.is_contiguous() && !A.unsafeGetTensorImpl()->storage().is_negated() &&
        get_num_threads() >= 2 && !in_parallel_region()) {
        const size_t esz = elementSize(A.dtype());
        const size_t mat_bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * esz;
        Storage u_st(mat_bytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        Storage vh_st(mat_bytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        Storage s_st(static_cast<size_t>(n) * esz, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        Tensor U_rm(make_intrusive<TensorImpl>(std::move(u_st), std::vector<int64_t>{n, n}, A.dtype()));
        Tensor Vh_rm(make_intrusive<TensorImpl>(std::move(vh_st), std::vector<int64_t>{n, n}, A.dtype()));
        Tensor S_rm(make_intrusive<TensorImpl>(std::move(s_st), std::vector<int64_t>{n}, A.dtype()));
        const bool ok = (A.dtype() == DType::Float32)
            ? apply_svd_fast_square_mkl<float>(A, U_rm, S_rm, Vh_rm, /*transposed_rm=*/true)
            : apply_svd_fast_square_mkl<double>(A, U_rm, S_rm, Vh_rm, /*transposed_rm=*/true);
        if (ok) {
            return {std::move(U_rm), std::move(S_rm), std::move(Vh_rm)};
        }
    }
#endif
    Tensor U, S, Vh;
    if (compute_uv) {
        U = empty_column_major(cat_batch(batch, std::vector<int64_t>{m, full_matrices ? m : k}),
                               A.dtype(), A.device());
        Vh = empty_column_major(cat_batch(batch, std::vector<int64_t>{full_matrices ? n : k, n}),
                                A.dtype(), A.device());
    } else {
        U = Tensor::empty({0}, A.dtype(), A.device());
        Vh = Tensor::empty({0}, A.dtype(), A.device());
    }
    S = Tensor::empty(cat_batch(batch, std::vector<int64_t>{k}),
                      toRealValueType(A.dtype()), A.device());

    int32_t single_info = 0;
    thread_local std::vector<int32_t> tl_infos;
    std::vector<int32_t> local_infos;
    int32_t* info_ptr = &single_info;
    if (bs > 1) {
        info_ptr = acquire_linalg_tls(tl_infos, local_infos, static_cast<size_t>(bs),
                                      1ull << 20); // 1 MiB cap for batch info flags
        std::memset(info_ptr, 0, static_cast<size_t>(bs) * sizeof(int32_t));
    }

    if (A.numel() == 0) {
        if (compute_uv && full_matrices) {
            if (U.numel() != 0) {
                U.zero_();
                U.diagonal(0, -2, -1).fill_(Scalar(1));
            }
            if (Vh.numel() != 0) {
                Vh.zero_();
                Vh.diagonal(0, -2, -1).fill_(Scalar(1));
            }
        }
    } else {
        bool fast_done = false;
#ifdef USE_MKL
        if (bs == 1 && compute_uv && m == n && m >= 64 && m <= 224 &&
            (A.dtype() == DType::Float32 || A.dtype() == DType::Float64) &&
            get_num_threads() >= 2 && !in_parallel_region()) {
            if (A.dtype() == DType::Float32) {
                fast_done = apply_svd_fast_square_mkl<float>(A, U, S, Vh);
            } else {
                fast_done = apply_svd_fast_square_mkl<double>(A, U, S, Vh);
            }
        }
#endif
        if (!fast_done) {
            Tensor a_copy = clone_batched_column_major(A);
            run_linalg(A.dtype(), [&](auto tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                apply_svd<T>(a_copy, full_matrices, compute_uv, U, S, Vh, info_ptr);
            });
        }
    }
    bool any_err = false;
    for (int64_t i = 0; i < bs; ++i) {
        if (info_ptr[i] != 0) { any_err = true; break; }
    }
    if (any_err) {
        Tensor info = empty_info_like(A, batch);
        std::memcpy(info.data_ptr<int32_t>(), info_ptr, static_cast<size_t>(bs) * sizeof(int32_t));
        linalg_check_errors(info, "linalg.svd", A.dim() == 2);
    }
    if (!compute_uv) {
        U = Tensor::empty(cat_batch(batch, std::vector<int64_t>{m, 0}), A.dtype(), A.device());
        Vh = Tensor::empty(cat_batch(batch, std::vector<int64_t>{0, n}), A.dtype(), A.device());
    }
    return {U, S, Vh};
}

void check_cpu_svd_driver(const std::optional<std::string>& driver_arg) {
    std::optional<std::string> driver = driver_arg;
    if (driver.has_value()) {
        TP_THROW(RuntimeError,
                 "linalg.svd: keyword argument `driver=` is only supported on CUDA inputs");
    }
}

std::tuple<Tensor, Tensor, Tensor> linalg_svd_internal_kernel(
        const Tensor& A, bool full_matrices, bool compute_uv,
        const std::optional<std::string>& driver) {
    check_cpu_svd_driver(driver);
    return svd_impl(A, full_matrices, compute_uv);
}

std::tuple<Tensor, Tensor, Tensor> linalg_svd_internal_out_kernel(
        const Tensor& A, bool full_matrices, bool compute_uv,
        const std::optional<std::string>& driver, Tensor& U, Tensor& S, Tensor& Vh) {
    auto result = linalg_svd_internal_kernel(A, full_matrices, compute_uv,
                                             driver);
    write_linalg_output("linalg.svd", std::get<0>(result), U);
    write_linalg_output("linalg.svd", std::get<1>(result), S);
    write_linalg_output("linalg.svd", std::get<2>(result), Vh);
    return {U, S, Vh};
}

std::tuple<Tensor, Tensor, Tensor> linalg_svd_out_kernel(
        const Tensor& A, bool full_matrices, const std::optional<std::string>& driver,
        Tensor& U, Tensor& S, Tensor& Vh) {
    return linalg_svd_internal_out_kernel(A, full_matrices, true, driver, U,
                                          S, Vh);
}

Tensor& linalg_svdvals_out_kernel(const Tensor& A,
                                  const std::optional<std::string>& driver,
                                  Tensor& out) {
    auto result = linalg_svd_internal_kernel(A, false, false, driver);
    write_linalg_output("linalg.svdvals", std::get<1>(result), out);
    return out;
}

std::tuple<Tensor, Tensor> linalg_polar_kernel(const Tensor& A) {
    check_is_matrix(A, "linalg.polar");
    if (A.size(-2) < A.size(-1)) {
        TP_THROW(RuntimeError,
                 "linalg.polar: input must have at least as many rows as columns, but got ",
                 A.size(-2), " by ", A.size(-1), " matrices");
    }

    auto [Up, S, Vh] = ops::linalg_svd(A, false, std::nullopt);
    Tensor scaled_vh = ops::mul(ops::unsqueeze(S, -1), Vh);
    Tensor H = ops::matmul(ops::mH(Vh), scaled_vh);
    H = ops::mul(ops::add(H, ops::mH(H)), Scalar(0.5));
    Tensor U = ops::matmul(Up, Vh);
    return {U.contiguous(), H.contiguous()};
}

std::tuple<Tensor, Tensor> linalg_polar_out_kernel(const Tensor& A, Tensor& U,
                                                   Tensor& H) {
    auto result = linalg_polar_kernel(A);
    write_linalg_output("linalg.polar", std::get<0>(result), U);
    write_linalg_output("linalg.polar", std::get<1>(result), H);
    return {U, H};
}

// ------------------------------------------------------------- geqrf/orgqr --

template <typename scalar_t>
void apply_geqrf_raw(scalar_t* input_data, scalar_t* tau_data,
                     int64_t m, int64_t n, int64_t batch_size) {
    if (batch_size == 0 || m == 0 || n == 0) return;
    const int64_t input_matrix_stride = m * n;
    const int64_t tau_stride = std::min(m, n);
    const int64_t lda = std::max<int64_t>(1, m);

    auto run_range = [&](int64_t b0, int64_t b1, int64_t lwork) {
        thread_local std::vector<char> tl_work;
        std::vector<char> work_fallback;
        const size_t need = static_cast<size_t>(lwork) * sizeof(scalar_t);
        auto* work_ptr = acquire_linalg_tls_bytes<scalar_t>(tl_work, work_fallback, need);
        for (int64_t i = b0; i < b1; ++i) {
            lapack_geqrf(m, n, input_data + i * input_matrix_stride, lda,
                         tau_data + i * tau_stride, work_ptr, lwork);
        }
    };

    auto query_lwork = [&]() -> int64_t {
        scalar_t wq = scalar_t(0);
        lapack_geqrf(m, n, input_data, lda, tau_data, &wq, -1);
        if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
            return std::max<int64_t>(n, static_cast<int64_t>(wq.real()));
        } else {
            return std::max<int64_t>(n, static_cast<int64_t>(wq));
        }
    };

    if (batch_size > 1 && get_num_threads() > 1 && !in_parallel_region()) {
        int64_t lwork = 1;
        {
#ifdef USE_MKL
            LinalgMklOneThreadGuard guard;
#endif
            lwork = query_lwork();
        }
        parallel_for(0, batch_size, 1, [&](int64_t b0, int64_t b1) {
#ifdef USE_MKL
            LinalgMklOneThreadGuard guard;
#endif
            run_range(b0, b1, lwork);
        });
        return;
    }
#ifdef USE_MKL
    const bool pin_mkl = (batch_size == 1 && m * n <= 256 * 256);
    const int prev_mkl = pin_mkl ? MKL_Set_Num_Threads_Local(1) : 0;
#endif
    const int64_t lwork = query_lwork();
    run_range(0, batch_size, lwork);
#ifdef USE_MKL
    if (pin_mkl) MKL_Set_Num_Threads_Local(prev_mkl);
#endif
}

template <typename scalar_t>
void apply_orgqr_raw(scalar_t* self_data, const scalar_t* tau_data,
                     int64_t m, int64_t n, int64_t k, int64_t batch_size) {
    if (batch_size == 0 || m == 0 || n == 0) return;
    const int64_t self_matrix_stride = m * n;
    const int64_t tau_stride = k;
    const int64_t lda = std::max<int64_t>(1, m);

    auto run_range = [&](int64_t b0, int64_t b1, int64_t lwork) {
        thread_local std::vector<char> tl_work;
        std::vector<char> work_fallback;
        const size_t need = static_cast<size_t>(lwork) * sizeof(scalar_t);
        auto* work_ptr = acquire_linalg_tls_bytes<scalar_t>(tl_work, work_fallback, need);
        for (int64_t i = b0; i < b1; ++i) {
            lapack_orgqr(m, n, k, self_data + i * self_matrix_stride, lda,
                         tau_data + i * tau_stride, work_ptr, lwork);
        }
    };

    auto query_lwork = [&]() -> int64_t {
        scalar_t wq = scalar_t(0);
        lapack_orgqr(m, n, k, self_data, lda, tau_data, &wq, -1);
        if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
            return std::max<int64_t>(1, static_cast<int64_t>(wq.real()));
        } else {
            return std::max<int64_t>(1, static_cast<int64_t>(wq));
        }
    };

    if (batch_size > 1 && get_num_threads() > 1 && !in_parallel_region()) {
        int64_t lwork = 1;
        {
#ifdef USE_MKL
            LinalgMklOneThreadGuard guard;
#endif
            lwork = query_lwork();
        }
        parallel_for(0, batch_size, 1, [&](int64_t b0, int64_t b1) {
#ifdef USE_MKL
            LinalgMklOneThreadGuard guard;
#endif
            run_range(b0, b1, lwork);
        });
        return;
    }
#ifdef USE_MKL
    const bool pin_mkl = (batch_size == 1 && m * n <= 256 * 256);
    const int prev_mkl = pin_mkl ? MKL_Set_Num_Threads_Local(1) : 0;
#endif
    const int64_t lwork = query_lwork();
    run_range(0, batch_size, lwork);
#ifdef USE_MKL
    if (pin_mkl) MKL_Set_Num_Threads_Local(prev_mkl);
#endif
}

template <typename scalar_t>
void apply_orgqr(Tensor& self, const Tensor& tau) {
    if (self.numel() == 0) return;
    apply_orgqr_raw<scalar_t>(self.data_ptr<scalar_t>(), tau.data_ptr<scalar_t>(),
                              self.size(-2), self.size(-1), tau.size(-1),
                              batch_count_of(self));
}

#ifdef USE_MKL
// Fast compact-WY QR for small/medium matrices (m * n <= 256 * 256) under MKL:
// uses ?geqrt (single-threaded, zero libgomp barrier overhead, directly builds
// compact WY factor T without recomputing it inside ?orgqr) + triangular
// backward-block ?gemqrt applied only to the active bottom-right submatrix
// Q[j:m, j:qcols] (identical sign convention to ?geqrf+?orgqr, ~1.38x faster
// on 128x128).
template <typename T>
void apply_qr_geqrt_mkl(T* qr_data, T* r_data, T* q_data,
                        int64_t m, int64_t n, int64_t rrows, int64_t qcols,
                        bool compute_q, int64_t batch_size) {
    const int64_t k = std::min(m, n);
    const int64_t nb_val = std::min<int64_t>(k, (k <= 160) ? 16 : 32);
    const MKL_INT mm = static_cast<MKL_INT>(m);
    const MKL_INT nn = static_cast<MKL_INT>(n);
    const MKL_INT nb = static_cast<MKL_INT>(nb_val);
    const MKL_INT lda = mm;
    const MKL_INT ldt = nb;
    const int64_t max_dim = std::max({m, n, compute_q ? qcols : int64_t{1}});
    const size_t t_bytes = static_cast<size_t>(nb_val * k) * sizeof(T);
    const size_t w_bytes = static_cast<size_t>(nb_val * max_dim) * sizeof(T);

    auto run_range = [&](int64_t b0, int64_t b1) {
        LinalgMklOneThreadGuard guard;
        thread_local std::vector<char> tl_t;
        thread_local std::vector<char> tl_w;
        std::vector<char> t_fallback;
        std::vector<char> w_fallback;
        T* T_buf = acquire_linalg_tls_bytes<T>(tl_t, t_fallback, t_bytes);
        T* W_buf = acquire_linalg_tls_bytes<T>(tl_w, w_fallback, w_bytes);

        for (int64_t b = b0; b < b1; ++b) {
            T* a = qr_data + b * m * n;
            T* r = r_data + b * rrows * n;
            MKL_INT info = 0;
            if constexpr (std::is_same_v<T, float>) {
                sgeqrt_(&mm, &nn, &nb, a, &lda, T_buf, &ldt, W_buf, &info);
            } else if constexpr (std::is_same_v<T, double>) {
                dgeqrt_(&mm, &nn, &nb, a, &lda, T_buf, &ldt, W_buf, &info);
            } else if constexpr (std::is_same_v<T, complex<float>>) {
                cgeqrt_(&mm, &nn, &nb, reinterpret_cast<MKL_Complex8*>(a), &lda,
                        reinterpret_cast<MKL_Complex8*>(T_buf), &ldt,
                        reinterpret_cast<MKL_Complex8*>(W_buf), &info);
            } else {
                zgeqrt_(&mm, &nn, &nb, reinterpret_cast<MKL_Complex16*>(a), &lda,
                        reinterpret_cast<MKL_Complex16*>(T_buf), &ldt,
                        reinterpret_cast<MKL_Complex16*>(W_buf), &info);
            }

            for (int64_t col = 0; col < n; ++col) {
                const int64_t copy_rows = std::min(rrows, col + 1);
                std::memcpy(r + col * rrows, a + col * m,
                            sizeof(T) * static_cast<size_t>(copy_rows));
                if (copy_rows < rrows) {
                    std::fill_n(r + col * rrows + copy_rows, rrows - copy_rows, T(0));
                }
            }

            if (compute_q) {
                T* q = q_data + b * m * qcols;
                std::fill_n(q, m * qcols, T(0));
                const int64_t diag_n = std::min(m, qcols);
                for (int64_t i = 0; i < diag_n; ++i) q[i * m + i] = T(1);

                char side = 'L', trans = 'N';
                const int64_t last_j = ((k - 1) / nb_val) * nb_val;
                for (int64_t j = last_j; j >= 0; j -= nb_val) {
                    const MKL_INT kb = static_cast<MKL_INT>(std::min<int64_t>(nb_val, k - j));
                    const MKL_INT rows = static_cast<MKL_INT>(m - j);
                    const MKL_INT cols = static_cast<MKL_INT>(qcols - j);
                    if (cols <= 0) continue;
                    T* v_blk = a + j * m + j;
                    T* t_blk = T_buf + j * nb_val;
                    T* q_blk = q + j * m + j;
                    if constexpr (std::is_same_v<T, float>) {
                        sgemqrt_(&side, &trans, &rows, &cols, &kb, &kb,
                                 v_blk, &lda, t_blk, &ldt, q_blk, &lda, W_buf, &info);
                    } else if constexpr (std::is_same_v<T, double>) {
                        dgemqrt_(&side, &trans, &rows, &cols, &kb, &kb,
                                 v_blk, &lda, t_blk, &ldt, q_blk, &lda, W_buf, &info);
                    } else if constexpr (std::is_same_v<T, complex<float>>) {
                        cgemqrt_(&side, &trans, &rows, &cols, &kb, &kb,
                                 reinterpret_cast<MKL_Complex8*>(v_blk), &lda,
                                 reinterpret_cast<MKL_Complex8*>(t_blk), &ldt,
                                 reinterpret_cast<MKL_Complex8*>(q_blk), &lda,
                                 reinterpret_cast<MKL_Complex8*>(W_buf), &info);
                    } else {
                        zgemqrt_(&side, &trans, &rows, &cols, &kb, &kb,
                                 reinterpret_cast<MKL_Complex16*>(v_blk), &lda,
                                 reinterpret_cast<MKL_Complex16*>(t_blk), &ldt,
                                 reinterpret_cast<MKL_Complex16*>(q_blk), &lda,
                                 reinterpret_cast<MKL_Complex16*>(W_buf), &info);
                    }
                }
            }
        }
    };

    if (batch_size > 1 && get_num_threads() > 1 && !in_parallel_region()) {
        parallel_for(0, batch_size, 1, run_range);
    } else {
        run_range(0, batch_size);
    }
}

// Fast multi-threaded single-matrix QR under MKL:
// Runs MKL's AVX-512/AVX2-tuned multi-threaded ?geqrf (avoiding single-thread
// ?geqrt bottleneck on Xeon/EPYC), copies upper-triangular R, then forms Q by
// partitioning Q's independent columns with exact equal-FLOP load balance and
// applying triangular blocked ?ormqr/?unmqr (nb=32) across IntraopThreadPool
// workers with 1 MKL thread per worker (~1.7x faster than ?geqrf+?orgqr).
template <typename T>
void apply_qr_geqrf_par_ormqr_mkl(T* qr_data, T* r_data, T* q_data,
                                  int64_t m, int64_t n, int64_t rrows,
                                  int64_t qcols) {
    const int64_t k = std::min(m, n);
    const MKL_INT mm = static_cast<MKL_INT>(m);
    const MKL_INT nn = static_cast<MKL_INT>(n);
    const MKL_INT lda = mm;

    thread_local std::vector<char> tl_tau;
    std::vector<char> tau_fallback;
    T* tau = acquire_linalg_tls_bytes<T>(tl_tau, tau_fallback,
                                         static_cast<size_t>(std::max<int64_t>(1, k)) * sizeof(T));

    // Query and execute multi-threaded MKL ?geqrf.
    T wq = T(0);
    MKL_INT lq = -1, info = 0;
    if constexpr (std::is_same_v<T, float>) {
        sgeqrf_(&mm, &nn, qr_data, &lda, tau, &wq, &lq, &info);
    } else if constexpr (std::is_same_v<T, double>) {
        dgeqrf_(&mm, &nn, qr_data, &lda, tau, &wq, &lq, &info);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        cgeqrf_(&mm, &nn, reinterpret_cast<MKL_Complex8*>(qr_data), &lda,
                reinterpret_cast<MKL_Complex8*>(tau),
                reinterpret_cast<MKL_Complex8*>(&wq), &lq, &info);
    } else {
        zgeqrf_(&mm, &nn, reinterpret_cast<MKL_Complex16*>(qr_data), &lda,
                reinterpret_cast<MKL_Complex16*>(tau),
                reinterpret_cast<MKL_Complex16*>(&wq), &lq, &info);
    }
    MKL_INT lwork_rf = 1;
    if constexpr (LinalgScalarTraits<T>::is_complex) {
        lwork_rf = std::max<MKL_INT>(nn, static_cast<MKL_INT>(wq.real()));
    } else {
        lwork_rf = std::max<MKL_INT>(nn, static_cast<MKL_INT>(wq));
    }
    thread_local std::vector<char> tl_rf_work;
    std::vector<char> rf_work_fallback;
    T* rf_work = acquire_linalg_tls_bytes<T>(tl_rf_work, rf_work_fallback,
                                             static_cast<size_t>(lwork_rf) * sizeof(T));
    if constexpr (std::is_same_v<T, float>) {
        sgeqrf_(&mm, &nn, qr_data, &lda, tau, rf_work, &lwork_rf, &info);
    } else if constexpr (std::is_same_v<T, double>) {
        dgeqrf_(&mm, &nn, qr_data, &lda, tau, rf_work, &lwork_rf, &info);
    } else if constexpr (std::is_same_v<T, complex<float>>) {
        cgeqrf_(&mm, &nn, reinterpret_cast<MKL_Complex8*>(qr_data), &lda,
                reinterpret_cast<MKL_Complex8*>(tau),
                reinterpret_cast<MKL_Complex8*>(rf_work), &lwork_rf, &info);
    } else {
        zgeqrf_(&mm, &nn, reinterpret_cast<MKL_Complex16*>(qr_data), &lda,
                reinterpret_cast<MKL_Complex16*>(tau),
                reinterpret_cast<MKL_Complex16*>(rf_work), &lwork_rf, &info);
    }

    for (int64_t col = 0; col < n; ++col) {
        const int64_t copy_rows = std::min(rrows, col + 1);
        std::memcpy(r_data + col * rrows, qr_data + col * m,
                    sizeof(T) * static_cast<size_t>(copy_rows));
        if (copy_rows < rrows) {
            std::fill_n(r_data + col * rrows + copy_rows, rrows - copy_rows, T(0));
        }
    }

    // Equal-FLOP column partitioning of Q[:, 0:qcols]: column c interacts with
    // reflectors 0..min(c, k-1), costing sum_{j<=min(c,k-1)} (m - j).
    const int64_t nthreads = get_num_threads();
    const int64_t max_tasks = std::min<int64_t>({nthreads, int64_t{8}, std::max<int64_t>(1, qcols / 32)});
    int64_t bounds[9] = {};
    bounds[0] = 0;
    bounds[max_tasks] = qcols;
    if (max_tasks > 1) {
        std::vector<double> pref(static_cast<size_t>(qcols + 1), 0.0);
        for (int64_t c = 0; c < qcols; ++c) {
            const double r = static_cast<double>(std::min<int64_t>(c + 1, k));
            const double w = r * static_cast<double>(m) - 0.5 * r * (r - 1.0);
            pref[static_cast<size_t>(c + 1)] = pref[static_cast<size_t>(c)] + w;
        }
        const double total_w = pref[static_cast<size_t>(qcols)];
        for (int64_t t = 1; t < max_tasks; ++t) {
            const double target = total_w * static_cast<double>(t) / static_cast<double>(max_tasks);
            int64_t pos = static_cast<int64_t>(
                std::lower_bound(pref.begin(), pref.end(), target) - pref.begin());
            pos = ((pos + 3) / 4) * 4; // 4-col alignment
            pos = std::clamp<int64_t>(pos, bounds[t - 1], qcols);
            bounds[t] = pos;
        }
    }

    const int64_t nb_val = 32;
    int64_t max_slice_cols = 1;
    for (int64_t t = 0; t < max_tasks; ++t) {
        max_slice_cols = std::max<int64_t>(max_slice_cols, bounds[t + 1] - bounds[t]);
    }
    const MKL_INT lw_orm = static_cast<MKL_INT>(std::max<int64_t>(1, max_slice_cols * nb_val));

    parallel_for(0, max_tasks, 1, [&](int64_t tb, int64_t te) {
        LinalgMklOneThreadGuard guard;
        thread_local std::vector<char> tl_orm_work;
        std::vector<char> orm_work_fallback;
        T* orm_work = acquire_linalg_tls_bytes<T>(tl_orm_work, orm_work_fallback,
                                                  static_cast<size_t>(lw_orm) * sizeof(T));
        char side = 'L', trans = 'N';
        for (int64_t t = tb; t < te; ++t) {
            const int64_t c0 = bounds[t];
            const int64_t c1 = bounds[t + 1];
            if (c0 >= c1) continue;
            std::fill_n(q_data + c0 * m, (c1 - c0) * m, T(0));
            const int64_t diag_end = std::min(c1, m);
            for (int64_t i = c0; i < diag_end; ++i) {
                q_data[i * m + i] = T(1);
            }
            const int64_t k_lim = std::min(k, c1);
            if (k_lim <= 0) continue;
            const int64_t last_j = ((k_lim - 1) / nb_val) * nb_val;
            for (int64_t j = last_j; j >= 0; j -= nb_val) {
                const int64_t cs = std::max(c0, j);
                const MKL_INT cols = static_cast<MKL_INT>(c1 - cs);
                if (cols <= 0) continue;
                const MKL_INT kb = static_cast<MKL_INT>(std::min<int64_t>(nb_val, k - j));
                const MKL_INT rows = static_cast<MKL_INT>(m - j);
                MKL_INT linfo = 0;
                T* v_blk = qr_data + j * m + j;
                T* tau_blk = tau + j;
                T* q_blk = q_data + cs * m + j;
                if constexpr (std::is_same_v<T, float>) {
                    sormqr_(&side, &trans, &rows, &cols, &kb, v_blk, &lda,
                            tau_blk, q_blk, &lda, orm_work, &lw_orm, &linfo);
                } else if constexpr (std::is_same_v<T, double>) {
                    dormqr_(&side, &trans, &rows, &cols, &kb, v_blk, &lda,
                            tau_blk, q_blk, &lda, orm_work, &lw_orm, &linfo);
                } else if constexpr (std::is_same_v<T, complex<float>>) {
                    cunmqr_(&side, &trans, &rows, &cols, &kb,
                            reinterpret_cast<MKL_Complex8*>(v_blk), &lda,
                            reinterpret_cast<MKL_Complex8*>(tau_blk),
                            reinterpret_cast<MKL_Complex8*>(q_blk), &lda,
                            reinterpret_cast<MKL_Complex8*>(orm_work), &lw_orm, &linfo);
                } else {
                    zunmqr_(&side, &trans, &rows, &cols, &kb,
                            reinterpret_cast<MKL_Complex16*>(v_blk), &lda,
                            reinterpret_cast<MKL_Complex16*>(tau_blk),
                            reinterpret_cast<MKL_Complex16*>(q_blk), &lda,
                            reinterpret_cast<MKL_Complex16*>(orm_work), &lw_orm, &linfo);
                }
            }
        }
    });
}
#endif

std::tuple<Tensor, Tensor> linalg_qr_kernel(const Tensor& A, const std::string& mode) {
    require_lapack("linalg.qr");
    check_is_matrix(A, "linalg.qr");
    if (mode != "reduced" && mode != "complete" && mode != "r") {
        TP_THROW(RuntimeError, "linalg.qr: mode '", mode,
                 "' not recognized. Mode must be one of 'reduced', 'complete' or 'r'");
    }
    const bool compute_q = mode != "r";
    const bool reduced = mode == "reduced" || !compute_q;
    const int64_t m = A.size(-2);
    const int64_t n = A.size(-1);
    const int64_t k = std::min(m, n);
    const auto batch = batch_shape_of(A);
    const int64_t bs = linear_batch_size(batch);
    const int64_t rrows = reduced || !compute_q ? k : m;
    const int64_t qcols = reduced ? k : m;

    Tensor QR = clone_batched_column_major(A);
    Tensor R = empty_column_major(cat_batch(batch, std::vector<int64_t>{rrows, n}),
                                  A.dtype(), A.device());

#ifdef USE_MKL
    if (bs == 1 && compute_q && k > 0 && m >= 64 && qcols >= 64 &&
        m <= INT32_MAX && n <= INT32_MAX && qcols <= INT32_MAX &&
        get_num_threads() >= 2 && !in_parallel_region()) {
        Tensor Q_in = empty_column_major(cat_batch(batch, std::vector<int64_t>{m, qcols}),
                                         A.dtype(), A.device());
        run_linalg(A.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            apply_qr_geqrf_par_ormqr_mkl<T>(QR.data_ptr<T>(), R.data_ptr<T>(),
                                            Q_in.data_ptr<T>(), m, n, rrows, qcols);
        });
        return {Q_in, R};
    }
    if (bs > 0 && k > 0 && m * n <= 256 * 256) {
        Tensor Q_in = compute_q
            ? empty_column_major(cat_batch(batch, std::vector<int64_t>{m, qcols}),
                                 A.dtype(), A.device())
            : Tensor::empty({0}, A.dtype(), A.device());
        run_linalg(A.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            apply_qr_geqrt_mkl<T>(QR.data_ptr<T>(), R.data_ptr<T>(),
                                  compute_q ? Q_in.data_ptr<T>() : nullptr,
                                  m, n, rrows, qcols, compute_q, bs);
        });
        return {Q_in, R};
    }
#endif

    // Reuse a bounded thread-local tau buffer (capped at 4 MiB) instead of
    // allocating a temporary Tensor.
    thread_local std::vector<char> tl_tau;
    std::vector<char> tau_fallback;
    const size_t tau_bytes = static_cast<size_t>(std::max<int64_t>(1, bs * k)) * A.itemsize();
    char* tau_raw = acquire_linalg_tls_bytes<char>(tl_tau, tau_fallback, tau_bytes);

    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        auto* tau_ptr = reinterpret_cast<T*>(tau_raw);
        apply_geqrf_raw<T>(QR.data_ptr<T>(), tau_ptr, m, n, bs);
        const auto* src = QR.data_ptr<T>();
        auto* dst = R.data_ptr<T>();
        for (int64_t b = 0; b < bs; ++b) {
            const T* s = src + b * m * n;
            T* d = dst + b * rrows * n;
            for (int64_t col = 0; col < n; ++col) {
                const int64_t copy_rows = std::min(rrows, col + 1);
                std::memcpy(d + col * rrows, s + col * m, sizeof(T) * static_cast<size_t>(copy_rows));
                if (copy_rows < rrows) {
                    std::fill_n(d + col * rrows + copy_rows, rrows - copy_rows, T(0));
                }
            }
        }
    });

    Tensor Q_in = Tensor::empty({0}, A.dtype(), A.device());
    if (compute_q) {
        if (qcols == n) {
            // Square / wide reduced case: reuse QR in-place for orgqr.
            Q_in = std::move(QR);
            run_linalg(A.dtype(), [&](auto tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                apply_orgqr_raw<T>(Q_in.data_ptr<T>(),
                                   reinterpret_cast<const T*>(tau_raw),
                                   m, qcols, k, bs);
            });
        } else {
            // Pack the first qcols columns of the reflector buffer into an
            // (m x qcols) column-major buffer for orgqr.
            Q_in = empty_column_major(cat_batch(batch, std::vector<int64_t>{m, qcols}),
                                      A.dtype(), A.device());
            run_linalg(A.dtype(), [&](auto tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                const auto* src = QR.data_ptr<T>();
                auto* dst = Q_in.data_ptr<T>();
                const int64_t copy_cols = std::min(qcols, n);
                for (int64_t b = 0; b < bs; ++b)
                    for (int64_t col = 0; col < copy_cols; ++col)
                        std::memcpy(dst + (b * m * qcols) + col * m,
                                    src + (b * m * n) + col * m, sizeof(T) * static_cast<size_t>(m));
                apply_orgqr_raw<T>(dst, reinterpret_cast<const T*>(tau_raw),
                                   m, qcols, k, bs);
            });
        }
    }

    return {Q_in, R};
}

std::tuple<Tensor, Tensor> linalg_qr_out_kernel(const Tensor& A, const std::string& mode,
                                                Tensor& Q, Tensor& R) {
    auto result = linalg_qr_kernel(A, mode);
    write_linalg_output("linalg.qr", std::get<0>(result), Q);
    write_linalg_output("linalg.qr", std::get<1>(result), R);
    return {Q, R};
}

Tensor linalg_householder_product_kernel(const Tensor& input, const Tensor& tau) {
    require_lapack("linalg.householder_product");
    check_is_matrix(input, "linalg.householder_product");
    if (input.size(-2) < input.size(-1)) {
        TP_THROW(RuntimeError, "linalg.householder_product: If input has size (..., m, n), "
                 "n must be less than or equal to m, but got n = ",
                 input.size(-1), " and m = ", input.size(-2));
    }
    if (tau.dim() < 1 || input.size(-1) < tau.size(-1)) {
        TP_THROW(RuntimeError, "linalg.householder_product: input.shape[-1] must be greater than or equal to tau.shape[-1]");
    }
    if (input.dim() - tau.dim() != 1) {
        TP_THROW(RuntimeError, "linalg.householder_product: Expected tau to have one dimension less than input, but got tau.ndim equal to ",
                 tau.dim(), " and input.ndim is equal to ", input.dim());
    }
    for (int64_t i = 0; i < input.dim() - 2; ++i) {
        if (input.size(i) != tau.size(i)) {
            TP_THROW(RuntimeError, "linalg.householder_product: Expected batch dimensions of tau to be equal to input.shape[:-2]");
        }
    }
    if (tau.size(-1) != std::min(input.size(-2), input.size(-1))) {
        TP_THROW(RuntimeError, "linalg.householder_product: If tau has size (..., k), then "
                               "when input has size (..., m, n) we require k == min(m, n)");
    }
    if (tau.dtype() != input.dtype()) {
        TP_THROW(RuntimeError, "linalg.householder_product: input and tau must have the same dtype");
    }
    if (tau.device() != input.device()) {
        TP_THROW(DeviceMismatchError, "linalg.householder_product: input and tau must be on the same device");
    }
    Tensor tau_work = tau.is_contiguous() ? tau : tau.contiguous();
    Tensor result = clone_batched_column_major(input);
    run_linalg(input.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_orgqr<T>(result, tau_work);
    });
    return result.contiguous();
}

Tensor& linalg_householder_product_out_kernel(const Tensor& input,
                                              const Tensor& tau, Tensor& out) {
    write_linalg_output("linalg.householder_product",
                        linalg_householder_product_kernel(input, tau), out);
    return out;
}

template <typename T>
void apply_lstsq(const Tensor& A, Tensor& B, Tensor& rank,
                 Tensor& singular_values, double rcond, LstsqDriver driver) {
    using R = typename LinalgScalarTraits<T>::value_type;
    const int64_t m = A.size(-2);
    const int64_t n = A.size(-1);
    const int64_t nrhs = B.size(-1);
    const int64_t lda = std::max<int64_t>(1, m);
    const int64_t ldb = std::max<int64_t>({int64_t{1}, m, n});
    const int64_t bs = linear_batch_size(batch_shape_of(A));
    if (bs == 0) return;

    auto* a_data = A.data_ptr<T>();
    auto* b_data = B.data_ptr<T>();
    auto* rank_data = driver == LstsqDriver::Gels
        ? static_cast<int64_t*>(nullptr) : rank.data_ptr<int64_t>();
    auto* s_data = (driver == LstsqDriver::Gelsd || driver == LstsqDriver::Gelss)
        ? singular_values.data_ptr<R>() : static_cast<R*>(nullptr);

    std::vector<int64_t> jpvt;
    if (driver == LstsqDriver::Gelsy) {
        jpvt.resize(static_cast<size_t>(std::max<int64_t>(1, n)));
    }
    std::vector<R> rwork;
    std::vector<int64_t> iwork;
    T work_opt{};
    R rwork_opt{};
    int64_t iwork_opt = 0;
    int64_t rank_opt = 0;
    int64_t info = lapack_lstsq_call(
        driver, m, n, nrhs, a_data, lda, b_data, ldb, &work_opt, -1,
        jpvt.empty() ? nullptr : jpvt.data(), static_cast<R>(rcond), &rank_opt,
        &rwork_opt, s_data, &iwork_opt);
    if (info != 0) {
        TP_THROW(RuntimeError, "linalg.lstsq: workspace query failed with error code ", info);
    }
    int64_t lwork = 1;
    if constexpr (LinalgScalarTraits<T>::is_complex) {
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt.real()));
    } else {
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt));
    }
    std::vector<T> work(static_cast<size_t>(lwork));

    if constexpr (LinalgScalarTraits<T>::is_complex) {
        if (driver != LstsqDriver::Gels) {
            int64_t rwork_size = 1;
            if (driver == LstsqDriver::Gelsy) {
                rwork_size = std::max<int64_t>(1, 2 * n);
            } else if (driver == LstsqDriver::Gelss) {
                rwork_size = std::max<int64_t>(1, 5 * std::min(m, n));
            } else {
                rwork_size = std::max<int64_t>(1, rwork_opt);
            }
            rwork.resize(static_cast<size_t>(rwork_size));
        }
    }
    if (driver == LstsqDriver::Gelsd) {
        iwork.resize(static_cast<size_t>(std::max<int64_t>(1, iwork_opt)));
    }

    for (int64_t i = 0; i < bs; ++i) {
        if (!jpvt.empty()) std::fill(jpvt.begin(), jpvt.end(), int64_t{0});
        int64_t rank_value = 0;
        int64_t info_value = lapack_lstsq_call(
            driver, m, n, nrhs, a_data + i * m * n, lda,
            b_data + i * ldb * nrhs, ldb, work.data(), lwork,
            jpvt.empty() ? nullptr : jpvt.data(), static_cast<R>(rcond),
            &rank_value, rwork.empty() ? nullptr : rwork.data(),
            s_data ? s_data + i * std::min(m, n) : nullptr,
            iwork.empty() ? nullptr : iwork.data());
        if (info_value != 0) {
            TP_THROW(RuntimeError, "linalg.lstsq: (Batch element ", i,
                     ") The least squares solution could not be computed (error code: ",
                     info_value, ").");
        }
        if (rank_data) rank_data[i] = rank_value;
    }
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_lstsq_kernel(
        const Tensor& A, const Tensor& B, std::optional<double> rcond,
        const std::optional<std::string>& driver_opt) {
    const char* api = "linalg.lstsq";
    require_lapack(api);
    check_is_matrix(A, api);
    if (B.dim() < 1) {
        TP_THROW(RuntimeError, api, ": B must have at least 1 dimension");
    }
    const int64_t dim_diff = A.dim() - B.dim();
    if (dim_diff < 0 || dim_diff > 1) {
        TP_THROW(RuntimeError, api,
                 ": A and B must have compatible numbers of dimensions");
    }
    if (A.device() != B.device()) {
        TP_THROW(DeviceMismatchError, api, ": A and B must be on the same device");
    }
    if (A.dtype() != B.dtype()) {
        TP_THROW(RuntimeError, api, ": A and B must have the same dtype, but got ",
                 scalarTypeName(A.dtype()), " and ", scalarTypeName(B.dtype()));
    }

    bool vector_case = B.dim() == 1;
    if (!vector_case && A.dim() - 1 == B.dim()) {
        vector_case = true;
        for (int64_t i = 0; i < A.dim() - 1; ++i) {
            if (A.size(i) != B.size(i)) {
                vector_case = false;
                break;
            }
        }
    }
    Tensor B_2d = vector_case ? B.unsqueeze(-1) : B;
    if (A.size(-2) != B_2d.size(-2)) {
        TP_THROW(RuntimeError, api, ": A and B have incompatible row dimensions: ",
                 A.size(-2), " and ", B_2d.size(-2));
    }

    std::string driver = driver_opt.value_or("gelsy");
    std::transform(driver.begin(), driver.end(), driver.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    LstsqDriver driver_type;
    if (driver == "gels") driver_type = LstsqDriver::Gels;
    else if (driver == "gelsy") driver_type = LstsqDriver::Gelsy;
    else if (driver == "gelsd") driver_type = LstsqDriver::Gelsd;
    else if (driver == "gelss") driver_type = LstsqDriver::Gelss;
    else {
        TP_THROW(RuntimeError, api,
                 ": driver must be one of gels, gelsy, gelsd, or gelss");
    }

    const double epsilon = (A.dtype() == DType::Float32 ||
                            A.dtype() == DType::ComplexFloat)
        ? static_cast<double>(std::numeric_limits<float>::epsilon())
        : std::numeric_limits<double>::epsilon();
    const double rcond_value = rcond.value_or(
        epsilon * static_cast<double>(std::max(A.size(-2), A.size(-1))));
    const auto batch = broadcast_batch(A, B_2d);
    const int64_t m = A.size(-2);
    const int64_t n = A.size(-1);
    const int64_t nrhs = B_2d.size(-1);
    const int64_t ldb = std::max<int64_t>({int64_t{1}, m, n});
    const int64_t bs = linear_batch_size(batch);

    Tensor A_work = clone_batched_column_major(expand_to_batch(A, batch));
    Tensor B_work = empty_column_major(
        cat_batch(batch, std::vector<int64_t>{ldb, nrhs}), B.dtype(), B.device());
    const Tensor B_source = expand_to_batch(B_2d, batch).contiguous();
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        auto* dst = B_work.data_ptr<T>();
        const auto* src = B_source.data_ptr<T>();
        std::fill(dst, dst + B_work.numel(), T(0));
        for (int64_t i = 0; i < bs; ++i) {
            for (int64_t row = 0; row < m; ++row) {
                for (int64_t col = 0; col < nrhs; ++col) {
                    dst[i * ldb * nrhs + col * ldb + row] =
                        src[i * m * nrhs + row * nrhs + col];
                }
            }
        }
    });

    Tensor rank = driver_type == LstsqDriver::Gels
        ? Tensor::empty({0}, DType::Int64, B.device())
        : Tensor::empty(batch, DType::Int64, B.device());
    Tensor singular_values;
    if (driver_type == LstsqDriver::Gelsd || driver_type == LstsqDriver::Gelss) {
        singular_values = Tensor::empty(
            cat_batch(batch, std::vector<int64_t>{std::min(m, n)}),
            toRealValueType(A.dtype()), A.device());
    } else {
        singular_values = Tensor::empty(
            {0}, toRealValueType(A.dtype()), A.device());
    }
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_lstsq<T>(A_work, B_work, rank, singular_values, rcond_value,
                       driver_type);
    });

    const Tensor solved = B_work.contiguous();
    Tensor solution = solved.slice(-2, 0, n).contiguous();
    if (vector_case) solution = solution.squeeze(-1);

    bool compute_residuals = m > n && driver_type != LstsqDriver::Gelsy;
    if (compute_residuals &&
        (driver_type == LstsqDriver::Gelsd || driver_type == LstsqDriver::Gelss)) {
        const auto* rank_ptr = rank.data_ptr<int64_t>();
        for (int64_t i = 0; i < rank.numel(); ++i) {
            if (rank_ptr[i] != n) {
                compute_residuals = false;
                break;
            }
        }
    }
    Tensor residuals;
    if (!compute_residuals) {
        residuals = Tensor::empty({0}, toRealValueType(B.dtype()), B.device());
    } else {
        residuals = Tensor::empty(
            cat_batch(batch, std::vector<int64_t>{nrhs}),
            toRealValueType(B.dtype()), B.device());
        run_linalg(B.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            using R = typename LinalgScalarTraits<T>::value_type;
            // Rows n..m-1 of the column-major working RHS hold the residual
            // vector of each right-hand side after the LAPACK call.
            const auto* src = B_work.data_ptr<T>();
            auto* dst = residuals.data_ptr<R>();
            for (int64_t i = 0; i < bs; ++i) {
                for (int64_t col = 0; col < nrhs; ++col) {
                    R value = R(0);
                    for (int64_t row = n; row < m; ++row) {
                        const T x = src[i * ldb * nrhs + col * ldb + row];
                        if constexpr (LinalgScalarTraits<T>::is_complex) {
                            value += static_cast<R>(std::norm(x));
                        } else {
                            value += x * x;
                        }
                    }
                    dst[i * nrhs + col] = value;
                }
            }
        });
    }
    return {solution, residuals, rank, singular_values};
}

// --------------------------------------------------------------- sytrf LDL --

template <typename scalar_t>
void apply_ldl_factor(const Tensor& LD, const Tensor& pivots, const Tensor& info,
                      char uplo, bool hermitian) {
    auto* a_data = LD.data_ptr<scalar_t>();
    auto* pivots_data = pivots.data_ptr<int32_t>();
    auto* info_data = info.data_ptr<int32_t>();
    const int64_t batch_size = batch_count_of(LD);
    const int64_t n = LD.size(-2);
    const int64_t lda = LD.stride(-1);
    const int64_t a_stride = LD.dim() > 2 ? LD.stride(-3) : 0;
    const int64_t pivots_stride = pivots.dim() > 1 ? pivots.stride(-2) : 0;

    int64_t lwork = -1;
    std::vector<scalar_t> work(1);
    std::vector<int64_t> ipiv(static_cast<size_t>(n));
    lapack_ldl_factor(uplo, hermitian, n, a_data, lda, ipiv.data(), work.data(), lwork);
    if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work[0].real()));
    } else {
        lwork = std::max<int64_t>(1, static_cast<int64_t>(work[0]));
    }
    work.resize(lwork);

    for (int64_t i = 0; i < batch_size; ++i) {
        scalar_t* a = &a_data[i * a_stride];
        int64_t err;
        err = lapack_ldl_factor(uplo, hermitian, n, a, lda, ipiv.data(), work.data(), lwork);
        for (int64_t j = 0; j < n; ++j)
            pivots_data[i * pivots_stride + j] = static_cast<int32_t>(ipiv[j]);
        info_data[i] = static_cast<int32_t>(err);
    }
}

std::tuple<Tensor, Tensor, Tensor> ldl_factor_impl(const Tensor& A, bool hermitian,
                                                   bool check_errors) {
    const char* api = check_errors ? "linalg.ldl_factor_ex" : "linalg.ldl_factor";
    require_lapack(api);
    square_check_inputs(A, api);
    Tensor LD = clone_batched_column_major(A);
    const auto batch = batch_shape_of(A);
    const int64_t n = A.size(-1);
    Tensor pivots = empty_pivots(A, batch, n);
    Tensor info = empty_info_like(A, batch);
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_ldl_factor<T>(LD, pivots, info, 'L', hermitian);
    });
    if (check_errors) linalg_check_errors(info, api, A.dim() == 2);
    return {LD.contiguous(), pivots, info};
}

Tensor ldl_solve_impl(const Tensor& LD, const Tensor& pivots, const Tensor& B,
                      bool hermitian) {
    const char* api = "linalg.ldl_solve";
    require_lapack(api);
    square_check_inputs(LD, api, "LD");
    check_is_matrix(B, api, "B");
    {
        Tensor pv64 = pivots.to(DType::Int64);
        const auto* pv = pv64.data_ptr<int64_t>();
        for (int64_t i = 0; i < pivots.numel(); ++i) {
            if (std::abs(pv[i]) < 1 || std::abs(pv[i]) > LD.size(-2)) {
                TP_THROW(RuntimeError, "Pivots given to ldl_solve must all satisfy |pivot| >= 1. "
                                       "Did you properly pass the result of ldl_factor?");
            }
        }
    }
    const auto batch = broadcast_batch(LD, B);
    Tensor B_work = clone_batched_column_major(expand_to_batch(B, batch));
    Tensor LD_work = clone_batched_column_major(expand_to_batch(LD, batch));
    Tensor piv32 = pivots.expand(cat_batch(batch, std::vector<int64_t>{LD.size(-2)})).to(DType::Int32);
    const int64_t n = LD.size(-2);
    const int64_t nrhs = B.size(-1);
    const int64_t bs = linear_batch_size(batch);
    run_linalg(LD.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const auto* a = LD_work.data_ptr<T>();
        auto* b = B_work.data_ptr<T>();
        const auto* piv = piv32.data_ptr<int32_t>();
        // A zero-size factor has nothing to solve and no legal leading
        // dimension to hand the library.
        if (n == 0 || nrhs == 0 || bs == 0) return;
        for (int64_t i = 0; i < bs; ++i) {
            std::vector<int64_t> ipiv(static_cast<size_t>(n));
            for (int64_t j = 0; j < n; ++j) ipiv[j] = piv[i * n + j];
            int64_t err;
            err = lapack_ldl_solve('L', hermitian, n, nrhs, &a[i * n * n], n,
                                    ipiv.data(), &b[i * n * nrhs], n);
            (void)err;
        }
    });
    return B_work.contiguous();
}

// ------------------------------------------------------------ lu with unpack

// A = P L U for any m x n matrix: the packed factorization unpacked into its
// permutation and its two triangles.
std::tuple<Tensor, Tensor, Tensor> linalg_lu_kernel(const Tensor& A, bool pivot) {
    require_lapack("linalg.lu");
    if (!pivot) {
        TP_THROW(RuntimeError, "linalg.lu: LU without pivoting is not implemented");
    }
    Tensor LU_tensor;
    Tensor pivots_tensor;
    std::tie(LU_tensor, pivots_tensor, std::ignore) =
        lu_factor_ex_impl(A, pivot, false, "linalg.lu");
    return ops::lu_unpack(LU_tensor, pivots_tensor, true, true);
}

// --------------------------------------------------------------- diagonal --

Tensor linalg_diagonal_kernel(const Tensor& A, int64_t offset, int64_t dim1, int64_t dim2) {
    const char* api = "linalg.diagonal";
    check_is_matrix(A, api);
    const int64_t ndim = A.dim();
    const auto norm_dim = [&](int64_t d) {
        const int64_t r = d < 0 ? d + ndim : d;
        if (r < 0 || r >= ndim) {
            TP_THROW(RuntimeError, "Dimension out of range (expected to be in range of [",
                     -ndim, ", ", ndim - 1, "], but got ", d, ")");
        }
        return r;
    };
    dim1 = norm_dim(dim1);
    dim2 = norm_dim(dim2);
    if (dim1 == dim2) {
        TP_THROW(RuntimeError, "linalg.diagonal: dimension 1 and dimension 2 cannot be equal");
    }
    const int64_t d1 = A.size(dim1);
    const int64_t d2 = A.size(dim2);
    const int64_t diag_len =
        offset >= 0 ? std::max<int64_t>(std::min(d1, d2 - offset), 0)
                    : std::max<int64_t>(std::min(d1 + offset, d2), 0);

    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i != dim1 && i != dim2) out_shape.push_back(A.size(i));
    }
    out_shape.push_back(diag_len);
    Tensor out = Tensor::empty(out_shape, A.dtype(), A.device());

    // Row-major strides of the output for flat iteration.
    std::vector<int64_t> ostrides(out_shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(out_shape.size()) - 2; i >= 0; --i)
        ostrides[i] = ostrides[i + 1] * out_shape[i + 1];

    // Map each output axis back to an input axis.
    std::vector<int64_t> in_strides(ndim);
    {
        std::vector<int64_t> istrides(ndim, 1);
        for (int64_t i = ndim - 2; i >= 0; --i) istrides[i] = istrides[i + 1] * A.size(i + 1);
        in_strides = istrides;
    }
    std::vector<int64_t> axis_map(out_shape.size());
    {
        size_t k = 0;
        for (int64_t i = 0; i < ndim; ++i)
            if (i != dim1 && i != dim2) axis_map[k++] = i;
    }

    const int64_t total = out.numel();
    run_linalg(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        const auto* src = A.data_ptr<T>();
        auto* dst = out.data_ptr<T>();
        std::vector<int64_t> idx(out_shape.size(), 0);
        for (int64_t linear = 0; linear < total; ++linear) {
            // Decompose into multi-index.
            int64_t rem = linear;
            int64_t t = -1;
            int64_t src_off = 0;
            for (size_t ax = 0; ax < out_shape.size(); ++ax) {
                idx[ax] = rem / ostrides[ax];
                rem -= idx[ax] * ostrides[ax];
                if (static_cast<int64_t>(ax) == static_cast<int64_t>(out_shape.size()) - 1) {
                    t = idx[ax];
                } else {
                    src_off += idx[ax] * in_strides[axis_map[ax]];
                }
            }
            src_off += (t + (offset >= 0 ? 0 : -offset)) * in_strides[dim1];
            src_off += (t + (offset >= 0 ? offset : 0)) * in_strides[dim2];
            dst[linear] = src[src_off];
        }
    });
    return out;
}

// ------------------------------------------------------- public composites --

std::tuple<Tensor, Tensor, Tensor> linalg_lu_factor_ex_kernel(const Tensor& A,
                                                              bool pivot,
                                                              bool check_errors) {
    return lu_factor_ex_impl(A, pivot, check_errors, "linalg.lu_factor_ex");
}

std::tuple<Tensor, Tensor> linalg_ldl_factor_kernel(const Tensor& A, bool hermitian) {
    auto [LD, pivots, info] = ldl_factor_impl(A, hermitian, false);
    linalg_check_errors(info, "linalg.ldl_factor", A.dim() == 2);
    return {LD, pivots};
}

std::tuple<Tensor, Tensor, Tensor> linalg_ldl_factor_ex_kernel(const Tensor& A,
                                                               bool hermitian,
                                                               bool check_errors) {
    return ldl_factor_impl(A, hermitian, check_errors);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CPU, LinalgKernels) {
    m.impl("_linalg_check_errors", linalg_check_errors_kernel);
    m.impl("linalg_cholesky_ex", linalg_cholesky_ex_kernel);
    m.impl("linalg_inv_ex", linalg_inv_ex_kernel);
    m.impl("_linalg_det", linalg_det_internal_kernel);
    m.impl("_linalg_det.result", linalg_det_internal_out_kernel);
    m.impl("_linalg_slogdet", linalg_slogdet_internal_kernel);
    m.impl("_linalg_slogdet.sign", linalg_slogdet_internal_out_kernel);
    m.impl("_linalg_solve_ex", linalg_solve_ex_internal_kernel);
    m.impl("_linalg_solve_ex.result", linalg_solve_ex_internal_out_kernel);
    m.impl("linalg_solve", linalg_solve_kernel);
    m.impl("linalg_lu_factor_ex", linalg_lu_factor_ex_kernel);
    m.impl("linalg_lu", linalg_lu_kernel);
    m.impl("linalg_lu_solve", linalg_lu_solve_kernel);
    m.impl("linalg_solve_triangular", linalg_solve_triangular_kernel);
    m.impl("_linalg_eigh", linalg_eigh_internal_kernel);
    m.impl("_linalg_eigh.eigenvalues", linalg_eigh_internal_out_kernel);
    m.impl("linalg_eigh.eigvals", linalg_eigh_eigvals_out_kernel);
    m.impl("linalg_eigvalsh.out", linalg_eigvalsh_out_kernel);
    m.impl("linalg_eig", linalg_eig_kernel);
    m.impl("linalg_eig.out", linalg_eig_out_kernel);
    m.impl("_linalg_eigvals", linalg_eigvals_kernel);
    m.impl("linalg_eigvals.out", linalg_eigvals_out_kernel);
    m.impl("_linalg_svd", linalg_svd_internal_kernel);
    m.impl("_linalg_svd.U", linalg_svd_internal_out_kernel);
    m.impl("linalg_svd.U", linalg_svd_out_kernel);
    m.impl("linalg_svdvals.out", linalg_svdvals_out_kernel);
    m.impl("linalg_lstsq", linalg_lstsq_kernel);
    m.impl("linalg_polar", linalg_polar_kernel);
    m.impl("linalg_polar.out", linalg_polar_out_kernel);
    m.impl("linalg_qr", linalg_qr_kernel);
    m.impl("linalg_qr.out", linalg_qr_out_kernel);
    m.impl("linalg_householder_product", linalg_householder_product_kernel);
    m.impl("linalg_householder_product.out", linalg_householder_product_out_kernel);
    m.impl("linalg_ldl_factor", linalg_ldl_factor_kernel);
    m.impl("linalg_ldl_factor_ex", linalg_ldl_factor_ex_kernel);
    m.impl("linalg_ldl_solve", ldl_solve_impl);
    m.impl("linalg_diagonal", linalg_diagonal_kernel);
}

}  // namespace cpu
}  // namespace tensorplay
