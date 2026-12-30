// Native Apple Silicon MPS Linear Algebra, LAPACK (Apple Accelerate ILP64 on
// Unified Memory), and Quantum State Simulation kernels.
//
// Architecture:
// - Unified Memory (`MTLStorageModeShared`) allows Apple Accelerate ILP64
//   LAPACK / CBLAS routines to operate directly on MPS tensor buffers after
//   `tensorplay::mps::synchronizeHostAccess()` with zero host-device copies
//   and zero CPU tensor allocations.
// - Batched factorizations (`batch > 1`) fan out across Apple Silicon cores
//   using Grand Central Dispatch (`dispatch_apply`) with per-iteration
//   workspaces and exception-free status recording.
// - High-level compositions (`polar`, `matrix_sqrth`, `pinv`, `matrix_rank`,
//   `cond`, `matrix_norm`, `norm`, `nuclear_norm`, `matrix_power`, `vander`,
//   `multi_dot`, `tensorinv`, `tensorsolve`, `lu_unpack`) run natively on
//   Metal GPU for Metal-native dtypes (`Float32`, `Float16`, `BFloat16`,
//   `ComplexFloat` GEMM) and cleanly on unified memory for `Float64` /
//   `ComplexDouble` / complex elementwise steps.

#include "Tensor.h"
#include "Complex.h"
#include "DTypeNames.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Scalar.h"
#include "TypePromotion.h"
#include "Utils.h"
#include "cpu/Lapack.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSStream.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include "../LuUnpackShared.h"

#include <dispatch/dispatch.h>
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensorplay {
namespace mps {

namespace ops = tensorplay::tpx::ops;
namespace detail_lu = tensorplay::lu_unpack_detail;

namespace {

// ---------------------------------------------------------------------------
// GCD batched dispatcher (no ObjC block structured-binding captures, never
// throws across GCD boundary — callers must record errors via status arrays
// or std::atomic and throw after mps_parallel_for returns).
// ---------------------------------------------------------------------------
template <typename Fn>
void mps_parallel_for(int64_t count, Fn&& fn) {
  if (count <= 0) return;
  if (count == 1) {
    fn(0);
    return;
  }
  auto* fn_ptr = &fn;
  dispatch_apply(static_cast<size_t>(count),
                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(size_t idx) {
                   (*fn_ptr)(static_cast<int64_t>(idx));
                 });
}

// ---------------------------------------------------------------------------
// Direct Apple Accelerate ILP64 symbol lookup for routines not already in
// cpu/Lapack.h (`ormqr`/`unmqr` and FP64/ComplexDouble CBLAS GEMM).
// ---------------------------------------------------------------------------
struct AccelerateExtSymbols {
  void* sormqr = nullptr;
  void* dormqr = nullptr;
  void* cunmqr = nullptr;
  void* zunmqr = nullptr;
  void* dgemm = nullptr;
  void* cgemm = nullptr;
  void* zgemm = nullptr;
};

void* resolve_accel_sym(void* handle, const char* base) {
  if (!handle) return nullptr;
  char buf[128];
  const char* patterns[] = {
      "%s$NEWLAPACK$ILP64",
      "%s_$NEWLAPACK$ILP64",
      "scipy_%s_64_",
      "%s_64_",
      "%s_",
      "%s",
  };
  for (const char* pat : patterns) {
    std::snprintf(buf, sizeof(buf), pat, base);
    if (void* p = dlsym(handle, buf)) return p;
  }
  return nullptr;
}

const AccelerateExtSymbols& get_accelerate_ext() {
  static AccelerateExtSymbols syms;
  static std::once_flag once;
  std::call_once(once, []() {
    void* handle = dlopen(
        "/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate",
        RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
      handle = RTLD_DEFAULT;
    }
    syms.sormqr = resolve_accel_sym(handle, "sormqr");
    syms.dormqr = resolve_accel_sym(handle, "dormqr");
    syms.cunmqr = resolve_accel_sym(handle, "cunmqr");
    syms.zunmqr = resolve_accel_sym(handle, "zunmqr");
    syms.dgemm = resolve_accel_sym(handle, "cblas_dgemm");
    syms.cgemm = resolve_accel_sym(handle, "cblas_cgemm");
    syms.zgemm = resolve_accel_sym(handle, "cblas_zgemm");
  });
  return syms;
}

// ---------------------------------------------------------------------------
// Scalar traits & dtype dispatch helpers
// ---------------------------------------------------------------------------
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
inline typename LinalgScalarTraits<T>::value_type linalg_abs(const T& v) {
  return std::abs(v);
}

template <typename T>
inline T linalg_conj(const T& v) {
  if constexpr (LinalgScalarTraits<T>::is_complex) {
    return T(v.real(), -v.imag());
  } else {
    return v;
  }
}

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
               " for real linalg on MPS");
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
               " for linalg on MPS");
  }
}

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
               " for complex linalg on MPS");
  }
}

inline bool is_metal_native_real_float(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 || dt == DType::BFloat16;
}

inline bool is_metal_native_gemm_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float16 ||
         dt == DType::BFloat16 || dt == DType::ComplexFloat;
}

inline bool linalg_decomposition_dtype(DType dt) {
  return dt == DType::Float32 || dt == DType::Float64 ||
         dt == DType::ComplexFloat || dt == DType::ComplexDouble;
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

// ---------------------------------------------------------------------------
// Typed ILP64 LAPACK dispatch wrappers (backed by cpu::lapack_* / Accelerate)
// ---------------------------------------------------------------------------
template <typename T>
int64_t mps_lapack_getrf(int64_t m, int64_t n, T* a, int64_t lda,
                         int64_t* ipiv) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_sgetrf(m, n, a, lda, ipiv);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dgetrf(m, n, a, lda, ipiv);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cgetrf(m, n, a, lda, ipiv);
  } else {
    return cpu::lapack_zgetrf(m, n, a, lda, ipiv);
  }
}

template <typename T>
int64_t mps_lapack_getrs(char trans, int64_t n, int64_t nrhs, const T* a,
                         int64_t lda, const int64_t* ipiv, T* b, int64_t ldb) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_sgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb);
  } else {
    return cpu::lapack_zgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb);
  }
}

template <typename T>
int64_t mps_lapack_potrf(char uplo, int64_t n, T* a, int64_t lda) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_spotrf(uplo, n, a, lda);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dpotrf(uplo, n, a, lda);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cpotrf(uplo, n, a, lda);
  } else {
    return cpu::lapack_zpotrf(uplo, n, a, lda);
  }
}

template <typename T>
void mps_lapack_trsm(int64_t order, char side, char uplo, char transa,
                     char diag, int64_t m, int64_t n, const T* a, int64_t lda,
                     T* b, int64_t ldb) {
  const int64_t side_code = (side == 'L') ? 141 : 142;
  const int64_t uplo_code = (uplo == 'U') ? 121 : 122;
  const int64_t trans_code =
      (transa == 'N') ? 111 : ((transa == 'T') ? 112 : 113);
  const int64_t diag_code = (diag == 'U') ? 132 : 131;
  if constexpr (std::is_same_v<T, float>) {
    cpu::lapack_strsm(order, side_code, uplo_code, trans_code, diag_code, m, n,
                      1.0f, a, lda, b, ldb);
  } else if constexpr (std::is_same_v<T, double>) {
    cpu::lapack_dtrsm(order, side_code, uplo_code, trans_code, diag_code, m, n,
                      1.0, a, lda, b, ldb);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    const complex<float> alpha(1.0f, 0.0f);
    cpu::lapack_ctrsm(order, side_code, uplo_code, trans_code, diag_code, m, n,
                      &alpha, a, lda, b, ldb);
  } else {
    const complex<double> alpha(1.0, 0.0);
    cpu::lapack_ztrsm(order, side_code, uplo_code, trans_code, diag_code, m, n,
                      &alpha, a, lda, b, ldb);
  }
}

template <typename T>
int64_t mps_lapack_geqrf(int64_t m, int64_t n, T* a, int64_t lda, T* tau,
                         T* work, int64_t lwork) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_sgeqrf(m, n, a, lda, tau, work, lwork);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dgeqrf(m, n, a, lda, tau, work, lwork);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cgeqrf(m, n, a, lda, tau, work, lwork);
  } else {
    return cpu::lapack_zgeqrf(m, n, a, lda, tau, work, lwork);
  }
}

template <typename T>
int64_t mps_lapack_orgqr(int64_t m, int64_t n, int64_t k, T* a, int64_t lda,
                         const T* tau, T* work, int64_t lwork) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_sorgqr(m, n, k, a, lda, tau, work, lwork);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dorgqr(m, n, k, a, lda, tau, work, lwork);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cungqr(m, n, k, a, lda, tau, work, lwork);
  } else {
    return cpu::lapack_zungqr(m, n, k, a, lda, tau, work, lwork);
  }
}

template <typename T>
bool has_ormqr_symbol() {
  const auto& syms = get_accelerate_ext();
  if constexpr (std::is_same_v<T, float>) return syms.sormqr != nullptr;
  else if constexpr (std::is_same_v<T, double>) return syms.dormqr != nullptr;
  else if constexpr (std::is_same_v<T, complex<float>>)
    return syms.cunmqr != nullptr;
  else
    return syms.zunmqr != nullptr;
}

template <typename T>
int64_t mps_lapack_ormqr(char side, char trans, int64_t m, int64_t n, int64_t k,
                         const T* a, int64_t lda, const T* tau, T* c,
                         int64_t ldc, T* work, int64_t lwork) {
  const auto& syms = get_accelerate_ext();
  void* fn_raw = nullptr;
  if constexpr (std::is_same_v<T, float>) fn_raw = syms.sormqr;
  else if constexpr (std::is_same_v<T, double>) fn_raw = syms.dormqr;
  else if constexpr (std::is_same_v<T, complex<float>>) fn_raw = syms.cunmqr;
  else fn_raw = syms.zunmqr;
  int64_t info = 0;
  using FnT = void (*)(const char*, const char*, const int64_t*, const int64_t*,
                       const int64_t*, const T*, const int64_t*, const T*, T*,
                       const int64_t*, T*, const int64_t*, int64_t*);
  reinterpret_cast<FnT>(fn_raw)(&side, &trans, &m, &n, &k, a, &lda, tau, c,
                                &ldc, work, &lwork, &info);
  return info;
}

enum class LstsqDriver { Gels, Gelsy, Gelsd, Gelss };

template <typename T>
int64_t mps_lapack_gels(char trans, int64_t m, int64_t n, int64_t nrhs, T* a,
                        int64_t lda, T* b, int64_t ldb, T* work,
                        int64_t lwork) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_sgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork);
  } else {
    return cpu::lapack_zgels(trans, m, n, nrhs, a, lda, b, ldb, work, lwork);
  }
}

template <typename T>
int64_t mps_lapack_gelsy(int64_t m, int64_t n, int64_t nrhs, T* a, int64_t lda,
                         T* b, int64_t ldb, int64_t* jpvt,
                         typename LinalgScalarTraits<T>::value_type rcond,
                         int64_t* rank, T* work, int64_t lwork,
                         typename LinalgScalarTraits<T>::value_type* rwork) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_sgelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                              work, lwork);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dgelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                              work, lwork);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cgelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                              work, lwork, rwork);
  } else {
    return cpu::lapack_zgelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                              work, lwork, rwork);
  }
}

template <typename T>
int64_t mps_lapack_gelsd(int64_t m, int64_t n, int64_t nrhs, T* a, int64_t lda,
                         T* b, int64_t ldb,
                         typename LinalgScalarTraits<T>::value_type* s,
                         typename LinalgScalarTraits<T>::value_type rcond,
                         int64_t* rank, T* work, int64_t lwork,
                         typename LinalgScalarTraits<T>::value_type* rwork,
                         int64_t* iwork) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_sgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork, iwork);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork, iwork);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork, rwork, iwork);
  } else {
    return cpu::lapack_zgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork, rwork, iwork);
  }
}

template <typename T>
int64_t mps_lapack_gelss(int64_t m, int64_t n, int64_t nrhs, T* a, int64_t lda,
                         T* b, int64_t ldb,
                         typename LinalgScalarTraits<T>::value_type* s,
                         typename LinalgScalarTraits<T>::value_type rcond,
                         int64_t* rank, T* work, int64_t lwork,
                         typename LinalgScalarTraits<T>::value_type* rwork) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_sgelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dgelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return cpu::lapack_cgelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork, rwork);
  } else {
    return cpu::lapack_zgelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork, rwork);
  }
}

template <typename T>
int64_t mps_lapack_lstsq_call(
    LstsqDriver driver, int64_t m, int64_t n, int64_t nrhs, T* a, int64_t lda,
    T* b, int64_t ldb, T* work, int64_t lwork, int64_t* jpvt,
    typename LinalgScalarTraits<T>::value_type rcond, int64_t* rank,
    typename LinalgScalarTraits<T>::value_type* rwork,
    typename LinalgScalarTraits<T>::value_type* s, int64_t* iwork) {
  switch (driver) {
    case LstsqDriver::Gels:
      return mps_lapack_gels('N', m, n, nrhs, a, lda, b, ldb, work, lwork);
    case LstsqDriver::Gelsy:
      return mps_lapack_gelsy(m, n, nrhs, a, lda, b, ldb, jpvt, rcond, rank,
                              work, lwork, rwork);
    case LstsqDriver::Gelsd:
      return mps_lapack_gelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork, rwork, iwork);
    case LstsqDriver::Gelss:
      return mps_lapack_gelss(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work,
                              lwork, rwork);
  }
  return -1;
}

template <typename T>
int64_t mps_lapack_ldl_factor(char uplo, bool hermitian, int64_t n, T* a,
                              int64_t lda, int64_t* ipiv, T* work,
                              int64_t lwork) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_ssytrf(uplo, n, a, lda, ipiv, work, lwork);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dsytrf(uplo, n, a, lda, ipiv, work, lwork);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return hermitian ? cpu::lapack_chetrf(uplo, n, a, lda, ipiv, work, lwork)
                     : cpu::lapack_csytrf(uplo, n, a, lda, ipiv, work, lwork);
  } else {
    return hermitian ? cpu::lapack_zhetrf(uplo, n, a, lda, ipiv, work, lwork)
                     : cpu::lapack_zsytrf(uplo, n, a, lda, ipiv, work, lwork);
  }
}

template <typename T>
int64_t mps_lapack_ldl_solve(char uplo, bool hermitian, int64_t n, int64_t nrhs,
                             const T* a, int64_t lda, const int64_t* ipiv, T* b,
                             int64_t ldb) {
  if constexpr (std::is_same_v<T, float>) {
    return cpu::lapack_ssytrs(uplo, n, nrhs, a, lda, ipiv, b, ldb);
  } else if constexpr (std::is_same_v<T, double>) {
    return cpu::lapack_dsytrs(uplo, n, nrhs, a, lda, ipiv, b, ldb);
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    return hermitian ? cpu::lapack_chetrs(uplo, n, nrhs, a, lda, ipiv, b, ldb)
                     : cpu::lapack_csytrs(uplo, n, nrhs, a, lda, ipiv, b, ldb);
  } else {
    return hermitian ? cpu::lapack_zhetrs(uplo, n, nrhs, a, lda, ipiv, b, ldb)
                     : cpu::lapack_zsytrs(uplo, n, nrhs, a, lda, ipiv, b, ldb);
  }
}

// ---------------------------------------------------------------------------
// Shape & layout helpers
// ---------------------------------------------------------------------------
inline void check_is_matrix(const Tensor& A, const char* fn,
                            const char* arg = "A") {
  if (A.dim() < 2) {
    TP_THROW(RuntimeError, fn, ": The input tensor ", arg,
             " must have at least 2 dimensions.");
  }
}

inline void square_check_inputs(const Tensor& A, const char* fn,
                                const char* arg = "A") {
  check_is_matrix(A, fn, arg);
  if (A.size(-1) != A.size(-2)) {
    TP_THROW(RuntimeError, fn, ": ", arg,
             " must be batches of square matrices, but they are ",
             A.size(-2), " by ", A.size(-1), " matrices");
  }
}

inline void check_inputs_solver(const Tensor& A, const Tensor& B, bool left,
                                const char* fn) {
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
    TP_THROW(RuntimeError, fn,
             ": Incompatible shapes of A and B for the equation ",
             left ? "AX = B" : "XA = B", " (", A.size(-2), "x", A.size(-1),
             " and ", B.size(-2), "x", B.size(-1), ")");
  }
}

std::vector<int64_t> shape_of(const Tensor& t) {
  return static_cast<std::vector<int64_t>>(t.shape());
}

std::vector<int64_t> batch_shape_of(const Tensor& t) {
  const Size s = t.shape();
  return std::vector<int64_t>(s.begin(), s.end() - 2);
}

int64_t matrix_stride_of(const Tensor& t) { return t.size(-1) * t.size(-2); }

int64_t linear_batch_size(const std::vector<int64_t>& batch) {
  return static_cast<int64_t>(std::accumulate(batch.begin(), batch.end(),
                                              int64_t{1},
                                              std::multiplies<int64_t>()));
}

int64_t batch_count_of(const Tensor& t) {
  const int64_t plane = matrix_stride_of(t);
  return plane == 0 ? 0 : t.numel() / plane;
}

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

std::vector<int64_t> broadcast_batch(const Tensor& a, const Tensor& b) {
  const auto as = batch_shape_of(a);
  const auto bs = batch_shape_of(b);
  const size_t rank = std::max(as.size(), bs.size());
  std::vector<int64_t> out(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t da =
        i < rank - as.size() ? 1 : as[i - (rank - as.size())];
    const int64_t db =
        i < rank - bs.size() ? 1 : bs[i - (rank - bs.size())];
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

// Column-major copy on MPS unified memory: logical shape (..., M, N) with
// element (r, c) stored at offset r + c * M inside each matrix plane.
// Always allocates a fresh owned buffer (even when src is already column-major,
// e.g. A.transpose(-2, -1) in _linalg_det/_linalg_slogdet or user A.mT) so
// in-place LAPACK routines never mutate caller storage.
Tensor clone_batched_column_major(const Tensor& src) {
  auto result = src.transpose(-2, -1).clone();
  return result.transpose(-2, -1);
}

Tensor empty_column_major(std::vector<int64_t> shape, DType dt, Device dev) {
  std::swap(shape[shape.size() - 2], shape[shape.size() - 1]);
  return Tensor::empty(shape, dt, dev).transpose(-2, -1);
}

Tensor empty_info_like(const Tensor& proto, const std::vector<int64_t>& batch) {
  return Tensor::zeros(batch, DType::Int32, proto.device());
}

Tensor empty_pivots(const Tensor& proto, const std::vector<int64_t>& batch,
                    int64_t k) {
  std::vector<int64_t> shape = batch;
  shape.push_back(k);
  return Tensor::zeros(shape, DType::Int32, proto.device());
}

// ---------------------------------------------------------------------------
// Unified-memory helpers for dtypes outside Metal's native FP32/FP16/BF16
// elementwise/GEMM shaders (`Float64`, `ComplexFloat`, `ComplexDouble`).
// ---------------------------------------------------------------------------
Tensor mps_conj_copy(const Tensor& src) {
  if (!isComplexType(src.dtype())) return src;
  if (src.dtype() == DType::ComplexFloat || src.dtype() == DType::ComplexHalf) {
    return ops::conj_physical(src);
  }
  Tensor src_c = src.contiguous();
  Tensor out = Tensor::empty(shape_of(src_c), src_c.dtype(), src_c.device());
  const int64_t n = src_c.numel();
  if (n == 0) return out;
  synchronizeHostAccess();
  const auto* in_ptr = src_c.data_ptr<complex<double>>();
  auto* out_ptr = out.data_ptr<complex<double>>();
  for (int64_t i = 0; i < n; ++i) {
    out_ptr[i] = complex<double>(in_ptr[i].real(), -in_ptr[i].imag());
  }
  return out;
}

Tensor mps_mH(const Tensor& src) {
  if (!isComplexType(src.dtype())) {
    return src.transpose(-2, -1);
  }
  return mps_conj_copy(src).transpose(-2, -1);
}

Tensor mps_batched_eye(const std::vector<int64_t>& shape, DType dt,
                       Device dev) {
  const int64_t m = shape[shape.size() - 2];
  const int64_t n = shape[shape.size() - 1];
  const int64_t k = std::min(m, n);
  if (is_metal_native_real_float(dt)) {
    Tensor eye2d = ops::eye(m, n, dt, std::optional<Device>(dev), false);
    if (shape.size() == 2) return eye2d;
    return eye2d.expand(shape).contiguous();
  }
  Tensor out = Tensor::empty(shape, dt, dev);
  const int64_t plane = m * n;
  const int64_t bs = plane == 0 ? 0 : out.numel() / plane;
  if (out.numel() == 0) return out;
  synchronizeHostAccess();
  if (linalg_decomposition_dtype(dt)) {
    run_linalg(dt, [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      auto* p = out.data_ptr<T>();
      std::memset(p, 0, static_cast<size_t>(out.numel()) * sizeof(T));
      mps_parallel_for(bs, [&](int64_t b) {
        T* mat = p + b * plane;
        for (int64_t d = 0; d < k; ++d) mat[d * n + d] = T(1);
      });
    });
  } else {
    Tensor eye_f32 = ops::eye(m, n, DType::Float32, std::optional<Device>(dev),
                              false);
    if (shape.size() > 2) eye_f32 = eye_f32.expand(shape).contiguous();
    out.copy_(eye_f32.to(dt));
  }
  return out;
}

template <typename T>
void row_major_gemm_single(int64_t m, int64_t n, int64_t k, const T* a,
                           const T* b, T* c) {
  if (m == 0 || n == 0) return;
  if (k == 0) {
    std::memset(c, 0, static_cast<size_t>(m * n) * sizeof(T));
    return;
  }
  const auto& syms = get_accelerate_ext();
  constexpr int64_t kRowMajor = 101;
  constexpr int64_t kNoTrans = 111;
  if constexpr (std::is_same_v<T, double>) {
    if (syms.dgemm) {
      using FnT = void (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           double, const double*, int64_t, const double*,
                           int64_t, double, double*, int64_t);
      reinterpret_cast<FnT>(syms.dgemm)(kRowMajor, kNoTrans, kNoTrans, m, n, k,
                                        1.0, a, k, b, n, 0.0, c, n);
      return;
    }
  } else if constexpr (std::is_same_v<T, complex<float>>) {
    if (syms.cgemm) {
      const complex<float> alpha(1.0f, 0.0f);
      const complex<float> beta(0.0f, 0.0f);
      using FnT = void (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           const complex<float>*, const complex<float>*,
                           int64_t, const complex<float>*, int64_t,
                           const complex<float>*, complex<float>*, int64_t);
      reinterpret_cast<FnT>(syms.cgemm)(kRowMajor, kNoTrans, kNoTrans, m, n, k,
                                        &alpha, a, k, b, n, &beta, c, n);
      return;
    }
  } else if constexpr (std::is_same_v<T, complex<double>>) {
    if (syms.zgemm) {
      const complex<double> alpha(1.0, 0.0);
      const complex<double> beta(0.0, 0.0);
      using FnT = void (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           const complex<double>*, const complex<double>*,
                           int64_t, const complex<double>*, int64_t,
                           const complex<double>*, complex<double>*, int64_t);
      reinterpret_cast<FnT>(syms.zgemm)(kRowMajor, kNoTrans, kNoTrans, m, n, k,
                                        &alpha, a, k, b, n, &beta, c, n);
      return;
    }
  }
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      T acc = T(0);
      for (int64_t p = 0; p < k; ++p) {
        acc += a[i * k + p] * b[p * n + j];
      }
      c[i * n + j] = acc;
    }
  }
}

// Batched matrix multiply supporting all Metal-native dtypes on GPU (including
// ComplexFloat via BlasKernels.mm) and Float64/ComplexDouble on unified memory
// via Apple Accelerate CBLAS GEMM.
Tensor mps_batched_matmul(const Tensor& A, const Tensor& B) {
  if (is_metal_native_gemm_dtype(A.dtype())) {
    return ops::matmul(A, B);
  }
  if (A.dim() < 2 || B.dim() < 2) {
    return ops::matmul(A, B);
  }
  const auto batch = broadcast_batch(A, B);
  const int64_t m = A.size(-2);
  const int64_t k = A.size(-1);
  const int64_t n = B.size(-1);
  Tensor A_c = expand_to_batch(A, batch).contiguous();
  Tensor B_c = expand_to_batch(B, batch).contiguous();
  Tensor out =
      Tensor::empty(cat_batch(batch, {m, n}), A.dtype(), A.device());
  const int64_t bs = linear_batch_size(batch);
  if (bs == 0 || m == 0 || n == 0) return out;
  synchronizeHostAccess();
  run_linalg(A.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const T* ap = A_c.data_ptr<T>();
    const T* bp = B_c.data_ptr<T>();
    T* cp = out.data_ptr<T>();
    const int64_t ams = m * k;
    const int64_t bms = k * n;
    const int64_t cms = m * n;
    mps_parallel_for(bs, [&](int64_t bi) {
      row_major_gemm_single<T>(m, n, k, ap + bi * ams, bp + bi * bms,
                               cp + bi * cms);
    });
  });
  return out;
}

Tensor mps_abs_real(const Tensor& src) {
  if (is_metal_native_real_float(src.dtype())) {
    return ops::abs(src);
  }
  Tensor src_c = src.contiguous();
  const DType rdt = toRealValueType(src_c.dtype());
  Tensor out = Tensor::empty(shape_of(src_c), rdt, src_c.device());
  const int64_t n = src_c.numel();
  if (n == 0) return out;
  synchronizeHostAccess();
  run_linalg(src_c.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    using R = typename LinalgScalarTraits<T>::value_type;
    const T* ip = src_c.data_ptr<T>();
    R* op = out.data_ptr<R>();
    for (int64_t i = 0; i < n; ++i) {
      op[i] = static_cast<R>(std::abs(ip[i]));
    }
  });
  return out;
}

// ---------------------------------------------------------------------------
// _linalg_check_errors (direct unified-memory scan, zero CPU bounce)
// ---------------------------------------------------------------------------
void linalg_check_errors(const Tensor& infos, std::string_view api_name,
                         bool is_matrix) {
  if (!infos.defined() || infos.numel() == 0) return;
  Tensor info_c = infos.is_contiguous() ? infos : infos.contiguous();
  if (info_c.dtype() != DType::Int32) {
    info_c = info_c.to(DType::Int32).contiguous();
  }
  synchronizeHostAccess();
  const int32_t* ptr = info_c.data_ptr<int32_t>();
  const int64_t n = info_c.numel();

  int64_t info = 0;
  std::string batch_str;
  if (is_matrix) {
    info = static_cast<int64_t>(ptr[0]);
    if (info == 0) return;
  } else {
    bool found = false;
    for (int64_t i = 0; i < n; ++i) {
      if (ptr[i] != 0) {
        info = static_cast<int64_t>(ptr[i]);
        batch_str = ": (Batch element " + std::to_string(i) + ")";
        found = true;
        break;
      }
    }
    if (!found) return;
  }

  if (info < 0) {
    if (api_name.find("svd") != std::string_view::npos) {
      TP_THROW(RuntimeError, api_name, batch_str,
               ": The algorithm failed to converge because the input matrix "
               "contained non-finite values.");
    }
    TP_THROW(RuntimeError, api_name, batch_str, ": Argument ", -info,
             " has illegal value. Most certainly there is a bug in the "
             "implementation calling the backend library.");
  } else if (info > 0) {
    if (api_name.find("inv") != std::string_view::npos) {
      TP_THROW(RuntimeError, api_name, batch_str, ": The diagonal element ",
               info,
               " is zero, the inversion could not be completed because the "
               "input matrix is singular.");
    } else if (api_name.find("solve") != std::string_view::npos &&
               api_name.find("lu_solve") == std::string_view::npos) {
      TP_THROW(RuntimeError, api_name, batch_str,
               ": The solver failed because the input matrix is singular.");
    } else if (api_name.find("cholesky") != std::string_view::npos) {
      TP_THROW(RuntimeError, api_name, batch_str,
               ": The factorization could not be completed because the input "
               "is not positive-definite (the leading minor of order ",
               info, " is not positive-definite).");
    } else if (api_name.find("svd") != std::string_view::npos) {
      TP_THROW(RuntimeError, api_name, batch_str,
               ": The algorithm failed to converge because the input matrix is "
               "ill-conditioned or has too many repeated singular values "
               "(error code: ",
               info, ").");
    } else if (api_name.find("eig") != std::string_view::npos ||
               api_name.find("syevd") != std::string_view::npos) {
      TP_THROW(RuntimeError, api_name, batch_str,
               ": The algorithm failed to converge because the input matrix is "
               "ill-conditioned or has too many repeated eigenvalues (error "
               "code: ",
               info, ").");
    } else if (api_name.find("lstsq") != std::string_view::npos) {
      TP_THROW(RuntimeError, api_name, batch_str,
               ": The least squares solution could not be computed because the "
               "input matrix does not have full rank (error code: ",
               info, ").");
    } else if (api_name.find("lu_factor") != std::string_view::npos) {
      TP_THROW(RuntimeError, api_name, batch_str, ": U[", info, ",", info,
               "] is zero and using it on lu_solve would result in a division "
               "by zero. If you still want to perform the factorization, "
               "consider calling linalg.lu(A, pivot) or "
               "linalg.lu_factor_ex(A, pivot)");
    } else {
      TP_THROW(RuntimeError, api_name, batch_str, ": failed with error code ",
               info, ".");
    }
  }
}

void linalg_check_errors_mps(const Tensor& infos, const std::string& api_name,
                             bool is_matrix) {
  linalg_check_errors(infos, api_name, is_matrix);
}

// ---------------------------------------------------------------------------
// LU factorization (getrf)
// ---------------------------------------------------------------------------
template <typename scalar_t>
void apply_lu_factor(const Tensor& input, const Tensor& pivots,
                     const Tensor& infos) {
  const int64_t batch_size = batch_count_of(input);
  const int64_t m = input.size(-2);
  const int64_t n = input.size(-1);
  if (batch_size == 0 || m == 0 || n == 0) return;

  synchronizeHostAccess();
  auto* input_data = input.data_ptr<scalar_t>();
  auto* pivots_data = pivots.data_ptr<int32_t>();
  auto* infos_data = infos.data_ptr<int32_t>();
  const int64_t input_matrix_stride = matrix_stride_of(input);
  const int64_t pivots_stride = pivots.size(-1);
  const int64_t lda = std::max<int64_t>(1, m);

  mps_parallel_for(batch_size, [&](int64_t i) {
    scalar_t* a = &input_data[i * input_matrix_stride];
    int32_t* piv = &pivots_data[i * pivots_stride];
    std::vector<int64_t> ipiv(static_cast<size_t>(pivots_stride));
    const int64_t info = mps_lapack_getrf(m, n, a, lda, ipiv.data());
    for (int64_t j = 0; j < pivots_stride; ++j) {
      piv[j] = static_cast<int32_t>(ipiv[static_cast<size_t>(j)]);
    }
    infos_data[i] = static_cast<int32_t>(info);
  });
}

std::tuple<Tensor, Tensor, Tensor> lu_factor_ex_impl(const Tensor& A,
                                                     bool pivot,
                                                     bool check_errors,
                                                     const char* api_name) {
  cpu::require_lapack(api_name);
  check_is_matrix(A, api_name);
  if (!pivot) {
    TP_THROW(RuntimeError, api_name,
             ": LU without pivoting is not implemented on MPS");
  }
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

std::tuple<Tensor, Tensor, Tensor> linalg_lu_factor_ex_mps(const Tensor& A,
                                                           bool pivot,
                                                           bool check_errors) {
  return lu_factor_ex_impl(A, pivot, check_errors, "linalg.lu_factor_ex");
}

// ---------------------------------------------------------------------------
// lu_unpack & linalg_lu
// ---------------------------------------------------------------------------
Tensor replay_pivots_mps(const Tensor& pivots, int64_t m, int64_t k) {
  const Tensor source = pivots.contiguous();
  std::vector<int64_t> sizes = shape_of(source);
  sizes.back() = m;
  Tensor perm = Tensor::empty(sizes, DType::Int64, source.device());
  const int64_t batch = perm.numel() / std::max<int64_t>(m, 1);
  if (perm.numel() == 0) return perm;

  synchronizeHostAccess();
  const int32_t* pivot_data = source.data_ptr<int32_t>();
  int64_t* perm_data = perm.data_ptr<int64_t>();
  std::atomic<int64_t> bad_pivot{0};
  std::atomic<bool> has_error{false};
  mps_parallel_for(batch, [&](int64_t b) {
    int64_t* row = perm_data + b * m;
    std::iota(row, row + m, int64_t(0));
    const int32_t* pivot_row = pivot_data + b * k;
    for (int64_t i = 0; i < k; ++i) {
      const int64_t target = static_cast<int64_t>(pivot_row[i]) - 1;
      if (target < 0 || target >= m) {
        bool expected = false;
        if (has_error.compare_exchange_strong(expected, true)) {
          bad_pivot.store(static_cast<int64_t>(pivot_row[i]));
        }
        return;
      }
      std::swap(row[i], row[target]);
    }
  });
  if (has_error.load()) {
    TP_THROW(RuntimeError, "lu_unpack: pivots must lie between 1 and ", m,
             " inclusive (got ", bad_pivot.load(), ")");
  }
  return perm;
}

std::tuple<Tensor, Tensor, Tensor> lu_unpack_mps(const Tensor& LU,
                                                 const Tensor& pivots,
                                                 bool unpack_data,
                                                 bool unpack_pivots) {
  const detail_lu::LuShape shape =
      detail_lu::validate(LU, pivots, unpack_pivots);
  const auto batch = batch_shape_of(LU);
  const int64_t bs = linear_batch_size(batch);

  Tensor P;
  if (unpack_pivots) {
    const Tensor perm = replay_pivots_mps(pivots, shape.m, shape.k);
    if (is_metal_native_real_float(LU.dtype())) {
      P = detail_lu::permutation_matrix(perm, LU, shape);
    } else {
      std::vector<int64_t> p_shape = cat_batch(batch, {shape.m, shape.m});
      P = Tensor::empty(p_shape, LU.dtype(), LU.device());
      if (P.numel() > 0) {
        synchronizeHostAccess();
        const int64_t* perm_ptr = perm.data_ptr<int64_t>();
        run_linalg(LU.dtype(), [&](auto tag) {
          using T = std::remove_pointer_t<decltype(tag)>;
          T* p_ptr = P.data_ptr<T>();
          std::memset(p_ptr, 0, static_cast<size_t>(P.numel()) * sizeof(T));
          const int64_t p_stride = shape.m * shape.m;
          mps_parallel_for(bs, [&](int64_t b) {
            const int64_t* pr = perm_ptr + b * shape.m;
            T* pm = p_ptr + b * p_stride;
            for (int64_t col = 0; col < shape.m; ++col) {
              pm[pr[col] * shape.m + col] = T(1);
            }
          });
        });
      }
    }
  } else {
    P = Tensor::empty({0}, LU.dtype(), LU.device());
  }

  Tensor L;
  Tensor U;
  if (unpack_data) {
    if (is_metal_native_real_float(LU.dtype())) {
      std::tie(L, U) = detail_lu::split_triangles(LU, shape);
    } else {
      Tensor LU_c = LU.contiguous();
      L = Tensor::empty(cat_batch(batch, {shape.m, shape.k}), LU.dtype(),
                        LU.device());
      U = Tensor::empty(cat_batch(batch, {shape.k, shape.n}), LU.dtype(),
                        LU.device());
      if (bs > 0 && (L.numel() > 0 || U.numel() > 0)) {
        synchronizeHostAccess();
        run_linalg(LU.dtype(), [&](auto tag) {
          using T = std::remove_pointer_t<decltype(tag)>;
          const T* src = LU_c.data_ptr<T>();
          T* lp = L.numel() > 0 ? L.data_ptr<T>() : nullptr;
          T* up = U.numel() > 0 ? U.data_ptr<T>() : nullptr;
          const int64_t lu_ms = shape.m * shape.n;
          const int64_t l_ms = shape.m * shape.k;
          const int64_t u_ms = shape.k * shape.n;
          mps_parallel_for(bs, [&](int64_t b) {
            const T* s = src + b * lu_ms;
            if (lp) {
              T* l = lp + b * l_ms;
              for (int64_t r = 0; r < shape.m; ++r) {
                for (int64_t c = 0; c < shape.k; ++c) {
                  if (r > c) l[r * shape.k + c] = s[r * shape.n + c];
                  else if (r == c) l[r * shape.k + c] = T(1);
                  else l[r * shape.k + c] = T(0);
                }
              }
            }
            if (up) {
              T* u = up + b * u_ms;
              for (int64_t r = 0; r < shape.k; ++r) {
                for (int64_t c = 0; c < shape.n; ++c) {
                  u[r * shape.n + c] = (c >= r) ? s[r * shape.n + c] : T(0);
                }
              }
            }
          });
        });
      }
    }
  } else {
    L = Tensor::empty({0}, LU.dtype(), LU.device());
    U = Tensor::empty({0}, LU.dtype(), LU.device());
  }
  return {P, L, U};
}

std::tuple<Tensor, Tensor, Tensor> linalg_lu_mps(const Tensor& A, bool pivot) {
  cpu::require_lapack("linalg.lu");
  if (!pivot) {
    TP_THROW(RuntimeError,
             "linalg.lu: LU without pivoting is not implemented");
  }
  Tensor LU_tensor;
  Tensor pivots_tensor;
  std::tie(LU_tensor, pivots_tensor, std::ignore) =
      lu_factor_ex_impl(A, pivot, false, "linalg.lu");
  return ops::lu_unpack(LU_tensor, pivots_tensor, true, true);
}

// ---------------------------------------------------------------------------
// _linalg_det / _linalg_slogdet
// ---------------------------------------------------------------------------
int64_t lu_perm_sign(const int32_t* pivots, int64_t k) {
  int64_t sign_changes = 0;
  for (int64_t i = 0; i < k; ++i) {
    if (pivots[i] - 1 != static_cast<int32_t>(i)) ++sign_changes;
  }
  return (sign_changes % 2 == 0) ? 1 : -1;
}

std::tuple<Tensor, Tensor, Tensor> linalg_det_internal_mps(const Tensor& A) {
  cpu::require_lapack("linalg.det");
  square_check_inputs(A, "linalg.det");
  const Tensor src = A.is_contiguous() ? A.transpose(-2, -1) : A;
  Tensor LU_tensor;
  Tensor pivots_tensor;
  std::tie(LU_tensor, pivots_tensor, std::ignore) =
      lu_factor_ex_impl(src, true, false, "linalg.lu_factor");

  const auto batch = batch_shape_of(A);
  const int64_t batch_size = linear_batch_size(batch);
  const int64_t n = LU_tensor.size(-1);
  Tensor result = Tensor::empty(batch, A.dtype(), A.device());
  if (batch_size > 0) {
    synchronizeHostAccess();
    run_linalg(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      const auto* lu = LU_tensor.numel() > 0 ? LU_tensor.data_ptr<T>() : nullptr;
      auto* out = result.data_ptr<T>();
      const auto* piv =
          pivots_tensor.numel() > 0 ? pivots_tensor.data_ptr<int32_t>() : nullptr;
      const int64_t ms = matrix_stride_of(LU_tensor);
      mps_parallel_for(batch_size, [&](int64_t b) {
        T det = T(1);
        for (int64_t i = 0; i < n; ++i) det *= lu[b * ms + i * n + i];
        const int64_t perm_sign = n == 0 ? 1 : lu_perm_sign(&piv[b * n], n);
        out[b] = det * static_cast<T>(perm_sign);
      });
    });
  }
  return {result, LU_tensor, pivots_tensor};
}

std::tuple<Tensor, Tensor, Tensor> linalg_det_internal_out_mps(
    const Tensor& A, Tensor& result, Tensor& LU, Tensor& pivots) {
  auto values = linalg_det_internal_mps(A);
  write_linalg_output("linalg.det", std::get<0>(values), result);
  write_linalg_output("linalg.det", std::get<1>(values), LU);
  write_linalg_output("linalg.det", std::get<2>(values), pivots);
  return {result, LU, pivots};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_slogdet_internal_mps(
    const Tensor& A) {
  cpu::require_lapack("linalg.slogdet");
  square_check_inputs(A, "linalg.slogdet");
  Tensor work = A.is_contiguous() ? A.transpose(-2, -1) : A;
  Tensor LU_tensor;
  Tensor pivots_tensor;
  std::tie(LU_tensor, pivots_tensor, std::ignore) =
      lu_factor_ex_impl(work, true, false, "linalg.lu_factor");

  const auto batch = batch_shape_of(A);
  const int64_t batch_size = linear_batch_size(batch);
  const int64_t n = LU_tensor.size(-1);
  Tensor sign = Tensor::empty(batch, A.dtype(), A.device());
  const DType value_dtype = toRealValueType(A.dtype());
  Tensor logabsdet = Tensor::empty(batch, value_dtype, A.device());
  if (batch_size > 0) {
    synchronizeHostAccess();
    run_linalg(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      using R = typename LinalgScalarTraits<T>::value_type;
      const auto* lu = LU_tensor.numel() > 0 ? LU_tensor.data_ptr<T>() : nullptr;
      auto* s_out = sign.data_ptr<T>();
      auto* l_out = logabsdet.data_ptr<R>();
      const auto* piv =
          pivots_tensor.numel() > 0 ? pivots_tensor.data_ptr<int32_t>() : nullptr;
      const int64_t ms = matrix_stride_of(LU_tensor);
      const R neg_inf = -std::numeric_limits<R>::infinity();
      mps_parallel_for(batch_size, [&](int64_t b) {
        R logdet = R(0);
        T sign_acc = T(1);
        bool singular = false;
        for (int64_t i = 0; i < n; ++i) {
          const T d = lu[b * ms + i * n + i];
          const R ad = linalg_abs(d);
          if (ad == R(0)) {
            singular = true;
            break;
          }
          logdet += std::log(ad);
          if constexpr (LinalgScalarTraits<T>::is_complex) {
            sign_acc *= d / ad;
          } else {
            if (d < T(0)) sign_acc = -sign_acc;
          }
        }
        const int64_t perm_sign = n == 0 ? 1 : lu_perm_sign(&piv[b * n], n);
        if (singular) {
          s_out[b] = T(0);
          l_out[b] = neg_inf;
        } else {
          sign_acc *= static_cast<T>(perm_sign);
          if constexpr (LinalgScalarTraits<T>::is_complex) {
            const R norm = linalg_abs(sign_acc);
            s_out[b] = norm > R(0) ? (sign_acc / norm) : sign_acc;
          } else {
            s_out[b] = sign_acc;
          }
          l_out[b] = logdet;
        }
      });
    });
  }
  return {sign, logabsdet, LU_tensor, pivots_tensor};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_slogdet_internal_out_mps(
    const Tensor& A, Tensor& sign, Tensor& logabsdet, Tensor& LU,
    Tensor& pivots) {
  auto values = linalg_slogdet_internal_mps(A);
  write_linalg_output("linalg.slogdet", std::get<0>(values), sign);
  write_linalg_output("linalg.slogdet", std::get<1>(values), logabsdet);
  write_linalg_output("linalg.slogdet", std::get<2>(values), LU);
  write_linalg_output("linalg.slogdet", std::get<3>(values), pivots);
  return {sign, logabsdet, LU, pivots};
}

// ---------------------------------------------------------------------------
// getrs solve: _linalg_solve_ex, linalg_inv_ex, linalg_lu_solve
// ---------------------------------------------------------------------------
template <typename scalar_t>
void getrs_inplace(char trans, const scalar_t* lu, int64_t n, int64_t nrhs,
                   const int32_t* pivots, int64_t pivots_stride, scalar_t* b,
                   int64_t ldb) {
  if (n == 0 || nrhs == 0) return;
  const int64_t lda = std::max<int64_t>(1, n);
  std::vector<int64_t> ipiv(static_cast<size_t>(pivots_stride));
  for (int64_t j = 0; j < pivots_stride; ++j) {
    ipiv[static_cast<size_t>(j)] = static_cast<int64_t>(pivots[j]);
  }
  const int64_t info =
      mps_lapack_getrs(trans, n, nrhs, lu, lda, ipiv.data(), b, ldb);
  (void)info;
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_solve_ex_internal_mps(
    const Tensor& A, const Tensor& B, bool left, bool check_errors) {
  const char* api = "linalg.solve_ex";
  cpu::require_lapack(api);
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
             "linalg.solve: Vector right-hand sides are not supported when "
             "left is false");
  }

  const auto batch = broadcast_batch(A, B_2d);
  Tensor LU_work = clone_batched_column_major(expand_to_batch(A, batch));
  const int64_t n = A.size(-2);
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
        mps_mH(expand_to_batch(B_2d, batch)));
  } else {
    work_cm = clone_batched_column_major(expand_to_batch(B_2d, batch));
  }

  const int64_t bs = linear_batch_size(batch);
  const int64_t nrhs = work_cm.size(-1);
  const int64_t ldb = std::max<int64_t>(1, work_cm.size(-2));
  const char trans =
      rhs_transposed ? (isComplexType(A.dtype()) ? 'C' : 'T') : 'N';
  if (bs > 0 && n > 0 && nrhs > 0) {
    synchronizeHostAccess();
    run_linalg(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      const auto* lu_base = LU_work.data_ptr<T>();
      auto* rhs_base = work_cm.data_ptr<T>();
      const auto* piv = pivots.data_ptr<int32_t>();
      const auto* inf = info.data_ptr<int32_t>();
      const int64_t piv_stride = pivots.size(-1);
      const int64_t lu_ms = matrix_stride_of(LU_work);
      const int64_t rhs_ms = matrix_stride_of(work_cm);
      mps_parallel_for(bs, [&](int64_t i) {
        if (inf[i] != 0) return;
        getrs_inplace<T>(trans, lu_base + i * lu_ms, n, nrhs,
                         &piv[i * piv_stride], piv_stride,
                         rhs_base + i * rhs_ms, ldb);
      });
    });
  }

  Tensor result;
  if (rhs_transposed) {
    result = mps_mH(work_cm.contiguous()).contiguous();
  } else {
    result = work_cm.contiguous();
  }
  if (vector_case) result = result.squeeze(-1);
  if (check_errors) {
    linalg_check_errors(info, api, A.dim() == 2 && B.dim() == 2);
  }
  return {result, LU_work.contiguous(), pivots.contiguous(), info.contiguous()};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_solve_ex_internal_out_mps(
    const Tensor& A, const Tensor& B, bool left, bool check_errors,
    Tensor& result, Tensor& LU, Tensor& pivots, Tensor& info) {
  auto values = linalg_solve_ex_internal_mps(A, B, left, check_errors);
  write_linalg_output("linalg.solve_ex", std::get<0>(values), result);
  write_linalg_output("linalg.solve_ex", std::get<1>(values), LU);
  write_linalg_output("linalg.solve_ex", std::get<2>(values), pivots);
  write_linalg_output("linalg.solve_ex", std::get<3>(values), info);
  return {result, LU, pivots, info};
}

std::tuple<Tensor, Tensor> linalg_inv_ex_mps(const Tensor& A,
                                             bool check_errors) {
  cpu::require_lapack("linalg.inv_ex");
  square_check_inputs(A, "linalg.inv_ex");
  Tensor identity = mps_batched_eye(shape_of(A), A.dtype(), A.device());
  auto solved = linalg_solve_ex_internal_mps(A, identity, /*left=*/true, false);
  Tensor inv = std::get<0>(solved);
  Tensor info = std::get<3>(solved);
  if (check_errors) linalg_check_errors(info, "linalg.inv_ex", A.dim() == 2);
  return {inv, info};
}

Tensor linalg_lu_solve_mps(const Tensor& LU, const Tensor& pivots,
                           const Tensor& B, bool left, bool adjoint) {
  const char* api = "linalg.lu_solve";
  cpu::require_lapack(api);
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
    TP_THROW(RuntimeError, api,
             ": pivots must be Int32 on the same device as LU");
  }
  if (pivots.dim() < 1 || pivots.size(-1) != LU.size(-1)) {
    TP_THROW(RuntimeError, api,
             ": pivots must contain one entry per matrix column");
  }
  {
    Tensor piv_c = pivots.contiguous();
    const int64_t np = piv_c.numel();
    if (np > 0) {
      synchronizeHostAccess();
      const auto* pv = piv_c.data_ptr<int32_t>();
      for (int64_t i = 0; i < np; ++i) {
        if (pv[i] <= 0) {
          TP_THROW(RuntimeError,
                   "Pivots given to lu_solve must all be greater or equal to "
                   "1. Did you properly pass the result of lu_factor?");
        }
        if (pv[i] > LU.size(-2)) {
          TP_THROW(RuntimeError,
                   "Pivots given to lu_solve must all be smaller or equal to "
                   "LU.size(-2). Did you properly pass the result of "
                   "lu_factor?");
        }
      }
    }
  }
  if (!(left ? LU.size(-2) == B_2d.size(-2) : LU.size(-1) == B_2d.size(-1))) {
    TP_THROW(RuntimeError, api,
             ": Incompatible shapes of LU and B for the equation ",
             left ? "AX = B" : "XA = B", " (", LU.size(-2), "x", LU.size(-1),
             " and ", B_2d.size(-2), "x", B_2d.size(-1), ")");
  }
  const auto batch = broadcast_batch(LU, B_2d);
  Tensor LU_work = clone_batched_column_major(expand_to_batch(LU, batch));
  std::vector<int64_t> piv_shape = batch;
  piv_shape.push_back(pivots.size(-1));
  Tensor piv_exp = pivots.expand(piv_shape).contiguous();
  const int64_t bs = linear_batch_size(batch);
  const int64_t n = LU.size(-2);

  const bool rhs_transposed = !left;
  Tensor work_cm;
  if (rhs_transposed) {
    work_cm = clone_batched_column_major(mps_mH(expand_to_batch(B_2d, batch)));
  } else {
    work_cm = clone_batched_column_major(expand_to_batch(B_2d, batch));
  }
  const char trans =
      left ? (adjoint ? (isComplexType(LU.dtype()) ? 'C' : 'T') : 'N')
           : (adjoint ? 'N' : (isComplexType(LU.dtype()) ? 'C' : 'T'));
  const int64_t nrhs = work_cm.size(-1);
  const int64_t ldb = std::max<int64_t>(1, work_cm.size(-2));
  if (bs > 0 && n > 0 && nrhs > 0) {
    synchronizeHostAccess();
    run_linalg(LU.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      const auto* lu_base = LU_work.data_ptr<T>();
      auto* rhs_base = work_cm.data_ptr<T>();
      const auto* piv = piv_exp.data_ptr<int32_t>();
      const int64_t piv_stride = pivots.size(-1);
      const int64_t lu_ms = matrix_stride_of(LU_work);
      const int64_t rhs_ms = matrix_stride_of(work_cm);
      mps_parallel_for(bs, [&](int64_t i) {
        getrs_inplace<T>(trans, lu_base + i * lu_ms, n, nrhs,
                         &piv[i * piv_stride], piv_stride,
                         rhs_base + i * rhs_ms, ldb);
      });
    });
  }
  Tensor result = rhs_transposed ? mps_mH(work_cm.contiguous()).contiguous()
                                 : work_cm.contiguous();
  if (vector_case) result = result.squeeze(-1);
  return result;
}

// ---------------------------------------------------------------------------
// Cholesky (potrf / trsm): linalg_cholesky_ex, cholesky, cholesky_inverse,
// cholesky_solve, _cholesky_solve_helper
// ---------------------------------------------------------------------------
template <typename scalar_t>
void apply_cholesky(const Tensor& input, const Tensor& info, bool upper) {
  const int64_t batch_size = batch_count_of(input);
  const int64_t n = input.size(-2);
  if (batch_size == 0 || n == 0) return;

  synchronizeHostAccess();
  auto* input_data = input.data_ptr<scalar_t>();
  auto* info_data = info.data_ptr<int32_t>();
  const int64_t input_matrix_stride = matrix_stride_of(input);
  const int64_t lda = std::max<int64_t>(1, n);
  const char uplo = upper ? 'U' : 'L';

  mps_parallel_for(batch_size, [&](int64_t i) {
    scalar_t* a = &input_data[i * input_matrix_stride];
    const int64_t err = mps_lapack_potrf(uplo, n, a, lda);
    if (err == 0) {
      for (int64_t c = 0; c < n; ++c) {
        for (int64_t r = 0; r < n; ++r) {
          const bool strictly_opposite = upper ? (r > c) : (r < c);
          if (strictly_opposite) a[c * n + r] = scalar_t(0);
        }
      }
    }
    info_data[i] = static_cast<int32_t>(err);
  });
}

std::tuple<Tensor, Tensor> linalg_cholesky_ex_mps(const Tensor& A, bool upper,
                                                  bool check_errors) {
  const char* api = check_errors ? "linalg.cholesky_ex" : "linalg.cholesky";
  cpu::require_lapack(api);
  square_check_inputs(A, api);
  Tensor L = clone_batched_column_major(A);
  const auto batch = batch_shape_of(A);
  Tensor info = empty_info_like(A, batch);
  run_linalg(A.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    apply_cholesky<T>(L, info, upper);
  });
  if (check_errors) linalg_check_errors(info, api, A.dim() == 2);
  return {L.contiguous(), info};
}

Tensor cholesky_mps(const Tensor& self, bool upper) {
  if (!isFloatingOrComplexType(self.dtype())) {
    TP_THROW(TypeError, "cholesky: only floating/complex tensors are supported");
  }
  square_check_inputs(self, "cholesky");
  if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
    auto res = linalg_cholesky_ex_mps(self.to(DType::Float32), upper, true);
    return std::get<0>(res).to(self.dtype());
  }
  auto res = linalg_cholesky_ex_mps(self, upper, true);
  return std::get<0>(res);
}

Tensor cholesky_inverse_mps(const Tensor& self, bool upper) {
  cpu::require_lapack("cholesky_inverse");
  if (!isFloatingOrComplexType(self.dtype())) {
    TP_THROW(TypeError,
             "cholesky_inverse: only floating/complex tensors are supported");
  }
  square_check_inputs(self, "cholesky_inverse");
  if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
    return cholesky_inverse_mps(self.to(DType::Float32), upper).to(self.dtype());
  }
  const int64_t n = self.size(-1);
  const int64_t n2 = n * n;
  const int64_t bs = batch_count_of(self);
  Tensor out = mps_batched_eye(shape_of(self), self.dtype(), self.device());
  if (bs == 0 || n == 0) return out;
  Tensor fac = self.contiguous();
  const char uplo = upper ? 'U' : 'L';
  const char adj = isComplexType(self.dtype()) ? 'C' : 'T';

  synchronizeHostAccess();
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const T* f_base = fac.data_ptr<T>();
    T* x_base = out.data_ptr<T>();
    constexpr int64_t kRowMajor = 101;
    mps_parallel_for(bs, [&](int64_t bi) {
      const T* f = f_base + bi * n2;
      T* x = x_base + bi * n2;
      if (upper) {
        mps_lapack_trsm<T>(kRowMajor, 'L', uplo, adj, 'N', n, n, f, n, x, n);
        mps_lapack_trsm<T>(kRowMajor, 'L', uplo, 'N', 'N', n, n, f, n, x, n);
      } else {
        mps_lapack_trsm<T>(kRowMajor, 'L', uplo, 'N', 'N', n, n, f, n, x, n);
        mps_lapack_trsm<T>(kRowMajor, 'L', uplo, adj, 'N', n, n, f, n, x, n);
      }
    });
  });
  return out;
}

Tensor cholesky_solve_mps(const Tensor& self, const Tensor& input2,
                          bool upper) {
  cpu::require_lapack("cholesky_solve");
  if (!isFloatingOrComplexType(self.dtype()) ||
      !isFloatingOrComplexType(input2.dtype())) {
    TP_THROW(TypeError,
             "cholesky_solve: only floating/complex tensors are supported");
  }
  if (self.dtype() != input2.dtype()) {
    TP_THROW(TypeError,
             "cholesky_solve: input and factor must have the same dtype");
  }
  if (self.device() != input2.device()) {
    TP_THROW(DeviceMismatchError,
             "cholesky_solve: input and factor must be on the same device");
  }
  check_is_matrix(self, "cholesky_solve", "input");
  square_check_inputs(input2, "cholesky_solve", "factor");
  if (self.size(-2) != input2.size(-1)) {
    TP_THROW(RuntimeError,
             "cholesky_solve: incompatible matrix dimensions");
  }
  if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
    return cholesky_solve_mps(self.to(DType::Float32),
                              input2.to(DType::Float32), upper)
        .to(self.dtype());
  }
  const auto batch = broadcast_batch(self, input2);
  Tensor fac = expand_to_batch(input2, batch).contiguous();
  Tensor out = expand_to_batch(self, batch).contiguous().clone();
  const int64_t n = input2.size(-1);
  const int64_t rhs = self.size(-1);
  const int64_t bs = linear_batch_size(batch);
  if (bs == 0 || n == 0 || rhs == 0) return out;

  const char uplo = upper ? 'U' : 'L';
  const char adj = isComplexType(self.dtype()) ? 'C' : 'T';
  const int64_t n2 = n * n;
  const int64_t nb = n * rhs;

  synchronizeHostAccess();
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const T* f_base = fac.data_ptr<T>();
    T* x_base = out.data_ptr<T>();
    constexpr int64_t kRowMajor = 101;
    mps_parallel_for(bs, [&](int64_t bi) {
      const T* f = f_base + bi * n2;
      T* x = x_base + bi * nb;
      if (upper) {
        mps_lapack_trsm<T>(kRowMajor, 'L', uplo, adj, 'N', n, rhs, f, n, x,
                           rhs);
        mps_lapack_trsm<T>(kRowMajor, 'L', uplo, 'N', 'N', n, rhs, f, n, x,
                           rhs);
      } else {
        mps_lapack_trsm<T>(kRowMajor, 'L', uplo, 'N', 'N', n, rhs, f, n, x,
                           rhs);
        mps_lapack_trsm<T>(kRowMajor, 'L', uplo, adj, 'N', n, rhs, f, n, x,
                           rhs);
      }
    });
  });
  return out;
}

// ---------------------------------------------------------------------------
// Triangular solve: linalg_solve_triangular, triangular_solve
// ---------------------------------------------------------------------------
Tensor linalg_solve_triangular_mps(const Tensor& A, const Tensor& B, bool upper,
                                   bool left, bool unitriangular) {
  const char* api = "linalg.solve_triangular";
  cpu::require_lapack(api);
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
    TP_THROW(RuntimeError, api,
             ": Incompatible shapes of A and B for the equation ",
             left ? "AX = B" : "XA = B");
  }
  const auto batch = broadcast_batch(A, B);
  Tensor B_work = clone_batched_column_major(expand_to_batch(B, batch));
  Tensor A_work = clone_batched_column_major(expand_to_batch(A, batch));
  const char side = left ? 'L' : 'R';
  const char uplo = upper ? 'U' : 'L';
  const char diag = unitriangular ? 'U' : 'N';
  const int64_t bs = linear_batch_size(batch);
  const int64_t m = left ? A.size(-1) : B.size(-2);
  const int64_t n = B.size(-1);
  if (bs == 0 || m == 0 || n == 0) return B_work.contiguous();

  synchronizeHostAccess();
  run_linalg(A.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const auto* a = A_work.data_ptr<T>();
    auto* b = B_work.data_ptr<T>();
    const int64_t a_ms = matrix_stride_of(A_work);
    const int64_t b_ms = matrix_stride_of(B_work);
    const int64_t lda = std::max<int64_t>(1, A.size(-2));
    const int64_t ldb = std::max<int64_t>(1, B.size(-2));
    constexpr int64_t kColMajor = 102;
    mps_parallel_for(bs, [&](int64_t i) {
      mps_lapack_trsm<T>(kColMajor, side, uplo, 'N', diag, m, n,
                         &a[i * a_ms], lda, &b[i * b_ms], ldb);
    });
  });
  return B_work.contiguous();
}

std::tuple<Tensor, Tensor> triangular_solve_mps(const Tensor& self,
                                                const Tensor& A, bool upper,
                                                bool transpose,
                                                bool unitriangular) {
  cpu::require_lapack("triangular_solve");
  if (!isFloatingOrComplexType(A.dtype()) ||
      !isFloatingOrComplexType(self.dtype())) {
    TP_THROW(TypeError,
             "triangular_solve: only floating/complex tensors are supported");
  }
  if (self.dtype() != A.dtype()) {
    TP_THROW(TypeError, "triangular_solve: self and A must have the same dtype");
  }
  if (self.device() != A.device()) {
    TP_THROW(DeviceMismatchError,
             "triangular_solve: self and A must be on the same device");
  }
  check_is_matrix(self, "triangular_solve", "input");
  square_check_inputs(A, "triangular_solve", "A");
  if (self.size(-2) != A.size(-1)) {
    TP_THROW(RuntimeError,
             "triangular_solve: incompatible matrix dimensions");
  }
  if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
    auto res = triangular_solve_mps(self.to(DType::Float32),
                                    A.to(DType::Float32), upper, transpose,
                                    unitriangular);
    return {std::get<0>(res).to(self.dtype()), A.clone()};
  }
  const auto batch = broadcast_batch(self, A);
  Tensor a_exp = expand_to_batch(A, batch).contiguous();
  Tensor out = expand_to_batch(self, batch).contiguous().clone();
  const int64_t n = A.size(-1);
  const int64_t rhs = self.size(-1);
  const int64_t bs = linear_batch_size(batch);
  if (bs == 0 || n == 0 || rhs == 0) return {out, A.clone()};

  const char uplo = upper ? 'U' : 'L';
  const char trans = transpose ? 'T' : 'N';
  const char diag = unitriangular ? 'U' : 'N';
  const int64_t n2 = n * n;
  const int64_t nb = n * rhs;

  synchronizeHostAccess();
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const T* a_base = a_exp.data_ptr<T>();
    T* x_base = out.data_ptr<T>();
    constexpr int64_t kRowMajor = 101;
    mps_parallel_for(bs, [&](int64_t bi) {
      mps_lapack_trsm<T>(kRowMajor, 'L', uplo, trans, diag, n, rhs,
                         a_base + bi * n2, n, x_base + bi * nb, rhs);
    });
  });
  return {out, A.clone()};
}

// ---------------------------------------------------------------------------
// Symmetric/Hermitian eigendecomposition (syevd/heevd): _linalg_eigh,
// linalg_eigh.eigvals, linalg_eigvalsh.out
// ---------------------------------------------------------------------------
template <typename scalar_t>
void apply_syevd(const Tensor& vectors, const Tensor& values,
                 const Tensor& infos, bool upper, bool compute_eigenvectors) {
  using value_t = typename LinalgScalarTraits<scalar_t>::value_type;
  constexpr bool is_float = std::is_same_v<scalar_t, float>;
  const int64_t batch_size = batch_count_of(vectors);
  const int64_t n = vectors.size(-1);
  if (batch_size == 0 || n == 0) return;

  synchronizeHostAccess();
  const char uplo = upper ? 'U' : 'L';
  const char jobz = compute_eigenvectors ? 'V' : 'N';
  auto* vectors_data = vectors.data_ptr<scalar_t>();
  auto* values_data = values.data_ptr<value_t>();
  auto* infos_data = infos.data_ptr<int32_t>();
  const int64_t vectors_stride = matrix_stride_of(vectors);
  const int64_t values_stride = values.size(-1);
  const int64_t lda = std::max<int64_t>(1, n);

  int64_t lwork = -1;
  int64_t lrwork = -1;
  int64_t liwork = -1;
  scalar_t work_opt{};
  value_t rwork_opt{};
  int64_t iwork_opt = 0;
  if constexpr (is_float) {
    cpu::lapack_ssyevd(jobz, uplo, n, vectors_data, lda, values_data,
                       &work_opt, lwork, &iwork_opt, liwork);
  } else if constexpr (std::is_same_v<scalar_t, double>) {
    cpu::lapack_dsyevd(jobz, uplo, n, vectors_data, lda, values_data,
                       &work_opt, lwork, &iwork_opt, liwork);
  } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
    cpu::lapack_cheevd(jobz, uplo, n, vectors_data, lda, values_data,
                       &work_opt, lwork, &rwork_opt, lrwork, &iwork_opt,
                       liwork);
  } else {
    cpu::lapack_zheevd(jobz, uplo, n, vectors_data, lda, values_data,
                       &work_opt, lwork, &rwork_opt, lrwork, &iwork_opt,
                       liwork);
  }
  if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt.real()));
    lrwork = std::max<int64_t>(1, static_cast<int64_t>(rwork_opt));
  } else {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt));
    lrwork = 1;
  }
  liwork = std::max<int64_t>(1, iwork_opt);

  mps_parallel_for(batch_size, [&](int64_t i) {
    scalar_t* v = &vectors_data[i * vectors_stride];
    value_t* w = &values_data[i * values_stride];
    std::vector<scalar_t> work(static_cast<size_t>(lwork));
    std::vector<value_t> rwork(
        LinalgScalarTraits<scalar_t>::is_complex ? static_cast<size_t>(lrwork)
                                                 : size_t{1});
    std::vector<int64_t> iwork(static_cast<size_t>(liwork));
    int64_t err = 0;
    if constexpr (is_float) {
      err = cpu::lapack_ssyevd(jobz, uplo, n, v, lda, w, work.data(), lwork,
                               iwork.data(), liwork);
    } else if constexpr (std::is_same_v<scalar_t, double>) {
      err = cpu::lapack_dsyevd(jobz, uplo, n, v, lda, w, work.data(), lwork,
                               iwork.data(), liwork);
    } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
      err = cpu::lapack_cheevd(jobz, uplo, n, v, lda, w, work.data(), lwork,
                               rwork.data(), lrwork, iwork.data(), liwork);
    } else {
      err = cpu::lapack_zheevd(jobz, uplo, n, v, lda, w, work.data(), lwork,
                               rwork.data(), lrwork, iwork.data(), liwork);
    }
    infos_data[i] = static_cast<int32_t>(err);
  });
}

std::tuple<Tensor, Tensor> eigh_impl(const Tensor& A, bool upper,
                                     bool compute_eigenvectors) {
  cpu::require_lapack("linalg.eigh");
  square_check_inputs(A, "linalg.eigh");
  Tensor vectors = clone_batched_column_major(A);
  const auto batch = batch_shape_of(A);
  Tensor values = Tensor::empty(
      batch.empty() ? std::vector<int64_t>{A.size(-1)}
                    : cat_batch(batch, {A.size(-1)}),
      toRealValueType(A.dtype()), A.device());
  Tensor info = empty_info_like(A, batch);
  run_linalg(A.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    apply_syevd<T>(vectors, values, info, upper, compute_eigenvectors);
  });
  linalg_check_errors(info, "linalg.eigh", A.dim() == 2);
  return {values.contiguous(), vectors.contiguous()};
}

std::tuple<Tensor, Tensor> linalg_eigh_internal_mps(const Tensor& A,
                                                    const std::string& UPLO,
                                                    bool compute_v) {
  if (UPLO != "U" && UPLO != "L") {
    TP_THROW(RuntimeError,
             "linalg.eigh: UPLO argument must be 'U' or 'L', got ", UPLO);
  }
  return eigh_impl(A, UPLO == "U", compute_v);
}

std::tuple<Tensor, Tensor> linalg_eigh_internal_out_mps(
    const Tensor& A, const std::string& UPLO, bool compute_v, Tensor& values,
    Tensor& vectors) {
  auto result = linalg_eigh_internal_mps(A, UPLO, compute_v);
  write_linalg_output("linalg.eigh", std::get<0>(result), values);
  write_linalg_output("linalg.eigh", std::get<1>(result), vectors);
  return {values, vectors};
}

std::tuple<Tensor, Tensor> linalg_eigh_eigvals_out_mps(const Tensor& A,
                                                       const std::string& UPLO,
                                                       Tensor& values,
                                                       Tensor& vectors) {
  return linalg_eigh_internal_out_mps(A, UPLO, true, values, vectors);
}

Tensor& linalg_eigvalsh_out_mps(const Tensor& A, const std::string& UPLO,
                                Tensor& out) {
  auto result = linalg_eigh_internal_mps(A, UPLO, false);
  write_linalg_output("linalg.eigvalsh", std::get<0>(result), out);
  return out;
}

// ---------------------------------------------------------------------------
// General eigendecomposition (geev): linalg_eig, _linalg_eigvals
// ---------------------------------------------------------------------------
template <typename scalar_t, typename cplx_t>
void make_complex_eigenvectors(const Tensor& result,
                               const Tensor& complex_values,
                               const Tensor& real_vectors) {
  const int64_t batch_size = batch_count_of(real_vectors);
  const int64_t n = real_vectors.size(-1);
  if (batch_size == 0 || n == 0) return;
  const int64_t matrix_stride = matrix_stride_of(real_vectors);
  auto* res = result.data_ptr<cplx_t>();
  const auto* vecs = real_vectors.data_ptr<scalar_t>();
  const auto* vals = complex_values.data_ptr<cplx_t>();
  mps_parallel_for(batch_size, [&](int64_t b) {
    const scalar_t* v = &vecs[b * matrix_stride];
    cplx_t* r = &res[b * matrix_stride];
    const cplx_t* ev = &vals[b * n];
    for (int64_t j = 0; j < n; ++j) {
      if (ev[j].imag() == scalar_t(0)) {
        for (int64_t i = 0; i < n; ++i) {
          r[j * n + i] = cplx_t(v[j * n + i], scalar_t(0));
        }
      } else {
        for (int64_t i = 0; i < n; ++i) {
          r[j * n + i] = cplx_t(v[j * n + i], v[(j + 1) * n + i]);
          r[(j + 1) * n + i] = cplx_t(v[j * n + i], -v[(j + 1) * n + i]);
        }
        ++j;
      }
    }
  });
}

template <typename scalar_t>
void apply_geev(const Tensor& input, const Tensor& wr, const Tensor& wi,
                const Tensor& rvectors, const Tensor& infos,
                bool compute_eigenvectors) {
  constexpr bool is_float = std::is_same_v<scalar_t, float>;
  const int64_t batch_size = batch_count_of(input);
  const int64_t n = input.size(-1);
  if (batch_size == 0 || n == 0) return;

  synchronizeHostAccess();
  auto* a_data = input.data_ptr<scalar_t>();
  auto* wr_data = wr.data_ptr<scalar_t>();
  auto* wi_data = wi.data_ptr<scalar_t>();
  auto* vr_data =
      compute_eigenvectors ? rvectors.data_ptr<scalar_t>() : nullptr;
  auto* infos_data = infos.data_ptr<int32_t>();
  const char jobvl = 'N';
  const char jobvr = compute_eigenvectors ? 'V' : 'N';
  const int64_t lda = std::max<int64_t>(1, n);
  const int64_t ldvr = compute_eigenvectors ? lda : 1;
  const int64_t input_matrix_stride = matrix_stride_of(input);

  scalar_t work_opt{};
  if constexpr (is_float) {
    cpu::lapack_sgeev(jobvl, jobvr, n, a_data, lda, wr_data, wi_data, nullptr,
                      1, vr_data, ldvr, &work_opt, -1);
  } else {
    cpu::lapack_dgeev(jobvl, jobvr, n, a_data, lda, wr_data, wi_data, nullptr,
                      1, vr_data, ldvr, &work_opt, -1);
  }
  const int64_t lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt));

  mps_parallel_for(batch_size, [&](int64_t i) {
    scalar_t* a = &a_data[i * input_matrix_stride];
    scalar_t* w_r = &wr_data[i * n];
    scalar_t* w_i = &wi_data[i * n];
    scalar_t* vr =
        compute_eigenvectors ? &vr_data[i * input_matrix_stride] : nullptr;
    std::vector<scalar_t> work(static_cast<size_t>(lwork));
    int64_t err = 0;
    if constexpr (is_float) {
      err = cpu::lapack_sgeev(jobvl, jobvr, n, a, lda, w_r, w_i, nullptr, 1, vr,
                              ldvr, work.data(), lwork);
    } else {
      err = cpu::lapack_dgeev(jobvl, jobvr, n, a, lda, w_r, w_i, nullptr, 1, vr,
                              ldvr, work.data(), lwork);
    }
    infos_data[i] = static_cast<int32_t>(err);
  });
}

template <typename scalar_t>
void apply_geev_complex(const Tensor& input, const Tensor& values,
                        const Tensor& vectors, const Tensor& infos,
                        bool compute_eigenvectors) {
  using value_t = typename LinalgScalarTraits<scalar_t>::value_type;
  const int64_t batch_size = batch_count_of(input);
  const int64_t n = input.size(-1);
  if (batch_size == 0 || n == 0) return;

  synchronizeHostAccess();
  auto* a_data = input.data_ptr<scalar_t>();
  auto* w_data = values.data_ptr<scalar_t>();
  auto* v_data = compute_eigenvectors ? vectors.data_ptr<scalar_t>() : nullptr;
  auto* infos_data = infos.data_ptr<int32_t>();
  const char jobvl = 'N';
  const char jobvr = compute_eigenvectors ? 'V' : 'N';
  const int64_t lda = std::max<int64_t>(1, n);
  const int64_t ldvr = compute_eigenvectors ? lda : 1;
  const int64_t matrix_stride = matrix_stride_of(input);

  scalar_t work_opt{};
  std::vector<value_t> rwork_q(static_cast<size_t>(std::max<int64_t>(1, 2 * n)));
  if constexpr (std::is_same_v<scalar_t, complex<float>>) {
    cpu::lapack_cgeev(jobvl, jobvr, n, a_data, lda, w_data, nullptr, 1, v_data,
                      ldvr, &work_opt, -1, rwork_q.data());
  } else {
    cpu::lapack_zgeev(jobvl, jobvr, n, a_data, lda, w_data, nullptr, 1, v_data,
                      ldvr, &work_opt, -1, rwork_q.data());
  }
  const int64_t lwork =
      std::max<int64_t>(1, static_cast<int64_t>(work_opt.real()));

  mps_parallel_for(batch_size, [&](int64_t i) {
    scalar_t* a = &a_data[i * matrix_stride];
    scalar_t* w = &w_data[i * n];
    scalar_t* v = compute_eigenvectors ? &v_data[i * matrix_stride] : nullptr;
    std::vector<scalar_t> work(static_cast<size_t>(lwork));
    std::vector<value_t> rwork(
        static_cast<size_t>(std::max<int64_t>(1, 2 * n)));
    int64_t err = 0;
    if constexpr (std::is_same_v<scalar_t, complex<float>>) {
      err = cpu::lapack_cgeev(jobvl, jobvr, n, a, lda, w, nullptr, 1, v, ldvr,
                              work.data(), lwork, rwork.data());
    } else {
      err = cpu::lapack_zgeev(jobvl, jobvr, n, a, lda, w, nullptr, 1, v, ldvr,
                              work.data(), lwork, rwork.data());
    }
    infos_data[i] = static_cast<int32_t>(err);
  });
}

void pack_complex_outputs(bool is_float_input, const Tensor& wr,
                          const Tensor& wi, const Tensor& rvectors,
                          Tensor& values, Tensor& eigvecs,
                          bool compute_eigenvectors) {
  if (wr.numel() == 0) return;
  synchronizeHostAccess();
  if (is_float_input) {
    auto* v = values.data_ptr<complex<float>>();
    const auto* r = wr.data_ptr<float>();
    const auto* im = wi.data_ptr<float>();
    for (int64_t i = 0; i < wr.numel(); ++i) {
      v[i] = complex<float>(r[i], im[i]);
    }
    if (compute_eigenvectors) {
      make_complex_eigenvectors<float, complex<float>>(eigvecs, values,
                                                       rvectors);
    }
  } else {
    auto* v = values.data_ptr<complex<double>>();
    const auto* r = wr.data_ptr<double>();
    const auto* im = wi.data_ptr<double>();
    for (int64_t i = 0; i < wr.numel(); ++i) {
      v[i] = complex<double>(r[i], im[i]);
    }
    if (compute_eigenvectors) {
      make_complex_eigenvectors<double, complex<double>>(eigvecs, values,
                                                         rvectors);
    }
  }
}

std::tuple<Tensor, Tensor> eig_impl(const Tensor& A,
                                    bool compute_eigenvectors) {
  cpu::require_lapack("linalg.eig");
  square_check_inputs(A, "linalg.eig");
  const bool is_float_input = A.dtype() == DType::Float32;
  Tensor input = clone_batched_column_major(A);
  const auto batch = batch_shape_of(A);
  const int64_t n = A.size(-1);
  if (isComplexType(A.dtype())) {
    Tensor values =
        Tensor::empty(repeat_batch(batch, n), A.dtype(), A.device());
    Tensor eigvecs;
    if (compute_eigenvectors) {
      eigvecs =
          empty_column_major(cat_batch(batch, {n, n}), A.dtype(), A.device());
    }
    Tensor info = empty_info_like(A, batch);
    run_linalg_complex(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      apply_geev_complex<T>(input, values, eigvecs, info, compute_eigenvectors);
    });
    linalg_check_errors(info, "linalg.eig", A.dim() == 2);
    return {values.contiguous(),
            compute_eigenvectors ? eigvecs.contiguous() : eigvecs};
  }
  Tensor wr = Tensor::empty(repeat_batch(batch, n), A.dtype(), A.device());
  Tensor wi = Tensor::empty(repeat_batch(batch, n), A.dtype(), A.device());
  Tensor rvectors;
  if (compute_eigenvectors) {
    rvectors =
        empty_column_major(cat_batch(batch, {n, n}), A.dtype(), A.device());
  }
  Tensor info = empty_info_like(A, batch);
  run_real(A.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    apply_geev<T>(input, wr, wi, rvectors, info, compute_eigenvectors);
  });

  const DType cdtype =
      is_float_input ? DType::ComplexFloat : DType::ComplexDouble;
  Tensor values = Tensor::empty(repeat_batch(batch, n), cdtype, A.device());
  Tensor eigvecs;
  if (compute_eigenvectors) {
    eigvecs = empty_column_major(cat_batch(batch, {n, n}), cdtype, A.device());
  }
  pack_complex_outputs(is_float_input, wr, wi, rvectors, values, eigvecs,
                       compute_eigenvectors);
  linalg_check_errors(info, "linalg.eig", A.dim() == 2);
  return {values.contiguous(),
          compute_eigenvectors ? eigvecs.contiguous() : eigvecs};
}

std::tuple<Tensor, Tensor> linalg_eig_mps(const Tensor& A) {
  return eig_impl(A, true);
}

Tensor linalg_eigvals_mps(const Tensor& A) {
  return std::get<0>(eig_impl(A, false));
}

std::tuple<Tensor, Tensor> linalg_eig_out_mps(const Tensor& A, Tensor& values,
                                              Tensor& vectors) {
  auto result = linalg_eig_mps(A);
  write_linalg_output("linalg.eig", std::get<0>(result), values);
  write_linalg_output("linalg.eig", std::get<1>(result), vectors);
  return {values, vectors};
}

Tensor& linalg_eigvals_out_mps(const Tensor& A, Tensor& values) {
  write_linalg_output("linalg.eigvals", linalg_eigvals_mps(A), values);
  return values;
}

// ---------------------------------------------------------------------------
// Singular Value Decomposition (gesdd): _linalg_svd, linalg_svd.U,
// linalg_svdvals.out, legacy svd
// ---------------------------------------------------------------------------
int64_t svd_real_workspace(char jobz, int64_t m, int64_t n) {
  const int64_t mn = std::min(m, n);
  const int64_t mx = std::max(m, n);
  if (jobz == 'N') return 5 * mn;
  if (mx > 10 * mn) return 5 * mn * mn + 5 * mn;
  return std::max(5 * mn * mn + 5 * mn, 2 * mx * mn + 2 * mn * mn + mn);
}

template <typename scalar_t>
void apply_svd(const Tensor& A, bool full_matrices, bool compute_uv,
               const Tensor& U, const Tensor& S, const Tensor& Vh,
               const Tensor& info) {
  using value_t = typename LinalgScalarTraits<scalar_t>::value_type;
  constexpr bool is_float = std::is_same_v<scalar_t, float>;
  constexpr bool is_double = std::is_same_v<scalar_t, double>;
  const int64_t batch_size = batch_count_of(A);
  const int64_t m = A.size(-2);
  const int64_t n = A.size(-1);
  if (batch_size == 0 || m == 0 || n == 0) return;

  synchronizeHostAccess();
  auto* a_data = A.data_ptr<scalar_t>();
  auto* u_data = compute_uv ? U.data_ptr<scalar_t>() : nullptr;
  auto* s_data = S.data_ptr<value_t>();
  auto* vh_data = compute_uv ? Vh.data_ptr<scalar_t>() : nullptr;
  auto* info_data = info.data_ptr<int32_t>();
  const int64_t a_stride = matrix_stride_of(A);
  const int64_t s_stride = S.size(-1);
  const int64_t u_stride = compute_uv ? matrix_stride_of(U) : 1;
  const int64_t vh_stride = compute_uv ? matrix_stride_of(Vh) : 1;
  const char jobz = compute_uv ? (full_matrices ? 'A' : 'S') : 'N';
  const int64_t k = std::min(m, n);
  const int64_t lda = std::max<int64_t>(1, A.stride(-1));
  const int64_t ldu = compute_uv ? std::max<int64_t>(1, U.stride(-1)) : 1;
  const int64_t ldvh = compute_uv ? std::max<int64_t>(1, Vh.stride(-1)) : 1;

  const size_t iwork_len = static_cast<size_t>(std::max<int64_t>(1, 8 * k));
  const size_t rwork_len =
      LinalgScalarTraits<scalar_t>::is_complex
          ? static_cast<size_t>(
                std::max<int64_t>(1, svd_real_workspace(jobz, m, n)))
          : size_t{1};
  std::vector<int64_t> iwork_q(iwork_len);
  std::vector<value_t> rwork_q(rwork_len);
  scalar_t work_opt{};
  if constexpr (is_float) {
    cpu::lapack_sgesdd(jobz, m, n, a_data, lda, s_data, u_data, ldu, vh_data,
                       ldvh, &work_opt, -1, iwork_q.data());
  } else if constexpr (is_double) {
    cpu::lapack_dgesdd(jobz, m, n, a_data, lda, s_data, u_data, ldu, vh_data,
                       ldvh, &work_opt, -1, iwork_q.data());
  } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
    cpu::lapack_cgesdd(jobz, m, n, a_data, lda, s_data, u_data, ldu, vh_data,
                       ldvh, &work_opt, -1, rwork_q.data(), iwork_q.data());
  } else {
    cpu::lapack_zgesdd(jobz, m, n, a_data, lda, s_data, u_data, ldu, vh_data,
                       ldvh, &work_opt, -1, rwork_q.data(), iwork_q.data());
  }
  int64_t lwork = 1;
  if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt.real()));
  } else {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt));
  }

  mps_parallel_for(batch_size, [&](int64_t i) {
    std::vector<scalar_t> work(static_cast<size_t>(lwork));
    std::vector<int64_t> iwork(iwork_len);
    std::vector<value_t> rwork(rwork_len);
    int64_t err = 0;
    if constexpr (is_float) {
      err = cpu::lapack_sgesdd(jobz, m, n, &a_data[i * a_stride], lda,
                               &s_data[i * s_stride],
                               compute_uv ? &u_data[i * u_stride] : nullptr,
                               ldu,
                               compute_uv ? &vh_data[i * vh_stride] : nullptr,
                               ldvh, work.data(), lwork, iwork.data());
    } else if constexpr (is_double) {
      err = cpu::lapack_dgesdd(jobz, m, n, &a_data[i * a_stride], lda,
                               &s_data[i * s_stride],
                               compute_uv ? &u_data[i * u_stride] : nullptr,
                               ldu,
                               compute_uv ? &vh_data[i * vh_stride] : nullptr,
                               ldvh, work.data(), lwork, iwork.data());
    } else if constexpr (std::is_same_v<scalar_t, complex<float>>) {
      err = cpu::lapack_cgesdd(jobz, m, n, &a_data[i * a_stride], lda,
                               &s_data[i * s_stride],
                               compute_uv ? &u_data[i * u_stride] : nullptr,
                               ldu,
                               compute_uv ? &vh_data[i * vh_stride] : nullptr,
                               ldvh, work.data(), lwork, rwork.data(),
                               iwork.data());
    } else {
      err = cpu::lapack_zgesdd(jobz, m, n, &a_data[i * a_stride], lda,
                               &s_data[i * s_stride],
                               compute_uv ? &u_data[i * u_stride] : nullptr,
                               ldu,
                               compute_uv ? &vh_data[i * vh_stride] : nullptr,
                               ldvh, work.data(), lwork, rwork.data(),
                               iwork.data());
    }
    info_data[i] = static_cast<int32_t>(err);
  });
}

void fill_identity_column_major_inplace(Tensor& mat) {
  if (mat.numel() == 0) return;
  const int64_t n = mat.size(-1);
  const int64_t ms = n * n;
  const int64_t bs = batch_count_of(mat);
  synchronizeHostAccess();
  run_linalg(mat.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    T* p = mat.data_ptr<T>();
    std::memset(p, 0, static_cast<size_t>(mat.numel()) * sizeof(T));
    mps_parallel_for(bs, [&](int64_t b) {
      T* m = p + b * ms;
      for (int64_t d = 0; d < n; ++d) m[d * n + d] = T(1);
    });
  });
}

std::tuple<Tensor, Tensor, Tensor> svd_impl(const Tensor& A, bool full_matrices,
                                            bool compute_uv) {
  cpu::require_lapack("linalg.svd");
  check_is_matrix(A, "linalg.svd");
  const int64_t m = A.size(-2);
  const int64_t n = A.size(-1);
  const int64_t k = std::min(m, n);
  const auto batch = batch_shape_of(A);
  Tensor U, S, Vh;
  if (compute_uv) {
    U = empty_column_major(cat_batch(batch, {m, full_matrices ? m : k}),
                           A.dtype(), A.device());
    Vh = empty_column_major(cat_batch(batch, {full_matrices ? n : k, n}),
                            A.dtype(), A.device());
  } else {
    U = Tensor::empty({0}, A.dtype(), A.device());
    Vh = Tensor::empty({0}, A.dtype(), A.device());
  }
  S = Tensor::empty(cat_batch(batch, {k}), toRealValueType(A.dtype()),
                    A.device());
  Tensor info = empty_info_like(A, batch);
  if (A.numel() == 0) {
    if (compute_uv && full_matrices) {
      if (U.numel() != 0) fill_identity_column_major_inplace(U);
      if (Vh.numel() != 0) fill_identity_column_major_inplace(Vh);
    }
  } else {
    Tensor a_copy = clone_batched_column_major(A);
    run_linalg(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      apply_svd<T>(a_copy, full_matrices, compute_uv, U, S, Vh, info);
    });
  }
  linalg_check_errors(info, "linalg.svd", A.dim() == 2);
  if (!compute_uv) {
    U = Tensor::empty(cat_batch(batch, {m, 0}), A.dtype(), A.device());
    Vh = Tensor::empty(cat_batch(batch, {0, n}), A.dtype(), A.device());
  }
  return {U.contiguous(), S.contiguous(), Vh.contiguous()};
}

std::tuple<Tensor, Tensor, Tensor> linalg_svd_internal_mps(
    const Tensor& A, bool full_matrices, bool compute_uv,
    const std::optional<std::string>& driver) {
  if (driver.has_value()) {
    TP_THROW(RuntimeError,
             "linalg.svd: keyword argument `driver=` is only supported on CUDA "
             "inputs");
  }
  return svd_impl(A, full_matrices, compute_uv);
}

std::tuple<Tensor, Tensor, Tensor> linalg_svd_internal_out_mps(
    const Tensor& A, bool full_matrices, bool compute_uv,
    const std::optional<std::string>& driver, Tensor& U, Tensor& S,
    Tensor& Vh) {
  auto result = linalg_svd_internal_mps(A, full_matrices, compute_uv, driver);
  write_linalg_output("linalg.svd", std::get<0>(result), U);
  write_linalg_output("linalg.svd", std::get<1>(result), S);
  write_linalg_output("linalg.svd", std::get<2>(result), Vh);
  return {U, S, Vh};
}

std::tuple<Tensor, Tensor, Tensor> linalg_svd_out_mps(
    const Tensor& A, bool full_matrices,
    const std::optional<std::string>& driver, Tensor& U, Tensor& S,
    Tensor& Vh) {
  return linalg_svd_internal_out_mps(A, full_matrices, true, driver, U, S, Vh);
}

Tensor& linalg_svdvals_out_mps(const Tensor& A,
                               const std::optional<std::string>& driver,
                               Tensor& out) {
  auto result = linalg_svd_internal_mps(A, false, false, driver);
  write_linalg_output("linalg.svdvals", std::get<1>(result), out);
  return out;
}

std::tuple<Tensor, Tensor, Tensor> svd_legacy_mps(const Tensor& self, bool some,
                                                  bool compute_uv) {
  if (!isFloatingOrComplexType(self.dtype())) {
    TP_THROW(TypeError, "svd: only floating/complex tensors are supported");
  }
  check_is_matrix(self, "svd");
  if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
    auto res = svd_legacy_mps(self.to(DType::Float32), some, compute_uv);
    return {std::get<0>(res).to(self.dtype()),
            std::get<1>(res).to(self.dtype()),
            std::get<2>(res).to(self.dtype())};
  }
  const int64_t m = self.size(-2);
  const int64_t n = self.size(-1);
  Tensor U, S, Vh;
  if (compute_uv) {
    std::tie(U, S, Vh) = ops::linalg_svd(self, !some, std::nullopt);
  } else {
    S = ops::linalg_svdvals(self, std::nullopt);
    const auto batch = batch_shape_of(self);
    U = Tensor::zeros(cat_batch(batch, {m, m}), self.dtype(), self.device());
    Vh = Tensor::zeros(cat_batch(batch, {n, n}), self.dtype(), self.device());
  }
  return {U, S, mps_mH(Vh).contiguous()};
}

// ---------------------------------------------------------------------------
// QR, geqrf, ormqr, linalg_householder_product
// ---------------------------------------------------------------------------
template <typename scalar_t>
void apply_geqrf(const Tensor& input, const Tensor& tau) {
  const int64_t batch_size = batch_count_of(input);
  const int64_t m = input.size(-2);
  const int64_t n = input.size(-1);
  if (batch_size == 0 || m == 0 || n == 0) return;

  synchronizeHostAccess();
  auto* input_data = input.data_ptr<scalar_t>();
  auto* tau_data = tau.data_ptr<scalar_t>();
  const int64_t input_matrix_stride = matrix_stride_of(input);
  const int64_t tau_stride = tau.size(-1);
  const int64_t lda = std::max<int64_t>(1, m);

  scalar_t work_opt{};
  mps_lapack_geqrf(m, n, input_data, lda, tau_data, &work_opt, -1);
  int64_t lwork = 1;
  if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
    lwork = std::max<int64_t>(n, static_cast<int64_t>(work_opt.real()));
  } else {
    lwork = std::max<int64_t>(n, static_cast<int64_t>(work_opt));
  }

  mps_parallel_for(batch_size, [&](int64_t i) {
    std::vector<scalar_t> work(static_cast<size_t>(lwork));
    scalar_t* a = &input_data[i * input_matrix_stride];
    scalar_t* t = &tau_data[i * tau_stride];
    mps_lapack_geqrf(m, n, a, lda, t, work.data(), lwork);
  });
}

template <typename scalar_t>
void apply_orgqr(Tensor& self, const Tensor& tau) {
  const int64_t batch_size = batch_count_of(self);
  const int64_t m = self.size(-2);
  const int64_t n = self.size(-1);
  const int64_t k = tau.size(-1);
  if (batch_size == 0 || m == 0 || n == 0) return;

  synchronizeHostAccess();
  auto* self_data = self.data_ptr<scalar_t>();
  const auto* tau_data = tau.numel() > 0 ? tau.data_ptr<scalar_t>() : nullptr;
  const int64_t self_matrix_stride = matrix_stride_of(self);
  const int64_t tau_stride = k;
  const int64_t lda = std::max<int64_t>(1, m);

  scalar_t work_opt{};
  mps_lapack_orgqr(m, n, k, self_data, lda, tau_data, &work_opt, -1);
  int64_t lwork = 1;
  if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt.real()));
  } else {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt));
  }

  mps_parallel_for(batch_size, [&](int64_t i) {
    std::vector<scalar_t> work(static_cast<size_t>(lwork));
    scalar_t* s = &self_data[i * self_matrix_stride];
    const scalar_t* t = tau_data ? &tau_data[i * tau_stride] : nullptr;
    mps_lapack_orgqr(m, n, k, s, lda, t, work.data(), lwork);
  });
}

std::tuple<Tensor, Tensor> linalg_qr_mps(const Tensor& A,
                                         const std::string& mode) {
  cpu::require_lapack("linalg.qr");
  check_is_matrix(A, "linalg.qr");
  if (mode != "reduced" && mode != "complete" && mode != "r") {
    TP_THROW(RuntimeError, "linalg.qr: mode '", mode,
             "' not recognized. Mode must be one of 'reduced', 'complete' or "
             "'r'");
  }
  const bool compute_q = mode != "r";
  const bool reduced = mode == "reduced" || !compute_q;
  const int64_t m = A.size(-2);
  const int64_t n = A.size(-1);
  const int64_t k = std::min(m, n);
  const auto batch = batch_shape_of(A);
  const int64_t bs = linear_batch_size(batch);

  Tensor QR = clone_batched_column_major(A);
  Tensor tau = Tensor::empty(cat_batch(batch, {k}), A.dtype(), A.device());
  if (bs > 0 && k > 0) {
    run_linalg(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      apply_geqrf<T>(QR, tau);
    });
  }

  Tensor Q_out = Tensor::empty({0}, A.dtype(), A.device());
  if (compute_q) {
    const int64_t qcols = reduced ? k : m;
    Tensor Q_in =
        empty_column_major(cat_batch(batch, {m, qcols}), A.dtype(), A.device());
    if (bs > 0 && m > 0 && qcols > 0) {
      if (k == 0) {
        fill_identity_column_major_inplace(Q_in);
      } else {
        synchronizeHostAccess();
        run_linalg(A.dtype(), [&](auto tag) {
          using T = std::remove_pointer_t<decltype(tag)>;
          const auto* src = QR.data_ptr<T>();
          auto* dst = Q_in.data_ptr<T>();
          const int64_t copy_cols = std::min(qcols, k);
          std::memset(dst, 0, static_cast<size_t>(Q_in.numel()) * sizeof(T));
          mps_parallel_for(bs, [&](int64_t b) {
            for (int64_t col = 0; col < copy_cols; ++col) {
              std::memcpy(dst + (b * m * qcols) + col * m,
                          src + (b * m * n) + col * m,
                          sizeof(T) * static_cast<size_t>(m));
            }
          });
          apply_orgqr<T>(Q_in, tau);
        });
      }
    }
    Q_out = Q_in.contiguous();
  }

  const int64_t rrows = reduced ? k : m;
  Tensor R =
      empty_column_major(cat_batch(batch, {rrows, n}), A.dtype(), A.device());
  if (bs > 0 && rrows > 0 && n > 0) {
    synchronizeHostAccess();
    run_linalg(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      const auto* src = QR.data_ptr<T>();
      auto* dst = R.data_ptr<T>();
      mps_parallel_for(bs, [&](int64_t b) {
        for (int64_t col = 0; col < n; ++col) {
          for (int64_t row = 0; row < rrows; ++row) {
            dst[b * rrows * n + col * rrows + row] =
                (col >= row && row < m) ? src[b * m * n + col * m + row] : T(0);
          }
        }
      });
    });
  }
  return {Q_out, R.contiguous()};
}

std::tuple<Tensor, Tensor> linalg_qr_out_mps(const Tensor& A,
                                             const std::string& mode,
                                             Tensor& Q, Tensor& R) {
  auto result = linalg_qr_mps(A, mode);
  write_linalg_output("linalg.qr", std::get<0>(result), Q);
  write_linalg_output("linalg.qr", std::get<1>(result), R);
  return {Q, R};
}

std::tuple<Tensor, Tensor> geqrf_mps(const Tensor& self) {
  cpu::require_lapack("geqrf");
  if (self.dim() < 2) {
    TP_THROW(RuntimeError, "geqrf(): input must have at least 2 dimensions");
  }
  if (!linalg_decomposition_dtype(self.dtype())) {
    TP_THROW(RuntimeError,
             "geqrf(): only float32/float64/complex64/complex128 matrices are "
             "supported on MPS");
  }
  const int64_t m = self.size(-2);
  const int64_t n = self.size(-1);
  const int64_t k = std::min(m, n);
  Tensor tau =
      Tensor::zeros(cat_batch(batch_shape_of(self), {k}), self.dtype(),
                    self.device());
  Tensor QR = clone_batched_column_major(self);
  if (k == 0 || self.numel() == 0) return {QR.contiguous(), tau};
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    apply_geqrf<T>(QR, tau);
  });
  return {QR.contiguous(), tau};
}

std::tuple<Tensor, Tensor> geqrf_out_mps(const Tensor& self, Tensor& a,
                                         Tensor& tau) {
  auto result = geqrf_mps(self);
  write_linalg_output("geqrf", std::get<0>(result), a);
  write_linalg_output("geqrf", std::get<1>(result), tau);
  return {a, tau};
}

Tensor ormqr_mps(const Tensor& self, const Tensor& input2,
                 const Tensor& input3, bool left, bool transpose) {
  cpu::require_lapack("ormqr");
  if (self.dim() < 2) {
    TP_THROW(RuntimeError, "ormqr(): input must have at least 2 dimensions");
  }
  if (self.dtype() != input2.dtype() || self.dtype() != input3.dtype()) {
    TP_THROW(RuntimeError,
             "ormqr(): self, tau and other must share the same dtype");
  }
  if (self.device() != input2.device() || self.device() != input3.device()) {
    TP_THROW(DeviceMismatchError,
             "ormqr(): self, tau and other must be on the same device");
  }
  if (!linalg_decomposition_dtype(self.dtype())) {
    TP_THROW(RuntimeError,
             "ormqr(): only float32/float64/complex64/complex128 reflectors "
             "are supported on MPS");
  }
  const int64_t m = self.size(-2);
  const int64_t cols = self.size(-1);
  const int64_t q = left ? input3.size(-2) : input3.size(-1);
  if (q != m) {
    TP_THROW(RuntimeError,
             "ormqr(): reflector matrix and other disagree on the matched "
             "dimension: got ",
             m, " vs ", q);
  }
  const int64_t k = input2.size(-1);
  if (k != std::min(m, cols)) {
    TP_THROW(RuntimeError,
             "ormqr(): tau must hold one scale per reflector, expected ",
             std::min(m, cols), " but got ", k);
  }
  if (self.dim() - input2.dim() != 1) {
    TP_THROW(RuntimeError,
             "ormqr(): tau must have exactly one dimension less than the "
             "reflector matrix, got ",
             input2.dim(), " and ", self.dim());
  }
  if (self.dim() != input3.dim()) {
    TP_THROW(RuntimeError,
             "ormqr(): reflector matrix and other must have the same rank, got ",
             self.dim(), " and ", input3.dim());
  }
  const auto batch = batch_shape_of(self);
  if (self.dim() > 2) {
    const Size t_shape = input2.shape();
    const std::vector<int64_t> tau_batch(t_shape.begin(), t_shape.end() - 1);
    const auto other_batch = batch_shape_of(input3);
    if (tau_batch != batch || other_batch != batch) {
      TP_THROW(RuntimeError,
               "ormqr(): tau and other must carry the same batch extents as "
               "the reflector matrix");
    }
  }
  if (k == 0 || q == 0 || input3.numel() == 0) {
    return input3.clone();
  }

  Tensor QR = clone_batched_column_major(self);
  Tensor tau_c = input2.contiguous();
  Tensor C = clone_batched_column_major(input3);
  const int64_t cm = C.size(-2);
  const int64_t cn = C.size(-1);
  const int64_t bs = linear_batch_size(batch);
  const char side = left ? 'L' : 'R';
  const char trans =
      transpose ? (isComplexType(self.dtype()) ? 'C' : 'T') : 'N';
  const int64_t lda = std::max<int64_t>(1, m);
  const int64_t ldc = std::max<int64_t>(1, cm);
  const int64_t qr_ms = matrix_stride_of(QR);
  const int64_t c_ms = matrix_stride_of(C);

  bool used_direct_ormqr = false;
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    if (!has_ormqr_symbol<T>()) return;
    used_direct_ormqr = true;
    synchronizeHostAccess();
    const T* qr_base = QR.data_ptr<T>();
    const T* tau_base = tau_c.data_ptr<T>();
    T* c_base = C.data_ptr<T>();
    T work_opt{};
    mps_lapack_ormqr<T>(side, trans, cm, cn, k, qr_base, lda, tau_base, c_base,
                        ldc, &work_opt, -1);
    int64_t lwork = 1;
    if constexpr (LinalgScalarTraits<T>::is_complex) {
      lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt.real()));
    } else {
      lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt));
    }
    mps_parallel_for(bs, [&](int64_t i) {
      std::vector<T> work(static_cast<size_t>(lwork));
      mps_lapack_ormqr<T>(side, trans, cm, cn, k, qr_base + i * qr_ms, lda,
                          tau_base + i * k, c_base + i * c_ms, ldc,
                          work.data(), lwork);
    });
  });

  if (used_direct_ormqr) {
    return C.contiguous();
  }

  // Fallback via orgqr + matmul if an external LAPACK lacks *ormqr/*unmqr.
  Tensor Q_in =
      empty_column_major(cat_batch(batch, {q, q}), self.dtype(), self.device());
  synchronizeHostAccess();
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const T* src = QR.data_ptr<T>();
    T* dst = Q_in.data_ptr<T>();
    std::memset(dst, 0, static_cast<size_t>(Q_in.numel()) * sizeof(T));
    mps_parallel_for(bs, [&](int64_t b) {
      for (int64_t col = 0; col < k; ++col) {
        std::memcpy(dst + b * q * q + col * q, src + b * m * cols + col * m,
                    sizeof(T) * static_cast<size_t>(q));
      }
    });
    apply_orgqr<T>(Q_in, tau_c);
  });
  Tensor Q_row = Q_in.contiguous();
  Tensor Q_op = transpose ? mps_mH(Q_row) : Q_row;
  return left ? mps_batched_matmul(Q_op, input3)
              : mps_batched_matmul(input3, Q_op);
}

Tensor& ormqr_out_mps(const Tensor& self, const Tensor& input2,
                      const Tensor& input3, bool left, bool transpose,
                      Tensor& out) {
  write_linalg_output("ormqr", ormqr_mps(self, input2, input3, left, transpose),
                      out);
  return out;
}

Tensor linalg_householder_product_mps(const Tensor& input, const Tensor& tau) {
  cpu::require_lapack("linalg.householder_product");
  check_is_matrix(input, "linalg.householder_product");
  if (input.size(-2) < input.size(-1)) {
    TP_THROW(RuntimeError,
             "linalg.householder_product: If input has size (..., m, n), n "
             "must be less than or equal to m, but got n = ",
             input.size(-1), " and m = ", input.size(-2));
  }
  if (tau.dim() < 1 || input.size(-1) < tau.size(-1)) {
    TP_THROW(RuntimeError,
             "linalg.householder_product: input.shape[-1] must be greater than "
             "or equal to tau.shape[-1]");
  }
  if (input.dim() - tau.dim() != 1) {
    TP_THROW(RuntimeError,
             "linalg.householder_product: Expected tau to have one dimension "
             "less than input, but got tau.ndim equal to ",
             tau.dim(), " and input.ndim is equal to ", input.dim());
  }
  for (int64_t i = 0; i < input.dim() - 2; ++i) {
    if (input.size(i) != tau.size(i)) {
      TP_THROW(RuntimeError,
               "linalg.householder_product: Expected batch dimensions of tau "
               "to be equal to input.shape[:-2]");
    }
  }
  if (tau.size(-1) != std::min(input.size(-2), input.size(-1))) {
    TP_THROW(RuntimeError,
             "linalg.householder_product: If tau has size (..., k), then when "
             "input has size (..., m, n) we require k == min(m, n)");
  }
  if (tau.dtype() != input.dtype()) {
    TP_THROW(RuntimeError,
             "linalg.householder_product: input and tau must have the same "
             "dtype");
  }
  if (tau.device() != input.device()) {
    TP_THROW(DeviceMismatchError,
             "linalg.householder_product: input and tau must be on the same "
             "device");
  }
  Tensor tau_work = tau.is_contiguous() ? tau : tau.contiguous();
  Tensor result = clone_batched_column_major(input);
  run_linalg(input.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    apply_orgqr<T>(result, tau_work);
  });
  return result.contiguous();
}

Tensor& linalg_householder_product_out_mps(const Tensor& input,
                                           const Tensor& tau, Tensor& out) {
  write_linalg_output("linalg.householder_product",
                      linalg_householder_product_mps(input, tau), out);
  return out;
}

// ---------------------------------------------------------------------------
// Least squares (gels / gelsy / gelsd / gelss): linalg_lstsq
// ---------------------------------------------------------------------------
template <typename T>
void apply_lstsq(const Tensor& A, Tensor& B, Tensor& rank,
                 Tensor& singular_values, double rcond, LstsqDriver driver) {
  using R = typename LinalgScalarTraits<T>::value_type;
  const int64_t m = A.size(-2);
  const int64_t n = A.size(-1);
  const int64_t nrhs = B.size(-1);
  const int64_t bs = linear_batch_size(batch_shape_of(A));
  if (bs == 0 || m == 0 || n == 0 || nrhs == 0) return;

  synchronizeHostAccess();
  const int64_t lda = std::max<int64_t>(1, m);
  const int64_t ldb = std::max<int64_t>({int64_t{1}, m, n});

  auto* a_data = A.data_ptr<T>();
  auto* b_data = B.data_ptr<T>();
  auto* rank_data = (driver == LstsqDriver::Gels)
                        ? static_cast<int64_t*>(nullptr)
                        : rank.data_ptr<int64_t>();
  auto* s_data = (driver == LstsqDriver::Gelsd || driver == LstsqDriver::Gelss)
                     ? singular_values.data_ptr<R>()
                     : static_cast<R*>(nullptr);

  std::vector<int64_t> jpvt_q(
      driver == LstsqDriver::Gelsy
          ? static_cast<size_t>(std::max<int64_t>(1, n))
          : size_t{0});
  T work_opt{};
  R rwork_opt{};
  int64_t iwork_opt = 0;
  int64_t rank_opt = 0;
  const int64_t qinfo = mps_lapack_lstsq_call(
      driver, m, n, nrhs, a_data, lda, b_data, ldb, &work_opt, -1,
      jpvt_q.empty() ? nullptr : jpvt_q.data(), static_cast<R>(rcond),
      &rank_opt, &rwork_opt, s_data, &iwork_opt);
  if (qinfo != 0) {
    TP_THROW(RuntimeError,
             "linalg.lstsq: workspace query failed with error code ", qinfo);
  }
  int64_t lwork = 1;
  if constexpr (LinalgScalarTraits<T>::is_complex) {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt.real()));
  } else {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt));
  }
  int64_t rwork_size = 0;
  if constexpr (LinalgScalarTraits<T>::is_complex) {
    if (driver == LstsqDriver::Gelsy) {
      rwork_size = std::max<int64_t>(1, 2 * n);
    } else if (driver == LstsqDriver::Gelss) {
      rwork_size = std::max<int64_t>(1, 5 * std::min(m, n));
    } else if (driver == LstsqDriver::Gelsd) {
      rwork_size = std::max<int64_t>(1, static_cast<int64_t>(rwork_opt));
    }
  }
  const int64_t iwork_size =
      (driver == LstsqDriver::Gelsd) ? std::max<int64_t>(1, iwork_opt) : 0;

  std::vector<int64_t> err_codes(static_cast<size_t>(bs), 0);
  mps_parallel_for(bs, [&](int64_t i) {
    std::vector<T> work(static_cast<size_t>(lwork));
    std::vector<int64_t> jpvt(
        driver == LstsqDriver::Gelsy
            ? static_cast<size_t>(std::max<int64_t>(1, n))
            : size_t{0},
        int64_t{0});
    std::vector<R> rwork(static_cast<size_t>(rwork_size));
    std::vector<int64_t> iwork(static_cast<size_t>(iwork_size));
    int64_t rank_value = 0;
    const int64_t info_value = mps_lapack_lstsq_call(
        driver, m, n, nrhs, a_data + i * m * n, lda, b_data + i * ldb * nrhs,
        ldb, work.data(), lwork, jpvt.empty() ? nullptr : jpvt.data(),
        static_cast<R>(rcond), &rank_value,
        rwork.empty() ? nullptr : rwork.data(),
        s_data ? s_data + i * std::min(m, n) : nullptr,
        iwork.empty() ? nullptr : iwork.data());
    err_codes[static_cast<size_t>(i)] = info_value;
    if (rank_data) rank_data[i] = rank_value;
  });

  for (int64_t i = 0; i < bs; ++i) {
    if (err_codes[static_cast<size_t>(i)] != 0) {
      TP_THROW(RuntimeError, "linalg.lstsq: (Batch element ", i,
               ") The least squares solution could not be computed (error "
               "code: ",
               err_codes[static_cast<size_t>(i)], ").");
    }
  }
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_lstsq_mps(
    const Tensor& A, const Tensor& B, std::optional<double> rcond,
    const std::optional<std::string>& driver_opt) {
  const char* api = "linalg.lstsq";
  cpu::require_lapack(api);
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

  const auto batch = broadcast_batch(A, B_2d);
  const int64_t m = A.size(-2);
  const int64_t n = A.size(-1);
  const int64_t nrhs = B_2d.size(-1);
  const int64_t bs = linear_batch_size(batch);

  if (m == 0 || n == 0 || nrhs == 0 || bs == 0) {
    Tensor sol =
        Tensor::zeros(cat_batch(batch, {n, nrhs}), B.dtype(), B.device());
    if (vector_case) sol = sol.squeeze(-1);
    Tensor res = Tensor::empty({0}, toRealValueType(B.dtype()), B.device());
    Tensor rnk = (driver_type == LstsqDriver::Gels)
                     ? Tensor::empty({0}, DType::Int64, B.device())
                     : Tensor::zeros(batch, DType::Int64, B.device());
    Tensor sv = (driver_type == LstsqDriver::Gelsd ||
                 driver_type == LstsqDriver::Gelss)
                    ? Tensor::empty(cat_batch(batch, {std::min(m, n)}),
                                    toRealValueType(A.dtype()), A.device())
                    : Tensor::empty({0}, toRealValueType(A.dtype()),
                                    A.device());
    return {sol, res, rnk, sv};
  }

  const double epsilon =
      (A.dtype() == DType::Float32 || A.dtype() == DType::ComplexFloat)
          ? static_cast<double>(std::numeric_limits<float>::epsilon())
          : std::numeric_limits<double>::epsilon();
  const double rcond_value = rcond.value_or(
      epsilon * static_cast<double>(std::max(m, n)));
  const int64_t ldb = std::max<int64_t>({int64_t{1}, m, n});

  Tensor A_work = clone_batched_column_major(expand_to_batch(A, batch));
  Tensor B_work =
      empty_column_major(cat_batch(batch, {ldb, nrhs}), B.dtype(), B.device());
  const Tensor B_source = expand_to_batch(B_2d, batch).contiguous();
  synchronizeHostAccess();
  run_linalg(A.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    auto* dst = B_work.data_ptr<T>();
    const auto* src = B_source.data_ptr<T>();
    std::memset(dst, 0, static_cast<size_t>(B_work.numel()) * sizeof(T));
    mps_parallel_for(bs, [&](int64_t i) {
      for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < nrhs; ++col) {
          dst[i * ldb * nrhs + col * ldb + row] =
              src[i * m * nrhs + row * nrhs + col];
        }
      }
    });
  });

  Tensor rank = (driver_type == LstsqDriver::Gels)
                    ? Tensor::empty({0}, DType::Int64, B.device())
                    : Tensor::empty(batch, DType::Int64, B.device());
  Tensor singular_values =
      (driver_type == LstsqDriver::Gelsd || driver_type == LstsqDriver::Gelss)
          ? Tensor::empty(cat_batch(batch, {std::min(m, n)}),
                          toRealValueType(A.dtype()), A.device())
          : Tensor::empty({0}, toRealValueType(A.dtype()), A.device());

  run_linalg(A.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    apply_lstsq<T>(A_work, B_work, rank, singular_values, rcond_value,
                   driver_type);
  });

  const Tensor solved = B_work.contiguous();
  Tensor solution = solved.slice(-2, 0, n).contiguous();
  if (vector_case) solution = solution.squeeze(-1);

  bool compute_residuals = (m > n) && (driver_type != LstsqDriver::Gelsy);
  if (compute_residuals &&
      (driver_type == LstsqDriver::Gelsd ||
       driver_type == LstsqDriver::Gelss)) {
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
    residuals = Tensor::empty(cat_batch(batch, {nrhs}),
                              toRealValueType(B.dtype()), B.device());
    synchronizeHostAccess();
    run_linalg(B.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      using R = typename LinalgScalarTraits<T>::value_type;
      const auto* src = B_work.data_ptr<T>();
      auto* dst = residuals.data_ptr<R>();
      mps_parallel_for(bs, [&](int64_t i) {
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
      });
    });
  }
  return {solution, residuals, rank, singular_values};
}

// ---------------------------------------------------------------------------
// Symmetric/Hermitian indefinite factorization (sytrf/hetrf):
// linalg_ldl_factor, linalg_ldl_factor_ex, linalg_ldl_solve
// ---------------------------------------------------------------------------
template <typename scalar_t>
void apply_ldl_factor(const Tensor& LD, const Tensor& pivots,
                      const Tensor& info, char uplo, bool hermitian) {
  const int64_t batch_size = batch_count_of(LD);
  const int64_t n = LD.size(-2);
  if (batch_size == 0 || n == 0) return;

  synchronizeHostAccess();
  auto* a_data = LD.data_ptr<scalar_t>();
  auto* pivots_data = pivots.data_ptr<int32_t>();
  auto* info_data = info.data_ptr<int32_t>();
  const int64_t lda = std::max<int64_t>(1, n);
  const int64_t a_stride = matrix_stride_of(LD);
  const int64_t pivots_stride = pivots.size(-1);

  scalar_t work_opt{};
  std::vector<int64_t> ipiv_q(static_cast<size_t>(n));
  mps_lapack_ldl_factor(uplo, hermitian, n, a_data, lda, ipiv_q.data(),
                        &work_opt, -1);
  int64_t lwork = 1;
  if constexpr (LinalgScalarTraits<scalar_t>::is_complex) {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt.real()));
  } else {
    lwork = std::max<int64_t>(1, static_cast<int64_t>(work_opt));
  }

  mps_parallel_for(batch_size, [&](int64_t i) {
    std::vector<scalar_t> work(static_cast<size_t>(lwork));
    std::vector<int64_t> ipiv(static_cast<size_t>(n));
    scalar_t* a = &a_data[i * a_stride];
    const int64_t err = mps_lapack_ldl_factor(uplo, hermitian, n, a, lda,
                                              ipiv.data(), work.data(), lwork);
    for (int64_t j = 0; j < n; ++j) {
      pivots_data[i * pivots_stride + j] =
          static_cast<int32_t>(ipiv[static_cast<size_t>(j)]);
    }
    info_data[i] = static_cast<int32_t>(err);
  });
}

std::tuple<Tensor, Tensor, Tensor> ldl_factor_impl(const Tensor& A,
                                                   bool hermitian,
                                                   bool check_errors) {
  const char* api = check_errors ? "linalg.ldl_factor_ex" : "linalg.ldl_factor";
  cpu::require_lapack(api);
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

std::tuple<Tensor, Tensor> linalg_ldl_factor_mps(const Tensor& A,
                                                 bool hermitian) {
  auto res = ldl_factor_impl(A, hermitian, false);
  linalg_check_errors(std::get<2>(res), "linalg.ldl_factor", A.dim() == 2);
  return {std::get<0>(res), std::get<1>(res)};
}

std::tuple<Tensor, Tensor, Tensor> linalg_ldl_factor_ex_mps(const Tensor& A,
                                                            bool hermitian,
                                                            bool check_errors) {
  return ldl_factor_impl(A, hermitian, check_errors);
}

Tensor linalg_ldl_solve_mps(const Tensor& LD, const Tensor& pivots,
                            const Tensor& B, bool hermitian) {
  const char* api = "linalg.ldl_solve";
  cpu::require_lapack(api);
  square_check_inputs(LD, api, "LD");
  check_is_matrix(B, api, "B");
  if (LD.device() != B.device() || LD.device() != pivots.device()) {
    TP_THROW(DeviceMismatchError, api,
             ": LD, pivots, and B must be on the same device");
  }
  if (LD.dtype() != B.dtype()) {
    TP_THROW(TypeError, api, ": LD and B must have the same dtype");
  }
  {
    Tensor pv64 = pivots.to(DType::Int64).contiguous();
    if (pv64.numel() > 0) {
      synchronizeHostAccess();
      const auto* pv = pv64.data_ptr<int64_t>();
      for (int64_t i = 0; i < pv64.numel(); ++i) {
        if (std::abs(pv[i]) < 1 || std::abs(pv[i]) > LD.size(-2)) {
          TP_THROW(RuntimeError,
                   "Pivots given to ldl_solve must all satisfy |pivot| >= 1. "
                   "Did you properly pass the result of ldl_factor?");
        }
      }
    }
  }
  const auto batch = broadcast_batch(LD, B);
  Tensor B_work = clone_batched_column_major(expand_to_batch(B, batch));
  Tensor LD_work = clone_batched_column_major(expand_to_batch(LD, batch));
  Tensor piv32 =
      pivots.expand(cat_batch(batch, {LD.size(-2)})).to(DType::Int32).contiguous();
  const int64_t n = LD.size(-2);
  const int64_t nrhs = B.size(-1);
  const int64_t bs = linear_batch_size(batch);
  if (n == 0 || nrhs == 0 || bs == 0) return B_work.contiguous();

  synchronizeHostAccess();
  run_linalg(LD.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const auto* a = LD_work.data_ptr<T>();
    auto* b = B_work.data_ptr<T>();
    const auto* piv = piv32.data_ptr<int32_t>();
    mps_parallel_for(bs, [&](int64_t i) {
      std::vector<int64_t> ipiv(static_cast<size_t>(n));
      for (int64_t j = 0; j < n; ++j) {
        ipiv[static_cast<size_t>(j)] = static_cast<int64_t>(piv[i * n + j]);
      }
      const int64_t err = mps_lapack_ldl_solve('L', hermitian, n, nrhs,
                                               &a[i * n * n], n, ipiv.data(),
                                               &b[i * n * nrhs], n);
      (void)err;
    });
  });
  return B_work.contiguous();
}

// ---------------------------------------------------------------------------
// High-level Linear Algebra: polar, matrix_sqrth, diagonal, vander,
// multi_dot, tensorinv, tensorsolve, powsum, matrix_norm, nuclear_norm,
// linalg_norm, pinv, matrix_rank, cond, matrix_power, vdot
// ---------------------------------------------------------------------------
std::tuple<Tensor, Tensor> linalg_polar_mps(const Tensor& A) {
  check_is_matrix(A, "linalg.polar");
  if (A.size(-2) < A.size(-1)) {
    TP_THROW(RuntimeError,
             "linalg.polar: input must have at least as many rows as columns, "
             "but got ",
             A.size(-2), " by ", A.size(-1), " matrices");
  }
  auto svd_res = ops::linalg_svd(A, false, std::nullopt);
  Tensor Up = std::get<0>(svd_res);
  Tensor S = std::get<1>(svd_res);
  Tensor Vh = std::get<2>(svd_res);

  if (is_metal_native_real_float(A.dtype())) {
    Tensor scaled_vh = ops::mul(ops::unsqueeze(S, -1), Vh);
    Tensor H = ops::matmul(ops::mH(Vh), scaled_vh);
    H = ops::mul(ops::add(H, ops::mH(H)), Scalar(0.5));
    Tensor U = ops::matmul(Up, Vh);
    return {U.contiguous(), H.contiguous()};
  }

  // Float64 / ComplexFloat / ComplexDouble: scale Vh rows on unified memory,
  // multiply via mps_batched_matmul, and Hermitian-symmetrize H.
  Tensor Vh_c = Vh.contiguous();
  Tensor S_c = S.contiguous();
  Tensor scaled_vh = Tensor::empty(shape_of(Vh_c), A.dtype(), A.device());
  const int64_t n = A.size(-1);
  const int64_t bs = linear_batch_size(batch_shape_of(A));
  if (bs > 0 && n > 0) {
    synchronizeHostAccess();
    run_linalg(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      using R = typename LinalgScalarTraits<T>::value_type;
      const T* vh_ptr = Vh_c.data_ptr<T>();
      const R* s_ptr = S_c.data_ptr<R>();
      T* out_ptr = scaled_vh.data_ptr<T>();
      const int64_t ms = n * n;
      mps_parallel_for(bs, [&](int64_t b) {
        for (int64_t r = 0; r < n; ++r) {
          const R sv = s_ptr[b * n + r];
          for (int64_t c = 0; c < n; ++c) {
            out_ptr[b * ms + r * n + c] = vh_ptr[b * ms + r * n + c] * sv;
          }
        }
      });
    });
  }
  Tensor H = mps_batched_matmul(mps_mH(Vh_c), scaled_vh).contiguous();
  if (bs > 0 && n > 0) {
    synchronizeHostAccess();
    run_linalg(A.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      using R = typename LinalgScalarTraits<T>::value_type;
      T* hp = H.data_ptr<T>();
      const int64_t ms = n * n;
      mps_parallel_for(bs, [&](int64_t b) {
        T* mat = hp + b * ms;
        for (int64_t r = 0; r < n; ++r) {
          if constexpr (LinalgScalarTraits<T>::is_complex) {
            mat[r * n + r] = T(mat[r * n + r].real(), R(0));
          }
          for (int64_t c = r + 1; c < n; ++c) {
            const T avg = (mat[r * n + c] + linalg_conj(mat[c * n + r])) * R(0.5);
            mat[r * n + c] = avg;
            mat[c * n + r] = linalg_conj(avg);
          }
        }
      });
    });
  }
  Tensor U = mps_batched_matmul(Up, Vh_c);
  return {U.contiguous(), H.contiguous()};
}

std::tuple<Tensor, Tensor> linalg_polar_out_mps(const Tensor& A, Tensor& U,
                                                Tensor& H) {
  auto result = linalg_polar_mps(A);
  write_linalg_output("linalg.polar", std::get<0>(result), U);
  write_linalg_output("linalg.polar", std::get<1>(result), H);
  return {U, H};
}

void check_matrix_decomposition_input(const Tensor& input, bool hermitian,
                                      const char* name) {
  if (!linalg_decomposition_dtype(input.dtype()) || input.dim() < 2) {
    TP_THROW(TypeError, name,
             " expects a tensor with at least 2 dimensions of a supported "
             "dtype");
  }
  if (hermitian && input.size(-2) != input.size(-1)) {
    TP_THROW(RuntimeError, name, " hermitian input must be square");
  }
}

Tensor linalg_matrix_sqrth_mps(const Tensor& self) {
  check_matrix_decomposition_input(self, false, "linalg.matrix_sqrth");
  if (self.size(-2) != self.size(-1)) {
    TP_THROW(RuntimeError, "linalg.matrix_sqrth expects square matrices");
  }
  if (self.size(-1) == 0 || self.numel() == 0) return ops::clone(self, 0);
  auto decomp = ops::linalg_eigh(self, "L");
  Tensor values = std::get<0>(decomp);
  Tensor vectors = std::get<1>(decomp);
  if (is_metal_native_real_float(self.dtype())) {
    Tensor roots = ops::sqrt(ops::clamp_min(values, Scalar(0)));
    Tensor result = ops::matmul(
        ops::mul(vectors, ops::unsqueeze(roots, -2)), ops::mH(vectors));
    return ops::mul(ops::add(result, ops::mH(result)), Scalar(0.5));
  }

  Tensor vals_c = values.contiguous();
  Tensor vecs_c = vectors.contiguous();
  Tensor scaled = Tensor::empty(shape_of(vecs_c), self.dtype(), self.device());
  const int64_t n = self.size(-1);
  const int64_t bs = linear_batch_size(batch_shape_of(self));
  synchronizeHostAccess();
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    using R = typename LinalgScalarTraits<T>::value_type;
    const R* vp = vals_c.data_ptr<R>();
    const T* qp = vecs_c.data_ptr<T>();
    T* sp = scaled.data_ptr<T>();
    const int64_t ms = n * n;
    mps_parallel_for(bs, [&](int64_t b) {
      std::vector<R> roots(static_cast<size_t>(n));
      for (int64_t j = 0; j < n; ++j) {
        const R v = vp[b * n + j];
        roots[static_cast<size_t>(j)] = v > R(0) ? std::sqrt(v) : R(0);
      }
      for (int64_t r = 0; r < n; ++r) {
        for (int64_t c = 0; c < n; ++c) {
          sp[b * ms + r * n + c] =
              qp[b * ms + r * n + c] * roots[static_cast<size_t>(c)];
        }
      }
    });
  });
  Tensor result = mps_batched_matmul(scaled, mps_mH(vecs_c)).contiguous();
  synchronizeHostAccess();
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    using R = typename LinalgScalarTraits<T>::value_type;
    T* rp = result.data_ptr<T>();
    const int64_t ms = n * n;
    mps_parallel_for(bs, [&](int64_t b) {
      T* mat = rp + b * ms;
      for (int64_t r = 0; r < n; ++r) {
        if constexpr (LinalgScalarTraits<T>::is_complex) {
          mat[r * n + r] = T(mat[r * n + r].real(), R(0));
        }
        for (int64_t c = r + 1; c < n; ++c) {
          const T avg = (mat[r * n + c] + linalg_conj(mat[c * n + r])) * R(0.5);
          mat[r * n + c] = avg;
          mat[c * n + r] = linalg_conj(avg);
        }
      }
    });
  });
  return result;
}

Tensor linalg_diagonal_mps(const Tensor& A, int64_t offset, int64_t dim1,
                           int64_t dim2) {
  check_is_matrix(A, "linalg.diagonal");
  return ops::diagonal(A, offset, dim1, dim2);
}

Tensor vander_mps(const Tensor& x, std::optional<int64_t> N, bool increasing) {
  if (x.dim() != 1) {
    TP_THROW(RuntimeError, "x must be a one-dimensional tensor.");
  }
  const int64_t columns = N.value_or(x.size(0));
  if (columns < 0) TP_THROW(RuntimeError, "N must be non-negative.");

  const DType dtype = promoteTypes(x.dtype(), DType::Int64);
  const int64_t rows = x.size(0);
  if (dtype == DType::Float64 || dtype == DType::ComplexFloat ||
      dtype == DType::ComplexDouble) {
    Tensor out = Tensor::empty({rows, columns}, dtype, x.device());
    if (rows == 0 || columns == 0) return out;
    Tensor xc = (x.dtype() == dtype ? x : x.to(dtype)).contiguous();
    synchronizeHostAccess();
    run_linalg(dtype, [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      const T* xp = xc.data_ptr<T>();
      T* op = out.data_ptr<T>();
      for (int64_t i = 0; i < rows; ++i) {
        const T xi = xp[i];
        T acc = T(1);
        for (int64_t j = 0; j < columns; ++j) {
          const int64_t dst_col = increasing ? j : (columns - 1 - j);
          op[i * columns + dst_col] = acc;
          acc *= xi;
        }
      }
    });
    return out;
  }

  const std::optional<Device> device(x.device());
  Tensor result = ops::ones({rows, std::min<int64_t>(columns, 1)}, dtype,
                            device);
  if (columns > 1) {
    Tensor powers = ops::cumprod(
        ops::expand(ops::unsqueeze(x, 1), {rows, columns - 1}, false), 1,
        dtype);
    result = ops::cat({result, powers}, 1);
  }
  return increasing ? result : ops::flip(result, {1});
}

Tensor linalg_vander_mps(const Tensor& x, std::optional<int64_t> N) {
  return vander_mps(x, N, true);
}

Tensor linalg_multi_dot_impl(const std::vector<Tensor>& tensors) {
  const size_t count = tensors.size();
  if (count < 2) {
    TP_THROW(RuntimeError, "linalg.multi_dot(): expected at least 2 tensors");
  }
  std::vector<Tensor> matrices(count);
  std::vector<int64_t> output_shape;
  const Tensor& first = tensors.front();
  const Tensor& last = tensors.back();
  if (!first.defined() || (first.dim() != 1 && first.dim() != 2)) {
    TP_THROW(RuntimeError,
             "linalg.multi_dot(): the first tensor must be 1-D or 2-D");
  }
  if (!last.defined() || (last.dim() != 1 && last.dim() != 2)) {
    TP_THROW(RuntimeError,
             "linalg.multi_dot(): the last tensor must be 1-D or 2-D");
  }

  const bool first_vector = first.dim() == 1;
  const bool last_vector = last.dim() == 1;
  matrices[0] = first_vector ? ops::unsqueeze(first, 0) : first;
  matrices[count - 1] = last_vector ? ops::unsqueeze(last, -1) : last;
  if (!first_vector) output_shape.push_back(first.size(0));
  if (!last_vector) output_shape.push_back(last.size(-1));

  for (size_t i = 1; i + 1 < count; ++i) {
    if (!tensors[i].defined() || tensors[i].dim() != 2) {
      TP_THROW(RuntimeError, "linalg.multi_dot(): middle tensors must be 2-D");
    }
    matrices[i] = tensors[i];
  }

  const DType dtype = matrices[0].dtype();
  const Device device = matrices[0].device();
  for (size_t i = 1; i < count; ++i) {
    if (matrices[i].dtype() != dtype) {
      TP_THROW(TypeError,
               "linalg.multi_dot(): all tensors must have the same dtype");
    }
    if (matrices[i].device() != device) {
      TP_THROW(DeviceMismatchError,
               "linalg.multi_dot(): all tensors must be on the same device");
    }
    if (matrices[i - 1].size(-1) != matrices[i].size(0)) {
      TP_THROW(RuntimeError,
               "linalg.multi_dot(): tensor shapes cannot be multiplied");
    }
  }

  std::vector<int64_t> dimensions(count + 1);
  dimensions[0] = matrices[0].size(0);
  for (size_t i = 0; i < count; ++i) {
    dimensions[i + 1] = matrices[i].size(1);
  }

  std::vector<std::vector<int64_t>> costs(count,
                                          std::vector<int64_t>(count, 0));
  std::vector<std::vector<size_t>> splits(count, std::vector<size_t>(count, 0));
  for (size_t length = 2; length <= count; ++length) {
    for (size_t start = 0; start + length <= count; ++start) {
      const size_t end = start + length - 1;
      int64_t best = std::numeric_limits<int64_t>::max();
      for (size_t middle = start; middle < end; ++middle) {
        const int64_t candidate = costs[start][middle] +
                                  costs[middle + 1][end] +
                                  dimensions[start] * dimensions[middle + 1] *
                                      dimensions[end + 1];
        if (candidate < best) {
          best = candidate;
          splits[start][end] = middle;
        }
      }
      costs[start][end] = best;
    }
  }

  std::function<Tensor(size_t, size_t)> multiply = [&](size_t start,
                                                       size_t end) -> Tensor {
    if (start == end) return matrices[start];
    const size_t middle = splits[start][end];
    return mps_batched_matmul(multiply(start, middle),
                              multiply(middle + 1, end));
  };
  return ops::view(multiply(0, count - 1), output_shape);
}

Tensor linalg_multi_dot_mps(const std::vector<Tensor>& tensors) {
  return linalg_multi_dot_impl(tensors);
}

Tensor& linalg_multi_dot_out_mps(const std::vector<Tensor>& tensors,
                                 Tensor& out) {
  Tensor result = linalg_multi_dot_impl(tensors);
  write_linalg_output("linalg.multi_dot()", result, out);
  return out;
}

int64_t shape_product(const std::vector<int64_t>& shape) {
  int64_t product = 1;
  for (int64_t size : shape) product *= size;
  return product;
}

Tensor linalg_tensorinv_impl(const Tensor& self, int64_t ind) {
  if (ind <= 0) {
    TP_THROW(RuntimeError, "linalg.tensorinv(): ind must be a positive integer");
  }
  if (ind > self.dim()) {
    TP_THROW(RuntimeError,
             "linalg.tensorinv(): ind must not exceed the tensor rank");
  }
  const std::vector<int64_t> shape = shape_of(self);
  const auto split = shape.begin() + ind;
  const std::vector<int64_t> front(shape.begin(), split);
  const std::vector<int64_t> tail(split, shape.end());
  const int64_t front_product = shape_product(front);
  const int64_t tail_product = shape_product(tail);
  if (front_product != tail_product) {
    TP_THROW(RuntimeError,
             "linalg.tensorinv(): products of dimensions must match");
  }
  std::vector<int64_t> result_shape = tail;
  result_shape.insert(result_shape.end(), front.begin(), front.end());
  Tensor matrix = ops::reshape(self, {tail_product, front_product});
  return ops::reshape(ops::linalg_inv(matrix), result_shape);
}

Tensor linalg_tensorinv_mps(const Tensor& self, int64_t ind) {
  return linalg_tensorinv_impl(self, ind);
}

Tensor& linalg_tensorinv_out_mps(const Tensor& self, int64_t ind, Tensor& out) {
  if (out.defined()) {
    if (out.dtype() != self.dtype()) {
      TP_THROW(TypeError,
               "linalg.tensorinv(): output dtype must match input dtype");
    }
    if (out.device() != self.device()) {
      TP_THROW(DeviceMismatchError,
               "linalg.tensorinv(): output device must match input device");
    }
  }
  write_linalg_output("linalg.tensorinv()", linalg_tensorinv_impl(self, ind),
                      out);
  return out;
}

Tensor linalg_tensorsolve_impl(
    const Tensor& self, const Tensor& other,
    const std::optional<std::vector<int64_t>>& dims) {
  Tensor working = self;
  if (dims.has_value()) {
    const int64_t ndim = self.dim();
    std::vector<int64_t> normalized;
    normalized.reserve(dims->size());
    std::vector<bool> selected(static_cast<size_t>(ndim), false);
    for (int64_t dim : *dims) {
      if (dim < 0) dim += ndim;
      if (dim < 0 || dim >= ndim) {
        TP_THROW(IndexError, "linalg.tensorsolve(): dimension is out of range");
      }
      if (selected[static_cast<size_t>(dim)]) {
        TP_THROW(ValueError, "linalg.tensorsolve(): dimensions must be unique");
      }
      selected[static_cast<size_t>(dim)] = true;
      normalized.push_back(dim);
    }
    std::vector<int64_t> destination;
    destination.reserve(normalized.size());
    const int64_t first_destination =
        ndim - static_cast<int64_t>(normalized.size());
    for (size_t i = 0; i < normalized.size(); ++i) {
      destination.push_back(first_destination + static_cast<int64_t>(i));
    }
    working = ops::movedim(working, normalized, destination);
  }
  if (other.dim() > working.dim()) {
    TP_THROW(RuntimeError,
             "linalg.tensorsolve(): right-hand side rank is too large");
  }
  const std::vector<int64_t> working_shape = shape_of(working);
  const auto split = working_shape.begin() + other.dim();
  const std::vector<int64_t> result_shape(split, working_shape.end());
  const int64_t result_product = shape_product(result_shape);
  const int64_t other_product = shape_product(shape_of(other));
  if (result_product != other_product) {
    TP_THROW(RuntimeError,
             "linalg.tensorsolve(): flattened dimensions must match");
  }
  Tensor matrix = ops::reshape(working, {result_product, result_product});
  Tensor rhs = ops::reshape(other, {other_product});
  return ops::reshape(ops::linalg_solve(matrix, rhs), result_shape);
}

Tensor linalg_tensorsolve_mps(
    const Tensor& self, const Tensor& other,
    const std::optional<std::vector<int64_t>>& dims) {
  return linalg_tensorsolve_impl(self, other, dims);
}

Tensor& linalg_tensorsolve_out_mps(
    const Tensor& self, const Tensor& other,
    const std::optional<std::vector<int64_t>>& dims, Tensor& out) {
  if (out.defined()) {
    if (out.dtype() != self.dtype()) {
      TP_THROW(TypeError,
               "linalg.tensorsolve(): output dtype must match input dtype");
    }
    if (out.device() != self.device()) {
      TP_THROW(DeviceMismatchError,
               "linalg.tensorsolve(): output device must match input device");
    }
  }
  write_linalg_output("linalg.tensorsolve()",
                      linalg_tensorsolve_impl(self, other, dims), out);
  return out;
}

// ---------------------------------------------------------------------------
// Norms & PowSum (GPU-native for Float32/Float16/BFloat16 & ComplexFloat via
// magnitude projection; unified-memory FP64 reduction for Float64/ComplexDouble)
// ---------------------------------------------------------------------------
std::vector<int64_t> normalize_norm_dims(const std::vector<int64_t>& dims,
                                         int64_t ndim) {
  std::vector<int64_t> normalized;
  normalized.reserve(dims.size());
  std::vector<bool> seen(static_cast<size_t>(ndim), false);
  for (int64_t dim : dims) {
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) {
      TP_THROW(IndexError, "linalg norm dimension is out of range");
    }
    if (seen[static_cast<size_t>(dim)]) {
      TP_THROW(ValueError, "linalg norm dimensions must be unique");
    }
    seen[static_cast<size_t>(dim)] = true;
    normalized.push_back(dim);
  }
  return normalized;
}

DType validate_norm_dtype(const Tensor& self,
                          const std::optional<DType>& dtype) {
  if (!isFloatingOrComplexType(self.dtype())) {
    TP_THROW(TypeError, "linalg norm expects a floating or complex input");
  }
  if (!dtype.has_value()) return toRealValueType(self.dtype());
  if (!isFloatingOrComplexType(*dtype)) {
    TP_THROW(TypeError, "linalg norm dtype must be floating or complex");
  }
  if (isComplexType(self.dtype()) != isComplexType(*dtype)) {
    TP_THROW(TypeError,
             "linalg norm dtype must preserve the input value kind");
  }
  if (promoteTypes(self.dtype(), *dtype) != *dtype) {
    TP_THROW(TypeError, "linalg norm dtype must not narrow the input");
  }
  return toRealValueType(*dtype);
}

Tensor cast_norm_input(const Tensor& self, const std::optional<DType>& dtype,
                       DType* result_dtype) {
  *result_dtype = validate_norm_dtype(self, dtype);
  if (dtype.has_value() && self.dtype() != *dtype) return self.to(*dtype);
  return self;
}

std::vector<int64_t> all_dimensions(int64_t ndim) {
  std::vector<int64_t> dims;
  dims.reserve(static_cast<size_t>(ndim));
  for (int64_t dim = 0; dim < ndim; ++dim) dims.push_back(dim);
  return dims;
}

std::vector<int64_t> matrix_norm_output_shape(const Tensor& self,
                                              const std::vector<int64_t>& dims,
                                              bool keepdim) {
  std::vector<int64_t> shape = shape_of(self);
  if (keepdim) {
    shape[static_cast<size_t>(dims[0])] = 1;
    shape[static_cast<size_t>(dims[1])] = 1;
  } else {
    std::vector<int64_t> descending = dims;
    std::sort(descending.rbegin(), descending.rend());
    for (int64_t dim : descending) {
      shape.erase(shape.begin() + dim);
    }
  }
  return shape;
}

std::vector<int64_t> move_matrix_dims_to_end(int64_t first, int64_t second,
                                             int64_t ndim) {
  std::vector<int64_t> permutation;
  permutation.reserve(static_cast<size_t>(ndim));
  for (int64_t dim = 0; dim < ndim; ++dim) {
    if (dim != first && dim != second) permutation.push_back(dim);
  }
  permutation.push_back(first);
  permutation.push_back(second);
  return permutation;
}

std::vector<int64_t> inverse_permutation(
    const std::vector<int64_t>& permutation) {
  std::vector<int64_t> inverse(permutation.size());
  for (size_t i = 0; i < permutation.size(); ++i) {
    inverse[static_cast<size_t>(permutation[i])] = static_cast<int64_t>(i);
  }
  return inverse;
}

enum class RealReduceOp { Sum, Amax, Amin, PowSum, VectorNorm };

// Unified-memory Float64 reduction over arbitrary dimension subset.
Tensor mps_reduce_f64(const Tensor& src_f64, const std::vector<int64_t>& dims,
                      bool keepdim, RealReduceOp mode, double ord) {
  const int64_t ndim = src_f64.dim();
  std::vector<bool> reduced(static_cast<size_t>(ndim), false);
  for (int64_t d : dims) reduced[static_cast<size_t>(d)] = true;

  std::vector<int64_t> perm;
  std::vector<int64_t> out_shape;
  std::vector<int64_t> keep_shape;
  int64_t outer = 1;
  int64_t inner = 1;
  for (int64_t d = 0; d < ndim; ++d) {
    if (!reduced[static_cast<size_t>(d)]) {
      perm.push_back(d);
      outer *= src_f64.size(d);
      out_shape.push_back(src_f64.size(d));
      keep_shape.push_back(src_f64.size(d));
    } else if (keepdim) {
      keep_shape.push_back(1);
    }
  }
  for (int64_t d = 0; d < ndim; ++d) {
    if (reduced[static_cast<size_t>(d)]) {
      perm.push_back(d);
      inner *= src_f64.size(d);
    }
  }

  Tensor work =
      (ndim == 0 ? src_f64 : ops::permute(src_f64, perm)).contiguous();
  const std::vector<int64_t>& final_shape = keepdim ? keep_shape : out_shape;
  Tensor out = Tensor::empty(final_shape, DType::Float64, src_f64.device());
  if (outer == 0) return out;

  synchronizeHostAccess();
  const double* inp = work.numel() > 0 ? work.data_ptr<double>() : nullptr;
  double* outp = out.data_ptr<double>();
  mps_parallel_for(outer, [&](int64_t o) {
    const double* row = inp ? (inp + o * inner) : nullptr;
    if (inner == 0) {
      if (mode == RealReduceOp::Sum || mode == RealReduceOp::PowSum ||
          mode == RealReduceOp::VectorNorm) {
        outp[o] = 0.0;
      } else if (mode == RealReduceOp::Amax) {
        outp[o] = -std::numeric_limits<double>::infinity();
      } else {
        outp[o] = std::numeric_limits<double>::infinity();
      }
      return;
    }
    switch (mode) {
      case RealReduceOp::Sum: {
        double acc = 0.0;
        for (int64_t i = 0; i < inner; ++i) acc += row[i];
        outp[o] = acc;
        break;
      }
      case RealReduceOp::Amax: {
        double acc = row[0];
        for (int64_t i = 1; i < inner; ++i) {
          if (std::isnan(row[i]) || row[i] > acc) acc = row[i];
        }
        outp[o] = acc;
        break;
      }
      case RealReduceOp::Amin: {
        double acc = row[0];
        for (int64_t i = 1; i < inner; ++i) {
          if (std::isnan(row[i]) || row[i] < acc) acc = row[i];
        }
        outp[o] = acc;
        break;
      }
      case RealReduceOp::PowSum: {
        double acc = 0.0;
        for (int64_t i = 0; i < inner; ++i) {
          acc += std::pow(std::abs(row[i]), ord);
        }
        outp[o] = acc;
        break;
      }
      case RealReduceOp::VectorNorm: {
        if (ord == 0.0) {
          double acc = 0.0;
          for (int64_t i = 0; i < inner; ++i) acc += (row[i] != 0.0) ? 1.0 : 0.0;
          outp[o] = acc;
        } else if (std::isinf(ord) && ord > 0.0) {
          double acc = std::abs(row[0]);
          for (int64_t i = 1; i < inner; ++i) {
            const double v = std::abs(row[i]);
            if (std::isnan(v) || v > acc) acc = v;
          }
          outp[o] = acc;
        } else if (std::isinf(ord) && ord < 0.0) {
          double acc = std::abs(row[0]);
          for (int64_t i = 1; i < inner; ++i) {
            const double v = std::abs(row[i]);
            if (std::isnan(v) || v < acc) acc = v;
          }
          outp[o] = acc;
        } else if (ord == 1.0) {
          double acc = 0.0;
          for (int64_t i = 0; i < inner; ++i) acc += std::abs(row[i]);
          outp[o] = acc;
        } else if (ord == 2.0) {
          double acc = 0.0;
          for (int64_t i = 0; i < inner; ++i) acc += row[i] * row[i];
          outp[o] = std::sqrt(acc);
        } else {
          double acc = 0.0;
          for (int64_t i = 0; i < inner; ++i) {
            acc += std::pow(std::abs(row[i]), ord);
          }
          outp[o] = std::pow(acc, 1.0 / ord);
        }
        break;
      }
    }
  });
  return out;
}

Tensor mps_real_sum(const Tensor& x, const std::vector<int64_t>& dims,
                    bool keepdim) {
  if (x.dtype() == DType::Float64) {
    return mps_reduce_f64(x, dims, keepdim, RealReduceOp::Sum, 1.0);
  }
  return ops::sum(x, dims, keepdim, x.dtype());
}

Tensor mps_real_amax(const Tensor& x, const std::vector<int64_t>& dims,
                     bool keepdim) {
  if (x.dtype() == DType::Float64) {
    return mps_reduce_f64(x, dims, keepdim, RealReduceOp::Amax, 0.0);
  }
  return ops::amax(x, dims, keepdim);
}

Tensor mps_real_amin(const Tensor& x, const std::vector<int64_t>& dims,
                     bool keepdim) {
  if (x.dtype() == DType::Float64) {
    return mps_reduce_f64(x, dims, keepdim, RealReduceOp::Amin, 0.0);
  }
  return ops::amin(x, dims, keepdim);
}

Tensor reduce_singular_values(const Tensor& self,
                              const std::vector<int64_t>& dims, bool keepdim,
                              bool minimum, DType dtype) {
  const std::vector<int64_t> permutation =
      move_matrix_dims_to_end(dims[0], dims[1], self.dim());
  const std::vector<int64_t> inverse = inverse_permutation(permutation);
  Tensor values = ops::linalg_svdvals(ops::permute(self, permutation),
                                      std::optional<std::string>());
  Tensor result = minimum ? mps_real_amin(values, {values.dim() - 1}, keepdim)
                          : mps_real_amax(values, {values.dim() - 1}, keepdim);
  if (keepdim) result = ops::permute(ops::unsqueeze(result, -1), inverse);
  if (result.dtype() != dtype) result = result.to(dtype);
  return result;
}

Tensor linalg_vector_norm_helper(
    const Tensor& self, const Scalar& ord,
    const std::optional<std::vector<int64_t>>& dims, bool keepdim,
    const std::optional<DType>& dtype) {
  if (ord.isComplex()) {
    TP_THROW(TypeError, "linalg.vector_norm order must be real");
  }
  DType result_dtype = DType::Undefined;
  Tensor working = cast_norm_input(self, dtype, &result_dtype);
  if (is_metal_native_real_float(working.dtype())) {
    Tensor result =
        ops::linalg_vector_norm(working, ord, dims, keepdim, std::nullopt);
    if (result.dtype() != result_dtype) result = result.to(result_dtype);
    return result;
  }
  Tensor mag = mps_abs_real(working);
  if (is_metal_native_real_float(mag.dtype())) {
    Tensor result =
        ops::linalg_vector_norm(mag, ord, dims, keepdim, std::nullopt);
    if (result.dtype() != result_dtype) result = result.to(result_dtype);
    return result;
  }
  const std::vector<int64_t> norm_dims =
      (!dims.has_value() || dims->empty())
          ? all_dimensions(mag.dim())
          : normalize_norm_dims(*dims, mag.dim());
  Tensor result =
      mps_reduce_f64(mag, norm_dims, keepdim, RealReduceOp::VectorNorm,
                     ord.toDouble());
  if (result.dtype() != result_dtype) result = result.to(result_dtype);
  return result;
}

Tensor linalg_powsum_mps(const Tensor& self, const Scalar& ord,
                         const std::optional<std::vector<int64_t>>& dims,
                         bool keepdim, std::optional<DType> dtype) {
  if (ord.isComplex()) {
    TP_THROW(TypeError, "linalg power sum order must be real");
  }
  DType compute_dtype = dtype.value_or(
      isIntegralType(self.dtype(), true) ? DType::Float32 : self.dtype());
  Tensor working = self;
  if (working.dtype() != compute_dtype) working = working.to(compute_dtype);
  const DType result_dtype = toRealValueType(compute_dtype);
  Tensor mag = mps_abs_real(working);
  if (mag.dtype() == DType::Float64) {
    const std::vector<int64_t> norm_dims =
        (!dims.has_value() || dims->empty())
            ? all_dimensions(mag.dim())
            : normalize_norm_dims(*dims, mag.dim());
    return mps_reduce_f64(mag, norm_dims, keepdim, RealReduceOp::PowSum,
                          ord.toDouble());
  }
  Tensor powers = ops::pow(mag, ord);
  Tensor result;
  if (!dims.has_value() || dims->empty()) {
    if (keepdim) {
      result =
          ops::sum(powers, all_dimensions(working.dim()), true, result_dtype);
    } else {
      result = ops::sum(powers, result_dtype);
    }
  } else {
    const std::vector<int64_t> normalized =
        normalize_norm_dims(*dims, working.dim());
    result = ops::sum(powers, normalized, keepdim, result_dtype);
  }
  if (result.dtype() != result_dtype) result = result.to(result_dtype);
  return result;
}

Tensor linalg_matrix_norm_impl(const Tensor& self, const Scalar& ord,
                               const std::vector<int64_t>& dims, bool keepdim,
                               const std::optional<DType>& dtype) {
  if (ord.isComplex()) {
    TP_THROW(TypeError, "linalg.matrix_norm order must be real");
  }
  if (self.dim() < 2) {
    TP_THROW(RuntimeError,
             "linalg.matrix_norm expects a tensor with at least 2 dimensions");
  }
  if (dims.size() != 2) {
    TP_THROW(ValueError,
             "linalg.matrix_norm dimensions must contain two entries");
  }
  const std::vector<int64_t> normalized = normalize_norm_dims(dims, self.dim());
  if (normalized[0] == normalized[1]) {
    TP_THROW(ValueError, "linalg.matrix_norm dimensions must be different");
  }
  const double value = ord.toDouble();
  const double absolute = std::abs(value);
  if (absolute != 1.0 && absolute != 2.0 && !std::isinf(absolute)) {
    TP_THROW(ValueError, "linalg.matrix_norm order is not supported");
  }

  DType result_dtype = DType::Undefined;
  Tensor working = cast_norm_input(self, dtype, &result_dtype);
  if ((working.size(normalized[0]) == 0 || working.size(normalized[1]) == 0) &&
      value > 0.0) {
    return Tensor::zeros(
        matrix_norm_output_shape(working, normalized, keepdim), result_dtype,
        working.device());
  }
  if (absolute == 2.0) {
    return reduce_singular_values(working, normalized, keepdim, value < 0.0,
                                  result_dtype);
  }

  int64_t first = normalized[0];
  int64_t second = normalized[1];
  if (std::isinf(absolute)) std::swap(first, second);
  Tensor mag = mps_abs_real(working);
  Tensor values = mps_real_sum(mag, {first}, keepdim);
  if (!keepdim && second > first) --second;
  Tensor result = value > 0.0 ? mps_real_amax(values, {second}, keepdim)
                              : mps_real_amin(values, {second}, keepdim);
  if (result.dtype() != result_dtype) result = result.to(result_dtype);
  return result;
}

Tensor linalg_matrix_norm_string_impl(const Tensor& self,
                                      const std::string& ord,
                                      const std::vector<int64_t>& dims,
                                      bool keepdim,
                                      const std::optional<DType>& dtype) {
  if (ord != "fro" && ord != "nuc") {
    TP_THROW(ValueError, "linalg.matrix_norm order is not supported");
  }
  if (self.dim() < 2) {
    TP_THROW(RuntimeError,
             "linalg.matrix_norm expects a tensor with at least 2 dimensions");
  }
  if (dims.size() != 2) {
    TP_THROW(ValueError,
             "linalg.matrix_norm dimensions must contain two entries");
  }
  const std::vector<int64_t> normalized = normalize_norm_dims(dims, self.dim());
  if (normalized[0] == normalized[1]) {
    TP_THROW(ValueError, "linalg.matrix_norm dimensions must be different");
  }
  DType result_dtype = DType::Undefined;
  Tensor working = cast_norm_input(self, dtype, &result_dtype);
  if (working.size(normalized[0]) == 0 || working.size(normalized[1]) == 0) {
    return Tensor::zeros(
        matrix_norm_output_shape(working, normalized, keepdim), result_dtype,
        working.device());
  }
  if (ord == "fro") {
    return linalg_vector_norm_helper(
        working, Scalar(2), std::optional<std::vector<int64_t>>(normalized),
        keepdim, std::nullopt);
  }
  const std::vector<int64_t> permutation =
      move_matrix_dims_to_end(normalized[0], normalized[1], working.dim());
  const std::vector<int64_t> inverse = inverse_permutation(permutation);
  Tensor values = ops::linalg_svdvals(ops::permute(working, permutation),
                                      std::optional<std::string>());
  Tensor result = mps_real_sum(values, {values.dim() - 1}, keepdim);
  if (keepdim) result = ops::permute(ops::unsqueeze(result, -1), inverse);
  if (result.dtype() != result_dtype) result = result.to(result_dtype);
  return result;
}

Tensor linalg_norm_impl(const Tensor& self, const std::optional<Scalar>& ord,
                        const std::optional<std::vector<int64_t>>& dims,
                        bool keepdim, const std::optional<DType>& dtype) {
  if (dims.has_value() && dims->size() != 1 && dims->size() != 2) {
    TP_THROW(ValueError,
             "linalg.norm dimensions must contain one or two entries");
  }
  if (!dims.has_value() && ord.has_value() && self.dim() != 1 &&
      self.dim() != 2) {
    TP_THROW(ValueError,
             "linalg.norm requires a 1-D or 2-D input when order is set");
  }
  if (ord.has_value() &&
      ((dims.has_value() && dims->size() == 2) ||
       (!dims.has_value() && self.dim() == 2))) {
    const std::vector<int64_t> matrix_dims =
        dims.has_value() ? *dims : std::vector<int64_t>{0, 1};
    return linalg_matrix_norm_impl(self, *ord, matrix_dims, keepdim, dtype);
  }
  return linalg_vector_norm_helper(self, ord.value_or(Scalar(2)), dims, keepdim,
                                   dtype);
}

Tensor linalg_norm_string_impl(const Tensor& self, const std::string& ord,
                               const std::optional<std::vector<int64_t>>& dims,
                               bool keepdim,
                               const std::optional<DType>& dtype) {
  if (dims.has_value() && dims->size() != 1 && dims->size() != 2) {
    TP_THROW(ValueError,
             "linalg.norm dimensions must contain one or two entries");
  }
  if (!dims.has_value() && self.dim() != 1 && self.dim() != 2) {
    TP_THROW(ValueError,
             "linalg.norm requires a 1-D or 2-D input for string order");
  }
  const std::vector<int64_t> matrix_dims =
      dims.has_value() ? *dims : std::vector<int64_t>{0, 1};
  return linalg_matrix_norm_string_impl(self, ord, matrix_dims, keepdim, dtype);
}

Tensor linalg_matrix_norm_mps(const Tensor& self, const Scalar& ord,
                              const std::vector<int64_t>& dims, bool keepdim,
                              std::optional<DType> dtype) {
  return linalg_matrix_norm_impl(self, ord, dims, keepdim, dtype);
}

Tensor& linalg_matrix_norm_out_mps(const Tensor& self, const Scalar& ord,
                                   const std::vector<int64_t>& dims,
                                   bool keepdim, std::optional<DType> dtype,
                                   Tensor& out) {
  write_linalg_output("linalg.matrix_norm",
                      linalg_matrix_norm_impl(self, ord, dims, keepdim, dtype),
                      out);
  return out;
}

Tensor linalg_matrix_norm_str_mps(const Tensor& self, const std::string& ord,
                                  const std::vector<int64_t>& dims,
                                  bool keepdim, std::optional<DType> dtype) {
  return linalg_matrix_norm_string_impl(self, ord, dims, keepdim, dtype);
}

Tensor& linalg_matrix_norm_str_out_mps(const Tensor& self,
                                       const std::string& ord,
                                       const std::vector<int64_t>& dims,
                                       bool keepdim, std::optional<DType> dtype,
                                       Tensor& out) {
  write_linalg_output(
      "linalg.matrix_norm",
      linalg_matrix_norm_string_impl(self, ord, dims, keepdim, dtype), out);
  return out;
}

Tensor nuclear_norm_mps(const Tensor& self, bool keepdim) {
  return linalg_matrix_norm_string_impl(self, "nuc", {-2, -1}, keepdim,
                                        std::nullopt);
}

Tensor& nuclear_norm_out_mps(const Tensor& self, bool keepdim, Tensor& out) {
  write_linalg_output("nuclear_norm", nuclear_norm_mps(self, keepdim), out);
  return out;
}

Tensor nuclear_norm_dim_mps(const Tensor& self, const std::vector<int64_t>& dim,
                            bool keepdim) {
  return linalg_matrix_norm_string_impl(self, "nuc", dim, keepdim,
                                        std::nullopt);
}

Tensor& nuclear_norm_dim_out_mps(const Tensor& self,
                                 const std::vector<int64_t>& dim, bool keepdim,
                                 Tensor& out) {
  write_linalg_output("nuclear_norm", nuclear_norm_dim_mps(self, dim, keepdim),
                      out);
  return out;
}

Tensor linalg_norm_mps(const Tensor& self, const std::optional<Scalar>& ord,
                       const std::optional<std::vector<int64_t>>& dims,
                       bool keepdim, std::optional<DType> dtype) {
  return linalg_norm_impl(self, ord, dims, keepdim, dtype);
}

Tensor& linalg_norm_out_mps(const Tensor& self,
                            const std::optional<Scalar>& ord,
                            const std::optional<std::vector<int64_t>>& dims,
                            bool keepdim, std::optional<DType> dtype,
                            Tensor& out) {
  write_linalg_output("linalg.norm",
                      linalg_norm_impl(self, ord, dims, keepdim, dtype), out);
  return out;
}

Tensor linalg_norm_str_mps(const Tensor& self, const std::string& ord,
                           const std::optional<std::vector<int64_t>>& dims,
                           bool keepdim, std::optional<DType> dtype) {
  return linalg_norm_string_impl(self, ord, dims, keepdim, dtype);
}

Tensor& linalg_norm_str_out_mps(
    const Tensor& self, const std::string& ord,
    const std::optional<std::vector<int64_t>>& dims, bool keepdim,
    std::optional<DType> dtype, Tensor& out) {
  write_linalg_output("linalg.norm",
                      linalg_norm_string_impl(self, ord, dims, keepdim, dtype),
                      out);
  return out;
}

// ---------------------------------------------------------------------------
// linalg.pinv & linalg.matrix_rank (GPU-native Float32 with safe tol dtype
// promotion; unified-memory Float64/ComplexFloat/ComplexDouble)
// ---------------------------------------------------------------------------
void check_tolerance(const Tensor& input, const Tensor& tolerance,
                     const char* name) {
  if (tolerance.device() != input.device()) {
    TP_THROW(DeviceMismatchError, name,
             " tolerance must be on the input device");
  }
  if (isComplexType(tolerance.dtype())) {
    TP_THROW(TypeError, name, " tolerance must not be complex");
  }
}

double linalg_epsilon(DType dtype) {
  switch (toRealValueType(dtype)) {
    case DType::Float64:
      return std::numeric_limits<double>::epsilon();
    case DType::Float16:
      return 0.0009765625;
    case DType::BFloat16:
      return 0.0078125;
    default:
      return std::numeric_limits<float>::epsilon();
  }
}

// Always returns tolerances matching `toRealValueType(input.dtype())` so
// Float32 MPS paths stay 100% GPU-native even if Composite passed Float64.
std::pair<Tensor, Tensor> linalg_tolerances_mps(
    const Tensor& input, const std::optional<Tensor>& atol_opt,
    const std::optional<Tensor>& rtol_opt) {
  const DType tol_dt = toRealValueType(input.dtype());
  Tensor atol;
  if (atol_opt.has_value()) {
    check_tolerance(input, *atol_opt, "linalg tolerance");
    atol = atol_opt->dtype() == tol_dt ? *atol_opt : atol_opt->to(tol_dt);
  } else {
    atol = Tensor::zeros({}, tol_dt, input.device());
  }

  Tensor rtol;
  if (rtol_opt.has_value()) {
    check_tolerance(input, *rtol_opt, "linalg tolerance");
    rtol = rtol_opt->dtype() == tol_dt ? *rtol_opt : rtol_opt->to(tol_dt);
  } else {
    const double default_value =
        linalg_epsilon(input.dtype()) *
        static_cast<double>(std::max(input.size(-1), input.size(-2)));
    if (tol_dt == DType::Float64) {
      if (atol_opt.has_value()) {
        Tensor atol_c = atol.contiguous();
        rtol = Tensor::empty(shape_of(atol_c), DType::Float64, input.device());
        if (atol_c.numel() > 0) {
          synchronizeHostAccess();
          const double* ap = atol_c.data_ptr<double>();
          double* rp = rtol.data_ptr<double>();
          for (int64_t i = 0; i < atol_c.numel(); ++i) {
            rp[i] = (ap[i] > 0.0) ? 0.0 : default_value;
          }
        }
      } else {
        rtol = Tensor::full({}, Scalar(default_value), DType::Float64,
                            input.device());
      }
    } else {
      Tensor default_rtol =
          Tensor::full({}, Scalar(default_value), tol_dt, input.device());
      if (atol_opt.has_value()) {
        rtol = ops::where(ops::gt(atol, Scalar(0)),
                          Tensor::zeros({}, tol_dt, input.device()),
                          default_rtol);
      } else {
        rtol = default_rtol;
      }
    }
  }
  return {atol, rtol};
}

Tensor expand_tol_to_batch(const Tensor& tol,
                           const std::vector<int64_t>& batch) {
  if (batch.empty()) {
    return tol.reshape({1}).contiguous();
  }
  return tol.expand(batch).contiguous();
}

Tensor linalg_pinv_impl(const Tensor& input, const Tensor& atol_in,
                        const Tensor& rtol_in, bool hermitian) {
  check_matrix_decomposition_input(input, hermitian, "linalg.pinv");
  if (input.numel() == 0) {
    std::vector<int64_t> shape = shape_of(input);
    std::swap(shape[shape.size() - 2], shape[shape.size() - 1]);
    return Tensor::zeros(shape, input.dtype(), input.device());
  }

  const DType real_dt = toRealValueType(input.dtype());
  Tensor atol = atol_in.dtype() == real_dt ? atol_in : atol_in.to(real_dt);
  Tensor rtol = rtol_in.dtype() == real_dt ? rtol_in : rtol_in.to(real_dt);

  if (is_metal_native_real_float(input.dtype())) {
    if (hermitian) {
      auto decomp = ops::linalg_eigh(input, "L");
      Tensor values = std::get<0>(decomp);
      Tensor vectors = std::get<1>(decomp);
      Tensor magnitude = ops::abs(values);
      Tensor max_value = ops::amax(magnitude, {-1}, true);
      Tensor tolerance = ops::max(ops::unsqueeze(atol, -1),
                                  ops::mul(ops::unsqueeze(rtol, -1), max_value));
      Tensor keep = ops::gt(magnitude, tolerance);
      Tensor safe_values = ops::where(keep, values, ops::ones_like(values));
      Tensor inverse_values =
          ops::where(keep, ops::reciprocal(safe_values), ops::zeros_like(values));
      return ops::matmul(ops::mul(vectors, ops::unsqueeze(inverse_values, -2)),
                         ops::mH(vectors));
    }
    auto decomp = ops::linalg_svd(input, false, std::nullopt);
    Tensor u = std::get<0>(decomp);
    Tensor s = std::get<1>(decomp);
    Tensor vh = std::get<2>(decomp);
    Tensor max_value = ops::amax(s, {-1}, true);
    Tensor tolerance = ops::max(ops::unsqueeze(atol, -1),
                                ops::mul(ops::unsqueeze(rtol, -1), max_value));
    Tensor keep = ops::gt(s, tolerance);
    Tensor safe_values = ops::where(keep, s, ops::ones_like(s));
    Tensor inverse_values =
        ops::where(keep, ops::reciprocal(safe_values), ops::zeros_like(s));
    Tensor scaled_u_h =
        ops::mul(ops::unsqueeze(inverse_values, -1), ops::mH(u));
    return ops::matmul(ops::mH(vh), scaled_u_h);
  }

  // Float64 / ComplexFloat / ComplexDouble path on unified memory.
  const auto batch = batch_shape_of(input);
  const int64_t bs = linear_batch_size(batch);
  Tensor atol_b = expand_tol_to_batch(atol, batch);
  Tensor rtol_b = expand_tol_to_batch(rtol, batch);

  if (hermitian) {
    auto decomp = ops::linalg_eigh(input, "L");
    Tensor values = std::get<0>(decomp).contiguous();
    Tensor vectors = std::get<1>(decomp).contiguous();
    const int64_t n = input.size(-1);
    Tensor scaled = Tensor::empty(shape_of(vectors), input.dtype(),
                                  input.device());
    synchronizeHostAccess();
    run_linalg(input.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      using R = typename LinalgScalarTraits<T>::value_type;
      const R* vp = values.data_ptr<R>();
      const T* qp = vectors.data_ptr<T>();
      const R* ap = atol_b.data_ptr<R>();
      const R* rp = rtol_b.data_ptr<R>();
      T* sp = scaled.data_ptr<T>();
      const int64_t ms = n * n;
      mps_parallel_for(bs, [&](int64_t b) {
        R max_v = R(0);
        for (int64_t j = 0; j < n; ++j) {
          max_v = std::max(max_v, std::abs(vp[b * n + j]));
        }
        const R tol = std::max(ap[b], rp[b] * max_v);
        std::vector<R> inv(static_cast<size_t>(n), R(0));
        for (int64_t j = 0; j < n; ++j) {
          const R v = vp[b * n + j];
          inv[static_cast<size_t>(j)] =
              (std::abs(v) > tol) ? (R(1) / v) : R(0);
        }
        for (int64_t r = 0; r < n; ++r) {
          for (int64_t c = 0; c < n; ++c) {
            sp[b * ms + r * n + c] =
                qp[b * ms + r * n + c] * inv[static_cast<size_t>(c)];
          }
        }
      });
    });
    return mps_batched_matmul(scaled, mps_mH(vectors));
  }

  auto decomp = ops::linalg_svd(input, false, std::nullopt);
  Tensor u = std::get<0>(decomp).contiguous();
  Tensor s = std::get<1>(decomp).contiguous();
  Tensor vh = std::get<2>(decomp).contiguous();
  Tensor uh = mps_mH(u).contiguous();
  const int64_t k = s.size(-1);
  const int64_t m = input.size(-2);
  Tensor scaled_uh = Tensor::empty(shape_of(uh), input.dtype(), input.device());
  synchronizeHostAccess();
  run_linalg(input.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    using R = typename LinalgScalarTraits<T>::value_type;
    const R* sp = s.data_ptr<R>();
    const T* uhp = uh.data_ptr<T>();
    const R* ap = atol_b.data_ptr<R>();
    const R* rp = rtol_b.data_ptr<R>();
    T* outp = scaled_uh.data_ptr<T>();
    const int64_t ms = k * m;
    mps_parallel_for(bs, [&](int64_t b) {
      R max_s = R(0);
      for (int64_t j = 0; j < k; ++j) {
        max_s = std::max(max_s, sp[b * k + j]);
      }
      const R tol = std::max(ap[b], rp[b] * max_s);
      for (int64_t r = 0; r < k; ++r) {
        const R sv = sp[b * k + r];
        const R inv = (sv > tol) ? (R(1) / sv) : R(0);
        for (int64_t c = 0; c < m; ++c) {
          outp[b * ms + r * m + c] = uhp[b * ms + r * m + c] * inv;
        }
      }
    });
  });
  return mps_batched_matmul(mps_mH(vh), scaled_uh);
}

Tensor linalg_pinv_tensor_mps(const Tensor& input,
                              const std::optional<Tensor>& atol,
                              const std::optional<Tensor>& rtol,
                              bool hermitian) {
  auto tols = linalg_tolerances_mps(input, atol, rtol);
  return linalg_pinv_impl(input, tols.first, tols.second, hermitian);
}

Tensor& linalg_pinv_tensor_out_mps(const Tensor& input,
                                   const std::optional<Tensor>& atol,
                                   const std::optional<Tensor>& rtol,
                                   bool hermitian, Tensor& out) {
  auto tols = linalg_tolerances_mps(input, atol, rtol);
  write_linalg_output("linalg.pinv",
                      linalg_pinv_impl(input, tols.first, tols.second,
                                       hermitian),
                      out);
  return out;
}

Tensor& linalg_pinv_float_out_mps(const Tensor& input,
                                  std::optional<double> atol,
                                  std::optional<double> rtol, bool hermitian,
                                  Tensor& out) {
  const DType tol_dt = toRealValueType(input.dtype());
  std::optional<Tensor> atol_t;
  std::optional<Tensor> rtol_t;
  if (atol.has_value()) {
    atol_t = Tensor::full({}, Scalar(*atol), tol_dt, input.device());
  }
  if (rtol.has_value()) {
    rtol_t = Tensor::full({}, Scalar(*rtol), tol_dt, input.device());
  }
  return linalg_pinv_tensor_out_mps(input, atol_t, rtol_t, hermitian, out);
}

Tensor& linalg_pinv_rcond_out_mps(const Tensor& input, double rcond,
                                  bool hermitian, Tensor& out) {
  const DType tol_dt = toRealValueType(input.dtype());
  Tensor zero_t = Tensor::zeros({}, tol_dt, input.device());
  Tensor rtol_t = Tensor::full({}, Scalar(rcond), tol_dt, input.device());
  write_linalg_output("linalg.pinv",
                      linalg_pinv_impl(input, zero_t, rtol_t, hermitian), out);
  return out;
}

Tensor& linalg_pinv_rcond_tensor_out_mps(const Tensor& input,
                                         const Tensor& rcond, bool hermitian,
                                         Tensor& out) {
  check_tolerance(input, rcond, "linalg.pinv");
  const DType tol_dt = toRealValueType(input.dtype());
  Tensor zero_t = Tensor::zeros({}, tol_dt, input.device());
  write_linalg_output("linalg.pinv",
                      linalg_pinv_impl(input, zero_t, rcond, hermitian), out);
  return out;
}

Tensor linalg_matrix_rank_impl(const Tensor& input, const Tensor& atol_in,
                               const Tensor& rtol_in, bool hermitian) {
  check_matrix_decomposition_input(input, hermitian, "linalg.matrix_rank");
  const auto batch = batch_shape_of(input);
  if (input.numel() == 0) {
    return Tensor::zeros(batch, DType::Int64, input.device());
  }
  Tensor values = hermitian ? ops::linalg_eigvalsh(input, "L")
                            : ops::linalg_svdvals(input, std::nullopt);
  const DType real_dt = toRealValueType(input.dtype());
  Tensor atol = atol_in.dtype() == real_dt ? atol_in : atol_in.to(real_dt);
  Tensor rtol = rtol_in.dtype() == real_dt ? rtol_in : rtol_in.to(real_dt);

  if (is_metal_native_real_float(real_dt)) {
    if (hermitian) values = ops::abs(values);
    Tensor max_value = ops::amax(values, {-1}, true);
    Tensor tolerance = ops::max(ops::unsqueeze(atol, -1),
                                ops::mul(ops::unsqueeze(rtol, -1), max_value));
    Tensor selected = ops::gt(values, tolerance);
    return ops::sum(selected, {-1}, false, DType::Int64);
  }

  Tensor vals_c = values.contiguous();
  Tensor atol_b = expand_tol_to_batch(atol, batch);
  Tensor rtol_b = expand_tol_to_batch(rtol, batch);
  const int64_t bs = linear_batch_size(batch);
  const int64_t k = vals_c.size(-1);
  Tensor out = Tensor::empty(batch, DType::Int64, input.device());
  synchronizeHostAccess();
  const double* vp = vals_c.data_ptr<double>();
  const double* ap = atol_b.data_ptr<double>();
  const double* rp = rtol_b.data_ptr<double>();
  int64_t* op = out.data_ptr<int64_t>();
  mps_parallel_for(bs, [&](int64_t b) {
    double max_v = 0.0;
    for (int64_t j = 0; j < k; ++j) {
      const double v = hermitian ? std::abs(vp[b * k + j]) : vp[b * k + j];
      if (v > max_v) max_v = v;
    }
    const double tol = std::max(ap[b], rp[b] * max_v);
    int64_t cnt = 0;
    for (int64_t j = 0; j < k; ++j) {
      const double v = hermitian ? std::abs(vp[b * k + j]) : vp[b * k + j];
      if (v > tol) ++cnt;
    }
    op[b] = cnt;
  });
  return out;
}

Tensor linalg_matrix_rank_tensor_mps(const Tensor& input,
                                     const std::optional<Tensor>& atol,
                                     const std::optional<Tensor>& rtol,
                                     bool hermitian) {
  auto tols = linalg_tolerances_mps(input, atol, rtol);
  return linalg_matrix_rank_impl(input, tols.first, tols.second, hermitian);
}

Tensor& linalg_matrix_rank_tensor_out_mps(const Tensor& input,
                                          const std::optional<Tensor>& atol,
                                          const std::optional<Tensor>& rtol,
                                          bool hermitian, Tensor& out) {
  auto tols = linalg_tolerances_mps(input, atol, rtol);
  write_linalg_output(
      "linalg.matrix_rank",
      linalg_matrix_rank_impl(input, tols.first, tols.second, hermitian), out);
  return out;
}

Tensor linalg_matrix_rank_float_mps(const Tensor& input,
                                    std::optional<double> atol,
                                    std::optional<double> rtol,
                                    bool hermitian) {
  const DType tol_dt = toRealValueType(input.dtype());
  std::optional<Tensor> atol_t;
  std::optional<Tensor> rtol_t;
  if (atol.has_value()) {
    atol_t = Tensor::full({}, Scalar(*atol), tol_dt, input.device());
  }
  if (rtol.has_value()) {
    rtol_t = Tensor::full({}, Scalar(*rtol), tol_dt, input.device());
  }
  return linalg_matrix_rank_tensor_mps(input, atol_t, rtol_t, hermitian);
}

Tensor& linalg_matrix_rank_float_out_mps(const Tensor& input,
                                         std::optional<double> atol,
                                         std::optional<double> rtol,
                                         bool hermitian, Tensor& out) {
  write_linalg_output("linalg.matrix_rank",
                      linalg_matrix_rank_float_mps(input, atol, rtol,
                                                   hermitian),
                      out);
  return out;
}

Tensor linalg_matrix_rank_tol_mps(const Tensor& input, double tol,
                                  bool hermitian) {
  const DType tol_dt = toRealValueType(input.dtype());
  Tensor tol_t = Tensor::full({}, Scalar(tol), tol_dt, input.device());
  Tensor zero_t = Tensor::zeros({}, tol_dt, input.device());
  return linalg_matrix_rank_impl(input, tol_t, zero_t, hermitian);
}

Tensor& linalg_matrix_rank_tol_out_mps(const Tensor& input, double tol,
                                       bool hermitian, Tensor& out) {
  write_linalg_output("linalg.matrix_rank",
                      linalg_matrix_rank_tol_mps(input, tol, hermitian), out);
  return out;
}

Tensor linalg_matrix_rank_tol_tensor_mps(const Tensor& input, const Tensor& tol,
                                         bool hermitian) {
  check_tolerance(input, tol, "linalg.matrix_rank");
  const DType tol_dt = toRealValueType(input.dtype());
  Tensor zero_t = Tensor::zeros({}, tol_dt, input.device());
  return linalg_matrix_rank_impl(input, tol, zero_t, hermitian);
}

Tensor& linalg_matrix_rank_tol_tensor_out_mps(const Tensor& input,
                                              const Tensor& tol, bool hermitian,
                                              Tensor& out) {
  write_linalg_output("linalg.matrix_rank",
                      linalg_matrix_rank_tol_tensor_mps(input, tol, hermitian),
                      out);
  return out;
}

// ---------------------------------------------------------------------------
// linalg.cond
// ---------------------------------------------------------------------------
Tensor linalg_cond_inverse_mps(const Tensor& input) {
  auto inv_res = ops::linalg_inv_ex(input, false);
  Tensor inverse = std::get<0>(inv_res);
  Tensor info = std::get<1>(inv_res);
  if (is_metal_native_real_float(input.dtype())) {
    Tensor invalid =
        ops::gt(ops::unsqueeze(ops::unsqueeze(info, -1), -1), Scalar(0));
    Tensor infinity = Tensor::full(
        {}, Scalar(std::numeric_limits<double>::infinity()), input.dtype(),
        input.device());
    return ops::where(invalid, infinity, inverse);
  }
  Tensor inv_c = inverse.contiguous();
  Tensor info_c = info.contiguous();
  const int64_t bs = linear_batch_size(batch_shape_of(input));
  const int64_t ms = matrix_stride_of(input);
  if (bs > 0 && ms > 0) {
    synchronizeHostAccess();
    const int32_t* ip = info_c.data_ptr<int32_t>();
    run_linalg(input.dtype(), [&](auto tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      using R = typename LinalgScalarTraits<T>::value_type;
      T* ptr = inv_c.data_ptr<T>();
      const R inf = std::numeric_limits<R>::infinity();
      for (int64_t b = 0; b < bs; ++b) {
        if (ip[b] > 0) {
          for (int64_t k = 0; k < ms; ++k) ptr[b * ms + k] = T(inf);
        }
      }
    });
  }
  return inv_c;
}

Tensor mps_cond_mul_nan_to_inf(const Tensor& a, const Tensor& b) {
  if (is_metal_native_real_float(a.dtype())) {
    return ops::nan_to_num(
        ops::mul(a, b), Scalar(std::numeric_limits<double>::infinity()),
        std::optional<Scalar>(Scalar(std::numeric_limits<double>::infinity())),
        std::optional<Scalar>(Scalar(-std::numeric_limits<double>::infinity())));
  }
  Tensor ac = a.contiguous();
  Tensor bc = b.contiguous();
  Tensor out = Tensor::empty(shape_of(ac), DType::Float64, ac.device());
  if (ac.numel() > 0) {
    synchronizeHostAccess();
    const double* ap = ac.data_ptr<double>();
    const double* bp = bc.data_ptr<double>();
    double* op = out.data_ptr<double>();
    const double inf = std::numeric_limits<double>::infinity();
    for (int64_t i = 0; i < ac.numel(); ++i) {
      const double v = ap[i] * bp[i];
      op[i] = std::isnan(v) ? inf : v;
    }
  }
  return out;
}

Tensor linalg_cond_impl(const Tensor& self, const std::optional<Scalar>& ord) {
  check_matrix_decomposition_input(self, false, "linalg.cond");
  const Scalar order = ord.value_or(Scalar(2));
  if (order.isComplex()) {
    TP_THROW(TypeError, "linalg.cond order must be real");
  }
  const double value = order.toDouble();
  const double absolute = std::abs(value);
  if (absolute != 1.0 && absolute != 2.0 && !std::isinf(absolute)) {
    TP_THROW(ValueError, "linalg.cond order is not supported");
  }
  const DType result_dtype = toRealValueType(self.dtype());
  if (self.numel() == 0) {
    return Tensor::zeros(batch_shape_of(self), result_dtype, self.device());
  }
  if (absolute == 2.0) {
    Tensor sv = ops::linalg_svdvals(self, std::nullopt);
    if (is_metal_native_real_float(result_dtype)) {
      Tensor maximum = ops::narrow(sv, -1, 0, 1);
      Tensor minimum = ops::narrow(sv, -1, -1, 1);
      Tensor result =
          value < 0.0 ? ops::div(minimum, maximum) : ops::div(maximum, minimum);
      return ops::squeeze(result, -1);
    }
    Tensor svc = sv.contiguous();
    const auto batch = batch_shape_of(self);
    const int64_t bs = linear_batch_size(batch);
    const int64_t k = svc.size(-1);
    Tensor out = Tensor::empty(batch, DType::Float64, self.device());
    synchronizeHostAccess();
    const double* sp = svc.data_ptr<double>();
    double* op = out.data_ptr<double>();
    for (int64_t b = 0; b < bs; ++b) {
      const double smax = sp[b * k];
      const double smin = sp[b * k + (k - 1)];
      op[b] = value < 0.0 ? (smin / smax) : (smax / smin);
    }
    return out;
  }
  if (self.size(-2) != self.size(-1)) {
    TP_THROW(RuntimeError,
             "linalg.cond requires square matrices for this order");
  }
  Tensor inverse = linalg_cond_inverse_mps(self);
  Tensor self_norm =
      linalg_matrix_norm_impl(self, order, {-2, -1}, false, std::nullopt);
  Tensor inverse_norm =
      linalg_matrix_norm_impl(inverse, order, {-2, -1}, false, std::nullopt);
  return mps_cond_mul_nan_to_inf(self_norm, inverse_norm);
}

Tensor linalg_cond_string_impl(const Tensor& self, const std::string& ord) {
  check_matrix_decomposition_input(self, false, "linalg.cond");
  if (ord != "fro" && ord != "nuc") {
    TP_THROW(ValueError, "linalg.cond order is not supported");
  }
  if (self.size(-2) != self.size(-1)) {
    TP_THROW(RuntimeError,
             "linalg.cond requires square matrices for this order");
  }
  const DType result_dtype = toRealValueType(self.dtype());
  if (self.numel() == 0) {
    return Tensor::zeros(batch_shape_of(self), result_dtype, self.device());
  }
  if (ord == "nuc") {
    Tensor sv = ops::linalg_svdvals(self, std::nullopt);
    if (is_metal_native_real_float(result_dtype)) {
      Tensor first = ops::sum(sv, {-1}, false, result_dtype);
      Tensor second = ops::sum(ops::reciprocal(sv), {-1}, false, result_dtype);
      return ops::mul(first, second);
    }
    Tensor svc = sv.contiguous();
    const auto batch = batch_shape_of(self);
    const int64_t bs = linear_batch_size(batch);
    const int64_t k = svc.size(-1);
    Tensor out = Tensor::empty(batch, DType::Float64, self.device());
    synchronizeHostAccess();
    const double* sp = svc.data_ptr<double>();
    double* op = out.data_ptr<double>();
    for (int64_t b = 0; b < bs; ++b) {
      double s1 = 0.0;
      double s2 = 0.0;
      for (int64_t j = 0; j < k; ++j) {
        const double v = sp[b * k + j];
        s1 += v;
        s2 += 1.0 / v;
      }
      op[b] = s1 * s2;
    }
    return out;
  }
  Tensor inverse = linalg_cond_inverse_mps(self);
  Tensor self_norm =
      linalg_matrix_norm_string_impl(self, ord, {-2, -1}, false, std::nullopt);
  Tensor inverse_norm = linalg_matrix_norm_string_impl(
      inverse, ord, {-2, -1}, false, std::nullopt);
  return mps_cond_mul_nan_to_inf(self_norm, inverse_norm);
}

Tensor linalg_cond_mps(const Tensor& self, const std::optional<Scalar>& ord) {
  return linalg_cond_impl(self, ord);
}

Tensor& linalg_cond_out_mps(const Tensor& self,
                            const std::optional<Scalar>& ord, Tensor& out) {
  write_linalg_output("linalg.cond", linalg_cond_impl(self, ord), out);
  return out;
}

Tensor linalg_cond_str_mps(const Tensor& self, const std::string& ord) {
  return linalg_cond_string_impl(self, ord);
}

Tensor& linalg_cond_str_out_mps(const Tensor& self, const std::string& ord,
                                Tensor& out) {
  write_linalg_output("linalg.cond", linalg_cond_string_impl(self, ord), out);
  return out;
}

// ---------------------------------------------------------------------------
// matrix_power / linalg_matrix_power & vdot
// ---------------------------------------------------------------------------
Tensor matrix_power_mps(const Tensor& self, int64_t n) {
  if (self.dim() < 2 || self.size(-2) != self.size(-1)) {
    TP_THROW(RuntimeError, "matrix_power(): expected a square matrix");
  }
  if (n == 0) {
    return mps_batched_eye(shape_of(self), self.dtype(), self.device());
  }
  if (n == 1) return ops::clone(self, 0);
  if (n == std::numeric_limits<int64_t>::min()) {
    TP_THROW(RuntimeError, "matrix_power(): exponent is too small");
  }
  Tensor base = n < 0 ? ops::linalg_inv(self) : self;
  if (n == -1) return base;
  n = std::abs(n);
  if (n == 2) return mps_batched_matmul(base, base);
  if (n == 3) return mps_batched_matmul(mps_batched_matmul(base, base), base);

  Tensor z;
  Tensor result;
  while (n > 0) {
    const int64_t bit = n % 2;
    n /= 2;
    z = z.defined() ? mps_batched_matmul(z, z) : base;
    if (bit == 1) {
      result = result.defined() ? mps_batched_matmul(result, z) : z;
    }
  }
  return result;
}

Tensor& matrix_power_out_mps(const Tensor& self, int64_t n, Tensor& out) {
  write_linalg_output("matrix_power", matrix_power_mps(self, n), out);
  return out;
}

Tensor vdot_mps(const Tensor& self, const Tensor& other) {
  if (self.dim() != 1 || other.dim() != 1) {
    TP_THROW(RuntimeError, "vdot: expected 1D tensors");
  }
  if (self.numel() != other.numel()) {
    TP_THROW(RuntimeError, "vdot: sizes don't match");
  }
  if (self.device() != other.device()) {
    TP_THROW(DeviceMismatchError, "vdot: inputs must be on the same device");
  }
  if (self.dtype() != other.dtype()) {
    TP_THROW(TypeError, "vdot: expected same dtype");
  }
  if (is_metal_native_real_float(self.dtype()) ||
      isIntegralType(self.dtype(), true)) {
    return ops::dot(self, other);
  }
  Tensor a = self.contiguous();
  Tensor b = other.contiguous();
  Tensor out = Tensor::empty({}, self.dtype(), self.device());
  const int64_t n = a.numel();
  synchronizeHostAccess();
  run_linalg(self.dtype(), [&](auto tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const T* ap = n > 0 ? a.data_ptr<T>() : nullptr;
    const T* bp = n > 0 ? b.data_ptr<T>() : nullptr;
    T acc = T(0);
    for (int64_t i = 0; i < n; ++i) {
      acc += linalg_conj(ap[i]) * bp[i];
    }
    *out.data_ptr<T>() = acc;
  });
  return out;
}

Tensor& vdot_out_mps(const Tensor& self, const Tensor& other, Tensor& out) {
  write_linalg_output("vdot", vdot_mps(self, other), out);
  return out;
}

// ---------------------------------------------------------------------------
// Quantum State Simulation Kernels (Unified Memory + GCD dispatch_apply;
// GPU view_as_real fast path for _quantum_state_probs on ComplexFloat)
// ---------------------------------------------------------------------------
constexpr int64_t kQuantumWalkChunk = 1024;
constexpr int64_t kQuantumMaxChunks = 256;
constexpr int64_t kQuantumGrain = 4096;
constexpr size_t kQuantumMaxWires = 8;
constexpr int64_t kQuantumMaxHistogramWires = 64;

struct QuantumWireSet {
  std::vector<int64_t> shifts;
  uint64_t mask = 0;
  int64_t side = 0;
  int64_t dim = 0;
  bool identity = false;
};

struct QuantumPauliWord {
  uint64_t flip_mask = 0;
  uint64_t sign_mask = 0;
  int64_t n_y = 0;
};

int64_t quantum_checked_log2(int64_t value, const char* what) {
  if (value <= 0 || (value & (value - 1)) != 0) {
    TP_THROW(ValueError, std::string(what) + " must be a power of two, got " +
                             std::to_string(value));
  }
  int64_t bits = 0;
  while ((int64_t(1) << bits) < value) ++bits;
  return bits;
}

void quantum_check_complex(DType dtype, const char* what) {
  if (dtype != DType::ComplexFloat && dtype != DType::ComplexDouble) {
    TP_THROW(NotImplementedError,
             std::string(what) + " acts on complex tensors, got ",
             toString(dtype));
  }
}

DType quantum_result_dtype(DType state_dtype, DType mat_dtype) {
  if (state_dtype == DType::ComplexDouble || mat_dtype == DType::ComplexDouble) {
    return DType::ComplexDouble;
  }
  return DType::ComplexFloat;
}

DType quantum_real_dtype(DType state_dtype) {
  return state_dtype == DType::ComplexDouble ? DType::Float64 : DType::Float32;
}

QuantumWireSet quantum_resolve_wires(int64_t n_qubits,
                                     std::vector<int64_t> wires,
                                     bool ascending = true) {
  const size_t limit =
      ascending ? kQuantumMaxWires
                : static_cast<size_t>(
                      std::min<int64_t>(n_qubits, kQuantumMaxHistogramWires));
  if (wires.size() > limit) {
    TP_THROW(ValueError,
             std::string(ascending ? "a gate may span at most "
                                   : "a histogram may cover at most ") +
                 std::to_string(limit) + " wire(s), got " +
                 std::to_string(wires.size()));
  }
  if (ascending) std::sort(wires.begin(), wires.end());
  QuantumWireSet set;
  for (size_t i = 0; i < wires.size(); ++i) {
    if (wires[i] < 0 || wires[i] >= n_qubits) {
      TP_THROW(IndexError, "wire " + std::to_string(wires[i]) +
                               " is outside a register of " +
                               std::to_string(n_qubits) + " qubit(s)");
    }
    for (size_t j = 0; j < i; ++j) {
      if (wires[j] == wires[i]) {
        TP_THROW(ValueError,
                 "wire " + std::to_string(wires[i]) + " is named twice");
      }
    }
    const int64_t shift = n_qubits - 1 - wires[i];
    set.shifts.push_back(shift);
    set.mask |= uint64_t(1) << shift;
  }
  set.side = int64_t(1) << wires.size();
  set.dim = int64_t(1) << n_qubits;
  set.identity = wires.size() == static_cast<size_t>(n_qubits);
  for (size_t j = 0; set.identity && j < wires.size(); ++j) {
    set.identity =
        set.shifts[j] == static_cast<int64_t>(n_qubits) - 1 - static_cast<int64_t>(j);
  }
  return set;
}

template <typename scalar_t>
void quantum_apply_gate_impl(const scalar_t* state, const scalar_t* mat,
                             scalar_t* out, const QuantumWireSet& wires,
                             int64_t batch, int64_t mat_stride) {
  const int64_t dim = wires.dim;
  const int64_t side = wires.side;
  const size_t n_shifts = wires.shifts.size();
  const int64_t dim_bits = quantum_checked_log2(dim, "state");
  const int64_t index_mask = dim - 1;
  const int64_t* shifts = wires.shifts.data();
  const int64_t total = batch * dim;
  const int64_t n_blocks =
      std::max<int64_t>(1, (total + kQuantumGrain - 1) / kQuantumGrain);
  const int64_t block = (total + n_blocks - 1) / n_blocks;

  mps_parallel_for(n_blocks, [&](int64_t blk) {
    const int64_t first = blk * block;
    const int64_t last = std::min(first + block, total);
    for (int64_t flat = first; flat < last; ++flat) {
      const int64_t b = flat >> dim_bits;
      const int64_t index = flat & index_mask;
      int64_t row = 0;
      for (size_t j = 0; j < n_shifts; ++j) {
        row = (row << 1) | ((index >> shifts[j]) & 1);
      }
      const uint64_t rest = static_cast<uint64_t>(index) & ~wires.mask;
      const scalar_t* gate_row = mat + b * mat_stride + row * side;
      scalar_t accumulator(0.0, 0.0);
      for (int64_t column = 0; column < side; ++column) {
        uint64_t bits = 0;
        for (size_t j = 0; j < n_shifts; ++j) {
          if ((column >> (n_shifts - 1 - j)) & 1) {
            bits |= uint64_t(1) << shifts[j];
          }
        }
        const int64_t source = static_cast<int64_t>(rest | bits);
        accumulator += gate_row[column] * state[b * dim + source];
      }
      out[flat] = accumulator;
    }
  });
}

Tensor quantum_apply_gate_mps(const Tensor& state, const Tensor& mat,
                              const std::vector<int64_t>& wires) {
  if (state.dim() != 2) {
    TP_THROW(ValueError,
             "_quantum_apply_gate expects a state shaped [batch, 2**n], got " +
                 std::to_string(state.dim()) + " dimension(s)");
  }
  quantum_check_complex(state.dtype(), "_quantum_apply_gate");
  quantum_check_complex(mat.dtype(), "_quantum_apply_gate");
  const int64_t n_qubits =
      quantum_checked_log2(state.size(1), "_quantum_apply_gate state length");
  const int64_t side = int64_t(1) << wires.size();
  if (mat.dim() != 2 && mat.dim() != 3) {
    TP_THROW(ValueError,
             "_quantum_apply_gate expects a 2-D or batched 3-D gate matrix, "
             "got " +
                 std::to_string(mat.dim()) + " dimension(s)");
  }
  if (mat.size(-1) != side || mat.size(-2) != side) {
    TP_THROW(ValueError, "_quantum_apply_gate expects a " +
                             std::to_string(side) + "x" +
                             std::to_string(side) + " gate matrix for " +
                             std::to_string(wires.size()) + " wire(s)");
  }
  if (mat.dim() == 3 && mat.size(0) != state.size(0)) {
    TP_THROW(ValueError, "_quantum_apply_gate was given " +
                             std::to_string(mat.size(0)) +
                             " gate matrices for a batch of " +
                             std::to_string(state.size(0)));
  }
  if (state.numel() == 0) return state.clone();

  const QuantumWireSet resolved = quantum_resolve_wires(n_qubits, wires);
  const int64_t batch = state.size(0);
  const DType dtype = quantum_result_dtype(state.dtype(), mat.dtype());
  Tensor state_c =
      (state.dtype() == dtype ? state : state.to(dtype)).contiguous();
  Tensor mat_c = (mat.dtype() == dtype ? mat : mat.to(dtype)).contiguous();
  Tensor out = Tensor::empty(shape_of(state_c), dtype, state.device());
  const int64_t mat_stride =
      (mat_c.dim() == 2) ? 0 : (resolved.side * resolved.side);

  synchronizeHostAccess();
  if (dtype == DType::ComplexDouble) {
    quantum_apply_gate_impl<complex<double>>(
        state_c.data_ptr<complex<double>>(), mat_c.data_ptr<complex<double>>(),
        out.data_ptr<complex<double>>(), resolved, batch, mat_stride);
  } else {
    quantum_apply_gate_impl<complex<float>>(
        state_c.data_ptr<complex<float>>(), mat_c.data_ptr<complex<float>>(),
        out.data_ptr<complex<float>>(), resolved, batch, mat_stride);
  }
  return out;
}

Tensor quantum_state_probs_mps(const Tensor& state) {
  if (state.dim() != 2) {
    TP_THROW(ValueError,
             "_quantum_state_probs expects a state shaped [batch, 2**n], got " +
                 std::to_string(state.dim()) + " dimension(s)");
  }
  quantum_check_complex(state.dtype(), "_quantum_state_probs");
  quantum_checked_log2(state.size(1), "_quantum_state_probs state length");
  const DType dtype = quantum_real_dtype(state.dtype());
  if (state.numel() == 0) {
    return Tensor::empty(shape_of(state), dtype, state.device());
  }
  if (state.dtype() == DType::ComplexFloat) {
    Tensor parts = ops::view_as_real(state);
    return ops::sum(ops::mul(parts, parts), {-1}, false, DType::Float32);
  }
  Tensor state_c = state.contiguous();
  Tensor out = Tensor::empty(shape_of(state_c), DType::Float64, state.device());
  const int64_t n = state_c.numel();
  const int64_t n_blocks =
      std::max<int64_t>(1, (n + kQuantumGrain - 1) / kQuantumGrain);
  const int64_t block = (n + n_blocks - 1) / n_blocks;
  synchronizeHostAccess();
  const auto* sp = state_c.data_ptr<complex<double>>();
  auto* op = out.data_ptr<double>();
  mps_parallel_for(n_blocks, [&](int64_t blk) {
    const int64_t first = blk * block;
    const int64_t last = std::min(first + block, n);
    for (int64_t i = first; i < last; ++i) {
      op[i] = sp[i].real() * sp[i].real() + sp[i].imag() * sp[i].imag();
    }
  });
  return out;
}

template <typename scalar_t, typename real_t>
void quantum_marginal_probs_impl(const scalar_t* state, real_t* partial,
                                 int64_t batch, int64_t chunk,
                                 int64_t chunk_shift, int64_t n_chunks,
                                 const QuantumWireSet& wires) {
  const int64_t dim = wires.dim;
  const int64_t side = wires.side;
  std::vector<int64_t> free_shifts;
  const int64_t n_bits = quantum_checked_log2(dim, "state");
  for (int64_t shift = 0; shift < n_bits; ++shift) {
    if (((wires.mask >> shift) & 1) == 0) free_shifts.push_back(shift);
  }
  const int64_t combos = int64_t(1) << free_shifts.size();
  const int64_t batch_shift = static_cast<int64_t>(wires.shifts.size());
  const int64_t column_mask = side - 1;
  const int64_t* shifts = wires.shifts.data();
  const size_t n_shifts = wires.shifts.size();
  const bool identity = wires.identity;
  const int64_t total_items = batch * side * n_chunks;
  const int64_t n_blocks =
      std::max<int64_t>(1, (total_items + kQuantumGrain - 1) / kQuantumGrain);
  const int64_t block = (total_items + n_blocks - 1) / n_blocks;

  mps_parallel_for(n_blocks, [&](int64_t blk) {
    const int64_t first = blk * block;
    const int64_t last = std::min(first + block, total_items);
    for (int64_t flat = first; flat < last; ++flat) {
      const int64_t c = flat & (n_chunks - 1);
      const int64_t column_flat = flat >> chunk_shift;
      const int64_t b = column_flat >> batch_shift;
      const int64_t column = column_flat & column_mask;
      uint64_t base = 0;
      if (identity) {
        base = static_cast<uint64_t>(column);
      } else {
        for (size_t j = 0; j < n_shifts; ++j) {
          if ((column >> (n_shifts - 1 - j)) & 1) {
            base |= uint64_t(1) << shifts[j];
          }
        }
      }
      const scalar_t* row = state + b * dim;
      real_t total = 0;
      const int64_t begin = c * chunk;
      const int64_t end = std::min(begin + chunk, combos);
      uint64_t bits = 0;
      if (begin > 0) {
        const uint64_t gray = static_cast<uint64_t>(begin) ^
                              (static_cast<uint64_t>(begin) >> 1);
        for (size_t k = 0; k < free_shifts.size(); ++k) {
          if ((gray >> k) & 1) bits |= uint64_t(1) << free_shifts[k];
        }
      }
      for (int64_t combo = begin; combo < end; ++combo) {
        if (combo > begin) {
          int64_t which = 0;
          uint64_t probe = static_cast<uint64_t>(combo);
          while ((probe & 1) == 0) {
            probe >>= 1;
            ++which;
          }
          bits ^= uint64_t(1) << free_shifts[static_cast<size_t>(which)];
        }
        const scalar_t value = row[static_cast<int64_t>(base | bits)];
        total += value.real() * value.real() + value.imag() * value.imag();
      }
      partial[flat] = total;
    }
  });
}

Tensor quantum_marginal_probs_mps(const Tensor& state,
                                  const std::vector<int64_t>& wires) {
  if (state.dim() != 2) {
    TP_THROW(
        ValueError,
        "_quantum_marginal_probs expects a state shaped [batch, 2**n], got " +
            std::to_string(state.dim()) + " dimension(s)");
  }
  quantum_check_complex(state.dtype(), "_quantum_marginal_probs");
  const int64_t n_qubits = quantum_checked_log2(
      state.size(1), "_quantum_marginal_probs state length");
  const QuantumWireSet resolved =
      quantum_resolve_wires(n_qubits, wires, /*ascending=*/false);
  const int64_t batch = state.size(0);
  const DType dtype = quantum_real_dtype(state.dtype());
  Tensor out = Tensor::empty({batch, resolved.side}, dtype, state.device());
  if (state.numel() == 0) return out;

  const int64_t n_free = n_qubits - static_cast<int64_t>(wires.size());
  const int64_t combos = int64_t(1) << n_free;
  int64_t n_chunks = 1;
  while (n_chunks < kQuantumMaxChunks && n_chunks * kQuantumWalkChunk < combos) {
    n_chunks <<= 1;
  }
  const int64_t chunk_shift = quantum_checked_log2(n_chunks, "piece count");
  const int64_t chunk = (combos + n_chunks - 1) / n_chunks;
  Tensor state_c = state.contiguous();
  Tensor partial =
      (n_chunks == 1)
          ? out
          : Tensor::empty({batch * resolved.side * n_chunks}, dtype,
                          state.device());

  synchronizeHostAccess();
  if (state_c.dtype() == DType::ComplexDouble) {
    quantum_marginal_probs_impl<complex<double>, double>(
        state_c.data_ptr<complex<double>>(), partial.data_ptr<double>(), batch,
        chunk, chunk_shift, n_chunks, resolved);
  } else {
    quantum_marginal_probs_impl<complex<float>, float>(
        state_c.data_ptr<complex<float>>(), partial.data_ptr<float>(), batch,
        chunk, chunk_shift, n_chunks, resolved);
  }
  if (n_chunks == 1) return out;
  const double* wide =
      dtype == DType::Float64 ? partial.data_ptr<double>() : nullptr;
  const float* narrow =
      dtype == DType::Float32 ? partial.data_ptr<float>() : nullptr;
  for (int64_t entry = 0; entry < batch * resolved.side; ++entry) {
    double total = 0.0;
    for (int64_t c = 0; c < n_chunks; ++c) {
      total += wide ? wide[entry * n_chunks + c] : narrow[entry * n_chunks + c];
    }
    if (wide) out.data_ptr<double>()[entry] = total;
    else out.data_ptr<float>()[entry] = static_cast<float>(total);
  }
  return out;
}

template <typename scalar_t, typename real_t>
void quantum_pauli_expectation_impl(const scalar_t* state, real_t* partial,
                                    int64_t batch, int64_t dim, int64_t chunk,
                                    int64_t n_chunks,
                                    const QuantumPauliWord& word) {
  const int quarter = static_cast<int>(word.n_y % 4);
  const real_t turns[4] = {real_t(1), real_t(0), real_t(-1), real_t(0)};
  const real_t quarter_imag[4] = {real_t(0), real_t(-1), real_t(0), real_t(1)};
  const real_t fixed_re = turns[quarter];
  const real_t fixed_im = quarter_imag[quarter];
  const int64_t total_items = batch * n_chunks;

  mps_parallel_for(total_items, [&](int64_t flat) {
    const int64_t b = flat / n_chunks;
    const int64_t c = flat - b * n_chunks;
    const int64_t begin = c * chunk;
    const int64_t end = std::min(begin + chunk, dim);
    const scalar_t* row = state + b * dim;
    real_t acc_re = 0;
    real_t acc_im = 0;
    for (int64_t x = begin; x < end; ++x) {
      const scalar_t amplitude = row[x];
      const scalar_t turned =
          row[static_cast<int64_t>(static_cast<uint64_t>(x) ^ word.flip_mask)];
      const real_t re = amplitude.real() * turned.real() +
                        amplitude.imag() * turned.imag();
      const real_t im = amplitude.real() * turned.imag() -
                        amplitude.imag() * turned.real();
      const int64_t ones =
          std::popcount(static_cast<uint64_t>(x) & word.sign_mask);
      if (ones & 1) {
        acc_re -= re;
        acc_im -= im;
      } else {
        acc_re += re;
        acc_im += im;
      }
    }
    partial[flat] = acc_re * fixed_re - acc_im * fixed_im;
  });
}

Tensor quantum_pauli_expectation_mps(const Tensor& state, const Tensor& word) {
  if (state.dim() != 2) {
    TP_THROW(
        ValueError,
        "_quantum_pauli_expectation expects a state shaped [batch, 2**n], got " +
            std::to_string(state.dim()) + " dimension(s)");
  }
  quantum_check_complex(state.dtype(), "_quantum_pauli_expectation");
  const int64_t n_qubits = quantum_checked_log2(
      state.size(1), "_quantum_pauli_expectation state length");
  if (word.dim() != 1 || word.size(0) != n_qubits) {
    TP_THROW(ValueError,
             "_quantum_pauli_expectation expects a word of " +
                 std::to_string(n_qubits) + " code(s), got shape " +
                 std::to_string(word.dim() > 0 ? word.size(0) : 0) + " in " +
                 std::to_string(word.dim()) + " dimension(s)");
  }
  const bool narrow_word = word.dtype() == DType::Int32;
  if (!narrow_word && word.dtype() != DType::Int64) {
    TP_THROW(NotImplementedError,
             std::string("_quantum_pauli_expectation reads its word as int32 "
                         "or int64, got ") +
                 toString(word.dtype()));
  }

  Tensor state_c = state.contiguous();
  Tensor word_c = word.contiguous();
  synchronizeHostAccess();

  QuantumPauliWord resolved;
  const int32_t* narrow_codes =
      narrow_word ? word_c.data_ptr<int32_t>() : nullptr;
  const int64_t* wide_codes =
      narrow_word ? nullptr : word_c.data_ptr<int64_t>();
  for (int64_t w = 0; w < n_qubits; ++w) {
    const int64_t code = narrow_word ? narrow_codes[w] : wide_codes[w];
    if (code < 0 || code > 3) {
      TP_THROW(ValueError,
               "a Pauli code is 0 for I, 1 for X, 2 for Y, 3 for Z; got " +
                   std::to_string(code));
    }
    const uint64_t bit = uint64_t(1) << (n_qubits - 1 - w);
    if (code == 1 || code == 2) resolved.flip_mask |= bit;
    if (code == 2) {
      resolved.sign_mask |= bit;
      ++resolved.n_y;
    } else if (code == 3) {
      resolved.sign_mask |= bit;
    }
  }

  const int64_t batch = state_c.size(0);
  const int64_t dim = state_c.size(1);
  const DType dtype = quantum_real_dtype(state_c.dtype());
  Tensor out = Tensor::empty({batch}, dtype, state.device());
  if (state_c.numel() == 0) return out;

  const int64_t n_chunks =
      std::max<int64_t>(1, (dim + kQuantumGrain - 1) / kQuantumGrain);
  const int64_t chunk = (dim + n_chunks - 1) / n_chunks;
  Tensor partial = Tensor::empty({batch * n_chunks}, dtype, state.device());
  if (state_c.dtype() == DType::ComplexDouble) {
    quantum_pauli_expectation_impl<complex<double>, double>(
        state_c.data_ptr<complex<double>>(), partial.data_ptr<double>(), batch,
        dim, chunk, n_chunks, resolved);
  } else {
    quantum_pauli_expectation_impl<complex<float>, float>(
        state_c.data_ptr<complex<float>>(), partial.data_ptr<float>(), batch,
        dim, chunk, n_chunks, resolved);
  }

  const double* wide =
      dtype == DType::Float64 ? partial.data_ptr<double>() : nullptr;
  const float* narrow =
      dtype == DType::Float32 ? partial.data_ptr<float>() : nullptr;
  for (int64_t b = 0; b < batch; ++b) {
    double total = 0.0;
    for (int64_t c = 0; c < n_chunks; ++c) {
      total += wide ? wide[b * n_chunks + c] : narrow[b * n_chunks + c];
    }
    if (wide) out.data_ptr<double>()[b] = total;
    else out.data_ptr<float>()[b] = static_cast<float>(total);
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// MPS Dispatch Table Registration
// ---------------------------------------------------------------------------
TENSORPLAY_LIBRARY_IMPL(MPS, LinalgKernels) {
  // Core LAPACK factorizations & solvers
  m.impl("_linalg_check_errors", linalg_check_errors_mps);
  m.impl("linalg_cholesky_ex", linalg_cholesky_ex_mps);
  m.impl("cholesky", cholesky_mps);
  m.impl("cholesky_inverse", cholesky_inverse_mps);
  m.impl("cholesky_solve", cholesky_solve_mps);
  m.impl("_cholesky_solve_helper", cholesky_solve_mps);
  m.impl("linalg_inv_ex", linalg_inv_ex_mps);
  m.impl("_linalg_det", linalg_det_internal_mps);
  m.impl("_linalg_det.result", linalg_det_internal_out_mps);
  m.impl("_linalg_slogdet", linalg_slogdet_internal_mps);
  m.impl("_linalg_slogdet.sign", linalg_slogdet_internal_out_mps);
  m.impl("_linalg_solve_ex", linalg_solve_ex_internal_mps);
  m.impl("_linalg_solve_ex.result", linalg_solve_ex_internal_out_mps);
  m.impl("linalg_lu_factor_ex", linalg_lu_factor_ex_mps);
  m.impl("linalg_lu", linalg_lu_mps);
  m.impl("linalg_lu_solve", linalg_lu_solve_mps);
  m.impl("lu_unpack", lu_unpack_mps);
  m.impl("linalg_solve_triangular", linalg_solve_triangular_mps);
  m.impl("triangular_solve", triangular_solve_mps);
  m.impl("_linalg_eigh", linalg_eigh_internal_mps);
  m.impl("_linalg_eigh.eigenvalues", linalg_eigh_internal_out_mps);
  m.impl("linalg_eigh.eigvals", linalg_eigh_eigvals_out_mps);
  m.impl("linalg_eigvalsh.out", linalg_eigvalsh_out_mps);
  m.impl("linalg_eig", linalg_eig_mps);
  m.impl("linalg_eig.out", linalg_eig_out_mps);
  m.impl("_linalg_eigvals", linalg_eigvals_mps);
  m.impl("linalg_eigvals.out", linalg_eigvals_out_mps);
  m.impl("_linalg_svd", linalg_svd_internal_mps);
  m.impl("_linalg_svd.U", linalg_svd_internal_out_mps);
  m.impl("linalg_svd.U", linalg_svd_out_mps);
  m.impl("linalg_svdvals.out", linalg_svdvals_out_mps);
  m.impl("svd", svd_legacy_mps);
  m.impl("linalg_lstsq", linalg_lstsq_mps);
  m.impl("linalg_qr", linalg_qr_mps);
  m.impl("linalg_qr.out", linalg_qr_out_mps);
  m.impl("geqrf", geqrf_mps);
  m.impl("geqrf.a", geqrf_out_mps);
  m.impl("ormqr", ormqr_mps);
  m.impl("ormqr.out", ormqr_out_mps);
  m.impl("linalg_householder_product", linalg_householder_product_mps);
  m.impl("linalg_householder_product.out", linalg_householder_product_out_mps);
  m.impl("linalg_ldl_factor", linalg_ldl_factor_mps);
  m.impl("linalg_ldl_factor_ex", linalg_ldl_factor_ex_mps);
  m.impl("linalg_ldl_solve", linalg_ldl_solve_mps);

  // High-level Linear Algebra
  m.impl("linalg_polar", linalg_polar_mps);
  m.impl("linalg_polar.out", linalg_polar_out_mps);
  m.impl("linalg_matrix_sqrth", linalg_matrix_sqrth_mps);
  m.impl("linalg_diagonal", linalg_diagonal_mps);
  m.impl("vander", vander_mps);
  m.impl("linalg_vander", linalg_vander_mps);
  m.impl("linalg_multi_dot", linalg_multi_dot_mps);
  m.impl("linalg_multi_dot.out", linalg_multi_dot_out_mps);
  m.impl("linalg_tensorinv", linalg_tensorinv_mps);
  m.impl("linalg_tensorinv.out", linalg_tensorinv_out_mps);
  m.impl("linalg_tensorsolve", linalg_tensorsolve_mps);
  m.impl("linalg_tensorsolve.out", linalg_tensorsolve_out_mps);
  m.impl("linalg__powsum", linalg_powsum_mps);
  m.impl("linalg_matrix_norm", linalg_matrix_norm_mps);
  m.impl("linalg_matrix_norm.out", linalg_matrix_norm_out_mps);
  m.impl("linalg_matrix_norm.str_ord", linalg_matrix_norm_str_mps);
  m.impl("linalg_matrix_norm.str_ord_out", linalg_matrix_norm_str_out_mps);
  m.impl("nuclear_norm", nuclear_norm_mps);
  m.impl("nuclear_norm.out", nuclear_norm_out_mps);
  m.impl("nuclear_norm.dim", nuclear_norm_dim_mps);
  m.impl("nuclear_norm.dim_out", nuclear_norm_dim_out_mps);
  m.impl("linalg_norm", linalg_norm_mps);
  m.impl("linalg_norm.out", linalg_norm_out_mps);
  m.impl("linalg_norm.ord_str", linalg_norm_str_mps);
  m.impl("linalg_norm.ord_str_out", linalg_norm_str_out_mps);
  m.impl("linalg_pinv.atol_rtol_tensor", linalg_pinv_tensor_mps);
  m.impl("linalg_pinv.atol_rtol_tensor_out", linalg_pinv_tensor_out_mps);
  m.impl("linalg_pinv.atol_rtol_float_out", linalg_pinv_float_out_mps);
  m.impl("linalg_pinv.out", linalg_pinv_rcond_out_mps);
  m.impl("linalg_pinv.out_rcond_tensor", linalg_pinv_rcond_tensor_out_mps);
  m.impl("linalg_matrix_rank.atol_rtol_tensor", linalg_matrix_rank_tensor_mps);
  m.impl("linalg_matrix_rank.atol_rtol_tensor_out",
         linalg_matrix_rank_tensor_out_mps);
  m.impl("linalg_matrix_rank.atol_rtol_float", linalg_matrix_rank_float_mps);
  m.impl("linalg_matrix_rank.atol_rtol_float_out",
         linalg_matrix_rank_float_out_mps);
  m.impl("linalg_matrix_rank", linalg_matrix_rank_tol_mps);
  m.impl("linalg_matrix_rank.out", linalg_matrix_rank_tol_out_mps);
  m.impl("linalg_matrix_rank.tol_tensor", linalg_matrix_rank_tol_tensor_mps);
  m.impl("linalg_matrix_rank.out_tol_tensor",
         linalg_matrix_rank_tol_tensor_out_mps);
  m.impl("linalg_cond", linalg_cond_mps);
  m.impl("linalg_cond.out", linalg_cond_out_mps);
  m.impl("linalg_cond.p_str", linalg_cond_str_mps);
  m.impl("linalg_cond.p_str_out", linalg_cond_str_out_mps);
  m.impl("matrix_power", matrix_power_mps);
  m.impl("matrix_power.out", matrix_power_out_mps);
  m.impl("linalg_matrix_power", matrix_power_mps);
  m.impl("linalg_matrix_power.out", matrix_power_out_mps);
  m.impl("vdot", vdot_mps);
  m.impl("vdot.out", vdot_out_mps);

  // Quantum State Simulation
  m.impl("_quantum_apply_gate", quantum_apply_gate_mps);
  m.impl("_quantum_state_probs", quantum_state_probs_mps);
  m.impl("_quantum_marginal_probs", quantum_marginal_probs_mps);
  m.impl("_quantum_pauli_expectation", quantum_pauli_expectation_mps);
}

}  // namespace mps
}  // namespace tensorplay
