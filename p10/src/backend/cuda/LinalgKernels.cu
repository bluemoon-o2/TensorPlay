// CUDA linear algebra kernels using column-major batched buffers and device
// error-code tensors.

#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Exception.h"
#include "DTypeNames.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <cublas_v2.h>
#include <cuComplex.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>
#include "CudaDispatchHelpers.cuh"

#define CUDA_CHECK(condition)                                                 \
  do {                                                                        \
    cudaError_t error = (condition);                                          \
    if (error != cudaSuccess) {                                               \
      TP_THROW(RuntimeError,                                                  \
               std::string("CUDA Error: ") + cudaGetErrorString(error));      \
    }                                                                         \
  } while (0)

namespace tensorplay {
namespace cuda {

namespace ops = tensorplay::tpx::ops;

namespace {

#define CUSOLVER_CHECK(condition)                                              \
    do {                                                                       \
        const cusolverStatus_t _tp_cs = (condition);                           \
        if (_tp_cs != CUSOLVER_STATUS_SUCCESS) {                               \
            TP_THROW(RuntimeError, "cuSOLVER error ",                          \
                     std::to_string(static_cast<int>(_tp_cs)));                \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(condition)                                                \
    do {                                                                       \
        const cublasStatus_t _tp_cb = (condition);                             \
        if (_tp_cb != CUBLAS_STATUS_SUCCESS) {                                 \
            TP_THROW(RuntimeError, "cuBLAS error ",                            \
                     std::to_string(static_cast<int>(_tp_cb)));                \
        }                                                                      \
    } while (0)

constexpr cublasFillMode_t fill_mode(char uplo) {
    return uplo == 'U' ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
}

// ------------------------------------------------------------- helpers -----

inline DType real_dtype_of(DType dt) {
    if (dt == DType::ComplexFloat) return DType::Float32;
    if (dt == DType::ComplexDouble) return DType::Float64;
    return dt;
}

template <typename T>
inline T* ptr_as(const Tensor& t) {
    return reinterpret_cast<T*>(t.data_ptr());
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
                     "linalg: unsupported dtype ", scalarTypeName(dt),
                     " on CUDA (only float32/float64 are implemented)");
    }
}

template <class Kernel>
decltype(auto) run_real_or_complex(DType dt, Kernel&& k) {
    switch (dt) {
        case DType::Float32:
            return k(static_cast<float*>(nullptr));
        case DType::Float64:
            return k(static_cast<double*>(nullptr));
        case DType::ComplexFloat:
            return k(static_cast<cuComplex*>(nullptr));
        case DType::ComplexDouble:
            return k(static_cast<cuDoubleComplex*>(nullptr));
        default:
            TP_THROW(NotImplementedError,
                     "linalg: unsupported dtype ", scalarTypeName(dt),
                     " on CUDA");
    }
}

template <typename T>
struct LinalgMath;

template <>
struct LinalgMath<float> {
    using real_t = float;
    static constexpr bool is_complex = false;
    __host__ __device__ static inline float zero() { return 0.0f; }
    __host__ __device__ static inline float one() { return 1.0f; }
    __host__ __device__ static inline float mul(float a, float b) { return a * b; }
    __host__ __device__ static inline float neg(float a) { return -a; }
    __device__ static inline float abs_val(float a) { return fabsf(a); }
    __device__ static inline float abs2(float a) { return a * a; }
    __device__ static inline float log_val(float a) { return logf(a); }
    __device__ static inline float shfl_down(unsigned long long mask, float v, int offset) {
        return __shfl_down_sync(mask, v, offset, TP_WARP_SIZE);
    }
};

template <>
struct LinalgMath<double> {
    using real_t = double;
    static constexpr bool is_complex = false;
    __host__ __device__ static inline double zero() { return 0.0; }
    __host__ __device__ static inline double one() { return 1.0; }
    __host__ __device__ static inline double mul(double a, double b) { return a * b; }
    __host__ __device__ static inline double neg(double a) { return -a; }
    __device__ static inline double abs_val(double a) { return ::fabs(a); }
    __device__ static inline double abs2(double a) { return a * a; }
    __device__ static inline double log_val(double a) { return ::log(a); }
    __device__ static inline double shfl_down(unsigned long long mask, double v, int offset) {
        return __shfl_down_sync(mask, v, offset, TP_WARP_SIZE);
    }
};

template <>
struct LinalgMath<cuComplex> {
    using real_t = float;
    static constexpr bool is_complex = true;
    __host__ __device__ static inline cuComplex zero() { return make_cuFloatComplex(0.0f, 0.0f); }
    __host__ __device__ static inline cuComplex one() { return make_cuFloatComplex(1.0f, 0.0f); }
    __host__ __device__ static inline cuComplex mul(cuComplex a, cuComplex b) {
        return make_cuFloatComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }
    __host__ __device__ static inline cuComplex neg(cuComplex a) { return make_cuFloatComplex(-a.x, -a.y); }
    __device__ static inline float abs_val(cuComplex a) { return hypotf(a.x, a.y); }
    __device__ static inline float abs2(cuComplex a) { return a.x * a.x + a.y * a.y; }
    __device__ static inline float log_val(float a) { return logf(a); }
    __device__ static inline cuComplex unit(cuComplex a, float mag) {
        return make_cuFloatComplex(a.x / mag, a.y / mag);
    }
    __device__ static inline cuComplex shfl_down(unsigned long long mask, cuComplex v, int offset) {
        return make_cuFloatComplex(
            __shfl_down_sync(mask, v.x, offset, TP_WARP_SIZE),
            __shfl_down_sync(mask, v.y, offset, TP_WARP_SIZE));
    }
};

template <>
struct LinalgMath<cuDoubleComplex> {
    using real_t = double;
    static constexpr bool is_complex = true;
    __host__ __device__ static inline cuDoubleComplex zero() { return make_cuDoubleComplex(0.0, 0.0); }
    __host__ __device__ static inline cuDoubleComplex one() { return make_cuDoubleComplex(1.0, 0.0); }
    __host__ __device__ static inline cuDoubleComplex mul(cuDoubleComplex a, cuDoubleComplex b) {
        return make_cuDoubleComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
    }
    __host__ __device__ static inline cuDoubleComplex neg(cuDoubleComplex a) { return make_cuDoubleComplex(-a.x, -a.y); }
    __device__ static inline double abs_val(cuDoubleComplex a) { return ::hypot(a.x, a.y); }
    __device__ static inline double abs2(cuDoubleComplex a) { return a.x * a.x + a.y * a.y; }
    __device__ static inline double log_val(double a) { return ::log(a); }
    __device__ static inline cuDoubleComplex unit(cuDoubleComplex a, double mag) {
        return make_cuDoubleComplex(a.x / mag, a.y / mag);
    }
    __device__ static inline cuDoubleComplex shfl_down(unsigned long long mask, cuDoubleComplex v, int offset) {
        return make_cuDoubleComplex(
            __shfl_down_sync(mask, v.x, offset, TP_WARP_SIZE),
            __shfl_down_sync(mask, v.y, offset, TP_WARP_SIZE));
    }
};

// Non-Hermitian eig/eigvals have no cuSOLVER driver and stage through CPU
// LAPACK for complex tensors; every other linear algebra op runs natively on
// device cuSOLVER/cuBLAS for both real and complex dtypes.
inline bool complex_linalg(DType dt) {
    return isComplexType(dt);
}

Tensor stage_on_cpu(const Tensor& t) {
    if (!t.defined() || t.device().is_cpu()) return t;
    return t.to(Device(DeviceType::CPU));
}

Tensor back_to_device(const Tensor& t, Device dev) {
    if (!t.defined() || t.device() == dev) return t;
    return t.to(dev);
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

void check_is_matrix(const Tensor& A, const char* fn, const char* arg = "A") {
    if (A.dim() < 2) {
        TP_THROW(RuntimeError, fn, ": The input tensor ", arg,
                 " must have at least 2 dimensions.");
    }
}

void square_check_inputs(const Tensor& A, const char* fn, const char* arg = "A") {
    check_is_matrix(A, fn, arg);
    if (A.size(-1) != A.size(-2)) {
        TP_THROW(RuntimeError, fn, ": ", arg,
                 " must be batches of square matrices, but they are ",
                 A.size(-2), " by ", A.size(-1), " matrices");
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

Tensor clone_batched_column_major(const Tensor& src) {
    // The clone must physically transpose into a contiguous buffer of the
    // transposed shape: clone() with Preserve would keep the transposed view's
    // strides (non-overlapping-and-dense), leaving the data row-major.
    auto result = src.transpose(-2, -1).clone(static_cast<int64_t>(MemoryFormat::Contiguous));
    return result.transpose(-2, -1);
}

Tensor empty_column_major(std::vector<int64_t> shape, DType dt, Device dev) {
    std::swap(shape[shape.size() - 2], shape[shape.size() - 1]);
    return Tensor::empty(shape, dt, dev).transpose(-2, -1);
}

std::vector<int64_t> cat_batch(const std::vector<int64_t>& batch,
                               std::vector<int64_t> tail) {
    std::vector<int64_t> out = batch;
    for (int64_t v : tail) out.push_back(v);
    return out;
}

int64_t linear_batch_size(const std::vector<int64_t>& batch) {
    return static_cast<int64_t>(std::accumulate(
        batch.begin(), batch.end(), int64_t{1}, std::multiplies<int64_t>()));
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
                     ") must match the size of tensor b (", db, ")");
        }
        out[i] = std::max(da, db);
    }
    return out;
}

Tensor expand_to_batch(const Tensor& t, const std::vector<int64_t>& batch) {
    return t.expand(cat_batch(batch, {t.size(-2), t.size(-1)}));
}

int64_t first_nonzero_info(const Tensor& infos_host) {
    const auto* ptr = infos_host.data_ptr<int32_t>();
    for (int64_t i = 0; i < infos_host.numel(); ++i)
        if (ptr[i] != 0) return i;
    return -1;
}

void check_infos(const Tensor& infos_dev, std::string_view api_name, bool is_matrix) {
    Tensor infos = infos_dev.to(Device(DeviceType::CPU), DType::Int32).contiguous();
    const int64_t first = first_nonzero_info(infos);
    if (first < 0) return;
    const auto* ptr = infos.data_ptr<int32_t>();
    const int64_t info = ptr[first];
    const std::string b =
        is_matrix ? "" : ": (Batch element " + std::to_string(first) + ")";
    if (info < 0) {
        TP_THROW(RuntimeError, api_name, b, ": Argument ", -info,
                 " has illegal value.");
    }
    if (api_name.find("inv") != std::string_view::npos) {
        TP_THROW(RuntimeError, api_name, b,
                 ": The diagonal element ", info, " is zero, the inversion could not be completed because the input matrix is singular.");
    } else if (api_name.find("lu_factor") != std::string_view::npos) {
        TP_THROW(RuntimeError, api_name, b,
                 ": U[", info, ",", info, "] is zero and using it on lu_solve would result in a division by zero. "
                 "If you still want to perform the factorization, consider calling linalg.lu(A, pivot) or "
                 "linalg.lu_factor_ex(A, pivot)");
    } else if (api_name.find("cholesky") != std::string_view::npos) {
        TP_THROW(RuntimeError, api_name, b,
                 ": The factorization could not be completed because the input is not positive-definite (the leading minor of order ", info, " is not positive-definite).");
    } else if (api_name.find("svd") != std::string_view::npos) {
        TP_THROW(RuntimeError, api_name, b,
                 ": The algorithm failed to converge because the input matrix is ill-conditioned or has too many repeated singular values (error code: ", info, ").");
    } else if (api_name.find("eig") != std::string_view::npos ||
               api_name.find("syevd") != std::string_view::npos) {
        TP_THROW(RuntimeError, api_name, b,
                 ": The algorithm failed to converge because the input matrix is ill-conditioned or has too many repeated eigenvalues (error code: ", info, ").");
    } else {
        TP_THROW(RuntimeError, api_name, b,
                 ": The solver failed because the input matrix is singular.");
    }
}

void linalg_check_errors_kernel(const Tensor& infos, const std::string& api_name,
                                bool is_matrix) {
    check_infos(infos, api_name, is_matrix);
}

// ------------------------------------------------- cusolver entry traits ---

template <typename scalar_t>
struct CusolverTraits;

template <>
struct CusolverTraits<float> {
    static constexpr bool is_float = true;
    static constexpr bool is_complex = false;
    using T = float;
    using real_t = float;
    static cublasStatus_t getrf_batched(cublasHandle_t h, int n, float* const* a,
                                        int lda, int* ipiv, int* info, int batch) {
        return cublasSgetrfBatched(h, n, a, lda, ipiv, info, batch);
    }
    static cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t side,
                               cublasFillMode_t uplo, cublasOperation_t trans,
                               cublasDiagType_t diag, int m, int n,
                               const float* alpha, const float* a, int lda,
                               float* b, int ldb) {
        return cublasStrsm(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
    }
    static cublasStatus_t trsm_batched(cublasHandle_t h, cublasSideMode_t side,
                                       cublasFillMode_t uplo, cublasOperation_t trans,
                                       cublasDiagType_t diag, int m, int n,
                                       const float* alpha, const float* const* a, int lda,
                                       float* const* b, int ldb, int batch) {
        return cublasStrsmBatched(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb, batch);
    }
    static cusolverStatus_t potrf_bufferSize(cusolverDnHandle_t h, char uplo, int n,
                                             float* a, int lda, int* lw) {
        return cusolverDnSpotrf_bufferSize(h, fill_mode(uplo), n, a, lda, lw);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, char uplo, int n, float* a,
                                  int lda, float* work, int lwork, int* info) {
        return cusolverDnSpotrf(h, fill_mode(uplo), n, a, lda, work, lwork, info);
    }
    static cusolverStatus_t potrf_batched(cusolverDnHandle_t h, char uplo, int n,
                                          float** a, int lda, int* info,
                                          int batch) {
        return cusolverDnSpotrfBatched(h, fill_mode(uplo), n, a, lda, info, batch);
    }
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                  int n, int nrhs, const float* a, int lda,
                                  float* b, int ldb, int* info) {
        return cusolverDnSpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info);
    }
    static cusolverStatus_t getrf_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             float* a, int lda, int* lw) {
        return cusolverDnSgetrf_bufferSize(h, m, n, a, lda, lw);
    }
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, float* a,
                                  int lda, int* ipiv, float* work, int lwork,
                                  int* info) {
        return cusolverDnSgetrf(h, m, n, a, lda, work, ipiv, info); (void)lwork;
    }
    static cusolverStatus_t geqrf_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             float* a, int lda, int* lw) {
        return cusolverDnSgeqrf_bufferSize(h, m, n, a, lda, lw);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, float* a,
                                  int lda, float* tau, float* work, int lwork,
                                  int* info) {
        return cusolverDnSgeqrf(h, m, n, a, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t orgqr_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             int k, const float* a, int lda,
                                             const float* tau, int* lw) {
        return cusolverDnSorgqr_bufferSize(h, m, n, k, a, lda, tau, lw);
    }
    static cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, int n, int k,
                                  float* a, int lda, const float* tau, float* work,
                                  int lwork, int* info) {
        return cusolverDnSorgqr(h, m, n, k, a, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t ormqr_bufferSize(cusolverDnHandle_t h,
                                             cublasSideMode_t side,
                                             cublasOperation_t trans, int m,
                                             int n, int k, const float* a,
                                             int lda, const float* tau,
                                             const float* c, int ldc, int* lw) {
        return cusolverDnSormqr_bufferSize(h, side, trans, m, n, k, a, lda, tau,
                                           c, ldc, lw);
    }
    static cusolverStatus_t ormqr(cusolverDnHandle_t h, cublasSideMode_t side,
                                  cublasOperation_t trans, int m, int n, int k,
                                  const float* a, int lda, const float* tau,
                                  float* c, int ldc, float* work, int lwork,
                                  int* info) {
        return cusolverDnSormqr(h, side, trans, m, n, k, a, lda, tau, c, ldc,
                                work, lwork, info);
    }
    static cusolverStatus_t syevd_bufferSize(cusolverDnHandle_t h,
                                             cusolverEigMode_t jobz, char uplo,
                                             int n, const float* a, int lda,
                                             const float* w, int* lw) {
        return cusolverDnSsyevd_bufferSize(h, jobz, fill_mode(uplo), n, a, lda, w, lw);
    }
    static cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                  char uplo, int n, float* a, int lda, float* w,
                                  float* work, int lwork, int* info) {
        return cusolverDnSsyevd(h, jobz, fill_mode(uplo), n, a, lda, w, work,
                                lwork, info);
    }
    static cusolverStatus_t syevj_bufferSize(
            cusolverDnHandle_t h, cusolverEigMode_t jobz,
            cublasFillMode_t uplo, int n, const float* a, int lda,
            const float* w, int* lwork, syevjInfo_t params, int batch) {
        return cusolverDnSsyevjBatched_bufferSize(
                h, jobz, uplo, n, a, lda, w, lwork, params, batch);
    }
    static cusolverStatus_t syevj(
            cusolverDnHandle_t h, cusolverEigMode_t jobz,
            cublasFillMode_t uplo, int n, float* a, int lda, float* w,
            float* work, int lwork, int* info, syevjInfo_t params,
            int batch) {
        return cusolverDnSsyevjBatched(
                h, jobz, uplo, n, a, lda, w, work, lwork, info, params, batch);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char jobu,
                                  signed char jobvt, int m, int n, float* a,
                                  int lda, float* s, float* u, int ldu, float* vt,
                                  int ldvt, float* work, int lwork, float* rwork,
                                  int* info) {
        return cusolverDnSgesvd(h, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt,
                                work, lwork, rwork, info);
    }
};

template <>
struct CusolverTraits<double> {
    static constexpr bool is_float = false;
    static constexpr bool is_complex = false;
    using T = double;
    using real_t = double;
    static cublasStatus_t getrf_batched(cublasHandle_t h, int n, double* const* a,
                                        int lda, int* ipiv, int* info, int batch) {
        return cublasDgetrfBatched(h, n, a, lda, ipiv, info, batch);
    }
    static cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t side,
                               cublasFillMode_t uplo, cublasOperation_t trans,
                               cublasDiagType_t diag, int m, int n,
                               const double* alpha, const double* a, int lda,
                               double* b, int ldb) {
        return cublasDtrsm(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
    }
    static cublasStatus_t trsm_batched(cublasHandle_t h, cublasSideMode_t side,
                                       cublasFillMode_t uplo, cublasOperation_t trans,
                                       cublasDiagType_t diag, int m, int n,
                                       const double* alpha, const double* const* a, int lda,
                                       double* const* b, int ldb, int batch) {
        return cublasDtrsmBatched(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb, batch);
    }
    static cusolverStatus_t potrf_bufferSize(cusolverDnHandle_t h, char uplo, int n,
                                             double* a, int lda, int* lw) {
        return cusolverDnDpotrf_bufferSize(h, fill_mode(uplo), n, a, lda, lw);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, char uplo, int n, double* a,
                                  int lda, double* work, int lwork, int* info) {
        return cusolverDnDpotrf(h, fill_mode(uplo), n, a, lda, work, lwork, info);
    }
    static cusolverStatus_t potrf_batched(cusolverDnHandle_t h, char uplo, int n,
                                          double** a, int lda, int* info,
                                          int batch) {
        return cusolverDnDpotrfBatched(h, fill_mode(uplo), n, a, lda, info, batch);
    }
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                  int n, int nrhs, const double* a, int lda,
                                  double* b, int ldb, int* info) {
        return cusolverDnDpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info);
    }
    static cusolverStatus_t getrf_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             double* a, int lda, int* lw) {
        return cusolverDnDgetrf_bufferSize(h, m, n, a, lda, lw);
    }
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, double* a,
                                  int lda, int* ipiv, double* work, int lwork,
                                  int* info) {
        return cusolverDnDgetrf(h, m, n, a, lda, work, ipiv, info); (void)lwork;
    }
    static cusolverStatus_t geqrf_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             double* a, int lda, int* lw) {
        return cusolverDnDgeqrf_bufferSize(h, m, n, a, lda, lw);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, double* a,
                                  int lda, double* tau, double* work, int lwork,
                                  int* info) {
        return cusolverDnDgeqrf(h, m, n, a, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t orgqr_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             int k, const double* a, int lda,
                                             const double* tau, int* lw) {
        return cusolverDnDorgqr_bufferSize(h, m, n, k, a, lda, tau, lw);
    }
    static cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, int n, int k,
                                  double* a, int lda, const double* tau,
                                  double* work, int lwork, int* info) {
        return cusolverDnDorgqr(h, m, n, k, a, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t ormqr_bufferSize(cusolverDnHandle_t h,
                                             cublasSideMode_t side,
                                             cublasOperation_t trans, int m,
                                             int n, int k, const double* a,
                                             int lda, const double* tau,
                                             const double* c, int ldc,
                                             int* lw) {
        return cusolverDnDormqr_bufferSize(h, side, trans, m, n, k, a, lda, tau,
                                           c, ldc, lw);
    }
    static cusolverStatus_t ormqr(cusolverDnHandle_t h, cublasSideMode_t side,
                                  cublasOperation_t trans, int m, int n, int k,
                                  const double* a, int lda, const double* tau,
                                  double* c, int ldc, double* work, int lwork,
                                  int* info) {
        return cusolverDnDormqr(h, side, trans, m, n, k, a, lda, tau, c, ldc,
                                work, lwork, info);
    }
    static cusolverStatus_t syevd_bufferSize(cusolverDnHandle_t h,
                                             cusolverEigMode_t jobz, char uplo,
                                             int n, const double* a, int lda,
                                             const double* w, int* lw) {
        return cusolverDnDsyevd_bufferSize(h, jobz, fill_mode(uplo), n, a, lda, w, lw);
    }
    static cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                  char uplo, int n, double* a, int lda, double* w,
                                  double* work, int lwork, int* info) {
        return cusolverDnDsyevd(h, jobz, fill_mode(uplo), n, a, lda, w, work,
                                lwork, info);
    }
    static cusolverStatus_t syevj_bufferSize(
            cusolverDnHandle_t h, cusolverEigMode_t jobz,
            cublasFillMode_t uplo, int n, const double* a, int lda,
            const double* w, int* lwork, syevjInfo_t params, int batch) {
        return cusolverDnDsyevjBatched_bufferSize(
                h, jobz, uplo, n, a, lda, w, lwork, params, batch);
    }
    static cusolverStatus_t syevj(
            cusolverDnHandle_t h, cusolverEigMode_t jobz,
            cublasFillMode_t uplo, int n, double* a, int lda, double* w,
            double* work, int lwork, int* info, syevjInfo_t params,
            int batch) {
        return cusolverDnDsyevjBatched(
                h, jobz, uplo, n, a, lda, w, work, lwork, info, params, batch);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char jobu,
                                  signed char jobvt, int m, int n, double* a,
                                  int lda, double* s, double* u, int ldu,
                                  double* vt, int ldvt, double* work, int lwork,
                                  double* rwork, int* info) {
        return cusolverDnDgesvd(h, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt,
                                work, lwork, rwork, info);
    }
};

template <>
struct CusolverTraits<cuComplex> {
    static constexpr bool is_float = true;
    static constexpr bool is_complex = true;
    using T = cuComplex;
    using real_t = float;
    static cublasStatus_t getrf_batched(cublasHandle_t h, int n, cuComplex* const* a,
                                        int lda, int* ipiv, int* info, int batch) {
        return cublasCgetrfBatched(h, n, a, lda, ipiv, info, batch);
    }
    static cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t side,
                               cublasFillMode_t uplo, cublasOperation_t trans,
                               cublasDiagType_t diag, int m, int n,
                               const cuComplex* alpha, const cuComplex* a, int lda,
                               cuComplex* b, int ldb) {
        return cublasCtrsm(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
    }
    static cublasStatus_t trsm_batched(cublasHandle_t h, cublasSideMode_t side,
                                       cublasFillMode_t uplo, cublasOperation_t trans,
                                       cublasDiagType_t diag, int m, int n,
                                       const cuComplex* alpha, const cuComplex* const* a, int lda,
                                       cuComplex* const* b, int ldb, int batch) {
        return cublasCtrsmBatched(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb, batch);
    }
    static cusolverStatus_t potrf_bufferSize(cusolverDnHandle_t h, char uplo, int n,
                                             cuComplex* a, int lda, int* lw) {
        return cusolverDnCpotrf_bufferSize(h, fill_mode(uplo), n, a, lda, lw);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, char uplo, int n, cuComplex* a,
                                  int lda, cuComplex* work, int lwork, int* info) {
        return cusolverDnCpotrf(h, fill_mode(uplo), n, a, lda, work, lwork, info);
    }
    static cusolverStatus_t potrf_batched(cusolverDnHandle_t h, char uplo, int n,
                                          cuComplex** a, int lda, int* info,
                                          int batch) {
        return cusolverDnCpotrfBatched(h, fill_mode(uplo), n, a, lda, info, batch);
    }
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                  int n, int nrhs, const cuComplex* a, int lda,
                                  cuComplex* b, int ldb, int* info) {
        return cusolverDnCpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info);
    }
    static cusolverStatus_t getrf_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             cuComplex* a, int lda, int* lw) {
        return cusolverDnCgetrf_bufferSize(h, m, n, a, lda, lw);
    }
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, cuComplex* a,
                                  int lda, int* ipiv, cuComplex* work, int lwork,
                                  int* info) {
        (void)lwork;
        return cusolverDnCgetrf(h, m, n, a, lda, work, ipiv, info);
    }
    static cusolverStatus_t geqrf_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             cuComplex* a, int lda, int* lw) {
        return cusolverDnCgeqrf_bufferSize(h, m, n, a, lda, lw);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, cuComplex* a,
                                  int lda, cuComplex* tau, cuComplex* work, int lwork,
                                  int* info) {
        return cusolverDnCgeqrf(h, m, n, a, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t orgqr_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             int k, const cuComplex* a, int lda,
                                             const cuComplex* tau, int* lw) {
        return cusolverDnCungqr_bufferSize(h, m, n, k, a, lda, tau, lw);
    }
    static cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, int n, int k,
                                  cuComplex* a, int lda, const cuComplex* tau,
                                  cuComplex* work, int lwork, int* info) {
        return cusolverDnCungqr(h, m, n, k, a, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t ormqr_bufferSize(cusolverDnHandle_t h,
                                             cublasSideMode_t side,
                                             cublasOperation_t trans, int m,
                                             int n, int k, const cuComplex* a,
                                             int lda, const cuComplex* tau,
                                             const cuComplex* c, int ldc, int* lw) {
        return cusolverDnCunmqr_bufferSize(h, side, trans, m, n, k, a, lda, tau,
                                           c, ldc, lw);
    }
    static cusolverStatus_t ormqr(cusolverDnHandle_t h, cublasSideMode_t side,
                                  cublasOperation_t trans, int m, int n, int k,
                                  const cuComplex* a, int lda, const cuComplex* tau,
                                  cuComplex* c, int ldc, cuComplex* work, int lwork,
                                  int* info) {
        return cusolverDnCunmqr(h, side, trans, m, n, k, a, lda, tau, c, ldc,
                                work, lwork, info);
    }
    static cusolverStatus_t syevd_bufferSize(cusolverDnHandle_t h,
                                             cusolverEigMode_t jobz, char uplo,
                                             int n, const cuComplex* a, int lda,
                                             const float* w, int* lw) {
        return cusolverDnCheevd_bufferSize(h, jobz, fill_mode(uplo), n, a, lda, w, lw);
    }
    static cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                  char uplo, int n, cuComplex* a, int lda, float* w,
                                  cuComplex* work, int lwork, int* info) {
        return cusolverDnCheevd(h, jobz, fill_mode(uplo), n, a, lda, w, work,
                                lwork, info);
    }
    static cusolverStatus_t syevj_bufferSize(
            cusolverDnHandle_t h, cusolverEigMode_t jobz,
            cublasFillMode_t uplo, int n, const cuComplex* a, int lda,
            const float* w, int* lwork, syevjInfo_t params, int batch) {
        return cusolverDnCheevjBatched_bufferSize(
                h, jobz, uplo, n, a, lda, w, lwork, params, batch);
    }
    static cusolverStatus_t syevj(
            cusolverDnHandle_t h, cusolverEigMode_t jobz,
            cublasFillMode_t uplo, int n, cuComplex* a, int lda, float* w,
            cuComplex* work, int lwork, int* info, syevjInfo_t params,
            int batch) {
        return cusolverDnCheevjBatched(
                h, jobz, uplo, n, a, lda, w, work, lwork, info, params, batch);
    }
};

template <>
struct CusolverTraits<cuDoubleComplex> {
    static constexpr bool is_float = false;
    static constexpr bool is_complex = true;
    using T = cuDoubleComplex;
    using real_t = double;
    static cublasStatus_t getrf_batched(cublasHandle_t h, int n, cuDoubleComplex* const* a,
                                        int lda, int* ipiv, int* info, int batch) {
        return cublasZgetrfBatched(h, n, a, lda, ipiv, info, batch);
    }
    static cublasStatus_t trsm(cublasHandle_t h, cublasSideMode_t side,
                               cublasFillMode_t uplo, cublasOperation_t trans,
                               cublasDiagType_t diag, int m, int n,
                               const cuDoubleComplex* alpha, const cuDoubleComplex* a, int lda,
                               cuDoubleComplex* b, int ldb) {
        return cublasZtrsm(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb);
    }
    static cublasStatus_t trsm_batched(cublasHandle_t h, cublasSideMode_t side,
                                       cublasFillMode_t uplo, cublasOperation_t trans,
                                       cublasDiagType_t diag, int m, int n,
                                       const cuDoubleComplex* alpha, const cuDoubleComplex* const* a, int lda,
                                       cuDoubleComplex* const* b, int ldb, int batch) {
        return cublasZtrsmBatched(h, side, uplo, trans, diag, m, n, alpha, a, lda, b, ldb, batch);
    }
    static cusolverStatus_t potrf_bufferSize(cusolverDnHandle_t h, char uplo, int n,
                                             cuDoubleComplex* a, int lda, int* lw) {
        return cusolverDnZpotrf_bufferSize(h, fill_mode(uplo), n, a, lda, lw);
    }
    static cusolverStatus_t potrf(cusolverDnHandle_t h, char uplo, int n, cuDoubleComplex* a,
                                  int lda, cuDoubleComplex* work, int lwork, int* info) {
        return cusolverDnZpotrf(h, fill_mode(uplo), n, a, lda, work, lwork, info);
    }
    static cusolverStatus_t potrf_batched(cusolverDnHandle_t h, char uplo, int n,
                                          cuDoubleComplex** a, int lda, int* info,
                                          int batch) {
        return cusolverDnZpotrfBatched(h, fill_mode(uplo), n, a, lda, info, batch);
    }
    static cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t uplo,
                                  int n, int nrhs, const cuDoubleComplex* a, int lda,
                                  cuDoubleComplex* b, int ldb, int* info) {
        return cusolverDnZpotrs(h, uplo, n, nrhs, a, lda, b, ldb, info);
    }
    static cusolverStatus_t getrf_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             cuDoubleComplex* a, int lda, int* lw) {
        return cusolverDnZgetrf_bufferSize(h, m, n, a, lda, lw);
    }
    static cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, cuDoubleComplex* a,
                                  int lda, int* ipiv, cuDoubleComplex* work, int lwork,
                                  int* info) {
        (void)lwork;
        return cusolverDnZgetrf(h, m, n, a, lda, work, ipiv, info);
    }
    static cusolverStatus_t geqrf_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             cuDoubleComplex* a, int lda, int* lw) {
        return cusolverDnZgeqrf_bufferSize(h, m, n, a, lda, lw);
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, cuDoubleComplex* a,
                                  int lda, cuDoubleComplex* tau, cuDoubleComplex* work, int lwork,
                                  int* info) {
        return cusolverDnZgeqrf(h, m, n, a, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t orgqr_bufferSize(cusolverDnHandle_t h, int m, int n,
                                             int k, const cuDoubleComplex* a, int lda,
                                             const cuDoubleComplex* tau, int* lw) {
        return cusolverDnZungqr_bufferSize(h, m, n, k, a, lda, tau, lw);
    }
    static cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, int n, int k,
                                  cuDoubleComplex* a, int lda, const cuDoubleComplex* tau,
                                  cuDoubleComplex* work, int lwork, int* info) {
        return cusolverDnZungqr(h, m, n, k, a, lda, tau, work, lwork, info);
    }
    static cusolverStatus_t ormqr_bufferSize(cusolverDnHandle_t h,
                                             cublasSideMode_t side,
                                             cublasOperation_t trans, int m,
                                             int n, int k, const cuDoubleComplex* a,
                                             int lda, const cuDoubleComplex* tau,
                                             const cuDoubleComplex* c, int ldc, int* lw) {
        return cusolverDnZunmqr_bufferSize(h, side, trans, m, n, k, a, lda, tau,
                                           c, ldc, lw);
    }
    static cusolverStatus_t ormqr(cusolverDnHandle_t h, cublasSideMode_t side,
                                  cublasOperation_t trans, int m, int n, int k,
                                  const cuDoubleComplex* a, int lda, const cuDoubleComplex* tau,
                                  cuDoubleComplex* c, int ldc, cuDoubleComplex* work, int lwork,
                                  int* info) {
        return cusolverDnZunmqr(h, side, trans, m, n, k, a, lda, tau, c, ldc,
                                work, lwork, info);
    }
    static cusolverStatus_t syevd_bufferSize(cusolverDnHandle_t h,
                                             cusolverEigMode_t jobz, char uplo,
                                             int n, const cuDoubleComplex* a, int lda,
                                             const double* w, int* lw) {
        return cusolverDnZheevd_bufferSize(h, jobz, fill_mode(uplo), n, a, lda, w, lw);
    }
    static cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz,
                                  char uplo, int n, cuDoubleComplex* a, int lda, double* w,
                                  cuDoubleComplex* work, int lwork, int* info) {
        return cusolverDnZheevd(h, jobz, fill_mode(uplo), n, a, lda, w, work,
                                lwork, info);
    }
    static cusolverStatus_t syevj_bufferSize(
            cusolverDnHandle_t h, cusolverEigMode_t jobz,
            cublasFillMode_t uplo, int n, const cuDoubleComplex* a, int lda,
            const double* w, int* lwork, syevjInfo_t params, int batch) {
        return cusolverDnZheevjBatched_bufferSize(
                h, jobz, uplo, n, a, lda, w, lwork, params, batch);
    }
    static cusolverStatus_t syevj(
            cusolverDnHandle_t h, cusolverEigMode_t jobz,
            cublasFillMode_t uplo, int n, cuDoubleComplex* a, int lda, double* w,
            cuDoubleComplex* work, int lwork, int* info, syevjInfo_t params,
            int batch) {
        return cusolverDnZheevjBatched(
                h, jobz, uplo, n, a, lda, w, work, lwork, info, params, batch);
    }
};

// ------------------------------------------------------------- getrf -------

template <typename scalar_t>
__global__ void fill_strided_ptrs_kernel(scalar_t** dst, scalar_t* base,
                                         int64_t stride, int64_t batch) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < batch) dst[i] = base + i * stride;
}

template <typename scalar_t>
__global__ void fill_strided_ptrs_pair_kernel(
    const scalar_t** a_ptrs, const scalar_t* a_base, int64_t a_stride,
    scalar_t** b_ptrs, scalar_t* b_base, int64_t b_stride, int64_t batch) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < batch) {
        a_ptrs[i] = a_base + i * a_stride;
        b_ptrs[i] = b_base + i * b_stride;
    }
}

template <typename scalar_t>
void apply_getrf(const Tensor& input, const Tensor& pivots, const Tensor& info) {
    using Tr = CusolverTraits<scalar_t>;
    auto* a = ptr_as<scalar_t>(input);
    auto* ipiv = pivots.data_ptr<int32_t>();
    auto* info_data = info.data_ptr<int32_t>();
    const int64_t ms = matrix_stride_of(input);
    const int64_t piv_stride = pivots.dim() > 1 ? pivots.size(-1) : pivots.numel();
    const int64_t batch = batch_count_of(input);
    const int m = static_cast<int>(input.size(-2));
    const int n = static_cast<int>(input.size(-1));
    const int lda = std::max(1, m);
    const auto handle = CUDAContext::getCusolverDnHandle();

    // Batched fast path: fill the pointer table on device and invoke cuBLAS
    // getrfBatched once across the entire batch with zero host round-trip.
    if (m == n && batch > 1) {
        Tensor dev_ptrs = Tensor::empty({batch}, DType::Int64, input.device());
        fill_strided_ptrs_kernel<scalar_t>
            <<<static_cast<unsigned>((batch + 255) / 256), 256, 0,
               getCurrentCUDAStream().stream()>>>(
                reinterpret_cast<scalar_t**>(dev_ptrs.data_ptr()), a, ms, batch);
        CUBLAS_CHECK(Tr::getrf_batched(
            CUDAContext::getCublasHandle(), n,
            reinterpret_cast<scalar_t* const*>(dev_ptrs.data_ptr()), lda,
            ipiv, info_data, static_cast<int>(batch)));
        return;
    }

    int lwork = 0;
    CUSOLVER_CHECK(Tr::getrf_bufferSize(handle, m, n, a, lda, &lwork));
    Tensor work = Tensor::empty({std::max(lwork, 1)}, input.dtype(),
                                input.device());
    scalar_t* work_ptr = ptr_as<scalar_t>(work);
    for (int64_t i = 0; i < batch; ++i) {
        CUSOLVER_CHECK(Tr::getrf(handle, m, n, &a[i * ms], lda, &ipiv[i * piv_stride],
                                 work_ptr, lwork, &info_data[i]));
    }
}

std::tuple<Tensor, Tensor, Tensor> lu_factor_ex_cuda_impl(const Tensor& A,
                                                          bool check_errors) {
    check_is_matrix(A, "linalg.lu_factor_ex");
    Tensor LU = clone_batched_column_major(A);
    const auto batch = batch_shape_of(A);
    const int64_t k = std::min(A.size(-2), A.size(-1));
    Tensor pivots = Tensor::empty(cat_batch(batch, {k}), DType::Int32, A.device());
    Tensor info = Tensor::empty(batch, DType::Int32, A.device());
    if (A.numel() == 0) {
        info.zero_();
        return {LU, pivots, info};
    }
    run_real_or_complex(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_getrf<T>(LU, pivots, info);
    });
    if (check_errors) check_infos(info, "linalg.lu_factor_ex", A.dim() == 2);
    return {LU, pivots, info};
}

std::tuple<Tensor, Tensor, Tensor> linalg_lu_factor_ex_kernel_cuda(const Tensor& A,
                                                                   bool pivot,
                                                                   bool check_errors) {
    (void)pivot;
    return lu_factor_ex_cuda_impl(A, check_errors);
}

// det and slogdet both read one diagonal and the sign of the permutation.
// One warp per matrix walks the diagonal and folds both magnitude and
// sign/phase so nothing travels through the host.  For complex matrices the
// phase is normalized per element so slogdet never overflows even when |det|
// exceeds floating-point range.
template <typename T>
__global__ void det_slogdet_kernel(int64_t n, const T* lu,
                                   const int32_t* pivots, T* det_out,
                                   T* sign_out,
                                   typename LinalgMath<T>::real_t* logabsdet_out) {
    using M = LinalgMath<T>;
    using real_t = typename M::real_t;
    constexpr unsigned long long kFullWarp = TP_WARP_MASK;
    const int64_t b = blockIdx.x;
    const T* diag = lu + b * n * n;
    const int32_t* piv = pivots + b * n;
    T product = M::one();
    real_t log_sum = real_t(0);
    unsigned long long sign_changes = 0;

    if constexpr (!M::is_complex) {
        int negative = 0;
        int zero = 0;
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            const T v = diag[i * n + i];
            product = M::mul(product, v);
            log_sum += M::log_val(M::abs_val(v));
            negative ^= (v < T(0)) ? 1 : 0;
            zero |= (v > T(0) || v < T(0)) ? 0 : 1;
            sign_changes += (piv[i] - 1 != static_cast<int32_t>(i)) ? 1ULL : 0ULL;
        }
        for (int offset = TP_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            product = M::mul(product, M::shfl_down(kFullWarp, product, offset));
            log_sum += LinalgMath<real_t>::shfl_down(kFullWarp, log_sum, offset);
            negative ^= __shfl_down_sync(kFullWarp, negative, offset, TP_WARP_SIZE);
            zero |= __shfl_down_sync(kFullWarp, zero, offset, TP_WARP_SIZE);
            sign_changes += __shfl_down_sync(kFullWarp, sign_changes, offset, TP_WARP_SIZE);
        }
        if (threadIdx.x != 0) return;
        const bool flip = (sign_changes % 2) != 0;
        if (det_out != nullptr) {
            det_out[b] = flip ? M::neg(product) : product;
        }
        if (sign_out != nullptr) {
            T s = negative ? M::neg(M::one()) : M::one();
            sign_out[b] = zero ? M::zero() : (flip ? M::neg(s) : s);
            logabsdet_out[b] = log_sum;
        }
    } else {
        T phase = M::one();
        int zero = 0;
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            const T v = diag[i * n + i];
            product = M::mul(product, v);
            const real_t mag = M::abs_val(v);
            log_sum += M::log_val(mag);
            if (mag > real_t(0)) {
                phase = M::mul(phase, M::unit(v, mag));
            } else {
                zero = 1;
            }
            sign_changes += (piv[i] - 1 != static_cast<int32_t>(i)) ? 1ULL : 0ULL;
        }
        for (int offset = TP_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            product = M::mul(product, M::shfl_down(kFullWarp, product, offset));
            phase = M::mul(phase, M::shfl_down(kFullWarp, phase, offset));
            log_sum += LinalgMath<real_t>::shfl_down(kFullWarp, log_sum, offset);
            zero |= __shfl_down_sync(kFullWarp, zero, offset, TP_WARP_SIZE);
            sign_changes += __shfl_down_sync(kFullWarp, sign_changes, offset, TP_WARP_SIZE);
        }
        if (threadIdx.x != 0) return;
        const bool flip = (sign_changes % 2) != 0;
        if (det_out != nullptr) {
            det_out[b] = flip ? M::neg(product) : product;
        }
        if (sign_out != nullptr) {
            if (zero) {
                sign_out[b] = M::zero();
            } else {
                const real_t pmag = M::abs_val(phase);
                T s = pmag > real_t(0) ? M::unit(phase, pmag) : M::zero();
                sign_out[b] = flip ? M::neg(s) : s;
            }
            logabsdet_out[b] = log_sum;
        }
    }
}

template <typename T>
void device_det_slogdet(const Tensor& LU, const Tensor& pivots, Tensor* det_out,
                        Tensor* sign_out, Tensor* logabsdet_out) {
    using real_t = typename LinalgMath<T>::real_t;
    int64_t bs = 1;
    for (int64_t dim = 0; dim + 2 < LU.dim(); ++dim) bs *= LU.size(dim);
    if (bs == 0) return;
    const int64_t n = LU.size(-1);
    det_slogdet_kernel<T><<<static_cast<unsigned>(bs), TP_WARP_SIZE, 0,
                            getCurrentCUDAStream().stream()>>>(
        n, ptr_as<T>(LU), pivots.data_ptr<int32_t>(),
        det_out == nullptr ? nullptr : ptr_as<T>(*det_out),
        sign_out == nullptr ? nullptr : ptr_as<T>(*sign_out),
        logabsdet_out == nullptr ? nullptr : logabsdet_out->data_ptr<real_t>());
    CUDA_CHECK(cudaGetLastError());
}

std::tuple<Tensor, Tensor, Tensor> linalg_det_internal_kernel_cuda(
        const Tensor& A) {
    square_check_inputs(A, "linalg.det");
    const Tensor src = A.is_contiguous() ? A.transpose(-2, -1) : A;
    auto [LU, pivots, info] = lu_factor_ex_cuda_impl(src, false);
    (void)info;
    Tensor out = Tensor::empty(batch_shape_of(A), A.dtype(), A.device());
    run_real_or_complex(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        device_det_slogdet<T>(LU, pivots, &out, nullptr, nullptr);
    });
    return {out, LU, pivots};
}

std::tuple<Tensor, Tensor, Tensor> linalg_det_internal_out_kernel_cuda(
        const Tensor& A, Tensor& result, Tensor& LU, Tensor& pivots) {
    auto values = linalg_det_internal_kernel_cuda(A);
    write_linalg_output("linalg.det", std::get<0>(values), result);
    write_linalg_output("linalg.det", std::get<1>(values), LU);
    write_linalg_output("linalg.det", std::get<2>(values), pivots);
    return {result, LU, pivots};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_slogdet_internal_kernel_cuda(
        const Tensor& A) {
    square_check_inputs(A, "linalg.slogdet");
    const Tensor src = A.is_contiguous() ? A.transpose(-2, -1) : A;
    auto [LU, pivots, info] = lu_factor_ex_cuda_impl(src, false);
    (void)info;
    auto sign = Tensor::empty(batch_shape_of(A), A.dtype(), A.device());
    auto logabsdet = Tensor::empty(batch_shape_of(A), real_dtype_of(A.dtype()),
                                   A.device());
    run_real_or_complex(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        device_det_slogdet<T>(LU, pivots, nullptr, &sign, &logabsdet);
    });
    return {sign, logabsdet, LU, pivots};
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
linalg_slogdet_internal_out_kernel_cuda(
        const Tensor& A, Tensor& sign, Tensor& logabsdet, Tensor& LU,
        Tensor& pivots) {
    auto values = linalg_slogdet_internal_kernel_cuda(A);
    write_linalg_output("linalg.slogdet", std::get<0>(values), sign);
    write_linalg_output("linalg.slogdet", std::get<1>(values), logabsdet);
    write_linalg_output("linalg.slogdet", std::get<2>(values), LU);
    write_linalg_output("linalg.slogdet", std::get<3>(values), pivots);
    return {sign, logabsdet, LU, pivots};
}

// ------------------------------------------- solving against the factors --

// The row permutation the factorisation applied, resolved once on the device
// so that every row of the right-hand side can be placed at the same time:
// the swaps themselves are one dependent chain over the pivots, so a single
// thread walks them and the gathered copy below does the real work.
__global__ void row_permutation_kernel(int64_t n, const int32_t* pivots,
                                       int32_t* rows, int32_t* inverse) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int64_t i = 0; i < n; ++i) rows[i] = static_cast<int32_t>(i);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t j = static_cast<int64_t>(pivots[i]) - 1;
        const int32_t held = rows[i];
        rows[i] = rows[j];
        rows[j] = held;
    }
    if (inverse == nullptr) return;
    for (int64_t i = 0; i < n; ++i) {
        inverse[rows[i]] = static_cast<int32_t>(i);
    }
}

// out[row, col] = src[rows[row], col] over a block of columns, both buffers
// column-major.  One block per column keeps every access inside that column's
// own contiguous run, which the rows only reorder.
template <typename scalar_t>
__global__ void gather_rows_kernel(const scalar_t* src, scalar_t* out,
                                   const int32_t* rows, int64_t ldb,
                                   int64_t n, int64_t nrhs) {
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t col = static_cast<int64_t>(blockIdx.y);
    if (row >= n || col >= nrhs) return;
    out[row + col * ldb] = src[rows[row] + col * ldb];
}

// One triangular solve over the whole right-hand side: op(A) X = alpha B,
// where A is the upper or the unit lower factor of the factorisation.
template <typename scalar_t>
void apply_one_trsm(cublasHandle_t handle, const scalar_t* a, int64_t lda,
                    scalar_t* b, int64_t ldb, int64_t n, int64_t nrhs,
                    cublasFillMode_t uplo, cublasOperation_t trans,
                    cublasDiagType_t diag) {
    using Tr = CusolverTraits<scalar_t>;
    const scalar_t alpha = LinalgMath<scalar_t>::one();
    CUBLAS_CHECK(Tr::trsm(handle, CUBLAS_SIDE_LEFT, uplo, trans, diag,
                          static_cast<int>(n), static_cast<int>(nrhs),
                          &alpha, a, static_cast<int>(lda), b,
                          static_cast<int>(ldb)));
}

__global__ void batched_row_permutation_kernel(
    int64_t batch, int64_t n, const int32_t* pivots,
    int32_t* routes, bool build_inverse) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    const int32_t* piv = pivots + b * n;
    int32_t* rows = routes + b * 2 * n;
    for (int64_t i = 0; i < n; ++i) rows[i] = static_cast<int32_t>(i);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t j = static_cast<int64_t>(piv[i]) - 1;
        const int32_t held = rows[i];
        rows[i] = rows[j];
        rows[j] = held;
    }
    if (!build_inverse) return;
    int32_t* inverse = rows + n;
    for (int64_t i = 0; i < n; ++i) {
        inverse[rows[i]] = static_cast<int32_t>(i);
    }
}

template <typename scalar_t>
__global__ void batched_gather_rows_kernel(
    const scalar_t* src, scalar_t* out, const int32_t* routes,
    int64_t b_ms, int64_t route_stride, int64_t route_offset,
    int64_t ldb, int64_t n, int64_t nrhs, int64_t c0) {
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t col = static_cast<int64_t>(blockIdx.y);
    const int64_t b = static_cast<int64_t>(blockIdx.z);
    if (row >= n || col >= nrhs) return;
    const int32_t* rows = routes + b * route_stride + route_offset;
    const int64_t col_off = (c0 + col) * ldb;
    out[b * b_ms + col_off + row] = src[b * b_ms + col_off + rows[row]];
}

// Solves op(A) X = B from the factorisation, both sides column-major, and
// answers in a column-major buffer of its own.  `op` may be N, T, or C
// (conjugate transpose for complex matrices).
template <typename scalar_t>
Tensor solve_from_factors(const Tensor& LU_cm, const Tensor& pivots,
                          const Tensor& B_cm, cublasOperation_t op) {
    using Tr = CusolverTraits<scalar_t>;
    constexpr int64_t kColumnChunk = 65535;
    constexpr int64_t kRowsPerBlock = 256;
    const bool transpose_like = (op != CUBLAS_OP_N);
    const int64_t n = LU_cm.size(-2);
    const int64_t nrhs = B_cm.size(-1);
    const int64_t bs = linear_batch_size(batch_shape_of(B_cm));
    if (bs == 0 || n == 0 || nrhs == 0) return B_cm;
    const int64_t lu_ms = matrix_stride_of(LU_cm);
    const int64_t b_ms = matrix_stride_of(B_cm);
    const int64_t ldb = B_cm.size(-2);
    auto stream = getCurrentCUDAStream().stream();
    Tensor routes = Tensor::empty({bs * 2 * n}, DType::Int32, B_cm.device());
    auto* route_data = routes.data_ptr<int32_t>();
    const auto* piv = pivots.data_ptr<int32_t>();
    Tensor solved = empty_column_major(
        static_cast<std::vector<int64_t>>(B_cm.shape()), B_cm.dtype(),
        B_cm.device());
    auto* lu = ptr_as<scalar_t>(LU_cm);
    auto* src = ptr_as<scalar_t>(B_cm);
    auto* dst = ptr_as<scalar_t>(solved);
    const auto handle = CUDAContext::getCublasHandle();
    const unsigned row_blocks =
        static_cast<unsigned>((n + kRowsPerBlock - 1) / kRowsPerBlock);

    if (bs > 1 && bs <= 65535) {
        batched_row_permutation_kernel
            <<<static_cast<unsigned>((bs + 255) / 256), 256, 0, stream>>>(
                bs, n, piv, route_data, transpose_like);
        Tensor ptrs = Tensor::empty({2 * bs}, DType::Int64, B_cm.device());
        auto** a_ptrs = reinterpret_cast<const scalar_t**>(ptrs.data_ptr());
        auto** b_ptrs = reinterpret_cast<scalar_t**>(ptrs.data_ptr()) + bs;
        const scalar_t alpha = LinalgMath<scalar_t>::one();
        if (!transpose_like) {
            for (int64_t c0 = 0; c0 < nrhs; c0 += kColumnChunk) {
                const int64_t cols = std::min<int64_t>(kColumnChunk, nrhs - c0);
                batched_gather_rows_kernel<scalar_t><<<
                    dim3(row_blocks, static_cast<unsigned>(cols), static_cast<unsigned>(bs)),
                    kRowsPerBlock, 0, stream>>>(
                    src, dst, route_data, b_ms, 2 * n, 0, ldb, n, cols, c0);
            }
            fill_strided_ptrs_pair_kernel<scalar_t>
                <<<static_cast<unsigned>((bs + 255) / 256), 256, 0, stream>>>(
                    a_ptrs, lu, lu_ms, b_ptrs, dst, b_ms, bs);
            CUBLAS_CHECK(Tr::trsm_batched(
                handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                static_cast<int>(n), static_cast<int>(nrhs),
                &alpha, a_ptrs, static_cast<int>(n),
                b_ptrs, static_cast<int>(ldb), static_cast<int>(bs)));
            CUBLAS_CHECK(Tr::trsm_batched(
                handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                static_cast<int>(n), static_cast<int>(nrhs),
                &alpha, a_ptrs, static_cast<int>(n),
                b_ptrs, static_cast<int>(ldb), static_cast<int>(bs)));
        } else {
            fill_strided_ptrs_pair_kernel<scalar_t>
                <<<static_cast<unsigned>((bs + 255) / 256), 256, 0, stream>>>(
                    a_ptrs, lu, lu_ms, b_ptrs, src, b_ms, bs);
            CUBLAS_CHECK(Tr::trsm_batched(
                handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                op, CUBLAS_DIAG_NON_UNIT,
                static_cast<int>(n), static_cast<int>(nrhs),
                &alpha, a_ptrs, static_cast<int>(n),
                b_ptrs, static_cast<int>(ldb), static_cast<int>(bs)));
            CUBLAS_CHECK(Tr::trsm_batched(
                handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                op, CUBLAS_DIAG_UNIT,
                static_cast<int>(n), static_cast<int>(nrhs),
                &alpha, a_ptrs, static_cast<int>(n),
                b_ptrs, static_cast<int>(ldb), static_cast<int>(bs)));
            for (int64_t c0 = 0; c0 < nrhs; c0 += kColumnChunk) {
                const int64_t cols = std::min<int64_t>(kColumnChunk, nrhs - c0);
                batched_gather_rows_kernel<scalar_t><<<
                    dim3(row_blocks, static_cast<unsigned>(cols), static_cast<unsigned>(bs)),
                    kRowsPerBlock, 0, stream>>>(
                    src, dst, route_data, b_ms, 2 * n, n, ldb, n, cols, c0);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return solved;
    }

    for (int64_t i = 0; i < bs; ++i) {
        row_permutation_kernel<<<1, 1, 0, stream>>>(
            n, &piv[i * n], route_data + i * 2 * n,
            transpose_like ? route_data + i * 2 * n + n : nullptr);
    }
    for (int64_t i = 0; i < bs; ++i) {
        scalar_t* moved = dst + i * b_ms;
        if (!transpose_like) {
            for (int64_t c0 = 0; c0 < nrhs; c0 += kColumnChunk) {
                const int64_t cols = std::min<int64_t>(kColumnChunk, nrhs - c0);
                gather_rows_kernel<scalar_t><<<
                    dim3(row_blocks, static_cast<unsigned>(cols)),
                    kRowsPerBlock, 0, stream>>>(
                    src + i * b_ms + c0 * ldb, moved + c0 * ldb,
                    route_data + i * 2 * n, ldb, n, cols);
            }
            apply_one_trsm<scalar_t>(handle, lu + i * lu_ms, n, moved, ldb, n,
                                     nrhs, CUBLAS_FILL_MODE_LOWER,
                                     CUBLAS_OP_N, CUBLAS_DIAG_UNIT);
            apply_one_trsm<scalar_t>(handle, lu + i * lu_ms, n, moved, ldb, n,
                                     nrhs, CUBLAS_FILL_MODE_UPPER,
                                     CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT);
        } else {
            scalar_t* work = src + i * b_ms;
            apply_one_trsm<scalar_t>(handle, lu + i * lu_ms, n, work, ldb, n,
                                     nrhs, CUBLAS_FILL_MODE_UPPER,
                                     op, CUBLAS_DIAG_NON_UNIT);
            apply_one_trsm<scalar_t>(handle, lu + i * lu_ms, n, work, ldb, n,
                                     nrhs, CUBLAS_FILL_MODE_LOWER,
                                     op, CUBLAS_DIAG_UNIT);
            for (int64_t c0 = 0; c0 < nrhs; c0 += kColumnChunk) {
                const int64_t cols = std::min<int64_t>(kColumnChunk, nrhs - c0);
                gather_rows_kernel<scalar_t><<<
                    dim3(row_blocks, static_cast<unsigned>(cols)),
                    kRowsPerBlock, 0, stream>>>(
                    work + c0 * ldb, moved + c0 * ldb,
                    route_data + i * 2 * n + n, ldb, n, cols);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return solved;
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
linalg_solve_ex_impl(const Tensor& A, const Tensor& B, bool left,
                     bool check_errors, bool keep_factors) {
    const char* api = "linalg.solve_ex";
    check_is_matrix(A, api, "A");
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
    check_is_matrix(B_2d, api, "B");
    if (!left && vector_case) {
        TP_THROW(RuntimeError,
                 "linalg.solve: Vector right-hand sides are not supported when left is false");
    }
    if (!(left ? A.size(-2) == B_2d.size(-2) : A.size(-1) == B_2d.size(-1))) {
        TP_THROW(RuntimeError, api, ": Incompatible shapes of A and B for the equation ",
                 left ? "AX = B" : "XA = B",
                 " (", A.size(-2), "x", A.size(-1), " and ",
                 B_2d.size(-2), "x", B_2d.size(-1), ")");
    }
    const auto batch = broadcast_batch(A, B_2d);
    Tensor LU_work = clone_batched_column_major(expand_to_batch(A, batch));
    const int64_t n = A.size(-1);
    Tensor pivots = Tensor::zeros(cat_batch(batch_shape_of(LU_work), {n}),
                                  DType::Int32, A.device());
    Tensor info = Tensor::zeros(batch_shape_of(LU_work), DType::Int32, A.device());
    run_real_or_complex(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_getrf<T>(LU_work, pivots, info);
    });

    Tensor result;
    if (left) {
        Tensor B_cm = clone_batched_column_major(expand_to_batch(B_2d, batch));
        run_real_or_complex(A.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            B_cm = solve_from_factors<T>(LU_work, pivots, B_cm, CUBLAS_OP_N);
        });
        result = B_cm.contiguous();
    } else {
        // X A = B <=> A^T X^T = B^T (non-conjugate transpose for both real and complex).
        Tensor BT_cm =
            clone_batched_column_major(expand_to_batch(B_2d, batch).transpose(-2, -1));
        run_real_or_complex(A.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            BT_cm = solve_from_factors<T>(LU_work, pivots, BT_cm, CUBLAS_OP_T);
        });
        result = BT_cm.contiguous().transpose(-2, -1).contiguous();
    }
    if (vector_case) result = result.squeeze(-1);
    if (check_errors) check_infos(info, api, A.dim() == 2 && B.dim() == 2);
    if (!keep_factors) {
        // The caller throws the factors away; copying the column-major working
        // buffer back to the caller's layout would be one full pass for nothing.
        return {result, LU_work, pivots, info};
    }
    return {result, LU_work.contiguous(), pivots.contiguous(), info.contiguous()};
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
linalg_solve_ex_internal_kernel_cuda(const Tensor& A, const Tensor& B,
                                     bool left, bool check_errors) {
    return linalg_solve_ex_impl(A, B, left, check_errors,
                                /*keep_factors=*/true);
}

std::tuple<Tensor, Tensor> linalg_solve_ex_kernel_cuda(const Tensor& A,
                                                       const Tensor& B,
                                                       bool left, bool check_errors) {
    auto values = linalg_solve_ex_impl(A, B, left, check_errors,
                                       /*keep_factors=*/false);
    return {std::get<0>(values), std::get<3>(values)};
}

std::tuple<Tensor, Tensor, Tensor, Tensor>
linalg_solve_ex_internal_out_kernel_cuda(
        const Tensor& A, const Tensor& B, bool left, bool check_errors,
        Tensor& result, Tensor& LU, Tensor& pivots, Tensor& info) {
    auto values = linalg_solve_ex_internal_kernel_cuda(A, B, left, check_errors);
    write_linalg_output("linalg.solve_ex", std::get<0>(values), result);
    write_linalg_output("linalg.solve_ex", std::get<1>(values), LU);
    write_linalg_output("linalg.solve_ex", std::get<2>(values), pivots);
    write_linalg_output("linalg.solve_ex", std::get<3>(values), info);
    return {result, LU, pivots, info};
}

// The right-hand side of an inverse is a stack of identities.  Writing it on
// the device keeps the host out of the loop: staging it through a host buffer
// costs a full-size upload plus a stream synchronization, and the solve that
// follows is only tens of microseconds.
template <typename T>
__global__ void eye_batched_kernel(int64_t n, int64_t matrix_stride,
                                   int64_t batch, T* out) {
    int64_t index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = batch * matrix_stride;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; index < total; index += step) {
        const int64_t i = index % matrix_stride;
        out[index] = (i / n == i % n) ? LinalgMath<T>::one() : LinalgMath<T>::zero();
    }
}

std::tuple<Tensor, Tensor> linalg_inv_ex_kernel_cuda(const Tensor& A,
                                                     bool check_errors) {
    square_check_inputs(A, "linalg.inv_ex");
    const int64_t n = A.size(-1);
    const int64_t ms = n * n;
    const int64_t bs = linear_batch_size(batch_shape_of(A));
    if (n == 0) {
        run_real_or_complex(A.dtype(), [](auto) {});
        return {Tensor::empty(A.shape(), A.dtype(), A.device()),
                Tensor::zeros(batch_shape_of(A), DType::Int32, A.device())};
    }
    Tensor identity = Tensor::empty(A.shape(), A.dtype(), A.device());
    const auto stream = getCurrentCUDAStream().stream();
    if (bs * ms > 0) {
        run_real_or_complex(A.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            const auto blocks = static_cast<unsigned>(std::min<int64_t>((bs * ms + 255) / 256, 65535));
            eye_batched_kernel<T><<<blocks, 256, 0, stream>>>(n, ms, bs, ptr_as<T>(identity));
        });
        checkCuda(cudaGetLastError(), "linalg.inv identity");
    }
    auto [inv, info] = linalg_solve_ex_kernel_cuda(A, identity, true, false);
    if (check_errors) check_infos(info, "linalg.inv_ex", A.dim() == 2);
    return {inv, info};
}

// ------------------------------------------------------------- potrf -------

template <typename scalar_t>
__global__ void zero_potrf_opposite_triangle_kernel(
    scalar_t* data, int64_t total, int64_t n, int64_t matrix_stride,
    char uplo) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int64_t local = index % matrix_stride;
    const int64_t row = local % n;
    const int64_t col = local / n;
    if ((uplo == 'U' && row > col) || (uplo == 'L' && row < col)) {
        data[index] = LinalgMath<scalar_t>::zero();
    }
}

// The batched factorisation takes an array of matrix addresses; the array is
// filled on the device so no pointer list has to round-trip through the host.
template <typename scalar_t>
__global__ void potrf_pointer_array_kernel(scalar_t** dst, scalar_t* base,
                                           int64_t stride, int64_t batch) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < batch) dst[i] = base + i * stride;
}

template <typename scalar_t>
void apply_potrf(const Tensor& L, const Tensor& info, char uplo) {
    using Tr = CusolverTraits<scalar_t>;
    auto* a = ptr_as<scalar_t>(L);
    auto* info_data = info.data_ptr<int32_t>();
    const int64_t ms = matrix_stride_of(L);
    const int64_t batch = batch_count_of(L);
    const int n = static_cast<int>(L.size(-1));
    const int lda = std::max(1, n);
    const auto handle = CUDAContext::getCusolverDnHandle();
    // One call over the whole batch lets the library overlap the factorisations;
    // a single matrix has nothing to overlap and takes the plain entry point.
    if (batch > 1 && batch <= INT_MAX) {
        Tensor ptrs = Tensor::empty({batch}, DType::Int64, L.device());
        potrf_pointer_array_kernel<scalar_t>
            <<<static_cast<unsigned>((batch + 255) / 256), 256, 0,
               getCurrentCUDAStream().stream()>>>(
                reinterpret_cast<scalar_t**>(ptrs.data_ptr()), a, ms, batch);
        CUSOLVER_CHECK(Tr::potrf_batched(
            handle, uplo, n, reinterpret_cast<scalar_t**>(ptrs.data_ptr()), lda,
            info_data, static_cast<int>(batch)));
    } else {
        int lwork = 0;
        CUSOLVER_CHECK(Tr::potrf_bufferSize(handle, uplo, n, a, lda, &lwork));
        Tensor work = Tensor::empty({std::max(lwork, 1)}, L.dtype(), L.device());
        scalar_t* work_ptr = ptr_as<scalar_t>(work);
        for (int64_t i = 0; i < batch; ++i) {
            CUSOLVER_CHECK(Tr::potrf(handle, uplo, n, &a[i * ms], lda, work_ptr,
                                     lwork, &info_data[i]));
        }
    }
    const int64_t total = batch * ms;
    if (total > 0) {
        zero_potrf_opposite_triangle_kernel<scalar_t>
            <<<static_cast<unsigned>((total + 255) / 256), 256, 0,
                                      getCurrentCUDAStream().stream()>>>(
                a, total, n, ms, uplo);
    }
}

std::tuple<Tensor, Tensor> linalg_cholesky_ex_kernel_cuda(const Tensor& A, bool upper,
                                                          bool check_errors) {
    square_check_inputs(A, "linalg.cholesky_ex");
    Tensor L = clone_batched_column_major(A);
    const auto batch = batch_shape_of(A);
    Tensor info = Tensor::empty(batch, DType::Int32, A.device());
    if (A.numel() == 0) {
        info.zero_();
        return {L, info};
    }
    run_real_or_complex(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_potrf<T>(L, info, upper ? 'U' : 'L');
    });
    if (check_errors) check_infos(info, "linalg.cholesky_ex", A.dim() == 2);
    return {L, info};
}

// -------------------------------------------------------------- lu_solve ---

Tensor linalg_lu_solve_kernel_cuda(const Tensor& LU, const Tensor& pivots,
                                   const Tensor& B, bool left, bool adjoint) {
    const char* api = "linalg.lu_solve";
    square_check_inputs(LU, api, "LU");
    check_is_matrix(B, api, "B");
    if (!(left ? LU.size(-2) == B.size(-2) : LU.size(-1) == B.size(-1))) {
        TP_THROW(RuntimeError, api, ": Incompatible shapes of LU and B for the equation ",
                 left ? "AX = B" : "XA = B",
                 " (", LU.size(-2), "x", LU.size(-1), " and ",
                 B.size(-2), "x", B.size(-1), ")");
    }
    const auto batch = broadcast_batch(LU, B);
    Tensor LU_work = clone_batched_column_major(expand_to_batch(LU, batch));
    std::vector<int64_t> piv_shape = cat_batch(batch, {pivots.size(-1)});
    Tensor piv_exp = pivots.expand(piv_shape).contiguous();
    if (left) {
        Tensor B_cm = clone_batched_column_major(expand_to_batch(B, batch));
        run_real_or_complex(LU.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            const cublasOperation_t op = !adjoint
                ? CUBLAS_OP_N
                : (LinalgMath<T>::is_complex ? CUBLAS_OP_C : CUBLAS_OP_T);
            B_cm = solve_from_factors<T>(LU_work, piv_exp, B_cm, op);
        });
        return B_cm.contiguous();
    }
    if (adjoint) {
        // X A^H = B <=> A X^H = B^H
        Tensor BH_cm =
            clone_batched_column_major(expand_to_batch(B, batch).mH());
        run_real_or_complex(LU.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            BH_cm = solve_from_factors<T>(LU_work, piv_exp, BH_cm, CUBLAS_OP_N);
        });
        return BH_cm.contiguous().mH().contiguous();
    }
    // X A = B <=> A^T X^T = B^T
    Tensor BT_cm =
        clone_batched_column_major(expand_to_batch(B, batch).transpose(-2, -1));
    run_real_or_complex(LU.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        BT_cm = solve_from_factors<T>(LU_work, piv_exp, BT_cm, CUBLAS_OP_T);
    });
    return BT_cm.contiguous().transpose(-2, -1).contiguous();
}

// --------------------------------------------------------- geqrf / orgqr ---

template <typename scalar_t>
void apply_geqrf(const Tensor& QR_cm, const Tensor& tau) {
    using Tr = CusolverTraits<scalar_t>;
    auto* a = ptr_as<scalar_t>(QR_cm);
    auto* tau_ptr = ptr_as<scalar_t>(tau);
    const int64_t ms = matrix_stride_of(QR_cm);
    const int64_t tau_stride = tau.dim() > 1 ? tau.size(-1) : tau.numel();
    const int64_t batch = batch_count_of(QR_cm);
    const int m = static_cast<int>(QR_cm.size(-2));
    const int n = static_cast<int>(QR_cm.size(-1));
    const int lda = std::max(1, m);
    const auto handle = CUDAContext::getCusolverDnHandle();
    int lwork = 0;
    CUSOLVER_CHECK(Tr::geqrf_bufferSize(handle, m, n, a, lda, &lwork));
    Tensor work = Tensor::empty({std::max(lwork, 1)}, QR_cm.dtype(),
                                QR_cm.device());
    scalar_t* work_ptr = ptr_as<scalar_t>(work);
    Tensor dev_info = Tensor::empty({batch}, DType::Int32, QR_cm.device());
    auto* info_data = dev_info.data_ptr<int32_t>();
    for (int64_t i = 0; i < batch; ++i) {
        CUSOLVER_CHECK(Tr::geqrf(handle, m, n, &a[i * ms], lda,
                                 &tau_ptr[i * tau_stride], work_ptr, lwork,
                                 &info_data[i]));
    }
}

template <typename scalar_t>
void apply_orgqr(Tensor& Q_cm, const Tensor& tau) {
    using Tr = CusolverTraits<scalar_t>;
    if (Q_cm.numel() == 0) return;
    auto* a = ptr_as<scalar_t>(Q_cm);
    const auto* tau_ptr = ptr_as<scalar_t>(tau);
    const int64_t ms = matrix_stride_of(Q_cm);
    const int64_t tau_stride = tau.dim() > 1 ? tau.size(-1) : tau.numel();
    const int64_t batch = batch_count_of(Q_cm);
    const int m = static_cast<int>(Q_cm.size(-2));
    const int n = static_cast<int>(Q_cm.size(-1));
    const int k = static_cast<int>(tau.size(-1));
    const int lda = std::max(1, m);
    const auto handle = CUDAContext::getCusolverDnHandle();
    int lwork = 0;
    CUSOLVER_CHECK(Tr::orgqr_bufferSize(handle, m, n, k, a, lda, tau_ptr, &lwork));
    Tensor work = Tensor::empty({std::max(lwork, 1)}, Q_cm.dtype(),
                                Q_cm.device());
    scalar_t* work_ptr = ptr_as<scalar_t>(work);
    Tensor dev_info = Tensor::empty({batch}, DType::Int32, Q_cm.device());
    auto* info_data = dev_info.data_ptr<int32_t>();
    for (int64_t i = 0; i < batch; ++i) {
        CUSOLVER_CHECK(Tr::orgqr(handle, m, n, k, &a[i * ms], lda,
                                 &tau_ptr[i * tau_stride], work_ptr, lwork,
                                 &info_data[i]));
    }
}

// C <- op(Q) C from the left, or C <- C op(Q) from the right, with Q held
// implicitly by the geqrf output (QR_cm, tau).  Every batch plane of the
// column-major C buffer takes the same reflectors.
template <typename scalar_t>
void apply_ormqr(const Tensor& QR_cm, const Tensor& tau, Tensor& C_cm,
                 bool transpose,
                 cublasSideMode_t side = CUBLAS_SIDE_LEFT) {
    using Tr = CusolverTraits<scalar_t>;
    auto* a = ptr_as<scalar_t>(QR_cm);
    auto* tau_ptr = ptr_as<scalar_t>(tau);
    auto* c = ptr_as<scalar_t>(C_cm);
    const int64_t a_ms = matrix_stride_of(QR_cm);
    const int64_t tau_stride = tau.dim() > 1 ? tau.size(-1) : tau.numel();
    const int64_t c_ms = matrix_stride_of(C_cm);
    const int64_t batch = batch_count_of(C_cm);
    const int m = static_cast<int>(C_cm.size(-2));
    const int n = static_cast<int>(C_cm.size(-1));
    const int k = static_cast<int>(tau.size(-1));
    const int lda = std::max(1, static_cast<int>(QR_cm.size(-2)));
    const int ldc = std::max(1, m);
    const auto handle = CUDAContext::getCusolverDnHandle();
    const cublasOperation_t trans = !transpose
        ? CUBLAS_OP_N
        : (LinalgMath<scalar_t>::is_complex ? CUBLAS_OP_C : CUBLAS_OP_T);
    int lwork = 0;
    CUSOLVER_CHECK(Tr::ormqr_bufferSize(handle, side, trans, m, n, k, a, lda,
                                        tau_ptr, c, ldc, &lwork));
    Tensor work = Tensor::empty({std::max(lwork, 1)}, C_cm.dtype(),
                                C_cm.device());
    scalar_t* work_ptr = ptr_as<scalar_t>(work);
    // The solver only flags an invalid argument in info, and every argument
    // was validated before dispatch, so the flag is never read back; a single
    // device slot receives each call's (ignored) status.
    Tensor dev_info = Tensor::empty({1}, DType::Int32, C_cm.device());
    auto* info_data = dev_info.data_ptr<int32_t>();
    for (int64_t i = 0; i < batch; ++i) {
        CUSOLVER_CHECK(Tr::ormqr(handle, side, trans, m, n, k, &a[i * a_ms], lda,
                                 &tau_ptr[i * tau_stride], &c[i * c_ms], ldc,
                                 work_ptr, lwork, info_data));
    }
}

template <typename scalar_t>
__global__ void triu_extract_kernel(const scalar_t* src, scalar_t* dst,
                                    int64_t ld_src, int64_t rows, int64_t cols,
                                    int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    // dst is column-major: a plane element (row, col) sits at linear offset
    // col * rows + row, so the row is the low-order residue.
    const int64_t b = idx / (rows * cols);
    const int64_t local = idx % (rows * cols);
    const int64_t row = local % rows;
    const int64_t col = local / rows;
    dst[idx] = col >= row ? src[b * ld_src * cols + col * ld_src + row]
                          : LinalgMath<scalar_t>::zero();
}

template <typename scalar_t>
std::tuple<Tensor, Tensor> linalg_qr_kernel_cuda_impl(const Tensor& A,
                                                      const std::string& mode) {
    Tensor QR = clone_batched_column_major(A);
    const int64_t m = A.size(-2);
    const int64_t n = A.size(-1);
    const int64_t k = std::min(m, n);
    const auto batch = batch_shape_of(A);
    const bool reduced = mode != "complete";
    const bool compute_q = mode != "r" && mode != "R";
    Tensor tau = (k > 0 && A.numel() > 0)
                     ? Tensor::empty(cat_batch(batch, {k}), A.dtype(), A.device())
                     : Tensor::zeros(cat_batch(batch, {k}), A.dtype(), A.device());
    if (k > 0 && A.numel() > 0) {
        apply_geqrf<scalar_t>(QR, tau);
    }

    const int64_t qcols = reduced ? k : m;
    const int64_t rrows = reduced ? k : m;
    const int64_t bs = linear_batch_size(batch);

    Tensor Q_out;
    if (!compute_q) {
        Q_out = Tensor::empty({0}, A.dtype(), A.device());
    } else {
        Tensor Q_in = empty_column_major(cat_batch(batch, {m, qcols}),
                                         A.dtype(), A.device());
        if (m > 0 && qcols > 0) {
            const int64_t qr_ms = matrix_stride_of(QR);
            const int64_t copy_cols = std::min(qcols, n);
            if (qcols > n) {
                Q_in.zero_();
            }
            for (int64_t b = 0; b < bs; ++b) {
                CUDA_CHECK(cudaMemcpyAsync(
                    ptr_as<scalar_t>(Q_in) + b * m * qcols,
                    ptr_as<scalar_t>(QR) + b * qr_ms,
                    sizeof(scalar_t) * m * copy_cols,
                    cudaMemcpyDeviceToDevice,
                    getCurrentCUDAStream().stream()));
            }
            if (k > 0) {
                apply_orgqr<scalar_t>(Q_in, tau);
            }
        }
        Q_out = Q_in.contiguous();
    }

    // R: upper triangle of the geqrf buffer.
    Tensor R = empty_column_major(cat_batch(batch, {rrows, n}), A.dtype(),
                                  A.device());
    const int64_t total = bs * rrows * n;
    if (total > 0) {
        triu_extract_kernel<scalar_t><<<static_cast<unsigned>((total + 255) / 256),
                                        256, 0,
                                        getCurrentCUDAStream().stream()>>>(
            ptr_as<scalar_t>(QR), ptr_as<scalar_t>(R), m, rrows, n, total);
    }
    return {Q_out, R.contiguous()};
}

std::tuple<Tensor, Tensor> linalg_qr_kernel_cuda(const Tensor& A,
                                                 const std::string& mode) {
    check_is_matrix(A, "linalg.qr");
    if (mode != "reduced" && mode != "complete" && mode != "r" && mode != "R") {
        TP_THROW(RuntimeError, "linalg.qr: mode '", mode, "' not recognized.");
    }
    return run_real_or_complex(A.dtype(), [&](auto tag) -> std::tuple<Tensor, Tensor> {
        using T = std::remove_pointer_t<decltype(tag)>;
        return linalg_qr_kernel_cuda_impl<T>(A, mode);
    });
}

std::tuple<Tensor, Tensor> linalg_qr_out_kernel_cuda(const Tensor& A,
                                                     const std::string& mode,
                                                     Tensor& Q, Tensor& R) {
    auto result = linalg_qr_kernel_cuda(A, mode);
    write_linalg_output("linalg.qr", std::get<0>(result), Q);
    write_linalg_output("linalg.qr", std::get<1>(result), R);
    return {Q, R};
}

// ------------------------------------------------------- geqrf / ormqr -----
// The packed Householder form of one factorization is shared by both ops: the
// reflectors live below the diagonal of the buffer geqrf writes, the scales
// in tau.  Both run on column-major planes through the device solver, and the
// result is handed back in the plain (row-major) layout the copy contract
// implies.

std::tuple<Tensor, Tensor> geqrf_cuda(const Tensor& self) {
    if (self.dim() < 2) {
        TP_THROW(RuntimeError, "geqrf(): input must have at least 2 dimensions");
    }
    if (self.dtype() != DType::Float32 && self.dtype() != DType::Float64 &&
        self.dtype() != DType::ComplexFloat && self.dtype() != DType::ComplexDouble) {
        TP_THROW(RuntimeError,
                 "geqrf(): only float32/float64/complex64/complex128 matrices are supported on "
                 "the CUDA backend");
    }
    const int64_t m = self.size(-2);
    const int64_t n = self.size(-1);
    const int64_t k = std::min(m, n);
    Tensor tau = Tensor::zeros(cat_batch(batch_shape_of(self), {k}),
                               self.dtype(), self.device());
    Tensor QR = clone_batched_column_major(self);
    if (k == 0) return {QR.contiguous(), tau};
    run_real_or_complex(self.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_geqrf<T>(QR, tau);
    });
    return {QR.contiguous(), tau};
}

Tensor ormqr_cuda(const Tensor& self, const Tensor& tau, const Tensor& other,
                  bool left, bool transpose) {
    if (self.dim() < 2) {
        TP_THROW(RuntimeError, "ormqr(): input must have at least 2 dimensions");
    }
    if (self.dtype() != tau.dtype() || self.dtype() != other.dtype()) {
        TP_THROW(RuntimeError,
                 "ormqr(): self, tau and other must share the same dtype");
    }
    if (self.dtype() != DType::Float32 && self.dtype() != DType::Float64 &&
        self.dtype() != DType::ComplexFloat && self.dtype() != DType::ComplexDouble) {
        TP_THROW(RuntimeError,
                 "ormqr(): only float32/float64/complex64/complex128 reflectors are supported "
                 "on the CUDA backend");
    }
    const int64_t m = self.size(-2);
    const int64_t cols = self.size(-1);
    const int64_t q = left ? other.size(-2) : other.size(-1);
    if (q != m) {
        TP_THROW(RuntimeError,
                 "ormqr(): reflector matrix and other disagree on the matched "
                 "dimension: got ", m, " vs ", q);
    }
    // The packed buffer always carries min(rows, cols) reflectors, however many
    // columns the factorization kept.
    const int64_t k = tau.size(-1);
    if (k != std::min(m, cols)) {
        TP_THROW(RuntimeError,
                 "ormqr(): tau must hold one scale per reflector, expected ",
                 std::min(m, cols), " but got ", k);
    }
    if (self.dim() - tau.dim() != 1) {
        TP_THROW(RuntimeError,
                 "ormqr(): tau must have exactly one dimension less than the "
                 "reflector matrix, got ", tau.dim(), " and ", self.dim());
    }
    if (self.dim() != other.dim()) {
        TP_THROW(RuntimeError,
                 "ormqr(): reflector matrix and other must have the same rank, "
                 "got ", self.dim(), " and ", other.dim());
    }
    const auto batch = batch_shape_of(self);
    if (self.dim() > 2) {
        const Size t_shape = tau.shape();
        const std::vector<int64_t> tau_batch(t_shape.begin(), t_shape.end() - 1);
        const auto other_batch = batch_shape_of(other);
        if (tau_batch != batch) {
            TP_THROW(RuntimeError,
                     "ormqr(): tau must carry the same batch extents as the "
                     "reflector matrix");
        }
        if (other_batch != batch) {
            TP_THROW(RuntimeError,
                     "ormqr(): other must carry the same batch extents as the "
                     "reflector matrix");
        }
    }
    if (k == 0 || q == 0) return other.clone();
    Tensor tau_c = tau.contiguous();
    const Tensor QR = clone_batched_column_major(self);
    // The solver writes into a column-major plane; that plane is already the
    // batched-column-major view the result is returned in, so no row-major
    // conversion pass is needed on the way out.
    if (left) {
        Tensor C = clone_batched_column_major(other);
        run_real_or_complex(self.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            apply_ormqr<T>(QR, tau_c, C, transpose);
        });
        return C;
    }
    // From the right the reflectors act on the columns of `other`, which is
    // exactly the side the solver applies them to when told so; no transposed
    // staging copy is needed.
    Tensor C = clone_batched_column_major(other);
    run_real_or_complex(self.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_ormqr<T>(QR, tau_c, C, transpose, CUBLAS_SIDE_RIGHT);
    });
    return C;
}

std::tuple<Tensor, Tensor> linalg_polar_kernel_cuda(const Tensor& A) {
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

std::tuple<Tensor, Tensor> linalg_polar_out_kernel_cuda(const Tensor& A,
                                                        Tensor& U, Tensor& H) {
    auto result = linalg_polar_kernel_cuda(A);
    write_linalg_output("linalg.polar", std::get<0>(result), U);
    write_linalg_output("linalg.polar", std::get<1>(result), H);
    return {U, H};
}

Tensor linalg_householder_product_kernel_cuda(const Tensor& input, const Tensor& tau) {
    const char* api = "linalg.householder_product";
    check_is_matrix(input, api);
    if (input.size(-2) < input.size(-1)) {
        TP_THROW(RuntimeError, api, ": If input has size (..., m, n), "
                                    "n must be less than or equal to m, but got n = ",
                 input.size(-1), " and m = ", input.size(-2));
    }
    if (tau.dim() < 1 || tau.size(-1) != std::min(input.size(-2), input.size(-1))) {
        TP_THROW(RuntimeError, api,
                 ": If tau has size (..., k), then when input has size (..., m, n) "
                 "we require k == min(m, n)");
    }
    if (tau.dtype() != input.dtype()) {
        TP_THROW(RuntimeError, api, ": input and tau must have the same dtype");
    }
    Tensor result = clone_batched_column_major(input);
    run_real_or_complex(input.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        apply_orgqr<T>(result, tau);
    });
    return result.contiguous();
}

Tensor& linalg_householder_product_out_kernel_cuda(const Tensor& input,
                                                   const Tensor& tau,
                                                   Tensor& out) {
    write_linalg_output("linalg.householder_product",
                        linalg_householder_product_kernel_cuda(input, tau), out);
    return out;
}

// --------------------------------------------------------------- syevj ----

template <typename scalar_t>
void apply_syevd(const Tensor& values, const Tensor& vectors,
                 const Tensor& infos, bool upper,
                 bool compute_eigenvectors) {
    using Tr = CusolverTraits<scalar_t>;
    using real_t = typename Tr::real_t;
    const int n = static_cast<int>(vectors.size(-1));
    const int lda = std::max(1, n);
    const int64_t batch = batch_count_of(vectors);
    const int64_t ms = matrix_stride_of(vectors);
    auto* vectors_data = ptr_as<scalar_t>(vectors);
    auto* values_data = values.data_ptr<real_t>();
    auto* infos_data = infos.data_ptr<int32_t>();
    const auto handle = CUDAContext::getCusolverDnHandle();
    const char uplo = upper ? 'U' : 'L';
    const cusolverEigMode_t jobz =
            compute_eigenvectors ? CUSOLVER_EIG_MODE_VECTOR
                                  : CUSOLVER_EIG_MODE_NOVECTOR;
    int lwork = 0;
    CUSOLVER_CHECK(Tr::syevd_bufferSize(
            handle, jobz, uplo, n, vectors_data, lda, values_data, &lwork));
    Tensor work = Tensor::empty({std::max(lwork, 1)}, vectors.dtype(),
                                 vectors.device());
    auto* work_data = ptr_as<scalar_t>(work);
    for (int64_t i = 0; i < batch; ++i) {
        CUSOLVER_CHECK(Tr::syevd(
                handle, jobz, uplo, n, vectors_data + i * ms, lda,
                values_data + i * n, work_data, lwork, infos_data + i));
    }
}

template <typename scalar_t>
void apply_syevj_batched(const Tensor& values, const Tensor& vectors,
                         const Tensor& infos, bool upper,
                         bool compute_eigenvectors) {
    using Tr = CusolverTraits<scalar_t>;
    using real_t = typename Tr::real_t;
    const int n = static_cast<int>(vectors.size(-1));
    const int lda = std::max(1, n);
    const int batch = static_cast<int>(batch_count_of(vectors));
    auto* vectors_data = ptr_as<scalar_t>(vectors);
    auto* values_data = values.data_ptr<real_t>();
    auto* infos_data = infos.data_ptr<int32_t>();
    const auto handle = CUDAContext::getCusolverDnHandle();
    const cublasFillMode_t uplo = upper ? CUBLAS_FILL_MODE_UPPER
                                        : CUBLAS_FILL_MODE_LOWER;
    const cusolverEigMode_t jobz =
            compute_eigenvectors ? CUSOLVER_EIG_MODE_VECTOR
                                  : CUSOLVER_EIG_MODE_NOVECTOR;

    syevjInfo_t params = nullptr;
    CUSOLVER_CHECK(cusolverDnCreateSyevjInfo(&params));
    CUSOLVER_CHECK(cusolverDnXsyevjSetSortEig(params, 1));

    int lwork = 0;
    CUSOLVER_CHECK(Tr::syevj_bufferSize(
            handle, jobz, uplo, n, vectors_data, lda, values_data, &lwork,
            params, batch));
    Tensor work = Tensor::empty({std::max(lwork, 1)}, vectors.dtype(),
                                 vectors.device());
    auto* work_data = ptr_as<scalar_t>(work);
    CUSOLVER_CHECK(Tr::syevj(
            handle, jobz, uplo, n, vectors_data, lda, values_data, work_data,
            lwork, infos_data, params, batch));
    CUSOLVER_CHECK(cusolverDnDestroySyevjInfo(params));
}

// 64-bit batched driver: same Jacobi semantics as the legacy syevjBatched,
// but computes through the typed-params entry point that the current
// cuSOLVER optimizes for large batches.  A solver implementation without that
// entry point keeps the syevjBatched path below.
#if !defined(USE_ROCM) && !defined(USE_COREX) && defined(CUSOLVER_VERSION) && CUSOLVER_VERSION >= 11701
#define TP_HAS_XSYEV_BATCHED
template <typename scalar_t>
void apply_xsyev_batched(const Tensor& values, const Tensor& vectors,
                         const Tensor& infos, bool upper,
                         bool compute_eigenvectors) {
    const int n = static_cast<int>(vectors.size(-1));
    const int lda = std::max(1, n);
    const int64_t batch = static_cast<int64_t>(batch_count_of(vectors));
    auto* vectors_data = vectors.data_ptr<scalar_t>();
    auto* values_data = values.data_ptr<scalar_t>();
    auto* infos_data = infos.data_ptr<int32_t>();
    const auto handle = CUDAContext::getCusolverDnHandle();
    const cublasFillMode_t uplo = upper ? CUBLAS_FILL_MODE_UPPER
                                        : CUBLAS_FILL_MODE_LOWER;
    const cusolverEigMode_t jobz =
            compute_eigenvectors ? CUSOLVER_EIG_MODE_VECTOR
                                  : CUSOLVER_EIG_MODE_NOVECTOR;
    const cudaDataType dtype = std::is_same_v<scalar_t, float>
            ? CUDA_R_32F : CUDA_R_64F;

    cusolverDnParams_t params = nullptr;
    CUSOLVER_CHECK(cusolverDnCreateParams(&params));
    size_t ws_dev = 0, ws_host = 0;
    CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(
            handle, params, jobz, uplo, n, dtype, vectors_data, lda, dtype,
            values_data, dtype, &ws_dev, &ws_host, batch));
    Tensor work = Tensor::empty(
            {static_cast<int64_t>((ws_dev + sizeof(scalar_t) - 1) / sizeof(scalar_t) + 1)},
            vectors.dtype(), vectors.device());
    std::vector<char> work_host(ws_host);
    CUSOLVER_CHECK(cusolverDnXsyevBatched(
            handle, params, jobz, uplo, n, dtype, vectors_data, lda, dtype,
            values_data, dtype, work.data_ptr<scalar_t>(), ws_dev,
            work_host.data(), ws_host, infos_data, batch));
    CUSOLVER_CHECK(cusolverDnDestroyParams(params));
}
#endif

std::tuple<Tensor, Tensor> eigh_impl_cuda(const Tensor& A, bool upper,
                                          bool compute_eigenvectors) {
    square_check_inputs(A, "linalg.eigh");
    const auto batch = batch_shape_of(A);
    const int64_t n = A.size(-1);
    const DType val_dtype = real_dtype_of(A.dtype());
    if (A.numel() == 0) {
        Tensor values = Tensor::empty(cat_batch(batch, {n}), val_dtype,
                                      A.device());
        Tensor vectors = compute_eigenvectors
                ? Tensor::empty(cat_batch(batch, {n, n}), A.dtype(), A.device())
                : Tensor::empty({0}, A.dtype(), A.device());
        return {values, vectors};
    }
    Tensor vectors = clone_batched_column_major(A);
    Tensor values = Tensor::empty(cat_batch(batch, {n}), val_dtype, A.device());
    Tensor info = Tensor::zeros(batch, DType::Int32, A.device());
    const int64_t bs = batch_count_of(vectors);
    run_real_or_complex(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        if constexpr (LinalgMath<T>::is_complex) {
            if (bs > 1 && n <= 32) {
                apply_syevj_batched<T>(values, vectors, info, upper,
                                       compute_eigenvectors);
            } else {
                apply_syevd<T>(values, vectors, info, upper,
                               compute_eigenvectors);
            }
        } else {
#ifndef TP_HAS_XSYEV_BATCHED
            apply_syevj_batched<T>(values, vectors, info, upper,
                                   compute_eigenvectors);
#else
            apply_xsyev_batched<T>(values, vectors, info, upper,
                                   compute_eigenvectors);
#endif
        }
    });
    check_infos(info, "linalg.eigh", A.dim() == 2);
    return {values.contiguous(),
            compute_eigenvectors ? vectors.contiguous()
                                 : Tensor::empty({0}, A.dtype(), A.device())};
}

std::tuple<Tensor, Tensor> linalg_eigh_internal_kernel_cuda(
        const Tensor& A, const std::string& UPLO, bool compute_v) {
    if (UPLO != "U" && UPLO != "L") {
        TP_THROW(RuntimeError, "linalg.eigh: UPLO argument must be 'U' or 'L', got ", UPLO);
    }
    return eigh_impl_cuda(A, UPLO == "U", compute_v);
}

std::tuple<Tensor, Tensor> linalg_eigh_internal_out_kernel_cuda(
        const Tensor& A, const std::string& UPLO, bool compute_v, Tensor& values,
        Tensor& vectors) {
    auto result = linalg_eigh_internal_kernel_cuda(A, UPLO, compute_v);
    write_linalg_output("linalg.eigh", std::get<0>(result), values);
    write_linalg_output("linalg.eigh", std::get<1>(result), vectors);
    return {values, vectors};
}

std::tuple<Tensor, Tensor> linalg_eigh_eigvals_out_kernel_cuda(
        const Tensor& A, const std::string& UPLO, Tensor& values, Tensor& vectors) {
    return linalg_eigh_internal_out_kernel_cuda(A, UPLO, true, values, vectors);
}

Tensor& linalg_eigvalsh_out_kernel_cuda(const Tensor& A, const std::string& UPLO,
                                        Tensor& out) {
    auto result = linalg_eigh_internal_kernel_cuda(A, UPLO, false);
    write_linalg_output("linalg.eigvalsh", std::get<0>(result), out);
    return out;
}

// ---------------------------------------------------- triangular solve -----

Tensor linalg_solve_triangular_kernel_cuda(const Tensor& A, const Tensor& B,
                                           bool upper, bool left, bool unitriangular) {
    const char* api = "linalg.solve_triangular";
    check_is_matrix(A, api, "A");
    check_is_matrix(B, api, "B");
    const auto batch = broadcast_batch(A, B);
    const int64_t bs = linear_batch_size(batch);
    const int m_rows = static_cast<int>(B.size(-2));
    const int n_cols = static_cast<int>(B.size(-1));
    const int k_dim = static_cast<int>(A.size(-2));
    // Row-major fast paths avoiding full column-major copies of A:
    //   - left=false (X A = B <=> A^T X^T = B^T): both A and B stay row-major
    //     using SIDE_LEFT, flipped uplo, and OP_N (no A copy, no B transpose).
    //   - left=true  (A X = B): keep SIDE_LEFT (cuBLAS strsm runs faster on
    //     SIDE_LEFT than SIDE_RIGHT) and pass row-major A directly as A^T with
    //     flipped uplo and OP_T (skips allocating and transposing A).
    // Both use non-conjugating flags, so they hold for real and complex dtypes.
    const bool a_rm =
        A.stride(-1) == 1 && A.stride(-2) >= k_dim &&
        ((bs == 1) ||
         (batch_shape_of(A) == batch && A.is_contiguous()) ||
         (batch_count_of(A) == 1 && A.is_contiguous()));
    const bool b_rm =
        ((bs == 1) && B.stride(-1) == 1 && B.stride(-2) >= n_cols) ||
        (B.stride(-1) == 1 && batch_shape_of(B) == batch && B.is_contiguous());
    if (a_rm && !left && b_rm && m_rows > 0 && n_cols > 0 && k_dim > 0) {
        Tensor B_rm = expand_to_batch(B, batch).clone(
            static_cast<int64_t>(MemoryFormat::Contiguous));
        Tensor A_use = A;
        const bool a_bcast = (bs > 1 && batch_count_of(A_use) == 1);
        run_real_or_complex(A.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            using Tr = CusolverTraits<T>;
            const auto* a = ptr_as<T>(A_use);
            auto* b = ptr_as<T>(B_rm);
            const cublasFillMode_t uplo =
                upper ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
            const cublasDiagType_t diag =
                unitriangular ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
            const int lda = std::max<int>(1, static_cast<int>(A_use.stride(-2)));
            const int ldb = std::max<int>(1, n_cols);
            const T alpha = LinalgMath<T>::one();
            const int64_t a_ms = a_bcast ? 0 : matrix_stride_of(A_use);
            const int64_t b_ms = matrix_stride_of(B_rm);
            const auto handle = CUDAContext::getCublasHandle();
            if (bs > 1 && bs <= INT_MAX) {
                Tensor ptrs = Tensor::empty({2 * bs}, DType::Int64, A.device());
                auto** a_ptrs = reinterpret_cast<const T**>(ptrs.data_ptr());
                auto** b_ptrs = reinterpret_cast<T**>(ptrs.data_ptr()) + bs;
                fill_strided_ptrs_pair_kernel<T>
                    <<<static_cast<unsigned>((bs + 255) / 256), 256, 0,
                       getCurrentCUDAStream().stream()>>>(
                        a_ptrs, a, a_ms, b_ptrs, b, b_ms, bs);
                CUBLAS_CHECK(Tr::trsm_batched(handle, CUBLAS_SIDE_LEFT, uplo,
                                              CUBLAS_OP_N, diag, n_cols, m_rows,
                                              &alpha, a_ptrs, lda, b_ptrs, ldb,
                                              static_cast<int>(bs)));
            } else {
                for (int64_t i = 0; i < bs; ++i) {
                    CUBLAS_CHECK(Tr::trsm(handle, CUBLAS_SIDE_LEFT, uplo,
                                          CUBLAS_OP_N, diag, n_cols, m_rows,
                                          &alpha, &a[i * a_ms], lda,
                                          &b[i * b_ms], ldb));
                }
            }
        });
        return B_rm;
    }
    if (a_rm && left && m_rows > 0 && n_cols > 0 && k_dim > 0) {
        Tensor B_cm = clone_batched_column_major(expand_to_batch(B, batch));
        Tensor A_use = A;
        const bool a_bcast = (bs > 1 && batch_count_of(A_use) == 1);
        run_real_or_complex(A.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            using Tr = CusolverTraits<T>;
            const auto* a = ptr_as<T>(A_use);
            auto* b = ptr_as<T>(B_cm);
            const cublasFillMode_t uplo =
                upper ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
            const cublasDiagType_t diag =
                unitriangular ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
            const int lda = std::max<int>(1, static_cast<int>(A_use.stride(-2)));
            const int ldb = std::max<int>(1, m_rows);
            const T alpha = LinalgMath<T>::one();
            const int64_t a_ms = a_bcast ? 0 : matrix_stride_of(A_use);
            const int64_t b_ms = matrix_stride_of(B_cm);
            const auto handle = CUDAContext::getCublasHandle();
            if (bs > 1 && bs <= INT_MAX) {
                Tensor ptrs = Tensor::empty({2 * bs}, DType::Int64, A.device());
                auto** a_ptrs = reinterpret_cast<const T**>(ptrs.data_ptr());
                auto** b_ptrs = reinterpret_cast<T**>(ptrs.data_ptr()) + bs;
                fill_strided_ptrs_pair_kernel<T>
                    <<<static_cast<unsigned>((bs + 255) / 256), 256, 0,
                       getCurrentCUDAStream().stream()>>>(
                        a_ptrs, a, a_ms, b_ptrs, b, b_ms, bs);
                CUBLAS_CHECK(Tr::trsm_batched(handle, CUBLAS_SIDE_LEFT, uplo,
                                              CUBLAS_OP_T, diag, m_rows, n_cols,
                                              &alpha, a_ptrs, lda, b_ptrs, ldb,
                                              static_cast<int>(bs)));
            } else {
                for (int64_t i = 0; i < bs; ++i) {
                    CUBLAS_CHECK(Tr::trsm(handle, CUBLAS_SIDE_LEFT, uplo,
                                          CUBLAS_OP_T, diag, m_rows, n_cols,
                                          &alpha, &a[i * a_ms], lda,
                                          &b[i * b_ms], ldb));
                }
            }
        });
        return B_cm.contiguous();
    }
    Tensor B_cm = clone_batched_column_major(expand_to_batch(B, batch));
    Tensor A_cm = clone_batched_column_major(expand_to_batch(A, batch));
    run_real_or_complex(A.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        using Tr = CusolverTraits<T>;
        auto* a = ptr_as<T>(A_cm);
        auto* b = ptr_as<T>(B_cm);
        const cublasSideMode_t side = left ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT;
        const cublasFillMode_t uplo = upper ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
        const cublasDiagType_t diag =
            unitriangular ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
        const int m = static_cast<int>(B.size(-2));
        const int n = static_cast<int>(B.size(-1));
        const int lda = std::max<int>(1, static_cast<int>(A.size(-2)));
        const int ldb = std::max(1, m);
        const T alpha = LinalgMath<T>::one();
        const int64_t a_ms = matrix_stride_of(A_cm);
        const int64_t b_ms = matrix_stride_of(B_cm);
        const auto handle = CUDAContext::getCublasHandle();
        if (bs > 1 && bs <= INT_MAX) {
            Tensor ptrs = Tensor::empty({2 * bs}, DType::Int64, A.device());
            auto** a_ptrs = reinterpret_cast<const T**>(ptrs.data_ptr());
            auto** b_ptrs = reinterpret_cast<T**>(ptrs.data_ptr()) + bs;
            fill_strided_ptrs_pair_kernel<T>
                <<<static_cast<unsigned>((bs + 255) / 256), 256, 0,
                   getCurrentCUDAStream().stream()>>>(
                    a_ptrs, a, a_ms, b_ptrs, b, b_ms, bs);
            CUBLAS_CHECK(Tr::trsm_batched(handle, side, uplo, CUBLAS_OP_N, diag,
                                          m, n, &alpha, a_ptrs, lda, b_ptrs, ldb,
                                          static_cast<int>(bs)));
        } else {
            for (int64_t i = 0; i < bs; ++i) {
                CUBLAS_CHECK(Tr::trsm(handle, side, uplo, CUBLAS_OP_N, diag,
                                      m, n, &alpha, &a[i * a_ms], lda,
                                      &b[i * b_ms], ldb));
            }
        }
    });
    return B_cm.contiguous();
}

// ----------------------------------------------------- cholesky solve -----

Tensor cholesky_solve_kernel_cuda(const Tensor& self, const Tensor& input2,
                                  bool upper) {
    const char* api = "cholesky_solve";
    check_is_matrix(self, api, "self");
    square_check_inputs(input2, api, "input2");
    if (self.dtype() != input2.dtype()) {
        TP_THROW(RuntimeError, api, ": Expected self and input2 to have the same "
                 "dtype, but found self of type ", scalarTypeName(self.dtype()),
                 " and input2 of type ", scalarTypeName(input2.dtype()),
                 " instead.");
    }
    if (self.size(-2) != input2.size(-1)) {
        TP_THROW(RuntimeError, api, ": input2.size(-1) must equal self.size(-2), "
                 "got ", input2.size(-1), " and ", self.size(-2));
    }
    // Both operands broadcast to one batch; the solver consumes the
    // column-major planes and writes the solution over the right-hand side.
    const auto batch = broadcast_batch(self, input2);
    Tensor B_cm = clone_batched_column_major(expand_to_batch(self, batch));
    Tensor A_cm = clone_batched_column_major(expand_to_batch(input2, batch));
    const int64_t bs = linear_batch_size(batch);
    const int n = static_cast<int>(input2.size(-1));
    const int nrhs = static_cast<int>(self.size(-1));
    const int lda = std::max(1, static_cast<int>(input2.size(-2)));
    const int ldb = std::max(1, static_cast<int>(self.size(-2)));
    const cublasFillMode_t uplo =
        upper ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    run_real_or_complex(self.dtype(), [&](auto tag) {
        using T = std::remove_pointer_t<decltype(tag)>;
        using Tr = CusolverTraits<T>;
        auto* a = ptr_as<T>(A_cm);
        auto* b = ptr_as<T>(B_cm);
        const int64_t a_ms = matrix_stride_of(A_cm);
        const int64_t b_ms = matrix_stride_of(B_cm);
        const auto handle = CUDAContext::getCusolverDnHandle();
        // info only flags an invalid argument, which the validation above has
        // already ruled out, so the status is never read back.
        Tensor info = Tensor::empty({1}, DType::Int32, self.device());
        int32_t* info_data = info.data_ptr<int32_t>();
        for (int64_t i = 0; i < bs; ++i) {
            CUSOLVER_CHECK(Tr::potrs(handle, uplo, n, nrhs, &a[i * a_ms], lda,
                                     &b[i * b_ms], ldb, info_data));
        }
    });
    return B_cm.contiguous();
}

// ------------------------------------------------------------------ lstsq --

// Squares and sums the trailing rows of the column-major working RHS. After
// the QR solve those rows hold Q^H B below the solution block, i.e. the
// residual vector of every right-hand side.
template <typename scalar_t>
__global__ void lstsq_residual_kernel(
    const scalar_t* b_cm, typename LinalgMath<scalar_t>::real_t* res,
    int64_t ldb, int64_t nrhs, int64_t row_begin, int64_t row_end,
    int64_t count) {
    using M = LinalgMath<scalar_t>;
    using real_t = typename M::real_t;
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int64_t i = idx / nrhs;
    const int64_t col = idx % nrhs;
    const scalar_t* column = b_cm + i * ldb * nrhs + col * ldb;
    real_t acc = real_t(0);
    for (int64_t r = row_begin; r < row_end; ++r) acc += M::abs2(column[r]);
    res[idx] = acc;
}

std::tuple<Tensor, Tensor, Tensor, Tensor> linalg_lstsq_kernel_cuda(
        const Tensor& A, const Tensor& B, std::optional<double> rcond,
        const std::optional<std::string>& driver_opt) {
    (void)rcond;  // the QR driver assumes full column rank, so no cutoff
    const char* api = "linalg.lstsq";
    const std::string driver = driver_opt.value_or("gels");
    if (driver != "gels") {
        TP_THROW(NotImplementedError, api, ": driver '", driver,
                 "' is not supported on CUDA; only 'gels' is implemented");
    }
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

    const int64_t m = A.size(-2);
    const int64_t n = A.size(-1);
    const auto batch = broadcast_batch(A, B_2d);
    const int64_t nrhs = B_2d.size(-1);
    const int64_t ldb = std::max<int64_t>({int64_t{1}, m, n});
    const int64_t bs = linear_batch_size(batch);

    // The RHS lives in a column-major working buffer with max(m, n) rows: the
    // strided copy fills the first m rows, a tall system later overwrites rows
    // n..m-1 with the residual vectors, and a wide one zeroes its tail so the
    // free components of Z vanish before Q multiplies back onto it.
    Tensor B_cm = empty_column_major(cat_batch(batch, {ldb, nrhs}),
                                     B.dtype(), B.device());
    B_cm.slice(-2, 0, m).copy_(expand_to_batch(B_2d, batch));

    if (m > 0 && n > 0 && nrhs > 0) {
        run_real_or_complex(B.dtype(), [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            using Tr = CusolverTraits<T>;
            const T alpha = LinalgMath<T>::one();
            const auto handle = CUDAContext::getCublasHandle();
            if (m >= n) {
                Tensor A_cm =
                    clone_batched_column_major(expand_to_batch(A, batch));
                Tensor tau = Tensor::zeros(cat_batch(batch, {n}), A.dtype(),
                                           A.device());
                apply_geqrf<T>(A_cm, tau);
                // B <- Q^H B over all m rows, then R X = Y on the leading n
                // rows leaves the residual vectors in rows n..m-1.
                apply_ormqr<T>(A_cm, tau, B_cm, true);
                for (int64_t i = 0; i < bs; ++i) {
                    CUBLAS_CHECK(Tr::trsm(
                        handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                        CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                        static_cast<int>(n), static_cast<int>(nrhs), &alpha,
                        ptr_as<T>(A_cm) + i * matrix_stride_of(A_cm),
                        static_cast<int>(m),
                        ptr_as<T>(B_cm) + i * ldb * nrhs,
                        static_cast<int>(ldb)));
                }
            } else {
                // Wide system: factor A^H = Q R, solve R^H Z = B into the
                // first m rows (the zero tail completes Z), then X = Q Z.
                Tensor Ah_cm =
                    clone_batched_column_major(expand_to_batch(A, batch).mH());
                Tensor tau = Tensor::zeros(cat_batch(batch, {m}), A.dtype(),
                                           A.device());
                apply_geqrf<T>(Ah_cm, tau);
                const cublasOperation_t rh_op =
                    LinalgMath<T>::is_complex ? CUBLAS_OP_C : CUBLAS_OP_T;
                for (int64_t i = 0; i < bs; ++i) {
                    CUBLAS_CHECK(Tr::trsm(
                        handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                        rh_op, CUBLAS_DIAG_NON_UNIT,
                        static_cast<int>(m), static_cast<int>(nrhs), &alpha,
                        ptr_as<T>(Ah_cm) + i * matrix_stride_of(Ah_cm),
                        static_cast<int>(n),
                        ptr_as<T>(B_cm) + i * ldb * nrhs,
                        static_cast<int>(ldb)));
                }
                // The untouched tail rows hold the free components of Z;
                // zero them so Q multiplies onto the exact minimizer.
                B_cm.slice(-2, m, n).zero_();
                apply_ormqr<T>(Ah_cm, tau, B_cm, false);
            }
        });
    }

    Tensor solution = B_cm.contiguous().slice(-2, 0, n).contiguous();
    if (vector_case) solution = solution.squeeze(-1);

    const DType res_dtype = real_dtype_of(B.dtype());
    Tensor residuals;
    if (m > n) {
        residuals = Tensor::empty(cat_batch(batch, {nrhs}), res_dtype, B.device());
        const int64_t count = bs * nrhs;
        if (count > 0) {
            run_real_or_complex(B.dtype(), [&](auto tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                using real_t = typename LinalgMath<T>::real_t;
                const int block = 256;
                const int grid =
                    static_cast<int>((count + block - 1) / block);
                lstsq_residual_kernel<T><<<grid, block, 0,
                                           getCurrentCUDAStream().stream()>>>(
                    ptr_as<T>(B_cm), residuals.data_ptr<real_t>(), ldb, nrhs, n,
                    m, count);
            });
        }
    } else {
        residuals = Tensor::empty({0}, res_dtype, B.device());
    }
    // The QR driver assumes full rank: no per-batch rank and no singular
    // values are reported.
    Tensor rank = Tensor::empty({0}, DType::Int64, B.device());
    Tensor singular_values =
        Tensor::empty({0}, res_dtype, B.device());
    return {solution, residuals, rank, singular_values};
}

// -------------------------------------------------------- lu with unpack ---

// A = P L U for any m x n matrix: the packed factorization unpacked on the
// device into its permutation and its two triangles.
std::tuple<Tensor, Tensor, Tensor> linalg_lu_kernel_cuda(const Tensor& A, bool pivot) {
    (void)pivot;
    check_is_matrix(A, "linalg.lu");
    auto [LU, pivots, info] = lu_factor_ex_cuda_impl(A, false);
    (void)info;
    // The square unpack kernel reads a row-major plane.
    if (A.dim() == 2 && A.size(-2) == A.size(-1)) LU = LU.contiguous();
    return ops::lu_unpack(LU, pivots, true, true);
}

// ------------------------------------------------------- eig (no MAGMA) ----

[[noreturn]] void throw_no_magma(const char* api) {
    TP_THROW(RuntimeError, "Calling ", api,
             " on a CUDA tensor requires MAGMA support. "
             "Please move the tensor to the CPU.");
}

std::tuple<Tensor, Tensor> linalg_eig_kernel_cuda(const Tensor& A) {
    if (complex_linalg(A.dtype())) {
        const Device dev = A.device();
        auto values = ops::linalg_eig(stage_on_cpu(A));
        return {back_to_device(std::get<0>(values), dev),
                back_to_device(std::get<1>(values), dev)};
    }

    square_check_inputs(A, "linalg.eig");
    throw_no_magma("linalg.eig");
}

Tensor linalg_eigvals_kernel_cuda(const Tensor& A) {
    if (complex_linalg(A.dtype())) {
        const Device dev = A.device();
        return back_to_device(ops::linalg_eigvals(stage_on_cpu(A)), dev);
    }

    square_check_inputs(A, "linalg.eigvals");
    throw_no_magma("linalg.eigvals");
}

std::tuple<Tensor, Tensor> linalg_eig_out_kernel_cuda(const Tensor& A,
                                                      Tensor& values,
                                                      Tensor& vectors) {
    auto result = linalg_eig_kernel_cuda(A);
    write_linalg_output("linalg.eig", std::get<0>(result), values);
    write_linalg_output("linalg.eig", std::get<1>(result), vectors);
    return {values, vectors};
}

Tensor& linalg_eigvals_out_kernel_cuda(const Tensor& A, Tensor& values) {
    write_linalg_output("linalg.eigvals", linalg_eigvals_kernel_cuda(A), values);
    return values;
}

// --------------------------------------------------------------- diagonal --

template <typename scalar_t>
__global__ void diagonal_gather_kernel(
    const scalar_t* src, scalar_t* dst, int64_t total, int64_t diag_len,
    int64_t outer, int64_t s_outer, int64_t s1, int64_t s2, int64_t base_off1,
    int64_t base_off2) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t t = idx % diag_len;
    const int64_t o = idx / diag_len;
    dst[idx] = src[o * s_outer + base_off1 + t * s1 + base_off2 + t * s2];
}

Tensor linalg_diagonal_kernel_cuda(const Tensor& A, int64_t offset, int64_t dim1,
                                   int64_t dim2) {
    const char* api = "linalg.diagonal";
    check_is_matrix(A, api);
    const int64_t ndim = A.dim();
    const auto norm_dim = [&](int64_t d) {
        const int64_t r = d < 0 ? d + ndim : d;
        if (r < 0 || r >= ndim) {
            TP_THROW(RuntimeError, "Dimension out of range");
        }
        return r;
    };
    dim1 = norm_dim(dim1);
    dim2 = norm_dim(dim2);
    if (dim1 == dim2) {
        TP_THROW(RuntimeError, api, ": dimension 1 and dimension 2 cannot be equal");
    }
    // Pure view: diagonal selects one strided line, so as_strided carries
    // all the information and no gather copy is needed.
    const int64_t d1 = A.size(dim1);
    const int64_t d2 = A.size(dim2);
    std::vector<int64_t> out_shape;
    std::vector<int64_t> out_strides;
    const auto a_strides = A.strides();
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim1 || i == dim2) continue;
        out_shape.push_back(A.size(i));
        out_strides.push_back(a_strides[i]);
    }
    const int64_t diag_len =
        offset >= 0 ? std::max<int64_t>(std::min(d1, d2 - offset), 0)
                    : std::max<int64_t>(std::min(d1 + offset, d2), 0);
    out_shape.push_back(diag_len);
    out_strides.push_back(a_strides[dim1] + a_strides[dim2]);
    const int64_t storage_offset =
        offset >= 0 ? offset * a_strides[dim2] : -offset * a_strides[dim1];
    return A.as_strided(out_shape, out_strides, storage_offset);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, LinalgKernels) {
    m.impl("_linalg_check_errors", linalg_check_errors_kernel);
    m.impl("linalg_cholesky_ex", linalg_cholesky_ex_kernel_cuda);
    m.impl("linalg_inv_ex", linalg_inv_ex_kernel_cuda);
    m.impl("_linalg_det", linalg_det_internal_kernel_cuda);
    m.impl("_linalg_det.result", linalg_det_internal_out_kernel_cuda);
    m.impl("_linalg_slogdet", linalg_slogdet_internal_kernel_cuda);
    m.impl("_linalg_slogdet.sign", linalg_slogdet_internal_out_kernel_cuda);
    m.impl("_linalg_solve_ex", linalg_solve_ex_internal_kernel_cuda);
    m.impl("_linalg_solve_ex.result", linalg_solve_ex_internal_out_kernel_cuda);
    m.impl("linalg_lu_factor_ex", linalg_lu_factor_ex_kernel_cuda);
    m.impl("linalg_lu", linalg_lu_kernel_cuda);
    m.impl("linalg_lu_solve", linalg_lu_solve_kernel_cuda);
    m.impl("linalg_solve_triangular", linalg_solve_triangular_kernel_cuda);
    m.impl("cholesky_solve", cholesky_solve_kernel_cuda);
    m.impl("_linalg_eigh", linalg_eigh_internal_kernel_cuda);
    m.impl("_linalg_eigh.eigenvalues", linalg_eigh_internal_out_kernel_cuda);
    m.impl("linalg_eigh.eigvals", linalg_eigh_eigvals_out_kernel_cuda);
    m.impl("linalg_eigvalsh.out", linalg_eigvalsh_out_kernel_cuda);
    m.impl("linalg_eig", linalg_eig_kernel_cuda);
    m.impl("linalg_eig.out", linalg_eig_out_kernel_cuda);
    m.impl("_linalg_eigvals", linalg_eigvals_kernel_cuda);
    m.impl("linalg_eigvals.out", linalg_eigvals_out_kernel_cuda);
    m.impl("linalg_polar", linalg_polar_kernel_cuda);
    m.impl("linalg_polar.out", linalg_polar_out_kernel_cuda);
    m.impl("linalg_lstsq", linalg_lstsq_kernel_cuda);
    m.impl("linalg_qr", linalg_qr_kernel_cuda);
    m.impl("linalg_qr.out", linalg_qr_out_kernel_cuda);
    m.impl("geqrf", geqrf_cuda);
    m.impl("ormqr", ormqr_cuda);
    m.impl("linalg_householder_product", linalg_householder_product_kernel_cuda);
    m.impl("linalg_householder_product.out", linalg_householder_product_out_kernel_cuda);
    m.impl("linalg_diagonal", linalg_diagonal_kernel_cuda);
}

namespace {


// ---------------------------------------------------------------------------
// _cholesky_solve_helper: the dispatch-level spelling of cholesky_solve.
// ---------------------------------------------------------------------------

Tensor interop__cholesky_solve_helper_cuda(const Tensor& self, const Tensor& A,
                                           bool upper) {
    return dispatch_cuda<Tensor>("cholesky_solve", self, A, upper);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, LinalgInterop) {
    // linear algebra helper spellings
    m.impl("_cholesky_solve_helper", interop__cholesky_solve_helper_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
