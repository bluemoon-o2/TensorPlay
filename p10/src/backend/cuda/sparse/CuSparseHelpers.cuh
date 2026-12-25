#pragma once

// Native cuSPARSE generic-API wrappers for SpMM, SpMV, SDDMM, and SpGEMM.
// Used on NVIDIA CUDA targets; alternative GPU backends fall back to the
// device kernels in each family unit.

#include "SparseKernels.cuh"
#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Complex.h"
#include "Exception.h"
#include "Scalar.h"
#include "Tensor.h"

#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cusparse.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if !defined(USE_ROCM) && !defined(USE_METAX) && !defined(USE_COREX)
#define TP_HAS_NATIVE_CUSPARSE 1
#else
#define TP_HAS_NATIVE_CUSPARSE 0
#endif

namespace tensorplay {
namespace cuda {

#if TP_HAS_NATIVE_CUSPARSE

inline void checkCusparseStatus(cusparseStatus_t status, const char* op) {
    if (status != CUSPARSE_STATUS_SUCCESS) {
        TP_THROW(RuntimeError,
                 std::string(op) + " failed with cuSPARSE status " +
                     std::to_string(static_cast<int>(status)));
    }
}

inline bool cusparse_supports_dtype(DType dt) {
    switch (dt) {
        case DType::Float16:
        case DType::BFloat16:
        case DType::Float32:
        case DType::Float64:
        case DType::ComplexFloat:
        case DType::ComplexDouble:
            return true;
        default:
            return false;
    }
}

inline cudaDataType cusparse_cuda_dtype(DType dt) {
    switch (dt) {
        case DType::Float16: return CUDA_R_16F;
        case DType::BFloat16: return CUDA_R_16BF;
        case DType::Float32: return CUDA_R_32F;
        case DType::Float64: return CUDA_R_64F;
        case DType::ComplexFloat: return CUDA_C_32F;
        case DType::ComplexDouble: return CUDA_C_64F;
        default:
            TP_THROW(TypeError, "cuSPARSE: unsupported dtype ", toString(dt));
    }
}

inline cudaDataType cusparse_compute_dtype(DType dt) {
    switch (dt) {
        case DType::Float16:
        case DType::BFloat16:
        case DType::Float32:
            return CUDA_R_32F;
        case DType::Float64:
            return CUDA_R_64F;
        case DType::ComplexFloat:
            return CUDA_C_32F;
        case DType::ComplexDouble:
            return CUDA_C_64F;
        default:
            TP_THROW(TypeError, "cuSPARSE: unsupported compute dtype ",
                     toString(dt));
    }
}

inline cusparseIndexType_t cusparse_index_type(DType dt) {
    if (dt == DType::Int32) return CUSPARSE_INDEX_32I;
    if (dt == DType::Int64) return CUSPARSE_INDEX_64I;
    TP_THROW(TypeError, "cuSPARSE: expected int32 or int64 indices, got ",
             toString(dt));
}

struct CuSparseScalarBox {
    alignas(16) unsigned char storage[16]{};

    const void* ptr() const { return storage; }

    static CuSparseScalarBox from(const Scalar& s, cudaDataType compute_dt) {
        CuSparseScalarBox box;
        switch (compute_dt) {
            case CUDA_R_32F: {
                float v = s.to<float>();
                std::memcpy(box.storage, &v, sizeof(v));
                break;
            }
            case CUDA_R_64F: {
                double v = s.to<double>();
                std::memcpy(box.storage, &v, sizeof(v));
                break;
            }
            case CUDA_C_32F: {
                auto c = s.to<complex<float>>();
                cuComplex v = make_cuComplex(c.real(), c.imag());
                std::memcpy(box.storage, &v, sizeof(v));
                break;
            }
            case CUDA_C_64F: {
                auto c = s.to<complex<double>>();
                cuDoubleComplex v = make_cuDoubleComplex(c.real(), c.imag());
                std::memcpy(box.storage, &v, sizeof(v));
                break;
            }
            default:
                TP_THROW(TypeError, "cuSPARSE: unsupported scalar compute type");
        }
        return box;
    }
};

struct SpMatDescrGuard {
    cusparseSpMatDescr_t desc = nullptr;
    ~SpMatDescrGuard() {
        if (desc) cusparseDestroySpMat(desc);
    }
    SpMatDescrGuard() = default;
    SpMatDescrGuard(const SpMatDescrGuard&) = delete;
    SpMatDescrGuard& operator=(const SpMatDescrGuard&) = delete;
};

struct DnMatDescrGuard {
    cusparseDnMatDescr_t desc = nullptr;
    ~DnMatDescrGuard() {
        if (desc) cusparseDestroyDnMat(desc);
    }
    DnMatDescrGuard() = default;
    DnMatDescrGuard(const DnMatDescrGuard&) = delete;
    DnMatDescrGuard& operator=(const DnMatDescrGuard&) = delete;
};

struct DnVecDescrGuard {
    cusparseDnVecDescr_t desc = nullptr;
    ~DnVecDescrGuard() {
        if (desc) cusparseDestroyDnVec(desc);
    }
    DnVecDescrGuard() = default;
    DnVecDescrGuard(const DnVecDescrGuard&) = delete;
    DnVecDescrGuard& operator=(const DnVecDescrGuard&) = delete;
};

struct SpGemmDescrGuard {
    cusparseSpGEMMDescr_t desc = nullptr;
    SpGemmDescrGuard() {
        checkCusparseStatus(cusparseSpGEMM_createDescr(&desc),
                            "cusparseSpGEMM_createDescr");
    }
    ~SpGemmDescrGuard() {
        if (desc) cusparseSpGEMM_destroyDescr(desc);
    }
    SpGemmDescrGuard(const SpGemmDescrGuard&) = delete;
    SpGemmDescrGuard& operator=(const SpGemmDescrGuard&) = delete;
};

inline bool scalar_is_zero(const Scalar& s, DType dt) {
    if (dt == DType::ComplexFloat) {
        auto c = s.to<complex<float>>();
        return c.real() == 0.0f && c.imag() == 0.0f;
    }
    if (dt == DType::ComplexDouble) {
        auto c = s.to<complex<double>>();
        return c.real() == 0.0 && c.imag() == 0.0;
    }
    return s.to<double>() == 0.0;
}

// Evaluates y = beta * y + alpha * opA(A_csr) * x using cusparseSpMV.
// A_csr is a contiguous 2-D CSR matrix of shape (rows_A, cols_A);
// x is contiguous 1-D dense; y is contiguous 1-D dense output (pre-populated if beta != 0).
inline void cusparse_csr_spmv(
    const Tensor& crow_in,
    const Tensor& col_in,
    const Tensor& val_in,
    int64_t rows_A,
    int64_t cols_A,
    int64_t nnz,
    cusparseOperation_t opA,
    const Tensor& x_in,
    Tensor& y_out,
    const Scalar& alpha,
    const Scalar& beta) {
    const DType dtype = val_in.dtype();
    const int64_t out_len = (opA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? rows_A : cols_A;
    if (out_len == 0) return;
    if (nnz == 0 || rows_A == 0 || cols_A == 0) {
        if (scalar_is_zero(beta, dtype)) {
            y_out.zero_();
        } else {
            y_out.mul_(beta);
        }
        return;
    }

    Tensor crow = crow_in.is_contiguous() ? crow_in : crow_in.contiguous();
    Tensor col = col_in.is_contiguous() ? col_in : col_in.contiguous();
    Tensor val = val_in.is_contiguous() ? val_in : val_in.contiguous();
    Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();

    if (crow.dtype() != DType::Int32 && crow.dtype() != DType::Int64) {
        crow = crow.to(DType::Int64);
    }
    if (col.dtype() != crow.dtype()) {
        col = col.to(crow.dtype());
    }

    const cudaDataType data_dt = cusparse_cuda_dtype(dtype);
    const cudaDataType comp_dt = cusparse_compute_dtype(dtype);
    const cusparseIndexType_t idx_dt = cusparse_index_type(crow.dtype());
    const int64_t x_len = (opA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? cols_A : rows_A;

    SpMatDescrGuard matA;
    checkCusparseStatus(
        cusparseCreateCsr(
            &matA.desc, rows_A, cols_A, nnz,
            const_cast<void*>(crow.const_data_ptr()),
            const_cast<void*>(col.const_data_ptr()),
            const_cast<void*>(val.const_data_ptr()),
            idx_dt, idx_dt, CUSPARSE_INDEX_BASE_ZERO, data_dt),
        "cusparseCreateCsr");

    DnVecDescrGuard vecX;
    checkCusparseStatus(
        cusparseCreateDnVec(
            &vecX.desc, x_len, const_cast<void*>(x.const_data_ptr()), data_dt),
        "cusparseCreateDnVec(x)");

    DnVecDescrGuard vecY;
    checkCusparseStatus(
        cusparseCreateDnVec(
            &vecY.desc, out_len, y_out.data_ptr(), data_dt),
        "cusparseCreateDnVec(y)");

    const auto alpha_box = CuSparseScalarBox::from(alpha, comp_dt);
    const auto beta_box = CuSparseScalarBox::from(beta, comp_dt);
    cusparseHandle_t handle = CUDAContext::getCusparseHandle();

    size_t buffer_size = 0;
    checkCusparseStatus(
        cusparseSpMV_bufferSize(
            handle, opA, alpha_box.ptr(), matA.desc, vecX.desc, beta_box.ptr(),
            vecY.desc, comp_dt, CUSPARSE_SPMV_ALG_DEFAULT, &buffer_size),
        "cusparseSpMV_bufferSize");

    Tensor workspace;
    void* buf_ptr = nullptr;
    if (buffer_size > 0) {
        workspace = Tensor::empty(
            {static_cast<int64_t>(buffer_size)}, DType::UInt8, y_out.device());
        buf_ptr = workspace.data_ptr();
    }

    checkCusparseStatus(
        cusparseSpMV(
            handle, opA, alpha_box.ptr(), matA.desc, vecX.desc, beta_box.ptr(),
            vecY.desc, comp_dt, CUSPARSE_SPMV_ALG_DEFAULT, buf_ptr),
        "cusparseSpMV");
}

// Evaluates C = beta * C + alpha * opA(A_csr) @ B using cusparseSpMM (or SpMV when N==1).
// A_csr has shape (rows_A, cols_A); opA(A_csr) has shape (M, K);
// B has shape (K, N) (row-major or col-major accepted zero-copy; other strides copied);
// C is contiguous row-major (M, N) (pre-populated if beta != 0).
inline void cusparse_csr_spmm(
    const Tensor& crow_in,
    const Tensor& col_in,
    const Tensor& val_in,
    int64_t rows_A,
    int64_t cols_A,
    int64_t nnz,
    cusparseOperation_t opA,
    const Tensor& B_in,
    Tensor& C_out,
    const Scalar& alpha,
    const Scalar& beta) {
    const DType dtype = val_in.dtype();
    const int64_t M = C_out.size(0);
    const int64_t N = C_out.size(1);
    const int64_t K = B_in.size(0);
    if (M == 0 || N == 0) return;
    if (nnz == 0 || K == 0) {
        if (scalar_is_zero(beta, dtype)) {
            C_out.zero_();
        } else {
            C_out.mul_(beta);
        }
        return;
    }

    // Single-column dense RHS routes cleanly through SpMV.
    if (N == 1 && B_in.is_contiguous() && C_out.is_contiguous()) {
        Tensor x_1d = B_in.reshape({K});
        Tensor y_1d = C_out.reshape({M});
        cusparse_csr_spmv(crow_in, col_in, val_in, rows_A, cols_A, nnz, opA,
                          x_1d, y_1d, alpha, beta);
        return;
    }

    Tensor crow = crow_in.is_contiguous() ? crow_in : crow_in.contiguous();
    Tensor col = col_in.is_contiguous() ? col_in : col_in.contiguous();
    Tensor val = val_in.is_contiguous() ? val_in : val_in.contiguous();
    if (crow.dtype() != DType::Int32 && crow.dtype() != DType::Int64) {
        crow = crow.to(DType::Int64);
    }
    if (col.dtype() != crow.dtype()) {
        col = col.to(crow.dtype());
    }

    // Both dense descriptors must share CUSPARSE_ORDER_ROW. A column-major B
    // (e.g. a zero-copy transpose) is described as its row-major transpose
    // paired with opB = CUSPARSE_OPERATION_TRANSPOSE.
    Tensor B_buf = B_in;
    cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;
    int64_t descB_rows = K;
    int64_t descB_cols = N;
    int64_t ldB = N;

    const bool b_row_major =
        (B_in.stride(1) == 1) && (B_in.stride(0) >= std::max<int64_t>(1, N));
    const bool b_col_major =
        (B_in.stride(0) == 1) && (B_in.stride(1) >= std::max<int64_t>(1, K));
    if (b_row_major) {
        ldB = B_in.stride(0);
    } else if (b_col_major) {
        opB = CUSPARSE_OPERATION_TRANSPOSE;
        descB_rows = N;
        descB_cols = K;
        ldB = B_in.stride(1);
    } else {
        B_buf = B_in.contiguous();
        ldB = N;
    }

    const cudaDataType data_dt = cusparse_cuda_dtype(dtype);
    const cudaDataType comp_dt = cusparse_compute_dtype(dtype);
    const cusparseIndexType_t idx_dt = cusparse_index_type(crow.dtype());

    SpMatDescrGuard matA;
    checkCusparseStatus(
        cusparseCreateCsr(
            &matA.desc, rows_A, cols_A, nnz,
            const_cast<void*>(crow.const_data_ptr()),
            const_cast<void*>(col.const_data_ptr()),
            const_cast<void*>(val.const_data_ptr()),
            idx_dt, idx_dt, CUSPARSE_INDEX_BASE_ZERO, data_dt),
        "cusparseCreateCsr");

    DnMatDescrGuard matB;
    checkCusparseStatus(
        cusparseCreateDnMat(
            &matB.desc, descB_rows, descB_cols, ldB,
            const_cast<void*>(B_buf.const_data_ptr()), data_dt,
            CUSPARSE_ORDER_ROW),
        "cusparseCreateDnMat(B)");

    DnMatDescrGuard matC;
    checkCusparseStatus(
        cusparseCreateDnMat(
            &matC.desc, M, N, C_out.stride(0),
            C_out.data_ptr(), data_dt, CUSPARSE_ORDER_ROW),
        "cusparseCreateDnMat(C)");

    const auto alpha_box = CuSparseScalarBox::from(alpha, comp_dt);
    const auto beta_box = CuSparseScalarBox::from(beta, comp_dt);
    cusparseHandle_t handle = CUDAContext::getCusparseHandle();
    const cusparseSpMMAlg_t alg = CUSPARSE_SPMM_CSR_ALG2;

    size_t buffer_size = 0;
    checkCusparseStatus(
        cusparseSpMM_bufferSize(
            handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
            beta_box.ptr(), matC.desc, comp_dt, alg, &buffer_size),
        "cusparseSpMM_bufferSize");

    Tensor workspace;
    void* buf_ptr = nullptr;
    if (buffer_size > 0) {
        workspace = Tensor::empty(
            {static_cast<int64_t>(buffer_size)}, DType::UInt8, C_out.device());
        buf_ptr = workspace.data_ptr();
    }

    checkCusparseStatus(
        cusparseSpMM(
            handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
            beta_box.ptr(), matC.desc, comp_dt, alg, buf_ptr),
        "cusparseSpMM");
}

// Evaluates C_csr = beta * C_csr + alpha * (opA(A) @ opB(B)) on C_csr's pattern
// via cusparseSDDMM. Supports batched (B, M, K) x (B, K, N) -> (B, M, N).
inline void cusparse_csr_sddmm(
    const Tensor& A_in,
    const Tensor& B_in,
    cusparseOperation_t opA,
    cusparseOperation_t opB,
    const Tensor& crow_flat,
    const Tensor& col_flat,
    Tensor& val_flat,
    int64_t batch,
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t nnz_per_batch,
    const Scalar& alpha,
    const Scalar& beta) {
    const DType dtype = val_flat.dtype();
    if (batch == 0 || M == 0 || N == 0 || nnz_per_batch == 0) return;

    // cuSPARSE SDDMM supports float16 natively (with float32 compute) but not
    // bfloat16; run bfloat16 in float32 and copy back into the bfloat16 buffer.
    if (dtype == DType::BFloat16) {
        Tensor A_f32 = A_in.to(DType::Float32);
        Tensor B_f32 = B_in.to(DType::Float32);
        Tensor val_f32 = val_flat.to(DType::Float32);
        cusparse_csr_sddmm(A_f32, B_f32, opA, opB, crow_flat, col_flat,
                           val_f32, batch, M, K, N, nnz_per_batch, alpha, beta);
        val_flat.copy_(val_f32);
        return;
    }

    Tensor A_c = A_in.is_contiguous() ? A_in : A_in.contiguous();
    Tensor B_c = B_in.is_contiguous() ? B_in : B_in.contiguous();
    Tensor crow = crow_flat.is_contiguous() ? crow_flat : crow_flat.contiguous();
    Tensor col = col_flat.is_contiguous() ? col_flat : col_flat.contiguous();
    if (crow.dtype() != DType::Int32 && crow.dtype() != DType::Int64) {
        crow = crow.to(DType::Int64);
    }
    if (col.dtype() != crow.dtype()) {
        col = col.to(crow.dtype());
    }

    const cudaDataType data_dt = cusparse_cuda_dtype(dtype);
    const cudaDataType comp_dt = cusparse_compute_dtype(dtype);
    const cusparseIndexType_t idx_dt = cusparse_index_type(crow.dtype());
    const size_t elem_bytes = static_cast<size_t>(elementSize(dtype));
    const size_t idx_bytes = (crow.dtype() == DType::Int32) ? sizeof(int32_t) : sizeof(int64_t);

    const int64_t A_rows = (opA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? M : K;
    const int64_t A_cols = (opA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? K : M;
    const int64_t B_rows = (opB == CUSPARSE_OPERATION_NON_TRANSPOSE) ? K : N;
    const int64_t B_cols = (opB == CUSPARSE_OPERATION_NON_TRANSPOSE) ? N : K;

    const auto alpha_box = CuSparseScalarBox::from(alpha, comp_dt);
    const auto beta_box = CuSparseScalarBox::from(beta, comp_dt);
    cusparseHandle_t handle = CUDAContext::getCusparseHandle();

    const char* A_base = static_cast<const char*>(A_c.const_data_ptr());
    const char* B_base = static_cast<const char*>(B_c.const_data_ptr());
    const char* crow_base = static_cast<const char*>(crow.const_data_ptr());
    const char* col_base = static_cast<const char*>(col.const_data_ptr());
    char* val_base = static_cast<char*>(val_flat.data_ptr());

    const size_t A_batch_bytes = static_cast<size_t>(A_rows * A_cols) * elem_bytes;
    const size_t B_batch_bytes = static_cast<size_t>(B_rows * B_cols) * elem_bytes;
    const size_t crow_batch_bytes = static_cast<size_t>(M + 1) * idx_bytes;
    const size_t col_batch_bytes = static_cast<size_t>(nnz_per_batch) * idx_bytes;
    const size_t val_batch_bytes = static_cast<size_t>(nnz_per_batch) * elem_bytes;

    Tensor workspace;
    size_t workspace_cap = 0;

    for (int64_t b = 0; b < batch; ++b) {
        DnMatDescrGuard matA;
        checkCusparseStatus(
            cusparseCreateDnMat(
                &matA.desc, A_rows, A_cols, A_cols,
                const_cast<char*>(A_base + static_cast<size_t>(b) * A_batch_bytes),
                data_dt, CUSPARSE_ORDER_ROW),
            "cusparseCreateDnMat(SDDMM A)");

        DnMatDescrGuard matB;
        checkCusparseStatus(
            cusparseCreateDnMat(
                &matB.desc, B_rows, B_cols, B_cols,
                const_cast<char*>(B_base + static_cast<size_t>(b) * B_batch_bytes),
                data_dt, CUSPARSE_ORDER_ROW),
            "cusparseCreateDnMat(SDDMM B)");

        SpMatDescrGuard matC;
        checkCusparseStatus(
            cusparseCreateCsr(
                &matC.desc, M, N, nnz_per_batch,
                const_cast<char*>(crow_base + static_cast<size_t>(b) * crow_batch_bytes),
                const_cast<char*>(col_base + static_cast<size_t>(b) * col_batch_bytes),
                val_base + static_cast<size_t>(b) * val_batch_bytes,
                idx_dt, idx_dt, CUSPARSE_INDEX_BASE_ZERO, data_dt),
            "cusparseCreateCsr(SDDMM C)");

        size_t buffer_size = 0;
        checkCusparseStatus(
            cusparseSDDMM_bufferSize(
                handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
                beta_box.ptr(), matC.desc, comp_dt, CUSPARSE_SDDMM_ALG_DEFAULT,
                &buffer_size),
            "cusparseSDDMM_bufferSize");

        if (buffer_size > workspace_cap) {
            workspace = Tensor::empty(
                {static_cast<int64_t>(buffer_size)}, DType::UInt8, val_flat.device());
            workspace_cap = buffer_size;
        }
        void* buf_ptr = buffer_size > 0 ? workspace.data_ptr() : nullptr;

        checkCusparseStatus(
            cusparseSDDMM_preprocess(
                handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
                beta_box.ptr(), matC.desc, comp_dt, CUSPARSE_SDDMM_ALG_DEFAULT,
                buf_ptr),
            "cusparseSDDMM_preprocess");

        checkCusparseStatus(
            cusparseSDDMM(
                handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
                beta_box.ptr(), matC.desc, comp_dt, CUSPARSE_SDDMM_ALG_DEFAULT,
                buf_ptr),
            "cusparseSDDMM");
    }
}

// Evaluates C_csr = alpha * (A_csr @ B_csr) via cusparseSpGEMM.
// Requires int32 CSR indices internally (casts int64 inputs and returns int64
// indices to match the standard CSR layout). Half/BFloat16 run in float32 and
// cast the resulting sparse values back to the input dtype.
inline Tensor cusparse_csr_spgemm(
    const Tensor& A_csr,
    const Tensor& B_csr,
    const Scalar& alpha) {
    const DType dtype = A_csr.dtype();
    const int64_t M = A_csr.size(0);
    const int64_t K = A_csr.size(1);
    const int64_t N = B_csr.size(1);
    const Device dev = A_csr.device();

    if (M == 0 || K == 0 || N == 0 || A_csr._nnz() == 0 || B_csr._nnz() == 0 ||
        scalar_is_zero(alpha, dtype)) {
        return Tensor::make_sparse_csr_tensor(
            Tensor::zeros({M + 1}, DType::Int64, dev),
            Tensor::empty({0}, DType::Int64, dev),
            Tensor::empty({0}, dtype, dev),
            {M, N});
    }

    // cuSPARSE SpGEMM supports float32/float64/complex64/complex128 uniformly
    // across toolkit versions; upcast fp16/bf16 values to float32 and cast back.
    if (dtype == DType::Float16 || dtype == DType::BFloat16) {
        Tensor A_f32 = Tensor::make_sparse_csr_tensor(
            A_csr._crow_indices(), A_csr._col_indices(),
            A_csr._values().to(DType::Float32), {M, K});
        Tensor B_f32 = Tensor::make_sparse_csr_tensor(
            B_csr._crow_indices(), B_csr._col_indices(),
            B_csr._values().to(DType::Float32), {K, N});
        Tensor C_f32 = cusparse_csr_spgemm(A_f32, B_f32, alpha);
        return Tensor::make_sparse_csr_tensor(
            C_f32._crow_indices(), C_f32._col_indices(),
            C_f32._values().to(dtype), {M, N});
    }

    Tensor a_crow32 = A_csr._crow_indices().to(DType::Int32).contiguous();
    Tensor a_col32 = A_csr._col_indices().to(DType::Int32).contiguous();
    Tensor a_val = A_csr._values().contiguous();
    Tensor b_crow32 = B_csr._crow_indices().to(DType::Int32).contiguous();
    Tensor b_col32 = B_csr._col_indices().to(DType::Int32).contiguous();
    Tensor b_val = B_csr._values().contiguous();

    Tensor c_crow32 = Tensor::zeros({M + 1}, DType::Int32, dev);

    const cudaDataType data_dt = cusparse_cuda_dtype(dtype);
    const cudaDataType comp_dt = cusparse_compute_dtype(dtype);
    const auto alpha_box = CuSparseScalarBox::from(alpha, comp_dt);
    const auto beta_box = CuSparseScalarBox::from(Scalar(0.0), comp_dt);

    SpMatDescrGuard matA;
    checkCusparseStatus(
        cusparseCreateCsr(
            &matA.desc, M, K, A_csr._nnz(),
            a_crow32.data_ptr(), a_col32.data_ptr(), a_val.data_ptr(),
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, data_dt),
        "cusparseCreateCsr(SpGEMM A)");

    SpMatDescrGuard matB;
    checkCusparseStatus(
        cusparseCreateCsr(
            &matB.desc, K, N, B_csr._nnz(),
            b_crow32.data_ptr(), b_col32.data_ptr(), b_val.data_ptr(),
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, data_dt),
        "cusparseCreateCsr(SpGEMM B)");

    SpMatDescrGuard matC;
    checkCusparseStatus(
        cusparseCreateCsr(
            &matC.desc, M, N, 0,
            c_crow32.data_ptr(), nullptr, nullptr,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, data_dt),
        "cusparseCreateCsr(SpGEMM C)");

    SpGemmDescrGuard spgemm_desc;
    cusparseHandle_t handle = CUDAContext::getCusparseHandle();
    const cusparseOperation_t opA = CUSPARSE_OPERATION_NON_TRANSPOSE;
    const cusparseOperation_t opB = CUSPARSE_OPERATION_NON_TRANSPOSE;

    size_t buf1_size = 0;
    checkCusparseStatus(
        cusparseSpGEMM_workEstimation(
            handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
            beta_box.ptr(), matC.desc, comp_dt, CUSPARSE_SPGEMM_DEFAULT,
            spgemm_desc.desc, &buf1_size, nullptr),
        "cusparseSpGEMM_workEstimation(size)");

    Tensor buf1;
    void* buf1_ptr = nullptr;
    if (buf1_size > 0) {
        buf1 = Tensor::empty({static_cast<int64_t>(buf1_size)}, DType::UInt8, dev);
        buf1_ptr = buf1.data_ptr();
    }
    checkCusparseStatus(
        cusparseSpGEMM_workEstimation(
            handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
            beta_box.ptr(), matC.desc, comp_dt, CUSPARSE_SPGEMM_DEFAULT,
            spgemm_desc.desc, &buf1_size, buf1_ptr),
        "cusparseSpGEMM_workEstimation(exec)");

    size_t buf2_size = 0;
    checkCusparseStatus(
        cusparseSpGEMM_compute(
            handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
            beta_box.ptr(), matC.desc, comp_dt, CUSPARSE_SPGEMM_DEFAULT,
            spgemm_desc.desc, &buf2_size, nullptr),
        "cusparseSpGEMM_compute(size)");

    Tensor buf2;
    void* buf2_ptr = nullptr;
    if (buf2_size > 0) {
        buf2 = Tensor::empty({static_cast<int64_t>(buf2_size)}, DType::UInt8, dev);
        buf2_ptr = buf2.data_ptr();
    }
    checkCusparseStatus(
        cusparseSpGEMM_compute(
            handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
            beta_box.ptr(), matC.desc, comp_dt, CUSPARSE_SPGEMM_DEFAULT,
            spgemm_desc.desc, &buf2_size, buf2_ptr),
        "cusparseSpGEMM_compute(exec)");

    int64_t c_rows = 0, c_cols = 0, c_nnz = 0;
    checkCusparseStatus(
        cusparseSpMatGetSize(matC.desc, &c_rows, &c_cols, &c_nnz),
        "cusparseSpMatGetSize");

    if (c_nnz == 0) {
        return Tensor::make_sparse_csr_tensor(
            Tensor::zeros({M + 1}, DType::Int64, dev),
            Tensor::empty({0}, DType::Int64, dev),
            Tensor::empty({0}, dtype, dev),
            {M, N});
    }

    Tensor c_col32 = Tensor::empty({c_nnz}, DType::Int32, dev);
    Tensor c_val = Tensor::empty({c_nnz}, dtype, dev);

    checkCusparseStatus(
        cusparseCsrSetPointers(
            matC.desc, c_crow32.data_ptr(), c_col32.data_ptr(),
            c_val.data_ptr()),
        "cusparseCsrSetPointers");

    checkCusparseStatus(
        cusparseSpGEMM_copy(
            handle, opA, opB, alpha_box.ptr(), matA.desc, matB.desc,
            beta_box.ptr(), matC.desc, comp_dt, CUSPARSE_SPGEMM_DEFAULT,
            spgemm_desc.desc),
        "cusparseSpGEMM_copy");

    return Tensor::make_sparse_csr_tensor(
        c_crow32.to(DType::Int64), c_col32.to(DType::Int64), c_val, {M, N});
}

#endif  // TP_HAS_NATIVE_CUSPARSE

}  // namespace cuda
}  // namespace tensorplay
