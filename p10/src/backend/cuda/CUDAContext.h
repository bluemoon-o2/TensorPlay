#pragma once

#include "Macros.h"
#include "backend/cuda/CUDADevice.h"

#ifdef USE_CUDNN
#include <cudnn.h>
#endif
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cusolverDn.h>
#include <cusolverSp.h>
#include <cusparse.h>
#include <cuda_runtime.h>

namespace tensorplay {
namespace cuda {

class P10_API CUDAContext {
public:
#ifdef USE_CUDNN
    static cudnnHandle_t getCudnnHandle();
#endif
    static cublasHandle_t getCublasHandle();
    static cublasLtHandle_t getCublasLtHandle();
    static cusolverDnHandle_t getCusolverDnHandle();
    static cusolverSpHandle_t getCusolverSpHandle();
    static cusparseHandle_t getCusparseHandle();
    // Creates every lazy library handle for the current device up front.
    // Handle creation performs internal allocations, which are illegal once
    // CUDAGraph::capture_begin calls this before cudaStreamBeginCapture.
    static void warmupHandles();
};

// Scalar BLAS results that live in device memory need the device pointer
// mode: the default host mode copies the value back and stalls the stream.
class P10_API CublasPointerModeGuard {
public:
    CublasPointerModeGuard(cublasHandle_t handle, cublasPointerMode_t mode);
    ~CublasPointerModeGuard();
    CublasPointerModeGuard(const CublasPointerModeGuard&) = delete;
    CublasPointerModeGuard& operator=(const CublasPointerModeGuard&) = delete;

private:
    cublasHandle_t handle_;
    cublasPointerMode_t previous_ = CUBLAS_POINTER_MODE_HOST;
};

} // namespace cuda
} // namespace tensorplay
