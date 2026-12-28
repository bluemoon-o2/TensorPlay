#include "CUDAContext.h"

#include "CUDAGenerator.h"
#include "CUDARuntime.h"
#include "Device.h"
#include "Exception.h"

#include <atomic>
#include <string>

#ifdef _WIN32
#include <process.h>  // getpid via _getpid
#define getpid _getpid
using tp_pid_t = int;
#else
#include <pthread.h>
#include <unistd.h>
using tp_pid_t = pid_t;
#endif

#include <unordered_map>

namespace tensorplay {
namespace cuda {
namespace {

// A driver probe poisons fork even when lazy runtime setup is still pending.
std::atomic<bool> g_cuda_initialized{false};
std::atomic<tp_pid_t> g_cuda_init_pid{0};
#ifndef _WIN32
std::atomic<bool> g_bad_fork{false};
const bool g_fork_hook = pthread_atfork(nullptr, nullptr, [] {
    if (g_cuda_init_pid.load(std::memory_order_relaxed)) {
        g_bad_fork.store(true, std::memory_order_relaxed);
    }
}) == 0;
#endif

void checkCublas(cublasStatus_t error, const char* operation) {
    if (error != CUBLAS_STATUS_SUCCESS) {
        TP_THROW(RuntimeError,
                 std::string(operation) + " failed with cuBLAS status " +
                 std::to_string(static_cast<int>(error)));
    }
}

void checkCusolver(cusolverStatus_t error, const char* operation) {
    if (error != CUSOLVER_STATUS_SUCCESS) {
        TP_THROW(RuntimeError,
                 std::string(operation) + " failed: cusolver error " +
                     std::to_string(static_cast<int>(error)));
    }
}

void checkCusparse(cusparseStatus_t error, const char* operation) {
    if (error != CUSPARSE_STATUS_SUCCESS) {
        TP_THROW(RuntimeError,
                 std::string(operation) + " failed: cusparse error " +
                     std::to_string(static_cast<int>(error)));
    }
}

#ifdef USE_CUDNN
void checkCudnn(cudnnStatus_t error, const char* operation) {
    if (error != CUDNN_STATUS_SUCCESS) {
        TP_THROW(RuntimeError,
                 std::string(operation) + " failed: " + cudnnGetErrorString(error));
    }
}
#endif

struct DeviceHandles {
    cusolverDnHandle_t cusolver_dn = nullptr;
    cusolverSpHandle_t cusolver_sp = nullptr;
    cusparseHandle_t cusparse = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
#ifdef USE_CUDNN
    cudnnHandle_t cudnn = nullptr;
#endif
};

DeviceHandles& handlesForCurrentDevice() {
    // Handles carry mutable stream state. Keeping one set per OS thread and
    // device avoids races when independent Python/C++ threads select different
    // current streams. They intentionally live until process exit.
    static thread_local std::unordered_map<int, DeviceHandles*> handles;
    const int device = currentDevice();
    auto it = handles.find(device);
    if (it != handles.end()) return *it->second;

    auto* created = new DeviceHandles();
    checkCusolver(cusolverDnCreate(&created->cusolver_dn), "cusolverDnCreate");
#if defined(USE_METAX) || defined(USE_COREX) || defined(USE_DCU)
    // Sparse solver and sparse BLAS handles are created on demand by their
    // accessors so core dense workloads do not depend on sparse init.
#else
    checkCusolver(cusolverSpCreate(&created->cusolver_sp), "cusolverSpCreate");
    checkCusparse(cusparseCreate(&created->cusparse), "cusparseCreate");
#endif
    checkCublas(cublasCreate(&created->cublas), "cublasCreate");
    checkCublas(cublasLtCreate(&created->cublas_lt), "cublasLtCreate");
#ifdef USE_CUDNN
    checkCudnn(cudnnCreate(&created->cudnn), "cudnnCreate");
#endif
    handles.emplace(device, created);
    return *created;
}

} // namespace

#ifdef USE_CUDNN
cudnnHandle_t CUDAContext::getCudnnHandle() {
    auto& handles = handlesForCurrentDevice();
    checkCudnn(cudnnSetStream(handles.cudnn, getCurrentCUDAStream().stream()),
               "cudnnSetStream");
    return handles.cudnn;
}
#endif

P10_API int64_t getCudnnRuntimeVersion() {
#ifdef USE_CUDNN
    return static_cast<int64_t>(cudnnGetVersion());
#else
    return 0;
#endif
}

cublasHandle_t CUDAContext::getCublasHandle() {
    auto& handles = handlesForCurrentDevice();
    checkCublas(cublasSetStream(handles.cublas, getCurrentCUDAStream().stream()),
                "cublasSetStream");
    return handles.cublas;
}

cublasLtHandle_t CUDAContext::getCublasLtHandle() {
    return handlesForCurrentDevice().cublas_lt;
}

cusolverDnHandle_t CUDAContext::getCusolverDnHandle() {
    auto& handles = handlesForCurrentDevice();
    checkCusolver(cusolverDnSetStream(handles.cusolver_dn, getCurrentCUDAStream().stream()),
                  "cusolverDnSetStream");
    return handles.cusolver_dn;
}

cusolverSpHandle_t CUDAContext::getCusolverSpHandle() {
    auto& handles = handlesForCurrentDevice();
#if defined(USE_METAX) || defined(USE_COREX) || defined(USE_DCU)
    if (handles.cusolver_sp == nullptr) {
        checkCusolver(cusolverSpCreate(&handles.cusolver_sp), "cusolverSpCreate");
    }
#endif
    checkCusolver(cusolverSpSetStream(handles.cusolver_sp, getCurrentCUDAStream().stream()),
                  "cusolverSpSetStream");
    return handles.cusolver_sp;
}

cusparseHandle_t CUDAContext::getCusparseHandle() {
    auto& handles = handlesForCurrentDevice();
#if defined(USE_METAX) || defined(USE_COREX) || defined(USE_DCU)
    if (handles.cusparse == nullptr) {
        checkCusparse(cusparseCreate(&handles.cusparse), "cusparseCreate");
    }
#endif
    checkCusparse(cusparseSetStream(handles.cusparse, getCurrentCUDAStream().stream()),
                  "cusparseSetStream");
    return handles.cusparse;
}

void CUDAContext::warmupHandles() {
    handlesForCurrentDevice();
}

CublasPointerModeGuard::CublasPointerModeGuard(cublasHandle_t handle,
                                               cublasPointerMode_t mode)
    : handle_(handle) {
    checkCublas(cublasGetPointerMode(handle_, &previous_),
                "cublasGetPointerMode");
    checkCublas(cublasSetPointerMode(handle_, mode), "cublasSetPointerMode");
}

CublasPointerModeGuard::~CublasPointerModeGuard() {
    cublasSetPointerMode(handle_, previous_);
}

bool isCudaInitialized() {
    return g_cuda_initialized.load(std::memory_order_acquire);
}

bool isInBadFork() {
#ifdef _WIN32
    return false;
#else
    if (g_fork_hook) return g_bad_fork.load(std::memory_order_relaxed);
    const auto pid = g_cuda_init_pid.load(std::memory_order_relaxed);
    return pid != 0 && pid != getpid();
#endif
}

void noteCudaDriverCall() {
    if (!g_cuda_init_pid.load(std::memory_order_relaxed)) {
        g_cuda_init_pid.store(getpid(), std::memory_order_relaxed);
    }
}

void noteCudaRuntimeCall() {
    if (isCudaInitialized()) return;
    noteCudaDriverCall();
    bool expected = false;
    if (!g_cuda_initialized.compare_exchange_strong(expected, true,
                                                    std::memory_order_acq_rel)) {
        return;
    }
    // Apply a seed stashed by a pre-initialization manual_seed call.
    apply_pending_seed();
}

} // namespace cuda
} // namespace tensorplay
