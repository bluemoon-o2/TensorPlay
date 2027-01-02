#pragma once

#include "Tensor.h"
#include "SparseKernels.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "StreamingAccess.cuh"
#include "CUDAContext.h"
#include "Exception.h"
#include "Allocator.h"
#include "CUDNNUtils.h"
#include "Scalar.h"
#include "TypeProperties.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "GradMode.h"
#include "OutWrite.h"
#include "CUDABroadcast.cuh"
#include "CUDAComplex.cuh"
#include "CUDALoops.cuh"
#include "IntegerDivider.cuh"

#include <atomic>
#include <cuda_runtime.h>
#include <limits>

#ifdef USE_CUDNN
#include <cudnn.h>
#endif

namespace tensorplay {
namespace cuda {

// --- Utils ---
#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
       TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

// native/cuda binary kernels.
template <typename T> struct BinaryOpMath { using type = T; };
template <> struct BinaryOpMath<tensorplay::Half> { using type = float; };
template <> struct BinaryOpMath<tensorplay::BFloat16> { using type = float; };

template <typename T>
inline typename BinaryOpMath<T>::type scalar_to_opmath(const Scalar& s) {
    return s.to<typename BinaryOpMath<T>::type>();
}

// --- complex values on interleaved storage ----------------------------------
// Same-shape contiguous inputs take the flat kernel; everything else goes
// through the TensorDesc broadcast kernel. `alpha` rides in the functor.
template <typename T, typename OpF>
static void run_cplx_binary(const Tensor& a, const Tensor& b, Tensor& y,
                            OpF op) {
    auto stream = getCurrentCUDAStream().stream();
    const int64_t n = y.numel();
    bool same = a.is_contiguous() && b.is_contiguous() && y.is_contiguous() &&
                a.dim() == static_cast<int64_t>(y.dim()) &&
                b.dim() == static_cast<int64_t>(y.dim());
    if (same) {
        for (int64_t d = 0; d < static_cast<int64_t>(y.dim()); ++d) {
            if (a.size(d) != y.size(d) || b.size(d) != y.size(d)) {
                same = false;
                break;
            }
        }
    }
    if (same) {
        cuda::cplx::launch_binary<T>(n, a.data_ptr(), b.data_ptr(),
                                     y.data_ptr(), op, stream);
    } else {
        TensorDesc ad = make_desc(a, static_cast<size_t>(y.dim()));
        TensorDesc bd = make_desc(b, static_cast<size_t>(y.dim()));
        TensorDesc yd = make_desc(y, static_cast<size_t>(y.dim()));
        cuda::cplx::launch_binary_broadcast<T>(n, a.data_ptr(), ad,
                                               b.data_ptr(), bd, y.data_ptr(),
                                               yd, op, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <typename T> inline tensorplay::complex<T> s2c(const Scalar& s);
template <> inline tensorplay::complex<float> s2c<float>(const Scalar& s) {
    return cuda::cplx::to_c64(s);
}
template <> inline tensorplay::complex<double> s2c<double>(const Scalar& s) {
    return cuda::cplx::to_c128(s);
}

template <typename T>
static void run_cplx_add_scalar(Tensor& x, const Scalar& other,
                                const Scalar& alpha, Tensor& y) {
    cuda::cplx::add_scalar_kernel_impl<T>
        <<<cuda::cplx::default_grid(x.numel()), cuda::cplx::default_block(),
           0, getCurrentCUDAStream().stream()>>>(
            x.numel(),
            static_cast<const tensorplay::complex<T>*>(x.data_ptr()),
            s2c<T>(other),
            s2c<T>(alpha),
            static_cast<tensorplay::complex<T>*>(y.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
}
template <typename T>
static void run_cplx_sub_scalar(Tensor& x, const Scalar& other,
                                const Scalar& alpha, Tensor& y) {
    cuda::cplx::sub_scalar_kernel_impl<T>
        <<<cuda::cplx::default_grid(x.numel()), cuda::cplx::default_block(),
           0, getCurrentCUDAStream().stream()>>>(
            x.numel(),
            static_cast<const tensorplay::complex<T>*>(x.data_ptr()),
            s2c<T>(other),
            s2c<T>(alpha),
            static_cast<tensorplay::complex<T>*>(y.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
}
template <typename T>
static void run_cplx_mul_scalar(Tensor& x, const Scalar& other, Tensor& y) {
    cuda::cplx::mul_scalar_kernel_impl<T>
        <<<cuda::cplx::default_grid(x.numel()), cuda::cplx::default_block(),
           0, getCurrentCUDAStream().stream()>>>(
            x.numel(),
            static_cast<const tensorplay::complex<T>*>(x.data_ptr()),
            s2c<T>(other),
            static_cast<tensorplay::complex<T>*>(y.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
}
template <typename T>
static void run_cplx_div_scalar(Tensor& x, const Scalar& other, Tensor& y) {
    cuda::cplx::div_scalar_kernel_impl<T>
        <<<cuda::cplx::default_grid(x.numel()), cuda::cplx::default_block(),
           0, getCurrentCUDAStream().stream()>>>(
            x.numel(),
            static_cast<const tensorplay::complex<T>*>(x.data_ptr()),
            s2c<T>(other),
            static_cast<tensorplay::complex<T>*>(y.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
}

#define TP_CUDA_GRIDSTRIDE(i) \
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x; \
    int64_t tp_stride = static_cast<int64_t>(blockDim.x) * gridDim.x; \
    for (; i < n; i += tp_stride)

// Forward declarations for the scalar fallback used by the fused kernel.
Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha);
Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other);
#ifdef USE_CUDNN
Tensor& relu_inplace_kernel_cudnn(Tensor& self);
#else
Tensor relu_kernel_cuda(const Tensor& self);
#endif

#define MAX_DIMS 8

static bool is_channels_last_4d(
    const Tensor& tensor,
    const std::vector<int64_t>& logical_shape) {
    if (tensor.dim() != 4 || logical_shape.size() != 4) return false;
    for (size_t dim = 0; dim < 4; ++dim) {
        if (tensor.size(static_cast<int64_t>(dim)) != logical_shape[dim]) {
            return false;
        }
    }
    const int64_t c = logical_shape[1];
    const int64_t h = logical_shape[2];
    const int64_t w = logical_shape[3];
    return tensor.stride(0) == c * h * w &&
           tensor.stride(1) == 1 &&
           tensor.stride(2) == w * c &&
           tensor.stride(3) == c;
}

static Tensor empty_channels_last_4d(
    const std::vector<int64_t>& logical_shape,
    DType dtype,
    const Device& device) {
    Tensor result = Tensor::empty(logical_shape, dtype, device);
    if (logical_shape.size() != 4) return result;
    const int64_t c = logical_shape[1];
    const int64_t h = logical_shape[2];
    const int64_t w = logical_shape[3];
    return result.as_strided(
        logical_shape, {c * h * w, 1, w * c, c});
}

// --- Kernels ---


// --- Vectorized same-shape fast path ---
// (get_offset == identity), so the general broadcast machinery is skipped in

template <typename T, int VecSize>
struct alignas(VecSize * sizeof(T)) TPVecPack { T v[VecSize]; };

struct BinaryAddVecOp { template <typename M> __device__ M operator()(M x, M y, M a) const { return x + a * y; } };
struct BinarySubVecOp { template <typename M> __device__ M operator()(M x, M y, M a) const { return x - a * y; } };
struct BinaryMulVecOp { template <typename M> __device__ M operator()(M x, M y, M) const { return x * y; } };
struct BinaryDivVecOp { template <typename M> __device__ M operator()(M x, M y, M) const { return x / y; } };

template <typename B, bool BroadcastFirst, typename Op, int VecSize>
__global__ void binary_channel_broadcast_vec_kernel(
    int64_t inner, int64_t rows, int64_t channels,
    int64_t batch_stride, int64_t channel_stride, bool batch_repeated,
    const B* __restrict__ broadcast, const float* __restrict__ full,
    float* __restrict__ result, float alpha, Op op) {
    const int64_t col = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * VecSize;
    if (col >= inner) return;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t channel = row % channels;
        const int64_t batch = batch_repeated ? 0 : row / channels;
        const float b = static_cast<float>(
            broadcast[batch * batch_stride + channel * channel_stride]);
        const int64_t offset = row * inner + col;
        const TPVecPack<float, VecSize> value =
            *reinterpret_cast<const TPVecPack<float, VecSize>*>(full + offset);
        TPVecPack<float, VecSize> output;
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
            output.v[i] = BroadcastFirst
                ? op(b, value.v[i], alpha)
                : op(value.v[i], b, alpha);
        }
        *reinterpret_cast<TPVecPack<float, VecSize>*>(result + offset) = output;
    }
}

template <typename T, typename B, bool BroadcastFirst, typename Op, int VecSize>
__global__ void binary_channel_broadcast_mixed_vec_kernel(
    int64_t inner, int64_t rows, int64_t channels,
    int64_t batch_stride, int64_t channel_stride, bool batch_repeated,
    const B* __restrict__ broadcast, const T* __restrict__ full,
    T* __restrict__ result, float alpha, Op op) {
    using M = typename BinaryOpMath<T>::type;
    const int64_t col = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * VecSize;
    if (col >= inner) return;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t channel = row % channels;
        const int64_t batch = batch_repeated ? 0 : row / channels;
        const M b = static_cast<M>(
            broadcast[batch * batch_stride + channel * channel_stride]);
        const int64_t offset = row * inner + col;
        const TPVecPack<T, VecSize> value =
            *reinterpret_cast<const TPVecPack<T, VecSize>*>(full + offset);
        TPVecPack<T, VecSize> output;
#pragma unroll
        for (int i = 0; i < VecSize; ++i) {
            output.v[i] = static_cast<T>(BroadcastFirst
                ? op(b, static_cast<M>(value.v[i]), alpha)
                : op(static_cast<M>(value.v[i]), b, alpha));
        }
        *reinterpret_cast<TPVecPack<T, VecSize>*>(result + offset) = output;
    }
}

template <typename T, typename B, bool BroadcastFirst, typename Op>
bool try_binary_channel_broadcast_mixed_pair(
    const Tensor& full, const Tensor& broadcast, Tensor& result,
    float alpha, Op op) {
    if (full.dim() != 4 || broadcast.dim() != 4 || result.dim() != 4) return false;
    if (full.shape() != result.shape() || full.dtype() != result.dtype()) return false;
    if (broadcast.size(0) != result.size(0) && broadcast.size(0) != 1) return false;
    if (broadcast.size(1) != result.size(1) || broadcast.size(2) != 1 ||
        broadcast.size(3) != 1) {
        return false;
    }
    if (!full.device().is_cuda() || !broadcast.device().is_cuda() ||
        !result.device().is_cuda() || !full.is_contiguous() ||
        !result.is_contiguous() || broadcast.stride(1) != 1 ||
        (broadcast.size(0) == result.size(0) && broadcast.stride(0) < 0)) {
        return false;
    }
    const int64_t channels = result.size(1);
    const int64_t rows = result.size(0) * channels;
    const int64_t inner = result.size(2) * result.size(3);
    const bool batch_repeated = broadcast.size(0) != result.size(0);
    const int64_t batch_stride = broadcast.stride(0);
    const int64_t channel_stride = broadcast.stride(1);
    const auto stream = getCurrentCUDAStream().stream();
    const auto launch = [&]<int VecSize>() {
        const int64_t groups = inner / VecSize;
        const int threads = std::min<int64_t>(
            128, std::max<int64_t>(32, ((groups + 31) / 32) * 32));
        dim3 block(static_cast<unsigned>(threads));
        dim3 grid(
            static_cast<unsigned>((groups + threads - 1) / threads),
            static_cast<unsigned>(std::min<int64_t>(rows, 65535)));
        binary_channel_broadcast_mixed_vec_kernel<T, B, BroadcastFirst, Op, VecSize>
            <<<grid, block, 0, stream>>>(
                inner, rows, channels, batch_stride, channel_stride,
                batch_repeated, broadcast.data_ptr<B>(), full.data_ptr<T>(),
                result.data_ptr<T>(), alpha, op);
        CUDA_CHECK(cudaGetLastError());
    };
    const uintptr_t full_address = reinterpret_cast<uintptr_t>(full.data_ptr());
    const uintptr_t result_address = reinterpret_cast<uintptr_t>(result.data_ptr());
    if (inner % 8 == 0 &&
        ((full_address | result_address) % (sizeof(T) * 8)) == 0) {
        launch.template operator()<8>();
        return true;
    }
    if (inner % 4 == 0 &&
        ((full_address | result_address) % (sizeof(T) * 4)) == 0) {
        launch.template operator()<4>();
        return true;
    }
    return false;
}

template <typename B, bool BroadcastFirst, typename Op>
bool try_binary_channel_broadcast_pair(
    const Tensor& full, const Tensor& broadcast, Tensor& result,
    float alpha, Op op) {
    if (full.dim() != 4 || broadcast.dim() != 4 || result.dim() != 4) return false;
    if (full.shape() != result.shape() || full.dtype() != DType::Float32 ||
        result.dtype() != DType::Float32) {
        return false;
    }
    if (broadcast.size(0) != result.size(0) && broadcast.size(0) != 1) return false;
    if (broadcast.size(1) != result.size(1) || broadcast.size(2) != 1 ||
        broadcast.size(3) != 1) {
        return false;
    }
    if (!full.device().is_cuda() || !broadcast.device().is_cuda() ||
        !result.device().is_cuda() || !full.is_contiguous() ||
        !result.is_contiguous() || broadcast.stride(1) != 1 ||
        (broadcast.size(0) == result.size(0) && broadcast.stride(0) < 0)) {
        return false;
    }
    const int64_t channels = result.size(1);
    const int64_t rows = result.size(0) * channels;
    const int64_t inner = result.size(2) * result.size(3);
    const bool batch_repeated = broadcast.size(0) != result.size(0);
    const int64_t batch_stride = broadcast.stride(0);
    const int64_t channel_stride = broadcast.stride(1);
    const auto stream = getCurrentCUDAStream().stream();
    const auto launch = [&]<int VecSize>() {
        const int64_t groups = inner / VecSize;
        const int threads = std::min<int64_t>(
            128, std::max<int64_t>(32, ((groups + 31) / 32) * 32));
        dim3 block(static_cast<unsigned>(threads));
        dim3 grid(
            static_cast<unsigned>((groups + threads - 1) / threads),
            static_cast<unsigned>(std::min<int64_t>(rows, 65535)));
        binary_channel_broadcast_vec_kernel<B, BroadcastFirst, Op, VecSize>
            <<<grid, block, 0, stream>>>(
                inner, rows, channels, batch_stride, channel_stride,
                batch_repeated, broadcast.data_ptr<B>(), full.data_ptr<float>(),
                result.data_ptr<float>(), alpha, op);
        CUDA_CHECK(cudaGetLastError());
    };
    const uintptr_t full_address = reinterpret_cast<uintptr_t>(full.data_ptr());
    const uintptr_t result_address = reinterpret_cast<uintptr_t>(result.data_ptr());
    if (inner % 8 == 0 &&
        ((full_address | result_address) % (sizeof(float) * 8)) == 0) {
        launch.template operator()<8>();
        return true;
    }
    if (inner % 4 == 0 &&
        ((full_address | result_address) % (sizeof(float) * 4)) == 0) {
        launch.template operator()<4>();
        return true;
    }
    return false;
}

template <typename Op>
bool try_binary_channel_broadcast(
    const Tensor& left, const Tensor& right, Tensor& result,
    float alpha, Op op) {
    const bool left_full = left.dim() == 4 && left.shape() == result.shape();
    const bool right_full = right.dim() == 4 && right.shape() == result.shape();
    if (left_full == right_full) return false;
    const Tensor& full = left_full ? left : right;
    const Tensor& broadcast = left_full ? right : left;
    if (broadcast.dtype() == DType::Float32) {
        if (full.dtype() == DType::Float16 && result.dtype() == DType::Float16) {
            return left_full
                ? try_binary_channel_broadcast_mixed_pair<tensorplay::Half, float, false, Op>(
                    full, broadcast, result, alpha, op)
                : try_binary_channel_broadcast_mixed_pair<tensorplay::Half, float, true, Op>(
                    full, broadcast, result, alpha, op);
        }
        if (full.dtype() == DType::BFloat16 && result.dtype() == DType::BFloat16) {
            return left_full
                ? try_binary_channel_broadcast_mixed_pair<tensorplay::BFloat16, float, false, Op>(
                    full, broadcast, result, alpha, op)
                : try_binary_channel_broadcast_mixed_pair<tensorplay::BFloat16, float, true, Op>(
                    full, broadcast, result, alpha, op);
        }
        return left_full
            ? try_binary_channel_broadcast_pair<float, false, Op>(
                full, broadcast, result, alpha, op)
            : try_binary_channel_broadcast_pair<float, true, Op>(
                full, broadcast, result, alpha, op);
    }
    if (broadcast.dtype() == DType::Float16) {
        if (full.dtype() == DType::Float16 && result.dtype() == DType::Float16) {
            return left_full
                ? try_binary_channel_broadcast_mixed_pair<tensorplay::Half, tensorplay::Half, false, Op>(
                    full, broadcast, result, alpha, op)
                : try_binary_channel_broadcast_mixed_pair<tensorplay::Half, tensorplay::Half, true, Op>(
                    full, broadcast, result, alpha, op);
        }
        return left_full
            ? try_binary_channel_broadcast_pair<tensorplay::Half, false, Op>(
                full, broadcast, result, alpha, op)
            : try_binary_channel_broadcast_pair<tensorplay::Half, true, Op>(
                full, broadcast, result, alpha, op);
    }
    if (broadcast.dtype() == DType::BFloat16) {
        if (full.dtype() == DType::BFloat16 && result.dtype() == DType::BFloat16) {
            return left_full
                ? try_binary_channel_broadcast_mixed_pair<tensorplay::BFloat16, tensorplay::BFloat16, false, Op>(
                    full, broadcast, result, alpha, op)
                : try_binary_channel_broadcast_mixed_pair<tensorplay::BFloat16, tensorplay::BFloat16, true, Op>(
                    full, broadcast, result, alpha, op);
        }
        return left_full
            ? try_binary_channel_broadcast_pair<tensorplay::BFloat16, false, Op>(
                full, broadcast, result, alpha, op)
            : try_binary_channel_broadcast_pair<tensorplay::BFloat16, true, Op>(
                full, broadcast, result, alpha, op);
    }
    return false;
}

// --- Iterator-driven generic binary path ---
//
// The slow lane under the same-shape vectorized and row-segment fast paths:
// the TensorIterator supplies the coalesced iteration shape and per-operand
// byte strides, and the launch machinery picks the vectorized, unrolled, or
// offset-calculated strided schedule.  Functors compute in their own
// parameter type (float for half-precision storage, matching the accumulate
// contract of the direct kernels); dynamic casting bridges memory dtypes on
// load and store.  A CPU scalar operand (0-dim CPU tensor) is folded into
// the functor at that precision instead of being materialized on device.

template <typename T>
struct IterAddFunctor {
    T alpha;
    __device__ T operator()(T a, T b) const { return a + alpha * b; }
};

template <typename T>
struct IterSubFunctor {
    T alpha;
    __device__ T operator()(T a, T b) const { return a - alpha * b; }
};

template <typename T>
struct IterMulFunctor {
    // Kept so every binary functor shares one construction form; unused in
    // the computation.
    T alpha;
    __device__ T operator()(T a, T b) const { return a * b; }
};

template <typename T>
struct IterDivFunctor {
    // Kept so every binary functor shares one construction form; unused in
    // the computation.
    T alpha;
    __device__ T operator()(T a, T b) const { return a / b; }
};

// Computes y = op(x1, x2) over the iterator with the opmath compute type of
// the output dtype (float for half storage, the dtype itself otherwise).
// The scalar rides in the functor at compute precision, so CPU scalar
// operands fold instead of materializing on device.
template <template <typename> class FunctorT>
inline void run_binary_iter(TensorIteratorBase& iter, const Scalar& alpha) {
    switch (iter.dtype(0)) {
        case DType::Float32:
            opmath_gpu_kernel_with_scalars<float, float, float>(
                iter, FunctorT<float>{alpha.to<float>()});
            break;
        case DType::Float64:
            opmath_gpu_kernel_with_scalars<double, double, double>(
                iter, FunctorT<double>{alpha.to<double>()});
            break;
        case DType::Float16:
        case DType::BFloat16:
            opmath_gpu_kernel_with_scalars<float, float, float>(
                iter, FunctorT<float>{alpha.to<float>()});
            break;
        case DType::UInt8:
            opmath_gpu_kernel_with_scalars<uint8_t, uint8_t, uint8_t>(
                iter, FunctorT<uint8_t>{alpha.to<uint8_t>()});
            break;
        case DType::Int8:
            opmath_gpu_kernel_with_scalars<int8_t, int8_t, int8_t>(
                iter, FunctorT<int8_t>{alpha.to<int8_t>()});
            break;
        case DType::Int16:
            opmath_gpu_kernel_with_scalars<int16_t, int16_t, int16_t>(
                iter, FunctorT<int16_t>{alpha.to<int16_t>()});
            break;
        case DType::Int32:
            opmath_gpu_kernel_with_scalars<int, int, int>(
                iter, FunctorT<int>{alpha.to<int>()});
            break;
        case DType::Int64:
            opmath_gpu_kernel_with_scalars<int64_t, int64_t, int64_t>(
                iter, FunctorT<int64_t>{alpha.to<int64_t>()});
            break;
        default:
            TP_THROW(NotImplementedError, "CUDA binary kernel: unsupported dtype");
    }
}

// The output allocates on the first non-CPU operand device: a CPU scalar
// operand folds inside the kernel instead of anchoring the result device.
inline Device common_result_device(const Tensor& a, const Tensor& b) {
    if (!a.device().is_cpu()) return a.device();
    if (!b.device().is_cpu()) return b.device();
    return a.device();
}

inline TensorIterator make_binary_iter(const Tensor& out, const Tensor& a,
                                       const Tensor& b) {
    return TensorIteratorConfig()
        .allow_cpu_scalars(true)
        .check_all_same_dtype(false)
        .add_output(out)
        .add_input(a)
        .add_input(b)
        .build();
}

inline TensorIterator make_scalar_iter(const Tensor& out, const Tensor& input,
                                       const Scalar& value) {
    Tensor scalar_tensor({}, value, Device(DeviceType::CPU));
    return TensorIteratorConfig()
        .allow_cpu_scalars(true)
        .check_all_same_dtype(false)
        .add_output(out)
        .add_input(input)
        .add_owned_input(scalar_tensor)
        .build();
}

// A same-shape elementwise stream writes each output line once and never reads
// it back, so the store is marked evict-first: the space it would occupy in
// cache is better spent holding the operands the next block still has to
// fetch.  The pack is a 16-byte vector whenever the path took one.
template <typename PackT>
__device__ inline void store_pack_streaming(PackT* dst, const PackT& value) {
    if constexpr (sizeof(PackT) == 16) {
        tp_stcs(reinterpret_cast<uint4*>(dst),
                *reinterpret_cast<const uint4*>(&value));
    } else {
        *dst = value;
    }
}

// The same mark on a single element, for the paths that walk columns one at a
// time.  A line the row engine writes is never read back, so it is the part of
// the cache a later launch can least afford to have held.
template <typename T>
__device__ inline void store_val_streaming(T* dst, const T& value) {
    if constexpr (sizeof(T) == 16) {
        tp_stcs(reinterpret_cast<uint4*>(dst),
                *reinterpret_cast<const uint4*>(&value));
    } else if constexpr (sizeof(T) == 8) {
        tp_stcs(reinterpret_cast<uint2*>(dst),
                *reinterpret_cast<const uint2*>(&value));
    } else if constexpr (sizeof(T) == 4) {
        tp_stcs(reinterpret_cast<unsigned*>(dst),
                *reinterpret_cast<const unsigned*>(&value));
    } else {
        *dst = value;
    }
}

inline int cached_sm_count(int device_index) {
    static constexpr int kMaxDevices = 64;
    static std::atomic<int> per_device[kMaxDevices]{};
    if (device_index < 0 || device_index >= kMaxDevices) return 0;
    std::atomic<int>& cached = per_device[device_index];
    const int known = cached.load(std::memory_order_relaxed);
    if (known != 0) return known > 0 ? known : 0;
    int count = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount,
                               device_index) != cudaSuccess) {
        count = -1;
    }
    cached.store(count, std::memory_order_relaxed);
    return count > 0 ? count : 0;
}

template <typename T, int VecSize, typename Op, bool Streaming>
__global__ void binary_same_shape_vectorized_kernel(
    int n, const T* __restrict__ a, const T* __restrict__ b,
    T* __restrict__ y, typename BinaryOpMath<T>::type alpha, Op op) {
    using M = typename BinaryOpMath<T>::type;
    using PackT = TPVecPack<T, VecSize>;
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
                         static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = static_cast<uint32_t>(blockDim.x) * static_cast<uint32_t>(gridDim.x);
    const uint32_t vec_n = static_cast<uint32_t>(n / VecSize);
    const PackT* sa = reinterpret_cast<const PackT*>(a);
    const PackT* sb = reinterpret_cast<const PackT*>(b);
    PackT* sy = reinterpret_cast<PackT*>(y);
    uint32_t i = tid;
    // Two packs in flight per thread hides DRAM latency on sustained streams.
    for (; vec_n > stride && i < vec_n - stride; i += 2 * stride) {
        const PackT pa0 = Streaming ? load_vec_streaming(sa + i) : sa[i];
        const PackT pb0 = Streaming ? load_vec_streaming(sb + i) : sb[i];
        const PackT pa1 = Streaming ? load_vec_streaming(sa + i + stride) : sa[i + stride];
        const PackT pb1 = Streaming ? load_vec_streaming(sb + i + stride) : sb[i + stride];
        PackT po0, po1;
#pragma unroll
        for (int v = 0; v < VecSize; ++v) {
            po0.v[v] = static_cast<T>(op(static_cast<M>(pa0.v[v]), static_cast<M>(pb0.v[v]), static_cast<M>(alpha)));
            po1.v[v] = static_cast<T>(op(static_cast<M>(pa1.v[v]), static_cast<M>(pb1.v[v]), static_cast<M>(alpha)));
        }
        store_pack_streaming(sy + i, po0);
        store_pack_streaming(sy + i + stride, po1);
    }
    for (; i < vec_n; i += stride) {
        const PackT pa = Streaming ? load_vec_streaming(sa + i) : sa[i];
        const PackT pb = Streaming ? load_vec_streaming(sb + i) : sb[i];
        PackT po;
#pragma unroll
        for (int v = 0; v < VecSize; ++v)
            po.v[v] = static_cast<T>(op(static_cast<M>(pa.v[v]), static_cast<M>(pb.v[v]), static_cast<M>(alpha)));
        store_pack_streaming(sy + i, po);
    }
    // Tail elements past the last full vector, one per thread.
    for (uint32_t j = vec_n * static_cast<uint32_t>(VecSize) + tid; j < static_cast<uint32_t>(n); j += stride) {
        y[j] = static_cast<T>(op(static_cast<M>(a[j]), static_cast<M>(b[j]), static_cast<M>(alpha)));
    }
}

template <typename T, typename Op>
inline bool launch_binary_vec(
    int64_t count, const Tensor& a, const Tensor& b, Tensor& y,
    typename BinaryOpMath<T>::type alpha, Op op, cudaStream_t stream) {
    // Beyond a countable run the general loop engine takes over: it walks 64-bit
    // indices, where the extra instructions are lost in the address arithmetic.
    if (count > std::numeric_limits<int>::max()) return false;
    const int n = static_cast<int>(count);
#if defined(USE_COREX) || defined(__ILUVATAR__)
    // 64-lane wavefront architecture: 4 bytes per lane (256-byte wave
    // transaction) with 256 threads per block saturates HBM bandwidth.
    constexpr int kVec = sizeof(T) >= 4 ? 1 : static_cast<int>(4 / sizeof(T));
    const T* pa = a.data_ptr<T>();
    const T* pb = b.data_ptr<T>();
    T* py = y.data_ptr<T>();
    const uintptr_t align_mask = sizeof(T) * kVec - 1;
    if ((reinterpret_cast<uintptr_t>(pa) | reinterpret_cast<uintptr_t>(pb) |
         reinterpret_cast<uintptr_t>(py)) & align_mask) return false;

    dim3 block(256);
    const int vec_n = n / kVec;
    const int want = (vec_n + static_cast<int>(block.x) - 1) / static_cast<int>(block.x);
    dim3 grid(static_cast<unsigned>(want < 1 ? 1 : want));
    binary_same_shape_vectorized_kernel<T, kVec, Op, false>
        <<<grid, block, 0, stream>>>(n, pa, pb, py, alpha, op);
    return true;
#else
    // One 16-byte pack per thread: the widest single load/store transaction, so
    // the address stream is one pack per operand regardless of element type.
    constexpr int kVec = 16 / sizeof(T);
    const T* pa = a.data_ptr<T>();
    const T* pb = b.data_ptr<T>();
    T* py = y.data_ptr<T>();
    const uintptr_t align_mask = sizeof(T) * kVec - 1;
    if ((reinterpret_cast<uintptr_t>(pa) | reinterpret_cast<uintptr_t>(pb) |
         reinterpret_cast<uintptr_t>(py)) & align_mask) return false;

#if defined(USE_METAX)
    dim3 block(256);
#else
    dim3 block(128);
#endif
    const int vec_n = n / kVec;
    const int raw_blocks = (vec_n + static_cast<int>(block.x) - 1) / static_cast<int>(block.x);
    const CUDAStream launch_stream = getCurrentCUDAStream();
    int want = raw_blocks;
#if !defined(USE_METAX)
    // Halve large grids so every thread issues two packs in flight with no
    // persistent-loop tail wave.
    const int sm_count = cached_sm_count(launch_stream.device_index());
    if (sm_count > 0 && raw_blocks >= sm_count * 16) {
        want = (raw_blocks + 1) / 2;
    }
#endif
    dim3 grid(static_cast<unsigned>(want < 1 ? 1 : want));
    const int64_t l2_bytes = loop_l2_cache_bytes(launch_stream.device_index());
    const bool streaming =
        l2_bytes > 0 &&
        static_cast<int64_t>(n) * (3 * static_cast<int64_t>(sizeof(T))) >=
            kStreamL2Factor * l2_bytes;
    if (streaming) {
        binary_same_shape_vectorized_kernel<T, kVec, Op, true>
            <<<grid, block, 0, stream>>>(n, pa, pb, py, alpha, op);
    } else {
        binary_same_shape_vectorized_kernel<T, kVec, Op, false>
            <<<grid, block, 0, stream>>>(n, pa, pb, py, alpha, op);
    }
    return true;
#endif
}

// Returns true when the vectorized kernel was launched.  Contiguous operands
// with full numel overlap make get_offset(i) == i for every input.
template <typename Op>
inline bool try_binary_vectorized(
    int64_t n, const Tensor& a, const Tensor& b, Tensor& y,
    const Scalar& alpha, Op op) {
    if (n <= 0) return false;
    if (!a.is_contiguous() || !b.is_contiguous() || !y.is_contiguous()) return false;
    if (a.numel() != n || b.numel() != n) return false;

    const auto stream = getCurrentCUDAStream().stream();
    switch (y.dtype()) {
        case DType::Float32: return launch_binary_vec<float>(n, a, b, y, alpha.to<float>(), op, stream);
        case DType::Float64: return launch_binary_vec<double>(n, a, b, y, alpha.to<double>(), op, stream);
        case DType::Float16: return launch_binary_vec<tensorplay::Half>(n, a, b, y, alpha.to<float>(), op, stream);
        case DType::BFloat16: return launch_binary_vec<tensorplay::BFloat16>(n, a, b, y, alpha.to<float>(), op, stream);
        case DType::Int32: return launch_binary_vec<int>(n, a, b, y, alpha.to<int>(), op, stream);
        case DType::Int64: return launch_binary_vec<int64_t>(n, a, b, y, alpha.to<int64_t>(), op, stream);
        default: return false;
    }
}

// --- A scalar operand folded into the launch ---
//
// When the other side of a binary op is a number rather than a tensor, the
// value can ride in the kernel arguments: no one-element operand is staged on
// the device, and the run becomes one pack in and one pack out per thread --
// the copy pattern.  A CPU scalar is already a value at this point, so nothing
// has to be copied to use this.  Non-contiguous or short shapes keep the
// general iterator.

template <typename T, int VecSize, typename Op, bool Streaming>
__global__ void binary_value_vectorized_kernel(
    int n, const T* __restrict__ a, T* __restrict__ y,
    typename BinaryOpMath<T>::type alpha,
    typename BinaryOpMath<T>::type value, Op op) {
    using M = typename BinaryOpMath<T>::type;
    using PackT = TPVecPack<T, VecSize>;
    const int vec_n = n / VecSize;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < vec_n; i += stride) {
        const PackT* sa = reinterpret_cast<const PackT*>(a + i * VecSize);
        const PackT pa = Streaming ? load_vec_streaming(sa) : *sa;
        PackT po;
#pragma unroll
        for (int v = 0; v < VecSize; ++v)
            po.v[v] = static_cast<T>(op(static_cast<M>(pa.v[v]), value, alpha));
        store_pack_streaming(reinterpret_cast<PackT*>(y + i * VecSize), po);
    }
    // Elements past the last full pack, one per thread.
    for (int j = vec_n * VecSize + tid; j < n; j += stride) {
        y[j] = static_cast<T>(op(static_cast<M>(a[j]), value, alpha));
    }
}

template <typename T, typename Op>
inline bool launch_binary_value(
    int64_t count, const Tensor& a, Tensor& y,
    typename BinaryOpMath<T>::type alpha,
    typename BinaryOpMath<T>::type value, Op op, cudaStream_t stream) {
    if (count > std::numeric_limits<int>::max()) return false;
    if (!a.is_contiguous() || !y.is_contiguous()) return false;
    if (a.numel() != count || y.numel() != count) return false;
    const int n = static_cast<int>(count);
    constexpr int kVec = 16 / sizeof(T);
    const uintptr_t align_mask = sizeof(T) * kVec - 1;
    const T* pa = a.data_ptr<T>();
    T* py = y.data_ptr<T>();
    if ((reinterpret_cast<uintptr_t>(pa) | reinterpret_cast<uintptr_t>(py)) &
        align_mask) {
        return false;
    }
    const int vec_n = n / kVec;
    dim3 block(128);
    const int want = (vec_n + static_cast<int>(block.x) - 1) /
                     static_cast<int>(block.x);
    dim3 grid(static_cast<unsigned>(want < 1 ? 1 : want));
    const CUDAStream launch_stream = getCurrentCUDAStream();
    const int64_t l2_bytes = loop_l2_cache_bytes(launch_stream.device_index());
    const bool streaming =
        l2_bytes > 0 &&
        static_cast<int64_t>(n) * (2 * static_cast<int64_t>(sizeof(T))) >=
            kStreamL2Factor * l2_bytes;
    if (streaming) {
        binary_value_vectorized_kernel<T, kVec, Op, true>
            <<<grid, block, 0, stream>>>(n, pa, py, alpha, value, op);
    } else {
        binary_value_vectorized_kernel<T, kVec, Op, false>
            <<<grid, block, 0, stream>>>(n, pa, py, alpha, value, op);
    }
    return true;
}

template <typename Op>
inline bool try_binary_value(int64_t n, const Tensor& a, Tensor& y,
                             const Scalar& alpha, const Scalar& value, Op op) {
    if (n <= 0) return false;
    const auto stream = getCurrentCUDAStream().stream();
    switch (y.dtype()) {
        case DType::Float32:
            return launch_binary_value<float>(n, a, y, alpha.to<float>(),
                                              value.to<float>(), op, stream);
        case DType::Float64:
            return launch_binary_value<double>(n, a, y, alpha.to<double>(),
                                               value.to<double>(), op, stream);
        case DType::Float16:
            return launch_binary_value<tensorplay::Half>(
                n, a, y, alpha.to<float>(), value.to<float>(), op, stream);
        case DType::BFloat16:
            return launch_binary_value<tensorplay::BFloat16>(
                n, a, y, alpha.to<float>(), value.to<float>(), op, stream);
        case DType::Int32:
            return launch_binary_value<int>(n, a, y, alpha.to<int>(),
                                            value.to<int>(), op, stream);
        case DType::Int64:
            return launch_binary_value<int64_t>(n, a, y, alpha.to<int64_t>(),
                                                value.to<int64_t>(), op, stream);
        default:
            return false;
    }
}

// --- Three-operand (addc) fast path ---
//
// The addc family reads three inputs and writes one output, so the two-operand
// vectorized kernel does not apply.  When every operand is contiguous with the
// full output extent, the broadcast offset is the identity and the same packed
// access pattern works with one more load; the general broadcast kernel stays
// for the shapes that actually stretch a dimension.

// --- Row-segment broadcast fast path ---
//
// Tensor broadcasting only ever stretches size-1 dimensions, so inside any
// (outer, inner) row of the contiguous output each operand address is its
// row base plus a fixed per-column stride.  The rank-sized coordinate
// decomposition therefore runs once per row instead of once per element, and
// the inner walk stays unit-stride across the warp.  Rows are distributed
// over blockIdx.y (with a grid-stride walk when rows exceed the y-limit).

template <typename T, typename Op>
__global__ void binary_row_broadcast_kernel(
    int64_t inner, int64_t rows,
    const T* __restrict__ a, TensorDesc a_desc,
    const T* __restrict__ b, TensorDesc b_desc,
    T* __restrict__ y, TensorDesc y_desc, typename BinaryOpMath<T>::type alpha,
    Op op) {
    using M = typename BinaryOpMath<T>::type;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col0 >= inner) return;
    const int64_t a_col_stride = a_desc.strides[a_desc.ndim - 1];
    const int64_t b_col_stride = b_desc.strides[b_desc.ndim - 1];
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t row_lin = row * inner;
        const int64_t a_base = get_row_offset(row, a_desc, y_desc);
        const int64_t b_base = get_row_offset(row, b_desc, y_desc);
        for (int64_t col = col0; col < inner;
             col += static_cast<int64_t>(blockDim.x) * gridDim.x) {
            y[row_lin + col] = static_cast<T>(op(
                static_cast<M>(a[a_base + col * a_col_stride]),
                static_cast<M>(b[b_base + col * b_col_stride]),
                static_cast<M>(alpha)));
        }
    }
}

// Vectorized variant: each thread owns one vec4 group of columns of one row,
// so stores issue as single wide transactions and the row-base offsets are
// computed once per row.  An operand with a unit column stride is loaded as
// one vec4 (its row base stays aligned whenever every outer stride is a
// multiple of the vector width, which the launch checks); a size-1 innermost
// dim is a row-constant splat loaded once.  An operand with neither shape is
// read per column with scalar loads, which coalesce across the warp regardless
// of its column stride.  `a_packed` reports whether the first operand's row
// base is vector aligned, so a unit column stride can use the packed load.
// Reads the VecSize columns starting at `col` of one row for an operand whose
// row base is `base` and whose column stride is the runtime `stride`.  A zero
// stride repeats the single element at the base, a vector-aligned unit stride
// reads one wide group, and any other stride falls back to one scalar load per
// column.  Every path writes the whole group, so the compiler can keep it in
// registers and never needs a local-memory slot for a partially loaded operand.
template <typename T, int VecSize, bool Splat>
__device__ __forceinline__ TPVecPack<T, VecSize> load_row_group(
    const T* __restrict__ ptr, int64_t base, int64_t col, int64_t stride,
    bool packed) {
    TPVecPack<T, VecSize> out;
    if constexpr (Splat) {
        const T value = ptr[base];
#pragma unroll
        for (int v = 0; v < VecSize; ++v) out.v[v] = value;
    } else if (packed) {
        out = *reinterpret_cast<const TPVecPack<T, VecSize>*>(ptr + base + col);
    } else {
#pragma unroll
        for (int v = 0; v < VecSize; ++v) out.v[v] = ptr[base + (col + v) * stride];
    }
    return out;
}

template <typename T, int VecSize, bool ASplat, bool BSplat, typename Op>
__global__ void binary_row_broadcast_vec_kernel(
    int64_t inner, int64_t rows,
    const T* __restrict__ a, TensorDesc a_desc,
    const T* __restrict__ b, TensorDesc b_desc,
    T* __restrict__ y, TensorDesc y_desc, typename BinaryOpMath<T>::type alpha,
    Op op, bool a_packed) {
    using M = typename BinaryOpMath<T>::type;
    const int64_t vec_inner = inner / VecSize;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col0 >= vec_inner) return;
    const int64_t col = col0 * VecSize;
    const int64_t a_col_stride = a_desc.strides[a_desc.ndim - 1];
    const int64_t b_col_stride = b_desc.strides[b_desc.ndim - 1];
    const bool a_packed_load = a_col_stride == 1 && a_packed;
    const bool b_packed_load = b_col_stride == 1;
    // The row base is the same for every lane of the row, and it is the only
    // part of the address that needs the coordinate decomposition.  Resolving
    // it once per row instead of once per lane keeps the divides off the
    // streaming path, where they otherwise cost more than the loads.
    __shared__ int64_t row_base[2];
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t row_lin = row * inner;
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            row_base[0] = get_row_offset(row, a_desc, y_desc);
            row_base[1] = get_row_offset(row, b_desc, y_desc);
        }
        __syncthreads();
        const int64_t a_base = row_base[0];
        const int64_t b_base = row_base[1];
        const TPVecPack<T, VecSize> av =
            load_row_group<T, VecSize, ASplat>(a, a_base, col, a_col_stride, a_packed_load);
        const TPVecPack<T, VecSize> bv =
            load_row_group<T, VecSize, BSplat>(b, b_base, col, b_col_stride, b_packed_load);
        TPVecPack<T, VecSize> po;
#pragma unroll
        for (int v = 0; v < VecSize; ++v) {
            po.v[v] = static_cast<T>(op(static_cast<M>(av.v[v]),
                                        static_cast<M>(bv.v[v]),
                                        static_cast<M>(alpha)));
        }
        store_pack_streaming(reinterpret_cast<TPVecPack<T, VecSize>*>(y + row_lin + col), po);
    }
}

// Specialized 3D outer-broadcast kernel for (D0, 1, K) op (1, D1, K) ->
// (D0, D1, K) (and swapped operand order).  Each thread caches the outer
// operand vector in registers across its D1 loop, reads the tiny inner slice
// through cache, and writes output lines with evict-first stores so writes do
// not evict the reused inner operand from L2.
template <typename T, int VecSize, bool Swap, typename Op>
__global__ void binary_outer3d_broadcast_vec_kernel(
    int64_t d0_count, int64_t d1_count, int64_t vec_k,
    const T* __restrict__ outer_ptr,
    const T* __restrict__ inner_ptr,
    T* __restrict__ y_ptr,
    typename BinaryOpMath<T>::type alpha, Op op) {
    using M = typename BinaryOpMath<T>::type;
    using PackT = TPVecPack<T, VecSize>;
    const int64_t col_vec =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col_vec >= vec_k) return;
    const PackT* outer_v = reinterpret_cast<const PackT*>(outer_ptr);
    const PackT* inner_v = reinterpret_cast<const PackT*>(inner_ptr);
    PackT* out_v = reinterpret_cast<PackT*>(y_ptr);
    const int64_t d1_start = static_cast<int64_t>(blockIdx.z);
    const int64_t d1_step = static_cast<int64_t>(gridDim.z);
    for (int64_t d0 = static_cast<int64_t>(blockIdx.y);
         d0 < d0_count; d0 += static_cast<int64_t>(gridDim.y)) {
        const PackT a_pack = outer_v[d0 * vec_k + col_vec];
        const int64_t y_base = d0 * d1_count * vec_k + col_vec;
        for (int64_t d1 = d1_start; d1 < d1_count; d1 += d1_step) {
            const PackT b_pack = inner_v[d1 * vec_k + col_vec];
            PackT po;
#pragma unroll
            for (int v = 0; v < VecSize; ++v) {
                const M av = static_cast<M>(a_pack.v[v]);
                const M bv = static_cast<M>(b_pack.v[v]);
                po.v[v] = static_cast<T>(
                    Swap ? op(bv, av, alpha) : op(av, bv, alpha));
            }
            store_pack_streaming(out_v + y_base + d1 * vec_k, po);
        }
    }
}

template <typename T, typename Op>
inline bool try_outer3d_broadcast(
    const Tensor& a, const Tensor& b, Tensor& y,
    typename BinaryOpMath<T>::type alpha, Op op, cudaStream_t stream) {
    if (y.dim() != 3 || a.dim() != 3 || b.dim() != 3) return false;
    if (!a.is_contiguous() || !b.is_contiguous() || !y.is_contiguous()) return false;
    if (a.dtype() != y.dtype() || b.dtype() != y.dtype()) return false;
    const int64_t d0 = y.size(0);
    const int64_t d1 = y.size(1);
    const int64_t k = y.size(2);
    if (d0 <= 0 || d1 <= 0 || k <= 0) return false;
    const bool ab_pattern =
        a.size(0) == d0 && a.size(1) == 1 && a.size(2) == k &&
        b.size(0) == 1 && b.size(1) == d1 && b.size(2) == k;
    const bool ba_pattern =
        !ab_pattern &&
        a.size(0) == 1 && a.size(1) == d1 && a.size(2) == k &&
        b.size(0) == d0 && b.size(1) == 1 && b.size(2) == k;
    if (!ab_pattern && !ba_pattern) return false;
    const char* yp = static_cast<const char*>(y.data_ptr());
    const char* ap = static_cast<const char*>(a.data_ptr());
    const char* bp = static_cast<const char*>(b.data_ptr());
    const size_t ybytes = static_cast<size_t>(y.numel()) * sizeof(T);
    const size_t abytes = static_cast<size_t>(a.numel()) * sizeof(T);
    const size_t bbytes = static_cast<size_t>(b.numel()) * sizeof(T);
    if ((yp < ap + abytes && ap < yp + ybytes) ||
        (yp < bp + bbytes && bp < yp + ybytes)) {
        return false;
    }
    constexpr int kVec = 16 / sizeof(T);
    if (kVec < 1 || (k % kVec) != 0) return false;
    constexpr uintptr_t align_mask = 15u;
    if ((reinterpret_cast<uintptr_t>(ap) |
         reinterpret_cast<uintptr_t>(bp) |
         reinterpret_cast<uintptr_t>(yp)) & align_mask) {
        return false;
    }
    const int64_t vec_k = k / kVec;
    const unsigned threads = std::min<unsigned>(
        256u, std::max<unsigned>(32u, static_cast<unsigned>(((vec_k + 31) / 32) * 32)));
    const int64_t blocks_x = (vec_k + threads - 1) / threads;
    const int64_t grid_y = std::min<int64_t>(d0, 65535);
    const CUDAStream launch_stream = getCurrentCUDAStream();
    const int sm_count = cached_sm_count(launch_stream.device_index());
    const int64_t target_blocks = sm_count > 0 ? static_cast<int64_t>(sm_count) * 6 : 512;
    const int64_t denom = std::max<int64_t>(1, blocks_x * grid_y);
    int64_t grid_z = (target_blocks + denom - 1) / denom;
    if (grid_z < 1) grid_z = 1;
    if (grid_z > d1) grid_z = d1;
    if (grid_z > 65535) grid_z = 65535;
    const dim3 grid(static_cast<unsigned>(blocks_x),
                    static_cast<unsigned>(grid_y),
                    static_cast<unsigned>(grid_z));
    if (ab_pattern) {
        binary_outer3d_broadcast_vec_kernel<T, kVec, false, Op>
            <<<grid, threads, 0, stream>>>(
                d0, d1, vec_k, a.data_ptr<T>(), b.data_ptr<T>(),
                y.data_ptr<T>(), alpha, op);
    } else {
        binary_outer3d_broadcast_vec_kernel<T, kVec, true, Op>
            <<<grid, threads, 0, stream>>>(
                d0, d1, vec_k, b.data_ptr<T>(), a.data_ptr<T>(),
                y.data_ptr<T>(), alpha, op);
    }
    return true;
}

// Flat specialization of the row-segment kernel for a rank-2 output: when an
// operand's row base is one row stride away from the previous row, the row
// coordinate falls straight out of blockIdx.y, so this kernel carries no
// coordinate math and keeps only the packed access pattern of the same-shape
// kernel.  An operand that repeats one element across the row (or the same
// row across the batch) contributes a splat scalar; the others are read as
// packed groups.
// Loads one packed group, or broadcasts the row-constant value when the
// operand repeats a single element across the row.
template <typename T, int VecSize, bool Splat>
__device__ __forceinline__ TPVecPack<T, VecSize> load_vec_group(
    const T* __restrict__ row_ptr, int64_t col) {
    TPVecPack<T, VecSize> pack;
    if constexpr (Splat) {
        const T value = row_ptr[0];
#pragma unroll
        for (int k = 0; k < VecSize; ++k) pack.v[k] = value;
    } else {
        pack = *reinterpret_cast<const TPVecPack<T, VecSize>*>(row_ptr + col);
    }
    return pack;
}

template <typename T, int VecSize, typename Op>
__device__ __forceinline__ void apply_vec_group(
    TPVecPack<T, VecSize> a, TPVecPack<T, VecSize> b,
    T* __restrict__ y, int64_t col,
    typename BinaryOpMath<T>::type alpha, Op op) {
    using M = typename BinaryOpMath<T>::type;
    TPVecPack<T, VecSize> out;
#pragma unroll
    for (int v = 0; v < VecSize; ++v) {
        out.v[v] = static_cast<T>(
            op(static_cast<M>(a.v[v]), static_cast<M>(b.v[v]), static_cast<M>(alpha)));
    }
    *reinterpret_cast<TPVecPack<T, VecSize>*>(y + col) = out;
}

// One packed group per thread keeps the row sweep at full occupancy. The
// splat flags are template parameters: a runtime flag forces the load and the
// branch to serialize, which costs about a percent on this streaming shape.
// Only the row coordinate is walked: the grid-stride keeps the launch legal
// when the row count passes the y-limit, and each row's base is one multiply
// away from the previous one.
template <typename T, int VecSize, bool ASplat, bool BSplat, typename Op>
__global__ void binary_row_flat_vec_kernel(
    int64_t rows, int64_t inner, int64_t vec_inner,
    const T* __restrict__ a, int64_t a_row_stride,
    const T* __restrict__ b, int64_t b_row_stride,
    T* __restrict__ y, typename BinaryOpMath<T>::type alpha, Op op) {
    const int64_t group =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= vec_inner) return;
    const int64_t col = group * VecSize;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const T* __restrict__ a_row = a + row * a_row_stride;
        const T* __restrict__ b_row = b + row * b_row_stride;
        T* __restrict__ y_row = y + row * inner;
        TPVecPack<T, VecSize> a0 = load_vec_group<T, VecSize, ASplat>(a_row, col);
        TPVecPack<T, VecSize> b0 = load_vec_group<T, VecSize, BSplat>(b_row, col);
        apply_vec_group<T, VecSize, Op>(a0, b0, y_row, col, alpha, op);
    }
}

// Scalar companion of the flat kernel, for rows the vector width does not
// divide.  A row shifted by one element (the difference of two views of the
// same row) has row bases that alternate out of phase with the store, so no
// fixed packing works; what still works is dropping the coordinate math: the
// row comes from blockIdx.y and each thread owns a run of columns, leaving one
// add, two loads and a store per element.  The second load usually hits
// cache, since the operands of a shifted pair overlap almost entirely.
template <typename T, bool ASplat, bool BSplat, bool Streaming, typename Op>
__global__ void binary_row_flat_scalar_kernel(
    int64_t rows, int inner,
    const T* __restrict__ a, int64_t a_row_stride,
    const T* __restrict__ b, int64_t b_row_stride,
    T* __restrict__ y, typename BinaryOpMath<T>::type alpha, Op op) {
    using M = typename BinaryOpMath<T>::type;
    constexpr int kColsPerThread = 2;
    // The walk along a row stays 32-bit.  The row base is the only 64-bit
    // offset, and the loop body costs one add and one compare per two columns,
    // which is where a wide counter shows up at the copy roof.
    const int step = blockDim.x * gridDim.x * kColsPerThread;
    const int col_start = (blockIdx.x * blockDim.x + threadIdx.x) * kColsPerThread;
    // The row grid-stride keeps the launch legal past the y-limit without
    // reintroducing the coordinate walk: a row base is still the previous base
    // plus one multiply.
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const T* __restrict__ a_row = a + row * a_row_stride;
        const T* __restrict__ b_row = b + row * b_row_stride;
        T* __restrict__ y_row = y + row * inner;
        for (int col = col_start; col < inner; col += step) {
#pragma unroll
            for (int k = 0; k < kColsPerThread; ++k) {
                const int c = col + k;
                if (c < inner) {
                    const M av = static_cast<M>(
                        ASplat ? a_row[0]
                               : (Streaming ? load_vec_streaming(a_row + c) : a_row[c]));
                    const M bv = static_cast<M>(
                        BSplat ? b_row[0]
                               : (Streaming ? load_vec_streaming(b_row + c) : b_row[c]));
                    const T out = static_cast<T>(op(av, bv, alpha));
                    if (Streaming) {
                        store_val_streaming(y_row + c, out);
                    } else {
                        y_row[c] = out;
                    }
                }
            }
        }
    }
}

// Flat-index twin of the scalar kernel, for shapes the vector width does not
// divide.  Walking the output as one contiguous run instead of row by row is
// what puts the store back on a line boundary: a row length the vector width
// does not divide makes every row base of the result start mid-line, so each
// 32-lane store straddles two lines, and a thread that owns a fixed pair of
// columns doubles the span one instruction covers.  Here a block owns a
// contiguous run and the two items of a thread sit blockDim.x apart, so one
// instruction moves 32 consecutive elements starting where the block started.
// The row then has to come back out of the index, which is a multiply-shift.
template <typename T, bool ASplat, bool BSplat, bool Streaming, typename Op>
__global__ void binary_flat_scalar_kernel(
    int n, int inner, detail::IntDividerU32 inner_div,
    const T* __restrict__ a, int64_t a_row_stride, int64_t a_delta,
    const T* __restrict__ b, int64_t b_row_stride, int64_t b_delta,
    T* __restrict__ y, typename BinaryOpMath<T>::type alpha, Op op) {
    using M = typename BinaryOpMath<T>::type;
    constexpr int kItemsPerThread = 2;
    const int nt = blockDim.x;
    const int run = nt * kItemsPerThread;
    for (int base = blockIdx.x * run; base < n; base += gridDim.x * run) {
        int idx = base + threadIdx.x;
#pragma unroll
        for (int k = 0; k < kItemsPerThread; ++k, idx += nt) {
            if (idx < n) {
                const int64_t row = inner_div.div(static_cast<uint32_t>(idx));
                const int64_t a_off = ASplat
                    ? row * a_row_stride
                    : static_cast<int64_t>(idx) + row * a_delta;
                const int64_t b_off = BSplat
                    ? row * b_row_stride
                    : static_cast<int64_t>(idx) + row * b_delta;
                const M av = static_cast<M>(
                    ASplat ? a[a_off]
                           : (Streaming ? load_vec_streaming(a + a_off) : a[a_off]));
                const M bv = static_cast<M>(
                    BSplat ? b[b_off]
                           : (Streaming ? load_vec_streaming(b + b_off) : b[b_off]));
                const T out = static_cast<T>(op(av, bv, alpha));
                if (Streaming) {
                    store_val_streaming(y + idx, out);
                } else {
                    y[idx] = out;
                }
            }
        }
    }
}

// A broadcast view of a contiguous block advances the operand by one constant
// offset per unit of the output row index, so its leading-dim block collapses
// to a single row stride.  The row index is mixed-radix over the output's outer
// dimensions, so the operand's stride at every varying dimension has to be the
// same multiple of that dimension's place value.  Returns false when a
// broadcast sits below the last dimension: the offset then varies with the row
// modulo a place value, which is not one stride, and the general kernel keeps
// the shape.
inline bool collapse_row_stride(const Tensor& y, const Tensor& operand,
                                int64_t& row_stride) {
    const int64_t out_ndim = y.dim();
    const int64_t lead = out_ndim - operand.dim();
    int64_t place = 1;  // product of the output sizes below the current dim
    int64_t unit = -1;  // common offset per output row, once seen
    for (int64_t d = out_ndim - 2; d >= 0; --d) {
        const int64_t ysize = y.size(d);
        int64_t ostride = 0;
        if (d >= lead) {
            const int64_t osize = operand.size(d - lead);
            if (osize != 1 && osize != ysize) return false;
            if (osize != 1) ostride = operand.stride(d - lead);
        }
        if (ysize > 1) {
            if (unit < 0) {
                if (place == 0 || ostride % place != 0) return false;
                unit = ostride / place;
            } else if (place == 0 || ostride / place != unit ||
                       ostride % place != 0) {
                return false;
            }
        }
        place *= ysize;
    }
    row_stride = (unit < 0) ? 0 : unit;
    return true;
}

// Launches a flat specialization when the output is a contiguous tensor whose
// leading dims collapse (each operand becomes a constant row stride) and the
// operands right-align to it.  A trailing size-1 dim makes an operand a per-row
// splat; a trailing dim equal to the row length is read either as packed groups
// (needs a row length and row bases the vector width divides) or, when the
// shape is not packable, one scalar column run per thread.  Returns false so the
// general row kernel (or the per-element kernel) takes the shape instead.
template <typename T, typename Op>
inline bool try_row_flat(
    int64_t inner, int64_t rows, const Tensor& a, const Tensor& b, Tensor& y,
    typename BinaryOpMath<T>::type alpha, Op op, cudaStream_t stream) {
    constexpr int kVec = 4;
    const uintptr_t align_mask = sizeof(T) * kVec - 1;
    // The column walk counts in 32 bits, so a row longer than a quarter of the
    // addressable run is left to the general kernel.
    if (inner > (1 << 30)) return false;
    if (rows <= 0 || a.dim() < 1 || b.dim() < 1) return false;
    if (a.dim() > y.dim() || b.dim() > y.dim()) return false;
    // Broadcasting contract, right-aligned: the trailing dim spans the row or
    // repeats one element, and the leading dims of each operand collapse to one
    // constant row stride.
    const bool a_full = a.size(-1) == inner;
    const bool b_full = b.size(-1) == inner;
    if (!a_full && a.size(-1) != 1) return false;
    if (!b_full && b.size(-1) != 1) return false;
    // Both kernels walk a row by adding one per column, so a row-spanning
    // operand has to be unit-stride along it.
    if (a_full && a.stride(-1) != 1) return false;
    if (b_full && b.stride(-1) != 1) return false;
    int64_t a_row_stride = 0;
    int64_t b_row_stride = 0;
    if (!collapse_row_stride(y, a, a_row_stride)) return false;
    if (!collapse_row_stride(y, b, b_row_stride)) return false;
    const bool packed = inner % kVec == 0 &&
        (reinterpret_cast<uintptr_t>(y.data_ptr<T>()) & align_mask) == 0 &&
        (!a_full || (a_row_stride % kVec == 0 &&
                     (reinterpret_cast<uintptr_t>(a.data_ptr<T>()) & align_mask) == 0)) &&
        (!b_full || (b_row_stride % kVec == 0 &&
                     (reinterpret_cast<uintptr_t>(b.data_ptr<T>()) & align_mask) == 0));

    // Short rows would leave most lanes idle in a full block; shrink the block
    // to a warp multiple that still covers the row.
    const int64_t groups = packed ? inner / kVec : inner / 2;
    unsigned threads = 256;
    if (groups < static_cast<int64_t>(threads)) {
        threads = static_cast<unsigned>(((groups + 31) / 32) * 32);
        if (threads == 0) threads = 32;
    }
    const int64_t blocks_x = (groups + threads - 1) / threads;
    if (blocks_x > 2147483647) return false;
    if (blocks_x == 0) return false;
    // Rows past the y-limit are picked up by the row grid-stride inside the
    // kernels, so only the launch size is clamped here.
    const int64_t grid_rows = rows < 65535 ? rows : 65535;
    dim3 grid(static_cast<unsigned>(blocks_x), static_cast<unsigned>(grid_rows));

    // A column of the walk reads at most one element of each full operand and
    // writes one result, so the run's traffic is known before the launch.  Past
    // several cache widths a line is never needed again once the thread has
    // moved on, which is when the evict-first marks pay.
    const CUDAStream launch_stream = getCurrentCUDAStream();
    const int64_t l2_bytes = loop_l2_cache_bytes(launch_stream.device_index());
    const int64_t per_column =
        static_cast<int64_t>(sizeof(T)) * (1 + (a_full ? 1 : 0) + (b_full ? 1 : 0));
    const bool streaming = l2_bytes > 0 &&
        inner * rows * per_column >= kStreamL2Factor * l2_bytes;

#define TP_ROW_SCALAR(A_SPLAT, B_SPLAT)                                      \
    do {                                                                     \
        if (streaming) {                                                     \
            binary_row_flat_scalar_kernel<T, A_SPLAT, B_SPLAT, true, Op>     \
                <<<grid, threads, 0, stream>>>(                              \
                    rows, static_cast<int>(inner), a.data_ptr<T>(),          \
                    a_row_stride, b.data_ptr<T>(), b_row_stride,             \
                    y.data_ptr<T>(), alpha, op);                             \
        } else {                                                             \
            binary_row_flat_scalar_kernel<T, A_SPLAT, B_SPLAT, false, Op>    \
                <<<grid, threads, 0, stream>>>(                              \
                    rows, static_cast<int>(inner), a.data_ptr<T>(),          \
                    a_row_stride, b.data_ptr<T>(), b_row_stride,             \
                    y.data_ptr<T>(), alpha, op);                             \
        }                                                                    \
    } while (0)

    // A row length the vector width does not divide leaves no aligned form for
    // the row-by-row walk, so hand the shape to the flat sweep.  It recovers
    // the row with a multiply-shift, which is only valid while the element
    // count stays inside the divider's 32-bit range; past that the row grid
    // carries the shape instead.
    const int64_t total = inner * rows;
    if (!packed && total <= static_cast<int64_t>(0x7fffffffLL)) {
        unsigned flat_threads = 256;
        if (total < static_cast<int64_t>(flat_threads) * 2) {
            const unsigned half =
                static_cast<unsigned>(total / 2 + 1);
            flat_threads = ((half + 31) / 32) * 32;
            if (flat_threads == 0) flat_threads = 32;
        }
        const int64_t flat_blocks =
            (total + static_cast<int64_t>(flat_threads) * 2 - 1) /
            (static_cast<int64_t>(flat_threads) * 2);
        if (flat_blocks <= 2147483647) {
            const dim3 flat_grid(static_cast<unsigned>(flat_blocks));
            const detail::IntDividerU32 inner_div(static_cast<uint32_t>(inner));
            const int64_t a_delta = a_row_stride - inner;
            const int64_t b_delta = b_row_stride - inner;

#define TP_ROW_FLAT(A_SPLAT, B_SPLAT)                                        \
            do {                                                             \
                if (streaming) {                                             \
                    binary_flat_scalar_kernel<T, A_SPLAT, B_SPLAT, true, Op> \
                        <<<flat_grid, flat_threads, 0, stream>>>(            \
                            static_cast<int>(total), static_cast<int>(inner),\
                            inner_div, a.data_ptr<T>(), a_row_stride,        \
                            a_delta, b.data_ptr<T>(), b_row_stride, b_delta, \
                            y.data_ptr<T>(), alpha, op);                     \
                } else {                                                     \
                    binary_flat_scalar_kernel<T, A_SPLAT, B_SPLAT, false, Op>\
                        <<<flat_grid, flat_threads, 0, stream>>>(            \
                            static_cast<int>(total), static_cast<int>(inner),\
                            inner_div, a.data_ptr<T>(), a_row_stride,        \
                            a_delta, b.data_ptr<T>(), b_row_stride, b_delta, \
                            y.data_ptr<T>(), alpha, op);                     \
                }                                                            \
            } while (0)

            if (a_full) {
                if (b_full) {
                    TP_ROW_FLAT(false, false);
                } else {
                    TP_ROW_FLAT(false, true);
                }
            } else if (b_full) {
                TP_ROW_FLAT(true, false);
            } else {
                TP_ROW_FLAT(true, true);
            }
#undef TP_ROW_FLAT
            return true;
        }
    }

    if (!packed) {
        if (a_full) {
            if (b_full) {
                TP_ROW_SCALAR(false, false);
            } else {
                TP_ROW_SCALAR(false, true);
            }
        } else if (b_full) {
            TP_ROW_SCALAR(true, false);
        } else {
            TP_ROW_SCALAR(true, true);
        }
        return true;
    }
#undef TP_ROW_SCALAR

    const int64_t vec_inner = inner / kVec;
    // The splat pattern is fixed for the whole launch, so select it at compile
    // time instead of branching per thread.
    if (a_full) {
        if (b_full) {
            binary_row_flat_vec_kernel<T, kVec, false, false, Op>
                <<<grid, threads, 0, stream>>>(
                    rows, inner, vec_inner, a.data_ptr<T>(), a_row_stride,
                    b.data_ptr<T>(), b_row_stride, y.data_ptr<T>(), alpha, op);
        } else {
            binary_row_flat_vec_kernel<T, kVec, false, true, Op>
                <<<grid, threads, 0, stream>>>(
                    rows, inner, vec_inner, a.data_ptr<T>(), a_row_stride,
                    b.data_ptr<T>(), b_row_stride, y.data_ptr<T>(), alpha, op);
        }
    } else if (b_full) {
        binary_row_flat_vec_kernel<T, kVec, true, false, Op>
            <<<grid, threads, 0, stream>>>(
                rows, inner, vec_inner, a.data_ptr<T>(), a_row_stride,
                b.data_ptr<T>(), b_row_stride, y.data_ptr<T>(), alpha, op);
    } else {
        binary_row_flat_vec_kernel<T, kVec, true, true, Op>
            <<<grid, threads, 0, stream>>>(
                rows, inner, vec_inner, a.data_ptr<T>(), a_row_stride,
                b.data_ptr<T>(), b_row_stride, y.data_ptr<T>(), alpha, op);
    }
    return true;
}

// A tiled row-segment kernel for outputs whose row is too short to fill a
// warp: a block owns `blockDim.y` whole rows, `threadIdx.x` picks the vector
// group inside the row, and the two row bases are resolved once per row into
// shared memory.  Every lane is on streaming work, and the coordinate
// decomposition stays off the per-element path.
template <typename T, int VecSize, bool ASplat, bool BSplat, typename Op>
__global__ void binary_row_tiled_vec_kernel(
    int64_t inner, int64_t rows, int64_t vec_inner,
    const T* __restrict__ a, TensorDesc a_desc,
    const T* __restrict__ b, TensorDesc b_desc,
    T* __restrict__ y, TensorDesc y_desc, typename BinaryOpMath<T>::type alpha,
    Op op, bool a_packed) {
    using M = typename BinaryOpMath<T>::type;
    extern __shared__ int64_t row_base[];  // two offsets per row of the block
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * blockDim.y;
    const int64_t row = row0 + threadIdx.y;
    // The last block can run past the row count.  A padding row is resolved
    // from the last real row so that every lane of the block reaches the
    // barrier below, and is dropped afterwards.
    const int64_t base_row = row < rows ? row : rows - 1;
    if (threadIdx.x == 0) {
        row_base[2 * threadIdx.y + 0] = get_row_offset(base_row, a_desc, y_desc);
        row_base[2 * threadIdx.y + 1] = get_row_offset(base_row, b_desc, y_desc);
    }
    __syncthreads();
    if (row >= rows || static_cast<int64_t>(threadIdx.x) >= vec_inner) return;
    const int64_t col = static_cast<int64_t>(threadIdx.x) * VecSize;
    const int64_t a_col_stride = a_desc.strides[a_desc.ndim - 1];
    const int64_t b_col_stride = b_desc.strides[b_desc.ndim - 1];
    const TPVecPack<T, VecSize> av = load_row_group<T, VecSize, ASplat>(
        a, row_base[2 * threadIdx.y + 0], col, a_col_stride,
        a_col_stride == 1 && a_packed);
    const TPVecPack<T, VecSize> bv = load_row_group<T, VecSize, BSplat>(
        b, row_base[2 * threadIdx.y + 1], col, b_col_stride,
        b_col_stride == 1);
    TPVecPack<T, VecSize> po;
#pragma unroll
    for (int v = 0; v < VecSize; ++v) {
        po.v[v] = static_cast<T>(op(static_cast<M>(av.v[v]),
                                    static_cast<M>(bv.v[v]),
                                    static_cast<M>(alpha)));
    }
    *reinterpret_cast<TPVecPack<T, VecSize>*>(y + row * inner + col) = po;
}

// Launch the tiled kernel when the wide vector group fits inside the row and
// both operands are reachable with one wide load per group.  Anything else
// keeps the scalar fallback.
template <typename T, typename Op>
inline bool launch_row_broadcast_tiled(
    int64_t inner, int64_t rows, const Tensor& a, const Tensor& b, Tensor& y,
    typename BinaryOpMath<T>::type alpha, Op op, cudaStream_t stream) {
    if (!y.is_contiguous()) return false;
    constexpr int kVec = 16 / sizeof(T);
    if (inner % kVec != 0) return false;
    const int64_t vec_inner = inner / kVec;
    if (vec_inner <= 0 || vec_inner > 32) return false;

    const TensorDesc y_desc = make_desc(y, static_cast<size_t>(y.dim()));
    const TensorDesc a_desc = make_desc(a, static_cast<size_t>(y.dim()));
    const TensorDesc b_desc = make_desc(b, static_cast<size_t>(y.dim()));
    const int64_t a_col_stride = a_desc.strides[a_desc.ndim - 1];
    const int64_t b_col_stride = b_desc.strides[b_desc.ndim - 1];
    // A row-constant operand is read once, a unit-stride one as a wide group;
    // a strided row would need one load per column, which the scalar fallback
    // already covers.
    if ((a_col_stride != 1 && a_col_stride != 0) ||
        (b_col_stride != 1 && b_col_stride != 0)) {
        return false;
    }

    const uintptr_t align_mask = sizeof(T) * kVec - 1;
    if (reinterpret_cast<uintptr_t>(y.data_ptr<T>()) & align_mask) return false;
    const auto row_bases_aligned = [&](const Tensor& t, const TensorDesc& d,
                                       int64_t col_stride) {
        if (col_stride == 0) return true;
        if (reinterpret_cast<uintptr_t>(t.data_ptr<T>()) & align_mask) {
            return false;
        }
        for (int dim = 0; dim < d.ndim - 1; ++dim) {
            if (d.sizes[dim] != 1 && d.strides[dim] % kVec != 0) return false;
        }
        return true;
    };
    const bool a_packed = row_bases_aligned(a, a_desc, a_col_stride);
    if (!row_bases_aligned(b, b_desc, b_col_stride)) return false;

    const int threads_y = static_cast<int>(
        std::max<int64_t>(1, 256 / vec_inner));
    dim3 block(static_cast<unsigned>(vec_inner), static_cast<unsigned>(threads_y));
    const int64_t blocks = (rows + threads_y - 1) / threads_y;
    if (blocks > 2147483647) return false;
    const dim3 grid(static_cast<unsigned>(blocks));
    const size_t shared = static_cast<size_t>(threads_y) * 2 * sizeof(int64_t);

    const bool a_splat = a_col_stride == 0;
    const bool b_splat = b_col_stride == 0;
#define TP_ROW_TILED(A_SPLAT, B_SPLAT)                                       \
    binary_row_tiled_vec_kernel<T, kVec, A_SPLAT, B_SPLAT, Op>               \
        <<<grid, block, shared, stream>>>(                                   \
            inner, rows, vec_inner, a.data_ptr<T>(), a_desc,                 \
            b.data_ptr<T>(), b_desc, y.data_ptr<T>(), y_desc, alpha, op,     \
            a_packed)
    if (a_splat) {
        if (b_splat) { TP_ROW_TILED(true, true); }
        else { TP_ROW_TILED(true, false); }
    } else {
        if (b_splat) { TP_ROW_TILED(false, true); }
        else { TP_ROW_TILED(false, false); }
    }
#undef TP_ROW_TILED
    return true;
}

// Returns true when the row-segment kernel handled the op.  Eligibility:
// contiguous output and operands whose dimensions are all full-length or 1
// (the broadcasting contract), with the output rank <= 1 or an inner row the
// threads can sweep.  Falls back to the generic per-element kernel otherwise.
template <typename T, typename Op>
inline bool try_binary_row_broadcast(
    int64_t n, const Tensor& a, const Tensor& b, Tensor& y,
    typename BinaryOpMath<T>::type alpha, Op op, cudaStream_t stream) {
    if (n == 0) return true;
    if (!y.is_contiguous()) return false;
    const int64_t inner = y.dim() > 0 ? y.size(y.dim() - 1) : 1;
    if (inner <= 0 || n % inner != 0) return false;
    const int64_t rows = n / inner;
    // The per-row kernels dedicate one block to a column slice of one row;
    // short inner rows starve most lanes (only `inner` of 256 threads fire)
    // and the block scheduler pays a full wave per row-slice.  A tiled launch
    // gives each block several whole rows instead, so the lanes stay busy and
    // the row coordinates are resolved once per row rather than once per lane.
    if (inner < 256 && rows > 4096) {
        if (y.dim() > CUDA_BROADCAST_MAX_DIMS ||
            a.dim() > static_cast<int>(y.dim()) ||
            b.dim() > static_cast<int>(y.dim())) {
            return false;
        }
        return launch_row_broadcast_tiled<T>(
            inner, rows, a, b, y, alpha, op, stream);
    }
    if (y.dim() > CUDA_BROADCAST_MAX_DIMS || a.dim() > static_cast<int>(y.dim()) ||
        b.dim() > static_cast<int>(y.dim())) {
        return false;
    }
    if (try_outer3d_broadcast<T>(a, b, y, alpha, op, stream)) {
        return true;
    }
    if (try_row_flat<T>(inner, rows, a, b, y, alpha, op, stream)) {
        return true;
    }
    const TensorDesc y_desc = make_desc(y, static_cast<size_t>(y.dim()));
    const TensorDesc a_desc = make_desc(a, static_cast<size_t>(y.dim()));
    const TensorDesc b_desc = make_desc(b, static_cast<size_t>(y.dim()));

    // A thread block handles a contiguous 16-byte group of columns of one row
    // so each lane issues the widest memory transaction supported for T.
    constexpr int kVec = 16 / sizeof(T);
    const int64_t b_col_stride = b_desc.strides[b_desc.ndim - 1];
    bool b_vec_ok = true;
    if (b_col_stride == 1) {
        // The vec4 b load spans columns [col0*4, col0*4+4) of one row, so the
        // row base must stay 4-element aligned for every row coordinate:
        // each contributing outer stride has to be a multiple of 4.
        for (int d = 0; d < b_desc.ndim - 1; ++d) {
            if (b_desc.sizes[d] != 1 && b_desc.strides[d] % kVec != 0) {
                b_vec_ok = false;
                break;
            }
        }
    }
    if (inner % kVec == 0 && b_vec_ok &&
        (reinterpret_cast<uintptr_t>(b.data_ptr<T>()) & (sizeof(T) * kVec - 1)) == 0 &&
        (reinterpret_cast<uintptr_t>(y.data_ptr<T>()) & (sizeof(T) * kVec - 1)) == 0) {
        // The first operand takes the packed load when its innermost stride is
        // unit and every outer stride leaves its row base vector aligned.  A
        // shape that fails either test is still served here, one scalar load
        // per column.
        const int64_t a_col_stride = a_desc.strides[a_desc.ndim - 1];
        bool a_packed = a_col_stride == 1;
        if (a_packed) {
            for (int d = 0; d < a_desc.ndim - 1; ++d) {
                if (a_desc.sizes[d] != 1 && a_desc.strides[d] % kVec != 0) {
                    a_packed = false;
                    break;
                }
            }
            if ((reinterpret_cast<uintptr_t>(a.data_ptr<T>()) &
                 (sizeof(T) * kVec - 1)) != 0) {
                a_packed = false;
            }
        }
        const int64_t vec_inner = inner / kVec;
        constexpr int threads_x = 128;
        const int64_t blocks_x = (vec_inner + threads_x - 1) / threads_x;
        // Enough blocks to fill the device several times over; rows beyond the
        // y-limit are picked up by the grid-stride walk.
        int64_t blocks_y = (rows + 1) / 2;
        if (blocks_y < 1) blocks_y = 1;
        if (blocks_y > 65535) blocks_y = 65535;
        dim3 grid(static_cast<unsigned>(blocks_x < 1 ? 1 : blocks_x),
                  static_cast<unsigned>(blocks_y));
        // A size-1 innermost dim makes that operand a row-constant splat, which
        // the whole launch shares; picking it here keeps the per-thread load out
        // of a runtime branch.
        const bool a_splat = a_col_stride == 0;
        const bool b_splat = b_desc.strides[b_desc.ndim - 1] == 0;
#define TP_ROW_BCAST(A_SPLAT, B_SPLAT)                                        \
        binary_row_broadcast_vec_kernel<T, kVec, A_SPLAT, B_SPLAT, Op>        \
            <<<grid, threads_x, 0, stream>>>(                                 \
                inner, rows, a.data_ptr<T>(), a_desc, b.data_ptr<T>(), b_desc, \
                y.data_ptr<T>(), y_desc, alpha, op, a_packed)
        if (a_splat) {
            TP_ROW_BCAST(true, false);
        } else if (b_splat) {
            TP_ROW_BCAST(false, true);
        } else {
            TP_ROW_BCAST(false, false);
        }
#undef TP_ROW_BCAST
        return true;
    }

    dim3 block(256);
    dim3 grid(static_cast<unsigned>((inner + block.x - 1) / block.x),
              static_cast<unsigned>(rows < 65535 ? rows : 65535));
    binary_row_broadcast_kernel<T, Op><<<grid, block, 0, stream>>>(
        inner, rows, a.data_ptr<T>(), a_desc, b.data_ptr<T>(), b_desc,
        y.data_ptr<T>(), y_desc, alpha, op);
    return true;
}

// Dtype fan-out for the row-segment broadcast kernel (binary add/sub/mul/div
// share one functor contract: (x, y, alpha)).
template <typename Op>
inline bool try_row_broadcast(int64_t n, const Tensor& a, const Tensor& b,
                              Tensor& y, const Scalar& alpha, Op op) {
    const auto stream = getCurrentCUDAStream().stream();
    switch (y.dtype()) {
        case DType::Float32:
            return try_binary_row_broadcast<float>(n, a, b, y, alpha.to<float>(), op, stream);
        case DType::Float64:
            return try_binary_row_broadcast<double>(n, a, b, y, alpha.to<double>(), op, stream);
        case DType::Float16:
            return try_binary_row_broadcast<tensorplay::Half>(n, a, b, y, alpha.to<float>(), op, stream);
        case DType::BFloat16:
            return try_binary_row_broadcast<tensorplay::BFloat16>(n, a, b, y, alpha.to<float>(), op, stream);
        case DType::Int32:
            return try_binary_row_broadcast<int>(n, a, b, y, alpha.to<int>(), op, stream);
        case DType::Int64:
            return try_binary_row_broadcast<int64_t>(n, a, b, y, alpha.to<int64_t>(), op, stream);
        default:
            return false;
    }
}


// --- Operands stored at different precisions ---------------------------------
//
// A promoted binary op reads operands of two widths and writes the wider one.
// Resolving it in a single pass keeps the converted operand out of memory
// entirely: materialising the conversion costs a full write plus a read-back,
// and the arithmetic that follows then streams the widened copy -- together
// more traffic than the operation itself.  These kernels take one type per
// operand, convert on load, compute at the result precision, and store once.

template <typename Ta, typename Tb, typename Ty, int VecSize, typename Op>
__global__ void binary_convert_flat_vec_kernel(
    int64_t n, const Ta* __restrict__ a, const Tb* __restrict__ b,
    Ty* __restrict__ y, typename BinaryOpMath<Ty>::type alpha, Op op) {
    using M = typename BinaryOpMath<Ty>::type;
    const int64_t vec_n = n / VecSize;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = tid; i < vec_n; i += stride) {
        const TPVecPack<Ta, VecSize> pa =
            *reinterpret_cast<const TPVecPack<Ta, VecSize>*>(a + i * VecSize);
        const TPVecPack<Tb, VecSize> pb =
            *reinterpret_cast<const TPVecPack<Tb, VecSize>*>(b + i * VecSize);
        TPVecPack<Ty, VecSize> po;
#pragma unroll
        for (int v = 0; v < VecSize; ++v) {
            po.v[v] = static_cast<Ty>(op(static_cast<M>(pa.v[v]),
                                         static_cast<M>(pb.v[v]), alpha));
        }
        *reinterpret_cast<TPVecPack<Ty, VecSize>*>(y + i * VecSize) = po;
    }
}

// Row-tiled variant for the broadcast shapes the flat kernel cannot take.  A
// block owns `blockDim.y` whole rows, `threadIdx.x` picks the vector group
// inside the row, and both row bases resolve once per row into shared memory,
// so a row shorter than a warp still keeps every lane on streaming work.
template <typename Ta, typename Tb, typename Ty, int VecSize, bool ASplat,
          bool BSplat, typename Op>
__global__ void binary_convert_row_vec_kernel(
    int64_t inner, int64_t rows,
    const Ta* __restrict__ a, TensorDesc a_desc,
    const Tb* __restrict__ b, TensorDesc b_desc,
    Ty* __restrict__ y, TensorDesc y_desc,
    typename BinaryOpMath<Ty>::type alpha, Op op, bool a_packed, bool b_packed) {
    using M = typename BinaryOpMath<Ty>::type;
    extern __shared__ int64_t row_base[];  // two offsets per row of the block
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    // A padding row is resolved from the last real row so that every lane of
    // the block reaches the barrier; it is dropped right after.
    const int64_t base_row = row < rows ? row : rows - 1;
    if (threadIdx.x == 0) {
        row_base[2 * threadIdx.y + 0] = get_row_offset(base_row, a_desc, y_desc);
        row_base[2 * threadIdx.y + 1] = get_row_offset(base_row, b_desc, y_desc);
    }
    __syncthreads();
    if (row >= rows) return;
    const int64_t a_base = row_base[2 * threadIdx.y + 0];
    const int64_t b_base = row_base[2 * threadIdx.y + 1];
    const int64_t col = static_cast<int64_t>(threadIdx.x) * VecSize;
    const int64_t a_col_stride = a_desc.strides[a_desc.ndim - 1];
    const int64_t b_col_stride = b_desc.strides[b_desc.ndim - 1];
    const TPVecPack<Ta, VecSize> av = load_row_group<Ta, VecSize, ASplat>(
        a, a_base, col, a_col_stride, a_col_stride == 1 && a_packed);
    const TPVecPack<Tb, VecSize> bv = load_row_group<Tb, VecSize, BSplat>(
        b, b_base, col, b_col_stride, b_col_stride == 1 && b_packed);
    TPVecPack<Ty, VecSize> po;
#pragma unroll
    for (int v = 0; v < VecSize; ++v) {
        po.v[v] = static_cast<Ty>(op(static_cast<M>(av.v[v]),
                                     static_cast<M>(bv.v[v]), alpha));
    }
    *reinterpret_cast<TPVecPack<Ty, VecSize>*>(y + row * inner + col) = po;
}

// Whether one operand's row bases stay vector aligned for every row it maps
// to, which a packed group load needs.  A row-constant operand never does.
template <typename T, int VecSize>
inline bool convert_row_bases_aligned(const Tensor& t, const TensorDesc& d,
                                      int64_t col_stride) {
    if (col_stride == 0) return true;
    constexpr uintptr_t mask = sizeof(T) * VecSize - 1;
    if (reinterpret_cast<uintptr_t>(t.data_ptr<T>()) & mask) return false;
    for (int dim = 0; dim < d.ndim - 1; ++dim) {
        if (d.sizes[dim] != 1 && d.strides[dim] % VecSize != 0) return false;
    }
    return true;
}

template <typename Ta, typename Tb, typename Ty, typename Op>
inline bool launch_binary_convert(int64_t n, const Tensor& a, const Tensor& b,
                                  Tensor& y, float alpha, Op op,
                                  cudaStream_t stream) {
    constexpr int kVec = 16 / sizeof(Ty);
    // Two full-extent contiguous operands are one flat stream.
    if (n % kVec == 0 && a.numel() == n && b.numel() == n && a.is_contiguous() &&
        b.is_contiguous() && y.is_contiguous() &&
        (reinterpret_cast<uintptr_t>(a.data_ptr<Ta>()) & (sizeof(Ta) * kVec - 1)) == 0 &&
        (reinterpret_cast<uintptr_t>(b.data_ptr<Tb>()) & (sizeof(Tb) * kVec - 1)) == 0 &&
        (reinterpret_cast<uintptr_t>(y.data_ptr<Ty>()) & (sizeof(Ty) * kVec - 1)) == 0) {
        const int64_t vec_n = n / kVec;
        int64_t blocks = (vec_n + 255) / 256;
        if (blocks > 2147483647) return false;
        binary_convert_flat_vec_kernel<Ta, Tb, Ty, kVec, Op>
            <<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                n, a.data_ptr<Ta>(), b.data_ptr<Tb>(), y.data_ptr<Ty>(), alpha, op);
        return true;
    }

    if (!y.is_contiguous()) return false;
    const int64_t inner = y.dim() > 0 ? y.size(y.dim() - 1) : 1;
    if (inner <= 0 || n % inner != 0 || inner % kVec != 0) return false;
    if (y.dim() > CUDA_BROADCAST_MAX_DIMS || a.dim() > static_cast<int>(y.dim()) ||
        b.dim() > static_cast<int>(y.dim())) {
        return false;
    }
    const int64_t vec_inner = inner / kVec;
    if (vec_inner <= 0 || vec_inner > 256) return false;
    const int64_t rows = n / inner;

    const TensorDesc y_desc = make_desc(y, static_cast<size_t>(y.dim()));
    const TensorDesc a_desc = make_desc(a, static_cast<size_t>(y.dim()));
    const TensorDesc b_desc = make_desc(b, static_cast<size_t>(y.dim()));
    const int64_t a_col_stride = a_desc.strides[a_desc.ndim - 1];
    const int64_t b_col_stride = b_desc.strides[b_desc.ndim - 1];
    if ((reinterpret_cast<uintptr_t>(y.data_ptr<Ty>()) & (sizeof(Ty) * kVec - 1)) != 0) {
        return false;
    }
    const bool a_packed = convert_row_bases_aligned<Ta, kVec>(a, a_desc, a_col_stride);
    const bool b_packed = convert_row_bases_aligned<Tb, kVec>(b, b_desc, b_col_stride);

    const int threads_y = static_cast<int>(std::max<int64_t>(1, 256 / vec_inner));
    dim3 block(static_cast<unsigned>(vec_inner), static_cast<unsigned>(threads_y));
    const int64_t blocks = (rows + threads_y - 1) / threads_y;
    if (blocks > 2147483647) return false;
    const dim3 grid(static_cast<unsigned>(blocks));
    const size_t shared = static_cast<size_t>(threads_y) * 2 * sizeof(int64_t);

    const bool a_splat = a_col_stride == 0;
    const bool b_splat = b_col_stride == 0;
#define TP_CONVERT_ROW(A_SPLAT, B_SPLAT)                                     \
    binary_convert_row_vec_kernel<Ta, Tb, Ty, kVec, A_SPLAT, B_SPLAT, Op>    \
        <<<grid, block, shared, stream>>>(                                   \
            inner, rows, a.data_ptr<Ta>(), a_desc, b.data_ptr<Tb>(), b_desc, \
            y.data_ptr<Ty>(), y_desc, alpha, op, a_packed, b_packed)
    if (a_splat) {
        if (b_splat) { TP_CONVERT_ROW(true, true); }
        else { TP_CONVERT_ROW(true, false); }
    } else if (b_splat) {
        TP_CONVERT_ROW(false, true);
    } else {
        TP_CONVERT_ROW(false, false);
    }
#undef TP_CONVERT_ROW
    return true;
}

// Dispatches a promoted elementwise op across the stored precisions the
// arithmetic kernels support.  Returns false for a same-precision op, which
// the direct kernels already serve, and for combinations left to the
// converting iterator.
template <typename Op>
inline bool try_row_broadcast_convert(int64_t n, const Tensor& a,
                                      const Tensor& b, Tensor& y,
                                      const Scalar& alpha, Op op) {
    if (a.dtype() == y.dtype() && b.dtype() == y.dtype()) return false;
    if (y.dtype() != DType::Float32) return false;
    const auto stream = getCurrentCUDAStream().stream();
    const float al = alpha.to<float>();
    if (a.dtype() == DType::BFloat16) {
        if (b.dtype() == DType::Float32) {
            return launch_binary_convert<tensorplay::BFloat16, float, float>(
                n, a, b, y, al, op, stream);
        }
        if (b.dtype() == DType::Float16) {
            return launch_binary_convert<tensorplay::BFloat16, tensorplay::Half,
                                         float>(n, a, b, y, al, op, stream);
        }
    }
    if (a.dtype() == DType::Float16) {
        if (b.dtype() == DType::Float32) {
            return launch_binary_convert<tensorplay::Half, float, float>(
                n, a, b, y, al, op, stream);
        }
        if (b.dtype() == DType::BFloat16) {
            return launch_binary_convert<tensorplay::Half, tensorplay::BFloat16,
                                         float>(n, a, b, y, al, op, stream);
        }
    }
    if (a.dtype() == DType::Float32) {
        if (b.dtype() == DType::BFloat16) {
            return launch_binary_convert<float, tensorplay::BFloat16, float>(
                n, a, b, y, al, op, stream);
        }
        if (b.dtype() == DType::Float16) {
            return launch_binary_convert<float, tensorplay::Half, float>(
                n, a, b, y, al, op, stream);
        }
    }
    return false;
}

// Bool arithmetic follows the byte-domain rules used on the CPU side:

// add is logical or, sub is xor, mul is and; alpha is ignored because the
// result domain stays {0, 1}.
enum class BoolBinOp { Or, Xor, And };

template <BoolBinOp Op>
__global__ void binary_broadcast_bool_kernel(int64_t n,
                                             const bool* a, TensorDesc a_desc,
                                             const bool* b, TensorDesc b_desc,
                                             bool* y, TensorDesc y_desc) {
    TP_CUDA_GRIDSTRIDE(i) {
        int64_t a_off = get_offset(i, a_desc, y_desc);
        int64_t b_off = get_offset(i, b_desc, y_desc);
        if constexpr (Op == BoolBinOp::Or) {
            y[i] = a[a_off] || b[b_off];
        } else if constexpr (Op == BoolBinOp::Xor) {
            y[i] = a[a_off] != b[b_off];
        } else {
            y[i] = a[a_off] && b[b_off];
        }
    }
}

template <typename T, int VecSize, typename Op>
__global__ void binary_bool_vectorized_kernel(int64_t n, const T* __restrict__ a,
                                              const T* __restrict__ b, T* __restrict__ y, Op op) {
    const int64_t vec_n = n / VecSize;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = tid; i < vec_n; i += stride) {
        TPVecPack<T, VecSize> pa = *reinterpret_cast<const TPVecPack<T, VecSize>*>(a + i * VecSize);
        TPVecPack<T, VecSize> pb = *reinterpret_cast<const TPVecPack<T, VecSize>*>(b + i * VecSize);
        TPVecPack<T, VecSize> po;
#pragma unroll
        for (int v = 0; v < VecSize; ++v) po.v[v] = op(pa.v[v], pb.v[v]);
        *reinterpret_cast<TPVecPack<T, VecSize>*>(y + i * VecSize) = po;
    }
    for (int64_t j = vec_n * VecSize + tid; j < n; j += stride) {
        y[j] = op(a[j], b[j]);
    }
}

inline void get_grid_block(int64_t n, dim3& grid, dim3& block) {
    block.x = 256;
    grid.x = (n + 255) / 256;
}

inline bool has_output_alias(const Tensor& out, const Tensor& input) {
    const auto& out_impl = out.unsafeGetTensorImpl();
    const auto& input_impl = input.unsafeGetTensorImpl();
    return out_impl != nullptr && input_impl != nullptr &&
           out_impl->storage().defined() && input_impl->storage().defined() &&
           out_impl->storage().is_same(input_impl->storage());
}

template <BoolBinOp Op>
inline bool launch_bool_vec(int64_t n, const Tensor& a, const Tensor& b, Tensor& y,
                            cudaStream_t stream) {
    constexpr int kVec = 8;
    constexpr size_t kAlign = sizeof(bool) * kVec;
    if (a.numel() != n || b.numel() != n) return false;
    const bool* pa = a.data_ptr<bool>();
    const bool* pb = b.data_ptr<bool>();
    bool* py = y.data_ptr<bool>();
    const uintptr_t align_mask = kAlign - 1;
    if ((reinterpret_cast<uintptr_t>(pa) | reinterpret_cast<uintptr_t>(pb) |
         reinterpret_cast<uintptr_t>(py)) & align_mask) return false;
    dim3 block(256);
    const int64_t vec_n = n / kVec;
    const int64_t want = (vec_n + block.x - 1) / block.x;
    dim3 grid(static_cast<unsigned>(want < 1 ? 1 : want));
    if constexpr (Op == BoolBinOp::Or) {
        binary_bool_vectorized_kernel<bool, kVec><<<grid, block, 0, stream>>>(
            n, pa, pb, py, [] __host__ __device__ (bool x, bool v) { return x || v; });
    } else if constexpr (Op == BoolBinOp::Xor) {
        binary_bool_vectorized_kernel<bool, kVec><<<grid, block, 0, stream>>>(
            n, pa, pb, py, [] __host__ __device__ (bool x, bool v) { return x != v; });
    } else {
        binary_bool_vectorized_kernel<bool, kVec><<<grid, block, 0, stream>>>(
            n, pa, pb, py, [] __host__ __device__ (bool x, bool v) { return x && v; });
    }
    return true;
}

template <BoolBinOp Op>
inline bool try_bool_binary_op(const Tensor& a, const Tensor& b, Tensor& y,
                               DType result_dtype,
                               const std::vector<int64_t>& out_shape) {
    if (result_dtype != DType::Bool) return false;
    auto stream = getCurrentCUDAStream().stream();
    if (a.is_contiguous() && b.is_contiguous() && y.is_contiguous() &&
        launch_bool_vec<Op>(y.numel(), a, b, y, stream)) {
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    dim3 grid, block;
    get_grid_block(y.numel(), grid, block);
    TensorDesc a_desc = make_desc(a, out_shape.size());
    TensorDesc b_desc = make_desc(b, out_shape.size());
    TensorDesc y_desc = make_desc(y, out_shape.size());
    binary_broadcast_bool_kernel<Op><<<grid, block, 0, stream>>>(
        y.numel(), a.data_ptr<bool>(), a_desc, b.data_ptr<bool>(), b_desc,
        y.data_ptr<bool>(), y_desc);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Root of the out= fast path for the elementwise arithmetic family.  Writes
// directly into the destination when it is already the tensor the allocating
// form would have produced and no operand is overwritten before it is read.
// Returns false when the destination cannot be taken, so the caller falls back
// to computing the value and copying it in.  Bool and complex answers leave
// this path: their bodies have dedicated handling in the allocating kernels.
template <template <typename> class IterFunctor, typename VecOp>
bool try_arithmetic_out(const Tensor& self, const Tensor& other, const Scalar& alpha,
                        Tensor& out, DType result_dtype, VecOp vec_op) {
    if (isComplexType(result_dtype) || result_dtype == DType::Bool) {
        return false;
    }
    const std::vector<int64_t> out_shape = broadcast_shapes(
        static_cast<std::vector<int64_t>>(self.shape()),
        static_cast<std::vector<int64_t>>(other.shape()));
    if (!destination_takes(out, self.device(), result_dtype, out_shape) ||
        !read_while_write_is_safe(self, out) || !read_while_write_is_safe(other, out)) {
        return false;
    }
    const int64_t n = out.numel();
    if (n == 0) return true;
    Tensor a = (self.dtype() == result_dtype) ? self : self.to(result_dtype);
    Tensor b = (other.dtype() == result_dtype) ? other : other.to(result_dtype);
    if (try_binary_vectorized(n, a, b, out, alpha, vec_op)) {
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (try_row_broadcast(n, a, b, out, alpha, vec_op)) {
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    TensorIterator iter = make_binary_iter(out, self, other);
    run_binary_iter<IterFunctor>(iter, alpha);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


} // namespace cuda
} // namespace tensorplay
