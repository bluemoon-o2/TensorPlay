#pragma once

#include "CUDALoops.cuh"
#include "CUDARuntime.h"
#include "Exception.h"
#include "Scalar.h"
#include "Tensor.h"
#include "TypePromotion.h"
#include "Utils.h"

#include <cstdint>
#include <type_traits>
#include <vector>

namespace tensorplay::cuda::special_detail {

inline std::vector<int64_t> shape_of(const Tensor& tensor) {
    return static_cast<std::vector<int64_t>>(tensor.shape());
}

constexpr int64_t kSpecialPackMinElems = 256;

// Single-precision hook, matching the pointwise families: functors that
// carry runf(float) evaluate 32-bit elements directly instead of widening
// every element to double and paying the reduced double instruction
// throughput consumer cards expose.
template <typename F, typename... Args>
struct has_runf_n {
    template <typename G, typename = decltype(std::declval<const G&>().runf(std::declval<Args>()...))>
    static std::true_type test(int);
    template <typename G>
    static std::false_type test(...);
    static constexpr bool value = decltype(test<F>(0))::value;
};

template <typename F, typename T>
struct FloatMathUnary {
    F function;

    __device__ T operator()(T value) const {
        if constexpr (std::is_same_v<T, double>) {
            return function(value);
        } else if constexpr (has_runf_n<F, float>::value) {
            return static_cast<T>(function.runf(static_cast<float>(value)));
        } else {
            return static_cast<T>(function(static_cast<double>(static_cast<float>(value))));
        }
    }
};

template <typename F, typename T>
struct FloatMathBinary {
    F function;

    __device__ T operator()(T lhs, T rhs) const {
        if constexpr (std::is_same_v<T, double>) {
            return function(lhs, rhs);
        } else if constexpr (has_runf_n<F, float, float>::value) {
            return static_cast<T>(function.runf(static_cast<float>(lhs),
                                                static_cast<float>(rhs)));
        } else {
            return static_cast<T>(function(static_cast<double>(static_cast<float>(lhs)),
                                           static_cast<double>(static_cast<float>(rhs))));
        }
    }
};

template <typename F, typename T>
struct TypedMathUnary {
    F function;

    __device__ T operator()(T value) const {
        if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>) {
            return static_cast<T>(function(static_cast<float>(value)));
        } else {
            return function(value);
        }
    }
};

template <typename F, typename T>
struct TypedMathBinary {
    F function;

    __device__ T operator()(T lhs, T rhs) const {
        if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>) {
            return static_cast<T>(function(static_cast<float>(lhs),
                                           static_cast<float>(rhs)));
        } else {
            return function(lhs, rhs);
        }
    }
};

template <typename T, typename Op>
__global__ void special_unary_pack_kernel(
        int64_t n, const T* __restrict__ in, T* __restrict__ out, Op op) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    static_assert(sizeof(T) * Vec == 16, "pack width must fill one 16-byte access");
    struct alignas(16) Pack {
        T v[Vec];
    };
    const int64_t packs = n / Vec;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < packs; i += stride) {
        const Pack px = *reinterpret_cast<const Pack*>(in + i * Vec);
        Pack py;
        #pragma unroll
        for (int j = 0; j < Vec; ++j) {
            py.v[j] = op(px.v[j]);
        }
        *reinterpret_cast<Pack*>(out + i * Vec) = py;
    }
}

template <typename T, typename Op>
__global__ void special_binary_pack_kernel(
        int64_t n, const T* a, const T* b, T* out, Op op) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    static_assert(sizeof(T) * Vec == 16, "pack width must fill one 16-byte access");
    struct alignas(16) Pack {
        T v[Vec];
    };
    const int64_t packs = n / Vec;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < packs; i += stride) {
        const Pack pa = *reinterpret_cast<const Pack*>(a + i * Vec);
        const Pack pb = *reinterpret_cast<const Pack*>(b + i * Vec);
        Pack py;
        #pragma unroll
        for (int j = 0; j < Vec; ++j) {
            py.v[j] = op(pa.v[j], pb.v[j]);
        }
        *reinterpret_cast<Pack*>(out + i * Vec) = py;
    }
}

template <typename T, typename RhsT, typename F>
__global__ void special_binary_scalar_rhs_pack_kernel(
        int64_t n, const T* __restrict__ a, const RhsT* __restrict__ b_scalar,
        T* __restrict__ out, F function) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    static_assert(sizeof(T) * Vec == 16, "pack width must fill one 16-byte access");
    struct alignas(16) Pack {
        T v[Vec];
    };
    const int64_t packs = n / Vec;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const RhsT raw_r = b_scalar[0];
    const float rf = static_cast<float>(raw_r);
    double rd;
    if constexpr (std::is_same_v<RhsT, Half> || std::is_same_v<RhsT, BFloat16>) {
        rd = static_cast<double>(rf);
    } else {
        rd = static_cast<double>(raw_r);
    }
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < packs; i += stride) {
        const Pack pa = *reinterpret_cast<const Pack*>(a + i * Vec);
        Pack py;
        #pragma unroll
        for (int j = 0; j < Vec; ++j) {
            if constexpr (std::is_same_v<T, double>) {
                py.v[j] = function(pa.v[j], rd);
            } else if constexpr (has_runf_n<F, float, float>::value) {
                py.v[j] = static_cast<T>(function.runf(static_cast<float>(pa.v[j]), rf));
            } else {
                py.v[j] = static_cast<T>(function(static_cast<double>(static_cast<float>(pa.v[j])), rd));
            }
        }
        *reinterpret_cast<Pack*>(out + i * Vec) = py;
    }
}

template <typename T, typename Op>
inline bool try_special_unary_pack(const Tensor& in, Tensor& out, Op op) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    const int64_t n = out.numel();
    if (n < kSpecialPackMinElems || (n % Vec) != 0) return false;
    if (!in.is_contiguous() || !out.is_contiguous()) return false;
    const uintptr_t align_mask = sizeof(T) * Vec - 1;
    if ((reinterpret_cast<uintptr_t>(in.const_data_ptr<T>()) |
         reinterpret_cast<uintptr_t>(out.data_ptr<T>())) & align_mask) {
        return false;
    }
    const int threads = 128;
    const int64_t packs = n / Vec;
    int64_t blocks = (packs + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    special_unary_pack_kernel<T, Op>
        <<<static_cast<unsigned>(blocks), threads, 0,
           getCurrentCUDAStream().stream()>>>(
            n, in.const_data_ptr<T>(), out.data_ptr<T>(), op);
    return true;
}

template <typename T, typename Op>
inline bool try_special_binary_pack(
        const Tensor& a, const Tensor& b, Tensor& out, Op op) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    const int64_t n = out.numel();
    if (n < kSpecialPackMinElems || (n % Vec) != 0) return false;
    if (!a.is_contiguous() || !b.is_contiguous() || !out.is_contiguous()) {
        return false;
    }
    if (a.numel() != n || b.numel() != n) return false;
    const uintptr_t align_mask = sizeof(T) * Vec - 1;
    if ((reinterpret_cast<uintptr_t>(a.const_data_ptr<T>()) |
         reinterpret_cast<uintptr_t>(b.const_data_ptr<T>()) |
         reinterpret_cast<uintptr_t>(out.data_ptr<T>())) & align_mask) {
        return false;
    }
    const int threads = 128;
    const int64_t packs = n / Vec;
    int64_t blocks = (packs + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    special_binary_pack_kernel<T, Op>
        <<<static_cast<unsigned>(blocks), threads, 0,
           getCurrentCUDAStream().stream()>>>(
            n, a.const_data_ptr<T>(), b.const_data_ptr<T>(), out.data_ptr<T>(), op);
    return true;
}

template <typename T, typename F>
inline bool try_special_binary_scalar_rhs_pack(
        const Tensor& lhs, const Tensor& rhs, Tensor& out, F function) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    const int64_t n = out.numel();
    if (n < kSpecialPackMinElems || (n % Vec) != 0) return false;
    if (rhs.numel() != 1 || lhs.numel() != n) return false;
    if (!lhs.is_contiguous() || !out.is_contiguous()) return false;
    const uintptr_t align_mask = sizeof(T) * Vec - 1;
    if ((reinterpret_cast<uintptr_t>(lhs.const_data_ptr<T>()) |
         reinterpret_cast<uintptr_t>(out.data_ptr<T>())) & align_mask) {
        return false;
    }
    const int threads = 128;
    const int64_t packs = n / Vec;
    int64_t blocks = (packs + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    auto stream = getCurrentCUDAStream().stream();
    switch (rhs.dtype()) {
        case DType::Int64:
            special_binary_scalar_rhs_pack_kernel<T, int64_t, F>
                <<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
                    n, lhs.const_data_ptr<T>(), rhs.const_data_ptr<int64_t>(),
                    out.data_ptr<T>(), function);
            return true;
        case DType::Int32:
            special_binary_scalar_rhs_pack_kernel<T, int32_t, F>
                <<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
                    n, lhs.const_data_ptr<T>(), rhs.const_data_ptr<int32_t>(),
                    out.data_ptr<T>(), function);
            return true;
        case DType::Float32:
            special_binary_scalar_rhs_pack_kernel<T, float, F>
                <<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
                    n, lhs.const_data_ptr<T>(), rhs.const_data_ptr<float>(),
                    out.data_ptr<T>(), function);
            return true;
        case DType::Float64:
            special_binary_scalar_rhs_pack_kernel<T, double, F>
                <<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
                    n, lhs.const_data_ptr<T>(), rhs.const_data_ptr<double>(),
                    out.data_ptr<T>(), function);
            return true;
        case DType::Float16:
            special_binary_scalar_rhs_pack_kernel<T, Half, F>
                <<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
                    n, lhs.const_data_ptr<T>(), rhs.const_data_ptr<Half>(),
                    out.data_ptr<T>(), function);
            return true;
        case DType::BFloat16:
            special_binary_scalar_rhs_pack_kernel<T, BFloat16, F>
                <<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
                    n, lhs.const_data_ptr<T>(), rhs.const_data_ptr<BFloat16>(),
                    out.data_ptr<T>(), function);
            return true;
        default:
            return false;
    }
}

template <typename F>
Tensor float_math_cuda(const Tensor& self, F function, const char*) {
    const DType input_dtype = self.dtype();
    const DType output_dtype = isFloatingType(input_dtype) ? input_dtype : DType::Float32;
    Tensor input = (input_dtype == output_dtype) ? self : self.to(output_dtype);
    Tensor output = Tensor::empty(shape_of(input), output_dtype, input.device());
    if (output.numel() == 0) {
        return output;
    }
    switch (output_dtype) {
        case DType::Float32:
            if (try_special_unary_pack<float>(input, output, FloatMathUnary<F, float>{function}))
                return output;
            break;
        case DType::Float64:
            if (try_special_unary_pack<double>(input, output, FloatMathUnary<F, double>{function}))
                return output;
            break;
        case DType::Float16:
            if (try_special_unary_pack<Half>(input, output, FloatMathUnary<F, Half>{function}))
                return output;
            break;
        case DType::BFloat16:
            if (try_special_unary_pack<BFloat16>(input, output, FloatMathUnary<F, BFloat16>{function}))
                return output;
            break;
        default:
            break;
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(output)
        .add_input(input)
        .build();
    switch (output_dtype) {
        case DType::Float64:
            gpu_kernel(iter, FloatMathUnary<F, double>{function});
            break;
        case DType::Float16:
            gpu_kernel(iter, FloatMathUnary<F, Half>{function});
            break;
        case DType::BFloat16:
            gpu_kernel(iter, FloatMathUnary<F, BFloat16>{function});
            break;
        default:
            gpu_kernel(iter, FloatMathUnary<F, float>{function});
            break;
    }
    return output;
}

template <typename F>
Tensor binary_float_cuda(const Tensor& lhs_in, const Tensor& rhs_in, F function,
                         const char* name) {
    if (lhs_in.device() != rhs_in.device()) {
        TP_THROW(DeviceMismatchError, name,
                 ": inputs must be on the same device");
    }
    DType dtype = promoteTypes(lhs_in.dtype(), rhs_in.dtype());
    if (!isFloatingType(dtype)) {
        dtype = DType::Float32;
    }
    std::vector<int64_t> output_shape;
    if (lhs_in.sizes() == rhs_in.sizes() || rhs_in.dim() == 0) {
        output_shape.assign(lhs_in.sizes().begin(), lhs_in.sizes().end());
    } else {
        output_shape = broadcast_shapes(shape_of(lhs_in), shape_of(rhs_in));
    }
    Tensor output = Tensor::empty(output_shape, dtype, lhs_in.device());
    if (output.numel() == 0) {
        return output;
    }
    if (lhs_in.dtype() == dtype && rhs_in.numel() == 1 &&
        lhs_in.numel() == output.numel()) {
        switch (dtype) {
            case DType::Float32:
                if (try_special_binary_scalar_rhs_pack<float>(lhs_in, rhs_in, output, function))
                    return output;
                break;
            case DType::Float64:
                if (try_special_binary_scalar_rhs_pack<double>(lhs_in, rhs_in, output, function))
                    return output;
                break;
            case DType::Float16:
                if (try_special_binary_scalar_rhs_pack<Half>(lhs_in, rhs_in, output, function))
                    return output;
                break;
            case DType::BFloat16:
                if (try_special_binary_scalar_rhs_pack<BFloat16>(lhs_in, rhs_in, output, function))
                    return output;
                break;
            default:
                break;
        }
    }
    Tensor lhs = (lhs_in.dtype() == dtype) ? lhs_in : lhs_in.to(dtype);
    Tensor rhs = (rhs_in.dtype() == dtype) ? rhs_in : rhs_in.to(dtype);
    switch (dtype) {
        case DType::Float32:
            if (try_special_binary_pack<float>(lhs, rhs, output, FloatMathBinary<F, float>{function}))
                return output;
            break;
        case DType::Float64:
            if (try_special_binary_pack<double>(lhs, rhs, output, FloatMathBinary<F, double>{function}))
                return output;
            break;
        case DType::Float16:
            if (try_special_binary_pack<Half>(lhs, rhs, output, FloatMathBinary<F, Half>{function}))
                return output;
            break;
        case DType::BFloat16:
            if (try_special_binary_pack<BFloat16>(lhs, rhs, output, FloatMathBinary<F, BFloat16>{function}))
                return output;
            break;
        default:
            break;
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(output)
        .add_input(lhs)
        .add_input(rhs)
        .build();
    switch (dtype) {
        case DType::Float64:
            gpu_kernel(iter, FloatMathBinary<F, double>{function});
            break;
        case DType::Float16:
            gpu_kernel(iter, FloatMathBinary<F, Half>{function});
            break;
        case DType::BFloat16:
            gpu_kernel(iter, FloatMathBinary<F, BFloat16>{function});
            break;
        default:
            gpu_kernel(iter, FloatMathBinary<F, float>{function});
            break;
    }
    return output;
}

template <typename T, typename F>
__global__ void special_binary_scalar_rhs_val_pack_kernel(
        int64_t n, const T* __restrict__ a, float rf, double rd,
        T* __restrict__ out, F function) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    static_assert(sizeof(T) * Vec == 16, "pack width must fill one 16-byte access");
    struct alignas(16) Pack {
        T v[Vec];
    };
    const int64_t packs = n / Vec;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < packs; i += stride) {
        const Pack pa = *reinterpret_cast<const Pack*>(a + i * Vec);
        Pack py;
        #pragma unroll
        for (int j = 0; j < Vec; ++j) {
            if constexpr (std::is_same_v<T, double>) {
                py.v[j] = function(pa.v[j], rd);
            } else if constexpr (has_runf_n<F, float, float>::value) {
                py.v[j] = static_cast<T>(function.runf(static_cast<float>(pa.v[j]), rf));
            } else {
                py.v[j] = static_cast<T>(function(static_cast<double>(static_cast<float>(pa.v[j])), rd));
            }
        }
        *reinterpret_cast<Pack*>(out + i * Vec) = py;
    }
}

template <typename T, typename F>
inline bool try_special_binary_scalar_rhs_val_pack(
        const Tensor& lhs, Tensor& output, float rf, double rd, F function) {
    constexpr int Vec = static_cast<int>(16 / sizeof(T));
    const int64_t n = output.numel();
    if (n < kSpecialPackMinElems || (n % Vec) != 0) return false;
    if (!lhs.is_contiguous() || !output.is_contiguous()) return false;
    const uintptr_t align_mask = sizeof(T) * Vec - 1;
    if ((reinterpret_cast<uintptr_t>(lhs.const_data_ptr<T>()) |
         reinterpret_cast<uintptr_t>(output.data_ptr<T>())) & align_mask) {
        return false;
    }
    const int threads = 128;
    const int64_t packs = n / Vec;
    int64_t blocks = (packs + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    special_binary_scalar_rhs_val_pack_kernel<T, F>
        <<<static_cast<unsigned>(blocks), threads, 0,
           getCurrentCUDAStream().stream()>>>(
            n, lhs.const_data_ptr<T>(), rf, rd, output.data_ptr<T>(), function);
    return true;
}

template <typename F, typename T>
struct FloatMathUnaryScalarRhs {
    F function;
    float rf;
    double rd;

    __device__ T operator()(T value) const {
        if constexpr (std::is_same_v<T, double>) {
            return function(value, rd);
        } else if constexpr (has_runf_n<F, float, float>::value) {
            return static_cast<T>(function.runf(static_cast<float>(value), rf));
        } else {
            return static_cast<T>(function(static_cast<double>(static_cast<float>(value)), rd));
        }
    }
};

template <typename F>
Tensor binary_float_scalar_rhs_cuda(const Tensor& lhs_in, const Scalar& rhs_s,
                                    F function, const char*) {
    const DType input_dtype = lhs_in.dtype();
    const DType output_dtype = isFloatingType(input_dtype) ? input_dtype : DType::Float32;
    Tensor lhs = (input_dtype == output_dtype) ? lhs_in : lhs_in.to(output_dtype);
    Tensor output = Tensor::empty(shape_of(lhs), output_dtype, lhs.device());
    if (output.numel() == 0) {
        return output;
    }
    const double rd = rhs_s.toDouble();
    const float rf = static_cast<float>(rd);
    switch (output_dtype) {
        case DType::Float32:
            if (try_special_binary_scalar_rhs_val_pack<float>(lhs, output, rf, rd, function))
                return output;
            break;
        case DType::Float64:
            if (try_special_binary_scalar_rhs_val_pack<double>(lhs, output, rf, rd, function))
                return output;
            break;
        case DType::Float16:
            if (try_special_binary_scalar_rhs_val_pack<Half>(lhs, output, rf, rd, function))
                return output;
            break;
        case DType::BFloat16:
            if (try_special_binary_scalar_rhs_val_pack<BFloat16>(lhs, output, rf, rd, function))
                return output;
            break;
        default:
            break;
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(output)
        .add_input(lhs)
        .build();
    switch (output_dtype) {
        case DType::Float64:
            gpu_kernel(iter, FloatMathUnaryScalarRhs<F, double>{function, rf, rd});
            break;
        case DType::Float16:
            gpu_kernel(iter, FloatMathUnaryScalarRhs<F, Half>{function, rf, rd});
            break;
        case DType::BFloat16:
            gpu_kernel(iter, FloatMathUnaryScalarRhs<F, BFloat16>{function, rf, rd});
            break;
        default:
            gpu_kernel(iter, FloatMathUnaryScalarRhs<F, float>{function, rf, rd});
            break;
    }
    return output;
}

template <typename F>
Tensor typed_math_cuda(const Tensor& self, F function) {
    const DType input_dtype = self.dtype();
    const DType output_dtype = isFloatingType(input_dtype) ? input_dtype : DType::Float32;
    Tensor input = (input_dtype == output_dtype) ? self : self.to(output_dtype);
    Tensor output = Tensor::empty(shape_of(input), output_dtype, input.device());
    if (output.numel() == 0) {
        return output;
    }
    switch (output_dtype) {
        case DType::Float32:
            if (try_special_unary_pack<float>(input, output, TypedMathUnary<F, float>{function}))
                return output;
            break;
        case DType::Float64:
            if (try_special_unary_pack<double>(input, output, TypedMathUnary<F, double>{function}))
                return output;
            break;
        case DType::Float16:
            if (try_special_unary_pack<Half>(input, output, TypedMathUnary<F, Half>{function}))
                return output;
            break;
        case DType::BFloat16:
            if (try_special_unary_pack<BFloat16>(input, output, TypedMathUnary<F, BFloat16>{function}))
                return output;
            break;
        default:
            break;
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(output)
        .add_input(input)
        .build();
    switch (output_dtype) {
        case DType::Float64:
            gpu_kernel(iter, TypedMathUnary<F, double>{function});
            break;
        case DType::Float16:
            gpu_kernel(iter, TypedMathUnary<F, Half>{function});
            break;
        case DType::BFloat16:
            gpu_kernel(iter, TypedMathUnary<F, BFloat16>{function});
            break;
        default:
            gpu_kernel(iter, TypedMathUnary<F, float>{function});
            break;
    }
    return output;
}

template <typename F>
Tensor typed_binary_cuda(const Tensor& lhs_in, const Tensor& rhs_in, F function) {
    if (lhs_in.device() != rhs_in.device()) {
        TP_THROW(DeviceMismatchError,
                 "special binary inputs must be on the same device");
    }
    DType dtype = promoteTypes(lhs_in.dtype(), rhs_in.dtype());
    if (!isFloatingType(dtype)) {
        dtype = DType::Float32;
    }
    std::vector<int64_t> output_shape;
    if (lhs_in.sizes() == rhs_in.sizes()) {
        output_shape.assign(lhs_in.sizes().begin(), lhs_in.sizes().end());
    } else {
        output_shape = broadcast_shapes(shape_of(lhs_in), shape_of(rhs_in));
    }
    Tensor output = Tensor::empty(output_shape, dtype, lhs_in.device());
    if (output.numel() == 0) {
        return output;
    }
    Tensor lhs = (lhs_in.dtype() == dtype) ? lhs_in : lhs_in.to(dtype);
    Tensor rhs = (rhs_in.dtype() == dtype) ? rhs_in : rhs_in.to(dtype);
    switch (dtype) {
        case DType::Float32:
            if (try_special_binary_pack<float>(lhs, rhs, output, TypedMathBinary<F, float>{function}))
                return output;
            break;
        case DType::Float64:
            if (try_special_binary_pack<double>(lhs, rhs, output, TypedMathBinary<F, double>{function}))
                return output;
            break;
        case DType::Float16:
            if (try_special_binary_pack<Half>(lhs, rhs, output, TypedMathBinary<F, Half>{function}))
                return output;
            break;
        case DType::BFloat16:
            if (try_special_binary_pack<BFloat16>(lhs, rhs, output, TypedMathBinary<F, BFloat16>{function}))
                return output;
            break;
        default:
            break;
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(output)
        .add_input(lhs)
        .add_input(rhs)
        .build();
    switch (dtype) {
        case DType::Float64:
            gpu_kernel(iter, TypedMathBinary<F, double>{function});
            break;
        case DType::Float16:
            gpu_kernel(iter, TypedMathBinary<F, Half>{function});
            break;
        case DType::BFloat16:
            gpu_kernel(iter, TypedMathBinary<F, BFloat16>{function});
            break;
        default:
            gpu_kernel(iter, TypedMathBinary<F, float>{function});
            break;
    }
    return output;
}

}  // namespace tensorplay::cuda::special_detail
