#pragma once

// Shared templates for the CUDA all / any predicate reduction shards under
// reduce_logic/*.cu.

#include "ReduceLogicDecl.cuh"
#include "ReduceEngine.cuh"

namespace tensorplay {
namespace cuda {
namespace reduce_family {

template <typename T>
__device__ __forceinline__ bool logic_truth(const T& value) {
    return static_cast<bool>(value);
}

template <typename T>
__device__ __forceinline__ bool logic_truth(const tensorplay::complex<T>& value) {
    return value.real() != T(0) || value.imag() != T(0);
}

template <typename ScalarT, bool kIsAll>
struct LogicReduceOps {
    using acc_type = bool;
    __device__ bool reduce(bool acc, ScalarT value, int64_t) const {
        if constexpr (kIsAll) {
            return acc && logic_truth(value);
        } else {
            return acc || logic_truth(value);
        }
    }
    __device__ bool combine(bool a, bool b) const {
        if constexpr (kIsAll) {
            return a && b;
        } else {
            return a || b;
        }
    }
    __device__ bool project(bool value) const { return value; }
};

template <typename T>
Tensor all_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim) {
    if (input.numel() == 0) {
        return Tensor::ones(reduction_output_shape(input, spec, keepdim), DType::Bool, input.device());
    }
    return run_reduction_typed<T, bool, bool>(
        input, spec, keepdim, DType::Bool, LogicReduceOps<T, true>{}, true);
}

template <typename T>
Tensor any_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim) {
    if (input.numel() == 0) {
        return Tensor::zeros(reduction_output_shape(input, spec, keepdim), DType::Bool, input.device());
    }
    return run_reduction_typed<T, bool, bool>(
        input, spec, keepdim, DType::Bool, LogicReduceOps<T, false>{}, false);
}

} // namespace reduce_family
} // namespace cuda
} // namespace tensorplay

#define TP_DEFINE_LOGIC_FLOAT_COMPLEX(PREFIX, IMPL)                              \
    Tensor PREFIX##_kernel_float_complex(                                        \
            const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) { \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(self, dim);                       \
        switch (self.dtype()) {                                                  \
            case DType::Float32:                                                 \
                return reduce_family::IMPL<float>(self, spec, keepdim);          \
            case DType::Float64:                                                 \
                return reduce_family::IMPL<double>(self, spec, keepdim);         \
            case DType::Float16:                                                 \
                return reduce_family::IMPL<Half>(self, spec, keepdim);           \
            case DType::BFloat16:                                                \
                return reduce_family::IMPL<BFloat16>(self, spec, keepdim);       \
            case DType::ComplexHalf:                                             \
                return reduce_family::IMPL<tensorplay::complex<Half>>(self, spec, keepdim); \
            case DType::ComplexFloat:                                            \
                return reduce_family::IMPL<tensorplay::complex<float>>(self, spec, keepdim); \
            case DType::ComplexDouble:                                           \
                return reduce_family::IMPL<tensorplay::complex<double>>(self, spec, keepdim); \
            case DType::BComplex32:                                              \
                return reduce_family::IMPL<tensorplay::complex<BFloat16>>(self, spec, keepdim); \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }

#define TP_DEFINE_LOGIC_SIGNED_INT(PREFIX, IMPL)                                 \
    Tensor PREFIX##_kernel_signed_int(                                           \
            const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) { \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(self, dim);                       \
        switch (self.dtype()) {                                                  \
            case DType::Int8:                                                    \
                return reduce_family::IMPL<int8_t>(self, spec, keepdim);         \
            case DType::Int16:                                                   \
                return reduce_family::IMPL<int16_t>(self, spec, keepdim);        \
            case DType::Int32:                                                   \
                return reduce_family::IMPL<int32_t>(self, spec, keepdim);        \
            case DType::Int64:                                                   \
                return reduce_family::IMPL<int64_t>(self, spec, keepdim);        \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }

#define TP_DEFINE_LOGIC_UNSIGNED_INT_BOOL(PREFIX, IMPL)                          \
    Tensor PREFIX##_kernel_unsigned_int_bool(                                    \
            const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) { \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(self, dim);                       \
        switch (self.dtype()) {                                                  \
            case DType::UInt8:                                                   \
                return reduce_family::IMPL<uint8_t>(self, spec, keepdim);        \
            case DType::UInt16:                                                  \
                return reduce_family::IMPL<uint16_t>(self, spec, keepdim);       \
            case DType::UInt32:                                                  \
                return reduce_family::IMPL<uint32_t>(self, spec, keepdim);       \
            case DType::UInt64:                                                  \
                return reduce_family::IMPL<uint64_t>(self, spec, keepdim);       \
            case DType::Bool:                                                    \
                return reduce_family::IMPL<bool>(self, spec, keepdim);           \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }
