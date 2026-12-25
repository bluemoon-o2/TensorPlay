#pragma once

// Shared templates for the CUDA argmax / argmin reduction shards under
// reduce_arg/*.cu.

#include "ReduceArgDecl.cuh"
#include "ReduceArgSmall.cuh"

namespace tensorplay {
namespace cuda {
namespace reduce_family {

template <typename T>
Tensor argmax_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim) {
    static_assert(!std::is_same_v<T, bool>, "argmax is not implemented for bool");
    using ValueT = same_dtype_acc_t<T>;
    if constexpr (std::is_same_v<ValueT, float>) {
        if (use_small_arg_reduce(input, spec)) {
            return small_arg_reduce<T, reduction::PackedArgMaxOps>(input, spec, keepdim, 0ull);
        }
        if (spec.reduced_numel <= ((int64_t{1} << 31) - 1)) {
            return run_reduction_typed<T, unsigned long long, int64_t>(
                input, spec, keepdim, DType::Int64,
                reduction::PackedArgMaxOps{}, 0ull);
        }
    }
    using StateT = ArgPair<ValueT>;
    using Ops = ArgOps<ValueT, true>;
    return run_reduction_typed<T, StateT, int64_t>(
        input, spec, keepdim, DType::Int64, Ops{},
        StateT{reduction::reduction_lower_bound<ValueT>(), 0});
}

template <typename T>
Tensor argmin_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim) {
    static_assert(!std::is_same_v<T, bool>, "argmin is not implemented for bool");
    using ValueT = same_dtype_acc_t<T>;
    if constexpr (std::is_same_v<ValueT, float>) {
        if (use_small_arg_reduce(input, spec)) {
            return small_arg_reduce<T, reduction::PackedArgMinOps>(input, spec, keepdim, ~0ull);
        }
        if (spec.reduced_numel <= ((int64_t{1} << 31) - 1)) {
            return run_reduction_typed<T, unsigned long long, int64_t>(
                input, spec, keepdim, DType::Int64,
                reduction::PackedArgMinOps{}, ~0ull);
        }
    }
    using StateT = ArgPair<ValueT>;
    using Ops = ArgOps<ValueT, false>;
    return run_reduction_typed<T, StateT, int64_t>(
        input, spec, keepdim, DType::Int64, Ops{},
        StateT{reduction::reduction_upper_bound<ValueT>(), 0});
}

} // namespace reduce_family
} // namespace cuda
} // namespace tensorplay

#define TP_DEFINE_ARG_FLOAT_HALF(PREFIX, IMPL)                                   \
    Tensor PREFIX##_kernel_float_half(                                           \
            const Tensor& input, const std::vector<int64_t>& dim, bool keepdim) { \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(input, dim);                      \
        switch (input.dtype()) {                                                 \
            case DType::Float32:                                                 \
                return reduce_family::IMPL<float>(input, spec, keepdim);         \
            case DType::Float64:                                                 \
                return reduce_family::IMPL<double>(input, spec, keepdim);        \
            case DType::Float16:                                                 \
                return reduce_family::IMPL<Half>(input, spec, keepdim);          \
            case DType::BFloat16:                                                \
                return reduce_family::IMPL<BFloat16>(input, spec, keepdim);      \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }

#define TP_DEFINE_ARG_SIGNED_INT(PREFIX, IMPL)                                   \
    Tensor PREFIX##_kernel_signed_int(                                           \
            const Tensor& input, const std::vector<int64_t>& dim, bool keepdim) { \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(input, dim);                      \
        switch (input.dtype()) {                                                 \
            case DType::Int8:                                                    \
                return reduce_family::IMPL<int8_t>(input, spec, keepdim);        \
            case DType::Int16:                                                   \
                return reduce_family::IMPL<int16_t>(input, spec, keepdim);       \
            case DType::Int32:                                                   \
                return reduce_family::IMPL<int32_t>(input, spec, keepdim);       \
            case DType::Int64:                                                   \
                return reduce_family::IMPL<int64_t>(input, spec, keepdim);       \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }

#define TP_DEFINE_ARG_UNSIGNED_INT(PREFIX, IMPL)                                 \
    Tensor PREFIX##_kernel_unsigned_int(                                         \
            const Tensor& input, const std::vector<int64_t>& dim, bool keepdim) { \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(input, dim);                      \
        switch (input.dtype()) {                                                 \
            case DType::UInt8:                                                   \
                return reduce_family::IMPL<uint8_t>(input, spec, keepdim);       \
            case DType::UInt16:                                                  \
                return reduce_family::IMPL<uint16_t>(input, spec, keepdim);      \
            case DType::UInt32:                                                  \
                return reduce_family::IMPL<uint32_t>(input, spec, keepdim);      \
            case DType::UInt64:                                                  \
                return reduce_family::IMPL<uint64_t>(input, spec, keepdim);      \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }
