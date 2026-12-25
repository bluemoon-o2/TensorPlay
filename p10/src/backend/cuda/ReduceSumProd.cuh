#pragma once

// Shared templates for the CUDA sum / nansum / prod reduction shards under
// reduce_sumprod/*.cu.

#include "ReduceSumProdDecl.cuh"
#include "ReduceEngine.cuh"
#include "Complex.h"

namespace tensorplay {
namespace cuda {
namespace reduce_family {

template <typename T, typename OutT = T>
Tensor sum_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim, DType dtype) {
    using AccT = same_dtype_acc_t<T>;
    if (input.numel() == 0) {
        return Tensor::zeros(reduction_output_shape(input, spec, keepdim), dtype, input.device());
    }
    return run_reduction_typed<T, AccT, OutT>(
        input, spec, keepdim, dtype, SumOps<T, AccT, OutT>{}, AccT(0));
}

template <typename T, typename OutT = T>
Tensor nansum_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim, DType dtype) {
    using AccT = same_dtype_acc_t<T>;
    if (input.numel() == 0) {
        return Tensor::zeros(reduction_output_shape(input, spec, keepdim), dtype, input.device());
    }
    return run_reduction_typed<T, AccT, OutT>(
        input, spec, keepdim, dtype, NanSumOps<T, AccT, OutT>{}, AccT(0));
}

template <typename T, typename OutT = T>
Tensor prod_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim, DType dtype) {
    using AccT = same_dtype_acc_t<T>;
    if (input.numel() == 0) {
        return Tensor::ones(reduction_output_shape(input, spec, keepdim), dtype, input.device());
    }
    return run_reduction_typed<T, AccT, OutT>(
        input, spec, keepdim, dtype, ProdOps<T, AccT, OutT>{}, AccT(1));
}

} // namespace reduce_family
} // namespace cuda
} // namespace tensorplay

#define TP_DEFINE_SUMPROD_FLOAT_HALF(PREFIX, IMPL)                               \
    Tensor PREFIX##_kernel_float_half(                                           \
            const Tensor& input, const std::vector<int64_t>& dim, bool keepdim,  \
            DType out_dtype) {                                                   \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(input, dim);                      \
        if (input.dtype() == DType::Float16 && out_dtype == DType::Float32) {    \
            return reduce_family::IMPL<Half, float>(input, spec, keepdim, out_dtype); \
        }                                                                        \
        if (input.dtype() == DType::BFloat16 && out_dtype == DType::Float32) {   \
            return reduce_family::IMPL<BFloat16, float>(input, spec, keepdim, out_dtype); \
        }                                                                        \
        switch (input.dtype()) {                                                 \
            case DType::Float32:                                                 \
                return reduce_family::IMPL<float>(input, spec, keepdim, out_dtype); \
            case DType::Float64:                                                 \
                return reduce_family::IMPL<double>(input, spec, keepdim, out_dtype); \
            case DType::Float16:                                                 \
                return reduce_family::IMPL<Half>(input, spec, keepdim, out_dtype); \
            case DType::BFloat16:                                                \
                return reduce_family::IMPL<BFloat16>(input, spec, keepdim, out_dtype); \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }

#define TP_DEFINE_SUMPROD_SIGNED_INT_COMPLEX(PREFIX, IMPL)                       \
    Tensor PREFIX##_kernel_signed_int_complex(                                   \
            const Tensor& input, const std::vector<int64_t>& dim, bool keepdim,  \
            DType out_dtype) {                                                   \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(input, dim);                      \
        if (input.dtype() == DType::ComplexHalf || input.dtype() == DType::BComplex32) { \
            if (out_dtype == DType::ComplexFloat) {                              \
                return reduce_family::IMPL<tensorplay::complex<Half>, tensorplay::complex<float>>( \
                    input, spec, keepdim, out_dtype);                            \
            }                                                                    \
            return reduce_family::IMPL<tensorplay::complex<Half>, tensorplay::complex<Half>>( \
                input, spec, keepdim, out_dtype);                                \
        }                                                                        \
        switch (input.dtype()) {                                                 \
            case DType::Int8:                                                    \
                return reduce_family::IMPL<int8_t>(input, spec, keepdim, out_dtype); \
            case DType::Int16:                                                   \
                return reduce_family::IMPL<int16_t>(input, spec, keepdim, out_dtype); \
            case DType::Int32:                                                   \
                return reduce_family::IMPL<int32_t>(input, spec, keepdim, out_dtype); \
            case DType::Int64:                                                   \
                return reduce_family::IMPL<int64_t>(input, spec, keepdim, out_dtype); \
            case DType::ComplexFloat:                                            \
                return reduce_family::IMPL<tensorplay::complex<float>>(input, spec, keepdim, out_dtype); \
            case DType::ComplexDouble:                                           \
                return reduce_family::IMPL<tensorplay::complex<double>>(input, spec, keepdim, out_dtype); \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }

#define TP_DEFINE_SUMPROD_UNSIGNED_INT_BOOL(PREFIX, IMPL)                        \
    Tensor PREFIX##_kernel_unsigned_int_bool(                                    \
            const Tensor& input, const std::vector<int64_t>& dim, bool keepdim,  \
            DType out_dtype) {                                                   \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(input, dim);                      \
        switch (input.dtype()) {                                                 \
            case DType::UInt8:                                                   \
                return reduce_family::IMPL<uint8_t>(input, spec, keepdim, out_dtype); \
            case DType::UInt16:                                                  \
                return reduce_family::IMPL<uint16_t>(input, spec, keepdim, out_dtype); \
            case DType::UInt32:                                                  \
                return reduce_family::IMPL<uint32_t>(input, spec, keepdim, out_dtype); \
            case DType::UInt64:                                                  \
                return reduce_family::IMPL<uint64_t>(input, spec, keepdim, out_dtype); \
            case DType::Bool:                                                    \
                return reduce_family::IMPL<bool>(input, spec, keepdim, out_dtype); \
            default:                                                             \
                TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
        }                                                                        \
    }
