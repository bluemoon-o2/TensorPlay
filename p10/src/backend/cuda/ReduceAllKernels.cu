// Reduction CUDA kernels: the all predicate.
#include "ReduceEngine.cuh"

namespace tensorplay {
namespace cuda {

using namespace reduce_family;

namespace {

template <typename T>
__device__ __forceinline__ bool logic_truth(const T& value) {
    return static_cast<bool>(value);
}

template <typename T>
__device__ __forceinline__ bool logic_truth(const tensorplay::complex<T>& value) {
    return value.real() != T(0) || value.imag() != T(0);
}

template <typename ScalarT, typename AccT, typename OutputT>
struct LogicOps {
    using acc_type = bool;
    __device__ bool reduce(bool acc, ScalarT value, int64_t) const {
        return acc && logic_truth(value);
    }
    __device__ bool combine(bool a, bool b) const { return a && b; }
    __device__ OutputT project(bool value) const { return static_cast<OutputT>(value); }
};

#define TP_DISPATCH_LOGIC_REDUCTION(FN, DTYPE, ...) \
    switch (DTYPE) { \
        case DType::UInt8: return FN<uint8_t>(__VA_ARGS__); \
        case DType::Int8: return FN<int8_t>(__VA_ARGS__); \
        case DType::Int16: return FN<int16_t>(__VA_ARGS__); \
        case DType::Int32: return FN<int32_t>(__VA_ARGS__); \
        case DType::Int64: return FN<int64_t>(__VA_ARGS__); \
        case DType::UInt16: return FN<uint16_t>(__VA_ARGS__); \
        case DType::UInt32: return FN<uint32_t>(__VA_ARGS__); \
        case DType::UInt64: return FN<uint64_t>(__VA_ARGS__); \
        case DType::Float32: return FN<float>(__VA_ARGS__); \
        case DType::Float64: return FN<double>(__VA_ARGS__); \
        case DType::Float16: return FN<Half>(__VA_ARGS__); \
        case DType::BFloat16: return FN<BFloat16>(__VA_ARGS__); \
        case DType::Bool: return FN<bool>(__VA_ARGS__); \
        case DType::ComplexHalf: return FN<tensorplay::complex<Half>>(__VA_ARGS__); \
        case DType::ComplexFloat: return FN<tensorplay::complex<float>>(__VA_ARGS__); \
        case DType::ComplexDouble: return FN<tensorplay::complex<double>>(__VA_ARGS__); \
        case DType::BComplex32: return FN<tensorplay::complex<BFloat16>>(__VA_ARGS__); \
        default: TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype"); \
    }

template <typename T>
Tensor all_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim) {
    if (input.numel() == 0) {
        return Tensor::ones(reduction_output_shape(input, spec, keepdim), DType::Bool, input.device());
    }
    return run_reduction_typed<T, bool, bool>(
        input, spec, keepdim, DType::Bool, LogicOps<T, bool, bool>{}, true);
}
} // namespace

// All / Any
Tensor all_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    const ReductionSpec spec = make_reduction_spec(self, dim);
    TP_DISPATCH_LOGIC_REDUCTION(all_same_dtype, self.dtype(), self, spec, keepdim);
}

Tensor all_dim_int_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    return all_dim_kernel(self, std::vector<int64_t>{dim}, keepdim);
}

Tensor all_kernel(const Tensor& self) {
    return all_dim_kernel(self, {}, false);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceLogicKernels) {
    m.impl("all", all_kernel);
    m.impl("all.dim", all_dim_int_kernel);
}

} // namespace cuda
} // namespace tensorplay
