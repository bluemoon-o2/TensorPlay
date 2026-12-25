#pragma once

// Shared Welford reduction templates instantiated per floating dtype in
// reduce_moment/Welford*.cu.

#include "ReduceMomentDecl.cuh"
#include "ReduceEngine.cuh"

#include <limits>

namespace tensorplay {
namespace cuda {
namespace reduce_family {

template <typename T, typename IndexT>
Tensor welford_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim,
        int64_t correction, bool take_sqrt) {
    using AccT = same_dtype_acc_t<T>;
    using StateT = WelfordData<AccT, IndexT>;
    using Ops = WelfordOps<AccT, T, IndexT>;
    if (input.numel() == 0) {
        return Tensor::full(
            reduction_output_shape(input, spec, keepdim),
            Scalar(std::numeric_limits<float>::quiet_NaN()), input.dtype(), input.device());
    }
    return run_reduction_typed<T, StateT, T, Ops, 4>(
        input, spec, keepdim, input.dtype(),
        Ops{static_cast<AccT>(correction), take_sqrt}, StateT{AccT(0), AccT(0), 0, AccT(0)});
}

template <typename T, typename IndexT>
std::tuple<Tensor, Tensor> welford_var_mean_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim,
        int64_t correction, bool take_sqrt) {
    using AccT = same_dtype_acc_t<T>;
    using StateT = WelfordData<AccT, IndexT>;
    using Ops = WelfordOps<AccT, T, IndexT>;
    const auto shape = reduction_output_shape(input, spec, keepdim);
    if (input.numel() == 0) {
        const Scalar nan_value{std::numeric_limits<float>::quiet_NaN()};
        return {Tensor::full(shape, nan_value, input.dtype(), input.device()),
                Tensor::full(shape, nan_value, input.dtype(), input.device())};
    }
    Tensor mean = Tensor::empty(shape, input.dtype(), input.device());
    Tensor var = run_reduction_typed<T, StateT, T, Ops, 4>(
        input, spec, keepdim, input.dtype(),
        Ops{static_cast<AccT>(correction), take_sqrt},
        StateT{AccT(0), AccT(0), 0, AccT(0)}, &mean);
    return {var, mean};
}

template <typename T>
Tensor welford_dispatch(
        const Tensor& input, const ReductionSpec& spec, bool keepdim,
        int64_t correction, bool take_sqrt) {
    if (spec.reduced_numel <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return welford_same_dtype<T, int32_t>(input, spec, keepdim, correction, take_sqrt);
    }
    return welford_same_dtype<T, int64_t>(input, spec, keepdim, correction, take_sqrt);
}

template <typename T>
std::tuple<Tensor, Tensor> welford_var_mean_dispatch(
        const Tensor& input, const ReductionSpec& spec, bool keepdim,
        int64_t correction, bool take_sqrt) {
    if (spec.reduced_numel <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return welford_var_mean_same_dtype<T, int32_t>(
            input, spec, keepdim, correction, take_sqrt);
    }
    return welford_var_mean_same_dtype<T, int64_t>(
        input, spec, keepdim, correction, take_sqrt);
}

} // namespace reduce_family
} // namespace cuda
} // namespace tensorplay

#define TP_DEFINE_WELFORD_DTYPE(SUFFIX, T)                                       \
    Tensor welford_kernel_##SUFFIX(                                              \
            const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,   \
            int64_t correction, bool take_sqrt) {                                \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(self, dim);                       \
        return reduce_family::welford_dispatch<T>(                               \
            self, spec, keepdim, correction, take_sqrt);                         \
    }                                                                            \
    std::tuple<Tensor, Tensor> welford_var_mean_kernel_##SUFFIX(                 \
            const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,   \
            int64_t correction, bool take_sqrt) {                                \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(self, dim);                       \
        return reduce_family::welford_var_mean_dispatch<T>(                      \
            self, spec, keepdim, correction, take_sqrt);                         \
    }
