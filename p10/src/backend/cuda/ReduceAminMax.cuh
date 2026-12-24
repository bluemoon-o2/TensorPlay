#pragma once

// aminmax implementation shared by the per-dtype translation units.
//
// The operation is a single template tree instantiated for thirteen dtypes.
// Keeping the whole TP_DISPATCH_REDUCTION switch in one TU made ptxas climb
// past 14 GB and dominated the memory footprint of a multi-architecture
// build on 16 GB hosted CI runners.  Each reduce_aminmax/*.cu file
// instantiates exactly one dtype through the macro below, which keeps every
// device-compile process small and lets Ninja spread the work across the
// job pool instead of serializing one giant compilation.

#include "ReduceAminMaxDecl.cuh"
#include "ReduceEngine.cuh"

namespace tensorplay {
namespace cuda {
namespace reduce_family {

// aminmax: both extreme values out of one pass.  A MinMaxPair accumulator
// carries both ends through the same single read.
template <typename T>
std::tuple<Tensor, Tensor> aminmax_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim) {
    using ValueT = same_dtype_acc_t<T>;
    Tensor min_values = Tensor::empty(
        reduction_output_shape(input, spec, keepdim), input.dtype(),
        input.device());
    // An extreme never overflows, so a run is bounded at the width of the
    // values it holds: widening a pair doubles the state every lane folds,
    // shuffles and stages through shared memory, and buys a range no element
    // of the run can ever need.  Bool is the exception -- a two-bit pair
    // aligns worse than it saves, so it keeps the wider accumulator.
    using AccScalarT = std::conditional_t<std::is_same_v<T, bool>, ValueT, T>;
    using StateT = reduction::MinMaxPair<AccScalarT>;
    using Ops = reduction::MinMaxPairOps<T, AccScalarT, T>;
    Tensor max_values = run_reduction_typed<T, StateT, T>(
        input, spec, keepdim, input.dtype(), Ops{},
        StateT{reduction::reduction_upper_bound<AccScalarT>(),
               reduction::reduction_lower_bound<AccScalarT>()},
        &min_values);
    return {min_values, max_values};
}

}  // namespace reduce_family

}  // namespace cuda
}  // namespace tensorplay

#define TP_DEFINE_AMINMAX_DTYPE(FN, T) \
    std::tuple<Tensor, Tensor> FN(const Tensor& self, \
                                  const std::vector<int64_t>& dim, bool keepdim) { \
        const reduce_family::ReductionSpec spec = \
            reduce_family::make_reduction_spec(self, dim); \
        return reduce_family::aminmax_same_dtype<T>(self, spec, keepdim); \
    }
