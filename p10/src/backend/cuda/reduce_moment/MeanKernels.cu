#include "ReduceEngine.cuh"

#include "QuantTensorOperators.h"
#include "Complex.h"

#include <limits>
#include <optional>
#include <vector>

namespace tensorplay {
namespace cuda {

using namespace reduce_family;

namespace {

template <typename T, typename OutT = T>
Tensor mean_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim, DType dtype) {
    using AccT = same_dtype_acc_t<T>;
    if (input.numel() == 0) {
        return Tensor::full(
            reduction_output_shape(input, spec, keepdim),
            Scalar(std::numeric_limits<float>::quiet_NaN()), dtype, input.device());
    }
    using FactorT = typename tensorplay::scalar_value_type<AccT>::type;
    const FactorT factor = FactorT(1) / static_cast<FactorT>(spec.reduced_numel);
    return run_reduction_typed<T, AccT, OutT>(
        input, spec, keepdim, dtype, MeanOps<T, AccT, OutT>{factor}, AccT(0));
}

Tensor nanmean_cuda(const Tensor& self, std::optional<int64_t> dim_opt, bool keepdim,
                    std::optional<DType> dtype) {
    DType acc_dt = dtype.value_or(DType::Undefined);
    if (!isFloatingType(self.dtype()) && !isComplexType(self.dtype())) {
        TP_THROW(TypeError,
                 "nanmean(): expected input to have floating point or complex dtype but got ",
                 toString(self.dtype()));
    }
    if (acc_dt != DType::Undefined && !isFloatingType(acc_dt) &&
        !isComplexType(acc_dt)) {
        TP_THROW(TypeError,
                 "nanmean(): could not infer output dtype. Optional dtype must be either a floating point or complex dtype. Got: ",
                 toString(acc_dt));
    }
    Tensor x = self;
    if (acc_dt != DType::Undefined && x.dtype() != acc_dt) {
        x = x.to(acc_dt);
    } else if (isReducedFloatingType(x.dtype()) && acc_dt == DType::Undefined) {
        x = x.to(DType::Float32);
    }
    std::vector<int64_t> dims;
    if (dim_opt.has_value()) dims.push_back(*dim_opt);
    else {
        for (int64_t i = 0; i < x.dim(); ++i) dims.push_back(i);
    }
    Tensor factor =
        ops::isnan(x).logical_not().sum(dims, keepdim, DType::Float32);
    Tensor result =
        nansum_cuda2(x, dims, keepdim).div(factor);
    return result.to(acc_dt != DType::Undefined ? acc_dt : result.dtype());
}

} // namespace

Tensor mean_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim, DType dtype) {
    if (isQuantizedType(self.dtype())) return quantized::moment(self, dim, keepdim, false, 1., dtype);

    DType out_dtype = dtype;
    if (out_dtype == DType::Undefined) {
        out_dtype = isFloatingOrComplexType(self.dtype()) ? self.dtype() : DType::Float32;
    }
    const ReductionSpec spec = make_reduction_spec(self, dim);
    if (self.dtype() == DType::Float16 && out_dtype == DType::Float32) {
        return mean_same_dtype<Half, float>(self, spec, keepdim, out_dtype);
    }
    if (self.dtype() == DType::BFloat16 && out_dtype == DType::Float32) {
        return mean_same_dtype<BFloat16, float>(self, spec, keepdim, out_dtype);
    }
    if (isComplexType(self.dtype())) {
        if (self.dtype() == DType::ComplexHalf || self.dtype() == DType::BComplex32) {
            if (out_dtype == DType::ComplexFloat) {
                return mean_same_dtype<tensorplay::complex<Half>, tensorplay::complex<float>>(
                    self, spec, keepdim, out_dtype);
            }
            return mean_same_dtype<tensorplay::complex<Half>, tensorplay::complex<Half>>(
                self, spec, keepdim, out_dtype);
        }
        if (self.dtype() == DType::ComplexFloat) {
            return mean_same_dtype<tensorplay::complex<float>>(self, spec, keepdim, out_dtype);
        }
        return mean_same_dtype<tensorplay::complex<double>>(self, spec, keepdim, out_dtype);
    }
    Tensor input = self.dtype() == out_dtype ? self : self.to(out_dtype);
    const ReductionSpec input_spec = make_reduction_spec(input, dim);
    TP_DISPATCH_FLOAT_REDUCTION(mean_same_dtype, input.dtype(), input, input_spec, keepdim, out_dtype);
}

Tensor mean_kernel(const Tensor& self, DType dtype) {
    if (isQuantizedType(self.dtype())) return quantized::moment(self, {}, false, false, 1., dtype);

    return mean_dim_kernel(self, {}, false, dtype);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceMeanKernels) {
    m.impl("nanmean", nanmean_cuda);
    m.impl("mean", mean_kernel);
    m.impl("mean.dim", mean_dim_kernel);
}

} // namespace cuda
} // namespace tensorplay
