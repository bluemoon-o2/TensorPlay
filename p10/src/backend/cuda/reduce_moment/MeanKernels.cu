#include "ReduceEngine.cuh"

#include "QuantTensorOperators.h"
#include "Complex.h"

#include <cstdint>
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

template <typename T, typename OutT, int kVec>
__global__ void __launch_bounds__(256)
nanmean_lastdim_warp_vec_kernel(const T* __restrict__ input, int64_t rows,
                                int64_t slice, OutT* __restrict__ output) {
    constexpr int kRowsPerBlock = 256 / 32;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + warp;
    if (row >= rows) return;
    const int64_t nvec = slice / kVec;
    const uint4* vecs = reinterpret_cast<const uint4*>(input + row * slice);
    float sum = 0.0f;
    int count = 0;
    for (int64_t i = lane; i < nvec; i += 32) {
        const uint4 raw = vecs[i];
        const T* vals = reinterpret_cast<const T*>(&raw);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            const float v = static_cast<float>(vals[j]);
            if (v == v) {
                sum += v;
                ++count;
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
        count += __shfl_down_sync(0xffffffffu, count, off);
    }
    if (lane == 0) {
        output[row] = static_cast<OutT>(
            count > 0 ? (sum / static_cast<float>(count))
                      : std::numeric_limits<float>::quiet_NaN());
    }
}

template <typename T, typename OutT, int kVec>
__global__ void __launch_bounds__(256)
nanmean_lastdim_block_vec_kernel(const T* __restrict__ input, int64_t slice,
                                 OutT* __restrict__ output) {
    constexpr int kWarps = 256 / 32;
    __shared__ float s_sum[kWarps];
    __shared__ int s_cnt[kWarps];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t nvec = slice / kVec;
    const uint4* vecs = reinterpret_cast<const uint4*>(input + row * slice);
    float sum = 0.0f;
    int count = 0;
    for (int64_t i = tid; i < nvec; i += 256) {
        const uint4 raw = vecs[i];
        const T* vals = reinterpret_cast<const T*>(&raw);
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            const float v = static_cast<float>(vals[j]);
            if (v == v) {
                sum += v;
                ++count;
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, off);
        count += __shfl_down_sync(0xffffffffu, count, off);
    }
    if (lane == 0) {
        s_sum[warp] = sum;
        s_cnt[warp] = count;
    }
    __syncthreads();
    if (warp == 0) {
        sum = lane < kWarps ? s_sum[lane] : 0.0f;
        count = lane < kWarps ? s_cnt[lane] : 0;
#pragma unroll
        for (int off = kWarps / 2; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
            count += __shfl_down_sync(0xffffffffu, count, off);
        }
        if (lane == 0) {
            output[row] = static_cast<OutT>(
                count > 0 ? (sum / static_cast<float>(count))
                          : std::numeric_limits<float>::quiet_NaN());
        }
    }
}

template <typename T, typename OutT>
void launch_nanmean_lastdim_vec(const T* in_ptr, int64_t rows, int64_t slice,
                                OutT* out_ptr, cudaStream_t stream) {
    constexpr int kVec = static_cast<int>(16 / sizeof(T));
#if !defined(USE_ROCM) && !defined(USE_COREX) && !defined(__ILUVATAR__)
    if (slice <= 2048) {
        const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
        nanmean_lastdim_warp_vec_kernel<T, OutT, kVec><<<grid, 256, 0, stream>>>(
            in_ptr, rows, slice, out_ptr);
    } else {
        nanmean_lastdim_block_vec_kernel<T, OutT, kVec>
            <<<static_cast<unsigned>(rows), 256, 0, stream>>>(
                in_ptr, slice, out_ptr);
    }
#else
    (void)in_ptr; (void)rows; (void)slice; (void)out_ptr; (void)stream;
#endif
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
#if !defined(USE_ROCM) && !defined(USE_COREX) && !defined(__ILUVATAR__)
    if (dim_opt.has_value() && self.dim() >= 1 && self.numel() > 0 &&
        self.is_contiguous()) {
        int64_t d = *dim_opt;
        if (d < 0) d += self.dim();
        if (d == self.dim() - 1) {
            const int64_t slice = self.size(d);
            const int64_t rows = self.numel() / slice;
            const DType in_dt = self.dtype();
            const DType out_dt =
                acc_dt != DType::Undefined
                    ? acc_dt
                    : (isReducedFloatingType(in_dt) ? DType::Float32 : in_dt);
            const bool supported_dt =
                (in_dt == DType::Float16 || in_dt == DType::BFloat16 ||
                 in_dt == DType::Float32) &&
                (out_dt == in_dt || out_dt == DType::Float32);
            const int64_t kvec =
                supported_dt ? (16 / static_cast<int64_t>(self.itemsize())) : 0;
            if (supported_dt && rows >= 1 && rows <= 2147483647 &&
                slice >= 16 && (slice % kvec == 0) &&
                (reinterpret_cast<uintptr_t>(self.data_ptr()) & 15u) == 0u) {
                std::vector<int64_t> out_shape(self.sizes().begin(),
                                               self.sizes().end());
                if (keepdim) {
                    out_shape[static_cast<size_t>(d)] = 1;
                } else {
                    out_shape.pop_back();
                }
                Tensor out = Tensor::empty(out_shape, out_dt, self.device());
                const auto stream = getCurrentCUDAStream().stream();
                if (in_dt == DType::Float16 && out_dt == DType::Float16) {
                    launch_nanmean_lastdim_vec(
                        self.data_ptr<Half>(), rows, slice,
                        out.data_ptr<Half>(), stream);
                } else if (in_dt == DType::Float16) {
                    launch_nanmean_lastdim_vec(
                        self.data_ptr<Half>(), rows, slice,
                        out.data_ptr<float>(), stream);
                } else if (in_dt == DType::BFloat16 &&
                           out_dt == DType::BFloat16) {
                    launch_nanmean_lastdim_vec(
                        self.data_ptr<BFloat16>(), rows, slice,
                        out.data_ptr<BFloat16>(), stream);
                } else if (in_dt == DType::BFloat16) {
                    launch_nanmean_lastdim_vec(
                        self.data_ptr<BFloat16>(), rows, slice,
                        out.data_ptr<float>(), stream);
                } else {
                    launch_nanmean_lastdim_vec(
                        self.data_ptr<float>(), rows, slice,
                        out.data_ptr<float>(), stream);
                }
                checkCuda(cudaGetLastError(), "CUDA fused nanmean launch");
                return out;
            }
        }
    }
#endif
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
