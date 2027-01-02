// Core operators - CUDA kernels: clamp family: elementwise bounding with optional floor, ceiling and
// tensor-valued bounds.
//
// Pointwise kernels over a grid-stride loop; the shared plumbing comes
// from the pointwise header and the per-operator bodies live here.

#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"
#include <cuda_runtime.h>

#include <vector>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <optional>
#include <string>

namespace tensorplay {
namespace cuda {
namespace {

// Single-precision clamp functors for float/Half/BFloat16 so consumer GPUs
// avoid 64-bit compares on every element; integer/double keep HFn48/HFn49.
struct ClampMinFastFn {
    float lo_f;
    __host__ __device__ explicit ClampMinFastFn(float lo) : lo_f(lo) {}
    template <typename T>
    __host__ __device__ T operator()(T x) const {
        if constexpr (std::is_same_v<T, float>) {
            return x < lo_f ? lo_f : x;
        } else {
            const T lo_t = static_cast<T>(lo_f);
            return static_cast<float>(x) < static_cast<float>(lo_t) ? lo_t : x;
        }
    }
};

struct ClampMaxFastFn {
    float hi_f;
    __host__ __device__ explicit ClampMaxFastFn(float hi) : hi_f(hi) {}
    template <typename T>
    __host__ __device__ T operator()(T x) const {
        if constexpr (std::is_same_v<T, float>) {
            return x > hi_f ? hi_f : x;
        } else {
            const T hi_t = static_cast<T>(hi_f);
            return static_cast<float>(x) > static_cast<float>(hi_t) ? hi_t : x;
        }
    }
};

inline bool is_clamp_fast_float(DType dt) {
    return dt == DType::Float16 || dt == DType::BFloat16 ||
           dt == DType::Float32;
}

template <typename Fn>
inline Tensor clamp_fast_unary_cuda(const Tensor& self, Fn fn) {
    Tensor out = Tensor::empty(shape_of(self), self.dtype(), self.device());
    if (self.numel() == 0) return out;
    if (packed_pointwise_destination(self, out)) {
        switch (self.dtype()) {
            case DType::Float16:
                launch_packed_unary(self, out, [fn] __host__ __device__(Half v) -> Half { return fn(v); });
                CUDA_CHECK(cudaGetLastError());
                return out;
            case DType::BFloat16:
                launch_packed_unary(self, out, [fn] __host__ __device__(BFloat16 v) -> BFloat16 { return fn(v); });
                CUDA_CHECK(cudaGetLastError());
                return out;
            case DType::Float32:
                launch_packed_unary(self, out, [fn] __host__ __device__(float v) -> float { return fn(v); });
                CUDA_CHECK(cudaGetLastError());
                return out;
            default: break;
        }
    }
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_const_input(self)
        .build();
    switch (self.dtype()) {
        case DType::Float16:
            gpu_kernel(iter, [fn] __host__ __device__(Half v) -> Half { return fn(v); });
            break;
        case DType::BFloat16:
            gpu_kernel(iter, [fn] __host__ __device__(BFloat16 v) -> BFloat16 { return fn(v); });
            break;
        case DType::Float32:
            gpu_kernel(iter, [fn] __host__ __device__(float v) -> float { return fn(v); });
            break;
        default: break;
    }
    CUDA_CHECK(cudaGetLastError());
    return out;
}

Tensor clamp_min_scalar_cuda(const Tensor& self, const Scalar& min) {
    double lo = min.toDouble();
    if (is_clamp_fast_float(self.dtype()) &&
        (lo == lo) && std::isfinite(lo)) {
        return clamp_fast_unary_cuda(self, ClampMinFastFn{static_cast<float>(lo)});
    }
    return dtype_unary_cuda(self,
                            HFn48{lo},
                            "clamp_min");
}

Tensor clamp_max_scalar_cuda(const Tensor& self, const Scalar& max) {
    double hi = max.toDouble();
    if (is_clamp_fast_float(self.dtype()) &&
        (hi == hi) && std::isfinite(hi)) {
        return clamp_fast_unary_cuda(self, ClampMaxFastFn{static_cast<float>(hi)});
    }
    return dtype_unary_cuda(self,
                            HFn49{hi},
                            "clamp_max");
}

Tensor clamp_min_tensor_cuda(const Tensor& self, const Tensor& min) {
    return binary_same_cuda(self, min,
                            HFn50{},
                            "clamp_min");
}

Tensor clamp_max_tensor_cuda(const Tensor& self, const Tensor& max) {
    return binary_same_cuda(self, max,
                            HFn51{},
                            "clamp_max");
}

Tensor clip_cuda(const Tensor& self, const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    if (min.has_value() && max.has_value()) {
        Tensor r = clamp_min_scalar_cuda(self, *min);
        return clamp_max_scalar_cuda(r, *max);
    }
    if (min.has_value()) return clamp_min_scalar_cuda(self, *min);
    if (max.has_value()) return clamp_max_scalar_cuda(self, *max);
    return self.clone();
}

Tensor& clamp__cuda(Tensor& self, const std::optional<Scalar>& min, const std::optional<Scalar>& max) {
    clamp_kernel_into_cuda(self, self, min, max);
    return self;
}

// Keep them separate from clamp_ (which accepts two optional bounds): these
// are the unsuffixed dispatcher names used by the generated native schemas.

Tensor& clamp_min__scalar_cuda(Tensor& self, const Scalar& min) {
    dtype_unary_into(self, self, HFn48{min.toDouble()}, "clamp_min");
    return self;
}

Tensor& clamp_max__scalar_cuda(Tensor& self, const Scalar& max) {
    dtype_unary_into(self, self, HFn49{max.toDouble()}, "clamp_max");
    return self;
}

// ===========================================================================
// Activations
// ===========================================================================

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, ClampKernels) {
    m.impl("clamp_", clamp__cuda);
    m.impl("clamp_min", clamp_min_scalar_cuda);
    m.impl("clamp_max", clamp_max_scalar_cuda);
    m.impl("clamp_min_", clamp_min__scalar_cuda);
    m.impl("clamp_max_", clamp_max__scalar_cuda);
    m.impl("clamp_min.Scalar", clamp_min_scalar_cuda);
    m.impl("clamp_max.Scalar", clamp_max_scalar_cuda);
    m.impl("clamp_min.Tensor", clamp_min_tensor_cuda);
    m.impl("clamp_max.Tensor", clamp_max_tensor_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
