#include "QuantTensorOperators.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "OutWrite.h"
#include "ReductionKernels.h"
#include <optional>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {

DEFINE_DISPATCH(sum_stub);
DEFINE_DISPATCH(sum_dim_stub);
DEFINE_DISPATCH(nansum_dim_stub);
DEFINE_DISPATCH(sum_squared_error_stub);
DEFINE_DISPATCH(sum_abs_error_stub);
DEFINE_DISPATCH(extrema_dim_stub);
DEFINE_DISPATCH(max_stub);
DEFINE_DISPATCH(max_dim_stub);
DEFINE_DISPATCH(min_stub);
DEFINE_DISPATCH(min_dim_stub);
DEFINE_DISPATCH(prod_stub);
DEFINE_DISPATCH(prod_dim_stub);
DEFINE_DISPATCH(all_stub);
DEFINE_DISPATCH(all_dim_stub);
DEFINE_DISPATCH(any_stub);
DEFINE_DISPATCH(any_dim_stub);
DEFINE_DISPATCH(argmax_stub);
DEFINE_DISPATCH(argmin_stub);
DEFINE_DISPATCH(median_stub);
DEFINE_DISPATCH(norm_stub);
DEFINE_DISPATCH(norm_dim_stub);
DEFINE_DISPATCH(var_mean_stub);

Tensor sum_kernel(const Tensor& self, DType dtype) {
    return sum_stub(DeviceType::CPU, self, dtype);
}

Tensor sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims, bool keepdim, DType dtype) {
    return sum_dim_stub(DeviceType::CPU, self, std::move(dims), keepdim, dtype);
}

Tensor sum_squared_error_kernel(const Tensor& self, const Tensor& other,
                                 const std::vector<int64_t>& dims, bool keepdim) {
    return sum_squared_error_stub(DeviceType::CPU, self, other, dims, keepdim);
}

Tensor sum_abs_error_kernel(const Tensor& self, const Tensor& other,
                            const std::vector<int64_t>& dims, bool keepdim) {
    return sum_abs_error_stub(DeviceType::CPU, self, other, dims, keepdim);
}

namespace {
// A narrow-float mean cannot be computed in its storage type: the running sum
// overflows past the type's maximum long before the mean does, and a
// whole-tensor element count also overflows when narrowed to it (the division
// then yields zero or nan). Sum and divide in single precision, and narrow the
// final quotient once.
bool mean_needs_opmath(DType out_dtype) {
    return out_dtype == DType::Float16 || out_dtype == DType::BFloat16;
}
} // namespace

Tensor mean_kernel(const Tensor& self, DType dtype) {
    if (isQuantizedType(self.dtype())) return quantized::moment(self, {}, false, false, 1., dtype);

    DType out_dtype = (dtype == DType::Undefined) ? (isFloatingOrComplexType(self.dtype()) ? self.dtype() : DType::Float32) : dtype;
    const int64_t n = self.numel();
    if (mean_needs_opmath(out_dtype)) {
        Tensor s = sum_kernel(self, DType::Float32);
        if (s.numel() == 1 && s.is_contiguous()) {
            *s.data_ptr<float>() /= static_cast<float>(n);
            return s.to(out_dtype);
        }
        s /= Scalar(n);
        return s.to(out_dtype);
    }
    Tensor s = sum_kernel(self, out_dtype);
    if (s.numel() == 1 && s.is_contiguous()) {
        if (out_dtype == DType::Float32) {
            *s.data_ptr<float>() /= static_cast<float>(n);
            return s;
        }
        if (out_dtype == DType::Float64) {
            *s.data_ptr<double>() /= static_cast<double>(n);
            return s;
        }
    }
    s /= Scalar(n);
    return s;
}

Tensor mean_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims, bool keepdim, DType dtype) {
    if (isQuantizedType(self.dtype())) return quantized::moment(self, dims, keepdim, false, 1., dtype);

    DType out_dtype = (dtype == DType::Undefined) ? (isFloatingOrComplexType(self.dtype()) ? self.dtype() : DType::Float32) : dtype;

    int64_t count = 1;
    const IntArrayRef shape = self.sizes();
    const int64_t nd = static_cast<int64_t>(shape.size());
    for (int64_t d : dims) {
        if (d < 0) d += nd;
        count *= (nd == 0) ? 1 : shape[static_cast<size_t>(d)];
    }

    auto inline_div_fp = [count](Tensor& s) -> bool {
        const int64_t sn = s.numel();
        if (sn <= 0 || sn > 16384 || !s.is_contiguous()) return false;
        const bool is_pow2 = count > 0 && (count & (count - 1)) == 0;
        if (s.dtype() == DType::Float32) {
            float* p = s.data_ptr<float>();
            if (is_pow2) {
                const float inv = 1.0f / static_cast<float>(count);
                int64_t i = 0;
#if defined(__aarch64__)
                const float32x4_t vinv = vdupq_n_f32(inv);
                for (; i + 16 <= sn; i += 16) {
                    vst1q_f32(p + i +  0, vmulq_f32(vld1q_f32(p + i +  0), vinv));
                    vst1q_f32(p + i +  4, vmulq_f32(vld1q_f32(p + i +  4), vinv));
                    vst1q_f32(p + i +  8, vmulq_f32(vld1q_f32(p + i +  8), vinv));
                    vst1q_f32(p + i + 12, vmulq_f32(vld1q_f32(p + i + 12), vinv));
                }
                for (; i + 4 <= sn; i += 4) {
                    vst1q_f32(p + i, vmulq_f32(vld1q_f32(p + i), vinv));
                }
#endif
                for (; i < sn; ++i) p[i] *= inv;
            } else {
                const float denom = static_cast<float>(count);
                int64_t i = 0;
#if defined(__aarch64__)
                const float32x4_t vden = vdupq_n_f32(denom);
                for (; i + 16 <= sn; i += 16) {
                    vst1q_f32(p + i +  0, vdivq_f32(vld1q_f32(p + i +  0), vden));
                    vst1q_f32(p + i +  4, vdivq_f32(vld1q_f32(p + i +  4), vden));
                    vst1q_f32(p + i +  8, vdivq_f32(vld1q_f32(p + i +  8), vden));
                    vst1q_f32(p + i + 12, vdivq_f32(vld1q_f32(p + i + 12), vden));
                }
                for (; i + 4 <= sn; i += 4) {
                    vst1q_f32(p + i, vdivq_f32(vld1q_f32(p + i), vden));
                }
#endif
                for (; i < sn; ++i) p[i] /= denom;
            }
            return true;
        }
        if (s.dtype() == DType::Float64) {
            double* p = s.data_ptr<double>();
            if (is_pow2) {
                const double inv = 1.0 / static_cast<double>(count);
                int64_t i = 0;
#if defined(__aarch64__)
                const float64x2_t vinv = vdupq_n_f64(inv);
                for (; i + 8 <= sn; i += 8) {
                    vst1q_f64(p + i + 0, vmulq_f64(vld1q_f64(p + i + 0), vinv));
                    vst1q_f64(p + i + 2, vmulq_f64(vld1q_f64(p + i + 2), vinv));
                    vst1q_f64(p + i + 4, vmulq_f64(vld1q_f64(p + i + 4), vinv));
                    vst1q_f64(p + i + 6, vmulq_f64(vld1q_f64(p + i + 6), vinv));
                }
                for (; i + 2 <= sn; i += 2) {
                    vst1q_f64(p + i, vmulq_f64(vld1q_f64(p + i), vinv));
                }
#endif
                for (; i < sn; ++i) p[i] *= inv;
            } else {
                const double denom = static_cast<double>(count);
                int64_t i = 0;
#if defined(__aarch64__)
                const float64x2_t vden = vdupq_n_f64(denom);
                for (; i + 8 <= sn; i += 8) {
                    vst1q_f64(p + i + 0, vdivq_f64(vld1q_f64(p + i + 0), vden));
                    vst1q_f64(p + i + 2, vdivq_f64(vld1q_f64(p + i + 2), vden));
                    vst1q_f64(p + i + 4, vdivq_f64(vld1q_f64(p + i + 4), vden));
                    vst1q_f64(p + i + 6, vdivq_f64(vld1q_f64(p + i + 6), vden));
                }
                for (; i + 2 <= sn; i += 2) {
                    vst1q_f64(p + i, vdivq_f64(vld1q_f64(p + i), vden));
                }
#endif
                for (; i < sn; ++i) p[i] /= denom;
            }
            return true;
        }
        return false;
    };

    if (mean_needs_opmath(out_dtype)) {
        Tensor s = sum_dim_kernel(self, dims, keepdim, DType::Float32);
        if (!inline_div_fp(s)) s /= Scalar(count);
        return s.to(out_dtype);
    }
    Tensor s = sum_dim_kernel(self, dims, keepdim, out_dtype);
    if (!inline_div_fp(s)) s /= Scalar(count);
    return s;
}

// Autograd helper for mean.dim.  The forward reduction already returns a
// broadcast-compatible view when keepdim=true; for keepdim=false restore the
// reduced singleton dimensions before expanding to the input shape.  This is
// intentionally a view/pointwise composition so CPU and CUDA share the exact
// same gradient semantics without another reduction kernel.
Tensor mean_dim_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const std::vector<int64_t>& dims, bool keepdim) {
    std::vector<int64_t> normalized;
    normalized.reserve(dims.size());
    for (int64_t d : dims) {
        if (d < 0) d += self.dim();
        if (d < 0 || d >= self.dim()) {
            TP_THROW(IndexError, "mean.dim backward: dimension out of range");
        }
        normalized.push_back(d);
    }
    std::sort(normalized.begin(), normalized.end());
    if (std::adjacent_find(normalized.begin(), normalized.end()) != normalized.end()) {
        TP_THROW(RuntimeError, "mean.dim backward: duplicate dimensions");
    }
    Tensor expanded = grad_output;
    if (!keepdim) {
        for (int64_t d : normalized) expanded = expanded.unsqueeze(d);
    }
    int64_t count = 1;
    for (int64_t d : normalized) count *= self.size(d);
    Tensor grad = expanded.expand(static_cast<std::vector<int64_t>>(self.shape())) /
                  Scalar(static_cast<float>(count));
    return grad.dtype() == self.dtype() ? grad : grad.to(self.dtype());
}

Tensor max_kernel(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::extrema(self, true);

    return max_stub(DeviceType::CPU, self);
}

// singleton dims and broadcast back to the input shape.
Tensor sum_dim_backward_kernel(const Tensor& grad_output, const Tensor& self,
                               const std::vector<int64_t>& dims, bool keepdim) {
    std::vector<int64_t> normalized;
    normalized.reserve(dims.size());
    for (int64_t d : dims) {
        if (d < 0) d += self.dim();
        if (d < 0 || d >= self.dim()) {
            TP_THROW(IndexError, "sum.dim backward: dimension out of range");
        }
        normalized.push_back(d);
    }
    std::sort(normalized.begin(), normalized.end());
    Tensor expanded = grad_output;
    if (!keepdim) {
        // Insert unit dims at the ORIGINAL (ascending) positions: after the
        // reduction the surviving dims are left-packed, so ascending order
        // restores the exact source layout (reverse order misaligns).
        for (int64_t d : normalized) {
            expanded = expanded.unsqueeze(d);
        }
    }
    return expanded.expand(static_cast<std::vector<int64_t>>(self.shape()));
}

std::tuple<Tensor, Tensor> max_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    if (isQuantizedType(self.dtype())) return quantized::extrema_dim(self, dim, keepdim, true);

    return max_dim_stub(DeviceType::CPU, self, dim, keepdim);
}

Tensor min_kernel(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::extrema(self, false);

    return min_stub(DeviceType::CPU, self);
}

std::tuple<Tensor, Tensor> min_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    if (isQuantizedType(self.dtype())) return quantized::extrema_dim(self, dim, keepdim, false);

    return min_dim_stub(DeviceType::CPU, self, dim, keepdim);
}

Tensor prod_kernel(const Tensor& self, DType dtype) {
    return prod_stub(DeviceType::CPU, self, dtype);
}

Tensor prod_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims, bool keepdim, DType dtype) {
    return prod_dim_stub(DeviceType::CPU, self, std::move(dims), keepdim, dtype);
}

namespace {

template <typename T>
bool complex_truth_cpu(const complex<T>& value) {
    return static_cast<bool>(value.real()) || static_cast<bool>(value.imag());
}

Tensor complex_logic_reduce(const Tensor& self, const std::vector<int64_t>& dims_in,
                            bool keepdim, bool want_all) {
    const int64_t nd = self.dim();
    Tensor out;
    std::vector<int64_t> dims;
    if (nd == 0) {
        if (!dims_in.empty()) {
            for (int64_t d : dims_in) {
                if (d != 0 && d != -1) {
                    TP_THROW(IndexError, "Dimension out of range (expected to be in range of [0, -1], but got ", d, ")");
                }
            }
        }
        const Tensor src = self.contiguous();
        bool result = want_all;
        switch (src.dtype()) {
#define TP_CLR_SCALAR(ctype, name_) \
            case DType::name_: { \
                const ctype value = *reinterpret_cast<const ctype*>(src.data_ptr()); \
                result = static_cast<bool>(value); \
                break; \
            }
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_CLR_SCALAR)
#define TP_CLR_COMPLEX_SCALAR(ctype, name_) \
            case DType::name_: { \
                const ctype value = *reinterpret_cast<const ctype*>(src.data_ptr()); \
                result = complex_truth_cpu(value); \
                break; \
            }
            TENSORPLAY_FORALL_COMPLEX_TYPES(TP_CLR_COMPLEX_SCALAR)
#undef TP_CLR_COMPLEX_SCALAR
            default: break;
        }
        Tensor out_scalar = Tensor::zeros({}, DType::Bool, self.device());
        out_scalar.fill_(Scalar(result));
        return out_scalar;
    }
    std::vector<bool> mask(static_cast<size_t>(nd), false);
    for (int64_t d : dims_in) {
        int64_t norm = d < 0 ? d + nd : d;
        if (norm < 0 || norm >= nd) {
            TP_THROW(IndexError, "Dimension out of range (expected to be in range of [", -nd, ", ", nd - 1, "], but got ", d, ")");
        }
        if (!mask[static_cast<size_t>(norm)]) {
            mask[static_cast<size_t>(norm)] = true;
            dims.push_back(norm);
        }
    }
    if (dims.empty()) {
        for (int64_t i = 0; i < nd; ++i) mask[static_cast<size_t>(i)] = true;
    }
    const auto shape = static_cast<std::vector<int64_t>>(self.shape());
    std::vector<int64_t> out_shape;
    out_shape.reserve(static_cast<size_t>(nd));
    for (int64_t i = 0; i < nd; ++i) {
        if (mask[static_cast<size_t>(i)]) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(shape[static_cast<size_t>(i)]);
        }
    }
    out = want_all ? Tensor::ones(out_shape, DType::Bool, self.device())
                   : Tensor::zeros(out_shape, DType::Bool, self.device());
    if (self.numel() == 0) return out;
    Tensor src = self.contiguous();
    std::vector<int64_t> out_strides(static_cast<size_t>(nd), 0);
    {
        int64_t stride = 1;
        for (int64_t i = nd - 1; i >= 0; --i) {
            if (!mask[static_cast<size_t>(i)]) {
                out_strides[static_cast<size_t>(i)] = stride;
                stride *= shape[static_cast<size_t>(i)];
            }
        }
    }
    bool* out_ptr = out.data_ptr<bool>();
    std::vector<int64_t> coords(static_cast<size_t>(nd), 0);
    auto run_for_type = [&](auto* data) {
        using ctype = std::remove_pointer_t<decltype(data)>;
        for (int64_t idx = 0; idx < src.numel(); ++idx) {
            bool truth;
            if constexpr (is_complex_type_v<ctype>) {
                truth = complex_truth_cpu(data[idx]);
            } else {
                truth = static_cast<bool>(data[idx]);
            }
            if (want_all ? !truth : truth) {
                int64_t off = 0;
                for (int64_t i = 0; i < nd; ++i)
                    off += coords[static_cast<size_t>(i)] * out_strides[static_cast<size_t>(i)];
                out_ptr[off] = truth;
                if (want_all) {
                    // Count whether any output remains true is unnecessary for
                    // correctness; the early exit only helps dense reductions.
                }
            }
            for (int64_t i = nd - 1; i >= 0; --i) {
                if (++coords[static_cast<size_t>(i)] < shape[static_cast<size_t>(i)]) break;
                coords[static_cast<size_t>(i)] = 0;
            }
        }
    };
    switch (src.dtype()) {
#define TP_CLR_CASE(ctype, name_) \
        case DType::name_: { \
            const ctype* data = reinterpret_cast<const ctype*>(src.data_ptr()); \
            run_for_type(data); \
            break; \
        }
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_CLR_CASE)
        TENSORPLAY_FORALL_COMPLEX_TYPES(TP_CLR_CASE)
        default: TP_THROW(NotImplementedError, want_all ? "all not implemented for this dtype"
                                                        : "any not implemented for this dtype");
    }
#undef TP_CLR_CASE
#undef TP_CLR_SCALAR
    return out;
}

}  // namespace

Tensor all_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_logic_reduce(self, {}, false, true);
    return all_stub(DeviceType::CPU, self);
}

Tensor all_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims, bool keepdim) {
    if (isComplexType(self.dtype())) return complex_logic_reduce(self, dims, keepdim, true);
    return all_dim_stub(DeviceType::CPU, self, std::move(dims), keepdim);
}

Tensor all_dim_int_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    return all_dim_kernel(self, std::vector<int64_t>{dim}, keepdim);
}

Tensor any_kernel(const Tensor& self) {
    if (isComplexType(self.dtype())) return complex_logic_reduce(self, {}, false, false);
    return any_stub(DeviceType::CPU, self);
}

Tensor any_dim_kernel(const Tensor& self, const std::vector<int64_t>& dims, bool keepdim) {
    if (isComplexType(self.dtype())) return complex_logic_reduce(self, dims, keepdim, false);
    return any_dim_stub(DeviceType::CPU, self, std::move(dims), keepdim);
}

Tensor any_dim_int_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    return any_dim_kernel(self, std::vector<int64_t>{dim}, keepdim);
}

Tensor argmax_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    return argmax_stub(DeviceType::CPU, self, dim, keepdim);
}

Tensor argmin_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    return argmin_stub(DeviceType::CPU, self, dim, keepdim);
}

Tensor var_kernel(const Tensor& self, int64_t correction) {
    return var_mean_stub(DeviceType::CPU, self, std::vector<int64_t>{},
                         correction, false).first;
}

Tensor var_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction, bool keepdim) {
    return var_mean_stub(DeviceType::CPU, self, dim, correction, keepdim).first;
}

Tensor std_kernel(const Tensor& self, int64_t correction) {
    if (isQuantizedType(self.dtype())) return quantized::moment(self, {}, false, true, correction);

    return var_kernel(self, correction).sqrt();
}

Tensor std_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction, bool keepdim) {
    if (isQuantizedType(self.dtype())) return quantized::moment(self, dim, keepdim, true, correction);

    return var_dim_kernel(self, dim, correction, keepdim).sqrt();
}

Tensor norm_kernel(const Tensor& self, double p) {
    if (self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
        self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16 ||
        isComplexType(self.dtype())) {
        return norm_stub(DeviceType::CPU, self, p);
    }
    if (std::isinf(p)) {
        if (p > 0) return self.abs().max();
        else return self.abs().min();
    }
    return self.abs().pow(Scalar(p)).sum().pow(Scalar(1.0/p));
}

Tensor norm_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, double p, bool keepdim) {
    if (self.dtype() == DType::Float32 || self.dtype() == DType::Float64 ||
        self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16 ||
        isComplexType(self.dtype())) {
        return norm_dim_stub(DeviceType::CPU, self, dim, p, keepdim);
    }
    if (std::isinf(p)) {
        Tensor abs = self.abs();
        if (p > 0) return Tensor::amax(abs, dim, keepdim);
        else return Tensor::amin(abs, dim, keepdim);
    }
    return self.abs().pow(Scalar(p)).sum(dim, keepdim).pow(Scalar(1.0/p));
}

// The Frobenius spelling reduces the same p=2 vector norm over at most two
// dimensions.
Tensor frobenius_norm_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                 bool keepdim) {
    if (dim.size() > 2) {
        TP_THROW(ValueError, "frobenius_norm: Expected at most 2 dimensions, but got ",
                 dim.size(), " dimensions instead");
    }
    return norm_dim_kernel(self, dim, 2.0, keepdim);
}

Tensor& frobenius_norm_out_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                 bool keepdim, Tensor& out) {
    write_out(out, frobenius_norm_dim_kernel(self, dim, keepdim));
    return out;
}

Tensor median_kernel(const Tensor& self) {
    return median_stub(DeviceType::CPU, self);
}

TENSORPLAY_LIBRARY_IMPL(CPU, ReductionKernels) {
    m.impl("sum", sum_kernel);
    m.impl("sum.dim_IntList", sum_dim_kernel);
    m.impl("sum_squared_error", sum_squared_error_kernel);
    m.impl("sum_abs_error", sum_abs_error_kernel);
    m.impl("mean", mean_kernel);
    m.impl("mean.dim", mean_dim_kernel);
    m.impl("mean_dim_backward", mean_dim_backward_kernel);
    m.impl("_sum_dim_backward", sum_dim_backward_kernel);
    m.impl("max", max_kernel);
    m.impl("max.dim", max_dim_kernel);
    m.impl("min", min_kernel);
    m.impl("min.dim", min_dim_kernel);
    m.impl("prod", prod_kernel);
    m.impl("prod.dim_IntList", prod_dim_kernel);
    m.impl("all", all_kernel);
    m.impl("all.dim", all_dim_int_kernel);
    m.impl("any", any_kernel);
    m.impl("any.dim", any_dim_int_kernel);
    m.impl("argmax", argmax_kernel);
    m.impl("argmin", argmin_kernel);
    m.impl("var", var_kernel);
    m.impl("var.dim", var_dim_kernel);
    m.impl("std", std_kernel);
    m.impl("std.dim", std_dim_kernel);
    m.impl("median", median_kernel);
    m.impl("norm", norm_kernel);
    m.impl("norm.dim", norm_dim_kernel);
    m.impl("frobenius_norm.dim", frobenius_norm_dim_kernel);
    m.impl("frobenius_norm.out", frobenius_norm_out_kernel);
}

} // namespace cpu
} // namespace tensorplay
