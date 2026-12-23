// Shared helpers for the shape-only kernels of the meta device.
//
// A meta tensor records sizes, strides, dtype and device but owns no element
// data, so every kernel here returns an unbacked allocation created straight
// through TensorImpl -- never through the dispatcher, which would redispatch
// back into the same-named op and recurse.  The helpers also carry the small
// dtype and shape rules (promotion, reduction extents) that the per-category
// kernel files share.

#pragma once

#include "Tensor.h"
#include "TensorImpl.h"
#include "Context.h"
#include "DType.h"
#include "MemoryFormat.h"
#include "Scalar.h"
#include "TypePromotion.h"
#include "TypeProperties.h"
#include "Utils.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace tensorplay {
namespace meta {

inline Tensor empty_meta(std::vector<int64_t> size, DType dtype,
                         const Device& device) {
    return Tensor(make_intrusive<TensorImpl>(size, dtype, device));
}

inline std::vector<int64_t> shape_of(const Tensor& t) {
    return static_cast<std::vector<int64_t>>(t.shape());
}

inline std::vector<int64_t> broadcast2(const Tensor& a, const Tensor& b) {
    return broadcast_shapes(shape_of(a), shape_of(b));
}

// Fast check: row-major contiguous (not channels-last and not non-contiguous).
inline bool is_row_major_contiguous(const Tensor& t) {
    return t.is_contiguous() &&
           t.impl()->memory_format() == MemoryFormat::Contiguous;
}

inline Tensor empty_meta_strided(const std::vector<int64_t>& size,
                                 const std::vector<int64_t>& strides,
                                 DType dtype, const Device& device,
                                 MemoryFormat format = MemoryFormat::Contiguous) {
    auto impl = make_intrusive<TensorImpl>(size, strides, dtype, device);
    if (format == MemoryFormat::ChannelsLast ||
        format == MemoryFormat::ChannelsLast3d) {
        impl->set_memory_format(format);
    }
    return Tensor(std::move(impl));
}

inline Tensor empty_meta_channels_last(const std::vector<int64_t>& size,
                                       DType dtype, const Device& device) {
    if (size.size() == 4) {
        return empty_meta_strided(size, get_channels_last_strides(size), dtype,
                                  device, MemoryFormat::ChannelsLast);
    }
    if (size.size() == 5) {
        return empty_meta_strided(size, get_channels_last_strides(size), dtype,
                                  device, MemoryFormat::ChannelsLast3d);
    }
    return empty_meta(size, dtype, device);
}

// Compute dense output strides preserving the dimension order of `ref`
// (matching TensorIterator dense stride ordering: sort dims by ascending
// stride, tie-break by descending dim index, then accumulate products).
inline std::vector<int64_t> dense_strides_like(
    const std::vector<int64_t>& out_shape, const Tensor& ref) {
    const size_t nd = out_shape.size();
    if (nd == 0) return {};
    if (static_cast<size_t>(ref.dim()) == nd) {
        if (nd == 4 && ref.is_contiguous(MemoryFormat::ChannelsLast)) {
            return get_channels_last_strides(out_shape);
        }
        if (nd == 5 && ref.is_contiguous(MemoryFormat::ChannelsLast3d)) {
            return get_channels_last_strides(out_shape);
        }
    }
    std::vector<size_t> order(nd);
    for (size_t i = 0; i < nd; ++i) order[i] = i;
    const size_t ref_nd = static_cast<size_t>(ref.dim());
    const size_t pad = nd >= ref_nd ? nd - ref_nd : 0;
    auto ref_stride = [&](size_t d) -> int64_t {
        if (d < pad) return std::numeric_limits<int64_t>::max();
        const size_t rd = d - pad;
        const int64_t sz = ref.size(rd);
        const int64_t st = ref.stride(rd);
        if (sz <= 1 || st == 0) return std::numeric_limits<int64_t>::max();
        return st;
    };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const int64_t sa = ref_stride(a);
        const int64_t sb = ref_stride(b);
        if (sa != sb) return sa < sb;
        return a > b;
    });
    std::vector<int64_t> strides(nd, 1);
    int64_t prod = 1;
    for (size_t idx : order) {
        strides[idx] = prod;
        prod *= out_shape[idx];
    }
    return strides;
}

// Unary pointwise / layout-preserving meta allocation:
// - Row-major contiguous fast path: 2 register loads -> empty_meta (~0 ns overhead)
// - ChannelsLast / ChannelsLast3d: exact NHWC / NDHWC strides + MemoryFormat tag
// - Transposed / arbitrary strided: exact TensorIterator dense stride order.
inline Tensor empty_meta_like_layout(const Tensor& src, DType dtype,
                                     std::optional<Device> device_opt = std::nullopt) {
    const Device dev = device_opt.has_value() ? *device_opt : src.device();
    if (TP_LIKELY(is_row_major_contiguous(src))) {
        return empty_meta(shape_of(src), dtype, dev);
    }
    const auto out_shape = shape_of(src);
    if (out_shape.size() == 4 && src.is_contiguous(MemoryFormat::ChannelsLast)) {
        return empty_meta_strided(out_shape, get_channels_last_strides(out_shape),
                                  dtype, dev, MemoryFormat::ChannelsLast);
    }
    if (out_shape.size() == 5 && src.is_contiguous(MemoryFormat::ChannelsLast3d)) {
        return empty_meta_strided(out_shape, get_channels_last_strides(out_shape),
                                  dtype, dev, MemoryFormat::ChannelsLast3d);
    }
    return empty_meta_strided(out_shape, dense_strides_like(out_shape, src),
                              dtype, dev);
}

// Binary pointwise meta allocation preserving NHWC / transposed stride order.
inline Tensor empty_meta_broadcast_layout(const Tensor& a, const Tensor& b,
                                          DType dtype) {
    if (TP_LIKELY(is_row_major_contiguous(a) && is_row_major_contiguous(b))) {
        return empty_meta(broadcast2(a, b), dtype, a.device());
    }
    const auto out_shape = broadcast2(a, b);
    const size_t nd = out_shape.size();
    if (nd == 4 &&
        ((a.dim() == 4 && a.is_contiguous(MemoryFormat::ChannelsLast)) ||
         (b.dim() == 4 && b.is_contiguous(MemoryFormat::ChannelsLast)))) {
        return empty_meta_strided(out_shape, get_channels_last_strides(out_shape),
                                  dtype, a.device(), MemoryFormat::ChannelsLast);
    }
    if (nd == 5 &&
        ((a.dim() == 5 && a.is_contiguous(MemoryFormat::ChannelsLast3d)) ||
         (b.dim() == 5 && b.is_contiguous(MemoryFormat::ChannelsLast3d)))) {
        return empty_meta_strided(out_shape, get_channels_last_strides(out_shape),
                                  dtype, a.device(), MemoryFormat::ChannelsLast3d);
    }
    if (static_cast<size_t>(a.dim()) == nd && !is_row_major_contiguous(a)) {
        return empty_meta_strided(out_shape, dense_strides_like(out_shape, a),
                                  dtype, a.device());
    }
    if (static_cast<size_t>(b.dim()) == nd && !is_row_major_contiguous(b)) {
        return empty_meta_strided(out_shape, dense_strides_like(out_shape, b),
                                  dtype, a.device());
    }
    return empty_meta(out_shape, dtype, a.device());
}

inline Tensor empty_meta_with_format(const std::vector<int64_t>& shape,
                                     DType dtype, const Device& device,
                                     std::optional<int64_t> memory_format,
                                     const Tensor* preserve_ref = nullptr) {
    if (!memory_format.has_value()) {
        if (preserve_ref != nullptr) {
            return empty_meta_like_layout(*preserve_ref, dtype, device);
        }
        return empty_meta(shape, dtype, device);
    }
    const auto fmt = static_cast<MemoryFormat>(*memory_format);
    switch (fmt) {
        case MemoryFormat::ChannelsLast:
            if (shape.size() == 4) {
                return empty_meta_strided(shape, get_channels_last_strides(shape),
                                          dtype, device, MemoryFormat::ChannelsLast);
            }
            return empty_meta(shape, dtype, device);
        case MemoryFormat::ChannelsLast3d:
            if (shape.size() == 5) {
                return empty_meta_strided(shape, get_channels_last_strides(shape),
                                          dtype, device, MemoryFormat::ChannelsLast3d);
            }
            return empty_meta(shape, dtype, device);
        case MemoryFormat::Preserve:
            if (preserve_ref != nullptr) {
                return empty_meta_like_layout(*preserve_ref, dtype, device);
            }
            return empty_meta(shape, dtype, device);
        case MemoryFormat::Contiguous:
        default:
            return empty_meta(shape, dtype, device);
    }
}

inline void check_all_meta(const Tensor& a, const Tensor& b) {
    if (!a.device().is_meta() || !b.device().is_meta()) {
        TP_THROW(DeviceMismatchError,
                 "expected both operands on the meta device but got ",
                 a.device().toString(), " and ", b.device().toString());
    }
}

// An in-place operand must fit the target: right-aligned, every source
// dimension is either 1 or matches the destination.
inline void check_inplace_fits(const Tensor& self, const Tensor& other) {
    const int64_t nd = self.dim();
    const int64_t od = other.dim();
    for (int64_t i = 1; i <= od; ++i) {
        const int64_t src = other.size(od - i);
        const int64_t dst = i <= nd ? self.size(nd - i) : 1;
        if (src != 1 && src != dst) {
            TP_THROW(RuntimeError, "the shape of the operand (",
                     other.size(od - i), " at position ", od - i,
                     ") cannot be applied in place to a destination of size ",
                     dst);
        }
    }
}

// Whether an element type takes part in the elementwise kernels' dispatch:
// every integral, boolean and non-fp8 floating type.
inline bool is_scalar_dtype(DType dtype) {
    return dtype == DType::Bool || isIntegralType(dtype) ||
           (isFloatingType(dtype) && !isFloat8Type(dtype));
}

inline int64_t wrap_dim(int64_t dim, int64_t ndim) {
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) {
        TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
                 -ndim, ", ", ndim - 1, "], but got ", dim, ")");
    }
    return dim;
}

inline Device resolve_device(const std::optional<Device>& device) {
    return device.has_value() ? *device : globalContext().defaultDevice();
}

inline DType resolve_factory_dtype(const std::optional<DType>& dtype) {
    return (dtype.has_value() && *dtype != DType::Undefined)
               ? *dtype
               : globalContext().defaultDType();
}

inline DType resolve_like_dtype(DType dtype, const Tensor& self) {
    return dtype == DType::Undefined ? self.dtype() : dtype;
}

inline Device resolve_like_device(const std::optional<Device>& device,
                                  const Tensor& self) {
    return device.has_value() ? *device : self.device();
}

// A float-only pointwise op answers an integral or boolean operand in single
// precision, because the operation has no integral form to answer in; a
// floating or complex operand keeps its own type.
inline DType unary_float_dtype(DType dtype) {
    if (isIntegralType(dtype, /*includeBool=*/true)) {
        return DType::Float32;
    }
    return dtype;
}

// The float-math sweeps compute at floating precision and have no complex
// form anywhere: a floating operand keeps its width, every other operand --
// integers, booleans, complex planes -- is answered in single precision.
inline DType float_math_dtype(DType dtype) {
    return isFloatingType(dtype) ? dtype : DType::Float32;
}

// The real-number sweeps (logarithms, exponentials, roots, trigonometry)
// keep a complex lane of their own: a whole-number or boolean operand answers
// in single precision, an 8-bit float operand has no form to run in, and a
// floating or complex operand keeps its width.
inline DType real_math_dtype(DType dtype) {
    if (isFloat8Type(dtype)) {
        TP_THROW(TypeError, "Unsupported dtype (expected float)");
    }
    return isIntegralType(dtype, /*includeBool=*/true) ? DType::Float32 : dtype;
}

// Result dtype for add/sub-style arithmetic: promote the operands, and a
// floating alpha lifts an integer pair to at least float.
inline DType add_like_dtype(DType self_dtype, DType other_dtype,
                            const Scalar& alpha) {
    DType result = promoteTypes(self_dtype, other_dtype);
    if (alpha.isFloatingPoint() && !isFloatingType(result)) {
        result = promoteTypes(result, DType::Float32);
    }
    return result;
}

inline DType add_like_scalar_dtype(DType self_dtype, const Scalar& other,
                                   const Scalar& alpha) {
    return add_like_dtype(self_dtype, result_type(other, self_dtype), alpha);
}

// True division always falls back to float when the promoted pair is integral.
inline DType div_like_dtype(DType self_dtype, DType other_dtype) {
    DType result = promoteTypes(self_dtype, other_dtype);
    if (isIntegralType(result, /*include_bool=*/true)) {
        result = DType::Float32;
    }
    return result;
}

inline DType div_like_scalar_dtype(DType self_dtype, const Scalar& other) {
    return div_like_dtype(self_dtype, result_type(other, self_dtype));
}

// The extents kept by a reduction over `dims` with keepdim, shared by sum,
// mean, var, norm and the index-reduction family.  An empty list reduces
// every dimension (the one virtual dimension of a rank-0 operand).
inline std::vector<int64_t> reduce_out_shape(const Tensor& self,
                                             const std::vector<int64_t>& dims,
                                             bool keepdim) {
    const int64_t nd = self.dim();
    std::vector<bool> reduced(static_cast<size_t>(nd), false);
    if (dims.empty()) {
        if (nd == 0) {
            reduced.push_back(true);
        } else {
            for (int64_t i = 0; i < nd; ++i) {
                reduced[static_cast<size_t>(i)] = true;
            }
        }
    }
    for (int64_t d : dims) {
        int64_t dim = d;
        if (nd == 0) {
            if (dim != 0 && dim != -1) {
                TP_THROW(IndexError, "reduction dimension ", dim,
                         " out of range for a rank-", nd, " tensor");
            }
            reduced.push_back(true);
            continue;
        }
        if (dim < 0) dim += nd;
        if (dim < 0 || dim >= nd) {
            TP_THROW(IndexError, "reduction dimension ", dim,
                     " out of range for a rank-", nd, " tensor");
        }
        reduced[static_cast<size_t>(dim)] = true;
    }
    std::vector<int64_t> out;
    out.reserve(reduced.size());
    for (size_t i = 0; i < reduced.size(); ++i) {
        if (!reduced[i]) {
            out.push_back(nd == 0 ? 0 : self.size(static_cast<int64_t>(i)));
        } else if (keepdim) {
            out.push_back(1);
        }
    }
    return out;
}

} // namespace meta
} // namespace tensorplay