// Shape-only kernels for the assorted value-free ops on the meta device:
// alpha dropout, the histogram contract, the floating decomposition frexp,
// the segment-reduce and grid-sampler backwards, the sparse COO factories
// and the list-valued foreach copy/mm pairs.
//
// Alpha dropout samples a keep mask and rescales the input; only the
// geometries of the (output, mask) pair are observable.  The histogram bin
// count is the answer's whole extent, so the bin validations are scalar
// checks that run unchanged; deriving the span from the stored extrema when
// min equals max reads element data, so that path answers the shape and
// leaves the span validation to a materializing backend.

#include "MetaCommon.h"

#include "DType.h"
#include "Exception.h"
#include "Scalar.h"
#include "TypePromotion.h"
#include "TypeProperties.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace meta {

namespace {

std::tuple<Tensor, Tensor> native_alpha_dropout_kernel(const Tensor& input,
                                                       double p) {
    if (p < 0 || p >= 1) {
        TP_THROW(ValueError, "alpha_dropout: p must be in [0, 1)");
    }
    // The keep mask is sampled in single precision regardless of the input;
    // the affine rescale lands on the promoted type.
    return {empty_meta(shape_of(input),
                       promoteTypes(input.dtype(), DType::Float32), input.device()),
            empty_meta(shape_of(input), DType::Float32, input.device())};
}

Tensor histc_kernel(const Tensor& self, int64_t bins, const Scalar& min,
                    const Scalar& max) {
    if (bins <= 0) {
        TP_THROW(RuntimeError, "histc(): bins must be positive");
    }
    if (!isFloatingType(self.dtype())) {
        TP_THROW(NotImplementedError, "histc(): expected a floating-point tensor, got ",
                 toString(self.dtype()));
    }
    const double lo = min.toDouble();
    const double hi = max.toDouble();
    if (lo == hi) {
        // An equal range derives the span from the stored extrema, which a
        // metadata-only device cannot read; answer the shape and leave the
        // span validation to a materializing backend.
        return empty_meta({bins}, self.dtype(), self.device());
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        TP_THROW(RuntimeError, "histc: range of [", lo, ", ", hi, "] is not finite");
    }
    if (!(lo < hi)) {
        TP_THROW(RuntimeError, "histc: max must be larger than min");
    }
    return empty_meta({bins}, self.dtype(), self.device());
}

std::tuple<Tensor, Tensor> frexp_kernel(const Tensor& self) {
    if (!isFloatingType(self.dtype())) {
        TP_THROW(RuntimeError, "frexp(): only supports floating-point dtypes");
    }
    // The mantissa in [0.5, 1) (or exactly 0) carries the input dtype and the
    // exponent plane is 32-bit.
    return {empty_meta(shape_of(self), self.dtype(), self.device()),
            empty_meta(shape_of(self), DType::Int32, self.device())};
}

// ---------------------------------------------------------------------------
// Segment reduce backward.
//
// The gradient spreads back over the reduced segments: the answer repeats
// the data geometry and carries the gradient's dtype.  The reductions are
// named by a string, so the name gate runs unchanged; the per-segment
// arithmetic reads element data and stays with a materializing backend.
// ---------------------------------------------------------------------------

int64_t seg_reduce_wrap_axis(int64_t axis, int64_t ndim) {
    const int64_t dim_min = -ndim;
    const int64_t dim_max = ndim - 1;
    TP_CHECK(axis >= dim_min && axis <= dim_max,
             "Dimension out of range (expected to be in range of [", dim_min,
             ", ", dim_max, "], but got ", axis, ")");
    return axis < 0 ? axis + ndim : axis;
}

Tensor segment_reduce_backward_kernel(const Tensor& grad,
                                      const Tensor& /*output*/,
                                      const Tensor& data,
                                      const std::string& reduce,
                                      const std::optional<Tensor>& lengths,
                                      const std::optional<Tensor>& offsets,
                                      int64_t axis,
                                      const std::optional<Scalar>& /*initial*/) {
    seg_reduce_wrap_axis(axis, data.dim());
    const bool lengths_has_value = lengths.has_value() && lengths->defined();
    const bool offsets_has_value = offsets.has_value() && offsets->defined();
    TP_CHECK(lengths_has_value || offsets_has_value,
             "segment_reduce(): Either lengths or offsets must be defined.");
    if (reduce != "sum" && reduce != "prod" && reduce != "mean" &&
        reduce != "max" && reduce != "min" && reduce != "amax" &&
        reduce != "amin") {
        TP_THROW(RuntimeError,
                 "reduce argument must be either sum, prod, mean, amax or amin, got ",
                 reduce);
    }
    return empty_meta(shape_of(data), grad.dtype(), grad.device());
}

// ---------------------------------------------------------------------------
// Grid sampler 3D backward.
//
// Both gradients are always produced: the input gradient repeats the input
// geometry, the grid gradient appends the three coordinate components to the
// grid's sampling extents.  The requested-slot mask only decides whether the
// computing backend writes zeros or leaves the buffer uninitialized, which a
// meta tensor cannot observe.
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> grid_sampler_3d_backward_kernel(
        const Tensor& grad_output, const Tensor& input, const Tensor& grid,
        int64_t interpolation_mode, int64_t /*padding_mode*/,
        bool /*align_corners*/, const std::vector<bool>& /*output_mask*/) {
    if (input.dim() != 5 || grid.dim() != 5) {
        TP_THROW(RuntimeError,
                 "grid_sampler_3d_backward: expected 5D input and grid");
    }
    constexpr int64_t kInterpBicubic = 2;
    if (interpolation_mode == kInterpBicubic) {
        TP_THROW(RuntimeError,
                 "grid_sampler_3d_backward: bicubic only supports 4D input");
    }
    switch (input.dtype()) {
        case DType::Float32:
        case DType::Float64:
        case DType::Float16:
        case DType::BFloat16:
            break;
        default:
            TP_THROW(TypeError, "grid_sampler_3d_backward: unsupported dtype");
    }
    const std::vector<int64_t> grid_shape = shape_of(grid);
    return {empty_meta(shape_of(input), input.dtype(), input.device()),
            empty_meta({grid_shape[0], grid_shape[1], grid_shape[2],
                        grid_shape[3], 3},
                       grid.dtype(), grid.device())};
}

// ---------------------------------------------------------------------------
// Sparse COO.
//
// Construction validates the index plane and the values' dense extents
// against the requested size, all of which is geometry; a meta tensor reuses
// the same shared constructor.  Inferring the size from the stored index
// maxima reads element data, so the meta device requires the size outright.
// ---------------------------------------------------------------------------

Tensor sparse_coo_tensor_kernel(const Tensor& indices, const Tensor& values,
                                const std::optional<std::vector<int64_t>>& size,
                                bool is_coalesced) {
    if (!size.has_value()) {
        TP_THROW(NotImplementedError,
                 "sparse_coo_tensor: an explicit size is required on the meta device");
    }
    return Tensor::make_sparse_coo_tensor(indices, values, *size, is_coalesced);
}

Tensor sparse_sum_kernel(const Tensor& input) {
    TP_CHECK(input.is_sparse() && !input.is_sparse_compressed(),
             "_sparse_sum(): expected a sparse COO tensor");
    // The reduction collapses every extent into a scalar in the values'
    // dtype; coalescing itself reads element data.
    return empty_meta({}, input.dtype(), input.device());
}

Tensor sparse_addmm_kernel(const Tensor& self, const Tensor& mat1,
                           const Tensor& mat2, const Scalar& /*beta*/,
                           const Scalar& /*alpha*/) {
    if (!mat1.is_sparse()) {
        TP_THROW(RuntimeError,
                 "_sparse_addmm(): expected 'mat1' to be a sparse tensor");
    }
    if (mat1.dim() != 2) {
        TP_THROW(RuntimeError, "_sparse_addmm(): matrices expected, got ",
                 mat1.dim(), "-D tensor");
    }
    const bool blocked_input = mat1.is_sparse_bsr() || mat1.is_sparse_bsc();
    if (mat1.sparse_dim() != 2 ||
        (mat1._values().dim() != 1 && !blocked_input)) {
        TP_THROW(RuntimeError,
                 "_sparse_addmm(): hybrid sparse tensors are not supported");
    }
    if (mat2.dim() != 2) {
        TP_THROW(RuntimeError, "_sparse_addmm(): matrices expected, got ",
                 mat2.dim(), "-D tensor");
    }
    if (mat1.device() != mat2.device() || mat1.device() != self.device()) {
        TP_THROW(DeviceMismatchError,
                 "_sparse_addmm(): all operands must be on the same device");
    }
    if (mat2.dtype() != mat1.dtype() || self.dtype() != mat1.dtype()) {
        TP_THROW(TypeError, "_sparse_addmm(): all operands must share one dtype");
    }
    const int64_t rows = mat1.size(0);
    const int64_t inner = mat1.size(1);
    const int64_t cols = mat2.size(1);
    if (mat2.size(0) != inner) {
        TP_THROW(RuntimeError,
                 "_sparse_addmm(): mat1 and mat2 shapes cannot be multiplied (",
                 rows, "x", inner, " and ", mat2.size(0), "x", cols, ")");
    }
    return empty_meta({rows, cols}, mat1.dtype(), mat1.device());
}

// ---------------------------------------------------------------------------
// Foreach copy and mm.
//
// Both walk the operand lists pairwise and answer one result per pair: the
// copy is a clone of the source (so the result carries the source's shape,
// dtype and device), and mm is the plain matrix product of the pair.  The
// per-pair kernels are dispatched, so their own shape gates apply unchanged.
// ---------------------------------------------------------------------------

std::vector<Tensor> foreach_copy_kernel(const std::vector<Tensor>& self,
                                        const std::vector<Tensor>& src,
                                        bool /*non_blocking*/) {
    if (self.size() != src.size()) {
        TP_THROW(ValueError,
                 "foreach tensor list arguments must have the same length");
    }
    std::vector<Tensor> out;
    out.reserve(src.size());
    for (const Tensor& source : src) {
        out.push_back(source.clone());
    }
    return out;
}

std::vector<Tensor> foreach_mm_kernel(const std::vector<Tensor>& self,
                                      const std::vector<Tensor>& mat2) {
    if (self.size() != mat2.size()) {
        TP_THROW(ValueError,
                 "foreach tensor list arguments must have the same length");
    }
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        out.push_back(self[i].mm(mat2[i]));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Vision: grid_sampler_2d / 3d / 2d_backward, im2col / col2im (+ backward).
// ---------------------------------------------------------------------------

Tensor grid_sampler_2d_kernel(const Tensor& input, const Tensor& grid,
                              int64_t /*interpolation_mode*/,
                              int64_t /*padding_mode*/, bool /*align_corners*/) {
    if (input.dim() != 4 || grid.dim() != 4) {
        TP_THROW(RuntimeError, "grid_sampler_2d: expected 4D input and grid");
    }
    const std::vector<int64_t> out_shape{
        input.size(0), input.size(1), grid.size(1), grid.size(2)};
    if (input.is_contiguous(MemoryFormat::ChannelsLast)) {
        return empty_meta_channels_last(out_shape, input.dtype(), input.device());
    }
    return empty_meta(out_shape, input.dtype(), input.device());
}

std::tuple<Tensor, Tensor> grid_sampler_2d_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& grid,
    int64_t /*interpolation_mode*/, int64_t /*padding_mode*/,
    bool /*align_corners*/, const std::vector<bool>& output_mask) {
    if (input.dim() != 4 || grid.dim() != 4) {
        TP_THROW(RuntimeError,
                 "grid_sampler_2d_backward: expected 4D input and grid");
    }
    const bool want_in = output_mask.empty() || output_mask[0];
    const bool want_grid = output_mask.size() < 2 || output_mask[1];
    Tensor gi = want_in ? empty_meta_like_layout(input, grad_output.dtype()) : Tensor();
    Tensor gg = want_grid ? empty_meta(shape_of(grid), grid.dtype(), grid.device()) : Tensor();
    return {gi, gg};
}

Tensor grid_sampler_3d_kernel(const Tensor& input, const Tensor& grid,
                              int64_t interpolation_mode,
                              int64_t /*padding_mode*/, bool /*align_corners*/) {
    if (input.dim() != 5 || grid.dim() != 5) {
        TP_THROW(RuntimeError, "grid_sampler_3d: expected 5D input and grid");
    }
    if (interpolation_mode == 2) {
        TP_THROW(RuntimeError, "grid_sampler_3d: bicubic only supports 4D input");
    }
    const std::vector<int64_t> out_shape{
        input.size(0), input.size(1), grid.size(1), grid.size(2), grid.size(3)};
    if (input.is_contiguous(MemoryFormat::ChannelsLast3d)) {
        return empty_meta_channels_last(out_shape, input.dtype(), input.device());
    }
    return empty_meta(out_shape, input.dtype(), input.device());
}

std::pair<int64_t, int64_t> pair2(const std::vector<int64_t>& v,
                                  int64_t def_val) {
    if (v.empty()) return {def_val, def_val};
    if (v.size() == 1) return {v[0], v[0]};
    return {v[0], v[1]};
}

Tensor im2col_kernel(const Tensor& self, const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& dilation,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& stride) {
    const bool batched = self.dim() == 4;
    if (!batched && self.dim() != 3) {
        TP_THROW(RuntimeError, "im2col: expected 3D or 4D input tensor");
    }
    const int64_t C = batched ? self.size(1) : self.size(0);
    const int64_t H = batched ? self.size(2) : self.size(1);
    const int64_t W = batched ? self.size(3) : self.size(2);
    const auto [kH, kW] = pair2(kernel_size, 1);
    const auto [dH, dW] = pair2(dilation, 1);
    const auto [pH, pW] = pair2(padding, 0);
    const auto [sH, sW] = pair2(stride, 1);
    const int64_t H_out = (H + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
    const int64_t W_out = (W + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
    if (H_out <= 0 || W_out <= 0) {
        TP_THROW(RuntimeError, "im2col: calculated output size is too small");
    }
    const int64_t L = H_out * W_out;
    if (batched) {
        return empty_meta({self.size(0), C * kH * kW, L}, self.dtype(),
                          self.device());
    }
    return empty_meta({C * kH * kW, L}, self.dtype(), self.device());
}

Tensor im2col_backward_kernel(const Tensor& grad_output,
                              const std::vector<int64_t>& input_size,
                              const std::vector<int64_t>& kernel_size,
                              const std::vector<int64_t>& /*dilation*/,
                              const std::vector<int64_t>& /*padding*/,
                              const std::vector<int64_t>& /*stride*/) {
    const auto [kH, kW] = pair2(kernel_size, 1);
    const bool batched = grad_output.dim() == 3;
    const int64_t C = (batched ? grad_output.size(1) : grad_output.size(0)) /
                      (kH * kW);
    if (batched) {
        return empty_meta({grad_output.size(0), C, input_size[0], input_size[1]},
                          grad_output.dtype(), grad_output.device());
    }
    return empty_meta({C, input_size[0], input_size[1]}, grad_output.dtype(),
                      grad_output.device());
}

Tensor col2im_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                     const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& /*dilation*/,
                     const std::vector<int64_t>& /*padding*/,
                     const std::vector<int64_t>& /*stride*/) {
    const bool batched = self.dim() == 3;
    if (!batched && self.dim() != 2) {
        TP_THROW(RuntimeError, "col2im: expected 2D or 3D input tensor");
    }
    const auto [kH, kW] = pair2(kernel_size, 1);
    const int64_t Ck = batched ? self.size(1) : self.size(0);
    const int64_t C = Ck / (kH * kW);
    if (batched) {
        return empty_meta({self.size(0), C, output_size[0], output_size[1]},
                          self.dtype(), self.device());
    }
    return empty_meta({C, output_size[0], output_size[1]}, self.dtype(),
                      self.device());
}

Tensor col2im_backward_kernel(const Tensor& grad_output,
                              const std::vector<int64_t>& input_size,
                              const std::vector<int64_t>& /*output_size*/,
                              const std::vector<int64_t>& /*kernel_size*/,
                              const std::vector<int64_t>& /*dilation*/,
                              const std::vector<int64_t>& /*padding*/,
                              const std::vector<int64_t>& /*stride*/) {
    return empty_meta(input_size, grad_output.dtype(), grad_output.device());
}

// ---------------------------------------------------------------------------
// FFT family (1D, 2D, low-level c2c/r2c/c2r + all backwards).
// ---------------------------------------------------------------------------

DType fft_complex_dtype(DType dt) {
    if (dt == DType::ComplexDouble || dt == DType::Float64) {
        return DType::ComplexDouble;
    }
    if (dt == DType::ComplexHalf) return DType::ComplexHalf;
    return DType::ComplexFloat;
}

DType fft_real_dtype(DType dt) {
    if (dt == DType::ComplexDouble || dt == DType::Float64) return DType::Float64;
    if (dt == DType::ComplexHalf || dt == DType::Float16) return DType::Float16;
    return DType::Float32;
}

Tensor fft_c2c_1d_meta(const Tensor& self, int64_t n, int64_t dim,
                       const std::string& /*norm*/) {
    const int64_t d = wrap_dim(dim, self.dim());
    std::vector<int64_t> out = shape_of(self);
    if (n > 0) out[static_cast<size_t>(d)] = n;
    return empty_meta(out, fft_complex_dtype(self.dtype()), self.device());
}

Tensor fft_rfft_meta(const Tensor& self, int64_t n, int64_t dim,
                     const std::string& /*norm*/) {
    const int64_t d = wrap_dim(dim, self.dim());
    std::vector<int64_t> out = shape_of(self);
    const int64_t m = n > 0 ? n : out[static_cast<size_t>(d)];
    out[static_cast<size_t>(d)] = m / 2 + 1;
    return empty_meta(out, fft_complex_dtype(self.dtype()), self.device());
}

Tensor fft_irfft_meta(const Tensor& self, int64_t n, int64_t dim,
                      const std::string& /*norm*/) {
    const int64_t d = wrap_dim(dim, self.dim());
    std::vector<int64_t> out = shape_of(self);
    out[static_cast<size_t>(d)] =
        n > 0 ? n : 2 * (out[static_cast<size_t>(d)] - 1);
    return empty_meta(out, fft_real_dtype(self.dtype()), self.device());
}

Tensor fft_2d_meta(const Tensor& self,
                   const std::optional<std::vector<int64_t>>& s,
                   const std::vector<int64_t>& dim, const std::string& /*norm*/,
                   bool is_rfft, bool is_irfft) {
    std::vector<int64_t> out = shape_of(self);
    std::vector<int64_t> dims = dim;
    if (dims.empty()) dims = {-2, -1};
    for (size_t i = 0; i < dims.size(); ++i) {
        const int64_t d = wrap_dim(dims[i], self.dim());
        const bool last = (i + 1 == dims.size());
        const int64_t req = (s.has_value() && i < s->size() && (*s)[i] > 0)
                                ? (*s)[i]
                                : -1;
        if (last && is_rfft) {
            const int64_t m = req > 0 ? req : out[static_cast<size_t>(d)];
            out[static_cast<size_t>(d)] = m / 2 + 1;
        } else if (last && is_irfft) {
            out[static_cast<size_t>(d)] =
                req > 0 ? req : 2 * (out[static_cast<size_t>(d)] - 1);
        } else if (req > 0) {
            out[static_cast<size_t>(d)] = req;
        }
    }
    const DType out_dt =
        is_irfft ? fft_real_dtype(self.dtype()) : fft_complex_dtype(self.dtype());
    return empty_meta(out, out_dt, self.device());
}

Tensor fft_fft2_meta(const Tensor& self,
                     const std::optional<std::vector<int64_t>>& s,
                     const std::vector<int64_t>& dim, const std::string& norm) {
    return fft_2d_meta(self, s, dim, norm, false, false);
}

Tensor fft_rfft2_meta(const Tensor& self,
                      const std::optional<std::vector<int64_t>>& s,
                      const std::vector<int64_t>& dim,
                      const std::string& norm) {
    return fft_2d_meta(self, s, dim, norm, true, false);
}

Tensor fft_irfft2_meta(const Tensor& self,
                       const std::optional<std::vector<int64_t>>& s,
                       const std::vector<int64_t>& dim,
                       const std::string& norm) {
    return fft_2d_meta(self, s, dim, norm, false, true);
}

Tensor _fft_c2c_meta(const Tensor& self, const std::vector<int64_t>& dim,
                     int64_t /*normalization*/, bool /*forward*/) {
    for (int64_t d : dim) wrap_dim(d, self.dim());
    return empty_meta(shape_of(self), fft_complex_dtype(self.dtype()),
                      self.device());
}

Tensor _fft_r2c_meta(const Tensor& self, const std::vector<int64_t>& dim,
                     int64_t /*normalization*/, bool onesided) {
    std::vector<int64_t> out = shape_of(self);
    for (int64_t d : dim) wrap_dim(d, self.dim());
    if (onesided && !dim.empty()) {
        const int64_t last = wrap_dim(dim.back(), self.dim());
        out[static_cast<size_t>(last)] = out[static_cast<size_t>(last)] / 2 + 1;
    }
    return empty_meta(out, fft_complex_dtype(self.dtype()), self.device());
}

Tensor _fft_c2r_meta(const Tensor& self, const std::vector<int64_t>& dim,
                     int64_t /*normalization*/, int64_t last_dim_size) {
    std::vector<int64_t> out = shape_of(self);
    for (int64_t d : dim) wrap_dim(d, self.dim());
    if (!dim.empty()) {
        const int64_t last = wrap_dim(dim.back(), self.dim());
        out[static_cast<size_t>(last)] = last_dim_size;
    }
    return empty_meta(out, fft_real_dtype(self.dtype()), self.device());
}

Tensor fft_1d_bwd_meta(const Tensor& /*grad*/, const Tensor& self,
                       int64_t /*dim*/, const std::string& /*norm*/) {
    return empty_meta(shape_of(self), self.dtype(), self.device());
}

Tensor fft_rfft_bwd_meta(const Tensor& /*grad*/, const Tensor& self,
                         int64_t /*dim*/, const std::string& /*norm*/,
                         int64_t /*n*/) {
    return empty_meta(shape_of(self), self.dtype(), self.device());
}

Tensor fft_2d_bwd_meta(const Tensor& /*grad*/, const Tensor& self,
                       const std::optional<std::vector<int64_t>>& /*s*/,
                       const std::vector<int64_t>& /*dim*/,
                       const std::string& /*norm*/) {
    return empty_meta(shape_of(self), self.dtype(), self.device());
}

// ---------------------------------------------------------------------------
// Dropout, shape/reduction backward & misc high-frequency ops.
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> native_feature_dropout_meta(const Tensor& input,
                                                       double /*p*/) {
    return {empty_meta_like_layout(input, input.dtype()),
            empty_meta(shape_of(input), DType::Bool, input.device())};
}

Tensor feature_dropout_backward_meta(const Tensor& grad, const Tensor& /*mask*/,
                                     double /*p*/) {
    return empty_meta_like_layout(grad, grad.dtype());
}

Tensor select_backward_meta(const Tensor& grad_output, const Tensor& self,
                            int64_t /*dim*/, int64_t /*index*/) {
    return empty_meta(shape_of(self), grad_output.dtype(), self.device());
}

Tensor squeeze_backward_meta(const Tensor& grad_output, const Tensor& self) {
    return empty_meta(shape_of(self), grad_output.dtype(), self.device());
}

Tensor sum_or_mean_dim_backward_meta(const Tensor& grad_output,
                                     const Tensor& self,
                                     const std::vector<int64_t>& /*dims*/,
                                     bool /*keepdim*/) {
    return empty_meta(shape_of(self), grad_output.dtype(), self.device());
}

Tensor quantile_meta(const Tensor& self, const Tensor& q,
                     std::optional<int64_t> dim, bool keepdim,
                     const std::string& /*interpolation*/) {
    std::vector<int64_t> base =
        dim.has_value() ? reduce_out_shape(self, {*dim}, keepdim)
                        : std::vector<int64_t>{};
    if (q.dim() == 1) {
        base.insert(base.begin(), q.size(0));
    }
    return empty_meta(base, self.dtype(), self.device());
}

Tensor msort_meta(const Tensor& self) {
    return empty_meta(shape_of(self), self.dtype(), self.device());
}

Tensor special_softmax_meta(const Tensor& self, int64_t dim,
                            std::optional<DType> dtype) {
    wrap_dim(dim, self.dim());
    return empty_meta_like_layout(self, dtype.value_or(self.dtype()));
}

DType linalg_norm_dtype(const Tensor& self, std::optional<DType> dtype) {
    if (dtype.has_value() && *dtype != DType::Undefined) return *dtype;
    return isComplexType(self.dtype()) ? toRealValueType(self.dtype())
                                       : self.dtype();
}

Tensor linalg_vector_norm_meta(const Tensor& self, const Scalar& /*ord*/,
                               const std::optional<std::vector<int64_t>>& dims,
                               bool keepdim, std::optional<DType> dtype) {
    const std::vector<int64_t> d = dims.value_or(std::vector<int64_t>{});
    return empty_meta(reduce_out_shape(self, d, keepdim),
                      linalg_norm_dtype(self, dtype), self.device());
}

Tensor linalg_matrix_norm_meta(const Tensor& self, const Scalar& /*ord*/,
                               const std::vector<int64_t>& dims, bool keepdim,
                               std::optional<DType> dtype) {
    return empty_meta(reduce_out_shape(self, dims, keepdim),
                      linalg_norm_dtype(self, dtype), self.device());
}

Tensor linalg_norm_meta(const Tensor& self, const std::optional<Scalar>& /*ord*/,
                        const std::optional<std::vector<int64_t>>& dims,
                        bool keepdim, std::optional<DType> dtype) {
    const std::vector<int64_t> d = dims.value_or(std::vector<int64_t>{});
    return empty_meta(reduce_out_shape(self, d, keepdim),
                      linalg_norm_dtype(self, dtype), self.device());
}

// ---------------------------------------------------------------------------
// Vision: roi_align (+ backward).
// ---------------------------------------------------------------------------

Tensor roi_align_meta(const Tensor& input, const Tensor& rois,
                      double /*spatial_scale*/, int64_t pooled_height,
                      int64_t pooled_width, int64_t /*sampling_ratio*/,
                      bool /*aligned*/) {
    check_all_meta(input, rois);
    if (input.dim() != 4) {
        TP_THROW(RuntimeError, "roi_align: expected 4-D input");
    }
    if (rois.dim() != 2 || rois.size(1) != 5) {
        TP_THROW(RuntimeError, "roi_align: rois must be of shape (R, 5)");
    }
    if (input.dtype() != rois.dtype()) {
        TP_THROW(RuntimeError,
                 "roi_align: input and rois must have the same dtype");
    }
    return empty_meta({rois.size(0), input.size(1), pooled_height, pooled_width},
                      input.dtype(), input.device());
}

Tensor roi_align_backward_meta(const Tensor& grad_output, const Tensor& rois,
                               double /*spatial_scale*/,
                               int64_t /*pooled_height*/,
                               int64_t /*pooled_width*/,
                               int64_t /*sampling_ratio*/, bool /*aligned*/,
                               const std::vector<int64_t>& input_size) {
    check_all_meta(grad_output, rois);
    if (input_size.size() != 4) {
        TP_THROW(RuntimeError,
                 "roi_align_backward: input_size must have 4 entries");
    }
    if (rois.dim() != 2 || rois.size(1) != 5) {
        TP_THROW(RuntimeError,
                 "roi_align_backward: rois must be of shape (R, 5)");
    }
    return empty_meta(input_size, grad_output.dtype(), grad_output.device());
}

// ---------------------------------------------------------------------------
// Short-time Fourier transform (stft, istft, stft_backward).
// ---------------------------------------------------------------------------

Tensor stft_meta(const Tensor& self, int64_t n_fft,
                 std::optional<int64_t> hop_length,
                 std::optional<int64_t> win_length,
                 const std::optional<Tensor>& window, bool center,
                 const std::string& pad_mode, bool /*normalized*/,
                 bool onesided, bool return_complex) {
    TP_CHECK(!isComplexType(self.dtype()),
             "stft: complex input not supported; use a real waveform");
    TP_CHECK(self.dtype() == DType::Float32 || self.dtype() == DType::Float64,
             "stft: expected a floating point input");
    TP_CHECK(self.dim() >= 1 && self.dim() <= 2,
             "stft: expected 1D or 2D input");
    TP_CHECK(pad_mode == "constant" || pad_mode == "reflect",
             "stft: unsupported pad_mode");
    const int64_t hop = hop_length.value_or(n_fft >> 2);
    const int64_t win = win_length.value_or(n_fft);
    TP_CHECK(hop > 0, "stft: expected hop_length > 0");
    TP_CHECK(win > 0 && win <= n_fft,
             "stft: expected 0 < win_length <= n_fft");
    if (window.has_value() && window->defined()) {
        TP_CHECK(window->dim() == 1 && window->size(0) == win,
                 "stft: expected a 1D window tensor of size equal to win_length");
    }
    const bool was_1d = self.dim() == 1;
    const int64_t sig_len = self.size(self.dim() - 1);
    const int64_t plen = sig_len + (center ? (n_fft / 2) * 2 : 0);
    TP_CHECK(n_fft > 0 && n_fft <= plen,
             "stft: expected 0 < n_fft <= signal length");
    const int64_t n_frames = 1 + (plen - n_fft) / hop;
    const int64_t n_freq = onesided ? (n_fft / 2 + 1) : n_fft;
    std::vector<int64_t> out_sizes =
        was_1d ? std::vector<int64_t>{n_freq, n_frames}
               : std::vector<int64_t>{self.size(0), n_freq, n_frames};
    if (return_complex) {
        const DType cdt = self.dtype() == DType::Float64 ? DType::ComplexDouble
                                                         : DType::ComplexFloat;
        return empty_meta(out_sizes, cdt, self.device());
    }
    out_sizes.push_back(2);
    return empty_meta(out_sizes, self.dtype(), self.device());
}

Tensor istft_meta(const Tensor& input, int64_t n_fft,
                  std::optional<int64_t> hop_length,
                  std::optional<int64_t> win_length,
                  const std::optional<Tensor>& window, bool center,
                  bool /*normalized*/, bool onesided,
                  std::optional<int64_t> length, bool return_complex) {
    TP_CHECK(isComplexType(input.dtype()),
             "istft requires a complex input matching stft(return_complex=True)");
    TP_CHECK(!return_complex, "istft: complex output path not supported");
    const int64_t hop = hop_length.value_or(n_fft >> 2);
    const int64_t win = win_length.value_or(n_fft);
    TP_CHECK(hop > 0 && hop <= win,
             "istft: expected 0 < hop_length <= win_length");
    TP_CHECK(win > 0 && win <= n_fft,
             "istft: expected 0 < win_length <= n_fft");
    if (window.has_value() && window->defined()) {
        TP_CHECK(window->dim() == 1 && window->size(0) == win,
                 "istft: Invalid window shape; window has to be 1D and of length win_length");
    }
    TP_CHECK(input.dim() == 2 || input.dim() == 3,
             "istft: expected a complex tensor with 2 or 3 dimensions");
    const bool was_2d = input.dim() == 2;
    const int64_t frames = input.size(-1);
    const int64_t fft_size = input.size(-2);
    if (onesided) {
        TP_CHECK(fft_size == n_fft / 2 + 1,
                 "istft: frequency dim must equal n_fft/2+1 when onesided");
    } else {
        TP_CHECK(fft_size == n_fft,
                 "istft: frequency dim must equal n_fft when onesided=False");
    }
    const int64_t expected_len = n_fft + hop * (frames - 1);
    const int64_t start = center ? n_fft / 2 : 0;
    int64_t end = length.has_value() ? (start + *length)
                                     : (center ? (expected_len - n_fft / 2)
                                               : expected_len);
    end = std::min(end, expected_len);
    TP_CHECK(end > start, "istft: requested output length is too small");
    const std::vector<int64_t> out_sizes =
        was_2d ? std::vector<int64_t>{end - start}
               : std::vector<int64_t>{input.size(0), end - start};
    return empty_meta(out_sizes, toRealValueType(input.dtype()),
                      input.device());
}

Tensor stft_backward_meta(const Tensor& /*grad_output*/, const Tensor& self,
                          int64_t /*n_fft*/,
                          std::optional<int64_t> /*hop_length*/,
                          std::optional<int64_t> /*win_length*/,
                          const std::optional<Tensor>& /*window*/,
                          bool /*center*/, const std::string& /*pad_mode*/,
                          bool /*normalized*/, bool /*onesided*/) {
    return empty_meta(shape_of(self), self.dtype(), self.device());
}

Tensor istft_backward_meta(const Tensor& /*grad_output*/, const Tensor& input,
                           int64_t /*n_fft*/,
                           std::optional<int64_t> /*hop_length*/,
                           std::optional<int64_t> /*win_length*/,
                           const std::optional<Tensor>& /*window*/,
                           bool /*center*/, bool /*normalized*/,
                           bool /*onesided*/, std::optional<int64_t> /*length*/,
                           bool /*return_complex*/) {
    return empty_meta(shape_of(input), input.dtype(), input.device());
}

// ---------------------------------------------------------------------------
// Foreach multi-tensor family & fused optimizer meta kernels.
// ---------------------------------------------------------------------------

void check_foreach_same_size(size_t a, size_t b, const char* op) {
    if (a != b) {
        TP_THROW(ValueError, op,
                 ": tensor list arguments must have the same length");
    }
}

std::vector<Tensor> foreach_unary_same_meta(const std::vector<Tensor>& self) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        out.push_back(empty_meta_like_layout(t, t.dtype()));
    }
    return out;
}

std::vector<Tensor> foreach_unary_float_meta(const std::vector<Tensor>& self) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        const DType dt = isIntegralType(t.dtype(), /*include_bool=*/true)
                             ? DType::Float32
                             : t.dtype();
        out.push_back(empty_meta_like_layout(t, dt));
    }
    return out;
}

std::vector<Tensor> foreach_abs_meta(const std::vector<Tensor>& self) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        const DType dt =
            isComplexType(t.dtype()) ? toRealValueType(t.dtype()) : t.dtype();
        out.push_back(empty_meta_like_layout(t, dt));
    }
    return out;
}

void foreach_unary_inplace_meta(std::vector<Tensor> /*self*/) {}

std::vector<Tensor> foreach_clone_meta(const std::vector<Tensor>& self,
                                       std::optional<int64_t> /*memory_format*/) {
    return foreach_unary_same_meta(self);
}

void foreach_copy_inplace_meta(std::vector<Tensor> self,
                               const std::vector<Tensor>& src,
                               bool /*non_blocking*/) {
    check_foreach_same_size(self.size(), src.size(), "_foreach_copy_");
}

std::vector<Tensor> foreach_binary_scalar_meta(const std::vector<Tensor>& self,
                                               const Scalar& scalar) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        out.push_back(empty_meta_like_layout(t, result_type(scalar, t.dtype())));
    }
    return out;
}

std::vector<Tensor> foreach_div_scalar_meta(const std::vector<Tensor>& self,
                                            const Scalar& scalar) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        DType dt = result_type(scalar, t.dtype());
        if (isIntegralType(dt, /*include_bool=*/true)) dt = DType::Float32;
        out.push_back(empty_meta_like_layout(t, dt));
    }
    return out;
}

void foreach_binary_scalar_inplace_meta(std::vector<Tensor> /*self*/,
                                        const Scalar& /*scalar*/) {}

std::vector<Tensor> foreach_binary_scalarlist_meta(
    const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {
    check_foreach_same_size(self.size(), scalars.size(), "_foreach");
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        out.push_back(empty_meta_like_layout(
            self[i], result_type(scalars[i], self[i].dtype())));
    }
    return out;
}

std::vector<Tensor> foreach_div_scalarlist_meta(
    const std::vector<Tensor>& self, const std::vector<Scalar>& scalars) {
    check_foreach_same_size(self.size(), scalars.size(), "_foreach_div");
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        DType dt = result_type(scalars[i], self[i].dtype());
        if (isIntegralType(dt, /*include_bool=*/true)) dt = DType::Float32;
        out.push_back(empty_meta_like_layout(self[i], dt));
    }
    return out;
}

void foreach_binary_scalarlist_inplace_meta(std::vector<Tensor> self,
                                            const std::vector<Scalar>& scalars) {
    check_foreach_same_size(self.size(), scalars.size(), "_foreach_");
}

std::vector<Tensor> foreach_addsub_list_meta(const std::vector<Tensor>& self,
                                             const std::vector<Tensor>& other,
                                             const Scalar& alpha) {
    check_foreach_same_size(self.size(), other.size(), "_foreach_add/sub");
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        out.push_back(empty_meta(
            broadcast2(self[i], other[i]),
            add_like_dtype(self[i].dtype(), other[i].dtype(), alpha),
            self[i].device()));
    }
    return out;
}

void foreach_addsub_list_inplace_meta(std::vector<Tensor> self,
                                      const std::vector<Tensor>& other,
                                      const Scalar& /*alpha*/) {
    check_foreach_same_size(self.size(), other.size(), "_foreach_add_/sub_");
}

std::vector<Tensor> foreach_addsub_tensor_meta(const std::vector<Tensor>& self,
                                               const Tensor& other,
                                               const Scalar& alpha) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        out.push_back(empty_meta_like_layout(
            t, add_like_dtype(t.dtype(), other.dtype(), alpha)));
    }
    return out;
}

void foreach_addsub_tensor_inplace_meta(std::vector<Tensor> /*self*/,
                                        const Tensor& /*other*/,
                                        const Scalar& /*alpha*/) {}

std::vector<Tensor> foreach_binary_list_meta(const std::vector<Tensor>& self,
                                             const std::vector<Tensor>& other) {
    check_foreach_same_size(self.size(), other.size(), "_foreach");
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        out.push_back(empty_meta(
            broadcast2(self[i], other[i]),
            promoteTypes(self[i].dtype(), other[i].dtype()),
            self[i].device()));
    }
    return out;
}

std::vector<Tensor> foreach_div_list_meta(const std::vector<Tensor>& self,
                                          const std::vector<Tensor>& other) {
    check_foreach_same_size(self.size(), other.size(), "_foreach_div");
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        DType dt = promoteTypes(self[i].dtype(), other[i].dtype());
        if (isIntegralType(dt, /*include_bool=*/true)) dt = DType::Float32;
        out.push_back(empty_meta(broadcast2(self[i], other[i]), dt,
                                 self[i].device()));
    }
    return out;
}

void foreach_binary_list_inplace_meta(std::vector<Tensor> self,
                                      const std::vector<Tensor>& other) {
    check_foreach_same_size(self.size(), other.size(), "_foreach_");
}

std::vector<Tensor> foreach_binary_tensor_meta(const std::vector<Tensor>& self,
                                               const Tensor& other) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        out.push_back(
            empty_meta_like_layout(t, promoteTypes(t.dtype(), other.dtype())));
    }
    return out;
}

std::vector<Tensor> foreach_div_tensor_meta(const std::vector<Tensor>& self,
                                            const Tensor& other) {
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        DType dt = promoteTypes(t.dtype(), other.dtype());
        if (isIntegralType(dt, /*include_bool=*/true)) dt = DType::Float32;
        out.push_back(empty_meta_like_layout(t, dt));
    }
    return out;
}

void foreach_binary_tensor_inplace_meta(std::vector<Tensor> /*self*/,
                                        const Tensor& /*other*/) {}

std::vector<Tensor> foreach_pow_scalar_and_tensor_meta(
    const Scalar& self, const std::vector<Tensor>& exponent) {
    std::vector<Tensor> out;
    out.reserve(exponent.size());
    for (const Tensor& t : exponent) {
        out.push_back(empty_meta_like_layout(t, result_type(self, t.dtype())));
    }
    return out;
}

std::vector<Tensor> foreach_lerp_scalar_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& tensors1,
    const Scalar& weight) {
    check_foreach_same_size(self.size(), tensors1.size(), "_foreach_lerp");
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        const DType dt =
            result_type(weight, promoteTypes(self[i].dtype(), tensors1[i].dtype()));
        out.push_back(empty_meta(broadcast2(self[i], tensors1[i]), dt,
                                 self[i].device()));
    }
    return out;
}

void foreach_lerp_scalar_inplace_meta(std::vector<Tensor> self,
                                      const std::vector<Tensor>& tensors1,
                                      const Scalar& /*weight*/) {
    check_foreach_same_size(self.size(), tensors1.size(), "_foreach_lerp_");
}

std::vector<Tensor> foreach_lerp_list_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& tensors1,
    const std::vector<Tensor>& weights) {
    check_foreach_same_size(self.size(), tensors1.size(), "_foreach_lerp");
    check_foreach_same_size(self.size(), weights.size(), "_foreach_lerp");
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        const DType dt = promoteTypes(
            promoteTypes(self[i].dtype(), tensors1[i].dtype()),
            weights[i].dtype());
        out.push_back(empty_meta(
            broadcast_shapes(shape_of(self[i]), shape_of(tensors1[i]),
                             shape_of(weights[i])),
            dt, self[i].device()));
    }
    return out;
}

void foreach_lerp_list_inplace_meta(std::vector<Tensor> self,
                                    const std::vector<Tensor>& tensors1,
                                    const std::vector<Tensor>& weights) {
    check_foreach_same_size(self.size(), tensors1.size(), "_foreach_lerp_");
    check_foreach_same_size(self.size(), weights.size(), "_foreach_lerp_");
}

std::vector<Tensor> foreach_pointwise_scalar_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Scalar& /*value*/, bool is_div) {
    check_foreach_same_size(self.size(), t1.size(), "_foreach_addcmul/addcdiv");
    check_foreach_same_size(self.size(), t2.size(), "_foreach_addcmul/addcdiv");
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
        DType dt = promoteTypes(promoteTypes(self[i].dtype(), t1[i].dtype()),
                                t2[i].dtype());
        if (is_div && isIntegralType(dt, /*include_bool=*/true)) {
            dt = DType::Float32;
        }
        out.push_back(empty_meta(
            broadcast_shapes(shape_of(self[i]), shape_of(t1[i]),
                             shape_of(t2[i])),
            dt, self[i].device()));
    }
    return out;
}

std::vector<Tensor> foreach_addcmul_scalar_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Scalar& value) {
    return foreach_pointwise_scalar_meta(self, t1, t2, value, false);
}

std::vector<Tensor> foreach_addcdiv_scalar_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Scalar& value) {
    return foreach_pointwise_scalar_meta(self, t1, t2, value, true);
}

void foreach_pointwise_scalar_inplace_meta(std::vector<Tensor> self,
                                           const std::vector<Tensor>& t1,
                                           const std::vector<Tensor>& t2,
                                           const Scalar& /*value*/) {
    check_foreach_same_size(self.size(), t1.size(), "_foreach_addcmul_/addcdiv_");
    check_foreach_same_size(self.size(), t2.size(), "_foreach_addcmul_/addcdiv_");
}

std::vector<Tensor> foreach_addcmul_scalarlist_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const std::vector<Scalar>& scalars) {
    check_foreach_same_size(self.size(), scalars.size(), "_foreach_addcmul");
    return foreach_pointwise_scalar_meta(self, t1, t2, Scalar(1), false);
}

std::vector<Tensor> foreach_addcdiv_scalarlist_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const std::vector<Scalar>& scalars) {
    check_foreach_same_size(self.size(), scalars.size(), "_foreach_addcdiv");
    return foreach_pointwise_scalar_meta(self, t1, t2, Scalar(1), true);
}

void foreach_pointwise_scalarlist_inplace_meta(
    std::vector<Tensor> self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const std::vector<Scalar>& scalars) {
    check_foreach_same_size(self.size(), t1.size(), "_foreach_addcmul_/addcdiv_");
    check_foreach_same_size(self.size(), t2.size(), "_foreach_addcmul_/addcdiv_");
    check_foreach_same_size(self.size(), scalars.size(),
                            "_foreach_addcmul_/addcdiv_");
}

std::vector<Tensor> foreach_addcmul_tensor_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Tensor& /*scalars*/) {
    return foreach_pointwise_scalar_meta(self, t1, t2, Scalar(1), false);
}

std::vector<Tensor> foreach_addcdiv_tensor_meta(
    const std::vector<Tensor>& self, const std::vector<Tensor>& t1,
    const std::vector<Tensor>& t2, const Tensor& /*scalars*/) {
    return foreach_pointwise_scalar_meta(self, t1, t2, Scalar(1), true);
}

void foreach_pointwise_tensor_inplace_meta(std::vector<Tensor> self,
                                           const std::vector<Tensor>& t1,
                                           const std::vector<Tensor>& t2,
                                           const Tensor& /*scalars*/) {
    check_foreach_same_size(self.size(), t1.size(), "_foreach_addcmul_/addcdiv_");
    check_foreach_same_size(self.size(), t2.size(), "_foreach_addcmul_/addcdiv_");
}

std::vector<Tensor> foreach_norm_meta(const std::vector<Tensor>& self,
                                      const Scalar& ord,
                                      std::optional<DType> dtype) {
    const double p = ord.toDouble();
    if (std::isinf(p)) {
        for (const Tensor& t : self) {
            if (t.numel() == 0) {
                TP_THROW(RuntimeError,
                         "_foreach_norm cannot compute infinity norm on empty tensor");
            }
        }
    }
    std::vector<Tensor> out;
    out.reserve(self.size());
    for (const Tensor& t : self) {
        DType dt = dtype.value_or(t.dtype());
        if (isComplexType(dt)) dt = toRealValueType(dt);
        out.push_back(empty_meta({}, dt, t.device()));
    }
    return out;
}

void fused_adam_meta(
    std::vector<Tensor> self, std::vector<Tensor> grads,
    std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
    std::vector<Tensor> max_exp_avg_sqs,
    const std::vector<Tensor>& state_steps, double /*lr*/, double /*beta1*/,
    double /*beta2*/, double /*weight_decay*/, double /*eps*/, bool amsgrad,
    bool /*maximize*/, const std::optional<Tensor>& /*grad_scale*/,
    const std::optional<Tensor>& /*found_inf*/, bool /*exact*/) {
    check_foreach_same_size(self.size(), grads.size(), "_fused_adam_");
    check_foreach_same_size(self.size(), exp_avgs.size(), "_fused_adam_");
    check_foreach_same_size(self.size(), exp_avg_sqs.size(), "_fused_adam_");
    check_foreach_same_size(self.size(), state_steps.size(), "_fused_adam_");
    if (amsgrad) {
        check_foreach_same_size(self.size(), max_exp_avg_sqs.size(),
                                "_fused_adam_");
    }
}

void fused_adam_tensor_lr_meta(
    std::vector<Tensor> self, std::vector<Tensor> grads,
    std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
    std::vector<Tensor> max_exp_avg_sqs,
    const std::vector<Tensor>& state_steps, const Tensor& /*lr*/,
    double /*beta1*/, double /*beta2*/, double /*weight_decay*/,
    double /*eps*/, bool amsgrad, bool /*maximize*/,
    const std::optional<Tensor>& /*grad_scale*/,
    const std::optional<Tensor>& /*found_inf*/, bool /*exact*/) {
    check_foreach_same_size(self.size(), grads.size(), "_fused_adam_");
    check_foreach_same_size(self.size(), exp_avgs.size(), "_fused_adam_");
    check_foreach_same_size(self.size(), exp_avg_sqs.size(), "_fused_adam_");
    check_foreach_same_size(self.size(), state_steps.size(), "_fused_adam_");
    if (amsgrad) {
        check_foreach_same_size(self.size(), max_exp_avg_sqs.size(),
                                "_fused_adam_");
    }
}

void fused_sgd_meta(
    std::vector<Tensor> self, std::vector<Tensor> grads,
    std::vector<Tensor> momentum_buffer_list, double /*weight_decay*/,
    double momentum, double /*lr*/, double /*dampening*/, bool /*nesterov*/,
    bool /*maximize*/, bool /*is_first_step*/,
    const std::optional<Tensor>& /*grad_scale*/,
    const std::optional<Tensor>& /*found_inf*/) {
    check_foreach_same_size(self.size(), grads.size(), "_fused_sgd_");
    if (momentum != 0.0 && !momentum_buffer_list.empty()) {
        check_foreach_same_size(self.size(), momentum_buffer_list.size(),
                                "_fused_sgd_");
    }
}

void fused_sgd_tensor_lr_meta(
    std::vector<Tensor> self, std::vector<Tensor> grads,
    std::vector<Tensor> momentum_buffer_list, double /*weight_decay*/,
    double momentum, const Tensor& /*lr*/, double /*dampening*/,
    bool /*nesterov*/, bool /*maximize*/, bool /*is_first_step*/,
    const std::optional<Tensor>& /*grad_scale*/,
    const std::optional<Tensor>& /*found_inf*/) {
    check_foreach_same_size(self.size(), grads.size(), "_fused_sgd_");
    if (momentum != 0.0 && !momentum_buffer_list.empty()) {
        check_foreach_same_size(self.size(), momentum_buffer_list.size(),
                                "_fused_sgd_");
    }
}

} // anonymous namespace

TENSORPLAY_LIBRARY_IMPL(Meta, MetaMisc) {
    m.impl("native_alpha_dropout", native_alpha_dropout_kernel);
    m.impl("_alpha_dropout_backward", feature_dropout_backward_meta);
    m.impl("native_feature_dropout", native_feature_dropout_meta);
    m.impl("_feature_dropout_backward", feature_dropout_backward_meta);
    m.impl("histc", histc_kernel);
    m.impl("frexp", frexp_kernel);
    m.impl("_segment_reduce_backward", segment_reduce_backward_kernel);
    m.impl("grid_sampler_2d", grid_sampler_2d_kernel);
    m.impl("grid_sampler_2d_backward", grid_sampler_2d_backward_kernel);
    m.impl("grid_sampler_3d", grid_sampler_3d_kernel);
    m.impl("grid_sampler_3d_backward", grid_sampler_3d_backward_kernel);
    m.impl("roi_align", roi_align_meta);
    m.impl("roi_align_backward", roi_align_backward_meta);
    m.impl("im2col", im2col_kernel);
    m.impl("im2col_backward", im2col_backward_kernel);
    m.impl("col2im", col2im_kernel);
    m.impl("col2im_backward", col2im_backward_kernel);
    m.impl("fft_fft", fft_c2c_1d_meta);
    m.impl("fft_ifft", fft_c2c_1d_meta);
    m.impl("fft_rfft", fft_rfft_meta);
    m.impl("fft_irfft", fft_irfft_meta);
    m.impl("fft_fft2", fft_fft2_meta);
    m.impl("fft_ifft2", fft_fft2_meta);
    m.impl("fft_rfft2", fft_rfft2_meta);
    m.impl("fft_irfft2", fft_irfft2_meta);
    m.impl("_fft_c2c", _fft_c2c_meta);
    m.impl("_fft_r2c", _fft_r2c_meta);
    m.impl("_fft_c2r", _fft_c2r_meta);
    m.impl("fft_fft_backward", fft_1d_bwd_meta);
    m.impl("fft_ifft_backward", fft_1d_bwd_meta);
    m.impl("fft_rfft_backward", fft_rfft_bwd_meta);
    m.impl("fft_irfft_backward", fft_1d_bwd_meta);
    m.impl("fft_fft2_backward", fft_2d_bwd_meta);
    m.impl("fft_ifft2_backward", fft_2d_bwd_meta);
    m.impl("fft_rfft2_backward", fft_2d_bwd_meta);
    m.impl("fft_irfft2_backward", fft_2d_bwd_meta);
    m.impl("stft", stft_meta);
    m.impl("istft", istft_meta);
    m.impl("stft_backward", stft_backward_meta);
    m.impl("istft_backward", istft_backward_meta);
    m.impl("select_backward", select_backward_meta);
    m.impl("squeeze_backward", squeeze_backward_meta);
    m.impl("_sum_dim_backward", sum_or_mean_dim_backward_meta);
    m.impl("mean_dim_backward", sum_or_mean_dim_backward_meta);
    m.impl("quantile", quantile_meta);
    m.impl("nanquantile", quantile_meta);
    m.impl("msort", msort_meta);
    m.impl("special_softmax", special_softmax_meta);
    m.impl("special_log_softmax", special_softmax_meta);
    m.impl("linalg_vector_norm", linalg_vector_norm_meta);
    m.impl("linalg_matrix_norm", linalg_matrix_norm_meta);
    m.impl("linalg_norm", linalg_norm_meta);
    m.impl("sparse_coo_tensor", sparse_coo_tensor_kernel);
    m.impl("_sparse_addmm", sparse_addmm_kernel);
    m.impl("_foreach_copy", foreach_copy_kernel);
    m.impl("_foreach_copy_", foreach_copy_inplace_meta);
    m.impl("_foreach_clone", foreach_clone_meta);
    m.impl("_foreach_mm", foreach_mm_kernel);
    m.impl("_foreach_neg", foreach_unary_same_meta);
    m.impl("_foreach_neg_", foreach_unary_inplace_meta);
    m.impl("_foreach_abs", foreach_abs_meta);
    m.impl("_foreach_abs_", foreach_unary_inplace_meta);
    m.impl("_foreach_sqrt", foreach_unary_float_meta);
    m.impl("_foreach_sqrt_", foreach_unary_inplace_meta);
    m.impl("_foreach_reciprocal", foreach_unary_float_meta);
    m.impl("_foreach_reciprocal_", foreach_unary_inplace_meta);
    m.impl("_foreach_zero_", foreach_unary_inplace_meta);
    m.impl("_foreach_norm.Scalar", foreach_norm_meta);
    m.impl("_foreach_powsum.Scalar", foreach_norm_meta);
    m.impl("_foreach_add.Scalar", foreach_binary_scalar_meta);
    m.impl("_foreach_add_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_add.List", foreach_addsub_list_meta);
    m.impl("_foreach_add_.List", foreach_addsub_list_inplace_meta);
    m.impl("_foreach_add.ScalarList", foreach_binary_scalarlist_meta);
    m.impl("_foreach_add_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_add.Tensor", foreach_addsub_tensor_meta);
    m.impl("_foreach_add_.Tensor", foreach_addsub_tensor_inplace_meta);
    m.impl("_foreach_sub.Scalar", foreach_binary_scalar_meta);
    m.impl("_foreach_sub_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_sub.List", foreach_addsub_list_meta);
    m.impl("_foreach_sub_.List", foreach_addsub_list_inplace_meta);
    m.impl("_foreach_sub.ScalarList", foreach_binary_scalarlist_meta);
    m.impl("_foreach_sub_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_sub.Tensor", foreach_addsub_tensor_meta);
    m.impl("_foreach_sub_.Tensor", foreach_addsub_tensor_inplace_meta);
    m.impl("_foreach_mul.Scalar", foreach_binary_scalar_meta);
    m.impl("_foreach_mul_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_mul.List", foreach_binary_list_meta);
    m.impl("_foreach_mul_.List", foreach_binary_list_inplace_meta);
    m.impl("_foreach_mul.ScalarList", foreach_binary_scalarlist_meta);
    m.impl("_foreach_mul_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_mul.Tensor", foreach_binary_tensor_meta);
    m.impl("_foreach_mul_.Tensor", foreach_binary_tensor_inplace_meta);
    m.impl("_foreach_div.Scalar", foreach_div_scalar_meta);
    m.impl("_foreach_div_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_div.List", foreach_div_list_meta);
    m.impl("_foreach_div_.List", foreach_binary_list_inplace_meta);
    m.impl("_foreach_div.ScalarList", foreach_div_scalarlist_meta);
    m.impl("_foreach_div_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_div.Tensor", foreach_div_tensor_meta);
    m.impl("_foreach_div_.Tensor", foreach_binary_tensor_inplace_meta);
    m.impl("_foreach_clamp_min.Scalar", foreach_binary_scalar_meta);
    m.impl("_foreach_clamp_min_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_clamp_min.List", foreach_binary_list_meta);
    m.impl("_foreach_clamp_min_.List", foreach_binary_list_inplace_meta);
    m.impl("_foreach_clamp_min.ScalarList", foreach_binary_scalarlist_meta);
    m.impl("_foreach_clamp_min_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_clamp_max.Scalar", foreach_binary_scalar_meta);
    m.impl("_foreach_clamp_max_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_clamp_max.List", foreach_binary_list_meta);
    m.impl("_foreach_clamp_max_.List", foreach_binary_list_inplace_meta);
    m.impl("_foreach_clamp_max.ScalarList", foreach_binary_scalarlist_meta);
    m.impl("_foreach_clamp_max_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_maximum.Scalar", foreach_binary_scalar_meta);
    m.impl("_foreach_maximum_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_maximum.List", foreach_binary_list_meta);
    m.impl("_foreach_maximum_.List", foreach_binary_list_inplace_meta);
    m.impl("_foreach_maximum.ScalarList", foreach_binary_scalarlist_meta);
    m.impl("_foreach_maximum_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_minimum.Scalar", foreach_binary_scalar_meta);
    m.impl("_foreach_minimum_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_minimum.List", foreach_binary_list_meta);
    m.impl("_foreach_minimum_.List", foreach_binary_list_inplace_meta);
    m.impl("_foreach_minimum.ScalarList", foreach_binary_scalarlist_meta);
    m.impl("_foreach_minimum_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_pow.Scalar", foreach_binary_scalar_meta);
    m.impl("_foreach_pow_.Scalar", foreach_binary_scalar_inplace_meta);
    m.impl("_foreach_pow.List", foreach_binary_list_meta);
    m.impl("_foreach_pow_.List", foreach_binary_list_inplace_meta);
    m.impl("_foreach_pow.ScalarList", foreach_binary_scalarlist_meta);
    m.impl("_foreach_pow_.ScalarList", foreach_binary_scalarlist_inplace_meta);
    m.impl("_foreach_pow.ScalarAndTensor", foreach_pow_scalar_and_tensor_meta);
    m.impl("_foreach_lerp.Scalar", foreach_lerp_scalar_meta);
    m.impl("_foreach_lerp_.Scalar", foreach_lerp_scalar_inplace_meta);
    m.impl("_foreach_lerp.List", foreach_lerp_list_meta);
    m.impl("_foreach_lerp_.List", foreach_lerp_list_inplace_meta);
    m.impl("_foreach_addcmul.Scalar", foreach_addcmul_scalar_meta);
    m.impl("_foreach_addcmul_.Scalar", foreach_pointwise_scalar_inplace_meta);
    m.impl("_foreach_addcmul.ScalarList", foreach_addcmul_scalarlist_meta);
    m.impl("_foreach_addcmul_.ScalarList", foreach_pointwise_scalarlist_inplace_meta);
    m.impl("_foreach_addcmul.Tensor", foreach_addcmul_tensor_meta);
    m.impl("_foreach_addcmul_.Tensor", foreach_pointwise_tensor_inplace_meta);
    m.impl("_foreach_addcdiv.Scalar", foreach_addcdiv_scalar_meta);
    m.impl("_foreach_addcdiv_.Scalar", foreach_pointwise_scalar_inplace_meta);
    m.impl("_foreach_addcdiv.ScalarList", foreach_addcdiv_scalarlist_meta);
    m.impl("_foreach_addcdiv_.ScalarList", foreach_pointwise_scalarlist_inplace_meta);
    m.impl("_foreach_addcdiv.Tensor", foreach_addcdiv_tensor_meta);
    m.impl("_foreach_addcdiv_.Tensor", foreach_pointwise_tensor_inplace_meta);
    m.impl("_fused_adam_", fused_adam_meta);
    m.impl("_fused_adam_.tensor_lr", fused_adam_tensor_lr_meta);
    m.impl("_fused_adamw_", fused_adam_meta);
    m.impl("_fused_adamw_.tensor_lr", fused_adam_tensor_lr_meta);
    m.impl("_fused_sgd_", fused_sgd_meta);
    m.impl("_fused_sgd_.tensor_lr", fused_sgd_tensor_lr_meta);
}

// A sparse-layout tensor dispatches under the device-independent Sparse key
// rather than its device's dense key, so the single-operand reduction lives
// there alone: a dense tensor passed here reaches no kernel at all, which is
// the same outcome a dense operand gets on a computing backend.
TENSORPLAY_LIBRARY_IMPL(Sparse, MetaSparseMisc) {
    m.impl("_sparse_sum", sparse_sum_kernel);
}

} // namespace meta
} // namespace tensorplay
