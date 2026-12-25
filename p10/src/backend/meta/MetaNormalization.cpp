// Shape-only kernels for normalization on the meta device.
//
// Layer norm normalizes each row over the trailing `normalized_shape`
// extents; the output repeats the input's geometry while the per-row mean
// and reciprocal standard deviation come back as one value per row.  Batch
// norm normalizes per channel; in training it reports per-channel running
// statistics, and in evaluation it reports none.  Statistics of a
// reduced-precision input are accumulated and reported in single precision.

#include "MetaCommon.h"

#include "DType.h"
#include "TypeProperties.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace tensorplay {
namespace meta {

namespace {

// Statistics of a reduced-precision input are accumulated in single
// precision and come back as such; every other input keeps its own type.
DType norm_stat_dtype(DType input_dtype) {
    return (input_dtype == DType::Float16 || input_dtype == DType::BFloat16)
               ? DType::Float32
               : input_dtype;
}

// ---------------------------------------------------------------------------
// Layer norm.
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_kernel(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    double /*eps*/) {
    if (normalized_shape.empty()) {
        TP_THROW(RuntimeError, "native_layer_norm: normalized_shape must not be empty");
    }
    const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
    const int64_t input_ndim = input.dim();
    if (norm_ndim > input_ndim) {
        TP_THROW(RuntimeError, "layer_norm: normalized_shape dim larger than input dim");
    }
    const int64_t outer_dims = input_ndim - norm_ndim;
    for (int64_t i = 0; i < norm_ndim; ++i) {
        if (input.size(outer_dims + i) != normalized_shape[static_cast<size_t>(i)]) {
            TP_THROW(RuntimeError, "layer_norm: Input shape mismatch with normalized_shape");
        }
    }
    for (const auto* affine : {&weight, &bias}) {
        if (affine->has_value() && (*affine)->defined() &&
            shape_of(**affine) != normalized_shape) {
            TP_THROW(RuntimeError,
                     affine == &weight
                         ? "layer_norm: weight shape mismatch with normalized_shape"
                         : "layer_norm: bias shape mismatch with normalized_shape");
        }
    }
    auto stats_shape = shape_of(input);
    std::fill(stats_shape.begin() + outer_dims, stats_shape.end(), 1);
    const DType stats_dtype = norm_stat_dtype(input.dtype());
    return {empty_meta_like_layout(input, input.dtype()),
            empty_meta(stats_shape, stats_dtype, input.device()),
            empty_meta(stats_shape, stats_dtype, input.device())};
}

// The public spelling returns only the normalized output; the per-row
// statistics are requested through the native op separately.
Tensor layer_norm_kernel(const Tensor& input,
                         const std::vector<int64_t>& normalized_shape,
                         const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias, double eps) {
    return std::get<0>(
        native_layer_norm_kernel(input, normalized_shape, weight, bias, eps));
}

// ---------------------------------------------------------------------------
// Batch norm.
// ---------------------------------------------------------------------------

// One value per channel, in the statistics dtype, when a parameter or a
// running statistic is supplied.
void check_bn_parameter(const std::optional<Tensor>& parameter,
                        int64_t channels, const char* name) {
    if (!parameter.has_value() || !parameter->defined()) return;
    if (parameter->dim() != 1 || parameter->numel() != channels) {
        TP_THROW(RuntimeError, std::string("batch_norm: ") + name +
                                  " must have one value per channel");
    }
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var, bool training, double /*momentum*/,
    double /*eps*/) {
    if (input.dim() < 2 || input.dim() > 5) {
        TP_THROW(RuntimeError, "batch_norm: Input must be between 2D and 5D");
    }
    if (!isFloatingType(input.dtype())) {
        TP_THROW(NotImplementedError,
                 std::string("batch_norm: only floating point dtypes are supported (got ") +
                     toString(input.dtype()) + ")");
    }
    const int64_t channels = input.size(1);
    check_bn_parameter(weight, channels, "weight");
    check_bn_parameter(bias, channels, "bias");
    check_bn_parameter(running_mean, channels, "running_mean");
    check_bn_parameter(running_var, channels, "running_var");
    const bool has_mean =
        running_mean.has_value() && running_mean->defined();
    const bool has_var = running_var.has_value() && running_var->defined();
    if (has_mean != has_var) {
        TP_THROW(RuntimeError,
                 "batch_norm: running_mean and running_var must either both be "
                 "defined or both be absent");
    }
    if (!training && !(has_mean && has_var)) {
        TP_THROW(RuntimeError,
                 "batch_norm: running_mean and running_var must be defined in "
                 "evaluation mode");
    }
    const DType stats_dtype = norm_stat_dtype(input.dtype());
    const std::vector<int64_t> stats_shape =
        training ? std::vector<int64_t>{channels} : std::vector<int64_t>{0};
    return {empty_meta_like_layout(input, input.dtype()),
            empty_meta(stats_shape, stats_dtype, input.device()),
            empty_meta(stats_shape, stats_dtype, input.device())};
}

// The public `batch_norm` spelling returns only the normalized output; the
// autograd layer obtains the statistics through the native op separately.
Tensor batch_norm_kernel(const Tensor& input,
                         const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias,
                         const std::optional<Tensor>& running_mean,
                         const std::optional<Tensor>& running_var, bool training,
                         double momentum, double eps) {
    return std::get<0>(native_batch_norm_kernel(
        input, weight, bias, running_mean, running_var, training, momentum, eps));
}

// Root-mean-square normalization scales each trailing block by the root mean
// square of its entries, so the answer keeps the input's geometry.  The
// normalized shape must match the input's trailing extents.
Tensor rms_norm_kernel(const Tensor& input,
                       const std::vector<int64_t>& normalized_shape,
                       const std::optional<Tensor>& weight,
                       std::optional<double> /*eps*/) {
    const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
    const int64_t input_ndim = input.dim();
    if (norm_ndim > input_ndim) {
        TP_THROW(RuntimeError,
                 "rms_norm: normalized_shape dim larger than input dim");
    }
    for (int64_t i = 0; i < norm_ndim; ++i) {
        if (input.size(input_ndim - norm_ndim + i) != normalized_shape[i]) {
            TP_THROW(RuntimeError,
                     "rms_norm: Input shape mismatch with normalized_shape");
        }
    }
    if (!isFloatingType(input.dtype())) {
        TP_THROW(NotImplementedError, "rms_norm: unsupported dtype");
    }
    (void)weight;
    return empty_meta_like_layout(input, input.dtype());
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Normalization. Group norm normalizes per (sample, group) over the channels
// and the spatial extents together, so its result has the input's geometry
// and its per-group statistics hold one value per group.
// ---------------------------------------------------------------------------
// The statistics of a reduced-precision input are accumulated in single
// precision and come back as such; every other input keeps its own type.
DType group_norm_stat_dtype(const Tensor& input) {
    if (input.dtype() == DType::Float16 || input.dtype() == DType::BFloat16) {
        return DType::Float32;
    }
    return input.dtype();
}

Tensor group_norm_kernel(const Tensor& input, int64_t num_groups,
                         const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias, double /*eps*/) {
    if (input.dim() < 2) {
        TP_THROW(RuntimeError, "group_norm requires at least 2 dims");
    }
    const int64_t channels = input.size(1);
    if (channels <= 0 || num_groups <= 0 || channels % num_groups != 0) {
        TP_THROW(RuntimeError,
                 "group_norm: num_channels must be divisible by num_groups");
    }
    (void)weight;
    (void)bias;
    return empty_meta_like_layout(input, input.dtype());
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_kernel(
    const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, int64_t N, int64_t C, int64_t HxW,
    int64_t group, double /*eps*/) {
    if (input.dim() < 2) {
        TP_THROW(RuntimeError, "native_group_norm requires at least 2 dims");
    }
    int64_t spatial = 1;
    for (int64_t dim = 2; dim < input.dim(); ++dim) {
        spatial *= input.size(dim);
    }
    if (N != input.size(0) || C != input.size(1) || HxW != spatial) {
        TP_THROW(RuntimeError, "native_group_norm dimensions do not match input");
    }
    if (C <= 0 || spatial <= 0 || group <= 0 || C % group != 0) {
        TP_THROW(RuntimeError, "native_group_norm has invalid group dimensions");
    }
    // One scale and one shift per channel, when either is given.
    const auto check_parameter = [C](const std::optional<Tensor>& parameter,
                                     const char* name) {
        if (!parameter.has_value() || !parameter->defined()) return;
        if (parameter->dim() != 1 || parameter->numel() != C) {
            TP_THROW(RuntimeError, std::string("native_group_norm ") + name +
                                     " must have one value per channel");
        }
    };
    check_parameter(weight, "weight");
    check_parameter(bias, "bias");
    const DType stat = group_norm_stat_dtype(input);
    return {empty_meta_like_layout(input, input.dtype()),
            empty_meta({N, group}, stat, input.device()),
            empty_meta({N, group}, stat, input.device())};
}

// Instance norm normalizes each (sample, channel) plane, so the result keeps
// the input geometry. It requires a spatial axis, a floating input and, when
// the input statistics are not used, both running statistics.
Tensor instance_norm_kernel(const Tensor& input,
                            const std::optional<Tensor>& /*weight*/,
                            const std::optional<Tensor>& /*bias*/,
                            const std::optional<Tensor>& running_mean,
                            const std::optional<Tensor>& running_var,
                            bool use_input_stats, double /*momentum*/,
                            double /*eps*/) {
    if (input.dim() < 3) {
        TP_THROW(RuntimeError,
                 "instance_norm: input must have at least 3 dimensions");
    }
    if (!isFloatingType(input.dtype())) {
        TP_THROW(NotImplementedError,
                 "instance_norm: only floating point dtypes are supported "
                 "(got ", toString(input.dtype()), ")");
    }
    if (!use_input_stats &&
        !(running_mean.has_value() && running_mean->defined() &&
          running_var.has_value() && running_var->defined())) {
        TP_THROW(RuntimeError, "instance_norm: running_mean and running_var "
                               "must be defined when use_input_stats is false");
    }
    return empty_meta_like_layout(input, input.dtype());
}

// ---------------------------------------------------------------------------
// Normalization backward & fused RMSNorm kernels.
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape, const Tensor& /*mean*/,
    const Tensor& /*rstd*/, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const std::vector<bool>& output_mask) {
    const bool want_x = output_mask.size() > 0 && output_mask[0];
    const bool want_w = output_mask.size() > 1 && output_mask[1] &&
                        weight.has_value() && weight->defined();
    const bool want_b = output_mask.size() > 2 && output_mask[2] &&
                        bias.has_value() && bias->defined();
    Tensor gx = want_x ? empty_meta_like_layout(input, grad_output.dtype()) : Tensor();
    Tensor gw = want_w ? empty_meta(normalized_shape, weight->dtype(), input.device()) : Tensor();
    Tensor gb = want_b ? empty_meta(normalized_shape, bias->dtype(), input.device()) : Tensor();
    return {gx, gw, gb};
}

std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    double /*eps*/) {
    Tensor gx = empty_meta_like_layout(input, grad_output.dtype());
    Tensor gw = (weight.has_value() && weight->defined())
                    ? empty_meta(normalized_shape, weight->dtype(), input.device())
                    : Tensor();
    Tensor gb = (bias.has_value() && bias->defined())
                    ? empty_meta(normalized_shape, bias->dtype(), input.device())
                    : Tensor();
    return {gx, gw, gb};
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& /*running_mean*/,
    const std::optional<Tensor>& /*running_var*/,
    const std::optional<Tensor>& /*save_mean*/,
    const std::optional<Tensor>& /*save_invstd*/, bool /*train*/,
    double /*eps*/, const std::vector<bool>& output_mask) {
    const int64_t C = input.size(1);
    const bool want_x = output_mask.size() > 0 && output_mask[0];
    const bool want_w = output_mask.size() > 1 && output_mask[1] &&
                        weight.has_value() && weight->defined();
    const bool want_b = output_mask.size() > 2 && output_mask[2];
    const DType param_dt = (weight.has_value() && weight->defined())
                               ? weight->dtype()
                               : norm_stat_dtype(input.dtype());
    Tensor gx = want_x ? empty_meta_like_layout(input, grad_out.dtype()) : Tensor();
    Tensor gw = want_w ? empty_meta({C}, param_dt, input.device()) : Tensor();
    Tensor gb = want_b ? empty_meta({C}, param_dt, input.device()) : Tensor();
    return {gx, gw, gb};
}

std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& /*running_mean*/,
    const std::optional<Tensor>& /*running_var*/, bool /*training*/,
    double /*eps*/) {
    const int64_t C = input.size(1);
    const DType param_dt = (weight.has_value() && weight->defined())
                               ? weight->dtype()
                               : norm_stat_dtype(input.dtype());
    Tensor gx = empty_meta_like_layout(input, grad_output.dtype());
    Tensor gw = (weight.has_value() && weight->defined())
                    ? empty_meta({C}, param_dt, input.device())
                    : Tensor();
    Tensor gb = empty_meta({C}, param_dt, input.device());
    return {gx, gw, gb};
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const Tensor& /*mean*/,
    const Tensor& /*rstd*/, const std::optional<Tensor>& weight, int64_t /*N*/,
    int64_t C, int64_t /*HxW*/, int64_t /*group*/,
    const std::vector<bool>& output_mask) {
    const bool want_x = output_mask.size() > 0 && output_mask[0];
    const bool want_w = output_mask.size() > 1 && output_mask[1];
    const bool want_b = output_mask.size() > 2 && output_mask[2];
    const DType param_dt = (weight.has_value() && weight->defined())
                               ? weight->dtype()
                               : input.dtype();
    Tensor gx = want_x ? empty_meta_like_layout(input, grad_out.dtype()) : Tensor();
    Tensor gw = want_w ? empty_meta({C}, param_dt, input.device()) : Tensor();
    Tensor gb = want_b ? empty_meta({C}, param_dt, input.device()) : Tensor();
    return {gx, gw, gb};
}

std::tuple<Tensor, Tensor, Tensor> group_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input, int64_t /*num_groups*/,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    double /*eps*/) {
    const int64_t C = input.size(1);
    Tensor gx = empty_meta_like_layout(input, grad_output.dtype());
    Tensor gw = (weight.has_value() && weight->defined())
                    ? empty_meta({C}, weight->dtype(), input.device())
                    : Tensor();
    Tensor gb = (bias.has_value() && bias->defined())
                    ? empty_meta({C}, bias->dtype(), input.device())
                    : Tensor();
    return {gx, gw, gb};
}

std::tuple<Tensor, Tensor, Tensor> instance_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    const std::optional<Tensor>& /*running_mean*/,
    const std::optional<Tensor>& /*running_var*/, bool /*use_input_stats*/,
    double /*eps*/) {
    const int64_t C = input.size(1);
    Tensor gx = empty_meta_like_layout(input, grad_output.dtype());
    Tensor gw = (weight.has_value() && weight->defined())
                    ? empty_meta({C}, weight->dtype(), input.device())
                    : Tensor();
    Tensor gb = (bias.has_value() && bias->defined())
                    ? empty_meta({C}, bias->dtype(), input.device())
                    : Tensor();
    return {gx, gw, gb};
}

std::tuple<Tensor, Tensor> fused_rms_norm_kernel(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight, std::optional<double> eps) {
    Tensor out = rms_norm_kernel(input, normalized_shape, weight, eps);
    const int64_t outer_dims =
        input.dim() - static_cast<int64_t>(normalized_shape.size());
    std::vector<int64_t> rstd_shape = shape_of(input);
    std::fill(rstd_shape.begin() + outer_dims, rstd_shape.end(), 1);
    return {out, empty_meta(rstd_shape, norm_stat_dtype(input.dtype()),
                            input.device())};
}

std::tuple<Tensor, Tensor> fused_rms_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape, const Tensor& /*rstd*/,
    const std::optional<Tensor>& weight, const std::vector<bool>& output_mask) {
    const bool want_x = output_mask.size() > 0 && output_mask[0];
    const bool want_w = output_mask.size() > 1 && output_mask[1] &&
                        weight.has_value() && weight->defined();
    Tensor gx = want_x ? empty_meta_like_layout(input, grad_output.dtype()) : Tensor();
    Tensor gw = want_w ? empty_meta(normalized_shape, weight->dtype(), input.device()) : Tensor();
    return {gx, gw};
}

// ---------------------------------------------------------------------------
// SyncBatchNorm / decomposed batch_norm primitives.
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor> batch_norm_stats_kernel(const Tensor& input,
                                                   double /*eps*/) {
    if (input.dim() < 2) {
        TP_THROW(RuntimeError,
                 "batch_norm_stats: input must have at least 2 dimensions");
    }
    if (!isFloatingType(input.dtype())) {
        TP_THROW(NotImplementedError,
                 "batch_norm_stats: only floating point dtypes are supported");
    }
    const int64_t channels = input.size(1);
    const DType stat_dt = norm_stat_dtype(input.dtype());
    return {empty_meta({channels}, stat_dt, input.device()),
            empty_meta({channels}, stat_dt, input.device())};
}

Tensor batch_norm_elemt_kernel(const Tensor& input,
                               const std::optional<Tensor>& /*weight*/,
                               const std::optional<Tensor>& /*bias*/,
                               const Tensor& /*mean*/,
                               const Tensor& /*invstd*/, double /*eps*/) {
    if (input.dim() < 2) {
        TP_THROW(RuntimeError,
                 "batch_norm_elemt: input must have at least 2 dimensions");
    }
    if (!isFloatingType(input.dtype())) {
        TP_THROW(NotImplementedError,
                 "batch_norm_elemt: only floating point dtypes are supported");
    }
    return empty_meta_like_layout(input, input.dtype());
}

Tensor& batch_norm_elemt_out_kernel(const Tensor& input,
                                    const std::optional<Tensor>& weight,
                                    const std::optional<Tensor>& bias,
                                    const Tensor& mean, const Tensor& invstd,
                                    double eps, Tensor& out) {
    const Tensor spec =
        batch_norm_elemt_kernel(input, weight, bias, mean, invstd, eps);
    if (shape_of(out) != shape_of(spec)) {
        out.resize_(shape_of(spec));
    }
    return out;
}

std::tuple<Tensor, Tensor> batch_norm_gather_stats_with_counts_kernel(
    const Tensor& /*input*/, const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& /*running_mean*/,
    const std::optional<Tensor>& /*running_var*/, double /*momentum*/,
    double /*eps*/, const Tensor& counts) {
    if (mean.dim() != 2) {
        TP_THROW(RuntimeError,
                 "batch_norm_gather_stats_with_counts: expected mean to be 2D");
    }
    if (shape_of(invstd) != shape_of(mean)) {
        TP_THROW(RuntimeError,
                 "batch_norm_gather_stats_with_counts: invstd shape must match mean");
    }
    if (counts.numel() < mean.size(0)) {
        TP_THROW(RuntimeError,
                 "batch_norm_gather_stats_with_counts: counts length is too small");
    }
    const int64_t features = mean.size(1);
    const DType stat_dt = norm_stat_dtype(mean.dtype());
    return {empty_meta({features}, stat_dt, mean.device()),
            empty_meta({features}, stat_dt, mean.device())};
}

std::tuple<Tensor, Tensor> batch_norm_gather_stats_kernel(
    const Tensor& /*input*/, const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& /*running_mean*/,
    const std::optional<Tensor>& /*running_var*/, double /*momentum*/,
    double /*eps*/, int64_t /*count*/) {
    if (mean.dim() != 2) {
        TP_THROW(RuntimeError,
                 "batch_norm_gather_stats: expected mean to be 2D");
    }
    if (shape_of(invstd) != shape_of(mean)) {
        TP_THROW(RuntimeError,
                 "batch_norm_gather_stats: invstd shape must match mean");
    }
    const int64_t features = mean.size(1);
    const DType stat_dt = norm_stat_dtype(mean.dtype());
    return {empty_meta({features}, stat_dt, mean.device()),
            empty_meta({features}, stat_dt, mean.device())};
}

std::tuple<Tensor, Tensor> batch_norm_update_stats_kernel(
    const Tensor& input, const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var, double /*momentum*/) {
    if (input.dim() < 2) {
        TP_THROW(RuntimeError,
                 "batch_norm_update_stats: input must have at least 2 dimensions");
    }
    const bool has_mean = running_mean.has_value() && running_mean->defined();
    const bool has_var = running_var.has_value() && running_var->defined();
    if (has_mean != has_var) {
        TP_THROW(RuntimeError,
                 "batch_norm_update_stats: running_mean and running_var must both be defined or both undefined");
    }
    const int64_t channels = input.size(1);
    const DType stat_dt = norm_stat_dtype(input.dtype());
    return {empty_meta({channels}, stat_dt, input.device()),
            empty_meta({channels}, stat_dt, input.device())};
}

std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_backward_reduce_kernel(
    const Tensor& /*grad_out*/, const Tensor& input, const Tensor& mean,
    const Tensor& invstd, const std::optional<Tensor>& weight, bool input_g,
    bool weight_g, bool bias_g) {
    if (mean.dtype() != invstd.dtype()) {
        TP_THROW(RuntimeError,
                 "batch_norm_backward_reduce: mean and invstd dtypes must match");
    }
    const int64_t channels = input.size(1);
    const bool has_weight = weight.has_value() && weight->defined();
    const DType param_dt = has_weight ? weight->dtype() : mean.dtype();
    Tensor sum_dy = input_g ? empty_meta(shape_of(mean), mean.dtype(), mean.device()) : Tensor();
    Tensor sum_dy_xmu = input_g ? empty_meta(shape_of(mean), mean.dtype(), mean.device()) : Tensor();
    Tensor grad_weight = weight_g ? empty_meta({channels}, param_dt, input.device()) : Tensor();
    Tensor grad_bias = bias_g ? empty_meta({channels}, param_dt, input.device()) : Tensor();
    return {sum_dy, sum_dy_xmu, grad_weight, grad_bias};
}

Tensor batch_norm_backward_elemt_kernel(
    const Tensor& grad_out, const Tensor& input, const Tensor& /*mean*/,
    const Tensor& /*invstd*/, const std::optional<Tensor>& /*weight*/,
    const Tensor& /*sum_dy*/, const Tensor& /*sum_dy_xmu*/,
    const Tensor& /*count*/) {
    return empty_meta_like_layout(input, grad_out.dtype());
}
} // anonymous namespace

TENSORPLAY_LIBRARY_IMPL(Meta, MetaNormalization) {
    m.impl("native_layer_norm", native_layer_norm_kernel);
    m.impl("layer_norm", layer_norm_kernel);
    m.impl("native_layer_norm_backward", native_layer_norm_backward_kernel);
    m.impl("layer_norm_backward", layer_norm_backward_kernel);
    m.impl("native_batch_norm", native_batch_norm_kernel);
    m.impl("batch_norm", batch_norm_kernel);
    m.impl("native_batch_norm_backward", native_batch_norm_backward_kernel);
    m.impl("batch_norm_backward", batch_norm_backward_kernel);
    m.impl("batch_norm_stats", batch_norm_stats_kernel);
    m.impl("batch_norm_elemt", batch_norm_elemt_kernel);
    m.impl("batch_norm_elemt.out", batch_norm_elemt_out_kernel);
    m.impl("batch_norm_gather_stats", batch_norm_gather_stats_kernel);
    m.impl("batch_norm_gather_stats_with_counts",
           batch_norm_gather_stats_with_counts_kernel);
    m.impl("batch_norm_update_stats", batch_norm_update_stats_kernel);
    m.impl("batch_norm_backward_reduce", batch_norm_backward_reduce_kernel);
    m.impl("batch_norm_backward_elemt", batch_norm_backward_elemt_kernel);
    m.impl("rms_norm", rms_norm_kernel);
    m.impl("_fused_rms_norm", fused_rms_norm_kernel);
    m.impl("_fused_rms_norm_backward", fused_rms_norm_backward_kernel);
    m.impl("group_norm", group_norm_kernel);
    m.impl("native_group_norm", native_group_norm_kernel);
    m.impl("native_group_norm_backward", native_group_norm_backward_kernel);
    m.impl("group_norm_backward", group_norm_backward_kernel);
    m.impl("instance_norm", instance_norm_kernel);
    m.impl("instance_norm_backward", instance_norm_backward_kernel);
}

} // namespace meta
} // namespace tensorplay
