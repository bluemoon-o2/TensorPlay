#include "Tensor.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Parallel.h"
#include "NormRowHelpers.h"
#include "cpu/LayerNormRowKernels.h"
#include "MemoryFormat.h"

namespace tensorplay {
namespace cpu {

DEFINE_DISPATCH(lnrow_stub);

namespace {

DType normalization_stats_dtype(DType input_dtype) {
    return input_dtype == DType::Float16 || input_dtype == DType::BFloat16
        ? DType::Float32
        : input_dtype;
}

double normalization_stats_read(const Tensor& tensor, int64_t index) {
    switch (tensor.dtype()) {
        case DType::Float64:
            return tensor.data_ptr<double>()[index];
        case DType::Float32:
            return static_cast<double>(tensor.data_ptr<float>()[index]);
        case DType::Float16:
            return static_cast<double>(tensor.data_ptr<tensorplay::Half>()[index]);
        case DType::BFloat16:
            return static_cast<double>(tensor.data_ptr<tensorplay::BFloat16>()[index]);
        default:
            TP_THROW(RuntimeError, "normalization: unsupported statistics dtype");
    }
}

void normalization_stats_write(Tensor& tensor, int64_t index, double value) {
    switch (tensor.dtype()) {
        case DType::Float64:
            tensor.data_ptr<double>()[index] = value;
            return;
        case DType::Float32:
            tensor.data_ptr<float>()[index] = static_cast<float>(value);
            return;
        case DType::Float16:
            tensor.data_ptr<tensorplay::Half>()[index] =
                tensorplay::Half(static_cast<float>(value));
            return;
        case DType::BFloat16:
            tensor.data_ptr<tensorplay::BFloat16>()[index] =
                tensorplay::BFloat16(static_cast<float>(value));
            return;
        default:
            TP_THROW(RuntimeError, "normalization: unsupported statistics dtype");
    }
}

}  // namespace

std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_cpu(
    const Tensor& grad_output, const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    bool training, double eps);

}  // namespace cpu
}  // namespace tensorplay
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#if defined(__x86_64__)
#include <immintrin.h>
#include <limits>
#elif defined(__aarch64__)
#include <arm_neon.h>
#include <limits>
#endif

namespace tensorplay {
namespace cpu {

// ---------------------------------------------------------------------------
// Group norm over channels-last storage.
//
// A channels-last activation stores the C channels of one position next to
// each other, so a group's values are interleaved with the other groups'.
// Rather than repacking the activation into planes, the kernels below walk a
// sample position by position: per-channel accumulators (C wide, contiguous)
// collect the moments, the groups are folded out of them, and a second walk
// applies per-channel coefficient arrays.  Both walks vectorize across the
// channel axis, and the result is written channels-last.  Samples are shared
// over the intra-op pool; one sample is small enough that its second walk
// reads what the first left in cache.
// ---------------------------------------------------------------------------
namespace {

#if defined(__GNUC__) || defined(__clang__)
#define TP_GN_BODY static inline __attribute__((always_inline))
#else
#define TP_GN_BODY static inline
#endif

// Per-channel sum and sum of squares over the S positions of one sample.
TP_GN_BODY void gn_nhwc_moments_body(const float* x, int64_t S, int64_t C,
                                     float* sum, float* sq) {
    for (int64_t c = 0; c < C; ++c) { sum[c] = 0.0f; sq[c] = 0.0f; }
    for (int64_t s = 0; s < S; ++s) {
        const float* xs = x + s * C;
        for (int64_t c = 0; c < C; ++c) {
            const float v = xs[c];
            sum[c] += v;
            sq[c] += v * v;
        }
    }
}

// y = (x - mean_c) * scale_c + shift_c
TP_GN_BODY void gn_nhwc_apply_body(const float* x, float* y, int64_t S,
                                   int64_t C, const float* mean_c,
                                   const float* scale_c, const float* shift_c) {
    for (int64_t s = 0; s < S; ++s) {
        const float* xs = x + s * C;
        float* ys = y + s * C;
        for (int64_t c = 0; c < C; ++c) {
            ys[c] = (xs[c] - mean_c[c]) * scale_c[c] + shift_c[c];
        }
    }
}

// Per-channel sum(dy) and sum(dy * x), accumulated in double.
TP_GN_BODY void gn_nhwc_bwd_sums_body(const float* dy, const float* x,
                                      int64_t S, int64_t C, double* sd,
                                      double* dot) {
    for (int64_t c = 0; c < C; ++c) { sd[c] = 0.0; dot[c] = 0.0; }
    for (int64_t s = 0; s < S; ++s) {
        const float* ds = dy + s * C;
        const float* xs = x + s * C;
        for (int64_t c = 0; c < C; ++c) {
            const double y = static_cast<double>(ds[c]);
            sd[c] += y;
            dot[c] += y * static_cast<double>(xs[c]);
        }
    }
}

// gi = term1_c * (M * (dy * w_c) - sdy_c - ((x - mean_c) * inv_c) * sxh_c)
TP_GN_BODY void gn_nhwc_bwd_apply_body(const float* dy, const float* x,
                                       float* gi, int64_t S, int64_t C,
                                       const float* w_c, const float* mean_c,
                                       const float* inv_c, const float* term1_c,
                                       const float* sdy_c, const float* sxh_c,
                                       float M) {
    for (int64_t s = 0; s < S; ++s) {
        const float* ds = dy + s * C;
        const float* xs = x + s * C;
        float* gs = gi + s * C;
        for (int64_t c = 0; c < C; ++c) {
            const float dyw = ds[c] * w_c[c];
            const float x_hat = (xs[c] - mean_c[c]) * inv_c[c];
            gs[c] = term1_c[c] * (M * dyw - sdy_c[c] - x_hat * sxh_c[c]);
        }
    }
}

// Each walk exists once for the base instruction set and once for AVX2+FMA;
// the wider one is reached only after the running CPU reported both.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define TP_GN_WIDE __attribute__((target("avx2,fma")))
TP_GN_WIDE void gn_nhwc_moments_wide(const float* x, int64_t S, int64_t C,
                                     float* sum, float* sq) {
    gn_nhwc_moments_body(x, S, C, sum, sq);
}
TP_GN_WIDE void gn_nhwc_apply_wide(const float* x, float* y, int64_t S,
                                   int64_t C, const float* mean_c,
                                   const float* scale_c, const float* shift_c) {
    gn_nhwc_apply_body(x, y, S, C, mean_c, scale_c, shift_c);
}
TP_GN_WIDE void gn_nhwc_bwd_sums_wide(const float* dy, const float* x, int64_t S,
                                      int64_t C, double* sd, double* dot) {
    gn_nhwc_bwd_sums_body(dy, x, S, C, sd, dot);
}
TP_GN_WIDE void gn_nhwc_bwd_apply_wide(const float* dy, const float* x, float* gi,
                                       int64_t S, int64_t C, const float* w_c,
                                       const float* mean_c, const float* inv_c,
                                       const float* term1_c, const float* sdy_c,
                                       const float* sxh_c, float M) {
    gn_nhwc_bwd_apply_body(dy, x, gi, S, C, w_c, mean_c, inv_c, term1_c, sdy_c,
                           sxh_c, M);
}
bool gn_nhwc_wide_ok() {
    static const bool ok =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}
#else
bool gn_nhwc_wide_ok() { return false; }
#endif

void gn_nhwc_moments(const float* x, int64_t S, int64_t C, float* sum, float* sq) {
#ifdef TP_GN_WIDE
    if (gn_nhwc_wide_ok()) return gn_nhwc_moments_wide(x, S, C, sum, sq);
#endif
    gn_nhwc_moments_body(x, S, C, sum, sq);
}
void gn_nhwc_apply(const float* x, float* y, int64_t S, int64_t C,
                   const float* mean_c, const float* scale_c,
                   const float* shift_c) {
#ifdef TP_GN_WIDE
    if (gn_nhwc_wide_ok()) return gn_nhwc_apply_wide(x, y, S, C, mean_c, scale_c, shift_c);
#endif
    gn_nhwc_apply_body(x, y, S, C, mean_c, scale_c, shift_c);
}
void gn_nhwc_bwd_sums(const float* dy, const float* x, int64_t S, int64_t C,
                      double* sd, double* dot) {
#ifdef TP_GN_WIDE
    if (gn_nhwc_wide_ok()) return gn_nhwc_bwd_sums_wide(dy, x, S, C, sd, dot);
#endif
    gn_nhwc_bwd_sums_body(dy, x, S, C, sd, dot);
}
void gn_nhwc_bwd_apply(const float* dy, const float* x, float* gi, int64_t S,
                       int64_t C, const float* w_c, const float* mean_c,
                       const float* inv_c, const float* term1_c,
                       const float* sdy_c, const float* sxh_c, float M) {
#ifdef TP_GN_WIDE
    if (gn_nhwc_wide_ok()) {
        return gn_nhwc_bwd_apply_wide(dy, x, gi, S, C, w_c, mean_c, inv_c,
                                      term1_c, sdy_c, sxh_c, M);
    }
#endif
    gn_nhwc_bwd_apply_body(dy, x, gi, S, C, w_c, mean_c, inv_c, term1_c, sdy_c,
                           sxh_c, M);
}

// The channels-last walk shares samples over the pool, so it is taken when
// there are enough samples to occupy it; a batch too small for that keeps the
// plane kernels, which share (sample, group) rows.
bool gn_use_nhwc(const Tensor& input, int64_t N) {
    return input.dim() == 4 && input.dtype() == DType::Float32 &&
           input.is_contiguous(MemoryFormat::ChannelsLast) &&
           !input.is_contiguous() &&
           2 * N >= tensorplay::parallel::get_num_threads();
}

Tensor gn_empty_channels_last(const Tensor& like) {
    const auto sizes = static_cast<std::vector<int64_t>>(like.shape());
    Tensor out = Tensor::empty(sizes, like.dtype(), like.device());
    return out.as_strided(sizes, get_channels_last_strides(sizes), 0);
}

Tensor gn_group_norm_nhwc(const Tensor& input, int64_t G, const float* w_ptr,
                          const float* b_ptr, float feps, Tensor* mean_out,
                          Tensor* rstd_out) {
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t S = input.size(2) * input.size(3);
    const int64_t D = C / G;
    const float M = static_cast<float>(D * S);
    Tensor out = gn_empty_channels_last(input);
    const float* in_ptr = input.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    tensorplay::parallel::parallel_for(0, N, 1, [&](int64_t nb, int64_t ne) {
        std::vector<float> scratch(static_cast<size_t>(5 * C));
        float* sum = scratch.data();
        float* sq = sum + C;
        float* mean_c = sq + C;
        float* scale_c = mean_c + C;
        float* shift_c = scale_c + C;
        for (int64_t n = nb; n < ne; ++n) {
            const float* x = in_ptr + n * S * C;
            gn_nhwc_moments(x, S, C, sum, sq);
            for (int64_t g = 0; g < G; ++g) {
                float gs = 0.0f, gq = 0.0f;
                for (int64_t c = g * D; c < (g + 1) * D; ++c) {
                    gs += sum[c];
                    gq += sq[c];
                }
                const float mean = gs / M;
                const float var = gq / M - mean * mean;
                const float inv_std = 1.0f / std::sqrt(var + feps);
                if (mean_out) normalization_stats_write(*mean_out, n * G + g, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, n * G + g, inv_std);
                for (int64_t c = g * D; c < (g + 1) * D; ++c) {
                    mean_c[c] = mean;
                    scale_c[c] = inv_std * (w_ptr ? w_ptr[c] : 1.0f);
                    shift_c[c] = b_ptr ? b_ptr[c] : 0.0f;
                }
            }
            gn_nhwc_apply(x, out_ptr + n * S * C, S, C, mean_c, scale_c, shift_c);
        }
    });
    return out;
}

// Fills grad_in (channels-last, may be null) and adds each thread's
// dgamma/dbeta partials into its (C,) slice of gw_buf/gb_buf.
void gn_group_norm_backward_nhwc(const float* dy, const float* x, float* grad_in,
                                 int64_t N, int64_t C, int64_t S, int64_t G,
                                 const float* w_ptr, float feps,
                                 const Tensor* mean_opt, const Tensor* rstd_opt,
                                 float* gw_buf, float* gb_buf) {
    const int64_t D = C / G;
    const float M = static_cast<float>(D * S);
    tensorplay::parallel::parallel_for(0, N, 1, [&](int64_t nb, int64_t ne) {
        const size_t tid = static_cast<size_t>(tensorplay::parallel::get_thread_num());
        float* gw_row = gw_buf ? gw_buf + tid * C : nullptr;
        float* gb_row = gb_buf ? gb_buf + tid * C : nullptr;
        std::vector<double> dscratch(static_cast<size_t>(2 * C));
        double* sd = dscratch.data();
        double* dot = sd + C;
        std::vector<float> scratch(static_cast<size_t>(8 * C));
        float* sum = scratch.data();
        float* sq = sum + C;
        float* w_c = sq + C;
        float* mean_c = w_c + C;
        float* inv_c = mean_c + C;
        float* term1_c = inv_c + C;
        float* sdy_c = term1_c + C;
        float* sxh_c = sdy_c + C;
        for (int64_t n = nb; n < ne; ++n) {
            const float* xs = x + n * S * C;
            const float* ds = dy + n * S * C;
            gn_nhwc_bwd_sums(ds, xs, S, C, sd, dot);
            if (!mean_opt) gn_nhwc_moments(xs, S, C, sum, sq);
            for (int64_t g = 0; g < G; ++g) {
                float mean, inv_std;
                if (mean_opt) {
                    mean = static_cast<float>(normalization_stats_read(*mean_opt, n * G + g));
                    inv_std = static_cast<float>(normalization_stats_read(*rstd_opt, n * G + g));
                } else {
                    float gs = 0.0f, gq = 0.0f;
                    for (int64_t c = g * D; c < (g + 1) * D; ++c) {
                        gs += sum[c];
                        gq += sq[c];
                    }
                    mean = gs / M;
                    const float var = gq / M - mean * mean;
                    inv_std = 1.0f / std::sqrt(var + feps);
                }
                float s_dy = 0.0f, s_dy_xhat = 0.0f;
                for (int64_t c = g * D; c < (g + 1) * D; ++c) {
                    const float s_dy_c = static_cast<float>(sd[c]);
                    const float s_dy_xhat_c =
                        static_cast<float>((dot[c] - mean * sd[c]) * inv_std);
                    if (gb_row) gb_row[c] += s_dy_c;
                    if (gw_row) gw_row[c] += s_dy_xhat_c;
                    const float w = w_ptr ? w_ptr[c] : 1.0f;
                    s_dy += w * s_dy_c;
                    s_dy_xhat += w * s_dy_xhat_c;
                }
                const float term1 = inv_std / M;
                for (int64_t c = g * D; c < (g + 1) * D; ++c) {
                    w_c[c] = w_ptr ? w_ptr[c] : 1.0f;
                    mean_c[c] = mean;
                    inv_c[c] = inv_std;
                    term1_c[c] = term1;
                    sdy_c[c] = s_dy;
                    sxh_c[c] = s_dy_xhat;
                }
            }
            if (grad_in) {
                gn_nhwc_bwd_apply(ds, xs, grad_in + n * S * C, S, C, w_c, mean_c,
                                  inv_c, term1_c, sdy_c, sxh_c, M);
            }
        }
    });
}

#undef TP_GN_BODY

}  // namespace

// Helper to check input validity
static void check_dims(const Tensor& input, int64_t expected_dim, const char* name) {
    if (input.dim() != expected_dim) {
        TP_THROW(RuntimeError, std::string(name) + ": Expected " + std::to_string(expected_dim) + "D input");
    }
}

// Double-precision backward of group norm: rows are independent, so a plain
// per-row walk with row-local moments (or the saved ones) is enough; the
// single-precision kernel below is the tuned path.
static std::tuple<Tensor, Tensor, Tensor> group_norm_backward_cpu_f64(
        const Tensor& grad_output, const Tensor& input, int64_t G,
        const std::optional<Tensor>& weight_opt, const std::optional<Tensor>& bias_opt,
        double eps, const Tensor* mean_opt, const Tensor* rstd_opt,
        const std::vector<bool>* output_mask) {
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t D = C / G;
    int64_t S = 1;
    for (int64_t d = 2; d < input.dim(); ++d) S *= input.size(d);
    const bool has_weight = weight_opt.has_value() && weight_opt->defined();
    const bool has_bias = bias_opt.has_value() && bias_opt->defined();
    const bool want_input = output_mask == nullptr || output_mask->empty() || (*output_mask)[0];
    const bool want_weight = has_weight &&
        (output_mask == nullptr || output_mask->size() <= 1 || (*output_mask)[1]);
    const bool want_bias = output_mask == nullptr
        ? has_bias : (output_mask->size() > 2 && (*output_mask)[2]);
    const Tensor go = grad_output.contiguous();
    const Tensor in = input.contiguous();
    const Tensor w_t = has_weight ? weight_opt->contiguous() : Tensor();
    Tensor grad_input = want_input ? Tensor::zeros_like(in) : Tensor();
    Tensor grad_weight = want_weight ? Tensor::zeros_like(*weight_opt) : Tensor();
    Tensor grad_bias = want_bias ? Tensor::zeros({C}, input.dtype(), input.device()) : Tensor();
    if (N == 0) return std::make_tuple(grad_input, grad_weight, grad_bias);
    const double* dy = go.data_ptr<double>();
    const double* x = in.data_ptr<double>();
    const double* w = has_weight ? w_t.data_ptr<double>() : nullptr;
    double* gi = want_input ? grad_input.data_ptr<double>() : nullptr;
    double* gw = want_weight ? grad_weight.data_ptr<double>() : nullptr;
    double* gb = want_bias ? grad_bias.data_ptr<double>() : nullptr;
    const double M = static_cast<double>(D * S);
    for (int64_t row = 0; row < N * G; ++row) {
        const int64_t n = row / G, g = row % G;
        const double* xr = x + (n * C + g * D) * S;
        const double* dr = dy + (n * C + g * D) * S;
        double mean, inv_std;
        if (mean_opt) {
            mean = normalization_stats_read(*mean_opt, row);
            inv_std = normalization_stats_read(*rstd_opt, row);
        } else {
            double sum = 0.0, sq = 0.0;
            for (int64_t i = 0; i < D * S; ++i) { sum += xr[i]; sq += xr[i] * xr[i]; }
            mean = sum / M;
            inv_std = 1.0 / std::sqrt(sq / M - mean * mean + eps);
        }
        double s_dy = 0.0, s_dy_xhat = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            const int64_t c = g * D + d;
            double sd = 0.0, sx = 0.0;
            for (int64_t s = 0; s < S; ++s) {
                const double y = dr[d * S + s];
                sd += y;
                sx += y * (xr[d * S + s] - mean) * inv_std;
            }
            if (gb) gb[c] += sd;
            if (gw) gw[c] += sx;
            const double wc = w ? w[c] : 1.0;
            s_dy += wc * sd;
            s_dy_xhat += wc * sx;
        }
        if (!gi) continue;
        double* gr = gi + (n * C + g * D) * S;
        for (int64_t d = 0; d < D; ++d) {
            const double wc = w ? w[g * D + d] : 1.0;
            for (int64_t s = 0; s < S; ++s) {
                const double x_hat = (xr[d * S + s] - mean) * inv_std;
                gr[d * S + s] = inv_std / M * (M * dr[d * S + s] * wc - s_dy - x_hat * s_dy_xhat);
            }
        }
    }
    return std::make_tuple(grad_input, grad_weight, grad_bias);
}

// Backward for GroupNorm.  The native entry point supplies the saved moments;
// the public helper passes null moments and computes them in this kernel.
static std::tuple<Tensor, Tensor, Tensor> group_norm_backward_cpu_impl(
        const Tensor& grad_output, const Tensor& input, int64_t num_groups,
        const std::optional<Tensor>& weight_opt,
        const std::optional<Tensor>& bias_opt, double eps,
        const Tensor* mean_opt, const Tensor* rstd_opt,
        const std::vector<bool>* output_mask) {
    int64_t N = input.size(0);
    int64_t C = input.size(1);

    if (input.dim() < 2)
        TP_THROW(RuntimeError, "group_norm_backward requires at least 2 dims");
    if (num_groups <= 0)
        TP_THROW(RuntimeError, "group_norm_backward: num_groups must be positive");
    if (C <= 0 || C % num_groups != 0)
        TP_THROW(RuntimeError, "group_norm_backward: C must be positive and divisible by num_groups");

    int64_t G = num_groups;
    int64_t D = C / G;

    int64_t spatial_size = 1;
    for (int64_t dim = 2; dim < input.dim(); ++dim)
        spatial_size *= input.size(dim);
    if (spatial_size <= 0)
        TP_THROW(RuntimeError, "group_norm_backward: spatial dimensions must be positive");
    int64_t group_size = D * spatial_size; // Normalization size

    if (input.dtype() != DType::Float32 && input.dtype() != DType::Float64 &&
        input.dtype() != DType::Float16 && input.dtype() != DType::BFloat16)
        TP_THROW(NotImplementedError,
                 "group_norm_backward only supports Float32/Float64/Float16/BFloat16");
    if (grad_output.dtype() != input.dtype())
        TP_THROW(RuntimeError, "group_norm_backward: grad_output dtype must match input dtype");
    if (input.dtype() == DType::Float16 || input.dtype() == DType::BFloat16) {
        const DType dt = input.dtype();
        Tensor gy_f = grad_output.to(DType::Float32);
        Tensor in_f = input.to(DType::Float32);
        std::optional<Tensor> w_f = (weight_opt.has_value() && weight_opt->defined())
            ? std::optional<Tensor>(weight_opt->to(DType::Float32)) : std::nullopt;
        std::optional<Tensor> b_f = (bias_opt.has_value() && bias_opt->defined())
            ? std::optional<Tensor>(bias_opt->to(DType::Float32)) : std::nullopt;
        auto g = group_norm_backward_cpu_impl(
            gy_f, in_f, num_groups, w_f, b_f, eps, mean_opt, rstd_opt, output_mask);
        auto cast_opt = [dt](const Tensor& t) {
            return t.defined() ? t.to(dt) : Tensor();
        };
        return std::make_tuple(cast_opt(std::get<0>(g)),
                               cast_opt(std::get<1>(g)),
                               cast_opt(std::get<2>(g)));
    }
    if (input.dtype() == DType::Float64) {
        return group_norm_backward_cpu_f64(grad_output, input, G, weight_opt, bias_opt, eps,
                                           mean_opt, rstd_opt, output_mask);
    }

    const bool has_weight = weight_opt.has_value() && weight_opt->defined();
    const bool has_bias = bias_opt.has_value() && bias_opt->defined();
    const bool want_input = output_mask == nullptr || output_mask->empty() ||
        (output_mask->size() > 0 && (*output_mask)[0]);
    const bool want_weight = has_weight &&
        (output_mask == nullptr || output_mask->size() <= 1 || (*output_mask)[1]);
    const bool want_bias = output_mask == nullptr
        ? has_bias
        : (output_mask->size() > 2 && (*output_mask)[2]);

    // A channels-last activation is differentiated where it lies; the
    // gradient is brought to the same order if it is not already in it.
    const bool nhwc = gn_use_nhwc(input, N);
    const Tensor go_c = nhwc
        ? (grad_output.is_contiguous(MemoryFormat::ChannelsLast)
               ? grad_output
               : detail::contiguous_impl(
                     grad_output, static_cast<int64_t>(MemoryFormat::ChannelsLast)))
        : grad_output.contiguous();
    const Tensor in_c = nhwc ? input : input.contiguous();

    Tensor grad_input = want_input
        ? (nhwc ? gn_empty_channels_last(input) : Tensor::empty_like(in_c))
        : Tensor();
    Tensor grad_weight;
    Tensor grad_bias;

    if (want_weight) grad_weight = Tensor::empty_like(*weight_opt);
    if (want_bias) {
        if (has_bias) grad_bias = Tensor::empty_like(*bias_opt);
        else grad_bias = Tensor::empty({C}, input.dtype(), input.device());
    }

    const int64_t rows = N * G;
    if (N == 0) {
        if (want_input) grad_input = Tensor::zeros_like(input);
        if (want_weight) grad_weight = Tensor::zeros_like(*weight_opt);
        if (want_bias) {
            if (has_bias) grad_bias = Tensor::zeros_like(*bias_opt);
            else grad_bias = Tensor::zeros({C}, input.dtype(), input.device());
        }
        return std::make_tuple(grad_input, grad_weight, grad_bias);
    }

    if (mean_opt || rstd_opt) {
        if (!mean_opt || !rstd_opt || !mean_opt->defined() ||
            !rstd_opt->defined() || mean_opt->numel() != rows ||
            rstd_opt->numel() != rows) {
            TP_THROW(RuntimeError,
                     "group_norm_backward: saved statistics have an invalid shape");
        }
    }

    float* grad_in_ptr = grad_input.defined() ? grad_input.data_ptr<float>() : nullptr;
    const float* grad_out_ptr = go_c.data_ptr<float>();
    const float* in_ptr = in_c.data_ptr<float>();

    float* gw_ptr = (grad_weight.defined()) ? grad_weight.data_ptr<float>() : nullptr;
    float* gb_ptr = (grad_bias.defined()) ? grad_bias.data_ptr<float>() : nullptr;
    const float* w_ptr = (weight_opt.has_value() && weight_opt->defined()) ? weight_opt->data_ptr<float>() : nullptr;

    // Per-thread dgamma/dbeta partials: rows are independent, so each thread
    // accumulates into its own (C,) slices and a final pass reduces them.
    const int th = tensorplay::parallel::get_num_threads();
    std::vector<float> gw_buf;
    std::vector<float> gb_buf;
    if (gw_ptr) gw_buf.assign(static_cast<size_t>(th) * C, 0.0f);
    if (gb_ptr) gb_buf.assign(static_cast<size_t>(th) * C, 0.0f);

    const float feps = static_cast<float>(eps);
    const int64_t row_grain = std::max<int64_t>(
        1, tensorplay::parallel::GRAIN_SIZE / std::max<int64_t>(group_size, 1));

    if (nhwc) {
        gn_group_norm_backward_nhwc(
            grad_out_ptr, in_ptr, grad_in_ptr, N, C, spatial_size, G, w_ptr, feps,
            mean_opt, rstd_opt, gw_ptr ? gw_buf.data() : nullptr,
            gb_ptr ? gb_buf.data() : nullptr);
    } else
    tensorplay::parallel::parallel_for(0, rows, row_grain, [&](int64_t rb, int64_t re) {
        float* gw_row = gw_ptr ? gw_buf.data() + static_cast<size_t>(tensorplay::parallel::get_thread_num()) * C : nullptr;
        float* gb_row = gb_ptr ? gb_buf.data() + static_cast<size_t>(tensorplay::parallel::get_thread_num()) * C : nullptr;
        for (int64_t row = rb; row < re; ++row) {
            const int64_t n = row / G;
            const int64_t g = row % G;
            const int64_t c_start = g * D;
            const int64_t group_offset = n * C * spatial_size + g * D * spatial_size;

            // 1. Use the saved moments for native backward; public backward
            // computes the same moments when no saved tensors are available.
            float mean;
            float inv_std;
            if (mean_opt) {
                mean = static_cast<float>(normalization_stats_read(*mean_opt, row));
                inv_std = static_cast<float>(normalization_stats_read(*rstd_opt, row));
            } else {
                norm_row::stats_f32(in_ptr + group_offset, group_size, feps,
                                    &mean, &inv_std);
            }

            // 2. Per-channel reductions: sum(dy), sum(dy * x) fold into the
            //    dgamma/dbeta partials and the row-local terms.
            float s_dy = 0.0f;
            float s_dy_xhat = 0.0f;
            for (int64_t d = 0; d < D; ++d) {
                const int64_t c = c_start + d;
                const int64_t c_offset = group_offset + d * spatial_size;
                double sd = 0.0, dotp = 0.0;
                norm_row::acc_dot2_f64(grad_out_ptr + c_offset, in_ptr + c_offset,
                                       spatial_size, sd, dotp);
                const float s_dy_c = static_cast<float>(sd);
                const float s_dy_xhat_c = static_cast<float>((dotp - mean * sd) * inv_std);
                if (gb_row) gb_row[c] += s_dy_c;
                if (gw_row) gw_row[c] += s_dy_xhat_c;
                const float w = (w_ptr) ? w_ptr[c] : 1.0f;
                s_dy += w * s_dy_c;
                s_dy_xhat += w * s_dy_xhat_c;
            }

            // 3. grad_input for the whole group.
            if (grad_in_ptr) {
                const float term1 = inv_std / group_size;
                const float M = static_cast<float>(group_size);
                for (int64_t d = 0; d < D; ++d) {
                    const int64_t c = c_start + d;
                    const int64_t c_offset = group_offset + d * spatial_size;
                    const float w = (w_ptr) ? w_ptr[c] : 1.0f;
                    if (w_ptr) {
                        norm_row::gn_bwd_plane_f32<true>(
                            in_ptr + c_offset, grad_out_ptr + c_offset,
                            grad_in_ptr + c_offset, spatial_size, mean,
                            inv_std, w, term1, M, s_dy, s_dy_xhat);
                    } else {
                        norm_row::gn_bwd_plane_f32<false>(
                            in_ptr + c_offset, grad_out_ptr + c_offset,
                            grad_in_ptr + c_offset, spatial_size, mean,
                            inv_std, 1.0f, term1, M, s_dy, s_dy_xhat);
                    }
                }
            }
        }
    });

    // Reduce per-thread partials into the output gradients.
    if (gw_ptr) {
        tensorplay::parallel::parallel_for(0, C, std::max<int64_t>(1, C / (th * 4)), [&](int64_t cb, int64_t ce) {
            for (int64_t c = cb; c < ce; ++c) {
                float acc = 0.0f;
                for (int64_t t = 0; t < th; ++t) acc += gw_buf[t * C + c];
                gw_ptr[c] = acc;
            }
        });
    }
    if (gb_ptr) {
        tensorplay::parallel::parallel_for(0, C, std::max<int64_t>(1, C / (th * 4)), [&](int64_t cb, int64_t ce) {
            for (int64_t c = cb; c < ce; ++c) {
                float acc = 0.0f;
                for (int64_t t = 0; t < th; ++t) acc += gb_buf[t * C + c];
                gb_ptr[c] = acc;
            }
        });
    }

    return std::make_tuple(grad_input, grad_weight, grad_bias);
}

std::tuple<Tensor, Tensor, Tensor> group_norm_backward_cpu(
        const Tensor& grad_output, const Tensor& input, int64_t num_groups,
        const std::optional<Tensor>& weight_opt,
        const std::optional<Tensor>& bias_opt,
        double eps) {
    return group_norm_backward_cpu_impl(
        grad_output, input, num_groups, weight_opt, bias_opt, eps, nullptr,
        nullptr, nullptr);
}

// Layer Normalization
// ============================================================================


// The kernels below walk an affine term as one dense run of normalized
// elements; a term laid out otherwise (an expanded or strided view) is made
// into one first.
static std::optional<Tensor> dense_affine(const std::optional<Tensor>& term) {
    if (!term.has_value() || !term->defined() || term->is_contiguous()) return term;
    return term->contiguous();
}

// The backward walks the input and the incoming gradient the same way, one
// dense row per normalized group; a view laid out otherwise (a transpose
// feeding the norm) is made into one first.
static Tensor dense_rows(const Tensor& t) {
    return t.is_contiguous() ? t : t.contiguous();
}

// Fast AVX2/NEON float16 & bfloat16 LayerNorm row kernels (two-pass mean/var
// in float32 + affine scale/shift, matching rms_norm_f16/bf16 speed).
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma"), always_inline))
static inline float ln_hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 ln_bf16_load8(const uint16_t* p) {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

__attribute__((target("avx2,fma"), always_inline))
static inline void ln_bf16_store8(uint16_t* p, __m256 v) {
    __m256i u = _mm256_castps_si256(v);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    __m256i rounded = _mm256_add_epi32(u, bias);
    __m256i hi16 = _mm256_srli_epi32(rounded, 16);
    __m128i lo = _mm256_castsi256_si128(hi16);
    __m128i hi = _mm256_extracti128_si256(hi16, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm_packus_epi32(lo, hi));
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void ln_f16_row_avx2(const uint16_t* __restrict__ in,
                            const uint16_t* __restrict__ w,
                            const uint16_t* __restrict__ b,
                            uint16_t* __restrict__ out,
                            int64_t n, float eps,
                            float* mean_out, float* inv_std_out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
    int64_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + j)));
        const __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + j + 8)));
        s0 = _mm256_add_ps(s0, v0);
        s1 = _mm256_add_ps(s1, v1);
        q0 = _mm256_fmadd_ps(v0, v0, q0);
        q1 = _mm256_fmadd_ps(v1, v1, q1);
    }
    float sum = ln_hsum256_ps(_mm256_add_ps(s0, s1));
    float sq_sum = ln_hsum256_ps(_mm256_add_ps(q0, q1));
    for (; j < n; ++j) {
        const float v = static_cast<float>(reinterpret_cast<const tensorplay::Half*>(in)[j]);
        sum += v;
        sq_sum += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float var = std::max(0.0f, sq_sum * inv_n - mean * mean);
    const float inv_std = 1.0f / std::sqrt(var + eps);
    *mean_out = mean;
    *inv_std_out = inv_std;

    const __m256 vmean = _mm256_set1_ps(mean);
    const __m256 vinv = _mm256_set1_ps(inv_std);
    const __m256 vbias_base = _mm256_set1_ps(-mean * inv_std);
    j = 0;
    if (w && b) {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + j)));
            const __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + j)));
            const __m256 bv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j)));
            const __m256 norm = _mm256_mul_ps(_mm256_sub_ps(x, vmean), vinv);
            const __m256 y = _mm256_fmadd_ps(norm, wv, bv);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + j),
                             _mm256_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
    } else if (w) {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + j)));
            const __m256 wv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + j)));
            const __m256 y = _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(x, vmean), vinv), wv);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + j),
                             _mm256_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
    } else if (b) {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + j)));
            const __m256 bv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j)));
            const __m256 y = _mm256_add_ps(_mm256_fmadd_ps(x, vinv, vbias_base), bv);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + j),
                             _mm256_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
    } else {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + j)));
            const __m256 y = _mm256_fmadd_ps(x, vinv, vbias_base);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + j),
                             _mm256_cvtps_ph(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
    }
    for (; j < n; ++j) {
        float y = (static_cast<float>(reinterpret_cast<const tensorplay::Half*>(in)[j]) - mean) * inv_std;
        if (w) y *= static_cast<float>(reinterpret_cast<const tensorplay::Half*>(w)[j]);
        if (b) y += static_cast<float>(reinterpret_cast<const tensorplay::Half*>(b)[j]);
        reinterpret_cast<tensorplay::Half*>(out)[j] = static_cast<tensorplay::Half>(y);
    }
}

__attribute__((target("avx2,fma"), noinline))
static void ln_bf16_row_avx2(const uint16_t* __restrict__ in,
                             const uint16_t* __restrict__ w,
                             const uint16_t* __restrict__ b,
                             uint16_t* __restrict__ out,
                             int64_t n, float eps,
                             float* mean_out, float* inv_std_out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
    int64_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m256 v0 = ln_bf16_load8(in + j);
        const __m256 v1 = ln_bf16_load8(in + j + 8);
        s0 = _mm256_add_ps(s0, v0);
        s1 = _mm256_add_ps(s1, v1);
        q0 = _mm256_fmadd_ps(v0, v0, q0);
        q1 = _mm256_fmadd_ps(v1, v1, q1);
    }
    float sum = ln_hsum256_ps(_mm256_add_ps(s0, s1));
    float sq_sum = ln_hsum256_ps(_mm256_add_ps(q0, q1));
    for (; j < n; ++j) {
        const float v = static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(in)[j]);
        sum += v;
        sq_sum += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float var = std::max(0.0f, sq_sum * inv_n - mean * mean);
    const float inv_std = 1.0f / std::sqrt(var + eps);
    *mean_out = mean;
    *inv_std_out = inv_std;

    const __m256 vmean = _mm256_set1_ps(mean);
    const __m256 vinv = _mm256_set1_ps(inv_std);
    const __m256 vbias_base = _mm256_set1_ps(-mean * inv_std);
    j = 0;
    if (w && b) {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = ln_bf16_load8(in + j);
            const __m256 wv = ln_bf16_load8(w + j);
            const __m256 bv = ln_bf16_load8(b + j);
            const __m256 norm = _mm256_mul_ps(_mm256_sub_ps(x, vmean), vinv);
            ln_bf16_store8(out + j, _mm256_fmadd_ps(norm, wv, bv));
        }
    } else if (w) {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = ln_bf16_load8(in + j);
            const __m256 wv = ln_bf16_load8(w + j);
            ln_bf16_store8(out + j, _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(x, vmean), vinv), wv));
        }
    } else if (b) {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = ln_bf16_load8(in + j);
            const __m256 bv = ln_bf16_load8(b + j);
            ln_bf16_store8(out + j, _mm256_add_ps(_mm256_fmadd_ps(x, vinv, vbias_base), bv));
        }
    } else {
        for (; j + 8 <= n; j += 8) {
            const __m256 x = ln_bf16_load8(in + j);
            ln_bf16_store8(out + j, _mm256_fmadd_ps(x, vinv, vbias_base));
        }
    }
    for (; j < n; ++j) {
        float y = (static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(in)[j]) - mean) * inv_std;
        if (w) y *= static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(w)[j]);
        if (b) y += static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(b)[j]);
        reinterpret_cast<tensorplay::BFloat16*>(out)[j] = static_cast<tensorplay::BFloat16>(y);
    }
}
#elif defined(__aarch64__)
static inline float32x4_t ln_neon_bf16_load4(const uint16_t* p) {
    return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(p)), 16));
}

static inline void ln_neon_bf16_store4(uint16_t* p, float32x4_t v) {
    const uint32x4_t u = vreinterpretq_u32_f32(v);
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    const uint32x4_t rounded = vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7FFF), lsb));
    vst1_u16(p, vmovn_u32(vshrq_n_u32(rounded, 16)));
}

static void ln_f16_row_neon(const uint16_t* __restrict__ in,
                            const uint16_t* __restrict__ w,
                            const uint16_t* __restrict__ b,
                            uint16_t* __restrict__ out,
                            int64_t n, float eps,
                            float* mean_out, float* inv_std_out) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t q0 = vdupq_n_f32(0.0f), q1 = vdupq_n_f32(0.0f);
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const float32x4_t v0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(in + j)));
        const float32x4_t v1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(in + j + 4)));
        s0 = vaddq_f32(s0, v0);
        s1 = vaddq_f32(s1, v1);
        q0 = vfmaq_f32(q0, v0, v0);
        q1 = vfmaq_f32(q1, v1, v1);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    float sq_sum = vaddvq_f32(vaddq_f32(q0, q1));
    for (; j < n; ++j) {
        const float v = static_cast<float>(reinterpret_cast<const tensorplay::Half*>(in)[j]);
        sum += v;
        sq_sum += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float var = std::max(0.0f, sq_sum * inv_n - mean * mean);
    const float inv_std = 1.0f / std::sqrt(var + eps);
    *mean_out = mean;
    *inv_std_out = inv_std;

    const float32x4_t vmean = vdupq_n_f32(mean);
    const float32x4_t vinv = vdupq_n_f32(inv_std);
    j = 0;
    if (w && b) {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t x = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(in + j)));
            const float32x4_t wv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w + j)));
            const float32x4_t bv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + j)));
            const float32x4_t y = vfmaq_f32(bv, vmulq_f32(vsubq_f32(x, vmean), vinv), wv);
            vst1_u16(out + j, vreinterpret_u16_f16(vcvt_f16_f32(y)));
        }
    } else if (w) {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t x = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(in + j)));
            const float32x4_t wv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w + j)));
            const float32x4_t y = vmulq_f32(vmulq_f32(vsubq_f32(x, vmean), vinv), wv);
            vst1_u16(out + j, vreinterpret_u16_f16(vcvt_f16_f32(y)));
        }
    } else if (b) {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t x = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(in + j)));
            const float32x4_t bv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + j)));
            const float32x4_t y = vfmaq_f32(bv, vsubq_f32(x, vmean), vinv);
            vst1_u16(out + j, vreinterpret_u16_f16(vcvt_f16_f32(y)));
        }
    } else {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t x = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(in + j)));
            const float32x4_t y = vmulq_f32(vsubq_f32(x, vmean), vinv);
            vst1_u16(out + j, vreinterpret_u16_f16(vcvt_f16_f32(y)));
        }
    }
    for (; j < n; ++j) {
        float y = (static_cast<float>(reinterpret_cast<const tensorplay::Half*>(in)[j]) - mean) * inv_std;
        if (w) y *= static_cast<float>(reinterpret_cast<const tensorplay::Half*>(w)[j]);
        if (b) y += static_cast<float>(reinterpret_cast<const tensorplay::Half*>(b)[j]);
        reinterpret_cast<tensorplay::Half*>(out)[j] = static_cast<tensorplay::Half>(y);
    }
}

static void ln_bf16_row_neon(const uint16_t* __restrict__ in,
                             const uint16_t* __restrict__ w,
                             const uint16_t* __restrict__ b,
                             uint16_t* __restrict__ out,
                             int64_t n, float eps,
                             float* mean_out, float* inv_std_out) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t q0 = vdupq_n_f32(0.0f), q1 = vdupq_n_f32(0.0f);
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const float32x4_t v0 = ln_neon_bf16_load4(in + j);
        const float32x4_t v1 = ln_neon_bf16_load4(in + j + 4);
        s0 = vaddq_f32(s0, v0);
        s1 = vaddq_f32(s1, v1);
        q0 = vfmaq_f32(q0, v0, v0);
        q1 = vfmaq_f32(q1, v1, v1);
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    float sq_sum = vaddvq_f32(vaddq_f32(q0, q1));
    for (; j < n; ++j) {
        const float v = static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(in)[j]);
        sum += v;
        sq_sum += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float var = std::max(0.0f, sq_sum * inv_n - mean * mean);
    const float inv_std = 1.0f / std::sqrt(var + eps);
    *mean_out = mean;
    *inv_std_out = inv_std;

    const float32x4_t vmean = vdupq_n_f32(mean);
    const float32x4_t vinv = vdupq_n_f32(inv_std);
    j = 0;
    if (w && b) {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t x = ln_neon_bf16_load4(in + j);
            const float32x4_t wv = ln_neon_bf16_load4(w + j);
            const float32x4_t bv = ln_neon_bf16_load4(b + j);
            ln_neon_bf16_store4(out + j, vfmaq_f32(bv, vmulq_f32(vsubq_f32(x, vmean), vinv), wv));
        }
    } else if (w) {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t x = ln_neon_bf16_load4(in + j);
            const float32x4_t wv = ln_neon_bf16_load4(w + j);
            ln_neon_bf16_store4(out + j, vmulq_f32(vmulq_f32(vsubq_f32(x, vmean), vinv), wv));
        }
    } else if (b) {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t x = ln_neon_bf16_load4(in + j);
            const float32x4_t bv = ln_neon_bf16_load4(b + j);
            ln_neon_bf16_store4(out + j, vfmaq_f32(bv, vsubq_f32(x, vmean), vinv));
        }
    } else {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t x = ln_neon_bf16_load4(in + j);
            ln_neon_bf16_store4(out + j, vmulq_f32(vsubq_f32(x, vmean), vinv));
        }
    }
    for (; j < n; ++j) {
        float y = (static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(in)[j]) - mean) * inv_std;
        if (w) y *= static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(w)[j]);
        if (b) y += static_cast<float>(reinterpret_cast<const tensorplay::BFloat16*>(b)[j]);
        reinterpret_cast<tensorplay::BFloat16*>(out)[j] = static_cast<tensorplay::BFloat16>(y);
    }
}
#endif

static Tensor layer_norm_cpu_impl(
        const Tensor& input, const std::vector<int64_t>& normalized_shape,
        const std::optional<Tensor>& weight_opt,
        const std::optional<Tensor>& bias_opt, double eps,
        Tensor* mean_out, Tensor* rstd_out) {
    
    // normalized_shape defines the last D dimensions to normalize over.
    // e.g. input (N, C, H, W), normalized_shape (C, H, W) -> normalize over C,H,W (per N)
    // e.g. input (N, L, D), normalized_shape (D) -> normalize over D (per N, L)
    
    int64_t norm_ndim = normalized_shape.size();
    int64_t input_ndim = input.dim();
    
    if (norm_ndim > input_ndim) TP_THROW(RuntimeError, "layer_norm: normalized_shape dim larger than input dim");
    
    // Check shapes match last dims
    int64_t outer_dims = input_ndim - norm_ndim;
    int64_t inner_size = 1;
    for (int64_t i = 0; i < norm_ndim; ++i) {
        if (input.size(outer_dims + i) != normalized_shape[i]) {
            TP_THROW(RuntimeError, "layer_norm: Input shape mismatch with normalized_shape");
        }
        inner_size *= normalized_shape[i];
    }
    // The affine terms are read one per normalized element: a shape of any
    // other extent would be read past its end.
    for (const auto* affine : {&weight_opt, &bias_opt}) {
        if (affine->has_value() && (*affine)->defined() &&
            static_cast<std::vector<int64_t>>((*affine)->shape()) != normalized_shape) {
            TP_THROW(RuntimeError, affine == &weight_opt
                ? "layer_norm: weight shape mismatch with normalized_shape"
                : "layer_norm: bias shape mismatch with normalized_shape");
        }
    }
    
    int64_t outer_size = inner_size == 0 ? 0 : input.numel() / inner_size;
    
    Tensor input_c = input.contiguous();
    Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
    
    // Rows are independent; partition by whole rows so each pass streams
    // once through the row's data.
    const int64_t row_grain = std::max<int64_t>(
        1, tensorplay::parallel::GRAIN_SIZE / std::max<int64_t>(inner_size, 1));

#if defined(_M_X64)
    // The row primitives (stats + affine) are tier chunk walks here: on MSVC
    // NormRowHelpers' AVX bodies do not compile, so this f32 row loop was the
    // serial reference.
    if (input.dtype() == DType::Float32 && inner_size > 0 && outer_size > 0) {
        const float* in_ptr = input_c.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        const float* w_ptr = (weight_opt.has_value() && weight_opt->defined()) ? weight_opt->data_ptr<float>() : nullptr;
        const float* b_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<float>() : nullptr;
        int stats_dtype = -1;
        void* mo = nullptr;
        void* ro = nullptr;
        if (mean_out || rstd_out) {
            stats_dtype = static_cast<int>((mean_out ? mean_out : rstd_out)->dtype());
            if (mean_out) mo = mean_out->data_ptr();
            if (rstd_out) ro = rstd_out->data_ptr();
        }
        tensorplay::parallel::parallel_for(0, outer_size, row_grain, [&](int64_t rb, int64_t re) {
            lnrow_stub(DeviceType::CPU, in_ptr, out_ptr, rb, re, inner_size, eps,
                       w_ptr, b_ptr, mo, ro, stats_dtype);
        });
        return out;
    }
#endif

    if (input.dtype() == DType::Float32) {
        float* out_ptr = out.data_ptr<float>();
        const float* in_ptr = input_c.data_ptr<float>();
        const float* w_ptr = (weight_opt.has_value() && weight_opt->defined()) ? weight_opt->data_ptr<float>() : nullptr;
        const float* b_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<float>() : nullptr;
        
        tensorplay::parallel::parallel_for(0, outer_size, row_grain, [&](int64_t rb, int64_t re) {
            for (int64_t i = rb; i < re; ++i) {
                int64_t offset = i * inner_size;
                const float* row = in_ptr + offset;
                float* orow = out_ptr + offset;
                float mean, inv_std;
                norm_row::stats_f32(row, inner_size, static_cast<float>(eps),
                                    &mean, &inv_std);
                if (mean_out) normalization_stats_write(*mean_out, i, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, i, inv_std);
                if (w_ptr && b_ptr) norm_row::apply_f32<true, true>(row, orow, inner_size, mean, inv_std, w_ptr, b_ptr);
                else if (w_ptr) norm_row::apply_f32<true, false>(row, orow, inner_size, mean, inv_std, w_ptr, b_ptr);
                else if (b_ptr) norm_row::apply_f32<false, true>(row, orow, inner_size, mean, inv_std, w_ptr, b_ptr);
                else norm_row::apply_f32<false, false>(row, orow, inner_size, mean, inv_std, w_ptr, b_ptr);
            }
        });
    } else if (input.dtype() == DType::Float64) {
        double* out_ptr = out.data_ptr<double>();
        const double* in_ptr = input_c.data_ptr<double>();
        const double* w_ptr = (weight_opt.has_value() && weight_opt->defined()) ? weight_opt->data_ptr<double>() : nullptr;
        const double* b_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<double>() : nullptr;

        tensorplay::parallel::parallel_for(0, outer_size, row_grain, [&](int64_t rb, int64_t re) {
            for (int64_t i = rb; i < re; ++i) {
                int64_t offset = i * inner_size;
                const double* row = in_ptr + offset;
                double* orow = out_ptr + offset;
                double mean, inv_std;
                norm_row::stats_f64(row, inner_size, eps, &mean, &inv_std);
                if (mean_out) normalization_stats_write(*mean_out, i, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, i, inv_std);
                if (w_ptr && b_ptr) norm_row::apply_f64<true, true>(row, orow, inner_size, mean, inv_std, w_ptr, b_ptr);
                else if (w_ptr) norm_row::apply_f64<true, false>(row, orow, inner_size, mean, inv_std, w_ptr, b_ptr);
                else if (b_ptr) norm_row::apply_f64<false, true>(row, orow, inner_size, mean, inv_std, w_ptr, b_ptr);
                else norm_row::apply_f64<false, false>(row, orow, inner_size, mean, inv_std, w_ptr, b_ptr);
            }
        });
    } else if (input.dtype() == DType::Float16 || input.dtype() == DType::BFloat16) {
        const auto w_c = dense_affine(weight_opt);
        const auto b_c = dense_affine(bias_opt);
        const bool is_f16 = (input.dtype() == DType::Float16);
        const uint16_t* in16 = reinterpret_cast<const uint16_t*>(input_c.data_ptr());
        uint16_t* out16 = reinterpret_cast<uint16_t*>(out.data_ptr());
        const uint16_t* w16 = (w_c.has_value() && w_c->defined())
            ? reinterpret_cast<const uint16_t*>(w_c->data_ptr()) : nullptr;
        const uint16_t* b16 = (b_c.has_value() && b_c->defined())
            ? reinterpret_cast<const uint16_t*>(b_c->data_ptr()) : nullptr;
        const float feps = static_cast<float>(eps);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        static const bool has_f16c = has_avx2 && __builtin_cpu_supports("f16c");
        if ((is_f16 && has_f16c) || (!is_f16 && has_avx2)) {
            tensorplay::parallel::parallel_for(0, outer_size, row_grain, [&](int64_t rb, int64_t re) {
                for (int64_t i = rb; i < re; ++i) {
                    const int64_t offset = i * inner_size;
                    float mean = 0.0f, inv_std = 0.0f;
                    if (is_f16) {
                        ln_f16_row_avx2(in16 + offset, w16, b16, out16 + offset,
                                        inner_size, feps, &mean, &inv_std);
                    } else {
                        ln_bf16_row_avx2(in16 + offset, w16, b16, out16 + offset,
                                         inner_size, feps, &mean, &inv_std);
                    }
                    if (mean_out) normalization_stats_write(*mean_out, i, mean);
                    if (rstd_out) normalization_stats_write(*rstd_out, i, inv_std);
                }
            });
            return out;
        }
#elif defined(__aarch64__)
        tensorplay::parallel::parallel_for(0, outer_size, row_grain, [&](int64_t rb, int64_t re) {
            for (int64_t i = rb; i < re; ++i) {
                const int64_t offset = i * inner_size;
                float mean = 0.0f, inv_std = 0.0f;
                if (is_f16) {
                    ln_f16_row_neon(in16 + offset, w16, b16, out16 + offset,
                                    inner_size, feps, &mean, &inv_std);
                } else {
                    ln_bf16_row_neon(in16 + offset, w16, b16, out16 + offset,
                                     inner_size, feps, &mean, &inv_std);
                }
                if (mean_out) normalization_stats_write(*mean_out, i, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, i, inv_std);
            }
        });
        return out;
#endif
        if (is_f16) {
            tensorplay::Half* out_ptr = out.data_ptr<tensorplay::Half>();
            const tensorplay::Half* in_ptr = input_c.data_ptr<tensorplay::Half>();
            const tensorplay::Half* w_ptr = (w_c.has_value() && w_c->defined()) ? w_c->data_ptr<tensorplay::Half>() : nullptr;
            const tensorplay::Half* b_ptr = (b_c.has_value() && b_c->defined()) ? b_c->data_ptr<tensorplay::Half>() : nullptr;

            tensorplay::parallel::parallel_for(0, outer_size, row_grain, [&](int64_t rb, int64_t re) {
            for (int64_t i = rb; i < re; ++i) {
                float sum = 0.0f;
                float sq_sum = 0.0f;
                int64_t offset = i * inner_size;

                for (int64_t j = 0; j < inner_size; ++j) {
                    float val = static_cast<float>(in_ptr[offset + j]);
                    sum += val;
                    sq_sum += val * val;
                }

                float mean = sum / inner_size;
                float var = std::max(0.0f, (sq_sum / inner_size) - (mean * mean));
                float inv_std = 1.0f / std::sqrt(var + feps);
                if (mean_out) normalization_stats_write(*mean_out, i, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, i, inv_std);

                for (int64_t j = 0; j < inner_size; ++j) {
                    float val = static_cast<float>(in_ptr[offset + j]);
                    float normalized = (val - mean) * inv_std;

                    if (w_ptr) normalized *= static_cast<float>(w_ptr[j]);
                    if (b_ptr) normalized += static_cast<float>(b_ptr[j]);

                    out_ptr[offset + j] = static_cast<tensorplay::Half>(normalized);
                }
            }
            });
        } else {
            tensorplay::BFloat16* out_ptr = out.data_ptr<tensorplay::BFloat16>();
            const tensorplay::BFloat16* in_ptr = input_c.data_ptr<tensorplay::BFloat16>();
            const tensorplay::BFloat16* w_ptr = (w_c.has_value() && w_c->defined()) ? w_c->data_ptr<tensorplay::BFloat16>() : nullptr;
            const tensorplay::BFloat16* b_ptr = (b_c.has_value() && b_c->defined()) ? b_c->data_ptr<tensorplay::BFloat16>() : nullptr;

            tensorplay::parallel::parallel_for(0, outer_size, row_grain, [&](int64_t rb, int64_t re) {
            for (int64_t i = rb; i < re; ++i) {
                float sum = 0.0f;
                float sq_sum = 0.0f;
                int64_t offset = i * inner_size;

                for (int64_t j = 0; j < inner_size; ++j) {
                    float val = static_cast<float>(in_ptr[offset + j]);
                    sum += val;
                    sq_sum += val * val;
                }

                float mean = sum / inner_size;
                float var = std::max(0.0f, (sq_sum / inner_size) - (mean * mean));
                float inv_std = 1.0f / std::sqrt(var + feps);
                if (mean_out) normalization_stats_write(*mean_out, i, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, i, inv_std);

                for (int64_t j = 0; j < inner_size; ++j) {
                    float val = static_cast<float>(in_ptr[offset + j]);
                    float normalized = (val - mean) * inv_std;

                    if (w_ptr) normalized *= static_cast<float>(w_ptr[j]);
                    if (b_ptr) normalized += static_cast<float>(b_ptr[j]);

                    out_ptr[offset + j] = static_cast<tensorplay::BFloat16>(normalized);
                }
            }
            });
        }
    } else {
        TP_THROW(NotImplementedError,
                 "layer_norm only supports Float32/Float64/Float16/BFloat16");
    }
    
    return out;
}

// The public spelling composes over the stats-producing native op so the
// autograd node saves the per-row moments for the backward pass.  The call
// goes through the generated ops wrapper, which records that node.
Tensor layer_norm_cpu(const Tensor& input, const std::vector<int64_t>& normalized_shape,
                      const std::optional<Tensor>& weight_opt,
                      const std::optional<Tensor>& bias_opt, double eps) {
    return std::get<0>(tensorplay::tpx::ops::native_layer_norm(
        input, normalized_shape, weight_opt, bias_opt, eps));
}

// ============================================================================
// Group Normalization
// ============================================================================

namespace {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool gn_has_avx512f() {
    static const bool ok = __builtin_cpu_supports("avx512f");
    return ok;
}

inline bool gn_has_avx2_fma() {
    static const bool ok =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

inline bool gn_has_avx2_fma_f16c() {
    static const bool ok = __builtin_cpu_supports("avx2") &&
                           __builtin_cpu_supports("fma") &&
                           __builtin_cpu_supports("f16c");
    return ok;
}

__attribute__((target("avx512f"), always_inline))
static inline __m512 gn_bf16_load16_avx512(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

__attribute__((target("avx512f"), always_inline))
static inline void gn_bf16_store16_avx512(uint16_t* dst, __m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    const __m512i abs_u = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    const __mmask16 is_nan = _mm512_cmpgt_epi32_mask(abs_u, _mm512_set1_epi32(0x7F800000));
    const __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
    const __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x0040));
    const __m512i res = _mm512_mask_blend_epi32(is_nan, rounded, nan_val);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm512_cvtepi32_epi16(res));
}

__attribute__((target("avx512f"), noinline))
static void gn_stats_f16_avx512(const uint16_t* __restrict__ x, int64_t n,
                                float eps, float* mean_out, float* rstd_out) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 q0 = _mm512_setzero_ps(), q1 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
        const __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 16)));
        s0 = _mm512_add_ps(s0, v0);
        s1 = _mm512_add_ps(s1, v1);
        q0 = _mm512_fmadd_ps(v0, v0, q0);
        q1 = _mm512_fmadd_ps(v1, v1, q1);
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
        s0 = _mm512_add_ps(s0, v0);
        q0 = _mm512_fmadd_ps(v0, v0, q0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    float sq = _mm512_reduce_add_ps(_mm512_add_ps(q0, q1));
    const auto* hx = reinterpret_cast<const tensorplay::Half*>(x);
    for (; i < n; ++i) {
        const float v = static_cast<float>(hx[i]);
        sum += v;
        sq += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float raw_var = sq * inv_n - mean * mean;
    const float var = (raw_var < 0.0f) ? 0.0f : raw_var;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

__attribute__((target("avx512f"), noinline))
static void gn_apply_f16_avx512(const uint16_t* __restrict__ in,
                                uint16_t* __restrict__ out,
                                int64_t channels, int64_t spatial,
                                float mean, float rstd,
                                const tensorplay::Half* w,
                                const tensorplay::Half* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = w ? static_cast<float>(w[c]) : 1.0f;
        const float bc = b ? static_cast<float>(b[c]) : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const __m512 vscale = _mm512_set1_ps(scale);
        const __m512 vshift = _mm512_set1_ps(shift);
        const uint16_t* ip = in + c * spatial;
        uint16_t* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 32 <= spatial; s += 32) {
            const __m512 y0 = _mm512_fmadd_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ip + s))),
                vscale, vshift);
            const __m512 y1 = _mm512_fmadd_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ip + s + 16))),
                vscale, vshift);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(op + s),
                                _mm512_cvtps_ph(y0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(op + s + 16),
                                _mm512_cvtps_ph(y1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        for (; s + 16 <= spatial; s += 16) {
            const __m512 y0 = _mm512_fmadd_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ip + s))),
                vscale, vshift);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(op + s),
                                _mm512_cvtps_ph(y0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        const auto* hip = reinterpret_cast<const tensorplay::Half*>(ip);
        auto* hop = reinterpret_cast<tensorplay::Half*>(op);
        for (; s < spatial; ++s) {
            hop[s] = static_cast<tensorplay::Half>(static_cast<float>(hip[s]) * scale + shift);
        }
    }
}

__attribute__((target("avx512f"), noinline))
static void gn_stats_bf16_avx512(const uint16_t* __restrict__ x, int64_t n,
                                 float eps, float* mean_out, float* rstd_out) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 q0 = _mm512_setzero_ps(), q1 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 v0 = gn_bf16_load16_avx512(x + i);
        const __m512 v1 = gn_bf16_load16_avx512(x + i + 16);
        s0 = _mm512_add_ps(s0, v0);
        s1 = _mm512_add_ps(s1, v1);
        q0 = _mm512_fmadd_ps(v0, v0, q0);
        q1 = _mm512_fmadd_ps(v1, v1, q1);
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 v0 = gn_bf16_load16_avx512(x + i);
        s0 = _mm512_add_ps(s0, v0);
        q0 = _mm512_fmadd_ps(v0, v0, q0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    float sq = _mm512_reduce_add_ps(_mm512_add_ps(q0, q1));
    const auto* bx = reinterpret_cast<const tensorplay::BFloat16*>(x);
    for (; i < n; ++i) {
        const float v = static_cast<float>(bx[i]);
        sum += v;
        sq += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float raw_var = sq * inv_n - mean * mean;
    const float var = (raw_var < 0.0f) ? 0.0f : raw_var;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

__attribute__((target("avx512f"), noinline))
static void gn_apply_bf16_avx512(const uint16_t* __restrict__ in,
                                 uint16_t* __restrict__ out,
                                 int64_t channels, int64_t spatial,
                                 float mean, float rstd,
                                 const tensorplay::BFloat16* w,
                                 const tensorplay::BFloat16* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = w ? static_cast<float>(w[c]) : 1.0f;
        const float bc = b ? static_cast<float>(b[c]) : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const __m512 vscale = _mm512_set1_ps(scale);
        const __m512 vshift = _mm512_set1_ps(shift);
        const uint16_t* ip = in + c * spatial;
        uint16_t* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 32 <= spatial; s += 32) {
            gn_bf16_store16_avx512(op + s, _mm512_fmadd_ps(gn_bf16_load16_avx512(ip + s), vscale, vshift));
            gn_bf16_store16_avx512(op + s + 16, _mm512_fmadd_ps(gn_bf16_load16_avx512(ip + s + 16), vscale, vshift));
        }
        for (; s + 16 <= spatial; s += 16) {
            gn_bf16_store16_avx512(op + s, _mm512_fmadd_ps(gn_bf16_load16_avx512(ip + s), vscale, vshift));
        }
        const auto* bip = reinterpret_cast<const tensorplay::BFloat16*>(ip);
        auto* bop = reinterpret_cast<tensorplay::BFloat16*>(op);
        for (; s < spatial; ++s) {
            bop[s] = static_cast<tensorplay::BFloat16>(static_cast<float>(bip[s]) * scale + shift);
        }
    }
}

__attribute__((target("avx2,fma"), always_inline))
static inline void gn_bf16_store8_avx2(uint16_t* dst, __m256 v) {
    const __m256i u = _mm256_castps_si256(v);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    const __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));
    const __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7F800000));
    const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    const __m256i nan_val = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(0x0040));
    const __m256i res = _mm256_blendv_epi8(rounded, nan_val, is_nan);
    const __m128i lo = _mm256_castsi256_si128(res);
    const __m128i hi = _mm256_extracti128_si256(res, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packus_epi32(lo, hi));
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void gn_stats_f16_avx2(const uint16_t* __restrict__ x, int64_t n,
                              float eps, float* mean_out, float* rstd_out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i)));
        const __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 8)));
        s0 = _mm256_add_ps(s0, v0);
        s1 = _mm256_add_ps(s1, v1);
        q0 = _mm256_fmadd_ps(v0, v0, q0);
        q1 = _mm256_fmadd_ps(v1, v1, q1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i)));
        s0 = _mm256_add_ps(s0, v0);
        q0 = _mm256_fmadd_ps(v0, v0, q0);
    }
    float sum = ln_hsum256_ps(_mm256_add_ps(s0, s1));
    float sq = ln_hsum256_ps(_mm256_add_ps(q0, q1));
    const auto* hx = reinterpret_cast<const tensorplay::Half*>(x);
    for (; i < n; ++i) {
        const float v = static_cast<float>(hx[i]);
        sum += v;
        sq += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float raw_var = sq * inv_n - mean * mean;
    const float var = (raw_var < 0.0f) ? 0.0f : raw_var;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void gn_apply_f16_avx2(const uint16_t* __restrict__ in,
                              uint16_t* __restrict__ out,
                              int64_t channels, int64_t spatial,
                              float mean, float rstd,
                              const tensorplay::Half* w,
                              const tensorplay::Half* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = w ? static_cast<float>(w[c]) : 1.0f;
        const float bc = b ? static_cast<float>(b[c]) : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const __m256 vscale = _mm256_set1_ps(scale);
        const __m256 vshift = _mm256_set1_ps(shift);
        const uint16_t* ip = in + c * spatial;
        uint16_t* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 16 <= spatial; s += 16) {
            const __m256 y0 = _mm256_fmadd_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ip + s))),
                vscale, vshift);
            const __m256 y1 = _mm256_fmadd_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ip + s + 8))),
                vscale, vshift);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(op + s),
                             _mm256_cvtps_ph(y0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(op + s + 8),
                             _mm256_cvtps_ph(y1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        for (; s + 8 <= spatial; s += 8) {
            const __m256 y0 = _mm256_fmadd_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ip + s))),
                vscale, vshift);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(op + s),
                             _mm256_cvtps_ph(y0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        const auto* hip = reinterpret_cast<const tensorplay::Half*>(ip);
        auto* hop = reinterpret_cast<tensorplay::Half*>(op);
        for (; s < spatial; ++s) {
            hop[s] = static_cast<tensorplay::Half>(static_cast<float>(hip[s]) * scale + shift);
        }
    }
}

__attribute__((target("avx2,fma"), noinline))
static void gn_stats_bf16_avx2(const uint16_t* __restrict__ x, int64_t n,
                               float eps, float* mean_out, float* rstd_out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 v0 = ln_bf16_load8(x + i);
        const __m256 v1 = ln_bf16_load8(x + i + 8);
        s0 = _mm256_add_ps(s0, v0);
        s1 = _mm256_add_ps(s1, v1);
        q0 = _mm256_fmadd_ps(v0, v0, q0);
        q1 = _mm256_fmadd_ps(v1, v1, q1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 v0 = ln_bf16_load8(x + i);
        s0 = _mm256_add_ps(s0, v0);
        q0 = _mm256_fmadd_ps(v0, v0, q0);
    }
    float sum = ln_hsum256_ps(_mm256_add_ps(s0, s1));
    float sq = ln_hsum256_ps(_mm256_add_ps(q0, q1));
    const auto* bx = reinterpret_cast<const tensorplay::BFloat16*>(x);
    for (; i < n; ++i) {
        const float v = static_cast<float>(bx[i]);
        sum += v;
        sq += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float raw_var = sq * inv_n - mean * mean;
    const float var = (raw_var < 0.0f) ? 0.0f : raw_var;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

__attribute__((target("avx2,fma"), noinline))
static void gn_apply_bf16_avx2(const uint16_t* __restrict__ in,
                               uint16_t* __restrict__ out,
                               int64_t channels, int64_t spatial,
                               float mean, float rstd,
                               const tensorplay::BFloat16* w,
                               const tensorplay::BFloat16* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = w ? static_cast<float>(w[c]) : 1.0f;
        const float bc = b ? static_cast<float>(b[c]) : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const __m256 vscale = _mm256_set1_ps(scale);
        const __m256 vshift = _mm256_set1_ps(shift);
        const uint16_t* ip = in + c * spatial;
        uint16_t* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 16 <= spatial; s += 16) {
            gn_bf16_store8_avx2(op + s, _mm256_fmadd_ps(ln_bf16_load8(ip + s), vscale, vshift));
            gn_bf16_store8_avx2(op + s + 8, _mm256_fmadd_ps(ln_bf16_load8(ip + s + 8), vscale, vshift));
        }
        for (; s + 8 <= spatial; s += 8) {
            gn_bf16_store8_avx2(op + s, _mm256_fmadd_ps(ln_bf16_load8(ip + s), vscale, vshift));
        }
        const auto* bip = reinterpret_cast<const tensorplay::BFloat16*>(ip);
        auto* bop = reinterpret_cast<tensorplay::BFloat16*>(op);
        for (; s < spatial; ++s) {
            bop[s] = static_cast<tensorplay::BFloat16>(static_cast<float>(bip[s]) * scale + shift);
        }
    }
}
#elif defined(__aarch64__)
static inline void gn_neon_bf16_store4(uint16_t* dst, float32x4_t v) {
    const uint32x4_t u = vreinterpretq_u32_f32(v);
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFF), lsb);
    const uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7FFFFFFF));
    const uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000));
    const uint32x4_t rounded = vshrq_n_u32(vaddq_u32(u, bias), 16);
    const uint32x4_t nan_val = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040));
    vst1_u16(dst, vmovn_u32(vbslq_u32(is_nan, nan_val, rounded)));
}

static void gn_stats_f16_neon(const uint16_t* __restrict__ x, int64_t n,
                              float eps, float* mean_out, float* rstd_out) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    float32x4_t q0 = s0, q1 = s0, q2 = s0, q3 = s0;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i)));
        const float32x4_t v1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i + 4)));
        const float32x4_t v2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i + 8)));
        const float32x4_t v3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i + 12)));
        s0 = vaddq_f32(s0, v0); q0 = vfmaq_f32(q0, v0, v0);
        s1 = vaddq_f32(s1, v1); q1 = vfmaq_f32(q1, v1, v1);
        s2 = vaddq_f32(s2, v2); q2 = vfmaq_f32(q2, v2, v2);
        s3 = vaddq_f32(s3, v3); q3 = vfmaq_f32(q3, v3, v3);
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i)));
        s0 = vaddq_f32(s0, v0);
        q0 = vfmaq_f32(q0, v0, v0);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    float sq = vaddvq_f32(vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3)));
    const auto* hx = reinterpret_cast<const tensorplay::Half*>(x);
    for (; i < n; ++i) {
        const float v = static_cast<float>(hx[i]);
        sum += v;
        sq += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float raw_var = sq * inv_n - mean * mean;
    const float var = (raw_var < 0.0f) ? 0.0f : raw_var;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

static void gn_apply_f16_neon(const uint16_t* __restrict__ in,
                              uint16_t* __restrict__ out,
                              int64_t channels, int64_t spatial,
                              float mean, float rstd,
                              const tensorplay::Half* w,
                              const tensorplay::Half* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = w ? static_cast<float>(w[c]) : 1.0f;
        const float bc = b ? static_cast<float>(b[c]) : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const float32x4_t vscale = vdupq_n_f32(scale);
        const float32x4_t vshift = vdupq_n_f32(shift);
        const uint16_t* ip = in + c * spatial;
        uint16_t* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 8 <= spatial; s += 8) {
            const float32x4_t y0 = vfmaq_f32(vshift, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(ip + s))), vscale);
            const float32x4_t y1 = vfmaq_f32(vshift, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(ip + s + 4))), vscale);
            vst1_u16(op + s,     vreinterpret_u16_f16(vcvt_f16_f32(y0)));
            vst1_u16(op + s + 4, vreinterpret_u16_f16(vcvt_f16_f32(y1)));
        }
        for (; s + 4 <= spatial; s += 4) {
            const float32x4_t y0 = vfmaq_f32(vshift, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(ip + s))), vscale);
            vst1_u16(op + s, vreinterpret_u16_f16(vcvt_f16_f32(y0)));
        }
        const auto* hip = reinterpret_cast<const tensorplay::Half*>(ip);
        auto* hop = reinterpret_cast<tensorplay::Half*>(op);
        for (; s < spatial; ++s) {
            hop[s] = static_cast<tensorplay::Half>(static_cast<float>(hip[s]) * scale + shift);
        }
    }
}

static void gn_stats_bf16_neon(const uint16_t* __restrict__ x, int64_t n,
                               float eps, float* mean_out, float* rstd_out) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    float32x4_t q0 = s0, q1 = s0, q2 = s0, q3 = s0;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = ln_neon_bf16_load4(x + i);
        const float32x4_t v1 = ln_neon_bf16_load4(x + i + 4);
        const float32x4_t v2 = ln_neon_bf16_load4(x + i + 8);
        const float32x4_t v3 = ln_neon_bf16_load4(x + i + 12);
        s0 = vaddq_f32(s0, v0); q0 = vfmaq_f32(q0, v0, v0);
        s1 = vaddq_f32(s1, v1); q1 = vfmaq_f32(q1, v1, v1);
        s2 = vaddq_f32(s2, v2); q2 = vfmaq_f32(q2, v2, v2);
        s3 = vaddq_f32(s3, v3); q3 = vfmaq_f32(q3, v3, v3);
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v0 = ln_neon_bf16_load4(x + i);
        s0 = vaddq_f32(s0, v0);
        q0 = vfmaq_f32(q0, v0, v0);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    float sq = vaddvq_f32(vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3)));
    const auto* bx = reinterpret_cast<const tensorplay::BFloat16*>(x);
    for (; i < n; ++i) {
        const float v = static_cast<float>(bx[i]);
        sum += v;
        sq += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float raw_var = sq * inv_n - mean * mean;
    const float var = (raw_var < 0.0f) ? 0.0f : raw_var;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

static void gn_apply_bf16_neon(const uint16_t* __restrict__ in,
                               uint16_t* __restrict__ out,
                               int64_t channels, int64_t spatial,
                               float mean, float rstd,
                               const tensorplay::BFloat16* w,
                               const tensorplay::BFloat16* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = w ? static_cast<float>(w[c]) : 1.0f;
        const float bc = b ? static_cast<float>(b[c]) : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const float32x4_t vscale = vdupq_n_f32(scale);
        const float32x4_t vshift = vdupq_n_f32(shift);
        const uint16_t* ip = in + c * spatial;
        uint16_t* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 8 <= spatial; s += 8) {
            gn_neon_bf16_store4(op + s,     vfmaq_f32(vshift, ln_neon_bf16_load4(ip + s), vscale));
            gn_neon_bf16_store4(op + s + 4, vfmaq_f32(vshift, ln_neon_bf16_load4(ip + s + 4), vscale));
        }
        for (; s + 4 <= spatial; s += 4) {
            gn_neon_bf16_store4(op + s, vfmaq_f32(vshift, ln_neon_bf16_load4(ip + s), vscale));
        }
        const auto* bip = reinterpret_cast<const tensorplay::BFloat16*>(ip);
        auto* bop = reinterpret_cast<tensorplay::BFloat16*>(op);
        for (; s < spatial; ++s) {
            bop[s] = static_cast<tensorplay::BFloat16>(static_cast<float>(bip[s]) * scale + shift);
        }
    }
}
#endif

template <typename LowT>
static void gn_stats_lowp_scalar(const LowT* __restrict__ x, int64_t n,
                                 float eps, float* mean_out, float* rstd_out) {
    float sum = 0.0f, sq = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float v = static_cast<float>(x[i]);
        sum += v;
        sq += v * v;
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float raw_var = sq * inv_n - mean * mean;
    const float var = (raw_var < 0.0f) ? 0.0f : raw_var;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

template <typename LowT>
static void gn_apply_lowp_scalar(const LowT* __restrict__ in,
                                 LowT* __restrict__ out,
                                 int64_t channels, int64_t spatial,
                                 float mean, float rstd,
                                 const LowT* w, const LowT* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = w ? static_cast<float>(w[c]) : 1.0f;
        const float bc = b ? static_cast<float>(b[c]) : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const LowT* ip = in + c * spatial;
        LowT* op = out + c * spatial;
        for (int64_t s = 0; s < spatial; ++s) {
            op[s] = static_cast<LowT>(static_cast<float>(ip[s]) * scale + shift);
        }
    }
}

}  // namespace

static Tensor group_norm_cpu_impl(
        const Tensor& input, int64_t num_groups,
        const std::optional<Tensor>& weight_opt,
        const std::optional<Tensor>& bias_opt, double eps,
        Tensor* mean_out, Tensor* rstd_out) {
    
    // input: (N, C, *)
    if (input.dim() < 2) TP_THROW(RuntimeError, "group_norm requires at least 2 dims");
    
    int64_t N = input.size(0);
    int64_t C = input.size(1);
    
    if (num_groups <= 0)
        TP_THROW(RuntimeError, "group_norm: num_groups must be positive");
    if (C <= 0)
        TP_THROW(RuntimeError, "group_norm: num_channels must be positive");
    if (C % num_groups != 0) TP_THROW(RuntimeError, "group_norm: num_channels must be divisible by num_groups");
    
    int64_t channels_per_group = C / num_groups;
    int64_t spatial_size = 1;
    for (int64_t dim = 2; dim < input.dim(); ++dim) {
        spatial_size *= input.size(dim);
    }
    if (spatial_size <= 0)
        TP_THROW(RuntimeError, "group_norm: spatial dimensions must be positive");
    
    // Effectively we reshape (N, G, C/G, *) and normalize over (C/G, *)
    // inner_size = (C/G) * spatial_size
    int64_t inner_size = channels_per_group * spatial_size;
    
    if (N > 0 && gn_use_nhwc(input, N)) {
        // A channels-last activation is normalized where it lies and the
        // result keeps its order.
        const float* w_nhwc = (weight_opt.has_value() && weight_opt->defined()) ? weight_opt->data_ptr<float>() : nullptr;
        const float* b_nhwc = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<float>() : nullptr;
        return gn_group_norm_nhwc(input, num_groups, w_nhwc, b_nhwc,
                                  static_cast<float>(eps), mean_out, rstd_out);
    }

    Tensor input_c = input.contiguous();
    Tensor out = Tensor::empty_like(input_c);
    if (N == 0) return out;
    
    if (input.dtype() == DType::Float32) {
        float* out_ptr = out.data_ptr<float>();
        const float* in_ptr = input_c.data_ptr<float>();
        const float* w_ptr = (weight_opt.has_value() && weight_opt->defined()) ? weight_opt->data_ptr<float>() : nullptr;
        const float* b_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<float>() : nullptr;

        const int64_t group_rows = N * num_groups;
        const int64_t row_grain = std::max<int64_t>(
            1, tensorplay::parallel::GRAIN_SIZE / std::max<int64_t>(inner_size, 1));
        const bool gn_stream = inner_size >= 16384;
        tensorplay::parallel::parallel_for(0, group_rows, row_grain,
            [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int64_t n = row / num_groups;
                const int64_t g = row % num_groups;
                const int64_t c_start = g * channels_per_group;
                const int64_t offset = n * C * spatial_size + c_start * spatial_size;
                const float* group = in_ptr + offset;
                float* group_out = out_ptr + offset;
                float mean;
                float inv_std;
                norm_row::stats_f32(group, inner_size, static_cast<float>(eps),
                                    &mean, &inv_std);
                if (mean_out) normalization_stats_write(*mean_out, row, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                if (w_ptr && b_ptr) {
                    norm_row::apply_group_f32<true, true>(
                        group, group_out, channels_per_group, spatial_size,
                        mean, inv_std, w_ptr + c_start, b_ptr + c_start, gn_stream);
                } else if (w_ptr) {
                    norm_row::apply_group_f32<true, false>(
                        group, group_out, channels_per_group, spatial_size,
                        mean, inv_std, w_ptr + c_start, nullptr, gn_stream);
                } else if (b_ptr) {
                    norm_row::apply_group_f32<false, true>(
                        group, group_out, channels_per_group, spatial_size,
                        mean, inv_std, nullptr, b_ptr + c_start, gn_stream);
                } else {
                    norm_row::apply_group_f32<false, false>(
                        group, group_out, channels_per_group, spatial_size,
                        mean, inv_std, nullptr, nullptr, gn_stream);
                }
            }
        });
    } else if (input.dtype() == DType::Float16) {
        const std::optional<Tensor> w_dense = dense_affine(weight_opt);
        const std::optional<Tensor> b_dense = dense_affine(bias_opt);
        const tensorplay::Half* in_ptr = input_c.data_ptr<tensorplay::Half>();
        tensorplay::Half* out_ptr = out.data_ptr<tensorplay::Half>();
        const tensorplay::Half* w_ptr = (w_dense.has_value() && w_dense->defined())
            ? w_dense->data_ptr<tensorplay::Half>() : nullptr;
        const tensorplay::Half* b_ptr = (b_dense.has_value() && b_dense->defined())
            ? b_dense->data_ptr<tensorplay::Half>() : nullptr;
        const auto* in_u16 = reinterpret_cast<const uint16_t*>(in_ptr);
        auto* out_u16 = reinterpret_cast<uint16_t*>(out_ptr);
        const float feps = static_cast<float>(eps);
        const int64_t group_rows = N * num_groups;
        const int64_t row_grain = std::max<int64_t>(
            1, tensorplay::parallel::GRAIN_SIZE / std::max<int64_t>(inner_size, 1));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_avx512 = gn_has_avx512f();
        const bool use_avx2 = !use_avx512 && gn_has_avx2_fma_f16c();
#endif
        tensorplay::parallel::parallel_for(0, group_rows, row_grain,
            [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int64_t n = row / num_groups;
                const int64_t g = row % num_groups;
                const int64_t c_start = g * channels_per_group;
                const int64_t offset = n * C * spatial_size + c_start * spatial_size;
                float mean = 0.0f, inv_std = 0.0f;
                const tensorplay::Half* wc = w_ptr ? (w_ptr + c_start) : nullptr;
                const tensorplay::Half* bc = b_ptr ? (b_ptr + c_start) : nullptr;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (use_avx512) {
                    gn_stats_f16_avx512(in_u16 + offset, inner_size, feps, &mean, &inv_std);
                    if (mean_out) normalization_stats_write(*mean_out, row, mean);
                    if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                    gn_apply_f16_avx512(in_u16 + offset, out_u16 + offset,
                                        channels_per_group, spatial_size,
                                        mean, inv_std, wc, bc);
                    continue;
                }
                if (use_avx2) {
                    gn_stats_f16_avx2(in_u16 + offset, inner_size, feps, &mean, &inv_std);
                    if (mean_out) normalization_stats_write(*mean_out, row, mean);
                    if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                    gn_apply_f16_avx2(in_u16 + offset, out_u16 + offset,
                                      channels_per_group, spatial_size,
                                      mean, inv_std, wc, bc);
                    continue;
                }
#elif defined(__aarch64__)
                gn_stats_f16_neon(in_u16 + offset, inner_size, feps, &mean, &inv_std);
                if (mean_out) normalization_stats_write(*mean_out, row, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                gn_apply_f16_neon(in_u16 + offset, out_u16 + offset,
                                  channels_per_group, spatial_size,
                                  mean, inv_std, wc, bc);
                continue;
#endif
                (void)in_u16; (void)out_u16;
                gn_stats_lowp_scalar(in_ptr + offset, inner_size, feps, &mean, &inv_std);
                if (mean_out) normalization_stats_write(*mean_out, row, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                gn_apply_lowp_scalar(in_ptr + offset, out_ptr + offset,
                                     channels_per_group, spatial_size,
                                     mean, inv_std, wc, bc);
            }
        });
    } else if (input.dtype() == DType::BFloat16) {
        const std::optional<Tensor> w_dense = dense_affine(weight_opt);
        const std::optional<Tensor> b_dense = dense_affine(bias_opt);
        const tensorplay::BFloat16* in_ptr = input_c.data_ptr<tensorplay::BFloat16>();
        tensorplay::BFloat16* out_ptr = out.data_ptr<tensorplay::BFloat16>();
        const tensorplay::BFloat16* w_ptr = (w_dense.has_value() && w_dense->defined())
            ? w_dense->data_ptr<tensorplay::BFloat16>() : nullptr;
        const tensorplay::BFloat16* b_ptr = (b_dense.has_value() && b_dense->defined())
            ? b_dense->data_ptr<tensorplay::BFloat16>() : nullptr;
        const auto* in_u16 = reinterpret_cast<const uint16_t*>(in_ptr);
        auto* out_u16 = reinterpret_cast<uint16_t*>(out_ptr);
        const float feps = static_cast<float>(eps);
        const int64_t group_rows = N * num_groups;
        const int64_t row_grain = std::max<int64_t>(
            1, tensorplay::parallel::GRAIN_SIZE / std::max<int64_t>(inner_size, 1));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_avx512 = gn_has_avx512f();
        const bool use_avx2 = !use_avx512 && gn_has_avx2_fma();
#endif
        tensorplay::parallel::parallel_for(0, group_rows, row_grain,
            [&](int64_t rb, int64_t re) {
            for (int64_t row = rb; row < re; ++row) {
                const int64_t n = row / num_groups;
                const int64_t g = row % num_groups;
                const int64_t c_start = g * channels_per_group;
                const int64_t offset = n * C * spatial_size + c_start * spatial_size;
                float mean = 0.0f, inv_std = 0.0f;
                const tensorplay::BFloat16* wc = w_ptr ? (w_ptr + c_start) : nullptr;
                const tensorplay::BFloat16* bc = b_ptr ? (b_ptr + c_start) : nullptr;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (use_avx512) {
                    gn_stats_bf16_avx512(in_u16 + offset, inner_size, feps, &mean, &inv_std);
                    if (mean_out) normalization_stats_write(*mean_out, row, mean);
                    if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                    gn_apply_bf16_avx512(in_u16 + offset, out_u16 + offset,
                                         channels_per_group, spatial_size,
                                         mean, inv_std, wc, bc);
                    continue;
                }
                if (use_avx2) {
                    gn_stats_bf16_avx2(in_u16 + offset, inner_size, feps, &mean, &inv_std);
                    if (mean_out) normalization_stats_write(*mean_out, row, mean);
                    if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                    gn_apply_bf16_avx2(in_u16 + offset, out_u16 + offset,
                                       channels_per_group, spatial_size,
                                       mean, inv_std, wc, bc);
                    continue;
                }
#elif defined(__aarch64__)
                gn_stats_bf16_neon(in_u16 + offset, inner_size, feps, &mean, &inv_std);
                if (mean_out) normalization_stats_write(*mean_out, row, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                gn_apply_bf16_neon(in_u16 + offset, out_u16 + offset,
                                   channels_per_group, spatial_size,
                                   mean, inv_std, wc, bc);
                continue;
#endif
                (void)in_u16; (void)out_u16;
                gn_stats_lowp_scalar(in_ptr + offset, inner_size, feps, &mean, &inv_std);
                if (mean_out) normalization_stats_write(*mean_out, row, mean);
                if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
                gn_apply_lowp_scalar(in_ptr + offset, out_ptr + offset,
                                     channels_per_group, spatial_size,
                                     mean, inv_std, wc, bc);
            }
        });
    } else if (input.dtype() == DType::Float64) {
        double* out_ptr = out.data_ptr<double>();
        const double* in_ptr = input_c.data_ptr<double>();
        const double* w_ptr = (weight_opt.has_value() && weight_opt->defined()) ? weight_opt->data_ptr<double>() : nullptr;
        const double* b_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr<double>() : nullptr;
        for (int64_t row = 0; row < N * num_groups; ++row) {
            const int64_t c_start = (row % num_groups) * channels_per_group;
            const int64_t offset = (row / num_groups) * C * spatial_size + c_start * spatial_size;
            const double* group = in_ptr + offset;
            double* group_out = out_ptr + offset;
            double sum = 0.0, sq_sum = 0.0;
            for (int64_t i = 0; i < inner_size; ++i) {
                sum += group[i];
                sq_sum += group[i] * group[i];
            }
            const double mean = sum / inner_size;
            const double inv_std = 1.0 / std::sqrt(sq_sum / inner_size - mean * mean + eps);
            if (mean_out) normalization_stats_write(*mean_out, row, mean);
            if (rstd_out) normalization_stats_write(*rstd_out, row, inv_std);
            for (int64_t c = 0; c < channels_per_group; ++c) {
                const double w = w_ptr ? w_ptr[c_start + c] : 1.0;
                const double b = b_ptr ? b_ptr[c_start + c] : 0.0;
                for (int64_t s = 0; s < spatial_size; ++s)
                    group_out[c * spatial_size + s] =
                        (group[c * spatial_size + s] - mean) * inv_std * w + b;
            }
        }
    } else {
        TP_THROW(NotImplementedError, "group_norm only supports Float32/Float64/Float16/BFloat16");
    }
    
    return out;
}

Tensor group_norm_cpu(const Tensor& input, int64_t num_groups,
                      const std::optional<Tensor>& weight_opt,
                      const std::optional<Tensor>& bias_opt, double eps) {
    return group_norm_cpu_impl(input, num_groups, weight_opt, bias_opt, eps,
                               nullptr, nullptr);
}

// ============================================================================
// Backward for LayerNorm
// Rows are independent: statistics are recomputed per row, per-row reduction
// terms are computed in the same pass that accumulates the dgamma/dbeta
// partials, and grad_input is applied in a second streaming pass.  Parallel
// over rows with per-thread dgamma/dbeta buffers reduced at the end.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template <bool HasWeight, bool HasGW, bool HasGB>
__attribute__((target("avx2,fma")))
static void ln_bwd_stats_and_params_f32_avx2(
        const float* __restrict__ dy, const float* __restrict__ x,
        const float* __restrict__ w, int64_t n, float mean, float inv_std,
        float* __restrict__ gw, float* __restrict__ gb,
        float* s_dy_out, float* s_dy_xhat_out) {
    const __m256 vmean = _mm256_set1_ps(mean);
    const __m256 vinv = _mm256_set1_ps(inv_std);
    __m256 vs_dy = _mm256_setzero_ps();
    __m256 vs_xh = _mm256_setzero_ps();
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256 vdy = _mm256_loadu_ps(dy + j);
        const __m256 vx = _mm256_loadu_ps(x + j);
        const __m256 vxh = _mm256_mul_ps(_mm256_sub_ps(vx, vmean), vinv);
        if constexpr (HasGW) {
            const __m256 vgw = _mm256_loadu_ps(gw + j);
            _mm256_storeu_ps(gw + j, _mm256_fmadd_ps(vdy, vxh, vgw));
        }
        if constexpr (HasGB) {
            const __m256 vgb = _mm256_loadu_ps(gb + j);
            _mm256_storeu_ps(gb + j, _mm256_add_ps(vgb, vdy));
        }
        const __m256 vde = HasWeight
            ? _mm256_mul_ps(vdy, _mm256_loadu_ps(w + j))
            : vdy;
        vs_dy = _mm256_add_ps(vs_dy, vde);
        vs_xh = _mm256_fmadd_ps(vde, vxh, vs_xh);
    }
    alignas(32) float b_dy[8], b_xh[8];
    _mm256_store_ps(b_dy, vs_dy);
    _mm256_store_ps(b_xh, vs_xh);
    float s_dy = b_dy[0] + b_dy[1] + b_dy[2] + b_dy[3] +
                 b_dy[4] + b_dy[5] + b_dy[6] + b_dy[7];
    float s_xh = b_xh[0] + b_xh[1] + b_xh[2] + b_xh[3] +
                 b_xh[4] + b_xh[5] + b_xh[6] + b_xh[7];
    for (; j < n; ++j) {
        const float d = dy[j];
        const float xh = (x[j] - mean) * inv_std;
        if constexpr (HasGW) gw[j] += d * xh;
        if constexpr (HasGB) gb[j] += d;
        const float de = HasWeight ? d * w[j] : d;
        s_dy += de;
        s_xh += de * xh;
    }
    *s_dy_out = s_dy;
    *s_dy_xhat_out = s_xh;
}

static inline void ln_bwd_stats_and_params_f32(
        const float* dy, const float* x, const float* w, int64_t n,
        float mean, float inv_std, float* gw, float* gb,
        float* s_dy_out, float* s_dy_xhat_out) {
    if (w) {
        if (gw && gb) {
            ln_bwd_stats_and_params_f32_avx2<true, true, true>(
                dy, x, w, n, mean, inv_std, gw, gb, s_dy_out, s_dy_xhat_out);
        } else if (gw) {
            ln_bwd_stats_and_params_f32_avx2<true, true, false>(
                dy, x, w, n, mean, inv_std, gw, gb, s_dy_out, s_dy_xhat_out);
        } else if (gb) {
            ln_bwd_stats_and_params_f32_avx2<true, false, true>(
                dy, x, w, n, mean, inv_std, gw, gb, s_dy_out, s_dy_xhat_out);
        } else {
            ln_bwd_stats_and_params_f32_avx2<true, false, false>(
                dy, x, w, n, mean, inv_std, gw, gb, s_dy_out, s_dy_xhat_out);
        }
    } else {
        if (gw && gb) {
            ln_bwd_stats_and_params_f32_avx2<false, true, true>(
                dy, x, w, n, mean, inv_std, gw, gb, s_dy_out, s_dy_xhat_out);
        } else if (gw) {
            ln_bwd_stats_and_params_f32_avx2<false, true, false>(
                dy, x, w, n, mean, inv_std, gw, gb, s_dy_out, s_dy_xhat_out);
        } else if (gb) {
            ln_bwd_stats_and_params_f32_avx2<false, false, true>(
                dy, x, w, n, mean, inv_std, gw, gb, s_dy_out, s_dy_xhat_out);
        } else {
            ln_bwd_stats_and_params_f32_avx2<false, false, false>(
                dy, x, w, n, mean, inv_std, gw, gb, s_dy_out, s_dy_xhat_out);
        }
    }
}
#endif

template <typename T>
static std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_cpu_typed(
        const Tensor& grad_output, const Tensor& input,
        const std::vector<int64_t>& normalized_shape,
        const std::optional<Tensor>& weight_opt,
        const std::optional<Tensor>& bias_opt,
        double eps, const Tensor* mean_opt, const Tensor* rstd_opt,
        const std::vector<bool>* output_mask) {

    int64_t norm_ndim = normalized_shape.size();
    int64_t input_ndim = input.dim();
    int64_t inner_size = 1;
    for (auto s : normalized_shape) inner_size *= s;
    int64_t outer_size = inner_size == 0 ? 0 : input.numel() / inner_size;

    if ((mean_opt || rstd_opt) && inner_size != 0) {
        if (!mean_opt || !rstd_opt || !mean_opt->defined() ||
            !rstd_opt->defined() || mean_opt->numel() != outer_size ||
            rstd_opt->numel() != outer_size) {
            TP_THROW(RuntimeError,
                     "layer_norm_backward: saved statistics have an invalid shape");
        }
    }

    const bool has_weight = weight_opt.has_value() && weight_opt->defined();
    const bool has_bias = bias_opt.has_value() && bias_opt->defined();
    const bool want_input = output_mask == nullptr || output_mask->empty() ||
        (output_mask->size() > 0 && (*output_mask)[0]);
    const bool want_weight = has_weight &&
        (output_mask == nullptr || output_mask->size() <= 1 || (*output_mask)[1]);
    const bool want_bias = output_mask == nullptr
        ? has_bias
        : (output_mask->size() > 2 && (*output_mask)[2]);

    Tensor grad_input = want_input ? Tensor::empty_like(input) : Tensor();
    Tensor grad_weight;
    Tensor grad_bias;

    if (want_weight) grad_weight = Tensor::empty_like(*weight_opt);
    if (want_bias) {
        if (has_bias) grad_bias = Tensor::empty_like(*bias_opt);
        else grad_bias = Tensor::empty({inner_size}, input.dtype(), input.device());
    }

    T* grad_in_ptr = grad_input.defined() ? grad_input.data_ptr<T>() : nullptr;
    const T* grad_out_ptr = grad_output.data_ptr<T>();
    const T* in_ptr = input.data_ptr<T>();

    T* gw_ptr = (grad_weight.defined()) ? grad_weight.data_ptr<T>() : nullptr;
    T* gb_ptr = (grad_bias.defined()) ? grad_bias.data_ptr<T>() : nullptr;
    const T* w_ptr = (weight_opt.has_value() && weight_opt->defined()) ? weight_opt->data_ptr<T>() : nullptr;

    // Pad per-thread dgamma/dbeta partials to cache-line multiples to avoid
    // false sharing across threads when inner_size is small.
    const int th = tensorplay::parallel::get_num_threads();
    const size_t pad_align = std::max<size_t>(1, 64 / sizeof(T));
    const size_t partial_stride =
        ((static_cast<size_t>(inner_size) + pad_align - 1) / pad_align) * pad_align;
    std::vector<T> gw_buf, gb_buf;
    if (gw_ptr) gw_buf.assign(static_cast<size_t>(th) * partial_stride, T(0));
    if (gb_ptr) gb_buf.assign(static_cast<size_t>(th) * partial_stride, T(0));

    const T Teps = static_cast<T>(eps);
    const bool is_f32 = std::is_same_v<T, float>;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_fused_avx2 = is_f32 && inner_size >= 8 && norm_row::avx2_ok();
#else
    const bool use_fused_avx2 = false;
#endif
    const int64_t total_elems = outer_size * inner_size;
    int64_t row_grain = std::max<int64_t>(
        1, tensorplay::parallel::GRAIN_SIZE / std::max<int64_t>(inner_size, 1));
    if (th > 1 && total_elems >= 32768) {
        row_grain = std::max<int64_t>(1, outer_size / (static_cast<int64_t>(th) * 4));
    }

    tensorplay::parallel::parallel_for(0, outer_size, row_grain, [&](int64_t rb, int64_t re) {
        const size_t tid = static_cast<size_t>(tensorplay::parallel::get_thread_num());
        T* gw_row = gw_ptr ? gw_buf.data() + tid * partial_stride : nullptr;
        T* gb_row = gb_ptr ? gb_buf.data() + tid * partial_stride : nullptr;

        for (int64_t i = rb; i < re; ++i) {
            int64_t offset = i * inner_size;

            // 1. Native backward consumes the forward moments.  The public
            // helper computes them here because its spelling has no moments.
            T mean, inv_std;
            if (mean_opt) {
                mean = static_cast<T>(normalization_stats_read(*mean_opt, i));
                inv_std = static_cast<T>(normalization_stats_read(*rstd_opt, i));
            } else {
#if defined(__x86_64__)
            if (is_f32) {
                norm_row::stats_f32(reinterpret_cast<const float*>(in_ptr + offset), inner_size, static_cast<float>(eps),
                                    reinterpret_cast<float*>(&mean),
                                    reinterpret_cast<float*>(&inv_std));
            } else
#endif
            {
                T sum = T(0);
                T sq_sum = T(0);
                for (int64_t j = 0; j < inner_size; ++j) {
                    T val = in_ptr[offset + j];
                    sum += val;
                    sq_sum += val * val;
                }
                mean = sum / inner_size;
                T var = (sq_sum / inner_size) - (mean * mean);
                inv_std = T(1) / std::sqrt(var + Teps);
            }
            }
            (void)Teps;

            // 2. Row reductions: s_dy = sum(dy*w), s_dy_xhat = sum(dy*w*x_hat)
            //    fused with per-thread dgamma/dbeta accumulation.
            T s_dy = T(0);
            T s_dy_x_hat = T(0);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (use_fused_avx2) {
                ln_bwd_stats_and_params_f32(
                    reinterpret_cast<const float*>(grad_out_ptr + offset),
                    reinterpret_cast<const float*>(in_ptr + offset),
                    reinterpret_cast<const float*>(w_ptr), inner_size,
                    reinterpret_cast<const float&>(mean),
                    reinterpret_cast<const float&>(inv_std),
                    reinterpret_cast<float*>(gw_row),
                    reinterpret_cast<float*>(gb_row),
                    reinterpret_cast<float*>(&s_dy),
                    reinterpret_cast<float*>(&s_dy_x_hat));
            } else
#endif
            {
                for (int64_t j = 0; j < inner_size; ++j) {
                    T dy = grad_out_ptr[offset + j];
                    T x = in_ptr[offset + j];
                    T x_hat = (x - mean) * inv_std;

                    if (gw_row) gw_row[j] += dy * x_hat;
                    if (gb_row) gb_row[j] += dy;

                    T gamma = (w_ptr) ? w_ptr[j] : T(1);
                    T dy_eff = dy * gamma;

                    s_dy += dy_eff;
                    s_dy_x_hat += dy_eff * x_hat;
                }
            }

            // 3. grad_input for this row.
            if (grad_in_ptr) {
            const T term1 = inv_std / inner_size;
            const T M = static_cast<T>(inner_size);
#if defined(__x86_64__)
            if (is_f32 && inner_size >= 16) {
                if (w_ptr) {
                    norm_row::ln_bwd_apply_f32<true>(
                        reinterpret_cast<const float*>(grad_out_ptr + offset),
                        reinterpret_cast<const float*>(in_ptr + offset),
                        reinterpret_cast<const float*>(w_ptr),
                        reinterpret_cast<float*>(grad_in_ptr + offset),
                        inner_size, reinterpret_cast<const float&>(mean),
                        reinterpret_cast<const float&>(inv_std),
                        reinterpret_cast<const float&>(term1),
                        reinterpret_cast<const float&>(M),
                        reinterpret_cast<const float&>(s_dy),
                        reinterpret_cast<const float&>(s_dy_x_hat));
                } else {
                    norm_row::ln_bwd_apply_f32<false>(
                        reinterpret_cast<const float*>(grad_out_ptr + offset),
                        reinterpret_cast<const float*>(in_ptr + offset), reinterpret_cast<const float*>(w_ptr),
                        reinterpret_cast<float*>(grad_in_ptr + offset),
                        inner_size, reinterpret_cast<const float&>(mean),
                        reinterpret_cast<const float&>(inv_std),
                        reinterpret_cast<const float&>(term1),
                        reinterpret_cast<const float&>(M),
                        reinterpret_cast<const float&>(s_dy),
                        reinterpret_cast<const float&>(s_dy_x_hat));
                }
                continue;
            }
#endif
            for (int64_t j = 0; j < inner_size; ++j) {
                T dy = grad_out_ptr[offset + j];
                T x = in_ptr[offset + j];
                T x_hat = (x - mean) * inv_std;
                T gamma = (w_ptr) ? w_ptr[j] : T(1);
                T dy_eff = dy * gamma;

                grad_in_ptr[offset + j] = term1 * (M * dy_eff - s_dy - x_hat * s_dy_x_hat);
            }
            }
        }
    });

    // Reduce per-thread partials; avoid thread-pool barrier overhead on small widths.
    auto reduce_partial = [&](T* dst, const std::vector<T>& buf) {
        if (inner_size * static_cast<int64_t>(th) < 32768) {
            for (int64_t j = 0; j < inner_size; ++j) {
                T acc = buf[static_cast<size_t>(j)];
                for (int t = 1; t < th; ++t) {
                    acc += buf[static_cast<size_t>(t) * partial_stride + static_cast<size_t>(j)];
                }
                dst[j] = acc;
            }
            return;
        }
        const int64_t grain = std::max<int64_t>(1, inner_size / (th * 4));
        tensorplay::parallel::parallel_for(0, inner_size, grain, [&](int64_t b, int64_t e) {
            for (int64_t j = b; j < e; ++j) {
                T acc = buf[static_cast<size_t>(j)];
                for (int t = 1; t < th; ++t) {
                    acc += buf[static_cast<size_t>(t) * partial_stride + static_cast<size_t>(j)];
                }
                dst[j] = acc;
            }
        });
    };
    if (gw_ptr) reduce_partial(gw_ptr, gw_buf);
    if (gb_ptr) reduce_partial(gb_ptr, gb_buf);

    return std::make_tuple(grad_input, grad_weight, grad_bias);
}

static std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_cpu_reduced(
        const Tensor& grad_output, const Tensor& input,
        const std::vector<int64_t>& normalized_shape,
        const std::optional<Tensor>& weight_opt,
        const std::optional<Tensor>& bias_opt,
        double eps, const Tensor* mean_opt, const Tensor* rstd_opt,
        const std::vector<bool>* output_mask) {
    // Reduced precision: promote to float32, reuse the typed kernel,
    const DType act_dt = input.dtype();
    Tensor in_f = input.to(DType::Float32);
    Tensor gy_f = grad_output.to(DType::Float32);
    const bool has_w = weight_opt.has_value() && weight_opt->defined();
    const bool has_b = bias_opt.has_value() && bias_opt->defined();
    std::optional<Tensor> w_f = has_w
        ? std::optional<Tensor>(weight_opt->to(DType::Float32)) : std::nullopt;
    std::optional<Tensor> b_f = has_b
        ? std::optional<Tensor>(bias_opt->to(DType::Float32)) : std::nullopt;
    auto g = layer_norm_backward_cpu_typed<float>(
        gy_f, in_f, normalized_shape, w_f, b_f, eps, mean_opt, rstd_opt,
        output_mask);
    return std::make_tuple(
        std::get<0>(g).to(act_dt),
        std::get<1>(g).defined()
            ? std::get<1>(g).to(has_w ? weight_opt->dtype() : act_dt)
            : std::get<1>(g),
        std::get<2>(g).defined()
            ? std::get<2>(g).to(has_b ? bias_opt->dtype() : act_dt)
            : std::get<2>(g));
}

std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_cpu(
                              const Tensor& grad_output_in, const Tensor& input_in,
                              const std::vector<int64_t>& normalized_shape,
                              const std::optional<Tensor>& weight_in,
                              const std::optional<Tensor>& bias_in, double eps) {
    const Tensor grad_output = dense_rows(grad_output_in);
    const Tensor input = dense_rows(input_in);
    const std::optional<Tensor> weight_opt = dense_affine(weight_in);
    const std::optional<Tensor> bias_opt = dense_affine(bias_in);
    switch (input.dtype()) {
        case DType::Float32:
            return layer_norm_backward_cpu_typed<float>(
                grad_output, input, normalized_shape, weight_opt, bias_opt, eps,
                nullptr, nullptr, nullptr);
        case DType::Float64:
            return layer_norm_backward_cpu_typed<double>(
                grad_output, input, normalized_shape, weight_opt, bias_opt, eps,
                nullptr, nullptr, nullptr);
        case DType::Float16:
        case DType::BFloat16:
            return layer_norm_backward_cpu_reduced(
                grad_output, input, normalized_shape, weight_opt, bias_opt, eps,
                nullptr, nullptr, nullptr);
        default:
            TP_THROW(NotImplementedError,
                     "layer_norm_backward only supports Float32/Float64/Float16/BFloat16");
    }
}

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_cpu(
        const Tensor& input, const std::vector<int64_t>& normalized_shape,
        const std::optional<Tensor>& weight_in,
        const std::optional<Tensor>& bias_in, double eps) {
    const std::optional<Tensor> weight_opt = dense_affine(weight_in);
    const std::optional<Tensor> bias_opt = dense_affine(bias_in);
    if (normalized_shape.empty())
        TP_THROW(RuntimeError, "native_layer_norm: normalized_shape must not be empty");
    auto stats_shape = static_cast<std::vector<int64_t>>(input.shape());
    if (normalized_shape.size() > stats_shape.size())
        TP_THROW(RuntimeError, "layer_norm: normalized_shape dim larger than input dim");
    std::fill(stats_shape.end() - normalized_shape.size(), stats_shape.end(), 1);
    const DType stats_dtype = normalization_stats_dtype(input.dtype());
    Tensor mean = Tensor::empty(stats_shape, stats_dtype, input.device());
    Tensor rstd = Tensor::empty(stats_shape, stats_dtype, input.device());
    Tensor out = layer_norm_cpu_impl(input, normalized_shape, weight_opt, bias_opt,
                                     eps, &mean, &rstd);
    if (mean.numel() != 0 && out.numel() == 0) {
        mean.fill_(0);
        rstd.fill_(std::numeric_limits<double>::quiet_NaN());
    }
    return std::make_tuple(out, mean, rstd);
}

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_backward_cpu(
        const Tensor& grad_output_in, const Tensor& input_in,
        const std::vector<int64_t>& normalized_shape, const Tensor& mean,
    const Tensor& rstd, const std::optional<Tensor>& weight_in,
        const std::optional<Tensor>& bias_in,
        const std::vector<bool>& output_mask) {
    const Tensor grad_output = dense_rows(grad_output_in);
    const Tensor input = dense_rows(input_in);
    const std::optional<Tensor> weight_opt = dense_affine(weight_in);
    const std::optional<Tensor> bias_opt = dense_affine(bias_in);
    switch (input.dtype()) {
        case DType::Float32:
            return layer_norm_backward_cpu_typed<float>(
                grad_output, input, normalized_shape, weight_opt, bias_opt, 0.0,
                &mean, &rstd, &output_mask);
        case DType::Float64:
            return layer_norm_backward_cpu_typed<double>(
                grad_output, input, normalized_shape, weight_opt, bias_opt, 0.0,
                &mean, &rstd, &output_mask);
        case DType::Float16:
        case DType::BFloat16:
            return layer_norm_backward_cpu_reduced(
                grad_output, input, normalized_shape, weight_opt, bias_opt, 0.0,
                &mean, &rstd, &output_mask);
        default:
            TP_THROW(NotImplementedError,
                     "native_layer_norm_backward only supports Float32/Float64/Float16/BFloat16");
    }
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_cpu(
        const Tensor& input, const std::optional<Tensor>& weight_opt,
        const std::optional<Tensor>& bias_opt, int64_t N, int64_t C,
        int64_t HxW, int64_t group, double eps) {
    TP_CHECK(N == input.size(0) && C == input.size(1),
             "native_group_norm: supplied dimensions do not match input");
    TP_CHECK(HxW > 0 && group > 0 && C > 0 && C % group == 0,
             "native_group_norm: invalid group dimensions");
    const DType stats_dtype = normalization_stats_dtype(input.dtype());
    Tensor mean = Tensor::empty({N, group}, stats_dtype, input.device());
    Tensor rstd = Tensor::empty({N, group}, stats_dtype, input.device());
    Tensor out = group_norm_cpu_impl(input, group, weight_opt, bias_opt, eps,
                                     &mean, &rstd);
    return std::make_tuple(out, mean, rstd);
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_backward_cpu(
        const Tensor& grad_out, const Tensor& input, const Tensor& mean,
        const Tensor& rstd, const std::optional<Tensor>& weight_opt,
        int64_t N, int64_t C, int64_t HxW, int64_t group,
        const std::vector<bool>& output_mask) {
    TP_CHECK(N == input.size(0) && C == input.size(1),
             "native_group_norm_backward: supplied dimensions do not match input");
    TP_CHECK(HxW > 0 && group > 0 && C > 0 && C % group == 0,
             "native_group_norm_backward: invalid group dimensions");
    return group_norm_backward_cpu_impl(
        grad_out, input, group, weight_opt, std::nullopt, 0.0, &mean, &rstd,
        &output_mask);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace {

inline bool rms_has_avx2_fma() {
    static const bool ok =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

inline bool rms_has_avx2_fma_f16c() {
    static const bool ok = __builtin_cpu_supports("avx2") &&
                           __builtin_cpu_supports("fma") &&
                           __builtin_cpu_supports("f16c");
    return ok;
}

__attribute__((target("avx2,fma"), always_inline))
static inline float hsum256_ps_rms(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 bf16_load8_to_f32(const uint16_t* p) {
    return _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256i f32_to_bf16_u32(__m256 v) {
    const __m256i u = _mm256_castps_si256(v);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb);
    const __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7FFFFFFF));
    const __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7F800000));
    const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    const __m256i nan_val = _mm256_or_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(0x0040));
    return _mm256_blendv_epi8(rounded, nan_val, is_nan);
}

__attribute__((target("avx2,fma"), always_inline))
static inline void bf16_store8_from_f32(uint16_t* dst, __m256 v) {
    const __m256i u = f32_to_bf16_u32(v);
    const __m128i lo = _mm256_castsi256_si128(u);
    const __m128i hi = _mm256_extracti128_si256(u, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_packus_epi32(lo, hi));
}

__attribute__((target("avx2,fma"), noinline))
static void rms_norm_f32_row_avx2(const float* __restrict__ r,
                                  const float* __restrict__ w,
                                  float* __restrict__ o,
                                  int64_t n, float eps) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m256 v0 = _mm256_loadu_ps(r + j);
        const __m256 v1 = _mm256_loadu_ps(r + j + 8);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    float acc = hsum256_ps_rms(_mm256_add_ps(acc0, acc1));
    for (; j < n; ++j) acc += r[j] * r[j];
    const float inv = 1.0f / std::sqrt(acc / static_cast<float>(n) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    j = 0;
    if (w != nullptr) {
        for (; j + 16 <= n; j += 16) {
            _mm256_storeu_ps(o + j, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(r + j), vinv), _mm256_loadu_ps(w + j)));
            _mm256_storeu_ps(o + j + 8, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(r + j + 8), vinv), _mm256_loadu_ps(w + j + 8)));
        }
        for (; j < n; ++j) o[j] = r[j] * inv * w[j];
    } else {
        for (; j + 16 <= n; j += 16) {
            _mm256_storeu_ps(o + j, _mm256_mul_ps(_mm256_loadu_ps(r + j), vinv));
            _mm256_storeu_ps(o + j + 8, _mm256_mul_ps(_mm256_loadu_ps(r + j + 8), vinv));
        }
        for (; j < n; ++j) o[j] = r[j] * inv;
    }
}

__attribute__((target("avx2,fma"), noinline))
static void rms_norm_bf16_row_avx2(const uint16_t* __restrict__ r,
                                   const void* __restrict__ wp,
                                   int w_kind, // 0=none, 1=bf16, 2=f32
                                   uint16_t* __restrict__ o,
                                   int64_t n, float eps) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m256 v0 = bf16_load8_to_f32(r + j);
        const __m256 v1 = bf16_load8_to_f32(r + j + 8);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    float acc = hsum256_ps_rms(_mm256_add_ps(acc0, acc1));
    for (; j < n; ++j) {
        float v = float(reinterpret_cast<const tensorplay::BFloat16*>(r)[j]);
        acc += v * v;
    }
    const float inv = 1.0f / std::sqrt(acc / static_cast<float>(n) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    j = 0;
    if (w_kind == 1) {
        const auto* wb = static_cast<const uint16_t*>(wp);
        for (; j + 8 <= n; j += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_mul_ps(bf16_load8_to_f32(r + j), vinv), bf16_load8_to_f32(wb + j));
            bf16_store8_from_f32(o + j, v);
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::BFloat16*>(r)[j]) * inv *
                      float(reinterpret_cast<const tensorplay::BFloat16*>(wb)[j]);
            reinterpret_cast<tensorplay::BFloat16*>(o)[j] = tensorplay::BFloat16(v);
        }
    } else if (w_kind == 2) {
        const auto* wf = static_cast<const float*>(wp);
        for (; j + 8 <= n; j += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_mul_ps(bf16_load8_to_f32(r + j), vinv), _mm256_loadu_ps(wf + j));
            bf16_store8_from_f32(o + j, v);
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::BFloat16*>(r)[j]) * inv * wf[j];
            reinterpret_cast<tensorplay::BFloat16*>(o)[j] = tensorplay::BFloat16(v);
        }
    } else {
        for (; j + 8 <= n; j += 8) {
            bf16_store8_from_f32(o + j, _mm256_mul_ps(bf16_load8_to_f32(r + j), vinv));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::BFloat16*>(r)[j]) * inv;
            reinterpret_cast<tensorplay::BFloat16*>(o)[j] = tensorplay::BFloat16(v);
        }
    }
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void rms_norm_f16_row_avx2(const uint16_t* __restrict__ r,
                                  const void* __restrict__ wp,
                                  int w_kind, // 0=none, 1=f16, 2=f32
                                  uint16_t* __restrict__ o,
                                  int64_t n, float eps) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r + j)));
        const __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r + j + 8)));
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    float acc = hsum256_ps_rms(_mm256_add_ps(acc0, acc1));
    for (; j < n; ++j) {
        float v = float(reinterpret_cast<const tensorplay::Half*>(r)[j]);
        acc += v * v;
    }
    const float inv = 1.0f / std::sqrt(acc / static_cast<float>(n) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    j = 0;
    if (w_kind == 1) {
        const auto* wh = static_cast<const uint16_t*>(wp);
        for (; j + 8 <= n; j += 8) {
            const __m256 v = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r + j))), vinv),
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wh + j))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o + j),
                             _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::Half*>(r)[j]) * inv *
                      float(reinterpret_cast<const tensorplay::Half*>(wh)[j]);
            reinterpret_cast<tensorplay::Half*>(o)[j] = tensorplay::Half(v);
        }
    } else if (w_kind == 2) {
        const auto* wf = static_cast<const float*>(wp);
        for (; j + 8 <= n; j += 8) {
            const __m256 v = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r + j))), vinv),
                _mm256_loadu_ps(wf + j));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o + j),
                             _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::Half*>(r)[j]) * inv * wf[j];
            reinterpret_cast<tensorplay::Half*>(o)[j] = tensorplay::Half(v);
        }
    } else {
        for (; j + 8 <= n; j += 8) {
            const __m256 v = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r + j))), vinv);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(o + j),
                             _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::Half*>(r)[j]) * inv;
            reinterpret_cast<tensorplay::Half*>(o)[j] = tensorplay::Half(v);
        }
    }
}

}  // namespace
#elif defined(__aarch64__)
namespace {

static inline float32x4_t rms_neon_bf16_load4_f32(const uint16_t* p) {
    return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(p)), 16));
}

static inline void rms_neon_f32_store4_bf16(uint16_t* dst, float32x4_t v) {
    const uint32x4_t u = vreinterpretq_u32_f32(v);
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFF), lsb);
    const uint32x4_t abs_u = vandq_u32(u, vdupq_n_u32(0x7FFFFFFF));
    const uint32x4_t is_nan = vcgtq_u32(abs_u, vdupq_n_u32(0x7F800000));
    const uint32x4_t rounded = vshrq_n_u32(vaddq_u32(u, bias), 16);
    const uint32x4_t nan_val = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(0x0040));
    vst1_u16(dst, vmovn_u32(vbslq_u32(is_nan, nan_val, rounded)));
}

static void rms_norm_f32_row_neon(const float* __restrict__ r,
                                  const float* __restrict__ w,
                                  float* __restrict__ o,
                                  int64_t n, float eps) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const float32x4_t v0 = vld1q_f32(r + j);
        const float32x4_t v1 = vld1q_f32(r + j + 4);
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; j < n; ++j) acc += r[j] * r[j];
    const float inv = 1.0f / std::sqrt(acc / static_cast<float>(n) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    j = 0;
    if (w != nullptr) {
        for (; j + 8 <= n; j += 8) {
            vst1q_f32(o + j, vmulq_f32(vmulq_f32(vld1q_f32(r + j), vinv), vld1q_f32(w + j)));
            vst1q_f32(o + j + 4, vmulq_f32(vmulq_f32(vld1q_f32(r + j + 4), vinv), vld1q_f32(w + j + 4)));
        }
        for (; j < n; ++j) o[j] = r[j] * inv * w[j];
    } else {
        for (; j + 8 <= n; j += 8) {
            vst1q_f32(o + j, vmulq_f32(vld1q_f32(r + j), vinv));
            vst1q_f32(o + j + 4, vmulq_f32(vld1q_f32(r + j + 4), vinv));
        }
        for (; j < n; ++j) o[j] = r[j] * inv;
    }
}

static void rms_norm_bf16_row_neon(const uint16_t* __restrict__ r,
                                   const void* __restrict__ wp,
                                   int w_kind, uint16_t* __restrict__ o,
                                   int64_t n, float eps) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const float32x4_t v0 = rms_neon_bf16_load4_f32(r + j);
        const float32x4_t v1 = rms_neon_bf16_load4_f32(r + j + 4);
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; j < n; ++j) {
        float v = float(reinterpret_cast<const tensorplay::BFloat16*>(r)[j]);
        acc += v * v;
    }
    const float inv = 1.0f / std::sqrt(acc / static_cast<float>(n) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    j = 0;
    if (w_kind == 1) {
        const auto* wb = static_cast<const uint16_t*>(wp);
        for (; j + 4 <= n; j += 4) {
            rms_neon_f32_store4_bf16(o + j, vmulq_f32(vmulq_f32(rms_neon_bf16_load4_f32(r + j), vinv), rms_neon_bf16_load4_f32(wb + j)));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::BFloat16*>(r)[j]) * inv *
                      float(reinterpret_cast<const tensorplay::BFloat16*>(wb)[j]);
            reinterpret_cast<tensorplay::BFloat16*>(o)[j] = tensorplay::BFloat16(v);
        }
    } else if (w_kind == 2) {
        const auto* wf = static_cast<const float*>(wp);
        for (; j + 4 <= n; j += 4) {
            rms_neon_f32_store4_bf16(o + j, vmulq_f32(vmulq_f32(rms_neon_bf16_load4_f32(r + j), vinv), vld1q_f32(wf + j)));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::BFloat16*>(r)[j]) * inv * wf[j];
            reinterpret_cast<tensorplay::BFloat16*>(o)[j] = tensorplay::BFloat16(v);
        }
    } else {
        for (; j + 4 <= n; j += 4) {
            rms_neon_f32_store4_bf16(o + j, vmulq_f32(rms_neon_bf16_load4_f32(r + j), vinv));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::BFloat16*>(r)[j]) * inv;
            reinterpret_cast<tensorplay::BFloat16*>(o)[j] = tensorplay::BFloat16(v);
        }
    }
}

static void rms_norm_f16_row_neon(const uint16_t* __restrict__ r,
                                  const void* __restrict__ wp,
                                  int w_kind, uint16_t* __restrict__ o,
                                  int64_t n, float eps) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const float32x4_t v0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + j)));
        const float32x4_t v1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + j + 4)));
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; j < n; ++j) {
        float v = float(reinterpret_cast<const tensorplay::Half*>(r)[j]);
        acc += v * v;
    }
    const float inv = 1.0f / std::sqrt(acc / static_cast<float>(n) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    j = 0;
    if (w_kind == 1) {
        const auto* wh = static_cast<const uint16_t*>(wp);
        for (; j + 4 <= n; j += 4) {
            const float32x4_t v = vmulq_f32(
                vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + j))), vinv),
                vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wh + j))));
            vst1_u16(o + j, vreinterpret_u16_f16(vcvt_f16_f32(v)));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::Half*>(r)[j]) * inv *
                      float(reinterpret_cast<const tensorplay::Half*>(wh)[j]);
            reinterpret_cast<tensorplay::Half*>(o)[j] = tensorplay::Half(v);
        }
    } else if (w_kind == 2) {
        const auto* wf = static_cast<const float*>(wp);
        for (; j + 4 <= n; j += 4) {
            const float32x4_t v = vmulq_f32(
                vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + j))), vinv),
                vld1q_f32(wf + j));
            vst1_u16(o + j, vreinterpret_u16_f16(vcvt_f16_f32(v)));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::Half*>(r)[j]) * inv * wf[j];
            reinterpret_cast<tensorplay::Half*>(o)[j] = tensorplay::Half(v);
        }
    } else {
        for (; j + 4 <= n; j += 4) {
            const float32x4_t v = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(r + j))), vinv);
            vst1_u16(o + j, vreinterpret_u16_f16(vcvt_f16_f32(v)));
        }
        for (; j < n; ++j) {
            float v = float(reinterpret_cast<const tensorplay::Half*>(r)[j]) * inv;
            reinterpret_cast<tensorplay::Half*>(o)[j] = tensorplay::Half(v);
        }
    }
}

}  // namespace
#endif

// rms_norm over the trailing normalized_shape dims: y = x * rsqrt(mean(x^2)+eps) * w.
// Native single kernel replaces a 6-op python composite that cost ~24 extra
// dispatches per Llama layer per token in the e2e profile.
Tensor rms_norm_cpu(const Tensor& input, const std::vector<int64_t>& normalized_shape,
                    const std::optional<Tensor>& weight_opt, std::optional<double> eps_opt) {
    // An unset epsilon is the machine epsilon of the computation type.
    const double eps = eps_opt.has_value() ? *eps_opt
        : (input.dtype() == DType::Float64 ? std::numeric_limits<double>::epsilon()
                                           : static_cast<double>(std::numeric_limits<float>::epsilon()));
    const int64_t norm_ndim = (int64_t)normalized_shape.size();
    const int64_t input_ndim = input.dim();
    if (norm_ndim > input_ndim)
        TP_THROW(RuntimeError, "rms_norm: normalized_shape dim larger than input dim");
    int64_t inner_size = 1;
    for (int64_t i = 0; i < norm_ndim; ++i) {
        if (input.size(input_ndim - norm_ndim + i) != normalized_shape[i])
            TP_THROW(RuntimeError, "rms_norm: Input shape mismatch with normalized_shape");
        inner_size *= normalized_shape[i];
    }
    const int64_t outer_size = input.numel() / inner_size;
    const bool has_w = weight_opt.has_value() && weight_opt->defined();

    // The row walk below reads the buffer as a packed row-major sequence, so a
    // view is read from a packed copy while the result keeps the input shape.
    const Tensor input_c = input.contiguous();
    Tensor out = Tensor::empty_like(input);
    Tensor wc = has_w ? weight_opt->contiguous() : Tensor();

    const DType dt = input.dtype();
    if (dt == DType::Float32 || dt == DType::Float64) {
        const bool is_f64 = dt == DType::Float64;
        const auto* in = is_f64 ? static_cast<const void*>(input_c.data_ptr<double>())
                                : static_cast<const void*>(input_c.data_ptr<float>());
        auto* op = is_f64 ? static_cast<void*>(out.data_ptr<double>())
                          : static_cast<void*>(out.data_ptr<float>());
        const auto* wp = has_w ? (is_f64 ? static_cast<const void*>(wc.data_ptr<double>())
                                         : static_cast<const void*>(wc.data_ptr<float>()))
                               : nullptr;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_avx2 = !is_f64 && rms_has_avx2_fma();
#endif
        auto body = [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const int64_t off = i * inner_size;
                if (is_f64) {
                    long double acc = 0.0L;
                    const double* r = static_cast<const double*>(in) + off;
                    for (int64_t j = 0; j < inner_size; ++j) acc += static_cast<long double>(r[j]) * r[j];
                    const double inv = 1.0 / std::sqrt(double(acc) / inner_size + eps);
                    double* o = static_cast<double*>(op) + off;
                    const double* w = static_cast<const double*>(wp);
                    for (int64_t j = 0; j < inner_size; ++j) o[j] = r[j] * inv * (w ? w[j] : 1.0);
                } else {
                    const float* r = static_cast<const float*>(in) + off;
                    float* o = static_cast<float*>(op) + off;
                    const float* w = static_cast<const float*>(wp);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                    if (use_avx2) {
                        rms_norm_f32_row_avx2(r, w, o, inner_size, static_cast<float>(eps));
                        continue;
                    }
#elif defined(__aarch64__)
                    rms_norm_f32_row_neon(r, w, o, inner_size, static_cast<float>(eps));
                    continue;
#endif
                    float acc32 = 0.0f;
                    for (int64_t j = 0; j < inner_size; ++j) acc32 += r[j] * r[j];
                    const float inv = 1.0f / std::sqrt(acc32 / inner_size + (float)eps);
                    for (int64_t j = 0; j < inner_size; ++j) o[j] = r[j] * inv * (w ? w[j] : 1.0f);
                }
            }
        };
        if (outer_size > 1) {
            const int64_t th = tensorplay::parallel::get_num_threads();
            const int64_t grain = std::max<int64_t>(1, outer_size / (th * 4));
            tensorplay::parallel::parallel_for(0, outer_size, grain, body);
        } else body(0, outer_size);
        return out;
    }
    if (dt == DType::Float16 || dt == DType::BFloat16) {
        // fp32 accumulate + scale, store back at input precision, parallel + AVX2+FMA.
        const bool is_bf16 = dt == DType::BFloat16;
        const void* ip = input_c.data_ptr();
        void* optr = out.data_ptr();
        const void* wp = has_w ? wc.data_ptr() : nullptr;
        const bool wb16 = has_w && wc.dtype() == DType::BFloat16;
        const bool whalf = has_w && wc.dtype() == DType::Float16;
        const bool wf32 = has_w && wc.dtype() == DType::Float32;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_bf16_avx2 = is_bf16 && rms_has_avx2_fma() && (!has_w || wb16 || wf32);
        const bool use_f16_avx2 = !is_bf16 && rms_has_avx2_fma_f16c() && (!has_w || whalf || wf32);
#endif
        const auto readv = [&](const void* p, int64_t i) -> float {
            return is_bf16 ? float(static_cast<const tensorplay::BFloat16*>(p)[i])
                           : float(static_cast<const tensorplay::Half*>(p)[i]);
        };
        const auto writev = [&](void* p, int64_t i, float v) {
            if (is_bf16) static_cast<tensorplay::BFloat16*>(p)[i] = tensorplay::BFloat16(v);
            else static_cast<tensorplay::Half*>(p)[i] = tensorplay::Half(v);
        };
        auto body = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (use_bf16_avx2) {
                const int w_kind = !has_w ? 0 : (wb16 ? 1 : 2);
                const auto* in16 = static_cast<const uint16_t*>(ip);
                auto* out16 = static_cast<uint16_t*>(optr);
                for (int64_t i = b; i < e; ++i) {
                    const int64_t off = i * inner_size;
                    rms_norm_bf16_row_avx2(in16 + off, wp, w_kind, out16 + off, inner_size, static_cast<float>(eps));
                }
                return;
            }
            if (use_f16_avx2) {
                const int w_kind = !has_w ? 0 : (whalf ? 1 : 2);
                const auto* in16 = static_cast<const uint16_t*>(ip);
                auto* out16 = static_cast<uint16_t*>(optr);
                for (int64_t i = b; i < e; ++i) {
                    const int64_t off = i * inner_size;
                    rms_norm_f16_row_avx2(in16 + off, wp, w_kind, out16 + off, inner_size, static_cast<float>(eps));
                }
                return;
            }
#elif defined(__aarch64__)
            if (is_bf16 && (!has_w || wb16 || wf32)) {
                const int w_kind = !has_w ? 0 : (wb16 ? 1 : 2);
                const auto* in16 = static_cast<const uint16_t*>(ip);
                auto* out16 = static_cast<uint16_t*>(optr);
                for (int64_t i = b; i < e; ++i) {
                    const int64_t off = i * inner_size;
                    rms_norm_bf16_row_neon(in16 + off, wp, w_kind, out16 + off, inner_size, static_cast<float>(eps));
                }
                return;
            }
            if (!is_bf16 && (!has_w || whalf || wf32)) {
                const int w_kind = !has_w ? 0 : (whalf ? 1 : 2);
                const auto* in16 = static_cast<const uint16_t*>(ip);
                auto* out16 = static_cast<uint16_t*>(optr);
                for (int64_t i = b; i < e; ++i) {
                    const int64_t off = i * inner_size;
                    rms_norm_f16_row_neon(in16 + off, wp, w_kind, out16 + off, inner_size, static_cast<float>(eps));
                }
                return;
            }
#endif
            for (int64_t i = b; i < e; ++i) {
                const int64_t off = i * inner_size;
                float acc = 0.0f;
                for (int64_t j = 0; j < inner_size; ++j) { float v = readv(ip, off + j); acc += v * v; }
                const float inv = 1.0f / std::sqrt(acc / inner_size + (float)eps);
                for (int64_t j = 0; j < inner_size; ++j) {
                    float v = readv(ip, off + j) * inv;
                    if (has_w) {
                        float w = wb16 ? float(static_cast<const tensorplay::BFloat16*>(wp)[j])
                                 : whalf ? float(static_cast<const tensorplay::Half*>(wp)[j])
                                         : static_cast<const float*>(wp)[j];
                        v *= w;
                    }
                    writev(optr, off + j, v);
                }
            }
        };
        if (outer_size > 1) {
            const int64_t th = tensorplay::parallel::get_num_threads();
            const int64_t grain = std::max<int64_t>(1, outer_size / (th * 4));
            tensorplay::parallel::parallel_for(0, outer_size, grain, body);
        } else body(0, outer_size);
        return out;
    }
    TP_THROW(NotImplementedError, "rms_norm_cpu: unsupported dtype");
}

// Fused RMS norm returning (output, rstd) in a single kernel, matching the
// semantics of `rms_norm`: y = x * rsqrt(mean(x^2)+eps) * w, with rstd kept
// at the broadcast shape (outer dims preserved, normalized dims collapsed
// to 1).
std::tuple<Tensor, Tensor> fused_rms_norm_cpu(
    const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight_opt, std::optional<double> eps_opt) {
    const double eps = eps_opt.has_value() ? *eps_opt
        : (input.dtype() == DType::Float64 ? std::numeric_limits<double>::epsilon()
                                           : static_cast<double>(std::numeric_limits<float>::epsilon()));
    const int64_t norm_ndim = (int64_t)normalized_shape.size();
    const int64_t input_ndim = input.dim();
    if (norm_ndim > input_ndim)
        TP_THROW(RuntimeError, "rms_norm: normalized_shape dim larger than input dim");
    int64_t inner_size = 1;
    for (int64_t i = 0; i < norm_ndim; ++i) {
        if (input.size(input_ndim - norm_ndim + i) != normalized_shape[i])
            TP_THROW(RuntimeError, "rms_norm: Input shape mismatch with normalized_shape");
        inner_size *= normalized_shape[i];
    }
    const int64_t outer_size = input.numel() / inner_size;
    const bool has_w = weight_opt.has_value() && weight_opt->defined();

    // rstd keeps the outer dims and collapses the normalized dims to 1.
    std::vector<int64_t> stat_shape(static_cast<size_t>(input_ndim), 1);
    for (int64_t i = 0; i < input_ndim - norm_ndim; ++i) stat_shape[i] = input.size(i);
    // The row walk below reads the buffer as a packed row-major sequence, so a
    // view is read from a packed copy while the result keeps the input shape.
    const Tensor input_c = input.contiguous();
    Tensor rstd = Tensor::empty(stat_shape, DType::Float32, input.device());
    Tensor out = Tensor::empty_like(input);
    Tensor wc = has_w ? weight_opt->contiguous() : Tensor();

    const DType dt = input.dtype();
    if (dt == DType::Float32 || dt == DType::Float64) {
        const bool is_f64 = dt == DType::Float64;
        const auto* in = is_f64 ? static_cast<const void*>(input_c.data_ptr<double>())
                                : static_cast<const void*>(input_c.data_ptr<float>());
        auto* op = is_f64 ? static_cast<void*>(out.data_ptr<double>())
                          : static_cast<void*>(out.data_ptr<float>());
        auto* rp = static_cast<float*>(rstd.data_ptr<float>());
        const auto* wp = has_w ? (is_f64 ? static_cast<const void*>(wc.data_ptr<double>())
                                         : static_cast<const void*>(wc.data_ptr<float>()))
                               : nullptr;
        auto body = [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const int64_t off = i * inner_size;
                if (is_f64) {
                    const double* r = static_cast<const double*>(in) + off;
                    long double acc = 0.0L;
                    for (int64_t j = 0; j < inner_size; ++j) acc += static_cast<long double>(r[j]) * r[j];
                    const double inv = 1.0 / std::sqrt(double(acc) / inner_size + eps);
                    rp[i] = static_cast<float>(inv);
                    double* o = static_cast<double*>(op) + off;
                    const double* w = static_cast<const double*>(wp);
                    for (int64_t j = 0; j < inner_size; ++j) o[j] = r[j] * inv * (w ? w[j] : 1.0);
                } else {
                    const float* r = static_cast<const float*>(in) + off;
                    float acc32 = 0.0f;
                    for (int64_t j = 0; j < inner_size; ++j) acc32 += r[j] * r[j];
                    const float inv = 1.0f / std::sqrt(acc32 / inner_size + (float)eps);
                    rp[i] = inv;
                    float* o = static_cast<float*>(op) + off;
                    const float* w = static_cast<const float*>(wp);
                    for (int64_t j = 0; j < inner_size; ++j) o[j] = r[j] * inv * (w ? w[j] : 1.0f);
                }
            }
        };
        if (outer_size > 1) {
            const int64_t th = tensorplay::parallel::get_num_threads();
            const int64_t grain = std::max<int64_t>(1, outer_size / (th * 4));
            tensorplay::parallel::parallel_for(0, outer_size, grain, body);
        } else body(0, outer_size);
        return {out, rstd};
    }
    if (dt == DType::Float16 || dt == DType::BFloat16) {
        const bool is_bf16 = dt == DType::BFloat16;
        const auto readv = [&](const void* p, int64_t i) -> float {
            return is_bf16 ? float(static_cast<const tensorplay::BFloat16*>(p)[i])
                           : float(static_cast<const tensorplay::Half*>(p)[i]);
        };
        const auto writev = [&](void* p, int64_t i, float v) {
            if (is_bf16) static_cast<tensorplay::BFloat16*>(p)[i] = tensorplay::BFloat16(v);
            else static_cast<tensorplay::Half*>(p)[i] = tensorplay::Half(v);
        };
        const void* ip = input_c.data_ptr();
        void* optr = out.data_ptr();
        float* rp = static_cast<float*>(rstd.data_ptr<float>());
        const void* wp = has_w ? wc.data_ptr() : nullptr;
        const bool wb16 = has_w && wc.dtype() == DType::BFloat16;
        const bool whalf = has_w && wc.dtype() == DType::Float16;
        for (int64_t i = 0; i < outer_size; ++i) {
            const int64_t off = i * inner_size;
            float acc = 0.0f;
            for (int64_t j = 0; j < inner_size; ++j) { float v = readv(ip, off + j); acc += v * v; }
            const float inv = 1.0f / std::sqrt(acc / inner_size + (float)eps);
            rp[i] = inv;
            for (int64_t j = 0; j < inner_size; ++j) {
                float v = readv(ip, off + j) * inv;
                if (has_w) {
                    float w = wb16 ? float(static_cast<const tensorplay::BFloat16*>(wp)[j])
                             : whalf ? float(static_cast<const tensorplay::Half*>(wp)[j])
                                     : static_cast<const float*>(wp)[j];
                    v *= w;
                }
                writev(optr, off + j, v);
            }
        }
        return {out, rstd};
    }
    TP_THROW(NotImplementedError, "rms_norm_cpu: unsupported dtype");
}

// Row walk of the fused RMS norm backward.  The statistic the forward saved
// shrank the row to its root mean square, so with rstd = rsqrt(mean(x^2)+eps)
// and N the normalized width,
//
//   dx_j = rstd * dy_j * w_j - x_j * rstd^2 / N * sum_i (dy_i * w_i * x_i * rstd)
//   dw_j = sum_rows dy_rj * x_rj * rstd_r
//
// one walk collects the sum the second walk subtracts, and the weight
// gradient falls out of the same products without another pass over the rows.
template <typename T, typename WeightT, typename Acc, bool HasWeight>
void rms_norm_backward_one_row(
    const T* grad, const T* input, const WeightT* weight, T* grad_input,
    Acc inv, Acc f_cols, int64_t cols, Acc* partial_row) {
    Acc projection = Acc(0);
    for (int64_t j = 0; j < cols; ++j) {
        const Acc g = static_cast<Acc>(grad[j]);
        const Acc x = static_cast<Acc>(input[j]);
        const Acc gx = HasWeight ? g * static_cast<Acc>(weight[j]) * x : g * x;
        projection += gx * inv;
        // The weight gradient reads the same product without the weight.
        if (partial_row) partial_row[j] += (HasWeight ? g * x : gx) * inv;
    }
    if (!grad_input) return;
    const Acc scale = inv / f_cols;
    for (int64_t j = 0; j < cols; ++j) {
        const Acc g = static_cast<Acc>(grad[j]);
        const Acc x = static_cast<Acc>(input[j]);
        const Acc gw = HasWeight ? g * static_cast<Acc>(weight[j]) : g;
        grad_input[j] = static_cast<T>((f_cols * gw - x * inv * projection) * scale);
    }
}

template <typename T, typename WeightT, typename Acc>
void rms_norm_backward_rows(
    const T* grad_output, const T* input, const Acc* rstd, const WeightT* weight,
    int64_t rows, int64_t cols, T* grad_input, std::vector<Acc>& partial) {
    const bool want_weight = !partial.empty();
    const Acc f_cols = static_cast<Acc>(cols);
    const int64_t grain = std::max<int64_t>(
        1, tensorplay::parallel::GRAIN_SIZE / std::max<int64_t>(cols, 1));
    tensorplay::parallel::parallel_for(0, rows, grain, [&](int64_t rb, int64_t re) {
        Acc* partial_row = want_weight
            ? partial.data() + static_cast<size_t>(
                  tensorplay::parallel::get_thread_num()) * static_cast<size_t>(cols)
            : nullptr;
        for (int64_t i = rb; i < re; ++i) {
            const int64_t offset = i * cols;
            const Acc inv = rstd[i];
            T* row_out = grad_input ? grad_input + offset : nullptr;
            if (weight) {
                rms_norm_backward_one_row<T, WeightT, Acc, true>(
                    grad_output + offset, input + offset, weight, row_out,
                    inv, f_cols, cols, partial_row);
            } else {
                rms_norm_backward_one_row<T, WeightT, Acc, false>(
                    grad_output + offset, input + offset, nullptr, row_out,
                    inv, f_cols, cols, partial_row);
            }
        }
    });
}

template <typename T, typename Acc>
std::tuple<Tensor, Tensor> rms_norm_backward_cpu_typed(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape, const Tensor& rstd,
    const std::optional<Tensor>& weight_opt,
    const std::vector<bool>& output_mask) {
    const int64_t input_ndim = input.dim();
    const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
    if (norm_ndim > input_ndim)
        TP_THROW(RuntimeError,
                 "rms_norm_backward: normalized_shape dim larger than input dim");
    int64_t inner_size = 1;
    for (int64_t i = 0; i < norm_ndim; ++i) {
        if (input.size(input_ndim - norm_ndim + i) != normalized_shape[i])
            TP_THROW(RuntimeError,
                     "rms_norm_backward: Input shape mismatch with normalized_shape");
        inner_size *= normalized_shape[i];
    }
    if (grad_output.numel() != input.numel() ||
        grad_output.dtype() != input.dtype())
        TP_THROW(RuntimeError,
                 "rms_norm_backward: grad_output must match input");
    const int64_t outer_size = inner_size == 0 ? 0 : input.numel() / inner_size;
    const bool has_w = weight_opt.has_value() && weight_opt->defined();
    if (has_w && weight_opt->numel() != inner_size)
        TP_THROW(RuntimeError, "rms_norm_backward: weight shape mismatch");
    if (rstd.numel() != outer_size)
        TP_THROW(RuntimeError,
                 "rms_norm_backward: saved rstd must have one value per row");

    const bool want_input = output_mask.empty() || output_mask[0];
    const bool want_weight = output_mask.size() > 1 && output_mask[1] && has_w;
    const DType weight_dtype = has_w ? weight_opt->dtype() : input.dtype();
    const std::vector<int64_t> weight_shape = has_w
        ? static_cast<std::vector<int64_t>>(weight_opt->shape())
        : std::vector<int64_t>{inner_size};
    Tensor grad_input = want_input ? Tensor::empty_like(input) : Tensor();
    if (outer_size == 0 || inner_size == 0) {
        Tensor grad_weight = want_weight
            ? Tensor::zeros(weight_shape, weight_dtype, input.device())
            : Tensor();
        return {grad_input, grad_weight};
    }

    // The row walk reads packed rows, so a view is read from a packed copy.
    const Tensor grad_c = grad_output.contiguous();
    const Tensor input_c = input.contiguous();
    Tensor weight_c = has_w ? weight_opt->contiguous() : Tensor();
    const Tensor rstd_c = rstd.contiguous();
    const DType acc_dtype =
        std::is_same<Acc, double>::value ? DType::Float64 : DType::Float32;
    const bool mixed_weight = has_w && weight_c.dtype() != input.dtype();
    if (mixed_weight && weight_c.dtype() != acc_dtype) {
        weight_c = weight_c.to(acc_dtype).contiguous();
    }
    // The forward may have saved the statistic in another float precision.
    const Tensor rstd_acc = rstd_c.dtype() == acc_dtype
        ? rstd_c
        : rstd_c.to(acc_dtype);

    const int64_t threads = tensorplay::parallel::get_num_threads();
    std::vector<Acc> partial;
    if (want_weight) {
        partial.assign(static_cast<size_t>(threads) * static_cast<size_t>(inner_size),
                       Acc(0));
    }
    if (mixed_weight) {
        rms_norm_backward_rows<T, Acc, Acc>(
            static_cast<const T*>(grad_c.data_ptr()),
            static_cast<const T*>(input_c.data_ptr()),
            static_cast<const Acc*>(rstd_acc.data_ptr()),
            static_cast<const Acc*>(weight_c.data_ptr()),
            outer_size, inner_size,
            want_input ? static_cast<T*>(grad_input.data_ptr()) : nullptr,
            partial);
    } else {
        rms_norm_backward_rows<T, T, Acc>(
            static_cast<const T*>(grad_c.data_ptr()),
            static_cast<const T*>(input_c.data_ptr()),
            static_cast<const Acc*>(rstd_acc.data_ptr()),
            has_w ? static_cast<const T*>(weight_c.data_ptr()) : nullptr,
            outer_size, inner_size,
            want_input ? static_cast<T*>(grad_input.data_ptr()) : nullptr,
            partial);
    }

    Tensor grad_weight;
    if (want_weight) {
        auto write_dw = [&]<typename OutT>(Tensor& out_t) {
            OutT* dw = static_cast<OutT*>(out_t.data_ptr());
            if (inner_size * threads < 32768) {
                for (int64_t j = 0; j < inner_size; ++j) {
                    Acc acc = Acc(0);
                    for (int64_t t = 0; t < threads; ++t)
                        acc += partial[static_cast<size_t>(t) * static_cast<size_t>(inner_size) +
                                       static_cast<size_t>(j)];
                    dw[j] = static_cast<OutT>(acc);
                }
                return;
            }
            const int64_t grain = std::max<int64_t>(1, inner_size / (threads * 4));
            tensorplay::parallel::parallel_for(0, inner_size, grain, [&](int64_t b, int64_t e) {
                for (int64_t j = b; j < e; ++j) {
                    Acc acc = Acc(0);
                    for (int64_t t = 0; t < threads; ++t)
                        acc += partial[static_cast<size_t>(t) * static_cast<size_t>(inner_size) +
                                       static_cast<size_t>(j)];
                    dw[j] = static_cast<OutT>(acc);
                }
            });
        };
        if (weight_dtype == input.dtype()) {
            grad_weight = Tensor::empty(weight_shape, input.dtype(), input.device());
            write_dw.template operator()<T>(grad_weight);
        } else {
            Tensor gw_acc = Tensor::empty(weight_shape, acc_dtype, input.device());
            write_dw.template operator()<Acc>(gw_acc);
            grad_weight = (weight_dtype == acc_dtype)
                ? gw_acc
                : gw_acc.to(weight_dtype);
        }
    }
    return {grad_input, grad_weight};
}

std::tuple<Tensor, Tensor> fused_rms_norm_backward_cpu(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape, const Tensor& rstd,
    const std::optional<Tensor>& weight_opt,
    const std::vector<bool>& output_mask) {
    switch (input.dtype()) {
        case DType::Float32:
            return rms_norm_backward_cpu_typed<float, float>(
                grad_output, input, normalized_shape, rstd, weight_opt,
                output_mask);
        case DType::Float64:
            return rms_norm_backward_cpu_typed<double, double>(
                grad_output, input, normalized_shape, rstd, weight_opt,
                output_mask);
        case DType::Float16:
            return rms_norm_backward_cpu_typed<tensorplay::Half, float>(
                grad_output, input, normalized_shape, rstd, weight_opt,
                output_mask);
        case DType::BFloat16:
            return rms_norm_backward_cpu_typed<tensorplay::BFloat16, float>(
                grad_output, input, normalized_shape, rstd, weight_opt,
                output_mask);
        default:
            TP_THROW(NotImplementedError,
                     "rms_norm_backward: unsupported dtype");
    }
}

// Layer 0 fused residual-add + RMSNorm:
//   updated_residual = residual + x
//   normed = rms_norm(updated_residual, weight, eps)
// Single pass over L1d-hot updated_residual eliminates 32 separate tensor-add
// dispatches per token on Llama-1B/8B CPU decode.
std::tuple<Tensor, Tensor> cpu_fused_add_rms_norm_kernel(
        const Tensor& x, const Tensor& residual,
        const std::optional<Tensor>& weight_opt, double eps) {
    TP_CHECK(x.dim() >= 1 && x.sizes() == residual.sizes() && x.dtype() == residual.dtype(),
             "cpu_fused_add_rms_norm: x and residual must match in shape and dtype");
    const int64_t inner_size = x.size(x.dim() - 1);
    const int64_t outer_size = x.numel() / std::max<int64_t>(inner_size, 1);
    const bool has_w = weight_opt.has_value() && weight_opt->defined();
    const Tensor x_c = x.contiguous();
    const Tensor res_c = residual.contiguous();
    const Tensor wc = has_w ? weight_opt->contiguous() : Tensor();
    Tensor out = Tensor::empty_like(x_c);
    Tensor upd = Tensor::empty_like(x_c);
    if (outer_size == 0 || inner_size == 0) return std::make_tuple(out, upd);

    const DType dt = x_c.dtype();
    const float feps = static_cast<float>(eps);
    const void* wp = has_w ? wc.data_ptr() : nullptr;

    if (dt == DType::BFloat16) {
        const auto* xp = static_cast<const uint16_t*>(x_c.data_ptr());
        const auto* rp = static_cast<const uint16_t*>(res_c.data_ptr());
        auto* op = static_cast<uint16_t*>(out.data_ptr());
        auto* up = static_cast<uint16_t*>(upd.data_ptr());
        const bool wb16 = has_w && wc.dtype() == DType::BFloat16;
        const bool wf32 = has_w && wc.dtype() == DType::Float32;
        const int w_kind = !has_w ? 0 : (wb16 ? 1 : (wf32 ? 2 : 3));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_avx2 = rms_has_avx2_fma() && (w_kind <= 2);
#endif
        auto body = [&](int64_t b, int64_t e) {
            thread_local std::vector<float> tl_u;
            if (static_cast<int64_t>(tl_u.size()) < inner_size) {
                tl_u.resize(static_cast<size_t>(inner_size));
            }
            float* uf = tl_u.data();
            for (int64_t i = b; i < e; ++i) {
                const int64_t off = i * inner_size;
                const uint16_t* xr = xp + off;
                const uint16_t* rr = rp + off;
                uint16_t* ur = up + off;
                uint16_t* orow = op + off;
#if defined(__aarch64__)
                if (w_kind <= 2) {
                    float32x4_t acc0 = vdupq_n_f32(0.0f);
                    float32x4_t acc1 = vdupq_n_f32(0.0f);
                    int64_t j = 0;
                    for (; j + 8 <= inner_size; j += 8) {
                        const uint16x8_t xraw = vld1q_u16(xr + j);
                        const uint16x8_t rraw = vld1q_u16(rr + j);
                        const float32x4_t v0 = vaddq_f32(
                            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(xraw)), 16)),
                            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(rraw)), 16)));
                        const float32x4_t v1 = vaddq_f32(
                            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(xraw)), 16)),
                            vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(rraw)), 16)));
                        const uint32x4_t u0 = vreinterpretq_u32_f32(v0);
                        const uint32x4_t u1 = vreinterpretq_u32_f32(v1);
                        const uint32x4_t rb0 = vaddq_u32(u0, vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(u0, 16), vdupq_n_u32(1))));
                        const uint32x4_t rb1 = vaddq_u32(u1, vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(u1, 16), vdupq_n_u32(1))));
                        const uint16x4_t h0 = vshrn_n_u32(rb0, 16);
                        const uint16x4_t h1 = vshrn_n_u32(rb1, 16);
                        vst1q_u16(ur + j, vcombine_u16(h0, h1));
                        const float32x4_t q0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(h0), 16));
                        const float32x4_t q1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(h1), 16));
                        vst1q_f32(uf + j, q0);
                        vst1q_f32(uf + j + 4, q1);
                        acc0 = vfmaq_f32(acc0, q0, q0);
                        acc1 = vfmaq_f32(acc1, q1, q1);
                    }
                    float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
                    for (; j < inner_size; ++j) {
                        const tensorplay::BFloat16 uv(
                            float(reinterpret_cast<const tensorplay::BFloat16*>(xr)[j]) +
                            float(reinterpret_cast<const tensorplay::BFloat16*>(rr)[j]));
                        reinterpret_cast<tensorplay::BFloat16*>(ur)[j] = uv;
                        const float q = float(uv);
                        uf[j] = q;
                        acc += q * q;
                    }
                    const float inv = 1.0f / std::sqrt(acc / static_cast<float>(inner_size) + feps);
                    const float32x4_t vinv = vdupq_n_f32(inv);
                    j = 0;
                    if (w_kind == 1) {
                        const auto* wb = static_cast<const uint16_t*>(wp);
                        for (; j + 8 <= inner_size; j += 8) {
                            const uint16x8_t wr = vld1q_u16(wb + j);
                            const float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(wr)), 16));
                            const float32x4_t w1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(wr)), 16));
                            const uint32x4_t o0 = vreinterpretq_u32_f32(vmulq_f32(vmulq_f32(vld1q_f32(uf + j), vinv), w0));
                            const uint32x4_t o1 = vreinterpretq_u32_f32(vmulq_f32(vmulq_f32(vld1q_f32(uf + j + 4), vinv), w1));
                            const uint32x4_t r0 = vaddq_u32(o0, vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(o0, 16), vdupq_n_u32(1))));
                            const uint32x4_t r1 = vaddq_u32(o1, vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(o1, 16), vdupq_n_u32(1))));
                            vst1q_u16(orow + j, vcombine_u16(vshrn_n_u32(r0, 16), vshrn_n_u32(r1, 16)));
                        }
                        for (; j < inner_size; ++j) {
                            reinterpret_cast<tensorplay::BFloat16*>(orow)[j] =
                                tensorplay::BFloat16(uf[j] * inv * float(reinterpret_cast<const tensorplay::BFloat16*>(wb)[j]));
                        }
                    } else if (w_kind == 2) {
                        const auto* wf = static_cast<const float*>(wp);
                        for (; j + 4 <= inner_size; j += 4) {
                            rms_neon_f32_store4_bf16(orow + j, vmulq_f32(vmulq_f32(vld1q_f32(uf + j), vinv), vld1q_f32(wf + j)));
                        }
                        for (; j < inner_size; ++j) {
                            reinterpret_cast<tensorplay::BFloat16*>(orow)[j] = tensorplay::BFloat16(uf[j] * inv * wf[j]);
                        }
                    } else {
                        for (; j + 4 <= inner_size; j += 4) {
                            rms_neon_f32_store4_bf16(orow + j, vmulq_f32(vld1q_f32(uf + j), vinv));
                        }
                        for (; j < inner_size; ++j) {
                            reinterpret_cast<tensorplay::BFloat16*>(orow)[j] = tensorplay::BFloat16(uf[j] * inv);
                        }
                    }
                    continue;
                }
#endif
                float acc = 0.0f;
                for (int64_t j = 0; j < inner_size; ++j) {
                    const tensorplay::BFloat16 uv(
                        float(reinterpret_cast<const tensorplay::BFloat16*>(xr)[j]) +
                        float(reinterpret_cast<const tensorplay::BFloat16*>(rr)[j]));
                    reinterpret_cast<tensorplay::BFloat16*>(ur)[j] = uv;
                    const float q = float(uv);
                    uf[j] = q;
                    acc += q * q;
                }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (use_avx2) {
                    rms_norm_bf16_row_avx2(ur, wp, w_kind, orow, inner_size, feps);
                    continue;
                }
#endif
                const float inv = 1.0f / std::sqrt(acc / static_cast<float>(inner_size) + feps);
                for (int64_t j = 0; j < inner_size; ++j) {
                    float v = uf[j] * inv;
                    if (has_w) {
                        v *= wb16 ? float(static_cast<const tensorplay::BFloat16*>(wp)[j])
                           : wf32 ? static_cast<const float*>(wp)[j]
                                  : float(static_cast<const tensorplay::Half*>(wp)[j]);
                    }
                    reinterpret_cast<tensorplay::BFloat16*>(orow)[j] = tensorplay::BFloat16(v);
                }
            }
        };
        if (outer_size > 1) {
            const int64_t th = tensorplay::parallel::get_num_threads();
            const int64_t grain = std::max<int64_t>(1, outer_size / (th * 4));
            tensorplay::parallel::parallel_for(0, outer_size, grain, body);
        } else {
            body(0, outer_size);
        }
        return std::make_tuple(out, upd);
    }

    // Generic fallback (Float32 / Float16 / Float64):
    Tensor updated = residual + x;
    std::vector<int64_t> nshape = {inner_size};
    Tensor normed = rms_norm_cpu(updated, nshape, weight_opt, eps);
    return std::make_tuple(normed, updated);
}

// Registration
TENSORPLAY_LIBRARY_IMPL(CPU, NormalizationKernels) {
    m.impl("layer_norm", layer_norm_cpu);
    m.impl("group_norm", group_norm_cpu);
    m.impl("rms_norm", rms_norm_cpu);
    m.impl("_fused_rms_norm", fused_rms_norm_cpu);
    m.impl("_fused_rms_norm_backward", fused_rms_norm_backward_cpu);
    m.impl("_cpu_fused_add_rms_norm", cpu_fused_add_rms_norm_kernel);

    m.impl("layer_norm_backward", layer_norm_backward_cpu);
    m.impl("group_norm_backward", group_norm_backward_cpu);
    m.impl("native_layer_norm", native_layer_norm_cpu);
    m.impl("native_layer_norm_backward", native_layer_norm_backward_cpu);
    m.impl("native_group_norm", native_group_norm_cpu);
    m.impl("native_group_norm_backward", native_group_norm_backward_cpu);
}

} // namespace cpu
} // namespace tensorplay
