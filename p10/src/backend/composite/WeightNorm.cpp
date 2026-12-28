// Weight normalization: composite fallback and fused CPU implementation.
//
// A weight-normalized parameter is stored as a direction v and a magnitude g,
// one magnitude per slice along `dim`:
//
//     norm = ||v||_2 reduced over every axis except `dim`
//     w    = v * g / norm
//
// For dim == 0 or dim == v.dim() - 1, `_weight_norm` routes through
// `_weight_norm_interface` so autograd records a single fused backward node
// and CPU/CUDA run dedicated single-pass kernels.

#include "CompositeCommon.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "Parallel.h"
#include "Half.h"
#include "BFloat16.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

namespace {

int64_t wrap_slice_dim(int64_t dim, int64_t rank) {
    TP_CHECK(rank > 0, "weight_norm: expected a tensor with at least one dimension");
    const int64_t wrapped = dim % rank + (dim % rank < 0 ? rank : 0);
    return wrapped;
}

// Every axis but the slice axis, i.e. the axes the slice norm reduces over.
std::vector<int64_t> axes_except(int64_t dim, int64_t rank) {
    std::vector<int64_t> axes;
    axes.reserve(static_cast<size_t>(rank));
    for (int64_t d = 0; d < rank; ++d) {
        if (d != dim) axes.push_back(d);
    }
    return axes;
}

// A per-slice value (one entry per slice along `dim`, whatever extra unit axes
// it carries) reshaped so it broadcasts against `like`.
Tensor as_slice_broadcast(const Tensor& value, const Tensor& like, int64_t dim) {
    const int64_t rank = like.dim();
    std::vector<int64_t> sizes(static_cast<size_t>(rank), 1);
    sizes[static_cast<size_t>(dim)] = value.numel();
    return ops::reshape(value, sizes);
}

DType weight_norm_acc_dtype(DType dt) {
    return (dt == DType::Float16 || dt == DType::BFloat16) ? DType::Float32 : dt;
}

}  // namespace

// The 2-norm of every slice along `dim`, kept in the slice's own position so
// the result broadcasts back over the parameter.  dim == -1 asks for the norm
// of the whole tensor rather than a per-slice norm.
Tensor norm_except_dim_native(const Tensor& v, int64_t pow, int64_t dim) {
    if (dim == -1) {
        return ops::norm(v, static_cast<double>(pow));
    }
    const int64_t rank = v.dim();
    const int64_t axis = wrap_slice_dim(dim, rank);
    return ops::norm(v, axes_except(axis, rank), static_cast<double>(pow), true);
}

std::tuple<Tensor, Tensor> _weight_norm_interface_native(const Tensor& v,
                                                         const Tensor& g,
                                                         int64_t dim) {
    TP_CHECK(v.device() == g.device(),
             "weight_norm: expected the direction and the magnitude to share a "
             "device, got ", v.device().toString(), " and ",
             g.device().toString());
    const int64_t axis = wrap_slice_dim(dim, v.dim());
    const DType acc_dt = weight_norm_acc_dtype(g.dtype());
    const Tensor v_acc = (v.dtype() == acc_dt) ? v : ops::to(v, acc_dt);
    const Tensor norm_acc =
        ops::norm(v_acc, axes_except(axis, v.dim()), 2.0, true);
    const Tensor norm_for_div =
        (norm_acc.dtype() == g.dtype()) ? norm_acc : ops::to(norm_acc, g.dtype());
    const Tensor scale = ops::div(as_slice_broadcast(g, v, axis), norm_for_div);
    const Tensor norm_out = ops::reshape(
        norm_acc, static_cast<std::vector<int64_t>>(g.shape()));
    return {ops::mul(v, scale), norm_out};
}

// With vhat = v / norm, the differential of w = g * vhat is
//     dw/dv = (g / norm) (I - vhat vhat^T)   and   dw/dg = vhat,
// per slice; the adjoint therefore projects the incoming gradient onto vhat
// and reduces every axis except the slice axis.
std::tuple<Tensor, Tensor> _weight_norm_interface_backward_native(
        const Tensor& grad_w, const Tensor& saved_v, const Tensor& saved_g,
        const Tensor& saved_norms, int64_t dim) {
    const int64_t rank = saved_v.dim();
    const int64_t axis = wrap_slice_dim(dim, rank);
    const std::vector<int64_t> reduced = axes_except(axis, rank);

    const Tensor norm_cast = (saved_norms.dtype() == saved_g.dtype())
        ? saved_norms
        : ops::to(saved_norms, saved_g.dtype());
    const Tensor norm = as_slice_broadcast(norm_cast, saved_v, axis);
    const Tensor g = as_slice_broadcast(saved_g, saved_v, axis);
    const Tensor vhat = ops::div(saved_v, norm);
    const Tensor projection = ops::sum(ops::mul(grad_w, vhat), reduced, true);

    Tensor grad_v = ops::mul(ops::div(g, norm),
                             ops::sub(grad_w, ops::mul(vhat, projection)));
    Tensor grad_g = ops::reshape(
        projection, static_cast<std::vector<int64_t>>(saved_g.shape()));
    return {grad_v, grad_g};
}

Tensor _weight_norm_native(const Tensor& v_in, const Tensor& g_in, int64_t dim) {
    TP_CHECK(v_in.device() == g_in.device(),
             "weight_norm: expected the direction and the magnitude to share a "
             "device, got ", v_in.device().toString(), " and ",
             g_in.device().toString());
    const Tensor v = ops::contiguous(v_in, kContiguous);
    const Tensor g = ops::contiguous(g_in, kContiguous);
    const bool can_use_fused = (dim == 0) || (dim == v.dim() - 1);
    if (can_use_fused) {
        return std::get<0>(ops::_weight_norm_interface(v, g, dim));
    }
    return ops::mul(v, ops::div(g, ops::norm_except_dim(v, 2, dim)));
}

// Same gradients as the fused backward, spelled entirely in differentiable
// primitives so a caller that is itself building a graph can differentiate
// through the backward pass.
std::tuple<Tensor, Tensor> _weight_norm_differentiable_backward_native(
        const Tensor& grad_w, const Tensor& saved_v, const Tensor& saved_g,
        const Tensor& saved_norms, int64_t dim) {
    (void)saved_norms;
    const int64_t rank = saved_v.dim();
    const int64_t axis = wrap_slice_dim(dim, rank);
    const std::vector<int64_t> reduced = axes_except(axis, rank);

    // Recompute norms from saved_v so second-order derivatives capture the
    // dependence of ||v||_2 on v (saved_norms from forward is non-differentiable).
    const Tensor norms =
        (saved_v.dtype() == DType::Float16 || saved_v.dtype() == DType::BFloat16)
            ? ops::to(ops::norm(ops::to(saved_v, DType::Float32), reduced, 2.0, true),
                      saved_g.dtype())
            : ops::norm(saved_v, reduced, 2.0, true);
    const Tensor g = as_slice_broadcast(saved_g, saved_v, axis);
    const Tensor per_slice_sums =
        ops::sum(ops::mul(grad_w, saved_v), reduced, true);

    Tensor grad_v = ops::mul(
        ops::div(g, norms),
        ops::sub(grad_w, ops::mul(saved_v,
                                  ops::div(per_slice_sums,
                                           ops::mul(norms, norms)))));
    Tensor grad_g = ops::reshape(
        ops::div(per_slice_sums, norms),
        static_cast<std::vector<int64_t>>(saved_g.shape()));
    return {grad_v, grad_g};
}

}  // namespace composite

namespace cpu {
namespace {

using namespace tensorplay::parallel;

template <typename scalar_t, typename acc_t>
void weight_norm_fwd_first_dim_cpu(scalar_t* w_data, acc_t* norm_data,
                                   const scalar_t* v_data, const scalar_t* g_data,
                                   int64_t M, int64_t N) {
    const int64_t grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, N));
    parallel_for(0, M, grain, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const scalar_t* vr = v_data + i * N;
            scalar_t* wr = w_data + i * N;
            acc_t sum = acc_t(0);
            for (int64_t j = 0; j < N; ++j) {
                const acc_t val = static_cast<acc_t>(vr[j]);
                sum += val * val;
            }
            const acc_t norm_val = std::sqrt(sum);
            norm_data[i] = norm_val;
            const acc_t scale = static_cast<acc_t>(g_data[i]) / norm_val;
            for (int64_t j = 0; j < N; ++j) {
                wr[j] = static_cast<scalar_t>(static_cast<acc_t>(vr[j]) * scale);
            }
        }
    });
}

template <typename scalar_t, typename acc_t>
void weight_norm_fwd_last_dim_cpu(scalar_t* w_data, acc_t* norm_data,
                                  const scalar_t* v_data, const scalar_t* g_data,
                                  int64_t M, int64_t N) {
    std::vector<acc_t> sum_buf(static_cast<size_t>(N), acc_t(0));
    for (int64_t i = 0; i < M; ++i) {
        const scalar_t* vr = v_data + i * N;
        for (int64_t j = 0; j < N; ++j) {
            const acc_t val = static_cast<acc_t>(vr[j]);
            sum_buf[static_cast<size_t>(j)] += val * val;
        }
    }
    std::vector<acc_t> scale_buf(static_cast<size_t>(N));
    for (int64_t j = 0; j < N; ++j) {
        const acc_t norm_val = std::sqrt(sum_buf[static_cast<size_t>(j)]);
        norm_data[j] = norm_val;
        scale_buf[static_cast<size_t>(j)] = static_cast<acc_t>(g_data[j]) / norm_val;
    }
    const int64_t grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, N));
    parallel_for(0, M, grain, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const scalar_t* vr = v_data + i * N;
            scalar_t* wr = w_data + i * N;
            for (int64_t j = 0; j < N; ++j) {
                wr[j] = static_cast<scalar_t>(
                    static_cast<acc_t>(vr[j]) * scale_buf[static_cast<size_t>(j)]);
            }
        }
    });
}

template <typename scalar_t, typename acc_t>
void weight_norm_bwd_first_dim_cpu(scalar_t* gv_data, scalar_t* gg_data,
                                   const scalar_t* gw_data, const scalar_t* v_data,
                                   const scalar_t* g_data, const acc_t* norm_data,
                                   int64_t M, int64_t N) {
    const int64_t grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, N));
    parallel_for(0, M, grain, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const scalar_t* gwr = gw_data + i * N;
            const scalar_t* vr = v_data + i * N;
            scalar_t* gvr = gv_data + i * N;
            acc_t dot = acc_t(0);
            for (int64_t j = 0; j < N; ++j) {
                dot += static_cast<acc_t>(gwr[j]) * static_cast<acc_t>(vr[j]);
            }
            const acc_t rnorm = acc_t(1) / norm_data[i];
            const acc_t rnorm3 = rnorm * rnorm * rnorm;
            gg_data[i] = static_cast<scalar_t>(dot * rnorm);
            const acc_t g_val = static_cast<acc_t>(g_data[i]);
            const acc_t c1 = g_val * rnorm;
            const acc_t c2 = g_val * rnorm3 * dot;
            for (int64_t j = 0; j < N; ++j) {
                const acc_t gv = c1 * static_cast<acc_t>(gwr[j]) -
                                 c2 * static_cast<acc_t>(vr[j]);
                gvr[j] = static_cast<scalar_t>(gv);
            }
        }
    });
}

template <typename scalar_t, typename acc_t>
void weight_norm_bwd_last_dim_cpu(scalar_t* gv_data, scalar_t* gg_data,
                                  const scalar_t* gw_data, const scalar_t* v_data,
                                  const scalar_t* g_data, const acc_t* norm_data,
                                  int64_t M, int64_t N) {
    std::vector<acc_t> dot_buf(static_cast<size_t>(N), acc_t(0));
    for (int64_t i = 0; i < M; ++i) {
        const scalar_t* gwr = gw_data + i * N;
        const scalar_t* vr = v_data + i * N;
        for (int64_t j = 0; j < N; ++j) {
            dot_buf[static_cast<size_t>(j)] +=
                static_cast<acc_t>(gwr[j]) * static_cast<acc_t>(vr[j]);
        }
    }
    std::vector<acc_t> c1_buf(static_cast<size_t>(N));
    std::vector<acc_t> c2_buf(static_cast<size_t>(N));
    for (int64_t j = 0; j < N; ++j) {
        const acc_t rnorm = acc_t(1) / norm_data[j];
        const acc_t rnorm3 = rnorm * rnorm * rnorm;
        const acc_t dot = dot_buf[static_cast<size_t>(j)];
        gg_data[j] = static_cast<scalar_t>(dot * rnorm);
        const acc_t g_val = static_cast<acc_t>(g_data[j]);
        c1_buf[static_cast<size_t>(j)] = g_val * rnorm;
        c2_buf[static_cast<size_t>(j)] = g_val * rnorm3 * dot;
    }
    const int64_t grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(1, N));
    parallel_for(0, M, grain, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const scalar_t* gwr = gw_data + i * N;
            const scalar_t* vr = v_data + i * N;
            scalar_t* gvr = gv_data + i * N;
            for (int64_t j = 0; j < N; ++j) {
                const acc_t gv = c1_buf[static_cast<size_t>(j)] * static_cast<acc_t>(gwr[j]) -
                                 c2_buf[static_cast<size_t>(j)] * static_cast<acc_t>(vr[j]);
                gvr[j] = static_cast<scalar_t>(gv);
            }
        }
    });
}

bool is_fused_weight_norm_dtype(DType dt) {
    return dt == DType::Float32 || dt == DType::Float64 ||
           dt == DType::Float16 || dt == DType::BFloat16;
}

DType acc_dtype_for(DType dt) {
    return (dt == DType::Float16 || dt == DType::BFloat16) ? DType::Float32 : dt;
}

std::tuple<Tensor, Tensor> _weight_norm_interface_cpu(const Tensor& v_in,
                                                      const Tensor& g_in,
                                                      int64_t dim) {
    TP_CHECK(v_in.device() == g_in.device(),
             "weight_norm: expected the direction and the magnitude to share a device");
    const int64_t ndim = v_in.dim();
    const DType dt = v_in.dtype();
    if (!is_fused_weight_norm_dtype(dt) || g_in.dtype() != dt ||
        (dim != 0 && dim != ndim - 1) ||
        g_in.numel() != v_in.size(dim)) {
        return composite::_weight_norm_interface_native(v_in, g_in, dim);
    }
    const Tensor v = v_in.is_contiguous() ? v_in : v_in.contiguous();
    const Tensor g = g_in.is_contiguous() ? g_in : g_in.contiguous();
    const DType acc_dt = acc_dtype_for(dt);
    Tensor w = Tensor::empty(static_cast<std::vector<int64_t>>(v.shape()), dt, v.device());
    Tensor norms = Tensor::empty(static_cast<std::vector<int64_t>>(g.shape()), acc_dt, g.device());
    if (v.numel() == 0) {
        return {w, norms};
    }
    const bool first_dim = (dim == 0);
    const int64_t M = first_dim ? v.size(0) : (v.numel() / v.size(ndim - 1));
    const int64_t N = first_dim ? (v.numel() / v.size(0)) : v.size(ndim - 1);

    auto run = [&](auto scalar_tag, auto acc_tag) {
        using scalar_t = decltype(scalar_tag);
        using acc_t = decltype(acc_tag);
        if (first_dim) {
            weight_norm_fwd_first_dim_cpu<scalar_t, acc_t>(
                w.data_ptr<scalar_t>(), norms.data_ptr<acc_t>(),
                v.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(), M, N);
        } else {
            weight_norm_fwd_last_dim_cpu<scalar_t, acc_t>(
                w.data_ptr<scalar_t>(), norms.data_ptr<acc_t>(),
                v.data_ptr<scalar_t>(), g.data_ptr<scalar_t>(), M, N);
        }
    };
    switch (dt) {
        case DType::Float32: run(float{}, float{}); break;
        case DType::Float64: run(double{}, double{}); break;
        case DType::Float16: run(Half{}, float{}); break;
        case DType::BFloat16: run(BFloat16{}, float{}); break;
        default: break;
    }
    return {w, norms};
}

std::tuple<Tensor, Tensor> _weight_norm_interface_backward_cpu(
        const Tensor& grad_w_in, const Tensor& saved_v_in,
        const Tensor& saved_g_in, const Tensor& saved_norms_in, int64_t dim) {
    const int64_t ndim = saved_v_in.dim();
    const DType dt = saved_v_in.dtype();
    const DType acc_dt = acc_dtype_for(dt);
    if (!is_fused_weight_norm_dtype(dt) || grad_w_in.dtype() != dt ||
        saved_g_in.dtype() != dt || saved_norms_in.dtype() != acc_dt ||
        (dim != 0 && dim != ndim - 1) ||
        saved_g_in.numel() != saved_v_in.size(dim) ||
        saved_norms_in.numel() != saved_v_in.size(dim)) {
        return composite::_weight_norm_interface_backward_native(
            grad_w_in, saved_v_in, saved_g_in, saved_norms_in, dim);
    }
    const Tensor grad_w = grad_w_in.is_contiguous() ? grad_w_in : grad_w_in.contiguous();
    const Tensor saved_v = saved_v_in.is_contiguous() ? saved_v_in : saved_v_in.contiguous();
    const Tensor saved_g = saved_g_in.is_contiguous() ? saved_g_in : saved_g_in.contiguous();
    const Tensor saved_norms = saved_norms_in.is_contiguous() ? saved_norms_in : saved_norms_in.contiguous();

    Tensor grad_v = Tensor::empty(static_cast<std::vector<int64_t>>(saved_v.shape()), dt, saved_v.device());
    Tensor grad_g = Tensor::empty(static_cast<std::vector<int64_t>>(saved_g.shape()), dt, saved_g.device());
    if (saved_v.numel() == 0) {
        return {grad_v, grad_g};
    }
    const bool first_dim = (dim == 0);
    const int64_t M = first_dim ? saved_v.size(0) : (saved_v.numel() / saved_v.size(ndim - 1));
    const int64_t N = first_dim ? (saved_v.numel() / saved_v.size(0)) : saved_v.size(ndim - 1);

    auto run = [&](auto scalar_tag, auto acc_tag) {
        using scalar_t = decltype(scalar_tag);
        using acc_t = decltype(acc_tag);
        if (first_dim) {
            weight_norm_bwd_first_dim_cpu<scalar_t, acc_t>(
                grad_v.data_ptr<scalar_t>(), grad_g.data_ptr<scalar_t>(),
                grad_w.data_ptr<scalar_t>(), saved_v.data_ptr<scalar_t>(),
                saved_g.data_ptr<scalar_t>(), saved_norms.data_ptr<acc_t>(), M, N);
        } else {
            weight_norm_bwd_last_dim_cpu<scalar_t, acc_t>(
                grad_v.data_ptr<scalar_t>(), grad_g.data_ptr<scalar_t>(),
                grad_w.data_ptr<scalar_t>(), saved_v.data_ptr<scalar_t>(),
                saved_g.data_ptr<scalar_t>(), saved_norms.data_ptr<acc_t>(), M, N);
        }
    };
    switch (dt) {
        case DType::Float32: run(float{}, float{}); break;
        case DType::Float64: run(double{}, double{}); break;
        case DType::Float16: run(Half{}, float{}); break;
        case DType::BFloat16: run(BFloat16{}, float{}); break;
        default: break;
    }
    return {grad_v, grad_g};
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CPU, WeightNormCPUKernels) {
    m.impl("_weight_norm_interface", _weight_norm_interface_cpu);
    m.impl("_weight_norm_interface_backward", _weight_norm_interface_backward_cpu);
}

}  // namespace cpu

TENSORPLAY_LIBRARY_IMPL(Composite, WeightNormComposite) {
    m.impl("norm_except_dim", composite::norm_except_dim_native);
    m.impl("_weight_norm", composite::_weight_norm_native);
    m.impl("_weight_norm_interface", composite::_weight_norm_interface_native);
    m.impl("_weight_norm_interface_backward",
           composite::_weight_norm_interface_backward_native);
    m.impl("_weight_norm_differentiable_backward",
           composite::_weight_norm_differentiable_backward_native);
}

}  // namespace tensorplay
