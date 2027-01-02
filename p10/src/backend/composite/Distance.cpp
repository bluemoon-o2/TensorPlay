// Composite kernel: cosine_similarity.
// (clamped at eps) then dot.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "TypePromotion.h"
#include "autocast_mode.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "Autograd.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "Parallel.h"

namespace tensorplay {
namespace composite {

namespace ops = tensorplay::tpx::ops;

Tensor cosine_similarity_native(const Tensor& x1, const Tensor& x2,
                                int64_t dim, double eps) {
    const DType common = promoteTypes(x1.dtype(), x2.dtype());
    if (!isFloatingType(common)) {
        TP_THROW(RuntimeError,
                 "expected common dtype to be floating point, yet common dtype is ",
                 toString(common));
    }
    if (!(eps >= 0)) {
        TP_THROW(RuntimeError, "eps must be non-negative, got: ", eps);
    }
    // Fast fused 1-pass CPU path for contiguous same-shape non-grad inputs:
    // accumulates dot, ||x1||^2, ||x2||^2 in double so large float32 values
    // (e.g. 1e25) never overflow while avoiding 6 intermediate tensor allocs.
    if (x1.device().type() == DeviceType::CPU &&
        x2.device().type() == DeviceType::CPU &&
        !x1.requires_grad() && !x2.requires_grad() &&
        x1.dtype() == common && x2.dtype() == common &&
        x1.shape() == x2.shape() && x1.dim() >= 1 &&
        x1.is_contiguous() && x2.is_contiguous() &&
        (common == DType::Float32 || common == DType::Float64)) {
        const int64_t ndim = x1.dim();
        const int64_t d = dim < 0 ? dim + ndim : dim;
        if (d >= 0 && d < ndim) {
            int64_t outer = 1, inner = 1;
            const int64_t reduce_size = x1.size(d);
            std::vector<int64_t> out_shape;
            out_shape.reserve(static_cast<size_t>(ndim - 1));
            for (int64_t i = 0; i < ndim; ++i) {
                if (i < d) { outer *= x1.size(i); out_shape.push_back(x1.size(i)); }
                else if (i > d) { inner *= x1.size(i); out_shape.push_back(x1.size(i)); }
            }
            Tensor out = Tensor::empty(out_shape, common, x1.device());
            auto run_fused = [&](auto tag) {
                using T = std::remove_pointer_t<decltype(tag)>;
                const T* p1 = x1.data_ptr<T>();
                const T* p2 = x2.data_ptr<T>();
                T* po = out.data_ptr<T>();
                const int64_t total_out = outer * inner;
                const int64_t grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(1, reduce_size));
                if (inner == 1) {
                    tensorplay::parallel::parallel_for(0, outer, grain, [&](int64_t b, int64_t e) {
                        for (int64_t o = b; o < e; ++o) {
                            const T* r1 = p1 + o * reduce_size;
                            const T* r2 = p2 + o * reduce_size;
                            double s1 = 0.0, s2 = 0.0, dot = 0.0;
                            for (int64_t k = 0; k < reduce_size; ++k) {
                                const double v1 = static_cast<double>(r1[k]);
                                const double v2 = static_cast<double>(r2[k]);
                                s1 += v1 * v1;
                                s2 += v2 * v2;
                                dot += v1 * v2;
                            }
                            const double n1 = std::max(std::sqrt(s1), eps);
                            const double n2 = std::max(std::sqrt(s2), eps);
                            po[o] = static_cast<T>(dot / (n1 * n2));
                        }
                    });
                } else {
                    tensorplay::parallel::parallel_for(0, total_out, grain, [&](int64_t b, int64_t e) {
                        for (int64_t idx = b; idx < e; ++idx) {
                            const int64_t o = idx / inner;
                            const int64_t in_idx = idx - o * inner;
                            const int64_t base = o * reduce_size * inner + in_idx;
                            double s1 = 0.0, s2 = 0.0, dot = 0.0;
                            for (int64_t k = 0; k < reduce_size; ++k) {
                                const double v1 = static_cast<double>(p1[base + k * inner]);
                                const double v2 = static_cast<double>(p2[base + k * inner]);
                                s1 += v1 * v1;
                                s2 += v2 * v2;
                                dot += v1 * v2;
                            }
                            const double n1 = std::max(std::sqrt(s1), eps);
                            const double n2 = std::max(std::sqrt(s2), eps);
                            po[idx] = static_cast<T>(dot / (n1 * n2));
                        }
                    });
                }
            };
            if (common == DType::Float32) run_fused(static_cast<float*>(nullptr));
            else run_fused(static_cast<double*>(nullptr));
            return out;
        }
    }
    // The conversions record themselves, so a gradient reaches each operand
    // in its own type.
    Tensor a = tpx::to(x1, common);
    Tensor b = tpx::to(x2, common);
    // Keep CUDA reductions and normalization in the operand dtype (avoiding
    // FP64 upcasts on Float32 and full-tensor FP32 casts on Float16/BFloat16);
    // the norm kernels already accumulate in float for reduced floating types.
    if (a.device().type() == DeviceType::CUDA) {
        const Tensor n1 = ops::clamp_min(ops::norm(a, {dim}, 2.0, true), Scalar(eps));
        const Tensor n2 = ops::clamp_min(ops::norm(b, {dim}, 2.0, true), Scalar(eps));
        return ops::sum(ops::mul(ops::div(a, n1), ops::div(b, n2)), {dim}, false);
    }
    const bool double_acc =
        a.device().type() == DeviceType::CPU &&
        common != DType::Float16 && common != DType::BFloat16;
    const DType acc = double_acc ? DType::Float64 : DType::Float32;
    const Tensor n1 = tpx::to(ops::clamp_min(ops::norm(tpx::to(a, acc), {dim}, 2.0, true), Scalar(eps)), common);
    const Tensor n2 = tpx::to(ops::clamp_min(ops::norm(tpx::to(b, acc), {dim}, 2.0, true), Scalar(eps)), common);
    return ops::sum(ops::mul(ops::div(a, n1), ops::div(b, n2)), {dim}, false);
}

// Pairwise p-norm distances.  2-D (N, D) x (M, D) and batched 3-D
// (B, N, D) x (B, M, D) inputs are supported; the pairwise difference tensor
// is (B, N, M, D) and the norm reduces over the last axis.  p in {0, 1, 2,
// inf} takes direct reductions, any other positive p composes
// sum(|d|^p)^(1/p).  compute_mode only selects between mathematically
// equivalent evaluation orders for p == 2 and is accepted for signature
// compatibility.
Tensor cdist_native(const Tensor& x1, const Tensor& x2, double p,
                    std::optional<int64_t> /*compute_mode*/) {
    if (x1.dim() < 2 || x1.dim() != x2.dim() || x1.dim() > 3) {
        TP_THROW(RuntimeError,
                 "cdist(): expects 2-D or matching-batch 3-D inputs, got ",
                 x1.dim(), " and ", x2.dim(), " dims");
    }
    const DType common = promoteTypes(x1.dtype(), x2.dtype());
    if (!isFloatingType(common)) {
        TP_THROW(RuntimeError,
                 "cdist(): expected floating-point inputs, got ",
                 toString(common));
    }
    // The conversions record themselves, so a gradient reaches each operand
    // in its own type.
    Tensor a = tpx::to(x1, common);
    Tensor b = tpx::to(x2, common);
    const bool batched = a.dim() == 3;
    if (!batched) {
        a = ops::unsqueeze(a, 0);
        b = ops::unsqueeze(b, 0);
    }
    const Tensor diff = ops::sub(ops::unsqueeze(a, 2), ops::unsqueeze(b, 1));
    Tensor d;
    if (p == 2) {
        d = ops::sqrt(ops::sum(ops::mul(diff, diff), {-1}, false));
    } else if (p == 1) {
        d = ops::sum(ops::abs(diff), {-1}, false);
    } else if (p == 0) {
        d = ops::sum(ops::ne(diff, Scalar(0)).to(common), {-1}, false);
    } else if (p == std::numeric_limits<double>::infinity()) {
        d = ops::amax(ops::abs(diff), {-1}, false);
    } else if (p > 0) {
        d = ops::pow(ops::sum(ops::pow(ops::abs(diff), Scalar(p)), {-1}, false),
                     Scalar(1.0 / p));
    } else {
        TP_THROW(NotImplementedError,
                 "cdist(): composite kernel supports p in [0, inf], got ", p);
    }
    return batched ? d : ops::squeeze(d, 0);
}

namespace {

// How each p-norm distance moves with the first point of its pair, per
// coordinate: sign(diff) |diff|^(p-1) / dist^(p-1), with p = 0, 1, 2 and
// infinity written out.  A zero distance passes nothing back.
Tensor distance_slope(const Tensor& diff, const Tensor& dist, double p) {
    if (p == 0) return ops::zeros_like(diff);
    if (p == 1) return ops::sign(diff);
    const Tensor at_zero = ops::eq(dist, Scalar(0));
    const Tensor none = ops::zeros_like(diff);
    if (p == 2) return ops::where(at_zero, none, ops::div(diff, dist));
    if (p == std::numeric_limits<double>::infinity()) {
        return ops::mul(ops::sign(diff), ops::eq(ops::abs(diff), dist).to(diff.dtype()));
    }
    const Tensor slope = ops::div(
        ops::mul(ops::sign(diff), ops::pow(ops::abs(diff), Scalar(p - 1))),
        ops::pow(dist, Scalar(p - 1)));
    return ops::where(at_zero, none, slope);
}

} // namespace

// The gradient of cdist with respect to x1: each row of x1 gathers the slopes
// of its distances to every row of x2, weighted by the gradient arriving for
// each distance.  (The gradient for x2 is the same question asked the other
// way round.)
//
// For p == 2 the slope is (x1 - x2) / d, so the whole gather collapses to
//   g_i = x1_i * sum_j(grad_ij / d_ij) - sum_j(grad_ij / d_ij) x2_j,
// a row sum plus one matmul.  The generic expression below materialises the
// (N, M, D) difference tensor instead; at 256x256 pairs that is 16.7M floats
// and several elementwise passes over it, which is why the op sat ~80x behind.
Tensor _cdist_backward_native(const Tensor& grad, const Tensor& x1, const Tensor& x2,
                              double p, const Tensor& cdist) {
    // Preserve x1/x2 dtype for internal matmul when backward runs inside autocast.
    ::tensorplay::autocast::ExcludeAutocastGuard no_autocast(x1.device().type());
    if (p == 2) {
        const Tensor safe_dist = ops::where(
            ops::eq(cdist, Scalar(0)), ops::ones_like(cdist), cdist);
        const Tensor inv_dist = ops::div(grad, safe_dist);
        const Tensor row_sum = ops::sum(inv_dist, {-1}, true);
        return ops::sub(ops::mul(x1, row_sum), ops::matmul(inv_dist, x2));
    }
    const Tensor diff = ops::sub(ops::unsqueeze(x1, -2), ops::unsqueeze(x2, -3));
    const Tensor slope = distance_slope(diff, ops::unsqueeze(cdist, -1), p);
    return ops::sum(ops::mul(slope, ops::unsqueeze(grad, -1)), {-2}, false);
}

// pdist lists the distances of row pairs (i, j), i < j, in row order; both
// rows of a pair move with it, so the condensed gradient and distances are
// laid out as symmetric matrices and differentiated as cdist of the rows
// against themselves.
Tensor _pdist_backward_native(const Tensor& grad, const Tensor& self, double p,
                              const Tensor& pdist) {
    const int64_t n = self.size(0);
    if (n < 2 || grad.numel() == 0) return ops::zeros_like(self);
    // The kept entries above the leading diagonal are also the order pdist
    // lists its distances in, so scattering the condensed vectors through that
    // band fills the plane without naming a pair per entry.
    const Tensor blank = ops::zeros({n, n}, grad.dtype(), grad.device());
    const Tensor band = ops::ne(
        ops::triu(ops::ones({n, n}, grad.dtype(), grad.device()), 1),
        Scalar(0));
    const Tensor g = ops::masked_scatter(blank, band, grad);
    const Tensor d = ops::masked_scatter(blank, band, pdist);
    return _cdist_backward_native(ops::add(g, ops::transpose(g, 0, 1)), self, self, p,
                                  ops::add(d, ops::transpose(d, 0, 1)));
}

// The distance between two payloads is the norm of their difference, folded
// over every axis.
Tensor dist_native(const Tensor& self, const Tensor& other, const Scalar& p) {
    return ops::norm(ops::sub(self, other), p.toDouble());
}

// The condensed pairwise distances of the rows of one payload: the full
// distance plane of the rows against themselves keeps only the entries above
// the leading diagonal, which is exactly the row order pdist lists them in.
Tensor pdist_native(const Tensor& self, double p) {
    TP_CHECK(
        self.dim() == 2, "pdist(): expected a 2-D input, got ", self.dim(),
        " dims");
    const int64_t n = self.size(0);
    const Tensor plane = ops::cdist(self, self, p, std::nullopt);
    const Tensor above = ops::triu(ops::ones_like(plane), 1);
    return ops::masked_select(plane, ops::ne(above, Scalar(0)));
}

TENSORPLAY_LIBRARY_IMPL(Composite, DistanceComposite) {
    m.impl("_cdist_backward", _cdist_backward_native);
    m.impl("_pdist_backward", _pdist_backward_native);
    m.impl("cosine_similarity", cosine_similarity_native);
    m.impl("cdist", cdist_native);
    m.impl("dist", dist_native);
    m.impl("pdist", pdist_native);
}

} // namespace composite
} // namespace tensorplay
