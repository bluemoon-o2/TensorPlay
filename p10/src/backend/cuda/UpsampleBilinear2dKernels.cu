#include "QuantNative.h"
// Upsampling CUDA kernels: bilinear interpolation of 2-D planes together with the
// antialiased 2-D path, whose separable filter tables serve both the
// bilinear and the bicubic entry points.
//
// Kernels operate on contiguous NCT(D)HW tensors.  The linear/bicubic
// backwards accumulate with atomicAdd, so their reduction order (and
// therefore bit-exact results) is nondeterministic across runs.

#include "UpsampleCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Context.h"
#include "CUDARuntime.h"
#include "Utils.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "Atomic.cuh"
#include "OutWrite.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace tensorplay {
namespace cuda {
namespace {

template <typename accscalar_t, typename scalar_t>
__global__ void upsample_bilinear2d_out_frame(
    const int64_t num_kernels,
    const accscalar_t rheight, const accscalar_t rwidth,
    const bool align_corners,
    const scalar_t* idata, scalar_t* odata,
    const int64_t batchsize, const int64_t channels,
    const int64_t height1, const int64_t width1,
    const int64_t height2, const int64_t width2) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= num_kernels) return;

    const int64_t w2 = index % width2;
    const int64_t h2 = index / width2;

    const accscalar_t h1r = area_pixel_compute_source_index(rheight, h2, align_corners, /*cubic=*/false);
    const int64_t h1 = static_cast<int64_t>(h1r);
    const int64_t h1p = (h1 < height1 - 1) ? 1 : 0;
    const accscalar_t h1lambda = h1r - static_cast<accscalar_t>(h1);
    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;

    const accscalar_t w1r = area_pixel_compute_source_index(rwidth, w2, align_corners, /*cubic=*/false);
    const int64_t w1 = static_cast<int64_t>(w1r);
    const int64_t w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - static_cast<accscalar_t>(w1);
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;

    using accscalar_pack_t = accscalar_t;
    for (int64_t n = 0; n < batchsize; ++n) {
        for (int64_t c = 0; c < channels; ++c) {
            const scalar_t* iptr = idata + (n * channels + c) * height1 * width1;
            const accscalar_pack_t val = h0lambda *
                    (w0lambda * static_cast<accscalar_t>(iptr[h1 * width1 + w1]) +
                     w1lambda * static_cast<accscalar_t>(iptr[h1 * width1 + w1 + w1p])) +
                h1lambda *
                    (w0lambda * static_cast<accscalar_t>(iptr[(h1 + h1p) * width1 + w1]) +
                     w1lambda * static_cast<accscalar_t>(iptr[(h1 + h1p) * width1 + w1 + w1p]));
            odata[(n * channels + c) * height2 * width2 + h2 * width2 + w2] = static_cast<scalar_t>(val);
        }
    }
}

template <typename accscalar_t, typename scalar_t>
__global__ void upsample_bilinear2d_backward_out_frame(
    const int64_t o_numel,
    const accscalar_t rheight, const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* idata, const scalar_t* odata,
    const int64_t batchsize, const int64_t channels,
    const int64_t height1, const int64_t width1,
    const int64_t height2, const int64_t width2) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= o_numel) return;

    // (non-ROCm branch).
    const int64_t w2 = index % width2;
    const int64_t h2 = (index / width2) % height2;
    const int64_t n_c = index / (height2 * width2);

    const accscalar_t h1r = area_pixel_compute_source_index(rheight, h2, align_corners, false);
    const int64_t h1 = static_cast<int64_t>(h1r);
    const int64_t h1p = (h1 < height1 - 1) ? 1 : 0;
    const accscalar_t h1lambda = h1r - static_cast<accscalar_t>(h1);
    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;

    const accscalar_t w1r = area_pixel_compute_source_index(rwidth, w2, align_corners, false);
    const int64_t w1 = static_cast<int64_t>(w1r);
    const int64_t w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - static_cast<accscalar_t>(w1);
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;

    const accscalar_t val = static_cast<accscalar_t>(odata[n_c * height2 * width2 + h2 * width2 + w2]);
    scalar_t* base = idata + n_c * height1 * width1;
    atomicAdd(base + h1 * width1 + w1, static_cast<scalar_t>(h0lambda * w0lambda * val));
    atomicAdd(base + h1 * width1 + w1 + w1p, static_cast<scalar_t>(h0lambda * w1lambda * val));
    atomicAdd(base + (h1 + h1p) * width1 + w1, static_cast<scalar_t>(h1lambda * w0lambda * val));
    atomicAdd(base + (h1 + h1p) * width1 + w1 + w1p, static_cast<scalar_t>(h1lambda * w1lambda * val));
}

Tensor upsample_bilinear2d_cuda(const Tensor& self, const std::vector<int64_t>& output_size, bool align_corners, std::optional<double> scales_h, std::optional<double> scales_w) {
    if (self.impl()->quantizer()) return quant::resize_cuda(self, output_size, {scales_h, scales_w}, false, true, align_corners);
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t batchsize = in.size(0), channels = in.size(1);
    const int64_t height1 = in.size(2), width1 = in.size(3);
    const int64_t height2 = output_size[0], width2 = output_size[1];
    if (in.numel() == 0 || height2 == 0 || width2 == 0) return result;
    UP_DISPATCH(in, {
        dim3 block, grid;
        launch_dims(height2 * width2, block, grid);
        upsample_bilinear2d_out_frame<accscalar_t, scalar_t><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            height2 * width2,
            area_pixel_compute_scale_h<accscalar_t>(height1, height2, align_corners, scales_h),
            area_pixel_compute_scale_h<accscalar_t>(width1, width2, align_corners, scales_w),
            align_corners,
            in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(),
            batchsize, channels, height1, width1, height2, width2);
    });
    CUDA_CHECK(cudaGetLastError());
    return result;
}

// Exact zero-atomic 2x bilinear backward gather for align_corners=false,
// H2 = 2*H1, W2 = 2*W1, rheight = 0.5, rwidth = 0.5 (H1 >= 2, W1 >= 2).
// Each block loads one (8x32 -> 18x66) tile into shared memory and performs
// the separable 4-tap reduction in accscalar_t.
template <typename accscalar_t, typename scalar_t>
__global__ void upsample_bilinear2d_bwd_2x_gather_kernel(
    const accscalar_t* __restrict__ /*unused*/,
    const scalar_t* __restrict__ odata,
    scalar_t* __restrict__ idata,
    const int nc_total,
    const int height1, const int width1,
    const int height2, const int width2) {
    constexpr int kTileW = 32;
    constexpr int kTileH = 8;
    constexpr int kInW = 2 * kTileW + 2;   // 66
    constexpr int kInH = 2 * kTileH + 2;   // 18
    __shared__ accscalar_t smem[kInH][kInW + 2];

    const int w1_base = static_cast<int>(blockIdx.x) * kTileW;
    const int h1_base = static_cast<int>(blockIdx.y) * kTileH;
    const int h2_base = 2 * h1_base - 1;
    const int w2_base = 2 * w1_base - 1;
    const int tid = static_cast<int>(threadIdx.y) * kTileW + static_cast<int>(threadIdx.x);
    constexpr int kThreads = kTileW * kTileH;
    constexpr int kLoadCount = kInH * kInW;
    const int64_t plane_in = static_cast<int64_t>(height1) * width1;
    const int64_t plane_out = static_cast<int64_t>(height2) * width2;

    const int h1 = h1_base + static_cast<int>(threadIdx.y);
    const int w1 = w1_base + static_cast<int>(threadIdx.x);
    const int sy = 2 * static_cast<int>(threadIdx.y);
    const int sx = 2 * static_cast<int>(threadIdx.x);
    const accscalar_t wh0 = accscalar_t(0.25);
    const accscalar_t wh1 = (h1 == 0) ? accscalar_t(1.0) : accscalar_t(0.75);
    const accscalar_t wh2 = (h1 == height1 - 1) ? accscalar_t(1.0) : accscalar_t(0.75);
    const accscalar_t wh3 = accscalar_t(0.25);
    const accscalar_t ww0 = accscalar_t(0.25);
    const accscalar_t ww1 = (w1 == 0) ? accscalar_t(1.0) : accscalar_t(0.75);
    const accscalar_t ww2 = (w1 == width1 - 1) ? accscalar_t(1.0) : accscalar_t(0.75);
    const accscalar_t ww3 = accscalar_t(0.25);

    for (int nc = static_cast<int>(blockIdx.z); nc < nc_total;
         nc += static_cast<int>(gridDim.z)) {
        const scalar_t* oplane = odata + static_cast<int64_t>(nc) * plane_out;
        for (int idx = tid; idx < kLoadCount; idx += kThreads) {
            const int lr = idx / kInW;
            const int lc = idx - lr * kInW;
            const int gh = h2_base + lr;
            const int gw = w2_base + lc;
            accscalar_t v = accscalar_t(0);
            if (static_cast<unsigned>(gh) < static_cast<unsigned>(height2) &&
                static_cast<unsigned>(gw) < static_cast<unsigned>(width2)) {
                v = static_cast<accscalar_t>(
                    oplane[static_cast<int64_t>(gh) * width2 + gw]);
            }
            smem[lr][lc] = v;
        }
        __syncthreads();
        if (h1 < height1 && w1 < width1) {
            const accscalar_t s0 =
                ww0 * smem[sy + 0][sx + 0] + ww1 * smem[sy + 0][sx + 1] +
                ww2 * smem[sy + 0][sx + 2] + ww3 * smem[sy + 0][sx + 3];
            const accscalar_t s1 =
                ww0 * smem[sy + 1][sx + 0] + ww1 * smem[sy + 1][sx + 1] +
                ww2 * smem[sy + 1][sx + 2] + ww3 * smem[sy + 1][sx + 3];
            const accscalar_t s2 =
                ww0 * smem[sy + 2][sx + 0] + ww1 * smem[sy + 2][sx + 1] +
                ww2 * smem[sy + 2][sx + 2] + ww3 * smem[sy + 2][sx + 3];
            const accscalar_t s3 =
                ww0 * smem[sy + 3][sx + 0] + ww1 * smem[sy + 3][sx + 1] +
                ww2 * smem[sy + 3][sx + 2] + ww3 * smem[sy + 3][sx + 3];
            idata[static_cast<int64_t>(nc) * plane_in +
                  static_cast<int64_t>(h1) * width1 + w1] =
                static_cast<scalar_t>(wh0 * s0 + wh1 * s1 + wh2 * s2 + wh3 * s3);
        }
        __syncthreads();
    }
}

template <typename accscalar_t>
__device__ __forceinline__ void bilinear_bwd_output_range(
    int input_pos, accscalar_t scale, int output_size, bool align_corners,
    int& min_out, int& max_out) {
    if (scale == accscalar_t(0)) {
        min_out = 0;
        max_out = output_size - 1;
        return;
    }
    accscalar_t lo, hi;
    if (align_corners) {
        lo = static_cast<accscalar_t>(input_pos - 1) / scale;
        hi = static_cast<accscalar_t>(input_pos + 1) / scale;
    } else {
        lo = (static_cast<accscalar_t>(input_pos) - accscalar_t(0.5)) / scale -
             accscalar_t(0.5);
        hi = (static_cast<accscalar_t>(input_pos) + accscalar_t(1.5)) / scale -
             accscalar_t(0.5);
    }
    min_out = max(0, static_cast<int>(floor(lo)) - 1);
    max_out = min(output_size - 1, static_cast<int>(ceil(hi)) + 1);
}

// General deterministic gather backward: no atomics and no zero-init memset.
template <typename accscalar_t, typename scalar_t>
__global__ void upsample_bilinear2d_bwd_gather_kernel(
    const accscalar_t rheight, const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata, const scalar_t* __restrict__ odata,
    const int64_t nc_total,
    const int height1, const int width1,
    const int height2, const int width2) {
    const int w1 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                   static_cast<int>(threadIdx.x);
    const int h1 = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
                   static_cast<int>(threadIdx.y);
    if (h1 >= height1 || w1 >= width1) return;

    int h2_min, h2_max, w2_min, w2_max;
    bilinear_bwd_output_range<accscalar_t>(
        h1, rheight, height2, align_corners, h2_min, h2_max);
    bilinear_bwd_output_range<accscalar_t>(
        w1, rwidth, width2, align_corners, w2_min, w2_max);
    // Boundary pixels absorb all clamped source coordinates past the edge.
    if (h1 == 0) h2_min = 0;
    if (h1 == height1 - 1) h2_max = height2 - 1;
    if (w1 == 0) w2_min = 0;
    if (w1 == width1 - 1) w2_max = width2 - 1;

    const int64_t plane_in = static_cast<int64_t>(height1) * width1;
    const int64_t plane_out = static_cast<int64_t>(height2) * width2;
    for (int64_t nc = static_cast<int64_t>(blockIdx.z); nc < nc_total;
         nc += static_cast<int64_t>(gridDim.z)) {
        const scalar_t* oplane = odata + nc * plane_out;
        accscalar_t grad_sum = accscalar_t(0);
        for (int h2 = h2_min; h2 <= h2_max; ++h2) {
            const accscalar_t h1r = area_pixel_compute_source_index(
                rheight, static_cast<int64_t>(h2), align_corners, /*cubic=*/false);
            const int h1_base = static_cast<int>(h1r);
            const int h1p = (h1_base < height1 - 1) ? 1 : 0;
            const accscalar_t h1lambda = h1r - static_cast<accscalar_t>(h1_base);
            const accscalar_t h0lambda = accscalar_t(1) - h1lambda;
            accscalar_t wh = accscalar_t(0);
            if (h1 == h1_base) wh += h0lambda;
            if (h1 == h1_base + h1p) wh += h1lambda;
            if (wh == accscalar_t(0)) continue;
            const scalar_t* orow = oplane + static_cast<int64_t>(h2) * width2;
            accscalar_t row_sum = accscalar_t(0);
            for (int w2 = w2_min; w2 <= w2_max; ++w2) {
                const accscalar_t w1r = area_pixel_compute_source_index(
                    rwidth, static_cast<int64_t>(w2), align_corners, /*cubic=*/false);
                const int w1_base = static_cast<int>(w1r);
                const int w1p = (w1_base < width1 - 1) ? 1 : 0;
                const accscalar_t w1lambda = w1r - static_cast<accscalar_t>(w1_base);
                const accscalar_t w0lambda = accscalar_t(1) - w1lambda;
                accscalar_t ww = accscalar_t(0);
                if (w1 == w1_base) ww += w0lambda;
                if (w1 == w1_base + w1p) ww += w1lambda;
                if (ww != accscalar_t(0)) {
                    row_sum += ww * static_cast<accscalar_t>(orow[w2]);
                }
            }
            grad_sum += wh * row_sum;
        }
        idata[nc * plane_in + static_cast<int64_t>(h1) * width1 + w1] =
            static_cast<scalar_t>(grad_sum);
    }
}

Tensor upsample_bilinear2d_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size, const std::vector<int64_t>& input_size, bool align_corners, std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    const int64_t batchsize = go.size(0), channels = go.size(1);
    const int64_t height1 = input_size[2], width1 = input_size[3];
    const int64_t height2 = output_size[0], width2 = output_size[1];
    const int64_t nc_total = batchsize * channels;
    const auto stream = getCurrentCUDAStream().stream();
    if (go.numel() == 0 || height2 * width2 == 0 || height1 * width1 == 0) {
        return Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    }
    const bool fit_i32 =
        nc_total <= std::numeric_limits<int>::max() &&
        height1 <= std::numeric_limits<int>::max() &&
        width1 <= std::numeric_limits<int>::max() &&
        height2 <= std::numeric_limits<int>::max() &&
        width2 <= std::numeric_limits<int>::max();
    if (fit_i32) {
        bool launched = false;
        Tensor grad_input = Tensor::empty(grad_input_shape(go, input_size), go.dtype(), go.device());
        UP_DISPATCH(go, {
            const accscalar_t rheight = area_pixel_compute_scale_h<accscalar_t>(
                height1, height2, align_corners, scales_h);
            const accscalar_t rwidth = area_pixel_compute_scale_h<accscalar_t>(
                width1, width2, align_corners, scales_w);
            const bool exact_2x =
                !align_corners && height1 >= 2 && width1 >= 2 &&
                height2 == 2 * height1 && width2 == 2 * width1 &&
                rheight == static_cast<accscalar_t>(0.5) &&
                rwidth == static_cast<accscalar_t>(0.5);
            const bool gather_ok =
                exact_2x ||
                (height1 >= 2 && width1 >= 2 &&
                 rheight >= static_cast<accscalar_t>(0.05) &&
                 rwidth >= static_cast<accscalar_t>(0.05) &&
                 rheight <= static_cast<accscalar_t>(20.0) &&
                 rwidth <= static_cast<accscalar_t>(20.0));
            if (exact_2x) {
                const dim3 block(32, 8);
                const unsigned gz = static_cast<unsigned>(
                    std::min<int64_t>(nc_total, 65535));
                const dim3 grid(
                    static_cast<unsigned>((width1 + 31) / 32),
                    static_cast<unsigned>((height1 + 7) / 8),
                    gz);
                upsample_bilinear2d_bwd_2x_gather_kernel<accscalar_t, scalar_t>
                    <<<grid, block, 0, stream>>>(
                        nullptr, go.data_ptr<scalar_t>(), grad_input.data_ptr<scalar_t>(),
                        static_cast<int>(nc_total),
                        static_cast<int>(height1), static_cast<int>(width1),
                        static_cast<int>(height2), static_cast<int>(width2));
                launched = true;
            } else if (gather_ok) {
                const dim3 block(32, 8);
                const unsigned gz = static_cast<unsigned>(
                    std::min<int64_t>(nc_total, 65535));
                const dim3 grid(
                    static_cast<unsigned>((width1 + 31) / 32),
                    static_cast<unsigned>((height1 + 7) / 8),
                    gz);
                upsample_bilinear2d_bwd_gather_kernel<accscalar_t, scalar_t>
                    <<<grid, block, 0, stream>>>(
                        rheight, rwidth, align_corners,
                        grad_input.data_ptr<scalar_t>(), go.data_ptr<scalar_t>(),
                        nc_total,
                        static_cast<int>(height1), static_cast<int>(width1),
                        static_cast<int>(height2), static_cast<int>(width2));
                launched = true;
            }
        });
        if (launched) {
            CUDA_CHECK(cudaGetLastError());
            return grad_input;
        }
    }
    // Extreme scale ratios fall back to scatter accumulation.
    globalContext().alertNotDeterministic("upsample_bilinear2d_backward_cuda");
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    UP_DISPATCH(go, {
        dim3 block, grid;
        launch_dims(batchsize * channels * height2 * width2, block, grid);
        upsample_bilinear2d_backward_out_frame<accscalar_t, scalar_t><<<grid, block, 0, stream>>>(
            batchsize * channels * height2 * width2,
            area_pixel_compute_scale_h<accscalar_t>(height1, height2, align_corners, scales_h),
            area_pixel_compute_scale_h<accscalar_t>(width1, width2, align_corners, scales_w),
            align_corners,
            grad_input.data_ptr<scalar_t>(), go.data_ptr<scalar_t>(),
            batchsize, channels, height1, width1, height2, width2);
    });
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
}

__device__ __forceinline__ double aa_triangle_d(double x) {
    x = fabs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

// Keys cubic convolution (a = -0.5); the antialias path uses the Keys kernel
// for PIL compatibility, unlike the non-antialias bicubic path (a = -0.75).
__device__ __forceinline__ double aa_cubic_d(double x) {
    constexpr double A = -0.5;
    x = fabs(x);
    if (x < 1.0) return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    if (x < 2.0) return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    return 0.0;
}

inline double aa_axis_scale_h(int64_t in_size, int64_t out_size, bool align_corners,
                              const std::optional<double>& scale) {
    if (align_corners) {
        return out_size > 1
            ? static_cast<double>(in_size - 1) / static_cast<double>(out_size - 1)
            : 0.0;
    }
    return (scale.has_value() && scale.value() > 0.)
        ? 1.0 / scale.value()
        : static_cast<double>(in_size) / static_cast<double>(out_size);
}

struct AaTablesDevice {
    int64_t max_taps = 0;
    Tensor begins;   // Int64 [out_size]
    Tensor taps;     // Int64 [out_size]
    Tensor weights;  // accscalar dtype [out_size * max_taps]
};

template <typename accscalar_t, bool IsCubic>
__global__ void aa_build_tables_kernel(
    int64_t in_size, int64_t out_size, int64_t max_taps,
    double scale, double support, double invscale,
    int64_t* begins, int64_t* taps, accscalar_t* weights) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= out_size) return;
    const double center = scale * (static_cast<double>(i) + 0.5);
    const int64_t lo_raw = static_cast<int64_t>(center - support + 0.5);
    const int64_t lo = lo_raw > 0 ? lo_raw : 0;
    const int64_t hi_raw = static_cast<int64_t>(center + support + 0.5);
    const int64_t hi = hi_raw < in_size ? hi_raw : in_size;
    int64_t n = hi - lo;
    if (n < 0) n = 0;
    if (n > max_taps) n = max_taps;
    double total = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        const double arg = (static_cast<double>(j + lo) - center + 0.5) * invscale;
        total += IsCubic ? aa_cubic_d(arg) : aa_triangle_d(arg);
    }
    accscalar_t* w_row = weights + static_cast<size_t>(i) * max_taps;
    for (int64_t j = 0; j < n; ++j) {
        const double arg = (static_cast<double>(j + lo) - center + 0.5) * invscale;
        const double w = IsCubic ? aa_cubic_d(arg) : aa_triangle_d(arg);
        w_row[j] = static_cast<accscalar_t>(total != 0.0 ? w / total : 0.0);
    }
    for (int64_t j = n; j < max_taps; ++j) {
        w_row[j] = static_cast<accscalar_t>(0);
    }
    begins[i] = lo;
    taps[i] = n;
}

template <typename accscalar_t>
AaTablesDevice aa_make_tables(const Tensor& proto, int64_t in_size, int64_t out_size,
                              double scale, int taps_half, bool is_cubic) {
    const double support = (scale >= 1.0) ? static_cast<double>(taps_half) * scale
                                          : static_cast<double>(taps_half);
    const int64_t max_taps = static_cast<int64_t>(std::ceil(support)) * 2 + 1;
    const double invscale = (scale >= 1.0) ? 1.0 / scale : 1.0;
    AaTablesDevice t;
    t.max_taps = max_taps;
    t.begins = Tensor::empty({out_size}, DType::Int64, proto.device());
    t.taps = Tensor::empty({out_size}, DType::Int64, proto.device());
    t.weights = Tensor::empty({out_size * max_taps},
                              std::is_same<accscalar_t, float>::value ? DType::Float32 : DType::Float64,
                              proto.device());
    if (out_size > 0) {
        dim3 block, grid;
        launch_dims(out_size, block, grid);
        const cudaStream_t stream = getCurrentCUDAStream().stream();
        if (is_cubic) {
            aa_build_tables_kernel<accscalar_t, true><<<grid, block, 0, stream>>>(
                in_size, out_size, max_taps, scale, support, invscale,
                t.begins.data_ptr<int64_t>(), t.taps.data_ptr<int64_t>(),
                t.weights.data_ptr<accscalar_t>());
        } else {
            aa_build_tables_kernel<accscalar_t, false><<<grid, block, 0, stream>>>(
                in_size, out_size, max_taps, scale, support, invscale,
                t.begins.data_ptr<int64_t>(), t.taps.data_ptr<int64_t>(),
                t.weights.data_ptr<accscalar_t>());
        }
        CUDA_CHECK(cudaGetLastError());
    }
    return t;
}

template <typename accscalar_t, typename scalar_t>
__global__ void aa_2d_horizontal_frame(
    const int64_t total, const int64_t W1, const int64_t W2, const int64_t max_taps,
    const int64_t* begins, const int64_t* taps, const accscalar_t* weights,
    const scalar_t* in, scalar_t* scratch) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int64_t w2 = index % W2;
    const int64_t h1nc = index / W2;  // h1 plus the (n, c) plane offset
    const int64_t lo = begins[w2];
    const int64_t n = taps[w2];
    const accscalar_t* w = weights + static_cast<size_t>(w2) * max_taps;
    const scalar_t* src = in + h1nc * W1;
    accscalar_t acc = 0;
    for (int64_t j = 0; j < n; ++j) acc += w[j] * static_cast<accscalar_t>(src[lo + j]);
    scratch[index] = static_cast<scalar_t>(acc);
}

template <typename accscalar_t, typename scalar_t>
__global__ void aa_2d_vertical_frame(
    const int64_t total, const int64_t H1, const int64_t H2, const int64_t W2,
    const int64_t max_taps,
    const int64_t* begins, const int64_t* taps, const accscalar_t* weights,
    const scalar_t* scratch, scalar_t* out) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int64_t w2 = index % W2;
    const int64_t h2 = (index / W2) % H2;
    const int64_t nc = index / (W2 * H2);
    const int64_t lo = begins[h2];
    const int64_t n = taps[h2];
    const accscalar_t* w = weights + static_cast<size_t>(h2) * max_taps;
    accscalar_t acc = 0;
    for (int64_t k = 0; k < n; ++k)
        acc += w[k] * static_cast<accscalar_t>(scratch[(nc * H1 + lo + k) * W2 + w2]);
    out[index] = static_cast<scalar_t>(acc);
}

template <typename accscalar_t, typename scalar_t>
__global__ void aa_2d_backward_frame(
    const int64_t total, const int64_t H1, const int64_t W1,
    const int64_t H2, const int64_t W2,
    const int64_t max_taps_h, const int64_t max_taps_w,
    const int64_t* begins_h, const int64_t* taps_h, const accscalar_t* weights_h,
    const int64_t* begins_w, const int64_t* taps_w, const accscalar_t* weights_w,
    const scalar_t* go, scalar_t* gi) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int64_t w2 = index % W2;
    const int64_t h2 = (index / W2) % H2;
    const int64_t nc = index / (W2 * H2);
    const accscalar_t g = static_cast<accscalar_t>(go[index]);
    if (g == static_cast<accscalar_t>(0)) return;
    const int64_t ylo = begins_h[h2];
    const int64_t yn = taps_h[h2];
    const int64_t xlo = begins_w[w2];
    const int64_t xn = taps_w[w2];
    const accscalar_t* wy = weights_h + static_cast<size_t>(h2) * max_taps_h;
    const accscalar_t* wx = weights_w + static_cast<size_t>(w2) * max_taps_w;
    scalar_t* base = gi + nc * H1 * W1;
    for (int64_t k = 0; k < yn; ++k) {
        const accscalar_t gy = wy[k] * g;
        scalar_t* row = base + (ylo + k) * W1;
        for (int64_t j = 0; j < xn; ++j)
            atomicAdd(row + xlo + j, static_cast<scalar_t>(wx[j] * gy));
    }
}

Tensor aa_2d_forward_cuda(const Tensor& in, const std::vector<int64_t>& output_size,
                          bool align_corners, const std::optional<double>& scales_h,
                          const std::optional<double>& scales_w,
                          int taps_half, bool is_cubic) {
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t H1 = in.size(2), W1 = in.size(3);
    const int64_t H2 = output_size[0], W2 = output_size[1];
    if (in.numel() == 0 || H2 == 0 || W2 == 0) return result;
    Tensor scratch = Tensor::empty({N * C * H1 * W2}, in.dtype(), in.device());
    const double sh = aa_axis_scale_h(H1, H2, align_corners, scales_h);
    const double sw = aa_axis_scale_h(W1, W2, align_corners, scales_w);
    UP_DISPATCH(in, {
        const AaTablesDevice th = aa_make_tables<accscalar_t>(in, H1, H2, sh, taps_half, is_cubic);
        const AaTablesDevice tw = aa_make_tables<accscalar_t>(in, W1, W2, sw, taps_half, is_cubic);
        dim3 block, grid;
        launch_dims(N * C * H1 * W2, block, grid);
        aa_2d_horizontal_frame<accscalar_t, scalar_t><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            N * C * H1 * W2, W1, W2, tw.max_taps,
            tw.begins.data_ptr<int64_t>(), tw.taps.data_ptr<int64_t>(),
            tw.weights.data_ptr<accscalar_t>(), in.data_ptr<scalar_t>(),
            scratch.data_ptr<scalar_t>());
        launch_dims(N * C * H2 * W2, block, grid);
        aa_2d_vertical_frame<accscalar_t, scalar_t><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            N * C * H2 * W2, H1, H2, W2, th.max_taps,
            th.begins.data_ptr<int64_t>(), th.taps.data_ptr<int64_t>(),
            th.weights.data_ptr<accscalar_t>(), scratch.data_ptr<scalar_t>(),
            result.data_ptr<scalar_t>());
    });
    CUDA_CHECK(cudaGetLastError());
    return result;
}

Tensor aa_2d_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                           const std::vector<int64_t>& input_size, bool align_corners,
                           const std::optional<double>& scales_h, const std::optional<double>& scales_w,
                           int taps_half, bool is_cubic) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t N = go.size(0), C = go.size(1);
    const int64_t H1 = input_size[2], W1 = input_size[3];
    const int64_t H2 = output_size[0], W2 = output_size[1];
    if (go.numel() == 0 || H1 == 0 || W1 == 0 || H2 == 0 || W2 == 0) return grad_input;
    const double sh = aa_axis_scale_h(H1, H2, align_corners, scales_h);
    const double sw = aa_axis_scale_h(W1, W2, align_corners, scales_w);
    UP_DISPATCH(go, {
        const AaTablesDevice th = aa_make_tables<accscalar_t>(go, H1, H2, sh, taps_half, is_cubic);
        const AaTablesDevice tw = aa_make_tables<accscalar_t>(go, W1, W2, sw, taps_half, is_cubic);
        dim3 block, grid;
        launch_dims(N * C * H2 * W2, block, grid);
        aa_2d_backward_frame<accscalar_t, scalar_t><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            N * C * H2 * W2, H1, W1, H2, W2, th.max_taps, tw.max_taps,
            th.begins.data_ptr<int64_t>(), th.taps.data_ptr<int64_t>(),
            th.weights.data_ptr<accscalar_t>(),
            tw.begins.data_ptr<int64_t>(), tw.taps.data_ptr<int64_t>(),
            tw.weights.data_ptr<accscalar_t>(),
            go.data_ptr<scalar_t>(), grad_input.data_ptr<scalar_t>());
    });
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
}

Tensor upsample_bilinear2d_aa_cuda(const Tensor& self, const std::vector<int64_t>& output_size,
                                   bool align_corners, std::optional<double> scales_h,
                                   std::optional<double> scales_w) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    return aa_2d_forward_cuda(in, output_size, align_corners, scales_h, scales_w,
                              /*taps_half=*/1, /*is_cubic=*/false);
}

Tensor upsample_bicubic2d_aa_cuda(const Tensor& self, const std::vector<int64_t>& output_size,
                                  bool align_corners, std::optional<double> scales_h,
                                  std::optional<double> scales_w) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    return aa_2d_forward_cuda(in, output_size, align_corners, scales_h, scales_w,
                              /*taps_half=*/2, /*is_cubic=*/true);
}

Tensor upsample_bilinear2d_aa_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                            const std::vector<int64_t>& input_size, bool align_corners,
                                            std::optional<double> scales_h, std::optional<double> scales_w) {
    return aa_2d_backward_cuda(grad_output, output_size, input_size, align_corners, scales_h, scales_w,
                               /*taps_half=*/1, /*is_cubic=*/false);
}

Tensor upsample_bicubic2d_aa_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                           const std::vector<int64_t>& input_size, bool align_corners,
                                           std::optional<double> scales_h, std::optional<double> scales_w) {
    return aa_2d_backward_cuda(grad_output, output_size, input_size, align_corners, scales_h, scales_w,
                               /*taps_half=*/2, /*is_cubic=*/true);
}

Tensor& upsample_bilinear2d_aa_out_cuda(const Tensor& self, const std::vector<int64_t>& output_size,
                                        bool align_corners, std::optional<double> scales_h,
                                        std::optional<double> scales_w, Tensor& out) {
    write_out(out, upsample_bilinear2d_aa_cuda(self, std::move(output_size), align_corners, scales_h, scales_w));
    return out;
}

Tensor& upsample_bicubic2d_aa_out_cuda(const Tensor& self, const std::vector<int64_t>& output_size,
                                       bool align_corners, std::optional<double> scales_h,
                                       std::optional<double> scales_w, Tensor& out) {
    write_out(out, upsample_bicubic2d_aa_cuda(self, std::move(output_size), align_corners, scales_h, scales_w));
    return out;
}

Tensor& upsample_bilinear2d_aa_backward_grad_input_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                                        const std::vector<int64_t>& input_size, bool align_corners,
                                                        std::optional<double> scales_h,
                                                        std::optional<double> scales_w, Tensor& grad_input) {
    write_out(grad_input, upsample_bilinear2d_aa_backward_cuda(grad_output, std::move(output_size),
                                                      std::move(input_size), align_corners, scales_h, scales_w));
    return grad_input;
}

Tensor& upsample_bicubic2d_aa_backward_grad_input_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                                       const std::vector<int64_t>& input_size, bool align_corners,
                                                       std::optional<double> scales_h,
                                                       std::optional<double> scales_w, Tensor& grad_input) {
    write_out(grad_input, upsample_bicubic2d_aa_backward_cuda(grad_output, std::move(output_size),
                                                     std::move(input_size), align_corners, scales_h, scales_w));
    return grad_input;
}

std::vector<int64_t> aa_vec_output_size_h(const Tensor& input,
                                          const std::optional<std::vector<int64_t>>& output_size,
                                          const std::optional<std::vector<double>>& scale_factors) {
    if (output_size.has_value()) {
        if (output_size.value().size() != 2)
            TP_THROW(RuntimeError, "_upsample_aa: vec output_size must have 2 entries");
        return output_size.value();
    }
    if (!scale_factors.has_value())
        TP_THROW(RuntimeError, "_upsample_aa: vec form needs output_size or scale_factors");
    const auto& sf = scale_factors.value();
    if (sf.size() != 2)
        TP_THROW(RuntimeError, "_upsample_aa: vec scale_factors must have 2 entries");
    return {static_cast<int64_t>(std::floor(static_cast<double>(input.size(2)) * sf[0])),
            static_cast<int64_t>(std::floor(static_cast<double>(input.size(3)) * sf[1]))};
}

Tensor _upsample_bilinear2d_aa_vec_cuda(const Tensor& input,
                                        const std::optional<std::vector<int64_t>>& output_size,
                                        bool align_corners,
                                        const std::optional<std::vector<double>>& scale_factors) {
    return tpx::ops::_upsample_bilinear2d_aa(
        input, aa_vec_output_size_h(input, output_size, scale_factors), align_corners);
}

Tensor _upsample_bicubic2d_aa_vec_cuda(const Tensor& input,
                                       const std::optional<std::vector<int64_t>>& output_size,
                                       bool align_corners,
                                       const std::optional<std::vector<double>>& scale_factors) {
    return tpx::ops::_upsample_bicubic2d_aa(
        input, aa_vec_output_size_h(input, output_size, scale_factors), align_corners);
}

Tensor& upsample_bilinear2d_out_cuda(const Tensor& self,
                                     const std::vector<int64_t>& output_size,
                                     bool align_corners,
                                     std::optional<double> scales_h,
                                     std::optional<double> scales_w,
                                     Tensor& out) {
    write_out(out, upsample_bilinear2d_cuda(self, std::move(output_size), align_corners,
                                   scales_h, scales_w));
    return out;
}

Tensor& upsample_bilinear2d_backward_grad_input_cuda(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_h, std::optional<double> scales_w,
    Tensor& grad_input) {
    write_out(grad_input, upsample_bilinear2d_backward_cuda(
        grad_output, std::move(output_size), std::move(input_size),
        align_corners, scales_h, scales_w));
    return grad_input;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UpsampleBilinear2dKernels) {
    m.impl("upsample_bilinear2d", upsample_bilinear2d_cuda);
    m.impl("upsample_bilinear2d_backward", upsample_bilinear2d_backward_cuda);
    m.impl("_upsample_bilinear2d_aa", upsample_bilinear2d_aa_cuda);
    m.impl("_upsample_bilinear2d_aa.out", upsample_bilinear2d_aa_out_cuda);
    m.impl("_upsample_bilinear2d_aa.vec", _upsample_bilinear2d_aa_vec_cuda);
    m.impl("_upsample_bilinear2d_aa_backward", upsample_bilinear2d_aa_backward_cuda);
    m.impl("_upsample_bilinear2d_aa_backward.grad_input", upsample_bilinear2d_aa_backward_grad_input_cuda);
    m.impl("_upsample_bicubic2d_aa", upsample_bicubic2d_aa_cuda);
    m.impl("_upsample_bicubic2d_aa.out", upsample_bicubic2d_aa_out_cuda);
    m.impl("_upsample_bicubic2d_aa.vec", _upsample_bicubic2d_aa_vec_cuda);
    m.impl("_upsample_bicubic2d_aa_backward", upsample_bicubic2d_aa_backward_cuda);
    m.impl("_upsample_bicubic2d_aa_backward.grad_input", upsample_bicubic2d_aa_backward_grad_input_cuda);
    m.impl("upsample_bilinear2d.out", upsample_bilinear2d_out_cuda);
    m.impl("upsample_bilinear2d_backward.grad_input", upsample_bilinear2d_backward_grad_input_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
