// Upsampling CUDA kernels: trilinear interpolation of 3-D volumes.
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
__global__ void upsample_trilinear3d_out_frame(
    const int64_t num_kernels,
    const accscalar_t rdepth, const accscalar_t rheight, const accscalar_t rwidth,
    const bool align_corners,
    const scalar_t* idata, scalar_t* odata,
    const int64_t batchsize, const int64_t channels,
    const int64_t depth1, const int64_t height1, const int64_t width1,
    const int64_t depth2, const int64_t height2, const int64_t width2) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= num_kernels) return;

    const int64_t w2 = index % width2;
    const int64_t h2 = (index / width2) % height2;
    const int64_t t2 = index / (height2 * width2);

    const accscalar_t t1r = area_pixel_compute_source_index(rdepth, t2, align_corners, false);
    const int64_t t1 = static_cast<int64_t>(t1r);
    const int64_t t1p = (t1 < depth1 - 1) ? 1 : 0;
    const accscalar_t t1lambda = t1r - static_cast<accscalar_t>(t1);
    const accscalar_t t0lambda = static_cast<accscalar_t>(1) - t1lambda;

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

    for (int64_t n = 0; n < batchsize; ++n) {
        for (int64_t c = 0; c < channels; ++c) {
            const scalar_t* iptr = idata + (n * channels + c) * depth1 * height1 * width1;
            const accscalar_t val = t0lambda *
                    (h0lambda *
                         (w0lambda * static_cast<accscalar_t>(iptr[(t1 * height1 + h1) * width1 + w1]) +
                          w1lambda * static_cast<accscalar_t>(iptr[(t1 * height1 + h1) * width1 + w1 + w1p])) +
                     h1lambda *
                         (w0lambda * static_cast<accscalar_t>(iptr[(t1 * height1 + h1 + h1p) * width1 + w1]) +
                          w1lambda * static_cast<accscalar_t>(iptr[(t1 * height1 + h1 + h1p) * width1 + w1 + w1p]))) +
                t1lambda *
                    (h0lambda *
                         (w0lambda * static_cast<accscalar_t>(iptr[((t1 + t1p) * height1 + h1) * width1 + w1]) +
                          w1lambda * static_cast<accscalar_t>(iptr[((t1 + t1p) * height1 + h1) * width1 + w1 + w1p])) +
                     h1lambda *
                         (w0lambda * static_cast<accscalar_t>(iptr[((t1 + t1p) * height1 + h1 + h1p) * width1 + w1]) +
                          w1lambda * static_cast<accscalar_t>(iptr[((t1 + t1p) * height1 + h1 + h1p) * width1 + w1 + w1p])));
            odata[((n * channels + c) * depth2 + t2) * (height2 * width2) + h2 * width2 + w2] =
                static_cast<scalar_t>(val);
        }
    }
}

template <typename accscalar_t, typename scalar_t>
__global__ void upsample_trilinear3d_backward_out_frame(
    const int64_t o_numel,
    const accscalar_t rdepth, const accscalar_t rheight, const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* idata, const scalar_t* odata,
    const int64_t batchsize, const int64_t channels,
    const int64_t depth1, const int64_t height1, const int64_t width1,
    const int64_t depth2, const int64_t height2, const int64_t width2) {
    // eight-corner scatter with atomicAdd.
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= o_numel) return;

    const int64_t w2 = index % width2;
    const int64_t h2 = (index / width2) % height2;
    const int64_t t2 = (index / (height2 * width2)) % depth2;
    const int64_t n_c = index / (depth2 * height2 * width2);

    const accscalar_t t1r = area_pixel_compute_source_index(rdepth, t2, align_corners, false);
    const int64_t t1 = static_cast<int64_t>(t1r);
    const int64_t t1p = (t1 < depth1 - 1) ? 1 : 0;
    const accscalar_t t1lambda = t1r - static_cast<accscalar_t>(t1);
    const accscalar_t t0lambda = static_cast<accscalar_t>(1) - t1lambda;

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

    const accscalar_t val = static_cast<accscalar_t>(
        odata[((n_c)*depth2 + t2) * (height2 * width2) + h2 * width2 + w2]);
    scalar_t* base = idata + n_c * depth1 * height1 * width1;
    for (int dk = 0; dk < 2; ++dk) {
        const accscalar_t dt = dk == 0 ? t0lambda : t1lambda;
        const int64_t tt = t1 + dk * t1p;
        for (int hk = 0; hk < 2; ++hk) {
            const accscalar_t dh = hk == 0 ? h0lambda : h1lambda;
            const int64_t hh = h1 + hk * h1p;
            for (int wk = 0; wk < 2; ++wk) {
                const accscalar_t dw = wk == 0 ? w0lambda : w1lambda;
                const int64_t ww = w1 + wk * w1p;
                atomicAdd(base + (tt * height1 + hh) * width1 + ww,
                          static_cast<scalar_t>(dt * dh * dw * val));
            }
        }
    }
}

Tensor upsample_trilinear3d_cuda(const Tensor& self, const std::vector<int64_t>& output_size, bool align_corners, std::optional<double> scales_d, std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t batchsize = in.size(0), channels = in.size(1);
    const int64_t depth1 = in.size(2), height1 = in.size(3), width1 = in.size(4);
    const int64_t depth2 = output_size[0], height2 = output_size[1], width2 = output_size[2];
    if (in.numel() == 0 || depth2 == 0 || height2 == 0 || width2 == 0) return result;
    UP_DISPATCH(in, {
        dim3 block, grid;
        launch_dims(depth2 * height2 * width2, block, grid);
        upsample_trilinear3d_out_frame<accscalar_t, scalar_t><<<grid, block, 0, getCurrentCUDAStream().stream()>>>(
            depth2 * height2 * width2,
            area_pixel_compute_scale_h<accscalar_t>(depth1, depth2, align_corners, scales_d),
            area_pixel_compute_scale_h<accscalar_t>(height1, height2, align_corners, scales_h),
            area_pixel_compute_scale_h<accscalar_t>(width1, width2, align_corners, scales_w),
            align_corners,
            in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(),
            batchsize, channels, depth1, height1, width1, depth2, height2, width2);
    });
    CUDA_CHECK(cudaGetLastError());
    return result;
}

template <typename accscalar_t, typename scalar_t>
__global__ void upsample_trilinear3d_bwd_2x_gather_kernel(
    const scalar_t* __restrict__ odata,
    scalar_t* __restrict__ idata,
    const int64_t nc_total,
    const int d_blocks,
    const int depth1, const int height1, const int width1,
    const int depth2, const int height2, const int width2) {
    constexpr int kTileW = 16;
    constexpr int kTileH = 4;
    constexpr int kTileD = 4;
    constexpr int kInW = 2 * kTileW + 2;   // 34
    constexpr int kInH = 2 * kTileH + 2;   // 10
    constexpr int kInD = 2 * kTileD + 2;   // 10
    __shared__ accscalar_t smem[kInD][kInH][kInW + 2];

    const int w1_base = static_cast<int>(blockIdx.x) * kTileW;
    const int h1_base = static_cast<int>(blockIdx.y) * kTileH;
    const int w2_base = 2 * w1_base - 1;
    const int h2_base = 2 * h1_base - 1;
    const int tid = (static_cast<int>(threadIdx.z) * kTileH +
                     static_cast<int>(threadIdx.y)) * kTileW +
                    static_cast<int>(threadIdx.x);
    constexpr int kThreads = kTileW * kTileH * kTileD;
    constexpr int kLoadCount = kInD * kInH * kInW;
    const int64_t plane_in = static_cast<int64_t>(height1) * width1;
    const int64_t vol_in = static_cast<int64_t>(depth1) * plane_in;
    const int64_t plane_out = static_cast<int64_t>(height2) * width2;
    const int64_t vol_out = static_cast<int64_t>(depth2) * plane_out;

    const int w1 = w1_base + static_cast<int>(threadIdx.x);
    const int h1 = h1_base + static_cast<int>(threadIdx.y);
    const int sz = 2 * static_cast<int>(threadIdx.z);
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

    const int64_t z_total = nc_total * static_cast<int64_t>(d_blocks);
    for (int64_t z = static_cast<int64_t>(blockIdx.z); z < z_total;
         z += static_cast<int64_t>(gridDim.z)) {
        const int64_t nc = z / d_blocks;
        const int d1_base = static_cast<int>(z - nc * d_blocks) * kTileD;
        const int d2_base = 2 * d1_base - 1;
        const scalar_t* ovol = odata + nc * vol_out;
        for (int idx = tid; idx < kLoadCount; idx += kThreads) {
            const int tmp = idx / kInW;
            const int lw = idx - tmp * kInW;
            const int ld = tmp / kInH;
            const int lh = tmp - ld * kInH;
            const int gd = d2_base + ld;
            const int gh = h2_base + lh;
            const int gw = w2_base + lw;
            accscalar_t v = accscalar_t(0);
            if (static_cast<unsigned>(gd) < static_cast<unsigned>(depth2) &&
                static_cast<unsigned>(gh) < static_cast<unsigned>(height2) &&
                static_cast<unsigned>(gw) < static_cast<unsigned>(width2)) {
                v = static_cast<accscalar_t>(
                    ovol[static_cast<int64_t>(gd) * plane_out +
                         static_cast<int64_t>(gh) * width2 + gw]);
            }
            smem[ld][lh][lw] = v;
        }
        __syncthreads();
        const int d1 = d1_base + static_cast<int>(threadIdx.z);
        if (d1 < depth1 && h1 < height1 && w1 < width1) {
            const accscalar_t wd[4] = {
                accscalar_t(0.25),
                (d1 == 0) ? accscalar_t(1.0) : accscalar_t(0.75),
                (d1 == depth1 - 1) ? accscalar_t(1.0) : accscalar_t(0.75),
                accscalar_t(0.25)};
            accscalar_t d_sum = accscalar_t(0);
#pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                const accscalar_t r0 =
                    ww0 * smem[sz + kd][sy + 0][sx + 0] +
                    ww1 * smem[sz + kd][sy + 0][sx + 1] +
                    ww2 * smem[sz + kd][sy + 0][sx + 2] +
                    ww3 * smem[sz + kd][sy + 0][sx + 3];
                const accscalar_t r1 =
                    ww0 * smem[sz + kd][sy + 1][sx + 0] +
                    ww1 * smem[sz + kd][sy + 1][sx + 1] +
                    ww2 * smem[sz + kd][sy + 1][sx + 2] +
                    ww3 * smem[sz + kd][sy + 1][sx + 3];
                const accscalar_t r2 =
                    ww0 * smem[sz + kd][sy + 2][sx + 0] +
                    ww1 * smem[sz + kd][sy + 2][sx + 1] +
                    ww2 * smem[sz + kd][sy + 2][sx + 2] +
                    ww3 * smem[sz + kd][sy + 2][sx + 3];
                const accscalar_t r3 =
                    ww0 * smem[sz + kd][sy + 3][sx + 0] +
                    ww1 * smem[sz + kd][sy + 3][sx + 1] +
                    ww2 * smem[sz + kd][sy + 3][sx + 2] +
                    ww3 * smem[sz + kd][sy + 3][sx + 3];
                d_sum += wd[kd] * (wh0 * r0 + wh1 * r1 + wh2 * r2 + wh3 * r3);
            }
            idata[nc * vol_in + static_cast<int64_t>(d1) * plane_in +
                  static_cast<int64_t>(h1) * width1 + w1] =
                static_cast<scalar_t>(d_sum);
        }
        __syncthreads();
    }
}

template <typename accscalar_t>
__device__ __forceinline__ void trilinear_bwd_output_range(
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

template <typename accscalar_t, typename scalar_t>
__global__ void upsample_trilinear3d_bwd_gather_kernel(
    const accscalar_t rdepth, const accscalar_t rheight, const accscalar_t rwidth,
    const bool align_corners,
    scalar_t* __restrict__ idata, const scalar_t* __restrict__ odata,
    const int64_t nc_total, const int d_blocks,
    const int depth1, const int height1, const int width1,
    const int depth2, const int height2, const int width2) {
    const int w1 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                   static_cast<int>(threadIdx.x);
    const int h1 = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
                   static_cast<int>(threadIdx.y);
    if (h1 >= height1 || w1 >= width1) return;

    int h2_min, h2_max, w2_min, w2_max;
    trilinear_bwd_output_range<accscalar_t>(
        h1, rheight, height2, align_corners, h2_min, h2_max);
    trilinear_bwd_output_range<accscalar_t>(
        w1, rwidth, width2, align_corners, w2_min, w2_max);
    if (h1 == 0) h2_min = 0;
    if (h1 == height1 - 1) h2_max = height2 - 1;
    if (w1 == 0) w2_min = 0;
    if (w1 == width1 - 1) w2_max = width2 - 1;

    const int64_t plane_in = static_cast<int64_t>(height1) * width1;
    const int64_t vol_in = static_cast<int64_t>(depth1) * plane_in;
    const int64_t plane_out = static_cast<int64_t>(height2) * width2;
    const int64_t vol_out = static_cast<int64_t>(depth2) * plane_out;
    const int64_t z_total = nc_total * static_cast<int64_t>(d_blocks);
    for (int64_t z = static_cast<int64_t>(blockIdx.z); z < z_total;
         z += static_cast<int64_t>(gridDim.z)) {
        const int64_t nc = z / d_blocks;
        const int d1 = static_cast<int>(z - nc * d_blocks) * static_cast<int>(blockDim.z) +
                       static_cast<int>(threadIdx.z);
        if (d1 >= depth1) continue;
        int d2_min, d2_max;
        trilinear_bwd_output_range<accscalar_t>(
            d1, rdepth, depth2, align_corners, d2_min, d2_max);
        if (d1 == 0) d2_min = 0;
        if (d1 == depth1 - 1) d2_max = depth2 - 1;

        const scalar_t* ovol = odata + nc * vol_out;
        accscalar_t grad_sum = accscalar_t(0);
        for (int d2 = d2_min; d2 <= d2_max; ++d2) {
            const accscalar_t d1r = area_pixel_compute_source_index(
                rdepth, static_cast<int64_t>(d2), align_corners, /*cubic=*/false);
            const int d1_base = static_cast<int>(d1r);
            const int d1p = (d1_base < depth1 - 1) ? 1 : 0;
            const accscalar_t d1l = d1r - static_cast<accscalar_t>(d1_base);
            const accscalar_t d0l = accscalar_t(1) - d1l;
            accscalar_t wd = accscalar_t(0);
            if (d1 == d1_base) wd += d0l;
            if (d1 == d1_base + d1p) wd += d1l;
            if (wd == accscalar_t(0)) continue;
            const scalar_t* oplane = ovol + static_cast<int64_t>(d2) * plane_out;
            accscalar_t slice_sum = accscalar_t(0);
            for (int h2 = h2_min; h2 <= h2_max; ++h2) {
                const accscalar_t h1r = area_pixel_compute_source_index(
                    rheight, static_cast<int64_t>(h2), align_corners, /*cubic=*/false);
                const int h1_base = static_cast<int>(h1r);
                const int h1p = (h1_base < height1 - 1) ? 1 : 0;
                const accscalar_t h1l = h1r - static_cast<accscalar_t>(h1_base);
                const accscalar_t h0l = accscalar_t(1) - h1l;
                accscalar_t wh = accscalar_t(0);
                if (h1 == h1_base) wh += h0l;
                if (h1 == h1_base + h1p) wh += h1l;
                if (wh == accscalar_t(0)) continue;
                const scalar_t* orow = oplane + static_cast<int64_t>(h2) * width2;
                accscalar_t row_sum = accscalar_t(0);
                for (int w2 = w2_min; w2 <= w2_max; ++w2) {
                    const accscalar_t w1r = area_pixel_compute_source_index(
                        rwidth, static_cast<int64_t>(w2), align_corners, /*cubic=*/false);
                    const int w1_base = static_cast<int>(w1r);
                    const int w1p = (w1_base < width1 - 1) ? 1 : 0;
                    const accscalar_t w1l = w1r - static_cast<accscalar_t>(w1_base);
                    const accscalar_t w0l = accscalar_t(1) - w1l;
                    accscalar_t ww = accscalar_t(0);
                    if (w1 == w1_base) ww += w0l;
                    if (w1 == w1_base + w1p) ww += w1l;
                    if (ww != accscalar_t(0)) {
                        row_sum += ww * static_cast<accscalar_t>(orow[w2]);
                    }
                }
                slice_sum += wh * row_sum;
            }
            grad_sum += wd * slice_sum;
        }
        idata[nc * vol_in + static_cast<int64_t>(d1) * plane_in +
              static_cast<int64_t>(h1) * width1 + w1] =
            static_cast<scalar_t>(grad_sum);
    }
}

Tensor upsample_trilinear3d_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& output_size, const std::vector<int64_t>& input_size, bool align_corners, std::optional<double> scales_d, std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    const int64_t batchsize = go.size(0), channels = go.size(1);
    const int64_t depth1 = input_size[2], height1 = input_size[3], width1 = input_size[4];
    const int64_t depth2 = output_size[0], height2 = output_size[1], width2 = output_size[2];
    const int64_t nc_total = batchsize * channels;
    const auto stream = getCurrentCUDAStream().stream();
    if (go.numel() == 0 || depth1 * height1 * width1 == 0 || depth2 * height2 * width2 == 0) {
        return Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    }
    const bool fit_i32 =
        nc_total <= std::numeric_limits<int>::max() &&
        depth1 <= std::numeric_limits<int>::max() &&
        height1 <= std::numeric_limits<int>::max() &&
        width1 <= std::numeric_limits<int>::max() &&
        depth2 <= std::numeric_limits<int>::max() &&
        height2 <= std::numeric_limits<int>::max() &&
        width2 <= std::numeric_limits<int>::max();
    if (fit_i32) {
        bool launched = false;
        Tensor grad_input = Tensor::empty(grad_input_shape(go, input_size), go.dtype(), go.device());
        UP_DISPATCH(go, {
            const accscalar_t rdepth = area_pixel_compute_scale_h<accscalar_t>(
                depth1, depth2, align_corners, scales_d);
            const accscalar_t rheight = area_pixel_compute_scale_h<accscalar_t>(
                height1, height2, align_corners, scales_h);
            const accscalar_t rwidth = area_pixel_compute_scale_h<accscalar_t>(
                width1, width2, align_corners, scales_w);
            const bool exact_2x =
                !align_corners && depth1 >= 2 && height1 >= 2 && width1 >= 2 &&
                depth2 == 2 * depth1 && height2 == 2 * height1 && width2 == 2 * width1 &&
                rdepth == static_cast<accscalar_t>(0.5) &&
                rheight == static_cast<accscalar_t>(0.5) &&
                rwidth == static_cast<accscalar_t>(0.5);
            const bool gather_ok =
                exact_2x ||
                (depth1 >= 2 && height1 >= 2 && width1 >= 2 &&
                 rdepth >= static_cast<accscalar_t>(0.05) &&
                 rheight >= static_cast<accscalar_t>(0.05) &&
                 rwidth >= static_cast<accscalar_t>(0.05) &&
                 rdepth <= static_cast<accscalar_t>(20.0) &&
                 rheight <= static_cast<accscalar_t>(20.0) &&
                 rwidth <= static_cast<accscalar_t>(20.0));
            if (exact_2x) {
                const dim3 block(16, 4, 4);
                const int d_blocks = static_cast<int>((depth1 + 3) / 4);
                const unsigned gz = static_cast<unsigned>(
                    std::min<int64_t>(nc_total * d_blocks, 65535));
                const dim3 grid(
                    static_cast<unsigned>((width1 + 15) / 16),
                    static_cast<unsigned>((height1 + 3) / 4),
                    gz);
                upsample_trilinear3d_bwd_2x_gather_kernel<accscalar_t, scalar_t>
                    <<<grid, block, 0, stream>>>(
                        go.data_ptr<scalar_t>(), grad_input.data_ptr<scalar_t>(),
                        nc_total, d_blocks,
                        static_cast<int>(depth1), static_cast<int>(height1),
                        static_cast<int>(width1),
                        static_cast<int>(depth2), static_cast<int>(height2),
                        static_cast<int>(width2));
                launched = true;
            } else if (gather_ok) {
                const dim3 block(16, 4, 4);
                const int d_blocks = static_cast<int>((depth1 + 3) / 4);
                const unsigned gz = static_cast<unsigned>(
                    std::min<int64_t>(nc_total * d_blocks, 65535));
                const dim3 grid(
                    static_cast<unsigned>((width1 + 15) / 16),
                    static_cast<unsigned>((height1 + 3) / 4),
                    gz);
                upsample_trilinear3d_bwd_gather_kernel<accscalar_t, scalar_t>
                    <<<grid, block, 0, stream>>>(
                        rdepth, rheight, rwidth, align_corners,
                        grad_input.data_ptr<scalar_t>(), go.data_ptr<scalar_t>(),
                        nc_total, d_blocks,
                        static_cast<int>(depth1), static_cast<int>(height1),
                        static_cast<int>(width1),
                        static_cast<int>(depth2), static_cast<int>(height2),
                        static_cast<int>(width2));
                launched = true;
            }
        });
        if (launched) {
            CUDA_CHECK(cudaGetLastError());
            return grad_input;
        }
    }
    // Extreme scale ratios or singleton axes fall back to scatter accumulation.
    globalContext().alertNotDeterministic("upsample_trilinear3d_backward_cuda");
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t o_numel = nc_total * depth2 * height2 * width2;
    UP_DISPATCH(go, {
        dim3 block, grid;
        launch_dims(o_numel, block, grid);
        upsample_trilinear3d_backward_out_frame<accscalar_t, scalar_t><<<grid, block, 0, stream>>>(
            o_numel,
            area_pixel_compute_scale_h<accscalar_t>(depth1, depth2, align_corners, scales_d),
            area_pixel_compute_scale_h<accscalar_t>(height1, height2, align_corners, scales_h),
            area_pixel_compute_scale_h<accscalar_t>(width1, width2, align_corners, scales_w),
            align_corners,
            grad_input.data_ptr<scalar_t>(), go.data_ptr<scalar_t>(),
            batchsize, channels, depth1, height1, width1, depth2, height2, width2);
    });
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
}

Tensor& upsample_trilinear3d_out_cuda(const Tensor& self,
                                      const std::vector<int64_t>& output_size,
                                      bool align_corners,
                                      std::optional<double> scales_d,
                                      std::optional<double> scales_h,
                                      std::optional<double> scales_w,
                                      Tensor& out) {
    write_out(out, upsample_trilinear3d_cuda(self, std::move(output_size), align_corners,
                                    scales_d, scales_h, scales_w));
    return out;
}

Tensor& upsample_trilinear3d_backward_grad_input_cuda(
    const Tensor& grad_output, const std::vector<int64_t>& output_size,
    const std::vector<int64_t>& input_size, bool align_corners,
    std::optional<double> scales_d, std::optional<double> scales_h,
    std::optional<double> scales_w, Tensor& grad_input) {
    write_out(grad_input, upsample_trilinear3d_backward_cuda(
        grad_output, std::move(output_size), std::move(input_size),
        align_corners, scales_d, scales_h, scales_w));
    return grad_input;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UpsampleTrilinear3dKernels) {
    m.impl("upsample_trilinear3d", upsample_trilinear3d_cuda);
    m.impl("upsample_trilinear3d_backward", upsample_trilinear3d_backward_cuda);
    m.impl("upsample_trilinear3d.out", upsample_trilinear3d_out_cuda);
    m.impl("upsample_trilinear3d_backward.grad_input", upsample_trilinear3d_backward_grad_input_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
