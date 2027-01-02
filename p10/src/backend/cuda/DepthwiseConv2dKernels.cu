#include "CudaDispatchHelpers.cuh"
#include "Convolution.h"
#include "StreamingAccess.cuh"

#include <cuda_runtime.h>
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace tensorplay {
namespace cuda {


namespace {


// ---------------------------------------------------------------------------
// Depthwise / slow convolution spellings.  tp's conv2d/conv3d kernels take
// groups natively; a depthwise convolution has one group per input channel,
// each widened to weight.size(0) / channels outputs.
// ---------------------------------------------------------------------------

Tensor interop__conv_depthwise2d_cuda(const Tensor& self, const Tensor& weight,
                                      const std::vector<int64_t>& kernel_size,
                                      const std::optional<Tensor>& bias,
                                      const std::vector<int64_t>& stride,
                                      const std::vector<int64_t>& padding,
                                      const std::vector<int64_t>& dilation) {
    (void)kernel_size;
    return ops::conv2d(self, weight, bias, stride, padding, dilation,
                       self.size(-3));
}


Tensor& interop__conv_depthwise2d_out_cuda(
        const Tensor& self, const Tensor& weight,
        const std::vector<int64_t>& kernel_size,
        const std::optional<Tensor>& bias, const std::vector<int64_t>& stride,
        const std::vector<int64_t>& padding,
        const std::vector<int64_t>& dilation, Tensor& out) {
    (void)kernel_size;
    write_out(out, ops::conv2d(self, weight, bias, stride, padding, dilation,
                               self.size(-3)));
    return out;
}

// ---------------------------------------------------------------------------
// Depthwise 2-D convolution backwards.
//
// Every group of a depthwise call holds one input channel and
// weight.size(0) / channels output channels that read only that channel, so
// the backward pass is channels independent single-channel convolutions.
// The two kernels below walk the call once: the data gradient sums the
// filter taps that reach an input site, and the filter gradient reduces each
// tap over the batch and the output sites it was placed at.
//
// The data gradient reads the channel gradient in either order of the two
// 4-D layouts.  Its own result keeps the order the forward input arrived in,
// so a channel-major model stays channel-major end to end, and a channel
// gradient in the other order is repacked once rather than read strided at
// every tap.
// ---------------------------------------------------------------------------

template <typename T> struct DepthwiseMath { using type = T; };
template <> struct DepthwiseMath<tensorplay::Half> { using type = float; };
template <> struct DepthwiseMath<tensorplay::BFloat16> { using type = float; };

constexpr int kDepthwiseThreads = 256;
constexpr int kDepthwiseWarpSize = TP_WARP_SIZE;
// Lanes of the hardware wave the block covers: the 256-thread block fills
// whole waves on either width (wave32 on CUDA, wave64 on DCU/ROCm).
constexpr unsigned long long kDepthwiseWaveMask = 0xffffffffffffffffull;
// The filter gradient keeps one accumulator per tap in registers, so callers
// with a wider filter fall back to the general grouped path.
constexpr int kMaxDepthwiseTaps = 64;

int depthwise_blocks(int64_t work, int threads) {
    const int64_t blocks = (work + threads - 1) / threads;
    return static_cast<int>(blocks > 65535 ? 65535 : blocks);
}

// A channel-major 4-D tensor keeps the channel dimension innermost:
// (N, C, H, W) stored as N, H, W, C.
bool depthwise_channels_last_4d(const Tensor& t) {
    if (t.dim() != 4) return false;
    const int64_t c = t.size(1), h = t.size(2), w = t.size(3);
    return t.stride(0) == c * h * w && t.stride(1) == 1 &&
           t.stride(2) == w * c && t.stride(3) == c;
}

// One thread per VEC adjacent output columns.  The window of the VEC sites
// spans VEC + kw - 1 consecutive positions of one input row, so a row is read
// once and every tap of every site in the group reuses those values, which
// keeps the load count below the multiply count.  The weights stay in
// registers.  A window that leaves the input takes the guarded route, where
// each site tests its own taps; a group whose sites are strided or dilated
// also takes it, as the covered positions are then not contiguous.
// KH and KW may be specialized independently (e.g. KH=1, KW=4 for depthwise
// 1-D causal convolutions lowered through conv2d).
template <int KH, int KW, int VEC, typename T, typename M>
__global__ void depthwise_conv2d_forward_kernel(
    int W, int H, int OW, int OH, int channels, int multiplier, int R, int S,
    int sh, int sw, int ph, int pw, int dh, int dw,
    const T* __restrict__ input, const T* __restrict__ weight,
    const T* __restrict__ bias, T* __restrict__ output) {
    const int kh = (KH != 0) ? KH : R;
    const int kw = (KW != 0) ? KW : S;
    const int taps = kh * kw;
    const int out_channel = blockIdx.y;
    const int in_channel = out_channel / multiplier;
    const int in_plane = H * W;
    const int out_plane = OH * OW;
    const int out_channels = channels * multiplier;
    const int cols = (OW + VEC - 1) / VEC;
    // A unit-step, unit-dilation row places the group's taps on consecutive
    // positions, which is what lets one read serve several sites.
    const bool unit_step = sw == 1 && dw == 1;

    M wreg[kMaxDepthwiseTaps];
#pragma unroll
    for (int t = 0; t < taps; ++t) {
        wreg[t] = static_cast<M>(
            weight[static_cast<int64_t>(out_channel) * taps + t]);
    }
    // The bias is one number per output channel, so it starts the
    // accumulator rather than being added to the result afterwards.
    const M bias_value = bias ? static_cast<M>(bias[out_channel]) : M(0);

    const T* x = input +
        (static_cast<int64_t>(blockIdx.z) * channels + in_channel) * in_plane;
    T* y = output +
        (static_cast<int64_t>(blockIdx.z) * out_channels + out_channel) *
            out_plane;

    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < OH * cols;
         g += blockDim.x * gridDim.x) {
        const int oh = g / cols;
        const int ow0 = (g - oh * cols) * VEC;
        M acc[VEC];
#pragma unroll
        for (int j = 0; j < VEC; ++j) acc[j] = bias_value;
#pragma unroll
        for (int r = 0; r < kh; ++r) {
            const int hi = oh * sh + r * dh - ph;
            if (hi < 0 || hi >= H) continue;
            const T* xrow = x + hi * W;
            const int base = ow0 - pw;
            if constexpr (KW != 0) {
                if (unit_step && base >= 0 && base + VEC + (KW - 2) < W) {
                    M xv[VEC + KW];
#pragma unroll
                    for (int t = 0; t < VEC + KW - 1; ++t) {
                        xv[t] = static_cast<M>(xrow[base + t]);
                    }
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
#pragma unroll
                        for (int s = 0; s < KW; ++s) {
                            acc[j] += wreg[r * KW + s] * xv[j + s];
                        }
                    }
                } else if (unit_step) {
                    // The group's window runs past one or both ends of the row,
                    // which is the common case when the plane is as wide as the
                    // filter.  Reading the whole window once with the outside
                    // positions taken as zero still visits each row element a
                    // fixed number of times; the per-site route below would read
                    // every tap of every site from memory instead.
                    M xv[VEC + KW];
#pragma unroll
                    for (int t = 0; t < VEC + KW - 1; ++t) {
                        const int i = base + t;
                        xv[t] = (i >= 0 && i < W) ? static_cast<M>(xrow[i]) : M(0);
                    }
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
#pragma unroll
                        for (int s = 0; s < KW; ++s) {
                            acc[j] += wreg[r * KW + s] * xv[j + s];
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < VEC; ++j) {
                        const int ow = ow0 + j;
                        if (ow >= OW) continue;
#pragma unroll
                        for (int s = 0; s < KW; ++s) {
                            const int wi = (ow * sw + s * dw) - pw;
                            if (wi < 0 || wi >= W) continue;
                            acc[j] += wreg[r * KW + s] * static_cast<M>(xrow[wi]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    const int ow = ow0 + j;
                    if (ow >= OW) continue;
                    for (int s = 0; s < kw; ++s) {
                        const int wi = (ow * sw + s * dw) - pw;
                        if (wi < 0 || wi >= W) continue;
                        acc[j] += wreg[r * kw + s] * static_cast<M>(xrow[wi]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            const int ow = ow0 + j;
            if (ow < OW) y[oh * OW + ow] = static_cast<T>(acc[j]);
        }
    }
}

// Tiny-spatial depthwise forward (e.g. autoregressive decode conv1d with
// OH=1, OW=1..8 across thousands of channels).  Maps one thread per output
// element across (N, K, OH, OW) so every lane of a wave64/warp32 stays busy
// instead of launching one block per channel with nearly all lanes idle.
template <int KH, int KW, typename T, typename M>
__global__ void depthwise_conv2d_forward_small_spatial_kernel(
    int N, int W, int H, int OW, int OH, int channels, int multiplier,
    int R, int S, int sh, int sw, int ph, int pw, int dh, int dw,
    const T* __restrict__ input, const T* __restrict__ weight,
    const T* __restrict__ bias, T* __restrict__ output) {
    const int kh = (KH != 0) ? KH : R;
    const int kw = (KW != 0) ? KW : S;
    const int taps = kh * kw;
    const int in_plane = H * W;
    const int out_plane = OH * OW;
    const int out_channels = channels * multiplier;
    const int64_t total = static_cast<int64_t>(N) * out_channels * out_plane;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int p = static_cast<int>(idx % out_plane);
        const int64_t nc = idx / out_plane;
        const int out_channel = static_cast<int>(nc % out_channels);
        const int n = static_cast<int>(nc / out_channels);
        const int in_channel = out_channel / multiplier;
        const int oh = p / OW;
        const int ow = p - oh * OW;

        const T* x = input +
            (static_cast<int64_t>(n) * channels + in_channel) * in_plane;
        const T* w = weight + static_cast<int64_t>(out_channel) * taps;
        M acc = bias ? static_cast<M>(bias[out_channel]) : M(0);
#pragma unroll
        for (int r = 0; r < kh; ++r) {
            const int hi = oh * sh + r * dh - ph;
            if (hi < 0 || hi >= H) continue;
            const T* xrow = x + hi * W;
#pragma unroll
            for (int s = 0; s < kw; ++s) {
                const int wi = ow * sw + s * dw - pw;
                if (wi < 0 || wi >= W) continue;
                acc += static_cast<M>(w[r * kw + s]) * static_cast<M>(xrow[wi]);
            }
        }
        output[idx] = static_cast<T>(acc);
    }
}

__device__ __forceinline__ float depthwise_shfl_up(float v, int lane) {
#if defined(USE_ROCM)
    (void)lane;
    return __shfl_up(v, 1, kDepthwiseWarpSize);
#else
    (void)lane;
    return __shfl_up_sync(0xffffffffu, v, 1, kDepthwiseWarpSize);
#endif
}

__device__ __forceinline__ float depthwise_shfl_down(float v, int lane) {
#if defined(USE_ROCM)
    (void)lane;
    return __shfl_down(v, 1, kDepthwiseWarpSize);
#else
    (void)lane;
    return __shfl_down_sync(0xffffffffu, v, 1, kDepthwiseWarpSize);
#endif
}

// Loads a 3-pixel horizontal stencil (left, center, right) around
// col = ow_base + lane + col_bias across one warp using a single coalesced
// read plus two edge halo reads and warp shuffles.  All warp lanes must call
// this unconditionally.
template <typename T>
__device__ __forceinline__ void depthwise_load_row_lcr(
    const T* __restrict__ row_ptr, bool valid_row, int W, int ow_base,
    int col_bias, int lane, float& out_l, float& out_c, float& out_r) {
    const int wc = ow_base + lane + col_bias;
    const float c = (valid_row && wc >= 0 && wc < W)
                        ? static_cast<float>(row_ptr[wc])
                        : 0.0f;
    float l = depthwise_shfl_up(c, lane);
    if (lane == 0) {
        const int wl = ow_base + col_bias - 1;
        l = (valid_row && wl >= 0 && wl < W)
                ? static_cast<float>(row_ptr[wl])
                : 0.0f;
    }
    float r = depthwise_shfl_down(c, lane);
    if (lane == kDepthwiseWarpSize - 1) {
        const int wr = ow_base + kDepthwiseWarpSize + col_bias;
        r = (valid_row && wr >= 0 && wr < W)
                ? static_cast<float>(row_ptr[wr])
                : 0.0f;
    }
    out_l = l;
    out_c = c;
    out_r = r;
}

template <typename T, bool ALIGNED_PAIR, bool STREAMING = false>
__device__ __forceinline__ void depthwise_load_pair_f32(
    const T* __restrict__ row_ptr, bool valid_row, int W, int col0,
    float& v0, float& v1) {
    if (!valid_row) {
        v0 = 0.0f;
        v1 = 0.0f;
        return;
    }
    if constexpr (ALIGNED_PAIR) {
        if (col0 >= 0 && col0 + 1 < W) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
            if constexpr (std::is_same_v<T, tensorplay::Half>) {
                const uint32_t raw = STREAMING
                    ? tp_ldcs(reinterpret_cast<const uint32_t*>(row_ptr + col0))
                    : *reinterpret_cast<const uint32_t*>(row_ptr + col0);
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
                v0 = f.x;
                v1 = f.y;
                return;
            } else if constexpr (std::is_same_v<T, tensorplay::BFloat16>) {
                const uint32_t raw = STREAMING
                    ? tp_ldcs(reinterpret_cast<const uint32_t*>(row_ptr + col0))
                    : *reinterpret_cast<const uint32_t*>(row_ptr + col0);
                const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
                v0 = f.x;
                v1 = f.y;
                return;
            } else {
                const float2 f = STREAMING
                    ? tp_ldcs(reinterpret_cast<const float2*>(row_ptr + col0))
                    : *reinterpret_cast<const float2*>(row_ptr + col0);
                v0 = f.x;
                v1 = f.y;
                return;
            }
#else
            v0 = static_cast<float>(row_ptr[col0]);
            v1 = static_cast<float>(row_ptr[col0 + 1]);
            return;
#endif
        }
        v0 = 0.0f;
        v1 = 0.0f;
        return;
    }
    v0 = (col0 >= 0 && col0 < W) ? static_cast<float>(row_ptr[col0]) : 0.0f;
    v1 = (col0 + 1 >= 0 && col0 + 1 < W)
             ? static_cast<float>(row_ptr[col0 + 1])
             : 0.0f;
}

template <typename T, bool ALIGNED_PAIR>
__device__ __forceinline__ void depthwise_store_pair_f32(
    T* __restrict__ row_ptr, int W, int col0, float v0, float v1) {
    if constexpr (ALIGNED_PAIR) {
        if (col0 + 1 < W) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(USE_DCU) && !defined(USE_COREX)
            if constexpr (std::is_same_v<T, tensorplay::Half>) {
                const __half2 p = __float22half2_rn(make_float2(v0, v1));
                tp_stcs(reinterpret_cast<uint32_t*>(row_ptr + col0),
                        *reinterpret_cast<const uint32_t*>(&p));
                return;
            } else if constexpr (std::is_same_v<T, tensorplay::BFloat16>) {
                const __nv_bfloat162 p = __float22bfloat162_rn(make_float2(v0, v1));
                tp_stcs(reinterpret_cast<uint32_t*>(row_ptr + col0),
                        *reinterpret_cast<const uint32_t*>(&p));
                return;
            } else {
                tp_stcs(reinterpret_cast<float2*>(row_ptr + col0),
                        make_float2(v0, v1));
                return;
            }
#else
            row_ptr[col0] = static_cast<T>(v0);
            row_ptr[col0 + 1] = static_cast<T>(v1);
            return;
#endif
        }
        return;
    }
    if (col0 < W) row_ptr[col0] = static_cast<T>(v0);
    if (col0 + 1 < W) row_ptr[col0 + 1] = static_cast<T>(v1);
}

// Loads a 4-pixel horizontal pair stencil (l0, c0, c1, r1) covering columns
// (col0, col0 + 1) where col0 = ow_base + 2 * lane + col_bias across one warp
// using one paired load plus two edge halo scalars and two warp shuffles
// (half the shuffles and loop iterations of the 1-pixel kernel).
template <typename T, bool ALIGNED_PAIR>
__device__ __forceinline__ void depthwise_load_row_pair_lcr(
    const T* __restrict__ row_ptr, bool valid_row, int W, int ow_base,
    int col_bias, int lane, float& out_l0, float& out_c0, float& out_c1,
    float& out_r1) {
    const int col0 = ow_base + lane * 2 + col_bias;
    float c0, c1;
    depthwise_load_pair_f32<T, ALIGNED_PAIR>(row_ptr, valid_row, W, col0, c0, c1);
    float l0 = depthwise_shfl_up(c1, lane);
    if (lane == 0) {
        const int wl = ow_base + col_bias - 1;
        l0 = (valid_row && wl >= 0 && wl < W)
                 ? static_cast<float>(row_ptr[wl])
                 : 0.0f;
    }
    float r1 = depthwise_shfl_down(c0, lane);
    if (lane == kDepthwiseWarpSize - 1) {
        const int wr = ow_base + kDepthwiseWarpSize * 2 + col_bias;
        r1 = (valid_row && wr >= 0 && wr < W)
                 ? static_cast<float>(row_ptr[wr])
                 : 0.0f;
    }
    out_l0 = l0;
    out_c0 = c0;
    out_c1 = c1;
    out_r1 = r1;
}

__device__ __forceinline__ float depthwise_shfl_down_off(float v, int off) {
#if defined(USE_ROCM)
    return __shfl_down(v, off, kDepthwiseWarpSize);
#else
    return __shfl_down_sync(0xffffffffu, v, off, kDepthwiseWarpSize);
#endif
}

// Specialized NCHW 3x3 stride-1 dilation-1 multiplier-1 data gradient.
// Each block handles one (c, n) plane; each warp processes 2 adjacent columns
// per lane (covering W <= 64 in a single pass on warp32) keeping a 3-row
// sliding window of dy in registers via warp shuffles.
constexpr int kDepthwiseWgradThreads = 128;

template <typename T, bool ALIGNED_PAIR>
__global__ void __launch_bounds__(128)
depthwise_conv2d_grad_input_3x3_s1_nchw_kernel(
    int H, int W, int OH, int OW, int ph, int pw, int channels,
    const T* __restrict__ grad_output, const T* __restrict__ weight,
    T* __restrict__ grad_input) {
    const int c = static_cast<int>(blockIdx.x);
    const int n = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & (kDepthwiseWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kDepthwiseWarpSize;
    const int warps = static_cast<int>(blockDim.x) / kDepthwiseWarpSize;

    const T* wp = weight + static_cast<int64_t>(c) * 9;
    const float w00 = static_cast<float>(wp[0]);
    const float w01 = static_cast<float>(wp[1]);
    const float w02 = static_cast<float>(wp[2]);
    const float w10 = static_cast<float>(wp[3]);
    const float w11 = static_cast<float>(wp[4]);
    const float w12 = static_cast<float>(wp[5]);
    const float w20 = static_cast<float>(wp[6]);
    const float w21 = static_cast<float>(wp[7]);
    const float w22 = static_cast<float>(wp[8]);

    const int64_t plane_idx = static_cast<int64_t>(n) * channels + c;
    const T* dy = grad_output + plane_idx * static_cast<int64_t>(OH) * OW;
    T* dx = grad_input + plane_idx * static_cast<int64_t>(H) * W;

    const int rows_per_warp = (H + warps - 1) / warps;
    const int h_begin = warp * rows_per_warp;
    const int h_end = h_begin + rows_per_warp < H ? h_begin + rows_per_warp : H;
    if (h_begin >= h_end) return;

    const int col_bias = pw - 1;
    constexpr int kColsPerPass = kDepthwiseWarpSize * 2;
    for (int ow_base = 0; ow_base < W; ow_base += kColsPerPass) {
        const int w_out0 = ow_base + lane * 2;
        float l0, c0_0, c1_0, r1_0;
        float l1, c0_1, c1_1, r1_1;
        float l2, c0_2, c1_2, r1_2;
        const int ho0 = h_begin + ph - 2;
        const bool v0 = (ho0 >= 0 && ho0 < OH);
        depthwise_load_row_pair_lcr<T, ALIGNED_PAIR>(
            v0 ? dy + static_cast<int64_t>(ho0) * OW : dy,
            v0, OW, ow_base, col_bias, lane, l0, c0_0, c1_0, r1_0);
        const int ho1 = h_begin + ph - 1;
        const bool v1 = (ho1 >= 0 && ho1 < OH);
        depthwise_load_row_pair_lcr<T, ALIGNED_PAIR>(
            v1 ? dy + static_cast<int64_t>(ho1) * OW : dy,
            v1, OW, ow_base, col_bias, lane, l1, c0_1, c1_1, r1_1);
        for (int h = h_begin; h < h_end; ++h) {
            const int ho2 = h + ph;
            const bool v2 = (ho2 >= 0 && ho2 < OH);
            depthwise_load_row_pair_lcr<T, ALIGNED_PAIR>(
                v2 ? dy + static_cast<int64_t>(ho2) * OW : dy,
                v2, OW, ow_base, col_bias, lane, l2, c0_2, c1_2, r1_2);
            if (w_out0 < W) {
                float a0 = 0.0f;
                a0 = fmaf(w00, c1_2, a0);
                a0 = fmaf(w01, c0_2, a0);
                a0 = fmaf(w02, l2, a0);
                a0 = fmaf(w10, c1_1, a0);
                a0 = fmaf(w11, c0_1, a0);
                a0 = fmaf(w12, l1, a0);
                a0 = fmaf(w20, c1_0, a0);
                a0 = fmaf(w21, c0_0, a0);
                a0 = fmaf(w22, l0, a0);
                float a1 = 0.0f;
                a1 = fmaf(w00, r1_2, a1);
                a1 = fmaf(w01, c1_2, a1);
                a1 = fmaf(w02, c0_2, a1);
                a1 = fmaf(w10, r1_1, a1);
                a1 = fmaf(w11, c1_1, a1);
                a1 = fmaf(w12, c0_1, a1);
                a1 = fmaf(w20, r1_0, a1);
                a1 = fmaf(w21, c1_0, a1);
                a1 = fmaf(w22, c0_0, a1);
                depthwise_store_pair_f32<T, ALIGNED_PAIR>(
                    dx + static_cast<int64_t>(h) * W, W, w_out0, a0, a1);
            }
            l0 = l1; c0_0 = c0_1; c1_0 = c1_1; r1_0 = r1_1;
            l1 = l2; c0_1 = c0_2; c1_1 = c1_2; r1_1 = r1_2;
        }
    }
}

// Specialized NCHW 3x3 stride-1 dilation-1 filter gradient with deterministic
// batch splitting across grid.y (128-thread / 4-warp blocks matching dgrad's
// occupancy and grid geometry).  Each warp processes 2 adjacent columns per
// lane (covering OW <= 64 in a single pass on warp32), streams read-once dy
// via tp_ldcs, and overlaps the next x row load under the r0/r1 FMAs.
template <typename T, bool WRITE_PARTIALS, bool ALIGNED_PAIR>
__global__ void __launch_bounds__(kDepthwiseWgradThreads)
depthwise_conv2d_grad_weight_3x3_s1_nchw_kernel(
    int batch, int channels, int multiplier, int H, int W, int OH, int OW,
    int ph, int pw, int split_n,
    const T* __restrict__ grad_output, const T* __restrict__ input,
    float* __restrict__ partials, T* __restrict__ grad_weight) {
    const int k = static_cast<int>(blockIdx.x);
    const int sb = static_cast<int>(blockIdx.y);
    const int in_channel = k / multiplier;
    const int out_channels = channels * multiplier;
    const int64_t in_plane = static_cast<int64_t>(H) * W;
    const int64_t out_plane = static_cast<int64_t>(OH) * OW;

    const int n_per_split = (batch + split_n - 1) / split_n;
    const int n_begin = sb * n_per_split;
    const int n_end = n_begin + n_per_split < batch ? n_begin + n_per_split : batch;

    const int lane = static_cast<int>(threadIdx.x) & (kDepthwiseWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kDepthwiseWarpSize;
    constexpr int warps = kDepthwiseWgradThreads / kDepthwiseWarpSize;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f;
    float acc6 = 0.0f, acc7 = 0.0f, acc8 = 0.0f;

    const int n_count = n_end - n_begin;
    if (n_count > 0) {
        const int col_bias = 1 - pw;
        const int warps_per_img = n_count < warps ? (warps / n_count) : 1;
        const int img_groups = n_count < warps ? n_count : warps;
        const int img_slot = n_count < warps ? (warp / warps_per_img) : warp;
        const int sub_warp = n_count < warps ? (warp % warps_per_img) : 0;
        const bool active_warp = (img_slot < img_groups) && (sub_warp < warps_per_img);
        if (active_warp) {
            const int rows_per_sub = (OH + warps_per_img - 1) / warps_per_img;
            const int oh_begin = sub_warp * rows_per_sub;
            const int oh_end = oh_begin + rows_per_sub < OH ? oh_begin + rows_per_sub : OH;
            const int n_step = n_count < warps ? n_count : warps;
            constexpr int kColsPerPass = kDepthwiseWarpSize * 2;
            if (oh_begin < oh_end) {
                for (int n = n_begin + img_slot; n < n_end; n += n_step) {
                    const T* dy = grad_output +
                        (static_cast<int64_t>(n) * out_channels + k) * out_plane;
                    const T* x = input +
                        (static_cast<int64_t>(n) * channels + in_channel) * in_plane;
                    for (int ow_base = 0; ow_base < OW; ow_base += kColsPerPass) {
                        const int ow0 = ow_base + lane * 2;
                        const int col0 = ow0 + col_bias;
                        float l0, c0_0, c1_0, r1_0;
                        float l1, c0_1, c1_1, r1_1;
                        const int hi0 = oh_begin - ph;
                        const bool v0 = (hi0 >= 0 && hi0 < H);
                        depthwise_load_row_pair_lcr<T, ALIGNED_PAIR>(
                            v0 ? x + static_cast<int64_t>(hi0) * W : x,
                            v0, W, ow_base, col_bias, lane, l0, c0_0, c1_0, r1_0);
                        const int hi1 = oh_begin + 1 - ph;
                        const bool v1 = (hi1 >= 0 && hi1 < H);
                        depthwise_load_row_pair_lcr<T, ALIGNED_PAIR>(
                            v1 ? x + static_cast<int64_t>(hi1) * W : x,
                            v1, W, ow_base, col_bias, lane, l1, c0_1, c1_1, r1_1);
                        for (int oh = oh_begin; oh < oh_end; ++oh) {
                            float dy0, dy1;
                            depthwise_load_pair_f32<T, ALIGNED_PAIR, true>(
                                dy + static_cast<int64_t>(oh) * OW,
                                true, OW, ow0, dy0, dy1);
                            const int hi2 = oh + 2 - ph;
                            const bool v2 = (hi2 >= 0 && hi2 < H);
                            const T* x2_row = v2 ? x + static_cast<int64_t>(hi2) * W : x;
                            float c0_2, c1_2;
                            depthwise_load_pair_f32<T, ALIGNED_PAIR, false>(
                                x2_row, v2, W, col0, c0_2, c1_2);
                            // Accumulate rows 0 and 1 while x2_row is in flight.
                            acc0 = fmaf(dy0, l0, acc0);
                            acc0 = fmaf(dy1, c0_0, acc0);
                            acc1 = fmaf(dy0, c0_0, acc1);
                            acc1 = fmaf(dy1, c1_0, acc1);
                            acc2 = fmaf(dy0, c1_0, acc2);
                            acc2 = fmaf(dy1, r1_0, acc2);
                            acc3 = fmaf(dy0, l1, acc3);
                            acc3 = fmaf(dy1, c0_1, acc3);
                            acc4 = fmaf(dy0, c0_1, acc4);
                            acc4 = fmaf(dy1, c1_1, acc4);
                            acc5 = fmaf(dy0, c1_1, acc5);
                            acc5 = fmaf(dy1, r1_1, acc5);
                            float l2 = depthwise_shfl_up(c1_2, lane);
                            if (lane == 0) {
                                const int wl = ow_base + col_bias - 1;
                                l2 = (v2 && wl >= 0 && wl < W)
                                         ? static_cast<float>(x2_row[wl])
                                         : 0.0f;
                            }
                            float r1_2 = depthwise_shfl_down(c0_2, lane);
                            if (lane == kDepthwiseWarpSize - 1) {
                                const int wr = ow_base + kColsPerPass + col_bias;
                                r1_2 = (v2 && wr >= 0 && wr < W)
                                           ? static_cast<float>(x2_row[wr])
                                           : 0.0f;
                            }
                            acc6 = fmaf(dy0, l2, acc6);
                            acc6 = fmaf(dy1, c0_2, acc6);
                            acc7 = fmaf(dy0, c0_2, acc7);
                            acc7 = fmaf(dy1, c1_2, acc7);
                            acc8 = fmaf(dy0, c1_2, acc8);
                            acc8 = fmaf(dy1, r1_2, acc8);
                            l0 = l1; c0_0 = c0_1; c1_0 = c1_1; r1_0 = r1_1;
                            l1 = l2; c0_1 = c0_2; c1_1 = c1_2; r1_1 = r1_2;
                        }
                    }
                }
            }
        }
    }

    float acc[9] = {acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, acc8};
#pragma unroll
    for (int off = kDepthwiseWarpSize / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            acc[t] += depthwise_shfl_down_off(acc[t], off);
        }
    }
    __shared__ float warp_sums[warps * 9];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            warp_sums[warp * 9 + t] = acc[t];
        }
    }
    __syncthreads();
    if (threadIdx.x < 9) {
        const int t = static_cast<int>(threadIdx.x);
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < warps; ++w) {
            total += warp_sums[w * 9 + t];
        }
        if constexpr (WRITE_PARTIALS) {
            partials[(static_cast<int64_t>(sb) * out_channels + k) * 9 + t] = total;
        } else {
            grad_weight[static_cast<int64_t>(k) * 9 + t] = static_cast<T>(total);
        }
    }
}

template <typename T>
__global__ void depthwise_reduce_partials_3x3_kernel(
    int total_taps, int out_channels, int split_n,
    const float* __restrict__ partials, T* __restrict__ grad_weight) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_taps) return;
    const int64_t stride = static_cast<int64_t>(out_channels) * 9;
    float total = 0.0f;
    for (int s = 0; s < split_n; ++s) {
        total += partials[static_cast<int64_t>(s) * stride + idx];
    }
    grad_weight[idx] = static_cast<T>(total);
}

// One thread per input site.  A site accumulates every filter tap whose
// placement lands on it: the tap row r reads output row
// (h + pad - r * dilation) / stride, and only when that quotient is exact.
// The grid walks one batch item per y index, and x covers that item's sites
// in the order the result is stored (channel innermost or outermost).
template <int KH, int KW, int STRIDE, bool CHANNEL_MAJOR, typename T, typename M>
__global__ void depthwise_conv2d_grad_input_kernel(
    int W, int H, int OW, int OH, int R, int S, int channels, int multiplier,
    int sh, int sw, int ph, int pw, int dh, int dw,
    const T* __restrict__ grad_output, const T* __restrict__ weight,
    T* __restrict__ grad_input) {
    const int kh = (KH != 0) ? KH : R;
    const int kw = (KW != 0) ? KW : S;
    const int stride_h = (STRIDE != 0) ? STRIDE : sh;
    const int stride_w = (STRIDE != 0) ? STRIDE : sw;

    const int in_plane = H * W;
    const int out_plane = OH * OW;
    const int out_channels = channels * multiplier;
    const int total = channels * in_plane;
    const int64_t n = blockIdx.y;

    const T* dy_batch = grad_output +
        (CHANNEL_MAJOR ? n * out_plane * out_channels
                       : n * out_channels * out_plane);
    T* dx_batch = grad_input + n * total;

    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < total;
         j += blockDim.x * gridDim.x) {
        int c, h, w;
        if (CHANNEL_MAJOR) {
            c = j % channels;
            const int rem = j / channels;
            w = rem % W;
            h = rem / W;
        } else {
            c = j / in_plane;
            const int rem = j - c * in_plane;
            h = rem / W;
            w = rem - h * W;
        }
        M acc = M(0);
        for (int m = 0; m < multiplier; ++m) {
            const int k = c * multiplier + m;
            const T* taps = weight + static_cast<int64_t>(k) * R * S;
#pragma unroll
            for (int r = 0; r < kh; ++r) {
                const int hn = h + ph - r * dh;
                if (hn % stride_h != 0) continue;
                const int ho = hn / stride_h;
                if (ho < 0 || ho >= OH) continue;
                const T* tap_row = taps + r * S;
                const int64_t dy_row = CHANNEL_MAJOR
                    ? (static_cast<int64_t>(ho) * OW) * out_channels + k
                    : static_cast<int64_t>(k) * out_plane +
                          static_cast<int64_t>(ho) * OW;
#pragma unroll
                for (int s = 0; s < kw; ++s) {
                    const int wn = w + pw - s * dw;
                    if (wn % stride_w != 0) continue;
                    const int wo = wn / stride_w;
                    if (wo < 0 || wo >= OW) continue;
                    const int64_t dy_index = CHANNEL_MAJOR
                        ? dy_row + static_cast<int64_t>(wo) * out_channels
                        : dy_row + wo;
                    acc += static_cast<M>(tap_row[s]) *
                           static_cast<M>(dy_batch[dy_index]);
                }
            }
        }
        dx_batch[j] = static_cast<T>(acc);
    }
}

// One block per output channel: the block keeps one accumulator per filter
// tap and walks the batches and the output sites.  A site contributes to
// every tap at once, so each operand element is read once per block instead
// of once per tap, and the accumulators are reduced over the block at the
// end.  The tap count is a template parameter so the accumulators stay in
// registers.
template <int KH, int KW, typename T, typename M>
__global__ void depthwise_conv2d_grad_weight_kernel(
    int batch, int channels, int multiplier, int H, int W, int OH, int OW,
    int R, int S, int sh, int sw, int ph, int pw, int dh, int dw,
    const T* __restrict__ grad_output, const T* __restrict__ input,
    T* __restrict__ grad_weight) {
    const int kh = (KH != 0) ? KH : R;
    const int kw = (KW != 0) ? KW : S;
    const int taps = kh * kw;
    const int out_channel = blockIdx.x;
    const int in_channel = out_channel / multiplier;
    const int in_plane = H * W;
    const int out_plane = OH * OW;
    const int out_channels = channels * multiplier;
    const int64_t tap_base = static_cast<int64_t>(out_channel) * taps;

    // One accumulator per tap; for a fixed kernel size the loops below unroll
    // to that count, so the array stays in registers.
    M acc[kMaxDepthwiseTaps];
#pragma unroll
    for (int t = 0; t < taps; ++t) acc[t] = M(0);

    for (int n = 0; n < batch; ++n) {
        const T* dy = grad_output +
            (static_cast<int64_t>(n) * out_channels + out_channel) * out_plane;
        const T* x = input +
            (static_cast<int64_t>(n) * channels + in_channel) * in_plane;
        for (int p = threadIdx.x; p < out_plane; p += blockDim.x) {
            const int oh = p / OW;
            const int ow = p - oh * OW;
            const M dyv = static_cast<M>(dy[p]);
            for (int r = 0; r < kh; ++r) {
                const int hi = oh * sh + r * dh - ph;
                if (hi < 0 || hi >= H) continue;
#pragma unroll
                for (int s = 0; s < kw; ++s) {
                    const int wi = ow * sw + s * dw - pw;
                    if (wi < 0 || wi >= W) continue;
                    acc[r * kw + s] +=
                        dyv * static_cast<M>(x[hi * W + wi]);
                }
            }
        }
    }

    const int lane = threadIdx.x % kDepthwiseWarpSize;
    const int warp = threadIdx.x / kDepthwiseWarpSize;
    const int warps = blockDim.x / kDepthwiseWarpSize;
#pragma unroll
    for (int off = kDepthwiseWarpSize / 2; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < taps; ++t) {
            acc[t] += __shfl_down_sync(kDepthwiseWaveMask, acc[t], off,
                                       kDepthwiseWarpSize);
        }
    }

    __shared__ M warp_sums[(kDepthwiseThreads / kDepthwiseWarpSize) * kMaxDepthwiseTaps];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < taps; ++t) {
            warp_sums[warp * taps + t] = acc[t];
        }
    }
    __syncthreads();
    for (int t = threadIdx.x; t < taps; t += blockDim.x) {
        M total = M(0);
        for (int w = 0; w < warps; ++w) {
            total += warp_sums[w * taps + t];
        }
        grad_weight[tap_base + t] = static_cast<T>(total);
    }
}

// The grouping, dtype and operand extent every depthwise call must share; the
// layout and the gradient's shape are checked by the callers.
bool depthwise_operands_ok(const Tensor& input, const Tensor& weight,
                           int64_t groups) {
    if (input.dim() != 4 || weight.dim() != 4) return false;
    if (groups <= 1 || groups != input.size(1) || weight.size(1) != 1) {
        return false;
    }
    if (weight.size(0) % input.size(1) != 0) return false;
    const DType dtype = input.dtype();
    if (dtype != DType::Float32 && dtype != DType::Float16 &&
        dtype != DType::BFloat16) {
        return false;
    }
    if (weight.dtype() != dtype) return false;
    if (!weight.is_contiguous()) return false;
    if (input.numel() == 0 || weight.numel() == 0) return false;
    // The site loops index with 32-bit arithmetic; refuse a call that would
    // not fit rather than wrap.
    return input.numel() <= 0x7fffffff;
}

bool depthwise_shape_ok(const Tensor& grad_output, const Tensor& input,
                        const Tensor& weight, int64_t groups) {
    if (!depthwise_operands_ok(input, weight, groups)) return false;
    if (grad_output.dim() != 4) return false;
    if (input.size(0) != grad_output.size(0) ||
        weight.size(0) != grad_output.size(1)) {
        return false;
    }
    if (grad_output.dtype() != input.dtype()) return false;
    if (grad_output.numel() == 0 || grad_output.numel() > 0x7fffffff) {
        return false;
    }
    return true;
}

} // namespace

bool conv2d_depthwise_forward_eligible(const Tensor& input,
                                       const Tensor& weight, int64_t groups) {
    if (weight.size(2) * weight.size(3) > kMaxDepthwiseTaps) return false;
    return depthwise_operands_ok(input, weight, groups) &&
           input.is_contiguous();
}

Tensor conv2d_depthwise_forward_cuda(
    const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups,
    const Tensor& bias, const Tensor& out_provided) {
    (void)groups;
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t H = input.size(2), W = input.size(3);
    const int64_t K = weight.size(0), R = weight.size(2), S = weight.size(3);
    const auto sh = static_cast<int>(stride[0]), sw = static_cast<int>(stride[1]);
    const auto ph = static_cast<int>(padding[0]), pw = static_cast<int>(padding[1]);
    const auto dh = static_cast<int>(dilation[0]), dw = static_cast<int>(dilation[1]);
    const int64_t OH = (H + 2 * ph - dh * (R - 1) - 1) / sh + 1;
    const int64_t OW = (W + 2 * pw - dw * (S - 1) - 1) / sw + 1;

    // A buffer the caller handed over is written in place, which spares the
    // allocation and the copy into it; its arrival in the row-major order this
    // kernel writes is what makes it usable.
    Tensor output;
    if (out_provided.defined() && out_provided.dtype() == input.dtype() &&
        out_provided.device() == input.device() &&
        static_cast<std::vector<int64_t>>(out_provided.shape()) ==
            std::vector<int64_t>{N, K, OH, OW} &&
        out_provided.is_contiguous()) {
        output = out_provided;
    } else {
        output = Tensor::empty({N, K, OH, OW}, input.dtype(), input.device());
    }
    const auto stream = getCurrentCUDAStream().stream();
    const int h_extent = static_cast<int>(H), w_extent = static_cast<int>(W);
    const int oh = static_cast<int>(OH), ow = static_cast<int>(OW);
    const int channels = static_cast<int>(C);
    const int mult = static_cast<int>(K / C);
    const int rr = static_cast<int>(R), ss = static_cast<int>(S);
    // A bias of the output's own type, one number per output channel, starts
    // the accumulator; anything else is left to the caller.
    const bool has_bias = bias.defined() && bias.numel() == K &&
                          bias.dtype() == input.dtype() &&
                          bias.is_contiguous();

    // Tiny spatial planes (e.g. decode-step 1D causal conv with OH=1, OW<=8)
    // fill full waves across channels instead of launching one nearly-empty
    // block per channel.
    if (OH * OW <= 8) {
        const int64_t total = N * K * OH * OW;
        const int blocks = depthwise_blocks(total, kDepthwiseThreads);
        auto launch_small = [&](auto kh_ic, auto kw_ic) {
            constexpr int KH = decltype(kh_ic)::value;
            constexpr int KW = decltype(kw_ic)::value;
            switch (input.dtype()) {
                case DType::Float32:
                    depthwise_conv2d_forward_small_spatial_kernel<KH, KW, float, float>
                        <<<blocks, kDepthwiseThreads, 0, stream>>>(
                            static_cast<int>(N), w_extent, h_extent, ow, oh,
                            channels, mult, rr, ss, sh, sw, ph, pw, dh, dw,
                            input.data_ptr<float>(), weight.data_ptr<float>(),
                            has_bias ? bias.data_ptr<float>() : nullptr,
                            output.data_ptr<float>());
                    break;
                case DType::Float16:
                    depthwise_conv2d_forward_small_spatial_kernel<KH, KW, tensorplay::Half, float>
                        <<<blocks, kDepthwiseThreads, 0, stream>>>(
                            static_cast<int>(N), w_extent, h_extent, ow, oh,
                            channels, mult, rr, ss, sh, sw, ph, pw, dh, dw,
                            input.data_ptr<tensorplay::Half>(),
                            weight.data_ptr<tensorplay::Half>(),
                            has_bias ? bias.data_ptr<tensorplay::Half>() : nullptr,
                            output.data_ptr<tensorplay::Half>());
                    break;
                case DType::BFloat16:
                    depthwise_conv2d_forward_small_spatial_kernel<KH, KW, tensorplay::BFloat16, float>
                        <<<blocks, kDepthwiseThreads, 0, stream>>>(
                            static_cast<int>(N), w_extent, h_extent, ow, oh,
                            channels, mult, rr, ss, sh, sw, ph, pw, dh, dw,
                            input.data_ptr<tensorplay::BFloat16>(),
                            weight.data_ptr<tensorplay::BFloat16>(),
                            has_bias ? bias.data_ptr<tensorplay::BFloat16>() : nullptr,
                            output.data_ptr<tensorplay::BFloat16>());
                    break;
                default:
                    TP_THROW(NotImplementedError, "depthwise conv2d forward");
            }
        };
        if (rr == 1 && ss == 4) {
            launch_small(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
        } else if (rr == 3 && ss == 3) {
            launch_small(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
        } else {
            launch_small(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        }
        return output;
    }

    const bool is_specialized =
        (rr == 7 && ss == 7) || (rr == 5 && ss == 5) ||
        (rr == 3 && ss == 3) || (rr == 1 && ss == 1) ||
        (rr == 1 && (ss == 3 || ss == 4 || ss == 5 || ss == 7));
    // Columns per thread: a group spans one row of the input, so the widest
    // group that still gives every channel a full wave of groups wins.  Small
    // planes keep a narrower group and a smaller block instead.
    const int vec = is_specialized ? (ow >= 14 ? 7 : (ow >= 4 ? 4 : 2)) : 1;
    const int group_count = oh * ((ow + vec - 1) / vec);
    const int threads = group_count >= 256 ? 256
                        : (group_count >= 128 ? 128 : kDepthwiseWarpSize);
    const dim3 grid(static_cast<unsigned>((group_count + threads - 1) / threads),
                    static_cast<unsigned>(K), static_cast<unsigned>(N));

    auto launch = [&](auto kh_ic, auto kw_ic, auto vec_ic) {
        constexpr int KH = decltype(kh_ic)::value;
        constexpr int KW = decltype(kw_ic)::value;
        constexpr int VEC = decltype(vec_ic)::value;
        switch (input.dtype()) {
            case DType::Float32:
                depthwise_conv2d_forward_kernel<KH, KW, VEC, float, float>
                    <<<grid, threads, 0, stream>>>(
                        w_extent, h_extent, ow, oh, channels, mult, rr, ss,
                        sh, sw, ph, pw, dh, dw, input.data_ptr<float>(),
                        weight.data_ptr<float>(),
                        has_bias ? bias.data_ptr<float>() : nullptr,
                        output.data_ptr<float>());
                break;
            case DType::Float16:
                depthwise_conv2d_forward_kernel<KH, KW, VEC, tensorplay::Half, float>
                    <<<grid, threads, 0, stream>>>(
                        w_extent, h_extent, ow, oh, channels, mult, rr, ss,
                        sh, sw, ph, pw, dh, dw, input.data_ptr<tensorplay::Half>(),
                        weight.data_ptr<tensorplay::Half>(),
                        has_bias ? bias.data_ptr<tensorplay::Half>() : nullptr,
                        output.data_ptr<tensorplay::Half>());
                break;
            case DType::BFloat16:
                depthwise_conv2d_forward_kernel<KH, KW, VEC, tensorplay::BFloat16,
                                                float>
                    <<<grid, threads, 0, stream>>>(
                        w_extent, h_extent, ow, oh, channels, mult, rr, ss,
                        sh, sw, ph, pw, dh, dw,
                        input.data_ptr<tensorplay::BFloat16>(),
                        weight.data_ptr<tensorplay::BFloat16>(),
                        has_bias ? bias.data_ptr<tensorplay::BFloat16>()
                                 : nullptr,
                        output.data_ptr<tensorplay::BFloat16>());
                break;
            default:
                TP_THROW(NotImplementedError, "depthwise conv2d forward");
        }
    };

    // The tap count is a template parameter: the tap loop unrolls and the
    // accumulators stay in registers.  Filter sizes the models do not use
    // read it at run time instead.
    auto pick_vec = [&](auto kh_ic, auto kw_ic) {
        constexpr int KH = decltype(kh_ic)::value;
        constexpr int KW = decltype(kw_ic)::value;
        if (vec == 7) {
            launch(std::integral_constant<int, KH>{}, std::integral_constant<int, KW>{},
                   std::integral_constant<int, 7>{});
        } else if (vec == 4) {
            launch(std::integral_constant<int, KH>{}, std::integral_constant<int, KW>{},
                   std::integral_constant<int, 4>{});
        } else {
            launch(std::integral_constant<int, KH>{}, std::integral_constant<int, KW>{},
                   std::integral_constant<int, 2>{});
        }
    };

    if (rr == 7 && ss == 7) {
        pick_vec(std::integral_constant<int, 7>{}, std::integral_constant<int, 7>{});
    } else if (rr == 5 && ss == 5) {
        pick_vec(std::integral_constant<int, 5>{}, std::integral_constant<int, 5>{});
    } else if (rr == 3 && ss == 3) {
        pick_vec(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
    } else if (rr == 1 && ss == 1) {
        pick_vec(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else if (rr == 1 && ss == 4) {
        pick_vec(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    } else if (rr == 1 && ss == 3) {
        pick_vec(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{});
    } else if (rr == 1 && ss == 5) {
        pick_vec(std::integral_constant<int, 1>{}, std::integral_constant<int, 5>{});
    } else if (rr == 1 && ss == 7) {
        pick_vec(std::integral_constant<int, 1>{}, std::integral_constant<int, 7>{});
    } else {
        launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{},
               std::integral_constant<int, 1>{});
    }
    return output;
}

bool conv2d_depthwise_grad_input_eligible(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    int64_t groups) {
    if (!depthwise_shape_ok(grad_output, input, weight, groups)) return false;
    // The result keeps the input's order, so that order has to be one of the
    // two dense 4-D ones; the gradient is repacked into it when it differs.
    return input.is_contiguous() || depthwise_channels_last_4d(input);
}

bool conv2d_depthwise_grad_weight_eligible(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    int64_t groups) {
    if (weight.size(2) * weight.size(3) > kMaxDepthwiseTaps) return false;
    // Each operand is read in whichever of the two dense 4-D orders it already
    // has, so neither has to be repacked for this call.
    return depthwise_shape_ok(grad_output, input, weight, groups) &&
           (input.is_contiguous() || depthwise_channels_last_4d(input)) &&
           (grad_output.is_contiguous() ||
            depthwise_channels_last_4d(grad_output));
}

Tensor conv2d_depthwise_grad_input_cuda(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups) {
    (void)groups;
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t H = input.size(2), W = input.size(3);
    const int64_t K = weight.size(0), R = weight.size(2), S = weight.size(3);
    const int64_t OH = grad_output.size(2), OW = grad_output.size(3);
    const int64_t multiplier = K / C;

    // The result keeps the order the forward input arrived in; a gradient
    // stored in the other order is repacked once, which is far cheaper than
    // reading it strided at every tap.
    const bool channel_major = depthwise_channels_last_4d(input);
    Tensor dy = grad_output;
    const bool dy_in_order = channel_major
        ? grad_output.is_contiguous(MemoryFormat::ChannelsLast)
        : grad_output.is_contiguous();
    if (!dy_in_order) {
        dy = grad_output.contiguous(static_cast<int64_t>(
            channel_major ? MemoryFormat::ChannelsLast
                          : MemoryFormat::Contiguous));
    }

    Tensor grad_input = Tensor::empty_like(input, input.dtype(), input.device());
    const auto stream = getCurrentCUDAStream().stream();
    const int in_plane = static_cast<int>(H * W);
    const dim3 grid(depthwise_blocks(C * in_plane, kDepthwiseThreads),
                    static_cast<unsigned>(N));
    const auto sh = static_cast<int>(stride[0]), sw = static_cast<int>(stride[1]);
    const auto ph = static_cast<int>(padding[0]), pw = static_cast<int>(padding[1]);
    const auto dh = static_cast<int>(dilation[0]), dw = static_cast<int>(dilation[1]);
    const int w_extent = static_cast<int>(W), h_extent = static_cast<int>(H);
    const int ow = static_cast<int>(OW), oh = static_cast<int>(OH);
    const int channels = static_cast<int>(C);
    const int mult = static_cast<int>(multiplier);
    const int rr = static_cast<int>(R), ss = static_cast<int>(S);

    // Specialized sliding-window NCHW 3x3 stride-1 dilation-1 mult-1 kernel.
    if (!channel_major && rr == 3 && ss == 3 && sh == 1 && sw == 1 &&
        dh == 1 && dw == 1 && mult == 1 && h_extent >= 2 && w_extent >= 8 &&
        C <= 65535 && N <= 65535) {
        const dim3 fast_grid(static_cast<unsigned>(C), static_cast<unsigned>(N));
        constexpr int fast_threads = 128;
        const size_t align_mask = input.dtype() == DType::Float32 ? 7u : 3u;
        const bool aligned_pair =
            pw == 1 && (w_extent & 1) == 0 && (ow & 1) == 0 &&
            ((reinterpret_cast<uintptr_t>(dy.data_ptr()) & align_mask) == 0) &&
            ((reinterpret_cast<uintptr_t>(grad_input.data_ptr()) & align_mask) == 0);
        auto launch_fast_d = [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            if (aligned_pair) {
                depthwise_conv2d_grad_input_3x3_s1_nchw_kernel<T, true>
                    <<<fast_grid, fast_threads, 0, stream>>>(
                        h_extent, w_extent, oh, ow, ph, pw, channels,
                        dy.data_ptr<T>(), weight.data_ptr<T>(),
                        grad_input.data_ptr<T>());
            } else {
                depthwise_conv2d_grad_input_3x3_s1_nchw_kernel<T, false>
                    <<<fast_grid, fast_threads, 0, stream>>>(
                        h_extent, w_extent, oh, ow, ph, pw, channels,
                        dy.data_ptr<T>(), weight.data_ptr<T>(),
                        grad_input.data_ptr<T>());
            }
        };
        switch (input.dtype()) {
            case DType::Float32: launch_fast_d(static_cast<float*>(nullptr)); return grad_input;
            case DType::Float16: launch_fast_d(static_cast<tensorplay::Half*>(nullptr)); return grad_input;
            case DType::BFloat16: launch_fast_d(static_cast<tensorplay::BFloat16*>(nullptr)); return grad_input;
            default: TP_THROW(NotImplementedError, "depthwise conv2d grad_input");
        }
    }

    // The tap count and the stride are template parameters: the tap loop
    // unrolls, and a unit stride drops the divisibility test on every tap.
    auto launch = [&](auto kh_ic, auto kw_ic, auto step) {
        constexpr int KH = decltype(kh_ic)::value;
        constexpr int KW = decltype(kw_ic)::value;
        constexpr int ST = decltype(step)::value;
        if (channel_major) {
            switch (input.dtype()) {
                case DType::Float32:
                    depthwise_conv2d_grad_input_kernel<KH, KW, ST, true, float, float>
                        <<<grid, kDepthwiseThreads, 0, stream>>>(
                            w_extent, h_extent, ow, oh, rr, ss, channels, mult,
                            sh, sw, ph, pw, dh, dw, dy.data_ptr<float>(),
                            weight.data_ptr<float>(),
                            grad_input.data_ptr<float>());
                    break;
                case DType::Float16:
                    depthwise_conv2d_grad_input_kernel<KH, KW, ST, true,
                                                       tensorplay::Half, float>
                        <<<grid, kDepthwiseThreads, 0, stream>>>(
                            w_extent, h_extent, ow, oh, rr, ss, channels, mult,
                            sh, sw, ph, pw, dh, dw,
                            dy.data_ptr<tensorplay::Half>(),
                            weight.data_ptr<tensorplay::Half>(),
                            grad_input.data_ptr<tensorplay::Half>());
                    break;
                case DType::BFloat16:
                    depthwise_conv2d_grad_input_kernel<KH, KW, ST, true,
                                                       tensorplay::BFloat16, float>
                        <<<grid, kDepthwiseThreads, 0, stream>>>(
                            w_extent, h_extent, ow, oh, rr, ss, channels, mult,
                            sh, sw, ph, pw, dh, dw,
                            dy.data_ptr<tensorplay::BFloat16>(),
                            weight.data_ptr<tensorplay::BFloat16>(),
                            grad_input.data_ptr<tensorplay::BFloat16>());
                    break;
                default:
                    TP_THROW(NotImplementedError, "depthwise conv2d grad_input");
            }
        } else {
            switch (input.dtype()) {
                case DType::Float32:
                    depthwise_conv2d_grad_input_kernel<KH, KW, ST, false, float, float>
                        <<<grid, kDepthwiseThreads, 0, stream>>>(
                            w_extent, h_extent, ow, oh, rr, ss, channels, mult,
                            sh, sw, ph, pw, dh, dw, dy.data_ptr<float>(),
                            weight.data_ptr<float>(),
                            grad_input.data_ptr<float>());
                    break;
                case DType::Float16:
                    depthwise_conv2d_grad_input_kernel<KH, KW, ST, false,
                                                       tensorplay::Half, float>
                        <<<grid, kDepthwiseThreads, 0, stream>>>(
                            w_extent, h_extent, ow, oh, rr, ss, channels, mult,
                            sh, sw, ph, pw, dh, dw,
                            dy.data_ptr<tensorplay::Half>(),
                            weight.data_ptr<tensorplay::Half>(),
                            grad_input.data_ptr<tensorplay::Half>());
                    break;
                case DType::BFloat16:
                    depthwise_conv2d_grad_input_kernel<KH, KW, ST, false,
                                                       tensorplay::BFloat16, float>
                        <<<grid, kDepthwiseThreads, 0, stream>>>(
                            w_extent, h_extent, ow, oh, rr, ss, channels, mult,
                            sh, sw, ph, pw, dh, dw,
                            dy.data_ptr<tensorplay::BFloat16>(),
                            weight.data_ptr<tensorplay::BFloat16>(),
                            grad_input.data_ptr<tensorplay::BFloat16>());
                    break;
                default:
                    TP_THROW(NotImplementedError, "depthwise conv2d grad_input");
            }
        }
    };

    if (rr == 7 && ss == 7 && sh == 1 && sw == 1) {
        launch(std::integral_constant<int, 7>{}, std::integral_constant<int, 7>{},
               std::integral_constant<int, 1>{});
    } else if (rr == 3 && ss == 3 && sh == 1 && sw == 1) {
        launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{},
               std::integral_constant<int, 1>{});
    } else if (rr == 1 && ss == 4 && sh == 1 && sw == 1) {
        launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{},
               std::integral_constant<int, 1>{});
    } else if (sh == 1 && sw == 1) {
        launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{},
               std::integral_constant<int, 1>{});
    } else {
        launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{},
               std::integral_constant<int, 0>{});
    }
    return grad_input;
}

Tensor conv2d_depthwise_grad_weight_cuda(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, int64_t groups) {
    (void)groups;
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t H = input.size(2), W = input.size(3);
    const int64_t K = weight.size(0), R = weight.size(2), S = weight.size(3);
    const int64_t OH = grad_output.size(2), OW = grad_output.size(3);
    const int64_t multiplier = K / C;

    // The kernel walks one channel's sites as a dense run, which is how the
    // row-major order stores them.  An operand in the other order is repacked
    // once here rather than read a channel apart at every position, which
    // would cost a separate transaction per element.
    Tensor dy = grad_output.is_contiguous() ? grad_output
                                            : grad_output.contiguous();
    Tensor x = input.is_contiguous() ? input : input.contiguous();

    Tensor grad_weight = Tensor::empty({K, 1, R, S}, weight.dtype(), weight.device());
    const auto stream = getCurrentCUDAStream().stream();
    // One block per output channel, wide enough to keep every lane busy on
    // the output plane when that plane is small.
    const int64_t positions = OH * OW;
    const int threads = static_cast<int>(std::min<int64_t>(
        kDepthwiseThreads, (positions + kDepthwiseWarpSize - 1) /
                               kDepthwiseWarpSize * kDepthwiseWarpSize));
    const dim3 grid(static_cast<unsigned>(K));
    const auto sh = static_cast<int>(stride[0]), sw = static_cast<int>(stride[1]);
    const auto ph = static_cast<int>(padding[0]), pw = static_cast<int>(padding[1]);
    const auto dh = static_cast<int>(dilation[0]), dw = static_cast<int>(dilation[1]);
    const int h_extent = static_cast<int>(H), w_extent = static_cast<int>(W);
    const int oh = static_cast<int>(OH), ow = static_cast<int>(OW);
    const int channels = static_cast<int>(C);
    const int mult = static_cast<int>(multiplier);
    const int batch = static_cast<int>(N);
    const int rr = static_cast<int>(R), ss = static_cast<int>(S);

    // Specialized sliding-window NCHW 3x3 stride-1 dilation-1 filter gradient
    // with deterministic batch splitting across grid.y to saturate all SMs.
    if (rr == 3 && ss == 3 && sh == 1 && sw == 1 && dh == 1 && dw == 1 &&
        oh >= 2 && ow >= 8 && K <= 65535 && batch > 0) {
        int split_n = 1;
        if (batch > 1 && K < 4096) {
            const int want = static_cast<int>((4096 + K - 1) / K);
            split_n = std::min(batch, std::min(want, 32));
        }
        const int64_t n_per_split = (batch + split_n - 1) / split_n;
        split_n = static_cast<int>((batch + n_per_split - 1) / n_per_split);
        const dim3 fast_grid(static_cast<unsigned>(K),
                             static_cast<unsigned>(split_n));
        Tensor partials;
        float* part_ptr = nullptr;
        if (split_n > 1) {
            partials = Tensor::empty({split_n, K, 3, 3}, DType::Float32,
                                     weight.device());
            part_ptr = partials.data_ptr<float>();
        }
        const size_t align_mask = weight.dtype() == DType::Float32 ? 7u : 3u;
        const bool aligned_pair =
            pw == 1 && (w_extent & 1) == 0 && (ow & 1) == 0 &&
            ((reinterpret_cast<uintptr_t>(dy.data_ptr()) & align_mask) == 0) &&
            ((reinterpret_cast<uintptr_t>(x.data_ptr()) & align_mask) == 0);
        auto launch_fast_w = [&](auto tag) {
            using T = std::remove_pointer_t<decltype(tag)>;
            if (split_n > 1) {
                if (aligned_pair) {
                    depthwise_conv2d_grad_weight_3x3_s1_nchw_kernel<T, true, true>
                        <<<fast_grid, kDepthwiseWgradThreads, 0, stream>>>(
                            batch, channels, mult, h_extent, w_extent, oh, ow,
                            ph, pw, split_n, dy.data_ptr<T>(), x.data_ptr<T>(),
                            part_ptr, nullptr);
                } else {
                    depthwise_conv2d_grad_weight_3x3_s1_nchw_kernel<T, true, false>
                        <<<fast_grid, kDepthwiseWgradThreads, 0, stream>>>(
                            batch, channels, mult, h_extent, w_extent, oh, ow,
                            ph, pw, split_n, dy.data_ptr<T>(), x.data_ptr<T>(),
                            part_ptr, nullptr);
                }
                const int total_taps = static_cast<int>(K) * 9;
                const unsigned rblocks =
                    static_cast<unsigned>((total_taps + 255) / 256);
                depthwise_reduce_partials_3x3_kernel<T>
                    <<<rblocks, 256, 0, stream>>>(
                        total_taps, static_cast<int>(K), split_n, part_ptr,
                        grad_weight.data_ptr<T>());
            } else {
                if (aligned_pair) {
                    depthwise_conv2d_grad_weight_3x3_s1_nchw_kernel<T, false, true>
                        <<<fast_grid, kDepthwiseWgradThreads, 0, stream>>>(
                            batch, channels, mult, h_extent, w_extent, oh, ow,
                            ph, pw, 1, dy.data_ptr<T>(), x.data_ptr<T>(),
                            nullptr, grad_weight.data_ptr<T>());
                } else {
                    depthwise_conv2d_grad_weight_3x3_s1_nchw_kernel<T, false, false>
                        <<<fast_grid, kDepthwiseWgradThreads, 0, stream>>>(
                            batch, channels, mult, h_extent, w_extent, oh, ow,
                            ph, pw, 1, dy.data_ptr<T>(), x.data_ptr<T>(),
                            nullptr, grad_weight.data_ptr<T>());
                }
            }
        };
        switch (weight.dtype()) {
            case DType::Float32: launch_fast_w(static_cast<float*>(nullptr)); return grad_weight;
            case DType::Float16: launch_fast_w(static_cast<tensorplay::Half*>(nullptr)); return grad_weight;
            case DType::BFloat16: launch_fast_w(static_cast<tensorplay::BFloat16*>(nullptr)); return grad_weight;
            default: TP_THROW(NotImplementedError, "depthwise conv2d grad_weight");
        }
    }

    auto launch = [&](auto kh_ic, auto kw_ic) {
        constexpr int KH = decltype(kh_ic)::value;
        constexpr int KW = decltype(kw_ic)::value;
        switch (weight.dtype()) {
            case DType::Float32:
                depthwise_conv2d_grad_weight_kernel<KH, KW, float, float>
                    <<<grid, threads, 0, stream>>>(
                        batch, channels, mult, h_extent, w_extent, oh, ow,
                        rr, ss, sh, sw, ph, pw, dh, dw,
                        dy.data_ptr<float>(), x.data_ptr<float>(),
                        grad_weight.data_ptr<float>());
                break;
            case DType::Float16:
                depthwise_conv2d_grad_weight_kernel<KH, KW, tensorplay::Half, float>
                    <<<grid, threads, 0, stream>>>(
                        batch, channels, mult, h_extent, w_extent, oh, ow,
                        rr, ss, sh, sw, ph, pw, dh, dw,
                        dy.data_ptr<tensorplay::Half>(),
                        x.data_ptr<tensorplay::Half>(),
                        grad_weight.data_ptr<tensorplay::Half>());
                break;
            case DType::BFloat16:
                depthwise_conv2d_grad_weight_kernel<KH, KW, tensorplay::BFloat16,
                                                    float>
                    <<<grid, threads, 0, stream>>>(
                        batch, channels, mult, h_extent, w_extent, oh, ow,
                        rr, ss, sh, sw, ph, pw, dh, dw,
                        dy.data_ptr<tensorplay::BFloat16>(),
                        x.data_ptr<tensorplay::BFloat16>(),
                        grad_weight.data_ptr<tensorplay::BFloat16>());
                break;
            default:
                TP_THROW(NotImplementedError, "depthwise conv2d grad_weight");
        }
    };

    if (rr == 7 && ss == 7) {
        launch(std::integral_constant<int, 7>{}, std::integral_constant<int, 7>{});
    } else if (rr == 5 && ss == 5) {
        launch(std::integral_constant<int, 5>{}, std::integral_constant<int, 5>{});
    } else if (rr == 3 && ss == 3) {
        launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
    } else if (rr == 1 && ss == 1) {
        launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else if (rr == 1 && ss == 4) {
        launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    } else {
        launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    }
    return grad_weight;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, DepthwiseConv2dKernels) {
    // depthwise / slow convolutions
    m.impl("_conv_depthwise2d", interop__conv_depthwise2d_cuda);
    m.impl("_conv_depthwise2d.out", interop__conv_depthwise2d_out_cuda);
}

} // namespace cuda
} // namespace tensorplay
