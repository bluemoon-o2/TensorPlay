#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "Half.h"
#include "BFloat16.h"
#include "ConvIm2colKernels.cuh"

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

// Vectorized sW == 1, dW == 1 im2col for 2-byte (kVec=8) and 4-byte (kVec=4)
// elements: writes one 16-byte uint4 per thread with pure register packing
// (zero local-memory spills) and hoisted block-uniform (n, ci, kh, kw).
template <int Bytes>
__global__ void im2col_vec16_s1_kernel(
        const void* __restrict__ in_raw, uint4* __restrict__ col_vec,
        int32_t C, int32_t H, int32_t W,
        int32_t kH, int32_t kW,
        int32_t pH, int32_t pW,
        int32_t sH, int32_t dH,
        int32_t OH, int32_t OW_vec) {
    constexpr int32_t kVec = 16 / Bytes;
    const int32_t l_vec = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t L_vec = OH * OW_vec;
    if (l_vec >= L_vec) return;
    const int32_t plane = static_cast<int32_t>(blockIdx.y);
    const int32_t n = static_cast<int32_t>(blockIdx.z);
    const int32_t kw_kh = kH * kW;
    const int32_t ci = plane / kw_kh;
    const int32_t rem = plane - ci * kw_kh;
    const int32_t kh = rem / kW;
    const int32_t kw = rem - kh * kW;
    const int32_t oh = l_vec / OW_vec;
    const int32_t owv = l_vec - oh * OW_vec;
    const int32_t ih = oh * sH - pH + kh * dH;
    const int32_t iw0 = owv * kVec - pW + kw;
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if (ih >= 0 && ih < H) {
        const int64_t row_off =
            (static_cast<int64_t>(n) * C + ci) * (static_cast<int64_t>(H) * W) +
            static_cast<int64_t>(ih) * W;
        if constexpr (Bytes == 2) {
            const uint16_t* row = static_cast<const uint16_t*>(in_raw) + row_off;
            if (iw0 >= 0 && iw0 + 8 <= W && ((iw0 & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u)) {
                out_v = __ldg(reinterpret_cast<const uint4*>(row + iw0));
            } else {
                const uint32_t e0 = (iw0 + 0 >= 0 && iw0 + 0 < W) ? __ldg(row + iw0 + 0) : 0u;
                const uint32_t e1 = (iw0 + 1 >= 0 && iw0 + 1 < W) ? __ldg(row + iw0 + 1) : 0u;
                const uint32_t e2 = (iw0 + 2 >= 0 && iw0 + 2 < W) ? __ldg(row + iw0 + 2) : 0u;
                const uint32_t e3 = (iw0 + 3 >= 0 && iw0 + 3 < W) ? __ldg(row + iw0 + 3) : 0u;
                const uint32_t e4 = (iw0 + 4 >= 0 && iw0 + 4 < W) ? __ldg(row + iw0 + 4) : 0u;
                const uint32_t e5 = (iw0 + 5 >= 0 && iw0 + 5 < W) ? __ldg(row + iw0 + 5) : 0u;
                const uint32_t e6 = (iw0 + 6 >= 0 && iw0 + 6 < W) ? __ldg(row + iw0 + 6) : 0u;
                const uint32_t e7 = (iw0 + 7 >= 0 && iw0 + 7 < W) ? __ldg(row + iw0 + 7) : 0u;
                out_v.x = e0 | (e1 << 16);
                out_v.y = e2 | (e3 << 16);
                out_v.z = e4 | (e5 << 16);
                out_v.w = e6 | (e7 << 16);
            }
        } else {
            const uint32_t* row = static_cast<const uint32_t*>(in_raw) + row_off;
            if (iw0 >= 0 && iw0 + 4 <= W && ((iw0 & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u)) {
                out_v = __ldg(reinterpret_cast<const uint4*>(row + iw0));
            } else {
                out_v.x = (iw0 + 0 >= 0 && iw0 + 0 < W) ? __ldg(row + iw0 + 0) : 0u;
                out_v.y = (iw0 + 1 >= 0 && iw0 + 1 < W) ? __ldg(row + iw0 + 1) : 0u;
                out_v.z = (iw0 + 2 >= 0 && iw0 + 2 < W) ? __ldg(row + iw0 + 2) : 0u;
                out_v.w = (iw0 + 3 >= 0 && iw0 + 3 < W) ? __ldg(row + iw0 + 3) : 0u;
            }
        }
    }
    const int64_t CP = static_cast<int64_t>(C) * kw_kh;
    col_vec[(static_cast<int64_t>(n) * CP + plane) * L_vec + l_vec] = out_v;
}

template <typename T>
__global__ void im2col_fast_kernel(const T* __restrict__ in, T* __restrict__ col,
                                   int32_t C, int32_t H, int32_t W,
                                   int32_t kH, int32_t kW,
                                   int32_t pH, int32_t pW,
                                   int32_t sH, int32_t sW,
                                   int32_t dH, int32_t dW,
                                   int32_t OH, int32_t OW) {
    const int32_t l = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t L = OH * OW;
    if (l >= L) return;
    const int32_t plane = static_cast<int32_t>(blockIdx.y);
    const int32_t n = static_cast<int32_t>(blockIdx.z);
    const int32_t kw_kh = kH * kW;
    const int32_t ci = plane / kw_kh;
    const int32_t rem = plane - ci * kw_kh;
    const int32_t kh = rem / kW;
    const int32_t kw = rem - kh * kW;
    const int32_t oh = l / OW;
    const int32_t ow = l - oh * OW;
    const int32_t ih = oh * sH - pH + kh * dH;
    const int32_t iw = ow * sW - pW + kw * dW;
    T v = T(0);
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        v = in[(static_cast<int64_t>(n) * C + ci) * (static_cast<int64_t>(H) * W) +
               static_cast<int64_t>(ih) * W + iw];
    }
    const int64_t CP = static_cast<int64_t>(C) * kw_kh;
    col[(static_cast<int64_t>(n) * CP + plane) * L + l] = v;
}

template <typename T, typename AccT>
__global__ void col2im_fast_kernel(const T* __restrict__ col, T* __restrict__ im,
                                   int32_t C, int32_t H, int32_t W,
                                   int32_t kH, int32_t kW,
                                   int32_t pH, int32_t pW,
                                   int32_t sH, int32_t sW,
                                   int32_t dH, int32_t dW,
                                   int32_t OH, int32_t OW) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t hw = H * W;
    if (idx >= hw) return;
    const int32_t ci = static_cast<int32_t>(blockIdx.y);
    const int32_t n = static_cast<int32_t>(blockIdx.z);
    const int32_t ih = idx / W;
    const int32_t iw = idx - ih * W;
    const int64_t L = static_cast<int64_t>(OH) * OW;
    const int64_t n_base =
        (static_cast<int64_t>(n) * C + ci) * (static_cast<int64_t>(kH) * kW);
    AccT acc = AccT(0);
    for (int32_t kh = 0; kh < kH; ++kh) {
        const int32_t h_pad = ih + pH - kh * dH;
        if (h_pad < 0 || h_pad % sH != 0) continue;
        const int32_t oh = h_pad / sH;
        if (oh >= OH) continue;
        for (int32_t kw = 0; kw < kW; ++kw) {
            const int32_t w_pad = iw + pW - kw * dW;
            if (w_pad < 0 || w_pad % sW != 0) continue;
            const int32_t ow = w_pad / sW;
            if (ow >= OW) continue;
            const int64_t plane = n_base + kh * kW + kw;
            acc += static_cast<AccT>(col[plane * L + oh * OW + ow]);
        }
    }
    im[(static_cast<int64_t>(n) * C + ci) * hw + idx] = static_cast<T>(acc);
}

}  // namespace

Tensor im2col_cuda(const Tensor& self, const std::vector<int64_t>& kernel_size,
                   const std::vector<int64_t>& dilation,
                   const std::vector<int64_t>& padding,
                   const std::vector<int64_t>& stride) {
    if (kernel_size.size() != 2 || dilation.size() != 2 || padding.size() != 2 ||
        stride.size() != 2)
        TP_THROW(ValueError, "im2col: expected 2-element kernel_size/dilation/padding/stride");
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    const bool batched = input.dim() == 4;
    if (!batched && input.dim() != 3)
        TP_THROW(ValueError, "im2col: expected 3D (unbatched) or 4D input");
    const bool lowp = input.dtype() == DType::Float16 || input.dtype() == DType::BFloat16;
    const int64_t b = batched ? 1 : 0;
    const int64_t N = batched ? input.size(0) : 1;
    const int64_t C = input.size(b);
    const int64_t H = input.size(b + 1);
    const int64_t W = input.size(b + 2);
    const int64_t OH = (H + 2 * padding[0] - (dilation[0] * (kernel_size[0] - 1) + 1)) / stride[0] + 1;
    const int64_t OW = (W + 2 * padding[1] - (dilation[1] * (kernel_size[1] - 1) + 1)) / stride[1] + 1;
    if (OH <= 0 || OW <= 0) TP_THROW(RuntimeError, "im2col: calculated shape is too small");

    const int64_t CP = C * kernel_size[0] * kernel_size[1];
    const int64_t L = OH * OW;
    const bool fast_ok =
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64 ||
         lowp) &&
        CP >= 1 && CP <= 65535 && N >= 1 && N <= 65535 &&
        L >= 1 && L <= INT32_MAX && H * W <= INT32_MAX &&
        (L + 255) / 256 <= 2147483647LL;
    if (fast_ok) {
        Tensor out = Tensor::empty({N, CP, L}, input.dtype(), input.device());
        const auto stream = getCurrentCUDAStream().stream();
        const int64_t esz = static_cast<int64_t>(input.itemsize());
        const int64_t kVec = (esz == 2 || esz == 4) ? (16 / esz) : 0;
        const bool vec_ok =
            (esz == 2 || esz == 4) && stride[1] == 1 && dilation[1] == 1 &&
            OW >= kVec && (OW % kVec == 0) &&
            (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u;
        if (vec_ok) {
            const int64_t OW_vec = OW / kVec;
            const int64_t L_vec = OH * OW_vec;
            const int thr = L_vec <= 128 ? 128 : 256;
            const dim3 grid(static_cast<unsigned>((L_vec + thr - 1) / thr),
                            static_cast<unsigned>(CP), static_cast<unsigned>(N));
            if (esz == 2) {
                im2col_vec16_s1_kernel<2><<<grid, thr, 0, stream>>>(
                    input.data_ptr(), static_cast<uint4*>(out.data_ptr()),
                    static_cast<int32_t>(C), static_cast<int32_t>(H), static_cast<int32_t>(W),
                    static_cast<int32_t>(kernel_size[0]), static_cast<int32_t>(kernel_size[1]),
                    static_cast<int32_t>(padding[0]), static_cast<int32_t>(padding[1]),
                    static_cast<int32_t>(stride[0]), static_cast<int32_t>(dilation[0]),
                    static_cast<int32_t>(OH), static_cast<int32_t>(OW_vec));
            } else {
                im2col_vec16_s1_kernel<4><<<grid, thr, 0, stream>>>(
                    input.data_ptr(), static_cast<uint4*>(out.data_ptr()),
                    static_cast<int32_t>(C), static_cast<int32_t>(H), static_cast<int32_t>(W),
                    static_cast<int32_t>(kernel_size[0]), static_cast<int32_t>(kernel_size[1]),
                    static_cast<int32_t>(padding[0]), static_cast<int32_t>(padding[1]),
                    static_cast<int32_t>(stride[0]), static_cast<int32_t>(dilation[0]),
                    static_cast<int32_t>(OH), static_cast<int32_t>(OW_vec));
            }
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
                TP_THROW(RuntimeError, std::string("im2col CUDA: ") + cudaGetErrorString(err));
            if (!batched) out = out.squeeze(0);
            return out;
        }
        const dim3 threads(256, 1, 1);
        const dim3 grid(static_cast<unsigned>((L + 255) / 256),
                        static_cast<unsigned>(CP), static_cast<unsigned>(N));
#define TP_I2C_FAST(ctype, name_) \
        case DType::name_: \
            im2col_fast_kernel<ctype><<<grid, threads, 0, stream>>>( \
                input.data_ptr<ctype>(), out.data_ptr<ctype>(), \
                static_cast<int32_t>(C), static_cast<int32_t>(H), static_cast<int32_t>(W), \
                static_cast<int32_t>(kernel_size[0]), static_cast<int32_t>(kernel_size[1]), \
                static_cast<int32_t>(padding[0]), static_cast<int32_t>(padding[1]), \
                static_cast<int32_t>(stride[0]), static_cast<int32_t>(stride[1]), \
                static_cast<int32_t>(dilation[0]), static_cast<int32_t>(dilation[1]), \
                static_cast<int32_t>(OH), static_cast<int32_t>(OW)); \
            break;
        switch (input.dtype()) {
            TP_I2C_FAST(float, Float32)
            TP_I2C_FAST(double, Float64)
            TP_I2C_FAST(Half, Float16)
            TP_I2C_FAST(BFloat16, BFloat16)
            default: break;
        }
#undef TP_I2C_FAST
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
            TP_THROW(RuntimeError, std::string("im2col CUDA: ") + cudaGetErrorString(err));
        if (!batched) out = out.squeeze(0);
        return out;
    }

    Tensor work = lowp ? input.to(DType::Float32) : input;
    Tensor out = Tensor::empty({N, CP, L}, work.dtype(), work.device());

    const int64_t total = N * CP * L;
    dim3 threads(256, 1, 1);
    dim3 grid(cuda_blocks(total, 256), 1, 1);
    if (work.dtype() == DType::Float64) {
        im2col_kernel<double><<<grid, threads, 0, getCurrentCUDAStream().stream()>>>(
            work.data_ptr<double>(), out.data_ptr<double>(), N, C, H, W, kernel_size[0],
            kernel_size[1], padding[0], padding[1], stride[0], stride[1], dilation[0],
            dilation[1], OH, OW);
    } else {
        im2col_kernel<float><<<grid, threads, 0, getCurrentCUDAStream().stream()>>>(
            work.data_ptr<float>(), out.data_ptr<float>(), N, C, H, W, kernel_size[0],
            kernel_size[1], padding[0], padding[1], stride[0], stride[1], dilation[0],
            dilation[1], OH, OW);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        TP_THROW(RuntimeError, std::string("im2col CUDA: ") + cudaGetErrorString(err));
    if (!batched) out = out.squeeze(0);
    return lowp ? out.to(input.dtype()) : out;
}

Tensor col2im_cuda(const Tensor& self, const std::vector<int64_t>& output_size,
                   const std::vector<int64_t>& kernel_size,
                   const std::vector<int64_t>& dilation,
                   const std::vector<int64_t>& padding,
                   const std::vector<int64_t>& stride) {
    if (output_size.size() != 2)
        TP_THROW(ValueError, "col2im: output_size must have 2 elements");
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    const bool batched = input.dim() == 3;
    if (!batched && input.dim() != 2)
        TP_THROW(ValueError, "col2im: expected 2D (unbatched) or 3D input");
    const bool lowp = input.dtype() == DType::Float16 || input.dtype() == DType::BFloat16;
    const int64_t H = output_size[0], W = output_size[1];
    const int64_t OH = (H + 2 * padding[0] - (dilation[0] * (kernel_size[0] - 1) + 1)) / stride[0] + 1;
    const int64_t OW = (W + 2 * padding[1] - (dilation[1] * (kernel_size[1] - 1) + 1)) / stride[1] + 1;
    const int64_t CP = input.size(input.dim() - 2);
    const int64_t L = input.size(input.dim() - 1);
    if (CP % (kernel_size[0] * kernel_size[1]) != 0 || L != OH * OW)
        TP_THROW(RuntimeError, "col2im: input shape does not match kernel/output parameters");
    const int64_t C = CP / (kernel_size[0] * kernel_size[1]);
    const int64_t N = batched ? input.size(0) : 1;

    const bool fast_ok =
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64 ||
         lowp) &&
        C >= 1 && C <= 65535 && N >= 1 && N <= 65535 &&
        H * W >= 1 && H * W <= INT32_MAX && L <= INT32_MAX &&
        stride[0] > 0 && stride[1] > 0;
    if (fast_ok) {
        Tensor out = Tensor::empty({N, C, H, W}, input.dtype(), input.device());
        const dim3 threads(256, 1, 1);
        const dim3 grid(static_cast<unsigned>((H * W + 255) / 256),
                        static_cast<unsigned>(C), static_cast<unsigned>(N));
        const auto stream = getCurrentCUDAStream().stream();
#define TP_C2I_FAST(ctype, acct, name_) \
        case DType::name_: \
            col2im_fast_kernel<ctype, acct><<<grid, threads, 0, stream>>>( \
                input.data_ptr<ctype>(), out.data_ptr<ctype>(), \
                static_cast<int32_t>(C), static_cast<int32_t>(H), static_cast<int32_t>(W), \
                static_cast<int32_t>(kernel_size[0]), static_cast<int32_t>(kernel_size[1]), \
                static_cast<int32_t>(padding[0]), static_cast<int32_t>(padding[1]), \
                static_cast<int32_t>(stride[0]), static_cast<int32_t>(stride[1]), \
                static_cast<int32_t>(dilation[0]), static_cast<int32_t>(dilation[1]), \
                static_cast<int32_t>(OH), static_cast<int32_t>(OW)); \
            break;
        switch (input.dtype()) {
            TP_C2I_FAST(float, float, Float32)
            TP_C2I_FAST(double, double, Float64)
            TP_C2I_FAST(Half, float, Float16)
            TP_C2I_FAST(BFloat16, float, BFloat16)
            default: break;
        }
#undef TP_C2I_FAST
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
            TP_THROW(RuntimeError, std::string("col2im CUDA: ") + cudaGetErrorString(err));
        if (!batched) out = out.squeeze(0);
        return out;
    }

    Tensor work = lowp ? input.to(DType::Float32) : input;
    Tensor out = Tensor::empty({N, C, H, W}, work.dtype(), work.device());
    const int64_t frame = C * H * W;
    dim3 threads(128, 1, 1);
    dim3 grid(cuda_blocks(frame, 128), 1, static_cast<unsigned>(N));
    if (work.dtype() == DType::Float64) {
        col2im_kernel<double><<<grid, threads, 0, getCurrentCUDAStream().stream()>>>(
            work.data_ptr<double>(), out.data_ptr<double>(), C, H, W, kernel_size[0],
            kernel_size[1], padding[0], padding[1], stride[0], stride[1], dilation[0],
            dilation[1], OH, OW);
    } else {
        col2im_kernel<float><<<grid, threads, 0, getCurrentCUDAStream().stream()>>>(
            work.data_ptr<float>(), out.data_ptr<float>(), C, H, W, kernel_size[0],
            kernel_size[1], padding[0], padding[1], stride[0], stride[1], dilation[0],
            dilation[1], OH, OW);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        TP_THROW(RuntimeError, std::string("col2im CUDA: ") + cudaGetErrorString(err));
    if (!batched) out = out.squeeze(0);
    return lowp ? out.to(input.dtype()) : out;
}

Tensor im2col_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& input_size,
                            const std::vector<int64_t>& kernel_size,
                            const std::vector<int64_t>& dilation,
                            const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& stride) {
    std::vector<int64_t> output_size = {input_size[input_size.size() - 2],
                                        input_size[input_size.size() - 1]};
    return col2im_cuda(grad_output, output_size, kernel_size, dilation, padding, stride);
}

Tensor col2im_backward_cuda(const Tensor& grad_output, const std::vector<int64_t>& input_size,
                            const std::vector<int64_t>& output_size,
                            const std::vector<int64_t>& kernel_size,
                            const std::vector<int64_t>& dilation,
                            const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& stride) {
    (void)input_size;
    (void)output_size;
    return im2col_cuda(grad_output, kernel_size, dilation, padding, stride);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, Im2ColKernels) {
    m.impl("im2col", im2col_cuda);
    m.impl("im2col_backward", im2col_backward_cuda);
    m.impl("col2im", col2im_cuda);
    m.impl("col2im_backward", col2im_backward_cuda);
}

}
}
