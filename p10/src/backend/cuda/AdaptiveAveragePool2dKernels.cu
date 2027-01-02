#include "QuantNative.h"
#include "QuantTensorOperators.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "Exception.h"

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensorplay {
namespace cuda {

namespace {

std::pair<int64_t, int64_t> get_pair(const std::vector<int64_t>& value) {
    if (value.size() == 1) return {value[0], value[0]};
    if (value.size() == 2) return {value[0], value[1]};
    TP_THROW(ValueError, "adaptive_avg_pool2d: output_size must have one or two elements");
}

bool is_adaptive_pool_cuda_dtype(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float64 ||
           dtype == DType::Float16 || dtype == DType::BFloat16;
}

Tensor& write_pooling_out(const char* op, Tensor value, Tensor& out) {
    if (!out.defined()) {
        out = std::move(value);
        return out;
    }
    if (out.dtype() != value.dtype()) {
        TP_THROW(TypeError, op, ": output dtype must match result dtype");
    }
    if (out.device() != value.device()) {
        TP_THROW(DeviceMismatchError,
                 op, ": output device must match input device");
    }
    const auto target = static_cast<std::vector<int64_t>>(value.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != target) {
        out.resize_(target);
    }
    out.copy_(value);
    return out;
}

}

template <typename T, typename M>
__global__ void adaptive_avg_pool2d_forward_kernel(
    const T* input,
    T* output,
    int64_t isizeH,
    int64_t isizeW,
    int64_t osizeH,
    int64_t osizeW,
    int64_t h_blocks) {
    // One block covers a (plane, output-row band) pair: index math reduces to
    // two divisions per thread, and the grid keeps enough blocks resident.
    const int64_t plane = blockIdx.x / h_blocks;
    const int64_t h_band = blockIdx.x % h_blocks;
    input += plane * isizeH * isizeW;
    output += plane * osizeH * osizeW;

    const int64_t oh = h_band * blockDim.y + threadIdx.y;
    if (oh >= osizeH) return;

    const int64_t h_start = (oh * isizeH) / osizeH;
    const int64_t h_end = ((oh + 1) * isizeH + osizeH - 1) / osizeH;

    const int64_t ostepW = blockDim.x;
    for (int64_t ow = threadIdx.x; ow < osizeW; ow += ostepW) {
        const int64_t w_start = (ow * isizeW) / osizeW;
        const int64_t w_end = ((ow + 1) * isizeW + osizeW - 1) / osizeW;

        M sum = M(0);
        for (int64_t ih = h_start; ih < h_end; ++ih) {
            const T* row = input + ih * isizeW;
            for (int64_t iw = w_start; iw < w_end; ++iw) {
                sum += static_cast<M>(row[iw]);
            }
        }
        output[oh * osizeW + ow] = static_cast<T>(
            sum / static_cast<M>((h_end - h_start) * (w_end - w_start)));
    }
}

// Fold of one sixteen-byte span into the carry type.  The span holds ordinary
// elements of the plane, so a wide load is just a cheaper way to read them.
template <typename T, typename M>
__device__ __forceinline__ M span_sum(const uint4& raw) {
    const T* values = reinterpret_cast<const T*>(&raw);
    constexpr int kSpan = static_cast<int>(16 / sizeof(T));
    M sum = M(0);
#pragma unroll
    for (int i = 0; i < kSpan; ++i) {
        sum += static_cast<M>(values[i]);
    }
    return sum;
}

// One slice of one plane folded into a single value.  Every input position
// feeds the one output, so the parallelism has to come from the window instead
// of from the output count: a block owns a contiguous stretch of the plane,
// threads walk it with wide loads and fold their lanes once at the end.
// Handing one thread a plane would leave all but a handful of the machine's
// lanes idle, and tying a block to a whole plane would do the same for inputs
// with few large planes.  When the plane is split, the block writes into the
// partial buffer; when it is not, the block is the whole answer and writes
// straight to the output.
template <typename T, typename M>
__global__ void adaptive_avg_pool2d_slice_kernel(const T* __restrict__ input,
                                                 T* __restrict__ direct,
                                                 M* __restrict__ partials,
                                                 int64_t count,
                                                 int64_t chunk,
                                                 int64_t slices) {
    const int64_t plane = blockIdx.x / slices;
    const int64_t slice = blockIdx.x - plane * slices;
    const T* src = input + plane * count;
    const int64_t begin = slice * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    constexpr int kSpan = static_cast<int>(16 / sizeof(T));
    M sum = M(0);
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        const int64_t spans = (end / kSpan) - (begin / kSpan);
        const uint4* packs = reinterpret_cast<const uint4*>(src);
        const int64_t first = begin / kSpan;
        for (int64_t i = threadIdx.x; i < spans; i += blockDim.x) {
            sum += span_sum<T, M>(packs[first + i]);
        }
        for (int64_t i = begin + (spans * kSpan) + threadIdx.x; i < end;
             i += blockDim.x) {
            sum += static_cast<M>(src[i]);
        }
    } else {
        for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
            sum += static_cast<M>(src[i]);
        }
    }

    __shared__ M warp_sums[32];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffffffffffull, sum, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int warps = (blockDim.x + 31) >> 5;
        M total = (lane < warps) ? warp_sums[lane] : M(0);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffffffffffull, total, offset);
        }
        if (lane == 0) {
            if (partials != nullptr) {
                partials[blockIdx.x] = total;
            } else {
                direct[plane] = static_cast<T>(total / static_cast<M>(count));
            }
        }
    }
}

// Combine the slice partials of every plane.  The order is fixed by the slice
// index, so the answer does not depend on how the machine scheduled the blocks.
template <typename T, typename M>
__global__ void adaptive_avg_pool2d_fold_kernel(const M* __restrict__ partials,
                                                T* __restrict__ output,
                                                int64_t slices,
                                                int64_t count) {
    const M* base = partials + static_cast<int64_t>(blockIdx.x) * slices;
    M sum = M(0);
    for (int64_t i = threadIdx.x; i < slices; i += blockDim.x) {
        sum += base[i];
    }
    __shared__ M warp_sums[32];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffffffffffull, sum, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int warps = (blockDim.x + 31) >> 5;
        M total = (lane < warps) ? warp_sums[lane] : M(0);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xffffffffffffffffull, total, offset);
        }
        if (lane == 0) {
            output[blockIdx.x] = static_cast<T>(total / static_cast<M>(count));
        }
    }
}

// Cooperative exact-divisible pooling kernel: `Group` consecutive lanes
// read consecutive 16-byte vectors of each output window with unit stride and
// fold horizontally inside the warp before lane 0 writes the average.
template <typename T, typename M, int Group>
__global__ void adaptive_avg_pool2d_div_vec_kernel(
        const uint4* __restrict__ input_vec,
        T* __restrict__ output,
        int64_t total_out,
        int64_t osizeH,
        int64_t osizeW,
        int64_t isizeH,
        int64_t w_in_vec,
        int64_t kH,
        M area_denom) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t out_idx = tid / Group;
    const int sub = static_cast<int>(tid & (Group - 1));
    M sum = M(0);
    if (out_idx < total_out) {
        const int64_t ow = out_idx % osizeW;
        const int64_t tmp = out_idx / osizeW;
        const int64_t oh = tmp % osizeH;
        const int64_t plane = tmp / osizeH;
        const uint4* ptr = input_vec +
            (plane * isizeH + oh * kH) * w_in_vec + ow * Group + sub;
        for (int64_t r = 0; r < kH; ++r) {
            sum += span_sum<T, M>(ptr[r * w_in_vec]);
        }
    }
    #pragma unroll
    for (int offset = Group / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffffffffffull, sum, offset);
    }
    if (sub == 0 && out_idx < total_out) {
        output[out_idx] = static_cast<T>(sum / area_denom);
    }
}

template <typename T, typename M>
bool try_launch_div_vec_pool(const Tensor& input, Tensor& output,
                             int64_t planes, int64_t isizeH, int64_t isizeW,
                             int64_t osizeH, int64_t osizeW,
                             cudaStream_t stream) {
    constexpr int64_t kSpan = static_cast<int64_t>(16 / sizeof(T));
    if (isizeH % osizeH != 0 || isizeW % osizeW != 0) return false;
    const int64_t kH = isizeH / osizeH;
    const int64_t kW = isizeW / osizeW;
    if (kW % kSpan != 0 || isizeW % kSpan != 0) return false;
    const int64_t group = kW / kSpan;
    if (group != 1 && group != 2 && group != 4 && group != 8) return false;
    const T* in_ptr = input.data_ptr<T>();
    if ((reinterpret_cast<uintptr_t>(in_ptr) & 15u) != 0u) return false;
    const int64_t total_out = planes * osizeH * osizeW;
    const int64_t total_threads = total_out * group;
    constexpr int64_t kThreads = 256;
    const int64_t blocks = (total_threads + kThreads - 1) / kThreads;
    if (blocks <= 0 || blocks > 2147483647LL) return false;
    const uint4* in_vec = reinterpret_cast<const uint4*>(in_ptr);
    T* out_ptr = output.data_ptr<T>();
    const int64_t w_in_vec = isizeW / kSpan;
    const M area_denom = static_cast<M>(kH * kW);
    switch (group) {
        case 1:
            adaptive_avg_pool2d_div_vec_kernel<T, M, 1>
                <<<static_cast<unsigned>(blocks), static_cast<unsigned>(kThreads), 0, stream>>>(
                    in_vec, out_ptr, total_out, osizeH, osizeW, isizeH, w_in_vec, kH, area_denom);
            break;
        case 2:
            adaptive_avg_pool2d_div_vec_kernel<T, M, 2>
                <<<static_cast<unsigned>(blocks), static_cast<unsigned>(kThreads), 0, stream>>>(
                    in_vec, out_ptr, total_out, osizeH, osizeW, isizeH, w_in_vec, kH, area_denom);
            break;
        case 4:
            adaptive_avg_pool2d_div_vec_kernel<T, M, 4>
                <<<static_cast<unsigned>(blocks), static_cast<unsigned>(kThreads), 0, stream>>>(
                    in_vec, out_ptr, total_out, osizeH, osizeW, isizeH, w_in_vec, kH, area_denom);
            break;
        case 8:
            adaptive_avg_pool2d_div_vec_kernel<T, M, 8>
                <<<static_cast<unsigned>(blocks), static_cast<unsigned>(kThreads), 0, stream>>>(
                    in_vec, out_ptr, total_out, osizeH, osizeW, isizeH, w_in_vec, kH, area_denom);
            break;
        default:
            return false;
    }
    return true;
}

// Specialized 1D-row pooling kernel (isizeH == 1 && osizeH == 1, e.g.
// adaptive_avg_pool1d): packs 256 threads along (plane, ow) with zero idle
// rows and 32-bit index math.
template <typename T, typename M>
__global__ void adaptive_avg_pool_row_fwd_kernel(
    const T* __restrict__ input,
    T* __restrict__ output,
    int32_t planes,
    int32_t isizeW,
    int32_t osizeW) {
    const int32_t total = planes * osizeW;
    const int32_t stride = static_cast<int32_t>(blockDim.x) * gridDim.x;
    for (int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int32_t plane = idx / osizeW;
        const int32_t ow = idx - plane * osizeW;
        const int32_t w_start = static_cast<int32_t>(
            (static_cast<int64_t>(ow) * isizeW) / osizeW);
        const int32_t w_end = static_cast<int32_t>(
            (static_cast<int64_t>(ow + 1) * isizeW + osizeW - 1) / osizeW);
        const T* row = input + static_cast<int64_t>(plane) * isizeW;
        M sum = M(0);
        for (int32_t iw = w_start; iw < w_end; ++iw) {
            sum += static_cast<M>(row[iw]);
        }
        output[idx] = static_cast<T>(sum / static_cast<M>(w_end - w_start));
    }
}

template <typename T, typename M>
__global__ void adaptive_avg_pool2d_div_bwd_kernel(
    const T* __restrict__ grad_output,
    T* __restrict__ grad_input,
    int32_t total_in,
    int32_t H_in,
    int32_t W_in,
    int32_t H_out,
    int32_t W_out,
    int32_t kH,
    int32_t kW,
    M inv_area) {
    const int32_t stride = static_cast<int32_t>(blockDim.x) * gridDim.x;
    const int32_t in_plane = H_in * W_in;
    const int32_t out_plane = H_out * W_out;
    for (int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_in; idx += stride) {
        const int32_t plane = idx / in_plane;
        const int32_t rem = idx - plane * in_plane;
        const int32_t ih = rem / W_in;
        const int32_t iw = rem - ih * W_in;
        const int32_t oh = ih / kH;
        const int32_t ow = iw / kW;
        const int64_t out_idx =
            static_cast<int64_t>(plane) * out_plane + oh * W_out + ow;
        grad_input[idx] =
            static_cast<T>(static_cast<M>(grad_output[out_idx]) * inv_area);
    }
}

template <typename T, typename M>
__global__ void adaptive_avg_pool2d_backward_kernel(
    const T* __restrict__ grad_output,
    T* __restrict__ grad_input,
    int64_t N,
    int64_t C,
    int64_t H_in,
    int64_t W_in,
    int64_t H_out,
    int64_t W_out) {
    int64_t input_index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t input_elements = N * C * H_in * W_in;
    if (input_index >= input_elements) return;

    const int64_t iw = input_index % W_in;
    const int64_t ih = (input_index / W_in) % H_in;
    const int64_t plane = input_index / (W_in * H_in);

    // Exact inverse of [floor(o * in / out), ceil((o + 1) * in / out)).
    int64_t oh_start = (ih * H_out) / H_in;
    int64_t oh_end = ((ih + 1) * H_out + H_in - 1) / H_in;
    if (oh_start < 0) oh_start = 0;
    if (oh_end > H_out) oh_end = H_out;
    int64_t ow_start = (iw * W_out) / W_in;
    int64_t ow_end = ((iw + 1) * W_out + W_in - 1) / W_in;
    if (ow_start < 0) ow_start = 0;
    if (ow_end > W_out) ow_end = W_out;

    const T* go_plane = grad_output + plane * H_out * W_out;
    M value = M(0);
    for (int64_t h = oh_start; h < oh_end; ++h) {
        const int64_t h_start = (h * H_in) / H_out;
        const int64_t h_end = ((h + 1) * H_in + H_out - 1) / H_out;
        const int64_t kh = h_end - h_start;
        for (int64_t w = ow_start; w < ow_end; ++w) {
            const int64_t w_start = (w * W_in) / W_out;
            const int64_t w_end = ((w + 1) * W_in + W_out - 1) / W_out;
            const M area = static_cast<M>(kh * (w_end - w_start));
            value += static_cast<M>(go_plane[h * W_out + w]) / area;
        }
    }
    grad_input[input_index] = static_cast<T>(value);
}

// Split every plane across enough blocks to keep the machine fed.  A small
// plane stays one block, which keeps the common global-pool shape at a single
// launch; a long plane is cut into fixed-size stretches and folded afterwards.
template <typename T, typename M>
void launch_plane_pool(const Tensor& input, Tensor& output, int64_t planes,
                       int64_t count, cudaStream_t stream) {
    constexpr int64_t kSpan = static_cast<int64_t>(16 / sizeof(T));
    // A plane shorter than this already gives every block enough work that a
    // second launch to fold partials would cost more than it recovers, so it
    // stays one block.  A longer plane is cut into equal stretches so that a
    // few large planes cannot leave the machine with almost nothing to run.
    constexpr int64_t kSplitFrom = 32768;
    constexpr int64_t kPerBlock = 8192;
    constexpr int64_t kMaxBlocks = 8192;
    int64_t chunk = count >= kSplitFrom ? kPerBlock : count;
    chunk = ((chunk + kSpan - 1) / kSpan) * kSpan;
    int64_t slices = (count + chunk - 1) / chunk;
    if (planes * slices > kMaxBlocks) {
        slices = kMaxBlocks / planes;
        if (slices < 1) slices = 1;
        chunk = ((count + slices - 1) / slices + kSpan - 1) / kSpan * kSpan;
        slices = (count + chunk - 1) / chunk;
    }
    const unsigned blocks = static_cast<unsigned>(planes * slices);
    // A plane that does not fill a block gets a narrower one, so a long grid of
    // tiny planes does not pay for warps with nothing to read.
    const unsigned threads =
        slices > 1 || count >= 256
            ? 256u
            : static_cast<unsigned>(((count + 31) / 32) * 32);
    if (slices == 1) {
        adaptive_avg_pool2d_slice_kernel<T, M><<<blocks, threads, 0, stream>>>(
            input.data_ptr<T>(), output.data_ptr<T>(), nullptr, count, chunk,
            slices);
        return;
    }
    Tensor partials = Tensor::empty(
        {planes * slices},
        std::is_same<M, double>::value ? DType::Float64 : DType::Float32,
        output.device());
    adaptive_avg_pool2d_slice_kernel<T, M><<<blocks, threads, 0, stream>>>(
        input.data_ptr<T>(), nullptr, partials.data_ptr<M>(), count, chunk,
        slices);
    adaptive_avg_pool2d_fold_kernel<T, M>
        <<<static_cast<unsigned>(planes), 256, 0, stream>>>(
            partials.data_ptr<M>(), output.data_ptr<T>(), slices, count);
}

Tensor adaptive_avg_pool2d_cuda(const Tensor& input,
                                 const std::vector<int64_t>& output_size) {
    if (isQuantizedType(input.dtype())) return quant::pool_cuda(input, output_size, {}, {}, {}, false, false, {}, 1);

    if (input.dim() == 3) {
        return adaptive_avg_pool2d_cuda(input.unsqueeze(0), output_size).squeeze(0);
    }
    if (input.dim() != 4) {
        TP_THROW(RuntimeError, "adaptive_avg_pool2d: Expected 4D input");
    }
    if (!is_adaptive_pool_cuda_dtype(input.dtype())) {
        TP_THROW(NotImplementedError,
                 "adaptive_avg_pool2d CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    auto [H_out, W_out] = get_pair(output_size);
    if (H_out <= 0 || W_out <= 0) {
        TP_THROW(RuntimeError, "adaptive_avg_pool2d: Invalid output size");
    }

    Tensor input_contig = input.is_contiguous() ? input : input.contiguous();
    Tensor output = Tensor::empty(
        {input.size(0), input.size(1), H_out, W_out}, input.dtype(), input.device());
    int64_t elements = output.numel();
    if (elements == 0) return output;
    const cudaStream_t stream = getCurrentCUDAStream().stream();
    if (H_out == 1 && W_out == 1) {
        // One output per plane, so the whole plane is the window and the
        // reduction has to carry the parallelism.
        const int64_t planes = input.size(0) * input.size(1);
        const int64_t isizeH = input.size(2);
        const int64_t isizeW = input.size(3);
        switch (input.dtype()) {
            case DType::Float32:
                launch_plane_pool<float, float>(input_contig, output, planes,
                                                isizeH * isizeW, stream);
                break;
            case DType::Float64:
                launch_plane_pool<double, double>(input_contig, output, planes,
                                                  isizeH * isizeW, stream);
                break;
            case DType::Float16:
                launch_plane_pool<tensorplay::Half, float>(
                    input_contig, output, planes, isizeH * isizeW, stream);
                break;
            case DType::BFloat16:
                launch_plane_pool<tensorplay::BFloat16, float>(
                    input_contig, output, planes, isizeH * isizeW, stream);
                break;
            default:
                TP_THROW(NotImplementedError,
                         "adaptive_avg_pool2d CUDA supports Float32/Float64/Float16/BFloat16 only");
        }
        cudaError_t plane_error = cudaGetLastError();
        if (plane_error != cudaSuccess) {
            TP_THROW(RuntimeError,
                     std::string("adaptive_avg_pool2d CUDA: ") +
                         cudaGetErrorString(plane_error));
        }
        return output;
    }
    const int64_t planes = input.size(0) * input.size(1);
    const int64_t isizeH = input.size(2);
    const int64_t isizeW = input.size(3);
    bool launched = false;
    switch (input.dtype()) {
        case DType::Float32:
            launched = try_launch_div_vec_pool<float, float>(
                input_contig, output, planes, isizeH, isizeW, H_out, W_out, stream);
            break;
        case DType::Float64:
            launched = try_launch_div_vec_pool<double, double>(
                input_contig, output, planes, isizeH, isizeW, H_out, W_out, stream);
            break;
        case DType::Float16:
            launched = try_launch_div_vec_pool<tensorplay::Half, float>(
                input_contig, output, planes, isizeH, isizeW, H_out, W_out, stream);
            break;
        case DType::BFloat16:
            launched = try_launch_div_vec_pool<tensorplay::BFloat16, float>(
                input_contig, output, planes, isizeH, isizeW, H_out, W_out, stream);
            break;
        default:
            break;
    }
    if (launched) {
        cudaError_t div_err = cudaGetLastError();
        if (div_err != cudaSuccess) {
            TP_THROW(RuntimeError,
                     std::string("adaptive_avg_pool2d CUDA: ") + cudaGetErrorString(div_err));
        }
        return output;
    }
    const bool row1d_w = (isizeH == 1 && H_out == 1);
    const bool row1d_h = (isizeW == 1 && W_out == 1);
    if ((row1d_w || row1d_h) &&
        planes * (row1d_w ? W_out : H_out) <= INT32_MAX &&
        (row1d_w ? isizeW : isizeH) <= INT32_MAX) {
        const int64_t in_len = row1d_w ? isizeW : isizeH;
        const int64_t out_len = row1d_w ? W_out : H_out;
        const int64_t total_row = planes * out_len;
        const int threads_row = 256;
        const unsigned blocks_row = static_cast<unsigned>(
            (total_row + threads_row - 1) / threads_row);
        switch (input.dtype()) {
            case DType::Float32:
                adaptive_avg_pool_row_fwd_kernel<float, float>
                    <<<blocks_row, threads_row, 0, stream>>>(
                        input_contig.data_ptr<float>(), output.data_ptr<float>(),
                        static_cast<int32_t>(planes), static_cast<int32_t>(in_len),
                        static_cast<int32_t>(out_len));
                break;
            case DType::Float64:
                adaptive_avg_pool_row_fwd_kernel<double, double>
                    <<<blocks_row, threads_row, 0, stream>>>(
                        input_contig.data_ptr<double>(), output.data_ptr<double>(),
                        static_cast<int32_t>(planes), static_cast<int32_t>(in_len),
                        static_cast<int32_t>(out_len));
                break;
            case DType::Float16:
                adaptive_avg_pool_row_fwd_kernel<tensorplay::Half, float>
                    <<<blocks_row, threads_row, 0, stream>>>(
                        input_contig.data_ptr<tensorplay::Half>(),
                        output.data_ptr<tensorplay::Half>(),
                        static_cast<int32_t>(planes), static_cast<int32_t>(in_len),
                        static_cast<int32_t>(out_len));
                break;
            case DType::BFloat16:
                adaptive_avg_pool_row_fwd_kernel<tensorplay::BFloat16, float>
                    <<<blocks_row, threads_row, 0, stream>>>(
                        input_contig.data_ptr<tensorplay::BFloat16>(),
                        output.data_ptr<tensorplay::BFloat16>(),
                        static_cast<int32_t>(planes), static_cast<int32_t>(in_len),
                        static_cast<int32_t>(out_len));
                break;
            default:
                TP_THROW(NotImplementedError,
                         "adaptive_avg_pool2d CUDA supports Float32/Float64/Float16/BFloat16 only");
        }
        cudaError_t row_err = cudaGetLastError();
        if (row_err != cudaSuccess) {
            TP_THROW(RuntimeError,
                     std::string("adaptive_avg_pool2d CUDA: ") + cudaGetErrorString(row_err));
        }
        return output;
    }
    dim3 threads(32, 8);
    int64_t h_blocks = (H_out + static_cast<int64_t>(threads.y) - 1) / threads.y;
    dim3 blocks(static_cast<unsigned>(planes * h_blocks));
    switch (input.dtype()) {
        case DType::Float32:
            adaptive_avg_pool2d_forward_kernel<float, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    input_contig.data_ptr<float>(), output.data_ptr<float>(),
                    input.size(2), input.size(3), H_out, W_out, h_blocks);
            break;
        case DType::Float64:
            adaptive_avg_pool2d_forward_kernel<double, double>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    input_contig.data_ptr<double>(), output.data_ptr<double>(),
                    input.size(2), input.size(3), H_out, W_out, h_blocks);
            break;
        case DType::Float16:
            adaptive_avg_pool2d_forward_kernel<tensorplay::Half, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    input_contig.data_ptr<tensorplay::Half>(),
                    output.data_ptr<tensorplay::Half>(), input.size(2),
                    input.size(3), H_out, W_out, h_blocks);
            break;
        case DType::BFloat16:
            adaptive_avg_pool2d_forward_kernel<tensorplay::BFloat16, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    input_contig.data_ptr<tensorplay::BFloat16>(),
                    output.data_ptr<tensorplay::BFloat16>(), input.size(2),
                    input.size(3), H_out, W_out, h_blocks);
            break;
        default:
            TP_THROW(NotImplementedError,
                     "adaptive_avg_pool2d CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError,
                 std::string("adaptive_avg_pool2d CUDA: ") + cudaGetErrorString(error));
    }
    return output;
}

Tensor adaptive_avg_pool2d_backward_cuda(const Tensor& grad_output,
                                          const Tensor& input) {
    if (input.dim() == 3 && grad_output.dim() == 3) {
        return adaptive_avg_pool2d_backward_cuda(
                   grad_output.unsqueeze(0), input.unsqueeze(0)).squeeze(0);
    }
    if (input.dim() != 4 || grad_output.dim() != 4) {
        TP_THROW(RuntimeError,
                 "adaptive_avg_pool2d_backward: Expected 4D input and grad_output");
    }
    if (!is_adaptive_pool_cuda_dtype(input.dtype()) ||
        input.dtype() != grad_output.dtype()) {
        TP_THROW(NotImplementedError,
                 "adaptive_avg_pool2d_backward CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    Tensor input_contig = input.is_contiguous() ? input : input.contiguous();
    Tensor grad_output_contig = grad_output.is_contiguous()
        ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::empty_like(
        input_contig, DType::Undefined, input_contig.device());
    int64_t elements = grad_input.numel();
    if (elements == 0) return grad_input;
    int threads = 256;
    int blocks = static_cast<int>((elements + threads - 1) / threads);
    const int64_t H_in = input.size(2), W_in = input.size(3);
    const int64_t H_out = grad_output.size(2), W_out = grad_output.size(3);
    const bool exact_div =
        H_out > 0 && W_out > 0 && (H_in % H_out == 0) && (W_in % W_out == 0) &&
        elements <= INT32_MAX;
    const auto stream = getCurrentCUDAStream().stream();
    if (exact_div) {
        const int32_t kH = static_cast<int32_t>(H_in / H_out);
        const int32_t kW = static_cast<int32_t>(W_in / W_out);
        const double inv_area_d = 1.0 / (static_cast<double>(kH) * static_cast<double>(kW));
        const float inv_area_f = static_cast<float>(inv_area_d);
        switch (input.dtype()) {
            case DType::Float32:
                adaptive_avg_pool2d_div_bwd_kernel<float, float>
                    <<<blocks, threads, 0, stream>>>(
                        grad_output_contig.data_ptr<float>(),
                        grad_input.data_ptr<float>(),
                        static_cast<int32_t>(elements),
                        static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                        static_cast<int32_t>(H_out), static_cast<int32_t>(W_out),
                        kH, kW, inv_area_f);
                break;
            case DType::Float64:
                adaptive_avg_pool2d_div_bwd_kernel<double, double>
                    <<<blocks, threads, 0, stream>>>(
                        grad_output_contig.data_ptr<double>(),
                        grad_input.data_ptr<double>(),
                        static_cast<int32_t>(elements),
                        static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                        static_cast<int32_t>(H_out), static_cast<int32_t>(W_out),
                        kH, kW, inv_area_d);
                break;
            case DType::Float16:
                adaptive_avg_pool2d_div_bwd_kernel<tensorplay::Half, float>
                    <<<blocks, threads, 0, stream>>>(
                        grad_output_contig.data_ptr<tensorplay::Half>(),
                        grad_input.data_ptr<tensorplay::Half>(),
                        static_cast<int32_t>(elements),
                        static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                        static_cast<int32_t>(H_out), static_cast<int32_t>(W_out),
                        kH, kW, inv_area_f);
                break;
            case DType::BFloat16:
                adaptive_avg_pool2d_div_bwd_kernel<tensorplay::BFloat16, float>
                    <<<blocks, threads, 0, stream>>>(
                        grad_output_contig.data_ptr<tensorplay::BFloat16>(),
                        grad_input.data_ptr<tensorplay::BFloat16>(),
                        static_cast<int32_t>(elements),
                        static_cast<int32_t>(H_in), static_cast<int32_t>(W_in),
                        static_cast<int32_t>(H_out), static_cast<int32_t>(W_out),
                        kH, kW, inv_area_f);
                break;
            default:
                TP_THROW(NotImplementedError,
                         "adaptive_avg_pool2d_backward CUDA supports Float32/Float64/Float16/BFloat16 only");
        }
        cudaError_t div_bwd_err = cudaGetLastError();
        if (div_bwd_err != cudaSuccess) {
            TP_THROW(RuntimeError,
                     std::string("adaptive_avg_pool2d_backward CUDA: ") +
                         cudaGetErrorString(div_bwd_err));
        }
        return grad_input;
    }
    switch (input.dtype()) {
        case DType::Float32:
            adaptive_avg_pool2d_backward_kernel<float, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    grad_output_contig.data_ptr<float>(), grad_input.data_ptr<float>(),
                    input.size(0), input.size(1), input.size(2), input.size(3),
                    grad_output.size(2), grad_output.size(3));
            break;
        case DType::Float64:
            adaptive_avg_pool2d_backward_kernel<double, double>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    grad_output_contig.data_ptr<double>(), grad_input.data_ptr<double>(),
                    input.size(0), input.size(1), input.size(2), input.size(3),
                    grad_output.size(2), grad_output.size(3));
            break;
        case DType::Float16:
            adaptive_avg_pool2d_backward_kernel<tensorplay::Half, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    grad_output_contig.data_ptr<tensorplay::Half>(),
                    grad_input.data_ptr<tensorplay::Half>(), input.size(0), input.size(1),
                    input.size(2), input.size(3), grad_output.size(2), grad_output.size(3));
            break;
        case DType::BFloat16:
            adaptive_avg_pool2d_backward_kernel<tensorplay::BFloat16, float>
                <<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
                    grad_output_contig.data_ptr<tensorplay::BFloat16>(),
                    grad_input.data_ptr<tensorplay::BFloat16>(), input.size(0), input.size(1),
                    input.size(2), input.size(3), grad_output.size(2), grad_output.size(3));
            break;
        default:
            TP_THROW(NotImplementedError,
                     "adaptive_avg_pool2d_backward CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError,
                 std::string("adaptive_avg_pool2d_backward CUDA: ") +
                     cudaGetErrorString(error));
    }
    return grad_input;
}

Tensor& interop_adaptive_avg_pool2d_out_cuda(
    const Tensor& self, const std::vector<int64_t>& output_size, Tensor& out) {
    return write_pooling_out(
        "adaptive_avg_pool2d", adaptive_avg_pool2d_cuda(self, output_size), out);
}

Tensor& interop_adaptive_avg_pool2d_backward_grad_input_cuda(
    const Tensor& grad_output, const Tensor& input, Tensor& grad_input) {
    return write_pooling_out(
        "adaptive_avg_pool2d_backward",
        adaptive_avg_pool2d_backward_cuda(grad_output, input), grad_input);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, AdaptiveAveragePool2dKernels) {
    m.impl("adaptive_avg_pool2d", adaptive_avg_pool2d_cuda);
    m.impl("adaptive_avg_pool2d_backward", adaptive_avg_pool2d_backward_cuda);
    m.impl("adaptive_avg_pool2d.out", interop_adaptive_avg_pool2d_out_cuda);
    m.impl("adaptive_avg_pool2d_backward.grad_input",
           interop_adaptive_avg_pool2d_backward_grad_input_cuda);
}

}
}
