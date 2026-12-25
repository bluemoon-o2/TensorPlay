// nms / box_iou CUDA kernels.
//
// nms: a pairwise IoU bitmask is computed on the GPU (bit j of row i set when
// box j must be suppressed by box i); the greedy suppression walk then runs
// over the bitmask. Scores are ranked by a stable descending sort.
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "Atomic.cuh"
#include "BFloat16.h"
#include "Half.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>

namespace tensorplay {
namespace cuda {
namespace {

constexpr int kThreads = 256;

inline int64_t ceil_div_blocks(int64_t n, int64_t threads) {
    int64_t blocks = (n + threads - 1) / threads;
    return blocks > 65535 ? 65535 : blocks;
}

template <typename storage_t, typename acc_t>
__device__ inline acc_t iou_single_cuda(const storage_t* a, const storage_t* b) {
    const acc_t ax1 = static_cast<acc_t>(a[0]);
    const acc_t ay1 = static_cast<acc_t>(a[1]);
    const acc_t ax2 = static_cast<acc_t>(a[2]);
    const acc_t ay2 = static_cast<acc_t>(a[3]);
    const acc_t bx1 = static_cast<acc_t>(b[0]);
    const acc_t by1 = static_cast<acc_t>(b[1]);
    const acc_t bx2 = static_cast<acc_t>(b[2]);
    const acc_t by2 = static_cast<acc_t>(b[3]);
    const acc_t ix1 = max(ax1, bx1);
    const acc_t iy1 = max(ay1, by1);
    const acc_t ix2 = min(ax2, bx2);
    const acc_t iy2 = min(ay2, by2);
    const acc_t iw = max(ix2 - ix1, acc_t(0));
    const acc_t ih = max(iy2 - iy1, acc_t(0));
    const acc_t inter = iw * ih;
    const acc_t area_a = (ax2 - ax1) * (ay2 - ay1);
    const acc_t area_b = (bx2 - bx1) * (by2 - by1);
    const acc_t uni = area_a + area_b - inter;
    return uni > acc_t(0) ? inter / uni : acc_t(0);
}

template <typename storage_t, typename acc_t>
__global__ void nms_suppression_mask_kernel(
        const int64_t n,
        const storage_t* __restrict__ sorted_boxes,
        const acc_t iou_threshold,
        uint64_t* __restrict__ mask,
        const int64_t words_per_row) {
    const int64_t total = n * words_per_row;
    for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += blockDim.x * gridDim.x) {
        const int64_t i = index / words_per_row;
        const int64_t word = index % words_per_row;
        uint64_t bits = 0;
        const storage_t* bi = sorted_boxes + i * 4;
        const int64_t j_begin = word * 64;
        const int64_t j_end = min(j_begin + 64, n);
        // The walk only reads entries past the current row, so the words that
        // lie entirely before it are left clear.
        if (j_end <= i + 1) {
            mask[index] = 0;
            continue;
        }
        for (int64_t j = max(j_begin, i + 1); j < j_end; ++j) {
            if (iou_single_cuda<storage_t, acc_t>(bi, sorted_boxes + j * 4) > iou_threshold) {
                bits |= (uint64_t(1) << (j - j_begin));
            }
        }
        mask[index] = bits;
    }
}

// Gather whole rows of a packed (rows, 4) box table through an index list.
template <typename T>
__global__ void gather_rows_kernel(const T* __restrict__ src,
                                   const int64_t* __restrict__ rows,
                                   T* __restrict__ dst, int64_t n) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n * 4) return;
    dst[index] = src[rows[index / 4] * 4 + index % 4];
}

template <typename storage_t, typename acc_t>
__global__ void box_iou_kernel(
        const int64_t n1, const int64_t n2,
        const storage_t* __restrict__ boxes1,
        const storage_t* __restrict__ boxes2,
        storage_t* __restrict__ out) {
    const int64_t total = n1 * n2;
    for (int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += blockDim.x * gridDim.x) {
        const int64_t i = index / n2;
        const int64_t j = index % n2;
        out[index] = static_cast<storage_t>(
            iou_single_cuda<storage_t, acc_t>(boxes1 + i * 4, boxes2 + j * 4));
    }
}

} // namespace

Tensor nms_cuda(const Tensor& boxes, const Tensor& scores, double iou_threshold) {
    if (boxes.dim() != 2 || boxes.size(1) != 4) {
        TP_THROW(RuntimeError, "nms: boxes must be a 2-D tensor of shape (N, 4)");
    }
    if (scores.dim() != 1 || scores.size(0) != boxes.size(0)) {
        TP_THROW(RuntimeError, "nms: scores must be a 1-D tensor matching the number of boxes");
    }
    const Tensor bc = boxes.contiguous();
    const Tensor sc = scores.contiguous();
    const int64_t n = bc.size(0);
    if (n == 0) {
        return Tensor::empty({0}, DType::Int64, bc.device());
    }
    // Rank on the device: a stable descending sort of the scores supplies the
    // greedy walk's order, and the boxes are gathered through that order, so
    // neither operand has to round-trip through the host.
    if (bc.dtype() != sc.dtype()) {
        TP_THROW(RuntimeError, "nms: boxes and scores must have the same dtype");
    }
    if (bc.dtype() != DType::Float32 && bc.dtype() != DType::Float64 &&
        bc.dtype() != DType::Float16 && bc.dtype() != DType::BFloat16) {
        TP_THROW(TypeError, "nms: unsupported dtype");
    }
    const auto ranked = tpx::ops::sort(sc, /*stable=*/true, /*dim=*/0,
                                       /*descending=*/true);
    const Tensor order = std::get<1>(ranked);
    Tensor sorted_boxes = Tensor::empty({n, 4}, bc.dtype(), bc.device());
    const int64_t words_per_row = (n + 63) / 64;
    Tensor mask = Tensor::empty({n * words_per_row}, DType::Int64, bc.device());
    {
        auto stream_handle = getCurrentCUDAStream().stream();
        dim3 block(kThreads);
        dim3 gather_grid(ceil_div_blocks(n * 4, kThreads));
        const int64_t total = n * words_per_row;
        dim3 mask_grid(ceil_div_blocks(total, kThreads));
        auto* mask_ptr = reinterpret_cast<uint64_t*>(mask.data_ptr<int64_t>());
        switch (bc.dtype()) {
            case DType::Float32:
                gather_rows_kernel<float><<<gather_grid, block, 0, stream_handle>>>(
                    bc.data_ptr<float>(), order.data_ptr<int64_t>(),
                    sorted_boxes.data_ptr<float>(), n);
                nms_suppression_mask_kernel<float, float><<<mask_grid, block, 0, stream_handle>>>(
                    n, sorted_boxes.data_ptr<float>(), static_cast<float>(iou_threshold),
                    mask_ptr, words_per_row);
                break;
            case DType::Float64:
                gather_rows_kernel<double><<<gather_grid, block, 0, stream_handle>>>(
                    bc.data_ptr<double>(), order.data_ptr<int64_t>(),
                    sorted_boxes.data_ptr<double>(), n);
                nms_suppression_mask_kernel<double, double><<<mask_grid, block, 0, stream_handle>>>(
                    n, sorted_boxes.data_ptr<double>(), iou_threshold,
                    mask_ptr, words_per_row);
                break;
            case DType::Float16:
                gather_rows_kernel<Half><<<gather_grid, block, 0, stream_handle>>>(
                    bc.data_ptr<Half>(), order.data_ptr<int64_t>(),
                    sorted_boxes.data_ptr<Half>(), n);
                nms_suppression_mask_kernel<Half, float><<<mask_grid, block, 0, stream_handle>>>(
                    n, sorted_boxes.data_ptr<Half>(), static_cast<float>(iou_threshold),
                    mask_ptr, words_per_row);
                break;
            case DType::BFloat16:
                gather_rows_kernel<BFloat16><<<gather_grid, block, 0, stream_handle>>>(
                    bc.data_ptr<BFloat16>(), order.data_ptr<int64_t>(),
                    sorted_boxes.data_ptr<BFloat16>(), n);
                nms_suppression_mask_kernel<BFloat16, float><<<mask_grid, block, 0, stream_handle>>>(
                    n, sorted_boxes.data_ptr<BFloat16>(), static_cast<float>(iou_threshold),
                    mask_ptr, words_per_row);
                break;
            default:
                TP_THROW(TypeError, "nms: unsupported dtype");
        }
    }
    // Greedy walk over the bitmask rows on the host (cheap: n^2/64 bit tests).
    // The copies must be ordered on the calling stream: a synchronous
    // cudaMemcpy runs on the legacy default stream and would not wait for
    // the kernels above when the caller uses a non-blocking stream.
    const auto stream = getCurrentCUDAStream();
    std::vector<uint64_t> host_mask(n * words_per_row);
    checkCuda(cudaMemcpyAsync(host_mask.data(), mask.data_ptr<int64_t>(),
               sizeof(uint64_t) * host_mask.size(), cudaMemcpyDeviceToHost,
               stream.stream()), "nms mask D2H");
    std::vector<int64_t> host_order(n);
    checkCuda(cudaMemcpyAsync(host_order.data(), order.data_ptr<int64_t>(),
               sizeof(int64_t) * n, cudaMemcpyDeviceToHost, stream.stream()),
               "nms order D2H");
    stream.synchronize();
    // Greedy walk: the surviving set is one bit per box, and a row clears the
    // words it covers, so a step costs a word per sixty-four candidates
    // instead of a test per candidate.
    std::vector<uint64_t> alive(words_per_row, ~uint64_t(0));
    if (n % 64 != 0) {
        alive.back() = (uint64_t(1) << (n % 64)) - 1;
    }
    std::vector<int64_t> keep;
    keep.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
        if (((alive[i >> 6] >> (i & 63)) & 1) == 0) continue;
        keep.push_back(host_order[i]);
        const uint64_t* row = host_mask.data() + i * words_per_row;
        // Bits below i + 1 in the word that holds i describe boxes already
        // decided; the walk leaves them alone.
        const uint64_t after = ~uint64_t(0) << ((i + 1) & 63);
        const int64_t first = (i + 1) >> 6;
        for (int64_t w = first; w < words_per_row; ++w) {
            uint64_t bits = row[w] & alive[w];
            if (w == (i >> 6)) bits &= after;
            alive[w] &= ~bits;
        }
    }
    Tensor out = Tensor::empty({static_cast<int64_t>(keep.size())}, DType::Int64, bc.device());
    if (!keep.empty()) {
        checkCuda(cudaMemcpyAsync(out.data_ptr<int64_t>(), keep.data(),
                   sizeof(int64_t) * keep.size(), cudaMemcpyHostToDevice,
                   stream.stream()), "nms keep H2D");
        // keep is stack storage; the pageable source must outlive the copy.
        stream.synchronize();
    }
    return out;
}

Tensor box_iou_cuda(const Tensor& boxes1, const Tensor& boxes2) {
    if (boxes1.dim() != 2 || boxes1.size(1) != 4 ||
        boxes2.dim() != 2 || boxes2.size(1) != 4) {
        TP_THROW(RuntimeError, "box_iou: boxes must be 2-D tensors of shape (N, 4)");
    }
    if (boxes1.dtype() != boxes2.dtype()) {
        TP_THROW(RuntimeError, "box_iou: boxes1 and boxes2 must have the same dtype");
    }
    const Tensor a = boxes1.contiguous();
    const Tensor b = boxes2.contiguous();
    const int64_t n1 = a.size(0);
    const int64_t n2 = b.size(0);
    Tensor out = Tensor::empty({n1, n2}, a.dtype(), a.device());
    const int64_t total = n1 * n2;
    if (total == 0) {
        if (a.dtype() != DType::Float32 && a.dtype() != DType::Float64 &&
            a.dtype() != DType::Float16 && a.dtype() != DType::BFloat16) {
            TP_THROW(TypeError, "box_iou: unsupported dtype");
        }
        return out;
    }
    dim3 block(kThreads);
    dim3 grid_dim(ceil_div_blocks(total, kThreads));
    switch (a.dtype()) {
        case DType::Float32:
            box_iou_kernel<float, float><<<grid_dim, block, 0, getCurrentCUDAStream().stream()>>>(
                n1, n2, a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>());
            break;
        case DType::Float64:
            box_iou_kernel<double, double><<<grid_dim, block, 0, getCurrentCUDAStream().stream()>>>(
                n1, n2, a.data_ptr<double>(), b.data_ptr<double>(), out.data_ptr<double>());
            break;
        case DType::Float16:
            box_iou_kernel<Half, float><<<grid_dim, block, 0, getCurrentCUDAStream().stream()>>>(
                n1, n2, a.data_ptr<Half>(), b.data_ptr<Half>(), out.data_ptr<Half>());
            break;
        case DType::BFloat16:
            box_iou_kernel<BFloat16, float><<<grid_dim, block, 0, getCurrentCUDAStream().stream()>>>(
                n1, n2, a.data_ptr<BFloat16>(), b.data_ptr<BFloat16>(), out.data_ptr<BFloat16>());
            break;
        default: TP_THROW(TypeError, "box_iou: unsupported dtype");
    }
    return out;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, NmsKernels) {
    m.impl("nms", nms_cuda);
    m.impl("box_iou", box_iou_cuda);
}

} // namespace cuda
} // namespace tensorplay