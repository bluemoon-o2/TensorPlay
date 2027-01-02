// count_nonzero operator - CUDA kernels.
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"
#include "Atomic.cuh"
#include "Macros.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tensorplay {
namespace cuda {

#define CUDA_CHECK(condition) \
  do { \
    cudaError_t error = condition; \
    if (error != cudaSuccess) { \
      TP_THROW(RuntimeError, std::string("CUDA Error: ") + cudaGetErrorString(error)); \
    } \
  } while (0)

extern Tensor sum_dim_kernel(const Tensor& self,
                             const std::vector<int64_t>& dim,
                             bool keepdim, DType dtype);

namespace {

template <typename scalar_t>
__device__ __forceinline__ int64_t nonzero_of(scalar_t value) {
    return value != scalar_t(0) ? 1 : 0;
}

template <typename scalar_t, int vec_size>
__global__ void count_nonzero_vec_kernel(const scalar_t* __restrict__ input,
                                         int64_t n, int64_t* __restrict__ out) {
    using vec_t = memory::aligned_vector<scalar_t, vec_size>;
    const vec_t* __restrict__ vectors = reinterpret_cast<const vec_t*>(input);
    const int64_t nvec = n / vec_size;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t count = 0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < nvec; i += stride) {
        const vec_t value = vectors[i];
#pragma unroll
        for (int k = 0; k < vec_size; ++k) {
            count += nonzero_of(value.val[k]);
        }
    }
    if (blockIdx.x == 0) {
        const int64_t tail_start = nvec * vec_size;
        for (int64_t t = threadIdx.x; t < n - tail_start; t += blockDim.x) {
            count += nonzero_of(input[tail_start + t]);
        }
    }

    constexpr int kLaneCount = TP_WARP_SIZE;
    const int lane = threadIdx.x % kLaneCount;
    const int warp = threadIdx.x / kLaneCount;
    for (int offset = kLaneCount / 2; offset > 0; offset >>= 1) {
        count += __shfl_down_sync(TP_WARP_MASK, count, offset);
    }
    __shared__ int64_t warp_counts[kLaneCount];
    if (lane == 0) warp_counts[warp] = count;
    __syncthreads();
    if (warp == 0) {
        const int warp_count = (blockDim.x + kLaneCount - 1) / kLaneCount;
        count = lane < warp_count ? warp_counts[lane] : 0;
        for (int offset = kLaneCount / 2; offset > 0; offset >>= 1) {
            count += __shfl_down_sync(TP_WARP_MASK, count, offset);
        }
        if (lane == 0) tp_atomic_add64(
                                 reinterpret_cast<unsigned long long*>(out),
                                 static_cast<unsigned long long>(count));
    }
}

template <typename scalar_t, int kVec>
void launch_count_nonzero_full(const scalar_t* input, int64_t n, int64_t* out,
                               cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int64_t nvec = n / kVec;
    const int64_t needed = (nvec + static_cast<int64_t>(kThreads) - 1) /
                           static_cast<int64_t>(kThreads);
    const int blocks = static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>(needed, 2048)));
    count_nonzero_vec_kernel<scalar_t, kVec><<<blocks, kThreads, 0, stream>>>(
        input, n, out);
}

Tensor count_nonzero_full_cuda(const Tensor& self) {
    const Tensor input = self.is_contiguous() ? self : self.contiguous();
    const int64_t n = input.numel();
    Tensor result = Tensor::empty({}, DType::Int64, self.device());
    const auto stream = getCurrentCUDAStream().stream();
    int64_t* out = static_cast<int64_t*>(result.data_ptr());
    CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(int64_t), stream));
    const uintptr_t address = reinterpret_cast<uintptr_t>(input.data_ptr());
    if ((address & 15) == 0) {
#define COUNT_NONZERO_CASE(ctype, name)                                     \
    case DType::name:                                                       \
        launch_count_nonzero_full<ctype,                                    \
                                  16 / static_cast<int>(sizeof(ctype))>(    \
            static_cast<const ctype*>(input.data_ptr()), n, out, stream);   \
        break;
        switch (input.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(COUNT_NONZERO_CASE)
            default:
                TP_THROW(NotImplementedError,
                         "CUDA count_nonzero: unsupported dtype");
        }
#undef COUNT_NONZERO_CASE
    } else {
#define COUNT_NONZERO_CASE(ctype, name)                                     \
    case DType::name:                                                       \
        launch_count_nonzero_full<ctype, 1>(                                \
            static_cast<const ctype*>(input.data_ptr()), n, out, stream);   \
        break;
        switch (input.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(COUNT_NONZERO_CASE)
            default:
                TP_THROW(NotImplementedError,
                         "CUDA count_nonzero: unsupported dtype");
        }
#undef COUNT_NONZERO_CASE
    }
    CUDA_CHECK(cudaGetLastError());
    return result;
}

// One warp per contiguous row: counts non-zero values directly from the input
// without allocating a temporary boolean tensor or launching a second pass.
template <typename scalar_t, int vec_size, int RowsPerBlock>
__global__ void __launch_bounds__(TP_WARP_SIZE * RowsPerBlock)
count_nonzero_rows_vec_kernel(const scalar_t* __restrict__ input,
                              int64_t rows, int64_t slice,
                              int64_t* __restrict__ out) {
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * RowsPerBlock + threadIdx.y;
    if (row >= rows) return;
    const scalar_t* row_ptr = input + row * slice;
    int64_t count = 0;
    if constexpr (vec_size > 1) {
        using vec_t = memory::aligned_vector<scalar_t, vec_size>;
        const vec_t* vecs = reinterpret_cast<const vec_t*>(row_ptr);
        const int64_t nvec = slice / vec_size;
        for (int64_t i = threadIdx.x; i < nvec; i += TP_WARP_SIZE) {
            const vec_t value = vecs[i];
            #pragma unroll
            for (int k = 0; k < vec_size; ++k) {
                count += nonzero_of(value.val[k]);
            }
        }
    } else {
        for (int64_t i = threadIdx.x; i < slice; i += TP_WARP_SIZE) {
            count += nonzero_of(row_ptr[i]);
        }
    }
    #pragma unroll
    for (int offset = TP_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        count += __shfl_down_sync(TP_WARP_MASK, count, offset);
    }
    if (threadIdx.x == 0) out[row] = count;
}

template <typename scalar_t, int kVec>
void launch_count_nonzero_rows(const scalar_t* input, int64_t rows,
                               int64_t slice, int64_t* out,
                               cudaStream_t stream) {
    constexpr int kRowsPerBlock = 4;
    const dim3 block(TP_WARP_SIZE, kRowsPerBlock);
    const dim3 grid(static_cast<unsigned>(
        (rows + kRowsPerBlock - 1) / kRowsPerBlock));
    count_nonzero_rows_vec_kernel<scalar_t, kVec, kRowsPerBlock>
        <<<grid, block, 0, stream>>>(input, rows, slice, out);
}

bool try_count_nonzero_trailing_cuda(const Tensor& self,
                                     const std::vector<int64_t>& dim,
                                     Tensor& out) {
    const int64_t nd = self.dim();
    if (nd <= 0 || nd > 64 || dim.empty() || self.numel() <= 0 ||
        !self.is_contiguous() || isComplexType(self.dtype())) {
        return false;
    }
    bool mask[64] = {};
    for (int64_t d : dim) {
        int64_t w = d < 0 ? d + nd : d;
        if (w < 0 || w >= nd || mask[w]) return false;
        mask[w] = true;
    }
    int64_t first_reduced = nd;
    for (int64_t d = 0; d < nd; ++d) {
        if (mask[d]) {
            if (first_reduced == nd) first_reduced = d;
        } else if (first_reduced != nd) {
            return false;
        }
    }
    if (first_reduced == nd) return false;
    if (first_reduced == 0) {
        out = count_nonzero_full_cuda(self);
        return true;
    }
    std::vector<int64_t> out_shape;
    int64_t rows = 1;
    int64_t slice = 1;
    for (int64_t d = 0; d < first_reduced; ++d) {
        out_shape.push_back(self.size(d));
        rows *= self.size(d);
    }
    for (int64_t d = first_reduced; d < nd; ++d) {
        slice *= self.size(d);
    }
    if (rows <= 0 || slice < 32 ||
        (rows + 3) / 4 > static_cast<int64_t>(2147483647LL)) {
        return false;
    }
    out = Tensor::empty(out_shape, DType::Int64, self.device());
    const auto stream = getCurrentCUDAStream().stream();
    const uintptr_t address = reinterpret_cast<uintptr_t>(self.data_ptr());
    int64_t* out_ptr = static_cast<int64_t*>(out.data_ptr());
    const bool aligned = (address & 15u) == 0u;
#define COUNT_NONZERO_ROWS_CASE(ctype, name)                                   \
    case DType::name: {                                                        \
        constexpr int kVec = 16 / static_cast<int>(sizeof(ctype));             \
        if (aligned && (slice % kVec) == 0) {                                  \
            launch_count_nonzero_rows<ctype, kVec>(                            \
                static_cast<const ctype*>(self.data_ptr()), rows, slice,       \
                out_ptr, stream);                                              \
        } else {                                                               \
            launch_count_nonzero_rows<ctype, 1>(                               \
                static_cast<const ctype*>(self.data_ptr()), rows, slice,       \
                out_ptr, stream);                                              \
        }                                                                      \
        break;                                                                 \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(COUNT_NONZERO_ROWS_CASE)
        default:
            return false;
    }
#undef COUNT_NONZERO_ROWS_CASE
    CUDA_CHECK(cudaGetLastError());
    return true;
}

Tensor count_nonzero_cuda2(const Tensor& self, const std::vector<int64_t>& dim) {
    if (dim.empty() && self.dim() > 0 && self.numel() > 0 &&
        !isComplexType(self.dtype())) {
        return count_nonzero_full_cuda(self);
    }
    Tensor fast_out;
    if (try_count_nonzero_trailing_cuda(self, dim, fast_out)) {
        return fast_out;
    }
    Tensor reduce = self.dtype() == DType::Bool
        ? self
        : self.ne(Scalar(0));
    if (self.dim() == 0 && dim.empty()) return reduce.to(DType::Int64);
    return sum_dim_kernel(reduce, dim, false, DType::Int64);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, CountNonzeroKernels) {
    m.impl("count_nonzero", count_nonzero_cuda2);
    m.impl("count_nonzero.dim_IntList", count_nonzero_cuda2);
}

} // namespace cuda
} // namespace tensorplay
