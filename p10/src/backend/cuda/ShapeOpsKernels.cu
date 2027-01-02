#include "QuantTensorOperators.h"
// Tensor shape and layout operators - CUDA kernels.
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "Quantizer.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"
#include "InterleaveRowsCommon.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <climits>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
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

namespace {

constexpr int kThreads = 256;

inline dim3 make_grid(int64_t work) {
    return dim3(static_cast<unsigned>((work + kThreads - 1) / kThreads));
}

inline int64_t wrap_dim(int64_t dim, int64_t ndim) {
    // Dimension wrapping reports the original (unwrapped) value on error.
    const int64_t min = -ndim;
    const int64_t max = ndim - 1;
    if (dim < min || dim > max) {
        TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
                 min, ", ", max, "], but got ", dim, ")");
    }
    return dim < 0 ? dim + ndim : dim;
}

// Scalar wrapping: rank-0 accepts dims [-1, 0] (both wrap to 0).  Used by
// flip's dim-list conversion.
inline int64_t wrap_dim_scalar(int64_t dim, int64_t ndim) {
    return wrap_dim(dim, ndim == 0 ? 1 : ndim);
}

inline void outer_inner(const std::vector<int64_t>& shape, int64_t dim,
                        int64_t& outer, int64_t& inner) {
    outer = 1; inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= shape[i];
    for (int64_t i = dim + 1; i < static_cast<int64_t>(shape.size()); ++i) inner *= shape[i];
}

inline int64_t checked_pixel_factor(int64_t factor, const char* op) {
    if (factor <= 0) {
        TP_THROW(RuntimeError, op, " expects a positive factor, but got ", factor);
    }
    if (factor > std::numeric_limits<int64_t>::max() / factor) {
        TP_THROW(ValueError, op, ": factor is too large");
    }
    return factor * factor;
}

inline int64_t checked_pixel_extent(int64_t extent, int64_t factor,
                                    const char* op) {
    if (extent > std::numeric_limits<int64_t>::max() / factor) {
        TP_THROW(ValueError, op, ": output dimension is too large");
    }
    return extent * factor;
}

inline int64_t checked_diagonal_magnitude(int64_t offset, const char* op) {
    if (offset == std::numeric_limits<int64_t>::min()) {
        TP_THROW(ValueError, op, ": diagonal offset is too small");
    }
    return offset < 0 ? -offset : offset;
}

inline int64_t checked_diagonal_extent(int64_t base, int64_t offset,
                                       const char* op) {
    const int64_t magnitude = checked_diagonal_magnitude(offset, op);
    if (base > std::numeric_limits<int64_t>::max() - magnitude) {
        TP_THROW(ValueError, op, ": diagonal output dimension is too large");
    }
    return base + magnitude;
}

inline int64_t checked_shape_add(int64_t lhs, int64_t rhs, const char* op) {
    if (lhs < 0 || rhs < 0 ||
        lhs > std::numeric_limits<int64_t>::max() - rhs) {
        TP_THROW(ValueError, op, ": output size is too large");
    }
    return lhs + rhs;
}

inline int64_t checked_stride_scale(int64_t stride, int64_t factor,
                                    const char* op) {
    if ((stride > 0 && stride > std::numeric_limits<int64_t>::max() / factor) ||
        (stride < 0 && stride < std::numeric_limits<int64_t>::min() / factor)) {
        TP_THROW(ValueError, op, ": stride is too large");
    }
    return stride * factor;
}

inline std::vector<int64_t> shape_of(const Tensor& t) {
    return static_cast<std::vector<int64_t>>(t.shape());
}

Tensor empty_transform_output(const Tensor& self) {
    const auto shape = shape_of(self);
    if (!isQuantizedType(self.dtype())) {
        return Tensor::empty(shape, self.dtype(), self.device());
    }
    quantized::require_quantized(self, "roll");
    Tensor codes = Tensor::empty(shape, underlying_storage_type(self.dtype()),
                                 self.device());
    return quantized::make_qtensor(codes, quantized::quantizer_of(self),
                                   self.dtype());
}

Tensor pack_i64(const std::vector<int64_t>& v, const Device& dev) {
    Tensor t = Tensor::empty({static_cast<int64_t>(std::max<size_t>(v.size(), 1))},
                             DType::Int64, dev);
    if (!v.empty()) {
        auto stream = getCurrentCUDAStream();
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &cap_status));
        TP_CHECK(cap_status == cudaStreamCaptureStatusNone,
                 "CUDA flip with rank > 32 is not supported during CUDA graph capture");
        CUDA_CHECK(cudaMemcpyAsync(t.data_ptr<int64_t>(), v.data(),
                                   v.size() * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, stream.stream()));
        stream.synchronize();
    }
    return t;
}


template <typename T>
__global__ void index_gather_kernel(int64_t n, const T* src, const int64_t* idx, T* out) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; i < n; i += stride) out[i] = src[idx[i]];
}

template <typename T>
__global__ void diag_scatter_kernel(int64_t n, int64_t size, int64_t diagonal,
                                    const T* src, T* dst) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; i < n; i += stride) {
        int64_t r = diagonal >= 0 ? i : i - diagonal;
        int64_t c = diagonal >= 0 ? i + diagonal : i;
        dst[r * size + c] = src[i];
    }
}

template <typename T>
__global__ void row_copy_kernel(int64_t total_rows, int64_t inner,
                                const T* src, T* dst,
                                int64_t src_row_stride, int64_t dst_row_stride) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; i < total_rows * inner; i += stride) {
        int64_t r = i / inner, c = i % inner;
        dst[r * dst_row_stride + c] = src[r * src_row_stride + c];
    }
}

// Shape of a flip, carried in the launch parameters: every thread reads the
// same entries, and from parameter space that is a broadcast constant rather
// than a load per dimension per element.
// Exact log2 of a power of two, single instruction on the device.
template <typename I>
__device__ __forceinline__ int flip_log2(I value) {
    return static_cast<int>(__ffsll(static_cast<unsigned long long>(value))) - 1;
}

template <int kMaxDims>
struct FlipShape {
    int64_t sizes[kMaxDims];
    int64_t flips[kMaxDims];
};

// The thread index walks the output and the mirrored index reaches into the
// input, so the stores stay contiguous.  Reversing the destination coordinates would
// scatter the stores instead, and a partial-sector write costs far more than a
// scattered read.
// Every axis costs one integer division, and a 64-bit division is a software
// routine, so a tensor that fits in 32 bits walks its axes in 32-bit
// arithmetic.  The template rank keeps the axis table in registers and the
// traversal unrolled.  The thread index walks the output and the mirrored index
// reaches into the input, so the stores stay contiguous: reversing the destination in the other
// way round scatters the stores instead, and a partial-sector write costs far
// more than a scattered read.
template <typename T, int kMaxDims, int kRank, typename index_t>
__global__ void flip_map_kernel(index_t n, const T* src, T* dst,
                                const FlipShape<kMaxDims> shape) {
    index_t li = static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const index_t stride = static_cast<index_t>(blockDim.x) * gridDim.x;
    for (; li < n; li += stride) {
        // The element's own offset already carries every coordinate, so a
        // flipped axis only has to move it by the mirror distance
        // (size - 1 - c) - c, and unflipped axes are free.
        index_t rest = li, src_off = li, mult = 1;
        for (int d = kRank - 1; d >= 0; --d) {
            const index_t size = static_cast<index_t>(shape.sizes[d]);
            index_t c, inner;
            if (d == 0) {
                // The outermost coordinate is what is left of the offset once
                // the inner axes are peeled off, so it needs no division.
                c = rest;
                inner = 0;
            } else if ((size & (size - 1)) == 0) {
                // Power-of-two axis: a shift and a mask.
                const int shift = flip_log2(size);
                c = rest & (size - 1);
                inner = static_cast<index_t>(rest >> shift);
            } else {
                inner = rest / size;
                c = rest - inner * size;
            }
            rest = inner;
            if (shape.flips[d]) src_off += (size - 1 - 2 * c) * mult;
            mult *= size;
        }
        dst[li] = src[src_off];
    }
}

template <typename T, int kMaxDims, typename index_t>
__global__ void flip_map_kernel(index_t n, int nd, const T* src, T* dst,
                                const FlipShape<kMaxDims> shape) {
    index_t li = static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const index_t stride = static_cast<index_t>(blockDim.x) * gridDim.x;
    for (; li < n; li += stride) {
        index_t rest = li, src_off = li, mult = 1;
        for (int d = kMaxDims - 1; d >= 0; --d) {
            if (d >= nd) continue;
            const index_t size = static_cast<index_t>(shape.sizes[d]);
            index_t c, inner;
            if (d == 0) {
                c = rest;
                inner = 0;
            } else if ((size & (size - 1)) == 0) {
                const int shift = flip_log2(size);
                c = rest & (size - 1);
                inner = static_cast<index_t>(rest >> shift);
            } else {
                inner = rest / size;
                c = rest - inner * size;
            }
            rest = inner;
            if (shape.flips[d]) src_off += (size - 1 - 2 * c) * mult;
            mult *= size;
        }
        dst[li] = src[src_off];
    }
}

template <typename T, typename index_t>
__global__ void flip_tall_map_kernel(index_t n, int nd, const T* src, T* dst,
                                     const int64_t* sizes,
                                     const int64_t* flips) {
    index_t li = static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const index_t stride = static_cast<index_t>(blockDim.x) * gridDim.x;
    for (; li < n; li += stride) {
        index_t rest = li, src_off = li, mult = 1;
        for (int d = nd - 1; d >= 0; --d) {
            const index_t size = static_cast<index_t>(sizes[d]);
            index_t c, inner;
            if (d == 0) {
                c = rest;
                inner = 0;
            } else if ((size & (size - 1)) == 0) {
                const int shift = flip_log2(size);
                c = rest & (size - 1);
                inner = static_cast<index_t>(rest >> shift);
            } else {
                inner = rest / size;
                c = rest - inner * size;
            }
            rest = inner;
            if (flips[d]) src_off += (size - 1 - 2 * c) * mult;
            mult *= size;
        }
        dst[li] = src[src_off];
    }
}

template <typename T>
__global__ void broadcast_map_kernel(int64_t n, int64_t nd, const T* src, T* dst,
                                     const int64_t* out_sizes,
                                     const int64_t* in_sizes_padded,
                                     const int64_t* in_strides_padded) {
    int64_t li = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; li < n; li += stride) {
        int64_t r2 = li, src_off = 0;
        for (int64_t d2 = nd - 1; d2 >= 0; --d2) {
            int64_t c = r2 % out_sizes[d2];
            r2 /= out_sizes[d2];
            src_off += (in_sizes_padded[d2] == 1 ? 0 : c) * in_strides_padded[d2];
        }
        dst[li] = src[src_off];
    }
}

} // anonymous namespace

// ===========================================================================
// Shape ops
// ===========================================================================

namespace {

} // anonymous namespace

Tensor trace_cuda(const Tensor& self) {
    if (self.dim() != 2) {
        TP_THROW(RuntimeError, "trace: expected a matrix, but got tensor with dim ", self.dim());
    }
    return self.diagonal().sum();
}

Tensor diag_embed_cuda(const Tensor& self, int64_t offset, int64_t dim1_, int64_t dim2_) {
    int64_t nDims = self.dim() + 1;
    int64_t dim1 = wrap_dim(dim1_, nDims);
    int64_t dim2 = wrap_dim(dim2_, nDims);
    if (dim1 == dim2) TP_THROW(RuntimeError, "diagonal dimensions cannot be identical");
    int64_t new_dim_len =
        checked_diagonal_extent(self.size(-1), offset, "diag_embed");
    std::vector<int64_t> sizes = shape_of(self);
    sizes.pop_back();
    sizes.insert(sizes.begin() + std::min(dim1, dim2), new_dim_len);
    sizes.insert(sizes.begin() + std::max(dim1, dim2), new_dim_len);
    Tensor result = Tensor::zeros(sizes, self.dtype(), self.device());
    result.diagonal(offset, dim1, dim2).copy_(self);
    return result;
}

Tensor narrow_cuda(const Tensor& self, int64_t dim, int64_t start, int64_t length) {
    if (self.dim() == 0) {
        TP_THROW(RuntimeError, "narrow() cannot be applied to a 0-dim tensor.");
    }
    if (length < 0) {
        TP_THROW(RuntimeError, "narrow(): length must be non-negative.");
    }
    dim = wrap_dim(dim, self.dim());
    const int64_t cur_size = self.size(dim);
    if (start < -cur_size || start > cur_size) {
        TP_THROW(IndexError, "start out of range (expected to be in range of [",
                 -cur_size, ", ", cur_size, "], but got ", start, ")");
    }
    if (start < 0) start += cur_size;
    if (start > cur_size - length) {
        TP_THROW(RuntimeError, "start (", start, ") + length (", length,
                 ") exceeds dimension size (", cur_size, ").");
    }
    return self.slice(dim, start, start + length, 1);
}

std::vector<Tensor> split_with_sizes_cuda(const Tensor& self, const std::vector<int64_t>& split_sizes_arg,
                                          int64_t dim) {
    std::vector<int64_t> split_sizes = split_sizes_arg;
    if (self.dim() == 0) {
        TP_THROW(RuntimeError, "split expects at least a 1-dimensional tensor");
    }
    const int64_t nd = self.dim();
    if (dim < -nd || dim >= nd) {
        TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
                 -nd, ", ", nd - 1, "], but got ", dim, ")");
    }
    if (dim < 0) dim += nd;
    const int64_t dim_size = self.size(dim);
    std::vector<Tensor> outs;
    outs.reserve(split_sizes.size());
    int64_t start = 0;
    for (const int64_t len : split_sizes) {
        if (len < 0) {
            TP_THROW(RuntimeError, "split_with_sizes expects split_sizes have only non-negative "
                     "entries, but got split_sizes=[", [&] {
                         std::string s;
                         for (size_t i = 0; i < split_sizes.size(); ++i) {
                             if (i) s += ", ";
                             s += std::to_string(split_sizes[i]);
                         }
                         return s;
                     }(), "]");
        }
        if (len > dim_size - start) {
            TP_THROW(RuntimeError,
                     "split_with_sizes expects split_sizes to sum exactly to ",
                     dim_size, " (input tensor's size at dimension ", dim,
                     ")");
        }
        outs.push_back(self.slice(dim, start, start + len));
        start += len;
    }
    if (start != dim_size) {
        TP_THROW(RuntimeError, "split_with_sizes expects split_sizes to sum exactly to ",
                 dim_size, " (input tensor's size at dimension ", dim, "), but got split_sizes=[",
                 [&] {
                     std::string s;
                     for (size_t i = 0; i < split_sizes.size(); ++i) {
                         if (i) s += ", ";
                         s += std::to_string(split_sizes[i]);
                     }
                     return s;
                 }(), "]");
    }
    return outs;
}

std::vector<Tensor> tensor_split_cuda(const Tensor& self, int64_t sections, int64_t dim) {
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    if (sections <= 0) TP_THROW(RuntimeError, "tensor_split: number of sections must be larger than 0");
    int64_t size = self.size(dim);
    int64_t base = size / sections, rem = size % sections;
    std::vector<Tensor> outs;
    int64_t start = 0;
    for (int64_t i = 0; i < sections; ++i) {
        int64_t len = base + (i < rem ? 1 : 0);
        if (len > 0) outs.push_back(narrow_cuda(self, dim, start, len));
        else outs.emplace_back();
        start += len;
    }
    return outs;
}

namespace {

// Reversing the innermost dimension is a row-wise reversal: the row index
// rides on the grid, so the kernel needs no per-element division. Each thread
// walks a strided slice of its row, reversing the column index.
template <typename T>
__global__ void flip_last_dim_kernel(int64_t size, const T* __restrict__ in,
                                     T* __restrict__ out) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int64_t base = row * size;
    const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         col < size; col += step) {
        out[base + col] = in[base + size - 1 - col];
    }
}

// Flipping an axis other than the innermost leaves the trailing block whole: a
// run leaves unchanged in one pass of sixteen-byte lanes, and only the run's
// source index is mirrored.  The row index costs one division per run, not per
// element, so the launch stays bound to the memory pipes.
__global__ void flip_axis_runs_vec16_kernel(int64_t size, int64_t inner_lanes,
                                            int64_t rows,
                                            const uint4* __restrict__ in,
                                            uint4* __restrict__ out) {
    const int64_t lane_start =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane_start >= inner_lanes) return;
    const int64_t lane_step = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const int64_t outer = row / size;
        const int64_t src_row = outer * size + (size - 1 - (row - outer * size));
        const uint4* from = in + src_row * inner_lanes;
        uint4* to = out + row * inner_lanes;
        for (int64_t c = lane_start; c < inner_lanes; c += lane_step) {
            to[c] = from[c];
        }
    }
}

} // anonymous namespace

Tensor flip_cuda(const Tensor& self, const std::vector<int64_t>& dims) {
    if (isQuantizedType(self.dtype())) return quantized::with_quantizer(flip_cuda(quantized::storage_view(self), dims), self);

    // Normalize dimensions with scalar wrapping and reject duplicates.
    int64_t nd = self.dim();
    std::vector<bool> seen(nd > 0 ? nd : 1, false);
    std::vector<int64_t> h_flips(nd, 0);
    for (auto d : dims) {
        int64_t w = wrap_dim_scalar(d, nd);
        if (nd > 0) {
            if (seen[w]) {
                TP_THROW(RuntimeError, "dim ", w,
                         " appears multiple times in the list of dims");
            }
            seen[w] = true;
            h_flips[w] = 1;
        }
    }
    Tensor sc = self.contiguous();
    // The result of a flip is a contiguous tensor of the same shape; seeding it
    // with a copy of the input would add a full read and write that the kernel
    // below overwrites element for element.
    Tensor out = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                               self.dtype(), self.device());
    int64_t n = sc.numel();
    if (n == 0) return out;
    // Nothing is mirrored: the answer is the contiguous input, which the copy
    // lane moves at the bus ceiling instead of walking every axis per element.
    bool mirrored = false;
    for (int64_t f : h_flips) mirrored = mirrored || f != 0;
    if (!mirrored) {
        out.copy_(sc);
        return out;
    }
    if (dims.size() == 1 && nd > 0) {
        const int64_t dim = wrap_dim_scalar(dims[0], nd);
        const int64_t size = sc.size(dim);
        const int64_t stride = sc.stride(dim);
        // A trailing flip only reverses each row, so the row base and the
        // mirrored column come straight from the launch geometry.
        const int64_t rows = size > 0 ? n / size : 0;
        if (stride == 1 && rows > 0 && rows <= 65535) {
            constexpr int64_t kFlipWork = 4;
            const dim3 block(kThreads);
            const dim3 grid(
                static_cast<unsigned>((size + kThreads * kFlipWork - 1) /
                                      (kThreads * kFlipWork)),
                static_cast<unsigned>(rows));
            const cudaStream_t stream = getCurrentCUDAStream().stream();
#define TP_FL0(ctype, name_) \
        case DType::name_: \
            flip_last_dim_kernel<ctype><<<grid, block, 0, stream>>>( \
                size, sc.data_ptr<ctype>(), out.data_ptr<ctype>()); \
            break;
            switch (sc.dtype()) {
                TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_FL0)
                TENSORPLAY_FORALL_QINT_TYPES(TP_FL0)
                default: TP_THROW(TypeError, "flip: unsupported dtype");
            }
#undef TP_FL0
            CUDA_CHECK(cudaGetLastError());
            return out;
        }
        // A flip on an axis that keeps the trailing block whole: the run
        // lengths are the elements past that axis, and the copy moves them as
        // sixteen-byte lanes.  Elements of any width travel this way, so the
        // launch needs the byte length rather than the element type.
        const int64_t inner = sc.stride(dim);
        const int64_t inner_bytes = inner * sc.itemsize();
        const int64_t outer = inner > 0 ? n / (size * inner) : 0;
        const int64_t runs = outer * size;
        if (inner_bytes % 16 == 0 && runs > 0 && inner_bytes > 0) {
            constexpr int64_t kFlipWork = 4;
            const int64_t inner_lanes = inner_bytes / 16;
            const dim3 block(kThreads);
            const dim3 grid(
                static_cast<unsigned>(std::min<int64_t>(
                    (inner_lanes + kThreads * kFlipWork - 1) /
                        (kThreads * kFlipWork),
                    65535)),
                static_cast<unsigned>(std::min<int64_t>(runs, 65535)));
            flip_axis_runs_vec16_kernel<<<grid, block, 0,
                                          getCurrentCUDAStream().stream()>>>(
                size, inner_lanes, runs,
                static_cast<const uint4*>(sc.const_data_ptr()),
                static_cast<uint4*>(out.data_ptr()));
            CUDA_CHECK(cudaGetLastError());
            return out;
        }
#define TP_FL1(ctype, name_) \
        case DType::name_: { \
            const ctype* source = sc.data_ptr<ctype>(); \
            const bool use32 = n <= static_cast<int64_t>(INT32_MAX); \
            gpu_kernel_with_index(out, [=] GPU_LAMBDA(int64_t linear_index) -> ctype { \
                if (use32) { \
                    const int32_t li = static_cast<int32_t>(linear_index); \
                    const int32_t st = static_cast<int32_t>(stride); \
                    const int32_t sz = static_cast<int32_t>(size); \
                    const int32_t dim_index = (li / st) % sz; \
                    const int32_t source_index = \
                        li + (sz - 1 - 2 * dim_index) * st; \
                    return source[source_index]; \
                } \
                const int64_t dim_index = (linear_index / stride) % size; \
                const int64_t source_index = \
                    linear_index + (size - 1 - 2 * dim_index) * stride; \
                return source[source_index]; \
            }); \
            break; \
        }
        switch (sc.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_FL1)
            TENSORPLAY_FORALL_QINT_TYPES(TP_FL1)
            default: TP_THROW(TypeError, "flip: unsupported dtype");
        }
#undef TP_FL1
        CUDA_CHECK(cudaGetLastError());
        return out;
    }
    // Reversing every axis reverses the row-major sequence: the whole tensor is
    // one mirror row, which the row-reversal kernel serves with a single
    // mirrored column index instead of a rank walk per element.
    if (nd > 0 && static_cast<int64_t>(dims.size()) == nd) {
        constexpr int64_t kFlipWork = 4;
        const dim3 block(kThreads);
        const dim3 grid(static_cast<unsigned>((n + kThreads * kFlipWork - 1) /
                                              (kThreads * kFlipWork)));
        const cudaStream_t stream = getCurrentCUDAStream().stream();
#define TP_FL3(ctype, name_) \
    case DType::name_: \
        flip_last_dim_kernel<ctype><<<grid, block, 0, stream>>>( \
            n, sc.data_ptr<ctype>(), out.data_ptr<ctype>()); \
        break;
        switch (sc.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_FL3)
            TENSORPLAY_FORALL_QINT_TYPES(TP_FL3)
            default: TP_THROW(TypeError, "flip: unsupported dtype");
        }
#undef TP_FL3
        CUDA_CHECK(cudaGetLastError());
        return out;
    }
    auto stream = getCurrentCUDAStream().stream();
    dim3 grid = make_grid(n), block(kThreads);
    // Ranks up to kFlipMaxInlineDims travel in the launch parameters; anything
    // taller keeps the table on the device.
    constexpr int kFlipMaxInlineDims = 32;
    if (nd <= kFlipMaxInlineDims) {
        const auto shape = static_cast<std::vector<int64_t>>(sc.shape());
        FlipShape<kFlipMaxInlineDims> packed{};
        for (int64_t d = 0; d < nd; ++d) {
            packed.sizes[d] = shape[static_cast<size_t>(d)];
            packed.flips[d] = h_flips[static_cast<size_t>(d)];
        }
#define TP_FL2(ctype, name_) \
    case DType::name_: \
        if (n <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) { \
            const int32_t n32 = static_cast<int32_t>(n); \
            switch (nd) { \
            case 2: \
                flip_map_kernel<ctype, kFlipMaxInlineDims, 2, int32_t> \
                    <<<grid, block, 0, stream>>>( \
                        n32, sc.data_ptr<ctype>(), out.data_ptr<ctype>(), \
                        packed); \
                break; \
            case 3: \
                flip_map_kernel<ctype, kFlipMaxInlineDims, 3, int32_t> \
                    <<<grid, block, 0, stream>>>( \
                        n32, sc.data_ptr<ctype>(), out.data_ptr<ctype>(), \
                        packed); \
                break; \
            case 4: \
                flip_map_kernel<ctype, kFlipMaxInlineDims, 4, int32_t> \
                    <<<grid, block, 0, stream>>>( \
                        n32, sc.data_ptr<ctype>(), out.data_ptr<ctype>(), \
                        packed); \
                break; \
            default: \
                flip_map_kernel<ctype, kFlipMaxInlineDims, int32_t> \
                    <<<grid, block, 0, stream>>>( \
                        n32, nd, sc.data_ptr<ctype>(), out.data_ptr<ctype>(), \
                        packed); \
                break; \
            } \
        } else { \
            flip_map_kernel<ctype, kFlipMaxInlineDims, int64_t> \
                <<<grid, block, 0, stream>>>( \
                    n, nd, sc.data_ptr<ctype>(), out.data_ptr<ctype>(), \
                    packed); \
        } \
        break;
        switch (sc.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_FL2)
            TENSORPLAY_FORALL_QINT_TYPES(TP_FL2)
            default: TP_THROW(TypeError, "flip: unsupported dtype");
        }
#undef TP_FL2
    } else {
        Tensor d_sizes = pack_i64(shape_of(sc), sc.device());
        Tensor d_flips = pack_i64(h_flips, sc.device());
        const int64_t* sizes_ptr = d_sizes.data_ptr<int64_t>();
        const int64_t* flips_ptr = d_flips.data_ptr<int64_t>();
#define TP_FL2_TALL(ctype, name_) \
    case DType::name_: \
        if (n <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) { \
            flip_tall_map_kernel<ctype, int32_t><<<grid, block, 0, stream>>>( \
                static_cast<int32_t>(n), nd, sc.data_ptr<ctype>(), \
                out.data_ptr<ctype>(), sizes_ptr, flips_ptr); \
        } else { \
            flip_tall_map_kernel<ctype, int64_t><<<grid, block, 0, stream>>>( \
                n, nd, sc.data_ptr<ctype>(), out.data_ptr<ctype>(), sizes_ptr, \
                flips_ptr); \
        } \
        break;
        switch (sc.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_FL2_TALL)
            TENSORPLAY_FORALL_QINT_TYPES(TP_FL2_TALL)
            default: TP_THROW(TypeError, "flip: unsupported dtype");
        }
#undef TP_FL2_TALL
    }
    CUDA_CHECK(cudaGetLastError());
    return out;
}

Tensor roll_cuda(const Tensor& self, const std::vector<int64_t>& shifts, const std::vector<int64_t>& dims) {
    // A single dimension uses the direct device mapping; multiple dimensions
    // are applied one at a time.
    if (dims.size() != 1 || shifts.size() != 1) {
        if (shifts.empty()) TP_THROW(RuntimeError, "`shifts` required");
        if (dims.empty() && shifts.size() == 1) {
            // Flatten-roll: roll the flattened tensor and view back.
            Tensor flat = self.contiguous().reshape({self.numel()});
            Tensor rolled = roll_cuda(flat, {shifts[0]}, {0});
            return rolled.reshape(shape_of(self));
        }
        if (shifts.size() != dims.size()) {
            TP_THROW(RuntimeError, "shifts and dimensions must align. shifts: ",
                     shifts.size(), ", dims:", dims.size());
        }
        Tensor cur = self;
        for (size_t i = 0; i < dims.size(); ++i) {
            cur = roll_cuda(cur, {shifts[i]}, {dims[i]});
        }
        return cur;
    }
    // Avoid a div zero error below; empty input rolls to
    // itself.
    if (self.numel() == 0) return self.clone();
    const int64_t nd = self.dim();
    if (nd == 0) {
        // wrap_scalar=false rejects any dim.
        TP_THROW(IndexError, "Dimension specified as ", dims[0],
                 " but tensor has no dimensions");
    }
    const int64_t dim = wrap_dim(dims[0], nd);
    const int64_t size = self.size(dim);
    // A normalized positive shift reads from the preceding position along the
    // selected dimension, wrapping at its lower boundary.
    const int64_t shift = ((shifts[0] % size) + size) % size;
    Tensor sc = self.contiguous();
    Tensor out = empty_transform_output(sc);
    const int64_t stride = sc.stride(dim);
#define TP_RL2(ctype, name_) \
    case DType::name_: { \
        const ctype* source = sc.data_ptr<ctype>(); \
        gpu_kernel_with_index(out, [=] GPU_LAMBDA(int64_t linear_index) -> ctype { \
            const int64_t dim_index = (linear_index / stride) % size; \
            const int64_t source_index = dim_index >= shift \
                ? linear_index - shift * stride \
                : linear_index + (size - shift) * stride; \
            return source[source_index]; \
        }); \
        break; \
    }
    switch (sc.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_RL2)
        TENSORPLAY_FORALL_QINT_TYPES(TP_RL2)
        default: TP_THROW(TypeError, "roll: unsupported dtype");
    }
#undef TP_RL2
    CUDA_CHECK(cudaGetLastError());
    return out;
}

Tensor rot90_cuda(const Tensor& self, int64_t k, const std::vector<int64_t>& dims) {
    // Rotate by quarter turns in the plane selected by dims.
    const int64_t total_dims = self.dim();
    const int64_t total_rot_dims = static_cast<int64_t>(dims.size());
    if (total_rot_dims != 2) {
        TP_THROW(RuntimeError, "expected total rotation dims == 2, but got dims = ",
                 total_rot_dims);
    }
    if (total_dims < 2) {
        TP_THROW(RuntimeError, "expected total dims >= 2, but got total dims = ",
                 total_dims);
    }
    // Validate range first so out-of-range dims raise IndexError, then
    // normalize before checking for duplicates (e.g. [1, -1] on a 2D tensor).
    const int64_t dim0 = wrap_dim(dims[0], total_dims);
    const int64_t dim1 = wrap_dim(dims[1], total_dims);
    if (dim0 == dim1) {
        TP_THROW(RuntimeError, "expected rotation dims to be different, but got dim0 = ",
                 dims[0], " and dim1 = ", dims[1]);
    }
    // handle modulo with negative k
    k = (4 + (k % 4)) % 4;
    // transpose_ on the fresh flip result: a view with swapped sizes/strides.
    auto transpose_view = [](const Tensor& x, int64_t a, int64_t b) {
        std::vector<int64_t> sizes(x.dim()), strides(x.dim());
        for (int64_t i = 0; i < x.dim(); ++i) {
            sizes[i] = x.size(i);
            strides[i] = x.stride(i);
        }
        std::swap(sizes[a], sizes[b]);
        std::swap(strides[a], strides[b]);
        return x.as_strided(sizes, strides);
    };
    switch (k) {
        case 1: return transpose_view(flip_cuda(self, {dim1}), dim0, dim1);
        case 2: return flip_cuda(self, {dim0, dim1});
        case 3: return transpose_view(flip_cuda(self, {dim0}), dim0, dim1);
        default: return ::tensorplay::detail::contiguous_clone(self);
    }
}

std::vector<Tensor> broadcast_tensors_cuda(const std::vector<Tensor>& tensors) {
    // CompositeImplicit implementation of broadcast_tensors_cpu: device-generic
    // expand views; no CUDA-specific code required.
    std::vector<int64_t> shape;
    for (auto& t : tensors) shape = broadcast_shapes(shape, shape_of(t));
    std::vector<Tensor> outs;
    outs.reserve(tensors.size());
    for (auto& t : tensors) {
        std::vector<int64_t> ts = shape_of(t);
        outs.push_back(ts == shape ? t : t.expand(shape));
    }
    return outs;
}

Tensor block_diag_cuda(const std::vector<Tensor>& tensors) {
    // CompositeImplicit implementation of block_diag_cpu (device-generic members).
    if (tensors.empty()) return Tensor::empty({1, 0}, DType::Float32,
                                              Device(DeviceType::CUDA, currentDevice()));
    const Device& device = tensors[0].device();
    DType out_dtype = tensors[0].dtype();
    int64_t rows = 0, cols = 0;
    std::vector<Tensor> blocks2d;
    blocks2d.reserve(tensors.size());
    for (size_t idx = 0; idx < tensors.size(); ++idx) {
        const Tensor& t = tensors[idx];
        if (!(t.device() == device)) {
            TP_THROW(RuntimeError,
                     "block_diag: input tensors must all be on the same device.");
        }
        out_dtype = promoteTypes(out_dtype, t.dtype());
        const int64_t nd = t.dim();
        if (nd > 2) {
            TP_THROW(RuntimeError,
                     "block_diag: Input tensors must have 2 or fewer dimensions. Input ",
                     static_cast<int64_t>(idx), " has ", nd, " dimensions");
        }
        Tensor b2 = t;
        if (nd == 1) b2 = t.expand({1, t.size(0)});
        else if (nd == 0) b2 = t.expand({1, 1});
        blocks2d.push_back(b2);
        rows = checked_shape_add(rows, b2.size(0), "block_diag");
        cols = checked_shape_add(cols, b2.size(1), "block_diag");
    }
    Tensor out = Tensor::zeros({rows, cols}, out_dtype, device);
    int64_t off0 = 0, off1 = 0;
    for (const auto& b : blocks2d) {
        out.slice(0, off0, off0 + b.size(0))
           .slice(1, off1, off1 + b.size(1))
           .copy_(b);
        off0 = checked_shape_add(off0, b.size(0), "block_diag");
        off1 = checked_shape_add(off1, b.size(1), "block_diag");
    }
    return out;
}

Tensor pixel_shuffle_cuda(const Tensor& self, int64_t upscale_factor) {
    if (self.dim() < 3) {
        TP_THROW(RuntimeError, "pixel_shuffle expects input to have at least 3 dimensions, but got input with ",
                 self.dim(), " dimension(s)");
    }
    const int64_t factor_squared = checked_pixel_factor(upscale_factor, "pixel_shuffle");
    const int64_t input_channels = self.size(-3);
    if (input_channels % factor_squared != 0)
        TP_THROW(RuntimeError, "pixel_shuffle: channel dim must be divisible by r^2");
    const int64_t output_height =
        checked_pixel_extent(self.size(-2), upscale_factor, "pixel_shuffle");
    const int64_t output_width =
        checked_pixel_extent(self.size(-1), upscale_factor, "pixel_shuffle");
    std::vector<int64_t> output_shape = shape_of(self);
    output_shape.resize(output_shape.size() - 3);
    output_shape.push_back(input_channels / factor_squared);
    output_shape.push_back(output_height);
    output_shape.push_back(output_width);
    int64_t r = upscale_factor;
    int64_t C = input_channels / factor_squared;
    Tensor out = Tensor::empty(output_shape, self.dtype(), self.device());
    if (out.numel() == 0) return out;
    Tensor sc = self.contiguous();
    const int64_t input_height = self.size(-2);
    const int64_t input_width = self.size(-1);
    // An output row here is the interleave of r source rows, one plane apart,
    // so the row-oriented walk below writes whole sixteen-byte packets: the
    // linear gather needs two quotients per element and issues one store for
    // each of them.
    const int64_t itemsize = static_cast<int64_t>(out.itemsize());
    const int64_t row_bytes = output_width * itemsize;
    if ((r == 2 || r == 4) && itemsize >= 1 && itemsize <= 8 &&
        (itemsize & (itemsize - 1)) == 0 && row_bytes % 16 == 0 &&
        (16 / itemsize) % r == 0) {
        const int64_t out_rows = out.numel() / output_width;
        const int64_t row_vec = row_bytes / 16;
        const int64_t run_stride = input_height * input_width;
        auto row_base = [=] GPU_LAMBDA(int64_t row) -> int64_t {
            const int64_t oh = row % output_height;
            const int64_t rest = row / output_height;
            const int64_t oc = rest % C;
            const int64_t base = rest / C;
            const int64_t ih = oh / r;
            const int64_t sh = oh - ih * r;
            return ((base * input_channels + oc * factor_squared + sh * r) *
                        input_height + ih) * input_width;
        };
        constexpr int kThreads = 256;
        const dim3 grid(interleave_rows_blocks(out_rows, kThreads));
        const cudaStream_t stream = getCurrentCUDAStream().stream();
        uint4* dst_packets = static_cast<uint4*>(out.data_ptr());
#define TP_PS_INTERLEAVE(ctype, runs_) \
        interleave_rows_kernel<ctype, runs_><<<grid, kThreads, 0, stream>>>( \
            dst_packets, static_cast<const ctype*>(sc.data_ptr()), row_base, \
            run_stride, row_vec, out_rows)
        if (itemsize == 1) {
            if (r == 2) TP_PS_INTERLEAVE(uint8_t, 2);
            else TP_PS_INTERLEAVE(uint8_t, 4);
            CUDA_CHECK(cudaGetLastError());
            return out;
        }
        if (itemsize == 2) {
            if (r == 2) TP_PS_INTERLEAVE(uint16_t, 2);
            else TP_PS_INTERLEAVE(uint16_t, 4);
            CUDA_CHECK(cudaGetLastError());
            return out;
        }
        if (itemsize == 4) {
            if (r == 2) TP_PS_INTERLEAVE(uint32_t, 2);
            else TP_PS_INTERLEAVE(uint32_t, 4);
            CUDA_CHECK(cudaGetLastError());
            return out;
        }
        TP_PS_INTERLEAVE(uint64_t, 2);
        CUDA_CHECK(cudaGetLastError());
        return out;
#undef TP_PS_INTERLEAVE
    }
#define TP_PS(ctype, name_) \
    case DType::name_: { \
        const ctype* source = sc.data_ptr<ctype>(); \
        gpu_kernel_with_index(out, [=] GPU_LAMBDA(int64_t linear_index) -> ctype { \
            const int64_t output_w = linear_index % output_width; \
            int64_t rest = linear_index / output_width; \
            const int64_t output_h = rest % output_height; \
            rest /= output_height; \
            const int64_t output_c = rest % C; \
            const int64_t batch = rest / C; \
            const int64_t sub_h = output_h % r; \
            const int64_t sub_w = output_w % r; \
            const int64_t input_c = output_c * r * r + sub_h * r + sub_w; \
            const int64_t input_index = \
                ((batch * input_channels + input_c) * input_height + \
                 output_h / r) * input_width + output_w / r; \
            return source[input_index]; \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_PS)
        default: TP_THROW(TypeError, "pixel_shuffle: unsupported dtype");
    }
#undef TP_PS
    CUDA_CHECK(cudaGetLastError());
    return out;
}

// Fast block-uniform pixel_unshuffle for r == 2 on 2-byte / 4-byte elements:
// each thread reads two adjacent r=2 input values as one pair and writes the
// corresponding output entry with zero 64-bit divisions.
template <typename ElemT, typename PairT>
__global__ void pixel_unshuffle_r2_fast_kernel(
        const PairT* __restrict__ src, ElemT* __restrict__ dst,
        int32_t C_in, int32_t H, int32_t W) {
    const int32_t hw = H * W;
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= hw) return;
    const int32_t out_c = static_cast<int32_t>(blockIdx.y);
    const int32_t batch = static_cast<int32_t>(blockIdx.z);
    const int32_t in_c = out_c >> 2;
    const int32_t sub = out_c & 3;
    const int32_t sub_h = sub >> 1;
    const int32_t sub_w = sub & 1;
    const int32_t oh = idx / W;
    const int32_t ow = idx - oh * W;
    const int64_t in_row =
        ((static_cast<int64_t>(batch) * C_in + in_c) * (static_cast<int64_t>(H) * 2) +
         (oh * 2 + sub_h)) * W + ow;
    const PairT pair = src[in_row];
    const ElemT* parts = reinterpret_cast<const ElemT*>(&pair);
    const int64_t out_idx =
        (static_cast<int64_t>(batch) * (static_cast<int64_t>(C_in) * 4) + out_c) * hw + idx;
    dst[out_idx] = parts[sub_w];
}

// Fast plane-copy channel_shuffle in 16-byte units (zero divisions, uniform
// input channel per block).
__global__ void channel_shuffle_plane_vec16_kernel(
        const uint4* __restrict__ src, uint4* __restrict__ dst,
        int32_t C, int32_t groups, int32_t cg, int32_t cells) {
    const int32_t c_idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c_idx >= cells) return;
    const int32_t out_c = static_cast<int32_t>(blockIdx.y);
    const int32_t batch = static_cast<int32_t>(blockIdx.z);
    const int32_t pos = out_c / groups;
    const int32_t grp = out_c - pos * groups;
    const int32_t in_c = grp * cg + pos;
    const int64_t base = static_cast<int64_t>(batch) * C;
    dst[(base + out_c) * cells + c_idx] = src[(base + in_c) * cells + c_idx];
}

// Register-only uint16_t r == 2 pixel_unshuffle kernel (STACK:0): packs 8
// output columns per thread into one 16-byte store via pure 32-bit bit-ops.
__global__ void pixel_unshuffle_r2_vec16_u16_kernel(
        const uint4* __restrict__ src, uint4* __restrict__ dst,
        int32_t C_in, int32_t H, int32_t W_vec) {
    const int32_t hw_vec = H * W_vec;
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= hw_vec) return;
    const int32_t out_c = static_cast<int32_t>(blockIdx.y);
    const int32_t batch = static_cast<int32_t>(blockIdx.z);
    const int32_t in_c = out_c >> 2;
    const int32_t sub = out_c & 3;
    const int32_t sub_h = sub >> 1;
    const int32_t sub_w = sub & 1;
    const int32_t oh = idx / W_vec;
    const int32_t owv = idx - oh * W_vec;
    const int64_t row_vec =
        ((static_cast<int64_t>(batch) * C_in + in_c) * (static_cast<int64_t>(H) * 2) +
         (oh * 2 + sub_h)) * (static_cast<int64_t>(W_vec) * 2) + owv * 2;
    const uint4 lo = __ldg(src + row_vec);
    const uint4 hi = __ldg(src + row_vec + 1);
    uint4 out_v;
    if (sub_w == 0) {
        out_v.x = (lo.x & 0xffffu) | ((lo.y & 0xffffu) << 16);
        out_v.y = (lo.z & 0xffffu) | ((lo.w & 0xffffu) << 16);
        out_v.z = (hi.x & 0xffffu) | ((hi.y & 0xffffu) << 16);
        out_v.w = (hi.z & 0xffffu) | ((hi.w & 0xffffu) << 16);
    } else {
        out_v.x = (lo.x >> 16) | (lo.y & 0xffff0000u);
        out_v.y = (lo.z >> 16) | (lo.w & 0xffff0000u);
        out_v.z = (hi.x >> 16) | (hi.y & 0xffff0000u);
        out_v.w = (hi.z >> 16) | (hi.w & 0xffff0000u);
    }
    const int64_t out_idx =
        (static_cast<int64_t>(batch) * (static_cast<int64_t>(C_in) * 4) + out_c) * hw_vec + idx;
    dst[out_idx] = out_v;
}

// Pair-packed r == 2 pixel_unshuffle for 4-byte elements that writes 4
// contiguous output columns per thread via one 16-byte store.
template <typename ElemT, typename VecT, int kOutVec>
__global__ void pixel_unshuffle_r2_vec16_kernel(
        const ElemT* __restrict__ src, uint4* __restrict__ dst,
        int32_t C_in, int32_t H, int32_t W_vec) {
    const int32_t hw_vec = H * W_vec;
    const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= hw_vec) return;
    const int32_t out_c = static_cast<int32_t>(blockIdx.y);
    const int32_t batch = static_cast<int32_t>(blockIdx.z);
    const int32_t in_c = out_c >> 2;
    const int32_t sub = out_c & 3;
    const int32_t sub_h = sub >> 1;
    const int32_t sub_w = sub & 1;
    const int32_t oh = idx / W_vec;
    const int32_t owv = idx - oh * W_vec;
    const int32_t in_W = W_vec * kOutVec * 2;
    const ElemT* row = src +
        ((static_cast<int64_t>(batch) * C_in + in_c) * (static_cast<int64_t>(H) * 2) +
         (oh * 2 + sub_h)) * in_W + owv * kOutVec * 2;
    const uint4* rvec = reinterpret_cast<const uint4*>(row);
    const uint4 lo = rvec[0];
    const uint4 hi = rvec[1];
    const ElemT* plo = reinterpret_cast<const ElemT*>(&lo);
    const ElemT* phi = reinterpret_cast<const ElemT*>(&hi);
    uint4 out_v;
    ElemT* pout = reinterpret_cast<ElemT*>(&out_v);
    constexpr int kHalf = kOutVec / 2;
#pragma unroll
    for (int i = 0; i < kHalf; ++i) {
        pout[i] = plo[i * 2 + sub_w];
        pout[kHalf + i] = phi[i * 2 + sub_w];
    }
    const int64_t out_idx =
        (static_cast<int64_t>(batch) * (static_cast<int64_t>(C_in) * 4) + out_c) * hw_vec + idx;
    dst[out_idx] = out_v;
}

Tensor pixel_unshuffle_cuda(const Tensor& self, int64_t downscale_factor) {
    if (self.dim() < 3) {
        TP_THROW(RuntimeError, "pixel_unshuffle expects input to have at least 3 dimensions, but got input with ",
                 self.dim(), " dimension(s)");
    }
    const int64_t factor_squared =
        checked_pixel_factor(downscale_factor, "pixel_unshuffle");
    int64_t r = downscale_factor;
    int64_t C = self.size(-3);
    int64_t H = self.size(-2) / r, W = self.size(-1) / r;
    if (H * r != self.size(-2) || W * r != self.size(-1))
        TP_THROW(RuntimeError, "pixel_unshuffle: spatial dims must be divisible by r");
    if (C > std::numeric_limits<int64_t>::max() / factor_squared)
        TP_THROW(ValueError, "pixel_unshuffle: output channel dimension is too large");
    std::vector<int64_t> output_shape = shape_of(self);
    output_shape.resize(output_shape.size() - 3);
    output_shape.push_back(C * factor_squared);
    output_shape.push_back(H);
    output_shape.push_back(W);
    Tensor out = Tensor::empty(output_shape, self.dtype(), self.device());
    if (out.numel() == 0) return out;
    Tensor sc = self.contiguous();
    const int64_t input_height = self.size(-2);
    const int64_t input_width = self.size(-1);
    const int64_t batch_total = sc.numel() / (C * input_height * input_width);
    const int64_t out_C = C * factor_squared;
    const int64_t esz = static_cast<int64_t>(self.itemsize());
    if (r == 2 && (esz == 2 || esz == 4) &&
        batch_total >= 1 && batch_total <= 65535 &&
        out_C >= 1 && out_C <= 65535 &&
        (reinterpret_cast<uintptr_t>(sc.data_ptr()) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) {
        const int64_t kOutVec = 16 / esz;
        const auto stream = getCurrentCUDAStream().stream();
        if (W % kOutVec == 0) {
            const int64_t W_vec = W / kOutVec;
            const int64_t hw_vec = H * W_vec;
            if (hw_vec <= INT32_MAX) {
                const int thr = hw_vec <= 128 ? 128 : 256;
                const dim3 grid(static_cast<unsigned>((hw_vec + thr - 1) / thr),
                                static_cast<unsigned>(out_C),
                                static_cast<unsigned>(batch_total));
                if (esz == 2) {
                    pixel_unshuffle_r2_vec16_u16_kernel
                        <<<grid, thr, 0, stream>>>(
                            static_cast<const uint4*>(sc.data_ptr()),
                            static_cast<uint4*>(out.data_ptr()),
                            static_cast<int32_t>(C), static_cast<int32_t>(H),
                            static_cast<int32_t>(W_vec));
                } else {
                    pixel_unshuffle_r2_vec16_kernel<uint32_t, uint4, 4>
                        <<<grid, thr, 0, stream>>>(
                            static_cast<const uint32_t*>(sc.data_ptr()),
                            static_cast<uint4*>(out.data_ptr()),
                            static_cast<int32_t>(C), static_cast<int32_t>(H),
                            static_cast<int32_t>(W_vec));
                }
                CUDA_CHECK(cudaGetLastError());
                return out;
            }
        }
        if (H * W <= INT32_MAX) {
            const dim3 grid(static_cast<unsigned>((H * W + 255) / 256),
                            static_cast<unsigned>(out_C),
                            static_cast<unsigned>(batch_total));
            if (esz == 2) {
                pixel_unshuffle_r2_fast_kernel<uint16_t, uint32_t>
                    <<<grid, 256, 0, stream>>>(
                        static_cast<const uint32_t*>(sc.data_ptr()),
                        static_cast<uint16_t*>(out.data_ptr()),
                        static_cast<int32_t>(C), static_cast<int32_t>(H),
                        static_cast<int32_t>(W));
            } else {
                pixel_unshuffle_r2_fast_kernel<uint32_t, uint2>
                    <<<grid, 256, 0, stream>>>(
                        static_cast<const uint2*>(sc.data_ptr()),
                        static_cast<uint32_t*>(out.data_ptr()),
                        static_cast<int32_t>(C), static_cast<int32_t>(H),
                        static_cast<int32_t>(W));
            }
            CUDA_CHECK(cudaGetLastError());
            return out;
        }
    }
#define TP_PU(ctype, name_) \
    case DType::name_: { \
        const ctype* source = sc.data_ptr<ctype>(); \
        gpu_kernel_with_index(out, [=] GPU_LAMBDA(int64_t linear_index) -> ctype { \
            const int64_t output_w = linear_index % W; \
            int64_t rest = linear_index / W; \
            const int64_t output_h = rest % H; \
            rest /= H; \
            const int64_t output_c = rest % (C * r * r); \
            const int64_t batch = rest / (C * r * r); \
            const int64_t input_c = output_c / (r * r); \
            const int64_t sub = output_c % (r * r); \
            const int64_t input_h = output_h * r + sub / r; \
            const int64_t input_w = output_w * r + sub % r; \
            const int64_t input_index = \
                ((batch * C + input_c) * input_height + input_h) * \
                input_width + input_w; \
            return source[input_index]; \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_PU)
        default: TP_THROW(TypeError, "pixel_unshuffle: unsupported dtype");
    }
#undef TP_PU
    CUDA_CHECK(cudaGetLastError());
    return out;
}

Tensor channel_shuffle_cuda(const Tensor& self, int64_t groups) {
    if (isQuantizedType(self.dtype())) return quantized::with_quantizer(channel_shuffle_cuda(quantized::storage_view(self), groups), self);

    if (self.dim() <= 2) {
        TP_THROW(RuntimeError, "channel_shuffle expects input with more than 2 dimensions");
    }
    if (groups <= 0) {
        TP_THROW(RuntimeError, "channel_shuffle: groups must be positive, but got ", groups);
    }
    int64_t C = self.size(1);
    int64_t inner = 1;
    for (int64_t i = 2; i < self.dim(); ++i) inner *= self.size(i);
    if (C % groups) TP_THROW(RuntimeError, "channel_shuffle: channel dim not divisible by groups");
    int64_t cg = C / groups;
    Tensor sc = self.contiguous();
    Tensor out = Tensor::empty(shape_of(self), self.dtype(), self.device());
    int64_t n = self.numel();
    if (n == 0) return out;
    const int64_t batch_size = self.size(0);
    const int64_t plane_bytes = inner * static_cast<int64_t>(self.itemsize());
    if (batch_size >= 1 && batch_size <= 65535 && C >= 1 && C <= 65535 &&
        plane_bytes >= 16 && (plane_bytes % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(sc.data_ptr()) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) {
        const int64_t cells = plane_bytes / 16;
        if (cells <= INT32_MAX) {
            const dim3 grid(static_cast<unsigned>((cells + 255) / 256),
                            static_cast<unsigned>(C),
                            static_cast<unsigned>(batch_size));
            channel_shuffle_plane_vec16_kernel
                <<<grid, 256, 0, getCurrentCUDAStream().stream()>>>(
                    static_cast<const uint4*>(sc.data_ptr()),
                    static_cast<uint4*>(out.data_ptr()),
                    static_cast<int32_t>(C), static_cast<int32_t>(groups),
                    static_cast<int32_t>(cg), static_cast<int32_t>(cells));
            CUDA_CHECK(cudaGetLastError());
            return out;
        }
    }
#define TP_CS(ctype, name_) \
    case DType::name_: { \
        const ctype* source = sc.data_ptr<ctype>(); \
        gpu_kernel_with_index(out, [=] GPU_LAMBDA(int64_t linear_index) -> ctype { \
            const int64_t tail = linear_index % inner; \
            const int64_t rest = linear_index / inner; \
            const int64_t output_c = rest % C; \
            const int64_t batch = rest / C; \
            /* output channel j * groups + g reads input channel g * cg + j */ \
            const int64_t position = output_c / groups; \
            const int64_t group = output_c % groups; \
            const int64_t input_c = group * cg + position; \
            return source[(batch * C + input_c) * inner + tail]; \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_CS)
        default: TP_THROW(TypeError, "channel_shuffle: unsupported dtype");
    }
#undef TP_CS
    CUDA_CHECK(cudaGetLastError());
    return out;
}

Tensor unfold_cuda(const Tensor& self, int64_t dimension, int64_t size, int64_t step) {
    // unfold: an as_strided view.  wrap_scalar=true allows
    // dimension == 0 on 0-d tensors (max_size becomes 1).
    const int64_t nd = self.dim();
    dimension = wrap_dim_scalar(dimension, nd);

    std::vector<int64_t> sizes = shape_of(self);
    std::vector<int64_t> strides = self.strides();
    const int64_t max_size = nd == 0 ? 1 : sizes[dimension];
    if (size < 0) TP_THROW(RuntimeError, "size is ", size, " but must be >= 0");
    if (size > max_size) {
        TP_THROW(RuntimeError, "maximum size for tensor at dimension ", dimension,
                 " is ", max_size, " but size is ", size);
    }
    if (step <= 0) TP_THROW(RuntimeError, "step is ", step, " but must be > 0");
    sizes.push_back(size);
    strides.push_back(nd == 0 ? 1 : strides[dimension]);
    // The if handles the self.dim() == 0 case
    if (dimension < nd) {
        sizes[dimension] = (sizes[dimension] - size) / step + 1;
        strides[dimension] = checked_stride_scale(strides[dimension], step,
                                                  "unfold");
    }
    return self.as_strided(sizes, strides);
}

namespace {

template <typename T>
__global__ void unfold_backward_gather_kernel(int64_t total, int64_t input_dim_size,
                                              int64_t count, int64_t inner,
                                              int64_t size, int64_t step,
                                              const T* grad, T* grad_input) {
    // Gather over grad_input elements (race-free); each element accumulates the
    int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; t < total; t += stride) {
        int64_t inner_idx = t % inner;
        int64_t rest = t / inner;
        int64_t idx_dim = rest % input_dim_size;
        int64_t outer_idx = rest / input_dim_size;
        int64_t left = (idx_dim > size) ? (idx_dim - size) / step : 0;
        if (!(left * step <= idx_dim && idx_dim < left * step + size)) ++left;
        int64_t right = idx_dim / step;
        if (right >= count) right = count - 1;
        T acc{};
        for (int64_t fold = left; fold <= right; ++fold) {
            int64_t j = idx_dim - fold * step;
            acc += grad[((outer_idx * count + fold) * inner + inner_idx) * size + j];
        }
        grad_input[t] = acc;
    }
}

} // anonymous namespace

Tensor unfold_backward_cuda(const Tensor& grad, const std::vector<int64_t>& input_sizes,
                            int64_t dim, int64_t size, int64_t step) {
    // accumulating where windows overlap (step < size).
    if (step <= 0) TP_THROW(RuntimeError, "step is ", step, " but must be > 0");
    Tensor grad_input = Tensor::zeros(input_sizes, grad.dtype(), grad.device());
    const int64_t nd = static_cast<int64_t>(input_sizes.size());
    if (nd == 0) {
        if (size > 0) grad_input.copy_(grad.select(0, 0));
        return grad_input;
    }
    dim = wrap_dim(dim, nd);
    const int64_t input_dim_size = input_sizes[dim];
    const int64_t count = grad.size(dim);
    int64_t outer = 1, inner = 1;
    outer_inner(input_sizes, dim, outer, inner);
    Tensor gc = grad.contiguous();
    const int64_t total = outer * input_dim_size * inner;
    if (total == 0) return grad_input;
    auto stream = getCurrentCUDAStream().stream();
    dim3 grid = make_grid(total), block(kThreads);
#define TP_UFB(ctype, name_) \
    case DType::name_: \
        unfold_backward_gather_kernel<ctype><<<grid, block, 0, stream>>>( \
            total, input_dim_size, count, inner, size, step, \
            gc.data_ptr<ctype>(), grad_input.data_ptr<ctype>()); \
        break;
    switch (grad.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_UFB)
        default: TP_THROW(TypeError, "unfold_backward: unsupported dtype");
    }
#undef TP_UFB
    CUDA_CHECK(cudaGetLastError());
    return grad_input;
}

namespace {

inline void check_scatter_source(const Tensor& target, const Tensor& src) {
    if (target.shape() != src.shape()) {
        TP_THROW(RuntimeError,
                 "expected src to have a size equal to the target slice");
    }
}

} // anonymous namespace

Tensor select_scatter_cuda(const Tensor& self, const Tensor& src, int64_t dim,
                           int64_t index) {
    dim = wrap_dim(dim, self.dim());
    Tensor output = ::tensorplay::detail::clone_impl(self);
    Tensor target = output.select(dim, index);
    check_scatter_source(target, src);
    target.copy_(src);
    return output;
}

Tensor slice_scatter_cuda(const Tensor& self, const Tensor& src, int64_t dim,
                          std::optional<int64_t> start,
                          std::optional<int64_t> end, int64_t step) {
    if (step <= 0) {
        TP_THROW(RuntimeError, "slice_scatter: step must be positive");
    }
    dim = wrap_dim(dim, self.dim());
    const int64_t length = self.size(dim);
    int64_t begin = start.value_or(0);
    int64_t finish = end.value_or(length);
    if (begin < 0) begin += length;
    if (finish < 0) finish += length;
    begin = std::max<int64_t>(0, std::min<int64_t>(begin, length));
    finish = std::max<int64_t>(0, std::min<int64_t>(finish, length));
    if (finish < begin) finish = begin;
    Tensor output = ::tensorplay::detail::clone_impl(self);
    Tensor target = output.slice(dim, begin, finish, step);
    check_scatter_source(target, src);
    target.copy_(src);
    return output;
}

Tensor diagonal_scatter_cuda(const Tensor& self, const Tensor& src,
                             int64_t offset, int64_t dim1, int64_t dim2) {
    Tensor output = ::tensorplay::detail::clone_impl(self);
    Tensor target = output.diagonal(offset, dim1, dim2);
    check_scatter_source(target, src);
    target.copy_(src);
    return output;
}

namespace {

template <typename T>
inline T cast_jagged_pad_value(double padding_value) {
    if constexpr (std::is_same_v<T, bool>) {
        return padding_value != 0.0;
    } else if constexpr (std::is_integral_v<T>) {
        if (std::isinf(padding_value)) {
            return padding_value > 0.0 ? std::numeric_limits<T>::max()
                                       : std::numeric_limits<T>::lowest();
        }
        return static_cast<T>(padding_value);
    } else {
        return Scalar(padding_value).to<T>();
    }
}

inline dim3 make_jagged_grid(int64_t total) {
    constexpr int64_t kMaxBlocks = int64_t{1} << 20;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    return dim3(static_cast<unsigned>(std::min<int64_t>(blocks, kMaxBlocks)));
}

template <typename T>
__global__ void jagged_to_padded_dense_kernel(
    int64_t total,
    int64_t max_len,
    int64_t inner,
    int64_t total_values_rows,
    const T* __restrict__ values,
    const int64_t* __restrict__ offsets,
    T* __restrict__ out,
    T pad_val) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    const int64_t row_elems = max_len * inner;
    for (; idx < total; idx += stride) {
        const int64_t b = idx / row_elems;
        const int64_t rem = idx - b * row_elems;
        const int64_t l = rem / inner;
        const int64_t d = rem - l * inner;
        const int64_t start = offsets[b];
        const int64_t end = offsets[b + 1];
        const int64_t seq_len = end - start;
        if (l < seq_len && start >= 0 && (start + l) < total_values_rows) {
            out[idx] = values[(start + l) * inner + d];
        } else {
            out[idx] = pad_val;
        }
    }
}

template <typename T>
__global__ void padded_dense_to_jagged_kernel(
    int64_t total,
    int64_t batch,
    int64_t max_len,
    int64_t inner,
    const T* __restrict__ padded,
    const int64_t* __restrict__ offsets,
    T* __restrict__ out,
    T zero_val) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (; idx < total; idx += stride) {
        const int64_t row = idx / inner;
        const int64_t d = idx - row * inner;
        // Upper-bound binary search on offsets[1..batch] to find the batch
        // index b such that offsets[b] <= row < offsets[b + 1].
        int64_t lo = 1;
        int64_t hi = batch;
        while (lo < hi) {
            const int64_t mid = lo + ((hi - lo) >> 1);
            if (offsets[mid] <= row) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (batch > 0 && offsets[lo] > row) {
            const int64_t b = lo - 1;
            const int64_t start = offsets[b];
            const int64_t l = row - start;
            if (l >= 0 && l < max_len) {
                out[idx] = padded[(b * max_len + l) * inner + d];
            } else {
                out[idx] = zero_val;
            }
        } else {
            out[idx] = zero_val;
        }
    }
}

} // anonymous namespace

Tensor jagged_to_padded_dense_forward_cuda(
    const Tensor& values, const std::vector<Tensor>& offsets_list,
    const std::vector<int64_t>& max_lengths, double padding_value) {
    if (offsets_list.size() != 1 || max_lengths.size() != 1) {
        TP_THROW(RuntimeError,
                 "_jagged_to_padded_dense_forward(): only a single jagged "
                 "dim is supported for now");
    }
    const Tensor& offsets = offsets_list[0];
    if (offsets.dim() != 1 || offsets.dtype() != DType::Int64 || offsets.size(0) < 1) {
        TP_THROW(RuntimeError,
                 "_jagged_to_padded_dense_forward(): expected 1-D Int64 "
                 "offsets");
    }
    if (values.dim() < 1) {
        TP_THROW(RuntimeError,
                 "_jagged_to_padded_dense_forward(): expected values of rank "
                 "at least 1");
    }
    const int64_t batch = offsets.size(0) - 1;
    const int64_t max_length = max_lengths[0];
    if (max_length < 0) {
        TP_THROW(ValueError,
                 "_jagged_to_padded_dense_forward(): max_length must be "
                 "non-negative");
    }
    std::vector<int64_t> padded_shape{batch, max_length};
    int64_t inner = 1;
    for (int64_t j = 1; j < values.dim(); ++j) {
        padded_shape.push_back(values.size(j));
        inner *= values.size(j);
    }
    Tensor padded = Tensor::empty(padded_shape, values.dtype(), values.device());
    const int64_t total = batch * max_length * inner;
    if (total == 0) {
        return padded;
    }
    Tensor values_c = values.contiguous();
    Tensor offsets_c = offsets.device() == values.device()
        ? offsets.contiguous()
        : offsets.to(values.device()).contiguous();
    const int64_t total_values_rows = values_c.size(0);
    auto stream = getCurrentCUDAStream().stream();
    dim3 grid = make_jagged_grid(total), block(kThreads);
#define TP_J2PD(ctype, name_)                                               \
    case DType::name_: {                                                    \
        const ctype pad_val = cast_jagged_pad_value<ctype>(padding_value);  \
        jagged_to_padded_dense_kernel<ctype><<<grid, block, 0, stream>>>(   \
            total, max_length, inner, total_values_rows,                    \
            values_c.data_ptr<ctype>(), offsets_c.data_ptr<int64_t>(),      \
            padded.data_ptr<ctype>(), pad_val);                             \
        break;                                                              \
    }
    switch (values.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_J2PD)
        default:
            TP_THROW(TypeError,
                     "_jagged_to_padded_dense_forward: unsupported dtype");
    }
#undef TP_J2PD
    CUDA_CHECK(cudaGetLastError());
    return padded;
}

Tensor padded_dense_to_jagged_forward_cuda(
    const Tensor& padded, const std::vector<Tensor>& offsets_list,
    std::optional<int64_t> total_l) {
    if (offsets_list.size() != 1) {
        TP_THROW(RuntimeError,
                 "_padded_dense_to_jagged_forward(): only a single jagged "
                 "dim is supported for now");
    }
    const Tensor& offsets = offsets_list[0];
    if (offsets.dim() != 1 || offsets.dtype() != DType::Int64 || offsets.size(0) < 1) {
        TP_THROW(RuntimeError,
                 "_padded_dense_to_jagged_forward(): expected 1-D Int64 "
                 "offsets");
    }
    if (padded.dim() < 2) {
        TP_THROW(RuntimeError,
                 "_padded_dense_to_jagged_forward(): expected a padded batch "
                 "of rank at least 2");
    }
    const int64_t batch = offsets.size(0) - 1;
    if (padded.size(0) != batch) {
        TP_THROW(RuntimeError,
                 "_padded_dense_to_jagged_forward(): padded batch size must "
                 "match offsets.size(0) - 1");
    }
    Tensor offsets_c = offsets.device() == padded.device()
        ? offsets.contiguous()
        : offsets.to(padded.device()).contiguous();
    auto stream = getCurrentCUDAStream().stream();
    int64_t total_length = 0;
    if (total_l.has_value()) {
        total_length = *total_l;
        if (total_length < 0) {
            TP_THROW(ValueError,
                     "_padded_dense_to_jagged_forward(): total_L must be "
                     "non-negative");
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(
            &total_length,
            offsets_c.data_ptr<int64_t>() + batch,
            sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::vector<int64_t> values_shape{total_length};
    int64_t inner = 1;
    for (int64_t j = 2; j < padded.dim(); ++j) {
        values_shape.push_back(padded.size(j));
        inner *= padded.size(j);
    }
    Tensor values = Tensor::empty(values_shape, padded.dtype(), padded.device());
    const int64_t total = total_length * inner;
    if (total == 0) {
        return values;
    }
    Tensor padded_c = padded.contiguous();
    const int64_t max_len = padded_c.size(1);
    dim3 grid = make_jagged_grid(total), block(kThreads);
#define TP_PD2J(ctype, name_)                                               \
    case DType::name_: {                                                    \
        const ctype zero_val = cast_jagged_pad_value<ctype>(0.0);           \
        padded_dense_to_jagged_kernel<ctype><<<grid, block, 0, stream>>>(   \
            total, batch, max_len, inner,                                   \
            padded_c.data_ptr<ctype>(), offsets_c.data_ptr<int64_t>(),      \
            values.data_ptr<ctype>(), zero_val);                            \
        break;                                                              \
    }
    switch (padded.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_PD2J)
        default:
            TP_THROW(TypeError,
                     "_padded_dense_to_jagged_forward: unsupported dtype");
    }
#undef TP_PD2J
    CUDA_CHECK(cudaGetLastError());
    return values;
}


TENSORPLAY_LIBRARY_IMPL(CUDA, ShapeOpsKernels) {
    m.impl("trace", trace_cuda);
    m.impl("diag_embed", diag_embed_cuda);
    m.impl("narrow", narrow_cuda);
    m.impl("split_with_sizes", split_with_sizes_cuda);
    m.impl("flip", flip_cuda);
    m.impl("roll", roll_cuda);
    m.impl("rot90", rot90_cuda);
    m.impl("broadcast_tensors", broadcast_tensors_cuda);
    m.impl("block_diag", block_diag_cuda);
    m.impl("pixel_shuffle", pixel_shuffle_cuda);
    m.impl("pixel_unshuffle", pixel_unshuffle_cuda);
    m.impl("channel_shuffle", channel_shuffle_cuda);
    m.impl("unfold", unfold_cuda);
    m.impl("unfold_backward", unfold_backward_cuda);
    m.impl("select_scatter", select_scatter_cuda);
    m.impl("slice_scatter", slice_scatter_cuda);
    m.impl("diagonal_scatter", diagonal_scatter_cuda);
    m.impl("_jagged_to_padded_dense_forward", jagged_to_padded_dense_forward_cuda);
    m.impl("_padded_dense_to_jagged_forward", padded_dense_to_jagged_forward_cuda);
}

} // namespace cuda
} // namespace tensorplay
