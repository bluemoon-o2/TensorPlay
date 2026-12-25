#include "Tensor.h"
#include "Dispatcher.h"
#include "Parallel.h"
#include "Scalar.h"
#include "TypePromotion.h"
#include "Utils.h"
#include "SparseKernels.h"
#include "Quantizer.h"
#include "backend/cpu/CopyKernelsCommon.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <type_traits>
#include <vector>

#ifdef USE_CUDA
#include "CUDARuntime.h"
#include <cuda_runtime.h>
#endif

#ifdef USE_VULKAN
#include "VulkanRuntime.h"
#include "backend/vulkan/api/Tensor.h"
#include "backend/vulkan/ops/Convert.h"
#include "backend/vulkan/ops/Copy.h"
#endif

#ifdef USE_MPS
#include "backend/mps/MPSRuntime.h"
#include "backend/mps/MPSStream.h"
#endif

namespace tensorplay {
namespace cpu {

using namespace tensorplay::parallel;

Tensor& copy_kernel(Tensor& self, const Tensor& src_in, bool non_blocking) {
    if (self.impl()->quantizer() && src_in.impl()->quantizer()) {
        TP_CHECK(self.dtype()==src_in.dtype() && self.impl()->quantizer()->qscheme()==src_in.impl()->quantizer()->qscheme(),
            "Quantized copy requires matching dtype and quantization scheme");
        self.impl()->set_quantizer(src_in.impl()->quantizer());
    }
    if (!self.device().is_cpu()) {
        throw std::runtime_error("copy_kernel (CPU) called with non-CPU destination");
    }
    // The source broadcasts to the destination's shape; a source that does
    // not is refused rather than read past its own elements.
    const Tensor src = src_in.shape() == self.shape()
        ? src_in : src_in.expand(static_cast<std::vector<int64_t>>(self.shape()));

    // of empty tensors away from memcpy/cudaMemcpyAsync.
    if (self.numel() == 0) {
        return self;
    }

    if (subByteElementPerByte(self.dtype())>1 || subByteElementPerByte(src.dtype())>1) {
        const auto strides=static_cast<std::vector<int64_t>>(self.strides());
        TP_CHECK(self.dtype()==src.dtype() && src_in.shape()==self.shape()
            && SizesAndStrides::is_non_overlapping_and_dense(self.shape(),strides)
            && static_cast<std::vector<int64_t>>(src.strides())==strides,
            "Packed quantized copy requires matching dtype, shape and dense layout");
        if (src.device().is_cpu()) {
            const int64_t pack=subByteElementPerByte(self.dtype());
            std::memcpy(self.data_ptr(),src.data_ptr(),static_cast<size_t>((self.numel()+pack-1)/pack));
            return self;
        }
    }

    if (src.device().is_cuda()) {
#ifdef USE_CUDA
        cuda::CUDAGuard device_guard(src.device());
        auto stream = cuda::getCurrentCUDAStream(static_cast<int>(src.device().index()));

        Tensor src_ready = src;
        // Row-major contiguity (not is_contiguous(), which channels-last
        // tensors also report): flat cudaMemcpy only applies to canonical
        // row-major layouts.
        const auto cuda_rm_strides = SizesAndStrides::compute_contiguous_strides(
            static_cast<std::vector<int64_t>>(src.shape()));
        const bool src_row_major =
            static_cast<std::vector<int64_t>>(src.strides()) == cuda_rm_strides;
        if (subByteElementPerByte(self.dtype())==1 && (!src_row_major || src.dtype() != self.dtype())) {
            src_ready = Tensor(static_cast<std::vector<int64_t>>(src.shape()), self.dtype(), src.device());
            src_ready.copy_(src);
        }

        const int64_t pack=subByteElementPerByte(self.dtype());
        const size_t nbytes = ((self.numel()+pack-1)/pack) * self.itemsize();
        const auto self_rm_strides = SizesAndStrides::compute_contiguous_strides(
            static_cast<std::vector<int64_t>>(self.shape()));
        if (pack>1 || static_cast<std::vector<int64_t>>(self.strides()) == self_rm_strides) {
            cuda::checkCuda(cudaMemcpyAsync(self.data_ptr(), src_ready.data_ptr(), nbytes,
                                            cudaMemcpyDeviceToHost, stream.stream()),
                            "cudaMemcpyAsync (D2H)");
            if (non_blocking && self.is_pinned()) {
                cuda::recordPinnedStream(
                    self.unsafeGetTensorImpl()->storage().data(), stream);
            } else {
                // Ordinary CPU storage may be consumed immediately after
                // copy_ returns, so the host-visible result must be complete.
                stream.synchronize();
            }
        } else {
            Tensor host_contiguous(static_cast<std::vector<int64_t>>(self.shape()),
                                   self.dtype(), Device(DeviceType::CPU));
            cuda::checkCuda(cudaMemcpyAsync(host_contiguous.data_ptr(), src_ready.data_ptr(), nbytes,
                                            cudaMemcpyDeviceToHost, stream.stream()),
                            "cudaMemcpyAsync (D2H staging)");
            stream.synchronize();
            self.copy_(host_contiguous);
        }
        return self;
#else
        throw std::runtime_error("CUDA source but USE_CUDA not enabled");
#endif
    }

#ifdef USE_VULKAN
    if (src.device().is_vulkan()) {
        // The staging path walks the payload in storage order, so a source
        // whose strides reorder that walk is materialized first.
        Tensor src_dense =
            tensorplay::vulkan::ops::dense_payload_of_view(src);
        tensorplay::vulkan::api::vTensor v_src =
            tensorplay::vulkan::ops::convert(src_dense);
        tensorplay::vulkan::ops::transfer_vulkan_to_cpu_impl(v_src, self);
        return self;
    }
#endif

#ifdef USE_MPS
    if (src.device().is_mps()) {
        // The MPS allocator uses shared (unified) memory, so the source's
        // data_ptr() is host-visible.  Synchronize the MPS stream first so a
        // still-in-flight GPU write to the source is visible before the CPU
        // reads it, then run the same strided/dtype-converting walk as the
        // CPU-to-CPU path.
        mps::MPSGuard device_guard(src.device());
        mps::getCurrentMPSStream()->synchronize(mps::SyncType::COMMIT_AND_WAIT);

        if (self.dtype() == src.dtype() && self.is_contiguous() &&
            src.is_contiguous()) {
            std::memcpy(self.data_ptr(), src.data_ptr(),
                        static_cast<size_t>(self.numel()) * self.itemsize());
            return self;
        }
        if (!copy_mps_float(self, src) &&
            !copy_mps_signed_int(self, src) &&
            !copy_mps_unsigned_int(self, src) &&
            !copy_mps_fp8(self, src) &&
            !copy_mps_complex(self, src)) {
            throw std::runtime_error("Unsupported dtype in dispatch");
        }
        return self;
    }
#endif

    // A copy out of the out-of-tree device is the device backend's to do:
    // only its copy kernel knows how to read its memory.
    if (src.device().is_privateuse1()) {
        return DispatchStub<Tensor&, Tensor&, const Tensor&, bool>::call(
            "copy_", DispatchKey::PrivateUse1, self, src, non_blocking);
    }

    if (!src.device().is_cpu()) {
        throw std::runtime_error("copy_kernel only supports CPU, CUDA, Vulkan, MPS or "
                                 "out-of-tree device source");
    }

    if (self.dtype() == src.dtype() && self.dim() == 2 && self.numel() >= 60 * 60 &&
        self.shape() == src.shape()) {
        const int64_t rows = self.size(0);
        const int64_t cols = self.size(1);
        const auto dst_strides = static_cast<std::vector<int64_t>>(self.strides());
        const auto src_strides = static_cast<std::vector<int64_t>>(src.strides());
        if (dst_strides.size() == 2 && src_strides.size() == 2 &&
            dst_strides[0] == cols && dst_strides[1] == 1 &&
            src_strides[0] == 1 && src_strides[1] == rows) {
            dispatch_dtype(self.dtype(), [&](auto tag) {
                using T = typename decltype(tag)::type;
                transpose_copy_tiled(self.data_ptr<T>(), src.data_ptr<T>(), rows, cols);
            });
            return self;
        }
    }

    if (!copy_cpu_float(self, src) &&
        !copy_cpu_signed_int(self, src) &&
        !copy_cpu_unsigned_int(self, src) &&
        !copy_cpu_fp8(self, src) &&
        !copy_cpu_complex(self, src)) {
        throw std::runtime_error("Unsupported dtype in dispatch");
    }

    return self;
}



Tensor masked_select_cpu(const Tensor& self, const Tensor& mask) {
    // 1. Broadcast shapes
    std::vector<int64_t> broadcast_shape = broadcast_shapes(static_cast<std::vector<int64_t>>(self.shape()), static_cast<std::vector<int64_t>>(mask.shape()));
    
    Tensor self_expanded = self.expand(broadcast_shape);
    Tensor mask_expanded = mask.expand(broadcast_shape);
    
    // 2. Make contiguous for simple iteration
    Tensor self_contig = self_expanded.contiguous();
    Tensor mask_contig = mask_expanded.contiguous();
    
    int64_t numel = self_contig.numel();
    const uint8_t* mask_ptr = nullptr;
    
    // Handle mask dtype
    if (mask_contig.dtype() == DType::Bool || mask_contig.dtype() == DType::UInt8) {
        mask_ptr = mask_contig.data_ptr<uint8_t>();
    } else {
        TP_THROW(TypeError, "masked_select: mask must be Bool or Byte");
    }
    
    // 3. Count true elements
    int64_t true_count = 0;
    for (int64_t i = 0; i < numel; ++i) {
        if (mask_ptr[i]) true_count++;
    }
    
    // 4. Allocate result
    Tensor result = Tensor::empty({true_count}, self.dtype(), self.device());
    
    // 5. Fill result
    dispatch_dtype(self.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const T* src = self_contig.data_ptr<T>();
        T* dst = result.data_ptr<T>();
        
        int64_t idx = 0;
        for (int64_t i = 0; i < numel; ++i) {
            if (mask_ptr[i]) {
                dst[idx++] = src[i];
            }
        }
    });
    
    return result;
}

namespace {

// Element count targeted per parallel chunk in the copy/accumulate loops. Each
// chunk touches roughly 16k elements (64 KB of fp32), large enough to amortize
// thread-pool dispatch while still filling every core.
constexpr int64_t kEmbeddingGrainElements = 16384;

inline int64_t embedding_grain_indices(int64_t row_size) {
  return std::max<int64_t>(1, kEmbeddingGrainElements / std::max<int64_t>(row_size, 1));
}

// Work threshold (in elements) above which the dense backward switches from a
// single-threaded accumulation to the sorted-segment parallel path.
constexpr int64_t kEmbeddingSortedBackwardElements = 1 << 18;

template <typename T>
void embedding_renorm_rows(
        Tensor& weight, const Tensor& indices, double max_norm,
        double norm_type) {
    const Tensor indices_contiguous = indices.contiguous();
    const int64_t rows = weight.size(0);
    const int64_t columns = weight.size(1);
    const int64_t row_stride = weight.stride(0);
    const int64_t column_stride = weight.stride(1);
    T* const data = weight.data_ptr<T>();
    std::vector<uint8_t> seen(static_cast<size_t>(rows), 0);
    std::vector<int64_t> selected_rows;
    selected_rows.reserve(static_cast<size_t>(indices.numel()));

    auto renorm_row = [&](int64_t row) {
        if (seen[static_cast<size_t>(row)] != 0) return;
        seen[static_cast<size_t>(row)] = 1;
        T* const row_data = data + row * row_stride;

        double norm = 0.0;
        if (std::isinf(norm_type)) {
            for (int64_t column = 0; column < columns; ++column) {
                norm = std::max(
                    norm,
                    std::abs(static_cast<double>(row_data[column * column_stride])));
            }
        } else {
            double sum = 0.0;
            for (int64_t column = 0; column < columns; ++column) {
                const double value = static_cast<double>(
                    row_data[column * column_stride]);
                sum += std::pow(std::abs(value), norm_type);
            }
            norm = std::pow(sum, 1.0 / norm_type);
        }

        if (norm > max_norm) {
            const double scale = max_norm / (norm + 1e-7);
            for (int64_t column = 0; column < columns; ++column) {
                const int64_t offset = column * column_stride;
                row_data[offset] = static_cast<T>(
                    static_cast<double>(row_data[offset]) * scale);
            }
        }
    };

    if (indices.dtype() == DType::Int64) {
        const int64_t* const index_data = indices_contiguous.data_ptr<int64_t>();
        for (int64_t i = 0; i < indices.numel(); ++i) {
            int64_t row = index_data[i];
            if (row < 0 || row >= rows) {
                TP_THROW(IndexError, "embedding_renorm_: index out of range");
            }
            selected_rows.push_back(row);
        }
    } else {
        const int32_t* const index_data = indices_contiguous.data_ptr<int32_t>();
        for (int64_t i = 0; i < indices.numel(); ++i) {
            int64_t row = static_cast<int64_t>(index_data[i]);
            if (row < 0 || row >= rows) {
                TP_THROW(IndexError, "embedding_renorm_: index out of range");
            }
            selected_rows.push_back(row);
        }
    }
    for (const int64_t row : selected_rows) renorm_row(row);
}

} // namespace

Tensor& embedding_renorm_cpu(
        Tensor& weight, const Tensor& indices, double max_norm,
        double norm_type) {
    if (weight.device().type() != DeviceType::CPU ||
        indices.device().type() != DeviceType::CPU) {
        TP_THROW(RuntimeError, "embedding_renorm_: CPU tensors are required");
    }
    if (weight.device() != indices.device()) {
        TP_THROW(RuntimeError,
                 "embedding_renorm_: weight and indices must be on the same device");
    }
    if (weight.dim() != 2) {
        TP_THROW(RuntimeError, "embedding_renorm_: weight must be 2-D");
    }
    if (indices.dtype() != DType::Int64 && indices.dtype() != DType::Int32) {
        TP_THROW(TypeError, "embedding_renorm_: indices must be Int64 or Int32");
    }
    if (!(max_norm > 0.0)) {
        TP_THROW(ValueError, "embedding_renorm_: max_norm must be positive");
    }
    if (!(norm_type > 0.0)) {
        TP_THROW(ValueError, "embedding_renorm_: norm_type must be positive");
    }

    switch (weight.dtype()) {
#define RENORM_CASE(ctype, name) \
        case DType::name: \
            embedding_renorm_rows<ctype>(weight, indices, max_norm, norm_type); \
            return weight;
        RENORM_CASE(float, Float32)
        RENORM_CASE(double, Float64)
        RENORM_CASE(Half, Float16)
        RENORM_CASE(BFloat16, BFloat16)
#undef RENORM_CASE
        default:
            TP_THROW(TypeError, "embedding_renorm_: weight must have a floating dtype");
    }
}

Tensor embedding_cpu(const Tensor& weight, const Tensor& indices, int64_t padding_idx, bool scale_grad_by_freq, bool sparse) {
    (void)padding_idx;
    (void)scale_grad_by_freq;
    (void)sparse;
    // 1. Check inputs
    if (indices.dtype() != DType::Int64 && indices.dtype() != DType::Int32) {
        TP_THROW(TypeError, "embedding: indices must be Int64 or Int32");
    }

    // 2. Calculate output shape
    // Output shape = indices.shape + weight.shape[1:]
    std::vector<int64_t> out_shape = static_cast<std::vector<int64_t>>(indices.shape());
    std::vector<int64_t> weight_shape = static_cast<std::vector<int64_t>>(weight.shape());

    if (weight.dim() == 0) {
        TP_THROW(RuntimeError, "embedding: weight must be at least 1-dim");
    }

    for (size_t i = 1; i < weight_shape.size(); ++i) {
        out_shape.push_back(weight_shape[i]);
    }

    // 3. Allocate output
    Tensor output = Tensor::empty(out_shape, weight.dtype(), weight.device());

    // 4. Copy data
    int64_t num_indices = indices.numel();
    int64_t row_size = 1;
    for (size_t i = 1; i < weight_shape.size(); ++i) row_size *= weight_shape[i];
    int64_t weight_size_0 = weight.size(0);
    if (num_indices == 0 || row_size == 0) return output;

    Tensor indices_contig = indices.contiguous();
    Tensor weight_contig = weight.contiguous();

    // Validate every lookup before the copy pass so the parallel region stays
    // exception-free. Negative indices wrap around from the end of the table.
    bool out_of_range = false;
    if (indices.dtype() == DType::Int64) {
        const int64_t* idx_data = indices_contig.data_ptr<int64_t>();
        parallel_for(0, num_indices, 32768, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                int64_t idx = idx_data[i];
                if (idx < 0) idx += weight_size_0;
                if (idx < 0 || idx >= weight_size_0) out_of_range = true;
            }
        });
    } else {
        const int32_t* idx_data = indices_contig.data_ptr<int32_t>();
        parallel_for(0, num_indices, 32768, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                int64_t idx = static_cast<int64_t>(idx_data[i]);
                if (idx < 0) idx += weight_size_0;
                if (idx < 0 || idx >= weight_size_0) out_of_range = true;
            }
        });
    }
    if (out_of_range) {
        TP_THROW(IndexError, "embedding: index out of range");
    }

    dispatch_dtype(weight.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const T* weight_data = weight_contig.data_ptr<T>();
        T* out_data = output.data_ptr<T>();
        const int64_t grain = embedding_grain_indices(row_size);

        if (indices.dtype() == DType::Int64) {
            const int64_t* idx_data = indices_contig.data_ptr<int64_t>();
            parallel_for(0, num_indices, grain, [&](int64_t begin, int64_t end) {
                for (int64_t i = begin; i < end; ++i) {
                    int64_t idx = idx_data[i];
                    if (idx < 0) idx += weight_size_0;
                    std::memcpy(out_data + i * row_size,
                                weight_data + idx * row_size,
                                row_size * sizeof(T));
                }
            });
        } else { // Int32
            const int32_t* idx_data = indices_contig.data_ptr<int32_t>();
            parallel_for(0, num_indices, grain, [&](int64_t begin, int64_t end) {
                for (int64_t i = begin; i < end; ++i) {
                    int64_t idx = static_cast<int64_t>(idx_data[i]);
                    if (idx < 0) idx += weight_size_0;
                    std::memcpy(out_data + i * row_size,
                                weight_data + idx * row_size,
                                row_size * sizeof(T));
                }
            });
        }
    });

    return output;
}

Tensor embedding_dense_backward_cpu(const Tensor& grad_output, const Tensor& indices, int64_t num_weights, int64_t padding_idx, bool scale_grad_by_freq) {
    // 1. Check inputs
    if (indices.dtype() != DType::Int64 && indices.dtype() != DType::Int32) {
        TP_THROW(TypeError, "embedding_dense_backward: indices must be Int64 or Int32");
    }

    // 2. Allocate grad_weight
    std::vector<int64_t> grad_weight_shape;
    grad_weight_shape.push_back(num_weights);
    int64_t weight_dims = grad_output.dim() - indices.dim();
    for (int i = 0; i < weight_dims; ++i) {
        grad_weight_shape.push_back(grad_output.size(indices.dim() + i));
    }

    Tensor grad_weight = Tensor::zeros(grad_weight_shape, grad_output.dtype(), grad_output.device());

    // 3. Accumulate gradients
    int64_t num_indices = indices.numel();
    int64_t grad_numel = grad_output.numel();
    int64_t row_size = num_indices > 0 ? grad_numel / num_indices : 0;

    if (num_indices == 0) return grad_weight;

    Tensor indices_contig = indices.contiguous();
    Tensor grad_output_contig = grad_output.contiguous();

    dispatch_dtype(grad_output.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        if constexpr (is_float8_v<T>) {
            TP_THROW(TypeError, "embedding_dense_backward: grad_output dtype is not supported");
        } else if constexpr (std::is_same_v<T, bool>) {
            TP_THROW(RuntimeError, "embedding_dense_backward: grad_output cannot be Bool");
        } else {
            const T* grad_data = grad_output_contig.data_ptr<T>();
            T* weight_grad_data = grad_weight.data_ptr<T>();

            const bool large = num_indices * row_size >= kEmbeddingSortedBackwardElements;
            if (large || scale_grad_by_freq) {
                // Sorted-segment accumulation: sorting (value, original lookup
                // position) pairs groups every duplicate index into one
                // contiguous run, so each weight row is written by exactly one
                // thread -- no write conflicts, and the per-row occurrence
                // count needed by scale_grad_by_freq falls out of the run
                // length for free. Rows absent from the lookup batch stay at
                // their zero initialization.
                std::vector<std::pair<int64_t, int64_t>> sorted(
                    static_cast<size_t>(num_indices));
                bool out_of_range = false;
                if (indices.dtype() == DType::Int64) {
                    const int64_t* idx_data = indices_contig.data_ptr<int64_t>();
                    parallel_for(0, num_indices, 32768, [&](int64_t begin, int64_t end) {
                        for (int64_t i = begin; i < end; ++i) {
                            int64_t idx = idx_data[i];
                            if (idx == padding_idx) {
                                sorted[i] = {-1, i};
                                continue;
                            }
                            if (idx < 0) idx += num_weights;
                            if (idx < 0 || idx >= num_weights) out_of_range = true;
                            sorted[i] = {idx, i};
                        }
                    });
                } else { // Int32
                    const int32_t* idx_data = indices_contig.data_ptr<int32_t>();
                    parallel_for(0, num_indices, 32768, [&](int64_t begin, int64_t end) {
                        for (int64_t i = begin; i < end; ++i) {
                            int64_t idx = static_cast<int64_t>(idx_data[i]);
                            if (idx == padding_idx) {
                                sorted[i] = {-1, i};
                                continue;
                            }
                            if (idx < 0) idx += num_weights;
                            if (idx < 0 || idx >= num_weights) out_of_range = true;
                            sorted[i] = {idx, i};
                        }
                    });
                }
                if (out_of_range) {
                    TP_THROW(IndexError, "embedding_dense_backward: index out of range");
                }

                // Group the lookups by weight.  A count of the weights gives
                // the place every group starts, and the lookups are placed in
                // their group in the order they came, so a group holds its
                // lookups in ascending order and the accumulation adds them
                // in that order.  A weight range too wide for the counts
                // keeps the comparison sort.
                const int threads = get_num_threads();
                std::vector<int64_t> seg_row, seg_begin, seg_end;
                std::vector<int64_t> positions;
                if (num_weights <= (1 << 20)) {
                    std::vector<int32_t> tally(
                        static_cast<size_t>(threads) *
                        static_cast<size_t>(num_weights), 0);
                    parallel_for(0, num_indices, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
                        int32_t* t = tally.data() +
                                    static_cast<size_t>(get_thread_num()) *
                                    static_cast<size_t>(num_weights);
                        for (int64_t i = begin; i < end; ++i) {
                            const int64_t w = sorted[i].first;
                            if (w >= 0) t[w] += 1;
                        }
                    });
                    std::vector<int64_t> start(
                        static_cast<size_t>(num_weights) + 1, 0);
                    int64_t running = 0;
                    for (int64_t w = 0; w < num_weights; ++w) {
                        int64_t total = 0;
                        for (int t = 0; t < threads; ++t) {
                            total += tally[static_cast<size_t>(t) *
                                              static_cast<size_t>(num_weights) +
                                          static_cast<size_t>(w)];
                        }
                        start[static_cast<size_t>(w)] = running;
                        running += total;
                    }
                    start[static_cast<size_t>(num_weights)] = running;
                    positions.assign(static_cast<size_t>(num_indices), 0);
                    std::vector<int64_t> cursor(start.begin(), start.end() - 1);
                    for (int64_t i = 0; i < num_indices; ++i) {
                        const int64_t w = sorted[i].first;
                        if (w < 0) continue;
                        positions[static_cast<size_t>(
                            cursor[static_cast<size_t>(w)]++)] = sorted[i].second;
                    }
                    for (int64_t w = 0; w < num_weights; ++w) {
                        const int64_t first = start[static_cast<size_t>(w)];
                        const int64_t last = start[static_cast<size_t>(w) + 1];
                        if (last <= first) continue;
                        seg_row.push_back(w);
                        seg_begin.push_back(first);
                        seg_end.push_back(last);
                    }
                } else {
                    std::sort(sorted.begin(), sorted.end(),
                              [](const std::pair<int64_t, int64_t>& a,
                                 const std::pair<int64_t, int64_t>& b) {
                                  return a.first < b.first;
                              });
                    // Record the [begin, end) span of every run of equal indices.
                    for (int64_t i = 0; i < num_indices;) {
                        if (sorted[i].first < 0) { ++i; continue; }
                        const int64_t w = sorted[i].first;
                        int64_t j = i + 1;
                        while (j < num_indices && sorted[j].first == w) ++j;
                        seg_row.push_back(w);
                        seg_begin.push_back(i);
                        seg_end.push_back(j);
                        i = j;
                    }
                    positions.resize(static_cast<size_t>(num_indices));
                    for (int64_t i = 0; i < num_indices; ++i)
                        positions[static_cast<size_t>(i)] = sorted[i].second;
                }

                if (!seg_row.empty()) {
                    const int64_t n_segments = static_cast<int64_t>(seg_row.size());
                    // The grain counts the segments a chunk covers, so a batch
                    // with few segments still spreads over the pool.
                    const int64_t grain = std::min<int64_t>(
                        embedding_grain_indices(row_size),
                        std::max<int64_t>(1, n_segments / (get_num_threads() * 4)));
                    parallel_for(0, n_segments, grain, [&](int64_t begin, int64_t end) {
                        for (int64_t k = begin; k < end; ++k) {
                            const int64_t w = seg_row[k];
                            const int64_t first = seg_begin[k];
                            const int64_t last = seg_end[k];
                            T* dst = weight_grad_data + w * row_size;
                            // The row is summed in a local buffer: the
                            // destination is written once instead of once per
                            // lookup, and the sum keeps the order of the
                            // lookups.
                            static thread_local std::vector<T> acc;
                            if (static_cast<int64_t>(acc.size()) != row_size) {
                                acc.resize(static_cast<size_t>(row_size));
                            }
                            const T* src = grad_data +
                                positions[static_cast<size_t>(first)] * row_size;
                            for (int64_t j = 0; j < row_size; ++j) acc[j] = src[j];
                            for (int64_t p = first + 1; p < last; ++p) {
                                const T* s = grad_data +
                                    positions[static_cast<size_t>(p)] * row_size;
                                for (int64_t j = 0; j < row_size; ++j) acc[j] += s[j];
                            }
                            for (int64_t j = 0; j < row_size; ++j) dst[j] = acc[j];
                            // The narrow floats hold a float count too, so the
                            // reciprocal is taken in single precision and
                            // rounded once when it reaches the row.
                            if constexpr (std::is_floating_point_v<T> ||
                                          std::is_same_v<T, Half> ||
                                          std::is_same_v<T, BFloat16>) {
                                if (scale_grad_by_freq) {
                                    const T inv = static_cast<T>(
                                        1.0f / static_cast<float>(last - first));
                                    for (int64_t j = 0; j < row_size; ++j) dst[j] *= inv;
                                }
                            }
                        }
                    });
                }
            } else {
                // Small-batch path: a single pass over the lookups without the
                // sort overhead. Duplicate rows accumulate in lookup order.
                if (indices.dtype() == DType::Int64) {
                    const int64_t* idx_data = indices_contig.data_ptr<int64_t>();
                    for (int64_t i = 0; i < num_indices; ++i) {
                        int64_t idx = idx_data[i];
                        if (idx == padding_idx) continue;
                        if (idx < 0) idx += num_weights;
                        if (idx < 0 || idx >= num_weights) {
                             TP_THROW(IndexError, "embedding_dense_backward: index out of range");
                        }

                        // Add row: weight_grad[idx] += grad[i]
                        T* dst_row = weight_grad_data + idx * row_size;
                        const T* src_row = grad_data + i * row_size;
                        for (int64_t j = 0; j < row_size; ++j) {
                            dst_row[j] += src_row[j];
                        }
                    }
                } else { // Int32
                     const int32_t* idx_data = indices_contig.data_ptr<int32_t>();
                    for (int64_t i = 0; i < num_indices; ++i) {
                        int64_t idx = static_cast<int64_t>(idx_data[i]);
                        if (idx == padding_idx) continue;
                        if (idx < 0) idx += num_weights;
                        if (idx < 0 || idx >= num_weights) {
                             TP_THROW(IndexError, "embedding_dense_backward: index out of range");
                        }

                        // Add row
                        T* dst_row = weight_grad_data + idx * row_size;
                        const T* src_row = grad_data + i * row_size;
                        for (int64_t j = 0; j < row_size; ++j) {
                            dst_row[j] += src_row[j];
                        }
                    }
                }
            }
        }
    });

    return grad_weight;
}

Tensor embedding_backward_cpu(const Tensor& grad_output, const Tensor& indices,
                              int64_t num_weights, int64_t padding_idx,
                              bool scale_grad_by_freq, bool sparse) {
    if (sparse) {
        return embedding_sparse_backward_cpu(grad_output, indices, num_weights,
                                             padding_idx, scale_grad_by_freq);
    }
    return embedding_dense_backward_cpu(grad_output, indices, num_weights,
                                       padding_idx, scale_grad_by_freq);
}

// Dense-entry operations: factories whose inputs are dense tensors and ops
// that only ever see dense self dispatch under the dense backend key. Ops
// whose self is a sparse tensor register in the Sparse block below.
TENSORPLAY_LIBRARY_IMPL(CPU, CopyKernels) {
    m.impl("masked_select", masked_select_cpu);
    m.impl("copy_", copy_kernel);
    m.impl("sparse_coo_tensor", sparse_coo_tensor_cpu);
    // to_dense is the identity on dense self and the COO/CSR expansion on
    // sparse self, so it registers under both backends.
    m.impl("to_dense", to_dense_sparse_cpu);
    m.impl("to_sparse", to_sparse_coo_cpu);
    m.impl("to_sparse_csr", to_sparse_csr_cpu);
    m.impl("spdiags", spdiags_cpu);
    m.impl("_spdiags", spdiags_cpu);
    m.impl("embedding", embedding_cpu);
    m.impl("embedding_renorm_", embedding_renorm_cpu);
    m.impl("embedding_dense_backward", embedding_dense_backward_cpu);
    m.impl("embedding_sparse_backward", embedding_sparse_backward_cpu);
    m.impl("embedding_backward", embedding_backward_cpu);
}

TENSORPLAY_LIBRARY_IMPL(SparseCPU, CopySparseKernels) {
    m.impl("sparse_mask", sparse_mask_cpu);
    m.impl("to_dense", to_dense_sparse_cpu);
    m.impl("_nnz", sparse_nnz_cpu);
    // The COO conversion accepts sparse self as well as dense self, so it
    // registers under both backends and re-coalesces when given a layout
    // that is already sparse.
    m.impl("to_sparse", to_sparse_coo_cpu);
    m.impl("to_sparse_csr", to_sparse_csr_cpu);
    m.impl("sparse_mm", sparse_mm_cpu);
    m.impl("_sparse_addmm", _sparse_addmm_cpu);
    m.impl("smm", smm_cpu);
    m.impl("sparse_sum", sparse_sum_cpu);
    m.impl("sparse_add", sparse_add_cpu);
    m.impl("sparse_mul", sparse_mul_cpu);
    m.impl("mul.Scalar", sparse_mul_scalar_cpu);
    m.impl("_sparse_sum", _sparse_sum_cpu);
    m.impl("_sparse_sum.dtype", _sparse_sum_dtype_cpu);
    m.impl("_sparse_sum.dim", _sparse_sum_dim_cpu_2);
    m.impl("_sparse_sum.dim_dtype", _sparse_sum_dim_dtype_cpu);
    m.impl("_sparse_sum_backward", _sparse_sum_backward_cpu);
    m.impl("native_norm", native_norm_cpu);
    m.impl("native_norm.ScalarOpt_dim_dtype", native_norm_dim_cpu);
}

} // namespace cpu
} // namespace tensorplay
