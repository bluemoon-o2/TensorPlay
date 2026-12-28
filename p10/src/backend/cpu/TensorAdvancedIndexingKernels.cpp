#include "QuantTensorOperators.h"
// Advanced index selection operators - CPU kernels.
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#define TENSORPLAY_INDEXING_SKIP_TENSOR_MEMBERS
#include "TensorIndexing.h"
#undef TENSORPLAY_INDEXING_SKIP_TENSOR_MEMBERS
#include "Utils.h"
#include "Exception.h"
#include "AdvancedIndex.h"
#include "Context.h"
#include "IndexKernelUtils.h"
#include "Parallel.h"

#include <array>
#include <atomic>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <cstdint>
#include <optional>
#include <vector>

namespace tensorplay {
namespace cpu {

namespace {

inline int64_t wrap_dim(int64_t dim, int64_t ndim) {
    const int64_t min = -ndim;
    const int64_t max = ndim - 1;
    if (dim < min || dim > max) {
        TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
                 min, ", ", max, "], but got ", dim, ")");
    }
    return dim < 0 ? dim + ndim : dim;
}

// take_along_dim is a gather over the broadcast operands, on any device, and
// it is differentiated through that gather.
Tensor take_along_dim_composite(const Tensor& self, const Tensor& indices, std::optional<int64_t> dim) {
    if (indices.dtype() != DType::Int64) {
        TP_THROW(TypeError, "take_along_dim: expected indices to have dtype Int64");
    }
    if (self.device() != indices.device()) {
        TP_THROW(DeviceMismatchError,
                 "take_along_dim: self and indices must be on the same device");
    }
    if (!dim.has_value()) {
        Tensor flat = self.view({-1});
        Tensor idx = indices.view({-1});
        return flat.gather(0, idx);
    }
    int64_t nd = self.dim();
    int64_t d = wrap_dim(*dim, nd);
    if (indices.dim() != nd) {
        TP_THROW(RuntimeError, "take_along_dim: indices must have the same number of dimensions as input");
    }
    // Broadcast both operands over every axis except d; along d only the
    // index extent matters (that is the gather length).
    std::vector<int64_t> target(nd);
    for (int64_t i = 0; i < nd; ++i) {
        if (i == d) { target[i] = indices.size(i); continue; }
        int64_t a = self.size(i), b = indices.size(i);
        if (a != b && a != 1 && b != 1) {
            TP_THROW(RuntimeError, "take_along_dim: input and indices must match on non-selected dimensions");
        }
        target[i] = std::max(a, b);
    }
    std::vector<int64_t> idx_target = target;
    std::vector<int64_t> self_target = target;
    self_target[d] = self.size(d);
    // The index wrap is elementwise, so it commutes with the broadcast: doing
    // it before the expand keeps the cost proportional to the index rather
    // than to the expanded result, and leaves the broadcast a view.
    Tensor idx_r = indices.remainder(Scalar(self.size(d)));
    Tensor idx_b = idx_r.expand(idx_target);
    Tensor self_b = self.expand(self_target).contiguous();
    return self_b.gather(d, idx_b);
}

// Index dimensions are represented by zero strides on the source view;
// each index tensor contributes its byte offset inside the iterator kernel.
Tensor index_cpu(const Tensor& self,
                 const std::vector<std::optional<Tensor>>& indices) {
    if (isQuantizedType(self.dtype())) { quantized::q_scale(self); return quantized::with_quantizer(index_cpu(quantized::storage_view(self), indices), self); }

    // When every dimension carries a 1-D integer index of the same length the
    // result is one gathered element per row: offsets are the row's index
    // values dotted with the source strides, so broadcast preparation and the
    // iterator are both unnecessary.
    {
        const int64_t nd = self.dim();
        if (nd > 0 && static_cast<int64_t>(indices.size()) == nd &&
            self.is_contiguous()) {
            int64_t len = -1;
            bool usable = true;
            for (const auto& maybe : indices) {
                if (!maybe.has_value() || !maybe->defined()) { usable = false; break; }
                const Tensor& index = *maybe;
                if (index.dim() != 1 || !index.is_contiguous() ||
                    (index.dtype() != DType::Int64 &&
                     index.dtype() != DType::Int32)) {
                    usable = false;
                    break;
                }
                if (len < 0) len = index.size(0);
                else if (index.size(0) != len) { usable = false; break; }
            }
            if (usable && len > 0) {
                std::vector<int64_t> src_strides(static_cast<size_t>(nd));
                std::vector<const void*> index_data(static_cast<size_t>(nd));
                std::vector<bool> index_i64(static_cast<size_t>(nd));
                for (int64_t d = 0; d < nd; ++d) {
                    src_strides[d] = self.stride(d);
                    index_data[d] = indices[d]->data_ptr();
                    index_i64[d] = indices[d]->dtype() == DType::Int64;
                }
                Tensor out = Tensor::empty({len}, self.dtype(), self.device());
                const char* src = static_cast<const char*>(self.data_ptr());
                char* dst = static_cast<char*>(out.data_ptr());
                const size_t cell = self.itemsize();
                auto gather_rows = [&](int64_t begin, int64_t end) {
                    for (int64_t i = begin; i < end; ++i) {
                        int64_t offset = 0;
                        for (int64_t d = 0; d < nd; ++d) {
                            const int64_t value = index_i64[d]
                                ? static_cast<const int64_t*>(index_data[d])[i]
                                : static_cast<const int32_t*>(index_data[d])[i];
                            offset += value * src_strides[d];
                        }
                        std::memcpy(dst + i * cell, src + offset * cell, cell);
                    }
                };
                auto gather_typed = [&]<typename cell_t>() {
                    cell_t* typed_dst = reinterpret_cast<cell_t*>(dst);
                    const cell_t* typed_src = reinterpret_cast<const cell_t*>(src);
                    auto rows = [&](int64_t begin, int64_t end) {
                        for (int64_t i = begin; i < end; ++i) {
                            int64_t offset = 0;
                            for (int64_t d = 0; d < nd; ++d) {
                                const int64_t value = index_i64[d]
                                    ? static_cast<const int64_t*>(index_data[d])[i]
                                    : static_cast<const int32_t*>(index_data[d])[i];
                                offset += value * src_strides[d];
                            }
                            typed_dst[i] = typed_src[offset];
                        }
                    };
                    if (len > parallel::GRAIN_SIZE) {
                        parallel::parallel_for(0, len, parallel::GRAIN_SIZE, rows);
                    } else {
                        rows(0, len);
                    }
                };
                switch (cell) {
                    case 1: gather_typed.operator()<uint8_t>(); break;
                    case 2: gather_typed.operator()<uint16_t>(); break;
                    case 4: gather_typed.operator()<uint32_t>(); break;
                    case 8: gather_typed.operator()<uint64_t>(); break;
                    case 16: gather_typed.operator()<std::array<uint64_t, 2>>(); break;
                    default:
                        if (len > parallel::GRAIN_SIZE) {
                            parallel::parallel_for(0, len, parallel::GRAIN_SIZE,
                                                   gather_rows);
                        } else {
                            gather_rows(0, len);
                        }
                        break;
                }
                return out;
            }
        }
    }

    // Fast path for a single 1-D integer index along dim 0 on a contiguous tensor.
    if (self.dim() >= 1 && self.is_contiguous() && self.numel() > 0 &&
        indices.size() >= 1 && indices[0].has_value() && indices[0]->defined()) {
        bool only_dim0 = true;
        for (size_t i = 1; i < indices.size(); ++i) {
            if (indices[i].has_value() && indices[i]->defined()) {
                only_dim0 = false;
                break;
            }
        }
        const Tensor& idx = *indices[0];
        if (only_dim0 && idx.dim() == 1 &&
            (idx.dtype() == DType::Int64 || idx.dtype() == DType::Int32)) {
            const int64_t n_idx = idx.size(0);
            std::vector<int64_t> out_shape =
                static_cast<std::vector<int64_t>>(self.shape());
            out_shape[0] = n_idx;
            Tensor out = Tensor::empty(out_shape, self.dtype(), self.device());
            if (n_idx == 0) return out;
            const int64_t dim_size = self.size(0);
            const int64_t idx_stride = idx.stride(0);
            std::vector<int64_t> norm_idx(static_cast<size_t>(n_idx));
            if (idx.dtype() == DType::Int64) {
                const int64_t* ip = idx.data_ptr<int64_t>();
                for (int64_t k = 0; k < n_idx; ++k) {
                    int64_t v = ip[k * idx_stride];
                    if (v < 0) v += dim_size;
                    TP_CHECK_INDEX(v >= 0 && v < dim_size,
                                   "index ", ip[k * idx_stride],
                                   " is out of bounds for dimension 0 with size ",
                                   dim_size);
                    norm_idx[static_cast<size_t>(k)] = v;
                }
            } else {
                const int32_t* ip = idx.data_ptr<int32_t>();
                for (int64_t k = 0; k < n_idx; ++k) {
                    int64_t v = static_cast<int64_t>(ip[k * idx_stride]);
                    if (v < 0) v += dim_size;
                    TP_CHECK_INDEX(v >= 0 && v < dim_size,
                                   "index ", ip[k * idx_stride],
                                   " is out of bounds for dimension 0 with size ",
                                   dim_size);
                    norm_idx[static_cast<size_t>(k)] = v;
                }
            }
            const int64_t inner = (self.dim() == 1) ? 1 : self.stride(0);
            const size_t row_bytes = static_cast<size_t>(inner) * self.itemsize();
            const char* src = static_cast<const char*>(self.data_ptr());
            char* dst = static_cast<char*>(out.data_ptr());
            const int64_t* nip = norm_idx.data();
            auto copy_rows = [&](int64_t begin, int64_t end) {
                for (int64_t k = begin; k < end; ++k) {
                    std::memcpy(dst + static_cast<size_t>(k) * row_bytes,
                                src + static_cast<size_t>(nip[k]) * row_bytes,
                                row_bytes);
                }
            };
            const int64_t total_bytes = n_idx * static_cast<int64_t>(row_bytes);
            if (total_bytes >= 262144 && n_idx >= 64) {
                const int64_t grain = std::max<int64_t>(
                    1, 32768 / std::max<int64_t>(1, static_cast<int64_t>(row_bytes)));
                parallel::parallel_for(0, n_idx, grain, copy_rows);
            } else {
                copy_rows(0, n_idx);
            }
            return out;
        }
    }

    indexing::native::AdvancedIndex info(self, indices);
    Tensor output;
    TensorIteratorConfig config;
    config.set_check_mem_overlap(false).check_all_same_dtype(false)
        .add_output(output).add_const_input(info.source);
    for (const auto& index : info.indices) config.add_const_input(index);
    config.declare_static_dtype_and_device(info.source.dtype(), info.source.device());
    auto iter = config.build();
    // The copy of one element is typed: a load and a store, and not a call
    // with a length that is only known at run time.
#define TP_INDEX_CASE(ctype, name) \
    case DType::name: \
        cpu_index_kernel(iter, info.indexed_sizes, info.indexed_strides, \
            [](char* dst, char* src, int64_t offset) { \
                *reinterpret_cast<ctype*>(dst) = \
                    *reinterpret_cast<const ctype*>(src + offset); \
            }); \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_INDEX_CASE)
        TENSORPLAY_FORALL_COMPLEX_TYPES(TP_INDEX_CASE)
        default: TP_THROW(TypeError, "index: unsupported dtype");
    }
#undef TP_INDEX_CASE
    return iter.output();
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
void add_row_f32_avx2(float* __restrict__ dst, const float* __restrict__ src,
                      int64_t len) {
    int64_t c = 0;
    for (; c + 16 <= len; c += 16) {
        _mm256_storeu_ps(
            dst + c, _mm256_add_ps(_mm256_loadu_ps(dst + c), _mm256_loadu_ps(src + c)));
        _mm256_storeu_ps(
            dst + c + 8,
            _mm256_add_ps(_mm256_loadu_ps(dst + c + 8), _mm256_loadu_ps(src + c + 8)));
    }
    for (; c + 8 <= len; c += 8) {
        _mm256_storeu_ps(
            dst + c, _mm256_add_ps(_mm256_loadu_ps(dst + c), _mm256_loadu_ps(src + c)));
    }
    for (; c < len; ++c) dst[c] += src[c];
}

inline bool idx_avx2_ok() {
    static const bool ok =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}
#endif

inline bool is_single_dim0_int_index(
    const std::vector<std::optional<Tensor>>& indices) {
    if (indices.empty() || !indices[0].has_value() || !indices[0]->defined()) {
        return false;
    }
    for (size_t i = 1; i < indices.size(); ++i) {
        if (indices[i].has_value() && indices[i]->defined()) return false;
    }
    const Tensor& idx = *indices[0];
    return idx.dim() == 1 &&
           (idx.dtype() == DType::Int64 || idx.dtype() == DType::Int32);
}

inline std::vector<int64_t> normalize_dim0_indices(
    const Tensor& idx, int64_t dim_size) {
    const int64_t n = idx.size(0);
    const int64_t stride = idx.stride(0);
    std::vector<int64_t> out(static_cast<size_t>(n));
    if (idx.dtype() == DType::Int64) {
        const int64_t* p = idx.data_ptr<int64_t>();
        for (int64_t k = 0; k < n; ++k) {
            int64_t v = p[k * stride];
            if (v < 0) v += dim_size;
            TP_CHECK_INDEX(v >= 0 && v < dim_size,
                           "index ", p[k * stride],
                           " is out of bounds for dimension 0 with size ",
                           dim_size);
            out[static_cast<size_t>(k)] = v;
        }
    } else {
        const int32_t* p = idx.data_ptr<int32_t>();
        for (int64_t k = 0; k < n; ++k) {
            int64_t v = static_cast<int64_t>(p[k * stride]);
            if (v < 0) v += dim_size;
            TP_CHECK_INDEX(v >= 0 && v < dim_size,
                           "index ", p[k * stride],
                           " is out of bounds for dimension 0 with size ",
                           dim_size);
            out[static_cast<size_t>(k)] = v;
        }
    }
    return out;
}

inline bool trailing_dims_contiguous(const Tensor& t) {
    const int64_t nd = t.dim();
    if (nd <= 1) return true;
    int64_t expected = 1;
    for (int64_t d = nd - 1; d >= 1; --d) {
        if (t.size(d) != 1 && t.stride(d) != expected) return false;
        expected *= t.size(d);
    }
    return true;
}

// Fast path for 1-D integer indexing along dim 0 with accumulate=true
// (e.g. backward of self[idx]). Handles strided outer rows in `value`
// without copying and partitions wide inner slices across threads with
// zero atomics and deterministic summation order.
bool try_index_put_dim0_1d_accumulate(
    Tensor& self, const std::vector<std::optional<Tensor>>& indices,
    const Tensor& value) {
    if (!is_single_dim0_int_index(indices)) return false;
    const int64_t nd = self.dim();
    if (nd < 1 || !self.is_contiguous()) return false;
    const Tensor& idx = *indices[0];
    const int64_t n_idx = idx.size(0);
    if (value.dtype() != self.dtype() || value.dim() != nd ||
        value.size(0) != n_idx) {
        return false;
    }
    for (int64_t d = 1; d < nd; ++d) {
        if (value.size(d) != self.size(d)) return false;
    }
    if (!trailing_dims_contiguous(value) || value.stride(0) < 0) return false;
    if (n_idx == 0 || self.numel() == 0) return true;

    const std::vector<int64_t> norm_idx =
        normalize_dim0_indices(idx, self.size(0));
    const int64_t inner = (nd == 1) ? 1 : self.stride(0);
    const int64_t val_row_stride = value.stride(0);
    const int64_t total_work = n_idx * inner;

    if (self.dtype() == DType::Float32) {
        float* dst = self.data_ptr<float>();
        const float* src = value.data_ptr<float>();
        const int64_t* ip = norm_idx.data();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const bool use_avx2 = idx_avx2_ok() && inner >= 8;
#else
        const bool use_avx2 = false;
#endif
        const int64_t nthreads =
            std::max<int64_t>(1, static_cast<int64_t>(parallel::get_num_threads()));
        if (inner >= 32 && total_work >= 65536 && nthreads > 1) {
            constexpr int64_t kLanes = 16;  // 64-byte cache line
            const int64_t max_chunks = std::max<int64_t>(1, inner / kLanes);
            const int64_t nchunk = std::min<int64_t>(max_chunks, nthreads);
            const int64_t raw_run = (inner + nchunk - 1) / nchunk;
            const int64_t run =
                (nchunk > 1) ? (((raw_run + kLanes - 1) / kLanes) * kLanes) : inner;
            const int64_t actual_chunks = (inner + run - 1) / run;
            parallel::parallel_for(0, actual_chunks, 1, [&](int64_t tb, int64_t te) {
                for (int64_t task = tb; task < te; ++task) {
                    const int64_t t0 = task * run;
                    const int64_t len = std::min(t0 + run, inner) - t0;
                    for (int64_t k = 0; k < n_idx; ++k) {
                        float* dv = dst + ip[k] * inner + t0;
                        const float* sv = src + k * val_row_stride + t0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                        if (use_avx2 && len >= 8) {
                            add_row_f32_avx2(dv, sv, len);
                            continue;
                        }
#endif
                        for (int64_t c = 0; c < len; ++c) dv[c] += sv[c];
                    }
                }
            });
        } else {
            for (int64_t k = 0; k < n_idx; ++k) {
                float* dv = dst + ip[k] * inner;
                const float* sv = src + k * val_row_stride;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (use_avx2) {
                    add_row_f32_avx2(dv, sv, inner);
                    continue;
                }
#endif
                for (int64_t c = 0; c < inner; ++c) dv[c] += sv[c];
            }
        }
        return true;
    }

    auto run_generic = [&]<typename T>() {
        T* dst = self.data_ptr<T>();
        const T* src = value.data_ptr<T>();
        const int64_t* ip = norm_idx.data();
        const int64_t nthreads =
            std::max<int64_t>(1, static_cast<int64_t>(parallel::get_num_threads()));
        if (inner >= 32 && total_work >= 65536 && nthreads > 1) {
            const int64_t lanes =
                std::max<int64_t>(1, 64 / static_cast<int64_t>(sizeof(T)));
            const int64_t max_chunks = std::max<int64_t>(1, inner / lanes);
            const int64_t nchunk = std::min<int64_t>(max_chunks, nthreads);
            const int64_t raw_run = (inner + nchunk - 1) / nchunk;
            const int64_t run =
                (nchunk > 1) ? (((raw_run + lanes - 1) / lanes) * lanes) : inner;
            const int64_t actual_chunks = (inner + run - 1) / run;
            parallel::parallel_for(0, actual_chunks, 1, [&](int64_t tb, int64_t te) {
                for (int64_t task = tb; task < te; ++task) {
                    const int64_t t0 = task * run;
                    const int64_t len = std::min(t0 + run, inner) - t0;
                    for (int64_t k = 0; k < n_idx; ++k) {
                        T* dv = dst + ip[k] * inner + t0;
                        const T* sv = src + k * val_row_stride + t0;
                        for (int64_t c = 0; c < len; ++c) dv[c] += sv[c];
                    }
                }
            });
        } else {
            for (int64_t k = 0; k < n_idx; ++k) {
                T* dv = dst + ip[k] * inner;
                const T* sv = src + k * val_row_stride;
                for (int64_t c = 0; c < inner; ++c) dv[c] += sv[c];
            }
        }
    };

    switch (self.dtype()) {
        case DType::Float64: run_generic.operator()<double>(); return true;
        case DType::Float16: run_generic.operator()<Half>(); return true;
        case DType::BFloat16: run_generic.operator()<BFloat16>(); return true;
        case DType::Int64: run_generic.operator()<int64_t>(); return true;
        case DType::Int32: run_generic.operator()<int32_t>(); return true;
        case DType::Int16: run_generic.operator()<int16_t>(); return true;
        case DType::Int8: run_generic.operator()<int8_t>(); return true;
        case DType::UInt8: run_generic.operator()<uint8_t>(); return true;
        default: return false;
    }
}

}  // namespace

namespace {

void assert_no_index_overlap(const Tensor& a, const Tensor& b) {
    if (a.unsafeGetTensorImpl() == b.unsafeGetTensorImpl()) {
        TP_THROW(RuntimeError, "unsupported operation: source and destination overlap");
    }
    if (a.numel() == 0 || b.numel() == 0) return;
    if (!SizesAndStrides::is_non_overlapping_and_dense(a.shape(), a.strides()) ||
        !SizesAndStrides::is_non_overlapping_and_dense(b.shape(), b.strides())) return;
    if (!a.unsafeGetTensorImpl()->storage().is_same(b.unsafeGetTensorImpl()->storage())) return;
    const auto a_begin = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto b_begin = reinterpret_cast<uintptr_t>(b.data_ptr());
    TP_CHECK(a_begin >= b_begin + b.numel() * elementSize(b.dtype()) ||
             b_begin >= a_begin + a.numel() * elementSize(a.dtype()),
             "unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location");
}

template <typename T>
void index_put_kernel(TensorIterator& iter, const indexing::native::AdvancedIndex& info,
                      bool accumulate) {
    const bool deterministic = globalContext().deterministicAlgorithms();
    if (accumulate) {
        if constexpr (std::is_same_v<T, float>) {
            if (!deterministic && iter.numel() >= parallel::GRAIN_SIZE &&
                parallel::get_num_threads() > 1) {
                cpu_index_kernel(iter, info.indexed_sizes, info.indexed_strides,
                    [](char* dst, char* src, int64_t offset) {
                        // Feature-detect atomic_ref: toolchains whose standard
                        // library predates it fall back to a reinterpret cast
                        // of the target onto std::atomic<float>, which shares
                        // the representation the spin loop relies on.
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
                        std::atomic_ref<float> target(*reinterpret_cast<float*>(dst + offset));
#else
                        auto& target = *reinterpret_cast<std::atomic<float>*>(reinterpret_cast<float*>(dst + offset));
#endif
                        const float value = *reinterpret_cast<float*>(src);
                        float old = target.load();
                        while (!target.compare_exchange_weak(old, old + value)) {
#if defined(__x86_64__) || defined(__i386__)
                            _mm_pause();
#elif defined(__aarch64__)
                            __asm__ __volatile__("yield;" : : : "memory");
#endif
                        }
                    });
                return;
            }
        }
        cpu_index_kernel(iter, info.indexed_sizes, info.indexed_strides,
            [](char* dst, char* src, int64_t offset) {
                *reinterpret_cast<T*>(dst + offset) += *reinterpret_cast<T*>(src);
            }, true);
    } else {
        cpu_index_kernel(iter, info.indexed_sizes, info.indexed_strides,
            [](char* dst, char* src, int64_t offset) {
                *reinterpret_cast<T*>(dst + offset) = *reinterpret_cast<T*>(src);
            }, deterministic);
    }
}

} // namespace

Tensor& index_put_impl_cpu(Tensor& self,
                           const std::vector<std::optional<Tensor>>& indices,
                           const Tensor& values, bool accumulate, bool unsafe) {
    if (isQuantizedType(self.dtype())) return quantized::index_put(self, indices, values, accumulate, unsafe);

    (void)unsafe;
    TP_CHECK_INDEX(indices.size() <= static_cast<size_t>(self.dim()),
                   "too many indices for tensor of dimension ", self.dim());
    for (int64_t d = 0; d < self.dim(); ++d) {
        if (self.size(d) > 1 && self.strides()[d] == 0) {
            TP_WARN("Use of index_put_ on expanded tensors is deprecated; clone the tensor before writing");
            break;
        }
    }
    if (!accumulate) {
        if (auto mask = indexing::native::can_dispatch_to_masked_fill(
                self, indices, values)) {
            return tpx::ops::masked_fill_(self, *mask, values.item());
        }
    }
    Tensor value = values;
    if (value.device() != self.device() && value.numel() == 1 && value.dim() == 0) {
        value = value.to(self.device());
    }
    assert_no_index_overlap(self, values);
    for (const auto& index : indices) {
        if (index.has_value() && index->defined()) {
            assert_no_index_overlap(self, *index);
        }
    }
    if (accumulate && try_index_put_dim0_1d_accumulate(self, indices, value)) {
        return self;
    }
    indexing::native::AdvancedIndex info(self, indices);
    TP_CHECK(value.dtype() == self.dtype(),
             "Index put requires the source and destination dtypes match");
    const auto shape = static_cast<std::vector<int64_t>>(info.source.shape());
    TP_CHECK(value.dim() <= static_cast<int64_t>(shape.size()),
             "shape mismatch: value tensor cannot be broadcast to indexing result");
    for (int64_t d = 0; d < value.dim(); ++d) {
        const auto target_dim = shape.size() - value.dim() + d;
        TP_CHECK(value.size(d) == 1 || value.size(d) == shape[target_dim],
                 "shape mismatch: value tensor cannot be broadcast to indexing result");
    }
    TensorIteratorConfig config;
    config.set_check_mem_overlap(false).resize_outputs(false)
        .check_all_same_dtype(false).add_output(info.source).add_const_input(value);
    for (const auto& index : info.indices) config.add_const_input(index);
    auto iter = config.build();
#define TP_NATIVE_INDEX_PUT(TYPE, NAME) \
    case DType::NAME: index_put_kernel<TYPE>(iter, info, accumulate); break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_NATIVE_INDEX_PUT)
        TP_NATIVE_INDEX_PUT(Float8_e4m3fn, Float8_e4m3fn)
        TP_NATIVE_INDEX_PUT(Float8_e5m2, Float8_e5m2)
        TP_NATIVE_INDEX_PUT(Float8_e4m3fnuz, Float8_e4m3fnuz)
        TP_NATIVE_INDEX_PUT(Float8_e5m2fnuz, Float8_e5m2fnuz)
        default: TP_THROW(TypeError, "index_put: unsupported dtype");
    }
#undef TP_NATIVE_INDEX_PUT
    return self;
}

TENSORPLAY_LIBRARY_IMPL(CPU, TensorAdvancedIndexingKernels) {
    m.impl("index.Tensor", index_cpu);
    m.impl("_index_put_impl_", index_put_impl_cpu);
}

TENSORPLAY_LIBRARY_IMPL(Composite, TensorAdvancedIndexingComposites) {
    m.impl("take_along_dim", take_along_dim_composite);
}

} // namespace cpu
} // namespace tensorplay
