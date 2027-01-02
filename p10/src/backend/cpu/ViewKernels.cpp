#include "Tensor.h"
#include "GradMode.h"
#include "QuantizedViews.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "TypePromotion.h"
#include "Utils.h"
#include <vector>
#include <numeric>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cstring>
#include "Parallel.h"
#include "cpu/vec/intrinsics.h"
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace composite {
std::vector<Tensor> nested_unbind(const Tensor& self, int64_t dim);
} // namespace composite
namespace cpu {

namespace {

inline bool diagonal_mul_overflow(int64_t lhs, int64_t rhs) {
    if (lhs == 0 || rhs == 0) return false;
    if ((lhs == std::numeric_limits<int64_t>::min() && rhs == -1) ||
        (rhs == std::numeric_limits<int64_t>::min() && lhs == -1)) {
        return true;
    }
    if (lhs > 0) {
        return rhs > 0
            ? lhs > std::numeric_limits<int64_t>::max() / rhs
            : rhs < std::numeric_limits<int64_t>::min() / lhs;
    }
    return rhs > 0
        ? lhs < std::numeric_limits<int64_t>::min() / rhs
        : lhs < std::numeric_limits<int64_t>::max() / rhs;
}

inline int64_t diagonal_add_checked(int64_t lhs, int64_t rhs) {
    if ((rhs > 0 && lhs > std::numeric_limits<int64_t>::max() - rhs) ||
        (rhs < 0 && lhs < std::numeric_limits<int64_t>::min() - rhs)) {
        TP_THROW(ValueError, "diagonal storage offset overflow");
    }
    return lhs + rhs;
}

inline int64_t checked_shape_add(int64_t lhs, int64_t rhs, const char* op) {
    if (lhs < 0 || rhs < 0 ||
        lhs > std::numeric_limits<int64_t>::max() - rhs) {
        TP_THROW(ValueError, op, ": output size is too large");
    }
    return lhs + rhs;
}

Tensor view_as_real_impl(const Tensor& self) {
    if (!self.defined()) {
        TP_THROW(RuntimeError, "view_as_real: input must be defined");
    }
    if (!isComplexType(self.dtype())) {
        TP_THROW(RuntimeError,
                "view_as_real is only supported for complex tensors, but got " +
                std::string(toString(self.dtype())));
    }
    if (self.is_conj()) {
        TP_THROW(RuntimeError,
                 "view_as_real doesn't work on unresolved conjugated tensors. "
                 "To resolve the conjugate tensor so you can view it as real, use "
                 "self.resolve_conj(); however, be warned that the resulting tensor "
                 "will NOT alias the original.");
    }

    std::vector<int64_t> sizes = static_cast<std::vector<int64_t>>(self.shape());
    std::vector<int64_t> strides = self.strides();
    for (auto& stride : strides) {
        if (diagonal_mul_overflow(stride, 2)) {
            TP_THROW(RuntimeError, "view_as_real: stride overflow");
        }
        stride *= 2;
    }
    sizes.push_back(2);
    strides.push_back(1);

    const size_t offset = self.unsafeGetTensorImpl()->storage_offset();
    if (offset > std::numeric_limits<size_t>::max() / 2) {
        TP_THROW(RuntimeError, "view_as_real: storage offset overflow");
    }
    Tensor result(self.unsafeGetTensorImpl()->storage(), sizes, strides,
                  toRealValueType(self.dtype()), offset * 2);
    result.unsafeGetTensorImpl()->share_version_counter(
        *self.unsafeGetTensorImpl());
    return result;
}

Tensor view_as_complex_impl(const Tensor& self) {
    if (!self.defined()) {
        TP_THROW(RuntimeError, "view_as_complex: input must be defined");
    }
    if (self.dtype() != DType::Float16 && self.dtype() != DType::BFloat16 &&
        self.dtype() != DType::Float32 && self.dtype() != DType::Float64) {
        TP_THROW(RuntimeError,
                "view_as_complex is only supported for half, bfloat16, float "
                "and double "
                "tensors, but got " + std::string(toString(self.dtype())));
    }
    if (self.dim() == 0 || self.size(self.dim() - 1) != 2) {
        TP_THROW(RuntimeError,
                "view_as_complex: input tensor must have a last dimension of size 2");
    }
    if (self.stride(self.dim() - 1) != 1) {
        TP_THROW(RuntimeError,
                "view_as_complex: last dimension must have stride 1");
    }
    for (int64_t dim = 0; dim + 1 < self.dim(); ++dim) {
        if (self.size(dim) != 1 && (self.stride(dim) & 1) != 0) {
            TP_THROW(RuntimeError,
                    "view_as_complex: strides of all dimensions except the last "
                    "must be divisible by 2");
        }
    }
    const size_t offset = self.unsafeGetTensorImpl()->storage_offset();
    if ((offset & 1) != 0) {
        TP_THROW(RuntimeError,
                "view_as_complex: storage offset must be divisible by 2");
    }

    std::vector<int64_t> sizes = static_cast<std::vector<int64_t>>(self.shape());
    std::vector<int64_t> strides = self.strides();
    sizes.pop_back();
    strides.pop_back();
    for (auto& stride : strides) {
        stride /= 2;
    }

    Tensor result(self.unsafeGetTensorImpl()->storage(), sizes, strides,
                  toComplexType(self.dtype()), offset / 2);
    result.unsafeGetTensorImpl()->share_version_counter(
        *self.unsafeGetTensorImpl());
    return result;
}

Tensor view_as_real_cpu(const Tensor& self) {
    return view_as_real_impl(self);
}

Tensor view_as_complex_cpu(const Tensor& self) {
    return view_as_complex_impl(self);
}

bool is_complex_cpu(const Tensor& self) {
    if (!self.defined()) {
        TP_THROW(RuntimeError, "is_complex: input must be defined");
    }
    return isComplexType(self.dtype());
}

} // namespace

namespace join_detail {

std::string fmt_sizes(const std::vector<int64_t>& sizes) {
    std::string r = "[";
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (i) r += ", ";
        r += std::to_string(sizes[i]);
    }
    r += "]";
    return r;
}

int64_t wrap_dim(int64_t dim, int64_t ndim) {
    const int64_t min = -ndim;
    const int64_t max = ndim - 1;
    if (dim < min || dim > max) {
        TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
                 min, ", ", max, "], but got ", dim, ")");
    }
    return dim < 0 ? dim + ndim : dim;
}

// Scalar wrapping defaults to true: rank-0 tensors accept dims [-1, 0]
// (both wrap to 0).
int64_t wrap_dim_scalar(int64_t dim, int64_t ndim) {
    return wrap_dim(dim, ndim == 0 ? 1 : ndim);
}

// Size-[0] 1-d tensors are skipped for
// wrap-dim / shape-check purposes (backwards compatibility).
bool should_skip(const Tensor& t) {
    return t.numel() == 0 && t.dim() == 1;
}

} // namespace join_detail

Tensor transpose_kernel(const Tensor& self, int64_t dim0, int64_t dim1) {
    // Normalize both dimensions, then exchange sizes and strides.
    const int64_t ndim = self.dim();
    dim0 = join_detail::wrap_dim_scalar(dim0, ndim);
    dim1 = join_detail::wrap_dim_scalar(dim1, ndim);
    if (dim0 == dim1) {
        return self.as_strided(static_cast<std::vector<int64_t>>(self.shape()),
                               self.strides());
    }
    std::vector<int64_t> new_sizes = static_cast<std::vector<int64_t>>(self.shape());
    std::vector<int64_t> new_strides = self.strides();
    std::swap(new_sizes[dim0], new_sizes[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);
    return self.as_strided(new_sizes, new_strides);
}


Tensor t_kernel(const Tensor& self) {
    // std::cout << "DEBUG: t_kernel called with dim=" << self.dim() << std::endl;
    if (self.dim() > 2) {
        TP_THROW(RuntimeError, "t() expects a tensor with <= 2 dimensions, but self is " + std::to_string(self.dim()) + "D");
    }
    if (self.dim() < 2) return self;
    return transpose_kernel(self, 0, 1);
}


Tensor permute_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
    // Construct the requested permutation from normalized dimensions.
    const int64_t ndim = self.dim();
    if (dims.size() != static_cast<size_t>(ndim)) {
        TP_THROW(RuntimeError,
                 "permute(sparse_coo): number of dimensions in the tensor input ",
                 "does not match the length of the desired ordering of dimensions ",
                 "i.e. input.dim() = ", ndim,
                 " is not equal to len(dims) = ", dims.size());
    }
    const IntArrayRef in_sizes = self.sizes();
    const IntArrayRef in_strides = self.unsafeGetTensorImpl()->strides();
    std::vector<int64_t> new_sizes(static_cast<size_t>(ndim));
    std::vector<int64_t> new_strides(static_cast<size_t>(ndim));
    if (ndim <= 64) {
        uint64_t seen_mask = 0;
        for (int64_t i = 0; i < ndim; ++i) {
            const int64_t d = join_detail::wrap_dim_scalar(dims[static_cast<size_t>(i)], ndim);
            const uint64_t bit = uint64_t(1) << d;
            if (seen_mask & bit) TP_THROW(RuntimeError, "permute(): duplicate dims are not allowed.");
            seen_mask |= bit;
            new_sizes[static_cast<size_t>(i)] = in_sizes[static_cast<size_t>(d)];
            new_strides[static_cast<size_t>(i)] = in_strides[static_cast<size_t>(d)];
        }
    } else {
        std::vector<bool> seen(static_cast<size_t>(ndim), false);
        for (int64_t i = 0; i < ndim; ++i) {
            const int64_t d = join_detail::wrap_dim_scalar(dims[static_cast<size_t>(i)], ndim);
            if (seen[static_cast<size_t>(d)]) TP_THROW(RuntimeError, "permute(): duplicate dims are not allowed.");
            seen[static_cast<size_t>(d)] = true;
            new_sizes[static_cast<size_t>(i)] = in_sizes[static_cast<size_t>(d)];
            new_strides[static_cast<size_t>(i)] = in_strides[static_cast<size_t>(d)];
        }
    }
    return self.as_strided(new_sizes, new_strides);
}


// A squeeze that drops no axis answers with the operand itself: no view is
// built and no geometry is re-derived.  A tensor carrying a gradient gets its
// own handle instead, so autograd can tag the result without rewriting the
// operand's graph.
Tensor squeeze_identity(const Tensor& self) {
    if (self.requires_grad()) {
        return Tensor(make_intrusive<TensorImpl>(*self.unsafeGetTensorImpl()));
    }
    return self;
}

Tensor squeeze_kernel(const Tensor& self) {
    const int64_t ndim = self.dim();
    bool drops_axis = false;
    for (int64_t i = 0; i < ndim; ++i) {
        if (self.size(i) == 1) {
            drops_axis = true;
            break;
        }
    }
    if (!drops_axis) return squeeze_identity(self);
    std::vector<int64_t> new_sizes;
    std::vector<int64_t> new_strides;
    for (int64_t i = 0; i < ndim; ++i) {
        if (self.size(i) != 1) {
            new_sizes.push_back(self.size(i));
            new_strides.push_back(self.stride(i));
        }
    }
    return quantized::squeeze_view(self, new_sizes, new_strides);
}


Tensor squeeze_dim_kernel(const Tensor& self, int64_t dim) {
    // Rank-0 accepts the scalar dimension range; a non-singleton dimension
    // leaves the operand itself as the answer.
    const int64_t ndim = self.dim();
    dim = join_detail::wrap_dim_scalar(dim, ndim);
    if (ndim == 0 || self.size(dim) != 1) {
        return squeeze_identity(self);
    }
    std::vector<int64_t> new_sizes;
    std::vector<int64_t> new_strides;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i != dim) {
            new_sizes.push_back(self.size(i));
            new_strides.push_back(self.stride(i));
        }
    }
    return quantized::squeeze_view(self, new_sizes, new_strides, std::vector<int64_t>{dim});
}


Tensor squeeze_dims_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
    // Normalize the dimension list and reject duplicates before removing
    // listed singleton axes.
    const int64_t ndim = self.dim();
    std::vector<bool> seen(ndim > 0 ? ndim : 1, false);
    std::vector<bool> mask(ndim, false);
    for (auto d : dims) {
        const int64_t w = join_detail::wrap_dim_scalar(d, ndim);
        if (ndim > 0) {
            if (seen[w]) {
                TP_THROW(RuntimeError, "dim ", w,
                         " appears multiple times in the list of dims");
            }
            seen[w] = true;
            mask[w] = true;
        }
    }
    bool drops_axis = false;
    for (int64_t i = 0; i < ndim; ++i) {
        if (mask[i] && self.size(i) == 1) {
            drops_axis = true;
            break;
        }
    }
    if (!drops_axis) return squeeze_identity(self);
    std::vector<int64_t> new_sizes;
    std::vector<int64_t> new_strides;
    for (int64_t i = 0; i < ndim; ++i) {
        if (!(mask[i] && self.size(i) == 1)) {
            new_sizes.push_back(self.size(i));
            new_strides.push_back(self.stride(i));
        }
    }
    std::vector<int64_t> selected;
    for (int64_t d = 0; d < ndim; ++d) if (mask[d]) selected.push_back(d);
    return quantized::squeeze_view(self, new_sizes, new_strides, selected);
}


Tensor unsqueeze_kernel(const Tensor& self, int64_t dim) {
    // The inserted dimension uses the product stride of the following
    // geometry (or one when appended at the end).
    const int64_t ndim = self.dim();
    dim = join_detail::wrap_dim(dim, ndim + 1);

    std::vector<int64_t> new_sizes = static_cast<std::vector<int64_t>>(self.shape());
    std::vector<int64_t> new_strides = self.strides();

    int64_t new_stride = 1;
    if (dim != ndim) {
        if (diagonal_mul_overflow(self.size(dim), self.stride(dim))) {
            TP_THROW(ValueError, "unsqueeze: stride overflow");
        }
        new_stride = self.size(dim) * self.stride(dim);
    }
    new_sizes.insert(new_sizes.begin() + dim, 1);
    new_strides.insert(new_strides.begin() + dim, new_stride);

    return quantized::unsqueeze_view(self, new_sizes, new_strides, dim);
}


// --- Joining Ops ---

namespace {

#if defined(__aarch64__)
static inline void copy_bytes_nt_aarch64_nofence(char* __restrict dst,
                                                 const char* __restrict src,
                                                 size_t nbytes) {
    if (nbytes == 0) return;
    size_t i = 0;
    const size_t misalign = reinterpret_cast<uintptr_t>(dst) & 63u;
    if (misalign != 0u) {
        const size_t head = std::min(nbytes, size_t{64} - misalign);
        std::memcpy(dst, src, head);
        i = head;
    }
    const auto* s = reinterpret_cast<const uint8_t*>(src);
    const size_t pf_limit = (nbytes > 576u) ? (nbytes - 576u) : 0u;
    for (; i + 128u <= nbytes; i += 128u) {
        if (i < pf_limit) {
            __builtin_prefetch(s + i + 512, 0, 3);
            __builtin_prefetch(s + i + 576, 0, 3);
        }
        const uint8x16_t v0 = vld1q_u8(s + i);
        const uint8x16_t v1 = vld1q_u8(s + i + 16);
        const uint8x16_t v2 = vld1q_u8(s + i + 32);
        const uint8x16_t v3 = vld1q_u8(s + i + 48);
        const uint8x16_t v4 = vld1q_u8(s + i + 64);
        const uint8x16_t v5 = vld1q_u8(s + i + 80);
        const uint8x16_t v6 = vld1q_u8(s + i + 96);
        const uint8x16_t v7 = vld1q_u8(s + i + 112);
        char* p = dst + i;
        asm volatile(
            "stnp %q0, %q1, [%4]\n\t"
            "stnp %q2, %q3, [%4, #32]\n\t"
            :
            : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(p)
            : "memory");
        asm volatile(
            "stnp %q0, %q1, [%4, #64]\n\t"
            "stnp %q2, %q3, [%4, #96]\n\t"
            :
            : "w"(v4), "w"(v5), "w"(v6), "w"(v7), "r"(p)
            : "memory");
    }
    for (; i + 64u <= nbytes; i += 64u) {
        const uint8x16_t v0 = vld1q_u8(s + i);
        const uint8x16_t v1 = vld1q_u8(s + i + 16);
        const uint8x16_t v2 = vld1q_u8(s + i + 32);
        const uint8x16_t v3 = vld1q_u8(s + i + 48);
        char* p = dst + i;
        asm volatile(
            "stnp %q0, %q1, [%4]\n\t"
            "stnp %q2, %q3, [%4, #32]\n\t"
            :
            : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(p)
            : "memory");
    }
    if (i < nbytes) {
        std::memcpy(dst + i, src + i, nbytes - i);
    }
}

static inline void copy_small_neon(char* __restrict dst,
                                   const char* __restrict src,
                                   size_t nbytes) {
    const auto* s = reinterpret_cast<const uint8_t*>(src);
    auto* d = reinterpret_cast<uint8_t*>(dst);
    size_t i = 0;
    for (; i + 64u <= nbytes; i += 64u) {
        const uint8x16_t v0 = vld1q_u8(s + i);
        const uint8x16_t v1 = vld1q_u8(s + i + 16);
        const uint8x16_t v2 = vld1q_u8(s + i + 32);
        const uint8x16_t v3 = vld1q_u8(s + i + 48);
        vst1q_u8(d + i, v0);
        vst1q_u8(d + i + 16, v1);
        vst1q_u8(d + i + 32, v2);
        vst1q_u8(d + i + 48, v3);
    }
    for (; i + 16u <= nbytes; i += 16u) {
        vst1q_u8(d + i, vld1q_u8(s + i));
    }
    if (i < nbytes) std::memcpy(d + i, s + i, nbytes - i);
}
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Temporal 4x-unrolled AVX-512 forward copy: avoids glibc ERMS (`rep movsb`)
// and low-threshold non-temporal L3 bypass on Xeon (e.g. Emerald Rapids).
__attribute__((target("avx512f"), noinline))
static void copy_fwd_avx512_view(char* __restrict dst, const char* __restrict src,
                                 size_t nbytes) {
    size_t i = 0;
    const size_t misalign = reinterpret_cast<uintptr_t>(dst) & 63u;
    if (misalign != 0u && nbytes >= 128u) {
        const size_t head = size_t{64} - misalign;
        std::memcpy(dst, src, head);
        i = head;
    }
    for (; i + 256u <= nbytes; i += 256u) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 64), v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 128), v2);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 192), v3);
    }
    for (; i + 64u <= nbytes; i += 64u) {
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(src + i)));
    }
    if (i < nbytes) std::memcpy(dst + i, src + i, nbytes - i);
}

// Backward 512B-lead pipelined AVX-512 temporal copy: when
// ((dst - src) & 4095) < 768, every subsequent load sits >= 512B below every
// in-flight store mod 4096, eliminating Xeon 4K-aliasing replay stalls (3-4x).
__attribute__((target("avx512f"), noinline))
static void copy_bwd_lead512_avx512_view(char* __restrict dst, const char* __restrict src,
                                         size_t nbytes) {
    if (nbytes < 1024u) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    const size_t top_misalign = reinterpret_cast<uintptr_t>(dst + nbytes) & 63u;
    if (top_misalign != 0u) {
        nbytes -= top_misalign;
        std::memcpy(dst + nbytes, src + nbytes, top_misalign);
    }
    size_t i = nbytes;
    __m512i p0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 256));
    __m512i p1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 192));
    __m512i p2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 128));
    __m512i p3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 64));
    __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 512));
    __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 448));
    __m512i q2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 384));
    __m512i q3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 320));
    i -= 512u;
    while (i >= 512u) {
        const __m512i n0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 256));
        const __m512i n1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 192));
        const __m512i n2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 128));
        const __m512i n3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 64));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 256), p0);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 320), p1);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 384), p2);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 448), p3);
        const __m512i m0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 512));
        const __m512i m1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 448));
        const __m512i m2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 384));
        const __m512i m3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i - 320));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 0), q0);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 64), q1);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 128), q2);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 192), q3);
        p0 = n0; p1 = n1; p2 = n2; p3 = n3;
        q0 = m0; q1 = m1; q2 = m2; q3 = m3;
        i -= 512u;
    }
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 256), p0);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 320), p1);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 384), p2);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 448), p3);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 0), q0);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 64), q1);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 128), q2);
    _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 192), q3);
    if (i > 0u) std::memcpy(dst, src, i);
}

__attribute__((target("avx2"), noinline))
static void copy_bwd_lead256_avx2_view(char* __restrict dst, const char* __restrict src,
                                       size_t nbytes) {
    if (nbytes < 512u) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    const size_t top_misalign = reinterpret_cast<uintptr_t>(dst + nbytes) & 31u;
    if (top_misalign != 0u) {
        nbytes -= top_misalign;
        std::memcpy(dst + nbytes, src + nbytes, top_misalign);
    }
    size_t i = nbytes;
    __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 128));
    __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 96));
    __m256i p2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 64));
    __m256i p3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 32));
    __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 256));
    __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 224));
    __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 192));
    __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 160));
    i -= 256u;
    while (i >= 256u) {
        const __m256i n0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 128));
        const __m256i n1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 96));
        const __m256i n2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 64));
        const __m256i n3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 128), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 160), p1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 192), p2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 224), p3);
        const __m256i m0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 256));
        const __m256i m1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 224));
        const __m256i m2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 192));
        const __m256i m3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i - 160));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 0), q0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32), q1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64), q2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96), q3);
        p0 = n0; p1 = n1; p2 = n2; p3 = n3;
        q0 = m0; q1 = m1; q2 = m2; q3 = m3;
        i -= 256u;
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 128), p0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 160), p1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 192), p2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 224), p3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 0), q0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32), q1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64), q2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96), q3);
    if (i > 0u) std::memcpy(dst, src, i);
}

static inline void copy_bytes_x86_temporal_view(char* __restrict dst,
                                                const char* __restrict src,
                                                size_t nbytes) {
    if (nbytes < 4096u || nbytes > (size_t{32} << 20)) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    static const bool has_avx512 = ::tp_cpu_supports_avx512();
    static const bool has_avx2 = ::tp_cpu_supports_avx2();
    const size_t delta =
        (reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(src)) & 4095u;
    if (has_avx512) {
        if (delta < 768u) copy_bwd_lead512_avx512_view(dst, src, nbytes);
        else copy_fwd_avx512_view(dst, src, nbytes);
        return;
    }
    if (has_avx2 && delta < 512u) {
        copy_bwd_lead256_avx2_view(dst, src, nbytes);
        return;
    }
    std::memcpy(dst, src, nbytes);
}
#endif

// Concatenation along a dimension whose slices are contiguous byte runs. Each
// input contributes `sizes[k] * inner_bytes` consecutive bytes per outer index.
// Small total copies run serially with stack metadata (zero heap allocations);
// few large runs (e.g. cat/stack along dim 0) partition total bytes directly
// across threads so each thread runs one large contiguous memcpy per run.
void cat_runs_bytes(char* dst, const char* const* srcs, const int64_t* sizes,
                    int64_t nsrc, int64_t outer, int64_t inner_bytes,
                    int64_t out_at_dim) {
    if (nsrc <= 0 || outer <= 0 || inner_bytes <= 0 || out_at_dim <= 0) return;

    const int64_t out_row_bytes = out_at_dim * inner_bytes;
    const int64_t total_bytes = outer * out_row_bytes;

    int64_t dst_offs_stack[16];
    int64_t run_bytes_stack[16];
    std::vector<int64_t> dst_offs_heap;
    std::vector<int64_t> run_bytes_heap;
    int64_t* dst_offs = dst_offs_stack;
    int64_t* run_bytes = run_bytes_stack;
    if (nsrc > 16) {
        dst_offs_heap.resize(static_cast<size_t>(nsrc));
        run_bytes_heap.resize(static_cast<size_t>(nsrc));
        dst_offs = dst_offs_heap.data();
        run_bytes = run_bytes_heap.data();
    }
    int64_t acc_bytes = 0;
    for (int64_t k = 0; k < nsrc; ++k) {
        dst_offs[k] = acc_bytes;
        const int64_t rb = sizes[k] * inner_bytes;
        run_bytes[k] = rb;
        acc_bytes += rb;
    }

    constexpr int64_t kSerialBytes = 131072;  // 128 KiB
    const int64_t nthreads = std::max<int64_t>(1, parallel::get_num_threads());
    if (total_bytes <= kSerialBytes || nthreads <= 1 || parallel::in_parallel_region()) {
        if (nsrc == 2) {
            const int64_t rb0 = run_bytes[0];
            const int64_t rb1 = run_bytes[1];
            const char* s0 = srcs[0];
            const char* s1 = srcs[1];
            char* d = dst;
            if (outer == 1) {
                if (rb0 > 0) std::memcpy(d, s0, static_cast<size_t>(rb0));
                if (rb1 > 0) std::memcpy(d + rb0, s1, static_cast<size_t>(rb1));
                return;
            }
#if defined(__aarch64__)
            if (rb0 <= 512 && rb1 <= 512 && (rb0 & 15) == 0 && (rb1 & 15) == 0) {
                for (int64_t o = 0; o < outer; ++o) {
                    if (rb0 > 0) copy_small_neon(d, s0, static_cast<size_t>(rb0));
                    if (rb1 > 0) copy_small_neon(d + rb0, s1, static_cast<size_t>(rb1));
                    s0 += rb0;
                    s1 += rb1;
                    d += out_row_bytes;
                }
                return;
            }
#endif
            for (int64_t o = 0; o < outer; ++o) {
                if (rb0 > 0) std::memcpy(d, s0, static_cast<size_t>(rb0));
                if (rb1 > 0) std::memcpy(d + rb0, s1, static_cast<size_t>(rb1));
                s0 += rb0;
                s1 += rb1;
                d += out_row_bytes;
            }
            return;
        }
        for (int64_t o = 0; o < outer; ++o) {
            char* row_dst = dst + o * out_row_bytes;
            for (int64_t k = 0; k < nsrc; ++k) {
                const int64_t rb = run_bytes[k];
                if (rb > 0) {
                    std::memcpy(row_dst + dst_offs[k],
                                srcs[k] + o * rb,
                                static_cast<size_t>(rb));
                }
            }
        }
        return;
    }

    // Few outer slices (e.g. cat/stack along dim 0 where outer == 1):
    // partition [0, total_bytes) directly into nchunks 64-byte-aligned byte
    // spans so each thread executes one contiguous memcpy per overlapping run
    // with zero CopyJob vector allocation.
    if (outer < nthreads * 2) {
        const int64_t nchunks = std::max<int64_t>(
            1, std::min<int64_t>(nthreads, total_bytes / 65536));
        const int64_t raw_chunk = (total_bytes + nchunks - 1) / nchunks;
        const int64_t chunk = (raw_chunk + 63) & ~int64_t(63);
#if defined(__aarch64__)
        const bool use_nt = (total_bytes >= (int64_t{8} << 20));
#endif
        parallel::parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
            const int64_t byte_b = cb * chunk;
            if (byte_b >= total_bytes) return;
            const int64_t byte_e = std::min(total_bytes, ce * chunk);
            int64_t pos = byte_b;
            int64_t o = pos / out_row_bytes;
            int64_t in_row = pos - o * out_row_bytes;
            int64_t k = 0;
            while (k + 1 < nsrc && dst_offs[k + 1] <= in_row) ++k;
            while (pos < byte_e) {
                const int64_t rb = run_bytes[k];
                if (rb > 0) {
                    const int64_t off_in_run = in_row - dst_offs[k];
                    const int64_t avail = rb - off_in_run;
                    const int64_t take = std::min(avail, byte_e - pos);
#if defined(__aarch64__)
                    if (use_nt) {
                        copy_bytes_nt_aarch64_nofence(
                            dst + pos, srcs[k] + o * rb + off_in_run,
                            static_cast<size_t>(take));
                    } else {
                        std::memcpy(dst + pos, srcs[k] + o * rb + off_in_run,
                                    static_cast<size_t>(take));
                    }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                    if (total_bytes <= (int64_t{32} << 20)) {
                        copy_bytes_x86_temporal_view(
                            dst + pos, srcs[k] + o * rb + off_in_run,
                            static_cast<size_t>(take));
                    } else {
                        std::memcpy(dst + pos, srcs[k] + o * rb + off_in_run,
                                    static_cast<size_t>(take));
                    }
#else
                    std::memcpy(dst + pos, srcs[k] + o * rb + off_in_run,
                                static_cast<size_t>(take));
#endif
                    pos += take;
                    in_row += take;
                }
                if (++k == nsrc) {
                    k = 0;
                    ++o;
                    in_row = 0;
                }
            }
#if defined(__aarch64__)
            if (use_nt) {
                asm volatile("dmb ishst" ::: "memory");
            }
#endif
        });
        return;
    }

    // Many outer slices: partition by outer index so each thread writes
    // contiguous destination rows with zero false sharing and minimal overhead.
    const int64_t outer_grain = std::max<int64_t>(
        1, kSerialBytes / std::max<int64_t>(out_row_bytes, 1));
#if defined(__aarch64__)
    const bool use_nt = (total_bytes >= (int64_t{8} << 20));
#endif
    if (nsrc == 2) {
        const int64_t rb0 = run_bytes[0];
        const int64_t rb1 = run_bytes[1];
        const char* base0 = srcs[0];
        const char* base1 = srcs[1];
        parallel::parallel_for(0, outer, outer_grain, [&](int64_t b, int64_t e) {
            const char* s0 = base0 + b * rb0;
            const char* s1 = base1 + b * rb1;
            char* d = dst + b * out_row_bytes;
#if defined(__aarch64__)
            if (use_nt) {
                for (int64_t o = b; o < e; ++o) {
                    if (rb0 > 0) copy_bytes_nt_aarch64_nofence(d, s0, static_cast<size_t>(rb0));
                    if (rb1 > 0) copy_bytes_nt_aarch64_nofence(d + rb0, s1, static_cast<size_t>(rb1));
                    s0 += rb0;
                    s1 += rb1;
                    d += out_row_bytes;
                }
                asm volatile("dmb ishst" ::: "memory");
                return;
            }
#endif
            for (int64_t o = b; o < e; ++o) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (total_bytes <= (int64_t{32} << 20)) {
                    if (rb0 > 0) copy_bytes_x86_temporal_view(d, s0, static_cast<size_t>(rb0));
                    if (rb1 > 0) copy_bytes_x86_temporal_view(d + rb0, s1, static_cast<size_t>(rb1));
                } else {
                    if (rb0 > 0) std::memcpy(d, s0, static_cast<size_t>(rb0));
                    if (rb1 > 0) std::memcpy(d + rb0, s1, static_cast<size_t>(rb1));
                }
#else
                if (rb0 > 0) std::memcpy(d, s0, static_cast<size_t>(rb0));
                if (rb1 > 0) std::memcpy(d + rb0, s1, static_cast<size_t>(rb1));
#endif
                s0 += rb0;
                s1 += rb1;
                d += out_row_bytes;
            }
        });
        return;
    }
    parallel::parallel_for(0, outer, outer_grain, [&](int64_t b, int64_t e) {
#if defined(__aarch64__)
        if (use_nt) {
            for (int64_t o = b; o < e; ++o) {
                char* row_dst = dst + o * out_row_bytes;
                for (int64_t k = 0; k < nsrc; ++k) {
                    const int64_t rb = run_bytes[k];
                    if (rb > 0) {
                        copy_bytes_nt_aarch64_nofence(
                            row_dst + dst_offs[k],
                            srcs[k] + o * rb,
                            static_cast<size_t>(rb));
                    }
                }
            }
            asm volatile("dmb ishst" ::: "memory");
            return;
        }
#endif
        for (int64_t o = b; o < e; ++o) {
            char* row_dst = dst + o * out_row_bytes;
            for (int64_t k = 0; k < nsrc; ++k) {
                const int64_t rb = run_bytes[k];
                if (rb > 0) {
                    std::memcpy(row_dst + dst_offs[k],
                                srcs[k] + o * rb,
                                static_cast<size_t>(rb));
                }
            }
        }
    });
}

inline bool is_row_major_contiguous_view(const Tensor& t) {
    const IntArrayRef sz = t.sizes();
    const IntArrayRef st = t.unsafeGetTensorImpl()->strides();
    const int64_t nd = static_cast<int64_t>(sz.size());
    if (nd == 0) return true;
    if (nd == 1) return st[0] == 1 || sz[0] <= 1;
    int64_t expected = 1;
    for (int64_t i = nd - 1; i >= 0; --i) {
        if (sz[i] != 1) {
            if (st[i] != expected) return false;
            expected *= sz[i];
        }
    }
    return true;
}

inline bool has_canonical_contiguous_strides(const Tensor& t) {
    const IntArrayRef sz = t.sizes();
    const IntArrayRef st = t.unsafeGetTensorImpl()->strides();
    const int64_t nd = static_cast<int64_t>(sz.size());
    int64_t expected = 1;
    for (int64_t i = nd - 1; i >= 0; --i) {
        if (st[i] != expected) return false;
        expected *= std::max<int64_t>(sz[i], int64_t{1});
    }
    return true;
}

inline void fast_clone_copy_bytes(void* dst, const void* src, size_t nbytes) {
    if (nbytes == 0) return;
    constexpr size_t kParallelBytes = 131072;  // 128 KiB
    const int64_t nthreads = parallel::get_num_threads();
    auto* d = static_cast<char*>(dst);
    const auto* s = static_cast<const char*>(src);
    if (nbytes < kParallelBytes || nthreads <= 1 || parallel::in_parallel_region()) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        copy_bytes_x86_temporal_view(d, s, nbytes);
#else
        std::memcpy(dst, src, nbytes);
#endif
        return;
    }
    const int64_t nchunks = std::max<int64_t>(
        1, std::min<int64_t>(nthreads, static_cast<int64_t>(nbytes / 65536u)));
    if (nchunks <= 1) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        copy_bytes_x86_temporal_view(d, s, nbytes);
#else
        std::memcpy(dst, src, nbytes);
#endif
        return;
    }
    const size_t raw_chunk =
        (nbytes + static_cast<size_t>(nchunks) - 1u) / static_cast<size_t>(nchunks);
    const size_t chunk = (raw_chunk + 63u) & ~size_t(63u);
#if defined(__aarch64__)
    const bool use_nt = (nbytes >= (size_t{4} << 20));
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_temporal_x86 = (nbytes <= (size_t{32} << 20));
#endif
    parallel::parallel_for(0, nchunks, 1, [&](int64_t b, int64_t e) {
        const size_t off = static_cast<size_t>(b) * chunk;
        if (off >= nbytes) return;
        const size_t end_off = std::min(nbytes, static_cast<size_t>(e) * chunk);
        const size_t len = end_off - off;
#if defined(__aarch64__)
        if (use_nt) {
            copy_bytes_nt_aarch64_nofence(d + off, s + off, len);
            asm volatile("dmb ishst" ::: "memory");
        } else {
            std::memcpy(d + off, s + off, len);
        }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (use_temporal_x86) {
            copy_bytes_x86_temporal_view(d + off, s + off, len);
        } else {
            std::memcpy(d + off, s + off, len);
        }
#else
        std::memcpy(d + off, s + off, len);
#endif
    });
}

inline Tensor alloc_dense_cpu_view_out(std::vector<int64_t> shape, DType dt) {
    int64_t numel = 1;
    for (int64_t s : shape) numel *= s;
    const size_t nbytes = static_cast<size_t>(numel) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    return Tensor(make_intrusive<TensorImpl>(
        std::move(storage), std::move(shape), dt));
}

inline bool any_tensor_requires_grad(const std::vector<Tensor>& tensors) {
    if (!GradMode::is_enabled()) return false;
    for (const auto& t : tensors) {
        if (t.requires_grad()) return true;
    }
    return false;
}

}  // namespace

Tensor cat_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
    // check_cat_no_zero_dim -> legacy_cat_wrap_dim -> non-empty check ->
    // first-valid-tensor selection -> shape checks -> result_type promotion.
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (tensors[i].dim() == 0) {
            TP_THROW(RuntimeError, "zero-dimensional tensor (at position ", i,
                     ") cannot be concatenated");
        }
    }
    // legacy_cat_wrap_dim: wrap against the first non-skipped tensor.
    for (const auto& t : tensors) {
        if (!join_detail::should_skip(t)) {
            dim = join_detail::wrap_dim(dim, t.dim());
            break;
        }
    }
    if (tensors.empty()) {
        TP_THROW(ValueError, "cat(): expected a non-empty list of Tensors");
    }
    const Device first_dev = tensors[0].device();
    DType out_dtype = tensors[0].dtype();
    for (size_t i = 1; i < tensors.size(); ++i) {
        if (tensors[i].device() != first_dev) {
            TP_THROW(DeviceMismatchError, "cat(): all tensors must be on the same device");
        }
        out_dtype = promoteTypes(out_dtype, tensors[i].dtype());
    }

    int64_t valid = -1;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!join_detail::should_skip(tensors[i])) { valid = static_cast<int64_t>(i); break; }
    }

    std::vector<int64_t> out_shape;
    if (valid >= 0) {
        const Tensor& first = tensors[static_cast<size_t>(valid)];
        const IntArrayRef first_sizes = first.sizes();
        const int64_t first_ndim = static_cast<int64_t>(first_sizes.size());
        if (dim > first_ndim) {
            TP_THROW(IndexError, "cat(): dimension ", dim, " out of range");
        }
        int64_t size_at_dim = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const Tensor& t = tensors[i];
            if (join_detail::should_skip(t)) continue;
            // check_cat_shape_except_dim
            const IntArrayRef t_sizes = t.sizes();
            if (static_cast<int64_t>(t_sizes.size()) != first_ndim) {
                TP_THROW(RuntimeError, "Tensors must have same number of dimensions: got ",
                         first_ndim, " and ", t_sizes.size());
            }
            for (int64_t d = 0; d < first_ndim; ++d) {
                if (d == dim) continue;
                if (t_sizes[static_cast<size_t>(d)] != first_sizes[static_cast<size_t>(d)]) {
                    TP_THROW(RuntimeError, "Sizes of tensors must match except in dimension ",
                             dim, ". Expected size ", first_sizes[static_cast<size_t>(d)],
                             " but got size ", t_sizes[static_cast<size_t>(d)],
                             " for tensor number ", i, " in the list.");
                }
            }
            size_at_dim = checked_shape_add(size_at_dim, t_sizes[static_cast<size_t>(dim)], "cat");
        }
        out_shape.assign(first_sizes.begin(), first_sizes.end());
        out_shape[static_cast<size_t>(dim)] = size_at_dim;
    } else {
        out_shape.push_back(0);
    }

    Tensor out = (first_dev.is_cpu() && !isQuantizedType(out_dtype) &&
                  subByteElementPerByte(out_dtype) == 1)
        ? alloc_dense_cpu_view_out(out_shape, out_dtype)
        : Tensor::empty(out_shape, out_dtype, first_dev);

    // Dense same-dtype contiguous inputs (any byte-addressed dtype) can be
    // filled directly run-by-run without per-input slice/copy_ overhead.
    const size_t elem_bytes = out.itemsize();
    if (valid >= 0 && out.numel() > 0 && elem_bytes > 0 &&
        !isQuantizedType(out_dtype) && subByteElementPerByte(out_dtype) == 1) {
        bool dense = true;
        int64_t nvalid = 0;
        for (const auto& t : tensors) {
            if (join_detail::should_skip(t)) continue;
            ++nvalid;
            if (t.dtype() != out_dtype || !t.is_contiguous()) {
                dense = false;
                break;
            }
        }
        if (dense) {
            const char* srcs_stack[16];
            int64_t sizes_stack[16];
            std::vector<const char*> srcs_heap;
            std::vector<int64_t> sizes_heap;
            const char** srcs = srcs_stack;
            int64_t* sizes = sizes_stack;
            if (nvalid > 16) {
                srcs_heap.resize(static_cast<size_t>(nvalid));
                sizes_heap.resize(static_cast<size_t>(nvalid));
                srcs = srcs_heap.data();
                sizes = sizes_heap.data();
            }
            int64_t idx = 0;
            for (const auto& t : tensors) {
                if (join_detail::should_skip(t)) continue;
                srcs[idx] = static_cast<const char*>(t.data_ptr());
                sizes[idx] = t.size(dim);
                ++idx;
            }
            int64_t outer = 1;
            for (int64_t d = 0; d < dim; ++d) outer *= out_shape[static_cast<size_t>(d)];
            int64_t inner = 1;
            for (int64_t d = dim + 1; d < static_cast<int64_t>(out_shape.size()); ++d) {
                inner *= out_shape[static_cast<size_t>(d)];
            }
            cat_runs_bytes(static_cast<char*>(out.data_ptr()), srcs, sizes,
                           nvalid, outer, inner * static_cast<int64_t>(elem_bytes),
                           out_shape[static_cast<size_t>(dim)]);
            return out;
        }
    }

    int64_t offset = 0;
    for (const auto& t : tensors) {
        if (join_detail::should_skip(t)) continue;
        const int64_t size = t.size(dim);
        if (size > 0) {
            Tensor out_slice = out.slice(dim, offset, offset + size);
            out_slice.copy_(t);
            offset = checked_shape_add(offset, size, "cat");
        }
    }
    return out;
}


Tensor stack_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
    // check_stack_inputs, then cat of unsqueezed inputs (dtype promotion
    if (tensors.empty()) {
        TP_THROW(RuntimeError, "stack expects a non-empty TensorList");
    }
    const IntArrayRef entry_shape = tensors[0].sizes();
    const int64_t ndim = static_cast<int64_t>(entry_shape.size());
    dim = join_detail::wrap_dim(dim, ndim + 1);

    const DType first_dtype = tensors[0].dtype();
    const Device first_dev = tensors[0].device();
    bool fast_dense = !isQuantizedType(first_dtype) &&
                      subByteElementPerByte(first_dtype) == 1 &&
                      tensors[0].is_contiguous();
    for (size_t i = 1; i < tensors.size(); ++i) {
        const IntArrayRef sh = tensors[i].sizes();
        if (sh != entry_shape) {
            TP_THROW(RuntimeError, "stack expects each tensor to be equal size, but got ",
                     join_detail::fmt_sizes(std::vector<int64_t>(entry_shape.begin(), entry_shape.end())),
                     " at entry 0 and ",
                     join_detail::fmt_sizes(std::vector<int64_t>(sh.begin(), sh.end())),
                     " at entry ", i);
        }
        if (tensors[i].device() != first_dev) {
            TP_THROW(DeviceMismatchError, "stack(): all tensors must be on the same device");
        }
        if (fast_dense && (tensors[i].dtype() != first_dtype || !tensors[i].is_contiguous())) {
            fast_dense = false;
        }
    }

    if (fast_dense) {
        std::vector<int64_t> out_shape;
        out_shape.reserve(static_cast<size_t>(ndim + 1));
        out_shape.insert(out_shape.end(), entry_shape.begin(), entry_shape.begin() + dim);
        out_shape.push_back(static_cast<int64_t>(tensors.size()));
        out_shape.insert(out_shape.end(), entry_shape.begin() + dim, entry_shape.end());
        Tensor out = first_dev.is_cpu()
            ? alloc_dense_cpu_view_out(out_shape, first_dtype)
            : Tensor::empty(out_shape, first_dtype, first_dev);
        const size_t elem_bytes = out.itemsize();
        if (out.numel() > 0 && elem_bytes > 0) {
            int64_t outer = 1;
            for (int64_t d = 0; d < dim; ++d) outer *= entry_shape[static_cast<size_t>(d)];
            int64_t inner = 1;
            for (int64_t d = dim; d < ndim; ++d) inner *= entry_shape[static_cast<size_t>(d)];
            const int64_t nsrc = static_cast<int64_t>(tensors.size());
            const char* srcs_stack[16];
            int64_t sizes_stack[16];
            std::vector<const char*> srcs_heap;
            std::vector<int64_t> sizes_heap;
            const char** srcs = srcs_stack;
            int64_t* sizes = sizes_stack;
            if (nsrc > 16) {
                srcs_heap.resize(static_cast<size_t>(nsrc));
                sizes_heap.resize(static_cast<size_t>(nsrc));
                srcs = srcs_heap.data();
                sizes = sizes_heap.data();
            }
            for (int64_t i = 0; i < nsrc; ++i) {
                srcs[i] = static_cast<const char*>(tensors[static_cast<size_t>(i)].data_ptr());
                sizes[i] = 1;
            }
            cat_runs_bytes(static_cast<char*>(out.data_ptr()), srcs, sizes,
                           nsrc, outer, inner * static_cast<int64_t>(elem_bytes), nsrc);
            return out;
        }
        return out;
    }

    std::vector<Tensor> unsqueezed;
    unsqueezed.reserve(tensors.size());
    for (const auto& t : tensors) {
        unsqueezed.push_back(t.unsqueeze(dim));
    }
    return cat_kernel(unsqueezed, dim);
}


// --- Splitting Ops ---

std::vector<Tensor> split_kernel(const Tensor& self, int64_t split_size, int64_t dim) {
    if (self.dim() == 0) {
        TP_THROW(RuntimeError, "split expects at least a 1-dimensional tensor");
    }
    if (split_size < 0) {
        TP_THROW(RuntimeError, "split expects split_size be non-negative, but got split_size=",
                 split_size);
    }
    dim = join_detail::wrap_dim(dim, self.dim());
    const int64_t dim_size = self.size(dim);
    if (!(split_size > 0 || dim_size == 0)) {
        TP_THROW(RuntimeError, "split_size can only be 0 if dimension size is 0, "
                 "but got dimension size of ", dim_size);
    }
    // split_size == 0 && dim_size == 0 yields exactly one empty split.
    int64_t num_splits = 1;
    int64_t last_split_size = 0;
    if (split_size != 0) {
        const int64_t quotient = dim_size / split_size;
        const int64_t remainder = dim_size % split_size;
        num_splits = std::max<int64_t>(quotient + (remainder != 0 ? 1 : 0), 1);
        last_split_size =
            (dim_size != 0 && remainder == 0) ? split_size : remainder;
    }
    std::vector<Tensor> result;
    result.reserve(num_splits);
    for (int64_t i = 0; i < num_splits; ++i) {
        const int64_t length = i < num_splits - 1 ? split_size : last_split_size;
        result.push_back(self.slice(dim, i * split_size, i * split_size + length));
    }
    return result;
}


std::vector<Tensor> split_sizes_kernel(const Tensor& self, const std::vector<int64_t>& split_sizes, int64_t dim) {
    if (self.dim() == 0) {
        TP_THROW(RuntimeError, "split expects at least a 1-dimensional tensor");
    }
    dim = join_detail::wrap_dim(dim, self.dim());
    const int64_t dim_size = self.size(dim);

    std::vector<Tensor> result;
    result.reserve(split_sizes.size());
    int64_t start_idx = 0;
    for (const auto length : split_sizes) {
        if (length < 0) {
            TP_THROW(RuntimeError, "split_with_sizes expects split_sizes have only non-negative "
                     "entries, but got split_sizes=", join_detail::fmt_sizes(split_sizes));
        }
        if (length > dim_size - start_idx) {
            TP_THROW(RuntimeError,
                     "split_with_sizes expects split_sizes to sum exactly to ",
                     dim_size, " (input tensor's size at dimension ", dim,
                     ")");
        }
        result.push_back(self.slice(dim, start_idx, start_idx + length));
        start_idx += length;
    }
    if (start_idx != dim_size) {
        TP_THROW(RuntimeError, "split_with_sizes expects split_sizes to sum exactly to ",
                 dim_size, " (input tensor's size at dimension ", dim,
                 "), but got split_sizes=", join_detail::fmt_sizes(split_sizes));
    }
    return result;
}


std::vector<Tensor> chunk_kernel(const Tensor& self, int64_t chunks, int64_t dim) {
    // still produce `chunks` empty chunks, so it routes through split_with_sizes.
    if (self.dim() == 0) {
        TP_THROW(RuntimeError, "chunk expects at least a 1-dimensional tensor");
    }
    if (chunks <= 0) {
        TP_THROW(RuntimeError, "chunk expects `chunks` to be greater than 0, got: ", chunks);
    }
    dim = join_detail::wrap_dim(dim, self.dim());
    const int64_t dim_size = self.size(dim);
    const int64_t split_size =
        dim_size / chunks + (dim_size % chunks != 0 ? 1 : 0);
    if (split_size == 0 && dim_size == 0) {
        std::vector<int64_t> split_sizes(static_cast<size_t>(chunks), 0);
        split_sizes[static_cast<size_t>(chunks - 1)] = split_size - (split_size * chunks - dim_size);
        return split_sizes_kernel(self, split_sizes, dim);
    }
    return split_kernel(self, split_size, dim);
}


Tensor reshape_kernel(const Tensor& self, const std::vector<int64_t>& shape) {
    // whenever the layout admits the view (computeStride), otherwise it is a
    // the ambiguous 0-element -1 case that used to divide by zero).
    if (self.is_sparse()) {
        TP_THROW(RuntimeError, "reshape is not implemented for sparse tensors");
    }
    std::vector<int64_t> inferred = SizesAndStrides::infer_size(shape, self.numel());
    auto stride = SizesAndStrides::compute_view_strides(
        static_cast<std::vector<int64_t>>(self.shape()), self.strides(), inferred);
    if (stride.has_value()) {
        return self.as_strided(inferred, *stride);
    }
    // The clone must be explicitly contiguous: clone() with Preserve keeps
    // non-overlapping-and-dense strides (e.g. transposed), which the
    // subsequent view would reject.
    return self.clone(static_cast<int64_t>(MemoryFormat::Contiguous)).view(inferred);
}


std::vector<Tensor> unbind_kernel(const Tensor& self, int64_t dim) {
    if (self.is_nested()) {
        return composite::nested_unbind(self, dim);
    }
    // scalar wrapping, then size() raises the no-dimensions error for 0-d.
    const int64_t ndim = self.dim();
    int64_t d;
    if (ndim == 0) {
        if (dim < -1 || dim > 0) {
            TP_THROW(IndexError, "Dimension out of range (expected to be in range of [-1, 0], but got ", dim, ")");
        }
        TP_THROW(IndexError, "Dimension specified as ", 0, " but tensor has no dimensions");
    }
    d = join_detail::wrap_dim(dim, ndim);
    std::vector<Tensor> result;
    int64_t size_dim = self.size(d);
    result.reserve(size_dim);
    for (int64_t i = 0; i < size_dim; ++i) {
        result.push_back(self.select(d, i));
    }
    return result;
}

Tensor permute_backward_kernel(const Tensor& grad, const Tensor& self, const std::vector<int64_t>& dims) {
    int64_t ndim = grad.dim();
    if (dims.size() != (size_t)ndim) {
        TP_THROW(RuntimeError, "permute_backward: dims size mismatch");
    }
    std::vector<int64_t> inv_dims(ndim);
    for (int64_t i = 0; i < ndim; ++i) {
        inv_dims[dims[i]] = i;
    }
    return grad.permute(inv_dims);
}

Tensor squeeze_backward_kernel(const Tensor& grad, const Tensor& self) {
    return grad.reshape(static_cast<std::vector<int64_t>>(self.shape()));
}

Tensor diagonal_kernel(const Tensor& self, int64_t offset, int64_t dim1, int64_t dim2) {
    const int64_t ndim = self.dim();
    const int64_t dim1_ = dim1, dim2_ = dim2;
    dim1 = join_detail::wrap_dim_scalar(dim1, ndim);
    dim2 = join_detail::wrap_dim_scalar(dim2, ndim);
    if (dim1 == dim2) {
        TP_THROW(RuntimeError, "diagonal dimensions cannot be identical ",
                 dim1_, ", ", dim2_);
    }

    const int64_t size1 = self.size(dim1);
    const int64_t size2 = self.size(dim2);
    const int64_t stride1 = self.stride(dim1);
    const int64_t stride2 = self.stride(dim2);

    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    sizes.reserve(ndim - 1);
    strides.reserve(ndim - 1);
    for (int64_t i = 0; i < ndim; ++i) {
        if (i != dim1 && i != dim2) {
            sizes.push_back(self.size(i));
            strides.push_back(self.stride(i));
        }
    }

    int64_t diag_size;
    int64_t new_offset = static_cast<int64_t>(self.unsafeGetTensorImpl()->storage_offset());
    if (offset >= 0) {
        diag_size = offset < size2 ? std::min(size1, size2 - offset) : 0;
    } else if (offset == std::numeric_limits<int64_t>::min()) {
        diag_size = 0;
    } else {
        const int64_t offset_abs = -offset;
        diag_size = offset_abs < size1 ? std::min(size1 - offset_abs, size2) : 0;
    }
    // Out-of-range offsets keep an empty view at the original storage offset.
    if (diag_size != 0) {
        if (offset >= 0) {
            if (diagonal_mul_overflow(offset, stride2)) {
                TP_THROW(ValueError, "diagonal storage offset overflow");
            }
            new_offset = diagonal_add_checked(new_offset, offset * stride2);
        } else {
            const int64_t offset_abs = -offset;
            if (diagonal_mul_overflow(offset_abs, stride1)) {
                TP_THROW(ValueError, "diagonal storage offset overflow");
            }
            new_offset = diagonal_add_checked(new_offset, offset_abs * stride1);
        }
    }
    sizes.push_back(diag_size);
    if ((stride2 > 0 && stride1 > std::numeric_limits<int64_t>::max() - stride2) ||
        (stride2 < 0 && stride1 < std::numeric_limits<int64_t>::min() - stride2)) {
        TP_THROW(ValueError, "diagonal stride overflow");
    }
    strides.push_back(stride1 + stride2);
    return self.as_strided(sizes, strides, new_offset);
}

Tensor as_strided_cpu(const Tensor& self, const std::vector<int64_t>& size,
                      const std::vector<int64_t>& stride,
                      std::optional<int64_t> storage_offset) {
    quantized::check_quantized_strides(self);
    return self.as_strided(size, stride, storage_offset);
}

Tensor diagonal_backward_kernel(const Tensor& grad, const std::vector<int64_t>& input_sizes,
                                int64_t offset, int64_t dim1, int64_t dim2) {
    Tensor result = Tensor::zeros(input_sizes, grad.dtype(), grad.device());
    Tensor diag_view = diagonal_kernel(result, offset, dim1, dim2);
    if (diag_view.numel() != grad.numel()) {
        TP_THROW(RuntimeError, "diagonal_backward: gradient shape mismatch");
    }
    diag_view.copy_(grad.reshape(static_cast<std::vector<int64_t>>(diag_view.shape())));
    return result;
}

Tensor movedim_kernel(const Tensor& self, const std::vector<int64_t>& source,
                      const std::vector<int64_t>& destination) {
    // Normalize source and destination axes before constructing the moved view.
    const int64_t ndim = self.dim();
    if (source.size() != destination.size()) {
        TP_THROW(RuntimeError, "movedim: Invalid source or destination dims: source (",
                 join_detail::fmt_sizes(source),
                 " dims) should contain the same number of dims as destination (",
                 join_detail::fmt_sizes(destination), " dims)");
    }
    // Common single-axis movedim fast path (e.g. movedim(a, 1, -1)).
    if (source.size() == 1) {
        const int64_t s = join_detail::wrap_dim_scalar(source[0], ndim);
        const int64_t d = join_detail::wrap_dim_scalar(destination[0], ndim);
        if (ndim == 0) {
            return self.as_strided(static_cast<std::vector<int64_t>>(self.shape()),
                                   self.strides());
        }
        const IntArrayRef in_sizes = self.sizes();
        const IntArrayRef in_strides = self.unsafeGetTensorImpl()->strides();
        std::vector<int64_t> new_sizes(static_cast<size_t>(ndim));
        std::vector<int64_t> new_strides(static_cast<size_t>(ndim));
        int64_t cursor = 0;
        for (int64_t i = 0; i < ndim; ++i) {
            int64_t from;
            if (i == d) {
                from = s;
            } else {
                if (cursor == s) ++cursor;
                from = cursor++;
            }
            new_sizes[static_cast<size_t>(i)] = in_sizes[static_cast<size_t>(from)];
            new_strides[static_cast<size_t>(i)] = in_strides[static_cast<size_t>(from)];
        }
        return self.as_strided(new_sizes, new_strides);
    }

    std::vector<int64_t> src(source), dst(destination);
    for (auto& d : src) d = join_detail::wrap_dim_scalar(d, ndim);
    for (auto& d : dst) d = join_detail::wrap_dim_scalar(d, ndim);
    auto all_unique = [](std::vector<int64_t> dims) {
        std::sort(dims.begin(), dims.end());
        return std::adjacent_find(dims.begin(), dims.end()) == dims.end();
    };
    if (!all_unique(src)) {
        TP_THROW(RuntimeError, "movedim: repeated dim in `source` (",
                 join_detail::fmt_sizes(source), ")");
    }
    if (!all_unique(dst)) {
        TP_THROW(RuntimeError, "movedim: repeated dim in `destination` (",
                 join_detail::fmt_sizes(destination), ")");
    }
    // handle the case of scalar tensor as a no-op
    if (ndim == 0) {
        return self.as_strided(static_cast<std::vector<int64_t>>(self.shape()),
                               self.strides());
    }

    std::vector<bool> src_seen(ndim, false), dst_seen(ndim, false);
    for (const int64_t d : src) src_seen[d] = true;
    for (const int64_t d : dst) dst_seen[d] = true;

    // Destination slots take the moved dimensions in order; every other slot
    // keeps its original dimension, preserving ascending input order.
    std::vector<int64_t> permutation(ndim, -1);
    for (size_t k = 0; k < src.size(); ++k) permutation[dst[k]] = src[k];
    int64_t cursor = 0;
    for (int64_t i = 0; i < ndim; ++i) {
        if (!dst_seen[i]) {
            while (src_seen[cursor]) ++cursor;
            permutation[i] = cursor++;
        }
    }
    return permute_kernel(self, permutation);
}

// --- select / slice / contiguous -------------------------------------------
// Thin dispatcher wrappers over the shared detail implementations so
// generated Python bindings route through the standard redispatch path.
// Their autograd counterparts are derivatives.yaml formulas calling the
// *_backward kernels.  Sparse layouts are rejected explicitly where the
// stride math would silently corrupt sparse storage.
Tensor clone_kernel(const Tensor& self, std::optional<int64_t> memory_format) {
    if (self.defined() && !self.is_sparse() && !self.is_nested() && !self.is_conj() &&
        self.device().is_cpu() && !self.unsafeGetTensorImpl()->has_quantizer() &&
        subByteElementPerByte(self.dtype()) == 1) {
        const MemoryFormat fmt = memory_format.has_value()
            ? static_cast<MemoryFormat>(*memory_format)
            : MemoryFormat::Preserve;
        const bool can_fast_clone =
            (fmt == MemoryFormat::Preserve && has_canonical_contiguous_strides(self)) ||
            (fmt == MemoryFormat::Contiguous && is_row_major_contiguous_view(self));
        if (can_fast_clone) {
            const IntArrayRef sz = self.sizes();
            const size_t nbytes = static_cast<size_t>(self.numel()) * self.itemsize();
            Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
            auto out_impl = make_intrusive<TensorImpl>(
                std::move(storage),
                std::vector<int64_t>(sz.begin(), sz.end()),
                self.dtype());
            Tensor out(std::move(out_impl));
            if (nbytes > 0) {
                fast_clone_copy_bytes(out.data_ptr(), self.data_ptr(), nbytes);
            }
            return out;
        }
    }
    std::optional<MemoryFormat> format;
    if (memory_format.has_value()) {
        format = static_cast<MemoryFormat>(*memory_format);
    }
    return tensorplay::detail::clone_impl(self, format);
}

Tensor slice_kernel(const Tensor& self, int64_t dim,
                    std::optional<int64_t> start,
                    std::optional<int64_t> end, int64_t step) {
    if (self.is_sparse()) {
        TP_THROW(RuntimeError, "slice() is not supported for sparse COO tensors");
    }
    // already normalizes negatives and clamps overflow.
    return self.slice(dim, start.value_or(0),
                      end.value_or(std::numeric_limits<int64_t>::max()), step);
}

Tensor contiguous_kernel(const Tensor& self, int64_t memory_format) {
    return tensorplay::detail::contiguous_impl(self, memory_format);
}

Tensor select_backward_kernel(const Tensor& grad_output, const Tensor& self,
                              int64_t dim, int64_t index) {
    if (self.is_sparse()) {
        TP_THROW(RuntimeError, "select(): gradient w.r.t. sparse COO tensors is not supported");
    }
    // Zero everywhere except the selected index along `dim`.
    Tensor grad_input = Tensor::zeros(
        static_cast<std::vector<int64_t>>(self.shape()),
        grad_output.dtype(), grad_output.device());
    grad_input.select(dim, index).copy_(grad_output);
    return grad_input;
}

Tensor slice_backward_kernel(const Tensor& grad_output, const Tensor& self,
                             int64_t dim, std::optional<int64_t> start,
                             std::optional<int64_t> end, int64_t step) {
    if (self.is_sparse()) {
        TP_THROW(RuntimeError, "slice(): gradient w.r.t. sparse COO tensors is not supported");
    }
    Tensor out(self.shape(), grad_output.dtype(), grad_output.device());
    out.zero_();
    out.slice(dim, start.value_or(0),
              end.value_or(std::numeric_limits<int64_t>::max()), step)
        .copy_(grad_output);
    return out;
}


Tensor vstack_kernel(const std::vector<Tensor>& tensors) {
    if (tensors.empty()) {
        TP_THROW(RuntimeError, "vstack expects a non-empty TensorList");
    }
    // Fast direct CPU path when autograd is inactive: bypasses atleast_2d
    // view creation, TensorList vector copies, Tensor::cat dispatch, and
    // ops::empty dispatch.
    if (!any_tensor_requires_grad(tensors)) {
        const size_t n = tensors.size();
        const Tensor& t0 = tensors[0];
        const DType dt = t0.dtype();
        const int64_t nd0 = t0.dim();
        if (t0.device().is_cpu() && !isQuantizedType(dt) &&
            subByteElementPerByte(dt) == 1 && !t0.is_sparse() && !t0.is_nested() &&
            !t0.is_conj() && !t0.unsafeGetTensorImpl()->has_quantizer() &&
            nd0 >= 1 && !join_detail::should_skip(t0) &&
            is_row_major_contiguous_view(t0)) {
            const IntArrayRef sz0 = t0.sizes();
            bool fast_ok = true;
            if (nd0 >= 2) {
                int64_t dim0_sum = sz0[0];
                for (size_t i = 1; i < n; ++i) {
                    const Tensor& ti = tensors[i];
                    if (ti.device() != t0.device() || ti.dtype() != dt ||
                        ti.dim() != nd0 || ti.is_sparse() || ti.is_nested() ||
                        ti.is_conj() || ti.unsafeGetTensorImpl()->has_quantizer() ||
                        join_detail::should_skip(ti) || !is_row_major_contiguous_view(ti)) {
                        fast_ok = false;
                        break;
                    }
                    const IntArrayRef szi = ti.sizes();
                    for (int64_t d = 1; d < nd0; ++d) {
                        if (szi[static_cast<size_t>(d)] != sz0[static_cast<size_t>(d)]) {
                            fast_ok = false;
                            break;
                        }
                    }
                    if (!fast_ok) break;
                    dim0_sum = checked_shape_add(dim0_sum, szi[0], "cat");
                }
                if (fast_ok) {
                    std::vector<int64_t> out_shape(sz0.begin(), sz0.end());
                    out_shape[0] = dim0_sum;
                    Tensor out = alloc_dense_cpu_view_out(out_shape, dt);
                    const int64_t elem_bytes = static_cast<int64_t>(elementSize(dt));
                    int64_t inner = 1;
                    for (int64_t d = 1; d < nd0; ++d) inner *= sz0[static_cast<size_t>(d)];
                    const int64_t inner_bytes = inner * elem_bytes;
                    const int64_t total_bytes = dim0_sum * inner_bytes;
                    if (total_bytes > 0) {
                        if (n == 2 && total_bytes <= 131072) {
                            char* dp = static_cast<char*>(out.data_ptr());
                            const size_t b0 = static_cast<size_t>(sz0[0] * inner_bytes);
                            const size_t b1 = static_cast<size_t>(tensors[1].size(0) * inner_bytes);
                            if (b0 > 0) std::memcpy(dp, t0.data_ptr(), b0);
                            if (b1 > 0) std::memcpy(dp + b0, tensors[1].data_ptr(), b1);
                            return out;
                        }
                        const char* srcs_stack[16];
                        int64_t sizes_stack[16];
                        std::vector<const char*> srcs_heap;
                        std::vector<int64_t> sizes_heap;
                        const char** srcs = srcs_stack;
                        int64_t* sizes = sizes_stack;
                        if (n > 16u) {
                            srcs_heap.resize(n);
                            sizes_heap.resize(n);
                            srcs = srcs_heap.data();
                            sizes = sizes_heap.data();
                        }
                        for (size_t i = 0; i < n; ++i) {
                            srcs[i] = static_cast<const char*>(tensors[i].data_ptr());
                            sizes[i] = tensors[i].size(0);
                        }
                        cat_runs_bytes(static_cast<char*>(out.data_ptr()), srcs, sizes,
                                       static_cast<int64_t>(n), 1, inner_bytes, dim0_sum);
                    }
                    return out;
                }
            } else {
                // All 1D tensors of matching length -> (n, L)
                const int64_t L = sz0[0];
                for (size_t i = 1; i < n; ++i) {
                    const Tensor& ti = tensors[i];
                    if (ti.device() != t0.device() || ti.dtype() != dt ||
                        ti.dim() != 1 || ti.size(0) != L || ti.is_sparse() ||
                        ti.is_nested() || ti.is_conj() ||
                        ti.unsafeGetTensorImpl()->has_quantizer() ||
                        !is_row_major_contiguous_view(ti)) {
                        fast_ok = false;
                        break;
                    }
                }
                if (fast_ok) {
                    Tensor out = alloc_dense_cpu_view_out({static_cast<int64_t>(n), L}, dt);
                    const int64_t inner_bytes = L * static_cast<int64_t>(elementSize(dt));
                    const int64_t total_bytes = static_cast<int64_t>(n) * inner_bytes;
                    if (total_bytes > 0) {
                        if (n == 2 && total_bytes <= 131072) {
                            char* dp = static_cast<char*>(out.data_ptr());
                            std::memcpy(dp, t0.data_ptr(), static_cast<size_t>(inner_bytes));
                            std::memcpy(dp + inner_bytes, tensors[1].data_ptr(),
                                        static_cast<size_t>(inner_bytes));
                            return out;
                        }
                        const char* srcs_stack[16];
                        int64_t sizes_stack[16];
                        std::vector<const char*> srcs_heap;
                        std::vector<int64_t> sizes_heap;
                        const char** srcs = srcs_stack;
                        int64_t* sizes = sizes_stack;
                        if (n > 16u) {
                            srcs_heap.resize(n);
                            sizes_heap.resize(n);
                            srcs = srcs_heap.data();
                            sizes = sizes_heap.data();
                        }
                        for (size_t i = 0; i < n; ++i) {
                            srcs[i] = static_cast<const char*>(tensors[i].data_ptr());
                            sizes[i] = 1;
                        }
                        cat_runs_bytes(static_cast<char*>(out.data_ptr()), srcs, sizes,
                                       static_cast<int64_t>(n), 1, inner_bytes,
                                       static_cast<int64_t>(n));
                    }
                    return out;
                }
            }
        }
    }
    std::vector<Tensor> rep;
    rep.reserve(tensors.size());
    for (const auto& t : tensors) {
        if (t.dim() == 0) rep.push_back(t.reshape({1, 1}));
        else if (t.dim() == 1) rep.push_back(t.unsqueeze(0));
        else rep.push_back(t);
    }
    return Tensor::cat(rep, 0);
}

Tensor hstack_kernel(const std::vector<Tensor>& tensors) {
    if (tensors.empty()) {
        TP_THROW(RuntimeError, "hstack expects a non-empty TensorList");
    }
    if (!any_tensor_requires_grad(tensors)) {
        const size_t n = tensors.size();
        const Tensor& t0 = tensors[0];
        const DType dt = t0.dtype();
        const int64_t nd0 = t0.dim();
        if (t0.device().is_cpu() && !isQuantizedType(dt) &&
            subByteElementPerByte(dt) == 1 && !t0.is_sparse() && !t0.is_nested() &&
            !t0.is_conj() && !t0.unsafeGetTensorImpl()->has_quantizer() &&
            nd0 >= 1 && !join_detail::should_skip(t0) &&
            is_row_major_contiguous_view(t0)) {
            const int64_t cat_dim = (nd0 == 1) ? 0 : 1;
            const IntArrayRef sz0 = t0.sizes();
            bool fast_ok = true;
            int64_t cat_sum = sz0[static_cast<size_t>(cat_dim)];
            for (size_t i = 1; i < n; ++i) {
                const Tensor& ti = tensors[i];
                if (ti.device() != t0.device() || ti.dtype() != dt ||
                    ti.dim() != nd0 || ti.is_sparse() || ti.is_nested() ||
                    ti.is_conj() || ti.unsafeGetTensorImpl()->has_quantizer() ||
                    join_detail::should_skip(ti) || !is_row_major_contiguous_view(ti)) {
                    fast_ok = false;
                    break;
                }
                const IntArrayRef szi = ti.sizes();
                for (int64_t d = 0; d < nd0; ++d) {
                    if (d == cat_dim) continue;
                    if (szi[static_cast<size_t>(d)] != sz0[static_cast<size_t>(d)]) {
                        fast_ok = false;
                        break;
                    }
                }
                if (!fast_ok) break;
                cat_sum = checked_shape_add(cat_sum, szi[static_cast<size_t>(cat_dim)], "cat");
            }
            if (fast_ok) {
                std::vector<int64_t> out_shape(sz0.begin(), sz0.end());
                out_shape[static_cast<size_t>(cat_dim)] = cat_sum;
                Tensor out = alloc_dense_cpu_view_out(out_shape, dt);
                const int64_t elem_bytes = static_cast<int64_t>(elementSize(dt));
                const int64_t outer = (cat_dim == 0) ? 1 : sz0[0];
                int64_t inner = 1;
                for (int64_t d = cat_dim + 1; d < nd0; ++d) {
                    inner *= sz0[static_cast<size_t>(d)];
                }
                const int64_t inner_bytes = inner * elem_bytes;
                const int64_t total_bytes = outer * cat_sum * inner_bytes;
                if (total_bytes > 0) {
                    const char* srcs_stack[16];
                    int64_t sizes_stack[16];
                    std::vector<const char*> srcs_heap;
                    std::vector<int64_t> sizes_heap;
                    const char** srcs = srcs_stack;
                    int64_t* sizes = sizes_stack;
                    if (n > 16u) {
                        srcs_heap.resize(n);
                        sizes_heap.resize(n);
                        srcs = srcs_heap.data();
                        sizes = sizes_heap.data();
                    }
                    for (size_t i = 0; i < n; ++i) {
                        srcs[i] = static_cast<const char*>(tensors[i].data_ptr());
                        sizes[i] = tensors[i].size(cat_dim);
                    }
                    cat_runs_bytes(static_cast<char*>(out.data_ptr()), srcs, sizes,
                                   static_cast<int64_t>(n), outer, inner_bytes, cat_sum);
                }
                return out;
            }
        }
    }
    std::vector<Tensor> rep;
    rep.reserve(tensors.size());
    for (const auto& t : tensors) {
        rep.push_back(t.dim() == 0 ? t.reshape({1}) : t);
    }
    if (rep[0].dim() == 1) return Tensor::cat(rep, 0);
    return Tensor::cat(rep, 1);
}

TENSORPLAY_LIBRARY_IMPL(CPU, ViewKernels) {
    m.impl("view_as_real", view_as_real_cpu);
    m.impl("view_as_complex", view_as_complex_cpu);
    m.impl("is_complex", is_complex_cpu);
    m.impl("transpose", transpose_kernel);
    m.impl("t", t_kernel);
    m.impl("permute", permute_kernel);
    m.impl("permute_backward", permute_backward_kernel);
    m.impl("squeeze", squeeze_kernel);
    m.impl("squeeze_backward", squeeze_backward_kernel);
    m.impl("squeeze.dim", squeeze_dim_kernel);
    m.impl("squeeze.dims", squeeze_dims_kernel);
    m.impl("unsqueeze", unsqueeze_kernel);
    m.impl("clone", clone_kernel);
    m.impl("slice.Tensor", slice_kernel);
    m.impl("contiguous", contiguous_kernel);
    m.impl("select_backward", select_backward_kernel);
    m.impl("slice_backward", slice_backward_kernel);
    m.impl("diagonal", diagonal_kernel);
    m.impl("diagonal_backward", diagonal_backward_kernel);
    m.impl("movedim", movedim_kernel);
    m.impl("cat", cat_kernel);
    m.impl("stack", stack_kernel);
    m.impl("hstack", hstack_kernel);
    m.impl("vstack", vstack_kernel);
    m.impl("split", split_kernel);
    m.impl("split.sizes", split_sizes_kernel);
    m.impl("chunk", chunk_kernel);
    m.impl("reshape", reshape_kernel);
    m.impl("as_strided", as_strided_cpu);
    m.impl("unbind", unbind_kernel);
}

// The out-of-tree device slot shares the kernels above that only rewrite
// sizes, strides and storage offsets: they never read element data, so
// they serve any device whose tensors carry ordinary strided storage.
TENSORPLAY_LIBRARY_IMPL(PrivateUse1, ViewKernelsPrivateUse1) {
    m.impl("view_as_real", view_as_real_cpu);
    m.impl("view_as_complex", view_as_complex_cpu);
    m.impl("transpose", transpose_kernel);
    m.impl("t", t_kernel);
    m.impl("permute", permute_kernel);
    m.impl("permute_backward", permute_backward_kernel);
    m.impl("squeeze", squeeze_kernel);
    m.impl("squeeze_backward", squeeze_backward_kernel);
    m.impl("squeeze.dim", squeeze_dim_kernel);
    m.impl("squeeze.dims", squeeze_dims_kernel);
    m.impl("unsqueeze", unsqueeze_kernel);
    m.impl("slice.Tensor", slice_kernel);
    m.impl("select_backward", select_backward_kernel);
    m.impl("slice_backward", slice_backward_kernel);
    m.impl("diagonal", diagonal_kernel);
    m.impl("diagonal_backward", diagonal_backward_kernel);
    m.impl("movedim", movedim_kernel);
    m.impl("split", split_kernel);
    m.impl("split.sizes", split_sizes_kernel);
    m.impl("chunk", chunk_kernel);
    m.impl("reshape", reshape_kernel);
    m.impl("unbind", unbind_kernel);
}

// A sparse self derives the sparse dispatch key, so sparse layout cloning
// needs its own slot; clone_impl copies the sparse metadata alongside the
// values buffer.
TENSORPLAY_LIBRARY_IMPL(SparseCPU, ViewSparseKernels) {
    m.impl("clone", clone_kernel);
}

} // namespace cpu
} // namespace tensorplay
