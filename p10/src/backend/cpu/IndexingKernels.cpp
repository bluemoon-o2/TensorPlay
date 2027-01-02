#include "QuantTensorOperators.h"
// High-throughput indexing, masking, scan, and sorting operators.
#include "Macros.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Utils.h"
#include "Exception.h"
#include "GradMode.h"
#include "Half.h"
#include "BFloat16.h"
#include "Parallel.h"
#include "Bucketization.h"
#include "cpu/ComplexUnary.h"
#include "cpu/VecReducedMath.h"
#include "cpu/vec/vec.h"
#include "../IndexCopyShared.h"

#include <tuple>
#include <vector>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

namespace {

// RAII over thread-local GradMode for mutation-free sections.
struct NoGradGuard {
    bool prev;
    NoGradGuard() : prev(GradMode::is_enabled()) { GradMode::set_enabled(false); }
    ~NoGradGuard() { GradMode::set_enabled(prev); }
};

inline int64_t wrap_dim(int64_t dim, int64_t ndim) {
    const int64_t original = dim;
    if (dim < 0) dim += ndim;
    if (dim < 0 || dim >= ndim) {
        TP_THROW(IndexError, "Dimension out of range (expected to be in range of [",
                 -ndim, ", ", ndim - 1, "], but got ", original, ")");
    }
    return dim;
}

// Bumps a counter that other threads bump too. Feature-detect atomic_ref:
// toolchains whose standard library predates it (Xcode 15's libc++) view the
// counter as std::atomic<T>, which shares the representation of a lock-free
// integer.
template <typename T>
inline void relaxed_increment(T& counter) {
#if defined(__cpp_lib_atomic_ref) && __cpp_lib_atomic_ref >= 201806L
    std::atomic_ref<T>(counter).fetch_add(1, std::memory_order_relaxed);
#else
    reinterpret_cast<std::atomic<T>&>(counter).fetch_add(1, std::memory_order_relaxed);
#endif
}

// Warms the line holding `p` for a read.  The prefetch is a pure latency
// hint; the loops are correct without it, so compilers without the builtin
// skip it.
inline void prefetch_read(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

inline int64_t wrap_scan_dim(int64_t dim, int64_t ndim) {
    if (ndim == 0) {
        if (dim == -1 || dim == 0) return 0;
        TP_THROW(IndexError,
                 "Dimension out of range for a scalar tensor (expected -1 or 0, but got ",
                 dim, ")");
    }
    return wrap_dim(dim, ndim);
}

inline void outer_inner(const std::vector<int64_t>& shape, int64_t dim,
                        int64_t& outer, int64_t& inner) {
    outer = 1; inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= shape[i];
    for (int64_t i = dim + 1; i < static_cast<int64_t>(shape.size()); ++i) inner *= shape[i];
}

// Validates an index tensor against [0, upper_bound).  With
// ``wrap_negative`` the accepted range is [-upper_bound, upper_bound) and
// negative values are returned wrapped into range (operators that count
// from the end: take, index_fill).
Tensor normalize_index_cpu(const Tensor& index, int64_t upper_bound,
                           const char* op, bool wrap_negative = false) {
    Tensor index_c = (index.dtype() == DType::Int64)
        ? index.contiguous()
        : index.to(DType::Int64).contiguous();
    const int64_t lower_bound = wrap_negative ? -upper_bound : 0;
    // A negative index is counted from the end, so the values are rewritten
    // in place; without one they are read where they are, and a copy of the
    // whole index is spared.
    std::atomic<bool> has_negative{false};
    // A small index scans serially: dispatching the walk to the pool costs
    // more than the scan itself.
    const int64_t n_idx = index_c.numel();
    auto scan = [&](int64_t begin, int64_t end) {
        const int64_t* values = index_c.data_ptr<int64_t>();
        for (int64_t i = begin; i < end; ++i) {
            const int64_t value = values[i];
            if (value < lower_bound || value >= upper_bound) {
                TP_THROW(IndexError, op, ": index out of range");
            }
            if (value < 0) has_negative.store(true, std::memory_order_relaxed);
        }
    };
    if (n_idx > GRAIN_SIZE) {
        parallel_for(0, n_idx, GRAIN_SIZE, scan);
    } else {
        scan(0, n_idx);
    }
    if (!has_negative.load(std::memory_order_relaxed)) return index_c;
    index_c = index_c.clone();
    int64_t* values = index_c.data_ptr<int64_t>();
    auto wrap = [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            if (values[i] < 0) values[i] += upper_bound;
        }
    };
    if (n_idx > GRAIN_SIZE) {
        parallel_for(0, n_idx, GRAIN_SIZE, wrap);
    } else {
        wrap(0, n_idx);
    }
    return index_c;
}

// The index of a walk, ready to be read: whole numbers in one piece.  The
// values are checked where the walk reads them, so an index of many values
// is not walked a second time.
static Tensor prepare_index_cpu(const Tensor& index) {
    return index.dtype() == DType::Int64 ? index.contiguous()
                                          : index.to(DType::Int64).contiguous();
}

// True when every dimension strictly after `dim` is broadcast (stride 0 or
// extent 1), so every inner column along those dimensions shares one index per
// (outer, dim) coordinate.
static bool is_broadcast_inner_index(const Tensor& index, int64_t dim) {
    const int64_t nd = index.dim();
    if (dim + 1 >= nd || index.numel() == 0) return false;
    for (int64_t d = dim + 1; d < nd; ++d) {
        if (index.size(d) > 1 && index.stride(d) != 0) return false;
    }
    return true;
}

// Collapse a broadcast-inner index tensor to contiguous int64 storage of shape
// [outer * dim_size].  For the common dim==0 contiguous 1-D expanded view
// (stride(0)==1), returns a zero-copy pointer directly into `index`.
static const int64_t* prepare_broadcast_inner_index_cpu(
    const Tensor& index, int64_t dim, Tensor& owner) {
    if (dim == 0 && index.dtype() == DType::Int64 && index.stride(0) == 1) {
        return index.data_ptr<int64_t>();
    }
    Tensor collapsed = index;
    for (int64_t d = index.dim() - 1; d > dim; --d) {
        collapsed = collapsed.select(d, 0);
    }
    owner = prepare_index_cpu(collapsed);
    return owner.data_ptr<int64_t>();
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw"), noinline))
static void masked_fill_u32_avx512(const uint32_t* __restrict s,
                                   const uint8_t* __restrict m,
                                   uint32_t v, uint32_t* __restrict d,
                                   int64_t b, int64_t e) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i fill = _mm512_set1_epi32(static_cast<int32_t>(v));
    int64_t i = b;
    for (; i + 64 <= e; i += 64) {
        const __m512i mv = _mm512_loadu_si512(reinterpret_cast<const void*>(m + i));
        const uint64_t k64 = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(mv, zero));
        const __mmask16 k0 = static_cast<__mmask16>(k64 & 0xFFFFu);
        const __mmask16 k1 = static_cast<__mmask16>((k64 >> 16) & 0xFFFFu);
        const __mmask16 k2 = static_cast<__mmask16>((k64 >> 32) & 0xFFFFu);
        const __mmask16 k3 = static_cast<__mmask16>(k64 >> 48);
        const __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i + 0));
        const __m512i s1 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i + 16));
        const __m512i s2 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i + 32));
        const __m512i s3 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i + 48));
        _mm512_storeu_si512(reinterpret_cast<void*>(d + i +  0), _mm512_mask_mov_epi32(s0, k0, fill));
        _mm512_storeu_si512(reinterpret_cast<void*>(d + i + 16), _mm512_mask_mov_epi32(s1, k1, fill));
        _mm512_storeu_si512(reinterpret_cast<void*>(d + i + 32), _mm512_mask_mov_epi32(s2, k2, fill));
        _mm512_storeu_si512(reinterpret_cast<void*>(d + i + 48), _mm512_mask_mov_epi32(s3, k3, fill));
    }
    for (; i < e; ++i) d[i] = m[i] ? v : s[i];
}

__attribute__((target("avx512f,avx512bw"), noinline))
static void masked_fill_u64_avx512(const uint64_t* __restrict s,
                                   const uint8_t* __restrict m,
                                   uint64_t v, uint64_t* __restrict d,
                                   int64_t b, int64_t e) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i fill = _mm512_set1_epi64(static_cast<long long>(v));
    int64_t i = b;
    for (; i + 64 <= e; i += 64) {
        const __m512i mv = _mm512_loadu_si512(reinterpret_cast<const void*>(m + i));
        const uint64_t k64 = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(mv, zero));
        for (int g = 0; g < 8; ++g) {
            const __mmask8 kg = static_cast<__mmask8>((k64 >> (g * 8)) & 0xFFu);
            const __m512i sg = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i + g * 8));
            _mm512_storeu_si512(reinterpret_cast<void*>(d + i + g * 8),
                                _mm512_mask_mov_epi64(sg, kg, fill));
        }
    }
    for (; i < e; ++i) d[i] = m[i] ? v : s[i];
}

__attribute__((target("avx2"), noinline))
static void masked_fill_u32_avx2(const uint32_t* __restrict s,
                                 const uint8_t* __restrict m,
                                 uint32_t v, uint32_t* __restrict d,
                                 int64_t b, int64_t e) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i fill = _mm256_set1_epi32(static_cast<int32_t>(v));
    int64_t i = b;
    for (; i + 8 <= e; i += 8) {
        const __m128i mb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(m + i));
        const __m256i mw = _mm256_cvtepu8_epi32(mb);
        const __m256i is_zero = _mm256_cmpeq_epi32(mw, zero);
        const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),
                            _mm256_blendv_epi8(fill, sv, is_zero));
    }
    for (; i < e; ++i) d[i] = m[i] ? v : s[i];
}

__attribute__((target("avx2"), noinline))
static void masked_fill_u64_avx2(const uint64_t* __restrict s,
                                 const uint8_t* __restrict m,
                                 uint64_t v, uint64_t* __restrict d,
                                 int64_t b, int64_t e) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i fill = _mm256_set1_epi64x(static_cast<long long>(v));
    int64_t i = b;
    for (; i + 4 <= e; i += 4) {
        uint32_t m4 = 0;
        std::memcpy(&m4, m + i, sizeof(m4));
        const __m128i mb = _mm_cvtsi32_si128(static_cast<int>(m4));
        const __m256i mw = _mm256_cvtepu8_epi64(mb);
        const __m256i is_zero = _mm256_cmpeq_epi64(mw, zero);
        const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),
                            _mm256_blendv_epi8(fill, sv, is_zero));
    }
    for (; i < e; ++i) d[i] = m[i] ? v : s[i];
}
#elif defined(__aarch64__)
static void masked_fill_u32_neon(const uint32_t* __restrict s,
                                 const uint8_t* __restrict m,
                                 uint32_t v, uint32_t* __restrict d,
                                 int64_t b, int64_t e) {
    const uint8x16_t zero8 = vdupq_n_u8(0);
    const uint32x4_t vval = vdupq_n_u32(v);
    int64_t i = b;
    for (; i + 16 <= e; i += 16) {
        const uint8x16_t is_zero = vceqq_u8(vld1q_u8(m + i), zero8);
        const uint16x8_t lo16 = vreinterpretq_u16_u8(vzip1q_u8(is_zero, is_zero));
        const uint16x8_t hi16 = vreinterpretq_u16_u8(vzip2q_u8(is_zero, is_zero));
        const uint32x4_t m0 = vreinterpretq_u32_u16(vzip1q_u16(lo16, lo16));
        const uint32x4_t m1 = vreinterpretq_u32_u16(vzip2q_u16(lo16, lo16));
        const uint32x4_t m2 = vreinterpretq_u32_u16(vzip1q_u16(hi16, hi16));
        const uint32x4_t m3 = vreinterpretq_u32_u16(vzip2q_u16(hi16, hi16));
        vst1q_u32(d + i +  0, vbslq_u32(m0, vld1q_u32(s + i +  0), vval));
        vst1q_u32(d + i +  4, vbslq_u32(m1, vld1q_u32(s + i +  4), vval));
        vst1q_u32(d + i +  8, vbslq_u32(m2, vld1q_u32(s + i +  8), vval));
        vst1q_u32(d + i + 12, vbslq_u32(m3, vld1q_u32(s + i + 12), vval));
    }
    for (; i < e; ++i) d[i] = m[i] ? v : s[i];
}

static void masked_fill_u64_neon(const uint64_t* __restrict s,
                                 const uint8_t* __restrict m,
                                 uint64_t v, uint64_t* __restrict d,
                                 int64_t b, int64_t e) {
    const uint8x8_t zero8 = vdup_n_u8(0);
    const uint64x2_t vval = vdupq_n_u64(v);
    int64_t i = b;
    for (; i + 8 <= e; i += 8) {
        const uint8x8_t is_zero = vceq_u8(vld1_u8(m + i), zero8);
        const uint16x8_t z16 = vreinterpretq_u16_u8(vcombine_u8(vzip1_u8(is_zero, is_zero),
                                                                vzip2_u8(is_zero, is_zero)));
        const uint32x4_t lo32 = vreinterpretq_u32_u16(vzip1q_u16(z16, z16));
        const uint32x4_t hi32 = vreinterpretq_u32_u16(vzip2q_u16(z16, z16));
        const uint64x2_t m0 = vreinterpretq_u64_u32(vzip1q_u32(lo32, lo32));
        const uint64x2_t m1 = vreinterpretq_u64_u32(vzip2q_u32(lo32, lo32));
        const uint64x2_t m2 = vreinterpretq_u64_u32(vzip1q_u32(hi32, hi32));
        const uint64x2_t m3 = vreinterpretq_u64_u32(vzip2q_u32(hi32, hi32));
        vst1q_u64(d + i + 0, vbslq_u64(m0, vld1q_u64(s + i + 0), vval));
        vst1q_u64(d + i + 2, vbslq_u64(m1, vld1q_u64(s + i + 2), vval));
        vst1q_u64(d + i + 4, vbslq_u64(m2, vld1q_u64(s + i + 4), vval));
        vst1q_u64(d + i + 6, vbslq_u64(m3, vld1q_u64(s + i + 6), vval));
    }
    for (; i < e; ++i) d[i] = m[i] ? v : s[i];
}
#endif

} // anonymous namespace

// ---------------------------------------------------------------------------
// masked_fill / masked_fill_
//
// Masks are broadcast to the input shape. The out-of-place operation copies
// the input before applying the selected value to matching elements.
// ---------------------------------------------------------------------------

Tensor masked_fill_cpu(const Tensor& self, const Tensor& mask, const Scalar& value) {
    if (isQuantizedType(self.dtype())) { Tensor result = self.clone(); quantized::masked_fill(result, mask, value); return result; }

    if (mask.dtype() != DType::Bool) {
        TP_THROW(TypeError, "masked_fill only supports boolean masks");
    }
    Tensor self_b;
    Tensor mask_b;
    Tensor result;
    if (self.sizes() == mask.sizes()) {
        self_b = self.is_contiguous() ? self : self.contiguous();
        mask_b = mask.is_contiguous() ? mask : mask.contiguous();
        const IntArrayRef sh = self.sizes();
        result = Tensor::empty(std::vector<int64_t>(sh.begin(), sh.end()),
                               self.dtype(), self.device());
    } else {
        std::vector<int64_t> out_shape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(self.shape()),
            static_cast<std::vector<int64_t>>(mask.shape()));
        self_b = self.expand(out_shape).contiguous();
        mask_b = mask.expand(out_shape).contiguous();
        result = Tensor::empty(out_shape, self.dtype(), self.device());
    }
    const int64_t n = result.numel();
    if (n == 0) return result;
    const uint8_t* mb = reinterpret_cast<const uint8_t*>(mask_b.data_ptr<bool>());

    auto run_range = [&](auto fn) {
        if (n <= GRAIN_SIZE || get_num_threads() <= 1 || in_parallel_region()) {
            fn(0, n);
        } else {
            parallel_for(0, n, GRAIN_SIZE, fn);
        }
    };

#define TP_MF_CASE(ctype, name) \
    case DType::name: { \
        const ctype* s = self_b.data_ptr<ctype>(); \
        const ctype v = value.to<ctype>(); \
        ctype* d = result.data_ptr<ctype>(); \
        run_range([=](int64_t b, int64_t e) { \
            for (int64_t i = b; i < e; ++i) d[i] = mb[i] ? v : s[i]; \
        }); \
        break; \
    }
    if (self.dtype() == DType::Float32 || self.dtype() == DType::Int32 ||
        self.dtype() == DType::UInt32) {
        uint32_t vbits = 0;
        if (self.dtype() == DType::Float32) {
            const float fv = value.to<float>();
            std::memcpy(&vbits, &fv, sizeof(vbits));
        } else if (self.dtype() == DType::Int32) {
            const int32_t iv = value.to<int32_t>();
            std::memcpy(&vbits, &iv, sizeof(vbits));
        } else {
            vbits = value.to<uint32_t>();
        }
        const auto* su = static_cast<const uint32_t*>(self_b.data_ptr());
        auto* du = static_cast<uint32_t*>(result.data_ptr());
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512 = ::tp_cpu_supports_avx512();
        static const bool has_avx2 = ::tp_cpu_supports_avx2();
        if (has_avx512) {
            run_range([=](int64_t b, int64_t e) { masked_fill_u32_avx512(su, mb, vbits, du, b, e); });
            return result;
        }
        if (has_avx2) {
            run_range([=](int64_t b, int64_t e) { masked_fill_u32_avx2(su, mb, vbits, du, b, e); });
            return result;
        }
#elif defined(__aarch64__)
        run_range([=](int64_t b, int64_t e) { masked_fill_u32_neon(su, mb, vbits, du, b, e); });
        return result;
#endif
        run_range([=](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) du[i] = mb[i] ? vbits : su[i];
        });
        return result;
    }
    if (self.dtype() == DType::Float64 || self.dtype() == DType::Int64 ||
        self.dtype() == DType::UInt64) {
        uint64_t vbits = 0;
        if (self.dtype() == DType::Float64) {
            const double dv = value.to<double>();
            std::memcpy(&vbits, &dv, sizeof(vbits));
        } else if (self.dtype() == DType::Int64) {
            const int64_t iv = value.to<int64_t>();
            std::memcpy(&vbits, &iv, sizeof(vbits));
        } else {
            vbits = value.to<uint64_t>();
        }
        const auto* su = static_cast<const uint64_t*>(self_b.data_ptr());
        auto* du = static_cast<uint64_t*>(result.data_ptr());
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512 = ::tp_cpu_supports_avx512();
        static const bool has_avx2 = ::tp_cpu_supports_avx2();
        if (has_avx512) {
            run_range([=](int64_t b, int64_t e) { masked_fill_u64_avx512(su, mb, vbits, du, b, e); });
            return result;
        }
        if (has_avx2) {
            run_range([=](int64_t b, int64_t e) { masked_fill_u64_avx2(su, mb, vbits, du, b, e); });
            return result;
        }
#elif defined(__aarch64__)
        run_range([=](int64_t b, int64_t e) { masked_fill_u64_neon(su, mb, vbits, du, b, e); });
        return result;
#endif
        run_range([=](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) du[i] = mb[i] ? vbits : su[i];
        });
        return result;
    }

    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_MF_CASE)
        default: TP_THROW(TypeError, "masked_fill: unsupported dtype");
    }
#undef TP_MF_CASE
    return result;
}

Tensor& masked_fill__cpu(Tensor& self, const Tensor& mask, const Scalar& value) {
    if (isQuantizedType(self.dtype())) return quantized::masked_fill(self, mask, value);

    Tensor r = masked_fill_cpu(self, mask, value);
    self.copy_(r);
    return self;
}

Tensor& masked_fill_tensor__cpu(Tensor& self, const Tensor& mask, const Tensor& value) {
    if (value.dim() != 0) {
        TP_THROW(RuntimeError,
                 "masked_fill_ only supports a 0-dimensional value tensor, but got tensor with ",
                 value.dim(), " dimension(s).");
    }
    return masked_fill__cpu(self, mask, value.item());
}

Tensor masked_fill_tensor_cpu(const Tensor& self, const Tensor& mask, const Tensor& value) {
    if (value.dim() != 0) {
        TP_THROW(RuntimeError,
                 "masked_fill only supports a 0-dimensional value tensor, but got tensor with ",
                 value.dim(), " dimension(s).");
    }
    return masked_fill_cpu(self, mask, value.item());
}

// ---------------------------------------------------------------------------
// tril / triu
//
// (triu_cpu): keep element (r, c) iff c <= r + k (lower) / c >= r + k
// (upper), zero elsewhere.
// ---------------------------------------------------------------------------

template <bool Lower>
Tensor triangular_mask_kernel(const Tensor& self, int64_t diagonal) {
    int64_t ndim = self.dim();
    if (ndim < 2) TP_THROW(RuntimeError, "tril/triu requires tensor with at least 2 dimensions");
    Tensor self_c = self.contiguous();
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()), self.dtype(), self.device());
    int64_t rows = self.size(ndim - 2);
    int64_t cols = self.size(ndim - 1);
    // A zero-sized trailing plane has no elements to visit; the division below
    // would otherwise split by zero.
    const int64_t plane = rows * cols;
    int64_t batch = plane == 0 ? 0 : self.numel() / plane;
    int64_t stride_rc = rows * cols;
    // Clamp k into [-rows, cols] so the per-row boundary below cannot
    // overflow, using the saturated keep ranges.
    if (diagonal < -rows) diagonal = -rows;
    if (diagonal > cols) diagonal = cols;
    // Each row splits at one boundary into a zero run and a copy run, so a
    // row costs two block moves instead of a predicated select per element.
    // The zero of every supported element type is all-zero bytes, and the
    // grain is per row so a large square matrix still fills the pool.
#define TP_TRI_CASE(ctype, name) \
    case DType::name: { \
        const ctype* s = self_c.data_ptr<ctype>(); \
        ctype* d = result.data_ptr<ctype>(); \
        const int64_t row_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(cols, 1)); \
        parallel_for(0, batch * rows, row_grain, [&](int64_t b, int64_t e) { \
            for (int64_t t = b; t < e; ++t) { \
                int64_t bi = t / rows, r = t % rows; \
                const ctype* sp = s + bi * stride_rc + r * cols; \
                ctype* dp = d + bi * stride_rc + r * cols; \
                const int64_t cut = std::max<int64_t>(0, std::min<int64_t>(cols, Lower ? r + diagonal + 1 : r + diagonal)); \
                if constexpr (is_complex_type_v<ctype>) { \
                    if (Lower) { \
                        for (int64_t c = 0; c < cut; ++c) dp[c] = sp[c]; \
                        for (int64_t c = cut; c < cols; ++c) dp[c] = ctype(0); \
                    } else { \
                        for (int64_t c = 0; c < cut; ++c) dp[c] = ctype(0); \
                        for (int64_t c = cut; c < cols; ++c) dp[c] = sp[c]; \
                    } \
                } else if (Lower) { \
                    std::memcpy(dp, sp, cut * sizeof(ctype)); \
                    std::memset(dp + cut, 0, (cols - cut) * sizeof(ctype)); \
                } else { \
                    std::memset(dp, 0, cut * sizeof(ctype)); \
                    std::memcpy(dp + cut, sp + cut, (cols - cut) * sizeof(ctype)); \
                } \
            } \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_TRI_CASE)
        TENSORPLAY_FORALL_COMPLEX_TYPES(TP_TRI_CASE)
        default: TP_THROW(TypeError, "tril/triu: unsupported dtype");
    }
#undef TP_TRI_CASE
    return result;
}

Tensor tril_cpu(const Tensor& self, int64_t diagonal) {
    return triangular_mask_kernel<true>(self, diagonal);
}
Tensor triu_cpu(const Tensor& self, int64_t diagonal) {
    return triangular_mask_kernel<false>(self, diagonal);
}

// ---------------------------------------------------------------------------
// cumsum / cumprod / logcumsumexp
//
// Each operation scans independent outer*inner slices sequentially along
// `dim`, using an operation-specific accumulator type.
// ---------------------------------------------------------------------------

template <typename ctype, typename acc_t, typename Op>
inline void cum_base(ctype* d, const ctype* s, int64_t d_size, int64_t outer,
                     int64_t inner, ctype init_val, Op op) {
    // Independent outer*inner slices, each scanned sequentially along `dim`.
    // The grain is expressed in slices scaled by per-slice work so short
    // slices still fill the thread pool.
    const int64_t slice_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1));
    if (inner == 1) {
        parallel_for(0, outer, slice_grain, [&](int64_t b, int64_t e) {
            for (int64_t o = b; o < e; ++o) {
                const ctype* sp = s + o * d_size;
                ctype* dp = d + o * d_size;
                if constexpr (std::is_integral_v<ctype>) {
                    // Pairwise two-chain scan.  A serial integer scan is
                    // bounded by its multiply's latency; advancing the running
                    // product once per pair over the pair's own product halves
                    // that chain.  Modular arithmetic is associative, so the
                    // pair order answers exactly the serial product.
                    acc_t t = static_cast<acc_t>(init_val);
                    int64_t j = 0;
                    for (; j + 2 <= d_size; j += 2) {
                        const acc_t q = op(static_cast<acc_t>(sp[j]),
                                           static_cast<acc_t>(sp[j + 1]));
                        dp[j] = static_cast<ctype>(op(t, static_cast<acc_t>(sp[j])));
                        dp[j + 1] = static_cast<ctype>(op(t, q));
                        t = op(t, q);
                    }
                    if (j < d_size) {
                        dp[j] = static_cast<ctype>(op(t, static_cast<acc_t>(sp[j])));
                    }
                } else {
                    acc_t acc = static_cast<acc_t>(init_val);
                    for (int64_t j = 0; j < d_size; ++j) {
                        acc = op(acc, static_cast<acc_t>(sp[j]));
                        dp[j] = static_cast<ctype>(acc);
                    }
                }
            }
        });
        return;
    }
    // A column at a time reads one line per element and revisits those lines
    // once per column.  A block of columns that fills a line is scanned
    // together, so each line of the scanned axis is read and written once.
    // Every lane still sees the elements of the axis in ascending order.
    constexpr int64_t kLanes =
        std::max<int64_t>(1, 64 / static_cast<int64_t>(sizeof(ctype)));
    if (inner >= kLanes) {
        const int64_t col_blocks = (inner + kLanes - 1) / kLanes;
        const int64_t block_grain =
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1));
        parallel_for(0, outer * col_blocks, block_grain, [&](int64_t b, int64_t e) {
            for (int64_t flat = b; flat < e; ++flat) {
                const int64_t o = flat / col_blocks;
                const int64_t c0 = (flat - o * col_blocks) * kLanes;
                const int64_t cols = std::min(kLanes, inner - c0);
                const ctype* sp = s + o * d_size * inner + c0;
                ctype* dp = d + o * d_size * inner + c0;
                acc_t acc[kLanes];
                for (int64_t c = 0; c < kLanes; ++c) {
                    acc[c] = static_cast<acc_t>(init_val);
                }
                for (int64_t j = 0; j < d_size; ++j) {
                    const ctype* row = sp + j * inner;
                    ctype* drow = dp + j * inner;
                    for (int64_t c = 0; c < cols; ++c) {
                        acc[c] = op(acc[c], static_cast<acc_t>(row[c]));
                        drow[c] = static_cast<ctype>(acc[c]);
                    }
                }
            }
        });
        return;
    }
    parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) {
        for (int64_t si = b; si < e; ++si) {
            int64_t o = si / inner, in2 = si % inner;
            acc_t acc = static_cast<acc_t>(init_val);
            const ctype* sp = s + o * d_size * inner + in2;
            ctype* dp = d + o * d_size * inner + in2;
            for (int64_t j = 0; j < d_size; ++j) {
                acc = op(acc, static_cast<acc_t>(sp[j * inner]));
                dp[j * inner] = static_cast<ctype>(acc);
            }
        }
    });
}

template <typename ComplexT, bool Product>
Tensor complex_scan_cpu(const Tensor& src, int64_t dim) {
    Tensor result = Tensor::empty(
        static_cast<std::vector<int64_t>>(src.shape()),
        src.dtype(), src.device());
    const int64_t d_size = src.size(dim);
    if (d_size == 0 || src.numel() == 0) return result;
    int64_t outer = 1;
    int64_t inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(src.shape()), dim, outer, inner);
    if constexpr (Product) {
        cum_base<ComplexT, ComplexT>(
            result.data_ptr<ComplexT>(), src.data_ptr<ComplexT>(),
            d_size, outer, inner, ComplexT(1, 0),
            [](ComplexT a, ComplexT x) { return a * x; });
    } else {
        cum_base<ComplexT, ComplexT>(
            result.data_ptr<ComplexT>(), src.data_ptr<ComplexT>(),
            d_size, outer, inner, ComplexT(0, 0),
            [](ComplexT a, ComplexT x) { return a + x; });
    }
    return result;
}

template <typename T>
inline tensorplay::complex<T> logcumsumexp_complex_pair(
        const tensorplay::complex<T>& x, const tensorplay::complex<T>& y) {
    const T nan = std::numeric_limits<T>::quiet_NaN();
    if (std::isnan(x.real()) || std::isnan(x.imag()) ||
        std::isnan(y.real()) || std::isnan(y.imag())) {
        return {nan, nan};
    }
    const tensorplay::complex<T> min = x.real() < y.real() ? x : y;
    const tensorplay::complex<T> max = x.real() >= y.real() ? x : y;
    const T min_real = min.real();
    const T max_real = max.real();
    if (!std::isfinite(min_real) && min_real == max_real) {
        if (min_real < 0) return min;
        return tensorplay::log(tensorplay::exp(min) + tensorplay::exp(max));
    }
    return cx_log1p(tensorplay::exp(min - max)) + max;
}

template <typename ComplexT>
Tensor complex_logcumsumexp_cpu(const Tensor& src, int64_t dim) {
    Tensor result = Tensor::empty(
        static_cast<std::vector<int64_t>>(src.shape()),
        src.dtype(), src.device());
    const int64_t d_size = src.size(dim);
    if (d_size == 0 || src.numel() == 0) return result;
    int64_t outer = 1;
    int64_t inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(src.shape()), dim, outer, inner);
    using value_t = typename ComplexT::value_type;
    const ComplexT init(-std::numeric_limits<value_t>::infinity(), value_t(0));
    const int64_t slice_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1));
    parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) {
        for (int64_t si = b; si < e; ++si) {
            const int64_t o = si / inner;
            const int64_t in2 = si % inner;
            const ComplexT* sp = src.data_ptr<ComplexT>() + o * d_size * inner + in2;
            ComplexT* dp = result.data_ptr<ComplexT>() + o * d_size * inner + in2;
            ComplexT acc = init;
            for (int64_t j = 0; j < d_size; ++j) {
                acc = logcumsumexp_complex_pair(acc, sp[j * inner]);
                dp[j * inner] = acc;
            }
        }
    });
    return result;
}

// A row of a reduced-width scan, sixteen lanes at a time: the block is
// widened, folded into a prefix by the log-step shifts, shifted by the
// running total, narrowed and stored.  The running total stays in single
// precision, which is the accumulator the scalar walk keeps.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace {

inline bool scan_avx2_available() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0;
    return ok;
}

// The prefix of eight lanes: a shift by one lane, then two, then four, each
// folded in.  The shifts stay inside each 128-bit half for the first two
// steps, and the sum of the leading half moves into the trailing one for the
// last.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 scan8_add(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(lo), 4)));
    hi = _mm_add_ps(hi, _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(hi), 4)));
    lo = _mm_add_ps(lo, _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(lo), 8)));
    hi = _mm_add_ps(hi, _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(hi), 8)));
    hi = _mm_add_ps(hi, _mm_shuffle_ps(lo, lo, 0xFF));
    return _mm256_set_m128(hi, lo);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m128 prefix4_mul(__m128 x) {
    // The shifted lanes carry the identity of the product where the shift
    // leaves nothing behind, so the leading lane is not multiplied away.
    __m128 shifted = _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(x), 4));
    shifted = _mm_blend_ps(shifted, _mm_set1_ps(1.0f), 0x1);
    x = _mm_mul_ps(x, shifted);
    shifted = _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(x), 8));
    shifted = _mm_blend_ps(shifted, _mm_set1_ps(1.0f), 0x3);
    return _mm_mul_ps(x, shifted);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 scan8_mul(__m256 v) {
    __m128 lo = prefix4_mul(_mm256_castps256_ps128(v));
    __m128 hi = prefix4_mul(_mm256_extractf128_ps(v, 1));
    hi = _mm_mul_ps(hi, _mm_shuffle_ps(lo, lo, 0xFF));
    return _mm256_set_m128(hi, lo);
}

template <bool Product>
__attribute__((target("avx2,fma,f16c"), noinline))
void cum_half_row(uint16_t* d, const uint16_t* s, int64_t n) {
    float carry = Product ? 1.0f : 0.0f;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = tensorplay::cpu::vecreduced::widen8(s + i);
        if constexpr (Product) {
            v = _mm256_mul_ps(_mm256_set1_ps(carry), scan8_mul(v));
        } else {
            v = _mm256_add_ps(_mm256_set1_ps(carry), scan8_add(v));
        }
        tensorplay::cpu::vecreduced::lay_f16_8<false>(d + i, v);
        carry = _mm256_cvtss_f32(
            _mm256_permutevar8x32_ps(v, _mm256_set1_epi32(7)));
    }
    for (; i < n; ++i) {
        const float x = tensorplay::cpu::vecreduced::widen_one(s[i]);
        carry = Product ? carry * x : carry + x;
        d[i] = tensorplay::cpu::vecreduced::narrow_one(carry);
    }
}

template <bool Product>
__attribute__((target("avx2,fma"), noinline))
void cum_bf16_row(uint16_t* d, const uint16_t* s, int64_t n) {
    float carry = Product ? 1.0f : 0.0f;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = tensorplay::cpu::vecreduced::widen_bf16_8(s + i);
        if constexpr (Product) {
            v = _mm256_mul_ps(_mm256_set1_ps(carry), scan8_mul(v));
        } else {
            v = _mm256_add_ps(_mm256_set1_ps(carry), scan8_add(v));
        }
        tensorplay::cpu::vecreduced::store_bf16_8(d + i, v);
        carry = _mm256_cvtss_f32(
            _mm256_permutevar8x32_ps(v, _mm256_set1_epi32(7)));
    }
    for (; i < n; ++i) {
        const float x = tensorplay::cpu::vecreduced::widen_bf16_one(s[i]);
        carry = Product ? carry * x : carry + x;
        d[i] = tensorplay::cpu::vecreduced::narrow_bf16_one(carry);
    }
}

// Eight independent columns of the scanned axis, held in one vector: each
// step along the axis reads eight elements and folds each into its own
// running total, so a strided scan does a vector of columns per step.
template <bool Product>
__attribute__((target("avx2,fma"), always_inline))
inline __m256 column_step(__m256 acc, __m256 v) {
    if constexpr (Product) return _mm256_mul_ps(acc, v);
    return _mm256_add_ps(acc, v);
}

template <bool Product>
__attribute__((target("avx2,fma,f16c"), noinline))
void cum_half_cols(uint16_t* d, const uint16_t* s, int64_t d_size, int64_t inner,
                   int64_t cols) {
    if (cols == 8) {
        __m256 acc = _mm256_set1_ps(Product ? 1.0f : 0.0f);
        for (int64_t j = 0; j < d_size; ++j) {
            const uint16_t* sp = s + j * inner;
            acc = column_step<Product>(acc, tensorplay::cpu::vecreduced::widen8(sp));
            tensorplay::cpu::vecreduced::lay_f16_8<false>(d + j * inner, acc);
        }
        return;
    }
    float acc[8];
    for (int64_t c = 0; c < cols; ++c) acc[c] = Product ? 1.0f : 0.0f;
    for (int64_t j = 0; j < d_size; ++j) {
        for (int64_t c = 0; c < cols; ++c) {
            const float x = tensorplay::cpu::vecreduced::widen_one(s[j * inner + c]);
            acc[c] = Product ? acc[c] * x : acc[c] + x;
            d[j * inner + c] = tensorplay::cpu::vecreduced::narrow_one(acc[c]);
        }
    }
}

template <bool Product>
__attribute__((target("avx2,fma"), noinline))
void cum_bf16_cols(uint16_t* d, const uint16_t* s, int64_t d_size, int64_t inner,
                   int64_t cols) {
    if (cols == 8) {
        __m256 acc = _mm256_set1_ps(Product ? 1.0f : 0.0f);
        for (int64_t j = 0; j < d_size; ++j) {
            const uint16_t* sp = s + j * inner;
            acc = column_step<Product>(
                acc, tensorplay::cpu::vecreduced::widen_bf16_8(sp));
            tensorplay::cpu::vecreduced::store_bf16_8(d + j * inner, acc);
        }
        return;
    }
    float acc[8];
    for (int64_t c = 0; c < cols; ++c) acc[c] = Product ? 1.0f : 0.0f;
    for (int64_t j = 0; j < d_size; ++j) {
        for (int64_t c = 0; c < cols; ++c) {
            const float x = tensorplay::cpu::vecreduced::widen_bf16_one(s[j * inner + c]);
            acc[c] = Product ? acc[c] * x : acc[c] + x;
            d[j * inner + c] =
                tensorplay::cpu::vecreduced::narrow_bf16_one(acc[c]);
        }
    }
}

// Whether the packed rows of a scan are the units to walk: one element per
// row along the scanned axis, and a row long enough to fill a step.
inline bool scan_rows_take(int64_t inner, int64_t d_size) {
    return inner == 1 && d_size >= 8 && scan_avx2_available();
}

// A scan along an axis that leaves eight or more packed columns per row
// folds a block of eight columns per step.
inline bool scan_columns_take(int64_t inner, int64_t d_size) {
    return inner >= 8 && d_size >= 1 && scan_avx2_available();
}

template <bool Product>
inline bool scan_half_rows(const Tensor& src, Tensor& result, DType out_dtype,
                           int64_t outer, int64_t d_size) {
    const int64_t slice_grain =
        std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1));
    if (out_dtype == DType::Float16) {
        if (!tensorplay::cpu::vecreduced::f16c_available()) return false;
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(
            src.data_ptr<tensorplay::Half>());
        uint16_t* dp = reinterpret_cast<uint16_t*>(
            result.data_ptr<tensorplay::Half>());
        parallel_for(0, outer, slice_grain, [&](int64_t b, int64_t e) {
            for (int64_t o = b; o < e; ++o)
                cum_half_row<Product>(dp + o * d_size, sp + o * d_size, d_size);
        });
        return true;
    }
    if (out_dtype == DType::BFloat16) {
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(
            src.data_ptr<tensorplay::BFloat16>());
        uint16_t* dp = reinterpret_cast<uint16_t*>(
            result.data_ptr<tensorplay::BFloat16>());
        parallel_for(0, outer, slice_grain, [&](int64_t b, int64_t e) {
            for (int64_t o = b; o < e; ++o)
                cum_bf16_row<Product>(dp + o * d_size, sp + o * d_size, d_size);
        });
        return true;
    }
    return false;
}

template <bool Product>
inline bool scan_half_columns(const Tensor& src, Tensor& result, DType out_dtype,
                              int64_t outer, int64_t d_size, int64_t inner) {
    const int64_t col_blocks = (inner + 7) / 8;
    const int64_t block_grain =
        std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1));
    const bool half_width = out_dtype == DType::Float16;
    if (half_width && !tensorplay::cpu::vecreduced::f16c_available()) return false;
    if (!half_width && out_dtype != DType::BFloat16) return false;
    uint16_t* dp = half_width
        ? reinterpret_cast<uint16_t*>(result.data_ptr<tensorplay::Half>())
        : reinterpret_cast<uint16_t*>(result.data_ptr<tensorplay::BFloat16>());
    const uint16_t* sp = half_width
        ? reinterpret_cast<const uint16_t*>(src.data_ptr<tensorplay::Half>())
        : reinterpret_cast<const uint16_t*>(src.data_ptr<tensorplay::BFloat16>());
    parallel_for(0, outer * col_blocks, block_grain, [&](int64_t b, int64_t e) {
        for (int64_t flat = b; flat < e; ++flat) {
            const int64_t o = flat / col_blocks;
            const int64_t c0 = (flat - o * col_blocks) * 8;
            const int64_t cols = std::min<int64_t>(8, inner - c0);
            const int64_t base = o * d_size * inner + c0;
            if (half_width) {
                cum_half_cols<Product>(dp + base, sp + base, d_size, inner, cols);
            } else {
                cum_bf16_cols<Product>(dp + base, sp + base, d_size, inner, cols);
            }
        }
    });
    return true;
}

}  // namespace
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define TP_T4X4_SSE(r0, r1, r2, r3)                               \
    do {                                                           \
        const __m128 _t0 = _mm_unpacklo_ps((r0), (r1));            \
        const __m128 _t1 = _mm_unpacklo_ps((r2), (r3));            \
        const __m128 _t2 = _mm_unpackhi_ps((r0), (r1));            \
        const __m128 _t3 = _mm_unpackhi_ps((r2), (r3));            \
        (r0) = _mm_movelh_ps(_t0, _t1);                            \
        (r1) = _mm_movehl_ps(_t1, _t0);                            \
        (r2) = _mm_movelh_ps(_t2, _t3);                            \
        (r3) = _mm_movehl_ps(_t3, _t2);                            \
    } while (0)

template <bool Product>
__attribute__((target("avx512f"), noinline))
static void cumscan_f32_rows_avx512(const float* __restrict src,
                                    float* __restrict dst,
                                    int64_t row_begin, int64_t row_end,
                                    int64_t d_size) {
    int64_t r = row_begin;
    for (; r + 8 <= row_end; r += 8) {
        const float* s0 = src + (r + 0) * d_size; const float* s1 = src + (r + 1) * d_size;
        const float* s2 = src + (r + 2) * d_size; const float* s3 = src + (r + 3) * d_size;
        const float* s4 = src + (r + 4) * d_size; const float* s5 = src + (r + 5) * d_size;
        const float* s6 = src + (r + 6) * d_size; const float* s7 = src + (r + 7) * d_size;
        float* d0 = dst + (r + 0) * d_size; float* d1 = dst + (r + 1) * d_size;
        float* d2 = dst + (r + 2) * d_size; float* d3 = dst + (r + 3) * d_size;
        float* d4 = dst + (r + 4) * d_size; float* d5 = dst + (r + 5) * d_size;
        float* d6 = dst + (r + 6) * d_size; float* d7 = dst + (r + 7) * d_size;
        __m512d acc = Product ? _mm512_set1_pd(1.0) : _mm512_setzero_pd();
        int64_t j = 0;
        for (; j + 4 <= d_size; j += 4) {
            __m128 a0 = _mm_loadu_ps(s0 + j), a1 = _mm_loadu_ps(s1 + j);
            __m128 a2 = _mm_loadu_ps(s2 + j), a3 = _mm_loadu_ps(s3 + j);
            __m128 b0 = _mm_loadu_ps(s4 + j), b1 = _mm_loadu_ps(s5 + j);
            __m128 b2 = _mm_loadu_ps(s6 + j), b3 = _mm_loadu_ps(s7 + j);
            TP_T4X4_SSE(a0, a1, a2, a3);
            TP_T4X4_SSE(b0, b1, b2, b3);
#define TP_STEP_AVX512(lo, hi)                                                       \
            do {                                                                     \
                const __m256 _v8 = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), (hi), 1); \
                if constexpr (Product) {                                             \
                    acc = _mm512_mul_pd(acc, _mm512_cvtps_pd(_v8));                  \
                } else {                                                             \
                    acc = _mm512_add_pd(acc, _mm512_cvtps_pd(_v8));                  \
                }                                                                    \
                const __m256 _o8 = _mm512_cvtpd_ps(acc);                             \
                (lo) = _mm256_castps256_ps128(_o8);                                  \
                (hi) = _mm256_extractf128_ps(_o8, 1);                                \
            } while (0)
            TP_STEP_AVX512(a0, b0);
            TP_STEP_AVX512(a1, b1);
            TP_STEP_AVX512(a2, b2);
            TP_STEP_AVX512(a3, b3);
#undef TP_STEP_AVX512
            TP_T4X4_SSE(a0, a1, a2, a3);
            TP_T4X4_SSE(b0, b1, b2, b3);
            _mm_storeu_ps(d0 + j, a0); _mm_storeu_ps(d1 + j, a1);
            _mm_storeu_ps(d2 + j, a2); _mm_storeu_ps(d3 + j, a3);
            _mm_storeu_ps(d4 + j, b0); _mm_storeu_ps(d5 + j, b1);
            _mm_storeu_ps(d6 + j, b2); _mm_storeu_ps(d7 + j, b3);
        }
        if (j < d_size) {
            alignas(64) double carry[8];
            _mm512_store_pd(carry, acc);
            for (int k = 0; k < 8; ++k) {
                const float* sk = src + (r + k) * d_size;
                float* dk = dst + (r + k) * d_size;
                double c = carry[k];
                for (int64_t jj = j; jj < d_size; ++jj) {
                    if constexpr (Product) c *= static_cast<double>(sk[jj]);
                    else c += static_cast<double>(sk[jj]);
                    dk[jj] = static_cast<float>(c);
                }
            }
        }
    }
    for (; r < row_end; ++r) {
        const float* s = src + r * d_size;
        float* d = dst + r * d_size;
        double acc = Product ? 1.0 : 0.0;
        for (int64_t j = 0; j < d_size; ++j) {
            if constexpr (Product) acc *= static_cast<double>(s[j]);
            else acc += static_cast<double>(s[j]);
            d[j] = static_cast<float>(acc);
        }
    }
}

template <bool Product>
__attribute__((target("avx2"), noinline))
static void cumscan_f32_rows_avx2(const float* __restrict src,
                                  float* __restrict dst,
                                  int64_t row_begin, int64_t row_end,
                                  int64_t d_size) {
    int64_t r = row_begin;
    for (; r + 8 <= row_end; r += 8) {
        const float* s0 = src + (r + 0) * d_size; const float* s1 = src + (r + 1) * d_size;
        const float* s2 = src + (r + 2) * d_size; const float* s3 = src + (r + 3) * d_size;
        const float* s4 = src + (r + 4) * d_size; const float* s5 = src + (r + 5) * d_size;
        const float* s6 = src + (r + 6) * d_size; const float* s7 = src + (r + 7) * d_size;
        float* d0 = dst + (r + 0) * d_size; float* d1 = dst + (r + 1) * d_size;
        float* d2 = dst + (r + 2) * d_size; float* d3 = dst + (r + 3) * d_size;
        float* d4 = dst + (r + 4) * d_size; float* d5 = dst + (r + 5) * d_size;
        float* d6 = dst + (r + 6) * d_size; float* d7 = dst + (r + 7) * d_size;
        __m256d accA = Product ? _mm256_set1_pd(1.0) : _mm256_setzero_pd();
        __m256d accB = accA;
        int64_t j = 0;
        for (; j + 4 <= d_size; j += 4) {
            __m128 a0 = _mm_loadu_ps(s0 + j), a1 = _mm_loadu_ps(s1 + j);
            __m128 a2 = _mm_loadu_ps(s2 + j), a3 = _mm_loadu_ps(s3 + j);
            __m128 b0 = _mm_loadu_ps(s4 + j), b1 = _mm_loadu_ps(s5 + j);
            __m128 b2 = _mm_loadu_ps(s6 + j), b3 = _mm_loadu_ps(s7 + j);
            TP_T4X4_SSE(a0, a1, a2, a3);
            TP_T4X4_SSE(b0, b1, b2, b3);
#define TP_STEP_AVX2(av, bv)                                              \
            do {                                                          \
                if constexpr (Product) {                                  \
                    accA = _mm256_mul_pd(accA, _mm256_cvtps_pd(av));      \
                    accB = _mm256_mul_pd(accB, _mm256_cvtps_pd(bv));      \
                } else {                                                  \
                    accA = _mm256_add_pd(accA, _mm256_cvtps_pd(av));      \
                    accB = _mm256_add_pd(accB, _mm256_cvtps_pd(bv));      \
                }                                                         \
                (av) = _mm256_cvtpd_ps(accA);                             \
                (bv) = _mm256_cvtpd_ps(accB);                             \
            } while (0)
            TP_STEP_AVX2(a0, b0);
            TP_STEP_AVX2(a1, b1);
            TP_STEP_AVX2(a2, b2);
            TP_STEP_AVX2(a3, b3);
#undef TP_STEP_AVX2
            TP_T4X4_SSE(a0, a1, a2, a3);
            TP_T4X4_SSE(b0, b1, b2, b3);
            _mm_storeu_ps(d0 + j, a0); _mm_storeu_ps(d1 + j, a1);
            _mm_storeu_ps(d2 + j, a2); _mm_storeu_ps(d3 + j, a3);
            _mm_storeu_ps(d4 + j, b0); _mm_storeu_ps(d5 + j, b1);
            _mm_storeu_ps(d6 + j, b2); _mm_storeu_ps(d7 + j, b3);
        }
        if (j < d_size) {
            alignas(32) double carry[8];
            _mm256_store_pd(carry, accA);
            _mm256_store_pd(carry + 4, accB);
            for (int k = 0; k < 8; ++k) {
                const float* sk = src + (r + k) * d_size;
                float* dk = dst + (r + k) * d_size;
                double c = carry[k];
                for (int64_t jj = j; jj < d_size; ++jj) {
                    if constexpr (Product) c *= static_cast<double>(sk[jj]);
                    else c += static_cast<double>(sk[jj]);
                    dk[jj] = static_cast<float>(c);
                }
            }
        }
    }
    for (; r < row_end; ++r) {
        const float* s = src + r * d_size;
        float* d = dst + r * d_size;
        double acc = Product ? 1.0 : 0.0;
        for (int64_t j = 0; j < d_size; ++j) {
            if constexpr (Product) acc *= static_cast<double>(s[j]);
            else acc += static_cast<double>(s[j]);
            d[j] = static_cast<float>(acc);
        }
    }
}
#undef TP_T4X4_SSE
#elif defined(__aarch64__)
template <bool Product>
static inline void cumscan_f32_rows_neon(const float* __restrict src,
                                         float* __restrict dst,
                                         int64_t row_begin, int64_t row_end,
                                         int64_t d_size) {
    auto t4x4 = [](float32x4_t& r0, float32x4_t& r1,
                   float32x4_t& r2, float32x4_t& r3) {
        const float32x4_t t0 = vtrn1q_f32(r0, r1);
        const float32x4_t t1 = vtrn2q_f32(r0, r1);
        const float32x4_t t2 = vtrn1q_f32(r2, r3);
        const float32x4_t t3 = vtrn2q_f32(r2, r3);
        r0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
        r1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
        r2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
        r3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    };
    int64_t r = row_begin;
    for (; r + 8 <= row_end; r += 8) {
        const float* s0 = src + (r + 0) * d_size; const float* s1 = src + (r + 1) * d_size;
        const float* s2 = src + (r + 2) * d_size; const float* s3 = src + (r + 3) * d_size;
        const float* s4 = src + (r + 4) * d_size; const float* s5 = src + (r + 5) * d_size;
        const float* s6 = src + (r + 6) * d_size; const float* s7 = src + (r + 7) * d_size;
        float* d0 = dst + (r + 0) * d_size; float* d1 = dst + (r + 1) * d_size;
        float* d2 = dst + (r + 2) * d_size; float* d3 = dst + (r + 3) * d_size;
        float* d4 = dst + (r + 4) * d_size; float* d5 = dst + (r + 5) * d_size;
        float* d6 = dst + (r + 6) * d_size; float* d7 = dst + (r + 7) * d_size;
        float64x2_t acc0 = vdupq_n_f64(Product ? 1.0 : 0.0), acc1 = acc0;
        float64x2_t acc2 = acc0, acc3 = acc0;
        int64_t j = 0;
        for (; j + 4 <= d_size; j += 4) {
            float32x4_t a0 = vld1q_f32(s0 + j), a1 = vld1q_f32(s1 + j);
            float32x4_t a2 = vld1q_f32(s2 + j), a3 = vld1q_f32(s3 + j);
            float32x4_t b0 = vld1q_f32(s4 + j), b1 = vld1q_f32(s5 + j);
            float32x4_t b2 = vld1q_f32(s6 + j), b3 = vld1q_f32(s7 + j);
            t4x4(a0, a1, a2, a3);
            t4x4(b0, b1, b2, b3);
            auto step = [&](float32x4_t& av, float32x4_t& bv) {
                if constexpr (Product) {
                    acc0 = vmulq_f64(acc0, vcvt_f64_f32(vget_low_f32(av)));
                    acc1 = vmulq_f64(acc1, vcvt_f64_f32(vget_high_f32(av)));
                    acc2 = vmulq_f64(acc2, vcvt_f64_f32(vget_low_f32(bv)));
                    acc3 = vmulq_f64(acc3, vcvt_f64_f32(vget_high_f32(bv)));
                } else {
                    acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(av)));
                    acc1 = vaddq_f64(acc1, vcvt_f64_f32(vget_high_f32(av)));
                    acc2 = vaddq_f64(acc2, vcvt_f64_f32(vget_low_f32(bv)));
                    acc3 = vaddq_f64(acc3, vcvt_f64_f32(vget_high_f32(bv)));
                }
                av = vcombine_f32(vcvt_f32_f64(acc0), vcvt_f32_f64(acc1));
                bv = vcombine_f32(vcvt_f32_f64(acc2), vcvt_f32_f64(acc3));
            };
            step(a0, b0);
            step(a1, b1);
            step(a2, b2);
            step(a3, b3);
            t4x4(a0, a1, a2, a3);
            t4x4(b0, b1, b2, b3);
            vst1q_f32(d0 + j, a0); vst1q_f32(d1 + j, a1);
            vst1q_f32(d2 + j, a2); vst1q_f32(d3 + j, a3);
            vst1q_f32(d4 + j, b0); vst1q_f32(d5 + j, b1);
            vst1q_f32(d6 + j, b2); vst1q_f32(d7 + j, b3);
        }
        if (j < d_size) {
            double carry[8] = {
                vgetq_lane_f64(acc0, 0), vgetq_lane_f64(acc0, 1),
                vgetq_lane_f64(acc1, 0), vgetq_lane_f64(acc1, 1),
                vgetq_lane_f64(acc2, 0), vgetq_lane_f64(acc2, 1),
                vgetq_lane_f64(acc3, 0), vgetq_lane_f64(acc3, 1),
            };
            for (int k = 0; k < 8; ++k) {
                const float* sk = src + (r + k) * d_size;
                float* dk = dst + (r + k) * d_size;
                double c = carry[k];
                for (int64_t jj = j; jj < d_size; ++jj) {
                    if constexpr (Product) c *= static_cast<double>(sk[jj]);
                    else c += static_cast<double>(sk[jj]);
                    dk[jj] = static_cast<float>(c);
                }
            }
        }
    }
    for (; r < row_end; ++r) {
        const float* s = src + r * d_size;
        float* d = dst + r * d_size;
        double acc = Product ? 1.0 : 0.0;
        for (int64_t j = 0; j < d_size; ++j) {
            if constexpr (Product) acc *= static_cast<double>(s[j]);
            else acc += static_cast<double>(s[j]);
            d[j] = static_cast<float>(acc);
        }
    }
}
#endif

template <bool Product>
static inline bool try_cumscan_f32_lastdim(const Tensor& src, Tensor& result,
                                           DType out_dtype, int64_t outer,
                                           int64_t inner, int64_t d_size) {
    if (out_dtype != DType::Float32 || inner != 1 || outer < 8 || d_size < 16) {
        return false;
    }
    const float* sp = src.data_ptr<float>();
    float* dp = result.data_ptr<float>();
    const int64_t raw_grain = std::max<int64_t>(8, GRAIN_SIZE / d_size);
    const int64_t row_grain = (raw_grain + 7) & ~int64_t(7);
    const bool use_par =
        (outer * d_size > GRAIN_SIZE) && (outer > row_grain) &&
        (get_num_threads() > 1) && !in_parallel_region();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = __builtin_cpu_supports("avx512f") != 0;
    static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
    if (has_avx512) {
        if (use_par) {
            parallel_for(0, outer, row_grain, [&](int64_t b, int64_t e) {
                cumscan_f32_rows_avx512<Product>(sp, dp, b, e, d_size);
            });
        } else {
            cumscan_f32_rows_avx512<Product>(sp, dp, 0, outer, d_size);
        }
        return true;
    }
    if (has_avx2) {
        if (use_par) {
            parallel_for(0, outer, row_grain, [&](int64_t b, int64_t e) {
                cumscan_f32_rows_avx2<Product>(sp, dp, b, e, d_size);
            });
        } else {
            cumscan_f32_rows_avx2<Product>(sp, dp, 0, outer, d_size);
        }
        return true;
    }
#elif defined(__aarch64__)
    if (use_par) {
        parallel_for(0, outer, row_grain, [&](int64_t b, int64_t e) {
            cumscan_f32_rows_neon<Product>(sp, dp, b, e, d_size);
        });
    } else {
        cumscan_f32_rows_neon<Product>(sp, dp, 0, outer, d_size);
    }
    return true;
#endif
    return false;
}

static inline Tensor alloc_scan_out_cpu(const Tensor& src, DType out_dtype) {
    std::vector<int64_t> shape = static_cast<std::vector<int64_t>>(src.shape());
    if (src.device().is_cpu() && subByteElementPerByte(out_dtype) == 1) {
        const size_t nbytes = static_cast<size_t>(src.numel()) * elementSize(out_dtype);
        Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
        return Tensor(make_intrusive<TensorImpl>(
            std::move(storage), std::move(shape), out_dtype));
    }
    return Tensor::empty(shape, out_dtype, src.device());
}

Tensor cumsum_cpu(const Tensor& self, int64_t dim, std::optional<DType> dtype) {
    int64_t nd = self.dim();
    dim = wrap_scan_dim(dim, nd);
    DType out_dtype = dtype.value_or(isIntegralType(self.dtype(), true) ? DType::Int64
                                                                         : self.dtype());
    Tensor src = (self.dtype() == out_dtype) ? self.contiguous() : self.to(out_dtype).contiguous();
    if (nd == 0) {
        Tensor result = Tensor::empty({}, out_dtype, src.device());
        result.copy_(src);
        return result;
    }
    if (isComplexType(out_dtype)) {
        const DType compute_dtype =
            out_dtype == DType::ComplexDouble ? DType::ComplexDouble : DType::ComplexFloat;
        Tensor compute_src = src.dtype() == compute_dtype ? src : src.to(compute_dtype);
        if (compute_dtype == DType::ComplexDouble) {
            return complex_scan_cpu<tensorplay::complex<double>, false>(compute_src, dim)
                .to(out_dtype);
        }
        return complex_scan_cpu<tensorplay::complex<float>, false>(compute_src, dim)
            .to(out_dtype);
    }
    Tensor result = alloc_scan_out_cpu(src, out_dtype);
    int64_t d_size = src.size(dim);
    if (d_size == 0 || src.numel() == 0) return result;
    int64_t outer = 1, inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(src.shape()), dim, outer, inner);

    if (try_cumscan_f32_lastdim<false>(src, result, out_dtype, outer, inner, d_size)) {
        return result;
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (scan_rows_take(inner, d_size) &&
        scan_half_rows<false>(src, result, out_dtype, outer, d_size)) {
        return result;
    }
    if (scan_columns_take(inner, d_size) &&
        scan_half_columns<false>(src, result, out_dtype, outer, d_size, inner)) {
        return result;
    }
#endif

#define TP_CUMSUM_FLOAT(ctype, acc_t, name) \
    case DType::name: \
        cum_base<ctype, acc_t>(result.data_ptr<ctype>(), src.data_ptr<ctype>(), d_size, outer, inner, \
                               static_cast<ctype>(0), [](acc_t a, acc_t x) { return a + x; }); \
        break;
#define TP_CUMSUM_INT(ctype, name) \
    case DType::name: \
        cum_base<ctype, ctype>(result.data_ptr<ctype>(), src.data_ptr<ctype>(), d_size, outer, inner, \
                               static_cast<ctype>(0), [](ctype a, ctype x) { return static_cast<ctype>(a + x); }); \
        break;
    switch (out_dtype) {
        TP_CUMSUM_INT(uint8_t, UInt8)
        TP_CUMSUM_INT(int8_t, Int8)
        TP_CUMSUM_INT(int16_t, Int16)
        TP_CUMSUM_INT(int32_t, Int32)
        TP_CUMSUM_INT(int64_t, Int64)
        TP_CUMSUM_INT(uint16_t, UInt16)
        TP_CUMSUM_INT(uint32_t, UInt32)
        TP_CUMSUM_INT(uint64_t, UInt64)
        TP_CUMSUM_INT(bool, Bool)
        TP_CUMSUM_FLOAT(float, double, Float32)
        TP_CUMSUM_FLOAT(double, double, Float64)
        TP_CUMSUM_FLOAT(Half, float, Float16)
        TP_CUMSUM_FLOAT(BFloat16, float, BFloat16)
        default: TP_THROW(TypeError, "cumsum: unsupported dtype");
    }
#undef TP_CUMSUM_FLOAT
#undef TP_CUMSUM_INT
    return result;
}

namespace {

template <typename index_t>
Tensor repeat_interleave_indices_cpu_impl(
        const Tensor& repeats, std::optional<int64_t> output_size) {
    Tensor rep = repeats.contiguous();
    const int64_t size = rep.numel();
    if (size == 0) {
        return Tensor::empty({0}, repeats.dtype(), repeats.device());
    }

    const index_t* repeat_ptr = rep.data_ptr<index_t>();
    if (!output_size.has_value()) {
        for (int64_t i = 0; i < size; ++i) {
            if (repeat_ptr[i] < 0) {
                TP_THROW(RuntimeError, "repeats can not be negative");
            }
        }
    }

    Tensor cumsum = cumsum_cpu(rep, 0, DType::Int64);
    const int64_t* cumsum_ptr = cumsum.data_ptr<int64_t>();
    const int64_t required_size = cumsum_ptr[size - 1];
    const int64_t result_size = output_size.value_or(required_size);
    if (result_size != required_size) {
        TP_THROW(RuntimeError, "allocated size does not match required size");
    }

    Tensor result = Tensor::empty(
        {result_size}, repeats.dtype(), repeats.device());
    index_t* result_ptr = result.data_ptr<index_t>();
    parallel_for(0, size, 1, [&](int64_t begin, int64_t end_index) {
        for (int64_t i = begin; i < end_index; ++i) {
            const int64_t end = cumsum_ptr[i];
            const int64_t count = static_cast<int64_t>(repeat_ptr[i]);
            const int64_t start = end - count;
            if (count < 0 || start < 0 || end > result_size) {
                TP_THROW(RuntimeError, "repeats can not be negative");
            }
            for (int64_t j = start; j < end; ++j) {
                result_ptr[j] = static_cast<index_t>(i);
            }
        }
    });
    return result;
}

} // anonymous namespace

Tensor repeat_interleave_indices_cpu(
        const Tensor& repeats, std::optional<int64_t> output_size) {
    if (repeats.dim() != 1) {
        TP_THROW(RuntimeError,
                 "repeat_interleave only accepts a 1D vector as repeats");
    }
    switch (repeats.dtype()) {
        case DType::UInt8:
            return repeat_interleave_indices_cpu_impl<uint8_t>(
                repeats, output_size);
        case DType::Int8:
            return repeat_interleave_indices_cpu_impl<int8_t>(
                repeats, output_size);
        case DType::Int16:
            return repeat_interleave_indices_cpu_impl<int16_t>(
                repeats, output_size);
        case DType::Int32:
            return repeat_interleave_indices_cpu_impl<int32_t>(
                repeats, output_size);
        case DType::Int64:
            return repeat_interleave_indices_cpu_impl<int64_t>(
                repeats, output_size);
        default:
            TP_THROW(RuntimeError,
                     "repeats must have an integer index dtype");
    }
}

namespace {

static inline void repeat_u32_range(uint32_t* __restrict dst,
                                    const uint32_t* __restrict src,
                                    int64_t begin, int64_t end,
                                    int64_t repeats) {
    if (repeats == 1) {
        std::memcpy(dst + begin, src + begin,
                    static_cast<size_t>(end - begin) * sizeof(uint32_t));
        return;
    }
    int64_t i = begin;
#if defined(__aarch64__)
    if (repeats == 2) {
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t x = vld1q_u32(src + i);
            const uint32x4x2_t v = {{x, x}};
            vst2q_u32(dst + i * 2, v);
        }
    } else if (repeats == 3) {
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t x = vld1q_u32(src + i);
            const uint32x4x3_t v = {{x, x, x}};
            vst3q_u32(dst + i * 3, v);
        }
    } else if (repeats == 4) {
        for (; i + 4 <= end; i += 4) {
            const uint32x4_t x = vld1q_u32(src + i);
            const uint32x4x4_t v = {{x, x, x, x}};
            vst4q_u32(dst + i * 4, v);
        }
    }
#elif defined(__x86_64__)
    if (repeats == 2) {
        for (; i + 4 <= end; i += 4) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2), _mm_unpacklo_epi32(v, v));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 2 + 4), _mm_unpackhi_epi32(v, v));
        }
    } else if (repeats == 3) {
        for (; i + 4 <= end; i += 4) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i o0 = _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 0, 0));
            const __m128i o1 = _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 2, 1, 1));
            const __m128i o2 = _mm_shuffle_epi32(v, _MM_SHUFFLE(3, 3, 3, 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 3), o0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 3 + 4), o1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 3 + 8), o2);
        }
    } else if (repeats == 4) {
        for (; i + 4 <= end; i += 4) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4),      _mm_shuffle_epi32(v, _MM_SHUFFLE(0, 0, 0, 0)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4 + 4),  _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 1, 1, 1)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4 + 8),  _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 2, 2, 2)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 4 + 12), _mm_shuffle_epi32(v, _MM_SHUFFLE(3, 3, 3, 3)));
        }
    }
#endif
    for (; i < end; ++i) {
        const uint32_t v = src[i];
        uint32_t* d = dst + i * repeats;
        for (int64_t r = 0; r < repeats; ++r) d[r] = v;
    }
}

template <typename cell_t>
static inline void repeat_cell_range(cell_t* __restrict dst,
                                     const cell_t* __restrict src,
                                     int64_t begin, int64_t end,
                                     int64_t repeats) {
    if (repeats == 1) {
        std::memcpy(dst + begin, src + begin,
                    static_cast<size_t>(end - begin) * sizeof(cell_t));
        return;
    }
    for (int64_t i = begin; i < end; ++i) {
        const cell_t v = src[i];
        cell_t* d = dst + i * repeats;
        for (int64_t r = 0; r < repeats; ++r) d[r] = v;
    }
}

Tensor repeat_interleave_int_composite_fallback(
        const Tensor& self, int64_t repeats,
        std::optional<int64_t> dim_opt,
        std::optional<int64_t> output_size) {
    Tensor input = dim_opt.has_value() ? self : self.flatten();
    const int64_t raw_dim = dim_opt.value_or(0);
    int64_t dim = 0;
    if (self.dim() == 0) {
        if (raw_dim != 0 && raw_dim != -1) {
            TP_THROW(IndexError,
                     "Dimension out of range (expected to be in range of [-1, 0], but got ",
                     raw_dim, ")");
        }
        dim = 0;
    } else {
        dim = wrap_dim(raw_dim, self.dim());
    }
    if (repeats < 0) {
        TP_THROW(RuntimeError, "repeats can not be negative");
    }
    input = input.unsqueeze(dim + 1);
    std::vector<int64_t> expand_shape =
        static_cast<std::vector<int64_t>>(input.shape());
    expand_shape[static_cast<size_t>(dim + 1)] = repeats;
    input = input.expand(expand_shape);
    const int64_t calculated_size = repeats * expand_shape[static_cast<size_t>(dim)];
    if (output_size.has_value() && *output_size != calculated_size) {
        TP_THROW(RuntimeError, "allocated size does not match required size");
    }
    return input.clone(0).flatten(dim, dim + 1);
}

} // anonymous namespace

Tensor repeat_interleave_int_cpu(
        const Tensor& self, int64_t repeats,
        std::optional<int64_t> dim_opt,
        std::optional<int64_t> output_size) {
    if ((GradMode::is_enabled() && self.requires_grad()) ||
        (self.unsafeGetTensorImpl() && self.unsafeGetTensorImpl()->is_batched()) ||
        self.dim() == 0 ||
        isQuantizedType(self.dtype()) ||
        subByteElementPerByte(self.dtype()) > 1 ||
        self.is_conj() || self.is_neg()) {
        return repeat_interleave_int_composite_fallback(
            self, repeats, dim_opt, output_size);
    }

    const int64_t nd = self.dim();
    const int64_t dim = wrap_dim(dim_opt.value_or(0), nd);
    if (repeats < 0) {
        TP_THROW(RuntimeError, "repeats can not be negative");
    }

    int64_t outer = 1;
    int64_t dim_size = 0;
    int64_t inner = 1;
    std::vector<int64_t> out_shape;
    if (!dim_opt.has_value()) {
        dim_size = self.numel();
        const int64_t calculated_size = repeats * dim_size;
        if (output_size.has_value() && *output_size != calculated_size) {
            TP_THROW(RuntimeError, "allocated size does not match required size");
        }
        out_shape = {calculated_size};
    } else {
        const IntArrayRef sh = self.sizes();
        dim_size = sh[static_cast<size_t>(dim)];
        for (int64_t i = 0; i < dim; ++i) outer *= sh[static_cast<size_t>(i)];
        for (int64_t i = dim + 1; i < nd; ++i) inner *= sh[static_cast<size_t>(i)];
        const int64_t calculated_size = repeats * dim_size;
        if (output_size.has_value() && *output_size != calculated_size) {
            TP_THROW(RuntimeError, "allocated size does not match required size");
        }
        out_shape.assign(sh.begin(), sh.end());
        out_shape[static_cast<size_t>(dim)] = calculated_size;
    }

    const size_t elem_bytes = elementSize(self.dtype());
    const int64_t total_slices = outer * dim_size;
    const size_t out_numel = static_cast<size_t>(total_slices) *
        static_cast<size_t>(repeats) * static_cast<size_t>(inner);
    const size_t out_bytes = out_numel * elem_bytes;
    Storage storage(out_bytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    Tensor out(make_intrusive<TensorImpl>(
        std::move(storage), std::move(out_shape), self.dtype()));
    if (out_numel == 0) return out;

    Tensor src_owned;
    const Tensor& src = self.is_contiguous() ? self : (src_owned = self.contiguous());
    const char* sp = static_cast<const char*>(src.data_ptr());
    char* dp = static_cast<char*>(out.data_ptr());
    constexpr size_t kMinParallelBytes = 131072;  // 128 KiB
    const bool use_par =
        (out_bytes > kMinParallelBytes) && (total_slices > 1) &&
        (get_num_threads() > 1) && !in_parallel_region();

    if (inner == 1) {
        const int64_t grain = std::max<int64_t>(
            1, GRAIN_SIZE / std::max<int64_t>(repeats, 1));
        if (elem_bytes == 4) {
            const auto* s32 = reinterpret_cast<const uint32_t*>(sp);
            auto* d32 = reinterpret_cast<uint32_t*>(dp);
            if (use_par) {
                parallel_for(0, total_slices, grain, [&](int64_t b, int64_t e) {
                    repeat_u32_range(d32, s32, b, e, repeats);
                });
            } else {
                repeat_u32_range(d32, s32, 0, total_slices, repeats);
            }
            return out;
        }
        if (elem_bytes == 8) {
            const auto* s64 = reinterpret_cast<const uint64_t*>(sp);
            auto* d64 = reinterpret_cast<uint64_t*>(dp);
            if (use_par) {
                parallel_for(0, total_slices, grain, [&](int64_t b, int64_t e) {
                    repeat_cell_range(d64, s64, b, e, repeats);
                });
            } else {
                repeat_cell_range(d64, s64, 0, total_slices, repeats);
            }
            return out;
        }
        if (elem_bytes == 2) {
            const auto* s16 = reinterpret_cast<const uint16_t*>(sp);
            auto* d16 = reinterpret_cast<uint16_t*>(dp);
            if (use_par) {
                parallel_for(0, total_slices, grain, [&](int64_t b, int64_t e) {
                    repeat_cell_range(d16, s16, b, e, repeats);
                });
            } else {
                repeat_cell_range(d16, s16, 0, total_slices, repeats);
            }
            return out;
        }
        if (elem_bytes == 1) {
            const auto* s8 = reinterpret_cast<const uint8_t*>(sp);
            auto* d8 = reinterpret_cast<uint8_t*>(dp);
            if (use_par) {
                parallel_for(0, total_slices, grain, [&](int64_t b, int64_t e) {
                    repeat_cell_range(d8, s8, b, e, repeats);
                });
            } else {
                repeat_cell_range(d8, s8, 0, total_slices, repeats);
            }
            return out;
        }
    }

    const size_t block_bytes = static_cast<size_t>(inner) * elem_bytes;
    const size_t out_stride = block_bytes * static_cast<size_t>(repeats);
    auto copy_blocks = [&](int64_t b, int64_t e) {
        for (int64_t s_idx = b; s_idx < e; ++s_idx) {
            const char* s = sp + static_cast<size_t>(s_idx) * block_bytes;
            char* d = dp + static_cast<size_t>(s_idx) * out_stride;
            for (int64_t r = 0; r < repeats; ++r) {
                std::memcpy(d + static_cast<size_t>(r) * block_bytes, s, block_bytes);
            }
        }
    };
    if (use_par) {
        const int64_t grain = std::max<int64_t>(
            1, GRAIN_SIZE / std::max<int64_t>(inner * repeats, 1));
        parallel_for(0, total_slices, grain, copy_blocks);
    } else {
        copy_blocks(0, total_slices);
    }
    return out;
}

Tensor cumprod_cpu(const Tensor& self, int64_t dim, std::optional<DType> dtype) {
    int64_t nd = self.dim();
    dim = wrap_scan_dim(dim, nd);
    DType out_dtype = dtype.value_or(isIntegralType(self.dtype(), true) ? DType::Int64
                                                                         : self.dtype());
    Tensor src = (self.dtype() == out_dtype) ? self.contiguous() : self.to(out_dtype).contiguous();
    if (nd == 0) {
        Tensor result = Tensor::empty({}, out_dtype, src.device());
        result.copy_(src);
        return result;
    }
    if (isComplexType(out_dtype)) {
        const DType compute_dtype =
            out_dtype == DType::ComplexDouble ? DType::ComplexDouble : DType::ComplexFloat;
        Tensor compute_src = src.dtype() == compute_dtype ? src : src.to(compute_dtype);
        if (compute_dtype == DType::ComplexDouble) {
            return complex_scan_cpu<tensorplay::complex<double>, true>(compute_src, dim)
                .to(out_dtype);
        }
        return complex_scan_cpu<tensorplay::complex<float>, true>(compute_src, dim)
            .to(out_dtype);
    }
    Tensor result = alloc_scan_out_cpu(src, out_dtype);
    int64_t d_size = src.size(dim);
    if (d_size == 0 || src.numel() == 0) return result;
    int64_t outer = 1, inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(src.shape()), dim, outer, inner);
    if (try_cumscan_f32_lastdim<true>(src, result, out_dtype, outer, inner, d_size)) {
        return result;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (scan_rows_take(inner, d_size) &&
        scan_half_rows<true>(src, result, out_dtype, outer, d_size)) {
        return result;
    }
    if (scan_columns_take(inner, d_size) &&
        scan_half_columns<true>(src, result, out_dtype, outer, d_size, inner)) {
        return result;
    }
#endif
#define TP_CUMPROD_FLOAT(ctype, acc_t, name) \
    case DType::name: \
        cum_base<ctype, acc_t>(result.data_ptr<ctype>(), src.data_ptr<ctype>(), d_size, outer, inner, \
                               static_cast<ctype>(1), [](acc_t a, acc_t x) { return a * x; }); \
        break;
#define TP_CUMPROD_INT(ctype, name) \
    case DType::name: \
        cum_base<ctype, ctype>(result.data_ptr<ctype>(), src.data_ptr<ctype>(), d_size, outer, inner, \
                               static_cast<ctype>(1), [](ctype a, ctype x) { return static_cast<ctype>(a * x); }); \
        break;
    switch (out_dtype) {
        TP_CUMPROD_INT(uint8_t, UInt8)
        TP_CUMPROD_INT(int8_t, Int8)
        TP_CUMPROD_INT(int16_t, Int16)
        TP_CUMPROD_INT(int32_t, Int32)
        TP_CUMPROD_INT(int64_t, Int64)
        TP_CUMPROD_INT(uint16_t, UInt16)
        TP_CUMPROD_INT(uint32_t, UInt32)
        TP_CUMPROD_INT(uint64_t, UInt64)
        TP_CUMPROD_INT(bool, Bool)
        TP_CUMPROD_FLOAT(float, double, Float32)
        TP_CUMPROD_FLOAT(double, double, Float64)
        TP_CUMPROD_FLOAT(Half, float, Float16)
        TP_CUMPROD_FLOAT(BFloat16, float, BFloat16)
        default: TP_THROW(TypeError, "cumprod: unsupported dtype");
    }
#undef TP_CUMPROD_FLOAT
#undef TP_CUMPROD_INT
    return result;
}

Tensor logcumsumexp_cpu(const Tensor& self, int64_t dim, std::optional<DType> dtype) {
    // Stable recurrence: m = max(x, acc), then
    // result = m + log1p(exp(-|x - acc|)).
    int64_t nd = self.dim();
    dim = wrap_scan_dim(dim, nd);
    DType out_dtype = dtype.value_or(self.dtype());
    Tensor src = (self.dtype() == out_dtype) ? self.contiguous() : self.to(out_dtype).contiguous();
    if (isComplexType(out_dtype)) {
        if (nd == 0) {
            Tensor result = Tensor::empty({}, out_dtype, src.device());
            result.copy_(src);
            return result;
        }
        const DType compute_dtype =
            out_dtype == DType::ComplexDouble ? DType::ComplexDouble : DType::ComplexFloat;
        Tensor compute_src = src.dtype() == compute_dtype ? src : src.to(compute_dtype);
        if (compute_dtype == DType::ComplexDouble) {
            return complex_logcumsumexp_cpu<tensorplay::complex<double>>(compute_src, dim)
                .to(out_dtype);
        }
        return complex_logcumsumexp_cpu<tensorplay::complex<float>>(compute_src, dim)
            .to(out_dtype);
    }
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(src.shape()), out_dtype, src.device());
    if (nd == 0) {
        switch (out_dtype) {
            case DType::Float32:
            case DType::Float64:
            case DType::Float16:
            case DType::BFloat16:
                result.copy_(src);
                return result;
            default:
                TP_THROW(TypeError, "logcumsumexp: unsupported dtype");
        }
    }
    int64_t d_size = src.size(dim);
    if (d_size == 0 || src.numel() == 0) return result;
    int64_t outer = 1, inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(src.shape()), dim, outer, inner);
#define TP_LCSE_CASE(ctype, acc_t, name) \
    case DType::name: { \
        ctype* d = result.data_ptr<ctype>(); \
        const ctype* s = src.data_ptr<ctype>(); \
        constexpr acc_t neg_inf = -std::numeric_limits<acc_t>::infinity(); \
        const int64_t slice_grain = \
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1)); \
        parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) { \
            for (int64_t si = b; si < e; ++si) { \
                int64_t o = si / inner, in2 = si % inner; \
                acc_t acc = neg_inf; \
                const ctype* sp = s + o * d_size * inner + in2; \
                ctype* dp = d + o * d_size * inner + in2; \
                for (int64_t j = 0; j < d_size; ++j) { \
                    acc_t x = static_cast<acc_t>(sp[j * inner]); \
                    acc_t m = std::max(x, acc); \
                    acc = (m == neg_inf) ? m : (m + std::log1p(std::exp(-std::fabs(x - acc)))); \
                    dp[j * inner] = static_cast<ctype>(acc); \
                } \
            } \
        }); \
        break; \
    }
    switch (out_dtype) {
        TP_LCSE_CASE(float, float, Float32)
        TP_LCSE_CASE(double, double, Float64)
        TP_LCSE_CASE(Half, float, Float16)
        TP_LCSE_CASE(BFloat16, float, BFloat16)
        default: TP_THROW(TypeError, "logcumsumexp: unsupported dtype");
    }
#undef TP_LCSE_CASE
    return result;
}

// ---------------------------------------------------------------------------
// gather
//
// The backward result is initialized to zero and accumulates each gradient
// into the indexed locations.
// ---------------------------------------------------------------------------

// One answer per index element, with nothing after the gathered axis on either
// side.  The index and the destination are then walked in order and only the
// source jumps by whole rows, so the row a pick lands in is a demand miss no
// stride pattern predicts; the line behind a pick a few steps ahead is asked
// for while the current element is answered.
template <typename ctype>
void gather_named_rows(const ctype* __restrict self, const int64_t* __restrict index,
                       ctype* __restrict result,
                       int64_t idx_outer, int64_t idx_dim_size,
                       int64_t self_dim_size, int64_t self_inner) {
    const uint64_t limit = static_cast<uint64_t>(self_dim_size);
    const int64_t self_row_stride = self_dim_size * self_inner;
    const bool fits_l1 =
        (self_inner == 1) &&
        (static_cast<size_t>(self_dim_size) * sizeof(ctype) <= 8192u);

    auto body = [&](int64_t gb, int64_t ge) {
        if (fits_l1) {
            // Each source row fits in L1d and rows walk sequentially across g:
            // avoid issuing a prefetch storm or reading ip_row twice; unroll 4x
            // with a single combined unsigned bounds check per 4 elements.
            for (int64_t g = gb; g < ge; ++g) {
                const ctype* __restrict s_g = self + g * self_row_stride;
                const int64_t* __restrict ip_row = index + g * idx_dim_size;
                ctype* __restrict d_row = result + g * idx_dim_size;
                int64_t c = 0;
                for (; c + 4 <= idx_dim_size; c += 4) {
                    const int64_t p0 = ip_row[c + 0];
                    const int64_t p1 = ip_row[c + 1];
                    const int64_t p2 = ip_row[c + 2];
                    const int64_t p3 = ip_row[c + 3];
                    if (static_cast<uint64_t>(p0) >= limit ||
                        static_cast<uint64_t>(p1) >= limit ||
                        static_cast<uint64_t>(p2) >= limit ||
                        static_cast<uint64_t>(p3) >= limit) {
                        TP_THROW(IndexError, "gather", ": index out of range");
                    }
                    d_row[c + 0] = s_g[p0];
                    d_row[c + 1] = s_g[p1];
                    d_row[c + 2] = s_g[p2];
                    d_row[c + 3] = s_g[p3];
                }
                for (; c < idx_dim_size; ++c) {
                    const int64_t pick = ip_row[c];
                    if (static_cast<uint64_t>(pick) >= limit) {
                        TP_THROW(IndexError, "gather", ": index out of range");
                    }
                    d_row[c] = s_g[pick];
                }
            }
            return;
        }
        constexpr int64_t kLookahead = 8;
        for (int64_t g = gb; g < ge; ++g) {
            const ctype* __restrict s_g = self + g * self_row_stride;
            const int64_t* __restrict ip_row = index + g * idx_dim_size;
            ctype* __restrict d_row = result + g * idx_dim_size;
            for (int64_t c = 0; c < idx_dim_size; ++c) {
                if (c + kLookahead < idx_dim_size) {
                    const int64_t next_pick = ip_row[c + kLookahead];
                    if (static_cast<uint64_t>(next_pick) < limit) {
                        prefetch_read(s_g + next_pick * self_inner);
                    }
                }
                const int64_t pick = ip_row[c];
                if (static_cast<uint64_t>(pick) >= limit) {
                    TP_THROW(IndexError, "gather", ": index out of range");
                }
                d_row[c] = s_g[pick * self_inner];
            }
        }
    };

    const int64_t total_elems = idx_outer * idx_dim_size;
    if (total_elems <= GRAIN_SIZE || get_num_threads() <= 1 || in_parallel_region()) {
        body(0, idx_outer);
    } else {
        const int64_t row_grain =
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(idx_dim_size, 1));
        parallel_for(0, idx_outer, row_grain, body);
    }
}

Tensor gather_cpu(const Tensor& self, int64_t dim, const Tensor& index) {
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    if (index.dim() != nd) {
        TP_THROW(IndexError, "Index must have same number of dimensions as input tensor");
    }
    for (int64_t i = 0; i < nd; ++i) {
        if (i != dim && index.size(i) > self.size(i)) {
            TP_THROW(IndexError, "Size does not match at dimension ", i,
                     " (input: ", self.size(i), ", index: ", index.size(i), ")");
        }
    }
    Tensor self_c = self.contiguous();
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(index.shape()), self.dtype(), self.device());
    // Decomposition runs over the RESULT (=index) shape; the source read
    // for i != dim, so the two extents may differ).
    int64_t idx_outer = 1;
    for (int64_t i = 0; i < dim; ++i) idx_outer *= index.size(i);
    int64_t idx_inner = 1;
    for (int64_t i = dim + 1; i < nd; ++i) idx_inner *= index.size(i);
    int64_t self_inner = 1;
    for (int64_t i = dim + 1; i < nd; ++i) self_inner *= self.size(i);
    int64_t idx_dim_size = index.size(dim);
    int64_t self_dim_size = self.size(dim);

    if (idx_inner > 1 && is_broadcast_inner_index(index, dim)) {
        Tensor idx_owner;
        const int64_t* ip =
            prepare_broadcast_inner_index_cpu(index, dim, idx_owner);
        const int64_t total_rows = idx_outer * idx_dim_size;
        const size_t row_bytes =
            static_cast<size_t>(idx_inner) * self_c.itemsize();
        const size_t elem_size = self_c.itemsize();
        const uint8_t* s_bytes =
            reinterpret_cast<const uint8_t*>(self_c.data_ptr());
        uint8_t* d_bytes = reinterpret_cast<uint8_t*>(result.data_ptr());
        auto copy_range = [&](int64_t begin, int64_t end) {
            for (int64_t r = begin; r < end; ++r) {
                const int64_t g = r / idx_dim_size;
                const int64_t pick = ip[r];
                if (pick < 0 || pick >= self_dim_size) {
                    TP_THROW(IndexError, "gather", ": index out of range");
                }
                const uint8_t* src_p =
                    s_bytes + static_cast<size_t>((g * self_dim_size + pick) * self_inner) * elem_size;
                uint8_t* dst_p =
                    d_bytes + static_cast<size_t>(r * idx_inner) * elem_size;
                std::memcpy(dst_p, src_p, row_bytes);
            }
        };
        if (total_rows * idx_inner >= GRAIN_SIZE) {
            const int64_t row_grain =
                std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(idx_inner, 1));
            parallel_for(0, total_rows, row_grain, copy_range);
        } else {
            copy_range(0, total_rows);
        }
        return result;
    }

    Tensor idx_c = prepare_index_cpu(index);

// The gather walks the elements of the index shape one at a time: the
// position inside the shape is kept in step instead of being divided for
// every element, and the answer is written where the walk is.  The index
// values are checked where they are read.
#define TP_GATHER_CASE(ctype, name) \
    case DType::name: { \
        const ctype* s = self_c.data_ptr<ctype>(); \
        const int64_t* ip = idx_c.data_ptr<int64_t>(); \
        ctype* d = result.data_ptr<ctype>(); \
        const int64_t row_elems = idx_dim_size * idx_inner; \
        if (idx_inner == 1) { \
            gather_named_rows<ctype>(s, ip, d, idx_outer, idx_dim_size, self_dim_size, self_inner); \
            break; \
        } \
        parallel_for(0, idx_outer * row_elems, GRAIN_SIZE, [&](int64_t begin, int64_t end) { \
            int64_t g = begin / row_elems; \
            int64_t within = begin - g * row_elems; \
            int64_t c = within / idx_inner; \
            int64_t t = within - c * idx_inner; \
            const ctype* s_g = s + g * self_dim_size * self_inner; \
            const int64_t* ip_g = ip + g * row_elems; \
            const int64_t* ip_row = ip_g + c * idx_inner; \
            ctype* d_p = d + begin; \
            for (int64_t u = begin; u < end; ++u) { \
                const int64_t pick = ip_row[t]; \
                if (pick < 0 || pick >= self_dim_size) { \
                    TP_THROW(IndexError, "gather", ": index out of range"); \
                } \
                d_p[0] = s_g[pick * self_inner + t]; \
                ++d_p; \
                if (++t == idx_inner) { \
                    t = 0; \
                    if (++c == idx_dim_size) { \
                        c = 0; \
                        ++g; \
                        s_g += self_dim_size * self_inner; \
                        ip_g += row_elems; \
                        ip_row = ip_g; \
                    } else { \
                        ip_row += idx_inner; \
                    } \
                } \
            } \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_GATHER_CASE)
        default: TP_THROW(TypeError, "gather: unsupported dtype");
    }
#undef TP_GATHER_CASE
    return result;
}

// ---------------------------------------------------------------------------
// scatter / scatter_add
//
// Every destination element is written by exactly one task: the index's
// scatter axis is walked in order inside a task, and tasks split only the
// positions beside it.  Repeated indices therefore accumulate, or let the
// last one win, exactly as a serial walk would.
// ---------------------------------------------------------------------------

enum class ScatterMode { Assign, Add };

// Index layout [outer][dim][inner]; destination layout [outer][self_dim]
// [self_inner].  The elements of the index shape are walked one at a time.
template <typename T, ScatterMode Mode>
static void scatter_lines(T* d, const int64_t* ip, const T* vp,
                          int64_t idx_outer, int64_t idx_dim_size, int64_t idx_inner,
                          int64_t self_dim_size, int64_t self_inner,
                          const char* op) {
    if (idx_outer == 0 || idx_dim_size == 0 || idx_inner == 0) return;
    // A task owns one outer slot and a run of inner positions and walks the
    // scattered axis in order, so a repeated index accumulates, or lets the
    // last one win, exactly as a serial walk would.  The index values are
    // checked where they are read.
    const int64_t chunk_t = std::min<int64_t>(
        idx_inner, std::max<int64_t>(1, GRAIN_SIZE / idx_dim_size));
    // A destination line that two tasks both own is fetched and written
    // twice, so a run of inner positions is widened to whole lines while
    // enough runs remain to keep the pool busy.  The index and source side
    // gain too: one line of each is then read by a single task.
    const int64_t lanes =
        std::max<int64_t>(1, 64 / static_cast<int64_t>(sizeof(T)));
    const int64_t run_t = (idx_inner / lanes >= 8 && chunk_t < lanes)
        ? std::max<int64_t>(1, std::min<int64_t>(idx_inner / 8, lanes))
        : chunk_t;
    const int64_t nchunk_t = (idx_inner + run_t - 1) / run_t;
    const int64_t task_grain =
        std::max<int64_t>(1, GRAIN_SIZE / (idx_dim_size * run_t));
    parallel_for(0, idx_outer * nchunk_t, task_grain, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            const int64_t g = task / nchunk_t;
            const int64_t t0 = (task - g * nchunk_t) * run_t;
            const int64_t t1 = std::min(t0 + run_t, idx_inner);
            const int64_t* idx_row = ip + g * idx_dim_size * idx_inner;
            const T* v_row = vp + g * idx_dim_size * idx_inner;
            T* d_slot = d + g * self_dim_size * self_inner;
            if (t1 - t0 == 1) {
                // One position beside the scattered axis: the axis is walked
                // in order, one element at a time, the way the reference
                // runtime walks it.
                for (int64_t j = 0; j < idx_dim_size; ++j) {
                    const int64_t pick = idx_row[0];
                    if (pick < 0 || pick >= self_dim_size) {
                        TP_THROW(IndexError, op, ": index out of range");
                    }
                    T* dst = d_slot + pick * self_inner + t0;
                    if constexpr (Mode == ScatterMode::Assign) {
                        *dst = v_row[0];
                    } else {
                        *dst += v_row[0];
                    }
                    idx_row += idx_inner;
                    v_row += idx_inner;
                }
                continue;
            }
            for (int64_t j = 0; j < idx_dim_size; ++j) {
                for (int64_t t = t0; t < t1; ++t) {
                    const int64_t pick = idx_row[t];
                    if (pick < 0 || pick >= self_dim_size) {
                        TP_THROW(IndexError, op, ": index out of range");
                    }
                    T* dst = d_slot + pick * self_inner + t;
                    if constexpr (Mode == ScatterMode::Assign) {
                        *dst = v_row[t];
                    } else {
                        *dst += v_row[t];
                    }
                }
                idx_row += idx_inner;
                v_row += idx_inner;
            }
        }
    });
}

template <typename T, ScatterMode Mode>
static void scatter_broadcast_inner(
    T* d, const int64_t* ip, const T* vp,
    int64_t idx_outer, int64_t idx_dim_size, int64_t idx_inner,
    int64_t self_dim_size, int64_t self_inner, const char* op) {
    if (idx_outer == 0 || idx_dim_size == 0 || idx_inner == 0) return;
    const int64_t total_work = idx_outer * idx_dim_size * idx_inner;
    const int64_t total_picks = idx_outer * idx_dim_size;
    for (int64_t i = 0; i < total_picks; ++i) {
        const int64_t pick = ip[i];
        if (pick < 0 || pick >= self_dim_size) {
            TP_THROW(IndexError, op, ": index out of range");
        }
    }
    if (total_work < 131072) {
        for (int64_t g = 0; g < idx_outer; ++g) {
            const int64_t* ip_g = ip + g * idx_dim_size;
            const T* v_g = vp + g * idx_dim_size * idx_inner;
            T* d_g = d + g * self_dim_size * self_inner;
            for (int64_t j = 0; j < idx_dim_size; ++j) {
                T* TP_RESTRICT dst = d_g + ip_g[j] * self_inner;
                const T* TP_RESTRICT src = v_g + j * idx_inner;
                if constexpr (Mode == ScatterMode::Assign) {
                    std::memcpy(dst, src, static_cast<size_t>(idx_inner) * sizeof(T));
                } else {
                    for (int64_t t = 0; t < idx_inner; ++t) {
                        dst[t] += src[t];
                    }
                }
            }
        }
        return;
    }
    const int64_t lanes = std::max<int64_t>(1, 64 / static_cast<int64_t>(sizeof(T)));
    const int64_t max_chunks = std::max<int64_t>(1, idx_inner / lanes);
    const int64_t nthreads = std::max<int64_t>(1, static_cast<int64_t>(get_num_threads()));
    const int64_t nchunk_t = std::min<int64_t>(max_chunks, nthreads);
    const int64_t raw_run = (idx_inner + nchunk_t - 1) / nchunk_t;
    const int64_t run_t = (nchunk_t > 1)
        ? (((raw_run + lanes - 1) / lanes) * lanes)
        : idx_inner;
    const int64_t actual_chunks = (idx_inner + run_t - 1) / run_t;
    parallel_for(0, idx_outer * actual_chunks, 1, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            const int64_t g = task / actual_chunks;
            const int64_t t0 = (task - g * actual_chunks) * run_t;
            const int64_t t1 = std::min(t0 + run_t, idx_inner);
            const int64_t len = t1 - t0;
            const int64_t* ip_g = ip + g * idx_dim_size;
            const T* v_g = vp + g * idx_dim_size * idx_inner;
            T* d_g = d + g * self_dim_size * self_inner;
            for (int64_t j = 0; j < idx_dim_size; ++j) {
                T* TP_RESTRICT dst = d_g + ip_g[j] * self_inner + t0;
                const T* TP_RESTRICT src = v_g + j * idx_inner + t0;
                if constexpr (Mode == ScatterMode::Assign) {
                    std::memcpy(dst, src, static_cast<size_t>(len) * sizeof(T));
                } else {
                    for (int64_t t = 0; t < len; ++t) {
                        dst[t] += src[t];
                    }
                }
            }
        }
    });
}

Tensor scatter_base_cpu(const Tensor& self, int64_t dim, const Tensor& index,
                        const Tensor& src, ScatterMode mode) {
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    if (index.dim() != nd) {
        TP_THROW(IndexError, "Index must have same number of dimensions as output tensor");
    }
    std::vector<int64_t> idx_shape(static_cast<std::vector<int64_t>>(index.shape()));
    Tensor src_b;
    if (src.numel() == 1) {
        src_b = src.expand(idx_shape).contiguous();
    } else if (src.sizes() == index.sizes() && src.is_contiguous()) {
        src_b = src;
    } else {
        std::vector<int64_t> bshape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(src.shape()), idx_shape);
        if (bshape != idx_shape) {
            TP_THROW(RuntimeError, "scatter: src shape must broadcast to the index shape");
        }
        src_b = src.expand(idx_shape).contiguous();
    }
    if (src_b.dtype() != self.dtype()) {
        src_b = src_b.to(self.dtype());
    }
    Tensor result = detail::contiguous_clone(self);
    int64_t idx_outer = 1;
    for (int64_t i = 0; i < dim; ++i) idx_outer *= index.size(i);
    int64_t idx_inner = 1;
    for (int64_t i = dim + 1; i < nd; ++i) idx_inner *= index.size(i);
    int64_t self_inner = 1;
    for (int64_t i = dim + 1; i < nd; ++i) self_inner *= self.size(i);
    int64_t idx_dim_size = index.size(dim);
    int64_t self_dim_size = self.size(dim);

    if (idx_inner > 1 && is_broadcast_inner_index(index, dim)) {
        Tensor idx_owner;
        const int64_t* ip =
            prepare_broadcast_inner_index_cpu(index, dim, idx_owner);
#define TP_SCATTER_BI_CASE(ctype, name) \
    case DType::name: \
        if (mode == ScatterMode::Assign) { \
            scatter_broadcast_inner<ctype, ScatterMode::Assign>( \
                result.data_ptr<ctype>(), ip, src_b.data_ptr<ctype>(), \
                idx_outer, idx_dim_size, idx_inner, self_dim_size, \
                self_inner, "scatter"); \
        } else { \
            scatter_broadcast_inner<ctype, ScatterMode::Add>( \
                result.data_ptr<ctype>(), ip, src_b.data_ptr<ctype>(), \
                idx_outer, idx_dim_size, idx_inner, self_dim_size, \
                self_inner, "scatter"); \
        } \
        break;
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_SCATTER_BI_CASE)
            default: TP_THROW(TypeError, "scatter: unsupported dtype");
        }
#undef TP_SCATTER_BI_CASE
        return result;
    }

    Tensor idx_c = prepare_index_cpu(index);
    // One destination element is produced for every index element:
    // out[oo][idx_value][t] <- src[oo][j][t].
#define TP_SCATTER_CASE(ctype, name) \
    case DType::name: \
        if (mode == ScatterMode::Assign) { \
            scatter_lines<ctype, ScatterMode::Assign>( \
                result.data_ptr<ctype>(), idx_c.data_ptr<int64_t>(), \
                src_b.data_ptr<ctype>(), idx_outer, idx_dim_size, \
                idx_inner, self_dim_size, self_inner, "scatter"); \
        } else { \
            scatter_lines<ctype, ScatterMode::Add>( \
                result.data_ptr<ctype>(), idx_c.data_ptr<int64_t>(), \
                src_b.data_ptr<ctype>(), idx_outer, idx_dim_size, \
                idx_inner, self_dim_size, self_inner, "scatter"); \
        } \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_SCATTER_CASE)
        default: TP_THROW(TypeError, "scatter: unsupported dtype");
    }
#undef TP_SCATTER_CASE
    return result;
}

Tensor scatter_add_cpu(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    return scatter_base_cpu(self, dim, index, src, ScatterMode::Add);
}

Tensor scatter_src_cpu(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    return scatter_base_cpu(self, dim, index, src, ScatterMode::Assign);
}

Tensor scatter_value_cpu(const Tensor& self, int64_t dim, const Tensor& index, const Scalar& value) {
    Tensor full = Tensor::full({}, value, self.dtype(), self.device());
    return scatter_base_cpu(self, dim, index, full, ScatterMode::Assign);
}

// The in-place variant writes directly into self instead of using a clone.
// It remains a sibling of the out-of-place path so their dispatch behavior is
// independent.
static Tensor& scatter_base_inplace_cpu(Tensor& self, int64_t dim, const Tensor& index,
                                        const Tensor& src, ScatterMode mode) {
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    if (index.dim() != nd) {
        TP_THROW(IndexError, "Index must have same number of dimensions as output tensor");
    }
    std::vector<int64_t> idx_shape(static_cast<std::vector<int64_t>>(index.shape()));
    Tensor src_b;
    if (src.numel() == 1) {
        src_b = src.expand(idx_shape).contiguous();
    } else if (src.sizes() == index.sizes() && src.is_contiguous()) {
        src_b = src;
    } else {
        std::vector<int64_t> bshape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(src.shape()), idx_shape);
        if (bshape != idx_shape) {
            TP_THROW(RuntimeError, "scatter_: src shape must broadcast to the index shape");
        }
        src_b = src.expand(idx_shape).contiguous();
    }
    if (src_b.dtype() != self.dtype()) {
        src_b = src_b.to(self.dtype());
    }
    if (!self.is_contiguous()) {
        // The raw-pointer loop below needs a contiguous destination; scatter
        // produces for a strided self).
        Tensor out = scatter_base_cpu(self, dim, index, src, mode);
        self.copy_(out);
        return self;
    }
    Tensor& result = self;
    int64_t idx_outer = 1;
    for (int64_t i = 0; i < dim; ++i) idx_outer *= index.size(i);
    int64_t idx_inner = 1;
    for (int64_t i = dim + 1; i < nd; ++i) idx_inner *= index.size(i);
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < nd; ++i) inner *= self.size(i);
    int64_t idx_dim_size = index.size(dim);
    int64_t self_dim_size = self.size(dim);

    if (idx_inner > 1 && is_broadcast_inner_index(index, dim)) {
        Tensor idx_owner;
        const int64_t* ip =
            prepare_broadcast_inner_index_cpu(index, dim, idx_owner);
#define TP_SCATTER_INPLACE_BI_CASE(ctype, name) \
    case DType::name: \
        if (mode == ScatterMode::Assign) { \
            scatter_broadcast_inner<ctype, ScatterMode::Assign>( \
                result.data_ptr<ctype>(), ip, src_b.data_ptr<ctype>(), \
                idx_outer, idx_dim_size, idx_inner, self_dim_size, inner, \
                "scatter_"); \
        } else { \
            scatter_broadcast_inner<ctype, ScatterMode::Add>( \
                result.data_ptr<ctype>(), ip, src_b.data_ptr<ctype>(), \
                idx_outer, idx_dim_size, idx_inner, self_dim_size, inner, \
                "scatter_"); \
        } \
        break;
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_SCATTER_INPLACE_BI_CASE)
            default: TP_THROW(TypeError, "scatter_: unsupported dtype");
        }
#undef TP_SCATTER_INPLACE_BI_CASE
        return result;
    }

    Tensor idx_c = prepare_index_cpu(index);

#define TP_SCATTER_INPLACE_CASE(ctype, name) \
    case DType::name: \
        if (mode == ScatterMode::Assign) { \
            scatter_lines<ctype, ScatterMode::Assign>( \
                result.data_ptr<ctype>(), idx_c.data_ptr<int64_t>(), \
                src_b.data_ptr<ctype>(), idx_outer, idx_dim_size, \
                idx_inner, self_dim_size, inner, "scatter_"); \
        } else { \
            scatter_lines<ctype, ScatterMode::Add>( \
                result.data_ptr<ctype>(), idx_c.data_ptr<int64_t>(), \
                src_b.data_ptr<ctype>(), idx_outer, idx_dim_size, \
                idx_inner, self_dim_size, inner, "scatter_"); \
        } \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_SCATTER_INPLACE_CASE)
        default: TP_THROW(TypeError, "scatter_: unsupported dtype");
    }
#undef TP_SCATTER_INPLACE_CASE
    return result;
}

Tensor& scatter_inplace_src_cpu(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    return scatter_base_inplace_cpu(self, dim, index, src, ScatterMode::Assign);
}

Tensor& scatter_inplace_value_cpu(Tensor& self, int64_t dim, const Tensor& index, const Scalar& value) {
    Tensor full = Tensor::full({}, value, self.dtype(), self.device());
    return scatter_base_inplace_cpu(self, dim, index, full, ScatterMode::Assign);
}

Tensor& scatter_add_inplace_cpu(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    return scatter_base_inplace_cpu(self, dim, index, src, ScatterMode::Add);
}

// ---------------------------------------------------------------------------
// index_select
//
// index_select_cpu_: memcpy per selected slice along dim.
// ---------------------------------------------------------------------------

// The flat selection: the copies of one index slot do not depend on the
// others, so the index carries the parallelism when the outer slots are too
// few to fill the pool.  The values are checked where they are read, so a
// selection of many rows does not walk the index a second time.
template <typename T>
static void index_select_flat(T* d, const T* s, const int64_t* ip, int64_t n_idx,
                              int64_t outer, int64_t row, bool wrap_negative,
                              const char* op) {
    if (outer == 1) {
        // One outer slot: the copies of the index slot follow one after
        // another, and the values are checked as they are read.
        parallel_for(0, n_idx, GRAIN_SIZE, [&](int64_t kb, int64_t ke) {
            for (int64_t k = kb; k < ke; ++k) {
                int64_t v = ip[k];
                if (v < 0 && wrap_negative) v += row;
                if (v < 0 || v >= row) {
                    TP_THROW(IndexError, op, ": index out of range");
                }
                d[k] = s[v];
            }
        });
        return;
    }
    parallel_for(0, n_idx, GRAIN_SIZE, [&](int64_t kb, int64_t ke) {
        for (int64_t k = kb; k < ke; ++k) {
            int64_t v = ip[k];
            if (v < 0 && wrap_negative) v += row;
            if (v < 0 || v >= row) {
                TP_THROW(IndexError, op, ": index out of range");
            }
            for (int64_t o = 0; o < outer; ++o) {
                d[o * n_idx + k] = s[o * row + v];
            }
        }
    });
}

#if defined(__aarch64__)
static inline void copy_bytes_nt_aarch64_nofence_idx(char* __restrict dst,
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
    for (; i < pf_limit && i + 128u <= nbytes; i += 128u) {
        __builtin_prefetch(s + i + 512, 0, 3);
        __builtin_prefetch(s + i + 576, 0, 3);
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
    for (; i + 128u <= nbytes; i += 128u) {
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
#endif

// The selection of rows along a dimension.  A caller that counts negative
// indices from the end (take) says so, and the index is then read where it
// lies: the walk below needs the values, not a copy of them.
static Tensor index_select_rows(const Tensor& self, int64_t dim,
                                const Tensor& index, bool wrap_negative,
                                const char* op) {
    if (isQuantizedType(self.dtype())) { quantized::q_scale(self); return quantized::with_quantizer(index_select_rows(quantized::storage_view(self), dim, index, wrap_negative, op), self); }

    const IntArrayRef self_sizes = self.sizes();
    const int64_t nd = static_cast<int64_t>(self_sizes.size());
    dim = wrap_dim(dim, nd);
    // A 0-dim index is treated as a single-element vector, matching the
    // behaviour of the reference implementation.
    Tensor index_owned;
    const Tensor& index_t = (index.dim() == 0) ? (index_owned = index.reshape({1})) : index;
    if (index_t.dim() != 1) {
        TP_THROW(IndexError, "index_select(): index should be a vector");
    }
    const int64_t row = self_sizes[static_cast<size_t>(dim)];
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= self_sizes[static_cast<size_t>(i)];
    for (int64_t i = dim + 1; i < nd; ++i) inner *= self_sizes[static_cast<size_t>(i)];
    // Every walk below reads the index where it lies and checks the values as
    // it gathers them, so the index is not walked a second time.
    Tensor idx = prepare_index_cpu(index_t);
    const int64_t n_idx = idx.numel();
    const int64_t* ip = idx.data_ptr<int64_t>();
    std::vector<int64_t> out_shape(self_sizes.begin(), self_sizes.end());
    out_shape[static_cast<size_t>(dim)] = n_idx;
    Tensor result = [&]() {
        if (self.device().is_cpu() && subByteElementPerByte(self.dtype()) == 1) {
            const size_t nbytes = static_cast<size_t>(outer) * static_cast<size_t>(n_idx) *
                static_cast<size_t>(inner) * elementSize(self.dtype());
            Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
            return Tensor(make_intrusive<TensorImpl>(
                std::move(storage), std::move(out_shape), self.dtype()));
        }
        return Tensor::empty(out_shape, self.dtype(), self.device());
    }();
    if (n_idx == 0 || outer == 0 || inner == 0) return result;
    Tensor self_owned;
    const Tensor& self_c = self.is_contiguous() ? self : (self_owned = self.contiguous());

    // Fast path for dim == 0 row selection (outer == 1, inner > 1):
    // dtype-independent byte-row copies with lookahead software prefetching to
    // hide random L3/DRAM miss latency across large source tables.
    if (outer == 1 && inner > 1 && subByteElementPerByte(self.dtype()) == 1) {
        const size_t row_bytes = static_cast<size_t>(inner) * self_c.itemsize();
        const size_t total_bytes = static_cast<size_t>(n_idx) * row_bytes;
        const char* s_bytes = static_cast<const char*>(self_c.data_ptr());
        char* d_bytes = static_cast<char*>(result.data_ptr());
        const uint64_t u_row = static_cast<uint64_t>(row);
#if defined(__aarch64__)
        const bool use_nt = (total_bytes >= (size_t{2} << 20)) && (row_bytes >= 256u);
#else
        (void)total_bytes;
#endif
        auto copy_rows = [&](int64_t b, int64_t e) {
            constexpr int64_t kPrefetchAhead = 2;
#if defined(__aarch64__)
            if (use_nt) {
                auto pf_row_512 = [&](int64_t idx_pos) {
                    int64_t nv = ip[idx_pos];
                    if (nv < 0 && wrap_negative) nv += row;
                    if (static_cast<uint64_t>(nv) < u_row) {
                        const char* ps = s_bytes + static_cast<size_t>(nv) * row_bytes;
                        prefetch_read(ps);
                        prefetch_read(ps + 64);
                        prefetch_read(ps + 128);
                        prefetch_read(ps + 192);
                        if (row_bytes > 256) prefetch_read(ps + 256);
                        if (row_bytes > 320) prefetch_read(ps + 320);
                        if (row_bytes > 384) prefetch_read(ps + 384);
                        if (row_bytes > 448) prefetch_read(ps + 448);
                    }
                };
                for (int64_t p_k = b; p_k < std::min(e, b + kPrefetchAhead); ++p_k) {
                    pf_row_512(p_k);
                }
                for (int64_t k = b; k < e; ++k) {
                    if (k + kPrefetchAhead < e) {
                        pf_row_512(k + kPrefetchAhead);
                    }
                    int64_t v = ip[k];
                    if (static_cast<uint64_t>(v) >= u_row) {
                        if (v < 0 && wrap_negative) v += row;
                        if (static_cast<uint64_t>(v) >= u_row) {
                            TP_THROW(IndexError, op, ": index out of range");
                        }
                    }
                    copy_bytes_nt_aarch64_nofence_idx(
                        d_bytes + static_cast<size_t>(k) * row_bytes,
                        s_bytes + static_cast<size_t>(v) * row_bytes,
                        row_bytes);
                }
                asm volatile("dmb ishst" ::: "memory");
                return;
            }
#endif
            for (int64_t k = b; k < e; ++k) {
                if (k + kPrefetchAhead < e) {
                    int64_t nv = ip[k + kPrefetchAhead];
                    if (nv < 0 && wrap_negative) nv += row;
                    if (static_cast<uint64_t>(nv) < u_row) {
                        const char* ps = s_bytes + static_cast<size_t>(nv) * row_bytes;
                        prefetch_read(ps);
                        if (row_bytes > 64) prefetch_read(ps + 64);
                        if (row_bytes > 128) prefetch_read(ps + 128);
                        if (row_bytes > 192) prefetch_read(ps + 192);
                        if (row_bytes > 256) prefetch_read(ps + 256);
                        if (row_bytes > 320) prefetch_read(ps + 320);
                        if (row_bytes > 384) prefetch_read(ps + 384);
                        if (row_bytes > 448) prefetch_read(ps + 448);
                    }
                }
                int64_t v = ip[k];
                if (static_cast<uint64_t>(v) >= u_row) {
                    if (v < 0 && wrap_negative) v += row;
                    if (static_cast<uint64_t>(v) >= u_row) {
                        TP_THROW(IndexError, op, ": index out of range");
                    }
                }
                std::memcpy(d_bytes + static_cast<size_t>(k) * row_bytes,
                            s_bytes + static_cast<size_t>(v) * row_bytes,
                            row_bytes);
            }
        };
        if (n_idx * inner <= GRAIN_SIZE || get_num_threads() <= 1 || in_parallel_region()) {
            copy_rows(0, n_idx);
        } else {
            const int64_t slice_grain = std::max<int64_t>(1, GRAIN_SIZE / inner);
            parallel_for(0, n_idx, slice_grain, copy_rows);
        }
        return result;
    }

    // When the selection walks the last dimension, the copies either spread
    // over the outer slots or over the index: too few outer slots to fill the
    // pool means the index carries the parallelism.
#define TP_ISEL_CASE(ctype, name) \
    case DType::name: { \
        const ctype* s = self_c.data_ptr<ctype>(); \
        ctype* d = result.data_ptr<ctype>(); \
        if (inner == 1 && outer >= get_num_threads()) { \
            const int64_t batch_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(n_idx, 1)); \
            parallel_for(0, outer, batch_grain, [&](int64_t ob, int64_t oe) { \
                for (int64_t o = ob; o < oe; ++o) { \
                    const ctype* src_row = s + o * row; \
                    ctype* dst_row = d + o * n_idx; \
                    for (int64_t k = 0; k < n_idx; ++k) { \
                        dst_row[k] = src_row[ip[k]]; \
                    } \
                } \
            }); \
        } else if (inner == 1) { \
            index_select_flat<ctype>(d, s, ip, n_idx, outer, row, wrap_negative, op); \
        } else { \
            const int64_t slice_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(inner, 1)); \
            parallel_for(0, outer * n_idx, slice_grain, [&](int64_t b, int64_t e) { \
                /* The outer slot and the index slot are kept in step, so \
                   the walk does not divide for every slice. */ \
                int64_t o = b / n_idx; \
                int64_t k = b - o * n_idx; \
                for (int64_t t = b; t < e; ++t) { \
                    int64_t v = ip[k]; \
                    if (v < 0 && wrap_negative) v += row; \
                    if (v < 0 || v >= row) { \
                        TP_THROW(IndexError, op, ": index out of range"); \
                    } \
                    std::memcpy(d + static_cast<int64_t>(t) * inner, s + (o * row + v) * inner, inner * sizeof(ctype)); \
                    if (++k == n_idx) { k = 0; ++o; } \
                } \
            }); \
        } \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_ISEL_CASE)
        TENSORPLAY_FORALL_COMPLEX_TYPES(TP_ISEL_CASE)
        default: TP_THROW(TypeError, "index_select: unsupported dtype");
    }
#undef TP_ISEL_CASE
    return result;
}

Tensor index_select_cpu(const Tensor& self, int64_t dim, const Tensor& index) {
    return index_select_rows(self, dim, index, /*wrap_negative=*/false,
                             "index_select");
}

// ---------------------------------------------------------------------------
// index_add
//
// Adds each source slice into the destination along the selected dimension.
// The destination may be the tensor the values come from, so a repeated index
// adds its rows one after another instead of racing another task for the
// same destination.
// ---------------------------------------------------------------------------

// Whether the index names a destination more than once.  A bitmap per thread
// marks the slots it saw, and a slot marked by two of them is named twice.
// A wide range of slots would make the marks large, so it is not looked at.
static bool index_names_a_slot_twice(const int64_t* ip, int64_t n_idx,
                                     int64_t slots) {
    const int64_t kMaxSlots = 1 << 18;
    if (slots > kMaxSlots) return true;
    const int threads = get_num_threads();
    const int64_t words = (slots + 63) / 64;
    std::vector<std::vector<uint64_t>> marks(static_cast<size_t>(threads));
    std::vector<char> repeated(static_cast<size_t>(threads), 0);
    parallel_for(0, n_idx, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        const size_t t = static_cast<size_t>(get_thread_num());
        std::vector<uint64_t>& mine = marks[t];
        if (mine.empty()) mine.assign(static_cast<size_t>(words), 0);
        for (int64_t i = begin; i < end; ++i) {
            const uint64_t slot = static_cast<uint64_t>(ip[i]);
            uint64_t& word = mine[static_cast<size_t>(slot >> 6)];
            const uint64_t bit = uint64_t(1) << (slot & 63);
            // A slot this thread saw before is named twice.
            if (word & bit) repeated[t] = 1;
            word |= bit;
        }
    });
    for (int t = 0; t < threads; ++t) {
        if (repeated[static_cast<size_t>(t)]) return true;
    }
    for (int64_t w = 0; w < words; ++w) {
        uint64_t seen = 0;
        for (int t = 0; t < threads; ++t) {
            if (marks[static_cast<size_t>(t)].empty()) continue;
            const uint64_t bits =
                marks[static_cast<size_t>(t)][static_cast<size_t>(w)];
            if (seen & bits) return true;
            seen |= bits;
        }
    }
    return false;
}

// The entries of an index, grouped by the task that owns the destination each
// entry names.  The destinations are split into as many ranges as there are
// tasks, and every entry goes to the task that owns its destination: the adds
// of one destination then stay in the order of the index, and the source of an
// entry is read once.
struct OwnedEntries {
    std::vector<int64_t> entries;
    std::vector<int64_t> offsets;
};

static OwnedEntries index_entries_by_owner(const int64_t* ip, int64_t n_idx,
                                           int64_t row, int64_t tasks) {
    OwnedEntries owned;
    std::vector<int64_t> edges(static_cast<size_t>(tasks) + 1, 0);
    for (int64_t t = 0; t <= tasks; ++t) {
        edges[static_cast<size_t>(t)] = row * t / tasks;
    }
    // The task that owns a destination: the ranges are even, so the task
    // follows from the destination, and the edges settle the few slots that
    // land on a border.
    const double per_range = static_cast<double>(tasks) / static_cast<double>(row);
    auto owner_of = [&](int64_t slot) {
        int64_t t = static_cast<int64_t>(static_cast<double>(slot) * per_range);
        if (t > 0 && slot < edges[static_cast<size_t>(t)]) --t;
        if (t + 1 < tasks && slot >= edges[static_cast<size_t>(t) + 1]) ++t;
        return t;
    };
    // How many entries each task takes, counted per thread.
    const int threads = get_num_threads();
    std::vector<std::vector<int64_t>> per_thread(static_cast<size_t>(threads));
    parallel_for(0, n_idx, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        const size_t t = static_cast<size_t>(get_thread_num());
        std::vector<int64_t>& mine = per_thread[t];
        if (mine.empty()) mine.assign(static_cast<size_t>(tasks), 0);
        for (int64_t i = begin; i < end; ++i) {
            mine[static_cast<size_t>(owner_of(ip[i]))] += 1;
        }
    });
    owned.offsets.assign(static_cast<size_t>(tasks) + 1, 0);
    for (int64_t t = 0; t < tasks; ++t) {
        int64_t total = 0;
        for (int th = 0; th < threads; ++th) {
            // A thread that took no entries counted nothing.
            if (per_thread[static_cast<size_t>(th)].empty()) continue;
            total += per_thread[static_cast<size_t>(th)][static_cast<size_t>(t)];
        }
        owned.offsets[static_cast<size_t>(t) + 1] =
            owned.offsets[static_cast<size_t>(t)] + total;
    }
    // The hand-over walks the index once, so the entries of a task keep the
    // order they came in.
    owned.entries.assign(static_cast<size_t>(n_idx), 0);
    std::vector<int64_t> cursor(owned.offsets.begin(), owned.offsets.end() - 1);
    for (int64_t i = 0; i < n_idx; ++i) {
        const int64_t t = owner_of(ip[i]);
        owned.entries[static_cast<size_t>(
            cursor[static_cast<size_t>(t)]++)] = i;
    }
    return owned;
}

static void index_add_into(Tensor& dest, const Tensor& self, int64_t dim,
                            const Tensor& index, const Tensor& source) {
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    Tensor idx = normalize_index_cpu(index, self.size(dim), "index_add");
    int64_t n_idx = idx.numel();
    if (n_idx == 0) return;
    const int64_t* ip = idx.data_ptr<int64_t>();
    int64_t row = self.size(dim);
    int64_t outer = 1, inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(self.shape()), dim, outer, inner);
    Tensor source_c = source.contiguous();
    bool source_is_scalar = source_c.dim() == 0;
    if (!source_is_scalar && source_c.dim() != nd) {
        TP_THROW(RuntimeError, "index_add: source must have same number of dims as input");
    }
    if (!source_is_scalar && source_c.size(dim) != n_idx) {
        TP_THROW(RuntimeError, "index_add: source size along dim must equal index length");
    }
    const int64_t total_work = outer * n_idx * inner;
    // Small workloads finish faster in a single tight serial sweep without
    // bitmap/histogram heap allocations or thread-pool synchronization.
    if (total_work < 65536) {
#define TP_IADD_SERIAL_CASE(ctype, name) \
    case DType::name: { \
        ctype* d = dest.data_ptr<ctype>(); \
        const ctype* sp = source_c.data_ptr<ctype>(); \
        for (int64_t o = 0; o < outer; ++o) { \
            ctype* d_o = d + o * row * inner; \
            const ctype* s_o = sp + o * n_idx * inner; \
            for (int64_t k = 0; k < n_idx; ++k) { \
                ctype* TP_RESTRICT dv = d_o + ip[k] * inner; \
                if (source_is_scalar) { \
                    const ctype sv0 = sp[0]; \
                    for (int64_t c = 0; c < inner; ++c) dv[c] += sv0; \
                } else { \
                    const ctype* TP_RESTRICT sv = s_o + k * inner; \
                    for (int64_t c = 0; c < inner; ++c) dv[c] += sv[c]; \
                } \
            } \
        } \
        break; \
    }
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_IADD_SERIAL_CASE)
            default: TP_THROW(TypeError, "index_add: unsupported dtype");
        }
#undef TP_IADD_SERIAL_CASE
        return;
    }
    // Wide inner slices with outer==1 split cleanly across cache-line-aligned
    // inner chunks: every thread walks the index in order with zero false
    // sharing and no histogram/permutation buffer.
    if (outer == 1 && inner >= 32 && !source_is_scalar) {
#define TP_IADD_WIDE_CASE(ctype, name) \
    case DType::name: { \
        ctype* d = dest.data_ptr<ctype>(); \
        const ctype* sp = source_c.data_ptr<ctype>(); \
        const int64_t lanes = std::max<int64_t>(1, 64 / static_cast<int64_t>(sizeof(ctype))); \
        const int64_t max_chunks = std::max<int64_t>(1, inner / lanes); \
        const int64_t nthreads = std::max<int64_t>(1, static_cast<int64_t>(get_num_threads())); \
        const int64_t nchunk = std::min<int64_t>(max_chunks, nthreads); \
        const int64_t raw_run = (inner + nchunk - 1) / nchunk; \
        const int64_t run = (nchunk > 1) ? (((raw_run + lanes - 1) / lanes) * lanes) : inner; \
        const int64_t actual_chunks = (inner + run - 1) / run; \
        parallel_for(0, actual_chunks, 1, [&](int64_t tb, int64_t te) { \
            for (int64_t task = tb; task < te; ++task) { \
                const int64_t t0 = task * run; \
                const int64_t len = std::min(t0 + run, inner) - t0; \
                for (int64_t k = 0; k < n_idx; ++k) { \
                    ctype* TP_RESTRICT dv = d + ip[k] * inner + t0; \
                    const ctype* TP_RESTRICT sv = sp + k * inner + t0; \
                    for (int64_t c = 0; c < len; ++c) dv[c] += sv[c]; \
                } \
            } \
        }); \
        break; \
    }
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_IADD_WIDE_CASE)
            default: TP_THROW(TypeError, "index_add: unsupported dtype");
        }
#undef TP_IADD_WIDE_CASE
        return;
    }
    // An index that names every destination once lets the adds spread over
    // the pool: the adds of one entry do not touch the destination of
    // another, so each source row is read once and the answer is the same
    // as the ordered walk.  By pigeonhole, n_idx > row guarantees repeats.
    const bool repeats = (n_idx > row) || index_names_a_slot_twice(ip, n_idx, outer * row);
    // With a repeated index the adds of one destination have to stay in the
    // order of the index, so the entries are handed to the task that owns the
    // destination they name.
    const int64_t tasks = get_num_threads();
    const OwnedEntries owned =
        repeats ? index_entries_by_owner(ip, n_idx, row, tasks) : OwnedEntries();
    // One entry adds a whole slice, so the grain counts the entries a chunk
    // covers rather than the elements it touches.
    const int64_t entry_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(inner, 1));
#define TP_IADD_CASE(ctype, name) \
    case DType::name: { \
        ctype* d = dest.data_ptr<ctype>(); \
        const ctype* sp = source_c.data_ptr<ctype>(); \
        if (!repeats) { \
            parallel_for(0, n_idx, entry_grain, [&](int64_t b, int64_t e) { \
                for (int64_t k = b; k < e; ++k) { \
                    for (int64_t o = 0; o < outer; ++o) { \
                        ctype* dv = d + (o * row + ip[k]) * inner; \
                        if (source_is_scalar) { \
                            for (int64_t c = 0; c < inner; ++c) dv[c] += sp[0]; \
                        } else { \
                            const ctype* sv = sp + (o * n_idx + k) * inner; \
                            for (int64_t c = 0; c < inner; ++c) dv[c] += sv[c]; \
                        } \
                    } \
                } \
            }); \
        } else { \
            parallel_for(0, tasks, 1, [&](int64_t tb, int64_t te) { \
                for (int64_t t = tb; t < te; ++t) { \
                    for (int64_t i = owned.offsets[static_cast<size_t>(t)]; \
                         i < owned.offsets[static_cast<size_t>(t) + 1]; ++i) { \
                        const int64_t k = owned.entries[static_cast<size_t>(i)]; \
                        for (int64_t o = 0; o < outer; ++o) { \
                            ctype* dv = d + (o * row + ip[k]) * inner; \
                            if (source_is_scalar) { \
                                for (int64_t c = 0; c < inner; ++c) dv[c] += sp[0]; \
                            } else { \
                                const ctype* sv = sp + (o * n_idx + k) * inner; \
                                for (int64_t c = 0; c < inner; ++c) dv[c] += sv[c]; \
                            } \
                        } \
                    } \
                } \
            }); \
        } \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_IADD_CASE)
        default: TP_THROW(TypeError, "index_add: unsupported dtype");
    }
#undef TP_IADD_CASE
}

Tensor index_add_cpu(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& source) {
    Tensor result = detail::contiguous_clone(self);
    index_add_into(result, self, dim, index, source);
    return result;
}

// The in-place form adds into the caller's buffer; a strided destination is
// addressed through a packed copy, so it keeps the out-of-place path.
Tensor& index_add__cpu(Tensor& self, int64_t dim, const Tensor& index, const Tensor& source) {
    NoGradGuard __tp_nograd;
    if (self.is_contiguous()) {
        index_add_into(self, self, dim, index, source);
        return self;
    }
    self.copy_(self.index_add(dim, index, source));
    return self;
}

// ---------------------------------------------------------------------------
// index_copy / index_fill
//
// Each selected slice is written into the destination.  The destination may be
// the tensor the values come from, so the write lands in the caller's buffer.
// ---------------------------------------------------------------------------

static void index_copy_into(Tensor& dest, const Tensor& self, int64_t dim,
                             const Tensor& index, const Tensor& source) {
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    index_copy_detail::check_index_copy_geometry(self, dim, index, source,
                                                 "index_copy");
    Tensor idx = normalize_index_cpu(index, self.size(dim), "index_copy");
    int64_t n_idx = idx.numel();
    if (n_idx == 0) return;
    const int64_t* ip = idx.data_ptr<int64_t>();
    int64_t row = self.size(dim);
    int64_t outer = 1, inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(self.shape()), dim, outer, inner);
    Tensor source_c =
        index_copy_detail::expand_scalar_source(source, self, dim, n_idx)
            .contiguous();
// The copies of one index slot do not depend on the others, so they spread
// over the pool; a repeated index then keeps whichever write lands last, as
// the device paths do.
#define TP_ICOPY_CASE(ctype, name) \
    case DType::name: { \
        ctype* d = dest.data_ptr<ctype>(); \
        const ctype* sp = source_c.data_ptr<ctype>(); \
        const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(outer * inner, 1)); \
        if (inner == 1) { \
            /* One slot holds a single element, so the slice copy is a bare \
               store; calling memcpy per element would dominate the cost. */ \
            parallel_for(0, n_idx, grain, [&](int64_t b, int64_t e) { \
                for (int64_t k = b; k < e; ++k) { \
                    const int64_t iv = ip[k]; \
                    for (int64_t o = 0; o < outer; ++o) { \
                        d[o * row + iv] = sp[o * n_idx + k]; \
                    } \
                } \
            }); \
            break; \
        } \
        parallel_for(0, n_idx, grain, [&](int64_t b, int64_t e) { \
            for (int64_t k = b; k < e; ++k) { \
                const int64_t iv = ip[k]; \
                for (int64_t o = 0; o < outer; ++o) { \
                    std::memcpy(d + (o * row + iv) * inner, sp + (o * n_idx + k) * inner, inner * sizeof(ctype)); \
                } \
            } \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_ICOPY_CASE)
        default: TP_THROW(TypeError, "index_copy: unsupported dtype");
    }
#undef TP_ICOPY_CASE
}

Tensor index_copy_cpu(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& source) {
    Tensor result = detail::contiguous_clone(self);
    index_copy_into(result, self, dim, index, source);
    return result;
}

// The in-place form writes into the caller's buffer; a strided destination is
// addressed through a packed copy, so it keeps the out-of-place path.
Tensor& index_copy__cpu(Tensor& self, int64_t dim, const Tensor& index, const Tensor& source) {
    NoGradGuard __tp_nograd;
    if (self.is_contiguous()) {
        index_copy_into(self, self, dim, index, source);
        return self;
    }
    self.copy_(self.index_copy(dim, index, source));
    return self;
}

Tensor index_fill_scalar_cpu(const Tensor& self, int64_t dim, const Tensor& index, const Scalar& value);

Tensor index_fill_tensor_cpu(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& value) {
    if (value.dim() != 0) {
        TP_THROW(RuntimeError,
                 "index_fill only supports a 0-dimensional value tensor, but got tensor with ",
                 value.dim(), " dimension(s).");
    }
    Scalar v = value.item();
    return index_fill_scalar_cpu(self, dim, index, v);
}

// Writes the value into every selected slice of the destination.  The
// destination may be the tensor the values come from, so the write lands in
// the caller's buffer.
static void index_fill_into(Tensor& dest, const Tensor& self, int64_t dim,
                             const Tensor& index, const Scalar& value) {
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    Tensor idx = normalize_index_cpu(index, self.size(dim), "index_fill",
                                     /*wrap_negative=*/true);
    int64_t n_idx = idx.numel();
    if (n_idx == 0) return;
    const int64_t* ip = idx.data_ptr<int64_t>();
    int64_t row = self.size(dim);
    int64_t outer = 1, inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(self.shape()), dim, outer, inner);
// The fills of one index slot do not depend on the others, so they spread
// over the pool.  Every write carries the same value, so a repeated index
// holds the same answer however the writes land.
#define TP_IFILL_CASE(ctype, name) \
    case DType::name: { \
        ctype* d = dest.data_ptr<ctype>(); \
        ctype v = value.to<ctype>(); \
        const int64_t grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(outer * inner, 1)); \
        parallel_for(0, n_idx, grain, [&](int64_t b, int64_t e) { \
            for (int64_t k = b; k < e; ++k) { \
                const int64_t iv = ip[k]; \
                for (int64_t o = 0; o < outer; ++o) { \
                    ctype* dp = d + (o * row + iv) * inner; \
                    for (int64_t c = 0; c < inner; ++c) dp[c] = v; \
                } \
            } \
        }); \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_IFILL_CASE)
        default: TP_THROW(TypeError, "index_fill: unsupported dtype");
    }
#undef TP_IFILL_CASE
}

Tensor index_fill_scalar_cpu(const Tensor& self, int64_t dim, const Tensor& index, const Scalar& value) {
    Tensor result = detail::contiguous_clone(self);
    index_fill_into(result, self, dim, index, value);
    return result;
}

// The in-place forms write into the caller's buffer; a strided destination is
// addressed through a packed copy, so it keeps the out-of-place path.
Tensor& index_fill_scalar__cpu(Tensor& self, int64_t dim, const Tensor& index, const Scalar& value) {
    NoGradGuard __tp_nograd;
    if (self.is_contiguous()) {
        index_fill_into(self, self, dim, index, value);
        return self;
    }
    self.copy_(index_fill_scalar_cpu(self, dim, index, value));
    return self;
}

Tensor& index_fill_tensor__cpu(Tensor& self, int64_t dim, const Tensor& index, const Tensor& value) {
    if (value.dim() != 0) {
        TP_THROW(RuntimeError,
                 "index_fill_ only supports a 0-dimensional value tensor, but got tensor with ",
                 value.dim(), " dimension(s).");
    }
    return index_fill_scalar__cpu(self, dim, index, value.item());
}

// ---------------------------------------------------------------------------
// nonzero
//
// first count matching elements, then fill an (n, dim) Long tensor with
// coordinates in row-major order.
// ---------------------------------------------------------------------------

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,popcnt"), noinline))
static int64_t nonzero_count_f32_avx512(const float* p, int64_t n) {
    const __m512 zero = _mm512_setzero_ps();
    int64_t cnt = 0, i = 0;
    for (; i + 64 <= n; i += 64) {
        cnt += __builtin_popcount(static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), zero, _CMP_NEQ_UQ)));
        cnt += __builtin_popcount(static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 16), zero, _CMP_NEQ_UQ)));
        cnt += __builtin_popcount(static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 32), zero, _CMP_NEQ_UQ)));
        cnt += __builtin_popcount(static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i + 48), zero, _CMP_NEQ_UQ)));
    }
    for (; i + 16 <= n; i += 16) {
        cnt += __builtin_popcount(static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(p + i), zero, _CMP_NEQ_UQ)));
    }
    for (; i < n; ++i) cnt += (p[i] != 0.0f) ? 1 : 0;
    return cnt;
}

__attribute__((target("avx2"), noinline))
static int64_t nonzero_count_f32_avx2(const float* p, int64_t n) {
    const __m256 zero = _mm256_setzero_ps();
    int64_t total = 0, i = 0;
    constexpr int64_t kChunk = 1 << 24;
    while (i + 32 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        for (; i + 32 <= chunk_end; i += 32) {
            a0 = _mm256_sub_epi32(a0, _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(p + i), zero, _CMP_NEQ_UQ)));
            a1 = _mm256_sub_epi32(a1, _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 8), zero, _CMP_NEQ_UQ)));
            a2 = _mm256_sub_epi32(a2, _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 16), zero, _CMP_NEQ_UQ)));
            a3 = _mm256_sub_epi32(a3, _mm256_castps_si256(_mm256_cmp_ps(_mm256_loadu_ps(p + i + 24), zero, _CMP_NEQ_UQ)));
        }
        const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        alignas(32) uint32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
        for (int k = 0; k < 8; ++k) total += static_cast<int64_t>(lanes[k]);
    }
    for (; i < n; ++i) total += (p[i] != 0.0f) ? 1 : 0;
    return total;
}

__attribute__((target("avx2"), noinline))
static void fill_2d_all_coords_avx2(int64_t* out, int64_t r0, int64_t r1, int64_t cols) {
    const __m256i step = _mm256_set_epi64x(4, 0, 4, 0);
    for (int64_t r = r0; r < r1; ++r) {
        int64_t* dst = out + (r * cols) * 2;
        __m256i p0 = _mm256_set_epi64x(1, r, 0, r);
        __m256i p1 = _mm256_set_epi64x(3, r, 2, r);
        int64_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c * 2), p0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (c + 2) * 2), p1);
            p0 = _mm256_add_epi64(p0, step);
            p1 = _mm256_add_epi64(p1, step);
        }
        for (; c < cols; ++c) {
            dst[c * 2] = r;
            dst[c * 2 + 1] = c;
        }
    }
}
#elif defined(__aarch64__)
static inline int64_t nonzero_count_f32_neon(const float* p, int64_t n) {
    uint64_t zeros = 0;
    int64_t i = 0;
    constexpr int64_t kChunk = 1 << 24;
    while (i + 16 <= n) {
        const int64_t chunk_end = std::min(n, i + kChunk);
        uint32x4_t z0 = vdupq_n_u32(0), z1 = z0, z2 = z0, z3 = z0;
        for (; i + 16 <= chunk_end; i += 16) {
            z0 = vsubq_u32(z0, vceqzq_f32(vld1q_f32(p + i)));
            z1 = vsubq_u32(z1, vceqzq_f32(vld1q_f32(p + i + 4)));
            z2 = vsubq_u32(z2, vceqzq_f32(vld1q_f32(p + i + 8)));
            z3 = vsubq_u32(z3, vceqzq_f32(vld1q_f32(p + i + 12)));
        }
        zeros += vaddlvq_u32(vaddq_u32(vaddq_u32(z0, z1), vaddq_u32(z2, z3)));
    }
    int64_t nz = i - static_cast<int64_t>(zeros);
    for (; i < n; ++i) nz += (p[i] != 0.0f) ? 1 : 0;
    return nz;
}

static inline void fill_2d_all_coords_neon(int64_t* out, int64_t r0, int64_t r1, int64_t cols) {
    const int64_t init0[2] = {0, 1};
    const int64_t init1[2] = {2, 3};
    const int64x2_t step4 = vdupq_n_s64(4);
    for (int64_t r = r0; r < r1; ++r) {
        int64_t* dst = out + (r * cols) * 2;
        const int64x2_t vr = vdupq_n_s64(r);
        int64x2_t c0 = vld1q_s64(init0);
        int64x2_t c1 = vld1q_s64(init1);
        int64_t c = 0;
        for (; c + 4 <= cols; c += 4) {
            const int64x2x2_t p0 = {{vr, c0}};
            const int64x2x2_t p1 = {{vr, c1}};
            vst2q_s64(dst + c * 2, p0);
            vst2q_s64(dst + (c + 2) * 2, p1);
            c0 = vaddq_s64(c0, step4);
            c1 = vaddq_s64(c1, step4);
        }
        for (; c < cols; ++c) {
            dst[c * 2] = r;
            dst[c * 2 + 1] = c;
        }
    }
}
#endif

template <typename scalar_t>
static inline int64_t nonzero_count_span(const scalar_t* p, int64_t n) {
    if constexpr (std::is_same_v<scalar_t, float>) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512 =
            __builtin_cpu_supports("avx512f") != 0 && __builtin_cpu_supports("popcnt") != 0;
        static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
        if (has_avx512) return nonzero_count_f32_avx512(p, n);
        if (has_avx2) return nonzero_count_f32_avx2(p, n);
#elif defined(__aarch64__)
        return nonzero_count_f32_neon(p, n);
#endif
    }
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        count += (p[i] != scalar_t(0)) ? 1 : 0;
    }
    return count;
}

template <typename scalar_t>
Tensor nonzero_cpu_impl(const Tensor& self) {
    Tensor owned;
    const Tensor& input = self.is_contiguous() ? self : (owned = self.contiguous());
    const int64_t nd = self.dim();
    const int64_t n = input.numel();
    if (n == 0) {
        return Tensor::empty({0, nd}, DType::Int64, self.device());
    }

    const int64_t thread_count = std::max<int64_t>(1, get_num_threads());
    const bool use_parallel = n > GRAIN_SIZE && thread_count > 1 &&
        !in_parallel_region();
    const int64_t chunk_size = use_parallel
        ? std::max<int64_t>(GRAIN_SIZE, (n + thread_count - 1) / thread_count)
        : n;
    const int64_t chunk_count = (n + chunk_size - 1) / chunk_size;
    int64_t chunk_offsets_stack[65];
    std::vector<int64_t> chunk_offsets_heap;
    int64_t* chunk_offsets = chunk_offsets_stack;
    if (chunk_count + 1 > 65) {
        chunk_offsets_heap.assign(static_cast<size_t>(chunk_count + 1), 0);
        chunk_offsets = chunk_offsets_heap.data();
    } else {
        chunk_offsets[0] = 0;
    }
    const scalar_t* input_data = input.data_ptr<scalar_t>();

    // Dispatch explicitly over chunk indices so pass 1 and pass 2 use identical
    // deterministic [chunk * chunk_size, min(n, (chunk + 1) * chunk_size))
    // boundaries regardless of parallel_for's internal range splitting.
    auto run_chunks = [&](auto&& fn) {
        if (use_parallel && chunk_count > 1) {
            parallel_for(0, chunk_count, 1, [&](int64_t c_begin, int64_t c_end) {
                for (int64_t c = c_begin; c < c_end; ++c) {
                    const int64_t begin = c * chunk_size;
                    const int64_t end = std::min(n, begin + chunk_size);
                    fn(c, begin, end);
                }
            });
        } else {
            for (int64_t c = 0; c < chunk_count; ++c) {
                const int64_t begin = c * chunk_size;
                const int64_t end = std::min(n, begin + chunk_size);
                fn(c, begin, end);
            }
        }
    };

    run_chunks([&](int64_t c, int64_t begin, int64_t end) {
        chunk_offsets[c + 1] = nonzero_count_span(input_data + begin, end - begin);
    });
    for (int64_t i = 1; i <= chunk_count; ++i) {
        chunk_offsets[i] += chunk_offsets[i - 1];
    }

    const int64_t count = chunk_offsets[chunk_count];
    Tensor result = Tensor::empty({count, nd}, DType::Int64, self.device());
    if (count == 0) return result;
    int64_t* result_data = result.data_ptr<int64_t>();
    // One-dimensional input: the fill is a flat index copy — the cartesian
    // coordinate maintenance of the generic walk below is pure overhead.
    if (nd == 1) {
        if (count == n) {
            run_chunks([&](int64_t /*c*/, int64_t begin, int64_t end) {
                for (int64_t i = begin; i < end; ++i) result_data[i] = i;
            });
            return result;
        }
        run_chunks([&](int64_t c, int64_t begin, int64_t end) {
            int64_t output_index = chunk_offsets[c];
            for (int64_t i = begin; i < end; ++i) {
                if (input_data[i] != scalar_t(0)) {
                    result_data[output_index++] = i;
                }
            }
        });
        return result;
    }
    // Dedicated 2D fast path: eliminates sizes/coordinates heap allocations and
    // inner dim loops; when all elements are nonzero (e.g. normal tensors),
    // writes (r, c) pairs directly without re-reading input_data.
    if (nd == 2) {
        const int64_t rows = input.size(0);
        const int64_t cols = input.size(1);
        if (count == n) {
            auto fill_rows = [&](int64_t r0, int64_t r1) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
                if (has_avx2) {
                    fill_2d_all_coords_avx2(result_data, r0, r1, cols);
                    return;
                }
#elif defined(__aarch64__)
                fill_2d_all_coords_neon(result_data, r0, r1, cols);
                return;
#endif
                for (int64_t r = r0; r < r1; ++r) {
                    int64_t* dst = result_data + (r * cols) * 2;
                    for (int64_t c = 0; c < cols; ++c) {
                        dst[c * 2] = r;
                        dst[c * 2 + 1] = c;
                    }
                }
            };
            if (use_parallel && rows > 1) {
                const int64_t rg = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(cols, 1));
                parallel_for(0, rows, rg, fill_rows);
            } else {
                fill_rows(0, rows);
            }
            return result;
        }
        run_chunks([&](int64_t c, int64_t begin, int64_t end) {
            int64_t* outp = result_data + chunk_offsets[c] * 2;
            int64_t r = begin / cols;
            int64_t col = begin - r * cols;
            for (int64_t i = begin; i < end; ++i) {
                if (input_data[i] != scalar_t(0)) {
                    outp[0] = r;
                    outp[1] = col;
                    outp += 2;
                }
                if (++col == cols) {
                    col = 0;
                    ++r;
                }
            }
        });
        return result;
    }
    const IntArrayRef sizes = input.sizes();
    run_chunks([&](int64_t c, int64_t begin, int64_t end) {
        int64_t output_index = chunk_offsets[c];
        int64_t coords_stack[16];
        std::vector<int64_t> coords_heap;
        int64_t* coordinates = coords_stack;
        if (nd > 16) {
            coords_heap.assign(static_cast<size_t>(nd), 0);
            coordinates = coords_heap.data();
        }
        int64_t remaining = begin;
        for (int64_t d = nd - 1; d >= 0; --d) {
            const int64_t sz = sizes[static_cast<size_t>(d)];
            coordinates[d] = remaining % sz;
            remaining /= sz;
        }
        for (int64_t i = begin; i < end; ++i) {
            if (input_data[i] != scalar_t(0)) {
                int64_t* row = result_data + output_index * nd;
                for (int64_t d = 0; d < nd; ++d) {
                    row[d] = coordinates[d];
                }
                ++output_index;
            }
            for (int64_t d = nd - 1; d >= 0; --d) {
                if (++coordinates[d] < sizes[static_cast<size_t>(d)]) {
                    break;
                }
                coordinates[d] = 0;
            }
        }
    });
    return result;
}

Tensor nonzero_cpu(const Tensor& self) {
#define TP_NZ_CASE(ctype, name) \
    case DType::name: return nonzero_cpu_impl<ctype>(self);
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_NZ_CASE)
        default: TP_THROW(TypeError, "nonzero: unsupported dtype");
    }
#undef TP_NZ_CASE
}

// ---------------------------------------------------------------------------
// sort / argsort
//
// Sort along dim while carrying original positions.  NaN ordering follows
// the project convention: NaN sorts after every non-NaN value in
// ascending order (and before them in descending order); ties keep their
// original relative order.  The (value, index) lexicographic comparator is a
// strict weak ordering even with NaN lanes, so plain std::sort is both
// well-defined and deterministic.
// ---------------------------------------------------------------------------

namespace {

template <typename T>
inline bool sort_is_nan(T value) {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        return std::isnan(value);
    } else if constexpr (std::is_same_v<T, Half> ||
                         std::is_same_v<T, BFloat16>) {
        return std::isnan(static_cast<float>(value));
    } else {
        return false;
    }
}

// A sort element is value + originating position.  Keeping the position as
// narrow as the slice allows halves the bytes std::sort moves per swap: a
// 32-bit-index slot is one general-purpose register, so every rotation is a
// single load/store pair instead of two.
template <typename ctype, typename index_t>
struct SortSlot {
    ctype value;
    index_t index;
};

template <typename ctype, typename index_t>
struct SortSlotLess {
    bool descending;
    explicit SortSlotLess(bool desc) : descending(desc) {}
    // returns true when slot a must come before slot b
    bool operator()(const SortSlot<ctype, index_t>& a, const SortSlot<ctype, index_t>& b) const {
        // Two ordered comparisons settle every pair of comparable values and
        // leave only equal values (or NaN) in the residual case, so the NaN
        // tests run on the rare path instead of on every comparison.
        if (descending) {
            if (b.value < a.value) return true;
            if (a.value < b.value) return false;
        } else {
            if (a.value < b.value) return true;
            if (b.value < a.value) return false;
        }
        if constexpr (std::is_floating_point_v<ctype> ||
                      std::is_same_v<ctype, Half> ||
                      std::is_same_v<ctype, BFloat16>) {
            const bool na = sort_is_nan(a.value), nb = sort_is_nan(b.value);
            if (na != nb) return descending ? na : nb;  // NaN sinks in ascending
        }
        return a.index < b.index;  // stable among equal values
    }
};

// One float plus its position, folded into a single integer that orders the
// way the slice should.  Sign-magnitude bits become an offset binary key:
// positive values keep their bits above the halfway mark, negative values are
// complemented below it.  All NaN patterns collapse onto the one key just
// above +infinity, and -0.0 takes the +0.0 key, so values the comparator calls
// equal share a key and the position in the low half decides, in ascending
// order in either direction.
inline uint64_t sort_f32_key(float value, uint32_t position, bool descending) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    // The high bit moves every positive value above every negative one, and a
    // negative value also gets its remaining bits complemented, which is what
    // turns the sign-magnitude ordering into an unsigned ordering.
    const uint32_t sign = bits >> 31;
    uint32_t key = bits ^ (0x80000000u | (0u - sign));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) key = 0xFF800001u;
    if (bits == 0x80000000u) key = 0x80000000u;
    if (descending) key = ~key;
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(position);
}

// The same fold for the reduced widths: the layout is sixteen bits, so the
// sign bit moves every positive value above every negative one and a negative
// value also gets its remaining bits complemented.  All not-a-number patterns
// collapse onto the one key just above infinity, and a negative zero takes the
// positive zero key, so values the ordering calls equal share a key.  The
// infinity word differs between the two layouts: fifteen exponent bits in one
// and eight in the other.
template <uint32_t InfBits>
inline uint64_t sort_u16_key(uint16_t bits, uint32_t position, bool descending) {
    const uint32_t sign = static_cast<uint32_t>(bits >> 15);
    uint32_t key = (static_cast<uint32_t>(bits) ^ (0x8000u | (0u - sign))) &
                   0xFFFFu;
    if ((bits & 0x7FFFu) > InfBits) key = 0x8000u | (InfBits + 1u);
    if (bits == 0x8000u) key = 0x8000u;
    if (descending) key = ~key;
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(position);
}

template <typename ctype, typename index_t>
void sort_dim_slices(const ctype* self, ctype* values, int64_t* indices,
                     int64_t outer, int64_t d_size, int64_t inner,
                     bool descending) {
    using slot_t = SortSlot<ctype, index_t>;
    const SortSlotLess<ctype, index_t> less(descending);
    const int64_t slice_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1));
    parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) {
        constexpr int64_t kMaxCachedElems = 1 << 12;
        // A contiguous run of single-precision values is the case where the
        // ordering can be settled by one integer compare per pair, so the
        // slice is built as packed keys instead of slots.
        if constexpr (std::is_same_v<ctype, float> && std::is_same_v<index_t, int32_t>) {
            if (inner == 1) {
                static thread_local std::vector<uint64_t> cached_keys;
                std::vector<uint64_t> transient_keys;
                uint64_t* kb = nullptr;
                if (d_size <= kMaxCachedElems) {
                    if (static_cast<int64_t>(cached_keys.size()) < d_size) cached_keys.resize(static_cast<size_t>(d_size));
                    kb = cached_keys.data();
                } else {
                    transient_keys.resize(static_cast<size_t>(d_size));
                    kb = transient_keys.data();
                }
                for (int64_t si = b; si < e; ++si) {
                    const float* base = self + si * d_size;
                    for (int64_t j = 0; j < d_size; ++j)
                        kb[j] = sort_f32_key(base[j], static_cast<uint32_t>(j), descending);
                    std::sort(kb, kb + d_size);
                    float* vbase = values + si * d_size;
                    int64_t* ibase = indices + si * d_size;
                    for (int64_t j = 0; j < d_size; ++j) {
                        const uint32_t pick = static_cast<uint32_t>(kb[j]);
                        vbase[j] = base[pick];
                        ibase[j] = pick;
                    }
                }
                return;
            }
        }
        // The reduced widths fold the same way: one integer compare per pair
        // orders the slice, and the value is read back from where it came.
        if constexpr ((std::is_same_v<ctype, Half> ||
                       std::is_same_v<ctype, BFloat16>) &&
                      std::is_same_v<index_t, int32_t>) {
            if (inner == 1) {
                static thread_local std::vector<uint64_t> cached_keys;
                std::vector<uint64_t> transient_keys;
                uint64_t* kb = nullptr;
                if (d_size <= kMaxCachedElems) {
                    if (static_cast<int64_t>(cached_keys.size()) < d_size)
                        cached_keys.resize(static_cast<size_t>(d_size));
                    kb = cached_keys.data();
                } else {
                    transient_keys.resize(static_cast<size_t>(d_size));
                    kb = transient_keys.data();
                }
                for (int64_t si = b; si < e; ++si) {
                    const ctype* base = self + si * d_size;
                    const uint16_t* bits = reinterpret_cast<const uint16_t*>(base);
                    for (int64_t j = 0; j < d_size; ++j) {
                        if constexpr (std::is_same_v<ctype, Half>) {
                            kb[j] = sort_u16_key<0x7C00u>(
                                bits[j], static_cast<uint32_t>(j), descending);
                        } else {
                            kb[j] = sort_u16_key<0x7F80u>(
                                bits[j], static_cast<uint32_t>(j), descending);
                        }
                    }
                    std::sort(kb, kb + d_size);
                    ctype* vbase = values + si * d_size;
                    int64_t* ibase = indices + si * d_size;
                    for (int64_t j = 0; j < d_size; ++j) {
                        const uint32_t pick = static_cast<uint32_t>(kb[j]);
                        vbase[j] = base[pick];
                        ibase[j] = pick;
                    }
                }
                return;
            }
        }
        static thread_local std::vector<slot_t> cached_buf;
        std::vector<slot_t> transient_buf;
        slot_t* buf = nullptr;
        if (d_size <= kMaxCachedElems) {
            if (static_cast<int64_t>(cached_buf.size()) < d_size) cached_buf.resize(static_cast<size_t>(d_size));
            buf = cached_buf.data();
        } else {
            transient_buf.resize(static_cast<size_t>(d_size));
            buf = transient_buf.data();
        }
        if (inner == 1) {
            for (int64_t si = b; si < e; ++si) {
                const ctype* base = self + si * d_size;
                for (int64_t j = 0; j < d_size; ++j) buf[j] = slot_t{base[j], static_cast<index_t>(j)};
                std::sort(buf, buf + d_size, less);
                ctype* vbase = values + si * d_size;
                int64_t* ibase = indices + si * d_size;
                for (int64_t j = 0; j < d_size; ++j) { vbase[j] = buf[j].value; ibase[j] = buf[j].index; }
            }
            return;
        }
        for (int64_t si = b; si < e; ++si) {
            int64_t o = si / inner, in2 = si % inner;
            const ctype* base = self + o * d_size * inner + in2;
            for (int64_t j = 0; j < d_size; ++j) buf[j] = slot_t{base[j * inner], static_cast<index_t>(j)};
            std::sort(buf, buf + d_size, less);
            ctype* vbase = values + o * d_size * inner + in2;
            int64_t* ibase = indices + o * d_size * inner + in2;
            for (int64_t j = 0; j < d_size; ++j) { vbase[j * inner] = buf[j].value; ibase[j * inner] = buf[j].index; }
        }
    });
}

}  // namespace

std::tuple<Tensor, Tensor> sort_cpu(const Tensor& self, int64_t dim, bool descending) {
    int64_t nd = self.dim();
    if (nd == 0) TP_THROW(RuntimeError, "sort: expects at least 1 dimension");
    dim = wrap_dim(dim, nd);
    Tensor self_c = self.contiguous();
    int64_t d_size = self_c.size(dim);
    int64_t outer = 1, inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(self_c.shape()), dim, outer, inner);
    Tensor values = Tensor::empty(static_cast<std::vector<int64_t>>(self_c.shape()), self_c.dtype(), self_c.device());
    Tensor indices = Tensor::empty(static_cast<std::vector<int64_t>>(self_c.shape()), DType::Int64, self_c.device());

#define TP_SORT_CASE(ctype, name) \
    case DType::name: { \
        const ctype* s = self_c.data_ptr<ctype>(); \
        ctype* vp = values.data_ptr<ctype>(); \
        int64_t* ip = indices.data_ptr<int64_t>(); \
        if (d_size <= std::numeric_limits<int32_t>::max()) { \
            sort_dim_slices<ctype, int32_t>(s, vp, ip, outer, d_size, inner, descending); \
        } else { \
            sort_dim_slices<ctype, int64_t>(s, vp, ip, outer, d_size, inner, descending); \
        } \
        break; \
    }
    switch (self_c.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_SORT_CASE)
        default: TP_THROW(TypeError, "sort: unsupported dtype");
    }
#undef TP_SORT_CASE
    return {values, indices};
}

Tensor argsort_cpu(const Tensor& self, int64_t dim, bool descending) {
    // Indices-only variant of sort; values are materialized as well and the
    // values tensor is dropped.
    return std::get<1>(sort_cpu(self, dim, descending));
}

// ---------------------------------------------------------------------------
// searchsorted / bucketize
//
// Per query value the kernel binary-searches the innermost dimension of the
// boundaries and returns an insertion position: right=false yields the lower
// bound (first boundary >= v) and right=true the upper bound (first boundary
// > v).  The bound comparators are written as `!(bd >= v)` / `!(bd > v)` so a
// NaN query compares greater than every boundary entry and lands at the end
// of the searched range instead of folding to position 0.
//
// Boundaries may be 1-D (shared lookup table for every query) or N-D matching
// all leading dimensions of the input (one lookup table per row, shared along
// the innermost axis).  A sorter tensor carries the permutation that orders an
// unsorted boundary tensor; boundary element access then goes through
// `bd[sorter[mid] + row_offset]`.
// ---------------------------------------------------------------------------

namespace {

// Minimal size for the contiguous searchsorted kernel to run in parallel.
constexpr int64_t kSearchSortedGrainSize = 200;

// The contiguous hot loop.  `boundaries` must be contiguous with the same
// dtype as `input`; `sorter` is a contiguous permutation with the same shape
// as `boundaries`, and the boundary element access goes through it.
template <typename input_t, typename output_t>
void searchsorted_cpu_sortered(Tensor& result, const Tensor& input,
                               const Tensor& boundaries, bool right,
                               bool is_1d_boundaries, const Tensor& sorter) {
    const int64_t numel_in = input.numel();
    const bool is_scalar_input = input.dim() == 0 && numel_in == 1;
    // Innermost dimension size of the input and of the lookup tables.
    const int64_t idim_in = is_scalar_input ? 1 : input.size(-1);
    const int64_t idim_bd = boundaries.size(-1);

    const input_t* data_in = input.data_ptr<input_t>();
    const input_t* data_bd = boundaries.data_ptr<input_t>();
    const int64_t* data_sorter = sorter.data_ptr<int64_t>();
    output_t* data_out = result.data_ptr<output_t>();

    parallel_for(0, numel_in, kSearchSortedGrainSize, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            // A 1-D boundary table is shared by every query; a row-wise table
            // starts at (query row / input innermost) * table innermost.
            const int64_t row_offset =
                is_1d_boundaries ? 0 : i / idim_in * idim_bd;
            int64_t start_bd = row_offset;
            int64_t end_bd = start_bd + idim_bd;
            const input_t val = data_in[i];
            if (!right) {
                // lower bound: first position with bd >= val
                while (start_bd < end_bd) {
                    const int64_t mid = start_bd + ((end_bd - start_bd) >> 1);
                    const input_t mid_value =
                        data_bd[data_sorter[mid] + row_offset];
                    if (!(mid_value >= val)) start_bd = mid + 1; else end_bd = mid;
                }
            } else {
                // upper bound: first position with bd > val
                while (start_bd < end_bd) {
                    const int64_t mid = start_bd + ((end_bd - start_bd) >> 1);
                    const input_t mid_value =
                        data_bd[data_sorter[mid] + row_offset];
                    if (!(mid_value > val)) start_bd = mid + 1; else end_bd = mid;
                }
            }
            data_out[i] = static_cast<output_t>(start_bd - row_offset);
        }
    });
}

// The same walk without a sorter: the boundary is read directly, so the
// search does not carry a choice per step.  A sorter is rare, so it keeps
// its own copy of the walk.
//
// Four queries are answered side by side, and each search is written so that
// the machine never has to guess.  A probe's outcome picks between two next
// values, and either pick can be recorded without a branch; the window left to
// search then halves every round, so the round count is the table's bit depth
// and is the same for every query.  A search still waits for its own previous
// probe, so four of them run side by side: while one is waiting on a line,
// three others have theirs in flight.  The answers are the ones the branched
// walk gives because the probe sequence is the same.
template <typename input_t, typename output_t>
void searchsorted_cpu_plain(Tensor& result, const Tensor& input,
                            const Tensor& boundaries, bool right,
                            bool is_1d_boundaries) {
    const int64_t numel_in = input.numel();
    const bool is_scalar_input = input.dim() == 0 && numel_in == 1;
    const int64_t idim_in = is_scalar_input ? 1 : input.size(-1);
    const int64_t idim_bd = boundaries.size(-1);
    const input_t* data_in = input.data_ptr<input_t>();
    const input_t* data_bd = boundaries.data_ptr<input_t>();
    output_t* data_out = result.data_ptr<output_t>();

    // A probe is below the answer when it fails to reach the value.  The test
    // stays a negated compare: a NaN boundary then counts as below, which is
    // what the lone walk did, and the search moves past it.
    auto below = [&](const input_t& probe, const input_t& val) {
        return right ? !(probe > val) : !(probe >= val);
    };

    // Fast 1-D boundary table path: Shar's branchless binary search keeps an
    // identical remaining window `rem` across 8 interleaved lanes with zero
    // per-lane length tracking or upper-bound clamping. Runs serially when
    // numel_in <= 1024 to eliminate thread wake-up overhead on small queries.
    if (is_1d_boundaries && idim_bd >= 1) {
        auto run_1d = [&](int64_t b, int64_t e) {
            int64_t i = b;
            constexpr int64_t kLanes = 8;
            for (; i + kLanes <= e; i += kLanes) {
                input_t val[kLanes];
                int64_t base[kLanes];
                for (int j = 0; j < kLanes; ++j) {
                    val[j] = data_in[i + j];
                    base[j] = 0;
                }
                int64_t rem = idim_bd;
                while (rem > 1) {
                    const int64_t half = rem >> 1;
                    for (int j = 0; j < kLanes; ++j) {
                        base[j] += below(data_bd[base[j] + half], val[j]) ? half : 0;
                    }
                    rem -= half;
                }
                for (int j = 0; j < kLanes; ++j) {
                    data_out[i + j] = static_cast<output_t>(
                        base[j] + (below(data_bd[base[j]], val[j]) ? 1 : 0));
                }
            }
            for (; i < e; ++i) {
                const input_t val = data_in[i];
                int64_t base = 0;
                int64_t rem = idim_bd;
                while (rem > 1) {
                    const int64_t half = rem >> 1;
                    base += below(data_bd[base + half], val) ? half : 0;
                    rem -= half;
                }
                data_out[i] = static_cast<output_t>(
                    base + (below(data_bd[base], val) ? 1 : 0));
            }
        };
        if (numel_in <= 1024) {
            run_1d(0, numel_in);
        } else {
            parallel_for(0, numel_in, std::max<int64_t>(kSearchSortedGrainSize, 512), run_1d);
        }
        return;
    }

    int64_t depth = 0;
    for (int64_t w = idim_bd; w > 0; w >>= 1) ++depth;
    constexpr int64_t kLaneCount = 4;
    parallel_for(0, numel_in, kSearchSortedGrainSize, [&](int64_t b, int64_t e) {
        int64_t i = b;
        for (; i + kLaneCount <= e; i += kLaneCount) {
            const input_t* tbl[kLaneCount];
            input_t val[kLaneCount];
            int64_t first[kLaneCount], len[kLaneCount];
            for (int j = 0; j < kLaneCount; ++j) {
                // A 1-D boundary table is shared by every query; a row-wise
                // table starts at (query row / input innermost) * table size.
                const int64_t row_offset =
                    is_1d_boundaries ? 0 : (i + j) / idim_in * idim_bd;
                tbl[j] = data_bd + row_offset;
                val[j] = data_in[i + j];
                first[j] = 0;
                len[j] = idim_bd;
            }
            // The last entry is the highest index a probe may read.  A closed
            // window leaves the probe where it is, which can sit one past the
            // end when every entry was below the value, so it is pulled back;
            // the round then reports no move and the answer stands.
            const int64_t last = idim_bd - 1;
            for (int64_t round = 0; round < depth; ++round) {
                for (int j = 0; j < kLaneCount; ++j) {
                    const int64_t half = len[j] >> 1;
                    const int64_t at = first[j] + half;
                    const int64_t safe = at > last ? last : at;
                    // The load and the window test are separate so neither one
                    // decides whether the other runs: a closed window still
                    // reads a valid entry and still reports "no move" through
                    // the same arithmetic.
                    const input_t probe = tbl[j][safe];
                    const bool move = (len[j] > 0) & below(probe, val[j]);
                    first[j] += move ? half + 1 : 0;
                    len[j] = move ? len[j] - half - 1 : half;
                }
            }
            for (int j = 0; j < kLaneCount; ++j) {
                data_out[i + j] = static_cast<output_t>(first[j]);
            }
        }
        for (; i < e; ++i) {
            const int64_t row_offset =
                is_1d_boundaries ? 0 : i / idim_in * idim_bd;
            int64_t start_bd = row_offset;
            int64_t end_bd = start_bd + idim_bd;
            const input_t val = data_in[i];
            while (start_bd < end_bd) {
                const int64_t mid = start_bd + ((end_bd - start_bd) >> 1);
                if (below(data_bd[mid], val)) start_bd = mid + 1; else end_bd = mid;
            }
            data_out[i] = static_cast<output_t>(start_bd - row_offset);
        }
    });
}

void searchsorted_dispatch(Tensor& result, const Tensor& input,
                           const Tensor& boundaries, bool right,
                           const Tensor& sorter) {
#define TP_SS_RUN(input_t, output_t)                                       \
    do {                                                                   \
        if (sorter.defined()) {                                            \
            searchsorted_cpu_sortered<input_t, output_t>(                    \
                result, input, boundaries, right, boundaries.dim() == 1,    \
                sorter);                                                   \
        } else {                                                           \
            searchsorted_cpu_plain<input_t, output_t>(                        \
                result, input, boundaries, right, boundaries.dim() == 1);   \
        }                                                                  \
    } while (0)

    if (result.dtype() == DType::Int64) {
        switch (input.dtype()) {
            case DType::Float64: TP_SS_RUN(double, int64_t); return;
            case DType::Float32: TP_SS_RUN(float, int64_t); return;
            case DType::Float16: TP_SS_RUN(Half, int64_t); return;
            case DType::BFloat16: TP_SS_RUN(BFloat16, int64_t); return;
            case DType::Int64: TP_SS_RUN(int64_t, int64_t); return;
            case DType::Int32: TP_SS_RUN(int32_t, int64_t); return;
            case DType::Int16: TP_SS_RUN(int16_t, int64_t); return;
            case DType::Int8: TP_SS_RUN(int8_t, int64_t); return;
            case DType::UInt8: TP_SS_RUN(uint8_t, int64_t); return;
            case DType::UInt16: TP_SS_RUN(uint16_t, int64_t); return;
            case DType::UInt32: TP_SS_RUN(uint32_t, int64_t); return;
            case DType::UInt64: TP_SS_RUN(uint64_t, int64_t); return;
            case DType::Bool: TP_SS_RUN(bool, int64_t); return;
            default: break;
        }
    } else {
        switch (input.dtype()) {
            case DType::Float64: TP_SS_RUN(double, int32_t); return;
            case DType::Float32: TP_SS_RUN(float, int32_t); return;
            case DType::Float16: TP_SS_RUN(Half, int32_t); return;
            case DType::BFloat16: TP_SS_RUN(BFloat16, int32_t); return;
            case DType::Int64: TP_SS_RUN(int64_t, int32_t); return;
            case DType::Int32: TP_SS_RUN(int32_t, int32_t); return;
            case DType::Int16: TP_SS_RUN(int16_t, int32_t); return;
            case DType::Int8: TP_SS_RUN(int8_t, int32_t); return;
            case DType::UInt8: TP_SS_RUN(uint8_t, int32_t); return;
            case DType::UInt16: TP_SS_RUN(uint16_t, int32_t); return;
            case DType::UInt32: TP_SS_RUN(uint32_t, int32_t); return;
            case DType::UInt64: TP_SS_RUN(uint64_t, int32_t); return;
            case DType::Bool: TP_SS_RUN(bool, int32_t); return;
            default: break;
        }
    }
#undef TP_SS_RUN
    TP_THROW(TypeError, "searchsorted(): unsupported dtype ",
             toString(input.dtype()));
}

Tensor& searchsorted_out_cpu_impl(const Tensor& sorted_sequence,
                                  const Tensor& self, bool out_int32,
                                  bool right,
                                  const std::optional<std::string>& side_opt,
                                  const Tensor& sorter_opt, Tensor& result) {
    const Tensor& sorter = sorter_opt;
    bucketization::pre_check(sorted_sequence, self, result, out_int32, right,
                             side_opt, sorter);
    result.resize_(static_cast<std::vector<int64_t>>(self.shape()));

    // Two inputs control the bound direction; pre_check rejects conflicts.
    const bool is_right = side_opt.has_value() ? *side_opt == "right" : right;

    if (self.numel() == 0) {
        return result;
    }

    // Non-contiguous outputs are written through a contiguous copy and copied
    // back afterwards so the strided result keeps its layout.
    Tensor out = result;
    const bool out_is_contiguous = result.is_contiguous();
    if (!out_is_contiguous) out = result.contiguous();

    Tensor trimmed_input, trimmed_boundaries;
    Tensor sorter_work;
    if (sorter.defined()) {
        sorter_work = sorter.contiguous();
    }
    const Tensor& seq = sorted_sequence;
    bucketization::maybe_trim_input_tensors(trimmed_input, trimmed_boundaries,
                                            self, seq);
    const Tensor& final_input = trimmed_input.defined() ? trimmed_input : self;
    const Tensor& final_boundaries =
        trimmed_boundaries.defined() ? trimmed_boundaries : seq;
    searchsorted_dispatch(out, final_input, final_boundaries, is_right,
                          sorter_work);

    if (!out_is_contiguous) result.copy_(out);
    return result;
}

Tensor empty_searchsorted_output(const Tensor& like, bool out_int32) {
    return Tensor::empty({}, out_int32 ? DType::Int32 : DType::Int64,
                         like.device());
}

} // anonymous namespace

Tensor& searchsorted_out_cpu(const Tensor& sorted_sequence, const Tensor& self,
                             bool out_int32, bool right,
                             const std::optional<std::string>& side_opt,
                             const std::optional<Tensor>& sorter_opt,
                             Tensor& result) {
    return searchsorted_out_cpu_impl(
        sorted_sequence, self, out_int32, right, side_opt,
        sorter_opt.value_or(Tensor()), result);
}

Tensor searchsorted_cpu(const Tensor& sorted_sequence, const Tensor& self,
                        bool out_int32, bool right,
                        const std::optional<std::string>& side_opt,
                        const std::optional<Tensor>& sorter_opt) {
    Tensor result = empty_searchsorted_output(self, out_int32);
    searchsorted_out_cpu_impl(
        sorted_sequence, self, out_int32, right, side_opt,
        sorter_opt.value_or(Tensor()), result);
    return result;
}

Tensor& searchsorted_scalar_out_cpu(const Tensor& sorted_sequence,
                                    const Scalar& self, bool out_int32,
                                    bool right,
                                    const std::optional<std::string>& side_opt,
                                    const std::optional<Tensor>& sorter_opt,
                                    Tensor& result) {
    Tensor scalar_query =
        bucketization::scalar_tensor(self, sorted_sequence.device());
    return searchsorted_out_cpu_impl(
        sorted_sequence, scalar_query, out_int32, right, side_opt,
        sorter_opt.value_or(Tensor()), result);
}

Tensor searchsorted_scalar_cpu(const Tensor& sorted_sequence, const Scalar& self,
                               bool out_int32, bool right,
                               const std::optional<std::string>& side_opt,
                               const std::optional<Tensor>& sorter_opt) {
    Tensor result = empty_searchsorted_output(sorted_sequence, out_int32);
    searchsorted_scalar_out_cpu(sorted_sequence, self, out_int32, right,
                                side_opt, sorter_opt, result);
    return result;
}

Tensor& bucketize_out_cpu(const Tensor& self, const Tensor& boundaries,
                          bool out_int32, bool right, Tensor& result) {
    TP_CHECK(boundaries.dim() == 1,
             "bucketize(): boundaries tensor must be 1 dimension, but got dim(",
             boundaries.dim(), ")");
    return searchsorted_out_cpu_impl(boundaries, self, out_int32, right,
                                     std::nullopt, Tensor(), result);
}

Tensor bucketize_cpu(const Tensor& self, const Tensor& boundaries,
                     bool out_int32, bool right) {
    Tensor result = empty_searchsorted_output(self, out_int32);
    bucketize_out_cpu(self, boundaries, out_int32, right, result);
    return result;
}

Tensor& bucketize_scalar_out_cpu(const Scalar& self, const Tensor& boundaries,
                                 bool out_int32, bool right, Tensor& result) {
    Tensor scalar_query =
        bucketization::scalar_tensor(self, boundaries.device());
    return bucketize_out_cpu(scalar_query, boundaries, out_int32, right,
                             result);
}

Tensor bucketize_scalar_cpu(const Scalar& self, const Tensor& boundaries,
                            bool out_int32, bool right) {
    Tensor result = empty_searchsorted_output(boundaries, out_int32);
    bucketize_scalar_out_cpu(self, boundaries, out_int32, right, result);
    return result;
}

// ---------------------------------------------------------------------------
// bincount
//
// Inputs are one-dimensional non-negative integers. The number of bins is the
// larger of minlength and one more than the largest input value. Weighted
// accumulation keeps float32 weights in float32 and widens other weights.
// ---------------------------------------------------------------------------

template <typename input_t>
Tensor bincount_cpu_impl(const Tensor& self, const Tensor& weights,
                         int64_t minlength) {
    if (minlength < 0) {
        TP_THROW(RuntimeError, "minlength should be >= 0");
    }
    if (self.dim() == 1 && self.numel() == 0) {
        return Tensor::zeros({minlength}, DType::Int64, self.device());
    }
    if (self.dim() != 1) {
        TP_THROW(RuntimeError, "bincount only supports 1-d non-negative integral inputs.");
    }
    Tensor inp = self.contiguous();
    const input_t* ip = inp.data_ptr<input_t>();
    // The range of the values is gathered per thread, so the scan of the
    // input does not hold the whole count back.
    const int threads = get_num_threads();
    std::vector<input_t> mins(static_cast<size_t>(threads),
                             std::numeric_limits<input_t>::max());
    std::vector<input_t> maxs(static_cast<size_t>(threads),
                             std::numeric_limits<input_t>::lowest());
    parallel_for(0, inp.numel(), GRAIN_SIZE, [&](int64_t b, int64_t e) {
        const size_t t = static_cast<size_t>(get_thread_num());
        input_t lo = mins[t], hi = maxs[t];
        for (int64_t i = b; i < e; ++i) {
            const input_t v = ip[i];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        mins[t] = lo;
        maxs[t] = hi;
    });
    input_t min_v = mins[0], max_v = maxs[0];
    for (int t = 1; t < threads; ++t) {
        if (mins[static_cast<size_t>(t)] < min_v) min_v = mins[static_cast<size_t>(t)];
        if (maxs[static_cast<size_t>(t)] > max_v) max_v = maxs[static_cast<size_t>(t)];
    }
    if constexpr (std::is_signed_v<input_t>) {
        if (min_v < 0) {
            TP_THROW(RuntimeError, "bincount only supports 1-d non-negative integral inputs.");
        }
    }
    const uint64_t max_unsigned = static_cast<uint64_t>(max_v);
    if (max_unsigned >= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        TP_THROW(RuntimeError, "maximum value of input overflowed");
    }
    const int64_t self_size = inp.size(0);
    const bool has_weights = weights.defined();
    if (has_weights && (weights.dim() != 1 || weights.size(0) != self_size)) {
        TP_THROW(RuntimeError, "weights should be 1-d and have the same length as input");
    }
    const int64_t nbins = std::max(static_cast<int64_t>(max_v) + 1, minlength);
    if (has_weights) {
        if (weights.dtype() == DType::Float32) {
            Tensor w = weights.contiguous();
            Tensor result = Tensor::zeros({nbins}, DType::Float32, self.device());
            const float* wp = w.data_ptr<float>();
            float* rp = result.data_ptr<float>();
            for (int64_t i = 0; i < self_size; ++i) {
                rp[static_cast<int64_t>(ip[i])] += wp[i];
            }
            return result;
        }
        Tensor w = weights.to(DType::Float64).contiguous();
        Tensor result = Tensor::zeros({nbins}, DType::Float64, self.device());
        const double* wp = w.data_ptr<double>();
        double* rp = result.data_ptr<double>();
        for (int64_t i = 0; i < self_size; ++i) {
            rp[static_cast<int64_t>(ip[i])] += wp[i];
        }
        return result;
    }
    Tensor result = Tensor::zeros({nbins}, DType::Int64, self.device());
    int64_t* rp = result.data_ptr<int64_t>();
    // A tally per thread is as large as the number of bins, so it only pays
    // off once the input is long enough to amortize it; below that the plain
    // pass over the input is the cheaper way to count.
    if (self_size <= GRAIN_SIZE ||
        self_size <= static_cast<int64_t>(threads + 1) * nbins) {
        for (int64_t i = 0; i < self_size; ++i) {
            rp[static_cast<int64_t>(ip[i])] += 1;
        }
        return result;
    }
    if (nbins <= (1 << 20)) {
        // A tally per thread, folded together at the end: the threads do not
        // share a bin, so no two of them write the same counter.
        std::vector<int32_t> tally(static_cast<size_t>(threads) *
                                   static_cast<size_t>(nbins), 0);
        parallel_for(0, self_size, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            int32_t* t = tally.data() +
                         static_cast<size_t>(get_thread_num()) *
                             static_cast<size_t>(nbins);
            for (int64_t i = b; i < e; ++i) {
                t[static_cast<int64_t>(ip[i])] += 1;
            }
        });
        for (int t = 0; t < threads; ++t) {
            const int32_t* row = tally.data() +
                                 static_cast<size_t>(t) * static_cast<size_t>(nbins);
            for (int64_t b = 0; b < nbins; ++b) rp[b] += row[b];
        }
    } else {
        // A wide range of bins would make a tally per thread large, so the
        // threads share the counters instead.
        parallel_for(0, self_size, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                relaxed_increment(rp[static_cast<int64_t>(ip[i])]);
            }
        });
    }
    return result;
}

Tensor bincount_cpu(const Tensor& self, const std::optional<Tensor>& weights_opt, int64_t minlength) {
    const Tensor weights = weights_opt.value_or(Tensor());
#define TP_BINCOUNT_CASE(ctype, name) \
    case DType::name: \
        return bincount_cpu_impl<ctype>(self, weights, minlength);
    switch (self.dtype()) {
        TENSORPLAY_FORALL_INT_TYPES(TP_BINCOUNT_CASE)
        default:
            TP_THROW(RuntimeError,
                     "bincount only supports 1-d non-negative integral inputs.");
    }
#undef TP_BINCOUNT_CASE
}

// ---------------------------------------------------------------------------
// take
//
// flatten self, index_select along dim 0, reshape to index.sizes().
// ---------------------------------------------------------------------------

Tensor take_cpu(const Tensor& self, const Tensor& index) {
    if (isQuantizedType(self.dtype()) || subByteElementPerByte(self.dtype()) != 1) {
        Tensor flat = self.reshape({self.numel()});
        return index_select_rows(flat, 0, index.reshape({index.numel()}),
                                 /*wrap_negative=*/true, "take")
            .reshape(static_cast<std::vector<int64_t>>(index.shape()));
    }
    const IntArrayRef idx_sizes = index.sizes();
    Tensor result = Tensor::empty(
        std::vector<int64_t>(idx_sizes.begin(), idx_sizes.end()),
        self.dtype(), self.device());
    const int64_t n_idx = result.numel();
    if (n_idx == 0) return result;

    const Tensor self_c = self.is_contiguous() ? self : self.contiguous();
    const Tensor idx_c = (index.dtype() == DType::Int64 && index.is_contiguous())
        ? index
        : prepare_index_cpu(index);
    const int64_t n_self = self_c.numel();
    const uint64_t u_self = static_cast<uint64_t>(n_self);
    const int64_t* ip = idx_c.data_ptr<int64_t>();

    auto wrap_check = [n_self, u_self](int64_t v) -> int64_t {
        if (static_cast<uint64_t>(v) >= u_self) {
            if (v < 0) v += n_self;
            if (static_cast<uint64_t>(v) >= u_self) {
                TP_THROW(IndexError, "take: index out of range");
            }
        }
        return v;
    };

#define TP_TAKE_CASE(ctype, name) \
    case DType::name: { \
        const ctype* __restrict s = self_c.data_ptr<ctype>(); \
        ctype* __restrict d = result.data_ptr<ctype>(); \
        auto body = [&](int64_t kb, int64_t ke) { \
            int64_t k = kb; \
            for (; k + 4 <= ke; k += 4) { \
                int64_t v0 = ip[k + 0]; \
                int64_t v1 = ip[k + 1]; \
                int64_t v2 = ip[k + 2]; \
                int64_t v3 = ip[k + 3]; \
                if (static_cast<uint64_t>(v0) >= u_self || \
                    static_cast<uint64_t>(v1) >= u_self || \
                    static_cast<uint64_t>(v2) >= u_self || \
                    static_cast<uint64_t>(v3) >= u_self) { \
                    v0 = wrap_check(v0); \
                    v1 = wrap_check(v1); \
                    v2 = wrap_check(v2); \
                    v3 = wrap_check(v3); \
                } \
                d[k + 0] = s[v0]; \
                d[k + 1] = s[v1]; \
                d[k + 2] = s[v2]; \
                d[k + 3] = s[v3]; \
            } \
            for (; k < ke; ++k) { \
                d[k] = s[wrap_check(ip[k])]; \
            } \
        }; \
        if (n_idx <= GRAIN_SIZE || get_num_threads() <= 1 || in_parallel_region()) { \
            body(0, n_idx); \
        } else { \
            parallel_for(0, n_idx, GRAIN_SIZE, body); \
        } \
        break; \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_TAKE_CASE)
        TENSORPLAY_FORALL_COMPLEX_TYPES(TP_TAKE_CASE)
        default: TP_THROW(TypeError, "take: unsupported dtype");
    }
#undef TP_TAKE_CASE
    return result;
}

// ---------------------------------------------------------------------------
// masked_scatter
//
// launch_masked_scatter_kernel (and its CPU counterpart) consume `source`
// sequentially in mask order.
// ---------------------------------------------------------------------------

Tensor masked_scatter_cpu(const Tensor& self, const Tensor& mask, const Tensor& source) {
    if (source.dtype() != self.dtype()) {
        TP_THROW(TypeError,
                 "masked_scatter: self and source must have the same dtype");
    }
    if (mask.device() != self.device() || source.device() != self.device()) {
        TP_THROW(DeviceMismatchError,
                 "masked_scatter: self, mask, and source must be on the same device");
    }
    Tensor m_full = mask.to(DType::Bool).expand(static_cast<std::vector<int64_t>>(self.shape())).contiguous();
    Tensor src = source.contiguous();
    Tensor result = detail::contiguous_clone(self);
    int64_t n = result.numel();
    const bool* mp = m_full.data_ptr<bool>();
    int64_t src_i = 0;
    int64_t src_n = src.numel();
#define TP_MS_CASE(ctype, name) \
    case DType::name: { \
        const ctype* sp = src.data_ptr<ctype>(); \
        ctype* d = result.data_ptr<ctype>(); \
        for (int64_t i = 0; i < n; ++i) { \
            if (!mp[i]) continue; \
            if (src_i >= src_n) { \
                TP_THROW(RuntimeError, \
                         "masked_scatter: source has fewer elements than the mask selects"); \
            } \
            d[i] = sp[src_i++]; \
        } \
        break; \
    }
    switch (result.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_MS_CASE)
        default: TP_THROW(TypeError, "masked_scatter: unsupported dtype");
    }
#undef TP_MS_CASE
    return result;
}

// ---------------------------------------------------------------------------
// cumsum_backward
//
// implemented as grad.flip(dim).cumsum(dim).flip(dim). Equivalent reverse
// walk: R[i] = sum_{j>=i} g[j].
// ---------------------------------------------------------------------------

Tensor cumsum_backward_cpu(const Tensor& grad, int64_t dim) {
    int64_t nd = grad.dim();
    dim = wrap_scan_dim(dim, nd);
    Tensor g = grad.contiguous();
    Tensor result = Tensor::empty(static_cast<std::vector<int64_t>>(g.shape()), g.dtype(), g.device());
    if (nd == 0) {
        result.copy_(g);
        return result;
    }
    int64_t d_size = g.size(dim);
    if (d_size == 0 || g.numel() == 0) return result;
    int64_t outer = 1, inner = 1;
    outer_inner(static_cast<std::vector<int64_t>>(g.shape()), dim, outer, inner);
#define TP_CSB_CASE(ctype, acc_t, name) \
    case DType::name: { \
        const ctype* s = g.data_ptr<ctype>(); \
        ctype* d = result.data_ptr<ctype>(); \
        const int64_t slice_grain = \
            std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(d_size, 1)); \
        parallel_for(0, outer * inner, slice_grain, [&](int64_t b, int64_t e) { \
            for (int64_t si = b; si < e; ++si) { \
                int64_t o = si / inner, in2 = si % inner; \
                acc_t acc = static_cast<acc_t>(0); \
                const ctype* sp = s + o * d_size * inner + in2; \
                ctype* dp = d + o * d_size * inner + in2; \
                for (int64_t j = d_size - 1; j >= 0; --j) { \
                    acc += static_cast<acc_t>(sp[j * inner]); \
                    dp[j * inner] = static_cast<ctype>(acc); \
                } \
            } \
        }); \
        break; \
    }
    switch (g.dtype()) {
        TP_CSB_CASE(uint8_t, uint8_t, UInt8)
        TP_CSB_CASE(int8_t, int8_t, Int8)
        TP_CSB_CASE(int16_t, int16_t, Int16)
        TP_CSB_CASE(int32_t, int32_t, Int32)
        TP_CSB_CASE(int64_t, int64_t, Int64)
        TP_CSB_CASE(uint16_t, uint16_t, UInt16)
        TP_CSB_CASE(uint32_t, uint32_t, UInt32)
        TP_CSB_CASE(uint64_t, uint64_t, UInt64)
        TP_CSB_CASE(float, double, Float32)
        TP_CSB_CASE(double, double, Float64)
        TP_CSB_CASE(Half, float, Float16)
        TP_CSB_CASE(BFloat16, float, BFloat16)
#define TP_CSB_COMPLEX_CASE(ctype, name) \
        TP_CSB_CASE(ctype, ctype, name)
        TENSORPLAY_FORALL_COMPLEX_TYPES(TP_CSB_COMPLEX_CASE)
#undef TP_CSB_COMPLEX_CASE
        default: TP_THROW(TypeError, "cumsum_backward: unsupported dtype");
    }
#undef TP_CSB_CASE
    return result;
}

// unique family.
//
// The flat form sorts the values and groups adjacent equal elements; the
// dim form sorts whole rows lexicographically and groups equal rows.
// Equality uses the original dtype's `!=`, so NaN entries never compare equal
// and each NaN survives as its own group (matching sorted order, where the
// sort kernel sinks NaNs to the rear).  `sorted=false` is accepted for API
// compatibility; grouping is inherently order-based, so the values output is
// always in ascending order.
//
// Returns (values, inverse, counts); inverse/counts are empty when the
// corresponding flag is false.
namespace {

// The ordering key of a sixteen-bit layout: the sign bit lifts every positive
// value above every negative one, a negative value complements its remaining
// bits, and a negative zero takes the positive zero key so the two count as
// one value.
template <uint32_t InfBits>
inline uint32_t u16_order_key(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits >> 15);
    const uint32_t key =
        (static_cast<uint32_t>(bits) ^ (0x8000u | (0u - sign))) & 0xFFFFu;
    return bits == 0x8000u ? 0x8000u : key;
}

// A pair of reduced-width values in ascending order, settled by one integer
// compare: a value comparison would cross into single precision on every
// pair.  Every not-a-number pattern sorts after every number and before no
// other not-a-number, which is the order the value comparison gives.
template <uint32_t InfBits>
struct U16OrderLess {
    bool operator()(uint16_t a, uint16_t b) const {
        const bool na = (a & 0x7FFFu) > InfBits;
        const bool nb = (b & 0x7FFFu) > InfBits;
        if (na != nb) return nb;
        if (na) return false;
        return u16_order_key<InfBits>(a) < u16_order_key<InfBits>(b);
    }
};

template <typename scalar_t>
std::tuple<Tensor, Tensor, Tensor> unique_flat_cpu_template(
        const Tensor& self, bool return_inverse, bool return_counts) {
    // Flatten any input to one dimension (a 0-dim input sorts as a single
    // element row); the inverse keeps the original (scalar) shape.
    Tensor input = self.dim() == 0 ? self.reshape({1})
                                   : self.reshape({-1}).contiguous();
    const int64_t numel = input.numel();
    Tensor values = Tensor::empty({0}, self.dtype(), self.device());
    Tensor inverse = Tensor::empty({0}, DType::Int64, self.device());
    Tensor counts = Tensor::empty({0}, DType::Int64, self.device());
    if (numel == 0) {
        if (return_inverse) {
            inverse.resize_(static_cast<std::vector<int64_t>>(self.shape()));
        }
        return {values, inverse, counts};
    }

    // A bounded range of whole numbers answers from a count of the range
    // instead of a sort: the counts are gathered in parallel and a scan of
    // them gives the values in order.  A wider range, or a float, falls back
    // to the sorted walk below.
    if constexpr (std::is_integral_v<scalar_t>) {
        if (!return_inverse && numel >= 1024) {
            const scalar_t* in = input.data_ptr<scalar_t>();
            const int threads = get_num_threads();
            std::vector<scalar_t> lows(static_cast<size_t>(threads), in[0]);
            std::vector<scalar_t> highs(static_cast<size_t>(threads), in[0]);
            parallel_for(0, numel, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                const size_t t = static_cast<size_t>(get_thread_num());
                scalar_t lo = lows[t], hi = highs[t];
                for (int64_t i = b; i < e; ++i) {
                    const scalar_t v = in[i];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                lows[t] = lo;
                highs[t] = hi;
            });
            scalar_t lo = lows[0], hi = highs[0];
            for (int t = 1; t < threads; ++t) {
                if (lows[static_cast<size_t>(t)] < lo) lo = lows[static_cast<size_t>(t)];
                if (highs[static_cast<size_t>(t)] > hi) hi = highs[static_cast<size_t>(t)];
            }
            const uint64_t base = static_cast<uint64_t>(lo);
            const uint64_t range =
                static_cast<uint64_t>(hi) - base + 1u;
            if (range <= (1u << 20)) {
                std::vector<int32_t> tally(static_cast<size_t>(range), 0);
                parallel_for(0, numel, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        const uint64_t v = static_cast<uint64_t>(in[i]) - base;
                        relaxed_increment(tally[static_cast<size_t>(v)]);
                    }
                });
                int64_t n_groups = 0;
                for (uint64_t v = 0; v < range; ++v) {
                    if (tally[static_cast<size_t>(v)] > 0) ++n_groups;
                }
                values.resize_({n_groups});
                scalar_t* vp = values.data_ptr<scalar_t>();
                int64_t* cp = return_counts
                    ? (counts.resize_({n_groups}), counts.data_ptr<int64_t>())
                    : nullptr;
                int64_t g = 0;
                for (uint64_t v = 0; v < range; ++v) {
                    const int32_t c = tally[static_cast<size_t>(v)];
                    if (c == 0) continue;
                    vp[g] = static_cast<scalar_t>(base + v);
                    if (cp) cp[g] = c;
                    ++g;
                }
                return {values, inverse, counts};
            }
        }
    }

    // Without an inverse there is no permutation to keep, so the answer is
    // read from a sorted copy of the values themselves: a value buffer is a
    // third of the size of a (value, index) pair, and comparing values needs
    // no index tie-break.
    if (!return_inverse) {
        Tensor sorted = input.clone();
        scalar_t* sorted_data = sorted.data_ptr<scalar_t>();
        if constexpr (std::is_same_v<scalar_t, Half> ||
                      std::is_same_v<scalar_t, BFloat16>) {
            // The two reduced widths order through their own layout: the whole
            // comparison is one integer compare, and a not-a-number pattern
            // needs no separate pass.
            constexpr uint32_t kInfBits =
                std::is_same_v<scalar_t, Half> ? 0x7C00u : 0x7F80u;
            auto* bits = reinterpret_cast<uint16_t*>(sorted_data);
            std::sort(bits, bits + numel, U16OrderLess<kInfBits>{});
        } else {
            bool has_nan = false;
            if constexpr (std::is_floating_point_v<scalar_t>) {
                has_nan = std::any_of(sorted_data, sorted_data + numel,
                                      [](scalar_t v) { return sort_is_nan(v); });
            }
            if (has_nan) {
                // NaNs sort after every other value and never equal each
                // other, so each one stays a group of its own.
                std::sort(sorted_data, sorted_data + numel, [](scalar_t a, scalar_t b) {
                    const bool na = sort_is_nan(a), nb = sort_is_nan(b);
                    if (na != nb) return nb;
                    if (na) return false;
                    return a < b;
                });
            } else {
                std::sort(sorted_data, sorted_data + numel);
            }
        }
        int64_t n_groups = 1;
        for (int64_t i = 1; i < numel; ++i) {
            if (sorted_data[i] != sorted_data[i - 1]) ++n_groups;
        }
        values = Tensor::empty({n_groups}, self.dtype(), self.device());
        scalar_t* vp = values.data_ptr<scalar_t>();
        int64_t* cp = return_counts
            ? (counts.resize_({n_groups}), counts.data_ptr<int64_t>())
            : nullptr;
        int64_t g = 0;
        int64_t group_start = 0;
        vp[0] = sorted_data[0];
        for (int64_t i = 1; i < numel; ++i) {
            if (sorted_data[i] != sorted_data[i - 1]) {
                if (cp) cp[g] = i - group_start;
                group_start = i;
                ++g;
                vp[g] = sorted_data[i];
            }
        }
        if (cp) cp[g] = numel - group_start;
        return {values, inverse, counts};
    }

    Tensor sorted_vals, order;
    std::tie(sorted_vals, order) = sort_cpu(input, 0, false);
    const scalar_t* sv = sorted_vals.data_ptr<scalar_t>();
    const int64_t* idx = order.data_ptr<int64_t>();

    // First sweep: number of groups (adjacent elements that differ).
    int64_t n_groups = 1;
    for (int64_t i = 1; i < numel; ++i) {
        if (sv[i] != sv[i - 1]) ++n_groups;
    }

    values = Tensor::empty({n_groups}, self.dtype(), self.device());
    scalar_t* vp = values.data_ptr<scalar_t>();
    int64_t* ip = return_inverse
        ? (inverse.resize_(static_cast<std::vector<int64_t>>(self.shape())),
           inverse.data_ptr<int64_t>())
        : nullptr;
    int64_t* cp = return_counts
        ? (counts.resize_({n_groups}), counts.data_ptr<int64_t>())
        : nullptr;

    // Second sweep: fill the group values, counts, and the per-element
    // inverse through the sort permutation.
    int64_t g = 0;
    int64_t group_start = 0;
    for (int64_t i = 0; i < numel; ++i) {
        if (i > 0 && sv[i] != sv[i - 1]) {
            if (return_counts) cp[g] = i - group_start;
            ++g;
            group_start = i;
        }
        vp[g] = sv[i];
        if (return_inverse) ip[idx[i]] = g;
    }
    if (return_counts) cp[g] = numel - group_start;
    return {values, inverse, counts};
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static int64_t unique_consec_values_f32_avx512(const float* __restrict in,
                                               float* __restrict out,
                                               int64_t numel) {
    out[0] = in[0];
    int64_t out_idx = 1;
    int64_t i = 1;
    for (; i + 16 <= numel; i += 16) {
        const __m512 curr = _mm512_loadu_ps(in + i);
        const __m512 prev = _mm512_loadu_ps(in + i - 1);
        if (_mm512_cmp_ps_mask(curr, prev, _CMP_EQ_OQ) == 0) {
            _mm512_storeu_ps(out + out_idx, curr);
            out_idx += 16;
        } else {
            float last = out[out_idx - 1];
            for (int64_t j = 0; j < 16; ++j) {
                const float v = in[i + j];
                if (v != last) {
                    out[out_idx++] = v;
                    last = v;
                }
            }
        }
    }
    float last = out[out_idx - 1];
    for (; i < numel; ++i) {
        const float v = in[i];
        if (v != last) {
            out[out_idx++] = v;
            last = v;
        }
    }
    return out_idx;
}

__attribute__((target("avx2"), noinline))
static int64_t unique_consec_values_f32_avx2(const float* __restrict in,
                                             float* __restrict out,
                                             int64_t numel) {
    out[0] = in[0];
    int64_t out_idx = 1;
    int64_t i = 1;
    for (; i + 8 <= numel; i += 8) {
        const __m256 curr = _mm256_loadu_ps(in + i);
        const __m256 prev = _mm256_loadu_ps(in + i - 1);
        if (_mm256_movemask_ps(_mm256_cmp_ps(curr, prev, _CMP_EQ_OQ)) == 0) {
            _mm256_storeu_ps(out + out_idx, curr);
            out_idx += 8;
        } else {
            float last = out[out_idx - 1];
            for (int64_t j = 0; j < 8; ++j) {
                const float v = in[i + j];
                if (v != last) {
                    out[out_idx++] = v;
                    last = v;
                }
            }
        }
    }
    float last = out[out_idx - 1];
    for (; i < numel; ++i) {
        const float v = in[i];
        if (v != last) {
            out[out_idx++] = v;
            last = v;
        }
    }
    return out_idx;
}
#elif defined(__aarch64__)
static int64_t unique_consec_values_f32_neon(const float* __restrict in,
                                             float* __restrict out,
                                             int64_t numel) {
    out[0] = in[0];
    int64_t out_idx = 1;
    int64_t i = 1;
    for (; i + 16 <= numel; i += 16) {
        const float32x4_t c0 = vld1q_f32(in + i +  0);
        const float32x4_t p0 = vld1q_f32(in + i -  1);
        const float32x4_t c1 = vld1q_f32(in + i +  4);
        const float32x4_t p1 = vld1q_f32(in + i +  3);
        const float32x4_t c2 = vld1q_f32(in + i +  8);
        const float32x4_t p2 = vld1q_f32(in + i +  7);
        const float32x4_t c3 = vld1q_f32(in + i + 12);
        const float32x4_t p3 = vld1q_f32(in + i + 11);
        const uint32x4_t any_eq = vorrq_u32(
            vorrq_u32(vceqq_f32(c0, p0), vceqq_f32(c1, p1)),
            vorrq_u32(vceqq_f32(c2, p2), vceqq_f32(c3, p3)));
        if (vmaxvq_u32(any_eq) == 0) {
            vst1q_f32(out + out_idx +  0, c0);
            vst1q_f32(out + out_idx +  4, c1);
            vst1q_f32(out + out_idx +  8, c2);
            vst1q_f32(out + out_idx + 12, c3);
            out_idx += 16;
        } else {
            float last = out[out_idx - 1];
            for (int64_t j = 0; j < 16; ++j) {
                const float v = in[i + j];
                if (v != last) {
                    out[out_idx++] = v;
                    last = v;
                }
            }
        }
    }
    for (; i + 4 <= numel; i += 4) {
        const float32x4_t c0 = vld1q_f32(in + i);
        const float32x4_t p0 = vld1q_f32(in + i - 1);
        if (vmaxvq_u32(vceqq_f32(c0, p0)) == 0) {
            vst1q_f32(out + out_idx, c0);
            out_idx += 4;
        } else {
            float last = out[out_idx - 1];
            for (int64_t j = 0; j < 4; ++j) {
                const float v = in[i + j];
                if (v != last) {
                    out[out_idx++] = v;
                    last = v;
                }
            }
        }
    }
    float last = out[out_idx - 1];
    for (; i < numel; ++i) {
        const float v = in[i];
        if (v != last) {
            out[out_idx++] = v;
            last = v;
        }
    }
    return out_idx;
}
#endif

template <typename scalar_t>
std::tuple<Tensor, Tensor, Tensor> unique_consecutive_flat_cpu_template(
        const Tensor& self, bool return_inverse, bool return_counts) {
    const Tensor input = self.is_contiguous() ? self : self.contiguous();
    const int64_t numel = input.numel();
    if (numel == 0) {
        Tensor values = Tensor::empty({0}, self.dtype(), self.device());
        Tensor inverse = return_inverse
            ? Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                            DType::Int64, self.device())
            : Tensor::empty({0}, DType::Int64, self.device());
        Tensor counts = Tensor::empty({0}, DType::Int64, self.device());
        return {values, inverse, counts};
    }

    Tensor values = Tensor::empty({numel}, self.dtype(), self.device());
    scalar_t* value_data = values.data_ptr<scalar_t>();
    const scalar_t* input_data = input.data_ptr<scalar_t>();

    if (!return_inverse && !return_counts) {
        int64_t group_count = 0;
        if constexpr (std::is_same_v<scalar_t, float>) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            static const bool has_avx512 = ::tp_cpu_supports_avx512();
            static const bool has_avx2 = ::tp_cpu_supports_avx2();
            if (has_avx512) {
                group_count = unique_consec_values_f32_avx512(input_data, value_data, numel);
            } else if (has_avx2) {
                group_count = unique_consec_values_f32_avx2(input_data, value_data, numel);
            }
#elif defined(__aarch64__)
            group_count = unique_consec_values_f32_neon(input_data, value_data, numel);
#endif
        }
        if (group_count == 0) {
            scalar_t last_value = input_data[0];
            value_data[0] = last_value;
            int64_t out_idx = 1;
            for (int64_t i = 1; i < numel; ++i) {
                const scalar_t value = input_data[i];
                if (value != last_value) {
                    value_data[out_idx++] = value;
                    last_value = value;
                }
            }
            group_count = out_idx;
        }
        if (group_count != numel) {
            values.resize_({group_count});
        }
        return {values,
                Tensor::empty({0}, DType::Int64, self.device()),
                Tensor::empty({0}, DType::Int64, self.device())};
    }

    Tensor inverse = return_inverse
        ? Tensor::empty(static_cast<std::vector<int64_t>>(self.shape()),
                        DType::Int64, self.device())
        : Tensor::empty({0}, DType::Int64, self.device());
    Tensor counts = return_counts
        ? Tensor::empty({numel}, DType::Int64, self.device())
        : Tensor::empty({0}, DType::Int64, self.device());
    int64_t* inverse_data = return_inverse ? inverse.data_ptr<int64_t>() : nullptr;
    int64_t* counts_data = return_counts ? counts.data_ptr<int64_t>() : nullptr;

    scalar_t last_value = input_data[0];
    value_data[0] = last_value;
    int64_t group = 0;
    int64_t group_start = 0;
    if (inverse_data) inverse_data[0] = 0;
    for (int64_t i = 1; i < numel; ++i) {
        const scalar_t value = input_data[i];
        if (value != last_value) {
            if (counts_data) counts_data[group] = i - group_start;
            ++group;
            group_start = i;
            value_data[group] = value;
            last_value = value;
        }
        if (inverse_data) inverse_data[i] = group;
    }
    if (counts_data) counts_data[group] = numel - group_start;
    const int64_t group_count = group + 1;
    if (group_count != numel) {
        values.resize_({group_count});
        if (counts_data) counts.resize_({group_count});
    }
    return {values, inverse, counts};
}

std::tuple<Tensor, Tensor, Tensor> unique_bool_cpu_template(
        const Tensor& self, bool return_inverse, bool return_counts) {
    Tensor input = self.dim() == 0 ? self.reshape({1}).contiguous()
                                   : self.contiguous();
    const int64_t numel = input.numel();
    Tensor values = Tensor::empty({0}, self.dtype(), self.device());
    Tensor inverse = Tensor::empty({0}, DType::Int64, self.device());
    Tensor counts = Tensor::empty({0}, DType::Int64, self.device());
    if (numel == 0) {
        if (return_inverse) {
            inverse.resize_(static_cast<std::vector<int64_t>>(self.shape()));
        }
        return {values, inverse, counts};
    }

    const bool* input_data = input.data_ptr<bool>();
    const int thread_count = get_num_threads();
    std::vector<int64_t> true_counts(static_cast<size_t>(thread_count), 0);
    parallel_for(0, numel, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        int64_t& count = true_counts[static_cast<size_t>(get_thread_num())];
        for (int64_t i = begin; i < end; ++i) {
            count += input_data[i] ? 1 : 0;
        }
    });

    int64_t num_true = 0;
    for (int64_t count : true_counts) num_true += count;
    const int64_t num_false = numel - num_true;
    const int64_t num_values = (num_false > 0) + (num_true > 0);
    values.resize_({num_values});
    bool* value_data = values.data_ptr<bool>();
    const int64_t false_index = 0;
    const int64_t true_index = num_false > 0 ? 1 : 0;
    if (num_false > 0) value_data[false_index] = false;
    if (num_true > 0) value_data[true_index] = true;

    if (return_counts) {
        counts.resize_({num_values});
        int64_t* count_data = counts.data_ptr<int64_t>();
        if (num_false > 0) count_data[false_index] = num_false;
        if (num_true > 0) count_data[true_index] = num_true;
    }
    if (return_inverse) {
        inverse.resize_(static_cast<std::vector<int64_t>>(self.shape()));
        int64_t* inverse_data = inverse.data_ptr<int64_t>();
        parallel_for(0, numel, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                inverse_data[i] = input_data[i] ? true_index : false_index;
            }
        });
    }
    return {values, inverse, counts};
}

// Row-wise grouping over `self.moveaxis(dim, 0).view({n, -1})`: rows are
// sorted lexicographically (unless `consecutive`, which keeps the original
// order) and adjacent equal rows collapse into one output row.
template <typename scalar_t>
std::tuple<Tensor, Tensor, Tensor> unique_dim_cpu_template(
        const Tensor& self, int64_t dim, bool consecutive,
        bool return_inverse, bool return_counts) {
    const std::vector<int64_t> sizes =
        static_cast<std::vector<int64_t>>(self.shape());
    const int64_t zero_dims = std::count(sizes.begin(), sizes.end(), 0);
    if (self.size(dim) == 0) {
        TP_CHECK(zero_dims == 1,
                 "Number of zero sized dimensions is more than one, so unique "
                 "cannot be applied");
        Tensor values = Tensor::empty(sizes, self.dtype(), self.device());
        Tensor inverse = Tensor::empty({0}, DType::Int64, self.device());
        Tensor counts = Tensor::empty({0}, DType::Int64, self.device());
        return {values, inverse, counts};
    }
    TP_CHECK(zero_dims == 0,
             "There are 0 sized dimensions, and they aren't selected, so "
             "unique cannot be applied");

    Tensor input_flat = self.moveaxis(dim, 0).contiguous();
    std::vector<int64_t> front_sizes =
        static_cast<std::vector<int64_t>>(input_flat.shape());
    const int64_t n = front_sizes[0];
    input_flat = input_flat.reshape({n, -1});
    const int64_t row_len = input_flat.size(1);
    const scalar_t* rows = input_flat.data_ptr<scalar_t>();

    // Row ordering: identity for the consecutive form, lexicographic sort of
    // element columns otherwise (stable, so ties keep first-occurrence order).
    std::vector<int64_t> order(n);
    for (int64_t i = 0; i < n; ++i) order[i] = i;
    if (!consecutive) {
        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            const scalar_t* ra = rows + a * row_len;
            const scalar_t* rb = rows + b * row_len;
            for (int64_t c = 0; c < row_len; ++c) {
                if (ra[c] < rb[c]) return true;
                if (rb[c] < ra[c]) return false;
            }
            return false;
        });
    }

    // Walk the ordered rows, collapsing equal adjacent rows.
    auto row_equal = [&](int64_t a, int64_t b) {
        const scalar_t* ra = rows + a * row_len;
        const scalar_t* rb = rows + b * row_len;
        for (int64_t c = 0; c < row_len; ++c) {
            if (ra[c] != rb[c]) return false;
        }
        return true;
    };

    Tensor kept_rows = Tensor::empty({n, row_len}, input_flat.dtype(),
                                     input_flat.device());
    scalar_t* kept = kept_rows.data_ptr<scalar_t>();
    Tensor inverse = Tensor::empty({n}, DType::Int64, self.device());
    int64_t* ip = inverse.data_ptr<int64_t>();
    Tensor counts_buf = Tensor::empty({0}, DType::Int64, self.device());
    int64_t* cp = return_counts
        ? (counts_buf.resize_({n}),
           counts_buf.data_ptr<int64_t>())
        : nullptr;

    int64_t n_groups = 0;
    for (int64_t k = 0; k < n; ++k) {
        const int64_t row = order[k];
        if (k == 0 || !row_equal(row, order[k - 1])) {
            std::memcpy(kept + n_groups * row_len, rows + row * row_len,
                        static_cast<size_t>(row_len) * sizeof(scalar_t));
            if (return_counts) cp[n_groups] = 1;
            ++n_groups;
        } else if (return_counts) {
            ++cp[n_groups - 1];
        }
        ip[row] = n_groups - 1;
    }

    // Rebuild the output with the selected dim resized to the group count.
    front_sizes[0] = n_groups;
    Tensor values = kept_rows.slice(0, 0, n_groups)
                        .reshape(front_sizes).moveaxis(0, dim);
    Tensor counts_t;
    if (return_counts) {
        counts_t = counts_buf.slice(0, 0, n_groups);
    }
    return {values, inverse, counts_t};
}

template <typename scalar_t>
std::tuple<Tensor, Tensor, Tensor> unique_dispatch(const Tensor& self,
                                                   int64_t dim, bool consecutive,
                                                   bool return_inverse,
                                                   bool return_counts) {
    if (dim < 0) {
        return unique_flat_cpu_template<scalar_t>(self, return_inverse,
                                                  return_counts);
    }
    return unique_dim_cpu_template<scalar_t>(self, dim, consecutive,
                                             return_inverse, return_counts);
}

#define TP_UNIQUE_CASE(ctype, name)                                            \
    case DType::name:                                                          \
        return unique_dispatch<ctype>(self, dim, consecutive, return_inverse,  \
                                      return_counts);

std::tuple<Tensor, Tensor, Tensor> unique_any_cpu(const Tensor& self,
                                                  int64_t dim, bool consecutive,
                                                  bool return_inverse,
                                                  bool return_counts) {
    if (dim < 0 && self.dtype() == DType::Bool) {
        return unique_bool_cpu_template(self, return_inverse, return_counts);
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_UNIQUE_CASE)
        default: TP_THROW(TypeError, "unique: unsupported dtype ",
                          toString(self.dtype()));
    }
}
#undef TP_UNIQUE_CASE

} // anonymous namespace

// Flat unique with counts (the public `unique` entry point).
std::tuple<Tensor, Tensor, Tensor> unique_cpu(const Tensor& self, bool sorted,
                                              bool return_inverse,
                                              bool return_counts) {
    (void)sorted;
    return unique_any_cpu(self, /*dim=*/-1, /*consecutive=*/false,
                          return_inverse, return_counts);
}

// Flat unique without counts (legacy two-output alias).
std::tuple<Tensor, Tensor> _unique_cpu(const Tensor& self, bool sorted,
                                       bool return_inverse) {
    (void)sorted;
    auto result = unique_any_cpu(self, /*dim=*/-1, /*consecutive=*/false,
                                 return_inverse, /*return_counts=*/false);
    return std::make_tuple(std::get<0>(result), std::get<1>(result));
}

// Full flat unique (three outputs); `unique` currently forwards here.
std::tuple<Tensor, Tensor, Tensor> _unique2_cpu(const Tensor& self, bool sorted,
                                                bool return_inverse,
                                                bool return_counts) {
    (void)sorted;
    return unique_any_cpu(self, /*dim=*/-1, /*consecutive=*/false,
                          return_inverse, return_counts);
}

// Dim-wise unique; the values output is always sorted (order-based grouping).
std::tuple<Tensor, Tensor, Tensor> unique_dim_cpu(const Tensor& self,
                                                  int64_t dim, bool sorted,
                                                  bool return_inverse,
                                                  bool return_counts) {
    (void)sorted;
    return unique_any_cpu(self, wrap_dim(dim, self.dim()),
                          /*consecutive=*/false, return_inverse, return_counts);
}

// Dim-wise unique without reordering between equal-adjacent rows.
std::tuple<Tensor, Tensor, Tensor> unique_dim_consecutive_cpu(
        const Tensor& self, int64_t dim, bool return_inverse,
        bool return_counts) {
    return unique_any_cpu(self, wrap_dim(dim, self.dim()), /*consecutive=*/true,
                          return_inverse, return_counts);
}

std::tuple<Tensor, Tensor, Tensor> unique_consecutive_cpu(
        const Tensor& self, bool return_inverse, bool return_counts,
        std::optional<int64_t> dim) {
    if (!dim.has_value() || (dim.value() == 0 && self.dim() == 1)) {
#define TP_UNIQUE_CONSECUTIVE_CASE(ctype, name)                               \
        case DType::name:                                                      \
            return unique_consecutive_flat_cpu_template<ctype>(                \
                self, return_inverse, return_counts);
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_UNIQUE_CONSECUTIVE_CASE)
            default: TP_THROW(TypeError, "unique_consecutive: unsupported dtype ",
                              toString(self.dtype()));
        }
#undef TP_UNIQUE_CONSECUTIVE_CASE
    }
    return unique_dim_consecutive_cpu(self, dim.value(), return_inverse,
                                      return_counts);
}

Tensor scatter_reduce_cpu(const Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src, const std::string& reduce,
                          bool include_self);
Tensor index_reduce_cpu(const Tensor& self, int64_t dim, const Tensor& index,
                        const Tensor& source, const std::string& reduce,
                        bool include_self);
Tensor scatter_reduce_backward_self_cpu(const Tensor& grad, const Tensor& self,
                                        int64_t dim, const Tensor& index,
                                        const Tensor& src,
                                        const std::string& reduce,
                                        bool include_self);
Tensor scatter_reduce_backward_src_cpu(const Tensor& grad, const Tensor& self,
                                       int64_t dim, const Tensor& index,
                                       const Tensor& src,
                                       const std::string& reduce,
                                       bool include_self);
Tensor index_reduce_backward_self_cpu(const Tensor& grad, const Tensor& self,
                                      int64_t dim, const Tensor& index,
                                      const Tensor& source,
                                      const std::string& reduce,
                                      bool include_self);
Tensor index_reduce_backward_src_cpu(const Tensor& grad, const Tensor& self,
                                     int64_t dim, const Tensor& index,
                                     const Tensor& source,
                                     const std::string& reduce,
                                     bool include_self);

namespace {

template <typename input_t, typename output_t>
void fill_coo_to_csr_cpu(Tensor& result, const Tensor& input, int64_t size) {
    const Tensor input_c = input.contiguous();
    const int64_t numel = input_c.numel();
    const input_t* data_in = input_c.data_ptr<input_t>();
    output_t* data_out = result.data_ptr<output_t>();

    if (numel == 0) {
        if (result.numel() > 0) {
            std::fill_n(data_out, result.numel(), static_cast<output_t>(0));
        }
        return;
    }

    const int64_t first = static_cast<int64_t>(data_in[0]);
    for (int64_t i = 0; i <= first; ++i) {
        data_out[i] = static_cast<output_t>(0);
    }

    parallel_for(0, numel - 1, GRAIN_SIZE,
                 [&](int64_t begin, int64_t end) {
        int64_t current = static_cast<int64_t>(data_in[begin]);
        for (int64_t i = begin; i < end; ++i) {
            const int64_t next = static_cast<int64_t>(data_in[i + 1]);
            for (; current < next; ++current) {
                data_out[current + 1] = static_cast<output_t>(i + 1);
            }
        }
    });

    const int64_t last = static_cast<int64_t>(data_in[numel - 1]);
    for (int64_t i = last + 1; i < size + 1; ++i) {
        data_out[i] = static_cast<output_t>(numel);
    }
}

template <typename output_t>
void dispatch_coo_to_csr_input(Tensor& result, const Tensor& input,
                               int64_t size) {
#define TP_COO_TO_CSR_CASE(ctype, name)                                      \
    case DType::name:                                                         \
        fill_coo_to_csr_cpu<ctype, output_t>(result, input, size);            \
        return;
    switch (input.dtype()) {
        TENSORPLAY_FORALL_INT_TYPES(TP_COO_TO_CSR_CASE)
        default:
            TP_THROW(TypeError,
                     "_convert_indices_from_coo_to_csr: input must be integral");
    }
#undef TP_COO_TO_CSR_CASE
}

void check_coo_to_csr_cpu(const Tensor& input, int64_t size) {
    TP_CHECK(input.dim() <= 1,
             "_convert_indices_from_coo_to_csr: input must be a vector, got ",
             input.dim(), " dimensions");
    TP_CHECK(size >= 0,
             "_convert_indices_from_coo_to_csr: size must be non-negative, got ",
             size);
    TP_CHECK(isIntegralType(input.dtype(), false),
             "_convert_indices_from_coo_to_csr: input must be integral");
}

template <typename crow_t, typename col_t, typename output_t>
void fill_csr_to_coo_cpu(Tensor& result, const Tensor& crow_indices,
                         const Tensor& col_indices, bool transpose,
                         const std::vector<int64_t>& batch_shape) {
    const Tensor crow_c = crow_indices.contiguous();
    const Tensor col_c = col_indices.contiguous();
    const int64_t nrows = crow_c.size(-1) - 1;
    const int64_t nnz = col_c.size(-1);
    const int64_t total_nnz = col_c.numel();
    const int64_t batch_ndim = static_cast<int64_t>(batch_shape.size());
    const int64_t batch_count =
        batch_ndim == 0 ? 1 : (nnz == 0 ? 0 : total_nnz / nnz);
    const int64_t row_count = batch_count * nrows;

    output_t* result_data = result.data_ptr<output_t>();
    if (nrows == 0 || nnz == 0) {
        if (result.numel() > 0) {
            std::fill_n(result_data, result.numel(), static_cast<output_t>(0));
        }
        return;
    }

    output_t* row0 = result.select(0, transpose ? batch_ndim + 1 : batch_ndim)
                          .data_ptr<output_t>();
    output_t* row1 = result.select(0, transpose ? batch_ndim : batch_ndim + 1)
                          .data_ptr<output_t>();
    const crow_t* crow_data = crow_c.data_ptr<crow_t>();
    const col_t* col_data = col_c.data_ptr<col_t>();

    parallel_for(0, total_nnz, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t index = begin; index < end; ++index) {
            const int64_t batch = index / nnz;
            int64_t remainder = batch;
            for (int64_t dim = batch_ndim - 1; dim >= 0; --dim) {
                const int64_t extent = batch_shape[static_cast<size_t>(dim)];
                result_data[dim * total_nnz + index] =
                    static_cast<output_t>(remainder % extent);
                remainder /= extent;
            }
            if (transpose) {
                row0[index] = static_cast<output_t>(col_data[index]);
            } else {
                row1[index] = static_cast<output_t>(col_data[index]);
            }
        }
    });

    parallel_for(0, row_count, GRAIN_SIZE, [&](int64_t begin, int64_t end) {
        for (int64_t linear_row = begin; linear_row < end; ++linear_row) {
            const int64_t batch = linear_row / nrows;
            const int64_t row = linear_row % nrows;
            const int64_t base = batch * (nrows + 1);
            const int64_t start = static_cast<int64_t>(crow_data[base + row]);
            const int64_t finish =
                static_cast<int64_t>(crow_data[base + row + 1]);
            for (int64_t index = start; index < finish; ++index) {
                const int64_t flat = batch * nnz + index;
                if (transpose) {
                    row1[flat] = static_cast<output_t>(row);
                } else {
                    row0[flat] = static_cast<output_t>(row);
                }
            }
        }
    });
}

template <typename crow_t, typename output_t>
void dispatch_csr_to_coo_columns(Tensor& result, const Tensor& crow_indices,
                                const Tensor& col_indices, bool transpose,
                                const std::vector<int64_t>& batch_shape) {
#define TP_CSR_TO_COO_CASE(ctype, name)                                      \
    case DType::name:                                                         \
        fill_csr_to_coo_cpu<crow_t, ctype, output_t>(                         \
            result, crow_indices, col_indices, transpose, batch_shape);       \
        return;
    switch (col_indices.dtype()) {
        TENSORPLAY_FORALL_INT_TYPES(TP_CSR_TO_COO_CASE)
        default:
            TP_THROW(TypeError,
                     "_convert_indices_from_csr_to_coo: columns must be integral");
    }
#undef TP_CSR_TO_COO_CASE
}

template <typename output_t>
void dispatch_csr_to_coo_rows(Tensor& result, const Tensor& crow_indices,
                              const Tensor& col_indices, bool transpose,
                              const std::vector<int64_t>& batch_shape) {
#define TP_CSR_TO_COO_ROW_CASE(ctype, name)                                  \
    case DType::name:                                                         \
        dispatch_csr_to_coo_columns<ctype, output_t>(                         \
            result, crow_indices, col_indices, transpose, batch_shape);       \
        return;
    switch (crow_indices.dtype()) {
        TENSORPLAY_FORALL_INT_TYPES(TP_CSR_TO_COO_ROW_CASE)
        default:
            TP_THROW(TypeError,
                     "_convert_indices_from_csr_to_coo: row pointers must be integral");
    }
#undef TP_CSR_TO_COO_ROW_CASE
}

std::vector<int64_t> check_csr_to_coo_cpu(const Tensor& crow_indices,
                                          const Tensor& col_indices) {
    TP_CHECK(crow_indices.dim() >= 1 && col_indices.dim() >= 1,
             "_convert_indices_from_csr_to_coo: inputs must have at least one dimension");
    TP_CHECK(crow_indices.dim() == col_indices.dim(),
             "_convert_indices_from_csr_to_coo: inputs must have the same dimensionality");
    TP_CHECK(crow_indices.size(-1) >= 1,
             "_convert_indices_from_csr_to_coo: row pointer dimension must be non-empty");
    for (int64_t dim = 0; dim < crow_indices.dim() - 1; ++dim) {
        TP_CHECK(crow_indices.size(dim) == col_indices.size(dim),
                 "_convert_indices_from_csr_to_coo: batch dimensions must match");
    }
    TP_CHECK(isIntegralType(crow_indices.dtype(), false),
             "_convert_indices_from_csr_to_coo: row pointers must be integral");
    TP_CHECK(isIntegralType(col_indices.dtype(), false),
             "_convert_indices_from_csr_to_coo: columns must be integral");

    std::vector<int64_t> batch_shape;
    batch_shape.reserve(static_cast<size_t>(crow_indices.dim() - 1));
    int64_t batch_count = 1;
    for (int64_t dim = 0; dim < crow_indices.dim() - 1; ++dim) {
        const int64_t extent = crow_indices.size(dim);
        batch_shape.push_back(extent);
        batch_count *= extent;
    }
    const int64_t nrows = crow_indices.size(-1) - 1;
    const int64_t nnz = col_indices.size(-1);
    TP_CHECK(col_indices.numel() == batch_count * nnz,
             "_convert_indices_from_csr_to_coo: invalid batch layout");
    TP_CHECK(crow_indices.numel() == batch_count * (nrows + 1),
             "_convert_indices_from_csr_to_coo: invalid row pointer layout");
    return batch_shape;
}

Tensor convert_indices_from_coo_to_csr_cpu(const Tensor& input,
                                           int64_t size, bool out_int32) {
    check_coo_to_csr_cpu(input, size);
    Tensor result = Tensor::empty(
        {size + 1}, out_int32 ? DType::Int32 : DType::Int64, input.device());
    if (out_int32) {
        dispatch_coo_to_csr_input<int32_t>(result, input, size);
    } else {
        dispatch_coo_to_csr_input<int64_t>(result, input, size);
    }
    return result;
}

Tensor& _convert_indices_from_coo_to_csr_structured_cpu(
    const Tensor& input, int64_t size, bool out_int32, Tensor& out) {
    check_coo_to_csr_cpu(input, size);
    const DType dtype = out_int32 ? DType::Int32 : DType::Int64;
    TP_CHECK(out.defined() && out.dtype() == dtype,
             "_convert_indices_from_coo_to_csr: output dtype is incorrect");
    TP_CHECK(out.device() == input.device(),
             "_convert_indices_from_coo_to_csr: output device must match input");
    out.resize_({size + 1});
    const bool copy_back = !out.is_contiguous();
    Tensor target = copy_back
        ? Tensor::empty({size + 1}, dtype, input.device())
        : out;
    if (out_int32) {
        dispatch_coo_to_csr_input<int32_t>(target, input, size);
    } else {
        dispatch_coo_to_csr_input<int64_t>(target, input, size);
    }
    if (copy_back) out.copy_(target);
    return out;
}

Tensor convert_indices_from_csr_to_coo_cpu(const Tensor& crow_indices,
                                           const Tensor& col_indices,
                                           bool out_int32, bool transpose) {
    const std::vector<int64_t> batch_shape =
        check_csr_to_coo_cpu(crow_indices, col_indices);
    Tensor result = Tensor::empty(
        {col_indices.dim() + 1, col_indices.numel()},
        out_int32 ? DType::Int32 : DType::Int64, crow_indices.device());
    if (out_int32) {
        dispatch_csr_to_coo_rows<int32_t>(
            result, crow_indices, col_indices, transpose, batch_shape);
    } else {
        dispatch_csr_to_coo_rows<int64_t>(
            result, crow_indices, col_indices, transpose, batch_shape);
    }
    return result;
}

Tensor& _convert_indices_from_csr_to_coo_structured_cpu(
    const Tensor& crow_indices, const Tensor& col_indices, bool out_int32,
    bool transpose, Tensor& out) {
    const std::vector<int64_t> batch_shape =
        check_csr_to_coo_cpu(crow_indices, col_indices);
    const DType dtype = out_int32 ? DType::Int32 : DType::Int64;
    TP_CHECK(out.defined() && out.dtype() == dtype,
             "_convert_indices_from_csr_to_coo: output dtype is incorrect");
    TP_CHECK(out.device() == crow_indices.device(),
             "_convert_indices_from_csr_to_coo: output device must match input");
    const std::vector<int64_t> shape =
        {col_indices.dim() + 1, col_indices.numel()};
    out.resize_(shape);
    const bool copy_back = !out.is_contiguous();
    Tensor target = copy_back
        ? Tensor::empty(shape, dtype, crow_indices.device())
        : out;
    if (out_int32) {
        dispatch_csr_to_coo_rows<int32_t>(
            target, crow_indices, col_indices, transpose, batch_shape);
    } else {
        dispatch_csr_to_coo_rows<int64_t>(
            target, crow_indices, col_indices, transpose, batch_shape);
    }
    if (copy_back) out.copy_(target);
    return out;
}

} // anonymous namespace

TENSORPLAY_LIBRARY_IMPL(CPU, IndexingKernels) {
    m.impl("masked_fill", masked_fill_cpu);
    m.impl("masked_fill_", masked_fill__cpu);
    m.impl("masked_fill.Tensor", masked_fill_tensor_cpu);
    m.impl("masked_fill_.Tensor", masked_fill_tensor__cpu);
    m.impl("tril", tril_cpu);
    m.impl("triu", triu_cpu);
    m.impl("cumsum", cumsum_cpu);
    m.impl("cumsum_backward", cumsum_backward_cpu);
    m.impl("cumprod", cumprod_cpu);
    m.impl("logcumsumexp", logcumsumexp_cpu);
    m.impl("repeat_interleave.Tensor", repeat_interleave_indices_cpu);
    m.impl("repeat_interleave.self_int", repeat_interleave_int_cpu);
    m.impl("gather", gather_cpu);
    m.impl("scatter_add", scatter_add_cpu);
    m.impl("scatter_reduce", scatter_reduce_cpu);
    m.impl("index_reduce", index_reduce_cpu);
    m.impl("_scatter_reduce_backward_self", scatter_reduce_backward_self_cpu);
    m.impl("_scatter_reduce_backward_src", scatter_reduce_backward_src_cpu);
    m.impl("_index_reduce_backward_self", index_reduce_backward_self_cpu);
    m.impl("_index_reduce_backward_src", index_reduce_backward_src_cpu);
    m.impl("scatter.src", scatter_src_cpu);
    m.impl("scatter.value", scatter_value_cpu);
    m.impl("scatter_.src", scatter_inplace_src_cpu);
    m.impl("scatter_.value", scatter_inplace_value_cpu);
    m.impl("scatter_add_", scatter_add_inplace_cpu);
    m.impl("index_select", index_select_cpu);
    m.impl("index_add", index_add_cpu);
    m.impl("index_add_", index_add__cpu);
    m.impl("index_copy", index_copy_cpu);
    m.impl("index_copy_", index_copy__cpu);
    m.impl("index_fill.Tensor", index_fill_tensor_cpu);
    m.impl("index_fill.Scalar", index_fill_scalar_cpu);
    m.impl("index_fill_.Tensor", index_fill_tensor__cpu);
    m.impl("index_fill_.Scalar", index_fill_scalar__cpu);
    m.impl("nonzero", nonzero_cpu);
    m.impl("unique", unique_cpu);
    m.impl("_unique", _unique_cpu);
    m.impl("_unique2", _unique2_cpu);
    m.impl("unique_dim", unique_dim_cpu);
    m.impl("unique_dim_consecutive", unique_dim_consecutive_cpu);
    m.impl("unique_consecutive", unique_consecutive_cpu);
    m.impl("sort", sort_cpu);
    m.impl("argsort", argsort_cpu);
    m.impl("searchsorted.Tensor", searchsorted_cpu);
    m.impl("searchsorted.Tensor_out", searchsorted_out_cpu);
    m.impl("searchsorted.Scalar", searchsorted_scalar_cpu);
    m.impl("searchsorted.Scalar_out", searchsorted_scalar_out_cpu);
    m.impl("bucketize.Tensor", bucketize_cpu);
    m.impl("bucketize.Tensor_out", bucketize_out_cpu);
    m.impl("bucketize.Scalar", bucketize_scalar_cpu);
    m.impl("bucketize.Scalar_out", bucketize_scalar_out_cpu);
    m.impl("_convert_indices_from_coo_to_csr", convert_indices_from_coo_to_csr_cpu);
    m.impl("_convert_indices_from_coo_to_csr.out",
           _convert_indices_from_coo_to_csr_structured_cpu);
    m.impl("_convert_indices_from_csr_to_coo", convert_indices_from_csr_to_coo_cpu);
    m.impl("_convert_indices_from_csr_to_coo.out",
           _convert_indices_from_csr_to_coo_structured_cpu);
    m.impl("bincount", bincount_cpu);
    m.impl("take", take_cpu);
    m.impl("masked_scatter", masked_scatter_cpu);
}


// ---------------------------------------------------------------------------
// Reduction modes are sum, product, mean, minimum, and maximum. With
// include_self=false only indexed slices are reset to the reduction identity;
// untouched positions keep their original values.
//
// Accumulation is deliberately serial: duplicate indices are the point of
// this op, so a data-parallel RMW over flats would race on collisions (the
// same reason bincount above is serial).
// ---------------------------------------------------------------------------

namespace {

enum class SrReduce { Sum, Prod, Mean, AMin, AMax };

SrReduce parse_sr_reduce(const std::string& r) {
    if (r == "sum") return SrReduce::Sum;
    if (r == "prod") return SrReduce::Prod;
    if (r == "mean") return SrReduce::Mean;
    if (r == "amin") return SrReduce::AMin;
    if (r == "amax") return SrReduce::AMax;
    TP_THROW(ValueError,
             "reduce argument must be one of 'sum', 'prod', 'mean', 'amin', "
             "'amax' but got: " + r);
}

template <typename T>
inline T sr_identity(SrReduce op) {
    switch (op) {
        case SrReduce::Sum:
        case SrReduce::Mean: return static_cast<T>(0);
        case SrReduce::Prod: return static_cast<T>(1);
        case SrReduce::AMin: return std::numeric_limits<T>::has_infinity
                                    ? std::numeric_limits<T>::infinity()
                                    : std::numeric_limits<T>::max();
        case SrReduce::AMax: return std::numeric_limits<T>::has_infinity
                                    ? -std::numeric_limits<T>::infinity()
                                    : std::numeric_limits<T>::lowest();
    }
    return static_cast<T>(0);  // unreachable
}

template <typename T>
inline T sr_floor_div(T v, T c) {
    T q = v / c;
    if ((v % c) != 0 && ((v < 0) != (c < 0))) --q;
    return q;
}

template <typename T>
inline void sr_mean_divide(T* d, const int64_t* cp, int64_t n) {
    parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            const int64_t c = cp[i] == 0 ? 1 : cp[i];
            if constexpr (std::is_floating_point_v<T>) {
                d[i] /= static_cast<T>(c);
            } else if constexpr (std::is_integral_v<T> &&
                                 !std::is_same_v<T, bool>) {
                d[i] = sr_floor_div(d[i], static_cast<T>(c));
            } else {
                // Half / BFloat16
                d[i] = static_cast<T>(static_cast<float>(d[i]) /
                                      static_cast<float>(c));
            }
        }
    });
}

inline Tensor sr_where(const Tensor& cond, const Tensor& a, const Tensor& b) {
    return Tensor::where(cond, a, b);
}

// One row of the scatter fold: every position along the scatter axis lands on
// this row's slots, and positions are folded in their written order so
// duplicate indices reproduce the serial result.  The flat form serves the
// walk whose inner width and destination width are both one -- the common
// scatter along the trailing dimension -- where the general address arithmetic
// degenerates into a plain slot number.
template <typename T, SrReduce OP, bool Flat>
inline void sr_fold_row(const int64_t* ip_row, const T* vp_row, T* d_row,
                        int64_t* cp_row, int64_t idx_dim_size,
                        int64_t idx_inner, int64_t self_inner) {
    if constexpr (Flat) {
        for (int64_t t = 0; t < idx_dim_size; ++t) {
            const int64_t dst = ip_row[t];
            if constexpr (OP == SrReduce::Sum || OP == SrReduce::Mean) {
                d_row[dst] = d_row[dst] + vp_row[t];
            } else if constexpr (OP == SrReduce::Prod) {
                d_row[dst] = d_row[dst] * vp_row[t];
            } else if constexpr (OP == SrReduce::AMin) {
                const T v = vp_row[t];
                const T cur = d_row[dst];
                d_row[dst] = (std::isnan(cur) || cur < v) ? cur : v;
            } else {
                const T v = vp_row[t];
                const T cur = d_row[dst];
                d_row[dst] = (std::isnan(cur) || cur > v) ? cur : v;
            }
            if constexpr (OP == SrReduce::Mean) cp_row[dst] += 1;
        }
        return;
    }
    for (int64_t t = 0; t < idx_dim_size; ++t)
        for (int64_t j = 0; j < idx_inner; ++j) {
            const int64_t dst = ip_row[t * idx_inner + j] * self_inner + j;
            if constexpr (OP == SrReduce::Sum || OP == SrReduce::Mean) {
                d_row[dst] = d_row[dst] + vp_row[t * idx_inner + j];
            } else if constexpr (OP == SrReduce::Prod) {
                d_row[dst] = d_row[dst] * vp_row[t * idx_inner + j];
            } else if constexpr (OP == SrReduce::AMin) {
                const T v = vp_row[t * idx_inner + j];
                const T cur = d_row[dst];
                d_row[dst] = (std::isnan(cur) || cur < v) ? cur : v;
            } else {
                const T v = vp_row[t * idx_inner + j];
                const T cur = d_row[dst];
                d_row[dst] = (std::isnan(cur) || cur > v) ? cur : v;
            }
            if constexpr (OP == SrReduce::Mean) cp_row[dst] += 1;
        }
}

// The rows of one task, each folded with the reduction the call asked for.
template <typename T, bool Flat>
inline void sr_fold_rows(SrReduce op, const int64_t* ip, const T* vp, T* d,
                         int64_t* cp, int64_t gb, int64_t ge, int64_t idx_span,
                         int64_t idx_dim_size, int64_t idx_inner,
                         int64_t self_dim_size, int64_t self_inner) {
    for (int64_t oo = gb; oo < ge; ++oo) {
        const int64_t* ip_row = ip + oo * idx_span;
        const T* vp_row = vp + oo * idx_span;
        T* d_row = d + oo * self_dim_size * self_inner;
        int64_t* cp_row =
            cp != nullptr ? cp + oo * self_dim_size * self_inner : nullptr;
        switch (op) {
            case SrReduce::Sum:
                sr_fold_row<T, SrReduce::Sum, Flat>(ip_row, vp_row, d_row,
                                                    cp_row, idx_dim_size,
                                                    idx_inner, self_inner);
                break;
            case SrReduce::Prod:
                sr_fold_row<T, SrReduce::Prod, Flat>(ip_row, vp_row, d_row,
                                                     cp_row, idx_dim_size,
                                                     idx_inner, self_inner);
                break;
            case SrReduce::Mean:
                sr_fold_row<T, SrReduce::Mean, Flat>(ip_row, vp_row, d_row,
                                                     cp_row, idx_dim_size,
                                                     idx_inner, self_inner);
                break;
            case SrReduce::AMin:
                sr_fold_row<T, SrReduce::AMin, Flat>(ip_row, vp_row, d_row,
                                                     cp_row, idx_dim_size,
                                                     idx_inner, self_inner);
                break;
            case SrReduce::AMax:
                sr_fold_row<T, SrReduce::AMax, Flat>(ip_row, vp_row, d_row,
                                                     cp_row, idx_dim_size,
                                                     idx_inner, self_inner);
                break;
        }
    }
}

} // anonymous namespace

// Shared forward body for scatter_reduce/index_reduce (identical indexing).
Tensor sr_reduce_forward(const Tensor& self, int64_t dim, const Tensor& index,
                         const Tensor& src_in, const std::string& reduce,
                         bool include_self) {
    const SrReduce op = parse_sr_reduce(reduce);
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    if (index.dim() != nd) {
        TP_THROW(IndexError,
                 "index must have the same number of dimensions as self");
    }
    if (index.numel() != 0 && index.dtype() != DType::Int32 &&
        index.dtype() != DType::Int64) {
        TP_THROW(TypeError,
                 "scatter_reduce(): Expected dtype int32/int64 for index");
    }
    if (src_in.dtype() != self.dtype()) {
        TP_THROW(TypeError,
                 "scatter_reduce(): Expected self.dtype to be equal to src.dtype");
    }
    if (index.device() != self.device() || src_in.device() != self.device()) {
        TP_THROW(DeviceMismatchError,
                 "scatter_reduce: self, index, and src must be on the same device");
    }
    if (index.numel() == 0) return detail::contiguous_clone(self);
    std::vector<int64_t> idx_shape(
        static_cast<std::vector<int64_t>>(index.shape()));
    Tensor src_b;
    if (src_in.dim() == 0) {
        if (nd != 1 || index.size(0) != 1) {
            TP_THROW(RuntimeError,
                     "src/source shape must match the index shape");
        }
        src_b = src_in.expand(idx_shape).contiguous();
    } else {
        if (src_in.dim() != nd) {
            TP_THROW(IndexError,
                     "src/source must have the same number of dimensions as index");
        }
        for (int64_t i = 0; i < nd; ++i) {
            if (i != dim && index.size(i) > self.size(i)) {
                TP_THROW(RuntimeError,
                         "index shape must not exceed self shape outside the reduced dimension");
            }
            if (index.size(i) > src_in.size(i)) {
                TP_THROW(RuntimeError,
                         "index shape must not exceed source shape");
            }
        }
        if (src_in.sizes() == index.sizes() && src_in.is_contiguous()) {
            src_b = src_in;
        } else {
            Tensor src_view = src_in;
            for (int64_t i = 0; i < nd; ++i) {
                if (src_view.size(i) > idx_shape[static_cast<size_t>(i)]) {
                    src_view = src_view.narrow(
                        i, 0, idx_shape[static_cast<size_t>(i)]);
                }
            }
            src_b = src_view.contiguous();
        }
    }

    const int64_t idx_inner = [&] {
        int64_t v = 1;
        for (int64_t i = dim + 1; i < nd; ++i) v *= index.size(i);
        return v;
    }();
    const int64_t idx_dim_size = index.size(dim);
    const int64_t total_idx = index.numel();
    const int64_t self_dim_size = self.size(dim);
    const int64_t idx_span = idx_dim_size * idx_inner;
    const int64_t idx_outer = idx_span > 0 ? total_idx / idx_span : 0;
    const int64_t self_inner = [&] {
        int64_t v = 1;
        for (int64_t i = dim + 1; i < nd; ++i) v *= self.size(i);
        return v;
    }();

    if (idx_inner > 1 && is_broadcast_inner_index(index, dim)) {
        Tensor idx_owner;
        const int64_t* ip =
            prepare_broadcast_inner_index_cpu(index, dim, idx_owner);
        const int64_t total_picks = idx_outer * idx_dim_size;
        for (int64_t i = 0; i < total_picks; ++i) {
            const int64_t v = ip[i];
            if (v < 0 || v >= self_dim_size) {
                TP_THROW(IndexError, "index ", v,
                         " is out of bounds for dimension ", dim,
                         " with size ", self_dim_size);
            }
        }
        Tensor result = detail::contiguous_clone(self);
        Tensor count;
        int64_t* cp = nullptr;
        if (op == SrReduce::Mean) {
            count = Tensor::full(static_cast<std::vector<int64_t>>(self.shape()),
                                 include_self ? 1 : 0, DType::Int64,
                                 self.device());
            cp = count.data_ptr<int64_t>();
        }
#define TP_SR_BI_CASE(ctype, name)                                              \
    case DType::name: {                                                         \
        ctype* d = result.data_ptr<ctype>();                                    \
        const ctype* vp = src_b.data_ptr<ctype>();                              \
        const ctype init_v = sr_identity<ctype>(op);                            \
        auto run_chunk = [&](int64_t oo, int64_t t0, int64_t t1) {              \
            const int64_t* ip_row = ip + oo * idx_dim_size;                     \
            const ctype* vp_row = vp + oo * idx_span;                           \
            ctype* d_row = d + oo * self_dim_size * self_inner;                 \
            int64_t* cp_row =                                                   \
                cp != nullptr ? cp + oo * self_dim_size * self_inner : nullptr; \
            const int64_t len = t1 - t0;                                        \
            if (!include_self) {                                                \
                for (int64_t t = 0; t < idx_dim_size; ++t) {                    \
                    ctype* TP_RESTRICT dst = d_row + ip_row[t] * self_inner + t0; \
                    for (int64_t j = 0; j < len; ++j) dst[j] = init_v;          \
                }                                                               \
            }                                                                   \
            for (int64_t t = 0; t < idx_dim_size; ++t) {                        \
                const int64_t pick = ip_row[t];                                 \
                ctype* TP_RESTRICT dst = d_row + pick * self_inner + t0;       \
                const ctype* TP_RESTRICT src_p = vp_row + t * idx_inner + t0;  \
                if (op == SrReduce::Mean) {                                     \
                    int64_t* TP_RESTRICT cdst = cp_row + pick * self_inner + t0; \
                    for (int64_t j = 0; j < len; ++j) {                         \
                        dst[j] = dst[j] + src_p[j];                             \
                        cdst[j] += 1;                                           \
                    }                                                           \
                } else if (op == SrReduce::Sum) {                               \
                    for (int64_t j = 0; j < len; ++j) dst[j] = dst[j] + src_p[j]; \
                } else if (op == SrReduce::Prod) {                              \
                    for (int64_t j = 0; j < len; ++j) dst[j] = dst[j] * src_p[j]; \
                } else if (op == SrReduce::AMin) {                              \
                    for (int64_t j = 0; j < len; ++j) {                         \
                        const ctype cur = dst[j];                               \
                        const ctype v = src_p[j];                               \
                        dst[j] = (std::isnan(cur) || cur < v) ? cur : v;        \
                    }                                                           \
                } else {                                                        \
                    for (int64_t j = 0; j < len; ++j) {                         \
                        const ctype cur = dst[j];                               \
                        const ctype v = src_p[j];                               \
                        dst[j] = (std::isnan(cur) || cur > v) ? cur : v;        \
                    }                                                           \
                }                                                               \
            }                                                                   \
        };                                                                      \
        if (total_idx < 131072) {                                               \
            for (int64_t oo = 0; oo < idx_outer; ++oo) {                        \
                run_chunk(oo, 0, idx_inner);                                    \
            }                                                                   \
        } else {                                                                \
            const int64_t lanes =                                               \
                std::max<int64_t>(1, 64 / static_cast<int64_t>(sizeof(ctype))); \
            const int64_t max_chunks = std::max<int64_t>(1, idx_inner / lanes); \
            const int64_t nthreads =                                            \
                std::max<int64_t>(1, static_cast<int64_t>(get_num_threads()));  \
            const int64_t nchunk_t = std::min<int64_t>(max_chunks, nthreads);   \
            const int64_t raw_run = (idx_inner + nchunk_t - 1) / nchunk_t;      \
            const int64_t run_t = (nchunk_t > 1)                                \
                ? (((raw_run + lanes - 1) / lanes) * lanes)                     \
                : idx_inner;                                                    \
            const int64_t actual_chunks = (idx_inner + run_t - 1) / run_t;      \
            parallel_for(0, idx_outer * actual_chunks, 1,                       \
                         [&](int64_t begin, int64_t end) {                      \
                for (int64_t task = begin; task < end; ++task) {                \
                    const int64_t oo = task / actual_chunks;                    \
                    const int64_t t0 = (task - oo * actual_chunks) * run_t;     \
                    const int64_t t1 = std::min(t0 + run_t, idx_inner);         \
                    run_chunk(oo, t0, t1);                                      \
                }                                                               \
            });                                                                 \
        }                                                                       \
        if (op == SrReduce::Mean) {                                             \
            sr_mean_divide<ctype>(d, cp, result.numel());                       \
        }                                                                       \
        break;                                                                  \
    }
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_SR_BI_CASE)
            default:
                TP_THROW(TypeError, "scatter_reduce: unsupported dtype");
        }
#undef TP_SR_BI_CASE
        return result;
    }

    Tensor idx_c = (index.dtype() == DType::Int64)
                       ? index.contiguous()
                       : index.to(DType::Int64).contiguous();

    {
        const int64_t* ip0 = idx_c.data_ptr<int64_t>();
        parallel_for(0, total_idx, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                const int64_t v = ip0[i];
                if (v < 0 || v >= self_dim_size) {
                    TP_THROW(IndexError, "index ", v,
                             " is out of bounds for dimension ", dim,
                             " with size ", self_dim_size);
                }
            }
        });
    }
    const int64_t sr_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(idx_span, 1));

    Tensor result = detail::contiguous_clone(self);
    if (!include_self && total_idx > 0 && result.numel() > 0) {
        // Reset indexed slices to the operation identity. These writes are
        // idempotent, so their flat traversal order does not matter.
#define TP_SR_INIT_CASE(ctype, name)                                         \
    case DType::name: {                                                      \
        ctype* d = result.data_ptr<ctype>();                                 \
        const int64_t* ip = idx_c.data_ptr<int64_t>();                       \
        const ctype init_v = sr_identity<ctype>(op);                         \
        parallel_for(0, idx_outer, sr_grain, [&](int64_t gb, int64_t ge) {   \
            for (int64_t oo = gb; oo < ge; ++oo) {                           \
                const int64_t* ip_row = ip + oo * idx_span;                  \
                ctype* d_row = d + oo * self_dim_size * self_inner;          \
                for (int64_t t = 0; t < idx_dim_size; ++t)                   \
                    for (int64_t j = 0; j < idx_inner; ++j)                  \
                        d_row[ip_row[t * idx_inner + j] * self_inner + j] =  \
                            init_v;                                          \
            }                                                                \
        });                                                                  \
        break;                                                               \
    }
        switch (self.dtype()) {
            TENSORPLAY_FORALL_SCALAR_TYPES(TP_SR_INIT_CASE)
            default:
                TP_THROW(TypeError, "scatter_reduce: unsupported dtype");
        }
#undef TP_SR_INIT_CASE
    }

    // count.scatter_add_(dim, index, ones_like(src)).
    Tensor count;
    int64_t* cp = nullptr;
    if (op == SrReduce::Mean) {
        count = Tensor::full(static_cast<std::vector<int64_t>>(self.shape()),
                             include_self ? 1 : 0, DType::Int64,
                             self.device());
        cp = count.data_ptr<int64_t>();
    }

    // A scatter along the trailing dimension of a packed block folds one slot
    // per position; the walk then needs no width arithmetic at all.
    const bool flat_rows = (idx_inner == 1 && self_inner == 1);

#define TP_SR_CASE(ctype, name)                                                \
    case DType::name: {                                                        \
        ctype* d = result.data_ptr<ctype>();                                   \
        const int64_t* ip = idx_c.data_ptr<int64_t>();                         \
        const ctype* vp = src_b.data_ptr<ctype>();                             \
        if (flat_rows) {                                                       \
            parallel_for(0, idx_outer, sr_grain, [&](int64_t gb, int64_t ge) { \
                sr_fold_rows<ctype, true>(op, ip, vp, d, cp, gb, ge,           \
                                          idx_span, idx_dim_size, idx_inner,   \
                                          self_dim_size, self_inner);          \
            });                                                                \
        } else {                                                               \
            parallel_for(0, idx_outer, sr_grain, [&](int64_t gb, int64_t ge) { \
                sr_fold_rows<ctype, false>(op, ip, vp, d, cp, gb, ge,          \
                                           idx_span, idx_dim_size, idx_inner,  \
                                           self_dim_size, self_inner);         \
            });                                                                \
        }                                                                      \
        if (op == SrReduce::Mean) {                                            \
            sr_mean_divide<ctype>(d, cp, result.numel());                      \
        }                                                                      \
        break;                                                                 \
    }

    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_SR_CASE)
        default:
            TP_THROW(TypeError, "scatter_reduce: unsupported dtype");
    }
#undef TP_SR_CASE

    return result;
}

Tensor scatter_reduce_cpu(const Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src, const std::string& reduce,
                          bool include_self) {
    return sr_reduce_forward(self, dim, index, src, reduce, include_self);
}

Tensor index_reduce_cpu(const Tensor& self, int64_t dim, const Tensor& index,
                        const Tensor& source, const std::string& reduce,
                        bool include_self) {
    // unlike scatter_reduce this variant takes a 1-D index, a source of
    // self's rank (equal sizes except dim == index.numel()), and rejects
    // 'sum'.
    if (reduce != "prod" && reduce != "mean" && reduce != "amax" &&
        reduce != "amin") {
        TP_THROW(ValueError,
                 "index_reduce(): Expected reduce to be one of prod, mean, "
                 "amax or amin but got ",
                 reduce);
    }
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    if (nd == 0) {
        TP_THROW(RuntimeError,
                 "index_reduce(): dimension not supported for scalar tensors");
    }
    if (source.dim() != nd) {
        TP_THROW(IndexError,
                 "index_reduce(): Index is supposed to be a vector");
    }
    if (index.dim() > 1) {
        TP_THROW(IndexError,
                 "index_reduce(): Index is supposed to be a vector, but got dim: ",
                 index.dim());
    }
    if (index.dtype() != DType::Int32 && index.dtype() != DType::Int64) {
        TP_THROW(TypeError,
                 "index_reduce(): Expected dtype int32/int64 for index");
    }
    if (source.dtype() != self.dtype()) {
        TP_THROW(TypeError,
                 "index_reduce(): Expected self.dtype to be equal to source.dtype");
    }
    if (index.device() != self.device() || source.device() != self.device()) {
        TP_THROW(DeviceMismatchError,
                 "index_reduce: self, index, and source must be on the same device");
    }
    for (int64_t i = 0; i < nd; ++i) {
        if (i == dim) continue;
        if (source.size(i) != self.size(i)) {
            TP_THROW(IndexError,
                     "index_reduce(): Expected source and self to have the "
                     "same size at dimension ", i);
        }
    }
    Tensor idx_c = (index.dtype() == DType::Int64)
                       ? index.contiguous()
                       : index.to(DType::Int64).contiguous();
    Tensor src_c = source.contiguous();
    const int64_t K = idx_c.numel();
    if (src_c.size(dim) != K) {
        TP_THROW(IndexError,
                 "index_reduce(): Number of indices (", K,
                 ") should be equal to source.size(dim): (", src_c.size(dim),
                 "),");
    }
    const int64_t* ip = idx_c.data_ptr<int64_t>();
    const int64_t self_dim_size = self.size(dim);
    for (int64_t j = 0; j < K; ++j) {
        if (ip[j] < 0 || ip[j] >= self_dim_size) {
            TP_THROW(IndexError, "index ", ip[j],
                     " is out of bounds for dimension ", dim,
                     " with size ", self_dim_size);
        }
    }

    const SrReduce op = parse_sr_reduce(reduce);
    int64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= self.size(i);
    int64_t self_inner = 1;
    for (int64_t i = dim + 1; i < nd; ++i) self_inner *= self.size(i);

    Tensor result = detail::contiguous_clone(self);
    Tensor count;
    int64_t* cp = nullptr;
    if (reduce == "mean") {
        count = Tensor::full(
            static_cast<std::vector<int64_t>>(self.shape()),
            include_self ? 1 : 0, DType::Int64, self.device());
        cp = count.data_ptr<int64_t>();
    }
#define TP_IR_CASE(ctype, name)                                                \
    case DType::name: {                                                        \
        ctype* d = result.data_ptr<ctype>();                                   \
        const ctype* sp = src_c.data_ptr<ctype>();                             \
        const ctype init_v = sr_identity<ctype>(op);                           \
        if (!include_self && K > 0 && result.numel() > 0) {                    \
            /* index_fill_(dim, index, identity): whole rows reset */          \
            for (int64_t oo = 0; oo < outer; ++oo) {                           \
                for (int64_t j = 0; j < K; ++j) {                              \
                    ctype* row = d + (oo * self_dim_size + ip[j]) * self_inner;\
                    for (int64_t t = 0; t < self_inner; ++t) row[t] = init_v;  \
                }                                                              \
            }                                                                  \
        }                                                                      \
        /* serial: duplicate destinations are the point of this op */           \
        for (int64_t oo = 0; oo < outer; ++oo) {                               \
            for (int64_t j = 0; j < K; ++j) {                                  \
                const int64_t dst_row = (oo * self_dim_size + ip[j]) * self_inner; \
                const int64_t src_row = (oo * K + j) * self_inner;             \
                if (cp != nullptr) {                                           \
                    int64_t* crow = cp + dst_row;                              \
                    for (int64_t t = 0; t < self_inner; ++t) crow[t] += 1;      \
                }                                                              \
                for (int64_t t = 0; t < self_inner; ++t) {                      \
                    const ctype v = sp[src_row + t];                            \
                    const ctype cur = d[dst_row + t];                           \
                    switch (op) {                                               \
                        case SrReduce::Prod:                                    \
                            d[dst_row + t] = cur * v;                           \
                            break;                                              \
                        case SrReduce::AMin:                                    \
                            d[dst_row + t] =                                    \
                                (std::isnan(cur) || cur < v) ? cur : v;         \
                            break;                                              \
                        case SrReduce::AMax:                                    \
                            d[dst_row + t] =                                    \
                                (std::isnan(cur) || cur > v) ? cur : v;         \
                            break;                                              \
                        default:                                                \
                            d[dst_row + t] = cur + v;                           \
                            break;                                              \
                    }                                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        if (cp != nullptr) {                                                    \
            sr_mean_divide<ctype>(d, cp, result.numel());                        \
        }                                                                       \
        break;                                                                  \
    }
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES(TP_IR_CASE)
        default:
            TP_THROW(TypeError, "index_reduce: unsupported dtype");
    }
#undef TP_IR_CASE
    return result;
}


namespace {

// Re-run the forward to obtain `result` inside backward helpers.
Tensor sr_result_for_backward(const Tensor& self, int64_t dim,
                              const Tensor& index, const Tensor& src,
                              const std::string& reduce, bool include_self) {
    return sr_reduce_forward(self, dim, index, src, reduce, include_self);
}

} // anonymous namespace

Tensor scatter_reduce_backward_self_cpu(const Tensor& grad, const Tensor& self,
                                        int64_t dim, const Tensor& index,
                                        const Tensor& src,
                                        const std::string& reduce,
                                        bool include_self) {
    const SrReduce op = parse_sr_reduce(reduce);
    if (op == SrReduce::Sum) {
        // The input gradient starts as a copy of the incoming gradient.
        if (!include_self) return grad.scatter(dim, index, Scalar(0));
        return grad;
    }
    if (op == SrReduce::Mean) {
        Tensor N = include_self ? Tensor::ones_like(grad, grad.dtype(), grad.device())
                                : Tensor::zeros_like(grad, grad.dtype(), grad.device());
        N = N.scatter_add(dim, index,
                          Tensor::ones_like(src, src.dtype(), src.device()));
        N = N.masked_fill(N.eq(0), 1.0);
        Tensor gself = grad.div(N);
        if (!include_self) gself = gself.scatter(dim, index, 0.0);
        return gself;
    }
    if (op == SrReduce::AMin || op == SrReduce::AMax) {
        Tensor result = sr_result_for_backward(self, dim, index, src, reduce,
                                               include_self);
        Tensor value = result.gather(dim, index);
        Tensor self_is_result = self.eq(result).to(self.dtype());
        Tensor src_is_result = src.eq(value).to(self.dtype());
        Tensor n_dist = self_is_result.scatter_add(dim, index, src_is_result);
        Tensor distributed = grad.div(n_dist);
        Tensor out = self_is_result.mul(distributed);
        if (!include_self) out = out.scatter(dim, index, Scalar(0.0));
        return out;
    }
    // prod
    Tensor masked_self = self.masked_fill(self.eq(0), 1.0);
    Tensor masked_result = sr_reduce_forward(masked_self, dim, index, src,
                                             reduce, include_self);
    Tensor gself = grad.mul(masked_result).div(masked_self);
    if (!include_self) gself = gself.scatter(dim, index, 0.0);
    return gself;
}

Tensor scatter_reduce_backward_src_cpu(const Tensor& grad, const Tensor& self,
                                       int64_t dim, const Tensor& index,
                                       const Tensor& src,
                                       const std::string& reduce,
                                       bool include_self) {
    const SrReduce op = parse_sr_reduce(reduce);
    if (op == SrReduce::Sum) return grad.gather(dim, index);
    if (op == SrReduce::Mean) {
        Tensor N = include_self ? Tensor::ones_like(grad, grad.dtype(), grad.device())
                                : Tensor::zeros_like(grad, grad.dtype(), grad.device());
        N = N.scatter_add(dim, index,
                          Tensor::ones_like(src, src.dtype(), src.device()));
        N = N.masked_fill(N.eq(0), 1.0);
        return grad.gather(dim, index).div(N.gather(dim, index));
    }
    if (op == SrReduce::AMin || op == SrReduce::AMax) {
        const int64_t nd = self.dim();
        const int64_t wdim = wrap_dim(dim, nd);
        if ((self.dtype() == DType::Float32 || self.dtype() == DType::Float64) &&
            src.dtype() == self.dtype() && grad.dtype() == self.dtype() &&
            index.dim() == nd && src.dim() == nd && grad.dim() == nd &&
            src.sizes() == index.sizes() && grad.sizes() == self.sizes() &&
            index.numel() > 0 && self.numel() > 0 &&
            (index.dtype() == DType::Int32 || index.dtype() == DType::Int64) &&
            is_broadcast_inner_index(index, wdim)) {
            Tensor idx_owner;
            const int64_t* ip =
                prepare_broadcast_inner_index_cpu(index, wdim, idx_owner);
            Tensor self_c = self.contiguous();
            Tensor src_c = src.contiguous();
            Tensor grad_c = grad.contiguous();
            Tensor out = Tensor::empty(
                static_cast<std::vector<int64_t>>(src_c.shape()),
                self.dtype(), self.device());
            int64_t idx_outer = 1;
            for (int64_t i = 0; i < wdim; ++i) idx_outer *= index.size(i);
            int64_t idx_inner = 1;
            for (int64_t i = wdim + 1; i < nd; ++i) idx_inner *= index.size(i);
            int64_t self_inner = 1;
            for (int64_t i = wdim + 1; i < nd; ++i) self_inner *= self.size(i);
            const int64_t idx_dim_size = index.size(wdim);
            const int64_t self_dim_size = self.size(wdim);
            const int64_t idx_span = idx_dim_size * idx_inner;
            const int64_t self_span = self_dim_size * self_inner;
            const int64_t total_picks = idx_outer * idx_dim_size;
            for (int64_t i = 0; i < total_picks; ++i) {
                if (ip[i] < 0 || ip[i] >= self_dim_size) {
                    TP_THROW(IndexError, "index ", ip[i],
                             " is out of bounds for dimension ", wdim,
                             " with size ", self_dim_size);
                }
            }

            auto fused_run = [&](auto tag) {
                using T = typename decltype(tag)::type;
                const T* sp0 = self_c.data_ptr<T>();
                const T* vp0 = src_c.data_ptr<T>();
                const T* gp0 = grad_c.data_ptr<T>();
                T* op0 = out.data_ptr<T>();
                const T init_v = sr_identity<T>(op);
                std::vector<T> res_buf(static_cast<size_t>(self_span));
                std::vector<int64_t> cnt_buf(static_cast<size_t>(self_span));
                std::vector<T> dist_buf(static_cast<size_t>(self_span));
                for (int64_t oo = 0; oo < idx_outer; ++oo) {
                    const int64_t* ip_row = ip + oo * idx_dim_size;
                    const T* s_row = sp0 + oo * self_span;
                    const T* v_row = vp0 + oo * idx_span;
                    const T* g_row = gp0 + oo * self_span;
                    T* o_row = op0 + oo * idx_span;
                    std::memcpy(res_buf.data(), s_row,
                                static_cast<size_t>(self_span) * sizeof(T));
                    if (!include_self) {
                        for (int64_t t = 0; t < idx_dim_size; ++t) {
                            T* dst = res_buf.data() + ip_row[t] * self_inner;
                            for (int64_t j = 0; j < idx_inner; ++j) dst[j] = init_v;
                        }
                    }
                    if (op == SrReduce::AMax) {
                        for (int64_t t = 0; t < idx_dim_size; ++t) {
                            T* TP_RESTRICT dst = res_buf.data() + ip_row[t] * self_inner;
                            const T* TP_RESTRICT src_p = v_row + t * idx_inner;
                            for (int64_t j = 0; j < idx_inner; ++j) {
                                const T cur = dst[j];
                                const T v = src_p[j];
                                dst[j] = (std::isnan(cur) || cur > v) ? cur : v;
                            }
                        }
                    } else {
                        for (int64_t t = 0; t < idx_dim_size; ++t) {
                            T* TP_RESTRICT dst = res_buf.data() + ip_row[t] * self_inner;
                            const T* TP_RESTRICT src_p = v_row + t * idx_inner;
                            for (int64_t j = 0; j < idx_inner; ++j) {
                                const T cur = dst[j];
                                const T v = src_p[j];
                                dst[j] = (std::isnan(cur) || cur < v) ? cur : v;
                            }
                        }
                    }
                    for (int64_t k = 0; k < self_span; ++k) {
                        cnt_buf[static_cast<size_t>(k)] =
                            (s_row[k] == res_buf[static_cast<size_t>(k)]) ? 1 : 0;
                    }
                    for (int64_t t = 0; t < idx_dim_size; ++t) {
                        const int64_t off = ip_row[t] * self_inner;
                        const T* TP_RESTRICT res_p = res_buf.data() + off;
                        int64_t* TP_RESTRICT cnt_p = cnt_buf.data() + off;
                        const T* TP_RESTRICT src_p = v_row + t * idx_inner;
                        for (int64_t j = 0; j < idx_inner; ++j) {
                            if (src_p[j] == res_p[j]) cnt_p[j] += 1;
                        }
                    }
                    for (int64_t k = 0; k < self_span; ++k) {
                        dist_buf[static_cast<size_t>(k)] =
                            g_row[k] / static_cast<T>(cnt_buf[static_cast<size_t>(k)]);
                    }
                    for (int64_t t = 0; t < idx_dim_size; ++t) {
                        const int64_t off = ip_row[t] * self_inner;
                        const T* TP_RESTRICT res_p = res_buf.data() + off;
                        const T* TP_RESTRICT dist_p = dist_buf.data() + off;
                        const T* TP_RESTRICT src_p = v_row + t * idx_inner;
                        T* TP_RESTRICT out_p = o_row + t * idx_inner;
                        for (int64_t j = 0; j < idx_inner; ++j) {
                            out_p[j] = (src_p[j] == res_p[j] ? T(1) : T(0)) * dist_p[j];
                        }
                    }
                }
            };
            if (self.dtype() == DType::Float32) {
                struct TagF32 { using type = float; };
                fused_run(TagF32{});
            } else {
                struct TagF64 { using type = double; };
                fused_run(TagF64{});
            }
            return out;
        }
        Tensor result = sr_result_for_backward(self, dim, index, src, reduce,
                                               include_self);
        Tensor value = result.gather(dim, index);
        Tensor self_is_result = self.eq(result).to(self.dtype());
        Tensor src_is_result = src.eq(value).to(self.dtype());
        Tensor n_dist = self_is_result.scatter_add(dim, index, src_is_result);
        Tensor distributed = grad.div(n_dist);
        Tensor out = src_is_result.mul(distributed.gather(dim, index));
        // Excluding self only changes the input gradient; source gradients
        // still receive the accumulated contribution.
        return out;
    }
    Tensor masked_self = self.masked_fill(self.eq(0), 1.0);
    Tensor masked_self_result = sr_reduce_forward(masked_self, dim, index, src,
                                                  reduce, include_self);
    Tensor src_zero = src.eq(0);
    Tensor num_zeros = Tensor::zeros_like(self, self.dtype(), self.device())
                           .scatter_add(dim, index,
                                        src_zero.to(self.dtype()))
                           .gather(dim, index);
    Tensor single_zero = src_zero.bitwise_and(num_zeros.eq(1));
    Tensor masked_src = src.masked_fill(single_zero, 1.0);
    Tensor masked_src_result = sr_reduce_forward(self, dim, index, masked_src,
                                                 reduce, include_self);
    Tensor result = sr_reduce_forward(self, dim, index, src, reduce,
                                      include_self);
    Tensor gsrc = sr_where(
        single_zero,
        grad.mul(masked_src_result).gather(dim, index),
        grad.mul(result).gather(dim, index).div(src.masked_fill(src_zero, 1.0)));
    return gsrc;
}

Tensor index_reduce_backward_self_cpu(const Tensor& grad, const Tensor& self,
                                      int64_t dim, const Tensor& index,
                                      const Tensor& source,
                                      const std::string& reduce,
                                      bool include_self) {
    // This backward path uses indexed reads and writes for each reduced
    // slice.
    const SrReduce op = parse_sr_reduce(reduce);
    if (op == SrReduce::Sum) {
        if (!include_self) return grad.index_fill(dim, index, Scalar(0));
        return grad;
    }
    if (op == SrReduce::Mean) {
        Tensor N = include_self ? Tensor::ones_like(grad, grad.dtype(), grad.device())
                                : Tensor::zeros_like(grad, grad.dtype(), grad.device());
        N = Tensor::index_add(N, dim, index,
                          Tensor::ones_like(source, source.dtype(),
                                            source.device()));
        N = N.masked_fill(N.eq(0), 1.0);
        Tensor gself = grad.div(N);
        if (!include_self) gself = gself.index_fill(dim, index, 0.0);
        return gself;
    }
    Tensor result = index_reduce_cpu(self, dim, index, source, reduce,
                                           include_self);
    if (op == SrReduce::AMin || op == SrReduce::AMax) {
        Tensor value = result.index_select(dim, index);
        Tensor self_is_result = self.eq(result).to(self.dtype());
        Tensor source_is_result = source.eq(value).to(self.dtype());
        Tensor n_dist = Tensor::index_add(self_is_result, dim, index,
                                          source_is_result);
        Tensor distributed = grad.div(n_dist);
        Tensor out = self_is_result.mul(distributed);
        if (!include_self) out = out.index_fill(dim, index, Scalar(0.0));
        return out;
    }
    // product
    Tensor masked_self = self.masked_fill(self.eq(0), 1.0);
    Tensor masked_result = index_reduce_cpu(masked_self, dim, index, source,
                                            reduce, include_self);
    Tensor gself = grad.mul(masked_result).div(masked_self);
    if (!include_self) gself = gself.index_fill(dim, index, 0.0);
    return gself;
}

Tensor index_reduce_backward_src_cpu(const Tensor& grad, const Tensor& self,
                                     int64_t dim, const Tensor& index,
                                     const Tensor& source,
                                     const std::string& reduce,
                                     bool include_self) {
    const SrReduce op = parse_sr_reduce(reduce);
    if (op == SrReduce::Sum) return grad.index_select(dim, index);
    if (op == SrReduce::Mean) {
        Tensor N = include_self ? Tensor::ones_like(grad, grad.dtype(), grad.device())
                                : Tensor::zeros_like(grad, grad.dtype(), grad.device());
        N = Tensor::index_add(N, dim, index,
                          Tensor::ones_like(source, source.dtype(),
                                            source.device()));
        N = N.masked_fill(N.eq(0), 1.0);
        return grad.index_select(dim, index).div(
            N.index_select(dim, index));
    }
    Tensor result = index_reduce_cpu(self, dim, index, source, reduce,
                                           include_self);
    if (op == SrReduce::AMin || op == SrReduce::AMax) {
        Tensor value = result.index_select(dim, index);
        Tensor self_is_result = self.eq(result).to(self.dtype());
        Tensor source_is_result = source.eq(value).to(self.dtype());
        Tensor n_dist = Tensor::index_add(self_is_result, dim, index,
                                          source_is_result);
        Tensor distributed = grad.div(n_dist);
        Tensor out = source_is_result.mul(distributed.index_select(dim, index));
        // grad_src never receives the !include_self zeroing (see above).
        return out;
    }
    // prod
    Tensor masked_self = self.masked_fill(self.eq(0), 1.0);
    Tensor masked_self_result = index_reduce_cpu(masked_self, dim, index,
                                                 source, reduce,
                                                 include_self);
    Tensor src_zero = source.eq(0);
    Tensor num_zeros = Tensor::index_add(
              Tensor::zeros_like(self, self.dtype(), self.device()), dim,
              index, src_zero.to(self.dtype())).index_select(dim, index);
    Tensor single_zero = src_zero.bitwise_and(num_zeros.eq(1));
    Tensor masked_source = source.masked_fill(single_zero, 1.0);
    Tensor masked_result = index_reduce_cpu(self, dim, index, masked_source,
                                            reduce, include_self);
    Tensor gsrc = sr_where(
        single_zero,
        grad.mul(masked_result).index_select(dim, index),
        grad.mul(result).index_select(dim, index).div(
            source.masked_fill(src_zero, 1.0)));
    return gsrc;
}

} // namespace cpu

} // namespace tensorplay
