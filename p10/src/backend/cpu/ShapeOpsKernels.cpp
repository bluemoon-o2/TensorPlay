#include "QuantTensorOperators.h"
#include "cpu/ShapeOpsKernels.h"
// Tensor shape and layout operators - CPU kernels.
#include "Tensor.h"
#include "Dispatcher.h"
#include "Utils.h"
#include "Exception.h"
#include "Parallel.h"
#include "Quantizer.h"
#include "TypePromotion.h"
#include "cpu/vec/intrinsics.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

namespace {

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

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void copy_block_avx512(char* __restrict dst, const char* __restrict src,
                              size_t nbytes) {
    size_t i = 0;
    for (; i + 256 <= nbytes; i += 256) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 64), v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 128), v2);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 192), v3);
    }
    for (; i + 64 <= nbytes; i += 64) {
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(src + i)));
    }
    if (i < nbytes) std::memcpy(dst + i, src + i, nbytes - i);
}

__attribute__((target("avx512f"), noinline))
static void copy_bwd_lead512_avx512_shape(char* __restrict dst, const char* __restrict src,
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
static void copy_bwd_lead256_avx2_shape(char* __restrict dst, const char* __restrict src,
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

static inline void copy_bytes_x86_temporal_shape(char* __restrict dst,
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
        if (delta < 768u) copy_bwd_lead512_avx512_shape(dst, src, nbytes);
        else copy_block_avx512(dst, src, nbytes);
        return;
    }
    if (has_avx2 && delta < 512u) {
        copy_bwd_lead256_avx2_shape(dst, src, nbytes);
        return;
    }
    std::memcpy(dst, src, nbytes);
}

__attribute__((target("avx512f"), noinline))
static void flip_blocks_outer1_avx512(char* __restrict dst,
                                      const char* __restrict src,
                                      int64_t dim_size, size_t block_bytes,
                                      int64_t begin, int64_t end) {
    for (int64_t block = begin; block < end; ++block) {
        const int64_t src_b = dim_size - 1 - block;
        const char* s = src + static_cast<size_t>(src_b) * block_bytes;
        char* d = dst + static_cast<size_t>(block) * block_bytes;
        if (block + 1 < end) {
            const char* next_s = s - block_bytes;
            __builtin_prefetch(next_s, 0, 3);
            if (block_bytes > 64) __builtin_prefetch(next_s + 64, 0, 3);
            if (block_bytes > 128) __builtin_prefetch(next_s + 128, 0, 3);
            if (block_bytes > 192) __builtin_prefetch(next_s + 192, 0, 3);
        }
        size_t i = 0;
        for (; i + 256u <= block_bytes; i += 256u) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i + 64));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i + 128));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(s + i + 192));
            _mm512_storeu_si512(reinterpret_cast<void*>(d + i), v0);
            _mm512_storeu_si512(reinterpret_cast<void*>(d + i + 64), v1);
            _mm512_storeu_si512(reinterpret_cast<void*>(d + i + 128), v2);
            _mm512_storeu_si512(reinterpret_cast<void*>(d + i + 192), v3);
        }
        for (; i + 64u <= block_bytes; i += 64u) {
            _mm512_storeu_si512(
                reinterpret_cast<void*>(d + i),
                _mm512_loadu_si512(reinterpret_cast<const void*>(s + i)));
        }
        if (i < block_bytes) std::memcpy(d + i, s + i, block_bytes - i);
    }
}

__attribute__((target("avx2"), noinline))
static void copy_block_avx2(char* __restrict dst, const char* __restrict src,
                            size_t nbytes) {
    size_t i = 0;
    for (; i + 128 <= nbytes; i += 128) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
    }
    for (; i + 32 <= nbytes; i += 32) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
    }
    if (i < nbytes) std::memcpy(dst + i, src + i, nbytes - i);
}

__attribute__((target("avx2"), noinline))
static void flip_blocks_outer1_avx2(char* __restrict dst,
                                    const char* __restrict src,
                                    int64_t dim_size, size_t block_bytes,
                                    int64_t begin, int64_t end) {
    for (int64_t block = begin; block < end; ++block) {
        const int64_t src_b = dim_size - 1 - block;
        const char* s = src + static_cast<size_t>(src_b) * block_bytes;
        char* d = dst + static_cast<size_t>(block) * block_bytes;
        if (block + 1 < end) {
            const char* next_s = s - block_bytes;
            __builtin_prefetch(next_s, 0, 3);
            if (block_bytes > 64) __builtin_prefetch(next_s + 64, 0, 3);
            if (block_bytes > 128) __builtin_prefetch(next_s + 128, 0, 3);
            if (block_bytes > 192) __builtin_prefetch(next_s + 192, 0, 3);
        }
        size_t i = 0;
        for (; i + 128u <= block_bytes; i += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 32));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 64));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i + 96));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 32), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 64), v2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 96), v3);
        }
        for (; i + 32u <= block_bytes; i += 32u) {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(d + i),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i)));
        }
        if (i < block_bytes) std::memcpy(d + i, s + i, block_bytes - i);
    }
}

__attribute__((target("avx512f"), noinline))
static void reverse_row_u32_avx512(const uint32_t* __restrict srow,
                                   uint32_t* __restrict drow, int64_t cols) {
    const __m512i rev = _mm512_set_epi32(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int64_t j = 0;
    for (; j + 16 <= cols; j += 16) {
        const __m512i v = _mm512_loadu_si512(
            reinterpret_cast<const void*>(srow + cols - j - 16));
        _mm512_storeu_si512(
            reinterpret_cast<void*>(drow + j), _mm512_permutexvar_epi32(rev, v));
    }
    for (; j < cols; ++j) drow[j] = srow[cols - 1 - j];
}

__attribute__((target("avx2"), noinline))
static void reverse_row_u32_avx2(const uint32_t* __restrict srow,
                                 uint32_t* __restrict drow, int64_t cols) {
    const __m256i rev = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    int64_t j = 0;
    for (; j + 8 <= cols; j += 8) {
        const __m256i v = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(srow + cols - j - 8));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(drow + j), _mm256_permutevar8x32_epi32(v, rev));
    }
    for (; j < cols; ++j) drow[j] = srow[cols - 1 - j];
}
#elif defined(__aarch64__)
static inline void zero_bytes_nt_aarch64_nofence(char* dst, size_t nbytes) {
    if (nbytes == 0) return;
    size_t i = 0;
    const size_t misalign = reinterpret_cast<uintptr_t>(dst) & 63u;
    if (misalign != 0u) {
        const size_t head = std::min(nbytes, size_t{64} - misalign);
        std::memset(dst, 0, head);
        i = head;
    }
    const uint8x16_t z = vdupq_n_u8(0);
    for (; i + 256u <= nbytes; i += 256u) {
        char* p = dst + i;
        asm volatile(
            "stnp %q0, %q0, [%1]\n\t"
            "stnp %q0, %q0, [%1, #32]\n\t"
            "stnp %q0, %q0, [%1, #64]\n\t"
            "stnp %q0, %q0, [%1, #96]\n\t"
            "stnp %q0, %q0, [%1, #128]\n\t"
            "stnp %q0, %q0, [%1, #160]\n\t"
            "stnp %q0, %q0, [%1, #192]\n\t"
            "stnp %q0, %q0, [%1, #224]\n\t"
            :
            : "w"(z), "r"(p)
            : "memory");
    }
    for (; i + 64u <= nbytes; i += 64u) {
        char* p = dst + i;
        asm volatile(
            "stnp %q0, %q0, [%1]\n\t"
            "stnp %q0, %q0, [%1, #32]\n\t"
            :
            : "w"(z), "r"(p)
            : "memory");
    }
    if (i < nbytes) {
        std::memset(dst + i, 0, nbytes - i);
    }
}

static inline void store_line64_nt_aarch64_nofence(char* line_ptr,
                                                   const uint8_t line[64]) {
    const uint8x16_t v0 = vld1q_u8(line);
    const uint8x16_t v1 = vld1q_u8(line + 16);
    const uint8x16_t v2 = vld1q_u8(line + 32);
    const uint8x16_t v3 = vld1q_u8(line + 48);
    asm volatile(
        "stnp %q0, %q1, [%4]\n\t"
        "stnp %q2, %q3, [%4, #32]\n\t"
        :
        : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(line_ptr)
        : "memory");
}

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

// Reversed row-block copy along dim 0 (outer == 1) with gap-free cross-row
// prefetching: during the final 512 bytes of row `block`, prefetch bytes
// 0..448 of the next row (`s - block_bytes`) so backward row transitions never
// stall on Cobalt 100's reset hardware stride prefetcher.
static inline void flip_blocks_outer1_nt_aarch64(char* __restrict dst,
                                                 const char* __restrict src,
                                                 int64_t dim_size,
                                                 size_t block_bytes,
                                                 int64_t begin,
                                                 int64_t end) {
    if (begin >= end) return;
    const bool aligned_128 =
        ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u) &&
        ((block_bytes & 127u) == 0u) &&
        (block_bytes >= 512u);
    if (aligned_128) {
        const char* first_s =
            src + static_cast<size_t>(dim_size - 1 - begin) * block_bytes;
        __builtin_prefetch(first_s, 0, 3);
        __builtin_prefetch(first_s + 64, 0, 3);
        __builtin_prefetch(first_s + 128, 0, 3);
        __builtin_prefetch(first_s + 192, 0, 3);
        __builtin_prefetch(first_s + 256, 0, 3);
        __builtin_prefetch(first_s + 320, 0, 3);
        __builtin_prefetch(first_s + 384, 0, 3);
        __builtin_prefetch(first_s + 448, 0, 3);
        const size_t main_end = block_bytes - 512u;
        for (int64_t block = begin; block < end; ++block) {
            const int64_t src_b = dim_size - 1 - block;
            const auto* s = reinterpret_cast<const uint8_t*>(
                src + static_cast<size_t>(src_b) * block_bytes);
            char* d = dst + static_cast<size_t>(block) * block_bytes;
            size_t i = 0;
            for (; i < main_end; i += 128u) {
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
                char* p = d + i;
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
            const uint8_t* next_s = (block + 1 < end) ? (s - block_bytes) : nullptr;
            for (; i < block_bytes; i += 128u) {
                if (next_s != nullptr) {
                    const size_t next_off = i - main_end;
                    __builtin_prefetch(next_s + next_off, 0, 3);
                    __builtin_prefetch(next_s + next_off + 64, 0, 3);
                }
                const uint8x16_t v0 = vld1q_u8(s + i);
                const uint8x16_t v1 = vld1q_u8(s + i + 16);
                const uint8x16_t v2 = vld1q_u8(s + i + 32);
                const uint8x16_t v3 = vld1q_u8(s + i + 48);
                const uint8x16_t v4 = vld1q_u8(s + i + 64);
                const uint8x16_t v5 = vld1q_u8(s + i + 80);
                const uint8x16_t v6 = vld1q_u8(s + i + 96);
                const uint8x16_t v7 = vld1q_u8(s + i + 112);
                char* p = d + i;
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
        }
        asm volatile("dmb ishst" ::: "memory");
        return;
    }
    for (int64_t block = begin; block < end; ++block) {
        const int64_t src_b = dim_size - 1 - block;
        if (block + 1 < end) {
            const char* next_s = src + static_cast<size_t>(src_b - 1) * block_bytes;
            __builtin_prefetch(next_s, 0, 3);
            if (block_bytes > 64) __builtin_prefetch(next_s + 64, 0, 3);
            if (block_bytes > 128) __builtin_prefetch(next_s + 128, 0, 3);
            if (block_bytes > 192) __builtin_prefetch(next_s + 192, 0, 3);
            if (block_bytes > 256) __builtin_prefetch(next_s + 256, 0, 3);
            if (block_bytes > 320) __builtin_prefetch(next_s + 320, 0, 3);
            if (block_bytes > 384) __builtin_prefetch(next_s + 384, 0, 3);
            if (block_bytes > 448) __builtin_prefetch(next_s + 448, 0, 3);
        }
        copy_bytes_nt_aarch64_nofence(
            dst + static_cast<size_t>(block) * block_bytes,
            src + static_cast<size_t>(src_b) * block_bytes,
            block_bytes);
    }
    asm volatile("dmb ishst" ::: "memory");
}

static inline void reverse_row_u32_neon(const uint32_t* __restrict srow,
                                        uint32_t* __restrict drow, int64_t cols) {
    int64_t j = 0;
    for (; j + 8 <= cols; j += 8) {
        uint32x4_t v0 = vld1q_u32(srow + cols - j - 4);
        uint32x4_t v1 = vld1q_u32(srow + cols - j - 8);
        v0 = vrev64q_u32(v0);
        v0 = vextq_u32(v0, v0, 2);
        v1 = vrev64q_u32(v1);
        v1 = vextq_u32(v1, v1, 2);
        vst1q_u32(drow + j, v0);
        vst1q_u32(drow + j + 4, v1);
    }
    for (; j + 4 <= cols; j += 4) {
        uint32x4_t v = vld1q_u32(srow + cols - j - 4);
        v = vrev64q_u32(v);
        v = vextq_u32(v, v, 2);
        vst1q_u32(drow + j, v);
    }
    for (; j < cols; ++j) drow[j] = srow[cols - 1 - j];
}
#endif

template <typename cell_t>
static inline void reverse_row_elems(const cell_t* __restrict srow,
                                     cell_t* __restrict drow, int64_t cols) {
    if constexpr (sizeof(cell_t) == 4) {
        const auto* su = reinterpret_cast<const uint32_t*>(srow);
        auto* du = reinterpret_cast<uint32_t*>(drow);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512 = ::tp_cpu_supports_avx512();
        static const bool has_avx2 = ::tp_cpu_supports_avx2();
        if (has_avx512) { reverse_row_u32_avx512(su, du, cols); return; }
        if (has_avx2)   { reverse_row_u32_avx2(su, du, cols); return; }
#elif defined(__aarch64__)
        reverse_row_u32_neon(su, du, cols);
        return;
#endif
    }
    for (int64_t j = 0; j < cols; ++j) drow[j] = srow[cols - 1 - j];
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

Tensor empty_transform_output(const Tensor& self) {
    const IntArrayRef sz = self.sizes();
    std::vector<int64_t> shape(sz.begin(), sz.end());
    if (!isQuantizedType(self.dtype())) {
        if (self.device().is_cpu() && subByteElementPerByte(self.dtype()) == 1) {
            const size_t nbytes = static_cast<size_t>(self.numel()) * self.itemsize();
            Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
            return Tensor(make_intrusive<TensorImpl>(
                std::move(storage), std::move(shape), self.dtype()));
        }
        return Tensor::empty(shape, self.dtype(), self.device());
    }
    quantized::require_quantized(self, "roll");
    Tensor codes = Tensor::empty(shape, underlying_storage_type(self.dtype()),
                                 self.device());
    return quantized::make_qtensor(codes, quantized::quantizer_of(self),
                                   self.dtype());
}

template <typename T>
void trace_cpu_typed(const Tensor& self, Tensor& result) {
    const T* data = self.data_ptr<T>();
    const int64_t diagonal_size = std::min(self.size(0), self.size(1));
    const int64_t diagonal_stride = self.stride(0) + self.stride(1);
    if constexpr (std::is_integral_v<T>) {
        using AccT = std::conditional_t<std::is_unsigned_v<T>, uint64_t, int64_t>;
        AccT sum = 0;
        for (int64_t i = 0; i < diagonal_size; ++i)
            sum += static_cast<AccT>(data[i * diagonal_stride]);
        *result.data_ptr<int64_t>() = static_cast<int64_t>(sum);
    } else if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>) {
        float sum = 0.0f;
        for (int64_t i = 0; i < diagonal_size; ++i)
            sum += static_cast<float>(data[i * diagonal_stride]);
        *result.data_ptr<T>() = static_cast<T>(sum);
    } else {
        T sum{};
        for (int64_t i = 0; i < diagonal_size; ++i)
            sum += data[i * diagonal_stride];
        *result.data_ptr<T>() = sum;
    }
}


// ===========================================================================
// Shape ops
// ===========================================================================

Tensor trace_cpu(const Tensor& self) {
    if (self.dim() != 2) {
        TP_THROW(RuntimeError, "trace: expected a matrix, but got tensor with dim ", self.dim());
    }
    const DType out_dtype =
        isIntegralType(self.dtype(), true) ? DType::Int64 : self.dtype();
    Tensor result = Tensor::empty({}, out_dtype, self.device());
#define TP_TRACE_CASE(ctype, name_) \
    case DType::name_: \
        trace_cpu_typed<ctype>(self, result); \
        break;
    switch (self.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_TRACE_CASE)
        default: TP_THROW(TypeError, "trace: unsupported dtype");
    }
#undef TP_TRACE_CASE
    return result;
}

Tensor diag_embed_cpu(const Tensor& self, int64_t offset, int64_t dim1_, int64_t dim2_) {
    int64_t nDims = self.dim() + 1;
    int64_t dim1 = wrap_dim(dim1_, nDims);
    int64_t dim2 = wrap_dim(dim2_, nDims);
    if (dim1 == dim2) TP_THROW(RuntimeError, "diagonal dimensions cannot be identical");
    int64_t new_dim_len =
        checked_diagonal_extent(self.size(-1), offset, "diag_embed");

    // Fast fused zero-and-scatter path for 1D contiguous inputs (e.g. diag(v)):
    // zeroes L2-sized row strips and immediately populates their diagonal
    // entries while the cache lines are hot in L2, avoiding a full second pass
    // of cold DRAM RFO misses plus diagonal()/copy_() dispatch overhead.
    if (self.dim() == 1 && !isQuantizedType(self.dtype()) &&
        subByteElementPerByte(self.dtype()) == 1) {
        Tensor src_owned;
        const Tensor& src_c = self.is_contiguous() ? self : (src_owned = self.contiguous());
        Tensor result = [&]() {
            if (self.device().is_cpu()) {
                const size_t nbytes =
                    static_cast<size_t>(new_dim_len) * static_cast<size_t>(new_dim_len) *
                    elementSize(self.dtype());
                Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
                return Tensor(make_intrusive<TensorImpl>(
                    std::move(storage),
                    std::vector<int64_t>{new_dim_len, new_dim_len},
                    self.dtype()));
            }
            return Tensor::empty({new_dim_len, new_dim_len}, self.dtype(), self.device());
        }();
        if (new_dim_len == 0) return result;

        const int64_t len = src_c.size(0);
        const int64_t eff_offset = (dim1 == 0) ? offset : -offset;
        const int64_t row_start = eff_offset < 0 ? -eff_offset : 0;
        const int64_t col_start = eff_offset > 0 ? eff_offset : 0;
        const size_t elem_bytes = result.itemsize();
        const size_t row_bytes = static_cast<size_t>(new_dim_len) * elem_bytes;
        const size_t total_bytes = static_cast<size_t>(new_dim_len) * row_bytes;
        const char* src_bytes = static_cast<const char*>(src_c.data_ptr());
        char* dst_bytes = static_cast<char*>(result.data_ptr());

        // Strip size targets ~512 KiB so zeroed rows stay warm in L2 cache
        // while still being large enough for full DC ZVA / ERMS throughput.
        // On AArch64 for large outputs (>= 8 MiB, e.g. diag[4096] = 64 MiB),
        // zero the entire worker slice via 64B-aligned non-temporal stnp +
        // dmb ishst to eliminate Read-For-Ownership DRAM traffic, then scatter
        // only the sparse diagonal elements.
        const int64_t strip_rows = std::max<int64_t>(
            1, static_cast<int64_t>((512u * 1024u) / std::max<size_t>(row_bytes, 1u)));
        auto write_diag_span = [&](int64_t dr0, int64_t dr1) {
            if (dr0 >= dr1) return;
            if (elem_bytes == 4) {
                const auto* sp = reinterpret_cast<const uint32_t*>(src_bytes);
                auto* dp = reinterpret_cast<uint32_t*>(dst_bytes);
                for (int64_t r = dr0; r < dr1; ++r) {
                    const int64_t i = r - row_start;
                    dp[r * new_dim_len + (col_start + i)] = sp[i];
                }
            } else if (elem_bytes == 8) {
                const auto* sp = reinterpret_cast<const uint64_t*>(src_bytes);
                auto* dp = reinterpret_cast<uint64_t*>(dst_bytes);
                for (int64_t r = dr0; r < dr1; ++r) {
                    const int64_t i = r - row_start;
                    dp[r * new_dim_len + (col_start + i)] = sp[i];
                }
            } else {
                for (int64_t r = dr0; r < dr1; ++r) {
                    const int64_t i = r - row_start;
                    std::memcpy(
                        dst_bytes + (static_cast<size_t>(r) * static_cast<size_t>(new_dim_len) +
                                     static_cast<size_t>(col_start + i)) * elem_bytes,
                        src_bytes + static_cast<size_t>(i) * elem_bytes,
                        elem_bytes);
                }
            }
        };

        auto fill_rows = [&](int64_t rb, int64_t re) {
#if defined(__aarch64__)
            if (total_bytes >= (size_t{8} << 20)) {
                // Single-pass non-temporal zero + diagonal store: every 64B
                // cache line of the matrix is written once via stnp (including
                // the diagonal line built in registers), eliminating 100% of
                // RFO DRAM misses on both the zero fill and diagonal scatter.
                const int64_t dr0 = std::max(rb, row_start);
                const int64_t dr1 = std::min(re, row_start + len);
                if (rb < dr0) {
                    zero_bytes_nt_aarch64_nofence(
                        dst_bytes + static_cast<size_t>(rb) * row_bytes,
                        static_cast<size_t>(dr0 - rb) * row_bytes);
                }
                for (int64_t r = dr0; r < dr1; ++r) {
                    const int64_t i = r - row_start;
                    char* row_base = dst_bytes + static_cast<size_t>(r) * row_bytes;
                    char* diag_ptr =
                        row_base + static_cast<size_t>(col_start + i) * elem_bytes;
                    char* line_ptr = reinterpret_cast<char*>(
                        reinterpret_cast<uintptr_t>(diag_ptr) & ~uintptr_t(63u));
                    if (elem_bytes <= 64u && line_ptr >= row_base &&
                        line_ptr + 64u <= row_base + row_bytes &&
                        diag_ptr + elem_bytes <= line_ptr + 64u) {
                        zero_bytes_nt_aarch64_nofence(
                            row_base, static_cast<size_t>(line_ptr - row_base));
                        alignas(64) uint8_t line[64] = {};
                        std::memcpy(line + static_cast<size_t>(diag_ptr - line_ptr),
                                    src_bytes + static_cast<size_t>(i) * elem_bytes,
                                    elem_bytes);
                        store_line64_nt_aarch64_nofence(line_ptr, line);
                        zero_bytes_nt_aarch64_nofence(
                            line_ptr + 64u,
                            static_cast<size_t>((row_base + row_bytes) - (line_ptr + 64u)));
                    } else {
                        zero_bytes_nt_aarch64_nofence(row_base, row_bytes);
                        asm volatile("dmb ishst" ::: "memory");
                        std::memcpy(diag_ptr,
                                    src_bytes + static_cast<size_t>(i) * elem_bytes,
                                    elem_bytes);
                    }
                }
                if (dr1 < re) {
                    zero_bytes_nt_aarch64_nofence(
                        dst_bytes + static_cast<size_t>(dr1) * row_bytes,
                        static_cast<size_t>(re - dr1) * row_bytes);
                }
                asm volatile("dmb ishst" ::: "memory");
                return;
            }
#endif
            for (int64_t s0 = rb; s0 < re; s0 += strip_rows) {
                const int64_t s1 = std::min(re, s0 + strip_rows);
                std::memset(dst_bytes + static_cast<size_t>(s0) * row_bytes, 0,
                            static_cast<size_t>(s1 - s0) * row_bytes);
                write_diag_span(std::max(s0, row_start),
                                std::min(s1, row_start + len));
            }
        };

        const int64_t nthreads = get_num_threads();
        if (total_bytes <= 256u * 1024u || nthreads <= 1 || in_parallel_region()) {
            fill_rows(0, new_dim_len);
        } else {
            const int64_t row_grain = std::max<int64_t>(
                1, static_cast<int64_t>((256u * 1024u) / std::max<size_t>(row_bytes, 1u)));
            parallel_for(0, new_dim_len, row_grain, fill_rows);
        }
        return result;
    }

    const Size self_shape = self.shape();
    std::vector<int64_t> sizes(self_shape.begin(), self_shape.end());
    sizes.pop_back();
    sizes.insert(sizes.begin() + std::min(dim1, dim2), new_dim_len);
    sizes.insert(sizes.begin() + std::max(dim1, dim2), new_dim_len);
    Tensor result = Tensor::zeros(sizes, self.dtype(), self.device());
    result.diagonal(offset, dim1, dim2).copy_(self);
    return result;
}

Tensor narrow_cpu(const Tensor& self, int64_t dim, int64_t start, int64_t length) {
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

std::vector<Tensor> split_with_sizes_cpu(const Tensor& self, const std::vector<int64_t>& split_sizes_arg, int64_t dim) {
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

std::vector<Tensor> tensor_split_cpu(const Tensor& self, int64_t sections, int64_t dim) {
    int64_t nd = self.dim();
    dim = wrap_dim(dim, nd);
    if (sections <= 0) TP_THROW(RuntimeError, "tensor_split: number of sections must be larger than 0");
    int64_t size = self.size(dim);
    int64_t chunk_base = size / sections, chunk_rem = size % sections;
    std::vector<Tensor> outs;
    int64_t start = 0;
    for (int64_t i = 0; i < sections; ++i) {
        int64_t len = chunk_base + (i < chunk_rem ? 1 : 0);
        if (len > 0) outs.push_back(narrow_cpu(self, dim, start, len));
        else outs.emplace_back();
        start += len;
    }
    return outs;
}

Tensor flip_cpu(const Tensor& self, const std::vector<int64_t>& dims) {
    if (isQuantizedType(self.dtype())) return quantized::with_quantizer(flip_cpu(quantized::storage_view(self), dims), self);

    // Fast path for single-dim contiguous flip without allocating seen/mask vectors.
    const int64_t nd = self.dim();
    if (dims.size() == 1 && nd > 0 && self.is_contiguous() &&
        self.numel() > 0) {
        const int64_t dim = wrap_dim(dims[0], nd);
        const IntArrayRef sh = self.sizes();
        const int64_t dim_size = sh[static_cast<size_t>(dim)];
        int64_t outer = 1, inner = 1;
        for (int64_t i = 0; i < dim; ++i) outer *= sh[static_cast<size_t>(i)];
        for (int64_t i = dim + 1; i < nd; ++i) inner *= sh[static_cast<size_t>(i)];
        Tensor out = empty_transform_output(self);
        const char* src = static_cast<const char*>(self.data_ptr());
        char* dst = static_cast<char*>(out.data_ptr());
        if (inner == 1) {
            // Flipping the last dim reverses each row.  One reversed copy of
            // the row replaces one move per element, and the elements are
            // carried as plain bit patterns so a row of any dtype is the
            // same move.
            const int64_t rows = outer;
            const int64_t cols = dim_size;
            auto reverse_rows = [&]<typename cell_t>() {
                const cell_t* s = reinterpret_cast<const cell_t*>(src);
                cell_t* d = reinterpret_cast<cell_t*>(dst);
                const int64_t row_grain = std::max<int64_t>(
                    1, GRAIN_SIZE / std::max<int64_t>(cols, 1));
                parallel_for(0, rows, row_grain, [&](int64_t b, int64_t e) {
                    for (int64_t r = b; r < e; ++r) {
                        reverse_row_elems(s + r * cols, d + r * cols, cols);
                    }
                });
            };
            switch (self.itemsize()) {
                case 1: reverse_rows.template operator()<uint8_t>(); break;
                case 2: reverse_rows.template operator()<uint16_t>(); break;
                case 4: reverse_rows.template operator()<uint32_t>(); break;
                case 8: reverse_rows.template operator()<uint64_t>(); break;
                case 16: reverse_rows.template operator()<std::array<uint64_t, 2>>(); break;
                default: {
                    const size_t cell_bytes = self.itemsize();
                    parallel_for(0, rows, GRAIN_SIZE, [&](int64_t b, int64_t e) {
                        for (int64_t r = b; r < e; ++r) {
                            const char* srow = src + r * cols * cell_bytes;
                            char* drow = dst + r * cols * cell_bytes;
                            for (int64_t j = 0; j < cols; ++j) {
                                std::memcpy(drow + j * cell_bytes,
                                            srow + (cols - 1 - j) * cell_bytes,
                                            cell_bytes);
                            }
                        }
                    });
                    break;
                }
            }
            return out;
        }
        const size_t block_bytes =
            static_cast<size_t>(inner) * self.itemsize();
        const int64_t total_blocks = outer * dim_size;
        const size_t total_bytes = static_cast<size_t>(total_blocks) * block_bytes;
        constexpr size_t kFlipSerialBytes = 131072;  // 128 KiB
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512 = ::tp_cpu_supports_avx512();
        static const bool has_avx2 = ::tp_cpu_supports_avx2();
#elif defined(__aarch64__)
        const bool use_nt_arm = (total_bytes >= (size_t{2} << 20)) && (block_bytes >= 256u);
#endif
        auto copy_one_block = [&](char* d, const char* s) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (block_bytes >= 1024u && block_bytes <= 16384u) {
                if (has_avx512) { copy_block_avx512(d, s, block_bytes); return; }
                if (has_avx2)   { copy_block_avx2(d, s, block_bytes); return; }
            }
#elif defined(__aarch64__)
            if (use_nt_arm) {
                copy_bytes_nt_aarch64_nofence(d, s, block_bytes);
                return;
            }
#endif
            std::memcpy(d, s, block_bytes);
        };
        auto copy_block_range = [&](int64_t begin, int64_t end) {
            if (outer == 1) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (block_bytes >= 256u && block_bytes <= 65536u) {
                    if (has_avx512) {
                        flip_blocks_outer1_avx512(
                            dst, src, dim_size, block_bytes, begin, end);
                        return;
                    }
                    if (has_avx2) {
                        flip_blocks_outer1_avx2(
                            dst, src, dim_size, block_bytes, begin, end);
                        return;
                    }
                }
#elif defined(__aarch64__)
                if (use_nt_arm) {
                    flip_blocks_outer1_nt_aarch64(
                        dst, src, dim_size, block_bytes, begin, end);
                    return;
                }
#endif
                for (int64_t block = begin; block < end; ++block) {
                    const int64_t src_b = dim_size - 1 - block;
#if defined(__GNUC__) || defined(__clang__)
                    if (block + 1 < end) {
                        const char* next_s =
                            src + static_cast<size_t>(src_b - 1) * block_bytes;
                        __builtin_prefetch(next_s, 0, 3);
                        if (block_bytes > 64) __builtin_prefetch(next_s + 64, 0, 3);
                        if (block_bytes > 128) __builtin_prefetch(next_s + 128, 0, 3);
                        if (block_bytes > 192) __builtin_prefetch(next_s + 192, 0, 3);
                    }
#endif
                    copy_one_block(dst + static_cast<size_t>(block) * block_bytes,
                                   src + static_cast<size_t>(src_b) * block_bytes);
                }
#if defined(__aarch64__)
                if (use_nt_arm) asm volatile("dmb ishst" ::: "memory");
#endif
                return;
            }
            int64_t o = begin / dim_size;
            int64_t d = begin - o * dim_size;
            for (int64_t block = begin; block < end; ++block) {
                const int64_t src_b = o * dim_size + (dim_size - 1 - d);
#if defined(__GNUC__) || defined(__clang__)
                if (block + 1 < end) {
                    const int64_t next_o = (d + 1 == dim_size) ? (o + 1) : o;
                    const int64_t next_d = (d + 1 == dim_size) ? 0 : (d + 1);
                    const char* next_s =
                        src + static_cast<size_t>(next_o * dim_size + (dim_size - 1 - next_d)) *
                                  block_bytes;
                    __builtin_prefetch(next_s, 0, 3);
                    if (block_bytes > 64) __builtin_prefetch(next_s + 64, 0, 3);
                    if (block_bytes > 128) __builtin_prefetch(next_s + 128, 0, 3);
                    if (block_bytes > 192) __builtin_prefetch(next_s + 192, 0, 3);
                }
#endif
                copy_one_block(dst + static_cast<size_t>(block) * block_bytes,
                               src + static_cast<size_t>(src_b) * block_bytes);
                if (++d == dim_size) {
                    d = 0;
                    ++o;
                }
            }
#if defined(__aarch64__)
            if (use_nt_arm) asm volatile("dmb ishst" ::: "memory");
#endif
        };
        if (total_bytes <= kFlipSerialBytes || get_num_threads() <= 1 || in_parallel_region()) {
            copy_block_range(0, total_blocks);
            return out;
        }
        const int64_t block_grain = std::max<int64_t>(
            1, static_cast<int64_t>(kFlipSerialBytes / std::max<size_t>(block_bytes, 1u)));
        parallel_for(0, total_blocks, block_grain, copy_block_range);
        return out;
    }

    // flip: negative dims wrap; repeated dims are rejected.
    // wraps with wrap_scalar=true and rejects duplicate dims, then reverses
    // each listed dim.
    std::vector<bool> seen(nd > 0 ? nd : 1, false);
    std::vector<bool> flip_mask(nd, false);
    for (auto d : dims) {
        int64_t w = wrap_dim_scalar(d, nd);
        if (nd > 0) {
            if (seen[w]) {
                TP_THROW(RuntimeError, "dim ", w,
                         " appears multiple times in the list of dims");
            }
            seen[w] = true;
            flip_mask[w] = true;
        }
    }

    Tensor sc = self.contiguous();
    if (nd == 0 || sc.numel() == 0) return sc.clone();

    // General flip: decode a row's coordinates once and move the whole
    // innermost run as one block.  Only the reversed-run case touches
    // elements individually, and the row decoding is then amortized over the
    // entire run instead of being repeated per element.
    Tensor out = empty_transform_output(sc);
    const int64_t cols = sc.size(nd - 1);
    const int64_t rows = sc.numel() / cols;
    const bool flip_cols = flip_mask[nd - 1];
    const char* src = static_cast<const char*>(sc.data_ptr());
    char* dst = static_cast<char*>(out.data_ptr());
    const int64_t row_grain = std::max<int64_t>(
        1, GRAIN_SIZE / std::max<int64_t>(cols, 1));
    auto copy_rows = [&]<typename cell_t>() {
        const cell_t* s = reinterpret_cast<const cell_t*>(src);
        cell_t* d = reinterpret_cast<cell_t*>(dst);
        parallel_for(0, rows, row_grain, [&](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; ++r) {
                int64_t rem = r, src_row = 0, mult = cols;
                for (int64_t axis = nd - 2; axis >= 0; --axis) {
                    const int64_t size = sc.size(axis);
                    const int64_t coord = rem % size;
                    rem /= size;
                    src_row += (flip_mask[axis] ? size - 1 - coord : coord) * mult;
                    mult *= size;
                }
                const cell_t* srow = s + src_row;
                cell_t* drow = d + r * cols;
                if (flip_cols) {
                    reverse_row_elems(srow, drow, cols);
                } else {
                    std::memcpy(drow, srow,
                                static_cast<size_t>(cols) * sizeof(cell_t));
                }
            }
        });
    };
    switch (sc.itemsize()) {
        case 1: copy_rows.template operator()<uint8_t>(); break;
        case 2: copy_rows.template operator()<uint16_t>(); break;
        case 4: copy_rows.template operator()<uint32_t>(); break;
        case 8: copy_rows.template operator()<uint64_t>(); break;
        case 16: copy_rows.template operator()<std::array<uint64_t, 2>>(); break;
        default: {
            const size_t cell = sc.itemsize();
            parallel_for(0, rows, row_grain, [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; ++r) {
                    int64_t rem = r, src_row = 0, mult = cols;
                    for (int64_t axis = nd - 2; axis >= 0; --axis) {
                        const int64_t size = sc.size(axis);
                        const int64_t coord = rem % size;
                        rem /= size;
                        src_row +=
                            (flip_mask[axis] ? size - 1 - coord : coord) * mult;
                        mult *= size;
                    }
                    const char* srow = src + src_row * cell;
                    char* drow = dst + r * cols * cell;
                    if (flip_cols) {
                        for (int64_t j = 0; j < cols; ++j) {
                            std::memcpy(drow + j * cell,
                                        srow + (cols - 1 - j) * cell, cell);
                        }
                    } else {
                        std::memcpy(drow, srow, static_cast<size_t>(cols) * cell);
                    }
                }
            });
            break;
        }
    }
    return out;
}

Tensor roll_cpu(const Tensor& self, const std::vector<int64_t>& shifts, const std::vector<int64_t>& dims) {
    // roll: shifts wrap around each dimension; slices are concatenated.
    if (dims.size() != 1 || shifts.size() != 1) {
        if (shifts.empty()) TP_THROW(RuntimeError, "`shifts` required");
        if (dims.empty() && shifts.size() == 1) {
            // Flatten-roll: roll the flattened tensor and view back.
            Tensor flat = self.contiguous().reshape({self.numel()});
            Tensor rolled = roll_cpu(flat, {shifts[0]}, {0});
            return rolled.reshape(static_cast<std::vector<int64_t>>(self.shape()));
        }
        if (shifts.size() != dims.size()) {
            TP_THROW(RuntimeError, "shifts and dimensions must align. shifts: ",
                     shifts.size(), ", dims:", dims.size());
        }
        Tensor cur = self;
        for (size_t i = 0; i < dims.size(); ++i) {
            cur = roll_cpu(cur, {shifts[i]}, {dims[i]});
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
    const int64_t shift = ((shifts[0] % size) + size) % size;
    const int64_t start = (size - shift) % size;
    // Equivalent to cat({narrow(dim, start, size-start), narrow(dim, 0, start)}):
    // destination coord c along dim reads source coord (c + start) % size.
    Tensor sc_owned;
    const Tensor& sc = self.is_contiguous() ? self : (sc_owned = self.contiguous());
    Tensor out = empty_transform_output(sc);
    const IntArrayRef sh = sc.sizes();
    int64_t outer = 1, inner = 1;
    for (int64_t i = 0; i < dim; ++i) outer *= sh[static_cast<size_t>(i)];
    for (int64_t i = dim + 1; i < nd; ++i) inner *= sh[static_cast<size_t>(i)];
    const size_t element_bytes = sc.itemsize();
    const size_t row_bytes = static_cast<size_t>(size) * static_cast<size_t>(inner) * element_bytes;
    const size_t first_bytes = static_cast<size_t>(size - start) * static_cast<size_t>(inner) *
        element_bytes;
    const size_t second_bytes = static_cast<size_t>(start) * static_cast<size_t>(inner) *
        element_bytes;
    const char* src = static_cast<const char*>(sc.data_ptr());
    char* dst = static_cast<char*>(out.data_ptr());
    if (outer == 1) {
        const int64_t nthreads = get_num_threads();
        if (row_bytes < 131072u || nthreads <= 1 || in_parallel_region()) {
            if (first_bytes > 0) std::memcpy(dst, src + second_bytes, first_bytes);
            if (second_bytes > 0) std::memcpy(dst + first_bytes, src, second_bytes);
        } else {
            // Single parallel_for over 64B-aligned output byte chunks covering
            // both [0, first_bytes) and [first_bytes, row_bytes) with zero
            // false sharing and only one thread-pool wakeup.
            const int64_t nchunks = std::max<int64_t>(
                1, std::min<int64_t>(nthreads, static_cast<int64_t>(row_bytes / 65536u)));
            const size_t raw_chunk =
                (row_bytes + static_cast<size_t>(nchunks) - 1u) / static_cast<size_t>(nchunks);
            const size_t chunk = (raw_chunk + 63u) & ~size_t(63u);
#if defined(__aarch64__)
            const bool use_nt = (row_bytes >= (size_t{2} << 20));
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            const bool use_temporal_x86 = (row_bytes <= (size_t{32} << 20));
#endif
            parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
                const size_t b = static_cast<size_t>(cb) * chunk;
                if (b >= row_bytes) return;
                const size_t e = std::min(row_bytes, static_cast<size_t>(ce) * chunk);
                if (b < first_bytes) {
                    const size_t e1 = std::min(e, first_bytes);
#if defined(__aarch64__)
                    if (use_nt) copy_bytes_nt_aarch64_nofence(dst + b, src + second_bytes + b, e1 - b);
                    else std::memcpy(dst + b, src + second_bytes + b, e1 - b);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                    if (use_temporal_x86) copy_bytes_x86_temporal_shape(dst + b, src + second_bytes + b, e1 - b);
                    else std::memcpy(dst + b, src + second_bytes + b, e1 - b);
#else
                    std::memcpy(dst + b, src + second_bytes + b, e1 - b);
#endif
                }
                if (e > first_bytes) {
                    const size_t b2 = std::max(b, first_bytes);
#if defined(__aarch64__)
                    if (use_nt) copy_bytes_nt_aarch64_nofence(dst + b2, src + (b2 - first_bytes), e - b2);
                    else std::memcpy(dst + b2, src + (b2 - first_bytes), e - b2);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                    if (use_temporal_x86) copy_bytes_x86_temporal_shape(dst + b2, src + (b2 - first_bytes), e - b2);
                    else std::memcpy(dst + b2, src + (b2 - first_bytes), e - b2);
#else
                    std::memcpy(dst + b2, src + (b2 - first_bytes), e - b2);
#endif
                }
#if defined(__aarch64__)
                if (use_nt) asm volatile("dmb ishst" ::: "memory");
#endif
            });
        }
    } else {
        const int64_t row_elems = std::max<int64_t>(1, size * inner);
        const int64_t row_grain = std::max<int64_t>(1, GRAIN_SIZE / row_elems);
        parallel_for(0, outer, row_grain, [&](int64_t begin, int64_t end) {
            for (int64_t row = begin; row < end; ++row) {
                const char* row_src = src + static_cast<size_t>(row) * row_bytes;
                char* row_dst = dst + static_cast<size_t>(row) * row_bytes;
                if (first_bytes > 0) std::memcpy(row_dst, row_src + second_bytes, first_bytes);
                if (second_bytes > 0) std::memcpy(row_dst + first_bytes, row_src, second_bytes);
            }
        });
    }
    return out;
}

Tensor rot90_cpu(const Tensor& self, int64_t k, const std::vector<int64_t>& dims) {
    // rot90: k quarter-turns in the plane spanned by the two axes.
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
        const IntArrayRef xs = x.sizes();
        const IntArrayRef xst = x.unsafeGetTensorImpl()->strides();
        std::vector<int64_t> sizes(xs.begin(), xs.end());
        std::vector<int64_t> strides(xst.begin(), xst.end());
        std::swap(sizes[static_cast<size_t>(a)], sizes[static_cast<size_t>(b)]);
        std::swap(strides[static_cast<size_t>(a)], strides[static_cast<size_t>(b)]);
        if (!isQuantizedType(x.dtype()) && !x.is_sparse() && !x.is_nested() &&
            !x.is_conj() && !x.unsafeGetTensorImpl()->has_quantizer()) {
            auto impl = make_intrusive<TensorImpl>(
                x.unsafeGetTensorImpl()->storage(),
                std::move(sizes),
                std::move(strides),
                x.dtype(),
                x.storage_offset());
            return Tensor(std::move(impl));
        }
        return x.as_strided(sizes, strides);
    };
    switch (k) {
        case 1: return transpose_view(flip_cpu(self, {dim1}), dim0, dim1);
        case 2: return flip_cpu(self, {dim0, dim1});
        case 3: return transpose_view(flip_cpu(self, {dim0}), dim0, dim1);
        default: return detail::contiguous_clone(self);
    }
}

// One view per input, stretched over the grid; the stretch is the differentiable
// expand, so each grid sums its gradient back onto its input.
std::vector<Tensor> meshgrid_composite(const std::vector<Tensor>& tensors, const std::string& indexing) {
    size_t k = tensors.size();
    if (k == 0) {
        TP_THROW(RuntimeError, "meshgrid expects a non-empty TensorList");
    }
    if (indexing != "ij" && indexing != "xy") {
        TP_THROW(RuntimeError, "meshgrid: indexing must be 'ij' or 'xy', got " + indexing);
    }
    const Device& device = tensors[0].device();
    for (size_t i = 0; i < k; ++i) {
        const Tensor& t = tensors[i];
        if (!(t.device() == device)) {
            TP_THROW(RuntimeError, "meshgrid expects all tensors to have the same device");
        }
        if (t.dim() > 1) {
            TP_THROW(RuntimeError,
                     "meshgrid: expected 0-D or 1-D tensors");
        }
    }
    for (size_t i = 1; i < k; ++i) {
        if (tensors[i].dtype() != tensors[0].dtype()) {
            TP_THROW(RuntimeError, "meshgrid expects all tensors to have the same dtype");
        }
    }
    std::vector<Tensor> order(tensors.begin(), tensors.end());
    if (indexing == "xy" && k >= 2) {
        std::swap(order[0], order[1]);
    }
    std::vector<int64_t> sizes;
    sizes.reserve(k);
    for (const Tensor& t : order) sizes.push_back(t.numel());
    std::vector<Tensor> grids;
    grids.reserve(k);
    std::vector<int64_t> view_shape(k, 1);
    for (size_t i = 0; i < k; ++i) {
        view_shape[i] = sizes[i];
        grids.push_back(
            tpx::ops::expand(tpx::ops::view(order[i], view_shape), sizes, false));
        view_shape[i] = 1;
    }
    if (indexing == "xy" && k >= 2) {
        std::swap(grids[0], grids[1]);
    }
    return grids;
}

std::vector<Tensor> broadcast_tensors_cpu(const std::vector<Tensor>& tensors) {
    // common broadcast shape.  Returns stride-0 views; gradients flow through
    // the dispatcher expand op (sum-to-size backward).
    std::vector<int64_t> shape{};
    for (auto& t : tensors) {
        const Size t_shape = t.shape();
        std::vector<int64_t> ts(t_shape.begin(), t_shape.end());
        shape = broadcast_shapes(shape, ts);
    }
    std::vector<Tensor> outs;
    outs.reserve(tensors.size());
    for (auto& t : tensors) {
        const Size t_shape = t.shape();
        std::vector<int64_t> ts(t_shape.begin(), t_shape.end());
        if (ts == shape) { outs.push_back(t); continue; }
        outs.push_back(t.expand(shape));
    }
    return outs;
}


Tensor block_diag_cpu(const std::vector<Tensor>& tensors) {
    // 2-D rectangular blocks; result dtype = promoted inputs; empty call
    // yields a (1, 0) tensor.
    if (tensors.empty()) {
        return Tensor::empty(
            std::vector<int64_t>{1, 0},
            std::optional<DType>(DType::Float32),
            std::nullopt,
            false);
    }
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

// One channel group per task.  The group's input planes are contiguous in the
// group (channel c of the group is the group's r^2 consecutive planes) and its
// output rows are contiguous, so carrying the group index forward needs no
// division: the group's base is its flat index times the group size on both
// sides.  Within a group, an output row (h, ih) is the interleave of the r input
// rows that share its height, each of them contributing W consecutive elements
// to a run of r consecutive output columns.
template <typename T>
static void pixel_shuffle_rows(const T* in, T* out, int64_t prefix, int64_t C,
                               int64_t H, int64_t W, int64_t r) {
    const int64_t OH = H * r;
    const int64_t OW = W * r;
    const int64_t r2 = r * r;
    const int64_t plane = H * W;
    const int64_t groups = prefix * C;
    parallel_for(0, groups, 1, [&](int64_t b, int64_t e) {
        for (int64_t g = b; g < e; ++g) {
            const T* in_g = in + g * r2 * plane;
            T* out_g = out + g * OH * OW;
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t ih = 0; ih < r; ++ih) {
                    T* dst = out_g + (h * r + ih) * OW;
                    const T* row = in_g + ih * r * plane + h * W;
                    if (r <= 8) {
                        const T* srcs[8];
                        for (int64_t iw = 0; iw < r; ++iw) srcs[iw] = row + iw * plane;
                        for (int64_t k = 0; k < W; ++k) {
                            T* d = dst + k * r;
                            for (int64_t iw = 0; iw < r; ++iw) d[iw] = srcs[iw][k];
                        }
                    } else {
                        for (int64_t iw = 0; iw < r; ++iw) {
                            const T* src = row + iw * plane;
                            T* d = dst + iw;
                            for (int64_t k = 0; k < W; ++k) d[k * r] = src[k];
                        }
                    }
                }
            }
        }
    });
}

Tensor pixel_shuffle_cpu(const Tensor& self, int64_t upscale_factor) {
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
    std::vector<int64_t> output_shape =
        static_cast<std::vector<int64_t>>(self.shape());
    output_shape.resize(output_shape.size() - 3);
    output_shape.push_back(input_channels / factor_squared);
    output_shape.push_back(output_height);
    output_shape.push_back(output_width);
    Tensor out = Tensor::empty(output_shape, self.dtype(), self.device());
    if (out.numel() == 0) return out;
    Tensor sc = self.contiguous();
    int64_t r = upscale_factor;
    int64_t C = input_channels / factor_squared;
    int64_t H = self.size(-2), W = self.size(-1);
    // The factor-2 case, which models use, writes each output row as the
    // interleave of two input rows, so it goes to the tier-compiled core
    // (cpu/ShapeOpsKernels.h) where the interleave has the tier's width.
    if (r == 2 && (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        const int64_t groups = self.numel() / (factor_squared * H * W);
        pixel_shuffle_r2_stub(DeviceType::CPU, sc.data_ptr(), out.data_ptr(),
                              groups, H, W, static_cast<int>(self.dtype()));
        return out;
    }
    const int64_t prefix = self.numel() / (C * factor_squared * H * W);
    switch (self.dtype()) {
#define TP_PS_ROW(ctype, name_) \
        case DType::name_: \
            pixel_shuffle_rows<ctype>( \
                reinterpret_cast<const ctype*>(sc.data_ptr()), \
                reinterpret_cast<ctype*>(out.data_ptr()), prefix, C, H, W, r); \
            break;
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_PS_ROW)
#undef TP_PS_ROW
        default: break;
    }
    return out;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"), noinline))
static void deinterleave2_f32_avx2(const float* __restrict src,
                                   float* __restrict dst0,
                                   float* __restrict dst1, int64_t W) {
    int64_t w = 0;
    for (; w + 8 <= W; w += 8) {
        const __m256 a = _mm256_loadu_ps(src + 2 * w);
        const __m256 b = _mm256_loadu_ps(src + 2 * w + 8);
        const __m256 ev_raw = _mm256_shuffle_ps(a, b, 0x88);
        const __m256 od_raw = _mm256_shuffle_ps(a, b, 0xDD);
        const __m256 ev = _mm256_castpd_ps(
            _mm256_permute4x64_pd(_mm256_castps_pd(ev_raw), 0xD8));
        const __m256 od = _mm256_castpd_ps(
            _mm256_permute4x64_pd(_mm256_castps_pd(od_raw), 0xD8));
        _mm256_storeu_ps(dst0 + w, ev);
        _mm256_storeu_ps(dst1 + w, od);
    }
    for (; w < W; ++w) {
        dst0[w] = src[2 * w];
        dst1[w] = src[2 * w + 1];
    }
}
#elif defined(__aarch64__)
static inline void deinterleave2_f32_neon(const float* __restrict src,
                                          float* __restrict dst0,
                                          float* __restrict dst1, int64_t W) {
    int64_t w = 0;
    for (; w + 8 <= W; w += 8) {
        const float32x4x2_t v0 = vld2q_f32(src + 2 * w);
        const float32x4x2_t v1 = vld2q_f32(src + 2 * w + 8);
        vst1q_f32(dst0 + w, v0.val[0]);
        vst1q_f32(dst1 + w, v0.val[1]);
        vst1q_f32(dst0 + w + 4, v1.val[0]);
        vst1q_f32(dst1 + w + 4, v1.val[1]);
    }
    for (; w + 4 <= W; w += 4) {
        const float32x4x2_t v = vld2q_f32(src + 2 * w);
        vst1q_f32(dst0 + w, v.val[0]);
        vst1q_f32(dst1 + w, v.val[1]);
    }
    for (; w < W; ++w) {
        dst0[w] = src[2 * w];
        dst1[w] = src[2 * w + 1];
    }
}
#endif

static inline void deinterleave2_f32(const float* __restrict src,
                                     float* __restrict dst0,
                                     float* __restrict dst1, int64_t W) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = ::tp_cpu_supports_avx2();
    if (has_avx2) {
        deinterleave2_f32_avx2(src, dst0, dst1, W);
        return;
    }
#elif defined(__aarch64__)
    deinterleave2_f32_neon(src, dst0, dst1, W);
    return;
#endif
    for (int64_t w = 0; w < W; ++w) {
        dst0[w] = src[2 * w];
        dst1[w] = src[2 * w + 1];
    }
}

Tensor pixel_unshuffle_cpu(const Tensor& self, int64_t downscale_factor) {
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
    std::vector<int64_t> output_shape =
        static_cast<std::vector<int64_t>>(self.shape());
    output_shape.resize(output_shape.size() - 3);
    output_shape.push_back(C * factor_squared);
    output_shape.push_back(H);
    output_shape.push_back(W);
    Tensor sc = self.contiguous();
    const int64_t total_elems = sc.numel();
    if (total_elems == 0) {
        return Tensor::empty(output_shape, sc.dtype(), sc.device());
    }
    if (r == 1) {
        return sc.clone().view(output_shape);
    }
    // Fast direct SIMD deinterleave for the common r == 2 Float32 case:
    // scans each contiguous input row once and writes both iw=0 and iw=1
    // output rows without building a 5D permuted strided view.
    if (r == 2 && sc.dtype() == DType::Float32) {
        Tensor out = Tensor::empty(output_shape, sc.dtype(), sc.device());
        const int64_t nc = total_elems / (4 * H * W);
        const float* src = sc.data_ptr<float>();
        float* dst = out.data_ptr<float>();
        const int64_t plane = H * W;
        const int64_t in_W = 2 * W;
        const int64_t in_plane = 2 * H * in_W;
        const int64_t total_h = nc * H;
        const int64_t grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(4 * W, 1));
        parallel_for(0, total_h, grain, [&](int64_t b, int64_t e) {
            for (int64_t idx = b; idx < e; ++idx) {
                const int64_t c_idx = idx / H;
                const int64_t h = idx % H;
                const float* sbase = src + c_idx * in_plane + (2 * h) * in_W;
                float* dbase = dst + (c_idx * 4) * plane + h * W;
                deinterleave2_f32(sbase, dbase, dbase + plane, W);
                deinterleave2_f32(sbase + in_W, dbase + 2 * plane, dbase + 3 * plane, W);
            }
        });
        return out;
    }
    std::vector<int64_t> vshape = static_cast<std::vector<int64_t>>(self.shape());
    vshape.resize(vshape.size() - 3);
    vshape.push_back(C);
    vshape.push_back(H);
    vshape.push_back(r);
    vshape.push_back(W);
    vshape.push_back(r);
    Tensor v = sc.view(vshape);
    const int64_t D = vshape.size();
    std::vector<int64_t> perm;
    for (int64_t i = 0; i + 5 < D; ++i) perm.push_back(i);
    perm.push_back(D - 5);
    perm.push_back(D - 3);
    perm.push_back(D - 1);
    perm.push_back(D - 4);
    perm.push_back(D - 2);
    return v.permute(perm).contiguous().view(output_shape);
}

Tensor channel_shuffle_cpu(const Tensor& self, int64_t groups) {
    if (isQuantizedType(self.dtype())) return quantized::with_quantizer(channel_shuffle_cpu(quantized::storage_view(self), groups), self);

    if (self.dim() <= 2) {
        TP_THROW(RuntimeError, "channel_shuffle expects input with more than 2 dimensions");
    }
    if (groups <= 0) {
        TP_THROW(RuntimeError, "channel_shuffle: groups must be positive, but got ", groups);
    }
    int64_t C = self.size(1);
    int64_t outer = 1;   // product of dims before cdim
    for (int64_t i = 0; i < 1; ++i) outer *= self.size(i);
    int64_t inner = 1;   // product of dims after cdim
    for (int64_t i = 2; i < self.dim(); ++i) inner *= self.size(i);
    if (C % groups) TP_THROW(RuntimeError, "channel_shuffle: channel dim not divisible by groups");
    int64_t cg = C / groups;
    Tensor sc_owned;
    const Tensor& sc = self.is_contiguous() ? self : (sc_owned = self.contiguous());
    Tensor out = empty_transform_output(sc);
    int64_t n = sc.numel();
    if (n == 0) return out;
    // Output channel c = j * groups + gi reads input channel gi * cg + j: the
    // (groups, cg) channel grid transposed.  The map is fixed for the whole
    // walk, so each (outer, channel) row of `inner` contiguous elements is one
    // block copy instead of a per-element division chain.
    int64_t src_stack[256];
    std::vector<int64_t> src_heap;
    int64_t* src_of_out = src_stack;
    if (C > 256) {
        src_heap.resize(static_cast<size_t>(C));
        src_of_out = src_heap.data();
    }
    for (int64_t c = 0; c < C; ++c) {
        int64_t j = c / groups, gi = c % groups;
        src_of_out[c] = gi * cg + j;
    }
    const char* in_base = static_cast<const char*>(sc.data_ptr());
    char* out_base = static_cast<char*>(out.data_ptr());
    const size_t row_bytes = static_cast<size_t>(inner) * sc.itemsize();
    const int64_t total_rows = outer * C;
    const int64_t row_grain = std::max<int64_t>(1, GRAIN_SIZE / std::max<int64_t>(inner, 1));
#if defined(__aarch64__)
    const size_t total_bytes = static_cast<size_t>(total_rows) * row_bytes;
    const bool use_nt = (total_bytes >= (size_t{2} << 20)) && (row_bytes >= 256u);
#endif
    parallel_for(0, total_rows, row_grain, [&](int64_t b, int64_t e) {
        int64_t li = b / C;
        int64_t c = b - li * C;
#if defined(__aarch64__)
        if (use_nt) {
            for (int64_t row = b; row < e; ++row) {
                copy_bytes_nt_aarch64_nofence(
                    out_base + static_cast<size_t>(row) * row_bytes,
                    in_base + static_cast<size_t>(li * C + src_of_out[c]) * row_bytes,
                    row_bytes);
                if (++c == C) { c = 0; ++li; }
            }
            asm volatile("dmb ishst" ::: "memory");
            return;
        }
#endif
        for (int64_t row = b; row < e; ++row) {
            std::memcpy(out_base + static_cast<size_t>(row) * row_bytes,
                        in_base + static_cast<size_t>(li * C + src_of_out[c]) * row_bytes,
                        row_bytes);
            if (++c == C) { c = 0; ++li; }
        }
    });
    return out;
}

Tensor unfold_cpu(const Tensor& self, int64_t dimension, int64_t size, int64_t step) {
    // unfold: an as_strided view.  wrap_scalar=true allows
    // dimension == 0 on 0-d tensors (max_size becomes 1).
    const int64_t nd = self.dim();
    dimension = wrap_dim_scalar(dimension, nd);

    std::vector<int64_t> sizes = static_cast<std::vector<int64_t>>(self.shape());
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

Tensor unfold_backward_cpu(const Tensor& grad, const std::vector<int64_t>& input_sizes,
                           int64_t dim, int64_t size, int64_t step) {
    // window's gradient back onto `dim`, accumulating where windows overlap
    // (step < size).  We gather over grad_input elements (race-free), which
    // degenerates to a plain copy when step >= size.
    if (step <= 0) TP_THROW(RuntimeError, "step is ", step, " but must be > 0");
    Tensor grad_input = Tensor::zeros(input_sizes, grad.dtype(), grad.device());
    const int64_t nd = static_cast<int64_t>(input_sizes.size());
    if (nd == 0) {
        // 0-d input: unfold appended a single axis; the lone element is hit once.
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
#define TP_UFB(ctype, name_) \
    case DType::name_: { \
        const ctype* gp = gc.data_ptr<ctype>(); \
        ctype* gip = grad_input.data_ptr<ctype>(); \
        parallel_for(0, total, GRAIN_SIZE, [&](int64_t b, int64_t e) { \
            for (int64_t t = b; t < e; ++t) { \
                int64_t inner_idx = t % inner; \
                int64_t rest = t / inner; \
                int64_t idx_dim = rest % input_dim_size; \
                int64_t outer_idx = rest / input_dim_size; \
                int64_t left = (idx_dim > size) ? (idx_dim - size) / step : 0; \
                if (!(left * step <= idx_dim && idx_dim < left * step + size)) ++left; \
                int64_t right = idx_dim / step; \
                if (right >= count) right = count - 1; \
                ctype acc{}; \
                for (int64_t fold = left; fold <= right; ++fold) { \
                    int64_t j = idx_dim - fold * step; \
                    acc += gp[((outer_idx * count + fold) * inner + inner_idx) * size + j]; \
                } \
                gip[t] = acc; \
            } \
        }); \
        break; \
    }
    switch (grad.dtype()) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX(TP_UFB)
        default: TP_THROW(TypeError, "unfold_backward: unsupported dtype");
    }
#undef TP_UFB
    return grad_input;
}

inline void check_scatter_source(const Tensor& target, const Tensor& src) {
    if (target.shape() != src.shape()) {
        TP_THROW(RuntimeError,
                 "expected src to have a size equal to the target slice");
    }
}

Tensor select_scatter_cpu(const Tensor& self, const Tensor& src, int64_t dim,
                          int64_t index) {
    dim = wrap_dim(dim, self.dim());
    Tensor output = detail::clone_impl(self);
    Tensor target = output.select(dim, index);
    check_scatter_source(target, src);
    target.copy_(src);
    return output;
}

Tensor slice_scatter_cpu(const Tensor& self, const Tensor& src, int64_t dim,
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
    Tensor output = detail::clone_impl(self);
    Tensor target = output.slice(dim, begin, finish, step);
    check_scatter_source(target, src);
    target.copy_(src);
    return output;
}

Tensor diagonal_scatter_cpu(const Tensor& self, const Tensor& src,
                            int64_t offset, int64_t dim1, int64_t dim2) {
    Tensor output = detail::clone_impl(self);
    Tensor target = output.diagonal(offset, dim1, dim2);
    check_scatter_source(target, src);
    target.copy_(src);
    return output;
}


// diag is diag_embed for a vector and a copy of the diagonal for a matrix, on
// any device, and it is differentiated through those.
Tensor diag_composite(const Tensor& self, int64_t diagonal) {
    if (self.dim() == 1) return tpx::ops::diag_embed(self, diagonal);
    if (self.dim() == 2) return tpx::ops::clone(tpx::ops::diagonal(self, diagonal));
    TP_THROW(RuntimeError, "diag(): Supports 1D or 2D tensors. Got ", self.dim(), "D");
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(Composite, ShapeOpsComposites) {
    m.impl("diag", diag_composite);
    m.impl("meshgrid", meshgrid_composite);
}

DEFINE_DISPATCH(pixel_shuffle_r2_stub);

TENSORPLAY_LIBRARY_IMPL(CPU, ShapeOpsKernels) {
    m.impl("trace", trace_cpu);
    m.impl("diag_embed", diag_embed_cpu);
    m.impl("narrow", narrow_cpu);
    m.impl("split_with_sizes", split_with_sizes_cpu);
    m.impl("roll", roll_cpu);
    m.impl("flip", flip_cpu);
    m.impl("rot90", rot90_cpu);
    m.impl("broadcast_tensors", broadcast_tensors_cpu);
    m.impl("block_diag", block_diag_cpu);
    m.impl("pixel_shuffle", pixel_shuffle_cpu);
    m.impl("pixel_unshuffle", pixel_unshuffle_cpu);
    m.impl("channel_shuffle", channel_shuffle_cpu);
    m.impl("unfold", unfold_cpu);
    m.impl("unfold_backward", unfold_backward_cpu);
    m.impl("select_scatter", select_scatter_cpu);
    m.impl("slice_scatter", slice_scatter_cpu);
    m.impl("diagonal_scatter", diagonal_scatter_cpu);
}

// The out-of-tree device slot shares the kernels above that only rewrite
// sizes, strides and storage offsets: they never read element data, so
// they serve any device whose tensors carry ordinary strided storage.
TENSORPLAY_LIBRARY_IMPL(PrivateUse1, ShapeOpsKernelsPrivateUse1) {
    m.impl("narrow", narrow_cpu);
    m.impl("split_with_sizes", split_with_sizes_cpu);
    m.impl("unfold", unfold_cpu);
}

} // namespace cpu
} // namespace tensorplay
