#include "Tensor.h"
#include "Dispatcher.h"
#include "Parallel.h"
#include "Scalar.h"
#include "TypePromotion.h"
#include "Utils.h"
#include "SparseKernels.h"
#include "Quantizer.h"
#include "backend/cpu/CopyKernelsCommon.h"
#include "cpu/vec/intrinsics.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <type_traits>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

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

namespace {

inline bool is_row_major_contiguous_fast(const Tensor& t) {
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

#if defined(__aarch64__)
static inline void copy_bytes_neon_128(char* __restrict dst,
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
            "stp %q0, %q1, [%4]\n\t"
            "stp %q2, %q3, [%4, #32]\n\t"
            :
            : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(p)
            : "memory");
        asm volatile(
            "stp %q0, %q1, [%4, #64]\n\t"
            "stp %q2, %q3, [%4, #96]\n\t"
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
            "stp %q0, %q1, [%4]\n\t"
            "stp %q2, %q3, [%4, #32]\n\t"
            :
            : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(p)
            : "memory");
    }
    if (i < nbytes) {
        std::memcpy(dst + i, src + i, nbytes - i);
    }
}
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void copy_fwd_avx512_copy(char* __restrict dst, const char* __restrict src,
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

__attribute__((target("avx512f"), noinline))
static void copy_bwd_lead512_avx512_copy(char* __restrict dst, const char* __restrict src,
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
static void copy_bwd_lead256_avx2_copy(char* __restrict dst, const char* __restrict src,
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

static inline void copy_bytes_x86_temporal_copy(char* __restrict dst,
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
        if (delta < 768u) copy_bwd_lead512_avx512_copy(dst, src, nbytes);
        else copy_fwd_avx512_copy(dst, src, nbytes);
        return;
    }
    if (has_avx2 && delta < 512u) {
        copy_bwd_lead256_avx2_copy(dst, src, nbytes);
        return;
    }
    std::memcpy(dst, src, nbytes);
}
#endif

inline void fast_copy_bytes(void* dst, const void* src, size_t nbytes) {
    if (nbytes == 0 || dst == src) return;
    const auto dst_addr = reinterpret_cast<uintptr_t>(dst);
    const auto src_addr = reinterpret_cast<uintptr_t>(src);
    const bool disjoint =
        dst_addr + nbytes <= src_addr || src_addr + nbytes <= dst_addr;
    if (!disjoint) {
        std::memmove(dst, src, nbytes);
        return;
    }
    constexpr size_t kParallelBytes = 131072;  // 128 KiB
    const int64_t nthreads = get_num_threads();
    auto* d = static_cast<char*>(dst);
    const auto* s = static_cast<const char*>(src);
    if (nbytes < kParallelBytes || nthreads <= 1 || in_parallel_region()) {
#if defined(__aarch64__)
        if (nbytes >= 65536u) {
            copy_bytes_neon_128(d, s, nbytes);
            return;
        }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        copy_bytes_x86_temporal_copy(d, s, nbytes);
        return;
#endif
        std::memcpy(dst, src, nbytes);
        return;
    }
    const int64_t max_chunks = static_cast<int64_t>(nbytes / 65536u);
    const int64_t nchunks = std::max<int64_t>(1, std::min<int64_t>(nthreads, max_chunks));
    if (nchunks <= 1) {
#if defined(__aarch64__)
        copy_bytes_neon_128(d, s, nbytes);
        return;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        copy_bytes_x86_temporal_copy(d, s, nbytes);
        return;
#else
        std::memcpy(dst, src, nbytes);
        return;
#endif
    }
    const size_t raw_chunk =
        (nbytes + static_cast<size_t>(nchunks) - 1u) / static_cast<size_t>(nchunks);
    const size_t chunk = (raw_chunk + 63u) & ~size_t(63u);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_temporal_x86 = (nbytes <= (size_t{32} << 20));
#endif
    parallel_for(0, nchunks, 1, [&](int64_t b, int64_t e) {
        const size_t off = static_cast<size_t>(b) * chunk;
        if (off >= nbytes) return;
        const size_t end_off = std::min(nbytes, static_cast<size_t>(e) * chunk);
#if defined(__aarch64__)
        copy_bytes_neon_128(d + off, s + off, end_off - off);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (use_temporal_x86) {
            copy_bytes_x86_temporal_copy(d + off, s + off, end_off - off);
        } else {
            std::memcpy(d + off, s + off, end_off - off);
        }
#else
        std::memcpy(d + off, s + off, end_off - off);
#endif
    });
}

// ---------------------------------------------------------------------------
// Cache-blocked batched 2-D transpose for NCHW<->NHWC, 3D/4D permute/movedim,
// and 2D matrix transpose (cached stores, zero NT-eviction / sfence overhead).
// Computes dst[b][r * ldb + c] = src[b][c * lda + r] for r in [0, M), c in [0, N).
// ---------------------------------------------------------------------------
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), always_inline))
static inline void transpose_tile16x16_u32_avx512(
        const uint32_t* __restrict s, int64_t lda,
        uint32_t* __restrict d, int64_t ldb) {
    const auto* sf = reinterpret_cast<const float*>(s);
    auto* df = reinterpret_cast<float*>(d);
    const __m512 r0  = _mm512_loadu_ps(sf +  0 * lda);
    const __m512 r1  = _mm512_loadu_ps(sf +  1 * lda);
    const __m512 r2  = _mm512_loadu_ps(sf +  2 * lda);
    const __m512 r3  = _mm512_loadu_ps(sf +  3 * lda);
    const __m512 r4  = _mm512_loadu_ps(sf +  4 * lda);
    const __m512 r5  = _mm512_loadu_ps(sf +  5 * lda);
    const __m512 r6  = _mm512_loadu_ps(sf +  6 * lda);
    const __m512 r7  = _mm512_loadu_ps(sf +  7 * lda);
    const __m512 r8  = _mm512_loadu_ps(sf +  8 * lda);
    const __m512 r9  = _mm512_loadu_ps(sf +  9 * lda);
    const __m512 r10 = _mm512_loadu_ps(sf + 10 * lda);
    const __m512 r11 = _mm512_loadu_ps(sf + 11 * lda);
    const __m512 r12 = _mm512_loadu_ps(sf + 12 * lda);
    const __m512 r13 = _mm512_loadu_ps(sf + 13 * lda);
    const __m512 r14 = _mm512_loadu_ps(sf + 14 * lda);
    const __m512 r15 = _mm512_loadu_ps(sf + 15 * lda);

    const __m512 t0  = _mm512_unpacklo_ps(r0,  r1);
    const __m512 t1  = _mm512_unpackhi_ps(r0,  r1);
    const __m512 t2  = _mm512_unpacklo_ps(r2,  r3);
    const __m512 t3  = _mm512_unpackhi_ps(r2,  r3);
    const __m512 t4  = _mm512_unpacklo_ps(r4,  r5);
    const __m512 t5  = _mm512_unpackhi_ps(r4,  r5);
    const __m512 t6  = _mm512_unpacklo_ps(r6,  r7);
    const __m512 t7  = _mm512_unpackhi_ps(r6,  r7);
    const __m512 t8  = _mm512_unpacklo_ps(r8,  r9);
    const __m512 t9  = _mm512_unpackhi_ps(r8,  r9);
    const __m512 t10 = _mm512_unpacklo_ps(r10, r11);
    const __m512 t11 = _mm512_unpackhi_ps(r10, r11);
    const __m512 t12 = _mm512_unpacklo_ps(r12, r13);
    const __m512 t13 = _mm512_unpackhi_ps(r12, r13);
    const __m512 t14 = _mm512_unpacklo_ps(r14, r15);
    const __m512 t15 = _mm512_unpackhi_ps(r14, r15);

    const __m512 u0  = _mm512_shuffle_ps(t0,  t2,  _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 u1  = _mm512_shuffle_ps(t0,  t2,  _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 u2  = _mm512_shuffle_ps(t1,  t3,  _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 u3  = _mm512_shuffle_ps(t1,  t3,  _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 u4  = _mm512_shuffle_ps(t4,  t6,  _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 u5  = _mm512_shuffle_ps(t4,  t6,  _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 u6  = _mm512_shuffle_ps(t5,  t7,  _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 u7  = _mm512_shuffle_ps(t5,  t7,  _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 u8  = _mm512_shuffle_ps(t8,  t10, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 u9  = _mm512_shuffle_ps(t8,  t10, _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 u10 = _mm512_shuffle_ps(t9,  t11, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 u11 = _mm512_shuffle_ps(t9,  t11, _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 u12 = _mm512_shuffle_ps(t12, t14, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 u13 = _mm512_shuffle_ps(t12, t14, _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 u14 = _mm512_shuffle_ps(t13, t15, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 u15 = _mm512_shuffle_ps(t13, t15, _MM_SHUFFLE(3, 2, 3, 2));

    // Transpose the 4x4 grid of 128-bit lanes across groups (0,4,8,12) + p.
    const __m512 v0  = _mm512_shuffle_f32x4(u0,  u4,  0x88);
    const __m512 v1  = _mm512_shuffle_f32x4(u0,  u4,  0xDD);
    const __m512 v2  = _mm512_shuffle_f32x4(u8,  u12, 0x88);
    const __m512 v3  = _mm512_shuffle_f32x4(u8,  u12, 0xDD);
    _mm512_storeu_ps(df +  0 * ldb, _mm512_shuffle_f32x4(v0, v2, 0x88));
    _mm512_storeu_ps(df +  4 * ldb, _mm512_shuffle_f32x4(v1, v3, 0x88));
    _mm512_storeu_ps(df +  8 * ldb, _mm512_shuffle_f32x4(v0, v2, 0xDD));
    _mm512_storeu_ps(df + 12 * ldb, _mm512_shuffle_f32x4(v1, v3, 0xDD));

    const __m512 v4  = _mm512_shuffle_f32x4(u1,  u5,  0x88);
    const __m512 v5  = _mm512_shuffle_f32x4(u1,  u5,  0xDD);
    const __m512 v6  = _mm512_shuffle_f32x4(u9,  u13, 0x88);
    const __m512 v7  = _mm512_shuffle_f32x4(u9,  u13, 0xDD);
    _mm512_storeu_ps(df +  1 * ldb, _mm512_shuffle_f32x4(v4, v6, 0x88));
    _mm512_storeu_ps(df +  5 * ldb, _mm512_shuffle_f32x4(v5, v7, 0x88));
    _mm512_storeu_ps(df +  9 * ldb, _mm512_shuffle_f32x4(v4, v6, 0xDD));
    _mm512_storeu_ps(df + 13 * ldb, _mm512_shuffle_f32x4(v5, v7, 0xDD));

    const __m512 v8  = _mm512_shuffle_f32x4(u2,  u6,  0x88);
    const __m512 v9  = _mm512_shuffle_f32x4(u2,  u6,  0xDD);
    const __m512 v10 = _mm512_shuffle_f32x4(u10, u14, 0x88);
    const __m512 v11 = _mm512_shuffle_f32x4(u10, u14, 0xDD);
    _mm512_storeu_ps(df +  2 * ldb, _mm512_shuffle_f32x4(v8, v10, 0x88));
    _mm512_storeu_ps(df +  6 * ldb, _mm512_shuffle_f32x4(v9, v11, 0x88));
    _mm512_storeu_ps(df + 10 * ldb, _mm512_shuffle_f32x4(v8, v10, 0xDD));
    _mm512_storeu_ps(df + 14 * ldb, _mm512_shuffle_f32x4(v9, v11, 0xDD));

    const __m512 v12 = _mm512_shuffle_f32x4(u3,  u7,  0x88);
    const __m512 v13 = _mm512_shuffle_f32x4(u3,  u7,  0xDD);
    const __m512 v14 = _mm512_shuffle_f32x4(u11, u15, 0x88);
    const __m512 v15 = _mm512_shuffle_f32x4(u11, u15, 0xDD);
    _mm512_storeu_ps(df +  3 * ldb, _mm512_shuffle_f32x4(v12, v14, 0x88));
    _mm512_storeu_ps(df +  7 * ldb, _mm512_shuffle_f32x4(v13, v15, 0x88));
    _mm512_storeu_ps(df + 11 * ldb, _mm512_shuffle_f32x4(v12, v14, 0xDD));
    _mm512_storeu_ps(df + 15 * ldb, _mm512_shuffle_f32x4(v13, v15, 0xDD));
}

__attribute__((target("avx512f"), noinline))
static void transpose_strip_u32_avx512(
        uint32_t* __restrict dst, int64_t ldb,
        const uint32_t* __restrict src, int64_t lda,
        int64_t r0, int64_t r1, int64_t N) {
    alignas(64) uint32_t tile[16 * 16];
    const bool direct_store = (ldb <= 128);
    int64_t r = r0;
    for (; r + 16 <= r1; r += 16) {
        int64_t c = 0;
        if (direct_store) {
            for (; c + 16 <= N; c += 16) {
                transpose_tile16x16_u32_avx512(
                    src + c * lda + r, lda, dst + r * ldb + c, ldb);
            }
        } else {
            for (; c + 16 <= N; c += 16) {
                transpose_tile16x16_u32_avx512(
                    src + c * lda + r, lda, tile, 16);
                for (int64_t k = 0; k < 16; ++k) {
                    _mm512_storeu_si512(
                        reinterpret_cast<void*>(dst + (r + k) * ldb + c),
                        _mm512_load_si512(reinterpret_cast<const void*>(tile + k * 16)));
                }
            }
        }
        if (c < N) {
            const int64_t nc = N - c;
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint32_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < 16; ++rr) tile[rr * 16 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < 16; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 16,
                            static_cast<size_t>(nc) * sizeof(uint32_t));
            }
        }
    }
    if (r < r1) {
        const int64_t nr = r1 - r;
        for (int64_t c = 0; c < N; c += 16) {
            const int64_t nc = std::min<int64_t>(16, N - c);
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint32_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < nr; ++rr) tile[rr * 16 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < nr; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 16,
                            static_cast<size_t>(nc) * sizeof(uint32_t));
            }
        }
    }
}

__attribute__((target("avx2"), always_inline))
static inline void transpose_tile8x8_u32_avx2(
        const uint32_t* __restrict s, int64_t lda,
        uint32_t* __restrict d, int64_t ldb) {
    const auto* sf = reinterpret_cast<const float*>(s);
    auto* df = reinterpret_cast<float*>(d);
    const __m256 r0 = _mm256_loadu_ps(sf + 0 * lda);
    const __m256 r1 = _mm256_loadu_ps(sf + 1 * lda);
    const __m256 r2 = _mm256_loadu_ps(sf + 2 * lda);
    const __m256 r3 = _mm256_loadu_ps(sf + 3 * lda);
    const __m256 r4 = _mm256_loadu_ps(sf + 4 * lda);
    const __m256 r5 = _mm256_loadu_ps(sf + 5 * lda);
    const __m256 r6 = _mm256_loadu_ps(sf + 6 * lda);
    const __m256 r7 = _mm256_loadu_ps(sf + 7 * lda);

    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(df + 0 * ldb, _mm256_permute2f128_ps(u0, u4, 0x20));
    _mm256_storeu_ps(df + 1 * ldb, _mm256_permute2f128_ps(u1, u5, 0x20));
    _mm256_storeu_ps(df + 2 * ldb, _mm256_permute2f128_ps(u2, u6, 0x20));
    _mm256_storeu_ps(df + 3 * ldb, _mm256_permute2f128_ps(u3, u7, 0x20));
    _mm256_storeu_ps(df + 4 * ldb, _mm256_permute2f128_ps(u0, u4, 0x31));
    _mm256_storeu_ps(df + 5 * ldb, _mm256_permute2f128_ps(u1, u5, 0x31));
    _mm256_storeu_ps(df + 6 * ldb, _mm256_permute2f128_ps(u2, u6, 0x31));
    _mm256_storeu_ps(df + 7 * ldb, _mm256_permute2f128_ps(u3, u7, 0x31));
}

__attribute__((target("avx2"), noinline))
static void transpose_strip_u32_avx2(
        uint32_t* __restrict dst, int64_t ldb,
        const uint32_t* __restrict src, int64_t lda,
        int64_t r0, int64_t r1, int64_t N) {
    alignas(64) uint32_t tile[16 * 16];
    const bool direct_store = (ldb <= 128);
    int64_t r = r0;
    for (; r + 16 <= r1; r += 16) {
        int64_t c = 0;
        for (; c + 16 <= N; c += 16) {
            if (direct_store) {
                transpose_tile8x8_u32_avx2(src + (c + 0) * lda + (r + 0), lda, dst + (r + 0) * ldb + (c + 0), ldb);
                transpose_tile8x8_u32_avx2(src + (c + 0) * lda + (r + 8), lda, dst + (r + 8) * ldb + (c + 0), ldb);
                transpose_tile8x8_u32_avx2(src + (c + 8) * lda + (r + 0), lda, dst + (r + 0) * ldb + (c + 8), ldb);
                transpose_tile8x8_u32_avx2(src + (c + 8) * lda + (r + 8), lda, dst + (r + 8) * ldb + (c + 8), ldb);
            } else {
                transpose_tile8x8_u32_avx2(src + (c + 0) * lda + (r + 0), lda, tile + 0 * 16 + 0, 16);
                transpose_tile8x8_u32_avx2(src + (c + 0) * lda + (r + 8), lda, tile + 8 * 16 + 0, 16);
                transpose_tile8x8_u32_avx2(src + (c + 8) * lda + (r + 0), lda, tile + 0 * 16 + 8, 16);
                transpose_tile8x8_u32_avx2(src + (c + 8) * lda + (r + 8), lda, tile + 8 * 16 + 8, 16);
                for (int64_t k = 0; k < 16; ++k) {
                    std::memcpy(dst + (r + k) * ldb + c, tile + k * 16,
                                16 * sizeof(uint32_t));
                }
            }
        }
        if (c < N) {
            const int64_t nc = N - c;
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint32_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < 16; ++rr) tile[rr * 16 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < 16; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 16,
                            static_cast<size_t>(nc) * sizeof(uint32_t));
            }
        }
    }
    if (r < r1) {
        const int64_t nr = r1 - r;
        for (int64_t c = 0; c < N; c += 16) {
            const int64_t nc = std::min<int64_t>(16, N - c);
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint32_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < nr; ++rr) tile[rr * 16 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < nr; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 16,
                            static_cast<size_t>(nc) * sizeof(uint32_t));
            }
        }
    }
}

__attribute__((target("avx2"), always_inline))
static inline void transpose_tile4x4_u64_avx2(
        const uint64_t* __restrict s, int64_t lda,
        uint64_t* __restrict d, int64_t ldb) {
    const auto* sd = reinterpret_cast<const double*>(s);
    auto* dd = reinterpret_cast<double*>(d);
    const __m256d r0 = _mm256_loadu_pd(sd + 0 * lda);
    const __m256d r1 = _mm256_loadu_pd(sd + 1 * lda);
    const __m256d r2 = _mm256_loadu_pd(sd + 2 * lda);
    const __m256d r3 = _mm256_loadu_pd(sd + 3 * lda);
    const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
    const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
    const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
    const __m256d t3 = _mm256_unpackhi_pd(r2, r3);
    _mm256_storeu_pd(dd + 0 * ldb, _mm256_permute2f128_pd(t0, t2, 0x20));
    _mm256_storeu_pd(dd + 1 * ldb, _mm256_permute2f128_pd(t1, t3, 0x20));
    _mm256_storeu_pd(dd + 2 * ldb, _mm256_permute2f128_pd(t0, t2, 0x31));
    _mm256_storeu_pd(dd + 3 * ldb, _mm256_permute2f128_pd(t1, t3, 0x31));
}

__attribute__((target("avx2"), noinline))
static void transpose_strip_u64_avx2(
        uint64_t* __restrict dst, int64_t ldb,
        const uint64_t* __restrict src, int64_t lda,
        int64_t r0, int64_t r1, int64_t N) {
    alignas(64) uint64_t tile[8 * 8];
    int64_t r = r0;
    for (; r + 8 <= r1; r += 8) {
        int64_t c = 0;
        for (; c + 8 <= N; c += 8) {
            transpose_tile4x4_u64_avx2(src + (c + 0) * lda + (r + 0), lda, tile + 0 * 8 + 0, 8);
            transpose_tile4x4_u64_avx2(src + (c + 0) * lda + (r + 4), lda, tile + 4 * 8 + 0, 8);
            transpose_tile4x4_u64_avx2(src + (c + 4) * lda + (r + 0), lda, tile + 0 * 8 + 4, 8);
            transpose_tile4x4_u64_avx2(src + (c + 4) * lda + (r + 4), lda, tile + 4 * 8 + 4, 8);
            for (int64_t k = 0; k < 8; ++k) {
                std::memcpy(dst + (r + k) * ldb + c, tile + k * 8, 8 * sizeof(uint64_t));
            }
        }
        if (c < N) {
            const int64_t nc = N - c;
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint64_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < 8; ++rr) tile[rr * 8 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < 8; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 8,
                            static_cast<size_t>(nc) * sizeof(uint64_t));
            }
        }
    }
    if (r < r1) {
        const int64_t nr = r1 - r;
        for (int64_t c = 0; c < N; c += 8) {
            const int64_t nc = std::min<int64_t>(8, N - c);
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint64_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < nr; ++rr) tile[rr * 8 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < nr; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 8,
                            static_cast<size_t>(nc) * sizeof(uint64_t));
            }
        }
    }
}
#elif defined(__aarch64__)
static inline void transpose_tile4x4_u32_neon(
        const uint32_t* __restrict s, int64_t lda,
        uint32_t* __restrict d, int64_t ldb) {
    const uint32x4_t r0 = vld1q_u32(s + 0 * lda);
    const uint32x4_t r1 = vld1q_u32(s + 1 * lda);
    const uint32x4_t r2 = vld1q_u32(s + 2 * lda);
    const uint32x4_t r3 = vld1q_u32(s + 3 * lda);
    const uint32x4_t t0 = vtrn1q_u32(r0, r1);
    const uint32x4_t t1 = vtrn2q_u32(r0, r1);
    const uint32x4_t t2 = vtrn1q_u32(r2, r3);
    const uint32x4_t t3 = vtrn2q_u32(r2, r3);
    vst1q_u32(d + 0 * ldb, vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_u32(d + 1 * ldb, vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
    vst1q_u32(d + 2 * ldb, vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_u32(d + 3 * ldb, vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
}

static void transpose_strip_u32_neon(
        uint32_t* __restrict dst, int64_t ldb,
        const uint32_t* __restrict src, int64_t lda,
        int64_t r0, int64_t r1, int64_t N) {
    alignas(64) uint32_t tile[16 * 16];
    int64_t r = r0;
    for (; r + 16 <= r1; r += 16) {
        int64_t c = 0;
        for (; c + 16 <= N; c += 16) {
            // Read complete 64-byte cache lines along each source channel
            // (cb outer, rb inner) into the 1 KB L1 tile, then write out
            // 16 contiguous 64-byte destination cache lines.
            for (int64_t cb = 0; cb < 16; cb += 4) {
                for (int64_t rb = 0; rb < 16; rb += 4) {
                    transpose_tile4x4_u32_neon(
                        src + (c + cb) * lda + (r + rb), lda,
                        tile + rb * 16 + cb, 16);
                }
            }
            for (int64_t k = 0; k < 16; ++k) {
                uint32_t* dk = dst + (r + k) * ldb + c;
                const uint32_t* tk = tile + k * 16;
                vst1q_u32(dk +  0, vld1q_u32(tk +  0));
                vst1q_u32(dk +  4, vld1q_u32(tk +  4));
                vst1q_u32(dk +  8, vld1q_u32(tk +  8));
                vst1q_u32(dk + 12, vld1q_u32(tk + 12));
            }
        }
        if (c < N) {
            const int64_t nc = N - c;
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint32_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < 16; ++rr) tile[rr * 16 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < 16; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 16,
                            static_cast<size_t>(nc) * sizeof(uint32_t));
            }
        }
    }
    if (r < r1) {
        const int64_t nr = r1 - r;
        for (int64_t c = 0; c < N; c += 16) {
            const int64_t nc = std::min<int64_t>(16, N - c);
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint32_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < nr; ++rr) tile[rr * 16 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < nr; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 16,
                            static_cast<size_t>(nc) * sizeof(uint32_t));
            }
        }
    }
}

static void transpose_strip_u64_neon(
        uint64_t* __restrict dst, int64_t ldb,
        const uint64_t* __restrict src, int64_t lda,
        int64_t r0, int64_t r1, int64_t N) {
    alignas(64) uint64_t tile[8 * 8];
    int64_t r = r0;
    for (; r + 8 <= r1; r += 8) {
        int64_t c = 0;
        for (; c + 8 <= N; c += 8) {
            for (int64_t cb = 0; cb < 8; cb += 2) {
                for (int64_t rb = 0; rb < 8; rb += 2) {
                    const uint64x2_t v0 = vld1q_u64(src + (c + cb) * lda + (r + rb));
                    const uint64x2_t v1 = vld1q_u64(src + (c + cb + 1) * lda + (r + rb));
                    vst1q_u64(tile + (rb + 0) * 8 + cb, vtrn1q_u64(v0, v1));
                    vst1q_u64(tile + (rb + 1) * 8 + cb, vtrn2q_u64(v0, v1));
                }
            }
            for (int64_t k = 0; k < 8; ++k) {
                uint64_t* dk = dst + (r + k) * ldb + c;
                const uint64_t* tk = tile + k * 8;
                vst1q_u64(dk + 0, vld1q_u64(tk + 0));
                vst1q_u64(dk + 2, vld1q_u64(tk + 2));
                vst1q_u64(dk + 4, vld1q_u64(tk + 4));
                vst1q_u64(dk + 6, vld1q_u64(tk + 6));
            }
        }
        if (c < N) {
            const int64_t nc = N - c;
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint64_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < 8; ++rr) tile[rr * 8 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < 8; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 8,
                            static_cast<size_t>(nc) * sizeof(uint64_t));
            }
        }
    }
    if (r < r1) {
        const int64_t nr = r1 - r;
        for (int64_t c = 0; c < N; c += 8) {
            const int64_t nc = std::min<int64_t>(8, N - c);
            for (int64_t cc = 0; cc < nc; ++cc) {
                const uint64_t* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < nr; ++rr) tile[rr * 8 + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < nr; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * 8,
                            static_cast<size_t>(nc) * sizeof(uint64_t));
            }
        }
    }
}
#endif

template <typename ElemT, int64_t Block>
static void transpose_strip_scalar(
        ElemT* __restrict dst, int64_t ldb,
        const ElemT* __restrict src, int64_t lda,
        int64_t r0, int64_t r1, int64_t N) {
    alignas(64) ElemT tile[Block * Block];
    for (int64_t r = r0; r < r1; r += Block) {
        const int64_t nr = std::min<int64_t>(Block, r1 - r);
        for (int64_t c = 0; c < N; c += Block) {
            const int64_t nc = std::min<int64_t>(Block, N - c);
            for (int64_t cc = 0; cc < nc; ++cc) {
                const ElemT* sc = src + (c + cc) * lda + r;
                for (int64_t rr = 0; rr < nr; ++rr) tile[rr * Block + cc] = sc[rr];
            }
            for (int64_t rr = 0; rr < nr; ++rr) {
                std::memcpy(dst + (r + rr) * ldb + c, tile + rr * Block,
                            static_cast<size_t>(nc) * sizeof(ElemT));
            }
        }
    }
}

static bool try_batched_transpose_copy(Tensor& self, const Tensor& src) {
    if (self.dtype() != src.dtype() || self.sizes() != src.sizes()) return false;
    const size_t elem_size = self.itemsize();
    if (elem_size != 4 && elem_size != 8 && elem_size != 2) return false;
    const int64_t ndim = self.dim();
    if (ndim < 2 || ndim > 16) return false;

    const IntArrayRef sz_ref = self.sizes();
    const IntArrayRef ds_ref = self.unsafeGetTensorImpl()->strides();
    const IntArrayRef ss_ref = src.unsafeGetTensorImpl()->strides();

    // Drop singleton dims and coalesce adjacent regular dims on stack.
    int64_t sz[16], ds[16], ss[16];
    int m = 0;
    for (int64_t i = 0; i < ndim; ++i) {
        const int64_t s = sz_ref[i];
        if (s == 1) continue;
        if (s == 0) return true;
        if (m > 0 &&
            ds[m - 1] == s * ds_ref[i] &&
            ss[m - 1] == s * ss_ref[i]) {
            sz[m - 1] *= s;
            ds[m - 1] = ds_ref[i];
            ss[m - 1] = ss_ref[i];
        } else {
            sz[m] = s;
            ds[m] = ds_ref[i];
            ss[m] = ss_ref[i];
            ++m;
        }
    }
    if (m < 2 || m > 3) return false;

    int64_t B = 1, db = 0, sb = 0;
    int64_t M = 0, N = 0, ldb = 0, lda = 0;
    if (m == 2) {
        if (ds[1] != 1 || ss[0] != 1) return false;
        M = sz[0];
        N = sz[1];
        ldb = ds[0];
        lda = ss[1];
    } else {
        // m == 3: [B, M, N] where each batch slice transposes (N, M) -> (M, N).
        if (ds[2] != 1 || ss[1] != 1) return false;
        B = sz[0];
        db = ds[0];
        sb = ss[0];
        M = sz[1];
        N = sz[2];
        ldb = ds[1];
        lda = ss[2];
    }
    if (ldb < N || lda < M || db < 0 || sb < 0) return false;
    if (B > 1 && db < (M - 1) * ldb + N) return false;
    if (B * M * N < 256) return false;

    // Require disjoint byte ranges to avoid aliasing hazards on in-place views.
    const auto dst_addr = reinterpret_cast<uintptr_t>(self.data_ptr());
    const auto src_addr = reinterpret_cast<uintptr_t>(src.data_ptr());
    const size_t dst_span =
        static_cast<size_t>((B - 1) * db + (M - 1) * ldb + N) * elem_size;
    const size_t src_span =
        static_cast<size_t>((B - 1) * sb + (N - 1) * lda + M) * elem_size;
    if (!(dst_addr + dst_span <= src_addr || src_addr + src_span <= dst_addr)) {
        return false;
    }

    const int64_t nthreads = get_num_threads();
    const bool allow_parallel =
        (static_cast<size_t>(B * M * N) * elem_size >= 65536u) &&
        (nthreads > 1) && !in_parallel_region();

    auto dispatch_strip = [&](int64_t b_idx, int64_t r0, int64_t r1) {
        if (elem_size == 4) {
            auto* d = static_cast<uint32_t*>(self.data_ptr()) + b_idx * db;
            const auto* s = static_cast<const uint32_t*>(src.data_ptr()) + b_idx * sb;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            static const bool has_avx512 = ::tp_cpu_supports_avx512();
            static const bool has_avx2 = ::tp_cpu_supports_avx2();
            if (has_avx512) {
                transpose_strip_u32_avx512(d, ldb, s, lda, r0, r1, N);
                return;
            }
            if (has_avx2) {
                transpose_strip_u32_avx2(d, ldb, s, lda, r0, r1, N);
                return;
            }
#elif defined(__aarch64__)
            transpose_strip_u32_neon(d, ldb, s, lda, r0, r1, N);
            return;
#endif
            transpose_strip_scalar<uint32_t, 16>(d, ldb, s, lda, r0, r1, N);
        } else if (elem_size == 8) {
            auto* d = static_cast<uint64_t*>(self.data_ptr()) + b_idx * db;
            const auto* s = static_cast<const uint64_t*>(src.data_ptr()) + b_idx * sb;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            static const bool has_avx2 = ::tp_cpu_supports_avx2();
            if (has_avx2) {
                transpose_strip_u64_avx2(d, ldb, s, lda, r0, r1, N);
                return;
            }
#elif defined(__aarch64__)
            transpose_strip_u64_neon(d, ldb, s, lda, r0, r1, N);
            return;
#endif
            transpose_strip_scalar<uint64_t, 8>(d, ldb, s, lda, r0, r1, N);
        } else {
            auto* d = static_cast<uint16_t*>(self.data_ptr()) + b_idx * db;
            const auto* s = static_cast<const uint16_t*>(src.data_ptr()) + b_idx * sb;
            transpose_strip_scalar<uint16_t, 16>(d, ldb, s, lda, r0, r1, N);
        }
    };

    if (!allow_parallel) {
        for (int64_t b = 0; b < B; ++b) {
            dispatch_strip(b, 0, M);
        }
        return true;
    }

    if (B >= nthreads * 2) {
        parallel_for(0, B, 1, [&](int64_t bb, int64_t be) {
            for (int64_t b = bb; b < be; ++b) {
                dispatch_strip(b, 0, M);
            }
        });
        return true;
    }

    const int64_t strip_h = (elem_size == 8) ? 8 : 16;
    const int64_t strips_per_batch = (M + strip_h - 1) / strip_h;
    const int64_t total_strips = B * strips_per_batch;
    const int64_t grain = std::max<int64_t>(
        1, static_cast<int64_t>(32768u / std::max<size_t>(static_cast<size_t>(strip_h * N) * elem_size, 1u)));
    parallel_for(0, total_strips, grain, [&](int64_t sb_idx, int64_t se_idx) {
        int64_t idx = sb_idx;
        while (idx < se_idx) {
            const int64_t b = idx / strips_per_batch;
            const int64_t s0 = idx - b * strips_per_batch;
            const int64_t s1 = std::min(strips_per_batch, s0 + (se_idx - idx));
            const int64_t r0 = s0 * strip_h;
            const int64_t r1 = std::min(M, s1 * strip_h);
            dispatch_strip(b, r0, r1);
            idx += (s1 - s0);
        }
    });
    return true;
}

// ---------------------------------------------------------------------------
// SIMD count + branchless compress-store helpers for masked_select_cpu
// ---------------------------------------------------------------------------
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw,popcnt"), noinline))
static int64_t count_mask_avx512(const uint8_t* m, int64_t begin, int64_t end) {
    const __m512i zero = _mm512_setzero_si512();
    int64_t cnt = 0;
    int64_t i = begin;
    for (; i + 64 <= end; i += 64) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(m + i));
        const uint64_t k = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(v, zero));
        cnt += __builtin_popcountll(k);
    }
    for (; i < end; ++i) cnt += (m[i] != 0);
    return cnt;
}

__attribute__((target("avx2,popcnt"), noinline))
static int64_t count_mask_avx2(const uint8_t* m, int64_t begin, int64_t end) {
    const __m256i zero = _mm256_setzero_si256();
    int64_t cnt = 0;
    int64_t i = begin;
    for (; i + 32 <= end; i += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m + i));
        const uint32_t eq = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)));
        cnt += __builtin_popcount(~eq);
    }
    for (; i < end; ++i) cnt += (m[i] != 0);
    return cnt;
}

__attribute__((target("avx512f,avx512bw,popcnt"), noinline))
static void compress_u32_avx512(const uint32_t* __restrict src,
                                const uint8_t* __restrict m,
                                int64_t begin, int64_t end,
                                uint32_t* __restrict out,
                                uint32_t* __restrict out_end) {
    const __m512i zero = _mm512_setzero_si512();
    const auto* sf = reinterpret_cast<const float*>(src);
    auto* df = reinterpret_cast<float*>(out);
    auto* df_end = reinterpret_cast<float*>(out_end);
    int64_t i = begin;
    for (; i + 64 <= end && df < df_end; i += 64) {
        const __m512i mv = _mm512_loadu_si512(reinterpret_cast<const void*>(m + i));
        const uint64_t k64 = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(mv, zero));
        if (k64 == 0) continue;
        if (k64 == ~uint64_t(0)) {
            _mm512_storeu_ps(df +  0, _mm512_loadu_ps(sf + i +  0));
            _mm512_storeu_ps(df + 16, _mm512_loadu_ps(sf + i + 16));
            _mm512_storeu_ps(df + 32, _mm512_loadu_ps(sf + i + 32));
            _mm512_storeu_ps(df + 48, _mm512_loadu_ps(sf + i + 48));
            df += 64;
            continue;
        }
        const __mmask16 k0 = static_cast<__mmask16>(k64 & 0xFFFFu);
        const __mmask16 k1 = static_cast<__mmask16>((k64 >> 16) & 0xFFFFu);
        const __mmask16 k2 = static_cast<__mmask16>((k64 >> 32) & 0xFFFFu);
        const __mmask16 k3 = static_cast<__mmask16>(k64 >> 48);
        if (k0) {
            _mm512_mask_compressstoreu_ps(df, k0, _mm512_loadu_ps(sf + i + 0));
            df += __builtin_popcount(k0);
        }
        if (k1) {
            _mm512_mask_compressstoreu_ps(df, k1, _mm512_loadu_ps(sf + i + 16));
            df += __builtin_popcount(k1);
        }
        if (k2) {
            _mm512_mask_compressstoreu_ps(df, k2, _mm512_loadu_ps(sf + i + 32));
            df += __builtin_popcount(k2);
        }
        if (k3) {
            _mm512_mask_compressstoreu_ps(df, k3, _mm512_loadu_ps(sf + i + 48));
            df += __builtin_popcount(k3);
        }
    }
    for (; i < end && df < df_end; ++i) {
        *df = sf[i];
        df += (m[i] != 0);
    }
}

__attribute__((target("avx512f,avx512bw,popcnt"), noinline))
static void compress_u64_avx512(const uint64_t* __restrict src,
                                const uint8_t* __restrict m,
                                int64_t begin, int64_t end,
                                uint64_t* __restrict out,
                                uint64_t* __restrict out_end) {
    const __m512i zero = _mm512_setzero_si512();
    const auto* sd = reinterpret_cast<const double*>(src);
    auto* dd = reinterpret_cast<double*>(out);
    auto* dd_end = reinterpret_cast<double*>(out_end);
    int64_t i = begin;
    for (; i + 64 <= end && dd < dd_end; i += 64) {
        const __m512i mv = _mm512_loadu_si512(reinterpret_cast<const void*>(m + i));
        const uint64_t k64 = static_cast<uint64_t>(_mm512_cmpneq_epi8_mask(mv, zero));
        if (k64 == 0) continue;
        for (int g = 0; g < 8; ++g) {
            const __mmask8 kg = static_cast<__mmask8>((k64 >> (g * 8)) & 0xFFu);
            if (kg) {
                _mm512_mask_compressstoreu_pd(dd, kg, _mm512_loadu_pd(sd + i + g * 8));
                dd += __builtin_popcount(kg);
            }
        }
    }
    for (; i < end && dd < dd_end; ++i) {
        *dd = sd[i];
        dd += (m[i] != 0);
    }
}

static const std::array<std::array<int32_t, 8>, 256>& avx2_compress_lut8() {
    static const std::array<std::array<int32_t, 8>, 256> lut = []() {
        std::array<std::array<int32_t, 8>, 256> t{};
        for (int mask = 0; mask < 256; ++mask) {
            int pos = 0;
            for (int bit = 0; bit < 8; ++bit) {
                if (mask & (1 << bit)) t[static_cast<size_t>(mask)][static_cast<size_t>(pos++)] = bit;
            }
            while (pos < 8) t[static_cast<size_t>(mask)][static_cast<size_t>(pos++)] = 0;
        }
        return t;
    }();
    return lut;
}

static const std::array<std::array<int32_t, 8>, 16>& avx2_compress_lut4_u64() {
    static const std::array<std::array<int32_t, 8>, 16> lut = []() {
        std::array<std::array<int32_t, 8>, 16> t{};
        for (int mask = 0; mask < 16; ++mask) {
            int pos = 0;
            for (int bit = 0; bit < 4; ++bit) {
                if (mask & (1 << bit)) {
                    t[static_cast<size_t>(mask)][static_cast<size_t>(pos * 2)] = bit * 2;
                    t[static_cast<size_t>(mask)][static_cast<size_t>(pos * 2 + 1)] = bit * 2 + 1;
                    ++pos;
                }
            }
        }
        return t;
    }();
    return lut;
}

__attribute__((target("avx2,popcnt"), noinline))
static void compress_u32_avx2(const uint32_t* __restrict src,
                              const uint8_t* __restrict m,
                              int64_t begin, int64_t end,
                              uint32_t* __restrict out,
                              uint32_t* __restrict out_end) {
    const auto& lut = avx2_compress_lut8();
    const __m256i zero = _mm256_setzero_si256();
    const auto* sf = reinterpret_cast<const float*>(src);
    auto* df = reinterpret_cast<float*>(out);
    auto* df_end = reinterpret_cast<float*>(out_end);
    int64_t i = begin;
    for (; i + 32 <= end && df + 32 <= df_end; i += 32) {
        const __m256i mv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m + i));
        const uint32_t mask32 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(mv, zero)));
        if (mask32 == 0) continue;
        for (int g = 0; g < 4; ++g) {
            const uint32_t m8 = (mask32 >> (g * 8)) & 0xFFu;
            const __m256i idx = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(lut[m8].data()));
            const __m256 v = _mm256_loadu_ps(sf + i + g * 8);
            _mm256_storeu_ps(df, _mm256_permutevar8x32_ps(v, idx));
            df += __builtin_popcount(m8);
        }
    }
    for (; i + 8 <= end && df + 8 <= df_end; i += 8) {
        const __m128i mv = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(m + i));
        const uint32_t m8 = (~static_cast<uint32_t>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(mv, _mm_setzero_si128())))) & 0xFFu;
        const __m256i idx = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(lut[m8].data()));
        const __m256 v = _mm256_loadu_ps(sf + i);
        _mm256_storeu_ps(df, _mm256_permutevar8x32_ps(v, idx));
        df += __builtin_popcount(m8);
    }
    for (; i < end && df < df_end; ++i) {
        *df = sf[i];
        df += (m[i] != 0);
    }
}

__attribute__((target("avx2,popcnt"), noinline))
static void compress_u64_avx2(const uint64_t* __restrict src,
                              const uint8_t* __restrict m,
                              int64_t begin, int64_t end,
                              uint64_t* __restrict out,
                              uint64_t* __restrict out_end) {
    const auto& lut = avx2_compress_lut4_u64();
    const __m256i zero = _mm256_setzero_si256();
    const auto* si = reinterpret_cast<const uint64_t*>(src);
    auto* di = out;
    int64_t i = begin;
    for (; i + 32 <= end && di + 32 <= out_end; i += 32) {
        const __m256i mv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m + i));
        const uint32_t mask32 = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(mv, zero)));
        if (mask32 == 0) continue;
        for (int g = 0; g < 8; ++g) {
            const uint32_t m4 = (mask32 >> (g * 4)) & 0xFu;
            const __m256i idx = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(lut[m4].data()));
            const __m256i v = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(si + i + g * 4));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(di),
                _mm256_permutevar8x32_epi32(v, idx));
            di += __builtin_popcount(m4);
        }
    }
    for (; i < end && di < out_end; ++i) {
        *di = si[i];
        di += (m[i] != 0);
    }
}
#elif defined(__aarch64__)
static int64_t count_mask_neon(const uint8_t* m, int64_t begin, int64_t end) {
    int64_t cnt = 0;
    int64_t i = begin;
    const uint8x16_t zero = vdupq_n_u8(0);
    while (i + 64 <= end) {
        // Accumulate up to 240 iterations in uint8x16_t (max 240 <= 255)
        // before widening so inner loop runs at 64 bytes per 8 instructions.
        const int64_t batch_end = std::min(end, i + 240 * 64);
        uint8x16_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        for (; i + 64 <= batch_end; i += 64) {
            const uint8x16_t v0 = vld1q_u8(m + i);
            const uint8x16_t v1 = vld1q_u8(m + i + 16);
            const uint8x16_t v2 = vld1q_u8(m + i + 32);
            const uint8x16_t v3 = vld1q_u8(m + i + 48);
            // vtstq_u8(v, v) yields 0xFF (-1) for non-zero bytes; subtracting
            // -1 adds +1 per non-zero byte without clamping.
            a0 = vsubq_u8(a0, vtstq_u8(v0, v0));
            a1 = vsubq_u8(a1, vtstq_u8(v1, v1));
            a2 = vsubq_u8(a2, vtstq_u8(v2, v2));
            a3 = vsubq_u8(a3, vtstq_u8(v3, v3));
        }
        cnt += static_cast<int64_t>(vaddlvq_u8(a0)) +
               static_cast<int64_t>(vaddlvq_u8(a1)) +
               static_cast<int64_t>(vaddlvq_u8(a2)) +
               static_cast<int64_t>(vaddlvq_u8(a3));
    }
    for (; i < end; ++i) cnt += (m[i] != 0);
    return cnt;
}

static const std::array<std::array<uint8_t, 16>, 16>& neon_compress_lut4_u32() {
    static const std::array<std::array<uint8_t, 16>, 16> lut = []() {
        std::array<std::array<uint8_t, 16>, 16> t{};
        for (int mask = 0; mask < 16; ++mask) {
            int pos = 0;
            for (int lane = 0; lane < 4; ++lane) {
                if (mask & (1 << lane)) {
                    for (int b = 0; b < 4; ++b) {
                        t[static_cast<size_t>(mask)][static_cast<size_t>(pos * 4 + b)] =
                            static_cast<uint8_t>(lane * 4 + b);
                    }
                    ++pos;
                }
            }
        }
        return t;
    }();
    return lut;
}

static const std::array<std::array<uint8_t, 16>, 4>& neon_compress_lut2_u64() {
    static const std::array<std::array<uint8_t, 16>, 4> lut = []() {
        std::array<std::array<uint8_t, 16>, 4> t{};
        for (int mask = 0; mask < 4; ++mask) {
            int pos = 0;
            for (int lane = 0; lane < 2; ++lane) {
                if (mask & (1 << lane)) {
                    for (int b = 0; b < 8; ++b) {
                        t[static_cast<size_t>(mask)][static_cast<size_t>(pos * 8 + b)] =
                            static_cast<uint8_t>(lane * 8 + b);
                    }
                    ++pos;
                }
            }
        }
        return t;
    }();
    return lut;
}

static constexpr uint8_t kPopcnt4[16] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};
static constexpr uint8_t kPopcnt2[4] = {0, 1, 1, 2};

static void compress_u32_neon(const uint32_t* __restrict src,
                              const uint8_t* __restrict m,
                              int64_t begin, int64_t end,
                              uint32_t* __restrict out,
                              uint32_t* __restrict out_end) {
    alignas(16) static constexpr uint8_t kBitWeights[16] = {
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
    };
    const uint8x16_t weights = vld1q_u8(kBitWeights);
    const auto& lut = neon_compress_lut4_u32();
    int64_t i = begin;
    uint32_t* d = out;
    for (; i + 16 <= end && d + 16 <= out_end; i += 16) {
        const uint8x16_t raw = vld1q_u8(m + i);
        const uint8x16_t weighted = vandq_u8(vtstq_u8(raw, raw), weights);
        const uint8_t lo8 = vaddv_u8(vget_low_u8(weighted));
        const uint8_t hi8 = vaddv_u8(vget_high_u8(weighted));
        const uint32_t m0 = lo8 & 0xFu;
        const uint32_t m1 = lo8 >> 4;
        const uint32_t m2 = hi8 & 0xFu;
        const uint32_t m3 = hi8 >> 4;

        const uint8x16_t v0 = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i + 0));
        const uint8x16_t v1 = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i + 4));
        const uint8x16_t v2 = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i + 8));
        const uint8x16_t v3 = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i + 12));

        vst1q_u8(reinterpret_cast<uint8_t*>(d), vqtbl1q_u8(v0, vld1q_u8(lut[m0].data())));
        d += kPopcnt4[m0];
        vst1q_u8(reinterpret_cast<uint8_t*>(d), vqtbl1q_u8(v1, vld1q_u8(lut[m1].data())));
        d += kPopcnt4[m1];
        vst1q_u8(reinterpret_cast<uint8_t*>(d), vqtbl1q_u8(v2, vld1q_u8(lut[m2].data())));
        d += kPopcnt4[m2];
        vst1q_u8(reinterpret_cast<uint8_t*>(d), vqtbl1q_u8(v3, vld1q_u8(lut[m3].data())));
        d += kPopcnt4[m3];
    }
    for (; i < end && d < out_end; ++i) {
        *d = src[i];
        d += (m[i] != 0);
    }
}

static void compress_u64_neon(const uint64_t* __restrict src,
                              const uint8_t* __restrict m,
                              int64_t begin, int64_t end,
                              uint64_t* __restrict out,
                              uint64_t* __restrict out_end) {
    alignas(16) static constexpr uint8_t kBitWeights[16] = {
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
    };
    const uint8x16_t weights = vld1q_u8(kBitWeights);
    const auto& lut = neon_compress_lut2_u64();
    int64_t i = begin;
    uint64_t* d = out;
    for (; i + 16 <= end && d + 16 <= out_end; i += 16) {
        const uint8x16_t raw = vld1q_u8(m + i);
        const uint8x16_t weighted = vandq_u8(vtstq_u8(raw, raw), weights);
        const uint16_t mask16 = static_cast<uint16_t>(vaddv_u8(vget_low_u8(weighted))) |
                                (static_cast<uint16_t>(vaddv_u8(vget_high_u8(weighted))) << 8);
        for (int g = 0; g < 8; ++g) {
            const uint32_t m2 = (mask16 >> (g * 2)) & 0x3u;
            const uint8x16_t v = vld1q_u8(reinterpret_cast<const uint8_t*>(src + i + g * 2));
            vst1q_u8(reinterpret_cast<uint8_t*>(d), vqtbl1q_u8(v, vld1q_u8(lut[m2].data())));
            d += kPopcnt2[m2];
        }
    }
    for (; i < end && d < out_end; ++i) {
        *d = src[i];
        d += (m[i] != 0);
    }
}
#endif

static int64_t count_mask_range(const uint8_t* m, int64_t begin, int64_t end) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 =
        ::tp_cpu_supports_avx512() && (__builtin_cpu_supports("popcnt") != 0);
    static const bool has_avx2 =
        ::tp_cpu_supports_avx2() && (__builtin_cpu_supports("popcnt") != 0);
    if (has_avx512) return count_mask_avx512(m, begin, end);
    if (has_avx2) return count_mask_avx2(m, begin, end);
#elif defined(__aarch64__)
    return count_mask_neon(m, begin, end);
#endif
    int64_t cnt = 0;
    for (int64_t i = begin; i < end; ++i) cnt += (m[i] != 0);
    return cnt;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void copy_row64_avx512(char* __restrict dst, const char* __restrict src,
                              size_t nbytes) {
    size_t off = 0;
    for (; off + 256 <= nbytes; off += 256) {
        const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + off));
        const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + off + 64));
        const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + off + 128));
        const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + off + 192));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + off), v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + off + 64), v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + off + 128), v2);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + off + 192), v3);
    }
    for (; off + 64 <= nbytes; off += 64) {
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + off),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(src + off)));
    }
}

__attribute__((target("avx2"), noinline))
static void copy_row64_avx2(char* __restrict dst, const char* __restrict src,
                            size_t nbytes) {
    for (size_t off = 0; off < nbytes; off += 64) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off + 32), v1);
    }
}
#elif defined(__aarch64__)
static inline void copy_row64_neon(char* __restrict dst, const char* __restrict src,
                                   size_t nbytes) {
    const auto* s = reinterpret_cast<const uint8_t*>(src);
    size_t off = 0;
    for (; off + 128u <= nbytes; off += 128u) {
        const uint8x16_t v0 = vld1q_u8(s + off);
        const uint8x16_t v1 = vld1q_u8(s + off + 16);
        const uint8x16_t v2 = vld1q_u8(s + off + 32);
        const uint8x16_t v3 = vld1q_u8(s + off + 48);
        const uint8x16_t v4 = vld1q_u8(s + off + 64);
        const uint8x16_t v5 = vld1q_u8(s + off + 80);
        const uint8x16_t v6 = vld1q_u8(s + off + 96);
        const uint8x16_t v7 = vld1q_u8(s + off + 112);
        char* p = dst + off;
        asm volatile(
            "stp %q0, %q1, [%4]\n\t"
            "stp %q2, %q3, [%4, #32]\n\t"
            :
            : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(p)
            : "memory");
        asm volatile(
            "stp %q0, %q1, [%4, #64]\n\t"
            "stp %q2, %q3, [%4, #96]\n\t"
            :
            : "w"(v4), "w"(v5), "w"(v6), "w"(v7), "r"(p)
            : "memory");
    }
    for (; off < nbytes; off += 64u) {
        const uint8x16_t v0 = vld1q_u8(s + off);
        const uint8x16_t v1 = vld1q_u8(s + off + 16);
        const uint8x16_t v2 = vld1q_u8(s + off + 32);
        const uint8x16_t v3 = vld1q_u8(s + off + 48);
        char* p = dst + off;
        asm volatile(
            "stp %q0, %q1, [%4]\n\t"
            "stp %q2, %q3, [%4, #32]\n\t"
            :
            : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(p)
            : "memory");
    }
}
#endif

static inline void prefetch_embedding_row(const char* base, size_t row_bytes) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(base, 0, 3);
    if (row_bytes > 64) __builtin_prefetch(base + 64, 0, 3);
    if (row_bytes > 128) __builtin_prefetch(base + 128, 0, 3);
    if (row_bytes > 192) __builtin_prefetch(base + 192, 0, 3);
    if (row_bytes > 256) __builtin_prefetch(base + 256, 0, 3);
    if (row_bytes > 320) __builtin_prefetch(base + 320, 0, 3);
    if (row_bytes > 384) __builtin_prefetch(base + 384, 0, 3);
    if (row_bytes > 448) __builtin_prefetch(base + 448, 0, 3);
#else
    (void)base;
    (void)row_bytes;
#endif
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void f32_to_f16_avx512(const float* __restrict src, uint8_t* __restrict dst_bytes,
                              int64_t n) {
    // Store each 256-bit vcvtps2ph result directly instead of packing with
    // vinserti64x4, which competes with vcvtps2ph on Xeon Port 5.
    int64_t i = 0;
    const int64_t pf_end = (n > 256) ? ((n - 256) & ~int64_t(127)) : 0;
    for (; i < pf_end; i += 128) {
        __builtin_prefetch(src + i + 256, 0, 3);
        __builtin_prefetch(src + i + 272, 0, 3);
        __builtin_prefetch(src + i + 288, 0, 3);
        __builtin_prefetch(src + i + 304, 0, 3);
        const __m256i h0 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h1 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 16), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h2 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 32), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h3 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 48), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + i * 2), h0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 16) * 2), h1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 32) * 2), h2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 48) * 2), h3);
        const __m256i h4 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 64), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h5 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 80), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h6 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 96), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h7 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 112), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 64) * 2), h4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 80) * 2), h5);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 96) * 2), h6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 112) * 2), h7);
    }
    for (; i + 64 <= n; i += 64) {
        const __m256i h0 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h1 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 16), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h2 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 32), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i h3 = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i + 48), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + i * 2), h0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 16) * 2), h1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 32) * 2), h2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + (i + 48) * 2), h3);
    }
    for (; i + 16 <= n; i += 16) {
        const __m256i h = _mm512_cvtps_ph(
            _mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bytes + i * 2), h);
    }
    for (; i < n; ++i) {
        const uint16_t bits = Half(src[i]).x;
        std::memcpy(dst_bytes + i * 2, &bits, sizeof(bits));
    }
}

__attribute__((target("avx2,f16c"), noinline))
static void f32_to_f16_avx2(const float* __restrict src, uint8_t* __restrict dst_bytes,
                            int64_t n) {
    int64_t i = 0;
    const int64_t pf_end = (n > 192) ? ((n - 192) & ~int64_t(63)) : 0;
    for (; i < pf_end; i += 64) {
        __builtin_prefetch(src + i + 128, 0, 3);
        __builtin_prefetch(src + i + 144, 0, 3);
        __builtin_prefetch(src + i + 160, 0, 3);
        __builtin_prefetch(src + i + 176, 0, 3);
        const __m128i h0 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h1 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 8), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h2 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 16), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h3 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 24), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + i * 2), h0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 8) * 2), h1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 16) * 2), h2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 24) * 2), h3);
        const __m128i h4 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 32), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h5 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 40), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h6 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 48), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h7 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 56), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 32) * 2), h4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 40) * 2), h5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 48) * 2), h6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 56) * 2), h7);
    }
    for (; i + 32 <= n; i += 32) {
        const __m128i h0 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h1 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 8), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h2 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 16), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i h3 = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i + 24), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + i * 2), h0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 8) * 2), h1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 16) * 2), h2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + (i + 24) * 2), h3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm256_cvtps_ph(
            _mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_bytes + i * 2), h);
    }
    for (; i < n; ++i) {
        const uint16_t bits = Half(src[i]).x;
        std::memcpy(dst_bytes + i * 2, &bits, sizeof(bits));
    }
}

__attribute__((target("avx512f"), noinline))
static void f16_to_f32_avx512(const uint8_t* __restrict src_bytes, float* __restrict dst,
                              int64_t n) {
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512 f0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bytes + i * 2)));
        const __m512 f1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bytes + (i + 16) * 2)));
        const __m512 f2 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bytes + (i + 32) * 2)));
        const __m512 f3 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bytes + (i + 48) * 2)));
        _mm512_storeu_ps(dst + i, f0);
        _mm512_storeu_ps(dst + i + 16, f1);
        _mm512_storeu_ps(dst + i + 32, f2);
        _mm512_storeu_ps(dst + i + 48, f3);
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(
            dst + i,
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bytes + i * 2))));
    }
    for (; i < n; ++i) {
        uint16_t bits;
        std::memcpy(&bits, src_bytes + i * 2, sizeof(bits));
        dst[i] = static_cast<float>(Half(bits, Half::from_bits()));
    }
}

__attribute__((target("avx2,f16c"), noinline))
static void f16_to_f32_avx2(const uint8_t* __restrict src_bytes, float* __restrict dst,
                            int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bytes + i * 2)));
        const __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bytes + (i + 8) * 2)));
        const __m256 f2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bytes + (i + 16) * 2)));
        const __m256 f3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bytes + (i + 24) * 2)));
        _mm256_storeu_ps(dst + i, f0);
        _mm256_storeu_ps(dst + i + 8, f1);
        _mm256_storeu_ps(dst + i + 16, f2);
        _mm256_storeu_ps(dst + i + 24, f3);
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(
            dst + i,
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_bytes + i * 2))));
    }
    for (; i < n; ++i) {
        uint16_t bits;
        std::memcpy(&bits, src_bytes + i * 2, sizeof(bits));
        dst[i] = static_cast<float>(Half(bits, Half::from_bits()));
    }
}
#elif defined(__aarch64__)
static inline void f32_to_f16_neon(const float* __restrict src, uint8_t* __restrict dst_bytes,
                                   int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint16x4_t h0 = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i)));
        const uint16x4_t h1 = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i + 4)));
        const uint16x4_t h2 = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i + 8)));
        const uint16x4_t h3 = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i + 12)));
        vst1q_u8(dst_bytes + i * 2, vreinterpretq_u8_u16(vcombine_u16(h0, h1)));
        vst1q_u8(dst_bytes + (i + 8) * 2, vreinterpretq_u8_u16(vcombine_u16(h2, h3)));
    }
    for (; i + 4 <= n; i += 4) {
        const uint16x4_t h = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i)));
        vst1_u8(dst_bytes + i * 2, vreinterpret_u8_u16(h));
    }
    for (; i < n; ++i) {
        const uint16_t bits = Half(src[i]).x;
        std::memcpy(dst_bytes + i * 2, &bits, sizeof(bits));
    }
}

static inline void f16_to_f32_neon(const uint8_t* __restrict src_bytes, float* __restrict dst,
                                   int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const uint16x8_t r0 = vreinterpretq_u16_u8(vld1q_u8(src_bytes + i * 2));
        const uint16x8_t r1 = vreinterpretq_u16_u8(vld1q_u8(src_bytes + (i + 8) * 2));
        vst1q_f32(dst + i,      vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r0))));
        vst1q_f32(dst + i + 4,  vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r0))));
        vst1q_f32(dst + i + 8,  vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(r1))));
        vst1q_f32(dst + i + 12, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(r1))));
    }
    for (; i + 4 <= n; i += 4) {
        const uint16x4_t r = vreinterpret_u16_u8(vld1_u8(src_bytes + i * 2));
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(r)));
    }
    for (; i < n; ++i) {
        uint16_t bits;
        std::memcpy(&bits, src_bytes + i * 2, sizeof(bits));
        dst[i] = static_cast<float>(Half(bits, Half::from_bits()));
    }
}
#endif

static bool try_fast_f32_f16_copy(Tensor& self, const Tensor& src) {
    const bool f32_to_f16 =
        (self.dtype() == DType::Float16 && src.dtype() == DType::Float32);
    const bool f16_to_f32 =
        (self.dtype() == DType::Float32 && src.dtype() == DType::Float16);
    if (!f32_to_f16 && !f16_to_f32) return false;
    if (!is_row_major_contiguous_fast(self) || !is_row_major_contiguous_fast(src)) {
        return false;
    }
    const int64_t n = self.numel();
    const auto d_addr = reinterpret_cast<uintptr_t>(self.data_ptr());
    const auto s_addr = reinterpret_cast<uintptr_t>(src.data_ptr());
    const size_t d_bytes = static_cast<size_t>(n) * self.itemsize();
    const size_t s_bytes = static_cast<size_t>(n) * src.itemsize();
    if (!(d_addr + d_bytes <= s_addr || s_addr + s_bytes <= d_addr)) {
        return false;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = ::tp_cpu_supports_avx512();
    static const bool has_avx2_f16c =
        ::tp_cpu_supports_avx2() && (__builtin_cpu_supports("f16c") != 0);
    if (!has_avx512 && !has_avx2_f16c) return false;
#elif !defined(__aarch64__)
    return false;
#endif
    const int64_t nthreads = get_num_threads();
    constexpr int64_t kSerialElems = 32768;
    const bool use_parallel =
        (n > kSerialElems) && (nthreads > 1) && !in_parallel_region();
    const int64_t nchunks = use_parallel
        ? std::max<int64_t>(1, std::min<int64_t>(nthreads, n / kSerialElems))
        : 1;
    const int64_t raw_chunk = (n + nchunks - 1) / nchunks;
    const int64_t chunk = (raw_chunk + 63) & ~int64_t(63);

    if (f32_to_f16) {
        const float* sp = src.data_ptr<float>();
        auto* dp = static_cast<uint8_t*>(self.data_ptr());
        auto run = [&](int64_t off, int64_t len) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (has_avx512) f32_to_f16_avx512(sp + off, dp + off * 2, len);
            else f32_to_f16_avx2(sp + off, dp + off * 2, len);
#elif defined(__aarch64__)
            f32_to_f16_neon(sp + off, dp + off * 2, len);
#endif
        };
        if (nchunks <= 1) {
            run(0, n);
        } else {
            parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
                const int64_t off = cb * chunk;
                if (off >= n) return;
                const int64_t end = std::min(n, ce * chunk);
                run(off, end - off);
            });
        }
        return true;
    }

    const auto* sp = static_cast<const uint8_t*>(src.data_ptr());
    float* dp = self.data_ptr<float>();
    auto run = [&](int64_t off, int64_t len) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (has_avx512) f16_to_f32_avx512(sp + off * 2, dp + off, len);
        else f16_to_f32_avx2(sp + off * 2, dp + off, len);
#elif defined(__aarch64__)
        f16_to_f32_neon(sp + off * 2, dp + off, len);
#endif
    };
    if (nchunks <= 1) {
        run(0, n);
    } else {
        parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
            const int64_t off = cb * chunk;
            if (off >= n) return;
            const int64_t end = std::min(n, ce * chunk);
            run(off, end - off);
        });
    }
    return true;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512dq"), noinline))
static void f32_to_i64_avx512dq(const float* __restrict src, int64_t* __restrict dst,
                                int64_t n) {
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512i q0 = _mm512_cvttps_epi64(_mm256_loadu_ps(src + i));
        const __m512i q1 = _mm512_cvttps_epi64(_mm256_loadu_ps(src + i + 8));
        const __m512i q2 = _mm512_cvttps_epi64(_mm256_loadu_ps(src + i + 16));
        const __m512i q3 = _mm512_cvttps_epi64(_mm256_loadu_ps(src + i + 24));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), q0);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 8), q1);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 16), q2);
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 24), q3);
    }
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i),
                            _mm512_cvttps_epi64(_mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]);
}

__attribute__((target("avx2"), noinline))
static void f32_to_i64_avx2(const float* __restrict src, int64_t* __restrict dst,
                            int64_t n) {
    // Largest float strictly < 2^31 is 2147483520.0f; smallest >= -2^31 is -2147483648.0f.
    // Quiet ordered compare rejects NaN, +/-Inf, and values outside int32 range.
    const __m256 v_lo = _mm256_set1_ps(-2147483648.0f);
    const __m256 v_hi = _mm256_set1_ps(2147483520.0f);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 x0 = _mm256_loadu_ps(src + i);
        const __m256 x1 = _mm256_loadu_ps(src + i + 8);
        const __m256 ok0 = _mm256_and_ps(
            _mm256_cmp_ps(x0, v_lo, _CMP_GE_OQ), _mm256_cmp_ps(x0, v_hi, _CMP_LE_OQ));
        const __m256 ok1 = _mm256_and_ps(
            _mm256_cmp_ps(x1, v_lo, _CMP_GE_OQ), _mm256_cmp_ps(x1, v_hi, _CMP_LE_OQ));
        const int m = _mm256_movemask_ps(_mm256_and_ps(ok0, ok1));
        if (__builtin_expect(m == 0xFF, 1)) {
            const __m256i i0 = _mm256_cvttps_epi32(x0);
            const __m256i i1 = _mm256_cvttps_epi32(x1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(i0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 4),
                                _mm256_cvtepi32_epi64(_mm256_extracti128_si256(i0, 1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 8),
                                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(i1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 12),
                                _mm256_cvtepi32_epi64(_mm256_extracti128_si256(i1, 1)));
        } else {
            for (int64_t k = 0; k < 16; ++k) dst[i + k] = static_cast<int64_t>(src[i + k]);
        }
    }
    for (; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]);
}
#elif defined(__aarch64__)
static inline void f32_to_i64_neon(const float* __restrict src, int64_t* __restrict dst,
                                   int64_t n, bool use_nt) {
    int64_t i = 0;
    if (use_nt && n >= 16) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 63u;
        if ((mis & 7u) == 0u) {
            if (mis != 0u) {
                const int64_t head = static_cast<int64_t>((size_t{64} - mis) / sizeof(int64_t));
                const int64_t h = std::min(n, head);
                for (; i < h; ++i) dst[i] = static_cast<int64_t>(src[i]);
            }
            for (; i + 16 <= n; i += 16) {
                if (i + 128 < n) __builtin_prefetch(src + i + 128, 0, 3);
                const float32x4_t f0 = vld1q_f32(src + i);
                const float32x4_t f1 = vld1q_f32(src + i + 4);
                const float32x4_t f2 = vld1q_f32(src + i + 8);
                const float32x4_t f3 = vld1q_f32(src + i + 12);
                const int64x2_t q0 = vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f0)));
                const int64x2_t q1 = vcvtq_s64_f64(vcvt_high_f64_f32(f0));
                const int64x2_t q2 = vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f1)));
                const int64x2_t q3 = vcvtq_s64_f64(vcvt_high_f64_f32(f1));
                const int64x2_t q4 = vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f2)));
                const int64x2_t q5 = vcvtq_s64_f64(vcvt_high_f64_f32(f2));
                const int64x2_t q6 = vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f3)));
                const int64x2_t q7 = vcvtq_s64_f64(vcvt_high_f64_f32(f3));
                int64_t* p = dst + i;
                asm volatile(
                    "stnp %q0, %q1, [%4]\n\t"
                    "stnp %q2, %q3, [%4, #32]\n\t"
                    :
                    : "w"(q0), "w"(q1), "w"(q2), "w"(q3), "r"(p)
                    : "memory");
                asm volatile(
                    "stnp %q0, %q1, [%4, #64]\n\t"
                    "stnp %q2, %q3, [%4, #96]\n\t"
                    :
                    : "w"(q4), "w"(q5), "w"(q6), "w"(q7), "r"(p)
                    : "memory");
            }
            for (; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]);
            asm volatile("dmb ishst" ::: "memory");
            return;
        }
    }
    for (; i + 16 <= n; i += 16) {
        if (i + 128 < n) __builtin_prefetch(src + i + 128, 0, 3);
        const float32x4_t f0 = vld1q_f32(src + i);
        const float32x4_t f1 = vld1q_f32(src + i + 4);
        const float32x4_t f2 = vld1q_f32(src + i + 8);
        const float32x4_t f3 = vld1q_f32(src + i + 12);
        vst1q_s64(dst + i +  0, vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f0))));
        vst1q_s64(dst + i +  2, vcvtq_s64_f64(vcvt_high_f64_f32(f0)));
        vst1q_s64(dst + i +  4, vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f1))));
        vst1q_s64(dst + i +  6, vcvtq_s64_f64(vcvt_high_f64_f32(f1)));
        vst1q_s64(dst + i +  8, vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f2))));
        vst1q_s64(dst + i + 10, vcvtq_s64_f64(vcvt_high_f64_f32(f2)));
        vst1q_s64(dst + i + 12, vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f3))));
        vst1q_s64(dst + i + 14, vcvtq_s64_f64(vcvt_high_f64_f32(f3)));
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t f0 = vld1q_f32(src + i);
        vst1q_s64(dst + i + 0, vcvtq_s64_f64(vcvt_f64_f32(vget_low_f32(f0))));
        vst1q_s64(dst + i + 2, vcvtq_s64_f64(vcvt_high_f64_f32(f0)));
    }
    for (; i < n; ++i) dst[i] = static_cast<int64_t>(src[i]);
}
#endif

static bool try_fast_f32_i64_copy(Tensor& self, const Tensor& src) {
    if (self.dtype() != DType::Int64 || src.dtype() != DType::Float32) return false;
    if (!is_row_major_contiguous_fast(self) || !is_row_major_contiguous_fast(src)) {
        return false;
    }
    const int64_t n = self.numel();
    const auto d_addr = reinterpret_cast<uintptr_t>(self.data_ptr());
    const auto s_addr = reinterpret_cast<uintptr_t>(src.data_ptr());
    const size_t d_bytes = static_cast<size_t>(n) * sizeof(int64_t);
    const size_t s_bytes = static_cast<size_t>(n) * sizeof(float);
    if (!(d_addr + d_bytes <= s_addr || s_addr + s_bytes <= d_addr)) {
        return false;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512dq =
        ::tp_cpu_supports_avx512() && (__builtin_cpu_supports("avx512dq") != 0);
    static const bool has_avx2 = ::tp_cpu_supports_avx2();
    if (!has_avx512dq && !has_avx2) return false;
#elif !defined(__aarch64__)
    return false;
#endif
    const float* sp = src.data_ptr<float>();
    int64_t* dp = self.data_ptr<int64_t>();
    const int64_t nthreads = get_num_threads();
    constexpr int64_t kSerialElems = 32768;
    const bool use_parallel =
        (n > kSerialElems) && (nthreads > 1) && !in_parallel_region();
    const int64_t nchunks = use_parallel
        ? std::max<int64_t>(1, std::min<int64_t>(nthreads, n / kSerialElems))
        : 1;
    const int64_t raw_chunk = (n + nchunks - 1) / nchunks;
    const int64_t chunk = (raw_chunk + 63) & ~int64_t(63);
#if defined(__aarch64__)
    const bool use_nt = (d_bytes >= (size_t{2} << 20));
#endif
    auto run = [&](int64_t off, int64_t len) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (has_avx512dq) f32_to_i64_avx512dq(sp + off, dp + off, len);
        else f32_to_i64_avx2(sp + off, dp + off, len);
#elif defined(__aarch64__)
        f32_to_i64_neon(sp + off, dp + off, len, use_nt);
#endif
    };
    if (nchunks <= 1) {
        run(0, n);
    } else {
        parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
            const int64_t off = cb * chunk;
            if (off >= n) return;
            const int64_t end = std::min(n, ce * chunk);
            run(off, end - off);
        });
    }
    return true;
}

}  // namespace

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
    Tensor src_expanded;
    const Tensor& src = src_in.sizes() == self.sizes()
        ? src_in : (src_expanded = src_in.expand(static_cast<std::vector<int64_t>>(self.shape())));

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

    // Hoisted CPU-to-CPU fast paths before non-CPU device checks:
    // same-dtype contiguous copy, cache-blocked SIMD transpose, and dense f32<->f16 / f32->i64 casts.
    if (src.device().is_cpu()) {
        if (self.dtype() == src.dtype()) {
            if (is_row_major_contiguous_fast(self) &&
                is_row_major_contiguous_fast(src)) {
                const size_t nbytes = static_cast<size_t>(self.numel()) * self.itemsize();
                fast_copy_bytes(self.data_ptr(), src.data_ptr(), nbytes);
                return self;
            }
            if (try_batched_transpose_copy(self, src)) {
                return self;
            }
        } else {
            if (try_fast_f32_f16_copy(self, src)) {
                return self;
            }
            if (try_fast_f32_i64_copy(self, src)) {
                return self;
            }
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
        self.sizes() == src.sizes()) {
        const int64_t rows = self.size(0);
        const int64_t cols = self.size(1);
        const IntArrayRef dst_strides = self.unsafeGetTensorImpl()->strides();
        const IntArrayRef src_strides = src.unsafeGetTensorImpl()->strides();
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
    if (mask.dtype() != DType::Bool && mask.dtype() != DType::UInt8) {
        TP_THROW(TypeError, "masked_select: mask must be Bool or Byte");
    }

    Tensor self_contig;
    Tensor mask_contig;
    if (self.sizes() == mask.sizes()) {
        self_contig = is_row_major_contiguous_fast(self) ? self : self.contiguous();
        mask_contig = is_row_major_contiguous_fast(mask) ? mask : mask.contiguous();
    } else {
        std::vector<int64_t> broadcast_shape = broadcast_shapes(
            static_cast<std::vector<int64_t>>(self.shape()),
            static_cast<std::vector<int64_t>>(mask.shape()));
        self_contig = self.expand(broadcast_shape).contiguous();
        mask_contig = mask.expand(broadcast_shape).contiguous();
    }

    const int64_t numel = self_contig.numel();
    if (numel == 0) {
        return Tensor::empty({0}, self.dtype(), self.device());
    }

    const uint8_t* mask_ptr = mask_contig.data_ptr<uint8_t>();
    const int64_t nthreads = std::max<int64_t>(1, get_num_threads());
    const bool use_parallel =
        (numel >= GRAIN_SIZE) && (nthreads > 1) && !in_parallel_region();
    const int64_t max_chunks = std::min<int64_t>(nthreads, 64);
    const int64_t nchunks = use_parallel
        ? std::max<int64_t>(1, std::min<int64_t>(max_chunks, numel / 16384))
        : 1;

    int64_t chunk_bounds[65];
    int64_t chunk_offsets[65];
    chunk_bounds[0] = 0;
    for (int64_t c = 0; c < nchunks; ++c) {
        const int64_t raw_end = (numel * (c + 1)) / nchunks;
        chunk_bounds[c + 1] = (c + 1 == nchunks) ? numel : (raw_end & ~int64_t(63));
    }

    if (nchunks == 1) {
        chunk_offsets[0] = 0;
        chunk_offsets[1] = count_mask_range(mask_ptr, 0, numel);
    } else {
        int64_t chunk_counts[64];
        parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
            for (int64_t c = cb; c < ce; ++c) {
                chunk_counts[c] = count_mask_range(
                    mask_ptr, chunk_bounds[c], chunk_bounds[c + 1]);
            }
        });
        int64_t running = 0;
        for (int64_t c = 0; c < nchunks; ++c) {
            chunk_offsets[c] = running;
            running += chunk_counts[c];
        }
        chunk_offsets[nchunks] = running;
    }

    const int64_t true_count = chunk_offsets[nchunks];
    Tensor result = Tensor::empty({true_count}, self.dtype(), self.device());
    if (true_count == 0) return result;

    const size_t elem_size = self.itemsize();
    const bool byte_addressed =
        !isQuantizedType(self.dtype()) && subByteElementPerByte(self.dtype()) == 1;

    if (byte_addressed && elem_size == 4) {
        const auto* src = static_cast<const uint32_t*>(self_contig.data_ptr());
        auto* dst = static_cast<uint32_t*>(result.data_ptr());
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512 =
            ::tp_cpu_supports_avx512() && (__builtin_cpu_supports("popcnt") != 0);
        static const bool has_avx2 =
            ::tp_cpu_supports_avx2() && (__builtin_cpu_supports("popcnt") != 0);
#endif
        auto run_chunk = [&](int64_t c) {
            const int64_t b = chunk_bounds[c];
            const int64_t e = chunk_bounds[c + 1];
            const int64_t ob = chunk_offsets[c];
            const int64_t oe = chunk_offsets[c + 1];
            if (ob == oe) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (has_avx512) {
                compress_u32_avx512(src, mask_ptr, b, e, dst + ob, dst + oe);
                return;
            }
            if (has_avx2) {
                compress_u32_avx2(src, mask_ptr, b, e, dst + ob, dst + oe);
                return;
            }
#elif defined(__aarch64__)
            compress_u32_neon(src, mask_ptr, b, e, dst + ob, dst + oe);
            return;
#endif
            uint32_t* out = dst + ob;
            uint32_t* out_end = dst + oe;
            for (int64_t i = b; i < e && out < out_end; ++i) {
                *out = src[i];
                out += (mask_ptr[i] != 0);
            }
        };
        if (nchunks == 1) {
            run_chunk(0);
        } else {
            parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
                for (int64_t c = cb; c < ce; ++c) run_chunk(c);
            });
        }
        return result;
    }

    if (byte_addressed && elem_size == 8) {
        const auto* src = static_cast<const uint64_t*>(self_contig.data_ptr());
        auto* dst = static_cast<uint64_t*>(result.data_ptr());
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx512 =
            ::tp_cpu_supports_avx512() && (__builtin_cpu_supports("popcnt") != 0);
        static const bool has_avx2 =
            ::tp_cpu_supports_avx2() && (__builtin_cpu_supports("popcnt") != 0);
#endif
        auto run_chunk = [&](int64_t c) {
            const int64_t b = chunk_bounds[c];
            const int64_t e = chunk_bounds[c + 1];
            const int64_t ob = chunk_offsets[c];
            const int64_t oe = chunk_offsets[c + 1];
            if (ob == oe) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (has_avx512) {
                compress_u64_avx512(src, mask_ptr, b, e, dst + ob, dst + oe);
                return;
            }
            if (has_avx2) {
                compress_u64_avx2(src, mask_ptr, b, e, dst + ob, dst + oe);
                return;
            }
#elif defined(__aarch64__)
            compress_u64_neon(src, mask_ptr, b, e, dst + ob, dst + oe);
            return;
#endif
            uint64_t* out = dst + ob;
            uint64_t* out_end = dst + oe;
            for (int64_t i = b; i < e && out < out_end; ++i) {
                *out = src[i];
                out += (mask_ptr[i] != 0);
            }
        };
        if (nchunks == 1) {
            run_chunk(0);
        } else {
            parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
                for (int64_t c = cb; c < ce; ++c) run_chunk(c);
            });
        }
        return result;
    }

    // Generic fallback for remaining dtypes (branchless & parallel across chunks).
    dispatch_dtype(self.dtype(), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const T* src = self_contig.data_ptr<T>();
        T* dst = result.data_ptr<T>();
        auto run_chunk = [&](int64_t c) {
            const int64_t b = chunk_bounds[c];
            const int64_t e = chunk_bounds[c + 1];
            const int64_t ob = chunk_offsets[c];
            const int64_t oe = chunk_offsets[c + 1];
            if (ob == oe) return;
            T* out = dst + ob;
            T* out_end = dst + oe;
            for (int64_t i = b; i < e && out < out_end; ++i) {
                *out = src[i];
                out += (mask_ptr[i] != 0);
            }
        };
        if (nchunks == 1) {
            run_chunk(0);
        } else {
            parallel_for(0, nchunks, 1, [&](int64_t cb, int64_t ce) {
                for (int64_t c = cb; c < ce; ++c) run_chunk(c);
            });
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
    if (weight.dim() == 0) {
        TP_THROW(RuntimeError, "embedding: weight must be at least 1-dim");
    }

    // 2. Calculate output shape = indices.shape + weight.shape[1:]
    const IntArrayRef idx_sizes = indices.sizes();
    const IntArrayRef w_sizes = weight.sizes();
    std::vector<int64_t> out_shape;
    out_shape.reserve(idx_sizes.size() + w_sizes.size() - 1);
    out_shape.insert(out_shape.end(), idx_sizes.begin(), idx_sizes.end());
    int64_t row_size = 1;
    for (size_t i = 1; i < w_sizes.size(); ++i) {
        out_shape.push_back(w_sizes[i]);
        row_size *= w_sizes[i];
    }

    // 3. Allocate output (direct Storage + TensorImpl on plain CPU tensors)
    const int64_t num_indices = indices.numel();
    const int64_t weight_size_0 = w_sizes[0];
    Tensor output = [&]() {
        if (weight.device().is_cpu() && !isQuantizedType(weight.dtype()) &&
            subByteElementPerByte(weight.dtype()) == 1) {
            const size_t nbytes =
                static_cast<size_t>(num_indices) * static_cast<size_t>(row_size) *
                elementSize(weight.dtype());
            Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
            return Tensor(make_intrusive<TensorImpl>(
                std::move(storage), std::move(out_shape), weight.dtype()));
        }
        return Tensor::empty(out_shape, weight.dtype(), weight.device());
    }();

    // 4. Single-pass validated copy with row prefetching
    if (num_indices == 0 || row_size == 0) return output;

    Tensor indices_owned;
    const Tensor& indices_contig =
        is_row_major_contiguous_fast(indices) ? indices : (indices_owned = indices.contiguous());
    Tensor weight_owned;
    const Tensor& weight_contig =
        is_row_major_contiguous_fast(weight) ? weight : (weight_owned = weight.contiguous());

    const size_t row_bytes = static_cast<size_t>(row_size) * weight.itemsize();
    const char* weight_data = static_cast<const char*>(weight_contig.data_ptr());
    char* out_data = static_cast<char*>(output.data_ptr());
    const uint64_t u_rows = static_cast<uint64_t>(weight_size_0);
    const bool fast_row64 = (row_bytes >= 64u) && ((row_bytes & 63u) == 0u) && (row_bytes <= 1024u);
    const bool is_row512 = (row_bytes == 512u);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = ::tp_cpu_supports_avx512();
    static const bool has_avx2 = ::tp_cpu_supports_avx2();
#endif

    auto copy_row = [&](char* d, const char* s) {
        if (fast_row64) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (has_avx512) { copy_row64_avx512(d, s, row_bytes); return; }
            if (has_avx2)   { copy_row64_avx2(d, s, row_bytes); return; }
#elif defined(__aarch64__)
            copy_row64_neon(d, s, row_bytes);
            return;
#endif
        }
        std::memcpy(d, s, row_bytes);
    };

    auto run_embedding = [&]<typename IdxT>(const IdxT* idx_data) {
        auto body = [&](int64_t begin, int64_t end) {
            constexpr int64_t kPrefetchDist = 4;
            if (is_row512) {
                for (int64_t i = begin; i < end; ++i) {
                    if (i + kPrefetchDist < end) {
                        int64_t p_idx = static_cast<int64_t>(idx_data[i + kPrefetchDist]);
                        if (p_idx < 0) p_idx += weight_size_0;
                        if (static_cast<uint64_t>(p_idx) < u_rows) {
                            const char* ps = weight_data + static_cast<size_t>(p_idx) * 512u;
#if defined(__GNUC__) || defined(__clang__)
                            __builtin_prefetch(ps +   0, 0, 3);
                            __builtin_prefetch(ps +  64, 0, 3);
                            __builtin_prefetch(ps + 128, 0, 3);
                            __builtin_prefetch(ps + 192, 0, 3);
                            __builtin_prefetch(ps + 256, 0, 3);
                            __builtin_prefetch(ps + 320, 0, 3);
                            __builtin_prefetch(ps + 384, 0, 3);
                            __builtin_prefetch(ps + 448, 0, 3);
#endif
                        }
                    }
                    int64_t idx = static_cast<int64_t>(idx_data[i]);
                    if (static_cast<uint64_t>(idx) >= u_rows) {
                        if (idx < 0) idx += weight_size_0;
                        if (static_cast<uint64_t>(idx) >= u_rows) {
                            TP_THROW(IndexError, "embedding: index out of range");
                        }
                    }
                    copy_row(out_data + static_cast<size_t>(i) * 512u,
                             weight_data + static_cast<size_t>(idx) * 512u);
                }
                return;
            }
            for (int64_t i = begin; i < end; ++i) {
                if (i + kPrefetchDist < end) {
                    int64_t p_idx = static_cast<int64_t>(idx_data[i + kPrefetchDist]);
                    if (p_idx < 0) p_idx += weight_size_0;
                    if (static_cast<uint64_t>(p_idx) < u_rows) {
                        prefetch_embedding_row(
                            weight_data + static_cast<size_t>(p_idx) * row_bytes,
                            row_bytes);
                    }
                }
                int64_t idx = static_cast<int64_t>(idx_data[i]);
                if (static_cast<uint64_t>(idx) >= u_rows) {
                    if (idx < 0) idx += weight_size_0;
                    if (static_cast<uint64_t>(idx) >= u_rows) {
                        TP_THROW(IndexError, "embedding: index out of range");
                    }
                }
                copy_row(out_data + static_cast<size_t>(i) * row_bytes,
                         weight_data + static_cast<size_t>(idx) * row_bytes);
            }
        };
        const size_t total_bytes = static_cast<size_t>(num_indices) * row_bytes;
        if (total_bytes < 65536u || get_num_threads() <= 1 || in_parallel_region()) {
            body(0, num_indices);
        } else {
            const int64_t grain = embedding_grain_indices(row_size);
            parallel_for(0, num_indices, grain, body);
        }
    };

    if (indices.dtype() == DType::Int64) {
        run_embedding(indices_contig.data_ptr<int64_t>());
    } else {
        run_embedding(indices_contig.data_ptr<int32_t>());
    }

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
