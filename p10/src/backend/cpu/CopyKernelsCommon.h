#pragma once

// Shared CPU copy/cast implementation instantiated across per-dtype-group
// translation units under copy_shards/ so the full destination x source dtype
// conversion matrix compiles in parallel instead of serializing one large TU.

#include "Tensor.h"
#include "Parallel.h"
#include "TypePromotion.h"
#include "Utils.h"
#include "cpu/ParallelCopy.h"
#include "cpu/BlockTranspose.h"
#include "cpu/vec/intrinsics.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {

// Element cast for copies.  A complex value's truth is carried by either
// component, so narrowing to bool must inspect both instead of only the real
// part.  Every other pair keeps the shared numeric conversion rule.
template <typename Target, typename Source>
inline Target copy_cast(const Source& src) {
    using source_plain = std::remove_cv_t<std::remove_reference_t<Source>>;
    if constexpr (std::is_same_v<Target, bool> && is_complex_type_v<source_plain>) {
        return static_cast<bool>(src.real()) || static_cast<bool>(src.imag());
    } else {
        return cast_value<Target>(src);
    }
}

// Forward declaration for parallel_strided_copy's contiguous inner loop.
template <typename dst_t, typename src_t>
void cast_contiguous(dst_t* dst, const src_t* src, int64_t len);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
inline void transpose_tile8_f32_avx2(float* __restrict__ d, int64_t dstride,
                                     const float* __restrict__ s,
                                     int64_t sstride) {
    const __m256 r0 = _mm256_loadu_ps(s + 0 * sstride);
    const __m256 r1 = _mm256_loadu_ps(s + 1 * sstride);
    const __m256 r2 = _mm256_loadu_ps(s + 2 * sstride);
    const __m256 r3 = _mm256_loadu_ps(s + 3 * sstride);
    const __m256 r4 = _mm256_loadu_ps(s + 4 * sstride);
    const __m256 r5 = _mm256_loadu_ps(s + 5 * sstride);
    const __m256 r6 = _mm256_loadu_ps(s + 6 * sstride);
    const __m256 r7 = _mm256_loadu_ps(s + 7 * sstride);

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

    _mm256_storeu_ps(d + 0 * dstride, _mm256_permute2f128_ps(u0, u4, 0x20));
    _mm256_storeu_ps(d + 1 * dstride, _mm256_permute2f128_ps(u1, u5, 0x20));
    _mm256_storeu_ps(d + 2 * dstride, _mm256_permute2f128_ps(u2, u6, 0x20));
    _mm256_storeu_ps(d + 3 * dstride, _mm256_permute2f128_ps(u3, u7, 0x20));
    _mm256_storeu_ps(d + 4 * dstride, _mm256_permute2f128_ps(u0, u4, 0x31));
    _mm256_storeu_ps(d + 5 * dstride, _mm256_permute2f128_ps(u1, u5, 0x31));
    _mm256_storeu_ps(d + 6 * dstride, _mm256_permute2f128_ps(u2, u6, 0x31));
    _mm256_storeu_ps(d + 7 * dstride, _mm256_permute2f128_ps(u3, u7, 0x31));
}

__attribute__((target("avx2"), noinline))
inline void transpose_copy_f32_avx2_range(float* __restrict__ dst,
                                          const float* __restrict__ src,
                                          int64_t rows, int64_t cols,
                                          int64_t tile_cols, int64_t begin,
                                          int64_t end) {
    constexpr int64_t block = 32;
    alignas(64) float tile[block * block];
    for (int64_t tile_id = begin; tile_id < end; ++tile_id) {
        const int64_t row0 = (tile_id / tile_cols) * block;
        const int64_t col0 = (tile_id % tile_cols) * block;
        const int64_t nr = std::min(block, rows - row0);
        const int64_t nc = std::min(block, cols - col0);
        if (nr == block && nc == block) {
            for (int64_t rb = 0; rb < block; rb += 8) {
                for (int64_t cb = 0; cb < block; cb += 8) {
                    transpose_tile8_f32_avx2(
                        tile + rb * block + cb, block,
                        src + (col0 + cb) * rows + (row0 + rb), rows);
                }
            }
            for (int64_t r = 0; r < block; ++r) {
                std::memcpy(dst + (row0 + r) * cols + col0,
                            tile + r * block, block * sizeof(float));
            }
        } else {
            for (int64_t c = 0; c < nc; ++c) {
                const float* sc = src + (col0 + c) * rows + row0;
                for (int64_t r = 0; r < nr; ++r) tile[r * block + c] = sc[r];
            }
            for (int64_t r = 0; r < nr; ++r) {
                std::memcpy(dst + (row0 + r) * cols + col0,
                            tile + r * block,
                            static_cast<size_t>(nc) * sizeof(float));
            }
        }
    }
}
#elif defined(__aarch64__)
inline void transpose_tile4_f32_neon(float* __restrict__ d, int64_t dstride,
                                     const float* __restrict__ s,
                                     int64_t sstride) {
    const float32x4_t r0 = vld1q_f32(s + 0 * sstride);
    const float32x4_t r1 = vld1q_f32(s + 1 * sstride);
    const float32x4_t r2 = vld1q_f32(s + 2 * sstride);
    const float32x4_t r3 = vld1q_f32(s + 3 * sstride);
    const float32x4_t t0 = vtrn1q_f32(r0, r1);
    const float32x4_t t1 = vtrn2q_f32(r0, r1);
    const float32x4_t t2 = vtrn1q_f32(r2, r3);
    const float32x4_t t3 = vtrn2q_f32(r2, r3);
    vst1q_f32(d + 0 * dstride, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
    vst1q_f32(d + 1 * dstride, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
    vst1q_f32(d + 2 * dstride, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
    vst1q_f32(d + 3 * dstride, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
}

inline void transpose_copy_f32_neon_range(float* __restrict__ dst,
                                          const float* __restrict__ src,
                                          int64_t rows, int64_t cols,
                                          int64_t tile_cols, int64_t begin,
                                          int64_t end) {
    constexpr int64_t block = 32;
    alignas(64) float tile[block * block];
    for (int64_t tile_id = begin; tile_id < end; ++tile_id) {
        const int64_t row0 = (tile_id / tile_cols) * block;
        const int64_t col0 = (tile_id % tile_cols) * block;
        const int64_t nr = std::min(block, rows - row0);
        const int64_t nc = std::min(block, cols - col0);
        if (nr == block && nc == block) {
            for (int64_t rb = 0; rb < block; rb += 4) {
                for (int64_t cb = 0; cb < block; cb += 4) {
                    transpose_tile4_f32_neon(
                        tile + rb * block + cb, block,
                        src + (col0 + cb) * rows + (row0 + rb), rows);
                }
            }
            for (int64_t r = 0; r < block; ++r) {
                std::memcpy(dst + (row0 + r) * cols + col0,
                            tile + r * block, block * sizeof(float));
            }
        } else {
            for (int64_t c = 0; c < nc; ++c) {
                const float* sc = src + (col0 + c) * rows + row0;
                for (int64_t r = 0; r < nr; ++r) tile[r * block + c] = sc[r];
            }
            for (int64_t r = 0; r < nr; ++r) {
                std::memcpy(dst + (row0 + r) * cols + col0,
                            tile + r * block,
                            static_cast<size_t>(nc) * sizeof(float));
            }
        }
    }
}
#endif

// Cache-blocked 2-D transpose for contiguous destination and transposed source.
template <typename T>
void transpose_copy_tiled(T* dst, const T* src, int64_t rows, int64_t cols) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if constexpr (sizeof(T) == 4) {
        static const bool has_avx2 = __builtin_cpu_supports("avx2") != 0;
        if (has_avx2) {
            constexpr int64_t block = 32;
            const int64_t tile_rows = (rows + block - 1) / block;
            const int64_t tile_cols = (cols + block - 1) / block;
            const int64_t tile_grain =
                std::max<int64_t>(1, 8192 / (block * block));
            parallel::parallel_for(0, tile_rows * tile_cols, tile_grain,
                [=](int64_t begin, int64_t end) {
                    transpose_copy_f32_avx2_range(
                        reinterpret_cast<float*>(dst),
                        reinterpret_cast<const float*>(src),
                        rows, cols, tile_cols, begin, end);
                });
            return;
        }
    }
#elif defined(__aarch64__)
    if constexpr (sizeof(T) == 4) {
        constexpr int64_t block = 32;
        const int64_t tile_rows = (rows + block - 1) / block;
        const int64_t tile_cols = (cols + block - 1) / block;
        const int64_t tile_grain =
            std::max<int64_t>(1, 8192 / (block * block));
        parallel::parallel_for(0, tile_rows * tile_cols, tile_grain,
            [=](int64_t begin, int64_t end) {
                transpose_copy_f32_neon_range(
                    reinterpret_cast<float*>(dst),
                    reinterpret_cast<const float*>(src),
                    rows, cols, tile_cols, begin, end);
            });
        return;
    }
#endif
    constexpr int64_t block = 32;
    const int64_t tile_rows = (rows + block - 1) / block;
    const int64_t tile_cols = (cols + block - 1) / block;
    const int64_t tile_grain =
        std::max<int64_t>(1, parallel::GRAIN_SIZE / (block * block));
    parallel::parallel_for(0, tile_rows * tile_cols, tile_grain,
        [=](int64_t begin, int64_t end) {
            alignas(64) T tile[block * block];
            for (int64_t tile_id = begin; tile_id < end; ++tile_id) {
                const int64_t row0 = (tile_id / tile_cols) * block;
                const int64_t col0 = (tile_id % tile_cols) * block;
                const int64_t nr = std::min(block, rows - row0);
                const int64_t nc = std::min(block, cols - col0);
                // Read contiguous runs of src (along r) into transposed L1 tile.
                for (int64_t c = 0; c < nc; ++c) {
                    const T* sc = src + (col0 + c) * rows + row0;
                    for (int64_t r = 0; r < nr; ++r) {
                        tile[r * block + c] = sc[r];
                    }
                }
                for (int64_t r = 0; r < nr; ++r) {
                    std::memcpy(dst + (row0 + r) * cols + col0,
                                tile + r * block,
                                static_cast<size_t>(nc) * sizeof(T));
                }
            }
        });
}

#if defined(_M_X64)
inline void transpose_tile8_f32(float* d, int64_t dstride, const float* s,
                                int64_t sstride) {
    const __m256 r0 = _mm256_loadu_ps(s + 0 * sstride);
    const __m256 r1 = _mm256_loadu_ps(s + 1 * sstride);
    const __m256 r2 = _mm256_loadu_ps(s + 2 * sstride);
    const __m256 r3 = _mm256_loadu_ps(s + 3 * sstride);
    const __m256 r4 = _mm256_loadu_ps(s + 4 * sstride);
    const __m256 r5 = _mm256_loadu_ps(s + 5 * sstride);
    const __m256 r6 = _mm256_loadu_ps(s + 6 * sstride);
    const __m256 r7 = _mm256_loadu_ps(s + 7 * sstride);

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

    _mm256_storeu_ps(d + 0 * dstride, _mm256_permute2f128_ps(u0, u4, 0x20));
    _mm256_storeu_ps(d + 1 * dstride, _mm256_permute2f128_ps(u1, u5, 0x20));
    _mm256_storeu_ps(d + 2 * dstride, _mm256_permute2f128_ps(u2, u6, 0x20));
    _mm256_storeu_ps(d + 3 * dstride, _mm256_permute2f128_ps(u3, u7, 0x20));
    _mm256_storeu_ps(d + 4 * dstride, _mm256_permute2f128_ps(u0, u4, 0x31));
    _mm256_storeu_ps(d + 5 * dstride, _mm256_permute2f128_ps(u1, u5, 0x31));
    _mm256_storeu_ps(d + 6 * dstride, _mm256_permute2f128_ps(u2, u6, 0x31));
    _mm256_storeu_ps(d + 7 * dstride, _mm256_permute2f128_ps(u3, u7, 0x31));
}
#endif

template <typename T>
void transpose_blocked_lda(T* dst, const T* src, int64_t rows, int64_t cols,
                           int64_t lda) {
    constexpr int64_t block = 16;
#if defined(_M_X64)
    if (sizeof(T) == 4) {
        const int64_t tile_rows = (rows + block - 1) / block;
        const int64_t tile_cols = (cols + block - 1) / block;
        parallel::parallel_for(0, tile_rows * tile_cols, 1,
            [=](int64_t begin, int64_t end) {
                alignas(64) T tile[block * block];
                for (int64_t tile_id = begin; tile_id < end; ++tile_id) {
                    const int64_t row0 = (tile_id / tile_cols) * block;
                    const int64_t col0 = (tile_id % tile_cols) * block;
                    const int64_t nr = std::min(block, rows - row0);
                    const int64_t nc = std::min(block, cols - col0);
                    if (nr == block && nc == block) {
                        const float* s = reinterpret_cast<const float*>(src);
                        float* d = reinterpret_cast<float*>(dst);
                        for (int64_t sub = 0; sub < 4; ++sub) {
                            const int64_t r = row0 + (sub / 2) * 8;
                            const int64_t c = col0 + (sub % 2) * 8;
                            transpose_tile8_f32(d + r * cols + c, cols,
                                                s + c * lda + r, lda);
                        }
                        continue;
                    }
                    for (int64_t c = 0; c < nc; ++c) {
                        std::memcpy(tile + c * block, src + (col0 + c) * lda + row0,
                                    static_cast<size_t>(nr) * sizeof(T));
                    }
                    for (int64_t r = 0; r < nr; ++r) {
                        const T* t = tile + r;
                        T* d = dst + (row0 + r) * cols + col0;
                        for (int64_t c = 0; c < nc; ++c) d[c] = t[c * block];
                    }
                }
            });
        return;
    }
#endif
    const int64_t tile_rows = (rows + block - 1) / block;
    const int64_t tile_cols = (cols + block - 1) / block;
    const int64_t tile_grain =
        std::max<int64_t>(1, parallel::GRAIN_SIZE / (block * block));
    parallel::parallel_for(0, tile_rows * tile_cols, tile_grain,
        [=](int64_t begin, int64_t end) {
            alignas(64) T tile[block * block];
            for (int64_t tile_id = begin; tile_id < end; ++tile_id) {
                const int64_t row0 = (tile_id / tile_cols) * block;
                const int64_t col0 = (tile_id % tile_cols) * block;
                const int64_t nr = std::min(block, rows - row0);
                const int64_t nc = std::min(block, cols - col0);
                for (int64_t c = 0; c < nc; ++c) {
                    std::memcpy(tile + c * block, src + (col0 + c) * lda + row0,
                                static_cast<size_t>(nr) * sizeof(T));
                }
                for (int64_t r = 0; r < nr; ++r) {
                    const T* t = tile + r;
                    T* d = dst + (row0 + r) * cols + col0;
                    for (int64_t c = 0; c < nc; ++c) d[c] = t[c * block];
                }
            }
        });
}

template <typename self_t, typename src_t>
void parallel_strided_copy(self_t* dst, const std::vector<int64_t>& dst_strides_in,
                           const src_t* src, const std::vector<int64_t>& src_strides_in,
                           const std::vector<int64_t>& sizes) {
    const int ndim = static_cast<int>(sizes.size());
    std::vector<int64_t> o_sizes, o_dstr, o_sstr;
    o_sizes.reserve(ndim);
    o_dstr.reserve(ndim);
    o_sstr.reserve(ndim);
    for (int i = 0; i < ndim; ++i) {
        if (sizes[i] == 1) continue;
        if (sizes[i] == 0) return;
        o_sizes.push_back(sizes[i]);
        o_dstr.push_back(dst_strides_in[i]);
        o_sstr.push_back(src_strides_in[i]);
    }
    const int m = static_cast<int>(o_sizes.size());
    if (m == 0) {
        *dst = copy_cast<self_t>(src[0]);
        return;
    }

    std::vector<int> order(m);
    for (int i = 0; i < m; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (o_dstr[a] != o_dstr[b]) return o_dstr[a] > o_dstr[b];
        return o_sstr[a] > o_sstr[b];
    });
    std::vector<int64_t> c_sizes(m), c_dstr(m), c_sstr(m);
    for (int i = 0; i < m; ++i) {
        c_sizes[i] = o_sizes[order[i]];
        c_dstr[i] = o_dstr[order[i]];
        c_sstr[i] = o_sstr[order[i]];
    }

    if constexpr (std::is_same_v<self_t, src_t>) {
        int ti = -1, tj = -1;
        for (int i = 0; i < m && ti < 0; ++i) {
            if (c_sstr[i] != 1) continue;
            for (int j = 0; j < m; ++j) {
                if (j == i || c_dstr[j] != 1) continue;
                if (c_dstr[i] != c_sizes[j]) continue;
                if (c_sstr[j] < c_sizes[i]) continue;
                if (c_sizes[i] * c_sizes[j] < 256) continue;
                ti = i;
                tj = j;
                break;
            }
        }
        if (ti >= 0) {
            const int64_t rows = c_sizes[ti];
            const int64_t cols = c_sizes[tj];
            const int64_t lda = c_sstr[tj];
            std::vector<int64_t> osz, od, os;
            for (int k = 0; k < m; ++k) {
                if (k == ti || k == tj) continue;
                osz.push_back(c_sizes[k]);
                od.push_back(c_dstr[k]);
                os.push_back(c_sstr[k]);
            }
            const int64_t outer =
                std::accumulate(osz.begin(), osz.end(), int64_t{1},
                                std::multiplies<int64_t>{});
            const int64_t grain = std::max<int64_t>(
                1, parallel::GRAIN_SIZE / std::max<int64_t>(rows * cols, 1));
            parallel::parallel_for(0, outer, grain,
                [&](int64_t b, int64_t e) {
                    std::vector<int64_t> idx(osz.size(), 0);
                    int64_t d_off = 0, s_off = 0;
                    int64_t rest = b;
                    for (int i = static_cast<int>(osz.size()) - 1; i >= 0; --i) {
                        const int64_t q = rest / osz[i];
                        idx[i] = rest - q * osz[i];
                        rest = q;
                        d_off += idx[i] * od[i];
                        s_off += idx[i] * os[i];
                    }
                    for (int64_t o = b; o < e; ++o) {
                        transpose_blocked_lda(dst + d_off, src + s_off, rows,
                                              cols, lda);
                        for (int i = static_cast<int>(osz.size()) - 1; i >= 0; --i) {
                            if (++idx[i] < osz[i]) {
                                d_off += od[i];
                                s_off += os[i];
                                break;
                            }
                            idx[i] = 0;
                            d_off -= (osz[i] - 1) * od[i];
                            s_off -= (osz[i] - 1) * os[i];
                        }
                    }
                });
            return;
        }
    }

    // Only swap an inner unit-stride destination dim when the source dim is
    // non-unit AND non-broadcast; a broadcast inner dim (c_sstr == 0) with
    // unit destination stride fills contiguously via broadcast store.
    if (m >= 2 && c_dstr[m - 1] == 1 && c_sstr[m - 1] != 1 && c_sstr[m - 1] != 0) {
        for (int j = m - 2; j >= 0; --j) {
            if (c_sstr[j] == 1) {
                std::swap(c_sizes[j], c_sizes[m - 1]);
                std::swap(c_dstr[j], c_dstr[m - 1]);
                std::swap(c_sstr[j], c_sstr[m - 1]);
                break;
            }
        }
    }

    // Coalesce adjacent dimensions whose strides form a single regular step
    // on both source and destination (e.g. 4D slice or broadcast -> 2D loop).
    int cm = 0;
    for (int i = 0; i < m; ++i) {
        if (cm > 0 &&
            c_dstr[cm - 1] == c_sizes[i] * c_dstr[i] &&
            c_sstr[cm - 1] == c_sizes[i] * c_sstr[i]) {
            c_sizes[cm - 1] *= c_sizes[i];
            c_dstr[cm - 1] = c_dstr[i];
            c_sstr[cm - 1] = c_sstr[i];
        } else {
            c_sizes[cm] = c_sizes[i];
            c_dstr[cm] = c_dstr[i];
            c_sstr[cm] = c_sstr[i];
            ++cm;
        }
    }
    c_sizes.resize(cm);
    c_dstr.resize(cm);
    c_sstr.resize(cm);

    const int64_t inner_len = c_sizes[cm - 1];
    const int64_t d_is = c_dstr[cm - 1];
    const int64_t s_is = c_sstr[cm - 1];
    constexpr int64_t kCopyGrain = 8192;

    auto copy_range = [&](int64_t dst_off, int64_t src_off, int64_t len) {
        if (d_is == 1 && s_is == 1) {
            if constexpr (std::is_same_v<self_t, src_t>) {
                std::memcpy(dst + dst_off, src + src_off,
                            static_cast<size_t>(len) * sizeof(self_t));
            } else {
                cast_contiguous(dst + dst_off, src + src_off, len);
            }
        } else if (d_is == 1 && s_is == 0) {
            const self_t val = copy_cast<self_t>(src[src_off]);
            std::fill_n(dst + dst_off, len, val);
        } else {
            for (int64_t i = 0; i < len; ++i)
                dst[dst_off + i * d_is] = copy_cast<self_t>(src[src_off + i * s_is]);
        }
    };

    if (cm == 1) {
        parallel::parallel_for(0, inner_len, kCopyGrain,
                               [&](int64_t b, int64_t e) {
                                   copy_range(b * d_is, b * s_is, e - b);
                               });
        return;
    }

    const int od = cm - 1;
    const int64_t outer =
        std::accumulate(c_sizes.begin(), c_sizes.begin() + od, int64_t{1},
                        std::multiplies<int64_t>{});
    const int64_t grain =
        std::max<int64_t>(1, kCopyGrain / std::max<int64_t>(inner_len, 1));

    if (od == 1) {
        const int64_t od0 = c_dstr[0];
        const int64_t os0 = c_sstr[0];
        parallel::parallel_for(0, outer, grain, [&](int64_t b, int64_t e) {
            int64_t d_off = b * od0;
            int64_t s_off = b * os0;
            for (int64_t o = b; o < e; ++o) {
                copy_range(d_off, s_off, inner_len);
                d_off += od0;
                s_off += os0;
            }
        });
        return;
    }

    std::vector<int64_t> outer_sizes(c_sizes.begin(), c_sizes.end() - 1);
    std::vector<int64_t> outer_dstr(c_dstr.begin(), c_dstr.end() - 1);
    std::vector<int64_t> outer_sstr(c_sstr.begin(), c_sstr.end() - 1);

    parallel::parallel_for(0, outer, grain, [&](int64_t b, int64_t e) {
        int64_t idx_buf[16];
        std::vector<int64_t> idx_heap;
        int64_t* idx = idx_buf;
        if (od > 16) {
            idx_heap.assign(od, 0);
            idx = idx_heap.data();
        } else {
            for (int i = 0; i < od; ++i) idx[i] = 0;
        }
        int64_t d_off = 0, s_off = 0;
        int64_t rest = b;
        for (int i = od - 1; i >= 0; --i) {
            const int64_t q = rest / outer_sizes[i];
            idx[i] = rest - q * outer_sizes[i];
            rest = q;
            d_off += idx[i] * outer_dstr[i];
            s_off += idx[i] * outer_sstr[i];
        }
        for (int64_t o = b; o < e; ++o) {
            copy_range(d_off, s_off, inner_len);
            for (int i = od - 1; i >= 0; --i) {
                ++idx[i];
                d_off += outer_dstr[i];
                s_off += outer_sstr[i];
                if (idx[i] < outer_sizes[i]) break;
                d_off -= outer_dstr[i] * idx[i];
                s_off -= outer_sstr[i] * idx[i];
                idx[i] = 0;
            }
        }
    });
}

// Helper for dynamic dispatch
template <typename T>
struct TypeTag { using type = T; };

template <typename F>
void dispatch_dtype(DType dtype, F&& callback) {
    #define DISPATCH_CASE(ctype, name) \
    case DType::name: { \
        callback(TypeTag<ctype>{}); \
        return; \
    }

    // Quantized dtypes share their underlying integer code type: copies and
    // casts move the raw codes, quantizer metadata rides on the impl.
    switch (dtype) {
        case DType::QInt8: {
            callback(TypeTag<int8_t>{});
            return;
        }
        case DType::QUInt8: {
            callback(TypeTag<uint8_t>{});
            return;
        }
        case DType::QInt32: {
            callback(TypeTag<int32_t>{});
            return;
        }
        default:
            break;
    }
    switch (dtype) {
        TENSORPLAY_FORALL_SCALAR_TYPES_WITH_COMPLEX_AND_FP8(DISPATCH_CASE)
        default:
            throw std::runtime_error("Unsupported dtype in dispatch");
    }
    #undef DISPATCH_CASE
}

// ---------------------------------------------------------------------------
// Vectorized floating-point and integer widening casts for contiguous ranges.
// Per-function target attributes keep the rest of each TU at baseline -march.
// ---------------------------------------------------------------------------
#if defined(__x86_64__)
__attribute__((target("avx2,f16c")))
inline void f32_to_f16_simd(const float* src, uint16_t* dst, int64_t n) {
    constexpr int k = 8;
    int64_t i = 0;
    for (; i + k <= n; i += k) {
        __m256 v = _mm256_loadu_ps(src + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i)
        dst[i] = copy_cast<Half>(src[i]).x;
}

__attribute__((target("avx2,f16c")))
inline void f16_to_f32_simd(const uint16_t* src, float* dst, int64_t n) {
    constexpr int k = 8;
    int64_t i = 0;
    for (; i + k <= n; i += k) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
    for (; i < n; ++i)
        dst[i] = copy_cast<float>(Half(src[i], Half::from_bits()));
}

__attribute__((target("avx512f,avx512bw")))
inline void f32_to_bf16_avx512(const float* src, uint16_t* dst, int64_t n) {
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i bias = _mm512_set1_epi32(0x7FFF);
    const __m512i quiet_nan = _mm512_set1_epi32(0x7FC0);
    constexpr int k = 16;
    int64_t i = 0;
    for (; i + k <= n; i += k) {
        __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
        __m512i r = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
        r = _mm512_add_epi32(_mm512_add_epi32(u, r), bias);
        __m512i high = _mm512_srli_epi32(r, 16);
        const __mmask16 ordered = _mm512_cmp_ps_mask(
            _mm512_castsi512_ps(u), _mm512_castsi512_ps(u), _CMP_ORD_Q);
        high = _mm512_mask_mov_epi32(quiet_nan, ordered, high);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm512_cvtepi32_epi16(high));
    }
    for (; i < n; ++i)
        dst[i] = copy_cast<BFloat16>(src[i]).x;
}

__attribute__((target("avx2,ssse3")))
inline void f32_to_bf16_avx2_rne(const float* src, uint16_t* dst, int64_t n) {
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i bias = _mm256_set1_epi32(0x7FFF);
    const __m256i quiet_nan = _mm256_set1_epi32(0x7FC0);
    const __m128i pick = _mm_set_epi8(
        char(-1), char(-1), char(-1), char(-1),
        char(-1), char(-1), char(-1), char(-1),
        char(13), char(12), char(9), char(8),
        char(5), char(4), char(1), char(0));
    constexpr int k = 8;
    int64_t i = 0;
    for (; i + k <= n; i += k) {
        __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i r = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
        r = _mm256_add_epi32(_mm256_add_epi32(u, r), bias);
        __m256i out = _mm256_srli_epi32(r, 16);
        const __m256 ordered = _mm256_cmp_ps(_mm256_castsi256_ps(u),
                                             _mm256_castsi256_ps(u), _CMP_ORD_Q);
        out = _mm256_blendv_epi8(quiet_nan, out, _mm256_castps_si256(ordered));
        __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(out), pick);
        __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(out, 1), pick);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm_unpacklo_epi64(lo, hi));
    }
    for (; i < n; ++i)
        dst[i] = copy_cast<BFloat16>(src[i]).x;
}

__attribute__((target("avx2")))
inline void bf16_to_f32_simd(const uint16_t* src, float* dst, int64_t n) {
    constexpr int k = 8;
    int64_t i = 0;
    for (; i + k <= n; i += k) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256i w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(w));
    }
    for (; i < n; ++i)
        dst[i] = copy_cast<float>(BFloat16(src[i], BFloat16::from_bits()));
}

inline bool cpu_has_f16c() {
    static const bool ok = __builtin_cpu_supports("f16c") != 0;
    return ok;
}
inline bool cpu_has_wide_narrowing() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0 &&
                           __builtin_cpu_supports("avx512bw") != 0;
    return ok;
}

template <typename dst_t, typename src_t>
__attribute__((target("avx2")))
inline void widen_int_simd(dst_t* dst, const src_t* src, int64_t n) {
    constexpr int64_t k = 8;
    int64_t i = 0;
    for (; i + k <= n; i += k) {
        __m256i lo;
        __m256i hi;
        if constexpr (sizeof(src_t) == 1) {
            const __m128i raw = _mm_loadl_epi64(
                reinterpret_cast<const __m128i*>(src + i));
            if constexpr (std::is_unsigned_v<src_t>) {
                lo = _mm256_cvtepu8_epi64(raw);
                hi = _mm256_cvtepu8_epi64(_mm_srli_si128(raw, 4));
            } else {
                lo = _mm256_cvtepi8_epi64(raw);
                hi = _mm256_cvtepi8_epi64(_mm_srli_si128(raw, 4));
            }
        } else if constexpr (sizeof(src_t) == 2) {
            const __m128i raw = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(src + i));
            if constexpr (std::is_unsigned_v<src_t>) {
                lo = _mm256_cvtepu16_epi64(raw);
                hi = _mm256_cvtepu16_epi64(_mm_srli_si128(raw, 8));
            } else {
                lo = _mm256_cvtepi16_epi64(raw);
                hi = _mm256_cvtepi16_epi64(_mm_srli_si128(raw, 8));
            }
        } else {
            const __m256i raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(src + i));
            if constexpr (std::is_unsigned_v<src_t>) {
                lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(raw));
                hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(raw, 1));
            } else {
                lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(raw));
                hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(raw, 1));
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), lo);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 4), hi);
    }
    for (; i < n; ++i) dst[i] = copy_cast<dst_t>(src[i]);
}

__attribute__((target("avx2,fma"), noinline))
inline void widen_f32_to_f64_simd(const float* src, double* dst, int64_t len) {
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        _mm256_storeu_pd(dst + i, _mm256_cvtps_pd(_mm_loadu_ps(src + i)));
        _mm256_storeu_pd(dst + i + 4, _mm256_cvtps_pd(_mm_loadu_ps(src + i + 4)));
    }
    for (; i < len; ++i) dst[i] = static_cast<double>(src[i]);
}

__attribute__((target("avx2,fma"), noinline))
inline void narrow_f64_to_f32_simd(const double* src, float* dst, int64_t len) {
    int64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        _mm_storeu_ps(dst + i, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i)));
        _mm_storeu_ps(dst + i + 4, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 4)));
    }
    for (; i < len; ++i) dst[i] = static_cast<float>(src[i]);
}
__attribute__((target("avx2,ssse3")))
inline void f32_to_fp8e4m3fn_avx2(const float* src, uint8_t* dst, int64_t n) {
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i abs_mask = _mm256_set1_epi32(0x7fffffff);
    const __m256i fp8_max_m1 = _mm256_set1_epi32(static_cast<int>((UINT32_C(1087) << 20) - 1));
    const __m256i fp32_inf = _mm256_set1_epi32(0x7f800000);
    const __m256i denorm_thresh = _mm256_set1_epi32(static_cast<int>(UINT32_C(121) << 23));
    const __m256i denorm_mask = _mm256_set1_epi32(static_cast<int>(UINT32_C(141) << 23));
    const __m256i norm_bias =
        _mm256_set1_epi32(static_cast<int>(((UINT32_C(7) - UINT32_C(127)) << 23) + UINT32_C(0x7ffff)));
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i c_7e = _mm256_set1_epi32(0x7e);
    const __m256i c_7f = _mm256_set1_epi32(0x7f);
    const __m128i pack_bytes = _mm_set_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, 12, 8, 4, 0);

    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i sign = _mm256_and_si256(bits, sign_mask);
        const __m256i f_bits = _mm256_and_si256(bits, abs_mask);

        // Normal path: round-to-nearest-even and saturate 0x7f -> 0x7e.
        const __m256i mant_odd = _mm256_and_si256(_mm256_srli_epi32(f_bits, 20), one);
        const __m256i rounded = _mm256_add_epi32(_mm256_add_epi32(f_bits, norm_bias), mant_odd);
        __m256i res = _mm256_srli_epi32(rounded, 20);
        res = _mm256_blendv_epi8(res, c_7e, _mm256_cmpeq_epi32(res, c_7f));

        // Subnormal path (f_bits < 121 << 23).
        const __m256i is_denorm = _mm256_cmpgt_epi32(denorm_thresh, f_bits);
        if (_mm256_movemask_epi8(is_denorm) != 0) {
            const __m256 sum = _mm256_add_ps(_mm256_castsi256_ps(f_bits),
                                             _mm256_castsi256_ps(denorm_mask));
            const __m256i denorm_res = _mm256_sub_epi32(_mm256_castps_si256(sum), denorm_mask);
            res = _mm256_blendv_epi8(res, denorm_res, is_denorm);
        }

        // Overflow / Inf / NaN path (f_bits >= 1087 << 20).
        const __m256i is_ovf = _mm256_cmpgt_epi32(f_bits, fp8_max_m1);
        if (_mm256_movemask_epi8(is_ovf) != 0) {
            const __m256i is_nan = _mm256_cmpgt_epi32(f_bits, fp32_inf);
            const __m256i ovf_res = _mm256_blendv_epi8(c_7e, c_7f, is_nan);
            res = _mm256_blendv_epi8(res, ovf_res, is_ovf);
        }

        res = _mm256_or_si256(res, _mm256_srli_epi32(sign, 24));
        const __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(res), pack_bytes);
        const __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(res, 1), pack_bytes);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i),
                         _mm_unpacklo_epi32(lo, hi));
    }
    for (; i < n; ++i) {
        dst[i] = fp8e4m3fn_from_fp32_value(src[i]);
    }
}

__attribute__((target("avx2,ssse3")))
inline void f32_to_fp8e5m2_avx2(const float* src, uint8_t* dst, int64_t n) {
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i abs_mask = _mm256_set1_epi32(0x7fffffff);
    const __m256i fp8_max_m1 = _mm256_set1_epi32(static_cast<int>((UINT32_C(143) << 23) - 1));
    const __m256i fp32_inf = _mm256_set1_epi32(0x7f800000);
    const __m256i denorm_thresh = _mm256_set1_epi32(static_cast<int>(UINT32_C(113) << 23));
    const __m256i denorm_mask = _mm256_set1_epi32(static_cast<int>(UINT32_C(134) << 23));
    const __m256i norm_bias =
        _mm256_set1_epi32(static_cast<int>(((UINT32_C(15) - UINT32_C(127)) << 23) + UINT32_C(0xfffff)));
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i c_7c = _mm256_set1_epi32(0x7c);
    const __m256i c_7f = _mm256_set1_epi32(0x7f);
    const __m128i pack_bytes = _mm_set_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1,
        -1, -1, -1, -1, 12, 8, 4, 0);

    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i sign = _mm256_and_si256(bits, sign_mask);
        const __m256i f_bits = _mm256_and_si256(bits, abs_mask);

        // Normal path: round-to-nearest-even.
        const __m256i mant_odd = _mm256_and_si256(_mm256_srli_epi32(f_bits, 21), one);
        const __m256i rounded = _mm256_add_epi32(_mm256_add_epi32(f_bits, norm_bias), mant_odd);
        __m256i res = _mm256_srli_epi32(rounded, 21);

        // Subnormal path (f_bits < 113 << 23).
        const __m256i is_denorm = _mm256_cmpgt_epi32(denorm_thresh, f_bits);
        if (_mm256_movemask_epi8(is_denorm) != 0) {
            const __m256 sum = _mm256_add_ps(_mm256_castsi256_ps(f_bits),
                                             _mm256_castsi256_ps(denorm_mask));
            const __m256i denorm_res = _mm256_sub_epi32(_mm256_castps_si256(sum), denorm_mask);
            res = _mm256_blendv_epi8(res, denorm_res, is_denorm);
        }

        // Overflow / Inf / NaN path (f_bits >= 143 << 23).
        const __m256i is_ovf = _mm256_cmpgt_epi32(f_bits, fp8_max_m1);
        if (_mm256_movemask_epi8(is_ovf) != 0) {
            const __m256i is_nan = _mm256_cmpgt_epi32(f_bits, fp32_inf);
            const __m256i ovf_res = _mm256_blendv_epi8(c_7c, c_7f, is_nan);
            res = _mm256_blendv_epi8(res, ovf_res, is_ovf);
        }

        res = _mm256_or_si256(res, _mm256_srli_epi32(sign, 24));
        const __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(res), pack_bytes);
        const __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(res, 1), pack_bytes);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i),
                         _mm_unpacklo_epi32(lo, hi));
    }
    for (; i < n; ++i) {
        dst[i] = fp8e5m2_from_fp32_value(src[i]);
    }
}

#endif // __x86_64__

template <typename Fp8T>
inline const float* fp8_to_f32_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            t[static_cast<size_t>(i)] =
                static_cast<float>(Fp8T::from_bits(static_cast<uint8_t>(i)));
        }
        return t;
    }();
    return lut.data();
}

template <typename dst_t, typename src_t>
void cast_contiguous(dst_t* dst, const src_t* src, int64_t len) {
    if constexpr (std::is_same_v<dst_t, float> &&
                  (std::is_same_v<src_t, Float8_e4m3fn> ||
                   std::is_same_v<src_t, Float8_e5m2> ||
                   std::is_same_v<src_t, Float8_e4m3fnuz> ||
                   std::is_same_v<src_t, Float8_e5m2fnuz>)) {
        const float* lut = fp8_to_f32_lut<src_t>();
        const auto* bytes = reinterpret_cast<const uint8_t*>(src);
        int64_t i = 0;
        for (; i + 4 <= len; i += 4) {
            dst[i + 0] = lut[bytes[i + 0]];
            dst[i + 1] = lut[bytes[i + 1]];
            dst[i + 2] = lut[bytes[i + 2]];
            dst[i + 3] = lut[bytes[i + 3]];
        }
        for (; i < len; ++i) dst[i] = lut[bytes[i]];
        return;
    }
#if defined(__x86_64__)
    if constexpr (std::is_same_v<dst_t, Float8_e4m3fn> && std::is_same_v<src_t, float>) {
        if (__builtin_cpu_supports("avx2")) {
            f32_to_fp8e4m3fn_avx2(src, &dst->x, len);
            return;
        }
    } else if constexpr (std::is_same_v<dst_t, Float8_e5m2> && std::is_same_v<src_t, float>) {
        if (__builtin_cpu_supports("avx2")) {
            f32_to_fp8e5m2_avx2(src, &dst->x, len);
            return;
        }
    }
    if constexpr (std::is_same_v<dst_t, Half> && std::is_same_v<src_t, float>) {
        if (cpu_has_f16c()) { f32_to_f16_simd(src, &dst->x, len); return; }
    } else if constexpr (std::is_same_v<dst_t, float> && std::is_same_v<src_t, Half>) {
        if (cpu_has_f16c()) { f16_to_f32_simd(&src->x, dst, len); return; }
    } else if constexpr (std::is_same_v<dst_t, BFloat16> && std::is_same_v<src_t, float>) {
        if (cpu_has_wide_narrowing()) { f32_to_bf16_avx512(src, &dst->x, len); return; }
        if (cpu_has_f16c() || __builtin_cpu_supports("avx2")) {
            f32_to_bf16_avx2_rne(src, &dst->x, len); return;
        }
    } else if constexpr (std::is_same_v<dst_t, float> && std::is_same_v<src_t, BFloat16>) {
        if (__builtin_cpu_supports("avx2")) { bf16_to_f32_simd(&src->x, dst, len); return; }
    } else if constexpr (std::is_same_v<dst_t, double> && std::is_same_v<src_t, float>) {
        if (__builtin_cpu_supports("avx2")) { widen_f32_to_f64_simd(src, dst, len); return; }
    } else if constexpr (std::is_same_v<dst_t, float> && std::is_same_v<src_t, double>) {
        if (__builtin_cpu_supports("avx2")) { narrow_f64_to_f32_simd(src, dst, len); return; }
    } else if constexpr (std::is_integral_v<dst_t> && sizeof(dst_t) == 8 &&
                         std::is_integral_v<src_t> && sizeof(src_t) <= 4) {
        if (__builtin_cpu_supports("avx2")) { widen_int_simd(dst, src, len); return; }
    }
#endif
    for (int64_t i = 0; i < len; ++i)
        dst[i] = copy_cast<dst_t>(src[i]);
}

template <typename self_t>
void copy_cpu_for_dst(Tensor& self, const Tensor& src) {
    if (self.dim() == 0 && src.dim() == 0) {
        dispatch_dtype(src.dtype(), [&](auto src_tag) {
            using src_t = typename decltype(src_tag)::type;
            self.data_ptr<self_t>()[0] =
                copy_cast<self_t>(src.data_ptr<src_t>()[0]);
        });
        return;
    }

    const auto shape_vec = static_cast<std::vector<int64_t>>(self.shape());
    const auto self_strides = static_cast<std::vector<int64_t>>(self.strides());
    const auto src_strides = static_cast<std::vector<int64_t>>(src.strides());
    const auto rm_strides = SizesAndStrides::compute_contiguous_strides(shape_vec);
    const bool both_row_major =
        (self.shape() == src.shape()) &&
        (self_strides == rm_strides) &&
        (src_strides == rm_strides);

    dispatch_dtype(src.dtype(), [&](auto src_tag) {
        using src_t = typename decltype(src_tag)::type;

        if (both_row_major) {
            if constexpr (std::is_same_v<self_t, src_t>) {
                const size_t nbytes =
                    static_cast<size_t>(self.numel()) * self.itemsize();
                parallel_copy_bytes(self.data_ptr(), src.data_ptr(), nbytes);
                return;
            } else {
                const int64_t n = self.numel();
                auto* d = self.data_ptr<self_t>();
                const auto* s = src.data_ptr<src_t>();
                if (n > 1 && n >= parallel::GRAIN_SIZE) {
                    parallel::parallel_for(0, n, parallel::GRAIN_SIZE,
                        [&](int64_t b, int64_t e) {
                            cast_contiguous(d + b, s + b, e - b);
                        });
                    return;
                }
                cast_contiguous(d, s, n);
                return;
            }
        }

#if defined(__x86_64__) || defined(_M_X64)
        // NCHW -> NHWC tiled transpose for 4-byte dtypes with 16-channel
        // alignment: moves each source cache line once with optional NT stores.
        if constexpr (std::is_same_v<self_t, src_t> && sizeof(self_t) == 4) {
            static const bool has_avx2 = ::tp_cpu_supports_avx2();
            if (has_avx2 && self.dim() == 4 && self.shape() == src.shape() &&
                self.numel() > 0) {
                const int64_t n = self.size(0), c = self.size(3);
                const int64_t h = self.size(1), w = self.size(2);
                const int64_t spatial = h * w;
                if (c % 16 == 0 && spatial % 16 == 0 &&
                    self_strides[0] == spatial * c && self_strides[1] == w * c &&
                    self_strides[2] == c && self_strides[3] == 1 &&
                    src_strides[0] == c * spatial && src_strides[1] == w &&
                    src_strides[2] == 1 && src_strides[3] == spatial) {
                    const int64_t per_image = c / 16;
                    const int64_t blocks = n * per_image;
                    constexpr bool perm_nt = true;
                    const float* sptr = static_cast<const float*>(src.data_ptr());
                    float* dptr = static_cast<float*>(self.data_ptr());
                    parallel::parallel_for(0, blocks, 1, [&](int64_t b, int64_t e) {
                        for (int64_t k = b; k < e; ++k) {
                            const int64_t img = k / per_image;
                            const int64_t cb = k % per_image;
                            const float* in = sptr + (img * c + cb * 16) * spatial;
                            float* out = dptr + img * spatial * c + cb * 16;
                            if (c % 64 == 0) {
                                if (cb % 4 == 0)
                                    blk16::planes_to_pixels64(in, out, spatial, c, perm_nt);
                                continue;
                            }
                            blk16::planes_to_pixels(in, out, 1, spatial, c, perm_nt);
                        }
                    });
                    return;
                }
            }
        }
#endif

        parallel_strided_copy(self.data_ptr<self_t>(), self_strides,
                              src.data_ptr<src_t>(), src_strides,
                              shape_vec);
    });
}

#ifdef USE_MPS
template <typename self_t>
void copy_mps_for_dst(Tensor& self, const Tensor& src) {
    const auto shape_vec = static_cast<std::vector<int64_t>>(self.shape());
    const auto self_strides = static_cast<std::vector<int64_t>>(self.strides());
    const auto src_strides = static_cast<std::vector<int64_t>>(src.strides());
    const auto rm_strides = SizesAndStrides::compute_contiguous_strides(shape_vec);
    const bool both_row_major =
        (self.shape() == src.shape()) &&
        (self_strides == rm_strides) &&
        (src_strides == rm_strides);

    dispatch_dtype(src.dtype(), [&](auto src_tag) {
        using src_t = typename decltype(src_tag)::type;
        if (both_row_major) {
            if constexpr (std::is_same_v<self_t, src_t>) {
                std::memcpy(self.data_ptr(), src.data_ptr(),
                            static_cast<size_t>(self.numel()) * self.itemsize());
                return;
            } else {
                self_t* d = self.data_ptr<self_t>();
                const src_t* s = src.data_ptr<src_t>();
                for (int64_t i = 0; i < self.numel(); ++i) {
                    d[i] = copy_cast<self_t>(s[i]);
                }
                return;
            }
        }
        parallel_strided_copy(self.data_ptr<self_t>(), self_strides,
                              src.data_ptr<src_t>(), src_strides,
                              shape_vec);
    });
}
#endif

// Per-destination-dtype-group shard entry points (defined in copy_shards/*.cpp).
bool copy_cpu_float(Tensor& self, const Tensor& src);
bool copy_cpu_signed_int(Tensor& self, const Tensor& src);
bool copy_cpu_unsigned_int(Tensor& self, const Tensor& src);
bool copy_cpu_fp8(Tensor& self, const Tensor& src);
bool copy_cpu_complex(Tensor& self, const Tensor& src);

#ifdef USE_MPS
bool copy_mps_float(Tensor& self, const Tensor& src);
bool copy_mps_signed_int(Tensor& self, const Tensor& src);
bool copy_mps_unsigned_int(Tensor& self, const Tensor& src);
bool copy_mps_fp8(Tensor& self, const Tensor& src);
bool copy_mps_complex(Tensor& self, const Tensor& src);
#endif

} // namespace cpu
} // namespace tensorplay
