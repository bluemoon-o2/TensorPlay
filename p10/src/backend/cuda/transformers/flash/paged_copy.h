#pragma once

#include <cstdint>
#include <cute/tensor.hpp>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {

// Row-wise paged global-to-shared copy for arbitrary positive page_block_size
// (including page sizes smaller than kBlockN or not dividing kBlockN).
// Each thread-local slice S_proto(_, m, k) lies on a single logical row
// identity_MN(0, m, 0) along the contiguous head-dim axis, so hardware
// cp.async 128-bit vector loads remain active with zero extra shared memory.
template <bool Is_even_MN = true, bool Is_even_K = true,
          bool Clear_OOB_MN = false, bool Clear_OOB_K = true,
          typename TiledCopy, typename EngineS, typename LayoutS,
          typename Element, typename EngineD, typename LayoutD,
          typename EngineC, typename LayoutC,
          typename EngineP, typename LayoutP>
__forceinline__ __device__ void copy_paged(
    TiledCopy tiled_copy,
    cute::Tensor<EngineS, LayoutS> const &S_proto,
    const Element *__restrict__ base_head_ptr,
    const int *__restrict__ block_table,
    const int64_t batch_stride,
    const int64_t row_stride,
    const int tile_row_offset,
    const int page_size,
    const bool page_size_pow2,
    const int page_size_shift,
    const int page_size_mask,
    cute::Tensor<EngineD, LayoutD> &D,
    cute::Tensor<EngineC, LayoutC> const &identity_MN,
    cute::Tensor<EngineP, LayoutP> const &predicate_K,
    const int max_MN = 0) {
    CUTE_STATIC_ASSERT_V(cute::rank(S_proto) == cute::Int<3>{});
    CUTE_STATIC_ASSERT_V(cute::rank(D) == cute::Int<3>{});
    CUTE_STATIC_ASSERT_V(cute::size<0>(S_proto) == cute::size<0>(D));
    CUTE_STATIC_ASSERT_V(cute::size<1>(S_proto) == cute::size<1>(D));
    CUTE_STATIC_ASSERT_V(cute::size<2>(S_proto) == cute::size<2>(D));
    static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
    #pragma unroll
    for (int m = 0; m < cute::size<1>(D); ++m) {
        const int local_row = cute::get<0>(identity_MN(0, m, 0));
        if (Is_even_MN || local_row < max_MN) {
            const int global_row = tile_row_offset + local_row;
            const int page_idx = page_size_pow2
                ? (global_row >> page_size_shift)
                : (global_row / page_size);
            const int page_off = page_size_pow2
                ? (global_row & page_size_mask)
                : (global_row - page_idx * page_size);
            const int64_t phys_page = static_cast<int64_t>(block_table[page_idx]);
            const Element *row_ptr = base_head_ptr
                + phys_page * batch_stride
                + static_cast<int64_t>(page_off) * row_stride;
            #pragma unroll
            for (int k = 0; k < cute::size<2>(D); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    const int col = cute::get<1>(identity_MN(0, m, k));
                    auto src_slice = cute::make_tensor(
                        cute::make_gmem_ptr(const_cast<Element *>(row_ptr + col)),
                        S_proto(cute::_, m, k).layout());
                    cute::copy(tiled_copy, src_slice, D(cute::_, m, k));
                } else if (Clear_OOB_K) {
                    cute::clear(D(cute::_, m, k));
                }
            }
        } else if (Clear_OOB_MN) {
            cute::clear(D(cute::_, m, cute::_));
        }
    }
}

// Row-wise paged global-to-global append copy for arbitrary page_block_size.
template <bool Is_even_K = true,
          typename EngineS, typename LayoutS,
          typename EngineD, typename LayoutD, typename Element,
          typename EngineC, typename LayoutC,
          typename EngineP, typename LayoutP>
__forceinline__ __device__ void copy_w_min_idx_paged(
    cute::Tensor<EngineS, LayoutS> const &S,
    cute::Tensor<EngineD, LayoutD> const &D_proto,
    Element *__restrict__ base_head_ptr,
    const int *__restrict__ block_table,
    const int64_t batch_stride,
    const int64_t row_stride,
    const int tile_row_offset,
    const int page_size,
    const bool page_size_pow2,
    const int page_size_shift,
    const int page_size_mask,
    cute::Tensor<EngineC, LayoutC> const &identity_MN,
    cute::Tensor<EngineP, LayoutP> const &predicate_K,
    const int max_MN = 0,
    const int min_MN = 0) {
    CUTE_STATIC_ASSERT_V(cute::rank(S) == cute::Int<3>{});
    CUTE_STATIC_ASSERT_V(cute::rank(D_proto) == cute::Int<3>{});
    CUTE_STATIC_ASSERT_V(cute::size<0>(S) == cute::size<0>(D_proto));
    CUTE_STATIC_ASSERT_V(cute::size<1>(S) == cute::size<1>(D_proto));
    CUTE_STATIC_ASSERT_V(cute::size<2>(S) == cute::size<2>(D_proto));
    #pragma unroll
    for (int m = 0; m < cute::size<1>(S); ++m) {
        const int local_row = cute::get<0>(identity_MN(0, m, 0));
        if (local_row >= min_MN && local_row < max_MN) {
            const int global_row = tile_row_offset + local_row;
            const int page_idx = page_size_pow2
                ? (global_row >> page_size_shift)
                : (global_row / page_size);
            const int page_off = page_size_pow2
                ? (global_row & page_size_mask)
                : (global_row - page_idx * page_size);
            const int64_t phys_page = static_cast<int64_t>(block_table[page_idx]);
            Element *row_ptr = base_head_ptr
                + phys_page * batch_stride
                + static_cast<int64_t>(page_off) * row_stride;
            #pragma unroll
            for (int k = 0; k < cute::size<2>(S); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    const int col = cute::get<1>(identity_MN(0, m, k));
                    auto dst_slice = cute::make_tensor(
                        cute::make_gmem_ptr(row_ptr + col),
                        D_proto(cute::_, m, k).layout());
                    cute::copy(S(cute::_, m, k), dst_slice);
                }
            }
        }
    }
}

}  // namespace FLASH_NAMESPACE
