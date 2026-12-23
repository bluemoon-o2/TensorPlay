#pragma once

// The fused CuTe FlashAttention backward kernel launcher, instantiated one
// leaf per translation unit (flash_bwd_hdim*_*_sm80.cu) so the device
// compiler compiles them in parallel with bounded memory.

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "FlashCheck.h"
#include "FlashBwdParams.h"

#ifndef FLASH_NAMESPACE
#define FLASH_NAMESPACE tensorplay_native_flash
#endif

#include "flash/flash_bwd_preprocess_kernel.h"
#include "flash/flash_bwd_kernel.h"

#undef FLASH_NAMESPACE

namespace tensorplay_native_flash {

template <typename KernelTraits>
__global__ void tp_flash_bwd_dot_do_o_kernel(const Flash_bwd_params params) {
  compute_dot_do_o<true, KernelTraits>(params);
}

template <typename KernelTraits, bool IsDropout, bool IsCausal, bool IsLocal,
          bool IsEvenMN, bool HasAlibi, bool IsSoftcap>
__global__ void tp_flash_bwd_dq_dk_dv_kernel(const Flash_bwd_params params) {
  static_assert(!(IsCausal && IsLocal),
                "a causal call is not a local-window call");
  compute_dq_dk_dv_seqk_parallel<
      KernelTraits, IsDropout, IsCausal, IsLocal, HasAlibi, IsEvenMN,
      !HasAlibi, IsSoftcap>(params);
}

template <typename KernelTraits>
__global__ void tp_flash_bwd_convert_dq_kernel(
    const Flash_bwd_params params, int nsplits) {
  convert_dQ<KernelTraits>(params, nsplits);
}

// The schedule each head width runs on: the block sizes and atom layouts the
// launch template picks when the shared-memory budget is tight, which keeps
// every entry launchable on the smallest sm80-and-newer part. The widest
// heads give up the Q double buffer to fit.
template <int D, typename ElementT>
struct BwdKernelTraitsFor;

template <typename T>
struct BwdKernelTraitsFor<32, T> {
  using Traits = ::Flash_bwd_kernel_traits<32, 128, 128, 8, 4, 4, 4, true, false, T>;
};
template <typename T>
struct BwdKernelTraitsFor<64, T> {
  using Traits = ::Flash_bwd_kernel_traits<64, 64, 128, 8, 2, 4, 4, true, false, T>;
};
template <typename T>
struct BwdKernelTraitsFor<96, T> {
  using Traits = ::Flash_bwd_kernel_traits<96, 64, 128, 8, 2, 4, 4, true, false, T>;
};
template <typename T>
struct BwdKernelTraitsFor<128, T> {
  using Traits = ::Flash_bwd_kernel_traits<128, 64, 64, 8, 4, 2, 2, true, false, T>;
};
template <typename T>
struct BwdKernelTraitsFor<192, T> {
  using Traits = ::Flash_bwd_kernel_traits<192, 64, 64, 8, 4, 2, 2, true, true, T>;
};
template <typename T>
struct BwdKernelTraitsFor<256, T> {
  using Traits = ::Flash_bwd_kernel_traits<256, 64, 32, 8, 4, 1, 2, true, true, T>;
};

template <typename ElementT, int D, bool IsDropout, bool IsCausal, bool IsLocal,
          bool IsEvenMN, bool HasAlibi, bool IsSoftcap>
void launch_tp_flash_bwd_dq_dk_dv(
    const Flash_bwd_params& params, dim3 grid, cudaStream_t stream) {
  using KernelTraits = typename BwdKernelTraitsFor<D, ElementT>::Traits;
  constexpr int smem_size = KernelTraits::kSmemSize1colblock;
  auto kernel = &tp_flash_bwd_dq_dk_dv_kernel<KernelTraits, IsDropout, IsCausal,
                                              IsLocal, IsEvenMN, HasAlibi,
                                              IsSoftcap>;
  if (smem_size >= 48 * 1024) {
    TP_FLASH_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  }
  kernel<<<grid, KernelTraits::kNThreads, smem_size, stream>>>(params);
  TP_FLASH_LAUNCH_CHECK();
}

template <typename ElementT, int D, bool IsDropout, bool IsCausal>
void launch_tp_flash_bwd(
    Flash_bwd_params& params,
    int64_t B, int64_t H, int64_t lq, int64_t lk,
    bool has_alibi, bool varlen, cudaStream_t stream) {
  using KernelTraits = typename BwdKernelTraitsFor<D, ElementT>::Traits;
  using HalfTraits = typename BwdKernelTraitsFor<D, cutlass::half_t>::Traits;
  static_assert(
      std::max(HalfTraits::kSmemSize1colblock, HalfTraits::kSmemdQSize) ==
          tp_flash_bwd_smem_bytes(D),
      "tp_flash_bwd_smem_bytes(D) must match BwdKernelTraitsFor<D, half_t>");

  const int m_blocks = static_cast<int>(
      (lq + KernelTraits::kBlockM - 1) / KernelTraits::kBlockM);
  const int n_blocks = static_cast<int>(
      (lk + KernelTraits::kBlockN - 1) / KernelTraits::kBlockN);
  const dim3 grid_m(m_blocks, static_cast<unsigned>(B), static_cast<unsigned>(H));
  const dim3 grid_n(n_blocks, static_cast<unsigned>(B), static_cast<unsigned>(H));

  tp_flash_bwd_dot_do_o_kernel<KernelTraits><<<
      grid_m, KernelTraits::kNThreads, 0, stream>>>(params);
  TP_FLASH_LAUNCH_CHECK();

  // A row block runs past the end of its tensor unless the length divides
  // the block height, and the query and key lengths each divide their own.
  // A linear bias also forces the general boundary predication used by its
  // kernel variant, so the aligned shortcut is only taken without slopes.
  auto launch_core = [&](auto softcap_tag) {
    constexpr bool IsSoftcap = decltype(softcap_tag)::value;
    auto launch_variant = [&](auto local_tag) {
      constexpr bool IsLocal = decltype(local_tag)::value;
      if (has_alibi) {
        launch_tp_flash_bwd_dq_dk_dv<ElementT, D, IsDropout, IsCausal,
                                     IsLocal, false, true, IsSoftcap>(
            params, grid_n, stream);
        return;
      }
      if constexpr (!IsLocal) {
        if (!varlen &&
            lq % KernelTraits::kBlockM == 0 &&
            lk % KernelTraits::kBlockN == 0) {
          launch_tp_flash_bwd_dq_dk_dv<ElementT, D, IsDropout, IsCausal,
                                       false, true, false, IsSoftcap>(
              params, grid_n, stream);
          return;
        }
      }
      // Local windows always need the boundary mask, even on aligned tiles,
      // so they cannot take the even-length shortcut above.
      launch_tp_flash_bwd_dq_dk_dv<ElementT, D, IsDropout, IsCausal,
                                   IsLocal, false, false, IsSoftcap>(
          params, grid_n, stream);
    };
    if constexpr (!IsCausal) {
      if (params.window_size_left >= 0 || params.window_size_right >= 0) {
        launch_variant(std::true_type{});
        return;
      }
    }
    launch_variant(std::false_type{});
  };
  // Softcap + dropout unconditionally throws before reaching the launcher,
  // so avoid instantiating the dead (IsDropout=true, IsSoftcap=true) tree.
  if constexpr (!IsDropout) {
    if (params.softcap > 0.0f) {
      launch_core(std::true_type{});
    } else {
      launch_core(std::false_type{});
    }
  } else {
    launch_core(std::false_type{});
  }

  auto convert_kernel = &tp_flash_bwd_convert_dq_kernel<KernelTraits>;
  if (KernelTraits::kSmemdQSize >= 48 * 1024) {
    TP_FLASH_CHECK(cudaFuncSetAttribute(
        convert_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        KernelTraits::kSmemdQSize));
  }
  convert_kernel<<<grid_m, KernelTraits::kNThreads,
                   KernelTraits::kSmemdQSize, stream>>>(params, 1);
  TP_FLASH_LAUNCH_CHECK();
}

}  // namespace tensorplay_native_flash
