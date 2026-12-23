#pragma once

// The backward parameters and leaf declarations for the fused CuTe
// FlashAttention backward schedule.
//
// Only the parameter struct, shared-memory query, and leaf launcher
// declarations live here -- no CuTe or device kernel headers are pulled in,
// so the dispatcher (FlashBwdDispatch.cpp) stays a pure host translation unit
// and AttentionKernels.cu compiles without instantiating any CuTe backward
// kernels.

#include <cstdint>

#include "FlashFwdParams.h"

namespace tensorplay_native_flash {

template <typename ElementT, int D, bool IsDropout, bool IsCausal>
void launch_tp_flash_bwd(
    Flash_bwd_params& params,
    int64_t B, int64_t H, int64_t lq, int64_t lk,
    bool has_alibi, bool varlen, cudaStream_t stream);

void run_tp_flash_bwd(
    Flash_bwd_params& params,
    int64_t B, int64_t H, int64_t lq, int64_t lk,
    bool has_alibi, bool varlen, bool is_dropout,
    cudaStream_t stream);

// Dynamic shared memory (bytes) required by the backward schedule for head
// width ``d``, or -1 when ``d`` has no schedule. Verified at compile time
// against BwdKernelTraitsFor<D, cutlass::half_t> in FlashBwdLauncher.h.
constexpr int tp_flash_bwd_smem_bytes(int64_t d) {
  switch (d) {
    case 32:  return 98304;
    case 64:  return 73728;
    case 96:  return 94208;
    case 128: return 81920;
    case 192: return 98304;
    case 256: return 98304;
    default:  return -1;
  }
}

}  // namespace tensorplay_native_flash
