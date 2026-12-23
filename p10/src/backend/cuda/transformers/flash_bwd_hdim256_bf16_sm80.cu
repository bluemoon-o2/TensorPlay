// One leaf of the fused attention backward schedule, in a file of its own.
//
// Splitting the schedule this way keeps per-TU memory bounded and lets nvcc
// compile every backward variant in parallel.
#include "FlashBwdLauncher.h"

namespace tensorplay_native_flash {

template void launch_tp_flash_bwd<cutlass::bfloat16_t, 256, false, false>(
    Flash_bwd_params& params,
    int64_t B, int64_t H, int64_t lq, int64_t lk,
    bool has_alibi, bool varlen, cudaStream_t stream);

}  // namespace tensorplay_native_flash
