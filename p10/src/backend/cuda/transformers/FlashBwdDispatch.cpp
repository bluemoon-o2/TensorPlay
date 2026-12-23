// The fused CuTe FlashAttention backward dispatcher.
//
// This is a host translation unit on purpose, mirroring FlashFwdDispatch.cpp:
// each backward leaf (per head dim, element type, causal, dropout) is
// explicitly instantiated in its own .cu translation unit so nvcc compiles
// them in parallel with bounded memory.

#include "FlashBwdParams.h"
#include "Exception.h"

namespace tensorplay_native_flash {

void run_tp_flash_bwd(
    Flash_bwd_params& params,
    int64_t B, int64_t H, int64_t lq, int64_t lk,
    bool has_alibi, bool varlen, bool is_dropout,
    cudaStream_t stream) {
  auto dispatch = [&](auto dtype_tag) {
    using ElementT = decltype(dtype_tag);
    BOOL_SWITCH(params.is_causal, IsCausal, [&] {
      BOOL_SWITCH(is_dropout, IsDropout, [&] {
        switch (params.d) {
          case 32:
            launch_tp_flash_bwd<ElementT, 32, IsDropout, IsCausal>(
                params, B, H, lq, lk, has_alibi, varlen, stream);
            return;
          case 64:
            launch_tp_flash_bwd<ElementT, 64, IsDropout, IsCausal>(
                params, B, H, lq, lk, has_alibi, varlen, stream);
            return;
          case 96:
            launch_tp_flash_bwd<ElementT, 96, IsDropout, IsCausal>(
                params, B, H, lq, lk, has_alibi, varlen, stream);
            return;
          case 128:
            launch_tp_flash_bwd<ElementT, 128, IsDropout, IsCausal>(
                params, B, H, lq, lk, has_alibi, varlen, stream);
            return;
          case 192:
            launch_tp_flash_bwd<ElementT, 192, IsDropout, IsCausal>(
                params, B, H, lq, lk, has_alibi, varlen, stream);
            return;
          case 256:
            // The widest head width's backward tile is one dropout block short
            // of the 16x32 tile the dropout replay walks, so dropout routes to
            // the composed path instead.
            if constexpr (IsDropout) {
              TP_THROW(NotImplementedError,
                       "no fused attention backward with dropout for head width 256");
            } else {
              launch_tp_flash_bwd<ElementT, 256, false, IsCausal>(
                  params, B, H, lq, lk, has_alibi, varlen, stream);
            }
            return;
          default:
            TP_THROW(NotImplementedError,
                     "no fused attention backward for head width ", params.d);
        }
      });
    });
  };

  if (params.is_bf16) {
    dispatch(cutlass::bfloat16_t{});
  } else {
    dispatch(cutlass::half_t{});
  }
}

}  // namespace tensorplay_native_flash
