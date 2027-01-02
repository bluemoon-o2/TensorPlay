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
    const int d_bucket =
        params.d <= 32 ? 32
        : (params.d <= 64 ? 64
           : (params.d <= 96 ? 96
              : (params.d <= 128 ? 128
                 : (params.d <= 192 ? 192
                    : (params.d <= 256 ? 256 : -1)))));
    // When d is a multiple of 8 strictly inside a bucket (e.g. d=80 in 96),
    // the HasAlibi=true instantiation already carries Is_even_K=false while
    // params.alibi_slopes_ptr stays null (alibi_slope == 0.0f).
    const bool need_even_k_pred = has_alibi || (params.d != d_bucket);
    BOOL_SWITCH(params.is_causal, IsCausal, [&] {
      BOOL_SWITCH(is_dropout, IsDropout, [&] {
        switch (d_bucket) {
          case 32:
            launch_tp_flash_bwd<ElementT, 32, IsDropout, IsCausal>(
                params, B, H, lq, lk, need_even_k_pred, varlen, stream);
            return;
          case 64:
            launch_tp_flash_bwd<ElementT, 64, IsDropout, IsCausal>(
                params, B, H, lq, lk, need_even_k_pred, varlen, stream);
            return;
          case 96:
            launch_tp_flash_bwd<ElementT, 96, IsDropout, IsCausal>(
                params, B, H, lq, lk, need_even_k_pred, varlen, stream);
            return;
          case 128:
            launch_tp_flash_bwd<ElementT, 128, IsDropout, IsCausal>(
                params, B, H, lq, lk, need_even_k_pred, varlen, stream);
            return;
          case 192:
            launch_tp_flash_bwd<ElementT, 192, IsDropout, IsCausal>(
                params, B, H, lq, lk, need_even_k_pred, varlen, stream);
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
                  params, B, H, lq, lk, need_even_k_pred, varlen, stream);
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
