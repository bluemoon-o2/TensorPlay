// One leaf of the fused attention schedule, in a file of its own.
//
// Splitting the schedule this way is what makes the set affordable to build:
// the kernels are large, so a file that held every instantiation would need the
// compiler to hold all of them at once.  Each file below holds exactly one.
#include <atomic>
#include <cstdint>

#include "FlashFwdLauncher.h"

namespace tensorplay_native_flash {

namespace {

// Single-unit specialization for even-aligned causal float32 head-128 forward:
// - Uses the zero-spill 128x32, 8-warp tile (96 KB smem, double-buffered K/V,
//   234 regs/thread, 0 B stack spill; keeping Q in regs with kBlockN=64
//   spilled 576 B/thread).
// - Launches all (batch, head) blocks for the longest query tiles first
//   (blockIdx.y reversed), leaving the shortest causal tiles for the tail wave.
using Fp32CausalLptTraits =
    Flash_fwd_kernel_traits<128, 128, 32, 8, /*Is_Q_in_regs=*/false,
                            /*Share_Q_K_smem=*/false, float>;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TP_F32_CAUSAL_PARAM __grid_constant__
#else
#define TP_F32_CAUSAL_PARAM
#endif

__global__ void flash_fwd_fp32_causal_even_lpt_kernel(
    TP_F32_CAUSAL_PARAM const Flash_fwd_params params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int bh = static_cast<int>(blockIdx.x);
  const int bidb = bh / params.h;
  const int bidh = bh - bidb * params.h;
  const int m_block =
      static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  compute_attn_1rowblock<Fp32CausalLptTraits,
                         /*Is_dropout=*/false,
                         /*Is_causal=*/true,
                         /*Is_local=*/false,
                         /*Has_alibi=*/false,
                         /*Is_even_MN=*/true,
                         /*Is_even_K=*/true,
                         /*Is_softcap=*/false,
                         /*Return_softmax=*/false>(params, bidb, bidh, m_block);
#else
  printf("FATAL: this schedule requires a target of sm80 or newer!\n");
#endif
}

#undef TP_F32_CAUSAL_PARAM

inline bool try_run_fp32_causal_even_lpt(Flash_fwd_params& params,
                                         cudaStream_t stream) {
  if (!params.is_causal || params.p_dropout < 1.f || params.softcap > 0.0f ||
      params.alibi_slopes_ptr != nullptr || params.p_ptr != nullptr ||
      params.cu_seqlens_q != nullptr || params.cu_seqlens_k != nullptr ||
      params.seqused_k != nullptr || params.block_table != nullptr ||
      params.d != 128 || params.seqlen_q < Fp32CausalLptTraits::kBlockM ||
      params.seqlen_k <= 0 ||
      (params.seqlen_q % Fp32CausalLptTraits::kBlockM) != 0 ||
      (params.seqlen_k % Fp32CausalLptTraits::kBlockN) != 0 ||
      params.b <= 0 || params.h <= 0) {
    return false;
  }
  const int64_t bh64 = static_cast<int64_t>(params.b) * params.h;
  const int num_m_block = params.seqlen_q / Fp32CausalLptTraits::kBlockM;
  if (bh64 > 2147483647LL || num_m_block <= 0 || num_m_block > 65535) {
    return false;
  }
  constexpr size_t smem_size = Fp32CausalLptTraits::kSmemSize;
  static std::atomic<uint64_t> configured_mask{0};
  int dev = 0;
  TP_FLASH_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 64) {
    const uint64_t bit = uint64_t{1} << dev;
    if ((configured_mask.load(std::memory_order_acquire) & bit) == 0) {
      TP_FLASH_CHECK(cudaFuncSetAttribute(
          flash_fwd_fp32_causal_even_lpt_kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
      configured_mask.fetch_or(bit, std::memory_order_release);
    }
  } else {
    TP_FLASH_CHECK(cudaFuncSetAttribute(
        flash_fwd_fp32_causal_even_lpt_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  }
  dim3 grid(static_cast<unsigned>(bh64), static_cast<unsigned>(num_m_block), 1);
  flash_fwd_fp32_causal_even_lpt_kernel<<<grid, Fp32CausalLptTraits::kNThreads,
                                          smem_size, stream>>>(params);
  TP_FLASH_LAUNCH_CHECK();
  return true;
}

}  // namespace

template<>
void run_mha_fwd_<float, 128, true>(
    Flash_fwd_params& params, cudaStream_t stream) {
  if (try_run_fp32_causal_even_lpt(params, stream)) {
    return;
  }
  run_mha_fwd_hdim128_fp32<float, true>(params, stream);
}


}  // namespace tensorplay_native_flash