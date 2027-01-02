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

// Single-unit LPT causal specialization for even-aligned BF16 head-128 on
// sm_8x (sm_86/sm_89): uses the zero-spill 64x64, 4-warp tile (48 KB smem ->
// 2 CTAs/SM) and launches all (batch, head) blocks for the longest query tiles
// first (blockIdx.y reversed), leaving shortest causal tiles in the tail wave.
using Bf16Causal128LptTraits =
    Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::bfloat16_t>;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TP_BF16_CAUSAL_PARAM __grid_constant__
#else
#define TP_BF16_CAUSAL_PARAM
#endif

__global__ void flash_fwd_bf16_causal_128_lpt_kernel(
    TP_BF16_CAUSAL_PARAM const Flash_fwd_params params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int bh = static_cast<int>(blockIdx.x);
  const int bidb = bh / params.h;
  const int bidh = bh - bidb * params.h;
  const int m_block =
      static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  compute_attn_1rowblock<Bf16Causal128LptTraits,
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

#undef TP_BF16_CAUSAL_PARAM

inline bool try_run_bf16_causal_128_lpt(Flash_fwd_params& params,
                                        cudaStream_t stream) {
  if (!params.is_causal || params.p_dropout < 1.f || params.softcap > 0.0f ||
      params.alibi_slopes_ptr != nullptr || params.p_ptr != nullptr ||
      params.cu_seqlens_q != nullptr || params.cu_seqlens_k != nullptr ||
      params.seqused_k != nullptr || params.block_table != nullptr ||
      params.d != 128 || params.seqlen_q < Bf16Causal128LptTraits::kBlockM ||
      params.seqlen_k <= 0 ||
      (params.seqlen_q % Bf16Causal128LptTraits::kBlockM) != 0 ||
      (params.seqlen_k % Bf16Causal128LptTraits::kBlockN) != 0 ||
      params.b <= 0 || params.h <= 0) {
    return false;
  }
  const int64_t bh64 = static_cast<int64_t>(params.b) * params.h;
  const int num_m_block = params.seqlen_q / Bf16Causal128LptTraits::kBlockM;
  if (bh64 > 2147483647LL || num_m_block <= 0 || num_m_block > 65535) {
    return false;
  }
  int dev = 0;
  TP_FLASH_CHECK(cudaGetDevice(&dev));
  auto [cc_major, cc_minor] = get_compute_capability(dev);
  if (!(cc_major == 8 && cc_minor > 0)) {
    return false;
  }
  constexpr size_t smem_size = Bf16Causal128LptTraits::kSmemSize;
  static std::atomic<uint64_t> configured_mask{0};
  auto configure = [&]() {
    if (smem_size >= 48 * 1024) {
      TP_FLASH_CHECK(cudaFuncSetAttribute(
          flash_fwd_bf16_causal_128_lpt_kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    TP_FLASH_CHECK(cudaFuncSetAttribute(
        flash_fwd_bf16_causal_128_lpt_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
  };
  if (dev >= 0 && dev < 64) {
    const uint64_t bit = uint64_t{1} << dev;
    if ((configured_mask.load(std::memory_order_acquire) & bit) == 0) {
      configure();
      configured_mask.fetch_or(bit, std::memory_order_release);
    }
  } else {
    configure();
  }
  dim3 grid(static_cast<unsigned>(bh64), static_cast<unsigned>(num_m_block), 1);
  flash_fwd_bf16_causal_128_lpt_kernel<<<
      grid, Bf16Causal128LptTraits::kNThreads, smem_size, stream>>>(params);
  TP_FLASH_LAUNCH_CHECK();
  return true;
}

}  // namespace

template<>
void run_mha_fwd_<cutlass::bfloat16_t, 128, true>(
    Flash_fwd_params& params, cudaStream_t stream) {
  if (try_run_bf16_causal_128_lpt(params, stream)) {
    return;
  }
  run_mha_fwd_hdim128<cutlass::bfloat16_t, true>(params, stream);
}


}  // namespace tensorplay_native_flash
