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

// Single-unit specializations for even-aligned causal float32 head-128 forward:
// - seqlen_q <= 512: uses a 64x32, 4-warp tile with Q in smem (32 KB) and a
//   single shared K/V buffer (16 KB) = 48 KB total so sm_86 runs 2 CTAs/SM
//   (256 threads/SM, barrier latency hidden across the two CTAs) while halving
//   diagonal causal waste (12.5% -> 6.25% at S=512).  V transfers overlap
//   mask/softmax/rescale on Q@K^T.
// - seqlen_q > 512: uses the zero-spill 128x32, 8-warp tile (96 KB smem,
//   double-buffered K/V, 240 regs/thread, 0 B stack spill).
// - Both launch all (batch, head) blocks for the longest query tiles first
//   (blockIdx.y reversed), leaving the shortest causal tiles for the tail wave.
struct Fp32Causal64x32SingleKvTraits
    : public Flash_fwd_kernel_traits<128, 64, 32, 4, /*Is_Q_in_regs=*/false,
                                     /*Share_Q_K_smem=*/false, float> {
  static constexpr int kSmemKVSize = size(SmemLayoutKV{}) * sizeof(Element);
  static constexpr int kSmemSize = kSmemQSize + kSmemKVSize;  // 48 KB
};

using Fp32CausalLptTraits =
    Flash_fwd_kernel_traits<128, 128, 32, 8, /*Is_Q_in_regs=*/false,
                            /*Share_Q_K_smem=*/false, float>;

__device__ __forceinline__ void compute_attn_fp32_causal_64x32_single_kv(
    const Flash_fwd_params& params, const int bidb, const int bidh,
    const int m_block) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Traits = Fp32Causal64x32SingleKvTraits;
  using Element = typename Traits::Element;
  using ElementAccum = typename Traits::ElementAccum;
  using index_t = typename Traits::index_t;

  extern __shared__ char smem_[];
  const int tidx = threadIdx.x;
  constexpr int kBlockM = Traits::kBlockM;
  constexpr int kBlockN = Traits::kBlockN;
  constexpr int kHeadDim = Traits::kHeadDim;
  constexpr int kNWarps = Traits::kNWarps;

  const BlockInfo</*Varlen=*/false> binfo(params, bidb);
  if (m_block * kBlockM >= binfo.actual_seqlen_q) return;

  const int causal_diagonal = params.causal_diagonal_top_left
      ? 0
      : params.causal_diagonal_offset;
  int n_block_max = std::min(
      cute::ceil_div(binfo.actual_seqlen_k, kBlockN),
      cute::ceil_div((m_block + 1) * kBlockM + causal_diagonal, kBlockN));
  if (n_block_max <= 0) {
    Tensor mO = make_tensor(
        make_gmem_ptr(reinterpret_cast<Element*>(params.o_ptr) +
                      binfo.q_offset(params.o_batch_stride, params.o_row_stride,
                                     bidb)),
        make_shape(binfo.actual_seqlen_q, params.h, params.d),
        make_stride(params.o_row_stride, params.o_head_stride, _1{}));
    Tensor gO = local_tile(mO(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{},
                           make_coord(m_block, 0));
    Tensor gLSE = get_lse_tile<ElementAccum, Flash_fwd_params, kBlockM, true>(
        params, bidb, bidh, m_block, binfo);
    typename Traits::GmemTiledCopyO gmem_tiled_copy_O;
    auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
    Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
    Tensor tOrO = make_tensor<Element>(shape(tOgO));
    clear(tOrO);
    Tensor cO = make_identity_tensor(make_shape(Int<kBlockM>{}, Int<kHeadDim>{}));
    Tensor tOcO = gmem_thr_copy_O.partition_D(cO);
    Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
    tensorplay_native_flash::copy<true, true, false, false>(
        gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO,
        binfo.actual_seqlen_q - m_block * kBlockM);
    for (int i = tidx; i < kBlockM; i += Traits::kNThreads) {
      gLSE(i) = INFINITY;
    }
    return;
  }

  Tensor mQ = make_tensor(
      make_gmem_ptr(reinterpret_cast<Element*>(params.q_ptr) +
                    binfo.q_offset(params.q_batch_stride, params.q_row_stride,
                                   bidb)),
      make_shape(binfo.actual_seqlen_q, params.h, params.d),
      make_stride(params.q_row_stride, params.q_head_stride, _1{}));
  Tensor gQ = local_tile(mQ(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{},
                         make_coord(m_block, 0));
  Tensor mK = make_tensor(
      make_gmem_ptr(reinterpret_cast<Element*>(params.k_ptr) +
                    binfo.k_offset(params.k_batch_stride, params.k_row_stride,
                                   bidb)),
      make_shape(binfo.actual_seqlen_k, params.h_k, params.d),
      make_stride(params.k_row_stride, params.k_head_stride, _1{}));
  Tensor gK = local_tile(mK(_, bidh / params.h_h_k_ratio, _),
                         Shape<Int<kBlockN>, Int<kHeadDim>>{},
                         make_coord(_, 0));
  Tensor mV = make_tensor(
      make_gmem_ptr(reinterpret_cast<Element*>(params.v_ptr) +
                    binfo.k_offset(params.v_batch_stride, params.v_row_stride,
                                   bidb)),
      make_shape(binfo.actual_seqlen_k, params.h_k, params.d),
      make_stride(params.v_row_stride, params.v_head_stride, _1{}));
  Tensor gV = local_tile(mV(_, bidh / params.h_h_k_ratio, _),
                         Shape<Int<kBlockN>, Int<kHeadDim>>{},
                         make_coord(_, 0));

  Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(smem_)),
                          typename Traits::SmemLayoutQ{});
  // K and V share a single 16 KB buffer so total smem stays at 48 KB (2 CTAs/SM).
  Tensor sKV = make_tensor(sQ.data() + size(sQ),
                           typename Traits::SmemLayoutKV{});
  Tensor sVt = make_tensor(sKV.data(),
                           typename Traits::SmemLayoutVtransposed{});
  Tensor sVtNoSwizzle = make_tensor(
      sKV.data().get(), typename Traits::SmemLayoutVtransposedNoSwizzle{});

  typename Traits::GmemTiledCopyQKV gmem_tiled_copy_QKV;
  auto gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_thread_slice(tidx);
  Tensor tQgQ = gmem_thr_copy_QKV.partition_S(gQ);
  Tensor tQsQ = gmem_thr_copy_QKV.partition_D(sQ);
  Tensor tKgK = gmem_thr_copy_QKV.partition_S(gK);
  Tensor tKsKV = gmem_thr_copy_QKV.partition_D(sKV);
  Tensor tVgV = gmem_thr_copy_QKV.partition_S(gV);

  typename Traits::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tidx);
  Tensor tSrQ = thr_mma.partition_fragment_A(sQ);
  Tensor tSrK = thr_mma.partition_fragment_B(sKV);
  Tensor tOrVt = thr_mma.partition_fragment_B(sVtNoSwizzle);
  Tensor acc_o = partition_fragment_C(
      tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});

  auto smem_tiled_copy_Q =
      make_tiled_copy_A(typename Traits::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
  Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);

  auto smem_tiled_copy_K =
      make_tiled_copy_B(typename Traits::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
  Tensor tSsK = smem_thr_copy_K.partition_S(sKV);

  auto smem_tiled_copy_V =
      make_tiled_copy_B(typename Traits::SmemCopyAtomTransposed{}, tiled_mma);
  auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
  Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

  Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));
  Tensor cKV = make_identity_tensor(make_shape(size<0>(sKV), size<1>(sKV)));
  Tensor tQcQ = gmem_thr_copy_QKV.partition_S(cQ);
  Tensor tKVcKV = gmem_thr_copy_QKV.partition_S(cKV);
  Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
  Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsKV)));

  int n_block = n_block_max - 1;
  tensorplay_native_flash::copy<true, true>(
      gmem_tiled_copy_QKV, tQgQ, tQsQ, tQcQ, tQpQ,
      binfo.actual_seqlen_q - m_block * kBlockM);
  tensorplay_native_flash::copy<true, true>(
      gmem_tiled_copy_QKV, tKgK(_, _, _, n_block), tKsKV, tKVcKV, tKVpKV,
      binfo.actual_seqlen_k - n_block * kBlockN);
  cute::cp_async_fence();

  clear(acc_o);
  Softmax<2 * size<1>(acc_o)> softmax;
  Mask</*Is_causal=*/true, /*Is_local=*/false, /*Has_alibi=*/false> mask(
      binfo.actual_seqlen_k, binfo.actual_seqlen_q, params.window_size_left,
      params.window_size_right, causal_diagonal, 0.0f);

  constexpr int n_masking_steps = cute::ceil_div(kBlockM, kBlockN);
  #pragma unroll
  for (int masking_step = 0; masking_step < n_masking_steps;
       ++masking_step, --n_block) {
    Tensor acc_s = partition_fragment_C(
        tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
    clear(acc_s);
    cp_async_wait<0>();
    __syncthreads();

    tensorplay_native_flash::gemm</*A_in_regs=*/false>(
        acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q,
        smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K);
    __syncthreads();

    tensorplay_native_flash::copy<true, true>(
        gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tKsKV, tKVcKV, tKVpKV,
        binfo.actual_seqlen_k - n_block * kBlockN);
    cute::cp_async_fence();

    mask.template apply_mask</*Causal_mask=*/true, /*Is_even_MN=*/true>(
        acc_s, n_block * kBlockN,
        m_block * kBlockM + (tidx / 32) * 16 + (tidx % 32) / 4, kNWarps * 16);
    masking_step == 0
        ? softmax.template softmax_rescale_o</*Is_first=*/true,
                                             /*Check_inf=*/true>(
              acc_s, acc_o, params.scale_softmax_log2)
        : softmax.template softmax_rescale_o</*Is_first=*/false,
                                             /*Check_inf=*/true>(
              acc_s, acc_o, params.scale_softmax_log2);
    Tensor rP = convert_type<Element>(acc_s);
    Tensor tOrP = make_tensor(
        rP.data(),
        convert_layout_acc_Aregs<typename Traits::TiledMma>(rP.layout()));

    cp_async_wait<0>();
    __syncthreads();
    gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V,
            smem_thr_copy_V);
    if (n_block > 0) {
      __syncthreads();
      tensorplay_native_flash::copy<true, true>(
          gmem_tiled_copy_QKV, tKgK(_, _, _, n_block - 1), tKsKV, tKVcKV,
          tKVpKV);
      cute::cp_async_fence();
    } else if (n_masking_steps > 1) {
      --n_block;
      break;
    }
  }

  for (; n_block >= 0; --n_block) {
    Tensor acc_s = partition_fragment_C(
        tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
    clear(acc_s);
    cp_async_wait<0>();
    __syncthreads();

    tensorplay_native_flash::gemm</*A_in_regs=*/false>(
        acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q,
        smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K);
    __syncthreads();

    tensorplay_native_flash::copy<true, true>(
        gmem_tiled_copy_QKV, tVgV(_, _, _, n_block), tKsKV, tKVcKV, tKVpKV);
    cute::cp_async_fence();

    mask.template apply_mask</*Causal_mask=*/false>(
        acc_s, n_block * kBlockN,
        m_block * kBlockM + (tidx / 32) * 16 + (tidx % 32) / 4, kNWarps * 16);
    softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/false>(
        acc_s, acc_o, params.scale_softmax_log2);
    Tensor rP = convert_type<Element>(acc_s);
    Tensor tOrP = make_tensor(
        rP.data(),
        convert_layout_acc_Aregs<typename Traits::TiledMma>(rP.layout()));

    cp_async_wait<0>();
    __syncthreads();
    gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V,
            smem_thr_copy_V);
    if (n_block > 0) {
      __syncthreads();
      tensorplay_native_flash::copy<true, true>(
          gmem_tiled_copy_QKV, tKgK(_, _, _, n_block - 1), tKsKV, tKVcKV,
          tKVpKV);
      cute::cp_async_fence();
    }
  }

  Tensor lse = softmax.template normalize_softmax_lse</*Is_dropout=*/false>(
      acc_o, params.scale_softmax, params.rp_dropout);
  Tensor rO = convert_type<Element>(acc_o);
  Tensor sO = make_tensor(sQ.data(), typename Traits::SmemLayoutO{});
  auto smem_tiled_copy_O =
      make_tiled_copy_C(typename Traits::SmemCopyAtomO{}, tiled_mma);
  auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(tidx);
  Tensor taccOrO = smem_thr_copy_O.retile_S(rO);
  Tensor taccOsO = smem_thr_copy_O.partition_D(sO);
  cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);

  Tensor mO = make_tensor(
      make_gmem_ptr(reinterpret_cast<Element*>(params.o_ptr) +
                    binfo.q_offset(params.o_batch_stride, params.o_row_stride,
                                   bidb)),
      make_shape(binfo.actual_seqlen_q, params.h, params.d),
      make_stride(params.o_row_stride, params.o_head_stride, _1{}));
  Tensor gO = local_tile(mO(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{},
                         make_coord(m_block, 0));
  Tensor gLSE = get_lse_tile<ElementAccum, Flash_fwd_params, kBlockM, true>(
      params, bidb, bidh, m_block, binfo);

  typename Traits::GmemTiledCopyO gmem_tiled_copy_O;
  auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(tidx);
  Tensor tOsO = gmem_thr_copy_O.partition_S(sO);
  Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
  __syncthreads();

  Tensor tOrO = make_tensor<Element>(shape(tOgO));
  cute::copy(gmem_tiled_copy_O, tOsO, tOrO);

  Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
  Tensor taccOcO = thr_mma.partition_C(caccO);
  Tensor taccOcO_row =
      logical_divide(taccOcO, Shape<_2>{})(make_coord(0, _), _, 0);
  if (get<1>(taccOcO_row(0)) == 0) {
    #pragma unroll
    for (int mi = 0; mi < size(lse); ++mi) {
      const int row = get<0>(taccOcO_row(mi));
      if (row < binfo.actual_seqlen_q - m_block * kBlockM) {
        gLSE(row) = lse(mi);
      }
    }
  }
  Tensor cO = make_identity_tensor(make_shape(size<0>(sO), size<1>(sO)));
  Tensor tOcO = gmem_thr_copy_O.partition_D(cO);
  Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgO)));
  tensorplay_native_flash::copy<true, true, false, false>(
      gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO,
      binfo.actual_seqlen_q - m_block * kBlockM);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TP_F32_CAUSAL_PARAM __grid_constant__
#else
#define TP_F32_CAUSAL_PARAM
#endif

__global__ __launch_bounds__(128, 2) void
flash_fwd_fp32_causal_64x32_lpt_kernel(
    TP_F32_CAUSAL_PARAM const Flash_fwd_params params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int bh = static_cast<int>(blockIdx.x);
  const int bidb = bh / params.h;
  const int bidh = bh - bidb * params.h;
  const int m_block =
      static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  compute_attn_fp32_causal_64x32_single_kv(params, bidb, bidh, m_block);
#else
  printf("FATAL: this schedule requires a target of sm80 or newer!\n");
#endif
}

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

inline void configure_kernel_smem_once(const void* kernel, size_t smem_size,
                                       bool max_shared_carveout,
                                       std::atomic<uint64_t>& mask) {
  int dev = 0;
  TP_FLASH_CHECK(cudaGetDevice(&dev));
  auto apply = [&]() {
    if (smem_size >= 48 * 1024) {
      TP_FLASH_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    if (max_shared_carveout) {
      TP_FLASH_CHECK(cudaFuncSetAttribute(
          kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
          cudaSharedmemCarveoutMaxShared));
    }
  };
  if (dev >= 0 && dev < 64) {
    const uint64_t bit = uint64_t{1} << dev;
    if ((mask.load(std::memory_order_acquire) & bit) == 0) {
      apply();
      mask.fetch_or(bit, std::memory_order_release);
    }
  } else {
    apply();
  }
}

inline bool try_run_fp32_causal_even_lpt(Flash_fwd_params& params,
                                         cudaStream_t stream) {
  if (!params.is_causal || params.p_dropout < 1.f || params.softcap > 0.0f ||
      params.alibi_slopes_ptr != nullptr || params.p_ptr != nullptr ||
      params.cu_seqlens_q != nullptr || params.cu_seqlens_k != nullptr ||
      params.seqused_k != nullptr || params.block_table != nullptr ||
      params.d != 128 || params.seqlen_q < Fp32Causal64x32SingleKvTraits::kBlockM ||
      params.seqlen_k <= 0 ||
      (params.seqlen_k % Fp32Causal64x32SingleKvTraits::kBlockN) != 0 ||
      params.b <= 0 || params.h <= 0) {
    return false;
  }
  const int64_t bh64 = static_cast<int64_t>(params.b) * params.h;
  if (bh64 > 2147483647LL) {
    return false;
  }
  if (params.seqlen_q <= 512 &&
      (params.seqlen_q % Fp32Causal64x32SingleKvTraits::kBlockM) == 0) {
    const int num_m_block =
        params.seqlen_q / Fp32Causal64x32SingleKvTraits::kBlockM;
    if (num_m_block > 0 && num_m_block <= 65535) {
      constexpr size_t smem_size = Fp32Causal64x32SingleKvTraits::kSmemSize;
      static std::atomic<uint64_t> configured_mask_64{0};
      configure_kernel_smem_once(
          reinterpret_cast<const void*>(flash_fwd_fp32_causal_64x32_lpt_kernel),
          smem_size, /*max_shared_carveout=*/true, configured_mask_64);
      dim3 grid(static_cast<unsigned>(bh64), static_cast<unsigned>(num_m_block),
                1);
      flash_fwd_fp32_causal_64x32_lpt_kernel<<<
          grid, Fp32Causal64x32SingleKvTraits::kNThreads, smem_size, stream>>>(
          params);
      TP_FLASH_LAUNCH_CHECK();
      return true;
    }
  }
  if (params.seqlen_q < Fp32CausalLptTraits::kBlockM ||
      (params.seqlen_q % Fp32CausalLptTraits::kBlockM) != 0) {
    return false;
  }
  const int num_m_block = params.seqlen_q / Fp32CausalLptTraits::kBlockM;
  if (num_m_block <= 0 || num_m_block > 65535) {
    return false;
  }
  constexpr size_t smem_size = Fp32CausalLptTraits::kSmemSize;
  static std::atomic<uint64_t> configured_mask_128{0};
  configure_kernel_smem_once(
      reinterpret_cast<const void*>(flash_fwd_fp32_causal_even_lpt_kernel),
      smem_size, /*max_shared_carveout=*/false, configured_mask_128);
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