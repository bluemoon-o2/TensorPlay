#pragma once

// Native Hygon DCU wave64 FlashAttention-2 forward kernel.
//
// Targets gfx926/gfx928/gfx936/gfx938 matrix cores through <du_mma.h>
// (16x16x16 FP16/BF16 -> FP32 accumulate). Each 256-thread block runs 4
// 64-lane wavefronts covering a 64-row query tile against 64-column key/value
// tiles:
//   - Q fragments stay resident in registers for the entire key/value walk.
//   - Score tiles S = Q @ K^T accumulate directly in registers; each lane
//     holds 4 scores from the same query row (row = lane & 15,
//     col = (lane >> 4) + 4*i), so online softmax row reductions take only
//     two wave64 XOR shuffles with zero shared-memory round trips.
//   - Probability tiles transpose from accumulator layout into matrix_a
//     layout in registers via two packed 32-bit XOR shuffles before P @ V.
//   - LDS stays within ~17 KB per block (separate K/V buffers for D=64,
//     shared KV buffer with overlapped register prefetch of V for D=128),
//     allowing up to 3 blocks (12 waves) per CU on 64 KB LDS devices.

#if defined(USE_DCU)

#include "BFloat16.h"
#include "CUDARuntime.h"
#include "Exception.h"
#include "Tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <du_mma.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

namespace tensorplay {
namespace cuda {
namespace dcu_sdpa {

inline bool tp_is_dcu_mma_device() {
  static thread_local int cached_device = -1;
  static thread_local bool is_dcu_mma = false;
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) return false;
  if (cached_device != device) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) == hipSuccess) {
      const char* arch = prop.gcnArchName;
      is_dcu_mma = (std::strncmp(arch, "gfx926", 6) == 0) ||
                   (std::strncmp(arch, "gfx928", 6) == 0) ||
                   (std::strncmp(arch, "gfx936", 6) == 0) ||
                   (std::strncmp(arch, "gfx938", 6) == 0);
    }
    cached_device = device;
  }
  return is_dcu_mma;
}

template <typename ElemT>
__device__ __forceinline__ uint16_t float_to_elem_bits(float v);

template <>
__device__ __forceinline__ uint16_t float_to_elem_bits<__half>(float v) {
  return __half_as_ushort(__float2half(v));
}

template <>
__device__ __forceinline__ uint16_t float_to_elem_bits<__nv_bfloat16>(float v) {
  return tensorplay::detail::float_to_bfloat16_bits(v);
}

template <typename ElemT>
__device__ __forceinline__ ElemT bits_to_elem(uint16_t bits) {
  return __builtin_bit_cast(ElemT, bits);
}

template <typename ElemT>
__device__ __forceinline__ uint2 load_elem4(const ElemT* ptr, bool aligned8) {
  if (aligned8) {
    return *reinterpret_cast<const uint2*>(ptr);
  }
  uint16_t h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __builtin_bit_cast(uint16_t, ptr[i]);
  }
  return make_uint2(
      static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16),
      static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16));
}

template <typename ElemT, int kHeadDim>
__global__ __launch_bounds__(256, kHeadDim <= 128 ? 3 : 1) void sdpa_dcu_flash2_fwd_kernel(
    const ElemT* __restrict__ q_base,
    const ElemT* __restrict__ k_base,
    const ElemT* __restrict__ v_base,
    ElemT* __restrict__ out_base,
    float* __restrict__ lse_base,
    int64_t Hq,
    int64_t Hkv,
    int64_t Tq,
    int64_t Tk,
    int64_t q_bs,
    int64_t q_hs,
    int64_t q_rs,
    int64_t k_bs,
    int64_t k_hs,
    int64_t k_rs,
    int64_t v_bs,
    int64_t v_hs,
    int64_t v_rs,
    float scale,
    bool is_causal) {
#if defined(__gfx926__) || defined(__gfx928__) || defined(__gfx936__) || \
    defined(__gfx938__)
  static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256,
                "DCU FlashAttention-2 supports head dims 64, 128, and 256");
  constexpr int kWarpSize = 64;
  constexpr int kWarps = 4;
  constexpr int kThreads = kWarps * kWarpSize;
  constexpr int kBr = 64;
  constexpr int kBc = (kHeadDim <= 128) ? 64 : 32;
  constexpr int kDBlocks = kHeadDim / 16;
  constexpr int kNBlocks = kBc / 16;
  constexpr int kStride = kHeadDim + 4;  // +8 bytes/row -> 0-way LDS bank conflicts
  constexpr bool kSeparateKV = (kHeadDim <= 64);
  constexpr int kNumBufs = kSeparateKV ? 2 : 1;
  constexpr int kPacksPerRow = kHeadDim / 4;
  constexpr int kPacksPerThread = (kBc * kPacksPerRow) / kThreads;
  constexpr float kLog2E = 1.4426950408889634074f;
  constexpr float kLn2 = 0.6931471805599453094f;

  alignas(16) __shared__ ElemT s_buf[kNumBufs][kBc][kStride];
  ElemT(*sK)[kStride] = s_buf[0];
  ElemT(*sV)[kStride] = s_buf[kNumBufs - 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / kWarpSize;
  const int lane = tid & (kWarpSize - 1);
  const int r = lane & 15;
  const int g = lane >> 4;
  const bool g_odd = (g & 1) != 0;
  const bool g_hi = (g & 2) != 0;

  const int64_t bh = static_cast<int64_t>(blockIdx.x);
  // Schedule the heaviest causal query tiles first to avoid CU tail stragglers.
  const int64_t q_tile = is_causal
      ? (static_cast<int64_t>(gridDim.y) - 1 - static_cast<int64_t>(blockIdx.y))
      : static_cast<int64_t>(blockIdx.y);
  const int64_t q0 = q_tile * kBr;
  const int64_t q_wave_base = q0 + static_cast<int64_t>(warp) * 16;
  const int64_t qg = q_wave_base + r;

  const int64_t b = bh / Hq;
  const int64_t hq = bh - b * Hq;
  const int64_t hkv = hq / (Hq / Hkv);

  const ElemT* q_head = q_base + b * q_bs + hq * q_hs;
  const ElemT* k_head = k_base + b * k_bs + hkv * k_hs;
  const ElemT* v_head = v_base + b * v_bs + hkv * v_hs;
  ElemT* out_head = out_base + bh * Tq * kHeadDim;

  const bool q_aligned8 =
      ((q_rs & 3) == 0) && ((reinterpret_cast<uintptr_t>(q_head) & 7u) == 0);
  const bool k_aligned8 =
      ((k_rs & 3) == 0) && ((reinterpret_cast<uintptr_t>(k_head) & 7u) == 0);
  const bool v_aligned8 =
      ((v_rs & 3) == 0) && ((reinterpret_cast<uintptr_t>(v_head) & 7u) == 0);

  // Load this wave's 16xD query strip once directly into matrix_a fragments.
  du::dumma::DUFragment<du::dumma::matrix_a, 16, 16, 16, ElemT,
                        du::dumma::row_major>
      q_frag[kDBlocks];
  const ElemT zero_elem = bits_to_elem<ElemT>(0u);
#pragma unroll
  for (int db = 0; db < kDBlocks; ++db) {
    if (qg < Tq) {
      const int d_base = db * 16 + g * 4;
      const uint2 qv = load_elem4(q_head + qg * q_rs + d_base, q_aligned8);
      q_frag[db].x[0] = bits_to_elem<ElemT>(static_cast<uint16_t>(qv.x & 0xffffu));
      q_frag[db].x[1] = bits_to_elem<ElemT>(static_cast<uint16_t>(qv.x >> 16));
      q_frag[db].x[2] = bits_to_elem<ElemT>(static_cast<uint16_t>(qv.y & 0xffffu));
      q_frag[db].x[3] = bits_to_elem<ElemT>(static_cast<uint16_t>(qv.y >> 16));
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        q_frag[db].x[i] = zero_elem;
      }
    }
  }

  du::dumma::DUFragment<du::dumma::accumulator, 16, 16, 16, float> o_acc[kDBlocks];
#pragma unroll
  for (int db = 0; db < kDBlocks; ++db) {
    du::dumma::du_fill_fragment(o_acc[db], 0.0f);
  }

  float row_max = -INFINITY;  // scaled in log2 space
  float row_sum = 0.0f;
  const float scale_log2e = scale * kLog2E;
  const int64_t last_k = is_causal ? min(Tk, q0 + kBr) : Tk;

#pragma unroll 1
  for (int64_t k0 = 0; k0 < last_k; k0 += kBc) {
    // Stage K tile (and V tile when separate buffers fit in LDS).
#pragma unroll 1
    for (int p = 0; p < kPacksPerThread; ++p) {
      const int idx = tid + p * kThreads;
      const int kr = idx / kPacksPerRow;
      const int d4 = (idx - kr * kPacksPerRow) * 4;
      const int64_t kg = k0 + kr;
      const uint2 kv = (kg < Tk)
          ? load_elem4(k_head + kg * k_rs + d4, k_aligned8)
          : make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(&sK[kr][d4]) = kv;
      if constexpr (kSeparateKV) {
        const uint2 vv = (kg < Tk)
            ? load_elem4(v_head + kg * v_rs + d4, v_aligned8)
            : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sV[kr][d4]) = vv;
      }
    }
    __syncthreads();

    // Wave-uniform skip: if every row in this wave is past Tq (e.g. decode
    // Tq=1) or strictly before this causal K tile, skip all MMA/softmax math
    // while still participating in cooperative LDS loads and block barriers.
    const bool wave_active =
        (q_wave_base < Tq) && ((!is_causal) || (k0 < q_wave_base + 16));

    du::dumma::DUFragment<du::dumma::accumulator, 16, 16, 16, float> s_acc[kNBlocks];
    if (wave_active) {
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        du::dumma::du_fill_fragment(s_acc[nb], 0.0f);
      }
      // S = Q @ K^T: K rows in sK[n0..n0+15][d0..d0+15] viewed col-major as K^T.
#pragma unroll
      for (int db = 0; db < kDBlocks; ++db) {
        const int d0 = db * 16;
#pragma unroll
        for (int nb = 0; nb < kNBlocks; ++nb) {
          du::dumma::DUFragment<du::dumma::matrix_b, 16, 16, 16, ElemT,
                                du::dumma::col_major>
              k_frag;
          du::dumma::du_load_matrix_sync(k_frag, &sK[nb * 16][d0], kStride);
          du::dumma::du_mma_sync(s_acc[nb], q_frag[db], k_frag, s_acc[nb]);
        }
      }
    }

    // For D=128 (shared KV buffer), issue V global loads into registers now so
    // HBM/L2 fetch latency overlaps with the register-only online softmax.
    uint2 v_reg[kSeparateKV ? 1 : kPacksPerThread];
    if constexpr (!kSeparateKV) {
#pragma unroll 1
      for (int p = 0; p < kPacksPerThread; ++p) {
        const int idx = tid + p * kThreads;
        const int kr = idx / kPacksPerRow;
        const int d4 = (idx - kr * kPacksPerRow) * 4;
        const int64_t kg = k0 + kr;
        v_reg[p] = (kg < Tk)
            ? load_elem4(v_head + kg * v_rs + d4, v_aligned8)
            : make_uint2(0u, 0u);
      }
    }

    du::dumma::DUFragment<du::dumma::matrix_a, 16, 16, 16, ElemT,
                          du::dumma::row_major>
        p_frag[kNBlocks];
    if (wave_active) {
      // Scale, apply bounds/causal mask, and compute tile row max in registers.
      float m_tile = -INFINITY;
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int kk = nb * 16 + g + 4 * i;
          const int64_t kg = k0 + kk;
          const float sc = (kg < Tk && (!is_causal || kg <= qg))
              ? (s_acc[nb].x[i] * scale_log2e)
              : -INFINITY;
          s_acc[nb].x[i] = sc;
          m_tile = fmaxf(m_tile, sc);
        }
      }
      // Reduce across the 4 lanes {r, r+16, r+32, r+48} sharing query row r.
      m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, kWarpSize));
      m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 32, kWarpSize));

      const float new_max = fmaxf(row_max, m_tile);
      const bool has_valid = (new_max > -INFINITY);
      const float alpha = (row_max > -INFINITY && has_valid)
          ? exp2f(row_max - new_max)
          : 0.0f;

      // Rescale running output numerator in registers before accumulating P @ V.
#pragma unroll
      for (int db = 0; db < kDBlocks; ++db) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o_acc[db].x[i] *= alpha;
        }
      }

      // Compute unnormalized probabilities, accumulate row sum, and transpose
      // each 16x16 probability tile from accumulator layout into matrix_a
      // layout in registers via two packed XOR shuffles.
      float l_local = 0.0f;
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        uint16_t h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float sc = s_acc[nb].x[i];
          const float p = (has_valid && isfinite(sc)) ? exp2f(sc - new_max) : 0.0f;
          l_local += p;
          h[i] = float_to_elem_bits<ElemT>(p);
        }

        const uint32_t send1 = g_odd
            ? (static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[2]) << 16))
            : (static_cast<uint32_t>(h[1]) | (static_cast<uint32_t>(h[3]) << 16));
        const uint32_t recv1 = __shfl_xor(send1, 16, kWarpSize);
        const uint16_t r1_lo = static_cast<uint16_t>(recv1 & 0xffffu);
        const uint16_t r1_hi = static_cast<uint16_t>(recv1 >> 16);
        const uint16_t t0 = g_odd ? r1_lo : h[0];
        const uint16_t t1 = g_odd ? h[1] : r1_lo;
        const uint16_t t2 = g_odd ? r1_hi : h[2];
        const uint16_t t3 = g_odd ? h[3] : r1_hi;

        const uint32_t send2 = g_hi
            ? (static_cast<uint32_t>(t0) | (static_cast<uint32_t>(t1) << 16))
            : (static_cast<uint32_t>(t2) | (static_cast<uint32_t>(t3) << 16));
        const uint32_t recv2 = __shfl_xor(send2, 32, kWarpSize);
        const uint16_t r2_lo = static_cast<uint16_t>(recv2 & 0xffffu);
        const uint16_t r2_hi = static_cast<uint16_t>(recv2 >> 16);
        const uint16_t a0 = g_hi ? r2_lo : t0;
        const uint16_t a1 = g_hi ? r2_hi : t1;
        const uint16_t a2 = g_hi ? t2 : r2_lo;
        const uint16_t a3 = g_hi ? t3 : r2_hi;

        p_frag[nb].x[0] = bits_to_elem<ElemT>(a0);
        p_frag[nb].x[1] = bits_to_elem<ElemT>(a1);
        p_frag[nb].x[2] = bits_to_elem<ElemT>(a2);
        p_frag[nb].x[3] = bits_to_elem<ElemT>(a3);
      }

      l_local += __shfl_xor(l_local, 16, kWarpSize);
      l_local += __shfl_xor(l_local, 32, kWarpSize);
      row_sum = row_sum * alpha + l_local;
      row_max = new_max;
    }

    if constexpr (!kSeparateKV) {
      // Wait for all waves to finish reading K from sKV before storing V.
      __syncthreads();
#pragma unroll 1
      for (int p = 0; p < kPacksPerThread; ++p) {
        const int idx = tid + p * kThreads;
        const int kr = idx / kPacksPerRow;
        const int d4 = (idx - kr * kPacksPerRow) * 4;
        *reinterpret_cast<uint2*>(&sV[kr][d4]) = v_reg[p];
      }
      __syncthreads();
    }

    if (wave_active) {
      // O += P @ V
#pragma unroll
      for (int nb = 0; nb < kNBlocks; ++nb) {
        const int k1 = nb * 16;
#pragma unroll
        for (int db = 0; db < kDBlocks; ++db) {
          du::dumma::DUFragment<du::dumma::matrix_b, 16, 16, 16, ElemT,
                                du::dumma::row_major>
              v_frag;
          du::dumma::du_load_matrix_sync(v_frag, &sV[k1][db * 16], kStride);
          du::dumma::du_mma_sync(o_acc[db], p_frag[nb], v_frag, o_acc[db]);
        }
      }
    }
    __syncthreads();
  }

  // Normalize output and write optional natural-log LSE.
  if (qg < Tq) {
    const float inv_l = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
#pragma unroll
    for (int db = 0; db < kDBlocks; ++db) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int d = db * 16 + g + 4 * i;
        out_head[qg * kHeadDim + d] =
            bits_to_elem<ElemT>(float_to_elem_bits<ElemT>(o_acc[db].x[i] * inv_l));
      }
    }
    if (lse_base != nullptr && g == 0) {
      lse_base[bh * Tq + qg] =
          (row_sum > 0.0f) ? (row_max * kLn2 + logf(row_sum)) : -INFINITY;
    }
  }
#else
  (void)q_base;
  (void)k_base;
  (void)v_base;
  (void)out_base;
  (void)lse_base;
  (void)Hq;
  (void)Hkv;
  (void)Tq;
  (void)Tk;
  (void)q_bs;
  (void)q_hs;
  (void)q_rs;
  (void)k_bs;
  (void)k_hs;
  (void)k_rs;
  (void)v_bs;
  (void)v_hs;
  (void)v_rs;
  (void)scale;
  (void)is_causal;
#endif
}

inline bool dcu_flash2_can_serve(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    bool enable_gqa) {
  if (!tp_is_dcu_mma_device()) return false;
  if (query.dim() != 4 || key.dim() != 4 || value.dim() != 4) return false;
  const DType dt = query.dtype();
  if (dt != DType::Float16 && dt != DType::BFloat16) return false;
  if (key.dtype() != dt || value.dtype() != dt) return false;
  if (query.device() != key.device() || query.device() != value.device()) {
    return false;
  }
  const int64_t B = query.size(0);
  const int64_t Hq = query.size(1);
  const int64_t Tq = query.size(2);
  const int64_t D = query.size(3);
  const int64_t Hkv = key.size(1);
  const int64_t Tk = key.size(2);
  if (D != 64 && D != 128 && D != 256) return false;
  if (B <= 0 || Hq <= 0 || Hkv <= 0 || Tq <= 0 || Tk <= 0) return false;
  if (key.size(0) != B || value.size(0) != B || value.size(1) != Hkv ||
      value.size(2) != Tk || key.size(3) != D || value.size(3) != D) {
    return false;
  }
  return enable_gqa ? (Hq % Hkv == 0) : (Hq == Hkv);
}

template <typename ElemT, int kHeadDim>
inline void launch_dcu_flash2_typed(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    Tensor& out,
    float* lse_ptr,
    bool is_causal,
    float scale,
    cudaStream_t stream) {
  const int64_t B = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t Tq = q.size(2);
  const int64_t Hkv = k.size(1);
  const int64_t Tk = k.size(2);

  constexpr int kBr = 64;
  constexpr int kThreads = 256;
  const int64_t num_q_blocks = (Tq + kBr - 1) / kBr;
  const dim3 grid(static_cast<unsigned>(B * Hq),
                  static_cast<unsigned>(num_q_blocks));

  const auto* qp = reinterpret_cast<const ElemT*>(q.data_ptr());
  const auto* kp = reinterpret_cast<const ElemT*>(k.data_ptr());
  const auto* vp = reinterpret_cast<const ElemT*>(v.data_ptr());
  auto* op = reinterpret_cast<ElemT*>(out.data_ptr());

  sdpa_dcu_flash2_fwd_kernel<ElemT, kHeadDim>
      <<<grid, kThreads, 0, stream>>>(
          qp, kp, vp, op, lse_ptr, Hq, Hkv, Tq, Tk,
          q.stride(0), q.stride(1), q.stride(2),
          k.stride(0), k.stride(1), k.stride(2),
          v.stride(0), v.stride(1), v.stride(2), scale, is_causal);
}

inline Tensor sdpa_dcu_flash2_forward(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    bool is_causal,
    std::optional<double> scale_opt,
    bool /*enable_gqa*/,
    Tensor* lse_out) {
  auto ensure_last_contig = [](const Tensor& t) {
    return t.stride(3) == 1 ? t : t.contiguous();
  };
  const Tensor q = ensure_last_contig(query);
  const Tensor k = ensure_last_contig(key);
  const Tensor v = ensure_last_contig(value);

  const int64_t B = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t Tq = q.size(2);
  const int64_t D = q.size(3);
  const DType dt = q.dtype();
  const float scale = scale_opt.has_value()
      ? static_cast<float>(*scale_opt)
      : (1.0f / std::sqrt(static_cast<float>(D)));

  Tensor out = Tensor::empty({B, Hq, Tq, D}, dt, q.device());
  float* lse_ptr = nullptr;
  if (lse_out != nullptr) {
    *lse_out = Tensor::empty({B, Hq, Tq}, DType::Float32, q.device());
    lse_ptr = lse_out->data_ptr<float>();
  }

  const cudaStream_t stream = getCurrentCUDAStream().stream();
  if (dt == DType::Float16) {
    if (D == 64) {
      launch_dcu_flash2_typed<__half, 64>(
          q, k, v, out, lse_ptr, is_causal, scale, stream);
    } else if (D == 128) {
      launch_dcu_flash2_typed<__half, 128>(
          q, k, v, out, lse_ptr, is_causal, scale, stream);
    } else {
      launch_dcu_flash2_typed<__half, 256>(
          q, k, v, out, lse_ptr, is_causal, scale, stream);
    }
  } else {
    if (D == 64) {
      launch_dcu_flash2_typed<__nv_bfloat16, 64>(
          q, k, v, out, lse_ptr, is_causal, scale, stream);
    } else if (D == 128) {
      launch_dcu_flash2_typed<__nv_bfloat16, 128>(
          q, k, v, out, lse_ptr, is_causal, scale, stream);
    } else {
      launch_dcu_flash2_typed<__nv_bfloat16, 256>(
          q, k, v, out, lse_ptr, is_causal, scale, stream);
    }
  }

  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    TP_THROW(RuntimeError,
             std::string("DCU FlashAttention-2 launch error: ") +
                 cudaGetErrorString(err));
  }
  return out;
}

}  // namespace dcu_sdpa
}  // namespace cuda
}  // namespace tensorplay

#endif  // defined(USE_DCU)
